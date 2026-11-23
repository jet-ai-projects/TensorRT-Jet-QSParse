# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch reference implementation of SpargeAttn.

SpargeAttention (Zhang et al., ICML 2025, arXiv:2502.18137) is a training-free sparse
attention with a two-stage online filter:

1. Block-mask prediction (``M_g``). Q and K are split into blocks of 128 query rows and
   64 key rows. Each block is summarized by its mean token and a self-similarity score
   (mean pairwise cosine similarity of its tokens). A compressed attention map
   ``softmax(q_mean k_mean^T / sqrt(d))`` restricted to self-similar key blocks is
   thresholded per row with TopCdf(tau) or a fixed top-k fraction. Rows of
   non-self-similar query blocks and columns of non-self-similar key blocks ("fix
   blocks") are always computed.
2. Sparse online softmax (``M_pv``). Inside the FlashAttention loop the P~V product of a
   selected block is skipped when every row's block maximum is more than ``lambda``
   (log2 units) below its running maximum. The released kernels make this decision per
   128-row query tile (``PVThresholdMode::kPerBlock``) and never test the last two
   selected blocks of a row.

This module mirrors the released implementation (thu-ml/SpargeAttn @ ae5b629):
``spas_sage_attn/utils.py::get_block_map_meansim_fuse_quant`` for prediction and
``csrc/qattn/qk_int_sv_f16_cuda_sm80.cuh`` (the SageAttention-1 kernel used for every
experiment in the paper) for the sparse loop. Deliberate differences from the release:

* GQA. The release computes ``pooled_q @ pooled_k^T``, which requires ``Hq == Hkv``.
  Here the per-KV-head key statistics are broadcast to their query heads, which equals
  calling the release with K repeated per query head.
* Causality. Element-wise causal masking is always applied on diagonal tiles. The
  release's SageAttention-2 wrappers pass ``is_causal=False`` to the kernel and mask only
  at 128x64 block granularity, which leaks future tokens.

Because the running maximum never depends on which P~V products were skipped, all
stage-2 decisions of a row can be computed in parallel, and the SpargeAttn output equals
a softmax restricted to the tokens of the blocks that survive both stages (the release
drops a skipped block from the row sum as well as from the numerator).
"""

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn.functional as F

BLOCK_Q = 128
BLOCK_K = 64
LOG2E = 1.4426950408889634

PerHead = Union[float, Sequence[float], torch.Tensor]


def per_head(value: PerHead, num_heads: int, device: torch.device) -> torch.Tensor:
    """Broadcast a scalar or per-head hyper-parameter to a float32 ``[num_heads]`` tensor."""
    if isinstance(value, torch.Tensor):
        t = value.to(device=device, dtype=torch.float32).flatten()
    else:
        t = torch.as_tensor(value, dtype=torch.float32, device=device).flatten()
    if t.numel() == 1:
        t = t.expand(num_heads)
    if t.numel() != num_heads:
        raise ValueError(f"expected 1 or {num_heads} per-head values, got {t.numel()}")
    return t.contiguous()


def block_pool_and_similarity(
    x: torch.Tensor, block_size: int, x_mean: Optional[torch.Tensor] = None
):
    """Block means and self-similarity scores of one sequence.

    Mirrors ``triton_bmm_pool_sim_simmean(_fuse_quant)`` of the release: optional mean
    subtraction in ``x.dtype``, fp32 block mean over the valid rows, rows L2-normalized
    in fp32 then rounded to fp16, and self-similarity = mean of the normalized Gram
    matrix. A partial trailing block, or a block containing an all-zero row, scores NaN
    (its zero rows normalize to 0/0) and therefore is never self-similar, exactly as in
    the release.

    Args:
        x: ``[H, L, D]``.
        block_size: rows per block.
        x_mean: optional ``[H, 1, D]`` subtracted first (K smoothing).

    Returns:
        ``pooled [H, nb, D]`` in ``x.dtype`` and ``score [H, nb]`` in float32.
    """
    num_heads, seq_len, head_dim = x.shape
    num_blocks = (seq_len + block_size - 1) // block_size
    if x_mean is not None:
        x = x - x_mean
    pad = num_blocks * block_size - seq_len
    x32 = F.pad(x, (0, 0, 0, pad)).float().view(num_heads, num_blocks, block_size, head_dim)
    counts = torch.full((num_blocks,), float(block_size), device=x.device)
    counts[-1] = seq_len - (num_blocks - 1) * block_size
    pooled = (x32.sum(dim=2) / counts[None, :, None]).to(x.dtype)
    xn = (x32 / x32.square().sum(dim=-1, keepdim=True).sqrt()).half().float()
    gram_sum = torch.matmul(xn, xn.transpose(-1, -2)).sum(dim=(-1, -2))
    score = gram_sum / counts.square()[None, :]
    return pooled, score


def causal_block_mask(
    num_q_blocks: int, num_k_blocks: int, block_q: int, block_k: int, device: torch.device
) -> torch.Tensor:
    """``[nq, nk]`` bool: key block ``j`` is visible to query block ``i`` (release rule)."""
    ratio = block_q / block_k
    qb = torch.arange(num_q_blocks, device=device)[:, None]
    kb = torch.arange(num_k_blocks, device=device)[None, :]
    return kb < (qb + 1) * ratio


def predict_block_map(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    simthreshd1: PerHead,
    cdfthreshd: Optional[PerHead] = None,
    topk: Optional[PerHead] = None,
    is_causal: bool = True,
    attention_sink: bool = False,
    smooth_k: bool = True,
    block_q: int = BLOCK_Q,
    block_k: int = BLOCK_K,
    fp32_accumulation: bool = False,
) -> torch.Tensor:
    """Stage-1 block mask ``M_g`` for one sequence.

    Args:
        q: ``[Hq, Lq, D]`` (post-RoPE), fp16 or bf16.
        k: ``[Hkv, Lk, D]`` with ``Hq % Hkv == 0``.
        simthreshd1: self-similarity threshold theta (scalar or per query head).
        cdfthreshd: TopCdf threshold tau (scalar or per query head).
        topk: fraction of key blocks kept per row (exclusive with ``cdfthreshd``).
        is_causal: apply the block-causal rule (prefill self-attention, ``Lq == Lk``).
        attention_sink: always keep key block 0 (the release enables this at inference).
        smooth_k: subtract the sequence mean of K before pooling (SageAttention smoothing).
        fp32_accumulation: TopCdf numerics of ``selection='fp32'`` (see ``select_blocks``).

    Returns:
        ``[Hq, nq, nk]`` bool.
    """
    if (cdfthreshd is None) == (topk is None):
        raise ValueError("exactly one of cdfthreshd and topk must be set")
    head_dim = q.shape[-1]
    km = k.mean(dim=-2, keepdim=True) if smooth_k else None
    pooled_q, score_q = block_pool_and_similarity(q, block_q)
    pooled_k, score_k = block_pool_and_similarity(k, block_k, km)
    return select_blocks(
        pooled_q,
        score_q,
        pooled_k,
        score_k,
        head_dim=head_dim,
        simthreshd1=simthreshd1,
        cdfthreshd=cdfthreshd,
        topk=topk,
        is_causal=is_causal,
        attention_sink=attention_sink,
        block_q=block_q,
        block_k=block_k,
        fp32_accumulation=fp32_accumulation,
    )


def select_blocks(
    pooled_q: torch.Tensor,
    score_q: torch.Tensor,
    pooled_k: torch.Tensor,
    score_k: torch.Tensor,
    *,
    head_dim: int,
    simthreshd1: PerHead,
    cdfthreshd: Optional[PerHead] = None,
    topk: Optional[PerHead] = None,
    is_causal: bool = True,
    attention_sink: bool = False,
    block_q: int = BLOCK_Q,
    block_k: int = BLOCK_K,
    fp32_accumulation: bool = False,
) -> torch.Tensor:
    """Stage-1 selection from block statistics, with the release's exact op sequence.

    ``pooled_q [Hq, nq, D]`` / ``score_q [Hq, nq]`` and ``pooled_k [Hkv, nk, D]`` /
    ``score_k [Hkv, nk]`` as returned by ``block_pool_and_similarity`` (or the Triton
    pooling kernel). Scores, softmax and cumsum stay in the input dtype and tau is compared
    in fp32, exactly as in the release: with tau close to 1 the TopCdf cut sits in a long
    tail of tiny bf16 probabilities and any other numerics move it by several blocks.

    ``fp32_accumulation`` gives the numerics of ``selection='fp32'`` instead: softmax in fp32
    rounded to the input dtype, a stable descending sort, and the cumulative sum accumulated
    in fp32 with each prefix rounded to the input dtype (it does not stall near 1).
    """
    num_q_heads = pooled_q.shape[0]
    group = num_q_heads // pooled_k.shape[0]
    device = pooled_q.device
    theta = per_head(simthreshd1, num_q_heads, device)
    pooled_k = pooled_k.repeat_interleave(group, dim=0)
    score_k = score_k.repeat_interleave(group, dim=0)
    sim_q = score_q > theta[:, None]
    sim_k = score_k > theta[:, None]
    num_q_blocks, num_k_blocks = sim_q.shape[-1], sim_k.shape[-1]

    scores = torch.matmul(pooled_q, pooled_k.transpose(-1, -2)) * head_dim**-0.5
    sim_k_rows = sim_k[:, None, :].expand(-1, num_q_blocks, -1)
    sim_q_cols = sim_q[:, :, None].expand(-1, -1, num_k_blocks)
    scores[~sim_k_rows] = -torch.inf
    causal = None
    if is_causal:
        causal = causal_block_mask(num_q_blocks, num_k_blocks, block_q, block_k, device)
        scores = scores.masked_fill(~causal[None], -torch.inf)
    if fp32_accumulation:
        scores = scores.float().softmax(-1).to(pooled_q.dtype).float()
        sorted_scores = torch.sort(scores, dim=-1, descending=True, stable=True)
    else:
        scores = scores.softmax(-1)
        sorted_scores = torch.sort(scores, dim=-1, descending=True)
    if cdfthreshd is not None and fp32_accumulation:
        cdf = torch.cumsum(sorted_scores.values, dim=-1).to(pooled_q.dtype).float()
        tau = per_head(cdfthreshd, num_q_heads, device).view(num_q_heads, 1, 1)
        num_to_select = (cdf <= tau).sum(-1)
    elif cdfthreshd is not None:
        cdf = torch.cumsum(sorted_scores.values, dim=-1)
        tau = per_head(cdfthreshd, num_q_heads, device)
        tau = tau.view(num_q_heads, 1, 1).expand(-1, num_q_blocks, 1).contiguous()
        # fp32 tau against the bf16/fp16 cdf: torch promotes, so tau is NOT rounded.
        num_to_select = torch.searchsorted(cdf, tau, right=True).squeeze(-1)
    else:
        frac = per_head(topk, num_q_heads, device)
        num_to_select = (frac * num_k_blocks).to(torch.int64).view(num_q_heads, 1)
        num_to_select = num_to_select.expand(-1, num_q_blocks)
    num_to_select = num_to_select.clamp(min=1)

    ranks = torch.arange(num_k_blocks, device=device)
    picked = ranks[None, None, :] < num_to_select[..., None]
    block_map = torch.zeros_like(scores, dtype=torch.bool)
    block_map.scatter_(-1, sorted_scores.indices, picked)
    block_map |= ~sim_k_rows
    block_map |= ~sim_q_cols
    if causal is not None:
        block_map &= causal[None]
    if attention_sink:
        block_map[..., 0] = True
    return block_map


def sage1_quantize(x: torch.Tensor, block_size: int, x_mean: Optional[torch.Tensor] = None):
    """SageAttention-1 per-block symmetric int8 quantization (release ``qk_quantize``).

    Returns the int8 values as float32 and the per-block scale ``[H, nb]``.
    """
    num_heads, seq_len, head_dim = x.shape
    num_blocks = (seq_len + block_size - 1) // block_size
    if x_mean is not None:
        x = x - x_mean
    pad = num_blocks * block_size - seq_len
    x32 = F.pad(x, (0, 0, 0, pad)).float().view(num_heads, num_blocks, block_size, head_dim)
    scale = x32.abs().amax(dim=(-1, -2)) / 127.0 + 1e-7
    xq = x32 / scale[..., None, None]
    xq = torch.trunc(xq + 0.5 * torch.sign(xq))  # round half away from zero, like the release
    xq = xq.view(num_heads, num_blocks * block_size, head_dim)[:, :seq_len]
    return xq, scale


@dataclass
class SpargeRefStats:
    """Block counts over causally valid (query block, key block) pairs of one sequence."""

    valid_blocks: int
    qk_blocks: int  # blocks kept by M_g (QK^T computed)
    pv_blocks: int  # blocks whose P~V survives M_pv

    @property
    def qk_sparsity(self) -> float:
        return 1.0 - self.qk_blocks / max(self.valid_blocks, 1)

    @property
    def pv_sparsity(self) -> float:
        return 1.0 - self.pv_blocks / max(self.valid_blocks, 1)

    @property
    def sparsity(self) -> float:
        """Paper definition: skipped QK^T plus P~V matmuls over the dense total."""
        return 1.0 - (self.qk_blocks + self.pv_blocks) / max(2 * self.valid_blocks, 1)


def sparge_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_map: torch.Tensor,
    *,
    pvthreshd: Optional[PerHead] = None,
    is_causal: bool = True,
    sm_scale: Optional[float] = None,
    qk_quant: Optional[str] = None,
    smooth_k: bool = True,
    block_q: int = BLOCK_Q,
    block_k: int = BLOCK_K,
    row_chunk: int = 4096,
):
    """Exact SpargeAttn output of one sequence given the stage-1 mask.

    Args:
        q: ``[Hq, L, D]``; k, v: ``[Hkv, L, D]``.
        block_map: ``[Hq, nq, nk]`` bool stage-1 mask.
        pvthreshd: stage-2 threshold magnitude ``-lambda`` in log2 units (scalar or per
            query head); ``None`` disables stage 2.
        qk_quant: ``None`` (scores from the input dtype) or ``"sage1"`` (scores from
            SageAttention-1 int8 Q/K, as the kernel sees them when making decisions).

    Returns:
        ``(o [Hq, L, D] in q.dtype, effective mask [Hq, nq, nk] bool, SpargeRefStats)``.
    """
    num_q_heads, seq_len, head_dim = q.shape
    num_kv_heads = k.shape[0]
    group = num_q_heads // num_kv_heads
    device = q.device
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    num_q_blocks, num_k_blocks = block_map.shape[-2:]
    lam = per_head(pvthreshd, num_q_heads, device) if pvthreshd is not None else None

    if qk_quant == "sage1":
        km = k.mean(dim=-2, keepdim=True) if smooth_k else None
        q_f, q_scale = sage1_quantize(q, block_q)
        k_f, k_scale = sage1_quantize(k, block_k, km)
        q_scale_tok = q_scale.repeat_interleave(block_q, dim=1)[:, :seq_len]
        k_scale_tok = k_scale.repeat_interleave(block_k, dim=1)[:, :seq_len]
    elif qk_quant is None:
        q_f, k_f = q.float(), k.float()
    else:
        raise ValueError(f"unknown qk_quant {qk_quant!r}")
    v_f = v.float()

    out = torch.empty_like(q)
    effective = torch.zeros_like(block_map)
    tok = torch.arange(seq_len, device=device)
    pad_k = num_k_blocks * block_k - seq_len
    causal_blocks = (
        causal_block_mask(num_q_blocks, num_k_blocks, block_q, block_k, device)
        if is_causal
        else torch.ones(num_q_blocks, num_k_blocks, device=device, dtype=torch.bool)
    )
    row_chunk = max(block_q, row_chunk // block_q * block_q)
    for h in range(num_q_heads):
        kvh = h // group
        for r0 in range(0, seq_len, row_chunk):
            r1 = min(seq_len, r0 + row_chunk)
            qb0, qb1 = r0 // block_q, (r1 + block_q - 1) // block_q
            s = torch.matmul(q_f[h, r0:r1], k_f[kvh].transpose(0, 1))
            if qk_quant == "sage1":
                s = s * q_scale_tok[h, r0:r1, None] * k_scale_tok[kvh][None, :]
            s = s * (sm_scale * LOG2E)  # log2 domain, like the kernels
            if is_causal:
                s = s.masked_fill(tok[None, :] > tok[r0:r1, None], -torch.inf)
            # block row-max per (row, key block); padded key columns are -inf
            m_local = (
                F.pad(s, (0, pad_k), value=-torch.inf).view(r1 - r0, num_k_blocks, block_k).amax(-1)
            )
            rows_qb = torch.arange(r0, r1, device=device) // block_q - qb0
            sel_blk = block_map[h, qb0:qb1]  # [nqc, nk]
            sel = sel_blk[rows_qb]  # [rows, nk]
            if lam is not None:
                m_sel = m_local.masked_fill(~sel, -torch.inf)
                m_prev = torch.cummax(m_sel, dim=-1).values
                m_prev = F.pad(m_prev[:, :-1], (1, 0), value=-torch.inf)
                diff = torch.where(
                    m_sel == -torch.inf, torch.full_like(m_sel, -torch.inf), m_sel - m_prev
                )
                # per-tile (128 rows) maximum of the row differences
                diff_blk = torch.full((qb1 - qb0, num_k_blocks), -torch.inf, device=device)
                diff_blk = diff_blk.scatter_reduce(
                    0, rows_qb[:, None].expand_as(diff), diff, reduce="amax"
                )
                # Only valid rows vote. (The release loads the padded rows of a partial
                # trailing query tile with cp.async kNoFill, so there its decision also
                # depends on stale shared memory and cannot be reproduced exactly.)
                pos = torch.cumsum(sel_blk.int(), dim=-1) - 1
                n_sel = sel_blk.sum(dim=-1, keepdim=True)
                keep = sel_blk & ((diff_blk + lam[h] > 0) | (pos >= n_sel - 2))
            else:
                keep = sel_blk
            effective[h, qb0:qb1] = keep
            tok_keep = keep[rows_qb].repeat_interleave(block_k, dim=-1)[:, :seq_len]
            s = s.masked_fill(~tok_keep, -torch.inf)
            # s is in log2 units; exp2(s) == exp(s * ln2), so convert back before softmax.
            p = torch.softmax(s * math.log(2.0), dim=-1)
            p = torch.nan_to_num(p, nan=0.0)
            out[h, r0:r1] = torch.matmul(p, v_f[kvh]).to(q.dtype)
    valid = int(causal_blocks.sum()) * num_q_heads
    stats = SpargeRefStats(
        valid_blocks=valid, qk_blocks=int(block_map.sum()), pv_blocks=int(effective.sum())
    )
    return out, effective, stats
