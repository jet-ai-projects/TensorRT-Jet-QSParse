# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FlashAttention-4 execution of SpargeAttn stage-1 masks on Blackwell (head_dim <= 128).

FA4's block-sparse forward on SM100 works on 256-query x 128-key tiles (two 128-row Q
stages per CTA), so this path predicts the mask at that geometry (the release itself
changes geometry per architecture: 128x64 on SM80/89, 64x128 on SM90) and has no stage 2.
Selected tiles strictly below the diagonal and inside the sequence are FA4 "full"
tiles; the other selected tiles are "mask" tiles, where FA4 applies its causal and
sequence-bound masking. Verified against masked SDPA (relative L1 ~2e-3, bf16).
"""

import math
from typing import Optional

import torch

FA4_BLOCK_Q = 256
FA4_BLOCK_K = 128
_FA4 = None


def _restore_fa4_work_tile_info(fa_tile_scheduler) -> None:
    """Give FA4's 4-axis ``WorkTileInfo`` back the upstream tuple-based methods.

    ``cutlass.experimental.task_scheduling`` (imported by TRT-LLM's PrimsTS kernels)
    replaces ``cutlass.utils.WorkTileInfo``'s methods process-wide with a scalarized
    3-axis version. FA4 subclasses that class with a 4-axis tile index, so once PrimsTS
    is loaded FA4 fails with "too many values to unpack (expected 3)". Overriding the
    methods on FA4's subclass only leaves the PrimsTS patch in effect for everyone else.
    """
    import cutlass
    import cutlass.cute as cute

    cls = fa_tile_scheduler.WorkTileInfo

    def __init__(self, tile_idx, is_valid_tile):
        self._tile_idx = tile_idx
        self._is_valid_tile = cutlass.Boolean(is_valid_tile)
        self._tile_idx_num_values = None

    def __extract_mlir_values__(self):
        tile_idx_values = cutlass.extract_mlir_values(self._tile_idx)
        self._tile_idx_num_values = len(tile_idx_values)
        return tile_idx_values + cutlass.extract_mlir_values(self._is_valid_tile)

    @cute.jit
    def _tile_idx(self):
        return self._tile_idx

    @cute.jit
    def _is_valid_tile(self):
        return self._is_valid_tile

    cls.__init__ = __init__
    cls.__extract_mlir_values__ = __extract_mlir_values__
    cls.tile_idx = property(_tile_idx)
    cls.is_valid_tile = property(_is_valid_tile)


def _load_fa4():
    """Import FA4 and make it coexist with the rest of TRT-LLM's CuTe DSL stack."""
    global _FA4
    if _FA4 is None:
        import cutlass.cute as cute
        import cutlass.cute.core as cute_core

        # quack-kernels 0.5.0 annotates with names cutlass-dsl 4.8 moved to cutlass.cute
        for name in ("ThrMma", "ThrCopy"):
            if not hasattr(cute_core, name) and hasattr(cute, name):
                setattr(cute_core, name, getattr(cute, name))
        from flash_attn.cute import tile_scheduler as fa_tile_scheduler
        from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
        from flash_attn.cute.interface import flash_attn_func

        _restore_fa4_work_tile_info(fa_tile_scheduler)
        _FA4 = (flash_attn_func, BlockSparseTensorsTorch)
    return _FA4


def fa4_supported(head_dim: int) -> bool:
    if head_dim > 128 or torch.cuda.get_device_capability()[0] != 10:
        return False
    try:
        _load_fa4()
    except ImportError:
        return False
    return True


def _pack(sel: torch.Tensor):
    cnt = sel.sum(-1).to(torch.int32)
    idx = torch.sort((~sel).to(torch.int8), dim=-1, stable=True).indices.to(torch.int32)
    return cnt[None].contiguous(), idx[None].contiguous()


def fa4_block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lut: torch.Tensor,
    lut_len: torch.Tensor,
    layout,
    *,
    sm_scale: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Causal block-sparse attention of a packed batch from a 256x128 stage-1 LUT."""
    if (layout.block_q, layout.block_k) != (FA4_BLOCK_Q, FA4_BLOCK_K):
        raise ValueError(
            f"FA4 SpargeAttn needs {FA4_BLOCK_Q}x{FA4_BLOCK_K} blocks, "
            f"got {layout.block_q}x{layout.block_k}"
        )
    flash_attn_func, block_sparse_cls = _load_fa4()
    num_q_heads = q.shape[1]
    if out is None:
        out = torch.empty_like(q)
    for r, seq_len in enumerate(layout.seq_lens):
        s0 = layout.cu_seqlens_list[r]
        qr = q[s0 : s0 + seq_len].contiguous()[None]
        kr = k[s0 : s0 + seq_len].contiguous()[None]
        vr = v[s0 : s0 + seq_len].contiguous()[None]
        if seq_len <= FA4_BLOCK_Q // 2:
            # one Q stage: FA4's sparse tile would be 128 rows; a single tile is dense anyway
            o = flash_attn_func(qr, kr, vr, softmax_scale=sm_scale, causal=True)
        else:
            nq = math.ceil(seq_len / FA4_BLOCK_Q)
            nk = math.ceil(seq_len / FA4_BLOCK_K)
            q0 = layout.req_qb_off[r]
            rows = lut[q0 : q0 + nq].transpose(0, 1).long()  # [Hq, nq, nk_max]
            valid = (
                torch.arange(rows.shape[-1], device=q.device)[None, None, :]
                < lut_len[q0 : q0 + nq].transpose(0, 1)[..., None]
            )
            sel = torch.zeros(num_q_heads, nq, nk + 1, dtype=torch.bool, device=q.device)
            sel.scatter_(2, torch.where(valid, rows, torch.full_like(rows, nk)), True)
            sel = sel[..., :nk]
            qi = torch.arange(nq, device=q.device)[:, None]
            ki = torch.arange(nk, device=q.device)[None, :]
            below = (ki + 1) * FA4_BLOCK_K - 1 <= qi * FA4_BLOCK_Q
            in_seq = ((qi + 1) * FA4_BLOCK_Q <= seq_len) & ((ki + 1) * FA4_BLOCK_K <= seq_len)
            full = sel & (below & in_seq)[None]
            mask = sel & ~full
            mask_cnt, mask_idx = _pack(mask)
            full_cnt, full_idx = _pack(full)
            tensors = block_sparse_cls(
                mask_block_cnt=mask_cnt,
                mask_block_idx=mask_idx,
                full_block_cnt=full_cnt,
                full_block_idx=full_idx,
                block_size=(FA4_BLOCK_Q, FA4_BLOCK_K),
            )
            o = flash_attn_func(
                qr,
                kr,
                vr,
                softmax_scale=sm_scale,
                causal=True,
                block_sparse_tensors=tensors,
                pack_gqa=False,
            )
        o = o[0] if isinstance(o, tuple) else o
        out[s0 : s0 + seq_len].copy_(o[0])
    return out
