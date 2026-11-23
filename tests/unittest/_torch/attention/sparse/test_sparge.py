# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SpargeAttn: Triton kernels vs the PyTorch reference, and config lowering."""

import math

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.attention.backends.sparse.sparge import reference as ref
from tensorrt_llm._torch.attention.backends.sparse.sparge.kernels import (
    SpargeBatchLayout,
    sparge_attention,
    sparge_predict,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _structured(T, H, D, gen, scale=1.0):
    """Locally correlated tokens (so blocks are self-similar) plus shared offset channels."""
    x = torch.randn(T, H, D, generator=gen, device="cuda")
    kernel = torch.exp(-torch.arange(64, device="cuda", dtype=torch.float32) / 16.0)
    y = (
        F.conv1d(
            x.permute(1, 2, 0).reshape(H * D, 1, T), kernel.flip(0).view(1, 1, -1), padding=63
        )[..., :T]
        .reshape(H, D, T)
        .permute(2, 0, 1)
    )
    y = y / y.std() + 0.5
    y[..., :4] += 3.0
    return (y * scale).to(torch.bfloat16)


def _lut_to_map(lut, lut_len, q0, nq, nk):
    num_heads = lut.shape[1]
    out = torch.zeros(num_heads, nq, nk, dtype=torch.bool, device=lut.device)
    for i in range(nq):
        for h in range(num_heads):
            n = int(lut_len[q0 + i, h])
            out[h, i, lut[q0 + i, h, :n].long()] = True
    return out


def _rel_l1(a, b):
    return ((a.float() - b.float()).abs().sum() / b.float().abs().sum()).item()


@pytest.mark.parametrize(
    "head_dim,num_q_heads,num_kv_heads,seq_lens",
    [
        (128, 8, 2, [1500, 2048, 777]),
        (256, 4, 2, [1300, 640]),
    ],
)
@pytest.mark.parametrize("mode", [{"cdfthreshd": 0.9}, {"topk": 0.35}])
def test_prediction_matches_reference(head_dim, num_q_heads, num_kv_heads, seq_lens, mode):
    gen = torch.Generator(device="cuda").manual_seed(0)
    T = sum(seq_lens)
    q = _structured(T, num_q_heads, head_dim, gen, 3.0)
    k = _structured(T, num_kv_heads, head_dim, gen)
    layout = SpargeBatchLayout.build(seq_lens, "cuda")
    lut, lut_len = sparge_predict(
        q, k, layout, simthreshd1=-0.1, is_causal=True, attention_sink=True, **mode
    )
    agree, total = 0, 0
    for r, n in enumerate(seq_lens):
        s0 = layout.cu_seqlens_list[r]
        bm = ref.predict_block_map(
            q[s0 : s0 + n].transpose(0, 1),
            k[s0 : s0 + n].transpose(0, 1),
            simthreshd1=-0.1,
            is_causal=True,
            attention_sink=True,
            **mode,
        )
        got = _lut_to_map(lut, lut_len, layout.req_qb_off[r], bm.shape[1], bm.shape[2])
        agree += (got == bm).sum().item()
        total += bm.numel()
    # fp32 exp/cumsum rounding may flip a few blocks exactly at the TopCdf cut
    assert agree / total > 0.99


@pytest.mark.parametrize("cdfthreshd", [0.9, 0.98])
def test_fp32_selection_matches_reference(cdfthreshd):
    """selection='fp32' (fused Triton selector) against the reference's fp32-accumulation numerics."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    seq_lens = [2500, 1100]
    q = _structured(sum(seq_lens), 8, 128, gen, 3.0)
    k = _structured(sum(seq_lens), 2, 128, gen)
    layout = SpargeBatchLayout.build(seq_lens, "cuda")
    lut, lut_len = sparge_predict(
        q,
        k,
        layout,
        simthreshd1=-0.1,
        cdfthreshd=cdfthreshd,
        is_causal=True,
        attention_sink=True,
        exact_selection=False,
    )
    agree, total = 0, 0
    for r, n in enumerate(seq_lens):
        s0 = layout.cu_seqlens_list[r]
        bm = ref.predict_block_map(
            q[s0 : s0 + n].transpose(0, 1),
            k[s0 : s0 + n].transpose(0, 1),
            simthreshd1=-0.1,
            cdfthreshd=cdfthreshd,
            is_causal=True,
            attention_sink=True,
            fp32_accumulation=True,
        )
        got = _lut_to_map(lut, lut_len, layout.req_qb_off[r], bm.shape[1], bm.shape[2])
        agree += (got == bm).sum().item()
        total += bm.numel()
    # fp32 summation order may flip a block exactly at the cut
    assert agree / total > 0.999


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("pvthreshd", [None, 4.0])
def test_attention_matches_reference(head_dim, pvthreshd):
    gen = torch.Generator(device="cuda").manual_seed(1)
    seq_lens = [1800, 1024]
    T, num_q_heads, num_kv_heads = sum(seq_lens), 4, 2
    q = _structured(T, num_q_heads, head_dim, gen, 3.0)
    k = _structured(T, num_kv_heads, head_dim, gen)
    v = torch.randn(T, num_kv_heads, head_dim, generator=gen, device="cuda").to(torch.bfloat16)
    layout = SpargeBatchLayout.build(seq_lens, "cuda")
    lut, lut_len = sparge_predict(q, k, layout, simthreshd1=-0.1, cdfthreshd=0.9, is_causal=True)
    out, pv_count = sparge_attention(
        q, k, v, lut, lut_len, layout, pvthreshd=pvthreshd, is_causal=True, count_pv=True
    )
    for r, n in enumerate(seq_lens):
        s0, q0 = layout.cu_seqlens_list[r], layout.req_qb_off[r]
        qr, kr, vr = (x[s0 : s0 + n].transpose(0, 1) for x in (q, k, v))
        nq, nk = math.ceil(n / 128), math.ceil(n / 64)
        bm = _lut_to_map(lut, lut_len, q0, nq, nk)
        o_ref, effective, _ = ref.sparge_attention_ref(
            qr, kr, vr, bm, pvthreshd=pvthreshd, is_causal=True
        )
        assert _rel_l1(out[s0 : s0 + n].transpose(0, 1), o_ref) < 5e-3
        assert torch.equal(pv_count[q0 : q0 + nq].transpose(0, 1), effective.sum(-1).int())


def test_full_lut_is_dense_causal_attention():
    gen = torch.Generator(device="cuda").manual_seed(2)
    seq_lens, num_q_heads, num_kv_heads, head_dim = [1000, 2176], 8, 2, 128
    T = sum(seq_lens)
    q = torch.randn(T, num_q_heads, head_dim, generator=gen, device="cuda").to(torch.bfloat16)
    k = torch.randn(T, num_kv_heads, head_dim, generator=gen, device="cuda").to(torch.bfloat16)
    v = torch.randn(T, num_kv_heads, head_dim, generator=gen, device="cuda").to(torch.bfloat16)
    layout = SpargeBatchLayout.build(seq_lens, "cuda")
    lut, lut_len = sparge_predict(q, k, layout, simthreshd1=-1.0, topk=1.0, is_causal=True)
    out = sparge_attention(q, k, v, lut, lut_len, layout, is_causal=True)
    group = num_q_heads // num_kv_heads
    for r, n in enumerate(seq_lens):
        s0 = layout.cu_seqlens_list[r]
        qr, kr, vr = (x[s0 : s0 + n].transpose(0, 1) for x in (q, k, v))
        dense = F.scaled_dot_product_attention(
            qr, kr.repeat_interleave(group, 0), vr.repeat_interleave(group, 0), is_causal=True
        )
        assert _rel_l1(out[s0 : s0 + n].transpose(0, 1), dense) < 5e-3


def test_config_lowering(tmp_path):
    import json

    from tensorrt_llm.llmapi import SpargeAttentionConfig

    params = SpargeAttentionConfig(cdfthreshd=0.9, pvthreshd=20.0).to_sparse_params(layer_idx=3)
    assert params.algorithm == "sparge" and params.topk is None and params.cdfthreshd == 0.9
    assert params.selection == "release"
    assert (
        SpargeAttentionConfig(cdfthreshd=0.9, selection="fp32").to_sparse_params().selection
        == "fp32"
    )
    calib = tmp_path / "calib.json"
    calib.write_text(
        json.dumps(
            {
                "layers": {
                    "3": {
                        "simthreshd1": [-0.5, -0.4],
                        "cdfthreshd": [0.8, 0.7],
                        "pvthreshd": [2.0, 3.0],
                        "calib_sparsity": [0.6, 0.7],
                    }
                }
            }
        )
    )
    cfg = SpargeAttentionConfig(calibration_file=str(calib))
    p3, p4 = cfg.to_sparse_params(layer_idx=3), cfg.to_sparse_params(layer_idx=4)
    assert p3.cdfthreshd == [0.8, 0.7] and p3.topk is None and p3.pvthreshd == [2.0, 3.0]
    assert p4.topk == 0.5 and p4.cdfthreshd is None  # layers absent from the file keep the defaults
    with pytest.raises(ValueError):
        SpargeAttentionConfig(topk=None)
