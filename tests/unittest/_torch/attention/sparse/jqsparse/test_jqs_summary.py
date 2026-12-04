# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse per-block key summaries (``summary.py``, the ``cen16`` ranking's data): the kernel's NVFP4-packed
eight 16-key sub-centroids per block equal ``quant.nvfp4_pack_reference`` of the float64 means of
the (f32-rounded) dequantised keys, partial last blocks pack zero rows for empty groups, both pool families, and
re-summarising only the blocks a store touched."""

import math

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.jqsparse import reference as R
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.params import jqs_row_bytes
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.summary import (SUMMARY_ROWS, jqs_summarize,
                                                                            pack_summary_pages,
                                                                            summary_bytes_per_block,
                                                                            summary_bytes_per_token,
                                                                            summary_page_bytes,
                                                                            unpack_summary_pages)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="needs a Blackwell GPU (cvt.rn.f16x2.e2m1x2)")

DEV = "cuda"
GEOMS = [(4, 256), (2, 256), (2, 128)]  # (KV heads, head_dim) of Qwen3.8-27B, Qwen3.6-35B-A3B, Nemotron-3
GROUP = 128 // SUMMARY_ROWS
SENTINEL = 0xEE  # a slot the kernel never writes keeps this byte


def _mk(lens, kv, d, kernels, seed=1, extra=1):
    """Random K/V of ``lens`` in a shuffled paged pool; block-table rows have ``extra`` spare blocks."""
    torch.manual_seed(seed)
    maxb = max((n + 127) // 128 for n in lens) + extra
    slots = len(lens) * maxb + 8
    pool = R.build_paged_pool(slots, kv, d, DEV, kernels=kernels)
    bt = torch.randperm(slots, device=DEV)[:len(lens) * maxb].view(len(lens), maxb).to(torch.int32)
    for b, n in enumerate(lens):
        k = (torch.randn(n, kv, d, device=DEV) * 2).to(torch.bfloat16)
        v = torch.randn(n, kv, d, device=DEV).to(torch.bfloat16)
        R.write_sequence(pool, bt[b], k, v)
    pool.summ = torch.full((slots, kv, summary_page_bytes(d)), SENTINEL, dtype=torch.uint8, device=DEV)
    return pool, bt, maxb


def _ref_means(pool, bt_row, n):
    """The f32 sub-centroids ``[KV, nb, SUMMARY_ROWS, D]`` the kernel computes: the exact dequantised keys rounded
    once to f32, summed in float64 per 16-key group, the mean rounded once to f32 (zeros for empty groups)."""
    kc, ksc, kgs = R.read_sequence(pool, bt_row, n, 0)
    k32 = R.dequant(kc, ksc, kgs).float().double()  # [KV, n, D]
    kv, _, d = k32.shape
    nb = (n + 127) // 128
    pad = nb * 128 - n
    k = torch.nn.functional.pad(k32, (0, 0, 0, pad)).view(kv, nb, SUMMARY_ROWS, GROUP, d)
    valid = torch.zeros(nb * 128, dtype=torch.bool, device=k32.device)
    valid[:n] = True
    cnt = valid.view(nb, SUMMARY_ROWS, GROUP).sum(-1).clamp_min(1).double()
    return (k.sum(3) / cnt[None, :, :, None]).float()


def _ref_pages(pool, bt_row, n):
    """Reference pages ``[KV, nb, page_bytes]`` = ``nvfp4_pack_reference`` of the reference means."""
    return pack_summary_pages(_ref_means(pool, bt_row, n))


def _got_pages(pool, bt_row, nb):
    return pool.summ[bt_row[:nb].long()].permute(1, 0, 2)  # [KV, nb, page_bytes]


def test_bytes():
    assert summary_page_bytes(256) == 8 * jqs_row_bytes(256) == 8 * 148
    assert summary_bytes_per_block(4, 256) == 4 * 8 * 148 and summary_bytes_per_block(2, 128) == 2 * 8 * 76
    assert summary_bytes_per_token(256) == 8 * 148 / 128 and summary_bytes_per_token(128) == 8 * 76 / 128


def test_pack_unpack_roundtrip():
    torch.manual_seed(3)
    means = torch.randn(5, 2, SUMMARY_ROWS, 256, device=DEV)
    means[0, 0, 3] = 0.0  # an empty group packs a zero row
    pages = pack_summary_pages(means)
    assert pages.shape == (5, 2, summary_page_bytes(256)) and pages.dtype == torch.uint8
    back = unpack_summary_pages(pages, 256)
    assert back.shape == means.shape
    err = ((back - means.double()).abs().max() / means.abs().max()).item()
    assert err < 0.15 and torch.all(back[0, 0, 3] == 0)  # NVFP4 rounding; zeros stay zeros


def _close_pages(got, ref, d):
    """The kernel sums in f32 (a different order than the float64 reference), so a mean can land on the other side
    of an NVFP4 rounding boundary: the dequantised rows must agree within one E2M1 step of the row's scale and the
    bytes may differ only at such ties."""
    a, b = unpack_summary_pages(got, d), unpack_summary_pages(ref, d)
    scale = b.abs().amax(-1, keepdim=True).clamp_min(1e-6)
    assert ((a - b).abs() / scale).max().item() < 0.2, ((a - b).abs() / scale).max().item()
    assert (got != ref).float().mean().item() < 0.01, (got != ref).float().mean().item()


@pytest.mark.parametrize("kv,d", GEOMS)
@pytest.mark.parametrize("kernels", ["triton", "cute"])
def test_summaries_match_the_reference(kv, d, kernels):
    lens = [300, 4097, 9000]  # partial last blocks: 44, 1 and 40 valid keys
    pool, bt, maxb = _mk(lens, kv, d, kernels)
    t = len(lens)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    first = torch.zeros(t, device=DEV, dtype=torch.int32)
    last = torch.div(kvl - 1, 128, rounding_mode="floor")
    jqs_summarize(pool, bt, req, kvl, first, last, max_touched=maxb)
    written = set()
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        got = _got_pages(pool, bt[b], nb)
        ref = _ref_pages(pool, bt[b], n)
        _close_pages(got, ref, d)
        # the dequantised rows are finite and empty groups are exactly zero
        vals = unpack_summary_pages(got, d)
        assert torch.isfinite(vals).all()
        rem = n - (nb - 1) * 128
        empty = SUMMARY_ROWS - math.ceil(rem / GROUP)
        if empty:
            assert torch.all(vals[:, nb - 1, SUMMARY_ROWS - empty:, :] == 0)
        written |= set(bt[b, :nb].tolist())
    # only the requested blocks were written: every other slot still holds the sentinel
    untouched = [s for s in range(pool.summ.shape[0]) if s not in written]
    assert torch.all(pool.summ[untouched] == SENTINEL)


@pytest.mark.parametrize("kernels", ["triton", "cute"])
def test_resummarize_only_the_touched_blocks(kernels):
    kv, d = 4, 256
    lens = [1000]  # 8 blocks; then 200 more tokens -> 10 blocks, blocks 7..9 touched
    pool, bt, maxb = _mk(lens, kv, d, kernels, extra=3)  # room for the 2 blocks the append adds
    req = torch.zeros(1, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    jqs_summarize(pool, bt, req, kvl, torch.zeros(1, device=DEV, dtype=torch.int32),
                  torch.tensor([7], device=DEV, dtype=torch.int32), max_touched=8)
    before = _got_pages(pool, bt[0], 8).clone()
    _close_pages(before, _ref_pages(pool, bt[0], 1000), d)
    k2 = (torch.randn(200, kv, d, device=DEV) * 2).to(torch.bfloat16)
    v2 = torch.randn(200, kv, d, device=DEV).to(torch.bfloat16)
    R.write_sequence(pool, bt[0], k2, v2, start=1000)
    n2 = 1200
    kvl2 = torch.tensor([n2], device=DEV, dtype=torch.int32)
    jqs_summarize(pool, bt, req, kvl2, torch.tensor([1000 // 128], device=DEV, dtype=torch.int32),
                  torch.tensor([(n2 - 1) // 128], device=DEV, dtype=torch.int32), max_touched=3)
    after = _got_pages(pool, bt[0], 10)
    _close_pages(after, _ref_pages(pool, bt[0], n2), d)
    assert torch.equal(after[:, :7], before[:, :7])  # blocks the append did not touch are byte-identical
