# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse ports vs the reference (the authors' research implementation, not published), vendored VERBATIM
below (up to one reworded error message).

* ``_ref_pack_eager`` / ``_ref_e2m1_round`` / ``_ref_to_e4m3``: the reference's NVFP4 packer (``_pack_eager``) and
  its E2M1 / E4M3 roundings (the storage format of the KV cache);
* ``_ref_sparse_budget``: the rho -> tau body of the reference's ``_sparse_budget``
  (the power map, with its clamp and the unreachable-rho error), reading a table instead of the env;
* the selection rule: ``ref_select`` (the gate test's reference) vs ``reference.select_from_stats``.
"""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.jqsparse import quant as Q
from tensorrt_llm._torch.attention.backends.sparse.jqsparse import reference as R
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.select import ref_select

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------------------------------------------ vendored reference code --
_E2M1_ABS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_TIE_EVEN = (0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0)
E2M1_MAX = 6.0
E4M3_MAX = 448.0
BLOCK = 16


def _ref_e2m1_round(u):
    sign = torch.sign(u)
    a = u.abs()
    cb = torch.tensor(_E2M1_ABS, device=u.device, dtype=u.dtype)
    mids = torch.tensor(_E2M1_MIDS, device=u.device, dtype=u.dtype)
    even = torch.tensor(_E2M1_TIE_EVEN, device=u.device, dtype=u.dtype)
    idx = torch.bucketize(a, mids, right=False)
    q = cb[idx]
    for j in range(mids.numel()):
        q = torch.where(a == mids[j], even[j], q)
    return sign * q


def _ref_to_e4m3(x):
    out_dtype = x.dtype
    return x.clamp(min=0.0, max=E4M3_MAX).to(torch.float8_e4m3fn).float().to(out_dtype)


def _ref_pack_eager(x, block_size=BLOCK):
    xf = x.float()

    s_g = xf.abs().amax(dim=-1, keepdim=True) / (E2M1_MAX * E4M3_MAX)      # [..., 1]
    s_g = torch.where(s_g == 0, torch.ones_like(s_g), s_g)                 # all-zero row -> no-op scale

    blk = xf.unflatten(-1, (xf.shape[-1] // block_size, block_size))       # [..., nblk, block]
    b_amax = blk.abs().amax(dim=-1, keepdim=True)
    s_b = _ref_to_e4m3(b_amax / E2M1_MAX / s_g.unsqueeze(-1))              # [..., nblk, 1]
    s_b = torch.where(s_b == 0, torch.ones_like(s_b), s_b)

    codes = _ref_e2m1_round((blk / (s_g.unsqueeze(-1) * s_b)).clamp(-E2M1_MAX, E2M1_MAX))   # [..., nblk, block]

    mids = torch.tensor(_E2M1_MIDS, device=x.device, dtype=torch.float32)
    mag = codes.abs().flatten(-2)                                          # [..., D]
    idx = torch.bucketize(mag, mids).to(torch.uint8)                       # 0..7 == E2M1 bit field
    nib = idx | ((codes.flatten(-2) < 0).to(torch.uint8) << 3)             # bit3 = sign
    packed = (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()         # low nibble = even element

    return (packed, s_b.squeeze(-1).to(torch.float8_e4m3fn).contiguous(), s_g.float())


def _ref_sparse_budget(tau0, rho_env):
    """``_sparse_budget``'s rho -> tau body (default rho, power map, clamp, raise), verbatim up to the error message."""
    _tau_mean = float(tau0.mean())
    rho = float(rho_env or (1.0 - _tau_mean))
    if not 0.0 <= rho < 1.0:
        raise ValueError(f"rho is a retained-mass fraction in [0, 1); got {rho}")
    target = 1.0 - rho
    _c = (1.0 - tau0).clamp_min(1e-12).double()      # (1 - tau0), in (0, 1]
    lo, hi = 1e-9, 1.0
    while float((1.0 - _c ** hi).mean()) < target and hi < 1e9:
        hi *= 2.0                                     # bracket from above
    for _ in range(200):                              # bisection on s
        mid = 0.5 * (lo + hi)
        if float((1.0 - _c ** mid).mean()) < target:
            lo = mid
        else:
            hi = mid
    scale = 0.5 * (lo + hi)                           # the solved exponent s
    _TAU_MAX = 1.0 - 1e-6
    tau_d = (1.0 - _c ** scale).clamp_max(_TAU_MAX)
    _nclamp = int((tau_d >= _TAU_MAX).sum())
    if _nclamp:
        _miss = abs(float(tau_d.mean()) - target)
        if _miss > 1e-3:
            raise ValueError("below what this table can express")
    tau = tau_d.to(tau0.dtype)
    return tau, scale


# ------------------------------------------------------------------------------------ tests --
@pytest.mark.parametrize("d", [128, 256])
def test_pack_matches_reference(d):
    torch.manual_seed(0)
    x = (torch.randn(513, 4, d, device=DEV) * torch.exp(torch.randn(513, 4, 1, device=DEV) * 2)).to(torch.bfloat16)
    x[3] = 0
    got = Q.nvfp4_pack_reference(x)
    want = _ref_pack_eager(x)
    assert torch.equal(got[0], want[0])
    assert torch.equal(got[1].view(torch.uint8), want[1].view(torch.uint8))
    assert torch.equal(got[2], want[2])
    u = torch.randn(4096, device=DEV) * 4
    assert torch.equal(Q.e2m1_round(u), _ref_e2m1_round(u))
    assert torch.equal(Q.to_e4m3(u.abs() * 100), _ref_to_e4m3(u.abs() * 100))


@pytest.mark.parametrize("rho", [None, 0.8751, 0.6, 0.4, 0.2])
def test_budget_matches_reference(rho):
    torch.manual_seed(1)
    tau0 = (torch.rand(10, 16) * 0.44 + 0.0595)
    tau0[0, 0] = 0.5
    got, s, _, _ = Q.budget_from_table(tau0, rho)
    want, s_ref = _ref_sparse_budget(tau0, rho)
    assert s == s_ref
    assert torch.equal(got, want)


@pytest.mark.parametrize("h,kv", [(16, 2), (24, 4), (32, 2)])
def test_select_rule_matches_gate_reference(h, kv):
    """The reference's gate rule (per-key softmax, pages of 128) == the rule on block statistics."""
    torch.manual_seed(2)
    d, L = 64, 1500
    g = h // kv
    k_hat = torch.randn(1, kv, L, d, device=DEV, dtype=torch.float64) * 1.5
    q_hat = torch.randn(1, h, d, device=DEV, dtype=torch.float64)
    tau = torch.rand(h, device=DEV) * 0.3
    cap = torch.rand(h, device=DEV) * 0.8 + 0.05
    lens = torch.tensor([L])
    want = ref_select(k_hat, q_hat, lens, tau, cap, g, kv, 128, d**-0.5)[0]
    m, l = R.block_stats(q_hat[0], k_hat[0], d**-0.5)
    got = R.select_from_stats(m, l, L, tau, cap)
    cur = (L - 1) // 128
    want[:, cur] = True  # the deployed union always keeps the current block
    assert torch.equal(got, want)
