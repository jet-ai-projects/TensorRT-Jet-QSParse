# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-layer, per-head SpargeAttn hyper-parameter calibration (paper Sec. 3.6).

Port of the release's ``spas_sage_attn/autotune.py::SparseAttentionMeansim.autotune`` onto
this tree's kernels. For every head and calibration sample:

* for theta in {-1, -15/16, ..., 15/16}: binary-search tau in [0, 1] (start 0.1, step
  0.001) for the largest stage-1 sparsity with relative L1 < ``l1`` against dense causal
  attention; then binary-search pvthreshd in [0, 50] (start 20, step 0.1) with L1 < ``pv_l1``;
  stop raising theta once the stage-1 sparsity drops below 0.1;
* pool the (theta, tau, pvthreshd, sparsity) points of all samples, bin theta into
  2/16-wide groups, take the group with the largest summed sparsity and, as the release
  does, the maximum theta, tau and pvthreshd of that group; heads whose mean sparsity is
  not above 0.1 become dense (tau = 1, theta = 1).

Differences from the release: all heads of a layer are searched in lockstep (one kernel
call evaluates per-head hyper-parameters), and the dense reference and the sparse kernel
both use exact causal masking (the release's SageAttention-2 path does not, see
``reference.py``).

Usage (inputs are ``TRTLLM_SPARGE_DUMP_DIR`` files written by ``SpargeFmha``)::

    python -m tensorrt_llm._torch.attention.backends.sparse.sparge.calibrate \
        --dump-dir DIR --out calib.json [--l1 0.08 --pv-l1 0.09]
"""

import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict
from typing import Dict, List

import torch
import torch.nn.functional as F

from .fa4 import FA4_BLOCK_K, FA4_BLOCK_Q, fa4_block_sparse_attention
from .kernels import SpargeBatchLayout, sparge_attention, sparge_predict

GRANULARITY = 16


def _dense_causal(q, k, v, sm_scale):
    """Dense causal attention per sequence (q [L, Hq, D], k/v [L, Hkv, D]) -> [L, Hq, D]."""
    group = q.shape[1] // k.shape[1]
    qh = q.transpose(0, 1)[None]
    kh = k.transpose(0, 1).repeat_interleave(group, 0)[None]
    vh = v.transpose(0, 1).repeat_interleave(group, 0)[None]
    return F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=sm_scale)[0].transpose(
        0, 1
    )


def _per_head_l1(o, o_ref):
    """Relative L1 per head over tokens and channels: [Hq]."""
    diff = (o.float() - o_ref.float()).abs().sum(dim=(0, 2))
    return diff / o_ref.float().abs().sum(dim=(0, 2)).clamp_min(1e-12)


class _Evaluator:
    """Runs SpargeAttn on one calibration sample with per-head hyper-parameters."""

    def __init__(self, q, k, v, sm_scale, block_q=128, block_k=64, exact_selection=True):
        self.exact_selection = exact_selection
        self.q, self.k, self.v = q, k, v
        self.sm_scale = sm_scale
        self.layout = SpargeBatchLayout.build(
            [q.shape[0]], q.device, block_q=block_q, block_k=block_k
        )
        self.ref = _dense_causal(q, k, v, sm_scale)
        self.valid = self.layout.valid_blocks(True)

    def run(self, theta, tau, pvth=None):
        lut, lut_len = sparge_predict(
            self.q,
            self.k,
            self.layout,
            simthreshd1=theta,
            cdfthreshd=tau,
            is_causal=True,
            attention_sink=False,
            exact_selection=self.exact_selection,
        )
        if (self.layout.block_q, self.layout.block_k) == (FA4_BLOCK_Q, FA4_BLOCK_K):
            # calibrate the FA4 path with the kernel it deploys (stage 1 only)
            o = fa4_block_sparse_attention(
                self.q, self.k, self.v, lut, lut_len, self.layout, sm_scale=self.sm_scale
            )
        else:
            o = sparge_attention(
                self.q,
                self.k,
                self.v,
                lut,
                lut_len,
                self.layout,
                pvthreshd=pvth,
                is_causal=True,
                sm_scale=self.sm_scale,
            )
        qk_sparsity = 1.0 - lut_len.sum(0).float() / self.valid  # stage-1 sparsity per head
        return _per_head_l1(o, self.ref), qk_sparsity


def _search_tau(ev: _Evaluator, theta, l1_budget, delta=0.001):
    num_heads = theta.numel()
    dev = theta.device
    lo = torch.zeros(num_heads, device=dev)
    hi = torch.ones(num_heads, device=dev)
    cur = torch.full((num_heads,), 0.1, device=dev)
    sparsity = torch.zeros(num_heads, device=dev)
    while bool((hi - lo > delta).any()):
        active = hi - lo > delta
        l1, sp = ev.run(theta, cur.clamp(1e-6, 1.0))
        sparsity = torch.where(active, sp, sparsity)
        ok = l1 < l1_budget
        new_hi = torch.where(active & ok, cur, hi)
        new_lo = torch.where(active & ~ok, cur, lo)
        cur = torch.where(active & ok, (cur + lo) / 2, torch.where(active, (cur + hi) / 2, cur))
        lo, hi = new_lo, new_hi
    cur = torch.where(cur > 1 - delta, torch.ones_like(cur), cur)
    return cur, sparsity


def _search_pv(ev: _Evaluator, theta, tau, l1_budget, delta=0.1):
    num_heads = theta.numel()
    dev = theta.device
    lo = torch.zeros(num_heads, device=dev)
    hi = torch.full((num_heads,), 50.0, device=dev)
    cur = torch.full((num_heads,), 20.0, device=dev)
    while bool((hi - lo > delta).any()):
        active = hi - lo > delta
        l1, _ = ev.run(theta, tau, cur)
        ok = l1 < l1_budget
        new_hi = torch.where(active & ok, cur, hi)
        new_lo = torch.where(active & ~ok, cur, lo)
        cur = torch.where(active & ok, (cur + lo) / 2, torch.where(active, (cur + hi) / 2, cur))
        lo, hi = new_lo, new_hi
    return cur


def calibrate_layer(
    samples,
    sm_scale,
    l1: float,
    pv_l1: float,
    tune_pv: bool = True,
    block_q: int = 128,
    block_k: int = 64,
    exact_selection: bool = True,
) -> Dict[str, List[float]]:
    """samples: list of (q [L, Hq, D], k, v) of one layer. Returns per-head hyper-parameters."""
    num_heads = samples[0][0].shape[1]
    dev = samples[0][0].device
    points = defaultdict(list)  # head -> [(theta, tau, pv, sparsity)]
    for q, k, v in samples:
        ev = _Evaluator(q, k, v, sm_scale, block_q, block_k, exact_selection)
        alive = torch.ones(num_heads, dtype=torch.bool, device=dev)
        for g in range(-GRANULARITY, GRANULARITY):
            theta = torch.full((num_heads,), g / GRANULARITY, device=dev)
            tau, sparsity = _search_tau(ev, theta, l1)
            pv = _search_pv(ev, theta, tau, pv_l1) if tune_pv else torch.full_like(tau, 20.0)
            for h in range(num_heads):
                if alive[h]:
                    points[h].append(
                        (g / GRANULARITY, float(tau[h]), float(pv[h]), float(sparsity[h]))
                    )
            alive &= sparsity >= 0.1  # the release stops raising theta once sparsity < 0.1
            if not bool(alive.any()):
                break
        del ev
    out = {"simthreshd1": [], "cdfthreshd": [], "pvthreshd": [], "calib_sparsity": []}
    for h in range(num_heads):
        groups = defaultdict(list)
        for p in points[h]:
            groups[int((p[0] + 1.0) // (2.0 / GRANULARITY))].append(p)
        best = max(groups.values(), key=lambda grp: sum(x[3] for x in grp))
        theta_h = max(x[0] for x in best)
        tau_h = max(x[1] for x in best)
        pv_h = max(x[2] for x in best)
        mean_sp = sum(x[3] for x in best) / len(best)
        if mean_sp <= 0.1:  # not worth sparsifying: dense head
            theta_h, tau_h = 1.0, 1.0
        out["simthreshd1"].append(theta_h)
        out["cdfthreshd"].append(tau_h)
        out["pvthreshd"].append(pv_h)
        out["calib_sparsity"].append(mean_sp)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--l1", type=float, default=0.08)
    ap.add_argument("--pv-l1", type=float, default=0.09)
    ap.add_argument("--no-pv", action="store_true")
    ap.add_argument("--layers", default=None, help="comma-separated layer indices (default: all)")
    ap.add_argument("--max-samples", type=int, default=5)
    ap.add_argument("--block-q", type=int, default=128, help="128 (reference) or 256 (fa4 path)")
    ap.add_argument("--block-k", type=int, default=64, help="64 (reference) or 128 (fa4 path)")
    ap.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="only use dumped sequences of exactly this length (skips warmup forwards)",
    )
    ap.add_argument(
        "--selection",
        default="release",
        choices=["release", "fp32"],
        help="TopCdf numerics to calibrate for (must match the deployed 'selection')",
    )
    args = ap.parse_args()
    if args.pv_l1 <= args.l1:
        raise ValueError("pv_l1 must exceed l1 (as in the release)")

    files = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(args.dump_dir, "layer*_call*.pt"))):
        files[int(re.search(r"layer(\d+)_", os.path.basename(f)).group(1))].append(f)
    layers = sorted(files) if args.layers is None else [int(x) for x in args.layers.split(",")]
    result = {
        "meta": {
            "l1": args.l1,
            "pv_l1": args.pv_l1,
            "tune_pv": not args.no_pv,
            "granularity": GRANULARITY,
            "block_q": args.block_q,
            "block_k": args.block_k,
            "selection": args.selection,
        },
        "layers": {},
    }
    if os.path.exists(args.out):
        result = json.load(open(args.out))
    for layer in layers:
        if str(layer) in result["layers"]:
            continue
        samples = []
        for f in files[layer]:
            d = torch.load(f)
            s0 = 0
            for n in d["seq_lens"]:
                if args.seq_len is None or n == args.seq_len:
                    samples.append(
                        (
                            d["q"][s0 : s0 + n].cuda(),
                            d["k"][s0 : s0 + n].cuda(),
                            d["v"][s0 : s0 + n].cuda(),
                        )
                    )
                s0 += n
        samples = samples[: args.max_samples]
        sm_scale = 1.0 / math.sqrt(samples[0][0].shape[-1])
        res = calibrate_layer(
            samples,
            sm_scale,
            args.l1,
            args.pv_l1,
            tune_pv=not args.no_pv,
            block_q=args.block_q,
            block_k=args.block_k,
            exact_selection=args.selection == "release",
        )
        result["layers"][str(layer)] = res
        print(
            f"layer {layer}: mean calib sparsity {sum(res['calib_sparsity']) / len(res['calib_sparsity']):.3f}",
            flush=True,
        )
        json.dump(result, open(args.out, "w"), indent=1)
        del samples
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
