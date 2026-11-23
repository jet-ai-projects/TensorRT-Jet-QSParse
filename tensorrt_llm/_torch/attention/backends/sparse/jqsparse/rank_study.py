# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ranking-study dumps for Jet-QSparse (``JQS_DUMP_DIR=<dir>``, eager runs only).

Installed by the package ``__init__`` when ``JQS_DUMP_DIR`` is set: wraps ``module.jqs_decode_attention``,
forces ``return_selection`` and, on a schedule of decode steps, writes for each decode row the exact per-block
statistics of the scan and every candidate CHEAPER ranking, computed in float32 from the pool's NVFP4 K and the
packed Q. An offline analysis (not part of this release) measures how much of the exact
selection each cheaper ranking recovers (directly, and as the shortlist of a two-level scheme) and how fast the
selection drifts from step to step (the reuse period).

One file per (attention layer, decode step): ``<dir>/L<ordinal>_s<step>.pt`` = ``dict(layer, step, tau, cap,
rows=[...])``; per row ``req``, ``kv_len``, ``nb``, ``own`` (the kernel's selection ``[KV, nb]`` bool) and, each
``[KV, g, nb]`` (``mass`` fp32, the rest fp16):

* ``mass``   exact block attention mass (softmax over all keys, summed per 128-key block)
* ``lmax``   exact max logit per block (sm_scale applied)
* ``sub<s>`` block mass from every s-th key of the block (s = 2, 4, 8, 16), renormalised over the sampled keys:
  a scan that reads 1/s of the keys
* ``cen``    q . mean(K_b): one centroid row per block (1/128 of the scan's K traffic)
* ``cen16``  max over the block's eight 16-key sub-centroids of q . c (1/16)
* ``quest``  sum_d max(q_d min_d(b), q_d max_d(b)): Quest's upper bound on the block's max logit (2/128)
* ``quest16`` the same bound per 16-key sub-block, max over the block's eight (16/128 = 1/8, a tighter bound)
* ``cenrad`` q . c_b + |q| max_j |k_j - c_b|: the Cauchy-Schwarz bound on the block's max logit from its centroid
  and radius (1/128 + one scalar per block)

Schedule, per attention layer (layers numbered in the order they first decode): every step of a window of
``JQS_DUMP_WINDOW`` consecutive steps, one window every ``JQS_DUMP_PERIOD`` steps, at most ``JQS_DUMP_WINDOWS``
windows; rows with ``kv_len >= JQS_DUMP_MIN_LEN``, at most ``JQS_DUMP_MAX_ROWS`` rows per step.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from . import module as _M
from . import quant as Q
from .params import JQS_BLOCK

_DIR = os.environ["JQS_DUMP_DIR"]
_WINDOW = int(os.environ.get("JQS_DUMP_WINDOW", "24"))
_PERIOD = int(os.environ.get("JQS_DUMP_PERIOD", "256"))
_WINDOWS = int(os.environ.get("JQS_DUMP_WINDOWS", "6"))
_MIN_LEN = int(os.environ.get("JQS_DUMP_MIN_LEN", "4096"))
_MAX_ROWS = int(os.environ.get("JQS_DUMP_MAX_ROWS", "6"))
_STRIDES = (2, 4, 8, 16)
_layers: dict = {}  # pool base pointer -> [ordinal, decode steps seen]
os.makedirs(_DIR, exist_ok=True)


def _layer_state(pool):
    key = pool.u8.data_ptr()
    st = _layers.get(key)
    if st is None:
        st = [len(_layers), 0]
        _layers[key] = st
    return st


def block_scores(qhat: torch.Tensor, khat: torch.Tensor, sm_scale: float, kv_len: int) -> dict:
    """``qhat [KV, g, D]``, ``khat [KV, S, D]`` (float32) -> the per-block statistics, each ``[KV, g, nb]``."""
    kvh, g, d = qhat.shape
    nb = (kv_len + JQS_BLOCK - 1) // JQS_BLOCK
    pad = nb * JQS_BLOCK - kv_len
    logits = torch.einsum("cgd,csd->cgs", qhat, khat) * sm_scale
    p = torch.softmax(logits, -1)
    pb = F.pad(p, (0, pad)).view(kvh, g, nb, JQS_BLOCK)
    out = {"mass": pb.sum(-1)}
    out["lmax"] = F.pad(logits, (0, pad), value=float("-inf")).view(kvh, g, nb, JQS_BLOCK).amax(-1)
    for s in _STRIDES:
        ws = pb[..., ::s].sum(-1)
        out[f"sub{s}"] = ws / ws.sum(-1, keepdim=True).clamp_min(1e-30)
    valid = torch.zeros(nb * JQS_BLOCK, dtype=torch.bool, device=khat.device)
    valid[:kv_len] = True
    vb = valid.view(nb, JQS_BLOCK)
    kb = F.pad(khat, (0, 0, 0, pad)).view(kvh, nb, JQS_BLOCK, d)
    cnt = vb.sum(-1).clamp_min(1).to(khat.dtype)
    cen = (kb * vb[None, :, :, None]).sum(2) / cnt[None, :, None]  # [KV, nb, D]
    out["cen"] = torch.einsum("cgd,cbd->cgb", qhat, cen) * sm_scale
    v16 = vb.view(nb, 8, 16)
    c16 = v16.sum(-1).clamp_min(1).to(khat.dtype)
    cen16 = (kb.view(kvh, nb, 8, 16, d) * v16[None, :, :, :, None]).sum(3) / c16[None, :, :, None]
    s16 = torch.einsum("cgd,cbkd->cgbk", qhat, cen16) * sm_scale
    out["cen16"] = s16.masked_fill(~v16.any(-1)[None, None], float("-inf")).amax(-1)
    big = torch.finfo(khat.dtype).max
    kmin = kb.masked_fill(~vb[None, :, :, None], big).amin(2)  # [KV, nb, D]
    kmax = kb.masked_fill(~vb[None, :, :, None], -big).amax(2)
    qb = qhat[:, :, None, :]
    out["quest"] = torch.maximum(qb * kmin[:, None], qb * kmax[:, None]).sum(-1) * sm_scale
    # tighter bounds on the block's max logit: per 16-key sub-block min / max, and centroid + radius
    kb16 = kb.view(kvh, nb, 8, 16, d)
    m16 = v16[None, :, :, :, None]
    kmin16 = kb16.masked_fill(~m16, big).amin(3)  # [KV, nb, 8, D]
    kmax16 = kb16.masked_fill(~m16, -big).amax(3)
    q16 = qhat[:, :, None, None, :]  # [KV, g, 1, 1, D]
    b16 = torch.maximum(q16 * kmin16[:, None], q16 * kmax16[:, None]).sum(-1)  # [KV, g, nb, 8]
    out["quest16"] = b16.masked_fill(~v16.any(-1)[None, None], float("-inf")).amax(-1) * sm_scale
    rad = (kb - cen[:, :, None, :]).norm(dim=-1).masked_fill(~vb[None], 0.0).amax(-1)  # [KV, nb]
    out["cenrad"] = out["cen"] + qhat.norm(dim=-1)[:, :, None] * rad[:, None, :] * sm_scale
    return out


def _dump(pool, block_table, req_idx, kv_lens, sm_scale, sel, tau, cap) -> None:
    st = _layer_state(pool)
    ordinal, step = st
    st[1] = step + 1
    if step // _PERIOD >= _WINDOWS or step % _PERIOD >= _WINDOW:
        return
    kvh, d = pool.num_kv_heads, pool.head_dim
    h = sel["qc"].shape[1]
    g = h // kvh
    kvl, reqs = kv_lens.tolist(), req_idx.tolist()
    rows = []
    with torch.no_grad():
        for r in range(min(len(kvl), _MAX_ROWS)):
            if kvl[r] < _MIN_LEN:
                continue
            kc, ksc, kgs = _M._gather_rows(pool, block_table[reqs[r]], kvl[r], 0)
            khat = Q.nvfp4_unpack_reference(kc, ksc, kgs, dtype=torch.float32)  # [KV, S, D]
            qhat = Q.nvfp4_unpack_reference(sel["qc"][r], sel["qs"][r].view(torch.float8_e4m3fn), sel["qg"][r],
                                            dtype=torch.float32).view(kvh, g, d)
            scores = block_scores(qhat, khat, sm_scale, kvl[r])
            nb = scores["mass"].shape[-1]
            own = torch.zeros(kvh, nb, dtype=torch.bool, device=khat.device)
            cnt = sel["cnt"][r].tolist()
            for c in range(kvh):
                own[c, sel["idx"][r, c, :cnt[c]].long()] = True
            row = dict(req=reqs[r], kv_len=kvl[r], nb=nb, own=own.cpu())
            for k, v in scores.items():
                row[k] = (v.float() if k == "mass" else v.half()).cpu()
            rows.append(row)
            del khat, scores
    if rows:
        torch.save(dict(layer=ordinal, step=step, tau=None if tau is None else tau.float().cpu(),
                        cap=None if cap is None else cap.float().cpu(), rows=rows),
                   os.path.join(_DIR, f"L{ordinal:02d}_s{step:05d}.pt"))


_orig_decode = _M.jqs_decode_attention


def _decode_and_dump(q, pool, block_table, req_idx, kv_lens, *, sm_scale, output, sparse, tau=None, cap_tok=None,
                     return_selection=False, **kw):
    if not sparse or torch.cuda.is_current_stream_capturing():
        return _orig_decode(q, pool, block_table, req_idx, kv_lens, sm_scale=sm_scale, output=output, sparse=sparse,
                            tau=tau, cap_tok=cap_tok, return_selection=return_selection, **kw)
    out, sel = _orig_decode(q, pool, block_table, req_idx, kv_lens, sm_scale=sm_scale, output=output, sparse=sparse,
                            tau=tau, cap_tok=cap_tok, return_selection=True, **kw)
    _dump(pool, block_table, req_idx, kv_lens, sm_scale, sel, tau, cap_tok)
    return (out, sel) if return_selection else out


_M.jqs_decode_attention = _decode_and_dump
