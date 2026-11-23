# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in measurement of how good Quest's page choice actually is, on real activations.

Enabled only when ``QUEST_RECALL_DUMP`` names a file; otherwise every entry point here is a
no-op and nothing is computed, so the production path is unaffected.

WHAT IT MEASURES, and why these two numbers rather than a benchmark score:

  ``mass_retained``   fraction of the true softmax mass that lands on the selected pages. This is
                      the quantity that decides whether the output changes at all: Quest
                      renormalises over the selection, so retaining 0.99 of the mass means the
                      output is nearly the dense one regardless of which pages were picked.
  ``top_recall``      fraction of the oracle top-K pages (by true max logit) that Quest selected.
                      This is the paper's own Fig. 4 measurement ("recall rate of tokens with
                      Top-10 attention scores") and is what its accuracy claims rest on.

Both are computed against the EXACT attention over the same keys the layer just read, so they are
properties of the selector, not of a downstream benchmark -- which makes them attributable and
cheap, and they do not depend on whether the question was fed as prefill or as decode (the
Setup A / Setup B distinction that makes end-to-end passkey scores hard to compare).
"""

from __future__ import annotations

import json
import math
import os
import threading

import torch

_LOCK = threading.Lock()
_FH = None  # append handle, opened lazily IN THE RECORDING PROCESS
_COUNT = 0
_MAX_RECORDS = 200_000


def enabled() -> bool:
    return os.environ.get("QUEST_RECALL_DUMP") is not None


def _handle():
    """Append handle for THIS process.

    Records are written through rather than buffered because the model runs in a separate
    executor worker process: buffering in a module global would fill the worker's list while the
    driver flushes its own empty one, and the run would report zero records after a perfectly good
    pass. Line-sized writes to an O_APPEND handle interleave safely across processes.
    """
    global _FH
    if _FH is None:
        _FH = open(os.environ["QUEST_RECALL_DUMP"], "a", buffering=1)
    return _FH


@torch.no_grad()
def record_selection(
    *,
    layer_idx: int,
    q: torch.Tensor,  # [num_heads, head_dim] post-RoPE, the decoded token
    keys: torch.Tensor,  # [1, num_kv_heads, kv_len, head_dim] as the layer read them
    selected: torch.Tensor,  # [1, H, n_pages] bool, H is num_kv_heads or num_heads
    page_size: int,
    kv_len: int,
    oracle_k: int = 10,
) -> None:
    """Compare one sparse decode step against exact attention over the same keys."""
    global _COUNT
    if not enabled():
        return
    with _LOCK:
        if _COUNT >= _MAX_RECORDS:
            return

    num_heads, head_dim = q.shape
    kv_heads = keys.shape[1]
    rep = num_heads // kv_heads
    n_pages = selected.shape[-1]

    kq = keys[0].repeat_interleave(rep, dim=0) if rep > 1 else keys[0]  # [H_q, kv_len, D]
    logits = torch.einsum("hd,hld->hl", q.float(), kq.float()) / math.sqrt(head_dim)
    probs = torch.softmax(logits, dim=-1)  # exact attention over ALL keys

    pad = n_pages * page_size - kv_len
    if pad > 0:
        probs_p = torch.nn.functional.pad(probs, (0, pad))
        logits_p = torch.nn.functional.pad(logits, (0, pad), value=float("-inf"))
    else:
        probs_p, logits_p = probs, logits
    page_mass = probs_p.view(num_heads, n_pages, page_size).sum(-1)  # [H_q, n_pages]
    page_peak = logits_p.view(num_heads, n_pages, page_size).amax(-1)

    sel = selected[0]
    if sel.shape[0] != num_heads:  # per-KV-head selection -> expand
        sel = sel.repeat_interleave(rep, dim=0)

    mass = float((page_mass * sel).sum(-1).mean())
    k = min(oracle_k, n_pages)
    oracle = page_peak.topk(k, dim=-1).indices
    hit = sel.gather(1, oracle).float().mean()

    row = {
        "layer": int(layer_idx),
        "kv_len": int(kv_len),
        "pages": int(n_pages),
        "selected_pages": int(sel[0].sum()),
        "mass_retained": mass,
        "top_recall": float(hit),
        "pid": os.getpid(),
    }
    with _LOCK:
        _handle().write(json.dumps(row) + "\n")
        _COUNT += 1


def flush() -> int:
    """Close this process's handle and report how many rows IT wrote.

    The driver process normally wrote none -- the worker did -- so a 0 here is not evidence the
    run failed. Count the file's lines instead.
    """
    global _FH
    with _LOCK:
        if _FH is not None:
            _FH.flush()
            _FH.close()
            _FH = None
        return _COUNT


__all__ = ["enabled", "flush", "record_selection"]
