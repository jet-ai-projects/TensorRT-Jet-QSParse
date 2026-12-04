#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline TriAttention (arXiv 2604.04921) calibration for the TensorRT-LLM integration.

Runs HF forward passes over calibration text with a forward pre-hook on every attention
module, accumulates per (layer, head, band) statistics of the query that ENTERS attention
and writes:

* ``--output`` (always): flat layout ``E_q`` complex64 [L, H, F], ``E_q_norm`` float32
  [L, H, F] (= mean |q_f|, the official ``q_abs_mean``), the band table (``omega``,
  ``freq_scale_sq``, ``band_dims``, ``head_dim``, ``rotary_dim``), ``layer_ids`` and
  ``meta``. Rows of layers without attention (mamba / linear attention) stay zero.
* ``--official-output`` (optional): the paper's ``{metadata, stats}`` layout written by
  ``scripts/calibrate.py`` / ``pruning_utils.save_head_frequency_stats``; only for
  half-style full-rotary band tables (the layout has no notion of pass-through bands).
* ``--summary-json`` (optional): premise summary built on the mean resultant length
  ``R = |E q_f| / E|q_f|`` per (layer, head, band), split rotary vs non-rotary bands.

Query capture (``--qpath``):

* ``actual`` (default) -- the query the model really uses: a gated ``q_proj``
  (``out_features == 2 * H * D``, Qwen3.5/3.6) is split exactly like the HF module,
  ``q_norm`` is applied when the module has one, and the pre-RoPE query is taken. No
  rotation round trip.
* ``official`` -- reproduces ``scripts/calibrate.py`` bit for bit on a full-rotary model:
  raw ``q_proj`` output (NO ``q_norm``), rotate with the model's own rotary module in the
  model dtype at positions ``arange(seq_len)`` times ``attention_scaling``, then invert the
  rotation with the official ``_invert_rope``. A gated projection is still split off
  (the official script cannot run on such a model at all: its ``view`` to ``[B, S, H, D]``
  fails on the ``2 * H * D`` wide projection). On a partial-rotary model the round trip
  covers the rotary slice only (the rotary module's ``cos`` width); on a NoPE model with
  no rotary module it is skipped. The band table only decides the pairing, so a
  ``--rotary-dim`` override never changes the round trip.

Statistics follow the official ``_to_complex_pairs``: the query is cast to float32 first,
band f is ``q[..., d0_f] + i q[..., d1_f]`` with ``(d0_f, d1_f) = band_dims[f]`` from
``tri_bands.band_table_from_config`` (half-style pairs ``(f, f + D/2)`` on full-rotary
models, rotary pairs followed by pass-through pairs otherwise). The hook keeps only running
sums (complex128 / float64) and token counts per (layer, head); means are token-weighted
across traces.

``tri_bands`` is loaded without importing ``tensorrt_llm`` by mounting the
``.../kv_cache_compression/triattention`` directory as a synthetic package (same trick as
``tests/unittest/_torch/kv_cache_compression/tri_cpu_shim.py``); override the directory
with ``--tri-dir`` or ``TRI_BANDS_DIR``.

Usage
-----
    python3 examples/kv_cache_compression/calibrate_triattention.py --model <hf_path> --inputs a.txt b.jsonl \
        --output flat.pt [--official-output official.pt] [--summary-json summary.json] \
        [--qpath actual|official] [--max-length 32768] [--max-traces N] [--chat-template] \
        [--rotary-dim R] [--device cuda] [--dtype bfloat16|float32|float16] \
        [--attn-implementation sdpa] [--seed 0] [--tri-dir DIR]

Inputs: ``.txt`` = one trace per file; ``.jsonl`` = one trace per line, either
``{"text": ...}`` or ``{"prompt": ..., "response": ...}`` (rendered through the chat
template with ``--chat-template``, plain concatenation otherwise). Batch size is 1.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
import time
import types
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np
import torch

__all__ = [
    "AttentionSite",
    "calibrate",
    "capture_query",
    "find_attention_modules",
    "find_rotary_module",
    "iter_traces",
    "load_tri_bands",
    "main",
    "premise_summary",
]

TOOL_VERSION = "1.0"
_DEFAULT_TRI_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "tensorrt_llm",
    "_torch",
    "kv_cache_compression",
    "triattention",
)
_SHIM_PKG = "tri_calib_bands_pkg"
_CHUNK_TOKENS = 2048  # tokens per accumulation chunk (bounds the complex128 temporaries)
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}
_QPATHS = ("actual", "official")


def _log(msg: str) -> None:
    print(f"[calibrate_tri] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Band table without tensorrt_llm (mirrors tests/.../tri_cpu_shim.py)
# ---------------------------------------------------------------------------


def load_tri_bands(tri_dir: Optional[str] = None):
    """Import ``tri_bands`` from the triattention directory mounted as a synthetic package."""
    tri_dir = os.path.abspath(tri_dir or os.environ.get("TRI_BANDS_DIR") or _DEFAULT_TRI_DIR)
    if not os.path.isfile(os.path.join(tri_dir, "tri_bands.py")):
        raise FileNotFoundError(
            f"tri_bands.py not found in {tri_dir}; pass --tri-dir or set TRI_BANDS_DIR"
        )
    pkg = sys.modules.get(_SHIM_PKG)
    if pkg is None or list(getattr(pkg, "__path__", [])) != [tri_dir]:
        pkg = types.ModuleType(_SHIM_PKG)
        pkg.__path__ = [tri_dir]
        sys.modules[_SHIM_PKG] = pkg
        sys.modules.pop(f"{_SHIM_PKG}.tri_bands", None)
    return importlib.import_module(f"{_SHIM_PKG}.tri_bands")


# ---------------------------------------------------------------------------
# Helpers copied verbatim from the official scripts/calibrate.py (half style only)
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _invert_rope(
    rotated: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, scale: float
) -> torch.Tensor:
    if scale == 0:
        raise ValueError("attention scaling factor must be non-zero")
    scale_t = torch.tensor(scale, device=rotated.device, dtype=rotated.dtype)
    base = rotated / scale_t
    cos_unit = cos / scale_t
    sin_unit = sin / scale_t
    return base * cos_unit - _rotate_half(base) * sin_unit


def _official_roundtrip(
    q: torch.Tensor, rotary: torch.nn.Module, hidden_dtype: torch.dtype
) -> torch.Tensor:
    """Official rotate-then-invert on ``q [B, H, S, D]`` with the model's rotary at ``arange(S)``.

    Identical op sequence to ``scripts/calibrate.py`` (hook + ``_invert_rope``) on a
    full-rotary model; on a partial-rotary model only the first ``cos.shape[-1]`` dims are
    rotated (HF ``apply_rotary_pos_emb`` with ``q_pass``), the rest pass through.
    """
    _, _, seq_len, head_dim = q.shape
    pos_ids = torch.arange(seq_len, device=q.device).unsqueeze(0)
    probe = torch.zeros(1, seq_len, head_dim, device=q.device, dtype=hidden_dtype)
    cos, sin = rotary(probe, pos_ids)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rot = int(cos.shape[-1])
    if rot > head_dim or rot % 2:
        raise RuntimeError(f"rotary module produced cos of width {rot} for head_dim {head_dim}")
    scale = float(getattr(rotary, "attention_scaling", 1.0))
    q_rot, q_pass = (q, None) if rot == head_dim else (q[..., :rot], q[..., rot:])
    q_rot = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    q_rot = q_rot * scale
    q_base = _invert_rope(q_rot, cos, sin, scale)
    if q_pass is not None:
        q_base = torch.cat([q_base, q_pass], dim=-1)
    return q_base


# ---------------------------------------------------------------------------
# Module discovery
# ---------------------------------------------------------------------------


@dataclass
class AttentionSite:
    layer: int
    name: str
    module: torch.nn.Module
    gated: bool
    has_q_norm: bool
    rotary: Optional[torch.nn.Module]  # only set for --qpath official
    rotary_name: Optional[str] = None


def find_attention_modules(model: torch.nn.Module) -> list[tuple[int, str, torch.nn.Module]]:
    """(layer_idx, name, module) of every attention module, sorted by layer.

    An attention module has ``q_proj``, ``k_proj`` and ``head_dim`` attributes, a class name
    ending with ``Attention`` and a ``layers.<i>.`` component in its module name. Vision
    towers and MTP heads are skipped.
    """
    found: dict[int, tuple[str, torch.nn.Module]] = {}
    for name, mod in model.named_modules():
        if not type(mod).__name__.endswith("Attention"):
            continue
        if not all(hasattr(mod, attr) for attr in ("q_proj", "k_proj", "head_dim")):
            continue
        low = name.lower()
        if "visual" in low or "vision" in low or low.startswith("mtp") or ".mtp." in low:
            continue
        match = _LAYER_RE.search(name)
        if match is None:
            _log(f"skipping attention module without a 'layers.<i>.' path component: {name}")
            continue
        idx = int(match.group(1))
        if idx in found:
            raise RuntimeError(
                f"two attention modules map to layer {idx}: {found[idx][0]} and {name}"
            )
        found[idx] = (name, mod)
    if not found:
        raise RuntimeError(
            "no attention module found: expected modules with q_proj/k_proj/head_dim attributes, "
            "a class name ending in 'Attention' and a 'layers.<i>.' path component (searched "
            f"{sum(1 for _ in model.named_modules())} modules of {type(model).__name__})"
        )
    return [(idx, name, mod) for idx, (name, mod) in sorted(found.items())]


def find_rotary_module(
    model: torch.nn.Module, attn_module: Optional[torch.nn.Module] = None
) -> tuple[Optional[str], Optional[torch.nn.Module]]:
    """The attention's own ``rotary_emb`` if any, else the first text rotary of the model."""
    own = getattr(attn_module, "rotary_emb", None) if attn_module is not None else None
    if isinstance(own, torch.nn.Module):
        return "<attention>.rotary_emb", own
    for name, mod in model.named_modules():
        low = name.lower()
        if "visual" in low or "vision" in low:
            continue
        if hasattr(mod, "inv_freq") and hasattr(mod, "attention_scaling"):
            return name, mod
    return None, None


# ---------------------------------------------------------------------------
# Query capture and accumulation
# ---------------------------------------------------------------------------


def capture_query(
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    *,
    qpath: str,
    num_heads: int,
    head_dim: int,
    rotary: Optional[torch.nn.Module] = None,
) -> torch.Tensor:
    """Return the pre-RoPE query ``[B, H, S, D]`` of ``module`` for ``hidden_states [B, S, C]``."""
    if qpath not in _QPATHS:
        raise ValueError(f"qpath must be one of {_QPATHS}, got {qpath!r}")
    if hidden_states.ndim != 3:
        raise RuntimeError(f"expected hidden_states [B, S, C], got {tuple(hidden_states.shape)}")
    bsz, q_len, _ = hidden_states.shape
    proj = module.q_proj(hidden_states)
    width = int(proj.shape[-1])
    if width == 2 * num_heads * head_dim:
        # Qwen3.5/3.6: gated projection, gate split exactly like Qwen3_5MoeAttention.forward
        q, _gate = torch.chunk(proj.view(bsz, q_len, -1, head_dim * 2), 2, dim=-1)
        q = q.reshape(bsz, q_len, num_heads, head_dim)
    elif width == num_heads * head_dim:
        q = proj.view(bsz, q_len, num_heads, head_dim)
    else:
        raise RuntimeError(
            f"q_proj width {width} is neither H*D={num_heads * head_dim} nor 2*H*D "
            f"({type(module).__name__}, num_heads={num_heads}, head_dim={head_dim})"
        )
    if qpath == "actual":
        q_norm = getattr(module, "q_norm", None)
        if isinstance(q_norm, torch.nn.Module):
            q = q_norm(q)
        q = q.transpose(1, 2)
    else:
        q = q.transpose(1, 2)
        if rotary is not None:
            q = _official_roundtrip(q, rotary, hidden_states.dtype)
    if q.shape[-1] != head_dim or q.shape[1] != num_heads:
        raise RuntimeError(
            f"captured query has shape {tuple(q.shape)}, expected [B, {num_heads}, S, {head_dim}]"
        )
    return q


class _LayerAccumulator:
    """Running sums per head: sum q_f (complex128), sum |q_f| (float64), token count."""

    def __init__(self, num_heads: int, num_bands: int) -> None:
        self.sum_q = torch.zeros(num_heads, num_bands, dtype=torch.complex128)
        self.sum_abs = torch.zeros(num_heads, num_bands, dtype=torch.float64)
        self.count = 0
        self.calls = 0

    def add(self, q: torch.Tensor, d0: torch.Tensor, d1: torch.Tensor) -> None:
        d0 = d0.to(q.device)
        d1 = d1.to(q.device)
        for b in range(q.shape[0]):
            seq_len = q.shape[2]
            for s0 in range(0, seq_len, _CHUNK_TOKENS):
                chunk = q[b, :, s0 : s0 + _CHUNK_TOKENS, :].to(
                    torch.float32
                )  # official: cast first
                qf = torch.complex(
                    chunk.index_select(-1, d0), chunk.index_select(-1, d1)
                )  # [H, s, F]
                self.sum_q += qf.to(torch.complex128).sum(dim=1).cpu()
                self.sum_abs += qf.abs().to(torch.float64).sum(dim=1).cpu()
            self.count += seq_len
        self.calls += 1


def _make_hook(
    site: AttentionSite,
    acc: _LayerAccumulator,
    *,
    qpath: str,
    num_heads: int,
    head_dim: int,
    d0: torch.Tensor,
    d1: torch.Tensor,
) -> Callable:
    def hook(module, args, kwargs):
        hidden_states = args[0] if args else kwargs.get("hidden_states")
        if hidden_states is None:
            raise RuntimeError(f"{site.name}: hidden_states not found among the hook inputs")
        with torch.no_grad():
            q = capture_query(
                module,
                hidden_states,
                qpath=qpath,
                num_heads=num_heads,
                head_dim=head_dim,
                rotary=site.rotary,
            )
            acc.add(q, d0, d1)
        return None

    return hook


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def iter_traces(
    inputs: Sequence[str], *, tokenizer: Any, chat_template: bool
) -> Iterator[tuple[str, bool]]:
    """Yield ``(text, templated)`` per trace. ``.txt`` = one trace per file, ``.jsonl`` = one per line."""
    for path in inputs:
        if path.endswith(".jsonl"):
            with open(path, encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        raise ValueError(f"{path}:{lineno}: expected a JSON object")
                    if "text" in obj:
                        yield str(obj["text"]), False
                    elif "prompt" in obj:
                        prompt = str(obj["prompt"])
                        response = str(obj.get("response", ""))
                        if chat_template:
                            messages = [
                                {"role": "user", "content": prompt},
                                {"role": "assistant", "content": response},
                            ]
                            yield tokenizer.apply_chat_template(messages, tokenize=False), True
                        else:
                            yield prompt + response, False
                    else:
                        raise ValueError(
                            f"{path}:{lineno}: expected a 'text' or 'prompt'/'response' record, got keys {sorted(obj)}"
                        )
        else:
            with open(path, encoding="utf-8") as fh:
                yield fh.read(), False


def _encode(tokenizer: Any, text: str, templated: bool, max_length: int) -> torch.Tensor:
    # Plain text: identical call to the official script (tokenizer.encode with truncation).
    # Chat-template text already carries its special tokens.
    return tokenizer.encode(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=not templated,
    )


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def premise_summary(
    E_q: torch.Tensor, E_q_norm: torch.Tensor, layer_ids: Sequence[int], table: Any
) -> dict:
    """Mean resultant length R = |E q_f| / E|q_f| statistics, split rotary / non-rotary bands."""
    eq = E_q.detach().cpu().numpy()
    en = E_q_norm.detach().cpu().numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(en > 0, np.abs(eq) / np.where(en > 0, en, 1.0), 0.0)
    rot = int(table.num_rotary_bands)
    num_bands = int(table.num_bands)
    groups = {
        "all": slice(0, num_bands),
        "rotary": slice(0, rot),
        "nonrotary": slice(rot, num_bands),
    }

    def stats(sel: np.ndarray) -> dict:
        if sel.size == 0:
            return {"count": 0, "mean_R": None, "frac_R_gt_0.9": None, "frac_R_gt_0.95": None}
        return {
            "count": int(sel.size),
            "mean_R": float(sel.mean()),
            "frac_R_gt_0.9": float((sel > 0.9).mean()),
            "frac_R_gt_0.95": float((sel > 0.95).mean()),
        }

    layer_ids = [int(i) for i in layer_ids]
    per_layer = {
        str(layer): {name: stats(R[layer, :, sl]) for name, sl in groups.items()}
        for layer in layer_ids
    }
    overall = {name: stats(R[layer_ids][:, :, sl]) for name, sl in groups.items()}
    return {
        "band_kind": table.kind,
        "head_dim": int(table.head_dim),
        "rotary_dim": int(table.rotary_dim),
        "num_bands": num_bands,
        "num_rotary_bands": rot,
        "layer_ids": layer_ids,
        "per_layer": per_layer,
        "overall": overall,
    }


def _official_payload(
    E_q: torch.Tensor,
    E_q_norm: torch.Tensor,
    layer_ids: Sequence[int],
    num_heads: int,
    *,
    num_traces: int,
    num_tokens: int,
    head_dim: int,
    dtype_name: str,
    chat_template: bool,
    attn_implementation: str,
    rope_type: str,
    qpath: str,
    model: str,
) -> dict:
    sampled_heads = [[int(layer), int(head)] for layer in layer_ids for head in range(num_heads)]
    stats: dict[str, dict[str, torch.Tensor]] = {}
    for layer, head in sampled_heads:
        stats[f"layer{layer:02d}_head{head:02d}"] = {
            "q_mean_real": E_q[layer, head].real.to(torch.float32).contiguous().cpu(),
            "q_mean_imag": E_q[layer, head].imag.to(torch.float32).contiguous().cpu(),
            "q_abs_mean": E_q_norm[layer, head].to(torch.float32).contiguous().cpu(),
        }
    metadata = {
        "num_traces": int(num_traces),
        "head_dim": int(head_dim),
        "dtype": dtype_name,
        "use_chat_template": bool(chat_template),
        "system_prompt": "",
        "attn_implementation": attn_implementation,
        "rope_style": "half",
        "rope_type": rope_type,
        "sampled_heads": sampled_heads,
        # extras (ignored by the paper's loader, which only reads sampled_heads)
        "qpath": qpath,
        "num_tokens": int(num_tokens),
        "model": model,
        "calibrator": f"calibrate_tri {TOOL_VERSION}",
    }
    return {"metadata": metadata, "stats": stats}


def _ensure_parent(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def calibrate(
    model: str,
    inputs: Sequence[str],
    output: str,
    *,
    official_output: Optional[str] = None,
    summary_json: Optional[str] = None,
    qpath: str = "actual",
    max_length: int = 32768,
    max_traces: Optional[int] = None,
    chat_template: bool = False,
    rotary_dim: Optional[int] = None,
    device: str = "cuda",
    dtype: str | torch.dtype = "bfloat16",
    attn_implementation: str = "sdpa",
    seed: int = 0,
    tri_dir: Optional[str] = None,
    trust_remote_code: bool = False,
) -> dict:
    """Run the calibration and write the requested files; returns the payloads.

    Returns ``{"flat": <flat payload>, "summary": <summary dict>, "official": <payload or
    None>, "official_skip_reason": <str or None>}``.
    """
    if qpath not in _QPATHS:
        raise ValueError(f"qpath must be one of {_QPATHS}, got {qpath!r}")
    if not inputs:
        raise ValueError("at least one input file is required")
    for path in inputs:
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
    if isinstance(dtype, torch.dtype):
        torch_dtype = dtype
        dtype_name = str(dtype).replace("torch.", "")
    else:
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_DTYPES)}, got {dtype!r}")
        torch_dtype = _DTYPES[dtype]
        dtype_name = dtype

    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(int(seed))
    tri_bands = load_tri_bands(tri_dir)

    t_start = time.time()
    _log(
        f"loading config/tokenizer/model from {model} (dtype={dtype_name}, device={device}, attn={attn_implementation})"
    )
    config = AutoConfig.from_pretrained(model, trust_remote_code=trust_remote_code)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    num_layers = int(text_config.num_hidden_layers)
    num_heads = int(text_config.num_attention_heads)
    num_kv_heads = int(getattr(text_config, "num_key_value_heads", None) or num_heads)
    head_dim = getattr(text_config, "head_dim", None)
    if head_dim is None:
        head_dim = int(text_config.hidden_size) // num_heads
    head_dim = int(head_dim)
    table = tri_bands.band_table_from_config(text_config, head_dim=head_dim, rotary_dim=rotary_dim)
    num_bands = int(table.num_bands)
    _log(
        f"band table: kind={table.kind} head_dim={table.head_dim} rotary_dim={table.rotary_dim} "
        f"bands={num_bands} rotary_bands={table.num_rotary_bands} rope_type={table.rope_type} "
        f"rope_theta={table.rope_theta}"
        + (f" (rotary_dim override {rotary_dim})" if rotary_dim is not None else "")
    )

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
    if chat_template and getattr(tokenizer, "chat_template", None) is None:
        raise RuntimeError("--chat-template requested but the tokenizer has no chat template")
    hf_model = AutoModelForCausalLM.from_pretrained(
        model,
        dtype=torch_dtype,
        device_map=device,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
    )
    hf_model.eval()
    input_device = hf_model.get_input_embeddings().weight.device
    _log(
        f"model {type(hf_model).__name__} loaded in {time.time() - t_start:.1f}s; inputs go to {input_device}"
    )

    # --- attention sites -------------------------------------------------
    sites: list[AttentionSite] = []
    for layer_idx, name, mod in find_attention_modules(hf_model):
        if layer_idx >= num_layers:
            raise RuntimeError(f"{name}: layer index {layer_idx} >= num_hidden_layers {num_layers}")
        q_proj = mod.q_proj
        width = getattr(q_proj, "out_features", None)
        gated = width is not None and int(width) == 2 * num_heads * head_dim
        rotary_name, rotary = (None, None)
        if qpath == "official":
            rotary_name, rotary = find_rotary_module(hf_model, mod)
        sites.append(
            AttentionSite(
                layer=layer_idx,
                name=name,
                module=mod,
                gated=gated,
                has_q_norm=isinstance(getattr(mod, "q_norm", None), torch.nn.Module),
                rotary=rotary,
                rotary_name=rotary_name,
            )
        )
    _log(
        f"attention sites: {len(sites)} of {num_layers} layers, num_heads={num_heads}, head_dim={head_dim}"
    )
    for site in sites:
        extra = ""
        if qpath == "official":
            extra = (
                f" rotary={site.rotary_name}"
                if site.rotary is not None
                else " rotary=None (round trip skipped)"
            )
        _log(
            f"  layer {site.layer:3d} {site.name} ({type(site.module).__name__}) "
            f"gated={site.gated} q_norm={site.has_q_norm}{extra}"
        )
    if qpath == "official" and table.kind != "nope" and any(site.rotary is None for site in sites):
        raise RuntimeError(
            "--qpath official needs the model's rotary module for the rotate/invert round trip "
            "but none was found (looked for attention.rotary_emb, then any module with inv_freq + attention_scaling)"
        )
    if qpath == "official" and any(site.gated for site in sites):
        _log(
            "note: gated q_proj detected; the official script cannot run on this model at all, "
            "the gate is split off exactly like the HF module and q_norm is NOT applied"
        )

    # --- hooks -----------------------------------------------------------
    d0 = table.band_dims[:, 0].clone()
    d1 = table.band_dims[:, 1].clone()
    accs = {site.layer: _LayerAccumulator(num_heads, num_bands) for site in sites}
    handles = [
        site.module.register_forward_pre_hook(
            _make_hook(
                site,
                accs[site.layer],
                qpath=qpath,
                num_heads=num_heads,
                head_dim=head_dim,
                d0=d0,
                d1=d1,
            ),
            with_kwargs=True,
        )
        for site in sites
    ]

    # --- traces ----------------------------------------------------------
    total_tokens = 0
    num_traces = 0
    num_skipped = 0
    try:
        for trace_idx, (text, templated) in enumerate(
            iter_traces(inputs, tokenizer=tokenizer, chat_template=chat_template)
        ):
            if max_traces is not None and num_traces >= max_traces:
                _log(f"--max-traces {max_traces} reached, stopping")
                break
            input_ids = _encode(tokenizer, text, templated, max_length)
            seq_len = int(input_ids.shape[1])
            if seq_len == 0:
                num_skipped += 1
                _log(f"trace {trace_idx}: empty after tokenization, skipped")
                continue
            t0 = time.time()
            with torch.no_grad():
                hf_model(input_ids=input_ids.to(input_device), use_cache=False)
            total_tokens += seq_len
            num_traces += 1
            _log(
                f"trace {trace_idx} done: tokens={seq_len} (templated={templated}) "
                f"cumulative traces={num_traces} tokens={total_tokens} [{time.time() - t0:.1f}s]"
            )
    finally:
        for handle in handles:
            handle.remove()

    if num_traces == 0:
        raise RuntimeError("no non-empty trace was processed")
    for site in sites:
        acc = accs[site.layer]
        if acc.count != total_tokens:
            raise RuntimeError(
                f"layer {site.layer} ({site.name}) accumulated {acc.count} tokens over {acc.calls} calls, "
                f"expected {total_tokens} (one hook call per trace)"
            )
        if acc.calls != num_traces:
            raise RuntimeError(
                f"layer {site.layer} hook fired {acc.calls} times for {num_traces} traces"
            )

    # --- reduce ----------------------------------------------------------
    layer_ids = [site.layer for site in sites]
    E_q = torch.zeros(num_layers, num_heads, num_bands, dtype=torch.complex64)
    E_q_norm = torch.zeros(num_layers, num_heads, num_bands, dtype=torch.float32)
    for layer in layer_ids:
        acc = accs[layer]
        E_q[layer] = (acc.sum_q / acc.count).to(torch.complex64)
        E_q_norm[layer] = (acc.sum_abs / acc.count).to(torch.float32)

    layer_types = getattr(text_config, "layer_types", None)
    meta = {
        "model": model,
        "model_type": str(getattr(text_config, "model_type", getattr(config, "model_type", ""))),
        "tokens": int(total_tokens),
        "traces": int(num_traces),
        "traces_skipped_empty": int(num_skipped),
        "qpath": qpath,
        "dtype": dtype_name,
        "transformers_version": str(transformers.__version__),
        "torch_version": str(torch.__version__),
        "band_kind": table.kind,
        "rope_type": table.rope_type,
        "rope_theta": float(table.rope_theta),
        "chat_template": bool(chat_template),
        "attn_implementation": attn_implementation,
        "max_length": int(max_length),
        "max_traces": max_traces,
        "rotary_dim_override": rotary_dim,
        "num_hidden_layers": num_layers,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "layer_ids": [int(i) for i in layer_ids],
        "layer_types": list(layer_types) if layer_types is not None else None,
        "inputs": [os.path.abspath(p) for p in inputs],
        "seed": int(seed),
        "tool_version": TOOL_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    flat = {
        "E_q": E_q,
        "E_q_norm": E_q_norm,
        "omega": table.omega.clone().to(torch.float32),
        "freq_scale_sq": table.freq_scale_sq.clone().to(torch.float32),
        "band_dims": table.band_dims.clone().to(torch.int64),
        "head_dim": int(table.head_dim),
        "rotary_dim": int(table.rotary_dim),
        "layer_ids": torch.tensor(layer_ids, dtype=torch.int64),
        "meta": meta,
    }
    _ensure_parent(output)
    torch.save(flat, output)
    _log(
        f"wrote flat calibration to {output}: E_q {tuple(E_q.shape)} over {num_traces} traces / {total_tokens} tokens"
    )

    summary = premise_summary(E_q, E_q_norm, layer_ids, table)
    summary.update(
        {"tokens": int(total_tokens), "traces": int(num_traces), "qpath": qpath, "model": model}
    )
    if summary_json:
        _ensure_parent(summary_json)
        with open(summary_json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        _log(f"wrote summary to {summary_json}")
    overall = summary["overall"]
    _log(
        "premise: mean R all={all[mean_R]} rotary={rotary[mean_R]} nonrotary={nonrotary[mean_R]}; "
        "frac R>0.9 all={all[frac_R_gt_0.9]} frac R>0.95 all={all[frac_R_gt_0.95]}".format(
            **overall
        )
    )

    official = None
    official_skip_reason = None
    if official_output:
        if table.is_half_style_full_rotary:
            official = _official_payload(
                E_q,
                E_q_norm,
                layer_ids,
                num_heads,
                num_traces=num_traces,
                num_tokens=total_tokens,
                head_dim=head_dim,
                dtype_name=dtype_name,
                chat_template=chat_template,
                attn_implementation=attn_implementation,
                rope_type=table.rope_type,
                qpath=qpath,
                model=model,
            )
            _ensure_parent(official_output)
            torch.save(official, official_output)
            _log(
                f"wrote official-layout stats to {official_output} ({len(official['stats'])} heads)"
            )
        else:
            official_skip_reason = (
                f"official layout skipped: band table kind={table.kind} "
                f"(rotary_dim={table.rotary_dim} of head_dim={table.head_dim}) is not half-style full rotary; "
                "the {metadata, stats} layout cannot describe pass-through / NoPE bands"
            )
            _log(official_skip_reason)

    _log(f"done in {time.time() - t_start:.1f}s")
    return {
        "flat": flat,
        "summary": summary,
        "official": official,
        "official_skip_reason": official_skip_reason,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline TriAttention calibration: per (layer, head, band) query statistics "
            "from HF forward passes."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="HF model path or name")
    parser.add_argument(
        "--inputs",
        required=True,
        nargs="+",
        help=".txt (one trace per file) and/or .jsonl (one trace per line) files",
    )
    parser.add_argument("--output", required=True, help="flat calibration .pt (always written)")
    parser.add_argument(
        "--official-output",
        default=None,
        help="official {metadata, stats} .pt (full-rotary models only)",
    )
    parser.add_argument("--summary-json", default=None, help="premise summary .json")
    parser.add_argument("--qpath", choices=_QPATHS, default="actual", help="which query to capture")
    parser.add_argument(
        "--max-length", type=int, default=32768, help="truncate each trace to this many tokens"
    )
    parser.add_argument("--max-traces", type=int, default=None, help="stop after this many traces")
    parser.add_argument(
        "--chat-template",
        action="store_true",
        help="render jsonl prompt/response records through the chat template",
    )
    parser.add_argument(
        "--rotary-dim",
        type=int,
        default=None,
        help="override the band table's rotary width (0 = NoPE)",
    )
    parser.add_argument("--device", default="cuda", help="device_map passed to from_pretrained")
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="bfloat16")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help=(
            "load custom modeling code from the checkpoint (default: transformers built-in "
            "classes; Nemotron-H snapshots reference remote code that is not shipped)"
        ),
    )
    parser.add_argument(
        "--tri-dir",
        default=None,
        help="directory holding tri_bands.py (default: TRI_BANDS_DIR or this repository's tensorrt_llm tree)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    calibrate(
        args.model,
        args.inputs,
        args.output,
        official_output=args.official_output,
        summary_json=args.summary_json,
        qpath=args.qpath,
        max_length=args.max_length,
        max_traces=args.max_traces,
        chat_template=args.chat_template,
        rotary_dim=args.rotary_dim,
        device=args.device,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        seed=args.seed,
        tri_dir=args.tri_dir,
        trust_remote_code=args.trust_remote_code,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
