# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Band table: how a head dimension decomposes into TriAttention frequency bands.

TriAttention scores a key through its RoPE bands ``k_f = k[d0_f] + i k[d1_f]``.
Upstream assumes full half-style RoPE (band f pairs dims ``f`` and ``f + D/2``
and every band carries a rotary frequency). Two of our targets break that:

* Qwen3.6 rotates only ``partial_rotary_factor * head_dim`` dims (64 of 256),
  pairing ``(i, i + 32)`` inside the rotary block; the remaining 192 dims are
  pass-through (no position dependence).
* Nemotron-3 Nano / 3.5 Lightning attention has no RoPE at all (the HF module
  never calls the rotary and TRT-LLM builds it with ``pos_embd_params=None``);
  their ``rope_theta`` config value is an unused default.

A band table makes the decomposition explicit: ``band_dims[f] = (d0, d1)``,
``omega[f]`` (0 for pass-through / NoPE bands, for which the offset-averaged
phase weight is exactly 1) and ``freq_scale_sq[f]`` (attention-factor squared).
Every head dim belongs to exactly one band, so the score keeps the paper's form
``sum_f s_f Re(E[q_f] conj(k_f) W_f) + sum_f s_f (E|q_f| - |E q_f|) |k_f|`` with
``W_f = 1`` on non-rotary bands.

Pass-through dims are paired ``(r + j, r + j + (D - r) / 2)`` for ``j < (D - r) / 2``
where ``r`` is the rotary width. The trig term is pairing-independent on those
bands (it reduces to the plain dot product); only the per-band norm term
``|k_f|`` depends on the pairing, and this convention is the one the
calibration tool uses, so calibration and scoring always agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch

# Models whose attention carries no rotary embedding in TRT-LLM (pos_embd_params=None)
# even though their HF config exposes rope fields.
NOPE_MODEL_TYPES = frozenset({"nemotron_h"})


@dataclass(frozen=True)
class BandTable:
    band_dims: torch.Tensor  # [F, 2] int64 -- (real dim, imag dim) of band f
    omega: torch.Tensor  # [F] float32 -- rotary angular frequency, 0 on non-rotary bands
    freq_scale_sq: torch.Tensor  # [F] float32 -- attention_factor**2 per band
    head_dim: int
    rotary_dim: int  # number of rotated dims (0 for NoPE)
    kind: str  # "full_rotary" | "partial_rotary" | "nope"
    rope_type: str = "default"
    rope_theta: float = 0.0

    @property
    def num_bands(self) -> int:
        return int(self.band_dims.shape[0])

    @property
    def num_rotary_bands(self) -> int:
        return self.rotary_dim // 2

    @property
    def is_half_style_full_rotary(self) -> bool:
        """True when band f pairs (f, f + D/2) for every band (upstream's implicit layout)."""
        return self.rotary_dim == self.head_dim and torch.equal(
            self.band_dims, half_style_band_dims(self.head_dim)
        )

    def validate(self) -> None:
        dims = self.band_dims
        if dims.ndim != 2 or dims.shape[1] != 2:
            raise ValueError(f"band_dims must be [F, 2], got {tuple(dims.shape)}")
        if self.head_dim % 2 or dims.shape[0] * 2 != self.head_dim:
            raise ValueError(
                f"band table covers {dims.shape[0] * 2} dims but head_dim is {self.head_dim}"
            )
        flat = dims.reshape(-1)
        if not torch.equal(torch.sort(flat).values, torch.arange(self.head_dim)):
            raise ValueError("band_dims must use every head dim exactly once")
        if self.omega.shape != (dims.shape[0],) or self.freq_scale_sq.shape != (dims.shape[0],):
            raise ValueError("omega and freq_scale_sq must have one entry per band")
        if self.rotary_dim % 2 or not 0 <= self.rotary_dim <= self.head_dim:
            raise ValueError(f"invalid rotary_dim {self.rotary_dim} for head_dim {self.head_dim}")
        rotary_bands = self.rotary_dim // 2
        if rotary_bands and not bool((self.omega[:rotary_bands] > 0).all()):
            raise ValueError("rotary bands must carry positive frequencies")
        if not bool((self.omega[rotary_bands:] == 0).all()):
            raise ValueError("non-rotary bands must carry omega == 0")

    def same_geometry(self, other: "BandTable", *, atol: float = 1e-6) -> bool:
        return (
            self.head_dim == other.head_dim
            and self.rotary_dim == other.rotary_dim
            and torch.equal(self.band_dims, other.band_dims)
            and torch.allclose(self.omega, other.omega, rtol=1e-5, atol=atol)
            and torch.allclose(self.freq_scale_sq, other.freq_scale_sq, rtol=1e-5, atol=atol)
        )

    def to_dict(self) -> dict:
        return dict(
            band_dims=self.band_dims.clone(),
            omega=self.omega.clone(),
            freq_scale_sq=self.freq_scale_sq.clone(),
            head_dim=int(self.head_dim),
            rotary_dim=int(self.rotary_dim),
            kind=self.kind,
            rope_type=self.rope_type,
            rope_theta=float(self.rope_theta),
        )

    @staticmethod
    def from_dict(values: Mapping[str, Any]) -> "BandTable":
        table = BandTable(
            band_dims=torch.as_tensor(values["band_dims"], dtype=torch.int64).cpu(),
            omega=torch.as_tensor(values["omega"], dtype=torch.float32).cpu(),
            freq_scale_sq=torch.as_tensor(values["freq_scale_sq"], dtype=torch.float32).cpu(),
            head_dim=int(values["head_dim"]),
            rotary_dim=int(values["rotary_dim"]),
            kind=str(values.get("kind", "")),
            rope_type=str(values.get("rope_type", "default")),
            rope_theta=float(values.get("rope_theta", 0.0)),
        )
        table.validate()
        return table


def half_style_band_dims(head_dim: int) -> torch.Tensor:
    """Upstream / HF ``rotate_half`` pairing: band f = dims (f, f + D/2)."""
    half = head_dim // 2
    f = torch.arange(half, dtype=torch.int64)
    return torch.stack((f, f + half), dim=1)


def build_band_dims(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """Rotary bands (i, i + r/2) for i < r/2, then pass-through pairs (r + j, r + j + (D - r)/2)."""
    if head_dim % 2 or rotary_dim % 2 or rotary_dim > head_dim:
        raise ValueError(f"head_dim={head_dim}, rotary_dim={rotary_dim} cannot form pairs")
    parts = []
    if rotary_dim:
        half = rotary_dim // 2
        i = torch.arange(half, dtype=torch.int64)
        parts.append(torch.stack((i, i + half), dim=1))
    passthrough = head_dim - rotary_dim
    if passthrough:
        half = passthrough // 2
        j = torch.arange(half, dtype=torch.int64) + rotary_dim
        parts.append(torch.stack((j, j + half), dim=1))
    return torch.cat(parts, dim=0)


def _config_values(config: Any) -> dict:
    """Normalize a HF config object / dict to the text-config dict."""
    if isinstance(config, Mapping):
        values = dict(config)
        text = values.get("text_config")
        if isinstance(text, Mapping):
            merged = dict(values)
            merged.update(text)
            return merged
        return values
    if hasattr(config, "get_text_config"):
        config = config.get_text_config()
    if hasattr(config, "to_dict"):
        return dict(config.to_dict())
    return dict(vars(config))


def resolve_rope_parameters(values: Mapping[str, Any]) -> dict:
    """Flatten the transformers>=5.5 ``rope_parameters`` dict with the legacy top-level fields."""
    rope_params = values.get("rope_parameters")
    if (
        isinstance(rope_params, Mapping)
        and rope_params
        and all(isinstance(v, Mapping) for v in rope_params.values())
    ):
        raise ValueError(
            "TriAttention does not support per-layer-type rope parameters "
            f"(model_type={values.get('model_type')})"
        )
    resolved: dict = {}
    scaling = values.get("rope_scaling")
    if isinstance(scaling, Mapping):
        resolved.update(scaling)
        if "type" in scaling and "rope_type" not in scaling:
            resolved["rope_type"] = scaling["type"]
    if isinstance(rope_params, Mapping):
        resolved.update(rope_params)
    if "rope_theta" not in resolved and values.get("rope_theta") is not None:
        resolved["rope_theta"] = values["rope_theta"]
    if "partial_rotary_factor" not in resolved and values.get("partial_rotary_factor") is not None:
        resolved["partial_rotary_factor"] = values["partial_rotary_factor"]
    resolved.setdefault("rope_type", "default")
    # Qwen3.5/3.6 text: mrope with equal position components reduces to plain RoPE.
    if resolved["rope_type"] in ("mrope", "default"):
        resolved["rope_type"] = "default"
    return resolved


def band_table_from_config(
    config: Any,
    *,
    head_dim: Optional[int] = None,
    rotary_dim: Optional[int] = None,
) -> BandTable:
    """Derive the band table from a HF (text) config.

    ``rotary_dim`` overrides the derived rotary width (0 forces NoPE). Frequencies
    follow transformers' rope init for scaled rope types; ``default`` uses the
    analytic ``theta ** (-2i / rotary_dim)`` over the rotary width only.
    """
    values = _config_values(config)
    model_type = str(values.get("model_type", ""))
    if head_dim is None:
        head_dim = values.get("head_dim")
        if head_dim is None:
            head_dim = int(values["hidden_size"]) // int(values["num_attention_heads"])
    head_dim = int(head_dim)
    if head_dim % 2:
        raise ValueError(f"head_dim must be even, got {head_dim}")

    rope = resolve_rope_parameters(values)
    rope_type = str(rope.get("rope_type", "default"))
    theta = float(rope.get("rope_theta") or 0.0)
    if rotary_dim is None:
        if model_type in NOPE_MODEL_TYPES:
            rotary_dim = 0
        else:
            factor = float(rope.get("partial_rotary_factor", 1.0))
            rotary_dim = int(head_dim * factor)
            rotary_dim -= rotary_dim % 2
    rotary_dim = int(rotary_dim)

    num_bands = head_dim // 2
    omega = torch.zeros(num_bands, dtype=torch.float32)
    freq_scale_sq = torch.ones(num_bands, dtype=torch.float32)
    if rotary_dim:
        rotary_bands = rotary_dim // 2
        if rope_type == "default":
            if theta <= 0:
                raise ValueError("rope_theta is required for a rotary band table")
            idx = torch.arange(0, rotary_dim, 2, dtype=torch.float32)
            inv_freq = 1.0 / (theta ** (idx / rotary_dim))
            attention_factor = 1.0
        else:
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

            if rope_type not in ROPE_INIT_FUNCTIONS:
                raise ValueError(f"unsupported rope_type {rope_type!r}")
            hf_config = config.get_text_config() if hasattr(config, "get_text_config") else config
            inv_freq, attention_factor = ROPE_INIT_FUNCTIONS[rope_type](hf_config, device="cpu")
            inv_freq = inv_freq.to(torch.float32)
            if int(inv_freq.numel()) != rotary_bands:
                raise ValueError(
                    f"rope init produced {int(inv_freq.numel())} frequencies for rotary_dim {rotary_dim}"
                )
        omega[:rotary_bands] = inv_freq[:rotary_bands]
        freq_scale_sq[:rotary_bands] = float(attention_factor) ** 2
        kind = "full_rotary" if rotary_dim == head_dim else "partial_rotary"
    else:
        kind = "nope"

    table = BandTable(
        band_dims=build_band_dims(head_dim, rotary_dim),
        omega=omega,
        freq_scale_sq=freq_scale_sq,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        kind=kind,
        rope_type=rope_type,
        rope_theta=theta,
    )
    table.validate()
    return table


def split_bands(keys: torch.Tensor, band_dims: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather (real, imag) band components of ``keys[..., D]`` -> two ``[..., F]`` tensors."""
    band_dims = band_dims.to(keys.device)
    return keys.index_select(-1, band_dims[:, 0]), keys.index_select(-1, band_dims[:, 1])
