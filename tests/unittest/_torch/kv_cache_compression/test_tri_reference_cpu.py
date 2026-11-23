# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU fidelity tests for the TriAttention band table and pure-torch reference.

Gate 6.1 (band table == the model's rotary) and the CPU half of gate 6.3: our
stored-key reference selection must return the same keep sets as the paper's HF
implementation (``triattention.methods.triattention.TriAttention.compute_keep_indices``)
on synthetic caches, in all three eviction modes. Runs on a login node (no
``tensorrt_llm`` import needed) via ``tri_cpu_shim``.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tri_cpu_shim  # noqa: E402

tri_bands = tri_cpu_shim.load("tri_bands")
tri_reference = tri_cpu_shim.load("tri_reference")

_REF_ROOT = tri_cpu_shim.reference_repo_root()
requires_reference_repo = pytest.mark.skipif(
    _REF_ROOT is None, reason="paper reference checkout not found (set TRI_REF)"
)


# ---- band tables (gate 6.1) ----


def _hf_config(**values):
    from transformers import AutoConfig

    d = tempfile.mkdtemp(prefix="tri_cfg_")
    with open(os.path.join(d, "config.json"), "w") as handle:
        json.dump(values, handle)
    return AutoConfig.from_pretrained(d), d


def test_band_table_full_rotary_matches_hf_inv_freq():
    pytest.importorskip("transformers")
    config, _ = _hf_config(
        model_type="qwen3",
        architectures=["Qwen3ForCausalLM"],
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        head_dim=64,
        rope_theta=1000000.0,
        max_position_embeddings=8192,
    )
    table = tri_bands.band_table_from_config(config)
    assert table.kind == "full_rotary" and table.rotary_dim == 64 and table.num_bands == 32
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    rotary = Qwen3RotaryEmbedding(config=config, device="cpu")
    torch.testing.assert_close(table.omega, rotary.inv_freq.to(torch.float32), rtol=1e-6, atol=0)
    assert torch.equal(table.band_dims, tri_bands.half_style_band_dims(64))
    assert torch.equal(table.freq_scale_sq, torch.ones(32))
    assert table.is_half_style_full_rotary


def test_band_table_partial_rotary_qwen36_layout():
    # Qwen3.6-35B-A3B text config: head_dim 256, 25% rotary, theta 1e7, mrope for text == rope.
    table = tri_bands.band_table_from_config(
        dict(
            model_type="qwen3_5_moe_text",
            head_dim=256,
            hidden_size=2048,
            num_attention_heads=16,
            rope_parameters=dict(
                mrope_interleaved=True,
                mrope_section=[11, 11, 10],
                partial_rotary_factor=0.25,
                rope_theta=10000000,
                rope_type="default",
            ),
        )
    )
    assert table.kind == "partial_rotary" and table.rotary_dim == 64 and table.num_bands == 128
    idx = torch.arange(0, 64, 2, dtype=torch.float32)
    torch.testing.assert_close(table.omega[:32], 1.0 / (1e7 ** (idx / 64)), rtol=1e-6, atol=0)
    assert torch.equal(table.omega[32:], torch.zeros(96))
    # rotary pairs (i, i+32), then pass-through pairs (64+j, 64+j+96)
    assert torch.equal(
        table.band_dims[:32], torch.stack([torch.arange(32), torch.arange(32) + 32], 1)
    )
    assert torch.equal(
        table.band_dims[32:], torch.stack([torch.arange(96) + 64, torch.arange(96) + 160], 1)
    )
    table.validate()


def test_band_table_nope_nemotron():
    table = tri_bands.band_table_from_config(
        dict(
            model_type="nemotron_h",
            head_dim=128,
            hidden_size=2688,
            num_attention_heads=32,
            rope_theta=10000,
        )
    )
    assert table.kind == "nope" and table.rotary_dim == 0 and table.num_bands == 64
    assert torch.equal(table.omega, torch.zeros(64))
    assert torch.equal(table.band_dims, tri_bands.half_style_band_dims(128))
    # An explicit rotary_dim override still works (premise studies, other models).
    forced = tri_bands.band_table_from_config(
        dict(model_type="nemotron_h", head_dim=128, rope_theta=10000), rotary_dim=128
    )
    assert forced.kind == "full_rotary"


def test_band_table_roundtrip_and_validation():
    table = tri_bands.band_table_from_config(
        dict(model_type="llama", head_dim=16, rope_theta=10000.0)
    )
    again = tri_bands.BandTable.from_dict(table.to_dict())
    assert table.same_geometry(again)
    bad = table.to_dict()
    bad["band_dims"] = bad["band_dims"].clone()
    bad["band_dims"][0, 1] = bad["band_dims"][1, 1]
    with pytest.raises(ValueError):
        tri_bands.BandTable.from_dict(bad)


# ---- reference rotation convention == HF rotary on stored keys ----


def test_apply_rope_bands_matches_hf_rotary():
    pytest.importorskip("transformers")
    config, _ = _hf_config(
        model_type="qwen3",
        architectures=["Qwen3ForCausalLM"],
        hidden_size=128,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        head_dim=64,
        rope_theta=10000.0,
        max_position_embeddings=4096,
    )
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb

    table = tri_bands.band_table_from_config(config)
    rotary = Qwen3RotaryEmbedding(config=config, device="cpu")
    positions = torch.tensor([0, 1, 7, 100, 3001])
    keys = torch.randn(1, 2, positions.numel(), 64)
    cos, sin = rotary(keys, positions[None])
    _, hf = apply_rotary_pos_emb(keys, keys, cos, sin)
    ours = tri_reference.apply_rope_bands(keys[0, 0], positions, table)
    # HF evaluates cos/sin of angles up to ~3e3 rad in fp32 (ulp ~2e-4 rad); ours is float64.
    torch.testing.assert_close(ours.to(torch.float32), hf[0, 0], rtol=1e-3, atol=1e-3)
    back = tri_reference.apply_rope_bands(ours, positions, table, inverse=True)
    torch.testing.assert_close(back.to(torch.float32), keys[0, 0], rtol=1e-5, atol=1e-5)


# ---- gate 6.3 (CPU): our reference == the paper's HF path ----


def _official_stats(e_q, e_q_norm, head_dim):
    """The reference repo's ``{metadata, stats}`` layout from synthetic centers."""
    num_layers, num_heads, _ = e_q.shape
    stats, sampled = {}, []
    for layer in range(num_layers):
        for head in range(num_heads):
            stats[f"layer{layer:02d}_head{head:02d}"] = {
                "q_mean_real": e_q[layer, head].real.float().clone(),
                "q_mean_imag": e_q[layer, head].imag.float().clone(),
                "q_abs_mean": e_q_norm[layer, head].float().clone(),
            }
            sampled.append([layer, head])
    metadata = {
        "num_traces": 1,
        "head_dim": head_dim,
        "dtype": "float32",
        "use_chat_template": False,
        "system_prompt": "",
        "attn_implementation": "eager",
        "rope_style": "half",
        "rope_type": "default",
        "sampled_heads": sampled,
    }
    return {"metadata": metadata, "stats": stats}


def _hf_reference(model_dir, stats_path, *, budget, mode, keys_by_layer, pinned, normalize=True):
    """Run the paper's ``compute_keep_indices`` on stored keys (positions 0..N-1)."""
    sys.path.insert(0, _REF_ROOT)
    from triattention.methods.triattention import TriAttention, TriAttentionConfig

    config = TriAttentionConfig(
        stats_path=Path(stats_path),
        model_path=Path(model_dir),
        device=torch.device("cpu"),
        dtype=torch.float32,
        budget=budget,
        offset_max_length=65536,
        score_aggregation="mean",
        seed=None,  # no tie noise: compare on the strict-inequality part
        normalize_scores=normalize,
        count_prompt_tokens=True,
        allow_prefill_compression=False,
        divide_length=128,
        use_slack_trigger=True,
        per_head_pruning=(mode == "per_head"),
        per_layer_perhead_pruning=(mode == "per_layer_perhead"),
    )
    comp = TriAttention(config)
    length = int(keys_by_layer[0].shape[1])
    comp.cache_positions = list(range(length))
    comp.absolute_position = length
    comp.prefix_length = pinned
    pkv = tuple((k.to(torch.float32)[None], k.to(torch.float32)[None]) for k in keys_by_layer)
    return comp.compute_keep_indices(pkv, prefix_length=pinned)


@requires_reference_repo
@pytest.mark.parametrize("mode", ["per_head", "union", "per_layer_perhead"])
@pytest.mark.parametrize("length,pinned,budget", [(300, 40, 140), (513, 0, 128), (200, 120, 190)])
def test_reference_matches_paper_hf_path(mode, length, pinned, budget):
    pytest.importorskip("transformers")
    num_layers, num_q_heads, num_kv_heads, head_dim = 2, 4, 2, 32
    config, model_dir = _hf_config(
        model_type="qwen3",
        architectures=["Qwen3ForCausalLM"],
        hidden_size=num_q_heads * head_dim,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        num_hidden_layers=num_layers,
        head_dim=head_dim,
        rope_theta=10000.0,
        max_position_embeddings=65536,
    )
    band = tri_bands.band_table_from_config(config)
    e_q, e_q_norm = tri_reference.synthetic_calibration(num_layers, num_q_heads, band, seed=1)
    stats_path = os.path.join(model_dir, "stats.pt")
    torch.save(_official_stats(e_q, e_q_norm, head_dim), stats_path)
    keys = tri_reference.synthetic_cache(
        num_layers, num_kv_heads, length, band, seed=2, dtype=torch.float32
    )

    # HF accounting: total cache <= budget -> keep budget - pinned evictable tokens.
    keep_count = tri_reference.hf_keep_count(
        budget=budget, pinned_length=pinned, cache_length=length, budget_includes_prompt=True
    )
    ours, scores = tri_reference.reference_round(
        keys,
        logical_length=length,
        pinned_length=pinned,
        keep_count=keep_count,
        e_q=e_q,
        e_q_norm=e_q_norm,
        band=band,
        mode=mode,
    )
    theirs = _hf_reference(
        model_dir, stats_path, budget=budget, mode=mode, keys_by_layer=keys, pinned=pinned
    )
    theirs = torch.sort(theirs.to(torch.int64), dim=-1).values
    assert theirs.shape == ours.keep.shape, (theirs.shape, ours.keep.shape)
    report = tri_reference.compare_keep_sets(
        ours.keep, theirs, ours.aggregated, pinned_length=pinned, rel_tol=1e-4
    )
    assert report["mismatch_rows"] == 0, report
    # Ties are the only tolerated difference and must be rare on random data.
    assert report["tie_only_rows"] <= max(1, report["rows"] // 4), report


@requires_reference_repo
def test_reference_scores_match_paper_hf_scores_numerically():
    """Score-level check (not only keep sets): our collapsed stored-key form vs HF's offset loop."""
    pytest.importorskip("transformers")
    sys.path.insert(0, _REF_ROOT)
    from triattention.methods.pruning_utils import (
        build_geometric_offsets,
        compute_frequency_statistics_from_means,
        invert_rope,
        score_keys_for_round,
    )

    num_layers, num_q_heads, num_kv_heads, head_dim, length = 1, 2, 1, 32, 64
    config, _ = _hf_config(
        model_type="qwen3",
        architectures=["Qwen3ForCausalLM"],
        hidden_size=num_q_heads * head_dim,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        num_hidden_layers=num_layers,
        head_dim=head_dim,
        rope_theta=10000.0,
        max_position_embeddings=65536,
    )
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    band = tri_bands.band_table_from_config(config)
    e_q, e_q_norm = tri_reference.synthetic_calibration(num_layers, num_q_heads, band, seed=3)
    keys = tri_reference.synthetic_cache(
        num_layers, num_kv_heads, length, band, seed=4, dtype=torch.float32
    )
    ours = tri_reference.tri_scores_stored(keys, length, e_q, e_q_norm, band)  # [L, H, N] float64

    rotary = Qwen3RotaryEmbedding(config=config, device="cpu")
    positions = torch.arange(length)
    cos, sin = rotary(torch.zeros(1, length, head_dim), positions[None])
    offsets = build_geometric_offsets(65536, torch.device("cpu"))
    for head in range(num_q_heads):
        k_unrot = invert_rope(keys[0][0], cos[0], sin[0], float(rotary.attention_scaling))
        amp, phi, extra = compute_frequency_statistics_from_means(
            e_q[0, head], e_q_norm[0, head], k_unrot
        )
        theirs = score_keys_for_round(
            positions, length, amp, phi, band.omega, extra, offsets, "mean", band.freq_scale_sq
        )
        # The HF path evaluates cos(phase) in fp32 with phases up to ~6.6e4 rad on the
        # omega=1 band (fp32 ulp there is ~8e-3 rad), so it carries ~1e-3 relative noise of
        # its own; ours is float64. The keep-set tests above are the exact contract.
        torch.testing.assert_close(ours[0, head].to(torch.float32), theirs, rtol=5e-3, atol=5e-3)
