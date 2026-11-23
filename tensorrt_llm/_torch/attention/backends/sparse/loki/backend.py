# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loki attention backend: the TRT-LLM backend carrying Loki's metadata.

Dense-versus-Loki execution is decided per step by ``LokiHooks`` (``module.py``): every batch has its
query and key rotated into the PCA basis first; prefill (and every other dense-served batch) then
runs the regular TRT-LLM kernels on the rotated tensors -- exact attention, Lemma 4.1 -- and decode
rows run the Loki kernels. This class only installs the metadata both paths need.
"""

from __future__ import annotations

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

from .metadata import LokiAttentionMetadata


class LokiTrtllmAttention(TrtllmAttention):
    Metadata = LokiAttentionMetadata


__all__ = ["LokiTrtllmAttention"]
