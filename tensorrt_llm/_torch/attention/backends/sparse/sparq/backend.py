# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SparQ attention backend: the TRT-LLM backend carrying SparQ's metadata.

Dense-versus-SparQ execution is decided per step by ``SparQHooks`` (``module.py``), exactly as for
Quest: prefill (and every other dense-served batch) runs the regular TRT-LLM kernels; decode rows
run the SparQ kernels. This class only installs the metadata both paths need.
"""

from __future__ import annotations

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

from .metadata import SparQAttentionMetadata


class SparQTrtllmAttention(TrtllmAttention):
    Metadata = SparQAttentionMetadata


__all__ = ["SparQTrtllmAttention"]
