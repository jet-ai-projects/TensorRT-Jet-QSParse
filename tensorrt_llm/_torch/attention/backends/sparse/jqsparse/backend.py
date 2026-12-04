# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse attention backend: the TRT-LLM backend carrying Jet-QSparse's metadata.

Every attention call of a Jet-QSparse layer is served by ``JQSparseHooks`` (``module.py``) -- the
KV cache holds packed NVFP4 rows, which the regular kernels cannot read -- so this class only
installs the metadata the hooks need.
"""

from __future__ import annotations

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

from .metadata import JQSparseAttentionMetadata


class JQSparseTrtllmAttention(TrtllmAttention):
    Metadata = JQSparseAttentionMetadata

    @classmethod
    def support_fused_rope(cls) -> bool:
        # The cache stores post-RoPE keys, so the attention module applies RoPE before this backend.
        return False


__all__ = ["JQSparseTrtllmAttention"]
