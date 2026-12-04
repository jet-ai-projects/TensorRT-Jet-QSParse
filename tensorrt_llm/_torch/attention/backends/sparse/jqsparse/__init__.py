# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse: native NVFP4 KV/QK attention with sparse-PV decode (design: README.md)."""

from .backend import JQSparseTrtllmAttention
from .cache_manager import JQSparseKVCacheManagerV2, jqs_hybrid_cache_manager
from .metadata import JQSparseAttentionMetadata
from .params import JQSparseMetadataParams, JQSparseParams

__all__ = [
    "JQSparseAttentionMetadata",
    "JQSparseKVCacheManagerV2",
    "JQSparseMetadataParams",
    "JQSparseParams",
    "JQSparseTrtllmAttention",
    "jqs_hybrid_cache_manager",
]
