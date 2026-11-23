# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse: native NVFP4 KV/QK attention with sparse-PV decode (design: doc/JetQSparse.md)."""

from .backend import JQSparseTrtllmAttention
from .cache_manager import JQSparseKVCacheManagerV2, JQSparseMambaHybridCacheManagerV2
from .metadata import JQSparseAttentionMetadata
from .params import JQSparseMetadataParams, JQSparseParams

__all__ = [
    "JQSparseAttentionMetadata",
    "JQSparseKVCacheManagerV2",
    "JQSparseMambaHybridCacheManagerV2",
    "JQSparseMetadataParams",
    "JQSparseParams",
    "JQSparseTrtllmAttention",
]

import os as _os

if _os.environ.get("JQS_DUMP_DIR"):
    from . import rank_study as _rank_study  # noqa: E402,F401  (eager ranking-study dumps; wraps the decode entry)
