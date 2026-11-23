# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SparQ Attention: bandwidth-efficient decode attention (Ribar et al., ICML 2024, arXiv 2312.04985)."""

from .backend import SparQTrtllmAttention
from .cache_manager import SparQKVCacheManagerV2, SparQMambaHybridCacheManagerV2
from .metadata import SparQAttentionMetadata
from .params import SparQMetadataParams, SparQParams

__all__ = [
    "SparQAttentionMetadata",
    "SparQKVCacheManagerV2",
    "SparQMambaHybridCacheManagerV2",
    "SparQMetadataParams",
    "SparQParams",
    "SparQTrtllmAttention",
]
