# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contracts shared by the fused Quest runtime components."""

from typing import Final

import torch

from tensorrt_llm.bindings import DataType
from tensorrt_llm.runtime.kv_cache_manager_v2._config import DataRole

# The min/max page bounds live in their own V2 buffer role so they share the K/V lifecycle
# (allocation, eviction, prefix reuse) without pretending to be an index-key cache.
QUEST_META_ROLE: Final = DataRole("quest_meta")
# Index of K and V inside the `[num_pages, 2, ...]` view `get_buffers` returns (K first).
QUEST_KEY_ROLE_INDEX: Final = 0
QUEST_VALUE_ROLE_INDEX: Final = 1
# The fused scorer reads the bounds in the KV dtype; a block-scaled cache would need a
# dequantising scorer and is refused rather than silently mis-scored.
QUEST_KV_CACHE_DTYPES: Final = frozenset((DataType.HALF, DataType.BF16))
QUEST_TORCH_DTYPES: Final = {DataType.HALF: torch.float16, DataType.BF16: torch.bfloat16}

__all__ = [
    "QUEST_KEY_ROLE_INDEX",
    "QUEST_KV_CACHE_DTYPES",
    "QUEST_META_ROLE",
    "QUEST_TORCH_DTYPES",
    "QUEST_VALUE_ROLE_INDEX",
]
