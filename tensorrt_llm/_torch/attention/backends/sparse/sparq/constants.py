# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contracts shared by the SparQ runtime components."""

from typing import Final

import torch

from tensorrt_llm.bindings import DataType
from tensorrt_llm.runtime.kv_cache_manager_v2._config import DataRole

# The sequence-contiguous copy of the keys ("store K twice", paper Sec. 5) and the per-page value
# sums (mean-value reallocation) share ONE V2 buffer role per layer, laid out [key copy | value sums |
# tag], so they share the K/V lifecycle (allocation, eviction, prefix reuse) and are counted by the
# engine's own KV sizer. One role, and never exactly a K page in size: V2 coalesces equal-sized
# buffers of a life cycle into one pool, and a key copy the size of a K page would land between the
# layers' K/V pages and break the uniform layer stride the dense attention op addresses by.
SPARQ_AUX_ROLE: Final = DataRole("sparq_aux")
# bytes appended when the page would otherwise equal a K page (reallocation off)
SPARQ_AUX_TAG_BYTES: Final = 128
SPARQ_KV_CACHE_DTYPES: Final = frozenset((DataType.HALF, DataType.BF16))
SPARQ_TORCH_DTYPES: Final = {DataType.HALF: torch.float16, DataType.BF16: torch.bfloat16}

__all__ = ["SPARQ_AUX_ROLE", "SPARQ_AUX_TAG_BYTES", "SPARQ_KV_CACHE_DTYPES", "SPARQ_TORCH_DTYPES"]
