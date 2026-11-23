# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SpargeAttn (arXiv:2502.18137): training-free block-sparse prefill attention."""

from .params import SpargeParams, SpargeStats

__all__ = ["SpargeParams", "SpargeStats"]
