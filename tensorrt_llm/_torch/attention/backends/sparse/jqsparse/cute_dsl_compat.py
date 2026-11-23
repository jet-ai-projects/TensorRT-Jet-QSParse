# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E2M1 (NVFP4 code) to f16 vector conversion for the CuTe decode kernel, on every supported CuTe DSL version.

The kernel dequantises the packed pool in groups of 8 codes. Every supported DSL version provides the 8-wide converter
``cute.arch.nvvm_wrappers.cvt_f4e2m1x8_to_f16x8``, but not all of them a whole-vector converter, so
:func:`cvt_f4e2m1_f16_intrinsic` builds one from the 8-wide converter.
"""
from __future__ import annotations

from cutlass import Float16, Int4
from cutlass._mlir import ir
from cutlass._mlir.dialects import builtin, llvm, vector
from cutlass.cute.arch.nvvm_wrappers import cvt_f4e2m1x8_to_f16x8
from cutlass.cutlass_dsl import dsl_user_op

_GROUP = 8  # codes per cvt_f4e2m1x8_to_f16x8


@dsl_user_op
def cvt_f4e2m1_f16_intrinsic(vec_f4e2m1, length, *, loc=None, ip=None):
    """Convert a vector of ``length`` E2M1 codes, a multiple of 8, to an f16 vector of the same length."""
    if length % _GROUP:
        raise ValueError(f"the E2M1 -> f16 conversion takes a multiple of {_GROUP} codes, got {length}")
    codes = builtin.unrealized_conversion_cast(
        [ir.VectorType.get([length], Int4.mlir_type, loc=loc)], [vec_f4e2m1], loc=loc, ip=ip)
    group_type = ir.VectorType.get([_GROUP], Int4.mlir_type, loc=loc)
    out = llvm.mlir_zero(ir.VectorType.get([length], Float16.mlir_type, loc=loc), loc=loc, ip=ip)
    for start in range(0, length, _GROUP):
        group = vector.extract_strided_slice(group_type, codes, [start], [_GROUP], [1], loc=loc, ip=ip)
        out = vector.insert_strided_slice(cvt_f4e2m1x8_to_f16x8(group, loc=loc, ip=ip), out, [start], [1],
                                          loc=loc, ip=ip)
    return out
