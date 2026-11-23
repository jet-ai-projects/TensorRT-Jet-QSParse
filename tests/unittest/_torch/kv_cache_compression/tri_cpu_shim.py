# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load the pure-torch TriAttention modules without importing ``tensorrt_llm``.

``tri_bands`` / ``tri_reference`` depend on torch only, but their package
``tensorrt_llm._torch.kv_cache_compression.triattention`` sits under a package
whose import needs the compiled bindings (a compute node). This shim mounts the
directory as a synthetic package so relative imports resolve, letting the CPU
fidelity tests run on a login node. When ``tensorrt_llm`` is importable the
real package is used instead.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
_TRI_DIR = os.path.join(_REPO, "tensorrt_llm", "_torch", "kv_cache_compression", "triattention")
_SHIM_PKG = "tri_cpu_pkg"


def _tensorrt_llm_importable() -> bool:
    try:
        importlib.import_module("tensorrt_llm._torch.kv_cache_compression.triattention.tri_bands")
        return True
    except Exception:  # noqa: BLE001 - any failure means "use the shim"
        return False


def load(name: str):
    """Return module ``name`` (``tri_bands`` / ``tri_reference`` / ...) from the real or shim package."""
    if _tensorrt_llm_importable():
        return importlib.import_module(
            f"tensorrt_llm._torch.kv_cache_compression.triattention.{name}"
        )
    if _SHIM_PKG not in sys.modules:
        pkg = types.ModuleType(_SHIM_PKG)
        pkg.__path__ = [_TRI_DIR]
        sys.modules[_SHIM_PKG] = pkg
    return importlib.import_module(f"{_SHIM_PKG}.{name}")


def reference_repo_root() -> str | None:
    """The paper's HF implementation checkout, if available (``TRI_REF`` or the sqa layout)."""
    candidates = [
        os.environ.get("TRI_REF"),
        os.path.abspath(os.path.join(_REPO, "..", "workspace", "baselines", "triattention")),
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(
            os.path.join(candidate, "triattention", "methods", "triattention.py")
        ):
            return candidate
    return None
