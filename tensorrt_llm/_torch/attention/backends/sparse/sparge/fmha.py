# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context-phase SpargeAttn FMHA library for the TRT-LLM attention backend.

Prefill of a batch whose context requests have no cached prefix runs SpargeAttn:
the fused preprocessing op writes K/V into the paged cache (and applies RoPE when the
backend owns it), then stage-1 prediction and the block-sparse kernel run over the
packed context tokens. Generation, and context batches with a reused or chunked prefix
or shorter than ``min_seq_len``, stay on the dense libraries (see
``SpargeParams.use_sparse_prefill``, which the FMHA selection cache key includes).
"""

import math
import os
from typing import TYPE_CHECKING, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    CustomAttentionMask,
)
from tensorrt_llm.bindings.internal import thop
from tensorrt_llm.functional import AttentionMaskType
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantMode

from ...fmha.interface import FmhaPhase
from ...fmha.phased import FmhaParams, PhasedFmha
from ...fmha.utils import (
    get_attention_chunk_size,
    get_bmm1_scale,
    get_multi_processor_count_for_device,
    get_trtllm_gen_context_workspace_size,
)
from .params import SpargeParams, SpargeStats

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )


class SpargeFmha(PhasedFmha):
    """SpargeAttn for the context phase of standard (non-MLA) attention."""

    SUPPORTED_DTYPES = {torch.float16, torch.bfloat16}
    SUPPORTED_HEAD_DIMS = {64, 128, 256}

    def __init__(self, attn: "TrtllmAttention"):
        super().__init__(attn)
        self._multi_processor_count: Optional[int] = None
        self._dump_left = int(os.environ.get("TRTLLM_SPARGE_DUMP_MAX", "0"))
        self._use_fa4 = False
        if attn.sparse_params.implementation == "fa4":
            from .fa4 import fa4_supported

            self._use_fa4 = fa4_supported(attn.head_dim)
            if not self._use_fa4:
                logger.warning_once(
                    f"SpargeAttn implementation='fa4' needs FlashAttention-4 on SM100 and "
                    f"head_dim <= 128; layer {attn.layer_idx} (head_dim {attn.head_dim}) "
                    "uses the Triton implementation.",
                    key=f"sparge_fa4_fallback_{attn.head_dim}",
                )

    @property
    def params(self) -> SpargeParams:
        return self.attn.sparse_params

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        if not isinstance(attn.sparse_params, SpargeParams):
            return False
        if attn.is_mla_enable:
            return False
        if not hasattr(thop, "trtllm_gen_context_preprocess"):
            logger.debug("SpargeAttn FMHA is unavailable: missing trtllm_gen_context_preprocess.")
            return False
        if attn.num_heads <= 0 or attn.num_kv_heads <= 0 or attn.num_heads % attn.num_kv_heads:
            return False
        if attn.head_dim not in cls.SUPPORTED_HEAD_DIMS:
            logger.warning_once(
                f"SpargeAttn supports head_dim {sorted(cls.SUPPORTED_HEAD_DIMS)}; "
                f"layer {attn.layer_idx} has {attn.head_dim} and stays dense.",
                key=f"sparge_head_dim_{attn.head_dim}",
            )
            return False
        return True

    def _is_supported(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        *,
        phase: Optional[FmhaPhase] = None,
    ) -> bool:
        if phase != FmhaPhase.CONTEXT:
            return False
        if metadata.is_cross or metadata.kv_cache_block_offsets is None:
            return False
        if (
            forward_args.attention_mask == CustomAttentionMask.CUSTOM
            or forward_args.attention_mask_data is not None
        ):
            return False
        if AttentionMaskType(forward_args.mask_type) not in (
            AttentionMaskType.causal,
            AttentionMaskType.padding,
        ):
            return False
        if not forward_args.is_fused_qkv or k is not None or v is not None:
            return False
        if q.dtype not in self.SUPPORTED_DTYPES:
            return False
        output = forward_args.output
        if output is None or output.dtype != q.dtype or forward_args.output_sf is not None:
            return False
        if forward_args.attention_sinks is not None:
            return False
        if QuantMode(self.attn.quant_mode).has_kv_cache_quant():
            return False
        return self.params.use_sparse_prefill(metadata)

    def prepare_workspace(self, q, k, v, metadata, forward_args, workspace) -> None:
        if self._multi_processor_count is None:
            device_index = (
                q.device.index if q.device.index is not None else torch.cuda.current_device()
            )
            self._multi_processor_count = get_multi_processor_count_for_device(device_index)
        attn = self.attn
        required = get_trtllm_gen_context_workspace_size(
            dtype=q.dtype,
            max_num_seq=metadata.max_num_requests,
            max_num_tokens=max(q.size(0), metadata.max_context_length),
            num_heads=attn.num_heads,
            head_size=attn.head_dim,
            rotary_embedding_dim=attn.rope_dim,
            fp8_context_fmha=False,
        )
        current = workspace.numel() * workspace.element_size()
        if current < required:
            if metadata.is_cuda_graph and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Attention workspace too small for SpargeAttn under CUDA graphs."
                )
            workspace.resize_((math.ceil(required / workspace.element_size()),))

    def run_context(self, params: FmhaParams) -> None:
        # Imported lazily so `import tensorrt_llm` does not compile Triton kernels.
        from .kernels import SpargeBatchLayout, sparge_attention, sparge_predict

        attn, meta, fwd = params.attn, params.meta, params.fwd
        rope_params = attn.rope_params
        bmm1_scale = get_bmm1_scale(attn)
        q_processed = thop.trtllm_gen_context_preprocess(
            params.qkv_input,
            params.workspace,
            params.sequence_lengths,
            params.context_lengths,
            meta.kv_cache_block_offsets,
            meta.host_kv_cache_pool_pointers,
            meta.host_kv_cache_pool_mapping,
            fwd.kv_scale_orig_quant,
            fwd.kv_scale_quant_orig,
            fwd.out_scale,
            attn.rotary_inv_freq,
            attn.rotary_cos_sin,
            fwd.mrope_rotary_cos_sin,
            attn.local_layer_idx,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            params.tokens_per_block,
            int(AttentionMaskType.causal),
            attn.quant_mode,
            params.max_attention_window_size,
            params.cyclic_attention_window_size,
            params.num_tokens,
            params.batch_size,
            params.input_seq_length,
            params.max_past_kv_length,
            rope_params.dim,
            rope_params.theta,
            int(rope_params.scale_type),
            rope_params.scale,
            rope_params.max_positions,
            attn.position_embedding_type,
            bmm1_scale,
            1.0,
            get_attention_chunk_size(attn),
            False,  # fp8_context_fmha
            False,  # paged_context_fmha; keep processed QKV packed in-place
            False,  # is_mla_enable
            self._multi_processor_count,
            params.total_num_blocks,
            params.kv_factor,
            True,  # need_build_kv_cache_metadata
            None,  # cross_kv
            False,  # cross_attention
        )[0]

        num_tokens = params.num_tokens
        num_heads, num_kv_heads, head_dim = attn.num_heads, attn.num_kv_heads, attn.head_dim
        q_size, kv_size = num_heads * head_dim, num_kv_heads * head_dim
        q = q_processed.reshape(num_tokens, num_heads, head_dim)
        k = params.qkv_input.narrow(1, q_size, kv_size).view(num_tokens, num_kv_heads, head_dim)
        v = params.qkv_input.narrow(1, q_size + kv_size, kv_size).view(
            num_tokens, num_kv_heads, head_dim
        )

        sp = self.params
        seq_lens = meta.prompt_lens_cpu_runtime[
            params.seq_offset : params.seq_offset + params.batch_size
        ].tolist()
        if self._use_fa4:
            from .fa4 import FA4_BLOCK_K, FA4_BLOCK_Q

            layout = SpargeBatchLayout.build(
                seq_lens, q.device, block_q=FA4_BLOCK_Q, block_k=FA4_BLOCK_K
            )
        else:
            layout = SpargeBatchLayout.build(seq_lens, q.device)
        lut, lut_len = sparge_predict(
            q,
            k,
            layout,
            simthreshd1=sp.simthreshd1,
            cdfthreshd=sp.cdfthreshd,
            topk=sp.topk if sp.cdfthreshd is None else None,
            is_causal=True,
            attention_sink=sp.attention_sink,
            smooth_k=sp.smooth_k,
            exact_selection=sp.selection == "release",
        )
        if self._use_fa4:
            from .fa4 import fa4_block_sparse_attention

            fa4_block_sparse_attention(
                q, k, v, lut, lut_len, layout, sm_scale=bmm1_scale, out=params.output
            )
            pv_count = None  # no stage 2 on the FA4 path
        else:
            result = sparge_attention(
                q,
                k,
                v,
                lut,
                lut_len,
                layout,
                pvthreshd=sp.pvthreshd,
                is_causal=True,
                sm_scale=bmm1_scale,
                out=params.output,
                count_pv=sp.collect_stats,
            )
            pv_count = result[1] if sp.collect_stats else None
        if sp.collect_stats:
            SpargeStats.record(
                attn.layer_idx,
                valid_blocks=layout.valid_blocks(True) * num_heads,
                qk_blocks=lut_len.sum(),
                pv_blocks=pv_count.sum() if pv_count is not None else None,
                tokens=num_tokens,
            )
        if self._dump_left > 0 and self._dump_wanted(seq_lens):
            self._dump(q, k, v, seq_lens)

    @staticmethod
    def _dump_wanted(seq_lens) -> bool:
        """TRTLLM_SPARGE_DUMP_SEQ_LEN restricts dumps to batches of one prompt of that length."""
        want = os.environ.get("TRTLLM_SPARGE_DUMP_SEQ_LEN")
        return want is None or list(seq_lens) == [int(want)]

    def _dump(self, q, k, v, seq_lens) -> None:
        """Save post-RoPE Q/K/V of this context batch (calibration/offline evaluation)."""
        out_dir = os.environ.get("TRTLLM_SPARGE_DUMP_DIR", "sparge_dump")
        os.makedirs(out_dir, exist_ok=True)
        idx = int(os.environ.get("TRTLLM_SPARGE_DUMP_MAX", "0")) - self._dump_left
        path = os.path.join(
            out_dir, f"layer{self.attn.layer_idx:03d}_call{idx:03d}_pid{os.getpid()}.pt"
        )
        torch.save(
            {
                "q": q.contiguous().cpu(),
                "k": k.contiguous().cpu(),
                "v": v.contiguous().cpu(),
                "seq_lens": seq_lens,
                "layer_idx": self.attn.layer_idx,
            },
            path,
        )
        self._dump_left -= 1
