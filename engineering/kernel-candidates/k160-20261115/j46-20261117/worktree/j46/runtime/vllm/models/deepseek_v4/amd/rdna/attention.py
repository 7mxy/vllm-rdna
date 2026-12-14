# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4 sparse MLA attention for AMD RDNA (fp16 end to end).

The CDNA layer (``DeepseekV4ROCMAiterMLAAttention``) assumes bf16 activations
throughout: the fused q-norm/RoPE/KV-insert op, the gather workspace, the
Triton sparse prefill/decode kernels and the cached ``wo_a`` weight. gfx1030
has no bf16 math and the RDNA MoE/linear kernels take fp16, so this subclass
keeps every stage in the activation dtype and routes the hot paths to the
RDNA HIP kernels in ``csrc/rocm/rdna/dsv4``:

- q-norm + RoPE + fp8_ds_mla KV insert: ``dsv4_qnorm_rope_kv_insert_rdna``
  (same cache row as upstream; RoPE dims stored as bf16).
- sparse MLA decode: ``sparse_mla_decode_rdna2`` (fp16 q/out, reads the
  fp8_ds_mla rows directly).
- sparse MLA prefill: ``sparse_mla_prefill_rdna2`` over the fp16 gather
  workspace (same top-k + SWA index combine and sink handling as the Triton
  ragged prefill).
- inverse RoPE + ``wo_a`` bmm with ``wo_a`` cached in the activation dtype.

Everything launches on the current stream without host syncs, so the decode
path can be captured in FULL cudagraphs.
"""

import os
from typing import cast

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.scaled_mm.rdna2_w8a16_fp8_block import (
    W8A16_FP8_MAX_TOKENS,
    _bf16_reference_mm,
    _dynamic_fp8_qdq,
    w8a16_fp8_bf16_fp32_mm,
    w8a16_fp8_mm,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.models.deepseek_v4.amd.rdna import ops as rdna_ops
from vllm.models.deepseek_v4.amd.rdna.ref50_probe import log_worker_probe
from vllm.models.deepseek_v4.amd.rocm import (
    DeepseekV4ROCMAiterMLAAttention,
    DeepseekV4ROCMAiterMLASparseMetadata,
    DeepseekV4ROCMAiterSparseSWAMetadata,
    combine_topk_swa_indices,
    compute_global_topk_ragged_indices_and_indptr,
)
from vllm.models.deepseek_v4.common.ops import dequantize_and_gather_k_cache
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    _get_cached_wo_a_bf16,
    build_ragged_indices_from_dense,
    rocm_inverse_rope_rows_,
)
from vllm.v1.attention.ops.rocm_rdna2_mla_sparse import _hip_sparse_attn_decode
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

_CANONICAL_PREFILL_INDICES = os.environ.get(
    "VLLM_DSV4_CANONICAL_PREFILL_INDICES", "0"
) == "1"


def _canonicalize_sparse_indices(indices, lengths, num_rows):
    """Keep the selected multiset, canonicalize valid traversal, ignore padding."""
    if indices.ndim != 2 or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected 2D signed integer indices")
    if lengths.numel() != indices.shape[0] or not 0 < num_rows < torch.iinfo(indices.dtype).max:
        raise ValueError("Invalid row lengths or bounds")
    width = indices.shape[1]
    columns = torch.arange(width, device=indices.device).unsqueeze(0)
    active = columns < lengths.clamp(min=0, max=width).reshape(-1, 1)
    valid = active & (indices >= 0) & (indices < num_rows)
    sentinel = torch.iinfo(indices.dtype).max
    ordered = torch.sort(torch.where(valid, indices, sentinel), dim=-1).values
    return torch.where(ordered == sentinel, -1, ordered)
_BF16_REFERENCE_INPUT_PROJ = (
    os.environ.get("VLLM_DSV4_BF16_REFERENCE_INPUT_PROJ", "0") == "1"
)
_WO_A_BF16_FAST = os.environ.get("VLLM_DSV4_WO_A_BF16_FAST", "0") == "1"
_WO_B_FP32_REDUCE = (
    os.environ.get("VLLM_DSV4_WO_B_FP32_REDUCE", "0") == "1"
)
_WO_B_FP64_REDUCE = (
    os.environ.get("VLLM_DSV4_WO_B_FP64_REDUCE", "0") == "1"
)
_WO_B_EAGER_REDUCE = (
    os.environ.get("VLLM_DSV4_WO_B_EAGER_REDUCE", "0") == "1"
)
_WO_B_DETERMINISTIC_GATHER = (
    os.environ.get("VLLM_DSV4_WO_B_DETERMINISTIC_GATHER", "0") == "1"
)
# Speedup A/B (default "rankstack" = byte-identical to the validated path).
# The shipping rank-stacked reduce all-reduces a [tp, T, H] plane stack to
# emulate all-gather for fixed-order summation -> 4x the payload of a plain
# [T, H] all-reduce. "plain_fp32" drops the stacking (4x less comm, RCCL-order
# sum; the only change is summation order, which the concurrency qualification
# showed produces benign near-tie nondeterminism). "plain_bf16" also halves the
# element width (8x less comm than rankstack) at some reduction precision cost.
_WO_B_REDUCE_MODE = os.environ.get("VLLM_DSV4_WO_B_REDUCE_MODE", "rankstack")

# Diagnostic-only: log once per worker process the effective WO_B flags and
# graph-mode settings, so a run can prove which path the workers selected.
log_worker_probe(
    f"site=attention.import wo_b_fp32_reduce={_WO_B_FP32_REDUCE} "
    f"wo_b_fp64_reduce={_WO_B_FP64_REDUCE} "
    f"wo_b_eager_reduce={_WO_B_EAGER_REDUCE} "
    f"wo_b_deterministic_gather={_WO_B_DETERMINISTIC_GATHER} "
    f"use_breakable_cudagraph="
    f"{os.environ.get('VLLM_USE_BREAKABLE_CUDAGRAPH', '0')} "
    f"cudagraph_mode_env={os.environ.get('VLLM_CUDAGRAPH_MODE', '-')}"
)


_DSV4_HOOK_ENTERED = False


class DeepseekV4RDNAAttention(DeepseekV4ROCMAiterMLAAttention):
    """DeepSeek-V4 sparse MLA attention for RDNA (fp16 activations)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._debug_layer_idx = extract_layer_index(self.prefix)
        self._debug_dump_row: int | None = None
        self._debug_dump_forward: int | None = None
        self._debug_dump_position_value: int | None = None
        self.register_buffer("_wo_b_rank_mask", None, persistent=False)
        if (
            _WO_B_FP32_REDUCE
            or _WO_B_FP64_REDUCE
            or _WO_B_DETERMINISTIC_GATHER
        ):
            # Preserve each rank's split-K FP32 result through the TP sum and
            # round to BF16 only after the complete row-parallel projection.
            # Casting local partials first makes the BF16 result depend on the
            # RCCL reduction order and compounds through long-context KV.
            self.wo_b._dsv4_reference_fp32_output = True

    def _dump_debug_stage(self, stage: str, value: torch.Tensor) -> None:
        global _DSV4_HOOK_ENTERED
        if __import__("os").environ.get("B43_OPERATIONS") == "1":
            from boundary43_ops import capture_op
            capture_op(self._debug_layer_idx, stage, value)
            from boundary43_kv_capture import capture_strides
            capture_strides(self._debug_layer_idx, stage, value)
            from boundary43_full_ops import capture_operation_rows
            capture_operation_rows(self._debug_layer_idx, stage, value)
        dump_dir = __import__("os").environ.get("VLLM_DSV4_DUMP")
        if dump_dir is None:
            return
        rank = get_tensor_model_parallel_rank()
        if not _DSV4_HOOK_ENTERED:
            import json

            effective_env = {
                key: val for key, val in os.environ.items()
                if key.startswith("VLLM_DSV4_DUMP") or key == "EAGER"
            }
            print(
                f"DSV4_HOOK_ENTERED rank={rank} layer={self._debug_layer_idx} "
                f"env={json.dumps(effective_env, sort_keys=True)}",
                flush=True,
            )
            _DSV4_HOOK_ENTERED = True

        def blocked(reason: str) -> None:
            seen = getattr(self, "_debug_dump_blocked", None)
            if seen is None:
                seen = self._debug_dump_blocked = set()
            key = (stage, reason)
            if key not in seen:
                print(
                    f"DSV4_DUMP_BLOCKED rank={rank} "
                    f"layer={self._debug_layer_idx} stage={stage} reason={reason}",
                    flush=True,
                )
                seen.add(key)
        # Skip dumping during cudagraph capture: the .cpu() copy below is illegal
        # while a stream is capturing (dummy warmup forwards). Real eager prefill
        # and uncaptured decode forwards still dump normally.
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            blocked("cudagraph_capture")
            return
        dump_layers = __import__("os").environ.get("VLLM_DSV4_DUMP_LAYERS")
        if dump_layers is not None and self._debug_layer_idx not in {
            int(value) for value in dump_layers.split(",")
        }:
            blocked("layer_excluded")
            return
        dump_row = getattr(self, "_debug_dump_row", None)
        if dump_row is None:
            dump_row = int(
                __import__("os").environ.get("VLLM_DSV4_DUMP_ROW", "0")
            )
            max_rows = int(
                __import__("os").environ.get("VLLM_DSV4_DUMP_MAX_ROWS", "1")
            )
            if value.shape[0] > max_rows:
                blocked(f"DUMP_MAX_ROWS={max_rows}_rows={value.shape[0]}")
                return
        if dump_row < 0 or dump_row >= value.shape[0]:
            blocked(f"row_out_of_range_row={dump_row}_rows={value.shape[0]}")
            return
        if stage == "topk_indices" and self.indexer is None:
            blocked("no_indexer_shared_buffer_is_not_a_selection")
            return
        if rank != 0:
            blocked("existing_rank0_only_gate")
            return
        import os as _os

        _os.makedirs(dump_dir, exist_ok=True)
        dump_forward = getattr(self, "_debug_dump_forward", None)
        dump_position = getattr(self, "_debug_dump_position_value", None)
        position_stem = f"p{dump_position:06d}_" if dump_position is not None else ""
        forward_stem = f"f{dump_forward:02d}_" if dump_forward is not None else ""
        batch_stages = {
            item
            for item in os.environ.get("VLLM_DSV4_DUMP_BATCH_STAGES", "").split(",")
            if item
        }
        dump_value = (
            value
            if (
                __import__("os").environ.get("VLLM_DSV4_DUMP_FULL", "0") == "1"
                or stage in batch_stages
            )
            else value[dump_row : dump_row + 1]
        )
        torch.save(
            dump_value.detach().float().cpu(),
            _os.path.join(
                dump_dir,
                f"vllm_{position_stem}{forward_stem}"
                f"L{self._debug_layer_idx:02d}_{stage}.pt",
            ),
        )

    def _dump_debug_rank_stage(self, stage: str, value: torch.Tensor) -> None:
        if __import__("os").environ.get("B43_OPERATIONS") == "1":
            from boundary43_ops import capture_op
            capture_op(self._debug_layer_idx, stage, value)
            from boundary43_kv_capture import capture_strides
            capture_strides(self._debug_layer_idx, stage, value)
            from boundary43_full_ops import capture_operation_rows
            capture_operation_rows(self._debug_layer_idx, stage, value)
        dump_dir = os.environ.get("VLLM_DSV4_DUMP")
        if dump_dir is None:
            return
        dump_layers = os.environ.get("VLLM_DSV4_DUMP_LAYERS")
        if dump_layers is not None and self._debug_layer_idx not in {
            int(value) for value in dump_layers.split(",")
        }:
            return
        dump_row = getattr(self, "_debug_dump_row", None)
        if dump_row is None:
            return
        if dump_row < 0 or dump_row >= value.shape[0]:
            return
        rank = get_tensor_model_parallel_rank()
        dump_forward = getattr(self, "_debug_dump_forward", None)
        dump_position = getattr(self, "_debug_dump_position_value", None)
        position_stem = f"p{dump_position:06d}_" if dump_position is not None else ""
        forward_stem = f"f{dump_forward:02d}_" if dump_forward is not None else ""
        os.makedirs(dump_dir, exist_ok=True)
        batch_stages = {
            item
            for item in os.environ.get("VLLM_DSV4_DUMP_BATCH_STAGES", "").split(",")
            if item
        }
        dump_value = (
            value
            if (
                os.environ.get("VLLM_DSV4_DUMP_FULL", "0") == "1"
                or stage in batch_stages
            )
            else value[dump_row : dump_row + 1]
        )
        torch.save(
            dump_value.detach().float().cpu(),
            os.path.join(
                dump_dir,
                f"vllm_{position_stem}{forward_stem}"
                f"L{self._debug_layer_idx:02d}_"
                f"{stage}_rank{rank}.pt",
            ),
        )

    def _dump_debug_attention_value(self, stage: str, value: torch.Tensor) -> None:
        """Save an already-selected attention diagnostic tensor on TP rank 0."""
        if os.environ.get("VLLM_DSV4_DUMP_ATTN_GATHER", "0") != "1":
            return
        dump_dir = os.environ.get("VLLM_DSV4_DUMP")
        dump_row = getattr(self, "_debug_dump_row", None)
        if dump_dir is None or dump_row is None or dump_row < 0:
            return
        dump_layers = os.environ.get("VLLM_DSV4_DUMP_LAYERS")
        if dump_layers is not None and self._debug_layer_idx not in {
            int(layer) for layer in dump_layers.split(",")
        }:
            return
        if get_tensor_model_parallel_rank() != 0:
            return
        dump_forward = getattr(self, "_debug_dump_forward", None)
        dump_position = getattr(self, "_debug_dump_position_value", None)
        position_stem = f"p{dump_position:06d}_" if dump_position is not None else ""
        forward_stem = f"f{dump_forward:02d}_" if dump_forward is not None else ""
        os.makedirs(dump_dir, exist_ok=True)
        torch.save(
            value.detach().cpu(),
            os.path.join(
                dump_dir,
                f"vllm_{position_stem}{forward_stem}"
                f"L{self._debug_layer_idx:02d}_{stage}.pt",
            ),
        )

    @staticmethod
    def _bf16_reference_linear(
        layer: torch.nn.Module,
        hidden_states: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor | None:
        weight = getattr(layer, "weight", None)
        scales = getattr(layer, "_rdna2_w8a16_scales", None)
        if scales is None:
            scales = getattr(layer, "weight_scale_inv", None)
        if scales is None:
            scales = getattr(layer, "weight_scale", None)
        if weight is None or scales is None:
            return None

        block_size = getattr(layer, "weight_block_size", None)
        if block_size is None:
            k = weight.shape[1]
            return _bf16_reference_mm(
                hidden_states,
                weight.t(),
                scales,
                k // scales.shape[0],
            )

        block_n, block_k = map(int, block_size)
        n, k = weight.shape
        scale_values = (
            scales.view(torch.float8_e8m0fnu).float()
            if scales.dtype == torch.uint8
            else scales.float()
        )
        if scale_values.shape == (k // block_k, n // block_n):
            scale_values = scale_values.t()
        if scale_values.shape != (n // block_n, k // block_k):
            raise RuntimeError(
                "unexpected block-scale shape: "
                f"weight={tuple(weight.shape)}, "
                f"scale={tuple(scale_values.shape)}, "
                f"block={tuple(block_size)}"
            )
        expanded_scales = scale_values.repeat_interleave(
            block_n, dim=0
        ).repeat_interleave(block_k, dim=1)
        dequant_weight = weight.float() * expanded_scales
        input_2d = hidden_states.reshape(-1, k)
        quantized_input = _dynamic_fp8_qdq(input_2d).float()
        result = torch.mm(quantized_input, dequant_weight.t()).to(out_dtype)
        return result.view(*hidden_states.shape[:-1], n)

    def _fused_wqa_wkv_gemm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if _BF16_REFERENCE_INPUT_PROJ and hidden_states.dtype == torch.bfloat16:
            result = self._bf16_reference_linear(
                self.fused_wqa_wkv, hidden_states
            )
        else:
            result = None
        if result is not None:
            self._dump_debug_stage("qr_kv", result)
            return result
        result = super()._fused_wqa_wkv_gemm(hidden_states)
        self._dump_debug_stage("qr_kv", result)
        return result

    def _wq_b_proj(
        self, qr: torch.Tensor, qr_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        if (
            _BF16_REFERENCE_INPUT_PROJ
            and qr.dtype == torch.bfloat16
            and qr_scale is None
        ):
            result = self._bf16_reference_linear(self.wq_b, qr)
            if result is not None:
                return result
        return super()._wq_b_proj(qr, qr_scale)

    @eager_break_during_capture
    def _wo_b_fp64_reduce_eager(
        self, output_parallel: torch.Tensor, output: torch.Tensor
    ) -> None:
        """Reduce FP32 TP partials outside graph replay and cast once.

        PYNCCL collectives capture successfully on gfx1030 but the replayed
        long-context path is not reliable on this four-V620 PCIe host.  The
        caller-owned output is required by ``BreakableCUDAGraphCapture`` so
        subsequent graph segments keep a stable tensor address.
        """
        if getattr(self.wo_b, "tp_size", 1) > 1:
            reduced = tensor_model_parallel_all_reduce(
                output_parallel.to(torch.float64)
            )
        else:
            reduced = output_parallel
        output.copy_(reduced)

    def _get_wo_b_rank_mask(self, output_parallel: torch.Tensor) -> torch.Tensor:
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        rank_mask = self._wo_b_rank_mask
        if (
            rank_mask is None
            or rank_mask.dtype != output_parallel.dtype
            or rank_mask.device != output_parallel.device
        ):
            rank_mask = torch.zeros(
                (tp_size, 1, 1),
                dtype=output_parallel.dtype,
                device=output_parallel.device,
            )
            rank_mask[tp_rank] = 1
            self._wo_b_rank_mask = rank_mask
        return rank_mask

    @eager_break_during_capture
    def _wo_b_rankstack_reduce_eager(
        self,
        output_parallel: torch.Tensor,
        rank_mask: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Run the exact rank-ordered TP reduction outside graph replay."""
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size > 1 and _WO_B_REDUCE_MODE != "rankstack":
            # Speedup path: plain all-reduce, 4x smaller payload than the
            # rank-stacked emulated all-gather. Same math, RCCL-order summation.
            src = output_parallel
            if _WO_B_REDUCE_MODE == "plain_bf16":
                src = output_parallel.to(torch.bfloat16)
            output.copy_(tensor_model_parallel_all_reduce(src))
            return
        gathered = output_parallel.unsqueeze(0) * rank_mask
        gathered = tensor_model_parallel_all_reduce(gathered)
        reduced = gathered[0]
        for rank in range(1, tp_size):
            reduced = reduced + gathered[rank]
        output.copy_(reduced)

    def _wo_b_proj(self, z: torch.Tensor) -> torch.Tensor:
        if _BF16_REFERENCE_INPUT_PROJ and z.dtype == torch.bfloat16:
            # Keep row-parallel partials and their TP reduction in FP32.  A
            # BF16 cast on every rank before the reduction does not reproduce
            # the checkpoint's full projection (which casts only once after
            # the complete dot product), and its per-layer error compounds
            # through mHC.
            result = self._bf16_reference_linear(
                self.wo_b, z, out_dtype=torch.float32
            )
            if result is not None:
                if getattr(self.wo_b, "tp_size", 1) > 1:
                    result = tensor_model_parallel_all_reduce(result)
                return result.to(z.dtype)
        if (
            _WO_B_FP64_REDUCE
            or _WO_B_DETERMINISTIC_GATHER
            or os.environ.get("VLLM_DSV4_DUMP_WO_B_PARTIAL", "0") == "1"
        ):
            output_parallel = self.wo_b.quant_method.apply(self.wo_b, z, None)
            self._dump_debug_rank_stage("wo_b_partial", output_parallel)
            if _WO_B_DETERMINISTIC_GATHER and _WO_B_EAGER_REDUCE:
                projected = torch.empty_like(output_parallel, dtype=z.dtype)
                self._wo_b_rankstack_reduce_eager(
                    output_parallel,
                    self._get_wo_b_rank_mask(output_parallel),
                    projected,
                )
                return projected
            if _WO_B_FP64_REDUCE and _WO_B_EAGER_REDUCE:
                projected = torch.empty_like(output_parallel, dtype=z.dtype)
                self._wo_b_fp64_reduce_eager(output_parallel, projected)
                return projected
            if getattr(self.wo_b, "tp_size", 1) > 1:
                if _WO_B_FP64_REDUCE:
                    # FP32 TP partials are exactly representable in FP64. For
                    # the four-way reduction used here, FP64 avoids the
                    # reduction-tree-dependent FP32 rounding that can cross a
                    # final BF16 boundary, without the 4x payload of the
                    # rank-stacked deterministic-gather workaround.
                    projected = tensor_model_parallel_all_reduce(
                        output_parallel.to(torch.float64)
                    )
                elif _WO_B_DETERMINISTIC_GATHER:
                    tp_size = get_tensor_model_parallel_world_size()
                    # RCCL all-gather is corrupt on this four-V620 PCIe host,
                    # for both tensor and list APIs. Put each source rank in
                    # its own otherwise-zero plane and use the already-proven
                    # all-reduce instead. Build the planes functionally rather
                    # than mutating a view of torch.zeros: the explicit data
                    # dependency is required for reliable CUDA-graph replay.
                    rank_mask = self._get_wo_b_rank_mask(output_parallel)
                    gathered = output_parallel.unsqueeze(0) * rank_mask
                    # Every reduced element has one non-zero contributor, so
                    # RCCL's reduction tree cannot change its value. The final
                    # TP sum below has an explicit rank order and therefore a
                    # stable BF16 rounding boundary.
                    gathered = tensor_model_parallel_all_reduce(gathered)
                    for gathered_rank in range(tp_size):
                        self._dump_debug_rank_stage(
                            f"wo_b_gathered{gathered_rank}",
                            gathered[gathered_rank],
                        )
                    projected = gathered[0]
                    for rank in range(1, tp_size):
                        projected = projected + gathered[rank]
                else:
                    projected = tensor_model_parallel_all_reduce(output_parallel)
            else:
                projected = output_parallel
        else:
            projected = self.wo_b(z)
        return (
            projected.to(z.dtype)
            if (
                _WO_B_FP32_REDUCE
                or _WO_B_FP64_REDUCE
                or _WO_B_DETERMINISTIC_GATHER
            )
            else projected
        )

    def _split_qkv_and_norm(
        self, qr_kv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        qr, qr_scale, kv = super()._split_qkv_and_norm(qr_kv)
        self._dump_debug_stage("qr_norm", qr)
        self._dump_debug_stage("kv_norm", kv)
        return qr, qr_scale, kv

    # ── KV insert ──────────────────────────────────────────────────────────
    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        self._dump_debug_stage("q_pre_norm", q)
        swa_kv_cache = self.swa_cache_layer.kv_cache
        if (
            not isinstance(attn_metadata, dict)
            or swa_kv_cache.dtype != torch.uint8
            or not rdna_ops.has_qnorm_rope_kv_insert()
        ):
            result = super()._fused_qnorm_rope_kv_insert(
                q, kv, positions, attn_metadata
            )
            self._dump_debug_stage("q_ready", result)
            return result
        swa_metadata = cast(
            DeepseekV4ROCMAiterSparseSWAMetadata | None,
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None
        apply_q_norm = True
        if _BF16_REFERENCE_INPUT_PROJ and q.dtype == torch.bfloat16:
            q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + self.eps)
            apply_q_norm = False
        result = rdna_ops.qnorm_rope_kv_insert(
            q.contiguous(),
            kv.contiguous(),
            swa_kv_cache.view(swa_kv_cache.shape[0], -1),
            swa_metadata.slot_mapping,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.padded_heads,
            self.eps,
            swa_metadata.block_size,
            apply_q_norm=apply_q_norm,
        )
        self._dump_debug_stage("q_ready", result)
        return result

    # ── Output projection ──────────────────────────────────────────────────
    def _o_proj(self, o: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # forward_mqa already inverse-RoPE'd every row (the HIP decode does
        # not fuse it), so only the wo_a bmm and wo_b remain.
        num_tokens = o.shape[0]
        self._dump_debug_stage("mqa_out", o)
        groups = self.n_local_groups
        o_ref = o.reshape(num_tokens, groups, -1)
        # The checkpoint reference dequantizes wo_a to BF16 once and applies
        # it directly.  Keep that exact path available for the correctness
        # oracle instead of activation-Q/DQ through the W8A16 fast kernel.
        wo_a = (
            None
            if _BF16_REFERENCE_INPUT_PROJ and o.dtype == torch.bfloat16
            else self._wo_a_w8a16()
        )
        if wo_a is None:
            w = _get_cached_wo_a_bf16(
                self.wo_a, groups, self.o_lora_rank, o_ref.shape[-1], dtype=o.dtype
            )
            z = torch.einsum("tgd,grd->tgr", o_ref, w)
            self._dump_debug_stage("wo_a_out", z)
            projected = self._wo_b_proj(z.flatten(1))
            self._dump_debug_stage("wo_b_out", projected)
            return projected
        # fp8 wo_a straight from the checkpoint on the RDNA W8A16 kernel, one
        # GEMM per local group: no dequantized fp16 copy (~0.7 GB at TP=4).
        weights, scales, group_size = wo_a
        o_g = o_ref.transpose(0, 1).contiguous()  # [G, T, D]
        # W8A16 kernel for decode-sized M (atomic epilogue: zeroed output),
        # per-call dequant + rocBLAS for prefill; no persistent fp16 copy.
        small = num_tokens <= W8A16_FP8_MAX_TOKENS
        z = (torch.zeros if small else torch.empty)(
            groups, num_tokens, self.o_lora_rank, dtype=o.dtype, device=o.device
        )
        for g in range(groups):
            if _WO_A_BF16_FAST and o_g[g].dtype == torch.bfloat16:
                w8a16_fp8_bf16_fp32_mm(
                    o_g[g], weights[g], scales[g], group_size, out=z[g]
                )
            else:
                w8a16_fp8_mm(
                    o_g[g],
                    weights[g],
                    scales[g],
                    group_size,
                    out=z[g],
                    out_zeroed=small,
                )
        z = z.transpose(0, 1)
        self._dump_debug_stage("wo_a_out", z)
        projected = self._wo_b_proj(z.reshape(num_tokens, -1))
        self._dump_debug_stage("wo_b_out", projected)
        return projected

    def _wo_a_w8a16(
        self,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], int] | None:
        """Per-group [K, N] fp8 bytes + [K/128, N] fp16 scales for wo_a.

        Built once (the first call is in the profile run, before capture);
        None when wo_a is not block-fp8 or the kernel is missing, which keeps
        the dequantized einsum path.
        """
        cached = getattr(self, "_wo_a_w8a16_cache", False)
        if cached is not False:
            return cached
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            get_fp8_block_weight_scale,
        )

        weight = self.wo_a.weight
        scale = get_fp8_block_weight_scale(self.wo_a)
        result = None
        if (
            hasattr(torch.ops._rocm_C, "gemm_w8a16_fp8_dense")
            and scale is not None
            and weight.element_size() == 1
            and weight.dtype == torch.float8_e4m3fn
            and weight.dim() == 2
            and scale.dim() == 2
        ):
            groups, rank = self.n_local_groups, self.o_lora_rank
            hidden = weight.shape[1]
            rows_per_block = rank * groups // scale.shape[0]
            k_block = hidden // scale.shape[1]
            w = weight.reshape(groups, rank, hidden)
            s = scale.float().reshape(groups, rank // rows_per_block, -1)
            weights = [w[g].t().contiguous().view(torch.uint8) for g in range(groups)]
            scale_dtype = torch.float32 if _WO_A_BF16_FAST else torch.float16
            scales = [
                s[g]
                .t()
                .repeat_interleave(rows_per_block, dim=1)
                .to(scale_dtype)
                .contiguous()
                for g in range(groups)
            ]
            result = (weights, scales, k_block)
        self._wo_a_w8a16_cache = result
        return result

    # ── Attention ──────────────────────────────────────────────────────────
    def _gather_workspace_shape(self, q: torch.Tensor) -> tuple[int, int, int]:
        swa_only = self.compress_ratio <= 1
        n = (
            0
            if swa_only
            else (self.max_model_len + self.compress_ratio - 1) // self.compress_ratio
        )
        m = n + self.window_size + self.max_num_batched_tokens
        return (self.PREFILL_CHUNK_SIZE, m, q.shape[-1])

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        assert output.shape == q.shape and output.dtype == q.dtype
        self._dump_debug_stage("q_ready_mqa", q)
        self._dump_debug_stage("kv_ready", kv)
        self._dump_debug_attention_value("attn_batch_positions", positions)
        self._dump_debug_attention_value("attn_batch_kv_input", kv)
        if self.topk_indices_buffer is not None:
            self._dump_debug_stage(
                "topk_indices", self.topk_indices_buffer[: q.shape[0]]
            )
        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata is None:
            # Profile run: reserve the gather workspace prefill uses, in the
            # activation dtype.
            current_workspace_manager().get_simultaneous(
                (self._gather_workspace_shape(q), q.dtype),
            )
            output.zero_()
            return

        assert isinstance(attn_metadata, dict)
        mla_metadata = cast(
            DeepseekV4ROCMAiterMLASparseMetadata | None,
            attn_metadata.get(self.prefix),
        )
        swa_metadata = cast(
            DeepseekV4ROCMAiterSparseSWAMetadata | None,
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_only = self.compress_ratio <= 1
        compressed_cache = self.kv_cache if not swa_only else None
        num_decode_tokens = swa_metadata.num_decode_tokens

        if swa_metadata.num_prefills > 0:
            self._forward_prefill(
                q=q[num_decode_tokens:],
                positions=positions[num_decode_tokens:],
                compressed_k_cache=compressed_cache,
                swa_k_cache=self.swa_cache_layer.kv_cache,
                output=output[num_decode_tokens:],
                attn_metadata=mla_metadata,
                swa_metadata=swa_metadata,
            )
        if swa_metadata.num_decodes > 0:
            self._forward_decode_rdna(
                q[:num_decode_tokens],
                compressed_cache,
                swa_metadata,
                mla_metadata,
                swa_only,
                output[:num_decode_tokens],
            )
        self._dump_debug_stage("mqa_before_inverse_rope", output)
        rocm_inverse_rope_rows_(
            output[:, : self.n_local_heads, :],
            positions,
            self.rotary_emb.cos_sin_cache,
            self.rope_head_dim,
        )
        self._dump_debug_attention_value("attn_batch_output", output)
        self._dump_debug_stage("mqa_after_inverse_rope", output)

    def _forward_decode_rdna(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_metadata: DeepseekV4ROCMAiterSparseSWAMetadata,
        attn_metadata: DeepseekV4ROCMAiterMLASparseMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        num_decode_tokens = swa_metadata.num_decode_tokens
        topk_ragged_indices = None
        topk_ragged_indptr = None
        if not swa_only:
            assert attn_metadata is not None
            if self.compress_ratio == 4:
                assert self.topk_indices_buffer is not None
                assert swa_metadata.is_valid_token is not None
                decode_indices = self.topk_indices_buffer[:num_decode_tokens]
                if os.environ.get("VLLM_DSV4_CANONICAL_DECODE_INDICES", "0") == "1":
                    # Keep valid logical IDs before negative CSR padding. Never
                    # mutate the producer's shared index buffer or sort slots.
                    sort_keys = decode_indices.bitwise_xor(
                        torch.iinfo(decode_indices.dtype).min
                    )
                    order = torch.argsort(sort_keys, dim=-1)
                    decode_indices = decode_indices.gather(-1, order)
                topk_ragged_indices, topk_ragged_indptr, _ = (
                    compute_global_topk_ragged_indices_and_indptr(
                        decode_indices,
                        swa_metadata.token_to_req_indices,
                        attn_metadata.block_table[: swa_metadata.num_decodes],
                        attn_metadata.block_size // self.compress_ratio,
                        swa_metadata.is_valid_token[:num_decode_tokens],
                    )
                )
            else:
                topk_ragged_indices = attn_metadata.c128a_decode_topk_ragged_indices
                topk_ragged_indptr = attn_metadata.c128a_decode_topk_ragged_indptr
        assert swa_metadata.decode_swa_ragged_indices is not None
        assert swa_metadata.decode_swa_ragged_indptr is not None
        _hip_sparse_attn_decode(
            q=q,
            kv_cache=kv_cache,
            swa_k_cache=self.swa_cache_layer.kv_cache,
            swa_only=swa_only,
            topk_ragged_indices=topk_ragged_indices,
            topk_ragged_indptr=topk_ragged_indptr,
            swa_ragged_indices=swa_metadata.decode_swa_ragged_indices,
            swa_ragged_indptr=swa_metadata.decode_swa_ragged_indptr,
            attn_sink=self.attn_sink,
            scale=self.scale,
            output=output,
        )

    def _forward_prefill(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: DeepseekV4ROCMAiterMLASparseMetadata | None,
        swa_metadata: DeepseekV4ROCMAiterSparseSWAMetadata,
    ) -> None:
        swa_only = attn_metadata is None
        num_prefills = swa_metadata.num_prefills
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        seq_lens = swa_metadata.prefill_seq_lens
        gather_lens = swa_metadata.prefill_gather_lens
        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        query_start_loc = swa_metadata.query_start_loc
        assert seq_lens is not None and gather_lens is not None
        assert query_start_loc_cpu is not None and query_start_loc is not None
        prefill_token_base = query_start_loc_cpu[num_decodes]
        left_visible = swa_metadata.prefill_left_visible
        right_visible = swa_metadata.prefill_right_visible
        if left_visible is not None:
            assert right_visible is not None
            left_visible = left_visible[num_decode_tokens:]
            right_visible = right_visible[num_decode_tokens:]

        assert self.topk_indices_buffer is not None
        if swa_only:
            topk_indices = self.topk_indices_buffer[num_decode_tokens:]
            top_k = 0
            n_compressed = 0
        else:
            if self.compress_ratio == 4:
                topk_indices = self.topk_indices_buffer[num_decode_tokens:][
                    :num_prefill_tokens
                ]
            else:
                assert attn_metadata is not None
                topk_indices = attn_metadata.c128a_prefill_topk_indices
            assert topk_indices is not None
            top_k = topk_indices.shape[-1]
            n_compressed = (
                self.max_model_len + self.compress_ratio - 1
            ) // self.compress_ratio

        workspace_shape = self._gather_workspace_shape(q)
        m_rows = workspace_shape[1]
        kv = current_workspace_manager().get_simultaneous(
            (workspace_shape, q.dtype),
        )[0]
        kv_rows = kv.view(-1, q.shape[-1])
        sink = self.attn_sink[: q.shape[1]]

        for chunk_start in range(0, num_prefills, self.PREFILL_CHUNK_SIZE):
            chunk_end = min(chunk_start + self.PREFILL_CHUNK_SIZE, num_prefills)
            chunk_size = chunk_end - chunk_start
            if not swa_only:
                assert attn_metadata is not None and compressed_k_cache is not None
                block_table = attn_metadata.block_table[num_decodes:]
                dequantize_and_gather_k_cache(
                    kv[:chunk_size],
                    compressed_k_cache,
                    seq_lens=seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                    gather_lens=None,
                    block_table=block_table[chunk_start:chunk_end],
                    block_size=attn_metadata.block_size // self.compress_ratio,
                    offset=0,
                    use_fnuz=False,
                )
            swa_block_table = swa_metadata.block_table[num_decodes:]
            dequantize_and_gather_k_cache(
                kv[:chunk_size],
                swa_k_cache,
                seq_lens=seq_lens[chunk_start:chunk_end],
                gather_lens=gather_lens[chunk_start:chunk_end],
                block_table=swa_block_table[chunk_start:chunk_end],
                block_size=swa_metadata.block_size,
                offset=n_compressed,
                use_fnuz=False,
            )

            query_start = int(
                query_start_loc_cpu[num_decodes + chunk_start] - prefill_token_base
            )
            query_end = int(
                query_start_loc_cpu[num_decodes + chunk_end] - prefill_token_base
            )
            combined_indices, combined_lens = combine_topk_swa_indices(
                topk_indices[query_start:query_end],
                query_start_loc[
                    num_decodes + chunk_start : num_decodes + chunk_end + 1
                ],
                seq_lens[chunk_start:chunk_end],
                gather_lens[chunk_start:chunk_end],
                self.window_size,
                self.compress_ratio,
                top_k,
                m_rows,
                n_compressed,
                max_image_tokens=self.max_image_tokens,
                left_visible=(
                    left_visible[query_start:query_end]
                    if left_visible is not None
                    else None
                ),
                right_visible=(
                    right_visible[query_start:query_end]
                    if right_visible is not None
                    else None
                ),
            )
            if _CANONICAL_PREFILL_INDICES and self.compress_ratio == 4:
                combined_indices = _canonicalize_sparse_indices(
                    combined_indices, combined_lens, kv_rows.shape[0]
                )
            ragged_indices, ragged_indptr = build_ragged_indices_from_dense(
                combined_indices, combined_lens, num_rows=kv_rows.shape[0]
            )
            if os.environ.get("B43_OPERATIONS") == "1":
                from boundary43_kv_capture import capture_referenced_kv
                capture_referenced_kv(
                    self, query_start, query_end, kv_rows,
                    ragged_indices, ragged_indptr, sink,
                )
            dump_row = getattr(self, "_debug_dump_row", None)
            if (
                os.environ.get("VLLM_DSV4_DUMP_ATTN_GATHER", "0") == "1"
                and dump_row is not None
                and query_start <= dump_row < query_end
            ):
                query_row = dump_row - query_start
                range_start = int(ragged_indptr[query_row])
                range_end = int(ragged_indptr[query_row + 1])
                target_indices = ragged_indices[range_start:range_end]
                self._dump_debug_attention_value(
                    "attn_ragged_indices", target_indices
                )
                self._dump_debug_attention_value(
                    "attn_combined_indices",
                    combined_indices[query_row : query_row + 1],
                )
                self._dump_debug_attention_value(
                    "attn_combined_len",
                    combined_lens[query_row : query_row + 1],
                )
                self._dump_debug_attention_value(
                    "attn_gathered_kv", kv_rows[target_indices.long()]
                )
                request_row = int(
                    torch.searchsorted(
                        query_start_loc[
                            num_decodes + chunk_start : num_decodes + chunk_end + 1
                        ],
                        query_start_loc[num_decodes] + dump_row,
                        right=True,
                    )
                    - 1
                )
                self._dump_debug_attention_value(
                    "attn_swa_block_table",
                    swa_block_table[
                        chunk_start + request_row : chunk_start + request_row + 1
                    ],
                )
                self._dump_debug_attention_value(
                    "attn_seq_len",
                    seq_lens[
                        chunk_start + request_row : chunk_start + request_row + 1
                    ],
                )
                self._dump_debug_attention_value(
                    "attn_gather_len",
                    gather_lens[
                        chunk_start + request_row : chunk_start + request_row + 1
                    ],
                )
            rdna_ops.sparse_mla_prefill(
                q[query_start:query_end],
                kv_rows,
                ragged_indices,
                ragged_indptr,
                kv_rows.shape[0],
                self.scale,
                sink,
                output[query_start:query_end],
            )
