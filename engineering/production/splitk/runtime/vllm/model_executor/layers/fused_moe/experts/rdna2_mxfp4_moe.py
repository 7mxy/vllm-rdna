# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA2 (gfx1030) MXFP4 fused MoE experts class.

This wraps the custom HIP kernel ``moe_mxfp4_gemm_rdna2`` (registered in
``vllm/_custom_ops.py``) into vLLM's ``FusedMoEExpertsModular`` interface
so the oracle can select it for DeepSeek-V4 on gfx1030.

The kernel is called twice per MoE layer:
  1. w1+w3 GEMM: ``moe_mxfp4_gemm_rdna2(x, w13_packed, ..., output_topk=0)``
     -> ``[M*top_k, 2*N_inter]``  (no activation, no topk reduction)
  2. SwiGLU activation: applied in Python (or via a torch._C op).
  3. w2 GEMM: ``moe_mxfp4_gemm_rdna2(activated, w2_packed, ...,
     output_topk=1)`` -> ``[M, K]``  (topk reduction fused into epilogue)

This pattern matches the standard vLLM MoE flow but with our native
HIP kernel instead of AITER or Triton.
"""

import os

import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    MoEActivation,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEActivationFormat,
    FusedMoEExpertsModular,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8StaticTensorSym,
    kMxfp4Static,
)

logger = init_logger(__name__)

_DEBUG_NAN = os.environ.get("VLLM_RDNA2_MOE_DEBUG_NAN", "0") == "1"
_BF16_REFERENCE = os.environ.get("VLLM_RDNA2_MOE_BF16_REFERENCE", "0") == "1"
_BF16_FAST = os.environ.get("VLLM_RDNA2_MOE_BF16_FAST", "0") == "1"
_BF16_FP8_DOT = os.environ.get("VLLM_RDNA2_MOE_FP8_DOT", "0") == "1"

_E2M1_CODEBOOK = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _dequantize_rdna2_mxfp4_expert(
    packed: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Decode one K-first RDNA2 expert to a float32 [K, N] matrix."""
    k_div_8, n = packed.shape
    raw = packed.contiguous().view(torch.uint8).view(k_div_8, n, 4)
    codes = torch.stack((raw & 0x0F, raw >> 4), dim=-1)
    codes = codes.reshape(k_div_8, n, 8).permute(0, 2, 1).reshape(-1, n)
    codebook = torch.tensor(
        _E2M1_CODEBOOK, dtype=torch.float32, device=packed.device
    )
    values = codebook[codes.long()]
    # vLLM stores the E8M0 tensor as raw uint8 after weight processing, while
    # checkpoints expose the same bytes as float8_e8m0fnu.  Numeric uint8 ->
    # float conversion would turn exponent bytes into values around 100-130.
    scale_values = (
        scales.view(torch.float8_e8m0fnu).float()
        if scales.dtype == torch.uint8
        else scales.float()
    )
    expanded_scales = scale_values.repeat_interleave(32, dim=0)
    return values * expanded_scales


def _dynamic_fp8_qdq(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Match the checkpoint reference's UE8M0-scaled E4M3 activation Q/DQ."""
    n = x.shape[-1]
    blocks = x.float().reshape(-1, n // block_size, block_size)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    scale = scale.to(torch.float8_e8m0fnu).float()
    quantized = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    quantized = quantized.to(torch.float8_e4m3fn)
    return (quantized.float() * scale.unsqueeze(-1)).reshape_as(x)


def _dynamic_fp8_quantize(
    x: torch.Tensor, block_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return checkpoint-native E4M3 bytes and UE8M0 block scales."""
    n = x.shape[-1]
    blocks = x.float().reshape(-1, n // block_size, block_size)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    scale_e8m0 = torch.exp2(torch.ceil(torch.log2(amax / 448.0))).to(
        torch.float8_e8m0fnu
    )
    scale = scale_e8m0.float()
    quantized = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    return quantized.to(torch.float8_e4m3fn).reshape_as(x), scale_e8m0


BLOCK_KN_SIZE = 256


def _mxfp4_fp8_gemm_deterministic(
    gemm,
    quantized_input: torch.Tensor,
    input_scales: torch.Tensor,
    out: torch.Tensor,
    w: torch.Tensor,
    w_scales: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk: int,
    block_size_m: int,
    device: torch.device,
) -> None:
    """Issue the RDNA2 MXFP4 FP8 GEMM with a deterministic K reduction.

    The HIP kernel splits K across ``grid.z = ceil(size_k / 256)`` blocks and
    accumulates each output row's partials with ``atomicAdd``, so the FP32
    rounding (and occasionally one BF16 ULP) depends on scheduling. With
    ``VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK=1`` the GEMM is issued once per
    256-element K chunk so every call has ``grid.z == 1`` (a single writer per
    output row), and the chunk outputs are summed in a fixed order. The result
    is numerically equivalent within the same tolerance but bit-reproducible.
    """
    size_k = quantized_input.shape[1]
    if os.environ.get("VLLM_DSV4_MOE_DETERMINISTIC_SPLITK") == "1":
        if os.environ.get("VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK") != "1":
            raise RuntimeError("Isolated split-K requires the corrected K-chunk reference flag")
        if size_k > BLOCK_KN_SIZE:
            from dsv4_splitk_loader import ordered

            ordered(
                quantized_input, input_scales, out, w, w_scales,
                sorted_token_ids, expert_ids, num_tokens_post_padded,
                topk, block_size_m,
            )
            return
    if (
        os.environ.get("VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK") != "1"
        or size_k <= BLOCK_KN_SIZE
    ):
        gemm(
            quantized_input, input_scales, out, w, w_scales,
            torch.empty(0, device=device), sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk, block_size_m, False, 0,
        )
        return
    for k0 in range(0, size_k, BLOCK_KN_SIZE):
        k1 = min(k0 + BLOCK_KN_SIZE, size_k)
        part = torch.zeros_like(out)
        gemm(
            quantized_input[:, k0:k1].contiguous(),
            input_scales[:, k0 // 128 : k1 // 128].contiguous(),
            part,
            w[:, k0 // 8 : k1 // 8, :].contiguous(),
            w_scales[:, k0 // 32 : k1 // 32, :].contiguous(),
            torch.empty(0, device=device), sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk, block_size_m, False, 0,
        )
        out.add_(part)


def _swiglu_split(x: torch.Tensor, limit: float | None = None) -> torch.Tensor:
    """SwiGLU: split last dim into (gate, up), apply silu(gate) * up.

    ``limit`` is the checkpoint's ``swiglu_limit`` (``gemm1_clamp_limit``):
    gate is clamped from above and up to [-limit, limit] first, matching
    ``SiluAndMulWithClamp``. DeepSeek-V4 relies on it; without the clamp a
    few experts' activations grow until the fp16 residual stream overflows.

    One fused kernel (``silu_and_mul[_with_clamp]``) instead of the
    chunk/clamp/silu/mul chain.
    """
    out = torch.empty(
        x.shape[:-1] + (x.shape[-1] // 2,), dtype=x.dtype, device=x.device
    )
    if limit is not None:
        torch.ops._C.silu_and_mul_with_clamp(out, x, float(limit), 1.0, 0.0)
    else:
        torch.ops._C.silu_and_mul(out, x)
    return out


def _block_size_m(num_tokens: int) -> int:
    """Rows per routed block (kernel supports 1, 2, 4, 8).

    Measured on V620 at DeepSeek-V4-Flash TP=4 shapes (E=128, top-6,
    K=4096, N=2x512): a block pads every expert's row group to a multiple
    of block_size_m, so few tokens want small blocks (M=1: 0.61 ms with 1
    vs 1.07 ms with 8 for both GEMMs) and many tokens want large ones
    (M=256: 32 ms with 8 vs 87 ms with 1).
    """
    if num_tokens <= 4:
        return 1
    if num_tokens <= 32:
        return 2
    if num_tokens <= 128:
        return 4
    return 8


class RDNA2Mxfp4MoEExperts(FusedMoEExpertsModular):
    """RDNA2 (gfx1030) MXFP4 fused MoE experts using our custom HIP kernel."""

    expects_unquantized_inputs: bool = True

    @staticmethod
    def _supports_current_device() -> bool:
        if not hasattr(torch.ops, "_rocm_C"):
            return False
        return hasattr(torch.ops._rocm_C, "moe_mxfp4_gemm_rdna2")

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # Our kernel: MXFP4 weights, FP8 dense activations (DeepSeek-V4)
        # or unquantized activations (smoke tests).
        return (weight_key, activation_key) in (
            (kMxfp4Static, kFp8StaticTensorSym),
            (kMxfp4Static, None),
        )

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (MoEActivation.SWIGLUOAI, MoEActivation.SILU)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config) -> bool:
        return True

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return routing_method == RoutingMethodType.DeepseekV4

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype,
        routing_method: RoutingMethodType,
    ) -> bool:
        return router_logits_dtype in (torch.float16, torch.bfloat16, torch.float32)

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        return hidden_dim % 256 == 0

    @staticmethod
    def activation_format() -> FusedMoEActivationFormat:
        return FusedMoEActivationFormat.Standard

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # intermediate buffer holds the activated w1+w3 output
        N_inter = self.adjust_N_for_activation(N, activation)
        workspace1 = (M * topk, N_inter)
        workspace2 = (0, 0)
        output = (M, K)
        return (workspace1, workspace2, output)

    def finalize_weight_and_reduce_impl(self):
        # Kernel fuses topk reduction in output_topk=1 epilogue
        return TopKWeightAndReduceNoOP()

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Cache weight scales from the FusedMoE parent layer. These are
        # the per-block UE8M0 scales for the MXFP4 weights, which the
        # kernel needs but the modular apply() signature does not pass
        # (a1q_scale/a2_scale are input quant scales, not weight scales).
        self.w13_weight_scale = layer.w13_weight_scale
        self.w2_weight_scale = layer.w2_weight_scale

    def _apply_bf16_reference(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:
        """Correctness path that never converts BF16 expert inputs to FP16.

        gfx1030 has no native BF16 dot instruction.  The fast HIP path works
        around that by converting activations to FP16 and accumulating
        K-split partials through FP16 atomics.  This diagnostic path instead
        dequantizes only the selected experts, reproduces the checkpoint's
        dynamic FP8 activation Q/DQ, and accumulates GEMMs and expert sums in
        FP32.  It is intentionally slow and is gated by an environment flag.
        """
        if hidden_states.dtype != torch.bfloat16:
            raise ValueError(
                "VLLM_RDNA2_MOE_BF16_REFERENCE requires bfloat16 hidden states"
            )

        logger.warning_once(
            "Using correctness-first RDNA2 MXFP4 MoE: BF16 inputs, dynamic "
            "FP8 activation Q/DQ, and FP32 GEMM/expert accumulation."
        )
        w13_scales = self.w13_weight_scale
        w2_scales = self.w2_weight_scale
        result = torch.zeros_like(hidden_states, dtype=torch.float32)
        limit = getattr(self.quant_config, "gemm1_clamp_limit", None)

        _wdump = os.environ.get("VLLM_DSV4_WDUMP")
        if (
            _wdump
            and hidden_states.shape[0] == 1
            and not getattr(RDNA2Mxfp4MoEExperts, "_wdumped", False)
        ):
            RDNA2Mxfp4MoEExperts._wdumped = True
            os.makedirs(_wdump, exist_ok=True)
            torch.save(topk_ids.detach().cpu(), os.path.join(_wdump, "topk_ids.pt"))
            torch.save(
                topk_weights.detach().float().cpu(),
                os.path.join(_wdump, "topk_weights.pt"),
            )
            _ge = 9
            _le = int(expert_map[_ge].item()) if expert_map is not None else _ge
            if _le >= 0:
                _gu = _dequantize_rdna2_mxfp4_expert(w1[_le], w13_scales[_le])
                torch.save(
                    _gu.detach().float().cpu(),
                    os.path.join(_wdump, "expert9_gate_up.pt"),
                )

        for global_expert in sorted(topk_ids.unique().tolist()):
            local_expert = int(global_expert)
            if expert_map is not None:
                local_expert = int(expert_map[local_expert].item())
            if local_expert < 0:
                continue

            token_rows, topk_slots = torch.where(topk_ids == global_expert)
            expert_input = _dynamic_fp8_qdq(hidden_states[token_rows])
            gate_up_weight = _dequantize_rdna2_mxfp4_expert(
                w1[local_expert], w13_scales[local_expert]
            )
            gate_up = torch.nn.functional.linear(
                expert_input, gate_up_weight.t().contiguous()
            ).to(torch.bfloat16).float()
            gate, up = gate_up.chunk(2, dim=-1)
            if limit is not None:
                gate = gate.clamp(max=float(limit))
                up = up.clamp(min=-float(limit), max=float(limit))
            activated = torch.nn.functional.silu(gate) * up
            activated *= topk_weights[token_rows, topk_slots].unsqueeze(-1)

            down_input = _dynamic_fp8_qdq(activated.to(torch.bfloat16))
            down_weight = _dequantize_rdna2_mxfp4_expert(
                w2[local_expert], w2_scales[local_expert]
            )
            down = torch.nn.functional.linear(
                down_input, down_weight.t().contiguous()
            ).to(torch.bfloat16).float()
            result[token_rows] += down

        output.copy_(result.to(output.dtype))

    def _apply_bf16_fast(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
    ) -> None:
        """Compressed MXFP4 kernel with BF16 inputs and FP32 partials.

        Unlike the legacy RDNA2 fast path, this never converts model
        activations to FP16 and never accumulates K-split or expert partials
        through FP16 atomics. Activations are Q/DQ'd exactly as the checkpoint
        runtime specifies, the HIP kernel consumes BF16 values directly, and
        its compressed E2M1 weights accumulate into FP32 slot buffers.
        """
        if hidden_states.dtype != torch.bfloat16:
            raise ValueError("VLLM_RDNA2_MOE_BF16_FAST requires BF16 inputs")

        logger.warning_once(
            "Using RDNA2 MXFP4 BF16 fast path: compressed weights, dynamic "
            "FP8 activations, %s, and FP32 partial accumulation.",
            "FP8 V_DOT2 products" if _BF16_FP8_DOT else "scalar BF16/E2M1 products",
        )
        local_num_experts = w1.shape[0]
        if global_num_experts == -1:
            global_num_experts = local_num_experts
        topk = topk_ids.size(1)
        num_tokens = hidden_states.size(0)
        block_size_m = _block_size_m(num_tokens)
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            block_size_m,
            # With EP this must be the global count.  The alignment op first
            # buckets global IDs, then expert_map converts them to local IDs.
            # Passing the local count silently loses routes above that range.
            global_num_experts,
            expert_map,
            ignore_invalid_experts=True,
        )

        w13_scales = self.w13_weight_scale
        gate_up_accum = torch.zeros(
            num_tokens * topk,
            w1.shape[2],
            dtype=torch.float32,
            device=hidden_states.device,
        )
        if _BF16_FP8_DOT:
            quantized_input, input_scales = _dynamic_fp8_quantize(hidden_states)
            gemm = ops.moe_mxfp4_fp8_gemm_rdna2
            gemm_args = (quantized_input, input_scales)
        else:
            quantized_input = _dynamic_fp8_qdq(hidden_states).to(torch.bfloat16)
            gemm = ops.moe_mxfp4_gemm_rdna2
            gemm_args = (quantized_input,)
        if _BF16_FP8_DOT:
            _mxfp4_fp8_gemm_deterministic(
                gemm, quantized_input, input_scales, gate_up_accum, w1,
                w13_scales, sorted_token_ids, expert_ids,
                num_tokens_post_padded, topk, block_size_m, hidden_states.device,
            )
        else:
            gemm(
                *gemm_args,
                gate_up_accum,
                w1,
                w13_scales,
                torch.empty(0, device=hidden_states.device),
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                topk,
                block_size_m,
                False,
                0,
            )

        # Match the model's BF16 projection boundary and FP32 SwiGLU. Router
        # weights are applied before the second activation Q/DQ, as in the
        # bundled reference (not in the GEMM epilogue).
        gate, up = gate_up_accum.to(torch.bfloat16).float().chunk(2, dim=-1)
        limit = getattr(self.quant_config, "gemm1_clamp_limit", None)
        if limit is not None:
            gate = gate.clamp(max=float(limit))
            up = up.clamp(min=-float(limit), max=float(limit))
        activated = torch.nn.functional.silu(gate) * up
        activated *= topk_weights.reshape(-1, 1)
        down_source = activated.to(torch.bfloat16)
        if _BF16_FP8_DOT:
            down_input, down_scales = _dynamic_fp8_quantize(down_source)
            down_gemm_args = (down_input, down_scales)
        else:
            down_input = _dynamic_fp8_qdq(down_source).to(torch.bfloat16)
            down_gemm_args = (down_input,)

        # Keep one output row per routed slot so each complete expert result
        # can be rounded to BF16 before the expert sum, matching the reference
        # model. Only K-split partials target the same FP32 row in the kernel.
        down_accum = torch.zeros(
            num_tokens * topk,
            hidden_states.shape[-1],
            dtype=torch.float32,
            device=hidden_states.device,
        )
        if _BF16_FP8_DOT:
            _mxfp4_fp8_gemm_deterministic(
                gemm, down_input, down_scales, down_accum, w2,
                self.w2_weight_scale, sorted_token_ids, expert_ids,
                num_tokens_post_padded, 1, block_size_m, hidden_states.device,
            )
        else:
            gemm(
                *down_gemm_args,
                down_accum,
                w2,
                self.w2_weight_scale,
                torch.empty(0, device=hidden_states.device),
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                1,
                block_size_m,
                False,
                0,
            )
        expert_outputs = down_accum.to(torch.bfloat16).float().view(
            num_tokens, topk, -1
        )
        output.copy_(expert_outputs.sum(dim=1).to(output.dtype))

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta,
        apply_router_weight_on_input: bool,
    ):
        if _BF16_FAST or _BF16_FP8_DOT:
            self._apply_bf16_fast(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                global_num_experts,
                expert_map,
            )
            return
        if _BF16_REFERENCE:
            self._apply_bf16_reference(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                expert_map,
            )
            return

        if _DEBUG_NAN:
            hs = hidden_states
            logger.warning(
                "MoE in: dtype=%s max=%.1f nan=%d inf=%d M=%d K=%d topk=%d",
                hs.dtype,
                hs.float().abs().max().item(),
                torch.isnan(hs).sum().item(),
                torch.isinf(hs).sum().item(),
                hs.size(0),
                hs.size(-1),
                topk_ids.size(1),
            )

        # Kernel requires fp16 activations (V_DOT2_F32_F16; gfx1030 has no bf16 dot).
        if hidden_states.dtype != torch.float16:
            hidden_states = hidden_states.to(torch.float16)

        local_num_experts = w1.shape[0]
        if global_num_experts == -1:
            global_num_experts = local_num_experts

        topk = topk_ids.size(1)

        M = hidden_states.size(0)
        block_size_m = _block_size_m(M)

        # Routing prep: sort tokens by expert, pad to block alignment
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            block_size_m,
            global_num_experts,
            expert_map,
            ignore_invalid_experts=True,
        )

        # --- Pass 1: w1+w3 GEMM (gate+up), output [M*topk, 2*N_inter] ---
        w13_packed = w1  # [E, K/8, 2*N_inter] int32
        w13_scales = getattr(self, "w13_weight_scale", None)
        if w13_scales is None:
            w13_scales = a1q_scale
        if w13_scales is None:
            raise RuntimeError(
                "RDNA2Mxfp4MoEExperts: w13_weight_scale not available "
                "(process_weights_after_loading did not cache it and "
                "a1q_scale is None). The kernel requires per-block UE8M0 "
                "weight scales for the MXFP4 weights."
            )
        w1_out = torch.zeros(
            M * topk,
            w1.shape[2],
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        ops.moe_mxfp4_gemm_rdna2(
            hidden_states,
            w1_out,
            w13_packed,
            w13_scales,
            torch.empty(0, device=hidden_states.device),  # topk_weights unused here
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            topk,
            block_size_m,
            False,  # mul_topk_weight
            0,  # output_topk
        )

        # --- Activation: SwiGLU split -> [M*topk, N_inter] ---
        activated = (
            _swiglu_split(w1_out, getattr(self.quant_config, "gemm1_clamp_limit", None))
            if activation == MoEActivation.SILU
            else w1_out
        )

        if _DEBUG_NAN:
            logger.warning(
                "MoE pass1: w1_out max=%.1f nan=%d inf=%d; act max=%.1f nan=%d; "
                "w13_s dtype=%s min=%d max=%d nz=%d/%d; w13_w nz=%d/%d",
                w1_out.float().abs().max().item(),
                torch.isnan(w1_out).sum().item(),
                torch.isinf(w1_out).sum().item(),
                activated.float().abs().max().item(),
                torch.isnan(activated).sum().item(),
                w13_scales.dtype,
                w13_scales.min().item(),
                w13_scales.max().item(),
                (w13_scales != 0).sum().item(),
                w13_scales.numel(),
                (w13_packed != 0).sum().item(),
                w13_packed.numel(),
            )

        # --- Pass 2: w2 GEMM (down) with topk reduction, output [M, K] ---
        # w2 shape: [E, N_inter, K]; we treat it as the "b_q_weight" for the
        # second call, with output_topk=1 to fuse moe_sum.
        # Re-align routing for the second pass (same routing, but the kernel
        # reads from the activated buffer which is already in routed order).
        w2_scales = getattr(self, "w2_weight_scale", None)
        if w2_scales is None:
            w2_scales = a2_scale
        if w2_scales is None:
            raise RuntimeError(
                "RDNA2Mxfp4MoEExperts: w2_weight_scale not available "
                "(process_weights_after_loading did not cache it and "
                "a2_scale is None)."
            )

        out_buf = (
            output
            if output.dtype == torch.float16
            else torch.empty(output.shape, dtype=torch.float16, device=output.device)
        )
        # Epilogue is atomic-add; the buffer must start at zero.
        out_buf.zero_()
        ops.moe_mxfp4_gemm_rdna2(
            activated,
            out_buf,
            w2,
            w2_scales,
            topk_weights.view(-1)
            if topk_weights.numel() > 0
            else torch.empty(0, device=hidden_states.device),
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            1,  # top_k=1: sorted tokens map 1:1 to activated rows
            block_size_m,
            True,  # mul_topk_weight
            topk,  # output_topk: reduce token_id/topk back to [M, K] rows
        )
        if out_buf is not output:
            output.copy_(out_buf.to(output.dtype))

        if _DEBUG_NAN:
            logger.warning(
                "MoE out: max=%.1f nan=%d inf=%d",
                output.float().abs().max().item(),
                torch.isnan(output).sum().item(),
                torch.isinf(output).sum().item(),
            )
