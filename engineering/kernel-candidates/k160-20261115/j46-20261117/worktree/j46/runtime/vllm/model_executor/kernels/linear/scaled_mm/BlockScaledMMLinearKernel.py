# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import torch
from typing_extensions import Self

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    process_fp8_weight_block_strategy,
)
from vllm.model_executor.utils import replace_parameter

from ..base import (
    FP8Params,
    MMLinearKernel,
)
from .ScaledMMLinearKernel import FP8ScaledMMLinearLayerConfig

_BF16_REFERENCE = (
    os.environ.get("VLLM_DSV4_GENERIC_DENSE_BF16_REFERENCE", "0") == "1"
)
_SHARED_BF16_FAST = (
    os.environ.get("VLLM_DSV4_SHARED_EXPERT_BF16_FAST", "0") == "1"
)
_GENERIC_BF16_FAST = (
    os.environ.get("VLLM_DSV4_GENERIC_DENSE_BF16_FAST", "0") == "1"
)


def _use_bf16_fast_path(layer: torch.nn.Module) -> bool:
    return _GENERIC_BF16_FAST or (
        _SHARED_BF16_FAST and getattr(layer, "_dsv4_bf16_reference", False)
    )


def _dynamic_fp8_qdq(x: torch.Tensor, block_size: int) -> torch.Tensor:
    n = x.shape[-1]
    blocks = x.float().reshape(-1, n // block_size, block_size)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    scale = scale.to(torch.float8_e8m0fnu).float()
    quantized = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    quantized = quantized.to(torch.float8_e4m3fn)
    return (quantized.float() * scale.unsqueeze(-1)).reshape_as(x)


@dataclass
class FP8BlockParams(FP8Params):
    weight_scale_inv: torch.Tensor | None
    weight_scale: torch.Tensor | None

    WEIGHT_SCALE_INV: ClassVar[str] = "weight_scale_inv"

    @classmethod
    def from_layer(cls, layer: torch.nn.Module) -> Self:
        return cls(
            weight=getattr(layer, cls.WEIGHT),
            weight_scale_inv=getattr(layer, cls.WEIGHT_SCALE_INV, None),
            weight_scale=getattr(layer, cls.WEIGHT_SCALE, None),
            input_scale=getattr(layer, cls.INPUT_SCALE, None),
            input_scale_ub=getattr(layer, cls.INPUT_SCALE_UB, None),
        )

    @property
    def block_scale_attr(self) -> str:
        """Fp8LinearMethod registers the block scale as ``weight_scale_inv``,
        compressed-tensors as ``weight_scale``."""
        return (
            self.WEIGHT_SCALE
            if self.weight_scale_inv is None
            else self.WEIGHT_SCALE_INV
        )

    @property
    def block_scale(self) -> torch.Tensor:
        scale = getattr(self, self.block_scale_attr)
        assert scale is not None
        return scale


class Fp8BlockScaledMMLinearKernel(
    MMLinearKernel[FP8ScaledMMLinearLayerConfig, FP8BlockParams], ABC
):
    # Set to False in subclasses that accept BF16 input directly (e.g. FlashInfer)
    # and therefore do not need the input quantization step in apply_weights.
    apply_input_quant: ClassVar[bool] = True

    def __init__(self, config: FP8ScaledMMLinearLayerConfig) -> None:
        super().__init__(config)
        act_scale_descriptor = config.activation_quant_key.scale
        self.weight_group_shape = config.weight_quant_key.scale.group_shape
        self.quant_fp8 = QuantFP8(
            static=act_scale_descriptor.static,
            group_shape=act_scale_descriptor.group_shape,
            num_token_padding=self.get_output_padding(),
            use_ue8m0=False,
        )
        self.use_triton = False

    @classmethod
    def can_implement(cls, config: FP8ScaledMMLinearLayerConfig):
        act_quant_key = config.activation_quant_key
        if act_quant_key.scale.static:
            return (
                False,
                "Only dynamic per token group activation quantization is supported.",
            )

        return True, None

    def _get_layer_params(self, layer: torch.nn.Module, **kwargs) -> FP8BlockParams:
        return FP8BlockParams.from_layer(layer)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        params = self._get_layer_params(layer)
        new_weight, new_weight_scale = process_fp8_weight_block_strategy(
            params.weight,
            params.block_scale,
        )

        replace_parameter(layer, params.WEIGHT, new_weight.data)
        replace_parameter(layer, params.block_scale_attr, new_weight_scale.data)

        if _use_bf16_fast_path(layer) and not getattr(layer, "is_bmm", False):
            # Keep the logical [N, K] shape expected by LinearBase while
            # replacing its storage with a K-major allocation.  weight.t()
            # is then the contiguous [K, N] byte matrix consumed by the RDNA2
            # kernel without retaining a second copy of the large weight.
            params = self._get_layer_params(layer)
            weight = params.weight
            n, k = weight.shape
            block_n = int(self.weight_group_shape.row)
            block_k = int(self.weight_group_shape.col)
            scale_values = params.block_scale
            if scale_values.shape != (n // block_n, k // block_k):
                raise RuntimeError(
                    "unexpected BF16 fast-path block-scale shape: "
                    f"weight={tuple(weight.shape)}, "
                    f"scale={tuple(scale_values.shape)}, "
                    f"block=({block_n}, {block_k})"
                )
            weight_kn = weight.t().contiguous()
            replace_parameter(layer, params.WEIGHT, weight_kn.t())
            scale_values = (
                scale_values.view(torch.float8_e8m0fnu)
                if scale_values.dtype == torch.uint8
                else scale_values
            )
            layer._dsv4_bf16_fast_scales_kn = (
                scale_values.t()
                .repeat_interleave(block_n, dim=1)
                .to(torch.float32)
                .contiguous()
            )
            layer._dsv4_bf16_fast_group_size = block_k

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        out_dtype = self.config.out_dtype
        params = self._get_layer_params(layer)
        weight = params.weight
        weight_scale = params.block_scale
        input_scale = params.input_scale
        scale_up = params.input_scale_ub

        # View input as 2D matrix for fp8 methods
        input_2d = x.view(-1, x.shape[-1])
        output_shape = [*x.shape[:-1], weight.shape[0]]

        if (
            _use_bf16_fast_path(layer)
            and input_2d.dtype == torch.bfloat16
            and hasattr(layer, "_dsv4_bf16_fast_scales_kn")
        ):
            weight_kn = weight.t()
            if not weight_kn.is_contiguous():
                raise RuntimeError("BF16 fast-path K-major weight is not contiguous")
            quantized_input = _dynamic_fp8_qdq(
                input_2d,
                int(layer._dsv4_bf16_fast_group_size),
            ).to(torch.bfloat16)
            # Every K tile writes a disjoint FP32 slice.  Reducing the slices
            # in a fixed order avoids the live model's run-to-run drift from
            # split-K atomic arrival order while retaining parallel K tiles.
            num_k_tiles = (input_2d.shape[1] + 255) // 256
            partials = torch.empty(
                (num_k_tiles, input_2d.shape[0], weight.shape[0]),
                dtype=torch.float32,
                device=input_2d.device,
            )
            ops.gemm_w8a16_fp8_dense(
                quantized_input,
                weight_kn.view(torch.uint8),
                layer._dsv4_bf16_fast_scales_kn,
                partials,
                int(layer._dsv4_bf16_fast_group_size),
            )
            accum = partials.sum(dim=0)
            reference_out_dtype = (
                torch.float32
                if getattr(layer, "_dsv4_reference_fp32_output", False)
                else out_dtype
            )
            output = accum.to(reference_out_dtype)
            if bias is not None:
                output = output + bias
            return output.view(*output_shape)

        if (
            _BF16_REFERENCE
            or getattr(layer, "_dsv4_bf16_reference", False)
        ) and input_2d.dtype == torch.bfloat16:
            block_n = int(self.weight_group_shape.row)
            block_k = int(self.weight_group_shape.col)
            n, k = weight.shape
            scale_values = (
                weight_scale.view(torch.float8_e8m0fnu).float()
                if weight_scale.dtype == torch.uint8
                else weight_scale.float()
            )
            if scale_values.shape != (n // block_n, k // block_k):
                raise RuntimeError(
                    "unexpected block-scale shape: "
                    f"weight={tuple(weight.shape)}, "
                    f"scale={tuple(scale_values.shape)}, "
                    f"block=({block_n}, {block_k})"
                )
            expanded_scales = scale_values.repeat_interleave(
                block_n, dim=0
            ).repeat_interleave(block_k, dim=1)
            dequant_weight = weight.float() * expanded_scales
            quantized_input = _dynamic_fp8_qdq(input_2d, block_k).float()
            reference_out_dtype = (
                torch.float32
                if getattr(layer, "_dsv4_reference_fp32_output", False)
                else out_dtype
            )
            output = torch.mm(quantized_input, dequant_weight.t()).to(
                reference_out_dtype
            )
            if bias is not None:
                output = output + bias
            return output.view(*output_shape)

        if self.apply_input_quant:
            q_input, input_scale = self.quant_fp8(
                input_2d, input_scale, scale_up, use_triton=self.use_triton
            )
        else:
            q_input = input_2d
            # Provide a concrete placeholder so apply_block_scaled_mm args are
            # always Tensors. Subclasses with apply_input_quant=False must not
            # use As in apply_block_scaled_mm.
            input_scale = (
                input_scale if input_scale is not None else input_2d.new_empty(1)
            )

        output = self.apply_block_scaled_mm(
            A=q_input,
            B=weight,
            As=input_scale,
            Bs=weight_scale,
        )

        if bias is not None:
            output = output + bias
        return output.to(dtype=out_dtype).view(*output_shape)

    @abstractmethod
    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError


class Fp8BlockScaledDynamicMMLinearKernel(Fp8BlockScaledMMLinearKernel, ABC):
    """Dynamic FP8 block-scaled kernel that dispatches at runtime.

    Extends Fp8BlockScaledMMLinearKernel to inherit apply_weights and overrides
    apply_block_scaled_mm to dispatch between two sub-kernels using torch.cond.

    Subclasses must define:
        base_type:     The primary kernel class.
        fallback_type: The fallback kernel class.
    """

    base_type: ClassVar[type[Fp8BlockScaledMMLinearKernel]]
    fallback_type: ClassVar[type[Fp8BlockScaledMMLinearKernel]]

    def __init__(self, config: "FP8ScaledMMLinearLayerConfig") -> None:
        super().__init__(config)
        self.base = self.base_type(config)
        self.fallback = self.fallback_type(config)

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        is_base_supported, reason_1 = cls.base_type.is_supported(compute_capability)
        is_fallback_supported, reason_2 = cls.fallback_type.is_supported(
            compute_capability
        )
        if is_base_supported and is_fallback_supported:
            return True, None
        if not is_base_supported and not is_fallback_supported:
            return (
                False,
                (
                    f"base is not supported due to {reason_1}; "
                    f"fallback is not supported due to {reason_2}"
                ),
            )
        if not is_base_supported:
            return False, f"base is not supported due to {reason_1}"
        return False, f"fallback is not supported due to {reason_2}"

    @classmethod
    def can_implement(
        cls, config: "FP8ScaledMMLinearLayerConfig"
    ) -> tuple[bool, str | None]:
        can_implement_base, reason_1 = cls.base_type.can_implement(config)
        can_implement_fallback, reason_2 = cls.fallback_type.can_implement(config)
        if can_implement_base and can_implement_fallback:
            return True, None
        if not can_implement_base and not can_implement_fallback:
            return (
                False,
                (
                    f"base cannot implement due to {reason_1}; "
                    f"fallback cannot implement due to {reason_2}"
                ),
            )
        if not can_implement_base:
            return False, f"base cannot implement due to {reason_1}"
        return False, f"fallback cannot implement due to {reason_2}"
