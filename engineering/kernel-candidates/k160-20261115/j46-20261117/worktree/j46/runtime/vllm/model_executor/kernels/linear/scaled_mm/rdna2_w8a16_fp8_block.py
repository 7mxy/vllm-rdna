# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W8A16-FP8 dense linear kernel for AMD RDNA2 (gfx1030), BLOCK-scheme variant.

Reuses the C++ op `gemm_w8a16_fp8_dense` (FP16 activations + FP8 weights +
block weight scales, v_dot2_f32_f16 inner loop). This wrapper is for the
compressed-tensors BLOCK scheme (`CompressedTensorsW8A8Fp8` with
`is_static_input_scheme=False`), which by default would call
`quant_fp8` to quantize FP16 -> FP8 per-token then call a Triton FP8
block-scaled MM kernel. The Triton JIT path fails on gfx1030 (Wave32,
no FP8 hardware).

Strategy: register this kernel with `apply_input_quant=False` so the
upstream `Fp8BlockScaledMMLinearKernel.apply_weights` skips the FP8
activation quant and passes the original FP16 `x` to `apply_block_scaled_mm`.
We then call the existing FP16-input C++ op directly, ignoring the FP8
`A` and per-token `As` placeholder tensors.

gfx1030 has no FP8 hardware, so quantizing FP16 -> FP8 only to dequant
back to FP16 in the kernel is wasted work. Skipping the act quant is a
strict win on gfx1030 (same compute, half the activation bandwidth).
"""

import os
from typing import ClassVar

import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform

from .BlockScaledMMLinearKernel import Fp8BlockScaledMMLinearKernel

# The W8A16 kernel wins for decode-sized M; above this, a per-call fp16
# dequant of the weight + rocBLAS is faster (crossover 256..512 at
# K4096 N1024; ~2x at M=2048 on gfx1030).
W8A16_FP8_MAX_TOKENS = 256
_BF16_REFERENCE = os.environ.get("VLLM_RDNA2_DENSE_BF16_REFERENCE", "0") == "1"


def _dynamic_fp8_qdq(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Checkpoint-reference E4M3 activation Q/DQ with UE8M0 scales."""
    n = x.shape[-1]
    blocks = x.float().reshape(-1, n // block_size, block_size)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    scale = scale.to(torch.float8_e8m0fnu).float()
    quantized = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    quantized = quantized.to(torch.float8_e4m3fn)
    return (quantized.float() * scale.unsqueeze(-1)).reshape_as(x)


def _bf16_reference_mm(
    x: torch.Tensor,
    w_kn: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Reference FP8-weight GEMM with FP32 accumulation and BF16 output."""
    k, n = w_kn.shape
    weight = w_kn.view(torch.float8_e4m3fn).float()
    scale_values = (
        scales.view(torch.float8_e8m0fnu).float()
        if scales.dtype == torch.uint8
        else scales.float()
    )
    weight = weight.view(k // group_size, group_size, n)
    weight = weight * scale_values[:, None, :]
    x_qdq = _dynamic_fp8_qdq(x)
    return torch.mm(x_qdq, weight.view(k, n)).to(torch.bfloat16)


def w8a16_fp8_mm(
    x: torch.Tensor,
    w_kn: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    out: torch.Tensor | None = None,
    out_zeroed: bool = False,
) -> torch.Tensor:
    """``x @ dequant(w_kn)`` for fp16 ``x`` [M, K], fp8 bytes ``w_kn`` [K, N]
    and fp16 block scales [K / group_size, N].

    Small fp16 M runs the W8A16 kernel; large M and non-fp16 activations
    dequantize the weight into a transient activation-dtype buffer (no
    persistent copy) and use rocBLAS. ``out`` is written in full;
    ``out_zeroed`` says it is already zero (saves a fill on the W8A16 path).
    """
    m = x.shape[0]
    k, n = w_kn.shape
    if _BF16_REFERENCE and x.dtype == torch.bfloat16:
        result = _bf16_reference_mm(x, w_kn, scales, group_size)
        if out is None:
            return result
        out.copy_(result.to(out.dtype))
        return out
    use_dequant_mm = (
        m > W8A16_FP8_MAX_TOKENS
        or x.dtype != torch.float16
        or (out is not None and out.dtype != torch.float16)
    )
    if use_dequant_mm:
        w = w_kn.view(torch.float8_e4m3fn).to(x.dtype)
        scale_rows = scales.to(x.dtype)[:, None, :]
        w.view(k // group_size, group_size, n).mul_(scale_rows)
        if out is None:
            return torch.mm(x, w)
        return torch.mm(x, w, out=out)
    if out is None:
        out = torch.zeros((m, n), dtype=torch.float16, device=x.device)
    elif not out_zeroed:
        out.zero_()
    # The kernel atomic-adds into the pre-zeroed output.
    ops.gemm_w8a16_fp8_dense(x, w_kn.view(torch.uint8), scales, out, group_size)
    return out


def w8a16_fp8_bf16_fp32_mm(
    x: torch.Tensor,
    w_kn: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministic BF16-input FP8-weight GEMM for decode-sized matrices.

    gfx1030 has no BF16 dot-product instruction. The HIP kernel promotes each
    BF16 activation directly to FP32, decodes the checkpoint E4M3 weight
    exactly, applies its UE8M0 scale in FP32, and writes one FP32 partial per
    256-wide K tile. The fixed-order reduction below avoids both a raw
    BF16-to-FP16 activation cast and split-K atomic nondeterminism.
    """
    if x.dtype != torch.bfloat16:
        raise TypeError(f"BF16 fast GEMM requires BF16 input, got {x.dtype}")
    if scales.dtype != torch.float32:
        raise TypeError(f"BF16 fast GEMM requires FP32 scales, got {scales.dtype}")

    m, k = x.shape
    weight_k, n = w_kn.shape
    if weight_k != k:
        raise ValueError(f"K mismatch: input={k}, weight={weight_k}")

    num_k_tiles = (k + 255) // 256
    partials = torch.empty(
        (num_k_tiles, m, n), dtype=torch.float32, device=x.device
    )
    ops.gemm_w8a16_fp8_dense(
        x.contiguous(),
        w_kn.view(torch.uint8),
        scales,
        partials,
        group_size,
    )
    result = partials.sum(dim=0).to(torch.bfloat16)
    if out is None:
        return result
    out.copy_(result.to(out.dtype))
    return out


class RDNA2W8A16Fp8BlockLinearKernel(Fp8BlockScaledMMLinearKernel):
    # gfx1030 has no FP8 hardware. The upstream `apply_weights` would
    # call `quant_fp8` to convert FP16 -> FP8 per-token, but we consume
    # FP16 directly. The `As` placeholder passed to `apply_block_scaled_mm`
    # is ignored.
    apply_input_quant: ClassVar[bool] = False  # type: ignore[name-defined]

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "RDNA2 W8A16 FP8 block kernel is ROCm-only"

        from vllm.platforms.rocm import on_gfx10x

        if not on_gfx10x():
            return False, "RDNA2 W8A16 FP8 block kernel requires gfx1030"

        if not (
            hasattr(torch.ops, "_rocm_C")
            and hasattr(torch.ops._rocm_C, "gemm_w8a16_fp8_dense")
        ):
            return (
                False,
                (
                    "torch.ops._rocm_C.gemm_w8a16_fp8_dense missing -- rebuild "
                    "C++ extension (CUTLASS blocker)"
                ),
            )

        return True, None

    @classmethod
    def can_implement(cls, c) -> tuple[bool, str | None]:
        supported, reason = cls.is_supported()
        if not supported:
            return False, reason

        # fp16 activations only (gfx1030 has no v_dot2_f32_bf16).
        if c.input_dtype != torch.float16:
            return (
                False,
                (
                    "RDNA2 W8A16 FP8 block kernel only supports fp16 input "
                    f"(got {c.input_dtype})"
                ),
            )

        # fp16 output only (atomic_add_pk4_f16 emits packed CAS on fp16).
        if c.out_dtype != torch.float16:
            return (
                False,
                (
                    "RDNA2 W8A16 FP8 block kernel only supports fp16 output "
                    f"(got {c.out_dtype})"
                ),
            )

        # Block-strategy weight quant: positive N-block AND K-block.
        ws = c.weight_quant_key.scale.group_shape
        if not (ws.row > 0 and ws.col > 0):
            return (
                False,
                (
                    "RDNA2 W8A16 FP8 block kernel requires block-quant weight "
                    "scales with positive N-block and K-block "
                    f"(got group_shape={ws})"
                ),
            )

        # Symmetric weight quant only (kernel assumes zero=null).
        if not c.weight_quant_key.symmetric:
            return (
                False,
                (
                    "RDNA2 W8A16 FP8 block kernel only supports symmetric "
                    f"weight quant (asymmetric={not c.weight_quant_key.symmetric})"
                ),
            )

        # Activation quant: the BLOCK scheme's activation quant key has a
        # per-group scale (1, K_block). We ignore the act quant entirely,
        # but we still accept the key shape so we get selected over
        # Triton fallback.
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module):
        # The compressed-tensors BLOCK FP8 scheme stores weight as [N, K]
        # (because the upstream Triton block-scaled MM kernel reads B as
        # [N, K], see fp8_utils.w8a8_triton_block_scaled_mm: N, K = B.shape).
        # The base class's process_weights_after_loading renames
        # weight_scale -> weight_scale_inv and reshapes it. We leave the
        # weight un-transposed here so the base class's output_shape
        # computation (weight.shape[0] = N) stays correct, and transpose
        # B inside apply_block_scaled_mm to feed our C++ W8A16 kernel
        # which expects [K, N].
        super().process_weights_after_loading(layer)
        if getattr(layer, "is_bmm", False):
            # Batched weights (DeepSeek-V4 wo_a) are consumed as [G, R, K]
            # views by the model, never through this kernel's GEMM.
            return
        # Do the [N, K] -> [K, N] transpose and the scale expansion once
        # here instead of on every call. The weight keeps its logical
        # [N, K] shape (output_shape and other readers rely on it) but its
        # storage becomes K-major, so ``weight.t()`` is the contiguous
        # [K, N] operand the C++ kernel reads; the old storage is freed.
        params = self._get_layer_params(layer)
        weight = params.weight
        n, k = weight.shape
        weight_kn = weight.t().contiguous()
        layer.weight = torch.nn.Parameter(weight_kn.t(), requires_grad=False)
        layer._rdna2_w8a16_scales = self._expand_scales(params.block_scale, n, k)

    def _expand_scales(self, bs: torch.Tensor, n: int, k: int) -> torch.Tensor:
        """Block scales -> the [K_groups, N] fp16 table the kernel reads."""
        block_n = self.weight_group_shape.row
        if bs.dim() == 2:
            if bs.shape == (n // block_n, k // block_n):
                bs = bs.t()
            if bs.shape[1] == n // block_n:
                bs = bs.repeat_interleave(block_n, dim=1)
        return bs.to(torch.float16).contiguous()

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        scales = getattr(layer, "_rdna2_w8a16_scales", None)
        if scales is None:
            return super().apply_weights(layer, x, bias, **kwargs)
        weight = layer.weight  # logical [N, K], K-major storage
        n, k = weight.shape
        if _BF16_REFERENCE and x.dtype == torch.bfloat16:
            x_2d = x.reshape(-1, k).contiguous()
            out = w8a16_fp8_mm(
                x_2d, weight.t(), scales, k // scales.shape[0]
            )
            if bias is not None:
                out = out + bias
            return out.to(self.config.out_dtype).view(*x.shape[:-1], n)
        # The kernel assumes dense rows (row stride K); callers pass split
        # views such as the q-lora half of a fused projection.
        x_2d = x.reshape(-1, k).to(torch.float16).contiguous()
        out = w8a16_fp8_mm(x_2d, weight.t(), scales, k // scales.shape[0])
        if bias is not None:
            out = out + bias
        return out.to(self.config.out_dtype).view(*x.shape[:-1], n)

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        # `apply_input_quant=False` means `A` arrives as the original
        # FP16 input (not the post-quant FP8). `As` is a placeholder
        # tensor we must not consume. Some paths (indexer, MLA) pass
        # bf16 -- gfx1030 has no v_dot2_f32_bf16 so we cast to fp16
        # (no precision loss vs the model's intended fp16 path).
        if _BF16_REFERENCE and A.dtype == torch.bfloat16:
            N, K = B.shape
            block_n = self.weight_group_shape.row
            block_k = self.weight_group_shape.col
            scales = Bs
            if scales.shape == (N // block_n, K // block_k):
                scales = scales.t()
            scales = scales.repeat_interleave(block_n, dim=1)
            return _bf16_reference_mm(A, B.t().contiguous(), scales, block_k)
        if A.dtype == torch.bfloat16:
            A = A.to(torch.float16)
        assert A.dtype == torch.float16, (
            f"RDNA2 W8A16 FP8 block kernel: A must be fp16 when "
            f"apply_input_quant=False (got {A.dtype})"
        )
        assert B.dtype == torch.float8_e4m3fn, (
            f"RDNA2 W8A16 FP8 block kernel: B must be fp8 e4m3fn (got {B.dtype})"
        )

        # B arrives as [N, K] (un-transposed). Transpose to [K, N] for
        # our C++ kernel.
        N, K = B.shape
        M, K_a = A.shape
        assert K_a == K, f"K mismatch: A={K_a}, B={K}"

        B_kn = B.t().contiguous()  # [K, N]

        # Bs is the block weight scale. The BLOCK scheme stores it as
        # either [K_groups, N_blocks] or [N_blocks, K_groups]
        # (one scale per (K_block, N_block) cell). Our C++ kernel reads
        # it as b_scales[group * N + n] -- a full [K_groups, N] tensor
        # where each block's value is repeated block_n times across the
        # N dimension. Broadcast in Python.
        block_n = self.weight_group_shape.row
        if Bs.dim() == 2:
            if Bs.shape == (N // block_n, K // block_n):
                Bs = Bs.t().contiguous()
            if Bs.shape[1] == N // block_n:
                Bs = Bs.repeat_interleave(block_n, dim=1).contiguous()
        # C++ kernel requires fp16 scales; compressed-tensors stores
        # them as fp32 by default.
        if Bs.dtype != torch.float16:
            Bs = Bs.to(torch.float16)
        # Now Bs should be [K_groups, N].
        K_groups = Bs.shape[0]
        assert K % K_groups == 0, f"K={K} not divisible by K_groups={K_groups}"
        group_size = K // K_groups
        assert Bs.shape == (K_groups, N), (
            f"Bs shape mismatch: got {Bs.shape}, expected ({K_groups}, {N})"
        )

        # torch's float8_e4m3fn storage is byte-identical to uint8.
        b_bytes = B_kn.view(torch.uint8)

        # Pre-zeroed fp16 output; the kernel atomic-adds into it.
        output = torch.zeros((M, N), dtype=torch.float16, device=A.device)

        ops.gemm_w8a16_fp8_dense(A, b_bytes, Bs, output, group_size)

        return output
