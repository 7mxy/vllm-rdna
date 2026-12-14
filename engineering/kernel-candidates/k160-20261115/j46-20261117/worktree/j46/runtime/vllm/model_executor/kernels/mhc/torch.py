# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import torch


def _use_deterministic_reference(component: str) -> bool:
    """Select the fixed-order diagnostic for all mHC or one half of it."""
    force_all = bool(os.environ.get("VLLM_DSV4_FORCE_TORCH_MHC"))
    force_component = (
        os.environ.get(f"VLLM_DSV4_FORCE_TORCH_MHC_{component}", "0") == "1"
    )
    return (force_all or force_component) and not bool(
        os.environ.get("VLLM_DSV4_MHC_USE_ROCBLAS")
    )


def _use_rocblas_reference() -> bool:
    return bool(os.environ.get("VLLM_DSV4_MHC_USE_ROCBLAS"))


def _deterministic_fp32_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Small-output FP32 linear with a fixed reduction order.

    ROCm SGEMM is not bit-deterministic for the single-token mHC projection
    used by DeepSeek-V4 on RDNA2 (K=16384, N=24).  Chunk the reduction so the
    diagnostic torch reference does not introduce run-to-run routing drift.
    """
    out = torch.zeros(
        *x.shape[:-1],
        weight.shape[0],
        dtype=torch.float32,
        device=x.device,
    )
    for start in range(0, x.shape[-1], chunk_size):
        end = min(start + chunk_size, x.shape[-1])
        partial = (
            x[..., None, start:end] * weight[None, :, start:end]
        ).sum(dim=-1)
        out = out + partial
    return out


def mhc_pre_delayed_torch(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference for mHC pre using coefficients from the previous sublayer."""
    hc_mult = residual.shape[1]
    x = (residual.flatten(1) if x is None else x).float()
    mixes = (x @ fn.t()) * torch.rsqrt(x.square().mean(-1, keepdim=True) + rms_eps)
    pre = (
        torch.sigmoid(mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + hc_pre_eps
    )
    post = (
        torch.sigmoid(
            mixes[:, hc_mult : 2 * hc_mult] * hc_scale[1]
            + hc_base[hc_mult : 2 * hc_mult]
        )
        * hc_post_mult_value
    )
    comb = mixes[:, 2 * hc_mult :].view(-1, hc_mult, hc_mult) * hc_scale[2]
    comb = comb + hc_base[2 * hc_mult :].view(1, hc_mult, hc_mult)
    comb = torch.softmax(comb, dim=-1) + hc_sinkhorn_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    layer_input = (
        residual[:, 0]
        if pre_mix is None
        else (pre_mix.unsqueeze(-1) * residual.float()).sum(dim=1).to(residual.dtype)
    )
    return post.unsqueeze(-1), comb, layer_input, pre


def mhc_pre_torch(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward pass for mHC pre block.

    Args:
        residual: shape (..., hc_mult, hidden_size), dtype torch.bfloat16
            (or torch.float16 on GPUs without bf16, e.g. RDNA2)
        fn: shape (hc_mult3, hc_mult * hidden_size), dtype torch.float32
        hc_scale: shape (3,), dtype torch.float32
        hc_base: shape (hc_mult3,), dtype torch.float32
        rms_eps: RMS normalization epsilon
        hc_pre_eps: pre-mix epsilon
        hc_sinkhorn_eps: sinkhorn epsilon
        hc_post_mult_value: post-mix multiplier value
        sinkhorn_repeat: number of sinkhorn iterations
        n_splits: split-k factor;

    Returns:
        post_mix: shape (..., hc_mult), dtype torch.float32
        comb_mix: shape (..., hc_mult, hc_mult), dtype torch.float32
        layer_input: shape (..., hidden_size), dtype of residual

    """
    # Validate shapes
    assert residual.dtype in (torch.bfloat16, torch.float16)
    assert fn.dtype == torch.float32
    assert hc_scale.dtype == torch.float32
    assert hc_base.dtype == torch.float32

    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * 2 + hc_mult2

    hc_hidden_size = hc_mult * hidden_size
    assert fn.shape[0] == hc_mult3
    assert fn.shape[1] == hc_hidden_size
    assert hc_scale.shape == (3,)
    assert hc_base.shape == (hc_mult3,)

    outer_shape = residual.shape[:-2]

    residual_flat = residual.view(-1, hc_mult, hidden_size)
    num_tokens = residual_flat.shape[0]
    fn_flat = fn

    x = residual_flat.view(num_tokens, hc_mult * hidden_size).to(torch.float32)
    if _use_deterministic_reference("PRE"):
        mixes = _deterministic_fp32_linear(x, fn_flat)
    elif _use_rocblas_reference():
        # Diagnostic parity with the bundled reference. This path is not
        # deterministic on gfx1030; use it only to distinguish reduction-order
        # drift from a semantic mismatch in the mHC equations.
        mixes = torch.nn.functional.linear(x, fn_flat)
    else:
        mixes = torch.matmul(x, fn_flat.t())
    if _use_rocblas_reference():
        mixes = mixes * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + rms_eps)
    else:
        sqrsum = x.square().sum(dim=-1, keepdim=True)
        mixes = mixes * torch.rsqrt(sqrsum / (hc_mult * hidden_size) + rms_eps)

    pre_logits = mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]
    pre_mix = torch.sigmoid(pre_logits) + hc_pre_eps

    post_logits = (
        mixes[:, hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult]
    )
    post_mix = torch.sigmoid(post_logits) * hc_post_mult_value

    comb_logits = mixes[:, 2 * hc_mult :].view(num_tokens, hc_mult, hc_mult) * hc_scale[
        2
    ] + hc_base[2 * hc_mult :].view(1, hc_mult, hc_mult)
    comb_mix = torch.softmax(comb_logits, dim=-1) + hc_sinkhorn_eps
    comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb_mix = comb_mix / (comb_mix.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)

    layer_input = torch.sum(
        pre_mix.unsqueeze(-1) * residual_flat.to(torch.float32), dim=1
    ).to(residual.dtype)
    return (
        post_mix.view(*outer_shape, hc_mult, 1),
        comb_mix.view(*outer_shape, hc_mult, hc_mult),
        layer_input.view(*outer_shape, hidden_size),
    )


def mhc_post_torch(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    comb_res_mix = comb_res_mix.to(torch.float32)
    residual = residual.to(torch.float32)
    if _use_deterministic_reference("POST"):
        mixed_residual = (
            comb_res_mix[..., 0, :, None] * residual[..., 0, None, :]
        )
        for stream_idx in range(1, residual.shape[-2]):
            mixed_residual = mixed_residual + (
                comb_res_mix[..., stream_idx, :, None]
                * residual[..., stream_idx, None, :]
            )
    elif _use_rocblas_reference():
        mixed_residual = torch.sum(
            comb_res_mix.unsqueeze(-1) * residual.unsqueeze(-2), dim=-3
        )
    else:
        mixed_residual = torch.einsum(
            "...ij,...ih->...jh",
            comb_res_mix,
            residual,
        )
    post_term = post_layer_mix.to(torch.float32) * x.unsqueeze(-2).to(torch.float32)
    if _use_rocblas_reference():
        return (post_term + mixed_residual).to(x.dtype)
    return (mixed_residual + post_term).to(x.dtype)
