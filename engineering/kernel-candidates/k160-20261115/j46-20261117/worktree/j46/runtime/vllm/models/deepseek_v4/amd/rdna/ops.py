# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Thin wrappers and fake (meta) impls for the DeepSeek-V4 RDNA HIP ops.

The kernels live in ``csrc/rocm/rdna/dsv4/`` and are registered in
``_rocm_C`` only when ``PYTORCH_ROCM_ARCH`` contains an RDNA target. Every
wrapper here calls straight into ``torch.ops._rocm_C``; the fakes let the ops
be traced by torch.compile and captured in cudagraphs.
"""

import contextlib
import os

import torch

with contextlib.suppress(ImportError):
    import vllm._rocm_C  # noqa: F401

try:
    from torch.library import register_fake
except ImportError:  # older torch
    from torch.library import impl_abstract as register_fake

from vllm.models.deepseek_v4.amd.rdna.ref50_probe import log_worker_probe

# Diagnostic-only guard so the Ref50 probe logs once per worker process.
_REF50_PROBE_DONE = False


def _has_op(name: str) -> bool:
    return hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, name)


def has_sparse_mla_decode() -> bool:
    return _has_op("sparse_mla_decode_rdna2")


def has_sparse_mla_prefill() -> bool:
    return _has_op("sparse_mla_prefill_rdna2")


def has_paged_mqa_logits() -> bool:
    return _has_op("paged_mqa_logits_decode_rdna2")


def has_mqa_logits_prefill() -> bool:
    return _has_op("mqa_logits_prefill_rdna2")


# ── Sparse MLA decode (fp8_ds_mla cache) ───────────────────────────────────
def sparse_mla_decode(
    q: torch.Tensor,
    main_cache: torch.Tensor,
    main_indices: torch.Tensor,
    main_indptr: torch.Tensor,
    extra_cache: torch.Tensor,
    extra_indices: torch.Tensor,
    extra_indptr: torch.Tensor,
    main_block_size: int,
    main_num_rows: int,
    extra_block_size: int,
    extra_num_rows: int,
    scale: float,
    attn_sink: torch.Tensor,
    out: torch.Tensor,
) -> None:
    torch.ops._rocm_C.sparse_mla_decode_rdna2(
        q,
        main_cache,
        main_indices,
        main_indptr,
        extra_cache,
        extra_indices,
        extra_indptr,
        main_block_size,
        main_num_rows,
        extra_block_size,
        extra_num_rows,
        scale,
        attn_sink,
        out,
    )


# ── Sparse MLA prefill (plain fp16/bf16 kv rows) ───────────────────────────
def sparse_mla_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    indptr: torch.Tensor,
    num_kv: int,
    scale: float,
    attn_sink: torch.Tensor,
    out: torch.Tensor,
) -> None:
    torch.ops._rocm_C.sparse_mla_prefill_rdna2(
        q, kv, indices, indptr, num_kv, scale, attn_sink, out
    )


# ── Lightning-indexer paged MQA logits ─────────────────────────────────────
def paged_mqa_logits_decode(
    q_fp8: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    block_flat: bool = False,
) -> torch.Tensor:
    """FP8 paged MQA logits ``[B * next_n, max_model_len]`` (fp32, -inf pad).

    ``block_flat`` selects the DeepSeek-V4 C4A indexer page layout
    (all values, then all fp32 scales) over the per-slot one.
    """
    return torch.ops._rocm_C.paged_mqa_logits_decode_rdna2(
        q_fp8, kv_cache, weights, context_lens, block_tables, max_model_len, block_flat
    )


if has_sparse_mla_decode():

    @register_fake("_rocm_C::sparse_mla_decode_rdna2")
    def _sparse_mla_decode_fake(
        q: torch.Tensor,
        main_cache: torch.Tensor,
        main_indices: torch.Tensor,
        main_indptr: torch.Tensor,
        extra_cache: torch.Tensor,
        extra_indices: torch.Tensor,
        extra_indptr: torch.Tensor,
        main_block_size: int,
        main_num_rows: int,
        extra_block_size: int,
        extra_num_rows: int,
        scale: float,
        attn_sink: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        return None


if has_sparse_mla_prefill():

    @register_fake("_rocm_C::sparse_mla_prefill_rdna2")
    def _sparse_mla_prefill_fake(
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        indptr: torch.Tensor,
        num_kv: int,
        scale: float,
        attn_sink: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        return None


def mqa_logits_prefill(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
) -> torch.Tensor:
    """Ragged prefill MQA logits ``[M, N]`` fp32, -inf outside ``[ks, ke)``:
    ``sum_h weights[m, h] * relu(k_scale[n] * q[m, h] . k[n])``.
    """
    return torch.ops._rocm_C.mqa_logits_prefill_rdna2(
        q_fp8, k_fp8, k_scale, weights, ks, ke
    )


if has_mqa_logits_prefill():

    @register_fake("_rocm_C::mqa_logits_prefill_rdna2")
    def _mqa_logits_prefill_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        weights: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
    ) -> torch.Tensor:
        return q.new_empty((q.size(0), k.size(0)), dtype=torch.float32)


if has_paged_mqa_logits():

    @register_fake("_rocm_C::paged_mqa_logits_decode_rdna2")
    def _paged_mqa_logits_decode_fake(
        q_fp8: torch.Tensor,
        kv_cache: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_tables: torch.Tensor,
        max_model_len: int,
        block_flat: bool = False,
    ) -> torch.Tensor:
        rows = q_fp8.size(0) * q_fp8.size(1)
        return q_fp8.new_empty((rows, max_model_len), dtype=torch.float32)


# ── q-norm + RoPE + fp8_ds_mla KV insert ───────────────────────────────────
def has_qnorm_rope_kv_insert() -> bool:
    return _has_op("dsv4_qnorm_rope_kv_insert_rdna")


def qnorm_rope_kv_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    padded_heads: int,
    eps: float,
    block_size: int,
    apply_q_norm: bool = True,
    apply_q_rope: bool = True,
) -> torch.Tensor:
    """RDNA counterpart of ``_C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert``.

    Accepts fp16 or bf16 ``q`` ``[N, H, 512]`` / ``kv`` ``[N, 512]`` and writes
    the fp8_ds_mla V4 row (448 fp8 NoPE + 64 bf16 RoPE + 8 UE8M0 scale bytes)
    into the uint8 paged ``k_cache`` at ``slot_mapping``. Returns q (in q's
    dtype) after RMSNorm + RoPE, zero-padded to ``padded_heads`` heads, or an
    empty tensor when ``padded_heads == 0`` (KV insert only).
    """
    return torch.ops._rocm_C.dsv4_qnorm_rope_kv_insert_rdna(
        q,
        kv,
        k_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        padded_heads,
        eps,
        block_size,
        apply_q_norm,
        apply_q_rope,
    )


if has_qnorm_rope_kv_insert():

    @register_fake("_rocm_C::dsv4_qnorm_rope_kv_insert_rdna")
    def _qnorm_rope_kv_insert_fake(
        q_in: torch.Tensor,
        kv: torch.Tensor,
        k_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        position_ids: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        q_head_padded: int,
        eps: float,
        cache_block_size: int,
        apply_q_norm: bool = True,
        apply_q_rope: bool = True,
    ) -> torch.Tensor:
        if q_head_padded == 0:
            return q_in.new_empty((0,))
        return q_in.new_empty((q_in.size(0), q_head_padded, q_in.size(2)))


# ── mHC pre / post ─────────────────────────────────────────────────────────
# Up to this many tokens, dsv4_mhc_pre_rdna does x @ fn^T itself (each token
# block streams fn once); above it, one rocBLAS GEMM is cheaper.
_MHC_FUSED_GEMM_MAX_TOKENS = 16


def _deterministic_mhc_mixes(
    residual: torch.Tensor,
    fn: torch.Tensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Fixed-order FP32 mHC projection for reduction-localization only."""
    x = residual.reshape(residual.shape[0], -1).float()
    out = torch.zeros(
        (x.shape[0], fn.shape[0]),
        dtype=torch.float32,
        device=x.device,
    )
    for start in range(0, x.shape[-1], chunk_size):
        end = min(start + chunk_size, x.shape[-1])
        partial = (
            x[:, None, start:end] * fn[None, :, start:end]
        ).sum(dim=-1)
        out = out + partial
    return out


def has_mhc() -> bool:
    return _has_op("dsv4_mhc_pre_rdna") and _has_op("dsv4_mhc_post_rdna")


def mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """mhc_pre_torch semantics: (post [.., 4, 1], comb [.., 4, 4], layer_input).

    One HIP kernel does the RMS scaling, sigmoids, Sinkhorn normalization
    and stream collapse. For few tokens (decode) it also does the x @ fn^T
    GEMM; larger batches keep that GEMM in rocBLAS (fp32).
    """
    hc_mult, hidden = residual.shape[-2:]
    outer = residual.shape[:-2]
    res = residual.reshape(-1, hc_mult, hidden).contiguous()
    if os.environ.get("VLLM_DSV4_MHC_PRE_DETERMINISTIC_MIXES", "0") == "1":
        # Diagnostic split: keep the native HIP RMS/Sinkhorn/collapse kernel,
        # but replace only its wide projection reduction. This distinguishes
        # reduction-tree drift from the rest of mhc_pre without changing the
        # default fast path.
        mixes = _deterministic_mhc_mixes(res, fn)
    elif (
        os.environ.get("VLLM_DSV4_MHC_PRE_NATIVE_SPLITK", "0") == "1"
        or res.shape[0] <= _MHC_FUSED_GEMM_MAX_TOKENS
    ):
        # Deterministic native split-K projection (the decode kernel path),
        # opt-in for ALL token counts so prefill no longer uses the
        # nondeterministic rocBLAS GEMM. The HIP kernel's x @ fn^T reduction is
        # a fixed-order split-K tree (bitwise-repeatable, fp32); validated in
        # isolation (splitk-native / splitk-adaptive) to be more accurate than
        # rocBLAS with 0 BF16 boundary differences. Default off → byte-identical
        # to the validated Ref50 fast path.
        mixes = fn.contiguous()  # [24, 4 * H]: the kernel does the GEMM
    else:
        mixes = torch.matmul(res.view(res.shape[0], -1).float(), fn.t())
    post, comb, layer_input = torch.ops._rocm_C.dsv4_mhc_pre_rdna(
        res,
        mixes,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    reference_layer_input = (
        os.environ.get("VLLM_DSV4_MHC_PRE_REFERENCE_LAYER_INPUT", "0") == "1"
    )
    reference_coefficients = (
        os.environ.get("VLLM_DSV4_MHC_PRE_REFERENCE_COEFFICIENTS", "0") == "1"
    )
    if reference_layer_input or reference_coefficients:
        if mixes.shape != (res.shape[0], 2 * hc_mult + hc_mult * hc_mult):
            mixes = _deterministic_mhc_mixes(res, fn)
        x = res.reshape(res.shape[0], -1).float()
        rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + rms_eps)
        normalized = mixes * rms
    if reference_layer_input:
        # Preserve native post/comb coefficients and native post, replacing
        # only the pre residual-stream collapse.
        pre = (
            torch.sigmoid(
                normalized[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]
            )
            + hc_pre_eps
        )
        layer_input = (
            pre.unsqueeze(-1) * res.float()
        ).sum(dim=1).to(res.dtype)
    if reference_coefficients:
        # Preserve the native pre stream-collapse and native post kernel,
        # replacing only the post/comb coefficients consumed by mhc_post.
        post = torch.sigmoid(
            normalized[:, hc_mult : 2 * hc_mult] * hc_scale[1]
            + hc_base[hc_mult : 2 * hc_mult]
        ) * hc_post_mult_value
        comb = normalized[:, 2 * hc_mult :].view(-1, hc_mult, hc_mult)
        comb = comb * hc_scale[2] + hc_base[2 * hc_mult :].view(
            1, hc_mult, hc_mult
        )
        comb = torch.softmax(comb, dim=-1) + hc_sinkhorn_eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
        for _ in range(sinkhorn_repeat - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
        post = post.unsqueeze(-1)
    return (
        post.view(*outer, hc_mult, 1),
        comb.view(*outer, hc_mult, hc_mult),
        layer_input.view(*outer, hidden),
    )


def mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    """mhc_post_torch semantics in one elementwise HIP kernel."""
    global _REF50_PROBE_DONE
    hc_mult, hidden = residual.shape[-2:]
    strict_fp32_order = (
        os.environ.get("VLLM_DSV4_MHC_POST_STRICT_FP32", "0") == "1"
    )
    if not _REF50_PROBE_DONE:
        _REF50_PROBE_DONE = True
        log_worker_probe(
            f"site=ops.mhc_post strict_fp32_order={strict_fp32_order}"
        )
    out = torch.ops._rocm_C.dsv4_mhc_post_rdna(
        x.reshape(-1, hidden).contiguous(),
        residual.reshape(-1, hc_mult, hidden).contiguous(),
        post_layer_mix.float().contiguous(),
        comb_res_mix.float().contiguous(),
        strict_fp32_order,
    )
    return out.view(residual.shape)


if has_mhc():

    @register_fake("_rocm_C::dsv4_mhc_pre_rdna")
    def _mhc_pre_fake(
        residual: torch.Tensor,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        pre_eps: float,
        sinkhorn_eps: float,
        post_mult: float,
        sinkhorn_repeat: int,
    ) -> list[torch.Tensor]:
        t, hc, hidden = residual.shape
        return [
            residual.new_empty((t, hc, 1), dtype=torch.float32),
            residual.new_empty((t, hc, hc), dtype=torch.float32),
            residual.new_empty((t, hidden)),
        ]

    @register_fake("_rocm_C::dsv4_mhc_post_rdna")
    def _mhc_post_fake(
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        strict_fp32_order: bool = False,
    ) -> torch.Tensor:
        return torch.empty_like(residual)
