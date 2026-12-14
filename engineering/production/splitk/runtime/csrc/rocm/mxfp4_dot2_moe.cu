// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Fused MoE W4A4 MXFP4 kernel for RDNA2 (gfx1030).
//
// Mirrors the W4A16 INT4 fused-MoE kernel (csrc/rocm/moe_q_gemm_rdna2.cu)
// one-to-one. Same block geometry, same V_DOT2 compute path, same atomic-
// add pattern — only the dequant changes (E2M1 LUT + UE8M0 scale instead
// of INT4 bit-trick + per-group zero).
//
// Quantization format (DeepSeek V4 native):
//   - b_q_weight [E, K/8, N]   uint32 (8 E2M1 nibbles packed LSB-first)
//   - b_scales   [E, K/32, N]  uint8  (UE8M0, one per 32-element K-block,
//                                    per N column — no zero point)
//
// Compute paths:
//   - a fp16 -> c fp16: native V_DOT2 fast path.
//   - a bf16 -> c fp32: correctness path that preserves BF16 inputs, decodes
//     E2M1/UE8M0 into FP32, and uses scalar FP32 FMA plus FP32 atomics.
//   - a fp8+UE8M0 -> c fp32: checkpoint-native activation path.  FP8 values
//     are expanded exactly to fp16 only after quantization, then V_DOT2 is
//     used with FP32 accumulation.  Raw BF16 model activations are never
//     narrowed to fp16.
//
// Scale refresh frequency is higher than INT4 W4A16 (every 32 K elements
// vs every group_size=128) but no `refresh_group` is needed — one UE8M0
// byte per iter, converted to a single fp16 scale that broadcasts across
// 4 N columns.
//
// Shared helpers come from mxfp4_dot2_common.cuh:
//   - e2m1_lut[16]      (constant memory E2M1 -> fp16 LUT)
//   - ue8m0_to_fp16     (power-of-two scale -> fp16)
//   - dot22_8_f         (4x v_dot2_f32_f16 covering 8 K positions)
//   - atomic_add_pk4_f16 (64-bit CAS-loop fp16 atomic-add for 4 columns)
//   - dequant_e2m1_8_fp16 (8 E2M1 nibbles -> 4 fp16 pairs, scaled)
//   - tzero<T>()
//
// Scope: decode only. block_size_m ∈ {1, 2, 4, 8} covers M ∈ [1, 15] in
// tiles, matching the INT4 W4A16 MoE kernel. gfx1030 has no WMMA ISA, so
// a prefill MoE kernel on gfx1030 would be a scalar V_DOT2 design (out
// of scope; falls through to upstream).

#include <cstdint>
#include <type_traits>

#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include "mxfp4_dot2_common.cuh"
#include "qdq_fp8_rdna2.cuh"

#ifdef DSV4_SPLITK_STANDALONE
namespace dsv4_splitk_prototype {
#endif

#if defined(__HIPCC__) && defined(__gfx1030__)
  #define __HIP__RDNA2__
#endif

#define BLOCK_KN_SIZE 256
#define THREADS_X 256

#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

// ---------------------------------------------------------------------------
// Fused MoE MXFP4 kernel.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float e2m1_to_float(uint32_t code) {
  float magnitude;
  switch (code & 0x7u) {
    case 1:
      magnitude = 0.5f;
      break;
    case 2:
      magnitude = 1.0f;
      break;
    case 3:
      magnitude = 1.5f;
      break;
    case 4:
      magnitude = 2.0f;
      break;
    case 5:
      magnitude = 3.0f;
      break;
    case 6:
      magnitude = 4.0f;
      break;
    case 7:
      magnitude = 6.0f;
      break;
    default:
      magnitude = 0.0f;
      break;
  }
  return (code & 0x8u) ? -magnitude : magnitude;
}

__device__ __forceinline__ float dot_bf16_e2m1_8_f(
    uint32_t packed, uint8_t scale_byte,
    const __hip_bfloat16* __restrict__ a_ptr) {
  // A normal UE8M0 value is exactly the IEEE-f32 value whose exponent field
  // is the stored byte and whose mantissa is zero. Real DSV4 expert scales
  // are 119..122, comfortably inside the normal range.
  const float scale = __uint_as_float((uint32_t)scale_byte << 23);
  float result = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float weight = e2m1_to_float((packed >> (4 * i)) & 0xFu) * scale;
    result = fmaf(__bfloat162float(a_ptr[i]), weight, result);
  }
  return result;
}

template <typename T, typename C, int BLOCK_SIZE_M, bool DETERMINISTIC = false>
__global__ void moe_gemm_mxfp4_kernel_rdna2(
    const T* __restrict__ a,                  // [size_m, size_k] or [M*topk, K]
    const uint8_t* __restrict__ a_scales,     // [size_m, size_k/128] or nullptr
    const int a_scale_k_groups,
    C* __restrict__ c,                        // [M*topk, size_n] pre-zeroed
    const uint32_t* __restrict__ b_q_weight,  // [E, K/8, N] packed E2M1
    const uint8_t* __restrict__ b_scales,     // [E, K/32, N] UE8M0
    const float* __restrict__ topk_weights,   // [M*topk] or nullptr
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const int size_m,  // total tokens (original M, or M*topk for w2)
    const int size_n,  // output features per expert
    const int size_k,  // input features
    const int top_k,   // routing top-k (1 for w2 pass)
    // Per-expert strides (in elements, not bytes)
    const int expert_weight_stride,  // (K/8) * N
    const int expert_scales_stride,  // (K/32) * N
    const bool mul_topk_weight,
    const int output_topk,
    float* __restrict__ partials,
    const int64_t partial_chunk_stride) {
  const int t = threadIdx.x;
  const int token_block = blockIdx.x;
  const int offset_n = blockIdx.y * BLOCK_KN_SIZE * 4;
  const int offset_k = blockIdx.z * BLOCK_KN_SIZE;
  const int end_k = min(offset_k + BLOCK_KN_SIZE, size_k);
  const int n = offset_n + t * 4;

  // Early exit for padding blocks or invalid experts (expert_map = -1)
  if (token_block * BLOCK_SIZE_M >= num_tokens_post_padded[0]) return;

  const int expert_id = expert_ids[token_block];
  if (expert_id == -1) return;

  // Expert-specific pointers
  const uint32_t* expert_weights =
      b_q_weight + (int64_t)expert_id * expert_weight_stride;
  const uint8_t* expert_scales_u8 =
      b_scales + (int64_t)expert_id * expert_scales_stride;

  // FP8 activations are dequantized to exact fp16 values while staging.  The
  // legacy fp16 and BF16 paths retain their original LDS element types.
  using AStage = std::conditional_t<std::is_same_v<T, uint8_t>, half, T>;
  constexpr int LDS_PAD = 8;
  __shared__ AStage block_a[BLOCK_SIZE_M][BLOCK_KN_SIZE + LDS_PAD];

  static_assert(BLOCK_KN_SIZE == THREADS_X,
                "BLOCK_KN_SIZE must equal THREADS_X");

  const int offset_m_base = token_block * BLOCK_SIZE_M;

  if (offset_k + t < end_k) {
  #pragma unroll
    for (int m = 0; m < BLOCK_SIZE_M; ++m) {
      int32_t token_id = sorted_token_ids[offset_m_base + m];
      int token_row = token_id / top_k;
      AStage av;
      if (token_row < size_m) {
        if constexpr (std::is_same_v<T, uint8_t>) {
          const uint8_t q = a[(int64_t)token_row * size_k + offset_k + t];
          // Keep the FP8 number unscaled in fp16.  Applying a UE8M0 scale
          // here would underflow/overflow for valid BF16-range activations.
          // The activation and weight scales are powers of two and are
          // applied to each 32-K dot partial in FP32 below.
          av = __ushort_as_half(fp8_e4m3_to_fp16_bits(q));
        } else {
          av = a[(int64_t)token_row * size_k + offset_k + t];
        }
      } else {
        av = vllm::mxfp4_dot2::tzero<AStage>();
      }
      block_a[m][t] = av;
    }
  }
  __syncthreads();

  if (n >= size_n) return;

  // MXFP4 scale layout: [K/32, N] — each K-block of 32 elements has 1 scale
  // per N column. The inner K-loop advances 32 elements at a time (4 weight
  // words × 8 nibbles = 32 K), so the scale refresh lines up exactly with
  // the weight iter — no need for the multi-group refresh_group() used by
  // W4A16 INT4. We just load 4 scale bytes (one per N column) per iter.
  //
  // qk indexes the packed weight (K/8 per row); sk indexes the scales
  // (K/32 per row). Same offset_k → qk = offset_k/8, sk = offset_k/32.
  int qk = offset_k / 8;
  int sk = offset_k / 32;
  const uint32_t* b_ptr = expert_weights + (int64_t)qk * size_n + n;
  const uint8_t* s_ptr = expert_scales_u8 + (int64_t)sk * size_n + n;

  float block_c[BLOCK_SIZE_M][4];
  #pragma unroll
  for (int m = 0; m < BLOCK_SIZE_M; ++m) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) block_c[m][j] = 0.0f;
  }

  // --- Main K-loop: 32 elements per iter (4 weight words × 8 E2M1) ---
  int k = offset_k;
  while (k < end_k) {
    // Prefetch 4 weight words (128 bytes)
    int4 b_w[4];
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      b_w[j] = *(const int4*)(b_ptr + j * size_n);
    }
    b_ptr += 4 * size_n;

    if constexpr (std::is_same_v<AStage, half>) {
      // FP8 activations use unscaled fp16 operands for V_DOT2, followed by
      // FP32 scale application.  The legacy fp16 path keeps weight scales
      // folded into its operands.
      const uint8_t dot_scale0 =
          std::is_same_v<T, uint8_t> ? (uint8_t)127 : s_ptr[0];
      const uint8_t dot_scale1 =
          std::is_same_v<T, uint8_t> ? (uint8_t)127 : s_ptr[1];
      const uint8_t dot_scale2 =
          std::is_same_v<T, uint8_t> ? (uint8_t)127 : s_ptr[2];
      const uint8_t dot_scale3 =
          std::is_same_v<T, uint8_t> ? (uint8_t)127 : s_ptr[3];
      half s0 = vllm::mxfp4_dot2::ue8m0_to_fp16_e2m1(dot_scale0);
      half s1 = vllm::mxfp4_dot2::ue8m0_to_fp16_e2m1(dot_scale1);
      half s2 = vllm::mxfp4_dot2::ue8m0_to_fp16_e2m1(dot_scale2);
      half s3 = vllm::mxfp4_dot2::ue8m0_to_fp16_e2m1(dot_scale3);
      const half2 scale0 = __half2half2(s0), scale1 = __half2half2(s1);
      const half2 scale2 = __half2half2(s2), scale3 = __half2half2(s3);

      float activation_scales[BLOCK_SIZE_M];
      if constexpr (std::is_same_v<T, uint8_t>) {
  #pragma unroll
        for (int m = 0; m < BLOCK_SIZE_M; ++m) {
          const int32_t token_id = sorted_token_ids[offset_m_base + m];
          const int token_row = token_id / top_k;
          if (token_row < size_m) {
            const int scale_group = k / 128;
            const uint8_t scale_byte =
                a_scales[(int64_t)token_row * a_scale_k_groups + scale_group];
            activation_scales[m] =
                __uint_as_float((uint32_t)scale_byte << 23);
          } else {
            activation_scales[m] = 0.0f;
          }
        }
      }
      const float weight_scale0 = __uint_as_float((uint32_t)s_ptr[0] << 23);
      const float weight_scale1 = __uint_as_float((uint32_t)s_ptr[1] << 23);
      const float weight_scale2 = __uint_as_float((uint32_t)s_ptr[2] << 23);
      const float weight_scale3 = __uint_as_float((uint32_t)s_ptr[3] << 23);

  #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int a_off = (k - offset_k) + 8 * j;

        half2 dq[4];
        vllm::mxfp4_dot2::dequant_e2m1_8_fp16((uint32_t)b_w[j].x, scale0, dq);
  #pragma unroll
        for (int m = 0; m < BLOCK_SIZE_M; ++m) {
          const half* a_ptr =
              reinterpret_cast<const half*>(&block_a[m][a_off]);
          float partial = vllm::mxfp4_dot2::dot22_8_f(dq, a_ptr);
          if constexpr (std::is_same_v<T, uint8_t>) {
            partial *= activation_scales[m] * weight_scale0;
          }
          block_c[m][0] += partial;
        }

        half2 dq2[4];
        vllm::mxfp4_dot2::dequant_e2m1_8_fp16((uint32_t)b_w[j].y, scale1, dq2);
  #pragma unroll
        for (int m = 0; m < BLOCK_SIZE_M; ++m) {
          const half* a_ptr =
              reinterpret_cast<const half*>(&block_a[m][a_off]);
          float partial = vllm::mxfp4_dot2::dot22_8_f(dq2, a_ptr);
          if constexpr (std::is_same_v<T, uint8_t>) {
            partial *= activation_scales[m] * weight_scale1;
          }
          block_c[m][1] += partial;
        }

        half2 dq3[4];
        vllm::mxfp4_dot2::dequant_e2m1_8_fp16((uint32_t)b_w[j].z, scale2, dq3);
  #pragma unroll
        for (int m = 0; m < BLOCK_SIZE_M; ++m) {
          const half* a_ptr =
              reinterpret_cast<const half*>(&block_a[m][a_off]);
          float partial = vllm::mxfp4_dot2::dot22_8_f(dq3, a_ptr);
          if constexpr (std::is_same_v<T, uint8_t>) {
            partial *= activation_scales[m] * weight_scale2;
          }
          block_c[m][2] += partial;
        }

        half2 dq4[4];
        vllm::mxfp4_dot2::dequant_e2m1_8_fp16((uint32_t)b_w[j].w, scale3, dq4);
  #pragma unroll
        for (int m = 0; m < BLOCK_SIZE_M; ++m) {
          const half* a_ptr =
              reinterpret_cast<const half*>(&block_a[m][a_off]);
          float partial = vllm::mxfp4_dot2::dot22_8_f(dq4, a_ptr);
          if constexpr (std::is_same_v<T, uint8_t>) {
            partial *= activation_scales[m] * weight_scale3;
          }
          block_c[m][3] += partial;
        }
      }
    } else {
      // gfx1030 lacks a BF16 dot instruction. Preserve BF16 inputs and
      // promote each BF16/E2M1 product to FP32 instead of silently casting A
      // to FP16. The FP32 output path below also avoids FP16 atomic sums.
      const uint8_t scale0 = s_ptr[0], scale1 = s_ptr[1];
      const uint8_t scale2 = s_ptr[2], scale3 = s_ptr[3];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int a_off = (k - offset_k) + 8 * j;
#pragma unroll
        for (int m = 0; m < BLOCK_SIZE_M; ++m) {
          const __hip_bfloat16* a_ptr = reinterpret_cast<const __hip_bfloat16*>(
              &block_a[m][a_off]);
          block_c[m][0] +=
              dot_bf16_e2m1_8_f((uint32_t)b_w[j].x, scale0, a_ptr);
          block_c[m][1] +=
              dot_bf16_e2m1_8_f((uint32_t)b_w[j].y, scale1, a_ptr);
          block_c[m][2] +=
              dot_bf16_e2m1_8_f((uint32_t)b_w[j].z, scale2, a_ptr);
          block_c[m][3] +=
              dot_bf16_e2m1_8_f((uint32_t)b_w[j].w, scale3, a_ptr);
        }
      }
    }
    s_ptr += size_n;  // one UE8M0 row per 32-K step (not per column)
    k += 32;
  }

  // --- Epilogue: apply topk_weight and atomic-add to output ---
  #pragma unroll
  for (int m = 0; m < BLOCK_SIZE_M; ++m) {
    int32_t token_id = sorted_token_ids[offset_m_base + m];
    if (token_id / top_k >= size_m) continue;

    // Apply router weight
    if (mul_topk_weight && topk_weights != nullptr) {
      float tw = topk_weights[token_id];
  #pragma unroll
      for (int j = 0; j < 4; ++j) block_c[m][j] *= tw;
    }

    // output_topk > 0: reduce by mapping token_id back to original token
    // (multiple experts write to the same row via atomics)
    int64_t out_row = (output_topk > 0) ? (int64_t)(token_id / output_topk)
                                        : (int64_t)token_id;
    C* out = c + out_row * size_n + n;
    if constexpr (DETERMINISTIC) {
      // The reference first atomically adds to a fresh +0 FP32 part buffer.
      // Keep that rounding/sign-of-zero boundary, not merely block_c itself.
      const int64_t slot = offset_m_base + m;
      float* partial = partials + blockIdx.z * partial_chunk_stride +
                       slot * size_n + n;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        partial[j] = __fadd_rn(0.0f, block_c[m][j]);
      }
    } else if constexpr (std::is_same_v<C, half>) {
      half2 r01 = __halves2half2(__float2half_rn(block_c[m][0]),
                                 __float2half_rn(block_c[m][1]));
      half2 r23 = __halves2half2(__float2half_rn(block_c[m][2]),
                                 __float2half_rn(block_c[m][3]));
      vllm::mxfp4_dot2::atomic_add_pk4_f16(out, r01, r23);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) atomicAdd(out + j, block_c[m][j]);
    }
  }
}

#else  // non-RDNA2: empty stub for symbol parity

template <typename T, typename C, int BLOCK_SIZE_M, bool DETERMINISTIC = false>
__global__ void moe_gemm_mxfp4_kernel_rdna2(
    const T*, const uint8_t*, const int, C*, const uint32_t*, const uint8_t*,
    const float*, const int32_t*, const int32_t*, const int32_t*, const int,
    const int, const int, const int, const int, const int, const bool,
    const int, float*, const int64_t) {}

#endif  // __HIP__RDNA2__ || !__HIP_DEVICE_COMPILE__

// ---------------------------------------------------------------------------
// Launcher
// ---------------------------------------------------------------------------

template <typename T, typename C, int BLOCK_SIZE_M>
void launch_moe_gemm_mxfp4(const T* a, const uint8_t* a_scales,
                           int a_scale_k_groups, C* c,
                           const uint32_t* b_q_weight,
                           const uint8_t* b_scales, const float* topk_weights,
                           const int32_t* sorted_token_ids,
                           const int32_t* expert_ids,
                           const int32_t* num_tokens_post_padded,
                           int num_token_blocks, int size_m, int size_n,
                           int size_k, int top_k, int expert_weight_stride,
                           int expert_scales_stride, bool mul_topk_weight,
                           int output_topk, cudaStream_t stream) {
  dim3 block(THREADS_X);
  dim3 grid(num_token_blocks,
            (size_n + BLOCK_KN_SIZE * 4 - 1) / (BLOCK_KN_SIZE * 4),
            (size_k + BLOCK_KN_SIZE - 1) / BLOCK_KN_SIZE);

  moe_gemm_mxfp4_kernel_rdna2<T, C, BLOCK_SIZE_M><<<grid, block, 0, stream>>>(
      a, a_scales, a_scale_k_groups, c, b_q_weight, b_scales, topk_weights,
      sorted_token_ids, expert_ids, num_tokens_post_padded, size_m, size_n,
      size_k, top_k,
      expert_weight_stride, expert_scales_stride, mul_topk_weight, output_topk,
      nullptr, 0);
}

template <typename T, typename C>
void dispatch_moe_gemm_mxfp4(
    const T* a, const uint8_t* a_scales, int a_scale_k_groups, C* c,
    const uint32_t* b_q_weight, const uint8_t* b_scales,
    const float* topk_weights, const int32_t* sorted_token_ids,
    const int32_t* expert_ids, const int32_t* num_tokens_post_padded,
    int num_token_blocks, int size_m, int size_n, int size_k, int top_k,
    int block_size_m, int expert_weight_stride, int expert_scales_stride,
    bool mul_topk_weight, int output_topk, cudaStream_t stream) {
  switch (block_size_m) {
    case 1:
      launch_moe_gemm_mxfp4<T, C, 1>(
          a, a_scales, a_scale_k_groups, c, b_q_weight, b_scales, topk_weights,
          sorted_token_ids,
          expert_ids, num_tokens_post_padded, num_token_blocks, size_m, size_n,
          size_k, top_k, expert_weight_stride, expert_scales_stride,
          mul_topk_weight, output_topk, stream);
      break;
    case 2:
      launch_moe_gemm_mxfp4<T, C, 2>(
          a, a_scales, a_scale_k_groups, c, b_q_weight, b_scales, topk_weights,
          sorted_token_ids,
          expert_ids, num_tokens_post_padded, num_token_blocks, size_m, size_n,
          size_k, top_k, expert_weight_stride, expert_scales_stride,
          mul_topk_weight, output_topk, stream);
      break;
    case 4:
      launch_moe_gemm_mxfp4<T, C, 4>(
          a, a_scales, a_scale_k_groups, c, b_q_weight, b_scales, topk_weights,
          sorted_token_ids,
          expert_ids, num_tokens_post_padded, num_token_blocks, size_m, size_n,
          size_k, top_k, expert_weight_stride, expert_scales_stride,
          mul_topk_weight, output_topk, stream);
      break;
    case 8:
      launch_moe_gemm_mxfp4<T, C, 8>(
          a, a_scales, a_scale_k_groups, c, b_q_weight, b_scales, topk_weights,
          sorted_token_ids,
          expert_ids, num_tokens_post_padded, num_token_blocks, size_m, size_n,
          size_k, top_k, expert_weight_stride, expert_scales_stride,
          mul_topk_weight, output_topk, stream);
      break;
    default:
      TORCH_CHECK(false,
                  "moe_mxfp4_gemm_rdna2: block_size_m must be 1, 2, 4, or 8, "
                  "got ",
                  block_size_m);
  }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------
//
// Inputs:
//   a                      [M, K] or [M*top_k, K]  fp16 or bf16
//   c                      [M*top_k, N]             fp16 or fp32 (pre-zeroed)
//   b_q_weight             [E, K/8, N]              uint32 (8 E2M1 nibbles)
//   b_scales               [E, K/32, N]             uint8 (UE8M0)
//   topk_weights           [M*top_k] or empty       float32
//   sorted_token_ids       [num_blocks * block_m]   int32
//   expert_ids             [num_blocks]              int32
//   num_tokens_post_padded [1]                       int32
//   top_k                  int
//   block_size_m           int (1, 2, 4, or 8)
//   mul_topk_weight        bool
//   output_topk            int (0 or top_k for fused moe_sum)

void moe_mxfp4_gemm_rdna2(torch::Tensor a, torch::Tensor c,
                          torch::Tensor b_q_weight, torch::Tensor b_scales,
                          torch::Tensor topk_weights,
                          torch::Tensor sorted_token_ids,
                          torch::Tensor expert_ids,
                          torch::Tensor num_tokens_post_padded, int64_t top_k,
                          int64_t block_size_m, bool mul_topk_weight,
                          int64_t output_topk) {
  TORCH_CHECK(a.is_cuda(), "a must be a CUDA/HIP tensor");
  TORCH_CHECK(c.is_cuda(), "c must be a CUDA/HIP tensor");
  TORCH_CHECK(b_q_weight.is_cuda(), "b_q_weight must be a CUDA/HIP tensor");
  TORCH_CHECK(b_scales.is_cuda(), "b_scales must be a CUDA/HIP tensor");
  TORCH_CHECK(a.dim() == 2, "a must be 2D");
  TORCH_CHECK(c.dim() == 2, "c must be 2D");
  // Weights are K-first words, 8 E2M1 nibbles LSB-first per 32-bit word:
  //   32-bit: [E, K/8, N]   int32 / uint32
  //   8-bit:  [E, K/8, 4*N] int8 / uint8 (the same storage, e.g.
  //           w32.view(torch.uint8)).
  // A checkpoint's N-first [E, N, K/2] bytes must be repacked first (see
  // the MXF4_RDNA2 branch of the mxfp4 oracle).
  TORCH_CHECK(b_q_weight.dim() == 3, "b_q_weight must be 3D [E, K/8, N]");
  TORCH_CHECK(b_q_weight.is_contiguous(), "b_q_weight must be contiguous");
  TORCH_CHECK(b_scales.dim() == 3, "b_scales must be 3D [E, K/32, N]");
  const auto w_dtype = b_q_weight.scalar_type();
  const bool w_bytes = w_dtype == torch::kUInt8 || w_dtype == torch::kInt8;
  TORCH_CHECK(w_bytes || w_dtype == torch::kInt32 || w_dtype == torch::kUInt32,
              "b_q_weight must be int32/uint32 [E, K/8, N] or int8/uint8 "
              "[E, K/8, 4*N]; got ",
              w_dtype);
  TORCH_CHECK(!w_bytes || b_q_weight.size(2) % 4 == 0,
              "8-bit b_q_weight last dim must be 4 * N");
  TORCH_CHECK(b_scales.scalar_type() == torch::kUInt8 ||
                  b_scales.scalar_type() == at::ScalarType::Float8_e8m0fnu,
              "b_scales must be uint8 or float8_e8m0fnu (UE8M0 exponent)");
  const bool fp16_path = a.scalar_type() == torch::kHalf &&
                         c.scalar_type() == torch::kHalf;
  const bool bf16_path = a.scalar_type() == torch::kBFloat16 &&
                         c.scalar_type() == torch::kFloat;
  TORCH_CHECK(
      fp16_path || bf16_path,
      "moe_mxfp4_gemm_rdna2 requires fp16 input/output or bf16 input with "
      "fp32 accumulation output; got a=",
      a.scalar_type(), ", c=", c.scalar_type());

  const at::cuda::OptionalCUDAGuard device_guard(device_of(a));
  auto stream = at::cuda::getCurrentCUDAStream();

  int size_m = (int)a.size(0);
  int size_k = (int)a.size(1);
  // N counted in 32-bit words, whichever dtype the weight arrived in.
  int size_n = (int)(w_bytes ? b_q_weight.size(2) / 4 : b_q_weight.size(2));
  // K/8 elements * N must produce a multiple of size_n's N stride; sanity
  // check that b_q_weight's K-dim is consistent with a's K.
  int qk = (int)b_q_weight.size(1);
  TORCH_CHECK(qk * 8 == size_k, "b_q_weight K-dim (", qk,
              ") * 8 must equal a.size(1) (=", size_k, ")");
  int sk = (int)b_scales.size(1);
  TORCH_CHECK(sk * 32 == size_k, "b_scales K-dim (", sk,
              ") * 32 must equal a.size(1) (=", size_k, ")");
  TORCH_CHECK(size_n % 8 == 0,
              "N must be a multiple of 8 (64-bit atomic CAS alignment)");

  TORCH_CHECK(b_scales.size(2) == size_n, "b_scales N-dim (", b_scales.size(2),
              ") must equal N (=", size_n, ")");
  int expert_weight_stride = (int)(b_q_weight.size(1) * size_n);  // words
  int expert_scales_stride = (int)(b_scales.size(1) * b_scales.size(2));

  int num_token_blocks = (int)(sorted_token_ids.size(0) / block_size_m);

  TORCH_CHECK(topk_weights.numel() == 0 ||
                  topk_weights.scalar_type() == torch::kFloat32,
              "topk_weights must be fp32 or empty");

  const float* topk_w_ptr =
      (topk_weights.numel() > 0) ? topk_weights.data_ptr<float>() : nullptr;

  // Untyped pointers: the weight may be any of the four dtypes above and
  // the scales uint8 or e8m0; the kernel reads words and bytes.
  const auto* b_qw_bytes = static_cast<const uint8_t*>(b_q_weight.data_ptr());

  if (a.scalar_type() == torch::kHalf) {
    dispatch_moe_gemm_mxfp4<half, half>(
        (const half*)a.data_ptr(), nullptr, 0, (half*)c.data_ptr(),
        reinterpret_cast<const uint32_t*>(b_qw_bytes),
        (const uint8_t*)b_scales.data_ptr(), topk_w_ptr,
        sorted_token_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),
        num_tokens_post_padded.data_ptr<int32_t>(), num_token_blocks, size_m,
        size_n, size_k, (int)top_k, (int)block_size_m, expert_weight_stride,
        expert_scales_stride, mul_topk_weight, (int)output_topk, stream);
  } else {
    dispatch_moe_gemm_mxfp4<__hip_bfloat16, float>(
        (const __hip_bfloat16*)a.data_ptr(), nullptr, 0,
        (float*)c.data_ptr(),
        reinterpret_cast<const uint32_t*>(b_qw_bytes),
        (const uint8_t*)b_scales.data_ptr(), topk_w_ptr,
        sorted_token_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),
        num_tokens_post_padded.data_ptr<int32_t>(), num_token_blocks, size_m,
        size_n, size_k, (int)top_k, (int)block_size_m, expert_weight_stride,
        expert_scales_stride, mul_topk_weight, (int)output_topk, stream);
  }
}

void moe_mxfp4_fp8_gemm_rdna2(
    torch::Tensor a_q, torch::Tensor a_scales, torch::Tensor c,
    torch::Tensor b_q_weight, torch::Tensor b_scales,
    torch::Tensor topk_weights, torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids, torch::Tensor num_tokens_post_padded,
    int64_t top_k, int64_t block_size_m, bool mul_topk_weight,
    int64_t output_topk) {
  TORCH_CHECK(a_q.is_cuda() && a_scales.is_cuda() && c.is_cuda(),
              "activation tensors and output must be CUDA/HIP tensors");
  TORCH_CHECK(b_q_weight.is_cuda() && b_scales.is_cuda(),
              "weight tensors must be CUDA/HIP tensors");
  TORCH_CHECK(a_q.dim() == 2, "a_q must be 2D [M, K]");
  TORCH_CHECK(a_q.scalar_type() == at::ScalarType::Float8_e4m3fn ||
                  a_q.scalar_type() == torch::kUInt8,
              "a_q must be float8_e4m3fn or uint8 storage");
  TORCH_CHECK(a_q.is_contiguous(), "a_q must be contiguous");
  TORCH_CHECK(a_scales.dim() == 2,
              "a_scales must be 2D [M, K/128]");
  TORCH_CHECK(a_scales.scalar_type() ==
                      at::ScalarType::Float8_e8m0fnu ||
                  a_scales.scalar_type() == torch::kUInt8,
              "a_scales must be float8_e8m0fnu or uint8 storage");
  TORCH_CHECK(a_scales.is_contiguous(), "a_scales must be contiguous");
  TORCH_CHECK(c.dim() == 2 && c.scalar_type() == torch::kFloat,
              "c must be a 2D fp32 accumulation buffer");
  TORCH_CHECK(b_q_weight.dim() == 3 && b_q_weight.is_contiguous(),
              "b_q_weight must be contiguous [E, K/8, N]");
  TORCH_CHECK(b_scales.dim() == 3,
              "b_scales must be [E, K/32, N]");

  const auto w_dtype = b_q_weight.scalar_type();
  const bool w_bytes = w_dtype == torch::kUInt8 || w_dtype == torch::kInt8;
  TORCH_CHECK(w_bytes || w_dtype == torch::kInt32 || w_dtype == torch::kUInt32,
              "b_q_weight must use 8-bit or 32-bit packed storage");
  TORCH_CHECK(!w_bytes || b_q_weight.size(2) % 4 == 0,
              "8-bit b_q_weight last dim must be 4 * N");
  TORCH_CHECK(b_scales.scalar_type() == torch::kUInt8 ||
                  b_scales.scalar_type() == at::ScalarType::Float8_e8m0fnu,
              "b_scales must be uint8 or float8_e8m0fnu");

  const int size_m = (int)a_q.size(0);
  const int size_k = (int)a_q.size(1);
  const int size_n =
      (int)(w_bytes ? b_q_weight.size(2) / 4 : b_q_weight.size(2));
  TORCH_CHECK(size_k % 128 == 0,
              "FP8 activation K must be a multiple of 128");
  const int a_scale_k_groups = size_k / 128;
  TORCH_CHECK(a_scales.size(0) == size_m &&
                  a_scales.size(1) == a_scale_k_groups,
              "a_scales must have shape [M, K/128]");
  TORCH_CHECK(b_q_weight.size(1) * 8 == size_k,
              "b_q_weight K dimension does not match a_q");
  TORCH_CHECK(b_scales.size(1) * 32 == size_k,
              "b_scales K dimension does not match a_q");
  TORCH_CHECK(b_scales.size(2) == size_n,
              "b_scales N dimension does not match b_q_weight");
  TORCH_CHECK(size_n % 8 == 0,
              "N must be a multiple of 8 for aligned output atomics");
  TORCH_CHECK(topk_weights.numel() == 0 ||
                  topk_weights.scalar_type() == torch::kFloat32,
              "topk_weights must be fp32 or empty");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(a_q));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int expert_weight_stride = (int)(b_q_weight.size(1) * size_n);
  const int expert_scales_stride =
      (int)(b_scales.size(1) * b_scales.size(2));
  const int num_token_blocks =
      (int)(sorted_token_ids.size(0) / block_size_m);
  const float* topk_w_ptr = topk_weights.numel() > 0
                                  ? topk_weights.data_ptr<float>()
                                  : nullptr;
  const auto* a_q_bytes = static_cast<const uint8_t*>(a_q.data_ptr());
  const auto* a_scale_bytes =
      static_cast<const uint8_t*>(a_scales.data_ptr());
  const auto* b_qw_bytes =
      static_cast<const uint8_t*>(b_q_weight.data_ptr());

  dispatch_moe_gemm_mxfp4<uint8_t, float>(
      a_q_bytes, a_scale_bytes, a_scale_k_groups, (float*)c.data_ptr(),
      reinterpret_cast<const uint32_t*>(b_qw_bytes),
      (const uint8_t*)b_scales.data_ptr(), topk_w_ptr,
      sorted_token_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),
      num_tokens_post_padded.data_ptr<int32_t>(), num_token_blocks, size_m,
      size_n, size_k, (int)top_k, (int)block_size_m, expert_weight_stride,
      expert_scales_stride, mul_topk_weight, (int)output_topk, stream);
}

// Deterministic helper-only path: routes stay separate (output_topk=0), and
// router weights are applied by the existing Python model between projections.
template <int BLOCK_SIZE_M>
__global__ void moe_splitk_ordered_reduce(
    const float* __restrict__ partials, float* __restrict__ output,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    int64_t chunk_stride, int chunks, int rows, int columns) {
  const int token_block = blockIdx.x;
  const int n = blockIdx.y * blockDim.x + threadIdx.x;
  if (token_block * BLOCK_SIZE_M >= num_tokens_post_padded[0] ||
      expert_ids[token_block] == -1 || n >= columns) return;
#pragma unroll
  for (int m = 0; m < BLOCK_SIZE_M; ++m) {
    const int slot = token_block * BLOCK_SIZE_M + m;
    const int route = sorted_token_ids[slot];
    if (route < 0 || route >= rows) continue;
    float value = output[(int64_t)route * columns + n];
    // No tree, reassociation or FMA: exactly out.add_(part) in ascending K.
#pragma clang loop unroll(disable)
    for (int z = 0; z < chunks; ++z) {
      value = __fadd_rn(value, partials[z * chunk_stride +
                                    (int64_t)slot * columns + n]);
    }
    output[(int64_t)route * columns + n] = value;
  }
}

template <int BLOCK_SIZE_M>
void launch_moe_splitk_ordered(
    torch::Tensor a, torch::Tensor a_scales, torch::Tensor output,
    torch::Tensor weights, torch::Tensor scales, torch::Tensor sorted_ids,
    torch::Tensor expert_ids, torch::Tensor padded_count,
    torch::Tensor workspace, int topk, cudaStream_t stream) {
  const int m = a.size(0), k = a.size(1), n = output.size(1);
  const int blocks = sorted_ids.numel() / BLOCK_SIZE_M;
  const int chunks = (k + BLOCK_KN_SIZE - 1) / BLOCK_KN_SIZE;
  const int64_t chunk_stride = (int64_t)blocks * BLOCK_SIZE_M * n;
  dim3 grid(blocks, (n + BLOCK_KN_SIZE * 4 - 1) / (BLOCK_KN_SIZE * 4), chunks);
  moe_gemm_mxfp4_kernel_rdna2<uint8_t, float, BLOCK_SIZE_M, true>
      <<<grid, THREADS_X, 0, stream>>>(
          static_cast<const uint8_t*>(a.data_ptr()),
          static_cast<const uint8_t*>(a_scales.data_ptr()), k / 128,
          output.data_ptr<float>(),
          static_cast<const uint32_t*>(weights.data_ptr()),
          static_cast<const uint8_t*>(scales.data_ptr()), nullptr,
          sorted_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),
          padded_count.data_ptr<int32_t>(), m, n, k, topk,
          (k / 8) * n, (k / 32) * n, false, 0,
          workspace.data_ptr<float>(), chunk_stride);
  const auto partial_launch = hipGetLastError();
  TORCH_CHECK(partial_launch == hipSuccess, hipGetErrorString(partial_launch));
  dim3 reduce_grid(blocks, (n + THREADS_X - 1) / THREADS_X);
  moe_splitk_ordered_reduce<BLOCK_SIZE_M><<<reduce_grid, THREADS_X, 0, stream>>>(
      workspace.data_ptr<float>(), output.data_ptr<float>(),
      sorted_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),
      padded_count.data_ptr<int32_t>(), chunk_stride, chunks,
      output.size(0), n);
  const auto reduce_launch = hipGetLastError();
  TORCH_CHECK(reduce_launch == hipSuccess, hipGetErrorString(reduce_launch));
}

void moe_mxfp4_fp8_gemm_rdna2_ordered(
    torch::Tensor a, torch::Tensor a_scales, torch::Tensor output,
    torch::Tensor weights, torch::Tensor scales, torch::Tensor sorted_ids,
    torch::Tensor expert_ids, torch::Tensor padded_count,
    torch::Tensor workspace, int64_t topk, int64_t block_m) {
  for (const auto& tensor : {a, a_scales, output, weights, scales,
                            sorted_ids, expert_ids, padded_count, workspace}) {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == a.device() &&
                tensor.is_contiguous(), "All prototype tensors must be contiguous on one HIP device");
  }
  TORCH_CHECK(a.dim() == 2 && (a.scalar_type() == torch::kUInt8 ||
              a.scalar_type() == at::ScalarType::Float8_e4m3fn), "Expected FP8 activation storage");
  const int64_t m = a.size(0), k = a.size(1);
  TORCH_CHECK(k > 256 && k % 128 == 0, "Native prototype requires K>256 in whole 128 groups");
  TORCH_CHECK(topk > 0 && topk <= 160 && m > 0 && m * topk <= INT32_MAX, "Invalid route count");
  TORCH_CHECK(block_m == 1 || block_m == 2 || block_m == 4 || block_m == 8, "Invalid block size");
  TORCH_CHECK(output.dim() == 2 && output.scalar_type() == torch::kFloat &&
              output.size(0) == m * topk, "Output must preserve every routed FP32 row");
  const int64_t n = output.size(1);
  TORCH_CHECK(n > 0 && n % 8 == 0 && n <= INT32_MAX && k <= INT32_MAX,
              "Invalid aligned GEMM shape");
  const auto byte_scale = [](const torch::Tensor& tensor) {
    return tensor.scalar_type() == torch::kUInt8 ||
           tensor.scalar_type() == at::ScalarType::Float8_e8m0fnu;
  };
  TORCH_CHECK(a_scales.dim() == 2 && byte_scale(a_scales) &&
              a_scales.size(0) == m && a_scales.size(1) == k / 128, "Invalid activation scales");
  TORCH_CHECK(weights.dim() == 3 && scales.dim() == 3 && byte_scale(scales), "Invalid weight/scales rank");
  const bool byte_weights = weights.scalar_type() == torch::kUInt8 || weights.scalar_type() == torch::kInt8;
  TORCH_CHECK(byte_weights || weights.scalar_type() == torch::kInt32 ||
              weights.scalar_type() == torch::kUInt32, "Invalid packed weight type");
  TORCH_CHECK(weights.size(0) > 0 && scales.size(0) == weights.size(0) &&
              weights.size(1) == k / 8 && weights.size(2) == n * (byte_weights ? 4 : 1) &&
              scales.size(1) == k / 32 && scales.size(2) == n, "Invalid MXFP4 layout");
  TORCH_CHECK(sorted_ids.dim() == 1 && sorted_ids.scalar_type() == torch::kInt32 &&
              expert_ids.dim() == 1 && expert_ids.scalar_type() == torch::kInt32 &&
              padded_count.numel() == 1 && padded_count.scalar_type() == torch::kInt32, "Invalid route metadata");
  const int64_t blocks = sorted_ids.numel() / block_m;
  const int64_t chunks = (k + 255) / 256;
  TORCH_CHECK(blocks > 0 && expert_ids.numel() >= blocks && chunks <= 65535,
              "Invalid routed block capacity");
  TORCH_CHECK((k / 8) * n <= INT32_MAX && (k / 32) * n <= INT32_MAX,
              "Expert strides exceed original kernel ABI");
  TORCH_CHECK(workspace.dim() == 3 && workspace.scalar_type() == torch::kFloat &&
              workspace.size(0) == chunks && workspace.size(1) == blocks * block_m &&
              workspace.size(2) == n, "Workspace must be [chunks, sorted_slots, N]");
  for (const auto& input : {a, a_scales, output, weights, scales, sorted_ids, expert_ids, padded_count}) {
    const auto left = reinterpret_cast<uintptr_t>(workspace.data_ptr());
    const auto right = reinterpret_cast<uintptr_t>(input.data_ptr());
    TORCH_CHECK(left + workspace.nbytes() <= right || right + input.nbytes() <= left,
                "Workspace must not overlap any input or output");
  }
  const at::cuda::OptionalCUDAGuard guard(device_of(a));
  const auto stream = at::cuda::getCurrentCUDAStream();
#define DSV4_SPLITK_CASE(B) case B: launch_moe_splitk_ordered<B>(a, a_scales, output, weights, scales, sorted_ids, expert_ids, padded_count, workspace, topk, stream); break
  switch (block_m) {
    DSV4_SPLITK_CASE(1);
    DSV4_SPLITK_CASE(2);
    DSV4_SPLITK_CASE(4);
    DSV4_SPLITK_CASE(8);
  }
#undef DSV4_SPLITK_CASE
}

#ifdef DSV4_SPLITK_STANDALONE
}  // namespace dsv4_splitk_prototype

TORCH_LIBRARY(dsv4_splitk_prototype, library) {
  library.def("ordered(Tensor a, Tensor a_scales, Tensor(a!) output, Tensor weights, Tensor scales, Tensor sorted_ids, Tensor expert_ids, Tensor padded_count, Tensor(b!) workspace, int topk, int block_m) -> ()");
}
TORCH_LIBRARY_IMPL(dsv4_splitk_prototype, CUDA, library) {
  library.impl("ordered", &dsv4_splitk_prototype::moe_mxfp4_fp8_gemm_rdna2_ordered);
}
#endif
