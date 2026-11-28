#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include "q_gemm_rdna2_common.cuh"
#include "qdq_fp8_rdna2.cuh"
#include "ops.h"

namespace vllm {
namespace w8a16_fp8_dense_rdna2 {

#define BLOCK_KN_SIZE 256
#define THREADS_X 256
constexpr int LDS_PAD = 8;
constexpr int BF16_N_TILE = 256;

// FP8 dense GEMM for RDNA2 (gfx1030).  The native fast path consumes fp16.
// The correctness path consumes bf16 directly and writes every split-K tile
// to a distinct fp32 workspace slice; the caller reduces those slices in a
// fixed order.  It deliberately avoids nondeterministic fp32 atomics.
//
// Tensor layout: b_q is [K, N] uint8 (row-major), one fp8 weight per byte.
// b_scales is [K/group_size, N], per-N-col scale per group: fp16 for the
// legacy fp16-dot path and fp32 for the BF16 correctness path.
//
// For each output position c[m, n+nn], we accumulate:
//   c[m, n+nn] = sum_k a[m, k] * (fp8(b_q[k, n+nn]) * b_scales[k/gs, n+nn])
//
// Thread geometry: THREADS_X=256 threads per block, each thread computes
// 4 N-cols (n, n+1, n+2, n+3). Block covers BLOCK_KN_SIZE K-positions.
// Each K-iter loads 8 K-positions per N-col (8 bytes from 8 different rows).

template <typename T, typename C, int M_TILE>
__global__ void gemm_w8a16_fp8_dense_kernel_rdna2(
    const T* __restrict__ a, const uint8_t* __restrict__ b_q,
    const half* __restrict__ b_scales, C* __restrict__ c, const int size_m,
    const int size_n, const int size_k, const int groups,
    const int group_size) {
  const int t = threadIdx.x;
  const int offset_n = blockIdx.x * BLOCK_KN_SIZE * 4;
  const int offset_m = blockIdx.y * M_TILE;
  const int offset_k = blockIdx.z * BLOCK_KN_SIZE;
  const int end_k = min(offset_k + BLOCK_KN_SIZE, size_k);
  const int n = offset_n + t * 4;

  __shared__ T block_a[M_TILE][BLOCK_KN_SIZE + LDS_PAD];

  if (offset_k + t < end_k) {
    for (int m = 0; m < M_TILE; ++m) {
      T av;
      if (offset_m + m < size_m) {
        av = a[(offset_m + m) * size_k + offset_k + t];
      } else {
        if constexpr (std::is_same_v<T, half>) {
          av = __float2half_rn(0.0f);
        } else {
          av = __float2bfloat16(0.0f);
        }
      }
      block_a[m][t] = av;
    }
  }
  __syncthreads();

  if (n >= size_n) return;

  const int groupsize = (group_size > 0) ? group_size : size_k;
  int group = offset_k / groupsize;
  int nextgroup = (group + 1) * groupsize;

  // Scales carry the 2^8 of the branch-free fp8 decode below.
  const half k256 = __float2half_rn(256.0f);
  half s[4];
  {
    const half* sc_row = b_scales + group * size_n;
    s[0] = __hmul(sc_row[n + 0], k256);
    s[1] = __hmul(sc_row[n + 1], k256);
    s[2] = __hmul(sc_row[n + 2], k256);
    s[3] = __hmul(sc_row[n + 3], k256);
  }

  float block_c[M_TILE][4];
  for (int m = 0; m < M_TILE; ++m) {
    for (int j = 0; j < 4; ++j) block_c[m][j] = 0.0f;
  }

  int k = offset_k;
  while (k < end_k) {
    if (k >= nextgroup) {
      group++;
      nextgroup += groupsize;
      const half* sc_row = b_scales + group * size_n;
      s[0] = __hmul(sc_row[n + 0], k256);
      s[1] = __hmul(sc_row[n + 1], k256);
      s[2] = __hmul(sc_row[n + 2], k256);
      s[3] = __hmul(sc_row[n + 3], k256);
    }

    // Load 8 K-rows as one dword each (the thread's 4 adjacent N-cols),
    // then regroup the bytes into one uint64 of 8 K-positions per N-col
    // (byte j = K-row j). Dword loads instead of 32 byte loads per step.
    uint32_t rows[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int kk = k + j;
      rows[j] = kk < end_k ? *reinterpret_cast<const uint32_t*>(
                                 b_q + (int64_t)kk * size_n + n)
                           : 0u;
    }
    if constexpr (std::is_same_v<T, half>) {
      // Dequantize once per step and reuse it for every row of the M tile.
      // Branch-free E4M3 -> fp16: placing the 7 magnitude bits at fp16 bit 7
      // gives exactly value * 2^-8 for normals and subnormals alike (the
      // exponent rebias 7 -> 15 is a power-of-two factor), so the 2^8 is
      // folded into the scale. The E4M3 NaN code never occurs in weights.
      half2 dq[4][4];
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) {
        const half2 sh = __halves2half2(s[nn], s[nn]);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t b0 = (rows[2 * p] >> (8 * nn)) & 0xFFu;
          const uint32_t b1 = (rows[2 * p + 1] >> (8 * nn)) & 0xFFu;
          const uint32_t h2 = ((b0 & 0x80u) << 8) | ((b0 & 0x7Fu) << 7) |
                              ((b1 & 0x80u) << 24) |
                              ((b1 & 0x7Fu) << 23);
          dq[nn][p] = __hmul2(__builtin_bit_cast(half2, h2), sh);
        }
      }
#pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
        const half* a_ptr = &block_a[m][k - offset_k];
#pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
          block_c[m][nn] += gptq_rdna2::dot22_8_f(dq[nn], a_ptr);
        }
      }
    } else {
      // gfx1030 has no BF16 dot instruction.  Keep activation values in BF16,
      // promote them directly to FP32, and decode the exact E4M3 value through
      // its lossless FP16 representation before applying the power-of-two
      // weight scale in FP32.  No BF16 activation is narrowed to FP16.
#pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
        const __hip_bfloat16* a_ptr =
            reinterpret_cast<const __hip_bfloat16*>(
                &block_a[m][k - offset_k]);
#pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
          // `s` carries an extra 2^8 for the FP16 bit-placement decoder in
          // the branch above. fp8_e4m3_to_fp16_bits reconstructs the actual
          // E4M3 value, so remove that folded factor here.
          const float scale = __half2float(s[nn]) * (1.0f / 256.0f);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint8_t code = (uint8_t)(rows[j] >> (8 * nn));
            const float weight =
                __half2float(__ushort_as_half(fp8_e4m3_to_fp16_bits(code))) *
                scale;
            block_c[m][nn] =
                fmaf(__bfloat162float(a_ptr[j]), weight, block_c[m][nn]);
          }
        }
      }
    }
    k += 8;
  }

  for (int m = 0; m < M_TILE; ++m) {
    const int m_row = offset_m + m;
    if (m_row >= size_m) continue;
    C* c_row = c + m_row * size_n + n;
    if constexpr (std::is_same_v<C, half>) {
      half2 r01 = __halves2half2(__float2half_rn(block_c[m][0]),
                                 __float2half_rn(block_c[m][1]));
      half2 r23 = __halves2half2(__float2half_rn(block_c[m][2]),
                                 __float2half_rn(block_c[m][3]));
      gptq_rdna2::atomic_add_pk4_f16(c_row, r01, r23);
    } else {
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) atomicAdd(c_row + nn, block_c[m][nn]);
    }
  }
}

template <int M_TILE, bool Prefetch = false>
__global__ void gemm_w8a16_fp8_dense_bf16_partials_kernel_rdna2(
    const __hip_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ b_q,
    const float* __restrict__ b_scales,
    float* __restrict__ partials,
    const int size_m,
    const int size_n,
    const int size_k,
    const int group_size) {
  const int t = threadIdx.x;
  const int n = blockIdx.x * BF16_N_TILE + t;
  const int offset_m = blockIdx.y * M_TILE;
  const int split_k = blockIdx.z;
  const int offset_k = split_k * BLOCK_KN_SIZE;
  const int end_k = min(offset_k + BLOCK_KN_SIZE, size_k);

  __shared__ __hip_bfloat16 block_a[M_TILE][BLOCK_KN_SIZE + LDS_PAD];

  if (offset_k + t < end_k) {
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      const int m_row = offset_m + m;
      block_a[m][t] = m_row < size_m
                          ? a[(int64_t)m_row * size_k + offset_k + t]
                          : __float2bfloat16(0.0f);
    }
  }
  __syncthreads();

  // Threads outside the final N tile still take part in the LDS load above,
  // but have no output column to compute.
  if (n >= size_n) return;

  const int groupsize = group_size > 0 ? group_size : size_k;
  int group = offset_k / groupsize;
  int nextgroup = (group + 1) * groupsize;
  float scale = b_scales[(int64_t)group * size_n + n];
  float block_c[M_TILE];
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) block_c[m] = 0.0f;

  int k = offset_k;
  while (k < end_k) {
    if (k >= nextgroup) {
      ++group;
      nextgroup += groupsize;
      scale = b_scales[(int64_t)group * size_n + n];
    }

    if constexpr (Prefetch) {
      // prefetch8 (opt-in, VLLM_DSV4_DENSE_PREFETCH8): issue the eight
      // independent FP8 byte loads before the decode/scale/FMA chain so the
      // memory accesses overlap (memory-level parallelism, ~2.5-2.7x kernel
      // speedup at M1/M4). Pure scheduling change: identical load guard (no
      // OOB), identical scale and FMA order -> bitwise-identical FP32 partials.
      uint8_t codes[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int kk = k + j;
        codes[j] = kk < end_k ? b_q[(int64_t)kk * size_n + n] : 0;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int kk = k + j;
        if (kk >= end_k) break;
        const float weight =
            __half2float(__ushort_as_half(fp8_e4m3_to_fp16_bits(codes[j]))) *
            scale;
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
          block_c[m] = fmaf(__bfloat162float(block_a[m][k - offset_k + j]),
                            weight, block_c[m]);
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int kk = k + j;
        if (kk >= end_k) break;
        const uint8_t code = b_q[(int64_t)kk * size_n + n];
        // E4M3 is exactly representable as fp16.  Convert that already-low-
        // precision value to fp32, apply the UE8M0 scale in fp32, and promote
        // the original BF16 activation directly to fp32 for the FMA.
        const float weight =
            __half2float(__ushort_as_half(fp8_e4m3_to_fp16_bits(code))) * scale;
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
          block_c[m] = fmaf(__bfloat162float(block_a[m][k - offset_k + j]),
                            weight, block_c[m]);
        }
      }
    }
    k += 8;
  }

#pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    const int m_row = offset_m + m;
    if (m_row < size_m) {
      partials[((int64_t)split_k * size_m + m_row) * size_n + n] =
          block_c[m];
    }
  }
}

template <int M_TILE, bool Prefetch>
void launch_gemm_w8a16_fp8_dense_bf16_partials(
    const __hip_bfloat16* a, const uint8_t* b_q, const float* b_scales,
    float* partials, int size_m, int size_n, int size_k, int group_size,
    cudaStream_t stream) {
  dim3 block(THREADS_X);
  dim3 grid((size_n + BF16_N_TILE - 1) / BF16_N_TILE,
            (size_m + M_TILE - 1) / M_TILE,
            (size_k + BLOCK_KN_SIZE - 1) / BLOCK_KN_SIZE);
  gemm_w8a16_fp8_dense_bf16_partials_kernel_rdna2<M_TILE, Prefetch>
      <<<grid, block, 0, stream>>>(a, b_q, b_scales, partials, size_m, size_n,
                                  size_k, group_size);
}

// Default ON (validated: byte-identical partials, +11-15% real-model decode).
// The prefetch8 inner loop (batched FP8 code loads) is used unless explicitly
// disabled with VLLM_DSV4_DENSE_PREFETCH8=0 (rollback escape hatch). Read once
// per process.
static bool dsv4_dense_prefetch8_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("VLLM_DSV4_DENSE_PREFETCH8");
    return !(e != nullptr && e[0] == '0');  // ON unless explicitly "0"
  }();
  return v;
}

// Opt-in (default OFF): larger M_TILE=16 for large-M (prefill) dense GEMMs. The
// kernel streams B (fp8) from global and reuses each byte across M_TILE rows, so
// a bigger M_TILE halves streamed-B traffic per block when B-bandwidth-bound.
// Enable with VLLM_DSV4_DENSE_PREFILL_MTILE16=1. Read once per process.
static bool dsv4_dense_prefill_mtile16_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("VLLM_DSV4_DENSE_PREFILL_MTILE16");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

void dispatch_gemm_w8a16_fp8_dense_bf16_partials(
    const __hip_bfloat16* a, const uint8_t* b_q, const float* b_scales,
    float* partials, int size_m, int size_n, int size_k, int group_size,
    cudaStream_t stream) {
  const bool pf = dsv4_dense_prefetch8_enabled();
#define DSV4_PF_DISPATCH(MT)                                                  \
  do {                                                                       \
    if (pf)                                                                  \
      launch_gemm_w8a16_fp8_dense_bf16_partials<MT, true>(                   \
          a, b_q, b_scales, partials, size_m, size_n, size_k, group_size,    \
          stream);                                                           \
    else                                                                     \
      launch_gemm_w8a16_fp8_dense_bf16_partials<MT, false>(                  \
          a, b_q, b_scales, partials, size_m, size_n, size_k, group_size,    \
          stream);                                                           \
  } while (0)
  if (size_m == 1) {
    DSV4_PF_DISPATCH(1);
  } else if (size_m <= 3) {
    DSV4_PF_DISPATCH(2);
  } else if (size_m <= 7) {
    DSV4_PF_DISPATCH(4);
  } else if (dsv4_dense_prefill_mtile16_enabled() && size_m > 15) {
    DSV4_PF_DISPATCH(16);
  } else {
    DSV4_PF_DISPATCH(8);
  }
#undef DSV4_PF_DISPATCH
}

template <typename T, typename C, int M_TILE>
void launch_gemm_w8a16_fp8_dense(
    const T* a, const uint8_t* b_q, const half* b_scales, C* c, int size_m,
    int size_n, int size_k, int groups, int group_size, cudaStream_t stream) {
  dim3 block(THREADS_X);
  dim3 grid((size_n + BLOCK_KN_SIZE * 4 - 1) / (BLOCK_KN_SIZE * 4),
            (size_m + M_TILE - 1) / M_TILE,
            (size_k + BLOCK_KN_SIZE - 1) / BLOCK_KN_SIZE);
  gemm_w8a16_fp8_dense_kernel_rdna2<T, C, M_TILE>
      <<<grid, block, 0, stream>>>(a, b_q, b_scales, c, size_m, size_n,
                                  size_k, groups, group_size);
}

template <typename T, typename C>
void dispatch_gemm_w8a16_fp8_dense(
    const T* a, const uint8_t* b_q, const half* b_scales, C* c, int size_m,
    int size_n, int size_k, int groups, int group_size, cudaStream_t stream) {
  if (size_m == 1) {
    launch_gemm_w8a16_fp8_dense<T, C, 1>(
        a, b_q, b_scales, c, size_m, size_n, size_k, groups, group_size,
        stream);
  } else if (size_m <= 3) {
    launch_gemm_w8a16_fp8_dense<T, C, 2>(
        a, b_q, b_scales, c, size_m, size_n, size_k, groups, group_size,
        stream);
  } else if (size_m <= 7) {
    launch_gemm_w8a16_fp8_dense<T, C, 4>(
        a, b_q, b_scales, c, size_m, size_n, size_k, groups, group_size,
        stream);
  } else {
    launch_gemm_w8a16_fp8_dense<T, C, 8>(
        a, b_q, b_scales, c, size_m, size_n, size_k, groups, group_size,
        stream);
  }
}

void gemm_w8a16_fp8_dense(torch::Tensor a, torch::Tensor b_q,
                          torch::Tensor b_scales, torch::Tensor c,
                          int64_t group_size) {
  TORCH_CHECK(a.is_cuda() && b_q.is_cuda() && b_scales.is_cuda() &&
              c.is_cuda());
  const bool fp16_path =
      a.dtype() == torch::kHalf && c.dtype() == torch::kHalf;
  const bool bf16_path =
      a.dtype() == torch::kBFloat16 && c.dtype() == torch::kFloat;
  TORCH_CHECK(fp16_path || bf16_path,
              "gemm_w8a16_fp8_dense requires fp16 input/output or bf16 "
              "input with fp32 accumulation output; got a=",
              a.dtype(), ", c=", c.dtype());
  TORCH_CHECK(b_q.dtype() == torch::kUInt8, "b_q must be uint8 (FP8 bytes)");
  TORCH_CHECK(
      (fp16_path && b_scales.dtype() == torch::kHalf) ||
          (bf16_path && b_scales.dtype() == torch::kFloat),
      "b_scales must be fp16 for the fp16 path or fp32 for the bf16 path");

  const int size_m = a.size(0);
  const int size_k = a.size(1);
  const int size_n = b_q.size(1);

  TORCH_CHECK(b_q.size(0) == size_k, "b_q first dim must be K");
  TORCH_CHECK(size_n % 4 == 0, "N must be multiple of 4");
  TORCH_CHECK(size_k % 8 == 0, "K must be multiple of 8");
  TORCH_CHECK(b_scales.size(1) == size_n, "b_scales last dim must be N");
  if (group_size > 0) {
    TORCH_CHECK(size_k % group_size == 0, "K must be multiple of group_size");
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(a));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int groups = (group_size > 0) ? (size_k / group_size) : 1;
  const int gs = (int)group_size;

  if (fp16_path) {
    TORCH_CHECK(c.dim() == 2 && c.size(0) == size_m && c.size(1) == size_n,
                "fp16 c must have shape [M, N]");
    dispatch_gemm_w8a16_fp8_dense<half, half>(
        (const half*)a.data_ptr(), b_q.data_ptr<uint8_t>(),
        (const half*)b_scales.data_ptr(), (half*)c.data_ptr(), size_m, size_n,
        size_k, groups, gs, stream);
  } else {
    const int splits = (size_k + BLOCK_KN_SIZE - 1) / BLOCK_KN_SIZE;
    TORCH_CHECK(c.dim() == 3 && c.size(0) == splits && c.size(1) == size_m &&
                    c.size(2) == size_n,
                "bf16 c must be a split-K workspace with shape [", splits,
                ", ", size_m, ", ", size_n, "]");
    dispatch_gemm_w8a16_fp8_dense_bf16_partials(
        (const __hip_bfloat16*)a.data_ptr(), b_q.data_ptr<uint8_t>(),
        b_scales.data_ptr<float>(), c.data_ptr<float>(), size_m, size_n,
        size_k, gs, stream);
  }
}

}  // namespace w8a16_fp8_dense_rdna2
}  // namespace vllm

void gemm_w8a16_fp8_dense(torch::Tensor a, torch::Tensor b_q_weight,
                          torch::Tensor b_scales, torch::Tensor c,
                          int64_t group_size) {
  vllm::w8a16_fp8_dense_rdna2::gemm_w8a16_fp8_dense(a, b_q_weight, b_scales, c,
                                                    group_size);
}
