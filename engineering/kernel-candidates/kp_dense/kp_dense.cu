// Faster drop-in for vLLM's gemm_w8a16_fp8_dense BF16 split-K partials path (q_gemm_w8a16_fp8_rdna2.cu,
// gemm_w8a16_fp8_dense_bf16_partials_kernel_rdna2) with the SAME per-output arithmetic: for each split tile of 256 K
// positions, partial[s, m, n] = sequential fmaf over k ascending of bf16->f32(a[m,k]) * (f16->f32(e4m3(b[k,n])) * scale),
// scale = b_scales[k / group, n] (fp32). Only the work mapping changes: each thread owns COLS adjacent output columns and
// loads their codes with one COLS-byte load per k (the original loads one byte per thread per k).
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace kp_dense {
constexpr int BLOCK_K = 256;

__forceinline__ __device__ uint16_t fp8_e4m3_to_fp16_bits(uint8_t fp8) {
  const uint32_t mag = fp8 & 0x7Fu;
  const half scaled = __hmul(__ushort_as_half((uint16_t)(mag << 7)), __ushort_as_half((uint16_t)0x5C00));
  uint16_t bits = __half_as_ushort(scaled);
  bits = mag == 0x7Fu ? (uint16_t)0x7E00 : bits;
  return (uint16_t)(bits | ((uint16_t)(fp8 & 0x80u) << 8));
}

template <int M_TILE, int COLS, int THREADS, int PF>
__global__ void __launch_bounds__(THREADS) partials_kernel(const __hip_bfloat16* __restrict__ a, const uint8_t* __restrict__ b_q,
                                                            const float* __restrict__ b_scales, float* __restrict__ partials,
                                                            int size_m, int size_n, int size_k, int group_size) {
  const int t = threadIdx.x;
  const int n0 = (blockIdx.x * THREADS + t) * COLS;
  const int offset_m = blockIdx.y * M_TILE;
  const int split_k = blockIdx.z;
  const int offset_k = split_k * BLOCK_K;
  const int end_k = min(offset_k + BLOCK_K, size_k);
  __shared__ float block_a[M_TILE][BLOCK_K];
  for (int i = t; i < BLOCK_K; i += THREADS) {
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      const int m_row = offset_m + m;
      block_a[m][i] = (offset_k + i < end_k && m_row < size_m) ? __bfloat162float(a[(int64_t)m_row * size_k + offset_k + i]) : 0.0f;
    }
  }
  __syncthreads();
  if (n0 >= size_n) return;
  const int gs = group_size > 0 ? group_size : size_k;
  int group = offset_k / gs;
  int nextgroup = (group + 1) * gs;
  float scale[COLS];
#pragma unroll
  for (int c = 0; c < COLS; ++c) scale[c] = b_scales[(int64_t)group * size_n + n0 + c];
  float acc[M_TILE][COLS];
#pragma unroll
  for (int m = 0; m < M_TILE; ++m)
#pragma unroll
    for (int c = 0; c < COLS; ++c) acc[m][c] = 0.0f;
  for (int k = offset_k; k < end_k; k += PF) {
    uint32_t codes[PF];
#pragma unroll
    for (int j = 0; j < PF; ++j) {
      const int kk = k + j;
      if (COLS == 4) codes[j] = kk < end_k ? *reinterpret_cast<const uint32_t*>(b_q + (int64_t)kk * size_n + n0) : 0u;
      else if (COLS == 2) codes[j] = kk < end_k ? *reinterpret_cast<const uint16_t*>(b_q + (int64_t)kk * size_n + n0) : 0u;
      else codes[j] = kk < end_k ? b_q[(int64_t)kk * size_n + n0] : 0u;
    }
#pragma unroll
    for (int j = 0; j < PF; ++j) {
      const int kk = k + j;
      if (kk >= end_k) break;
      if (kk >= nextgroup) {  // same scale switch point as the original (groups are multiples of 8)
        ++group;
        nextgroup += gs;
#pragma unroll
        for (int c = 0; c < COLS; ++c) scale[c] = b_scales[(int64_t)group * size_n + n0 + c];
      }
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        const float weight = __half2float(__ushort_as_half(fp8_e4m3_to_fp16_bits((uint8_t)(codes[j] >> (8 * c))))) * scale[c];
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) acc[m][c] = fmaf(block_a[m][kk - offset_k], weight, acc[m][c]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    const int m_row = offset_m + m;
    if (m_row < size_m) {
#pragma unroll
      for (int c = 0; c < COLS; ++c) partials[((int64_t)split_k * size_m + m_row) * size_n + n0 + c] = acc[m][c];
    }
  }
}

template <int M_TILE, int COLS, int THREADS, int PF>
void launch(const at::Tensor& a, const at::Tensor& b, const at::Tensor& s, at::Tensor& p, int m, int n, int k, int gs,
            hipStream_t stream) {
  dim3 grid((n / COLS + THREADS - 1) / THREADS, (m + M_TILE - 1) / M_TILE, (k + BLOCK_K - 1) / BLOCK_K);
  hipLaunchKernelGGL((partials_kernel<M_TILE, COLS, THREADS, PF>), grid, dim3(THREADS), 0, stream,
                     reinterpret_cast<const __hip_bfloat16*>(a.data_ptr()), b.data_ptr<uint8_t>(), s.data_ptr<float>(),
                     p.data_ptr<float>(), m, n, k, gs);
}

// variant (cols/thread, threads, prefetch depth): 0 = 2/128/8, 1 = 2/128/32, 2 = 1/256/32, 3 = 1/256/64, 4 = 2/128/64, 5 = 1/64/32
void partials(torch::Tensor a, torch::Tensor b_q, torch::Tensor b_scales, torch::Tensor p, int64_t group_size, int64_t variant) {
  TORCH_CHECK(a.is_cuda() && a.scalar_type() == at::kBFloat16 && a.is_contiguous() && a.dim() == 2, "a bf16 [M,K]");
  TORCH_CHECK(b_q.scalar_type() == at::kByte && b_q.is_contiguous() && b_scales.scalar_type() == at::kFloat, "b_q u8, scales f32");
  TORCH_CHECK(p.scalar_type() == at::kFloat && p.is_contiguous() && p.dim() == 3, "partials f32 [S,M,N]");
  const int m = a.size(0), k = a.size(1), n = b_q.size(1);
  TORCH_CHECK(b_q.size(0) == k && n % 4 == 0 && k % 8 == 0 && p.size(0) == (k + BLOCK_K - 1) / BLOCK_K && p.size(1) == m &&
                  p.size(2) == n, "shapes");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(b_q.data_ptr()) & 3) == 0, "b_q 4-byte aligned");
  c10::cuda::CUDAGuard guard(a.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int gs = (int)group_size;
#define KP_M(MT)                                                            \
  if (variant == 0) launch<MT, 2, 128, 8>(a, b_q, b_scales, p, m, n, k, gs, stream); \
  else if (variant == 1) launch<MT, 2, 128, 32>(a, b_q, b_scales, p, m, n, k, gs, stream); \
  else if (variant == 2) launch<MT, 1, 256, 32>(a, b_q, b_scales, p, m, n, k, gs, stream); \
  else if (variant == 3) launch<MT, 1, 256, 64>(a, b_q, b_scales, p, m, n, k, gs, stream); \
  else if (variant == 4) launch<MT, 2, 128, 64>(a, b_q, b_scales, p, m, n, k, gs, stream); \
  else launch<MT, 1, 64, 32>(a, b_q, b_scales, p, m, n, k, gs, stream);
  if (m == 1) { KP_M(1) } else if (m <= 2) { KP_M(2) } else if (m <= 4) { KP_M(4) } else if (m <= 8) { KP_M(8) } else { KP_M(16) }
#undef KP_M
  TORCH_CHECK(hipGetLastError() == hipSuccess, "kp_dense launch failed");
}
}  // namespace kp_dense

TORCH_LIBRARY(kp_dense, m) {
  m.def("partials(Tensor a, Tensor b_q, Tensor b_scales, Tensor(a!) p, int group_size, int variant) -> ()");
}
TORCH_LIBRARY_IMPL(kp_dense, CUDA, m) { m.impl("partials", &kp_dense::partials); }
