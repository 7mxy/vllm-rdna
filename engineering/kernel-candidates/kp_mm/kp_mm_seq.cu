// Exact replacement for the production BF16-out lm_head GEMM F.linear(x[M,4096] bf16, w[N,4096] bf16) -> bf16 on gfx1030.
// Measured rocBLAS/Tensile kernel (MT32x128x16 GSU1 SU32 SUS256): ONE fp32 accumulator per output, K visited ascending and
// circular from start = 128 * ((n / 32) % 32), then round-to-nearest-even to BF16. Every bf16*bf16 product is exact in fp32,
// so fma == mul+add here. Solved + validated on CPU (solve_bf16_order_cpu.py / validate_bf16_order_cpu.py).
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

namespace kp_mm_seq {
constexpr int K = 4096;

__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float(((uint32_t)v) << 16); }
__device__ __forceinline__ uint16_t to_bf16_rne(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);  // quiet NaN
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

// variant 0: one thread per output column, all M rows; direct 16-byte loads of its own W row.
template <int M>
__global__ void __launch_bounds__(256) seq_v0(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, uint16_t* __restrict__ out, int n) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= n) return;
  const int start = 128 * ((col >> 5) & 31);
  const uint4* row = reinterpret_cast<const uint4*>(w + (size_t)col * K);
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
  for (int step = 0; step < K; step += 8) {
    const int k = (start + step) & (K - 1);
    uint4 v = __ldg(row + (k >> 3));
    uint16_t wv[8] = {(uint16_t)(v.x & 0xffff), (uint16_t)(v.x >> 16), (uint16_t)(v.y & 0xffff), (uint16_t)(v.y >> 16),
                      (uint16_t)(v.z & 0xffff), (uint16_t)(v.z >> 16), (uint16_t)(v.w & 0xffff), (uint16_t)(v.w >> 16)};
#pragma unroll
    for (int m = 0; m < M; ++m) {
      uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K + k));
      uint16_t xs[8] = {(uint16_t)(xv.x & 0xffff), (uint16_t)(xv.x >> 16), (uint16_t)(xv.y & 0xffff), (uint16_t)(xv.y >> 16),
                        (uint16_t)(xv.z & 0xffff), (uint16_t)(xv.z >> 16), (uint16_t)(xv.w & 0xffff), (uint16_t)(xv.w >> 16)};
      float a = acc[m];
#pragma unroll
      for (int j = 0; j < 8; ++j) a = __fmaf_rn(bf(xs[j]), bf(wv[j]), a);
      acc[m] = a;
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) out[(size_t)m * n + col] = to_bf16_rne(acc[m]);
}

// variant 1: like v0 but W streamed through LDS in coalesced [256 cols x 64 k] chunks (padded rows).
template <int M>
__global__ void __launch_bounds__(256) seq_v1(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, uint16_t* __restrict__ out, int n) {
  constexpr int CK = 64, PAD = 8;
  __shared__ uint16_t tile[256][CK + PAD];
  const int col0 = blockIdx.x * 256;
  const int col = col0 + threadIdx.x;
  const int start = 128 * ((col >> 5) & 31);  // varies per wave (32 columns), uniform inside a wave
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
  for (int step = 0; step < K; step += CK) {
    // each wave loads its own 32 rows at its own k range: 32 rows x 64 k = 256 x 16B; 32 lanes -> 8 each
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wk = (128 * (((col0 + wave * 32) >> 5) & 31) + step) & (K - 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int idx = lane + 32 * i;  // 0..255
      int r = idx >> 3, seg = idx & 7;
      int gc = col0 + wave * 32 + r;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gc < n) v = __ldg(reinterpret_cast<const uint4*>(w + (size_t)gc * K + wk) + seg);
      *reinterpret_cast<uint4*>(&tile[wave * 32 + r][seg * 8]) = v;
    }
    __syncthreads();
    const int k0 = (start + step) & (K - 1);
#pragma unroll
    for (int j8 = 0; j8 < CK; j8 += 8) {
      uint4 v = *reinterpret_cast<const uint4*>(&tile[threadIdx.x][j8]);
      uint16_t wv[8] = {(uint16_t)(v.x & 0xffff), (uint16_t)(v.x >> 16), (uint16_t)(v.y & 0xffff), (uint16_t)(v.y >> 16),
                        (uint16_t)(v.z & 0xffff), (uint16_t)(v.z >> 16), (uint16_t)(v.w & 0xffff), (uint16_t)(v.w >> 16)};
#pragma unroll
      for (int m = 0; m < M; ++m) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K + k0 + j8));
        uint16_t xs[8] = {(uint16_t)(xv.x & 0xffff), (uint16_t)(xv.x >> 16), (uint16_t)(xv.y & 0xffff), (uint16_t)(xv.y >> 16),
                          (uint16_t)(xv.z & 0xffff), (uint16_t)(xv.z >> 16), (uint16_t)(xv.w & 0xffff), (uint16_t)(xv.w >> 16)};
        float a = acc[m];
#pragma unroll
        for (int j = 0; j < 8; ++j) a = __fmaf_rn(bf(xs[j]), bf(wv[j]), a);
        acc[m] = a;
      }
    }
    __syncthreads();
  }
  if (col < n) {
#pragma unroll
    for (int m = 0; m < M; ++m) out[(size_t)m * n + col] = to_bf16_rne(acc[m]);
  }
}



torch::Tensor mm(torch::Tensor x, torch::Tensor w, int64_t variant) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "bf16 cuda");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == K && w.size(1) == K, "K must be 4096");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "contiguous");
  const int m = x.size(0), n = w.size(0);
  TORCH_CHECK(m >= 1 && m <= 16 && n >= 1, "1 <= M <= 16");
  c10::cuda::CUDAGuard guard(x.device());
  auto out = torch::empty({m, n}, x.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto xp = reinterpret_cast<const uint16_t*>(x.data_ptr()); auto wp = reinterpret_cast<const uint16_t*>(w.data_ptr());
  auto op = reinterpret_cast<uint16_t*>(out.data_ptr());
  dim3 grid((n + 255) / 256), block(256);
#define KP_CASE(MM) case MM: if (variant == 1) hipLaunchKernelGGL(seq_v1<MM>, grid, block, 0, stream, xp, wp, op, n); \
                            else hipLaunchKernelGGL(seq_v0<MM>, grid, block, 0, stream, xp, wp, op, n); break;
  switch (m) { KP_CASE(1) KP_CASE(2) KP_CASE(3) KP_CASE(4) KP_CASE(5) KP_CASE(6) KP_CASE(7) KP_CASE(8)
    KP_CASE(9) KP_CASE(10) KP_CASE(11) KP_CASE(12) KP_CASE(13) KP_CASE(14) KP_CASE(15) KP_CASE(16) }
#undef KP_CASE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
}  // namespace kp_mm_seq

TORCH_LIBRARY(kp_mm_seq, lib) { lib.def("mm(Tensor x, Tensor w, int variant) -> Tensor"); }
TORCH_LIBRARY_IMPL(kp_mm_seq, CUDA, lib) { lib.impl("mm", &kp_mm_seq::mm); }
