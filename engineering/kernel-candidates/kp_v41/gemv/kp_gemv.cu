#include <cstdlib>
// kp_gemv: deterministic skinny GEMM y[M,N] = x[M,K] @ w[N,K]^T for small M (1..8), the decode case where rocBLAS's
// MT32x128 tiles run at ~20% of bandwidth on gfx1030 (V4.1 profile 2026-11-19).
// One wavefront (32 lanes on gfx10 wave32; also correct for wave64) per output column n. Each lane accumulates a fixed,
// strided subset of K in FP32 (FMA, ascending k within the lane), then a fixed butterfly __shfl_xor reduction. The order
// depends only on (K, warpSize), never on scheduling -> bitwise run-to-run deterministic. Output: FP32 accumulate,
// optional bias (FP32 add), then cast to the output dtype (RNE for bf16).
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/BFloat16.h>
#include <cuda_runtime.h>

namespace kp_gemv {

template <typename T> __device__ __forceinline__ float tof(T v) { return static_cast<float>(v); }

template <typename TX, typename TW, typename TO, int MMAX, int VEC>
__global__ void gemv_kernel(const TX* __restrict__ x, const TW* __restrict__ w, const float* __restrict__ bias,
                            TO* __restrict__ y, int M, int N, int K, long ldx, long ldw, long ldy) {
  const int lanes = warpSize;
  const int warp = threadIdx.x / lanes;
  const int lane = threadIdx.x % lanes;
  const int n = blockIdx.x * (blockDim.x / lanes) + warp;
  if (n >= N) return;
  float acc[MMAX];
  #pragma unroll
  for (int m = 0; m < MMAX; ++m) acc[m] = 0.0f;
  const TW* wr = w + (long)n * ldw;
  // lane owns k in [ (j*lanes + lane)*VEC, +VEC ) for j = 0.. ; ascending within the lane
  for (int base = lane * VEC; base < K; base += lanes * VEC) {
    float wv[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) wv[v] = (base + v < K) ? tof(wr[base + v]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) {
      if (m < M) {
        const TX* xr = x + (long)m * ldx;
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
          const float xv = (base + v < K) ? tof(xr[base + v]) : 0.0f;
          acc[m] = __fmaf_rn(xv, wv[v], acc[m]);
        }
      }
    }
  }
  #pragma unroll
  for (int m = 0; m < MMAX; ++m) {
    float s = acc[m];
    for (int off = lanes / 2; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, lanes));
    acc[m] = s;
  }
  if (lane == 0) {
    for (int m = 0; m < M; ++m) {
      float v = acc[m];
      if (bias) v = __fadd_rn(v, bias[n]);
      y[(long)m * ldy + n] = static_cast<TO>(v);
    }
  }
}

template <typename TX, typename TW, typename TO>
void launch(const torch::Tensor& x, const torch::Tensor& w, const float* bp, torch::Tensor& y, int M, int N, int K,
            dim3 grid, dim3 block, cudaStream_t stream) {
  if (M <= 8) {
    gemv_kernel<TX, TW, TO, 8, 8><<<grid, block, 0, stream>>>((const TX*)x.data_ptr(), (const TW*)w.data_ptr(), bp, (TO*)y.data_ptr(),
                                                              M, N, K, x.stride(0), w.stride(0), y.stride(0));
  } else {
    gemv_kernel<TX, TW, TO, 16, 8><<<grid, block, 0, stream>>>((const TX*)x.data_ptr(), (const TW*)w.data_ptr(), bp, (TO*)y.data_ptr(),
                                                               M, N, K, x.stride(0), w.stride(0), y.stride(0));
  }
}


// g4: bf16 fast path for M <= 8. Same per-output arithmetic and order as gemv_kernel<.., 8, 8> (lane owns k-chunks
// [lane*8 + j*256, +8), chunks ascending, v ascending, fmaf(x, w, acc), same butterfly, same bias add) -> bitwise identical,
// but each lane loads x once per chunk (16-byte vector loads) and reuses it for NR output rows, and loads w as 16-byte vectors.
__device__ __forceinline__ void bf8(const uint4 q, float o[8]) {
  const unsigned u[4] = {q.x, q.y, q.z, q.w};
  #pragma unroll
  for (int i = 0; i < 4; ++i) { o[2 * i] = __uint_as_float(u[i] << 16); o[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u); }
}

template <typename TO, int NR>
__global__ void gemv_v2_kernel(const c10::BFloat16* __restrict__ x, const c10::BFloat16* __restrict__ w, const float* __restrict__ bias,
                               TO* __restrict__ y, int M, int N, int K, long ldx, long ldw, long ldy) {
  constexpr int MMAX = 8;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int n0 = (blockIdx.x * (blockDim.x / 32) + warp) * NR;
  if (n0 >= N) return;
  float acc[NR][MMAX];
  #pragma unroll
  for (int r = 0; r < NR; ++r)
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) acc[r][m] = 0.0f;
  for (int base = lane * 8; base < K; base += 256) {
    float xv[MMAX][8];
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) {
      if (m < M) bf8(*reinterpret_cast<const uint4*>(x + (long)m * ldx + base), xv[m]);
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
      const int n = n0 + r;
      if (n < N) {
        float wv[8];
        bf8(*reinterpret_cast<const uint4*>(w + (long)n * ldw + base), wv);
        #pragma unroll
        for (int m = 0; m < MMAX; ++m) {
          if (m < M) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) acc[r][m] = __fmaf_rn(xv[m][v], wv[v], acc[r][m]);
          }
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < NR; ++r) {
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) {
      float s = acc[r][m];
      for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, 32));
      acc[r][m] = s;
    }
  }
  if (lane == 0) {
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
      const int n = n0 + r;
      if (n >= N) break;
      for (int m = 0; m < M; ++m) {
        float v = acc[r][m];
        if (bias) v = __fadd_rn(v, bias[n]);
        y[(long)m * ldy + n] = static_cast<TO>(v);
      }
    }
  }
}

// g5: split-K variant of gemv_v2 for skinny-N / long-K shapes (few warps -> latency bound). KS warps share NR output rows; warp
// ks owns k-chunks ks, ks+KS, ... (same lane layout inside a chunk), reduces with the v2 butterfly, then partials are summed in
// fixed ks order in LDS -> deterministic, but NOT bitwise equal to v2 (different summation grouping) -> opt-in (KP_GEMV_SPLITK=1).
template <typename TO, int NR, int KS>
__global__ void __launch_bounds__(256) gemv_v3_kernel(const c10::BFloat16* __restrict__ x, const c10::BFloat16* __restrict__ w, const float* __restrict__ bias,
                               TO* __restrict__ y, int M, int N, int K, long ldx, long ldw, long ldy) {
  constexpr int MMAX = 8, GROUPS = 8 / KS;
  __shared__ float part[GROUPS][KS][NR][MMAX];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int grp = warp / KS, ks = warp % KS;
  const int n0 = (blockIdx.x * GROUPS + grp) * NR;
  float acc[NR][MMAX];
  #pragma unroll
  for (int r = 0; r < NR; ++r)
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) acc[r][m] = 0.0f;
  if (n0 < N) {
    for (int base = (ks * 32 + lane) * 8; base < K; base += 256 * KS) {
      float xv[MMAX][8];
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) {
        if (m < M) bf8(*reinterpret_cast<const uint4*>(x + (long)m * ldx + base), xv[m]);
      }
      #pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n = n0 + r;
        if (n < N) {
          float wv[8];
          bf8(*reinterpret_cast<const uint4*>(w + (long)n * ldw + base), wv);
          #pragma unroll
          for (int m = 0; m < MMAX; ++m) {
            if (m < M) {
              #pragma unroll
              for (int v = 0; v < 8; ++v) acc[r][m] = __fmaf_rn(xv[m][v], wv[v], acc[r][m]);
            }
          }
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < NR; ++r)
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) {
      float s = acc[r][m];
      for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, 32));
      if (lane == 0) part[grp][ks][r][m] = s;
    }
  __syncthreads();
  if (ks == 0 && lane == 0 && n0 < N) {
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
      const int n = n0 + r;
      if (n >= N) break;
      for (int m = 0; m < M; ++m) {
        float v = part[grp][0][r][m];
        #pragma unroll
        for (int k2 = 1; k2 < KS; ++k2) v = __fadd_rn(v, part[grp][k2][r][m]);
        if (bias) v = __fadd_rn(v, bias[n]);
        y[(long)m * ldy + n] = static_cast<TO>(v);
      }
    }
  }
}

template <typename TO>
bool launch_v3(const torch::Tensor& x, const torch::Tensor& w, const float* bp, torch::Tensor& y, int M, int N, int K, cudaStream_t stream) {
  if (!std::getenv("KP_GEMV_SPLITK") || M > 8 || K % 8 || x.stride(0) % 8 || w.stride(0) % 8 || ((uintptr_t)x.data_ptr() & 15)
      || ((uintptr_t)w.data_ptr() & 15) || at::cuda::getCurrentDeviceProperties()->warpSize != 32)
    return false;
  int ks = 0;
  if (N <= 2048 && K >= 4096) ks = 4; else if (N <= 6144 && K >= 2048) ks = 2;
  if (!ks) return false;
  const int nr = 1, groups = 8 / ks;
  dim3 block(256), grid((N + groups * nr - 1) / (groups * nr));
  if (ks == 4) {
    gemv_v3_kernel<TO, 1, 4><<<grid, block, 0, stream>>>((const c10::BFloat16*)x.data_ptr(), (const c10::BFloat16*)w.data_ptr(), bp,
        (TO*)y.data_ptr(), M, N, K, x.stride(0), w.stride(0), y.stride(0));
  } else {
    gemv_v3_kernel<TO, 1, 2><<<grid, block, 0, stream>>>((const c10::BFloat16*)x.data_ptr(), (const c10::BFloat16*)w.data_ptr(), bp,
        (TO*)y.data_ptr(), M, N, K, x.stride(0), w.stride(0), y.stride(0));
  }
  return true;
}

template <typename TO>
bool launch_v2(const torch::Tensor& x, const torch::Tensor& w, const float* bp, torch::Tensor& y, int M, int N, int K, cudaStream_t stream) {
  if (M > 8 || K % 8 || x.stride(0) % 8 || w.stride(0) % 8 || ((uintptr_t)x.data_ptr() & 15) || ((uintptr_t)w.data_ptr() & 15)
      || at::cuda::getCurrentDeviceProperties()->warpSize != 32 || std::getenv("KP_GEMV_V1"))
    return false;
  const int nr = N >= 32 * 144 ? 4 : (N >= 16 * 144 ? 2 : 1);
  dim3 block(256), grid((N + 8 * nr - 1) / (8 * nr));
#define V2(NRV) gemv_v2_kernel<TO, NRV><<<grid, block, 0, stream>>>((const c10::BFloat16*)x.data_ptr(), (const c10::BFloat16*)w.data_ptr(), bp, \
        (TO*)y.data_ptr(), M, N, K, x.stride(0), w.stride(0), y.stride(0))
  if (nr == 4) V2(4); else if (nr == 2) V2(2); else V2(1);
#undef V2
  return true;
}

torch::Tensor gemv(torch::Tensor x, torch::Tensor w, std::optional<torch::Tensor> bias, int64_t out_dtype_code) {
  // out_dtype_code: 0 = same as x, 1 = float32
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device() == w.device(), "kp_gemv: same CUDA device");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "kp_gemv: x[M,K], w[N,K]");
  TORCH_CHECK(x.stride(1) == 1 && w.stride(1) == 1, "kp_gemv: inner dim contiguous");
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 16, "kp_gemv: 1..16 rows");
  const int M = x.size(0), N = w.size(0), K = x.size(1);
  c10::cuda::CUDAGuard g(x.device());
  auto odt = out_dtype_code == 1 ? torch::kFloat : x.scalar_type();
  auto y = torch::empty({M, N}, x.options().dtype(odt));
  const float* bp = nullptr;
  torch::Tensor bf;
  if (bias.has_value() && bias->defined()) { bf = bias->to(torch::kFloat).contiguous(); bp = bf.data_ptr<float>(); }
  int ws = at::cuda::getCurrentDeviceProperties()->warpSize;
  const int warps = 8;
  dim3 block(warps * ws), grid((N + warps - 1) / warps);
  auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH(TX, TW, TO) launch<TX, TW, TO>(x, w, bp, y, M, N, K, grid, block, stream)
  if (x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16) {
    bool done = odt == torch::kFloat ? launch_v3<float>(x, w, bp, y, M, N, K, stream) : launch_v3<c10::BFloat16>(x, w, bp, y, M, N, K, stream);
    if (!done) done = odt == torch::kFloat ? launch_v2<float>(x, w, bp, y, M, N, K, stream) : launch_v2<c10::BFloat16>(x, w, bp, y, M, N, K, stream);
    if (!done) { if (odt == torch::kFloat) LAUNCH(c10::BFloat16, c10::BFloat16, float); else LAUNCH(c10::BFloat16, c10::BFloat16, c10::BFloat16); }
  } else if (x.scalar_type() == torch::kFloat && w.scalar_type() == torch::kFloat) {
    LAUNCH(float, float, float);
  } else if (x.scalar_type() == torch::kFloat && w.scalar_type() == torch::kBFloat16) {
    LAUNCH(float, c10::BFloat16, float);
  } else {
    TORCH_CHECK(false, "kp_gemv: unsupported dtypes");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
}  // namespace kp_gemv

TORCH_LIBRARY(kp_gemv, m) { m.def("gemv(Tensor x, Tensor w, Tensor? bias, int out_dtype_code) -> Tensor"); }
TORCH_LIBRARY_IMPL(kp_gemv, CUDA, m) { m.impl("gemv", &kp_gemv::gemv); }
