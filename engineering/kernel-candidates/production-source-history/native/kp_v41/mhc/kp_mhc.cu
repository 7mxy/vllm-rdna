#include <cstdlib>
// kp_mhc: fused DeepSeek-V4.1 delayed mHC pre (mhc_pre_delayed_torch semantics) in ONE kernel per call.
// The torch reference launches ~100 tiny kernels per call (20 Sinkhorn iterations x 4 ops ...), x2 per layer x 40 layers:
// ~8K launches per decode step on V620 (CPU launch-bound, ranks drift, TP reduces wait). One block per token row:
//   mixes = (x @ fn^T) * rsqrt(mean(x^2) + rms_eps)            x = residual.flatten(1) (fp32), fn [24, H*hc] fp32
//   pre   = sigmoid(mixes[:hc]*s0 + b[:hc]) + pre_eps
//   post  = sigmoid(mixes[hc:2hc]*s1 + b[hc:2hc]) * post_mult
//   comb  = softmax(mixes[2hc:]*s2 + b[2hc:], -1) + sk_eps ; comb /= colsum + sk_eps ; (repeat-1)x {rowsum, colsum}
//   layer_input = sum_k pre_mix[k] * residual[k, :]  (fp32, k ascending) -> residual dtype   (or residual[:,0] if no pre_mix)
// Fixed per-thread strided accumulation + fixed tree reduction -> deterministic. Not bit-equal to torch (different
// reduction order for the GEMV and mean); same formula order for everything elementwise.
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/BFloat16.h>
#include <cuda_runtime.h>

namespace kp_mhc {
constexpr int HC = 4;
constexpr int NM = 2 * HC + HC * HC;  // 24
constexpr int THREADS = 256;

template <typename TR>
__global__ void mhc_pre_delayed_kernel(const TR* __restrict__ residual, const float* __restrict__ fn,
                                       const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
                                       const float* __restrict__ pre_mix, float rms_eps, float pre_eps, float sk_eps,
                                       float post_mult, int repeat, int H, float* __restrict__ post_out,
                                       float* __restrict__ comb_out, TR* __restrict__ li_out, float* __restrict__ pre_out) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int K = HC * H;
  const TR* xr = residual + (long)t * K;
  float acc[NM];
  #pragma unroll
  for (int j = 0; j < NM; ++j) acc[j] = 0.0f;
  float sq = 0.0f;
  for (int k = tid; k < K; k += THREADS) {
    const float xv = static_cast<float>(xr[k]);
    sq = __fmaf_rn(xv, xv, sq);
    #pragma unroll
    for (int j = 0; j < NM; ++j) acc[j] = __fmaf_rn(xv, fn[(long)j * K + k], acc[j]);
  }
  __shared__ float red[NM + 1][THREADS];
  #pragma unroll
  for (int j = 0; j < NM; ++j) red[j][tid] = acc[j];
  red[NM][tid] = sq;
  __syncthreads();
  for (int s = THREADS / 2; s > 0; s >>= 1) {
    if (tid < s) {
      #pragma unroll
      for (int j = 0; j <= NM; ++j) red[j][tid] = __fadd_rn(red[j][tid], red[j][tid + s]);
    }
    __syncthreads();
  }
  __shared__ float pre_s[HC];
  if (tid == 0) {
    const float rs = rsqrtf(__fadd_rn(red[NM][0] / (float)K, rms_eps));
    float mixes[NM];
    for (int j = 0; j < NM; ++j) mixes[j] = red[j][0] * rs;
    for (int i = 0; i < HC; ++i) {
      const float p = 1.0f / (1.0f + expf(-(mixes[i] * hc_scale[0] + hc_base[i]))) + pre_eps;
      pre_out[t * HC + i] = p;
      const float q = 1.0f / (1.0f + expf(-(mixes[HC + i] * hc_scale[1] + hc_base[HC + i]))) * post_mult;
      post_out[t * HC + i] = q;
    }
    float c[HC][HC];
    for (int i = 0; i < HC; ++i) {
      float mx = -INFINITY;
      for (int j = 0; j < HC; ++j) { c[i][j] = mixes[2 * HC + i * HC + j] * hc_scale[2] + hc_base[2 * HC + i * HC + j]; mx = fmaxf(mx, c[i][j]); }
      float s = 0.0f;
      for (int j = 0; j < HC; ++j) { c[i][j] = expf(c[i][j] - mx); s += c[i][j]; }
      for (int j = 0; j < HC; ++j) c[i][j] = c[i][j] / s + sk_eps;
    }
    // comb / (comb.sum(dim=-2) + eps): column sums
    for (int j = 0; j < HC; ++j) { float s = 0.0f; for (int i = 0; i < HC; ++i) s += c[i][j]; for (int i = 0; i < HC; ++i) c[i][j] = c[i][j] / (s + sk_eps); }
    for (int r = 0; r < repeat - 1; ++r) {
      for (int i = 0; i < HC; ++i) { float s = 0.0f; for (int j = 0; j < HC; ++j) s += c[i][j]; for (int j = 0; j < HC; ++j) c[i][j] = c[i][j] / (s + sk_eps); }
      for (int j = 0; j < HC; ++j) { float s = 0.0f; for (int i = 0; i < HC; ++i) s += c[i][j]; for (int i = 0; i < HC; ++i) c[i][j] = c[i][j] / (s + sk_eps); }
    }
    for (int i = 0; i < HC; ++i) for (int j = 0; j < HC; ++j) comb_out[(t * HC + i) * HC + j] = c[i][j];
    for (int i = 0; i < HC; ++i) pre_s[i] = pre_mix ? pre_mix[t * HC + i] : 0.0f;
  }
  __syncthreads();
  for (int h = tid; h < H; h += THREADS) {
    if (pre_mix) {
      float v = 0.0f;
      for (int i = 0; i < HC; ++i) v = __fadd_rn(v, pre_s[i] * static_cast<float>(xr[i * H + h]));
      li_out[(long)t * H + h] = static_cast<TR>(v);
    } else {
      li_out[(long)t * H + h] = xr[h];
    }
  }
}

// ---- m2: small-T (decode) variant, bitwise identical to mhc_pre_delayed_kernel ----
// Phase A: thread (vt, j) with vt in [0,256) the ORIGINAL per-thread stride stream (k = vt, vt+256, ...) and j in [0,NM] (NM = sq)
// accumulates, for every row t < T, exactly the same sequential fmaf chain as thread vt of the original kernel did, but reads
// fn[j][k] once for all rows. Partials go to part[t][j][vt]. Phase B: one block per row loads part into the same shared array
// and runs the original tree reduction + epilogue (identical pairing/order) -> identical bits.
constexpr int MAXT = 16;
template <typename TR>
__global__ void __launch_bounds__(256) mhc_partial_kernel(const TR* __restrict__ residual, const float* __restrict__ fn, int T, int H,
                                                          float* __restrict__ part) {
  const int K = HC * H;
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;      // over (NM+1) x THREADS
  if (gid >= (NM + 1) * THREADS) return;
  const int j = gid / THREADS, vt = gid % THREADS;
  float acc[MAXT];
  #pragma unroll
  for (int t = 0; t < MAXT; ++t) acc[t] = 0.0f;
  for (int k = vt; k < K; k += THREADS) {
    const float w = (j < NM) ? fn[(long)j * K + k] : 0.0f;
    #pragma unroll
    for (int t = 0; t < MAXT; ++t) {
      if (t < T) {
        const float xv = static_cast<float>(residual[(long)t * K + k]);
        acc[t] = (j < NM) ? __fmaf_rn(xv, w, acc[t]) : __fmaf_rn(xv, xv, acc[t]);
      }
    }
  }
  for (int t = 0; t < T; ++t) part[((long)t * (NM + 1) + j) * THREADS + vt] = acc[t];
}

template <typename TR>
__global__ void mhc_finish_kernel(const TR* __restrict__ residual, const float* __restrict__ part,
                                  const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
                                  const float* __restrict__ pre_mix, float rms_eps, float pre_eps, float sk_eps,
                                  float post_mult, int repeat, int H, float* __restrict__ post_out,
                                  float* __restrict__ comb_out, TR* __restrict__ li_out, float* __restrict__ pre_out) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int K = HC * H;
  const TR* xr = residual + (long)t * K;
  __shared__ float red[NM + 1][THREADS];
  #pragma unroll
  for (int j = 0; j <= NM; ++j) red[j][tid] = part[((long)t * (NM + 1) + j) * THREADS + tid];
  __syncthreads();
  for (int s = THREADS / 2; s > 0; s >>= 1) {
    if (tid < s) {
      #pragma unroll
      for (int j = 0; j <= NM; ++j) red[j][tid] = __fadd_rn(red[j][tid], red[j][tid + s]);
    }
    __syncthreads();
  }
  __shared__ float pre_s[HC];
  if (tid == 0) {
    const float rs = rsqrtf(__fadd_rn(red[NM][0] / (float)K, rms_eps));
    float mixes[NM];
    for (int j = 0; j < NM; ++j) mixes[j] = red[j][0] * rs;
    for (int i = 0; i < HC; ++i) {
      const float p = 1.0f / (1.0f + expf(-(mixes[i] * hc_scale[0] + hc_base[i]))) + pre_eps;
      pre_out[t * HC + i] = p;
      const float q = 1.0f / (1.0f + expf(-(mixes[HC + i] * hc_scale[1] + hc_base[HC + i]))) * post_mult;
      post_out[t * HC + i] = q;
    }
    float c[HC][HC];
    for (int i = 0; i < HC; ++i) {
      float mx = -INFINITY;
      for (int j = 0; j < HC; ++j) { c[i][j] = mixes[2 * HC + i * HC + j] * hc_scale[2] + hc_base[2 * HC + i * HC + j]; mx = fmaxf(mx, c[i][j]); }
      float s = 0.0f;
      for (int j = 0; j < HC; ++j) { c[i][j] = expf(c[i][j] - mx); s += c[i][j]; }
      for (int j = 0; j < HC; ++j) c[i][j] = c[i][j] / s + sk_eps;
    }
    // comb / (comb.sum(dim=-2) + eps): column sums
    for (int j = 0; j < HC; ++j) { float s = 0.0f; for (int i = 0; i < HC; ++i) s += c[i][j]; for (int i = 0; i < HC; ++i) c[i][j] = c[i][j] / (s + sk_eps); }
    for (int r = 0; r < repeat - 1; ++r) {
      for (int i = 0; i < HC; ++i) { float s = 0.0f; for (int j = 0; j < HC; ++j) s += c[i][j]; for (int j = 0; j < HC; ++j) c[i][j] = c[i][j] / (s + sk_eps); }
      for (int j = 0; j < HC; ++j) { float s = 0.0f; for (int i = 0; i < HC; ++i) s += c[i][j]; for (int i = 0; i < HC; ++i) c[i][j] = c[i][j] / (s + sk_eps); }
    }
    for (int i = 0; i < HC; ++i) for (int j = 0; j < HC; ++j) comb_out[(t * HC + i) * HC + j] = c[i][j];
    for (int i = 0; i < HC; ++i) pre_s[i] = pre_mix ? pre_mix[t * HC + i] : 0.0f;
  }
  __syncthreads();
  for (int h = tid; h < H; h += THREADS) {
    if (pre_mix) {
      float v = 0.0f;
      for (int i = 0; i < HC; ++i) v = __fadd_rn(v, pre_s[i] * static_cast<float>(xr[i * H + h]));
      li_out[(long)t * H + h] = static_cast<TR>(v);
    } else {
      li_out[(long)t * H + h] = xr[h];
    }
  }

}

// ---- m3 (2026-12-11): latency-hidden variants, bitwise identical to mhc_pre_delayed_kernel ----
// FT48 trace: mhc_pre_delayed_kernel = ~70 us x 2 per layer at c1 (T=4): 4 blocks, each thread runs 80 dependent
// iterations that each wait one memory latency (loads are not hoisted across iterations). Same per-thread fmaf chains:
//  A (KP_MHC_UNROLL=1): the original one-block-per-row kernel with loads for UNR iterations issued before their fmas.
//  B (KP_MHC_SPLIT3=1, T <= 8): m2's (vt, j) phase A with 64-thread blocks (100 blocks) and the same load batching,
//    then m2's mhc_finish_kernel (original reduction tree + epilogue).
constexpr int UNR = 8;
template <typename TR>
__global__ void __launch_bounds__(256) mhc_pre_unroll_kernel(const TR* __restrict__ residual, const float* __restrict__ fn,
                                       const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
                                       const float* __restrict__ pre_mix, float rms_eps, float pre_eps, float sk_eps,
                                       float post_mult, int repeat, int H, float* __restrict__ post_out,
                                       float* __restrict__ comb_out, TR* __restrict__ li_out, float* __restrict__ pre_out) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int K = HC * H;
  const TR* xr = residual + (long)t * K;
  float acc[NM];
  #pragma unroll
  for (int j = 0; j < NM; ++j) acc[j] = 0.0f;
  float sq = 0.0f;
  const int nk = (K - tid + THREADS - 1) / THREADS;
  for (int b = 0; b < nk; b += 4) {
    float xv[4]; float w[4][NM];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = tid + (b + u) * THREADS;
      const bool ok = (b + u) < nk;
      xv[u] = ok ? static_cast<float>(xr[k]) : 0.0f;
      #pragma unroll
      for (int j = 0; j < NM; ++j) w[u][j] = ok ? fn[(long)j * K + k] : 0.0f;
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      if ((b + u) < nk) {
        sq = __fmaf_rn(xv[u], xv[u], sq);
        #pragma unroll
        for (int j = 0; j < NM; ++j) acc[j] = __fmaf_rn(xv[u], w[u][j], acc[j]);
      }
    }
  }
  __shared__ float red[NM + 1][THREADS];
  #pragma unroll
  for (int j = 0; j < NM; ++j) red[j][tid] = acc[j];
  red[NM][tid] = sq;
  __syncthreads();
  for (int s = THREADS / 2; s > 0; s >>= 1) {
    if (tid < s) {
      #pragma unroll
      for (int j = 0; j <= NM; ++j) red[j][tid] = __fadd_rn(red[j][tid], red[j][tid + s]);
    }
    __syncthreads();
  }
  __shared__ float pre_s[HC];
  if (tid == 0) {
    const float rs = rsqrtf(__fadd_rn(red[NM][0] / (float)K, rms_eps));
    float mixes[NM];
    for (int j = 0; j < NM; ++j) mixes[j] = red[j][0] * rs;
    for (int i = 0; i < HC; ++i) {
      const float p = 1.0f / (1.0f + expf(-(mixes[i] * hc_scale[0] + hc_base[i]))) + pre_eps;
      pre_out[t * HC + i] = p;
      const float q = 1.0f / (1.0f + expf(-(mixes[HC + i] * hc_scale[1] + hc_base[HC + i]))) * post_mult;
      post_out[t * HC + i] = q;
    }
    float c[HC][HC];
    for (int i = 0; i < HC; ++i) {
      float mx = -INFINITY;
      for (int j = 0; j < HC; ++j) { c[i][j] = mixes[2 * HC + i * HC + j] * hc_scale[2] + hc_base[2 * HC + i * HC + j]; mx = fmaxf(mx, c[i][j]); }
      float s = 0.0f;
      for (int j = 0; j < HC; ++j) { c[i][j] = expf(c[i][j] - mx); s += c[i][j]; }
      for (int j = 0; j < HC; ++j) c[i][j] = c[i][j] / s + sk_eps;
    }
    for (int j = 0; j < HC; ++j) { float s = 0.0f; for (int i = 0; i < HC; ++i) s += c[i][j]; for (int i = 0; i < HC; ++i) c[i][j] = c[i][j] / (s + sk_eps); }
    for (int r = 0; r < repeat - 1; ++r) {
      for (int i = 0; i < HC; ++i) { float s = 0.0f; for (int j = 0; j < HC; ++j) s += c[i][j]; for (int j = 0; j < HC; ++j) c[i][j] = c[i][j] / (s + sk_eps); }
      for (int j = 0; j < HC; ++j) { float s = 0.0f; for (int i = 0; i < HC; ++i) s += c[i][j]; for (int i = 0; i < HC; ++i) c[i][j] = c[i][j] / (s + sk_eps); }
    }
    for (int i = 0; i < HC; ++i) for (int j = 0; j < HC; ++j) comb_out[(t * HC + i) * HC + j] = c[i][j];
    for (int i = 0; i < HC; ++i) pre_s[i] = pre_mix ? pre_mix[t * HC + i] : 0.0f;
  }
  __syncthreads();
  for (int h = tid; h < H; h += THREADS) {
    if (pre_mix) {
      float v = 0.0f;
      for (int i = 0; i < HC; ++i) v = __fadd_rn(v, pre_s[i] * static_cast<float>(xr[i * H + h]));
      li_out[(long)t * H + h] = static_cast<TR>(v);
    } else {
      li_out[(long)t * H + h] = xr[h];
    }
  }
}

constexpr int MAXT3 = 8;
template <typename TR>
__global__ void __launch_bounds__(64) mhc_partial3_kernel(const TR* __restrict__ residual, const float* __restrict__ fn, int T, int H,
                                                          float* __restrict__ part) {
  const int K = HC * H;
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;      // over (NM+1) x THREADS
  if (gid >= (NM + 1) * THREADS) return;
  const int j = gid / THREADS, vt = gid % THREADS;
  float acc[MAXT3];
  #pragma unroll
  for (int t = 0; t < MAXT3; ++t) acc[t] = 0.0f;
  const int nk = (K - vt + THREADS - 1) / THREADS;
  for (int b = 0; b < nk; b += UNR) {
    float w[UNR]; float xv[UNR][MAXT3];
    #pragma unroll
    for (int u = 0; u < UNR; ++u) {
      const int k = vt + (b + u) * THREADS;
      const bool ok = (b + u) < nk;
      w[u] = (ok && j < NM) ? fn[(long)j * K + k] : 0.0f;
      #pragma unroll
      for (int t = 0; t < MAXT3; ++t) xv[u][t] = (ok && t < T) ? static_cast<float>(residual[(long)t * K + k]) : 0.0f;
    }
    #pragma unroll
    for (int u = 0; u < UNR; ++u) {
      if ((b + u) < nk) {
        #pragma unroll
        for (int t = 0; t < MAXT3; ++t)
          if (t < T) acc[t] = (j < NM) ? __fmaf_rn(xv[u][t], w[u], acc[t]) : __fmaf_rn(xv[u][t], xv[u][t], acc[t]);
      }
    }
  }
  for (int t = 0; t < T; ++t) part[((long)t * (NM + 1) + j) * THREADS + vt] = acc[t];
}

// ---- m4 (2026-12-11, G15): one thread per (row t, mix j, original stride stream vt): (NM+1)*256*T threads, each the
// original sequential fmaf chain over k = vt, vt+256, ... with its loads issued UNR4 at a time (G14: m1/m3 are flat ~47 us
// in T = per-block bound; split3 starved for waves). Finish: original tree; the serial tid-0 epilogue becomes per-row /
// per-column threads with the same expressions in the same order (sigmoid/softmax per element, Sinkhorn passes separated
// by barriers). Bitwise vs m1 is checked by bench_mhc4.py before any arm.
constexpr int UNR4 = 16;
template <typename TR>
__global__ void __launch_bounds__(256) mhc_partial4_kernel(const TR* __restrict__ residual, const float* __restrict__ fn, int T, int H,
                                                           float* __restrict__ part) {
  const int K = HC * H;
  const long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;      // over T x (NM+1) x THREADS
  if (gid >= (long)T * (NM + 1) * THREADS) return;
  const int t = gid / ((NM + 1) * THREADS);
  const int rem = gid % ((NM + 1) * THREADS);
  const int j = rem / THREADS, vt = rem % THREADS;
  const TR* xr = residual + (long)t * K;
  const float* fr = fn + (long)(j < NM ? j : 0) * K;
  float acc = 0.0f;
  const int nk = (K - vt + THREADS - 1) / THREADS;
  for (int b = 0; b < nk; b += UNR4) {
    float xv[UNR4], w[UNR4];
    #pragma unroll
    for (int u = 0; u < UNR4; ++u) {
      const int k = vt + (b + u) * THREADS;
      const bool ok = (b + u) < nk;
      xv[u] = ok ? static_cast<float>(xr[k]) : 0.0f;
      w[u] = (ok && j < NM) ? fr[k] : 0.0f;
    }
    #pragma unroll
    for (int u = 0; u < UNR4; ++u)
      if ((b + u) < nk) acc = (j < NM) ? __fmaf_rn(xv[u], w[u], acc) : __fmaf_rn(xv[u], xv[u], acc);
  }
  part[((long)t * (NM + 1) + j) * THREADS + vt] = acc;
}

template <typename TR>
__global__ void mhc_finish4_kernel(const TR* __restrict__ residual, const float* __restrict__ part,
                                   const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
                                   const float* __restrict__ pre_mix, float rms_eps, float pre_eps, float sk_eps,
                                   float post_mult, int repeat, int H, float* __restrict__ post_out,
                                   float* __restrict__ comb_out, TR* __restrict__ li_out, float* __restrict__ pre_out) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int K = HC * H;
  const TR* xr = residual + (long)t * K;
  __shared__ float red[NM + 1][THREADS];
  #pragma unroll
  for (int j = 0; j <= NM; ++j) red[j][tid] = part[((long)t * (NM + 1) + j) * THREADS + tid];
  __syncthreads();
  for (int s = THREADS / 2; s > 0; s >>= 1) {
    if (tid < s) {
      #pragma unroll
      for (int j = 0; j <= NM; ++j) red[j][tid] = __fadd_rn(red[j][tid], red[j][tid + s]);
    }
    __syncthreads();
  }
  __shared__ float mixes[NM];
  __shared__ float c[HC][HC];
  __shared__ float pre_s[HC];
  const float rs = rsqrtf(__fadd_rn(red[NM][0] / (float)K, rms_eps));
  if (tid < NM) mixes[tid] = red[tid][0] * rs;
  __syncthreads();
  if (tid < HC) {
    const int i = tid;
    const float p = 1.0f / (1.0f + expf(-(mixes[i] * hc_scale[0] + hc_base[i]))) + pre_eps;
    pre_out[t * HC + i] = p;
    const float q = 1.0f / (1.0f + expf(-(mixes[HC + i] * hc_scale[1] + hc_base[HC + i]))) * post_mult;
    post_out[t * HC + i] = q;
    // softmax row i (same statement sequence as m1)
    float r[HC];
    float mx = -INFINITY;
    for (int j = 0; j < HC; ++j) { r[j] = mixes[2 * HC + i * HC + j] * hc_scale[2] + hc_base[2 * HC + i * HC + j]; mx = fmaxf(mx, r[j]); }
    float s = 0.0f;
    for (int j = 0; j < HC; ++j) { r[j] = expf(r[j] - mx); s += r[j]; }
    for (int j = 0; j < HC; ++j) c[i][j] = r[j] / s + sk_eps;
    pre_s[i] = pre_mix ? pre_mix[t * HC + i] : 0.0f;
  }
  __syncthreads();
  if (tid < HC) { const int j = tid; float s = 0.0f; for (int i = 0; i < HC; ++i) s += c[i][j]; for (int i = 0; i < HC; ++i) c[i][j] = c[i][j] / (s + sk_eps); }
  __syncthreads();
  for (int rr = 0; rr < repeat - 1; ++rr) {
    if (tid < HC) { const int i = tid; float s = 0.0f; for (int j = 0; j < HC; ++j) s += c[i][j]; for (int j = 0; j < HC; ++j) c[i][j] = c[i][j] / (s + sk_eps); }
    __syncthreads();
    if (tid < HC) { const int j = tid; float s = 0.0f; for (int i = 0; i < HC; ++i) s += c[i][j]; for (int i = 0; i < HC; ++i) c[i][j] = c[i][j] / (s + sk_eps); }
    __syncthreads();
  }
  if (tid < HC * HC) comb_out[t * HC * HC + tid] = c[tid / HC][tid % HC];
  for (int h = tid; h < H; h += THREADS) {
    if (pre_mix) {
      float v = 0.0f;
      for (int i = 0; i < HC; ++i) v = __fadd_rn(v, pre_s[i] * static_cast<float>(xr[i * H + h]));
      li_out[(long)t * H + h] = static_cast<TR>(v);
    } else {
      li_out[(long)t * H + h] = xr[h];
    }
  }
}

std::vector<torch::Tensor> mhc_pre_delayed(torch::Tensor residual, torch::Tensor fn, torch::Tensor hc_scale, torch::Tensor hc_base,
                                           double rms_eps, double pre_eps, double sk_eps, double post_mult, int64_t repeat,
                                           std::optional<torch::Tensor> pre_mix) {
  TORCH_CHECK(residual.is_cuda() && residual.dim() == 3 && residual.size(1) == HC && residual.is_contiguous(), "kp_mhc: residual [T,4,H] contiguous");
  TORCH_CHECK(fn.scalar_type() == torch::kFloat && fn.is_contiguous() && fn.size(0) == NM && fn.size(1) == HC * residual.size(2), "kp_mhc: fn [24, 4H] fp32");
  const int T = residual.size(0), H = residual.size(2);
  c10::cuda::CUDAGuard g(residual.device());
  auto f32 = residual.options().dtype(torch::kFloat);
  auto post = torch::empty({T, HC, 1}, f32), comb = torch::empty({T, HC, HC}, f32), pre = torch::empty({T, HC}, f32);
  auto li = torch::empty({T, H}, residual.options());
  auto sc = hc_scale.to(torch::kFloat).contiguous(), bs = hc_base.to(torch::kFloat).contiguous();
  torch::Tensor pm; const float* pmp = nullptr;
  if (pre_mix.has_value() && pre_mix->defined()) { pm = pre_mix->to(torch::kFloat).contiguous(); pmp = pm.data_ptr<float>(); }
  if (T == 0) return {post, comb, li, pre};
  auto stream = at::cuda::getCurrentCUDAStream();
  if (T <= 8 && std::getenv("KP_MHC_SPLIT4") && residual.scalar_type() == torch::kBFloat16) {   // G15: 27.7 vs 47.5 us at T<=8, no gain at 12-16
    auto part = torch::empty({(long)T * (NM + 1) * THREADS}, f32);
    const long nthr = (long)T * (NM + 1) * THREADS;
    mhc_partial4_kernel<c10::BFloat16><<<(nthr + 255) / 256, 256, 0, stream>>>((const c10::BFloat16*)residual.data_ptr(), fn.data_ptr<float>(), T, H, part.data_ptr<float>());
    if (std::getenv("KP_MHC_DEBUG_PARTIAL_ONLY")) { C10_CUDA_KERNEL_LAUNCH_CHECK(); return {post, comb, li, pre}; }   // timing only
    if (std::getenv("KP_MHC_FINISH1"))
      mhc_finish_kernel<c10::BFloat16><<<T, THREADS, 0, stream>>>((const c10::BFloat16*)residual.data_ptr(), part.data_ptr<float>(), sc.data_ptr<float>(), bs.data_ptr<float>(), pmp,
          (float)rms_eps, (float)pre_eps, (float)sk_eps, (float)post_mult, (int)repeat, H, post.data_ptr<float>(), comb.data_ptr<float>(), (c10::BFloat16*)li.data_ptr(), pre.data_ptr<float>());
    else
      mhc_finish4_kernel<c10::BFloat16><<<T, THREADS, 0, stream>>>((const c10::BFloat16*)residual.data_ptr(), part.data_ptr<float>(), sc.data_ptr<float>(), bs.data_ptr<float>(), pmp,
          (float)rms_eps, (float)pre_eps, (float)sk_eps, (float)post_mult, (int)repeat, H, post.data_ptr<float>(), comb.data_ptr<float>(), (c10::BFloat16*)li.data_ptr(), pre.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {post, comb, li, pre};
  }
  if (T <= MAXT3 && std::getenv("KP_MHC_SPLIT3")) {
    auto part = torch::empty({(long)T * (NM + 1) * THREADS}, f32);
    const int nthr = (NM + 1) * THREADS;
    if (residual.scalar_type() == torch::kBFloat16) {
      mhc_partial3_kernel<c10::BFloat16><<<(nthr + 63) / 64, 64, 0, stream>>>((const c10::BFloat16*)residual.data_ptr(), fn.data_ptr<float>(), T, H, part.data_ptr<float>());
      mhc_finish_kernel<c10::BFloat16><<<T, THREADS, 0, stream>>>((const c10::BFloat16*)residual.data_ptr(), part.data_ptr<float>(), sc.data_ptr<float>(), bs.data_ptr<float>(), pmp,
          (float)rms_eps, (float)pre_eps, (float)sk_eps, (float)post_mult, (int)repeat, H, post.data_ptr<float>(), comb.data_ptr<float>(), (c10::BFloat16*)li.data_ptr(), pre.data_ptr<float>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return {post, comb, li, pre};
    }
  }
  if (std::getenv("KP_MHC_UNROLL") && residual.scalar_type() == torch::kBFloat16) {
    mhc_pre_unroll_kernel<c10::BFloat16><<<T, THREADS, 0, stream>>>((const c10::BFloat16*)residual.data_ptr(), fn.data_ptr<float>(), sc.data_ptr<float>(), bs.data_ptr<float>(), pmp,
        (float)rms_eps, (float)pre_eps, (float)sk_eps, (float)post_mult, (int)repeat, H, post.data_ptr<float>(), comb.data_ptr<float>(), (c10::BFloat16*)li.data_ptr(), pre.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {post, comb, li, pre};
  }
  if (T <= MAXT && std::getenv("KP_MHC_SPLIT")) {
    auto part = torch::empty({(long)T * (NM + 1) * THREADS}, f32);
    const int nthr = (NM + 1) * THREADS;
    if (residual.scalar_type() == torch::kBFloat16) {
      mhc_partial_kernel<c10::BFloat16><<<(nthr + 255) / 256, 256, 0, stream>>>((const c10::BFloat16*)residual.data_ptr(), fn.data_ptr<float>(), T, H, part.data_ptr<float>());
      mhc_finish_kernel<c10::BFloat16><<<T, THREADS, 0, stream>>>((const c10::BFloat16*)residual.data_ptr(), part.data_ptr<float>(), sc.data_ptr<float>(), bs.data_ptr<float>(), pmp,
          (float)rms_eps, (float)pre_eps, (float)sk_eps, (float)post_mult, (int)repeat, H, post.data_ptr<float>(), comb.data_ptr<float>(), (c10::BFloat16*)li.data_ptr(), pre.data_ptr<float>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return {post, comb, li, pre};
    } else if (residual.scalar_type() == torch::kFloat) {
      mhc_partial_kernel<float><<<(nthr + 255) / 256, 256, 0, stream>>>(residual.data_ptr<float>(), fn.data_ptr<float>(), T, H, part.data_ptr<float>());
      mhc_finish_kernel<float><<<T, THREADS, 0, stream>>>(residual.data_ptr<float>(), part.data_ptr<float>(), sc.data_ptr<float>(), bs.data_ptr<float>(), pmp,
          (float)rms_eps, (float)pre_eps, (float)sk_eps, (float)post_mult, (int)repeat, H, post.data_ptr<float>(), comb.data_ptr<float>(), li.data_ptr<float>(), pre.data_ptr<float>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return {post, comb, li, pre};
    }
  }
  if (residual.scalar_type() == torch::kBFloat16) {
    mhc_pre_delayed_kernel<c10::BFloat16><<<T, THREADS, 0, stream>>>((const c10::BFloat16*)residual.data_ptr(), fn.data_ptr<float>(), sc.data_ptr<float>(), bs.data_ptr<float>(), pmp,
        (float)rms_eps, (float)pre_eps, (float)sk_eps, (float)post_mult, (int)repeat, H, post.data_ptr<float>(), comb.data_ptr<float>(), (c10::BFloat16*)li.data_ptr(), pre.data_ptr<float>());
  } else if (residual.scalar_type() == torch::kFloat) {
    mhc_pre_delayed_kernel<float><<<T, THREADS, 0, stream>>>(residual.data_ptr<float>(), fn.data_ptr<float>(), sc.data_ptr<float>(), bs.data_ptr<float>(), pmp,
        (float)rms_eps, (float)pre_eps, (float)sk_eps, (float)post_mult, (int)repeat, H, post.data_ptr<float>(), comb.data_ptr<float>(), li.data_ptr<float>(), pre.data_ptr<float>());
  } else TORCH_CHECK(false, "kp_mhc: bf16/fp32 residual");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {post, comb, li, pre};
}
}  // namespace kp_mhc

TORCH_LIBRARY(kp_mhc, m) { m.def("mhc_pre_delayed(Tensor residual, Tensor fn, Tensor hc_scale, Tensor hc_base, float rms_eps, float pre_eps, float sk_eps, float post_mult, int repeat, Tensor? pre_mix) -> Tensor[]"); }
TORCH_LIBRARY_IMPL(kp_mhc, CUDA, m) { m.impl("mhc_pre_delayed", &kp_mhc::mhc_pre_delayed); }
