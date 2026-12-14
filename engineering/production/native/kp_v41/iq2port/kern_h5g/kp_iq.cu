// kp_iq: deterministic gfx1030 kernels for ggml i-quant routed experts (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS) of V4.1-1017 GSQ-RCO.
// Dequant math is a 1:1 port of llama.cpp b11870 ggml-cuda/dequantize.cuh (MIT) - same fp32 expressions, so dequantized values are
// bitwise equal to gguf-py / ggml dequantization (checked by test_kp_iq.py).
//
// Ops:
//   dequant(w[R, row_bytes] u8, type, K, out_dtype) -> [R, K]               (prefill path: dequant tile -> GEMM; and tests)
//   moe_gemv(x[T,K], w[E,N,row_bytes] u8, type, K, grp_expert[G], grp_off[G+1], route_tok[R]) -> y[R, N] fp32
//       decode path. Routes are pre-grouped by expert (host: stable sort). Group g = expert grp_expert[g], routes grp_off[g]..grp_off[g+1]
//       (<= MMAX=16 per group; the caller splits bigger groups). y[r] = x[route_tok[r]] @ W_e^T. One wavefront per output row; lane l
//       owns values [32*ib + 8*il, +8) of every 256-superblock (il = l/8, ib = l%8, as ggml), superblocks visited in ascending order,
//       fp32 FMA, fixed butterfly reduction -> bitwise run-to-run deterministic. Weight bytes may live in host-registered (UVA) memory.
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/BFloat16.h>
#include <cuda_runtime.h>
#include <hip/hip_runtime.h>
#include <cuda_fp16.h>
#include "kp_iq_tables.h"

namespace kp_iq {

enum : int { IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ2_S = 22, IQ3_S = 21, Q3_K = 11, MXFP4 = 39 };
constexpr int QK = 256;
__host__ __device__ constexpr int block_bytes(int t) {
  return t == IQ2_XXS ? 66 : t == IQ2_XS ? 74 : t == IQ2_S ? 82 : t == IQ3_XXS ? 98 : t == IQ3_S ? 110 : t == Q3_K ? 110 : t == MXFP4 ? 136 : 0;
}

__device__ __forceinline__ float h2f(const uint8_t* p) {
  __half h; memcpy(&h, p, 2); return __half2float(h);
}
__device__ __forceinline__ uint16_t ld16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }

// Dequantize the 8 values lane `tid` (0..31) owns in superblock `b` (pointer to its bytes) into v[0..7]. Mirrors ggml exactly.
template <int T>
__device__ __forceinline__ void deq8(const uint8_t* __restrict__ b, int tid, float v[8]) {
  const int il = tid / 8, ib = tid % 8;
  const float D = h2f(b);
  if constexpr (T == IQ2_XXS) {
    const uint8_t* q2 = b + 2 + 8 * ib;                       // qs[4*ib] as bytes
    const uint8_t* grid = (const uint8_t*)(kp_iq2xxs_grid + q2[il]);
    const uint32_t aux32 = (uint32_t)ld16(q2 + 4) | ((uint32_t)ld16(q2 + 6) << 16);
    const float d = D * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = kp_ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = d * grid[j] * (signs & kp_kmask_iq2xs[j] ? -1.f : 1.f);
  } else if constexpr (T == IQ2_XS) {
    const uint8_t* q2 = b + 2 + 8 * ib;
    const uint16_t q = ld16(q2 + 2 * il);
    const uint8_t* grid = (const uint8_t*)(kp_iq2xs_grid + (q & 511));
    const uint8_t sc = b[2 + 64 + ib];
    const float d = D * (0.5f + ((sc >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = kp_ksigns_iq2xs[q >> 9];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = d * grid[j] * (signs & kp_kmask_iq2xs[j] ? -1.f : 1.f);
  } else if constexpr (T == IQ2_S) {
    const uint8_t* qs = b + 2; const uint8_t* qh = b + 2 + 64; const uint8_t* scales = b + 2 + 64 + 8;
    const uint8_t* grid = (const uint8_t*)(kp_iq2s_grid + (qs[4 * ib + il] | ((qh[ib] << (8 - 2 * il)) & 0x300)));
    const float d = D * (0.5f + ((scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = qs[QK / 8 + 4 * ib + il];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = d * grid[j] * (signs & kp_kmask_iq2xs[j] ? -1.f : 1.f);
  } else if constexpr (T == IQ3_S) {          // ggml dequantize_iq3_s (same lane layout)
    const uint8_t* qs = b + 2 + 8 * ib; const uint8_t qh = b[2 + 64 + ib];
    const uint8_t* grid1 = (const uint8_t*)(kp_iq3s_grid + (qs[2 * il + 0] | ((qh << (8 - 2 * il)) & 256)));
    const uint8_t* grid2 = (const uint8_t*)(kp_iq3s_grid + (qs[2 * il + 1] | ((qh << (7 - 2 * il)) & 256)));
    const float d = D * (1 + 2 * ((b[2 + 64 + 8 + 32 + ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = b[2 + 64 + 8 + 4 * ib + il];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j + 0] = d * grid1[j] * (signs & kp_kmask_iq2xs[j + 0] ? -1.f : 1.f);
      v[j + 4] = d * grid2[j] * (signs & kp_kmask_iq2xs[j + 4] ? -1.f : 1.f);
    }
  } else if constexpr (T == Q3_K) {           // ggml dequantize_q3_K, values 32*ib + 8*il .. +8 of this lane
    const uint8_t* hm = b; const uint8_t* sc = b + 96;
    const int n = ib / 4, j = ib % 4, is = 8 * n + 2 * j + il / 2;
    const int8_t us = is < 4 ? (sc[is] & 0xF) | (((sc[is + 8] >> 0) & 3) << 4) :
                      is < 8 ? (sc[is] & 0xF) | (((sc[is + 4] >> 2) & 3) << 4) :
                      is < 12 ? (sc[is - 8] >> 4) | (((sc[is] >> 4) & 3) << 4) :
                                (sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3) << 4);
    const float dl = h2f(b + 108) * (us - 32);
    const uint8_t m = 1 << (4 * n + j); const int shift = 2 * j;
    const uint8_t* q = b + 32 + 32 * n;
    #pragma unroll
    for (int jj = 0; jj < 8; ++jj) { const int l = 8 * il + jj; v[jj] = dl * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)); }
  } else if constexpr (T == MXFP4) {          // ggml dequantize_mxfp4 values, lane = 8 contiguous values of block ib
    const uint8_t* blk = b + 17 * ib;
    const uint32_t bits = blk[0] == 0 ? 0x00400000u : ((uint32_t)blk[0] << 23);
    float d; memcpy(&d, &bits, 4);
    const uint8_t* q = blk + 1 + 8 * (il % 2);
    #pragma unroll
    for (int jj = 0; jj < 8; ++jj) { const int nib = il < 2 ? (q[jj] & 0xf) : (q[jj] >> 4); v[jj] = d * kp_kvalues_fp4[nib] * 0.5f; }
  } else {  // IQ3_XXS
    const uint8_t* q3 = b + 2 + 8 * ib;
    const uint8_t* gas = b + 2 + QK / 4 + 4 * ib;
    const uint8_t* grid1 = (const uint8_t*)(kp_iq3xxs_grid + q3[2 * il + 0]);
    const uint8_t* grid2 = (const uint8_t*)(kp_iq3xxs_grid + q3[2 * il + 1]);
    const uint32_t aux32 = (uint32_t)ld16(gas) | ((uint32_t)ld16(gas + 2) << 16);
    const float d = D * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = kp_ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j + 0] = d * grid1[j] * (signs & kp_kmask_iq2xs[j + 0] ? -1.f : 1.f);
      v[j + 4] = d * grid2[j] * (signs & kp_kmask_iq2xs[j + 4] ? -1.f : 1.f);
    }
  }
}

// ---------------- dequant: one 32-thread group per superblock ----------------
template <int T, typename TO>
__global__ void dequant_kernel(const uint8_t* __restrict__ w, TO* __restrict__ y, long rows, int K, long row_bytes, long ldy) {
  const int nb = K / QK;
  const long sb = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;   // global superblock id
  if (sb >= rows * nb) return;
  const long r = sb / nb; const int k = (int)(sb % nb);
  const int tid = threadIdx.x % 32;
  float v[8];
  deq8<T>(w + r * row_bytes + (long)k * block_bytes(T), tid, v);
  TO* out = y + r * ldy + (long)k * QK + 32 * (tid % 8) + 8 * (tid / 8);
  #pragma unroll
  for (int j = 0; j < 8; ++j) out[j] = static_cast<TO>(v[j]);
}

torch::Tensor dequant(torch::Tensor w, int64_t type, int64_t K, int64_t out_dtype_code) {
  TORCH_CHECK(w.scalar_type() == torch::kUInt8 && w.dim() == 2 && w.stride(1) == 1, "kp_iq.dequant: w[R,row_bytes] u8");
  TORCH_CHECK(K % QK == 0 && w.size(1) == (K / QK) * block_bytes((int)type), "kp_iq.dequant: row bytes / K mismatch");
  c10::cuda::CUDAGuard g(w.is_cuda() ? w.device() : at::Device(at::kCUDA, at::cuda::current_device()));
  const long R = w.size(0);
  auto y = torch::empty({R, K}, torch::TensorOptions().device(torch::kCUDA, at::cuda::current_device())
                                    .dtype(out_dtype_code == 1 ? torch::kFloat : torch::kBFloat16));
  const long nsb = R * (K / QK);
  dim3 block(256), grid((nsb + 7) / 8);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
#define DQ(TT) do { if (out_dtype_code == 1) { dequant_kernel<TT, float><<<grid, block, 0, st>>>(wp, y.data_ptr<float>(), R, K, w.stride(0), y.stride(0)); } \
                    else { dequant_kernel<TT, c10::BFloat16><<<grid, block, 0, st>>>(wp, (c10::BFloat16*)y.data_ptr(), R, K, w.stride(0), y.stride(0)); } } while (0)
  switch (type) { case IQ2_XXS: DQ(IQ2_XXS); break; case IQ2_XS: DQ(IQ2_XS); break; case IQ2_S: DQ(IQ2_S); break;
                  case IQ3_XXS: DQ(IQ3_XXS); break; case IQ3_S: DQ(IQ3_S); break; case Q3_K: DQ(Q3_K); break; case MXFP4: DQ(MXFP4); break; default: TORCH_CHECK(false, "kp_iq: unsupported type ", type); }
#undef DQ
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// ---------------- grouped MoE GEMV (decode) ----------------
template <int T, int MMAX, typename TX>
__global__ void moe_gemv_kernel(const TX* __restrict__ x, long ldx, const uint8_t* __restrict__ w, long expert_bytes, long row_bytes,
                                int N, int K, const int* __restrict__ grp_expert, const int* __restrict__ grp_off,
                                const int* __restrict__ route_tok, float* __restrict__ y, long ldy) {
  const int lanes = warpSize;              // 32 on gfx10 wave32; the lane->value map below assumes 32 lanes per superblock
  const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
  const int n = blockIdx.x * (blockDim.x / lanes) + warp;
  const int g = blockIdx.y;
  if (n >= N) return;
  const int r0 = grp_off[g], nr = grp_off[g + 1] - r0;
  const uint8_t* wr = w + (long)grp_expert[g] * expert_bytes + (long)n * row_bytes;
  float acc[MMAX];
  #pragma unroll
  for (int m = 0; m < MMAX; ++m) acc[m] = 0.0f;
  const int nb = K / QK;
  const int tid = lane & 31;
  const int koff = 32 * (tid % 8) + 8 * (tid / 8);
  // with wave64, lanes 32..63 take the odd superblocks; order stays fixed by (K, warpSize)
  const int sb0 = lane / 32, sbstep = lanes / 32;
  #pragma unroll 4
  for (int k = sb0; k < nb; k += sbstep) {
    float v[8];
    deq8<T>(wr + (long)k * block_bytes(T), tid, v);
    const int kb = k * QK + koff;
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) {
      if (m < nr) {
        const TX* xr = x + (long)route_tok[r0 + m] * ldx + kb;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[m] = __fmaf_rn(static_cast<float>(xr[j]), v[j], acc[m]);
      }
    }
  }
  #pragma unroll
  for (int m = 0; m < MMAX; ++m) {
    float s = acc[m];
    for (int off = lanes / 2; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, lanes));
    acc[m] = s;
  }
  if (lane == 0) for (int m = 0; m < nr; ++m) y[(long)(r0 + m) * ldy + n] = acc[m];
}

torch::Tensor moe_gemv(torch::Tensor x, torch::Tensor w, int64_t type, int64_t K, torch::Tensor grp_expert, torch::Tensor grp_off,
                       torch::Tensor route_tok, int64_t n_routes) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == K, "kp_iq.moe_gemv: x[T,K] cuda contiguous rows");
  TORCH_CHECK(w.scalar_type() == torch::kUInt8 && w.dim() == 3 && w.is_contiguous(), "kp_iq.moe_gemv: w[E,N,row_bytes] u8 contiguous");
  TORCH_CHECK(w.size(2) == (K / QK) * block_bytes((int)type), "kp_iq.moe_gemv: row bytes / K mismatch");
  TORCH_CHECK(grp_expert.scalar_type() == torch::kInt && grp_off.scalar_type() == torch::kInt && route_tok.scalar_type() == torch::kInt, "int32 index tensors");
  c10::cuda::CUDAGuard gd(x.device());
  const int N = w.size(1), G = grp_expert.size(0);
  auto y = torch::empty({n_routes, N}, x.options().dtype(torch::kFloat));
  if (G == 0) return y;
  int ws = at::cuda::getCurrentDeviceProperties()->warpSize;
  const int warps = 8;
  dim3 block(warps * ws), grid((N + warps - 1) / warps, G);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
#define MG(TT, TX) { moe_gemv_kernel<TT, 16, TX><<<grid, block, 0, st>>>((const TX*)x.data_ptr(), x.stride(0), wp, w.stride(0), w.stride(1), N, (int)K, \
                     grp_expert.data_ptr<int>(), grp_off.data_ptr<int>(), route_tok.data_ptr<int>(), y.data_ptr<float>(), y.stride(0)); }
#define MGT(TX) switch (type) { case IQ2_XXS: MG(IQ2_XXS, TX); break; case IQ2_XS: MG(IQ2_XS, TX); break; case IQ2_S: MG(IQ2_S, TX); break; \
                                case IQ3_XXS: MG(IQ3_XXS, TX); break; case IQ3_S: MG(IQ3_S, TX); break; case Q3_K: MG(Q3_K, TX); break; case MXFP4: MG(MXFP4, TX); break; default: TORCH_CHECK(false, "kp_iq: unsupported type ", type); }
  if (x.scalar_type() == torch::kBFloat16) { MGT(c10::BFloat16) } else if (x.scalar_type() == torch::kFloat) { MGT(float) }
  else TORCH_CHECK(false, "kp_iq.moe_gemv: x must be bf16 or f32");
#undef MGT
#undef MG
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// ---------------- graph-safe expert-major MoE GEMV ----------------
// grid = (ceil(N/warps), E_local). Block (n-tile, e) processes routes sorted_off[e]..sorted_off[e+1] (sorted by expert on the GPU)
// in chunks of MMAX, reading each weight row once per chunk. No host-side sizes -> capturable in CUDA/HIP graphs; empty experts exit.
// y_sorted[j] = x[route_tok_sorted[j]] @ W_e^T for every j in expert e's range. Same per-lane order and butterfly as moe_gemv.
template <int T, int MMAX, typename TX>
__global__ void moe_gemv_e_kernel(const TX* __restrict__ x, long ldx, const uint8_t* __restrict__ w, long expert_bytes, long row_bytes,
                                  int N, int K, const int* __restrict__ sorted_off, const int* __restrict__ route_tok_sorted,
                                  float* __restrict__ y, long ldy) {
  const int e = blockIdx.y;
  const int beg = sorted_off[e], end = sorted_off[e + 1];
  if (beg >= end) return;
  const int lanes = warpSize;
  const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
  const int n = blockIdx.x * (blockDim.x / lanes) + warp;
  if (n >= N) return;
  const uint8_t* wr = w + (long)e * expert_bytes + (long)n * row_bytes;
  const int nb = K / QK, tid = lane & 31, koff = 32 * (tid % 8) + 8 * (tid / 8);
  const int sb0 = lane / 32, sbstep = lanes / 32;
  for (int r0 = beg; r0 < end; r0 += MMAX) {
    const int nr = min(MMAX, end - r0);
    float acc[MMAX];
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) acc[m] = 0.0f;
    #pragma unroll 4
    for (int k = sb0; k < nb; k += sbstep) {
      float v[8];
      deq8<T>(wr + (long)k * block_bytes(T), tid, v);
      const int kb = k * QK + koff;
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) {
        if (m < nr) {
          const TX* xr = x + (long)route_tok_sorted[r0 + m] * ldx + kb;
          #pragma unroll
          for (int j = 0; j < 8; ++j) acc[m] = __fmaf_rn(static_cast<float>(xr[j]), v[j], acc[m]);
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) {
      float s = acc[m];
      for (int off = lanes / 2; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, lanes));
      acc[m] = s;
    }
    if (lane == 0) for (int m = 0; m < nr; ++m) y[(long)(r0 + m) * ldy + n] = acc[m];
  }
}

void moe_gemv_e(torch::Tensor x, torch::Tensor w, int64_t type, int64_t K, torch::Tensor sorted_off, torch::Tensor route_tok_sorted,
                torch::Tensor y) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == K, "kp_iq.moe_gemv_e: x[T,K]");
  TORCH_CHECK(w.scalar_type() == torch::kUInt8 && w.dim() == 3 && w.is_contiguous(), "kp_iq.moe_gemv_e: w[E,N,row_bytes] u8");
  TORCH_CHECK(w.size(2) == (K / QK) * block_bytes((int)type), "kp_iq.moe_gemv_e: row bytes / K mismatch");
  TORCH_CHECK(sorted_off.scalar_type() == torch::kInt && sorted_off.numel() == w.size(0) + 1, "sorted_off[E+1] int32");
  TORCH_CHECK(route_tok_sorted.scalar_type() == torch::kInt, "route_tok_sorted int32");
  TORCH_CHECK(y.scalar_type() == torch::kFloat && y.dim() == 2 && y.size(1) == w.size(1) && y.stride(1) == 1, "y[R,N] f32");
  c10::cuda::CUDAGuard gd(x.device());
  const int N = w.size(1), E = w.size(0);
  int ws = at::cuda::getCurrentDeviceProperties()->warpSize;
  const int warps = 8;
  dim3 block(warps * ws), grid((N + warps - 1) / warps, E);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
#define ME(TT, TX) { moe_gemv_e_kernel<TT, 16, TX><<<grid, block, 0, st>>>((const TX*)x.data_ptr(), x.stride(0), wp, w.stride(0), w.stride(1), N, (int)K, \
                     sorted_off.data_ptr<int>(), route_tok_sorted.data_ptr<int>(), y.data_ptr<float>(), y.stride(0)); }
#define MET(TX) switch (type) { case IQ2_XXS: ME(IQ2_XXS, TX); break; case IQ2_XS: ME(IQ2_XS, TX); break; case IQ2_S: ME(IQ2_S, TX); break; \
                                case IQ3_XXS: ME(IQ3_XXS, TX); break; case IQ3_S: ME(IQ3_S, TX); break; case Q3_K: ME(Q3_K, TX); break; case MXFP4: ME(MXFP4, TX); break; default: TORCH_CHECK(false, "kp_iq: unsupported type ", type); }
  if (x.scalar_type() == torch::kBFloat16) { MET(c10::BFloat16) } else if (x.scalar_type() == torch::kFloat) { MET(float) }
  else TORCH_CHECK(false, "kp_iq.moe_gemv_e: x must be bf16 or f32");
#undef MET
#undef ME
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------- graph-safe compact-group MoE GEMV ----------------
// grid = (ceil(N/warps), G) with G = number of routes (fixed per batch shape). Group g: expert grp_e[g] (>= E -> unused, exit),
// sorted-route range [grp_beg[g], grp_end[g]). Only active experts launch real work (vs E_local-wide grid in moe_gemv_e).
template <int T, int MMAX, typename TX>
__global__ void moe_gemv_g_kernel(const TX* __restrict__ x, long ldx, const uint8_t* __restrict__ w, long expert_bytes, long row_bytes,
                                  int N, int K, int E, const int* __restrict__ grp_e, const int* __restrict__ grp_beg,
                                  const int* __restrict__ grp_end, const int* __restrict__ route_tok_sorted, float* __restrict__ y, long ldy) {
  const int g = blockIdx.y;
  const int e = grp_e[g];
  if (e < 0 || e >= E) return;
  const int beg = grp_beg[g], end = grp_end[g];
  if (beg >= end) return;
  const int lanes = warpSize;
  const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
  const int n = blockIdx.x * (blockDim.x / lanes) + warp;
  if (n >= N) return;
  const uint8_t* wr = w + (long)e * expert_bytes + (long)n * row_bytes;
  const int nb = K / QK, tid = lane & 31, koff = 32 * (tid % 8) + 8 * (tid / 8);
  const int sb0 = lane / 32, sbstep = lanes / 32;
  for (int r0 = beg; r0 < end; r0 += MMAX) {
    const int nr = min(MMAX, end - r0);
    float acc[MMAX];
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) acc[m] = 0.0f;
    #pragma unroll 4
    for (int k = sb0; k < nb; k += sbstep) {
      float v[8];
      deq8<T>(wr + (long)k * block_bytes(T), tid, v);
      const int kb = k * QK + koff;
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) {
        if (m < nr) {
          const TX* xr = x + (long)route_tok_sorted[r0 + m] * ldx + kb;
          #pragma unroll
          for (int j = 0; j < 8; ++j) acc[m] = __fmaf_rn(static_cast<float>(xr[j]), v[j], acc[m]);
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) {
      float s = acc[m];
      for (int off = lanes / 2; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, lanes));
      acc[m] = s;
    }
    if (lane == 0) for (int m = 0; m < nr; ++m) y[(long)(r0 + m) * ldy + n] = acc[m];
  }
}

void moe_gemv_g(torch::Tensor x, torch::Tensor w, int64_t type, int64_t K, torch::Tensor grp_e, torch::Tensor grp_beg, torch::Tensor grp_end,
                torch::Tensor route_tok_sorted, torch::Tensor y) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == K, "kp_iq.moe_gemv_g: x[T,K]");
  TORCH_CHECK(w.scalar_type() == torch::kUInt8 && w.dim() == 3 && w.is_contiguous(), "kp_iq.moe_gemv_g: w[E,N,row_bytes] u8");
  TORCH_CHECK(w.size(2) == (K / QK) * block_bytes((int)type), "kp_iq.moe_gemv_g: row bytes / K mismatch");
  TORCH_CHECK(grp_e.scalar_type() == torch::kInt && grp_beg.scalar_type() == torch::kInt && grp_end.scalar_type() == torch::kInt, "int32 groups");
  TORCH_CHECK(y.scalar_type() == torch::kFloat && y.dim() == 2 && y.size(1) == w.size(1) && y.stride(1) == 1, "y[R,N] f32");
  c10::cuda::CUDAGuard gd(x.device());
  const int N = w.size(1), E = w.size(0), G = grp_e.size(0);
  if (G == 0) return;
  int ws = at::cuda::getCurrentDeviceProperties()->warpSize;
  const int warps = 8;
  dim3 block(warps * ws), grid((N + warps - 1) / warps, G);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
#define MGG(TT, TX) { moe_gemv_g_kernel<TT, 16, TX><<<grid, block, 0, st>>>((const TX*)x.data_ptr(), x.stride(0), wp, w.stride(0), w.stride(1), N, (int)K, E, \
                     grp_e.data_ptr<int>(), grp_beg.data_ptr<int>(), grp_end.data_ptr<int>(), route_tok_sorted.data_ptr<int>(), y.data_ptr<float>(), y.stride(0)); }
#define MGGT(TX) switch (type) { case IQ2_XXS: MGG(IQ2_XXS, TX); break; case IQ2_XS: MGG(IQ2_XS, TX); break; case IQ2_S: MGG(IQ2_S, TX); break; \
                                 case IQ3_XXS: MGG(IQ3_XXS, TX); break; case IQ3_S: MGG(IQ3_S, TX); break; case Q3_K: MGG(Q3_K, TX); break; case MXFP4: MGG(MXFP4, TX); break; default: TORCH_CHECK(false, "kp_iq: unsupported type ", type); }
  if (x.scalar_type() == torch::kBFloat16) { MGGT(c10::BFloat16) } else if (x.scalar_type() == torch::kFloat) { MGGT(float) }
  else TORCH_CHECK(false, "kp_iq.moe_gemv_g: x must be bf16 or f32");
#undef MGGT
#undef MGG
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <int T, int MMAX, typename TX>
__global__ void moe_gemv_h_kernel(const TX* __restrict__ x, long ldx, const uint8_t* __restrict__ w_hot, const uint8_t* __restrict__ w_cold, const int* __restrict__ emap, long expert_bytes, long row_bytes,
                                  int N, int K, int E, const int* __restrict__ grp_e, const int* __restrict__ grp_beg,
                                  const int* __restrict__ grp_end, const int* __restrict__ route_tok_sorted, float* __restrict__ y, long ldy) {
  const int g = blockIdx.y;
  const int e = grp_e[g];
  if (e < 0 || e >= E) return;
  const int beg = grp_beg[g], end = grp_end[g];
  if (beg >= end) return;
  const int lanes = warpSize;
  const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
  const int n = blockIdx.x * (blockDim.x / lanes) + warp;
  if (n >= N) return;
  const int m_ = emap[e];   // >= 0: hot (VRAM) slot, < 0: cold (pinned host, UVA) slot -1-m_
  const uint8_t* wr = (m_ >= 0 ? w_hot + (long)m_ * expert_bytes : w_cold + (long)(-1 - m_) * expert_bytes) + (long)n * row_bytes;
  const int nb = K / QK, tid = lane & 31, koff = 32 * (tid % 8) + 8 * (tid / 8);
  const int sb0 = lane / 32, sbstep = lanes / 32;
  for (int r0 = beg; r0 < end; r0 += MMAX) {
    const int nr = min(MMAX, end - r0);
    float acc[MMAX];
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) acc[m] = 0.0f;
    #pragma unroll 4
    for (int k = sb0; k < nb; k += sbstep) {
      float v[8];
      deq8<T>(wr + (long)k * block_bytes(T), tid, v);
      const int kb = k * QK + koff;
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) {
        if (m < nr) {
          const TX* xr = x + (long)route_tok_sorted[r0 + m] * ldx + kb;
          #pragma unroll
          for (int j = 0; j < 8; ++j) acc[m] = __fmaf_rn(static_cast<float>(xr[j]), v[j], acc[m]);
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) {
      float s = acc[m];
      for (int off = lanes / 2; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, lanes));
      acc[m] = s;
    }
    if (lane == 0) for (int m = 0; m < nr; ++m) y[(long)(r0 + m) * ldy + n] = acc[m];
  }
}

void moe_gemv_h(torch::Tensor x, torch::Tensor w_hot, torch::Tensor w_cold, torch::Tensor emap, int64_t type, int64_t K, torch::Tensor grp_e,
                torch::Tensor grp_beg, torch::Tensor grp_end, torch::Tensor route_tok_sorted, torch::Tensor y, int64_t mmax) {
  // Two-tier experts: local expert e lives in w_hot[emap[e]] or w_cold[-1-emap[e]]; same math/order as moe_gemv_g (bitwise equal).
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == K, "kp_iq.moe_gemv_h: x[T,K]");
  TORCH_CHECK(w_hot.scalar_type() == torch::kUInt8 && w_hot.dim() == 3 && w_hot.is_contiguous(), "w_hot[Eh,N,rb] u8");
  TORCH_CHECK(w_cold.scalar_type() == torch::kUInt8 && w_cold.dim() == 3 && w_cold.is_contiguous(), "w_cold[Ec,N,rb] u8");
  TORCH_CHECK(w_hot.size(1) == w_cold.size(1) && w_hot.size(2) == w_cold.size(2), "hot/cold row shapes");
  TORCH_CHECK(w_hot.size(2) == (K / QK) * block_bytes((int)type), "row bytes / K mismatch");
  TORCH_CHECK(emap.scalar_type() == torch::kInt, "emap int32");
  TORCH_CHECK(y.scalar_type() == torch::kFloat && y.dim() == 2 && y.size(1) == w_hot.size(1) && y.stride(1) == 1, "y[R,N] f32");
  c10::cuda::CUDAGuard gd(x.device());
  const int N = w_hot.size(1), E = emap.size(0), G = grp_e.size(0);
  if (G == 0) return;
  int ws = at::cuda::getCurrentDeviceProperties()->warpSize;
  const int warps = 8;
  dim3 block(warps * ws), grid((N + warps - 1) / warps, G);
  auto st = at::cuda::getCurrentCUDAStream();
  const long eb = w_hot.stride(0), rb = w_hot.stride(1);
#define MGH1(TT, TX, MM) { moe_gemv_h_kernel<TT, MM, TX><<<grid, block, 0, st>>>((const TX*)x.data_ptr(), x.stride(0), (const uint8_t*)w_hot.data_ptr(), \
                     (const uint8_t*)w_cold.data_ptr(), emap.data_ptr<int>(), eb, rb, N, (int)K, E, grp_e.data_ptr<int>(), grp_beg.data_ptr<int>(), \
                     grp_end.data_ptr<int>(), route_tok_sorted.data_ptr<int>(), y.data_ptr<float>(), y.stride(0)); }
#define MGH(TT, TX) { if (mmax >= 64) MGH1(TT, TX, 64) else if (mmax >= 32) MGH1(TT, TX, 32) else MGH1(TT, TX, 16) }
#define MGHT(TX) switch (type) { case IQ2_XXS: MGH(IQ2_XXS, TX); break; case IQ2_XS: MGH(IQ2_XS, TX); break; case IQ2_S: MGH(IQ2_S, TX); break; \
                                 case IQ3_XXS: MGH(IQ3_XXS, TX); break; case IQ3_S: MGH(IQ3_S, TX); break; case Q3_K: MGH(Q3_K, TX); break; case MXFP4: MGH(MXFP4, TX); break; default: TORCH_CHECK(false, "kp_iq: unsupported type ", type); }
  if (x.scalar_type() == torch::kBFloat16) { MGHT(c10::BFloat16) } else if (x.scalar_type() == torch::kFloat) { MGHT(float) }
  else TORCH_CHECK(false, "kp_iq.moe_gemv_h: x must be bf16 or f32");
#undef MGHT
#undef MGH
#undef MGH1
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------- multi-row two-tier MoE GEMV (decode) ----------------
// Same per-output math and order as moe_gemv_h_kernel (lane -> k mapping, superblock order, j order, fmaf(x, w, acc), same
// butterfly) -> BITWISE identical, but each warp computes NR consecutive output rows: the NR rows' superblocks are loaded
// independently (NR x more bytes in flight per warp; the single-row kernel is latency bound at ~170 GB/s) and each x vector is
// converted once and reused for the NR rows.
template <int T, int MMAX, typename TX, int NR>
__global__ void moe_gemv_h4_kernel(const TX* __restrict__ x, long ldx, const uint8_t* __restrict__ w_hot, const uint8_t* __restrict__ w_cold,
                                   const int* __restrict__ emap, long expert_bytes, long row_bytes, int N, int K, int E,
                                   const int* __restrict__ grp_e, const int* __restrict__ grp_beg, const int* __restrict__ grp_end,
                                   const int* __restrict__ route_tok_sorted, float* __restrict__ y, long ldy) {
  const int g = blockIdx.y;
  const int e = grp_e[g];
  if (e < 0 || e >= E) return;
  const int beg = grp_beg[g], end = grp_end[g];
  if (beg >= end) return;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;      // wave32 (gfx10)
  const int n0 = (blockIdx.x * (blockDim.x / 32) + warp) * NR;
  if (n0 >= N) return;
  const int m_ = emap[e];
  const uint8_t* wb = (m_ >= 0 ? w_hot + (long)m_ * expert_bytes : w_cold + (long)(-1 - m_) * expert_bytes);
  const int nb = K / QK, tid = lane, koff = 32 * (tid % 8) + 8 * (tid / 8);
  for (int r0 = beg; r0 < end; r0 += MMAX) {
    const int nr = min(MMAX, end - r0);
    float acc[NR][MMAX];
    #pragma unroll
    for (int r = 0; r < NR; ++r)
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) acc[r][m] = 0.0f;
    #pragma unroll 2
    for (int k = 0; k < nb; ++k) {
      float v[NR][8];
      #pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n = min(n0 + r, N - 1);
        deq8<T>(wb + (long)n * row_bytes + (long)k * block_bytes(T), tid, v[r]);
      }
      const int kb = k * QK + koff;
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) {
        if (m < nr) {
          const TX* xr = x + (long)route_tok_sorted[r0 + m] * ldx + kb;
          float xv[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) xv[j] = static_cast<float>(xr[j]);
          #pragma unroll
          for (int r = 0; r < NR; ++r)
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][m] = __fmaf_rn(xv[j], v[r][j], acc[r][m]);
        }
      }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r)
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) {
        float s = acc[r][m];
        for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, 32));
        acc[r][m] = s;
      }
    if (lane == 0) {
      #pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n = n0 + r;
        if (n < N) for (int m = 0; m < nr; ++m) y[(long)(r0 + m) * ldy + n] = acc[r][m];
      }
    }
  }
}

void moe_gemv_h4(torch::Tensor x, torch::Tensor w_hot, torch::Tensor w_cold, torch::Tensor emap, int64_t type, int64_t K, torch::Tensor grp_e,
                 torch::Tensor grp_beg, torch::Tensor grp_end, torch::Tensor route_tok_sorted, torch::Tensor y, int64_t nr) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == K, "kp_iq.moe_gemv_h4: x[T,K]");
  TORCH_CHECK(w_hot.scalar_type() == torch::kUInt8 && w_hot.dim() == 3 && w_hot.is_contiguous(), "w_hot[Eh,N,rb] u8");
  TORCH_CHECK(w_cold.scalar_type() == torch::kUInt8 && w_cold.dim() == 3 && w_cold.is_contiguous(), "w_cold[Ec,N,rb] u8");
  TORCH_CHECK(w_hot.size(1) == w_cold.size(1) && w_hot.size(2) == w_cold.size(2), "hot/cold row shapes");
  TORCH_CHECK(w_hot.size(2) == (K / QK) * block_bytes((int)type), "row bytes / K mismatch");
  TORCH_CHECK(emap.scalar_type() == torch::kInt, "emap int32");
  TORCH_CHECK(y.scalar_type() == torch::kFloat && y.dim() == 2 && y.size(1) == w_hot.size(1) && y.stride(1) == 1, "y[R,N] f32");
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->warpSize == 32, "moe_gemv_h4 assumes wave32");
  c10::cuda::CUDAGuard gd(x.device());
  const int N = w_hot.size(1), E = emap.size(0), G = grp_e.size(0);
  if (G == 0) return;
  const int warps = 8, NRv = nr >= 4 ? 4 : (nr >= 2 ? 2 : 1);
  dim3 block(warps * 32), grid((N + warps * NRv - 1) / (warps * NRv), G);
  auto st = at::cuda::getCurrentCUDAStream();
  const long eb = w_hot.stride(0), rb = w_hot.stride(1);
#define MH4(TT, TX, R) { moe_gemv_h4_kernel<TT, 16, TX, R><<<grid, block, 0, st>>>((const TX*)x.data_ptr(), x.stride(0), (const uint8_t*)w_hot.data_ptr(), \
                     (const uint8_t*)w_cold.data_ptr(), emap.data_ptr<int>(), eb, rb, N, (int)K, E, grp_e.data_ptr<int>(), grp_beg.data_ptr<int>(), \
                     grp_end.data_ptr<int>(), route_tok_sorted.data_ptr<int>(), y.data_ptr<float>(), y.stride(0)); }
#define MH4R(TT, TX) { if (NRv == 4) MH4(TT, TX, 4) else if (NRv == 2) MH4(TT, TX, 2) else MH4(TT, TX, 1) }
#define MH4T(TX) switch (type) { case IQ2_XXS: MH4R(IQ2_XXS, TX); break; case IQ2_XS: MH4R(IQ2_XS, TX); break; case IQ2_S: MH4R(IQ2_S, TX); break; \
                                 case IQ3_XXS: MH4R(IQ3_XXS, TX); break; case IQ3_S: MH4R(IQ3_S, TX); break; case Q3_K: MH4R(Q3_K, TX); break; case MXFP4: MH4R(MXFP4, TX); break; default: TORCH_CHECK(false, "kp_iq: unsupported type ", type); }
  if (x.scalar_type() == torch::kBFloat16) { MH4T(c10::BFloat16) } else if (x.scalar_type() == torch::kFloat) { MH4T(float) }
  else TORCH_CHECK(false, "kp_iq.moe_gemv_h4: x must be bf16 or f32");
#undef MH4T
#undef MH4R
#undef MH4
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------- LDS-table two-tier MoE GEMV (decode) ----------------
// moe_gemv_h4 order and math, but the IQ grid / sign tables are staged once per block in LDS (divergent per-lane lookups hit LDS
// instead of global/constant memory) and the sign masks are immediates (1 << j == kp_kmask_iq2xs[j]). Same values, same
// expression order (d * grid[j] * (+-1)) -> BITWISE identical to moe_gemv_h.
template <int T> struct GridT { using type = uint64_t; static constexpr int n = T == IQ2_XXS ? 256 : T == IQ2_XS ? 512 : T == IQ2_S ? 1024 : 1; };

template <int T>
__device__ __forceinline__ void deq8s(const uint8_t* __restrict__ b, int tid, float v[8], const uint64_t* __restrict__ sg, const uint8_t* __restrict__ ss) {
  const int il = tid / 8, ib = tid % 8;
  const float D = h2f(b);
  if constexpr (T == IQ2_XXS) {
    const uint8_t* q2 = b + 2 + 8 * ib;
    const uint64_t gv = sg[q2[il]];
    const uint32_t aux32 = (uint32_t)ld16(q2 + 4) | ((uint32_t)ld16(q2 + 6) << 16);
    const float d = D * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ss[(aux32 >> 7 * il) & 127];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = d * (float)(uint8_t)(gv >> (8 * j)) * (signs & (1 << j) ? -1.f : 1.f);
  } else if constexpr (T == IQ2_XS) {
    const uint8_t* q2 = b + 2 + 8 * ib;
    const uint16_t q = ld16(q2 + 2 * il);
    const uint64_t gv = sg[q & 511];
    const uint8_t sc = b[2 + 64 + ib];
    const float d = D * (0.5f + ((sc >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = ss[q >> 9];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = d * (float)(uint8_t)(gv >> (8 * j)) * (signs & (1 << j) ? -1.f : 1.f);
  } else if constexpr (T == IQ2_S) {
    const uint8_t* qs = b + 2; const uint8_t* qh = b + 2 + 64; const uint8_t* scales = b + 2 + 64 + 8;
    const uint64_t gv = sg[qs[4 * ib + il] | ((qh[ib] << (8 - 2 * il)) & 0x300)];
    const float d = D * (0.5f + ((scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = qs[QK / 8 + 4 * ib + il];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = d * (float)(uint8_t)(gv >> (8 * j)) * (signs & (1 << j) ? -1.f : 1.f);
  } else {
    deq8<T>(b, tid, v);
  }
}

template <int T, int MMAX, typename TX, int NR>
__global__ void __launch_bounds__(256) moe_gemv_h5_kernel(const TX* __restrict__ x, long ldx, const uint8_t* __restrict__ w_hot, const uint8_t* __restrict__ w_cold,
                                   const int* __restrict__ emap, long expert_bytes, long row_bytes, int N, int K, int E,
                                   const int* __restrict__ grp_e, const int* __restrict__ grp_beg, const int* __restrict__ grp_end,
                                   const int* __restrict__ route_tok_sorted, float* __restrict__ y, long ldy,
                                   const long long* __restrict__ cold_bases = nullptr, int cold_per_rank = 0) {
  __shared__ uint64_t sg[GridT<T>::n];
  __shared__ uint8_t ss[128];
  const int g = blockIdx.y;
  const int e = grp_e[g];
  if (e < 0 || e >= E) return;                       // uniform per block: whole block exits before the barrier
  const int beg = grp_beg[g], end = grp_end[g];
  if (beg >= end) return;
  for (int i = threadIdx.x; i < GridT<T>::n; i += blockDim.x) {
    if constexpr (T == IQ2_XXS) sg[i] = kp_iq2xxs_grid[i];
    else if constexpr (T == IQ2_XS) sg[i] = kp_iq2xs_grid[i];
    else if constexpr (T == IQ2_S) sg[i] = kp_iq2s_grid[i];
  }
  for (int i = threadIdx.x; i < 128; i += blockDim.x) ss[i] = kp_ksigns_iq2xs[i];
  __syncthreads();
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int n0 = (blockIdx.x * (blockDim.x / 32) + warp) * NR;
  if (n0 >= N) return;
  const int m_ = emap[e];
  const uint8_t* wb;
  if (m_ >= 0) wb = w_hot + (long)m_ * expert_bytes;
  else if (cold_bases == nullptr) wb = w_cold + (long)(-1 - m_) * expert_bytes;
  else {     // decode balancing: cold index c = p * cold_per_rank + j -> rank p's host pool (UVA base), slot j
    const int c = -1 - m_;
    wb = reinterpret_cast<const uint8_t*>(cold_bases[c / cold_per_rank]) + (long)(c % cold_per_rank) * expert_bytes;
  }
  const int nb = K / QK, tid = lane, koff = 32 * (tid % 8) + 8 * (tid / 8);
  for (int r0 = beg; r0 < end; r0 += MMAX) {
    const int nr = min(MMAX, end - r0);
    float acc[NR][MMAX];
    #pragma unroll
    for (int r = 0; r < NR; ++r)
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) acc[r][m] = 0.0f;
    #pragma unroll 2
    for (int k = 0; k < nb; ++k) {
      float v[NR][8];
      #pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n = min(n0 + r, N - 1);
        deq8s<T>(wb + (long)n * row_bytes + (long)k * block_bytes(T), tid, v[r], sg, ss);
      }
      const int kb = k * QK + koff;
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) {
        if (m < nr) {
          const TX* xr = x + (long)route_tok_sorted[r0 + m] * ldx + kb;
          float xv[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) xv[j] = static_cast<float>(xr[j]);
          #pragma unroll
          for (int r = 0; r < NR; ++r)
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][m] = __fmaf_rn(xv[j], v[r][j], acc[r][m]);
        }
      }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r)
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) {
        float s = acc[r][m];
        for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, 32));
        acc[r][m] = s;
      }
    if (lane == 0) {
      #pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n = n0 + r;
        if (n < N) for (int m = 0; m < nr; ++m) y[(long)(r0 + m) * ldy + n] = acc[r][m];
      }
    }
  }
}

template <int T, int MMAX, typename TX, int NR>
__global__ void __launch_bounds__(256) moe_gemv_h5g_kernel(const TX* __restrict__ x, long ldx, const uint8_t* __restrict__ w_hot, const uint8_t* __restrict__ w_cold,
                                   const int* __restrict__ emap, long expert_bytes, long row_bytes, int N, int K, int E,
                                   const int* __restrict__ grp_e, const int* __restrict__ grp_beg, const int* __restrict__ grp_end,
                                   const int* __restrict__ route_tok_sorted, float* __restrict__ y, long ldy,
                                   const long long* __restrict__ cold_bases, int cold_per_rank, int G) {
  __shared__ uint64_t sg[GridT<T>::n];
  __shared__ uint8_t ss[128];
  // h5g (2026-12-12): gridDim.y = gy <= G blocks loop over the group slots (g = blockIdx.y + k*gy) -> no dispatch of
  // the ~80% empty slots at decode; each active group is computed by one block row exactly as in moe_gemv_h5 (same math/order).
  for (int i = threadIdx.x; i < GridT<T>::n; i += blockDim.x) {
    if constexpr (T == IQ2_XXS) sg[i] = kp_iq2xxs_grid[i];
    else if constexpr (T == IQ2_XS) sg[i] = kp_iq2xs_grid[i];
    else if constexpr (T == IQ2_S) sg[i] = kp_iq2s_grid[i];
  }
  for (int i = threadIdx.x; i < 128; i += blockDim.x) ss[i] = kp_ksigns_iq2xs[i];
  __syncthreads();
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int n0 = (blockIdx.x * (blockDim.x / 32) + warp) * NR;
  if (n0 >= N) return;
  for (int g = blockIdx.y; g < G; g += gridDim.y) {
  const int e = grp_e[g];
  if (e < 0 || e >= E) continue;
  const int beg = grp_beg[g], end = grp_end[g];
  if (beg >= end) continue;
  const int m_ = emap[e];
  const uint8_t* wb;
  if (m_ >= 0) wb = w_hot + (long)m_ * expert_bytes;
  else if (cold_bases == nullptr) wb = w_cold + (long)(-1 - m_) * expert_bytes;
  else {     // decode balancing: cold index c = p * cold_per_rank + j -> rank p's host pool (UVA base), slot j
    const int c = -1 - m_;
    wb = reinterpret_cast<const uint8_t*>(cold_bases[c / cold_per_rank]) + (long)(c % cold_per_rank) * expert_bytes;
  }
  const int nb = K / QK, tid = lane, koff = 32 * (tid % 8) + 8 * (tid / 8);
  for (int r0 = beg; r0 < end; r0 += MMAX) {
    const int nr = min(MMAX, end - r0);
    float acc[NR][MMAX];
    #pragma unroll
    for (int r = 0; r < NR; ++r)
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) acc[r][m] = 0.0f;
    #pragma unroll 2
    for (int k = 0; k < nb; ++k) {
      float v[NR][8];
      #pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n = min(n0 + r, N - 1);
        deq8s<T>(wb + (long)n * row_bytes + (long)k * block_bytes(T), tid, v[r], sg, ss);
      }
      const int kb = k * QK + koff;
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) {
        if (m < nr) {
          const TX* xr = x + (long)route_tok_sorted[r0 + m] * ldx + kb;
          float xv[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) xv[j] = static_cast<float>(xr[j]);
          #pragma unroll
          for (int r = 0; r < NR; ++r)
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][m] = __fmaf_rn(xv[j], v[r][j], acc[r][m]);
        }
      }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r)
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) {
        float s = acc[r][m];
        for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, 32));
        acc[r][m] = s;
      }
    if (lane == 0) {
      #pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n = n0 + r;
        if (n < N) for (int m = 0; m < nr; ++m) y[(long)(r0 + m) * ldy + n] = acc[r][m];
      }
    }
  }
  }   // group loop
}

void moe_gemv_h5g(torch::Tensor x, torch::Tensor w_hot, torch::Tensor w_cold, torch::Tensor emap, int64_t type, int64_t K, torch::Tensor grp_e,
                  torch::Tensor grp_beg, torch::Tensor grp_end, torch::Tensor route_tok_sorted, torch::Tensor y, int64_t nr, int64_t mmax, int64_t gy) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == K, "kp_iq.moe_gemv_h5g: x[T,K]");
  TORCH_CHECK(w_hot.scalar_type() == torch::kUInt8 && w_hot.dim() == 3 && w_hot.is_contiguous(), "w_hot[Eh,N,rb] u8");
  TORCH_CHECK(w_cold.scalar_type() == torch::kUInt8 && w_cold.dim() == 3 && w_cold.is_contiguous(), "w_cold[Ec,N,rb] u8");
  TORCH_CHECK(w_hot.size(1) == w_cold.size(1) && w_hot.size(2) == w_cold.size(2), "hot/cold row shapes");
  TORCH_CHECK(w_hot.size(2) == (K / QK) * block_bytes((int)type), "row bytes / K mismatch");
  TORCH_CHECK(emap.scalar_type() == torch::kInt, "emap int32");
  TORCH_CHECK(y.scalar_type() == torch::kFloat && y.dim() == 2 && y.size(1) == w_hot.size(1) && y.stride(1) == 1, "y[R,N] f32");
  c10::cuda::CUDAGuard gd(x.device());
  const int N = w_hot.size(1), E = emap.size(0), G = grp_e.size(0);
  if (G == 0) return;
  const int warps = 8, NRv = nr >= 2 ? 2 : 1;
  const int GY = (int)std::max<int64_t>(1, std::min<int64_t>(gy, G));
  dim3 block(warps * 32), grid((N + warps * NRv - 1) / (warps * NRv), GY);
  auto st = at::cuda::getCurrentCUDAStream();
  const long eb = w_hot.stride(0), rb = w_hot.stride(1);
#define MH5(TT, TX, R, MM) { moe_gemv_h5g_kernel<TT, MM, TX, R><<<grid, block, 0, st>>>((const TX*)x.data_ptr(), x.stride(0), (const uint8_t*)w_hot.data_ptr(), \
                     (const uint8_t*)w_cold.data_ptr(), emap.data_ptr<int>(), eb, rb, N, (int)K, E, grp_e.data_ptr<int>(), grp_beg.data_ptr<int>(), \
                     grp_end.data_ptr<int>(), route_tok_sorted.data_ptr<int>(), y.data_ptr<float>(), y.stride(0), nullptr, 0, G); }
#define MH5M(TT, TX, R) { if (mmax >= 32) MH5(TT, TX, R, 32) else if (mmax >= 16) MH5(TT, TX, R, 16) else MH5(TT, TX, R, 8) }
#define MH5R(TT, TX) { if (NRv == 2) MH5M(TT, TX, 2) else MH5M(TT, TX, 1) }
#define MH5T(TX) switch (type) { case IQ2_XXS: MH5R(IQ2_XXS, TX); break; case IQ2_XS: MH5R(IQ2_XS, TX); break; case IQ2_S: MH5R(IQ2_S, TX); break; \
                                 default: TORCH_CHECK(false, "kp_iq.moe_gemv_h5g: unsupported type ", type); }
  if (x.scalar_type() == torch::kBFloat16) { MH5T(c10::BFloat16) } else TORCH_CHECK(false, "kp_iq.moe_gemv_h5g: x must be bf16");
#undef MH5T
#undef MH5R
#undef MH5M
#undef MH5
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_gemv_h5(torch::Tensor x, torch::Tensor w_hot, torch::Tensor w_cold, torch::Tensor emap, int64_t type, int64_t K, torch::Tensor grp_e,
                 torch::Tensor grp_beg, torch::Tensor grp_end, torch::Tensor route_tok_sorted, torch::Tensor y, int64_t nr, int64_t mmax) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == K, "kp_iq.moe_gemv_h5: x[T,K]");
  TORCH_CHECK(w_hot.scalar_type() == torch::kUInt8 && w_hot.dim() == 3 && w_hot.is_contiguous(), "w_hot[Eh,N,rb] u8");
  TORCH_CHECK(w_cold.scalar_type() == torch::kUInt8 && w_cold.dim() == 3 && w_cold.is_contiguous(), "w_cold[Ec,N,rb] u8");
  TORCH_CHECK(w_hot.size(1) == w_cold.size(1) && w_hot.size(2) == w_cold.size(2), "hot/cold row shapes");
  TORCH_CHECK(w_hot.size(2) == (K / QK) * block_bytes((int)type), "row bytes / K mismatch");
  TORCH_CHECK(emap.scalar_type() == torch::kInt, "emap int32");
  TORCH_CHECK(y.scalar_type() == torch::kFloat && y.dim() == 2 && y.size(1) == w_hot.size(1) && y.stride(1) == 1, "y[R,N] f32");
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->warpSize == 32, "moe_gemv_h5 assumes wave32");
  c10::cuda::CUDAGuard gd(x.device());
  const int N = w_hot.size(1), E = emap.size(0), G = grp_e.size(0);
  if (G == 0) return;
  const int warps = 8, NRv = nr >= 2 ? 2 : 1;
  dim3 block(warps * 32), grid((N + warps * NRv - 1) / (warps * NRv), G);
  auto st = at::cuda::getCurrentCUDAStream();
  const long eb = w_hot.stride(0), rb = w_hot.stride(1);
#define MH5(TT, TX, R, MM) { moe_gemv_h5_kernel<TT, MM, TX, R><<<grid, block, 0, st>>>((const TX*)x.data_ptr(), x.stride(0), (const uint8_t*)w_hot.data_ptr(), \
                     (const uint8_t*)w_cold.data_ptr(), emap.data_ptr<int>(), eb, rb, N, (int)K, E, grp_e.data_ptr<int>(), grp_beg.data_ptr<int>(), \
                     grp_end.data_ptr<int>(), route_tok_sorted.data_ptr<int>(), y.data_ptr<float>(), y.stride(0)); }
#define MH5M(TT, TX, R) { if (mmax >= 32) MH5(TT, TX, R, 32) else if (mmax >= 16) MH5(TT, TX, R, 16) else MH5(TT, TX, R, 8) }
#define MH5R(TT, TX) { if (NRv == 2) MH5M(TT, TX, 2) else MH5M(TT, TX, 1) }
#define MH5T(TX) switch (type) { case IQ2_XXS: MH5R(IQ2_XXS, TX); break; case IQ2_XS: MH5R(IQ2_XS, TX); break; case IQ2_S: MH5R(IQ2_S, TX); break; case IQ3_XXS: MH5R(IQ3_XXS, TX); break; case IQ3_S: MH5R(IQ3_S, TX); break; case Q3_K: MH5R(Q3_K, TX); break; case MXFP4: MH5R(MXFP4, TX); break; \
                                 default: TORCH_CHECK(false, "kp_iq.moe_gemv_h5: unsupported type ", type); }
  if (x.scalar_type() == torch::kBFloat16) { MH5T(c10::BFloat16) } else if (x.scalar_type() == torch::kFloat) { MH5T(float) }
  else TORCH_CHECK(false, "kp_iq.moe_gemv_h5: x must be bf16 or f32");
#undef MH5T
#undef MH5R
#undef MH5M
#undef MH5
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// moe_gemv_h5 with per-rank cold pools (decode expert balancing): emap < 0 -> c = -1 - emap, pool p = c / cold_per_rank,
// slot c % cold_per_rank, base cold_bases[p] (int64 UVA device pointers of each rank's host stack for this layer/weight). Same math/order.
void moe_gemv_h5b(torch::Tensor x, torch::Tensor w_hot, torch::Tensor cold_bases, int64_t cold_per_rank, torch::Tensor emap, int64_t type, int64_t K,
                  torch::Tensor grp_e, torch::Tensor grp_beg, torch::Tensor grp_end, torch::Tensor route_tok_sorted, torch::Tensor y, int64_t nr, int64_t mmax) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == K, "kp_iq.moe_gemv_h5b: x[T,K]");
  TORCH_CHECK(w_hot.scalar_type() == torch::kUInt8 && w_hot.dim() == 3 && w_hot.is_contiguous(), "w_hot[Eh,N,rb] u8");
  TORCH_CHECK(cold_bases.scalar_type() == torch::kLong && cold_bases.is_cuda() && cold_bases.dim() == 1, "cold_bases int64[P] cuda");
  TORCH_CHECK(cold_per_rank > 0, "cold_per_rank > 0");
  TORCH_CHECK(w_hot.size(2) == (K / QK) * block_bytes((int)type), "row bytes / K mismatch");
  TORCH_CHECK(emap.scalar_type() == torch::kInt, "emap int32");
  TORCH_CHECK(y.scalar_type() == torch::kFloat && y.dim() == 2 && y.size(1) == w_hot.size(1) && y.stride(1) == 1, "y[R,N] f32");
  c10::cuda::CUDAGuard gd(x.device());
  const int N = w_hot.size(1), E = emap.size(0), G = grp_e.size(0);
  if (G == 0) return;
  const int warps = 8, NRv = nr >= 2 ? 2 : 1;
  dim3 block(warps * 32), grid((N + warps * NRv - 1) / (warps * NRv), G);
  auto st = at::cuda::getCurrentCUDAStream();
  const long eb = w_hot.stride(0), rb = w_hot.stride(1);
#define MH5(TT, TX, R, MM) { moe_gemv_h5_kernel<TT, MM, TX, R><<<grid, block, 0, st>>>((const TX*)x.data_ptr(), x.stride(0), (const uint8_t*)w_hot.data_ptr(), \
                     nullptr, emap.data_ptr<int>(), eb, rb, N, (int)K, E, grp_e.data_ptr<int>(), grp_beg.data_ptr<int>(), \
                     grp_end.data_ptr<int>(), route_tok_sorted.data_ptr<int>(), y.data_ptr<float>(), y.stride(0), \
                     (const long long*)cold_bases.data_ptr<int64_t>(), (int)cold_per_rank); }
#define MH5M(TT, TX, R) { if (mmax >= 32) MH5(TT, TX, R, 32) else if (mmax >= 16) MH5(TT, TX, R, 16) else MH5(TT, TX, R, 8) }
#define MH5R(TT, TX) { if (NRv == 2) MH5M(TT, TX, 2) else MH5M(TT, TX, 1) }
#define MH5T(TX) switch (type) { case IQ2_XXS: MH5R(IQ2_XXS, TX); break; case IQ2_XS: MH5R(IQ2_XS, TX); break; case IQ2_S: MH5R(IQ2_S, TX); break; case IQ3_XXS: MH5R(IQ3_XXS, TX); break; case IQ3_S: MH5R(IQ3_S, TX); break; case Q3_K: MH5R(Q3_K, TX); break; case MXFP4: MH5R(MXFP4, TX); break; \
                                 default: TORCH_CHECK(false, "kp_iq.moe_gemv_h5b: unsupported type ", type); }
  if (x.scalar_type() == torch::kBFloat16) { MH5T(c10::BFloat16) } else if (x.scalar_type() == torch::kFloat) { MH5T(float) }
  else TORCH_CHECK(false, "kp_iq.moe_gemv_h5b: x must be bf16 or f32");
#undef MH5T
#undef MH5R
#undef MH5M
#undef MH5
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// LDS-table variant of moe_gemv_hs (bitwise identical values and order).
template <int T>
__global__ void __launch_bounds__(256) moe_gemv_hs2_kernel(const c10::BFloat16* __restrict__ x, long ldx, const uint8_t* __restrict__ w_hot,
    const uint8_t* __restrict__ w_cold, const int* __restrict__ emap, long expert_bytes, long row_bytes, int N, int K, int E,
    const int* __restrict__ grp_e, const int* __restrict__ grp_beg, const int* __restrict__ grp_end, const int* __restrict__ route_tok_sorted,
    float* __restrict__ y, long ldy) {
  constexpr int MM = 64;
  __shared__ uint4 Xs[MM * 32];                // [route][lane] -> 8 bf16
  __shared__ uint64_t sg[GridT<T>::n];
  __shared__ uint8_t ss[128];
  const int g = blockIdx.y;
  const int e = grp_e[g];
  if (e < 0 || e >= E) return;
  const int beg = grp_beg[g], end = grp_end[g];
  if (beg >= end) return;
  for (int i = threadIdx.x; i < GridT<T>::n; i += blockDim.x) {
    if constexpr (T == IQ2_XXS) sg[i] = kp_iq2xxs_grid[i];
    else if constexpr (T == IQ2_XS) sg[i] = kp_iq2xs_grid[i];
    else if constexpr (T == IQ2_S) sg[i] = kp_iq2s_grid[i];
  }
  for (int i = threadIdx.x; i < 128; i += blockDim.x) ss[i] = kp_ksigns_iq2xs[i];
  __syncthreads();
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;      // gfx10 wave32
  const int n = blockIdx.x * 8 + warp;
  const bool live = n < N;
  const int m_ = emap[e];
  const uint8_t* wr = (m_ >= 0 ? w_hot + (long)m_ * expert_bytes : w_cold + (long)(-1 - m_) * expert_bytes) + (long)(live ? n : 0) * row_bytes;
  const int nb = K / QK, tid = lane, koff = 32 * (tid % 8) + 8 * (tid / 8);
  for (int r0 = beg; r0 < end; r0 += MM) {
    const int nr = min(MM, end - r0);
    float acc[MM];
    #pragma unroll
    for (int m = 0; m < MM; ++m) acc[m] = 0.0f;
    for (int k = 0; k < nb; ++k) {
      __syncthreads();
      for (int idx = threadIdx.x; idx < MM * 32; idx += 256) {
        const int m = idx / 32, l = idx % 32;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (m < nr) {
          const int ko = 32 * (l % 8) + 8 * (l / 8);
          v = *reinterpret_cast<const uint4*>(x + (long)route_tok_sorted[r0 + m] * ldx + (long)k * QK + ko);
        }
        Xs[idx] = v;
      }
      __syncthreads();
      if (!live) continue;
      float v[8];
      deq8s<T>(wr + (long)k * block_bytes(T), tid, v, sg, ss);
      #pragma unroll
      for (int m = 0; m < MM; ++m) {
        if (m < nr) {
          const uint4 q = Xs[m * 32 + lane];
          const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t bits = (j & 1) ? (w4[j >> 1] & 0xffff0000u) : (w4[j >> 1] << 16);
            float xv; memcpy(&xv, &bits, 4);
            acc[m] = __fmaf_rn(xv, v[j], acc[m]);
          }
        }
      }
    }
    if (live) {
      #pragma unroll
      for (int m = 0; m < MM; ++m) {
        float s = acc[m];
        for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, 32));
        acc[m] = s;
      }
      if (lane == 0) for (int m = 0; m < nr; ++m) y[(long)(r0 + m) * ldy + n] = acc[m];
    }
  }
}

void moe_gemv_hs2(torch::Tensor x, torch::Tensor w_hot, torch::Tensor w_cold, torch::Tensor emap, int64_t type, int64_t K, torch::Tensor grp_e,
                 torch::Tensor grp_beg, torch::Tensor grp_end, torch::Tensor route_tok_sorted, torch::Tensor y) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == K, "x[T,K] bf16");
  TORCH_CHECK((x.stride(0) * 2) % 16 == 0 && ((uintptr_t)x.data_ptr() % 16) == 0, "x rows must be 16-byte aligned");
  TORCH_CHECK(w_hot.scalar_type() == torch::kUInt8 && w_hot.dim() == 3 && w_hot.is_contiguous() && w_cold.is_contiguous(), "w u8");
  TORCH_CHECK(w_hot.size(2) == (K / QK) * block_bytes((int)type), "row bytes / K mismatch");
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->warpSize == 32, "moe_gemv_hs2 assumes wave32");
  c10::cuda::CUDAGuard gd(x.device());
  const int N = w_hot.size(1), E = emap.size(0), G = grp_e.size(0);
  if (G == 0) return;
  dim3 block(256), grid((N + 7) / 8, G);
  auto st = at::cuda::getCurrentCUDAStream();
  const long eb = w_hot.stride(0), rb = w_hot.stride(1);
#define MHS(TT) { moe_gemv_hs2_kernel<TT><<<grid, block, 0, st>>>((const c10::BFloat16*)x.data_ptr(), x.stride(0), (const uint8_t*)w_hot.data_ptr(), \
                   (const uint8_t*)w_cold.data_ptr(), emap.data_ptr<int>(), eb, rb, N, (int)K, E, grp_e.data_ptr<int>(), grp_beg.data_ptr<int>(), \
                   grp_end.data_ptr<int>(), route_tok_sorted.data_ptr<int>(), y.data_ptr<float>(), y.stride(0)); }
  switch (type) { case IQ2_XXS: MHS(IQ2_XXS); break; case IQ2_XS: MHS(IQ2_XS); break; case IQ2_S: MHS(IQ2_S); break;
                  case IQ3_XXS: MHS(IQ3_XXS); break; case IQ3_S: MHS(IQ3_S); break; case Q3_K: MHS(Q3_K); break; case MXFP4: MHS(MXFP4); break; default: TORCH_CHECK(false, "kp_iq: unsupported type ", type); }
#undef MHS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------- tiled two-tier MoE GEMM for prefill ----------------
// Block = (64 output rows) x (one expert group); routes of the group are processed in chunks of 32. For each 256-superblock the
// tile's 64 rows are dequantized ONCE (ggml-exact fp32 values) into LDS in two 128-column halves and reused by all 32 routes
// (X half also staged in LDS). Each thread owns 1 row x 8 routes; accumulation order per output is fixed (superblock ascending,
// half 0 then 1, k ascending) -> deterministic. Not bitwise equal to the GEMV path (different summation order).
constexpr int TBN = 64, THK = 128, TWS = THK + 1;   // +1 pad: lanes read different rows at the same k
template <int T, typename TX, int TBM>
__global__ void __launch_bounds__(256) moe_gemm_h_kernel(const TX* __restrict__ x, long ldx, const uint8_t* __restrict__ w_hot,
    const uint8_t* __restrict__ w_cold, const int* __restrict__ emap, long expert_bytes, long row_bytes, int N, int K, int E,
    const int* __restrict__ grp_e, const int* __restrict__ grp_beg, const int* __restrict__ grp_end, const int* __restrict__ route_tok_sorted,
    float* __restrict__ y, long ldy) {
  __shared__ float Ws[TBN * TWS];
  __shared__ float Xs[TBM * THK];
  const int g = blockIdx.y;
  const int e = grp_e[g];
  if (e < 0 || e >= E) return;
  const int beg = grp_beg[g], end = grp_end[g];
  if (beg >= end) return;
  const int n0 = blockIdx.x * TBN;
  const int m_ = emap[e];
  const uint8_t* wbase = (m_ >= 0 ? w_hot + (long)m_ * expert_bytes : w_cold + (long)(-1 - m_) * expert_bytes);
  const int t = threadIdx.x;
  constexpr int RPT = TBM * TBN / 256;   // routes per thread
  const int my_row = t % TBN, my_m0 = (t / TBN) * RPT;
  const int nb = K / QK;
  for (int r0 = beg; r0 < end; r0 += TBM) {
    const int nr = min(TBM, end - r0);
    float acc[RPT];
    #pragma unroll
    for (int i = 0; i < RPT; ++i) acc[i] = 0.f;
    for (int k = 0; k < nb; ++k) {
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        __syncthreads();
        // dequant: 64 rows x 16 lane-tasks (each 8 values) = 1024 tasks / 256 threads
        for (int task = t; task < TBN * 16; task += 256) {
          const int r = task / 16, j = task % 16;
          const int il = j / 4, ib = 4 * h + (j % 4), tid = il * 8 + ib;
          float v[8];
          const int n = n0 + r;
          if (n < N) deq8<T>(wbase + (long)n * row_bytes + (long)k * block_bytes(T), tid, v);
          else {
            #pragma unroll
            for (int q = 0; q < 8; ++q) v[q] = 0.f;
          }
          const int c = 32 * (ib - 4 * h) + 8 * il;     // column inside this 128-half
          #pragma unroll
          for (int q = 0; q < 8; ++q) Ws[r * TWS + c + q] = v[q];
        }
        // X half: 32 routes x 128 values
        for (int idx = t; idx < TBM * THK; idx += 256) {
          const int m = idx / THK, c = idx % THK;
          Xs[idx] = (m < nr) ? static_cast<float>(x[(long)route_tok_sorted[r0 + m] * ldx + (long)k * QK + h * THK + c]) : 0.f;
        }
        __syncthreads();
        const float* wr = Ws + my_row * TWS;
        #pragma unroll 4
        for (int c = 0; c < THK; ++c) {
          const float wv = wr[c];
          #pragma unroll
          for (int i = 0; i < RPT; ++i) acc[i] = __fmaf_rn(wv, Xs[(my_m0 + i) * THK + c], acc[i]);
        }
      }
    }
    const int n = n0 + my_row;
    if (n < N) {
      #pragma unroll
      for (int i = 0; i < RPT; ++i) if (my_m0 + i < nr) y[(long)(r0 + my_m0 + i) * ldy + n] = acc[i];
    }
  }
}

void moe_gemm_h(torch::Tensor x, torch::Tensor w_hot, torch::Tensor w_cold, torch::Tensor emap, int64_t type, int64_t K, torch::Tensor grp_e,
                torch::Tensor grp_beg, torch::Tensor grp_end, torch::Tensor route_tok_sorted, torch::Tensor y, int64_t bm) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == K, "kp_iq.moe_gemm_h: x[T,K]");
  TORCH_CHECK(w_hot.scalar_type() == torch::kUInt8 && w_hot.dim() == 3 && w_hot.is_contiguous() && w_cold.is_contiguous(), "w u8 contiguous");
  TORCH_CHECK(w_hot.size(2) == (K / QK) * block_bytes((int)type), "row bytes / K mismatch");
  TORCH_CHECK(y.scalar_type() == torch::kFloat && y.size(1) == w_hot.size(1) && y.stride(1) == 1, "y[R,N] f32");
  c10::cuda::CUDAGuard gd(x.device());
  const int N = w_hot.size(1), E = emap.size(0), G = grp_e.size(0);
  if (G == 0) return;
  dim3 block(256), grid((N + TBN - 1) / TBN, G);
  auto st = at::cuda::getCurrentCUDAStream();
  const long eb = w_hot.stride(0), rb = w_hot.stride(1);
#define MGM1(TT, TX, BMV) { moe_gemm_h_kernel<TT, TX, BMV><<<grid, block, 0, st>>>((const TX*)x.data_ptr(), x.stride(0), (const uint8_t*)w_hot.data_ptr(), \
                     (const uint8_t*)w_cold.data_ptr(), emap.data_ptr<int>(), eb, rb, N, (int)K, E, grp_e.data_ptr<int>(), grp_beg.data_ptr<int>(), \
                     grp_end.data_ptr<int>(), route_tok_sorted.data_ptr<int>(), y.data_ptr<float>(), y.stride(0)); }
#define MGM(TT, TX) { if (bm >= 32) MGM1(TT, TX, 32) else if (bm >= 16) MGM1(TT, TX, 16) else MGM1(TT, TX, 8) }
#define MGMT(TX) switch (type) { case IQ2_XXS: MGM(IQ2_XXS, TX); break; case IQ2_XS: MGM(IQ2_XS, TX); break; case IQ2_S: MGM(IQ2_S, TX); break; \
                                 case IQ3_XXS: MGM(IQ3_XXS, TX); break; case IQ3_S: MGM(IQ3_S, TX); break; case Q3_K: MGM(Q3_K, TX); break; case MXFP4: MGM(MXFP4, TX); break; default: TORCH_CHECK(false, "kp_iq: unsupported type ", type); }
  if (x.scalar_type() == torch::kBFloat16) { MGMT(c10::BFloat16) } else if (x.scalar_type() == torch::kFloat) { MGMT(float) }
  else TORCH_CHECK(false, "kp_iq.moe_gemm_h: x must be bf16 or f32");
#undef MGMT
#undef MGM
#undef MGM1
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------- prefill GEMV with the activation tile shared in LDS ----------------
// Same math and per-lane order as moe_gemv_h_kernel<T, 64> (bitwise-identical results) but the 64-route x tile of each superblock
// is loaded once per block into LDS in lane-major order [route][lane][8 bf16] and every warp (output row) reads its 16 B per route
// conflict-free, instead of each of the 8 warps re-reading x from L1/L2.
template <int T>
__global__ void __launch_bounds__(256) moe_gemv_hs_kernel(const c10::BFloat16* __restrict__ x, long ldx, const uint8_t* __restrict__ w_hot,
    const uint8_t* __restrict__ w_cold, const int* __restrict__ emap, long expert_bytes, long row_bytes, int N, int K, int E,
    const int* __restrict__ grp_e, const int* __restrict__ grp_beg, const int* __restrict__ grp_end, const int* __restrict__ route_tok_sorted,
    float* __restrict__ y, long ldy) {
  constexpr int MM = 64;
  __shared__ uint4 Xs[MM * 32];                // [route][lane] -> 8 bf16
  const int g = blockIdx.y;
  const int e = grp_e[g];
  if (e < 0 || e >= E) return;
  const int beg = grp_beg[g], end = grp_end[g];
  if (beg >= end) return;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;      // gfx10 wave32
  const int n = blockIdx.x * 8 + warp;
  const bool live = n < N;
  const int m_ = emap[e];
  const uint8_t* wr = (m_ >= 0 ? w_hot + (long)m_ * expert_bytes : w_cold + (long)(-1 - m_) * expert_bytes) + (long)(live ? n : 0) * row_bytes;
  const int nb = K / QK, tid = lane, koff = 32 * (tid % 8) + 8 * (tid / 8);
  for (int r0 = beg; r0 < end; r0 += MM) {
    const int nr = min(MM, end - r0);
    float acc[MM];
    #pragma unroll
    for (int m = 0; m < MM; ++m) acc[m] = 0.0f;
    for (int k = 0; k < nb; ++k) {
      __syncthreads();
      for (int idx = threadIdx.x; idx < MM * 32; idx += 256) {
        const int m = idx / 32, l = idx % 32;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (m < nr) {
          const int ko = 32 * (l % 8) + 8 * (l / 8);
          v = *reinterpret_cast<const uint4*>(x + (long)route_tok_sorted[r0 + m] * ldx + (long)k * QK + ko);
        }
        Xs[idx] = v;
      }
      __syncthreads();
      if (!live) continue;
      float v[8];
      deq8<T>(wr + (long)k * block_bytes(T), tid, v);
      #pragma unroll
      for (int m = 0; m < MM; ++m) {
        if (m < nr) {
          const uint4 q = Xs[m * 32 + lane];
          const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t bits = (j & 1) ? (w4[j >> 1] & 0xffff0000u) : (w4[j >> 1] << 16);
            float xv; memcpy(&xv, &bits, 4);
            acc[m] = __fmaf_rn(xv, v[j], acc[m]);
          }
        }
      }
    }
    if (live) {
      #pragma unroll
      for (int m = 0; m < MM; ++m) {
        float s = acc[m];
        for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, 32));
        acc[m] = s;
      }
      if (lane == 0) for (int m = 0; m < nr; ++m) y[(long)(r0 + m) * ldy + n] = acc[m];
    }
  }
}

void moe_gemv_hs(torch::Tensor x, torch::Tensor w_hot, torch::Tensor w_cold, torch::Tensor emap, int64_t type, int64_t K, torch::Tensor grp_e,
                 torch::Tensor grp_beg, torch::Tensor grp_end, torch::Tensor route_tok_sorted, torch::Tensor y) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == K, "x[T,K] bf16");
  TORCH_CHECK((x.stride(0) * 2) % 16 == 0 && ((uintptr_t)x.data_ptr() % 16) == 0, "x rows must be 16-byte aligned");
  TORCH_CHECK(w_hot.scalar_type() == torch::kUInt8 && w_hot.dim() == 3 && w_hot.is_contiguous() && w_cold.is_contiguous(), "w u8");
  TORCH_CHECK(w_hot.size(2) == (K / QK) * block_bytes((int)type), "row bytes / K mismatch");
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->warpSize == 32, "moe_gemv_hs assumes wave32");
  c10::cuda::CUDAGuard gd(x.device());
  const int N = w_hot.size(1), E = emap.size(0), G = grp_e.size(0);
  if (G == 0) return;
  dim3 block(256), grid((N + 7) / 8, G);
  auto st = at::cuda::getCurrentCUDAStream();
  const long eb = w_hot.stride(0), rb = w_hot.stride(1);
#define MHS(TT) { moe_gemv_hs_kernel<TT><<<grid, block, 0, st>>>((const c10::BFloat16*)x.data_ptr(), x.stride(0), (const uint8_t*)w_hot.data_ptr(), \
                   (const uint8_t*)w_cold.data_ptr(), emap.data_ptr<int>(), eb, rb, N, (int)K, E, grp_e.data_ptr<int>(), grp_beg.data_ptr<int>(), \
                   grp_end.data_ptr<int>(), route_tok_sorted.data_ptr<int>(), y.data_ptr<float>(), y.stride(0)); }
  switch (type) { case IQ2_XXS: MHS(IQ2_XXS); break; case IQ2_XS: MHS(IQ2_XS); break; case IQ2_S: MHS(IQ2_S); break;
                  case IQ3_XXS: MHS(IQ3_XXS); break; case IQ3_S: MHS(IQ3_S); break; case Q3_K: MHS(Q3_K); break; case MXFP4: MHS(MXFP4); break; default: TORCH_CHECK(false, "kp_iq: unsupported type ", type); }
#undef MHS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------- register-blocked prefill GEMV (NR rows per warp) ----------------
// moe_gemv_hs math/order per output (k ascending, j ascending fmaf, same butterfly) -> BITWISE identical, but each warp owns NR
// output rows so every x value read from LDS (and its bf16->fp32 conversion) feeds NR FMAs instead of one. MM routes per tile.
template <int T, int NR, int MM, int THREADS, bool UNROLL_STORE = false, typename Out = float>
__global__ void __launch_bounds__(THREADS) moe_gemv_hs3_kernel(const c10::BFloat16* __restrict__ x, long ldx, const uint8_t* __restrict__ w_hot,
    const uint8_t* __restrict__ w_cold, const int* __restrict__ emap, long expert_bytes, long row_bytes, int N, int K, int E,
    const int* __restrict__ grp_e, const int* __restrict__ grp_beg, const int* __restrict__ grp_end, const int* __restrict__ route_tok_sorted,
    Out* __restrict__ y, long ldy, int tier) {
  __shared__ uint4 Xs[MM * 32];
  const int g = blockIdx.y;
  const int e = grp_e[g];
  if (e < 0 || e >= E) return;
  const int beg = grp_beg[g], end = grp_end[g];
  if (beg >= end) return;
  const int m_ = emap[e];
  if ((tier == 1 && m_ < 0) || (tier == 2 && m_ >= 0)) return;   // 1: VRAM experts only, 2: host experts only, 0: all
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int n0 = (blockIdx.x * (THREADS / 32) + warp) * NR;
  const bool live = n0 < N;
  const uint8_t* wb = (m_ >= 0 ? w_hot + (long)m_ * expert_bytes : w_cold + (long)(-1 - m_) * expert_bytes);
  const int nb = K / QK, tid = lane;
  for (int r0 = beg; r0 < end; r0 += MM) {
    const int nr = min(MM, end - r0);
    float acc[NR][MM];
    #pragma unroll
    for (int r = 0; r < NR; ++r)
      #pragma unroll
      for (int m = 0; m < MM; ++m) acc[r][m] = 0.0f;
    for (int k = 0; k < nb; ++k) {
      __syncthreads();
      for (int idx = threadIdx.x; idx < MM * 32; idx += THREADS) {
        const int m = idx / 32, l = idx % 32;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (m < nr) {
          const int ko = 32 * (l % 8) + 8 * (l / 8);
          v = *reinterpret_cast<const uint4*>(x + (long)route_tok_sorted[r0 + m] * ldx + (long)k * QK + ko);
        }
        Xs[idx] = v;
      }
      __syncthreads();
      if (!live) continue;
      float v[NR][8];
      #pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n = min(n0 + r, N - 1);
        deq8<T>(wb + (long)n * row_bytes + (long)k * block_bytes(T), tid, v[r]);
      }
      #pragma unroll
      for (int m = 0; m < MM; ++m) {
        if (m < nr) {
          const uint4 q = Xs[m * 32 + lane];
          const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
          float xv[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t bits = (j & 1) ? (w4[j >> 1] & 0xffff0000u) : (w4[j >> 1] << 16);
            memcpy(&xv[j], &bits, 4);
          }
          #pragma unroll
          for (int r = 0; r < NR; ++r)
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][m] = __fmaf_rn(xv[j], v[r][j], acc[r][m]);
        }
      }
    }
    if (live) {
      #pragma unroll
      for (int r = 0; r < NR; ++r)
        #pragma unroll
        for (int m = 0; m < MM; ++m) {
          float s = acc[r][m];
          for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, 32));
          acc[r][m] = s;
        }
      if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
          const int n = n0 + r;
          if (n < N) {
            if constexpr (UNROLL_STORE) {
              // Keep the route index compile-time constant, including for a partial tile.
              #pragma unroll
              for (int m = 0; m < MM; ++m) {
                if (m < nr) y[(long)(r0 + m) * ldy + n] = static_cast<Out>(acc[r][m]);
              }
            } else {
              for (int m = 0; m < nr; ++m) y[(long)(r0 + m) * ldy + n] = static_cast<Out>(acc[r][m]);
            }
          }
        }
      }
    }
  }
}

void moe_gemv_hs3(torch::Tensor x, torch::Tensor w_hot, torch::Tensor w_cold, torch::Tensor emap, int64_t type, int64_t K, torch::Tensor grp_e,
                  torch::Tensor grp_beg, torch::Tensor grp_end, torch::Tensor route_tok_sorted, torch::Tensor y, int64_t nr, int64_t mm, int64_t tier, bool unroll_store) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == K, "x[T,K] bf16");
  TORCH_CHECK((x.stride(0) * 2) % 16 == 0 && ((uintptr_t)x.data_ptr() % 16) == 0, "x rows must be 16-byte aligned");
  TORCH_CHECK(w_hot.scalar_type() == torch::kUInt8 && w_hot.dim() == 3 && w_hot.is_contiguous() && w_cold.is_contiguous(), "w u8");
  TORCH_CHECK(w_hot.size(2) == (K / QK) * block_bytes((int)type), "row bytes / K mismatch");
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->warpSize == 32, "moe_gemv_hs3 assumes wave32");
  c10::cuda::CUDAGuard gd(x.device());
  const int N = w_hot.size(1), E = emap.size(0), G = grp_e.size(0);
  if (G == 0) return;
  const int NRv = nr >= 4 ? 4 : (nr >= 2 ? 2 : 1);
  auto st = at::cuda::getCurrentCUDAStream();
  const long eb = w_hot.stride(0), rb = w_hot.stride(1);
#define MHS3O(TT, R, M, W, S, Out) { const int rows = (W / 32) * R; \
  moe_gemv_hs3_kernel<TT, R, M, W, S, Out><<<dim3((N + rows - 1) / rows, G), dim3(W), 0, st>>>((const c10::BFloat16*)x.data_ptr(), x.stride(0), (const uint8_t*)w_hot.data_ptr(), \
                   (const uint8_t*)w_cold.data_ptr(), emap.data_ptr<int>(), eb, rb, N, (int)K, E, grp_e.data_ptr<int>(), grp_beg.data_ptr<int>(), \
                   grp_end.data_ptr<int>(), route_tok_sorted.data_ptr<int>(), y.data_ptr<Out>(), y.stride(0), (int)tier); }
#define MHS3S(TT, R, M, W, S) MHS3O(TT, R, M, W, S, float)
#define MHS3W(TT, R, M, W) MHS3S(TT, R, M, W, false)
#define MHS3(TT, R, M) MHS3W(TT, R, M, 256)
#define MHS3C(TT) { if (NRv == 4) MHS3(TT, 4, 16) else if (NRv == 2) { if (mm >= 32) MHS3(TT, 2, 32) else MHS3(TT, 2, 16) } else MHS3(TT, 1, 64) }
#define MHS3IQ2(TT) { \
  if (unroll_store && tier == 2 && NRv == 1 && mm == 64) MHS3S(TT, 1, 64, 256, true) \
  else if (tier == 2 && NRv == 2 && mm == 64) MHS3W(TT, 2, 64, 128) \
  else if (tier == 2 && NRv == 2 && mm == 48) MHS3W(TT, 2, 48, 128) \
  else if (tier == 2 && NRv == 1 && mm == 48) MHS3W(TT, 1, 48, 128) \
  else if (tier == 2 && NRv == 1 && mm == 96) MHS3(TT, 1, 96) \
  else MHS3C(TT) }
  if (y.scalar_type() == torch::kBFloat16) {
    TORCH_CHECK(y.is_cuda() && y.device() == x.device() && y.dim() == 2 && y.size(1) == N && y.stride(1) == 1,
                "moe_gemv_hs3: BF16 output must be CUDA [routes, N] with contiguous rows");
    const bool cold = tier == 2 && NRv == 1 && mm == 64;
    TORCH_CHECK(cold || (tier != 2 && NRv == 2 && mm < 32),
                "moe_gemv_hs3: compact output requires the standard prefill kernel shapes");
#define MHS3BF(TT) { \
      if (cold) MHS3O(TT, 1, 64, 256, false, c10::BFloat16) \
      else MHS3O(TT, 2, 16, 256, false, c10::BFloat16) }
#define MHS3BFIQ2(TT) { \
      if (cold && unroll_store) MHS3O(TT, 1, 64, 256, true, c10::BFloat16) \
      else MHS3BF(TT) }
    switch (type) {
      case IQ2_XXS: MHS3BFIQ2(IQ2_XXS); break;
      case IQ2_XS: MHS3BFIQ2(IQ2_XS); break;
      case IQ2_S: MHS3BFIQ2(IQ2_S); break;
      case IQ3_XXS: MHS3BF(IQ3_XXS); break;
      case IQ3_S: MHS3BF(IQ3_S); break;
      case Q3_K: MHS3BF(Q3_K); break;
      case MXFP4: MHS3BF(MXFP4); break;
      default: TORCH_CHECK(false, "kp_iq: unsupported type ", type);
    }
#undef MHS3BFIQ2
#undef MHS3BF
  } else {
    switch (type) { case IQ2_XXS: MHS3IQ2(IQ2_XXS); break; case IQ2_XS: MHS3IQ2(IQ2_XS); break; case IQ2_S: MHS3IQ2(IQ2_S); break;
                    case IQ3_XXS: MHS3C(IQ3_XXS); break; case IQ3_S: MHS3C(IQ3_S); break; case Q3_K: MHS3C(Q3_K); break; case MXFP4: MHS3C(MXFP4); break; default: TORCH_CHECK(false, "kp_iq: unsupported type ", type); }
  }
#undef MHS3IQ2
#undef MHS3C
#undef MHS3
#undef MHS3W
#undef MHS3S
#undef MHS3O
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------- fused MoE activation glue (decode/prefill) ----------------
// Replaces: gate = bf16(gs).f32; up = bf16(us).f32; gate = min(gate, L); up = clamp(up, -L, L); act = silu(gate) * up;
// act *= w[row]; out = bf16(act)   (torch: 10+ elementwise launches). silu exactly as torch: x / (1 + expf(-x)).
__global__ void moe_act_kernel(const float* __restrict__ gs, const float* __restrict__ us, const float* __restrict__ w, int rows, int I,
                               float limit, int has_limit, c10::BFloat16* __restrict__ out) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long n = (long)rows * I;
  if (idx >= n) return;
  const int r = idx / I;
  float g = static_cast<float>(c10::BFloat16(gs[idx]));
  float u = static_cast<float>(c10::BFloat16(us[idx]));
  if (has_limit) {
    g = (g != g) ? g : fminf(g, limit);
    u = (u != u) ? u : fminf(fmaxf(u, -limit), limit);
  }
  float a = g / (1.0f + expf(-g));
  a = a * u;
  a = a * w[r];
  out[idx] = c10::BFloat16(a);
}

torch::Tensor moe_act(torch::Tensor gs, torch::Tensor us, torch::Tensor w, double limit, int64_t has_limit) {
  TORCH_CHECK(gs.is_cuda() && gs.scalar_type() == torch::kFloat && us.scalar_type() == torch::kFloat && w.scalar_type() == torch::kFloat, "f32");
  TORCH_CHECK(gs.is_contiguous() && us.is_contiguous() && w.is_contiguous() && gs.sizes() == us.sizes() && gs.dim() == 2 && w.numel() == gs.size(0), "shapes");
  c10::cuda::CUDAGuard gd(gs.device());
  auto out = torch::empty(gs.sizes(), gs.options().dtype(torch::kBFloat16));
  const long n = gs.numel();
  if (n == 0) return out;
  moe_act_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(gs.data_ptr<float>(), us.data_ptr<float>(), w.data_ptr<float>(),
      (int)gs.size(0), (int)gs.size(1), (float)limit, (int)has_limit, (c10::BFloat16*)out.data_ptr());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ---------------- fused MoE activation + checkpoint block rounding (exact == moe_act then kp_v41_iq_qdq.round_blocks) --
// One workgroup of 128 threads per 128-element block of the activation tensor: computes a = silu(bf16(gs)) * bf16(us) * w[row]
// exactly as moe_act_kernel, rounds it to BF16, then applies the same per-128-block E4M3-grid rounding as the Triton kernel
// (peak over the block -> scale_exp -> per-value step_exp -> round-half-to-even -> re-encode, NaN block -> 0x7fc0).
__global__ void __launch_bounds__(128) moe_act_round_kernel(const float* __restrict__ gs, const float* __restrict__ us,
                                                            const float* __restrict__ w, int I, float limit, int has_limit,
                                                            c10::BFloat16* __restrict__ out) {
  const long idx = (long)blockIdx.x * 128 + threadIdx.x;
  const int r = idx / I;
  float g = static_cast<float>(c10::BFloat16(gs[idx]));
  float u = static_cast<float>(c10::BFloat16(us[idx]));
  if (has_limit) {
    g = (g != g) ? g : fminf(g, limit);
    u = (u != u) ? u : fminf(fmaxf(u, -limit), limit);
  }
  float a = g / (1.0f + expf(-g));
  a = a * u;
  a = a * w[r];
  const c10::BFloat16 ab = c10::BFloat16(a);          // identical conversion to moe_act_kernel's store
  const int bits = (int)(unsigned int)ab.x;
  const int mag = bits & 0x7fff;

  __shared__ int s_peak[4];
  int p = mag;
  for (int o = 16; o; o >>= 1) p = max(p, __shfl_xor(p, o, 32));
  if ((threadIdx.x & 31) == 0) s_peak[threadIdx.x >> 5] = p;
  __syncthreads();
  const int peak = max(max(s_peak[0], s_peak[1]), max(s_peak[2], s_peak[3]));

  // 448 = 1.75 * 2**8; BF16 mantissa 96 is exactly 1.75. Clamp matches the Triton kernel's -22 floor.
  int scale_exp = (peak >> 7) - 127 - 8 + (((peak & 127) > 96) ? 1 : 0);
  if (scale_exp < -22) scale_exp = -22;
  int step_exp = (mag >> 7) - 127 - 3;
  if (step_exp < scale_exp - 9) step_exp = scale_exp - 9;
  const float value = __int_as_float(mag << 16);
  const float inv_step = __int_as_float((127 - step_exp) << 23);
  const float step = __int_as_float((127 + step_exp) << 23);
  const float units = value * inv_step;
  const int lower = (int)units;                       // trunc, as in Triton
  const float frac = units - (float)lower;
  const int up = (frac > 0.5f || (frac == 0.5f && (lower & 1) != 0)) ? 1 : 0;
  const float rounded = (float)(lower + up) * step;
  int enc = (__float_as_int(rounded) >> 16) | (bits & 0x8000);
  if (peak >= 0x7f80) enc = 0x7fc0;
  c10::BFloat16 r16; r16.x = (unsigned short)enc;
  out[idx] = r16;
}

torch::Tensor moe_act_round(torch::Tensor gs, torch::Tensor us, torch::Tensor w, double limit, int64_t has_limit) {
  TORCH_CHECK(gs.is_cuda() && gs.scalar_type() == torch::kFloat && us.scalar_type() == torch::kFloat && w.scalar_type() == torch::kFloat, "f32");
  TORCH_CHECK(gs.is_contiguous() && us.is_contiguous() && w.is_contiguous() && gs.sizes() == us.sizes() && gs.dim() == 2 && w.numel() == gs.size(0), "shapes");
  TORCH_CHECK(gs.size(1) % 128 == 0, "moe_act_round needs the row length to be a multiple of 128");
  c10::cuda::CUDAGuard gd(gs.device());
  auto out = torch::empty(gs.sizes(), gs.options().dtype(torch::kBFloat16));
  const long n = gs.numel();
  if (n == 0) return out;
  moe_act_round_kernel<<<n / 128, 128, 0, at::cuda::getCurrentCUDAStream()>>>(gs.data_ptr<float>(), us.data_ptr<float>(),
      w.data_ptr<float>(), (int)gs.size(1), (float)limit, (int)has_limit, (c10::BFloat16*)out.data_ptr());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ---------------- fused MoE combine (scatter + bf16 round + top-k sum + output cast) ----------------
// out[t, h] = bf16( sum_k bf16(ds[inv[t*topk + k], h]) ) with the sum done as torch's reduce over the k dim: MODE 0 sequential
// (((x0+x1)+x2)+...), MODE 1 four interleaved accumulators a[k%4] combined ((a0+a1)+(a2+a3)). The caller self-checks which mode
// reproduces torch bitwise and uses that one.
template <int MODE>
__global__ void moe_combine_kernel(const float* __restrict__ ds, const long* __restrict__ order, int T, int topk, int H,
                                   c10::BFloat16* __restrict__ out) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)T * H) return;
  const int t = idx / H, h = idx % H;
  (void)order;
  // inv positions are passed via order (route -> sorted position) prepared on the host side as `pos`
  if (MODE == 0) {
    float acc = 0.f;
    for (int k = 0; k < topk; ++k) {
      const long j = order[(long)t * topk + k];
      acc = acc + static_cast<float>(c10::BFloat16(ds[j * H + h]));
    }
    out[idx] = c10::BFloat16(acc);
  } else {
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < topk; ++k) {
      const long j = order[(long)t * topk + k];
      a[k & 3] = a[k & 3] + static_cast<float>(c10::BFloat16(ds[j * H + h]));
    }
    out[idx] = c10::BFloat16((a[0] + a[1]) + (a[2] + a[3]));
  }
}

torch::Tensor moe_combine(torch::Tensor ds, torch::Tensor pos, int64_t T, int64_t topk, int64_t mode) {
  TORCH_CHECK(ds.is_cuda() && ds.scalar_type() == torch::kFloat && ds.is_contiguous() && pos.scalar_type() == torch::kLong, "types");
  const int H = ds.size(1);
  c10::cuda::CUDAGuard gd(ds.device());
  auto out = torch::empty({T, H}, ds.options().dtype(torch::kBFloat16));
  const long n = T * H;
  if (n == 0) return out;
  auto st = at::cuda::getCurrentCUDAStream();
  if (mode == 0) {
    moe_combine_kernel<0><<<(n + 255) / 256, 256, 0, st>>>(ds.data_ptr<float>(), pos.data_ptr<long>(), (int)T, (int)topk, H, (c10::BFloat16*)out.data_ptr());
  } else {
    moe_combine_kernel<1><<<(n + 255) / 256, 256, 0, st>>>(ds.data_ptr<float>(), pos.data_ptr<long>(), (int)T, (int)topk, H, (c10::BFloat16*)out.data_ptr());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ---------------- Engram lookup from a pinned IQ4_NL table (UVA) ----------------
// out[t, h, :] = dequant_iq4_nl(table[ids[t, head_start + h] - vocab_start]) for owned ids, else 0. One 64-thread block per (t, h);
// thread i writes values 4i..4i+3 of the 256-wide row (8 IQ4_NL blocks of 32: fp16 d + 16 nibble bytes; ggml layout: y[j] = d*kv[q[j]&15],
// y[j+16] = d*kv[q[j]>>4]). No host involvement -> graph-capturable; the table may live in host memory (zero-copy).
__device__ int8_t kp_kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
template <typename TI>
__global__ void engram_iq4_kernel(const TI* __restrict__ ids, long ids_st, long ids_sh, const uint8_t* __restrict__ table,
                                  c10::BFloat16* __restrict__ out, long vocab_start, long vocab_end, int head_start, int local_heads,
                                  int total_heads) {
  const long row = blockIdx.x;                 // t * local_heads + h
  const long t = row / local_heads; const int h = row % local_heads;
  const int head = head_start + h;
  long id = -1;
  if (head < total_heads) id = (long)ids[t * ids_st + (long)head * ids_sh];
  const bool owned = head < total_heads && id >= vocab_start && id < vocab_end;
  c10::BFloat16* o = out + row * 256;
  const int i = threadIdx.x;                    // 0..63 -> values 4i..4i+3
  const int blk = (4 * i) / 32, j0 = (4 * i) % 32;
  if (!owned) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) o[4 * i + q] = c10::BFloat16(0.f);
    return;
  }
  const uint8_t* b = table + (id - vocab_start) * 144 + blk * 18;
  __half hd; memcpy(&hd, b, 2); const float d = __half2float(hd);
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int j = j0 + q;
    const uint8_t byte = b[2 + (j & 15)];
    const int nib = (j < 16) ? (byte & 15) : (byte >> 4);
    o[4 * i + q] = c10::BFloat16(d * (float)kp_kvalues_iq4nl[nib]);
  }
}

void engram_iq4(torch::Tensor ids, torch::Tensor table, torch::Tensor out, int64_t vocab_start, int64_t vocab_end, int64_t head_start,
                int64_t local_heads, int64_t total_heads) {
  TORCH_CHECK(table.scalar_type() == torch::kUInt8 && table.dim() == 2 && table.size(1) == 144 && table.is_contiguous(), "table[R,144] u8");
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.is_contiguous() && out.size(-1) == 256, "out[T,H,256] bf16");
  TORCH_CHECK(ids.dim() == 2, "ids[T,heads]");
  c10::cuda::CUDAGuard gd(out.device());
  const long rows = ids.size(0) * local_heads;
  if (rows == 0) return;
  auto st = at::cuda::getCurrentCUDAStream();
#define EIQ(TI) engram_iq4_kernel<TI><<<rows, 64, 0, st>>>((const TI*)ids.data_ptr(), ids.stride(0), ids.stride(1), (const uint8_t*)table.data_ptr(), \
                    (c10::BFloat16*)out.data_ptr(), vocab_start, vocab_end, (int)head_start, (int)local_heads, (int)total_heads)
  if (ids.scalar_type() == torch::kLong) { EIQ(int64_t); } else if (ids.scalar_type() == torch::kInt) { EIQ(int32_t); }
  else TORCH_CHECK(false, "ids must be int32/int64");
#undef EIQ
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ================= FAST MODE (non-exact): int8 activations x IQ int8 codebook via v_dot4_i32_i8 =================
// quant_q8: x[T,K] (bf16/f32) -> xq[T,K] int8, xd[T,K/QB] f32 with xd = amax/127 per QB-block (QB=32 or 256), round-to-nearest.
// moe_gemv_h8: same grouping/two-tier addressing as moe_gemv_h; per lane-superblock the 8 owned weights are the IQ codebook
// magnitudes with signs (|v| <= 127 for every type here) times one float d; the 8-term dot with the int8 activations is exact
// (2x sdot4), scaled by d * xd once. Fixed per-lane order + fixed butterfly -> deterministic, batch-invariant (each route reads
// only its own row). Error = activation int8 rounding only.
template <typename TX, int QB>
__global__ void quant_q8_kernel(const TX* __restrict__ x, long ldx, int K, int8_t* __restrict__ xq, float* __restrict__ xd) {
  const int t = blockIdx.y; const int blk = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; const int lane = threadIdx.x % 32;
  if ((long)blk * QB >= K) return;
  const TX* xr = x + (long)t * ldx + (long)blk * QB;
  constexpr int PER = QB / 32;
  float v[PER]; float am = 0.f;
  #pragma unroll
  for (int i = 0; i < PER; ++i) { v[i] = static_cast<float>(xr[lane * PER + i]); am = fmaxf(am, fabsf(v[i])); }
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  const float d = am / 127.f, id = d > 0.f ? 1.f / d : 0.f;
  #pragma unroll
  for (int i = 0; i < PER; ++i) xq[(long)t * K + (long)blk * QB + lane * PER + i] = (int8_t)__float2int_rn(v[i] * id);
  if (lane == 0) xd[(long)t * (K / QB) + blk] = d;
}

void quant_q8(torch::Tensor x, torch::Tensor xq, torch::Tensor xd, int64_t qb) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1, "quant_q8: x[T,K]");
  const int T = x.size(0), K = x.size(1);
  TORCH_CHECK(K % qb == 0 && (qb == 32 || qb == 256), "quant_q8: qb 32|256");
  TORCH_CHECK(xq.scalar_type() == torch::kChar && xq.is_contiguous() && xd.scalar_type() == torch::kFloat && xd.is_contiguous(), "xq int8, xd f32");
  if (T == 0) return;
  c10::cuda::CUDAGuard gd(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  dim3 block(256), grid((unsigned)((K / qb + 7) / 8), (unsigned)T);
#define QQ(TX, QB) quant_q8_kernel<TX, QB><<<grid, block, 0, st>>>((const TX*)x.data_ptr(), x.stride(0), K, xq.data_ptr<int8_t>(), xd.data_ptr<float>())
  if (x.scalar_type() == torch::kBFloat16) { if (qb == 32) QQ(c10::BFloat16, 32); else QQ(c10::BFloat16, 256); }
  else if (x.scalar_type() == torch::kFloat) { if (qb == 32) QQ(float, 32); else QQ(float, 256); }
  else TORCH_CHECK(false, "quant_q8: bf16/f32");
#undef QQ
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ int pack4(int a, int b, int c, int d) {
  return (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | ((unsigned)(d & 0xff) << 24);
}

// signed int8 codebook values (2 packed ints) and the float factor of lane tid's 8 weights in superblock b. v_true = d * q.
template <int T>
__device__ __forceinline__ void deq8i(const uint8_t* __restrict__ b, int tid, int& q0, int& q1, float& d) {
  const int il = tid / 8, ib = tid % 8;
  const float D = h2f(b);
  int q[8];
  if constexpr (T == IQ2_XXS) {
    const uint8_t* q2 = b + 2 + 8 * ib;
    const uint8_t* grid = (const uint8_t*)(kp_iq2xxs_grid + q2[il]);
    const uint32_t aux32 = (uint32_t)ld16(q2 + 4) | ((uint32_t)ld16(q2 + 6) << 16);
    d = D * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = kp_ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q[j] = (signs & kp_kmask_iq2xs[j]) ? -(int)grid[j] : (int)grid[j];
  } else if constexpr (T == IQ2_XS) {
    const uint8_t* q2 = b + 2 + 8 * ib;
    const uint16_t qq = ld16(q2 + 2 * il);
    const uint8_t* grid = (const uint8_t*)(kp_iq2xs_grid + (qq & 511));
    const uint8_t sc = b[2 + 64 + ib];
    d = D * (0.5f + ((sc >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = kp_ksigns_iq2xs[qq >> 9];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q[j] = (signs & kp_kmask_iq2xs[j]) ? -(int)grid[j] : (int)grid[j];
  } else if constexpr (T == IQ2_S) {
    const uint8_t* qs = b + 2; const uint8_t* qh = b + 2 + 64; const uint8_t* scales = b + 2 + 64 + 8;
    const uint8_t* grid = (const uint8_t*)(kp_iq2s_grid + (qs[4 * ib + il] | ((qh[ib] << (8 - 2 * il)) & 0x300)));
    d = D * (0.5f + ((scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = qs[QK / 8 + 4 * ib + il];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q[j] = (signs & kp_kmask_iq2xs[j]) ? -(int)grid[j] : (int)grid[j];
  } else {
    const uint8_t* q3 = b + 2 + 8 * ib;
    const uint8_t* gas = b + 2 + QK / 4 + 4 * ib;
    const uint8_t* grid1 = (const uint8_t*)(kp_iq3xxs_grid + q3[2 * il + 0]);
    const uint8_t* grid2 = (const uint8_t*)(kp_iq3xxs_grid + q3[2 * il + 1]);
    const uint32_t aux32 = (uint32_t)ld16(gas) | ((uint32_t)ld16(gas + 2) << 16);
    d = D * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = kp_ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      q[j + 0] = (signs & kp_kmask_iq2xs[j + 0]) ? -(int)grid1[j] : (int)grid1[j];
      q[j + 4] = (signs & kp_kmask_iq2xs[j + 4]) ? -(int)grid2[j] : (int)grid2[j];
    }
  }
  q0 = pack4(q[0], q[1], q[2], q[3]); q1 = pack4(q[4], q[5], q[6], q[7]);
}

template <int T, int MMAX, int QB>
__global__ void moe_gemv_h8_kernel(const int8_t* __restrict__ xq, const float* __restrict__ xd, int K, const uint8_t* __restrict__ w_hot,
                                   const uint8_t* __restrict__ w_cold, const int* __restrict__ emap, long expert_bytes, long row_bytes,
                                   int N, int E, const int* __restrict__ grp_e, const int* __restrict__ grp_beg,
                                   const int* __restrict__ grp_end, const int* __restrict__ route_tok_sorted, float* __restrict__ y, long ldy) {
  const int g = blockIdx.y;
  const int e = grp_e[g];
  if (e < 0 || e >= E) return;
  const int beg = grp_beg[g], end = grp_end[g];
  if (beg >= end) return;
  const int lanes = warpSize;
  const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
  const int n = blockIdx.x * (blockDim.x / lanes) + warp;
  if (n >= N) return;
  const int m_ = emap[e];
  const uint8_t* wr = (m_ >= 0 ? w_hot + (long)m_ * expert_bytes : w_cold + (long)(-1 - m_) * expert_bytes) + (long)n * row_bytes;
  const int nb = K / QK, tid = lane & 31, koff = 32 * (tid % 8) + 8 * (tid / 8);
  const int sb0 = lane / 32, sbstep = lanes / 32;
  const int nqb = K / QB;
  for (int r0 = beg; r0 < end; r0 += MMAX) {
    const int nr = min(MMAX, end - r0);
    float acc[MMAX];
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) acc[m] = 0.0f;
    #pragma unroll 2
    for (int k = sb0; k < nb; k += sbstep) {
      int q0, q1; float d;
      deq8i<T>(wr + (long)k * block_bytes(T), tid, q0, q1, d);
      const int kb = k * QK + koff;
      #pragma unroll
      for (int m = 0; m < MMAX; ++m) {
        if (m < nr) {
          const long row = route_tok_sorted[r0 + m];
          const int2 a = *(const int2*)(xq + row * K + kb);
          int s = __builtin_amdgcn_sdot4(a.x, q0, 0, false);
          s = __builtin_amdgcn_sdot4(a.y, q1, s, false);
          acc[m] = __fmaf_rn((float)s, d * xd[row * nqb + kb / QB], acc[m]);
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < MMAX; ++m) {
      float s = acc[m];
      for (int off = lanes / 2; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, lanes));
      acc[m] = s;
    }
    if (lane == 0) for (int m = 0; m < nr; ++m) y[(long)(r0 + m) * ldy + n] = acc[m];
  }
}

void moe_gemv_h8(torch::Tensor xq, torch::Tensor xd, torch::Tensor w_hot, torch::Tensor w_cold, torch::Tensor emap, int64_t type, int64_t K,
                 torch::Tensor grp_e, torch::Tensor grp_beg, torch::Tensor grp_end, torch::Tensor route_tok_sorted, torch::Tensor y, int64_t mmax, int64_t qb) {
  TORCH_CHECK(xq.is_cuda() && xq.scalar_type() == torch::kChar && xq.dim() == 2 && xq.is_contiguous() && xq.size(1) == K, "h8: xq[T,K] int8");
  TORCH_CHECK(xd.scalar_type() == torch::kFloat && xd.is_contiguous() && xd.size(1) == K / qb, "h8: xd[T,K/qb] f32");
  TORCH_CHECK(w_hot.scalar_type() == torch::kUInt8 && w_hot.dim() == 3 && w_hot.is_contiguous() && w_cold.is_contiguous(), "h8: w");
  TORCH_CHECK(w_hot.size(2) == (K / QK) * block_bytes((int)type), "h8: row bytes / K mismatch");
  TORCH_CHECK(y.scalar_type() == torch::kFloat && y.dim() == 2 && y.size(1) == w_hot.size(1) && y.stride(1) == 1, "h8: y[R,N] f32");
  c10::cuda::CUDAGuard gd(xq.device());
  const int N = w_hot.size(1), E = emap.size(0), G = grp_e.size(0);
  if (G == 0) return;
  int ws = at::cuda::getCurrentDeviceProperties()->warpSize;
  const int warps = 8;
  dim3 block(warps * ws), grid((N + warps - 1) / warps, G);
  auto st = at::cuda::getCurrentCUDAStream();
  const long eb = w_hot.stride(0), rb = w_hot.stride(1);
#define H81(TT, MM, QB) { moe_gemv_h8_kernel<TT, MM, QB><<<grid, block, 0, st>>>(xq.data_ptr<int8_t>(), xd.data_ptr<float>(), (int)K, \
      (const uint8_t*)w_hot.data_ptr(), (const uint8_t*)w_cold.data_ptr(), emap.data_ptr<int>(), eb, rb, N, E, grp_e.data_ptr<int>(), \
      grp_beg.data_ptr<int>(), grp_end.data_ptr<int>(), route_tok_sorted.data_ptr<int>(), y.data_ptr<float>(), y.stride(0)); }
#define H8Q(TT, MM) { if (qb == 32) H81(TT, MM, 32) else H81(TT, MM, 256) }
#define H8(TT) { if (mmax >= 64) H8Q(TT, 64) else if (mmax >= 32) H8Q(TT, 32) else H8Q(TT, 16) }
  switch (type) { case IQ2_XXS: H8(IQ2_XXS); break; case IQ2_XS: H8(IQ2_XS); break; case IQ2_S: H8(IQ2_S); break;
                  case IQ3_XXS: H8(IQ3_XXS); break; default: TORCH_CHECK(false, "kp_iq: unsupported type ", type); }
#undef H8
#undef H8Q
#undef H81
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// moe_gemv_h8s: prefill variant of moe_gemv_h8 (64 routes per pass), the block's int8 activation tile and its per-32 scales staged
// in LDS once per superblock (as moe_gemv_hs does for bf16). QB=32 only. Same per-output math/order as h8 (bitwise equal to h8 mmax 64).
template <int T>
__global__ void __launch_bounds__(256) moe_gemv_h8s_kernel(const int8_t* __restrict__ xq, const float* __restrict__ xd, int K,
    const uint8_t* __restrict__ w_hot, const uint8_t* __restrict__ w_cold, const int* __restrict__ emap, long expert_bytes, long row_bytes,
    int N, int E, const int* __restrict__ grp_e, const int* __restrict__ grp_beg, const int* __restrict__ grp_end,
    const int* __restrict__ route_tok_sorted, float* __restrict__ y, long ldy) {
  constexpr int MM = 64;
  __shared__ int2 Xs[MM * 32];
  __shared__ float Ds[MM * 8];
  const int g = blockIdx.y;
  const int e = grp_e[g];
  if (e < 0 || e >= E) return;
  const int beg = grp_beg[g], end = grp_end[g];
  if (beg >= end) return;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int n = blockIdx.x * 8 + warp;
  const bool live = n < N;
  const int m_ = emap[e];
  const uint8_t* wr = (m_ >= 0 ? w_hot + (long)m_ * expert_bytes : w_cold + (long)(-1 - m_) * expert_bytes) + (long)(live ? n : 0) * row_bytes;
  const int nb = K / QK, tid = lane, koff = 32 * (tid % 8) + 8 * (tid / 8);
  const int nqb = K / 32;
  for (int r0 = beg; r0 < end; r0 += MM) {
    const int nr = min(MM, end - r0);
    float acc[MM];
    #pragma unroll
    for (int m = 0; m < MM; ++m) acc[m] = 0.0f;
    for (int k = 0; k < nb; ++k) {
      __syncthreads();
      for (int idx = threadIdx.x; idx < MM * 32; idx += 256) {
        const int m = idx / 32, l = idx % 32;
        int2 v = make_int2(0, 0);
        if (m < nr) {
          const int ko = 32 * (l % 8) + 8 * (l / 8);
          v = *reinterpret_cast<const int2*>(xq + (long)route_tok_sorted[r0 + m] * K + (long)k * QK + ko);
        }
        Xs[idx] = v;
      }
      for (int idx = threadIdx.x; idx < MM * 8; idx += 256) {
        const int m = idx / 8, b = idx % 8;
        Ds[idx] = m < nr ? xd[(long)route_tok_sorted[r0 + m] * nqb + k * 8 + b] : 0.f;
      }
      __syncthreads();
      if (!live) continue;
      int q0, q1; float d;
      deq8i<T>(wr + (long)k * block_bytes(T), tid, q0, q1, d);
      #pragma unroll
      for (int m = 0; m < MM; ++m) {
        if (m < nr) {
          const int2 a = Xs[m * 32 + lane];
          int s = __builtin_amdgcn_sdot4(a.x, q0, 0, false);
          s = __builtin_amdgcn_sdot4(a.y, q1, s, false);
          acc[m] = __fmaf_rn((float)s, d * Ds[m * 8 + (koff / 32)], acc[m]);
        }
      }
    }
    if (live) {
      #pragma unroll
      for (int m = 0; m < MM; ++m) {
        float s = acc[m];
        for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor(s, off, 32));
        acc[m] = s;
      }
      if (lane == 0) for (int m = 0; m < nr; ++m) y[(long)(r0 + m) * ldy + n] = acc[m];
    }
  }
}

void moe_gemv_h8s(torch::Tensor xq, torch::Tensor xd, torch::Tensor w_hot, torch::Tensor w_cold, torch::Tensor emap, int64_t type, int64_t K,
                  torch::Tensor grp_e, torch::Tensor grp_beg, torch::Tensor grp_end, torch::Tensor route_tok_sorted, torch::Tensor y) {
  TORCH_CHECK(xq.scalar_type() == torch::kChar && xq.is_contiguous() && xq.size(1) == K && xd.size(1) == K / 32, "h8s: xq/xd (qb 32)");
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->warpSize == 32, "h8s: wave32 only");
  TORCH_CHECK(y.scalar_type() == torch::kFloat && y.stride(1) == 1 && y.size(1) == w_hot.size(1), "h8s: y");
  c10::cuda::CUDAGuard gd(xq.device());
  const int N = w_hot.size(1), E = emap.size(0), G = grp_e.size(0);
  if (G == 0) return;
  dim3 block(256), grid((N + 7) / 8, G);
  auto st = at::cuda::getCurrentCUDAStream();
  const long eb = w_hot.stride(0), rb = w_hot.stride(1);
#define HS8(TT) moe_gemv_h8s_kernel<TT><<<grid, block, 0, st>>>(xq.data_ptr<int8_t>(), xd.data_ptr<float>(), (int)K, (const uint8_t*)w_hot.data_ptr(), \
      (const uint8_t*)w_cold.data_ptr(), emap.data_ptr<int>(), eb, rb, N, E, grp_e.data_ptr<int>(), grp_beg.data_ptr<int>(), grp_end.data_ptr<int>(), \
      route_tok_sorted.data_ptr<int>(), y.data_ptr<float>(), y.stride(0))
  switch (type) { case IQ2_XXS: HS8(IQ2_XXS); break; case IQ2_XS: HS8(IQ2_XS); break; case IQ2_S: HS8(IQ2_S); break;
                  case IQ3_XXS: HS8(IQ3_XXS); break; default: TORCH_CHECK(false, "kp_iq: unsupported type ", type); }
#undef HS8
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// ---------------- decode expert balancing v2 (kp_v41_decbal2; reference contract = kp_v41_decbal2.plan_ref/routes_ref) ----------------
// One block, identical inputs on every rank -> identical plan. Integer costs + int atomics -> deterministic. Graph-capturable.
template <typename TI>
__global__ void decbal_plan_kernel(const TI* __restrict__ ids, int nR, const int* __restrict__ own, const int* __restrict__ locown,
                                   const float* __restrict__ hotbuf, int NL, int nloc, int row, const int* __restrict__ ext,
                                   const int* __restrict__ loc, const int* __restrict__ emap, int me, int Nc, int K, int ch, int cc,
                                   int cr, int T, int topk, int n_glob, int* __restrict__ em_ext, int* __restrict__ emap_own,
                                   int* __restrict__ rsrc, int* __restrict__ src, int* __restrict__ stats) {
  __shared__ int cnt[512]; __shared__ int comp[512]; __shared__ unsigned char hot[512];
  __shared__ int load[4]; __shared__ int mv[8]; __shared__ int mto[8];
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int g = tid; g < n_glob; g += nt) {
    cnt[g] = 0; comp[g] = own[g];
    hot[g] = hotbuf[((long)own[g] * NL + row) * nloc + locown[g]] > 0.5f;
  }
  if (tid < 4) load[tid] = 0;
  if (tid < 8) { mv[tid] = -1; mto[tid] = -1; }
  __syncthreads();
  for (int i = tid; i < nR; i += nt) { const long g = (long)ids[i]; if (g >= 0 && g < n_glob) atomicAdd(&cnt[g], 1); }
  __syncthreads();
  for (int g = tid; g < n_glob; g += nt)
    if (cnt[g] > 0) atomicAdd(&load[own[g]], (hot[g] ? ch : cc) + cr * cnt[g]);
  __syncthreads();
  if (tid == 0) {
    int moves = 0;
    for (int m = 0; m < K; ++m) {
      int a = 0, b = 0;
      for (int r = 1; r < 4; ++r) { if (load[r] > load[a]) a = r; if (load[r] < load[b]) b = r; }   // lowest rank on ties
      int best = -1;
      for (int g = 0; g < n_glob; ++g)      // most routes, highest id on ties
        if (cnt[g] > 0 && comp[g] == a && own[g] == a && !hot[g] && (best < 0 || cnt[g] >= cnt[best])) best = g;
      if (best < 0) break;
      const int w = cc + cr * cnt[best];
      if (load[a] - load[b] <= w) break;
      comp[best] = b; load[a] -= w; load[b] += w; mv[m] = best; mto[m] = b; ++moves;
    }
    stats[0] += moves; stats[1] += 1;
  }
  __syncthreads();
  for (int g = tid; g < n_glob; g += nt) em_ext[g] = comp[g] == me ? (own[g] == me ? loc[g] : ext[g]) : -1;
  for (int j = tid; j < nloc; j += nt) { const int e = emap[j]; emap_own[j] = e >= 0 ? e : -1 - (me * Nc + (-1 - e)); }
  for (int s = tid; s < K * T; s += nt) src[s] = -1;
  __syncthreads();
  for (int i = tid; i < nR; i += nt) {
    const long g = (long)ids[i];
    int r = -2;
    if (g >= 0 && g < n_glob) {
      int m = -1;
      for (int q = 0; q < K; ++q) if (mv[q] == (int)g) m = q;
      const int t = i / topk;
      if (own[g] == me) r = m >= 0 ? m * T + t : -1;
      if (m >= 0 && mto[m] == me) src[m * T + t] = i;
    }
    rsrc[i] = r;
  }
}

void decbal_plan(torch::Tensor ids, torch::Tensor own, torch::Tensor locown, torch::Tensor hotbuf, int64_t row, torch::Tensor ext,
                 torch::Tensor loc, torch::Tensor emap, int64_t me, int64_t Nc, int64_t K, int64_t ch, int64_t cc, int64_t cr, int64_t T,
                 int64_t topk, torch::Tensor em_ext, torch::Tensor emap_own, torch::Tensor rsrc, torch::Tensor src, torch::Tensor stats) {
  const int n_glob = own.numel(), nR = ids.numel();
  TORCH_CHECK(n_glob <= 512 && K >= 0 && K <= 8 && nR == T * topk, "decbal_plan: n_glob<=512, K<=8, nR=T*topk");
  TORCH_CHECK(hotbuf.is_cuda() && hotbuf.dim() == 3 && hotbuf.scalar_type() == torch::kFloat && hotbuf.is_contiguous(), "hotbuf f32[4,NL,nloc]");
  for (auto* t : {&own, &locown, &ext, &loc, &emap, &em_ext, &emap_own, &rsrc, &src, &stats})
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kInt && t->is_contiguous(), "decbal_plan: int32 contiguous cuda tensors");
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && src.numel() >= K * T && rsrc.numel() == nR && em_ext.numel() == n_glob
              && emap_own.numel() == emap.numel() && locown.numel() == n_glob && ext.numel() == n_glob && loc.numel() == n_glob, "decbal_plan: sizes");
  c10::cuda::CUDAGuard gd(ids.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int NL = hotbuf.size(1), nloc = hotbuf.size(2);
#define KP_DB(TI) decbal_plan_kernel<TI><<<1, 256, 0, st>>>(ids.data_ptr<TI>(), nR, own.data_ptr<int>(), locown.data_ptr<int>(), \
      hotbuf.data_ptr<float>(), NL, nloc, (int)row, ext.data_ptr<int>(), loc.data_ptr<int>(), emap.data_ptr<int>(), (int)me, (int)Nc, \
      (int)K, (int)ch, (int)cc, (int)cr, (int)T, (int)topk, n_glob, em_ext.data_ptr<int>(), emap_own.data_ptr<int>(), rsrc.data_ptr<int>(), \
      src.data_ptr<int>(), stats.data_ptr<int>())
  if (ids.scalar_type() == torch::kInt) { KP_DB(int); } else if (ids.scalar_type() == torch::kLong) { KP_DB(int64_t); }
  else TORCH_CHECK(false, "decbal_plan: ids int32/int64");
#undef KP_DB
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// X[s] = down[src[s]] (src >= 0) else -0.0 (the IEEE additive identity -> the ordered all-reduce returns the borrower's bits)
__global__ void decbal_pack_kernel(const uint16_t* __restrict__ down, const int* __restrict__ src, uint16_t* __restrict__ X, int S, int H) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)S * H) return;
  const int s = idx / H, h = idx % H; const int i = src[s];
  X[idx] = i >= 0 ? down[(long)i * H + h] : (uint16_t)0x8000;
}

// in place: rsrc -1 keep, >= 0 returned row Xs[rsrc], -2 -> +0
__global__ void decbal_merge_kernel(uint16_t* __restrict__ down, const int* __restrict__ rsrc, const uint16_t* __restrict__ Xs, int nR, int H) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)nR * H) return;
  const int i = idx / H, h = idx % H; const int r = rsrc[i];
  if (r == -1) return;
  down[idx] = r >= 0 ? Xs[(long)r * H + h] : (uint16_t)0;
}

void decbal_pack(torch::Tensor down, torch::Tensor src, torch::Tensor X) {
  TORCH_CHECK(down.is_cuda() && down.scalar_type() == torch::kBFloat16 && X.scalar_type() == torch::kBFloat16 && down.is_contiguous() && X.is_contiguous()
              && src.scalar_type() == torch::kInt && down.dim() == 2 && X.dim() == 2 && X.size(1) == down.size(1) && src.numel() >= X.size(0), "decbal_pack");
  c10::cuda::CUDAGuard gd(down.device());
  const long n = X.numel(); if (n == 0) return;
  decbal_pack_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const uint16_t*)down.data_ptr(), src.data_ptr<int>(),
      (uint16_t*)X.data_ptr(), (int)X.size(0), (int)X.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void decbal_merge(torch::Tensor down, torch::Tensor rsrc, torch::Tensor Xs) {
  TORCH_CHECK(down.is_cuda() && down.scalar_type() == torch::kBFloat16 && Xs.scalar_type() == torch::kBFloat16 && down.is_contiguous() && Xs.is_contiguous()
              && rsrc.scalar_type() == torch::kInt && rsrc.numel() == down.size(0) && Xs.size(1) == down.size(1), "decbal_merge");
  c10::cuda::CUDAGuard gd(down.device());
  const long n = down.numel(); if (n == 0) return;
  decbal_merge_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>((uint16_t*)down.data_ptr(), rsrc.data_ptr<int>(),
      (const uint16_t*)Xs.data_ptr(), (int)down.size(0), (int)down.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------- async NVMe Engram handshake (kp_v41_engram_async): GPU <-> host worker flags in pinned, mapped memory ----------------
// flags (int64, host pinned, UVA): [0] ready seq, [1] tokens, [8] done seq (separate 64-byte line). seq: int64 in GPU memory.
__device__ __forceinline__ int64_t eng_load_acq(const int64_t* p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ void eng_store_rel(int64_t* p, int64_t v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); }

__global__ void eng_signal_kernel(int64_t* seq, int64_t* flags, int64_t tokens) {
  const int64_t n = seq[0] + 1;
  seq[0] = n;
  __hip_atomic_store(flags + 1, tokens, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  __threadfence_system();                         // the hash D2H before this kernel completed in stream order
  eng_store_rel(flags, n);
}

__global__ void eng_wait_kernel(const int64_t* seq, const int64_t* flags, int64_t budget, int* err) {
  const int64_t n = seq[0];
  const int64_t start = wall_clock64();
  while (eng_load_acq(flags + 8) < n) {
    if (wall_clock64() - start > budget) { atomicExch(err, 1); break; }
    __builtin_amdgcn_s_sleep(2);
  }
  __threadfence_system();
}

void eng_signal(torch::Tensor seq, torch::Tensor flags, int64_t tokens) {
  TORCH_CHECK(seq.is_cuda() && seq.scalar_type() == torch::kLong && flags.scalar_type() == torch::kLong && flags.numel() >= 16, "eng_signal");
  c10::cuda::CUDAGuard gd(seq.device());
  eng_signal_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(seq.data_ptr<int64_t>(), flags.data_ptr<int64_t>(), tokens);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void eng_wait(torch::Tensor seq, torch::Tensor flags, int64_t budget, torch::Tensor err) {
  TORCH_CHECK(seq.is_cuda() && seq.scalar_type() == torch::kLong && flags.scalar_type() == torch::kLong && flags.numel() >= 16
              && err.scalar_type() == torch::kInt, "eng_wait");
  c10::cuda::CUDAGuard gd(seq.device());
  eng_wait_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(seq.data_ptr<int64_t>(), flags.data_ptr<int64_t>(), budget, err.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace kp_iq

TORCH_LIBRARY(kp_iq, m) {
  m.def("eng_signal(Tensor(a!) seq, Tensor(b!) flags, int tokens) -> ()");
  m.def("eng_wait(Tensor seq, Tensor flags, int budget, Tensor(a!) err) -> ()");
  m.def("decbal_plan(Tensor ids, Tensor own, Tensor locown, Tensor hotbuf, int row, Tensor ext, Tensor loc, Tensor emap, int me, int Nc, int K, int ch, int cc, int cr, int T, int topk, Tensor(a!) em_ext, Tensor(b!) emap_own, Tensor(c!) rsrc, Tensor(d!) src, Tensor(e!) stats) -> ()");
  m.def("decbal_pack(Tensor down, Tensor src, Tensor(a!) X) -> ()");
  m.def("decbal_merge(Tensor(a!) down, Tensor rsrc, Tensor Xs) -> ()");
  m.def("moe_gemv_h8s(Tensor xq, Tensor xd, Tensor w_hot, Tensor w_cold, Tensor emap, int type, int K, Tensor grp_e, Tensor grp_beg, Tensor grp_end, Tensor route_tok_sorted, Tensor(a!) y) -> ()");
  m.def("quant_q8(Tensor x, Tensor(a!) xq, Tensor(b!) xd, int qb) -> ()");
  m.def("moe_gemv_h8(Tensor xq, Tensor xd, Tensor w_hot, Tensor w_cold, Tensor emap, int type, int K, Tensor grp_e, Tensor grp_beg, Tensor grp_end, Tensor route_tok_sorted, Tensor(a!) y, int mmax, int qb) -> ()");
  m.def("dequant(Tensor w, int type, int K, int out_dtype_code) -> Tensor");
  m.def("engram_iq4(Tensor ids, Tensor table, Tensor(a!) out, int vocab_start, int vocab_end, int head_start, int local_heads, int total_heads) -> ()");
  m.def("moe_gemv_hs(Tensor x, Tensor w_hot, Tensor w_cold, Tensor emap, int type, int K, Tensor grp_e, Tensor grp_beg, Tensor grp_end, Tensor route_tok_sorted, Tensor(a!) y) -> ()");
  m.def("moe_gemm_h(Tensor x, Tensor w_hot, Tensor w_cold, Tensor emap, int type, int K, Tensor grp_e, Tensor grp_beg, Tensor grp_end, Tensor route_tok_sorted, Tensor(a!) y, int bm=8) -> ()");
  m.def("moe_combine(Tensor ds, Tensor pos, int T, int topk, int mode) -> Tensor");
  m.def("moe_act(Tensor gs, Tensor us, Tensor w, float limit, int has_limit) -> Tensor");
  m.def("moe_act_round(Tensor gs, Tensor us, Tensor w, float limit, int has_limit) -> Tensor");
  m.def("moe_gemv_hs3(Tensor x, Tensor w_hot, Tensor w_cold, Tensor emap, int type, int K, Tensor grp_e, Tensor grp_beg, Tensor grp_end, Tensor route_tok_sorted, Tensor(a!) y, int nr=2, int mm=32, int tier=0, bool unroll_store=False) -> ()");
  m.def("moe_gemv_hs2(Tensor x, Tensor w_hot, Tensor w_cold, Tensor emap, int type, int K, Tensor grp_e, Tensor grp_beg, Tensor grp_end, Tensor route_tok_sorted, Tensor(a!) y) -> ()");
  m.def("moe_gemv_h5g(Tensor x, Tensor w_hot, Tensor w_cold, Tensor emap, int type, int K, Tensor grp_e, Tensor grp_beg, Tensor grp_end, Tensor route_tok_sorted, Tensor(a!) y, int nr=1, int mmax=16, int gy=8) -> ()");
  m.def("moe_gemv_h5b(Tensor x, Tensor w_hot, Tensor cold_bases, int cold_per_rank, Tensor emap, int type, int K, Tensor grp_e, Tensor grp_beg, Tensor grp_end, Tensor route_tok_sorted, Tensor(a!) y, int nr=1, int mmax=16) -> ()");
  m.def("moe_gemv_h5(Tensor x, Tensor w_hot, Tensor w_cold, Tensor emap, int type, int K, Tensor grp_e, Tensor grp_beg, Tensor grp_end, Tensor route_tok_sorted, Tensor(a!) y, int nr=1, int mmax=16) -> ()");
  m.def("moe_gemv_h4(Tensor x, Tensor w_hot, Tensor w_cold, Tensor emap, int type, int K, Tensor grp_e, Tensor grp_beg, Tensor grp_end, Tensor route_tok_sorted, Tensor(a!) y, int nr=4) -> ()");
  m.def("moe_gemv_h(Tensor x, Tensor w_hot, Tensor w_cold, Tensor emap, int type, int K, Tensor grp_e, Tensor grp_beg, Tensor grp_end, Tensor route_tok_sorted, Tensor(a!) y, int mmax=16) -> ()");
  m.def("moe_gemv_g(Tensor x, Tensor w, int type, int K, Tensor grp_e, Tensor grp_beg, Tensor grp_end, Tensor route_tok_sorted, Tensor(a!) y) -> ()");
  m.def("moe_gemv_e(Tensor x, Tensor w, int type, int K, Tensor sorted_off, Tensor route_tok_sorted, Tensor(a!) y) -> ()");
  m.def("moe_gemv(Tensor x, Tensor w, int type, int K, Tensor grp_expert, Tensor grp_off, Tensor route_tok, int n_routes) -> Tensor");
}
TORCH_LIBRARY_IMPL(kp_iq, CUDA, m) { m.impl("dequant", &kp_iq::dequant); m.impl("moe_gemv", &kp_iq::moe_gemv); m.impl("moe_gemv_e", &kp_iq::moe_gemv_e); m.impl("moe_gemv_g", &kp_iq::moe_gemv_g); m.impl("moe_gemv_h", &kp_iq::moe_gemv_h); m.impl("moe_gemv_h4", &kp_iq::moe_gemv_h4); m.impl("moe_gemv_h5", &kp_iq::moe_gemv_h5); m.impl("moe_gemv_h5b", &kp_iq::moe_gemv_h5b); m.impl("moe_gemv_h5g", &kp_iq::moe_gemv_h5g); m.impl("moe_gemv_hs2", &kp_iq::moe_gemv_hs2); m.impl("moe_gemv_hs3", &kp_iq::moe_gemv_hs3); m.impl("moe_act", &kp_iq::moe_act); m.impl("moe_act_round", &kp_iq::moe_act_round); m.impl("moe_combine", &kp_iq::moe_combine); m.impl("moe_gemm_h", &kp_iq::moe_gemm_h); m.impl("moe_gemv_hs", &kp_iq::moe_gemv_hs); m.impl("engram_iq4", &kp_iq::engram_iq4); m.impl("quant_q8", &kp_iq::quant_q8); m.impl("moe_gemv_h8", &kp_iq::moe_gemv_h8); m.impl("moe_gemv_h8s", &kp_iq::moe_gemv_h8s); m.impl("decbal_plan", &kp_iq::decbal_plan); m.impl("decbal_pack", &kp_iq::decbal_pack); m.impl("decbal_merge", &kp_iq::decbal_merge); m.impl("eng_signal", &kp_iq::eng_signal); m.impl("eng_wait", &kp_iq::eng_wait); }
