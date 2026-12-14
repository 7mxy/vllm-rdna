// Early cold-expert reads (DSV4_KP_IQ_EARLY). Exact by construction: the expert GEMV kernels read the same bytes, only from a
// reserved VRAM slot instead of pinned host memory. Two launches per decode layer L (predicting layer L+1):
//  early_pick  (main stream): router(L+1) on layer L's MoE input -> top-6 per row -> local experts that are cold in emap(L+1)
//               -> plan up to R of them (most rows first). Also restores the previous plan's emap entries first.
//  early_copy  (side stream): copies the planned experts' w1/w3/w2 bytes host -> reserved slots; the last block publishes
//               emap(L+1)[e] = slot. The main stream joins the side stream before layer L+1's MoE.
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#define MAXT 16
#define MAXR 4
#define MAXE 512
#define MAXL 256   // max local experts

__device__ __forceinline__ float ld(const float* p, long i) { return p[i]; }
__device__ __forceinline__ float ld(const c10::BFloat16* p, long i) { return (float)p[i]; }

// plan layout per slot r: [4r+0]=local expert (or -1), [4r+1]=old emap value, [4r+2]=slot, [4r+3]=valid
__device__ __forceinline__ void ld8(const float* p, long i, float* o) {
  const float4 a = *(const float4*)(p + i), b = *(const float4*)(p + i + 4);
  o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ void ld8(const c10::BFloat16* p, long i, float* o) {
  const uint4 v = *(const uint4*)(p + i);
  const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) { o[2 * q] = __uint_as_float(u[q] << 16); o[2 * q + 1] = __uint_as_float(u[q] & 0xffff0000u); }
}

// plan layout per slot r: [4r+0]=local expert (or -1), [4r+1]=old emap value, [4r+2]=slot, [4r+3]=valid
// grid: E/4 blocks x 256 threads; 2 warps per expert (each half of K), 16-byte loads. Last block: restore, scores, top-k, plan.
template <typename TW, typename TB>
__global__ void __launch_bounds__(256) early_pick_kernel(const c10::BFloat16* __restrict__ x, long ldx, const TW* __restrict__ w,
    const TB* __restrict__ bias, int* __restrict__ emap, const int* __restrict__ gmap, const bool* __restrict__ pad,
    float* __restrict__ logits, int* __restrict__ counter, int* __restrict__ plan, int T, int K, int E, int nloc, int base_slot, int R,
    int topk, int mincnt) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int e = blockIdx.x * 4 + (warp >> 1), half = warp & 1;
  __shared__ float red[8][MAXT];
  float acc[MAXT];
#pragma unroll
  for (int t = 0; t < MAXT; ++t) acc[t] = 0.f;
  if (e < E) {
    const int Kh = K / 2, k0 = half * Kh;
    for (int k = k0 + lane * 8; k < k0 + Kh; k += 256) {
      float wv[8]; ld8(w, (long)e * K + k, wv);
#pragma unroll
      for (int t = 0; t < MAXT; ++t) if (t < T) {
        float xv[8]; ld8(x, (long)t * ldx + k, xv);
#pragma unroll
        for (int q = 0; q < 8; ++q) acc[t] += wv[q] * xv[q];
      }
    }
  }
#pragma unroll
  for (int t = 0; t < MAXT; ++t) {
    float v = acc[t];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    if (lane == 0) red[warp][t] = v;
  }
  __syncthreads();
  if (e < E && half == 0 && lane < T) logits[lane * E + e] = red[warp][lane] + red[warp + 1][lane];
  __threadfence();
  __shared__ int last;
  __syncthreads();
  if (threadIdx.x == 0) last = (atomicAdd(counter, 1) == (int)gridDim.x - 1);
  __syncthreads();
  if (!last) return;
  __threadfence();
  __shared__ float sc[MAXT * MAXE];
  __shared__ int cnt[MAXL];
  for (int i = threadIdx.x; i < nloc; i += blockDim.x) cnt[i] = 0;
  for (int i = threadIdx.x; i < T * E; i += blockDim.x) {
    const float l = ((volatile float*)logits)[i];
    const float sp = l > 20.f ? l : log1pf(expf(l));
    sc[i] = sqrtf(sp) + (bias != nullptr ? ld(bias, i % E) : 0.f);
  }
  if (threadIdx.x == 0) {
    *counter = 0;
    for (int r = 0; r < R; ++r) {           // restore the previous plan (unless the cache manager already rewrote the entry)
      const int le = plan[4 * r], v = plan[4 * r + 3];
      if (v && le >= 0 && le < nloc && emap[le] == plan[4 * r + 2]) emap[le] = plan[4 * r + 1];
      plan[4 * r + 3] = 0; plan[4 * r] = -1;
    }
  }
  __syncthreads();
  for (int t = warp; t < T; t += 8) {
    if (pad != nullptr && pad[t]) continue;
    float* lr = sc + t * E;
    for (int j = 0; j < topk; ++j) {
      float best = -3.0e38f; int bi = -1;
      for (int i = lane; i < E; i += 32) { const float s = lr[i]; if (s > best) { best = s; bi = i; } }
      for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor(best, o, 32); const int oi = __shfl_xor(bi, o, 32);
        if (ob > best || (ob == best && oi >= 0 && (bi < 0 || oi < bi))) { best = ob; bi = oi; }
      }
      if (bi < 0) break;
      if (lane == 0) {
        lr[bi] = -3.0e38f;
        const int le = gmap[bi];
        if (le >= 0 && le < nloc && emap[le] < 0) atomicAdd(&cnt[le], 1);
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int r = 0; r < R; ++r) {
      int bc = mincnt - 1, be = -1;
      for (int i = 0; i < nloc; ++i) if (cnt[i] > bc) { bc = cnt[i]; be = i; }
      if (be < 0) break;
      cnt[be] = 0;
      plan[4 * r] = be; plan[4 * r + 1] = emap[be]; plan[4 * r + 2] = base_slot + r; plan[4 * r + 3] = 1;
    }
  }
}

// diagnostics: previous plan of a layer vs that layer's touches (after its MoE ran): stats[0] += staged, stats[1] += used
__global__ void early_stats_kernel(const int* __restrict__ plan, int R, const int* __restrict__ touch, int nloc, int* __restrict__ stats) {
  if (threadIdx.x == 0 && blockIdx.x == 0)
    for (int r = 0; r < R; ++r)
      if (plan[4 * r + 3]) { atomicAdd(stats, 1); const int le = plan[4 * r]; if (le >= 0 && le < nloc && touch[le]) atomicAdd(stats + 1, 1); }
}

__global__ void __launch_bounds__(256) early_copy_kernel(const int* __restrict__ plan, int R, int chunks,
    uint8_t* __restrict__ h1, uint8_t* __restrict__ h3, uint8_t* __restrict__ h2,
    const uint8_t* __restrict__ c1, const uint8_t* __restrict__ c3, const uint8_t* __restrict__ c2,
    long b13, long b2, int* __restrict__ emap, int* __restrict__ counter) {
  const int b = blockIdx.x;
  const int r = b / (3 * chunks), m = (b / chunks) % 3, ch = b % chunks;
  if (r < R && plan[4 * r + 3]) {
    const int slot = plan[4 * r + 2];
    const int host = -1 - plan[4 * r + 1];
    const long nb = m == 2 ? b2 : b13;
    uint8_t* dst = (m == 0 ? h1 : m == 1 ? h3 : h2) + (long)slot * nb;
    const uint8_t* src = (m == 0 ? c1 : m == 1 ? c3 : c2) + (long)host * nb;
    const long per = (nb + chunks - 1) / chunks;
    const long lo = (long)ch * per, hi = lo + per < nb ? lo + per : nb;
    const long lo16 = (lo + 15) & ~15L, hi16 = hi & ~15L;     // nb, per are multiples of 16 in practice; handle edges bytewise
    for (long i = lo + threadIdx.x; i < (lo16 < hi ? lo16 : hi); i += blockDim.x) dst[i] = src[i];
    for (long i = lo16 + threadIdx.x * 16; i + 16 <= hi16; i += (long)blockDim.x * 16)
      *(uint4*)(dst + i) = *(const uint4*)(src + i);
    for (long i = (hi16 > lo16 ? hi16 : hi) + threadIdx.x; i < hi; i += blockDim.x) dst[i] = src[i];
  }
  __threadfence();
  __shared__ int last;
  __syncthreads();
  if (threadIdx.x == 0) last = (atomicAdd(counter, 1) == (int)gridDim.x - 1);
  __syncthreads();
  if (!last) return;
  __threadfence();
  if (threadIdx.x == 0) {
    *counter = 0;
    for (int q = 0; q < R; ++q)
      if (plan[4 * q + 3] && emap[plan[4 * q]] == plan[4 * q + 1]) emap[plan[4 * q]] = plan[4 * q + 2];
  }
}

void early_pick(torch::Tensor x, torch::Tensor w, torch::Tensor bias, torch::Tensor emap, torch::Tensor gmap, torch::Tensor pad,
                torch::Tensor logits, torch::Tensor counter, torch::Tensor plan, int64_t base_slot, int64_t R, int64_t topk, int64_t mincnt) {
  const int T = x.size(0), K = x.size(1), E = w.size(0), nloc = emap.size(0);
  TORCH_CHECK(T <= MAXT && E <= 384 && nloc <= MAXL && R <= MAXR && w.size(1) == K && x.stride(1) == 1 && K % 512 == 0 && x.stride(0) % 8 == 0, "early_pick shapes");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && emap.scalar_type() == at::kInt && gmap.scalar_type() == at::kInt, "early_pick dtypes");
  const bool* pp = pad.numel() >= T ? pad.data_ptr<bool>() : nullptr;
  auto st = at::hip::getCurrentHIPStream();
  dim3 grid((E + 3) / 4), block(256);
  const bool hasb = bias.numel() == E;
#define EP(TW, TB) hipLaunchKernelGGL((early_pick_kernel<TW, TB>), grid, block, 0, st, (const c10::BFloat16*)x.data_ptr(), x.stride(0), \
      (const TW*)w.data_ptr(), hasb ? (const TB*)bias.data_ptr() : nullptr, emap.data_ptr<int>(), gmap.data_ptr<int>(), pp, \
      logits.data_ptr<float>(), counter.data_ptr<int>(), plan.data_ptr<int>(), T, K, E, nloc, (int)base_slot, (int)R, (int)topk, (int)mincnt)
  const bool wf = w.scalar_type() == at::kFloat, bf = !hasb || bias.scalar_type() == at::kFloat;
  if (wf && bf) EP(float, float); else if (wf) EP(float, c10::BFloat16); else if (bf) EP(c10::BFloat16, float); else EP(c10::BFloat16, c10::BFloat16);
#undef EP
}

void early_copy(torch::Tensor plan, int64_t R, int64_t chunks, torch::Tensor h1, torch::Tensor h3, torch::Tensor h2,
                torch::Tensor c1, torch::Tensor c3, torch::Tensor c2, torch::Tensor emap, torch::Tensor counter) {
  const long b13 = h1.numel() / h1.size(0), b2 = h2.numel() / h2.size(0);
  TORCH_CHECK(c1.numel() / c1.size(0) == b13 && c2.numel() / c2.size(0) == b2 && h3.numel() / h3.size(0) == b13, "early_copy sizes");
  auto st = at::hip::getCurrentHIPStream();
  hipLaunchKernelGGL(early_copy_kernel, dim3(R * 3 * chunks), dim3(256), 0, st, plan.data_ptr<int>(), (int)R, (int)chunks,
      (uint8_t*)h1.data_ptr(), (uint8_t*)h3.data_ptr(), (uint8_t*)h2.data_ptr(), (const uint8_t*)c1.data_ptr(),
      (const uint8_t*)c3.data_ptr(), (const uint8_t*)c2.data_ptr(), b13, b2, emap.data_ptr<int>(), counter.data_ptr<int>());
}

void early_stats(torch::Tensor plan, int64_t R, torch::Tensor touch, torch::Tensor stats) {
  hipLaunchKernelGGL(early_stats_kernel, dim3(1), dim3(32), 0, at::hip::getCurrentHIPStream(), plan.data_ptr<int>(), (int)R,
                     touch.data_ptr<int>(), (int)touch.numel(), stats.data_ptr<int>());
}

TORCH_LIBRARY(kp_early, m) {
  m.def("pick(Tensor x, Tensor w, Tensor bias, Tensor(a!) emap, Tensor gmap, Tensor pad, Tensor(b!) logits, Tensor(c!) counter, Tensor(d!) plan, int base_slot, int R, int topk, int mincnt) -> ()");
  m.def("stats(Tensor plan, int R, Tensor touch, Tensor(a!) stats) -> ()");
  m.def("copy(Tensor plan, int R, int chunks, Tensor(a!) h1, Tensor(b!) h3, Tensor(c!) h2, Tensor c1, Tensor c3, Tensor c2, Tensor(d!) emap, Tensor(e!) counter) -> ()");
}
TORCH_LIBRARY_IMPL(kp_early, CUDA, m) {
  m.impl("pick", &early_pick);
  m.impl("copy", &early_copy);
  m.impl("stats", &early_stats);
}
