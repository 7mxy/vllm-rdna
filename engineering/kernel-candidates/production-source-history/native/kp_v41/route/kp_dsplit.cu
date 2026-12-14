// DECSPLIT plan (2026-12-12): cold-expert 4-way row split for decode, integer/copy work only (exact by construction).
// One block. Every rank runs it on identical inputs (topk ids/weights, gathered residency) -> identical slot plan;
// only the per-rank slice offsets, the owner-local scatter rows and the owner skip differ, as intended.
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace kp_dsplit {
constexpr int MAX_R = 256, MAX_G = 384, MAX_S = 32, MAX_E = 384;

template <typename ID>
__global__ void plan_kernel(const ID* ids, const float* wts, int R, int topk, int T,
    const float* hot, const int64_t* hidx, const int* own, const int* locown, const int64_t* addr, const int64_t* offr,
    int n_glob, const int* soff, const int* grp_e, int G, int E, int me, int S, int64_t nrow,
    int64_t* bases, int* ge, int* gb, int* gn, int* tok, float* ws, int64_t* dst, int* ge_skip, int* stats) {
  __shared__ int cnt[MAX_G];
  __shared__ int slot_of[MAX_G];
  __shared__ int slot_g[MAX_S];
  __shared__ int split_loc[MAX_E + 1];
  __shared__ int sel[MAX_G];
  const int t = threadIdx.x;
  for (int g = t; g < n_glob; g += blockDim.x) { cnt[g] = 0; slot_of[g] = -1; }
  for (int e = t; e <= E; e += blockDim.x) split_loc[e] = 0;
  for (int i = t; i < S * T; i += blockDim.x) { tok[i] = 0; ws[i] = 0.0f; dst[i] = nrow; }
  __syncthreads();
  if (t < R) { const int g = (int)ids[t]; if (g >= 0 && g < n_glob) atomicAdd(cnt + g, 1); }
  __syncthreads();
  for (int g = t; g < n_glob; g += blockDim.x)
    sel[g] = cnt[g] > 0 && hidx[g] >= 0 && addr[g] >= 0 && hot[hidx[g]] == 0.0f;
  __syncthreads();
  if (t == 0) {      // ascending global id, first S (deterministic, identical on all ranks)
    int s = 0, over = 0;
    for (int g = 0; g < n_glob; ++g) if (sel[g]) { if (s < S) { slot_g[s] = g; slot_of[g] = s; ++s; } else ++over; }
    for (int k = s; k < S; ++k) slot_g[k] = -1;
    atomicAdd(stats + 0, s); atomicAdd(stats + 1, over); atomicAdd(stats + 2, 1);
  }
  __syncthreads();
  if (t < S) {
    const int g = slot_g[t];
    ge[t] = g >= 0 ? t : S;           // sentinel S >= E_split -> kernel block exits
    gb[t] = t * T;
    gn[t] = t * T + (g >= 0 ? cnt[g] : 0);
    for (int w = 0; w < 3; ++w) bases[w * S + t] = g >= 0 ? addr[w * n_glob + g] + offr[w] : 0;
    if (g >= 0 && own[g] == me) { const int l = locown[g]; if (l >= 0 && l < E) split_loc[l] = 1; }
  }
  __syncthreads();
  if (t < R) {
    const int g = (int)ids[t];
    const int s = (g >= 0 && g < n_glob) ? slot_of[g] : -1;
    if (s >= 0) {
      int pos = 0;
      for (int j = 0; j < t; ++j) pos += (int)ids[j] == g;      // ascending flat route order == owner's stable sort
      const int i = s * T + pos;
      tok[i] = t / topk;
      ws[i] = wts[t];
      if (own[g] == me) dst[i] = (int64_t)soff[locown[g]] + pos;
    }
  }
  for (int i = t; i < G; i += blockDim.x) {
    const int e = grp_e[i];
    ge_skip[i] = (e >= 0 && e < E && split_loc[e]) ? E : e;
  }
}

void plan(torch::Tensor ids, torch::Tensor wts, torch::Tensor hot, torch::Tensor hidx, torch::Tensor own, torch::Tensor locown,
          torch::Tensor addr, torch::Tensor offr, torch::Tensor soff, torch::Tensor grp_e, int64_t E, int64_t me, int64_t S, int64_t nrow,
          torch::Tensor bases, torch::Tensor ge, torch::Tensor gb, torch::Tensor gn, torch::Tensor tok, torch::Tensor ws,
          torch::Tensor dst, torch::Tensor ge_skip, torch::Tensor stats) {
  TORCH_CHECK(ids.is_cuda() && ids.dim() == 2 && ids.is_contiguous() && ids.numel() <= MAX_R, "ids [T,topk] contiguous, <=256");
  TORCH_CHECK(wts.scalar_type() == torch::kFloat && wts.is_contiguous() && wts.numel() == ids.numel(), "wts f32 like ids");
  TORCH_CHECK(hot.scalar_type() == torch::kFloat && hidx.scalar_type() == torch::kLong, "hot f32, hidx i64");
  const int n_glob = own.size(0);
  TORCH_CHECK(n_glob <= MAX_G && S >= 1 && S <= MAX_S && E <= MAX_E, "sizes");
  TORCH_CHECK(own.scalar_type() == torch::kInt && locown.scalar_type() == torch::kInt && soff.scalar_type() == torch::kInt &&
              grp_e.scalar_type() == torch::kInt, "int32 tables");
  TORCH_CHECK(addr.scalar_type() == torch::kLong && addr.numel() == 3 * n_glob && offr.numel() == 3, "addr i64[3,n_glob]");
  const int T = ids.size(0), topk = ids.size(1), R = T * topk, G = grp_e.size(0);
  TORCH_CHECK(tok.numel() >= S * T && ws.numel() >= S * T && dst.numel() >= S * T && ge_skip.numel() == G, "outputs");
  c10::cuda::CUDAGuard gd(ids.device());
  auto st = at::cuda::getCurrentCUDAStream();
#define L(ID) plan_kernel<ID><<<1, 256, 0, st>>>(ids.data_ptr<ID>(), wts.data_ptr<float>(), R, topk, T, hot.data_ptr<float>(), \
      hidx.data_ptr<int64_t>(), own.data_ptr<int>(), locown.data_ptr<int>(), addr.data_ptr<int64_t>(), offr.data_ptr<int64_t>(), \
      n_glob, soff.data_ptr<int>(), grp_e.data_ptr<int>(), G, (int)E, (int)me, (int)S, nrow, bases.data_ptr<int64_t>(), \
      ge.data_ptr<int>(), gb.data_ptr<int>(), gn.data_ptr<int>(), tok.data_ptr<int>(), ws.data_ptr<float>(), dst.data_ptr<int64_t>(), \
      ge_skip.data_ptr<int>(), stats.data_ptr<int>())
  if (ids.scalar_type() == torch::kInt) L(int); else if (ids.scalar_type() == torch::kLong) L(int64_t);
  else TORCH_CHECK(false, "ids int32/int64");
#undef L
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// out[S*T, N] = -0.0 everywhere except columns [c0, c0 + y.size(1)) = round-to-bf16(y)  (y f32 or bf16)
template <typename TY>
__global__ void place_kernel(const TY* y, long ldy, int ny, c10::BFloat16* out, int N, int c0, int rows) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * N) return;
  const int r = i / N, c = i % N;
  if (c >= c0 && c < c0 + ny) out[i] = c10::BFloat16(static_cast<float>(y[(long)r * ldy + (c - c0)]));
  else out[i] = c10::BFloat16(-0.0f);
}

void place(torch::Tensor y, torch::Tensor out, int64_t c0) {
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.is_contiguous() && out.dim() == 2 && y.dim() == 2 && y.stride(1) == 1
              && y.size(0) == out.size(0) && c0 + y.size(1) <= out.size(1), "place shapes");
  c10::cuda::CUDAGuard gd(out.device());
  const int rows = out.size(0), N = out.size(1);
  const long n = (long)rows * N;
  if (n == 0) return;
  auto st = at::cuda::getCurrentCUDAStream();
  if (y.scalar_type() == torch::kFloat)
    place_kernel<float><<<(n + 255) / 256, 256, 0, st>>>(y.data_ptr<float>(), y.stride(0), y.size(1), (c10::BFloat16*)out.data_ptr(), N, c0, rows);
  else if (y.scalar_type() == torch::kBFloat16)
    place_kernel<c10::BFloat16><<<(n + 255) / 256, 256, 0, st>>>((const c10::BFloat16*)y.data_ptr(), y.stride(0), y.size(1),
                                                                (c10::BFloat16*)out.data_ptr(), N, c0, rows);
  else TORCH_CHECK(false, "place: y f32/bf16");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ds[dst[i], :] = float(rows[i, :]) for dst[i] < ds.size(0)  (owner scatter of gathered split rows; dummy rows skipped)
__global__ void scatter_kernel(const c10::BFloat16* rows, const int64_t* dst, float* ds, int nrow, int N, int n_rows) {
  const int i = blockIdx.y;
  if (i >= n_rows) return;
  const int64_t d = dst[i];
  if (d < 0 || d >= nrow) return;
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < N; c += gridDim.x * blockDim.x)
    ds[d * N + c] = static_cast<float>(rows[(long)i * N + c]);
}

void scatter(torch::Tensor rows, torch::Tensor dst, torch::Tensor ds) {
  TORCH_CHECK(rows.scalar_type() == torch::kBFloat16 && rows.is_contiguous() && ds.scalar_type() == torch::kFloat && ds.is_contiguous()
              && rows.size(1) == ds.size(1) && dst.scalar_type() == torch::kLong && dst.numel() >= rows.size(0), "scatter shapes");
  c10::cuda::CUDAGuard gd(ds.device());
  const int n_rows = rows.size(0), N = ds.size(1);
  if (n_rows == 0) return;
  dim3 grid((N + 255) / 256 > 16 ? 16 : (N + 255) / 256, n_rows);
  scatter_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const c10::BFloat16*)rows.data_ptr(), dst.data_ptr<int64_t>(),
                                                                     ds.data_ptr<float>(), ds.size(0), N, n_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace kp_dsplit

TORCH_LIBRARY(kp_dsplit, m) {
  m.def("plan(Tensor ids, Tensor wts, Tensor hot, Tensor hidx, Tensor own, Tensor locown, Tensor addr, Tensor offr, Tensor soff, "
        "Tensor grp_e, int E, int me, int S, int nrow, Tensor(a!) bases, Tensor(b!) ge, Tensor(c!) gb, Tensor(d!) gn, Tensor(e!) tok, "
        "Tensor(f!) ws, Tensor(g!) dst, Tensor(h!) ge_skip, Tensor(i!) stats) -> ()");
  m.def("place(Tensor y, Tensor(a!) out, int c0) -> ()");
  m.def("scatter(Tensor rows, Tensor dst, Tensor(a!) ds) -> ()");
}
TORCH_LIBRARY_IMPL(kp_dsplit, CUDA, m) {
  m.impl("plan", &kp_dsplit::plan); m.impl("place", &kp_dsplit::place); m.impl("scatter", &kp_dsplit::scatter);
}
