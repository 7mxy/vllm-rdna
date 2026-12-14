// Stable decode routing, integer metadata only. One block replaces the Torch
// sort/count/prefix/compact pipeline; the GEMV and floating-point order stay unchanged.
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace kp_route {
constexpr int MAX_ROUTES = 256;
constexpr int MAX_EXPERTS = 384;

template<typename ID, typename MAP>
__global__ void prep_kernel(const ID* ids, const MAP* map, int R, int topk, int E,
    int64_t* order, int* tok, int64_t* count, int* off,
    int* ge, int* gb, int* gn) {
  __shared__ int key[MAX_ROUTES];
  __shared__ int hist[MAX_EXPERTS + 1];
  const int t = threadIdx.x;
  for (int e = t; e <= E; e += blockDim.x) hist[e] = 0;
  if (t < R) { ge[t] = E; gb[t] = R; gn[t] = 0; }
  __syncthreads();
  if (t < R) {
    const int id = static_cast<int>(ids[t]);
    const int local = map ? static_cast<int>(map[id]) : id;
    key[t] = local >= 0 && local < E ? local : E;
    atomicAdd(hist + key[t], 1);  // Integer counts; no ordering-dependent sums.
  }
  __syncthreads();
  if (t < R) {
    int pos = 0;
    const int k = key[t];
    for (int j = 0; j < R; ++j)
      pos += key[j] < k || (key[j] == k && j < t);
    order[pos] = t;
    tok[pos] = t / topk;
  }
  for (int e = t; e <= E; e += blockDim.x) {
    int prefix = 0, group = 0;
    for (int j = 0; j < e; ++j) {
      prefix += hist[j];
      group += hist[j] != 0;
    }
    off[e] = prefix;
    if (e < E) count[e] = hist[e];
    if (hist[e]) {
      ge[group] = e;
      gb[group] = prefix;
      gn[group] = prefix + hist[e];
    }
  }
}

std::vector<torch::Tensor> prep(torch::Tensor ids,
    const c10::optional<torch::Tensor>& map, int64_t E) {
  TORCH_CHECK(ids.is_cuda() && ids.dim() == 2 && ids.is_contiguous(), "ids must be contiguous GPU [tokens, topk]");
  TORCH_CHECK(ids.scalar_type() == torch::kInt || ids.scalar_type() == torch::kLong, "ids must be int32/int64");
  TORCH_CHECK(ids.size(1) > 0 && ids.numel() <= MAX_ROUTES, "decode routing supports 0..256 routes and positive topk");
  TORCH_CHECK(E > 0 && E <= MAX_EXPERTS, "local expert count must be 1..384");
  if (map.has_value()) {
    TORCH_CHECK(map->device() == ids.device() && map->dim() == 1 && map->is_contiguous(), "map must be contiguous on ids device");
    TORCH_CHECK(map->scalar_type() == torch::kInt || map->scalar_type() == torch::kLong, "map must be int32/int64");
  }
  const c10::cuda::CUDAGuard guard(ids.device());
  const int R = ids.numel();
  auto i32 = ids.options().dtype(torch::kInt);
  auto i64 = ids.options().dtype(torch::kLong);
  auto order = torch::empty({R}, i64), tok = torch::empty({R}, i32);
  auto count = torch::empty({E}, i64), off = torch::empty({E + 1}, i32);
  auto ge = torch::empty({R}, i32), gb = torch::empty({R}, i32), gn = torch::empty({R}, i32);
  auto st = at::cuda::getCurrentCUDAStream();
#define LAUNCH(ID, MAP) prep_kernel<ID, MAP><<<1, 256, 0, st>>>(ids.data_ptr<ID>(), \
    map.has_value() ? map->data_ptr<MAP>() : nullptr, R, ids.size(1), E, \
    order.data_ptr<int64_t>(), tok.data_ptr<int>(), count.data_ptr<int64_t>(), off.data_ptr<int>(), \
    ge.data_ptr<int>(), gb.data_ptr<int>(), gn.data_ptr<int>())
  if (ids.scalar_type() == torch::kLong) {
    if (map.has_value() && map->scalar_type() == torch::kLong) { LAUNCH(int64_t, int64_t); }
    else { LAUNCH(int64_t, int); }
  } else {
    if (map.has_value() && map->scalar_type() == torch::kLong) { LAUNCH(int, int64_t); }
    else { LAUNCH(int, int); }
  }
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {order, tok, count, off, ge, gb, gn};
}

// r3 (2026-12-03): prep + the per-layer decode side work folded in (exact: integer/copy ops only):
//   touch[key] = 1      (LRU touch; was expert_map index + where + full_like + .long() + index_fill_ = ~7 launches)
//   wsort[pos] = float(w[t]) (routing weights in sorted order; was index + cast)
//   ar[t] = t           (identity row map for the down GEMV; was arange)
template<typename ID, typename MAP, typename W>
__global__ void prep2_kernel(const ID* ids, const MAP* map, const W* w, int R, int topk, int E,
    int64_t* order, int* tok, int64_t* count, int* off, int* ge, int* gb, int* gn,
    int* touch, float* wsort, int* ar, int64_t* inv) {
  __shared__ int key[MAX_ROUTES];
  __shared__ int hist[MAX_EXPERTS + 1];
  const int t = threadIdx.x;
  for (int e = t; e <= E; e += blockDim.x) hist[e] = 0;
  if (t < R) { ge[t] = E; gb[t] = R; gn[t] = 0; ar[t] = t; }
  __syncthreads();
  if (t < R) {
    const int id = static_cast<int>(ids[t]);
    const int local = map ? static_cast<int>(map[id]) : id;
    key[t] = local >= 0 && local < E ? local : E;
    atomicAdd(hist + key[t], 1);
    if (touch) touch[key[t]] = 1;
  }
  __syncthreads();
  if (t < R) {
    int pos = 0;
    const int k = key[t];
    for (int j = 0; j < R; ++j)
      pos += key[j] < k || (key[j] == k && j < t);
    order[pos] = t;
    tok[pos] = t / topk;
    wsort[pos] = static_cast<float>(w[t]);
    if (inv) inv[t] = pos;
  }
  for (int e = t; e <= E; e += blockDim.x) {
    int prefix = 0, group = 0;
    for (int j = 0; j < e; ++j) {
      prefix += hist[j];
      group += hist[j] != 0;
    }
    off[e] = prefix;
    if (e < E) count[e] = hist[e];
    if (hist[e]) {
      ge[group] = e;
      gb[group] = prefix;
      gn[group] = prefix + hist[e];
    }
  }
}

std::vector<torch::Tensor> prep2(torch::Tensor ids, const c10::optional<torch::Tensor>& map, int64_t E,
    torch::Tensor weights, const c10::optional<torch::Tensor>& touch) {
  TORCH_CHECK(ids.is_cuda() && ids.dim() == 2 && ids.is_contiguous(), "ids must be contiguous GPU [tokens, topk]");
  TORCH_CHECK(ids.scalar_type() == torch::kInt || ids.scalar_type() == torch::kLong, "ids must be int32/int64");
  TORCH_CHECK(ids.size(1) > 0 && ids.numel() <= MAX_ROUTES, "decode routing supports 0..256 routes and positive topk");
  TORCH_CHECK(E > 0 && E <= MAX_EXPERTS, "local expert count must be 1..384");
  TORCH_CHECK(map.has_value() && map->device() == ids.device() && map->dim() == 1 && map->is_contiguous()
              && map->scalar_type() == torch::kInt, "prep2: map must be contiguous int32 on ids device");
  TORCH_CHECK(weights.device() == ids.device() && weights.is_contiguous() && weights.numel() == ids.numel()
              && (weights.scalar_type() == torch::kFloat || weights.scalar_type() == torch::kBFloat16), "prep2: weights fp32/bf16 [tokens, topk]");
  if (touch.has_value())
    TORCH_CHECK(touch->device() == ids.device() && touch->is_contiguous() && touch->scalar_type() == torch::kInt
                && touch->numel() >= E + 1, "prep2: touch must be int32 with >= E+1 entries");
  const c10::cuda::CUDAGuard guard(ids.device());
  const int R = ids.numel();
  auto i32 = ids.options().dtype(torch::kInt);
  auto i64 = ids.options().dtype(torch::kLong);
  auto order = torch::empty({R}, i64), tok = torch::empty({R}, i32);
  auto count = torch::empty({E}, i64), off = torch::empty({E + 1}, i32);
  auto ge = torch::empty({R}, i32), gb = torch::empty({R}, i32), gn = torch::empty({R}, i32);
  auto wsort = torch::empty({R}, ids.options().dtype(torch::kFloat)), ar = torch::empty({R}, i32);
  auto inv = torch::empty({R}, i64);
  auto st = at::cuda::getCurrentCUDAStream();
  int* tp = touch.has_value() ? touch->data_ptr<int>() : nullptr;
#define LAUNCH2(ID, W) prep2_kernel<ID, int, W><<<1, 256, 0, st>>>(ids.data_ptr<ID>(), map->data_ptr<int>(), \
    reinterpret_cast<const W*>(weights.data_ptr()), R, ids.size(1), E, order.data_ptr<int64_t>(), tok.data_ptr<int>(), \
    count.data_ptr<int64_t>(), off.data_ptr<int>(), ge.data_ptr<int>(), gb.data_ptr<int>(), gn.data_ptr<int>(), tp, \
    wsort.data_ptr<float>(), ar.data_ptr<int>(), inv.data_ptr<int64_t>())
  if (weights.scalar_type() == torch::kFloat) {
    if (ids.scalar_type() == torch::kLong) { LAUNCH2(int64_t, float); } else { LAUNCH2(int, float); }
  } else {
    if (ids.scalar_type() == torch::kLong) { LAUNCH2(int64_t, at::BFloat16); } else { LAUNCH2(int, at::BFloat16); }
  }
#undef LAUNCH2
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {order, tok, count, off, ge, gb, gn, wsort, ar, inv};
}

// r4 (2026-12-03): fused MoE combine = torch's
//   down = empty(bf16); down[order] = ds.to(bf16); out = down.float().view(T, topk, H).sum(1); output.copy_(out.to(bf16))
// The sum reproduces torch's Reduce.cuh thread_reduce for this outer (non-contiguous) reduction: vt0 = 4 accumulators,
// value k goes to acc[k % 4] in ascending k, then acc[0] = ((acc0 + acc1) + acc2) + acc3 (sequential combine).
// (The old k20 moe_combine used (a0+a1)+(a2+a3), which differs in rare roundings -> the 11-27 long-decode divergence.)
// The caller still self-checks bitwise per T before trusting it (eager), and only for T values it verified.
__global__ void combine_kernel(const float* __restrict__ ds, const int64_t* __restrict__ inv, int T, int topk, int H,
                               at::BFloat16* __restrict__ out, int64_t out_stride) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)T * H) return;
  const int t = idx / H, h = idx % H;
  float a[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < topk; ++k) {
    const int64_t j = inv[(int64_t)t * topk + k];
    a[k & 3] = a[k & 3] + static_cast<float>(at::BFloat16(ds[j * H + h]));
  }
  float r = a[0];
  r = r + a[1]; r = r + a[2]; r = r + a[3];
  out[(int64_t)t * out_stride + h] = at::BFloat16(r);
}

void combine(torch::Tensor ds, torch::Tensor inv, int64_t T, int64_t topk, torch::Tensor out) {
  TORCH_CHECK(ds.is_cuda() && ds.scalar_type() == torch::kFloat && ds.is_contiguous() && ds.dim() == 2, "combine: ds fp32 [R, H]");
  TORCH_CHECK(inv.scalar_type() == torch::kLong && inv.numel() == T * topk && ds.size(0) >= T * topk, "combine: inv int64 [T*topk]");
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.dim() == 2 && out.size(0) == T && out.size(1) == ds.size(1)
              && out.stride(1) == 1, "combine: out bf16 [T, H] with unit inner stride");
  const c10::cuda::CUDAGuard guard(ds.device());
  const int H = ds.size(1);
  const int64_t n = T * H;
  if (n == 0) return;
  combine_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(ds.data_ptr<float>(), inv.data_ptr<int64_t>(),
      (int)T, (int)topk, H, reinterpret_cast<at::BFloat16*>(out.data_ptr()), out.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace kp_route

TORCH_LIBRARY(kp_route, m) {
  m.def("prep(Tensor ids, Tensor? expert_map, int local_experts) -> Tensor[]");
  m.def("combine(Tensor ds, Tensor inv, int T, int topk, Tensor(a!) out) -> ()");
  m.def("prep2(Tensor ids, Tensor? expert_map, int local_experts, Tensor weights, Tensor? touch) -> Tensor[]");
}
TORCH_LIBRARY_IMPL(kp_route, CUDA, m) { m.impl("prep", &kp_route::prep); m.impl("prep2", &kp_route::prep2); m.impl("combine", &kp_route::combine); }
