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
