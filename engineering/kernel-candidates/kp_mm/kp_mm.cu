// Small-M BF16 x BF16 -> FP32 matmul for the decode step (kernel-perf work, isolated library).
//
// torch.mm(x, W.T, out_dtype=torch.float32) with x BF16 [M, K] (M = 4 decode rows) and W BF16 [N, K] goes through the
// BLAS path and costs ~195-255 us per call inside a replayed graph regardless of size (arm j16kt8), 147 calls per decode
// step. This kernel computes out[m, n] = sum_k x[m, k] * W[n, k] with one thread per output column n, all M rows in the
// same pass, FP32 accumulation over k in ascending order.
// variant 0: fused multiply-add per term (fmaf); variant 1: separate multiply then add (no contraction).
// Which variant (if any) is bit-identical to the BLAS result is decided by test, not assumed.

#include <cstdint>

#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/BFloat16.h>

#include <hip/hip_runtime.h>

namespace kp_mm {

constexpr int MAX_M = 16;

template <int VARIANT>
__global__ void mm_kernel(const c10::BFloat16* __restrict__ x, const c10::BFloat16* __restrict__ w,
                          float* __restrict__ out, int m_rows, int k_dim, int n_dim) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= n_dim) return;
  const c10::BFloat16* wrow = w + static_cast<int64_t>(n) * k_dim;
  float acc[MAX_M];
  for (int m = 0; m < m_rows; ++m) acc[m] = 0.0f;
  for (int k = 0; k < k_dim; ++k) {
    const float wv = static_cast<float>(wrow[k]);
    for (int m = 0; m < m_rows; ++m) {
      const float xv = static_cast<float>(x[static_cast<int64_t>(m) * k_dim + k]);
      if (VARIANT == 0) {
        acc[m] = ::fmaf(xv, wv, acc[m]);
      } else {
        volatile float product = xv * wv;  // volatile blocks contraction into an FMA
        acc[m] = acc[m] + product;
      }
    }
  }
  for (int m = 0; m < m_rows; ++m) out[static_cast<int64_t>(m) * n_dim + n] = acc[m];
}

torch::Tensor mm(const torch::Tensor& x, const torch::Tensor& w, int64_t variant) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.is_contiguous() && w.is_contiguous(), "kp_mm: contiguous CUDA inputs");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16, "kp_mm: BF16 inputs");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "kp_mm: x [M, K], w [N, K]");
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= MAX_M, "kp_mm: 1..16 rows");
  TORCH_CHECK(variant == 0 || variant == 1, "kp_mm: variant 0 or 1");
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  torch::Tensor out = torch::empty({x.size(0), w.size(0)}, x.options().dtype(torch::kFloat));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = 64;
  const uint32_t grid = static_cast<uint32_t>((w.size(0) + threads - 1) / threads);
  const auto* xp = reinterpret_cast<const c10::BFloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const c10::BFloat16*>(w.data_ptr());
  if (variant == 0) {
    mm_kernel<0><<<grid, threads, 0, stream>>>(xp, wp, out.data_ptr<float>(), static_cast<int>(x.size(0)),
                                               static_cast<int>(x.size(1)), static_cast<int>(w.size(0)));
  } else {
    mm_kernel<1><<<grid, threads, 0, stream>>>(xp, wp, out.data_ptr<float>(), static_cast<int>(x.size(0)),
                                               static_cast<int>(x.size(1)), static_cast<int>(w.size(0)));
  }
  return out;
}

}  // namespace kp_mm

TORCH_LIBRARY(kp_mm, library) { library.def("mm(Tensor x, Tensor w, int variant) -> Tensor"); }
TORCH_LIBRARY_IMPL(kp_mm, CUDA, library) { library.impl("mm", &kp_mm::mm); }
