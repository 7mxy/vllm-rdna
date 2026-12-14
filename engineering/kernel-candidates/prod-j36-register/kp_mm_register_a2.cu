// A2 retains A1 device arithmetic; enforce its vector-load alignment on the host.
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/BFloat16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace kp_mm_register {

__device__ __forceinline__ float bf16_word(unsigned word, int half) {
  return __uint_as_float((half ? word >> 16 : word & 0xffffu) << 16);
}

__device__ __forceinline__ float chunk_fma(
    const c10::BFloat16* x, const c10::BFloat16* w, float acc) {
  // Every chunk starts at a 32-byte boundary. Vector loads change only transport.
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const uint4 a = reinterpret_cast<const uint4*>(x)[half];
    const uint4 b = reinterpret_cast<const uint4*>(w)[half];
    const unsigned av[4] = {a.x, a.y, a.z, a.w};
    const unsigned bv[4] = {b.x, b.y, b.z, b.w};
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
      acc = ::fmaf(bf16_word(av[pair], 0), bf16_word(bv[pair], 0), acc);
      acc = ::fmaf(bf16_word(av[pair], 1), bf16_word(bv[pair], 1), acc);
    }
  }
  return acc;
}

__global__ void kernel(const c10::BFloat16* __restrict__ x,
                       const c10::BFloat16* __restrict__ w,
                       float* __restrict__ out, int n) {
  const int columns = warpSize / 4;
  const int wave = threadIdx.x / warpSize;
  const int lane = threadIdx.x % warpSize;
  const int chain = lane / columns;
  const int local_col = lane % columns;
  const int col = blockIdx.x * (blockDim.x / 4) + wave * columns + local_col;
  const int row = blockIdx.y;
  float acc = 0.0f;
  if (chain < 3 && col < n) {
    const int count = chain == 0 ? 86 : 85;
    const int shift = ((col / 128) % 8) * 8;
    for (int step = 0; step < count; ++step) {
      const int chunk = ((step + shift) % count) * 3 + chain;
      acc = chunk_fma(x + row * 4096 + chunk * 16,
                      w + col * 4096 + chunk * 16, acc);
    }
  }
  // All lanes participate, including the spare fourth chain and padded columns.
  const float a0 = __shfl(acc, local_col, warpSize);
  const float a1 = __shfl(acc, local_col + columns, warpSize);
  const float a2 = __shfl(acc, local_col + 2 * columns, warpSize);
  if (chain == 0 && col < n) {
    out[row * n + col] = __fadd_rn(__fadd_rn(a0, a1), a2);
  }
}

torch::Tensor mm(const torch::Tensor& x, const torch::Tensor& w) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device() == w.device(),
              "register mm: same GPU required");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 &&
              w.scalar_type() == torch::kBFloat16, "register mm: BF16 required");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == 4096 &&
              w.size(1) == 4096, "register mm: x[M,4096], w[N,4096] required");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "register mm: contiguous inputs required");
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 16, "register mm: 1..16 rows required");
  const int m = x.size(0), n = w.size(0);
  TORCH_CHECK(n == 64 || n == 160 || n == 512 || n == 1024 || n == 2048,
              "register mm: unsupported N");
  TORCH_CHECK(((reinterpret_cast<std::uintptr_t>(x.data_ptr<c10::BFloat16>()) |
                reinterpret_cast<std::uintptr_t>(w.data_ptr<c10::BFloat16>())) & 15u) == 0,
              "register mm: 16-byte aligned input storage required");
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  auto out = torch::empty({m, n}, x.options().dtype(torch::kFloat));
  kernel<<<dim3((n + 31) / 32, m), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<c10::BFloat16>(), w.data_ptr<c10::BFloat16>(),
      out.data_ptr<float>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
}  // namespace kp_mm_register

TORCH_LIBRARY(kp_mm_register, lib) { lib.def("mm(Tensor x, Tensor w) -> Tensor"); }
TORCH_LIBRARY_IMPL(kp_mm_register, CUDA, lib) { lib.impl("mm", &kp_mm_register::mm); }
