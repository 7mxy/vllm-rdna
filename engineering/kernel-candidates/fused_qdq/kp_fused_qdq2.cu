// Fused dynamic FP8 activation quantize-dequantize for gfx1030 (kernel-perf work, isolated library).
//
// One kernel that reproduces, bit for bit, the Python chain used by the DSV4 BF16 fast paths:
//
//   blocks    = x.float().reshape(-1, n // block, block)
//   amax      = blocks.abs().amax(dim=-1).clamp_min(1e-4)
//   scale     = exp2(ceil(log2(amax / 448.0))).to(float8_e8m0fnu).float()
//   quantized = (blocks / scale).clamp(-448, 448).to(float8_e4m3fn)
//   out       = quantized.float() * scale                     # FP32, same shape as x
//
// Every scalar step uses the same C++ expression / c10 conversion that the torch elementwise kernels use
// (c10::BFloat16, c10::Float8_e8m0fnu, c10::Float8_e4m3fn, ::log2f, ::ceilf, ::exp2f), in the same order, with
// no reassociation: each block is independent and amax is an exact (order-free) maximum.
// The decode graph launches ~16 tiny kernels per call for this chain, 322 calls per step; this is 1.
//
// One thread per (row, block): serial pass for amax, serial pass to write. Blocks are 128 wide in practice.

#include <cmath>
#include <cstdint>
#include <tuple>

#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/util/Float8_e8m0fnu.h>

#include <hip/hip_runtime.h>

namespace kp_fused_qdq2 {

__device__ __forceinline__ float load_value(const c10::BFloat16* p) { return static_cast<float>(*p); }
__device__ __forceinline__ float load_value(const float* p) { return *p; }

// MODE 0: out = FP32 dequantized (q * scale). MODE 1: out_q = E4M3 bytes, out_scale = UE8M0 byte per block.
template <typename T, int MODE>
__global__ void qdq_kernel(const T* __restrict__ x, float* __restrict__ out, uint8_t* __restrict__ out_q,
                           uint8_t* __restrict__ out_scale, int64_t blocks_total, int block) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= blocks_total) return;
  const T* src = x + index * block;
  // torch amax propagates NaN; max of |v| otherwise.
  float amax = ::fabsf(load_value(src));
  bool nan = amax != amax;
  for (int i = 1; i < block; ++i) {
    const float a = ::fabsf(load_value(src + i));
    nan = nan || (a != a);
    amax = a > amax ? a : amax;
  }
  if (nan) amax = NAN;
  // clamp_min(1e-4): torch keeps NaN, otherwise max(amax, min).
  if (!(amax != amax)) amax = amax < 1e-4f ? 1e-4f : amax;
  // torch's CUDA true-divide by a Python scalar multiplies by the FP32 reciprocal (BinaryDivTrueKernel), so
  // `amax / 448.0` is amax * (1.0f / 448.0f). A real division differs a few ulps above 448 * 2^k and flips ceil().
  const float inv448 = 1.0f / 448.0f;
  const c10::Float8_e8m0fnu scale8(::exp2f(::ceilf(::log2f(amax * inv448))));
  const float scale = static_cast<float>(scale8);
  if (MODE == 1) out_scale[index] = scale8.x;
  for (int i = 0; i < block; ++i) {
    float q = load_value(src + i) / scale;
    // torch clamp(min, max) = min(max(q, lo), hi), NaN kept.
    if (!(q != q)) {
      q = q < -448.0f ? -448.0f : q;
      q = q > 448.0f ? 448.0f : q;
    }
    const c10::Float8_e4m3fn q8(q);
    if (MODE == 1) {
      out_q[index * block + i] = q8.x;
    } else {
      out[index * block + i] = static_cast<float>(q8) * scale;
    }
  }
}

// Variant for large inputs (prefill): one 64-thread group per data block. Threads take strided elements, the block
// maximum is an exact tree reduction in shared memory (max is order-free; NaN is tracked separately), then every
// thread applies the identical scalar expressions as qdq_kernel.
template <typename T, int MODE>
__global__ void qdq_kernel_wide(const T* __restrict__ x, float* __restrict__ out, uint8_t* __restrict__ out_q,
                                uint8_t* __restrict__ out_scale, int64_t blocks_total, int block) {
  __shared__ float smax[64];
  __shared__ int snan[64];
  const int64_t index = blockIdx.x;
  const int t = threadIdx.x;
  const T* src = x + index * block;
  float local = 0.0f;
  int nan = 0;
  for (int i = t; i < block; i += 64) {
    const float a = ::fabsf(load_value(src + i));
    nan |= (a != a) ? 1 : 0;
    local = a > local ? a : local;
  }
  smax[t] = local;
  snan[t] = nan;
  __syncthreads();
  for (int stride = 32; stride > 0; stride >>= 1) {
    if (t < stride) {
      const float other = smax[t + stride];
      smax[t] = other > smax[t] ? other : smax[t];
      snan[t] |= snan[t + stride];
    }
    __syncthreads();
  }
  float amax = snan[0] ? NAN : smax[0];
  if (!(amax != amax)) amax = amax < 1e-4f ? 1e-4f : amax;
  const float inv448 = 1.0f / 448.0f;
  const c10::Float8_e8m0fnu scale8(::exp2f(::ceilf(::log2f(amax * inv448))));
  const float scale = static_cast<float>(scale8);
  if (MODE == 1 && t == 0) out_scale[index] = scale8.x;
  for (int i = t; i < block; i += 64) {
    float q = load_value(src + i) / scale;
    if (!(q != q)) {
      q = q < -448.0f ? -448.0f : q;
      q = q > 448.0f ? 448.0f : q;
    }
    const c10::Float8_e4m3fn q8(q);
    if (MODE == 1) {
      out_q[index * block + i] = q8.x;
    } else {
      out[index * block + i] = static_cast<float>(q8) * scale;
    }
  }
}

static void check(const torch::Tensor& x, int64_t block) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "kp_fused_qdq: contiguous CUDA input required");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 || x.scalar_type() == torch::kFloat, "kp_fused_qdq: BF16 or FP32 input");
  TORCH_CHECK(block > 0 && block <= 4096 && x.dim() >= 1 && x.size(-1) % block == 0, "kp_fused_qdq: bad block size");
}

// variant: 0 = auto (wide when more than 4096 blocks), 1 = one thread per block, 2 = wide.
template <int MODE>
static void launch(const torch::Tensor& x, float* out, uint8_t* out_q, uint8_t* out_scale, int64_t block, int64_t variant) {
  const int64_t blocks_total = x.numel() / block;
  if (blocks_total == 0) return;
  TORCH_CHECK(variant >= 0 && variant <= 2, "kp_fused_qdq2: variant 0, 1 or 2");
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = 64;
  const bool wide = variant == 2 || (variant == 0 && blocks_total > 4096);
  const bool bf16 = x.scalar_type() == torch::kBFloat16;
  const auto* xb = reinterpret_cast<const c10::BFloat16*>(x.data_ptr());
  const auto* xf = reinterpret_cast<const float*>(x.data_ptr());
  const int b = static_cast<int>(block);
  if (wide) {
    TORCH_CHECK(blocks_total <= UINT32_MAX, "kp_fused_qdq2: too many blocks");
    const uint32_t grid = static_cast<uint32_t>(blocks_total);
    if (bf16) {
      qdq_kernel_wide<c10::BFloat16, MODE><<<grid, threads, 0, stream>>>(xb, out, out_q, out_scale, blocks_total, b);
    } else {
      qdq_kernel_wide<float, MODE><<<grid, threads, 0, stream>>>(xf, out, out_q, out_scale, blocks_total, b);
    }
  } else {
    const uint32_t grid = static_cast<uint32_t>((blocks_total + threads - 1) / threads);
    if (bf16) {
      qdq_kernel<c10::BFloat16, MODE><<<grid, threads, 0, stream>>>(xb, out, out_q, out_scale, blocks_total, b);
    } else {
      qdq_kernel<float, MODE><<<grid, threads, 0, stream>>>(xf, out, out_q, out_scale, blocks_total, b);
    }
  }
}

torch::Tensor qdq(const torch::Tensor& x, int64_t block, int64_t variant) {
  check(x, block);
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  torch::Tensor out = torch::empty(x.sizes(), x.options().dtype(torch::kFloat));
  launch<0>(x, out.data_ptr<float>(), nullptr, nullptr, block, variant);
  return out;
}

// Returns (E4M3 tensor shaped like x, UE8M0 scales shaped [numel / n, n / block]).
std::tuple<torch::Tensor, torch::Tensor> quantize(const torch::Tensor& x, int64_t block, int64_t variant) {
  check(x, block);
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  const int64_t n = x.size(-1);
  torch::Tensor q = torch::empty(x.sizes(), x.options().dtype(torch::kFloat8_e4m3fn));
  torch::Tensor scale = torch::empty({n == 0 ? 0 : x.numel() / n, n / block}, x.options().dtype(torch::kFloat8_e8m0fnu));
  launch<1>(x, nullptr, reinterpret_cast<uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(scale.data_ptr()), block, variant);
  return {q, scale};
}

}  // namespace kp_fused_qdq2

TORCH_LIBRARY(kp_fused_qdq2, library) {
  library.def("qdq(Tensor x, int block, int variant) -> Tensor");
  library.def("quantize(Tensor x, int block, int variant) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(kp_fused_qdq2, CUDA, library) {
  library.impl("qdq", &kp_fused_qdq2::qdq);
  library.impl("quantize", &kp_fused_qdq2::quantize);
}
