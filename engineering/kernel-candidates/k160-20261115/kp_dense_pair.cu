// Experimental only: exact BF16->FP32 LDS staging and paired E4M3 decode.
// Same ascending256-term split-K FMA chains. No activation is narrowed to FP16.
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace kp_dense_pair {
__device__ __forceinline__ uint16_t scalar_bits(uint8_t code) {
  const unsigned mag = code & 0x7fu;
  const half scaled = __hmul(__ushort_as_half(static_cast<uint16_t>(mag << 7)),
                             __ushort_as_half(0x5c00));
  const uint16_t bits = mag == 0x7fu ? 0x7e00 : __half_as_ushort(scaled);
  return bits | (static_cast<uint16_t>(code & 0x80u) << 8);
}

__device__ __forceinline__ float2 decode_pair(uint8_t a, uint8_t b) {
  const uint32_t packed = ((a & 0x7fu) << 7) | ((a & 0x80u) << 8)
                        | ((b & 0x7fu) << 23) | ((b & 0x80u) << 24);
  const half factor = __ushort_as_half(0x5c00);  // exact256
  const half2 scaled = __hmul2(__builtin_bit_cast(half2, packed), __halves2half2(factor, factor));
  uint32_t result = __builtin_bit_cast(uint32_t, scaled);
  if ((a & 0x7f) == 0x7f)
    result = (result & 0xffff0000u) | (0x7e00u | ((a & 0x80u) << 8));
  if ((b & 0x7f) == 0x7f)
    result = (result & 0x0000ffffu) | ((0x7e00u | ((b & 0x80u) << 8)) << 16);
  return __half22float2(__builtin_bit_cast(half2, result));
}

template<int MT, bool Pair>
__global__ void partials_kernel(const __hip_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w, const float* __restrict__ scales,
    float* __restrict__ output, int m, int n, int k) {
  const int lane = threadIdx.x;
  const int col = blockIdx.x * 256 + lane;
  const int row0 = blockIdx.y * MT;
  const int split = blockIdx.z;
  const int start = split * 256;
  // No padding: the32-row variant uses exactly32KiB, allowing two resident blocks.
  __shared__ float x[MT][256];
  #pragma unroll
  for (int row = 0; row < MT; ++row)
    x[row][lane] = row0 + row < m ? __bfloat162float(a[(int64_t)(row0+row)*k+start+lane]) : 0.0f;
  __syncthreads();
  if (col >= n) return;
  float accum[MT];
  #pragma unroll
  for (int row = 0; row < MT; ++row) accum[row] = 0.0f;
  #pragma unroll
  for (int half_group = 0; half_group < 2; ++half_group) {
    const float scale = scales[(int64_t)(2*split+half_group)*n+col];
    for (int position = half_group*128; position < (half_group+1)*128; position += 8) {
      uint8_t codes[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) codes[j] = w[(int64_t)(start+position+j)*n+col];
      #pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        float2 weights;
        if constexpr (Pair) weights = decode_pair(codes[2*pair], codes[2*pair+1]);
        else weights = make_float2(__half2float(__ushort_as_half(scalar_bits(codes[2*pair]))),
                                   __half2float(__ushort_as_half(scalar_bits(codes[2*pair+1]))));
        const float w0 = weights.x * scale;
        const float w1 = weights.y * scale;
        #pragma unroll
        for (int row = 0; row < MT; ++row) {
          accum[row] = ::fmaf(x[row][position+2*pair], w0, accum[row]);
          accum[row] = ::fmaf(x[row][position+2*pair+1], w1, accum[row]);
        }
      }
    }
  }
  #pragma unroll
  for (int row = 0; row < MT; ++row)
    if (row0+row < m) output[((int64_t)split*m+row0+row)*n+col] = accum[row];
}

template<int MT, bool Pair>
void launch(const torch::Tensor& a, const torch::Tensor& w, const torch::Tensor& scales,
            torch::Tensor& p, int m, int n, int k) {
  partials_kernel<MT, Pair><<<dim3((n+255)/256, (m+MT-1)/MT, k/256), 256, 0,
      at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const __hip_bfloat16*>(a.data_ptr()),
      w.data_ptr<uint8_t>(), scales.data_ptr<float>(), p.data_ptr<float>(), m, n, k);
}

void partials(torch::Tensor a, torch::Tensor w, torch::Tensor scales, torch::Tensor p, int64_t variant) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda() && scales.is_cuda() && p.is_cuda(), "all inputs must be CUDA tensors");
  TORCH_CHECK(a.device() == w.device() && a.device() == scales.device() && a.device() == p.device(), "same GPU required");
  TORCH_CHECK(a.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kUInt8 &&
              scales.scalar_type() == torch::kFloat32 && p.scalar_type() == torch::kFloat32, "BF16/U8/F32/F32 required");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2 && scales.dim() == 2 && p.dim() == 3, "invalid dimensions");
  TORCH_CHECK(a.is_contiguous() && w.is_contiguous() && scales.is_contiguous() && p.is_contiguous(), "contiguous tensors required");
  const int m = a.size(0), k = a.size(1), n = w.size(1);
  TORCH_CHECK(m >= 1 && m <= 512 && k >= 256 && k <= 12288 && k%256 == 0 && n >= 1 && n <= 12288, "unsupported shape");
  TORCH_CHECK(w.size(0) == k && scales.size(0) == k/128 && scales.size(1) == n &&
              p.size(0) == k/256 && p.size(1) == m && p.size(2) == n, "shape mismatch");
  TORCH_CHECK(variant >= 0 && variant <= 2, "variant0 scalar decode,1 paired decode,2 paired decode MT16 for M9..16");
  const c10::cuda::CUDAGuard guard(a.device());
  #define DISPATCH(MT) do { if (variant == 0) launch<MT, false>(a,w,scales,p,m,n,k); \
                            else launch<MT, true>(a,w,scales,p,m,n,k); } while(0)
  if (m == 1) { DISPATCH(1); }
  else if (m <= 2) { DISPATCH(2); }
  else if (m <= 4) { DISPATCH(4); }
  else if (m <= 8) { DISPATCH(8); }
  else if (m <= 16 && variant == 2) { DISPATCH(16); }
  else if (m <= 16) { DISPATCH(8); }
  else { DISPATCH(32); }
  #undef DISPATCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void decode_kernel(float* out, bool paired) {
  const int a = threadIdx.x;
  const int b = 255-a;
  if (paired) {
    const float2 values = decode_pair(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
    out[2*a] = values.x;
    out[2*a+1] = values.y;
  } else {
    out[2*a] = __half2float(__ushort_as_half(scalar_bits(static_cast<uint8_t>(a))));
    out[2*a+1] = __half2float(__ushort_as_half(scalar_bits(static_cast<uint8_t>(b))));
  }
}

torch::Tensor decode(bool paired) {
  auto out = torch::empty({256,2}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
  decode_kernel<<<1,256,0,at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<float>(), paired);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
}  // namespace kp_dense_pair

TORCH_LIBRARY(kp_dense_pair, lib) {
  lib.def("partials(Tensor a, Tensor w, Tensor scales, Tensor(a!) p, int variant) -> ()");
  lib.def("decode(bool paired) -> Tensor");
}
TORCH_LIBRARY_IMPL(kp_dense_pair, CUDA, lib) { lib.impl("partials", &kp_dense_pair::partials); }
TORCH_LIBRARY_IMPL(kp_dense_pair, CompositeExplicitAutograd, lib) { lib.impl("decode", &kp_dense_pair::decode); }
