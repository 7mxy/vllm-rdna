// kp_mm_stagger2 = kp_mm_stagger.cu (overnight agent) with the N whitelist removed, for testing N = 32320 (lm_head shard).
// Isolated BF16 small-M GEMM reproducing the measured BLAS summation order.
// K=4096, 16-term chunks, 3 partials; partial l owns chunks l,l+3,... .
// Each 128-column tile rotates EACH partial's chunk list by 8*(tile%8).
// The 86/85/85 chunk lengths wrap independently. Final association (a0+a1)+a2.
// No parallel reduction or atomic summation. Default-OFF integration is separate.
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/BFloat16.h>
#include <hip/hip_runtime.h>

namespace kp_mm_stagger2 {

template<int CT, int RT, int THREADS>
__global__ void kernel(const c10::BFloat16* __restrict__ x,
                       const c10::BFloat16* __restrict__ w,
                       float* __restrict__ out, int m, int n) {
  __shared__ c10::BFloat16 sw[3 * CT * 16];
  __shared__ c10::BFloat16 sx[3 * RT * 16];
  __shared__ float partial[3 * RT * CT];
  const int tid = threadIdx.x;
  const int col0 = blockIdx.x * CT;
  const int row0 = blockIdx.y * RT;
  const int shift = ((col0 / 128) % 8) * 8;
  const int lane = tid / (RT * CT);
  const int row = (tid / CT) % RT;
  const int col = tid % CT;
  float acc = 0.0f;
  for (int step = 0; step < 86; ++step) {
    // Cooperatively load contiguous K fragments; avoid strided wavefront reads
    // of W. Share each W fragment across RT rows without materializing W.T.
    for (int i = tid; i < 3 * CT * 16; i += THREADS) {
      const int l = i / (CT * 16);
      const int c = (i / 16) % CT;
      const int count = l == 0 ? 86 : 85;
      const int chunk = ((step + shift) % count) * 3 + l;
      const int k = chunk * 16 + i % 16;
      sw[i] = step < count && col0 + c < n ? w[(col0 + c) * 4096 + k] : c10::BFloat16(0.0f);
    }
    for (int i = tid; i < 3 * RT * 16; i += THREADS) {
      const int l = i / (RT * 16);
      const int r = (i / 16) % RT;
      const int count = l == 0 ? 86 : 85;
      const int chunk = ((step + shift) % count) * 3 + l;
      const int k = chunk * 16 + i % 16;
      sx[i] = step < count && row0 + r < m ? x[(row0 + r) * 4096 + k] : c10::BFloat16(0.0f);
    }
    __syncthreads();
    if (lane < 3 && row0 + row < m && col0 + col < n && step < (lane == 0 ? 86 : 85)) {
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float a = static_cast<float>(sx[(lane * RT + row) * 16 + k]);
        const float b = static_cast<float>(sw[(lane * CT + col) * 16 + k]);
        acc = ::fmaf(a, b, acc);
      }
    }
    __syncthreads();
  }
  if (lane < 3) partial[tid] = acc;
  __syncthreads();
  if (tid < RT * CT && row0 + row < m && col0 + col < n) {
    out[(row0 + row) * n + col0 + col] =
        __fadd_rn(__fadd_rn(partial[tid], partial[RT * CT + tid]), partial[2 * RT * CT + tid]);
  }
}

torch::Tensor mm(const torch::Tensor& x, const torch::Tensor& w, int64_t variant) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device() == w.device(), "stagger mm: same CUDA device required");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16, "stagger mm: BF16 required");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == 4096 && w.size(1) == 4096,
              "stagger mm: x[M,4096], w[N,4096] required");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "stagger mm: contiguous inputs required");
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 16, "stagger mm: 1..16 rows required");
  const int m = static_cast<int>(x.size(0));
  const int n = static_cast<int>(w.size(0));
  TORCH_CHECK(n >= 1, "stagger mm: N >= 1 required");  // kp_mm_stagger2: any N, exactness is decided by test
  TORCH_CHECK(variant >= 0 && variant <= 3, "stagger mm: variant 0..3 required");
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  auto out = torch::empty({m, n}, x.options().dtype(torch::kFloat));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = x.data_ptr<c10::BFloat16>();
  const auto* wp = w.data_ptr<c10::BFloat16>();
  if (variant == 0) {
    kernel<4,1,64><<<dim3((n+3)/4,m),64,0,stream>>>(xp,wp,out.data_ptr<float>(),m,n);
  } else if (variant == 1) {
    kernel<8,1,64><<<dim3((n+7)/8,m),64,0,stream>>>(xp,wp,out.data_ptr<float>(),m,n);
  } else if (variant == 2) {
    kernel<8,4,128><<<dim3((n+7)/8,(m+3)/4),128,0,stream>>>(xp,wp,out.data_ptr<float>(),m,n);
  } else {
    kernel<16,4,256><<<dim3((n+15)/16,(m+3)/4),256,0,stream>>>(xp,wp,out.data_ptr<float>(),m,n);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

} // namespace kp_mm_stagger2

TORCH_LIBRARY(kp_mm_stagger2, lib) { lib.def("mm(Tensor x, Tensor w, int variant) -> Tensor"); }
TORCH_LIBRARY_IMPL(kp_mm_stagger2, CUDA, lib) { lib.impl("mm", &kp_mm_stagger2::mm); }
