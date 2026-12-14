// Experimental prefill-only direction: reuse each BF16 activation across columns.
// Each output retains the original ascending256 FP32 FMAs; no dot2/reassociation.
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace kp_dense_2d {
__device__ __forceinline__ float fp8(uint8_t code) {
  const unsigned mag = code & 0x7fu;
  const half scaled = __hmul(__ushort_as_half(static_cast<uint16_t>(mag<<7)),__ushort_as_half(0x5c00));
  const uint16_t value = mag == 0x7fu ? 0x7e00 : __half_as_ushort(scaled);
  return __half2float(__ushort_as_half(value | (static_cast<uint16_t>(code&0x80u)<<8)));
}

template<int MT,int NT,int MR,int NR,int KT>
__global__ void kernel(const __hip_bfloat16* __restrict__ a,const uint8_t* __restrict__ w,
    const float* __restrict__ scales,float* __restrict__ out,int m,int n,int k) {
  static_assert(NT/NR == 32 && MT/MR == 8);
  const int thread = threadIdx.x;
  const int tm = thread/32, tn = thread%32;
  const int m0 = blockIdx.y*MT, n0 = blockIdx.x*NT, split = blockIdx.z;
  const int k0 = split*256;
  __shared__ __align__(16) __hip_bfloat16 ax[MT][KT+2];
  __shared__ __align__(16) float bx[KT][NT];
  float accum[MR][NR];
  #pragma unroll
  for (int r=0;r<MR;++r) {
    #pragma unroll
    for (int c=0;c<NR;++c) accum[r][c]=0.0f;
  }
  const int scale_col=n0+thread%NT;
  const float scale0=scale_col<n ? scales[(int64_t)(2*split)*n+scale_col] : 0.0f;
  const float scale1=scale_col<n ? scales[(int64_t)(2*split+1)*n+scale_col] : 0.0f;
  for (int stage=0;stage<256;stage+=KT) {
    #pragma unroll
    for (int index=thread;index<MT*KT;index+=256) {
      const int row=index/KT, kk=index%KT;
      ax[row][kk]=m0+row<m ? a[(int64_t)(m0+row)*k+k0+stage+kk] : __float2bfloat16(0.0f);
    }
    const float scale=stage<128 ? scale0 : scale1;
    #pragma unroll
    for (int index=thread;index<KT*NT;index+=256) {
      const int kk=index/NT, col=index%NT;
      bx[kk][col]=n0+col<n ? fp8(w[(int64_t)(k0+stage+kk)*n+n0+col])*scale : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int kk=0;kk<KT;++kk) {
      float weights[NR];
      #pragma unroll
      for (int c=0;c<NR;++c) weights[c]=bx[kk][tn*NR+c];
      #pragma unroll
      for (int r=0;r<MR;++r) {
        const float value=__bfloat162float(ax[tm*MR+r][kk]);
        #pragma unroll
        for (int c=0;c<NR;++c) accum[r][c]=::fmaf(value,weights[c],accum[r][c]);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r=0;r<MR;++r) {
    const int row=m0+tm*MR+r;
    #pragma unroll
    for (int c=0;c<NR;++c) {
      const int col=n0+tn*NR+c;
      if (row<m && col<n) out[((int64_t)split*m+row)*n+col]=accum[r][c];
    }
  }
}

template<int MT,int NT,int MR,int NR,int KT>
void launch(const torch::Tensor& a,const torch::Tensor& w,const torch::Tensor& s,torch::Tensor& p,int m,int n,int k) {
  kernel<MT,NT,MR,NR,KT><<<dim3((n+NT-1)/NT,(m+MT-1)/MT,k/256),256,0,at::cuda::getCurrentCUDAStream()>>>(
    reinterpret_cast<const __hip_bfloat16*>(a.data_ptr()),w.data_ptr<uint8_t>(),s.data_ptr<float>(),p.data_ptr<float>(),m,n,k);
}

void partials(torch::Tensor a,torch::Tensor w,torch::Tensor s,torch::Tensor p,int64_t variant) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda() && s.is_cuda() && p.is_cuda(),"CUDA tensors required");
  TORCH_CHECK(a.device()==w.device() && a.device()==s.device() && a.device()==p.device(),"Same GPU required");
  TORCH_CHECK(a.scalar_type()==torch::kBFloat16 && w.scalar_type()==torch::kUInt8 &&
              s.scalar_type()==torch::kFloat32 && p.scalar_type()==torch::kFloat32,"BF16/U8/F32/F32 required");
  TORCH_CHECK(a.dim()==2 && w.dim()==2 && s.dim()==2 && p.dim()==3,"Invalid dimensions");
  TORCH_CHECK(a.is_contiguous() && w.is_contiguous() && s.is_contiguous() && p.is_contiguous(),"Contiguous tensors required");
  const int m=a.size(0),k=a.size(1),n=w.size(1);
  TORCH_CHECK(m>=1 && m<=512 && k>=256 && k<=12288 && k%256==0 && n>=4 && n<=12288 && n%4==0,"Unsupported shape");
  TORCH_CHECK(w.size(0)==k && s.size(0)==k/128 && s.size(1)==n &&
              p.size(0)==k/256 && p.size(1)==m && p.size(2)==n,"Shape mismatch");
  const c10::cuda::CUDAGuard guard(a.device());
  switch(variant) {
    case 0: launch<64,128,8,4,16>(a,w,s,p,m,n,k); break;
    case 1: launch<32,128,4,4,16>(a,w,s,p,m,n,k); break;
    case 2: launch<64,128,8,4,32>(a,w,s,p,m,n,k); break;
    case 3: launch<64,64,8,2,32>(a,w,s,p,m,n,k); break;
    case 4: launch<32,128,4,4,32>(a,w,s,p,m,n,k); break;
    default: TORCH_CHECK(false,"Invalid2D variant");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
TORCH_LIBRARY(kp_dense_2d,lib) { lib.def("partials(Tensor a, Tensor w, Tensor s, Tensor(a!) p, int variant) -> ()"); }
TORCH_LIBRARY_IMPL(kp_dense_2d,CUDA,lib) { lib.impl("partials",&kp_dense_2d::partials); }
