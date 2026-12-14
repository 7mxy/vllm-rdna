// kp_idx: V4.1 decode indexer logits for the 16x16-tiled ("SHUFFLE") fp8 index-K cache on gfx1030, 32 heads.
// logits[r, l] = sc[l] * sum_h w[r,h] * relu( sum_d k[l,d] * q[r,h,d] ),  r = b*nn + j, masked to -inf unless
// l < lim[r] && l <= qoff[r]. Same math as kp_v41_idxfix.paged_logits_shuffled_vec(_nn) (fp8->fp32 exact, fp32 accumulate),
// fixed summation order (d ascending, then h ascending) -> deterministic; O(1) extra memory (vs the torch path's [B,nn,L,H]).
#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <ATen/hip/HIPContext.h>
#include <cmath>

#define DIM 128
#define TPB 128

__device__ __forceinline__ float fp8e4m3fn_to_f(unsigned v) {
    unsigned s = v >> 7, e = (v >> 3) & 15, m = v & 7;
    float r;
    if (e == 0) r = ldexpf((float) m, -9);                     // subnormal: m * 2^-9
    else if (e == 15 && m == 7) r = NAN;                        // e4m3fn: only S.1111.111 is NaN
    else r = ldexpf((float) (8 + m), (int) e - 10);             // (1 + m/8) * 2^(e-7)
    return s ? -r : r;
}

template <int H>
__global__ void __launch_bounds__(TPB) kp_idx_kernel(const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kv, long kv_stride,
        const float* __restrict__ w, const int* __restrict__ bt, int bt_stride, const long* __restrict__ lim, const long* __restrict__ qoff,
        float* __restrict__ out, long out_stride, int nn, int bs, int P, int maxlen) {
    __shared__ float qs[H * DIM];
    __shared__ float ws[H];
    __shared__ float lut[256];
    const int r = blockIdx.y, b = r / nn;
    for (int i = threadIdx.x; i < 256; i += TPB) lut[i] = fp8e4m3fn_to_f(i);
    __syncthreads();
    const uint8_t* qr = q8 + (long) r * H * DIM;
    for (int i = threadIdx.x; i < H * DIM; i += TPB) qs[i] = lut[qr[i]];
    for (int i = threadIdx.x; i < H; i += TPB) ws[i] = w[(long) r * H + i];
    __syncthreads();
    const long l = (long) blockIdx.x * TPB + threadIdx.x;
    const long L = (long) P * bs;
    if (l >= L || l >= maxlen) return;
    const long lm = lim[r], qo = qoff[r];
    if (!(l < lm && l <= qo)) { out[(long) r * out_stride + l] = -INFINITY; return; }
    const int p = (int) (l / bs), t = (int) (l % bs);
    int page = bt[(long) b * bt_stride + p]; if (page < 0) page = 0;
    const uint8_t* pg = kv + (long) page * kv_stride;
    float k[DIM];
    if (bs > 1) {
        // [bs/16, dim/16, 16 tok, 16 dim]
        const uint8_t* base = pg + (long) (t / 16) * (DIM / 16) * 256 + (t % 16) * 16;
        #pragma unroll
        for (int dt = 0; dt < DIM / 16; ++dt) {
            const uint4 v4 = *(const uint4*) (base + dt * 256);
            const unsigned wv[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma unroll
            for (int x = 0; x < 16; ++x) k[dt * 16 + x] = lut[(wv[x >> 2] >> ((x & 3) * 8)) & 255];
        }
    } else {
        #pragma unroll
        for (int d = 0; d < DIM; ++d) k[d] = lut[pg[d]];
    }
    const float sc = *(const float*) (pg + (long) bs * DIM + (long) t * 4);
    float acc = 0.f;
    for (int h = 0; h < H; ++h) {
        float s = 0.f;
        #pragma unroll
        for (int d = 0; d < DIM; ++d) s = fmaf(k[d], qs[h * DIM + d], s);
        acc += fmaxf(s, 0.f) * ws[h];
    }
    out[(long) r * out_stride + l] = acc * sc;
}

torch::Tensor paged_logits(torch::Tensor q8, torch::Tensor kv, torch::Tensor w, torch::Tensor bt, torch::Tensor lim, torch::Tensor qoff,
                           int64_t P, int64_t maxlen) {
    // q8 [B, nn, H, 128] uint8 view of fp8; kv [pages, bs*(128+4)] uint8; w [B*nn, H] f32; bt [B, Pmax] int32; lim/qoff [B*nn] int64
    TORCH_CHECK(q8.size(3) == DIM && q8.is_contiguous() && kv.is_contiguous() && w.is_contiguous() && bt.stride(1) == 1);
    const int B = q8.size(0), nn = q8.size(1), H = q8.size(2);
    const int bs = kv.size(1) / (DIM + 4);
    auto out = torch::full({(long) B * nn, maxlen}, -INFINITY, w.options());
    const long n = std::min<long>((long) P * bs, maxlen);
    if (n <= 0) return out;
    dim3 grid((unsigned) ((n + TPB - 1) / TPB), (unsigned) (B * nn));
    auto st = at::hip::getCurrentHIPStream();
    TORCH_CHECK(H == 32 || H == 64, "kp_idx: heads must be 32 or 64");
    if (H == 32)
        hipLaunchKernelGGL(kp_idx_kernel<32>, grid, dim3(TPB), 0, st, q8.data_ptr<uint8_t>(), kv.data_ptr<uint8_t>(), kv.stride(0),
                           w.data_ptr<float>(), bt.data_ptr<int>(), (int) bt.stride(0), lim.data_ptr<long>(), qoff.data_ptr<long>(),
                           out.data_ptr<float>(), out.stride(0), nn, bs, (int) P, (int) maxlen);
    else
        hipLaunchKernelGGL(kp_idx_kernel<64>, grid, dim3(TPB), 0, st, q8.data_ptr<uint8_t>(), kv.data_ptr<uint8_t>(), kv.stride(0),
                           w.data_ptr<float>(), bt.data_ptr<int>(), (int) bt.stride(0), lim.data_ptr<long>(), qoff.data_ptr<long>(),
                           out.data_ptr<float>(), out.stride(0), nn, bs, (int) P, (int) maxlen);
    return out;
}

TORCH_LIBRARY(kp_idx, m) { m.def("paged_logits(Tensor q8, Tensor kv, Tensor w, Tensor bt, Tensor lim, Tensor qoff, int P, int maxlen) -> Tensor"); }
TORCH_LIBRARY_IMPL(kp_idx, CUDA, m) { m.impl("paged_logits", &paged_logits); }
