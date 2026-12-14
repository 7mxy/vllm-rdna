// GPU-only rank-ordered TP reduce through one shared, host-registered (pinned, mapped) memory segment.
// No host involvement per call and no host-visible per-call arguments, so it can be captured in a CUDA/HIP graph.
//
// Segment layout (same pages mapped by all 4 processes, each registers it and passes its own device pointer):
//   [0, 4096)  header: int64 ready[j] at byte 64*j, int64 done[j] at byte 1024 + 64*j (separate 64-byte lines)
//   [4096, ..) 2 slot sets x 4 ranks x slot_bytes
// Per process: int64 seq[1] in GPU memory (call counter, advanced by the kernels themselves), int32 err[1].
//
// Call n (n = seq + 1) on rank r, partial x [numel] (fp32 or bf16), output out [numel]:
//   K1 (many blocks): every block waits done[j] >= n - 2 for all j (slot set n % 2 is free), then stores x bits to
//      slot[n % 2][r]; __threadfence_system().
//   K2 (1 thread):    seq = n; ready[r] = n (system-scope release).
//   K3 (many blocks): every block waits ready[j] >= n for all j (system-scope acquire), then
//      out = ((x0 + x1) + x2) + x3 in the value dtype (bf16: fp32 add then RNE per step, as torch add_ does),
//      own partial read from GPU memory, peers' from their slots.
//   K4 (1 thread):    done[r] = n (release).
// Spins are bounded by a clock budget; a timeout sets err = 1 + (which wait) and the call returns garbage instead of
// hanging the GPU. The host checks err outside graph capture.
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace kp_gred {
constexpr int WORLD = 4;
constexpr int64_t HEADER = 4096;
constexpr int64_t DONE_OFFSET = 1024;  // ready[j] at byte 64*j, done[j] at byte 1024 + 64*j
constexpr int THREADS = 256;
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int64_t load_acq(const int64_t* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void store_rel(int64_t* p, int64_t v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Block-wide wait: thread 0 spins until counters[j] >= target for every j, bounded by `budget` clock ticks.
__device__ __forceinline__ void block_wait(const int64_t* counters, int64_t target, int64_t budget, int* err, int code) {
  if (threadIdx.x == 0) {
    const int64_t start = wall_clock64();
    for (int j = 0; j < WORLD; ++j) {
      while (load_acq(counters + 8 * j) < target) {
        if (wall_clock64() - start > budget) { atomicExch(err, code); break; }
        __builtin_amdgcn_s_sleep(1);
      }
    }
  }
  __syncthreads();
}

__global__ void k1_publish_data(const uint4* __restrict__ x, int64_t n16, uint8_t* seg, int64_t slot_bytes, int rank,
                                const int64_t* seq, int64_t budget, int* err) {
  const int64_t n = seq[0] + 1;
  block_wait(reinterpret_cast<const int64_t*>(seg + DONE_OFFSET), n - 2, budget, err, 1);
  uint4* dst = reinterpret_cast<uint4*>(seg + HEADER + ((n & 1) * WORLD + rank) * slot_bytes);
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (int64_t)gridDim.x * blockDim.x)
    { uint4 t = x[i]; u32x4 w = {t.x, t.y, t.z, t.w}; __builtin_nontemporal_store(w, reinterpret_cast<u32x4*>(dst + i)); }
  __threadfence_system();
}

__global__ void k2_ready(uint8_t* seg, int rank, int64_t* seq) {
  const int64_t n = seq[0] + 1;
  seq[0] = n;
  __threadfence_system();
  store_rel(reinterpret_cast<int64_t*>(seg) + 8 * rank, n);
}

__device__ __forceinline__ float bf2f(uint16_t v) { return __uint_as_float(((uint32_t)v) << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

template <bool BF16>
__global__ void k3_sum(const uint4* __restrict__ x, uint4* __restrict__ out, int64_t n16, const uint8_t* seg,
                       int64_t slot_bytes, int rank, const int64_t* seq, int64_t budget, int* err) {
  const int64_t n = seq[0];
  block_wait(reinterpret_cast<const int64_t*>(seg), n, budget, err, 2);
  const uint4* src[WORLD];
  for (int j = 0; j < WORLD; ++j)
    src[j] = (j == rank) ? x : reinterpret_cast<const uint4*>(seg + HEADER + ((n & 1) * WORLD + j) * slot_bytes);
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (int64_t)gridDim.x * blockDim.x) {
    uint4 v[WORLD];
#pragma unroll
    for (int j = 0; j < WORLD; ++j) { if (j == rank) v[j] = src[j][i]; else { u32x4 w = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(src[j] + i)); v[j] = make_uint4(w.x, w.y, w.z, w.w); } }
    uint32_t a[WORLD][4];
#pragma unroll
    for (int j = 0; j < WORLD; ++j) { a[j][0] = v[j].x; a[j][1] = v[j].y; a[j][2] = v[j].z; a[j][3] = v[j].w; }
    uint32_t r[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      if (BF16) {
        uint32_t lo = 0, hi = 0;
        {
          float s = bf2f(a[0][e] & 0xffff);
          for (int j = 1; j < WORLD; ++j) s = bf2f(f2bf(s + bf2f(a[j][e] & 0xffff)));
          lo = f2bf(s);
        }
        {
          float s = bf2f(a[0][e] >> 16);
          for (int j = 1; j < WORLD; ++j) s = bf2f(f2bf(s + bf2f(a[j][e] >> 16)));
          hi = f2bf(s);
        }
        r[e] = lo | (hi << 16);
      } else {
        float s = __uint_as_float(a[0][e]);
        for (int j = 1; j < WORLD; ++j) s = __fadd_rn(s, __uint_as_float(a[j][e]));
        r[e] = __float_as_uint(s);
      }
    }
    out[i] = make_uint4(r[0], r[1], r[2], r[3]);
  }
}

__global__ void k4_done(uint8_t* seg, int rank, const int64_t* seq) {
  __threadfence_system();
  store_rel(reinterpret_cast<int64_t*>(seg + DONE_OFFSET) + 8 * rank, seq[0]);
}

// value: contiguous fp32/bf16 CUDA tensor, numel*elsize multiple of 16 and <= slot_bytes. seg_dev: device pointer of the
// registered segment. seq: int64[1] CUDA, err: int32[1] CUDA. Returns the ordered sum (new tensor, same shape/dtype).
torch::Tensor reduce(torch::Tensor value, int64_t seg_dev, int64_t slot_bytes, int64_t rank, torch::Tensor seq,
                     torch::Tensor err, int64_t budget, int64_t blocks) {
  TORCH_CHECK(value.is_cuda() && value.is_contiguous(), "value must be contiguous CUDA");
  TORCH_CHECK(value.scalar_type() == at::kFloat || value.scalar_type() == at::kBFloat16, "fp32 or bf16");
  const int64_t nbytes = value.numel() * value.element_size();
  TORCH_CHECK(nbytes % 16 == 0 && nbytes <= slot_bytes, "size must be a multiple of 16 bytes and fit the slot");
  TORCH_CHECK(rank >= 0 && rank < WORLD, "rank");
  c10::cuda::CUDAGuard guard(value.device());
  auto out = torch::empty_like(value);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t n16 = nbytes / 16;
  uint8_t* seg = reinterpret_cast<uint8_t*>(seg_dev);
  const int g = (int)std::max<int64_t>(1, std::min<int64_t>(blocks, (n16 + THREADS - 1) / THREADS));
  auto xs = reinterpret_cast<const uint4*>(value.data_ptr());
  auto* sq = seq.data_ptr<int64_t>();
  auto* er = err.data_ptr<int>();
  hipLaunchKernelGGL(k1_publish_data, dim3(g), dim3(THREADS), 0, stream, xs, n16, seg, slot_bytes, (int)rank, sq, budget, er);
  hipLaunchKernelGGL(k2_ready, dim3(1), dim3(1), 0, stream, seg, (int)rank, sq);
  if (value.scalar_type() == at::kBFloat16)
    hipLaunchKernelGGL(k3_sum<true>, dim3(g), dim3(THREADS), 0, stream, xs, reinterpret_cast<uint4*>(out.data_ptr()), n16,
                       seg, slot_bytes, (int)rank, sq, budget, er);
  else
    hipLaunchKernelGGL(k3_sum<false>, dim3(g), dim3(THREADS), 0, stream, xs, reinterpret_cast<uint4*>(out.data_ptr()), n16,
                       seg, slot_bytes, (int)rank, sq, budget, er);
  hipLaunchKernelGGL(k4_done, dim3(1), dim3(1), 0, stream, seg, (int)rank, sq);
  TORCH_CHECK(hipGetLastError() == hipSuccess, "kp_gred launch failed");
  return out;
}

// Register host memory [addr, addr+size) (already mmapped) as mapped pinned memory; return its device pointer.
int64_t register_host(int64_t addr, int64_t size) {
  void* p = reinterpret_cast<void*>(addr);
  hipError_t rc = hipHostRegister(p, (size_t)size, hipHostRegisterMapped | hipHostRegisterPortable);
  TORCH_CHECK(rc == hipSuccess || rc == hipErrorHostMemoryAlreadyRegistered, "hipHostRegister failed: ", hipGetErrorString(rc));
  void* dev = nullptr;
  rc = hipHostGetDevicePointer(&dev, p, 0);
  TORCH_CHECK(rc == hipSuccess, "hipHostGetDevicePointer failed: ", hipGetErrorString(rc));
  return reinterpret_cast<int64_t>(dev);
}

#ifdef KP_DIRECT_GATHER_BUILD
template <bool BF16>
__device__ __forceinline__ uint32_t gather_word(uint32_t bits) {
  // Match the established zero-padded FP32 reduce, including signed zero.
  if constexpr (BF16) {
    const uint32_t lo = f2bf(__fadd_rn(bf2f(bits & 0xffffu), 0.0f));
    const uint32_t hi = f2bf(__fadd_rn(bf2f(bits >> 16), 0.0f));
    return lo | (hi << 16);
  } else {
    return __float_as_uint(__fadd_rn(__uint_as_float(bits), 0.0f));
  }
}

template <bool BF16>
__global__ void k3_gather(const uint4* local, uint4* output, int64_t n16, int64_t inner16,
                          const uint8_t* seg, int64_t slot_bytes, int rank,
                          const int64_t* seq, int64_t budget, int* err) {
  const int64_t n = seq[0];
  block_wait(reinterpret_cast<const int64_t*>(seg), n, budget, err, 2);
  for (int64_t dst = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       dst < WORLD * n16; dst += (int64_t)gridDim.x * blockDim.x) {
    const int64_t chunk = dst / inner16;
    const int source_rank = chunk % WORLD;
    const int64_t src = (chunk / WORLD) * inner16 + dst % inner16;
    uint4 bits;
    if (source_rank == rank) {
      bits = local[src];
    } else {
      const auto* slot = reinterpret_cast<const u32x4*>(
          seg + HEADER + ((n & 1) * WORLD + source_rank) * slot_bytes);
      const u32x4 load = __builtin_nontemporal_load(slot + src);
      bits = make_uint4(load.x, load.y, load.z, load.w);
    }
    output[dst] = make_uint4(gather_word<BF16>(bits.x), gather_word<BF16>(bits.y),
                             gather_word<BF16>(bits.z), gather_word<BF16>(bits.w));
  }
}

torch::Tensor gather(torch::Tensor input, int64_t dim, int64_t seg_dev, int64_t slot_bytes,
                     int64_t rank, torch::Tensor seq, torch::Tensor err, int64_t budget, int64_t blocks) {
  TORCH_CHECK(input.is_cuda() && input.is_contiguous(), "input must be contiguous CUDA");
  TORCH_CHECK(input.scalar_type() == at::kFloat || input.scalar_type() == at::kBFloat16, "FP32 or BF16");
  TORCH_CHECK(dim >= 0 && dim < input.dim() && rank >= 0 && rank < WORLD, "invalid dimension or rank");
  const int64_t nbytes = input.numel() * input.element_size();
  TORCH_CHECK(nbytes > 0 && nbytes <= slot_bytes && slot_bytes % 16 == 0, "input must fit an aligned slot");
  int64_t inner_bytes = input.element_size();
  for (int64_t d = dim; d < input.dim(); ++d) {
    inner_bytes *= input.size(d);
  }
  TORCH_CHECK(inner_bytes % 16 == 0 && (uintptr_t)input.data_ptr() % 16 == 0, "unaligned input or gather chunk");
  c10::cuda::CUDAGuard guard(input.device());
  auto shape = input.sizes().vec();
  shape[dim] *= WORLD;
  auto out = torch::empty(shape, input.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto* seg = reinterpret_cast<uint8_t*>(seg_dev);
  auto* local = reinterpret_cast<const uint4*>(input.data_ptr());
  auto* output = reinterpret_cast<uint4*>(out.data_ptr());
  auto* sq = seq.data_ptr<int64_t>();
  auto* er = err.data_ptr<int>();
  const int64_t n16 = nbytes / 16;
  const int publish_grid = std::max<int64_t>(1, std::min<int64_t>(blocks, (n16 + THREADS - 1) / THREADS));
  const int gather_grid = std::max<int64_t>(1, std::min<int64_t>(blocks, (WORLD * n16 + THREADS - 1) / THREADS));
  hipLaunchKernelGGL(k1_publish_data, dim3(publish_grid), dim3(THREADS), 0, stream,
                     local, n16, seg, slot_bytes, (int)rank, sq, budget, er);
  hipLaunchKernelGGL(k2_ready, dim3(1), dim3(1), 0, stream, seg, (int)rank, sq);
  if (input.scalar_type() == at::kBFloat16) {
    hipLaunchKernelGGL(k3_gather<true>, dim3(gather_grid), dim3(THREADS), 0, stream,
                       local, output, n16, inner_bytes / 16, seg, slot_bytes, (int)rank, sq, budget, er);
  } else {
    hipLaunchKernelGGL(k3_gather<false>, dim3(gather_grid), dim3(THREADS), 0, stream,
                       local, output, n16, inner_bytes / 16, seg, slot_bytes, (int)rank, sq, budget, er);
  }
  hipLaunchKernelGGL(k4_done, dim3(1), dim3(1), 0, stream, seg, (int)rank, sq);
  TORCH_CHECK(hipGetLastError() == hipSuccess, "kp_gather launch failed");
  return out;
}
#endif
}  // namespace kp_gred

#ifdef KP_DIRECT_GATHER_BUILD
TORCH_LIBRARY(kp_gather, m) {
  m.def("gather(Tensor input, int dim, int seg_dev, int slot_bytes, int rank, Tensor(a!) seq, Tensor(b!) err, int budget, int blocks) -> Tensor");
}
TORCH_LIBRARY_IMPL(kp_gather, CUDA, m) { m.impl("gather", &kp_gred::gather); }
#else
TORCH_LIBRARY(kp_gred, m) {
  m.def("reduce(Tensor value, int seg_dev, int slot_bytes, int rank, Tensor(a!) seq, Tensor(b!) err, int budget, int blocks) -> Tensor");
  m.def("register_host(int addr, int size) -> int", &kp_gred::register_host);
}
TORCH_LIBRARY_IMPL(kp_gred, CUDA, m) { m.impl("reduce", &kp_gred::reduce); }
#endif
