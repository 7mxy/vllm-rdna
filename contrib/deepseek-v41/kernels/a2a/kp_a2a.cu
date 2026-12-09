// GPU-only all-to-all through one shared, host-registered (pinned, mapped) memory segment.
// P2P-free, graph-safe (no host involvement or host-visible args per call), bitwise-exact (pure data movement, no math).
// Mirrors kp_gred's barrier/segment design; the only difference is K3 GATHERS instead of SUMS.
//
// All-to-all semantics (WORLD=4): input on rank r is WORLD equal chunks [c0 c1 c2 c3]; rank r sends chunk j to rank j.
// After the call, output on rank r is [ rank0.c_r | rank1.c_r | rank2.c_r | rank3.c_r ] — output chunk j = peer j's chunk r.
//
// Segment layout (same pages mapped by all 4 processes):
//   [0, 4096)  header: int64 ready[j] at byte 64*j, int64 done[j] at byte 1024 + 64*j
//   [4096, ..) 2 slot sets x 4 ranks x slot_bytes   (each rank publishes its FULL input to its slot)
// Per process: int64 seq[1] (CUDA), int32 err[1] (CUDA).
//
// Call n (= seq+1) on rank r, input x [numel] (numel % WORLD == 0), output out [numel]:
//   K1: wait done[j] >= n-2 for all j (slot set n%2 free), store x to slot[n%2][r]; threadfence_system.
//   K2: seq=n; ready[r]=n (release).
//   K3: wait ready[j] >= n for all j (acquire), then for output chunk j, local off o:
//         out[j*chunk16 + o] = (j==r? x : slot[n%2][j])[r*chunk16 + o]   (gather peer j's chunk destined for r).
//   K4: done[r]=n (release).
// Spins are clock-budget bounded; a timeout sets err and returns without hanging the GPU.
#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace kp_a2a {
constexpr int WORLD = 4;
constexpr int64_t HEADER = 4096;
constexpr int64_t DONE_OFFSET = 1024;
constexpr int THREADS = 256;
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int64_t load_acq(const int64_t* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void store_rel(int64_t* p, int64_t v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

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

// Gather: output chunk j (j = output index / chunk16) comes from peer j's slot at this rank's chunk offset.
__global__ void k3_gather(const uint4* __restrict__ x, uint4* __restrict__ out, int64_t n16, int64_t chunk16,
                          const uint8_t* seg, int64_t slot_bytes, int rank, const int64_t* seq, int64_t budget, int* err) {
  const int64_t n = seq[0];
  block_wait(reinterpret_cast<const int64_t*>(seg), n, budget, err, 2);
  const uint4* slot[WORLD];
  for (int j = 0; j < WORLD; ++j)
    slot[j] = reinterpret_cast<const uint4*>(seg + HEADER + ((n & 1) * WORLD + j) * slot_bytes);
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t j = i / chunk16;            // which output chunk == which peer
    const int64_t o = i - j * chunk16;        // offset within the chunk
    const int64_t srcidx = (int64_t)rank * chunk16 + o;  // peer j's chunk destined for me
    if (j == rank) {
      out[i] = x[srcidx];                     // my own chunk-for-me: read local input
    } else {
      u32x4 w = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(slot[j] + srcidx));
      out[i] = make_uint4(w.x, w.y, w.z, w.w);
    }
  }
}

__global__ void k4_done(uint8_t* seg, int rank, const int64_t* seq) {
  __threadfence_system();
  store_rel(reinterpret_cast<int64_t*>(seg + DONE_OFFSET) + 8 * rank, seq[0]);
}

// value: contiguous CUDA tensor, numel % (WORLD*4) == 0 (16-byte chunks), nbytes <= slot_bytes. Any dtype (data moved as bits).
torch::Tensor all_to_all(torch::Tensor value, int64_t seg_dev, int64_t slot_bytes, int64_t rank, torch::Tensor seq,
                         torch::Tensor err, int64_t budget, int64_t blocks) {
  TORCH_CHECK(value.is_cuda() && value.is_contiguous(), "value must be contiguous CUDA");
  const int64_t nbytes = value.numel() * value.element_size();
  TORCH_CHECK(nbytes % (16 * WORLD) == 0 && nbytes <= slot_bytes, "size must be a multiple of 16*WORLD bytes and fit the slot");
  TORCH_CHECK(rank >= 0 && rank < WORLD, "rank");
  c10::cuda::CUDAGuard guard(value.device());
  auto out = torch::empty_like(value);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t n16 = nbytes / 16;
  const int64_t chunk16 = n16 / WORLD;
  uint8_t* seg = reinterpret_cast<uint8_t*>(seg_dev);
  const int g = (int)std::max<int64_t>(1, std::min<int64_t>(blocks, (n16 + THREADS - 1) / THREADS));
  auto xs = reinterpret_cast<const uint4*>(value.data_ptr());
  auto* sq = seq.data_ptr<int64_t>();
  auto* er = err.data_ptr<int>();
  hipLaunchKernelGGL(k1_publish_data, dim3(g), dim3(THREADS), 0, stream, xs, n16, seg, slot_bytes, (int)rank, sq, budget, er);
  hipLaunchKernelGGL(k2_ready, dim3(1), dim3(1), 0, stream, seg, (int)rank, sq);
  hipLaunchKernelGGL(k3_gather, dim3(g), dim3(THREADS), 0, stream, xs, reinterpret_cast<uint4*>(out.data_ptr()), n16, chunk16,
                     seg, slot_bytes, (int)rank, sq, budget, er);
  hipLaunchKernelGGL(k4_done, dim3(1), dim3(1), 0, stream, seg, (int)rank, sq);
  TORCH_CHECK(hipGetLastError() == hipSuccess, "kp_a2a launch failed");
  return out;
}

int64_t register_host(int64_t addr, int64_t size) {
  void* p = reinterpret_cast<void*>(addr);
  hipError_t rc = hipHostRegister(p, (size_t)size, hipHostRegisterMapped | hipHostRegisterPortable);
  TORCH_CHECK(rc == hipSuccess || rc == hipErrorHostMemoryAlreadyRegistered, "hipHostRegister failed: ", hipGetErrorString(rc));
  void* dev = nullptr;
  rc = hipHostGetDevicePointer(&dev, p, 0);
  TORCH_CHECK(rc == hipSuccess, "hipHostGetDevicePointer failed: ", hipGetErrorString(rc));
  return reinterpret_cast<int64_t>(dev);
}
}  // namespace kp_a2a

TORCH_LIBRARY(kp_a2a, m) {
  m.def("all_to_all(Tensor value, int seg_dev, int slot_bytes, int rank, Tensor(a!) seq, Tensor(b!) err, int budget, int blocks) -> Tensor");
  m.def("register_host(int addr, int size) -> int", &kp_a2a::register_host);
}
TORCH_LIBRARY_IMPL(kp_a2a, CUDA, m) { m.impl("all_to_all", &kp_a2a::all_to_all); }
