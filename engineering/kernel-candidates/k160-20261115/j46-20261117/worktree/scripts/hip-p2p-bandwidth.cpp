#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t err__ = (call); \
    if (err__ != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err__)); \
        std::exit(2); \
    } \
} while (0)

static double copy_gib_per_s(int src, int dst, size_t bytes, int repeat) {
    HIP_CHECK(hipSetDevice(src));
    void * src_buf = nullptr;
    HIP_CHECK(hipMalloc(&src_buf, bytes));
    HIP_CHECK(hipMemset(src_buf, 0xa5, bytes));

    HIP_CHECK(hipSetDevice(dst));
    void * dst_buf = nullptr;
    HIP_CHECK(hipMalloc(&dst_buf, bytes));
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    for (int i = 0; i < 2; ++i) {
        HIP_CHECK(hipMemcpyPeerAsync(dst_buf, dst, src_buf, src, bytes, stream));
    }
    HIP_CHECK(hipStreamSynchronize(stream));

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i) {
        HIP_CHECK(hipMemcpyPeerAsync(dst_buf, dst, src_buf, src, bytes, stream));
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    const auto t1 = std::chrono::steady_clock::now();

    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const double gib = (double(bytes) * double(repeat)) / (1024.0 * 1024.0 * 1024.0);

    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipSetDevice(dst));
    HIP_CHECK(hipFree(dst_buf));
    HIP_CHECK(hipSetDevice(src));
    HIP_CHECK(hipFree(src_buf));

    return gib / sec;
}

int main(int argc, char ** argv) {
    const size_t mib = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 256;
    const int repeat = argc > 2 ? std::atoi(argv[2]) : 16;
    const size_t bytes = mib * 1024ull * 1024ull;

    int ndev = 0;
    HIP_CHECK(hipGetDeviceCount(&ndev));
    std::printf("devices=%d copy_size_mib=%zu repeat=%d\n", ndev, mib, repeat);
    std::printf("| src | dst | can_access | GiB/s |\n");
    std::printf("| ---: | ---: | ---: | ---: |\n");

    for (int src = 0; src < ndev; ++src) {
        for (int dst = 0; dst < ndev; ++dst) {
            if (src == dst) {
                continue;
            }

            int can = 0;
            HIP_CHECK(hipDeviceCanAccessPeer(&can, dst, src));
            if (can) {
                HIP_CHECK(hipSetDevice(dst));
                const hipError_t peer_err = hipDeviceEnablePeerAccess(src, 0);
                if (peer_err != hipSuccess && peer_err != hipErrorPeerAccessAlreadyEnabled) {
                    std::fprintf(stderr, "peer enable dst=%d src=%d: %s\n", dst, src, hipGetErrorString(peer_err));
                }
                (void) hipGetLastError();
            }

            double bw = 0.0;
            if (can) {
                bw = copy_gib_per_s(src, dst, bytes, repeat);
            }
            std::printf("| %d | %d | %d | %.2f |\n", src, dst, can, bw);
        }
    }

    return 0;
}
