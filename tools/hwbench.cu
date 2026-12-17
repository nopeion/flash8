// hwbench [vram|pcie|ram|all] [hold_seconds] — microbenchmarks that drive the
// engine's memory design: VRAM read bandwidth, PCIe host<->device throughput
// (pinned vs pageable) and system-RAM read bandwidth. GB/s means 1e9 bytes.
// The optional hold keeps the best VRAM kernel busy for N seconds to expose
// power/thermal throttling (sustained vs peak).
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

#define CUDA_OK(expr)                                                          \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n",                        \
                    cudaGetErrorString(err_), __FILE__, __LINE__);             \
            return 1;                                                          \
        }                                                                      \
    } while (0)

// Grid-stride read of the whole buffer. ILP independent loads per iteration
// raise the number of bytes in flight per thread; STREAMING uses ldcs so the
// data is not retained in L1. The conditional store depends on every loaded
// value, so the loads cannot be elided, yet real buffers never trigger the
// store and add no write traffic.
template <int ILP, bool STREAMING>
__global__ void read_kernel(const uint4* __restrict__ p, size_t n4, float* out) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    for (; i + size_t(ILP - 1) * stride < n4; i += size_t(ILP) * stride) {
        uint4 v[ILP];
#pragma unroll
        for (int k = 0; k < ILP; k++)
            v[k] = STREAMING ? __ldcs(p + i + size_t(k) * stride)
                             : p[i + size_t(k) * stride];
#pragma unroll
        for (int k = 0; k < ILP; k++) {
            acc.x ^= v[k].x;
            acc.y ^= v[k].y;
            acc.z ^= v[k].z;
            acc.w ^= v[k].w;
        }
    }
    for (; i < n4; i += stride) {
        const uint4 v = p[i];
        acc.x ^= v.x;
        acc.y ^= v.y;
        acc.z ^= v.z;
        acc.w ^= v.w;
    }
    if (acc.x == 0x12345678u && acc.y == 0x9abcdef0u && acc.z == 0u && acc.w == 0u)
        *out = 1.f;
}

static void vram_launch(const uint4* d, size_t bytes, float* dout, int blocks_per_sm,
                        int sm, int ilp, bool streaming) {
    const dim3 block(256), grid(unsigned(sm * blocks_per_sm));
    const size_t n4 = bytes / sizeof(uint4);
#define LAUNCH(ILP)                                                           \
    if (streaming) read_kernel<ILP, true><<<grid, block>>>(d, n4, dout);      \
    else read_kernel<ILP, false><<<grid, block>>>(d, n4, dout)
    switch (ilp) {
        case 1: LAUNCH(1); break;
        case 2: LAUNCH(2); break;
        case 4: LAUNCH(4); break;
        default: LAUNCH(8); break;
    }
#undef LAUNCH
}

static double vram_read_gbs(const uint4* d, size_t bytes, float* dout, int blocks_per_sm,
                            int sm, int ilp, bool streaming) {
    vram_launch(d, bytes, dout, blocks_per_sm, sm, ilp, streaming);
    CUDA_OK(cudaDeviceSynchronize());
    double best = 0.0;
    for (int r = 0; r < 5; r++) {
        const auto t0 = Clock::now();
        vram_launch(d, bytes, dout, blocks_per_sm, sm, ilp, streaming);
        CUDA_OK(cudaDeviceSynchronize());
        best = std::max(best, double(bytes) / (ms_since(t0) * 1e-3) / 1e9);
    }
    return best;
}

static int bench_vram(int hold_seconds) {
    const size_t bytes = size_t(1) << 30;
    uint4* d = nullptr;
    CUDA_OK(cudaMalloc(&d, bytes));
    CUDA_OK(cudaMemset(d, 1, bytes));
    float* dout = nullptr;
    CUDA_OK(cudaMalloc(&dout, sizeof(float)));
    int sm = 0;
    CUDA_OK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));

    double best = 0.0;
    int best_bps = 0, best_ilp = 0;
    bool best_streaming = false;
    for (int bps : {4, 8, 16}) {
        for (bool streaming : {false, true}) {
            for (int ilp : {1, 2, 4, 8}) {
                const double gbs =
                    vram_read_gbs(d, bytes, dout, bps, sm, ilp, streaming);
                printf("VRAM read  %2d blk/SM  %d loads/iter  %s  %8.1f GB/s\n", bps,
                       ilp, streaming ? "ldcs" : "ld  ", gbs);
                if (gbs > best) {
                    best = gbs;
                    best_bps = bps;
                    best_ilp = ilp;
                    best_streaming = streaming;
                }
            }
        }
    }
    printf("%-34s %8.1f GB/s  (%d blk/SM, %d loads/iter, %s)\n", "VRAM read, peak",
           best, best_bps, best_ilp, best_streaming ? "ldcs" : "ld");
    if (hold_seconds > 0) {
        // Per-pass timing separates the hardware's steady state from passes
        // slowed by other GPU users (display, desktop compositing).
        const auto t0 = Clock::now();
        std::vector<double> pass_ms;
        while (ms_since(t0) < double(hold_seconds) * 1e3) {
            const auto p0 = Clock::now();
            vram_launch(d, bytes, dout, best_bps, sm, best_ilp, best_streaming);
            CUDA_OK(cudaDeviceSynchronize());
            pass_ms.push_back(ms_since(p0));
        }
        const double sec = ms_since(t0) * 1e-3;
        std::sort(pass_ms.begin(), pass_ms.end());
        const auto to_gbs = [&](double ms) { return double(bytes) / (ms * 1e-3) / 1e9; };
        printf("%-34s %8.1f GB/s  (over %.1f s, %zu passes)\n", "VRAM read, sustained",
               double(pass_ms.size()) * bytes / sec / 1e9, sec, pass_ms.size());
        printf("%-34s %8.1f GB/s  (%.2f ms)\n", "  fastest pass", to_gbs(pass_ms.front()),
               pass_ms.front());
        printf("%-34s %8.1f GB/s  (%.2f ms)\n", "  median pass",
               to_gbs(pass_ms[pass_ms.size() / 2]), pass_ms[pass_ms.size() / 2]);
        printf("%-34s %8.1f GB/s  (%.2f ms)\n", "  90th-percentile pass",
               to_gbs(pass_ms[pass_ms.size() * 9 / 10]), pass_ms[pass_ms.size() * 9 / 10]);
        printf("%-34s %8.1f GB/s  (%.2f ms)\n", "  slowest pass",
               to_gbs(pass_ms.back()), pass_ms.back());
    }
    cudaFree(dout);
    cudaFree(d);
    return 0;
}

static int bench_pcie() {
    const size_t bytes = size_t(256) << 20;
    void* d = nullptr;
    CUDA_OK(cudaMalloc(&d, bytes));
    void* pinned = nullptr;
    CUDA_OK(cudaMallocHost(&pinned, bytes));
    memset(pinned, 1, bytes);
    std::vector<uint8_t> pageable(bytes, 1);

    auto run = [&](const char* name, void* dst, const void* src, cudaMemcpyKind kind) {
        double best = 0.0;
        for (int r = 0; r < 5; r++) {
            const auto t0 = Clock::now();
            CUDA_OK(cudaMemcpy(dst, src, bytes, kind));
            CUDA_OK(cudaDeviceSynchronize());
            best = std::max(best, double(bytes) / (ms_since(t0) * 1e-3) / 1e9);
        }
        printf("%-34s %8.1f GB/s\n", name, best);
        return 0;
    };
    int rc = 0;
    rc |= run("PCIe H2D, pinned (256 MiB)", d, pinned, cudaMemcpyHostToDevice);
    rc |= run("PCIe D2H, pinned (256 MiB)", pinned, d, cudaMemcpyDeviceToHost);
    rc |= run("PCIe H2D, pageable (256 MiB)", d, pageable.data(), cudaMemcpyHostToDevice);
    rc |= run("PCIe D2H, pageable (256 MiB)", pageable.data(), d, cudaMemcpyDeviceToHost);
    cudaFreeHost(pinned);
    cudaFree(d);
    return rc;
}

// Each thread streams its own region with a 64-byte stride, four lines per
// iteration. 2 GiB total, read twice per run.
static int bench_ram() {
    const size_t bytes = size_t(2) << 30;
    std::vector<uint64_t> buf(bytes / sizeof(uint64_t));
    for (int nthreads : {1, 2, 4, 8, 16}) {
        const size_t region = buf.size() / size_t(nthreads);
        std::vector<uint64_t> sink(size_t(nthreads), 0);
        double best = 0.0;
        for (int r = 0; r < 3; r++) {
            const auto t0 = Clock::now();
            std::vector<std::thread> threads;
            for (int t = 0; t < nthreads; t++) {
                threads.emplace_back([&, t] {
                    const uint64_t* base = buf.data() + size_t(t) * region;
                    uint64_t acc = 0;
                    for (int pass = 0; pass < 2; pass++) {
                        for (size_t i = 0; i < region; i += 32)
                            acc += base[i] + base[i + 8] + base[i + 16] + base[i + 24];
                    }
                    sink[size_t(t)] = acc;
                });
            }
            for (auto& th : threads) th.join();
            best = std::max(best, double(bytes) * 2 / (ms_since(t0) * 1e-3) / 1e9);
        }
        printf("%-34s %8.1f GB/s\n",
               (std::string("RAM read, ") + std::to_string(nthreads) + " thread(s)").c_str(),
               best);
    }
    return 0;
}

int main(int argc, char** argv) {
    const std::string section = argc > 1 ? argv[1] : "all";
    const int hold_seconds = argc > 2 ? atoi(argv[2]) : 0;
    cudaDeviceProp prop;
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s (%d SMs)\n", prop.name, prop.multiProcessorCount);
    int rc = 0;
    if (section == "vram" || section == "all") rc |= bench_vram(hold_seconds);
    if (section == "pcie" || section == "all") rc |= bench_pcie();
    if (section == "ram" || section == "all") rc |= bench_ram();
    return rc;
}
