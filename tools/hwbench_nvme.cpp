// hwbench_nvme <file> [n_reads] — random 4 KiB reads from an existing file,
// unbuffered (FILE_FLAG_NO_BUFFERING), at queue depths 1 / 4 / 16 threads.
// Models the SSD tier (engram rows, cold experts) on the real drive.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

static uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static int run_depth(const char* path, uint64_t n_blocks, int nthreads,
                     uint64_t reads_per_thread, uint64_t seed) {
    // static_cast keeps this an object definition: `T x(size_t(n));` parses as
    // a function declaration (most vexing parse).
    std::vector<std::vector<uint64_t>> offsets(static_cast<size_t>(nthreads));
    for (int t = 0; t < nthreads; t++)
        for (uint64_t i = 0; i < reads_per_thread; i++)
            offsets[size_t(t)].push_back(splitmix64(seed) % n_blocks);

    const auto t0 = Clock::now();
    std::vector<std::thread> threads;
    std::vector<uint64_t> sink(size_t(nthreads), 0);
    for (int t = 0; t < nthreads; t++) {
        threads.emplace_back([&, t] {
#ifdef _WIN32
            HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                                   OPEN_EXISTING,
                                   FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS,
                                   nullptr);
            if (h == INVALID_HANDLE_VALUE) return;
            // Overlapped handles let each thread issue its own reads independently.
            HANDLE ho = ReOpenFile(h, GENERIC_READ, FILE_SHARE_READ,
                                   FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS |
                                       FILE_FLAG_OVERLAPPED);
            if (ho != INVALID_HANDLE_VALUE) {
                CloseHandle(h);
                h = ho;
            }
            uint8_t* buf = static_cast<uint8_t*>(_aligned_malloc(4096, 4096));
            uint64_t acc = 0;
            for (uint64_t blk : offsets[size_t(t)]) {
                OVERLAPPED ov = {};
                ov.Offset = DWORD(blk * 4096ull);
                ov.OffsetHigh = DWORD((blk * 4096ull) >> 32);
                DWORD got = 0;
                if (ReadFile(h, buf, 4096, &got, &ov) ||
                    GetOverlappedResult(h, &ov, &got, TRUE)) {
                    // touch one line per 64 B so the read is not optimised away
                    for (int i = 0; i < 4096; i += 64) acc += buf[i];
                }
            }
            _aligned_free(buf);
            CloseHandle(h);
            sink[size_t(t)] = acc;
#else
            const int fd = open(path, O_RDONLY);
            if (fd < 0) return;
            uint8_t* buf = static_cast<uint8_t*>(std::aligned_alloc(4096, 4096));
            if (!buf) {
                close(fd);
                return;
            }
            uint64_t acc = 0;
            for (uint64_t blk : offsets[size_t(t)]) {
                const ssize_t got = pread(fd, buf, 4096, static_cast<off_t>(blk * 4096ull));
                if (got == 4096) {
                    for (int i = 0; i < 4096; i += 64) acc += buf[i];
                }
            }
            std::free(buf);
            close(fd);
            sink[size_t(t)] = acc;
#endif
        });
    }
    for (auto& th : threads) th.join();
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    const uint64_t total = uint64_t(nthreads) * reads_per_thread;
    printf("%-28s %10.0f IOPS %8.1f MB/s %8.1f us/read\n",
           (std::string("random 4K, ") + std::to_string(nthreads) + " thread(s)").c_str(),
           double(total) / sec, double(total) * 4096 / sec / 1e6,
           sec * 1e6 / double(total));
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: hwbench_nvme <file> [reads_per_thread=%d]\n", 20000);
        return 1;
    }
    const uint64_t reads = argc > 2 ? strtoull(argv[2], nullptr, 10) : 20000;
    uint64_t fsize = 0;
#ifdef _WIN32
    HANDLE h = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "cannot open %s (error %lu)\n", argv[1], GetLastError());
        return 1;
    }
    LARGE_INTEGER size;
    GetFileSizeEx(h, &size);
    CloseHandle(h);
    fsize = static_cast<uint64_t>(size.QuadPart);
#else
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "cannot open %s (errno %d)\n", argv[1], errno);
        return 1;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        fprintf(stderr, "fstat failed for %s (errno %d)\n", argv[1], errno);
        close(fd);
        return 1;
    }
    close(fd);
    fsize = static_cast<uint64_t>(st.st_size);
#endif
    const uint64_t n_blocks = fsize / 4096;
    printf("file: %s (%.2f GB, %llu blocks of 4K)\n", argv[1],
           double(fsize) / 1e9, (unsigned long long)n_blocks);
    run_depth(argv[1], n_blocks, 1, reads, 12345);
    run_depth(argv[1], n_blocks, 4, reads, 12345);
    run_depth(argv[1], n_blocks, 16, reads, 12345);
    return 0;
}
