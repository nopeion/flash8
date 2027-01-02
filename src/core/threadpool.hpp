#pragma once
// Lightweight fixed-size thread pool with spin-then-sleep wakeups for
// sub-microsecond MoE expert GEMV dispatch across physical CPU cores.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <immintrin.h>
#endif

namespace f8 {

class ThreadPool {
public:
    explicit ThreadPool(uint32_t n_threads = 8)
        : n_threads_(n_threads < 1 ? 1 : n_threads) {
        workers_.reserve(n_threads_ - 1);
        for (uint32_t i = 1; i < n_threads_; i++) {
            workers_.emplace_back([this, i] { worker_loop(i); });
        }
    }

    ~ThreadPool() {
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    uint32_t size() const { return n_threads_; }

    // Execute fn(tid, n_threads) on all n_threads_ (including caller as tid=0).
    template <typename Fn>
    void parallel_for_threads(Fn&& fn) {
        if (n_threads_ <= 1) {
            fn(0u, 1u);
            return;
        }
        auto thunk = [](void* ctx, uint32_t tid, uint32_t n) {
            (*static_cast<Fn*>(ctx))(tid, n);
        };
        const uint32_t need = n_threads_ - 1;
        struct WaitGuard {
            std::atomic<uint32_t>& done;
            uint32_t need;
            ~WaitGuard() {
                while (done.load(std::memory_order_acquire) < need) {
                    cpu_pause();
                }
            }
        } wait_guard{done_count_, need};

        task_ctx_ = &fn;
        task_fn_ = thunk;
        done_count_.store(0, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);

        fn(0u, n_threads_);
    }

    // Split [0, total) across threads and invoke fn(begin, end).
    template <typename Fn>
    void parallel_range(uint32_t total, Fn&& fn) {
        if (total == 0) return;
        if (n_threads_ <= 1 || total < 4) {
            fn(0u, total);
            return;
        }
        parallel_for_threads([&](uint32_t tid, uint32_t nt) {
            const uint32_t chunk = (total + nt - 1) / nt;
            const uint32_t b = tid * chunk;
            if (b >= total) return;
            const uint32_t e = (b + chunk < total) ? (b + chunk) : total;
            fn(b, e);
        });
    }

    // Dynamic work-stealing over [0, total) in chunks of `grain`, invoking fn(begin, end).
    template <typename Fn>
    void parallel_for_dynamic(uint32_t total, uint32_t grain, Fn&& fn) {
        if (total == 0) return;
        if (grain == 0) grain = 1;
        if (n_threads_ <= 1 || total <= grain) {
            fn(0u, total);
            return;
        }
        struct alignas(64) AlignedCounter {
            std::atomic<uint32_t> val{0};
        };
        AlignedCounter next_idx;
        parallel_for_threads([&](uint32_t /*tid*/, uint32_t /*nt*/) {
            while (true) {
                const uint32_t b = next_idx.val.fetch_add(grain, std::memory_order_relaxed);
                if (b >= total) break;
                const uint32_t e = (b + grain < total) ? (b + grain) : total;
                fn(b, e);
            }
        });
    }

private:
    static inline void cpu_pause() {
#if defined(_MSC_VER)
        _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }

    void worker_loop(uint32_t tid) {
        uint64_t seen = 0;
        while (true) {
            uint64_t cur = epoch_.load(std::memory_order_acquire);
            uint32_t spins = 0;
            while (cur == seen) {
#ifdef _WIN32
                constexpr uint32_t kSpinLimit = 250000;
                constexpr uint32_t kYieldLimit = 300000;
#else
                constexpr uint32_t kSpinLimit = 30000;
                constexpr uint32_t kYieldLimit = 45000;
#endif
                if (spins < kSpinLimit) {
                    cpu_pause();
                    spins++;
                } else if (spins < kYieldLimit) {
                    std::this_thread::yield();
                    spins++;
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                cur = epoch_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = cur;
            task_fn_(task_ctx_, tid, n_threads_);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    uint32_t n_threads_;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<uint32_t> done_count_{0};
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) void (*task_fn_)(void*, uint32_t, uint32_t) = nullptr;
    void* task_ctx_ = nullptr;
};

}  // namespace f8
