#pragma once
// Shared logging/error/timing utilities for flash8.

#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace f8 {

// Fatal engine error: bad file, unsupported arch, corrupt weights, ...
struct Error : std::runtime_error {
    explicit Error(const std::string& msg) : std::runtime_error(msg) {}
};

#define F8_CHECK(cond, msg)                       \
    do {                                          \
        if (!(cond)) {                            \
            throw f8::Error(std::string(msg) +    \
                " (" #cond " failed)");           \
        }                                         \
    } while (0)

enum class LogLevel : int { Debug = 0, Info, Warn, Error };

inline LogLevel g_log_level = LogLevel::Info;

inline void log(LogLevel lvl, const char* fmt, ...) {
    if (lvl < g_log_level) return;
    static const char* tags[] = {"D", "I", "W", "E"};
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "[%s] ", tags[int(lvl)]);
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    va_end(args);
}

inline void logd(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "[D] ");
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    va_end(args);
}

// variadic forwarding helpers
#define F8_LOG_I(...) f8::log(f8::LogLevel::Info, __VA_ARGS__)
#define F8_LOG_W(...) f8::log(f8::LogLevel::Warn, __VA_ARGS__)
#define F8_LOG_E(...) f8::log(f8::LogLevel::Error, __VA_ARGS__)
#define F8_LOG_D(...) f8::log(f8::LogLevel::Debug, __VA_ARGS__)

// Simple wall-clock timer for benchmarks.
struct Timer {
    std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
    double ms() const {
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    void reset() { t0 = std::chrono::steady_clock::now(); }
};

}  // namespace f8
