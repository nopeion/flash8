#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <process.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#include "server/http_server.hpp"
#include "core/common.hpp"
#include "format/json.hpp"
#include "server/chat_template.hpp"
#include "server/muse_chat_template.hpp"
#include "server/sampler.hpp"
#include "server/slot_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace f8 {

namespace {

#ifdef _WIN32
using SocketFd = SOCKET;
constexpr SocketFd kInvalidSocket = INVALID_SOCKET;
constexpr int kSocketError = SOCKET_ERROR;
inline void close_socket(SocketFd s) { closesocket(s); }
inline int last_sock_error() { return WSAGetLastError(); }
inline int current_pid() { return _getpid(); }
inline void set_socket_timeout(SocketFd s, int optname, uint32_t ms) {
    DWORD v = ms;
    setsockopt(s, SOL_SOCKET, optname, reinterpret_cast<const char*>(&v), sizeof(v));
}
inline bool sock_would_block() { return WSAGetLastError() == WSAEWOULDBLOCK; }
inline bool atomic_replace_file(const std::filesystem::path& tmp_p,
                                const std::filesystem::path& dst_p) {
    return MoveFileExW(tmp_p.c_str(), dst_p.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
}
#else
using SocketFd = int;
constexpr SocketFd kInvalidSocket = -1;
constexpr int kSocketError = -1;
inline void close_socket(SocketFd s) { close(s); }
inline int last_sock_error() { return errno; }
inline int current_pid() { return static_cast<int>(getpid()); }
inline void set_socket_timeout(SocketFd s, int optname, uint32_t ms) {
    timeval tv{};
    tv.tv_sec = static_cast<time_t>(ms / 1000u);
    tv.tv_usec = static_cast<suseconds_t>((ms % 1000u) * 1000u);
    setsockopt(s, SOL_SOCKET, optname, &tv, sizeof(tv));
}
inline bool sock_would_block() { return errno == EAGAIN || errno == EWOULDBLOCK; }
inline bool atomic_replace_file(const std::filesystem::path& tmp_p,
                                const std::filesystem::path& dst_p) {
    return std::rename(tmp_p.c_str(), dst_p.c_str()) == 0;
}
#endif

bool send_all(SocketFd s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        const int n = send(s, data + sent, int(std::min<size_t>(len - sent, 65536)), 0);
#else
        const ssize_t n = send(s, data + sent, std::min<size_t>(len - sent, 65536), MSG_NOSIGNAL);
#endif
        if (n <= 0) return false;
        sent += size_t(n);
    }
    return true;
}

bool send_str(SocketFd s, const std::string& str) {
    return send_all(s, str.data(), str.size());
}

void send_json(SocketFd s, int code, const char* status, const std::string& body) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    send_str(s, hdr.str());
    send_str(s, body);
}

bool send_sse_headers(SocketFd s) {
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    return send_str(s, hdr);
}

bool send_sse_keepalive(SocketFd s) {
    static constexpr char kPing[] = ": keep-alive\n\n";
    return send_all(s, kPing, sizeof(kPing) - 1);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string authorization;
    std::string body;
};

bool const_time_eq(const std::string& a, const std::string& b) {
    const size_t max_len = std::max(a.size(), b.size());
    unsigned char diff = (a.size() != b.size()) ? 1u : 0u;
    for (size_t i = 0; i < max_len; i++) {
        const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0u;
        diff |= static_cast<unsigned char>(ca ^ cb);
    }
    return diff == 0;
}

bool bearer_auth_ok(const std::string& auth_hdr, const std::string& expected_key) {
    if (expected_key.empty()) return true;
    if (auth_hdr.size() < 7) return false;
    std::string pref = auth_hdr.substr(0, 7);
    for (char& c : pref) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    if (pref != "bearer ") return false;
    size_t b = 7;
    while (b < auth_hdr.size() && (auth_hdr[b] == ' ' || auth_hdr[b] == '\t')) b++;
    size_t e = auth_hdr.size();
    while (e > b && (auth_hdr[e - 1] == ' ' || auth_hdr[e - 1] == '\t' ||
                     auth_hdr[e - 1] == '\r' || auth_hdr[e - 1] == '\n')) e--;
    return const_time_eq(auth_hdr.substr(b, e - b), expected_key);
}

constexpr size_t kMaxHttpBodyBytes = 64u * 1024u * 1024u;

bool parse_strict_dec_size(const std::string& s, size_t& out) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t')) b++;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) e--;
    if (b == e) return false;
    uint64_t val = 0;
    for (size_t i = b; i < e; i++) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < '0' || c > '9') return false;
        const uint64_t d = uint64_t(c - '0');
        if (val > (uint64_t(kMaxHttpBodyBytes) - d) / 10u) return false;
        val = val * 10u + d;
    }
    out = static_cast<size_t>(val);
    return true;
}

bool parse_strict_hex_size(const std::string& s, size_t& out) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t')) b++;
    size_t e = s.find(';', b);
    if (e == std::string::npos) e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r')) e--;
    if (b == e) return false;
    uint64_t val = 0;
    for (size_t i = b; i < e; i++) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint64_t d = 0;
        if (c >= '0' && c <= '9') d = uint64_t(c - '0');
        else if (c >= 'a' && c <= 'f') d = 10u + uint64_t(c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10u + uint64_t(c - 'A');
        else return false;
        if (val > (uint64_t(kMaxHttpBodyBytes) - d) / 16u) return false;
        val = val * 16u + d;
    }
    out = static_cast<size_t>(val);
    return true;
}

bool req_requires_auth(const HttpRequest& req, const std::string& api_key) {
    if (api_key.empty()) return false;
    if (req.method == "OPTIONS") return false;
    if (req.method == "GET" && (req.path == "/health" || req.path == "/")) return false;
    return true;
}

bool read_http_request(SocketFd s, HttpRequest& req, const std::string& api_key, bool& auth_rejected) {
    auth_rejected = false;
    std::string buf;
    buf.reserve(4096);
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        auto n = recv(s, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, size_t(n));
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > 64 * 1024 && hdr_end == std::string::npos) return false;
    }

    std::string hdr = buf.substr(0, hdr_end);
    size_t sp1 = hdr.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdr.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdr.substr(0, sp1);
    req.path = hdr.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);

    size_t content_len = 0;
    bool has_content_len = false;
    bool is_chunked = false;
    bool expect_100 = false;
    std::istringstream iss(hdr);
    std::string line;
    std::getline(iss, line);
    while (std::getline(iss, line)) {
        std::string lower = line;
        for (char& c : lower) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
        if (lower.rfind("content-length:", 0) == 0) {
            size_t parsed_len = 0;
            if (!parse_strict_dec_size(lower.substr(15), parsed_len)) return false;
            if (has_content_len && parsed_len != content_len) return false;
            has_content_len = true;
            content_len = parsed_len;
        } else if (lower.rfind("transfer-encoding:", 0) == 0 && lower.find("chunked") != std::string::npos) {
            is_chunked = true;
        } else if (lower.rfind("expect:", 0) == 0 && lower.find("100-continue") != std::string::npos) {
            expect_100 = true;
        } else if (lower.rfind("authorization:", 0) == 0) {
            size_t b = 14;
            while (b < line.size() && (line[b] == ' ' || line[b] == '\t')) b++;
            size_t e = line.size();
            while (e > b && (line[e - 1] == '\r' || line[e - 1] == '\n' ||
                             line[e - 1] == ' ' || line[e - 1] == '\t')) e--;
            req.authorization = line.substr(b, e - b);
        }
    }

    if (has_content_len && is_chunked) return false;

    if (req_requires_auth(req, api_key) && !bearer_auth_ok(req.authorization, api_key)) {
        auth_rejected = true;
        return true;
    }

    if (expect_100) {
        if (!send_str(s, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
    }

    std::string raw_body = buf.substr(hdr_end + 4);
    if (is_chunked) {
        req.body.clear();
        size_t pos = 0;
        while (true) {
            while (raw_body.find("\r\n", pos) == std::string::npos) {
                if (raw_body.size() - pos > 1024u) return false;
                auto n = recv(s, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw_body.append(tmp, size_t(n));
            }
            size_t crlf = raw_body.find("\r\n", pos);
            size_t chunk_sz = 0;
            if (!parse_strict_hex_size(raw_body.substr(pos, crlf - pos), chunk_sz)) return false;
            pos = crlf + 2;
            if (chunk_sz == 0) break;
            if (chunk_sz > kMaxHttpBodyBytes - req.body.size()) return false;
            while (raw_body.size() - pos < chunk_sz + 2u) {
                auto n = recv(s, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw_body.append(tmp, size_t(n));
            }
            if (raw_body[pos + chunk_sz] != '\r' || raw_body[pos + chunk_sz + 1] != '\n') return false;
            req.body.append(raw_body.data() + pos, chunk_sz);
            pos += chunk_sz + 2u;
            if (pos > 65536u) {
                raw_body.erase(0, pos);
                pos = 0;
            }
        }
    } else {
        if (content_len > kMaxHttpBodyBytes) return false;
        req.body = std::move(raw_body);
        if (req.body.size() > content_len) {
            req.body.resize(content_len);
        } else {
            req.body.reserve(content_len);
            while (req.body.size() < content_len) {
                auto n = recv(s, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                req.body.append(tmp, size_t(n));
            }
            if (req.body.size() > content_len) req.body.resize(content_len);
        }
    }
    return true;
}

// Return prefix length of `s` that ends on a complete UTF-8 codepoint boundary.
size_t valid_utf8_prefix(const std::string& s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t need = 1;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { i++; continue; }
        if (i + need > n) break;
        i += need;
    }
    return i;
}

int64_t unix_now() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

size_t detect_auto_ram_slot_budget_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return 0;
    const uint64_t avail_mib = ms.ullAvailPhys >> 20;
    if (avail_mib < 16384u) return 0;
    const uint64_t budget_mib = std::min<uint64_t>(8192u, (avail_mib - 8192u) / 2u);
    return static_cast<size_t>(budget_mib) * 1024u * 1024u;
#else
    std::ifstream f("/proc/meminfo");
    if (!f) return 0;
    std::string line;
    uint64_t avail_mib = 0;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            const uint64_t kb = static_cast<uint64_t>(std::strtoull(line.c_str() + 13, nullptr, 10));
            avail_mib = kb / 1024u;
            break;
        }
    }
    if (avail_mib < 12288u) return 0;
    const uint64_t budget_mib = std::min<uint64_t>(20480u, (avail_mib - 6144u) * 3u / 4u);
    return static_cast<size_t>(budget_mib) * 1024u * 1024u;
#endif
}

bool is_exact_prefix(const std::vector<int32_t>& prefix, const std::vector<int32_t>& full) {
    return !prefix.empty() && full.size() >= prefix.size() &&
           std::equal(prefix.begin(), prefix.end(), full.begin());
}

size_t common_prefix_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}

std::string g_session_prefix;
std::filesystem::path g_session_dir;

void cleanup_session_files() {
    if (g_session_dir.empty() || g_session_prefix.empty()) return;
    std::error_code ec;
    if (!std::filesystem::exists(g_session_dir, ec)) return;
    for (const auto& ent : std::filesystem::directory_iterator(g_session_dir, ec)) {
        std::string fn = ent.path().filename().string();
        if (fn.rfind(g_session_prefix, 0) == 0) {
            std::filesystem::remove(ent.path(), ec);
        }
    }
}

volatile sig_atomic_t g_stop_requested = 0;

#ifdef _WIN32
BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_CLOSE_EVENT ||
        ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
        g_stop_requested = 1;
        return TRUE;
    }
    return FALSE;
}
#else
void posix_signal_handler(int /*sig*/) {
    g_stop_requested = 1;
}
#endif

bool is_client_disconnected(SocketFd s) {
    if (s == kInvalidSocket) return true;
#ifndef _WIN32
    if (s >= FD_SETSIZE) return false;
#endif
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(s, &rfds);
    timeval tv{};  // {0, 0} non-blocking poll
#ifdef _WIN32
    int r = select(0, &rfds, nullptr, nullptr, &tv);
#else
    int r = select(s + 1, &rfds, nullptr, nullptr, &tv);
#endif
    if (r == kSocketError) return true;
    if (r == 0) return false;
    char peek = 0;
    auto n = recv(s, &peek, 1, MSG_PEEK);
    if (n == 0) return true;  // orderly peer FIN
    if (n == kSocketError) {
        return !sock_would_block();
    }
    return false;
}

struct HealthSnapshot {
    double moe_hit_rate = 0.0;
    double mtp_accept_rate = 0.0;
    size_t cached_slots = 0;
    size_t sys_cache_tokens = 0;
    size_t learned_cache_tokens = 0;
    size_t ram_cache_mib = 0;
    bool active_inference = false;
    size_t queued_requests = 0;
};

struct ServerRuntime {
    static constexpr size_t kMinSlotTokens = 256;
    static constexpr size_t kCheckpointStepTokens = 8192;
    static constexpr int kMaxActiveConns = 64;

    // Immutable after startup (safe to read lock-free from any thread).
    size_t max_chat_slots = 8;
    size_t ram_slot_budget_bytes = 0;
    uint32_t max_ctx = 0;
    bool mtp_enabled = false;

    // Connection accounting + clean drain if accept loop ever exits.
    std::atomic<int> active_conns{0};
    std::mutex done_mtx;
    std::condition_variable done_cv;

    // Strict FIFO inference scheduler + instant non-blocking /health snapshot.
    std::mutex queue_mtx;
    std::condition_variable queue_cv;
    uint64_t next_ticket = 0;
    uint64_t serving_ticket = 0;
    size_t waiting_count = 0;
    bool active_inference = false;
    std::unordered_set<uint64_t> skipped_tickets;
    HealthSnapshot health;

    // Engine, cache slots, and sampler state; strictly owned by the active FIFO ticket holder.
    std::vector<float> logits;
    Sampler sampler{42};
    uint64_t req_seq = 0;
    uint64_t completed_reqs = 0;
    uint64_t last_moe_save_req = 0;
    StateSnapshot prefix_snap;
    SavedSlot sys_slot;
    SavedSlot learned_slot;
    std::vector<SavedSlot> chat_slots;
    size_t ram_slot_used_bytes = 0;
    uint64_t lru_clock = 0;

    void advance_ticket_locked() {
        serving_ticket++;
        while (skipped_tickets.erase(serving_ticket) > 0) {
            serving_ticket++;
        }
        queue_cv.notify_all();
    }

    void update_health(const EngineStats& est) {
        std::lock_guard<std::mutex> lk(queue_mtx);
        health.moe_hit_rate = est.hit_rate();
        health.mtp_accept_rate = est.mtp_accept_rate();
        health.cached_slots = count_active_chat_slots(chat_slots);
        health.sys_cache_tokens = sys_slot.tokens.size();
        health.learned_cache_tokens = learned_slot.tokens.size();
        health.ram_cache_mib = ram_slot_used_bytes / (1024u * 1024u);
    }

    bool save_slot(SavedSlot& slot, const InferenceEngine& engine,
                   const char* kind_label, int slot_idx_or_neg1,
                   size_t protected_idx = size_t(-1)) {
        const size_t old_bytes = slot.mem_blob.size();
        if (old_bytes > 0) {
            ram_slot_used_bytes = (ram_slot_used_bytes >= old_bytes)
                ? (ram_slot_used_bytes - old_bytes) : 0u;
            std::vector<uint8_t>().swap(slot.mem_blob);
        }

        const size_t est = engine.estimate_full_session_bytes();
        // Proactively evict least-recently-used abandoned chat slots from RAM
        // when the RAM slot budget is full, even before max_chat_slots is reached.
        const bool fits_ram = evict_lru_ram_for_budget(
            chat_slots, ram_slot_used_bytes, ram_slot_budget_bytes, est,
            &slot, protected_idx,
            [](size_t vi, SavedSlot& victim, size_t freed_tokens, size_t freed_bytes) {
                if (!victim.path.empty()) {
                    std::error_code rm_ec;
                    std::filesystem::remove(victim.path, rm_ec);
                }
                const double freed_mib = double(freed_bytes) / (1024.0 * 1024.0);
                printf("[cache] evicted LRU chat slot #%zu (%zu tokens, %.1f MiB) for RAM budget\n",
                       vi, freed_tokens, freed_mib);
                fflush(stdout);
            });
        Timer t_sv;
        if (fits_ram && engine.save_full_session_mem(slot.mem_blob)) {
            ram_slot_used_bytes += slot.mem_blob.size();
            if (!slot.path.empty()) {
                std::error_code rm_ec;
                std::filesystem::remove(slot.path, rm_ec);
            }
            const double mib = double(slot.mem_blob.size()) / (1024.0 * 1024.0);
            if (slot_idx_or_neg1 >= 0) {
                printf("[cache] saved %s #%d (%u tokens, %.1f MiB) to RAM in %.0fms\n",
                       kind_label, slot_idx_or_neg1, engine.pos(), mib, t_sv.ms());
            } else {
                printf("[cache] saved %s (%u tokens, %.1f MiB) to RAM in %.0fms\n",
                       kind_label, engine.pos(), mib, t_sv.ms());
            }
            fflush(stdout);
            return true;
        }

        std::vector<uint8_t>().swap(slot.mem_blob);
        if (!slot.path.empty() && engine.save_full_session(slot.path)) {
            if (slot_idx_or_neg1 >= 0) {
                printf("[cache] saved %s #%d (%u tokens) to disk in %.0fms\n",
                       kind_label, slot_idx_or_neg1, engine.pos(), t_sv.ms());
            } else {
                printf("[cache] saved %s (%u tokens) to disk in %.0fms\n",
                       kind_label, engine.pos(), t_sv.ms());
            }
            fflush(stdout);
            return true;
        }

        // Old RAM blob was already released, so clear metadata to stay consistent.
        slot.tokens.clear();
        slot.last_used = 0;
        return false;
    }

    static bool restore_slot(const SavedSlot& slot, InferenceEngine& engine,
                             const char*& out_medium) {
        if (!slot.mem_blob.empty()) {
            out_medium = "RAM";
            return engine.restore_full_session_mem(slot.mem_blob);
        }
        out_medium = "disk";
        return engine.restore_full_session(slot.path);
    }
};

void maybe_save_moe_profile(ServerRuntime& rt, InferenceEngine& engine,
                            const ServerConfig& cfg, const EngineStats& est) {
    if (cfg.moe_profile_path.empty()) return;
    const uint64_t total_moe = est.moe_hits + est.moe_misses;
    const bool first_warm = (rt.last_moe_save_req == 0 && total_moe >= 2000);
    const bool periodic = (rt.last_moe_save_req > 0 &&
                           (rt.completed_reqs - rt.last_moe_save_req) >= 4);
    if (!first_warm && !periodic) return;

    const std::filesystem::path dst_p(cfg.moe_profile_path);
    if (dst_p.has_parent_path()) {
        std::error_code dir_ec;
        std::filesystem::create_directories(dst_p.parent_path(), dir_ec);
    }
    const std::filesystem::path tmp_p(cfg.moe_profile_path + ".tmp");
    Timer t_mp;
    if (engine.save_moe_profile(tmp_p.string())) {
        if (atomic_replace_file(tmp_p, dst_p)) {
            rt.last_moe_save_req = rt.completed_reqs;
            printf("[cache] saved warm MoE profile (%llu reqs, hit=%.1f%%) in %.0fms\n",
                   static_cast<unsigned long long>(rt.completed_reqs),
                   est.hit_rate(), t_mp.ms());
            fflush(stdout);
        } else {
            std::error_code rm_ec;
            std::filesystem::remove(tmp_p, rm_ec);
        }
    } else {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_p, rm_ec);
    }
}

int32_t find_special_id(const Tokenizer& tok, const char* key, int32_t fallback) {
    auto it = tok.special.find(key);
    return (it != tok.special.end()) ? it->second : fallback;
}

void handle_client(ServerRuntime& rt, const ServerModelInfo& model_info,
                   InferenceEngine& engine, const ServerConfig& cfg, SocketFd cli) {
    const Tokenizer& tokenizer = *model_info.tokenizer;
    const bool is_muse = (model_info.arch == ModelArchKind::MuseGlimmer);
    // Guard against stalled idle clients while reading headers/body or sending responses.
    set_socket_timeout(cli, SO_RCVTIMEO, 15000);
    set_socket_timeout(cli, SO_SNDTIMEO, 30000);

    HttpRequest req;
    bool auth_rejected = false;
    if (!read_http_request(cli, req, cfg.api_key, auth_rejected)) return;
    if (auth_rejected) {
        send_json(cli, 401, "Unauthorized",
                  "{\"error\":{\"message\":\"invalid or missing API key\",\"type\":\"authentication_error\"}}");
        return;
    }

    set_socket_timeout(cli, SO_RCVTIMEO, 0);

    if (req.method == "OPTIONS") {
        send_json(cli, 200, "OK", "{}");
        return;
    }

    if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
        HealthSnapshot hs;
        {
            std::lock_guard<std::mutex> lk(rt.queue_mtx);
            hs = rt.health;
            hs.active_inference = rt.active_inference;
            hs.queued_requests = rt.waiting_count;
        }
        char tail[512];
        snprintf(tail, sizeof(tail),
                 "\",\"max_ctx\":%u,\"moe_hit_rate\":%.1f,\"mtp_enabled\":%s,\"mtp_accept_rate\":%.1f,\"cached_slots\":%zu,\"sys_cache_tokens\":%zu,\"learned_cache_tokens\":%zu,\"ram_cache_mib\":%zu,\"active_inference\":%s,\"queued_requests\":%zu}",
                 rt.max_ctx, hs.moe_hit_rate,
                 rt.mtp_enabled ? "true" : "false", hs.mtp_accept_rate,
                 hs.cached_slots, hs.sys_cache_tokens, hs.learned_cache_tokens,
                 hs.ram_cache_mib,
                 hs.active_inference ? "true" : "false", hs.queued_requests);
        std::string resp;
        resp.reserve(576);
        resp += "{\"status\":\"ok\",\"model\":\"";
        resp += json_escape(cfg.model_alias);
        resp += tail;
        send_json(cli, 200, "OK", resp);
        return;
    }

    if (!cfg.api_key.empty() && !bearer_auth_ok(req.authorization, cfg.api_key)) {
        send_json(cli, 401, "Unauthorized",
                  "{\"error\":{\"message\":\"invalid or missing API key\",\"type\":\"authentication_error\"}}");
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        std::ostringstream os;
        os << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(cfg.model_alias)
           << "\",\"object\":\"model\",\"created\":" << unix_now()
           << ",\"owned_by\":\"flash8\",\"context_length\":" << rt.max_ctx << "}]}";
        send_json(cli, 200, "OK", os.str());
        return;
    }

    if (req.method == "POST" &&
        (req.path == "/v1/chat/completions" || req.path == "/v1/completions" || req.path == "/completion")) {
        bool sent_sse_hdr = false;
        try {
            // Parallel phase: JSON parse, chat template, and BPE encode (no GPU lock).
            auto body = json::parse(req.body);
            const bool is_chat = (req.path == "/v1/chat/completions");
            const bool is_openai_cmpl = (req.path == "/v1/completions");
            const auto* stream_v = body.find("stream");
            const bool stream_out = (is_chat || is_openai_cmpl) && stream_v &&
                                    stream_v->kind == json::Value::Kind::Bool && stream_v->b;

            bool include_usage = true;
            if (const auto* so = body.find("stream_options"); so && so->kind == json::Value::Kind::Object) {
                if (const auto* iu = so->find("include_usage"); iu && iu->kind == json::Value::Kind::Bool) {
                    include_usage = iu->b;
                }
            }

            bool disable_tools = false;
            std::string forced_tool_name;
            if (is_chat) {
                if (const auto* tc = body.find("tool_choice")) {
                    if (tc->kind == json::Value::Kind::String && tc->s == "none") {
                        disable_tools = true;
                    } else if (tc->kind == json::Value::Kind::Object) {
                        if (const auto* fn = tc->find("function"); fn && fn->kind == json::Value::Kind::Object) {
                            if (const auto* nm = fn->find("name"); nm && nm->kind == json::Value::Kind::String && !nm->s.empty()) {
                                forced_tool_name = nm->s;
                            }
                        }
                    }
                }
            }

            auto is_num = [](const json::Value* v) {
                return v && (v->kind == json::Value::Kind::Int || v->kind == json::Value::Kind::Double);
            };
            bool has_temp = false;
            bool has_pres = false;
            SampleParams sp;
            if (const auto* t = body.find("temperature"); is_num(t)) {
                sp.temperature = float(t->as_double());
                has_temp = true;
            }
            if (const auto* tp = body.find("top_p"); is_num(tp))
                sp.top_p = float(tp->as_double());
            if (const auto* tk = body.find("top_k"); is_num(tk))
                sp.top_k = int32_t(tk->as_int());
            if (const auto* mp = body.find("min_p"); is_num(mp))
                sp.min_p = float(mp->as_double());
            if (const auto* pp = body.find("presence_penalty"); is_num(pp)) {
                sp.presence_penalty = float(pp->as_double());
                has_pres = true;
            }

            bool has_max_tokens = false;
            int max_tokens = 16384;
            if (const auto* mt = body.find("max_tokens"); is_num(mt)) {
                max_tokens = int(mt->as_int());
                has_max_tokens = true;
            } else if (const auto* mt2 = body.find("max_completion_tokens"); is_num(mt2)) {
                max_tokens = int(mt2->as_int());
                has_max_tokens = true;
            } else if (const auto* np = body.find("n_predict"); is_num(np)) {
                max_tokens = int(np->as_int());
                has_max_tokens = true;
            }

            const std::string effort = is_chat
                ? (is_muse ? resolve_muse_effort(body, cfg.enable_thinking)
                           : resolve_qwen4_effort(body, cfg.enable_thinking))
                : "off";
            const bool thinking = is_chat && (is_muse ? (effort != "low") : (effort != "off"));
            bool preserve_thinking = true;
            if (const auto* pt = body.find("preserve_thinking"); pt && pt->kind == json::Value::Kind::Bool) {
                preserve_thinking = pt->b;
            }

            // Healthy thinking defaults only when the client omits sampling params.
            if (is_chat && !has_temp && thinking) {
                sp.temperature = 0.6f;
                if (!is_muse && !has_pres) sp.presence_penalty = 0.5f;
            }

            bool reuse_prefix = true;
            if (const auto* cp = body.find("cache_prompt"); cp && cp->kind == json::Value::Kind::Bool) {
                reuse_prefix = cp->b;
            }

            std::vector<std::string> stop_seqs;
            if (const auto* stp = body.find("stop")) {
                if (stp->kind == json::Value::Kind::String && !stp->s.empty()) {
                    stop_seqs.push_back(stp->s);
                } else if (stp->kind == json::Value::Kind::Array) {
                    for (const auto& sv : stp->arr) {
                        if (sv.kind == json::Value::Kind::String && !sv.s.empty())
                            stop_seqs.push_back(sv.s);
                    }
                }
            }

            // Apply tool_choice filtering only when needed to avoid copying body on the common path.
            json::Value modified_body;
            const json::Value* chat_body = &body;
            const json::Value* active_tools = body.find("tools");
            if (is_chat && disable_tools) {
                modified_body = body;
                modified_body.obj.erase("tools");
                chat_body = &modified_body;
                active_tools = nullptr;
            } else if (is_chat && !forced_tool_name.empty() && active_tools &&
                       active_tools->kind == json::Value::Kind::Array) {
                json::Value filtered;
                filtered.kind = json::Value::Kind::Array;
                for (const auto& t : active_tools->arr) {
                    if (t.kind != json::Value::Kind::Object) continue;
                    const json::Value* fn = t.find("function");
                    if (!fn || fn->kind != json::Value::Kind::Object) fn = &t;
                    const auto* nm = fn->find("name");
                    if (nm && nm->kind == json::Value::Kind::String && nm->s == forced_tool_name) {
                        filtered.arr.push_back(t);
                    }
                }
                if (!filtered.arr.empty()) {
                    modified_body = body;
                    modified_body.obj["tools"] = std::move(filtered);
                    chat_body = &modified_body;
                    active_tools = modified_body.find("tools");
                }
            }

            // Pre-tokenize outside the FIFO inference lock using Qwen4's segmented
            // anti-injection encoder (control delimiters allow_special=true, all user/
            // code/tool/reasoning/schema payloads allow_special=false, zero double-encode).
            bool split_ok = false;
            std::vector<int32_t> base_ids;
            std::vector<int32_t> tail_ids;
            std::vector<int32_t> sys_ids;
            std::vector<int32_t> learned_target_ids;
            std::vector<int32_t> prompt_ids;

            if (is_chat) {
                EncodedChatPrompt enc = is_muse
                    ? encode_muse_chat(tokenizer, *chat_body, effort, preserve_thinking)
                    : encode_qwen4_chat(tokenizer, *chat_body, effort, preserve_thinking);
                prompt_ids = enc.base_ids;
                prompt_ids.insert(prompt_ids.end(), enc.tail_ids.begin(), enc.tail_ids.end());
                if (reuse_prefix && !enc.base_ids.empty() && !enc.tail_ids.empty()) {
                    split_ok = true;
                    base_ids = std::move(enc.base_ids);
                    tail_ids = std::move(enc.tail_ids);
                    if (enc.sys_ids.size() >= ServerRuntime::kMinSlotTokens) {
                        sys_ids = std::move(enc.sys_ids);
                    }
                    learned_target_ids = std::move(enc.learned_target_ids);
                }
            } else {
                std::string prompt;
                if (const auto* pv = body.find("prompt")) {
                    if (pv->kind == json::Value::Kind::String) {
                        prompt = pv->s;
                    } else if (is_openai_cmpl && pv->kind == json::Value::Kind::Array && !pv->arr.empty() &&
                               pv->arr[0].kind == json::Value::Kind::String) {
                        prompt = pv->arr[0].s;
                    }
                }
                prompt_ids = tokenizer.encode(prompt, true);
            }
            if (prompt_ids.empty()) {
                prompt_ids.push_back(tokenizer.bos_id >= 0 ? tokenizer.bos_id : tokenizer.eos_id);
            }
            if (!has_max_tokens && prompt_ids.size() + 1 < size_t(rt.max_ctx)) {
                const size_t headroom = size_t(rt.max_ctx) - prompt_ids.size() - 1;
                max_tokens = int(std::min<size_t>(size_t(max_tokens), std::max<size_t>(1, headroom)));
            }

            // Emit SSE headers immediately after validation/tokenization so proxies and
            // reverse tunnels receive periodic keep-alive writes during queue wait and
            // long prefills (this also surfaces half-closed/aborted clients before GPU work).
            constexpr auto kSseKeepaliveInterval = std::chrono::seconds(5);
            auto last_keepalive = std::chrono::steady_clock::now();
            if (stream_out) {
                if (!send_sse_headers(cli)) return;
                sent_sse_hdr = true;
                last_keepalive = std::chrono::steady_clock::now();
            }

            // ---- Strict FIFO ticket acquisition (abort immediately if client disconnects) ----
            uint64_t my_ticket = 0;
            {
                std::unique_lock<std::mutex> lk(rt.queue_mtx);
                my_ticket = rt.next_ticket++;
                rt.waiting_count++;
                bool aborted_in_queue = false;
                while (rt.serving_ticket != my_ticket) {
                    rt.queue_cv.wait_for(lk, std::chrono::milliseconds(50), [&] {
                        return rt.serving_ticket == my_ticket;
                    });
                    if (rt.serving_ticket == my_ticket) break;
                    lk.unlock();
                    bool disc = is_client_disconnected(cli);
                    if (!disc && stream_out) {
                        const auto now = std::chrono::steady_clock::now();
                        if (now - last_keepalive >= kSseKeepaliveInterval) {
                            last_keepalive = now;
                            if (!send_sse_keepalive(cli)) disc = true;
                        }
                    }
                    lk.lock();
                    if (disc) {
                        aborted_in_queue = true;
                        break;
                    }
                }
                rt.waiting_count--;
                if (aborted_in_queue) {
                    if (rt.serving_ticket == my_ticket) {
                        rt.advance_ticket_locked();
                    } else {
                        rt.skipped_tickets.insert(my_ticket);
                    }
                    return;
                }
                rt.active_inference = true;
            }

            struct TurnGuard {
                ServerRuntime& rt;
                ~TurnGuard() {
                    std::lock_guard<std::mutex> lk(rt.queue_mtx);
                    rt.active_inference = false;
                    rt.advance_ticket_locked();
                }
            } turn_guard{rt};

            if (is_client_disconnected(cli)) return;
            if (stream_out && !send_sse_keepalive(cli)) return;
            if (stream_out) last_keepalive = std::chrono::steady_clock::now();

            // ---- Exclusive FIFO inference phase ----
            const bool greedy_fast = (sp.temperature <= 0.0f && sp.presence_penalty == 0.0f);
            const uint64_t cur_req_id = ++rt.req_seq;
            uint32_t reused_tokens = 0;
            Timer t_pp;
            int32_t tok = -1;
            bool client_aborted = false;

            auto check_prefill_alive = [&]() {
                if (client_aborted) return;
                if (is_client_disconnected(cli)) {
                    client_aborted = true;
                    return;
                }
                if (stream_out) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now - last_keepalive >= kSseKeepaliveInterval) {
                        last_keepalive = now;
                        if (!send_sse_keepalive(cli)) client_aborted = true;
                    }
                }
            };
            auto should_abort_prefill = [&]() -> bool {
                check_prefill_alive();
                return client_aborted;
            };

            auto make_progress_cb = [&](size_t base_offset, size_t total_new_all,
                                        Timer& pp_timer, double& last_log_ms) {
                return [&, base_offset, total_new_all](size_t done_stage, size_t /*stage_tot*/) {
                    check_prefill_alive();
                    if (total_new_all < 256) return;
                    const size_t done_all = std::min(total_new_all, base_offset + done_stage);
                    const double elapsed_ms = pp_timer.ms();
                    if (done_all < total_new_all && (elapsed_ms - last_log_ms) < 800.0) return;
                    last_log_ms = elapsed_ms;
                    const double tps = done_all * 1000.0 / std::max(elapsed_ms, 0.1);
                    const double eta_s = (done_all < total_new_all)
                        ? double(total_new_all - done_all) / std::max(tps, 0.1)
                        : 0.0;
                    printf("  [req #%llu prefill] %zu / %zu (%.0f%%) @ %.1f tok/s | elapsed %.1fs | ETA %.1fs\n",
                           (unsigned long long)cur_req_id, done_all, total_new_all,
                           100.0 * double(done_all) / double(total_new_all),
                           tps, elapsed_ms / 1000.0, eta_s);
                    fflush(stdout);
                };
            };

            if (split_ok) {
                // 1. Find longest exact prefix match across:
                //    LIVE -> RAM prefix_snap -> NVMe chat_slots -> NVMe learned_slot -> NVMe sys_slot
                enum class SrcKind { None, Live, RamSnap, ChatSlot, LearnedSlot, SysSlot };
                SrcKind best_kind = SrcKind::None;
                size_t best_len = 0;
                size_t best_slot_idx = 0;

                const auto& live_toks = engine.token_history();
                if (is_exact_prefix(live_toks, base_ids) && live_toks.size() > best_len) {
                    best_kind = SrcKind::Live;
                    best_len = live_toks.size();
                }
                if (is_exact_prefix(rt.prefix_snap.tokens, base_ids) && rt.prefix_snap.tokens.size() > best_len) {
                    best_kind = SrcKind::RamSnap;
                    best_len = rt.prefix_snap.tokens.size();
                }
                for (size_t si = 0; si < rt.chat_slots.size(); si++) {
                    if (is_exact_prefix(rt.chat_slots[si].tokens, base_ids) &&
                        rt.chat_slots[si].tokens.size() > best_len) {
                        best_kind = SrcKind::ChatSlot;
                        best_len = rt.chat_slots[si].tokens.size();
                        best_slot_idx = si;
                    }
                }
                if (is_exact_prefix(rt.learned_slot.tokens, base_ids) && rt.learned_slot.tokens.size() > best_len) {
                    best_kind = SrcKind::LearnedSlot;
                    best_len = rt.learned_slot.tokens.size();
                }
                if (is_exact_prefix(rt.sys_slot.tokens, base_ids) && rt.sys_slot.tokens.size() > best_len) {
                    best_kind = SrcKind::SysSlot;
                    best_len = rt.sys_slot.tokens.size();
                }

                // Auto-learn shared harness prefix: if base_ids shares a much longer common
                // prefix with any existing chat than best_len (e.g., identical workspace
                // injections diverging only at a timestamp), checkpoint that exact prefix!
                size_t best_lcp = 0;
                if (!rt.prefix_snap.tokens.empty()) {
                    best_lcp = std::max(best_lcp, common_prefix_len(rt.prefix_snap.tokens, base_ids));
                }
                for (const auto& cs : rt.chat_slots) {
                    best_lcp = std::max(best_lcp, common_prefix_len(cs.tokens, base_ids));
                }
                const size_t min_learn = std::max(best_len, sys_ids.size()) + 512;
                if (best_lcp >= min_learn && best_lcp < base_ids.size() &&
                    best_lcp > learned_target_ids.size()) {
                    learned_target_ids.assign(base_ids.begin(), base_ids.begin() + best_lcp);
                }

                // 2. Apply best cache source (preserving current active chat to NVMe on switch!)
                if (best_kind == SrcKind::Live) {
                    reused_tokens = uint32_t(best_len);
                } else if (best_kind == SrcKind::RamSnap) {
                    engine.restore_snapshot(rt.prefix_snap);
                    reused_tokens = rt.prefix_snap.pos;
                } else {
                    // Switching away from current active chat -> persist active chat to NVMe LRU slot!
                    if (rt.prefix_snap.pos >= ServerRuntime::kMinSlotTokens) {
                        bool already_saved = (rt.sys_slot.tokens == rt.prefix_snap.tokens) ||
                                             (rt.learned_slot.tokens == rt.prefix_snap.tokens);
                        for (const auto& cs : rt.chat_slots) {
                            if (cs.tokens == rt.prefix_snap.tokens) { already_saved = true; break; }
                        }
                        if (!already_saved) {
                            const size_t protected_idx = (best_kind == SrcKind::ChatSlot)
                                ? best_slot_idx : size_t(-1);
                            size_t target_idx = rt.chat_slots.size();
                            // Prefer updating an existing slot of the same chat without clobbering
                            // an earlier 8K+ checkpoint while free slots remain.
                            const size_t active_slots = count_active_chat_slots(rt.chat_slots);
                            size_t best_same_len = 0;
                            for (size_t si = 0; si < rt.chat_slots.size(); si++) {
                                if (si == protected_idx) continue;
                                if (rt.chat_slots[si].tokens.empty()) continue;
                                if (is_exact_prefix(rt.chat_slots[si].tokens, rt.prefix_snap.tokens) &&
                                    (active_slots >= rt.max_chat_slots ||
                                     rt.chat_slots[si].tokens.size() + ServerRuntime::kCheckpointStepTokens >
                                         rt.prefix_snap.tokens.size())) {
                                    if (rt.chat_slots[si].tokens.size() >= best_same_len) {
                                        best_same_len = rt.chat_slots[si].tokens.size();
                                        target_idx = si;
                                    }
                                }
                            }
                            bool can_save = true;
                            if (target_idx == rt.chat_slots.size()) {
                                const size_t empty_idx = find_empty_chat_slot(rt.chat_slots, protected_idx);
                                if (empty_idx != size_t(-1)) {
                                    target_idx = empty_idx;
                                } else if (rt.chat_slots.size() < rt.max_chat_slots) {
                                    SavedSlot ns;
                                    ns.path = (g_session_dir / (g_session_prefix + "slot_" +
                                                                std::to_string(rt.chat_slots.size()) + ".bin")).string();
                                    rt.chat_slots.push_back(std::move(ns));
                                } else {
                                    target_idx = pick_lru_chat_slot(rt.chat_slots, protected_idx);
                                    if (target_idx == size_t(-1)) {
                                        can_save = false;
                                    }
                                }
                            }
                            if (can_save) {
                                engine.restore_snapshot(rt.prefix_snap);
                                if (rt.save_slot(rt.chat_slots[target_idx], engine, "chat slot",
                                                 int(target_idx), protected_idx)) {
                                    rt.chat_slots[target_idx].tokens = rt.prefix_snap.tokens;
                                    rt.chat_slots[target_idx].last_used = ++rt.lru_clock;
                                }
                            }
                        }
                    }

                    if (best_kind == SrcKind::ChatSlot) {
                        Timer t_rs;
                        const char* medium = "disk";
                        if (ServerRuntime::restore_slot(rt.chat_slots[best_slot_idx], engine, medium)) {
                            reused_tokens = engine.pos();
                            rt.chat_slots[best_slot_idx].last_used = ++rt.lru_clock;
                            rt.prefix_snap = engine.save_snapshot();
                            printf("[cache] restored chat slot #%zu (%u tokens) from %s in %.0fms\n",
                                   best_slot_idx, reused_tokens, medium, t_rs.ms());
                            fflush(stdout);
                        } else {
                            engine.reset();
                            rt.prefix_snap = {};
                        }
                    } else if (best_kind == SrcKind::LearnedSlot) {
                        Timer t_rs;
                        const char* medium = "disk";
                        if (ServerRuntime::restore_slot(rt.learned_slot, engine, medium)) {
                            reused_tokens = engine.pos();
                            rt.learned_slot.last_used = ++rt.lru_clock;
                            rt.prefix_snap = engine.save_snapshot();
                            printf("[cache] restored learned shared prefix (%u tokens) from %s in %.0fms\n",
                                   reused_tokens, medium, t_rs.ms());
                            fflush(stdout);
                        } else {
                            engine.reset();
                            rt.prefix_snap = {};
                        }
                    } else if (best_kind == SrcKind::SysSlot) {
                        Timer t_rs;
                        const char* medium = "disk";
                        if (ServerRuntime::restore_slot(rt.sys_slot, engine, medium)) {
                            reused_tokens = engine.pos();
                            rt.sys_slot.last_used = ++rt.lru_clock;
                            rt.prefix_snap = engine.save_snapshot();
                            printf("[cache] restored shared system+tools prefix (%u tokens) from %s in %.0fms\n",
                                   reused_tokens, medium, t_rs.ms());
                            fflush(stdout);
                        } else {
                            engine.reset();
                            rt.prefix_snap = {};
                        }
                    } else {
                        engine.reset();
                        rt.prefix_snap = {};
                    }
                }

                const size_t total_new_all = (base_ids.size() - std::min<size_t>(reused_tokens, base_ids.size())) +
                                             tail_ids.size();
                if (total_new_all >= 256) {
                    printf("[req #%llu] prefilling %zu new tokens (prompt=%zu, cached=%u)...\n",
                           (unsigned long long)cur_req_id, total_new_all,
                           base_ids.size() + tail_ids.size(), reused_tokens);
                    fflush(stdout);
                }

                double last_log_ms = 0.0;
                size_t done_so_far = 0;

                // 3. Auto-checkpoint shared system+tools prefix to NVMe once!
                if (!sys_ids.empty() && rt.sys_slot.tokens != sys_ids) {
                    if (engine.pos() < sys_ids.size()) {
                        const size_t before_pos = engine.pos();
                        auto cb_sys = make_progress_cb(done_so_far, total_new_all, t_pp, last_log_ms);
                        (void)engine.prefill(sys_ids, true, nullptr, cb_sys, false, should_abort_prefill);
                        done_so_far += (engine.pos() - before_pos);
                    }
                    if (!client_aborted && engine.pos() == sys_ids.size()) {
                        if (rt.save_slot(rt.sys_slot, engine, "shared system+tools prefix", -1)) {
                            rt.sys_slot.tokens = sys_ids;
                            rt.sys_slot.last_used = ++rt.lru_clock;
                        }
                    }
                    check_prefill_alive();
                }

                // 3b. Auto-checkpoint learned static workspace prefix (AGENTS.md + skills before time-context)!
                if (!client_aborted && !learned_target_ids.empty() &&
                    rt.learned_slot.tokens != learned_target_ids &&
                    learned_target_ids.size() > engine.pos()) {
                    const size_t before_pos = engine.pos();
                    auto cb_lrn = make_progress_cb(done_so_far, total_new_all, t_pp, last_log_ms);
                    (void)engine.prefill(learned_target_ids, true, nullptr, cb_lrn, false, should_abort_prefill);
                    done_so_far += (engine.pos() - before_pos);
                    if (!client_aborted && engine.pos() == learned_target_ids.size()) {
                        if (rt.save_slot(rt.learned_slot, engine, "learned shared prefix", -1)) {
                            rt.learned_slot.tokens = learned_target_ids;
                            rt.learned_slot.last_used = ++rt.lru_clock;
                        }
                    }
                    check_prefill_alive();
                }

                // 4. Prefill remaining uncached delta of base_ids (no logits needed yet!)
                if (!client_aborted) {
                    if (base_ids.size() > engine.pos()) {
                        const size_t before_pos = engine.pos();
                        auto cb_base = make_progress_cb(done_so_far, total_new_all, t_pp, last_log_ms);
                        (void)engine.prefill(base_ids, true, nullptr, cb_base, false, should_abort_prefill);
                        done_so_far += (engine.pos() - before_pos);
                    }
                    if (engine.pos() >= 24 && (engine.pos() == base_ids.size() || engine.pos() > reused_tokens)) {
                        rt.prefix_snap = engine.save_snapshot();
                        // Save RAM-only mid-chat prefix checkpoints every 8K tokens while free slots and RAM remain.
                        if (!client_aborted && rt.ram_slot_budget_bytes > 0 &&
                            rt.prefix_snap.pos >= ServerRuntime::kCheckpointStepTokens &&
                            count_active_chat_slots(rt.chat_slots) < rt.max_chat_slots) {
                            size_t best_saved_prefix = 0;
                            if (!rt.sys_slot.tokens.empty() &&
                                is_exact_prefix(rt.sys_slot.tokens, rt.prefix_snap.tokens)) {
                                best_saved_prefix = std::max(best_saved_prefix, rt.sys_slot.tokens.size());
                            }
                            if (!rt.learned_slot.tokens.empty() &&
                                is_exact_prefix(rt.learned_slot.tokens, rt.prefix_snap.tokens)) {
                                best_saved_prefix = std::max(best_saved_prefix, rt.learned_slot.tokens.size());
                            }
                            for (const auto& cs : rt.chat_slots) {
                                if (!cs.tokens.empty() &&
                                    is_exact_prefix(cs.tokens, rt.prefix_snap.tokens)) {
                                    best_saved_prefix = std::max(best_saved_prefix, cs.tokens.size());
                                }
                            }
                            if (rt.prefix_snap.pos >= best_saved_prefix + ServerRuntime::kCheckpointStepTokens) {
                                const size_t est = engine.estimate_full_session_bytes();
                                if (est > 0 && est <= rt.ram_slot_budget_bytes &&
                                    rt.ram_slot_used_bytes <= rt.ram_slot_budget_bytes - est) {
                                    const size_t empty_idx = find_empty_chat_slot(rt.chat_slots);
                                    size_t idx = empty_idx;
                                    if (idx == size_t(-1)) {
                                        SavedSlot ns;
                                        idx = rt.chat_slots.size();
                                        ns.path = (g_session_dir / (g_session_prefix + "slot_" +
                                                                    std::to_string(idx) + ".bin")).string();
                                        rt.chat_slots.push_back(std::move(ns));
                                    }
                                    Timer t_ck;
                                    if (engine.save_full_session_mem(rt.chat_slots[idx].mem_blob)) {
                                        const double mib = double(rt.chat_slots[idx].mem_blob.size()) / (1024.0 * 1024.0);
                                        rt.ram_slot_used_bytes += rt.chat_slots[idx].mem_blob.size();
                                        rt.chat_slots[idx].tokens = rt.prefix_snap.tokens;
                                        rt.chat_slots[idx].last_used = ++rt.lru_clock;
                                        printf("[cache] saved mid-chat RAM checkpoint #%zu (%u tokens, %.1f MiB) in %.0fms\n",
                                               idx, rt.prefix_snap.pos, mib, t_ck.ms());
                                        fflush(stdout);
                                    }
                                }
                            }
                        }
                    }
                    check_prefill_alive();
                }

                // 5. Prefill tiny `assistant\n<think>` tail and compute first output token logits!
                if (!client_aborted) {
                    auto cb_tail = make_progress_cb(done_so_far, total_new_all, t_pp, last_log_ms);
                    tok = engine.prefill(prompt_ids, true, greedy_fast ? nullptr : rt.logits.data(),
                                         cb_tail, true, should_abort_prefill);
                }
            }
            if (!client_aborted && tok < 0) {
                if (prompt_ids.size() >= 256) {
                    printf("[req #%llu] prefilling %zu tokens...\n",
                           (unsigned long long)cur_req_id, prompt_ids.size());
                    fflush(stdout);
                }
                double last_log_ms = 0.0;
                auto cb_raw = make_progress_cb(0, prompt_ids.size(), t_pp, last_log_ms);
                tok = engine.prefill(prompt_ids, reuse_prefix, greedy_fast ? nullptr : rt.logits.data(),
                                     cb_raw, true, should_abort_prefill);
            }
            if (!client_aborted) {
                check_prefill_alive();
            }
            if (client_aborted) {
                const auto est = engine.stats();
                rt.update_health(est);
                printf("[req #%llu] aborted during prefill at %u tokens (client disconnected)\n",
                       (unsigned long long)cur_req_id, engine.pos());
                fflush(stdout);
                rt.completed_reqs++;
                maybe_save_moe_profile(rt, engine, cfg, est);
                return;
            }

            if (!greedy_fast) tok = rt.sampler.sample(rt.logits.data(), model_info.vocab, sp);
            const double pp_ms = t_pp.ms();

            const std::string cid = (is_openai_cmpl ? "cmpl-f8-" : "chatcmpl-f8-") + std::to_string(cur_req_id);
            const int64_t created = unix_now();
            const int32_t eos_id = tokenizer.eos_id;
            const int32_t eot_id = is_muse
                ? (tokenizer.eot_id >= 0 ? tokenizer.eot_id : find_special_id(tokenizer, "<|eot|>", 200008))
                : 248044;  // <|endoftext|>
            const int32_t muse_end_text_id = is_muse
                ? find_special_id(tokenizer, "<|end_of_text|>", eos_id >= 0 ? eos_id : 200001)
                : -1;
            const int32_t muse_eom_id = is_muse
                ? (tokenizer.eom_id >= 0 ? tokenizer.eom_id : find_special_id(tokenizer, "<|eom|>", 200007))
                : -1;
            const int32_t muse_start_id = is_muse ? find_special_id(tokenizer, "<|start|>", 200022) : -1;
            const int32_t muse_message_id = is_muse ? find_special_id(tokenizer, "<|message|>", 200023) : -1;
            const int32_t tool_call_start_id = 248058;  // Qwen4 <tool_call>
            const int32_t think_end_id = 248069;        // Qwen4 </think>
            const int32_t special_penalty_floor = is_muse ? 200000 : 248044;

            if (stream_out && !sent_sse_hdr) {
                if (!send_sse_headers(cli)) return;
                sent_sse_hdr = true;
            }

            std::vector<int32_t> gen_ids;
            std::vector<int32_t> single_tok(1);
            const size_t reserve_toks = (max_tokens > 0) ? size_t(std::min(max_tokens, 2048)) : 0u;
            gen_ids.reserve(reserve_toks);
            std::unordered_map<int32_t, uint32_t> seen;
            bool in_think = is_chat && !is_muse && thinking;
            bool in_tool_call = false;
            bool hit_eos_or_stop = false;
            MuseStreamParser muse_stream;
            if (is_muse) {
                muse_stream.start_id = muse_start_id;
                muse_stream.message_id = muse_message_id;
                muse_stream.eom_id = muse_eom_id;
                muse_stream.eot_id = eot_id;
                muse_stream.disable_tools = disable_tools;
                muse_stream.end_of_text_id = muse_end_text_id;
            }
            std::string full_gen;
            full_gen.reserve(reserve_toks * 4);
            std::string utf8_pending;
            std::string utf8_pending_reasoning;
            std::string sse_buf;
            std::string sse_prefix;
            if (stream_out) {
                sse_buf.reserve(512);
                sse_prefix.reserve(192);
                if (is_chat) {
                    sse_prefix += "data: {\"id\":\"";
                    sse_prefix += cid;
                    sse_prefix += "\",\"object\":\"chat.completion.chunk\",\"created\":";
                    sse_prefix += std::to_string(created);
                    sse_prefix += ",\"model\":\"";
                    sse_prefix += json_escape(cfg.model_alias);
                    sse_prefix += "\",\"choices\":[{\"index\":0,\"delta\":{";
                } else {
                    sse_prefix += "data: {\"id\":\"";
                    sse_prefix += cid;
                    sse_prefix += "\",\"object\":\"text_completion\",\"created\":";
                    sse_prefix += std::to_string(created);
                    sse_prefix += ",\"model\":\"";
                    sse_prefix += json_escape(cfg.model_alias);
                    sse_prefix += "\",\"choices\":[{\"text\":\"";
                }
            }
            bool client_alive = true;
            if (stream_out && is_chat) {
                sse_buf.clear();
                sse_buf += sse_prefix;
                sse_buf += "\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                if (!send_str(cli, sse_buf)) {
                    client_alive = false;
                    client_aborted = true;
                }
            }

            auto flush_utf8_field = [&](std::string& pending, bool as_reasoning) -> bool {
                const size_t ok_len = valid_utf8_prefix(pending);
                if (ok_len == 0) return true;
                sse_buf.clear();
                sse_buf += sse_prefix;
                if (is_chat) {
                    sse_buf += as_reasoning ? "\"reasoning_content\":\"" : "\"content\":\"";
                }
                if (ok_len == pending.size()) {
                    sse_buf += json_escape(pending);
                    pending.clear();
                } else {
                    sse_buf += json_escape(pending.substr(0, ok_len));
                    pending.erase(0, ok_len);
                }
                if (is_chat) {
                    sse_buf += "\"},\"finish_reason\":null}]}\n\n";
                } else {
                    sse_buf += "\",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                }
                if (!send_str(cli, sse_buf)) {
                    client_alive = false;
                    client_aborted = true;
                    return false;
                }
                return true;
            };
            auto flush_utf8_sse = [&]() -> bool {
                return flush_utf8_field(utf8_pending, in_think);
            };

            auto emit_one_token = [&](int32_t tk) -> bool {
                if (tk == eos_id || tk == eot_id || (is_muse && tk == muse_end_text_id)) {
                    hit_eos_or_stop = true;
                    return false;
                }
                if (engine.pos() >= engine.max_ctx() - 1) return false;
                if (int(gen_ids.size()) >= max_tokens) return false;
                gen_ids.push_back(tk);
                // Never penalize special control tokens.
                if (tk >= 0 && tk < special_penalty_floor) seen[tk]++;
                single_tok[0] = tk;
                std::string piece = tokenizer.decode(single_tok);
                full_gen += piece;

                // Check custom stop sequences
                for (const auto& ss : stop_seqs) {
                    if (full_gen.size() >= ss.size() &&
                        full_gen.compare(full_gen.size() - ss.size(), ss.size(), ss) == 0) {
                        full_gen.resize(full_gen.size() - ss.size());
                        hit_eos_or_stop = true;
                        return false;
                    }
                }

                if (stream_out && client_alive) {
                    if (is_openai_cmpl) {
                        if (!piece.empty()) {
                            utf8_pending += piece;
                            if (!flush_utf8_sse()) return false;
                        }
                    } else if (is_muse) {
                        MuseStreamDelta d = muse_stream.feed(tk, piece);
                        if (!d.reasoning_delta.empty()) {
                            utf8_pending_reasoning += d.reasoning_delta;
                            if (!flush_utf8_field(utf8_pending_reasoning, true)) return false;
                        }
                        if (!d.content_delta.empty()) {
                            if (!flush_utf8_field(utf8_pending_reasoning, true)) return false;
                            utf8_pending += d.content_delta;
                            if (!flush_utf8_field(utf8_pending, false)) return false;
                        }
                        if (d.in_tool_call) {
                            const auto now = std::chrono::steady_clock::now();
                            if (now - last_keepalive >= kSseKeepaliveInterval) {
                                last_keepalive = now;
                                if (!send_sse_keepalive(cli)) {
                                    client_alive = false;
                                    client_aborted = true;
                                    return false;
                                }
                            }
                        }
                        if (d.stop_turn) {
                            hit_eos_or_stop = true;
                            return false;
                        }
                    } else if (tk == think_end_id && in_think) {
                        if (!flush_utf8_sse()) return false;
                        utf8_pending.clear();
                        in_think = false;
                    } else if (!disable_tools && in_tool_call) {
                        // Buffer tool_calls until end of generation, but keep sending
                        // periodic SSE keep-alives so proxies stay live and aborts surface.
                        const auto now = std::chrono::steady_clock::now();
                        if (now - last_keepalive >= kSseKeepaliveInterval) {
                            last_keepalive = now;
                            if (!send_sse_keepalive(cli)) {
                                client_alive = false;
                                client_aborted = true;
                                return false;
                            }
                        }
                    } else if (!disable_tools) {
                        const size_t tc_p = (tk == tool_call_start_id) ? 0 : piece.find("<tool_call>");
                        if (tk == tool_call_start_id || tc_p != std::string::npos) {
                            if (tc_p != std::string::npos && tc_p > 0) {
                                utf8_pending.append(piece, 0, tc_p);
                            }
                            if (!flush_utf8_sse()) return false;
                            utf8_pending.clear();
                            in_tool_call = true;
                            last_keepalive = std::chrono::steady_clock::now();
                        } else if (!piece.empty()) {
                            utf8_pending += piece;
                            if (!flush_utf8_sse()) return false;
                        }
                    } else if (!piece.empty()) {
                        utf8_pending += piece;
                        if (!flush_utf8_sse()) return false;
                    }
                }
                return true;
            };

            Timer t_tg;
            const uint32_t spec_cap = engine.max_spec_emit();
            if (client_alive && emit_one_token(tok)) {
                while (int(gen_ids.size()) < max_tokens && client_alive) {
                    if (is_client_disconnected(cli)) {
                        client_alive = false;
                        client_aborted = true;
                        break;
                    }
                    const uint32_t rem = uint32_t(max_tokens - int(gen_ids.size()));
                    std::vector<int32_t> batch_out;
                    if (engine.has_mtp() && rem >= 2) {
                        const uint32_t step_cap = std::min<uint32_t>(spec_cap, rem);
                        if (greedy_fast) {
                            batch_out = engine.forward_speculative_greedy(tok, step_cap);
                        } else if (sp.top_k <= 64) {
                            batch_out = engine.forward_speculative_topk(
                                tok, step_cap,
                                [&](uint32_t /*step*/, int32_t draft_id, const int32_t* ids,
                                    const float* vals, uint32_t nc) -> std::pair<bool, int32_t> {
                                    if (draft_id < 0) {
                                        return {false, rt.sampler.sample_topk(ids, vals, nc, sp, &seen)};
                                    }
                                    return rt.sampler.verify_or_resample_topk(ids, vals, nc, draft_id, sp, &seen);
                                });
                        } else {
                            batch_out = engine.forward_speculative(
                                tok, step_cap,
                                [&](uint32_t /*step*/, int32_t draft_id, const float* lg) -> std::pair<bool, int32_t> {
                                    if (draft_id < 0) {
                                        return {false, rt.sampler.sample(lg, model_info.vocab, sp, &seen)};
                                    }
                                    return rt.sampler.verify_or_resample(lg, model_info.vocab, draft_id, sp, &seen);
                                });
                        }
                    } else {
                        if (greedy_fast) {
                            batch_out.push_back(engine.forward_token(tok, true, nullptr));
                        } else {
                            engine.forward_token(tok, true, rt.logits.data());
                            batch_out.push_back(rt.sampler.sample(rt.logits.data(), model_info.vocab, sp, &seen));
                        }
                    }
                    bool keep_going = true;
                    for (int32_t next_t : batch_out) {
                        tok = next_t;
                        if (!emit_one_token(next_t)) {
                            keep_going = false;
                            break;
                        }
                    }
                    if (!keep_going) break;
                }
            }
            const double tg_ms = t_tg.ms();
            const double pp_tps = prompt_ids.size() * 1000.0 / std::max(pp_ms, 0.1);
            const double tg_tps = gen_ids.size() * 1000.0 / std::max(tg_ms, 0.1);
            const auto est = engine.stats();
            rt.update_health(est);

            printf("[req #%llu] prompt=%zu (cached=%u, new=%zu) @ %.1f tok/s (%.0fms) | gen=%zu @ %.2f tok/s | hit=%.1f%% | mtp_acc=%.1f%%%s\n",
                   (unsigned long long)cur_req_id, prompt_ids.size(), reused_tokens,
                   prompt_ids.size() - std::min<size_t>(reused_tokens, prompt_ids.size()),
                   pp_tps, pp_ms, gen_ids.size(), tg_tps, est.hit_rate(), est.mtp_accept_rate(),
                   client_aborted ? " [aborted]" : "");
            fflush(stdout);

            if (client_alive && !client_aborted) {
                const bool hit_length = !hit_eos_or_stop &&
                                        (int(gen_ids.size()) >= max_tokens || engine.pos() >= engine.max_ctx() - 1);
                if (is_chat) {
                    ParsedReply parsed;
                    if (is_muse) {
                        parsed = parse_muse_reply(full_gen, disable_tools ? nullptr : active_tools);
                        if (disable_tools) parsed.tool_calls.clear();
                    } else if (disable_tools) {
                        std::string txt = full_gen;
                        if (thinking) {
                            const size_t end_th = txt.find("</think>");
                            if (end_th != std::string::npos) {
                                parsed.reasoning = txt.substr(0, end_th);
                                txt = txt.substr(end_th + 8);
                                while (!txt.empty() && (txt[0] == '\n' || txt[0] == '\r')) txt.erase(txt.begin());
                                parsed.content = std::move(txt);
                            } else {
                                parsed.reasoning = std::move(txt);
                            }
                        } else {
                            parsed.content = std::move(txt);
                        }
                    } else {
                        parsed = parse_qwen4_reply(full_gen, thinking, active_tools);
                    }
                    for (size_t i = 0; i < parsed.tool_calls.size(); i++) {
                        parsed.tool_calls[i].id = "call_" + std::to_string(created) + "_" +
                                                  std::to_string(cur_req_id) + "_" + std::to_string(i + 1);
                    }
                    const char* finish_reason = !parsed.tool_calls.empty() ? "tool_calls"
                                                                           : (hit_length ? "length" : "stop");
                    if (stream_out) {
                        for (size_t i = 0; i < parsed.tool_calls.size(); i++) {
                            const auto& tc = parsed.tool_calls[i];
                            std::ostringstream tc_start;
                            tc_start << sse_prefix
                                     << "\"tool_calls\":[{\"index\":" << i
                                     << ",\"id\":\"" << tc.id
                                     << "\",\"type\":\"function\",\"function\":{\"name\":\""
                                     << json_escape(tc.name)
                                     << "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n";
                            send_str(cli, tc_start.str());

                            if (!tc.arguments_json.empty()) {
                                std::ostringstream tc_args;
                                tc_args << sse_prefix
                                        << "\"tool_calls\":[{\"index\":" << i
                                        << ",\"function\":{\"arguments\":\""
                                        << json_escape(tc.arguments_json)
                                        << "\"}}]},\"finish_reason\":null}]}\n\n";
                                send_str(cli, tc_args.str());
                            }
                        }
                        std::ostringstream fin;
                        fin << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                            << created << ",\"model\":\"" << json_escape(cfg.model_alias)
                            << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason
                            << "\"}]}\n\n";
                        if (include_usage) {
                            fin << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                << created << ",\"model\":\"" << json_escape(cfg.model_alias)
                                << "\",\"choices\":[],\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                                << ",\"completion_tokens\":" << gen_ids.size()
                                << ",\"total_tokens\":" << (prompt_ids.size() + gen_ids.size())
                                << ",\"prompt_tokens_details\":{\"cached_tokens\":" << reused_tokens << "}}}\n\n";
                        }
                        fin << "data: [DONE]\n\n";
                        send_str(cli, fin.str());
                    } else {
                        std::ostringstream resp;
                        resp << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"created\":" << created
                             << ",\"model\":\"" << json_escape(cfg.model_alias)
                             << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                             << json_escape(parsed.content) << "\"";
                        if (!parsed.reasoning.empty()) {
                            resp << ",\"reasoning_content\":\"" << json_escape(parsed.reasoning) << "\"";
                        }
                        if (!parsed.tool_calls.empty()) {
                            resp << ",\"tool_calls\":[";
                            for (size_t i = 0; i < parsed.tool_calls.size(); i++) {
                                if (i) resp << ",";
                                resp << "{\"id\":\"" << parsed.tool_calls[i].id
                                     << "\",\"type\":\"function\",\"function\":{\"name\":\""
                                     << json_escape(parsed.tool_calls[i].name)
                                     << "\",\"arguments\":\"" << json_escape(parsed.tool_calls[i].arguments_json) << "\"}}";
                            }
                            resp << "]";
                        }
                        resp << "},\"finish_reason\":\"" << finish_reason << "\"}],"
                             << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                             << ",\"completion_tokens\":" << gen_ids.size()
                             << ",\"total_tokens\":" << (prompt_ids.size() + gen_ids.size())
                             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << reused_tokens << "}},"
                             << "\"timings\":{\"prompt_n\":" << prompt_ids.size()
                             << ",\"prompt_per_second\":" << pp_tps
                             << ",\"predicted_n\":" << gen_ids.size()
                             << ",\"predicted_per_second\":" << tg_tps << "}}";
                        send_json(cli, 200, "OK", resp.str());
                    }
                } else if (is_openai_cmpl) {
                    const char* finish_reason = hit_length ? "length" : "stop";
                    if (stream_out) {
                        std::ostringstream fin;
                        fin << "data: {\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"created\":"
                            << created << ",\"model\":\"" << json_escape(cfg.model_alias)
                            << "\",\"choices\":[{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":\""
                            << finish_reason << "\"}]}\n\n";
                        if (include_usage) {
                            fin << "data: {\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"created\":"
                                << created << ",\"model\":\"" << json_escape(cfg.model_alias)
                                << "\",\"choices\":[],\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                                << ",\"completion_tokens\":" << gen_ids.size()
                                << ",\"total_tokens\":" << (prompt_ids.size() + gen_ids.size())
                                << ",\"prompt_tokens_details\":{\"cached_tokens\":" << reused_tokens << "}}}\n\n";
                        }
                        fin << "data: [DONE]\n\n";
                        send_str(cli, fin.str());
                    } else {
                        std::ostringstream resp;
                        resp << "{\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"created\":" << created
                             << ",\"model\":\"" << json_escape(cfg.model_alias)
                             << "\",\"choices\":[{\"text\":\"" << json_escape(full_gen)
                             << "\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"" << finish_reason << "\"}],"
                             << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                             << ",\"completion_tokens\":" << gen_ids.size()
                             << ",\"total_tokens\":" << (prompt_ids.size() + gen_ids.size())
                             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << reused_tokens << "}}}";
                        send_json(cli, 200, "OK", resp.str());
                    }
                } else {
                    std::ostringstream resp;
                    resp << "{\"content\":\"" << json_escape(full_gen)
                         << "\",\"timings\":{\"prompt_n\":" << prompt_ids.size()
                         << ",\"prompt_per_second\":" << pp_tps
                         << ",\"predicted_n\":" << gen_ids.size()
                         << ",\"predicted_per_second\":" << tg_tps << "}}";
                    send_json(cli, 200, "OK", resp.str());
                }
            }

            // Persist warm MoE profile after response flush while still holding exclusive engine turn.
            rt.completed_reqs++;
            maybe_save_moe_profile(rt, engine, cfg, est);
        } catch (const std::exception& e) {
            if (!sent_sse_hdr) {
                std::string err = "{\"error\":{\"message\":\"" + json_escape(e.what()) + "\"}}";
                send_json(cli, 400, "Bad Request", err);
            }
        }
        return;
    }

    send_json(cli, 404, "Not Found", "{\"error\":\"not found\"}");
}

}  // namespace

int run_openai_server(const ServerModelInfo& model_info, InferenceEngine& engine,
                      const ServerConfig& cfg) {
    F8_CHECK(model_info.tokenizer != nullptr && model_info.vocab > 0,
             "run_openai_server: invalid ServerModelInfo");
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "WSAStartup failed\n");
        return 1;
    }
#endif

    SocketFd srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == kInvalidSocket) {
        fprintf(stderr, "socket() failed\n");
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.port);
    const std::string bind_host = (cfg.host == "localhost") ? "127.0.0.1" : cfg.host;
    if (inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
        fprintf(stderr, "invalid IPv4 bind host '%s'\n", cfg.host.c_str());
        close_socket(srv);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == kSocketError) {
        fprintf(stderr, "bind(%s:%u) failed (err=%d)\n", cfg.host.c_str(), cfg.port, last_sock_error());
        close_socket(srv);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }
    if (listen(srv, 64) == kSocketError) {
        fprintf(stderr, "listen() failed\n");
        close_socket(srv);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    g_session_dir.clear();
    if (!cfg.session_dir.empty()) {
        g_session_dir = std::filesystem::path(cfg.session_dir);
    } else {
#ifdef _WIN32
        std::error_code tmp_ec;
        g_session_dir = std::filesystem::temp_directory_path(tmp_ec) / "flash8_sessions";
#else
        std::error_code shm_ec;
        constexpr uint64_t kMinShmBytes = 4ull * 1024ull * 1024ull * 1024ull;
        const std::filesystem::path shm("/dev/shm");
        if (std::filesystem::exists(shm, shm_ec) && !shm_ec) {
            const auto sp = std::filesystem::space(shm, shm_ec);
            if (!shm_ec && sp.available >= kMinShmBytes) {
                g_session_dir = shm / "flash8_sessions";
            }
        }
        if (g_session_dir.empty()) {
            std::error_code tmp_ec;
            g_session_dir = std::filesystem::temp_directory_path(tmp_ec) / "flash8_sessions";
        }
#endif
    }
    std::error_code dir_ec;
    std::filesystem::create_directories(g_session_dir, dir_ec);
    g_session_prefix = "f8_pid" + std::to_string(current_pid()) + "_";
#ifdef _WIN32
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, posix_signal_handler);
    std::signal(SIGTERM, posix_signal_handler);
#endif
    struct SessionCleanupGuard { ~SessionCleanupGuard() { cleanup_session_files(); } } session_guard;

    ServerRuntime rt;
    rt.max_chat_slots = std::clamp<size_t>(cfg.max_chat_slots, 1, 32);
    if (cfg.ram_slot_budget_mib < 0) {
        rt.ram_slot_budget_bytes = 0;
    } else if (cfg.ram_slot_budget_mib > 0) {
        const uint64_t max_mib = static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / (1024u * 1024u);
        const uint64_t clamped_mib = std::min<uint64_t>(static_cast<uint64_t>(cfg.ram_slot_budget_mib), max_mib);
        rt.ram_slot_budget_bytes = static_cast<size_t>(clamped_mib) * 1024u * 1024u;
    } else {
        rt.ram_slot_budget_bytes = detect_auto_ram_slot_budget_bytes();
    }
    rt.max_ctx = engine.max_ctx();
    rt.mtp_enabled = engine.has_mtp();
    rt.logits.resize(model_info.vocab);
    rt.sys_slot.path = (g_session_dir / (g_session_prefix + "sys.bin")).string();
    rt.learned_slot.path = (g_session_dir / (g_session_prefix + "learned.bin")).string();
    rt.update_health(engine.stats());

    std::string ram_info;
    if (rt.ram_slot_budget_bytes > 0) {
        ram_info = ", ram_slots=" + std::to_string(rt.ram_slot_budget_bytes / (1024u * 1024u)) + "MiB";
    }
    printf("[flash8-server] listening on http://%s:%u/v1 (model=%s, max_ctx=%u, slots=%zu, max_conns=%d, slot_dir=%s%s%s)\n",
           cfg.host.c_str(), cfg.port, cfg.model_alias.c_str(), cfg.max_ctx,
           rt.max_chat_slots, ServerRuntime::kMaxActiveConns,
           g_session_dir.string().c_str(),
           ram_info.c_str(),
           cfg.moe_profile_path.empty() ? "" : ", moe_profile=on");
    fflush(stdout);

    g_stop_requested = 0;
    while (!g_stop_requested) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        timeval tv{};
        tv.tv_sec = 0;
        tv.tv_usec = 250000;
#ifdef _WIN32
        int sel = select(0, &rfds, nullptr, nullptr, &tv);
#else
        int sel = select(srv + 1, &rfds, nullptr, nullptr, &tv);
#endif
        if (sel <= 0) continue;
        SocketFd cli = accept(srv, nullptr, nullptr);
        if (cli == kInvalidSocket) continue;
        int nodelay = 1;
        setsockopt(cli, IPPROTO_TCP, TCP_NODELAY,
                   reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

        const int prev = rt.active_conns.fetch_add(1, std::memory_order_acq_rel);
        if (prev >= ServerRuntime::kMaxActiveConns) {
            rt.active_conns.fetch_sub(1, std::memory_order_acq_rel);
            set_socket_timeout(cli, SO_SNDTIMEO, 2000);
            send_json(cli, 503, "Service Unavailable",
                      "{\"error\":{\"message\":\"too many concurrent connections\"}}");
            close_socket(cli);
            continue;
        }

        try {
            std::thread([&rt, &model_info, &engine, &cfg, cli]() {
                struct ConnGuard {
                    ServerRuntime& rt;
                    SocketFd s;
                    ~ConnGuard() {
                        close_socket(s);
                        std::lock_guard<std::mutex> lk(rt.done_mtx);
                        if (rt.active_conns.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            rt.done_cv.notify_all();
                        }
                    }
                } conn_guard{rt, cli};
                try {
                    handle_client(rt, model_info, engine, cfg, cli);
                } catch (const std::exception& e) {
                    fprintf(stderr, "[flash8-server] unhandled client error: %s\n", e.what());
                } catch (...) {
                    fprintf(stderr, "[flash8-server] unhandled unknown client error\n");
                }
            }).detach();
        } catch (...) {
            close_socket(cli);
            std::lock_guard<std::mutex> lk(rt.done_mtx);
            if (rt.active_conns.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                rt.done_cv.notify_all();
            }
        }
    }

    {
        std::unique_lock<std::mutex> dlk(rt.done_mtx);
        rt.done_cv.wait(dlk, [&] { return rt.active_conns.load(std::memory_order_acquire) == 0; });
    }
    close_socket(srv);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

}  // namespace f8
