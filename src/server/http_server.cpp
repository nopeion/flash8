#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>

#include "server/http_server.hpp"
#include "core/common.hpp"
#include "format/json.hpp"
#include "server/chat_template.hpp"
#include "server/sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <process.h>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#pragma comment(lib, "ws2_32.lib")

namespace f8 {

namespace {

bool send_all(SOCKET s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = send(s, data + sent, int(std::min<size_t>(len - sent, 65536)), 0);
        if (n <= 0) return false;
        sent += size_t(n);
    }
    return true;
}

bool send_str(SOCKET s, const std::string& str) {
    return send_all(s, str.data(), str.size());
}

void send_json(SOCKET s, int code, const char* status, const std::string& body) {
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

void send_sse_headers(SOCKET s) {
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    send_str(s, hdr);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(SOCKET s, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        int n = recv(s, tmp, sizeof(tmp), 0);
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
    bool is_chunked = false;
    bool expect_100 = false;
    std::istringstream iss(hdr);
    std::string line;
    std::getline(iss, line);
    while (std::getline(iss, line)) {
        std::string lower = line;
        for (char& c : lower) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
        if (lower.rfind("content-length:", 0) == 0) {
            content_len = size_t(std::strtoull(lower.c_str() + 15, nullptr, 10));
        } else if (lower.rfind("transfer-encoding:", 0) == 0 && lower.find("chunked") != std::string::npos) {
            is_chunked = true;
        } else if (lower.rfind("expect:", 0) == 0 && lower.find("100-continue") != std::string::npos) {
            expect_100 = true;
        }
    }

    if (expect_100) {
        send_str(s, "HTTP/1.1 100 Continue\r\n\r\n");
    }

    std::string raw_body = buf.substr(hdr_end + 4);
    if (is_chunked) {
        req.body.clear();
        size_t pos = 0;
        while (true) {
            while (raw_body.find("\r\n", pos) == std::string::npos) {
                int n = recv(s, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw_body.append(tmp, size_t(n));
            }
            size_t crlf = raw_body.find("\r\n", pos);
            size_t chunk_sz = size_t(std::strtoull(raw_body.substr(pos, crlf - pos).c_str(), nullptr, 16));
            pos = crlf + 2;
            if (chunk_sz == 0) break;
            while (raw_body.size() < pos + chunk_sz + 2) {
                int n = recv(s, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw_body.append(tmp, size_t(n));
            }
            req.body.append(raw_body.data() + pos, chunk_sz);
            pos += chunk_sz + 2;
        }
    } else {
        req.body = std::move(raw_body);
        req.body.reserve(content_len);
        while (req.body.size() < content_len) {
            int n = recv(s, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            req.body.append(tmp, size_t(n));
        }
        if (req.body.size() > content_len) req.body.resize(content_len);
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

struct SavedSlot {
    std::string path;
    std::vector<int32_t> tokens;
    uint64_t last_used = 0;
};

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

size_t find_ci(const std::string& hay, const char* needle, size_t start_pos) {
    const size_t nlen = std::strlen(needle);
    if (nlen == 0 || start_pos + nlen > hay.size()) return std::string::npos;
    for (size_t i = start_pos; i + nlen <= hay.size(); i++) {
        size_t j = 0;
        for (; j < nlen; j++) {
            unsigned char ca = static_cast<unsigned char>(hay[i + j]);
            unsigned char cb = static_cast<unsigned char>(needle[j]);
            if (ca >= 'A' && ca <= 'Z') ca = char(ca - 'A' + 'a');
            if (cb >= 'A' && cb <= 'Z') cb = char(cb - 'A' + 'a');
            if (ca != cb) break;
        }
        if (j == nlen) return i;
    }
    return std::string::npos;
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

BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_CLOSE_EVENT ||
        ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
        cleanup_session_files();
    }
    return FALSE;
}

}  // namespace

int run_openai_server(const Qwen4Model& model, Qwen4CudaEngine& engine,
                      const ServerConfig& cfg) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "WSAStartup failed\n");
        return 1;
    }

    SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == INVALID_SOCKET) {
        fprintf(stderr, "socket() failed\n");
        WSACleanup();
        return 1;
    }

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.port);
    inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr);

    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
        fprintf(stderr, "bind(%s:%u) failed (err=%d)\n", cfg.host.c_str(), cfg.port, WSAGetLastError());
        closesocket(srv);
        WSACleanup();
        return 1;
    }
    if (listen(srv, 16) == SOCKET_ERROR) {
        fprintf(stderr, "listen() failed\n");
        closesocket(srv);
        WSACleanup();
        return 1;
    }

    std::error_code dir_ec;
    g_session_dir = std::filesystem::temp_directory_path(dir_ec) / "flash8_sessions";
    std::filesystem::create_directories(g_session_dir, dir_ec);
    g_session_prefix = "f8_pid" + std::to_string(_getpid()) + "_";
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
    struct SessionCleanupGuard { ~SessionCleanupGuard() { cleanup_session_files(); } } session_guard;

    constexpr size_t kMaxChatSlots = 4;
    constexpr size_t kMinSlotTokens = 256;
    SavedSlot sys_slot;
    sys_slot.path = (g_session_dir / (g_session_prefix + "sys.bin")).string();
    SavedSlot learned_slot;
    learned_slot.path = (g_session_dir / (g_session_prefix + "learned.bin")).string();
    std::vector<SavedSlot> chat_slots;
    uint64_t lru_clock = 0;

    printf("[flash8-server] listening on http://%s:%u/v1 (model=%s, max_ctx=%u, nvme_slots=%zu)\n",
           cfg.host.c_str(), cfg.port, cfg.model_alias.c_str(), cfg.max_ctx, kMaxChatSlots);
    fflush(stdout);

    std::vector<float> logits(model.cfg.vocab);
    Sampler sampler(42);
    uint64_t req_seq = 0;
    // Multi-turn agent prefix snapshot: saves exact GDN+PLE+indexer state right BEFORE
    // `<think>` so Turn N+1 of the active 256K session skips 99%+ of prefill with 0 disk I/O!
    StateSnapshot prefix_snap;

    while (true) {
        SOCKET cli = accept(srv, nullptr, nullptr);
        if (cli == INVALID_SOCKET) continue;

        HttpRequest req;
        if (!read_http_request(cli, req)) {
            closesocket(cli);
            continue;
        }

        if (req.method == "OPTIONS") {
            send_json(cli, 200, "OK", "{}");
            closesocket(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
            auto s = engine.stats();
            char buf[448];
            snprintf(buf, sizeof(buf),
                     "{\"status\":\"ok\",\"model\":\"%s\",\"max_ctx\":%u,\"moe_hit_rate\":%.1f,\"mtp_enabled\":%s,\"mtp_accept_rate\":%.1f,\"cached_slots\":%zu,\"sys_cache_tokens\":%zu,\"learned_cache_tokens\":%zu}",
                     cfg.model_alias.c_str(), engine.max_ctx(), s.hit_rate(),
                     engine.has_mtp() ? "true" : "false", s.mtp_accept_rate(),
                     chat_slots.size(), sys_slot.tokens.size(), learned_slot.tokens.size());
            send_json(cli, 200, "OK", buf);
            closesocket(cli);
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            std::ostringstream os;
            os << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(cfg.model_alias)
               << "\",\"object\":\"model\",\"created\":" << unix_now()
               << ",\"owned_by\":\"flash8\",\"context_length\":" << engine.max_ctx() << "}]}";
            send_json(cli, 200, "OK", os.str());
            closesocket(cli);
            continue;
        }

        if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/completion")) {
            try {
                auto body = json::parse(req.body);
                const bool is_chat = (req.path == "/v1/chat/completions");
                const bool stream_out = is_chat && body.find("stream") && body.find("stream")->b;

                auto is_num = [](const json::Value* v) {
                    return v && (v->kind == json::Value::Kind::Int || v->kind == json::Value::Kind::Double);
                };
                SampleParams sp;
                if (const auto* t = body.find("temperature"); is_num(t))
                    sp.temperature = float(t->as_double());
                if (const auto* tp = body.find("top_p"); is_num(tp))
                    sp.top_p = float(tp->as_double());
                if (const auto* tk = body.find("top_k"); is_num(tk))
                    sp.top_k = int32_t(tk->as_int());
                if (const auto* mp = body.find("min_p"); is_num(mp))
                    sp.min_p = float(mp->as_double());
                if (const auto* pp = body.find("presence_penalty"); is_num(pp))
                    sp.presence_penalty = float(pp->as_double());

                int max_tokens = 2048;
                if (const auto* mt = body.find("max_tokens"); is_num(mt))
                    max_tokens = int(mt->as_int());
                else if (const auto* mt2 = body.find("max_completion_tokens"); is_num(mt2))
                    max_tokens = int(mt2->as_int());
                else if (const auto* np = body.find("n_predict"); is_num(np))
                    max_tokens = int(np->as_int());

                bool thinking = cfg.enable_thinking;
                if (const auto* re = body.find("reasoning_effort"); re && re->kind == json::Value::Kind::String) {
                    if (re->s == "none" || re->s == "off") thinking = false;
                    else if (!re->s.empty()) thinking = true;
                }
                if (const auto* et = body.find("enable_thinking"); et && et->kind == json::Value::Kind::Bool) {
                    thinking = et->b;
                }

                std::string prompt;
                if (is_chat) {
                    prompt = render_qwen4_chat(body, thinking);
                } else {
                    prompt = body.find("prompt") ? body.find("prompt")->s : "";
                }

                auto prompt_ids = model.tokenizer.encode(prompt);
                if (prompt_ids.empty()) prompt_ids.push_back(model.tokenizer.eos_id);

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

                const bool greedy_fast = (sp.temperature <= 0.0f && sp.presence_penalty == 0.0f);
                const uint64_t cur_req_id = req_seq + 1;
                uint32_t reused_tokens = 0;
                Timer t_pp;
                int32_t tok = -1;

                auto make_progress_cb = [&](size_t base_offset, size_t total_new_all,
                                            Timer& pp_timer, double& last_log_ms) {
                    return [&, base_offset, total_new_all](size_t done_stage, size_t /*stage_tot*/) {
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

                if (reuse_prefix && is_chat) {
                    // Split right after the atomic `<|im_start|>` special token before the final
                    // `assistant\n<think>` suffix! Ending base_str on `<|im_start|>` (special token
                    // 248045) guarantees ZERO BPE merges with subsequent `\n`, `<tool_call>`, or `<think>`!
                    const std::string marker = "<|im_start|>assistant\n";
                    const size_t atomic_len = 12;  // strlen("<|im_start|>")
                    size_t mpos = prompt.rfind(marker);
                    if (mpos != std::string::npos && mpos + atomic_len < prompt.size()) {
                        std::string base_str = prompt.substr(0, mpos + atomic_len);
                        std::string tail_str = prompt.substr(mpos + atomic_len);
                        auto base_ids = model.tokenizer.encode(base_str);
                        auto tail_ids = model.tokenizer.encode(tail_str);

                        // Detect leading `<|im_start|>system\n...<|im_end|>\n` (system + tools block)
                        std::vector<int32_t> sys_ids;
                        size_t sys_end_char = 0;
                        const std::string sys_open = "<|im_start|>system\n";
                        const std::string sys_close = "<|im_end|>\n";
                        if (base_str.rfind(sys_open, 0) == 0) {
                            size_t send_p = base_str.find(sys_close);
                            if (send_p != std::string::npos) {
                                sys_end_char = send_p + sys_close.size();
                                auto cand_sys = model.tokenizer.encode(base_str.substr(0, sys_end_char));
                                if (cand_sys.size() >= kMinSlotTokens && is_exact_prefix(cand_sys, base_ids)) {
                                    sys_ids = std::move(cand_sys);
                                }
                            }
                        }

                        // Proactive static injected-context detection (e.g. coding harnesses inject
                        // AGENTS.md + runtime-context + skill-catalog BEFORE volatile time-context!)
                        std::vector<int32_t> learned_target_ids;
                        if (sys_end_char > 0 && base_str.size() > sys_end_char + 512) {
                            size_t tpos = std::string::npos;
                            for (const char* pat : {"time-context", "time_context", "current local time", "current time:", "current date:"}) {
                                size_t p = find_ci(base_str, pat, sys_end_char);
                                if (p != std::string::npos && (tpos == std::string::npos || p < tpos)) tpos = p;
                            }
                            if (tpos != std::string::npos && tpos > sys_end_char + 256) {
                                // Walk back to the start of the enclosing tag or newline for a clean boundary
                                size_t cut = tpos;
                                size_t nl = base_str.rfind('\n', tpos);
                                if (nl != std::string::npos && nl > sys_end_char) cut = nl + 1;
                                auto cand_l = model.tokenizer.encode(base_str.substr(0, cut));
                                if (cand_l.size() >= sys_ids.size() + 256 && is_exact_prefix(cand_l, base_ids)) {
                                    learned_target_ids = std::move(cand_l);
                                }
                            }
                        }

                        if (!base_ids.empty() && !tail_ids.empty()) {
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
                            if (is_exact_prefix(prefix_snap.tokens, base_ids) && prefix_snap.tokens.size() > best_len) {
                                best_kind = SrcKind::RamSnap;
                                best_len = prefix_snap.tokens.size();
                            }
                            for (size_t si = 0; si < chat_slots.size(); si++) {
                                if (is_exact_prefix(chat_slots[si].tokens, base_ids) &&
                                    chat_slots[si].tokens.size() > best_len) {
                                    best_kind = SrcKind::ChatSlot;
                                    best_len = chat_slots[si].tokens.size();
                                    best_slot_idx = si;
                                }
                            }
                            if (is_exact_prefix(learned_slot.tokens, base_ids) && learned_slot.tokens.size() > best_len) {
                                best_kind = SrcKind::LearnedSlot;
                                best_len = learned_slot.tokens.size();
                            }
                            if (is_exact_prefix(sys_slot.tokens, base_ids) && sys_slot.tokens.size() > best_len) {
                                best_kind = SrcKind::SysSlot;
                                best_len = sys_slot.tokens.size();
                            }

                            // Auto-learn shared harness prefix: if base_ids shares a much longer common
                            // prefix with any existing chat than best_len (e.g., identical workspace
                            // injections diverging only at a timestamp), checkpoint that exact prefix!
                            size_t best_lcp = 0;
                            if (!prefix_snap.tokens.empty()) {
                                best_lcp = std::max(best_lcp, common_prefix_len(prefix_snap.tokens, base_ids));
                            }
                            for (const auto& cs : chat_slots) {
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
                                engine.restore_snapshot(prefix_snap);
                                reused_tokens = prefix_snap.pos;
                            } else {
                                // Switching away from current active chat -> persist active chat to NVMe LRU slot!
                                if (prefix_snap.pos >= kMinSlotTokens) {
                                    bool already_saved = (sys_slot.tokens == prefix_snap.tokens) ||
                                                         (learned_slot.tokens == prefix_snap.tokens);
                                    for (const auto& cs : chat_slots) {
                                        if (cs.tokens == prefix_snap.tokens) { already_saved = true; break; }
                                    }
                                    if (!already_saved) {
                                        const size_t protected_idx = (best_kind == SrcKind::ChatSlot)
                                            ? best_slot_idx : size_t(-1);
                                        size_t target_idx = chat_slots.size();
                                        // Prefer updating an existing slot of the same chat (NEVER overwrite protected_idx!)
                                        for (size_t si = 0; si < chat_slots.size(); si++) {
                                            if (si == protected_idx) continue;
                                            if (is_exact_prefix(chat_slots[si].tokens, prefix_snap.tokens)) {
                                                target_idx = si;
                                                break;
                                            }
                                        }
                                        if (target_idx == chat_slots.size()) {
                                            if (chat_slots.size() < kMaxChatSlots) {
                                                SavedSlot ns;
                                                ns.path = (g_session_dir / (g_session_prefix + "slot_" +
                                                                            std::to_string(chat_slots.size()) + ".bin")).string();
                                                chat_slots.push_back(std::move(ns));
                                            } else {
                                                target_idx = (protected_idx == 0) ? 1 : 0;
                                                for (size_t si = 0; si < chat_slots.size(); si++) {
                                                    if (si == protected_idx) continue;
                                                    if (chat_slots[si].last_used < chat_slots[target_idx].last_used) {
                                                        target_idx = si;
                                                    }
                                                }
                                            }
                                        }
                                        Timer t_sv;
                                        engine.restore_snapshot(prefix_snap);
                                        if (engine.save_full_session(chat_slots[target_idx].path)) {
                                            chat_slots[target_idx].tokens = prefix_snap.tokens;
                                            chat_slots[target_idx].last_used = ++lru_clock;
                                            printf("[cache] saved chat slot #%zu (%u tokens) to NVMe in %.0fms\n",
                                                   target_idx, prefix_snap.pos, t_sv.ms());
                                            fflush(stdout);
                                        }
                                    }
                                }

                                if (best_kind == SrcKind::ChatSlot) {
                                    Timer t_rs;
                                    if (engine.restore_full_session(chat_slots[best_slot_idx].path)) {
                                        reused_tokens = engine.pos();
                                        chat_slots[best_slot_idx].last_used = ++lru_clock;
                                        prefix_snap = engine.save_snapshot();
                                        printf("[cache] restored chat slot #%zu (%u tokens) from NVMe in %.0fms\n",
                                               best_slot_idx, reused_tokens, t_rs.ms());
                                        fflush(stdout);
                                    } else {
                                        engine.reset();
                                        prefix_snap = {};
                                    }
                                } else if (best_kind == SrcKind::LearnedSlot) {
                                    Timer t_rs;
                                    if (engine.restore_full_session(learned_slot.path)) {
                                        reused_tokens = engine.pos();
                                        learned_slot.last_used = ++lru_clock;
                                        prefix_snap = engine.save_snapshot();
                                        printf("[cache] restored learned shared prefix (%u tokens) from NVMe in %.0fms\n",
                                               reused_tokens, t_rs.ms());
                                        fflush(stdout);
                                    } else {
                                        engine.reset();
                                        prefix_snap = {};
                                    }
                                } else if (best_kind == SrcKind::SysSlot) {
                                    Timer t_rs;
                                    if (engine.restore_full_session(sys_slot.path)) {
                                        reused_tokens = engine.pos();
                                        sys_slot.last_used = ++lru_clock;
                                        prefix_snap = engine.save_snapshot();
                                        printf("[cache] restored shared system+tools prefix (%u tokens) from NVMe in %.0fms\n",
                                               reused_tokens, t_rs.ms());
                                        fflush(stdout);
                                    } else {
                                        engine.reset();
                                        prefix_snap = {};
                                    }
                                } else {
                                    engine.reset();
                                    prefix_snap = {};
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
                            if (!sys_ids.empty() && sys_slot.tokens != sys_ids) {
                                if (engine.pos() < sys_ids.size()) {
                                    const size_t before_pos = engine.pos();
                                    auto cb_sys = make_progress_cb(done_so_far, total_new_all, t_pp, last_log_ms);
                                    (void)engine.prefill(sys_ids, true, nullptr, cb_sys, false);
                                    done_so_far += (engine.pos() - before_pos);
                                }
                                if (engine.pos() == sys_ids.size()) {
                                    Timer t_sv;
                                    if (engine.save_full_session(sys_slot.path)) {
                                        sys_slot.tokens = sys_ids;
                                        sys_slot.last_used = ++lru_clock;
                                        printf("[cache] saved shared system+tools prefix (%zu tokens) to NVMe in %.0fms\n",
                                               sys_ids.size(), t_sv.ms());
                                        fflush(stdout);
                                    }
                                }
                            }

                            // 3b. Auto-checkpoint learned static workspace prefix (AGENTS.md + skills before time-context)!
                            if (!learned_target_ids.empty() && learned_slot.tokens != learned_target_ids &&
                                learned_target_ids.size() > engine.pos()) {
                                const size_t before_pos = engine.pos();
                                auto cb_lrn = make_progress_cb(done_so_far, total_new_all, t_pp, last_log_ms);
                                (void)engine.prefill(learned_target_ids, true, nullptr, cb_lrn, false);
                                done_so_far += (engine.pos() - before_pos);
                                if (engine.pos() == learned_target_ids.size()) {
                                    Timer t_sv;
                                    if (engine.save_full_session(learned_slot.path)) {
                                        learned_slot.tokens = learned_target_ids;
                                        learned_slot.last_used = ++lru_clock;
                                        printf("[cache] saved learned shared prefix (%zu tokens) to NVMe in %.0fms\n",
                                               learned_target_ids.size(), t_sv.ms());
                                        fflush(stdout);
                                    }
                                }
                            }

                            // 4. Prefill remaining uncached delta of base_ids (no logits needed yet!)
                            if (base_ids.size() > engine.pos()) {
                                const size_t before_pos = engine.pos();
                                auto cb_base = make_progress_cb(done_so_far, total_new_all, t_pp, last_log_ms);
                                (void)engine.prefill(base_ids, true, nullptr, cb_base, false);
                                done_so_far += (engine.pos() - before_pos);
                            }
                            if (base_ids.size() >= 24) {
                                prefix_snap = engine.save_snapshot();
                            }

                            // 5. Prefill tiny `assistant\n<think>` tail and compute first output token logits!
                            prompt_ids = base_ids;
                            prompt_ids.insert(prompt_ids.end(), tail_ids.begin(), tail_ids.end());
                            auto cb_tail = make_progress_cb(done_so_far, total_new_all, t_pp, last_log_ms);
                            tok = engine.prefill(prompt_ids, true, greedy_fast ? nullptr : logits.data(), cb_tail, true);
                        }
                    }
                }
                if (tok < 0) {
                    if (prompt_ids.size() >= 256) {
                        printf("[req #%llu] prefilling %zu tokens...\n",
                               (unsigned long long)cur_req_id, prompt_ids.size());
                        fflush(stdout);
                    }
                    double last_log_ms = 0.0;
                    auto cb_raw = make_progress_cb(0, prompt_ids.size(), t_pp, last_log_ms);
                    tok = engine.prefill(prompt_ids, reuse_prefix, greedy_fast ? nullptr : logits.data(), cb_raw, true);
                }
                if (!greedy_fast) tok = sampler.sample(logits.data(), model.cfg.vocab, sp);
                const double pp_ms = t_pp.ms();

                const std::string cid = "chatcmpl-f8-" + std::to_string(++req_seq);
                const int64_t created = unix_now();
                const int32_t eos_id = model.tokenizer.eos_id;
                const int32_t eot_id = 248044;  // <|endoftext|>
                const int32_t think_end_id = 248069;  // </think>

                if (stream_out) send_sse_headers(cli);

                std::vector<int32_t> gen_ids;
                std::unordered_map<int32_t, uint32_t> seen;
                bool in_think = is_chat && thinking;
                bool in_tool_call = false;
                std::string full_gen;
                std::string utf8_pending;
                bool client_alive = true;

                auto emit_one_token = [&](int32_t tk) -> bool {
                    if (tk == eos_id || tk == eot_id || engine.pos() >= engine.max_ctx() - 1) return false;
                    if (int(gen_ids.size()) >= max_tokens) return false;
                    gen_ids.push_back(tk);
                    seen[tk]++;
                    std::string piece = model.tokenizer.decode({tk});
                    full_gen += piece;

                    // Check custom stop sequences
                    for (const auto& ss : stop_seqs) {
                        if (full_gen.size() >= ss.size() &&
                            full_gen.compare(full_gen.size() - ss.size(), ss.size(), ss) == 0) {
                            full_gen.resize(full_gen.size() - ss.size());
                            return false;
                        }
                    }

                    if (stream_out && client_alive) {
                        if (tk == think_end_id && in_think) {
                            utf8_pending.clear();
                            in_think = false;
                        } else if (piece.find("<tool_call>") != std::string::npos || in_tool_call) {
                            utf8_pending.clear();
                            in_tool_call = true;  // buffer tool_calls until end of generation
                        } else if (!piece.empty()) {
                            utf8_pending += piece;
                            const size_t ok_len = valid_utf8_prefix(utf8_pending);
                            if (ok_len > 0) {
                                std::string ready = utf8_pending.substr(0, ok_len);
                                utf8_pending.erase(0, ok_len);
                                std::ostringstream ev;
                                ev << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                   << created << ",\"model\":\"" << json_escape(cfg.model_alias)
                                   << "\",\"choices\":[{\"index\":0,\"delta\":{";
                                if (in_think) ev << "\"reasoning_content\":\"" << json_escape(ready) << "\"";
                                else ev << "\"content\":\"" << json_escape(ready) << "\"";
                                ev << "},\"finish_reason\":null}]}\n\n";
                                if (!send_str(cli, ev.str())) {
                                    client_alive = false;
                                    return false;
                                }
                            }
                        }
                    }
                    return true;
                };

                Timer t_tg;
                if (emit_one_token(tok)) {
                    while (int(gen_ids.size()) < max_tokens && client_alive) {
                        const uint32_t rem = uint32_t(max_tokens - int(gen_ids.size()));
                        std::vector<int32_t> batch_out;
                        if (engine.has_mtp() && rem >= 2) {
                            if (greedy_fast) {
                                batch_out = engine.forward_speculative_greedy(tok, std::min<uint32_t>(3u, rem));
                            } else if (sp.presence_penalty == 0.0f && sp.top_k <= 64) {
                                batch_out = engine.forward_speculative_topk(
                                    tok, std::min<uint32_t>(3u, rem),
                                    [&](uint32_t /*step*/, int32_t draft_id, const int32_t* ids,
                                        const float* vals, uint32_t nc) -> std::pair<bool, int32_t> {
                                        if (draft_id < 0) {
                                            return {false, sampler.sample_topk(ids, vals, nc, sp, nullptr)};
                                        }
                                        return sampler.verify_or_resample_topk(ids, vals, nc, draft_id, sp, nullptr);
                                    });
                            } else {
                                batch_out = engine.forward_speculative(
                                    tok, std::min<uint32_t>(3u, rem),
                                    [&](uint32_t /*step*/, int32_t draft_id, const float* lg) -> std::pair<bool, int32_t> {
                                        if (draft_id < 0) {
                                            return {false, sampler.sample(lg, model.cfg.vocab, sp, &seen)};
                                        }
                                        return sampler.verify_or_resample(lg, model.cfg.vocab, draft_id, sp, &seen);
                                    });
                            }
                        } else {
                            if (greedy_fast) {
                                batch_out.push_back(engine.forward_token(tok, true, nullptr));
                            } else {
                                engine.forward_token(tok, true, logits.data());
                                batch_out.push_back(sampler.sample(logits.data(), model.cfg.vocab, sp, &seen));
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

                printf("[req #%llu] prompt=%zu (cached=%u, new=%zu) @ %.1f tok/s (%.0fms) | gen=%zu @ %.2f tok/s | hit=%.1f%% | mtp_acc=%.1f%%\n",
                       (unsigned long long)req_seq, prompt_ids.size(), reused_tokens,
                       prompt_ids.size() - std::min<size_t>(reused_tokens, prompt_ids.size()),
                       pp_tps, pp_ms, gen_ids.size(), tg_tps, est.hit_rate(), est.mtp_accept_rate());
                fflush(stdout);

                if (is_chat) {
                    ParsedReply parsed = parse_qwen4_reply(full_gen, thinking);
                    const char* finish_reason = parsed.tool_calls.empty() ? "stop" : "tool_calls";
                    if (stream_out) {
                        if (!parsed.tool_calls.empty()) {
                            std::ostringstream tc_ev;
                            tc_ev << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                  << created << ",\"model\":\"" << json_escape(cfg.model_alias)
                                  << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[";
                            for (size_t i = 0; i < parsed.tool_calls.size(); i++) {
                                if (i) tc_ev << ",";
                                tc_ev << "{\"index\":" << i << ",\"id\":\"" << parsed.tool_calls[i].id
                                      << "\",\"type\":\"function\",\"function\":{\"name\":\""
                                      << json_escape(parsed.tool_calls[i].name)
                                      << "\",\"arguments\":\"" << json_escape(parsed.tool_calls[i].arguments_json) << "\"}}";
                            }
                            tc_ev << "]},\"finish_reason\":null}]}\n\n";
                            send_str(cli, tc_ev.str());
                        }
                        std::ostringstream fin;
                        fin << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                            << created << ",\"model\":\"" << json_escape(cfg.model_alias)
                            << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason
                            << "\"}],\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                            << ",\"completion_tokens\":" << gen_ids.size()
                            << ",\"total_tokens\":" << (prompt_ids.size() + gen_ids.size())
                            << ",\"prompt_tokens_details\":{\"cached_tokens\":" << reused_tokens << "}}}\n\n"
                            << "data: [DONE]\n\n";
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
                } else {
                    std::ostringstream resp;
                    resp << "{\"content\":\"" << json_escape(full_gen)
                         << "\",\"timings\":{\"prompt_n\":" << prompt_ids.size()
                         << ",\"prompt_per_second\":" << pp_tps
                         << ",\"predicted_n\":" << gen_ids.size()
                         << ",\"predicted_per_second\":" << tg_tps << "}}";
                    send_json(cli, 200, "OK", resp.str());
                }
            } catch (const std::exception& e) {
                std::string err = "{\"error\":{\"message\":\"" + json_escape(e.what()) + "\"}}";
                send_json(cli, 400, "Bad Request", err);
            }
            closesocket(cli);
            continue;
        }

        send_json(cli, 404, "Not Found", "{\"error\":\"not found\"}");
        closesocket(cli);
    }

    closesocket(srv);
    WSACleanup();
    return 0;
}

}  // namespace f8
