#pragma once
// Minimal zero-dependency OpenAI-compatible HTTP/1.1 + SSE server (Winsock2 / POSIX sockets)
// tailored for OpenAI-compatible coding agents and harnesses.
//
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions   (streaming SSE + non-streaming, Qwen4 template,
//                                <think> reasoning_content, <tool_call> parsing)
//   POST /completion            (llama.cpp-compatible raw prompt endpoint)

#include "model/cuda_engine.hpp"

#include <cstdint>
#include <string>

namespace f8 {

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string model_alias = "qwen4-35b-a3b";
    uint32_t max_ctx = 262144;
    bool enable_thinking = true;
    size_t max_chat_slots = 8;      // concurrent cached agent conversations (1..32)
    int64_t ram_slot_budget_mib = 0; // 0 = auto, >0 = explicit MiB, <0 = disabled (disk only)
    std::string session_dir;        // directory for session slot snapshots (empty = auto)
    std::string moe_profile_path;   // optional persistent warm MoE cache profile path
    bool auto_moe_profile = true;   // auto-derive path in temp flash8_sessions dir when empty
    std::string api_key;            // optional Bearer API key (or F8_API_KEY env var)
};

// Blocking server loop (returns 0 on clean shutdown, non-zero on bind error).
int run_openai_server(const Qwen4Model& model, Qwen4CudaEngine& engine,
                      const ServerConfig& cfg);

}  // namespace f8
