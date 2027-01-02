#pragma once
// Minimal zero-dependency OpenAI-compatible HTTP/1.1 + SSE server (Winsock2 / POSIX sockets)
// tailored for OpenAI-compatible coding agents and harnesses.
//
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions   (streaming SSE + non-streaming, Qwen4 & Muse-Glimmer templates,
//                                reasoning_content, XML / ATEM tool_calls parsing)
//   POST /completion            (llama.cpp-compatible raw prompt endpoint)

#include "format/tokenizer.hpp"
#include "model/cuda_engine.hpp"
#include "model/engine.hpp"

#include <cstdint>
#include <string>

namespace f8 {

enum class ModelArchKind : uint8_t {
    Qwen4 = 0,
    MuseGlimmer = 1,
};

struct ServerModelInfo {
    ModelArchKind arch = ModelArchKind::Qwen4;
    const Tokenizer* tokenizer = nullptr;
    uint32_t vocab = 0;
};

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string model_alias = "qwen4-35b-a3b";
    uint32_t max_ctx = 262144;
    bool enable_thinking = true;
    size_t max_chat_slots = 8;       // concurrent cached agent conversations (1..32)
    int64_t ram_slot_budget_mib = 0; // 0 = auto, >0 = explicit MiB, <0 = disabled (disk only)
    std::string session_dir;         // directory for session slot snapshots (empty = auto)
    std::string moe_profile_path;    // optional persistent warm MoE cache profile path
    bool auto_moe_profile = true;    // auto-derive path in temp flash8_sessions dir when empty
    std::string api_key;             // optional Bearer API key (or F8_API_KEY env var)
};

// Architecture-agnostic blocking server loop (returns 0 on clean shutdown, non-zero on bind error).
int run_openai_server(const ServerModelInfo& model_info, InferenceEngine& engine,
                      const ServerConfig& cfg);

// Convenience overload for Qwen4 callers.
inline int run_openai_server(const Qwen4Model& model, Qwen4CudaEngine& engine,
                             const ServerConfig& cfg) {
    ServerModelInfo info;
    info.arch = ModelArchKind::Qwen4;
    info.tokenizer = &model.tokenizer;
    info.vocab = model.cfg.vocab;
    return run_openai_server(info, engine, cfg);
}

}  // namespace f8
