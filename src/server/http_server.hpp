#pragma once
// Minimal zero-dependency OpenAI-compatible HTTP/1.1 + SSE server (Winsock2)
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
};

// Blocking server loop (returns 0 on clean shutdown, non-zero on bind error).
int run_openai_server(const Qwen4Model& model, Qwen4CudaEngine& engine,
                      const ServerConfig& cfg);

}  // namespace f8
