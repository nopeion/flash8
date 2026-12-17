// flash8_server <model.gguf> [--ctx 262144] [--port 8080] [--host 127.0.0.1]
//               [--threads 12] [--alias qwen4-35b-a3b] [--no-think]
//               [--headroom 830] [--cache-mib 0] [--mtp-depth 2]
#include "core/common.hpp"
#include "model/cuda_engine.hpp"
#include "server/http_server.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace f8;

static void usage() {
    fprintf(stderr,
            "usage: flash8_server <model.gguf> [options]\n"
            "  --ctx <n>         max context tokens (default 262144)\n"
            "  --port <n>        HTTP port (default 8080)\n"
            "  --host <ip>       bind host (default 127.0.0.1)\n"
            "  --threads <n>     CPU MoE threads (default 12)\n"
            "  --alias <name>    model id exposed in /v1/models (default qwen4-35b-a3b)\n"
            "  --headroom <mib>  VRAM headroom MiB below WDDM limit (default 830)\n"
            "  --cache-mib <mib> cap VRAM MoE expert cache (default 0 = auto)\n"
            "  --mtp-depth <n>   native blk.40 MTP draft depth 0..3 (default 2, 0=off)\n"
            "  --no-mtp          disable native blk.40 MTP speculative decoding\n"
            "  --no-think        disable <think> prefix by default\n");
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }
    std::string model_path;
    CudaEngineConfig ecfg;
    ServerConfig scfg;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) {
            ecfg.max_ctx = uint32_t(std::atoi(argv[++i]));
            scfg.max_ctx = ecfg.max_ctx;
        } else if (a == "--port" && i + 1 < argc) {
            scfg.port = uint16_t(std::atoi(argv[++i]));
        } else if (a == "--host" && i + 1 < argc) {
            scfg.host = argv[++i];
        } else if (a == "--threads" && i + 1 < argc) {
            ecfg.cpu_threads = uint32_t(std::atoi(argv[++i]));
        } else if (a == "--alias" && i + 1 < argc) {
            scfg.model_alias = argv[++i];
        } else if (a == "--headroom" && i + 1 < argc) {
            ecfg.vram_headroom_mib = uint32_t(std::atoi(argv[++i]));
        } else if (a == "--cache-mib" && i + 1 < argc) {
            ecfg.max_moe_cache_mib = uint32_t(std::atoi(argv[++i]));
        } else if (a == "--mtp-depth" && i + 1 < argc) {
            int d = std::atoi(argv[++i]);
            if (d <= 0) {
                ecfg.enable_mtp = false;
                ecfg.mtp_draft_steps = 0;
            } else {
                ecfg.enable_mtp = true;
                ecfg.mtp_draft_steps = uint32_t(d > 3 ? 3 : d);
            }
        } else if (a == "--no-mtp") {
            ecfg.enable_mtp = false;
            ecfg.mtp_draft_steps = 0;
        } else if (a == "--no-think") {
            scfg.enable_thinking = false;
        } else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else if (a[0] != '-' && model_path.empty()) {
            model_path = a;
        }
    }

    if (model_path.empty()) { usage(); return 1; }

    try {
        Timer t0;
        printf("[flash8] loading %s ...\n", model_path.c_str());
        fflush(stdout);
        Qwen4Model model = Qwen4Model::load(model_path, true);
        printf("[flash8] GGUF parsed in %.0f ms\n%s", t0.ms(), describe(model.cfg).c_str());

        Timer t1;
        Qwen4CudaEngine engine(model, ecfg);
        auto st = engine.stats();
        printf("[flash8] CUDA+Hybrid engine ready in %.0f ms | ctx=%u | threads=%u | MTP=%s | VRAM=%.0f MiB (free %.0f MiB) | MoE cache=%u slots/layer (%u experts)\n",
               t1.ms(), ecfg.max_ctx, ecfg.cpu_threads,
               engine.has_mtp() ? ("blk.40 depth=" + std::to_string(ecfg.mtp_draft_steps)).c_str() : "off",
               double(st.vram_used_bytes) / (1024.0 * 1024.0),
               double(st.vram_free_bytes) / (1024.0 * 1024.0),
               st.slots_per_layer, st.cached_experts_total);
        fflush(stdout);

        return run_openai_server(model, engine, scfg);
    } catch (const std::exception& e) {
        fprintf(stderr, "[flash8] FATAL: %s\n", e.what());
        return 1;
    }
}
