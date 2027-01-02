// flash8_server <model.gguf> [--ctx 262144] [--port 8080] [--host 127.0.0.1]
//               [--threads 12] [--alias qwen4-35b-a3b] [--no-think]
//               [--headroom 830] [--cache-mib 0] [--mtp-depth 2]
//               [--slots 8] [--ram-slots-mib 0] [--session-dir <path>]
//               [--moe-profile <path> | --no-moe-profile]
#include "core/common.hpp"
#include "model/cuda_engine.hpp"
#include "model/muse_cuda_engine.hpp"
#include "server/http_server.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>

using namespace f8;

static std::string default_moe_profile_path(const std::string& model_path,
                                            const ModelConfig& cfg) {
    std::error_code ec;
    auto dir = std::filesystem::temp_directory_path(ec) / "flash8_sessions";
    std::filesystem::create_directories(dir, ec);
    uint64_t h = 1469598103934665603ull;
    auto mix_bytes = [&](const void* data, size_t len) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < len; i++) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
    };
    const std::string fname = std::filesystem::path(model_path).filename().string();
    mix_bytes(fname.data(), fname.size());
    std::error_code fsec;
    const uint64_t fsz = std::filesystem::file_size(model_path, fsec);
    if (!fsec) mix_bytes(&fsz, sizeof(fsz));
    const uint32_t meta[4] = {cfg.n_layers, cfg.hidden, cfg.vocab, cfg.moe.n_experts};
    mix_bytes(meta, sizeof(meta));
    char hex[40];
    snprintf(hex, sizeof(hex), "moe_profile_%016llx.bin",
             static_cast<unsigned long long>(h));
    return (dir / hex).string();
}

static void usage() {
    fprintf(stderr,
            "usage: flash8_server <model.gguf> [options]\n"
            "  --ctx <n>            max context tokens (default 262144)\n"
            "  --port <n>           HTTP port (default 8080)\n"
            "  --host <ip>          bind host (default 127.0.0.1)\n"
            "  --threads <n>        CPU MoE threads (default 12)\n"
            "  --alias <name>       model id exposed in /v1/models (auto by architecture)\n"
            "  --headroom <mib>     VRAM headroom MiB below WDDM limit (default 830)\n"
            "  --cache-mib <mib>    cap VRAM MoE expert cache (default 0 = auto)\n"
            "  --draft <path>       DFlash-2 speculative drafter GGUF (or F8_DRAFT_PATH env)\n"
            "  --p-min <float>      optional DFlash-2 lattice confidence cutoff (default 0)\n"
            "  --mtp-depth <n>      draft depth: 0..7 for Qwen4 MTP, 0..15 for DFlash-2 (0=off)\n"
            "  --no-mtp             disable speculative decoding\n"
            "  --kv-type <type>     KV cache quant: q8_0 or q4_0 (default q8_0, or F8_KV_TYPE)\n"
            "  --slots <n>          concurrent cached conversation slots 1..32 (default 8)\n"
            "  --ram-slots-mib <n>  in-RAM session slot budget MiB (0=auto, <0=disk only)\n"
            "  --no-ram-slots       disable in-RAM session slots (disk/tmpfs only)\n"
            "  --session-dir <path> session snapshot directory (auto /dev/shm on Linux)\n"
            "  --moe-profile <path> persistent warm MoE cache profile file\n"
            "  --no-moe-profile     disable auto warm MoE cache profile load/save\n"
            "  --api-key <secret>   require Authorization: Bearer <secret> (or F8_API_KEY env)\n"
            "  --ple <path>         external PLE/Engram GGUF table override (or F8_PLE_PATH env)\n"
            "  --no-think           disable high/xhigh reasoning by default\n");
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }
    std::string model_path;
    std::string ple_path;
    bool kv_type_set = false;
    bool alias_set = false;
    bool mtp_depth_set = false;
    CudaEngineConfig ecfg;
    ServerConfig scfg;

    auto parse_kv_type = [](const std::string& raw, KvQuantType& out) -> bool {
        std::string s = raw;
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char c) { return char(std::tolower(c)); });
        if (s == "q8_0" || s == "q8") { out = KvQuantType::Q8_0; return true; }
        if (s == "q4_0" || s == "q4") { out = KvQuantType::Q4_0; return true; }
        return false;
    };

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
            alias_set = true;
        } else if (a == "--headroom" && i + 1 < argc) {
            ecfg.vram_headroom_mib = uint32_t(std::atoi(argv[++i]));
        } else if (a == "--cache-mib" && i + 1 < argc) {
            ecfg.max_moe_cache_mib = uint32_t(std::atoi(argv[++i]));
        } else if (a == "--draft" && i + 1 < argc) {
            ecfg.draft_path = argv[++i];
        } else if (a == "--p-min" && i + 1 < argc) {
            ecfg.dflash_p_min = std::max(0.0f, float(std::atof(argv[++i])));
        } else if (a == "--mtp-depth" && i + 1 < argc) {
            int d = std::atoi(argv[++i]);
            mtp_depth_set = true;
            if (d <= 0) {
                ecfg.enable_mtp = false;
                ecfg.mtp_draft_steps = 0;
            } else {
                ecfg.enable_mtp = true;
                ecfg.mtp_draft_steps = uint32_t(d > 15 ? 15 : d);
            }
        } else if (a == "--kv-type" && i + 1 < argc) {
            std::string kt = argv[++i];
            if (!parse_kv_type(kt, ecfg.kv_type)) {
                fprintf(stderr, "invalid --kv-type '%s' (expected q8_0 or q4_0)\n", kt.c_str());
                return 1;
            }
            kv_type_set = true;
        } else if (a == "--no-mtp") {
            ecfg.enable_mtp = false;
            ecfg.mtp_draft_steps = 0;
            mtp_depth_set = true;
        } else if (a == "--slots" && i + 1 < argc) {
            int n = std::atoi(argv[++i]);
            if (n < 1) n = 1;
            if (n > 32) n = 32;
            scfg.max_chat_slots = size_t(n);
        } else if (a == "--ram-slots-mib" && i + 1 < argc) {
            scfg.ram_slot_budget_mib = int64_t(std::strtoll(argv[++i], nullptr, 10));
        } else if (a == "--no-ram-slots") {
            scfg.ram_slot_budget_mib = -1;
        } else if (a == "--session-dir" && i + 1 < argc) {
            scfg.session_dir = argv[++i];
        } else if (a == "--moe-profile" && i + 1 < argc) {
            scfg.moe_profile_path = argv[++i];
            scfg.auto_moe_profile = true;
        } else if (a == "--no-moe-profile") {
            scfg.auto_moe_profile = false;
            scfg.moe_profile_path.clear();
        } else if (a == "--api-key" && i + 1 < argc) {
            scfg.api_key = argv[++i];
        } else if (a == "--ple" && i + 1 < argc) {
            ple_path = argv[++i];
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
    if (scfg.api_key.empty()) {
        if (const char* env_key = std::getenv("F8_API_KEY"); env_key && env_key[0] != '\0') {
            scfg.api_key = env_key;
        }
    }
    if (ple_path.empty()) {
        if (const char* env_ple = std::getenv("F8_PLE_PATH"); env_ple && env_ple[0] != '\0') {
            ple_path = env_ple;
        }
    }
    if (ecfg.draft_path.empty()) {
        if (const char* env_dft = std::getenv("F8_DRAFT_PATH"); env_dft && env_dft[0] != '\0') {
            ecfg.draft_path = env_dft;
        }
    }
    if (!kv_type_set) {
        if (const char* env_kv = std::getenv("F8_KV_TYPE"); env_kv && env_kv[0] != '\0') {
            if (!parse_kv_type(env_kv, ecfg.kv_type)) {
                fprintf(stderr, "invalid F8_KV_TYPE '%s' (expected q8_0 or q4_0)\n", env_kv);
                return 1;
            }
        }
    }

    try {
        Timer t0;
        printf("[flash8] loading %s ...\n", model_path.c_str());
        fflush(stdout);

        std::string arch;
        {
            GgufFile probe(model_path);
            arch = probe.arch();
        }

        if (arch == "muse-glimmer") {
            if (!alias_set) scfg.model_alias = "muse-glimmer-1.5-30b";
            scfg.auto_moe_profile = false;
            scfg.moe_profile_path.clear();

            MuseModel model = MuseModel::load(model_path, true);
            printf("[flash8] GGUF parsed in %.0f ms (arch=muse-glimmer, shards=%u)\n%s",
                   t0.ms(), model.gguf->shard_count(), describe(model.cfg).c_str());

            std::unique_ptr<DFlashModel> dflash;
            if (!ecfg.draft_path.empty() && ecfg.enable_mtp) {
                Timer td;
                dflash = std::make_unique<DFlashModel>(DFlashModel::load(ecfg.draft_path));
                printf("[flash8] DFlash-2 drafter parsed in %.0f ms: %s\n%s",
                       td.ms(), ecfg.draft_path.c_str(), describe(dflash->cfg).c_str());
                if (!mtp_depth_set) {
                    ecfg.mtp_draft_steps = dflash->cfg.block_size > 1 ? (dflash->cfg.block_size - 1u) : 15u;
                }
            } else if (!mtp_depth_set) {
                ecfg.mtp_draft_steps = 4u;  // N-gram suffix drafter default
            }
            fflush(stdout);

            Timer t1;
            MuseGlimmerCudaEngine engine(model, ecfg, dflash.get());
            auto st = engine.stats();
            std::string spec_label = "off";
            if (engine.has_dflash()) {
                spec_label = "DFlash-2 block=" + std::to_string(dflash->cfg.block_size) +
                             " depth=" + std::to_string(ecfg.mtp_draft_steps);
            } else if (engine.has_mtp()) {
                spec_label = "ngram depth=" + std::to_string(ecfg.mtp_draft_steps);
            }
            printf("[flash8] Muse-Glimmer CUDA engine ready in %.0f ms | ctx=%u | kv=%s | spec=%s | VRAM=%.0f MiB (free %.0f MiB)\n",
                   t1.ms(), ecfg.max_ctx,
                   ecfg.kv_type == KvQuantType::Q4_0 ? "Q4_0" : "Q8_0",
                   spec_label.c_str(),
                   double(st.vram_used_bytes) / (1024.0 * 1024.0),
                   double(st.vram_free_bytes) / (1024.0 * 1024.0));
            fflush(stdout);

            ServerModelInfo minfo;
            minfo.arch = ModelArchKind::MuseGlimmer;
            minfo.tokenizer = &model.tokenizer;
            minfo.vocab = model.cfg.vocab;
            return run_openai_server(minfo, engine, scfg);
        }

        // Default path: Qwen4-35B-A3B
        if (ecfg.mtp_draft_steps > 7u) ecfg.mtp_draft_steps = 7u;
        if (!ple_path.empty()) {
            printf("[flash8] external PLE/Engram table: %s\n", ple_path.c_str());
        }
        fflush(stdout);
        Qwen4Model model = Qwen4Model::load(model_path, true, ple_path);
        const TypeLayout* ple_lay = model.per_layer_token_embd.valid()
            ? ggml_layout(model.per_layer_token_embd.type) : nullptr;
        printf("[flash8] GGUF parsed in %.0f ms (shards=%u, engram=%s)\n%s",
               t0.ms(), model.gguf->shard_count(),
               ple_lay ? ple_lay->name : "none",
               describe(model.cfg).c_str());

        Timer t1;
        Qwen4CudaEngine engine(model, ecfg);
        if (scfg.auto_moe_profile && scfg.moe_profile_path.empty()) {
            scfg.moe_profile_path = default_moe_profile_path(model_path, model.cfg);
        }
        if (!scfg.moe_profile_path.empty()) {
            Timer t_mp;
            if (engine.load_moe_profile(scfg.moe_profile_path)) {
                printf("[flash8] loaded warm MoE cache profile %s in %.0f ms\n",
                       scfg.moe_profile_path.c_str(), t_mp.ms());
                fflush(stdout);
            }
        }
        auto st = engine.stats();
        printf("[flash8] CUDA+Hybrid engine ready in %.0f ms | ctx=%u | kv=%s | threads=%u | MTP=%s | VRAM=%.0f MiB (free %.0f MiB) | MoE cache=%u slots/layer (%u experts)\n",
               t1.ms(), ecfg.max_ctx,
               ecfg.kv_type == KvQuantType::Q4_0 ? "Q4_0" : "Q8_0",
               ecfg.cpu_threads,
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
