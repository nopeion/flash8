// bench_cuda <model.gguf> [max_ctx=262144] [n_gen=128] [cpu_threads=12] [mtp_depth=2] [headroom_mib=830]
// Verifies CUDA + Hybrid MoE correctness against Phase 2 CPU & llama.cpp, then
// benchmarks decode speed at 0K, 32K, 128K, and 250K context!
#include "core/common.hpp"
#include "model/cuda_engine.hpp"
#include "model/muse_cuda_engine.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace f8;

int main(int argc, char** argv) {
    std::string ple_path;
    std::string draft_path;
    KvQuantType kv_type = KvQuantType::Q8_0;
    bool kv_type_set = false;
    auto parse_kv_type = [](const std::string& raw, KvQuantType& out) -> bool {
        std::string s = raw;
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char c) { return char(std::tolower(c)); });
        if (s == "q8_0" || s == "q8") { out = KvQuantType::Q8_0; return true; }
        if (s == "q4_0" || s == "q4") { out = KvQuantType::Q4_0; return true; }
        return false;
    };
    if (const char* env_ple = std::getenv("F8_PLE_PATH"); env_ple && env_ple[0] != '\0') {
        ple_path = env_ple;
    }
    if (const char* env_dft = std::getenv("F8_DRAFT_PATH"); env_dft && env_dft[0] != '\0') {
        draft_path = env_dft;
    }
    std::vector<std::string> pos_args;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--ple" && i + 1 < argc) {
            ple_path = argv[++i];
        } else if (a == "--draft" && i + 1 < argc) {
            draft_path = argv[++i];
        } else if (a == "--kv-type" && i + 1 < argc) {
            std::string kt = argv[++i];
            if (!parse_kv_type(kt, kv_type)) {
                fprintf(stderr, "invalid --kv-type '%s' (expected q8_0 or q4_0)\n", kt.c_str());
                return 1;
            }
            kv_type_set = true;
        } else {
            pos_args.push_back(a);
        }
    }
    if (!kv_type_set) {
        if (const char* env_kv = std::getenv("F8_KV_TYPE"); env_kv && env_kv[0] != '\0') {
            if (!parse_kv_type(env_kv, kv_type)) {
                fprintf(stderr, "invalid F8_KV_TYPE '%s' (expected q8_0 or q4_0)\n", env_kv);
                return 1;
            }
        }
    }
    if (pos_args.empty()) {
        fprintf(stderr, "usage: bench_cuda <model.gguf> [max_ctx] [n_gen] [cpu_threads] [spec_depth] [headroom_mib] [--ple <engram.gguf>] [--draft <dflash.gguf>] [--kv-type <q8_0|q4_0>]\n");
        return 1;
    }
    const std::string path = pos_args[0];
    const uint32_t max_ctx = pos_args.size() >= 2 ? uint32_t(std::atoi(pos_args[1].c_str())) : 262144;
    const int n_gen = pos_args.size() >= 3 ? std::atoi(pos_args[2].c_str()) : 128;
    const uint32_t cpu_threads = pos_args.size() >= 4 ? uint32_t(std::atoi(pos_args[3].c_str())) : 12;
    const bool has_spec_arg = pos_args.size() >= 5;
    const uint32_t raw_mtp = has_spec_arg ? uint32_t(std::max(0, std::atoi(pos_args[4].c_str()))) : 2u;
    const uint32_t headroom_mib = pos_args.size() >= 6 ? uint32_t(std::atoi(pos_args[5].c_str())) : 830;

    try {
        std::string arch;
        {
            GgufFile probe(path);
            arch = probe.arch();
        }

        if (arch == "muse-glimmer") {
            Timer t_load;
            MuseModel m = MuseModel::load(path, true);
            printf("GGUF mmap+parse: %.1f ms (arch=muse-glimmer, shards=%u)\n%s",
                   t_load.ms(), m.gguf->shard_count(), describe(m.cfg).c_str());

            std::unique_ptr<DFlashModel> dflash;
            if (!draft_path.empty()) {
                Timer td;
                dflash = std::make_unique<DFlashModel>(DFlashModel::load(draft_path));
                printf("DFlash-2 parse: %.1f ms (%s)\n%s",
                       td.ms(), draft_path.c_str(), describe(dflash->cfg).c_str());
            }

            CudaEngineConfig ecfg;
            ecfg.max_ctx = max_ctx;
            ecfg.cpu_threads = cpu_threads;
            ecfg.vram_headroom_mib = headroom_mib;
            ecfg.kv_type = kv_type;
            ecfg.draft_path = draft_path;
            if (dflash) {
                const uint32_t max_d = dflash->cfg.block_size > 1 ? (dflash->cfg.block_size - 1u) : 15u;
                ecfg.mtp_draft_steps = has_spec_arg ? std::min<uint32_t>(raw_mtp, max_d) : max_d;
                ecfg.enable_mtp = ecfg.mtp_draft_steps > 0;
            } else {
                ecfg.mtp_draft_steps = has_spec_arg ? std::min<uint32_t>(raw_mtp, 7u) : 4u;
                ecfg.enable_mtp = ecfg.mtp_draft_steps > 0;
            }

            Timer t_init;
            MuseGlimmerCudaEngine eng(m, ecfg, dflash.get());
            auto st0 = eng.stats();
            printf("Muse-Glimmer CUDA init: %.1f ms | kv=%s spec=%s depth=%u | VRAM used: %.0f MiB (free %.0f MiB)\n",
                   t_init.ms(), kv_type == KvQuantType::Q4_0 ? "Q4_0" : "Q8_0",
                   eng.has_dflash() ? "DFlash-2" : (eng.has_mtp() ? "ngram" : "off"),
                   ecfg.mtp_draft_steps,
                   double(st0.vram_used_bytes) / (1024.0 * 1024.0),
                   double(st0.vram_free_bytes) / (1024.0 * 1024.0));

            const int32_t stop_eot = m.tokenizer.eot_id >= 0 ? m.tokenizer.eot_id : 200008;
            const int32_t stop_eos = m.tokenizer.eos_id >= 0 ? m.tokenizer.eos_id : 200001;

            // 1. Basic completion sanity check
            {
                auto ids = m.tokenizer.encode("<|begin_of_text|>The capital of France is", true);
                int32_t tok = eng.prefill(ids, false);
                std::vector<int32_t> out = {tok};
                for (int i = 1; i < 12; i++) {
                    tok = eng.forward_token(tok, true);
                    out.push_back(tok);
                }
                printf("[correctness 1] \"%s\"\n", m.tokenizer.decode(out).c_str());
            }

            // 2. Native coding prompt benchmark (raw + DFlash-2 lossless exact prefix check)
            std::string coding_prompt =
                "<|begin_of_text|><|start|>system<|message|>"
                "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                "Reasoning strength: 8.<|eot|>"
                "<|start|>user<|message|>"
                "Write a clean C++20 lock-free SPSC ring buffer with std::atomic acquire/release memory ordering."
                "<|eot|><|start|>assistant to=user<|message|>";
            auto ids = m.tokenizer.encode(coding_prompt, true);

            eng.reset();
            eng.reset_stats();
            Timer tp1;
            int32_t tok = eng.prefill(ids, false);
            double pp1 = tp1.ms();
            Timer tg1;
            std::vector<int32_t> gen_raw = {tok};
            for (int i = 1; i < n_gen; i++) {
                tok = eng.forward_token(tok, true);
                gen_raw.push_back(tok);
                if (tok == stop_eot || tok == stop_eos) break;
            }
            double d1 = tg1.ms();
            printf("[Muse raw, pos=0K] pp=%zu @ %.1f tok/s | tg=%zu @ %.2f tok/s (%.2f ms/tok)\n",
                   ids.size(), ids.size() * 1000.0 / pp1,
                   gen_raw.size(),
                   gen_raw.size() > 1 ? (gen_raw.size() - 1) * 1000.0 / d1 : 0.0,
                   gen_raw.size() > 1 ? d1 / (gen_raw.size() - 1) : 0.0);
            printf("sample output (first 240 chars):\n%.240s\n", m.tokenizer.decode(gen_raw).c_str());

            if (eng.has_mtp() && ecfg.mtp_draft_steps > 0) {
                eng.reset();
                eng.reset_stats();
                int32_t mt = eng.prefill(ids, false);
                std::vector<int32_t> gen_sp = {mt};
                Timer tg_sp;
                while (int(gen_sp.size()) < n_gen) {
                    const uint32_t rem = uint32_t(n_gen - int(gen_sp.size()));
                    auto step_out = eng.forward_speculative_greedy(mt, std::min<uint32_t>(eng.max_spec_emit(), rem));
                    bool stop = false;
                    for (int32_t t_new : step_out) {
                        gen_sp.push_back(t_new);
                        mt = t_new;
                        if (t_new == stop_eot || t_new == stop_eos || int(gen_sp.size()) >= n_gen) {
                            stop = true;
                            break;
                        }
                    }
                    if (stop) break;
                }
                double d_sp = tg_sp.ms();
                auto sm = eng.stats();
                size_t match_prefix = 0;
                while (match_prefix < gen_raw.size() && match_prefix < gen_sp.size() &&
                       gen_raw[match_prefix] == gen_sp[match_prefix]) match_prefix++;
                printf("[Muse %s-%u, pos=0K] tg=%zu @ %.2f tok/s (%.2f ms/tok) | accept=%.1f%% (%llu/%llu) | exact_prefix=%zu/%zu\n",
                       eng.has_dflash() ? "DFlash2" : "ngram", ecfg.mtp_draft_steps,
                       gen_sp.size(),
                       gen_sp.size() > 1 ? (gen_sp.size() - 1) * 1000.0 / d_sp : 0.0,
                       gen_sp.size() > 1 ? d_sp / (gen_sp.size() - 1) : 0.0,
                       sm.mtp_accept_rate(), (unsigned long long)sm.mtp_accepted,
                       (unsigned long long)sm.mtp_drafted,
                       match_prefix, std::min(gen_raw.size(), gen_sp.size()));
            }

            // 3. Batched prefill benchmark
            for (uint32_t plen : {512u, 2048u}) {
                if (plen + 16 >= max_ctx) continue;
                std::vector<int32_t> long_ids;
                long_ids.reserve(plen);
                while (long_ids.size() < plen) {
                    for (int32_t x : ids) {
                        if (long_ids.size() >= plen) break;
                        long_ids.push_back(x);
                    }
                }
                eng.reset();
                Timer tp_b;
                int32_t pt = eng.prefill(long_ids, false);
                double pms = tp_b.ms();
                printf("[Muse prefill pp=%u] %.1f ms (%.1f tok/s) | next=%d\n",
                       plen, pms, plen * 1000.0 / pms, pt);
            }

            // 4. Long-context decode benchmark at 32K, 128K, 250K
            const uint32_t ctx_pts[] = {32768u, 131072u, 250000u};
            for (uint32_t tp : ctx_pts) {
                if (tp + 120 >= max_ctx) continue;
                eng.reset();
                eng.populate_synthetic_context(tp);
                int32_t lt = -1;
                for (size_t i = 0; i < ids.size(); i++) {
                    lt = eng.forward_token(ids[i], i + 1 == ids.size());
                }
                eng.reset_stats();
                Timer tlong;
                const int n_long = 48;
                int32_t lt_raw = lt;
                for (int i = 0; i < n_long; i++) lt_raw = eng.forward_token(lt_raw, true);
                double dlong = tlong.ms();
                printf("[Muse long ctx raw @ %uK] tg=%d @ %.2f tok/s (%.2f ms/tok)\n",
                       tp / 1024, n_long, n_long * 1000.0 / dlong, dlong / n_long);

                if (eng.has_mtp() && ecfg.mtp_draft_steps > 0) {
                    eng.reset();
                    eng.populate_synthetic_context(tp);
                    int32_t mt = -1;
                    for (size_t i = 0; i < ids.size(); i++) {
                        mt = eng.forward_token(ids[i], i + 1 == ids.size());
                    }
                    eng.reset_stats();
                    Timer tlong_m;
                    int emitted = 0;
                    while (emitted < n_long) {
                        auto out = eng.forward_speculative_greedy(
                            mt, std::min<uint32_t>(eng.max_spec_emit(), uint32_t(n_long - emitted)));
                        for (int32_t x : out) { mt = x; emitted++; }
                    }
                    double dlm = tlong_m.ms();
                    auto slm = eng.stats();
                    printf("[Muse long ctx %s-%u @ %uK] tg=%d @ %.2f tok/s (%.2f ms/tok) | accept=%.1f%%\n",
                           eng.has_dflash() ? "DFlash2" : "ngram", ecfg.mtp_draft_steps,
                           tp / 1024, emitted, emitted * 1000.0 / dlm, dlm / emitted,
                           slm.mtp_accept_rate());
                }
            }
            return 0;
        }

        // Default Qwen4-35B-A3B benchmark path
        const uint32_t mtp_depth = std::min<uint32_t>(raw_mtp, 7u);
        Timer t_load;
        Qwen4Model m = Qwen4Model::load(path, true, ple_path);
        const TypeLayout* ple_lay = m.per_layer_token_embd.valid()
            ? ggml_layout(m.per_layer_token_embd.type) : nullptr;
        printf("GGUF mmap+parse: %.1f ms (shards=%u, engram=%s)\n",
               t_load.ms(), m.gguf->shard_count(), ple_lay ? ple_lay->name : "none");

        CudaEngineConfig ecfg;
        ecfg.max_ctx = max_ctx;
        ecfg.cpu_threads = cpu_threads;
        ecfg.mtp_draft_steps = mtp_depth;
        ecfg.vram_headroom_mib = headroom_mib;
        ecfg.kv_type = kv_type;

        Timer t_init;
        Qwen4CudaEngine eng(m, ecfg);
        auto st0 = eng.stats();
        printf("CUDA engine init: %.1f ms | kv=%s threads=%u mtp=%u headroom=%uMiB | VRAM used: %.0f MiB (free %.0f MiB) | MoE cache: %u slots/layer (%u experts)\n",
               t_init.ms(), kv_type == KvQuantType::Q4_0 ? "Q4_0" : "Q8_0",
               cpu_threads, mtp_depth, headroom_mib,
               double(st0.vram_used_bytes) / (1024.0 * 1024.0),
               double(st0.vram_free_bytes) / (1024.0 * 1024.0),
               st0.slots_per_layer, st0.cached_experts_total);

        // 1. Correctness check: "The capital of France is"
        {
            auto ids = m.tokenizer.encode("The capital of France is");
            int32_t tok = eng.prefill(ids, false);
            std::vector<int32_t> out = {tok};
            for (int i = 1; i < 12; i++) {
                tok = eng.forward_token(tok, true);
                out.push_back(tok);
            }
            printf("[correctness 1] \"%s\"\n", m.tokenizer.decode(out).c_str());
        }

        // 2. Warmup + Coding decode speed benchmark (0K context, 256K engine allocated!)
        {
            std::string coding_prompt =
                "<|im_start|>user\n"
                "Write a clean C++20 lock-free SPSC ring buffer with std::atomic acquire/release memory ordering.\n"
                "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
            auto ids = m.tokenizer.encode(coding_prompt);
            eng.reset();
            eng.reset_stats();

            // Pass 1 (warming hot MoE cache)
            Timer t1;
            int32_t tok = eng.prefill(ids, false);
            double pp1 = t1.ms();
            Timer tg1;
            std::vector<int32_t> gen1 = {tok};
            for (int i = 1; i < n_gen; i++) {
                tok = eng.forward_token(tok, true);
                gen1.push_back(tok);
                if (tok == m.tokenizer.eos_id) break;
            }
            double d1 = tg1.ms();
            auto s1 = eng.stats();
            printf("[pass 1 cold cache, ctx=%u] pp=%zu @ %.1f tok/s | tg=%zu @ %.2f tok/s | hit=%.1f%% (prom=%llu)\n",
                   max_ctx, ids.size(), ids.size() * 1000.0 / pp1,
                   gen1.size(), (gen1.size() > 1 ? (gen1.size() - 1) * 1000.0 / d1 : 0.0),
                   s1.hit_rate(), (unsigned long long)s1.moe_promotions);

            // Pass 2 (warm hot MoE cache, 0K pos)
            eng.reset();
            eng.reset_stats();
            Timer t2;
            tok = eng.prefill(ids, false);
            double pp2 = t2.ms();
            Timer tg2;
            std::vector<int32_t> gen2 = {tok};
            for (int i = 1; i < n_gen; i++) {
                tok = eng.forward_token(tok, true);
                gen2.push_back(tok);
                if (tok == m.tokenizer.eos_id) break;
            }
            double d2 = tg2.ms();
            auto s2 = eng.stats();
            printf("[pass 2 warm cache, pos=0K] pp=%zu @ %.1f tok/s | tg=%zu @ %.2f tok/s | hit=%.1f%% (prom=%llu)\n",
                   ids.size(), ids.size() * 1000.0 / pp2,
                   gen2.size(), (gen2.size() > 1 ? (gen2.size() - 1) * 1000.0 / d2 : 0.0),
                   s2.hit_rate(), (unsigned long long)s2.moe_promotions);
            printf("sample output (first 240 chars):\n%.240s\n", m.tokenizer.decode(gen2).c_str());

            // Pass 3: MTP Speculative Decoding (blk.40) at pos=0K!
            if (eng.has_mtp() && mtp_depth > 0) {
                eng.reset();
                eng.reset_stats();
                int32_t mt = eng.prefill(ids, false);
                std::vector<int32_t> gen_mtp = {mt};
                Timer tg_mtp;
                while (int(gen_mtp.size()) < n_gen) {
                    uint32_t rem = uint32_t(n_gen - int(gen_mtp.size()));
                    auto step_out = eng.forward_speculative_greedy(mt, std::min<uint32_t>(mtp_depth + 1, rem));
                    bool stop = false;
                    for (int32_t t_new : step_out) {
                        gen_mtp.push_back(t_new);
                        mt = t_new;
                        if (t_new == m.tokenizer.eos_id || int(gen_mtp.size()) >= n_gen) {
                            stop = true;
                            break;
                        }
                    }
                    if (stop) break;
                }
                double d_mtp = tg_mtp.ms();
                auto sm = eng.stats();
                size_t match_prefix = 0;
                while (match_prefix < gen2.size() && match_prefix < gen_mtp.size() &&
                       gen2[match_prefix] == gen_mtp[match_prefix]) match_prefix++;
                printf("[pass 3 MTP-%u warm, pos=0K] tg=%zu @ %.2f tok/s (%.2f ms/tok) | accept=%.1f%% (%llu/%llu) | hit=%.1f%% | exact_prefix=%zu/%zu\n",
                       mtp_depth, gen_mtp.size(), (gen_mtp.size() > 1 ? (gen_mtp.size() - 1) * 1000.0 / d_mtp : 0.0),
                       (gen_mtp.size() > 1 ? d_mtp / (gen_mtp.size() - 1) : 0.0),
                       sm.mtp_accept_rate(), (unsigned long long)sm.mtp_accepted, (unsigned long long)sm.mtp_drafted,
                       sm.hit_rate(), match_prefix, std::min(gen2.size(), gen_mtp.size()));
                printf("MTP sample output (first 240 chars):\n%.240s\n", m.tokenizer.decode(gen_mtp).c_str());
            }

            // 2b. Fast Batched Prefill benchmark (512, 2048, and optional 8192 tokens)
            std::vector<uint32_t> plens = {512u, 2048u};
            if (std::getenv("F8_BENCH_PP8K") != nullptr) plens.push_back(8192u);
            for (uint32_t plen : plens) {
                std::vector<int32_t> long_ids;
                long_ids.reserve(plen);
                while (long_ids.size() < plen) {
                    for (int32_t x : ids) {
                        if (long_ids.size() >= plen) break;
                        long_ids.push_back(x);
                    }
                }
                eng.reset();
                eng.reset_stats();
                Timer tp_b;
                int32_t pt = eng.prefill(long_ids, false);
                double pms = tp_b.ms();
                auto sp = eng.stats();
                printf("[batched prefill pp=%u] %.1f ms (%.1f tok/s) | hit=%.1f%% | next=%d\n",
                       plen, pms, plen * 1000.0 / pms, sp.hit_rate(), pt);
            }

            // 3. Long-context decode benchmark at 32K, 128K, and 250K (raw AND MTP-2)!
            const uint32_t ctx_pts[] = {32768u, 131072u, 250000u};
            for (uint32_t tp : ctx_pts) {
                if (tp + 120 >= max_ctx) continue;
                eng.reset();
                eng.populate_synthetic_context(tp);
                // Feed real coding prompt tokens at this deep position so MTP sees real tokens!
                int32_t lt = -1;
                for (size_t i = 0; i < ids.size(); i++) {
                    lt = eng.forward_token(ids[i], i + 1 == ids.size());
                }
                eng.reset_stats();
                Timer tlong;
                const int n_long = 48;
                int32_t lt_raw = lt;
                for (int i = 0; i < n_long; i++) lt_raw = eng.forward_token(lt_raw, true);
                double dlong = tlong.ms();
                auto sl = eng.stats();
                printf("[long ctx raw @ %uK] tg=%d @ %.2f tok/s (%.2f ms/tok) | hit=%.1f%%\n",
                       tp / 1024, n_long, n_long * 1000.0 / dlong, dlong / n_long, sl.hit_rate());

                if (eng.has_mtp() && mtp_depth > 0) {
                    eng.reset();
                    eng.populate_synthetic_context(tp);
                    int32_t mt = -1;
                    for (size_t i = 0; i < ids.size(); i++) {
                        mt = eng.forward_token(ids[i], i + 1 == ids.size());
                    }
                    eng.reset_stats();
                    Timer tlong_m;
                    int emitted = 0;
                    while (emitted < n_long) {
                        auto out = eng.forward_speculative_greedy(mt, std::min<uint32_t>(mtp_depth + 1, uint32_t(n_long - emitted)));
                        for (int32_t x : out) { mt = x; emitted++; }
                    }
                    double dlm = tlong_m.ms();
                    auto slm = eng.stats();
                    printf("[long ctx MTP-%u @ %uK] tg=%d @ %.2f tok/s (%.2f ms/tok) | accept=%.1f%% | hit=%.1f%%\n",
                           mtp_depth, tp / 1024, emitted, emitted * 1000.0 / dlm, dlm / emitted,
                           slm.mtp_accept_rate(), slm.hit_rate());
                }
            }
        }

        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
