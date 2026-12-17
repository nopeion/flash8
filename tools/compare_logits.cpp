// compare_logits <model.gguf> [prompt] [n_gen]
// Runs the quantized CPU reference engine on the real GGUF, prints top-10
// logits + probabilities + greedy continuation for cross-checking vs llama.cpp.
#include "core/common.hpp"
#include "core/threadpool.hpp"
#include "model/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace f8;

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: compare_logits <model.gguf> [prompt] [n_gen]\n");
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string prompt = argc >= 3 ? argv[2] : "The capital of France is";
    const int n_gen = argc >= 4 ? std::atoi(argv[3]) : 8;

    try {
        Timer t_load;
        Qwen4Model m = Qwen4Model::load(model_path, true);
        printf("loaded %s in %.1f ms\n", model_path.c_str(), t_load.ms());

        auto ids = m.tokenizer.encode(prompt);
        printf("prompt (%zu tokens): ", ids.size());
        for (auto id : ids) printf("%d ", id);
        printf("\n");

        ThreadPool pool(8);
        Qwen4CpuState st;
        st.init(m.cfg, uint32_t(ids.size() + n_gen + 64));

        std::vector<float> logits(m.cfg.vocab);
        Timer t_pp;
        for (size_t i = 0; i < ids.size(); i++) {
            float* out = (i + 1 == ids.size()) ? logits.data() : nullptr;
            qwen4_cpu_forward_token(m, st, ids[i], out, &pool);
        }
        double pp_ms = t_pp.ms();
        printf("prefill %zu tokens in %.1f ms (%.2f tok/s)\n",
               ids.size(), pp_ms, ids.size() * 1000.0 / pp_ms);

        auto print_top10 = [&](const std::vector<float>& lg) {
            std::vector<int32_t> ord(lg.size());
            for (size_t i = 0; i < lg.size(); i++) ord[i] = int32_t(i);
            std::partial_sort(ord.begin(), ord.begin() + 10, ord.end(),
                              [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
            float mx = lg[ord[0]];
            double sum = 0.0;
            for (float v : lg) sum += std::exp(double(v - mx));
            printf("top-10 next token logits:\n");
            for (int i = 0; i < 10; i++) {
                int32_t id = ord[i];
                double prob = std::exp(double(lg[id] - mx)) / sum;
                std::string piece = m.tokenizer.decode({id});
                printf("  #%d id=%6d logit=%8.4f prob=%.5f \"%s\"\n",
                       i + 1, id, lg[id], prob, piece.c_str());
            }
            return ord[0];
        };

        int32_t next_tok = print_top10(logits);
        std::vector<int32_t> gen;
        gen.push_back(next_tok);

        Timer t_gen;
        for (int s = 1; s < n_gen; s++) {
            qwen4_cpu_forward_token(m, st, next_tok, logits.data(), &pool);
            int32_t best = 0;
            for (uint32_t i = 1; i < m.cfg.vocab; i++)
                if (logits[i] > logits[best]) best = int32_t(i);
            next_tok = best;
            gen.push_back(next_tok);
        }
        double gen_ms = t_gen.ms();
        printf("generated %d tokens (%.2f tok/s): \"%s\"\n",
               n_gen, (n_gen > 1 ? (n_gen - 1) * 1000.0 / gen_ms : 0.0),
               m.tokenizer.decode(gen).c_str());
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
