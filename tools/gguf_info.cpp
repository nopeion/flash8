// gguf_info <file.gguf> — dump GGUF metadata, parsed config, and tensor summary.
#include "format/gguf.hpp"
#include "model/config.hpp"

#include <cstdio>
#include <map>
#include <string>

using namespace f8;

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: gguf_info <file.gguf>\n");
        return 1;
    }
    try {
        Timer t;
        GgufFile g(argv[1]);
        double load_ms = t.ms();

        printf("file:      %s\n", argv[1]);
        printf("arch:      %s\n", g.arch().c_str());
        printf("kv pairs:  %zu\n", g.kvs().size());
        printf("tensors:   %zu\n", g.tensors().size());
        printf("load:      %.1f ms\n\n", load_ms);

        if (g.arch() == "qwen4exp" || g.arch().find("qwen4") != std::string::npos) {
            ModelConfig cfg = load_config(g);
            printf("%s\n", describe(cfg).c_str());
        }

        for (const auto& [k, v] : g.kvs()) {
            if (auto* s = std::get_if<std::string>(&v.v)) {
                if (s->size() > 120) {
                    printf("  %s = <string len=%zu>\n", k.c_str(), s->size());
                } else {
                    printf("  %s = \"%s\"\n", k.c_str(), s->c_str());
                }
            } else if (v.type == GGUF_ARRAY) {
                if (std::holds_alternative<std::vector<std::string>>(v.v)) {
                    printf("  %s = [%zu strings]\n", k.c_str(),
                           std::get<std::vector<std::string>>(v.v).size());
                } else {
                    printf("  %s = [%zu numbers]\n", k.c_str(), v.arr.size());
                }
            } else if (auto* u = std::get_if<uint64_t>(&v.v)) {
                printf("  %s = %llu\n", k.c_str(), (unsigned long long)*u);
            } else if (auto* d = std::get_if<double>(&v.v)) {
                printf("  %s = %g\n", k.c_str(), *d);
            } else if (auto* b = std::get_if<bool>(&v.v)) {
                printf("  %s = %s\n", k.c_str(), *b ? "true" : "false");
            }
        }

        std::map<std::string, std::pair<size_t, uint64_t>> by_type;
        uint64_t total = 0;
        for (const auto& t : g.tensors()) {
            const TypeLayout* lay = ggml_layout(t.type);
            std::string tn = lay ? lay->name : ("TYPE_" + std::to_string(t.type));
            by_type[tn].first++;
            by_type[tn].second += t.size;
            total += t.size;
        }
        printf("\nquant summary:\n");
        for (const auto& [tn, stat] : by_type) {
            printf("  %-10s %4zu tensors   %7.3f GB\n", tn.c_str(), stat.first,
                   double(stat.second) / 1e9);
        }
        printf("\ntotal tensor bytes: %.3f GB\n", double(total) / 1e9);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
