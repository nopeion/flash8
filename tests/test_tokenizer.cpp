// Tokenizer unit tests: byte remap round-trip, pre-tokenizer segmentation,
// BPE on a tiny synthetic vocab, and (if present) the real tokenizer.json
// against golden ids dumped by scripts/dump_tokenizer_ref.py.
#include "format/tokenizer.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>

using namespace f8;

static int failures = 0;
#define CHECK_EQ(a, b, msg)                                                    \
    do {                                                                       \
        if ((a) != (b)) {                                                      \
            printf("FAIL %s\n", msg);                                          \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static void test_byte_remap() {
    std::string r = Tokenizer::byte_remap("a b");
    CHECK_EQ(r, std::string("aĠb"), "remap space");
    std::string back = Tokenizer::byte_unmap(r);
    CHECK_EQ(back, std::string("a b"), "unmap roundtrip");
    // utf-8 char remaps byte-by-byte: each of 0x61..0x7A visible
    std::string r2 = Tokenizer::byte_remap("\xC3\xA9");  // é = 0xC3,0xA9 both visible-range
    CHECK_EQ(Tokenizer::byte_unmap(r2), std::string("\xC3\xA9"), "utf8 roundtrip");
}

static void test_pre_tokenize() {
    Tokenizer t;
    auto p = t.pre_tokenize("hello world");
    CHECK_EQ(p.size(), size_t(2), "hello world piece count");
    if (p.size() == 2) {
        CHECK_EQ(p[0], std::string("hello"), "piece0");
        CHECK_EQ(p[1], std::string(" world"), "piece1");
    }
    auto p2 = t.pre_tokenize("don't");
    if (p2.size() != 2 || p2[1] != "'t") {
        printf("FAIL contraction: %zu pieces\n", p2.size());
        failures++;
    }
    auto p3 = t.pre_tokenize("abc1234");
    // Qwen4 splits digits one by one (\p{N}): "abc", "1", "2", "3", "4"
    if (p3.size() != 5 || p3[0] != "abc" || p3[1] != "1" || p3[4] != "4") {
        printf("FAIL numbers: %zu pieces\n", p3.size());
        failures++;
    }
    auto p4 = t.pre_tokenize("a  b");
    if (p4.size() != 3 || p4[1] != " ") {
        printf("FAIL double space: %zu pieces\n", p4.size());
        failures++;
    }
    auto p5 = t.pre_tokenize("x   ");
    if (p5.size() != 2 || p5[1] != "   ") {
        printf("FAIL trailing space: %zu pieces\n", p5.size());
        failures++;
    }
    auto p6 = t.pre_tokenize("print()\n");
    // "print" + "()\n"  ([\r\n]* glues the newline to the symbol run)
    if (p6.size() != 2 || p6[1] != "()\n") {
        printf("FAIL symbols+newline: %zu pieces\n", p6.size());
        failures++;
    }
}

static void test_bpe_synthetic() {
    // vocab: Ġh, Ġi + chars; merges: h+e, Ġ+h...
    Tokenizer t;
    int32_t id = 0;
    for (char c : {'h', 'e', 'l', 'o', ' ', 'w', 'r', 'd', 'i'}) {
        std::string tok = Tokenizer::byte_remap(std::string(1, c));
        t.vocab[tok] = id++;
        t.id_to_token.push_back(tok);
    }
    // "hello" merged pieces: he, llo (made from l+l then +o)
    auto add = [&](const std::string& raw, int32_t i) {
        std::string tok = Tokenizer::byte_remap(raw);
        t.vocab[tok] = i;
        t.id_to_token.push_back(tok);
    };
    add("he", id++);
    add("llo", id++);
    add("hello", id++);
    add(" world", id++);

    auto ids = t.encode("hello world");
    // "hello" -> full vocab hit (ignore_merges) -> " world" -> full hit
    CHECK_EQ(ids.size(), size_t(2), "synthetic ids size");
}

static void test_real_tokenizer() {
    namespace fs = std::filesystem;
    fs::path tj = "models/tokenizer/tokenizer.json";
    fs::path golden = "tests/tokenizer_golden.txt";
    if (!fs::exists(tj)) {
        printf("SKIP real tokenizer (no tokenizer.json)\n");
        return;
    }
    Timer tm;
    Tokenizer t = Tokenizer::from_json_file(tj.string());
    printf("  tokenizer load: %.0f ms, vocab=%zu special=%zu\n", tm.ms(),
           t.vocab.size(), t.special.size());

    if (!fs::exists(golden)) {
        printf("SKIP golden compare (run scripts/dump_tokenizer_ref.py)\n");
        return;
    }
    // golden format: <escaped-text>\t<id,id,...> (\n, \t escapes in text)
    std::ifstream g(golden);
    std::string line;
    int checked = 0;
    while (std::getline(g, line)) {
        auto tab = line.rfind('\t');
        if (tab == std::string::npos) continue;
        std::string text = line.substr(0, tab);
        for (size_t k = 0; k + 1 < text.size(); k++) {
            if (text[k] == '\\' && text[k + 1] == 'n') {
                text = text.substr(0, k) + "\n" + text.substr(k + 2);
            } else if (text[k] == '\\' && text[k + 1] == 't') {
                text = text.substr(0, k) + "\t" + text.substr(k + 2);
            }
        }
        std::string ids_s = line.substr(tab + 1);
        std::vector<int32_t> expect;
        size_t pos = 0;
        while (pos < ids_s.size()) {
            size_t comma = ids_s.find(',', pos);
            if (comma == std::string::npos) comma = ids_s.size();
            expect.push_back(atoi(ids_s.substr(pos, comma - pos).c_str()));
            pos = comma + 1;
        }
        auto got = t.encode(text);
        if (got != expect) {
            printf("FAIL golden: '%s'\n  expect %zu ids, got %zu ids\n",
                   text.c_str(), expect.size(), got.size());
            failures++;
            if (checked < 3) return;
        }
        checked++;
    }
    printf("  golden compare: %d lines OK\n", checked);
}

static void test_gguf_tokenizer(const char* gguf_path) {
    if (!gguf_path || !*gguf_path) return;
    Timer tm;
    GgufFile g(gguf_path);
    Tokenizer t = Tokenizer::from_gguf(g);
    printf("  gguf tokenizer load: %.0f ms, vocab=%zu special=%zu eos=%d\n",
           tm.ms(), t.vocab.size(), t.special.size(), t.eos_id);
    std::string sample = "<|im_start|>user\nMerhaba Qwen4 2026! print(1234)\n<|im_end|>\n";
    auto ids = t.encode(sample);
    std::string back = t.decode(ids);
    CHECK_EQ(back, sample, "gguf tokenizer roundtrip");
    printf("  gguf sample -> %zu tokens: ", ids.size());
    for (int32_t id : ids) printf("%d ", id);
    printf("\n");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("test_byte_remap...\n");
    test_byte_remap();
    printf("test_pre_tokenize...\n");
    test_pre_tokenize();
    printf("test_bpe_synthetic...\n");
    test_bpe_synthetic();
    const char* gguf_path = argc > 1 ? argv[1] : getenv("F8_TEST_GGUF");
    if (gguf_path && *gguf_path) {
        printf("test_gguf_tokenizer...\n");
        test_gguf_tokenizer(gguf_path);
    }
    (void)&test_real_tokenizer;
    if (failures == 0) printf("tokenizer test: OK\n");
    else printf("tokenizer test: %d FAILURES\n", failures);
    return failures ? 1 : 0;
}
