#pragma once
// Byte-level BPE tokenizer matching HF `tokenizers` semantics for glm5_next:
// pre-tokenizer = regex split (GPT-4/Qwen style) then GPT-2 byte remap,
// model = BPE with ignore_merges, plus added special tokens.

#include "format/gguf.hpp"
#include "format/json.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace f8 {

enum class PreTokenizerKind : uint8_t {
    Qwen2 = 0,  // Qwen3.5 / Qwen4 (single-digit \p{N}, leading contractions)
    Gpt4o = 1,  // o200k_base (Llama-4 / inkling2 / Muse-Glimmer)
};

struct Tokenizer {
    std::unordered_map<std::string, int32_t> vocab;      // remapped token -> id
    std::vector<std::string> id_to_token;                // id -> token string
    std::unordered_map<uint64_t, int32_t> merge_rank;    // pack(a,b) -> rank
    std::unordered_map<std::string, int32_t> special;    // added special tokens
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t eot_id = -1;
    int32_t eom_id = -1;
    int32_t mask_id = -1;
    PreTokenizerKind pre_kind = PreTokenizerKind::Qwen2;
    bool ignore_merges = true;

    struct SpecialEntry {
        std::string tok;
        int32_t id = -1;
    };
    struct SpecialIndex {
        std::array<uint32_t, 257> offsets{};
        std::array<uint8_t, 256> has_first{};
        std::vector<SpecialEntry> entries;
        int single_first = -1;
        size_t built_for_size = 0;
        bool valid = false;
    };
    mutable SpecialIndex special_index_;
    void rebuild_special_index() const;

    // Load from a HF tokenizer.json or directly from GGUF metadata.
    static Tokenizer from_json_file(const std::string& path);
    static Tokenizer from_json(const json::Value& v);
    static Tokenizer from_gguf(const GgufFile& g);

    // Encode: when `allow_special` is true, special tokens split greedily
    // (longest first); when false, all text is encoded strictly as plain text.
    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const;
    // Append encoded token ids to `out`.
    void encode_append(const std::string& text, bool allow_special,
                       std::vector<int32_t>& out) const;
    // Decode ids back to text (byte-level inverse).
    std::string decode(const std::vector<int32_t>& ids) const;

    // segment text into pre-tokenizer pieces (exposed for tests)
    std::vector<std::string> pre_tokenize(const std::string& text) const;
    // byte-remap a UTF-8 string into the GPT-2 byte alphabet
    static std::string byte_remap(const std::string& utf8);
    static std::string byte_unmap(const std::string& remapped);
    // greedy BPE on an already-remapped piece
    std::vector<std::string> bpe(const std::string& piece) const;

private:
    void encode_plain(const std::string& text, std::vector<int32_t>& out) const;
};

}  // namespace f8
