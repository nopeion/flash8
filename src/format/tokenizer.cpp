#include "format/tokenizer.hpp"

#include "core/common.hpp"
#include "format/unicode.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <sstream>

namespace f8 {

// ---- GPT-2 byte <-> unicode maps -------------------------------------------

static void build_byte_maps(char32_t remap[256]) {
    int n = 0;
    for (int b = 0; b < 256; b++) {
        bool visible = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) ||
                       (b >= 0xAE && b <= 0xFF);
        remap[b] = visible ? char32_t(b) : char32_t(0x100 + n++);
    }
}
static const char32_t* byte_remap_table() {
    static char32_t remap[256];
    static bool init = [] { build_byte_maps(remap); return true; }();
    (void)init;
    return remap;
}

static void utf8_encode(std::string& out, uint32_t cp) {
    if (cp < 0x80) out.push_back(char(cp));
    else if (cp < 0x800) {
        out.push_back(char(0xC0 | (cp >> 6)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(char(0xE0 | (cp >> 12)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    }
}

// Decode one UTF-8 codepoint at s[i]; sets i past it. 0xFFFD on bad input.
static uint32_t utf8_next(const std::string& s, size_t& i) {
    unsigned char c = s[i];
    size_t n = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    if (n == 0) { i++; return c; }
    if (i + n >= s.size()) { i++; return 0xFFFD; }
    uint32_t cp = n == 1 ? (c & 0x1Fu) : n == 2 ? (c & 0x0Fu) : (c & 0x07u);
    for (size_t k = 1; k <= n; k++) {
        unsigned char cc = s[i + k];
        if ((cc & 0xC0) != 0x80) { i++; return 0xFFFD; }
        cp = (cp << 6) | (cc & 0x3F);
    }
    i += n + 1;
    return cp;
}

std::string Tokenizer::byte_remap(const std::string& utf8) {
    const char32_t* remap = byte_remap_table();
    std::string out;
    out.reserve(utf8.size());
    for (unsigned char c : utf8) utf8_encode(out, remap[c]);
    return out;
}

std::string Tokenizer::byte_unmap(const std::string& remapped) {
    static char32_t inv[0x180];  // remapped cp range: 0x20..0x143
    static bool init = [] {
        const char32_t* remap = byte_remap_table();
        for (int b = 0; b < 256; b++) inv[remap[b]] = char32_t(b);
        return true;
    }();
    (void)init;
    std::string out;
    out.reserve(remapped.size());
    for (size_t i = 0; i < remapped.size();) {
        uint32_t cp = utf8_next(remapped, i);
        out.push_back(cp < 0x180 ? char(inv[cp]) : '\0');
    }
    return out;
}

// ---- pre-tokenizer -----------------------------------------------------------

// Emulates the HF Split regex
//  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
//  ` ?`[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// with leftmost-first alternation and backtracking quantifiers.
static size_t next_piece_len(const std::string& s, size_t i) {
    const size_t n = s.size();
    size_t j = i;
    uint32_t c0 = utf8_next(s, j);

    auto is_l = [](uint32_t c) { return uni::is_letter(c); };
    auto is_n = [](uint32_t c) { return uni::is_number(c); };
    auto is_s = [](uint32_t c) { return uni::is_space(c); };

    // alt 1: contractions (?i)
    if (c0 == '\'') {
        static const char* cons[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        for (const char* ct : cons) {
            size_t len = strlen(ct);
            if (j + len > n) continue;
            bool ok = true;
            for (size_t m = 0; m < len; m++) {
                char a = s[j + m];
                if (a >= 'A' && a <= 'Z') a = char(a - 'A' + 'a');
                if (a != ct[m]) { ok = false; break; }
            }
            if (ok) return 1 + len;
        }
    }

    // codepoint-level cursor helper: scan a predicate
    auto scan_while = [&](size_t from, auto pred) {
        size_t q = from;
        while (q < n) {
            size_t q2 = q;
            if (pred(utf8_next(s, q2))) q = q2;
            else break;
        }
        return q;
    };

    // alt 2: [^\r\n\p{L}\p{N}]?\p{L}+
    {
        size_t q = scan_while(i, is_l);
        if (q > i) return q - i;
        if (c0 != '\r' && c0 != '\n' && !is_l(c0) && !is_n(c0) && j < n) {
            size_t q2 = scan_while(j, is_l);
            if (q2 > j) return q2 - i;
        }
    }

    // alt 3: \p{N} (single digit for Qwen4 / Qwen3.5; GLM used \p{N}{1,3})
    if (is_n(c0)) return j - i;

    // alt 4: ` ?`[^\s\p{L}\p{N}]+[\r\n]*
    {
        size_t start = i, after_space = i;
        bool space_prefix = (c0 == ' ');
        if (space_prefix) after_space = j;
        size_t q = scan_while(after_space, [&](uint32_t c) {
            return !is_s(c) && !is_l(c) && !is_n(c);
        });
        if (q > after_space) {
            q = scan_while(q, [](uint32_t c) { return c == '\r' || c == '\n'; });
            return q - i;
        }
        (void)start;
    }

    // whitespace run [i, e)
    size_t e = scan_while(i, is_s);
    if (e > i) {
        // alt 5: \s*[\r\n]+ — backtrack: latest newline-end inside the run
        size_t last_nl_end = 0;
        for (size_t q = i; q < e;) {
            size_t q2 = q;
            uint32_t c = utf8_next(s, q2);
            if (c == '\r' || c == '\n') last_nl_end = q2;
            q = q2;
        }
        if (last_nl_end > i) return last_nl_end - i;

        // alt 6: \s+(?!\S) with backtracking
        if (e == n) return e - i;
        if (e - i >= 2) return e - i - 1;  // leave one space for alt-2 prefix

        // alt 7: \s+ (the whole 1-char run)
        return e - i;
    }

    return size_t(j - i > 0 ? j - i : 1);  // safety: consume the char
}

std::vector<std::string> Tokenizer::pre_tokenize(const std::string& text) const {
    std::vector<std::string> pieces;
    size_t i = 0;
    while (i < text.size()) {
        size_t len = next_piece_len(text, i);
        pieces.emplace_back(text.substr(i, len));
        i += len;
    }
    return pieces;
}

// ---- BPE ----------------------------------------------------------------------

static uint64_t merge_hash(const std::string& a, const std::string& b) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const std::string& x) {
        for (unsigned char c : x) { h ^= c; h *= 1099511628211ull; }
        h ^= 0xFF;
        h *= 1099511628211ull;
    };
    mix(a);
    mix(b);
    return h;
}

std::vector<std::string> Tokenizer::bpe(const std::string& piece) const {
    // piece is in the remapped byte alphabet; one symbol per codepoint (= byte)
    std::vector<std::string> syms;
    for (size_t i = 0; i < piece.size();) {
        std::string one;
        utf8_encode(one, utf8_next(piece, i));
        syms.push_back(std::move(one));
    }

    while (syms.size() >= 2) {
        int64_t best = INT64_MAX;
        size_t bi = SIZE_MAX;
        for (size_t k = 0; k + 1 < syms.size(); k++) {
            auto it = merge_rank.find(merge_hash(syms[k], syms[k + 1]));
            if (it != merge_rank.end() && it->second < best) {
                best = it->second;
                bi = k;
            }
        }
        if (bi == SIZE_MAX) break;
        syms[bi] = syms[bi] + syms[bi + 1];
        syms.erase(syms.begin() + bi + 1);
    }
    return syms;
}

// ---- encode / decode -----------------------------------------------------------

void Tokenizer::encode_plain(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    for (const auto& piece : pre_tokenize(text)) {
        std::string remapped = byte_remap(piece);
        auto it = vocab.find(remapped);
        if (it != vocab.end()) {  // ignore_merges = true
            out.push_back(it->second);
            continue;
        }
        for (const auto& tok : bpe(remapped)) {
            auto it2 = vocab.find(tok);
            if (it2 != vocab.end()) out.push_back(it2->second);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    struct Hit { size_t pos, len; int32_t id; };
    std::vector<Hit> hits;
    for (const auto& [tok, id] : special) {
        if (tok.empty()) continue;
        size_t pos = 0;
        while ((pos = text.find(tok, pos)) != std::string::npos) {
            hits.push_back({pos, tok.size(), id});
            pos += tok.size();
        }
    }
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
        if (a.pos != b.pos) return a.pos < b.pos;
        return a.len > b.len;
    });
    std::vector<Hit> kept;
    size_t last_end = 0;
    for (const auto& h : hits) {
        if (h.pos < last_end) continue;
        kept.push_back(h);
        last_end = h.pos + h.len;
    }

    size_t cursor = 0;
    for (const auto& h : kept) {
        encode_plain(text.substr(cursor, h.pos - cursor), out);
        out.push_back(h.id);
        cursor = h.pos + h.len;
    }
    encode_plain(text.substr(cursor, text.size() - cursor), out);
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string remapped;
    std::string raw;
    for (int32_t id : ids) {
        if (id < 0 || size_t(id) >= id_to_token.size()) continue;
        const std::string& tok = id_to_token[size_t(id)];
        if (special.count(tok)) {
            // special tokens are literal text, skip byte unmapping
            raw += byte_unmap(remapped);
            remapped.clear();
            raw += tok;
        } else {
            remapped += tok;
        }
    }
    raw += byte_unmap(remapped);
    return raw;
}

// ---- loading -------------------------------------------------------------------

Tokenizer Tokenizer::from_json(const json::Value& v) {
    Tokenizer t;
    const json::Value& model = v.at("model");
    F8_CHECK(model.at("type").s == "BPE", "only BPE tokenizers supported");
    for (const auto& [tok, id] : model.at("vocab").obj)
        t.vocab[tok] = int32_t(id.as_int());
    t.id_to_token.resize(t.vocab.size());
    for (const auto& [tok, id] : t.vocab)
        t.id_to_token[size_t(id)] = tok;

    int64_t rank = 0;
    for (const auto& pair : model.at("merges").arr) {
        F8_CHECK(pair.arr.size() == 2, "bad merge entry");
        t.merge_rank[merge_hash(pair.arr[0].s, pair.arr[1].s)] = int32_t(rank++);
    }

    if (const json::Value* added = v.find("added_tokens")) {
        for (const auto& at : added->arr) {
            if (!at.at("special").b) continue;
            int32_t id = int32_t(at.at("id").as_int());
            const std::string& content = at.at("content").s;
            t.special[content] = id;
            if (size_t(id) >= t.id_to_token.size())
                t.id_to_token.resize(size_t(id) + 1);
            t.id_to_token[size_t(id)] = content;
        }
    }
    // eos
    if (const json::Value* eos = v.find("eos_token")) {
        if (eos->kind == json::Value::Kind::String) {
            auto it = t.special.find(eos->s);
            if (it != t.special.end()) t.eos_id = it->second;
        }
    }
    return t;
}

Tokenizer Tokenizer::from_json_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    F8_CHECK(f, ("cannot open " + path).c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    return from_json(json::parse(ss.str()));
}

Tokenizer Tokenizer::from_gguf(const GgufFile& g) {
    Tokenizer t;
    auto it_toks = g.kvs().find("tokenizer.ggml.tokens");
    F8_CHECK(it_toks != g.kvs().end() &&
                 std::holds_alternative<std::vector<std::string>>(it_toks->second.v),
             "gguf missing tokenizer.ggml.tokens");
    const auto& toks = std::get<std::vector<std::string>>(it_toks->second.v);

    const std::vector<uint64_t>* types = nullptr;
    auto it_types = g.kvs().find("tokenizer.ggml.token_type");
    if (it_types != g.kvs().end() && it_types->second.type == GGUF_ARRAY) {
        types = &it_types->second.arr;
    }

    t.id_to_token = toks;
    t.vocab.reserve(toks.size());
    for (size_t i = 0; i < toks.size(); i++) {
        // GGML token_type: 1=normal, 2=unknown, 3=control(special), 4=user_defined
        bool is_ctrl = types && i < types->size() && ((*types)[i] == 3 || (*types)[i] == 4);
        if (is_ctrl && !toks[i].empty()) {
            t.special[toks[i]] = int32_t(i);
        } else {
            t.vocab[toks[i]] = int32_t(i);
        }
    }

    auto it_merges = g.kvs().find("tokenizer.ggml.merges");
    if (it_merges != g.kvs().end() &&
        std::holds_alternative<std::vector<std::string>>(it_merges->second.v)) {
        const auto& merges = std::get<std::vector<std::string>>(it_merges->second.v);
        t.merge_rank.reserve(merges.size());
        for (size_t rank = 0; rank < merges.size(); rank++) {
            const std::string& m = merges[rank];
            size_t sp = m.find(' ');
            if (sp == std::string::npos) continue;
            t.merge_rank[merge_hash(m.substr(0, sp), m.substr(sp + 1))] = int32_t(rank);
        }
    }

    t.eos_id = int32_t(kv_u64(g, "tokenizer.ggml.eos_token_id", uint64_t(-1)));
    return t;
}

}  // namespace f8
