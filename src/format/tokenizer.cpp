#include "format/tokenizer.hpp"

#include "core/common.hpp"
#include "format/unicode.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string_view>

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
static uint32_t utf8_next(std::string_view s, size_t& i) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    size_t n = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    if (n == 0) { i++; return c; }
    if (i + n >= s.size()) { i++; return 0xFFFD; }
    uint32_t cp = n == 1 ? (c & 0x1Fu) : n == 2 ? (c & 0x0Fu) : (c & 0x07u);
    for (size_t k = 1; k <= n; k++) {
        unsigned char cc = static_cast<unsigned char>(s[i + k]);
        if ((cc & 0xC0) != 0x80) { i++; return 0xFFFD; }
        cp = (cp << 6) | (cc & 0x3F);
    }
    i += n + 1;
    return cp;
}

static void byte_remap_into(std::string_view utf8, std::string& out) {
    const char32_t* remap = byte_remap_table();
    out.clear();
    if (out.capacity() < utf8.size() * 2) out.reserve(utf8.size() * 2);
    for (unsigned char c : utf8) utf8_encode(out, remap[c]);
}

std::string Tokenizer::byte_remap(const std::string& utf8) {
    std::string out;
    byte_remap_into(utf8, out);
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

static size_t match_contraction_ci(std::string_view s, size_t pos) {
    const size_t n = s.size();
    if (pos >= n || s[pos] != '\'') return 0;
    static const char* cons[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (const char* ct : cons) {
        const size_t len = std::strlen(ct);
        if (pos + 1 + len > n) continue;
        bool ok = true;
        for (size_t m = 0; m < len; m++) {
            char a = s[pos + 1 + m];
            if (a >= 'A' && a <= 'Z') a = char(a - 'A' + 'a');
            if (a != ct[m]) { ok = false; break; }
        }
        if (ok) return 1 + len;
    }
    return 0;
}

// Emulates the HF Split regex for Qwen2 / Qwen3.5 / Qwen4:
//  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
//  ` ?`[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// with leftmost-first alternation and backtracking quantifiers.
static size_t next_piece_len_qwen2(std::string_view s, size_t i) {
    const size_t n = s.size();
    size_t j = i;
    uint32_t c0 = utf8_next(s, j);

    auto is_l = [](uint32_t c) { return uni::is_letter(c); };
    auto is_n = [](uint32_t c) { return uni::is_number(c); };
    auto is_s = [](uint32_t c) { return uni::is_space(c); };

    // alt 1: contractions (?i)
    if (size_t clen = match_contraction_ci(s, i); clen > 0) {
        return clen;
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
    if (is_l(c0)) {
        return scan_while(j, is_l) - i;
    }
    if (c0 != '\r' && c0 != '\n' && !is_n(c0) && j < n) {
        size_t q2 = scan_while(j, is_l);
        if (q2 > j) return q2 - i;
    }

    // alt 3: \p{N} (single digit for Qwen4 / Qwen3.5; GLM used \p{N}{1,3})
    if (is_n(c0)) return j - i;

    // alt 4: ` ?`[^\s\p{L}\p{N}]+[\r\n]*
    {
        size_t after_space = (c0 == ' ') ? j : i;
        size_t q = scan_while(after_space, [&](uint32_t c) {
            return !is_s(c) && !is_l(c) && !is_n(c);
        });
        if (q > after_space) {
            q = scan_while(q, [](uint32_t c) { return c == '\r' || c == '\n'; });
            return q - i;
        }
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

// Emulates the o200k_base / GPT-4o / Llama-4 / Inkling2 pre-tokenizer regex:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | \p{N}{1,3}
// | ` ?`[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
static size_t next_piece_len_gpt4o(std::string_view s, size_t i) {
    const size_t n = s.size();
    size_t j = i;
    uint32_t c0 = utf8_next(s, j);

    auto is_l = [](uint32_t c) { return uni::is_letter(c); };
    auto is_n = [](uint32_t c) { return uni::is_number(c); };
    auto is_s = [](uint32_t c) { return uni::is_space(c); };
    auto is_u = [](uint32_t c) { return uni::is_upper_or_other(c); };
    auto is_lo = [](uint32_t c) { return uni::is_lower_or_other(c); };

    auto scan_while = [&](size_t from, auto pred) {
        size_t q = from;
        while (q < n) {
            size_t q2 = q;
            if (pred(utf8_next(s, q2))) q = q2;
            else break;
        }
        return q;
    };

    // Match upper* lower+ with greedy upper* backtracking into overlapping {Lm,Lo,M}.
    auto match_upper_star_lower_plus = [&](size_t start) -> size_t {
        size_t q = start;
        size_t last_both_end = 0;
        while (q < n) {
            size_t q2 = q;
            uint32_t cp = utf8_next(s, q2);
            if (is_u(cp)) {
                if (is_lo(cp)) last_both_end = q2;
                q = q2;
            } else {
                break;
            }
        }
        const size_t l_end = scan_while(q, is_lo);
        if (l_end > q) return l_end;
        return last_both_end;  // 0 if no lower codepoint was seen
    };

    // Match upper+ lower*
    auto match_upper_plus_lower_star = [&](size_t start) -> size_t {
        const size_t u_end = scan_while(start, is_u);
        if (u_end == start) return 0;
        return scan_while(u_end, is_lo);
    };

    const bool can_prefix = (c0 != '\r' && c0 != '\n' && !is_l(c0) && !is_n(c0));

    // alt 1: [^\r\n\p{L}\p{N}]? upper* lower+ (?i:contraction)?
    size_t word_end = 0;
    if (can_prefix && j < n) {
        word_end = match_upper_star_lower_plus(j);
    }
    if (word_end == 0) {
        word_end = match_upper_star_lower_plus(i);
    }

    // alt 2: [^\r\n\p{L}\p{N}]? upper+ lower* (?i:contraction)?
    if (word_end == 0) {
        if (can_prefix && j < n) {
            word_end = match_upper_plus_lower_star(j);
        }
        if (word_end == 0) {
            word_end = match_upper_plus_lower_star(i);
        }
    }

    if (word_end > i) {
        word_end += match_contraction_ci(s, word_end);
        return word_end - i;
    }

    // alt 3: \p{N}{1,3}
    if (is_n(c0)) {
        size_t q = j;
        for (int k = 1; k < 3 && q < n; k++) {
            size_t q2 = q;
            if (is_n(utf8_next(s, q2))) q = q2;
            else break;
        }
        return q - i;
    }

    // alt 4: ` ?`[^\s\p{L}\p{N}]+[\r\n/]*
    {
        size_t after_space = (c0 == ' ') ? j : i;
        size_t q = scan_while(after_space, [&](uint32_t c) {
            return !is_s(c) && !is_l(c) && !is_n(c);
        });
        if (q > after_space) {
            q = scan_while(q, [](uint32_t c) { return c == '\r' || c == '\n' || c == '/'; });
            return q - i;
        }
    }

    // whitespace run [i, e)
    size_t e = scan_while(i, is_s);
    if (e > i) {
        // alt 5: \s*[\r\n]+
        size_t last_nl_end = 0;
        for (size_t q = i; q < e;) {
            size_t q2 = q;
            uint32_t c = utf8_next(s, q2);
            if (c == '\r' || c == '\n') last_nl_end = q2;
            q = q2;
        }
        if (last_nl_end > i) return last_nl_end - i;

        // alt 6: \s+(?!\S)
        if (e == n) return e - i;
        if (e - i >= 2) return e - i - 1;

        // alt 7: \s+
        return e - i;
    }

    return size_t(j - i > 0 ? j - i : 1);
}

static size_t next_piece_len(PreTokenizerKind kind, std::string_view s, size_t i) {
    return kind == PreTokenizerKind::Gpt4o
               ? next_piece_len_gpt4o(s, i)
               : next_piece_len_qwen2(s, i);
}

std::vector<std::string> Tokenizer::pre_tokenize(const std::string& text) const {
    std::vector<std::string> pieces;
    size_t i = 0;
    while (i < text.size()) {
        size_t len = next_piece_len(pre_kind, text, i);
        pieces.emplace_back(text.substr(i, len));
        i += len;
    }
    return pieces;
}

// ---- BPE ----------------------------------------------------------------------

static uint64_t merge_hash(std::string_view a, std::string_view b) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](std::string_view x) {
        for (unsigned char c : x) { h ^= c; h *= 1099511628211ull; }
        h ^= 0xFF;
        h *= 1099511628211ull;
    };
    mix(a);
    mix(b);
    return h;
}

struct BpeSym {
    size_t off;
    size_t len;
    int32_t prev;
    int32_t next;
    int64_t pair_rank;
    uint32_t ver;
};

struct BpeHeapItem {
    int64_t rank;
    int32_t left;
    int32_t right;
    uint32_t ver_l;
    uint32_t ver_r;
};

// Zero-allocation contiguous-span BPE over a remapped UTF-8 piece.
// Every merged pair is strictly adjacent in `piece`, so its bytes remain contiguous.
static void run_bpe_syms(const std::unordered_map<uint64_t, int32_t>& merge_rank,
                         std::string_view piece,
                         std::vector<BpeSym>& syms,
                         std::vector<BpeHeapItem>& heap_buf) {
    syms.clear();
    const size_t psize = piece.size();
    for (size_t i = 0; i < psize;) {
        const size_t start = i;
        (void)utf8_next(piece, i);
        const int32_t idx = int32_t(syms.size());
        syms.push_back({start, i - start, idx - 1, idx + 1, INT64_MAX, 1u});
    }
    const size_t n = syms.size();
    if (n == 0) return;
    syms[n - 1].next = -1;
    if (n < 2 || merge_rank.empty()) return;

    auto find_rank = [&](int32_t a, int32_t b) -> int64_t {
        const BpeSym& sa = syms[size_t(a)];
        const BpeSym& sb = syms[size_t(b)];
        auto it = merge_rank.find(merge_hash(
            std::string_view(piece.data() + sa.off, sa.len),
            std::string_view(piece.data() + sb.off, sb.len)));
        return (it != merge_rank.end()) ? int64_t(it->second) : INT64_MAX;
    };

    if (n <= 64) {
        for (size_t i = 0; i + 1 < n; i++) {
            syms[i].pair_rank = find_rank(int32_t(i), int32_t(i + 1));
        }
        while (true) {
            int64_t best = INT64_MAX;
            int32_t bi = -1;
            for (int32_t cur = 0; cur >= 0; cur = syms[size_t(cur)].next) {
                const int64_t rk = syms[size_t(cur)].pair_rank;
                if (rk < best) {
                    best = rk;
                    bi = cur;
                }
            }
            if (bi < 0) break;
            BpeSym& sl = syms[size_t(bi)];
            const int32_t ri = sl.next;
            BpeSym& sr = syms[size_t(ri)];
            sl.len += sr.len;
            const int32_t rr = sr.next;
            sl.next = rr;
            sr.prev = -2;
            sr.next = -2;
            sr.pair_rank = INT64_MAX;
            if (rr >= 0) syms[size_t(rr)].prev = bi;
            const int32_t p = sl.prev;
            if (p >= 0) syms[size_t(p)].pair_rank = find_rank(p, bi);
            sl.pair_rank = (rr >= 0) ? find_rank(bi, rr) : INT64_MAX;
        }
        return;
    }

    // Large-piece O(L log L) lazy min-heap preserving leftmost tie-breaking.
    auto heap_cmp = [](const BpeHeapItem& a, const BpeHeapItem& b) {
        if (a.rank != b.rank) return a.rank > b.rank;
        return a.left > b.left;
    };
    heap_buf.clear();
    for (int32_t i = 0; i + 1 < int32_t(n); i++) {
        const int64_t rk = find_rank(i, i + 1);
        if (rk != INT64_MAX) {
            heap_buf.push_back({rk, i, i + 1, 1u, 1u});
        }
    }
    std::make_heap(heap_buf.begin(), heap_buf.end(), heap_cmp);
    while (!heap_buf.empty()) {
        std::pop_heap(heap_buf.begin(), heap_buf.end(), heap_cmp);
        const BpeHeapItem item = heap_buf.back();
        heap_buf.pop_back();
        BpeSym& sl = syms[size_t(item.left)];
        BpeSym& sr = syms[size_t(item.right)];
        if (sl.ver != item.ver_l || sr.ver != item.ver_r || sl.next != item.right) {
            continue;
        }
        sl.len += sr.len;
        sl.ver++;
        const int32_t rr = sr.next;
        sl.next = rr;
        sr.ver = 0u;
        sr.prev = -2;
        sr.next = -2;
        if (rr >= 0) syms[size_t(rr)].prev = item.left;

        const int32_t p = sl.prev;
        if (p >= 0) {
            const int64_t rk = find_rank(p, item.left);
            if (rk != INT64_MAX) {
                heap_buf.push_back({rk, p, item.left, syms[size_t(p)].ver, sl.ver});
                std::push_heap(heap_buf.begin(), heap_buf.end(), heap_cmp);
            }
        }
        if (rr >= 0) {
            const int64_t rk = find_rank(item.left, rr);
            if (rk != INT64_MAX) {
                heap_buf.push_back({rk, item.left, rr, sl.ver, syms[size_t(rr)].ver});
                std::push_heap(heap_buf.begin(), heap_buf.end(), heap_cmp);
            }
        }
    }
}

static void bpe_into(const Tokenizer& self,
                     const std::string& remapped,
                     std::vector<int32_t>& out,
                     std::string& tmp_key,
                     std::vector<BpeSym>& syms,
                     std::vector<BpeHeapItem>& heap_buf) {
    run_bpe_syms(self.merge_rank, remapped, syms, heap_buf);
    if (syms.empty()) return;
    for (int32_t cur = 0; cur >= 0; cur = syms[size_t(cur)].next) {
        const BpeSym& s = syms[size_t(cur)];
        tmp_key.assign(remapped.data() + s.off, s.len);
        auto it = self.vocab.find(tmp_key);
        if (it != self.vocab.end()) out.push_back(it->second);
    }
}

static void encode_plain_view(const Tokenizer& self,
                              std::string_view text,
                              std::vector<int32_t>& out,
                              std::string& remapped,
                              std::string& tmp_key,
                              std::vector<BpeSym>& syms,
                              std::vector<BpeHeapItem>& heap_buf) {
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        const size_t len = next_piece_len(self.pre_kind, text, i);
        byte_remap_into(std::string_view(text.data() + i, len), remapped);
        i += len;
        if (self.ignore_merges) {
            auto it = self.vocab.find(remapped);
            if (it != self.vocab.end()) {
                out.push_back(it->second);
                continue;
            }
        }
        bpe_into(self, remapped, out, tmp_key, syms, heap_buf);
    }
}

std::vector<std::string> Tokenizer::bpe(const std::string& piece) const {
    std::vector<BpeSym> syms;
    std::vector<BpeHeapItem> heap_buf;
    run_bpe_syms(merge_rank, piece, syms, heap_buf);
    std::vector<std::string> out;
    if (syms.empty()) return out;
    for (int32_t cur = 0; cur >= 0; cur = syms[size_t(cur)].next) {
        const BpeSym& s = syms[size_t(cur)];
        out.emplace_back(piece.data() + s.off, s.len);
    }
    return out;
}

// ---- encode / decode -----------------------------------------------------------

void Tokenizer::encode_plain(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    std::string remapped;
    std::string tmp_key;
    std::vector<BpeSym> syms;
    std::vector<BpeHeapItem> heap_buf;
    remapped.reserve(128);
    tmp_key.reserve(64);
    syms.reserve(64);
    encode_plain_view(*this, text, out, remapped, tmp_key, syms, heap_buf);
}

void Tokenizer::rebuild_special_index() const {
    SpecialIndex idx;
    std::array<uint32_t, 256> counts{};
    size_t total_special = 0;
    for (const auto& [tok, id] : special) {
        if (tok.empty()) continue;
        counts[static_cast<unsigned char>(tok[0])]++;
        total_special++;
    }
    uint32_t distinct_first = 0;
    for (size_t b = 0; b < 256; b++) {
        idx.offsets[b + 1] = idx.offsets[b] + counts[b];
        if (counts[b] > 0) {
            idx.has_first[b] = 1;
            idx.single_first = int(b);
            distinct_first++;
        }
    }
    if (distinct_first != 1) idx.single_first = -1;
    idx.entries.resize(total_special);
    std::array<uint32_t, 256> fill{};
    for (const auto& [tok, id] : special) {
        if (tok.empty()) continue;
        const unsigned char c0 = static_cast<unsigned char>(tok[0]);
        idx.entries[idx.offsets[c0] + fill[c0]++] = {tok, id};
    }
    for (size_t b = 0; b < 256; b++) {
        if (counts[b] > 1) {
            auto beg = idx.entries.begin() + idx.offsets[b];
            auto end = idx.entries.begin() + idx.offsets[b + 1];
            std::sort(beg, end, [](const SpecialEntry& x, const SpecialEntry& y) {
                return x.tok.size() > y.tok.size();
            });
        }
    }
    idx.built_for_size = special.size();
    idx.valid = true;
    special_index_ = std::move(idx);
}

void Tokenizer::encode_append(const std::string& text, bool allow_special,
                              std::vector<int32_t>& out) const {
    if (text.empty()) return;
    const size_t want = out.size() + text.size() / 4 + 8;
    if (out.capacity() < want) out.reserve(want);

    std::string remapped;
    std::string tmp_key;
    std::vector<BpeSym> syms;
    std::vector<BpeHeapItem> heap_buf;
    remapped.reserve(128);
    tmp_key.reserve(64);
    syms.reserve(64);

    if (!allow_special || special.empty()) {
        encode_plain_view(*this, text, out, remapped, tmp_key, syms, heap_buf);
        return;
    }

    if (!special_index_.valid || special_index_.built_for_size != special.size()) {
        rebuild_special_index();
    }
    const SpecialIndex& idx = special_index_;
    if (idx.entries.empty()) {
        encode_plain_view(*this, text, out, remapped, tmp_key, syms, heap_buf);
        return;
    }

    // Single-pass scan matching leftmost, longest special token at each position.
    const char* data = text.data();
    const size_t n = text.size();
    size_t cursor = 0;
    size_t i = 0;
    while (i < n) {
        if (idx.single_first >= 0) {
            const void* p = std::memchr(data + i, idx.single_first, n - i);
            if (!p) break;
            i = size_t(static_cast<const char*>(p) - data);
        } else {
            while (i < n && !idx.has_first[static_cast<unsigned char>(data[i])]) i++;
            if (i >= n) break;
        }
        const unsigned char c0 = static_cast<unsigned char>(data[i]);
        const uint32_t b0 = idx.offsets[c0];
        const uint32_t b1 = idx.offsets[c0 + 1];
        const size_t rem = n - i;
        bool matched = false;
        for (uint32_t k = b0; k < b1; k++) {
            const SpecialEntry& e = idx.entries[k];
            if (e.tok.size() <= rem &&
                (e.tok.size() == 1 ||
                 std::memcmp(data + i + 1, e.tok.data() + 1, e.tok.size() - 1) == 0)) {
                if (i > cursor) {
                    encode_plain_view(*this, std::string_view(data + cursor, i - cursor),
                                      out, remapped, tmp_key, syms, heap_buf);
                }
                out.push_back(e.id);
                i += e.tok.size();
                cursor = i;
                matched = true;
                break;
            }
        }
        if (!matched) i++;
    }
    if (cursor < n) {
        encode_plain_view(*this, std::string_view(data + cursor, n - cursor),
                          out, remapped, tmp_key, syms, heap_buf);
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;
    out.reserve(text.size() / 4 + 8);
    encode_append(text, allow_special, out);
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
    constexpr int64_t kMaxVocabId = 10000000;
    const json::Value& model = v.at("model");
    F8_CHECK(model.at("type").s == "BPE", "only BPE tokenizers supported");
    int64_t max_id = -1;
    for (const auto& [tok, id] : model.at("vocab").obj) {
        const int64_t raw_id = id.as_int();
        F8_CHECK(raw_id >= 0 && raw_id < kMaxVocabId, "tokenizer: vocab id out of range");
        t.vocab[tok] = int32_t(raw_id);
        if (raw_id > max_id) max_id = raw_id;
    }
    if (max_id >= 0) t.id_to_token.resize(size_t(max_id) + 1u);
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
            const int64_t raw_id = at.at("id").as_int();
            F8_CHECK(raw_id >= 0 && raw_id < kMaxVocabId, "tokenizer: added_token id out of range");
            const int32_t id = int32_t(raw_id);
            const std::string& content = at.at("content").s;
            t.special[content] = id;
            if (size_t(id) >= t.id_to_token.size())
                t.id_to_token.resize(size_t(id) + 1u);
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
    t.rebuild_special_index();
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
            const std::string_view mv(m);
            t.merge_rank[merge_hash(mv.substr(0, sp), mv.substr(sp + 1))] = int32_t(rank);
        }
    }

    t.bos_id = int32_t(kv_u64(g, "tokenizer.ggml.bos_token_id", uint64_t(-1)));
    t.eos_id = int32_t(kv_u64(g, "tokenizer.ggml.eos_token_id", uint64_t(-1)));
    t.eot_id = int32_t(kv_u64(g, "tokenizer.ggml.eot_token_id", uint64_t(-1)));
    t.eom_id = int32_t(kv_u64(g, "tokenizer.ggml.eom_token_id", uint64_t(-1)));
    t.mask_id = int32_t(kv_u64(g, "tokenizer.ggml.mask_token_id", uint64_t(-1)));

    const std::string pre = kv_str(g, "tokenizer.ggml.pre", "");
    if (pre == "inkling2") {
        t.pre_kind = PreTokenizerKind::Gpt4o;
        t.ignore_merges = true;
    } else if (pre == "llama4" || pre == "gpt-4o" || pre == "kanana2" || pre == "talkie") {
        t.pre_kind = PreTokenizerKind::Gpt4o;
        t.ignore_merges = false;
    } else {
        t.pre_kind = PreTokenizerKind::Qwen2;
        t.ignore_merges = true;
    }
    t.rebuild_special_index();
    return t;
}

}  // namespace f8
