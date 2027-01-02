#include "format/gguf.hpp"

#include "core/common.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <limits>

namespace f8 {

const TypeLayout* ggml_layout(uint32_t type) {
    static const TypeLayout table[] = {
        {GGML_F32, 1, 4, "F32"},        {GGML_F16, 1, 2, "F16"},
        {GGML_Q4_0, 32, 18, "Q4_0"},    {GGML_Q4_1, 32, 20, "Q4_1"},
        {GGML_Q5_0, 32, 22, "Q5_0"},    {GGML_Q5_1, 32, 24, "Q5_1"},
        {GGML_Q8_0, 32, 34, "Q8_0"},    {GGML_Q2_K, 256, 84, "Q2_K"},
        {GGML_Q3_K, 256, 110, "Q3_K"},  {GGML_Q4_K, 256, 144, "Q4_K"},
        {GGML_Q5_K, 256, 176, "Q5_K"},  {GGML_Q6_K, 256, 210, "Q6_K"},
        {GGML_Q8_K, 256, 264, "Q8_K"},
        {GGML_IQ2_XXS, 256, 66, "IQ2_XXS"}, {GGML_IQ2_XS, 256, 74, "IQ2_XS"},
        {GGML_IQ3_XXS, 256, 98, "IQ3_XXS"}, {GGML_IQ1_S, 256, 50, "IQ1_S"},
        {GGML_IQ4_NL, 32, 18, "IQ4_NL"},    {GGML_IQ3_S, 256, 110, "IQ3_S"},
        {GGML_IQ2_S, 256, 74, "IQ2_S"},     {GGML_IQ4_XS, 256, 136, "IQ4_XS"},
        {GGML_I8, 1, 1, "I8"},  {GGML_I16, 1, 2, "I16"},
        {GGML_I32, 1, 4, "I32"}, {GGML_I64, 1, 8, "I64"},
        {GGML_F64, 1, 8, "F64"}, {GGML_IQ1_M, 256, 56, "IQ1_M"},
        {GGML_BF16, 1, 2, "BF16"},
        {GGML_TQ1_0, 256, 36, "TQ1_0"}, {GGML_TQ2_0, 256, 84, "TQ2_0"},
        {GGML_MXFP4, 32, 17, "MXFP4"},
    };
    for (const auto& t : table)
        if (t.id == type) return &t;
    return nullptr;
}

namespace {

std::string derive_split_path(const std::string& first_path, uint32_t idx_1based,
                              uint32_t split_count) {
    char expected_tail[48];
    snprintf(expected_tail, sizeof(expected_tail), "-00001-of-%05u.gguf", split_count);
    const std::string tail(expected_tail);
    if (first_path.size() >= tail.size() &&
        first_path.compare(first_path.size() - tail.size(), tail.size(), tail) == 0) {
        char new_tail[48];
        snprintf(new_tail, sizeof(new_tail), "-%05u-of-%05u.gguf", idx_1based, split_count);
        return first_path.substr(0, first_path.size() - tail.size()) + new_tail;
    }
    // Generic fallback: locate "-00001-of-" anywhere near the end of the path.
    const std::string marker = "-00001-of-";
    const size_t pos = first_path.rfind(marker);
    if (pos != std::string::npos) {
        char repl[24];
        snprintf(repl, sizeof(repl), "-%05u-of-", idx_1based);
        return first_path.substr(0, pos) + repl + first_path.substr(pos + marker.size());
    }
    return "";
}

}  // namespace

GgufFile::GgufFile(const std::string& path, const std::string& ple_override_path) {
    files_.emplace_back(path);
    data_bases_.push_back(0);
    parse_shard(0, /*load_kvs=*/true, /*replace_existing=*/false);

    const uint64_t split_count = kv_u64(*this, "split.count", 1);
    const uint64_t split_no = kv_u64(*this, "split.no", 0);
    if (split_count > 1) {
        F8_CHECK(split_no == 0,
                 "gguf: pass the first split shard (-00001-of-NNNNN.gguf), got split.no=" +
                 std::to_string(split_no));
        for (uint32_t s = 2; s <= uint32_t(split_count); s++) {
            const std::string spath = derive_split_path(path, s, uint32_t(split_count));
            F8_CHECK(!spath.empty(), "gguf: cannot derive split shard path from " + path);
            std::error_code ec;
            if (!std::filesystem::exists(spath, ec)) {
                if (!ple_override_path.empty()) {
                    // Matches llama.cpp --ple behavior: sibling shard may be omitted when
                    // an external per-layer embedding (Engram) table is supplied.
                    continue;
                }
                F8_CHECK(false, "gguf: missing split shard file: " + spath);
            }
            const uint32_t shard_idx = uint32_t(files_.size());
            files_.emplace_back(spath);
            data_bases_.push_back(0);
            parse_shard(shard_idx, /*load_kvs=*/false, /*replace_existing=*/false);
        }
    }

    if (!ple_override_path.empty()) {
        const uint32_t shard_idx = uint32_t(files_.size());
        files_.emplace_back(ple_override_path);
        data_bases_.push_back(0);
        parse_shard(shard_idx, /*load_kvs=*/false, /*replace_existing=*/true);
    }
}

std::string GgufFile::arch() const {
    auto it = kvs_.find("general.architecture");
    if (it == kvs_.end() || !std::holds_alternative<std::string>(it->second.v))
        return "";
    return std::get<std::string>(it->second.v);
}

uint64_t tensor_nbytes(const TensorInfo& t) {
    const TypeLayout* lay = ggml_layout(t.type);
    F8_CHECK(lay, ("unknown ggml type " + std::to_string(t.type) +
                   " for tensor " + t.name).c_str());
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    uint64_t n = 1;
    for (auto d : t.dims) {
        if (d == 0) return 0;
        F8_CHECK(n <= kMaxU64 / d, "gguf: tensor dim overflow in " + t.name);
        n *= d;
    }
    F8_CHECK(n <= kMaxU64 - (lay->block_size - 1u), "gguf: tensor block overflow in " + t.name);
    uint64_t blocks = (n + lay->block_size - 1u) / lay->block_size;
    F8_CHECK(blocks <= kMaxU64 / lay->type_size, "gguf: tensor byte-size overflow in " + t.name);
    return blocks * lay->type_size;
}

void GgufFile::parse_shard(uint32_t shard_idx, bool load_kvs, bool replace_existing) {
    const MappedFile& mf = files_[shard_idx];
    const uint8_t* p = mf.data();
    const uint8_t* end = mf.data() + mf.size();
    F8_CHECK(mf.size() >= 24, "gguf: file too small");
    F8_CHECK(memcmp(p, "GGUF", 4) == 0, "gguf: bad magic");
    uint32_t version = *reinterpret_cast<const uint32_t*>(p + 4);
    F8_CHECK(version >= 2 && version <= 3, "gguf: unsupported version");
    Cursor c{p + 8, end};
    uint64_t n_tensors = c.u64();
    uint64_t n_kv = c.u64();

    auto read_value = [&](GgufType t) -> GgufValue {
        GgufValue v;
        v.type = t;
        switch (t) {
            case GGUF_UINT8: v.v = uint64_t(c.u8()); break;
            case GGUF_INT8: v.v = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(c.u8()))); break;
            case GGUF_UINT16: v.v = uint64_t(c.u16()); break;
            case GGUF_INT16: v.v = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(c.u16()))); break;
            case GGUF_UINT32: v.v = uint64_t(c.u32()); break;
            case GGUF_INT32: v.v = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(c.u32()))); break;
            case GGUF_FLOAT32: {
                uint32_t raw = c.u32();
                float f;
                memcpy(&f, &raw, 4);
                v.v = double(f);
                break;
            }
            case GGUF_BOOL: v.v = bool(c.u8() != 0); break;
            case GGUF_STRING: v.v = c.str(); break;
            case GGUF_UINT64: v.v = c.u64(); break;
            case GGUF_INT64: v.v = static_cast<uint64_t>(c.i64()); break;
            case GGUF_FLOAT64: v.v = c.f64(); break;
            default:
                throw Error("gguf: unexpected value type " + std::to_string(int(t)));
        }
        return v;
    };

    uint64_t shard_align = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key = c.str();
        uint32_t vt = c.u32();
        if (vt == GGUF_ARRAY) {
            uint32_t elem_type = c.u32();
            uint64_t n = c.u64();
            GgufValue v;
            v.type = GGUF_ARRAY;
            if (elem_type == GGUF_STRING) {
                std::vector<std::string> sv;
                F8_CHECK(n <= c.remaining() / 8u, "gguf: string array count overruns file");
                if (load_kvs) sv.reserve(size_t(n));
                for (uint64_t j = 0; j < n; j++) {
                    std::string s = c.str();
                    if (load_kvs) sv.push_back(std::move(s));
                }
                if (load_kvs) v.v = std::move(sv);
            } else {
                F8_CHECK(n <= c.remaining(), "gguf: array count overruns file");
                if (load_kvs) v.arr.reserve(size_t(n));
                for (uint64_t j = 0; j < n; j++) {
                    auto elem = read_value(static_cast<GgufType>(elem_type));
                    if (!load_kvs) continue;
                    if (auto* u = std::get_if<uint64_t>(&elem.v)) {
                        v.arr.push_back(*u);
                    } else if (auto* b = std::get_if<bool>(&elem.v)) {
                        v.arr.push_back(*b ? 1ULL : 0ULL);
                    } else if (auto* d = std::get_if<double>(&elem.v)) {
                        uint64_t bits = 0;
                        memcpy(&bits, d, 8);
                        v.arr.push_back(bits);
                    }
                }
            }
            if (load_kvs) kvs_[std::move(key)] = std::move(v);
        } else {
            auto val = read_value(static_cast<GgufType>(vt));
            if (key == "general.alignment") {
                if (auto* u = std::get_if<uint64_t>(&val.v); u && *u > 0) shard_align = *u;
            }
            if (load_kvs) kvs_[std::move(key)] = std::move(val);
        }
    }

    F8_CHECK(n_tensors <= c.remaining() / 24u, "gguf: tensor count overruns file");
    std::vector<TensorInfo> shard_tensors;
    shard_tensors.reserve(size_t(n_tensors));
    for (uint64_t i = 0; i < n_tensors; i++) {
        TensorInfo t;
        t.name = c.str();
        uint32_t n_dims = c.u32();
        F8_CHECK(n_dims >= 1 && n_dims <= 4, "gguf: bad n_dims");
        t.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; d++) t.dims[d] = c.u64();
        t.type = c.u32();
        t.shard = shard_idx;
        t.offset = c.u64();
        t.size = tensor_nbytes(t);
        shard_tensors.push_back(std::move(t));
    }

    uint64_t cur = uint64_t(c.p - mf.data());
    F8_CHECK(cur <= std::numeric_limits<uint64_t>::max() - (shard_align - 1u), "gguf: alignment overflow");
    uint64_t base = (cur + shard_align - 1u) / shard_align * shard_align;
    F8_CHECK(base <= mf.size(), "gguf: header overruns file");
    data_bases_[shard_idx] = base;

    const uint64_t data_avail = mf.size() - base;
    for (const auto& t : shard_tensors) {
        F8_CHECK(t.offset <= data_avail && t.size <= data_avail - t.offset,
                 "gguf: tensor " + t.name + " overruns file");
    }

    if (!replace_existing) {
        tensors_.reserve(tensors_.size() + shard_tensors.size());
        for (auto& t : shard_tensors) tensors_.push_back(std::move(t));
    } else {
        for (auto& t : shard_tensors) {
            bool replaced = false;
            for (auto& existing : tensors_) {
                if (existing.name == t.name) {
                    existing = std::move(t);
                    replaced = true;
                    break;
                }
            }
            if (!replaced) tensors_.push_back(std::move(t));
        }
    }
}

std::string probe_gguf_arch(const std::string& path) {
    MappedFile mf(path);
    F8_CHECK(mf.size() >= 24, "gguf: file too small");
    const uint8_t* p = mf.data();
    const uint8_t* end = mf.data() + mf.size();
    F8_CHECK(memcmp(p, "GGUF", 4) == 0, "gguf: bad magic");
    uint32_t version = *reinterpret_cast<const uint32_t*>(p + 4);
    F8_CHECK(version >= 2 && version <= 3, "gguf: unsupported version");
    auto rem = [&]() -> size_t { return size_t(end - p); };
    auto u32 = [&]() -> uint32_t { F8_CHECK(rem() >= 4u, "gguf: EOF"); uint32_t x; memcpy(&x, p, 4); p += 4; return x; };
    auto u64 = [&]() -> uint64_t { F8_CHECK(rem() >= 8u, "gguf: EOF"); uint64_t x; memcpy(&x, p, 8); p += 8; return x; };
    auto skip = [&](uint64_t n) { F8_CHECK(n <= rem(), "gguf: EOF"); p += size_t(n); };
    auto str = [&]() -> std::string {
        uint64_t n = u64();
        F8_CHECK(n <= rem(), "gguf: string overruns file");
        std::string s(reinterpret_cast<const char*>(p), size_t(n));
        p += size_t(n);
        return s;
    };
    auto elem_size = [](uint32_t t) -> uint64_t {
        switch (t) {
            case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: return 1;
            case GGUF_UINT16: case GGUF_INT16: return 2;
            case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: return 4;
            case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: return 8;
            default: return 0;
        }
    };
    p += 8;
    (void)u64();  // n_tensors
    uint64_t n_kv = u64();
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key = str();
        uint32_t vt = u32();
        if (vt == GGUF_STRING) {
            std::string val = str();
            if (key == "general.architecture") return val;
        } else if (vt == GGUF_ARRAY) {
            uint32_t et = u32();
            uint64_t n = u64();
            if (et == GGUF_STRING) {
                F8_CHECK(n <= rem() / 8u, "gguf: array overruns file");
                for (uint64_t j = 0; j < n; j++) skip(u64());
            } else {
                uint64_t es = elem_size(et);
                F8_CHECK(es > 0 && n <= rem() / es, "gguf: array overruns file");
                skip(n * es);
            }
        } else {
            uint64_t es = elem_size(vt);
            F8_CHECK(es > 0, "gguf: unexpected value type");
            skip(es);
        }
    }
    return "";
}

const TensorInfo* GgufFile::find_tensor(const std::string& name) const {
    for (const auto& t : tensors_)
        if (t.name == name) return &t;
    return nullptr;
}

uint64_t kv_u64(const GgufFile& g, const std::string& key, uint64_t def) {
    auto it = g.kvs().find(key);
    if (it == g.kvs().end()) return def;
    if (auto* v = std::get_if<uint64_t>(&it->second.v)) return *v;
    if (auto* d = std::get_if<double>(&it->second.v)) return uint64_t(*d);
    return def;
}

double kv_f64(const GgufFile& g, const std::string& key, double def) {
    auto it = g.kvs().find(key);
    if (it == g.kvs().end()) return def;
    if (auto* d = std::get_if<double>(&it->second.v)) return *d;
    if (auto* v = std::get_if<uint64_t>(&it->second.v)) return double(*v);
    return def;
}

bool kv_bool(const GgufFile& g, const std::string& key, bool def) {
    auto it = g.kvs().find(key);
    if (it == g.kvs().end()) return def;
    if (auto* b = std::get_if<bool>(&it->second.v)) return *b;
    if (auto* u = std::get_if<uint64_t>(&it->second.v)) return *u != 0;
    return def;
}

std::string kv_str(const GgufFile& g, const std::string& key, const std::string& def) {
    auto it = g.kvs().find(key);
    if (it == g.kvs().end()) return def;
    if (auto* s = std::get_if<std::string>(&it->second.v)) return *s;
    return def;
}

std::vector<int32_t> kv_i32_arr(const GgufFile& g, const std::string& key) {
    std::vector<int32_t> out;
    auto it = g.kvs().find(key);
    if (it == g.kvs().end() || it->second.type != GGUF_ARRAY) return out;
    out.reserve(it->second.arr.size());
    for (uint64_t u : it->second.arr) {
        out.push_back(static_cast<int32_t>(static_cast<int64_t>(u)));
    }
    return out;
}

std::vector<uint8_t> kv_bool_arr(const GgufFile& g, const std::string& key) {
    std::vector<uint8_t> out;
    auto it = g.kvs().find(key);
    if (it == g.kvs().end() || it->second.type != GGUF_ARRAY) return out;
    out.reserve(it->second.arr.size());
    for (uint64_t u : it->second.arr) {
        out.push_back(u != 0 ? uint8_t(1) : uint8_t(0));
    }
    return out;
}

}  // namespace f8
