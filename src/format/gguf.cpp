#include "format/gguf.hpp"

#include "core/common.hpp"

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

GgufFile::GgufFile(const std::string& path) : file_(path) { parse(); }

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
    uint64_t n = 1;
    for (auto d : t.dims) n *= d;
    uint64_t blocks = (n + lay->block_size - 1) / lay->block_size;
    return blocks * lay->type_size;
}

void GgufFile::parse() {
    const uint8_t* p = file_.data();
    const uint8_t* end = file_.data() + file_.size();
    F8_CHECK(file_.size() >= 24, "gguf: file too small");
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
                sv.reserve(size_t(n));
                for (uint64_t j = 0; j < n; j++) sv.push_back(c.str());
                v.v = std::move(sv);
            } else {
                v.arr.reserve(size_t(n));
                for (uint64_t j = 0; j < n; j++) {
                    auto elem = read_value(static_cast<GgufType>(elem_type));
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
            kvs_[std::move(key)] = std::move(v);
        } else {
            kvs_[std::move(key)] = read_value(static_cast<GgufType>(vt));
        }
    }

    tensors_.reserve(size_t(n_tensors));
    for (uint64_t i = 0; i < n_tensors; i++) {
        TensorInfo t;
        t.name = c.str();
        uint32_t n_dims = c.u32();
        F8_CHECK(n_dims >= 1 && n_dims <= 4, "gguf: bad n_dims");
        t.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; d++) t.dims[d] = c.u64();
        t.type = c.u32();
        t.offset = c.u64();
        t.size = tensor_nbytes(t);
        tensors_.push_back(std::move(t));
    }

    uint64_t cur = uint64_t(c.p - file_.data());
    data_base_ = (cur + 31) / 32 * 32;
    // integrity check: every tensor must land inside the file
    uint64_t max_end = 0;
    for (const auto& t : tensors_) {
        F8_CHECK(t.offset + t.size <= file_.size() - data_base_,
                 "gguf: tensor " + t.name + " overruns file");
        max_end = std::max(max_end, t.offset + t.size);
    }
    F8_CHECK(data_base_ + max_end <= file_.size(), "gguf: data section overruns file");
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

std::string kv_str(const GgufFile& g, const std::string& key, const std::string& def) {
    auto it = g.kvs().find(key);
    if (it == g.kvs().end()) return def;
    if (auto* s = std::get_if<std::string>(&it->second.v)) return *s;
    return def;
}

}  // namespace f8
