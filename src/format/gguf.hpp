#pragma once
// Minimal GGUF v3 reader over an mmap'd file. Parses header + KV metadata +
// tensor table, exposes tensor data as raw pointers into the mapping. No
// decode: tensor payloads stay in whatever GGML quant they are stored in.

#include "core/common.hpp"
#include "core/mmap.hpp"

#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace f8 {

enum GgufType : uint32_t {
    GGUF_UINT8 = 0,
    GGUF_INT8,
    GGUF_UINT16,
    GGUF_INT16,
    GGUF_UINT32,
    GGUF_INT32,
    GGUF_FLOAT32,
    GGUF_BOOL,
    GGUF_STRING,
    GGUF_ARRAY,
    GGUF_UINT64,
    GGUF_INT64,
    GGUF_FLOAT64,
};

enum GgmlType : uint32_t {
    GGML_F32 = 0,
    GGML_F16 = 1,
    GGML_Q4_0 = 2,
    GGML_Q4_1 = 3,
    GGML_Q5_0 = 6,
    GGML_Q5_1 = 7,
    GGML_Q8_0 = 8,
    GGML_Q8_1 = 9,
    GGML_Q2_K = 10,
    GGML_Q3_K = 11,
    GGML_Q4_K = 12,
    GGML_Q5_K = 13,
    GGML_Q6_K = 14,
    GGML_Q8_K = 15,
    GGML_IQ2_XXS = 16,
    GGML_IQ2_XS = 17,
    GGML_IQ3_XXS = 18,
    GGML_IQ1_S = 19,
    GGML_IQ4_NL = 20,
    GGML_IQ3_S = 21,
    GGML_IQ2_S = 22,
    GGML_IQ4_XS = 23,
    GGML_I8 = 24,
    GGML_I16 = 25,
    GGML_I32 = 26,
    GGML_I64 = 27,
    GGML_F64 = 28,
    GGML_IQ1_M = 29,
    GGML_BF16 = 30,
    GGML_TQ1_0 = 34,
    GGML_TQ2_0 = 35,
    GGML_MXFP4 = 39,
};

// GGML block layout: elements per block and bytes per block. Offsets in the
// GGUF tensor table only line up if this table matches the writer's.
struct TypeLayout {
    uint32_t id;          // ggml type enum
    uint64_t block_size;  // elements per block
    uint64_t type_size;   // bytes per block
    const char* name;
};

const TypeLayout* ggml_layout(uint32_t type);

struct GgufValue {
    GgufType type = GGUF_INT32;
    std::variant<uint64_t, int64_t, double, bool, std::string,
                 std::vector<std::string>>
        v{uint64_t(0)};
    // arrays of scalar values are stored in the numeric slots above as their
    // common 64-bit representation only when single-valued; full arrays are
    // kept as vectors of 64-bit ints via a second map to stay simple.
    std::vector<uint64_t> arr;  // populated when type == GGUF_ARRAY (numeric)
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;  // ne[0..n_dims-1], row-major ggml order
    uint32_t type = 0;
    uint32_t shard = 0; // shard index inside GgufFile::files_
    uint64_t offset = 0;  // relative to shard data section start
    uint64_t size = 0;    // bytes of tensor payload
};

class GgufFile {
public:
    explicit GgufFile(const std::string& path, const std::string& ple_override_path = "");

    const std::map<std::string, GgufValue>& kvs() const { return kvs_; }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const TensorInfo* find_tensor(const std::string& name) const;
    const uint8_t* tensor_data(const TensorInfo& t) const {
        return files_[t.shard].data() + data_bases_[t.shard] + t.offset;
    }
    uint64_t data_base() const { return data_bases_.empty() ? 0 : data_bases_[0]; }
    uint32_t shard_count() const { return uint32_t(files_.size()); }
    std::string arch() const;  // general.architecture, empty if missing

private:
    std::vector<MappedFile> files_;
    std::vector<uint64_t> data_bases_;
    std::map<std::string, GgufValue> kvs_;
    std::vector<TensorInfo> tensors_;

    struct Cursor {
        const uint8_t* p;
        const uint8_t* end;
        size_t remaining() const { return size_t(end - p); }
        uint8_t u8() { F8_CHECK(remaining() >= 1u, "gguf: unexpected EOF"); return *p++; }
        uint16_t u16() { F8_CHECK(remaining() >= 2u, "gguf: unexpected EOF"); uint16_t x; memcpy(&x, p, 2); p += 2; return x; }
        uint32_t u32() { F8_CHECK(remaining() >= 4u, "gguf: unexpected EOF"); uint32_t x; memcpy(&x, p, 4); p += 4; return x; }
        uint64_t u64() { F8_CHECK(remaining() >= 8u, "gguf: unexpected EOF"); uint64_t x; memcpy(&x, p, 8); p += 8; return x; }
        int64_t i64() { F8_CHECK(remaining() >= 8u, "gguf: unexpected EOF"); int64_t x; memcpy(&x, p, 8); p += 8; return x; }
        double f64() { F8_CHECK(remaining() >= 8u, "gguf: unexpected EOF"); double x; memcpy(&x, p, 8); p += 8; return x; }
        std::string str() {
            uint64_t n = u64();
            F8_CHECK(n <= remaining(), "gguf: string overruns file");
            std::string s(reinterpret_cast<const char*>(p), size_t(n));
            p += size_t(n);
            return s;
        }
    };
    void parse_shard(uint32_t shard_idx, bool load_kvs, bool replace_existing);
};

// Lightweight single-shard architecture probe (avoids mapping/parsing all split shards twice).
std::string probe_gguf_arch(const std::string& path);

// helpers to pull common KV shapes
uint64_t kv_u64(const GgufFile& g, const std::string& key, uint64_t def = 0);
double kv_f64(const GgufFile& g, const std::string& key, double def = 0);
bool kv_bool(const GgufFile& g, const std::string& key, bool def = false);
std::string kv_str(const GgufFile& g, const std::string& key, const std::string& def = "");
std::vector<int32_t> kv_i32_arr(const GgufFile& g, const std::string& key);
std::vector<uint8_t> kv_bool_arr(const GgufFile& g, const std::string& key);
uint64_t tensor_nbytes(const TensorInfo& t);

}  // namespace f8
