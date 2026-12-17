// Round-trip test: write a tiny synthetic GGUF v3, read it back with the
// parser, verify metadata, tensor table and integrity checks.
#include "format/gguf.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace f8;

static void put_u32(std::vector<uint8_t>& b, uint32_t x) {
    for (int i = 0; i < 4; i++) b.push_back(uint8_t(x >> (8 * i)));
}
static void put_u64(std::vector<uint8_t>& b, uint64_t x) {
    for (int i = 0; i < 8; i++) b.push_back(uint8_t(x >> (8 * i)));
}
static void put_f32(std::vector<uint8_t>& b, float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    put_u32(b, x);
}
static void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

int main() {
    std::vector<uint8_t> g;
    // header
    g.insert(g.end(), {'G', 'G', 'U', 'F'});
    put_u32(g, 3);          // version
    put_u64(g, 2);          // tensor count
    put_u64(g, 5);          // kv count

    // kv: arch
    put_str(g, "general.architecture");
    put_u32(g, GGUF_STRING);
    put_str(g, "glm5next");
    // kv: layer count
    put_str(g, "test.num_layers");
    put_u32(g, GGUF_UINT32);
    put_u32(g, 45);
    // kv: rope freq
    put_str(g, "test.freq");
    put_u32(g, GGUF_FLOAT32);
    put_f32(g, 10000.0f);
    // kv: bool flag (1 byte in GGUF v3 spec)
    put_str(g, "test.flag");
    put_u32(g, GGUF_BOOL);
    g.push_back(1);
    // kv: string array
    put_str(g, "test.layer_types");
    put_u32(g, GGUF_ARRAY);
    put_u32(g, GGUF_STRING);
    put_u64(g, 3);
    for (auto s : {"linear_attention", "deepseek_sparse_attention", "linear_attention"})
        put_str(g, s);

    // tensor infos
    // t1: "blk.0.attn_q" F32 [4, 8] = 128 bytes
    put_str(g, "blk.0.attn_q");
    put_u32(g, 2);
    put_u64(g, 4);
    put_u64(g, 8);
    put_u32(g, GGML_F32);
    put_u64(g, 0);  // offset
    // t2: "blk.0.attn_k" Q8_0 [32, 8] = 8 blocks * 34 = 272 bytes, offset 128
    put_str(g, "blk.0.attn_k");
    put_u32(g, 2);
    put_u64(g, 32);
    put_u64(g, 8);
    put_u32(g, GGML_Q8_0);
    put_u64(g, 128);

    // pad to 32-byte alignment for data section
    uint64_t cur = g.size();
    uint64_t data_base = (cur + 31) / 32 * 32;
    g.resize(data_base, 0);
    // t1 payload: 32 floats
    for (int i = 0; i < 32; i++) put_f32(g, float(i));
    // t2 payload: 8 q8_0 blocks: scale f16 + 32 bytes. Use 0xFF filler.
    for (int i = 0; i < 8 * 34; i++) g.push_back(0xAB);

    auto path = std::filesystem::temp_directory_path() / "f8_test.gguf";
    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(g.data()), g.size());
    }

    try {
        GgufFile gg(path.string());
        if (gg.arch() != "glm5next") { printf("FAIL arch\n"); return 1; }
        if (kv_u64(gg, "test.num_layers") != 45) { printf("FAIL num_layers\n"); return 1; }
        if (kv_f64(gg, "test.freq") != 10000.0) { printf("FAIL freq\n"); return 1; }
        auto flag = gg.kvs().at("test.flag");
        if (!std::get<bool>(flag.v)) { printf("FAIL flag\n"); return 1; }
        auto& lt = std::get<std::vector<std::string>>(gg.kvs().at("test.layer_types").v);
        if (lt.size() != 3 || lt[1] != "deepseek_sparse_attention") { printf("FAIL layer_types\n"); return 1; }
        const TensorInfo* t1 = gg.find_tensor("blk.0.attn_q");
        const TensorInfo* t2 = gg.find_tensor("blk.0.attn_k");
        if (!t1 || !t2) { printf("FAIL tensors missing\n"); return 1; }
        if (t1->size != 128 || t2->size != 272) { printf("FAIL sizes\n"); return 1; }
        const float* d1 = reinterpret_cast<const float*>(gg.tensor_data(*t1));
        if (d1[0] != 0.f || d1[31] != 31.f) { printf("FAIL payload\n"); return 1; }
        printf("gguf test: OK\n");
        return 0;
    } catch (const std::exception& e) {
        printf("FAIL exception: %s\n", e.what());
        return 1;
    }
}
