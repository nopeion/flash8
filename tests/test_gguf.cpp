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

        // Test 2: Split-GGUF 2-shard auto-discovery + external --ple override
        auto make_shard = [](const std::filesystem::path& out_p, uint32_t split_no,
                             uint32_t split_cnt, const std::string& tname, float val0) {
            std::vector<uint8_t> b;
            b.insert(b.end(), {'G', 'G', 'U', 'F'});
            put_u32(b, 3);
            put_u64(b, 1);
            put_u64(b, split_cnt > 0 ? 3 : 1);
            put_str(b, "general.architecture");
            put_u32(b, GGUF_STRING);
            put_str(b, "qwen4exp");
            if (split_cnt > 0) {
                put_str(b, "split.no");
                put_u32(b, GGUF_UINT16);
                b.push_back(uint8_t(split_no & 0xFF));
                b.push_back(uint8_t((split_no >> 8) & 0xFF));
                put_str(b, "split.count");
                put_u32(b, GGUF_UINT16);
                b.push_back(uint8_t(split_cnt & 0xFF));
                b.push_back(uint8_t((split_cnt >> 8) & 0xFF));
            }
            put_str(b, tname);
            put_u32(b, 1);
            put_u64(b, 4);
            put_u32(b, GGML_F32);
            put_u64(b, 0);
            uint64_t sz = b.size();
            b.resize((sz + 31) / 32 * 32, 0);
            for (int i = 0; i < 4; i++) put_f32(b, val0 + float(i));
            std::ofstream f(out_p, std::ios::binary);
            f.write(reinterpret_cast<const char*>(b.data()), b.size());
        };

        auto tmp = std::filesystem::temp_directory_path();
        auto s1 = tmp / "f8_split_test-00001-of-00002.gguf";
        auto s2 = tmp / "f8_split_test-00002-of-00002.gguf";
        auto ple = tmp / "f8_ple_override.gguf_file";
        make_shard(s1, 0, 2, "blk.0.weight", 10.0f);
        make_shard(s2, 1, 2, "per_layer_token_embd.weight", 20.0f);
        make_shard(ple, 0, 0, "per_layer_token_embd.weight", 99.0f);

        {
            GgufFile gs(s1.string());
            if (gs.shard_count() != 2) { printf("FAIL split shard_count\n"); return 1; }
            const TensorInfo* a = gs.find_tensor("blk.0.weight");
            const TensorInfo* b = gs.find_tensor("per_layer_token_embd.weight");
            if (!a || !b) { printf("FAIL split tensors missing\n"); return 1; }
            if (*reinterpret_cast<const float*>(gs.tensor_data(*a)) != 10.0f) { printf("FAIL split s1 data\n"); return 1; }
            if (*reinterpret_cast<const float*>(gs.tensor_data(*b)) != 20.0f) { printf("FAIL split s2 data\n"); return 1; }
        }
        {
            // Override bundled shard 2 with --ple
            GgufFile gp(s1.string(), ple.string());
            const TensorInfo* b = gp.find_tensor("per_layer_token_embd.weight");
            if (!b || *reinterpret_cast<const float*>(gp.tensor_data(*b)) != 99.0f) {
                printf("FAIL ple override\n"); return 1;
            }
        }
        {
            // Missing shard 2 is allowed when --ple supplies the Engram table
            std::error_code ec;
            std::filesystem::remove(s2, ec);
            GgufFile gp2(s1.string(), ple.string());
            const TensorInfo* a = gp2.find_tensor("blk.0.weight");
            const TensorInfo* b = gp2.find_tensor("per_layer_token_embd.weight");
            if (!a || !b || *reinterpret_cast<const float*>(gp2.tensor_data(*b)) != 99.0f) {
                printf("FAIL ple without s2\n"); return 1;
            }
        }

        // Test 3: Lightweight probe_gguf_arch() + malformed GGUF overflow / OOB rejection
        if (probe_gguf_arch(path.string()) != "glm5next") {
            printf("FAIL probe_gguf_arch\n"); return 1;
        }
        {
            // Tensor dims [2^32, 2^32] -> 64-bit multiplication overflow must be rejected
            std::vector<uint8_t> bad;
            bad.insert(bad.end(), {'G', 'G', 'U', 'F'});
            put_u32(bad, 3);
            put_u64(bad, 1);  // 1 tensor
            put_u64(bad, 0);  // 0 kvs
            put_str(bad, "evil.weight");
            put_u32(bad, 2);
            put_u64(bad, 1ull << 32);
            put_u64(bad, 1ull << 32);
            put_u32(bad, GGML_F32);
            put_u64(bad, 0);
            bad.resize((bad.size() + 31) / 32 * 32 + 64, 0);
            auto bad_p = tmp / "f8_bad_overflow.gguf";
            { std::ofstream f(bad_p, std::ios::binary); f.write(reinterpret_cast<const char*>(bad.data()), bad.size()); }
            bool threw = false;
            try { GgufFile gb(bad_p.string()); } catch (const std::exception&) { threw = true; }
            std::error_code ec;
            std::filesystem::remove(bad_p, ec);
            if (!threw) { printf("FAIL did not reject 64-bit tensor dim overflow\n"); return 1; }
        }
        {
            // Tensor offset near UINT64_MAX -> wraparound must be rejected
            std::vector<uint8_t> bad;
            bad.insert(bad.end(), {'G', 'G', 'U', 'F'});
            put_u32(bad, 3);
            put_u64(bad, 1);
            put_u64(bad, 0);
            put_str(bad, "evil_off.weight");
            put_u32(bad, 1);
            put_u64(bad, 4);
            put_u32(bad, GGML_F32);
            put_u64(bad, UINT64_MAX - 8ull);
            bad.resize((bad.size() + 31) / 32 * 32 + 64, 0);
            auto bad_p = tmp / "f8_bad_offset.gguf";
            { std::ofstream f(bad_p, std::ios::binary); f.write(reinterpret_cast<const char*>(bad.data()), bad.size()); }
            bool threw = false;
            try { GgufFile gb(bad_p.string()); } catch (const std::exception&) { threw = true; }
            std::error_code ec;
            std::filesystem::remove(bad_p, ec);
            if (!threw) { printf("FAIL did not reject wraparound tensor offset\n"); return 1; }
        }

        printf("gguf test: OK\n");
        return 0;
    } catch (const std::exception& e) {
        printf("FAIL exception: %s\n", e.what());
        return 1;
    }
}
