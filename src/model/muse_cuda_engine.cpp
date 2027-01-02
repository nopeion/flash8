#include "model/muse_cuda_engine.hpp"

#include "core/common.hpp"
#include "format/gguf.hpp"
#include "ops/cpu/quant.hpp"
#include "ops/cuda/quant_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#if !defined(_WIN32)
#include <sys/types.h>
#endif

namespace f8 {

namespace {

static constexpr uint32_t kSwaRingMargin = 64u;
static constexpr uint32_t kMaxSpecBlock = 16u;
static constexpr uint32_t kDFlashInjectChunk = 256u;
static constexpr uint32_t kTopkWidth = 64u;
static constexpr uint32_t kNgramLookback = 16384u;
static constexpr size_t kWeightAlign = 256u;
static constexpr size_t kGpuEmbdReserveBytes = 1536ULL << 20;
static constexpr size_t kLowVramThresholdBytes = 2ULL << 30;
static constexpr size_t kIoChunkBytes = 1ULL << 20;
static constexpr char kSessionMagic[8] = {'F', '8', 'M', 'U', 'S', 'E', '0', '1'};
static constexpr uint32_t kSessionVersion = 1u;

#define CUDA_CHECK(expr)                                                           \
    do {                                                                           \
        cudaError_t _f8_err = (expr);                                              \
        if (_f8_err != cudaSuccess) {                                              \
            throw f8::Error(std::string("CUDA error: ") +                          \
                            cudaGetErrorString(_f8_err) + " at " + #expr);         \
        }                                                                          \
    } while (0)

size_t align_up(size_t value, size_t alignment) {
    if (alignment <= 1u) return value;
    const size_t rem = value % alignment;
    if (rem == 0u) return value;
    const size_t add = alignment - rem;
    F8_CHECK(value <= (std::numeric_limits<size_t>::max)() - add,
             "align_up size overflow");
    return value + add;
}

size_t checked_mul(size_t a, size_t b, const char* label) {
    if (a == 0u || b == 0u) return 0u;
    F8_CHECK(a <= (std::numeric_limits<size_t>::max)() / b,
             std::string("size overflow computing ") + label);
    return a * b;
}

bool checked_add_u64(uint64_t& acc, uint64_t add) {
    if (acc > (std::numeric_limits<uint64_t>::max)() - add) return false;
    acc += add;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > (std::numeric_limits<uint64_t>::max)() / b) return false;
    out = a * b;
    return true;
}

bool is_gpu_dequant_type(uint32_t ggml_type) {
    switch (ggml_type) {
        case GGML_IQ4_NL:
        case GGML_Q4_K:
        case GGML_Q5_K:
        case GGML_Q6_K:
        case GGML_IQ4_XS:
        case GGML_Q8_0:
        case GGML_BF16:
        case GGML_F16:
        case GGML_F32:
            return true;
        default:
            return false;
    }
}

uint16_t f32_to_bf16_rne(float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return uint16_t((bits >> 16) | 0x0040u);
    }
    const uint32_t round_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return uint16_t((bits + round_bias) >> 16);
}

enum GraphMode : int {
    kGraphDecodeGreedy = 0,
    kGraphVerifyGreedy = 1,
    kGraphVerifyTopk64 = 2,
    kGraphVerifyFullLogits = 3,
    kNumGraphModes = 4,
};

struct DevQTensor {
    void* ptr = nullptr;
    uint32_t type = 0;
    size_t size = 0;
};

struct MuseDevBlock {
    bool is_swa = true;
    float* d_attn_norm = nullptr;
    float* d_attn_post_norm = nullptr;
    float* d_attn_q_norm = nullptr;
    float* d_attn_k_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_ffn_post_norm = nullptr;

    DevQTensor attn_q;
    DevQTensor attn_k;
    DevQTensor attn_v;
    DevQTensor attn_gate;
    DevQTensor attn_output;
    DevQTensor ffn_gate;
    DevQTensor ffn_up;
    DevQTensor ffn_down;

    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
};

struct DFlashDevBlock {
    float* d_attn_norm = nullptr;
    float* d_attn_conv_base = nullptr;
    float* d_attn_q_norm = nullptr;
    float* d_attn_k_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_ffn_conv_base = nullptr;

    DevQTensor attn_conv_proj;
    DevQTensor attn_q;
    DevQTensor attn_k;
    DevQTensor attn_v;
    DevQTensor attn_output;
    DevQTensor ffn_conv_proj;
    DevQTensor ffn_gate;
    DevQTensor ffn_up;
    DevQTensor ffn_down;

    uint16_t* d_k_ring_f16 = nullptr;
    uint16_t* d_v_ring_f16 = nullptr;
};

struct MuseSessionHeader {
    char magic[8];
    uint32_t version;
    uint32_t pos;
    uint32_t n_layers;
    uint32_t n_swa_layers;
    uint32_t n_global_layers;
    uint32_t sliding_window;
    uint32_t kv_row_bytes;
    uint32_t is_q4_kv;
    uint32_t swa_valid;
    uint32_t has_dflash;
    uint32_t dflash_layers;
    uint32_t dflash_kv_dim;
    uint32_t dflash_valid;
};

static inline double bytes_to_mib(size_t bytes) {
    return double(bytes) / double(1024ULL * 1024ULL);
}

static uint16_t fp16_bits_const(float v) {
    return fp32_to_fp16(v);
}

static void fill_synthetic_kv_rows(std::vector<uint8_t>& buf, uint32_t n_rows,
                                   uint32_t kv_dim, size_t kv_row_bytes,
                                   bool is_q4_kv) {
    const uint32_t n_blocks = kv_dim / 32u;
    buf.resize(size_t(n_rows) * kv_row_bytes);
    const uint16_t d_bits = fp16_bits_const(0.0625f);
    for (uint32_t r = 0; r < n_rows; r++) {
        uint8_t* row = buf.data() + size_t(r) * kv_row_bytes;
        for (uint32_t b = 0; b < n_blocks; b++) {
            if (is_q4_kv) {
                uint8_t* blk = row + size_t(b) * 18u;
                std::memcpy(blk, &d_bits, 2);
                const uint8_t pat = uint8_t(((r + b * 3u) & 1u) ? 0x97u : 0x79u);
                std::memset(blk + 2, pat, 16);
            } else {
                uint8_t* blk = row + size_t(b) * 34u;
                std::memcpy(blk, &d_bits, 2);
                for (uint32_t i = 0; i < 32u; i++) {
                    const int8_t q = int8_t(((int32_t(r + b + i) & 7) - 3) * 3 + 1);
                    blk[2 + i] = static_cast<uint8_t>(q);
                }
            }
        }
    }
}

static void fill_synthetic_fp16_rows(std::vector<uint16_t>& buf, uint32_t n_rows,
                                     uint32_t width) {
    buf.resize(size_t(n_rows) * width);
    const uint16_t p_pos = fp16_bits_const(0.0625f);
    const uint16_t p_neg = fp16_bits_const(-0.0625f);
    for (uint32_t r = 0; r < n_rows; r++) {
        uint16_t* row = buf.data() + size_t(r) * width;
        for (uint32_t c = 0; c < width; c++) {
            row[c] = (((r + c) & 1u) == 0u) ? p_pos : p_neg;
        }
    }
}

}  // namespace

struct MuseGlimmerCudaEngine::Impl {
    const MuseModel& m;
    const DFlashModel* dflash = nullptr;
    CudaEngineConfig cfg;

    cudaStream_t stream = nullptr;
    cudaEvent_t emb_ev = nullptr;
    bool emb_pending = false;

    std::vector<void*> vram_allocs;
    std::vector<void*> pinned_allocs;
    size_t vram_allocated_bytes = 0;

    uint32_t max_ctx_ = 0;
    uint32_t swa_ring_cap = 0;
    uint32_t prefill_chunk = 512u;
    uint32_t kv_dim = 0;
    uint32_t q_dim = 0;
    size_t kv_row_bytes = 0;
    size_t emb_row_bytes = 0;
    bool is_q4_kv = false;
    uint32_t n_swa_layers = 0;
    uint32_t n_global_layers = 0;

    // Target weights
    float* d_output_norm = nullptr;
    void* d_output_weight = nullptr;
    void* d_token_embd = nullptr;
    bool token_embd_on_gpu = false;
    std::vector<MuseDevBlock> blocks;

    // Optional DFlash-2 weights & state
    bool has_dflash = false;
    bool dflash_desynced = false;
    uint32_t dflash_resync_tokens = 0u;
    uint32_t dflash_ring_cap = 0;
    uint32_t dflash_kv_dim = 0;
    uint32_t dflash_q_dim = 0;
    uint32_t dflash_enc_in_dim = 0;
    uint32_t dflash_conv_proj_dim = 0;
    uint32_t dflash_n_taps = 0;
    uint32_t df_out_type = 0;
    size_t df_emb_row_bytes = 0;
    bool df_token_embd_on_gpu = false;
    std::vector<int32_t> layer_to_tap;

    DevQTensor df_fc;
    float* d_df_enc_output_norm = nullptr;
    float* d_df_output_norm = nullptr;
    void* d_df_output_weight = nullptr;
    void* d_df_token_embd = nullptr;
    void* d_df_sel_hidden = nullptr;
    uint16_t* d_df_sel_prev = nullptr;
    uint16_t* d_df_sel_next = nullptr;
    std::vector<DFlashDevBlock> df_blocks;
    int32_t* d_dflash_ring_pos = nullptr;

    // DFlash-2 scratch buffers
    float* d_dflash_feats = nullptr;
    float* d_df_enc_g = nullptr;
    float* d_df_enc_k = nullptr;
    float* d_df_enc_v = nullptr;
    float* d_df_dyn = nullptr;
    float* d_df_conv_tmp = nullptr;
    float* d_df_k_noise = nullptr;
    float* d_df_v_noise = nullptr;
    float* d_df_sel_gate = nullptr;
    int32_t* d_df_cand_ids = nullptr;
    float* d_df_scores = nullptr;
    uint32_t* d_df_meta_dev = nullptr;   // [2]: {block_pos0, uint32_t(anchor_tok)}
    uint32_t* h_df_meta_pin = nullptr;
    int32_t* d_df_draft_out = nullptr;   // [kMaxSpecBlock + 1]: {count, tok_0..}
    int32_t* h_df_draft_out = nullptr;

    // Shared activation scratch buffers (sized for max of target/dflash dims)
    float* d_x = nullptr;
    float* d_xn = nullptr;
    float* d_proj = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_gate = nullptr;
    float* d_att = nullptr;
    float* d_ff1 = nullptr;
    float* d_ff2 = nullptr;
    float* d_logits = nullptr;

    // Small device & pinned host staging buffers
    int32_t* d_tok_ids_dev = nullptr;
    int32_t* h_tok_ids_pin = nullptr;
    uint32_t* d_pos_dev = nullptr;
    uint32_t* h_pos_pin = nullptr;
    float* h_emb_buf = nullptr;
    int32_t* d_argmax_ids = nullptr;
    int32_t* h_argmax_ids = nullptr;
    float* d_topk_vals = nullptr;
    float* h_topk_vals = nullptr;
    int32_t* d_topk_ids = nullptr;
    int32_t* h_topk_ids = nullptr;

    // Reusable host logits buffer for full-logit speculative verify
    std::vector<float> logits_host_buf;

    // CUDA graph caches: target keyed by (B, GraphMode), DFlash keyed by n_draft
    cudaGraphExec_t graph_execs[kMaxSpecBlock + 1u][kNumGraphModes] = {};
    cudaGraphExec_t dflash_graph_execs[kMaxSpecBlock + 1u] = {};

    // Sequence state & metrics
    uint32_t pos_ = 0;
    std::vector<int32_t> tokens_;
    EngineStats stats_;

    Impl(const MuseModel& model, const CudaEngineConfig& engine_cfg,
         const DFlashModel* dflash_model)
        : m(model), dflash(dflash_model), cfg(engine_cfg) {
        try {
            init();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~Impl() {
        cleanup();
    }

    void cleanup() noexcept {
        if (stream) {
            (void)cudaStreamSynchronize(stream);
        }
        for (uint32_t b = 0; b <= kMaxSpecBlock; b++) {
            for (int mode = 0; mode < kNumGraphModes; mode++) {
                if (graph_execs[b][mode]) {
                    (void)cudaGraphExecDestroy(graph_execs[b][mode]);
                    graph_execs[b][mode] = nullptr;
                }
            }
            if (dflash_graph_execs[b]) {
                (void)cudaGraphExecDestroy(dflash_graph_execs[b]);
                dflash_graph_execs[b] = nullptr;
            }
        }
        if (emb_ev) {
            (void)cudaEventDestroy(emb_ev);
            emb_ev = nullptr;
        }
        if (stream) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
        for (void* p : pinned_allocs) {
            if (p) (void)cudaFreeHost(p);
        }
        pinned_allocs.clear();
        for (void* p : vram_allocs) {
            if (p) (void)cudaFree(p);
        }
        vram_allocs.clear();
    }

    void* alloc_vram(size_t bytes, const char* label) {
        if (bytes == 0u) return nullptr;
        void* ptr = nullptr;
        cudaError_t err = cudaMalloc(&ptr, bytes);
        if (err != cudaSuccess) {
            size_t free_b = 0;
            size_t total_b = 0;
            (void)cudaMemGetInfo(&free_b, &total_b);
            char msg[512];
            std::snprintf(
                msg, sizeof(msg),
                "VRAM allocation failed for %s: requested %.2f MiB, free %.2f MiB, total %.2f MiB (%s)",
                label, bytes_to_mib(bytes), bytes_to_mib(free_b),
                bytes_to_mib(total_b), cudaGetErrorString(err));
            throw Error(msg);
        }
        vram_allocs.push_back(ptr);
        vram_allocated_bytes += bytes;
        return ptr;
    }

    void* alloc_pinned(size_t bytes, const char* label) {
        if (bytes == 0u) return nullptr;
        void* ptr = nullptr;
        cudaError_t err = cudaMallocHost(&ptr, bytes);
        if (err != cudaSuccess) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "Pinned host allocation failed for %s: requested %.2f MiB (%s)",
                          label, bytes_to_mib(bytes), cudaGetErrorString(err));
            throw Error(msg);
        }
        pinned_allocs.push_back(ptr);
        return ptr;
    }

    void* upload_raw(const void* src, size_t bytes, const char* label) {
        void* dst = alloc_vram(bytes, label);
        if (bytes > 0u) {
            CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
        }
        return dst;
    }

    uint16_t* upload_bf16_matrix(const QTensor& qt, uint32_t in_cols,
                                 uint32_t out_rows, const char* label) {
        const size_t n_elems = checked_mul(in_cols, out_rows, label);
        const size_t bf16_bytes = checked_mul(n_elems, sizeof(uint16_t), label);
        if (qt.type == GGML_BF16) {
            F8_CHECK(qt.size >= bf16_bytes, std::string(label) + " BF16 tensor too small");
            return static_cast<uint16_t*>(upload_raw(qt.data, bf16_bytes, label));
        }
        const size_t src_row_b = row_nbytes(qt.type, in_cols);
        F8_CHECK(qt.size >= checked_mul(src_row_b, out_rows, label),
                 std::string(label) + " source tensor too small");
        std::vector<uint16_t> conv(n_elems);
        std::vector<float> tmp_row(in_cols);
        const auto* src_base = static_cast<const uint8_t*>(qt.data);
        for (uint32_t r = 0; r < out_rows; r++) {
            dequant_row(qt.type, src_base + size_t(r) * src_row_b, tmp_row.data(), in_cols);
            uint16_t* dst = conv.data() + size_t(r) * in_cols;
            for (uint32_t c = 0; c < in_cols; c++) {
                dst[c] = f32_to_bf16_rne(tmp_row[c]);
            }
        }
        return static_cast<uint16_t*>(upload_raw(conv.data(), bf16_bytes, label));
    }

    void wait_emb_staging() {
        if (emb_pending) {
            CUDA_CHECK(cudaEventSynchronize(emb_ev));
            emb_pending = false;
        }
    }

    void sync_stream() {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        emb_pending = false;
    }

    void init() {
        const MuseConfig& mc = m.cfg;
        F8_CHECK(mc.n_layers > 0u && m.blocks.size() == mc.n_layers,
                 "MuseModel block count mismatch");
        F8_CHECK(mc.hidden > 0u && mc.ff > 0u && mc.vocab > 0u,
                 "MuseModel dimensions must be positive");
        F8_CHECK(mc.n_heads > 0u && mc.n_kv_heads > 0u && mc.head_dim > 0u,
                 "MuseModel attention dimensions must be positive");
        F8_CHECK(mc.n_heads % mc.n_kv_heads == 0u,
                 "MuseModel head_count must be divisible by head_count_kv");
        F8_CHECK(mc.kv_dim() % 32u == 0u, "MuseModel kv_dim must be a multiple of 32");
        F8_CHECK(m.token_embd.valid() && m.output_weight.valid(),
                 "MuseModel embeddings and output weight must be loaded");
        F8_CHECK(m.output_norm.size() == mc.hidden,
                 "MuseModel output_norm size mismatch");

        max_ctx_ = (cfg.max_ctx > 0u) ? cfg.max_ctx : mc.n_ctx;
        if (mc.n_ctx > 0u && max_ctx_ > mc.n_ctx) {
            max_ctx_ = mc.n_ctx;
        }
        F8_CHECK(max_ctx_ > 0u, "max_ctx must be positive");

        q_dim = mc.q_dim();
        kv_dim = mc.kv_dim();
        is_q4_kv = (cfg.kv_type == KvQuantType::Q4_0);
        kv_row_bytes = size_t(kv_dim / 32u) * (is_q4_kv ? 18u : 34u);
        emb_row_bytes = row_nbytes(m.token_embd.type, mc.hidden);
        F8_CHECK(m.token_embd.size >= checked_mul(emb_row_bytes, mc.vocab, "token_embd"),
                 "MuseModel token_embd tensor size mismatch");

        n_swa_layers = 0u;
        n_global_layers = 0u;
        for (uint32_t il = 0; il < mc.n_layers; il++) {
            if (m.blocks[il].is_swa) n_swa_layers++;
            else n_global_layers++;
        }
        if (n_swa_layers > 0u) {
            F8_CHECK(mc.sliding_window > 0u,
                     "MuseModel sliding_window must be positive for SWA layers");
            swa_ring_cap = mc.sliding_window + kSwaRingMargin;
        } else {
            swa_ring_cap = 0u;
        }

        // 1. CUDA stream, event, and internal kernel scratch setup.
        cu::prealloc_cuda_scratch();
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&emb_ev, cudaEventDisableTiming));

        // 2. Upload target output norm, output weight, and all decoder blocks.
        d_output_norm = static_cast<float*>(
            upload_raw(m.output_norm.data(), size_t(mc.hidden) * sizeof(float),
                       "target.output_norm"));
        d_output_weight = upload_raw(m.output_weight.data, size_t(m.output_weight.size),
                                     "target.output_weight");

        blocks.resize(mc.n_layers);
        for (uint32_t il = 0; il < mc.n_layers; il++) {
            const MuseBlockWeights& sb = m.blocks[il];
            MuseDevBlock& db = blocks[il];
            db.is_swa = sb.is_swa;

            // Pack all 6 F32 norm vectors into one contiguous allocation per block.
            const size_t n_attn_norm = sb.attn_norm.size();
            const size_t n_attn_post = sb.attn_post_norm.size();
            const size_t n_q_norm = sb.attn_q_norm.size();
            const size_t n_k_norm = sb.attn_k_norm.size();
            const size_t n_ffn_norm = sb.ffn_norm.size();
            const size_t n_ffn_post = sb.ffn_post_norm.size();
            F8_CHECK(n_attn_norm == mc.hidden && n_attn_post == mc.hidden &&
                         n_q_norm == mc.head_dim && n_k_norm == mc.head_dim &&
                         n_ffn_norm == mc.hidden && n_ffn_post == mc.hidden,
                     "MuseModel block norm size mismatch");

            size_t norm_off = 0u;
            const size_t off_an = norm_off; norm_off += n_attn_norm;
            const size_t off_ap = norm_off; norm_off += n_attn_post;
            const size_t off_qn = norm_off; norm_off += n_q_norm;
            const size_t off_kn = norm_off; norm_off += n_k_norm;
            const size_t off_fn = norm_off; norm_off += n_ffn_norm;
            const size_t off_fp = norm_off; norm_off += n_ffn_post;

            std::vector<float> norm_pack(norm_off);
            std::memcpy(norm_pack.data() + off_an, sb.attn_norm.data(), n_attn_norm * sizeof(float));
            std::memcpy(norm_pack.data() + off_ap, sb.attn_post_norm.data(), n_attn_post * sizeof(float));
            std::memcpy(norm_pack.data() + off_qn, sb.attn_q_norm.data(), n_q_norm * sizeof(float));
            std::memcpy(norm_pack.data() + off_kn, sb.attn_k_norm.data(), n_k_norm * sizeof(float));
            std::memcpy(norm_pack.data() + off_fn, sb.ffn_norm.data(), n_ffn_norm * sizeof(float));
            std::memcpy(norm_pack.data() + off_fp, sb.ffn_post_norm.data(), n_ffn_post * sizeof(float));

            auto* d_norm_slab = static_cast<float*>(
                upload_raw(norm_pack.data(), norm_off * sizeof(float), "target.block.norms"));
            db.d_attn_norm = d_norm_slab + off_an;
            db.d_attn_post_norm = d_norm_slab + off_ap;
            db.d_attn_q_norm = d_norm_slab + off_qn;
            db.d_attn_k_norm = d_norm_slab + off_kn;
            db.d_ffn_norm = d_norm_slab + off_fn;
            db.d_ffn_post_norm = d_norm_slab + off_fp;

            // Pack all 8 quantized weight matrices with 256-byte alignment into one slab.
            struct SlotSpec {
                const QTensor* src;
                DevQTensor* dst;
                size_t off;
            };
            SlotSpec specs[8] = {
                {&sb.attn_q, &db.attn_q, 0u},
                {&sb.attn_k, &db.attn_k, 0u},
                {&sb.attn_v, &db.attn_v, 0u},
                {&sb.attn_gate, &db.attn_gate, 0u},
                {&sb.attn_output, &db.attn_output, 0u},
                {&sb.ffn_gate, &db.ffn_gate, 0u},
                {&sb.ffn_up, &db.ffn_up, 0u},
                {&sb.ffn_down, &db.ffn_down, 0u},
            };
            size_t slab_bytes = 0u;
            for (auto& sp : specs) {
                F8_CHECK(sp.src->valid() && sp.src->size > 0u,
                         "MuseModel block missing quantized weight tensor");
                sp.off = slab_bytes;
                slab_bytes = align_up(slab_bytes + size_t(sp.src->size), kWeightAlign);
            }
            std::string wlabel = "target.blk." + std::to_string(il) + ".weights";
            auto* d_slab = static_cast<uint8_t*>(alloc_vram(slab_bytes, wlabel.c_str()));
            for (auto& sp : specs) {
                CUDA_CHECK(cudaMemcpy(d_slab + sp.off, sp.src->data, size_t(sp.src->size),
                                      cudaMemcpyHostToDevice));
                sp.dst->ptr = d_slab + sp.off;
                sp.dst->type = sp.src->type;
                sp.dst->size = size_t(sp.src->size);
            }
        }

        // 3. Allocate target KV cache in VRAM.
        for (uint32_t il = 0; il < mc.n_layers; il++) {
            MuseDevBlock& db = blocks[il];
            const size_t cap = db.is_swa ? size_t(swa_ring_cap) : size_t(max_ctx_);
            const size_t bytes = checked_mul(cap, kv_row_bytes, "target.kv_cache");
            std::string kl = "target.blk." + std::to_string(il) + (db.is_swa ? ".k_swa" : ".k_global");
            std::string vl = "target.blk." + std::to_string(il) + (db.is_swa ? ".v_swa" : ".v_global");
            db.d_k_cache = alloc_vram(bytes, kl.c_str());
            db.d_v_cache = alloc_vram(bytes, vl.c_str());
        }

        // 4. Optional DFlash-2 speculative draft model setup.
        uint32_t max_q_dim = q_dim;
        uint32_t max_kv_dim = kv_dim;
        uint32_t max_ff = mc.ff;

        if (dflash != nullptr && cfg.enable_mtp) {
            const DFlashConfig& dc = dflash->cfg;
            F8_CHECK(dc.hidden == mc.hidden, "DFlash hidden size does not match target model");
            F8_CHECK(dc.vocab == mc.vocab, "DFlash vocab size does not match target model");
            F8_CHECK(dc.n_layers > 0u && dflash->blocks.size() == dc.n_layers,
                     "DFlash block count mismatch");
            F8_CHECK(dc.n_heads > 0u && dc.n_kv_heads > 0u && dc.head_dim > 0u,
                     "DFlash attention dimensions must be positive");
            F8_CHECK(dc.n_heads % dc.n_kv_heads == 0u,
                     "DFlash head_count must be divisible by head_count_kv");
            F8_CHECK(dc.block_size >= 2u && dc.block_size <= kMaxSpecBlock,
                     "DFlash block_size must be in [2, 16]");
            F8_CHECK(dc.selector_top_k >= 1u && dc.selector_top_k <= 32u,
                     "DFlash selector_top_k must be in [1, 32]");
            F8_CHECK(dc.selector_rank > 0u, "DFlash selector_rank must be positive");
            F8_CHECK(dc.sliding_window > 0u, "DFlash sliding_window must be positive");
            F8_CHECK(dc.conv_kernel_size > 0u && dc.conv_group_size > 0u &&
                         dc.hidden % dc.conv_group_size == 0u,
                     "DFlash conv parameters are invalid");
            F8_CHECK(!dc.target_layers.empty(), "DFlash target_layers must not be empty");
            F8_CHECK(dc.mask_token_id >= 0 && uint32_t(dc.mask_token_id) < mc.vocab,
                     "DFlash mask_token_id out of vocab range");

            layer_to_tap.assign(mc.n_layers, -1);
            for (size_t ti = 0; ti < dc.target_layers.size(); ti++) {
                const uint32_t tl = dc.target_layers[ti];
                F8_CHECK(tl < mc.n_layers, "DFlash target layer index out of bounds");
                F8_CHECK(layer_to_tap[tl] == -1, "DFlash target_layers contains duplicate index");
                layer_to_tap[tl] = int32_t(ti);
            }

            has_dflash = true;
            dflash_desynced = false;
            dflash_n_taps = uint32_t(dc.target_layers.size());
            dflash_enc_in_dim = dc.enc_in_dim();
            dflash_conv_proj_dim = dc.conv_proj_dim();
            dflash_q_dim = dc.n_heads * dc.head_dim;
            dflash_kv_dim = dc.n_kv_heads * dc.head_dim;
            dflash_ring_cap = dc.sliding_window + kSwaRingMargin;

            max_q_dim = std::max(max_q_dim, dflash_q_dim);
            max_kv_dim = std::max(max_kv_dim, dflash_kv_dim);
            max_ff = std::max(max_ff, dc.ff);

            df_fc.ptr = upload_raw(dflash->fc.data, size_t(dflash->fc.size), "dflash.fc");
            df_fc.type = dflash->fc.type;
            df_fc.size = size_t(dflash->fc.size);
            d_df_enc_output_norm = static_cast<float*>(upload_raw(
                dflash->enc_output_norm.data(), size_t(dc.hidden) * sizeof(float),
                "dflash.enc_output_norm"));
            d_df_output_norm = static_cast<float*>(upload_raw(
                dflash->output_norm.data(), size_t(dc.hidden) * sizeof(float),
                "dflash.output_norm"));
            d_df_sel_hidden = upload_raw(
                dflash->selector_hidden.data, size_t(dflash->selector_hidden.size),
                "dflash.selector_hidden");
            d_df_sel_prev = upload_bf16_matrix(
                dflash->selector_predecessor, dc.selector_rank, dc.vocab,
                "dflash.selector_predecessor");
            d_df_sel_next = upload_bf16_matrix(
                dflash->selector_successor, dc.selector_rank, dc.vocab,
                "dflash.selector_successor");

            // Shared lm_head: reuse target output_weight zero-copy when absent.
            if (dflash->output_weight.valid()) {
                d_df_output_weight = upload_raw(
                    dflash->output_weight.data, size_t(dflash->output_weight.size),
                    "dflash.output_weight");
                df_out_type = dflash->output_weight.type;
            } else {
                d_df_output_weight = d_output_weight;
                df_out_type = m.output_weight.type;
            }

            df_blocks.resize(dc.n_layers);
            for (uint32_t il = 0; il < dc.n_layers; il++) {
                const DFlashBlockWeights& sb = dflash->blocks[il];
                DFlashDevBlock& db = df_blocks[il];

                const size_t n_an = sb.attn_norm.size();
                const size_t n_acb = sb.attn_conv_base.size();
                const size_t n_qn = sb.attn_q_norm.size();
                const size_t n_kn = sb.attn_k_norm.size();
                const size_t n_fn = sb.ffn_norm.size();
                const size_t n_fcb = sb.ffn_conv_base.size();
                const size_t conv_base_expected = size_t(dc.hidden) * dc.conv_kernel_size * 2u;
                F8_CHECK(n_an == dc.hidden && n_fn == dc.hidden &&
                             n_acb == conv_base_expected && n_fcb == conv_base_expected,
                         "DFlash block F32 vector size mismatch");
                F8_CHECK((n_qn == 0u || n_qn == dc.head_dim) &&
                             (n_kn == 0u || n_kn == dc.head_dim),
                         "DFlash block Q/K norm size mismatch");

                size_t norm_off = 0u;
                const size_t off_an = norm_off; norm_off += n_an;
                const size_t off_acb = norm_off; norm_off += n_acb;
                const size_t off_qn = norm_off; norm_off += n_qn;
                const size_t off_kn = norm_off; norm_off += n_kn;
                const size_t off_fn = norm_off; norm_off += n_fn;
                const size_t off_fcb = norm_off; norm_off += n_fcb;

                std::vector<float> pack(norm_off);
                std::memcpy(pack.data() + off_an, sb.attn_norm.data(), n_an * sizeof(float));
                std::memcpy(pack.data() + off_acb, sb.attn_conv_base.data(), n_acb * sizeof(float));
                if (n_qn > 0u) {
                    std::memcpy(pack.data() + off_qn, sb.attn_q_norm.data(), n_qn * sizeof(float));
                }
                if (n_kn > 0u) {
                    std::memcpy(pack.data() + off_kn, sb.attn_k_norm.data(), n_kn * sizeof(float));
                }
                std::memcpy(pack.data() + off_fn, sb.ffn_norm.data(), n_fn * sizeof(float));
                std::memcpy(pack.data() + off_fcb, sb.ffn_conv_base.data(), n_fcb * sizeof(float));

                auto* d_f32_slab = static_cast<float*>(
                    upload_raw(pack.data(), norm_off * sizeof(float), "dflash.block.f32"));
                db.d_attn_norm = d_f32_slab + off_an;
                db.d_attn_conv_base = d_f32_slab + off_acb;
                db.d_attn_q_norm = (n_qn > 0u) ? (d_f32_slab + off_qn) : nullptr;
                db.d_attn_k_norm = (n_kn > 0u) ? (d_f32_slab + off_kn) : nullptr;
                db.d_ffn_norm = d_f32_slab + off_fn;
                db.d_ffn_conv_base = d_f32_slab + off_fcb;

                struct SlotSpec {
                    const QTensor* src;
                    DevQTensor* dst;
                    size_t off;
                };
                SlotSpec specs[9] = {
                    {&sb.attn_conv_proj, &db.attn_conv_proj, 0u},
                    {&sb.attn_q, &db.attn_q, 0u},
                    {&sb.attn_k, &db.attn_k, 0u},
                    {&sb.attn_v, &db.attn_v, 0u},
                    {&sb.attn_output, &db.attn_output, 0u},
                    {&sb.ffn_conv_proj, &db.ffn_conv_proj, 0u},
                    {&sb.ffn_gate, &db.ffn_gate, 0u},
                    {&sb.ffn_up, &db.ffn_up, 0u},
                    {&sb.ffn_down, &db.ffn_down, 0u},
                };
                size_t slab_bytes = 0u;
                for (auto& sp : specs) {
                    F8_CHECK(sp.src->valid() && sp.src->size > 0u,
                             "DFlash block missing quantized weight tensor");
                    sp.off = slab_bytes;
                    slab_bytes = align_up(slab_bytes + size_t(sp.src->size), kWeightAlign);
                }
                std::string wlabel = "dflash.blk." + std::to_string(il) + ".weights";
                auto* d_slab = static_cast<uint8_t*>(alloc_vram(slab_bytes, wlabel.c_str()));
                for (auto& sp : specs) {
                    CUDA_CHECK(cudaMemcpy(d_slab + sp.off, sp.src->data, size_t(sp.src->size),
                                          cudaMemcpyHostToDevice));
                    sp.dst->ptr = d_slab + sp.off;
                    sp.dst->type = sp.src->type;
                    sp.dst->size = size_t(sp.src->size);
                }

                const size_t ring_bytes = checked_mul(
                    checked_mul(dflash_ring_cap, dflash_kv_dim, "dflash.kv_ring"),
                    sizeof(uint16_t), "dflash.kv_ring_bytes");
                db.d_k_ring_f16 = static_cast<uint16_t*>(alloc_vram(ring_bytes, "dflash.k_ring"));
                db.d_v_ring_f16 = static_cast<uint16_t*>(alloc_vram(ring_bytes, "dflash.v_ring"));
            }

            d_dflash_ring_pos = static_cast<int32_t*>(alloc_vram(
                size_t(dflash_ring_cap) * sizeof(int32_t), "dflash.ring_pos"));
            CUDA_CHECK(cudaMemsetAsync(d_dflash_ring_pos, 0xFF,
                                       size_t(dflash_ring_cap) * sizeof(int32_t), stream));

            d_dflash_feats = static_cast<float*>(alloc_vram(
                checked_mul(kDFlashInjectChunk, dflash_enc_in_dim, "dflash.feats") * sizeof(float),
                "dflash.feats"));
            d_df_enc_g = static_cast<float*>(alloc_vram(
                size_t(kDFlashInjectChunk) * mc.hidden * sizeof(float), "dflash.enc_g"));
            d_df_enc_k = static_cast<float*>(alloc_vram(
                size_t(kDFlashInjectChunk) * dflash_kv_dim * sizeof(float), "dflash.enc_k"));
            d_df_enc_v = static_cast<float*>(alloc_vram(
                size_t(kDFlashInjectChunk) * dflash_kv_dim * sizeof(float), "dflash.enc_v"));
            d_df_dyn = static_cast<float*>(alloc_vram(
                size_t(kMaxSpecBlock) * dflash_conv_proj_dim * sizeof(float), "dflash.dyn"));
            d_df_conv_tmp = static_cast<float*>(alloc_vram(
                size_t(kMaxSpecBlock) * mc.hidden * sizeof(float), "dflash.conv_tmp"));
            d_df_k_noise = static_cast<float*>(alloc_vram(
                size_t(kMaxSpecBlock) * dflash_kv_dim * sizeof(float), "dflash.k_noise"));
            d_df_v_noise = static_cast<float*>(alloc_vram(
                size_t(kMaxSpecBlock) * dflash_kv_dim * sizeof(float), "dflash.v_noise"));
            d_df_sel_gate = static_cast<float*>(alloc_vram(
                size_t(kMaxSpecBlock) * dc.selector_rank * sizeof(float), "dflash.sel_gate"));

            const size_t cand_count = size_t(kMaxSpecBlock - 1u) * dc.selector_top_k;
            const size_t score_count = cand_count * dc.selector_top_k;
            d_df_cand_ids = static_cast<int32_t*>(alloc_vram(
                cand_count * sizeof(int32_t), "dflash.cand_ids"));
            d_df_scores = static_cast<float*>(alloc_vram(
                score_count * sizeof(float), "dflash.scores"));
            d_df_meta_dev = static_cast<uint32_t*>(alloc_vram(
                2u * sizeof(uint32_t), "dflash.d_meta"));
            h_df_meta_pin = static_cast<uint32_t*>(alloc_pinned(
                2u * sizeof(uint32_t), "dflash.h_meta"));
            d_df_draft_out = static_cast<int32_t*>(alloc_vram(
                (kMaxSpecBlock + 1u) * sizeof(int32_t), "dflash.d_draft_out"));
            h_df_draft_out = static_cast<int32_t*>(alloc_pinned(
                (kMaxSpecBlock + 1u) * sizeof(int32_t), "dflash.h_draft_out"));
        }

        // 5. Query free VRAM after weights, KV caches, DFlash, and kernel scratch.
        size_t free_b = 0;
        size_t total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        prefill_chunk = (free_b < kLowVramThresholdBytes) ? 256u : 512u;

        // 6. Allocate shared activation buffers.
        const size_t pc = prefill_chunk;
        d_x = static_cast<float*>(alloc_vram(pc * mc.hidden * sizeof(float), "act.x"));
        d_xn = static_cast<float*>(alloc_vram(pc * mc.hidden * sizeof(float), "act.xn"));
        d_proj = static_cast<float*>(alloc_vram(pc * mc.hidden * sizeof(float), "act.proj"));
        d_q = static_cast<float*>(alloc_vram(pc * max_q_dim * sizeof(float), "act.q"));
        d_k = static_cast<float*>(alloc_vram(pc * max_kv_dim * sizeof(float), "act.k"));
        d_v = static_cast<float*>(alloc_vram(pc * max_kv_dim * sizeof(float), "act.v"));
        d_gate = static_cast<float*>(alloc_vram(pc * max_q_dim * sizeof(float), "act.gate"));
        d_att = static_cast<float*>(alloc_vram(pc * max_q_dim * sizeof(float), "act.att"));
        d_ff1 = static_cast<float*>(alloc_vram(pc * max_ff * sizeof(float), "act.ff1"));
        d_ff2 = static_cast<float*>(alloc_vram(pc * max_ff * sizeof(float), "act.ff2"));
        d_logits = static_cast<float*>(alloc_vram(
            checked_mul(size_t(kMaxSpecBlock), mc.vocab, "act.logits") * sizeof(float),
            "act.logits"));

        // 7. Smart token_embd placement (re-check free VRAM after activation scratch).
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        if (m.output_weight.data == m.token_embd.data && is_gpu_dequant_type(m.token_embd.type)) {
            d_token_embd = d_output_weight;
            token_embd_on_gpu = true;
        } else if (is_gpu_dequant_type(m.token_embd.type) &&
                   free_b > size_t(m.token_embd.size) + kGpuEmbdReserveBytes) {
            d_token_embd = upload_raw(m.token_embd.data, size_t(m.token_embd.size),
                                      "target.token_embd");
            token_embd_on_gpu = true;
        } else {
            d_token_embd = nullptr;
            token_embd_on_gpu = false;
        }

        if (has_dflash) {
            if (!dflash->token_embd.valid() || dflash->token_embd.data == m.token_embd.data) {
                d_df_token_embd = d_token_embd;
                df_token_embd_on_gpu = token_embd_on_gpu;
                df_emb_row_bytes = emb_row_bytes;
            } else {
                df_emb_row_bytes = row_nbytes(dflash->token_embd.type, dflash->cfg.hidden);
                F8_CHECK(dflash->token_embd.size >=
                             checked_mul(df_emb_row_bytes, dflash->cfg.vocab, "dflash.token_embd"),
                         "DFlash token_embd tensor size mismatch");
                CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                if (dflash->output_weight.valid() &&
                    dflash->token_embd.data == dflash->output_weight.data &&
                    is_gpu_dequant_type(dflash->token_embd.type)) {
                    d_df_token_embd = d_df_output_weight;
                    df_token_embd_on_gpu = true;
                } else if (is_gpu_dequant_type(dflash->token_embd.type) &&
                           free_b > size_t(dflash->token_embd.size) + kGpuEmbdReserveBytes) {
                    d_df_token_embd = upload_raw(
                        dflash->token_embd.data, size_t(dflash->token_embd.size),
                        "dflash.token_embd");
                    df_token_embd_on_gpu = true;
                } else {
                    d_df_token_embd = nullptr;
                    df_token_embd_on_gpu = false;
                }
            }
        }

        // 8. Small device & pinned host staging buffers.
        d_tok_ids_dev = static_cast<int32_t*>(alloc_vram(pc * sizeof(int32_t), "stage.d_tok_ids"));
        h_tok_ids_pin = static_cast<int32_t*>(alloc_pinned(pc * sizeof(int32_t), "stage.h_tok_ids"));
        d_pos_dev = static_cast<uint32_t*>(alloc_vram(sizeof(uint32_t), "stage.d_pos"));
        h_pos_pin = static_cast<uint32_t*>(alloc_pinned(sizeof(uint32_t), "stage.h_pos"));

        if (!token_embd_on_gpu || (has_dflash && !df_token_embd_on_gpu)) {
            h_emb_buf = static_cast<float*>(
                alloc_pinned(pc * mc.hidden * sizeof(float), "stage.h_emb_buf"));
        }

        d_argmax_ids = static_cast<int32_t*>(
            alloc_vram(kMaxSpecBlock * sizeof(int32_t), "stage.d_argmax_ids"));
        h_argmax_ids = static_cast<int32_t*>(
            alloc_pinned(kMaxSpecBlock * sizeof(int32_t), "stage.h_argmax_ids"));
        d_topk_vals = static_cast<float*>(
            alloc_vram(kMaxSpecBlock * kTopkWidth * sizeof(float), "stage.d_topk_vals"));
        h_topk_vals = static_cast<float*>(
            alloc_pinned(kMaxSpecBlock * kTopkWidth * sizeof(float), "stage.h_topk_vals"));
        d_topk_ids = static_cast<int32_t*>(
            alloc_vram(kMaxSpecBlock * kTopkWidth * sizeof(int32_t), "stage.d_topk_ids"));
        h_topk_ids = static_cast<int32_t*>(
            alloc_pinned(kMaxSpecBlock * kTopkWidth * sizeof(int32_t), "stage.h_topk_ids"));

        sync_stream();

        F8_LOG_I("MuseGlimmerCudaEngine ready: %u layers (%u swa, %u global), kv=%s, max_ctx=%u, prefill_chunk=%u, embd_gpu=%d, dflash=%d, alloc=%.1f MiB",
                 mc.n_layers, n_swa_layers, n_global_layers,
                 is_q4_kv ? "Q4_0" : "Q8_0", max_ctx_, prefill_chunk,
                 token_embd_on_gpu ? 1 : 0, has_dflash ? 1 : 0,
                 bytes_to_mib(vram_allocated_bytes));
    }

    void stage_embeddings(const int32_t* tok_ids, uint32_t B,
                          const QTensor& host_tbl, size_t row_bytes,
                          const void* d_tbl, bool on_gpu, uint32_t hidden) {
        wait_emb_staging();
        if (on_gpu) {
            std::memcpy(h_tok_ids_pin, tok_ids, size_t(B) * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_dev, h_tok_ids_pin,
                                       size_t(B) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaEventRecord(emb_ev, stream));
            emb_pending = true;
            cu::launch_dequant_rows_batch(host_tbl.type, d_tbl, d_tok_ids_dev,
                                          d_x, hidden, B, stream);
        } else {
            const auto* base = static_cast<const uint8_t*>(host_tbl.data);
            for (uint32_t t = 0; t < B; t++) {
                const int32_t tid = tok_ids[t];
                F8_CHECK(tid >= 0 && uint64_t(tid) < m.cfg.vocab,
                         "token_id out of vocab range");
                dequant_row(host_tbl.type, base + size_t(tid) * row_bytes,
                            h_emb_buf + size_t(t) * hidden, hidden);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_x, h_emb_buf,
                                       size_t(B) * hidden * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaEventRecord(emb_ev, stream));
            emb_pending = true;
        }
    }

    void stage_target_inputs_for_graph(const int32_t* tok_ids, uint32_t B,
                                       uint32_t start_pos) {
        wait_emb_staging();
        *h_pos_pin = start_pos;
        CUDA_CHECK(cudaMemcpyAsync(d_pos_dev, h_pos_pin, sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, stream));
        if (token_embd_on_gpu) {
            std::memcpy(h_tok_ids_pin, tok_ids, size_t(B) * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_dev, h_tok_ids_pin,
                                       size_t(B) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        } else {
            const uint32_t hidden = m.cfg.hidden;
            const auto* base = static_cast<const uint8_t*>(m.token_embd.data);
            for (uint32_t t = 0; t < B; t++) {
                const int32_t tid = tok_ids[t];
                F8_CHECK(tid >= 0 && uint32_t(tid) < m.cfg.vocab,
                         "token_id out of vocab range");
                dequant_row(m.token_embd.type, base + size_t(tid) * emb_row_bytes,
                            h_emb_buf + size_t(t) * hidden, hidden);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_x, h_emb_buf,
                                       size_t(B) * hidden * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaEventRecord(emb_ev, stream));
        emb_pending = true;
    }

    void run_target_forward(uint32_t B, uint32_t start_pos,
                            const uint32_t* d_pos_ptr,
                            bool compute_logits, bool prefill_last_only,
                            bool capture_dflash_taps, bool embed_in_graph) {
        const MuseConfig& mc = m.cfg;
        const uint32_t hidden = mc.hidden;
        const uint32_t ff = mc.ff;
        const uint32_t n_heads = mc.n_heads;
        const uint32_t n_kv_heads = mc.n_kv_heads;
        const uint32_t head_dim = mc.head_dim;
        const uint32_t vocab = mc.vocab;

        if (embed_in_graph) {
            cu::launch_dequant_rows_batch(m.token_embd.type, d_token_embd,
                                          d_tok_ids_dev, d_x, hidden, B, stream);
        }

        // Muse-Glimmer applies weightless RMSNorm to token embeddings.
        cu::launch_rmsnorm(d_x, nullptr, d_x, hidden, B, mc.rms_eps, stream);

        for (uint32_t il = 0; il < mc.n_layers; il++) {
            const MuseDevBlock& db = blocks[il];
            if (capture_dflash_taps && layer_to_tap[il] >= 0) {
                cu::launch_extract_target_layer(
                    d_x, d_dflash_feats, hidden, B,
                    uint32_t(layer_to_tap[il]), dflash_n_taps, stream);
            }

            cu::launch_rmsnorm(d_x, db.d_attn_norm, d_xn, hidden, B, mc.rms_eps, stream);
            const uint32_t attn_q8_cnt =
                uint32_t(cu::gemm_q_uses_q8_1(db.attn_q.type, hidden, B)) +
                uint32_t(cu::gemm_q_uses_q8_1(db.attn_k.type, hidden, B)) +
                uint32_t(cu::gemm_q_uses_q8_1(db.attn_v.type, hidden, B)) +
                uint32_t(cu::gemm_q_uses_q8_1(db.attn_gate.type, hidden, B));
            const bool attn_preq = (attn_q8_cnt >= 2u) &&
                                   cu::launch_prepare_x_q8_1(d_xn, hidden, B, stream);
            cu::launch_gemm_q_preq(db.attn_q.type, db.attn_q.ptr, d_xn, d_q, q_dim, hidden, B, stream, attn_preq);
            cu::launch_gemm_q_preq(db.attn_k.type, db.attn_k.ptr, d_xn, d_k, kv_dim, hidden, B, stream, attn_preq);
            cu::launch_gemm_q_preq(db.attn_v.type, db.attn_v.ptr, d_xn, d_v, kv_dim, hidden, B, stream, attn_preq);
            cu::launch_gemm_q_preq(db.attn_gate.type, db.attn_gate.ptr, d_xn, d_gate, q_dim, hidden, B, stream, attn_preq);

            cu::launch_muse_qk_norm_rope_kv_store(
                d_q, d_k, d_v, db.d_attn_q_norm, db.d_attn_k_norm,
                db.d_k_cache, db.d_v_cache,
                B, start_pos, d_pos_ptr,
                n_heads, n_kv_heads, head_dim,
                db.is_swa, swa_ring_cap, mc.rope_theta_swa, mc.rms_eps,
                is_q4_kv, stream);

            if (B <= kMaxSpecBlock) {
                cu::launch_muse_attn_decode(
                    d_q, d_gate, db.d_k_cache, db.d_v_cache, d_att,
                    B, start_pos, d_pos_ptr,
                    n_heads, n_kv_heads, head_dim,
                    db.is_swa, mc.sliding_window, swa_ring_cap,
                    is_q4_kv, stream);
            } else {
                cu::launch_muse_attn_prefill(
                    d_q, d_gate, db.d_k_cache, db.d_v_cache, d_att,
                    B, start_pos,
                    n_heads, n_kv_heads, head_dim,
                    db.is_swa, mc.sliding_window, swa_ring_cap,
                    is_q4_kv, stream);
            }

            cu::launch_gemm_q(db.attn_output.type, db.attn_output.ptr, d_att, d_proj, hidden, q_dim, B, stream);
            cu::launch_rmsnorm(d_proj, db.d_attn_post_norm, d_proj, hidden, B, mc.post_norm_eps, stream);
            cu::launch_vec_add(d_x, d_proj, B * hidden, stream);

            cu::launch_rmsnorm(d_x, db.d_ffn_norm, d_xn, hidden, B, mc.rms_eps, stream);
            const bool ffn_preq =
                cu::gemm_q_uses_q8_1(db.ffn_gate.type, hidden, B) &&
                cu::gemm_q_uses_q8_1(db.ffn_up.type, hidden, B) &&
                cu::launch_prepare_x_q8_1(d_xn, hidden, B, stream);
            cu::launch_gemm_q_preq(db.ffn_gate.type, db.ffn_gate.ptr, d_xn, d_ff1, ff, hidden, B, stream, ffn_preq);
            cu::launch_gemm_q_preq(db.ffn_up.type, db.ffn_up.ptr, d_xn, d_ff2, ff, hidden, B, stream, ffn_preq);
            cu::launch_silu_mul(d_ff1, d_ff2, B * ff, stream);
            cu::launch_gemm_q(db.ffn_down.type, db.ffn_down.ptr, d_ff1, d_proj, hidden, ff, B, stream);
            cu::launch_rmsnorm(d_proj, db.d_ffn_post_norm, d_proj, hidden, B, mc.post_norm_eps, stream);
            cu::launch_vec_add(d_x, d_proj, B * hidden, stream);
        }

        if (compute_logits) {
            const uint32_t n_out = prefill_last_only ? 1u : B;
            const float* d_x_head = prefill_last_only
                                        ? (d_x + size_t(B - 1u) * hidden)
                                        : d_x;
            cu::launch_rmsnorm(d_x_head, d_output_norm, d_xn, hidden, n_out, mc.rms_eps, stream);
            cu::launch_gemm_q(m.output_weight.type, d_output_weight, d_xn, d_logits,
                              vocab, hidden, n_out, stream);
            cu::launch_logit_scale_softcap(d_logits, vocab, n_out,
                                           mc.logit_scale, mc.final_logit_softcapping,
                                           stream);
        }
    }

    void launch_graphed_target(const int32_t* tok_ids, uint32_t B,
                               uint32_t start_pos, GraphMode mode) {
        F8_CHECK(B >= 1u && B <= kMaxSpecBlock, "graphed batch size out of range");
        stage_target_inputs_for_graph(tok_ids, B, start_pos);

        cudaGraphExec_t& exec = graph_execs[B][int(mode)];
        if (exec == nullptr) {
            sync_stream();
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            struct CaptureGuard {
                cudaStream_t st;
                bool active = true;
                ~CaptureGuard() {
                    if (active) {
                        cudaGraph_t aborted = nullptr;
                        (void)cudaStreamEndCapture(st, &aborted);
                        if (aborted) (void)cudaGraphDestroy(aborted);
                    }
                }
            } guard{stream, true};
            run_target_forward(B, 0u, d_pos_dev, true, false,
                               has_dflash, token_embd_on_gpu);
            if (mode == kGraphDecodeGreedy || mode == kGraphVerifyGreedy) {
                cu::launch_argmax_batch(d_logits, d_argmax_ids, m.cfg.vocab, B, stream);
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_ids, d_argmax_ids,
                                           size_t(B) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
            } else if (mode == kGraphVerifyTopk64) {
                cu::launch_topk64_batch(d_logits, d_topk_vals, d_topk_ids,
                                        m.cfg.vocab, B, stream);
                CUDA_CHECK(cudaMemcpyAsync(h_topk_vals, d_topk_vals,
                                           size_t(B) * kTopkWidth * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_ids, d_topk_ids,
                                           size_t(B) * kTopkWidth * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
            }
            guard.active = false;
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            try {
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            } catch (...) {
                if (graph) (void)cudaGraphDestroy(graph);
                throw;
            }
            CUDA_CHECK(cudaGraphDestroy(graph));
        }

        CUDA_CHECK(cudaGraphLaunch(exec, stream));
    }

    void dflash_inject(uint32_t n_toks, uint32_t start_pos, uint32_t feat_row_offset = 0u) {
        if (!has_dflash || n_toks == 0u) return;
        F8_CHECK(n_toks <= kDFlashInjectChunk, "dflash_inject n_toks exceeds chunk buffer");
        const DFlashConfig& dc = dflash->cfg;
        const uint32_t hidden = dc.hidden;
        const float* feats = d_dflash_feats + size_t(feat_row_offset) * dflash_enc_in_dim;

        cu::launch_gemm_q(df_fc.type, df_fc.ptr, feats, d_df_enc_g,
                          hidden, dflash_enc_in_dim, n_toks, stream);
        cu::launch_rmsnorm(d_df_enc_g, d_df_enc_output_norm, d_df_enc_g,
                           hidden, n_toks, dc.rms_eps, stream);

        bool enc_preq = false;
        if (dc.n_layers > 0u) {
            uint32_t enc_q8_cnt = 0u;
            for (uint32_t il = 0; il < dc.n_layers; il++) {
                enc_q8_cnt += uint32_t(cu::gemm_q_uses_q8_1(df_blocks[il].attn_k.type, hidden, n_toks));
                enc_q8_cnt += uint32_t(cu::gemm_q_uses_q8_1(df_blocks[il].attn_v.type, hidden, n_toks));
            }
            if (enc_q8_cnt >= 2u) {
                enc_preq = cu::launch_prepare_x_q8_1(d_df_enc_g, hidden, n_toks, stream);
            }
        }
        for (uint32_t il = 0; il < dc.n_layers; il++) {
            const DFlashDevBlock& db = df_blocks[il];
            cu::launch_gemm_q_preq(db.attn_k.type, db.attn_k.ptr, d_df_enc_g, d_df_enc_k,
                                   dflash_kv_dim, hidden, n_toks, stream, enc_preq);
            cu::launch_gemm_q_preq(db.attn_v.type, db.attn_v.ptr, d_df_enc_g, d_df_enc_v,
                                   dflash_kv_dim, hidden, n_toks, stream, enc_preq);
            cu::launch_dflash_inject_kv(
                d_df_enc_k, d_df_enc_v, db.d_attn_k_norm,
                db.d_k_ring_f16, db.d_v_ring_f16, d_dflash_ring_pos,
                n_toks, start_pos, dc.n_kv_heads, dc.head_dim,
                dflash_ring_cap, dc.rope_theta, dc.rms_eps, stream);
        }
    }

    void note_dflash_injected(uint32_t n_toks) {
        if (!has_dflash || !dflash_desynced || n_toks == 0u) return;
        dflash_resync_tokens += n_toks;
        if (dflash_resync_tokens >= dflash->cfg.sliding_window) {
            dflash_desynced = false;
            dflash_resync_tokens = 0u;
        }
    }

    std::vector<int32_t> dflash_draft(int32_t anchor_tok, uint32_t block_pos0,
                                      uint32_t n_draft) {
        std::vector<int32_t> draft;
        if (!has_dflash || dflash_desynced || n_draft == 0u) return draft;
        const DFlashConfig& dc = dflash->cfg;
        const uint32_t B = 1u + n_draft;
        F8_CHECK(B >= 2u && B <= dc.block_size && B <= kMaxSpecBlock,
                 "dflash_draft invalid block size");

        int32_t in_toks[kMaxSpecBlock];
        in_toks[0] = anchor_tok;
        for (uint32_t i = 1u; i < B; i++) {
            in_toks[i] = dc.mask_token_id;
        }

        const bool use_df_embd = dflash->token_embd.valid();
        const QTensor& emb_qt = use_df_embd ? dflash->token_embd : m.token_embd;
        const size_t emb_rb = use_df_embd ? df_emb_row_bytes : emb_row_bytes;
        const void* d_emb = use_df_embd ? d_df_token_embd : d_token_embd;
        const bool emb_gpu = use_df_embd ? df_token_embd_on_gpu : token_embd_on_gpu;

        wait_emb_staging();
        h_df_meta_pin[0] = block_pos0;
        h_df_meta_pin[1] = uint32_t(anchor_tok);
        CUDA_CHECK(cudaMemcpyAsync(d_df_meta_dev, h_df_meta_pin,
                                   2u * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, stream));
        if (emb_gpu) {
            std::memcpy(h_tok_ids_pin, in_toks, size_t(B) * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_dev, h_tok_ids_pin,
                                       size_t(B) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        } else {
            const auto* base = static_cast<const uint8_t*>(emb_qt.data);
            for (uint32_t t = 0; t < B; t++) {
                const int32_t tid = in_toks[t];
                F8_CHECK(tid >= 0 && uint64_t(tid) < dc.vocab,
                         "dflash_draft: token_id out of vocab range");
                dequant_row(emb_qt.type, base + size_t(tid) * emb_rb,
                            h_emb_buf + size_t(t) * dc.hidden, dc.hidden);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_x, h_emb_buf,
                                       size_t(B) * dc.hidden * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaEventRecord(emb_ev, stream));
        emb_pending = true;

        cudaGraphExec_t& exec = dflash_graph_execs[n_draft];
        if (exec == nullptr) {
            sync_stream();
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            struct CaptureGuard {
                cudaStream_t st;
                bool active = true;
                ~CaptureGuard() {
                    if (active) {
                        cudaGraph_t aborted = nullptr;
                        (void)cudaStreamEndCapture(st, &aborted);
                        if (aborted) (void)cudaGraphDestroy(aborted);
                    }
                }
            } guard{stream, true};

            const uint32_t hidden = dc.hidden;
            const uint32_t ff = dc.ff;
            const uint32_t vocab = dc.vocab;
            const uint32_t* d_pos_ptr = d_df_meta_dev;
            const int32_t* d_anchor_ptr = reinterpret_cast<const int32_t*>(d_df_meta_dev + 1u);

            // DFlash does not apply weightless RMSNorm to embeddings.
            if (emb_gpu) {
                cu::launch_dequant_rows_batch(emb_qt.type, d_emb, d_tok_ids_dev,
                                              d_x, hidden, B, stream);
            }

            for (uint32_t il = 0; il < dc.n_layers; il++) {
                const DFlashDevBlock& db = df_blocks[il];

                cu::launch_rmsnorm(d_x, db.d_attn_norm, d_xn, hidden, B, dc.rms_eps, stream);
                cu::launch_gemm_q(db.attn_conv_proj.type, db.attn_conv_proj.ptr,
                                  d_xn, d_df_dyn, dflash_conv_proj_dim, hidden, B, stream);
                cu::launch_dflash2_conv(d_xn, d_df_dyn, db.d_attn_conv_base, d_df_conv_tmp,
                                        hidden, B, dc.conv_kernel_size, dc.conv_group_size,
                                        0u, stream);
                const uint32_t df_qkv_cnt =
                    uint32_t(cu::gemm_q_uses_q8_1(db.attn_q.type, hidden, B)) +
                    uint32_t(cu::gemm_q_uses_q8_1(db.attn_k.type, hidden, B)) +
                    uint32_t(cu::gemm_q_uses_q8_1(db.attn_v.type, hidden, B));
                const bool df_qkv_preq = (df_qkv_cnt >= 2u) &&
                                         cu::launch_prepare_x_q8_1(d_df_conv_tmp, hidden, B, stream);
                cu::launch_gemm_q_preq(db.attn_q.type, db.attn_q.ptr,
                                       d_df_conv_tmp, d_q, dflash_q_dim, hidden, B, stream, df_qkv_preq);
                cu::launch_gemm_q_preq(db.attn_k.type, db.attn_k.ptr,
                                       d_df_conv_tmp, d_df_k_noise, dflash_kv_dim, hidden, B, stream, df_qkv_preq);
                cu::launch_gemm_q_preq(db.attn_v.type, db.attn_v.ptr,
                                       d_df_conv_tmp, d_df_v_noise, dflash_kv_dim, hidden, B, stream, df_qkv_preq);
                cu::launch_dflash_qk_norm_rope_neox(
                    d_q, d_df_k_noise, db.d_attn_q_norm, db.d_attn_k_norm,
                    B, 0u, dc.n_heads, dc.n_kv_heads, dc.head_dim,
                    dc.rope_theta, dc.rms_eps, stream, d_pos_ptr);
                cu::launch_dflash_attn_noncausal(
                    d_q, db.d_k_ring_f16, db.d_v_ring_f16, d_dflash_ring_pos,
                    d_df_k_noise, d_df_v_noise, d_att,
                    B, 0u, dc.n_heads, dc.n_kv_heads, dc.head_dim,
                    dc.sliding_window, dflash_ring_cap, stream, d_pos_ptr);
                cu::launch_gemm_q(db.attn_output.type, db.attn_output.ptr,
                                  d_att, d_proj, hidden, dflash_q_dim, B, stream);
                cu::launch_dflash2_conv(d_proj, d_df_dyn, db.d_attn_conv_base, d_df_conv_tmp,
                                        hidden, B, dc.conv_kernel_size, dc.conv_group_size,
                                        1u, stream);
                cu::launch_vec_add(d_x, d_df_conv_tmp, B * hidden, stream);

                cu::launch_rmsnorm(d_x, db.d_ffn_norm, d_xn, hidden, B, dc.rms_eps, stream);
                cu::launch_gemm_q(db.ffn_conv_proj.type, db.ffn_conv_proj.ptr,
                                  d_xn, d_df_dyn, dflash_conv_proj_dim, hidden, B, stream);
                cu::launch_dflash2_conv(d_xn, d_df_dyn, db.d_ffn_conv_base, d_df_conv_tmp,
                                        hidden, B, dc.conv_kernel_size, dc.conv_group_size,
                                        0u, stream);
                const bool df_ffn_preq =
                    cu::gemm_q_uses_q8_1(db.ffn_gate.type, hidden, B) &&
                    cu::gemm_q_uses_q8_1(db.ffn_up.type, hidden, B) &&
                    cu::launch_prepare_x_q8_1(d_df_conv_tmp, hidden, B, stream);
                cu::launch_gemm_q_preq(db.ffn_gate.type, db.ffn_gate.ptr,
                                       d_df_conv_tmp, d_ff1, ff, hidden, B, stream, df_ffn_preq);
                cu::launch_gemm_q_preq(db.ffn_up.type, db.ffn_up.ptr,
                                       d_df_conv_tmp, d_ff2, ff, hidden, B, stream, df_ffn_preq);
                cu::launch_silu_mul(d_ff1, d_ff2, B * ff, stream);
                cu::launch_gemm_q(db.ffn_down.type, db.ffn_down.ptr,
                                  d_ff1, d_proj, hidden, ff, B, stream);
                cu::launch_dflash2_conv(d_proj, d_df_dyn, db.d_ffn_conv_base, d_df_conv_tmp,
                                        hidden, B, dc.conv_kernel_size, dc.conv_group_size,
                                        1u, stream);
                cu::launch_vec_add(d_x, d_df_conv_tmp, B * hidden, stream);
            }

            cu::launch_rmsnorm(d_x, d_df_output_norm, d_xn, hidden, B, dc.rms_eps, stream);
            const bool df_head_preq =
                cu::gemm_q_uses_q8_1(df_out_type, hidden, B) &&
                cu::gemm_q_uses_q8_1(dflash->selector_hidden.type, hidden, B) &&
                cu::launch_prepare_x_q8_1(d_xn, hidden, B, stream);
            cu::launch_gemm_q_preq(df_out_type, d_df_output_weight, d_xn, d_logits,
                                   vocab, hidden, B, stream, df_head_preq);

            if (dc.logit_scale != 0.0f || (dc.final_logit_softcapping > 0.0f && !dc.softcap_post)) {
                const float scale = (dc.logit_scale != 0.0f) ? dc.logit_scale : 1.0f;
                const float softcap = (!dc.softcap_post) ? dc.final_logit_softcapping : 0.0f;
                cu::launch_logit_scale_softcap(d_logits, vocab, B, scale, softcap, stream);
            }

            cu::launch_gemm_q_preq(dflash->selector_hidden.type, d_df_sel_hidden,
                                   d_xn, d_df_sel_gate, dc.selector_rank, hidden, B, stream, df_head_preq);
            cu::launch_dflash2_selector_lattice(
                d_logits, d_df_sel_gate, d_df_sel_prev, d_df_sel_next,
                0, B, vocab, dc.selector_rank, dc.selector_top_k,
                dc.softcap_post, dc.final_logit_softcapping,
                d_df_cand_ids, d_df_scores, stream, d_anchor_ptr);
            cu::launch_dflash2_lattice_walk_greedy(
                d_df_cand_ids, d_df_scores, n_draft, dc.selector_top_k,
                cfg.dflash_p_min, vocab, d_df_draft_out, stream);
            CUDA_CHECK(cudaMemcpyAsync(h_df_draft_out, d_df_draft_out,
                                       size_t(n_draft + 1u) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));

            guard.active = false;
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            try {
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            } catch (...) {
                if (graph) (void)cudaGraphDestroy(graph);
                throw;
            }
            CUDA_CHECK(cudaGraphDestroy(graph));
        }

        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        sync_stream();

        const int32_t raw_cnt = h_df_draft_out[0];
        const uint32_t cnt = (raw_cnt > 0) ? std::min<uint32_t>(uint32_t(raw_cnt), n_draft) : 0u;
        draft.reserve(cnt);
        for (uint32_t i = 0; i < cnt; i++) {
            draft.push_back(h_df_draft_out[1u + i]);
        }
        return draft;
    }

    std::vector<int32_t> ngram_draft(int32_t anchor_tok, uint32_t max_draft) const {
        std::vector<int32_t> draft;
        const size_t n = tokens_.size();
        if (max_draft == 0u || n < 2u) return draft;
        const size_t min_p = (n > kNgramLookback) ? (n - kNgramLookback) : 0u;

        // Try length-3 suffix match first: (tokens_[n-2], tokens_[n-1], anchor_tok).
        if (n >= 3u) {
            const int32_t t2 = tokens_[n - 2u];
            const int32_t t1 = tokens_[n - 1u];
            const size_t start_p = n - 2u;
            const size_t low_p = std::max<size_t>(min_p, 2u);
            if (start_p >= low_p) {
                for (size_t p = start_p;; p--) {
                    if (tokens_[p - 2u] == t2 && tokens_[p - 1u] == t1 &&
                        tokens_[p] == anchor_tok) {
                        const uint32_t avail = uint32_t(n - (p + 1u));
                        const uint32_t take = std::min(max_draft, avail);
                        draft.reserve(take);
                        for (uint32_t j = 0; j < take; j++) {
                            draft.push_back(tokens_[p + 1u + j]);
                        }
                        return draft;
                    }
                    if (p == low_p) break;
                }
            }
        }

        // Fall back to length-2 suffix match: (tokens_[n-1], anchor_tok).
        const int32_t t1 = tokens_[n - 1u];
        const size_t start_p = n - 1u - 1u;
        const size_t low_p = std::max<size_t>(min_p, 1u);
        if (start_p >= low_p) {
            for (size_t p = start_p;; p--) {
                if (tokens_[p - 1u] == t1 && tokens_[p] == anchor_tok) {
                    const uint32_t avail = uint32_t(n - (p + 1u));
                    const uint32_t take = std::min(max_draft, avail);
                    draft.reserve(take);
                    for (uint32_t j = 0; j < take; j++) {
                        draft.push_back(tokens_[p + 1u + j]);
                    }
                    return draft;
                }
                if (p == low_p) break;
            }
        }
        return draft;
    }

    uint32_t compute_draft_limit(uint32_t max_emit) const {
        if (max_emit <= 1u || pos_ == 0u || pos_ + 1u >= max_ctx_) return 0u;
        if (!cfg.enable_mtp || cfg.mtp_draft_steps == 0u) return 0u;
        const uint32_t ctx_rem = max_ctx_ - pos_ - 1u;
        if (has_dflash && !dflash_desynced) {
            const uint32_t cap = std::min({cfg.mtp_draft_steps,
                                           dflash->cfg.block_size - 1u,
                                           max_emit - 1u,
                                           kMaxSpecBlock - 1u,
                                           ctx_rem});
            return cap;
        }
        return std::min({cfg.mtp_draft_steps, max_emit - 1u, 7u, ctx_rem});
    }

    std::vector<int32_t> build_draft_seq(int32_t anchor_tok, uint32_t max_emit) {
        const uint32_t lim = compute_draft_limit(max_emit);
        std::vector<int32_t> seq;
        seq.reserve(1u + lim);
        seq.push_back(anchor_tok);
        if (lim == 0u) return seq;
        std::vector<int32_t> drafted = (has_dflash && !dflash_desynced)
                                           ? dflash_draft(anchor_tok, pos_, lim)
                                           : ngram_draft(anchor_tok, lim);
        for (int32_t tok : drafted) {
            if (tok >= 0 && uint32_t(tok) < m.cfg.vocab) {
                seq.push_back(tok);
            } else {
                break;
            }
        }
        return seq;
    }

    void reset_state() {
        sync_stream();
        pos_ = 0u;
        tokens_.clear();
        dflash_desynced = false;
        dflash_resync_tokens = 0u;
        if (has_dflash && d_dflash_ring_pos) {
            CUDA_CHECK(cudaMemsetAsync(d_dflash_ring_pos, 0xFF,
                                       size_t(dflash_ring_cap) * sizeof(int32_t), stream));
            sync_stream();
        }
    }

    void ensure_logits_host_buf(uint32_t B) {
        const size_t need = checked_mul(size_t(B), m.cfg.vocab, "logits_host_buf");
        if (logits_host_buf.size() < need) {
            logits_host_buf.resize(need);
        }
    }

    void upload_ring_slice(void* d_ring, const uint8_t* src, uint32_t start_kp,
                           uint32_t count, uint32_t ring_cap, size_t row_bytes) {
        if (count == 0u || ring_cap == 0u) return;
        const uint32_t start_slot = start_kp % ring_cap;
        const uint32_t first_len = std::min(count, ring_cap - start_slot);
        const uint32_t second_len = count - first_len;
        auto* dst = static_cast<uint8_t*>(d_ring);
        CUDA_CHECK(cudaMemcpyAsync(dst + size_t(start_slot) * row_bytes,
                                   src, size_t(first_len) * row_bytes,
                                   cudaMemcpyHostToDevice, stream));
        if (second_len > 0u) {
            CUDA_CHECK(cudaMemcpyAsync(dst,
                                       src + size_t(first_len) * row_bytes,
                                       size_t(second_len) * row_bytes,
                                       cudaMemcpyHostToDevice, stream));
        }
    }

    void download_ring_slice(uint8_t* dst, const void* d_ring, uint32_t start_kp,
                             uint32_t count, uint32_t ring_cap, size_t row_bytes) const {
        if (count == 0u || ring_cap == 0u) return;
        const uint32_t start_slot = start_kp % ring_cap;
        const uint32_t first_len = std::min(count, ring_cap - start_slot);
        const uint32_t second_len = count - first_len;
        const auto* src = static_cast<const uint8_t*>(d_ring);
        CUDA_CHECK(cudaMemcpy(dst,
                              src + size_t(start_slot) * row_bytes,
                              size_t(first_len) * row_bytes,
                              cudaMemcpyDeviceToHost));
        if (second_len > 0u) {
            CUDA_CHECK(cudaMemcpy(dst + size_t(first_len) * row_bytes,
                                  src,
                                  size_t(second_len) * row_bytes,
                                  cudaMemcpyDeviceToHost));
        }
    }

    MuseSessionHeader make_session_header(uint32_t cur_pos) const {
        MuseSessionHeader hdr{};
        std::memcpy(hdr.magic, kSessionMagic, sizeof(kSessionMagic));
        hdr.version = kSessionVersion;
        hdr.pos = cur_pos;
        hdr.n_layers = m.cfg.n_layers;
        hdr.n_swa_layers = n_swa_layers;
        hdr.n_global_layers = n_global_layers;
        hdr.sliding_window = m.cfg.sliding_window;
        hdr.kv_row_bytes = uint32_t(kv_row_bytes);
        hdr.is_q4_kv = is_q4_kv ? 1u : 0u;
        hdr.swa_valid = (n_swa_layers > 0u) ? std::min(cur_pos, m.cfg.sliding_window) : 0u;
        hdr.has_dflash = (has_dflash && !dflash_desynced) ? 1u : 0u;
        if (hdr.has_dflash) {
            hdr.dflash_layers = dflash->cfg.n_layers;
            hdr.dflash_kv_dim = dflash_kv_dim;
            hdr.dflash_valid = std::min(cur_pos, dflash->cfg.sliding_window);
        }
        return hdr;
    }

    bool compute_session_total_bytes(const MuseSessionHeader& hdr, uint64_t& out_bytes) const {
        uint64_t total = sizeof(MuseSessionHeader);
        uint64_t tmp = 0u;

        if (!checked_mul_u64(hdr.pos, sizeof(int32_t), tmp) || !checked_add_u64(total, tmp)) {
            return false;
        }
        uint64_t swa_one = 0u;
        if (!checked_mul_u64(hdr.swa_valid, hdr.kv_row_bytes, swa_one) ||
            !checked_mul_u64(swa_one, 2u, tmp) ||
            !checked_mul_u64(tmp, hdr.n_swa_layers, tmp) ||
            !checked_add_u64(total, tmp)) {
            return false;
        }
        uint64_t glob_one = 0u;
        if (!checked_mul_u64(hdr.pos, hdr.kv_row_bytes, glob_one) ||
            !checked_mul_u64(glob_one, 2u, tmp) ||
            !checked_mul_u64(tmp, hdr.n_global_layers, tmp) ||
            !checked_add_u64(total, tmp)) {
            return false;
        }
        if (hdr.has_dflash) {
            uint64_t df_one = 0u;
            if (!checked_mul_u64(hdr.dflash_valid, hdr.dflash_kv_dim, df_one) ||
                !checked_mul_u64(df_one, sizeof(uint16_t), df_one) ||
                !checked_mul_u64(df_one, 2u, tmp) ||
                !checked_mul_u64(tmp, hdr.dflash_layers, tmp) ||
                !checked_add_u64(total, tmp)) {
                return false;
            }
        }
        out_bytes = total;
        return true;
    }

    bool validate_session_header(const MuseSessionHeader& hdr, uint64_t payload_bytes) const {
        if (std::memcmp(hdr.magic, kSessionMagic, sizeof(kSessionMagic)) != 0) return false;
        if (hdr.version != kSessionVersion) return false;
        if (hdr.n_layers != m.cfg.n_layers) return false;
        if (hdr.n_swa_layers != n_swa_layers) return false;
        if (hdr.n_global_layers != n_global_layers) return false;
        if (hdr.sliding_window != m.cfg.sliding_window) return false;
        if (hdr.kv_row_bytes != uint32_t(kv_row_bytes)) return false;
        if (hdr.is_q4_kv != (is_q4_kv ? 1u : 0u)) return false;
        if (hdr.pos > max_ctx_) return false;
        const uint32_t expected_swa = (n_swa_layers > 0u)
                                          ? std::min(hdr.pos, m.cfg.sliding_window)
                                          : 0u;
        if (hdr.swa_valid != expected_swa) return false;
        if (hdr.has_dflash > 1u) return false;
        if (hdr.has_dflash && has_dflash) {
            if (hdr.dflash_layers != dflash->cfg.n_layers) return false;
            if (hdr.dflash_kv_dim != dflash_kv_dim) return false;
            if (hdr.dflash_valid != std::min(hdr.pos, dflash->cfg.sliding_window)) return false;
        }
        uint64_t expected_total = 0u;
        if (!compute_session_total_bytes(hdr, expected_total)) return false;
        return payload_bytes == expected_total;
    }

    void write_dflash_ring_pos_for_range(uint32_t cur_pos, uint32_t valid_df) {
        if (!has_dflash) return;
        std::vector<int32_t> rp(dflash_ring_cap, -1);
        const uint32_t start_kp = cur_pos - valid_df;
        for (uint32_t i = 0; i < valid_df; i++) {
            const uint32_t kp = start_kp + i;
            rp[kp % dflash_ring_cap] = int32_t(kp);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_dflash_ring_pos, rp.data(),
                                   size_t(dflash_ring_cap) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
};

MuseGlimmerCudaEngine::MuseGlimmerCudaEngine(const MuseModel& model,
                                             const CudaEngineConfig& cfg,
                                             const DFlashModel* dflash)
    : impl_(std::make_unique<Impl>(model, cfg, dflash)) {}

MuseGlimmerCudaEngine::~MuseGlimmerCudaEngine() = default;

void MuseGlimmerCudaEngine::reset() {
    impl_->reset_state();
}

int32_t MuseGlimmerCudaEngine::forward_token(int32_t token_id,
                                             bool compute_logits,
                                             float* logits_out) {
    F8_CHECK(token_id >= 0 && uint32_t(token_id) < impl_->m.cfg.vocab,
             "forward_token: token_id out of vocab range");
    F8_CHECK(impl_->pos_ < impl_->max_ctx_,
             "MuseGlimmerCudaEngine: sequence exceeded max_ctx");

    const uint32_t pos_before = impl_->pos_;

    if (compute_logits) {
        impl_->launch_graphed_target(&token_id, 1u, pos_before, kGraphDecodeGreedy);
        if (logits_out != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                                       size_t(impl_->m.cfg.vocab) * sizeof(float),
                                       cudaMemcpyDeviceToHost, impl_->stream));
        }
    } else {
        impl_->stage_embeddings(&token_id, 1u, impl_->m.token_embd,
                                impl_->emb_row_bytes, impl_->d_token_embd,
                                impl_->token_embd_on_gpu, impl_->m.cfg.hidden);
        impl_->run_target_forward(1u, pos_before, nullptr,
                                  false, false, impl_->has_dflash, false);
    }

    if (impl_->has_dflash) {
        impl_->dflash_inject(1u, pos_before, 0u);
        impl_->note_dflash_injected(1u);
    }

    impl_->tokens_.push_back(token_id);
    impl_->pos_ = pos_before + 1u;

    if (!compute_logits) {
        return -1;
    }
    impl_->sync_stream();
    return impl_->h_argmax_ids[0];
}

int32_t MuseGlimmerCudaEngine::prefill(
    const std::vector<int32_t>& tokens,
    bool reuse_prefix,
    float* logits_out,
    const std::function<void(size_t, size_t)>& progress_cb,
    bool compute_logits,
    const std::function<bool()>& should_abort) {
    F8_CHECK(!tokens.empty(), "prefill requires at least one token");
    F8_CHECK(tokens.size() <= impl_->max_ctx_,
             "prefill sequence exceeds max_ctx");
    for (int32_t tid : tokens) {
        F8_CHECK(tid >= 0 && uint32_t(tid) < impl_->m.cfg.vocab,
                 "prefill: token_id out of vocab range");
    }

    size_t start = 0u;
    if (reuse_prefix && !impl_->tokens_.empty() &&
        (!impl_->has_dflash || !impl_->dflash_desynced)) {
        size_t common = 0u;
        const size_t lim = std::min(tokens.size(), impl_->tokens_.size());
        while (common < lim && tokens[common] == impl_->tokens_[common]) {
            common++;
        }
        if (common == impl_->tokens_.size() && common < tokens.size()) {
            start = common;
        } else if (common == tokens.size() && common == impl_->tokens_.size() &&
                   !compute_logits) {
            return -1;
        } else {
            impl_->reset_state();
        }
    } else {
        impl_->reset_state();
    }

    const size_t total_len = tokens.size();
    const size_t total_new = total_len - start;
    size_t tail_start = total_len;
    if (impl_->has_dflash) {
        const size_t sw = impl_->dflash->cfg.sliding_window;
        const size_t df_lo = (total_len > sw) ? (total_len - sw) : 0u;
        tail_start = std::max(start, df_lo);
    }

    int32_t next_id = -1;
    size_t i = start;
    while (i < total_len) {
        if (should_abort && should_abort()) {
            impl_->sync_stream();
            if (impl_->has_dflash && impl_->dflash_desynced) {
                impl_->dflash_resync_tokens = 0u;
                CUDA_CHECK(cudaMemsetAsync(
                    impl_->d_dflash_ring_pos, 0xFF,
                    size_t(impl_->dflash_ring_cap) * sizeof(int32_t),
                    impl_->stream));
                impl_->sync_stream();
            }
            return -1;
        }

        const bool in_df_tail = impl_->has_dflash && (i >= tail_start);
        size_t step_cap = size_t(impl_->prefill_chunk);
        if (in_df_tail) {
            step_cap = std::min(step_cap, size_t(kDFlashInjectChunk));
        } else if (impl_->has_dflash && i < tail_start) {
            step_cap = std::min(step_cap, tail_start - i);
        }
        const uint32_t chunk = uint32_t(std::min(step_cap, total_len - i));
        const bool is_last = (i + chunk == total_len);
        const bool want_logits = is_last && compute_logits;
        const uint32_t pos_before = uint32_t(i);

        impl_->stage_embeddings(tokens.data() + i, chunk, impl_->m.token_embd,
                                impl_->emb_row_bytes, impl_->d_token_embd,
                                impl_->token_embd_on_gpu, impl_->m.cfg.hidden);
        impl_->run_target_forward(chunk, pos_before, nullptr,
                                  want_logits, want_logits, in_df_tail, false);

        if (in_df_tail) {
            impl_->dflash_inject(chunk, pos_before, 0u);
        } else if (impl_->has_dflash) {
            impl_->dflash_desynced = true;
            impl_->dflash_resync_tokens = 0u;
        }

        for (uint32_t t = 0; t < chunk; t++) {
            impl_->tokens_.push_back(tokens[i + t]);
        }
        impl_->pos_ = pos_before + chunk;
        i += chunk;

        if (want_logits) {
            cu::launch_argmax(impl_->d_logits, impl_->d_argmax_ids,
                              impl_->m.cfg.vocab, impl_->stream);
            CUDA_CHECK(cudaMemcpyAsync(impl_->h_argmax_ids, impl_->d_argmax_ids,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost,
                                       impl_->stream));
            if (logits_out != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                                           size_t(impl_->m.cfg.vocab) * sizeof(float),
                                           cudaMemcpyDeviceToHost, impl_->stream));
            }
            impl_->sync_stream();
            next_id = impl_->h_argmax_ids[0];
        } else if (progress_cb || is_last) {
            impl_->sync_stream();
        }

        if (progress_cb) {
            progress_cb(i - start, total_new);
        }
    }

    if (impl_->has_dflash) {
        impl_->dflash_desynced = false;
        impl_->dflash_resync_tokens = 0u;
    }
    return next_id;
}

bool MuseGlimmerCudaEngine::has_mtp() const {
    return impl_->has_dflash || (impl_->cfg.enable_mtp && impl_->cfg.mtp_draft_steps > 0u);
}

bool MuseGlimmerCudaEngine::has_dflash() const {
    return impl_->has_dflash;
}

uint32_t MuseGlimmerCudaEngine::max_spec_emit() const {
    if (impl_->has_dflash) {
        return impl_->dflash->cfg.block_size;
    }
    return std::min<uint32_t>(impl_->cfg.mtp_draft_steps + 1u, 8u);
}

std::vector<int32_t> MuseGlimmerCudaEngine::forward_speculative_greedy(
    int32_t token_id, uint32_t max_emit) {
    F8_CHECK(token_id >= 0 && uint32_t(token_id) < impl_->m.cfg.vocab,
             "forward_speculative_greedy: token_id out of vocab range");
    F8_CHECK(impl_->pos_ < impl_->max_ctx_,
             "MuseGlimmerCudaEngine: sequence exceeded max_ctx");

    std::vector<int32_t> seq = impl_->build_draft_seq(token_id, max_emit);
    const uint32_t B = uint32_t(seq.size());
    if (B == 1u) {
        return {forward_token(token_id, true, nullptr)};
    }

    const uint32_t n_draft = B - 1u;
    const uint32_t start_pos = impl_->pos_;

    impl_->launch_graphed_target(seq.data(), B, start_pos, kGraphVerifyGreedy);
    impl_->sync_stream();

    std::vector<int32_t> out;
    out.reserve(B);
    out.push_back(impl_->h_argmax_ids[0]);
    uint32_t n_keep = 1u;
    impl_->stats_.mtp_drafted += n_draft;

    for (uint32_t s = 0; s < n_draft; s++) {
        if (impl_->h_argmax_ids[s] == seq[s + 1u]) {
            impl_->stats_.mtp_accepted++;
            n_keep = s + 2u;
            out.push_back(impl_->h_argmax_ids[s + 1u]);
        } else {
            break;
        }
    }

    for (uint32_t t = 0; t < n_keep; t++) {
        impl_->tokens_.push_back(seq[t]);
    }
    impl_->pos_ = start_pos + n_keep;

    if (impl_->has_dflash) {
        impl_->dflash_inject(n_keep, start_pos, 0u);
        impl_->note_dflash_injected(n_keep);
    }
    return out;
}

std::vector<int32_t> MuseGlimmerCudaEngine::forward_speculative(
    int32_t token_id,
    uint32_t max_emit,
    const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const float*)>& verify_fn) {
    F8_CHECK(token_id >= 0 && uint32_t(token_id) < impl_->m.cfg.vocab,
             "forward_speculative: token_id out of vocab range");
    F8_CHECK(impl_->pos_ < impl_->max_ctx_,
             "MuseGlimmerCudaEngine: sequence exceeded max_ctx");

    const uint32_t vocab = impl_->m.cfg.vocab;
    std::vector<int32_t> seq = impl_->build_draft_seq(token_id, max_emit);
    const uint32_t B = uint32_t(seq.size());
    const uint32_t start_pos = impl_->pos_;

    impl_->ensure_logits_host_buf(B);
    impl_->launch_graphed_target(seq.data(), B, start_pos, kGraphVerifyFullLogits);
    CUDA_CHECK(cudaMemcpyAsync(impl_->logits_host_buf.data(), impl_->d_logits,
                               size_t(B) * vocab * sizeof(float),
                               cudaMemcpyDeviceToHost, impl_->stream));
    impl_->sync_stream();

    if (B == 1u) {
        impl_->tokens_.push_back(token_id);
        impl_->pos_ = start_pos + 1u;
        if (impl_->has_dflash) {
            impl_->dflash_inject(1u, start_pos, 0u);
            impl_->note_dflash_injected(1u);
        }
        auto [acc, chosen] = verify_fn(0u, -1, impl_->logits_host_buf.data());
        (void)acc;
        return {chosen};
    }

    const uint32_t n_draft = B - 1u;
    std::vector<int32_t> out;
    out.reserve(B);
    uint32_t n_keep = 1u;
    impl_->stats_.mtp_drafted += n_draft;

    for (uint32_t s = 0; s < n_draft; s++) {
        auto [acc, tok] = verify_fn(s, seq[s + 1u],
                                    impl_->logits_host_buf.data() + size_t(s) * vocab);
        out.push_back(tok);
        if (acc) {
            impl_->stats_.mtp_accepted++;
            n_keep = s + 2u;
        } else {
            break;
        }
    }
    if (n_keep == B) {
        auto [acc_b, tok_b] = verify_fn(
            n_draft, -1, impl_->logits_host_buf.data() + size_t(n_draft) * vocab);
        (void)acc_b;
        out.push_back(tok_b);
    }

    for (uint32_t t = 0; t < n_keep; t++) {
        impl_->tokens_.push_back(seq[t]);
    }
    impl_->pos_ = start_pos + n_keep;

    if (impl_->has_dflash) {
        impl_->dflash_inject(n_keep, start_pos, 0u);
        impl_->note_dflash_injected(n_keep);
    }
    return out;
}

std::vector<int32_t> MuseGlimmerCudaEngine::forward_speculative_topk(
    int32_t token_id,
    uint32_t max_emit,
    const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const int32_t*, const float*, uint32_t)>& verify_topk_fn) {
    F8_CHECK(token_id >= 0 && uint32_t(token_id) < impl_->m.cfg.vocab,
             "forward_speculative_topk: token_id out of vocab range");
    F8_CHECK(impl_->pos_ < impl_->max_ctx_,
             "MuseGlimmerCudaEngine: sequence exceeded max_ctx");

    std::vector<int32_t> seq = impl_->build_draft_seq(token_id, max_emit);
    const uint32_t B = uint32_t(seq.size());
    const uint32_t start_pos = impl_->pos_;

    impl_->launch_graphed_target(seq.data(), B, start_pos, kGraphVerifyTopk64);
    impl_->sync_stream();

    if (B == 1u) {
        impl_->tokens_.push_back(token_id);
        impl_->pos_ = start_pos + 1u;
        if (impl_->has_dflash) {
            impl_->dflash_inject(1u, start_pos, 0u);
            impl_->note_dflash_injected(1u);
        }
        auto [acc, chosen] = verify_topk_fn(
            0u, -1, impl_->h_topk_ids, impl_->h_topk_vals, kTopkWidth);
        (void)acc;
        return {chosen};
    }

    const uint32_t n_draft = B - 1u;
    std::vector<int32_t> out;
    out.reserve(B);
    uint32_t n_keep = 1u;
    impl_->stats_.mtp_drafted += n_draft;

    for (uint32_t s = 0; s < n_draft; s++) {
        auto [acc, tok] = verify_topk_fn(
            s, seq[s + 1u],
            impl_->h_topk_ids + size_t(s) * kTopkWidth,
            impl_->h_topk_vals + size_t(s) * kTopkWidth,
            kTopkWidth);
        out.push_back(tok);
        if (acc) {
            impl_->stats_.mtp_accepted++;
            n_keep = s + 2u;
        } else {
            break;
        }
    }
    if (n_keep == B) {
        auto [acc_b, tok_b] = verify_topk_fn(
            n_draft, -1,
            impl_->h_topk_ids + size_t(n_draft) * kTopkWidth,
            impl_->h_topk_vals + size_t(n_draft) * kTopkWidth,
            kTopkWidth);
        (void)acc_b;
        out.push_back(tok_b);
    }

    for (uint32_t t = 0; t < n_keep; t++) {
        impl_->tokens_.push_back(seq[t]);
    }
    impl_->pos_ = start_pos + n_keep;

    if (impl_->has_dflash) {
        impl_->dflash_inject(n_keep, start_pos, 0u);
        impl_->note_dflash_injected(n_keep);
    }
    return out;
}

StateSnapshot MuseGlimmerCudaEngine::save_snapshot() const {
    impl_->sync_stream();
    StateSnapshot snap;
    snap.pos = impl_->pos_;
    snap.tokens = impl_->tokens_;

    if (impl_->n_swa_layers > 0u) {
        const uint32_t valid_swa = std::min(impl_->pos_, impl_->m.cfg.sliding_window);
        snap.muse_swa_valid = valid_swa;
        if (valid_swa > 0u) {
            const size_t layer_bytes = size_t(valid_swa) * impl_->kv_row_bytes;
            const size_t total_bytes = size_t(impl_->n_swa_layers) * layer_bytes;
            snap.muse_swa_k.resize(total_bytes);
            snap.muse_swa_v.resize(total_bytes);
            const uint32_t start_kp = impl_->pos_ - valid_swa;
            size_t off = 0u;
            for (const MuseDevBlock& db : impl_->blocks) {
                if (!db.is_swa) continue;
                impl_->download_ring_slice(snap.muse_swa_k.data() + off,
                                           db.d_k_cache, start_kp, valid_swa,
                                           impl_->swa_ring_cap, impl_->kv_row_bytes);
                impl_->download_ring_slice(snap.muse_swa_v.data() + off,
                                           db.d_v_cache, start_kp, valid_swa,
                                           impl_->swa_ring_cap, impl_->kv_row_bytes);
                off += layer_bytes;
            }
        }
    }

    if (impl_->has_dflash && !impl_->dflash_desynced) {
        const uint32_t valid_df = std::min(impl_->pos_, impl_->dflash->cfg.sliding_window);
        snap.dflash_valid = valid_df;
        if (valid_df > 0u) {
            const size_t df_row_bytes = size_t(impl_->dflash_kv_dim) * sizeof(uint16_t);
            const size_t layer_bytes = size_t(valid_df) * df_row_bytes;
            const size_t total_bytes = size_t(impl_->dflash->cfg.n_layers) * layer_bytes;
            snap.dflash_k.resize(total_bytes);
            snap.dflash_v.resize(total_bytes);
            snap.dflash_ring_pos.resize(valid_df);
            const uint32_t start_kp = impl_->pos_ - valid_df;
            for (uint32_t i = 0; i < valid_df; i++) {
                snap.dflash_ring_pos[i] = int32_t(start_kp + i);
            }
            size_t off = 0u;
            for (const DFlashDevBlock& db : impl_->df_blocks) {
                impl_->download_ring_slice(snap.dflash_k.data() + off,
                                           db.d_k_ring_f16, start_kp, valid_df,
                                           impl_->dflash_ring_cap, df_row_bytes);
                impl_->download_ring_slice(snap.dflash_v.data() + off,
                                           db.d_v_ring_f16, start_kp, valid_df,
                                           impl_->dflash_ring_cap, df_row_bytes);
                off += layer_bytes;
            }
        }
    }
    return snap;
}

void MuseGlimmerCudaEngine::restore_snapshot(const StateSnapshot& snap) {
    F8_CHECK(snap.pos <= impl_->max_ctx_, "restore_snapshot: pos exceeds max_ctx");
    F8_CHECK(snap.tokens.size() == snap.pos, "restore_snapshot: token history size mismatch");
    const uint32_t expected_swa = (impl_->n_swa_layers > 0u)
                                      ? std::min(snap.pos, impl_->m.cfg.sliding_window)
                                      : 0u;
    F8_CHECK(snap.muse_swa_valid == expected_swa,
             "restore_snapshot: SWA valid count mismatch");
    const size_t swa_layer_bytes = size_t(expected_swa) * impl_->kv_row_bytes;
    const size_t swa_total_bytes = size_t(impl_->n_swa_layers) * swa_layer_bytes;
    F8_CHECK(snap.muse_swa_k.size() == swa_total_bytes &&
                 snap.muse_swa_v.size() == swa_total_bytes,
             "restore_snapshot: SWA buffer size mismatch");

    impl_->sync_stream();

    if (expected_swa > 0u) {
        const uint32_t start_kp = snap.pos - expected_swa;
        size_t off = 0u;
        for (MuseDevBlock& db : impl_->blocks) {
            if (!db.is_swa) continue;
            impl_->upload_ring_slice(db.d_k_cache, snap.muse_swa_k.data() + off,
                                     start_kp, expected_swa,
                                     impl_->swa_ring_cap, impl_->kv_row_bytes);
            impl_->upload_ring_slice(db.d_v_cache, snap.muse_swa_v.data() + off,
                                     start_kp, expected_swa,
                                     impl_->swa_ring_cap, impl_->kv_row_bytes);
            off += swa_layer_bytes;
        }
    }

    if (impl_->has_dflash) {
        const uint32_t expected_df = std::min(snap.pos, impl_->dflash->cfg.sliding_window);
        const size_t df_row_bytes = size_t(impl_->dflash_kv_dim) * sizeof(uint16_t);
        const size_t df_layer_bytes = size_t(expected_df) * df_row_bytes;
        const size_t df_total_bytes = size_t(impl_->dflash->cfg.n_layers) * df_layer_bytes;
        if (snap.pos == 0u) {
            CUDA_CHECK(cudaMemsetAsync(impl_->d_dflash_ring_pos, 0xFF,
                                       size_t(impl_->dflash_ring_cap) * sizeof(int32_t),
                                       impl_->stream));
            impl_->dflash_desynced = false;
            impl_->dflash_resync_tokens = 0u;
        } else if (snap.dflash_valid == expected_df &&
                   snap.dflash_k.size() == df_total_bytes &&
                   snap.dflash_v.size() == df_total_bytes) {
            const uint32_t start_kp = snap.pos - expected_df;
            size_t off = 0u;
            for (DFlashDevBlock& db : impl_->df_blocks) {
                impl_->upload_ring_slice(db.d_k_ring_f16, snap.dflash_k.data() + off,
                                         start_kp, expected_df,
                                         impl_->dflash_ring_cap, df_row_bytes);
                impl_->upload_ring_slice(db.d_v_ring_f16, snap.dflash_v.data() + off,
                                         start_kp, expected_df,
                                         impl_->dflash_ring_cap, df_row_bytes);
                off += df_layer_bytes;
            }
            std::vector<int32_t> rp(impl_->dflash_ring_cap, -1);
            if (snap.dflash_ring_pos.size() == expected_df) {
                for (uint32_t i = 0; i < expected_df; i++) {
                    const int32_t kp = snap.dflash_ring_pos[i];
                    if (kp >= int32_t(start_kp) && kp < int32_t(snap.pos)) {
                        rp[uint32_t(kp) % impl_->dflash_ring_cap] = kp;
                    }
                }
            } else {
                for (uint32_t i = 0; i < expected_df; i++) {
                    const uint32_t kp = start_kp + i;
                    rp[kp % impl_->dflash_ring_cap] = int32_t(kp);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(impl_->d_dflash_ring_pos, rp.data(),
                                       size_t(impl_->dflash_ring_cap) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, impl_->stream));
            impl_->dflash_desynced = false;
            impl_->dflash_resync_tokens = 0u;
        } else {
            CUDA_CHECK(cudaMemsetAsync(impl_->d_dflash_ring_pos, 0xFF,
                                       size_t(impl_->dflash_ring_cap) * sizeof(int32_t),
                                       impl_->stream));
            impl_->dflash_desynced = true;
            impl_->dflash_resync_tokens = 0u;
        }
    }

    impl_->sync_stream();
    impl_->pos_ = snap.pos;
    impl_->tokens_ = snap.tokens;
}

size_t MuseGlimmerCudaEngine::estimate_full_session_bytes() const {
    const MuseSessionHeader hdr = impl_->make_session_header(impl_->pos_);
    uint64_t total = 0u;
    if (!impl_->compute_session_total_bytes(hdr, total)) return 0u;
    return static_cast<size_t>(total);
}

bool MuseGlimmerCudaEngine::save_full_session_mem(std::vector<uint8_t>& out_buf) const {
    if (impl_->tokens_.size() != impl_->pos_) return false;
    impl_->sync_stream();

    const MuseSessionHeader hdr = impl_->make_session_header(impl_->pos_);
    uint64_t total_u64 = 0u;
    if (!impl_->compute_session_total_bytes(hdr, total_u64)) return false;
    if (total_u64 > (std::numeric_limits<size_t>::max)()) return false;

    out_buf.resize(static_cast<size_t>(total_u64));
    uint8_t* p = out_buf.data();
    std::memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);

    if (hdr.pos > 0u) {
        const size_t tok_bytes = size_t(hdr.pos) * sizeof(int32_t);
        std::memcpy(p, impl_->tokens_.data(), tok_bytes);
        p += tok_bytes;
    }

    if (hdr.swa_valid > 0u) {
        const size_t swa_bytes = size_t(hdr.swa_valid) * impl_->kv_row_bytes;
        const uint32_t start_kp = hdr.pos - hdr.swa_valid;
        for (const MuseDevBlock& db : impl_->blocks) {
            if (!db.is_swa) continue;
            impl_->download_ring_slice(p, db.d_k_cache, start_kp, hdr.swa_valid,
                                       impl_->swa_ring_cap, impl_->kv_row_bytes);
            p += swa_bytes;
            impl_->download_ring_slice(p, db.d_v_cache, start_kp, hdr.swa_valid,
                                       impl_->swa_ring_cap, impl_->kv_row_bytes);
            p += swa_bytes;
        }
    }

    if (hdr.pos > 0u) {
        const size_t glob_bytes = size_t(hdr.pos) * impl_->kv_row_bytes;
        for (const MuseDevBlock& db : impl_->blocks) {
            if (db.is_swa) continue;
            CUDA_CHECK(cudaMemcpy(p, db.d_k_cache, glob_bytes, cudaMemcpyDeviceToHost));
            p += glob_bytes;
            CUDA_CHECK(cudaMemcpy(p, db.d_v_cache, glob_bytes, cudaMemcpyDeviceToHost));
            p += glob_bytes;
        }
    }

    if (hdr.has_dflash && hdr.dflash_valid > 0u) {
        const size_t df_row_bytes = size_t(impl_->dflash_kv_dim) * sizeof(uint16_t);
        const size_t df_bytes = size_t(hdr.dflash_valid) * df_row_bytes;
        const uint32_t start_kp = hdr.pos - hdr.dflash_valid;
        for (const DFlashDevBlock& db : impl_->df_blocks) {
            impl_->download_ring_slice(p, db.d_k_ring_f16, start_kp, hdr.dflash_valid,
                                       impl_->dflash_ring_cap, df_row_bytes);
            p += df_bytes;
            impl_->download_ring_slice(p, db.d_v_ring_f16, start_kp, hdr.dflash_valid,
                                       impl_->dflash_ring_cap, df_row_bytes);
            p += df_bytes;
        }
    }
    return true;
}

bool MuseGlimmerCudaEngine::restore_full_session_mem(const std::vector<uint8_t>& in_buf) {
    if (in_buf.size() < sizeof(MuseSessionHeader)) return false;
    MuseSessionHeader hdr{};
    std::memcpy(&hdr, in_buf.data(), sizeof(hdr));
    if (!impl_->validate_session_header(hdr, in_buf.size())) return false;

    const uint8_t* p = in_buf.data() + sizeof(hdr);
    std::vector<int32_t> new_tokens(hdr.pos);
    if (hdr.pos > 0u) {
        const size_t tok_bytes = size_t(hdr.pos) * sizeof(int32_t);
        std::memcpy(new_tokens.data(), p, tok_bytes);
        p += tok_bytes;
        for (int32_t tid : new_tokens) {
            if (tid < 0 || uint32_t(tid) >= impl_->m.cfg.vocab) return false;
        }
    }

    impl_->sync_stream();

    if (hdr.swa_valid > 0u) {
        const size_t swa_bytes = size_t(hdr.swa_valid) * impl_->kv_row_bytes;
        const uint32_t start_kp = hdr.pos - hdr.swa_valid;
        for (MuseDevBlock& db : impl_->blocks) {
            if (!db.is_swa) continue;
            impl_->upload_ring_slice(db.d_k_cache, p, start_kp, hdr.swa_valid,
                                     impl_->swa_ring_cap, impl_->kv_row_bytes);
            p += swa_bytes;
            impl_->upload_ring_slice(db.d_v_cache, p, start_kp, hdr.swa_valid,
                                     impl_->swa_ring_cap, impl_->kv_row_bytes);
            p += swa_bytes;
        }
    }

    if (hdr.pos > 0u) {
        const size_t glob_bytes = size_t(hdr.pos) * impl_->kv_row_bytes;
        for (MuseDevBlock& db : impl_->blocks) {
            if (db.is_swa) continue;
            CUDA_CHECK(cudaMemcpyAsync(db.d_k_cache, p, glob_bytes,
                                       cudaMemcpyHostToDevice, impl_->stream));
            p += glob_bytes;
            CUDA_CHECK(cudaMemcpyAsync(db.d_v_cache, p, glob_bytes,
                                       cudaMemcpyHostToDevice, impl_->stream));
            p += glob_bytes;
        }
    }

    if (impl_->has_dflash) {
        if (hdr.has_dflash && hdr.dflash_valid > 0u) {
            const size_t df_row_bytes = size_t(impl_->dflash_kv_dim) * sizeof(uint16_t);
            const size_t df_bytes = size_t(hdr.dflash_valid) * df_row_bytes;
            const uint32_t start_kp = hdr.pos - hdr.dflash_valid;
            for (DFlashDevBlock& db : impl_->df_blocks) {
                impl_->upload_ring_slice(db.d_k_ring_f16, p, start_kp, hdr.dflash_valid,
                                         impl_->dflash_ring_cap, df_row_bytes);
                p += df_bytes;
                impl_->upload_ring_slice(db.d_v_ring_f16, p, start_kp, hdr.dflash_valid,
                                         impl_->dflash_ring_cap, df_row_bytes);
                p += df_bytes;
            }
            impl_->write_dflash_ring_pos_for_range(hdr.pos, hdr.dflash_valid);
            impl_->dflash_desynced = false;
            impl_->dflash_resync_tokens = 0u;
        } else {
            CUDA_CHECK(cudaMemsetAsync(impl_->d_dflash_ring_pos, 0xFF,
                                       size_t(impl_->dflash_ring_cap) * sizeof(int32_t),
                                       impl_->stream));
            impl_->dflash_desynced = (hdr.pos > 0u);
            impl_->dflash_resync_tokens = 0u;
        }
    }

    impl_->sync_stream();
    impl_->pos_ = hdr.pos;
    impl_->tokens_ = std::move(new_tokens);
    return true;
}

bool MuseGlimmerCudaEngine::save_full_session(const std::string& file_path) const {
    if (impl_->tokens_.size() != impl_->pos_) return false;
    FILE* f = std::fopen(file_path.c_str(), "wb");
    if (!f) return false;
    struct FileCloser {
        FILE* fp = nullptr;
        ~FileCloser() { if (fp) std::fclose(fp); }
        bool close_checked() {
            if (!fp) return true;
            FILE* t = fp;
            fp = nullptr;
            return std::fclose(t) == 0;
        }
    } closer{f};

    std::vector<char> stdio_buf(kIoChunkBytes);
    std::setvbuf(f, stdio_buf.data(), _IOFBF, stdio_buf.size());
    std::vector<uint8_t> stage(kIoChunkBytes);

    impl_->sync_stream();
    const MuseSessionHeader hdr = impl_->make_session_header(impl_->pos_);

    auto write_all = [&](const void* data, size_t bytes) -> bool {
        return bytes == 0u || std::fwrite(data, 1u, bytes, f) == bytes;
    };
    auto dump_dev = [&](const void* d_src, size_t total_bytes) -> bool {
        const auto* src = static_cast<const uint8_t*>(d_src);
        size_t off = 0u;
        while (off < total_bytes) {
            const size_t chunk = std::min(stage.size(), total_bytes - off);
            CUDA_CHECK(cudaMemcpy(stage.data(), src + off, chunk, cudaMemcpyDeviceToHost));
            if (!write_all(stage.data(), chunk)) return false;
            off += chunk;
        }
        return true;
    };
    auto dump_ring = [&](const void* d_ring, uint32_t start_kp, uint32_t count,
                         uint32_t ring_cap, size_t row_bytes) -> bool {
        if (count == 0u) return true;
        const uint32_t start_slot = start_kp % ring_cap;
        const uint32_t first_len = std::min(count, ring_cap - start_slot);
        const uint32_t second_len = count - first_len;
        const auto* src = static_cast<const uint8_t*>(d_ring);
        if (!dump_dev(src + size_t(start_slot) * row_bytes, size_t(first_len) * row_bytes)) {
            return false;
        }
        if (second_len > 0u) {
            if (!dump_dev(src, size_t(second_len) * row_bytes)) return false;
        }
        return true;
    };

    bool ok = write_all(&hdr, sizeof(hdr));
    if (ok && hdr.pos > 0u) {
        ok = write_all(impl_->tokens_.data(), size_t(hdr.pos) * sizeof(int32_t));
    }
    if (ok && hdr.swa_valid > 0u) {
        const uint32_t start_kp = hdr.pos - hdr.swa_valid;
        for (const MuseDevBlock& db : impl_->blocks) {
            if (!db.is_swa) continue;
            ok = dump_ring(db.d_k_cache, start_kp, hdr.swa_valid,
                           impl_->swa_ring_cap, impl_->kv_row_bytes);
            if (!ok) break;
            ok = dump_ring(db.d_v_cache, start_kp, hdr.swa_valid,
                           impl_->swa_ring_cap, impl_->kv_row_bytes);
            if (!ok) break;
        }
    }
    if (ok && hdr.pos > 0u) {
        const size_t glob_bytes = size_t(hdr.pos) * impl_->kv_row_bytes;
        for (const MuseDevBlock& db : impl_->blocks) {
            if (db.is_swa) continue;
            ok = dump_dev(db.d_k_cache, glob_bytes);
            if (!ok) break;
            ok = dump_dev(db.d_v_cache, glob_bytes);
            if (!ok) break;
        }
    }
    if (ok && hdr.has_dflash && hdr.dflash_valid > 0u) {
        const size_t df_row_bytes = size_t(impl_->dflash_kv_dim) * sizeof(uint16_t);
        const uint32_t start_kp = hdr.pos - hdr.dflash_valid;
        for (const DFlashDevBlock& db : impl_->df_blocks) {
            ok = dump_ring(db.d_k_ring_f16, start_kp, hdr.dflash_valid,
                           impl_->dflash_ring_cap, df_row_bytes);
            if (!ok) break;
            ok = dump_ring(db.d_v_ring_f16, start_kp, hdr.dflash_valid,
                           impl_->dflash_ring_cap, df_row_bytes);
            if (!ok) break;
        }
    }

    const bool closed_ok = closer.close_checked();
    return ok && closed_ok;
}

bool MuseGlimmerCudaEngine::restore_full_session(const std::string& file_path) {
    FILE* f = std::fopen(file_path.c_str(), "rb");
    if (!f) return false;
    struct FileCloser {
        FILE* fp = nullptr;
        ~FileCloser() { if (fp) std::fclose(fp); }
        void close_now() { if (fp) { std::fclose(fp); fp = nullptr; } }
    } closer{f};

    std::vector<char> stdio_buf(kIoChunkBytes);
    std::setvbuf(f, stdio_buf.data(), _IOFBF, stdio_buf.size());

#if defined(_WIN32)
    if (_fseeki64(f, 0, SEEK_END) != 0) return false;
    const __int64 file_len = _ftelli64(f);
    if (file_len < __int64(sizeof(MuseSessionHeader)) || _fseeki64(f, 0, SEEK_SET) != 0) {
        return false;
    }
    const uint64_t total_file_bytes = static_cast<uint64_t>(file_len);
#else
    if (fseeko(f, 0, SEEK_END) != 0) return false;
    const off_t file_len = ftello(f);
    if (file_len < off_t(sizeof(MuseSessionHeader)) || fseeko(f, 0, SEEK_SET) != 0) {
        return false;
    }
    const uint64_t total_file_bytes = static_cast<uint64_t>(file_len);
#endif

    MuseSessionHeader hdr{};
    if (std::fread(&hdr, 1u, sizeof(hdr), f) != sizeof(hdr) ||
        !impl_->validate_session_header(hdr, total_file_bytes)) {
        return false;
    }

    std::vector<int32_t> new_tokens(hdr.pos);
    if (hdr.pos > 0u) {
        const size_t tok_bytes = size_t(hdr.pos) * sizeof(int32_t);
        if (std::fread(new_tokens.data(), 1u, tok_bytes, f) != tok_bytes) {
            return false;
        }
        for (int32_t tid : new_tokens) {
            if (tid < 0 || uint32_t(tid) >= impl_->m.cfg.vocab) {
                return false;
            }
        }
    }

    std::vector<uint8_t> stage(kIoChunkBytes);
    auto load_dev = [&](void* d_dst, size_t total_bytes) -> bool {
        auto* dst = static_cast<uint8_t*>(d_dst);
        size_t off = 0u;
        while (off < total_bytes) {
            const size_t chunk = std::min(stage.size(), total_bytes - off);
            if (std::fread(stage.data(), 1u, chunk, f) != chunk) return false;
            CUDA_CHECK(cudaMemcpy(dst + off, stage.data(), chunk, cudaMemcpyHostToDevice));
            off += chunk;
        }
        return true;
    };
    auto load_ring = [&](void* d_ring, uint32_t start_kp, uint32_t count,
                         uint32_t ring_cap, size_t row_bytes) -> bool {
        if (count == 0u) return true;
        const uint32_t start_slot = start_kp % ring_cap;
        const uint32_t first_len = std::min(count, ring_cap - start_slot);
        const uint32_t second_len = count - first_len;
        auto* dst = static_cast<uint8_t*>(d_ring);
        if (!load_dev(dst + size_t(start_slot) * row_bytes, size_t(first_len) * row_bytes)) {
            return false;
        }
        if (second_len > 0u) {
            if (!load_dev(dst, size_t(second_len) * row_bytes)) return false;
        }
        return true;
    };

    impl_->sync_stream();
    bool ok = true;
    if (hdr.swa_valid > 0u) {
        const uint32_t start_kp = hdr.pos - hdr.swa_valid;
        for (MuseDevBlock& db : impl_->blocks) {
            if (!db.is_swa) continue;
            ok = load_ring(db.d_k_cache, start_kp, hdr.swa_valid,
                           impl_->swa_ring_cap, impl_->kv_row_bytes);
            if (!ok) break;
            ok = load_ring(db.d_v_cache, start_kp, hdr.swa_valid,
                           impl_->swa_ring_cap, impl_->kv_row_bytes);
            if (!ok) break;
        }
    }
    if (ok && hdr.pos > 0u) {
        const size_t glob_bytes = size_t(hdr.pos) * impl_->kv_row_bytes;
        for (MuseDevBlock& db : impl_->blocks) {
            if (db.is_swa) continue;
            ok = load_dev(db.d_k_cache, glob_bytes);
            if (!ok) break;
            ok = load_dev(db.d_v_cache, glob_bytes);
            if (!ok) break;
        }
    }
    if (ok && impl_->has_dflash) {
        if (hdr.has_dflash && hdr.dflash_valid > 0u) {
            const size_t df_row_bytes = size_t(impl_->dflash_kv_dim) * sizeof(uint16_t);
            const uint32_t start_kp = hdr.pos - hdr.dflash_valid;
            for (DFlashDevBlock& db : impl_->df_blocks) {
                ok = load_ring(db.d_k_ring_f16, start_kp, hdr.dflash_valid,
                               impl_->dflash_ring_cap, df_row_bytes);
                if (!ok) break;
                ok = load_ring(db.d_v_ring_f16, start_kp, hdr.dflash_valid,
                               impl_->dflash_ring_cap, df_row_bytes);
                if (!ok) break;
            }
            if (ok) {
                impl_->write_dflash_ring_pos_for_range(hdr.pos, hdr.dflash_valid);
                impl_->dflash_desynced = false;
                impl_->dflash_resync_tokens = 0u;
            }
        } else {
            CUDA_CHECK(cudaMemsetAsync(impl_->d_dflash_ring_pos, 0xFF,
                                       size_t(impl_->dflash_ring_cap) * sizeof(int32_t),
                                       impl_->stream));
            impl_->dflash_desynced = (hdr.pos > 0u);
            impl_->dflash_resync_tokens = 0u;
        }
    }

    closer.close_now();
    if (!ok) {
        impl_->reset_state();
        return false;
    }
    impl_->sync_stream();
    impl_->pos_ = hdr.pos;
    impl_->tokens_ = std::move(new_tokens);
    return true;
}

const std::vector<int32_t>& MuseGlimmerCudaEngine::token_history() const {
    return impl_->tokens_;
}

void MuseGlimmerCudaEngine::populate_synthetic_context(uint32_t target_pos) {
    F8_CHECK(target_pos <= impl_->max_ctx_,
             "populate_synthetic_context: target_pos exceeds max_ctx");
    impl_->sync_stream();

    constexpr uint32_t kSynthBatch = 1024u;
    std::vector<uint8_t> synth_kv;
    fill_synthetic_kv_rows(synth_kv, kSynthBatch, impl_->kv_dim,
                           impl_->kv_row_bytes, impl_->is_q4_kv);

    auto fill_dev = [&](void* d_dst, uint32_t n_rows) {
        auto* dst = static_cast<uint8_t*>(d_dst);
        uint32_t done = 0u;
        while (done < n_rows) {
            const uint32_t take = std::min(kSynthBatch, n_rows - done);
            CUDA_CHECK(cudaMemcpy(dst + size_t(done) * impl_->kv_row_bytes,
                                  synth_kv.data(),
                                  size_t(take) * impl_->kv_row_bytes,
                                  cudaMemcpyHostToDevice));
            done += take;
        }
    };

    for (MuseDevBlock& db : impl_->blocks) {
        if (db.is_swa) {
            fill_dev(db.d_k_cache, impl_->swa_ring_cap);
            fill_dev(db.d_v_cache, impl_->swa_ring_cap);
        } else {
            fill_dev(db.d_k_cache, target_pos);
            fill_dev(db.d_v_cache, target_pos);
        }
    }

    if (impl_->has_dflash) {
        CUDA_CHECK(cudaMemsetAsync(impl_->d_dflash_ring_pos, 0xFF,
                                   size_t(impl_->dflash_ring_cap) * sizeof(int32_t),
                                   impl_->stream));
        const uint32_t valid_df = std::min(target_pos, impl_->dflash->cfg.sliding_window);
        if (valid_df > 0u) {
            std::vector<uint16_t> synth_df;
            fill_synthetic_fp16_rows(synth_df, valid_df, impl_->dflash_kv_dim);
            const size_t df_row_bytes = size_t(impl_->dflash_kv_dim) * sizeof(uint16_t);
            const uint32_t start_kp = target_pos - valid_df;
            for (DFlashDevBlock& db : impl_->df_blocks) {
                impl_->upload_ring_slice(db.d_k_ring_f16,
                                         reinterpret_cast<const uint8_t*>(synth_df.data()),
                                         start_kp, valid_df,
                                         impl_->dflash_ring_cap, df_row_bytes);
                impl_->upload_ring_slice(db.d_v_ring_f16,
                                         reinterpret_cast<const uint8_t*>(synth_df.data()),
                                         start_kp, valid_df,
                                         impl_->dflash_ring_cap, df_row_bytes);
            }
            impl_->write_dflash_ring_pos_for_range(target_pos, valid_df);
        }
        impl_->dflash_desynced = false;
        impl_->dflash_resync_tokens = 0u;
    }

    impl_->sync_stream();
    impl_->pos_ = target_pos;
    impl_->tokens_.assign(target_pos, 1);
}

uint32_t MuseGlimmerCudaEngine::pos() const {
    return impl_->pos_;
}

uint32_t MuseGlimmerCudaEngine::max_ctx() const {
    return impl_->max_ctx_;
}

EngineStats MuseGlimmerCudaEngine::stats() const {
    EngineStats s = impl_->stats_;
    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        s.vram_free_bytes = free_b;
        s.vram_used_bytes = (total_b >= free_b) ? (total_b - free_b) : impl_->vram_allocated_bytes;
    } else {
        s.vram_used_bytes = impl_->vram_allocated_bytes;
    }
    return s;
}

void MuseGlimmerCudaEngine::reset_stats() {
    impl_->stats_ = {};
}

}  // namespace f8
