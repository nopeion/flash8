#include "ops/cpu/quant_moe_q8k.hpp"

namespace f8 {

void moe_cpu_experts_fused(
    const uint32_t* expert_ids, const float* weights, uint32_t n_exp,
    const void* gate_exps, uint32_t gate_type,
    const void* up_exps, uint32_t up_type,
    const void* down_exps, uint32_t down_type,
    const float* x, float* y_out, uint32_t hidden, uint32_t ff,
    float* act_buf, ThreadPool* pool, bool accumulate) {
    if (n_exp == 0) {
        if (!accumulate) std::memset(y_out, 0, size_t(hidden) * sizeof(float));
        return;
    }
    const size_t g_row = row_nbytes(gate_type, hidden);
    const size_t u_row = row_nbytes(up_type, hidden);
    const size_t d_row = row_nbytes(down_type, ff);
    const size_t g_exp = g_row * ff;
    const size_t u_exp = u_row * ff;
    const size_t d_exp = d_row * hidden;
    const auto* g_base = static_cast<const uint8_t*>(gate_exps);
    const auto* u_base = static_cast<const uint8_t*>(up_exps);
    const auto* d_base = static_cast<const uint8_t*>(down_exps);

#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (((hidden & 255u) == 0) && ((ff & 255u) == 0) && hidden > 0 && ff > 0) {
        const uint32_t h_nb = hidden >> 8;
        const uint32_t f_nb = ff >> 8;
        BlockQ8K x_q8_stack[16];  // up to hidden=4096
        std::vector<BlockQ8K> x_q8_vec;
        BlockQ8K* x_q8 = x_q8_stack;
        if (h_nb > 16) { x_q8_vec.resize(h_nb); x_q8 = x_q8_vec.data(); }
        quantize_row_q8_k(x, x_q8, hidden);

        BlockQ8K act_q8_stack[8 * 4];  // up to 8 experts * ff=1024
        std::vector<BlockQ8K> act_q8_vec;
        BlockQ8K* act_q8 = act_q8_stack;
        const uint32_t total_f_blks = n_exp * f_nb;
        if (total_f_blks > 32) { act_q8_vec.resize(total_f_blks); act_q8 = act_q8_vec.data(); }

        const bool mt = (pool && pool->size() > 1);
        const bool fuse_act_q = mt && (total_f_blks <= 64);
        std::atomic<uint32_t> blk_done[64];
        if (fuse_act_q) {
            for (uint32_t i = 0; i < total_f_blks; i++) blk_done[i].store(0, std::memory_order_relaxed);
        }

        // Phase 1: 4-row-unrolled gate + up + AVX-512 silu*up in contiguous DRAM bursts,
        // with per-256-block act_q8 quantization fused cleanly at completion of its last chunk!
        const uint32_t total_ff = n_exp * ff;
        const uint32_t gu_grain = (total_ff <= 1024u) ? 16u : 32u;
        const uint32_t chunks_per_256_m1 = (256u / gu_grain) - 1u;  // 15 for grain=16, 7 for grain=32
        auto run_gu = [&](uint32_t b, uint32_t e) {
            float g_buf[32], u_buf[32];
            uint32_t idx = b;
            while (idx < e) {
                const uint32_t ei = idx / ff;
                const uint32_t r0 = idx % ff;
                const uint32_t r_end = std::min(ff, r0 + (e - idx));
                const size_t eid = expert_ids[ei];
                const uint8_t* gp = g_base + eid * g_exp;
                const uint8_t* up = u_base + eid * u_exp;
                float* dst = act_buf + size_t(ei) * ff;
                for (uint32_t rs = r0; rs < r_end; rs += 32) {
                    const uint32_t re = std::min(r_end, rs + 32);
                    const uint32_t cnt = re - rs;
                    uint32_t k = 0;
                    for (; k + 4 <= cnt; k += 4) {
                        if (rs + k + 8 <= ff) prefetch_rows4(gp + size_t(rs + k + 4) * g_row, g_row);
                        dot4_q_q8k(gate_type, gp + size_t(rs + k) * g_row, g_row, x_q8, x, hidden, g_buf + k);
                    }
                    for (; k < cnt; k++) {
                        g_buf[k] = vec_dot_q_q8k(gate_type, gp + size_t(rs + k) * g_row, x_q8, x, hidden);
                    }
                    k = 0;
                    for (; k + 4 <= cnt; k += 4) {
                        if (rs + k + 8 <= ff) prefetch_rows4(up + size_t(rs + k + 4) * u_row, u_row);
                        dot4_q_q8k(up_type, up + size_t(rs + k) * u_row, u_row, x_q8, x, hidden, u_buf + k);
                    }
                    for (; k < cnt; k++) {
                        u_buf[k] = vec_dot_q_q8k(up_type, up + size_t(rs + k) * u_row, x_q8, x, hidden);
                    }
                    silu_mul_avx512(g_buf, u_buf, dst + rs, cnt);

                    if (fuse_act_q && (rs & (gu_grain - 1u)) == 0 && cnt == gu_grain) {
                        const uint32_t bi = ei * f_nb + (rs >> 8);
                        if (blk_done[bi].fetch_add(1, std::memory_order_acq_rel) == chunks_per_256_m1) {
                            quantize_one_block_q8_k(dst + (rs & ~255u), act_q8 + bi);
                        }
                    }
                }
                idx += (r_end - r0);
            }
        };
        if (mt) pool->parallel_for_dynamic(total_ff, gu_grain, run_gu);
        else run_gu(0, total_ff);

        if (!fuse_act_q) {
            if (mt && n_exp >= 4) {
                pool->parallel_range(n_exp, [&](uint32_t b0, uint32_t b1) {
                    for (uint32_t ei = b0; ei < b1; ei++) {
                        quantize_row_q8_k(act_buf + size_t(ei) * ff, act_q8 + size_t(ei) * f_nb, ff);
                    }
                });
            } else {
                for (uint32_t ei = 0; ei < n_exp; ei++) {
                    quantize_row_q8_k(act_buf + size_t(ei) * ff, act_q8 + size_t(ei) * f_nb, ff);
                }
            }
        }

        // Phase 2: DRAM-sequential 4-row-unrolled down projection with dynamic work-stealing.
        // Grain=32 gives 64 chunks for hidden=2048 (tight tail balance on 8/12/16 threads).
        auto run_down = [&](uint32_t b, uint32_t e) {
            if (!accumulate) std::memset(y_out + b, 0, size_t(e - b) * sizeof(float));
            for (uint32_t ei = 0; ei < n_exp; ei++) {
                const size_t eid = expert_ids[ei];
                const float w = weights[ei];
                const uint8_t* dp = d_base + eid * d_exp;
                const BlockQ8K* aq = act_q8 + size_t(ei) * f_nb;
                const float* af = act_buf + size_t(ei) * ff;
                if (down_type == GGML_Q4_K && ff == 512) {
                    down_q4k_ff512_rows(dp, d_row, aq, w, y_out, b, e);
                } else {
                    const __m128 vw = _mm_set1_ps(w);
                    uint32_t r = b;
                    for (; r + 4 <= e; r += 4) {
                        if (r + 8 <= e) prefetch_rows4(dp + size_t(r + 4) * d_row, d_row);
                        float dv[4];
                        dot4_q_q8k(down_type, dp + size_t(r) * d_row, d_row, aq, af, ff, dv);
                        _mm_storeu_ps(y_out + r,
                                      _mm_fmadd_ps(vw, _mm_loadu_ps(dv), _mm_loadu_ps(y_out + r)));
                    }
                    for (; r < e; r++) {
                        y_out[r] += w * vec_dot_q_q8k(down_type, dp + size_t(r) * d_row, aq, af, ff);
                    }
                }
            }
        };
        if (mt) pool->parallel_for_dynamic(hidden, 32, run_down);
        else run_down(0, hidden);
        return;
    }
#endif
    // Fallback (non-AVX512 or non-multiple-of-256 hidden/ff):
    const uint32_t total_ff = n_exp * ff;
    const uint32_t gu_grain_fb = (total_ff <= 1024u) ? 16u : 32u;
    auto run_gu = [&](uint32_t b, uint32_t e) {
        for (uint32_t idx = b; idx < e; idx++) {
            const uint32_t ei = idx / ff;
            const uint32_t r = idx % ff;
            const size_t eid = expert_ids[ei];
            const float g = vec_dot_q(gate_type, g_base + eid * g_exp + size_t(r) * g_row, x, hidden);
            const float u = vec_dot_q(up_type, u_base + eid * u_exp + size_t(r) * u_row, x, hidden);
            act_buf[idx] = silu(g) * u;
        }
    };
    if (pool && pool->size() > 1) pool->parallel_for_dynamic(total_ff, gu_grain_fb, run_gu);
    else run_gu(0, total_ff);

    auto run_down = [&](uint32_t b, uint32_t e) {
        for (uint32_t r = b; r < e; r++) {
            float acc = accumulate ? y_out[r] : 0.0f;
            for (uint32_t ei = 0; ei < n_exp; ei++) {
                const size_t eid = expert_ids[ei];
                const float v = vec_dot_q(down_type, d_base + eid * d_exp + size_t(r) * d_row,
                                          act_buf + size_t(ei) * ff, ff);
                acc += weights[ei] * v;
            }
            y_out[r] = acc;
        }
    };
    if (pool && pool->size() > 1) pool->parallel_for_dynamic(hidden, 32, run_down);
    else run_down(0, hidden);
}


}  // namespace f8
