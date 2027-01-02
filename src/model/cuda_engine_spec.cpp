#include "model/cuda_engine_impl.hpp"

namespace f8 {

void Qwen4CudaEngine::Impl::note_shortlist_token(int32_t tok_id) {
    if (mtp_shortlist_prefix == 0u || mtp_shortlist_prefix >= m.cfg.vocab) return;
    if (tok_id < 0) return;
    const uint32_t u = uint32_t(tok_id);
    if (u < mtp_shortlist_prefix || u >= m.cfg.vocab) return;
    if (shortlist_seen[u] || shortlist_extra_cnt >= kMaxShortlistExtra) return;
    shortlist_seen[u] = 1u;
    h_shortlist_extra[shortlist_extra_cnt++] = u;
    shortlist_dirty = true;
}


void Qwen4CudaEngine::Impl::reset_shortlist_extras() {
    for (uint32_t i = 0; i < shortlist_extra_cnt; i++) {
        shortlist_seen[h_shortlist_extra[i]] = 0u;
    }
    shortlist_extra_cnt = 0u;
    if (m.tokenizer.eos_id >= 0) note_shortlist_token(m.tokenizer.eos_id);
    for (uint32_t tid = 248044u; tid <= 248075u && tid < m.cfg.vocab; tid++) {
        note_shortlist_token(int32_t(tid));
    }
    shortlist_dirty = true;
}


void Qwen4CudaEngine::Impl::rebuild_shortlist_from_history() {
    reset_shortlist_extras();
    for (int32_t tok : token_history) note_shortlist_token(tok);
}


void Qwen4CudaEngine::Impl::sync_shortlist_to_gpu() {
    if (!shortlist_dirty) return;
    *h_shortlist_n_extra = shortlist_extra_cnt;
    if (shortlist_extra_cnt > 0u) {
        CUDA_OK(cudaMemcpyAsync(d_shortlist_extra, h_shortlist_extra,
                                size_t(shortlist_extra_cnt) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream));
    }
    CUDA_OK(cudaMemcpyAsync(d_shortlist_n_extra, h_shortlist_n_extra,
                            sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    shortlist_dirty = false;
}


void Qwen4CudaEngine::Impl::ngram_reset() {
    std::fill(ngram4_tbl.begin(), ngram4_tbl.end(), NgramSlot{});
    std::fill(ngram3_tbl.begin(), ngram3_tbl.end(), NgramSlot{});
    ngram_indexed = 0u;
    suffix_3g_cooldown = 0u;
}


void Qwen4CudaEngine::Impl::ngram_sync_history() {
    const uint32_t n = uint32_t(token_history.size());
    if (n < ngram_indexed) ngram_indexed = n;
    const int32_t* th = token_history.data();
    while (ngram_indexed < n) {
        const uint32_t p = ngram_indexed;
        if (p >= 3u) {
            NgramSlot& s = ngram3_tbl[ngram_hash(&th[p - 3u], 3u)];
            if (s.p0 != p) s = {p, s.p0};
        }
        if (p >= 4u) {
            NgramSlot& s = ngram4_tbl[ngram_hash(&th[p - 4u], 4u)];
            if (s.p0 != p) s = {p, s.p0};
        }
        ngram_indexed++;
    }
}


uint32_t Qwen4CudaEngine::Impl::try_suffix_draft(int32_t cur_tok, uint32_t max_depth,
                          int32_t d[8], bool& from_3g) {
    ngram_sync_history();
    const uint32_t n = uint32_t(token_history.size());
    if (n < 4u || max_depth < 2u) return 0u;
    const int32_t* th = token_history.data();

    // Try 4-gram match first (highest precision)
    const int32_t q4[4] = {th[n - 3u], th[n - 2u], th[n - 1u], cur_tok};
    const NgramSlot s4 = ngram4_tbl[ngram_hash(q4, 4u)];
    const uint32_t cands4[2] = {s4.p0, s4.p1};
    for (uint32_t p : cands4) {
        if (p != 0xFFFFFFFFu && p >= 4u && p + 2u <= n &&
            th[p - 4u] == q4[0] && th[p - 3u] == q4[1] &&
            th[p - 2u] == q4[2] && th[p - 1u] == q4[3]) {
            const uint32_t depth = std::min<uint32_t>(max_depth, n - p);
            d[0] = cur_tok;
            for (uint32_t s = 0; s < depth; s++) d[1u + s] = th[p + s];
            from_3g = false;
            return depth;
        }
    }

    // Fall back to 3-gram match when not in cooldown
    if (suffix_3g_cooldown == 0u) {
        const int32_t q3[3] = {th[n - 2u], th[n - 1u], cur_tok};
        const NgramSlot s3 = ngram3_tbl[ngram_hash(q3, 3u)];
        const uint32_t cands3[2] = {s3.p0, s3.p1};
        for (uint32_t p : cands3) {
            if (p != 0xFFFFFFFFu && p >= 3u && p + 2u <= n &&
                th[p - 3u] == q3[0] && th[p - 2u] == q3[1] && th[p - 1u] == q3[2]) {
                const uint32_t depth = std::min<uint32_t>(std::min<uint32_t>(max_depth, 3u), n - p);
                d[0] = cur_tok;
                for (uint32_t s = 0; s < depth; s++) d[1u + s] = th[p + s];
                from_3g = true;
                return depth;
            }
        }
    }
    return 0u;
}


void Qwen4CudaEngine::Impl::rollback_to_snap(uint32_t snap_idx, uint32_t target_pos) {
    const ModelConfig& cfg = m.cfg;
    const uint32_t conv_dim = cfg.conv_dim();
    const uint32_t H_k = cfg.linear.n_k_heads;
    const uint32_t H_v = cfg.linear.n_v_heads;
    const uint32_t K_lin = cfg.linear.head_dim;
    const size_t n_lin = d_gdn_S.size();
    const size_t tail_floats = size_t(cfg.sparse.indexer_compress) *
                               cfg.sparse.indexer_head_dim;
    const size_t tail_bytes = tail_floats * sizeof(float);
    auto emit_rb = [&] {
        for (size_t i = 0; i < n_lin; i++) {
            if (snap_idx == 0) {
                CUDA_OK(cudaMemcpyAsync(d_gdn_S[i], d_gdn_S_snap0[i],
                                        gdn_S_floats * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
            } else {
                const auto& db = d_blocks[lin_to_block[i]];
                cu::launch_gdn_state_replay(
                    d_gdn_S_snap0[i], d_gdn_S[i],
                    d_gdn_qkv_save[i], d_gdn_ba_save[i],
                    db.ssm_dt_bias, db.ssm_a,
                    conv_dim, H_k, H_v, K_lin, snap_idx, cfg.rms_eps, stream);
            }
            CUDA_OK(cudaMemcpyAsync(d_gdn_conv[i],
                                    d_gdn_conv_snaps[i] + size_t(snap_idx) * gdn_conv_floats,
                                    gdn_conv_floats * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
        }
        if (d_ple_conv && d_ple_conv_snap[snap_idx]) {
            CUDA_OK(cudaMemcpyAsync(d_ple_conv, d_ple_conv_snap[snap_idx],
                                    ple_conv_floats * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
        }
        for (uint32_t sp = 0; sp < n_sparse; sp++) {
            CUDA_OK(cudaMemcpyAsync(d_idx_raw_tail[sp],
                                    d_idx_tail_snaps[sp] + size_t(snap_idx) * tail_floats,
                                    tail_bytes, cudaMemcpyDeviceToDevice, stream));
        }
    };
    if (snap_idx < kSpecGraphSlots) launch_or_capture(g_rollback[snap_idx], emit_rb);
    else emit_rb();

    if (d_ple_conv && d_ple_conv_snap[snap_idx]) {
        for (int k = 0; k < 4; k++) ple_prev[k] = ple_prev_snap[snap_idx][k];
    }
    pos = target_pos;
    if (token_history.size() > target_pos) token_history.resize(target_pos);
    const uint32_t max_k_pools = cfg.sparse.indexer_top_k / cfg.sparse.indexer_compress;
    if (kv_direct_mirrored && target_pos <= gpu_kv_cap &&
        (target_pos / cfg.sparse.indexer_compress) <= max_k_pools) {
        restore_direct_kv_from_ram(target_pos);
    }
}


int32_t Qwen4CudaEngine::Impl::step_mtp_token(int32_t tok_id, const float* d_h_in, int32_t rope_pos,
                       uint32_t kv_slot, uint32_t kv_n_sel,
                       float* d_h_out, bool compute_logits) {
    const ModelConfig& cfg = m.cfg;
    const auto& mb = m.blocks[cfg.n_layers];
    const auto& db = d_mtp_block;
    const uint32_t hidden = cfg.hidden;
    const uint32_t hc_cnt = cfg.hc.count;
    const uint32_t hc_dim = cfg.hc_dim();
    const uint32_t H_q = cfg.sparse.n_heads;
    const uint32_t H_kv = cfg.sparse.n_kv_heads;
    const uint32_t D_sp = cfg.sparse.head_dim;
    const uint32_t kv_dim = H_kv * D_sp;

    const bool fast_mtp_kv_push = (!compute_logits && !d_h_out && d_h_in == d_mtp_h_cur &&
                                   D_sp == 256u && H_q == H_kv * 8u);
    if (fast_mtp_kv_push) {
        dequant_tok_to_h_emb(tok_id);
        h_mtp_meta[0] = uint32_t(tok_id);
        h_mtp_meta[1] = uint32_t(rope_pos);
        h_mtp_meta[2] = kv_slot;
        h_mtp_meta[3] = kv_n_sel;
        CUDA_OK(cudaMemcpyAsync(d_mtp_meta, h_mtp_meta, 4 * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream));
        launch_or_capture(g_mtp_kv_push, [&] {
            CUDA_OK(cudaMemcpyAsync(d_emb, h_emb, hidden * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
            cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_mtp_h_cur, d_mtp_hnorm,
                                   d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
            gemm_dt(d_mtp_eh_proj, d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt);
            run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
            const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
            if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
            }
            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
            cu::launch_qsa_qk_norm_rope_batch(
                d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                0, 1u, cfg.rms_eps, stream, d_mtp_meta + 1);
            cu::launch_quantize_q8_0_kv_direct_dp(
                d_sp_k, d_sp_v, d_mtp_k_q8, d_mtp_v_q8,
                d_mtp_meta + 2, kv_dim, uint32_t(mtp_kv_row_bytes), 1u, stream);
        });
        CUDA_OK(cudaEventRecord(emb_ev, stream));
        emb_copy_pending = true;
        return -1;
    }

    const bool use_shortlist = (d_output_weight.soa_ql != nullptr) &&
                               (mtp_shortlist_prefix > 0u) &&
                               (mtp_shortlist_prefix + kMaxShortlistExtra <= cfg.vocab);
    const bool fast_mtp_graph = compute_logits &&
                                (d_h_in == d_last_h_trunk || d_h_in == d_mtp_h_cur) &&
                                D_sp == 256u && H_q == H_kv * 8u;
    if (all_vram_mtp && fast_mtp_graph && (d_h_out == nullptr || d_h_out == d_mtp_h_cur)) {
        // 1 SINGLE CUDA GRAPH for all of blk.40 (embedding -> attention -> router -> shexp -> grouped_dp -> shortlist LM head -> argmax D2H)!
        dequant_tok_to_h_emb(tok_id);
        h_mtp_meta[0] = uint32_t(tok_id);
        h_mtp_meta[1] = uint32_t(rope_pos);
        h_mtp_meta[2] = kv_slot;
        h_mtp_meta[3] = kv_n_sel;
        CUDA_OK(cudaMemcpyAsync(d_mtp_meta, h_mtp_meta, 4 * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        if (use_shortlist) sync_shortlist_to_gpu();
        const int gidx = (d_h_in == d_last_h_trunk) ? 0 : 1;
        const int hi = (d_h_out != nullptr) ? 1 : 0;
        const void* d_x_preq = (hidden <= 8192u && (hidden & 31u) == 0u) ? d_cur_q8_1 : nullptr;
        launch_or_capture(g_mtp_allvram[gidx][hi], [&] {
            CUDA_OK(cudaMemcpyAsync(d_emb, h_emb, hidden * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
            cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_h_in, d_mtp_hnorm,
                                   d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
            gemm_dt(d_mtp_eh_proj, d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt);
            run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
            const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
            if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
            }
            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
            cu::launch_qsa_qk_norm_rope_batch(
                d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                0, 1u, cfg.rms_eps, stream, d_mtp_meta + 1);
            cu::launch_quantize_q8_0_kv_direct_dp(
                d_sp_k, d_sp_v, d_mtp_k_q8, d_mtp_v_q8,
                d_mtp_meta + 2, kv_dim, uint32_t(mtp_kv_row_bytes), 1u, stream);
            cu::launch_qsa_attn_q8_dp(
                d_sp_q, d_sp_gate, d_mtp_k_q8, d_mtp_v_q8,
                d_sp_att, d_mtp_meta + 3, H_q, H_kv, D_sp, stream);
            gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
            cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
            run_hc_mix(db.hc_ffn, d_mtp_res_hc, d_cur, d_inject);
            gemv_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden);
            cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                 cfg.moe.n_experts, cfg.moe.n_active,
                                 cfg.moe.norm_topk, stream);
            emit_shexp_ops(db, 1u);
            cu::launch_moe_gpu_hits_grouped_dp(
                mtp_moe_cache.d_pool, d_top_idx, d_top_w,
                1u, cfg.moe.n_active, db.exp_total_bytes,
                mb.ffn_gate_exps.type, db.exp_gate_bytes,
                mb.ffn_up_exps.type, db.exp_up_bytes,
                mb.ffn_down_exps.type,
                d_cur, d_moe_act, d_sub_out,
                hidden, cfg.moe.expert_ff, stream, d_x_preq);
            cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
            if (hi) {
                CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur, d_mtp_res_hc, size_t(hc_dim) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
            }
            run_hc_mix(d_mtp_hc_head, d_mtp_res_hc, d_cur, nullptr);
            if (use_shortlist) {
                cu::launch_gemm_q6_k_soa_shortlist(
                    d_output_weight.soa_ql, d_output_weight.soa_qh,
                    d_output_weight.soa_q6_sc, d_output_weight.soa_q6_d,
                    d_cur, d_logits, mtp_shortlist_prefix,
                    d_shortlist_extra, d_shortlist_n_extra, kMaxShortlistExtra,
                    hidden, stream);
                cu::launch_argmax_with_margin_shortlist(
                    d_logits, mtp_shortlist_prefix,
                    d_shortlist_extra, d_shortlist_n_extra, kMaxShortlistExtra,
                    d_argmax_id, d_argmax_margin, stream);
            } else {
                gemv_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden);
                cu::launch_argmax_with_margin(d_logits, d_argmax_id, d_argmax_margin, cfg.vocab, stream);
            }
            CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(h_argmax_margin, d_argmax_margin, sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
        });
        CUDA_OK(cudaStreamSynchronize(stream));
        emb_copy_pending = false;
        last_mtp_margin = *h_argmax_margin;
        return *h_argmax_id;
    }
    if (fast_mtp_graph) {
        // 1 single Mega-Graph from pinned h_emb ALL the way through attention + MoE router + 3x D2H!
        dequant_tok_to_h_emb(tok_id);
        h_mtp_meta[0] = uint32_t(tok_id);
        h_mtp_meta[1] = uint32_t(rope_pos);
        h_mtp_meta[2] = kv_slot;
        h_mtp_meta[3] = kv_n_sel;
        CUDA_OK(cudaMemcpyAsync(d_mtp_meta, h_mtp_meta, 4 * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        const int gidx = (d_h_in == d_last_h_trunk) ? 0 : 1;
        launch_or_capture(g_mtp_full_pre[gidx], [&] {
            CUDA_OK(cudaMemcpyAsync(d_emb, h_emb, hidden * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
            cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_h_in, d_mtp_hnorm,
                                   d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
            gemm_dt(d_mtp_eh_proj, d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt);
            run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
            const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
            if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
            }
            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
            cu::launch_qsa_qk_norm_rope_batch(
                d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                0, 1u, cfg.rms_eps, stream, d_mtp_meta + 1);
            cu::launch_quantize_q8_0_kv_direct_dp(
                d_sp_k, d_sp_v, d_mtp_k_q8, d_mtp_v_q8,
                d_mtp_meta + 2, kv_dim, uint32_t(mtp_kv_row_bytes), 1u, stream);
            cu::launch_qsa_attn_q8_dp(
                d_sp_q, d_sp_gate, d_mtp_k_q8, d_mtp_v_q8,
                d_sp_att, d_mtp_meta + 3, H_q, H_kv, D_sp, stream);
            gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
            cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
            run_hc_mix(db.hc_ffn, d_mtp_res_hc, d_cur, d_inject);
            gemv_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden);
            cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                 cfg.moe.n_experts, cfg.moe.n_active,
                                 cfg.moe.norm_topk, stream);
            CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
            if (fuse_shexp_graph) {
                CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                emit_shexp_ops(db, 1u);
            }
        });
        if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
    } else {
        // KV-warm or non-standard head_dim fallback path
        dequant_tok_to_h_emb(tok_id);
        CUDA_OK(cudaMemcpyAsync(d_emb, h_emb, hidden * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaEventRecord(emb_ev, stream));
        emb_copy_pending = true;
        if (d_h_in == d_last_h_trunk || d_h_in == d_mtp_h_cur) {
            const int gidx = (d_h_in == d_last_h_trunk) ? 0 : 1;
            launch_or_capture(g_mtp_pre[gidx], [&] {
                cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_h_in, d_mtp_hnorm,
                                       d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
                gemm_dt(d_mtp_eh_proj, d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt);
                run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
                const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                    cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                }
                gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
            });
        } else {
            cu::launch_mtp_eh_prep(d_emb, d_mtp_enorm, d_h_in, d_mtp_hnorm,
                                   d_mtp_eh_in, hc_cnt, hidden, cfg.rms_eps, stream);
            gemm_dt(d_mtp_eh_proj, d_mtp_eh_in, d_mtp_res_hc, hidden, 2 * hidden, hc_cnt);
            launch_or_capture(g_mtp_attn_qkv, [&] {
                run_hc_mix(db.hc_attn, d_mtp_res_hc, d_cur, d_inject);
                const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                    cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                }
                gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
            });
        }
        cu::launch_qsa_qk_norm_rope(
            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
            rope_pos, cfg.rms_eps, stream);
        cu::launch_quantize_q8_0(d_sp_k, d_mtp_k_q8 + size_t(kv_slot) * mtp_kv_row_bytes, kv_dim, stream);
        cu::launch_quantize_q8_0(d_sp_v, d_mtp_v_q8 + size_t(kv_slot) * mtp_kv_row_bytes, kv_dim, stream);
        if (!compute_logits && !d_h_out) return -1;

        cu::launch_qsa_attn_q8(d_sp_q, d_sp_gate, d_mtp_k_q8, d_mtp_v_q8,
                               d_sp_att, kv_n_sel, H_q, H_kv, D_sp, stream);

        launch_or_capture(g_mtp_ffn_pre, [&] {
            gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
            cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
            run_hc_mix(db.hc_ffn, d_mtp_res_hc, d_cur, d_inject);
            gemv_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden);
            cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                                 cfg.moe.n_experts, cfg.moe.n_active,
                                 cfg.moe.norm_topk, stream);
            CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, cfg.moe.n_active * sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, cfg.moe.n_active * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, hidden * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
            if (fuse_shexp_graph) {
                CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                emit_shexp_ops(db, 1u);
            }
        });
        if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
    }

    if (!fuse_shexp_graph) {
        launch_or_capture(g_mtp_shexp, [&] { emit_shexp_ops(db, 1u); });
    }

    CUDA_OK(cudaEventSynchronize(router_ev));
    emb_copy_pending = false;
    auto& mc = mtp_moe_cache;
    cu::GpuHitBatch gpu_batch;
    uint32_t cpu_ids[kMaxActiveExperts];
    float cpu_w[kMaxActiveExperts];
    uint32_t n_cpu = 0;
    uint8_t slot_hit_now[256] = {};
    for (uint32_t i = 0; i < cfg.moe.n_active; i++) {
        const uint32_t eid = h_top_idx[i];
        const float w = h_top_w[i];
        if (mc.n_slots > 0) mc.freq[eid]++;
        int32_t slot = mc.n_slots > 0 ? mc.expert_to_slot[eid] : -1;
        if (slot >= 0) {
            if (uint32_t(slot) < 256u) slot_hit_now[slot] = 1u;
            gpu_batch.slot_off[gpu_batch.n_hits] = size_t(slot) * db.exp_total_bytes;
            gpu_batch.weight[gpu_batch.n_hits] = w;
            gpu_batch.n_hits++;
        } else {
            cpu_ids[n_cpu] = eid;
            cpu_w[n_cpu] = w;
            n_cpu++;
        }
    }
    if (gpu_batch.n_hits > 0) {
        if (layer_prom_pending[cfg.n_layers]) {
            CUDA_OK(cudaStreamWaitEvent(stream, layer_prom_ev[cfg.n_layers], 0));
            layer_prom_pending[cfg.n_layers] = false;
        }
        const void* d_x_preq = (hidden <= 8192u && (hidden & 31u) == 0u) ? d_cur_q8_1 : nullptr;
        cu::launch_moe_gpu_hits_fused(
            mc.d_pool, gpu_batch,
            mb.ffn_gate_exps.type, db.exp_gate_bytes,
            mb.ffn_up_exps.type, db.exp_up_bytes,
            mb.ffn_down_exps.type,
            d_cur, d_moe_act, d_sub_out,
            hidden, cfg.moe.expert_ff, stream, d_x_preq);
    }
    if (n_cpu > 0) (void)cudaStreamQuery(stream);
    if (n_cpu > 0) {
        moe_cpu_experts_fused(cpu_ids, cpu_w, n_cpu,
                              mb.ffn_gate_exps.data, mb.ffn_gate_exps.type,
                              mb.ffn_up_exps.data, mb.ffn_up_exps.type,
                              mb.ffn_down_exps.data, mb.ffn_down_exps.type,
                              h_cur, h_cpu_y, hidden, cfg.moe.expert_ff,
                              cpu_moe_act.data(), &pool, false);
    }

    const bool graph_tail = compute_logits && (d_h_out == nullptr || d_h_out == d_mtp_h_cur);
    if (graph_tail) {
        if (use_shortlist) sync_shortlist_to_gpu();
        const int ci = (n_cpu > 0) ? 1 : 0;
        const int hi = (d_h_out != nullptr) ? 1 : 0;
        launch_or_capture(g_mtp_tail[ci][hi], [&] {
            if (ci) {
                CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
                cu::launch_hc_combine_add(d_mtp_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
            } else {
                cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
            }
            if (hi) {
                CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur, d_mtp_res_hc, size_t(hc_dim) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
            }
            run_hc_mix(d_mtp_hc_head, d_mtp_res_hc, d_cur, nullptr);
            if (use_shortlist) {
                cu::launch_gemm_q6_k_soa_shortlist(
                    d_output_weight.soa_ql, d_output_weight.soa_qh,
                    d_output_weight.soa_q6_sc, d_output_weight.soa_q6_d,
                    d_cur, d_logits, mtp_shortlist_prefix,
                    d_shortlist_extra, d_shortlist_n_extra, kMaxShortlistExtra,
                    hidden, stream);
                cu::launch_argmax_with_margin_shortlist(
                    d_logits, mtp_shortlist_prefix,
                    d_shortlist_extra, d_shortlist_n_extra, kMaxShortlistExtra,
                    d_argmax_id, d_argmax_margin, stream);
            } else {
                gemv_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden);
                cu::launch_argmax_with_margin(d_logits, d_argmax_id, d_argmax_margin, cfg.vocab, stream);
            }
            CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(h_argmax_margin, d_argmax_margin, sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
        });
    } else {
        if (n_cpu > 0) {
            CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
            cu::launch_hc_combine_add(d_mtp_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
        } else {
            cu::launch_hc_combine(d_mtp_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
        }
        if (d_h_out) {
            CUDA_OK(cudaMemcpyAsync(d_h_out, d_mtp_res_hc, size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
        }
    }

    // Deferred async copy_stream warming of blk.40 slots overlapped with MTP lm_head!
    if (n_cpu > 0 && ecfg.enable_dynamic_cache && mc.n_slots > 0) {
        uint32_t prom_lim = (mc.next_free_slot < mc.n_slots) ? 8u : 1u;
        uint32_t promoted = 0;
        for (uint32_t ci = 0; ci < n_cpu && promoted < prom_lim; ci++) {
            uint32_t eid = cpu_ids[ci];
            if (mc.next_free_slot < mc.n_slots) {
                const uint32_t sl = mc.next_free_slot++;
                if (sl < 256u) slot_hit_now[sl] = 1u;
                defer_promote_expert(0u, eid, sl, true);
                promoted++;
            } else if (mc.freq[eid] >= 2) {
                uint32_t min_f = mc.freq[eid];
                int32_t victim = -1;
                for (uint32_t sl = 0; sl < mc.n_slots; sl++) {
                    if (sl < 256u && slot_hit_now[sl]) continue;
                    int32_t ce = mc.slot_to_expert[sl];
                    if (ce >= 0 && mc.freq[ce] < min_f) {
                        min_f = mc.freq[ce];
                        victim = int32_t(sl);
                        if (min_f <= 1) break;
                    }
                }
                if (victim >= 0) {
                    if (uint32_t(victim) < 256u) slot_hit_now[victim] = 1u;
                    defer_promote_expert(0u, eid, uint32_t(victim), true);
                    promoted++;
                }
            }
        }
    }
    if (!compute_logits) {
        flush_pending_promotes();
        return -1;
    }
    if (!graph_tail) {
        if (use_shortlist) sync_shortlist_to_gpu();
        launch_or_capture(g_mtp_head, [&] {
            run_hc_mix(d_mtp_hc_head, d_mtp_res_hc, d_cur, nullptr);
            if (use_shortlist) {
                cu::launch_gemm_q6_k_soa_shortlist(
                    d_output_weight.soa_ql, d_output_weight.soa_qh,
                    d_output_weight.soa_q6_sc, d_output_weight.soa_q6_d,
                    d_cur, d_logits, mtp_shortlist_prefix,
                    d_shortlist_extra, d_shortlist_n_extra, kMaxShortlistExtra,
                    hidden, stream);
                cu::launch_argmax_with_margin_shortlist(
                    d_logits, mtp_shortlist_prefix,
                    d_shortlist_extra, d_shortlist_n_extra, kMaxShortlistExtra,
                    d_argmax_id, d_argmax_margin, stream);
            } else {
                gemv_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden);
                cu::launch_argmax_with_margin(d_logits, d_argmax_id, d_argmax_margin, cfg.vocab, stream);
            }
            CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(h_argmax_margin, d_argmax_margin, sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
        });
    }
    flush_pending_promotes();
    CUDA_OK(cudaStreamSynchronize(stream));
    emb_copy_pending = false;
    last_mtp_margin = *h_argmax_margin;
    return *h_argmax_id;
}


uint32_t Qwen4CudaEngine::Impl::draft_mtp_tokens(int32_t token_id, uint32_t start_pos, uint32_t max_emit,
                          int32_t d[8]) {
    d[0] = token_id;
    for (uint32_t i = 1u; i < 8u; i++) d[i] = 0;
    const int32_t mtp_pos0 = int32_t(start_pos) - 1;
    const uint32_t max_d = std::min<uint32_t>(
        std::min<uint32_t>(ecfg.mtp_draft_steps, kMaxSpecDepth), max_emit - 1u);
    if (max_d == 0u) return 0u;
    if (adaptive_mtp && max_d >= 2u) {
        uint32_t drafted = 0u;
        float min_m = 1e9f;
        for (uint32_t s = 0u; s < max_d; s++) {
            const uint32_t kv_pos = mtp_kv_count + s;
            const bool can_more = (s + 1u < max_d) && (pos + (s + 2u) + 2u < ecfg.max_ctx);
            d[s + 1u] = step_mtp_token(
                d[s], (s == 0u) ? d_last_h_trunk : d_mtp_h_cur,
                mtp_pos0 + int32_t(s),
                kv_pos % kMtpKvCap, std::min<uint32_t>(kv_pos + 1u, kMtpKvCap),
                can_more ? d_mtp_h_cur : nullptr, true);
            drafted = s + 1u;
            const float m = last_mtp_margin;
            if (m < min_m) min_m = m;
            if (!can_more) break;
            if (s == 0u && min_m < 0.75f) break;
            if (s == 1u && min_m < 2.80f) break;
            if (s == 2u && min_m < 3.50f) break;
            if (s == 3u && min_m < 4.50f) break;
            if (s >= 4u && min_m < 5.50f) break;
        }
        return drafted;
    }
    for (uint32_t s = 0u; s < max_d; s++) {
        const uint32_t kv_pos = mtp_kv_count + s;
        const uint32_t kv_slot = kv_pos % kMtpKvCap;
        const uint32_t kv_nsel = std::min<uint32_t>(kv_pos + 1u, kMtpKvCap);
        d[s + 1u] = step_mtp_token(d[s], (s == 0u) ? d_last_h_trunk : d_mtp_h_cur,
                                   mtp_pos0 + int32_t(s), kv_slot, kv_nsel,
                                   (s + 1u < max_d) ? d_mtp_h_cur : nullptr, true);
    }
    return max_d;
}


std::vector<int32_t> Qwen4CudaEngine::Impl::step_speculative_greedy(int32_t token_id, uint32_t max_emit) {
    if (!mtp_ready || ecfg.mtp_draft_steps == 0 || max_emit <= 1 ||
        pos == 0 || pos + 9u >= ecfg.max_ctx) {
        return {step_token(token_id, true, nullptr)};
    }

    const uint32_t start_pos = pos;
    const uint32_t hc_dim = m.cfg.hc_dim();

    // 1. Try O(1) Suffix/N-gram draft (<0.01ms) before falling back to FR-Spec blk.40 MTP!
    Timer t_sp_d;
    int32_t d[8] = {};
    uint32_t depth = 0u;
    bool used_suffix = false;
    bool from_3g = false;
    if (use_suffix_draft && max_emit >= 3u && pos + 9u < ecfg.max_ctx) {
        depth = try_suffix_draft(token_id, std::min<uint32_t>(kMaxSpecDepth, max_emit - 1u), d, from_3g);
        if (depth >= 2u) {
            used_suffix = true;
            // Keep blk.40 KV aligned before step_batch overwrites d_last_h_trunk[0]
            const uint32_t kv_slot0 = mtp_kv_count % kMtpKvCap;
            const uint32_t kv_nsel0 = std::min<uint32_t>(mtp_kv_count + 1u, kMtpKvCap);
            CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur, d_last_h_trunk,
                                    size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
            step_mtp_token(d[0], d_mtp_h_cur, int32_t(start_pos) - 1,
                           kv_slot0, kv_nsel0, nullptr, false);
            mtp_kv_count++;
        }
    }
    if (!used_suffix) {
        depth = draft_mtp_tokens(token_id, start_pos, max_emit, d);
    }
    const uint32_t B = depth + 1;
    double d_ms = t_sp_d.ms();

    // 2. Verify all B = depth+1 tokens in ONE batched trunk pass!
    Timer t_sp_v;
    int32_t pred[8] = {};
    step_batch(d, B, true, false, pred, nullptr, true);
    double v_ms = t_sp_v.ms();

    // 3. Exact lossless greedy verification (works for depth = 1..7!)
    std::vector<int32_t> out;
    out.reserve(B);
    out.push_back(pred[0]);
    uint32_t n_keep = 1;
    st.mtp_drafted += depth;

    for (uint32_t s = 0; s < depth; s++) {
        if (pred[s] == d[s + 1]) {
            st.mtp_accepted++;
            n_keep = s + 2;
            out.push_back(pred[s + 1]);
        } else {
            break;
        }
    }

    // 4. Roll back rejected tail states on GPU (copy snap0 or 1..2-step state replay!)
    Timer t_sp_rb;
    if (n_keep < B) {
        rollback_to_snap(n_keep - 1, start_pos + n_keep);
    }

    // Keep MTP KV count aligned with accepted tokens!
    if (used_suffix) {
        for (uint32_t s = 1u; s < n_keep; s++) {
            const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
            const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1u, kMtpKvCap);
            CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur,
                                    d_last_h_trunk + size_t(s - 1u) * hc_dim,
                                    size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
            step_mtp_token(d[s], d_mtp_h_cur, int32_t(start_pos + s - 1u),
                           kv_slot, kv_nsel, nullptr, false);
            mtp_kv_count++;
        }
        if (from_3g && n_keep == 1u) suffix_3g_cooldown = 2u;
        else if (suffix_3g_cooldown > 0u) suffix_3g_cooldown--;
    } else {
        if (n_keep < B) {
            mtp_kv_count += n_keep;
        } else {
            mtp_kv_count += depth;
            const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
            const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1, kMtpKvCap);
            // Push (d[depth], h_trunk[depth-1]) via graphed g_mtp_kv_push (1 launch!)
            CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur,
                                    d_last_h_trunk + size_t(depth - 1) * hc_dim,
                                    size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
            step_mtp_token(d[depth], d_mtp_h_cur,
                           int32_t(start_pos + depth - 1), kv_slot, kv_nsel, nullptr, false);
            mtp_kv_count += 1;
        }
        if (suffix_3g_cooldown > 0u) suffix_3g_cooldown--;
    }

    // Keep last accepted trunk residual in d_last_h_trunk[0] for next draft!
    if (n_keep > 1) {
        CUDA_OK(cudaMemcpyAsync(d_last_h_trunk,
                                d_last_h_trunk + size_t(n_keep - 1) * hc_dim,
                                size_t(hc_dim) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream));
    }
    if (profile_enabled) {
        sp_draft_ms += d_ms;
        sp_verify_ms += v_ms;
        sp_gpu_ms += last_spec_gpu_wait_ms;
        sp_cpu_ms += last_spec_cpu_moe_ms;
        sp_qsa_ms += last_spec_qsa_ms;
        sp_head_ms += (v_ms - last_spec_trunk_ms);
        sp_rb_ms += t_sp_rb.ms();
        sp_cycles++;
        sp_emitted += out.size();
        if (sp_cycles % 16 == 0) {
            double c = double(sp_cycles);
            double avg_u = qsa_u_pools_cnt ? double(qsa_u_pools_sum) / double(qsa_u_pools_cnt) : 0.0;
            fprintf(stderr,
                    "[MTP-%u profile/cycle over %llu cyc, %.2f tok/cyc] draft=%.1fms verify=%.1fms (gpu_wait=%.1fms cpu_moe=%.1fms qsa=%.1fms[U=%.0f] head=%.1fms) rb=%.1fms\n",
                    depth, (unsigned long long)sp_cycles, double(sp_emitted) / c,
                    sp_draft_ms / c, sp_verify_ms / c, sp_gpu_ms / c,
                    sp_cpu_ms / c, sp_qsa_ms / c, avg_u, sp_head_ms / c, sp_rb_ms / c);
        }
    }
    return out;
}


std::vector<int32_t> Qwen4CudaEngine::Impl::step_speculative_sampled(
    int32_t token_id, uint32_t max_emit,
    const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const float*)>& verify_fn) {
    const uint32_t vocab = m.cfg.vocab;
    static std::vector<float> logits_buf;
    if (logits_buf.size() < size_t(kMaxLogitsBatch) * vocab) {
        logits_buf.resize(size_t(kMaxLogitsBatch) * vocab);
    }
    if (!mtp_ready || ecfg.mtp_draft_steps == 0 || max_emit <= 1 ||
        pos == 0 || pos + 9u >= ecfg.max_ctx) {
        step_token(token_id, true, logits_buf.data());
        auto [ok, chosen] = verify_fn(0, -1, logits_buf.data());
        return {chosen};
    }

    const uint32_t depth = std::min<uint32_t>(std::min<uint32_t>(ecfg.mtp_draft_steps, kMaxSpecDepth),
                                              max_emit - 1);
    const uint32_t B = depth + 1;
    const uint32_t start_pos = pos;
    const uint32_t hc_dim = m.cfg.hc_dim();

    int32_t d[8] = {};
    d[0] = token_id;
    const int32_t mtp_pos0 = int32_t(start_pos) - 1;
    for (uint32_t s = 0; s < depth; s++) {
        const uint32_t kv_pos = mtp_kv_count + s;
        const uint32_t kv_slot = kv_pos % kMtpKvCap;
        const uint32_t kv_nsel = std::min<uint32_t>(kv_pos + 1, kMtpKvCap);
        d[s + 1] = step_mtp_token(d[s], (s == 0) ? d_last_h_trunk : d_mtp_h_cur,
                                  mtp_pos0 + int32_t(s), kv_slot, kv_nsel,
                                  (s + 1 < depth) ? d_mtp_h_cur : nullptr, true);
    }

    step_batch(d, B, true, false, nullptr, logits_buf.data(), true);

    std::vector<int32_t> out;
    out.reserve(B);
    uint32_t n_keep = 1;
    st.mtp_drafted += depth;

    for (uint32_t s = 0; s < depth; s++) {
        auto [acc, tok] = verify_fn(s, d[s + 1], logits_buf.data() + size_t(s) * vocab);
        out.push_back(tok);
        if (acc) {
            st.mtp_accepted++;
            n_keep = s + 2;
        } else {
            break;
        }
    }
    if (n_keep == B) {
        auto [acc_b, tok_b] = verify_fn(depth, -1, logits_buf.data() + size_t(depth) * vocab);
        out.push_back(tok_b);
    }

    if (n_keep < B) {
        rollback_to_snap(n_keep - 1, start_pos + n_keep);
    }

    if (n_keep < B) {
        mtp_kv_count += n_keep;
    } else {
        mtp_kv_count += depth;
        const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
        const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1, kMtpKvCap);
        CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur,
                                d_last_h_trunk + size_t(depth - 1) * hc_dim,
                                size_t(hc_dim) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream));
        step_mtp_token(d[depth], d_mtp_h_cur,
                       int32_t(start_pos + depth - 1), kv_slot, kv_nsel, nullptr, false);
        mtp_kv_count += 1;
    }

    if (n_keep > 1) {
        CUDA_OK(cudaMemcpyAsync(d_last_h_trunk,
                                d_last_h_trunk + size_t(n_keep - 1) * hc_dim,
                                size_t(hc_dim) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream));
    }
    return out;
}


std::vector<int32_t> Qwen4CudaEngine::Impl::step_speculative_topk(
    int32_t token_id, uint32_t max_emit,
    const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const int32_t*, const float*, uint32_t)>& verify_topk_fn) {
    const uint32_t vocab = m.cfg.vocab;
    if (!mtp_ready || ecfg.mtp_draft_steps == 0 || max_emit <= 1 ||
        pos == 0 || pos + 9u >= ecfg.max_ctx) {
        step_token(token_id, true, nullptr);
        cu::launch_topk64_batch(d_logits, d_topk64_vals, d_topk64_ids, vocab, 1u, stream);
        CUDA_OK(cudaMemcpyAsync(h_topk64_vals, d_topk64_vals, 64u * sizeof(float),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(h_topk64_ids, d_topk64_ids, 64u * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        auto [ok, chosen] = verify_topk_fn(0, -1, h_topk64_ids, h_topk64_vals, 64u);
        return {chosen};
    }

    const uint32_t start_pos = pos;
    const uint32_t hc_dim = m.cfg.hc_dim();

    int32_t d[8] = {};
    uint32_t depth = 0u;
    bool used_suffix = false;
    bool from_3g = false;
    if (use_suffix_draft && max_emit >= 3u && pos + 9u < ecfg.max_ctx) {
        depth = try_suffix_draft(token_id, std::min<uint32_t>(kMaxSpecDepth, max_emit - 1u), d, from_3g);
        if (depth >= 2u) {
            used_suffix = true;
            const uint32_t kv_slot0 = mtp_kv_count % kMtpKvCap;
            const uint32_t kv_nsel0 = std::min<uint32_t>(mtp_kv_count + 1u, kMtpKvCap);
            CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur, d_last_h_trunk,
                                    size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
            step_mtp_token(d[0], d_mtp_h_cur, int32_t(start_pos) - 1,
                           kv_slot0, kv_nsel0, nullptr, false);
            mtp_kv_count++;
        }
    }
    if (!used_suffix) {
        depth = draft_mtp_tokens(token_id, start_pos, max_emit, d);
    }
    const uint32_t B = depth + 1;

    // 100%-graphed batched trunk + GPU Top-64 (1.5 KB D2H instead of 3 MB!)
    step_batch(d, B, true, false, nullptr, nullptr, true, true);

    std::vector<int32_t> out;
    out.reserve(B);
    uint32_t n_keep = 1;
    st.mtp_drafted += depth;

    for (uint32_t s = 0; s < depth; s++) {
        auto [acc, tok] = verify_topk_fn(s, d[s + 1],
                                         h_topk64_ids + size_t(s) * 64u,
                                         h_topk64_vals + size_t(s) * 64u, 64u);
        out.push_back(tok);
        if (acc) {
            st.mtp_accepted++;
            n_keep = s + 2;
        } else {
            break;
        }
    }
    if (n_keep == B) {
        auto [acc_b, tok_b] = verify_topk_fn(depth, -1,
                                             h_topk64_ids + size_t(depth) * 64u,
                                             h_topk64_vals + size_t(depth) * 64u, 64u);
        out.push_back(tok_b);
    }

    if (n_keep < B) {
        rollback_to_snap(n_keep - 1, start_pos + n_keep);
    }

    if (used_suffix) {
        for (uint32_t s = 1u; s < n_keep; s++) {
            const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
            const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1u, kMtpKvCap);
            CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur,
                                    d_last_h_trunk + size_t(s - 1u) * hc_dim,
                                    size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
            step_mtp_token(d[s], d_mtp_h_cur, int32_t(start_pos + s - 1u),
                           kv_slot, kv_nsel, nullptr, false);
            mtp_kv_count++;
        }
        if (from_3g && n_keep == 1u) suffix_3g_cooldown = 2u;
        else if (suffix_3g_cooldown > 0u) suffix_3g_cooldown--;
    } else {
        if (n_keep < B) {
            mtp_kv_count += n_keep;
        } else {
            mtp_kv_count += depth;
            const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
            const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1, kMtpKvCap);
            CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur,
                                    d_last_h_trunk + size_t(depth - 1) * hc_dim,
                                    size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
            step_mtp_token(d[depth], d_mtp_h_cur,
                           int32_t(start_pos + depth - 1), kv_slot, kv_nsel, nullptr, false);
            mtp_kv_count += 1;
        }
        if (suffix_3g_cooldown > 0u) suffix_3g_cooldown--;
    }

    if (n_keep > 1) {
        CUDA_OK(cudaMemcpyAsync(d_last_h_trunk,
                                d_last_h_trunk + size_t(n_keep - 1) * hc_dim,
                                size_t(hc_dim) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream));
    }
    return out;
}


// ---- Public wrapper ---------------------------------------------------------

std::vector<int32_t> Qwen4CudaEngine::forward_speculative_greedy(int32_t token_id, uint32_t max_emit) {
    return impl_->step_speculative_greedy(token_id, max_emit);
}

std::vector<int32_t> Qwen4CudaEngine::forward_speculative(
    int32_t token_id, uint32_t max_emit,
    const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const float*)>& verify_fn) {
    return impl_->step_speculative_sampled(token_id, max_emit, verify_fn);
}

std::vector<int32_t> Qwen4CudaEngine::forward_speculative_topk(
    int32_t token_id, uint32_t max_emit,
    const std::function<std::pair<bool, int32_t>(uint32_t, int32_t, const int32_t*, const float*, uint32_t)>& verify_topk_fn) {
    return impl_->step_speculative_topk(token_id, max_emit, verify_topk_fn);
}

}  // namespace f8
