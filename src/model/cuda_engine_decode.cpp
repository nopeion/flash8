#include "model/cuda_engine_impl.hpp"

namespace f8 {

void Qwen4CudaEngine::Impl::emit_shexp_ops(const DeviceBlock& db, uint32_t B) {
    const auto& cfg = m.cfg;
    const uint32_t hidden = cfg.hidden;
    CUDA_OK(cudaMemsetAsync(d_sub_out, 0, size_t(B) * hidden * sizeof(float), stream));
    // Always quantize d_cur -> d_cur_q8_1 for B <= 4 so downstream GPU MoE reuses it!
    const bool preq = (B <= kMaxLogitsBatch) && (hidden <= 8192u) && ((hidden & 31u) == 0u);
    if (preq) {
        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
        gemm_dt_preq(db.ffn_gate_shexp, d_cur_q8_1, d_cur, d_exp_g, cfg.moe.shared_ff, hidden, B);
        gemm_dt_preq(db.ffn_up_shexp, d_cur_q8_1, d_cur, d_exp_u, cfg.moe.shared_ff, hidden, B);
    } else {
        gemm_dt(db.ffn_gate_shexp, d_cur, d_exp_g, cfg.moe.shared_ff, hidden, B);
        gemm_dt(db.ffn_up_shexp, d_cur, d_exp_u, cfg.moe.shared_ff, hidden, B);
    }
    cu::launch_silu_mul(d_exp_g, d_exp_u, B * cfg.moe.shared_ff, stream);
    gemm_dt(db.ffn_down_shexp, d_exp_g, d_sh_out, hidden, cfg.moe.shared_ff, B);
    if (B == 1u) {
        cu::launch_shared_gate_add(db.ffn_gate_inp_shexp, d_cur, d_sh_out, d_sub_out, hidden, stream);
    } else {
        cu::launch_shared_gate_add_batch(db.ffn_gate_inp_shexp, d_cur, d_sh_out, d_sub_out, hidden, B, stream);
    }
}


void Qwen4CudaEngine::Impl::emit_allvram_ffn_ops(uint32_t il, uint32_t B, bool save_last_h) {
    const auto& cfg = m.cfg;
    const auto& b = m.blocks[il];
    const auto& db = d_blocks[il];
    const auto& mc = moe_cache[il];
    const uint32_t hidden = cfg.hidden;
    const uint32_t hc_cnt = cfg.hc.count;
    const uint32_t hc_dim = cfg.hc_dim();
    const void* d_x_preq = (B <= kMaxLogitsBatch && hidden <= 8192u && (hidden & 31u) == 0u)
        ? d_cur_q8_1 : nullptr;
    run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
    if (B == 1u) {
        gemv_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden);
        cu::launch_moe_route(d_router_logits, d_top_idx, d_top_w,
                             cfg.moe.n_experts, cfg.moe.n_active,
                             cfg.moe.norm_topk, stream);
    } else {
        gemm_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden, B);
        cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                   cfg.moe.n_experts, cfg.moe.n_active,
                                   cfg.moe.norm_topk, B, stream);
    }
    emit_shexp_ops(db, B);
    cu::launch_moe_gpu_hits_grouped_dp(
        mc.d_pool, d_top_idx, d_top_w,
        B, cfg.moe.n_active, db.exp_total_bytes,
        b.ffn_gate_exps.type, db.exp_gate_bytes,
        b.ffn_up_exps.type, db.exp_up_bytes,
        b.ffn_down_exps.type,
        d_cur, d_moe_act, d_sub_out,
        hidden, cfg.moe.expert_ff, stream, d_x_preq);
    if (B == 1u) {
        cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
    } else {
        cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
    }
    if (save_last_h) {
        CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc,
                                size_t(B) * hc_dim * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream));
    }
}


void Qwen4CudaEngine::Impl::run_hc_mix(const DeviceHc& hc, const float* d_streams, float* d_mixed, float* d_inj) {
    const ModelConfig& cfg = m.cfg;
    const uint32_t hidden = cfg.hidden;
    const uint32_t hc_cnt = cfg.hc.count;
    const uint32_t hc_dim = cfg.hc_dim();
    const uint32_t lr = cfg.hc.low_rank;

    cu::launch_hc_rmsnorm(d_streams, hc.norm_w, d_hc_xn, hc_cnt, hidden, cfg.rms_eps, stream);
    if (hc.down_inject.ptr) {
        gemv_dt(hc.down_inject, d_hc_xn, d_hc_lo, lr + hc_cnt, hc_dim);
        cu::launch_hc_lo_silu_split(d_hc_lo, d_inj, lr, hc_cnt, stream);
    } else {
        if (hc.down.soa_qs && hc.inject.soa_qs && d_inj && hc_dim <= 8192u && (hc_dim & 31u) == 0u) {
            cu::launch_quantize_q8_1(d_hc_xn, d_cur_q8_1, hc_dim, 1u, stream);
            gemm_dt_preq(hc.down, d_cur_q8_1, d_hc_xn, d_hc_lo, lr, hc_dim, 1u);
            cu::launch_hc_lo_silu_split(d_hc_lo, nullptr, lr, hc_cnt, stream);
            gemm_dt_preq(hc.inject, d_cur_q8_1, d_hc_xn, d_inj, hc_cnt, hc_dim, 1u,
                         false, 1.0f / float(hc_cnt));
        } else {
            gemv_dt(hc.down, d_hc_xn, d_hc_lo, lr, hc_dim);
            cu::launch_hc_lo_silu_split(d_hc_lo, nullptr, lr, hc_cnt, stream);
            if (hc.inject.ptr && d_inj) {
                gemv_dt(hc.inject, d_hc_xn, d_inj, hc_cnt, hc_dim, false, 1.0f / float(hc_cnt));
            }
        }
    }
    gemv_dt(hc.up, d_hc_lo, d_hc_gate, hc_dim, lr);
    cu::launch_hc_mix_reduce(d_hc_xn, d_hc_gate, d_mixed, hc_cnt, hidden, stream);
}


void Qwen4CudaEngine::Impl::run_hc_mix_batch(const DeviceHc& hc, const float* d_streams, float* d_mixed,
                      float* d_inj, uint32_t B) {
    if (B == 1) {
        run_hc_mix(hc, d_streams, d_mixed, d_inj);
        return;
    }
    const ModelConfig& cfg = m.cfg;
    const uint32_t hidden = cfg.hidden;
    const uint32_t hc_cnt = cfg.hc.count;
    const uint32_t hc_dim = cfg.hc_dim();
    const uint32_t lr = cfg.hc.low_rank;

    cu::launch_hc_rmsnorm_batch(d_streams, hc.norm_w, d_hc_xn, hc_cnt, hidden, B, cfg.rms_eps, stream);
    if (hc.down_inject.ptr) {
        gemm_dt(hc.down_inject, d_hc_xn, d_hc_lo, lr + hc_cnt, hc_dim, B);
        // Fused silu + compact lr cols directly into d_exp_u (ZERO cudaMemcpy2DAsync!)
        cu::launch_hc_lo_silu_split_batch(d_hc_lo, d_exp_u, d_inj, lr, hc_cnt, B, stream);
        gemm_dt(hc.up, d_exp_u, d_hc_gate, hc_dim, lr, B);
    } else {
        if (B <= kMaxLogitsBatch && hc.down.soa_qs && hc.inject.soa_qs && d_inj &&
            hc_dim <= 8192u && (hc_dim & 31u) == 0u) {
            cu::launch_quantize_q8_1(d_hc_xn, d_cur_q8_1, hc_dim, B, stream);
            gemm_dt_preq(hc.down, d_cur_q8_1, d_hc_xn, d_hc_lo, lr, hc_dim, B);
            cu::launch_hc_lo_silu_split_batch(d_hc_lo, nullptr, nullptr, lr, hc_cnt, B, stream);
            gemm_dt_preq(hc.inject, d_cur_q8_1, d_hc_xn, d_inj, hc_cnt, hc_dim, B,
                         false, 1.0f / float(hc_cnt));
        } else {
            gemm_dt(hc.down, d_hc_xn, d_hc_lo, lr, hc_dim, B);
            cu::launch_hc_lo_silu_split_batch(d_hc_lo, nullptr, nullptr, lr, hc_cnt, B, stream);
            if (hc.inject.ptr && d_inj) {
                gemm_dt(hc.inject, d_hc_xn, d_inj, hc_cnt, hc_dim, B,
                        false, 1.0f / float(hc_cnt));
            }
        }
        gemm_dt(hc.up, d_hc_lo, d_hc_gate, hc_dim, lr, B);
    }
    cu::launch_hc_mix_reduce_batch(d_hc_xn, d_hc_gate, d_mixed, hc_cnt, hidden, B, stream);
}


int32_t Qwen4CudaEngine::Impl::step_token(int32_t token_id, bool compute_logits, float* logits_out) {
    const ModelConfig& cfg = m.cfg;
    F8_CHECK(pos < ecfg.max_ctx, "Qwen4CudaEngine: sequence exceeded max_ctx");
    F8_CHECK(token_id >= 0 && uint32_t(token_id) < cfg.vocab, "token_id out of range");

    const uint32_t hidden = cfg.hidden;
    const uint32_t hc_cnt = cfg.hc.count;
    const uint32_t hc_dim = cfg.hc_dim();
    const uint32_t conv_dim = cfg.conv_dim();
    const uint32_t value_dim = cfg.value_dim();
    const uint32_t H_v = cfg.linear.n_v_heads;
    const uint32_t H_k = cfg.linear.n_k_heads;
    const uint32_t K_lin = cfg.linear.head_dim;
    const uint32_t H_q = cfg.sparse.n_heads;
    const uint32_t H_kv = cfg.sparse.n_kv_heads;
    const uint32_t D_sp = cfg.sparse.head_dim;
    const uint32_t kv_dim = H_kv * D_sp;
    const uint32_t idx_dim = cfg.sparse.indexer_head_dim;
    const uint32_t idx_h = cfg.sparse.indexer_heads;
    const uint32_t pool_sz = cfg.sparse.indexer_compress;
    const uint32_t max_k_pools = cfg.sparse.indexer_top_k / pool_sz;

    // 1. Token embedding on CPU mmap -> pinned h_emb -> GPU + upload current pos!
    // Wait on emb_ev (via dequant_tok_to_h_emb) before overwriting h_step_pos too.
    dequant_tok_to_h_emb(token_id);
    *h_step_pos = pos;
    CUDA_OK(cudaMemcpyAsync(d_step_pos, h_step_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_emb, h_emb, hidden * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaEventRecord(emb_ev, stream));
    emb_copy_pending = true;
    cu::launch_hc_init(d_emb, d_res_hc, hc_cnt, hidden, stream);

    // Defer Layer 1 Engram gather into Layer 0's router_wait shadow (0 ms critical path!)
    const bool defer_ple = cfg.ple.present && (cfg.n_layers > 1u) && !d_blocks[0].has_ple;
    bool ple_pending = false;
    if (cfg.ple.present && !defer_ple) {
        Timer t_engram;
        gather_ple_single(token_id);
        ple_pending = true;
        if (profile_enabled) prof_engram_ms += t_engram.ms();
    }

    uint32_t lin_i = 0;
    uint32_t sp_i = 0;
    uint32_t promotions_this_tok = 0;
    bool prev_had_cpu = false;
    bool saved_last_h = false;

    // 2. Trunk blocks 0..39 (ALL 40 layers execute as 1 single CUDA Graph launch/layer!)
    for (uint32_t il = 0; il < cfg.n_layers; il++) {
        const auto& b = m.blocks[il];
        const auto& db = d_blocks[il];

        // Full-VRAM zero-sync path (B=1): 0 D2H copies, 0 router_ev syncs across all 40 layers!
        if (all_vram_trunk) {
            const bool save_lh = (il + 1u == cfg.n_layers) && mtp_ready;
            if (db.is_linear) {
                const uint32_t cur_lin = lin_i;
                const bool do_ple = (db.has_ple && ple_pending);
                launch_or_capture(g1_lin_allvram[il], [&] {
                    if (do_ple) {
                        CUDA_OK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        const bool ple_soa = db.ple_key.soa_qs || db.ple_value.soa_qs;
                        if (ple_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_ple_emb, d_cur_q8_1, hidden, 1u, stream);
                        }
                        gemm_dt_preq(db.ple_key, d_cur_q8_1, d_ple_emb, d_ple_key, hc_dim, hidden, 1u);
                        gemm_dt_preq(db.ple_value, d_cur_q8_1, d_ple_emb, d_ple_val, hidden, hidden, 1u);
                        cu::launch_ple_mix(d_ple_key, d_ple_val, db.ple_norm_key,
                                           db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                           d_ple_conv, d_res_hc, hc_cnt, hidden,
                                           cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                           cfg.rms_eps, stream);
                    }
                    run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                    const bool gdn_soa = db.attn_qkv_gate.soa_qs || db.ssm_beta_alpha.soa_qs;
                    if (gdn_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                    }
                    gemm_dt_preq(db.attn_qkv_gate, d_cur_q8_1, d_cur, d_gdn_proj, conv_dim + value_dim, hidden, 1u);
                    cu::launch_gdn_conv_silu(d_gdn_proj, db.ssm_conv1d, d_gdn_conv[cur_lin],
                                             d_gdn_qkv, conv_dim, cfg.linear.conv_kernel, stream);
                    gemm_dt_preq(db.ssm_beta_alpha, d_cur_q8_1, d_cur, d_gdn_ba, 2 * H_v, hidden, 1u);
                    cu::launch_gdn_recurrent_gated(
                        d_gdn_qkv, d_gdn_proj + conv_dim, d_gdn_ba, db.ssm_dt_bias,
                        db.ssm_a, db.ssm_norm, d_gdn_S[cur_lin], d_gdn_att,
                        H_k, H_v, K_lin, cfg.rms_eps, stream);
                    gemv_dt(db.ssm_out, d_gdn_att, d_sub_out, hidden, value_dim);
                    cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                    emit_allvram_ffn_ops(il, 1u, save_lh);
                });
                if (do_ple) ple_pending = false;
                lin_i++;
            } else {
                const uint32_t cur_sp = sp_i;
                const uint32_t n_tok = pos + 1;
                const uint32_t n_pools = n_tok / pool_sz;
                const bool need_sparse_select = (n_pools > max_k_pools) && (db.idx_q_proj.ptr != nullptr);
                const bool can_graph_direct = (n_tok <= gpu_kv_cap && !need_sparse_select &&
                                               db.idx_k_proj.ptr && D_sp == 256u && H_q == H_kv * 8u);
                const bool can_graph_sparse = (!can_graph_direct && need_sparse_select &&
                                               db.idx_k_proj.ptr && D_sp == 256u && H_q == H_kv * 8u);
                if (can_graph_direct) {
                    launch_or_capture(g1_qsa_direct_allvram[cur_sp], [&] {
                        run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                        const bool qsa_soa = db.idx_k_proj.soa_qs || db.attn_q.soa_qs ||
                                             db.attn_k.soa_qs || db.attn_v.soa_qs;
                        if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                        }
                        gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, 1u);
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            nullptr, 0u, 0u, 1u, idx_dim, pool_sz,
                            cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            0, 1u, cfg.rms_eps, stream, d_step_pos);
                        launch_quantize_kv_direct_dp(
                            d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_step_pos, kv_dim, 1u, stream);
                        launch_qsa_attn_kv_causal_batch(
                            d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_sp_att, 0u, 1u, H_q, H_kv, D_sp, stream, d_step_pos);
                        gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                        cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                        emit_allvram_ffn_ops(il, 1u, save_lh);
                    });
                } else if (can_graph_sparse) {
                    if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                    ensure_kv_pages_mapped(cur_sp, pos);
                    launch_or_capture(g1_qsa_sparse_allvram[cur_sp], [&] {
                        run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                        const bool qsa_soa = db.idx_k_proj.soa_qs || db.idx_q_proj.soa_qs ||
                                             db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                        if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                        }
                        gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, 1u);
                        gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, 1u);
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            nullptr, 0u, 0u, 1u, idx_dim, pool_sz,
                            cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_qsa_indexer_score_and_topk_union_gpu(
                            d_idx_q, db.idx_q_norm, d_idx_pool_q8[cur_sp], d_idx_scores,
                            max_pools, 0u, 0u, pool_sz, 1u,
                            idx_h, idx_dim, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                            max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                            d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                            d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                            d_u_info, stream, d_step_pos);
                        CUDA_OK(cudaEventRecord(qsa_ev, stream));

                        CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                        cu::launch_qsa_cache_plan_and_gather_hist(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_kv_cache_tags[cur_sp], kv_cache_n_pools,
                            max_k_pools, 0u, pool_sz, uint32_t(kv_row_bytes), copy_stream, d_step_pos);
                        CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));

                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            0, 1u, cfg.rms_eps, stream, d_step_pos);
                        launch_quantize_kv_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            0u, kv_dim, 1u, stream, d_step_pos);

                        CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                        cu::launch_qsa_gather_mapped_tail(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            0u, pool_sz, uint32_t(kv_row_bytes), stream, d_step_pos);
                        launch_qsa_attn_kv_indexed(
                            d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                            d_qsa_map, max_sel_cap, d_qsa_nsel,
                            d_sp_att, 1u, H_q, H_kv, D_sp, stream);
                        gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                        cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                        emit_allvram_ffn_ops(il, 1u, save_lh);
                    });
                } else {
                    run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                    const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                    if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                    }
                    if (n_tok <= gpu_kv_cap && !need_sparse_select) {
                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                        cu::launch_qsa_qk_norm_rope(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(pos), cfg.rms_eps, stream);
                        launch_quantize_kv_direct_dp(
                            d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_step_pos, kv_dim, 1u, stream);
                        launch_qsa_attn_kv(d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp],
                                           d_v_direct_q8[cur_sp], d_sp_att, n_tok,
                                           H_q, H_kv, D_sp, stream);
                    } else {
                        if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                        ensure_kv_pages_mapped(cur_sp, pos);
                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                        cu::launch_qsa_qk_norm_rope(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            int32_t(pos), cfg.rms_eps, stream);
                        launch_quantize_kv_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            pos, kv_dim, 1u, stream);
                        CUDA_OK(cudaStreamSynchronize(stream));
                        const uint32_t n_sel = std::min(n_tok, max_sel_cap);
                        for (uint32_t j = 0; j < n_sel; j++) {
                            const size_t dst_off = size_t(j) * kv_row_bytes;
                            copy_kv_row_to_host(cur_sp, j, h_k_sel_q8 + dst_off, h_v_sel_q8 + dst_off);
                        }
                        CUDA_OK(cudaMemcpyAsync(d_k_sel_q8, h_k_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                cudaMemcpyHostToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_v_sel_q8, h_v_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                cudaMemcpyHostToDevice, stream));
                        launch_qsa_attn_kv(d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                                           d_sp_att, n_sel, H_q, H_kv, D_sp, stream);
                    }
                    launch_or_capture(g1_qsa_ffn_allvram[il], [&] {
                        gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                        cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                        emit_allvram_ffn_ops(il, 1u, save_lh);
                    });
                }
                sp_i++;
            }
            if (il == 0u && defer_ple) {
                (void)cudaStreamQuery(stream);
                Timer t_engram;
                gather_ple_single(token_id);
                ple_pending = true;
                if (profile_enabled) prof_engram_ms += t_engram.ms();
            }
            st.moe_hits += cfg.moe.n_active;
            if (save_lh) saved_last_h = true;
            continue;
        }

        if (db.is_linear) {
            // Capture & replay [chained H2D+combine_add?] + [PLE?] + GDN + FFN router + 3x D2H as ONE Graph!
            const uint32_t cur_lin = lin_i;
            const bool chained = prev_had_cpu;
            const bool do_ple = (db.has_ple && ple_pending);
            prev_had_cpu = false;
            cudaGraphExec_t& gslot = chained ? g1_gdn_chained[il] : g1_gdn_pre[il];
            launch_or_capture(gslot, [&] {
                if (chained) {
                    CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
                    cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                }
                if (do_ple) {
                    CUDA_OK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, hidden * sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
                    const bool ple_soa = db.ple_key.soa_qs || db.ple_value.soa_qs;
                    if (ple_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_ple_emb, d_cur_q8_1, hidden, 1u, stream);
                    }
                    gemm_dt_preq(db.ple_key, d_cur_q8_1, d_ple_emb, d_ple_key, hc_dim, hidden, 1u);
                    gemm_dt_preq(db.ple_value, d_cur_q8_1, d_ple_emb, d_ple_val, hidden, hidden, 1u);
                    cu::launch_ple_mix(d_ple_key, d_ple_val, db.ple_norm_key,
                                       db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                       d_ple_conv, d_res_hc, hc_cnt, hidden,
                                       cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                       cfg.rms_eps, stream);
                }
                run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                const bool gdn_soa = db.attn_qkv_gate.soa_qs || db.ssm_beta_alpha.soa_qs;
                if (gdn_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                    cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                }
                gemm_dt_preq(db.attn_qkv_gate, d_cur_q8_1, d_cur, d_gdn_proj, conv_dim + value_dim, hidden, 1u);
                cu::launch_gdn_conv_silu(d_gdn_proj, db.ssm_conv1d, d_gdn_conv[cur_lin],
                                         d_gdn_qkv, conv_dim, cfg.linear.conv_kernel, stream);
                gemm_dt_preq(db.ssm_beta_alpha, d_cur_q8_1, d_cur, d_gdn_ba, 2 * H_v, hidden, 1u);
                cu::launch_gdn_recurrent_gated(
                    d_gdn_qkv, d_gdn_proj + conv_dim, d_gdn_ba, db.ssm_dt_bias,
                    db.ssm_a, db.ssm_norm, d_gdn_S[cur_lin], d_gdn_att,
                    H_k, H_v, K_lin, cfg.rms_eps, stream);
                gemv_dt(db.ssm_out, d_gdn_att, d_sub_out, hidden, value_dim);
                cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                run_hc_mix(db.hc_ffn, d_res_hc, d_cur, d_inject);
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
            if (do_ple) ple_pending = false;
            lin_i++;
            if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
        } else {
            // QSA Sparse Attention (100% graphed 0K-2K direct AND 2K-256K multi-stream sparse!)
            const uint32_t cur_sp = sp_i;
            const uint32_t n_tok = pos + 1;
            const uint32_t n_pools = n_tok / pool_sz;
            const bool need_sparse_select = (n_pools > max_k_pools) && (db.idx_q_proj.ptr != nullptr);
            const bool can_graph_direct = (n_tok <= gpu_kv_cap && !need_sparse_select &&
                                           db.idx_k_proj.ptr && D_sp == 256u && H_q == H_kv * 8u);
            const bool can_graph_sparse = (!can_graph_direct && need_sparse_select &&
                                           db.idx_k_proj.ptr && D_sp == 256u && H_q == H_kv * 8u);

            if (can_graph_direct) {
                const bool chained = prev_had_cpu;
                prev_had_cpu = false;
                cudaGraphExec_t& gslot = chained ? g1_qsa_direct_chained[cur_sp] : g1_qsa_direct[cur_sp];
                launch_or_capture(gslot, [&] {
                    if (chained) {
                        CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                    }
                    run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                    const bool qsa_soa = db.idx_k_proj.soa_qs || db.attn_q.soa_qs ||
                                         db.attn_k.soa_qs || db.attn_v.soa_qs;
                    if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                    }
                    gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, 1u);
                    cu::launch_qsa_idx_tail_update_batch(
                        d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                        d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                        nullptr, 0u, 0u, 1u, idx_dim, pool_sz,
                        cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                    gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                    gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                    gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                    cu::launch_qsa_qk_norm_rope_batch(
                        d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                        H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                        0, 1u, cfg.rms_eps, stream, d_step_pos);
                    launch_quantize_kv_direct_dp(
                        d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                        d_step_pos, kv_dim, 1u, stream);
                    launch_qsa_attn_kv_causal_batch(
                        d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                        d_sp_att, 0u, 1u, H_q, H_kv, D_sp, stream, d_step_pos);
                    gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                    cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                    run_hc_mix(db.hc_ffn, d_res_hc, d_cur, d_inject);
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
                sp_i++;
                if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
            } else if (can_graph_sparse) {
                if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                ensure_kv_pages_mapped(cur_sp, pos);
                const bool chained = prev_had_cpu;
                prev_had_cpu = false;
                cudaGraphExec_t& gslot = chained ? g1_qsa_sparse_chained[cur_sp] : g1_qsa_sparse[cur_sp];
                launch_or_capture(gslot, [&] {
                    if (chained) {
                        CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                    }
                    run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                    const bool qsa_soa = db.idx_k_proj.soa_qs || db.idx_q_proj.soa_qs ||
                                         db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                    if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                    }
                    gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, 1u);
                    gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, 1u);
                    cu::launch_qsa_idx_tail_update_batch(
                        d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                        d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                        nullptr, 0u, 0u, 1u, idx_dim, pool_sz,
                        cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                    cu::launch_qsa_indexer_score_and_topk_union_gpu(
                        d_idx_q, db.idx_q_norm, d_idx_pool_q8[cur_sp], d_idx_scores,
                        max_pools, 0u, 0u, pool_sz, 1u,
                        idx_h, idx_dim, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                        max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                        d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                        d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                        d_u_info, stream, d_step_pos);
                    CUDA_OK(cudaEventRecord(qsa_ev, stream));

                    CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                    cu::launch_qsa_cache_plan_and_gather_hist(
                        d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                        d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                        d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                        d_kv_cache_tags[cur_sp], kv_cache_n_pools,
                        max_k_pools, 0u, pool_sz, uint32_t(kv_row_bytes), copy_stream, d_step_pos);
                    CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));

                    gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                    gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                    gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                    cu::launch_qsa_qk_norm_rope_batch(
                        d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                        H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                        0, 1u, cfg.rms_eps, stream, d_step_pos);
                    launch_quantize_kv_to_paged(
                        d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                        0u, kv_dim, 1u, stream, d_step_pos);

                    CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                    cu::launch_qsa_gather_mapped_tail(
                        d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                        d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                        0u, pool_sz, uint32_t(kv_row_bytes), stream, d_step_pos);
                    launch_qsa_attn_kv_indexed(
                        d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                        d_qsa_map, max_sel_cap, d_qsa_nsel,
                        d_sp_att, 1u, H_q, H_kv, D_sp, stream);
                    gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                    cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                    run_hc_mix(db.hc_ffn, d_res_hc, d_cur, d_inject);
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
                sp_i++;
                if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
            } else {
                // Fallback only for synthetic models without QSA indexer
                if (prev_had_cpu) {
                    CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
                    cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                    prev_had_cpu = false;
                }
                run_hc_mix(db.hc_attn, d_res_hc, d_cur, d_inject);
                const bool qsa_soa = db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                    cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, 1u, stream);
                }
                if (n_tok <= gpu_kv_cap && !need_sparse_select) {
                    gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                    gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                    gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                    cu::launch_qsa_qk_norm_rope(
                        d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                        H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                        int32_t(pos), cfg.rms_eps, stream);
                    launch_quantize_kv_direct_dp(
                        d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                        d_step_pos, kv_dim, 1u, stream);
                    launch_qsa_attn_kv(d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp],
                                       d_v_direct_q8[cur_sp], d_sp_att, n_tok,
                                       H_q, H_kv, D_sp, stream);
                } else {
                    if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                    ensure_kv_pages_mapped(cur_sp, pos);
                    gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, 1u);
                    gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, 1u);
                    gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, 1u);
                    cu::launch_qsa_qk_norm_rope(
                        d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                        H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                        int32_t(pos), cfg.rms_eps, stream);
                    launch_quantize_kv_to_paged(
                        d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                        pos, kv_dim, 1u, stream);
                    CUDA_OK(cudaStreamSynchronize(stream));
                    const uint32_t n_sel = std::min(n_tok, max_sel_cap);
                    for (uint32_t j = 0; j < n_sel; j++) {
                        const size_t dst_off = size_t(j) * kv_row_bytes;
                        copy_kv_row_to_host(cur_sp, j, h_k_sel_q8 + dst_off, h_v_sel_q8 + dst_off);
                    }
                    CUDA_OK(cudaMemcpyAsync(d_k_sel_q8, h_k_sel_q8, size_t(n_sel) * kv_row_bytes,
                                            cudaMemcpyHostToDevice, stream));
                    CUDA_OK(cudaMemcpyAsync(d_v_sel_q8, h_v_sel_q8, size_t(n_sel) * kv_row_bytes,
                                            cudaMemcpyHostToDevice, stream));
                    launch_qsa_attn_kv(d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                                       d_sp_att, n_sel, H_q, H_kv, D_sp, stream);
                }
                sp_i++;
                launch_or_capture(g1_qsa_ffn_pre[il], [&] {
                    gemv_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp);
                    cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
                    run_hc_mix(db.hc_ffn, d_res_hc, d_cur, d_inject);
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
        }

        // When F8_SPLIT_SHEXP=1, launch Shared Expert as a separate CUDA Graph
        if (!fuse_shexp_graph) {
            launch_or_capture(g1_shexp[il], [&] { emit_shexp_ops(db, 1u); });
        }

        // Kick WDDM immediately so GPU runs Mega-Graph concurrently with CPU shadow work!
        if ((db.is_linear && !pending_promotes.empty()) || (il == 0u && defer_ple)) {
            (void)cudaStreamQuery(stream);
        }
        // Hide deferred async promotions & Layer 1 Engram gather inside router_wait shadow!
        if (db.is_linear) flush_pending_promotes();
        if (il == 0u && defer_ple) {
            Timer t_engram;
            gather_ple_single(token_id);
            ple_pending = true;
            if (profile_enabled) prof_engram_ms += t_engram.ms();
        }

        // Wait for tiny router result (8 KB D2H)
        Timer t_rw;
        CUDA_OK(cudaEventSynchronize(router_ev));
        emb_copy_pending = false;
        if (profile_enabled) prof_router_wait_ms += t_rw.ms();

        // Partition active experts into VRAM-hits (fused 2-kernel GPU batch) vs RAM-misses (CPU)
        auto& mc = moe_cache[il];
        cu::GpuHitBatch gpu_batch;
        uint32_t cpu_ids[kMaxActiveExperts];
        float cpu_w[kMaxActiveExperts];
        uint32_t n_cpu = 0;
        uint8_t slot_hit_now[256] = {};

        for (uint32_t i = 0; i < cfg.moe.n_active; i++) {
            const uint32_t eid = h_top_idx[i];
            const float w = h_top_w[i];
            mc.freq[eid]++;
            int32_t slot = mc.n_slots > 0 ? mc.expert_to_slot[eid] : -1;
            if (slot >= 0) {
                st.moe_hits++;
                if (uint32_t(slot) < 256u) slot_hit_now[slot] = 1u;
                gpu_batch.slot_off[gpu_batch.n_hits] = size_t(slot) * db.exp_total_bytes;
                gpu_batch.weight[gpu_batch.n_hits] = w;
                gpu_batch.n_hits++;
            } else {
                st.moe_misses++;
                cpu_ids[n_cpu] = eid;
                cpu_w[n_cpu] = w;
                n_cpu++;
            }
        }
        if (gpu_batch.n_hits > 0) {
            if (layer_prom_pending[il]) {
                CUDA_OK(cudaStreamWaitEvent(stream, layer_prom_ev[il], 0));
                layer_prom_pending[il] = false;
            }
            const void* d_x_preq = (hidden <= 8192u && (hidden & 31u) == 0u) ? d_cur_q8_1 : nullptr;
            cu::launch_moe_gpu_hits_fused(
                mc.d_pool, gpu_batch,
                b.ffn_gate_exps.type, db.exp_gate_bytes,
                b.ffn_up_exps.type, db.exp_up_bytes,
                b.ffn_down_exps.type,
                d_cur, d_moe_act, d_sub_out,
                hidden, cfg.moe.expert_ff, stream, d_x_preq);
        }
        // Force Windows WDDM command buffer flush so GPU runs shexp + gpu_moe CONCURRENTLY with CPU MoE!
        if (n_cpu > 0) (void)cudaStreamQuery(stream);

        // Compute CPU-miss experts across AVX-512 cores IN PARALLEL with GPU!
        if (n_cpu > 0) {
            Timer t_cm;
            moe_cpu_experts_fused(cpu_ids, cpu_w, n_cpu,
                                  b.ffn_gate_exps.data, b.ffn_gate_exps.type,
                                  b.ffn_up_exps.data, b.ffn_up_exps.type,
                                  b.ffn_down_exps.data, b.ffn_down_exps.type,
                                  h_cur, h_cpu_y, hidden, cfg.moe.expert_ff,
                                  cpu_moe_act.data(), &pool, false);
            if (profile_enabled) prof_cpu_moe_ms += t_cm.ms();
            const bool can_chain_next = (il + 1 < cfg.n_layers) ||
                                        (il + 1 == cfg.n_layers && compute_logits && !logits_out);
            if (can_chain_next) {
                prev_had_cpu = true;
            } else {
                CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
                cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                prev_had_cpu = false;
            }

            // Deferred async copy_stream promotion (0 ms critical path, never evicts hit slots!)
            Timer t_pr;
            if (ecfg.enable_dynamic_cache && mc.n_slots > 0) {
                const bool filling = (mc.next_free_slot < mc.n_slots);
                const uint32_t lim = filling ? 40u : ecfg.max_promotions_per_tok;
                if (promotions_this_tok < lim) {
                    uint32_t ord[kMaxActiveExperts];
                    for (uint32_t ci = 0; ci < n_cpu; ci++) ord[ci] = cpu_ids[ci];
                    if (!filling && n_cpu > 1u) {
                        std::sort(ord, ord + n_cpu, [&](uint32_t a, uint32_t c) {
                            return mc.freq[a] > mc.freq[c];
                        });
                    }
                    const uint32_t layer_cap = filling ? n_cpu : 1u;
                    uint32_t layer_proms = 0u;
                    for (uint32_t ci = 0; ci < n_cpu && layer_proms < layer_cap && promotions_this_tok < lim; ci++) {
                        const uint32_t eid = ord[ci];
                        if (mc.next_free_slot < mc.n_slots) {
                            const uint32_t sl = mc.next_free_slot++;
                            if (sl < 256u) slot_hit_now[sl] = 1u;
                            defer_promote_expert(il, eid, sl, false);
                            st.moe_promotions++;
                            promotions_this_tok++;
                            layer_proms++;
                        } else if (mc.freq[eid] >= 2) {
                            // Find coldest non-hit slot in this layer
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
                                defer_promote_expert(il, eid, uint32_t(victim), false);
                                st.moe_promotions++;
                                promotions_this_tok++;
                                layer_proms++;
                            }
                        }
                    }
                }
            }
            if (profile_enabled) prof_promote_ms += t_pr.ms();
        } else {
            // FFN HC combine (100% GPU hits!)
            cu::launch_hc_combine(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, stream);
            prev_had_cpu = false;
        }
    }

    if (mtp_ready && !prev_had_cpu && !saved_last_h) {
        CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc, size_t(hc_dim) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream));
    }

    token_history.push_back(token_id);
    note_shortlist_token(token_id);
    pos++;
    maybe_decay_freq(1);

    if (!compute_logits) {
        if (all_vram_trunk) {
            CUDA_OK(cudaStreamSynchronize(stream));
            emb_copy_pending = false;
        }
        flush_pending_promotes();
        return -1;
    }

    // 3. Output HC mixer + Q6_K LM Head + Argmax on GPU (chained Mega-Graph!)
    Timer t_hd;
    if (!logits_out) {
        const bool chained = prev_had_cpu;
        cudaGraphExec_t& hslot = chained ? g1_head_chained : g1_head;
        launch_or_capture(hslot, [&] {
            if (chained) {
                CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, hidden * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
                cu::launch_hc_combine_add(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, stream);
                if (mtp_ready) {
                    CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc, size_t(hc_dim) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream));
                }
            }
            run_hc_mix(d_output_hc, d_res_hc, d_cur, nullptr);
            gemv_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden);
            cu::launch_argmax(d_logits, d_argmax_id, cfg.vocab, stream);
            CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
        });
    } else {
        run_hc_mix(d_output_hc, d_res_hc, d_cur, nullptr);
        gemv_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden);
        cu::launch_argmax(d_logits, d_argmax_id, cfg.vocab, stream);
        CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(logits_out, d_logits, size_t(cfg.vocab) * sizeof(float),
                                cudaMemcpyDeviceToHost, stream));
    }
    // Flush any remaining deferred promotions on copy_stream overlapped with lm_head!
    flush_pending_promotes();
    CUDA_OK(cudaStreamSynchronize(stream));
    emb_copy_pending = false;
    if (profile_enabled && compute_logits) {
        prof_head_ms += t_hd.ms();
        prof_tokens++;
        if (prof_tokens % 32 == 0) {
            double n = double(prof_tokens);
            fprintf(stderr,
                    "[profile avg/tok over %llu] engram=%.2fms qsa=%.2fms router_wait=%.2fms cpu_moe=%.2fms promote=%.2fms lm_head=%.2fms\n",
                    (unsigned long long)prof_tokens,
                    prof_engram_ms / n, prof_qsa_ms / n, prof_router_wait_ms / n,
                    prof_cpu_moe_ms / n, prof_promote_ms / n, prof_head_ms / n);
        }
    }
    return *h_argmax_id;
}


// ---- Public wrapper ---------------------------------------------------------

int32_t Qwen4CudaEngine::forward_token(int32_t token_id, bool compute_logits,
                                       float* logits_out) {
    return impl_->step_token(token_id, compute_logits, logits_out);
}

}  // namespace f8
