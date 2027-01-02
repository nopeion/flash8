#include "model/cuda_engine_impl.hpp"

namespace f8 {

int32_t Qwen4CudaEngine::Impl::step_batch(const int32_t* toks, uint32_t B, bool compute_all_logits,
                   bool compute_last_logits, int32_t* argmax_out,
                   float* logits_out, bool save_spec_snaps,
                   bool want_topk64) {
    if (B == 1) {
        int32_t id = step_token(toks[0], compute_all_logits || compute_last_logits, logits_out);
        if (argmax_out) argmax_out[0] = id;
        return id;
    }
    const ModelConfig& cfg = m.cfg;
    F8_CHECK(B <= max_batch, "step_batch: B > max_batch");
    F8_CHECK(pos + B <= ecfg.max_ctx, "Qwen4CudaEngine: sequence exceeded max_ctx");
    for (uint32_t t = 0; t < B; t++) {
        F8_CHECK(toks[t] >= 0 && uint32_t(toks[t]) < cfg.vocab, "step_batch: token_id out of range");
    }
    if (compute_all_logits) F8_CHECK(B <= kMaxLogitsBatch, "compute_all_logits requires B <= 8");
    if (save_spec_snaps) F8_CHECK(mtp_ready && B <= kMaxLogitsBatch, "save_spec_snaps requires mtp_ready and B <= 8");

    const uint32_t start_pos = pos;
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

    double bp_engram = 0, bp_attn = 0, bp_qsa = 0, bp_router = 0, bp_gmoe = 0, bp_cpu_moe = 0, bp_prom = 0, bp_tail = 0;
    double bp_cpu_light = 0, bp_off_wait = 0;
    uint32_t bp_off_exps = 0;
    Timer t_batch_all;

    // 1. Batch token embedding on CPU mmap -> pinned h_emb -> GPU + upload start_pos!
    // Wait on emb_ev (via dequant_toks_to_h_emb) before overwriting h_step_pos so
    // async multi-chunk prefill never races h_step_pos across chunks.
    dequant_toks_to_h_emb(toks, B);
    *h_step_pos = start_pos;
    CUDA_OK(cudaMemcpyAsync(d_step_pos, h_step_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_emb, h_emb, size_t(B) * hidden * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaEventRecord(emb_ev, stream));
    emb_copy_pending = true;
    cu::launch_hc_init_batch(d_emb, d_res_hc, hc_cnt, hidden, B, stream);

    // Defer Layer 1 Engram gather into Layer 0's router_wait shadow (0 ms critical path!)
    const bool defer_ple = cfg.ple.present && (cfg.n_layers > 1u) && !d_blocks[0].has_ple;
    bool ple_pending = false;
    if (cfg.ple.present && !defer_ple) {
        gather_ple_batch(toks, B, save_spec_snaps);
        ple_pending = true;
        if (profile_enabled && save_spec_snaps) bp_engram = t_batch_all.ms();
    }

    uint32_t lin_i = 0;
    uint32_t sp_i = 0;
    uint32_t promotions_this_batch = 0;
    auto& cpu_tasks = cpu_tasks_buf;
    if (cpu_tasks.capacity() < size_t(B) * cfg.moe.n_active) {
        cpu_tasks.reserve(size_t(B) * cfg.moe.n_active);
    }
    bool prev_had_cpu = false;
    bool saved_last_h = false;
    const bool use_gspec = (save_spec_snaps && B >= 2u && B <= kMaxLogitsBatch);
    const uint32_t gbi = use_gspec ? (B - 2u) : 0u;

    // 2. Trunk blocks 0..39
    for (uint32_t il = 0; il < cfg.n_layers; il++) {
        const auto& b = m.blocks[il];
        const auto& db = d_blocks[il];

        // Full-VRAM zero-sync path (B=2..8 MTP verify): 0 D2H copies, 0 router_ev syncs!
        if (all_vram_trunk && use_gspec) {
            const bool save_lh = (il + 1u == cfg.n_layers) && mtp_ready && compute_all_logits;
            if (db.is_linear) {
                const uint32_t cur_lin = lin_i;
                const bool do_ple = (db.has_ple && ple_pending);
                launch_or_capture(g_spec_lin_allvram[gbi][il], [&] {
                    if (do_ple) {
                        CUDA_OK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        const bool ple_soa = db.ple_key.soa_qs || db.ple_value.soa_qs;
                        if (ple_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_ple_emb, d_cur_q8_1, hidden, B, stream);
                        }
                        gemm_dt_preq(db.ple_key, d_cur_q8_1, d_ple_emb, d_ple_key, hc_dim, hidden, B);
                        gemm_dt_preq(db.ple_value, d_cur_q8_1, d_ple_emb, d_ple_val, hidden, hidden, B);
                        for (uint32_t t = 0; t < B; t++) {
                            cu::launch_ple_mix(d_ple_key + size_t(t) * hc_dim,
                                               d_ple_val + size_t(t) * hidden,
                                               db.ple_norm_key, db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                               d_ple_conv, d_res_hc + size_t(t) * hc_dim,
                                               hc_cnt, hidden, cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                               cfg.rms_eps, stream);
                            if (t + 1 < B && t < kMaxSpecDepth) {
                                CUDA_OK(cudaMemcpyAsync(d_ple_conv_snap[t], d_ple_conv,
                                                        ple_conv_floats * sizeof(float),
                                                        cudaMemcpyDeviceToDevice, stream));
                            }
                        }
                    }
                    run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                    const bool gdn_soa = db.attn_qkv_gate.soa_qs || db.ssm_beta_alpha.soa_qs;
                    if (gdn_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                    }
                    gemm_dt_preq(db.attn_qkv_gate, d_cur_q8_1, d_cur, d_gdn_proj, conv_dim + value_dim, hidden, B);
                    cu::launch_gdn_conv_silu_batch(
                        d_gdn_proj, db.ssm_conv1d, d_gdn_conv[cur_lin],
                        d_gdn_qkv, conv_dim, conv_dim + value_dim,
                        cfg.linear.conv_kernel, B, stream,
                        d_gdn_conv_snaps[cur_lin], gdn_conv_floats);
                    gemm_dt_preq(db.ssm_beta_alpha, d_cur_q8_1, d_cur, d_gdn_ba, 2 * H_v, hidden, B);
                    if (B >= 3) {
                        CUDA_OK(cudaMemcpyAsync(d_gdn_qkv_save[cur_lin], d_gdn_qkv + conv_dim,
                                                size_t(B - 2) * conv_dim * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_gdn_ba_save[cur_lin], d_gdn_ba + 2 * H_v,
                                                size_t(B - 2) * 2 * H_v * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
                    }
                    cu::launch_gdn_recurrent_gated_batch(
                        d_gdn_qkv, d_gdn_proj, conv_dim + value_dim, conv_dim,
                        d_gdn_ba, db.ssm_dt_bias, db.ssm_a, db.ssm_norm,
                        d_gdn_S[cur_lin], d_gdn_att, H_k, H_v, K_lin, B, cfg.rms_eps, stream,
                        d_gdn_S_snap0[cur_lin], nullptr);
                    gemm_dt(db.ssm_out, d_gdn_att, d_sub_out, hidden, value_dim, B);
                    cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                    emit_allvram_ffn_ops(il, B, save_lh);
                });
                if (do_ple) ple_pending = false;
                lin_i++;
            } else if (db.idx_k_proj.ptr && db.idx_q_proj.ptr && D_sp == 256u && H_q == H_kv * 8u) {
                const uint32_t cur_sp = sp_i;
                const uint32_t end_tok = start_pos + B;
                const bool fits_direct = (end_tok <= gpu_kv_cap) && ((end_tok / pool_sz) <= max_k_pools);
                if (fits_direct) {
                    launch_or_capture(g_spec_qsa_direct_allvram[gbi][cur_sp], [&] {
                        run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                        const bool qsa_soa = db.idx_k_proj.soa_qs || db.attn_q.soa_qs ||
                                             db.attn_k.soa_qs || db.attn_v.soa_qs;
                        if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                        }
                        gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            d_idx_tail_snaps[cur_sp], size_t(pool_sz) * idx_dim,
                            0u, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                            cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            0, B, cfg.rms_eps, stream, d_step_pos);
                        launch_quantize_kv_direct_dp(
                            d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_step_pos, kv_dim, B, stream);
                        launch_qsa_attn_kv_causal_batch(
                            d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                            d_sp_att, 0u, B, H_q, H_kv, D_sp, stream, d_step_pos);
                        gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                        cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                        emit_allvram_ffn_ops(il, B, save_lh);
                    });
                } else {
                    if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                    ensure_kv_pages_mapped(cur_sp, start_pos + B - 1);
                    launch_or_capture(g_spec_qsa_sparse_allvram[gbi][cur_sp], [&] {
                        run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                        const bool qsa_soa = db.idx_k_proj.soa_qs || db.idx_q_proj.soa_qs ||
                                             db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                        if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                        }
                        gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                        gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                        cu::launch_qsa_idx_tail_update_batch(
                            d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                            d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                            d_idx_tail_snaps[cur_sp], size_t(pool_sz) * idx_dim,
                            0u, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                            cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                        cu::launch_qsa_indexer_score_and_topk_union_gpu(
                            d_idx_q, db.idx_q_norm, d_idx_pool_q8[cur_sp], d_idx_scores,
                            max_pools, 0u, 0u, pool_sz, B,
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
                            B * max_k_pools, 0u, pool_sz, uint32_t(kv_row_bytes), copy_stream, d_step_pos);
                        CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));

                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                        cu::launch_qsa_qk_norm_rope_batch(
                            d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                            H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                            0, B, cfg.rms_eps, stream, d_step_pos);
                        launch_quantize_kv_to_paged(
                            d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            0u, kv_dim, B, stream, d_step_pos);

                        CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                        cu::launch_qsa_gather_mapped_tail(
                            d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                            d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                            0u, pool_sz, uint32_t(kv_row_bytes), stream, d_step_pos);
                        launch_qsa_attn_kv_indexed(
                            d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                            d_qsa_map, max_sel_cap, d_qsa_nsel,
                            d_sp_att, B, H_q, H_kv, D_sp, stream);
                        gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                        cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                        emit_allvram_ffn_ops(il, B, save_lh);
                    });
                }
                sp_i++;
            } else {
                const uint32_t cur_sp = sp_i;
                const bool preq_qsa = (db.idx_k_proj.soa_qs || db.idx_q_proj.soa_qs ||
                                       db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs) &&
                                      (hidden <= 8192u) && ((hidden & 31u) == 0u);
                launch_or_capture(g_spec_qsa_hc[gbi][cur_sp], [&] {
                    run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                    if (preq_qsa) cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                    if (db.idx_k_proj.ptr) gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                    if (db.idx_q_proj.ptr) gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                });
                if (db.idx_k_proj.ptr) {
                    cu::launch_qsa_idx_tail_update_batch(
                        d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                        d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                        d_idx_tail_snaps[cur_sp], size_t(pool_sz) * idx_dim,
                        start_pos, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                        cfg.sparse.rope_theta, cfg.rms_eps, stream);
                }
                const uint32_t end_tok = start_pos + B;
                const bool fits_direct = (end_tok <= gpu_kv_cap) &&
                                         ((end_tok / pool_sz) <= max_k_pools || !db.idx_q_proj.ptr);
                if (fits_direct) {
                    launch_or_capture(g_spec_qsa_qkv[gbi][cur_sp], [&] {
                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                    });
                    cu::launch_qsa_qk_norm_rope_batch(
                        d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                        H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                        int32_t(start_pos), B, cfg.rms_eps, stream);
                    if (is_q4_kv) {
                        cu::launch_quantize_q4_0(
                            d_sp_k, d_k_direct_q8[cur_sp] + size_t(start_pos) * kv_row_bytes,
                            B * kv_dim, stream);
                        cu::launch_quantize_q4_0(
                            d_sp_v, d_v_direct_q8[cur_sp] + size_t(start_pos) * kv_row_bytes,
                            B * kv_dim, stream);
                    } else {
                        cu::launch_quantize_q8_0(
                            d_sp_k, d_k_direct_q8[cur_sp] + size_t(start_pos) * kv_row_bytes,
                            B * kv_dim, stream);
                        cu::launch_quantize_q8_0(
                            d_sp_v, d_v_direct_q8[cur_sp] + size_t(start_pos) * kv_row_bytes,
                            B * kv_dim, stream);
                    }
                    launch_qsa_attn_kv_causal_batch(
                        d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                        d_sp_att, start_pos, B, H_q, H_kv, D_sp, stream);
                } else if (db.idx_q_proj.ptr) {
                    if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                    ensure_kv_pages_mapped(cur_sp, start_pos + B - 1);
                    const uint32_t max_np = (start_pos + B) / pool_sz;
                    const uint32_t hist_pool_lim = start_pos / pool_sz;
                    const uint32_t max_u = std::min<uint32_t>(max_np, B * max_k_pools);
                    cu::launch_qsa_indexer_score_and_topk_union_gpu(
                        d_idx_q, db.idx_q_norm, d_idx_pool_q8[cur_sp], d_idx_scores,
                        max_pools, max_np, start_pos, pool_sz, B,
                        idx_h, idx_dim, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                        max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                        d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                        d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                        d_u_info, stream);
                    CUDA_OK(cudaEventRecord(qsa_ev, stream));
                    CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                    cu::launch_qsa_cache_plan_and_gather_hist(
                        d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                        d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                        d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                        d_kv_cache_tags[cur_sp], kv_cache_n_pools,
                        max_u, hist_pool_lim, pool_sz, uint32_t(kv_row_bytes), copy_stream);
                    CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));
                    (void)cudaStreamQuery(copy_stream);
                    launch_or_capture(g_spec_qsa_qkv[gbi][cur_sp], [&] {
                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                    });
                    cu::launch_qsa_qk_norm_rope_batch(
                        d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                        H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                        int32_t(start_pos), B, cfg.rms_eps, stream);
                    launch_quantize_kv_to_paged(
                        d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                        start_pos, kv_dim, B, stream);
                    CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                    cu::launch_qsa_gather_mapped_tail(
                        d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                        d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                        hist_pool_lim, pool_sz, uint32_t(kv_row_bytes), stream);
                    launch_qsa_attn_kv_indexed(
                        d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                        d_qsa_map, max_sel_cap, d_qsa_nsel,
                        d_sp_att, B, H_q, H_kv, D_sp, stream);
                } else {
                    if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                    ensure_kv_pages_mapped(cur_sp, start_pos + B - 1);
                    launch_or_capture(g_spec_qsa_qkv[gbi][cur_sp], [&] {
                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                    });
                    cu::launch_qsa_qk_norm_rope_batch(
                        d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                        H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                        int32_t(start_pos), B, cfg.rms_eps, stream);
                    launch_quantize_kv_to_paged(
                        d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                        start_pos, kv_dim, B, stream);
                    CUDA_OK(cudaStreamSynchronize(stream));
                    for (uint32_t t = 0; t < B; t++) {
                        const uint32_t n_sel = std::min(start_pos + t + 1, max_sel_cap);
                        for (uint32_t j = 0; j < n_sel; j++) {
                            const size_t doff = size_t(j) * kv_row_bytes;
                            copy_kv_row_to_host(cur_sp, j, h_k_sel_q8 + doff, h_v_sel_q8 + doff);
                        }
                        CUDA_OK(cudaMemcpyAsync(d_k_sel_q8, h_k_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                cudaMemcpyHostToDevice, stream));
                        CUDA_OK(cudaMemcpyAsync(d_v_sel_q8, h_v_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                cudaMemcpyHostToDevice, stream));
                        launch_qsa_attn_kv(d_sp_q + size_t(t) * H_q * D_sp,
                                           d_sp_gate + size_t(t) * H_q * D_sp,
                                           d_k_sel_q8, d_v_sel_q8,
                                           d_sp_att + size_t(t) * H_q * D_sp,
                                           n_sel, H_q, H_kv, D_sp, stream);
                    }
                }
                launch_or_capture(g_spec_qsa_ffn_allvram[gbi][il], [&] {
                    gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                    cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                    emit_allvram_ffn_ops(il, B, save_lh);
                });
                sp_i++;
            }
            if (il == 0u && defer_ple) {
                (void)cudaStreamQuery(stream);
                Timer t_ple;
                gather_ple_batch(toks, B, save_spec_snaps);
                ple_pending = true;
                if (profile_enabled && save_spec_snaps) bp_engram += t_ple.ms();
            }
            st.moe_hits += size_t(B) * cfg.moe.n_active;
            if (save_lh) saved_last_h = true;
            continue;
        }

        // Non-graphed PLE (prefill B > 4 only; for B in {2,3,4} PLE is fused inside g_spec_gdn[1]!)
        if (!use_gspec && db.has_ple && ple_pending) {
            CUDA_OK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, size_t(B) * hidden * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaEventRecord(ple_ev, stream));
            ple_copy_pending = true;
            if (B <= kMaxLogitsBatch && (db.ple_key.soa_qs || db.ple_value.soa_qs) &&
                hidden <= 8192u && (hidden & 31u) == 0u) {
                cu::launch_quantize_q8_1(d_ple_emb, d_cur_q8_1, hidden, B, stream);
                gemm_dt_preq(db.ple_key, d_cur_q8_1, d_ple_emb, d_ple_key, hc_dim, hidden, B);
                gemm_dt_preq(db.ple_value, d_cur_q8_1, d_ple_emb, d_ple_val, hidden, hidden, B);
            } else {
                gemm_dt(db.ple_key, d_ple_emb, d_ple_key, hc_dim, hidden, B);
                gemm_dt(db.ple_value, d_ple_emb, d_ple_val, hidden, hidden, B);
            }
            if (B > 1u && !save_spec_snaps) {
                cu::launch_ple_mix_batch(
                    d_ple_key, d_ple_val,
                    db.ple_norm_key, db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                    d_ple_conv, d_res_hc,
                    hc_cnt, hidden, cfg.ple.conv_kernel, cfg.ple.ngram_size,
                    B, cfg.rms_eps, stream);
            } else {
                for (uint32_t t = 0; t < B; t++) {
                    cu::launch_ple_mix(d_ple_key + size_t(t) * hc_dim,
                                       d_ple_val + size_t(t) * hidden,
                                       db.ple_norm_key, db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                       d_ple_conv, d_res_hc + size_t(t) * hc_dim,
                                       hc_cnt, hidden, cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                       cfg.rms_eps, stream);
                    if (save_spec_snaps && t + 1 < B && t < kMaxSpecDepth) {
                        CUDA_OK(cudaMemcpyAsync(d_ple_conv_snap[t], d_ple_conv,
                                                ple_conv_floats * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
                    }
                }
            }
            ple_pending = false;
        }

        // Attention HC mix + Attention + FFN router (ALL 40/40 layers = 1 Mega-Graph for B in {2,3,4}!)
        Timer t_ba;
        if (use_gspec && db.is_linear) {
            const uint32_t cur_lin = lin_i;
            const bool chained = prev_had_cpu;
            const bool do_ple = (db.has_ple && ple_pending);
            prev_had_cpu = false;
            cudaGraphExec_t& gslot = chained ? g_spec_gdn_chained[gbi][il] : g_spec_gdn_pre[gbi][il];
            launch_or_capture(gslot, [&] {
                if (chained) {
                    CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
                    cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                }
                if (do_ple) {
                    CUDA_OK(cudaMemcpyAsync(d_ple_emb, h_ple_emb, size_t(B) * hidden * sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
                    const bool ple_soa = db.ple_key.soa_qs || db.ple_value.soa_qs;
                    if (ple_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_ple_emb, d_cur_q8_1, hidden, B, stream);
                    }
                    gemm_dt_preq(db.ple_key, d_cur_q8_1, d_ple_emb, d_ple_key, hc_dim, hidden, B);
                    gemm_dt_preq(db.ple_value, d_cur_q8_1, d_ple_emb, d_ple_val, hidden, hidden, B);
                    for (uint32_t t = 0; t < B; t++) {
                        cu::launch_ple_mix(d_ple_key + size_t(t) * hc_dim,
                                           d_ple_val + size_t(t) * hidden,
                                           db.ple_norm_key, db.ple_norm_query, db.ple_norm_conv, db.ple_conv1d,
                                           d_ple_conv, d_res_hc + size_t(t) * hc_dim,
                                           hc_cnt, hidden, cfg.ple.conv_kernel, cfg.ple.ngram_size,
                                           cfg.rms_eps, stream);
                        if (t + 1 < B && t < kMaxSpecDepth) {
                            CUDA_OK(cudaMemcpyAsync(d_ple_conv_snap[t], d_ple_conv,
                                                    ple_conv_floats * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                }
                run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                const bool gdn_soa = db.attn_qkv_gate.soa_qs || db.ssm_beta_alpha.soa_qs;
                if (gdn_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                    cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                }
                gemm_dt_preq(db.attn_qkv_gate, d_cur_q8_1, d_cur, d_gdn_proj, conv_dim + value_dim, hidden, B);
                cu::launch_gdn_conv_silu_batch(
                    d_gdn_proj, db.ssm_conv1d, d_gdn_conv[cur_lin],
                    d_gdn_qkv, conv_dim, conv_dim + value_dim,
                    cfg.linear.conv_kernel, B, stream,
                    d_gdn_conv_snaps[cur_lin], gdn_conv_floats);
                gemm_dt_preq(db.ssm_beta_alpha, d_cur_q8_1, d_cur, d_gdn_ba, 2 * H_v, hidden, B);
                if (B >= 3) {
                    CUDA_OK(cudaMemcpyAsync(d_gdn_qkv_save[cur_lin], d_gdn_qkv + conv_dim,
                                            size_t(B - 2) * conv_dim * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream));
                    CUDA_OK(cudaMemcpyAsync(d_gdn_ba_save[cur_lin], d_gdn_ba + 2 * H_v,
                                            size_t(B - 2) * 2 * H_v * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream));
                }
                cu::launch_gdn_recurrent_gated_batch(
                    d_gdn_qkv, d_gdn_proj, conv_dim + value_dim, conv_dim,
                    d_gdn_ba, db.ssm_dt_bias, db.ssm_a, db.ssm_norm,
                    d_gdn_S[cur_lin], d_gdn_att, H_k, H_v, K_lin, B, cfg.rms_eps, stream,
                    d_gdn_S_snap0[cur_lin], nullptr);
                gemm_dt(db.ssm_out, d_gdn_att, d_sub_out, hidden, value_dim, B);
                cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                gemm_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden, B);
                cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                           cfg.moe.n_experts, cfg.moe.n_active,
                                           cfg.moe.norm_topk, B, stream);
                CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
                if (fuse_shexp_graph) {
                    CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                    emit_shexp_ops(db, B);
                }
            });
            if (do_ple) ple_pending = false;
            lin_i++;
            if (profile_enabled && save_spec_snaps) bp_attn += t_ba.ms();
            if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
        } else if (use_gspec && !db.is_linear && db.idx_k_proj.ptr && db.idx_q_proj.ptr &&
                   D_sp == 256u && H_q == H_kv * 8u) {
            // 100% GRAPHED SPARSE LAYER (1 single cudaGraphLaunch for BOTH 0K-2K direct AND 2K-256K multi-stream!)
            const uint32_t cur_sp = sp_i;
            const uint32_t end_tok = start_pos + B;
            const bool fits_direct = (end_tok <= gpu_kv_cap) && ((end_tok / pool_sz) <= max_k_pools);
            const bool chained = prev_had_cpu;
            prev_had_cpu = false;

            if (fits_direct) {
                cudaGraphExec_t& gslot = chained ? g_spec_qsa_direct_chained[gbi][cur_sp]
                                                 : g_spec_qsa_direct[gbi][cur_sp];
                launch_or_capture(gslot, [&] {
                    if (chained) {
                        CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                    }
                    run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                    const bool qsa_soa = db.idx_k_proj.soa_qs || db.attn_q.soa_qs ||
                                         db.attn_k.soa_qs || db.attn_v.soa_qs;
                    if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                    }
                    gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                    cu::launch_qsa_idx_tail_update_batch(
                        d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                        d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                        d_idx_tail_snaps[cur_sp], size_t(pool_sz) * idx_dim,
                        0u, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                        cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                    gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                    gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                    gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                    cu::launch_qsa_qk_norm_rope_batch(
                        d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                        H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                        0, B, cfg.rms_eps, stream, d_step_pos);
                    launch_quantize_kv_direct_dp(
                        d_sp_k, d_sp_v, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                        d_step_pos, kv_dim, B, stream);
                    launch_qsa_attn_kv_causal_batch(
                        d_sp_q, d_sp_gate, d_k_direct_q8[cur_sp], d_v_direct_q8[cur_sp],
                        d_sp_att, 0u, B, H_q, H_kv, D_sp, stream, d_step_pos);
                    gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                    cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                    run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                    gemm_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden, B);
                    cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                               cfg.moe.n_experts, cfg.moe.n_active,
                                               cfg.moe.norm_topk, B, stream);
                    CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    if (fuse_shexp_graph) {
                        CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                        emit_shexp_ops(db, B);
                    }
                });
            } else {
                if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                ensure_kv_pages_mapped(cur_sp, start_pos + B - 1);
                cudaGraphExec_t& gslot = chained ? g_spec_qsa_sparse_chained[gbi][cur_sp]
                                                 : g_spec_qsa_sparse[gbi][cur_sp];
                launch_or_capture(gslot, [&] {
                    if (chained) {
                        CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
                        cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                    }
                    run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                    const bool qsa_soa = db.idx_k_proj.soa_qs || db.idx_q_proj.soa_qs ||
                                         db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs;
                    if (qsa_soa && hidden <= 8192u && (hidden & 31u) == 0u) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                    }
                    gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                    gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                    cu::launch_qsa_idx_tail_update_batch(
                        d_idx_k_raw, d_idx_raw_tail[cur_sp], db.idx_k_norm,
                        d_idx_pool_q8[cur_sp], idx_pool_row_bytes,
                        d_idx_tail_snaps[cur_sp], size_t(pool_sz) * idx_dim,
                        0u, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                        cfg.sparse.rope_theta, cfg.rms_eps, stream, d_step_pos);
                    cu::launch_qsa_indexer_score_and_topk_union_gpu(
                        d_idx_q, db.idx_q_norm, d_idx_pool_q8[cur_sp], d_idx_scores,
                        max_pools, 0u, 0u, pool_sz, B,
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
                        B * max_k_pools, 0u, pool_sz, uint32_t(kv_row_bytes), copy_stream, d_step_pos);
                    CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));

                    gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                    gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                    gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                    cu::launch_qsa_qk_norm_rope_batch(
                        d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                        H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                        0, B, cfg.rms_eps, stream, d_step_pos);
                    launch_quantize_kv_to_paged(
                        d_sp_k, d_sp_v, d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                        0u, kv_dim, B, stream, d_step_pos);

                    CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                    cu::launch_qsa_gather_mapped_tail(
                        d_ram_k_ptrs[cur_sp], d_ram_v_ptrs[cur_sp],
                        d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                        0u, pool_sz, uint32_t(kv_row_bytes), stream, d_step_pos);
                    launch_qsa_attn_kv_indexed(
                        d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                        d_qsa_map, max_sel_cap, d_qsa_nsel,
                        d_sp_att, B, H_q, H_kv, D_sp, stream);
                    gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                    cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                    run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                    gemm_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden, B);
                    cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                               cfg.moe.n_experts, cfg.moe.n_active,
                                               cfg.moe.norm_topk, B, stream);
                    CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    if (fuse_shexp_graph) {
                        CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                        emit_shexp_ops(db, B);
                    }
                });
            }
            sp_i++;
            if (profile_enabled && save_spec_snaps) bp_attn += t_ba.ms();
            if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
        } else {
            if (db.is_linear) {
                run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                const bool preq_gdn = (B <= kMaxLogitsBatch) &&
                                      (db.attn_qkv_gate.soa_qs || db.ssm_beta_alpha.soa_qs) &&
                                      (hidden <= 8192u) && ((hidden & 31u) == 0u);
                if (preq_gdn) {
                    cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                    gemm_dt_preq(db.attn_qkv_gate, d_cur_q8_1, d_cur, d_gdn_proj, conv_dim + value_dim, hidden, B);
                } else {
                    gemm_dt(db.attn_qkv_gate, d_cur, d_gdn_proj, conv_dim + value_dim, hidden, B);
                }
                cu::launch_gdn_conv_silu_batch(
                    d_gdn_proj, db.ssm_conv1d, d_gdn_conv[lin_i],
                    d_gdn_qkv, conv_dim, conv_dim + value_dim,
                    cfg.linear.conv_kernel, B, stream,
                    save_spec_snaps ? d_gdn_conv_snaps[lin_i] : nullptr,
                    save_spec_snaps ? gdn_conv_floats : 0u);
                if (preq_gdn) {
                    gemm_dt_preq(db.ssm_beta_alpha, d_cur_q8_1, d_cur, d_gdn_ba, 2 * H_v, hidden, B);
                } else {
                    gemm_dt(db.ssm_beta_alpha, d_cur, d_gdn_ba, 2 * H_v, hidden, B);
                }
                if (save_spec_snaps && B >= 3) {
                    CUDA_OK(cudaMemcpyAsync(d_gdn_qkv_save[lin_i], d_gdn_qkv + conv_dim,
                                            size_t(B - 2) * conv_dim * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream));
                    CUDA_OK(cudaMemcpyAsync(d_gdn_ba_save[lin_i], d_gdn_ba + 2 * H_v,
                                            size_t(B - 2) * 2 * H_v * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream));
                }
                cu::launch_gdn_recurrent_gated_batch(
                    d_gdn_qkv, d_gdn_proj, conv_dim + value_dim, conv_dim,
                    d_gdn_ba, db.ssm_dt_bias, db.ssm_a, db.ssm_norm,
                    d_gdn_S[lin_i], d_gdn_att, H_k, H_v, K_lin, B, cfg.rms_eps, stream,
                    save_spec_snaps ? d_gdn_S_snap0[lin_i] : nullptr, nullptr);
                gemm_dt(db.ssm_out, d_gdn_att, d_sub_out, hidden, value_dim, B);
                lin_i++;
            } else {
                const bool preq_qsa = (B <= kMaxLogitsBatch) &&
                                      (db.idx_k_proj.soa_qs || db.idx_q_proj.soa_qs ||
                                       db.attn_q.soa_qs || db.attn_k.soa_qs || db.attn_v.soa_qs) &&
                                      (hidden <= 8192u) && ((hidden & 31u) == 0u);
                if (use_gspec) {
                    const bool chained = prev_had_cpu;
                    prev_had_cpu = false;
                    cudaGraphExec_t& gslot = chained ? g_spec_qsa_hc_chained[gbi][sp_i] : g_spec_qsa_hc[gbi][sp_i];
                    launch_or_capture(gslot, [&] {
                        if (chained) {
                            CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                                    cudaMemcpyHostToDevice, stream));
                            cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                        }
                        run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                        if (preq_qsa) {
                            cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                        }
                        if (db.idx_k_proj.ptr) {
                            gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                        }
                        if (db.idx_q_proj.ptr) {
                            gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                        }
                    });
                } else {
                    run_hc_mix_batch(db.hc_attn, d_res_hc, d_cur, d_inject, B);
                    if (preq_qsa) {
                        cu::launch_quantize_q8_1(d_cur, d_cur_q8_1, hidden, B, stream);
                    }
                    if (db.idx_k_proj.ptr) {
                        if (preq_qsa) gemm_dt_preq(db.idx_k_proj, d_cur_q8_1, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                        else gemm_dt(db.idx_k_proj, d_cur, d_idx_k_raw, idx_dim, hidden, B);
                    }
                }
                if (db.idx_k_proj.ptr) {
                    cu::launch_qsa_idx_tail_update_batch(
                        d_idx_k_raw, d_idx_raw_tail[sp_i], db.idx_k_norm,
                        d_idx_pool_q8[sp_i], idx_pool_row_bytes,
                        save_spec_snaps ? d_idx_tail_snaps[sp_i] : nullptr,
                        save_spec_snaps ? (size_t(pool_sz) * idx_dim) : 0u,
                        start_pos, B, idx_dim, pool_sz, cfg.sparse.rotary_dim,
                        cfg.sparse.rope_theta, cfg.rms_eps, stream);
                }

                auto emit_qsa_qkv = [&] {
                    if (use_gspec) {
                        launch_or_capture(g_spec_qsa_qkv[gbi][sp_i], [&] {
                            gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                            gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                            gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                        });
                    } else if (preq_qsa) {
                        gemm_dt_preq(db.attn_q, d_cur_q8_1, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                        gemm_dt_preq(db.attn_k, d_cur_q8_1, d_cur, d_sp_k, kv_dim, hidden, B);
                        gemm_dt_preq(db.attn_v, d_cur_q8_1, d_cur, d_sp_v, kv_dim, hidden, B);
                    } else {
                        gemm_dt(db.attn_q, d_cur, d_sp_qg, H_q * 2 * D_sp, hidden, B);
                        gemm_dt(db.attn_k, d_cur, d_sp_k, kv_dim, hidden, B);
                        gemm_dt(db.attn_v, d_cur, d_sp_v, kv_dim, hidden, B);
                    }
                };

                const uint32_t end_tok = start_pos + B;
                const bool fits_direct = (end_tok <= gpu_kv_cap) &&
                                         ((end_tok / pool_sz) <= max_k_pools || !db.idx_q_proj.ptr);
                if (fits_direct) {
                    emit_qsa_qkv();
                    cu::launch_qsa_qk_norm_rope_batch(
                        d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                        H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                        int32_t(start_pos), B, cfg.rms_eps, stream);
                    if (is_q4_kv) {
                        cu::launch_quantize_q4_0(
                            d_sp_k, d_k_direct_q8[sp_i] + size_t(start_pos) * kv_row_bytes,
                            B * kv_dim, stream);
                        cu::launch_quantize_q4_0(
                            d_sp_v, d_v_direct_q8[sp_i] + size_t(start_pos) * kv_row_bytes,
                            B * kv_dim, stream);
                    } else {
                        cu::launch_quantize_q8_0(
                            d_sp_k, d_k_direct_q8[sp_i] + size_t(start_pos) * kv_row_bytes,
                            B * kv_dim, stream);
                        cu::launch_quantize_q8_0(
                            d_sp_v, d_v_direct_q8[sp_i] + size_t(start_pos) * kv_row_bytes,
                            B * kv_dim, stream);
                    }
                    launch_qsa_attn_kv_causal_batch(
                        d_sp_q, d_sp_gate, d_k_direct_q8[sp_i], d_v_direct_q8[sp_i],
                        d_sp_att, start_pos, B, H_q, H_kv, D_sp, stream);
                } else if (db.idx_q_proj.ptr && B <= kMaxLogitsBatch) {
                    // OVERLAPPED 100% GPU-Autonomous 256K QSA for MTP verify (B <= 8):
                    //   1) Fused Score+Histogram + Top-K/Union -> record qsa_ev
                    //   2) copy_stream runs VRAM pool-cache plan + gather_hist CONCURRENTLY with attn_q/k/v!
                    //   3) stream runs attn_q/k/v + qk_norm_rope + quantize_to_paged -> wait qsa_copy_ev -> tail + GQA-8!
                    if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                    ensure_kv_pages_mapped(sp_i, start_pos + B - 1);
                    if (!use_gspec) {
                        if (preq_qsa) gemm_dt_preq(db.idx_q_proj, d_cur_q8_1, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                        else gemm_dt(db.idx_q_proj, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                    }
                    const uint32_t max_np = (start_pos + B) / pool_sz;
                    const uint32_t hist_pool_lim = start_pos / pool_sz;
                    const uint32_t max_u = std::min<uint32_t>(max_np, B * max_k_pools);
                    cu::launch_qsa_indexer_score_and_topk_union_gpu(
                        d_idx_q, db.idx_q_norm, d_idx_pool_q8[sp_i], d_idx_scores,
                        max_pools, max_np, start_pos, pool_sz, B,
                        idx_h, idx_dim, cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                        max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                        d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                        d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                        d_u_info, stream);
                    CUDA_OK(cudaEventRecord(qsa_ev, stream));

                    CUDA_OK(cudaStreamWaitEvent(copy_stream, qsa_ev, 0));
                    cu::launch_qsa_cache_plan_and_gather_hist(
                        d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                        d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                        d_k_direct_q8[sp_i], d_v_direct_q8[sp_i],
                        d_kv_cache_tags[sp_i], kv_cache_n_pools,
                        max_u, hist_pool_lim, pool_sz, uint32_t(kv_row_bytes), copy_stream);
                    CUDA_OK(cudaEventRecord(qsa_copy_ev, copy_stream));
                    (void)cudaStreamQuery(copy_stream);

                    emit_qsa_qkv();
                    cu::launch_qsa_qk_norm_rope_batch(
                        d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                        H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                        int32_t(start_pos), B, cfg.rms_eps, stream);
                    launch_quantize_kv_to_paged(
                        d_sp_k, d_sp_v, d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                        start_pos, kv_dim, B, stream);

                    CUDA_OK(cudaStreamWaitEvent(stream, qsa_copy_ev, 0));
                    cu::launch_qsa_gather_mapped_tail(
                        d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                        d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                        hist_pool_lim, pool_sz, uint32_t(kv_row_bytes), stream);
                    launch_qsa_attn_kv_indexed(
                        d_sp_q, d_sp_gate, d_k_sel_q8, d_v_sel_q8,
                        d_qsa_map, max_sel_cap, d_qsa_nsel,
                        d_sp_att, B, H_q, H_kv, D_sp, stream);
                } else {
                    // 100% GPU-Autonomous 256K QSA for large-batch prefill (B <= max_batch) or no-indexer test
                    if (!kv_direct_mirrored) mirror_direct_kv_to_ram();
                    ensure_kv_pages_mapped(sp_i, start_pos + B - 1);
                    emit_qsa_qkv();
                    cu::launch_qsa_qk_norm_rope_batch(
                        d_sp_qg, d_sp_k, db.attn_q_norm, db.attn_k_norm, d_sp_q, d_sp_gate,
                        H_q, H_kv, D_sp, cfg.sparse.rotary_dim, cfg.sparse.rope_theta,
                        int32_t(start_pos), B, cfg.rms_eps, stream);
                    launch_quantize_kv_to_paged(
                        d_sp_k, d_sp_v, d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                        start_pos, kv_dim, B, stream);
                    if (db.idx_q_proj.ptr) {
                        gemm_dt(db.idx_q_proj, d_cur, d_idx_q, idx_h * idx_dim, hidden, B);
                        if (all_kv_pages_vram(sp_i, start_pos + B - 1) &&
                            D_sp == 256u && H_q == H_kv * 8u && idx_h == 4u && idx_dim == 128u) {
                            cu::launch_qsa_prefill_paged_direct(
                                d_idx_q, db.idx_q_norm, d_idx_pool_q8[sp_i],
                                d_sp_q, d_sp_gate,
                                d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                                d_sp_att,
                                start_pos, B, pool_sz, max_k_pools,
                                idx_h, idx_dim, H_q, H_kv, D_sp,
                                uint32_t(kv_row_bytes),
                                cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                                stream, is_q4_kv);
                        } else {
                            for (uint32_t t0 = 0; t0 < B; t0 += kMaxLogitsBatch) {
                                const uint32_t cb = std::min<uint32_t>(kMaxLogitsBatch, B - t0);
                                const uint32_t s_pos = start_pos + t0;
                                const uint32_t max_np = (s_pos + cb) / pool_sz;
                                cu::launch_qsa_indexer_score_and_topk_union_gpu(
                                    d_idx_q + size_t(t0) * idx_h * idx_dim, db.idx_q_norm,
                                    d_idx_pool_q8[sp_i], d_idx_scores, max_pools, max_np,
                                    s_pos, pool_sz, cb, idx_h, idx_dim,
                                    cfg.sparse.rotary_dim, cfg.sparse.rope_theta, cfg.rms_eps,
                                    max_k_pools, max_kp_stride, kMaxTopkTies, max_sel_cap,
                                    d_topk_counts, d_topk_gt, d_topk_tie_idx, d_topk_tie_val,
                                    d_pool_to_u, d_union_pools, d_qsa_map, d_qsa_nsel,
                                    d_u_info, stream);
                                const uint32_t max_u = std::min<uint32_t>(max_np, cb * max_k_pools);
                                cu::launch_qsa_gather_mapped(
                                    d_ram_k_ptrs[sp_i], d_ram_v_ptrs[sp_i],
                                    d_union_pools, d_u_info, d_k_sel_q8, d_v_sel_q8,
                                    max_u, pool_sz, uint32_t(kv_row_bytes), stream);
                                launch_qsa_attn_kv_indexed(
                                    d_sp_q + size_t(t0) * H_q * D_sp,
                                    d_sp_gate + size_t(t0) * H_q * D_sp,
                                    d_k_sel_q8, d_v_sel_q8,
                                    d_qsa_map, max_sel_cap, d_qsa_nsel,
                                    d_sp_att + size_t(t0) * H_q * D_sp,
                                    cb, H_q, H_kv, D_sp, stream);
                            }
                        }
                    } else {
                        // Fallback only for synthetic unit-test models without QSA indexer
                        CUDA_OK(cudaStreamSynchronize(stream));
                        for (uint32_t t = 0; t < B; t++) {
                            const uint32_t n_sel = std::min(start_pos + t + 1, max_sel_cap);
                            for (uint32_t j = 0; j < n_sel; j++) {
                                const size_t doff = size_t(j) * kv_row_bytes;
                                copy_kv_row_to_host(sp_i, j, h_k_sel_q8 + doff, h_v_sel_q8 + doff);
                            }
                            CUDA_OK(cudaMemcpyAsync(d_k_sel_q8, h_k_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                    cudaMemcpyHostToDevice, stream));
                            CUDA_OK(cudaMemcpyAsync(d_v_sel_q8, h_v_sel_q8, size_t(n_sel) * kv_row_bytes,
                                                    cudaMemcpyHostToDevice, stream));
                            launch_qsa_attn_kv(d_sp_q + size_t(t) * H_q * D_sp,
                                               d_sp_gate + size_t(t) * H_q * D_sp,
                                               d_k_sel_q8, d_v_sel_q8,
                                               d_sp_att + size_t(t) * H_q * D_sp,
                                               n_sel, H_q, H_kv, D_sp, stream);
                        }
                    }
                }

                sp_i++;
            }

            if (use_gspec) {
                launch_or_capture(g_spec_qsa_ffn_pre[gbi][il], [&] {
                    if (!db.is_linear) {
                        gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                    }
                    cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                    run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                    gemm_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden, B);
                    cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                               cfg.moe.n_experts, cfg.moe.n_active,
                                               cfg.moe.norm_topk, B, stream);
                    CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                    if (fuse_shexp_graph) {
                        CUDA_OK(cudaEventRecordWithFlags(router_ev, stream, cudaEventRecordExternal));
                        emit_shexp_ops(db, B);
                    }
                });
                if (profile_enabled && save_spec_snaps) bp_attn += t_ba.ms();
                if (!fuse_shexp_graph) CUDA_OK(cudaEventRecord(router_ev, stream));
            } else {
                if (!db.is_linear) {
                    gemm_dt(db.attn_output, d_sp_att, d_sub_out, hidden, H_q * D_sp, B);
                }
                cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                if (profile_enabled && save_spec_snaps) bp_attn += t_ba.ms();

                run_hc_mix_batch(db.hc_ffn, d_res_hc, d_cur, d_inject, B);
                gemm_dt(db.ffn_gate_inp, d_cur, d_router_logits, cfg.moe.n_experts, hidden, B);
                cu::launch_moe_route_batch(d_router_logits, d_top_idx, d_top_w,
                                           cfg.moe.n_experts, cfg.moe.n_active,
                                           cfg.moe.norm_topk, B, stream);
                const bool can_wmma_prefill = ((hidden & 255u) == 0u) &&
                                              ((cfg.moe.expert_ff & 255u) == 0u) &&
                                              is_wmma_moe_type(b.ffn_gate_exps.type) &&
                                              is_wmma_moe_type(b.ffn_up_exps.type) &&
                                              is_wmma_moe_type(b.ffn_down_exps.type);
                const bool layer_all_vram_prefill = (B >= 16u) &&
                                                    (moe_cache[il].n_slots >= cfg.moe.n_experts) &&
                                                    (moe_cache[il].next_free_slot >= cfg.moe.n_experts) &&
                                                    (moe_cache[il].d_pool != nullptr) &&
                                                    can_wmma_prefill &&
                                                    (cfg.moe.n_experts <= 256u) &&
                                                    (cfg.moe.n_active <= 8u);
                if (layer_all_vram_prefill) {
                    emit_shexp_ops(db, B);
                    if ((db.is_linear && !pending_promotes.empty()) || (il == 0u && defer_ple)) {
                        (void)cudaStreamQuery(stream);
                    }
                    if (db.is_linear) flush_pending_promotes();
                    if (il == 0u && defer_ple) {
                        Timer t_ple;
                        gather_ple_batch(toks, B, save_spec_snaps);
                        ple_pending = true;
                        if (profile_enabled && save_spec_snaps) bp_engram += t_ple.ms();
                    }
                    if (layer_prom_pending[il]) {
                        CUDA_OK(cudaStreamWaitEvent(stream, layer_prom_ev[il], 0));
                        layer_prom_pending[il] = false;
                    }
                    Timer t_bgm;
                    cu::launch_moe_gpu_wmma_grouped_dp(
                        moe_cache[il].d_pool, d_top_idx, d_top_w,
                        B, cfg.moe.n_experts, cfg.moe.n_active, db.exp_total_bytes,
                        b.ffn_gate_exps.type, db.exp_gate_bytes,
                        b.ffn_up_exps.type, db.exp_up_bytes,
                        b.ffn_down_exps.type,
                        d_cur, d_moe_act, d_sub_out,
                        hidden, cfg.moe.expert_ff, stream);
                    cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                    prev_had_cpu = false;
                    st.moe_hits += size_t(B) * cfg.moe.n_active;
                    if (profile_enabled) bp_gmoe += t_bgm.ms();
                    continue;
                }
                CUDA_OK(cudaMemcpyAsync(h_top_idx, d_top_idx, size_t(B) * cfg.moe.n_active * sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_top_w, d_top_w, size_t(B) * cfg.moe.n_active * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
                const bool layer_all_vram = (moe_cache[il].n_slots >= cfg.moe.n_experts) &&
                                            (moe_cache[il].next_free_slot >= cfg.moe.n_experts) &&
                                            (moe_cache[il].d_pool != nullptr);
                if (!(B >= 16u && layer_all_vram)) {
                    CUDA_OK(cudaMemcpyAsync(h_cur, d_cur, size_t(B) * hidden * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
                }
                CUDA_OK(cudaEventRecord(router_ev, stream));
            }
        }

        // Launch Batched Shared Expert if not already fused into Mega-Graph
        if (use_gspec) {
            if (!fuse_shexp_graph) {
                launch_or_capture(g_spec_shexp[gbi][il], [&] { emit_shexp_ops(db, B); });
            }
        } else {
            emit_shexp_ops(db, B);
        }

        // Kick WDDM immediately so GPU runs Mega-Graph concurrently with CPU shadow work!
        if ((db.is_linear && !pending_promotes.empty()) || (il == 0u && defer_ple)) {
            (void)cudaStreamQuery(stream);
        }
        // Hide deferred async promotions & Layer 1 Engram gather inside router_wait shadow!
        if (db.is_linear) flush_pending_promotes();
        if (il == 0u && defer_ple) {
            Timer t_ple;
            gather_ple_batch(toks, B, save_spec_snaps);
            ple_pending = true;
            if (profile_enabled && save_spec_snaps) bp_engram += t_ple.ms();
        }

        Timer t_brw;
        CUDA_OK(cudaEventSynchronize(router_ev));
        emb_copy_pending = false;
        if (profile_enabled) bp_router += t_brw.ms();

        Timer t_bgm;
        // Partition B * 8 active experts into GPU hits vs CPU misses
        auto& mc = moe_cache[il];
        const bool can_wmma_layer = ((hidden & 255u) == 0u) &&
                                    ((cfg.moe.expert_ff & 255u) == 0u) &&
                                    is_wmma_moe_type(b.ffn_gate_exps.type) &&
                                    is_wmma_moe_type(b.ffn_up_exps.type) &&
                                    is_wmma_moe_type(b.ffn_down_exps.type);
        const bool use_wmma_hits = (B >= 16u) && can_wmma_layer && (mc.n_slots <= 256u);
        uint32_t n_gpu_tasks = 0;
        uint8_t slot_hit_now[256] = {};
        cpu_tasks.clear();
        for (uint32_t t = 0; t < B; t++) {
            uint32_t nh = 0;
            for (uint32_t k = 0; k < cfg.moe.n_active; k++) {
                const uint32_t eid = h_top_idx[size_t(t) * cfg.moe.n_active + k];
                const float w = h_top_w[size_t(t) * cfg.moe.n_active + k];
                mc.freq[eid]++;
                int32_t slot = mc.n_slots > 0 ? mc.expert_to_slot[eid] : -1;
                if (slot >= 0) {
                    st.moe_hits++;
                    if (uint32_t(slot) < 256u) slot_hit_now[slot] = 1u;
                    const size_t soff = size_t(slot) * db.exp_total_bytes;
                    h_bt_task_tok[n_gpu_tasks] = t;
                    h_bt_task_off[n_gpu_tasks] = soff;
                    if (use_wmma_hits) hit_slot_buf[n_gpu_tasks] = uint16_t(slot);
                    const uint32_t idx8 = t * 8 + nh;
                    h_bt_tok_tid[idx8] = n_gpu_tasks;
                    h_bt_tok_off[idx8] = soff;
                    h_bt_tok_w[idx8] = w;
                    nh++;
                    n_gpu_tasks++;
                } else {
                    st.moe_misses++;
                    cpu_tasks.push_back({eid, t, w});
                }
            }
            h_bt_tok_nhits[t] = nh;
        }

        if (n_gpu_tasks > 0) {
            if (layer_prom_pending[il]) {
                CUDA_OK(cudaStreamWaitEvent(stream, layer_prom_ev[il], 0));
                layer_prom_pending[il] = false;
            }
            bool launched_wmma = false;
            if (use_wmma_hits) {
                uint32_t slot_cnt[256] = {};
                for (uint32_t i = 0; i < n_gpu_tasks; i++) slot_cnt[hit_slot_buf[i]]++;
                uint32_t slot_cur[256];
                uint32_t ns = 0;
                uint32_t n_tiles = 0;
                uint32_t off = 0;
                for (uint32_t sl = 0; sl < mc.n_slots; sl++) {
                    const uint32_t cnt = slot_cnt[sl];
                    if (cnt == 0u) continue;
                    slot_cur[sl] = off;
                    n_tiles += (cnt + cu::kMoeWmmaTileM - 1u) / cu::kMoeWmmaTileM;
                    off += cnt;
                    ns++;
                }
                if (n_tiles <= 1024u) {
                    auto align16 = [](size_t n) -> size_t { return (n + 15u) & ~size_t(15u); };
                    const size_t off_slot = 0u;
                    const size_t off_tiles = align16(off_slot + size_t(ns) * sizeof(size_t));
                    const size_t off_toks = align16(off_tiles + size_t(n_tiles) * sizeof(cu::MoeWmmaTile));
                    const size_t off_w = align16(off_toks + size_t(n_gpu_tasks) * sizeof(uint32_t));
                    const size_t meta_bytes = off_w + size_t(n_gpu_tasks) * sizeof(float);

                    auto* h_slot = reinterpret_cast<size_t*>(h_wmma_meta + off_slot);
                    auto* h_tiles = reinterpret_cast<cu::MoeWmmaTile*>(h_wmma_meta + off_tiles);
                    auto* h_toks = reinterpret_cast<uint32_t*>(h_wmma_meta + off_toks);
                    auto* h_w = reinterpret_cast<float*>(h_wmma_meta + off_w);

                    uint32_t si = 0u, ti = 0u;
                    for (uint32_t sl = 0; sl < mc.n_slots; sl++) {
                        const uint32_t cnt = slot_cnt[sl];
                        if (cnt == 0u) continue;
                        const uint32_t base_off = slot_cur[sl];
                        h_slot[si] = size_t(sl) * db.exp_total_bytes;
                        for (uint32_t j = 0; j < cnt; j += cu::kMoeWmmaTileM) {
                            h_tiles[ti++] = cu::MoeWmmaTile{
                                si, base_off + j, std::min<uint32_t>(cu::kMoeWmmaTileM, cnt - j)};
                        }
                        si++;
                    }
                    for (uint32_t t = 0; t < B; t++) {
                        const uint32_t nh = h_bt_tok_nhits[t];
                        for (uint32_t k = 0; k < nh; k++) {
                            const uint32_t idx8 = t * 8u + k;
                            const uint32_t tid = h_bt_tok_tid[idx8];
                            const uint32_t dst = slot_cur[hit_slot_buf[tid]]++;
                            h_toks[dst] = t;
                            h_w[dst] = h_bt_tok_w[idx8];
                        }
                    }
                    CUDA_OK(cudaMemcpyAsync(d_wmma_meta, h_wmma_meta, meta_bytes,
                                            cudaMemcpyHostToDevice, stream));
                    cu::launch_moe_gpu_wmma_grouped(
                        mc.d_pool,
                        reinterpret_cast<const size_t*>(d_wmma_meta + off_slot),
                        reinterpret_cast<const cu::MoeWmmaTile*>(d_wmma_meta + off_tiles), n_tiles,
                        reinterpret_cast<const uint32_t*>(d_wmma_meta + off_toks),
                        reinterpret_cast<const float*>(d_wmma_meta + off_w),
                        b.ffn_gate_exps.type, db.exp_gate_bytes,
                        b.ffn_up_exps.type, db.exp_up_bytes,
                        b.ffn_down_exps.type,
                        d_cur, d_moe_act, d_sub_out,
                        hidden, cfg.moe.expert_ff, stream);
                    launched_wmma = true;
                }
            }
            if (!launched_wmma) {
                const void* d_x_preq = (B <= kMaxLogitsBatch && hidden <= 8192u && (hidden & 31u) == 0u)
                    ? d_cur_q8_1 : nullptr;
                if (B <= kMaxLogitsBatch && n_gpu_tasks <= 64u && use_grouped_gpu_moe) {
                    // Slot-grouped zero-memcpy GPU MoE: reads each shared VRAM expert ONCE across all B tokens!
                    cu::GpuGroupedHitBatch gb;
                    for (uint32_t t = 0; t < B; t++) {
                        const uint32_t nh = h_bt_tok_nhits[t];
                        for (uint32_t k = 0; k < nh; k++) {
                            const uint32_t idx8 = t * 8 + k;
                            const size_t soff = h_bt_tok_off[idx8];
                            const float w = h_bt_tok_w[idx8];
                            uint32_t si = 0;
                            while (si < gb.n_slots && gb.slot_off[si] != soff) si++;
                            if (si == gb.n_slots) {
                                gb.slot_off[si] = soff;
                                gb.slot_n_toks[si] = 0;
                                gb.n_slots++;
                            }
                            const uint32_t p = gb.slot_n_toks[si]++;
                            gb.slot_tok[si * 8u + p] = uint8_t(t);
                            gb.slot_w[si * 8u + p] = w;
                        }
                    }
                    cu::launch_moe_gpu_hits_grouped(
                        mc.d_pool, gb,
                        b.ffn_gate_exps.type, db.exp_gate_bytes,
                        b.ffn_up_exps.type, db.exp_up_bytes,
                        b.ffn_down_exps.type,
                        d_cur, d_moe_act, d_sub_out,
                        hidden, cfg.moe.expert_ff, stream, d_x_preq, true);
                } else if (B <= kMaxLogitsBatch && n_gpu_tasks <= 64u) {
                    // ZERO-MEMCPY fast path for MTP verify (B=2..8): pass by value!
                    cu::GpuSmallHitBatch sb;
                    sb.n_tasks = n_gpu_tasks;
                    for (uint32_t i = 0; i < n_gpu_tasks; i++) {
                        sb.task_tok[i] = h_bt_task_tok[i];
                        sb.task_off[i] = h_bt_task_off[i];
                    }
                    for (uint32_t t = 0; t < B; t++) {
                        sb.tok_n_hits[t] = h_bt_tok_nhits[t];
                        for (uint32_t k = 0; k < h_bt_tok_nhits[t]; k++) {
                            const uint32_t idx8 = t * 8 + k;
                            sb.tok_tid[idx8] = h_bt_tok_tid[idx8];
                            sb.tok_off[idx8] = h_bt_tok_off[idx8];
                            sb.tok_w[idx8] = h_bt_tok_w[idx8];
                        }
                    }
                    cu::launch_moe_gpu_hits_small(
                        mc.d_pool, sb,
                        b.ffn_gate_exps.type, db.exp_gate_bytes,
                        b.ffn_up_exps.type, db.exp_up_bytes,
                        b.ffn_down_exps.type,
                        d_cur, d_moe_act, d_sub_out,
                        hidden, cfg.moe.expert_ff, B, stream, d_x_preq);
                } else {
                    CUDA_OK(cudaMemcpyAsync(d_bt_task_tok, h_bt_task_tok, n_gpu_tasks * sizeof(uint32_t),
                                            cudaMemcpyHostToDevice, stream));
                    CUDA_OK(cudaMemcpyAsync(d_bt_task_off, h_bt_task_off, n_gpu_tasks * sizeof(size_t),
                                            cudaMemcpyHostToDevice, stream));
                    CUDA_OK(cudaMemcpyAsync(d_bt_tok_nhits, h_bt_tok_nhits, B * sizeof(uint32_t),
                                            cudaMemcpyHostToDevice, stream));
                    CUDA_OK(cudaMemcpyAsync(d_bt_tok_tid, h_bt_tok_tid, B * 8 * sizeof(uint32_t),
                                            cudaMemcpyHostToDevice, stream));
                    CUDA_OK(cudaMemcpyAsync(d_bt_tok_off, h_bt_tok_off, B * 8 * sizeof(size_t),
                                            cudaMemcpyHostToDevice, stream));
                    CUDA_OK(cudaMemcpyAsync(d_bt_tok_w, h_bt_tok_w, B * 8 * sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
                    cu::launch_moe_gpu_hits_batch(
                        mc.d_pool, d_bt_task_tok, d_bt_task_off, n_gpu_tasks,
                        d_bt_tok_nhits, d_bt_tok_tid, d_bt_tok_off, d_bt_tok_w,
                        b.ffn_gate_exps.type, db.exp_gate_bytes,
                        b.ffn_up_exps.type, db.exp_up_bytes,
                        b.ffn_down_exps.type,
                        d_cur, d_moe_act, d_sub_out,
                        hidden, cfg.moe.expert_ff, B, stream);
                }
            }
        }
        if (profile_enabled && save_spec_snaps) bp_gmoe += t_bgm.ms();

        // Force Windows WDDM command buffer flush so GPU runs shexp + gpu_moe CONCURRENTLY with CPU MoE!
        if (!cpu_tasks.empty()) (void)cudaStreamQuery(stream);

        if (!cpu_tasks.empty()) {
            Timer t_bcm;
            bool has_cpu_out = true;
            bool ran_offload = false;
            const bool try_offload = (B >= 64u) && (prefill_offload_min > 0u) &&
                                     offload_worker_.joinable() && (d_offload_buf[0] != nullptr) &&
                                     can_wmma_layer && (cfg.moe.n_experts <= 256u);
            if (try_offload) {
                uint32_t miss_cnt[256] = {};
                for (const auto& tk : cpu_tasks) miss_cnt[tk.expert_id]++;
                offload_eids_buf.clear();
                if (!prefill_offload_auto) {
                    for (uint32_t e = 0; e < cfg.moe.n_experts; e++) {
                        if (miss_cnt[e] >= prefill_offload_min) offload_eids_buf.push_back(e);
                    }
                    if (!offload_eids_buf.empty()) {
                        std::sort(offload_eids_buf.begin(), offload_eids_buf.end(),
                                  [&](uint32_t a, uint32_t c) { return miss_cnt[a] > miss_cnt[c]; });
                    }
                } else {
                    // Dynamic equilibrium CPU vs PCIe-GPU split per layer (byte-size & quant-aware)
                    const bool is_iq3 = (b.ffn_gate_exps.type == GGML_IQ3_S);
                    const float cpu_base = is_iq3 ? 0.055f : 0.045f;
                    const float cpu_per_tok = is_iq3 ? 0.0085f : 0.0065f;
                    const float pcie_per_exp = float(db.exp_total_bytes) * (1.0f / 11.8e6f) + 0.008f;
                    float est_cpu_ms = 0.0f;
                    for (uint32_t e = 0; e < cfg.moe.n_experts; e++) {
                        const uint32_t cnt = miss_cnt[e];
                        if (cnt > 0u) {
                            est_cpu_ms += cpu_base + cpu_per_tok * float(cnt);
                            if (cnt >= 8u) offload_eids_buf.push_back(e);
                        }
                    }
                    if (!offload_eids_buf.empty()) {
                        std::sort(offload_eids_buf.begin(), offload_eids_buf.end(),
                                  [&](uint32_t a, uint32_t c) { return miss_cnt[a] > miss_cnt[c]; });
                        float est_off_ms = 0.0f;
                        size_t n_pick = 0;
                        while (n_pick < offload_eids_buf.size() && est_off_ms + pcie_per_exp < est_cpu_ms) {
                            const uint32_t e = offload_eids_buf[n_pick];
                            est_off_ms += pcie_per_exp;
                            est_cpu_ms -= (cpu_base + cpu_per_tok * float(miss_cnt[e]));
                            n_pick++;
                        }
                        offload_eids_buf.resize(n_pick);
                    }
                }
                if (!offload_eids_buf.empty()) {
                    int32_t eid_to_idx[256];
                    std::fill(eid_to_idx, eid_to_idx + cfg.moe.n_experts, -1);
                    const uint32_t n_off = uint32_t(offload_eids_buf.size());
                    offload_cnt_buf.resize(n_off);
                    offload_off_buf.resize(n_off);
                    uint32_t total_off_tk = 0;
                    bool meta_ok = true;
                    for (uint32_t i = 0; i < n_off; i++) {
                        const uint32_t e = offload_eids_buf[i];
                        eid_to_idx[e] = int32_t(i);
                        offload_off_buf[i] = total_off_tk;
                        offload_cnt_buf[i] = miss_cnt[e];
                        total_off_tk += miss_cnt[e];
                    }
                    for (uint32_t c0 = 0; c0 < n_off; c0 += kOffloadExps) {
                        const uint32_t n_ce = std::min<uint32_t>(kOffloadExps, n_off - c0);
                        uint32_t ch_tk = 0, ch_tiles = 0;
                        for (uint32_t s = 0; s < n_ce; s++) {
                            const uint32_t cnt = offload_cnt_buf[c0 + s];
                            ch_tk += cnt;
                            ch_tiles += (cnt + cu::kMoeWmmaTileM - 1u) / cu::kMoeWmmaTileM;
                        }
                        if (ch_tk > max_batch * kOffloadExps || ch_tiles > kOffloadMaxTiles) {
                            meta_ok = false;
                            break;
                        }
                    }
                    if (meta_ok) {
                        offload_toks_buf.resize(total_off_tk);
                        offload_w_buf.resize(total_off_tk);
                        uint32_t cur_off[256];
                        for (uint32_t i = 0; i < n_off; i++) cur_off[i] = offload_off_buf[i];
                        cpu_light_tasks_buf.clear();
                        for (const auto& tk : cpu_tasks) {
                            const int32_t oi = eid_to_idx[tk.expert_id];
                            if (oi >= 0) {
                                const uint32_t p = cur_off[oi]++;
                                offload_toks_buf[p] = tk.tok_idx;
                                offload_w_buf[p] = tk.weight;
                            } else {
                                cpu_light_tasks_buf.push_back(tk);
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(offload_mtx_);
                            offload_job_ = OffloadJob{
                                il, n_off,
                                offload_eids_buf.data(), offload_off_buf.data(), offload_cnt_buf.data(),
                                offload_toks_buf.data(), offload_w_buf.data(),
                                b.ffn_gate_exps.type, b.ffn_up_exps.type, b.ffn_down_exps.type,
                                db.exp_gate_bytes, db.exp_up_bytes, db.exp_down_bytes, db.exp_total_bytes,
                                hidden, cfg.moe.expert_ff
                            };
                            offload_err_ = nullptr;
                            offload_busy_ = true;
                        }
                        offload_cv_.notify_one();

                        has_cpu_out = !cpu_light_tasks_buf.empty();
                        Timer t_cl;
                        if (has_cpu_out) {
                            moe_cpu_experts_batch(
                                cpu_light_tasks_buf.data(), uint32_t(cpu_light_tasks_buf.size()), B,
                                b.ffn_gate_exps.data, b.ffn_gate_exps.type,
                                b.ffn_up_exps.data, b.ffn_up_exps.type,
                                b.ffn_down_exps.data, b.ffn_down_exps.type,
                                h_cur, h_cpu_y, hidden, cfg.moe.expert_ff, &pool);
                        }
                        if (profile_enabled && B >= 32) bp_cpu_light += t_cl.ms();

                        Timer t_ow;
                        std::exception_ptr worker_err = nullptr;
                        {
                            std::unique_lock<std::mutex> lk(offload_mtx_);
                            offload_cv_.wait(lk, [&] { return !offload_busy_; });
                            worker_err = offload_err_;
                            offload_err_ = nullptr;
                        }
                        if (profile_enabled && B >= 32) {
                            bp_off_wait += t_ow.ms();
                            bp_off_exps += n_off;
                        }
                        if (worker_err) std::rethrow_exception(worker_err);
                        ran_offload = true;
                    }
                }
            }
            if (!ran_offload && B >= 2u && B <= kMaxLogitsBatch &&
                !all_vram_trunk && use_pcie_split && d_pcie_miss_pool[0] != nullptr &&
                db.exp_total_bytes <= max_pcie_exp_bytes && cfg.moe.n_experts <= 256u) {
                // Double-buffered cost-equilibrium Hybrid CPU + PCIe miss split:
                // stream heaviest missed experts to GPU over PCIe concurrently while CPU
                // computes lighter missed experts, minimizing pack + max(pcie, cpu_rem).
                uint32_t miss_cnt[256] = {};
                uint32_t miss_eids[64] = {};
                uint32_t n_unique_misses = 0u;
                for (const auto& tk : cpu_tasks) {
                    if (miss_cnt[tk.expert_id] == 0u && n_unique_misses < 64u) {
                        miss_eids[n_unique_misses++] = tk.expert_id;
                    }
                    miss_cnt[tk.expert_id]++;
                }
                if (n_unique_misses >= 2u) {
                    std::sort(miss_eids, miss_eids + n_unique_misses,
                              [&](uint32_t a, uint32_t c) { return miss_cnt[a] > miss_cnt[c]; });
                    const bool is_iq3 = (b.ffn_gate_exps.type == GGML_IQ3_S);
                    const float cpu_base = is_iq3 ? 0.125f : 0.095f;
                    const float cpu_extra = is_iq3 ? 0.030f : 0.020f;
                    const float pack_ms = float(db.exp_total_bytes) * (1.0f / 45.0e6f);
                    const float pcie_xfer_ms = float(db.exp_total_bytes) * (1.0f / 12.8e6f) + 0.006f;
                    const float pcie_fixed = 0.022f;
                    float total_cpu_ms = 0.0f;
                    for (uint32_t i = 0u; i < n_unique_misses; i++) {
                        const uint32_t cnt = miss_cnt[miss_eids[i]];
                        total_cpu_ms += cpu_base + cpu_extra * float(cnt - 1u);
                    }
                    const uint32_t max_pick = std::min<uint32_t>(kPcieMissSlots, n_unique_misses);
                    float best_ms = total_cpu_ms;
                    uint32_t k_pcie = 0u;
                    float rem_cpu = total_cpu_ms;
                    for (uint32_t k = 1u; k <= max_pick; k++) {
                        const uint32_t cnt = miss_cnt[miss_eids[k - 1u]];
                        rem_cpu -= (cpu_base + cpu_extra * float(cnt - 1u));
                        const float est_pcie = pcie_fixed + float(k) * pcie_xfer_ms;
                        const float makespan = float(k) * pack_ms + std::max(est_pcie, rem_cpu);
                        if (makespan + 0.008f < best_ms) {
                            best_ms = makespan;
                            k_pcie = k;
                        }
                    }
                    if (k_pcie > 0u) {
                        const uint32_t bi = pcie_miss_buf_idx++ & (kPcieMissBufs - 1u);
                        if (pcie_miss_pending[bi]) {
                            CUDA_OK(cudaEventSynchronize(ev_pcie_miss[bi]));
                            pcie_miss_pending[bi] = false;
                        }
                        pack_experts_to_pinned(h_pcie_miss_stage[bi], miss_eids, k_pcie, b, db);

                        int32_t eid_to_slot[256];
                        std::fill(eid_to_slot, eid_to_slot + cfg.moe.n_experts, -1);
                        cu::GpuGroupedHitBatch pcie_batch;
                        pcie_batch.n_slots = k_pcie;
                        for (uint32_t s = 0u; s < k_pcie; s++) {
                            eid_to_slot[miss_eids[s]] = int32_t(s);
                            pcie_batch.slot_off[s] = size_t(s) * db.exp_total_bytes;
                            pcie_batch.slot_n_toks[s] = 0u;
                        }
                        cpu_light_tasks_buf.clear();
                        for (const auto& tk : cpu_tasks) {
                            const int32_t sl = eid_to_slot[tk.expert_id];
                            if (sl >= 0 && pcie_batch.slot_n_toks[sl] < 8u && tk.tok_idx < 8u) {
                                const uint32_t p = pcie_batch.slot_n_toks[sl]++;
                                pcie_batch.slot_tok[uint32_t(sl) * 8u + p] = uint8_t(tk.tok_idx);
                                pcie_batch.slot_w[uint32_t(sl) * 8u + p] = tk.weight;
                            } else {
                                cpu_light_tasks_buf.push_back(tk);
                            }
                        }

                        if (pcie_miss_done_pending[bi]) {
                            CUDA_OK(cudaStreamWaitEvent(copy_stream, ev_pcie_miss_done[bi], 0));
                            pcie_miss_done_pending[bi] = false;
                        }
                        const size_t copy_bytes = size_t(k_pcie) * db.exp_total_bytes;
                        CUDA_OK(cudaMemcpyAsync(d_pcie_miss_pool[bi], h_pcie_miss_stage[bi], copy_bytes,
                                                cudaMemcpyHostToDevice, copy_stream));
                        CUDA_OK(cudaEventRecord(ev_pcie_miss[bi], copy_stream));
                        pcie_miss_pending[bi] = true;
                        (void)cudaStreamQuery(copy_stream);

                        CUDA_OK(cudaStreamWaitEvent(stream, ev_pcie_miss[bi], 0));
                        const void* d_x_preq = (hidden <= 8192u && (hidden & 31u) == 0u)
                            ? d_cur_q8_1 : nullptr;
                        cu::launch_moe_gpu_hits_grouped(
                            d_pcie_miss_pool[bi], pcie_batch,
                            b.ffn_gate_exps.type, db.exp_gate_bytes,
                            b.ffn_up_exps.type, db.exp_up_bytes,
                            b.ffn_down_exps.type,
                            d_cur, d_moe_act, d_sub_out,
                            hidden, cfg.moe.expert_ff, stream, d_x_preq, true);
                        CUDA_OK(cudaEventRecord(ev_pcie_miss_done[bi], stream));
                        pcie_miss_done_pending[bi] = true;
                        (void)cudaStreamQuery(stream);

                        has_cpu_out = !cpu_light_tasks_buf.empty();
                        if (has_cpu_out) {
                            moe_cpu_experts_batch(
                                cpu_light_tasks_buf.data(), uint32_t(cpu_light_tasks_buf.size()), B,
                                b.ffn_gate_exps.data, b.ffn_gate_exps.type,
                                b.ffn_up_exps.data, b.ffn_up_exps.type,
                                b.ffn_down_exps.data, b.ffn_down_exps.type,
                                h_cur, h_cpu_y, hidden, cfg.moe.expert_ff, &pool);
                        }
                        ran_offload = true;
                    }
                }
            }
            if (!ran_offload) {
                moe_cpu_experts_batch(
                    cpu_tasks.data(), uint32_t(cpu_tasks.size()), B,
                    b.ffn_gate_exps.data, b.ffn_gate_exps.type,
                    b.ffn_up_exps.data, b.ffn_up_exps.type,
                    b.ffn_down_exps.data, b.ffn_down_exps.type,
                    h_cur, h_cpu_y, hidden, cfg.moe.expert_ff, &pool);
            }
            if (profile_enabled) bp_cpu_moe += t_bcm.ms();
            if (!has_cpu_out) {
                cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
                prev_had_cpu = false;
            } else {
                // Chain H2D(d_cpu_y) + hc_combine_add_batch into NEXT layer's (or head's) Mega-Graph!
                const bool can_chain_next = use_gspec && (
                    (il + 1 < cfg.n_layers) ||
                    (il + 1 == cfg.n_layers && compute_all_logits && !logits_out && mtp_ready));
                if (can_chain_next) {
                    prev_had_cpu = true;
                } else {
                    CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
                    cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                    prev_had_cpu = false;
                }
            }

            // Warm empty MoE cache slots (or deferred async copy_stream evictions during B<=4 MTP decode!)
            Timer t_bpr;
            if (ecfg.enable_dynamic_cache && mc.n_slots > 0) {
                if (mc.next_free_slot < mc.n_slots) {
                    uint32_t cand[256];
                    uint32_t nc = 0;
                    for (uint32_t e = 0; e < cfg.moe.n_experts; e++) {
                        if (mc.expert_to_slot[e] < 0 && mc.freq[e] >= 2) cand[nc++] = e;
                    }
                    std::sort(cand, cand + nc, [&](uint32_t a, uint32_t c) {
                        return mc.freq[a] > mc.freq[c];
                    });
                    for (uint32_t ci = 0; ci < nc && mc.next_free_slot < mc.n_slots; ci++) {
                        const uint32_t sl = mc.next_free_slot++;
                        if (B <= kMaxLogitsBatch) {
                            if (sl < 256u) slot_hit_now[sl] = 1u;
                            defer_promote_expert(il, cand[ci], sl, false);
                        } else {
                            upload_expert_to_slot(il, cand[ci], sl, true);
                        }
                        st.moe_promotions++;
                    }
                } else if (B <= kMaxLogitsBatch && ecfg.max_promotions_per_tok > 0u) {
                    const uint32_t prom_lim = (post_prefill_warm_steps > 0)
                        ? std::max<uint32_t>(ecfg.max_promotions_per_tok * 2u, 16u)
                        : std::min<uint32_t>(16u, ecfg.max_promotions_per_tok * 2u);
                    if (promotions_this_batch < prom_lim) {
                        uint32_t cand[64];
                        uint32_t nc = 0u;
                        uint8_t seen[256] = {};
                        for (const auto& tk : cpu_tasks) {
                            const uint32_t eid = tk.expert_id;
                            if (eid < 256u && !seen[eid] && mc.expert_to_slot[eid] < 0 && mc.freq[eid] >= 2u) {
                                seen[eid] = 1u;
                                if (nc < 64u) cand[nc++] = eid;
                            }
                        }
                        if (nc > 1u) {
                            std::sort(cand, cand + nc, [&](uint32_t a, uint32_t c) {
                                return mc.freq[a] > mc.freq[c];
                            });
                        }
                        // Cap to 1 promotion per warm layer so deep layers (10..39) never starve!
                        const uint32_t layer_cap = (post_prefill_warm_steps > 0) ? 2u : 1u;
                        uint32_t layer_proms = 0u;
                        for (uint32_t ci = 0u; ci < nc && layer_proms < layer_cap && promotions_this_batch < prom_lim; ci++) {
                            const uint32_t eid = cand[ci];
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
                                promotions_this_batch++;
                                layer_proms++;
                            }
                        }
                    }
                }
            }
            if (profile_enabled && save_spec_snaps) bp_prom += t_bpr.ms();
        } else {
            // FFN HC combine (100% GPU hits!)
            cu::launch_hc_combine_batch(d_res_hc, d_sub_out, d_inject, hc_cnt, hidden, B, stream);
            prev_had_cpu = false;
        }
    }

    if (mtp_ready && !prev_had_cpu && !saved_last_h) {
        if (compute_all_logits) {
            CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc,
                                    size_t(B) * hc_dim * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
        } else if (compute_last_logits) {
            CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc + size_t(B - 1) * hc_dim,
                                    size_t(hc_dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
            // Warm blk.40 MTP KV cache on the last min(B-1, 32) prompt tokens (attention-only, ~3ms ONCE!)
            // so MTP has full prompt context from token 0 of decode!
            const uint32_t warm_n = std::min<uint32_t>(B - 1, 32u);
            const uint32_t t_start = (B - 1) - warm_n;
            for (uint32_t ti = t_start; ti < B - 1; ti++) {
                const uint32_t kv_slot = mtp_kv_count % kMtpKvCap;
                const uint32_t kv_nsel = std::min<uint32_t>(mtp_kv_count + 1, kMtpKvCap);
                CUDA_OK(cudaMemcpyAsync(d_mtp_h_cur, d_res_hc + size_t(ti) * hc_dim,
                                        size_t(hc_dim) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
                step_mtp_token(toks[ti + 1], d_mtp_h_cur,
                               int32_t(start_pos + ti), kv_slot, kv_nsel, nullptr, false);
                mtp_kv_count++;
            }
        }
    }

    for (uint32_t t = 0; t < B; t++) {
        token_history.push_back(toks[t]);
        note_shortlist_token(toks[t]);
    }
    pos += B;
    maybe_decay_freq(B);

    if (profile_enabled && B >= 32) {
        CUDA_OK(cudaStreamSynchronize(stream));
        bp_tail = t_batch_all.ms();
        fprintf(stderr, "[batch profile B=%u pos=%u] total=%.1fms (%.1f tok/s) | gpu_wait=%.1fms | cpu_moe=%.1fms (cpu=%.1fms off_wait=%.1fms off_exps=%u)\n",
                B, pos, bp_tail, B * 1000.0 / bp_tail, bp_router, bp_cpu_moe, bp_cpu_light, bp_off_wait, bp_off_exps);
    } else if (profile_enabled && save_spec_snaps) {
        last_spec_gpu_wait_ms = bp_router;
        last_spec_cpu_moe_ms = bp_cpu_moe;
        last_spec_qsa_ms = bp_qsa;
        last_spec_trunk_ms = t_batch_all.ms();
        if (sp_cycles == 8) {
            fprintf(stderr,
                    "[B=%u pos=%u single-cyc breakdown] total=%.1fms | engram=%.2fms attn_launch=%.2fms qsa_gpu=%.2fms router_wait=%.2fms gmoe_launch=%.2fms cpu_moe=%.2fms prom=%.2fms\n",
                    B, pos, last_spec_trunk_ms, bp_engram, bp_attn, bp_qsa, bp_router, bp_gmoe, bp_cpu_moe, bp_prom);
        }
    }

    if (!compute_all_logits && !compute_last_logits) {
        flush_pending_promotes();
        return -1;
    }

    if (B <= kMaxLogitsBatch && post_prefill_warm_steps > 0) post_prefill_warm_steps--;

    if (compute_all_logits) {
        if (!logits_out && want_topk64 && B >= 2u && B <= kMaxLogitsBatch) {
            const bool chained = prev_had_cpu;
            cudaGraphExec_t& hslot = chained ? g_spec_head_topk_chained[B - 2] : g_spec_head_topk[B - 2];
            launch_or_capture(hslot, [&] {
                if (chained) {
                    CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
                    cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                    CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc,
                                            size_t(B) * hc_dim * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream));
                }
                run_hc_mix_batch(d_output_hc, d_res_hc, d_cur, nullptr, B);
                gemm_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden, B);
                cu::launch_topk64_batch(d_logits, d_topk64_vals, d_topk64_ids, cfg.vocab, B, stream);
                CUDA_OK(cudaMemcpyAsync(h_topk64_vals, d_topk64_vals, size_t(B) * 64u * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(h_topk64_ids, d_topk64_ids, size_t(B) * 64u * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
            });
            flush_pending_promotes();
            CUDA_OK(cudaStreamSynchronize(stream));
            emb_copy_pending = false;
            if (argmax_out) {
                for (uint32_t t = 0; t < B; t++) argmax_out[t] = h_topk64_ids[t * 64u];
            }
            return h_topk64_ids[(B - 1) * 64u];
        } else if (!logits_out && B >= 2u && B <= kMaxLogitsBatch) {
            const bool chained = prev_had_cpu;
            cudaGraphExec_t& hslot = chained ? g_spec_head_chained[B - 2] : g_spec_head[B - 2];
            launch_or_capture(hslot, [&] {
                if (chained) {
                    CUDA_OK(cudaMemcpyAsync(d_cpu_y, h_cpu_y, size_t(B) * hidden * sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
                    cu::launch_hc_combine_add_batch(d_res_hc, d_sub_out, d_cpu_y, d_inject, hc_cnt, hidden, B, stream);
                    CUDA_OK(cudaMemcpyAsync(d_last_h_trunk, d_res_hc,
                                            size_t(B) * hc_dim * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream));
                }
                run_hc_mix_batch(d_output_hc, d_res_hc, d_cur, nullptr, B);
                gemm_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden, B);
                cu::launch_argmax_batch(d_logits, d_argmax_id, cfg.vocab, B, stream);
                CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, B * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
            });
        } else {
            run_hc_mix_batch(d_output_hc, d_res_hc, d_cur, nullptr, B);
            gemm_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden, B);
            cu::launch_argmax_batch(d_logits, d_argmax_id, cfg.vocab, B, stream);
            CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, B * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            if (logits_out) {
                CUDA_OK(cudaMemcpyAsync(logits_out, d_logits, size_t(B) * cfg.vocab * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
            }
        }
        flush_pending_promotes();
        CUDA_OK(cudaStreamSynchronize(stream));
        emb_copy_pending = false;
        if (argmax_out) {
            for (uint32_t t = 0; t < B; t++) argmax_out[t] = h_argmax_id[t];
        }
        return h_argmax_id[B - 1];
    } else {
        // Only compute LM head for the final token (B - 1)!
        run_hc_mix(d_output_hc, d_res_hc + size_t(B - 1) * hc_dim, d_cur, nullptr);
        gemv_dt(d_output_weight, d_cur, d_logits, cfg.vocab, hidden);
        cu::launch_argmax(d_logits, d_argmax_id, cfg.vocab, stream);
        CUDA_OK(cudaMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream));
        if (logits_out) {
            CUDA_OK(cudaMemcpyAsync(logits_out, d_logits, size_t(cfg.vocab) * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
        }
        flush_pending_promotes();
        CUDA_OK(cudaStreamSynchronize(stream));
        emb_copy_pending = false;
        if (argmax_out) argmax_out[B - 1] = *h_argmax_id;
        return *h_argmax_id;
    }
}


// ---- Public wrapper ---------------------------------------------------------

int32_t Qwen4CudaEngine::prefill(const std::vector<int32_t>& tokens,
                                 bool reuse_prefix, float* logits_out,
                                 const std::function<void(size_t, size_t)>& progress_cb,
                                 bool compute_logits,
                                 const std::function<bool()>& should_abort) {
    F8_CHECK(!tokens.empty(), "prefill requires at least one token");
    size_t start = 0;
    if (reuse_prefix && !impl_->token_history.empty()) {
        size_t common = 0;
        const size_t lim = std::min(tokens.size(), impl_->token_history.size());
        while (common < lim && tokens[common] == impl_->token_history[common]) common++;
        if (common == impl_->token_history.size() && common < tokens.size()) {
            // Exact prefix match! Continue right where state already is!
            start = common;
        } else if (common == tokens.size() && common == impl_->token_history.size() && !compute_logits) {
            return -1;
        } else {
            impl_->reset_state();
        }
    } else {
        impl_->reset_state();
    }

    int32_t next_id = -1;
    const size_t total_new = tokens.size() - start;
    size_t i = start;
    while (i < tokens.size()) {
        if (should_abort && should_abort()) {
            CUDA_OK(cudaStreamSynchronize(impl_->stream));
            impl_->emb_copy_pending = false;
            impl_->ple_copy_pending = false;
            return -1;
        }
        const uint32_t chunk = uint32_t(std::min<size_t>(impl_->prefill_batch, tokens.size() - i));
        const bool is_last = (i + chunk == tokens.size());
        const bool want_logits = is_last && compute_logits;
        next_id = impl_->step_batch(tokens.data() + i, chunk, false, want_logits, nullptr,
                                    want_logits ? logits_out : nullptr);
        i += chunk;
        if (progress_cb) {
            CUDA_OK(cudaStreamSynchronize(impl_->stream));
            impl_->emb_copy_pending = false;
            impl_->ple_copy_pending = false;
            progress_cb(i - start, total_new);
        } else if (is_last && !want_logits) {
            CUDA_OK(cudaStreamSynchronize(impl_->stream));
            impl_->emb_copy_pending = false;
            impl_->ple_copy_pending = false;
        }
    }
    if (total_new >= 64) {
        impl_->rescale_moe_freq_after_prefill();
    }
    return next_id;
}

}  // namespace f8
