#pragma once
// CUDA quantized GEMV & fused op kernels for Qwen4-35B-A3B on RTX 4060 (sm_89).
// Native support for all 9 GGML types present in the GGUF:
//   F32, F16, BF16, Q8_0, Q4_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S.

#include <cstdint>
#include <cuda_runtime.h>

namespace f8::cu {

// Pre-allocate small internal CUDA scratch buffers once during engine init
// (ensures zero cudaMalloc inside CUDA graph capture!).
void prealloc_cuda_scratch();

// Quantize activation tensor X[B, in_cols] (in_cols % 32 == 0) into internal
// 40-byte Q8_1 blocks (float d, float s = d * sum(q), int32_t qs[8]) for __dp4a.
void launch_quantize_q8_1(const float* d_X, void* d_X_q8_1, uint32_t in_cols,
                          uint32_t B, cudaStream_t stream);

// Convert fp32 array [n] to fp16 [n] (vectorized float4 -> uint2 when aligned).
void launch_convert_f32_to_f16(const float* d_src, uint16_t* d_dst,
                               uint32_t n, cudaStream_t stream);

// SoA planar Q8_0 repack & __dp4a / WMMA GEMM (zero extra VRAM, 16B aligned int4 loads).
void launch_repack_q8_0_soa(const void* d_q8_0_src, int8_t* d_qs_dst,
                            uint16_t* d_scales_dst, uint32_t out_rows,
                            uint32_t in_cols, cudaStream_t stream);
void launch_gemm_q8_0_soa(const int8_t* d_qs, const uint16_t* d_scales,
                          const float* d_X, float* d_Y,
                          uint32_t out_rows, uint32_t in_cols, uint32_t B,
                          cudaStream_t stream, bool add_to_y = false,
                          float scale = 1.0f);
void launch_gemm_q8_0_soa_preq(const int8_t* d_qs, const uint16_t* d_scales,
                               const void* d_X_q8_1, float* d_Y,
                               uint32_t out_rows, uint32_t in_cols, uint32_t B,
                               cudaStream_t stream, bool add_to_y = false,
                               float scale = 1.0f);

// Planar 16B-aligned SoA Q6_K repack (chunked) & shared-memory Q8_1 __dp4a GEMV/GEMM.
// Zero extra VRAM (210 B/superblock: ql=128B, qh=64B, sc=16B, d=2B; in_cols % 256 == 0).
void launch_repack_q6_k_soa_chunk(const void* d_q6_k_src,
                                  uint8_t* d_ql_dst, uint8_t* d_qh_dst,
                                  int8_t* d_sc_dst, uint16_t* d_d_dst,
                                  uint32_t row_offset, uint32_t chunk_rows,
                                  uint32_t in_cols, cudaStream_t stream);
void launch_gemm_q6_k_soa(const uint8_t* d_ql, const uint8_t* d_qh,
                          const int8_t* d_sc, const uint16_t* d_d,
                          const float* d_X, float* d_Y,
                          uint32_t out_rows, uint32_t in_cols, uint32_t B,
                          cudaStream_t stream, bool add_to_y = false,
                          float scale = 1.0f);

// FR-Spec draft LM head (B=1): computes logits[0 .. n_prefix + *d_n_extra - 1]
// where [0..n_prefix) are contiguous rows 0..n_prefix-1 of SoA Q6_K output.weight,
// and [n_prefix..n_prefix+*d_n_extra) are indexed rows d_extra_ids[0..*d_n_extra-1].
// max_extra is the fixed upper bound on *d_n_extra so the grid size is static and
// 100% CUDA-Graph capture safe!
void launch_gemm_q6_k_soa_shortlist(
    const uint8_t* d_ql, const uint8_t* d_qh,
    const int8_t* d_sc, const uint16_t* d_d,
    const float* d_X, float* d_Y,
    uint32_t n_prefix,
    const uint32_t* d_extra_ids, const uint32_t* d_n_extra, uint32_t max_extra,
    uint32_t in_cols, cudaStream_t stream);

// Quantized matrix-vector multiply: y[out_rows] = W[out_rows, in_cols] @ x[in_cols]
// If add_to_y is true, computes y[r] = y[r] + scale * dot(W[r], x).
void launch_gemv_q(uint32_t ggml_type, const void* d_W, const float* d_x,
                   float* d_y, uint32_t out_rows, uint32_t in_cols,
                   cudaStream_t stream, bool add_to_y = false, float scale = 1.0f);

// Dequantize one row of a quantized tensor (e.g. token_embd) to fp32 on GPU.
void launch_dequant_row(uint32_t ggml_type, const void* d_row, float* d_out,
                        uint32_t k, cudaStream_t stream);

// Fused HC pre-mixer kernels:
//   1) rmsnorm per stream: xn[s, i] = rmsnorm(streams[s]) * norm_w[s, i]
//   2) scale_and_silu: lo[0..lr) = silu(lo * inv_hc), inject[0..hc) = lo[lr..lr+hc) * inv_hc
//   3) hc_mix_reduce: mixed[i] = mean_s(xn[s, i] * sigmoid(gate[s, i]))
//   4) hc_combine: streams[s, i] += block_out[i] * 2 * sigmoid(inject[s])
void launch_hc_rmsnorm(const float* d_streams, const float* d_norm_w, float* d_xn,
                       uint32_t hc, uint32_t hidden, float eps, cudaStream_t stream);
void launch_hc_lo_silu_split(float* d_lo, float* d_inject, uint32_t lr, uint32_t hc,
                             cudaStream_t stream);
void launch_hc_mix_reduce(const float* d_xn, const float* d_gate, float* d_mixed,
                          uint32_t hc, uint32_t hidden, cudaStream_t stream);
void launch_hc_combine(float* d_streams, const float* d_block_out, const float* d_inject,
                       uint32_t hc, uint32_t hidden, cudaStream_t stream);
void launch_hc_combine_add(float* d_streams, const float* d_block_out, const float* d_add,
                           const float* d_inject, uint32_t hc, uint32_t hidden, cudaStream_t stream);

// Gated DeltaNet (GDN) fused kernels:
//   1) causal depthwise conv1d (kernel=4, no bias) + silu, updating d_conv_state in place
//   2) beta/alpha -> beta = sigmoid(b), g = ssm_a * softplus(alpha + dt_bias)
//   3) fused L2-norm + q scale + GDN recurrent state update S[32,128,128] + output att
//      + per-head RMSNorm * ssm_norm * sigmoid(z)
void launch_gdn_conv_silu(const float* d_proj, const float* d_conv_w,
                          float* d_conv_state, float* d_qkv,
                          uint32_t conv_dim, uint32_t kernel, cudaStream_t stream);
void launch_gdn_recurrent_gated(const float* d_qkv, const float* d_z,
                                const float* d_ba, const float* d_dt_bias,
                                const float* d_ssm_a, const float* d_ssm_norm,
                                float* d_S, float* d_att,
                                uint32_t n_k_heads, uint32_t n_v_heads,
                                uint32_t head_dim, float eps, cudaStream_t stream);

// QSA Sparse Attention + K-Pool Indexer kernels:
//   1) split [q|gate], RMSNorm q & k, partial NeoX RoPE on q & k
//   2) push raw indexer key, pool-of-4 mean + RMSNorm + RoPE -> store fp16 pooled key in VRAM
//   3) score all n_pools fp16 pooled keys in VRAM (ReLU sum / sqrt(128))
//   4) GQA attention over gathered top-K KV (Q8_0 or F16) + output sigmoid(gate)
void launch_qsa_qk_norm_rope(const float* d_q_gate, float* d_k,
                             const float* d_q_norm, const float* d_k_norm,
                             float* d_q, float* d_gate,
                             uint32_t n_heads, uint32_t n_kv_heads,
                             uint32_t head_dim, uint32_t rotary_dim,
                             double theta, int32_t pos, float eps, cudaStream_t stream);

void launch_qsa_pool_key(const float* d_raw_k4, const float* d_k_norm,
                         uint16_t* d_pooled_fp16_dst, uint32_t idx_dim,
                         uint32_t pool_sz, uint32_t rotary_dim, double theta,
                         int32_t first_pos, float eps, cudaStream_t stream);

// Q8_0 pooled indexer keys (136 B/pool vs 256 B FP16 -> saves 75 MiB VRAM at 256K & 2x faster!)
void launch_qsa_pool_key_q8(const float* d_raw_k4, const float* d_k_norm,
                            void* d_pooled_q8_dst, uint32_t idx_dim,
                            uint32_t pool_sz, uint32_t rotary_dim, double theta,
                            int32_t first_pos, float eps, cudaStream_t stream);

void launch_qsa_indexer_score(float* d_iq, const float* d_q_norm,
                              const uint16_t* d_pooled_fp16, float* d_scores,
                              uint32_t n_pools, uint32_t idx_heads, uint32_t idx_dim,
                              uint32_t rotary_dim, double theta, int32_t pos,
                              float eps, cudaStream_t stream);

// Score B <= 8 tokens simultaneously against 256K Q8_0 pooled keys in ONE pass!
// d_scores has stride `scores_stride` (>= max_pools) per token.
// Optional `d_pos_ptr` overrides `start_pos` on GPU for 100% graphable sparse layers!
void launch_qsa_indexer_score_q8_batch(float* d_iq, const float* d_q_norm,
                                       const void* d_pooled_q8, float* d_scores,
                                       uint32_t scores_stride,
                                       uint32_t max_n_pools, uint32_t start_pos,
                                       uint32_t pool_sz, uint32_t B,
                                       uint32_t idx_heads, uint32_t idx_dim,
                                       uint32_t rotary_dim, double theta,
                                       float eps, cudaStream_t stream,
                                       const uint32_t* d_pos_ptr = nullptr);

// Batched Split-K Flash-Decoding over union-gathered Q8_0 or Q4_0 KV pool (B <= 8)!
// Token t (0..B-1) attends to `tok_n_sel[t]` KV rows indexed via `tok_kv_map[t * map_stride + j]`.
void launch_qsa_attn_q8_indexed(const float* d_q, const float* d_gate,
                                const void* d_k_union_q8, const void* d_v_union_q8,
                                const uint32_t* d_tok_kv_map, uint32_t map_stride,
                                const uint32_t* d_tok_n_sel,
                                float* d_att, uint32_t B,
                                uint32_t n_heads, uint32_t n_kv_heads,
                                uint32_t head_dim, cudaStream_t stream);
void launch_qsa_attn_q4_indexed(const float* d_q, const float* d_gate,
                                const void* d_k_union_q4, const void* d_v_union_q4,
                                const uint32_t* d_tok_kv_map, uint32_t map_stride,
                                const uint32_t* d_tok_n_sel,
                                float* d_att, uint32_t B,
                                uint32_t n_heads, uint32_t n_kv_heads,
                                uint32_t head_dim, cudaStream_t stream);

// Exact 2048-bin GPU histogram Top-K filter for 256K QSA indexer scores (>= 0).
// Writes counts[0] = n_gt (strictly above threshold bin, guaranteed <= k),
// counts[1] = n_tie (in threshold bin, capped at max_ties),
// d_gt_idx[0..n_gt), d_tie_idx[0..n_tie), d_tie_val[0..n_tie).
void launch_qsa_topk_filter(const float* d_scores, uint32_t n_pools, uint32_t k,
                            uint32_t* d_counts, uint32_t* d_gt_idx,
                            uint32_t* d_tie_idx, float* d_tie_val,
                            uint32_t max_ties, cudaStream_t stream);

// GQA attention over `n_sel` gathered Q8_0 or Q4_0 KV entries + sigmoid(gate) -> d_att[n_heads * head_dim].
void launch_qsa_attn_q8(const float* d_q, const float* d_gate,
                        const void* d_k_sel_q8, const void* d_v_sel_q8,
                        float* d_att, uint32_t n_sel,
                        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                        cudaStream_t stream);
void launch_qsa_attn_q8_dp(const float* d_q, const float* d_gate,
                           const void* d_k_sel_q8, const void* d_v_sel_q8,
                           float* d_att, const uint32_t* d_n_sel_ptr,
                           uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                           cudaStream_t stream);
void launch_qsa_attn_q4(const float* d_q, const float* d_gate,
                        const void* d_k_sel_q4, const void* d_v_sel_q4,
                        float* d_att, uint32_t n_sel,
                        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                        cudaStream_t stream);
void launch_qsa_attn_q4_dp(const float* d_q, const float* d_gate,
                           const void* d_k_sel_q4, const void* d_v_sel_q4,
                           float* d_att, const uint32_t* d_n_sel_ptr,
                           uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                           cudaStream_t stream);

// PLE (Engram) mixing kernel on GPU (takes dequantized ple_emb[2048]).
void launch_ple_mix(const float* d_key, const float* d_value,
                    const float* d_norm_key, const float* d_norm_query,
                    const float* d_norm_conv, const float* d_conv1d,
                    float* d_conv_state, float* d_res_hc,
                    uint32_t hc, uint32_t hidden, uint32_t kern, uint32_t dil,
                    float eps, cudaStream_t stream);
void launch_ple_mix_batch(const float* d_key, const float* d_value,
                          const float* d_norm_key, const float* d_norm_query,
                          const float* d_norm_conv, const float* d_conv1d,
                          float* d_conv_state, float* d_res_hc,
                          uint32_t hc, uint32_t hidden, uint32_t kern, uint32_t dil,
                          uint32_t B, float eps, cudaStream_t stream);

// Softmax + top-k router on GPU (n_experts=256, k=8).
void launch_moe_route(const float* d_logits, uint32_t* d_top_idx, float* d_top_w,
                      uint32_t n_experts, uint32_t k, bool norm_topk,
                      cudaStream_t stream);

// Fused SiLU(a) * b elementwise (for shared expert & GPU MoE experts).
void launch_silu_mul(float* d_a, const float* d_b, uint32_t n, cudaStream_t stream);

// Fused dot + sigmoid scale-add: y[i] += sigmoid(dot(w, x)) * sh_out[i]
void launch_shared_gate_add(const float* d_sh_gate_w, const float* d_x,
                            const float* d_sh_out, float* d_y, uint32_t hidden,
                            cudaStream_t stream);

// Add vector: y[i] += a[i]
void launch_vec_add(float* d_y, const float* d_a, uint32_t n, cudaStream_t stream);

// Replicate embedding[hidden] into res_hc[hc * hidden].
void launch_hc_init(const float* d_emb, float* d_res_hc, uint32_t hc,
                    uint32_t hidden, cudaStream_t stream);

// GPU argmax on logits[vocab] -> writes single int32_t token id.
void launch_argmax(const float* d_logits, int32_t* d_out_id, uint32_t n,
                   cudaStream_t stream);
// GPU argmax + top-2 confidence margin (v1 - v2, from distinct indices).
void launch_argmax_with_margin(const float* d_logits, int32_t* d_out_id,
                               float* d_out_margin, uint32_t n,
                               cudaStream_t stream);
// Argmax + top-2 margin over d_logits[0 .. n_prefix + *d_n_extra - 1],
// mapping winning index i >= n_prefix -> int32_t(d_extra_ids[i - n_prefix])!
void launch_argmax_with_margin_shortlist(
    const float* d_logits,
    uint32_t n_prefix,
    const uint32_t* d_extra_ids, const uint32_t* d_n_extra, uint32_t max_extra,
    int32_t* d_out_id, float* d_out_margin,
    cudaStream_t stream);
// Batched GPU argmax for B <= 8 rows of logits[B, vocab] -> d_out_ids[B] in 2 kernel launches!
void launch_argmax_batch(const float* d_logits, int32_t* d_out_ids, uint32_t n,
                         uint32_t B, cudaStream_t stream);
// Exact GPU Top-64 (sorted descending) for B <= 8 rows of logits[B, vocab] ->
// d_out_vals[B * 64], d_out_ids[B * 64] (~0.05 ms, captures cleanly inside CUDA Graphs!).
void launch_topk64_batch(const float* d_logits, float* d_out_vals, int32_t* d_out_ids,
                         uint32_t n, uint32_t B, cudaStream_t stream);

// Fused 2-kernel batched GPU MoE for `n_hits` VRAM-cached experts (<= 8):
//   slot_offsets[i] = byte offset of expert i inside d_pool
//   Kernel 1: computes silu(gate @ x) * (up @ x) for all n_hits experts -> d_act[n_hits * ff]
//   Kernel 2: accumulates sum_i weights[i] * (down_i @ d_act[i]) into d_sub_out[hidden]
struct GpuHitBatch {
    uint32_t n_hits = 0;
    size_t slot_off[8] = {};
    float weight[8] = {};
};

void launch_moe_gpu_hits_fused(
    const uint8_t* d_pool, const GpuHitBatch& batch,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_x, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, cudaStream_t stream,
    const void* d_X_q8_1_preq = nullptr);

// Quantize fp32 vector [n] (n % 32 == 0) to Q8_0 or Q4_0 directly on GPU (zero host sync!).
void launch_quantize_q8_0(const float* d_src, void* d_dst, uint32_t n, cudaStream_t stream);
void launch_quantize_q4_0(const float* d_src, void* d_dst, uint32_t n, cudaStream_t stream);

// Quantize B tokens of K & V directly into zero-copy mapped 256K paged host RAM (zero host sync!).
void launch_quantize_q8_0_to_paged(const float* d_sp_k, const float* d_sp_v,
                                   uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                                   uint32_t start_pos, uint32_t kv_dim, uint32_t kv_row_bytes,
                                   uint32_t B, cudaStream_t stream,
                                   const uint32_t* d_pos_ptr = nullptr);
void launch_quantize_q4_0_to_paged(const float* d_sp_k, const float* d_sp_v,
                                   uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                                   uint32_t start_pos, uint32_t kv_dim, uint32_t kv_row_bytes,
                                   uint32_t B, cudaStream_t stream,
                                   const uint32_t* d_pos_ptr = nullptr);

// Quantize B tokens of K & V directly into contiguous VRAM KV ring/direct buffer at (*d_slot_ptr + t).
void launch_quantize_q8_0_kv_direct_dp(const float* d_sp_k, const float* d_sp_v,
                                       uint8_t* d_k_direct, uint8_t* d_v_direct,
                                       const uint32_t* d_slot_ptr, uint32_t kv_dim,
                                       uint32_t kv_row_bytes, uint32_t B,
                                       cudaStream_t stream);
void launch_quantize_q4_0_kv_direct_dp(const float* d_sp_k, const float* d_sp_v,
                                       uint8_t* d_k_direct, uint8_t* d_v_direct,
                                       const uint32_t* d_slot_ptr, uint32_t kv_dim,
                                       uint32_t kv_row_bytes, uint32_t B,
                                       cudaStream_t stream);

// 100% GPU-autonomous exact Top-K + Union Deduplication + KV Map builder for B <= 4 tokens (ZERO host sync!).
// Writes d_u_info[4] = {u_pools, tail_base, tail_lo, n_tail}, d_union_pools[0..u_pools),
// d_tok_kv_map[B * map_stride], d_tok_n_sel[B]. Resets touched entries of d_pool_to_u back to -1!
void launch_qsa_topk_union_gpu(const float* d_scores, uint32_t scores_stride,
                               uint32_t start_pos, uint32_t pool_sz, uint32_t B,
                               uint32_t max_k_pools, uint32_t max_kp_stride,
                               uint32_t max_ties, uint32_t map_stride,
                               uint32_t* d_counts, uint32_t* d_gt_idx,
                               uint32_t* d_tie_idx, float* d_tie_val,
                               int32_t* d_pool_to_u, uint32_t* d_union_pools,
                               uint32_t* d_tok_kv_map, uint32_t* d_tok_n_sel,
                               uint32_t* d_u_info, cudaStream_t stream,
                               const uint32_t* d_pos_ptr = nullptr);

// Fused QSA Q8_0 Indexer Score + 2048-bin Histogram + exact Top-K + Union builder.
// Eliminates the separate k_qsa_topk_hist_batch launch and ~7.5 MB global score read.
void launch_qsa_indexer_score_and_topk_union_gpu(
    float* d_iq, const float* d_q_norm,
    const void* d_pooled_q8, float* d_scores,
    uint32_t scores_stride,
    uint32_t max_n_pools, uint32_t start_pos,
    uint32_t pool_sz, uint32_t B,
    uint32_t idx_heads, uint32_t idx_dim,
    uint32_t rotary_dim, double theta, float eps,
    uint32_t max_k_pools, uint32_t max_kp_stride,
    uint32_t max_ties, uint32_t map_stride,
    uint32_t* d_counts, uint32_t* d_gt_idx,
    uint32_t* d_tie_idx, float* d_tie_val,
    int32_t* d_pool_to_u, uint32_t* d_union_pools,
    uint32_t* d_tok_kv_map, uint32_t* d_tok_n_sel,
    uint32_t* d_u_info, cudaStream_t stream,
    const uint32_t* d_pos_ptr = nullptr);

// Fused batch indexer tail update + optional Q8_0 pool key quantization + optional MTP snapshots (1 kernel!).
// When d_snap_base != nullptr, writes snapshots for t = 0..B-2 at d_snap_base + t * snap_stride.
void launch_qsa_idx_tail_update_batch(const float* d_idx_k_raw, float* d_idx_raw_tail,
                                      const float* d_k_norm, uint8_t* d_idx_pool_q8,
                                      size_t idx_pool_row_bytes,
                                      float* d_snap_base, size_t snap_stride,
                                      uint32_t start_pos, uint32_t B, uint32_t idx_dim,
                                      uint32_t pool_sz, uint32_t rotary_dim, double theta,
                                      float eps, cudaStream_t stream,
                                      const uint32_t* d_pos_ptr = nullptr);

// Zero-Copy 13 GB/s PCIe gather of union pools + causal tail from mapped 256K host pages into VRAM (ZERO host sync!).
void launch_qsa_gather_mapped(uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                              const uint32_t* d_union_pools, const uint32_t* d_u_info,
                              uint8_t* d_k_sel_q8, uint8_t* d_v_sel_q8,
                              uint32_t max_u_pools, uint32_t pool_sz, uint32_t kv_row_bytes,
                              cudaStream_t stream);

// Split zero-copy gather for full GPU/PCIe overlap:
//   1) hist runs on copy_stream concurrently with attn_q/k/v on compute stream (pools < hist_pool_lim)
//   2) tail runs on compute stream after quantize_q8_0_to_paged (<=1 fresh pool + <=6 causal tail rows)
void launch_qsa_gather_mapped_hist(uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                                   const uint32_t* d_union_pools, const uint32_t* d_u_info,
                                   uint8_t* d_k_sel_q8, uint8_t* d_v_sel_q8,
                                   uint32_t max_u_pools, uint32_t hist_pool_lim,
                                   uint32_t pool_sz, uint32_t kv_row_bytes,
                                   cudaStream_t stream,
                                   const uint32_t* d_pos_ptr = nullptr);
// Race-free 2-kernel per-layer GPU-autonomous VRAM KV-pool cache plan + gather_hist.
// cache_n_pools must be a power of 2 (<= 2048); d_cache_tags initialized to 0xFFFFFFFFu on reset.
void launch_qsa_cache_plan_and_gather_hist(
    uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
    const uint32_t* d_union_pools, const uint32_t* d_u_info,
    uint8_t* d_k_sel_q8, uint8_t* d_v_sel_q8,
    uint8_t* d_k_cache, uint8_t* d_v_cache,
    uint32_t* d_cache_tags, uint32_t cache_n_pools,
    uint32_t max_u_pools, uint32_t hist_pool_lim,
    uint32_t pool_sz, uint32_t kv_row_bytes,
    cudaStream_t stream,
    const uint32_t* d_pos_ptr = nullptr);
void launch_qsa_gather_mapped_tail(uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                                   const uint32_t* d_union_pools, const uint32_t* d_u_info,
                                   uint8_t* d_k_sel_q8, uint8_t* d_v_sel_q8,
                                   uint32_t hist_pool_lim, uint32_t pool_sz,
                                   uint32_t kv_row_bytes, cudaStream_t stream,
                                   const uint32_t* d_pos_ptr = nullptr);

// Quantize a single fp32 vector [n] (n % 32 == 0) into Q8_0 or Q4_0 on CPU (for 256K RAM KV store).
void quantize_row_q8_0_cpu(const float* src, void* dst, uint32_t n);
void quantize_row_q4_0_cpu(const float* src, void* dst, uint32_t n);

// ---- Batched kernels (B tokens, row-major [B, dim]) for fast prefill & MTP verify ----

// Quantized GEMM: Y[B, out_rows] = X[B, in_cols] @ W^T[out_rows, in_cols]
// Reads each quantized weight block ONCE per tile of 8-16 tokens!
void launch_gemm_q(uint32_t ggml_type, const void* d_W, const float* d_X,
                   float* d_Y, uint32_t out_rows, uint32_t in_cols, uint32_t B,
                   cudaStream_t stream, bool add_to_y = false, float scale = 1.0f);

// Pre-quantize shared activation X[B, in_cols] once into internal Q8_1 scratch
// so consecutive projections (e.g., Q/K/V/Gate or Gate/Up) reuse it with zero
// extra VRAM and zero redundant quantization launches.
bool gemm_q_uses_q8_1(uint32_t ggml_type, uint32_t in_cols, uint32_t B);
bool launch_prepare_x_q8_1(const float* d_X, uint32_t in_cols, uint32_t B,
                           cudaStream_t stream);
void launch_gemm_q_preq(uint32_t ggml_type, const void* d_W, const float* d_X,
                        float* d_Y, uint32_t out_rows, uint32_t in_cols, uint32_t B,
                        cudaStream_t stream, bool x_prequantized = true,
                        bool add_to_y = false, float scale = 1.0f);

void launch_dequant_rows_batch(uint32_t ggml_type, const void* d_table,
                               const int32_t* d_tok_ids, float* d_out,
                               uint32_t hidden, uint32_t B, cudaStream_t stream);

void launch_hc_init_batch(const float* d_emb, float* d_res_hc, uint32_t hc,
                          uint32_t hidden, uint32_t B, cudaStream_t stream);
void launch_hc_rmsnorm_batch(const float* d_streams, const float* d_norm_w, float* d_xn,
                             uint32_t hc, uint32_t hidden, uint32_t B, float eps,
                             cudaStream_t stream);
void launch_hc_lo_silu_split_batch(float* d_lo, float* d_lo_compact, float* d_inject,
                                   uint32_t lr, uint32_t hc, uint32_t B, cudaStream_t stream);
void launch_hc_mix_reduce_batch(const float* d_xn, const float* d_gate, float* d_mixed,
                                uint32_t hc, uint32_t hidden, uint32_t B,
                                cudaStream_t stream);
void launch_hc_combine_batch(float* d_streams, const float* d_block_out,
                             const float* d_inject, uint32_t hc, uint32_t hidden,
                             uint32_t B, cudaStream_t stream);
void launch_hc_combine_add_batch(float* d_streams, const float* d_block_out,
                                 const float* d_add, const float* d_inject,
                                 uint32_t hc, uint32_t hidden, uint32_t B,
                                 cudaStream_t stream);

// When d_snap_base != nullptr, writes snapshots for t = 0..B-2 at d_snap_base + t * snap_stride.
void launch_gdn_conv_silu_batch(const float* d_proj, const float* d_conv_w,
                                float* d_conv_state, float* d_qkv,
                                uint32_t conv_dim, uint32_t proj_stride,
                                uint32_t kernel, uint32_t B, cudaStream_t stream,
                                float* d_snap_base = nullptr, size_t snap_stride = 0);
void launch_gdn_recurrent_gated_batch(const float* d_qkv, const float* d_proj,
                                      uint32_t proj_stride, uint32_t conv_dim,
                                      const float* d_ba, const float* d_dt_bias,
                                      const float* d_ssm_a, const float* d_ssm_norm,
                                      float* d_S, float* d_att,
                                      uint32_t n_k_heads, uint32_t n_v_heads,
                                      uint32_t head_dim, uint32_t B, float eps,
                                      cudaStream_t stream,
                                      float* d_S_snap0 = nullptr, float* d_S_snap1 = nullptr);

// State-only GDN replay from d_S_snap0 using saved (qkv, ba) for n_replay in 1..7 tokens!
// Allows single 63 MiB S_snap0 to support arbitrary MTP depth (1..7) with < 0.5 ms rollback!
void launch_gdn_state_replay(const float* d_S_src, float* d_S_dst,
                             const float* d_qkv_saved, const float* d_ba_saved,
                             const float* d_dt_bias, const float* d_ssm_a,
                             uint32_t conv_dim, uint32_t n_k_heads, uint32_t n_v_heads,
                             uint32_t head_dim, uint32_t n_replay, float eps,
                             cudaStream_t stream);

// MTP (blk.40) input fusion:
//   h_norm[8192] = rmsnorm(h[8192]) * hnorm_w[8192]
//   e_norm[2048] = rmsnorm(emb[2048]) * enorm_w[2048]
//   eh_in[s, 0..2047] = e_norm[0..2047], eh_in[s, 2048..4095] = h_norm[s*2048 .. (s+1)*2048-1]
void launch_mtp_eh_prep(const float* d_emb, const float* d_enorm_w,
                        const float* d_h, const float* d_hnorm_w,
                        float* d_eh_in, uint32_t hc, uint32_t hidden,
                        float eps, cudaStream_t stream);

void launch_qsa_qk_norm_rope_batch(const float* d_q_gate, float* d_k,
                                   const float* d_q_norm, const float* d_k_norm,
                                   float* d_q, float* d_gate,
                                   uint32_t n_heads, uint32_t n_kv_heads,
                                   uint32_t head_dim, uint32_t rotary_dim,
                                   double theta, int32_t start_pos, uint32_t B,
                                   float eps, cudaStream_t stream,
                                   const uint32_t* d_pos_ptr = nullptr);

void launch_qsa_attn_q8_causal_batch(const float* d_q, const float* d_gate,
                                     const void* d_k_q8, const void* d_v_q8,
                                     float* d_att, uint32_t start_pos, uint32_t B,
                                     uint32_t n_heads, uint32_t n_kv_heads,
                                     uint32_t head_dim, cudaStream_t stream,
                                     const uint32_t* d_pos_ptr = nullptr);
void launch_qsa_attn_q4_causal_batch(const float* d_q, const float* d_gate,
                                     const void* d_k_q4, const void* d_v_q4,
                                     float* d_att, uint32_t start_pos, uint32_t B,
                                     uint32_t n_heads, uint32_t n_kv_heads,
                                     uint32_t head_dim, cudaStream_t stream,
                                     const uint32_t* d_pos_ptr = nullptr);

void launch_moe_route_batch(const float* d_logits, uint32_t* d_top_idx, float* d_top_w,
                            uint32_t n_experts, uint32_t k, bool norm_topk,
                            uint32_t B, cudaStream_t stream);

void launch_shared_gate_add_batch(const float* d_sh_gate_w, const float* d_X,
                                  const float* d_sh_out, float* d_Y,
                                  uint32_t hidden, uint32_t B, cudaStream_t stream);

void launch_moe_gpu_hits_batch(
    const uint8_t* d_pool,
    const uint32_t* d_task_tok, const size_t* d_task_off, uint32_t n_tasks,
    const uint32_t* d_tok_n_hits, const uint32_t* d_tok_task_id,
    const size_t* d_tok_slot_off, const float* d_tok_weight,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, uint32_t B, cudaStream_t stream);

// Zero-memcpy by-value batched GPU MoE hits for small batches (B <= 8, e.g., MTP verify)!
struct GpuSmallHitBatch {
    uint32_t n_tasks = 0;
    uint32_t task_tok[64] = {};
    size_t task_off[64] = {};
    uint32_t tok_n_hits[8] = {};
    uint32_t tok_tid[64] = {};
    size_t tok_off[64] = {};
    float tok_w[64] = {};
};

void launch_moe_gpu_hits_small(
    const uint8_t* d_pool, const GpuSmallHitBatch& batch,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, uint32_t B, cudaStream_t stream,
    const void* d_X_q8_1_preq = nullptr);

// Slot-grouped GPU MoE hits for B <= 8 (reads each shared VRAM expert ONCE across all hitting tokens!)
struct GpuGroupedHitBatch {
    uint32_t n_slots = 0;            // unique VRAM slots hit (<= 64)
    size_t slot_off[64] = {};        // byte offset inside d_pool
    uint8_t slot_n_toks[64] = {};    // 1..8 tokens hitting this slot
    uint8_t slot_tok[64 * 8] = {};   // token index (0..7), stride 8 per slot
    float slot_w[64 * 8] = {};       // routing weight, stride 8 per slot
};

void launch_moe_gpu_hits_grouped(
    const uint8_t* d_pool, const GpuGroupedHitBatch& batch,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, cudaStream_t stream,
    const void* d_X_q8_1_preq = nullptr,
    bool add_to_out = false);

// 100% GPU-autonomous slot-grouped MoE for B <= 8 when all experts are preloaded in VRAM (slot == eid).
// Zero host sync, zero D2H router copy, static CUDA-Graph-safe grid, identical math to launch_moe_gpu_hits_grouped!
void launch_moe_gpu_hits_grouped_dp(
    const uint8_t* d_pool,
    const uint32_t* d_top_idx, const float* d_top_w,
    uint32_t B, uint32_t n_active, size_t exp_total_bytes,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, cudaStream_t stream,
    const void* d_X_q8_1_preq = nullptr);

// Grouped-slot WMMA Tensor Core GPU MoE for prefill (16x128x32 tile, IQ3_S / IQ4_XS / Q4_K).
static constexpr uint32_t kMoeWmmaTileM = 16u;

struct MoeWmmaTile {
    uint32_t slot_idx;   // index into d_slot_off[]
    uint32_t task_start; // start index into d_sorted_toks[] / d_sorted_w[]
    uint32_t m_cnt;      // 1..16 tokens in this tile
};

void launch_moe_gpu_wmma_grouped(
    const uint8_t* d_weight_base,
    const size_t* d_slot_off,
    const MoeWmmaTile* d_tiles, uint32_t n_tiles,
    const uint32_t* d_sorted_toks, const float* d_sorted_w,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, cudaStream_t stream);

// 100% GPU-autonomous WMMA Tensor Core MoE for prefill (B >= 16) when all experts are preloaded
// in VRAM (slot == eid). Zero host sync, zero D2H/H2D router/tile copies!
void launch_moe_gpu_wmma_grouped_dp(
    const uint8_t* d_pool,
    const uint32_t* d_top_idx, const float* d_top_w,
    uint32_t B, uint32_t n_experts, uint32_t n_active, size_t exp_total_bytes,
    uint32_t gate_type, size_t gate_bytes,
    uint32_t up_type, size_t up_bytes,
    uint32_t down_type,
    const float* d_X, float* d_act_buf, float* d_sub_out,
    uint32_t hidden, uint32_t ff, cudaStream_t stream);

// Batched Zero-Gather Direct-Paged QSA Prefill (for VRAM-resident KV pages, pos > gpu_kv_cap).
// Requires head_dim == 256, n_heads == n_kv_heads * 8, idx_heads == 4, idx_dim == 128.
// Processes B tokens in chunks of cb <= 32 with multi-token DP4A indexer scoring,
// parallel per-token exact Top-K tiebreak, and zero-gather direct-from-paged GQA-8 attention.
void launch_qsa_prefill_paged_direct(
    float* d_idx_q, const float* d_idx_q_norm,
    const void* d_pooled_q8,
    const float* d_sp_q, const float* d_sp_gate,
    uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
    float* d_sp_att,
    uint32_t start_pos, uint32_t B,
    uint32_t pool_sz, uint32_t max_k_pools,
    uint32_t idx_heads, uint32_t idx_dim,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t kv_row_bytes,
    uint32_t rotary_dim, double theta, float eps,
    cudaStream_t stream, bool is_q4_kv = false);

// ---- Muse-Glimmer-1.5-30B Dense Transformer Kernels (src/ops/cuda/cuda_dense.cu) ----

// Standard RMSNorm for B rows of [hidden]. When d_weight == nullptr, computes weightless RMSNorm.
void launch_rmsnorm(const float* d_in, const float* d_weight, float* d_out,
                    uint32_t hidden, uint32_t B, float eps, cudaStream_t stream);

// Fused per-head Q/K RMSNorm + optional NORM RoPE (interleaved (2d,2d+1)) + KV quantize & store.
// When is_swa is true: applies NORM RoPE at (pos + t) and writes to ring slot ((pos + t) % ring_cap).
// When is_swa is false: NoPE (zero RoPE), writes to contiguous slot (pos + t).
// When d_pos_ptr != nullptr: reads start_pos from GPU device memory (100% CUDA-Graph capture safe).
void launch_muse_qk_norm_rope_kv_store(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    void* d_k_cache, void* d_v_cache,
    uint32_t B, uint32_t start_pos, const uint32_t* d_pos_ptr,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    bool is_swa, uint32_t ring_cap, double rope_theta, float rms_eps,
    bool is_q4_kv, cudaStream_t stream);

// Split-K FlashAttention decode/verify for B <= 16, GQA (n_heads / n_kv_heads), head_dim = 128,
// Q8_0 or Q4_0 KV cache (SWA ring or global contiguous), fused with sigmoid(d_gate) epilogue.
// Output written to d_att[B, n_heads * head_dim]. Supports d_pos_ptr for CUDA-Graph capture.
void launch_muse_attn_decode(
    const float* d_q, const float* d_gate,
    const void* d_k_cache, const void* d_v_cache,
    float* d_att, uint32_t B, uint32_t start_pos, const uint32_t* d_pos_ptr,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    bool is_swa, uint32_t sliding_window, uint32_t ring_cap,
    bool is_q4_kv, cudaStream_t stream);

// Causal FlashAttention prefill for B <= 512, GQA, head_dim = 128, Q8_0 or Q4_0 KV cache,
// both SWA ring (window = sliding_window, ring_cap) and global contiguous, fused with sigmoid(d_gate).
void launch_muse_attn_prefill(
    const float* d_q, const float* d_gate,
    const void* d_k_cache, const void* d_v_cache,
    float* d_att, uint32_t B, uint32_t start_pos,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    bool is_swa, uint32_t sliding_window, uint32_t ring_cap,
    bool is_q4_kv, cudaStream_t stream);

// In-place logit scaling + optional tanh softcap:
//   x = x * scale; if (softcap > 0) x = softcap * tanhf(x / softcap);
void launch_logit_scale_softcap(float* d_logits, uint32_t vocab, uint32_t B,
                                float logit_scale, float softcap, cudaStream_t stream);

// Copy target residual d_inpL[B, hidden] into interleaved d_feats_dst[B, n_taps * hidden]
// at channel offset tap_idx * hidden (for DFlash-2 target feature capture).
void launch_extract_target_layer(const float* d_inpL, float* d_feats_dst,
                                 uint32_t hidden, uint32_t B,
                                 uint32_t tap_idx, uint32_t n_taps,
                                 cudaStream_t stream);

// ---- DFlash-2 Block-Diffusion Speculative Drafter Kernels (src/ops/cuda/cuda_dflash.cu) ----

// Inject committed context K, V into DFlash FP16 KV ring:
// applies optional per-head attn_k_norm + NEOX RoPE (d, d + head_dim/2) at (start_pos + t),
// stores FP16 K, V at ring slot (start_pos + t) % ring_cap, and records d_ring_pos[slot] = start_pos + t.
void launch_dflash_inject_kv(
    float* d_k, const float* d_v, const float* d_k_norm,
    uint16_t* d_k_ring_f16, uint16_t* d_v_ring_f16, int32_t* d_ring_pos,
    uint32_t B, uint32_t start_pos, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t ring_cap, double rope_theta, float rms_eps, cudaStream_t stream);

// Noise-block per-head optional Q/K RMSNorm + NEOX RoPE (d, d + head_dim/2) at (start_pos + t).
// When d_pos_ptr != nullptr, reads start_pos from GPU device memory (CUDA-Graph capture safe).
void launch_dflash_qk_norm_rope_neox(
    float* d_q, float* d_k,
    const float* d_q_norm, const float* d_k_norm,
    uint32_t B, uint32_t start_pos,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    double rope_theta, float rms_eps, cudaStream_t stream,
    const uint32_t* d_pos_ptr = nullptr);

// Exact DFlash-2 dynamic grouped causal conv1d over a single block of B tokens:
//   d_hidden:  [B, hidden]
//   d_dynamic: [B, 2 * kernel_size * (hidden / group_size)]
//   d_base:    [2, kernel_size, hidden] (F32, flattened from ggml [hidden, kernel_size, 2])
//   side:      0 (pre-op) or 1 (post-op)
//   d_out:     [B, hidden] (must not alias d_hidden)
void launch_dflash2_conv(
    const float* d_hidden, const float* d_dynamic, const float* d_base,
    float* d_out, uint32_t hidden, uint32_t B,
    uint32_t kernel_size, uint32_t group_size, uint32_t side,
    cudaStream_t stream);

// Non-causal DFlash-2 block-diffusion attention over committed FP16 context ring + ephemeral FP32 noise block:
// Query t in [0..B-1] at q_pos = block_pos0 + t attends to:
//   1) Every ring slot s in [0..ring_cap) where k_pos = d_ring_pos[s] >= 0,
//      k_pos < int32_t(block_pos0), and (int32_t(block_pos0 + t) - k_pos) < int32_t(sliding_window).
//   2) Every noise-block token u in [0..B-1] bidirectionally (d_k_noise, d_v_noise).
// When d_pos_ptr != nullptr, reads block_pos0 from GPU device memory (CUDA-Graph capture safe).
void launch_dflash_attn_noncausal(
    const float* d_q,
    const uint16_t* d_k_ring_f16, const uint16_t* d_v_ring_f16, const int32_t* d_ring_pos,
    const float* d_k_noise, const float* d_v_noise,
    float* d_att, uint32_t B, uint32_t block_pos0,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t sliding_window, uint32_t ring_cap, cudaStream_t stream,
    const uint32_t* d_pos_ptr = nullptr);

// Exact DFlash-2 selector lattice on GPU for a single block of B tokens (2 <= B <= 16):
//   - Extracts Top-K (top_k <= 32, typically 16) candidates & unary logits from d_logits[1..B-1, vocab].
//   - Evaluates bilinear transition scores using BF16 d_selector_prev[vocab, rank],
//     BF16 d_selector_next[vocab, rank], and FP32 d_gate[B, rank], plus unary logits
//     and optional post-correction tanh softcap.
//   - When d_anchor_ptr != nullptr, reads anchor_tok from GPU device memory (CUDA-Graph capture safe).
void launch_dflash2_selector_lattice(
    const float* d_logits,
    const float* d_gate,
    const uint16_t* d_selector_prev_bf16,
    const uint16_t* d_selector_next_bf16,
    int32_t anchor_tok,
    uint32_t B, uint32_t vocab, uint32_t rank, uint32_t top_k,
    bool softcap_post, float softcap,
    int32_t* d_cand_ids, float* d_scores,
    cudaStream_t stream,
    const int32_t* d_anchor_ptr = nullptr);

// 1-warp GPU greedy lattice walk over DFlash-2 selector scores (eliminates 16 KB D2H + CPU loop).
// Writes d_out_toks[0] = n_emitted (0..n_draft) and d_out_toks[1..n_emitted] = drafted token IDs.
void launch_dflash2_lattice_walk_greedy(
    const int32_t* d_cand_ids,
    const float* d_scores,
    uint32_t n_draft, uint32_t top_k,
    float p_min, uint32_t vocab,
    int32_t* d_out_toks,
    cudaStream_t stream);

}  // namespace f8::cu
