#include "model/cuda_engine_impl.hpp"

namespace f8 {

Qwen4CudaEngine::Impl::Impl(const Qwen4Model& model, const CudaEngineConfig& cfg_in)
    : m(model), ecfg(cfg_in), pool(cfg_in.cpu_threads) {
    CUDA_OK(cudaStreamCreate(&stream));
    CUDA_OK(cudaStreamCreate(&copy_stream));
    CUDA_OK(cudaEventCreateWithFlags(&router_ev, cudaEventDisableTiming));
    CUDA_OK(cudaEventCreateWithFlags(&qsa_ev, cudaEventDisableTiming));
    CUDA_OK(cudaEventCreateWithFlags(&kv_ev, cudaEventDisableTiming));
    CUDA_OK(cudaEventCreateWithFlags(&qsa_copy_ev, cudaEventDisableTiming));
    CUDA_OK(cudaEventCreateWithFlags(&emb_ev, cudaEventDisableTiming));
    CUDA_OK(cudaEventCreateWithFlags(&ple_ev, cudaEventDisableTiming));
    for (uint32_t i = 0; i < kPromoteRing; i++) {
        CUDA_OK(cudaEventCreateWithFlags(&promote_ev[i], cudaEventDisableTiming));
    }
    init_all();
}


Qwen4CudaEngine::Impl::~Impl() {
    if (offload_worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(offload_mtx_);
            offload_stop_ = true;
        }
        offload_cv_.notify_one();
        offload_worker_.join();
    }
    if (stream) cudaStreamSynchronize(stream);
    if (copy_stream) cudaStreamSynchronize(copy_stream);
    for (uint32_t bi = 0; bi < kOffloadBufs; bi++) {
        if (offload_copy_ev[bi]) cudaEventDestroy(offload_copy_ev[bi]);
        if (offload_comp_ev[bi]) cudaEventDestroy(offload_comp_ev[bi]);
    }
    for (cudaEvent_t ev : layer_prom_ev) {
        if (ev) cudaEventDestroy(ev);
    }
    for (uint32_t i = 0; i < kPromoteRing; i++) {
        if (promote_ev[i]) cudaEventDestroy(promote_ev[i]);
    }
    for (cudaGraphExec_t g : all_graphs) {
        if (g) cudaGraphExecDestroy(g);
    }
    if (router_ev) cudaEventDestroy(router_ev);
    if (qsa_ev) cudaEventDestroy(qsa_ev);
    if (kv_ev) cudaEventDestroy(kv_ev);
    if (qsa_copy_ev) cudaEventDestroy(qsa_copy_ev);
    if (emb_ev) cudaEventDestroy(emb_ev);
    if (ple_ev) cudaEventDestroy(ple_ev);
    for (uint32_t bi = 0; bi < kPcieMissBufs; bi++) {
        if (ev_pcie_miss[bi]) cudaEventDestroy(ev_pcie_miss[bi]);
        if (ev_pcie_miss_done[bi]) cudaEventDestroy(ev_pcie_miss_done[bi]);
    }
    if (copy_stream) cudaStreamDestroy(copy_stream);
    if (stream) cudaStreamDestroy(stream);
    for (void* p : all_d_allocs) cudaFree(p);
    for (void* p : all_h_pinned) cudaFreeHost(p);
#ifndef _WIN32
    if (ple_huge_ptr && ple_huge_bytes > 0) munmap(ple_huge_ptr, ple_huge_bytes);
    if (emb_huge_ptr && emb_huge_bytes > 0) munmap(emb_huge_ptr, emb_huge_bytes);
#endif
}


DeviceTensor Qwen4CudaEngine::Impl::upload_qtensor(const QTensor& qt) {
    DeviceTensor dt;
    if (!qt.valid()) return dt;
    dt.ptr = d_alloc(qt.size);
    dt.type = qt.type;
    dt.size = qt.size;
    CUDA_OK(cudaMemcpy(dt.ptr, qt.data, qt.size, cudaMemcpyHostToDevice));
    return dt;
}


DeviceTensor Qwen4CudaEngine::Impl::upload_router_f16(const QTensor& qt) {
    if (use_router_f16 && qt.valid() && qt.type == GGML_F32 && (qt.size % 4u) == 0u) {
        const size_t n = size_t(qt.size) / 4u;
        const auto* src = static_cast<const float*>(qt.data);
        std::vector<uint16_t> tmp(n);
        for (size_t i = 0; i < n; i++) tmp[i] = fp32_to_fp16(src[i]);
        DeviceTensor dt;
        dt.size = n * sizeof(uint16_t);
        dt.type = GGML_F16;
        dt.ptr = d_alloc(dt.size);
        CUDA_OK(cudaMemcpy(dt.ptr, tmp.data(), dt.size, cudaMemcpyHostToDevice));
        return dt;
    }
    return upload_qtensor(qt);
}


DeviceTensor Qwen4CudaEngine::Impl::upload_qtensor_soa(const QTensor& qt, void*& d_repack_tmp, size_t& repack_cap) {
    if (qt.valid() && qt.type == GGML_Q8_0 && qt.dims.size() >= 2 && (qt.dims[0] & 31u) == 0u) {
        const uint32_t in_cols = uint32_t(qt.dims[0]);
        const size_t rb = row_nbytes(GGML_Q8_0, in_cols);
        if (rb > 0u && (qt.size % rb) == 0u) {
            const uint32_t out_rows = uint32_t(qt.size / rb);
            if (qt.size > repack_cap) {
                if (d_repack_tmp) {
                    CUDA_OK(cudaFree(d_repack_tmp));
                    d_repack_tmp = nullptr;
                }
                CUDA_OK(cudaMalloc(&d_repack_tmp, qt.size));
                repack_cap = size_t(qt.size);
            }
            DeviceTensor dt;
            dt.soa_qs = static_cast<int8_t*>(d_alloc(size_t(out_rows) * in_cols));
            dt.soa_scales = static_cast<uint16_t*>(d_alloc(size_t(out_rows) * (in_cols >> 5) * sizeof(uint16_t)));
            CUDA_OK(cudaMemcpyAsync(d_repack_tmp, qt.data, qt.size, cudaMemcpyHostToDevice, stream));
            cu::launch_repack_q8_0_soa(d_repack_tmp, dt.soa_qs, dt.soa_scales, out_rows, in_cols, stream);
            CUDA_OK(cudaStreamSynchronize(stream));
            dt.ptr = dt.soa_qs;
            dt.type = GGML_Q8_0;
            dt.size = size_t(qt.size);
            return dt;
        }
    }
    return upload_qtensor(qt);
}


DeviceTensor Qwen4CudaEngine::Impl::upload_q6_k_soa(const QTensor& qt, void*& d_repack_tmp, size_t& repack_cap) {
    if (use_q6_soa && qt.valid() && qt.type == GGML_Q6_K &&
        qt.dims.size() >= 2 && (qt.dims[0] & 255u) == 0u) {
        const uint32_t in_cols = uint32_t(qt.dims[0]);
        const size_t rb = row_nbytes(GGML_Q6_K, in_cols);
        if (rb > 0u && (qt.size % rb) == 0u) {
            const uint32_t out_rows = uint32_t(qt.size / rb);
            const uint32_t nb = in_cols >> 8;
            const uint32_t chunk_rows = 4096u;
            const size_t max_chunk_bytes = size_t(std::min(chunk_rows, out_rows)) * rb;
            if (max_chunk_bytes > repack_cap) {
                if (d_repack_tmp) {
                    CUDA_OK(cudaFree(d_repack_tmp));
                    d_repack_tmp = nullptr;
                }
                CUDA_OK(cudaMalloc(&d_repack_tmp, max_chunk_bytes));
                repack_cap = max_chunk_bytes;
            }
            DeviceTensor dt;
            dt.soa_ql    = static_cast<uint8_t*>(d_alloc(size_t(out_rows) * (in_cols / 2u)));
            dt.soa_qh    = static_cast<uint8_t*>(d_alloc(size_t(out_rows) * (in_cols / 4u)));
            dt.soa_q6_sc = static_cast<int8_t*>(d_alloc(size_t(out_rows) * (in_cols / 16u)));
            dt.soa_q6_d  = static_cast<uint16_t*>(d_alloc(size_t(out_rows) * nb * sizeof(uint16_t)));
            const auto* src_base = static_cast<const uint8_t*>(qt.data);
            for (uint32_t r0 = 0; r0 < out_rows; r0 += chunk_rows) {
                const uint32_t cur_rows = std::min(chunk_rows, out_rows - r0);
                const size_t cur_bytes = size_t(cur_rows) * rb;
                CUDA_OK(cudaMemcpyAsync(d_repack_tmp, src_base + size_t(r0) * rb,
                                        cur_bytes, cudaMemcpyHostToDevice, stream));
                cu::launch_repack_q6_k_soa_chunk(d_repack_tmp, dt.soa_ql, dt.soa_qh,
                                                 dt.soa_q6_sc, dt.soa_q6_d,
                                                 r0, cur_rows, in_cols, stream);
                CUDA_OK(cudaStreamSynchronize(stream));
            }
            dt.ptr = dt.soa_ql;
            dt.type = GGML_Q6_K;
            dt.size = size_t(qt.size);
            return dt;
        }
    }
    return upload_qtensor(qt);
}


void Qwen4CudaEngine::Impl::dequant_tok_to_h_emb(int32_t tok_id) {
    if (emb_copy_pending) {
        CUDA_OK(cudaEventSynchronize(emb_ev));
        emb_copy_pending = false;
    }
    const uint32_t hidden = m.cfg.hidden;
    const size_t emb_rb = row_nbytes(m.token_embd.type, hidden);
    dequant_row(m.token_embd.type,
                emb_data_ptr() + size_t(tok_id) * emb_rb,
                h_emb, hidden);
}


void Qwen4CudaEngine::Impl::dequant_toks_to_h_emb(const int32_t* toks, uint32_t B) {
    if (emb_copy_pending) {
        CUDA_OK(cudaEventSynchronize(emb_ev));
        emb_copy_pending = false;
    }
    const uint32_t hidden = m.cfg.hidden;
    const size_t emb_rb = row_nbytes(m.token_embd.type, hidden);
    const auto* base = emb_data_ptr();
    if (B <= kMaxLogitsBatch) {
        for (uint32_t t = 0; t < B; t++) {
            dequant_row(m.token_embd.type, base + size_t(toks[t]) * emb_rb,
                        h_emb + size_t(t) * hidden, hidden);
        }
    } else {
        pool.parallel_range(B, [&](uint32_t b0, uint32_t b1) {
            for (uint32_t t = b0; t < b1; t++) {
                dequant_row(m.token_embd.type, base + size_t(toks[t]) * emb_rb,
                            h_emb + size_t(t) * hidden, hidden);
            }
        });
    }
}


void Qwen4CudaEngine::Impl::gather_ple_single(int32_t token_id) {
    if (ple_copy_pending) {
        CUDA_OK(cudaEventSynchronize(ple_ev));
        ple_copy_pending = false;
    }
    const auto& cfg = m.cfg;
    const uint32_t n_heads = cfg.ple.n_heads();
    const uint32_t hd = cfg.ple.head_dim;
    int64_t rows[32];
    ple_hash_rows(cfg.ple, token_id, ple_prev, rows);
    const size_t ple_rb = row_nbytes(m.per_layer_token_embd.type, hd);
    const auto* ple_base = ple_data_ptr();
    pool.parallel_range(n_heads, [&](uint32_t b0, uint32_t b1) {
        for (uint32_t h = b0; h < b1; h++) {
            dequant_row(m.per_layer_token_embd.type,
                        ple_base + size_t(rows[h]) * ple_rb,
                        h_ple_emb + size_t(h) * hd, hd);
        }
    });
}


void Qwen4CudaEngine::Impl::gather_ple_batch(const int32_t* toks, uint32_t B, bool save_spec_snaps) {
    if (ple_copy_pending) {
        CUDA_OK(cudaEventSynchronize(ple_ev));
        ple_copy_pending = false;
    }
    const auto& cfg = m.cfg;
    const uint32_t n_heads = cfg.ple.n_heads();
    const uint32_t hd = cfg.ple.head_dim;
    const uint32_t hidden = cfg.hidden;
    int64_t* all_rows = ple_all_rows_buf.data();
    for (uint32_t t = 0; t < B; t++) {
        ple_hash_rows(cfg.ple, toks[t], ple_prev, all_rows + size_t(t) * n_heads);
        if (save_spec_snaps && t + 1 < B && t < kMaxSpecDepth) {
            for (int k = 0; k < 4; k++) ple_prev_snap[t][k] = ple_prev[k];
        }
    }
    const size_t ple_rb = row_nbytes(m.per_layer_token_embd.type, hd);
    const auto* ple_base = ple_data_ptr();
    pool.parallel_range(B * n_heads, [&](uint32_t b0, uint32_t b1) {
        for (uint32_t idx = b0; idx < b1; idx++) {
            const uint32_t t = idx / n_heads;
            const uint32_t h = idx % n_heads;
            dequant_row(m.per_layer_token_embd.type,
                        ple_base + size_t(all_rows[idx]) * ple_rb,
                        h_ple_emb + size_t(t) * hidden + size_t(h) * hd, hd);
        }
    });
}


void Qwen4CudaEngine::Impl::reset_kv_cache_tags() {
    for (uint32_t sp = 0; sp < n_sparse; sp++) {
        if (d_kv_cache_tags[sp]) {
            CUDA_OK(cudaMemsetAsync(d_kv_cache_tags[sp], 0xFF,
                                    512u * sizeof(uint32_t), stream));
        }
    }
}


void Qwen4CudaEngine::Impl::pack_experts_to_pinned(
    uint8_t* dst_base, const uint32_t* eids, uint32_t n_exps,
    const Qwen4BlockWeights& b, const DeviceBlock& db) {
    if (n_exps == 0u) return;
    const auto* g_base = static_cast<const uint8_t*>(b.ffn_gate_exps.data);
    const auto* u_base = static_cast<const uint8_t*>(b.ffn_up_exps.data);
    const auto* d_base = static_cast<const uint8_t*>(b.ffn_down_exps.data);
    const size_t gb = db.exp_gate_bytes;
    const size_t ub = db.exp_up_bytes;
    const size_t dnb = db.exp_down_bytes;
    const size_t tb = db.exp_total_bytes;
    // 6 slices per expert (2 halves each of gate/up/down) guarantees >= 6 tasks even for
    // n_exps == 1..3 so ThreadPool::parallel_range engages multi-core DDR5 bandwidth!
    const uint32_t n_slices = n_exps * 6u;
    auto run_slice = [&](uint32_t s0, uint32_t s1) {
        for (uint32_t sl = s0; sl < s1; sl++) {
            const uint32_t ei = sl / 6u;
            const uint32_t sub = sl % 6u;
            const uint32_t eid = eids[ei];
            uint8_t* exp_dst = dst_base + size_t(ei) * tb;
            const uint8_t* src = nullptr;
            uint8_t* dst = nullptr;
            size_t len = 0;
            const uint32_t mat = sub >> 1;
            const bool hi = (sub & 1u) != 0u;
            if (mat == 0u) {
                src = g_base + size_t(eid) * gb;
                dst = exp_dst;
                len = gb;
            } else if (mat == 1u) {
                src = u_base + size_t(eid) * ub;
                dst = exp_dst + gb;
                len = ub;
            } else {
                src = d_base + size_t(eid) * dnb;
                dst = exp_dst + gb + ub;
                len = dnb;
            }
            const size_t half = len >> 1;
            if (!hi) {
                if (half > 0u) std::memcpy(dst, src, half);
            } else {
                const size_t rem = len - half;
                if (rem > 0u) std::memcpy(dst + half, src + half, rem);
            }
        }
    };
    pool.parallel_range(n_slices, run_slice);
}


void Qwen4CudaEngine::Impl::defer_promote_expert(uint32_t il, uint32_t eid, uint32_t slot, bool is_mtp) {
    auto& mc = is_mtp ? mtp_moe_cache : moe_cache[il];
    int32_t old_exp = mc.slot_to_expert[slot];
    if (old_exp >= 0) mc.expert_to_slot[old_exp] = -1;
    mc.slot_to_expert[slot] = int32_t(eid);
    mc.expert_to_slot[eid] = int32_t(slot);
    pending_promotes.push_back({il, eid, slot, is_mtp});
}


void Qwen4CudaEngine::Impl::flush_pending_promotes() {
    if (pending_promotes.empty()) return;
    const uint32_t n_layers = m.cfg.n_layers;
    for (const auto& p : pending_promotes) {
        const uint32_t blk_idx = p.is_mtp ? n_layers : p.il;
        const auto& b = m.blocks[blk_idx];
        const auto& db = p.is_mtp ? d_mtp_block : d_blocks[p.il];
        const auto& mc = p.is_mtp ? mtp_moe_cache : moe_cache[p.il];
        uint8_t* dst = mc.d_pool + size_t(p.slot) * db.exp_total_bytes;

        const uint8_t* src_g = static_cast<const uint8_t*>(b.ffn_gate_exps.data) + size_t(p.eid) * db.exp_gate_bytes;
        const uint8_t* src_u = static_cast<const uint8_t*>(b.ffn_up_exps.data) + size_t(p.eid) * db.exp_up_bytes;
        const uint8_t* src_d = static_cast<const uint8_t*>(b.ffn_down_exps.data) + size_t(p.eid) * db.exp_down_bytes;

        if (db.exp_total_bytes <= h_promote_cap) {
            const uint32_t ridx = promote_ring_idx++ % kPromoteRing;
            CUDA_OK(cudaEventSynchronize(promote_ev[ridx]));
            uint8_t* buf = h_promote_ring[ridx];
            std::memcpy(buf, src_g, db.exp_gate_bytes);
            std::memcpy(buf + db.exp_gate_bytes, src_u, db.exp_up_bytes);
            std::memcpy(buf + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes);
            CUDA_OK(cudaMemcpyAsync(dst, buf, db.exp_total_bytes, cudaMemcpyHostToDevice, copy_stream));
            CUDA_OK(cudaEventRecord(promote_ev[ridx], copy_stream));
        } else {
            CUDA_OK(cudaMemcpy(dst, src_g, db.exp_gate_bytes, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes, src_u, db.exp_up_bytes, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes, cudaMemcpyHostToDevice));
        }
        CUDA_OK(cudaEventRecord(layer_prom_ev[blk_idx], copy_stream));
        layer_prom_pending[blk_idx] = true;
    }
    (void)cudaStreamQuery(copy_stream);
    pending_promotes.clear();
}


void Qwen4CudaEngine::Impl::offload_worker_loop() {
    for (;;) {
        OffloadJob job;
        {
            std::unique_lock<std::mutex> lk(offload_mtx_);
            offload_cv_.wait(lk, [&] { return offload_stop_ || offload_busy_; });
            if (offload_stop_) return;
            job = offload_job_;
        }
        std::exception_ptr err = nullptr;
        try {
            const auto& b = m.blocks[job.il];
            const auto* g_base = static_cast<const uint8_t*>(b.ffn_gate_exps.data);
            const auto* u_base = static_cast<const uint8_t*>(b.ffn_up_exps.data);
            const auto* d_base = static_cast<const uint8_t*>(b.ffn_down_exps.data);

            auto align16 = [](size_t n) -> size_t { return (n + 15u) & ~size_t(15u); };
            for (uint32_t c0 = 0; c0 < job.n_eids; c0 += kOffloadExps) {
                const uint32_t bi = offload_ring_idx_++ % kOffloadBufs;
                const uint32_t n_ce = std::min<uint32_t>(kOffloadExps, job.n_eids - c0);
                // Only wait for previous H2D read of host staging buffer (never stall CPU on GPU kernel!)
                CUDA_OK(cudaEventSynchronize(offload_copy_ev[bi]));

                uint32_t total_tk = 0u;
                uint32_t total_tiles = 0u;
                for (uint32_t s = 0; s < n_ce; s++) {
                    const uint32_t cnt = job.eid_cnt[c0 + s];
                    total_tk += cnt;
                    total_tiles += (cnt + cu::kMoeWmmaTileM - 1u) / cu::kMoeWmmaTileM;
                }
                const size_t off_slot = 0u;
                const size_t off_tiles = align16(off_slot + size_t(n_ce) * sizeof(size_t));
                const size_t off_toks = align16(off_tiles + size_t(total_tiles) * sizeof(cu::MoeWmmaTile));
                const size_t off_w = align16(off_toks + size_t(total_tk) * sizeof(uint32_t));
                const size_t meta_bytes = off_w + size_t(total_tk) * sizeof(float);

                uint8_t* hm = h_off_meta[bi];
                auto* h_slot = reinterpret_cast<size_t*>(hm + off_slot);
                auto* h_tiles = reinterpret_cast<cu::MoeWmmaTile*>(hm + off_tiles);
                auto* h_toks = reinterpret_cast<uint32_t*>(hm + off_toks);
                auto* h_w = reinterpret_cast<float*>(hm + off_w);

                uint32_t n_tk = 0;
                uint32_t n_tiles = 0;
                for (uint32_t s = 0; s < n_ce; s++) {
                    const uint32_t gi = c0 + s;
                    const uint32_t eid = job.eids[gi];
                    const uint32_t off = job.eid_off[gi];
                    const uint32_t cnt = job.eid_cnt[gi];
                    uint8_t* dst = h_offload_buf[bi] + size_t(s) * job.total_bytes;
                    std::memcpy(dst, g_base + size_t(eid) * job.gate_bytes, job.gate_bytes);
                    std::memcpy(dst + job.gate_bytes, u_base + size_t(eid) * job.up_bytes, job.up_bytes);
                    std::memcpy(dst + job.gate_bytes + job.up_bytes, d_base + size_t(eid) * job.down_bytes, job.down_bytes);

                    h_slot[s] = size_t(s) * job.total_bytes;
                    const uint32_t tk_start = n_tk;
                    for (uint32_t j = 0; j < cnt; j++) {
                        h_toks[n_tk] = job.toks[off + j];
                        h_w[n_tk] = job.ws[off + j];
                        n_tk++;
                    }
                    for (uint32_t j = 0; j < cnt; j += cu::kMoeWmmaTileM) {
                        h_tiles[n_tiles++] = cu::MoeWmmaTile{
                            s, tk_start + j, std::min<uint32_t>(cu::kMoeWmmaTileM, cnt - j)};
                    }
                }

                // GPU-side ordering: copy_stream waits for prior kernel on d_offload_buf[bi]
                CUDA_OK(cudaStreamWaitEvent(copy_stream, offload_comp_ev[bi], 0));
                CUDA_OK(cudaMemcpyAsync(d_offload_buf[bi], h_offload_buf[bi],
                                        size_t(n_ce) * job.total_bytes,
                                        cudaMemcpyHostToDevice, copy_stream));
                CUDA_OK(cudaMemcpyAsync(d_off_meta[bi], hm, meta_bytes,
                                        cudaMemcpyHostToDevice, copy_stream));
                CUDA_OK(cudaEventRecord(offload_copy_ev[bi], copy_stream));
                (void)cudaStreamQuery(copy_stream);

                uint8_t* dm = d_off_meta[bi];
                CUDA_OK(cudaStreamWaitEvent(stream, offload_copy_ev[bi], 0));
                cu::launch_moe_gpu_wmma_grouped(
                    d_offload_buf[bi],
                    reinterpret_cast<const size_t*>(dm + off_slot),
                    reinterpret_cast<const cu::MoeWmmaTile*>(dm + off_tiles), n_tiles,
                    reinterpret_cast<const uint32_t*>(dm + off_toks),
                    reinterpret_cast<const float*>(dm + off_w),
                    job.gate_type, job.gate_bytes,
                    job.up_type, job.up_bytes,
                    job.down_type,
                    d_cur, d_moe_act, d_sub_out,
                    job.hidden, job.ff, stream);
                CUDA_OK(cudaEventRecord(offload_comp_ev[bi], stream));
                (void)cudaStreamQuery(stream);
            }
        } catch (...) {
            err = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lk(offload_mtx_);
            offload_err_ = err;
            offload_busy_ = false;
        }
        offload_cv_.notify_one();
    }
}


float* Qwen4CudaEngine::Impl::upload_f32(const std::vector<float>& v) {
    if (v.empty()) return nullptr;
    auto* p = static_cast<float*>(d_alloc(v.size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
    return p;
}


DeviceHc Qwen4CudaEngine::Impl::upload_hc(const Qwen4HcWeights& hc, void*& d_repack_tmp, size_t& repack_cap) {
    DeviceHc d;
    d.norm_w = upload_f32(hc.norm_w);
    d.down_inject = upload_qtensor_soa(hc.down_inject, d_repack_tmp, repack_cap);
    d.down = upload_qtensor_soa(hc.down, d_repack_tmp, repack_cap);
    d.inject = upload_qtensor_soa(hc.inject, d_repack_tmp, repack_cap);
    d.up = upload_qtensor_soa(hc.up, d_repack_tmp, repack_cap);
    return d;
}


void Qwen4CudaEngine::Impl::upload_expert_to_slot(uint32_t il, uint32_t expert_id, uint32_t slot, bool async_copy) {
    const auto& b = m.blocks[il];
    const auto& db = d_blocks[il];
    auto& mc = moe_cache[il];
    uint8_t* dst = mc.d_pool + size_t(slot) * db.exp_total_bytes;

    const uint8_t* src_g = static_cast<const uint8_t*>(b.ffn_gate_exps.data) + size_t(expert_id) * db.exp_gate_bytes;
    const uint8_t* src_u = static_cast<const uint8_t*>(b.ffn_up_exps.data) + size_t(expert_id) * db.exp_up_bytes;
    const uint8_t* src_d = static_cast<const uint8_t*>(b.ffn_down_exps.data) + size_t(expert_id) * db.exp_down_bytes;

    if (async_copy && db.exp_total_bytes <= h_promote_cap) {
        const uint32_t ridx = promote_ring_idx++ % kPromoteRing;
        CUDA_OK(cudaEventSynchronize(promote_ev[ridx]));
        uint8_t* buf = h_promote_ring[ridx];
        std::memcpy(buf, src_g, db.exp_gate_bytes);
        std::memcpy(buf + db.exp_gate_bytes, src_u, db.exp_up_bytes);
        std::memcpy(buf + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes);
        CUDA_OK(cudaMemcpyAsync(dst, buf, db.exp_total_bytes, cudaMemcpyHostToDevice, copy_stream));
        CUDA_OK(cudaEventRecord(promote_ev[ridx], copy_stream));
        CUDA_OK(cudaEventRecord(layer_prom_ev[il], copy_stream));
        layer_prom_pending[il] = true;
        (void)cudaStreamQuery(copy_stream);
    } else {
        CUDA_OK(cudaMemcpy(dst, src_g, db.exp_gate_bytes, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes, src_u, db.exp_up_bytes, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes, cudaMemcpyHostToDevice));
    }

    int32_t old_exp = mc.slot_to_expert[slot];
    if (old_exp >= 0) mc.expert_to_slot[old_exp] = -1;
    mc.slot_to_expert[slot] = int32_t(expert_id);
    mc.expert_to_slot[expert_id] = int32_t(slot);
}


void Qwen4CudaEngine::Impl::init_all() {
    cu::prealloc_cuda_scratch();

    const ModelConfig& cfg = m.cfg;
    const uint32_t hidden = cfg.hidden;
    const uint32_t hc = cfg.hc.count;
    const uint32_t hc_dim = cfg.hc_dim();
    const uint32_t lr = cfg.hc.low_rank;
    const uint32_t conv_dim = cfg.conv_dim();
    const uint32_t value_dim = cfg.value_dim();
    const uint32_t H_v = cfg.linear.n_v_heads;
    const uint32_t K_lin = cfg.linear.head_dim;
    const uint32_t H_q = cfg.sparse.n_heads;
    const uint32_t H_kv = cfg.sparse.n_kv_heads;
    const uint32_t D_sp = cfg.sparse.head_dim;
    const uint32_t kv_dim = H_kv * D_sp;
    const uint32_t idx_dim = cfg.sparse.indexer_head_dim;
    const uint32_t idx_h = cfg.sparse.indexer_heads;
    const uint32_t pool_sz = cfg.sparse.indexer_compress;

    use_router_f16 = (std::getenv("F8_ROUTER_F32") == nullptr);
    use_q6_soa = (std::getenv("F8_NO_Q6_SOA") == nullptr);
    use_kv_cache = (std::getenv("F8_NO_KV_CACHE") == nullptr);
    fuse_shexp_graph = (std::getenv("F8_SPLIT_SHEXP") == nullptr);
    if (const char* ea = std::getenv("F8_ADAPTIVE_MTP")) {
        adaptive_mtp = (std::atoi(ea) != 0);
    }
    if (const char* esd = std::getenv("F8_SUFFIX_DRAFT")) {
        use_suffix_draft = (std::atoi(esd) != 0);
    }
    if (const char* esl = std::getenv("F8_MTP_SHORTLIST")) {
        int v = std::atoi(esl);
        if (v <= 0) {
            mtp_shortlist_prefix = 0u;
        } else {
            const uint32_t uv = uint32_t(v);
            mtp_shortlist_prefix = std::min<uint32_t>(cfg.vocab, std::max<uint32_t>(1024u, uv));
        }
    } else {
        mtp_shortlist_prefix = (cfg.vocab > 49152u + kMaxShortlistExtra) ? 49152u : 0u;
    }
    if (const char* eom = std::getenv("F8_PREFILL_OFFLOAD_MIN")) {
        int v = std::atoi(eom);
        prefill_offload_auto = false;
        prefill_offload_min = (v <= 0) ? 0u : uint32_t(v);
    }

    // Temporary GPU staging buffer for SoA Q8_0 / Q6_K repacking (freed BEFORE MoE budget!)
    struct RepackTmp {
        void* ptr = nullptr;
        size_t cap = 0;
        void free_now() {
            if (ptr) {
                cudaFree(ptr);
                ptr = nullptr;
                cap = 0;
            }
        }
        ~RepackTmp() { free_now(); }
    } repack_tmp;

    // 1. Upload global non-expert weights to VRAM (token_embd stays in CPU mmap!)
    d_output_weight = upload_q6_k_soa(m.output_weight, repack_tmp.ptr, repack_tmp.cap);
    d_output_hc = upload_hc(m.output_hc, repack_tmp.ptr, repack_tmp.cap);

    d_blocks.resize(cfg.n_layers);
    layer_prom_ev.assign(size_t(cfg.n_layers) + 1u, nullptr);
    layer_prom_pending.assign(size_t(cfg.n_layers) + 1u, false);
    for (uint32_t i = 0; i <= cfg.n_layers; i++) {
        CUDA_OK(cudaEventCreateWithFlags(&layer_prom_ev[i], cudaEventDisableTiming));
    }
    g1_gdn_pre.assign(cfg.n_layers, nullptr);
    g1_gdn_chained.assign(cfg.n_layers, nullptr);
    g1_qsa_ffn_pre.assign(cfg.n_layers, nullptr);
    g1_shexp.assign(cfg.n_layers, nullptr);
    g1_lin_allvram.assign(cfg.n_layers, nullptr);
    g1_qsa_ffn_allvram.assign(cfg.n_layers, nullptr);
    for (uint32_t bi = 0; bi < kSpecGraphSlots; bi++) {
        g_spec_gdn_pre[bi].assign(cfg.n_layers, nullptr);
        g_spec_gdn_chained[bi].assign(cfg.n_layers, nullptr);
        g_spec_qsa_ffn_pre[bi].assign(cfg.n_layers, nullptr);
        g_spec_shexp[bi].assign(cfg.n_layers, nullptr);
        g_spec_lin_allvram[bi].assign(cfg.n_layers, nullptr);
        g_spec_qsa_ffn_allvram[bi].assign(cfg.n_layers, nullptr);
    }
    lin_to_block.clear();
    uint32_t n_lin = 0;
    n_sparse = 0;
    size_t max_exp_bytes = 0;
    for (uint32_t il = 0; il < cfg.n_layers; il++) {
        const auto& b = m.blocks[il];
        auto& db = d_blocks[il];
        db.is_linear = b.is_linear;
        db.has_ple = b.has_ple;
        db.hc_attn = upload_hc(b.hc_attn, repack_tmp.ptr, repack_tmp.cap);
        db.hc_ffn = upload_hc(b.hc_ffn, repack_tmp.ptr, repack_tmp.cap);

        if (b.is_linear) {
            db.attn_qkv_gate = upload_qtensor_soa(b.attn_qkv_gate, repack_tmp.ptr, repack_tmp.cap);
            db.ssm_conv1d = upload_f32(b.ssm_conv1d);
            db.ssm_dt_bias = upload_f32(b.ssm_dt_bias);
            db.ssm_a = upload_f32(b.ssm_a);
            db.ssm_beta_alpha = upload_qtensor_soa(b.ssm_beta_alpha, repack_tmp.ptr, repack_tmp.cap);
            db.ssm_norm = upload_f32(b.ssm_norm);
            db.ssm_out = upload_qtensor_soa(b.ssm_out, repack_tmp.ptr, repack_tmp.cap);
            lin_to_block.push_back(il);
            n_lin++;
        } else {
            db.attn_q = upload_qtensor_soa(b.attn_q, repack_tmp.ptr, repack_tmp.cap);
            db.attn_k = upload_qtensor_soa(b.attn_k, repack_tmp.ptr, repack_tmp.cap);
            db.attn_v = upload_qtensor_soa(b.attn_v, repack_tmp.ptr, repack_tmp.cap);
            db.attn_output = upload_qtensor_soa(b.attn_output, repack_tmp.ptr, repack_tmp.cap);
            db.attn_q_norm = upload_f32(b.attn_q_norm);
            db.attn_k_norm = upload_f32(b.attn_k_norm);
            db.idx_q_proj = upload_qtensor_soa(b.idx_q_proj, repack_tmp.ptr, repack_tmp.cap);
            db.idx_k_proj = upload_qtensor_soa(b.idx_k_proj, repack_tmp.ptr, repack_tmp.cap);
            db.idx_q_norm = upload_f32(b.idx_q_norm);
            db.idx_k_norm = upload_f32(b.idx_k_norm);
            n_sparse++;
        }

        if (b.has_ple) {
            db.ple_key = upload_qtensor_soa(b.ple_key, repack_tmp.ptr, repack_tmp.cap);
            db.ple_value = upload_qtensor_soa(b.ple_value, repack_tmp.ptr, repack_tmp.cap);
            db.ple_norm_key = upload_f32(b.ple_norm_key);
            db.ple_norm_query = upload_f32(b.ple_norm_query);
            db.ple_norm_conv = upload_f32(b.ple_norm_conv);
            db.ple_conv1d = upload_f32(b.ple_conv1d);
        }

        db.ffn_gate_inp = upload_router_f16(b.ffn_gate_inp);
        db.ffn_gate_inp_shexp = upload_f32(b.ffn_gate_inp_shexp);
        db.ffn_gate_shexp = upload_qtensor_soa(b.ffn_gate_shexp, repack_tmp.ptr, repack_tmp.cap);
        db.ffn_up_shexp = upload_qtensor_soa(b.ffn_up_shexp, repack_tmp.ptr, repack_tmp.cap);
        db.ffn_down_shexp = upload_qtensor_soa(b.ffn_down_shexp, repack_tmp.ptr, repack_tmp.cap);

        db.exp_gate_bytes = row_nbytes(b.ffn_gate_exps.type, hidden) * cfg.moe.expert_ff;
        db.exp_up_bytes = row_nbytes(b.ffn_up_exps.type, hidden) * cfg.moe.expert_ff;
        db.exp_down_bytes = row_nbytes(b.ffn_down_exps.type, cfg.moe.expert_ff) * hidden;
        db.exp_total_bytes = db.exp_gate_bytes + db.exp_up_bytes + db.exp_down_bytes;
        max_exp_bytes = std::max(max_exp_bytes, db.exp_total_bytes);
    }

    // 2. Allocate GDN + PLE states in VRAM
    gdn_conv_floats = size_t(cfg.linear.conv_kernel - 1) * conv_dim;
    gdn_S_floats = size_t(H_v) * K_lin * K_lin;
    d_gdn_conv.resize(n_lin);
    d_gdn_S.resize(n_lin);
    for (uint32_t i = 0; i < n_lin; i++) {
        d_gdn_conv[i] = static_cast<float*>(d_alloc(gdn_conv_floats * sizeof(float)));
        d_gdn_S[i] = static_cast<float*>(d_alloc(gdn_S_floats * sizeof(float)));
    }
    if (cfg.ple.present) {
        ple_conv_floats = size_t(cfg.ple.conv_kernel - 1) * cfg.ple.ngram_size * hc_dim;
        d_ple_conv = static_cast<float*>(d_alloc(ple_conv_floats * sizeof(float)));
    }

    // 3. Allocate 256K QSA Indexer pooled keys (Q8_0 in VRAM) + 256K Q8_0/Q4_0 KV in VRAM or mapped RAM
    is_q4_kv = (ecfg.kv_type == KvQuantType::Q4_0);
    max_pools = ecfg.max_ctx / pool_sz + 1;
    idx_pool_row_bytes = row_nbytes(GGML_Q8_0, idx_dim);  // 136 B/pool
    kv_row_bytes = row_nbytes(is_q4_kv ? GGML_Q4_0 : GGML_Q8_0, kv_dim);  // 288 B (Q4_0) or 544 B (Q8_0)
    mtp_kv_row_bytes = row_nbytes(GGML_Q8_0, kv_dim);     // 544 B (Q8_0)
    max_sel_cap = cfg.sparse.indexer_top_k + pool_sz + 4;
    gpu_kv_cap = std::min<uint32_t>(ecfg.max_ctx, max_sel_cap);
    kv_cache_n_pools = (use_kv_cache && gpu_kv_cap >= 512u * pool_sz) ? 512u : 0u;

    d_idx_pool_q8.resize(n_sparse);
    d_idx_raw_tail.resize(n_sparse);
    g1_qsa_direct.assign(n_sparse, nullptr);
    g1_qsa_direct_chained.assign(n_sparse, nullptr);
    g1_qsa_sparse.assign(n_sparse, nullptr);
    g1_qsa_sparse_chained.assign(n_sparse, nullptr);
    g1_qsa_direct_allvram.assign(n_sparse, nullptr);
    g1_qsa_sparse_allvram.assign(n_sparse, nullptr);
    for (uint32_t bi = 0; bi < kSpecGraphSlots; bi++) {
        g_spec_qsa_direct[bi].assign(n_sparse, nullptr);
        g_spec_qsa_direct_chained[bi].assign(n_sparse, nullptr);
        g_spec_qsa_sparse[bi].assign(n_sparse, nullptr);
        g_spec_qsa_sparse_chained[bi].assign(n_sparse, nullptr);
        g_spec_qsa_direct_allvram[bi].assign(n_sparse, nullptr);
        g_spec_qsa_sparse_allvram[bi].assign(n_sparse, nullptr);
        g_spec_qsa_hc[bi].assign(n_sparse, nullptr);
        g_spec_qsa_hc_chained[bi].assign(n_sparse, nullptr);
        g_spec_qsa_qkv[bi].assign(n_sparse, nullptr);
    }
    const uint32_t n_pages = (ecfg.max_ctx + kKvPageTokens - 1) / kKvPageTokens;
    ram_k_host_pages.resize(n_sparse);
    ram_v_host_pages.resize(n_sparse);
    ram_k_dev_pages.resize(n_sparse);
    ram_v_dev_pages.resize(n_sparse);
    ram_k_is_vram.resize(n_sparse);
    d_ram_k_ptrs.resize(n_sparse);
    d_ram_v_ptrs.resize(n_sparse);
    d_k_direct_q8.resize(n_sparse);
    d_v_direct_q8.resize(n_sparse);
    d_kv_cache_tags.resize(n_sparse);
    for (uint32_t i = 0; i < n_sparse; i++) {
        d_idx_pool_q8[i] = static_cast<uint8_t*>(d_alloc(size_t(max_pools) * idx_pool_row_bytes));
        d_idx_raw_tail[i] = static_cast<float*>(d_alloc(size_t(pool_sz) * idx_dim * sizeof(float)));
        ram_k_host_pages[i].assign(n_pages, nullptr);
        ram_v_host_pages[i].assign(n_pages, nullptr);
        ram_k_dev_pages[i].assign(n_pages, nullptr);
        ram_v_dev_pages[i].assign(n_pages, nullptr);
        ram_k_is_vram[i].assign(n_pages, 0u);
        d_ram_k_ptrs[i] = static_cast<uint8_t**>(d_alloc(size_t(n_pages) * sizeof(uint8_t*)));
        d_ram_v_ptrs[i] = static_cast<uint8_t**>(d_alloc(size_t(n_pages) * sizeof(uint8_t*)));
        d_k_direct_q8[i] = static_cast<uint8_t*>(d_alloc(size_t(gpu_kv_cap) * kv_row_bytes));
        d_v_direct_q8[i] = static_cast<uint8_t*>(d_alloc(size_t(gpu_kv_cap) * kv_row_bytes));
        d_kv_cache_tags[i] = static_cast<uint32_t*>(d_alloc(512u * sizeof(uint32_t)));
    }

    max_kp_stride = cfg.sparse.indexer_top_k / pool_sz + 4;
    const size_t qsa_map_cap = size_t(kMaxLogitsBatch) * max_sel_cap;
    const size_t union_sel_cap = std::max<size_t>(
        qsa_map_cap,
        size_t(kMaxLogitsBatch) * max_kp_stride * pool_sz + pool_sz + kMaxLogitsBatch);
    d_k_sel_q8 = static_cast<uint8_t*>(d_alloc(union_sel_cap * kv_row_bytes));
    d_v_sel_q8 = static_cast<uint8_t*>(d_alloc(union_sel_cap * kv_row_bytes));
    h_k_sel_q8 = static_cast<uint8_t*>(h_alloc_pinned(size_t(max_sel_cap) * kv_row_bytes));
    h_v_sel_q8 = static_cast<uint8_t*>(h_alloc_pinned(size_t(max_sel_cap) * kv_row_bytes));
    d_qsa_map = static_cast<uint32_t*>(d_alloc(qsa_map_cap * sizeof(uint32_t)));
    d_qsa_nsel = static_cast<uint32_t*>(d_alloc(size_t(kMaxLogitsBatch) * sizeof(uint32_t)));
    h_qsa_map = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * sizeof(uint32_t)));
    h_qsa_nsel = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * sizeof(uint32_t)));
    pool_to_u.assign(max_pools, -1);

    union_pools.resize(size_t(kMaxLogitsBatch) * max_kp_stride);
    d_pool_to_u = static_cast<int32_t*>(d_alloc(size_t(max_pools) * sizeof(int32_t)));
    CUDA_OK(cudaMemset(d_pool_to_u, 0xFF, size_t(max_pools) * sizeof(int32_t)));  // all -1!
    d_union_pools = static_cast<uint32_t*>(d_alloc(size_t(kMaxLogitsBatch) * max_kp_stride * sizeof(uint32_t)));
    d_u_info = static_cast<uint32_t*>(d_alloc(4 * sizeof(uint32_t)));
    d_topk_counts = static_cast<uint32_t*>(d_alloc(size_t(kMaxLogitsBatch) * 2 * sizeof(uint32_t)));
    d_topk_gt = static_cast<uint32_t*>(d_alloc(size_t(kMaxLogitsBatch) * max_kp_stride * sizeof(uint32_t)));
    d_topk_tie_idx = static_cast<uint32_t*>(d_alloc(size_t(kMaxLogitsBatch) * kMaxTopkTies * sizeof(uint32_t)));
    d_topk_tie_val = static_cast<float*>(d_alloc(size_t(kMaxLogitsBatch) * kMaxTopkTies * sizeof(float)));
    h_topk_counts = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * 2 * sizeof(uint32_t)));
    h_topk_gt = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * max_kp_stride * sizeof(uint32_t)));
    h_topk_tie_idx = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * kMaxTopkTies * sizeof(uint32_t)));
    h_topk_tie_val = static_cast<float*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * kMaxTopkTies * sizeof(float)));

    // Select dynamic max_batch before Section 4 scratch allocation (1024 on >= 15 GB GPUs, 512 on 8 GB).
    {
        size_t f_init = 0, t_init = 0;
        CUDA_OK(cudaMemGetInfo(&f_init, &t_init));
        max_batch = (t_init >= (15ull << 30)) ? kMaxBatchCap : 512u;
        if (const char* epb = std::getenv("F8_PREFILL_BATCH")) {
            int v = std::atoi(epb);
            if (v >= 16) {
                const uint32_t uv = std::min<uint32_t>(kMaxBatchCap, uint32_t(v));
                if (uv <= 512u) {
                    max_batch = 512u;
                } else if (t_init >= (15ull << 30)) {
                    max_batch = uv;
                } else {
                    max_batch = 512u;
                }
            }
        }
        prefill_batch = max_batch;
        if (max_batch > 512u) {
            printf("[flash8] Prefill batch size: %u\n", max_batch);
            fflush(stdout);
        }
    }

    // 4. Allocate GPU & pinned host scratch buffers (sized for max_batch,
    //    with formally disjoint phase aliasing across Embed/PLE/HC/GDN/QSA/FFN!)
    auto df = [&](size_t n) { return static_cast<float*>(d_alloc(n * sizeof(float))); };
    const size_t MB = max_batch;
    ple_all_rows_buf.resize(MB * 32u);
    const uint32_t max_ff = std::max(cfg.moe.expert_ff, cfg.moe.shared_ff);
    d_res_hc = df(MB * hc_dim);
    d_cur = df(MB * hidden);
    d_sub_out = df(MB * hidden);
    d_cpu_y = df(MB * hidden);
    d_hc_lo = df(MB * (lr + hc));
    d_inject = df(MB * hc);

    // Two primary per-phase scratch arenas (strictly disjoint across Embed/PLE/HC/GDN/QSA/FFN):
    const size_t gdn_proj_cap = std::max<size_t>(
        conv_dim + value_dim,
        std::max<size_t>(size_t(H_q) * 3 * D_sp,
                         size_t(hc_dim) + std::max<size_t>(hidden, size_t(max_ff) + cfg.moe.n_experts)));
    const size_t gdn_qkv_cap = std::max<size_t>(
        std::max<size_t>(conv_dim, size_t(H_q) * 2 * D_sp),
        std::max<size_t>(hc_dim, size_t(kMaxActiveExperts) * cfg.moe.expert_ff + hidden));
    d_gdn_proj = df(MB * gdn_proj_cap);
    d_gdn_qkv = df(MB * gdn_qkv_cap);
    d_gdn_ba = df(MB * 2 * H_v);
    d_gdn_att = df(MB * value_dim);

    // HC mix aliases (d_gdn_proj & d_gdn_qkv are dead during HC mix)
    d_hc_xn = d_gdn_proj;
    d_hc_gate = d_gdn_qkv;

    // QSA aliases (disjoint from GDN / HC / FFN)
    d_sp_qg = d_gdn_proj;
    d_sp_q = d_gdn_proj + MB * H_q * 2 * D_sp;
    d_sp_gate = d_gdn_qkv;
    d_sp_att = d_gdn_qkv + MB * H_q * D_sp;
    d_sp_k = df(MB * kv_dim);
    d_sp_v = df(MB * kv_dim);
    d_idx_q = df(MB * idx_h * idx_dim);
    d_idx_k_raw = df(MB * idx_dim);
    d_idx_scores = df(size_t(kMaxLogitsBatch) * max_pools);

    // Embed & PLE aliases (d_ple_emb in d_gdn_qkv; d_ple_key/val in d_gdn_proj)
    d_emb = d_gdn_qkv;
    d_ple_emb = d_gdn_qkv;
    d_ple_key = d_gdn_proj;
    d_ple_val = d_gdn_proj + MB * hc_dim;

    // FFN aliases (d_exp_u is also used by run_hc_mix_batch after d_hc_xn, at +hc_dim)
    d_exp_g = d_gdn_proj;
    d_exp_u = d_gdn_proj + MB * hc_dim;
    d_router_logits = d_gdn_proj + MB * (hc_dim + max_ff);
    d_moe_act = d_gdn_qkv;
    d_sh_out = d_gdn_qkv + MB * kMaxActiveExperts * cfg.moe.expert_ff;

    d_top_idx = static_cast<uint32_t*>(d_alloc(MB * kMaxActiveExperts * sizeof(uint32_t)));
    d_top_w = df(MB * kMaxActiveExperts);
    d_logits = df(size_t(kMaxLogitsBatch) * cfg.vocab);
    d_argmax_id = static_cast<int32_t*>(d_alloc(kMaxLogitsBatch * sizeof(int32_t)));
    d_argmax_margin = static_cast<float*>(d_alloc(sizeof(float)));
    h_argmax_margin = static_cast<float*>(h_alloc_pinned(sizeof(float)));
    d_shortlist_extra = static_cast<uint32_t*>(d_alloc(size_t(kMaxShortlistExtra) * sizeof(uint32_t)));
    d_shortlist_n_extra = static_cast<uint32_t*>(d_alloc(sizeof(uint32_t)));
    h_shortlist_extra = static_cast<uint32_t*>(h_alloc_pinned(size_t(kMaxShortlistExtra) * sizeof(uint32_t)));
    h_shortlist_n_extra = static_cast<uint32_t*>(h_alloc_pinned(sizeof(uint32_t)));
    shortlist_seen.assign(cfg.vocab, 0u);
    ngram4_tbl.assign(kNgramBuckets, NgramSlot{});
    ngram3_tbl.assign(kNgramBuckets, NgramSlot{});
    d_cur_q8_1 = d_alloc(size_t(kMaxLogitsBatch) * (8192u / 32u) * 40u);
    d_topk64_vals = df(size_t(kMaxLogitsBatch) * 64u);
    d_topk64_ids = static_cast<int32_t*>(d_alloc(size_t(kMaxLogitsBatch) * 64u * sizeof(int32_t)));
    h_topk64_vals = static_cast<float*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * 64u * sizeof(float)));
    h_topk64_ids = static_cast<int32_t*>(h_alloc_pinned(size_t(kMaxLogitsBatch) * 64u * sizeof(int32_t)));

    d_bt_task_tok = static_cast<uint32_t*>(d_alloc(MB * kMaxActiveExperts * sizeof(uint32_t)));
    d_bt_task_off = static_cast<size_t*>(d_alloc(MB * kMaxActiveExperts * sizeof(size_t)));
    d_bt_tok_nhits = static_cast<uint32_t*>(d_alloc(MB * sizeof(uint32_t)));
    d_bt_tok_tid = static_cast<uint32_t*>(d_alloc(MB * kMaxActiveExperts * sizeof(uint32_t)));
    d_bt_tok_off = static_cast<size_t*>(d_alloc(MB * kMaxActiveExperts * sizeof(size_t)));
    d_bt_tok_w = df(MB * kMaxActiveExperts);

    h_bt_task_tok = static_cast<uint32_t*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(uint32_t)));
    h_bt_task_off = static_cast<size_t*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(size_t)));
    h_bt_tok_nhits = static_cast<uint32_t*>(h_alloc_pinned(MB * sizeof(uint32_t)));
    h_bt_tok_tid = static_cast<uint32_t*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(uint32_t)));
    h_bt_tok_off = static_cast<size_t*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(size_t)));
    h_bt_tok_w = static_cast<float*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(float)));

    h_emb = static_cast<float*>(h_alloc_pinned(MB * hidden * sizeof(float)));
    h_cur = static_cast<float*>(h_alloc_pinned(MB * hidden * sizeof(float)));
    h_cpu_y = static_cast<float*>(h_alloc_pinned(MB * hidden * sizeof(float)));
    h_top_idx = static_cast<uint32_t*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(uint32_t)));
    h_top_w = static_cast<float*>(h_alloc_pinned(MB * kMaxActiveExperts * sizeof(float)));
    h_sp_k = static_cast<float*>(h_alloc_pinned(kv_dim * sizeof(float)));
    h_sp_v = static_cast<float*>(h_alloc_pinned(kv_dim * sizeof(float)));
    h_idx_scores = static_cast<float*>(h_alloc_pinned(size_t(max_pools) * sizeof(float)));
    h_ple_emb = static_cast<float*>(h_alloc_pinned(MB * hidden * sizeof(float)));
    h_argmax_id = static_cast<int32_t*>(h_alloc_pinned(kMaxLogitsBatch * sizeof(int32_t)));
    d_step_pos = static_cast<uint32_t*>(d_alloc(sizeof(uint32_t)));
    h_step_pos = static_cast<uint32_t*>(h_alloc_pinned(sizeof(uint32_t)));
    d_mtp_meta = static_cast<uint32_t*>(d_alloc(4 * sizeof(uint32_t)));
    h_mtp_meta = static_cast<uint32_t*>(h_alloc_pinned(4 * sizeof(uint32_t)));
    h_promote_cap = std::max<size_t>(2 * 1024 * 1024, max_exp_bytes);
    for (uint32_t i = 0; i < kPromoteRing; i++) {
        h_promote_ring[i] = static_cast<uint8_t*>(h_alloc_pinned(h_promote_cap));
    }

    // Grouped WMMA GPU MoE metadata single coalesced H2D blob (VRAM hits, B >= 16)
    auto align16 = [](size_t n) -> size_t { return (n + 15u) & ~size_t(15u); };
    wmma_meta_cap = align16(256u * sizeof(size_t)) +
                    align16(1024u * sizeof(cu::MoeWmmaTile)) +
                    align16(MB * 8u * sizeof(uint32_t)) +
                    align16(MB * 8u * sizeof(float));
    d_wmma_meta = static_cast<uint8_t*>(d_alloc(wmma_meta_cap));
    h_wmma_meta = static_cast<uint8_t*>(h_alloc_pinned(wmma_meta_cap));
    hit_slot_buf.resize(MB * kMaxActiveExperts);

    // Triple-buffered PCIe heavy-cold-expert WMMA offload ring (prefill B >= 64)
    if (prefill_offload_min > 0u && max_exp_bytes > 0u) {
        const size_t off_buf_bytes = size_t(kOffloadExps) * max_exp_bytes;
        off_meta_cap = align16(size_t(kOffloadExps) * sizeof(size_t)) +
                       align16(size_t(kOffloadMaxTiles) * sizeof(cu::MoeWmmaTile)) +
                       align16(MB * size_t(kOffloadExps) * sizeof(uint32_t)) +
                       align16(MB * size_t(kOffloadExps) * sizeof(float));
        for (uint32_t bi = 0; bi < kOffloadBufs; bi++) {
            d_offload_buf[bi] = static_cast<uint8_t*>(d_alloc(off_buf_bytes));
            h_offload_buf[bi] = static_cast<uint8_t*>(h_alloc_pinned(off_buf_bytes));
            d_off_meta[bi] = static_cast<uint8_t*>(d_alloc(off_meta_cap));
            h_off_meta[bi] = static_cast<uint8_t*>(h_alloc_pinned(off_meta_cap));
            CUDA_OK(cudaEventCreateWithFlags(&offload_copy_ev[bi], cudaEventDisableTiming));
            CUDA_OK(cudaEventCreateWithFlags(&offload_comp_ev[bi], cudaEventDisableTiming));
        }
        offload_eids_buf.reserve(cfg.moe.n_experts);
        offload_cnt_buf.reserve(cfg.moe.n_experts);
        offload_off_buf.reserve(cfg.moe.n_experts);
        offload_toks_buf.reserve(MB * kMaxActiveExperts);
        offload_w_buf.reserve(MB * kMaxActiveExperts);
        cpu_light_tasks_buf.reserve(MB * kMaxActiveExperts);
    }

    cpu_moe_act.resize(size_t(cfg.moe.n_active) * cfg.moe.expert_ff);
    idx_sort_buf.resize(max_pools);
    sel_buf.resize(max_sel_cap);

    // 4b. Upload native MTP blk.40 weights + allocate GPU rollback snapshots (if enabled)
    mtp_ready = ecfg.enable_mtp && (m.blocks.size() > cfg.n_layers) && m.blocks[cfg.n_layers].is_mtp;
    if (mtp_ready) {
        const auto& mb = m.blocks[cfg.n_layers];
        d_mtp_block.is_linear = false;
        d_mtp_block.has_ple = false;
        d_mtp_block.hc_attn = upload_hc(mb.hc_attn, repack_tmp.ptr, repack_tmp.cap);
        d_mtp_block.hc_ffn = upload_hc(mb.hc_ffn, repack_tmp.ptr, repack_tmp.cap);
        d_mtp_block.attn_q = upload_qtensor_soa(mb.attn_q, repack_tmp.ptr, repack_tmp.cap);
        d_mtp_block.attn_k = upload_qtensor_soa(mb.attn_k, repack_tmp.ptr, repack_tmp.cap);
        d_mtp_block.attn_v = upload_qtensor_soa(mb.attn_v, repack_tmp.ptr, repack_tmp.cap);
        d_mtp_block.attn_output = upload_qtensor_soa(mb.attn_output, repack_tmp.ptr, repack_tmp.cap);
        d_mtp_block.attn_q_norm = upload_f32(mb.attn_q_norm);
        d_mtp_block.attn_k_norm = upload_f32(mb.attn_k_norm);
        d_mtp_block.ffn_gate_inp = upload_router_f16(mb.ffn_gate_inp);
        d_mtp_block.ffn_gate_inp_shexp = upload_f32(mb.ffn_gate_inp_shexp);
        d_mtp_block.ffn_gate_shexp = upload_qtensor_soa(mb.ffn_gate_shexp, repack_tmp.ptr, repack_tmp.cap);
        d_mtp_block.ffn_up_shexp = upload_qtensor_soa(mb.ffn_up_shexp, repack_tmp.ptr, repack_tmp.cap);
        d_mtp_block.ffn_down_shexp = upload_qtensor_soa(mb.ffn_down_shexp, repack_tmp.ptr, repack_tmp.cap);
        d_mtp_block.exp_gate_bytes = row_nbytes(mb.ffn_gate_exps.type, hidden) * cfg.moe.expert_ff;
        d_mtp_block.exp_up_bytes = row_nbytes(mb.ffn_up_exps.type, hidden) * cfg.moe.expert_ff;
        d_mtp_block.exp_down_bytes = row_nbytes(mb.ffn_down_exps.type, cfg.moe.expert_ff) * hidden;
        d_mtp_block.exp_total_bytes = d_mtp_block.exp_gate_bytes + d_mtp_block.exp_up_bytes + d_mtp_block.exp_down_bytes;

        d_mtp_eh_proj = upload_qtensor_soa(mb.nextn_eh_proj, repack_tmp.ptr, repack_tmp.cap);
        d_mtp_enorm = upload_f32(mb.nextn_enorm);
        d_mtp_hnorm = upload_f32(mb.nextn_hnorm);
        d_mtp_hc_head = upload_hc(mb.nextn_hc_head, repack_tmp.ptr, repack_tmp.cap);

        d_mtp_k_q8 = static_cast<uint8_t*>(d_alloc(size_t(kMtpKvCap) * mtp_kv_row_bytes));
        d_mtp_v_q8 = static_cast<uint8_t*>(d_alloc(size_t(kMtpKvCap) * mtp_kv_row_bytes));
        d_last_h_trunk = df(size_t(kMaxLogitsBatch) * hc_dim);
        d_mtp_eh_in = df(size_t(hc) * 2 * hidden);
        d_mtp_h_cur = df(hc_dim);
        d_mtp_res_hc = df(hc_dim);

        // Single 63 MiB d_gdn_S_snap0 + compact (qkv, ba) replay buffers for depth 1..7
        d_gdn_S_snap0.resize(n_lin);
        d_gdn_qkv_save.resize(n_lin);
        d_gdn_ba_save.resize(n_lin);
        d_gdn_conv_snaps.resize(n_lin);
        for (uint32_t i = 0; i < n_lin; i++) {
            d_gdn_S_snap0[i] = df(gdn_S_floats);
            d_gdn_qkv_save[i] = df(size_t(kMaxLogitsBatch - 2u) * conv_dim);
            d_gdn_ba_save[i] = df(size_t(kMaxLogitsBatch - 2u) * 2 * H_v);
            d_gdn_conv_snaps[i] = df(size_t(kMaxSpecDepth) * gdn_conv_floats);
        }
        for (uint32_t si = 0; si < kMaxSpecDepth; si++) {
            if (cfg.ple.present) d_ple_conv_snap[si] = df(ple_conv_floats);
        }
        d_idx_tail_snaps.resize(n_sparse);
        for (uint32_t i = 0; i < n_sparse; i++) {
            d_idx_tail_snaps[i] = df(size_t(kMaxSpecDepth) * size_t(pool_sz) * idx_dim);
        }
    }

    // Free temporary Q8_0 SoA staging buffer BEFORE measuring free VRAM for MoE cache!
    repack_tmp.free_now();

    // 5. Auto-size Hot MoE Expert Cache in remaining VRAM!
    size_t free_b = 0, total_b = 0;
    CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
    const size_t headroom_b = size_t(ecfg.vram_headroom_mib) << 20;
    size_t budget_b = (free_b > headroom_b) ? (free_b - headroom_b) : 0;
    if (ecfg.max_moe_cache_mib > 0) {
        budget_b = std::min(budget_b, size_t(ecfg.max_moe_cache_mib) << 20);
    }

    size_t all_trunk_exp_bytes = 0;
    for (uint32_t il = 0; il < cfg.n_layers; il++) {
        all_trunk_exp_bytes += size_t(cfg.moe.n_experts) * d_blocks[il].exp_total_bytes;
    }

    // Reserve compact double-buffered CPU + PCIe miss split pool ONLY on hybrid GPUs (zero cost on >= 20 GB full-VRAM GPUs).
    if (all_trunk_exp_bytes > budget_b && std::getenv("F8_NO_PCIE_SPLIT") == nullptr && max_exp_bytes > 0u) {
        const size_t one_pool_bytes = size_t(kPcieMissSlots) * max_exp_bytes;
        const size_t total_pool_bytes = size_t(kPcieMissBufs) * one_pool_bytes;
        if (budget_b > total_pool_bytes + (512ull << 20)) {
            for (uint32_t bi = 0; bi < kPcieMissBufs; bi++) {
                d_pcie_miss_pool[bi] = static_cast<uint8_t*>(d_alloc(one_pool_bytes));
                h_pcie_miss_stage[bi] = static_cast<uint8_t*>(h_alloc_pinned(one_pool_bytes));
                CUDA_OK(cudaEventCreateWithFlags(&ev_pcie_miss[bi], cudaEventDisableTiming));
                CUDA_OK(cudaEventCreateWithFlags(&ev_pcie_miss_done[bi], cudaEventDisableTiming));
            }
            max_pcie_exp_bytes = max_exp_bytes;
            use_pcie_split = true;
            budget_b -= total_pool_bytes;
        }
    }

    // Reserve hot VRAM slots for blk.40 MTP (runs 2x serially per cycle -> highest ROI/MiB!).
    // When all trunk layers + all MTP experts fit in VRAM (e.g. 24 GB L4/3090/4090), give MTP all 256 slots too!
    if (mtp_ready && d_mtp_block.exp_total_bytes > 0 && budget_b > (512ull << 20)) {
        uint32_t want_mtp = 64u;
        const size_t full_mtp_bytes = size_t(cfg.moe.n_experts) * d_mtp_block.exp_total_bytes;
        if (all_trunk_exp_bytes + full_mtp_bytes <= budget_b) {
            want_mtp = cfg.moe.n_experts;
        }
        if (const char* em = std::getenv("F8_MTP_SLOTS")) {
            int v = std::atoi(em);
            if (v >= 0 && v <= 256) want_mtp = uint32_t(v);
        }
        const uint32_t mtp_slots = std::min<uint32_t>(want_mtp, cfg.moe.n_experts);
        const size_t mtp_bytes = size_t(mtp_slots) * d_mtp_block.exp_total_bytes;
        if (mtp_slots > 0 && mtp_bytes < budget_b) {
            mtp_moe_cache.n_slots = mtp_slots;
            mtp_moe_cache.expert_to_slot.assign(cfg.moe.n_experts, -1);
            mtp_moe_cache.slot_to_expert.assign(mtp_slots, -1);
            mtp_moe_cache.freq.assign(cfg.moe.n_experts, 0);
            mtp_moe_cache.d_pool = static_cast<uint8_t*>(d_alloc(mtp_bytes));
            budget_b -= mtp_bytes;
        }
    }

    // Weighted per-layer MoE cache allocation: IQ3_S layers are 14% smaller in VRAM
    // and 1.54x slower on CPU (1.77x higher speedup/MiB!) than IQ4_XS layers!
    double iq3_w = 1.65;
    if (const char* ew = std::getenv("F8_IQ3_WEIGHT")) {
        double v = std::atof(ew);
        if (v >= 0.5 && v <= 4.0) iq3_w = v;
    }
    std::vector<double> layer_w(cfg.n_layers, 1.0);
    double weighted_cost = 0.0;
    for (uint32_t il = 0; il < cfg.n_layers; il++) {
        if (m.blocks[il].ffn_gate_exps.type == GGML_IQ3_S) layer_w[il] = iq3_w;
        weighted_cost += layer_w[il] * double(d_blocks[il].exp_total_bytes);
    }
    std::vector<uint32_t> layer_slots(cfg.n_layers, 0);
    size_t used_b = 0;
    if (weighted_cost > 0.0) {
        const double base_slots = double(budget_b) / weighted_cost;
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            uint32_t sl = std::min<uint32_t>(cfg.moe.n_experts, uint32_t(base_slots * layer_w[il]));
            layer_slots[il] = sl;
            used_b += size_t(sl) * d_blocks[il].exp_total_bytes;
        }
        // Greedily fill remaining budget prioritizing IQ3_S layers first!
        bool added = true;
        while (added) {
            added = false;
            for (int pass = 0; pass < 2; pass++) {
                for (uint32_t il = 0; il < cfg.n_layers; il++) {
                    bool is_iq3 = (m.blocks[il].ffn_gate_exps.type == GGML_IQ3_S);
                    if ((pass == 0 && !is_iq3) || (pass == 1 && is_iq3)) continue;
                    if (layer_slots[il] < cfg.moe.n_experts &&
                        used_b + d_blocks[il].exp_total_bytes <= budget_b) {
                        layer_slots[il]++;
                        used_b += d_blocks[il].exp_total_bytes;
                        added = true;
                    }
                }
            }
        }
    }

    moe_cache.resize(cfg.n_layers);
    uint32_t total_cached = 0;
    for (uint32_t il = 0; il < cfg.n_layers; il++) {
        auto& mc = moe_cache[il];
        const uint32_t sl = layer_slots[il];
        mc.n_slots = sl;
        mc.expert_to_slot.assign(cfg.moe.n_experts, -1);
        mc.slot_to_expert.assign(sl, -1);
        mc.freq.assign(cfg.moe.n_experts, 0);
        if (sl > 0) {
            mc.d_pool = static_cast<uint8_t*>(d_alloc(size_t(sl) * d_blocks[il].exp_total_bytes));
            total_cached += sl;
        }
    }
    st.slots_per_layer = cfg.n_layers ? (total_cached / cfg.n_layers) : 0;
    st.cached_experts_total = total_cached;

    // Preload 100% of experts sequentially into VRAM for any layer whose full expert table fits
    // (e.g. 24 GB L4/3090/4090 -> 100.0% VRAM hit rate from Token #1, zero cold mmap page faults!).
    auto preload_full_layer = [&](LayerMoeCache& mc, const Qwen4BlockWeights& b, const DeviceBlock& db) -> uint32_t {
        if (mc.n_slots < cfg.moe.n_experts || !mc.d_pool) return 0u;
        const auto* g_base = static_cast<const uint8_t*>(b.ffn_gate_exps.data);
        const auto* u_base = static_cast<const uint8_t*>(b.ffn_up_exps.data);
        const auto* d_base = static_cast<const uint8_t*>(b.ffn_down_exps.data);
        for (uint32_t eid = 0; eid < cfg.moe.n_experts; eid++) {
            uint8_t* dst = mc.d_pool + size_t(eid) * db.exp_total_bytes;
            const uint8_t* src_g = g_base + size_t(eid) * db.exp_gate_bytes;
            const uint8_t* src_u = u_base + size_t(eid) * db.exp_up_bytes;
            const uint8_t* src_d = d_base + size_t(eid) * db.exp_down_bytes;
            if (db.exp_total_bytes <= h_promote_cap) {
                const uint32_t ridx = promote_ring_idx++ % kPromoteRing;
                CUDA_OK(cudaEventSynchronize(promote_ev[ridx]));
                uint8_t* buf = h_promote_ring[ridx];
                std::memcpy(buf, src_g, db.exp_gate_bytes);
                std::memcpy(buf + db.exp_gate_bytes, src_u, db.exp_up_bytes);
                std::memcpy(buf + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes);
                CUDA_OK(cudaMemcpyAsync(dst, buf, db.exp_total_bytes,
                                        cudaMemcpyHostToDevice, copy_stream));
                CUDA_OK(cudaEventRecord(promote_ev[ridx], copy_stream));
            } else {
                CUDA_OK(cudaMemcpy(dst, src_g, db.exp_gate_bytes, cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes, src_u, db.exp_up_bytes, cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes, cudaMemcpyHostToDevice));
            }
            mc.expert_to_slot[eid] = int32_t(eid);
            mc.slot_to_expert[eid] = int32_t(eid);
            mc.freq[eid] = 1u;
        }
        mc.next_free_slot = cfg.moe.n_experts;
        return cfg.moe.n_experts;
    };

    uint32_t preloaded_layers = 0u;
    uint32_t preloaded_exps = 0u;
    Timer t_pre;
    for (uint32_t il = 0; il < cfg.n_layers; il++) {
        uint32_t n = preload_full_layer(moe_cache[il], m.blocks[il], d_blocks[il]);
        if (n > 0u) { preloaded_layers++; preloaded_exps += n; }
    }
    if (mtp_ready) {
        uint32_t n = preload_full_layer(mtp_moe_cache, m.blocks[cfg.n_layers], d_mtp_block);
        if (n > 0u) { preloaded_layers++; preloaded_exps += n; }
    }
    if (preloaded_exps > 0u) {
        CUDA_OK(cudaStreamSynchronize(copy_stream));
        printf("[flash8] preloaded 100%% VRAM experts (%u layers, %u experts) in %.0f ms\n",
               preloaded_layers, preloaded_exps, t_pre.ms());
        fflush(stdout);
    }

#ifndef _WIN32
    {
        auto madvise_dontneed_interior = [](const void* ptr, size_t bytes) -> size_t {
            if (!ptr || bytes == 0) return 0;
            const uintptr_t page = 4096u;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
            const uintptr_t lo = (addr + page - 1u) & ~(page - 1u);
            const uintptr_t hi = (addr + bytes) & ~(page - 1u);
            if (hi <= lo) return 0;
            const size_t len = static_cast<size_t>(hi - lo);
            if (madvise(reinterpret_cast<void*>(lo), len, MADV_DONTNEED) == 0) {
                return len;
            }
            return 0;
        };

        size_t freed_mmap_bytes = 0;
        auto release_layer_exps = [&](const LayerMoeCache& mc, const Qwen4BlockWeights& b,
                                      const DeviceBlock& db) {
            if (mc.next_free_slot < cfg.moe.n_experts) return;
            freed_mmap_bytes += madvise_dontneed_interior(
                b.ffn_gate_exps.data, size_t(db.exp_gate_bytes) * cfg.moe.n_experts);
            freed_mmap_bytes += madvise_dontneed_interior(
                b.ffn_up_exps.data, size_t(db.exp_up_bytes) * cfg.moe.n_experts);
            freed_mmap_bytes += madvise_dontneed_interior(
                b.ffn_down_exps.data, size_t(db.exp_down_bytes) * cfg.moe.n_experts);
        };
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            release_layer_exps(moe_cache[il], m.blocks[il], d_blocks[il]);
        }
        if (mtp_ready) {
            release_layer_exps(mtp_moe_cache, m.blocks[cfg.n_layers], d_mtp_block);
        }

        size_t hp_bytes = 0;
        Timer t_hp;
        if (std::getenv("F8_NO_HUGEPAGE_ENGRAM") == nullptr) {
            const size_t ple_bytes = m.per_layer_token_embd.valid()
                ? size_t(m.per_layer_token_embd.size) : 0u;
            const size_t emb_bytes = m.token_embd.valid()
                ? size_t(m.token_embd.size) : 0u;
            size_t mem_avail_b = 0;
            {
                std::ifstream minfo("/proc/meminfo");
                std::string line;
                while (std::getline(minfo, line)) {
                    if (line.rfind("MemAvailable:", 0) == 0) {
                        const uint64_t val_kb = static_cast<uint64_t>(
                            std::strtoull(line.c_str() + 13, nullptr, 10));
                        mem_avail_b = size_t(val_kb) * 1024u;
                        break;
                    }
                }
            }
            const size_t need_b = ple_bytes + emb_bytes;
            if (need_b > 0u && mem_avail_b >= need_b + (8ull << 30)) {
                auto alloc_huge_copy = [&](const void* src, size_t bytes,
                                           void*& out_ptr, size_t& out_sz) -> bool {
                    if (!src || bytes == 0u) return false;
                    const size_t hp = 2ull << 20;
                    const size_t aligned_sz = (bytes + hp - 1u) & ~(hp - 1u);
                    void* raw = mmap(nullptr, aligned_sz + hp, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (raw == MAP_FAILED) return false;
                    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
                    const uintptr_t aligned_addr = (raw_addr + hp - 1u) & ~(hp - 1u);
                    const size_t lead = static_cast<size_t>(aligned_addr - raw_addr);
                    const size_t trail = hp - lead;
                    if (lead > 0u) munmap(raw, lead);
                    if (trail > 0u) munmap(reinterpret_cast<void*>(aligned_addr + aligned_sz), trail);
                    void* p = reinterpret_cast<void*>(aligned_addr);
#ifdef MADV_HUGEPAGE
                    (void)madvise(p, aligned_sz, MADV_HUGEPAGE);
#endif
                    const size_t chunk = 4ull << 20;
                    const uint32_t n_chunks = uint32_t((bytes + chunk - 1u) / chunk);
                    const auto* s = static_cast<const uint8_t*>(src);
                    auto* d = static_cast<uint8_t*>(p);
                    pool.parallel_range(n_chunks, [&](uint32_t c0, uint32_t c1) {
                        for (uint32_t c = c0; c < c1; c++) {
                            const size_t off = size_t(c) * chunk;
                            const size_t len = std::min(chunk, bytes - off);
                            std::memcpy(d + off, s + off, len);
                        }
                    });
                    out_ptr = p;
                    out_sz = aligned_sz;
                    return true;
                };
                if (ple_bytes > 0u &&
                    alloc_huge_copy(m.per_layer_token_embd.data, ple_bytes,
                                    ple_huge_ptr, ple_huge_bytes)) {
                    hp_bytes += ple_bytes;
                    freed_mmap_bytes += madvise_dontneed_interior(
                        m.per_layer_token_embd.data, ple_bytes);
                }
                if (emb_bytes > 0u &&
                    alloc_huge_copy(m.token_embd.data, emb_bytes,
                                    emb_huge_ptr, emb_huge_bytes)) {
                    hp_bytes += emb_bytes;
                    freed_mmap_bytes += madvise_dontneed_interior(
                        m.token_embd.data, emb_bytes);
                }
            }
        }
        if (hp_bytes > 0u) {
            printf("[flash8] Engram+Emb pinned in 2MB HugePages (%.2f GiB in %.0f ms); released %.2f GiB VRAM-cached mmap pages\n",
                   double(hp_bytes) / double(1ull << 30), t_hp.ms(),
                   double(freed_mmap_bytes) / double(1ull << 30));
            fflush(stdout);
        } else if (freed_mmap_bytes > 0u) {
            printf("[flash8] Released %.2f GiB VRAM-cached mmap pages\n",
                   double(freed_mmap_bytes) / double(1ull << 30));
            fflush(stdout);
        }
    }
#endif

    const bool no_fv_graph = (std::getenv("F8_NO_FULL_VRAM_GRAPH") != nullptr);
    if (!no_fv_graph && cfg.moe.n_active <= 8u) {
        all_vram_trunk = (cfg.n_layers > 0u);
        for (uint32_t il = 0; il < cfg.n_layers; il++) {
            const auto& mc = moe_cache[il];
            if (mc.n_slots < cfg.moe.n_experts ||
                mc.next_free_slot < cfg.moe.n_experts ||
                mc.d_pool == nullptr) {
                all_vram_trunk = false;
                break;
            }
        }
        all_vram_mtp = mtp_ready &&
                       (mtp_moe_cache.n_slots >= cfg.moe.n_experts) &&
                       (mtp_moe_cache.next_free_slot >= cfg.moe.n_experts) &&
                       (mtp_moe_cache.d_pool != nullptr);
    }
    if (all_vram_trunk || all_vram_mtp) {
        printf("[flash8] Full-VRAM zero-sync CUDA Graph mode: trunk=%s mtp=%s\n",
               all_vram_trunk ? "ON" : "OFF", all_vram_mtp ? "ON" : "OFF");
        fflush(stdout);
    }

    CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
    st.vram_free_bytes = free_b;
    st.vram_used_bytes = total_b - free_b;
    vram_kv_reserve_b = headroom_b + (256ull << 20);
    const size_t kv_layer_pair_page_b = size_t(n_sparse) * 2u * size_t(kKvPageTokens) * kv_row_bytes;
    use_vram_kv = (std::getenv("F8_NO_VRAM_KV") == nullptr) &&
                  (n_sparse > 0u) &&
                  (kv_layer_pair_page_b > 0u) &&
                  (free_b > vram_kv_reserve_b + kv_layer_pair_page_b);
    if (use_vram_kv) {
        const size_t est_pages = (free_b - vram_kv_reserve_b) / kv_layer_pair_page_b;
        const uint32_t est_ctx_k = static_cast<uint32_t>(
            std::min<size_t>(ecfg.max_ctx, est_pages * size_t(kKvPageTokens)) / 1024u);
        printf("[flash8] VRAM-resident KV pages enabled (kv=%s, %zu B/row, up to ~%uK ctx in VRAM)\n",
               is_q4_kv ? "Q4_0" : "Q8_0", kv_row_bytes, est_ctx_k);
        fflush(stdout);
    } else if (is_q4_kv) {
        printf("[flash8] QSA KV cache: Q4_0 (%zu B/row)\n", kv_row_bytes);
        fflush(stdout);
    }
    profile_enabled = (std::getenv("F8_PROFILE") != nullptr);
    use_grouped_gpu_moe = true;
    if (const char* egm = std::getenv("F8_GROUPED_MOE")) {
        use_grouped_gpu_moe = (std::atoi(egm) != 0);
    }
    if (const char* epb = std::getenv("F8_PREFILL_BATCH")) {
        int v = std::atoi(epb);
        if (v >= 16 && v <= int(max_batch)) prefill_batch = uint32_t(v);
    }

    reset_state();
    if (d_offload_buf[0] != nullptr) {
        offload_worker_ = std::thread([this] { offload_worker_loop(); });
    }
}


void Qwen4CudaEngine::Impl::reset_state() {
    flush_pending_promotes();
    CUDA_OK(cudaStreamSynchronize(copy_stream));
    std::fill(layer_prom_pending.begin(), layer_prom_pending.end(), false);
    pos = 0;
    kv_direct_mirrored = false;
    mtp_kv_count = 0;
    emb_copy_pending = false;
    for (uint32_t bi = 0; bi < kPcieMissBufs; bi++) {
        pcie_miss_pending[bi] = false;
        pcie_miss_done_pending[bi] = false;
    }
    pcie_miss_buf_idx = 0u;
    ple_copy_pending = false;
    token_history.clear();
    reset_shortlist_extras();
    ngram_reset();
    for (auto* p : d_gdn_conv) CUDA_OK(cudaMemsetAsync(p, 0, gdn_conv_floats * sizeof(float), stream));
    for (auto* p : d_gdn_S) CUDA_OK(cudaMemsetAsync(p, 0, gdn_S_floats * sizeof(float), stream));
    if (d_ple_conv) CUDA_OK(cudaMemsetAsync(d_ple_conv, 0, ple_conv_floats * sizeof(float), stream));
    reset_kv_cache_tags();
    for (int i = 0; i < 4; i++) ple_prev[i] = -1;
    CUDA_OK(cudaStreamSynchronize(stream));
}


void Qwen4CudaEngine::Impl::mirror_direct_kv_to_ram() {
    if (kv_direct_mirrored || pos == 0) {
        if (!kv_direct_mirrored) reset_kv_cache_tags();
        kv_direct_mirrored = true;
        return;
    }
    const uint32_t n_copy = std::min(pos, gpu_kv_cap);
    CUDA_OK(cudaStreamSynchronize(stream));
    for (uint32_t sp = 0; sp < n_sparse; sp++) {
        ensure_kv_pages_mapped(sp, n_copy - 1);
        // n_copy <= gpu_kv_cap (~2056) < kKvPageTokens (4096) -> fits completely in page 0!
        if (ram_k_is_vram[sp][0]) {
            CUDA_OK(cudaMemcpy(ram_k_dev_pages[sp][0], d_k_direct_q8[sp], size_t(n_copy) * kv_row_bytes,
                               cudaMemcpyDeviceToDevice));
            CUDA_OK(cudaMemcpy(ram_v_dev_pages[sp][0], d_v_direct_q8[sp], size_t(n_copy) * kv_row_bytes,
                               cudaMemcpyDeviceToDevice));
        } else {
            CUDA_OK(cudaMemcpy(ram_k_host_pages[sp][0], d_k_direct_q8[sp], size_t(n_copy) * kv_row_bytes,
                               cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(ram_v_host_pages[sp][0], d_v_direct_q8[sp], size_t(n_copy) * kv_row_bytes,
                               cudaMemcpyDeviceToHost));
        }
    }
    reset_kv_cache_tags();
    kv_direct_mirrored = true;
}


void Qwen4CudaEngine::Impl::restore_direct_kv_from_ram(uint32_t n_toks) {
    const uint32_t n_copy = std::min(n_toks, gpu_kv_cap);
    CUDA_OK(cudaStreamSynchronize(stream));
    if (n_copy > 0u) {
        const size_t bytes = size_t(n_copy) * kv_row_bytes;
        for (uint32_t sp = 0; sp < n_sparse; sp++) {
            if (ram_k_is_vram[sp][0]) {
                CUDA_OK(cudaMemcpy(d_k_direct_q8[sp], ram_k_dev_pages[sp][0], bytes,
                                   cudaMemcpyDeviceToDevice));
                CUDA_OK(cudaMemcpy(d_v_direct_q8[sp], ram_v_dev_pages[sp][0], bytes,
                                   cudaMemcpyDeviceToDevice));
            } else if (ram_k_host_pages[sp][0] && ram_v_host_pages[sp][0]) {
                CUDA_OK(cudaMemcpy(d_k_direct_q8[sp], ram_k_host_pages[sp][0], bytes,
                                   cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_v_direct_q8[sp], ram_v_host_pages[sp][0], bytes,
                                   cudaMemcpyHostToDevice));
            }
        }
    }
    reset_kv_cache_tags();
    kv_direct_mirrored = false;
}


void Qwen4CudaEngine::Impl::rescale_moe_freq_after_prefill() {
    for (auto& mc : moe_cache) {
        uint32_t max_f = 0;
        for (uint32_t f : mc.freq) if (f > max_f) max_f = f;
        if (max_f > 6u) {
            for (uint32_t& f : mc.freq) {
                if (f > 0) f = uint32_t((uint64_t(f) * 6u + max_f - 1u) / max_f);
            }
        }
    }
    post_prefill_warm_steps = 32;
}


// ---- Public wrapper ---------------------------------------------------------

// ---- Public wrapper ---------------------------------------------------------

Qwen4CudaEngine::Qwen4CudaEngine(const Qwen4Model& model, const CudaEngineConfig& cfg)
    : impl_(std::make_unique<Impl>(model, cfg)) {}

Qwen4CudaEngine::~Qwen4CudaEngine() = default;

void Qwen4CudaEngine::reset() { impl_->reset_state(); }


bool Qwen4CudaEngine::has_mtp() const { return impl_->mtp_ready; }


uint32_t Qwen4CudaEngine::pos() const { return impl_->pos; }
uint32_t Qwen4CudaEngine::max_ctx() const { return impl_->ecfg.max_ctx; }
EngineStats Qwen4CudaEngine::stats() const { return impl_->st; }
void Qwen4CudaEngine::reset_stats() {
    impl_->st.moe_hits = 0;
    impl_->st.moe_misses = 0;
    impl_->st.moe_promotions = 0;
    impl_->st.mtp_drafted = 0;
    impl_->st.mtp_accepted = 0;
    impl_->prof_engram_ms = 0;
    impl_->prof_qsa_ms = 0;
    impl_->prof_router_wait_ms = 0;
    impl_->prof_cpu_moe_ms = 0;
    impl_->prof_promote_ms = 0;
    impl_->prof_head_ms = 0;
    impl_->prof_tokens = 0;
    impl_->sp_draft_ms = 0;
    impl_->sp_verify_ms = 0;
    impl_->sp_gpu_ms = 0;
    impl_->sp_cpu_ms = 0;
    impl_->sp_qsa_ms = 0;
    impl_->sp_head_ms = 0;
    impl_->sp_rb_ms = 0;
    impl_->sp_cycles = 0;
    impl_->sp_emitted = 0;
    impl_->qsa_u_pools_sum = 0;
    impl_->qsa_u_pools_cnt = 0;
}

}  // namespace f8
