#include "model/cuda_engine_impl.hpp"

namespace f8 {


// ---- Public wrapper ---------------------------------------------------------

StateSnapshot Qwen4CudaEngine::save_snapshot() const {
    StateSnapshot s;
    s.pos = impl_->pos;
    s.mtp_kv_count = impl_->mtp_kv_count;
    s.kv_direct_mirrored = impl_->kv_direct_mirrored;
    s.tokens = impl_->token_history;
    for (int i = 0; i < 4; i++) s.ple_prev[i] = impl_->ple_prev[i];
    const size_t n_lin = impl_->d_gdn_conv.size();
    s.gdn_conv.resize(n_lin * impl_->gdn_conv_floats);
    s.gdn_S.resize(n_lin * impl_->gdn_S_floats);
    const size_t tail_floats = size_t(impl_->m.cfg.sparse.indexer_compress) *
                               impl_->m.cfg.sparse.indexer_head_dim;
    s.idx_raw_tail.resize(size_t(impl_->n_sparse) * tail_floats);
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    for (size_t i = 0; i < n_lin; i++) {
        CUDA_OK(cudaMemcpy(s.gdn_conv.data() + i * impl_->gdn_conv_floats,
                           impl_->d_gdn_conv[i], impl_->gdn_conv_floats * sizeof(float),
                           cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(s.gdn_S.data() + i * impl_->gdn_S_floats,
                           impl_->d_gdn_S[i], impl_->gdn_S_floats * sizeof(float),
                           cudaMemcpyDeviceToHost));
    }
    if (impl_->d_ple_conv) {
        s.ple_conv.resize(impl_->ple_conv_floats);
        CUDA_OK(cudaMemcpy(s.ple_conv.data(), impl_->d_ple_conv,
                           impl_->ple_conv_floats * sizeof(float),
                           cudaMemcpyDeviceToHost));
    }
    for (uint32_t sp = 0; sp < impl_->n_sparse; sp++) {
        CUDA_OK(cudaMemcpy(s.idx_raw_tail.data() + size_t(sp) * tail_floats,
                           impl_->d_idx_raw_tail[sp], tail_floats * sizeof(float),
                           cudaMemcpyDeviceToHost));
    }
    return s;
}

void Qwen4CudaEngine::restore_snapshot(const StateSnapshot& s) {
    impl_->pos = s.pos;
    impl_->mtp_kv_count = 0;  // MTP KV will re-warm cleanly on next suffix/turn!
    impl_->kv_direct_mirrored = s.kv_direct_mirrored;
    impl_->token_history = s.tokens;
    impl_->rebuild_shortlist_from_history();
    impl_->ngram_reset();
    for (int i = 0; i < 4; i++) impl_->ple_prev[i] = s.ple_prev[i];
    const size_t n_lin = impl_->d_gdn_conv.size();
    for (size_t i = 0; i < n_lin; i++) {
        CUDA_OK(cudaMemcpyAsync(impl_->d_gdn_conv[i],
                                s.gdn_conv.data() + i * impl_->gdn_conv_floats,
                                impl_->gdn_conv_floats * sizeof(float),
                                cudaMemcpyHostToDevice, impl_->stream));
        CUDA_OK(cudaMemcpyAsync(impl_->d_gdn_S[i],
                                s.gdn_S.data() + i * impl_->gdn_S_floats,
                                impl_->gdn_S_floats * sizeof(float),
                                cudaMemcpyHostToDevice, impl_->stream));
    }
    if (impl_->d_ple_conv && !s.ple_conv.empty()) {
        CUDA_OK(cudaMemcpyAsync(impl_->d_ple_conv, s.ple_conv.data(),
                                impl_->ple_conv_floats * sizeof(float),
                                cudaMemcpyHostToDevice, impl_->stream));
    }
    const size_t tail_floats = size_t(impl_->m.cfg.sparse.indexer_compress) *
                               impl_->m.cfg.sparse.indexer_head_dim;
    if (s.idx_raw_tail.size() == size_t(impl_->n_sparse) * tail_floats) {
        for (uint32_t sp = 0; sp < impl_->n_sparse; sp++) {
            CUDA_OK(cudaMemcpyAsync(impl_->d_idx_raw_tail[sp],
                                    s.idx_raw_tail.data() + size_t(sp) * tail_floats,
                                    tail_floats * sizeof(float),
                                    cudaMemcpyHostToDevice, impl_->stream));
        }
    }
    impl_->reset_kv_cache_tags();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
}

namespace {
struct SessionFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t pos;
    uint32_t n_lin;
    uint32_t n_sparse;
    uint32_t n_pools;
    uint32_t kv_row_bytes;
    uint32_t idx_pool_row_bytes;
    uint32_t gdn_conv_floats;
    uint32_t gdn_S_floats;
    uint32_t ple_conv_floats;
    uint32_t tail_floats;
    uint32_t kv_direct_mirrored;
    uint32_t reserved;
    int32_t ple_prev[4];
};
static constexpr uint32_t kSessionMagic = 0x31533846u;  // "F8S1"
}  // namespace

bool Qwen4CudaEngine::save_full_session(const std::string& file_path) const {
    const uint32_t cur_pos = impl_->pos;
    if (cur_pos == 0 || impl_->token_history.size() != cur_pos) return false;
    FILE* f = std::fopen(file_path.c_str(), "wb");
    if (!f) return false;
    std::vector<char> io_buf(1u << 20);
    std::setvbuf(f, io_buf.data(), _IOFBF, io_buf.size());

    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    CUDA_OK(cudaStreamSynchronize(impl_->copy_stream));

    const uint32_t pool_sz = impl_->m.cfg.sparse.indexer_compress;
    const uint32_t n_pools = cur_pos / pool_sz;
    const uint32_t tail_floats = pool_sz * impl_->m.cfg.sparse.indexer_head_dim;

    SessionFileHeader hdr{};
    hdr.magic = kSessionMagic;
    hdr.version = 1;
    hdr.pos = cur_pos;
    hdr.n_lin = uint32_t(impl_->d_gdn_conv.size());
    hdr.n_sparse = impl_->n_sparse;
    hdr.n_pools = n_pools;
    hdr.kv_row_bytes = uint32_t(impl_->kv_row_bytes);
    hdr.idx_pool_row_bytes = uint32_t(impl_->idx_pool_row_bytes);
    hdr.gdn_conv_floats = uint32_t(impl_->gdn_conv_floats);
    hdr.gdn_S_floats = uint32_t(impl_->gdn_S_floats);
    hdr.ple_conv_floats = impl_->d_ple_conv ? uint32_t(impl_->ple_conv_floats) : 0u;
    hdr.tail_floats = tail_floats;
    hdr.kv_direct_mirrored = impl_->kv_direct_mirrored ? 1u : 0u;
    for (int i = 0; i < 4; i++) hdr.ple_prev[i] = impl_->ple_prev[i];

    auto write_all = [&](const void* ptr, size_t bytes) -> bool {
        return bytes == 0 || std::fwrite(ptr, 1, bytes, f) == bytes;
    };
    void* pin_buf = impl_->h_cur;
    const size_t pin_cap = size_t(impl_->max_batch) * impl_->m.cfg.hidden * sizeof(float);
    auto dump_dev = [&](const void* d_src, size_t total_bytes) -> bool {
        const auto* src = static_cast<const uint8_t*>(d_src);
        size_t off = 0;
        while (off < total_bytes) {
            const size_t chunk = std::min(pin_cap, total_bytes - off);
            CUDA_OK(cudaMemcpy(pin_buf, src + off, chunk, cudaMemcpyDeviceToHost));
            if (!write_all(pin_buf, chunk)) return false;
            off += chunk;
        }
        return true;
    };

    bool ok = write_all(&hdr, sizeof(hdr));
    if (ok) ok = write_all(impl_->token_history.data(), size_t(cur_pos) * sizeof(int32_t));

    // Recurrent GDN states (conv + S) via pinned 4 MiB h_cur staging buffer
    if (ok && hdr.n_lin > 0) {
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = dump_dev(impl_->d_gdn_conv[i], impl_->gdn_conv_floats * sizeof(float));
        }
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = dump_dev(impl_->d_gdn_S[i], impl_->gdn_S_floats * sizeof(float));
        }
    }
    if (ok && hdr.ple_conv_floats > 0) {
        ok = dump_dev(impl_->d_ple_conv, size_t(hdr.ple_conv_floats) * sizeof(float));
    }
    if (ok && hdr.n_sparse > 0) {
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = dump_dev(impl_->d_idx_raw_tail[sp], size_t(tail_floats) * sizeof(float));
        }
    }

    // QSA Q8_0 pooled indexer keys [n_sparse][n_pools * idx_pool_row_bytes] via pinned h_cur
    if (ok && hdr.n_sparse > 0 && n_pools > 0) {
        const size_t pbytes = size_t(n_pools) * impl_->idx_pool_row_bytes;
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = dump_dev(impl_->d_idx_pool_q8[sp], pbytes);
        }
    }

    // Full Q8_0 KV cache [n_sparse][K then V, pos * kv_row_bytes each] via pinned h_cur
    if (ok && hdr.n_sparse > 0) {
        const size_t total_kv_b = size_t(cur_pos) * impl_->kv_row_bytes;
        if (!impl_->kv_direct_mirrored) {
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                ok = dump_dev(impl_->d_k_direct_q8[sp], total_kv_b);
                if (!ok) break;
                ok = dump_dev(impl_->d_v_direct_q8[sp], total_kv_b);
            }
        } else {
            const uint32_t n_pages = (cur_pos + Impl::kKvPageTokens - 1) / Impl::kKvPageTokens;
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, cur_pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? dump_dev(impl_->ram_k_dev_pages[sp][pg], bytes)
                        : write_all(impl_->ram_k_host_pages[sp][pg], bytes);
                }
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, cur_pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? dump_dev(impl_->ram_v_dev_pages[sp][pg], bytes)
                        : write_all(impl_->ram_v_host_pages[sp][pg], bytes);
                }
            }
        }
    }

    std::fclose(f);
    return ok;
}

bool Qwen4CudaEngine::restore_full_session(const std::string& file_path) {
    FILE* f = std::fopen(file_path.c_str(), "rb");
    if (!f) return false;
    std::vector<char> io_buf(1u << 20);
    std::setvbuf(f, io_buf.data(), _IOFBF, io_buf.size());

    auto read_all = [&](void* ptr, size_t bytes) -> bool {
        return bytes == 0 || std::fread(ptr, 1, bytes, f) == bytes;
    };

    SessionFileHeader hdr{};
    if (!read_all(&hdr, sizeof(hdr))) { std::fclose(f); return false; }
    const uint32_t pool_sz = impl_->m.cfg.sparse.indexer_compress;
    const uint32_t tail_floats = pool_sz * impl_->m.cfg.sparse.indexer_head_dim;
    if (hdr.magic != kSessionMagic || hdr.version != 1 ||
        hdr.pos == 0 || hdr.pos >= impl_->ecfg.max_ctx ||
        hdr.n_lin != impl_->d_gdn_conv.size() ||
        hdr.n_sparse != impl_->n_sparse ||
        hdr.kv_row_bytes != impl_->kv_row_bytes ||
        hdr.idx_pool_row_bytes != impl_->idx_pool_row_bytes ||
        hdr.gdn_conv_floats != impl_->gdn_conv_floats ||
        hdr.gdn_S_floats != impl_->gdn_S_floats ||
        hdr.tail_floats != tail_floats) {
        std::fclose(f);
        return false;
    }

    impl_->flush_pending_promotes();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    CUDA_OK(cudaStreamSynchronize(impl_->copy_stream));
    std::fill(impl_->layer_prom_pending.begin(), impl_->layer_prom_pending.end(), false);

    void* pin_buf = impl_->h_cur;
    const size_t pin_cap = size_t(impl_->max_batch) * impl_->m.cfg.hidden * sizeof(float);
    auto load_dev = [&](void* d_dst, size_t total_bytes) -> bool {
        auto* dst = static_cast<uint8_t*>(d_dst);
        size_t off = 0;
        while (off < total_bytes) {
            const size_t chunk = std::min(pin_cap, total_bytes - off);
            if (!read_all(pin_buf, chunk)) return false;
            CUDA_OK(cudaMemcpy(dst + off, pin_buf, chunk, cudaMemcpyHostToDevice));
            off += chunk;
        }
        return true;
    };

    std::vector<int32_t> toks(hdr.pos);
    bool ok = read_all(toks.data(), size_t(hdr.pos) * sizeof(int32_t));

    if (ok && hdr.n_lin > 0) {
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = load_dev(impl_->d_gdn_conv[i], impl_->gdn_conv_floats * sizeof(float));
        }
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = load_dev(impl_->d_gdn_S[i], impl_->gdn_S_floats * sizeof(float));
        }
    }
    if (ok && hdr.ple_conv_floats > 0 && impl_->d_ple_conv) {
        ok = (hdr.ple_conv_floats == impl_->ple_conv_floats) &&
             load_dev(impl_->d_ple_conv, size_t(hdr.ple_conv_floats) * sizeof(float));
    }
    if (ok && hdr.n_sparse > 0) {
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = load_dev(impl_->d_idx_raw_tail[sp], size_t(tail_floats) * sizeof(float));
        }
    }

    if (ok && hdr.n_sparse > 0 && hdr.n_pools > 0) {
        const size_t pbytes = size_t(hdr.n_pools) * impl_->idx_pool_row_bytes;
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = load_dev(impl_->d_idx_pool_q8[sp], pbytes);
        }
    }

    if (ok && hdr.n_sparse > 0) {
        const size_t total_kv_b = size_t(hdr.pos) * impl_->kv_row_bytes;
        if (!hdr.kv_direct_mirrored && hdr.pos <= impl_->gpu_kv_cap) {
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                ok = load_dev(impl_->d_k_direct_q8[sp], total_kv_b);
                if (!ok) break;
                ok = load_dev(impl_->d_v_direct_q8[sp], total_kv_b);
            }
        } else {
            const uint32_t n_pages = (hdr.pos + Impl::kKvPageTokens - 1) / Impl::kKvPageTokens;
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                impl_->ensure_kv_pages_mapped(sp, hdr.pos - 1);
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, hdr.pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? load_dev(impl_->ram_k_dev_pages[sp][pg], bytes)
                        : read_all(impl_->ram_k_host_pages[sp][pg], bytes);
                }
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, hdr.pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? load_dev(impl_->ram_v_dev_pages[sp][pg], bytes)
                        : read_all(impl_->ram_v_host_pages[sp][pg], bytes);
                }
                if (ok && hdr.pos <= impl_->gpu_kv_cap) {
                    if (impl_->ram_k_is_vram[sp][0]) {
                        CUDA_OK(cudaMemcpy(impl_->d_k_direct_q8[sp], impl_->ram_k_dev_pages[sp][0],
                                           total_kv_b, cudaMemcpyDeviceToDevice));
                        CUDA_OK(cudaMemcpy(impl_->d_v_direct_q8[sp], impl_->ram_v_dev_pages[sp][0],
                                           total_kv_b, cudaMemcpyDeviceToDevice));
                    } else {
                        CUDA_OK(cudaMemcpy(impl_->d_k_direct_q8[sp], impl_->ram_k_host_pages[sp][0],
                                           total_kv_b, cudaMemcpyHostToDevice));
                        CUDA_OK(cudaMemcpy(impl_->d_v_direct_q8[sp], impl_->ram_v_host_pages[sp][0],
                                           total_kv_b, cudaMemcpyHostToDevice));
                    }
                }
            }
        }
    }

    std::fclose(f);
    if (!ok) return false;

    impl_->pos = hdr.pos;
    impl_->mtp_kv_count = 0;
    impl_->emb_copy_pending = false;
    impl_->ple_copy_pending = false;
    impl_->kv_direct_mirrored = (hdr.kv_direct_mirrored != 0);
    impl_->token_history = std::move(toks);
    impl_->rebuild_shortlist_from_history();
    impl_->ngram_reset();
    for (int i = 0; i < 4; i++) impl_->ple_prev[i] = hdr.ple_prev[i];
    impl_->reset_kv_cache_tags();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    return true;
}

size_t Qwen4CudaEngine::estimate_full_session_bytes() const {
    const uint32_t cur_pos = impl_->pos;
    if (cur_pos == 0u) return 0u;
    const uint32_t pool_sz = impl_->m.cfg.sparse.indexer_compress;
    const uint32_t n_pools = cur_pos / pool_sz;
    const uint32_t tail_floats = pool_sz * impl_->m.cfg.sparse.indexer_head_dim;
    const size_t n_lin = impl_->d_gdn_conv.size();
    const size_t n_sp = impl_->n_sparse;

    size_t total = sizeof(SessionFileHeader);
    total += size_t(cur_pos) * sizeof(int32_t);
    if (n_lin > 0u) {
        total += n_lin * impl_->gdn_conv_floats * sizeof(float);
        total += n_lin * impl_->gdn_S_floats * sizeof(float);
    }
    if (impl_->d_ple_conv && impl_->ple_conv_floats > 0u) {
        total += size_t(impl_->ple_conv_floats) * sizeof(float);
    }
    if (n_sp > 0u) {
        total += n_sp * size_t(tail_floats) * sizeof(float);
        if (n_pools > 0u) {
            total += n_sp * size_t(n_pools) * impl_->idx_pool_row_bytes;
        }
        total += n_sp * 2u * size_t(cur_pos) * impl_->kv_row_bytes;
    }
    return total;
}

bool Qwen4CudaEngine::save_full_session_mem(std::vector<uint8_t>& out_buf) const {
    const uint32_t cur_pos = impl_->pos;
    if (cur_pos == 0u || impl_->token_history.size() != cur_pos) return false;

    const_cast<Impl*>(impl_.get())->flush_pending_promotes();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    CUDA_OK(cudaStreamSynchronize(impl_->copy_stream));

    const uint32_t pool_sz = impl_->m.cfg.sparse.indexer_compress;
    const uint32_t n_pools = cur_pos / pool_sz;
    const uint32_t tail_floats = pool_sz * impl_->m.cfg.sparse.indexer_head_dim;

    SessionFileHeader hdr{};
    hdr.magic = kSessionMagic;
    hdr.version = 1;
    hdr.pos = cur_pos;
    hdr.n_lin = uint32_t(impl_->d_gdn_conv.size());
    hdr.n_sparse = impl_->n_sparse;
    hdr.n_pools = n_pools;
    hdr.kv_row_bytes = uint32_t(impl_->kv_row_bytes);
    hdr.idx_pool_row_bytes = uint32_t(impl_->idx_pool_row_bytes);
    hdr.gdn_conv_floats = uint32_t(impl_->gdn_conv_floats);
    hdr.gdn_S_floats = uint32_t(impl_->gdn_S_floats);
    hdr.ple_conv_floats = impl_->d_ple_conv ? uint32_t(impl_->ple_conv_floats) : 0u;
    hdr.tail_floats = tail_floats;
    hdr.kv_direct_mirrored = impl_->kv_direct_mirrored ? 1u : 0u;
    for (int i = 0; i < 4; i++) hdr.ple_prev[i] = impl_->ple_prev[i];

    const size_t total = estimate_full_session_bytes();
    out_buf.resize(total);
    uint8_t* dst = out_buf.data();
    size_t off = 0;

    auto write_mem = [&](const void* src, size_t bytes) -> bool {
        if (bytes == 0u) return true;
        if (bytes > total - off) return false;
        std::memcpy(dst + off, src, bytes);
        off += bytes;
        return true;
    };
    auto dump_dev_mem = [&](const void* d_src, size_t bytes) -> bool {
        if (bytes == 0u) return true;
        if (bytes > total - off) return false;
        CUDA_OK(cudaMemcpy(dst + off, d_src, bytes, cudaMemcpyDeviceToHost));
        off += bytes;
        return true;
    };

    bool ok = write_mem(&hdr, sizeof(hdr));
    if (ok) ok = write_mem(impl_->token_history.data(), size_t(cur_pos) * sizeof(int32_t));

    if (ok && hdr.n_lin > 0u) {
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = dump_dev_mem(impl_->d_gdn_conv[i], impl_->gdn_conv_floats * sizeof(float));
        }
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = dump_dev_mem(impl_->d_gdn_S[i], impl_->gdn_S_floats * sizeof(float));
        }
    }
    if (ok && hdr.ple_conv_floats > 0u) {
        ok = dump_dev_mem(impl_->d_ple_conv, size_t(hdr.ple_conv_floats) * sizeof(float));
    }
    if (ok && hdr.n_sparse > 0u) {
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = dump_dev_mem(impl_->d_idx_raw_tail[sp], size_t(tail_floats) * sizeof(float));
        }
    }
    if (ok && hdr.n_sparse > 0u && n_pools > 0u) {
        const size_t pbytes = size_t(n_pools) * impl_->idx_pool_row_bytes;
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = dump_dev_mem(impl_->d_idx_pool_q8[sp], pbytes);
        }
    }
    if (ok && hdr.n_sparse > 0u) {
        const size_t total_kv_b = size_t(cur_pos) * impl_->kv_row_bytes;
        if (!impl_->kv_direct_mirrored) {
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                ok = dump_dev_mem(impl_->d_k_direct_q8[sp], total_kv_b);
                if (!ok) break;
                ok = dump_dev_mem(impl_->d_v_direct_q8[sp], total_kv_b);
            }
        } else {
            const uint32_t n_pages = (cur_pos + Impl::kKvPageTokens - 1u) / Impl::kKvPageTokens;
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, cur_pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? dump_dev_mem(impl_->ram_k_dev_pages[sp][pg], bytes)
                        : write_mem(impl_->ram_k_host_pages[sp][pg], bytes);
                }
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, cur_pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? dump_dev_mem(impl_->ram_v_dev_pages[sp][pg], bytes)
                        : write_mem(impl_->ram_v_host_pages[sp][pg], bytes);
                }
            }
        }
    }
    return ok && (off == total);
}

bool Qwen4CudaEngine::restore_full_session_mem(const std::vector<uint8_t>& in_buf) {
    if (in_buf.size() < sizeof(SessionFileHeader)) return false;
    SessionFileHeader hdr{};
    std::memcpy(&hdr, in_buf.data(), sizeof(hdr));
    const uint32_t pool_sz = impl_->m.cfg.sparse.indexer_compress;
    const uint32_t tail_floats = pool_sz * impl_->m.cfg.sparse.indexer_head_dim;
    if (hdr.magic != kSessionMagic || hdr.version != 1 ||
        hdr.pos == 0u || hdr.pos >= impl_->ecfg.max_ctx ||
        hdr.n_lin != impl_->d_gdn_conv.size() ||
        hdr.n_sparse != impl_->n_sparse ||
        hdr.n_pools != (hdr.pos / pool_sz) ||
        hdr.kv_row_bytes != impl_->kv_row_bytes ||
        hdr.idx_pool_row_bytes != impl_->idx_pool_row_bytes ||
        hdr.gdn_conv_floats != impl_->gdn_conv_floats ||
        hdr.gdn_S_floats != impl_->gdn_S_floats ||
        hdr.tail_floats != tail_floats ||
        (hdr.ple_conv_floats > 0u &&
         (!impl_->d_ple_conv || hdr.ple_conv_floats != impl_->ple_conv_floats))) {
        return false;
    }

    size_t expected = sizeof(SessionFileHeader);
    expected += size_t(hdr.pos) * sizeof(int32_t);
    if (hdr.n_lin > 0u) {
        expected += size_t(hdr.n_lin) * impl_->gdn_conv_floats * sizeof(float);
        expected += size_t(hdr.n_lin) * impl_->gdn_S_floats * sizeof(float);
    }
    if (hdr.ple_conv_floats > 0u) {
        expected += size_t(hdr.ple_conv_floats) * sizeof(float);
    }
    if (hdr.n_sparse > 0u) {
        expected += size_t(hdr.n_sparse) * size_t(tail_floats) * sizeof(float);
        if (hdr.n_pools > 0u) {
            expected += size_t(hdr.n_sparse) * size_t(hdr.n_pools) * impl_->idx_pool_row_bytes;
        }
        expected += size_t(hdr.n_sparse) * 2u * size_t(hdr.pos) * impl_->kv_row_bytes;
    }
    if (in_buf.size() < expected) return false;

    impl_->flush_pending_promotes();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    CUDA_OK(cudaStreamSynchronize(impl_->copy_stream));
    std::fill(impl_->layer_prom_pending.begin(), impl_->layer_prom_pending.end(), false);

    const uint8_t* src = in_buf.data();
    size_t off = sizeof(SessionFileHeader);
    auto read_mem = [&](void* dst, size_t bytes) -> bool {
        if (bytes == 0u) return true;
        if (bytes > in_buf.size() - off) return false;
        std::memcpy(dst, src + off, bytes);
        off += bytes;
        return true;
    };
    auto load_dev_mem = [&](void* d_dst, size_t bytes) -> bool {
        if (bytes == 0u) return true;
        if (bytes > in_buf.size() - off) return false;
        CUDA_OK(cudaMemcpy(d_dst, src + off, bytes, cudaMemcpyHostToDevice));
        off += bytes;
        return true;
    };

    std::vector<int32_t> toks(hdr.pos);
    bool ok = read_mem(toks.data(), size_t(hdr.pos) * sizeof(int32_t));

    if (ok && hdr.n_lin > 0u) {
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = load_dev_mem(impl_->d_gdn_conv[i], impl_->gdn_conv_floats * sizeof(float));
        }
        for (uint32_t i = 0; i < hdr.n_lin && ok; i++) {
            ok = load_dev_mem(impl_->d_gdn_S[i], impl_->gdn_S_floats * sizeof(float));
        }
    }
    if (ok && hdr.ple_conv_floats > 0u && impl_->d_ple_conv) {
        ok = load_dev_mem(impl_->d_ple_conv, size_t(hdr.ple_conv_floats) * sizeof(float));
    }
    if (ok && hdr.n_sparse > 0u) {
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = load_dev_mem(impl_->d_idx_raw_tail[sp], size_t(tail_floats) * sizeof(float));
        }
    }
    if (ok && hdr.n_sparse > 0u && hdr.n_pools > 0u) {
        const size_t pbytes = size_t(hdr.n_pools) * impl_->idx_pool_row_bytes;
        for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
            ok = load_dev_mem(impl_->d_idx_pool_q8[sp], pbytes);
        }
    }
    if (ok && hdr.n_sparse > 0u) {
        const size_t total_kv_b = size_t(hdr.pos) * impl_->kv_row_bytes;
        if (!hdr.kv_direct_mirrored && hdr.pos <= impl_->gpu_kv_cap) {
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                ok = load_dev_mem(impl_->d_k_direct_q8[sp], total_kv_b);
                if (!ok) break;
                ok = load_dev_mem(impl_->d_v_direct_q8[sp], total_kv_b);
            }
        } else {
            const uint32_t n_pages = (hdr.pos + Impl::kKvPageTokens - 1u) / Impl::kKvPageTokens;
            for (uint32_t sp = 0; sp < hdr.n_sparse && ok; sp++) {
                impl_->ensure_kv_pages_mapped(sp, hdr.pos - 1u);
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, hdr.pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? load_dev_mem(impl_->ram_k_dev_pages[sp][pg], bytes)
                        : read_mem(impl_->ram_k_host_pages[sp][pg], bytes);
                }
                for (uint32_t pg = 0; pg < n_pages && ok; pg++) {
                    const uint32_t n_tok_pg = std::min<uint32_t>(
                        Impl::kKvPageTokens, hdr.pos - pg * Impl::kKvPageTokens);
                    const size_t bytes = size_t(n_tok_pg) * impl_->kv_row_bytes;
                    ok = impl_->ram_k_is_vram[sp][pg]
                        ? load_dev_mem(impl_->ram_v_dev_pages[sp][pg], bytes)
                        : read_mem(impl_->ram_v_host_pages[sp][pg], bytes);
                }
                if (ok && hdr.pos <= impl_->gpu_kv_cap) {
                    if (impl_->ram_k_is_vram[sp][0]) {
                        CUDA_OK(cudaMemcpy(impl_->d_k_direct_q8[sp], impl_->ram_k_dev_pages[sp][0],
                                           total_kv_b, cudaMemcpyDeviceToDevice));
                        CUDA_OK(cudaMemcpy(impl_->d_v_direct_q8[sp], impl_->ram_v_dev_pages[sp][0],
                                           total_kv_b, cudaMemcpyDeviceToDevice));
                    } else {
                        CUDA_OK(cudaMemcpy(impl_->d_k_direct_q8[sp], impl_->ram_k_host_pages[sp][0],
                                           total_kv_b, cudaMemcpyHostToDevice));
                        CUDA_OK(cudaMemcpy(impl_->d_v_direct_q8[sp], impl_->ram_v_host_pages[sp][0],
                                           total_kv_b, cudaMemcpyHostToDevice));
                    }
                }
            }
        }
    }
    if (!ok) return false;

    impl_->pos = hdr.pos;
    impl_->mtp_kv_count = 0;
    impl_->emb_copy_pending = false;
    impl_->ple_copy_pending = false;
    impl_->kv_direct_mirrored = (hdr.kv_direct_mirrored != 0u);
    impl_->token_history = std::move(toks);
    impl_->rebuild_shortlist_from_history();
    impl_->ngram_reset();
    for (int i = 0; i < 4; i++) impl_->ple_prev[i] = hdr.ple_prev[i];
    impl_->reset_kv_cache_tags();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    return true;
}

namespace {
struct MoeProfileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t hidden;
    uint32_t expert_ff;
    uint32_t has_mtp;
    uint32_t reserved;
};
static constexpr uint32_t kMoeProfMagic = 0x31504D38u;
}  // namespace

bool Qwen4CudaEngine::save_moe_profile(const std::string& file_path) const {
    const std::string tmp_path = file_path + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) return false;

    const auto& cfg = impl_->m.cfg;
    MoeProfileHeader hdr{};
    hdr.magic = kMoeProfMagic;
    hdr.version = 1u;
    hdr.n_layers = cfg.n_layers;
    hdr.n_experts = cfg.moe.n_experts;
    hdr.hidden = cfg.hidden;
    hdr.expert_ff = cfg.moe.expert_ff;
    hdr.has_mtp = (impl_->mtp_ready && impl_->mtp_moe_cache.n_slots > 0u) ? 1u : 0u;
    hdr.reserved = 0u;

    auto write_all = [&](const void* ptr, size_t bytes) -> bool {
        return bytes == 0 || std::fwrite(ptr, 1, bytes, f) == bytes;
    };
    struct Pair { uint32_t eid; uint32_t freq; };
    std::vector<Pair> pairs;
    pairs.reserve(cfg.moe.n_experts);

    auto write_cache = [&](const LayerMoeCache& mc) -> bool {
        pairs.clear();
        for (uint32_t e = 0; e < uint32_t(mc.freq.size()); e++) {
            if (mc.freq[e] > 0u) pairs.push_back({e, mc.freq[e]});
        }
        std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
            if (a.freq != b.freq) return a.freq > b.freq;
            return a.eid < b.eid;
        });
        const uint32_t cnt = uint32_t(pairs.size());
        if (!write_all(&cnt, sizeof(cnt))) return false;
        return write_all(pairs.data(), size_t(cnt) * sizeof(Pair));
    };

    bool ok = write_all(&hdr, sizeof(hdr));
    for (uint32_t il = 0; il < cfg.n_layers && ok; il++) {
        ok = write_cache(impl_->moe_cache[il]);
    }
    if (ok && hdr.has_mtp) {
        ok = write_cache(impl_->mtp_moe_cache);
    }

    if (std::fflush(f) != 0 || std::ferror(f)) ok = false;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        std::remove(tmp_path.c_str());
        return false;
    }
    std::remove(file_path.c_str());
    return std::rename(tmp_path.c_str(), file_path.c_str()) == 0;
}

bool Qwen4CudaEngine::load_moe_profile(const std::string& file_path) {
    FILE* f = std::fopen(file_path.c_str(), "rb");
    if (!f) return false;

    auto read_all = [&](void* ptr, size_t bytes) -> bool {
        return bytes == 0 || std::fread(ptr, 1, bytes, f) == bytes;
    };

    const auto& cfg = impl_->m.cfg;
    MoeProfileHeader hdr{};
    if (!read_all(&hdr, sizeof(hdr)) ||
        hdr.magic != kMoeProfMagic || hdr.version != 1u ||
        hdr.n_layers != cfg.n_layers ||
        hdr.n_experts != cfg.moe.n_experts ||
        hdr.hidden != cfg.hidden ||
        hdr.expert_ff != cfg.moe.expert_ff) {
        std::fclose(f);
        return false;
    }

    impl_->flush_pending_promotes();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    CUDA_OK(cudaStreamSynchronize(impl_->copy_stream));
    std::fill(impl_->layer_prom_pending.begin(), impl_->layer_prom_pending.end(), false);

    struct Pair { uint32_t eid; uint32_t freq; };
    std::vector<Pair> pairs;
    pairs.reserve(cfg.moe.n_experts);

    auto load_cache = [&](LayerMoeCache& mc, const Qwen4BlockWeights& b, const DeviceBlock& db) -> bool {
        uint32_t cnt = 0u;
        if (!read_all(&cnt, sizeof(cnt)) || cnt > cfg.moe.n_experts) return false;
        pairs.resize(cnt);
        if (!read_all(pairs.data(), size_t(cnt) * sizeof(Pair))) return false;
        // If all experts of this layer are already 100% preloaded in VRAM, preserve them intact!
        if (mc.n_slots >= cfg.moe.n_experts && mc.next_free_slot >= cfg.moe.n_experts) {
            return true;
        }
        uint32_t max_f = 0u;
        for (const auto& p : pairs) {
            if (p.eid >= cfg.moe.n_experts) return false;
            if (p.freq > max_f) max_f = p.freq;
        }
        std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& c) {
            if (a.freq != c.freq) return a.freq > c.freq;
            return a.eid < c.eid;
        });

        std::fill(mc.expert_to_slot.begin(), mc.expert_to_slot.end(), -1);
        std::fill(mc.slot_to_expert.begin(), mc.slot_to_expert.end(), -1);
        std::fill(mc.freq.begin(), mc.freq.end(), 0u);
        mc.next_free_slot = 0u;

        // Normalize frequencies gently into [1..8] so live session traffic adapts smoothly
        for (const auto& p : pairs) {
            if (p.freq == 0u) continue;
            const uint32_t nf = (max_f > 8u)
                ? std::max<uint32_t>(1u, uint32_t((uint64_t(p.freq) * 8u + max_f - 1u) / max_f))
                : p.freq;
            mc.freq[p.eid] = nf;
        }

        if (mc.n_slots == 0u || !mc.d_pool) return true;
        const auto* g_base = static_cast<const uint8_t*>(b.ffn_gate_exps.data);
        const auto* u_base = static_cast<const uint8_t*>(b.ffn_up_exps.data);
        const auto* d_base = static_cast<const uint8_t*>(b.ffn_down_exps.data);

        for (uint32_t i = 0; i < cnt && mc.next_free_slot < mc.n_slots; i++) {
            const uint32_t eid = pairs[i].eid;
            if (mc.expert_to_slot[eid] >= 0) continue;
            const uint32_t sl = mc.next_free_slot++;
            uint8_t* dst = mc.d_pool + size_t(sl) * db.exp_total_bytes;
            const uint8_t* src_g = g_base + size_t(eid) * db.exp_gate_bytes;
            const uint8_t* src_u = u_base + size_t(eid) * db.exp_up_bytes;
            const uint8_t* src_d = d_base + size_t(eid) * db.exp_down_bytes;

            if (db.exp_total_bytes <= impl_->h_promote_cap) {
                const uint32_t ridx = impl_->promote_ring_idx++ % Impl::kPromoteRing;
                CUDA_OK(cudaEventSynchronize(impl_->promote_ev[ridx]));
                uint8_t* buf = impl_->h_promote_ring[ridx];
                std::memcpy(buf, src_g, db.exp_gate_bytes);
                std::memcpy(buf + db.exp_gate_bytes, src_u, db.exp_up_bytes);
                std::memcpy(buf + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes);
                CUDA_OK(cudaMemcpyAsync(dst, buf, db.exp_total_bytes,
                                        cudaMemcpyHostToDevice, impl_->copy_stream));
                CUDA_OK(cudaEventRecord(impl_->promote_ev[ridx], impl_->copy_stream));
            } else {
                CUDA_OK(cudaMemcpy(dst, src_g, db.exp_gate_bytes, cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes, src_u, db.exp_up_bytes, cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(dst + db.exp_gate_bytes + db.exp_up_bytes, src_d, db.exp_down_bytes, cudaMemcpyHostToDevice));
            }
            mc.expert_to_slot[eid] = int32_t(sl);
            mc.slot_to_expert[sl] = int32_t(eid);
        }
        return true;
    };

    bool ok = true;
    for (uint32_t il = 0; il < cfg.n_layers && ok; il++) {
        ok = load_cache(impl_->moe_cache[il], impl_->m.blocks[il], impl_->d_blocks[il]);
    }
    if (ok && hdr.has_mtp) {
        if (impl_->mtp_ready && impl_->mtp_moe_cache.n_slots > 0u) {
            ok = load_cache(impl_->mtp_moe_cache, impl_->m.blocks[cfg.n_layers], impl_->d_mtp_block);
        } else {
            uint32_t cnt = 0u;
            if (!read_all(&cnt, sizeof(cnt)) || cnt > cfg.moe.n_experts) {
                ok = false;
            } else if (cnt > 0u) {
                pairs.resize(cnt);
                ok = read_all(pairs.data(), size_t(cnt) * sizeof(Pair));
            }
        }
    }

    std::fclose(f);
    CUDA_OK(cudaStreamSynchronize(impl_->copy_stream));
    return ok;
}

const std::vector<int32_t>& Qwen4CudaEngine::token_history() const {
    return impl_->token_history;
}

void Qwen4CudaEngine::populate_synthetic_context(uint32_t target_pos) {
    F8_CHECK(target_pos < impl_->ecfg.max_ctx, "target_pos >= max_ctx");
    const auto& cfg = impl_->m.cfg;
    const uint32_t pool_sz = cfg.sparse.indexer_compress;
    const uint32_t idx_dim = cfg.sparse.indexer_head_dim;
    const uint32_t n_pools = target_pos / pool_sz;
    const uint32_t n_pages = (target_pos + Impl::kKvPageTokens - 1) / Impl::kKvPageTokens;

    // Fill RAM Q8_0 KV pages with deterministic non-zero Q8_0 data so pages are resident in RAM,
    // and quantize synthetic pooled indexer keys to Q8_0!
    std::vector<uint8_t> q8_buf(size_t(n_pools) * impl_->idx_pool_row_bytes);
    std::vector<float> ftmp(idx_dim);
    uint32_t rng = 0x12345678u;
    for (uint32_t p = 0; p < n_pools; p++) {
        for (uint32_t d = 0; d < idx_dim; d++) {
            rng = rng * 1664525u + 1013904223u;
            // Small values in [-0.5, 0.5] so indexer scores vary realistically across 62,500 pools!
            ftmp[d] = (float(int32_t(rng >> 16) - 32768) / 65536.0f);
        }
        cu::quantize_row_q8_0_cpu(ftmp.data(), q8_buf.data() + size_t(p) * impl_->idx_pool_row_bytes, idx_dim);
    }
    const size_t page_bytes = size_t(Impl::kKvPageTokens) * impl_->kv_row_bytes;
    for (uint32_t sp = 0; sp < impl_->n_sparse; sp++) {
        if (target_pos > 0) {
            impl_->ensure_kv_pages_mapped(sp, target_pos - 1);
            for (uint32_t pg = 0; pg < n_pages; pg++) {
                if (impl_->ram_k_is_vram[sp][pg]) {
                    CUDA_OK(cudaMemset(impl_->ram_k_dev_pages[sp][pg], 0x11, page_bytes));
                    CUDA_OK(cudaMemset(impl_->ram_v_dev_pages[sp][pg], 0x11, page_bytes));
                } else {
                    std::memset(impl_->ram_k_host_pages[sp][pg], 0x11, page_bytes);
                    std::memset(impl_->ram_v_host_pages[sp][pg], 0x11, page_bytes);
                }
            }
        }
        if (n_pools > 0) {
            CUDA_OK(cudaMemcpy(impl_->d_idx_pool_q8[sp], q8_buf.data(),
                               q8_buf.size(), cudaMemcpyHostToDevice));
        }
    }
    impl_->pos = target_pos;
    impl_->kv_direct_mirrored = true;
    impl_->reset_kv_cache_tags();
    CUDA_OK(cudaStreamSynchronize(impl_->stream));
    impl_->token_history.assign(target_pos, 220);
    impl_->reset_shortlist_extras();
    impl_->ngram_reset();
}

}  // namespace f8
