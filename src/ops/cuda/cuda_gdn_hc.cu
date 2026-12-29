#include "ops/cuda/cuda_common.cuh"

namespace f8::cu {

// ---- HC kernels -------------------------------------------------------------

__global__ void k_hc_init(const float* __restrict__ emb, float* __restrict__ res_hc,
                          uint32_t hc, uint32_t hidden) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float v = emb[i];
    for (uint32_t s = 0; s < hc; s++) res_hc[s * hidden + i] = v;
}

void launch_hc_init(const float* d_emb, float* d_res_hc, uint32_t hc,
                    uint32_t hidden, cudaStream_t stream) {
    k_hc_init<<<(hidden + 255) / 256, 256, 0, stream>>>(d_emb, d_res_hc, hc, hidden);
}

__global__ void k_hc_rmsnorm(const float* __restrict__ streams,
                             const float* __restrict__ norm_w,
                             float* __restrict__ xn,
                             uint32_t hidden, float eps) {
    const uint32_t s = blockIdx.x;
    const float* x = streams + size_t(s) * hidden;
    const float* w = norm_w + size_t(s) * hidden;
    float* y = xn + size_t(s) * hidden;
    __shared__ float smem[32];
    __shared__ float s_inv;
    float sq = 0.0f;
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
        float tot = block_sum(sq, smem);
        if (threadIdx.x == 0) s_inv = rsqrtf(tot / float(hidden) + eps);
        __syncthreads();
        const float inv = s_inv;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            float4 nw = w4[i];
            y4[i] = make_float4(v.x * inv * nw.x, v.y * inv * nw.y,
                                v.z * inv * nw.z, v.w * inv * nw.w);
        }
        return;
    }
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = x[i];
        sq = fmaf(v, v, sq);
    }
    float tot = block_sum(sq, smem);
    if (threadIdx.x == 0) s_inv = rsqrtf(tot / float(hidden) + eps);
    __syncthreads();
    float inv = s_inv;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        y[i] = x[i] * inv * w[i];
    }
}

void launch_hc_rmsnorm(const float* d_streams, const float* d_norm_w, float* d_xn,
                       uint32_t hc, uint32_t hidden, float eps, cudaStream_t stream) {
    k_hc_rmsnorm<<<hc, 256, 0, stream>>>(d_streams, d_norm_w, d_xn, hidden, eps);
}

__global__ void k_hc_lo_silu_split(float* __restrict__ lo, float* __restrict__ inject,
                                   uint32_t lr, uint32_t hc) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    float inv_hc = 1.0f / float(hc);
    if (i < lr) {
        lo[i] = d_silu(lo[i] * inv_hc);
    } else if (inject && i < lr + hc) {
        inject[i - lr] = lo[i] * inv_hc;
    }
}

void launch_hc_lo_silu_split(float* d_lo, float* d_inject, uint32_t lr, uint32_t hc,
                             cudaStream_t stream) {
    uint32_t n = lr + (d_inject ? hc : 0);
    k_hc_lo_silu_split<<<(n + 255) / 256, 256, 0, stream>>>(d_lo, d_inject, lr, hc);
}

__global__ void k_hc_mix_reduce(const float* __restrict__ xn, const float* __restrict__ gate,
                                float* __restrict__ mixed, uint32_t hc, uint32_t hidden) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;
        const float inv_hc = 1.0f / float(hc);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* xn4 = reinterpret_cast<const float4*>(xn);
        const float4* g4 = reinterpret_cast<const float4*>(gate);
        for (uint32_t s = 0; s < hc; s++) {
            const uint32_t idx = s * n4 + i;
            const float4 x = xn4[idx];
            const float4 g = g4[idx];
            acc.x = fmaf(x.x, d_sigmoid(g.x), acc.x);
            acc.y = fmaf(x.y, d_sigmoid(g.y), acc.y);
            acc.z = fmaf(x.z, d_sigmoid(g.z), acc.z);
            acc.w = fmaf(x.w, d_sigmoid(g.w), acc.w);
        }
        reinterpret_cast<float4*>(mixed)[i] =
            make_float4(acc.x * inv_hc, acc.y * inv_hc, acc.z * inv_hc, acc.w * inv_hc);
        return;
    }
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc; s++) {
        uint32_t idx = s * hidden + i;
        acc = fmaf(xn[idx], d_sigmoid(gate[idx]), acc);
    }
    mixed[i] = acc / float(hc);
}

void launch_hc_mix_reduce(const float* d_xn, const float* d_gate, float* d_mixed,
                          uint32_t hc, uint32_t hidden, cudaStream_t stream) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        k_hc_mix_reduce<<<(n4 + 63u) / 64u, 64, 0, stream>>>(d_xn, d_gate, d_mixed, hc, hidden);
    } else {
        k_hc_mix_reduce<<<(hidden + 255) / 256, 256, 0, stream>>>(d_xn, d_gate, d_mixed, hc, hidden);
    }
}

__global__ void k_hc_combine(float* __restrict__ streams, const float* __restrict__ block_out,
                             const float* __restrict__ inject, uint32_t hc, uint32_t hidden) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;
        const float4 b = reinterpret_cast<const float4*>(block_out)[i];
        float4* st4 = reinterpret_cast<float4*>(streams);
        for (uint32_t s = 0; s < hc; s++) {
            const float w = 2.0f * d_sigmoid(inject[s]);
            float4 cur = st4[s * n4 + i];
            st4[s * n4 + i] = make_float4(fmaf(b.x, w, cur.x), fmaf(b.y, w, cur.y),
                                          fmaf(b.z, w, cur.z), fmaf(b.w, w, cur.w));
        }
        return;
    }
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float b = block_out[i];
    for (uint32_t s = 0; s < hc; s++) {
        float w = 2.0f * d_sigmoid(inject[s]);
        streams[s * hidden + i] = fmaf(b, w, streams[s * hidden + i]);
    }
}

void launch_hc_combine(float* d_streams, const float* d_block_out, const float* d_inject,
                       uint32_t hc, uint32_t hidden, cudaStream_t stream) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        k_hc_combine<<<(n4 + 63u) / 64u, 64, 0, stream>>>(d_streams, d_block_out, d_inject, hc, hidden);
    } else {
        k_hc_combine<<<(hidden + 255) / 256, 256, 0, stream>>>(d_streams, d_block_out, d_inject, hc, hidden);
    }
}

__global__ void k_hc_combine_add(float* __restrict__ streams, const float* __restrict__ block_out,
                                 const float* __restrict__ add_buf, const float* __restrict__ inject,
                                 uint32_t hc, uint32_t hidden) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;
        const float4 b0 = reinterpret_cast<const float4*>(block_out)[i];
        const float4 a0 = reinterpret_cast<const float4*>(add_buf)[i];
        const float4 b = make_float4(b0.x + a0.x, b0.y + a0.y, b0.z + a0.z, b0.w + a0.w);
        float4* st4 = reinterpret_cast<float4*>(streams);
        for (uint32_t s = 0; s < hc; s++) {
            const float w = 2.0f * d_sigmoid(inject[s]);
            float4 cur = st4[s * n4 + i];
            st4[s * n4 + i] = make_float4(fmaf(b.x, w, cur.x), fmaf(b.y, w, cur.y),
                                          fmaf(b.z, w, cur.z), fmaf(b.w, w, cur.w));
        }
        return;
    }
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float b = block_out[i] + add_buf[i];
    for (uint32_t s = 0; s < hc; s++) {
        float w = 2.0f * d_sigmoid(inject[s]);
        streams[s * hidden + i] = fmaf(b, w, streams[s * hidden + i]);
    }
}

void launch_hc_combine_add(float* d_streams, const float* d_block_out, const float* d_add,
                           const float* d_inject, uint32_t hc, uint32_t hidden, cudaStream_t stream) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        k_hc_combine_add<<<(n4 + 63u) / 64u, 64, 0, stream>>>(d_streams, d_block_out, d_add, d_inject, hc, hidden);
    } else {
        k_hc_combine_add<<<(hidden + 255) / 256, 256, 0, stream>>>(d_streams, d_block_out, d_add, d_inject, hc, hidden);
    }
}

// ---- Gated DeltaNet (GDN) fused kernels -------------------------------------

__global__ void k_gdn_conv_silu(const float* __restrict__ proj,
                                const float* __restrict__ conv_w,
                                float* __restrict__ conv_state,
                                float* __restrict__ qkv,
                                uint32_t conv_dim, uint32_t kernel) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float x = proj[c];
    float acc = 0.0f;
    for (uint32_t d = 0; d + 1 < kernel; d++) {
        acc = fmaf(conv_w[size_t(d) * conv_dim + c], conv_state[size_t(d) * conv_dim + c], acc);
    }
    acc = fmaf(conv_w[size_t(kernel - 1) * conv_dim + c], x, acc);
    qkv[c] = d_silu(acc);
    for (uint32_t d = 0; d + 2 < kernel; d++) {
        conv_state[size_t(d) * conv_dim + c] = conv_state[size_t(d + 1) * conv_dim + c];
    }
    conv_state[size_t(kernel - 2) * conv_dim + c] = x;
}

void launch_gdn_conv_silu(const float* d_proj, const float* d_conv_w,
                          float* d_conv_state, float* d_qkv,
                          uint32_t conv_dim, uint32_t kernel, cudaStream_t stream) {
    k_gdn_conv_silu<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
        d_proj, d_conv_w, d_conv_state, d_qkv, conv_dim, kernel);
}

// 1 block per v-head (32 blocks), 128 threads (= head_dim) per block!
// Fuses: L2-norm(q,k) + q_scale + tile(h % H_k) + S decay + delta update +
//        att = S^T q + per-head RMSNorm * ssm_norm * sigmoid(z) in ONE kernel!
__global__ void k_gdn_recurrent_gated(const float* __restrict__ qkv,
                                      const float* __restrict__ z,
                                      const float* __restrict__ ba,
                                      const float* __restrict__ dt_bias,
                                      const float* __restrict__ ssm_a,
                                      const float* __restrict__ ssm_norm,
                                      float* __restrict__ S,
                                      float* __restrict__ att,
                                      uint32_t n_k_heads, uint32_t n_v_heads,
                                      uint32_t head_dim, float eps) {
    const uint32_t h = blockIdx.x;       // 0..31
    const uint32_t tid = threadIdx.x;    // 0..127 (== vv and kk)
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * head_dim;

    __shared__ float sq_arr[128];
    __shared__ float sk_arr[128];
    __shared__ float smem[32];
    __shared__ float s_inv_q, s_inv_k, s_inv_rms;

    float q_raw = qkv[kh * head_dim + tid];
    float k_raw = qkv[key_dim + kh * head_dim + tid];
    float q_sq = block_sum(q_raw * q_raw, smem);
    if (tid == 0) s_inv_q = rsqrtf(q_sq + eps) * rsqrtf(float(head_dim));
    __syncthreads();
    float k_sq = block_sum(k_raw * k_raw, smem);
    if (tid == 0) s_inv_k = rsqrtf(k_sq + eps);
    __syncthreads();

    sq_arr[tid] = q_raw * s_inv_q;
    sk_arr[tid] = k_raw * s_inv_k;
    __syncthreads();

    const float beta = d_sigmoid(ba[h]);
    const float g_exp = __expf(ssm_a[h] * d_softplus(ba[n_v_heads + h] + dt_bias[h]));
    const float v_val = qkv[2 * key_dim + h * head_dim + tid];

    // S layout: [n_v_heads][k_dim=128][v_dim=128]
    // Thread `tid` owns column `vv = tid` across all 128 rows `kk = 0..127` -> coalesced!
    float* Sh = S + size_t(h) * head_dim * head_dim;

    float kv_mem = 0.0f;
    for (uint32_t kk = 0; kk < head_dim; kk++) {
        float s_val = Sh[kk * head_dim + tid] * g_exp;
        Sh[kk * head_dim + tid] = s_val;
        kv_mem = fmaf(sk_arr[kk], s_val, kv_mem);
    }

    const float delta = (v_val - kv_mem) * beta;
    float o = 0.0f;
    for (uint32_t kk = 0; kk < head_dim; kk++) {
        float s_val = fmaf(sk_arr[kk], delta, Sh[kk * head_dim + tid]);
        Sh[kk * head_dim + tid] = s_val;
        o = fmaf(sq_arr[kk], s_val, o);
    }

    float o_sq = block_sum(o * o, smem);
    if (tid == 0) s_inv_rms = rsqrtf(o_sq / float(head_dim) + eps);
    __syncthreads();

    float z_val = z[h * head_dim + tid];
    att[h * head_dim + tid] = o * s_inv_rms * ssm_norm[tid] * d_sigmoid(z_val);
}

// 512-thread Register-Resident GDN single-token kernel (head_dim==128):
//   sr[32] lives 100% in hardware registers (0 bytes stack, 0 spill!) -> 1 read + 1 write of S (4.2x faster!)
__global__ void k_gdn_recurrent_gated_reg512(const float* __restrict__ qkv,
                                             const float* __restrict__ z,
                                             const float* __restrict__ ba,
                                             const float* __restrict__ dt_bias,
                                             const float* __restrict__ ssm_a,
                                             const float* __restrict__ ssm_norm,
                                             float* __restrict__ S,
                                             float* __restrict__ att,
                                             uint32_t n_k_heads, uint32_t n_v_heads,
                                             float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;   // 0..511
    const uint32_t qid = tid >> 7;      // 0..3 (32 rows each)
    const uint32_t col = tid & 127u;    // 0..127
    const uint32_t k_off = qid * 32u;
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * 128u;

    __shared__ float sq_arr[128], sk_arr[128], sh_red[4][128];
    __shared__ float sh_wq[4], sh_wk[4], s_inv_q, s_inv_k, s_inv_rms;

    float* Sh = S + size_t(h) * 16384u;
    float sr[32];
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) sr[k] = Sh[(k_off + k) * 128u + col];

    float qr = 0.0f, kr = 0.0f;
    if (qid == 0) {
        qr = qkv[kh * 128u + col];
        kr = qkv[key_dim + kh * 128u + col];
        float wq = warp_sum(qr * qr);
        float wk = warp_sum(kr * kr);
        if ((col & 31u) == 0) { sh_wq[col >> 5] = wq; sh_wk[col >> 5] = wk; }
    }
    __syncthreads();
    if (tid == 0) {
        s_inv_q = rsqrtf(sh_wq[0] + sh_wq[1] + sh_wq[2] + sh_wq[3] + eps) * rsqrtf(128.0f);
        s_inv_k = rsqrtf(sh_wk[0] + sh_wk[1] + sh_wk[2] + sh_wk[3] + eps);
    }
    __syncthreads();
    if (qid == 0) { sq_arr[col] = qr * s_inv_q; sk_arr[col] = kr * s_inv_k; }
    __syncthreads();

    const float beta = d_sigmoid(ba[h]);
    const float g_exp = __expf(ssm_a[h] * d_softplus(ba[n_v_heads + h] + dt_bias[h]));

    float kv_p = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) {
        float sv = sr[k] * g_exp;
        sr[k] = sv;
        kv_p = fmaf(sk_arr[k_off + k], sv, kv_p);
    }
    sh_red[qid][col] = kv_p;
    __syncthreads();
    if (qid == 0) {
        const float kv = sh_red[0][col] + sh_red[1][col] + sh_red[2][col] + sh_red[3][col];
        const float v_val = qkv[2u * key_dim + h * 128u + col];
        sh_red[0][col] = (v_val - kv) * beta;
    }
    __syncthreads();
    const float delta = sh_red[0][col];

    float o_p = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) {
        float sv = fmaf(sk_arr[k_off + k], delta, sr[k]);
        Sh[(k_off + k) * 128u + col] = sv;
        o_p = fmaf(sq_arr[k_off + k], sv, o_p);
    }
    sh_red[qid][col] = o_p;
    __syncthreads();

    float o_val = 0.0f;
    if (qid == 0) {
        o_val = sh_red[0][col] + sh_red[1][col] + sh_red[2][col] + sh_red[3][col];
        float wo = warp_sum(o_val * o_val);
        if ((col & 31u) == 0) sh_wq[col >> 5] = wo;
    }
    __syncthreads();
    if (tid == 0) {
        s_inv_rms = rsqrtf((sh_wq[0] + sh_wq[1] + sh_wq[2] + sh_wq[3]) / 128.0f + eps);
    }
    __syncthreads();
    if (qid == 0) {
        att[h * 128u + col] = o_val * s_inv_rms * ssm_norm[col] * d_sigmoid(z[h * 128u + col]);
    }
}

void launch_gdn_recurrent_gated(const float* d_qkv, const float* d_z,
                                const float* d_ba, const float* d_dt_bias,
                                const float* d_ssm_a, const float* d_ssm_norm,
                                float* d_S, float* d_att,
                                uint32_t n_k_heads, uint32_t n_v_heads,
                                uint32_t head_dim, float eps, cudaStream_t stream) {
    if (head_dim == 128u) {
        k_gdn_recurrent_gated_reg512<<<n_v_heads, 512, 0, stream>>>(
            d_qkv, d_z, d_ba, d_dt_bias, d_ssm_a, d_ssm_norm, d_S, d_att,
            n_k_heads, n_v_heads, eps);
    } else {
        k_gdn_recurrent_gated<<<n_v_heads, head_dim, 0, stream>>>(
            d_qkv, d_z, d_ba, d_dt_bias, d_ssm_a, d_ssm_norm, d_S, d_att,
            n_k_heads, n_v_heads, head_dim, eps);
    }
}


__global__ void k_hc_init_batch(const float* __restrict__ emb, float* __restrict__ res_hc,
                                uint32_t hc, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const float v = emb[size_t(t) * hidden + i];
    float* dst = res_hc + size_t(t) * hc * hidden;
    for (uint32_t s = 0; s < hc; s++) dst[s * hidden + i] = v;
}

void launch_hc_init_batch(const float* d_emb, float* d_res_hc, uint32_t hc,
                          uint32_t hidden, uint32_t B, cudaStream_t stream) {
    dim3 grid((hidden + 255) / 256, B);
    k_hc_init_batch<<<grid, 256, 0, stream>>>(d_emb, d_res_hc, hc, hidden);
}

__global__ void k_hc_rmsnorm_batch(const float* __restrict__ streams,
                                   const float* __restrict__ norm_w,
                                   float* __restrict__ xn,
                                   uint32_t hc, uint32_t hidden, float eps) {
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const size_t t_off = size_t(t) * hc * hidden + size_t(s) * hidden;
    const float* xs = streams + t_off;
    const float* nw = norm_w + size_t(s) * hidden;
    float* dst = xn + t_off;

    __shared__ float smem[32];
    __shared__ float s_inv;
    float sq = 0.0f;
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xs);
        const float4* w4 = reinterpret_cast<const float4*>(nw);
        float4* y4 = reinterpret_cast<float4*>(dst);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
        float tot = block_sum(sq, smem);
        if (threadIdx.x == 0) s_inv = rsqrtf(tot / float(hidden) + eps);
        __syncthreads();
        const float inv = s_inv;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            float4 w = w4[i];
            y4[i] = make_float4(v.x * inv * w.x, v.y * inv * w.y,
                                v.z * inv * w.z, v.w * inv * w.w);
        }
        return;
    }
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = xs[i];
        sq = fmaf(v, v, sq);
    }
    float tot = block_sum(sq, smem);
    if (threadIdx.x == 0) s_inv = rsqrtf(tot / float(hidden) + eps);
    __syncthreads();
    float inv = s_inv;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = xs[i] * inv * nw[i];
    }
}

void launch_hc_rmsnorm_batch(const float* d_streams, const float* d_norm_w, float* d_xn,
                             uint32_t hc, uint32_t hidden, uint32_t B, float eps,
                             cudaStream_t stream) {
    dim3 grid(hc, B);
    k_hc_rmsnorm_batch<<<grid, 256, 0, stream>>>(d_streams, d_norm_w, d_xn, hc, hidden, eps);
}

__global__ void k_hc_lo_silu_split_batch(float* __restrict__ lo,
                                         float* __restrict__ lo_compact,
                                         float* __restrict__ inject,
                                         uint32_t lr, uint32_t hc, uint32_t stride_lo) {
    const uint32_t t = blockIdx.x;
    const uint32_t i = threadIdx.x;
    const float inv_hc = 1.0f / float(hc);
    float* lot = lo + size_t(t) * stride_lo;
    if (i < lr) {
        float v = d_silu(lot[i] * inv_hc);
        if (lo_compact) lo_compact[size_t(t) * lr + i] = v;
        else lot[i] = v;
    } else if (i < lr + hc && inject) {
        inject[size_t(t) * hc + (i - lr)] = lot[i] * inv_hc;
    }
}

void launch_hc_lo_silu_split_batch(float* d_lo, float* d_lo_compact, float* d_inject,
                                   uint32_t lr, uint32_t hc, uint32_t B, cudaStream_t stream) {
    const uint32_t stride_lo = d_inject ? (lr + hc) : lr;
    k_hc_lo_silu_split_batch<<<B, lr + hc, 0, stream>>>(d_lo, d_lo_compact, d_inject, lr, hc, stride_lo);
}

__global__ void k_hc_mix_reduce_batch(const float* __restrict__ xn,
                                      const float* __restrict__ gate,
                                      float* __restrict__ mixed,
                                      uint32_t hc, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;
        const float inv_hc = 1.0f / float(hc);
        const size_t base4 = size_t(t) * hc * n4;
        const float4* xn4 = reinterpret_cast<const float4*>(xn);
        const float4* g4 = reinterpret_cast<const float4*>(gate);
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0; s < hc; s++) {
            const size_t idx = base4 + size_t(s) * n4 + i;
            const float4 x = xn4[idx];
            const float4 g = g4[idx];
            sum.x = fmaf(x.x, d_sigmoid(g.x), sum.x);
            sum.y = fmaf(x.y, d_sigmoid(g.y), sum.y);
            sum.z = fmaf(x.z, d_sigmoid(g.z), sum.z);
            sum.w = fmaf(x.w, d_sigmoid(g.w), sum.w);
        }
        reinterpret_cast<float4*>(mixed)[size_t(t) * n4 + i] =
            make_float4(sum.x * inv_hc, sum.y * inv_hc, sum.z * inv_hc, sum.w * inv_hc);
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const size_t base = size_t(t) * hc * hidden;
    float sum = 0.0f;
    for (uint32_t s = 0; s < hc; s++) {
        size_t idx = base + size_t(s) * hidden + i;
        sum = fmaf(xn[idx], d_sigmoid(gate[idx]), sum);
    }
    mixed[size_t(t) * hidden + i] = sum * (1.0f / float(hc));
}

void launch_hc_mix_reduce_batch(const float* d_xn, const float* d_gate, float* d_mixed,
                                uint32_t hc, uint32_t hidden, uint32_t B,
                                cudaStream_t stream) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        dim3 grid((n4 + 63u) / 64u, B);
        k_hc_mix_reduce_batch<<<grid, 64, 0, stream>>>(d_xn, d_gate, d_mixed, hc, hidden);
    } else {
        dim3 grid((hidden + 255) / 256, B);
        k_hc_mix_reduce_batch<<<grid, 256, 0, stream>>>(d_xn, d_gate, d_mixed, hc, hidden);
    }
}

__global__ void k_hc_combine_batch(float* __restrict__ streams,
                                   const float* __restrict__ block_out,
                                   const float* __restrict__ inject,
                                   uint32_t hc, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;
        const float4 b = reinterpret_cast<const float4*>(block_out)[size_t(t) * n4 + i];
        const float* inj = inject + size_t(t) * hc;
        float4* st4 = reinterpret_cast<float4*>(streams) + size_t(t) * hc * n4;
        for (uint32_t s = 0; s < hc; s++) {
            const float w = 2.0f * d_sigmoid(inj[s]);
            float4 cur = st4[size_t(s) * n4 + i];
            st4[size_t(s) * n4 + i] = make_float4(fmaf(b.x, w, cur.x), fmaf(b.y, w, cur.y),
                                                  fmaf(b.z, w, cur.z), fmaf(b.w, w, cur.w));
        }
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const float b = block_out[size_t(t) * hidden + i];
    const float* inj = inject + size_t(t) * hc;
    float* st = streams + size_t(t) * hc * hidden;
    for (uint32_t s = 0; s < hc; s++) {
        st[size_t(s) * hidden + i] = fmaf(b, 2.0f * d_sigmoid(inj[s]), st[size_t(s) * hidden + i]);
    }
}

void launch_hc_combine_batch(float* d_streams, const float* d_block_out,
                             const float* d_inject, uint32_t hc, uint32_t hidden,
                             uint32_t B, cudaStream_t stream) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        dim3 grid((n4 + 63u) / 64u, B);
        k_hc_combine_batch<<<grid, 64, 0, stream>>>(d_streams, d_block_out, d_inject, hc, hidden);
    } else {
        dim3 grid((hidden + 255) / 256, B);
        k_hc_combine_batch<<<grid, 256, 0, stream>>>(d_streams, d_block_out, d_inject, hc, hidden);
    }
}

__global__ void k_hc_combine_add_batch(float* __restrict__ streams,
                                       const float* __restrict__ block_out,
                                       const float* __restrict__ add_buf,
                                       const float* __restrict__ inject,
                                       uint32_t hc, uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;
        const size_t off4 = size_t(t) * n4 + i;
        const float4 b0 = reinterpret_cast<const float4*>(block_out)[off4];
        const float4 a0 = reinterpret_cast<const float4*>(add_buf)[off4];
        const float4 b = make_float4(b0.x + a0.x, b0.y + a0.y, b0.z + a0.z, b0.w + a0.w);
        const float* inj = inject + size_t(t) * hc;
        float4* st4 = reinterpret_cast<float4*>(streams) + size_t(t) * hc * n4;
        for (uint32_t s = 0; s < hc; s++) {
            const float w = 2.0f * d_sigmoid(inj[s]);
            float4 cur = st4[size_t(s) * n4 + i];
            st4[size_t(s) * n4 + i] = make_float4(fmaf(b.x, w, cur.x), fmaf(b.y, w, cur.y),
                                                  fmaf(b.z, w, cur.z), fmaf(b.w, w, cur.w));
        }
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const size_t off = size_t(t) * hidden + i;
    const float b = block_out[off] + add_buf[off];
    const float* inj = inject + size_t(t) * hc;
    float* st = streams + size_t(t) * hc * hidden;
    for (uint32_t s = 0; s < hc; s++) {
        st[size_t(s) * hidden + i] = fmaf(b, 2.0f * d_sigmoid(inj[s]), st[size_t(s) * hidden + i]);
    }
}

void launch_hc_combine_add_batch(float* d_streams, const float* d_block_out,
                                 const float* d_add, const float* d_inject,
                                 uint32_t hc, uint32_t hidden, uint32_t B,
                                 cudaStream_t stream) {
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        dim3 grid((n4 + 63u) / 64u, B);
        k_hc_combine_add_batch<<<grid, 64, 0, stream>>>(d_streams, d_block_out, d_add, d_inject, hc, hidden);
    } else {
        dim3 grid((hidden + 255) / 256, B);
        k_hc_combine_add_batch<<<grid, 256, 0, stream>>>(d_streams, d_block_out, d_add, d_inject, hc, hidden);
    }
}

__global__ void k_gdn_conv_silu_batch(const float* __restrict__ proj,
                                      const float* __restrict__ conv_w,
                                      float* __restrict__ conv_state,
                                      float* __restrict__ qkv,
                                      uint32_t conv_dim, uint32_t proj_stride,
                                      uint32_t kernel, uint32_t B,
                                      float* __restrict__ snap_base,
                                      size_t snap_stride) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float w[8], st[8];
    for (uint32_t d = 0; d < kernel; d++) w[d] = conv_w[size_t(d) * conv_dim + c];
    for (uint32_t d = 0; d + 1 < kernel; d++) st[d] = conv_state[size_t(d) * conv_dim + c];

    for (uint32_t t = 0; t < B; t++) {
        float x = proj[size_t(t) * proj_stride + c];
        float acc = 0.0f;
        for (uint32_t d = 0; d + 1 < kernel; d++) acc = fmaf(w[d], st[d], acc);
        acc = fmaf(w[kernel - 1], x, acc);
        qkv[size_t(t) * conv_dim + c] = d_silu(acc);
        for (uint32_t d = 0; d + 2 < kernel; d++) st[d] = st[d + 1];
        st[kernel - 2] = x;
        if (snap_base && t + 1u < B) {
            float* sn = snap_base + size_t(t) * snap_stride;
            for (uint32_t d = 0; d + 1u < kernel; d++) sn[size_t(d) * conv_dim + c] = st[d];
        }
    }
    for (uint32_t d = 0; d + 1 < kernel; d++) conv_state[size_t(d) * conv_dim + c] = st[d];
}

void launch_gdn_conv_silu_batch(const float* d_proj, const float* d_conv_w,
                                float* d_conv_state, float* d_qkv,
                                uint32_t conv_dim, uint32_t proj_stride,
                                uint32_t kernel, uint32_t B, cudaStream_t stream,
                                float* d_snap_base, size_t snap_stride) {
    k_gdn_conv_silu_batch<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
        d_proj, d_conv_w, d_conv_state, d_qkv, conv_dim, proj_stride, kernel, B,
        d_snap_base, snap_stride);
}

// Replay 1..2 GDN state updates starting from d_S_src into d_S_dst (no output/z needed!).
__global__ void k_gdn_state_replay(const float* __restrict__ S_src,
                                   float* __restrict__ S_dst,
                                   const float* __restrict__ qkv_saved,
                                   const float* __restrict__ ba_saved,
                                   const float* __restrict__ dt_bias,
                                   const float* __restrict__ ssm_a,
                                   uint32_t conv_dim, uint32_t n_k_heads, uint32_t n_v_heads,
                                   uint32_t head_dim, uint32_t n_replay, float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * head_dim;

    __shared__ float sk_arr[128];
    __shared__ float smem[32];
    __shared__ float s_inv_k;

    const size_t h_off = size_t(h) * head_dim * head_dim;
    const float* Sh_in = S_src + h_off;
    float* Sh_out = S_dst + h_off;
    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];

    for (uint32_t t = 0; t < n_replay; t++) {
        const float* qkvt = qkv_saved + size_t(t) * conv_dim;
        const float* bat = ba_saved + size_t(t) * (2 * n_v_heads);

        float k_raw = qkvt[key_dim + kh * head_dim + tid];
        float k_sq = block_sum(k_raw * k_raw, smem);
        if (tid == 0) s_inv_k = rsqrtf(k_sq + eps);
        __syncthreads();
        sk_arr[tid] = k_raw * s_inv_k;
        __syncthreads();

        const float beta = d_sigmoid(bat[h]);
        const float g_exp = __expf(a_h * d_softplus(bat[n_v_heads + h] + dt_h));
        const float v_val = qkvt[2 * key_dim + h * head_dim + tid];

        const float* src = (t == 0) ? Sh_in : Sh_out;
        float kv_mem = 0.0f;
        for (uint32_t kk = 0; kk < head_dim; kk++) {
            float sv = src[kk * head_dim + tid] * g_exp;
            Sh_out[kk * head_dim + tid] = sv;
            kv_mem = fmaf(sk_arr[kk], sv, kv_mem);
        }
        const float delta = (v_val - kv_mem) * beta;
        for (uint32_t kk = 0; kk < head_dim; kk++) {
            Sh_out[kk * head_dim + tid] = fmaf(sk_arr[kk], delta, Sh_out[kk * head_dim + tid]);
        }
        __syncthreads();
    }
}

__global__ void k_gdn_state_replay_reg512(const float* __restrict__ S_src,
                                          float* __restrict__ S_dst,
                                          const float* __restrict__ qkv_saved,
                                          const float* __restrict__ ba_saved,
                                          const float* __restrict__ dt_bias,
                                          const float* __restrict__ ssm_a,
                                          uint32_t conv_dim, uint32_t n_k_heads, uint32_t n_v_heads,
                                          uint32_t n_replay, float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;   // 0..511
    const uint32_t qid = tid >> 7;      // 0..3
    const uint32_t col = tid & 127u;    // 0..127
    const uint32_t k_off = qid * 32u;
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * 128u;

    __shared__ float sk_arr[128], sh_red[4][128], sh_wk[4], s_inv_k;
    const size_t h_off = size_t(h) * 16384u;
    const float* Sh_in = S_src + h_off;
    float* Sh_out = S_dst + h_off;
    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];

    float sr[32];
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) sr[k] = Sh_in[(k_off + k) * 128u + col];

    for (uint32_t t = 0; t < n_replay; t++) {
        const float* qkvt = qkv_saved + size_t(t) * conv_dim;
        const float* bat = ba_saved + size_t(t) * (2u * n_v_heads);

        float kr = 0.0f;
        if (qid == 0) {
            kr = qkvt[key_dim + kh * 128u + col];
            float wk = warp_sum(kr * kr);
            if ((col & 31u) == 0) sh_wk[col >> 5] = wk;
        }
        __syncthreads();
        if (tid == 0) s_inv_k = rsqrtf(sh_wk[0] + sh_wk[1] + sh_wk[2] + sh_wk[3] + eps);
        __syncthreads();
        if (qid == 0) sk_arr[col] = kr * s_inv_k;
        __syncthreads();

        const float beta = d_sigmoid(bat[h]);
        const float g_exp = __expf(a_h * d_softplus(bat[n_v_heads + h] + dt_h));

        float kv_p = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 32; k++) {
            float sv = sr[k] * g_exp;
            sr[k] = sv;
            kv_p = fmaf(sk_arr[k_off + k], sv, kv_p);
        }
        sh_red[qid][col] = kv_p;
        __syncthreads();
        if (qid == 0) {
            const float kv = sh_red[0][col] + sh_red[1][col] + sh_red[2][col] + sh_red[3][col];
            const float v_val = qkvt[2u * key_dim + h * 128u + col];
            sh_red[0][col] = (v_val - kv) * beta;
        }
        __syncthreads();
        const float delta = sh_red[0][col];
        #pragma unroll
        for (uint32_t k = 0; k < 32; k++) sr[k] = fmaf(sk_arr[k_off + k], delta, sr[k]);
        __syncthreads();
    }
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) Sh_out[(k_off + k) * 128u + col] = sr[k];
}

void launch_gdn_state_replay(const float* d_S_src, float* d_S_dst,
                             const float* d_qkv_saved, const float* d_ba_saved,
                             const float* d_dt_bias, const float* d_ssm_a,
                             uint32_t conv_dim, uint32_t n_k_heads, uint32_t n_v_heads,
                             uint32_t head_dim, uint32_t n_replay, float eps,
                             cudaStream_t stream) {
    if (head_dim == 128u) {
        k_gdn_state_replay_reg512<<<n_v_heads, 512, 0, stream>>>(
            d_S_src, d_S_dst, d_qkv_saved, d_ba_saved, d_dt_bias, d_ssm_a,
            conv_dim, n_k_heads, n_v_heads, n_replay, eps);
    } else {
        k_gdn_state_replay<<<n_v_heads, head_dim, 0, stream>>>(
            d_S_src, d_S_dst, d_qkv_saved, d_ba_saved, d_dt_bias, d_ssm_a,
            conv_dim, n_k_heads, n_v_heads, head_dim, n_replay, eps);
    }
}

__global__ void k_gdn_recurrent_gated_batch(const float* __restrict__ qkv,
                                            const float* __restrict__ proj,
                                            uint32_t proj_stride, uint32_t conv_dim,
                                            const float* __restrict__ ba,
                                            const float* __restrict__ dt_bias,
                                            const float* __restrict__ ssm_a,
                                            const float* __restrict__ ssm_norm,
                                            float* __restrict__ S,
                                            float* __restrict__ att,
                                            uint32_t n_k_heads, uint32_t n_v_heads,
                                            uint32_t head_dim, uint32_t B, float eps,
                                            float* __restrict__ S_snap0,
                                            float* __restrict__ S_snap1) {
    const uint32_t h = blockIdx.x;       // 0..31
    const uint32_t tid = threadIdx.x;    // 0..127
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * head_dim;
    const uint32_t value_dim = n_v_heads * head_dim;

    __shared__ float sq_arr[128];
    __shared__ float sk_arr[128];
    __shared__ float smem[32];
    __shared__ float s_inv_q, s_inv_k, s_inv_rms;

    const size_t h_off = size_t(h) * head_dim * head_dim;
    float* Sh = S + h_off;
    float* S0h = S_snap0 ? (S_snap0 + h_off) : nullptr;
    float* S1h = S_snap1 ? (S_snap1 + h_off) : nullptr;
    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];
    const float norm_d = ssm_norm[tid];

    // Access Sh[kk * head_dim + tid] directly (coalesced, 2 MB total -> 100% resident in RTX 4060's 24 MB L2!)
    // Avoids 64 KB/block local memory spill!
    for (uint32_t t = 0; t < B; t++) {
        const float* qkvt = qkv + size_t(t) * conv_dim;
        const float* bat = ba + size_t(t) * (2 * n_v_heads);
        const float* zt = proj + size_t(t) * proj_stride + conv_dim;

        float q_raw = qkvt[kh * head_dim + tid];
        float k_raw = qkvt[key_dim + kh * head_dim + tid];
        float q_sq = block_sum(q_raw * q_raw, smem);
        if (tid == 0) s_inv_q = rsqrtf(q_sq + eps) * rsqrtf(float(head_dim));
        __syncthreads();
        float k_sq = block_sum(k_raw * k_raw, smem);
        if (tid == 0) s_inv_k = rsqrtf(k_sq + eps);
        __syncthreads();

        sq_arr[tid] = q_raw * s_inv_q;
        sk_arr[tid] = k_raw * s_inv_k;
        __syncthreads();

        const float beta = d_sigmoid(bat[h]);
        const float g_exp = __expf(a_h * d_softplus(bat[n_v_heads + h] + dt_h));
        const float v_val = qkvt[2 * key_dim + h * head_dim + tid];

        float kv_mem = 0.0f;
        for (uint32_t kk = 0; kk < head_dim; kk++) {
            float sv = Sh[kk * head_dim + tid] * g_exp;
            Sh[kk * head_dim + tid] = sv;
            kv_mem = fmaf(sk_arr[kk], sv, kv_mem);
        }
        const float delta = (v_val - kv_mem) * beta;
        float o = 0.0f;
        for (uint32_t kk = 0; kk < head_dim; kk++) {
            float sv = fmaf(sk_arr[kk], delta, Sh[kk * head_dim + tid]);
            Sh[kk * head_dim + tid] = sv;
            if (t == 0 && S0h) S0h[kk * head_dim + tid] = sv;
            else if (t == 1 && S1h) S1h[kk * head_dim + tid] = sv;
            o = fmaf(sq_arr[kk], sv, o);
        }

        float o_sq = block_sum(o * o, smem);
        if (tid == 0) s_inv_rms = rsqrtf(o_sq / float(head_dim) + eps);
        __syncthreads();

        float z_val = zt[h * head_dim + tid];
        att[size_t(t) * value_dim + h * head_dim + tid] = o * s_inv_rms * norm_d * d_sigmoid(z_val);
        __syncthreads();
    }
}

// 512-thread Register-Resident GDN Batch Kernel (head_dim == 128):
//   sr[32] lives 100% in hardware registers (0 bytes stack, 0 spill, 72 regs!)
//   B=3: 4.95x faster (3.17 -> 0.64 ms / 30L) | B=128 prefill: 9.41x faster (124.6 -> 13.2 ms / 30L)!
__global__ void k_gdn_recurrent_gated_batch_reg512(const float* __restrict__ qkv,
                                                   const float* __restrict__ proj,
                                                   uint32_t proj_stride, uint32_t conv_dim,
                                                   const float* __restrict__ ba,
                                                   const float* __restrict__ dt_bias,
                                                   const float* __restrict__ ssm_a,
                                                   const float* __restrict__ ssm_norm,
                                                   float* __restrict__ S,
                                                   float* __restrict__ att,
                                                   uint32_t n_k_heads, uint32_t n_v_heads,
                                                   uint32_t B, float eps,
                                                   float* __restrict__ S_snap0,
                                                   float* __restrict__ S_snap1) {
    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;   // 0..511
    const uint32_t qid = tid >> 7;      // 0..3 (32 rows each)
    const uint32_t col = tid & 127u;    // 0..127
    const uint32_t k_off = qid * 32u;
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * 128u;
    const uint32_t value_dim = n_v_heads * 128u;

    __shared__ float sq_arr[128], sk_arr[128], sh_red[4][128];
    __shared__ float sh_wq[4], sh_wk[4], s_inv_q, s_inv_k, s_inv_rms;

    const size_t h_off = size_t(h) * 16384u;
    float* Sh = S + h_off;
    float* S0h = S_snap0 ? (S_snap0 + h_off) : nullptr;
    float* S1h = S_snap1 ? (S_snap1 + h_off) : nullptr;
    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];
    const float norm_d = (qid == 0) ? ssm_norm[col] : 0.0f;

    float sr[32];
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) sr[k] = Sh[(k_off + k) * 128u + col];

    for (uint32_t t = 0; t < B; t++) {
        const float* qkvt = qkv + size_t(t) * conv_dim;
        const float* bat = ba + size_t(t) * (2u * n_v_heads);
        const float* zt = proj + size_t(t) * proj_stride + conv_dim;

        float qr = 0.0f, kr = 0.0f;
        if (qid == 0) {
            qr = qkvt[kh * 128u + col];
            kr = qkvt[key_dim + kh * 128u + col];
            float wq = warp_sum(qr * qr);
            float wk = warp_sum(kr * kr);
            if ((col & 31u) == 0) { sh_wq[col >> 5] = wq; sh_wk[col >> 5] = wk; }
        }
        __syncthreads();
        if (tid == 0) {
            s_inv_q = rsqrtf(sh_wq[0] + sh_wq[1] + sh_wq[2] + sh_wq[3] + eps) * rsqrtf(128.0f);
            s_inv_k = rsqrtf(sh_wk[0] + sh_wk[1] + sh_wk[2] + sh_wk[3] + eps);
        }
        __syncthreads();
        if (qid == 0) { sq_arr[col] = qr * s_inv_q; sk_arr[col] = kr * s_inv_k; }
        __syncthreads();

        const float beta = d_sigmoid(bat[h]);
        const float g_exp = __expf(a_h * d_softplus(bat[n_v_heads + h] + dt_h));

        float kv_p = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 32; k++) {
            float sv = sr[k] * g_exp;
            sr[k] = sv;
            kv_p = fmaf(sk_arr[k_off + k], sv, kv_p);
        }
        sh_red[qid][col] = kv_p;
        __syncthreads();
        if (qid == 0) {
            const float kv = sh_red[0][col] + sh_red[1][col] + sh_red[2][col] + sh_red[3][col];
            const float v_val = qkvt[2u * key_dim + h * 128u + col];
            sh_red[0][col] = (v_val - kv) * beta;
        }
        __syncthreads();
        const float delta = sh_red[0][col];

        float o_p = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 32; k++) {
            float sv = fmaf(sk_arr[k_off + k], delta, sr[k]);
            sr[k] = sv;
            o_p = fmaf(sq_arr[k_off + k], sv, o_p);
        }
        if (t == 0 && S0h) {
            #pragma unroll
            for (uint32_t k = 0; k < 32; k++) S0h[(k_off + k) * 128u + col] = sr[k];
        } else if (t == 1 && S1h) {
            #pragma unroll
            for (uint32_t k = 0; k < 32; k++) S1h[(k_off + k) * 128u + col] = sr[k];
        }
        sh_red[qid][col] = o_p;
        __syncthreads();

        float o_val = 0.0f;
        if (qid == 0) {
            o_val = sh_red[0][col] + sh_red[1][col] + sh_red[2][col] + sh_red[3][col];
            float wo = warp_sum(o_val * o_val);
            if ((col & 31u) == 0) sh_wq[col >> 5] = wo;
        }
        __syncthreads();
        if (tid == 0) {
            s_inv_rms = rsqrtf((sh_wq[0] + sh_wq[1] + sh_wq[2] + sh_wq[3]) / 128.0f + eps);
        }
        __syncthreads();
        if (qid == 0) {
            att[size_t(t) * value_dim + h * 128u + col] =
                o_val * s_inv_rms * norm_d * d_sigmoid(zt[h * 128u + col]);
        }
    }
    #pragma unroll
    for (uint32_t k = 0; k < 32; k++) Sh[(k_off + k) * 128u + col] = sr[k];
}

// 4-way column-split register-resident GDN prefill kernel (head_dim == 128, B >= 32).
// Grid = (n_v_heads, 4) = 128 CTAs across 24 SMs (5.33 CTAs/SM, zero wave tail).
// Only 3 __syncthreads()/token by folding att[t-1] reduction into Barrier #1 and
// computing inv_q/inv_k/delta directly in registers across all 128 threads (~2.1 KB SMEM).
__global__ void k_gdn_recurrent_gated_batch_split4(const float* __restrict__ qkv,
                                                   uint32_t conv_dim,
                                                   const float* __restrict__ ba,
                                                   const float* __restrict__ dt_bias,
                                                   const float* __restrict__ ssm_a,
                                                   float* __restrict__ S,
                                                   float* __restrict__ att,
                                                   uint32_t n_k_heads, uint32_t n_v_heads,
                                                   uint32_t B, float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t col_v0 = blockIdx.y * 32u;
    const uint32_t tid = threadIdx.x;   // 0..127
    const uint32_t wid = tid >> 5;      // 0..3 (32 rows of S each)
    const uint32_t lane = tid & 31u;    // 0..31 (column within 32-col tile)
    const uint32_t k_off = wid * 32u;
    const uint32_t col = col_v0 + lane;
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * 128u;
    const uint32_t value_dim = n_v_heads * 128u;
    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    alignas(16) __shared__ float sq_arr[128];
    alignas(16) __shared__ float sk_arr[128];
    __shared__ float sh_red[4][32];
    __shared__ float sh_red_o[4][32];
    __shared__ float sh_wq[4];
    __shared__ float sh_wk[4];

    float* Sh = S + size_t(h) * 16384u;
    float sr[32];
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; k++) sr[k] = Sh[(k_off + k) * 128u + col];

    for (uint32_t t = 0u; t < B; t++) {
        const float* qkvt = qkv + size_t(t) * conv_dim;
        const float* bat = ba + size_t(t) * (2u * n_v_heads);

        // 1. All 128 threads load q, k and reduce squared norms per warp.
        const float qr = qkvt[kh * 128u + tid];
        const float kr = qkvt[key_dim + kh * 128u + tid];
        const float wq = warp_sum(qr * qr);
        const float wk = warp_sum(kr * kr);
        if (lane == 0u) {
            sh_wq[wid] = wq;
            sh_wk[wid] = wk;
        }
        // Barrier #1: also folds previous token's output reduction write!
        __syncthreads();
        if (t > 0u && wid == 0u) {
            att[size_t(t - 1u) * value_dim + h * 128u + col] =
                sh_red_o[0][lane] + sh_red_o[1][lane] + sh_red_o[2][lane] + sh_red_o[3][lane];
        }
        const float inv_q = rsqrtf(sh_wq[0] + sh_wq[1] + sh_wq[2] + sh_wq[3] + eps) * q_scale;
        const float inv_k = rsqrtf(sh_wk[0] + sh_wk[1] + sh_wk[2] + sh_wk[3] + eps);
        sq_arr[tid] = qr * inv_q;
        sk_arr[tid] = kr * inv_k;
        const float beta = d_sigmoid(bat[h]);
        const float g_exp = __expf(a_h * d_softplus(bat[n_v_heads + h] + dt_h));
        // Barrier #2: sq_arr and sk_arr ready.
        __syncthreads();

        // 2. Decay S tile and accumulate kv_mem partial across 32 rows (8 x float4 broadcast).
        const float4* sk4 = reinterpret_cast<const float4*>(&sk_arr[k_off]);
        float kv_p = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; j++) {
            const float4 skv = sk4[j];
            const uint32_t k0 = j * 4u;
            const float s0 = sr[k0 + 0u] * g_exp;
            const float s1 = sr[k0 + 1u] * g_exp;
            const float s2 = sr[k0 + 2u] * g_exp;
            const float s3 = sr[k0 + 3u] * g_exp;
            sr[k0 + 0u] = s0;
            sr[k0 + 1u] = s1;
            sr[k0 + 2u] = s2;
            sr[k0 + 3u] = s3;
            kv_p = fmaf(skv.x, s0, fmaf(skv.y, s1, fmaf(skv.z, s2, fmaf(skv.w, s3, kv_p))));
        }
        sh_red[wid][lane] = kv_p;
        // Barrier #3: sh_red ready.
        __syncthreads();

        // 3. Compute delta in registers, rank-1 update S, accumulate output partial.
        const float kv = sh_red[0][lane] + sh_red[1][lane] + sh_red[2][lane] + sh_red[3][lane];
        const float delta = (qkvt[2u * key_dim + h * 128u + col] - kv) * beta;
        const float4* sq4 = reinterpret_cast<const float4*>(&sq_arr[k_off]);
        float o_p = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; j++) {
            const float4 skv = sk4[j];
            const float4 sqv = sq4[j];
            const uint32_t k0 = j * 4u;
            const float s0 = fmaf(skv.x, delta, sr[k0 + 0u]);
            const float s1 = fmaf(skv.y, delta, sr[k0 + 1u]);
            const float s2 = fmaf(skv.z, delta, sr[k0 + 2u]);
            const float s3 = fmaf(skv.w, delta, sr[k0 + 3u]);
            sr[k0 + 0u] = s0;
            sr[k0 + 1u] = s1;
            sr[k0 + 2u] = s2;
            sr[k0 + 3u] = s3;
            o_p = fmaf(sqv.x, s0, fmaf(sqv.y, s1, fmaf(sqv.z, s2, fmaf(sqv.w, s3, o_p))));
        }
        sh_red_o[wid][lane] = o_p;
    }

    // Flush final token's output reduction and persist S tile once.
    __syncthreads();
    if (B > 0u && wid == 0u) {
        att[size_t(B - 1u) * value_dim + h * 128u + col] =
            sh_red_o[0][lane] + sh_red_o[1][lane] + sh_red_o[2][lane] + sh_red_o[3][lane];
    }
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; k++) Sh[(k_off + k) * 128u + col] = sr[k];
}

__global__ void k_gdn_rmsnorm_gate_batch(float* __restrict__ att,
                                         const float* __restrict__ proj,
                                         uint32_t proj_stride, uint32_t conv_dim,
                                         const float* __restrict__ ssm_norm,
                                         uint32_t n_v_heads, float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t col = threadIdx.x;  // 0..127
    const uint32_t value_dim = n_v_heads * 128u;
    float* ah = att + size_t(t) * value_dim + h * 128u;
    const float o_val = ah[col];
    __shared__ float sh_w[4];
    __shared__ float s_inv_rms;
    const float wo = warp_sum(o_val * o_val);
    if ((col & 31u) == 0u) sh_w[col >> 5] = wo;
    __syncthreads();
    if (col == 0u) {
        s_inv_rms = rsqrtf((sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]) / 128.0f + eps);
    }
    __syncthreads();
    const float z_val = proj[size_t(t) * proj_stride + conv_dim + h * 128u + col];
    ah[col] = o_val * s_inv_rms * ssm_norm[col] * d_sigmoid(z_val);
}

void launch_gdn_recurrent_gated_batch(const float* d_qkv, const float* d_proj,
                                      uint32_t proj_stride, uint32_t conv_dim,
                                      const float* d_ba, const float* d_dt_bias,
                                      const float* d_ssm_a, const float* d_ssm_norm,
                                      float* d_S, float* d_att,
                                      uint32_t n_k_heads, uint32_t n_v_heads,
                                      uint32_t head_dim, uint32_t B, float eps,
                                      cudaStream_t stream,
                                      float* d_S_snap0, float* d_S_snap1) {
    static const bool disable_wy = (std::getenv("F8_NO_GDN_WY") != nullptr);
    if (!disable_wy && head_dim == 128u && B >= 32u &&
        !d_S_snap0 && !d_S_snap1) {
        dim3 grid(n_v_heads, 4u);
        k_gdn_recurrent_gated_batch_split4<<<grid, 128, 0, stream>>>(
            d_qkv, conv_dim, d_ba, d_dt_bias, d_ssm_a, d_S, d_att,
            n_k_heads, n_v_heads, B, eps);
        dim3 egrid(n_v_heads, B);
        k_gdn_rmsnorm_gate_batch<<<egrid, 128, 0, stream>>>(
            d_att, d_proj, proj_stride, conv_dim, d_ssm_norm, n_v_heads, eps);
        return;
    }
    if (head_dim == 128u) {
        k_gdn_recurrent_gated_batch_reg512<<<n_v_heads, 512, 0, stream>>>(
            d_qkv, d_proj, proj_stride, conv_dim, d_ba, d_dt_bias, d_ssm_a, d_ssm_norm,
            d_S, d_att, n_k_heads, n_v_heads, B, eps, d_S_snap0, d_S_snap1);
    } else {
        k_gdn_recurrent_gated_batch<<<n_v_heads, head_dim, 0, stream>>>(
            d_qkv, d_proj, proj_stride, conv_dim, d_ba, d_dt_bias, d_ssm_a, d_ssm_norm,
            d_S, d_att, n_k_heads, n_v_heads, head_dim, B, eps, d_S_snap0, d_S_snap1);
    }
}

__global__ void k_mtp_eh_prep(const float* __restrict__ emb,
                              const float* __restrict__ enorm_w,
                              const float* __restrict__ h,
                              const float* __restrict__ hnorm_w,
                              float* __restrict__ eh_in,
                              uint32_t hc, uint32_t hidden, float eps) {
    const uint32_t tid = threadIdx.x;
    const uint32_t hc_dim = hc * hidden;
    __shared__ float smem[32];
    __shared__ float s_inv_e, s_inv_h;

    // 1. RMSNorm over emb[hidden]
    float e_sq = 0.0f;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float v = emb[i];
        e_sq = fmaf(v, v, e_sq);
    }
    float et = block_sum(e_sq, smem);
    if (tid == 0) s_inv_e = rsqrtf(et / float(hidden) + eps);
    __syncthreads();

    // 2. Single RMSNorm over ALL hc_dim=8192 elements of h (exact Qwen4 MTP spec!)
    float h_sq = 0.0f;
    for (uint32_t i = tid; i < hc_dim; i += blockDim.x) {
        float v = h[i];
        h_sq = fmaf(v, v, h_sq);
    }
    float ht = block_sum(h_sq, smem);
    if (tid == 0) s_inv_h = rsqrtf(ht / float(hc_dim) + eps);
    __syncthreads();

    // 3. Assemble eh_in[s, 0..2*hidden-1] = [e_norm[0..hidden-1], h_norm[s, 0..hidden-1]]
    const float inv_e = s_inv_e;
    const float inv_h = s_inv_h;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        const float en = emb[i] * inv_e * enorm_w[i];
        for (uint32_t s = 0; s < hc; s++) {
            float* dst = eh_in + size_t(s) * (2 * hidden);
            dst[i] = en;
            const uint32_t hi = s * hidden + i;
            dst[hidden + i] = h[hi] * inv_h * hnorm_w[hi];
        }
    }
}

void launch_mtp_eh_prep(const float* d_emb, const float* d_enorm_w,
                        const float* d_h, const float* d_hnorm_w,
                        float* d_eh_in, uint32_t hc, uint32_t hidden,
                        float eps, cudaStream_t stream) {
    k_mtp_eh_prep<<<1, 256, 0, stream>>>(d_emb, d_enorm_w, d_h, d_hnorm_w, d_eh_in, hc, hidden, eps);
}


// ---- PLE (Engram) mixing kernel ---------------------------------------------

__global__ void k_ple_gate_norm(const float* __restrict__ key,
                                const float* __restrict__ value,
                                const float* __restrict__ norm_key,
                                const float* __restrict__ norm_query,
                                const float* __restrict__ norm_conv,
                                const float* __restrict__ res_hc,
                                float* __restrict__ gated_out,
                                float* __restrict__ normed_out,
                                uint32_t hidden, float eps) {
    const uint32_t s = blockIdx.x;
    const uint32_t off = s * hidden;
    __shared__ float smem[32];
    __shared__ float s_inv_k, s_inv_q, s_gate, s_inv_c;

    float k_sq = 0.0f, q_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        float kv = key[off + i];
        float qv = res_hc[off + i];
        k_sq = fmaf(kv, kv, k_sq);
        q_sq = fmaf(qv, qv, q_sq);
    }
    float kt = block_sum(k_sq, smem);
    if (threadIdx.x == 0) s_inv_k = rsqrtf(kt / float(hidden) + eps);
    __syncthreads();
    float qt = block_sum(q_sq, smem);
    if (threadIdx.x == 0) s_inv_q = rsqrtf(qt / float(hidden) + eps);
    __syncthreads();

    float dot = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        float kn = key[off + i] * s_inv_k * norm_key[off + i];
        float qn = res_hc[off + i] * s_inv_q * norm_query[off + i];
        dot = fmaf(kn, qn, dot);
    }
    float dt = block_sum(dot, smem);
    if (threadIdx.x == 0) {
        float sc = dt * rsqrtf(float(hidden));
        float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        s_gate = d_sigmoid(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    }
    __syncthreads();

    float g = s_gate;
    float g_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        float gv = value[i] * g;
        gated_out[off + i] = gv;
        g_sq = fmaf(gv, gv, g_sq);
    }
    float gt = block_sum(g_sq, smem);
    if (threadIdx.x == 0) s_inv_c = rsqrtf(gt / float(hidden) + eps);
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        normed_out[off + i] = gated_out[off + i] * s_inv_c * norm_conv[off + i];
    }
}

__global__ void k_ple_dilated_conv_add(const float* __restrict__ conv1d,
                                       float* __restrict__ conv_state,
                                       const float* __restrict__ gated,
                                       const float* __restrict__ normed,
                                       float* __restrict__ res_hc,
                                       uint32_t hc_dim, uint32_t kern, uint32_t dil) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    const uint32_t hist = (kern - 1) * dil;
    float acc = 0.0f;
    for (uint32_t k = 0; k + 1 < kern; k++) {
        acc = fmaf(conv1d[size_t(k) * hc_dim + c], conv_state[size_t(k * dil) * hc_dim + c], acc);
    }
    acc = fmaf(conv1d[size_t(kern - 1) * hc_dim + c], normed[c], acc);
    res_hc[c] += gated[c] + d_silu(acc);

    for (uint32_t h = 0; h + 1 < hist; h++) {
        conv_state[size_t(h) * hc_dim + c] = conv_state[size_t(h + 1) * hc_dim + c];
    }
    conv_state[size_t(hist - 1) * hc_dim + c] = normed[c];
}

void launch_ple_mix(const float* d_key, const float* d_value,
                    const float* d_norm_key, const float* d_norm_query,
                    const float* d_norm_conv, const float* d_conv1d,
                    float* d_conv_state, float* d_res_hc,
                    uint32_t hc, uint32_t hidden, uint32_t kern, uint32_t dil,
                    float eps, cudaStream_t stream) {
    ensure_internal_scratch();
    const uint32_t hc_dim = hc * hidden;
    k_ple_gate_norm<<<hc, 256, 0, stream>>>(
        d_key, d_value, d_norm_key, d_norm_query, d_norm_conv, d_res_hc,
        g_ple_gated, g_ple_normed, hidden, eps);
    k_ple_dilated_conv_add<<<(hc_dim + 255) / 256, 256, 0, stream>>>(
        d_conv1d, d_conv_state, g_ple_gated, g_ple_normed, d_res_hc, hc_dim, kern, dil);
}

static float* g_ple_batch_gated = nullptr;
static float* g_ple_batch_normed = nullptr;
static size_t g_ple_batch_cap = 0;

static void ensure_ple_batch_scratch(size_t need_elems) {
    if (need_elems > g_ple_batch_cap) {
        if (g_ple_batch_gated) cudaFree(g_ple_batch_gated);
        if (g_ple_batch_normed) cudaFree(g_ple_batch_normed);
        const size_t rounded = ((need_elems + 4095u) / 4096u) * 4096u;
        g_ple_batch_cap = (rounded > g_ple_batch_cap * 2u) ? rounded : (g_ple_batch_cap * 2u);
        cudaMalloc(&g_ple_batch_gated, g_ple_batch_cap * sizeof(float));
        cudaMalloc(&g_ple_batch_normed, g_ple_batch_cap * sizeof(float));
    }
}

__global__ void k_ple_gate_norm_batch(const float* __restrict__ key,
                                      const float* __restrict__ value,
                                      const float* __restrict__ norm_key,
                                      const float* __restrict__ norm_query,
                                      const float* __restrict__ norm_conv,
                                      const float* __restrict__ res_hc,
                                      float* __restrict__ gated_out,
                                      float* __restrict__ normed_out,
                                      uint32_t hc, uint32_t hidden, float eps) {
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const size_t off_s = size_t(s) * hidden;
    const size_t off_t = size_t(t) * hc * hidden + off_s;
    const size_t val_t = size_t(t) * hidden;
    __shared__ float smem[32];
    __shared__ float s_inv_k, s_inv_q, s_gate, s_inv_c;

    float k_sq = 0.0f, q_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float kv = key[off_t + i];
        const float qv = res_hc[off_t + i];
        k_sq = fmaf(kv, kv, k_sq);
        q_sq = fmaf(qv, qv, q_sq);
    }
    const float kt = block_sum(k_sq, smem);
    if (threadIdx.x == 0u) s_inv_k = rsqrtf(kt / float(hidden) + eps);
    __syncthreads();
    const float qt = block_sum(q_sq, smem);
    if (threadIdx.x == 0u) s_inv_q = rsqrtf(qt / float(hidden) + eps);
    __syncthreads();

    float dot = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float kn = key[off_t + i] * s_inv_k * norm_key[off_s + i];
        const float qn = res_hc[off_t + i] * s_inv_q * norm_query[off_s + i];
        dot = fmaf(kn, qn, dot);
    }
    const float dt = block_sum(dot, smem);
    if (threadIdx.x == 0u) {
        const float sc = dt * rsqrtf(float(hidden));
        const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        s_gate = d_sigmoid(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    }
    __syncthreads();

    const float g = s_gate;
    float g_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float gv = value[val_t + i] * g;
        gated_out[off_t + i] = gv;
        g_sq = fmaf(gv, gv, g_sq);
    }
    const float gt = block_sum(g_sq, smem);
    if (threadIdx.x == 0u) s_inv_c = rsqrtf(gt / float(hidden) + eps);
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        normed_out[off_t + i] = gated_out[off_t + i] * s_inv_c * norm_conv[off_s + i];
    }
}

__global__ void k_ple_dilated_conv_add_batch(const float* __restrict__ conv1d,
                                             float* __restrict__ conv_state,
                                             const float* __restrict__ gated,
                                             const float* __restrict__ normed,
                                             float* __restrict__ res_hc,
                                             uint32_t hc_dim, uint32_t kern,
                                             uint32_t dil, uint32_t B) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    const uint32_t hist = (kern - 1u) * dil;
    if (hist <= 16u && kern <= 8u) {
        float w_buf[8];
        for (uint32_t k = 0u; k < kern; k++) {
            w_buf[k] = conv1d[size_t(k) * hc_dim + c];
        }
        if (hist == 0u) {
            const float w0 = w_buf[0];
            for (uint32_t t = 0u; t < B; t++) {
                const size_t idx = size_t(t) * hc_dim + c;
                res_hc[idx] += gated[idx] + d_silu(w0 * normed[idx]);
            }
            return;
        }
        float h_buf[16];
        for (uint32_t h = 0u; h < hist; h++) {
            h_buf[h] = conv_state[size_t(h) * hc_dim + c];
        }
        uint32_t head = 0u;
        for (uint32_t t = 0u; t < B; t++) {
            const size_t idx = size_t(t) * hc_dim + c;
            const float n_t = normed[idx];
            float acc = 0.0f;
            for (uint32_t k = 0u; k + 1u < kern; k++) {
                uint32_t ri = head + k * dil;
                if (ri >= hist) ri -= hist;
                acc = fmaf(w_buf[k], h_buf[ri], acc);
            }
            acc = fmaf(w_buf[kern - 1u], n_t, acc);
            res_hc[idx] += gated[idx] + d_silu(acc);
            h_buf[head] = n_t;
            head++;
            if (head == hist) head = 0u;
        }
        for (uint32_t h = 0u; h < hist; h++) {
            uint32_t ri = head + h;
            if (ri >= hist) ri -= hist;
            conv_state[size_t(h) * hc_dim + c] = h_buf[ri];
        }
        return;
    }
    // Global memory fallback for hist > 16 or kern > 8.
    for (uint32_t t = 0u; t < B; t++) {
        const size_t idx = size_t(t) * hc_dim + c;
        const float n_t = normed[idx];
        float acc = 0.0f;
        for (uint32_t k = 0u; k + 1u < kern; k++) {
            acc = fmaf(conv1d[size_t(k) * hc_dim + c],
                       conv_state[size_t(k * dil) * hc_dim + c], acc);
        }
        acc = fmaf(conv1d[size_t(kern - 1u) * hc_dim + c], n_t, acc);
        res_hc[idx] += gated[idx] + d_silu(acc);
        if (hist > 0u) {
            for (uint32_t h = 0u; h + 1u < hist; h++) {
                conv_state[size_t(h) * hc_dim + c] = conv_state[size_t(h + 1u) * hc_dim + c];
            }
            conv_state[size_t(hist - 1u) * hc_dim + c] = n_t;
        }
    }
}

void launch_ple_mix_batch(const float* d_key, const float* d_value,
                          const float* d_norm_key, const float* d_norm_query,
                          const float* d_norm_conv, const float* d_conv1d,
                          float* d_conv_state, float* d_res_hc,
                          uint32_t hc, uint32_t hidden, uint32_t kern, uint32_t dil,
                          uint32_t B, float eps, cudaStream_t stream) {
    if (B == 0u || hc == 0u || hidden == 0u || kern == 0u) return;
    const uint32_t hc_dim = hc * hidden;
    ensure_ple_batch_scratch(size_t(B) * hc_dim);
    dim3 g1(hc, B);
    k_ple_gate_norm_batch<<<g1, 256, 0, stream>>>(
        d_key, d_value, d_norm_key, d_norm_query, d_norm_conv, d_res_hc,
        g_ple_batch_gated, g_ple_batch_normed, hc, hidden, eps);
    k_ple_dilated_conv_add_batch<<<(hc_dim + 255u) / 256u, 256, 0, stream>>>(
        d_conv1d, d_conv_state, g_ple_batch_gated, g_ple_batch_normed,
        d_res_hc, hc_dim, kern, dil, B);
}


__global__ void k_silu_mul(float* __restrict__ a, const float* __restrict__ b, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = d_silu(a[i]) * b[i];
}

void launch_silu_mul(float* d_a, const float* d_b, uint32_t n, cudaStream_t stream) {
    k_silu_mul<<<(n + 255) / 256, 256, 0, stream>>>(d_a, d_b, n);
}

__global__ void k_shared_gate_add(const float* __restrict__ w, const float* __restrict__ x,
                                  const float* __restrict__ sh_out, float* __restrict__ y,
                                  uint32_t hidden) {
    __shared__ float smem[32];
    __shared__ float s_g;
    float dot = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) dot = fmaf(w[i], x[i], dot);
    float tot = block_sum(dot, smem);
    if (threadIdx.x == 0) s_g = d_sigmoid(tot);
    __syncthreads();
    float g = s_g;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        y[i] = fmaf(g, sh_out[i], y[i]);
    }
}

void launch_shared_gate_add(const float* d_sh_gate_w, const float* d_x,
                            const float* d_sh_out, float* d_y, uint32_t hidden,
                            cudaStream_t stream) {
    k_shared_gate_add<<<1, 256, 0, stream>>>(d_sh_gate_w, d_x, d_sh_out, d_y, hidden);
}

__global__ void k_vec_add(float* __restrict__ y, const float* __restrict__ a, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a[i];
}

void launch_vec_add(float* d_y, const float* d_a, uint32_t n, cudaStream_t stream) {
    k_vec_add<<<(n + 255) / 256, 256, 0, stream>>>(d_y, d_a, n);
}

__global__ void k_argmax_stage1(const float* __restrict__ logits, float* __restrict__ blk_val,
                                int32_t* __restrict__ blk_idx, uint32_t n) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    uint32_t tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = int32_t(i); }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) { blk_val[blockIdx.x] = sv[0]; blk_idx[blockIdx.x] = si[0]; }
}

__global__ void k_argmax_stage2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                int32_t* __restrict__ out_id, uint32_t nblk) {
    if (threadIdx.x != 0) return;
    float best_v = blk_val[0];
    int32_t best_i = blk_idx[0];
    for (uint32_t i = 1; i < nblk; i++) {
        if (blk_val[i] > best_v) { best_v = blk_val[i]; best_i = blk_idx[i]; }
    }
    *out_id = best_i;
}

__global__ void k_argmax_batch_stage1(const float* __restrict__ logits,
                                      float* __restrict__ blk_val,
                                      int32_t* __restrict__ blk_idx,
                                      uint32_t n, uint32_t nblk) {
    const uint32_t t = blockIdx.y;
    const float* lt = logits + size_t(t) * n;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    uint32_t tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        float v = lt[i];
        if (v > best_v) { best_v = v; best_i = int32_t(i); }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_val[size_t(t) * nblk + blockIdx.x] = sv[0];
        blk_idx[size_t(t) * nblk + blockIdx.x] = si[0];
    }
}

__global__ void k_argmax_batch_stage2(const float* __restrict__ blk_val,
                                      const int32_t* __restrict__ blk_idx,
                                      int32_t* __restrict__ out_ids, uint32_t nblk) {
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;   // 0..127
    const uint32_t wid = tid >> 5;      // 0..3
    const uint32_t lane = tid & 31u;
    const float* bv = blk_val + size_t(t) * nblk;
    const int32_t* bi = blk_idx + size_t(t) * nblk;

    float best_v = -1e30f;
    int32_t best_i = -1;
    for (uint32_t i = tid; i < nblk; i += 128u) {
        const float v = bv[i];
        const int32_t idx = bi[i];
        if (best_i < 0 || v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sh_v[4];
    __shared__ int32_t sh_i[4];
    if (lane == 0u) {
        sh_v[wid] = best_v;
        sh_i[wid] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float wv = sh_v[0];
        int32_t wi = sh_i[0];
        #pragma unroll
        for (int w = 1; w < 4; w++) {
            if (sh_i[w] >= 0 && (wi < 0 || sh_v[w] > wv || (sh_v[w] == wv && sh_i[w] < wi))) {
                wv = sh_v[w];
                wi = sh_i[w];
            }
        }
        out_ids[t] = (wi >= 0) ? wi : 0;
    }
}

void launch_argmax(const float* d_logits, int32_t* d_out_id, uint32_t n, cudaStream_t stream) {
    ensure_internal_scratch();
    k_argmax_stage1<<<kArgmaxBlks, 256, 0, stream>>>(d_logits, g_argmax_val, g_argmax_idx, n);
    k_argmax_stage2<<<1, 1, 0, stream>>>(g_argmax_val, g_argmax_idx, d_out_id, kArgmaxBlks);
}

__device__ __forceinline__ void d_merge_top2(float& v1, int32_t& i1, float& v2,
                                             float cv1, int32_t ci1, float cv2) {
    if (ci1 < 0) return;
    if (i1 < 0) {
        v1 = cv1;
        i1 = ci1;
        v2 = cv2;
        return;
    }
    if (ci1 == i1) {
        if (cv2 > v2) v2 = cv2;
        return;
    }
    if (cv1 > v1 || (cv1 == v1 && ci1 < i1)) {
        v2 = fmaxf(v1, cv2);
        v1 = cv1;
        i1 = ci1;
    } else if (cv1 > v2) {
        v2 = cv1;
    }
}

__global__ void k_argmax_margin_stage1(const float* __restrict__ logits,
                                       float* __restrict__ blk_val1,
                                       float* __restrict__ blk_val2,
                                       int32_t* __restrict__ blk_idx,
                                       uint32_t n) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    float v1 = -1e30f;
    float v2 = -1e30f;
    int32_t i1 = -1;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        const float v = logits[i];
        if (i1 < 0 || v > v1) {
            v2 = v1;
            v1 = v;
            i1 = int32_t(i);
        } else if (v > v2) {
            v2 = v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        const float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        d_merge_top2(v1, i1, v2, ov1, oi1, ov2);
    }
    __shared__ float sh_v1[8], sh_v2[8];
    __shared__ int32_t sh_i1[8];
    if (lane == 0u) {
        sh_v1[wid] = v1;
        sh_v2[wid] = v2;
        sh_i1[wid] = i1;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv1 = sh_v1[0], bv2 = sh_v2[0];
        int32_t bi1 = sh_i1[0];
        #pragma unroll
        for (int w = 1; w < 8; w++) {
            d_merge_top2(bv1, bi1, bv2, sh_v1[w], sh_i1[w], sh_v2[w]);
        }
        blk_val1[blockIdx.x] = bv1;
        blk_val2[blockIdx.x] = bv2;
        blk_idx[blockIdx.x] = bi1;
    }
}

__global__ void k_argmax_margin_stage2(const float* __restrict__ blk_val1,
                                       const float* __restrict__ blk_val2,
                                       const int32_t* __restrict__ blk_idx,
                                       int32_t* __restrict__ out_id,
                                       float* __restrict__ out_margin,
                                       uint32_t nblk) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    float v1 = -1e30f, v2 = -1e30f;
    int32_t i1 = -1;
    if (tid < nblk) {
        v1 = blk_val1[tid];
        v2 = blk_val2[tid];
        i1 = blk_idx[tid];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        const float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        d_merge_top2(v1, i1, v2, ov1, oi1, ov2);
    }
    __shared__ float sh_v1[4], sh_v2[4];
    __shared__ int32_t sh_i1[4];
    if (lane == 0u) {
        sh_v1[wid] = v1;
        sh_v2[wid] = v2;
        sh_i1[wid] = i1;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv1 = sh_v1[0], bv2 = sh_v2[0];
        int32_t bi1 = sh_i1[0];
        #pragma unroll
        for (int w = 1; w < 4; w++) {
            d_merge_top2(bv1, bi1, bv2, sh_v1[w], sh_i1[w], sh_v2[w]);
        }
        *out_id = (bi1 >= 0) ? bi1 : 0;
        if (out_margin) *out_margin = (bv2 > -0.5e30f) ? (bv1 - bv2) : 0.0f;
    }
}

void launch_argmax_with_margin(const float* d_logits, int32_t* d_out_id,
                               float* d_out_margin, uint32_t n, cudaStream_t stream) {
    ensure_internal_scratch();
    k_argmax_margin_stage1<<<kArgmaxBlks, 256, 0, stream>>>(
        d_logits, g_argmax_val, g_argmax_val2, g_argmax_idx, n);
    k_argmax_margin_stage2<<<1, 128, 0, stream>>>(
        g_argmax_val, g_argmax_val2, g_argmax_idx, d_out_id, d_out_margin, kArgmaxBlks);
}

__global__ void k_argmax_margin_shortlist_stage1(
    const float* __restrict__ logits,
    uint32_t n_prefix,
    const uint32_t* __restrict__ d_extra_ids,
    const uint32_t* __restrict__ d_n_extra,
    uint32_t max_extra,
    float* __restrict__ blk_val1,
    float* __restrict__ blk_val2,
    int32_t* __restrict__ blk_idx) {
    const uint32_t n_extra = (d_n_extra && d_extra_ids) ? min(*d_n_extra, max_extra) : 0u;
    const uint32_t n = n_prefix + n_extra;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    float v1 = -1e30f;
    float v2 = -1e30f;
    int32_t i1 = -1;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        const float v = logits[i];
        if (i1 < 0 || v > v1) {
            v2 = v1;
            v1 = v;
            i1 = int32_t(i);
        } else if (v > v2) {
            v2 = v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        const float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        d_merge_top2(v1, i1, v2, ov1, oi1, ov2);
    }
    __shared__ float sh_v1[8], sh_v2[8];
    __shared__ int32_t sh_i1[8];
    if (lane == 0u) {
        sh_v1[wid] = v1;
        sh_v2[wid] = v2;
        sh_i1[wid] = i1;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv1 = sh_v1[0], bv2 = sh_v2[0];
        int32_t bi1 = sh_i1[0];
        #pragma unroll
        for (int w = 1; w < 8; w++) {
            d_merge_top2(bv1, bi1, bv2, sh_v1[w], sh_i1[w], sh_v2[w]);
        }
        blk_val1[blockIdx.x] = bv1;
        blk_val2[blockIdx.x] = bv2;
        blk_idx[blockIdx.x] = bi1;
    }
}

__global__ void k_argmax_margin_shortlist_stage2(
    const float* __restrict__ blk_val1,
    const float* __restrict__ blk_val2,
    const int32_t* __restrict__ blk_idx,
    uint32_t n_prefix,
    const uint32_t* __restrict__ d_extra_ids,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_margin,
    uint32_t nblk) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    float v1 = -1e30f, v2 = -1e30f;
    int32_t i1 = -1;
    if (tid < nblk) {
        v1 = blk_val1[tid];
        v2 = blk_val2[tid];
        i1 = blk_idx[tid];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        const float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        d_merge_top2(v1, i1, v2, ov1, oi1, ov2);
    }
    __shared__ float sh_v1[4], sh_v2[4];
    __shared__ int32_t sh_i1[4];
    if (lane == 0u) {
        sh_v1[wid] = v1;
        sh_v2[wid] = v2;
        sh_i1[wid] = i1;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv1 = sh_v1[0], bv2 = sh_v2[0];
        int32_t bi1 = sh_i1[0];
        #pragma unroll
        for (int w = 1; w < 4; w++) {
            d_merge_top2(bv1, bi1, bv2, sh_v1[w], sh_i1[w], sh_v2[w]);
        }
        int32_t out_tok = 0;
        if (bi1 >= 0) {
            out_tok = (uint32_t(bi1) < n_prefix) ? bi1 : int32_t(d_extra_ids[uint32_t(bi1) - n_prefix]);
        }
        *out_id = out_tok;
        if (out_margin) *out_margin = (bv2 > -0.5e30f) ? (bv1 - bv2) : 0.0f;
    }
}

void launch_argmax_with_margin_shortlist(
    const float* d_logits,
    uint32_t n_prefix,
    const uint32_t* d_extra_ids, const uint32_t* d_n_extra, uint32_t max_extra,
    int32_t* d_out_id, float* d_out_margin,
    cudaStream_t stream) {
    ensure_internal_scratch();
    k_argmax_margin_shortlist_stage1<<<kArgmaxBlks, 256, 0, stream>>>(
        d_logits, n_prefix, d_extra_ids, d_n_extra, max_extra,
        g_argmax_val, g_argmax_val2, g_argmax_idx);
    k_argmax_margin_shortlist_stage2<<<1, 128, 0, stream>>>(
        g_argmax_val, g_argmax_val2, g_argmax_idx,
        n_prefix, d_extra_ids, d_out_id, d_out_margin, kArgmaxBlks);
}

void launch_argmax_batch(const float* d_logits, int32_t* d_out_ids, uint32_t n,
                         uint32_t B, cudaStream_t stream) {
    ensure_internal_scratch();
    dim3 g1(kArgmaxBlks, B);
    k_argmax_batch_stage1<<<g1, 256, 0, stream>>>(d_logits, g_argmax_val, g_argmax_idx, n, kArgmaxBlks);
    k_argmax_batch_stage2<<<B, 128, 0, stream>>>(g_argmax_val, g_argmax_idx, d_out_ids, kArgmaxBlks);
}

// Exact 2-stage GPU Top-64 (sorted descending) for B <= 8 rows of logits[B, vocab].
// Eliminates 3 MB D2H logits transfer + 3x 248K CPU partial_sort (~12 ms/cycle saved!).
__global__ void k_topk64_batch_stage1(const float* __restrict__ logits,
                                      float* __restrict__ out_val,
                                      int32_t* __restrict__ out_idx,
                                      uint32_t n) {
    const uint32_t blk = blockIdx.x;   // 0..127
    const uint32_t t = blockIdx.y;     // 0..B-1
    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t wid = tid >> 5;     // 0..7
    const uint32_t lane = tid & 31u;
    const float* row = logits + size_t(t) * n;

    float lv[8];
    int32_t li[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) { lv[j] = -1e30f; li[j] = 0x7FFFFFFF; }
    uint32_t cnt = 0;
    for (uint32_t idx = blk * 256u + tid; idx < n; idx += kTopk64Blks * 256u) {
        const float v = row[idx];
        if (cnt < 8u) {
            lv[cnt] = v;
            li[cnt] = int32_t(idx);
            cnt++;
        } else {
            int mn = 0;
            #pragma unroll
            for (int j = 1; j < 8; j++) if (lv[j] < lv[mn]) mn = j;
            if (v > lv[mn]) { lv[mn] = v; li[mn] = int32_t(idx); }
        }
    }

    int best_j = 0;
    float cur_v = lv[0];
    int32_t cur_i = li[0];
    #pragma unroll
    for (int j = 1; j < 8; j++) {
        if (lv[j] > cur_v || (lv[j] == cur_v && li[j] < cur_i)) {
            cur_v = lv[j]; cur_i = li[j]; best_j = j;
        }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_t[8];
    __shared__ int32_t sh_win_tid;

    const size_t obase = (size_t(t) * kTopk64Blks + blk) * 64u;
    for (uint32_t k = 0; k < 64u; k++) {
        float wv = cur_v;
        int32_t wi = cur_i;
        int32_t wt = int32_t(tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, wt, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; wt = ot; }
        }
        if (lane == 0u) { sh_v[wid] = wv; sh_i[wid] = wi; sh_t[wid] = wt; }
        __syncthreads();
        if (tid == 0u) {
            float bv = sh_v[0];
            int32_t bi = sh_i[0];
            int32_t bt = sh_t[0];
            #pragma unroll
            for (int w = 1; w < 8; w++) {
                if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {
                    bv = sh_v[w]; bi = sh_i[w]; bt = sh_t[w];
                }
            }
            out_val[obase + k] = bv;
            out_idx[obase + k] = bi;
            sh_win_tid = bt;
        }
        __syncthreads();
        if (int32_t(tid) == sh_win_tid) {
            lv[best_j] = -1e30f;
            li[best_j] = 0x7FFFFFFF;
            best_j = 0;
            cur_v = lv[0];
            cur_i = li[0];
            #pragma unroll
            for (int j = 1; j < 8; j++) {
                if (lv[j] > cur_v || (lv[j] == cur_v && li[j] < cur_i)) {
                    cur_v = lv[j]; cur_i = li[j]; best_j = j;
                }
            }
        }
    }
}

__global__ void k_topk64_batch_stage2(const float* __restrict__ in_val,
                                      const int32_t* __restrict__ in_idx,
                                      float* __restrict__ out_val,
                                      int32_t* __restrict__ out_idx) {
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..127 (one per Stage-1 block)
    const uint32_t wid = tid >> 5;     // 0..3
    const uint32_t lane = tid & 31u;
    const size_t ibase = (size_t(t) * kTopk64Blks + tid) * 64u;
    uint32_t ptr = 0;
    float cur_v = in_val[ibase];
    int32_t cur_i = in_idx[ibase];

    __shared__ float sh_v[4];
    __shared__ int32_t sh_i[4];
    __shared__ int32_t sh_t[4];
    __shared__ int32_t sh_win_tid;

    const size_t obase = size_t(t) * 64u;
    for (uint32_t k = 0; k < 64u; k++) {
        float wv = cur_v;
        int32_t wi = cur_i;
        int32_t wt = int32_t(tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, wt, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; wt = ot; }
        }
        if (lane == 0u) { sh_v[wid] = wv; sh_i[wid] = wi; sh_t[wid] = wt; }
        __syncthreads();
        if (tid == 0u) {
            float bv = sh_v[0];
            int32_t bi = sh_i[0];
            int32_t bt = sh_t[0];
            #pragma unroll
            for (int w = 1; w < 4; w++) {
                if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {
                    bv = sh_v[w]; bi = sh_i[w]; bt = sh_t[w];
                }
            }
            out_val[obase + k] = bv;
            out_idx[obase + k] = bi;
            sh_win_tid = bt;
        }
        __syncthreads();
        if (int32_t(tid) == sh_win_tid) {
            ptr++;
            if (ptr < 64u) {
                cur_v = in_val[ibase + ptr];
                cur_i = in_idx[ibase + ptr];
            } else {
                cur_v = -1e30f;
                cur_i = 0x7FFFFFFF;
            }
        }
    }
}

void launch_topk64_batch(const float* d_logits, float* d_out_vals, int32_t* d_out_ids,
                         uint32_t n, uint32_t B, cudaStream_t stream) {
    ensure_internal_scratch();
    dim3 g1(kTopk64Blks, B);
    k_topk64_batch_stage1<<<g1, 256, 0, stream>>>(d_logits, g_topk64_val, g_topk64_idx, n);
    k_topk64_batch_stage2<<<B, kTopk64Blks, 0, stream>>>(g_topk64_val, g_topk64_idx, d_out_vals, d_out_ids);
}


__global__ void k_shared_gate_add_batch(const float* __restrict__ w, const float* __restrict__ X,
                                        const float* __restrict__ sh_out, float* __restrict__ Y,
                                        uint32_t hidden) {
    const uint32_t t = blockIdx.x;
    const float* xt = X + size_t(t) * hidden;
    const float* st = sh_out + size_t(t) * hidden;
    float* yt = Y + size_t(t) * hidden;
    __shared__ float smem[32];
    __shared__ float s_g;
    float dot = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) dot = fmaf(w[i], xt[i], dot);
    float tot = block_sum(dot, smem);
    if (threadIdx.x == 0) s_g = d_sigmoid(tot);
    __syncthreads();
    float g = s_g;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) yt[i] = fmaf(g, st[i], yt[i]);
}

void launch_shared_gate_add_batch(const float* d_sh_gate_w, const float* d_X,
                                  const float* d_sh_out, float* d_Y,
                                  uint32_t hidden, uint32_t B, cudaStream_t stream) {
    k_shared_gate_add_batch<<<B, 256, 0, stream>>>(d_sh_gate_w, d_X, d_sh_out, d_Y, hidden);
}


__global__ void k_quantize_q8_0(const float* __restrict__ src, DBlockQ8_0* __restrict__ dst, uint32_t nb) {
    const uint32_t b = blockIdx.x;
    const uint32_t lane = threadIdx.x;  // 0..31
    if (b >= nb) return;
    float v = src[b * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 127.0f;
    float id = d > 0.0f ? (1.0f / d) : 0.0f;
    if (lane == 0) {
        __half h = __float2half(d);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[b].d = bits;
    }
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    dst[b].qs[lane] = int8_t(q);
}

void launch_quantize_q8_0(const float* d_src, void* d_dst, uint32_t n, cudaStream_t stream) {
    uint32_t nb = n >> 5;
    k_quantize_q8_0<<<nb, 32, 0, stream>>>(d_src, static_cast<DBlockQ8_0*>(d_dst), nb);
}

__global__ void k_quantize_q4_0(const float* __restrict__ src, DBlockQ4_0* __restrict__ dst,
                                uint32_t n_blocks) {
    const uint32_t b = blockIdx.x;
    if (b >= n_blocks) return;
    const uint32_t lane = threadIdx.x;  // 0..31
    const float v = src[size_t(b) * 32u + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 7.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const uint32_t q = uint32_t(max(0, min(15, __float2int_rn(v * id) + 8)));
    const uint32_t q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);
    if (lane == 0u) {
        __half h = __float2half(d);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[b].d = bits;
    }
    if (lane < 16u) {
        dst[b].qs[lane] = uint8_t((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
}

void launch_quantize_q4_0(const float* d_src, void* d_dst, uint32_t n, cudaStream_t stream) {
    uint32_t nb = n >> 5;
    if (nb == 0u) return;
    k_quantize_q4_0<<<nb, 32, 0, stream>>>(d_src, static_cast<DBlockQ4_0*>(d_dst), nb);
}

__global__ void k_quantize_q8_0_to_paged(const float* __restrict__ src_k,
                                         const float* __restrict__ src_v,
                                         uint8_t* const* __restrict__ k_pages,
                                         uint8_t* const* __restrict__ v_pages,
                                         uint32_t start_pos_val, uint32_t kv_dim,
                                         uint32_t kv_row_bytes, uint32_t B,
                                         const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t b = blockIdx.x;  // 0..nb_per_tok-1
    const uint32_t y = blockIdx.y;  // 0..2*B-1
    const bool is_v = (y >= B);
    const uint32_t t = is_v ? (y - B) : y;
    const uint32_t lane = threadIdx.x;  // 0..31
    const float* src = (is_v ? src_v : src_k) + size_t(t) * kv_dim + b * 32;
    float v = src[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 127.0f;
    float id = d > 0.0f ? (1.0f / d) : 0.0f;

    const uint32_t pos = start_pos + t;
    const uint32_t pg = pos >> 12;
    const uint32_t row_off = (pos & 4095u) * kv_row_bytes;
    DBlockQ8_0* dst = reinterpret_cast<DBlockQ8_0*>((is_v ? v_pages[pg] : k_pages[pg]) + row_off);
    if (lane == 0) {
        __half h = __float2half(d);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[b].d = bits;
    }
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    dst[b].qs[lane] = int8_t(q);
}

void launch_quantize_q8_0_to_paged(const float* d_sp_k, const float* d_sp_v,
                                   uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                                   uint32_t start_pos, uint32_t kv_dim, uint32_t kv_row_bytes,
                                   uint32_t B, cudaStream_t stream,
                                   const uint32_t* d_pos_ptr) {
    dim3 grid(kv_dim >> 5, B * 2);
    k_quantize_q8_0_to_paged<<<grid, 32, 0, stream>>>(
        d_sp_k, d_sp_v, d_k_pages, d_v_pages, start_pos, kv_dim, kv_row_bytes, B, d_pos_ptr);
}

__global__ void k_quantize_q8_0_kv_direct_dp(const float* __restrict__ src_k,
                                             const float* __restrict__ src_v,
                                             uint8_t* __restrict__ dst_k,
                                             uint8_t* __restrict__ dst_v,
                                             const uint32_t* __restrict__ d_slot_ptr,
                                             uint32_t kv_dim, uint32_t kv_row_bytes,
                                             uint32_t B) {
    const uint32_t b = blockIdx.x;
    const uint32_t y = blockIdx.y;
    const bool is_v = (y >= B);
    const uint32_t t = is_v ? (y - B) : y;
    const uint32_t lane = threadIdx.x;
    const float* src = (is_v ? src_v : src_k) + size_t(t) * kv_dim + b * 32;
    float v = src[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 127.0f;
    float id = d > 0.0f ? (1.0f / d) : 0.0f;

    const uint32_t slot = (*d_slot_ptr) + t;
    DBlockQ8_0* dst = reinterpret_cast<DBlockQ8_0*>((is_v ? dst_v : dst_k) + size_t(slot) * kv_row_bytes);
    if (lane == 0) {
        __half h = __float2half(d);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[b].d = bits;
    }
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    dst[b].qs[lane] = int8_t(q);
}

void launch_quantize_q8_0_kv_direct_dp(const float* d_sp_k, const float* d_sp_v,
                                       uint8_t* d_k_direct, uint8_t* d_v_direct,
                                       const uint32_t* d_slot_ptr, uint32_t kv_dim,
                                       uint32_t kv_row_bytes, uint32_t B,
                                       cudaStream_t stream) {
    dim3 grid(kv_dim >> 5, B * 2);
    k_quantize_q8_0_kv_direct_dp<<<grid, 32, 0, stream>>>(
        d_sp_k, d_sp_v, d_k_direct, d_v_direct, d_slot_ptr, kv_dim, kv_row_bytes, B);
}

__global__ void k_quantize_q4_0_to_paged(const float* __restrict__ src_k,
                                         const float* __restrict__ src_v,
                                         uint8_t* const* __restrict__ k_pages,
                                         uint8_t* const* __restrict__ v_pages,
                                         uint32_t start_pos_val, uint32_t kv_dim,
                                         uint32_t kv_row_bytes, uint32_t B,
                                         const uint32_t* __restrict__ d_pos_ptr) {
    const uint32_t start_pos = d_pos_ptr ? *d_pos_ptr : start_pos_val;
    const uint32_t b = blockIdx.x;  // 0..nb_per_tok-1
    const uint32_t y = blockIdx.y;  // 0..2*B-1
    const bool is_v = (y >= B);
    const uint32_t t = is_v ? (y - B) : y;
    const uint32_t lane = threadIdx.x;  // 0..31
    const float* src = (is_v ? src_v : src_k) + size_t(t) * kv_dim + b * 32u;
    const float v = src[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 7.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const uint32_t q = uint32_t(max(0, min(15, __float2int_rn(v * id) + 8)));
    const uint32_t q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);

    const uint32_t pos = start_pos + t;
    const uint32_t pg = pos >> 12;
    const uint32_t row_off = (pos & 4095u) * kv_row_bytes;
    DBlockQ4_0* dst = reinterpret_cast<DBlockQ4_0*>((is_v ? v_pages[pg] : k_pages[pg]) + row_off);
    if (lane == 0u) {
        __half h = __float2half(d);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[b].d = bits;
    }
    if (lane < 16u) {
        dst[b].qs[lane] = uint8_t((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
}

void launch_quantize_q4_0_to_paged(const float* d_sp_k, const float* d_sp_v,
                                   uint8_t* const* d_k_pages, uint8_t* const* d_v_pages,
                                   uint32_t start_pos, uint32_t kv_dim, uint32_t kv_row_bytes,
                                   uint32_t B, cudaStream_t stream,
                                   const uint32_t* d_pos_ptr) {
    dim3 grid(kv_dim >> 5, B * 2);
    k_quantize_q4_0_to_paged<<<grid, 32, 0, stream>>>(
        d_sp_k, d_sp_v, d_k_pages, d_v_pages, start_pos, kv_dim, kv_row_bytes, B, d_pos_ptr);
}

__global__ void k_quantize_q4_0_kv_direct_dp(const float* __restrict__ src_k,
                                             const float* __restrict__ src_v,
                                             uint8_t* __restrict__ dst_k,
                                             uint8_t* __restrict__ dst_v,
                                             const uint32_t* __restrict__ d_slot_ptr,
                                             uint32_t kv_dim, uint32_t kv_row_bytes,
                                             uint32_t B) {
    const uint32_t b = blockIdx.x;
    const uint32_t y = blockIdx.y;
    const bool is_v = (y >= B);
    const uint32_t t = is_v ? (y - B) : y;
    const uint32_t lane = threadIdx.x;
    const float* src = (is_v ? src_v : src_k) + size_t(t) * kv_dim + b * 32u;
    const float v = src[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 7.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const uint32_t q = uint32_t(max(0, min(15, __float2int_rn(v * id) + 8)));
    const uint32_t q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);

    const uint32_t slot = (*d_slot_ptr) + t;
    DBlockQ4_0* dst = reinterpret_cast<DBlockQ4_0*>((is_v ? dst_v : dst_k) + size_t(slot) * kv_row_bytes);
    if (lane == 0u) {
        __half h = __float2half(d);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[b].d = bits;
    }
    if (lane < 16u) {
        dst[b].qs[lane] = uint8_t((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
}

void launch_quantize_q4_0_kv_direct_dp(const float* d_sp_k, const float* d_sp_v,
                                       uint8_t* d_k_direct, uint8_t* d_v_direct,
                                       const uint32_t* d_slot_ptr, uint32_t kv_dim,
                                       uint32_t kv_row_bytes, uint32_t B,
                                       cudaStream_t stream) {
    dim3 grid(kv_dim >> 5, B * 2);
    k_quantize_q4_0_kv_direct_dp<<<grid, 32, 0, stream>>>(
        d_sp_k, d_sp_v, d_k_direct, d_v_direct, d_slot_ptr, kv_dim, kv_row_bytes, B);
}


// ---- CPU Q8_0 row quantizer (for 256K pinned RAM KV store) ------------------

void quantize_row_q8_0_cpu(const float* src, void* dst, uint32_t n) {
    auto* out = static_cast<DBlockQ8_0*>(dst);
    const uint32_t nb = n >> 5;
    for (uint32_t b = 0; b < nb; b++) {
        const float* x = src + size_t(b) * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        out[b].d = fp32_to_fp16(d);
        for (int i = 0; i < 32; i++) {
            int q = int(std::lround(x[i] * id));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out[b].qs[i] = int8_t(q);
        }
    }
}

void quantize_row_q4_0_cpu(const float* src, void* dst, uint32_t n) {
    auto* out = static_cast<DBlockQ4_0*>(dst);
    const uint32_t nb = n >> 5;
    for (uint32_t b = 0; b < nb; b++) {
        const float* x = src + size_t(b) * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 7.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = fp32_to_fp16(d);
        for (int j = 0; j < 16; j++) {
            int q0 = int(std::lround(x[j] * id)) + 8;
            int q1 = int(std::lround(x[j + 16] * id)) + 8;
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            out[b].qs[j] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }
}


}  // namespace f8::cu
