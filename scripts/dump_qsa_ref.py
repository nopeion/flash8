#!/usr/bin/env python3
"""Dump Qwen4 QSA (gated sparse GQA + K-pool indexer) & PLE references for tests/test_qsa.cpp."""
import struct
import numpy as np

rng = np.random.default_rng(31)
EPS = 1e-6


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def rmsnorm(x, w, eps=EPS):
    rms = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return (x / rms) * w


def partial_rope(x, rotary_dim, theta, pos):
    # x: [..., head_dim]
    out = x.copy()
    half = rotary_dim // 2
    idx = np.arange(half, dtype=np.float64)
    ang = float(pos) * (theta ** (-2.0 * idx / float(rotary_dim)))
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    x0 = out[..., :half].copy()
    x1 = out[..., half:rotary_dim].copy()
    out[..., :half] = x0 * c - x1 * s
    out[..., half:rotary_dim] = x0 * s + x1 * c
    return out


def main():
    blob = b"QSA4"

    # --- QSA + Indexer case ---
    hidden = 32
    H, HKV, D = 4, 2, 16
    rot_dim = 8
    theta = 1e7
    idx_h, idx_d, pool, topk = 2, 16, 4, 8  # max_pools = 2
    T = 14  # 3 full pools (0..3, 4..7, 8..11) + 2 tail tokens (12, 13) -> triggers selection!

    R = lambda *s: (rng.standard_normal(s) * 0.25).astype(np.float32)
    wq = R(H * 2 * D, hidden)
    wk = R(HKV * D, hidden)
    wv = R(HKV * D, hidden)
    wo = R(hidden, H * D)
    q_norm = (1.0 + R(D) * 0.2).astype(np.float32)
    k_norm = (1.0 + R(D) * 0.2).astype(np.float32)

    iq_proj = R(idx_h * idx_d, hidden)
    ik_proj = R(idx_d, hidden)
    iq_norm = (1.0 + R(idx_d) * 0.2).astype(np.float32)
    ik_norm = (1.0 + R(idx_d) * 0.2).astype(np.float32)

    xs = R(T, hidden)

    k_cache = np.zeros((T, HKV, D), dtype=np.float32)
    v_cache = np.zeros((T, HKV, D), dtype=np.float32)
    raw_k = np.zeros((T, idx_d), dtype=np.float32)
    pooled_k = np.zeros((T // pool, idx_d), dtype=np.float32)
    ys = np.zeros((T, hidden), dtype=np.float32)
    last_sel = None

    gqa = H // HKV
    for t in range(T):
        x = xs[t]
        raw_k[t] = ik_proj @ x
        n_tok = t + 1
        if n_tok % pool == 0:
            b = n_tok // pool - 1
            mean_k = raw_k[b * pool:(b + 1) * pool].mean(axis=0)
            pk = rmsnorm(mean_k, ik_norm, EPS)
            pooled_k[b] = partial_rope(pk, rot_dim, theta, b * pool)

        n_pools = n_tok // pool
        max_pools = topk // pool
        if n_pools <= max_pools:
            sel = list(range(n_tok))
        else:
            iq = (iq_proj @ x).reshape(idx_h, idx_d)
            iq = rmsnorm(iq, iq_norm, EPS)
            iq = partial_rope(iq, rot_dim, theta, t)
            scores = np.zeros(n_pools, dtype=np.float32)
            for b in range(n_pools):
                dots = iq @ pooled_k[b]
                scores[b] = np.maximum(dots, 0.0).sum() / np.sqrt(float(idx_d))
            top_b = sorted(np.argsort(-scores, kind="stable")[:max_pools].tolist())
            sel = []
            for b in top_b:
                sel.extend(range(b * pool, (b + 1) * pool))
            sel.extend(range(n_pools * pool, n_tok))
        last_sel = sel

        qg = (wq @ x).reshape(H, 2, D)
        q = partial_rope(rmsnorm(qg[:, 0, :], q_norm, EPS), rot_dim, theta, t)
        gate = qg[:, 1, :]
        k = partial_rope(rmsnorm((wk @ x).reshape(HKV, D), k_norm, EPS), rot_dim, theta, t)
        v = (wv @ x).reshape(HKV, D)
        k_cache[t] = k
        v_cache[t] = v

        att = np.zeros((H, D), dtype=np.float32)
        for h in range(H):
            kh = h // gqa
            ks = k_cache[sel, kh, :]
            vs = v_cache[sel, kh, :]
            sc = (ks @ q[h]) / np.sqrt(float(D))
            sc = sc - sc.max()
            p = np.exp(sc)
            p /= p.sum()
            att[h] = (p[:, None] * vs).sum(axis=0) * sigmoid(gate[h])
        ys[t] = wo @ att.reshape(-1)

    blob += struct.pack("<IIIIIIIIII", hidden, H, HKV, D, rot_dim, idx_h, idx_d, pool, topk, T)
    blob += struct.pack("<df", theta, EPS)
    for arr in (wq, wk, wv, wo, q_norm, k_norm, iq_proj, ik_proj, iq_norm, ik_norm, xs, ys):
        blob += arr.astype("<f4").tobytes()
    blob += struct.pack("<I", len(last_sel))
    for s in last_sel:
        blob += struct.pack("<i", int(s))

    # --- PLE case ---
    hc = 4
    hc_dim = hc * hidden
    kern, dil = 4, 3
    hist = (kern - 1) * dil
    Tp = 8
    ple_key = R(hc_dim, hidden)
    ple_val = R(hidden, hidden)
    ple_nk = (1.0 + R(hc_dim) * 0.2).astype(np.float32)
    ple_nq = (1.0 + R(hc_dim) * 0.2).astype(np.float32)
    ple_nc = (1.0 + R(hc_dim) * 0.2).astype(np.float32)
    ple_conv = R(kern, hc_dim)
    conv_st0 = R(hist, hc_dim)
    embs = R(Tp, hidden)
    res_in = R(Tp, hc_dim)
    res_out = np.zeros((Tp, hc_dim), dtype=np.float32)

    conv_st = conv_st0.copy()
    for t in range(Tp):
        k = (ple_key @ embs[t]).reshape(hc, hidden)
        v = ple_val @ embs[t]
        kn = rmsnorm(k, ple_nk.reshape(hc, hidden), EPS)
        qn = rmsnorm(res_in[t].reshape(hc, hidden), ple_nq.reshape(hc, hidden), EPS)
        dots = (kn * qn).sum(axis=-1) / np.sqrt(float(hidden))
        g = sigmoid(np.sign(dots) * np.sqrt(np.maximum(np.abs(dots), 1e-6)))
        gated = v[None, :] * g[:, None]
        normed = rmsnorm(gated, ple_nc.reshape(hc, hidden), EPS).reshape(-1)
        cout = np.zeros(hc_dim, dtype=np.float32)
        for ki in range(kern - 1):
            cout += ple_conv[ki] * conv_st[ki * dil]
        cout += ple_conv[kern - 1] * normed
        cout = silu(cout)
        conv_st = np.concatenate([conv_st[1:], normed[None, :]], axis=0)
        res_out[t] = res_in[t] + gated.reshape(-1) + cout

    blob += struct.pack("<IIIII", hc, hidden, kern, dil, Tp)
    for arr in (ple_key, ple_val, ple_nk, ple_nq, ple_nc, ple_conv, conv_st0, embs, res_in, res_out):
        blob += arr.astype("<f4").tobytes()

    with open("tests/qsa_ref.bin", "wb") as f:
        f.write(blob)
    print(f"wrote tests/qsa_ref.bin ({len(blob)} bytes)")


if __name__ == "__main__":
    main()
