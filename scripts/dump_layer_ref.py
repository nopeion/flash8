#!/usr/bin/env python3
"""Dump Qwen4 layer reference cases (conv1d, HC mix/combine, MoE route+FFN) for test_layers.cpp.

Binary layout, little-endian float32 unless noted:
  uint32 magic 'LAY4'
  CONV: uint32 n_conv; per case: uint32 ch, kernel, T;
        w[kernel,ch]; b[ch]; state0[kernel-1,ch]; x[T,ch]; y[T,ch]; state1[kernel-1,ch]
  HC:   uint32 n_hc; per case: uint32 hc, hidden, low_rank; float eps;
        streams[hc,hidden]; norm_w[hc*hidden]; down_inject[low_rank+hc,hc*hidden];
        up[hc*hidden,low_rank]; block_out[hidden];
        mixed_ref[hidden]; inject_ref[hc]; out_ref[hc,hidden]
  MOE:  uint32 n_moe; per case: uint32 hidden, n_experts, k, ff, sff;
        router[n_experts,hidden]; gate_exps[n_experts,ff,hidden];
        up_exps[n_experts,ff,hidden]; down_exps[n_experts,hidden,ff];
        shared_gate[hidden]; shared_ffn[2*sff*hidden + hidden*sff];
        x[hidden]; idx_ref[k] (uint32); w_ref[k]; y_ref[hidden]
"""
import struct
import numpy as np

rng = np.random.default_rng(17)
EPS = 1e-6


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def rmsnorm(x, w, eps):
    rms = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return (x / rms) * w


def conv_ref(w, b, state0, x, ch, kernel):
    state = state0.copy()
    T = x.shape[0]
    y = np.empty_like(x)
    for t in range(T):
        for c in range(ch):
            acc = b[c]
            for d in range(kernel - 1):
                acc += w[d, c] * state[d, c]
            acc += w[kernel - 1, c] * x[t, c]
            y[t, c] = acc
        state = np.concatenate([state[1:], x[t][None, :]], axis=0)
    return y, state


def hc_ref(streams, norm_w, down_inject, up, block_out, hc, hidden, low_rank, eps):
    xn = np.empty_like(streams)
    for s in range(hc):
        xn[s] = rmsnorm(streams[s], norm_w[s * hidden:(s + 1) * hidden], eps)
    xn_flat = xn.reshape(-1)
    lo_inj = (down_inject @ xn_flat) / float(hc)
    lo = silu(lo_inj[:low_rank])
    inject = lo_inj[low_rank:]
    gate = sigmoid((up @ lo).reshape(hc, hidden))
    mixed = (xn * gate).mean(axis=0)
    w = 2.0 * sigmoid(inject)
    streams_out = streams + block_out[None, :] * w[:, None]
    return mixed, inject, streams_out


def expert_ffn_ref(gate, up, down, x):
    return down @ (silu(gate @ x) * (up @ x))


def moe_ref(x, router, gate_exps, up_exps, down_exps, shared_gate, shared_g, shared_u, shared_d, k):
    logits = router @ x
    e = np.exp(logits - logits.max())
    probs = e / e.sum()
    order = np.argsort(-probs, kind="stable")[:k]
    w = probs[order]
    w = w / max(float(w.sum()), 1e-20)
    y = np.zeros_like(x)
    for idx, wi in zip(order, w):
        y += wi * expert_ffn_ref(gate_exps[idx], up_exps[idx], down_exps[idx], x)
    sg = float(sigmoid(np.dot(shared_gate, x)))
    y += sg * expert_ffn_ref(shared_g, shared_u, shared_d, x)
    return order, w, y


def main():
    blob = b"LAY4"

    # --- conv cases ---
    conv_cases = [(48, 4, 9), (96, 3, 1)]
    blob += struct.pack("<I", len(conv_cases))
    for ch, kernel, T in conv_cases:
        w = rng.standard_normal((kernel, ch)).astype(np.float32) * 0.2
        b = rng.standard_normal(ch).astype(np.float32) * 0.2
        state0 = rng.standard_normal((kernel - 1, ch)).astype(np.float32) * 0.2
        x = rng.standard_normal((T, ch)).astype(np.float32) * 0.2
        y, state1 = conv_ref(w, b, state0, x, ch, kernel)
        blob += struct.pack("<III", ch, kernel, T)
        for arr in (w, b, state0, x, y, state1):
            blob += arr.astype("<f4").tobytes()

    # --- hc cases ---
    hc_cases = [(4, 32, 16), (4, 64, 24)]
    blob += struct.pack("<I", len(hc_cases))
    for hc, hidden, low_rank in hc_cases:
        hc_dim = hc * hidden
        streams = rng.standard_normal((hc, hidden)).astype(np.float32) * 0.3
        norm_w = (1.0 + rng.standard_normal(hc_dim) * 0.1).astype(np.float32)
        down_inject = rng.standard_normal((low_rank + hc, hc_dim)).astype(np.float32) * 0.1
        up = rng.standard_normal((hc_dim, low_rank)).astype(np.float32) * 0.1
        block_out = rng.standard_normal(hidden).astype(np.float32) * 0.3
        mixed, inject, out = hc_ref(streams, norm_w, down_inject, up, block_out,
                                    hc, hidden, low_rank, EPS)
        blob += struct.pack("<IIIf", hc, hidden, low_rank, EPS)
        for arr in (streams, norm_w, down_inject, up, block_out, mixed, inject, out):
            blob += arr.astype("<f4").tobytes()

    # --- moe cases ---
    moe_cases = [(32, 12, 4, 16, 16), (48, 24, 8, 24, 16)]
    blob += struct.pack("<I", len(moe_cases))
    for hidden, n_experts, k, ff, sff in moe_cases:
        router = rng.standard_normal((n_experts, hidden)).astype(np.float32) * 0.2
        gate_exps = rng.standard_normal((n_experts, ff, hidden)).astype(np.float32) * 0.2
        up_exps = rng.standard_normal((n_experts, ff, hidden)).astype(np.float32) * 0.2
        down_exps = rng.standard_normal((n_experts, hidden, ff)).astype(np.float32) * 0.2
        shared_gate = rng.standard_normal(hidden).astype(np.float32) * 0.2
        shared_g = rng.standard_normal((sff, hidden)).astype(np.float32) * 0.2
        shared_u = rng.standard_normal((sff, hidden)).astype(np.float32) * 0.2
        shared_d = rng.standard_normal((hidden, sff)).astype(np.float32) * 0.2
        x = rng.standard_normal(hidden).astype(np.float32) * 0.3
        idx, w, y = moe_ref(x, router, gate_exps, up_exps, down_exps,
                            shared_gate, shared_g, shared_u, shared_d, k)
        blob += struct.pack("<IIIII", hidden, n_experts, k, ff, sff)
        for arr in (router, gate_exps, up_exps, down_exps, shared_gate,
                    shared_g, shared_u, shared_d, x):
            blob += arr.astype("<f4").tobytes()
        for i in idx:
            blob += struct.pack("<I", int(i))
        blob += w.astype("<f4").tobytes()
        blob += y.astype("<f4").tobytes()

    with open("tests/layer_ref.bin", "wb") as f:
        f.write(blob)
    print(f"wrote tests/layer_ref.bin ({len(blob)} bytes)")


if __name__ == "__main__":
    main()
