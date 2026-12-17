#!/usr/bin/env python3
"""Dump Qwen4 Gated DeltaNet (GDN) layer reference for tests/test_gdn_layer.cpp.

Binary (float32 LE):
  uint32 KH, H, K, hidden, kernel, T; float eps
  weights: qkv_z[2*key_dim+2*value_dim, hidden]
           conv_w[kernel, conv_dim]
           dt_bias[H], a[H], beta_alpha[2*H, hidden], norm_w[K], out[hidden, value_dim]
  state0: conv0[kernel-1, conv_dim], S0[H, K, K]
  x[T, hidden]; y_ref[T, hidden]; S1_ref[H, K, K]
"""
import struct
import numpy as np

rng = np.random.default_rng(23)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def l2norm(x, eps=1e-6):
    return x / np.sqrt((x * x).sum(axis=-1, keepdims=True) + eps)


def main():
    KH, H, K = 2, 4, 16
    hidden, kernel, T = 48, 4, 6
    eps = 1e-6
    key_dim = KH * K
    value_dim = H * K
    conv_dim = 2 * key_dim + value_dim
    proj_dim = conv_dim + value_dim
    rep = H // KH

    R = lambda *s: (rng.standard_normal(s) * 0.25).astype(np.float32)
    qkv_z = R(proj_dim, hidden)
    conv_w = R(kernel, conv_dim)
    dt_bias = R(H)
    a = -np.exp(R(H)).astype(np.float32)
    beta_alpha = R(2 * H, hidden)
    norm_w = (1.0 + R(K) * 0.4).astype(np.float32)
    out_w = R(hidden, value_dim)

    conv0 = R(kernel - 1, conv_dim)
    S0 = R(H, K, K)
    x = R(T, hidden)

    conv_state = conv0.copy()
    S = S0.copy()
    y = np.empty((T, hidden), dtype=np.float32)

    for t in range(T):
        proj = qkv_z @ x[t]
        qkv_in = proj[:conv_dim]
        z = proj[conv_dim:]

        c_out = np.empty(conv_dim, dtype=np.float32)
        for c in range(conv_dim):
            acc = 0.0
            for d in range(kernel - 1):
                acc += conv_w[d, c] * conv_state[d, c]
            acc += conv_w[kernel - 1, c] * qkv_in[c]
            c_out[c] = acc
        conv_state = np.concatenate([conv_state[1:], qkv_in[None, :]], axis=0)
        qkv = c_out * sigmoid(c_out)

        ba = beta_alpha @ x[t]
        beta = sigmoid(ba[:H])
        g = a * softplus(ba[H:] + dt_bias)

        q = l2norm(qkv[:key_dim].reshape(KH, K), 1e-6) / np.sqrt(float(K))
        k = l2norm(qkv[key_dim:2 * key_dim].reshape(KH, K), 1e-6)
        v = qkv[2 * key_dim:].reshape(H, K)

        qx = np.tile(q, (rep, 1))
        kx = np.tile(k, (rep, 1))

        S = S * np.exp(g[:, None, None])
        kv_mem = (kx[:, :, None] * S).sum(axis=1)
        delta = (v - kv_mem) * beta[:, None]
        S = S + kx[:, :, None] * delta[:, None, :]
        att = np.einsum("hk,hkv->hv", qx, S)

        rms = np.sqrt((att * att).mean(axis=-1, keepdims=True) + eps)
        att = (att / rms) * norm_w[None, :] * sigmoid(z.reshape(H, K))
        y[t] = out_w @ att.reshape(-1)

    blob = struct.pack("<IIIIIIf", KH, H, K, hidden, kernel, T, eps)
    for arr in (qkv_z, conv_w, dt_bias, a, beta_alpha, norm_w, out_w, conv0, S0, x, y, S):
        blob += arr.astype("<f4").tobytes()
    with open("tests/gdn_layer_ref.bin", "wb") as f:
        f.write(blob)
    print(f"wrote tests/gdn_layer_ref.bin ({len(blob)} bytes)")


if __name__ == "__main__":
    main()
