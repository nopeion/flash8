#!/usr/bin/env python3
"""Dump KDA recurrent-reference cases for tests/test_kda.cpp.

Reference math (flash-linear-attention naive.py semantics), fp32 numpy:
    S = S * exp(g[..., None])                 # per-key-dim decay
    kv_mem = (k[..., None] * S).sum(-2)       # [H,V]
    delta = (v - kv_mem) * beta               # [H,V]
    S = S + k[..., None] * delta
    out = einsum('hk,hkv->hv', q, S)

Binary layout (all little-endian float32):
    uint32 n_cases
    per case: uint32 H, K, V, T
              inputs: q[T,H,K] k[T,H,K] v[T,H,V] g[T,H,K] beta[T,H] S0[H,K,V]
              outputs: S1[H,K,V] out[T,H,V]
    then norm cases: uint32 n_norm; per: uint32 rows, dim;
                     x[rows,dim]; xn[rows,dim]

    python scripts/dump_kda_ref.py
"""
import struct

import numpy as np

rng = np.random.default_rng(42)


def kda_ref(q, k, v, g, beta, S):
    # q,k,v: [T,H,K]/[T,H,K]/[T,H,V]; g: [T,H,K]; beta: [T,H]; S: [H,K,V]
    T, H, K = q.shape
    V = v.shape[2]
    S = S.copy()
    outs = np.empty((T, H, V), dtype=np.float32)
    for t in range(T):
        S = S * np.exp(g[t][..., None])
        kv_mem = (k[t][..., None] * S).sum(-2)          # [H,V]
        delta = (v[t] - kv_mem) * beta[t][..., None]    # [H,V]
        S = S + k[t][..., None] * delta[..., None, :]
        outs[t] = np.einsum("hk,hkv->hv", q[t], S)
    return S.astype(np.float32), outs.astype(np.float32)


def main():
    cases = [
        # (H, K, V, T)
        (4, 16, 24, 7),
        (8, 32, 48, 1),   # decode step
        (64, 128, 128, 5),  # GLM dims
        (2, 8, 8, 64),    # long sequence
    ]
    blob = struct.pack("<I", len(cases))
    for H, K, V, T in cases:
        q = rng.standard_normal((T, H, K)).astype(np.float32)
        k = rng.standard_normal((T, H, K)).astype(np.float32)
        v = rng.standard_normal((T, H, V)).astype(np.float32)
        g = (-rng.uniform(0, 5, (T, H, K))).astype(np.float32)
        beta = rng.uniform(0.01, 1.0, (T, H)).astype(np.float32)
        S0 = rng.standard_normal((H, K, V)).astype(np.float32)
        # FLA-style l2 norm on q,k (applied by the layer before the kernel)
        for arr in (q, k):
            nrm = np.sqrt((arr * arr).sum(-1, keepdims=True) + 1e-6)
            arr /= nrm
        S1, outs = kda_ref(q, k, v, g, beta, S0)
        blob += struct.pack("<IIII", H, K, V, T)
        for arr in (q, k, v, g, beta, S0, S1, outs):
            blob += arr.astype("<f4").tobytes()

    # norm cases
    norm_cases = [(13, 97), (64, 128), (1, 1)]
    blob += struct.pack("<I", len(norm_cases))
    for rows, dim in norm_cases:
        x = rng.standard_normal((rows, dim)).astype(np.float32)
        nrm = np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)
        xn = (x / nrm).astype(np.float32)
        blob += struct.pack("<II", rows, dim)
        blob += x.astype("<f4").tobytes()
        blob += xn.astype("<f4").tobytes()

    with open("tests/kda_ref.bin", "wb") as f:
        f.write(blob)
    print(f"wrote tests/kda_ref.bin ({len(blob)} bytes, {len(cases)} kda + "
          f"{len(norm_cases)} norm cases)")


if __name__ == "__main__":
    main()
