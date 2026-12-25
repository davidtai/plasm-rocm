#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exact NumPy/FP64 reference oracle mirroring Sushi's DeepSeek-V4.1-Flash math.

Generates deterministic binary test vectors and golden outputs for all 9 kernels
under arch/gfx1201/engines/deepseek_v41/kernels_moe/ plus the opt-in
swiglu_limit path in serving/stq/k_stq_pair1_moe_gu.

Reference sources:
  - sushi src/dsv41/dsv41_weights.zig (Embed, hcMixes, hcCollapse, hcExpandOps, clampedSwiglu)
  - sushi src/dsv41/dsv41_qat.zig     (HC_SPLIT_SOURCE Sinkhorn-20)
  - sushi src/dsv41/dsv41_moe.zig     (router sqrtsoftplus, engramGateOps)
  - sushi src/dsv41/dsv41_kernels.zig (ROUTE_BODY, ENGRAM_SOURCE)
  - sushi src/engram.zig              (MXFP8 E4M3FN + UE8M0)
"""

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = 0x44535634  # "DSV4"
VERSION = 1

H = 5120
I = 2304
E = 384
V_ARGMAX = 129280
V_EMBED = 64
ENGRAM_N = 24 * 256  # 6144
RMS_EPS = np.float32(1e-20)
HC_EPS = np.float32(1e-6)
ROUTE_SCALE = np.float32(1.5)
SWIGLU_LIMIT = np.float32(10.0)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 BF16."""
    u = np.asarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    return ((u + bias) >> 16).astype(np.uint16)


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    return (np.asarray(arr, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def ref_embed_q4g64(emb_w: np.ndarray, scales_bf16: np.ndarray, biases_bf16: np.ndarray, tok_id: int) -> np.ndarray:
    words = emb_w[tok_id]  # u32 [H//8]
    s = bf16_u16_to_f32(scales_bf16[tok_id])  # f32 [H//64]
    b = bf16_u16_to_f32(biases_bf16[tok_id])  # f32 [H//64]
    out = np.empty(H, dtype=np.float32)
    for widx in range(H // 8):
        w = int(words[widx])
        g = widx >> 3
        sg = np.float32(s[g])
        bg = np.float32(b[g])
        for k in range(8):
            q = np.float32((w >> (4 * k)) & 0xF)
            out[widx * 8 + k] = np.float32(q * sg + bg)
    return np.broadcast_to(out[None, :], (4, H)).copy()


def ref_hc_split(mixes: np.ndarray, scale: np.ndarray, base: np.ndarray, iters: int = 20, eps: float = 1e-6):
    """Exact mirror of dsv41_qat.zig HC_SPLIT_SOURCE (computed in fp64 -> fp32)."""
    m64 = mixes.astype(np.float64)
    sc = scale.astype(np.float64)
    bs = base.astype(np.float64)
    pre = np.zeros(4, dtype=np.float64)
    post = np.zeros(4, dtype=np.float64)
    for j in range(4):
        zp = m64[j] * sc[0] + bs[j]
        pre[j] = 1.0 / (1.0 + math.exp(-zp)) + eps
        zq = m64[4 + j] * sc[1] + bs[4 + j]
        post[j] = 2.0 / (1.0 + math.exp(-zq))
    c = (m64[8:24] * sc[2] + bs[8:24]).reshape(4, 4)
    c = c - c.max(axis=1, keepdims=True)
    c = np.exp(c)
    c = c / c.sum(axis=1, keepdims=True) + eps
    for it in range(iters):
        if it != 0:
            c = c / (c.sum(axis=1, keepdims=True) + eps)
        c = c / (c.sum(axis=0, keepdims=True) + eps)
    return pre.astype(np.float32), post.astype(np.float32), c.astype(np.float32)


def ref_hc_pre(x_hc: np.ndarray, cpre, fn_w: np.ndarray, scale: np.ndarray, base: np.ndarray, norm_w_f32: np.ndarray):
    flat = x_hc.reshape(-1).astype(np.float64)
    rs_flat = 1.0 / math.sqrt(float(np.mean(flat * flat)) + float(RMS_EPS))
    mixes = (fn_w.astype(np.float64) @ flat) * rs_flat
    pre, post, comb = ref_hc_split(mixes, scale, base, iters=20, eps=float(HC_EPS))
    cp = pre.astype(np.float64) if cpre is None else cpre.astype(np.float64)
    u = cp @ x_hc.astype(np.float64)
    rs_u = 1.0 / math.sqrt(float(np.mean(u * u)) + float(RMS_EPS))
    h_out = (u * rs_u * norm_w_f32.astype(np.float64)).astype(np.float32)
    return h_out, pre, post, comb


def ref_hc_post(x_hc: np.ndarray, y: np.ndarray, post: np.ndarray, comb: np.ndarray) -> np.ndarray:
    """Exact mirror of dsv41_weights.zig hcExpandOps: out[k] = post[k]*y + sum_j comb[j,k]*x[j]."""
    res = comb.astype(np.float64).T @ x_hc.astype(np.float64)
    br = post.astype(np.float64)[:, None] * y.astype(np.float64)[None, :]
    return (br + res).astype(np.float32)


def ref_sqrtsoftplus(z: np.ndarray) -> np.ndarray:
    z64 = z.astype(np.float64)
    sp = np.maximum(z64, 0.0) + np.log1p(np.exp(-np.abs(z64)))
    return np.sqrt(sp).astype(np.float32)


def ref_router_top6(logits: np.ndarray, bias: np.ndarray, route_scale: float = 1.5):
    score = ref_sqrtsoftplus(logits)
    sel = (score.astype(np.float64) + bias.astype(np.float64)).astype(np.float32)
    # Deterministic sort: descending sel, ascending expert id on exact tie
    order = sorted(range(len(logits)), key=lambda i: (-float(sel[i]), i))
    ids = np.array(order[:6], dtype=np.uint32)
    picked = score[ids].astype(np.float64)
    w = (picked / (picked.sum() + 1e-20) * route_scale).astype(np.float32)
    return ids, w


def decode_e4m3fn_scalar(code: int) -> float:
    s = (code >> 7) & 1
    e = (code >> 3) & 0xF
    m = code & 7
    if e == 15 and m == 7:
        return float("nan")
    if e == 0:
        val = (m / 8.0) * (2.0 ** -6)
    else:
        val = (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return -val if s else val


def decode_ue8m0_scalar(sb: int) -> float:
    if sb == 255:
        return float("nan")
    return 2.0 ** (sb - 127)


def ref_engram_dequant_mxfp8(raw_w: np.ndarray, raw_s: np.ndarray) -> np.ndarray:
    n = len(raw_w)
    out = np.empty(n, dtype=np.float32)
    lut = [decode_e4m3fn_scalar(c) for c in range(256)]
    slut = [decode_ue8m0_scalar(s) for s in range(256)]
    for i in range(n):
        out[i] = np.float32(lut[int(raw_w[i])] * slut[int(raw_s[i >> 5])])
    return out


def ref_engram_apply(x_hc: np.ndarray, kv: np.ndarray, qk: np.ndarray) -> np.ndarray:
    """Exact mirror of dsv41_moe.zig engramGateOps / dsv41_kernels.zig ENGRAM_SOURCE."""
    d = x_hc.shape[1]
    out = np.empty_like(x_hc, dtype=np.float32)
    val = kv[4].astype(np.float64)
    for j in range(4):
        xj = x_hc[j].astype(np.float64)
        kj = kv[j].astype(np.float64)
        qkj = qk[j].astype(np.float64)
        sh = float(np.sum(xj * xj))
        sk = float(np.sum(kj * kj))
        sd = float(np.sum((xj * qkj) * kj))
        rh = 1.0 / math.sqrt(sh / d + float(RMS_EPS))
        rk = 1.0 / math.sqrt(sk / d + float(RMS_EPS))
        dot = sd * (rh * rk) / math.sqrt(d)
        mg = math.sqrt(max(abs(dot), 1e-6))
        s = -mg if dot < 0.0 else mg
        g = 1.0 / (1.0 + math.exp(-s))
        out[j] = (xj + g * val).astype(np.float32)
    return out


def ref_clamped_swiglu(gate: np.ndarray, up: np.ndarray, limit: float) -> np.ndarray:
    """Exact mirror of dsv41_weights.zig clampedSwiglu."""
    g = gate.astype(np.float64)
    u = up.astype(np.float64)
    if limit > 0.0:
        g = np.minimum(g, limit)
        u = np.clip(u, -limit, limit)
    sig = 1.0 / (1.0 + np.exp(-g))
    return (g * sig * u).astype(np.float32)


def ref_rmsnorm(x_hc: np.ndarray, cpre, norm_w_f32: np.ndarray) -> np.ndarray:
    u = x_hc[0].astype(np.float64) if cpre is None else (cpre.astype(np.float64) @ x_hc.astype(np.float64))
    rs = 1.0 / math.sqrt(float(np.mean(u * u)) + float(RMS_EPS))
    return (u * rs * norm_w_f32.astype(np.float64)).astype(np.float32)


def ref_argmax(logits: np.ndarray) -> int:
    # np.argmax breaks ties to lowest index
    return int(np.argmax(logits))


def build_vectors(out_path: Path) -> None:
    rng = np.random.default_rng(20261225)
    blobs = []

    def add(arr: np.ndarray):
        b = np.ascontiguousarray(arr).tobytes()
        blobs.append(b)
        return len(b)

    # 1. Embed q4g64 (V_EMBED=64, H=5120, tok_id=37)
    tok_id = 37
    emb_w = rng.integers(0, 0x100000000, size=(V_EMBED, H // 8), dtype=np.uint32)
    emb_scales = f32_to_bf16_u16(rng.uniform(0.01, 0.25, size=(V_EMBED, H // 64)).astype(np.float32))
    emb_biases = f32_to_bf16_u16(rng.uniform(-1.5, 1.5, size=(V_EMBED, H // 64)).astype(np.float32))
    emb_ref = ref_embed_q4g64(emb_w, emb_scales, emb_biases, tok_id)

    # 2. HC Pre (D=5120, both carried cpre and self-collapse)
    hc_x = rng.normal(0.0, 0.7, size=(4, H)).astype(np.float32)
    hc_cpre = np.array([0.42, 0.19, 0.31, 0.08], dtype=np.float32)
    hc_fn_w = rng.normal(0.0, 0.05, size=(24, 4 * H)).astype(np.float32)
    hc_scale = np.array([0.75, 0.55, 0.85], dtype=np.float32)
    hc_base = rng.normal(0.0, 0.3, size=(24,)).astype(np.float32)
    hc_norm_bf16 = f32_to_bf16_u16(rng.uniform(0.5, 1.8, size=(H,)).astype(np.float32))
    hc_norm_f32 = bf16_u16_to_f32(hc_norm_bf16)
    hc_h_ref, hc_pre_ref, hc_post_ref, hc_comb_ref = ref_hc_pre(
        hc_x, hc_cpre, hc_fn_w, hc_scale, hc_base, hc_norm_f32
    )
    hc_h_self_ref, _, _, _ = ref_hc_pre(
        hc_x, None, hc_fn_w, hc_scale, hc_base, hc_norm_f32
    )

    # 3. HC Post (D=5120)
    hc_y = rng.normal(0.0, 0.8, size=(H,)).astype(np.float32)
    hc_post_out_ref = ref_hc_post(hc_x, hc_y, hc_post_ref, hc_comb_ref)

    # 4. Gate Logits (E=384, D=5120, BF16) + Router Top-6 (with extremes & exact ties)
    rt_x = rng.normal(0.0, 0.5, size=(H,)).astype(np.float32)
    rt_gate_w_bf16 = f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(E, H)).astype(np.float32))
    rt_gate_w_f32 = bf16_u16_to_f32(rt_gate_w_bf16)
    rt_logits_ref = (rt_gate_w_f32.astype(np.float64) @ rt_x.astype(np.float64)).astype(np.float32)

    # Separate stress logits for router_top6 testing extremes & exact tie-breaking
    rt_stress_logits = rng.normal(0.0, 4.0, size=(E,)).astype(np.float32)
    rt_stress_logits[0] = -30.0
    rt_stress_logits[1] = 0.0
    rt_stress_logits[2] = 1e-5
    rt_stress_logits[3] = -1e-5
    rt_stress_logits[4] = 20.0
    rt_bias = rng.normal(0.0, 0.2, size=(E,)).astype(np.float32)
    # Create an exact tie in selection score at experts 55, 183, 311 (all in rank 2..4)
    rt_stress_logits[55] = 12.0
    rt_stress_logits[183] = 12.0
    rt_stress_logits[311] = 12.0
    rt_bias[55] = 0.5
    rt_bias[183] = 0.5
    rt_bias[311] = 0.5
    rt_ids_ref, rt_w_ref = ref_router_top6(rt_stress_logits, rt_bias, float(ROUTE_SCALE))

    # 5. Engram MXFP8 Dequant (6144 elements, covering all 256 E4M3FN codes except NaN)
    eng_raw_w = rng.integers(0, 256, size=(ENGRAM_N,), dtype=np.uint8)
    # Replace NaN codes (0x7F, 0xFF) with valid finite codes
    eng_raw_w = np.where((eng_raw_w & 0x7F) == 0x7F, np.uint8(0x7E), eng_raw_w)
    # First 256 entries cover every byte 0..255 (with 0x7F/0xFF remapped to 0x7E/0xFE)
    for c in range(256):
        eng_raw_w[c] = np.uint8(c - 1 if (c & 0x7F) == 0x7F else c)
    eng_raw_s = rng.integers(115, 138, size=(ENGRAM_N // 32,), dtype=np.uint8)
    eng_raw_s[0] = np.uint8(127)  # 1.0
    eng_raw_s[1] = np.uint8(120)  # 2^-7
    eng_raw_s[2] = np.uint8(135)  # 2^8
    eng_raw_s[3] = np.uint8(1)    # 2^-126
    eng_raw_s[4] = np.uint8(250)  # 2^123 (keep product finite: max 448 * 2^123 < 2^132, wait -> 2^118 safe)
    eng_raw_s[4] = np.uint8(240)  # 2^113 (448 * 2^113 < 2^122, finite f32)
    eng_deq_ref = ref_engram_dequant_mxfp8(eng_raw_w, eng_raw_s)

    # 6. Engram Apply (D=5120, 4 streams: positive, negative, tiny, and large dot)
    eng_x = rng.normal(0.0, 0.7, size=(4, H)).astype(np.float32)
    eng_kv = rng.normal(0.0, 0.6, size=(5, H)).astype(np.float32)
    # Force stream 0 positive dot, stream 1 negative dot, stream 2 near-zero dot (<1e-6 floor)
    eng_kv[0] = eng_x[0] * 0.5 + rng.normal(0.0, 0.1, size=(H,)).astype(np.float32)
    eng_kv[1] = -eng_x[1] * 0.5 + rng.normal(0.0, 0.1, size=(H,)).astype(np.float32)
    eng_q_bf16 = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(4, H)).astype(np.float32))
    eng_k_bf16 = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(4, H)).astype(np.float32))
    eng_qk_f32 = (bf16_u16_to_f32(eng_q_bf16) * bf16_u16_to_f32(eng_k_bf16)).astype(np.float32)
    eng_qk_f32[2] = 0.0  # force dot == 0 -> hits 1e-6 floor
    eng_q_bf16[2] = 0
    eng_out_ref = ref_engram_apply(eng_x, eng_kv, eng_qk_f32)

    # 7. SwiGLU Clamp + Add (N=2304 for SwiGLU, N=5120 for Add)
    sw_g = rng.normal(0.0, 8.0, size=(I,)).astype(np.float32)
    sw_u = rng.normal(0.0, 8.0, size=(I,)).astype(np.float32)
    # Explicit boundary tests: +25 clamped to +10, -25 NOT clamped on gate, -25 clamped to -10 on up
    sw_g[0], sw_u[0] = 25.0, 25.0
    sw_g[1], sw_u[1] = -25.0, -25.0
    sw_g[2], sw_u[2] = -100.0, 15.0
    sw_g[3], sw_u[3] = 10.0, -10.0
    sw_clamped_ref = ref_clamped_swiglu(sw_g, sw_u, float(SWIGLU_LIMIT))
    sw_unclamped_ref = ref_clamped_swiglu(sw_g, sw_u, 0.0)
    add_a = rng.normal(0.0, 2.0, size=(H,)).astype(np.float32)
    add_b = rng.normal(0.0, 2.0, size=(H,)).astype(np.float32)
    add_ref = (add_a + add_b).astype(np.float32)

    # 8. Final RMSNorm (H=5120) & Argmax (V=129280 with exact ties)
    fn_norm_bf16 = f32_to_bf16_u16(rng.uniform(0.5, 2.0, size=(H,)).astype(np.float32))
    fn_norm_f32 = bf16_u16_to_f32(fn_norm_bf16)
    fn_rms4_ref = ref_rmsnorm(hc_x, hc_cpre, fn_norm_f32)
    fn_rms1_ref = ref_rmsnorm(hc_x, None, fn_norm_f32)

    arg_logits = rng.normal(-5.0, 3.0, size=(V_ARGMAX,)).astype(np.float32)
    # Exact max tie at 73421 and 120001 -> must pick 73421 (lowest index)
    arg_logits[73421] = 17.25
    arg_logits[120001] = 17.25
    arg_logits[129279] = 17.24
    arg_best_idx = ref_argmax(arg_logits)
    assert arg_best_idx == 73421

    # Pack header + blobs in deterministic order
    tensors = [
        emb_w, emb_scales, emb_biases, emb_ref,
        hc_x, hc_cpre, hc_fn_w, hc_scale, hc_base, hc_norm_bf16,
        hc_h_ref, hc_pre_ref, hc_post_ref, hc_comb_ref, hc_h_self_ref,
        hc_y, hc_post_out_ref,
        rt_x, rt_gate_w_bf16, rt_logits_ref,
        rt_stress_logits, rt_bias, rt_ids_ref, rt_w_ref,
        eng_raw_w, eng_raw_s, eng_deq_ref,
        eng_x, eng_kv, eng_q_bf16, eng_k_bf16, eng_qk_f32, eng_out_ref,
        sw_g, sw_u, sw_clamped_ref, sw_unclamped_ref, add_a, add_b, add_ref,
        fn_norm_bf16, fn_rms4_ref, fn_rms1_ref, arg_logits,
    ]
    sizes = [add(t) for t in tensors]
    hdr = struct.pack(
        "<IIIIIIII",
        MAGIC, VERSION, tok_id, arg_best_idx,
        len(tensors), H, E, V_ARGMAX,
    )
    toc = struct.pack(f"<{len(sizes)}Q", *sizes)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(toc)
        for b in blobs:
            f.write(b)
    total_mb = (len(hdr) + len(toc) + sum(sizes)) / (1024 * 1024)
    print(f"ORACLE_OK: wrote {out_path} ({len(tensors)} tensors, {total_mb:.2f} MiB, argmax={arg_best_idx}, top6={rt_ids_ref.tolist()})")


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1 MoE kernel oracle")
    ap.add_argument("--out", type=Path, default=Path("build/oracle_vectors.bin"))
    args = ap.parse_args()
    build_vectors(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
