#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# ============================================================================
# arch/gfx1201/engines/deepseek_v41/kernels_dspark/test_dsv41_dspark_oracle.py
# Exact NumPy reference oracle matching Sushi's DSpark MTP math for:
#   - k_dsv41_dspark_glue (modes 0..4)
#   - k_dsv41_dspark_attn (bidirectional window + block + sink + inv-RoPE)
#   - k_dsv41_dspark_markov (5-step GPU-chained Markov bias + conf + argmax)
# ============================================================================

import argparse
import pathlib
import numpy as np

HIDDEN = 5120
HEAD_DIM = 512
N_HEADS = 64
O_GROUPS = 8
MARKOV_RANK = 256
VOCAB = 129280
DSPARK_E = 128
DSPARK_TOPK = 3
B = 5
RMS_EPS = 1e-20
ATTN_SCALE = float(1.0 / np.sqrt(512.0))
ROUTE_SCALE = 1.5


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # Match kernel RNE/trunc: kernel stores upper 16 bits after +0x7FFF+(bit16&1) or trunc
    lsb = (u >> 16) & 1
    u_r = u + np.uint32(0x7FFF) + lsb
    return (u_r >> 16).astype(np.uint16)


def bf16_u16_to_f32(b: np.ndarray) -> np.ndarray:
    u = b.astype(np.uint32) << 16
    return u.view(np.float32)


def make_plain_freqs() -> np.ndarray:
    i = np.arange(32, dtype=np.float64)
    return (10000.0 ** (-2.0 * i / 64.0)).astype(np.float32)


def apply_tail64_rope(x: np.ndarray, pos: int, freqs: np.ndarray, inverse: bool = False) -> np.ndarray:
    out = x.copy()
    ang = np.float64(pos) * freqs.astype(np.float64)
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    if inverse:
        s = -s
    a = out[..., 448:512:2].copy()
    b = out[..., 449:512:2].copy()
    out[..., 448:512:2] = a * c - b * s
    out[..., 449:512:2] = a * s + b * c
    return out


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(ms + eps)
    return (x.astype(np.float64) * inv * w.astype(np.float64)).astype(np.float32)


def generate(out_dir: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261225)
    freqs = make_plain_freqs()
    freqs.tofile(out_dir / "freqs_plain.bin")

    # 1. Glue mode 0: target mean(x_hc[B, 4, HIDDEN]) -> targets[B, 3, HIDDEN]
    x_hc = rng.standard_normal((B, 4, HIDDEN)).astype(np.float32) * 0.5
    x_hc.tofile(out_dir / "g0_xhc.bin")
    ref_t = np.zeros((B, 3, HIDDEN), dtype=np.float32)
    mean_x = np.mean(x_hc, axis=1)
    for slot in range(3):
        ref_t[:, slot, :] = mean_x
    ref_t.tofile(out_dir / "g0_ref.bin")

    # 2. Glue mode 1: (a) single-stream F32 norm, (b) 4-stream collapse + BF16 norm + hout
    x1 = rng.standard_normal((B, HIDDEN)).astype(np.float32) * 0.7
    w1_f32 = (rng.standard_normal((HIDDEN,)) * 0.3 + 1.0).astype(np.float32)
    x1.tofile(out_dir / "g1a_in.bin")
    w1_f32.tofile(out_dir / "g1a_w.bin")
    rms_norm(x1, w1_f32).tofile(out_dir / "g1a_ref.bin")

    cpre = rng.uniform(0.1, 0.9, size=(B, 4)).astype(np.float32)
    w1_bf16 = f32_to_bf16_u16((rng.standard_normal((HIDDEN,)) * 0.3 + 1.0).astype(np.float32))
    cpre.tofile(out_dir / "g1b_cpre.bin")
    w1_bf16.tofile(out_dir / "g1b_w.bin")
    hout = np.einsum("bs,bsd->bd", cpre.astype(np.float64), x_hc.astype(np.float64)).astype(np.float32)
    hnorm = rms_norm(hout, bf16_u16_to_f32(w1_bf16))
    hout.tofile(out_dir / "g1b_ref_hout.bin")
    hnorm.tofile(out_dir / "g1b_ref_norm.bin")

    # 3. Glue mode 2: KV-only RMSNorm + plain RoPE + BF16 store (ring_cap=512, pos0=510)
    kv_in = rng.standard_normal((B, HEAD_DIM)).astype(np.float32)
    kv_w = (rng.standard_normal((HEAD_DIM,)) * 0.2 + 1.0).astype(np.float32)
    kv_in.tofile(out_dir / "g2_kvin.bin")
    kv_w.tofile(out_dir / "g2_kvw.bin")
    pos0_g2 = 510
    ring_cap = 512
    ring_ref = np.zeros((ring_cap, HEAD_DIM), dtype=np.float32)
    flat_ref = np.zeros((B, HEAD_DIM), dtype=np.float32)
    for b in range(B):
        v = rms_norm(kv_in[b], kv_w)
        v = apply_tail64_rope(v, pos0_g2 + b, freqs, inverse=False)
        vb = bf16_u16_to_f32(f32_to_bf16_u16(v))
        flat_ref[b] = vb
        ring_ref[(pos0_g2 + b) % ring_cap] = vb
    flat_ref.tofile(out_dir / "g2_ref_flat.bin")
    ring_ref.tofile(out_dir / "g2_ref_ring.bin")

    # 4. Glue mode 3: DSpark Router Top-3 (E=128, topk=3, B=5)
    r_logits = rng.standard_normal((B, DSPARK_E)).astype(np.float32) * 1.5
    r_bias = rng.standard_normal((DSPARK_E,)).astype(np.float32) * 0.3
    r_logits.tofile(out_dir / "g3_logits.bin")
    r_bias.tofile(out_dir / "g3_bias.bin")
    # Exact sqrt(softplus(z)) matching DeepSeek-V4.1 / Sushi router
    z64 = r_logits.astype(np.float64)
    sp = np.where(z64 > 0.0, z64 + np.log1p(np.exp(-z64)), np.log1p(np.exp(z64)))
    sig = np.sqrt(sp)
    sel = sig + r_bias.astype(np.float64)[None, :]
    ref_ids = np.zeros((B, DSPARK_TOPK), dtype=np.uint32)
    ref_w = np.zeros((B, DSPARK_TOPK), dtype=np.float32)
    for b in range(B):
        order = np.argsort(-sel[b], kind="stable")[:DSPARK_TOPK]
        ref_ids[b] = order.astype(np.uint32)
        ws = sig[b, order]
        ref_w[b] = (ws / np.sum(ws) * ROUTE_SCALE).astype(np.float32)
    ref_ids.tofile(out_dir / "g3_ref_ids.bin")
    ref_w.tofile(out_dir / "g3_ref_w.bin")

    # 5. DSpark Bidirectional Attention (pos0=140, floor_pos=20, window=128, ring_cap=512, B=5)
    pos0_a = 140
    floor_a = 20
    win_a = 128
    Q = rng.standard_normal((B, N_HEADS, HEAD_DIM)).astype(np.float32) * 0.35
    win_ring_f = rng.standard_normal((ring_cap, HEAD_DIM)).astype(np.float32) * 0.35
    blk_kv_f = rng.standard_normal((B, HEAD_DIM)).astype(np.float32) * 0.35
    win_ring_b = f32_to_bf16_u16(win_ring_f)
    blk_kv_b = f32_to_bf16_u16(blk_kv_f)
    sinks = rng.standard_normal((N_HEADS,)).astype(np.float32) * 0.5
    Q.tofile(out_dir / "attn_q.bin")
    win_ring_b.tofile(out_dir / "attn_win_ring.bin")
    blk_kv_b.tofile(out_dir / "attn_blk_kv.bin")
    sinks.tofile(out_dir / "attn_sinks.bin")

    win_ring_q = bf16_u16_to_f32(win_ring_b).astype(np.float64)
    blk_kv_q = bf16_u16_to_f32(blk_kv_b).astype(np.float64)
    lo = min(pos0_a, max(floor_a, max(0, pos0_a - win_a)))
    keys = np.concatenate(
        [win_ring_q[(lo + t) % ring_cap][None, :] for t in range(pos0_a - lo)]
        + [blk_kv_q],
        axis=0,
    )  # [nw + B, 512]
    attn_ref = np.zeros((B, N_HEADS, HEAD_DIM), dtype=np.float32)
    for b in range(B):
        for h in range(N_HEADS):
            q = Q[b, h].astype(np.float64)
            scores = (keys @ q) * ATTN_SCALE
            mx = max(float(np.max(scores)), float(sinks[h]))
            ex = np.exp(scores - mx)
            den = float(np.sum(ex)) + float(np.exp(float(sinks[h]) - mx))
            o = ((ex / den) @ keys).astype(np.float32)
            o = apply_tail64_rope(o, pos0_a + b, freqs, inverse=True)
            attn_ref[b, h] = o
    attn_ref.tofile(out_dir / "attn_ref_flat.bin")
    # Grouped layout [8, B, 4096]
    attn_grp = attn_ref.reshape(B, O_GROUPS, 8 * HEAD_DIM).transpose(1, 0, 2).copy()
    attn_grp.tofile(out_dir / "attn_ref_grp.bin")

    # 6. Markov 5-step GPU-chained bias + confidence + argmax (V=129280)
    # Use small-rank random weights + clear winning tokens so argmax is unambiguous
    mk_logits = rng.standard_normal((B, VOCAB)).astype(np.float32) * 0.5
    mk_emb_b = f32_to_bf16_u16(rng.standard_normal((VOCAB, MARKOV_RANK)).astype(np.float32) * 0.15)
    mk_head_b = f32_to_bf16_u16(rng.standard_normal((VOCAB, MARKOV_RANK)).astype(np.float32) * 0.15)
    mk_hout = rng.standard_normal((B, HIDDEN)).astype(np.float32) * 0.4
    mk_cw = rng.standard_normal((HIDDEN + MARKOV_RANK,)).astype(np.float32) * 0.1
    # Boost 5 distinct clear winners across vocab chunks
    plant = [1234, 45678, 98765, 129279, 777]
    for k, tok in enumerate(plant):
        mk_logits[k, tok] += 15.0

    mk_logits.tofile(out_dir / "mk_logits.bin")
    mk_emb_b.tofile(out_dir / "mk_embed.bin")
    mk_head_b.tofile(out_dir / "mk_head.bin")
    mk_hout.tofile(out_dir / "mk_hout.bin")
    mk_cw.tofile(out_dir / "mk_cw.bin")

    mk_emb_f = bf16_u16_to_f32(mk_emb_b)
    mk_head_f = bf16_u16_to_f32(mk_head_b)
    prev = 42
    ref_picks = np.zeros((B,), dtype=np.uint32)
    ref_conf = np.zeros((B,), dtype=np.float32)
    for k in range(B):
        me = mk_emb_f[prev].astype(np.float64)
        scores = mk_logits[k].astype(np.float64) + mk_head_f.astype(np.float64) @ me
        pick = int(np.argmax(scores))
        ref_picks[k] = pick
        c_val = float(np.dot(mk_hout[k].astype(np.float64), mk_cw[:HIDDEN].astype(np.float64))
                      + np.dot(me, mk_cw[HIDDEN:].astype(np.float64)))
        ref_conf[k] = np.float32(c_val)
        prev = pick
    ref_picks.tofile(out_dir / "mk_ref_picks.bin")
    ref_conf.tofile(out_dir / "mk_ref_conf.bin")
    print(f"ORACLE_OK: generated DSpark golden vectors in {out_dir} (picks={ref_picks.tolist()})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    generate(pathlib.Path(args.out_dir))
