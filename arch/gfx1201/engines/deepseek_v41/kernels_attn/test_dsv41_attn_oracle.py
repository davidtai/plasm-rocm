#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Exact NumPy oracle mirroring Sushi src/dsv41/dsv41_mla.zig, dsv41_qat.zig,
and sparse_select.zig for DeepSeek-V4.1-Flash attention and indexer kernels.

Modes:
  python3 test_dsv41_attn_oracle.py --dump <dir>   # generate binary inputs + expected outputs
  python3 test_dsv41_attn_oracle.py --check <dir>  # compare GPU outputs against exact oracle
  python3 test_dsv41_attn_oracle.py                # self-check oracle invariants
"""

import argparse
import math
import os
import struct
import sys
import numpy as np

# Architecture constants (from config.json / dsv41_consts.inc)
N_HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
Q_LORA = 1280
O_GROUPS = 8
O_LORA = 1024
GROUP_IN = N_HEADS * HEAD_DIM // O_GROUPS  # 4096
WINDOW = 128
RMS_EPS = np.float32(1e-20)
IDX_HEADS = 32
IDX_HEAD_DIM = 128
IDX_TOPK = 512
CAND_BLOCKS = 2048
CAND_BLOCK_SIZE = 8
ATTN_SCALE = np.float32(1.0 / math.sqrt(HEAD_DIM))
IDX_WSCALE = np.float32(1.0 / math.sqrt(IDX_HEAD_DIM) / math.sqrt(IDX_HEADS))


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 RNE f32 -> bf16 (uint16)."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    return ((u + bias) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Exact bf16 (uint16) -> f32."""
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def inv_freqs(dim: int, orig: int, theta: float, factor: float = 16.0,
              beta_fast: float = 32.0, beta_slow: float = 1.0) -> np.ndarray:
    """Exact mirror of dsv41_qat.zig:invFreqs."""
    half = dim // 2
    base = np.float32(theta)
    out = np.zeros(half, dtype=np.float32)
    for i in range(half):
        e = np.float32(2 * i) / np.float32(dim)
        out[i] = np.float32(1.0) / np.float32(float(base) ** float(e))
    if orig == 0:
        return out
    d = float(dim)

    def corrected(rot: float) -> float:
        return d * math.log(float(orig) / (rot * 2.0 * math.pi)) / (2.0 * math.log(theta))

    low = max(math.floor(corrected(beta_fast)), 0.0)
    high = min(math.ceil(corrected(beta_slow)), d - 1.0)
    span = np.float32(max(high - low, 1e-3))
    fac = np.float32(factor)
    low_f = np.float32(low)
    for i in range(half):
        ramp = float(np.clip((np.float32(i) - low_f) / span, 0.0, 1.0))
        smooth = np.float32(1.0 - ramp)
        f = out[i]
        out[i] = (f / fac) * (np.float32(1.0) - smooth) + f * smooth
    return out


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-20) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    wf = np.asarray(w, dtype=np.float32)
    ms = np.mean(xf * xf, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(ms + np.float32(eps))
    return (xf * inv) * wf


def tail_rope(x: np.ndarray, freqs: np.ndarray, pos: np.ndarray,
              rd: int = ROPE_DIM, inverse: bool = False) -> np.ndarray:
    """Exact mirror of dsv41_qat.zig:rotate on the tail rd channels."""
    out = np.array(x, dtype=np.float32, copy=True)
    D = out.shape[-1]
    head = D - rd
    pos_f = np.asarray(pos, dtype=np.float32)
    if out.ndim == 2:
        ang = pos_f[:, None] * freqs[None, :]
        cs = np.cos(ang).astype(np.float32)
        sn = np.sin(ang).astype(np.float32)
        if inverse:
            sn = -sn
        a = out[:, head::2].copy()
        b = out[:, head + 1::2].copy()
        out[:, head::2] = a * cs - b * sn
        out[:, head + 1::2] = a * sn + b * cs
    elif out.ndim == 3:
        ang = pos_f[:, None, None] * freqs[None, None, :]
        cs = np.cos(ang).astype(np.float32)
        sn = np.sin(ang).astype(np.float32)
        if inverse:
            sn = -sn
        a = out[:, :, head::2].copy()
        b = out[:, :, head + 1::2].copy()
        out[:, :, head::2] = a * cs - b * sn
        out[:, :, head + 1::2] = a * sn + b * cs
    else:
        raise ValueError(f"unsupported ndim {out.ndim}")
    return out


def float_sort_key_nan_high(arr: np.ndarray) -> np.ndarray:
    """Exact mirror of src/metal_keys.zig:floatKey(..., .nan_high)."""
    f = np.asarray(arr, dtype=np.float32)
    is_nan = np.isnan(f)
    canon = np.where(f == 0.0, np.float32(0.0), f)
    u = canon.view(np.uint32)
    neg = (u & np.uint32(0x80000000)) != 0
    k = np.where(neg, ~u, u | np.uint32(0x80000000))
    return np.where(is_nan, np.uint32(0xFFFFFFFF), k)


def topk_ascending_exact(scores: np.ndarray, k: int) -> np.ndarray:
    """Exact mirror of sparse_select.zig:topkIndices (descending score, lower index wins ties,
    output sorted in ascending index order)."""
    n = scores.shape[0]
    if n <= k:
        return np.arange(n, dtype=np.int32)
    keys = float_sort_key_nan_high(scores)
    # Sort by (-key, +idx) using stable lexsort (last key is primary)
    idx = np.arange(n, dtype=np.int64)
    # Invert key so smaller inverted key = larger original key
    inv_keys = (~keys).astype(np.uint64)
    order = np.lexsort((idx, inv_keys))
    picked = np.sort(order[:k]).astype(np.int32)
    return picked


def ref_index_scores(idx_q: np.ndarray, idx_k_bf16: np.ndarray, idx_w: np.ndarray,
                     seen: int, cand_blocks: np.ndarray | None = None) -> np.ndarray:
    """Exact mirror of dsv41_mla.zig:indexScores / indexScoresGather."""
    kf = bf16_u16_to_f32(idx_k_bf16)
    ws = idx_w.astype(np.float32) * IDX_WSCALE
    if cand_blocks is None:
        dots = np.einsum("hd,nd->nh", idx_q[:IDX_HEADS], kf[:seen], optimize=True)
        rel = np.maximum(dots, np.float32(0.0))
        sc = (rel * ws[None, :]).sum(axis=1, dtype=np.float32)
        return sc
    n_cb = cand_blocks.shape[0]
    n_slots = n_cb * CAND_BLOCK_SIZE
    out = np.full(n_slots, -np.inf, dtype=np.float32)
    for cb in range(n_cb):
        b = int(cand_blocks[cb])
        if b < 0:
            continue
        for j in range(CAND_BLOCK_SIZE):
            gid = b * CAND_BLOCK_SIZE + j
            if gid < seen:
                dots = idx_q @ kf[gid]
                out[cb * CAND_BLOCK_SIZE + j] = np.float32(np.sum(np.maximum(dots, 0.0) * ws))
    return out


def ref_block_max_pin(scores: np.ndarray, seen: int, bs: int = CAND_BLOCK_SIZE) -> np.ndarray:
    """Exact mirror of dsv41_kernels.zig:BLOCK_MAX_PIN_SOURCE."""
    n_blocks = (seen + bs - 1) // bs
    last = (seen - 1) // bs if seen > 0 else -1
    out = np.full(n_blocks, -np.inf, dtype=np.float32)
    for b in range(n_blocks):
        if b == last:
            out[b] = np.float32(np.inf)
        else:
            j0 = b * bs
            j1 = min(seen, j0 + bs)
            out[b] = np.max(scores[j0:j1])
    return out


def ref_csa_attn(Q: np.ndarray, win_ring_bf16: np.ndarray, comp_kv_bf16: np.ndarray | None,
                 topk: np.ndarray | None, sinks: np.ndarray, freqs: np.ndarray,
                 pos0: int, window: int = WINDOW, ring_cap: int = WINDOW,
                 ratio: int = 0, floor_pos: int = 0, out_grouped: bool = False) -> np.ndarray:
    """Exact mirror of dsv41_mla.zig:attnCore + inverse tail-RoPE + optional grouped layout."""
    n_tok = Q.shape[0]
    win_f = bf16_u16_to_f32(win_ring_bf16)
    comp_f = bf16_u16_to_f32(comp_kv_bf16) if comp_kv_bf16 is not None else None
    n_comp = comp_f.shape[0] if comp_f is not None else 0
    out_heads = np.zeros((n_tok, N_HEADS, HEAD_DIM), dtype=np.float32)

    for i in range(n_tok):
        pos = pos0 + i
        lo = max(floor_pos, pos - window + 1 if pos >= window - 1 else 0)
        nw = pos - lo + 1
        w_slots = [(lo + t) % ring_cap for t in range(nw)]
        keys_list = [win_f[w_slots]]  # [nw, 512]
        if ratio > 0 and comp_f is not None and topk is not None and topk.shape[1] > 0:
            ki = min(topk.shape[1], (pos + 1) // ratio)
            valid_c = [int(c) for c in topk[i, :ki] if 0 <= int(c) < n_comp]
            if valid_c:
                keys_list.append(comp_f[valid_c])
        all_kv = np.concatenate(keys_list, axis=0)  # [M, 512]
        # logits: [64, M]
        logits = (Q[i] @ all_kv.T) * ATTN_SCALE
        # Include per-head sink in softmax denominator only
        mx = np.maximum(np.max(logits, axis=1, keepdims=True), sinks[:, None])
        p = np.exp(logits - mx).astype(np.float32)
        denom = np.sum(p, axis=1, keepdims=True, dtype=np.float32) + np.exp(sinks[:, None] - mx).astype(np.float32)
        o = (p @ all_kv) / denom
        out_heads[i] = o

    pos_arr = np.arange(pos0, pos0 + n_tok, dtype=np.int32)
    out_heads = tail_rope(out_heads, freqs, pos_arr, rd=ROPE_DIM, inverse=True)
    if not out_grouped:
        return out_heads
    # [n_tok, 64, 512] -> [8, n_tok, 4096]
    return out_heads.reshape(n_tok, O_GROUPS, GROUP_IN).transpose(1, 0, 2).copy()


def write_bin(path: str, arr: np.ndarray) -> None:
    arr.tofile(path)


def read_bin(path: str, dtype, shape) -> np.ndarray:
    return np.fromfile(path, dtype=dtype).reshape(shape)


def generate_suite(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(20261225)

    freqs_plain = inv_freqs(ROPE_DIM, 0, 10000.0)
    freqs_yarn = inv_freqs(ROPE_DIM, 65536, 160000.0, 16.0, 32.0, 1.0)
    write_bin(f"{out_dir}/freqs_plain.bin", freqs_plain)
    write_bin(f"{out_dir}/freqs_yarn.bin", freqs_yarn)

    # ---- Test 1: q_lora RMSNorm (n_tok=4, D=1280) ----
    qr_in = rng.standard_normal((4, Q_LORA)).astype(np.float32) * 0.5
    q_norm = (rng.standard_normal(Q_LORA) * 0.2 + 1.0).astype(np.float32)
    qr_ref = rms_norm(qr_in, q_norm, float(RMS_EPS))
    write_bin(f"{out_dir}/t1_qr_in.bin", qr_in)
    write_bin(f"{out_dir}/t1_q_norm.bin", q_norm)
    write_bin(f"{out_dir}/t1_qr_ref.bin", qr_ref)

    # ---- Test 2: L0 Window-Only (ratio=0, plain RoPE) at pos=16 and pos=200 ----
    for tag, pos in [("t2a_pos16", 16), ("t2b_pos200", 200)]:
        q_in = rng.standard_normal((1, N_HEADS, HEAD_DIM)).astype(np.float32) * 0.25
        kv_in = rng.standard_normal((1, HEAD_DIM)).astype(np.float32) * 0.5
        kv_norm = (rng.standard_normal(HEAD_DIM) * 0.2 + 1.0).astype(np.float32)
        sinks = (rng.standard_normal(N_HEADS) * 0.5).astype(np.float32)
        ring = f32_to_bf16_u16(rng.standard_normal((WINDOW, HEAD_DIM)).astype(np.float32) * 0.25)

        q_ref = tail_rope(q_in, freqs_plain, np.array([pos]), rd=ROPE_DIM, inverse=False)
        kv_row = tail_rope(rms_norm(kv_in, kv_norm, float(RMS_EPS)), freqs_plain, np.array([pos]), rd=ROPE_DIM, inverse=False)
        ring_after = ring.copy()
        ring_after[pos % WINDOW] = f32_to_bf16_u16(kv_row[0])
        attn_ref = ref_csa_attn(q_ref, ring_after, None, None, sinks, freqs_plain, pos, WINDOW, WINDOW, 0)

        write_bin(f"{out_dir}/{tag}_q_in.bin", q_in)
        write_bin(f"{out_dir}/{tag}_kv_in.bin", kv_in)
        write_bin(f"{out_dir}/{tag}_kv_norm.bin", kv_norm)
        write_bin(f"{out_dir}/{tag}_sinks.bin", sinks)
        write_bin(f"{out_dir}/{tag}_ring_init.bin", ring)
        write_bin(f"{out_dir}/{tag}_q_ref.bin", q_ref)
        write_bin(f"{out_dir}/{tag}_ring_ref.bin", ring_after)
        write_bin(f"{out_dir}/{tag}_attn_ref.bin", attn_ref)

    # ---- Test 3: L2 Compress=2 KV + Index Source (pos=16, pos=200, pos=2048) ----
    # Note: pos=2047 (odd) completes group 1023 -> 1024 compressed rows; pos=2048 (even) saves pend and sees 1024.
    # We test pos=2047 (odd, exercises ratio=2 pooling + latent + comp_kv + idx_k + top-512 over 1024 keys + attn)
    # and pos=200 (even, exercises pend save + top-100 direct emission + attn) and pos=17 (short odd, 9 comp rows).
    for tag, pos in [("t3a_pos17", 17), ("t3b_pos200", 200), ("t3c_pos2047", 2047)]:
        seen = (pos + 1) // 2
        q_in = rng.standard_normal((1, N_HEADS, HEAD_DIM)).astype(np.float32) * 0.25
        kv_in = rng.standard_normal((1, HEAD_DIM)).astype(np.float32) * 0.5
        kv_norm = (rng.standard_normal(HEAD_DIM) * 0.2 + 1.0).astype(np.float32)
        comp_kv_in = rng.standard_normal((1, HEAD_DIM)).astype(np.float32) * 0.5
        comp_gate_in = rng.standard_normal((1, HEAD_DIM)).astype(np.float32) * 1.0
        comp_norm = (rng.standard_normal(HEAD_DIM) * 0.2 + 1.0).astype(np.float32)
        pend_kv = rng.standard_normal(HEAD_DIM).astype(np.float32) * 0.5
        pend_gate = rng.standard_normal(HEAD_DIM).astype(np.float32) * 1.0
        idx_q_in = rng.standard_normal((1, IDX_HEADS, IDX_HEAD_DIM)).astype(np.float32) * 0.3
        idx_k_in = rng.standard_normal((1, IDX_HEAD_DIM)).astype(np.float32) * 0.3
        idx_k_norm = (rng.standard_normal(IDX_HEAD_DIM) * 0.2 + 1.0).astype(np.float32)
        idx_w = (rng.standard_normal(IDX_HEADS) * 0.5 + 0.5).astype(np.float32)
        sinks = (rng.standard_normal(N_HEADS) * 0.5).astype(np.float32)
        ring = f32_to_bf16_u16(rng.standard_normal((WINDOW, HEAD_DIM)).astype(np.float32) * 0.25)
        comp_cache = f32_to_bf16_u16(rng.standard_normal((seen, HEAD_DIM)).astype(np.float32) * 0.25)
        idx_k_cache = f32_to_bf16_u16(rng.standard_normal((seen, IDX_HEAD_DIM)).astype(np.float32) * 0.25)

        q_ref = tail_rope(q_in, freqs_yarn, np.array([pos]), rd=ROPE_DIM, inverse=False)
        kv_row = tail_rope(rms_norm(kv_in, kv_norm, float(RMS_EPS)), freqs_yarn, np.array([pos]), rd=ROPE_DIM, inverse=False)
        ring_after = ring.copy()
        ring_after[pos % WINDOW] = f32_to_bf16_u16(kv_row[0])

        comp_after = comp_cache.copy()
        idx_k_after = idx_k_cache.copy()
        latent_ref = np.zeros((1, HEAD_DIM), dtype=np.float32)
        if pos % 2 == 1:
            g = pos // 2
            m = np.maximum(pend_gate, comp_gate_in[0])
            e0 = np.exp(pend_gate - m)
            e1 = np.exp(comp_gate_in[0] - m)
            pooled = (pend_kv * e0 + comp_kv_in[0] * e1) / (e0 + e1)
            latent_ref[0] = rms_norm(pooled[None, :], comp_norm, float(RMS_EPS))[0]
            comp_rot = tail_rope(latent_ref, freqs_yarn, np.array([g * 2]), rd=ROPE_DIM, inverse=False)
            comp_after[g] = f32_to_bf16_u16(comp_rot[0])
            ik_rot = tail_rope(rms_norm(idx_k_in, idx_k_norm, float(RMS_EPS)), freqs_yarn, np.array([g * 2]), rd=ROPE_DIM, inverse=False)
            idx_k_after[g] = f32_to_bf16_u16(ik_rot[0])

        idx_q_ref = tail_rope(idx_q_in, freqs_yarn, np.array([pos]), rd=ROPE_DIM, inverse=False)
        scores_ref = ref_index_scores(idx_q_ref[0], idx_k_after, idx_w, seen)
        picked = topk_ascending_exact(scores_ref, IDX_TOPK)
        topk_ref = np.full((1, IDX_TOPK), -1, dtype=np.int32)
        topk_ref[0, :len(picked)] = picked
        attn_ref = ref_csa_attn(q_ref, ring_after, comp_after, topk_ref, sinks, freqs_yarn, pos, WINDOW, WINDOW, 2)

        for name, arr in [
            ("q_in", q_in), ("kv_in", kv_in), ("kv_norm", kv_norm),
            ("comp_kv_in", comp_kv_in), ("comp_gate_in", comp_gate_in), ("comp_norm", comp_norm),
            ("pend_kv", pend_kv), ("pend_gate", pend_gate),
            ("idx_q_in", idx_q_in), ("idx_k_in", idx_k_in), ("idx_k_norm", idx_k_norm), ("idx_w", idx_w),
            ("sinks", sinks), ("ring_init", ring), ("comp_init", comp_cache), ("idx_k_init", idx_k_cache),
            ("q_ref", q_ref), ("ring_ref", ring_after), ("latent_ref", latent_ref),
            ("comp_ref", comp_after), ("idx_k_ref", idx_k_after), ("idx_q_ref", idx_q_ref),
            ("scores_ref", scores_ref), ("topk_ref", topk_ref), ("attn_ref", attn_ref),
        ]:
            write_bin(f"{out_dir}/{tag}_{name}.bin", arr)

    # ---- Test 4 & 5: L20 (compress=1, candidate+KV+index source) + L24 (candidate gather) at pos=20000 ----
    # Also include L20 at pos=2048 (n_blocks=257 <= 2048)
    for tag, pos in [("t4a_l20_pos2048", 2048), ("t4b_l20_pos20000", 20000)]:
        seen = pos + 1
        n_blocks = (seen + CAND_BLOCK_SIZE - 1) // CAND_BLOCK_SIZE
        q_in = rng.standard_normal((1, N_HEADS, HEAD_DIM)).astype(np.float32) * 0.2
        kv_in = rng.standard_normal((1, HEAD_DIM)).astype(np.float32) * 0.4
        kv_norm = (rng.standard_normal(HEAD_DIM) * 0.2 + 1.0).astype(np.float32)
        comp_kv_in = rng.standard_normal((1, HEAD_DIM)).astype(np.float32) * 0.4
        comp_norm = (rng.standard_normal(HEAD_DIM) * 0.2 + 1.0).astype(np.float32)
        idx_q_in = rng.standard_normal((1, IDX_HEADS, IDX_HEAD_DIM)).astype(np.float32) * 0.3
        idx_k_in = rng.standard_normal((1, IDX_HEAD_DIM)).astype(np.float32) * 0.3
        idx_k_norm = (rng.standard_normal(IDX_HEAD_DIM) * 0.2 + 1.0).astype(np.float32)
        idx_w = (rng.standard_normal(IDX_HEADS) * 0.5 + 0.5).astype(np.float32)
        sinks = (rng.standard_normal(N_HEADS) * 0.5).astype(np.float32)
        ring = f32_to_bf16_u16(rng.standard_normal((WINDOW, HEAD_DIM)).astype(np.float32) * 0.2)
        comp_cache = f32_to_bf16_u16(rng.standard_normal((seen, HEAD_DIM)).astype(np.float32) * 0.2)
        idx_k_cache = f32_to_bf16_u16(rng.standard_normal((seen, IDX_HEAD_DIM)).astype(np.float32) * 0.2)

        q_ref = tail_rope(q_in, freqs_yarn, np.array([pos]), rd=ROPE_DIM, inverse=False)
        kv_row = tail_rope(rms_norm(kv_in, kv_norm, float(RMS_EPS)), freqs_yarn, np.array([pos]), rd=ROPE_DIM, inverse=False)
        ring_after = ring.copy()
        ring_after[pos % WINDOW] = f32_to_bf16_u16(kv_row[0])

        latent_ref = rms_norm(comp_kv_in, comp_norm, float(RMS_EPS))
        comp_rot = tail_rope(latent_ref, freqs_yarn, np.array([pos]), rd=ROPE_DIM, inverse=False)
        comp_after = comp_cache.copy()
        comp_after[pos] = f32_to_bf16_u16(comp_rot[0])

        ik_rot = tail_rope(rms_norm(idx_k_in, idx_k_norm, float(RMS_EPS)), freqs_yarn, np.array([pos]), rd=ROPE_DIM, inverse=False)
        idx_k_after = idx_k_cache.copy()
        idx_k_after[pos] = f32_to_bf16_u16(ik_rot[0])

        idx_q_ref = tail_rope(idx_q_in, freqs_yarn, np.array([pos]), rd=ROPE_DIM, inverse=False)
        scores_ref = ref_index_scores(idx_q_ref[0], idx_k_after, idx_w, seen)
        bmax_ref = ref_block_max_pin(scores_ref, seen, CAND_BLOCK_SIZE)
        cand_picked = topk_ascending_exact(bmax_ref, CAND_BLOCKS)
        cand_ref = np.full(CAND_BLOCKS, -1, dtype=np.int32)
        cand_ref[:len(cand_picked)] = cand_picked
        for ci_idx in range(len(cand_picked)):
            if not np.isfinite(bmax_ref[cand_picked[ci_idx]]) and bmax_ref[cand_picked[ci_idx]] < 0:
                cand_ref[ci_idx] = -1

        topk_ref = topk_ascending_exact(scores_ref, IDX_TOPK)[None, :]
        attn_ref = ref_csa_attn(q_ref, ring_after, comp_after, topk_ref, sinks, freqs_yarn, pos, WINDOW, WINDOW, 1)

        for name, arr in [
            ("q_in", q_in), ("kv_in", kv_in), ("kv_norm", kv_norm),
            ("comp_kv_in", comp_kv_in), ("comp_norm", comp_norm),
            ("idx_q_in", idx_q_in), ("idx_k_in", idx_k_in), ("idx_k_norm", idx_k_norm), ("idx_w", idx_w),
            ("sinks", sinks), ("ring_init", ring), ("comp_init", comp_cache), ("idx_k_init", idx_k_cache),
            ("q_ref", q_ref), ("ring_ref", ring_after), ("latent_ref", latent_ref),
            ("comp_ref", comp_after), ("idx_k_ref", idx_k_after), ("idx_q_ref", idx_q_ref),
            ("scores_ref", scores_ref), ("bmax_ref", bmax_ref), ("cand_ref", cand_ref),
            ("topk_ref", topk_ref), ("attn_ref", attn_ref),
        ]:
            write_bin(f"{out_dir}/{tag}_{name}.bin", arr)

        # Test 5 (L24 using L20's candidate blocks at pos=20000)
        if pos == 20000:
            l24_q_in = rng.standard_normal((1, N_HEADS, HEAD_DIM)).astype(np.float32) * 0.2
            l24_idx_q_in = rng.standard_normal((1, IDX_HEADS, IDX_HEAD_DIM)).astype(np.float32) * 0.3
            l24_idx_w = (rng.standard_normal(IDX_HEADS) * 0.5 + 0.5).astype(np.float32)
            l24_sinks = (rng.standard_normal(N_HEADS) * 0.5).astype(np.float32)
            l24_ring = f32_to_bf16_u16(rng.standard_normal((WINDOW, HEAD_DIM)).astype(np.float32) * 0.2)

            l24_q_ref = tail_rope(l24_q_in, freqs_yarn, np.array([pos]), rd=ROPE_DIM, inverse=False)
            l24_iq_ref = tail_rope(l24_idx_q_in, freqs_yarn, np.array([pos]), rd=ROPE_DIM, inverse=False)
            l24_gscores = ref_index_scores(l24_iq_ref[0], idx_k_after, l24_idx_w, seen, cand_blocks=cand_ref)
            l24_local = topk_ascending_exact(l24_gscores, IDX_TOPK)
            l24_topk = np.full((1, IDX_TOPK), -1, dtype=np.int32)
            for si, slot in enumerate(l24_local):
                b = int(cand_ref[slot // CAND_BLOCK_SIZE])
                gid = b * CAND_BLOCK_SIZE + (slot % CAND_BLOCK_SIZE)
                if b >= 0 and gid < seen and l24_gscores[slot] != -np.inf:
                    l24_topk[0, si] = gid
            l24_attn = ref_csa_attn(l24_q_ref, l24_ring, comp_after, l24_topk, l24_sinks, freqs_yarn, pos, WINDOW, WINDOW, 1)

            for name, arr in [
                ("q_in", l24_q_in), ("idx_q_in", l24_idx_q_in), ("idx_w", l24_idx_w),
                ("sinks", l24_sinks), ("ring", l24_ring),
                ("q_ref", l24_q_ref), ("idx_q_ref", l24_iq_ref),
                ("gscores_ref", l24_gscores), ("topk_ref", l24_topk), ("attn_ref", l24_attn),
            ]:
                write_bin(f"{out_dir}/t5_l24_{name}.bin", arr)

    # ---- Test 6: Exact tie-breaking torture test (N=4096, K=512) ----
    tie_scores = np.full(4096, -1.5, dtype=np.float32)
    tie_scores[100:350] = 3.25      # 250 items strictly above threshold
    tie_scores[500:1200] = 1.0      # 700 tied items straddling K=512 (picks first 262: 500..761)
    tie_scores[2000:2100] = -0.0    # signed zero test
    tie_scores[2100:2200] = +0.0
    tie_scores[3000:3010] = -np.inf
    tie_ref = topk_ascending_exact(tie_scores, IDX_TOPK)
    write_bin(f"{out_dir}/t6_tie_scores.bin", tie_scores)
    write_bin(f"{out_dir}/t6_tie_ref.bin", tie_ref)

    # ---- Test 7: Multi-token prefill (n_tok=4, pos0=2046, compress=2) + Grouped o_lora ----
    n_tok = 4
    pos0 = 2046
    seen_end = (pos0 + n_tok) // 2  # 1025
    q_in = rng.standard_normal((n_tok, N_HEADS, HEAD_DIM)).astype(np.float32) * 0.2
    kv_in = rng.standard_normal((n_tok, HEAD_DIM)).astype(np.float32) * 0.4
    kv_norm = (rng.standard_normal(HEAD_DIM) * 0.2 + 1.0).astype(np.float32)
    comp_kv_in = rng.standard_normal((n_tok, HEAD_DIM)).astype(np.float32) * 0.4
    comp_gate_in = rng.standard_normal((n_tok, HEAD_DIM)).astype(np.float32) * 0.8
    comp_norm = (rng.standard_normal(HEAD_DIM) * 0.2 + 1.0).astype(np.float32)
    pend_kv = np.zeros(HEAD_DIM, dtype=np.float32)
    pend_gate = np.zeros(HEAD_DIM, dtype=np.float32)
    sinks = (rng.standard_normal(N_HEADS) * 0.5).astype(np.float32)
    ring = f32_to_bf16_u16(rng.standard_normal((WINDOW, HEAD_DIM)).astype(np.float32) * 0.2)
    comp_cache = f32_to_bf16_u16(rng.standard_normal((seen_end, HEAD_DIM)).astype(np.float32) * 0.2)

    pos_arr = np.arange(pos0, pos0 + n_tok, dtype=np.int32)
    q_ref = tail_rope(q_in, freqs_yarn, pos_arr, rd=ROPE_DIM, inverse=False)
    kv_rows = tail_rope(rms_norm(kv_in, kv_norm, float(RMS_EPS)), freqs_yarn, pos_arr, rd=ROPE_DIM, inverse=False)
    ring_after = ring.copy()
    for t in range(n_tok):
        ring_after[(pos0 + t) % WINDOW] = f32_to_bf16_u16(kv_rows[t])

    comp_after = comp_cache.copy()
    latents_ref = np.zeros((2, HEAD_DIM), dtype=np.float32)
    em = 0
    pk = pend_kv.copy()
    pg = pend_gate.copy()
    for t in range(n_tok):
        p = pos0 + t
        if p % 2 == 0:
            pk = comp_kv_in[t].copy()
            pg = comp_gate_in[t].copy()
        else:
            g = p // 2
            m = np.maximum(pg, comp_gate_in[t])
            e0 = np.exp(pg - m)
            e1 = np.exp(comp_gate_in[t] - m)
            pooled = (pk * e0 + comp_kv_in[t] * e1) / (e0 + e1)
            latents_ref[em] = rms_norm(pooled[None, :], comp_norm, float(RMS_EPS))[0]
            crot = tail_rope(latents_ref[em:em + 1], freqs_yarn, np.array([g * 2]), rd=ROPE_DIM, inverse=False)
            comp_after[g] = f32_to_bf16_u16(crot[0])
            em += 1

    # Random valid topk for each of 4 tokens
    topk_b = np.zeros((n_tok, IDX_TOPK), dtype=np.int32)
    for t in range(n_tok):
        st_seen = (pos0 + t + 1) // 2
        topk_b[t] = np.sort(rng.choice(st_seen, size=IDX_TOPK, replace=False)).astype(np.int32)

    attn_flat = ref_csa_attn(q_ref, ring_after, comp_after, topk_b, sinks, freqs_yarn, pos0, WINDOW, WINDOW, 2, 0, False)
    attn_grp = ref_csa_attn(q_ref, ring_after, comp_after, topk_b, sinks, freqs_yarn, pos0, WINDOW, WINDOW, 2, 0, True)

    # Grouped o_lora: W_oa [8, 1024, 4096], verify Mode 0 repack, Mode 1 interleave, Mode 2 dense contraction
    w_oa = (rng.standard_normal((O_GROUPS, O_LORA, GROUP_IN)) * 0.02).astype(np.float32)
    olora_grp_out = np.einsum("gtK,gRK->gtR", attn_grp, w_oa, optimize=True).astype(np.float32)  # [8, 4, 1024]
    olora_flat_ref = olora_grp_out.transpose(1, 0, 2).reshape(n_tok, O_GROUPS * O_LORA).copy()

    for name, arr in [
        ("q_in", q_in), ("kv_in", kv_in), ("kv_norm", kv_norm),
        ("comp_kv_in", comp_kv_in), ("comp_gate_in", comp_gate_in), ("comp_norm", comp_norm),
        ("sinks", sinks), ("ring_init", ring), ("comp_init", comp_cache), ("topk", topk_b),
        ("q_ref", q_ref), ("ring_ref", ring_after), ("latents_ref", latents_ref), ("comp_ref", comp_after),
        ("attn_flat_ref", attn_flat), ("attn_grp_ref", attn_grp),
        ("w_oa", w_oa), ("olora_grp_in", olora_grp_out), ("olora_flat_ref", olora_flat_ref),
    ]:
        write_bin(f"{out_dir}/t7_{name}.bin", arr)

    print(f"ORACLE_DUMP_OK: generated all 7 test cases in {out_dir}")


def check_f32(name: str, got_path: str, ref_path: str, tol: float) -> float:
    got = np.fromfile(got_path, dtype=np.float32)
    ref = np.fromfile(ref_path, dtype=np.float32)
    assert got.shape == ref.shape, f"{name}: shape mismatch {got.shape} vs {ref.shape}"
    # Handle matching +inf/-inf identically
    both_inf = np.isinf(got) & np.isinf(ref) & (np.sign(got) == np.sign(ref))
    with np.errstate(invalid="ignore"):
        diff = np.where(both_inf, 0.0, np.abs(got - ref))
    max_err = float(np.max(diff))
    if np.isnan(max_err) or max_err > tol:
        idx = int(np.argmax(np.nan_to_num(diff, nan=1e9)))
        raise AssertionError(f"FAIL {name}: max_err={max_err:.3e} > tol={tol:.1e} at idx={idx} (got={got[idx]}, ref={ref[idx]})")
    print(f"  PASS {name:30s} max_abs={max_err:.3e} (tol={tol:.1e})")
    return max_err


def check_bf16(name: str, got_path: str, ref_path: str, tol: float = 1e-2) -> float:
    got = bf16_u16_to_f32(np.fromfile(got_path, dtype=np.uint16))
    ref = bf16_u16_to_f32(np.fromfile(ref_path, dtype=np.uint16))
    assert got.shape == ref.shape, f"{name}: shape mismatch"
    max_err = float(np.max(np.abs(got - ref)))
    if np.isnan(max_err) or max_err > tol:
        idx = int(np.argmax(np.abs(got - ref)))
        raise AssertionError(f"FAIL {name}: max_err={max_err:.3e} > tol={tol:.1e} at idx={idx} (got={got[idx]}, ref={ref[idx]})")
    print(f"  PASS {name:30s} max_abs={max_err:.3e} (bf16)")
    return max_err


def check_i32_exact(name: str, got_path: str, ref_path: str) -> None:
    got = np.fromfile(got_path, dtype=np.int32)
    ref = np.fromfile(ref_path, dtype=np.int32)
    assert got.shape == ref.shape, f"{name}: shape mismatch {got.shape} vs {ref.shape}"
    mism = np.nonzero(got != ref)[0]
    if len(mism) > 0:
        i = int(mism[0])
        raise AssertionError(f"FAIL {name}: {len(mism)}/{len(ref)} mismatches; first at [{i}] got={got[i]} ref={ref[i]}")
    print(f"  PASS {name:30s} BIT-EXACT ({len(ref)} indices)")


def verify_suite(d: str) -> None:
    print(f"Checking GPU outputs in {d} against exact dsv41_mla.zig NumPy oracle:")
    check_f32("T1 q_lora RMSNorm", f"{d}/t1_qr_gpu.bin", f"{d}/t1_qr_ref.bin", 1e-5)

    for tag in ["t2a_pos16", "t2b_pos200"]:
        check_f32(f"{tag} Q tail-RoPE", f"{d}/{tag}_q_gpu.bin", f"{d}/{tag}_q_ref.bin", 1e-5)
        check_bf16(f"{tag} win_ring bf16", f"{d}/{tag}_ring_gpu.bin", f"{d}/{tag}_ring_ref.bin", 2e-2)
        check_f32(f"{tag} CSA attn L0", f"{d}/{tag}_attn_gpu.bin", f"{d}/{tag}_attn_ref.bin", 1e-4)

    for tag in ["t3a_pos17", "t3b_pos200", "t3c_pos2047"]:
        check_f32(f"{tag} Q tail-RoPE", f"{d}/{tag}_q_gpu.bin", f"{d}/{tag}_q_ref.bin", 1e-5)
        check_bf16(f"{tag} win_ring bf16", f"{d}/{tag}_ring_gpu.bin", f"{d}/{tag}_ring_ref.bin", 2e-2)
        if tag != "t3b_pos200":
            check_f32(f"{tag} comp latent", f"{d}/{tag}_latent_gpu.bin", f"{d}/{tag}_latent_ref.bin", 2e-5)
            check_bf16(f"{tag} comp_kv bf16", f"{d}/{tag}_comp_gpu.bin", f"{d}/{tag}_comp_ref.bin", 2e-2)
            check_bf16(f"{tag} idx_k bf16", f"{d}/{tag}_idx_k_gpu.bin", f"{d}/{tag}_idx_k_ref.bin", 2e-2)
        check_f32(f"{tag} idx_q tail-RoPE", f"{d}/{tag}_idx_q_gpu.bin", f"{d}/{tag}_idx_q_ref.bin", 1e-5)
        check_f32(f"{tag} idx scores", f"{d}/{tag}_scores_gpu.bin", f"{d}/{tag}_scores_ref.bin", 2e-4)
        check_i32_exact(f"{tag} top-512 idx", f"{d}/{tag}_topk_gpu.bin", f"{d}/{tag}_topk_ref.bin")
        check_f32(f"{tag} CSA attn L2", f"{d}/{tag}_attn_gpu.bin", f"{d}/{tag}_attn_ref.bin", 2e-4)

    for tag in ["t4a_l20_pos2048", "t4b_l20_pos20000"]:
        check_f32(f"{tag} comp latent", f"{d}/{tag}_latent_gpu.bin", f"{d}/{tag}_latent_ref.bin", 2e-5)
        check_bf16(f"{tag} comp_kv bf16", f"{d}/{tag}_comp_gpu.bin", f"{d}/{tag}_comp_ref.bin", 2e-2)
        check_bf16(f"{tag} idx_k bf16", f"{d}/{tag}_idx_k_gpu.bin", f"{d}/{tag}_idx_k_ref.bin", 2e-2)
        check_f32(f"{tag} idx scores", f"{d}/{tag}_scores_gpu.bin", f"{d}/{tag}_scores_ref.bin", 2e-4)
        check_f32(f"{tag} L20 block_max", f"{d}/{tag}_bmax_gpu.bin", f"{d}/{tag}_bmax_ref.bin", 2e-4)
        check_i32_exact(f"{tag} L20 cand-2048", f"{d}/{tag}_cand_gpu.bin", f"{d}/{tag}_cand_ref.bin")
        check_i32_exact(f"{tag} L20 top-512", f"{d}/{tag}_topk_gpu.bin", f"{d}/{tag}_topk_ref.bin")
        check_f32(f"{tag} CSA attn L20", f"{d}/{tag}_attn_gpu.bin", f"{d}/{tag}_attn_ref.bin", 2e-4)

    check_f32("T5 L24 gather scores", f"{d}/t5_l24_gscores_gpu.bin", f"{d}/t5_l24_gscores_ref.bin", 2e-4)
    check_i32_exact("T5 L24 top-512 remap", f"{d}/t5_l24_topk_gpu.bin", f"{d}/t5_l24_topk_ref.bin")
    check_f32("T5 L24 CSA attn", f"{d}/t5_l24_attn_gpu.bin", f"{d}/t5_l24_attn_ref.bin", 2e-4)

    check_i32_exact("T6 exact tie-break", f"{d}/t6_tie_gpu.bin", f"{d}/t6_tie_ref.bin")

    check_f32("T7 prefill Q tail-RoPE", f"{d}/t7_q_gpu.bin", f"{d}/t7_q_ref.bin", 1e-5)
    check_f32("T7 prefill latents", f"{d}/t7_latents_gpu.bin", f"{d}/t7_latents_ref.bin", 2e-5)
    check_f32("T7 prefill CSA flat", f"{d}/t7_attn_flat_gpu.bin", f"{d}/t7_attn_flat_ref.bin", 2e-4)
    check_f32("T7 prefill CSA grouped", f"{d}/t7_attn_grp_gpu.bin", f"{d}/t7_attn_grp_ref.bin", 2e-4)
    check_f32("T7 olora m0 vs grp GPU", f"{d}/t7_olora_m0_gpu.bin", f"{d}/t7_attn_grp_gpu.bin", 0.0)
    check_f32("T7 olora m0 vs ref", f"{d}/t7_olora_m0_gpu.bin", f"{d}/t7_attn_grp_ref.bin", 2e-4)
    check_f32("T7 olora m1 interleave", f"{d}/t7_olora_m1_gpu.bin", f"{d}/t7_olora_flat_ref.bin", 0.0)
    check_f32("T7 olora m2 dense wo_a", f"{d}/t7_olora_m2_gpu.bin", f"{d}/t7_olora_flat_ref.bin", 2e-4)
    print("ORACLE_CHECK_ALL_PASS: all 7 suites verified against dsv41_mla.zig!")


def self_check() -> None:
    fp = inv_freqs(ROPE_DIM, 0, 10000.0)
    fy = inv_freqs(ROPE_DIM, 65536, 160000.0, 16.0, 32.0, 1.0)
    assert fp[0] == 1.0 and fy[0] == 1.0
    assert fy[-1] < fp[-1]
    x = np.random.default_rng(1).standard_normal((3, N_HEADS, HEAD_DIM)).astype(np.float32)
    pos = np.array([0, 17, 20000], dtype=np.int32)
    fwd = tail_rope(x, fy, pos, ROPE_DIM, False)
    bk = tail_rope(fwd, fy, pos, ROPE_DIM, True)
    assert np.max(np.abs(x - bk)) < 2e-5
    print("ORACLE_SELF_CHECK_OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=str, default=None)
    ap.add_argument("--check", type=str, default=None)
    args = ap.parse_args()
    if args.dump:
        generate_suite(args.dump)
    elif args.check:
        verify_suite(args.check)
    else:
        self_check()
