#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exact NumPy + stq_oracle.py reference generator for DeepSeek-V4.1 prefill kernels.

Generates binary test vectors (build/oracle_pf.bin) covering:
  1. k_dsv41_had128_suh_batch (standard G=1 & grouped G=8 wo_a)
  2. k_stq_spec1_n96_wmma_pf (B=17 pack, B=33 pair_major, B=64 split_k=2, G=8 B=19 grouped wo_a)
  3. k_stq_pair1_wmma_moe_gu + k_stq_pair1_wmma_moe_dn + moe_slot_reduce
     across all DeepSeek-V4.1 PAIR1 rates n in {24, 28, 32, 48}, pair_major, w16_18,
     swiglu_limit = 10.0f, cnt spanning 1..20 (1 and 2 M-tiles)
  4. k_dsv41_pf_glue modes 0..5 at B=16 (embed, hc_pre, hc_post, gate_logits + router_top6,
     engram_dequant_mxfp8 + engram_apply, swiglu_clamp, vec_add, moe_slot_reduce, split_k_reduce)
"""

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "serving" / "stq"))
import stq_oracle as stq  # noqa: E402

ORACLE_MAGIC = 0x50463431  # 'PF41'


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return (u >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def rand_f16_bits(rng: np.random.Generator, shape, scale: float = 0.5) -> np.ndarray:
    vals = (rng.standard_normal(shape).astype(np.float32) * scale).astype(np.float16)
    return vals.view(np.uint16)


def clamped_swiglu(g: np.ndarray, u: np.ndarray, limit: float = 10.0) -> np.ndarray:
    gf = np.asarray(g, dtype=np.float64)
    uf = np.asarray(u, dtype=np.float64)
    if limit > 0.0:
        gf = np.minimum(gf, limit)
        uf = np.clip(uf, -limit, limit)
    sg = gf / (1.0 + np.exp(-gf))
    return (sg * uf).astype(np.float32)


def ref_embed_q4g64(tok_ids, emb_w, scales_bf16, biases_bf16):
    B = len(tok_ids)
    H = emb_w.shape[1] * 8
    out_x = np.zeros((B, 4, H), dtype=np.float32)
    sc_f = bf16_u16_to_f32(scales_bf16)
    bi_f = bf16_u16_to_f32(biases_bf16)
    for b, tid in enumerate(tok_ids):
        row_u32 = emb_w[tid]
        row = np.empty(H, dtype=np.float32)
        for w in range(H // 8):
            g = w // 8
            s = sc_f[tid, g]
            bi = bi_f[tid, g]
            v = int(row_u32[w])
            for k in range(8):
                nib = (v >> (4 * k)) & 0xF
                row[w * 8 + k] = np.float32(nib) * s + bi
        out_x[b, :, :] = row[None, :]
    return out_x


def ref_hc_pre(x_hc, cpre, fn_w, scale, base, norm_w_bf16, rms_eps=1e-20, hc_eps=1e-6):
    B, _, D = x_hc.shape
    out_h = np.zeros((B, D), dtype=np.float32)
    out_pre = np.zeros((B, 4), dtype=np.float32)
    out_post = np.zeros((B, 4), dtype=np.float32)
    out_comb = np.zeros((B, 4, 4), dtype=np.float32)
    nw = bf16_u16_to_f32(norm_w_bf16).astype(np.float64)
    for b in range(B):
        flat = x_hc[b].reshape(-1).astype(np.float64)
        rs_flat = 1.0 / math.sqrt(float(np.mean(flat * flat)) + rms_eps)
        mixes = (fn_w.astype(np.float64) @ flat) * rs_flat
        z_pre = mixes[:4] * float(scale[0]) + base[:4].astype(np.float64)
        z_post = mixes[4:8] * float(scale[1]) + base[4:8].astype(np.float64)
        pre = 1.0 / (1.0 + np.exp(-z_pre)) + hc_eps
        post = 2.0 / (1.0 + np.exp(-z_post))
        m = (mixes[8:24] * float(scale[2]) + base[8:24].astype(np.float64)).reshape(4, 4)
        m = m - m.max(axis=1, keepdims=True)
        e = np.exp(m)
        m = e / e.sum(axis=1, keepdims=True) + hc_eps
        for it in range(20):
            if it > 0:
                m = m / (m.sum(axis=1, keepdims=True) + hc_eps)
            m = m / (m.sum(axis=0, keepdims=True) + hc_eps)
        cp = cpre[b].astype(np.float64) if cpre is not None else pre
        u = np.sum(cp[:, None] * x_hc[b].astype(np.float64), axis=0)
        rs_u = 1.0 / math.sqrt(float(np.mean(u * u)) + rms_eps)
        out_h[b] = (u * rs_u * nw).astype(np.float32)
        out_pre[b] = pre.astype(np.float32)
        out_post[b] = post.astype(np.float32)
        out_comb[b] = m.astype(np.float32)
    return out_h, out_pre, out_post, out_comb


def ref_hc_post(in_x_hc, y, post, comb):
    B, _, D = in_x_hc.shape
    out = np.zeros((B, 4, D), dtype=np.float32)
    for b in range(B):
        for k in range(4):
            acc = post[b, k].astype(np.float64) * y[b].astype(np.float64)
            for j in range(4):
                acc += comb[b, j, k].astype(np.float64) * in_x_hc[b, j].astype(np.float64)
            out[b, k] = acc.astype(np.float32)
    return out


def ref_router(x, gate_w_bf16, bias, route_scale=1.5):
    B, D = x.shape
    E = gate_w_bf16.shape[0]
    gw = bf16_u16_to_f32(gate_w_bf16).astype(np.float64)
    logits = (x.astype(np.float64) @ gw.T).astype(np.float32)
    topk_ids = np.zeros((B, 6), dtype=np.uint32)
    topk_w = np.zeros((B, 6), dtype=np.float32)
    for b in range(B):
        z = logits[b].astype(np.float64)
        sp = np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))
        score = np.sqrt(sp)
        sel = score + bias.astype(np.float64)
        # Deterministic lowest-index tie break
        order = sorted(range(E), key=lambda i: (-sel[i], i))[:6]
        topk_ids[b] = np.array(order, dtype=np.uint32)
        sc = score[order]
        topk_w[b] = (sc / (sc.sum() + 1e-20) * route_scale).astype(np.float32)
    return logits, topk_ids, topk_w


def ref_engram_dequant(raw_w, raw_s):
    B, N = raw_w.shape
    out = np.zeros((B, N), dtype=np.float32)
    for b in range(B):
        for i in range(N):
            c = int(raw_w[b, i])
            sb = int(raw_s[b, i // 32])
            if sb == 0:
                sc = math.ldexp(1.0, -127)
            elif sb == 255:
                sc = float("nan")
            else:
                sc = math.ldexp(1.0, sb - 127)
            sgn = -1.0 if (c & 0x80) else 1.0
            e = (c >> 3) & 0xF
            m = c & 7
            if (c & 0x7F) == 0x7F:
                val = float("nan")
            elif e == 0:
                val = sgn * (m * math.ldexp(1.0, -9))
            else:
                val = sgn * math.ldexp(1.0 + m / 8.0, e - 7)
            out[b, i] = np.float32(val * sc)
    return out


def ref_engram_apply(x_hc, kv, q_w_bf16, k_w_bf16, eps=1e-20):
    B, _, D = x_hc.shape
    qw = bf16_u16_to_f32(q_w_bf16).astype(np.float64)
    kw = bf16_u16_to_f32(k_w_bf16).astype(np.float64)
    qk = qw * kw
    out = np.zeros_like(x_hc)
    inv_sqrt_d = 1.0 / math.sqrt(float(D))
    for b in range(B):
        v = kv[b, 4].astype(np.float64)
        for j in range(4):
            x = x_hc[b, j].astype(np.float64)
            k = kv[b, j].astype(np.float64)
            rh = 1.0 / math.sqrt(float(np.mean(x * x)) + eps)
            rk = 1.0 / math.sqrt(float(np.mean(k * k)) + eps)
            dot = float(np.sum((x * qk[j]) * k)) * (rh * rk) * inv_sqrt_d
            mg = math.sqrt(max(abs(dot), 1e-6))
            y = 1.0 / (1.0 + math.exp(mg))
            g = y if dot < 0.0 else (1.0 - y)
            out[b, j] = (x + g * v).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(412026)
    tensors = []

    def add(arr: np.ndarray):
        a = np.ascontiguousarray(arr)
        tensors.append(a.tobytes())
        return len(tensors) - 1

    # ------------------------------------------------------------------
    # Section 1: k_dsv41_had128_suh_batch (G=1 B=16 K=512; G=8 B=16 K=256)
    # ------------------------------------------------------------------
    x_had1 = (rng.standard_normal((16, 512)) * 0.4).astype(np.float32)
    suh_had1 = rand_f16_bits(rng, (512,), 0.8)
    ref_had1 = stq.prepare_input(x_had1, suh_had1).astype(np.float32)
    add(x_had1)      # 0
    add(suh_had1)    # 1
    add(ref_had1)    # 2

    x_had8 = (rng.standard_normal((8, 16, 256)) * 0.4).astype(np.float32)
    suh_had8 = rand_f16_bits(rng, (8, 256), 0.8)
    ref_had8 = np.stack([stq.prepare_input(x_had8[g], suh_had8[g]) for g in range(8)], axis=0).astype(np.float32)
    add(x_had8)      # 3
    add(suh_had8)    # 4
    add(ref_had8)    # 5

    # ------------------------------------------------------------------
    # Section 2: k_stq_spec1_n96_wmma_pf
    #   2a: B=17, K=512, N=256, pack
    #   2b: B=33, K=512, N=256, pair_major
    #   2c: B=64, K=512, N=256, pack, split_k=2
    #   2d: Grouped wo_a: G=8, B=19, K=256, N=256, pack -> interleaved [19, 8*256]
    # ------------------------------------------------------------------
    K_s, N_s = 512, 256
    t_pack = rng.integers(0, 65536, size=(K_s // 16, N_s // 16, 96), dtype=np.uint16)
    t_pm = stq.tile_major(t_pack, K_s // 16, N_s // 16, 96)
    suh_s = rand_f16_bits(rng, (K_s,), 0.7)
    svh_s = rand_f16_bits(rng, (N_s,), 0.7)

    x_17 = (rng.standard_normal((17, K_s)) * 0.35).astype(np.float32)
    y_17 = stq.project_stq(x_17, t_pack, suh_s, svh_s, K_s, N_s, 96, "spec1", "spec1-w15", 15, "pack")
    x_33 = (rng.standard_normal((33, K_s)) * 0.35).astype(np.float32)
    y_33 = stq.project_stq(x_33, t_pm, suh_s, svh_s, K_s, N_s, 96, "spec1", "spec1-w15", 15, "pair_major")
    x_64 = (rng.standard_normal((64, K_s)) * 0.35).astype(np.float32)
    y_64 = stq.project_stq(x_64, t_pack, suh_s, svh_s, K_s, N_s, 96, "spec1", "spec1-w15", 15, "pack")

    add(t_pack)      # 6
    add(t_pm)        # 7
    add(suh_s)       # 8
    add(svh_s)       # 9
    add(x_17)        # 10
    add(y_17)        # 11
    add(x_33)        # 12
    add(y_33)        # 13
    add(x_64)        # 14
    add(y_64)        # 15

    # Grouped wo_a: G=8, B=19, K=256, N=256
    G_w, B_w, K_w, N_w = 8, 19, 256, 256
    t_woa = rng.integers(0, 65536, size=(G_w, K_w // 16, N_w // 16, 96), dtype=np.uint16)
    suh_woa = rand_f16_bits(rng, (G_w, K_w), 0.7)
    svh_woa = rand_f16_bits(rng, (G_w, N_w), 0.7)
    x_woa = (rng.standard_normal((G_w, B_w, K_w)) * 0.35).astype(np.float32)
    y_woa = np.zeros((B_w, G_w * N_w), dtype=np.float32)
    for g in range(G_w):
        yg = stq.project_stq(x_woa[g], t_woa[g], suh_woa[g], svh_woa[g], K_w, N_w, 96, "spec1", "spec1-w15", 15, "pack")
        y_woa[:, g * N_w : (g + 1) * N_w] = yg
    add(t_woa)       # 16
    add(suh_woa)     # 17
    add(svh_woa)     # 18
    add(x_woa)       # 19
    add(y_woa)       # 20

    # ------------------------------------------------------------------
    # Section 3: Deduplicated Batched PAIR1 MoE (GU + DN + slot_reduce)
    #   B=20, topk=6, U=8 unique experts with rates cycling {24,28,32,48}
    #   K_m=512, N_gu=256, N_dn=512, pair_major, w16_18, swiglu_limit=10.0f
    #   Force expert 0 to get 19 tokens (>16 -> 2 M-tiles!), expert 1 gets 20,
    #   expert 2..7 get varied counts including cnt=1 and cnt=16!
    # ------------------------------------------------------------------
    B_m, TOPK_m, U_m = 20, 6, 8
    K_m, I_m = 512, 256
    rates = [24, 28, 32, 48, 24, 28, 32, 48]

    x_moe = (rng.standard_normal((B_m, K_m)) * 0.4).astype(np.float32)
    shared_out = (rng.standard_normal((B_m, K_m)) * 0.25).astype(np.float32)
    topk_ids_m = np.zeros((B_m, TOPK_m), dtype=np.uint32)
    for b in range(B_m):
        # Slot 0 -> exp 0 for b<19 else exp 7 (cnt[0]=19)
        # Slot 1 -> exp 1 for all b (cnt[1]=20)
        # Slot 2 -> exp 2 for b<16 else exp 6 (cnt[2]=16)
        # Slot 3 -> exp 3 for b<12 else exp 5 (cnt[3]=12)
        # Slot 4 -> exp 4 for b==0 else exp 5/6/7 (cnt[4]=1!)
        # Slot 5 -> exp 6 or 7
        s0 = 0 if b < 19 else 7
        s1 = 1
        s2 = 2 if b < 16 else 6
        s3 = 3 if b < 12 else 5
        s4 = 4 if b == 0 else (5 if b >= 12 else (6 if b % 2 == 0 else 7))
        s5 = 7 if s4 != 7 and s0 != 7 else 6
        # Ensure 6 distinct experts per token
        cand = [s0, s1, s2, s3, s4, s5]
        used = set()
        for j in range(TOPK_m):
            e = cand[j]
            while e in used:
                e = (e + 1) % U_m
            used.add(e)
            topk_ids_m[b, j] = e

    topk_w_m = rng.uniform(0.1, 0.5, size=(B_m, TOPK_m)).astype(np.float32)

    # Build deduplicated expert worklist
    uniq_cnt = np.zeros(U_m, dtype=np.uint32)
    uniq_off = np.zeros(U_m, dtype=np.uint32)
    tok_list = []
    slot_list = []
    for u in range(U_m):
        uniq_off[u] = len(tok_list)
        for b in range(B_m):
            for s in range(TOPK_m):
                if topk_ids_m[b, s] == u:
                    tok_list.append(b)
                    slot_list.append(s)
        uniq_cnt[u] = len(tok_list) - uniq_off[u]
    tok_list_arr = np.array(tok_list, dtype=np.uint32)
    slot_list_arr = np.array(slot_list, dtype=np.uint32)

    # Pack all 8 experts' gate/up/down weights + suh/svh into flat buffers + offsets
    gate_blobs, up_blobs, dn_blobs = [], [], []
    gate_suhs, gate_svhs, up_suhs, up_svhs, dn_suhs, dn_svhs = [], [], [], [], [], []
    exp_mid_ref = np.zeros((B_m, TOPK_m, I_m), dtype=np.float32)
    dn_slot_ref = np.zeros((B_m, TOPK_m, K_m), dtype=np.float32)
    moe_final_ref = shared_out.copy().astype(np.float64)

    for u in range(U_m):
        n = rates[u]
        wb = 18 if n >= 48 else 16
        tg_pack = rng.integers(0, 65536, size=(K_m // 16, I_m // 16, n), dtype=np.uint16)
        tu_pack = rng.integers(0, 65536, size=(K_m // 16, I_m // 16, n), dtype=np.uint16)
        td_pack = rng.integers(0, 65536, size=(I_m // 16, K_m // 16, n), dtype=np.uint16)
        tg = stq.tile_major(tg_pack, K_m // 16, I_m // 16, n)
        tu = stq.tile_major(tu_pack, K_m // 16, I_m // 16, n)
        td = stq.tile_major(td_pack, I_m // 16, K_m // 16, n)

        g_suh = rand_f16_bits(rng, (K_m,), 0.7)
        g_svh = rand_f16_bits(rng, (I_m,), 0.7)
        u_suh = rand_f16_bits(rng, (K_m,), 0.7)
        u_svh = rand_f16_bits(rng, (I_m,), 0.7)
        d_suh = rand_f16_bits(rng, (I_m,), 0.7)
        d_svh = rand_f16_bits(rng, (K_m,), 0.7)

        gate_blobs.append(tg.reshape(-1))
        up_blobs.append(tu.reshape(-1))
        dn_blobs.append(td.reshape(-1))
        gate_suhs.append(g_suh)
        gate_svhs.append(g_svh)
        up_suhs.append(u_suh)
        up_svhs.append(u_svh)
        dn_suhs.append(d_suh)
        dn_svhs.append(d_svh)

        # Compute exact B=1 reference for every (tok, slot) routed to expert u
        off = int(uniq_off[u])
        cnt = int(uniq_cnt[u])
        if cnt == 0:
            continue
        toks = tok_list_arr[off : off + cnt]
        slots = slot_list_arr[off : off + cnt]
        xu = x_moe[toks]
        g_out = stq.project_stq(xu, tg, g_suh, g_svh, K_m, I_m, n, "pair1", width_bits=wb, tile_order="pair_major")
        u_out = stq.project_stq(xu, tu, u_suh, u_svh, K_m, I_m, n, "pair1", width_bits=wb, tile_order="pair_major")
        mid = clamped_swiglu(g_out, u_out, 10.0)
        d_out = stq.project_stq(mid, td, d_suh, d_svh, I_m, K_m, n, "pair1", width_bits=wb, tile_order="pair_major")
        for i in range(cnt):
            b_i, s_i = int(toks[i]), int(slots[i])
            exp_mid_ref[b_i, s_i] = mid[i]
            w_i = float(topk_w_m[b_i, s_i])
            dn_slot_ref[b_i, s_i] = (d_out[i].astype(np.float64) * w_i).astype(np.float32)
            moe_final_ref[b_i] += d_out[i].astype(np.float64) * w_i

    add(x_moe)                                        # 21
    add(shared_out)                                   # 22
    add(topk_w_m)                                     # 23
    add(uniq_cnt)                                     # 24
    add(uniq_off)                                     # 25
    add(tok_list_arr)                                 # 26
    add(slot_list_arr)                                # 27
    add(np.array(rates, dtype=np.uint32))             # 28
    add(np.concatenate(gate_blobs))                   # 29
    add(np.concatenate(up_blobs))                     # 30
    add(np.concatenate(dn_blobs))                     # 31
    add(np.stack(gate_suhs))                          # 32
    add(np.stack(gate_svhs))                          # 33
    add(np.stack(up_suhs))                            # 34
    add(np.stack(up_svhs))                            # 35
    add(np.stack(dn_suhs))                            # 36
    add(np.stack(dn_svhs))                            # 37
    add(exp_mid_ref)                                  # 38
    add(dn_slot_ref)                                  # 39
    add(moe_final_ref.astype(np.float32))             # 40

    # ------------------------------------------------------------------
    # Section 4: k_dsv41_pf_glue modes 0..5 at B=16, D=512, E=384, V=32
    # ------------------------------------------------------------------
    B_g, D_g, E_g, V_g = 16, 512, 384, 32
    tok_ids_g = rng.integers(0, V_g, size=(B_g,), dtype=np.uint32)
    emb_w = rng.integers(0, 2**32, size=(V_g, D_g // 8), dtype=np.uint32)
    emb_sc = f32_to_bf16_u16(rng.uniform(0.01, 0.2, size=(V_g, D_g // 64)).astype(np.float32))
    emb_bi = f32_to_bf16_u16(rng.uniform(-0.5, 0.5, size=(V_g, D_g // 64)).astype(np.float32))
    ref_emb = ref_embed_q4g64(tok_ids_g, emb_w, emb_sc, emb_bi)

    cpre_g = rng.uniform(0.1, 0.4, size=(B_g, 4)).astype(np.float32)
    fn_w = (rng.standard_normal((24, 4 * D_g)) * 0.05).astype(np.float32)
    hc_scale = np.array([0.1, 0.2, 0.15], dtype=np.float32)
    hc_base = (rng.standard_normal(24) * 0.2).astype(np.float32)
    norm_w = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(D_g,)).astype(np.float32))
    ref_h, ref_pre, ref_post, ref_comb = ref_hc_pre(ref_emb, cpre_g, fn_w, hc_scale, hc_base, norm_w)

    sub_y = (rng.standard_normal((B_g, D_g)) * 0.3).astype(np.float32)
    ref_hc_out = ref_hc_post(ref_emb, sub_y, ref_post, ref_comb)

    gate_w = f32_to_bf16_u16((rng.standard_normal((E_g, D_g)) * 0.1).astype(np.float32))
    r_bias = (rng.standard_normal(E_g) * 0.05).astype(np.float32)
    ref_logits, ref_tids, ref_tw = ref_router(ref_h, gate_w, r_bias, 1.5)

    # Engram dequant (B=16, N=256) & apply (B=16, D=512)
    eng_w = rng.integers(0, 127, size=(B_g, 256), dtype=np.uint8)
    eng_s = rng.integers(115, 135, size=(B_g, 256 // 32), dtype=np.uint8)
    ref_eng_deq = ref_engram_dequant(eng_w, eng_s)

    eng_kv = (rng.standard_normal((B_g, 5, D_g)) * 0.3).astype(np.float32)
    eng_qw = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(4, D_g)).astype(np.float32))
    eng_kw = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(4, D_g)).astype(np.float32))
    ref_eng_app = ref_engram_apply(ref_emb, eng_kv, eng_qw, eng_kw)

    # SwiGLU clamp + vec_add
    sw_a = (rng.standard_normal((B_g, D_g)) * 6.0).astype(np.float32)
    sw_b = (rng.standard_normal((B_g, D_g)) * 6.0).astype(np.float32)
    ref_sw = clamped_swiglu(sw_a, sw_b, 10.0)
    ref_add = (sw_a + sw_b).astype(np.float32)

    add(tok_ids_g)   # 41
    add(emb_w)       # 42
    add(emb_sc)      # 43
    add(emb_bi)      # 44
    add(ref_emb)     # 45
    add(cpre_g)      # 46
    add(fn_w)        # 47
    add(hc_scale)    # 48
    add(hc_base)     # 49
    add(norm_w)      # 50
    add(ref_h)       # 51
    add(ref_pre)     # 52
    add(ref_post)    # 53
    add(ref_comb)    # 54
    add(sub_y)       # 55
    add(ref_hc_out)  # 56
    add(gate_w)      # 57
    add(r_bias)      # 58
    add(ref_logits)  # 59
    add(ref_tids)    # 60
    add(ref_tw)      # 61
    add(eng_w)       # 62
    add(eng_s)       # 63
    add(ref_eng_deq) # 64
    add(eng_kv)      # 65
    add(eng_qw)      # 66
    add(eng_kw)      # 67
    add(ref_eng_app) # 68
    add(sw_a)        # 69
    add(sw_b)        # 70
    add(ref_sw)      # 71
    add(ref_add)     # 72

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        hdr = struct.pack("<8I", ORACLE_MAGIC, 1, len(tensors), 0, 0, 0, 0, 0)
        f.write(hdr)
        for blob in tensors:
            f.write(struct.pack("<Q", len(blob)))
        for blob in tensors:
            f.write(blob)

    print(f"ORACLE_PF_OK: wrote {len(tensors)} tensors to {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
