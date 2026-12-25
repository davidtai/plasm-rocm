; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/kernels_attn/k_dsv41_csa_attn.asm
; DeepSeek-V4.1-Flash 64-Head x 1-KV-Head (head_dim=512) CSA/MLA Sparse
; Attention with Sliding Window (<=128), Top-K Compressed KV (<=512),
; Per-Head Attention Sink, Exact FP32 Accumulation, and Inverse Tail-64 RoPE.
;
; Kernarg (96B):
;   +0x00: u64 out            ; f32[n_tok,64,512] (out_grouped=0) or f32[8,n_tok,4096] (out_grouped=1)
;   +0x08: u64 Q              ; f32[n_tok,64,512] (already tail-RoPE'd)
;   +0x10: u64 win_ring       ; bf16[ring_cap,512] (window KV ring)
;   +0x18: u64 comp_kv_cache  ; bf16[max_comp,512] (shared compressed KV, NULL if ratio==0)
;   +0x20: u64 topk_idx       ; i32[n_tok,topk_k] (compressed picks, <0 skipped, NULL if topk_k==0)
;   +0x28: u64 sinks          ; f32[64] (per-head learnable attention sink)
;   +0x30: u64 freqs          ; f32[32] (inv_freqs for inverse tail-64 RoPE)
;   +0x38: u32 pos0           ; starting sequence position of token 0
;   +0x3C: u32 n_tok          ; batch tokens (>= 1)
;   +0x40: u32 window         ; sliding window size (128)
;   +0x44: u32 ring_cap       ; sliding window ring capacity (>= 128)
;   +0x48: u32 n_comp         ; valid compressed rows in comp_kv_cache (0 if ratio==0)
;   +0x4C: u32 topk_k         ; topk columns per token (<= 512, 0 if none)
;   +0x50: u32 compress_ratio ; 0=window-only, 1 or 2=compressed
;   +0x54: u32 floor_pos      ; minimum attended window position (0 normally, >0 for CED)
;   +0x58: u32 out_grouped    ; 0=[n_tok,64,512], 1=[8,n_tok,4096]
;   +0x5C: f32 scale          ; 1.0 / sqrt(512.0) = 0.044194174f (0x3D3504F3)
;
; Launch: block_x=128 (4 Wave32s), grid_x=(n_tok * 64) * 128, lds=8256
; VGPRs: 64 (v0..v63)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_attn_isa.inc"

RDNA4_KERNEL_DESC 256, 96, 8256, 64, 0, 0x80
times (256 - 64) db 0

; 64-bit add: s[dst:dst+1] = s[base:base+1] + (u64(s_idx) << sh)
%macro ADD_PTR_SHL 5                                ; s_dst, s_base, s_idx, sh, 32_minus_sh (clobbers s50,s51)
    R4_S_LSHL_B32        50, %3, R_IMM(%4)
    R4_S_LSHR_B32        51, %3, R_IMM(%5)
    R4_S_ADD_CO_U32      %1, %2, 50
    R4_S_ADD_CO_CI_U32   (%1 + 1), (%2 + 1), 51
%endmacro

    ; --- Load 96B kernarg ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tok*64 + h
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=Q, s[8:9]=win_ring, s[10:11]=comp_kv
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=topk, s[14:15]=sinks, s[16:17]=freqs, s18=pos0, s19=n_tok
    R4_S_LOAD_B256       20, 0, 64                  ; s20=win, s21=ring_cap, s22=n_comp, s23=topk_k, s24=ratio, s25=floor, s26=out_grp, s27=scale
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = sg (0..3)
    R4_V_LSHLREV_B32_E32 3, R_IMM(6), 1             ; v3 = lane * 64 (f32 byte off for 16 floats)
    R4_V_LSHLREV_B32_E32 4, R_IMM(5), 1             ; v4 = lane * 32 (bf16 byte off for 16 bf16s)
    R4_V_READFIRSTLANE_B32 28, 2                    ; s28 = sg (0..3, uniform per Wave32)
    R4_S_WAIT_KMCNT      0

    ; Decode tok = tgid >> 6, h = tgid & 63, pos = pos0 + tok
    R4_S_LSHR_B32        29, 2, R_IMM(6)            ; s29 = tok
    R4_S_AND_B32         30, 2, R_IMM(63)           ; s30 = h (0..63)
    R4_S_ADD_CO_U32      31, 18, 29                 ; s31 = pos

    ; Load Q[tok, h, lane*16 .. lane*16+15] into v16..v31 (4 x global_load_b128)
    ADD_PTR_SHL          32, 6, 2, 11, 21           ; s[32:33] = Q + tgid*2048
    R4_GLOBAL_LOAD_B128  16, 3, 32, 0
    R4_GLOBAL_LOAD_B128  20, 3, 32, 16
    R4_GLOBAL_LOAD_B128  24, 3, 32, 32
    R4_GLOBAL_LOAD_B128  28, 3, 32, 48

    ; Zero acc[0..15] (v32..v47), mx = -INF (v5), den = 0.0f (v6)
%assign _d 0
%rep 16
    R4_V_MOV_B32_E32     (32 + _d), R_IMM(0)
%assign _d (_d + 1)
%endrep
    R4_V_MOV_B32_LIT     5, DSV41_NEG_INF           ; v5 = mx
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; v6 = den

    ; Compute window range: lo = max(floor_pos, pos >= window-1 ? pos-(window-1) : 0)
    R4_S_SUB_CO_U32      34, 20, R_IMM(1)           ; window - 1
    R4_S_CMP_GE_U32      31, 34                     ; pos >= window - 1?
    R4_S_CBRANCH_SCC0    .lo_zero
    R4_S_SUB_CO_U32      34, 31, 34                 ; pos - (window - 1)
    R4_S_BRANCH          .lo_floor
.lo_zero:
    R4_S_MOV_B32         34, R_IMM(0)
.lo_floor:
    R4_S_MAX_U32         34, 34, 25                 ; s34 = lo
    R4_S_SUB_CO_U32      35, 31, 34                 ; pos - lo
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)           ; s35 = nw = pos - lo + 1

    ; Compute Ki = (compress_ratio > 0 && topk_k > 0 && n_comp > 0) ? min(topk_k, (pos+1)/ratio) : 0
    R4_S_MOV_B32         36, R_IMM(0)               ; s36 = Ki
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ki_done
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ki_done
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ki_done
    R4_S_ADD_CO_U32      37, 31, R_IMM(1)           ; pos + 1
    R4_S_CMP_EQ_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .ki_r1
    R4_S_LSHR_B32        37, 37, R_IMM(1)           ; (pos + 1) / 2
.ki_r1:
    R4_S_MIN_U32         36, 23, 37                 ; Ki = min(topk_k, seen)
.ki_done:
    R4_S_ADD_CO_U32      37, 35, 36                 ; s37 = total_keys = nw + Ki

    ; Precompute topk_row_ptr = topk_idx + tok * topk_k * 4 (s[38:39])
    R4_S_MUL_I32         40, 29, 23                 ; tok * topk_k
    ADD_PTR_SHL          38, 12, 40, 2, 30          ; s[38:39] = &topk_idx[tok, 0]

    ; Precompute ring_cap pow2 mask check: s40 = (pow2 ? ring_cap-1 : 0)
    R4_S_SUB_CO_U32      40, 21, R_IMM(1)
    R4_S_AND_B32         41, 21, 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pow2_ok
    R4_S_MOV_B32         40, R_IMM(0)
.pow2_ok:

    R4_S_WAIT_LOADCNT    0                          ; Q[0..15] ready

    ; --- Key Loop: t = sg; t < nw + Ki; t += 4 ---
    R4_S_MOV_B32         42, 28                     ; s42 = t = sg (0..3)
.key_lp:
    R4_S_CMP_LT_U32      42, 37                     ; t < total_keys?
    R4_S_CBRANCH_SCC0    .key_done

    R4_S_CMP_LT_U32      42, 35                     ; t < nw?
    R4_S_CBRANCH_SCC0    .key_comp

    ; Window key: slot = (lo + t) % ring_cap
    R4_S_ADD_CO_U32      43, 34, 42                 ; lo + t
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    .win_pow2
.win_mod_lp:
    R4_S_CMP_LT_U32      43, 21
    R4_S_CBRANCH_SCC1    .win_ptr
    R4_S_SUB_CO_U32      43, 43, 21
    R4_S_BRANCH          .win_mod_lp
.win_pow2:
    R4_S_AND_B32         43, 43, 40                 ; (lo + t) & (ring_cap - 1)
.win_ptr:
    ADD_PTR_SHL          44, 8, 43, 10, 22          ; s[44:45] = win_ring + slot*1024
    R4_S_BRANCH          .key_load

.key_comp:
    ; Compressed key: j = t - nw; c = topk_row_ptr[j]
    R4_S_SUB_CO_U32      43, 42, 35                 ; j
    R4_S_LSHL_B32        43, 43, R_IMM(2)           ; j * 4
    R4_S_ADD_CO_U32      46, 38, 43
    R4_S_ADD_CO_CI_U32   47, 39, R_IMM(0)
    R4_S_LOAD_B32        43, 46, 0                  ; s43 = c = topk_idx[tok, j]
    R4_S_WAIT_KMCNT      0
    ; Skip if c < 0 or c >= n_comp
    R4_S_CMP_LT_I32      43, R_IMM(0)
    R4_S_CBRANCH_SCC1    .key_next
    R4_S_CMP_GE_U32      43, 22                     ; c >= n_comp?
    R4_S_CBRANCH_SCC1    .key_next
    ADD_PTR_SHL          44, 10, 43, 10, 22         ; s[44:45] = comp_kv_cache + c*1024

.key_load:
    ; Load 16 bf16s (32 bytes = 2 x global_load_b128) -> v7..v14
    R4_GLOBAL_LOAD_B128  7,  4, 44, 0
    R4_GLOBAL_LOAD_B128  11, 4, 44, 16
    R4_S_WAIT_LOADCNT    0

    ; Unpack 16 bf16s -> f32 in v48..v63
    DSV41_UNPACK_BF16X2  48, 49, 7
    DSV41_UNPACK_BF16X2  50, 51, 8
    DSV41_UNPACK_BF16X2  52, 53, 9
    DSV41_UNPACK_BF16X2  54, 55, 10
    DSV41_UNPACK_BF16X2  56, 57, 11
    DSV41_UNPACK_BF16X2  58, 59, 12
    DSV41_UNPACK_BF16X2  60, 61, 13
    DSV41_UNPACK_BF16X2  62, 63, 14

    ; Dot product over 16 dims -> v7, then Wave32 sum -> broadcast to all lanes
    R4_V_MUL_F32_E32     7, R_VSRC(16), 48
%assign _d 1
%rep 15
    R4_V_FMAC_F32_E32    7, R_VSRC(16 + _d), (48 + _d)
%assign _d (_d + 1)
%endrep
    R4_WAVE32_SUM_F32    7, 8
    R4_V_READFIRSTLANE_B32 46, 7                    ; s46 = full 512-dim dot
    R4_V_MOV_B32_E32     7, 46
    R4_V_MUL_F32_E32     7, 27, 7                   ; v7 = s = dot * scale (uniform)

    ; Online softmax update (NaN-proof: corr = (den == 0) ? 0.0f : exp(mx - nm))
    R4_V_MAX_NUM_F32_E32 8, R_VSRC(5), 7            ; v8 = nm = max(mx, s)
    R4_V_SUB_F32_E32     9, R_VSRC(5), 8            ; mx - nm
    R4_V_MUL_F32_LIT     9, DSV41_LOG2_E, 9
    R4_V_EXP_F32_E32     9, R_VSRC(9)               ; corr_raw = exp(mx - nm)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_CMP_EQ_F32_E32  R_IMM(0), 6                ; vcc = (den == 0.0f)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 10           ; v9 = corr (0 if first key)

    R4_V_SUB_F32_E32     10, R_VSRC(7), 8           ; s - nm
    R4_V_MUL_F32_LIT     10, DSV41_LOG2_E, 10
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; v10 = p = exp(s - nm)

    R4_V_MUL_F32_E32     6, R_VSRC(6), 9            ; den * corr
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10           ; den = den * corr + p
    R4_V_MOV_B32_E32     5, R_VSRC(8)               ; mx = nm

    ; acc[d] = acc[d] * corr + p * kv[d]
%assign _d 0
%rep 16
    R4_V_MUL_F32_E32     (32 + _d), R_VSRC(32 + _d), 9
    R4_V_FMAC_F32_E32    (32 + _d), R_VSRC(10), (48 + _d)
%assign _d (_d + 1)
%endrep

.key_next:
    R4_S_ADD_CO_U32      42, 42, R_IMM(4)
    R4_S_BRANCH          .key_lp

.key_done:
    ; --- Spill per-wave partials to LDS ---
    ; t_acc[sg][lane*16 + d] at LDS[sg*2048 + lane*64 + d*4]
    R4_S_LSHL_B32        43, 28, R_IMM(11)          ; sg * 2048
    R4_V_ADD_NC_U32_E32  7, 43, 3                   ; sg*2048 + lane*64
%assign _d 0
%rep 16
    R4_DS_STORE_B32      7, (32 + _d), (_d * 4)
%assign _d (_d + 1)
%endrep
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1                ; lane == 0
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .spill_md_skip
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 2             ; sg * 4
    R4_DS_STORE_B32      8, 5, 8192                 ; t_mx[sg]
    R4_DS_STORE_B32      8, 6, 8208                 ; t_den[sg]
.spill_md_skip:
    R4_S_MOV_B32         S_EXEC_LO, 44
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; --- Wave 0 merges 4 waves + sink, applies inverse tail-64 RoPE, stores output ---
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .merge_w0
    R4_S_ENDPGM

.merge_w0:
    ; Load sink[h] -> s45
    R4_S_LSHL_B32        43, 30, R_IMM(2)           ; h * 4
    R4_S_ADD_CO_U32      46, 14, 43
    R4_S_ADD_CO_CI_U32   47, 15, R_IMM(0)
    R4_S_LOAD_B32        45, 46, 0                  ; s45 = sk = sinks[h]
    ; Load t_mx[0..3] -> v7..v10, t_den[0..3] -> v11..v14
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_DS_LOAD_B32       7,  15, 8192
    R4_DS_LOAD_B32       8,  15, 8196
    R4_DS_LOAD_B32       9,  15, 8200
    R4_DS_LOAD_B32       10, 15, 8204
    R4_DS_LOAD_B32       11, 15, 8208
    R4_DS_LOAD_B32       12, 15, 8212
    R4_DS_LOAD_B32       13, 15, 8216
    R4_DS_LOAD_B32       14, 15, 8220
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_DSCNT      0

    ; M = max(sk, t_mx[g] for g with t_den[g] > 0) -> v5
    R4_V_MOV_B32_E32     5, 45                      ; v5 = M = sk
    R4_V_MOV_B32_LIT     15, DSV41_NEG_INF
%assign _g 0
%rep 4
    R4_V_CMP_LT_F32_E32  R_IMM(0), (11 + _g)        ; 0.0f < t_den[g]
    R4_V_CNDMASK_B32_E32 16, R_VSRC(15), (7 + _g)   ; valid ? t_mx[g] : -INF
    R4_V_MAX_NUM_F32_E32 5, R_VSRC(5), 16
%assign _g (_g + 1)
%endrep

    ; total = exp(sk - M) + sum_g (t_den[g] > 0 ? t_den[g] * exp(t_mx[g] - M) : 0)
    R4_V_SUB_F32_E32     6, 45, 5                   ; sk - M
    R4_V_MUL_F32_LIT     6, DSV41_LOG2_E, 6
    R4_V_EXP_F32_E32     6, R_VSRC(6)               ; v6 = total = exp(sk - M)

    ; Compute w[0..3] in v16..v19, accumulate total in v6
    R4_V_MOV_B32_E32     15, R_IMM(0)
%assign _g 0
%rep 4
    R4_V_SUB_F32_E32     (16 + _g), R_VSRC(7 + _g), 5
    R4_V_MUL_F32_LIT     (16 + _g), DSV41_LOG2_E, (16 + _g)
    R4_V_EXP_F32_E32     (16 + _g), R_VSRC(16 + _g)
    R4_V_CMP_LT_F32_E32  R_IMM(0), (11 + _g)
    R4_V_CNDMASK_B32_E32 (16 + _g), R_IMM(0), (16 + _g)
    R4_V_FMAC_F32_E32    6, R_VSRC(11 + _g), (16 + _g)
%assign _g (_g + 1)
%endrep

    ; inv_total = (total > 0) ? rcp_nr(total) : 0.0f -> v6
    R4_V_RCP_F32_E32     7, R_VSRC(6)
    R4_V_MUL_F32_E32     8, R_VSRC(6), 7
    R4_V_SUB_F32_E32     8, R_F2, 8
    R4_V_MUL_F32_E32     7, R_VSRC(7), 8            ; NR refined 1/total
    R4_V_CMP_LT_F32_E32  R_IMM(0), 6
    R4_V_CNDMASK_B32_E32 6, R_IMM(0), 7             ; v6 = inv_total

    ; Merge acc[0..15] across g=0..3: o[d] = (sum_g t_acc[g][d] * w[g]) * inv_total
    ; Wave 0 already holds g=0 in v32..v47; scale by w[0] (v16), then add g=1,2,3 from LDS
%assign _d 0
%rep 16
    R4_V_MUL_F32_E32     (32 + _d), R_VSRC(32 + _d), 16
%assign _d (_d + 1)
%endrep
%assign _g 1
%rep 3
    ; Load t_acc[_g][lane*16 + 0..15] at LDS[_g*2048 + lane*64 + d*4]
%assign _d 0
%rep 16
    R4_DS_LOAD_B32       (48 + _d), 3, (_g * 2048 + _d * 4)
%assign _d (_d + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _d 0
%rep 16
    R4_V_FMAC_F32_E32    (32 + _d), R_VSRC(16 + _g), (48 + _d)
%assign _d (_d + 1)
%endrep
%assign _g (_g + 1)
%endrep
%assign _d 0
%rep 16
    R4_V_MUL_F32_E32     (32 + _d), R_VSRC(32 + _d), 6
%assign _d (_d + 1)
%endrep

    ; --- Inverse Tail-64 RoPE on dims 448..511 (lanes 28..31, 8 pairs/lane) ---
    R4_V_CMP_LE_U32_E32  R_IMM(28), 1               ; vcc = (28 <= lane)
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .unrope_skip
    ; p_base = (lane - 28) * 8 -> byte offset = (lane - 28) * 32
    R4_V_ADD_NC_U32_LIT  7, 0xFFFFFFE4, 1           ; v7 = lane - 28 (0..3)
    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 7             ; (lane - 28) * 32 bytes
    R4_GLOBAL_LOAD_B128  48, 7, 16, 0               ; freqs[p_base + 0..3]
    R4_GLOBAL_LOAD_B128  52, 7, 16, 16              ; freqs[p_base + 4..7]
    R4_V_CVT_F32_U32_E32 15, 31                     ; v15 = float(pos)
    R4_S_WAIT_LOADCNT    0

%assign _p 0
%rep 8
    R4_V_MUL_F32_E32     7, R_VSRC(15), (48 + _p)   ; theta = pos * freqs[p]
    DSV41_SINCOS_F32     8, 9, 7, 10, 11            ; v8=cos, v9=sin
    ; Inverse RoPE: o0 = x0*cos + x1*sin, o1 = x1*cos - x0*sin
    R4_V_MUL_F32_E32     10, R_VSRC(32 + 2*_p), 8
    R4_V_FMAC_F32_E32    10, R_VSRC(32 + 2*_p + 1), 9
    R4_V_MUL_F32_E32     11, R_VSRC(32 + 2*_p + 1), 8
    R4_V_MUL_F32_E32     12, R_VSRC(32 + 2*_p), 9
    R4_V_SUB_F32_E32     11, R_VSRC(11), 12
    R4_V_MOV_B32_E32     (32 + 2*_p), R_VSRC(10)
    R4_V_MOV_B32_E32     (32 + 2*_p + 1), R_VSRC(11)
%assign _p (_p + 1)
%endrep

.unrope_skip:
    R4_S_MOV_B32         S_EXEC_LO, 44

    ; --- Store output: flat [n_tok,64,512] (out_grouped=0) or [8,n_tok,4096] (out_grouped=1) ---
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .out_flat
    ; Grouped: grp = h >> 3, lh = h & 7; head_slot = ((grp * n_tok + tok) * 8 + lh)
    R4_S_LSHR_B32        43, 30, R_IMM(3)           ; grp = h >> 3
    R4_S_AND_B32         44, 30, R_IMM(7)           ; lh  = h & 7
    R4_S_MUL_I32         43, 43, 19                 ; grp * n_tok
    R4_S_ADD_CO_U32      43, 43, 29                 ; grp * n_tok + tok
    R4_S_LSHL_B32        43, 43, R_IMM(3)           ; * 8
    R4_S_ADD_CO_U32      43, 43, 44                 ; head_slot
    R4_S_BRANCH          .out_store
.out_flat:
    R4_S_MOV_B32         43, 2                      ; tgid = tok*64 + h
.out_store:
    ADD_PTR_SHL          46, 4, 43, 11, 21          ; s[46:47] = out + head_slot*2048
    R4_GLOBAL_STORE_B128 3, 32, 46, 0
    R4_GLOBAL_STORE_B128 3, 36, 46, 16
    R4_GLOBAL_STORE_B128 3, 40, 46, 32
    R4_GLOBAL_STORE_B128 3, 44, 46, 48
    R4_S_ENDPGM
