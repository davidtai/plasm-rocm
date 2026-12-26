; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/kernels_attn/k_dsv41_csa_split_merge.asm
; Split-K Merge + Per-Head Sink + Inverse Tail-64 RoPE for k_dsv41_csa_attn_wmma
;
; Kernarg (64B):
;   +0x00: u64 out          ; f32[n_tok,64,512] (out_grouped=0) or f32[8,n_tok,8,512] (out_grouped=1)
;   +0x08: u64 partial_o    ; f32[n_tok,split_k,64,512]
;   +0x10: u64 partial_md   ; f32[n_tok,split_k,64,2] ({mx, den} pairs)
;   +0x18: u64 sinks        ; f32[64]
;   +0x20: u64 freqs        ; f32[32] (inv_freqs for inverse tail-64 RoPE)
;   +0x28: u32 pos0
;   +0x2C: u32 n_tok
;   +0x30: u32 split_k      ; (1..8)
;   +0x34: u32 out_grouped  ; 0=flat, 1=grouped
;
; Launch: block_x = 256 (8 Wave32s = 256 float pairs covering D=512),
;         grid_x  = (n_tok * 64) * 256, lds_bytes = 0
; VGPRs: 24 (v0..v23)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_attn_isa.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 24, 0, 0x80
times (256 - 64) db 0

; 64-bit add: s[dst:dst+1] = s[base:base+1] + (u64(s_idx) << sh) (clobbers s50, s51)
%macro CSM_ADD_PTR_SHL 5
    R4_S_LSHL_B32        50, %3, R_IMM(%4)
    R4_S_LSHR_B32        51, %3, R_IMM(%5)
    R4_S_ADD_CO_U32      %1, %2, 50
    R4_S_ADD_CO_CI_U32   (%1 + 1), (%2 + 1), 51
%endmacro

    ; --- 1. Load 64B kernarg ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tok*64 + h
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=partial_o, s[8:9]=partial_md, s[10:11]=sinks
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=freqs, s14=pos0, s15=n_tok, s16=split_k, s17=out_grouped
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = tid * 8 (byte off for pair (2*tid, 2*tid+1))
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave (0..7)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)
    R4_V_READFIRSTLANE_B32 21, 2                    ; s21 = wave (0..7)
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        18, 2, R_IMM(6)            ; s18 = tok
    R4_S_CMP_LT_U32      18, 15
    R4_S_CBRANCH_SCC0    .exit
    R4_S_AND_B32         19, 2, R_IMM(63)           ; s19 = h (0..63)
    R4_S_ADD_CO_U32      20, 14, 18                 ; s20 = pos = pos0 + tok

    ; Load sink[h] -> s22
    R4_S_LSHL_B32        50, 19, R_IMM(2)
    R4_S_ADD_CO_U32      24, 10, 50
    R4_S_ADD_CO_CI_U32   25, 11, R_IMM(0)
    R4_S_LOAD_B32        22, 24, 0

    ; Base head index in partial arrays: md_idx0 = (tok * split_k) * 64 + h
    R4_S_MUL_I32         30, 18, 16                 ; tok * split_k
    R4_S_LSHL_B32        30, 30, R_IMM(6)           ; * 64
    R4_S_OR_B32          30, 30, 19                 ; s30 = md_idx0
    CSM_ADD_PTR_SHL      32, 8, 30, 3, 29           ; s[32:33] = partial_md + md_idx0*8
    CSM_ADD_PTR_SHL      34, 6, 30, 11, 21          ; s[34:35] = partial_o  + md_idx0*2048
    R4_S_WAIT_KMCNT      0                          ; s22 = sink[h] ready

    ; --- 2. Pass 1: M = max(sink[h], mx[s] for s with den[s] > 0) -> v4 ---
    R4_S_MOV_B32_LIT     36, 512                    ; md split stride (64 * 8)
    R4_S_MOV_B32_LIT     37, 131072                 ; o split stride (64 * 2048)
    R4_V_MOV_B32_E32     4, 22                      ; v4 = M = sink[h]
    R4_V_MOV_B32_LIT     5, DSV41_NEG_INF           ; v5 = -INF
    R4_S_MOV_B32         24, 32
    R4_S_MOV_B32         25, 33
    R4_S_MOV_B32         23, R_IMM(0)
.p1_lp:
    R4_S_CMP_LT_U32      23, 16
    R4_S_CBRANCH_SCC0    .p1_done
    R4_S_LOAD_B64        26, 24, 0                  ; s26=mx, s27=den
    R4_S_ADD_CO_U32      24, 24, 36
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_WAIT_KMCNT      0
    R4_V_MOV_B32_E32     6, 27                      ; v6 = den
    R4_V_MOV_B32_E32     7, 26                      ; v7 = mx
    R4_V_CMP_LT_F32_E32  R_IMM(0), 6                ; 0.0f < den
    R4_V_CNDMASK_B32_E32 7, R_VSRC(5), 7            ; valid ? mx : -INF
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 7            ; M = max(M, valid_mx)
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_BRANCH          .p1_lp

.p1_done:
    ; --- 3. Pass 2: Accumulate total (v5) and weighted partial_o (v8, v9) ---
    R4_V_SUB_F32_E32     5, 22, 4                   ; sink - M
    R4_V_MUL_F32_LIT     5, DSV41_LOG2_E, 5
    R4_V_EXP_F32_E32     5, R_VSRC(5)               ; v5 = total = exp(sink - M)
    R4_V_MOV_B32_E32     8, R_IMM(0)                ; acc0 = 0
    R4_V_MOV_B32_E32     9, R_IMM(0)                ; acc1 = 0

    R4_S_MOV_B32         24, 32
    R4_S_MOV_B32         25, 33
    R4_S_MOV_B32         28, 34
    R4_S_MOV_B32         29, 35
    R4_S_MOV_B32         23, R_IMM(0)
.p2_lp:
    R4_S_CMP_LT_U32      23, 16
    R4_S_CBRANCH_SCC0    .p2_done
    R4_S_LOAD_B64        26, 24, 0                  ; s26=mx, s27=den
    R4_GLOBAL_LOAD_B64   10, 1, 28, 0               ; v[10:11] = partial_o[s, h, 2*tid..+1]
    R4_S_ADD_CO_U32      24, 24, 36
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 37                 ; 64 * 2048
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_WAIT_KMCNT      0
    R4_V_MOV_B32_E32     6, 27                      ; v6 = den
    R4_V_SUB_F32_E32     7, 26, 4                   ; mx - M
    R4_V_MUL_F32_LIT     7, DSV41_LOG2_E, 7
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_CMP_LT_F32_E32  R_IMM(0), 6                ; den > 0?
    R4_V_CNDMASK_B32_E32 7, R_IMM(0), 7             ; v7 = w
    R4_V_FMAC_F32_E32    5, R_VSRC(6), 7            ; total += den * w
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    8, R_VSRC(7), 10           ; acc0 += w * o0
    R4_V_FMAC_F32_E32    9, R_VSRC(7), 11           ; acc1 += w * o1
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_BRANCH          .p2_lp

.p2_done:
    ; inv_total = (total > 0) ? rcp_nr(total) : 0.0f -> v6
    R4_V_RCP_F32_E32     6, R_VSRC(5)
    R4_V_MUL_F32_E32     7, R_VSRC(5), 6
    R4_V_SUB_F32_E32     7, R_F2, 7
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7
    R4_V_CMP_LT_F32_E32  R_IMM(0), 5
    R4_V_CNDMASK_B32_E32 6, R_IMM(0), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 6
    R4_V_MUL_F32_E32     9, R_VSRC(9), 6

    ; --- 4. Inverse Tail-64 RoPE ONLY on Wave 7 (dims 448..511, 1 pair/lane!) ---
    R4_S_CMP_EQ_U32      21, R_IMM(7)
    R4_S_CBRANCH_SCC0    .no_rope
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 3             ; lane * 4
    R4_GLOBAL_LOAD_B32   7, 6, 12, 0                ; freqs[lane]
    R4_V_CVT_F32_U32_E32 10, 20                     ; float(pos)
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     7, R_VSRC(10), 7           ; theta = pos * freqs[lane]
    DSV41_SINCOS_F32     10, 11, 7, 12, 13          ; v10 = cos, v11 = sin
    R4_V_MUL_F32_E32     12, R_VSRC(8), 10
    R4_V_FMAC_F32_E32    12, R_VSRC(9), 11          ; o0 = x0*cos + x1*sin
    R4_V_MUL_F32_E32     13, R_VSRC(9), 10
    R4_V_MUL_F32_E32     14, R_VSRC(8), 11
    R4_V_SUB_F32_E32     13, R_VSRC(13), 14         ; o1 = x1*cos - x0*sin
    R4_V_MOV_B32_E32     8, R_VSRC(12)
    R4_V_MOV_B32_E32     9, R_VSRC(13)

.no_rope:
    ; --- 5. Store output: flat [n_tok,64,512] or grouped [8,n_tok,8,512] ---
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .out_flat
    R4_S_LSHR_B32        30, 19, R_IMM(3)           ; grp = h >> 3
    R4_S_AND_B32         31, 19, R_IMM(7)           ; lh  = h & 7
    R4_S_MUL_I32         30, 30, 15                 ; grp * n_tok
    R4_S_ADD_CO_U32      30, 30, 18                 ; grp * n_tok + tok
    R4_S_LSHL_B32        30, 30, R_IMM(3)           ; * 8
    R4_S_ADD_CO_U32      30, 30, 31                 ; head_slot
    R4_S_BRANCH          .out_store
.out_flat:
    R4_S_MOV_B32         30, 2                      ; tgid = tok*64 + h
.out_store:
    CSM_ADD_PTR_SHL      28, 4, 30, 11, 21          ; s[28:29] = out + head_slot*2048
    R4_GLOBAL_STORE_B64  1, 8, 28, 0
.exit:
    R4_S_ENDPGM
