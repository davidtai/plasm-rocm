; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_logit_sample.asm
; Full-vocab GPU card sampler for Inkling-2-Mini (IK_VOCAB = 200058).
;
; Processes R rows (1 WG of 256 threads per row):
;   - Supports greedy (temp<=0 or top_k==1) and stochastic (temp, top_k,
;     min_p, top_p) filtering over all V <= 200058 logits.
;   - Advances per-row 64-bit SplitMix64 state on GPU for exact inverse-CDF
;     sampling over the full filtered vocabulary.
;   - Outputs exact target probability p(sampled_tok) and p(draft_ids[row])
;     for speculative rejection, plus up to 512 kept (prob, idx) pairs.
;
; LDS layout (3072 bytes):
;   +0x000: red_a[256] (1024 B)
;   +0x400: red_b[256] (1024 B)
;   +0x800: red_c[256] (1024 B)
;
; SampRowMeta (32 B per row):
;   +0x00 u32 sampled_tok, +0x04 f32 sampled_prob, +0x08 f32 draft_prob,
;   +0x0C f32 row_max, +0x10 u32 argmax_id, +0x14 u32 cand_count,
;   +0x18 u32 kept_total, +0x1C f32 z_final
;
; Kernarg (72B):
;   +0x00: u64 out_meta     (SampRowMeta[R], stride 32 B)
;   +0x08: u64 out_prob     (F32[R, 512], stride 2048 B; 0 skips dump)
;   +0x10: u64 out_idx      (U32[R, 512], stride 2048 B; 0 skips dump)
;   +0x18: u64 logits       (F32[R, stride], stride = stride * 4 B)
;   +0x20: u64 rng_states   (U64[R] SplitMix64 states, updated in place; 0 => 0.5)
;   +0x28: u64 draft_ids    (U32[R] queried draft token ids; 0 skips)
;   +0x30: u32 V            (vocab length, clamped to <= 200058)
;   +0x34: u32 stride       (row stride in elements; 0 defaults to V)
;   +0x38: f32 temp         (<= 0.0f => greedy)
;   +0x3C: f32 top_p        (<= 0.0f or >= 1.0f => disabled)
;   +0x40: u32 top_k        (0 => disabled, 1 => greedy)
;   +0x44: f32 min_p        (<= 0.0f => disabled)
; Launch: block_x = 256, grid_x = R * 256, lds_bytes = 3072
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%define IK_VOCAB_MAX        200058
%define F32_LOG2E           0x3FB8AA3B
%define F32_LN2             0x3F317218
%define F32_INV_2P24        0x33800000

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; Scalar IEEE-754 float <-> order-preserving u32 key
; Clobbers s69; assumes s29 = 0x80000000, s30 = 0xFFFFFFFF
%macro S_F2K 2
    R4_S_AND_B32         69, %2, 29
    R4_S_CBRANCH_SCC0    %%pos
    R4_S_XOR_B32         %1, %2, 30
    R4_S_BRANCH          %%done
%%pos:
    R4_S_XOR_B32         %1, %2, 29
%%done:
%endmacro

%macro S_K2F 2
    R4_S_AND_B32         69, %2, 29
    R4_S_CBRANCH_SCC0    %%neg
    R4_S_XOR_B32         %1, %2, 29
    R4_S_BRANCH          %%done
%%neg:
    R4_S_XOR_B32         %1, %2, 30
%%done:
%endmacro

; 64-bit SGPR multiply: (a_lo, a_hi) *= (lit_lo, lit_hi) mod 2^64
; Args: a_lo, a_hi, lit_lo, lit_hi; clobbers s76..s79
%macro S_MUL64_LIT 4
    R4_S_MOV_B32_LIT     76, %3
    R4_S_MOV_B32_LIT     77, %4
    R4_S_MUL_I32         78, %1, 76
    R4_S_MUL_HI_U32      79, %1, 76
    R4_S_MUL_I32         76, %2, 76
    R4_S_MUL_I32         77, %1, 77
    R4_S_ADD_CO_U32      79, 79, 76
    R4_S_ADD_CO_U32      %2, 79, 77
    R4_S_MOV_B32         %1, 78
%endmacro

; 64-bit SGPR xor-right-shift by k (1..31): (a_lo, a_hi) ^= (a >> k)
; Args: a_lo, a_hi, k; clobbers s76..s77
%macro S_XOR_SHR64 3
    R4_S_LSHR_B32        76, %1, R_IMM(%3)
    R4_S_LSHL_B32        77, %2, R_IMM(32 - (%3))
    R4_S_OR_B32          76, 76, 77
    R4_S_LSHR_B32        77, %2, R_IMM(%3)
    R4_S_XOR_B32         %1, %1, 76
    R4_S_XOR_B32         %2, %2, 77
%endmacro

RDNA4_KERNEL_DESC 256, 72, 3072, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_meta, s[6:7]=out_prob, s[8:9]=out_idx, s[10:11]=logits
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=rng, s[14:15]=draft_ids, s16=V, s17=stride, s18=temp, s19=top_p
    R4_S_LOAD_B64        20, 0, 64                  ; s20=top_k, s21=min_p
    R4_S_WAIT_KMCNT      0

    ; Default stride = V if 0; clamp V <= IK_VOCAB_MAX
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .str_ok
    R4_S_MOV_B32         17, 16
.str_ok:
    R4_S_MOV_B32_LIT     69, IK_VOCAB_MAX
    R4_S_CMP_LT_U32      69, 16
    R4_S_CBRANCH_SCC0    .v_ok
    R4_S_MOV_B32         16, 69
.v_ok:

    ; Check whether out_prob and out_idx are both non-null
    R4_S_OR_B32          22, 6, 7
    R4_S_OR_B32          69, 8, 9
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_cand
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_cand
    R4_S_MOV_B32         22, R_IMM(1)
    R4_S_BRANCH          .cand_flag_done
.no_cand:
    R4_S_MOV_B32         22, R_IMM(0)
.cand_flag_done:

    ; Offset per-row pointers
    R4_S_LSHL_B32        69, 2, R_IMM(5)            ; row * 32
    R4_S_ADD_CO_U32      4, 4, 69
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        69, 2, R_IMM(11)           ; row * 2048
    R4_S_ADD_CO_U32      6, 6, 69
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 69
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHL_B32        69, 17, R_IMM(2)           ; stride * 4
    R4_S_MUL_I32         69, 2, 69
    R4_S_ADD_CO_U32      10, 10, 69
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Load draft_tok via vector global_load (never stale K$) if draft_ids != 0, else 0xFFFFFFFF
    R4_S_MOV_B32_LIT     23, 0xFFFFFFFF
    R4_S_OR_B32          69, 14, 15
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC1    .draft_id_done
    R4_S_LSHL_B32        69, 2, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 69
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   8, 7, 14, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 23, 8
.draft_id_done:

    ; Offset rng_states if non-null
    R4_S_OR_B32          69, 12, 13
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC1    .rng_off_done
    R4_S_LSHL_B32        69, 2, R_IMM(3)            ; row * 8
    R4_S_ADD_CO_U32      12, 12, 69
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
.rng_off_done:

    ; Shared constants
    R4_S_MOV_B32_LIT     28, 256
    R4_S_MOV_B32_LIT     29, 0x80000000
    R4_S_MOV_B32_LIT     30, 0xFFFFFFFF
    R4_S_MOV_B32_LIT     31, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     32, 512
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0             ; v6 = tid * 4

    ; =========================================================================
    ; PASS 1: Full-vocab scan -> (row_max, row_argmax, row_min)
    ; =========================================================================
    R4_V_MOV_B32_LIT     1, 0xF1000000              ; v1 = max_val
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = argmax_id
    R4_V_MOV_B32_LIT     3, 0x71000000              ; v3 = min_val
    R4_V_MOV_B32_E32     11, R_VSRC(0)              ; v11 = idx

.p1_lp:
    R4_V_CMP_GT_U32_E32  16, 11                     ; V > idx
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   5, 4, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 11
    R4_V_MIN_NUM_F32_E32 3, R_VSRC(3), 5
    R4_V_ADD_NC_U32_E32  11, 28, 11
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BRANCH          .p1_lp
.p1_done:
    R4_S_MOV_B32         S_EXEC_LO, 50

    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     69, 128
.p1_red:
    R4_V_CMP_GT_U32_E32  69, 0
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_rskip
    R4_V_ADD_NC_U32_E32  7, 69, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    ; Deterministic tie-break: take other if (v8 > v1) || (v8 == v1 && v9 < v2)
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
    R4_S_MOV_B32         51, S_VCC_LO
    R4_V_SUB_F32_E32     12, R_VSRC(8), 1
    R4_V_AND_B32_E32     12, 31, 12
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 12
    R4_S_MOV_B32         55, S_VCC_LO
    R4_V_CMP_LT_U32_E32  R_VSRC(9), 2
    R4_S_AND_B32         55, 55, S_VCC_LO
    R4_S_OR_B32          S_VCC_LO, 51, 55
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 9
    R4_V_MIN_NUM_F32_E32 3, R_VSRC(3), 10
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
.p1_rskip:
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BARRIER
    R4_S_LSHR_B32        69, 69, R_IMM(1)
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p1_red

    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 24, 8                    ; s24 = row_max
    R4_V_READFIRSTLANE_B32 25, 9                    ; s25 = row_argmax
    R4_V_READFIRSTLANE_B32 26, 10                   ; s26 = row_min

    ; Check greedy: temp <= 0.0f or top_k == 1
    R4_V_MOV_B32_E32     1, 18
    R4_V_CMP_LT_F32_E32  R_IMM(0), 1                ; 0.0f < temp
    R4_S_CBRANCH_VCCZ    .greedy_path
    R4_S_CMP_EQ_U32      20, R_IMM(1)
    R4_S_CBRANCH_SCC1    .greedy_path
    R4_S_BRANCH          .stoch_path

.greedy_path:
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .greedy_done
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, 25                      ; sampled_tok = argmax
    R4_V_MOV_B32_E32     9, R_F1                    ; sampled_prob = 1.0f
    R4_V_MOV_B32_E32     10, R_IMM(0)               ; draft_prob = 0.0f
    R4_S_CMP_EQ_U32      23, 25
    R4_S_CBRANCH_SCC0    .gd_p_ok
    R4_V_MOV_B32_E32     10, R_F1                   ; draft_prob = 1.0f
.gd_p_ok:
    R4_V_MOV_B32_E32     11, 24                     ; row_max
    R4_V_MOV_B32_E32     12, R_IMM(1)               ; cand_count = 1
    R4_GLOBAL_STORE_B32  7, 8,  4, 0
    R4_GLOBAL_STORE_B32  7, 9,  4, 4
    R4_GLOBAL_STORE_B32  7, 10, 4, 8
    R4_GLOBAL_STORE_B32  7, 11, 4, 12
    R4_GLOBAL_STORE_B32  7, 8,  4, 16               ; argmax_id
    R4_GLOBAL_STORE_B32  7, 12, 4, 20               ; cand_count
    R4_GLOBAL_STORE_B32  7, 12, 4, 24               ; kept_total
    R4_GLOBAL_STORE_B32  7, 9,  4, 28               ; z_final = 1.0f
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .greedy_done
    R4_GLOBAL_STORE_B32  7, 9,  6, 0                ; out_prob[0] = 1.0f
    R4_GLOBAL_STORE_B32  7, 8,  8, 0                ; out_idx[0]  = argmax
.greedy_done:
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_ENDPGM

    ; =========================================================================
    ; STOCHASTIC PATH: inv_temp_log2e = (1.0f / temp) * log2(e) -> s27
    ; =========================================================================
.stoch_path:
    R4_V_RCP_F32_E32     1, 18
    R4_V_MUL_F32_LIT     1, F32_LOG2E, 1
    R4_V_READFIRSTLANE_B32 27, 1                    ; s27 = (1/temp) * log2(e)

    ; Default pre-nucleus filter: tau_pre = row_min, eq_quota_pre = V
    R4_S_MOV_B32         65, 26                     ; s65 = tau_pre
    R4_S_MOV_B32         66, 16                     ; s66 = eq_quota_pre

    ; --- Step 2a: top_k filter (if 0 < top_k < V) ---
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .topk_done
    R4_S_CMP_LT_U32      20, 16
    R4_S_CBRANCH_SCC0    .topk_done

    S_F2K                52, 26                     ; s52 = lo = f2k(row_min)
    S_F2K                53, 24                     ; s53 = hi = f2k(row_max)
    R4_S_MOV_B32         54, R_IMM(0)               ; s54 = iter

.tk_lp:
    R4_S_CMP_GE_U32      52, 53
    R4_S_CBRANCH_SCC1    .tk_fin
    R4_S_SUB_CO_U32      55, 53, 52                 ; diff = hi - lo
    R4_S_CMP_GE_U32      55, R_IMM(2)
    R4_S_CBRANCH_SCC0    .tk_fin

    R4_S_LSHR_B32        69, 55, R_IMM(2)
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tk_step_ok
    R4_S_ADD_CO_U32      56, 52, R_IMM(1)
    R4_S_MOV_B32         57, 56
    R4_S_SUB_CO_U32      58, 53, R_IMM(1)
    R4_S_BRANCH          .tk_q_ok
.tk_step_ok:
    R4_S_ADD_CO_U32      56, 52, 69
    R4_S_ADD_CO_U32      57, 56, 69
    R4_S_ADD_CO_U32      58, 57, 69
.tk_q_ok:
    S_K2F                59, 56                     ; f1
    S_K2F                60, 57                     ; f2
    S_K2F                61, 58                     ; f3

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_VSRC(0)
.tk_scan:
    R4_V_CMP_GT_U32_E32  16, 11
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tk_s_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   5, 4, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_LT_F32_E32  59, 5
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 7
    R4_V_CMP_LT_F32_E32  60, 5
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 7
    R4_V_CMP_LT_F32_E32  61, 5
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 3
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 7
    R4_V_ADD_NC_U32_E32  11, 28, 11
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BRANCH          .tk_scan
.tk_s_done:
    R4_S_MOV_B32         S_EXEC_LO, 50

    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32_LIT     69, 128
.tk_red:
    R4_V_CMP_GT_U32_E32  69, 0
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tk_rskip
    R4_V_ADD_NC_U32_E32  7, 69, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 8
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 9
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
.tk_rskip:
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BARRIER
    R4_S_LSHR_B32        69, 69, R_IMM(1)
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tk_red

    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 62, 8                    ; c1
    R4_V_READFIRSTLANE_B32 63, 9                    ; c2
    R4_V_READFIRSTLANE_B32 64, 10                   ; c3

    R4_S_CMP_GE_U32      64, 20                     ; c3 >= top_k
    R4_S_CBRANCH_SCC0    .tk_chk2
    R4_S_MOV_B32         52, 58                     ; lo = q3
    R4_S_BRANCH          .tk_nxt
.tk_chk2:
    R4_S_CMP_GE_U32      63, 20                     ; c2 >= top_k
    R4_S_CBRANCH_SCC0    .tk_chk1
    R4_S_MOV_B32         52, 57                     ; lo = q2
    R4_S_MOV_B32         53, 58                     ; hi = q3
    R4_S_BRANCH          .tk_nxt
.tk_chk1:
    R4_S_CMP_GE_U32      62, 20                     ; c1 >= top_k
    R4_S_CBRANCH_SCC0    .tk_lo1
    R4_S_MOV_B32         52, 56                     ; lo = q1
    R4_S_MOV_B32         53, 57                     ; hi = q2
    R4_S_BRANCH          .tk_nxt
.tk_lo1:
    R4_S_MOV_B32         53, 56                     ; hi = q1
.tk_nxt:
    R4_S_ADD_CO_U32      54, 54, R_IMM(1)
    R4_S_CMP_LT_U32      54, R_IMM(16)
    R4_S_CBRANCH_SCC1    .tk_lp

.tk_fin:
    ; Resolve hi - lo <= 1: check count(val > k2f(lo))
    S_K2F                59, 52
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_VSRC(0)
.tk_chk_lp:
    R4_V_CMP_GT_U32_E32  16, 11
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tk_chk_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   5, 4, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_LT_F32_E32  59, 5
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 7
    R4_V_ADD_NC_U32_E32  11, 28, 11
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BRANCH          .tk_chk_lp
.tk_chk_done:
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_DS_STORE_B32      6, 1, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32_LIT     69, 128
.tk_cred:
    R4_V_CMP_GT_U32_E32  69, 0
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tk_crskip
    R4_V_ADD_NC_U32_E32  7, 69, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 8
    R4_DS_STORE_B32      6, 1, 0
    R4_S_WAIT_DSCNT      0
.tk_crskip:
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BARRIER
    R4_S_LSHR_B32        69, 69, R_IMM(1)
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tk_cred

    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       8, 7, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 62, 8                    ; c_lo = count(val > k2f(lo))
    R4_S_CMP_LT_U32      62, 20                     ; c_lo < top_k -> tau_k = k2f(lo)
    R4_S_CBRANCH_SCC1    .tk_use_lo
    S_K2F                65, 53                     ; tau_pre = k2f(hi)
    R4_S_BRANCH          .tk_set_quota
.tk_use_lo:
    R4_S_MOV_B32         65, 59                     ; tau_pre = k2f(lo)
.tk_set_quota:
    ; eq_quota_pre computed accurately in Step 2c from cnt_gt
    R4_S_MOV_B32         66, 20                     ; temporary marker: clamp to top_k - cnt_gt
.topk_done:

    ; --- Step 2b: min_p threshold tau_m = row_max + temp * ln(min_p) ---
    R4_V_MOV_B32_E32     1, 21
    R4_V_CMP_LT_F32_E32  R_IMM(0), 1                ; 0.0f < min_p
    R4_S_CBRANCH_VCCZ    .minp_done
    R4_V_MIN_NUM_F32_E32 1, R_F1, 1                 ; min(1.0f, min_p)
    R4_V_LOG_F32_E32     1, R_VSRC(1)               ; log2(min_p)
    R4_V_MUL_F32_LIT     1, F32_LN2, 1              ; ln(min_p)
    R4_V_MUL_F32_E32     1, 18, 1                   ; temp * ln(min_p)
    R4_V_ADD_F32_E32     1, 24, 1                   ; tau_m = row_max + temp*ln(min_p)
    R4_V_MIN_NUM_F32_E32 1, 24, 1                   ; clamp <= row_max
    R4_V_CMP_LT_F32_E32  65, 1                      ; tau_pre < tau_m
    R4_S_CBRANCH_VCCZ    .minp_done
    R4_V_READFIRSTLANE_B32 65, 1                    ; tau_pre = tau_m
    R4_S_MOV_B32         66, 16                     ; min_p is tighter than top_k -> eq_quota = V
.minp_done:

    ; --- Step 2c: Compute Z_pre, cnt_gt_pre, cnt_eq_pre at tau_pre (s65) ---
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = Z_gt (f32)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = cnt_gt (u32)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = cnt_eq (u32)
    R4_V_MOV_B32_E32     11, R_VSRC(0)
.zpre_lp:
    R4_V_CMP_GT_U32_E32  16, 11
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .zpre_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   5, 4, 10, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_LT_F32_E32  65, 5                      ; tau_pre < val
    R4_V_SUBREV_F32_E32  14, 24, 5                  ; val - row_max
    R4_V_MUL_F32_E32     14, 27, 14
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_ADD_F32_E32     15, R_VSRC(1), 14
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 15
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 7

    R4_V_SUB_F32_E32     14, 65, 5
    R4_V_AND_B32_E32     14, 31, 14
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 14
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 3
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 7

    R4_V_ADD_NC_U32_E32  11, 28, 11
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BRANCH          .zpre_lp
.zpre_done:
    R4_S_MOV_B32         S_EXEC_LO, 50

    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32_LIT     69, 128
.zpre_red:
    R4_V_CMP_GT_U32_E32  69, 0
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .zpre_rskip
    R4_V_ADD_NC_U32_E32  7, 69, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 8
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 9
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
.zpre_rskip:
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BARRIER
    R4_S_LSHR_B32        69, 69, R_IMM(1)
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC0    .zpre_red

    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 62, 8                    ; s62 = Z_gt_pre
    R4_V_READFIRSTLANE_B32 63, 9                    ; s63 = cnt_gt_pre
    R4_V_READFIRSTLANE_B32 64, 10                   ; s64 = cnt_eq_pre

    ; Compute n_eq_take = min(cnt_eq_pre, eq_quota_pre_remaining)
    ; If s66 < V (came from top_k), remaining = max(0, top_k - cnt_gt_pre)
    R4_S_CMP_LT_U32      66, 16
    R4_S_CBRANCH_SCC0    .eq_pre_all
    R4_S_CMP_LT_U32      63, 66
    R4_S_CBRANCH_SCC1    .eq_pre_sub
    R4_S_MOV_B32         66, R_IMM(0)
    R4_S_BRANCH          .eq_pre_clamp
.eq_pre_sub:
    R4_S_SUB_CO_U32      66, 66, 63
    R4_S_BRANCH          .eq_pre_clamp
.eq_pre_all:
    R4_S_MOV_B32         66, 64
.eq_pre_clamp:
    R4_S_CMP_LT_U32      64, 66
    R4_S_CBRANCH_SCC0    .eq_pre_ok
    R4_S_MOV_B32         66, 64                     ; s66 = n_eq_take
.eq_pre_ok:

    ; w_tau_pre = exp((tau_pre - row_max) / temp) -> s37
    R4_V_MOV_B32_E32     1, 65
    R4_V_SUBREV_F32_E32  1, 24, 1
    R4_V_MUL_F32_E32     1, 27, 1
    R4_V_EXP_F32_E32     1, R_VSRC(1)
    R4_V_READFIRSTLANE_B32 37, 1                    ; s37 = w_tau

    ; Z_pre = Z_gt_pre + float(n_eq_take) * w_tau -> s67
    R4_V_CVT_F32_U32_E32 2, 66
    R4_V_MUL_F32_E32     2, R_VSRC(1), 2
    R4_V_ADD_F32_E32     2, 62, 2
    R4_V_READFIRSTLANE_B32 67, 2                    ; s67 = Z_pre

    ; Default final state = pre-nucleus state
    R4_S_MOV_B32         33, 65                     ; tau_cut = tau_pre
    R4_S_MOV_B32         34, 66                     ; eq_quota = n_eq_take
    R4_S_MOV_B32         35, 67                     ; z_final = Z_pre
    R4_S_ADD_CO_U32      38, 63, 66                 ; kept_total = cnt_gt + n_eq_take

    ; --- Step 2d: top_p nucleus cutoff (if 0.0f < top_p < 1.0f) ---
    R4_V_MOV_B32_E32     1, 19
    R4_V_CMP_LT_F32_E32  R_IMM(0), 1                ; 0 < top_p
    R4_S_CBRANCH_VCCZ    .topp_done
    R4_V_CMP_GT_F32_E32  R_F1, 1                    ; 1.0f > top_p
    R4_S_CBRANCH_VCCZ    .topp_done

    ; mass_target = top_p * Z_pre -> s68
    R4_V_MUL_F32_E32     1, 67, 1
    R4_V_READFIRSTLANE_B32 68, 1                    ; s68 = mass_target

    ; Check if Z_gt_pre < mass_target (nucleus ends at tau_pre)
    R4_V_MOV_B32_E32     2, 62
    R4_V_CMP_LT_F32_E32  R_VSRC(2), 1               ; Z_gt_pre < mass_target
    R4_S_CBRANCH_VCCZ    .tp_search

    ; Keep all cnt_gt_pre plus enough eq tokens at tau_pre to reach mass_target
    R4_V_SUB_F32_E32     3, R_VSRC(1), 2            ; need_mass = mass_target - Z_gt_pre
    R4_V_RCP_F32_E32     4, 37                      ; 1 / w_tau
    R4_V_MUL_F32_E32     4, R_VSRC(3), 4
    R4_V_CVT_I32_F32_E32 5, R_VSRC(4)               ; n = floor(need_mass / w_tau)
    R4_V_CVT_F32_U32_E32 7, R_VSRC(5)
    R4_V_MUL_F32_E32     7, 37, 7                   ; float(n) * w_tau
    R4_V_CMP_LT_F32_E32  R_VSRC(7), 3               ; float(n)*w_tau < need_mass -> n++
    R4_V_ADD_NC_U32_E32  8, R_IMM(1), 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 8
    R4_V_READFIRSTLANE_B32 34, 5
    ; Ensure at least 1 total token and <= n_eq_take
    R4_S_CMP_EQ_U32      63, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tp_atpre_nz
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tp_atpre_nz
    R4_S_MOV_B32         34, R_IMM(1)
.tp_atpre_nz:
    R4_S_CMP_LT_U32      66, 34
    R4_S_CBRANCH_SCC0    .tp_atpre_cl
    R4_S_MOV_B32         34, 66
.tp_atpre_cl:
    R4_V_CVT_F32_U32_E32 2, 34
    R4_V_MUL_F32_E32     2, 37, 2
    R4_V_ADD_F32_E32     2, 62, 2
    R4_V_READFIRSTLANE_B32 35, 2                    ; z_final
    R4_S_ADD_CO_U32      38, 63, 34                 ; kept_total
    R4_S_BRANCH          .topp_done

.tp_search:
    ; 4-ary binary search over [f2k(tau_pre), f2k(row_max)] for sum(w > f) >= mass_target
    S_F2K                52, 65                     ; lo = f2k(tau_pre)
    S_F2K                53, 24                     ; hi = f2k(row_max)
    R4_S_MOV_B32         54, R_IMM(0)

.tp_lp:
    R4_S_CMP_GE_U32      52, 53
    R4_S_CBRANCH_SCC1    .tp_fin
    R4_S_SUB_CO_U32      55, 53, 52
    R4_S_CMP_GE_U32      55, R_IMM(2)
    R4_S_CBRANCH_SCC0    .tp_fin

    R4_S_LSHR_B32        69, 55, R_IMM(2)
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tp_step_ok
    R4_S_ADD_CO_U32      56, 52, R_IMM(1)
    R4_S_MOV_B32         57, 56
    R4_S_SUB_CO_U32      58, 53, R_IMM(1)
    R4_S_BRANCH          .tp_q_ok
.tp_step_ok:
    R4_S_ADD_CO_U32      56, 52, 69
    R4_S_ADD_CO_U32      57, 56, 69
    R4_S_ADD_CO_U32      58, 57, 69
.tp_q_ok:
    S_K2F                59, 56                     ; f1
    S_K2F                60, 57                     ; f2
    S_K2F                61, 58                     ; f3

    R4_V_MOV_B32_E32     1, R_IMM(0)                ; s1
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; s2
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; s3
    R4_V_MOV_B32_E32     11, R_VSRC(0)
.tp_scan:
    R4_V_CMP_GT_U32_E32  16, 11
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tp_s_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   5, 4, 10, 0
    R4_S_WAIT_LOADCNT    0

    ; Only compute exp when val > f1 (since f1 <= f2 <= f3)
    R4_V_CMP_LT_F32_E32  59, 5
    R4_S_AND_SAVEEXEC_B32 51, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tp_skip_w
    R4_V_SUBREV_F32_E32  14, 24, 5
    R4_V_MUL_F32_E32     14, 27, 14
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_ADD_F32_E32     1, R_VSRC(1), 14
    R4_V_CMP_LT_F32_E32  60, 5
    R4_V_ADD_F32_E32     15, R_VSRC(2), 14
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 15
    R4_V_CMP_LT_F32_E32  61, 5
    R4_V_ADD_F32_E32     15, R_VSRC(3), 14
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 15
.tp_skip_w:
    R4_S_MOV_B32         S_EXEC_LO, 51
    R4_V_ADD_NC_U32_E32  11, 28, 11
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BRANCH          .tp_scan
.tp_s_done:
    R4_S_MOV_B32         S_EXEC_LO, 50

    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32_LIT     69, 128
.tp_red:
    R4_V_CMP_GT_U32_E32  69, 0
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tp_rskip
    R4_V_ADD_NC_U32_E32  7, 69, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 9
    R4_V_ADD_F32_E32     3, R_VSRC(3), 10
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
.tp_rskip:
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BARRIER
    R4_S_LSHR_B32        69, 69, R_IMM(1)
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tp_red

    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 62, 8                    ; s1
    R4_V_READFIRSTLANE_B32 63, 9                    ; s2
    R4_V_READFIRSTLANE_B32 64, 10                   ; s3

    ; Branch on s3, s2, s1 >= mass_target (s68): note !(s < mass_target)
    R4_V_MOV_B32_E32     1, 68
    R4_V_CMP_LT_F32_E32  R_VSRC(10), 1              ; s3 < mass_target?
    R4_S_CBRANCH_VCCNZ   .tp_chk2
    R4_S_MOV_B32         52, 58                     ; lo = q3
    R4_S_BRANCH          .tp_nxt
.tp_chk2:
    R4_V_CMP_LT_F32_E32  R_VSRC(9), 1               ; s2 < mass_target?
    R4_S_CBRANCH_VCCNZ   .tp_chk1
    R4_S_MOV_B32         52, 57
    R4_S_MOV_B32         53, 58
    R4_S_BRANCH          .tp_nxt
.tp_chk1:
    R4_V_CMP_LT_F32_E32  R_VSRC(8), 1               ; s1 < mass_target?
    R4_S_CBRANCH_VCCNZ   .tp_lo1
    R4_S_MOV_B32         52, 56
    R4_S_MOV_B32         53, 57
    R4_S_BRANCH          .tp_nxt
.tp_lo1:
    R4_S_MOV_B32         53, 56
.tp_nxt:
    R4_S_ADD_CO_U32      54, 54, R_IMM(1)
    R4_S_CMP_LT_U32      54, R_IMM(16)
    R4_S_CBRANCH_SCC1    .tp_lp

.tp_fin:
    ; Resolve hi - lo <= 1: measure S_gt, cnt_gt, cnt_eq at k2f(hi)
    ; Invariant: S(hi) < mass_target <= S(lo), so tau_cut = k2f(hi) if hi == lo+1
    ; (or k2f(lo) if S(lo) < mass_target). Check S(lo) first.
    S_K2F                33, 53                     ; candidate tau_cut = k2f(hi)
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; Z_gt(tau_cut)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; cnt_gt(tau_cut)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; cnt_eq(tau_cut)
    R4_V_MOV_B32_E32     11, R_VSRC(0)
.tp_fscan:
    R4_V_CMP_GT_U32_E32  16, 11
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tp_fdone
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   5, 4, 10, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_LT_F32_E32  33, 5
    R4_S_AND_SAVEEXEC_B32 51, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tp_f_nogt
    R4_V_SUBREV_F32_E32  14, 24, 5
    R4_V_MUL_F32_E32     14, 27, 14
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_ADD_F32_E32     1, R_VSRC(1), 14
    R4_V_ADD_NC_U32_E32  2, R_IMM(1), 2
.tp_f_nogt:
    R4_S_MOV_B32         S_EXEC_LO, 51

    R4_V_SUB_F32_E32     14, 33, 5
    R4_V_AND_B32_E32     14, 31, 14
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 14
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 3
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 7

    R4_V_ADD_NC_U32_E32  11, 28, 11
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BRANCH          .tp_fscan
.tp_fdone:
    R4_S_MOV_B32         S_EXEC_LO, 50

    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32_LIT     69, 128
.tp_fred:
    R4_V_CMP_GT_U32_E32  69, 0
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tp_frskip
    R4_V_ADD_NC_U32_E32  7, 69, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 8
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 9
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
.tp_frskip:
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BARRIER
    R4_S_LSHR_B32        69, 69, R_IMM(1)
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tp_fred

    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 62, 8                    ; S_gt
    R4_V_READFIRSTLANE_B32 63, 9                    ; cnt_gt
    R4_V_READFIRSTLANE_B32 64, 10                   ; cnt_eq

    ; w_tau = exp((tau_cut - row_max) / temp) -> s37
    R4_V_MOV_B32_E32     1, 33
    R4_V_SUBREV_F32_E32  1, 24, 1
    R4_V_MUL_F32_E32     1, 27, 1
    R4_V_EXP_F32_E32     1, R_VSRC(1)
    R4_V_READFIRSTLANE_B32 37, 1

    ; need_mass = max(0, mass_target - S_gt); eq_quota = ceil(need_mass / w_tau)
    R4_V_MOV_B32_E32     2, 68
    R4_V_SUB_F32_E32     3, R_VSRC(2), 8            ; mass_target - S_gt
    R4_V_MAX_NUM_F32_E32 3, R_IMM(0), 3
    R4_V_RCP_F32_E32     4, R_VSRC(1)
    R4_V_MUL_F32_E32     4, R_VSRC(3), 4
    R4_V_CVT_I32_F32_E32 5, R_VSRC(4)
    R4_V_CVT_F32_U32_E32 7, R_VSRC(5)
    R4_V_MUL_F32_E32     7, R_VSRC(1), 7
    R4_V_CMP_LT_F32_E32  R_VSRC(7), 3
    R4_V_ADD_NC_U32_E32  9, R_IMM(1), 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 9
    R4_V_READFIRSTLANE_B32 34, 5
    R4_S_CMP_EQ_U32      63, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tp_fnz
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tp_fnz
    R4_S_MOV_B32         34, R_IMM(1)
.tp_fnz:
    R4_S_CMP_LT_U32      64, 34
    R4_S_CBRANCH_SCC0    .tp_fcl
    R4_S_MOV_B32         34, 64
.tp_fcl:
    R4_V_CVT_F32_U32_E32 2, 34
    R4_V_MUL_F32_E32     2, 37, 2
    R4_V_ADD_F32_E32     2, 62, 2
    R4_V_READFIRSTLANE_B32 35, 2                    ; z_final
    R4_S_ADD_CO_U32      38, 63, 34                 ; kept_total
.topp_done:

    ; Compute inv_z_final = 1.0f / z_final -> s36
    R4_V_RCP_F32_E32     1, 35
    R4_V_READFIRSTLANE_B32 36, 1

    ; Pigeonhole top-512 candidate dump threshold:
    ;   kept_total <= 512: s47=0, s46=-1.0f (dump all kept tokens)
    ;   kept_total >  512: s47=1, s46=z_final/512 (<=511 tokens have w > s46)
    R4_S_MOV_B32         47, R_IMM(0)
    R4_S_MOV_B32_LIT     46, 0xBF800000             ; -1.0f
    R4_S_CMP_LT_U32      32, 38                     ; 512 < kept_total?
    R4_S_CBRANCH_SCC0    .dump_thr_ok
    R4_S_MOV_B32         47, R_IMM(1)
    R4_V_MUL_F32_LIT     1, 0x3B000000, 35          ; z_final * (1/512)
    R4_V_READFIRSTLANE_B32 46, 1
.dump_thr_ok:

    ; =========================================================================
    ; SplitMix64 PRNG draw -> u_target = u * z_final (s39)
    ; =========================================================================
    R4_S_OR_B32          69, 12, 13
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC1    .rng_default

    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_GLOBAL_LOAD_B64   8, 7, 12, 0                ; v8 = lo, v9 = hi (bypass K$)
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 70, 8
    R4_V_READFIRSTLANE_B32 71, 9
    R4_S_MOV_B32_LIT     72, 0x7F4A7C15
    R4_S_MOV_B32_LIT     73, 0x9E3779B9
    R4_S_ADD_CO_U32      70, 70, 72
    R4_S_ADD_CO_CI_U32   71, 71, 73

    ; Store updated rng_states[row] from thread 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .rng_st_skip
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, 70
    R4_V_MOV_B32_E32     9, 71
    R4_GLOBAL_STORE_B32  7, 8, 12, 0
    R4_GLOBAL_STORE_B32  7, 9, 12, 4
.rng_st_skip:
    R4_S_MOV_B32         S_EXEC_LO, 50

    ; SplitMix64 finalizer on (s74, s75)
    R4_S_MOV_B32         74, 70
    R4_S_MOV_B32         75, 71
    S_XOR_SHR64          74, 75, 30
    S_MUL64_LIT          74, 75, 0x1CE4E5B9, 0xBF58476D
    S_XOR_SHR64          74, 75, 27
    S_MUL64_LIT          74, 75, 0x133111EB, 0x94D049BB
    S_XOR_SHR64          74, 75, 31

    ; u = float(z_hi >> 8) * 2^-24 in [0, 1)
    R4_S_LSHR_B32        76, 75, R_IMM(8)
    R4_V_CVT_F32_U32_E32 1, 76
    R4_V_MUL_F32_LIT     1, F32_INV_2P24, 1
    R4_V_MUL_F32_E32     1, 35, 1
    R4_V_READFIRSTLANE_B32 39, 1                    ; s39 = u_target
    R4_S_BRANCH          .rng_done
.rng_default:
    R4_V_MOV_B32_E32     1, 35
    R4_V_MUL_F32_E32     1, R_F05, 1
    R4_V_READFIRSTLANE_B32 39, 1
.rng_done:

    ; =========================================================================
    ; PASS 3a: Per-thread (cnt_gt, cnt_eq, w_gt) + 8-step Hillis-Steele scan
    ; =========================================================================
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; my_cnt_gt
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; my_cnt_eq
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; my_w_gt
    R4_V_MOV_B32_E32     11, R_VSRC(0)
.p3a_lp:
    R4_V_CMP_GT_U32_E32  16, 11
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3a_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   5, 4, 10, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_LT_F32_E32  33, 5
    R4_S_AND_SAVEEXEC_B32 51, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3a_nogt
    R4_V_SUBREV_F32_E32  14, 24, 5
    R4_V_MUL_F32_E32     14, 27, 14
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_ADD_F32_E32     3, R_VSRC(3), 14
    R4_V_CMP_LT_F32_E32  46, 14                     ; w > w_dump_min?
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 7
.p3a_nogt:
    R4_S_MOV_B32         S_EXEC_LO, 51

    R4_V_SUB_F32_E32     14, 33, 5
    R4_V_AND_B32_E32     14, 31, 14
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 14
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 7

    R4_V_ADD_NC_U32_E32  11, 28, 11
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BRANCH          .p3a_lp
.p3a_done:
    R4_S_MOV_B32         S_EXEC_LO, 50

    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32         69, R_IMM(1)
.scan_lp:
    R4_DS_LOAD_B32       8, 6, 0
    R4_DS_LOAD_B32       9, 6, 1024
    R4_DS_LOAD_B32       10, 6, 2048
    R4_S_WAIT_DSCNT      0
    R4_S_SUB_CO_U32      55, R_IMM(0), 69
    R4_V_CMP_LE_U32_E32  69, 0
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .scan_sk
    R4_V_ADD_NC_U32_E32  7, 55, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       11, 7, 0
    R4_DS_LOAD_B32       12, 7, 1024
    R4_DS_LOAD_B32       13, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  8, R_VSRC(8), 11
    R4_V_ADD_NC_U32_E32  9, R_VSRC(9), 12
    R4_V_ADD_F32_E32     10, R_VSRC(10), 13
.scan_sk:
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BARRIER
    R4_DS_STORE_B32      6, 8, 0
    R4_DS_STORE_B32      6, 9, 1024
    R4_DS_STORE_B32      6, 10, 2048
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_LSHL_B32        69, 69, R_IMM(1)
    R4_S_CMP_LT_U32      69, 28
    R4_S_CBRANCH_SCC1    .scan_lp

    ; Keep inclusive w_gt for this thread in v16
    R4_DS_LOAD_B32       16, 6, 2048

    ; Read totals from lds[255]
    R4_V_MOV_B32_LIT     7, 255 * 4
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 40, 8                    ; s40 = tot_gt
    R4_V_READFIRSTLANE_B32 41, 9                    ; s41 = tot_eq
    R4_V_READFIRSTLANE_B32 42, 10                   ; s42 = tot_w_gt

    ; Exclusive offsets: v1 = off_gt, v2 = off_eq, v3 = excl_w_gt
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_V_CMP_LT_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exc_z
    R4_V_ADD_NC_U32_E32  7, 30, 0                   ; tid - 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       1, 7, 0
    R4_DS_LOAD_B32       2, 7, 1024
    R4_DS_LOAD_B32       3, 7, 2048
    R4_S_WAIT_DSCNT      0
.exc_z:
    R4_S_MOV_B32         S_EXEC_LO, 50

    ; Clamp eq_quota <= tot_eq; preserve true kept_total when dump_filtered==1
    R4_S_CMP_LT_U32      41, 34
    R4_S_CBRANCH_SCC0    .eq_fin_ok
    R4_S_MOV_B32         34, 41
.eq_fin_ok:
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC0    .cc_filtered
    R4_S_ADD_CO_U32      38, 40, 34                 ; kept_total
    R4_S_MOV_B32         45, 38
    R4_S_BRANCH          .cc_clamp
.cc_filtered:
    R4_S_MOV_B32         45, 40                     ; cand_count = dumped head count (<= 511)
.cc_clamp:
    R4_S_CMP_LT_U32      45, 32
    R4_S_CBRANCH_SCC1    .cc_ok
    R4_S_MOV_B32         45, 32
.cc_ok:

    ; Determine sampling mode: win_mode=0 if u_target < tot_w_gt else 1 (in eq group)
    R4_S_MOV_B32         43, R_IMM(0)
    R4_S_MOV_B32         44, R_IMM(0)
    R4_V_MOV_B32_E32     7, 39                      ; u_target
    R4_V_MOV_B32_E32     8, 42                      ; tot_w_gt
    R4_V_CMP_LT_F32_E32  R_VSRC(7), 8               ; u_target < tot_w_gt?
    R4_S_CBRANCH_VCCNZ   .mode_gt
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .mode_gt                   ; no eq tokens -> clamp into gt
    R4_S_MOV_B32         43, R_IMM(1)
    R4_V_SUB_F32_E32     7, R_VSRC(7), 8            ; u_target - tot_w_gt
    R4_V_MAX_NUM_F32_E32 7, R_IMM(0), 7
    R4_V_RCP_F32_E32     8, 37
    R4_V_MUL_F32_E32     7, R_VSRC(7), 8
    R4_V_CVT_I32_F32_E32 7, R_VSRC(7)
    R4_V_READFIRSTLANE_B32 44, 7
    R4_S_SUB_CO_U32      69, 34, R_IMM(1)
    R4_S_CMP_LT_U32      69, 44
    R4_S_CBRANCH_SCC0    .mode_done
    R4_S_MOV_B32         44, 69
    R4_S_BRANCH          .mode_done
.mode_gt:
    ; Mark thread owning [excl_w_gt, incl_w_gt) covering u_target in v17 (0 or 1)
    R4_V_MOV_B32_E32     7, 39
    R4_V_CMP_GT_F32_E32  R_VSRC(3), 7               ; excl_w > u_target?
    R4_S_MOV_B32         51, S_VCC_LO               ; bad_lo
    R4_V_CMP_LT_F32_E32  R_VSRC(7), 16              ; u_target < incl_w?
    R4_S_AND_NOT1_B32    S_VCC_LO, S_VCC_LO, 51     ; (excl_w <= u_target) && (u_target < incl_w)
    R4_V_MOV_B32_E32     8, R_IMM(1)
    R4_V_CNDMASK_B32_E32 17, R_IMM(0), 8
    R4_S_BRANCH          .mode_ready
.mode_done:
    R4_V_MOV_B32_E32     17, R_IMM(0)
.mode_ready:

    ; Initialize LDS result slots [0]=sampled_tok, [4]=sampled_prob, [8]=draft_prob
    R4_S_BARRIER
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .init_res_skip
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, 25                      ; fallback sampled_tok = row_argmax
    R4_V_MOV_B32_E32     9, 36                      ; fallback sampled_prob = inv_z_final
    R4_V_MOV_B32_E32     10, R_IMM(0)               ; draft_prob = 0.0f
    R4_DS_STORE_B32      7, 8, 0
    R4_DS_STORE_B32      7, 9, 4
    R4_DS_STORE_B32      7, 10, 8
    R4_S_WAIT_DSCNT      0
.init_res_skip:
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BARRIER

    ; =========================================================================
    ; PASS 3b: Emit candidates, locate sampled_tok, record exact draft_prob
    ; =========================================================================
    ; v18 = win_found (0/1), v19 = last_gt_idx, v20 = last_gt_prob, v21 = running cum_w
    R4_V_MOV_B32_E32     18, R_IMM(0)
    R4_V_MOV_B32_E32     19, 25
    R4_V_MOV_B32_E32     20, 36
    R4_V_MOV_B32_E32     21, R_VSRC(3)              ; running cum_w = excl_w_gt
    R4_V_MOV_B32_E32     11, R_VSRC(0)

.p3b_lp:
    R4_V_CMP_GT_U32_E32  16, 11
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   5, 4, 10, 0
    R4_S_WAIT_LOADCNT    0

    ; Branch 1: val > tau_cut
    R4_V_CMP_LT_F32_E32  33, 5
    R4_S_AND_SAVEEXEC_B32 51, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_no_gt

    R4_V_SUBREV_F32_E32  14, 24, 5
    R4_V_MUL_F32_E32     14, 27, 14
    R4_V_EXP_F32_E32     14, R_VSRC(14)             ; v14 = w
    R4_V_MUL_F32_E32     15, 36, 14                 ; v15 = prob = w / z_final

    ; Candidate dump if has_cand_out && w > w_dump_min && off_gt < 512
    R4_V_CMP_LT_F32_E32  46, 14                     ; w > w_dump_min?
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_gt_nodump
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p3b_gt_inc
    R4_V_CMP_GT_U32_E32  32, 1                      ; 512 > off_gt
    R4_S_AND_SAVEEXEC_B32 56, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_gt_dskip
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 1
    R4_GLOBAL_STORE_B32  7, 15, 6, 0
    R4_GLOBAL_STORE_B32  7, 11, 8, 0
.p3b_gt_dskip:
    R4_S_MOV_B32         S_EXEC_LO, 56
.p3b_gt_inc:
    R4_V_ADD_NC_U32_E32  1, R_IMM(1), 1
.p3b_gt_nodump:
    R4_S_MOV_B32         S_EXEC_LO, 55

    ; Record exact draft_prob if idx == draft_tok
    R4_V_CMP_EQ_U32_E32  23, 11
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_gt_ndp
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_STORE_B32      7, 15, 8
.p3b_gt_ndp:
    R4_S_MOV_B32         S_EXEC_LO, 55

    ; Advance running cum_w for winning thread (v17 == 1)
    R4_V_ADD_F32_E32     21, R_VSRC(21), 14
    R4_V_MOV_B32_E32     19, R_VSRC(11)             ; track last gt token in this thread
    R4_V_MOV_B32_E32     20, R_VSRC(15)
    R4_V_CMP_EQ_U32_E32  R_IMM(1), 17               ; v17 == 1
    R4_S_MOV_B32         55, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 18               ; !win_found
    R4_S_AND_B32         55, 55, S_VCC_LO
    R4_V_CMP_LT_F32_E32  39, 21                     ; u_target < cum_w
    R4_S_AND_B32         S_VCC_LO, 55, S_VCC_LO
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_gt_nwin
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_STORE_B32      7, 11, 0
    R4_DS_STORE_B32      7, 15, 4
    R4_V_MOV_B32_E32     18, R_IMM(1)
.p3b_gt_nwin:
    R4_S_MOV_B32         S_EXEC_LO, 55

.p3b_no_gt:
    R4_S_MOV_B32         S_EXEC_LO, 51

    ; Branch 2: val == tau_cut && off_eq < eq_quota
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p3b_next
    R4_V_SUB_F32_E32     14, 33, 5
    R4_V_AND_B32_E32     14, 31, 14
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 14
    R4_S_MOV_B32         55, S_VCC_LO
    R4_V_CMP_GT_U32_E32  34, 2                      ; eq_quota > off_eq
    R4_S_AND_B32         S_VCC_LO, 55, S_VCC_LO
    R4_S_AND_SAVEEXEC_B32 51, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_no_eq

    R4_V_MOV_B32_E32     15, 37
    R4_V_MUL_F32_E32     15, 36, 15                 ; prob = w_tau / z_final

    ; Candidate dump at slot = tot_gt + off_eq (< 512), skipped when dump_filtered==1
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p3b_eq_nodump
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p3b_eq_nodump
    R4_V_ADD_NC_U32_E32  7, 40, 2
    R4_V_CMP_GT_U32_E32  32, 7
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_eq_dskip
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_GLOBAL_STORE_B32  7, 15, 6, 0
    R4_GLOBAL_STORE_B32  7, 11, 8, 0
.p3b_eq_dskip:
    R4_S_MOV_B32         S_EXEC_LO, 55
.p3b_eq_nodump:

    ; Record exact draft_prob if idx == draft_tok
    R4_V_CMP_EQ_U32_E32  23, 11
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_eq_ndp
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_STORE_B32      7, 15, 8
.p3b_eq_ndp:
    R4_S_MOV_B32         S_EXEC_LO, 55

    ; If win_mode == 1 && off_eq == win_eq_idx, store winning token
    R4_S_CMP_EQ_U32      43, R_IMM(1)
    R4_S_CBRANCH_SCC0    .p3b_eq_inc
    R4_V_CMP_EQ_U32_E32  44, 2
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_eq_nwin
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_STORE_B32      7, 11, 0
    R4_DS_STORE_B32      7, 15, 4
.p3b_eq_nwin:
    R4_S_MOV_B32         S_EXEC_LO, 55

.p3b_eq_inc:
    R4_V_ADD_NC_U32_E32  2, R_IMM(1), 2
.p3b_no_eq:
    R4_S_MOV_B32         S_EXEC_LO, 51

.p3b_next:
    R4_V_ADD_NC_U32_E32  11, 28, 11
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_BRANCH          .p3b_lp
.p3b_done:
    R4_S_MOV_B32         S_EXEC_LO, 50

    ; If winning gt thread missed crossing by 1 ULP, commit its last gt token
    R4_V_CMP_EQ_U32_E32  R_IMM(1), 17
    R4_S_MOV_B32         55, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 18
    R4_S_AND_B32         S_VCC_LO, 55, S_VCC_LO
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_fb_skip
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_STORE_B32      7, 19, 0
    R4_DS_STORE_B32      7, 20, 4
.p3b_fb_skip:
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Thread 0 writes SampRowMeta[row] (32 bytes)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .meta_done
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       8,  7, 0                   ; sampled_tok
    R4_DS_LOAD_B32       9,  7, 4                   ; sampled_prob
    R4_DS_LOAD_B32       10, 7, 8                   ; draft_prob
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     11, 24                     ; row_max
    R4_V_MOV_B32_E32     12, 25                     ; argmax_id
    R4_V_MOV_B32_E32     13, 45                     ; cand_count
    R4_V_MOV_B32_E32     14, 38                     ; kept_total
    R4_V_MOV_B32_E32     15, 35                     ; z_final
    R4_GLOBAL_STORE_B32  7, 8,  4, 0
    R4_GLOBAL_STORE_B32  7, 9,  4, 4
    R4_GLOBAL_STORE_B32  7, 10, 4, 8
    R4_GLOBAL_STORE_B32  7, 11, 4, 12
    R4_GLOBAL_STORE_B32  7, 12, 4, 16
    R4_GLOBAL_STORE_B32  7, 13, 4, 20
    R4_GLOBAL_STORE_B32  7, 14, 4, 24
    R4_GLOBAL_STORE_B32  7, 15, 4, 28
.meta_done:
    R4_S_MOV_B32         S_EXEC_LO, 50
    R4_S_ENDPGM
