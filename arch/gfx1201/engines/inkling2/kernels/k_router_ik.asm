; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_router_ik.asm
; RDNA4 (gfx1201) Inkling-2 MoE Router (128 experts, Top-8).
; Computes p[e] = sigmoid(logits[e]), selects Top-8 by p[e] + exp_probs_b[e]
; (ties break to lowest expert id), and normalizes w[k] = 8 * p[e_k] / (sum + 1e-20).
;
; Kernarg (40B):
;   +0x00 u64 topk_ids    (U32[B, 8])
;   +0x08 u64 topk_w      (F32[B, 8])
;   +0x10 u64 logits      (F32[B, 128])
;   +0x18 u64 exp_probs_b (F32[128])
;   +0x20 u32 B
;   +0x24 u32 pad
; Launch: block_x = 128, grid_x = B * 128, lds_bytes = 512
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 40, 512, 24, 0, 0x80
times (256 - 64) db 0

; Merge candidate (v10=val, v11=id, v12=p) into best (v6=val, v7=id, v8=p).
; Replaces when v10 > v6 or (v10 == v6 && v11 < v7).
%macro ROUTER_MERGE 0
    R4_V_CMP_LT_F32_E32  R_VSRC(6), 10              ; v6 < v10
    R4_S_MOV_B32         16, S_VCC_LO
    R4_V_CMP_LT_F32_E32  R_VSRC(10), 6              ; v10 < v6
    R4_S_OR_B32          17, 16, S_VCC_LO           ; v6 != v10
    R4_V_CMP_GT_U32_E32  R_VSRC(7), 11              ; v7 > v11
    R4_S_AND_NOT1_B32    17, S_VCC_LO, 17
    R4_S_OR_B32          S_VCC_LO, 16, 17
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 10
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 11
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 12
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=ids, s[6:7]=w, s[8:9]=logits, s[10:11]=bias
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = B
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC0    .done

    ; Offset topk_ids & topk_w by tok * 32; logits by tok * 512
    R4_S_LSHL_B32        13, 2, R_IMM(5)
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHL_B32        13, 2, R_IMM(9)
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_GLOBAL_LOAD_B32   2, 1, 8, 0                 ; v2 = logits[tok, tid]
    R4_GLOBAL_LOAD_B32   3, 1, 10, 0                ; v3 = exp_probs_b[tid]
    R4_S_WAIT_LOADCNT    0

    ; p = sigmoid(logit) = 1 / (1 + exp2(-log2(e) * logit)) -> v2
    R4_V_MUL_F32_LIT     2, 0xBFB8AA3B, 2
    R4_V_EXP_F32_E32     2, R_VSRC(2)
    R4_V_ADD_F32_E32     2, R_F1, 2
    R4_V_RCP_F32_E32     2, R_VSRC(2)

    ; sel = p + exp_probs_b -> v3
    R4_V_ADD_F32_E32     3, R_VSRC(2), 3

    R4_V_AND_B32_E32     4, R_IMM(31), 0            ; v4 = lane (0..31)
    R4_V_LSHRREV_B32_E32 5, R_IMM(5), 0             ; v5 = wave_id (0..3)
    R4_V_MOV_B32_E32     14, R_IMM(0)               ; v14 = w_sum (thread 0)
    R4_V_MOV_B32_LIT     15, 0xF149F2CA             ; -1e30f mask value

    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = k = 0..7

.topk_lp:
    R4_V_MOV_B32_E32     6, R_VSRC(3)               ; cur_sel
    R4_V_MOV_B32_E32     7, R_VSRC(0)               ; cur_id
    R4_V_MOV_B32_E32     8, R_VSRC(2)               ; cur_p

%assign _stride 16
%rep 5
    R4_V_XOR_B32_E32     9, R_IMM(_stride), 4
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    R4_DS_BPERMUTE_B32   10, 9, 6
    R4_DS_BPERMUTE_B32   11, 9, 7
    R4_DS_BPERMUTE_B32   12, 9, 8
    R4_S_WAIT_DSCNT      0
    ROUTER_MERGE
%assign _stride (_stride >> 1)
%endrep

    ; Lane 0 of each wave publishes (val, id, p) to LDS[0..47]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_S_AND_SAVEEXEC_B32 15, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_wpub
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 5
    R4_DS_STORE_B32      9, 6, 0
    R4_DS_STORE_B32      9, 7, 16
    R4_DS_STORE_B32      9, 8, 32
    R4_S_WAIT_DSCNT      0
.skip_wpub:
    R4_S_MOV_B32         S_EXEC_LO, 15
    R4_S_BARRIER

    ; All waves reduce the 4 wave winners identically from LDS[0..47]
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_DS_LOAD_B32       6, 9, 0
    R4_DS_LOAD_B32       7, 9, 16
    R4_DS_LOAD_B32       8, 9, 32
    R4_DS_LOAD_B32       10, 9, 4
    R4_DS_LOAD_B32       11, 9, 20
    R4_DS_LOAD_B32       12, 9, 36
    R4_S_WAIT_DSCNT      0
    ROUTER_MERGE

    R4_DS_LOAD_B32       10, 9, 8
    R4_DS_LOAD_B32       11, 9, 24
    R4_DS_LOAD_B32       12, 9, 40
    R4_S_WAIT_DSCNT      0
    ROUTER_MERGE

    R4_DS_LOAD_B32       10, 9, 12
    R4_DS_LOAD_B32       11, 9, 28
    R4_DS_LOAD_B32       12, 9, 44
    R4_S_WAIT_DSCNT      0
    ROUTER_MERGE

    ; Mask out selected expert in its owning thread
    R4_V_CMP_EQ_U32_E32  R_VSRC(7), 0
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 15

    ; Thread 0 records topk_ids[k], saves p[e_k] to LDS[64 + k*4], accumulates w_sum
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 15, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_t0
    R4_S_LSHL_B32        18, 14, R_IMM(2)
    R4_V_MOV_B32_E32     9, 18
    R4_GLOBAL_STORE_B32  9, 7, 4, 0
    R4_DS_STORE_B32      9, 8, 64
    R4_V_ADD_F32_E32     14, R_VSRC(14), 8
    R4_S_WAIT_DSCNT      0
.skip_t0:
    R4_S_MOV_B32         S_EXEC_LO, 15
    R4_S_BARRIER

    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, R_IMM(8)
    R4_S_CBRANCH_SCC1    .topk_lp

    ; Thread 0 normalizes w[k] = 8.0f * p[e_k] / (w_sum + 1e-20f)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 15, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_ADD_F32_LIT     14, 0x1E3CE508, 14         ; w_sum + 1e-20f
    R4_V_RCP_F32_E32     14, R_VSRC(14)
    R4_V_MUL_F32_LIT     14, 0x41000000, 14         ; 8.0f / (w_sum + 1e-20f)
    R4_V_MOV_B32_E32     9, R_IMM(0)
%assign _k 0
%rep 8
    R4_DS_LOAD_B32       8, 9, (64 + _k * 4)
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     8, R_VSRC(8), 14
    R4_GLOBAL_STORE_B32  9, 8, 6, (_k * 4)
%assign _k (_k + 1)
%endrep

.done:
    R4_S_ENDPGM
