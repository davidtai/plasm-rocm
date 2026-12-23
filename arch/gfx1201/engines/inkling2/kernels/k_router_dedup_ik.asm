; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_router_dedup_ik.asm
; RDNA4 (gfx1201) Fused B=1..8 Inkling-2 MoE Router + Expert Deduplicator.
;
; Phase 1: Active waves (tok < B) compute p[e] = sigmoid(logits[e]), select
; Top-8 by p[e] + exp_probs_b[e] (lowest id tie-break), write topk_ids/topk_w,
; and publish topk_ids[tok][0..7] into LDS[0..255] (p[e_k] into LDS[256..511]).
; Phase 2: Wave 0 deduplicates up to 64 pairs into ascending uniq_ids[0..63]
; (0xFFFFFFFF for unused), uniq_mask[0..63], and uniq_slots[0..63].
;
; Kernarg (64B):
;   +0x00 u64 topk_ids    (U32[B, 8])
;   +0x08 u64 topk_w      (F32[B, 8])
;   +0x10 u64 logits      (F32[B, 128])
;   +0x18 u64 exp_probs_b (F32[128])
;   +0x20 u64 uniq_ids    (U32[64])
;   +0x28 u64 uniq_mask   (U32[64])
;   +0x30 u64 uniq_slots  (U32[64], bits [tok*4+3 : tok*4] = slot)
;   +0x38 u32 B           (1..8)
;   +0x3C u32 pad
; Launch: block_x = 256, grid_x = 256, lds_bytes = 512
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 64, 512, 24, 0, 0x80
times (256 - 64) db 0

; Merge candidate (c_val, c_id, c_p) into best (v10=val, v11=id, v12=p).
; Replaces when c_val > v10 or (c_val == v10 and c_id < v11).
%macro ROUTER_MERGE 3               ; c_val, c_id, c_p
    R4_V_CMP_LT_F32_E32  R_VSRC(10), %1             ; v10 < c_val
    R4_S_MOV_B32         16, S_VCC_LO
    R4_V_CMP_LT_F32_E32  R_VSRC(%1), 10             ; c_val < v10
    R4_S_OR_B32          17, 16, S_VCC_LO           ; v10 != c_val
    R4_V_CMP_GT_U32_E32  R_VSRC(11), %2             ; v11 > c_id
    R4_S_AND_NOT1_B32    17, S_VCC_LO, 17
    R4_S_OR_B32          S_VCC_LO, 16, 17
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), %1
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), %2
    R4_V_CNDMASK_B32_E32 12, R_VSRC(12), %3
%endmacro

%macro DEDUP_ONE_SLOT 2             ; slot_imm (0..7), e_sgpr
    R4_S_LSHL_B32        21, R_IMM(%1), 23          ; slot << (tok * 4)

    R4_V_CMP_EQ_U32_E32  %2, 2
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%chk_hi
    R4_V_OR_B32_E32      8, 22, 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 8
    R4_V_OR_B32_E32      8, 21, 6
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 8
    R4_S_BRANCH          %%done_slot

%%chk_hi:
    R4_V_CMP_EQ_U32_E32  %2, 3
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%not_found
    R4_V_OR_B32_E32      8, 22, 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 8
    R4_V_OR_B32_E32      8, 21, 7
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 8
    R4_S_BRANCH          %%done_slot

%%not_found:
    R4_S_CMP_LT_U32      13, R_IMM(32)
    R4_S_CBRANCH_SCC0    %%ins_hi
    R4_V_CMP_EQ_U32_E32  13, 0
    R4_V_MOV_B32_E32     8, %2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 8
    R4_V_MOV_B32_E32     8, 22
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 8
    R4_V_MOV_B32_E32     8, 21
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 8
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)
    R4_S_BRANCH          %%done_slot

%%ins_hi:
    R4_S_AND_B32         17, 13, R_IMM(31)
    R4_V_CMP_EQ_U32_E32  17, 0
    R4_V_MOV_B32_E32     8, %2
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 8
    R4_V_MOV_B32_E32     8, 22
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 8
    R4_V_MOV_B32_E32     8, 21
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 8
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)

%%done_slot:
%endmacro

%macro BITONIC_INTRA 3              ; j, mlo, flip_hi
    R4_V_XOR_B32_E32     14, R_IMM(%1), 0
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 14
    R4_DS_BPERMUTE_B32   8,  14, 2
    R4_DS_BPERMUTE_B32   9,  14, 4
    R4_DS_BPERMUTE_B32   10, 14, 6
    R4_DS_BPERMUTE_B32   11, 14, 3
    R4_DS_BPERMUTE_B32   12, 14, 5
    R4_DS_BPERMUTE_B32   13, 14, 7
    R4_S_MOV_B32_LIT     17, (%2)
    R4_S_MOV_B32_LIT     18, ((~(%2)) & 0xFFFFFFFF)
    R4_S_WAIT_DSCNT      0

    R4_V_CMP_LT_U32_E32  R_VSRC(8), 2
    R4_S_MOV_B32         15, S_VCC_LO
    R4_V_CMP_GT_U32_E32  R_VSRC(8), 2
    R4_S_MOV_B32         16, S_VCC_LO
    R4_S_AND_B32         15, 15, 17
    R4_S_AND_B32         16, 16, 18
    R4_S_OR_B32          S_VCC_LO, 15, 16
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 8
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 9
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 10

    R4_V_CMP_LT_U32_E32  R_VSRC(11), 3
    R4_S_MOV_B32         15, S_VCC_LO
    R4_V_CMP_GT_U32_E32  R_VSRC(11), 3
    R4_S_MOV_B32         16, S_VCC_LO
%if (%3) == 0
    R4_S_AND_B32         15, 15, 17
    R4_S_AND_B32         16, 16, 18
%else
    R4_S_AND_B32         15, 15, 18
    R4_S_AND_B32         16, 16, 17
%endif
    R4_S_OR_B32          S_VCC_LO, 15, 16
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 11
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 12
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 13
%endmacro

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=ids, s[6:7]=w, s[8:9]=logits, s[10:11]=bias
    R4_S_LOAD_B256       24, 0, 32                  ; s[24:25]=u_ids, s[26:27]=u_mask, s[28:29]=u_slots, s30=B
    R4_S_WAIT_KMCNT      0

    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 2, 1                     ; s2 = tok (0..7)
    R4_V_AND_B32_E32     19, R_IMM(31), 0           ; v19 = lane (0..31)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 19            ; v1 = lane * 4

    R4_S_CMP_LT_U32      2, 30
    R4_S_CBRANCH_SCC0    .after_p1

    ; Offset topk_ids & topk_w by tok*32, logits by tok*512
    R4_S_LSHL_B32        12, 2, R_IMM(5)            ; s12 = tok * 32
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHL_B32        13, 2, R_IMM(9)            ; tok * 512
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Load 128 logits (v2..v5) and 128 biases (v6..v9), 4 per lane
    R4_GLOBAL_LOAD_B32   2, 1, 8, 0
    R4_GLOBAL_LOAD_B32   3, 1, 8, 128
    R4_GLOBAL_LOAD_B32   4, 1, 8, 256
    R4_GLOBAL_LOAD_B32   5, 1, 8, 384
    R4_GLOBAL_LOAD_B32   6, 1, 10, 0
    R4_GLOBAL_LOAD_B32   7, 1, 10, 128
    R4_GLOBAL_LOAD_B32   8, 1, 10, 256
    R4_GLOBAL_LOAD_B32   9, 1, 10, 384
    R4_S_WAIT_LOADCNT    0

    ; p[e] = sigmoid(logits[e]), sel[e] = p[e] + exp_probs_b[e]
%assign _k 0
%rep 4
    R4_V_MUL_F32_LIT     (2 + _k), 0xBFB8AA3B, (2 + _k)
    R4_V_EXP_F32_E32     (2 + _k), R_VSRC(2 + _k)
    R4_V_ADD_F32_E32     (2 + _k), R_F1, (2 + _k)
    R4_V_RCP_F32_E32     (2 + _k), R_VSRC(2 + _k)
    R4_V_ADD_F32_E32     (6 + _k), R_VSRC(2 + _k), (6 + _k)
%assign _k (_k + 1)
%endrep

    R4_V_MOV_B32_E32     20, R_IMM(0)               ; v20 = w_sum
    R4_V_MOV_B32_LIT     21, 0xF149F2CA             ; -1e30f mask
    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = k = 0..7

.topk_lp:
    R4_V_MOV_B32_E32     10, R_VSRC(6)
    R4_V_MOV_B32_E32     11, R_VSRC(19)
    R4_V_MOV_B32_E32     12, R_VSRC(2)
    R4_V_MOV_B32_E32     18, R_VSRC(19)
%assign _k 1
%rep 3
    R4_V_ADD_NC_U32_E32  18, R_IMM(32), 18
    ROUTER_MERGE         (6 + _k), 18, (2 + _k)
%assign _k (_k + 1)
%endrep

%assign _st 16
%rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_st), 19
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   13, 16, 10
    R4_DS_BPERMUTE_B32   14, 16, 11
    R4_DS_BPERMUTE_B32   15, 16, 12
    R4_S_WAIT_DSCNT      0
    ROUTER_MERGE         13, 14, 15
%assign _st (_st >> 1)
%endrep

    R4_V_READFIRSTLANE_B32 16, 11                   ; winning expert id
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 19
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_LSHL_B32        15, 14, R_IMM(2)           ; k * 4
    R4_V_MOV_B32_E32     18, 15
    R4_GLOBAL_STORE_B32  18, 11, 4, 0               ; topk_ids[tok, k]
    R4_S_ADD_CO_U32      15, 12, 15                 ; tok*32 + k*4
    R4_V_MOV_B32_E32     18, 15
    R4_DS_STORE_B32      18, 11, 0                  ; LDS[tok*32 + k*4] = best_id
    R4_DS_STORE_B32      18, 12, 256                ; LDS[256 + tok*32 + k*4] = best_p
    R4_V_ADD_F32_E32     20, R_VSRC(20), 12
    R4_S_MOV_B32         S_EXEC_LO, 13

    ; Mask out selected expert s16 to -1e30f
    R4_V_MOV_B32_E32     18, R_VSRC(19)
%assign _k 0
%rep 4
    R4_V_CMP_EQ_U32_E32  16, 18
    R4_V_CNDMASK_B32_E32 (6 + _k), R_VSRC(6 + _k), 21
    %if _k < 3
        R4_V_ADD_NC_U32_E32 18, R_IMM(32), 18
    %endif
%assign _k (_k + 1)
%endrep

    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, R_IMM(8)
    R4_S_CBRANCH_SCC1    .topk_lp

    ; Normalize w[k] = 8.0f * p[e_k] / (w_sum + 1e-20f)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_LIT     20, 0x1E3CE508, 20         ; w_sum + 1e-20f
    R4_V_RCP_F32_E32     20, R_VSRC(20)
    R4_V_MUL_F32_LIT     20, 0x41000000, 20         ; 8.0f / (w_sum + 1e-20f)
    R4_V_READFIRSTLANE_B32 16, 20

    R4_V_CMP_GT_U32_E32  R_IMM(8), 19
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_V_ADD_NC_U32_E32  18, 12, 1                  ; tok*32 + lane*4
    R4_DS_LOAD_B32       12, 18, 256
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     12, 16, 12
    R4_GLOBAL_STORE_B32  1, 12, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 13

.after_p1:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Phase 2: Wave 0 deduplicates topk_ids[0..B-1][0..7] into 64 VGPR entries
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .done

    R4_V_MOV_B32_E32     2, R_NEG(1)
    R4_V_MOV_B32_E32     3, R_NEG(1)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_MOV_B32         13, R_IMM(0)               ; u_cnt
    R4_S_MOV_B32         14, R_IMM(0)               ; tok
    R4_S_CMP_LT_U32      14, 30
    R4_S_CBRANCH_SCC0    .sort_uniq

.dedup_tok_lp:
    R4_S_LSHL_B32        15, 14, R_IMM(5)           ; tok * 32
    R4_V_MOV_B32_E32     18, 15
    R4_DS_LOAD_B32       10, 18, 0
    R4_DS_LOAD_B32       11, 18, 4
    R4_DS_LOAD_B32       12, 18, 8
    R4_DS_LOAD_B32       13, 18, 12
    R4_DS_LOAD_B32       14, 18, 16
    R4_DS_LOAD_B32       15, 18, 20
    R4_DS_LOAD_B32       16, 18, 24
    R4_DS_LOAD_B32       17, 18, 28
    R4_S_LSHL_B32        22, R_IMM(1), 14           ; 1 << tok
    R4_S_LSHL_B32        23, 14, R_IMM(2)           ; tok * 4
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 32, 10
    R4_V_READFIRSTLANE_B32 33, 11
    R4_V_READFIRSTLANE_B32 34, 12
    R4_V_READFIRSTLANE_B32 35, 13
    R4_V_READFIRSTLANE_B32 36, 14
    R4_V_READFIRSTLANE_B32 37, 15
    R4_V_READFIRSTLANE_B32 38, 16
    R4_V_READFIRSTLANE_B32 39, 17

    DEDUP_ONE_SLOT       0, 32
    DEDUP_ONE_SLOT       1, 33
    DEDUP_ONE_SLOT       2, 34
    DEDUP_ONE_SLOT       3, 35
    DEDUP_ONE_SLOT       4, 36
    DEDUP_ONE_SLOT       5, 37
    DEDUP_ONE_SLOT       6, 38
    DEDUP_ONE_SLOT       7, 39

    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, 30
    R4_S_CBRANCH_SCC1    .dedup_tok_lp

.sort_uniq:
    ; 64-element Wave32 bitonic sort ascending by uniq_ids
    BITONIC_INTRA        1,  0x99999999, 0
    BITONIC_INTRA        2,  0xC3C3C3C3, 0
    BITONIC_INTRA        1,  0xA5A5A5A5, 0
    BITONIC_INTRA        4,  0xF00FF00F, 0
    BITONIC_INTRA        2,  0xCC33CC33, 0
    BITONIC_INTRA        1,  0xAA55AA55, 0
    BITONIC_INTRA        8,  0xFF0000FF, 0
    BITONIC_INTRA        4,  0xF0F00F0F, 0
    BITONIC_INTRA        2,  0xCCCC3333, 0
    BITONIC_INTRA        1,  0xAAAA5555, 0
    BITONIC_INTRA        16, 0x0000FFFF, 1
    BITONIC_INTRA        8,  0x00FF00FF, 1
    BITONIC_INTRA        4,  0x0F0F0F0F, 1
    BITONIC_INTRA        2,  0x33333333, 1
    BITONIC_INTRA        1,  0x55555555, 1

    R4_V_CMP_LT_U32_E32  R_VSRC(3), 2
    R4_V_CNDMASK_B32_E32 8, R_VSRC(2), 3
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 2
    R4_V_MOV_B32_E32     2, R_VSRC(8)
    R4_V_CNDMASK_B32_E32 8, R_VSRC(4), 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 4
    R4_V_MOV_B32_E32     4, R_VSRC(8)
    R4_V_CNDMASK_B32_E32 8, R_VSRC(6), 7
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 6
    R4_V_MOV_B32_E32     6, R_VSRC(8)

    BITONIC_INTRA        16, 0x0000FFFF, 0
    BITONIC_INTRA        8,  0x00FF00FF, 0
    BITONIC_INTRA        4,  0x0F0F0F0F, 0
    BITONIC_INTRA        2,  0x33333333, 0
    BITONIC_INTRA        1,  0x55555555, 0

    R4_GLOBAL_STORE_B32  1, 2, 24, 0
    R4_GLOBAL_STORE_B32  1, 4, 26, 0
    R4_GLOBAL_STORE_B32  1, 6, 28, 0
    R4_GLOBAL_STORE_B32  1, 3, 24, 128
    R4_GLOBAL_STORE_B32  1, 5, 26, 128
    R4_GLOBAL_STORE_B32  1, 7, 28, 128

.done:
    R4_S_ENDPGM
