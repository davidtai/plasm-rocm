; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_dspark_markov_logits.asm
; DSpark Markov Bias + Base Logits + Optional Softcap30 + Chunk Argmax.
;
; Computes col[r] = base_logits[r] + (W_w2_q8[r] . markov_q8) + markov_w2_b[r]
; for r = 0..M-1 (K = 256 = 8 Q8_0 blocks/row, 272 B/row), optional softcap30
; (flags & 1), optional col_out store, and per-chunk (128-row) argmax partials.
;
; 1563 WGs (128 rows/WG), block_x = 128 (4 Wave32s), 32 VGPRs, 256 B LDS:
;   8 consecutive lanes cooperate on 1 row (1 Q8_0 block/lane, 3-step DPP sum),
;   processing 16 rows per pass x 8 passes = 128 rows/WG.
;
; Kernarg (64B):
;   +0x00: u64 p_val        (F32[1563])
;   +0x08: u64 p_idx        (U32[1563])
;   +0x10: u64 col_out      (F32[200064] or 0)
;   +0x18: u64 base_logits  (F32[200064])
;   +0x20: u64 W_w2_q8      (Q8_0[200058, 256], 272 B/row)
;   +0x28: u64 markov_w2_b  (F32[200058])
;   +0x30: u64 markov_q8    (Q8_1[8], 320 B)
;   +0x38: u32 M            (200058)
;   +0x3C: u32 flags        (bit 0: softcap30)
; Launch: block_x = 128, grid_x = 1563 * 128, lds_bytes = 256
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 64, 256, 32, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = chunk (0..1562)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=col_out, s[10:11]=base_logits
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=W_w2_q8, s[14:15]=bias, s[16:17]=markov_q8, s18=M, s19=flags
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        20, 2, R_IMM(7)            ; s20 = chunk * 128
    R4_S_CMP_LT_U32      20, 18
    R4_S_CBRANCH_SCC0    .done

    ; W_chunk = W_w2_q8 + chunk * 34816 (128 * 272 B)
    R4_S_MOV_B32_LIT     21, 34816
    R4_S_MUL_I32         22, 2, 21
    R4_S_MUL_HI_U32      23, 2, 21
    R4_S_ADD_CO_U32      12, 12, 22
    R4_S_ADD_CO_CI_U32   13, 13, 23

    R4_S_OR_B32          24, 8, 9                   ; s24 != 0 iff col_out != 0
    R4_S_MOV_B32_LIT     25, 272                    ; row stride in W_w2_q8
    R4_S_MOV_B32_LIT     26, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     27, 0x80000000

    ; Lane mapping: sub_lane = tid & 7 (0..7), row_grp = tid >> 3 (0..15)
    R4_V_AND_B32_E32     1, R_IMM(7), 0             ; v1 = sub_lane
    R4_V_LSHRREV_B32_E32 2, R_IMM(3), 0             ; v2 = row_grp (0..15)

    ; Load markov_q8[sub_lane] once into v10 (dx), v11..v18 (qx[0..7])
    R4_V_MUL_LO_U32      29, R_VSRC(1), R_IMM(40)
    R4_GLOBAL_LOAD_B32   10, 29, 16, 0
    R4_GLOBAL_LOAD_B128  11, 29, 16, 8
    R4_GLOBAL_LOAD_B128  15, 29, 16, 24
    R4_S_WAIT_LOADCNT    0

    ; Initial row for this 8-lane group: r0 = chunk*128 + row_grp*8
    R4_V_LSHLREV_B32_E32 27, R_IMM(3), 2            ; row_grp * 8
    R4_V_MUL_LO_U32      3, R_VSRC(27), 25          ; (row_grp * 8) * 272
    R4_V_MUL_LO_U32      29, R_VSRC(1), R_IMM(34)   ; sub_lane * 34
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 29           ; v3 = W_chunk byte offset
    R4_V_ADD_NC_U32_E32  27, 20, 27                 ; v27 = global row idx

    ; Per-group argmax accumulators
    R4_V_MOV_B32_LIT     4, 0xF149F2CA              ; -1e30f
    R4_V_MOV_B32_LIT     5, 0xFFFFFFFF

    R4_S_MOV_B32         28, R_IMM(0)               ; pass p = 0..7
.pass_lp:
    R4_V_CMP_GT_U32_E32  18, 27                     ; M > global_row
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .check_pad

    ; Load Q8_0 block (sub_lane) for this row
    R4_GLOBAL_LOAD_U16   7,  3, 12, 0
    R4_GLOBAL_LOAD_B128  19, 3, 12, 2
    R4_GLOBAL_LOAD_B128  23, 3, 12, 18
    R4_S_WAIT_LOADCNT    0
    R4_V_CVT_F32_F16_E32 7, R_VSRC(7)

    R4_V_DOT4_I32_I8     8, R_VSRC(19), R_VSRC(11), R_IMM(0)
    R4_V_DOT4_I32_I8     8, R_VSRC(20), R_VSRC(12), R_VSRC(8)
    R4_V_DOT4_I32_I8     8, R_VSRC(21), R_VSRC(13), R_VSRC(8)
    R4_V_DOT4_I32_I8     8, R_VSRC(22), R_VSRC(14), R_VSRC(8)
    R4_V_DOT4_I32_I8     8, R_VSRC(23), R_VSRC(15), R_VSRC(8)
    R4_V_DOT4_I32_I8     8, R_VSRC(24), R_VSRC(16), R_VSRC(8)
    R4_V_DOT4_I32_I8     8, R_VSRC(25), R_VSRC(17), R_VSRC(8)
    R4_V_DOT4_I32_I8     8, R_VSRC(26), R_VSRC(18), R_VSRC(8)

    R4_V_CVT_F32_I32_E32 8, R_VSRC(8)
    R4_V_MUL_F32_E32     9, R_VSRC(7), 10
    R4_V_MUL_F32_E32     6, R_VSRC(9), 8

    ; 8-lane DPP sum within sub_lane 0..7
    R4_V_ADD_F32_DPP     6, 6, 6, 0x00B1
    R4_V_ADD_F32_DPP     6, 6, 6, 0x004E
    R4_V_ADD_F32_DPP     6, 6, 6, 0x0164

    ; sub_lane 0 adds base_logits + markov_w2_b, optional softcap, optional store, argmax
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_V_LSHLREV_B32_E32 28, R_IMM(2), 27           ; global_row * 4
    R4_GLOBAL_LOAD_B32   8, 28, 10, 0               ; base_logits[r]
    R4_GLOBAL_LOAD_B32   9, 28, 14, 0               ; markov_w2_b[r]
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     6, R_VSRC(6), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 8

    R4_S_AND_B32         31, 19, R_IMM(1)
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_sc
    R4_V_MUL_F32_LIT     29, 0x3D088889, 6
    R4_V_AND_B32_E32     30, 26, 29
    R4_V_AND_B32_E32     31, 27, 29
    R4_V_MUL_F32_LIT     30, 0xC038AA3B, 30
    R4_V_EXP_F32_E32     30, R_VSRC(30)
    R4_V_SUB_F32_E32     8, R_F1, 30
    R4_V_ADD_F32_E32     30, R_F1, 30
    R4_V_RCP_F32_E32     30, R_VSRC(30)
    R4_V_MUL_F32_E32     30, R_VSRC(8), 30
    R4_V_OR_B32_E32      30, R_VSRC(30), 31
    R4_V_MUL_F32_LIT     6, 0x41F00000, 30
.no_sc:

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_col
    R4_GLOBAL_STORE_B32  28, 6, 8, 0
.no_col:

    R4_V_CMP_LT_F32_E32  R_VSRC(4), 6
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 6
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 27
    R4_S_MOV_B32         S_EXEC_LO, 30

.check_pad:
    R4_S_MOV_B32         S_EXEC_LO, 29

    ; Write -1e30f to col_out for padded rows (M <= global_row < 200064) if col_out != 0
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pass_next
    R4_V_CMP_LE_U32_E32  18, 27                     ; M <= global_row
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .pad_done
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_V_LSHLREV_B32_E32 28, R_IMM(2), 27
    R4_V_MOV_B32_LIT     29, 0xF149F2CA
    R4_GLOBAL_STORE_B32  28, 29, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 30
.pad_done:
    R4_S_MOV_B32         S_EXEC_LO, 29

.pass_next:
    R4_V_ADD_NC_U32_E32  3, 25, 3                   ; + 272 B
    R4_V_ADD_NC_U32_E32  27, R_IMM(1), 27           ; + 1 row
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, R_IMM(8)
    R4_S_CBRANCH_SCC1    .pass_lp

    ; 16 sub_lane==0 winners store (best_val, best_idx) to LDS[row_grp * 8]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_LSHLREV_B32_E32 28, R_IMM(3), 2            ; row_grp * 8
    R4_DS_STORE_B32      28, 4, 0
    R4_DS_STORE_B32      28, 5, 4
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER

    ; Thread 0 merges 16 groups in increasing row order and writes p_val[chunk], p_idx[chunk]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_MOV_B32_E32     28, R_IMM(0)
    R4_DS_LOAD_B32       4, 28, 0
    R4_DS_LOAD_B32       5, 28, 4
    R4_S_WAIT_DSCNT      0

%assign _g 1
%rep 15
    R4_DS_LOAD_B32       6, 28, (_g * 8)
    R4_DS_LOAD_B32       7, 28, (_g * 8 + 4)
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_LT_F32_E32  R_VSRC(4), 6
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 6
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 7
%assign _g (_g + 1)
%endrep

    R4_S_LSHL_B32        22, 2, R_IMM(2)            ; chunk * 4
    R4_V_MOV_B32_E32     28, 22
    R4_GLOBAL_STORE_B32  28, 4, 4, 0                ; p_val[chunk]
    R4_GLOBAL_STORE_B32  28, 5, 6, 0                ; p_idx[chunk]

.done:
    R4_S_ENDPGM
