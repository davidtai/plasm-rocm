; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_head_pick_toph_ik.asm
; RDNA4 (gfx1201) Top-H Chunk Picker for Inkling-2-Mini (n_chunks <= 2048).
;
; 1 WG per token (block_x = 64, grid_x = B * 64, 24 VGPRs, 8704 B LDS):
;   Loads partials_val[t, 0..n_chunks-1] into LDS and selects top-H chunk ids
;   into hot_chunks[t, 0..H-1] (and optional hot_rows[t, 0..H-1] if non-zero).
;
; Kernarg (48B):
;   +0x00: u64 partials_val  (f32[B, n_chunks])
;   +0x08: u64 partials_idx  (u32[B, n_chunks], optional when hot_rows == 0)
;   +0x10: u64 hot_chunks    (u32[B, H])
;   +0x18: u64 hot_rows      (u32[B, H], or 0 to skip)
;   +0x20: u32 n_chunks      (1563, <= 2048)
;   +0x24: u32 H             (<= 256)
;   +0x28: u32 B             (optional guard if non-zero)
;   +0x2C: u32 reserved
; Launch: block_x = 64, grid_x = B * 64, lds_bytes = 8704
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 48, 8704, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = token t
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=hot_c, s[10:11]=hot_r
    R4_S_LOAD_B128       12, 0, 32                  ; s12=n_chunks, s13=H, s14=B, s15=res
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:
    R4_S_OR_B32          21, 10, 11                 ; s21 != 0 iff hot_rows != 0

    ; Advance pointers for token t
    R4_S_MUL_I32         14, 2, 12
    R4_S_LSHL_B32        14, 14, R_IMM(2)           ; t * n_chunks * 4
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         15, 2, 13
    R4_S_LSHL_B32        15, 15, R_IMM(2)           ; t * H * 4
    R4_S_ADD_CO_U32      8, 8, 15
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 15
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Load n_chunks floats into LDS[0..8191], pad >= n_chunks with -2^99
    R4_V_MOV_B32_LIT     1, 0xF1000000
    R4_S_MOV_B32         16, R_IMM(0)
    R4_S_MOV_B32_LIT     17, 2048
.ld_lp:
    R4_V_ADD_NC_U32_E32  2, 16, 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2
    R4_V_MOV_B32_E32     4, R_VSRC(1)
    R4_V_CMP_GT_U32_E32  12, 2
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ld_oob
    R4_GLOBAL_LOAD_B32   4, 3, 4, 0
    R4_S_WAIT_LOADCNT    0
.ld_oob:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_DS_STORE_B32      3, 4, 0
    R4_S_ADD_CO_U32      16, 16, R_IMM(64)
    R4_S_CMP_LT_U32      16, 17
    R4_S_CBRANCH_SCC1    .ld_lp

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 0            ; tid * 4

    ; Outer loop h = 0..H-1
    R4_S_MOV_B32         18, R_IMM(0)
.h_lp:
    R4_V_MOV_B32_E32     5, R_VSRC(1)               ; best_val = -2^99
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; best_idx = 0
    R4_S_MOV_B32         16, R_IMM(0)
.scan_lp:
    R4_V_ADD_NC_U32_E32  2, 16, 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2
    R4_DS_LOAD_B32       4, 3, 0
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 4
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 2
    R4_S_ADD_CO_U32      16, 16, R_IMM(64)
    R4_S_CMP_LT_U32      16, 17
    R4_S_CBRANCH_SCC1    .scan_lp

    R4_DS_STORE_B32      10, 5, 8192
    R4_DS_STORE_B32      10, 6, 8448
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 64 -> 1 reduction
    R4_S_MOV_B32         19, R_IMM(32)
.red_lp:
    R4_V_CMP_GT_U32_E32  19, 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  7, 19, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 8192
    R4_DS_LOAD_B32       9, 7, 8448
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 8
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 9
    R4_DS_STORE_B32      10, 5, 8192
    R4_DS_STORE_B32      10, 6, 8448
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER
    R4_S_LSHR_B32        19, 19, R_IMM(1)
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_lp

    ; Lane 0 writes hot_chunks[h], optional hot_rows[h], and masks winning slot
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .w_skip
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 6
    R4_DS_STORE_B32      11, 1, 0
    R4_S_LSHL_B32        20, 18, R_IMM(2)
    R4_V_MOV_B32_E32     13, 20
    R4_GLOBAL_STORE_B32  13, 6, 8, 0
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_rows
    R4_GLOBAL_LOAD_B32   12, 11, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  13, 12, 10, 0
.no_rows:
    R4_S_WAIT_DSCNT      0
.w_skip:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 13
    R4_S_CBRANCH_SCC1    .h_lp

    R4_S_ENDPGM
