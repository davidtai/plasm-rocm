; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; ============================================================================
; serving/stq/k_stq_head_pick_toph.asm - RDNA4 (gfx1201) Dual-Mode Exact
; Global Top-H Chunk Picker (mode=0) & Final Argmax Reducer (mode=1)
;
; 1 Wave32 per token (block_x = 32, grid_x = n_tok * 32, lds = 8192):
;   mode=0: Loads in_val[t * in_len + 0..in_len-1] (in_len <= 2048) into LDS
;           and iterates H times with Wave32 DPP+bpermute argmax to emit the
;           exact global top-H unique chunk IDs to out_ids[t * H + 0..H-1].
;   mode=1: Scans in_val[t * in_len + i] and in_idx[t * in_len + i], runs
;           Wave32 DPP+bpermute argmax, and writes out_ids[t] (and out_val[t]
;           if out_val != 0).
;
; Kernarg (48B):
;   +0x00: u64 out_ids   (u32[B * out_k] in mode=0; u32[B] in mode=1)
;   +0x08: u64 out_val   (f32[B] optional in mode=1; 0 = skip)
;   +0x10: u64 in_val    (f32[B * in_len])
;   +0x18: u64 in_idx    (u32[B * in_len], used in mode=1)
;   +0x20: u32 in_len    (n_chunks <= 2048 in mode=0; H in mode=1)
;   +0x24: u32 out_k     (H in 1..256 in mode=0; 1 in mode=1)
;   +0x28: u32 n_tok     (B in 1..8)
;   +0x2C: u32 mode      (0 = exact global top-H chunks, 1 = final argmax)
;
; Launch: block_x = 32, grid_x = n_tok * 32, lds_bytes = 8192
; VGPRs: 24 (v0..v23)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"

RDNA4_KERNEL_DESC 256, 48, 8192, 24, 0, 0x80
times (256 - 64) db 0

; VOPC: v_cmp_eq_f32_e32 src0, vsrc1 -> vcc_lo = (src0 == vsrc1) (op=0x12)
%macro V_CMP_EQ_F32_E32 2
    dd (0x7C240000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

; Deterministic lowest-index tie-breaking argmax merge:
; take = (cval > bval) || (cval == bval && cidx < bidx). Clobbers VCC_LO, %5.
%macro PICK_ARGMAX_MERGE 5          ; bval, bidx, cval, cidx, stmp
    V_CMP_EQ_F32_E32     R_VSRC(%3), %1
    R4_S_MOV_B32         %5, S_VCC_LO
    R4_V_CMP_LT_U32_E32  R_VSRC(%4), %2
    R4_S_AND_B32         %5, %5, S_VCC_LO
    R4_V_CMP_GT_F32_E32  R_VSRC(%3), %1
    R4_S_OR_B32          S_VCC_LO, S_VCC_LO, %5
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), %3
    R4_V_CNDMASK_B32_E32 %2, R_VSRC(%2), %4
%endmacro

%macro ARGMAX_DPP_12 1
    R4_V_MOV_B32_DPP     14, 12, %1
    R4_V_MOV_B32_DPP     15, 13, %1
    PICK_ARGMAX_MERGE    12, 13, 14, 15, 23
%endmacro

    R4_S_MOV_B32         2,  S_TTMP9                ; s2 = token t
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_ids, s[6:7]=out_val, s[8:9]=in_val, s[10:11]=in_idx
    R4_S_LOAD_B128       12, 0, 32                  ; s12=in_len, s13=out_k, s14=n_tok, s15=mode
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2,  14
    R4_S_CBRANCH_SCC0    .exit

    R4_V_AND_B32_E32     1,  R_IMM(31), 0           ; v1 = lane (0..31)
    R4_V_XOR_B32_E32     16, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16           ; v16 = (lane ^ 16) * 4
    R4_V_MOV_B32_LIT     17, 0xF1000000             ; v17 = -2^99

    ; Advance in_val, in_idx by t * in_len * 4
    R4_S_MUL_I32         16, 2,  12
    R4_S_LSHL_B32        16, 16, R_IMM(2)
    R4_S_ADD_CO_U32      8,  8,  16
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 16
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mode_argmax

    ; ========================================================================
    ; Mode 0: Exact Global Top-H Unique Chunks (in_len <= 2048 in 8 KiB LDS)
    ; ========================================================================
    R4_S_MUL_I32         16, 2,  13                 ; t * H
    R4_S_LSHL_B32        16, 16, R_IMM(2)
    R4_S_ADD_CO_U32      4,  4,  16
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    ; Pad limit: round in_len up to multiple of 128 -> s17 (for 4x unrolled scan)
    R4_S_MOV_B32_LIT     18, 127
    R4_S_ADD_CO_U32      17, 12, 18
    R4_S_MOV_B32_LIT     18, 0xFFFFFF80
    R4_S_AND_B32         17, 17, 18

    ; Load in_val[0..in_len-1] into LDS[0..s17*4-1], padding tail with -2^99
    R4_S_MOV_B32         18, R_IMM(0)               ; base = 0
.ld_lp:
    R4_V_ADD_NC_U32_E32  2,  18, 1                  ; idx = base + lane
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 2            ; idx * 4
    R4_V_MOV_B32_E32     4,  R_VSRC(17)             ; default -2^99
    R4_V_CMP_GT_U32_E32  12, 2                      ; in_len > idx
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ld_oob
    R4_GLOBAL_LOAD_B32   4,  3, 8, 0
    R4_S_WAIT_LOADCNT    0
.ld_oob:
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_DS_STORE_B32      3,  4, 0
    R4_S_ADD_CO_U32      18, 18, R_IMM(32)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .ld_lp
    R4_S_WAIT_DSCNT      0

    ; Precompute lane * 4 -> v18 for 4x unrolled scan
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 1
    R4_S_MOV_B32_LIT     22, 128                    ; step 128 elements

    ; Iterate h = 0 .. H-1
    R4_S_MOV_B32         20, R_IMM(0)               ; h = 0
.h_lp:
    R4_V_MOV_B32_E32     12, R_VSRC(17)             ; best_val = -2^99
    R4_V_MOV_B32_E32     13, R_NEG(1)               ; best_idx = 0xFFFFFFFF
    R4_S_MOV_B32         18, R_IMM(0)               ; base = 0
.scan_lp:
    ; Each lane visits strictly ascending indices (lane, lane+32, lane+64, ...),
    ; so strict (val > best_val) already selects the lowest index on exact ties.
    R4_S_LSHL_B32        21, 18, R_IMM(2)
    R4_V_ADD_NC_U32_E32  3,  21, 18                 ; (base + lane) * 4
    R4_DS_LOAD_B32       4,  3, 0
    R4_DS_LOAD_B32       5,  3, 128
    R4_DS_LOAD_B32       6,  3, 256
    R4_DS_LOAD_B32       7,  3, 384
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_NC_U32_E32  2,  18, 1
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 12
    R4_V_CNDMASK_B32_E32 12, R_VSRC(12), 4
    R4_V_CNDMASK_B32_E32 13, R_VSRC(13), 2

    R4_V_ADD_NC_U32_E32  2,  R_IMM(32), 2
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 12
    R4_V_CNDMASK_B32_E32 12, R_VSRC(12), 5
    R4_V_CNDMASK_B32_E32 13, R_VSRC(13), 2

    R4_V_ADD_NC_U32_E32  2,  R_IMM(32), 2
    R4_V_CMP_GT_F32_E32  R_VSRC(6), 12
    R4_V_CNDMASK_B32_E32 12, R_VSRC(12), 6
    R4_V_CNDMASK_B32_E32 13, R_VSRC(13), 2

    R4_V_ADD_NC_U32_E32  2,  R_IMM(32), 2
    R4_V_CMP_GT_F32_E32  R_VSRC(7), 12
    R4_V_CNDMASK_B32_E32 12, R_VSRC(12), 7
    R4_V_CNDMASK_B32_E32 13, R_VSRC(13), 2

    R4_S_ADD_CO_U32      18, 18, 22
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .scan_lp

    ; Wave32 DPP + bpermute argmax -> lane 0 holds global winner (v12, v13)
    ARGMAX_DPP_12        0x00B1
    ARGMAX_DPP_12        0x004E
    ARGMAX_DPP_12        0x0164
    ARGMAX_DPP_12        0x0168
    R4_DS_BPERMUTE_B32   14, 16, 12
    R4_DS_BPERMUTE_B32   15, 16, 13
    R4_S_WAIT_DSCNT      0
    PICK_ARGMAX_MERGE    12, 13, 14, 15, 23

    ; Lane 0 writes out_ids[h] = win_chunk and masks LDS[win_chunk] = -2^99
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 13
    R4_DS_STORE_B32      3,  17, 0
    R4_S_LSHL_B32        21, 20, R_IMM(2)
    R4_V_MOV_B32_E32     2,  21
    R4_GLOBAL_STORE_B32  2,  13, 4, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 19

    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_LT_U32      20, 13
    R4_S_CBRANCH_SCC1    .h_lp
    R4_S_BRANCH          .exit

    ; ========================================================================
    ; Mode 1: Final Argmax over in_len (val, idx) pairs -> out_ids[t] (, out_val[t])
    ; ========================================================================
.mode_argmax:
    R4_V_MOV_B32_E32     12, R_VSRC(17)             ; best_val
    R4_V_MOV_B32_E32     13, R_NEG(1)               ; best_idx = 0xFFFFFFFF
    R4_S_MOV_B32         18, R_IMM(0)
.am_lp:
    R4_V_ADD_NC_U32_E32  3,  18, 1
    R4_V_CMP_GT_U32_E32  12, 3
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .am_skip
    R4_V_LSHLREV_B32_E32 2,  R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   14, 2, 8,  0
    R4_GLOBAL_LOAD_B32   15, 2, 10, 0
    R4_S_WAIT_LOADCNT    0
    PICK_ARGMAX_MERGE    12, 13, 14, 15, 23
.am_skip:
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_ADD_CO_U32      18, 18, R_IMM(32)
    R4_S_CMP_LT_U32      18, 12
    R4_S_CBRANCH_SCC1    .am_lp

    ARGMAX_DPP_12        0x00B1
    ARGMAX_DPP_12        0x004E
    ARGMAX_DPP_12        0x0164
    ARGMAX_DPP_12        0x0168
    R4_DS_BPERMUTE_B32   14, 16, 12
    R4_DS_BPERMUTE_B32   15, 16, 13
    R4_S_WAIT_DSCNT      0
    PICK_ARGMAX_MERGE    12, 13, 14, 15, 23

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit
    R4_S_LSHL_B32        16, 2, R_IMM(2)
    R4_V_MOV_B32_E32     2,  16
    R4_GLOBAL_STORE_B32  2,  13, 4, 0
    R4_S_OR_B32          17, 6,  7
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit
    R4_GLOBAL_STORE_B32  2,  12, 6, 0

.exit:
    R4_S_ENDPGM
