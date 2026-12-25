; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; ============================================================================
; serving/stq/k_stq_pair1_dequant_tile.asm - RDNA4 (gfx1201) STQ PAIR1
; Trellis Matrix Dequantizer (any even n in [24..64], w16/w18, pack/pair_major)
;
; Decodes a PAIR1 trellis matrix into FP16 [IT*16, OT*16] row-major,
; bit-exact with Sushi's reconstructInner / decodeTile / decodePair.
;
; Kernarg (64B):
;   +0x00: u64 out_fp16     (fp16[IT*16, OT*16] row-major)
;   +0x08: u64 trellis      (u16[IT, OT, n] pack or u16[OT/2, IT, 2, n] pair_major)
;   +0x10: u32 IT           (K / 16)
;   +0x14: u32 OT           (N / 16; must be even when tile_order == 1)
;   +0x18: u32 n            (even rate in [24..64])
;   +0x1C: u32 tile_order   (0 = pack, 1 = pair_major)
;   +0x20: u32 mult         (PAIR1 mult)
;   +0x24: u32 rshift       ((32 - rot) & 31, for v_alignbit_b32 rotl)
;   +0x28: u32 mask0        (PAIR1 mask0)
;   +0x2C: u32 mask1        (PAIR1 mask1)
;   +0x30: u32 win_mask     (0xFFFF for w16, 0x3FFFF for w18)
;   +0x34: u32 reserved
;
; Launch: block_x = 32, grid_x = IT * OT * 32, lds_bytes = 0
; VGPRs: 32 (v0..v31)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "stq_tables.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 32, 0, 0x80
times (256 - 64) db 0

; Decode PAIR1 codeword v_cw -> scaled fp16x2(w0, w1) in v_dst
; Uses: s12=mult, s13=rshift, s14=mask0, s15=mask1, s16=win_mask,
;       v22=STQ_PERM_LO, v23=STQ_PERM_HI, v24=STQ_SCALE_PK_F16
; Clobbers: v28..v31
%macro PAIR1_DECODE_SCALED 2        ; v_dst, v_cw
    R4_V_AND_B32_E32     28, 16, %2
    R4_V_MUL_LO_U32      28, R_VSRC(28), 12
    R4_V_ALIGNBIT_B32    29, R_VSRC(28), R_VSRC(28), 13
    R4_V_AND_B32_E32     30, 14, 28
    R4_V_AND_B32_E32     31, 15, 29
    R4_V_PERM_B32        28, R_VSRC(31), R_VSRC(30), R_VSRC(22)
    R4_V_PERM_B32        29, R_VSRC(31), R_VSRC(30), R_VSRC(23)
    R4_V_PK_ADD_F16      %1, R_VSRC(28), R_VSRC(29)
    R4_V_PK_MUL_F16      %1, R_VSRC(%1), R_VSRC(24)
%endmacro

    ; Load kernargs
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tk * OT + tn
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=trellis, s8=IT, s9=OT, s10=n, s11=order
    R4_S_LOAD_B128       12, 0, 32                  ; s12=mult, s13=rshift, s14=mask0, s15=mask1
    R4_S_LOAD_B32        16, 0, 48                  ; s16=win_mask
    R4_S_WAIT_KMCNT      0

    ; 24-bit unsigned division: s18 = tk = tgid / OT, s19 = tn = tgid % OT
    R4_S_MOV_B32         18, R_IMM(0)
    R4_S_MOV_B32         19, R_IMM(0)
    R4_S_MOV_B32         20, R_IMM(23)
.div_lp:
    R4_S_LSHL_B32        19, 19, R_IMM(1)
    R4_S_LSHR_B32        21, 2,  20
    R4_S_AND_B32         21, 21, R_IMM(1)
    R4_S_OR_B32          19, 19, 21
    R4_S_CMP_GE_U32      19, 9
    R4_S_CBRANCH_SCC0    .div_no_sub
    R4_S_SUB_CO_U32      19, 19, 9
    R4_S_LSHL_B32        21, R_IMM(1), 20
    R4_S_OR_B32          18, 18, 21
.div_no_sub:
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Compute tile index s22 based on tile_order (s11):
    ;   pack:       tk * OT + tn
    ;   pair_major: ((tn >> 1) * IT + tk) * 2 + (tn & 1)
    R4_S_CMP_EQ_U32      11, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pm_idx
    R4_S_MUL_I32         22, 18, 9
    R4_S_ADD_CO_U32      22, 22, 19
    R4_S_BRANCH          .idx_done
.pm_idx:
    R4_S_LSHR_B32        22, 19, R_IMM(1)           ; tn >> 1
    R4_S_MUL_I32         22, 22, 8                  ; (tn >> 1) * IT
    R4_S_ADD_CO_U32      22, 22, 18                 ; + tk
    R4_S_LSHL_B32        22, 22, R_IMM(1)           ; * 2
    R4_S_AND_B32         21, 19, R_IMM(1)           ; tn & 1
    R4_S_OR_B32          22, 22, 21
.idx_done:

    ; Advance trellis ptr (s[6:7]) by tile_idx * (n * 2) (64-bit safe)
    R4_S_LSHL_B32        23, 10, R_IMM(1)           ; tile_bytes = n * 2
    R4_S_MUL_I32         24, 22, 23                 ; lo
    R4_S_MUL_HI_U32      25, 22, 23                 ; hi
    R4_S_ADD_CO_U32      6,  6,  24
    R4_S_ADD_CO_CI_U32   7,  7,  25

    ; Coalesced load of tile words: W = n >> 1 (12..32), lane = v0 (0..31)
    R4_S_LSHR_B32        26, 10, R_IMM(1)           ; s26 = W
    R4_S_SUB_CO_U32      27, 26, R_IMM(1)           ; s27 = W - 1
    R4_V_MIN_U32_E32     1,  27, 0                  ; v1 = min(lane, W - 1)
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1            ; v1 = idx * 4
    R4_GLOBAL_LOAD_B32   2,  1,  6,  0              ; v2 = words[min(lane, W-1)]

    ; Compute lane bit-window geometry while global load is in flight:
    ;   end = (lane + 1) * W
    ;   s = (-end) & 31
    ;   last = (end - 1) >> 5; prev, prev2 wrap mod W
    R4_V_MOV_B32_E32     3,  27                     ; v3 = W - 1
    R4_V_ADD_NC_U32_E32  4,  R_IMM(1), 0            ; lane + 1
    R4_V_MUL_LO_U32      4,  R_VSRC(4), 26          ; v4 = end
    R4_V_SUB_NC_U32_E32  5,  R_IMM(0), 4            ; -end
    R4_V_AND_B32_E32     5,  R_IMM(31), 5           ; v5 = s = (-end) & 31
    R4_V_ADD_NC_U32_E32  6,  R_NEG(1), 4            ; end - 1
    R4_V_LSHRREV_B32_E32 6,  R_IMM(5), 6            ; v6 = last
    R4_V_ADD_NC_U32_E32  7,  R_NEG(1), 6            ; last - 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(7), 3           ; v7 = prev
    R4_V_ADD_NC_U32_E32  8,  R_NEG(1), 7            ; prev - 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_V_CNDMASK_B32_E32 8,  R_VSRC(8), 3           ; v8 = prev2
    R4_V_LSHLREV_B32_E32 6,  R_IMM(2), 6            ; last * 4
    R4_V_LSHLREV_B32_E32 7,  R_IMM(2), 7            ; prev * 4
    R4_V_LSHLREV_B32_E32 8,  R_IMM(2), 8            ; prev2 * 4

    ; Scalar codeword shifts within (hi32, lo32):
    ;   sh1 = W - (n >> 3), sh3 = W - (n >> 2), sh5 = W - ((3 * n) >> 3)
    R4_S_LSHR_B32        28, 10, R_IMM(3)
    R4_S_SUB_CO_U32      28, 26, 28                 ; s28 = sh1
    R4_S_LSHR_B32        29, 10, R_IMM(2)
    R4_S_SUB_CO_U32      29, 26, 29                 ; s29 = sh3
    R4_S_MUL_I32         30, 10, R_IMM(3)
    R4_S_LSHR_B32        30, 30, R_IMM(3)
    R4_S_SUB_CO_U32      30, 26, 30                 ; s30 = sh5

    ; Permute / scale constants
    R4_V_MOV_B32_LIT     22, STQ_PERM_LO
    R4_V_MOV_B32_LIT     23, STQ_PERM_HI
    R4_V_MOV_B32_LIT     24, STQ_SCALE_PK_F16

    ; Gather w_last, w_prev, w_prev2 across the wave
    R4_S_WAIT_LOADCNT    0
    R4_DS_BPERMUTE_B32   9,  6, 2                   ; v9  = w_last
    R4_DS_BPERMUTE_B32   10, 7, 2                   ; v10 = w_prev
    R4_DS_BPERMUTE_B32   11, 8, 2                   ; v11 = w_prev2
    R4_S_WAIT_DSCNT      0

    ; Build 64-bit aligned bit window (v13=hi32, v12=lo32)
    R4_V_ALIGNBIT_B32    12, R_VSRC(10), R_VSRC(9),  R_VSRC(5) ; lo32
    R4_V_ALIGNBIT_B32    13, R_VSRC(11), R_VSRC(10), R_VSRC(5) ; hi32

    ; Extract 4 odd codewords and decode 4 fp16x2 pairs into v14..v17
    R4_V_ALIGNBIT_B32    18, R_VSRC(13), R_VSRC(12), 28 ; cw1
    PAIR1_DECODE_SCALED  14, 18
    R4_V_ALIGNBIT_B32    18, R_VSRC(13), R_VSRC(12), 29 ; cw3
    PAIR1_DECODE_SCALED  15, 18
    R4_V_LSHRREV_B32_E32 18, 30, 12                     ; cw5
    PAIR1_DECODE_SCALED  16, 18
    PAIR1_DECODE_SCALED  17, 12                         ; cw7

    ; Compute out_fp16 tile base ptr:
    ;   row_bytes = OT * 32 (N * 2)
    ;   out_base = out_fp16 + tk * 16 * row_bytes + tn * 32
    R4_S_LSHL_B32        20, 9,  R_IMM(5)           ; s20 = row_bytes = OT * 32
    R4_S_LSHL_B32        21, 18, R_IMM(4)           ; tk * 16
    R4_S_MUL_I32         24, 21, 20                 ; lo(tk*16*row_bytes)
    R4_S_MUL_HI_U32      25, 21, 20                 ; hi
    R4_S_LSHL_B32        21, 19, R_IMM(5)           ; tn * 32
    R4_S_ADD_CO_U32      24, 24, 21
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      4,  4,  24
    R4_S_ADD_CO_CI_U32   5,  5,  25                 ; s[4:5] = out_tile_base

    ; TensorCorePerm coordinates:
    ;   row0 = (lane & 3) * 2, col0 = lane >> 2 (0..7), col1 = col0 + 8
    ;   v19 = row0 * row_bytes + col0 * 2
    R4_V_AND_B32_E32     19, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 19, R_IMM(1), 19           ; row0
    R4_V_MUL_LO_U32      19, R_VSRC(19), 20         ; row0 * row_bytes
    R4_V_LSHRREV_B32_E32 20, R_IMM(2), 0            ; col0
    R4_V_LSHLREV_B32_E32 20, R_IMM(1), 20           ; col0 * 2
    R4_V_ADD_NC_U32_E32  19, R_VSRC(19), 20         ; v19 = off(row0, col0)
    R4_S_LSHL_B32        21, 20, R_IMM(3)           ; s21 = 8 * row_bytes

    ; Store p0 (row0, col0) and (row1, col0)
    R4_GLOBAL_STORE_B16  19, 14, 4, 0
    R4_V_LSHRREV_B32_E32 25, R_IMM(16), 14
    R4_V_ADD_NC_U32_E32  26, 20, 19                 ; off(row1, col0)
    R4_GLOBAL_STORE_B16  26, 25, 4, 0

    ; Store p1 (row2, col0) and (row3, col0)
    R4_V_ADD_NC_U32_E32  27, 21, 19                 ; off(row2, col0)
    R4_GLOBAL_STORE_B16  27, 15, 4, 0
    R4_V_LSHRREV_B32_E32 25, R_IMM(16), 15
    R4_V_ADD_NC_U32_E32  26, 20, 27                 ; off(row3, col0)
    R4_GLOBAL_STORE_B16  26, 25, 4, 0

    ; Shift to col1 = col0 + 8 (+16 bytes)
    R4_V_ADD_NC_U32_E32  19, R_IMM(16), 19          ; off(row0, col1)

    ; Store p2 (row0, col1) and (row1, col1)
    R4_GLOBAL_STORE_B16  19, 16, 4, 0
    R4_V_LSHRREV_B32_E32 25, R_IMM(16), 16
    R4_V_ADD_NC_U32_E32  26, 20, 19                 ; off(row1, col1)
    R4_GLOBAL_STORE_B16  26, 25, 4, 0

    ; Store p3 (row2, col1) and (row3, col1)
    R4_V_ADD_NC_U32_E32  27, 21, 19                 ; off(row2, col1)
    R4_GLOBAL_STORE_B16  27, 17, 4, 0
    R4_V_LSHRREV_B32_E32 25, R_IMM(16), 17
    R4_V_ADD_NC_U32_E32  26, 20, 27                 ; off(row3, col1)
    R4_GLOBAL_STORE_B16  26, 25, 4, 0

    R4_S_ENDPGM
