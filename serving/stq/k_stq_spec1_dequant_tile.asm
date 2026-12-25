; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; ============================================================================
; serving/stq/k_stq_spec1_dequant_tile.asm - RDNA4 (gfx1201) STQ SPEC1 / STD1
; Trellis Matrix Dequantizer (any even n in [16..128], w15/w16, pack/pair_major)
;
; Decodes a SPEC1 / STD1 / ALPHA trellis matrix into FP16 [IT*16, OT*16]
; row-major, bit-exact with Sushi's reconstructInner / decodeTile / decodeHashMask.
;
; Kernarg (64B):
;   +0x00: u64 out_fp16     (fp16[IT*16, OT*16] row-major)
;   +0x08: u64 trellis      (u16[IT, OT, n] pack or u16[OT/2, IT, 2, n] pair_major)
;   +0x10: u32 IT           (K / 16)
;   +0x14: u32 OT           (N / 16; must be even when tile_order == 1)
;   +0x18: u32 n            (even rate in [16..128])
;   +0x1C: u32 tile_order   (0 = pack, 1 = pair_major)
;   +0x20: u32 mult         (SPEC1/STD1 mult)
;   +0x24: u32 mask         (SPEC1/STD1 mask)
;   +0x28: u32 win_mask     (0x7FFF for w15, 0xFFFF for w16)
;   +0x2C: u32 reserved
;
; Launch: block_x = 32, grid_x = IT * OT * 32, lds_bytes = 0
; VGPRs: 40 (v0..v39)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "stq_tables.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 40, 0, 0x80
times (256 - 64) db 0

; Gather word at index v_idx (0..W-1) from v2 (words 0..31) and v3 (words 32..W-1)
; Uses: v36=scratch_addr, v37=scratch_a, v38=scratch_b
%macro GATHER_WORD_W64 2            ; v_dst, v_idx
    R4_V_AND_B32_E32     36, R_IMM(31), %2
    R4_V_LSHLREV_B32_E32 36, R_IMM(2),  36
    R4_DS_BPERMUTE_B32   37, 36, 2
    R4_DS_BPERMUTE_B32   38, 36, 3
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_LE_U32_E32  R_IMM(32), %2              ; vcc = (32 <= idx)
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(37), 38
%endmacro

; Extract codeword at uniform shift s_sh (0..56) from 96-bit window (v14=d2, v13=d1, v12=d0)
; into v_dst (low 16 bits valid). Clobbers s31.
%macro EXTRACT_CW96 2               ; v_dst, s_sh
    R4_S_CMP_LT_U32      %2, R_IMM(32)
    R4_S_CBRANCH_SCC0    %%hi
    R4_V_ALIGNBIT_B32    %1, R_VSRC(13), R_VSRC(12), %2
    R4_S_BRANCH          %%done
%%hi:
    R4_S_SUB_CO_U32      31, %2, R_IMM(32)
    R4_V_ALIGNBIT_B32    %1, R_VSRC(14), R_VSRC(13), 31
%%done:
%endmacro

; Decode two SPEC1 codewords (v_cw0, v_cw1) -> scaled fp16x2(w0, w1) in v_dst
; Uses: s12=mult, s13=mask, s14=win_mask, v22=PERM_LO, v23=PERM_HI, v24=SCALE_PK_F16
; Clobbers: v28..v31
%macro SPEC1_DECODE_PAIR_SCALED 3   ; v_dst, v_cw0, v_cw1
    R4_V_AND_B32_E32     28, 14, %2
    R4_V_AND_B32_E32     29, 14, %3
    R4_V_MUL_LO_U32      28, R_VSRC(28), 12
    R4_V_MUL_LO_U32      29, R_VSRC(29), 12
    R4_V_AND_B32_E32     30, 13, 28
    R4_V_AND_B32_E32     31, 13, 29
    R4_V_PERM_B32        28, R_VSRC(31), R_VSRC(30), R_VSRC(22)
    R4_V_PERM_B32        29, R_VSRC(31), R_VSRC(30), R_VSRC(23)
    R4_V_PK_ADD_F16      %1, R_VSRC(28), R_VSRC(29)
    R4_V_PK_MUL_F16      %1, R_VSRC(%1), R_VSRC(24)
%endmacro

    ; Load kernargs
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tk * OT + tn
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=trellis, s8=IT, s9=OT, s10=n, s11=order
    R4_S_LOAD_B128       12, 0, 32                  ; s12=mult, s13=mask, s14=win_mask, s15=rsv
    R4_S_WAIT_KMCNT      0

    ; 24-bit unsigned division: s18 = tk, s19 = tn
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

    ; Tile index (pack vs pair_major)
    R4_S_CMP_EQ_U32      11, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pm_idx
    R4_S_MUL_I32         22, 18, 9
    R4_S_ADD_CO_U32      22, 22, 19
    R4_S_BRANCH          .idx_done
.pm_idx:
    R4_S_LSHR_B32        22, 19, R_IMM(1)
    R4_S_MUL_I32         22, 22, 8
    R4_S_ADD_CO_U32      22, 22, 18
    R4_S_LSHL_B32        22, 22, R_IMM(1)
    R4_S_AND_B32         21, 19, R_IMM(1)
    R4_S_OR_B32          22, 22, 21
.idx_done:

    ; Advance trellis ptr (s[6:7]) by tile_idx * (n * 2)
    R4_S_LSHL_B32        23, 10, R_IMM(1)
    R4_S_MUL_I32         24, 22, 23
    R4_S_MUL_HI_U32      25, 22, 23
    R4_S_ADD_CO_U32      6,  6,  24
    R4_S_ADD_CO_CI_U32   7,  7,  25

    ; Coalesced load of tile words: W = n >> 1 (8..64)
    R4_S_LSHR_B32        26, 10, R_IMM(1)           ; s26 = W
    R4_S_SUB_CO_U32      27, 26, R_IMM(1)           ; s27 = W - 1
    R4_V_MIN_U32_E32     1,  27, 0                  ; min(lane, W-1)
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1
    R4_GLOBAL_LOAD_B32   2,  1,  6,  0              ; v2 = words[0..min(31, W-1)]
    R4_V_MOV_B32_E32     3,  R_IMM(0)               ; v3 = 0 (words[32..W-1] if W>32)
    R4_S_CMP_LT_U32      R_IMM(32), 26              ; 32 < W?
    R4_S_CBRANCH_SCC0    .no_hi_ld
    R4_V_ADD_NC_U32_E32  1,  R_IMM(32), 0
    R4_V_MIN_U32_E32     1,  27, 1
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1
    R4_GLOBAL_LOAD_B32   3,  1,  6,  0
.no_hi_ld:

    ; Lane bit-window geometry: end = (lane+1)*W, s = (-end)&31, last/prev1/prev2/prev3
    R4_V_MOV_B32_E32     4,  27                     ; v4 = W - 1
    R4_V_ADD_NC_U32_E32  5,  R_IMM(1), 0
    R4_V_MUL_LO_U32      5,  R_VSRC(5), 26          ; v5 = end
    R4_V_SUB_NC_U32_E32  35, R_IMM(0), 5
    R4_V_AND_B32_E32     35, R_IMM(31), 35          ; v35 = s = (-end) & 31
    R4_V_ADD_NC_U32_E32  6,  R_NEG(1), 5
    R4_V_LSHRREV_B32_E32 6,  R_IMM(5), 6            ; v6 = last
    R4_V_ADD_NC_U32_E32  7,  R_NEG(1), 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(7), 4           ; v7 = prev1
    R4_V_ADD_NC_U32_E32  8,  R_NEG(1), 7
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_V_CNDMASK_B32_E32 8,  R_VSRC(8), 4           ; v8 = prev2
    R4_V_ADD_NC_U32_E32  9,  R_NEG(1), 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 8
    R4_V_CNDMASK_B32_E32 9,  R_VSRC(9), 4           ; v9 = prev3

    ; Precompute scalar shifts sh_j = W - (((j+1)*n) >> 4) for j = 0..6 in s32..s38 (sh7 = 0)
    R4_S_LSHR_B32        32, 10, R_IMM(4)
    R4_S_SUB_CO_U32      32, 26, 32                 ; s32 = sh0
    R4_S_LSHR_B32        33, 10, R_IMM(3)
    R4_S_SUB_CO_U32      33, 26, 33                 ; s33 = sh1
    R4_S_MUL_I32         34, 10, R_IMM(3)
    R4_S_LSHR_B32        34, 34, R_IMM(4)
    R4_S_SUB_CO_U32      34, 26, 34                 ; s34 = sh2
    R4_S_LSHR_B32        35, 10, R_IMM(2)
    R4_S_SUB_CO_U32      35, 26, 35                 ; s35 = sh3
    R4_S_MUL_I32         36, 10, R_IMM(5)
    R4_S_LSHR_B32        36, 36, R_IMM(4)
    R4_S_SUB_CO_U32      36, 26, 36                 ; s36 = sh4
    R4_S_MUL_I32         37, 10, R_IMM(3)
    R4_S_LSHR_B32        37, 37, R_IMM(3)
    R4_S_SUB_CO_U32      37, 26, 37                 ; s37 = sh5
    R4_S_MUL_I32         38, 10, R_IMM(7)
    R4_S_LSHR_B32        38, 38, R_IMM(4)
    R4_S_SUB_CO_U32      38, 26, 38                 ; s38 = sh6

    R4_V_MOV_B32_LIT     22, STQ_PERM_LO
    R4_V_MOV_B32_LIT     23, STQ_PERM_HI
    R4_V_MOV_B32_LIT     24, STQ_SCALE_PK_F16

    R4_S_WAIT_LOADCNT    0

    ; Gather w_last (v10), w_prev1 (v11), w_prev2 (v32), w_prev3 (v33)
    R4_S_CMP_LT_U32      R_IMM(32), 26
    R4_S_CBRANCH_SCC1    .gather_w64

    ; Fast path W <= 32 (only 3 bpermutes, 1 wait)
    R4_V_LSHLREV_B32_E32 6,  R_IMM(2), 6
    R4_V_LSHLREV_B32_E32 7,  R_IMM(2), 7
    R4_V_LSHLREV_B32_E32 8,  R_IMM(2), 8
    R4_DS_BPERMUTE_B32   10, 6, 2
    R4_DS_BPERMUTE_B32   11, 7, 2
    R4_DS_BPERMUTE_B32   32, 8, 2
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     33, R_IMM(0)
    R4_S_BRANCH          .gather_done

.gather_w64:
    GATHER_WORD_W64      10, 6
    GATHER_WORD_W64      11, 7
    GATHER_WORD_W64      32, 8
    GATHER_WORD_W64      33, 9

.gather_done:
    ; Build 96-bit aligned window: d0 (v12), d1 (v13), d2 (v14)
    R4_V_ALIGNBIT_B32    12, R_VSRC(11), R_VSRC(10), R_VSRC(35)
    R4_V_ALIGNBIT_B32    13, R_VSRC(32), R_VSRC(11), R_VSRC(35)
    R4_V_ALIGNBIT_B32    14, R_VSRC(33), R_VSRC(32), R_VSRC(35)

    ; Decode 4 pairs -> v15 (p0), v16 (p1), v17 (p2), v18 (p3)
    EXTRACT_CW96         36, 32                     ; cw0
    EXTRACT_CW96         37, 33                     ; cw1
    SPEC1_DECODE_PAIR_SCALED 15, 36, 37

    EXTRACT_CW96         36, 34                     ; cw2
    EXTRACT_CW96         37, 35                     ; cw3
    SPEC1_DECODE_PAIR_SCALED 16, 36, 37

    EXTRACT_CW96         36, 36                     ; cw4
    EXTRACT_CW96         37, 37                     ; cw5
    SPEC1_DECODE_PAIR_SCALED 17, 36, 37

    EXTRACT_CW96         36, 38                     ; cw6
    SPEC1_DECODE_PAIR_SCALED 18, 36, 12             ; cw7 = d0

    ; Compute out_fp16 tile base ptr
    R4_S_LSHL_B32        20, 9,  R_IMM(5)           ; row_bytes = OT * 32
    R4_S_LSHL_B32        21, 18, R_IMM(4)           ; tk * 16
    R4_S_MUL_I32         24, 21, 20
    R4_S_MUL_HI_U32      25, 21, 20
    R4_S_LSHL_B32        21, 19, R_IMM(5)           ; tn * 32
    R4_S_ADD_CO_U32      24, 24, 21
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      4,  4,  24
    R4_S_ADD_CO_CI_U32   5,  5,  25

    ; Store 8 FP16 weights at tensorCorePerm positions
    R4_V_AND_B32_E32     19, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 19, R_IMM(1), 19
    R4_V_MUL_LO_U32      19, R_VSRC(19), 20
    R4_V_LSHRREV_B32_E32 20, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 20, R_IMM(1), 20
    R4_V_ADD_NC_U32_E32  19, R_VSRC(19), 20
    R4_S_LSHL_B32        21, 20, R_IMM(3)           ; 8 * row_bytes

    R4_GLOBAL_STORE_B16  19, 15, 4, 0
    R4_V_LSHRREV_B32_E32 25, R_IMM(16), 15
    R4_V_ADD_NC_U32_E32  26, 20, 19
    R4_GLOBAL_STORE_B16  26, 25, 4, 0

    R4_V_ADD_NC_U32_E32  27, 21, 19
    R4_GLOBAL_STORE_B16  27, 16, 4, 0
    R4_V_LSHRREV_B32_E32 25, R_IMM(16), 16
    R4_V_ADD_NC_U32_E32  26, 20, 27
    R4_GLOBAL_STORE_B16  26, 25, 4, 0

    R4_V_ADD_NC_U32_E32  19, R_IMM(16), 19

    R4_GLOBAL_STORE_B16  19, 17, 4, 0
    R4_V_LSHRREV_B32_E32 25, R_IMM(16), 17
    R4_V_ADD_NC_U32_E32  26, 20, 19
    R4_GLOBAL_STORE_B16  26, 25, 4, 0

    R4_V_ADD_NC_U32_E32  27, 21, 19
    R4_GLOBAL_STORE_B16  27, 18, 4, 0
    R4_V_LSHRREV_B32_E32 25, R_IMM(16), 18
    R4_V_ADD_NC_U32_E32  26, 20, 27
    R4_GLOBAL_STORE_B16  26, 25, 4, 0

    R4_S_ENDPGM
