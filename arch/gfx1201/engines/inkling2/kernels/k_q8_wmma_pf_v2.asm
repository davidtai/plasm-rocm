; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_q8_wmma_pf_v2.asm
; RDNA4 (gfx1201) BM=64 x BN=128 8-wave VOPD Q8_0 x Q8_1 prefill WMMA GEMM.
;
; 2M x 4N wave grid (block_x=256): my = wave_id >> 2 (32 tokens in two 16-tok
; slabs), nx = wave_id & 3 (32 rows in two 16-row tiles). Cooperative X_q8_1
; staging loads 64 tokens x 4 Q8 blocks (128 K elements) into 9,216 B LDS
; with half-swizzled 64-bit lanes. Supports any M >= 1, K % 32 == 0, B >= 1.
;
; Kernarg (48B, matches k_q8_wmma_pf):
;   +0x00: u64 y_f32    (float[B, y_stride/4])
;   +0x08: u64 W_q8_0   (M rows of (K/32)*34 bytes)
;   +0x10: u64 x_q8_1   (Q8_1[B, x_stride/40])
;   +0x18: u32 M        (output rows)
;   +0x1C: u32 K        (multiple of 32)
;   +0x20: u32 B        (tokens, 1..512+)
;   +0x24: u32 y_stride (bytes between output rows)
;   +0x28: u32 x_stride (bytes between input rows)
;   +0x2C: u32 flags    (reserved, 0)
;
; Launch: block_x=256, grid_x=ceil(M/128)*ceil(B/64)*256, lds_bytes=9216, vgprs=96
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B64 3
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

; Convert 4 pairs of i32 WMMA outputs (n0 and n1) to f32, scale by d_x[0..3]
; and d_w0/d_w1 (v42/v43), and accumulate into a0[0..3] and a1[0..3].
%macro VOPD_Q8_ACC4 6               ; c0_r, c1_r, a0_r, a1_r, dx_r, wait_ds
    R4_V_CVT_F32_I32_E32 ((%1) + 0), R_VSRC((%1) + 0)
    R4_V_CVT_F32_I32_E32 ((%1) + 1), R_VSRC((%1) + 1)
    R4_V_CVT_F32_I32_E32 ((%1) + 2), R_VSRC((%1) + 2)
    R4_V_CVT_F32_I32_E32 ((%1) + 3), R_VSRC((%1) + 3)
    R4_V_CVT_F32_I32_E32 ((%2) + 0), R_VSRC((%2) + 0)
    R4_V_CVT_F32_I32_E32 ((%2) + 1), R_VSRC((%2) + 1)
    R4_V_CVT_F32_I32_E32 ((%2) + 2), R_VSRC((%2) + 2)
    R4_V_CVT_F32_I32_E32 ((%2) + 3), R_VSRC((%2) + 3)

%if (%6) >= 0
    R4_S_WAIT_DSCNT      %6
%endif

    R4_V_DUAL_MUL_F32    ((%1) + 0), R_VSRC((%5) + 0), ((%1) + 0), ((%1) + 1), R_VSRC((%5) + 1), ((%1) + 1)
    R4_V_DUAL_MUL_F32    ((%1) + 2), R_VSRC((%5) + 2), ((%1) + 2), ((%1) + 3), R_VSRC((%5) + 3), ((%1) + 3)
    R4_V_DUAL_MUL_F32    ((%2) + 0), R_VSRC((%5) + 0), ((%2) + 0), ((%2) + 1), R_VSRC((%5) + 1), ((%2) + 1)
    R4_V_DUAL_MUL_F32    ((%2) + 2), R_VSRC((%5) + 2), ((%2) + 2), ((%2) + 3), R_VSRC((%5) + 3), ((%2) + 3)

    R4_V_DUAL_FMAC_F32   ((%3) + 0), R_VSRC(42), ((%1) + 0), ((%4) + 1), R_VSRC(43), ((%2) + 1)
    R4_V_DUAL_FMAC_F32   ((%4) + 0), R_VSRC(43), ((%2) + 0), ((%3) + 1), R_VSRC(42), ((%1) + 1)
    R4_V_DUAL_FMAC_F32   ((%3) + 2), R_VSRC(42), ((%1) + 2), ((%4) + 3), R_VSRC(43), ((%2) + 3)
    R4_V_DUAL_FMAC_F32   ((%4) + 2), R_VSRC(43), ((%2) + 2), ((%3) + 3), R_VSRC(42), ((%1) + 3)
%endmacro

; Accumulate one 32-element Q8_0 x Q8_1 block b (0..3) across 2M x 2N = 32x32.
%macro WMMA_Q8_BLK_V2 1
    %assign _b (%1)
    %if _b > 0
    R4_S_CMP_LT_U32      R_IMM(_b), 23
    R4_S_CBRANCH_SCC0    %%blk_done
    %endif

    ; Load W_n0 (guarded by s29) and W_n1 (guarded by s34)
    R4_V_MOV_B32_E32     42, R_IMM(0)
    R4_V_MOV_B32_E32     43, R_IMM(0)
    R4_V_MOV_B32_E32     44, R_IMM(0)
    R4_V_MOV_B32_E32     45, R_IMM(0)
    R4_V_MOV_B32_E32     46, R_IMM(0)
    R4_V_MOV_B32_E32     47, R_IMM(0)
    R4_V_MOV_B32_E32     48, R_IMM(0)
    R4_V_MOV_B32_E32     49, R_IMM(0)
    R4_V_MOV_B32_E32     50, R_IMM(0)
    R4_V_MOV_B32_E32     51, R_IMM(0)

    R4_S_AND_SAVEEXEC_B32 27, 29
    R4_GLOBAL_LOAD_U16   42, 5, 6,  (_b * 34)
    R4_GLOBAL_LOAD_B64   44, 6, 6,  (_b * 34)
    R4_GLOBAL_LOAD_B64   46, 6, 6,  (_b * 34 + 16)
    R4_S_MOV_B32         S_EXEC_LO, 27

    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip_w1
    R4_S_AND_SAVEEXEC_B32 27, 34
    R4_GLOBAL_LOAD_U16   43, 5, 30, (_b * 34)
    R4_GLOBAL_LOAD_B64   48, 6, 30, (_b * 34)
    R4_GLOBAL_LOAD_B64   50, 6, 30, (_b * 34 + 16)
    R4_S_MOV_B32         S_EXEC_LO, 27
%%skip_w1:

    ; Load A_m0 (v52..55) and A_m1 (v56..59) from LDS
    R4_DS_LOAD_B64       52, 3, (_b * 512 + 0)
    R4_DS_LOAD_B64       54, 3, (_b * 512 + 256)
    R4_DS_LOAD_B64       56, 3, (2048 + _b * 512 + 0)
    R4_DS_LOAD_B64       58, 3, (2048 + _b * 512 + 256)

    R4_S_WAIT_LOADCNT    0
    R4_V_CVT_F32_F16_E32 42, R_VSRC(42)
    R4_V_CVT_F32_F16_E32 43, R_VSRC(43)
    R4_S_WAIT_DSCNT      2

    ; 4 m0 WMMAs (n0 and n1, k=0..15 and k=16..31)
    R4_V_WMMA_I32_16X16X16_I8 60, R_VSRC(52), R_VSRC(44), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 68, R_VSRC(52), R_VSRC(48), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 60, R_VSRC(54), R_VSRC(46), R_VSRC(60)
    R4_V_WMMA_I32_16X16X16_I8 68, R_VSRC(54), R_VSRC(50), R_VSRC(68)

    ; A_m0 (v52..55) is consumed; load m0 d_x[0..7] into v52..55 and v92..95
    R4_DS_LOAD_B128      52, 4, (_b * 64 + 0)
    R4_DS_LOAD_B128      92, 4, (_b * 64 + 16)

    R4_S_CMP_LT_U32      R_IMM(16), 15
    R4_S_CBRANCH_SCC0    %%m0_only

    ; Wait for A_m1 (2 m0 d_x loads remain in flight)
    R4_S_WAIT_DSCNT      2

    ; 4 m1 WMMAs back-to-back with m0 WMMAs
    R4_V_WMMA_I32_16X16X16_I8 76, R_VSRC(56), R_VSRC(44), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 84, R_VSRC(56), R_VSRC(48), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 76, R_VSRC(58), R_VSRC(46), R_VSRC(76)
    R4_V_WMMA_I32_16X16X16_I8 84, R_VSRC(58), R_VSRC(50), R_VSRC(84)

    ; W_n0/W_n1 (v44..51) are consumed; load m1 d_x[0..7] into v44..51
    R4_DS_LOAD_B128      44, 4, (256 + _b * 64 + 0)
    R4_DS_LOAD_B128      48, 4, (256 + _b * 64 + 16)

    VOPD_Q8_ACC4         60, 68, 8,  16, 52, 2
    VOPD_Q8_ACC4         64, 72, 12, 20, 92, -1
    VOPD_Q8_ACC4         76, 84, 24, 32, 44, 0
    VOPD_Q8_ACC4         80, 88, 28, 36, 48, -1
    R4_S_BRANCH          %%blk_done

%%m0_only:
    VOPD_Q8_ACC4         60, 68, 8,  16, 52, 0
    VOPD_Q8_ACC4         64, 72, 12, 20, 92, -1
%%blk_done:
%endmacro

RDNA4_KERNEL_DESC 256, 48, 9216, 96, 0, 0x80
times (256 - 64) db 0

    ; Load kernargs
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    R4_S_LOAD_B128       12, 0, 32                  ; s12=B, s13=y_stride, s14=x_stride, s15=flags
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; Decompose tgid -> (wg_m = s2, wg_b = s24) with n_btiles = ceil(B/64)
    R4_S_ADD_CO_U32      28, 12, R_IMM(63)
    R4_S_LSHR_B32        28, 28, R_IMM(6)

    R4_S_CMP_EQ_U32      28, R_IMM(8)
    R4_S_CBRANCH_SCC1    .div_8
    R4_S_CMP_EQ_U32      28, R_IMM(4)
    R4_S_CBRANCH_SCC1    .div_4
    R4_S_CMP_EQ_U32      28, R_IMM(2)
    R4_S_CBRANCH_SCC1    .div_2
    R4_S_CMP_EQ_U32      28, R_IMM(1)
    R4_S_CBRANCH_SCC1    .div_1
    R4_S_CMP_EQ_U32      28, R_IMM(6)
    R4_S_CBRANCH_SCC1    .div_6
    R4_S_CMP_EQ_U32      28, R_IMM(3)
    R4_S_CBRANCH_SCC1    .div_3

    R4_S_MOV_B32         24, 2
    R4_S_MOV_B32         2, R_IMM(0)
.div_lp:
    R4_S_CMP_GE_U32      24, 28
    R4_S_CBRANCH_SCC0    .div_done
    R4_S_SUB_CO_U32      24, 24, 28
    R4_S_ADD_CO_U32      2, 2, R_IMM(1)
    R4_S_BRANCH          .div_lp

.div_8:
    R4_S_AND_B32         24, 2, R_IMM(7)
    R4_S_LSHR_B32        2, 2, R_IMM(3)
    R4_S_BRANCH          .div_done
.div_4:
    R4_S_AND_B32         24, 2, R_IMM(3)
    R4_S_LSHR_B32        2, 2, R_IMM(2)
    R4_S_BRANCH          .div_done
.div_2:
    R4_S_AND_B32         24, 2, R_IMM(1)
    R4_S_LSHR_B32        2, 2, R_IMM(1)
    R4_S_BRANCH          .div_done
.div_1:
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_BRANCH          .div_done
.div_6:
    R4_S_LSHR_B32        26, 2, R_IMM(1)
    R4_S_MOV_B32_LIT     24, 21846
    R4_S_MUL_I32         26, 26, 24
    R4_S_LSHR_B32        26, 26, R_IMM(16)
    R4_S_MUL_I32         24, 26, R_IMM(6)
    R4_S_SUB_CO_U32      24, 2, 24
    R4_S_MOV_B32         2, 26
    R4_S_BRANCH          .div_done
.div_3:
    R4_S_MOV_B32_LIT     26, 21846
    R4_S_MUL_I32         26, 2, 26
    R4_S_LSHR_B32        26, 26, R_IMM(16)
    R4_S_MUL_I32         24, 26, R_IMM(3)
    R4_S_SUB_CO_U32      24, 2, 24
    R4_S_MOV_B32         2, 26

.div_done:
    ; wg_tok_base = wg_b * 64 -> s24; wg_n_tok = min(64, B - wg_tok_base) -> s35
    R4_S_LSHL_B32        24, 24, R_IMM(6)
    R4_S_SUB_CO_U32      35, 12, 24
    R4_S_CMP_LT_U32      35, R_IMM(64)
    R4_S_CBRANCH_SCC1    .wg_ntok_ok
    R4_S_MOV_B32         35, R_IMM(64)
.wg_ntok_ok:

    ; 2M x 4N wave geometry: my = wave_id >> 2 (s25), nx = wave_id & 3 (s21)
    R4_V_LSHRREV_B32_E32 55, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 21, 55
    R4_S_LSHR_B32        25, 21, R_IMM(2)
    R4_S_AND_B32         21, 21, R_IMM(3)

    ; wave_n_tok = clamp(wg_n_tok - my*32, 0, 32) -> s15
    R4_S_LSHL_B32        28, 25, R_IMM(5)
    R4_S_CMP_LT_U32      28, 35
    R4_S_CBRANCH_SCC1    .wave_has_tok
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_BRANCH          .wave_ntok_ok
.wave_has_tok:
    R4_S_SUB_CO_U32      15, 35, 28
    R4_S_CMP_LT_U32      15, R_IMM(32)
    R4_S_CBRANCH_SCC1    .wave_ntok_ok
    R4_S_MOV_B32         15, R_IMM(32)
.wave_ntok_ok:

    ; row_base = wg_m * 128 + nx * 32 -> s22
    R4_S_LSHL_B32        22, 2, R_IMM(7)
    R4_S_LSHL_B32        28, 21, R_IMM(5)
    R4_S_ADD_CO_U32      22, 22, 28

    ; n_blks = K >> 5 -> s17; w_row_stride = n_blks * 34 -> s16
    R4_S_LSHR_B32        17, 11, R_IMM(5)
    R4_S_MUL_I32         16, 17, R_IMM(34)
    R4_S_MOV_B32_LIT     19, 136                    ; 4 * 34
    R4_S_MOV_B32_LIT     20, 160                    ; 4 * 40

    ; W0_ptr (s[6:7]) += row_base * w_row_stride; W1_ptr (s[30:31]) = W0 + 16 * w_row_stride
    R4_S_MUL_I32         26, 22, 16
    R4_S_MUL_HI_U32      28, 22, 16
    R4_S_ADD_CO_U32      6, 6, 26
    R4_S_ADD_CO_CI_U32   7, 7, 28
    R4_S_LSHL_B32        26, 16, R_IMM(4)
    R4_S_LSHR_B32        28, 16, R_IMM(28)
    R4_S_ADD_CO_U32      30, 6, 26
    R4_S_ADD_CO_CI_U32   31, 7, 28

    ; X_ptr (s[8:9]) += wg_tok_base * x_stride
    R4_S_MUL_I32         26, 24, 14
    R4_S_MUL_HI_U32      28, 24, 14
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, 28

    ; Y0_ptr (s[4:5]) += (wg_tok_base + my*32) * y_stride + row_base * 4; Y1_ptr = Y0 + 64
    R4_S_LSHL_B32        26, 25, R_IMM(5)
    R4_S_ADD_CO_U32      26, 24, 26
    R4_S_MUL_HI_U32      28, 26, 13
    R4_S_MUL_I32         26, 26, 13
    R4_S_ADD_CO_U32      4, 4, 26
    R4_S_ADD_CO_CI_U32   5, 5, 28
    R4_S_LSHL_B32        26, 22, R_IMM(2)
    R4_S_LSHR_B32        28, 22, R_IMM(30)
    R4_S_ADD_CO_U32      4, 4, 26
    R4_S_ADD_CO_CI_U32   5, 5, 28
    R4_S_ADD_CO_U32      32, 4, R_IMM(64)
    R4_S_ADD_CO_CI_U32   33, 5, R_IMM(0)

    ; Per-lane WMMA and weight addressing
    R4_V_AND_B32_E32     54, R_IMM(31), 0           ; lane (0..31)
    R4_V_AND_B32_E32     55, R_IMM(15), 54          ; col (0..15)
    R4_V_LSHRREV_B32_E32 56, R_IMM(4), 54           ; k_half (0 or 1)

    ; Row-in-bounds masks for n0 (s29) and n1 (s34)
    R4_V_ADD_NC_U32_E32  54, 22, 55                 ; row_base + col
    R4_V_CMP_GT_U32_E32  10, 54                     ; M > row_base + col
    R4_S_MOV_B32         29, S_VCC_LO
    R4_V_ADD_NC_U32_E32  54, R_IMM(16), 54          ; row_base + 16 + col
    R4_V_CMP_GT_U32_E32  10, 54                     ; M > row_base + 16 + col
    R4_S_MOV_B32         34, S_VCC_LO
    R4_S_OR_B32          26, 29, 34
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .wave_rows_ok
    R4_S_MOV_B32         15, R_IMM(0)
.wave_rows_ok:

    ; v3 = my*4096 + col*16 + (k_half ^ (col >> 3)) * 8 (LDS A read offset)
    R4_V_LSHRREV_B32_E32 54, R_IMM(3), 55           ; col >> 3 (0 or 1)
    R4_V_XOR_B32_E32     54, R_VSRC(56), 54         ; k_half ^ (col >> 3)
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 54           ; * 8
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 55            ; col * 16
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 54
    R4_S_LSHL_B32        26, 25, R_IMM(12)          ; my * 4096
    R4_V_ADD_NC_U32_E32  3, 26, 3

    ; v4 = 8192 + my*512 + k_half*32 (LDS d_x read offset)
    R4_V_LSHLREV_B32_E32 4, R_IMM(5), 56            ; k_half * 32
    R4_S_LSHL_B32        26, 25, R_IMM(9)           ; my * 512
    R4_S_MOV_B32_LIT     28, 8192
    R4_S_ADD_CO_U32      26, 26, 28
    R4_V_ADD_NC_U32_E32  4, 26, 4

    ; v5 = col * w_row_stride; v6 = v5 + 2 + k_half * 8
    R4_V_MUL_LO_U32      5, R_VSRC(55), 16
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 56
    R4_V_ADD_NC_U32_E32  54, R_IMM(2), 54
    R4_V_ADD_NC_U32_E32  6, R_VSRC(5), 54

    ; Cooperative BM=64 X load addressing: tok = tid >> 2 (v40), blk = tid & 3 (v41)
    R4_V_LSHRREV_B32_E32 40, R_IMM(2), 0
    R4_V_AND_B32_E32     41, R_IMM(3), 0

    ; v7 = tok * x_stride + blk * 40
    R4_V_MUL_LO_U32      7, R_VSRC(40), 14
    R4_V_MUL_LO_U32      54, R_VSRC(41), R_IMM(40)
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 54

    ; slab = tok >> 4 (v55), r = tok & 15 (v56), swz = (r >> 3) & 1 (v54)
    R4_V_LSHRREV_B32_E32 55, R_IMM(4), 40
    R4_V_AND_B32_E32     56, R_IMM(15), 40
    R4_V_LSHRREV_B32_E32 54, R_IMM(3), 56

    ; v1 = slab*2048 + blk*512 + r*16 + swz*8 (LDS qs store offset for lo 8B; hi 8B is v1 ^ 8)
    R4_V_LSHLREV_B32_E32 1, R_IMM(11), 55
    R4_V_LSHLREV_B32_E32 52, R_IMM(9), 41
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 52
    R4_V_LSHLREV_B32_E32 52, R_IMM(4), 56
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 52
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 54
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 54

    ; v2 = 8192 + slab*256 + blk*64 + r*4 (LDS d_x store offset)
    R4_V_LSHLREV_B32_E32 2, R_IMM(8), 55
    R4_V_LSHLREV_B32_E32 52, R_IMM(6), 41
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 52
    R4_V_LSHLREV_B32_E32 52, R_IMM(2), 56
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 52
    R4_V_MOV_B32_LIT     52, 8192
    R4_V_ADD_NC_U32_E32  2, R_VSRC(52), 2

    ; Zero all 32 FP32 accumulators v[8:39]
%assign _r 8
%rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         18, R_IMM(0)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC0    .epilogue

    ; =========================================================================
    ; Main K-block loop: 4 Q8 blocks (128 K-elements) per iteration
    ; =========================================================================
.k_loop:
    ; rem_blks = min(4, n_blks - blk_idx) -> s23
    R4_S_SUB_CO_U32      23, 17, 18
    R4_S_CMP_LT_U32      23, R_IMM(4)
    R4_S_CBRANCH_SCC1    .rem_ok
    R4_S_MOV_B32         23, R_IMM(4)
.rem_ok:

    ; Cooperative X_q8_1 load (guarded by tok < wg_n_tok and blk < rem_blks)
    R4_V_MOV_B32_E32     42, R_IMM(0)
%assign _z 52
%rep 8
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep
    R4_V_CMP_GT_U32_E32  35, 40                     ; wg_n_tok > tok
    R4_S_MOV_B32         26, S_VCC_LO
    R4_V_CMP_GT_U32_E32  23, 41                     ; rem_blks > blk
    R4_S_AND_B32         26, 26, S_VCC_LO
    R4_S_AND_SAVEEXEC_B32 27, 26
    R4_GLOBAL_LOAD_B32   42, 7, 8, 0                ; d_x
    R4_GLOBAL_LOAD_B128  52, 7, 8, 8                ; qs[0..15]
    R4_GLOBAL_LOAD_B128  56, 7, 8, 24               ; qs[16..31]
    R4_S_MOV_B32         S_EXEC_LO, 27
    R4_S_WAIT_LOADCNT    0

    ; Store swizzled 64-bit halves to LDS 0..8191 and d_x to LDS 8192..9215
    R4_V_XOR_B32_E32     92, R_IMM(8), 1
    R4_DS_STORE_B64      1,  52, 0
    R4_DS_STORE_B64      92, 54, 0
    R4_DS_STORE_B64      1,  56, 256
    R4_DS_STORE_B64      92, 58, 256
    R4_DS_STORE_B32      2,  42, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_skip_wave

    WMMA_Q8_BLK_V2       0
    WMMA_Q8_BLK_V2       1
    WMMA_Q8_BLK_V2       2
    WMMA_Q8_BLK_V2       3

.k_skip_wave:
    R4_S_BARRIER

    ; Advance W0 += 136, W1 += 136, X += 160, blk_idx += 4
    R4_S_ADD_CO_U32      6,  6,  19
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 19
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  20
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(4)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .k_loop

    ; =========================================================================
    ; Epilogue: guarded store of Y[wave_tok_base + 0..wave_n_tok-1, row_base + 0..31]
    ; =========================================================================
.epilogue:
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_V_AND_B32_E32     54, R_IMM(31), 0
    R4_V_AND_B32_E32     55, R_IMM(15), 54          ; col (0..15)
    R4_V_LSHRREV_B32_E32 56, R_IMM(4), 54           ; k_half (0 or 1)
    R4_V_LSHLREV_B32_E32 56, R_IMM(3), 56           ; v56 = local_tok = k_half * 8

    R4_V_MUL_LO_U32      7, R_VSRC(56), 13          ; local_tok * y_stride
    R4_V_LSHLREV_B32_E32 55, R_IMM(2), 55           ; col * 4
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 55           ; v7 = lane byte offset

    ; Slab 0 (tokens 0..15)
%assign _r 0
%rep 8
    R4_V_CMP_GT_U32_E32  15, 56
    R4_S_MOV_B32         28, S_VCC_LO
    R4_S_AND_B32         26, 28, 29
    R4_S_AND_SAVEEXEC_B32 27, 26
    R4_GLOBAL_STORE_B32  7, (8 + _r), 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 27

    R4_S_AND_B32         26, 28, 34
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ep0_sn1_%+_r
    R4_S_AND_SAVEEXEC_B32 27, 26
    R4_GLOBAL_STORE_B32  7, (16 + _r), 32, 0
    R4_S_MOV_B32         S_EXEC_LO, 27
.ep0_sn1_%+_r:
    R4_V_ADD_NC_U32_E32  56, R_IMM(1), 56
    R4_V_ADD_NC_U32_E32  7, 13, 7
%assign _r (_r + 1)
%endrep

    ; Slab 1 (tokens 16..31)
    R4_S_CMP_LT_U32      R_IMM(16), 15
    R4_S_CBRANCH_SCC0    .done
    R4_V_ADD_NC_U32_E32  56, R_IMM(8), 56
    R4_S_LSHL_B32        26, 13, R_IMM(3)
    R4_V_ADD_NC_U32_E32  7, 26, 7

%assign _r 0
%rep 8
    R4_V_CMP_GT_U32_E32  15, 56
    R4_S_MOV_B32         28, S_VCC_LO
    R4_S_AND_B32         26, 28, 29
    R4_S_AND_SAVEEXEC_B32 27, 26
    R4_GLOBAL_STORE_B32  7, (24 + _r), 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 27

    R4_S_AND_B32         26, 28, 34
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ep1_sn1_%+_r
    R4_S_AND_SAVEEXEC_B32 27, 26
    R4_GLOBAL_STORE_B32  7, (32 + _r), 32, 0
    R4_S_MOV_B32         S_EXEC_LO, 27
.ep1_sn1_%+_r:
%if _r < 7
    R4_V_ADD_NC_U32_E32  56, R_IMM(1), 56
    R4_V_ADD_NC_U32_E32  7, 13, 7
%endif
%assign _r (_r + 1)
%endrep

.done:
    R4_S_ENDPGM
