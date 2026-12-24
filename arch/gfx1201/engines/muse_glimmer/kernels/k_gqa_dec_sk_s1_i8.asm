; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/muse_glimmer/kernels/k_gqa_dec_sk_s1_i8.asm
; Pure-NASM RDNA4 (gfx1201) INT8-WMMA Split-KV GQA Decode Attention, Stage 1
; (32 Q / 2 KV = 16 Q heads per KV head, HD=128, F16 KV, 1 Wave32 / WG)
;
; Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
;   - Replaces all 32x v_wmma_f32_16x16x16_f16 per 16-pos KV tile (Q_hi+Q_lo,
;     P_hi+P_lo) with 16x v_wmma_i32_16x16x16_iu8 (2x peak WMMA TOPS, 192 VGPRs):
;       * Q_i8[16, 128] quantized once into 16 VGPRs (v[80:95], raw q_scale)
;       * K_f16 prefetched in v[128:159], quantized in-register -> 8x INT8 WMMA
;         (zero LDS round-trip for K_i8)
;       * P_u8 in v[102:103] (2 VGPRs, unsigned 0..255)
;       * V_f16 prefetched in v[160:191], transposed + quantized per-dim into
;         2,048 B LDS (V_T_i8[128, 16]) + 512 B scale_v_div255[128] -> 8x INT8 WMMA
;   - Exact 80B kernarg ABI, chunk partition, finalize Q8_1 epilogue, and
;     .store_partial accumulator layout as k_gqa_dec_sk_s1.asm
;
; Launch: block_x = 32, grid_x = n_splits * (1 << log2_rows) * 2 * 32,
;         lds_bytes = 4096
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

%ifdef MG_SAFE_LOADCNT
%define SAFE_CNT(n) 0
%else
%define SAFE_CNT(n) (n)
%endif

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_WMMA_I32_16X16X16_I8_U8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x38000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_U32_F32_E32 2
    dd (0x7E000E00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_GLOBAL_STORE_B128 4               ; vaddr, vdata(4), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_STORE_B8 3
    dd (0xD8780000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

; Private 4 KiB LDS layout (1 Wave32):
;   0    .. 2047 : V_T_i8[128 dim, 16 pos] (stride 16 B)
;   2048 .. 2559 : scale_v_div255[128] (512 B)
;   2560 .. 2623 : scale_k[16] (64 B)
%define LDS_VT_I8       0
%define LDS_V_SCALE     2048
%define LDS_K_SCALE     2560

%macro QUANT4_I8_PACK 8                 ; dst, f0, f1, f2, f3, v_inv_s, vt0, vt1
    R4_V_MUL_F32_E32     %7, R_VSRC(%2), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 36, %7
    R4_V_MAX_NUM_F32_E32 %7, 37, %7
    R4_V_CVT_I32_F32_E32 %1, R_VSRC(%7)
    R4_V_AND_B32_E32     %1, 25, %1

    R4_V_MUL_F32_E32     %7, R_VSRC(%3), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 36, %7
    R4_V_MAX_NUM_F32_E32 %7, 37, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_AND_B32_E32     %8, 25, %8
    R4_V_LSHLREV_B32_E32 %8, R_IMM(8), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8

    R4_V_MUL_F32_E32     %7, R_VSRC(%4), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 36, %7
    R4_V_MAX_NUM_F32_E32 %7, 37, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_AND_B32_E32     %8, 25, %8
    R4_V_LSHLREV_B32_E32 %8, R_IMM(16), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8

    R4_V_MUL_F32_E32     %7, R_VSRC(%5), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 36, %7
    R4_V_MAX_NUM_F32_E32 %7, 37, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_LSHLREV_B32_E32 %8, R_IMM(24), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8
%endmacro

%macro ONLINE_SOFTMAX_U8_RESCALE 1
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(72), 73
    R4_V_MAX_NUM_F32_E32 105, R_VSRC(74), 75
    R4_V_MAX_NUM_F32_E32 106, R_VSRC(76), 77
    R4_V_MAX_NUM_F32_E32 107, R_VSRC(78), 79
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105
    R4_V_MAX_NUM_F32_E32 106, R_VSRC(106), 107
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 106
    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105

    R4_V_MAX_NUM_F32_E32 117, R_VSRC(5), 104
    R4_V_SUB_F32_E32     116, R_VSRC(5), 117
    R4_V_MUL_F32_LIT     116, 0x3E0295B5, 116
    R4_V_EXP_F32_E32     116, R_VSRC(116)
    R4_V_MOV_B32_E32     5, R_VSRC(117)

%assign _r 0
%rep 8
    R4_V_SUB_F32_E32     (72 + _r), R_VSRC(72 + _r), 117
    R4_V_MUL_F32_LIT     (72 + _r), 0x3E0295B5, (72 + _r)
    R4_V_EXP_F32_E32     (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep

    R4_V_ADD_F32_E32     104, R_VSRC(72), 73
    R4_V_ADD_F32_E32     105, R_VSRC(74), 75
    R4_V_ADD_F32_E32     106, R_VSRC(76), 77
    R4_V_ADD_F32_E32     107, R_VSRC(78), 79
    R4_V_ADD_F32_E32     104, R_VSRC(104), 105
    R4_V_ADD_F32_E32     106, R_VSRC(106), 107
    R4_V_ADD_F32_E32     104, R_VSRC(104), 106
    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     104, R_VSRC(104), 105
    R4_V_FMAC_F32_E32    104, R_VSRC(6), 116
    R4_V_MOV_B32_E32     6, R_VSRC(104)

    R4_S_MOV_B32_LIT     33, 0x437F0000
    R4_V_MUL_F32_E32     104, 33, 72
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 102, R_VSRC(104)

    R4_V_MUL_F32_E32     104, 33, 73
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 105, R_VSRC(104)
    R4_V_LSHLREV_B32_E32 105, R_IMM(8), 105
    R4_V_OR_B32_E32      102, R_VSRC(102), 105

    R4_V_MUL_F32_E32     104, 33, 74
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 105, R_VSRC(104)
    R4_V_LSHLREV_B32_E32 105, R_IMM(16), 105
    R4_V_OR_B32_E32      102, R_VSRC(102), 105

    R4_V_MUL_F32_E32     104, 33, 75
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 105, R_VSRC(104)
    R4_V_LSHLREV_B32_E32 105, R_IMM(24), 105
    R4_V_OR_B32_E32      102, R_VSRC(102), 105

    R4_V_MUL_F32_E32     104, 33, 76
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 103, R_VSRC(104)

    R4_V_MUL_F32_E32     104, 33, 77
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 105, R_VSRC(104)
    R4_V_LSHLREV_B32_E32 105, R_IMM(8), 105
    R4_V_OR_B32_E32      103, R_VSRC(103), 105

    R4_V_MUL_F32_E32     104, 33, 78
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 105, R_VSRC(104)
    R4_V_LSHLREV_B32_E32 105, R_IMM(16), 105
    R4_V_OR_B32_E32      103, R_VSRC(103), 105

    R4_V_MUL_F32_E32     104, 33, 79
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 105, R_VSRC(104)
    R4_V_LSHLREV_B32_E32 105, R_IMM(24), 105
    R4_V_OR_B32_E32      103, R_VSRC(103), 105

    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    %1
    R4_V_MOV_B32_E32     117, R_VSRC(116)
%assign _sr 8
%rep 32
    R4_V_DUAL_MUL_F32    _sr, R_VSRC(116), _sr, (_sr + 1), R_VSRC(117), (_sr + 1)
%assign _sr (_sr + 2)
%endrep
%1:
    R4_S_MOV_B32         30, R_IMM(0)
%endmacro

%macro WMMA_PV_I8_PAIR_16 2             ; db0, db1 (stride 16B -> 256B per db)
    R4_DS_LOAD_B64       104, 3,   ((%1) * 256)
    R4_DS_LOAD_B64       106, 3,   ((%2) * 256)
    R4_DS_LOAD_B128      108, 98,  ((%1) * 64 + 0)
    R4_DS_LOAD_B128      112, 98,  ((%1) * 64 + 16)
    R4_S_WAIT_DSCNT      3
    R4_V_WMMA_I32_16X16X16_I8_U8 72, R_VSRC(104), R_VSRC(102), R_IMM(0)
    R4_S_WAIT_DSCNT      0
%assign _k 0
%rep 4
    R4_V_CVT_F32_I32_E32 (72 + _k), R_VSRC(72 + _k)
    R4_V_FMAC_F32_E32    (8 + (%1) * 8 + _k), R_VSRC(108 + _k), (72 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_CVT_F32_I32_E32 (76 + _k), R_VSRC(76 + _k)
    R4_V_FMAC_F32_E32    (8 + (%1) * 8 + 4 + _k), R_VSRC(112 + _k), (76 + _k)
%assign _k (_k + 1)
%endrep

    R4_DS_LOAD_B128      108, 98,  ((%2) * 64 + 0)
    R4_DS_LOAD_B128      112, 98,  ((%2) * 64 + 16)
    R4_V_WMMA_I32_16X16X16_I8_U8 72, R_VSRC(106), R_VSRC(102), R_IMM(0)
    R4_S_WAIT_DSCNT      0
%assign _k 0
%rep 4
    R4_V_CVT_F32_I32_E32 (72 + _k), R_VSRC(72 + _k)
    R4_V_FMAC_F32_E32    (8 + (%2) * 8 + _k), R_VSRC(108 + _k), (72 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_CVT_F32_I32_E32 (76 + _k), R_VSRC(76 + _k)
    R4_V_FMAC_F32_E32    (8 + (%2) * 8 + 4 + _k), R_VSRC(112 + _k), (76 + _k)
%assign _k (_k + 1)
%endrep
%endmacro

%macro ISSUE_KV_LOADS 0
%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  (128 + _db * 4), 124, 8, (_db * 32)
%assign _db (_db + 1)
%endrep
%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  (160 + _db * 4), 124, 10, (_db * 32)
%assign _db (_db + 1)
%endrep
%endmacro

%macro TILE_ADDR_ISSUE 0
    R4_V_ADD_NC_U32_E32  124, 24, 1
    R4_V_CMP_LE_U32_E32  26, 124
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 124
    R4_S_AND_B32         28, S_VCC_LO, 31
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%nowrap
    R4_V_AND_B32_E32     124, 27, 124
%%nowrap:
    R4_V_LSHLREV_B32_E32 124, R_IMM(9), 124
    R4_V_ADD_NC_U32_E32  124, R_VSRC(124), 120

    R4_S_MOV_B32         22, R_IMM(1)
    R4_S_CMP_GE_U32      24, 26
    R4_S_CBRANCH_SCC0    %%partial
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC0    %%partial
    R4_S_MOV_B32         22, R_IMM(0)
    ISSUE_KV_LOADS
    R4_S_BRANCH          %%issued
%%partial:
%assign _r 128
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_S_AND_SAVEEXEC_B32 31, 28
    ISSUE_KV_LOADS
    R4_S_MOV_B32         S_EXEC_LO, 31
%%issued:
%endmacro

RDNA4_KERNEL_DESC 256, 80, 4096, 192, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_LOAD_B128       56, 0, 48
    R4_S_LOAD_B32        60, 0, 64
    R4_S_LOAD_B32        41, 0, 68
    R4_S_LOAD_B64        44, 0, 72
    R4_S_WAIT_KMCNT      0

    R4_S_AND_B32         18, 2, R_IMM(1)
    R4_S_LSHR_B32        2, 2, R_IMM(1)
    R4_S_MOV_B32         19, R_IMM(1)
    R4_S_LSHL_B32        19, 19, 60
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)
    R4_S_AND_B32         16, 2, 19
    R4_S_LSHR_B32        61, 2, 60
    R4_S_CMP_LT_U32      16, 56
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    R4_S_MUL_I32         19, 61, 56
    R4_S_ADD_CO_U32      19, 19, 16
    R4_S_LSHL_B32        32, 19, R_IMM(8)
    R4_S_LSHL_B32        33, 18, R_IMM(7)
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      58, 58, 32
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
    R4_S_LSHL_B32        32, 19, R_IMM(14)
    R4_S_LSHL_B32        33, 18, R_IMM(13)
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      4, 4, 32
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        19, 16, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B64        20, 12, 0
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ts_done
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC0    .ts_done
    R4_S_MOV_B32_LIT     19, 2047
    R4_S_SUB_CO_U32      26, 20, 19
.ts_done:

    R4_S_LSHR_B32        19, 26, 57
    R4_S_ADD_CO_U32      19, 19, 61
    R4_S_LSHL_B32        22, 19, 57
    R4_S_CMP_GE_U32      20, 22
    R4_S_CBRANCH_SCC1    .not_empty

    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 0
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  113, 5, 58, 0
    R4_GLOBAL_STORE_B32  113, 6, 58, 4
    R4_S_MOV_B32         S_EXEC_LO, 32
    R4_S_ENDPGM

.not_empty:
    R4_S_MOV_B32         19, R_IMM(1)
    R4_S_LSHL_B32        19, 19, 57
    R4_S_ADD_CO_U32      23, 22, 19
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)
    R4_S_CMP_LT_U32      20, 23
    R4_S_CBRANCH_SCC0    .tend_ok
    R4_S_MOV_B32         23, 20
.tend_ok:
    R4_S_MOV_B32         24, 22
    R4_S_CMP_LT_U32      24, 26
    R4_S_CBRANCH_SCC0    .tblk_ok
    R4_S_MOV_B32         24, 26
.tblk_ok:
    R4_S_LSHR_B32        24, 24, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)

    R4_S_MOV_B32_LIT     19, 34816
    R4_S_MUL_I32         19, 16, 19
    R4_S_LSHL_B32        32, 18, R_IMM(13)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         19, 21, 15
    R4_S_LSHL_B32        32, 18, R_IMM(8)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = m = col (0..15)
    R4_V_LSHRREV_B32_E32 121, R_IMM(4), 0           ; v121 = half (0 or 1)
    R4_V_XOR_B32_E32     4, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = (lane ^ 16) * 4

    R4_S_MOV_B32_LIT     25, 0xFF
    R4_S_MOV_B32_LIT     34, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     35, 0xFFFF
    R4_S_MOV_B32_LIT     36, 0x42FE0000
    R4_S_MOV_B32_LIT     37, 0xC2FE0000

    ; Quantize Q[16, 128] ONCE -> Q_i8 in v[80:95], v96 = amax_q / 127.0f (RAW)
    R4_V_LSHLREV_B32_E32 72, R_IMM(9), 1
    R4_V_LSHLREV_B32_E32 75, R_IMM(5), 121
    R4_V_ADD_NC_U32_E32  72, R_VSRC(72), 75
    R4_V_MOV_B32_E32     104, R_IMM(0)
    R4_V_MOV_B32_E32     73, R_VSRC(72)
    R4_S_MOV_B32         33, R_IMM(0)
.q_amax_lp:
    R4_GLOBAL_LOAD_B128  108, 73, 6, 0
    R4_GLOBAL_LOAD_B128  112, 73, 6, 16
    R4_S_WAIT_LOADCNT    0
%assign _j 0
%rep 8
    R4_V_AND_B32_E32     105, 34, (108 + _j)
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105
%assign _j (_j + 1)
%endrep
    R4_V_ADD_NC_U32_E32  73, R_IMM(64), 73
    R4_S_ADD_CO_U32      33, 33, R_IMM(1)
    R4_S_CMP_LT_U32      33, R_IMM(8)
    R4_S_CBRANCH_SCC1    .q_amax_lp

    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105

    R4_V_MUL_F32_LIT     96, 0x3C010204, 104        ; RAW q_scale
    R4_V_RCP_F32_E32     106, R_VSRC(104)
    R4_V_MUL_F32_E32     106, 36, 106
    R4_V_CMP_LT_F32_E32  R_IMM(0), 104
    R4_V_CNDMASK_B32_E32 106, R_IMM(0), 106

%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  108, 72, 6, (_db * 64 + 0)
    R4_GLOBAL_LOAD_B128  112, 72, 6, (_db * 64 + 16)
    R4_S_WAIT_LOADCNT    0
    QUANT4_I8_PACK       (80 + _db * 2 + 0), 108, 109, 110, 111, 106, 104, 105
    QUANT4_I8_PACK       (80 + _db * 2 + 1), 112, 113, 114, 115, 106, 104, 105
%assign _db (_db + 1)
%endrep

    ; Compute LDS and K/V offsets (see header):
    ;   v7   = half * 8
    ;   v120 = half * 16
    ;   v2   = half * 128 + m             (V_T_i8 ds_store_b8 base, +256 per db)
    ;   v3   = m * 16 + half * 8          (V_T_i8 ds_load_b64 base, +256 per db)
    ;   v97  = LDS_K_SCALE + half * 32    (scale_k broadcast load)
    ;   v98  = LDS_V_SCALE + half * 32    (scale_v_div255 broadcast load & store base)
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 121
    R4_V_LSHLREV_B32_E32 120, R_IMM(4), 121
    R4_V_LSHLREV_B32_E32 2, R_IMM(7), 121
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 1
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7
    R4_V_LSHLREV_B32_E32 97, R_IMM(5), 121
    R4_V_MOV_B32_LIT     104, LDS_V_SCALE
    R4_V_ADD_NC_U32_E32  98, R_VSRC(97), 104
    R4_V_MOV_B32_LIT     104, LDS_K_SCALE
    R4_V_ADD_NC_U32_E32  97, R_VSRC(97), 104

%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_S_MOV_B32_LIT     27, 4095
    R4_S_MOV_B32_LIT     29, 0xF1000000
    R4_S_MOV_B32         30, R_IMM(1)

    TILE_ADDR_ISSUE
.tile_loop:
    ; Wait for all 8 K_f16 loads (v[128:159]); keep all 8 V_f16 loads in flight
    R4_S_WAIT_LOADCNT    SAFE_CNT(8)

    ; 1. Compute amax_k[m] across all 128 dims (v[128:159] + bpermute across lane^16)
    R4_V_MOV_B32_E32     104, R_IMM(0)
%assign _r 128
%rep 32
    R4_V_AND_B32_E32     105, 35, _r
    R4_V_LSHRREV_B32_E32 106, R_IMM(16), _r
    R4_V_CVT_F32_F16_E32 105, R_VSRC(105)
    R4_V_CVT_F32_F16_E32 106, R_VSRC(106)
    R4_V_AND_B32_E32     105, 34, 105
    R4_V_AND_B32_E32     106, 34, 106
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 106
%assign _r (_r + 1)
%endrep
    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105      ; v104 = amax_k[m]

    ; Store scale_k[m] = amax_k / 127.0f to LDS_K_SCALE + m*4 (half == 0)
    R4_V_MUL_F32_LIT     105, 0x3C010204, 104
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 121
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_V_LSHLREV_B32_E32 106, R_IMM(2), 1
    R4_DS_STORE_B32      106, 105, LDS_K_SCALE
    R4_S_MOV_B32         S_EXEC_LO, 31

    ; inv_sk -> v118
    R4_V_RCP_F32_E32     118, R_VSRC(104)
    R4_V_MUL_F32_E32     118, 36, 118
    R4_V_CMP_LT_F32_E32  R_IMM(0), 104
    R4_V_CNDMASK_B32_E32 118, R_IMM(0), 118

    ; 2. Quantize K_f16 in-register (zero LDS) and fire 8x INT8 WMMA -> S_i32 in v[72:79]
%assign _db 0
%rep 8
%assign _k 0
%rep 4
    R4_V_AND_B32_E32     116, 35, (128 + _db * 4 + _k)
    R4_V_LSHRREV_B32_E32 117, R_IMM(16), (128 + _db * 4 + _k)
    R4_V_CVT_F32_F16_E32 (108 + _k * 2 + 0), R_VSRC(116)
    R4_V_CVT_F32_F16_E32 (108 + _k * 2 + 1), R_VSRC(117)
%assign _k (_k + 1)
%endrep
    QUANT4_I8_PACK       104, 108, 109, 110, 111, 118, 116, 117
    QUANT4_I8_PACK       105, 112, 113, 114, 115, 118, 116, 117
%if _db == 0
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(80), R_IMM(0)
%else
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(80 + _db * 2), R_VSRC(72)
%endif
%assign _db (_db + 1)
%endrep

    ; Convert S_i32 -> S_f32 (raw unscaled) via broadcast scale_k * q_scale
    R4_DS_LOAD_B128      108, 97, 0
    R4_DS_LOAD_B128      112, 97, 16
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _r), R_VSRC(72 + _r)
    R4_V_MUL_F32_E32     (108 + _r), R_VSRC(108 + _r), 96
    R4_V_MUL_F32_E32     (72 + _r), R_VSRC(72 + _r), (108 + _r)
%assign _r (_r + 1)
%endrep

    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .softmax
    R4_V_ADD_NC_U32_E32  118, 24, 7
    R4_V_MOV_B32_E32     117, 29
%assign _r 0
%rep 8
    R4_V_CMP_LE_U32_E32  26, 118
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 118
    R4_S_AND_B32         S_VCC_LO, S_VCC_LO, 31
    R4_V_CNDMASK_B32_E32 (72 + _r), R_VSRC(117), (72 + _r)
%if _r < 7
    R4_V_ADD_NC_U32_E32  118, R_IMM(1), 118
%endif
%assign _r (_r + 1)
%endrep

.softmax:
    ONLINE_SOFTMAX_U8_RESCALE .skip_resc

    ; 3. Wait for V_f16 (v[160:191]) -> compact loop db=0..7 into V_T_i8[128, 16] + scale_v_div255[128]
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1                ; m == 0?
    R4_S_MOV_B32         33, S_VCC_LO
    R4_V_MOV_B32_E32     100, R_VSRC(2)             ; running LDS_VT_I8 dst (+256 / db)
    R4_V_MOV_B32_E32     101, R_VSRC(98)            ; running LDS_V_SCALE dst (+64 / db)
    R4_S_MOV_B32         42, R_IMM(0)               ; db = 0..7
.vq_db_lp:
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC0    .vq_chk1
    R4_V_MOV_B32_E32     112, R_VSRC(160)
    R4_V_MOV_B32_E32     113, R_VSRC(161)
    R4_V_MOV_B32_E32     114, R_VSRC(162)
    R4_V_MOV_B32_E32     115, R_VSRC(163)
    R4_S_BRANCH          .vq_have4
.vq_chk1:
    R4_S_CMP_EQ_U32      42, R_IMM(1)
    R4_S_CBRANCH_SCC0    .vq_chk2
    R4_V_MOV_B32_E32     112, R_VSRC(164)
    R4_V_MOV_B32_E32     113, R_VSRC(165)
    R4_V_MOV_B32_E32     114, R_VSRC(166)
    R4_V_MOV_B32_E32     115, R_VSRC(167)
    R4_S_BRANCH          .vq_have4
.vq_chk2:
    R4_S_CMP_EQ_U32      42, R_IMM(2)
    R4_S_CBRANCH_SCC0    .vq_chk3
    R4_V_MOV_B32_E32     112, R_VSRC(168)
    R4_V_MOV_B32_E32     113, R_VSRC(169)
    R4_V_MOV_B32_E32     114, R_VSRC(170)
    R4_V_MOV_B32_E32     115, R_VSRC(171)
    R4_S_BRANCH          .vq_have4
.vq_chk3:
    R4_S_CMP_EQ_U32      42, R_IMM(3)
    R4_S_CBRANCH_SCC0    .vq_chk4
    R4_V_MOV_B32_E32     112, R_VSRC(172)
    R4_V_MOV_B32_E32     113, R_VSRC(173)
    R4_V_MOV_B32_E32     114, R_VSRC(174)
    R4_V_MOV_B32_E32     115, R_VSRC(175)
    R4_S_BRANCH          .vq_have4
.vq_chk4:
    R4_S_CMP_EQ_U32      42, R_IMM(4)
    R4_S_CBRANCH_SCC0    .vq_chk5
    R4_V_MOV_B32_E32     112, R_VSRC(176)
    R4_V_MOV_B32_E32     113, R_VSRC(177)
    R4_V_MOV_B32_E32     114, R_VSRC(178)
    R4_V_MOV_B32_E32     115, R_VSRC(179)
    R4_S_BRANCH          .vq_have4
.vq_chk5:
    R4_S_CMP_EQ_U32      42, R_IMM(5)
    R4_S_CBRANCH_SCC0    .vq_chk6
    R4_V_MOV_B32_E32     112, R_VSRC(180)
    R4_V_MOV_B32_E32     113, R_VSRC(181)
    R4_V_MOV_B32_E32     114, R_VSRC(182)
    R4_V_MOV_B32_E32     115, R_VSRC(183)
    R4_S_BRANCH          .vq_have4
.vq_chk6:
    R4_S_CMP_EQ_U32      42, R_IMM(6)
    R4_S_CBRANCH_SCC0    .vq_chk7
    R4_V_MOV_B32_E32     112, R_VSRC(184)
    R4_V_MOV_B32_E32     113, R_VSRC(185)
    R4_V_MOV_B32_E32     114, R_VSRC(186)
    R4_V_MOV_B32_E32     115, R_VSRC(187)
    R4_S_BRANCH          .vq_have4
.vq_chk7:
    R4_V_MOV_B32_E32     112, R_VSRC(188)
    R4_V_MOV_B32_E32     113, R_VSRC(189)
    R4_V_MOV_B32_E32     114, R_VSRC(190)
    R4_V_MOV_B32_E32     115, R_VSRC(191)
.vq_have4:
%assign _k 0
%rep 4
    R4_V_AND_B32_E32     116, 35, (112 + _k)
    R4_V_LSHRREV_B32_E32 117, R_IMM(16), (112 + _k)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 0), R_VSRC(116)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 1), R_VSRC(117)
%assign _k (_k + 1)
%endrep
%assign _d 0
%rep 8
    R4_V_AND_B32_E32     112, 34, (104 + _d)
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x00B1
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x004E
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0164
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0168
    R4_V_MUL_F32_LIT     113, 0x38018388, 112
    R4_S_AND_SAVEEXEC_B32 31, 33
    R4_DS_STORE_B32      101, 113, (_d * 4)
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_V_RCP_F32_E32     114, R_VSRC(112)
    R4_V_MUL_F32_E32     114, 36, 114
    R4_V_CMP_LT_F32_E32  R_IMM(0), 112
    R4_V_CNDMASK_B32_E32 114, R_IMM(0), 114
    R4_V_MUL_F32_E32     115, R_VSRC(104 + _d), 114
    R4_V_RNDNE_F32_E32   115, R_VSRC(115)
    R4_V_MIN_NUM_F32_E32 115, 36, 115
    R4_V_MAX_NUM_F32_E32 115, 37, 115
    R4_V_CVT_I32_F32_E32 115, R_VSRC(115)
    R4_DS_STORE_B8       100, 115, (_d * 16)
%assign _d (_d + 1)
%endrep
    R4_V_MOV_B32_LIT     116, 256
    R4_V_ADD_NC_U32_E32  100, R_VSRC(100), 116
    R4_V_ADD_NC_U32_E32  101, R_IMM(64), 101
    R4_S_ADD_CO_U32      42, 42, R_IMM(1)
    R4_S_CMP_LT_U32      42, R_IMM(8)
    R4_S_CBRANCH_SCC1    .vq_db_lp
    R4_S_WAIT_DSCNT      0

    ; Prefetch next tile's K/V behind this tile's 8x V_T_i8 @ P_u8 WMMA
    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_GE_U32      23, 24
    R4_S_CBRANCH_SCC0    .no_next
    TILE_ADDR_ISSUE
.no_next:
    WMMA_PV_I8_PAIR_16   0, 1
    WMMA_PV_I8_PAIR_16   2, 3
    WMMA_PV_I8_PAIR_16   4, 5
    WMMA_PV_I8_PAIR_16   6, 7

    R4_S_CMP_GE_U32      23, 24
    R4_S_CBRANCH_SCC1    .tile_loop

    ; Single-split finalize (finalize == 1): normalize, sigmoid-gate, inline Q8_1
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store_partial

    ; out_q8 base s[4:5] = s[44:45] + row * 5120 (WAVE32_QUANT_Q8_1 adds kvh*16*160)
    R4_S_MOV_B32_LIT     19, 5120
    R4_S_MUL_I32         19, 16, 19
    R4_S_ADD_CO_U32      4, 44, 19
    R4_S_ADD_CO_CI_U32   5, 45, R_IMM(0)

    ; gate ptr s[22:23] = Q ptr (s[6:7]) + 18432
    R4_S_MOV_B32_LIT     19, 18432
    R4_S_ADD_CO_U32      22, 6, 19
    R4_S_ADD_CO_CI_U32   23, 7, R_IMM(0)

    R4_V_RCP_F32_E32     116, R_VSRC(6)
    R4_V_MOV_B32_E32     117, R_VSRC(116)
%assign _r 8
%rep 32
    R4_V_DUAL_MUL_F32    _r, R_VSRC(116), _r, (_r + 1), R_VSRC(117), (_r + 1)
%assign _r (_r + 2)
%endrep

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; lane * 4
    R4_V_LSHLREV_B32_E32 118, R_IMM(7), 1           ; col * 128
    R4_V_LSHLREV_B32_E32 119, R_IMM(5), 121         ; half * 32
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119      ; LDS store addr (wave_lds = 0)

    R4_S_MOV_B32_LIT     29, 128
    R4_S_MOV_B32_LIT     30, 512

%macro FIN_EPILOGUE_CHUNK 1
    %assign _ob0 (8 + (%1) * 16)
    %assign _ob1 (_ob0 + 8)
    R4_DS_STORE_B128     118, (_ob0 + 0), 0
    R4_DS_STORE_B128     118, (_ob0 + 4), 16
    R4_DS_STORE_B128     118, (_ob1 + 0), 64
    R4_DS_STORE_B128     118, (_ob1 + 4), 80
    R4_S_WAIT_DSCNT      0

    R4_V_MOV_B32_E32     7, R_VSRC(2)
    R4_S_MOV_B32         24, 22
    R4_S_MOV_B32         25, 23
    R4_S_LSHL_B32        19, 18, R_IMM(4)
    R4_S_MOV_B32         26, R_IMM(0)
%%ch_lp:
    R4_DS_LOAD_B32       114, 7, 0
    R4_GLOBAL_LOAD_B32   115, 2, 24, ((%1) * 128)
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0

    R4_V_MUL_F32_LIT     115, 0xBFB8AA3B, 115
    R4_V_EXP_F32_E32     115, R_VSRC(115)
    R4_V_ADD_F32_E32     115, R_F1, 115
    R4_V_RCP_F32_E32     115, R_VSRC(115)
    R4_V_MUL_F32_E32     114, R_VSRC(114), 115

    R4_S_LSHL_B32        27, 19, R_IMM(7)
%if (%1) > 0
    R4_S_MOV_B32_LIT     31, ((%1) * 32)
    R4_S_ADD_CO_U32      27, 27, 31
%endif
    R4_V_ADD_NC_U32_E32  6, 27, 0

    WAVE32_QUANT_Q8_1    114, 6, 4, 80, 32

    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, R_IMM(16)
    R4_S_CBRANCH_SCC1    %%ch_lp
%endmacro

    FIN_EPILOGUE_CHUNK   0
    FIN_EPILOGUE_CHUNK   1
    FIN_EPILOGUE_CHUNK   2
    FIN_EPILOGUE_CHUNK   3
    R4_S_ENDPGM

.store_partial:
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 0
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  113, 5, 58, 0
    R4_GLOBAL_STORE_B32  113, 6, 58, 4
    R4_S_MOV_B32         S_EXEC_LO, 32

    R4_V_LSHLREV_B32_E32 113, R_IMM(4), 0
%assign _j 0
%rep 16
    R4_GLOBAL_STORE_B128 113, (8 + _j * 4), 4, (_j * 512)
%assign _j (_j + 1)
%endrep
    R4_S_ENDPGM
