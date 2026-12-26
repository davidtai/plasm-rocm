; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_moe_gu_q5k_pf.asm
; RDNA4 (gfx1201) Grouped-Expert Prefill MoE Gate+Up Q5_K x Q8_1 WMMA + SITU.
;
; Grid: 128 experts x 36 output blocks of 32 pairs (4608 WGs), block_x = 128.
; Waves 0..1 compute Gate rows 0..15 / 16..31; Waves 2..3 compute Up rows
; 0..15 / 16..31 in 64-token tiles (4 x 16-token slabs), 2 x 128-K stages per
; Q5_K super-block (9 super-blocks = K 2304).
;
; Kernarg (48B):
;   +0x00 u64 mid_q8  (Q8_1[B, 8, 36], slot_stride=1440 B)
;   +0x08 u64 W_q5k   (Q5_K[128, 2304, 2304], row=1584 B, exp=3649536 B)
;   +0x10 u64 x_q8    (Q8_1[B, 72], tok_stride=2880 B)
;   +0x18 u64 exp_cnt (U32[128])
;   +0x20 u64 exp_off (U32[129])
;   +0x28 u64 sorted  (U32[B * 8], packed = (tok << 3) | slot)
; Launch: block_x = 128, grid_x = 128 * 36 * 128, lds_bytes = 11008
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 48, 11008, 120, 0, 0x80
times (256 - 64) db 0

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

; Unpack two 4-byte qs words + two qh words into 5-bit i8 weights (dst_b0, dst_b1).
%macro Q5K_UNPACK_HALF16 5          ; g_local (0..1), qs_reg, qh_reg, dst_b0, dst_b1
    %assign _b0 (2 * (%1))
    %assign _b1 (2 * (%1) + 1)
%assign _j 0
%rep 2
    R4_V_AND_B32_E32     ((%4) + _j), 43, ((%2) + _j)
%if _b0 > 0
    R4_V_LSHRREV_B32_E32 116, R_IMM(_b0), ((%3) + _j)
    R4_V_AND_B32_E32     116, 45, 116
%else
    R4_V_AND_B32_E32     116, 45, ((%3) + _j)
%endif
    R4_V_LSHLREV_B32_E32 116, R_IMM(4), 116
    R4_V_OR_B32_E32      ((%4) + _j), R_VSRC((%4) + _j), 116

    R4_V_LSHRREV_B32_E32 ((%5) + _j), R_IMM(4), ((%2) + _j)
    R4_V_AND_B32_E32     ((%5) + _j), 43, ((%5) + _j)
    R4_V_LSHRREV_B32_E32 116, R_IMM(_b1), ((%3) + _j)
    R4_V_AND_B32_E32     116, 45, 116
    R4_V_LSHLREV_B32_E32 116, R_IMM(4), 116
    R4_V_OR_B32_E32      ((%5) + _j), R_VSRC((%5) + _j), 116
%assign _j (_j + 1)
%endrep
%endmacro

; Accumulate a_r += (sc * dx) * c_r - (m * sx) using VOPD dual-issue.
; Inputs: dx in v[68:75], sx in v[76:83], sc in v92/v93, m in v94/v95.
%macro VOPD_Q5K_ACC8 2              ; c_r, a_r
    R4_V_DUAL_MUL_F32    68, R_VSRC(92), 68, 69, R_VSRC(93), 69
    R4_V_DUAL_MUL_F32    70, R_VSRC(92), 70, 71, R_VSRC(93), 71
    R4_V_DUAL_MUL_F32    72, R_VSRC(92), 72, 73, R_VSRC(93), 73
    R4_V_DUAL_MUL_F32    74, R_VSRC(92), 74, 75, R_VSRC(93), 75
    R4_V_DUAL_MUL_F32    76, R_VSRC(94), 76, 77, R_VSRC(95), 77
    R4_V_DUAL_MUL_F32    78, R_VSRC(94), 78, 79, R_VSRC(95), 79
    R4_V_DUAL_MUL_F32    80, R_VSRC(94), 80, 81, R_VSRC(95), 81
    R4_V_DUAL_MUL_F32    82, R_VSRC(94), 82, 83, R_VSRC(95), 83
    R4_V_DUAL_FMAC_F32   ((%2)+0), R_VSRC(68), ((%1)+0), ((%2)+1), R_VSRC(69), ((%1)+1)
    R4_V_DUAL_FMAC_F32   ((%2)+2), R_VSRC(70), ((%1)+2), ((%2)+3), R_VSRC(71), ((%1)+3)
    R4_V_DUAL_FMAC_F32   ((%2)+4), R_VSRC(72), ((%1)+4), ((%2)+5), R_VSRC(73), ((%1)+5)
    R4_V_DUAL_FMAC_F32   ((%2)+6), R_VSRC(74), ((%1)+6), ((%2)+7), R_VSRC(75), ((%1)+7)
    R4_V_DUAL_FMAC_F32   ((%2)+0), R_FN1, 76, ((%2)+1), R_FN1, 77
    R4_V_DUAL_FMAC_F32   ((%2)+2), R_FN1, 78, ((%2)+3), R_FN1, 79
    R4_V_DUAL_FMAC_F32   ((%2)+4), R_FN1, 80, ((%2)+5), R_FN1, 81
    R4_V_DUAL_FMAC_F32   ((%2)+6), R_FN1, 82, ((%2)+7), R_FN1, 83
%endmacro

; Q5_K 32-weight sub-step over up to 4 M-slabs (136 B/row LDS_X).
%macro WMMA_Q5K_BLK32 6             ; w0, w1, a_off, dx_off, sc_v, negm_v
    R4_V_MOV_B32_E32     92, R_VSRC(%5)
    R4_V_MOV_B32_E32     93, R_VSRC(%5)
    R4_V_MOV_B32_E32     94, R_VSRC(%6)
    R4_V_MOV_B32_E32     95, R_VSRC(%6)

    R4_DS_LOAD_B64       68, 1, ((%3) + 0)
    R4_DS_LOAD_B64       70, 1, ((%3) + 16)
    R4_S_CMP_LT_U32      R_IMM(16), 33
    R4_S_CBRANCH_SCC0    %%m0_only
    R4_DS_LOAD_B64       72, 1, ((%3) + 2176)
    R4_DS_LOAD_B64       74, 1, ((%3) + 2176 + 16)
    R4_S_WAIT_DSCNT      2
    R4_V_WMMA_I32_16X16X16_I8 84,  R_VSRC(68), R_VSRC(%1), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 84,  R_VSRC(70), R_VSRC(%2), R_VSRC(84)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 108, R_VSRC(72), R_VSRC(%1), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 108, R_VSRC(74), R_VSRC(%2), R_VSRC(108)

    R4_DS_LOAD_B128      68, 2, ((%4) + 0)
    R4_DS_LOAD_B128      72, 2, ((%4) + 16)
    R4_DS_LOAD_B128      76, 2, (1024 + (%4) + 0)
    R4_DS_LOAD_B128      80, 2, (1024 + (%4) + 16)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (84 + _r), R_VSRC(84 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    VOPD_Q5K_ACC8        84, 8

    R4_DS_LOAD_B128      68, 2, ((%4) + 64)
    R4_DS_LOAD_B128      72, 2, ((%4) + 80)
    R4_DS_LOAD_B128      76, 2, (1024 + (%4) + 64)
    R4_DS_LOAD_B128      80, 2, (1024 + (%4) + 80)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (108 + _r), R_VSRC(108 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    VOPD_Q5K_ACC8        108, 16

    R4_S_CMP_LT_U32      R_IMM(32), 33
    R4_S_CBRANCH_SCC0    %%blk_done

    R4_DS_LOAD_B64       68, 1, ((%3) + 4352)
    R4_DS_LOAD_B64       70, 1, ((%3) + 4352 + 16)
    R4_S_CMP_LT_U32      R_IMM(48), 33
    R4_S_CBRANCH_SCC0    %%m2_only
    R4_DS_LOAD_B64       72, 1, ((%3) + 6528)
    R4_DS_LOAD_B64       74, 1, ((%3) + 6528 + 16)
    R4_S_WAIT_DSCNT      2
    R4_V_WMMA_I32_16X16X16_I8 84,  R_VSRC(68), R_VSRC(%1), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 84,  R_VSRC(70), R_VSRC(%2), R_VSRC(84)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 108, R_VSRC(72), R_VSRC(%1), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 108, R_VSRC(74), R_VSRC(%2), R_VSRC(108)

    R4_DS_LOAD_B128      68, 2, ((%4) + 128)
    R4_DS_LOAD_B128      72, 2, ((%4) + 144)
    R4_DS_LOAD_B128      76, 2, (1024 + (%4) + 128)
    R4_DS_LOAD_B128      80, 2, (1024 + (%4) + 144)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (84 + _r), R_VSRC(84 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    VOPD_Q5K_ACC8        84, 24

    R4_DS_LOAD_B128      68, 2, ((%4) + 192)
    R4_DS_LOAD_B128      72, 2, ((%4) + 208)
    R4_DS_LOAD_B128      76, 2, (1024 + (%4) + 192)
    R4_DS_LOAD_B128      80, 2, (1024 + (%4) + 208)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (108 + _r), R_VSRC(108 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    VOPD_Q5K_ACC8        108, 32
    R4_S_BRANCH          %%blk_done

%%m0_only:
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 84, R_VSRC(68), R_VSRC(%1), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 84, R_VSRC(70), R_VSRC(%2), R_VSRC(84)
    R4_DS_LOAD_B128      68, 2, ((%4) + 0)
    R4_DS_LOAD_B128      72, 2, ((%4) + 16)
    R4_DS_LOAD_B128      76, 2, (1024 + (%4) + 0)
    R4_DS_LOAD_B128      80, 2, (1024 + (%4) + 16)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (84 + _r), R_VSRC(84 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    VOPD_Q5K_ACC8        84, 8
    R4_S_BRANCH          %%blk_done

%%m2_only:
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 84, R_VSRC(68), R_VSRC(%1), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 84, R_VSRC(70), R_VSRC(%2), R_VSRC(84)
    R4_DS_LOAD_B128      68, 2, ((%4) + 128)
    R4_DS_LOAD_B128      72, 2, ((%4) + 144)
    R4_DS_LOAD_B128      76, 2, (1024 + (%4) + 128)
    R4_DS_LOAD_B128      80, 2, (1024 + (%4) + 144)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (84 + _r), R_VSRC(84 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    VOPD_Q5K_ACC8        84, 24
%%blk_done:
%endmacro

; Process one 64-weight Q5_K group g_local (0..1) inside the 128-K stage.
%macro WMMA_Q5K_GRP_BM64 3          ; g_local (0..1), qs_h0_reg, qs_h1_reg
    %assign _g   (%1)
    %assign _lb0 (2 * _g)
    %assign _lb1 (2 * _g + 1)
    %assign _sh0 (_g * 16)
    %assign _sh1 (_g * 16 + 8)

    ; Extract scale/min for blocks _lb0 and _lb1 (v50 is -dmin)
    R4_V_BFE_U32         104, R_VSRC(51), R_IMM(_sh0), R_IMM(8)
    R4_V_BFE_U32         105, R_VSRC(52), R_IMM(_sh0), R_IMM(8)
    R4_V_BFE_U32         106, R_VSRC(51), R_IMM(_sh1), R_IMM(8)
    R4_V_BFE_U32         107, R_VSRC(52), R_IMM(_sh1), R_IMM(8)
    R4_V_CVT_F32_U32_E32 104, R_VSRC(104)
    R4_V_CVT_F32_U32_E32 105, R_VSRC(105)
    R4_V_CVT_F32_U32_E32 106, R_VSRC(106)
    R4_V_CVT_F32_U32_E32 107, R_VSRC(107)
    R4_V_MUL_F32_E32     104, R_VSRC(49), 104
    R4_V_MUL_F32_E32     105, R_VSRC(50), 105
    R4_V_MUL_F32_E32     106, R_VSRC(49), 106
    R4_V_MUL_F32_E32     107, R_VSRC(50), 107

    Q5K_UNPACK_HALF16    _g, (%2), 56, 96, 100
    Q5K_UNPACK_HALF16    _g, (%3), 58, 98, 102

    WMMA_Q5K_BLK32       96,  98,  (_lb0 * 32), (_lb0 * 256), 104, 105
    WMMA_Q5K_BLK32       100, 102, (_lb1 * 32), (_lb1 * 256), 106, 107
%endmacro

%macro LOAD_X_SLAB 5
%if (%1) > 0
    R4_S_CMP_LT_U32      R_IMM((%1) * 16), 33
    R4_S_CBRANCH_SCC0    %%skip_ld
%endif
    R4_V_MOV_B32_E32     ((%4)+0), R_IMM(0)
    R4_V_MOV_B32_E32     ((%4)+1), R_IMM(0)
    R4_V_MOV_B32_E32     ((%4)+2), R_IMM(0)
    R4_V_MOV_B32_E32     ((%4)+3), R_IMM(0)
    R4_V_MOV_B32_E32     ((%5)+0), R_IMM(0)
    R4_V_MOV_B32_E32     ((%5)+1), R_IMM(0)
%if (%1) == 0
    R4_V_CMP_GT_U32_E32  33, 40
%else
    R4_V_ADD_NC_U32_E32  92, R_IMM((%1) * 16), 40
    R4_V_CMP_GT_U32_E32  33, 92
%endif
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_GLOBAL_LOAD_B128  (%4), (%3), 26, 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 41, S_VCC_LO
    R4_GLOBAL_LOAD_B64   (%5), (%2), 26, 0
    R4_S_MOV_B32         S_EXEC_LO, 40
%%skip_ld:
%endmacro

%macro STORE_X_SLAB 3
%if (%1) > 0
    R4_S_CMP_LT_U32      R_IMM((%1) * 16), 33
    R4_S_CBRANCH_SCC0    %%skip_st
%endif
    R4_DS_STORE_B64      5, ((%2)+0), ((%1) * 2176 + 0)
    R4_DS_STORE_B64      5, ((%2)+2), ((%1) * 2176 + 8)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_DS_STORE_B32      6, ((%3)+0), ((%1) * 64)
    R4_DS_STORE_B32      6, ((%3)+1), (1024 + (%1) * 64)
    R4_S_MOV_B32         S_EXEC_LO, 40
%%skip_st:
%endmacro

%macro STABLE_TANH 4
    R4_V_AND_B32_E32     %3, 46, %2
    R4_V_AND_B32_E32     %4, 47, %2
    R4_V_MUL_F32_LIT     %3, 0xC038AA3B, %3
    R4_V_EXP_F32_E32     %3, R_VSRC(%3)
    R4_V_SUB_F32_E32     %1, R_F1, %3
    R4_V_ADD_F32_E32     %3, R_F1, %3
    R4_V_RCP_F32_E32     %3, R_VSRC(%3)
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), %3
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %4
%endmacro

%macro WAVE32_QUANT_Q8_1 5
    %assign _val  (%1)
    %assign _gid  (%2)
    %assign _sbas (%3)
    %assign _vt   (%4)
    %assign _st   (%5)

    R4_V_AND_B32_E32     (_vt+0), R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 (_vt+1), R_IMM(5), _gid
    R4_V_READFIRSTLANE_B32 (_st+2), (_vt+1)
    R4_S_MUL_I32         (_st+2), (_st+2), R_IMM(40)
    R4_S_ADD_CO_U32      (_st+0), (_sbas+0), (_st+2)
    R4_S_ADD_CO_CI_U32   (_st+1), (_sbas+1), R_IMM(0)

    R4_S_MOV_B32_LIT     (_st+2), 0x7FFFFFFF
    R4_V_AND_B32_E32     (_vt+1), (_st+2), _val
    R4_COLL_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x00B1
    R4_COLL_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x004E
    R4_COLL_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x0164
    R4_COLL_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x0168
    R4_V_XOR_B32_E32     (_vt+2), R_IMM(16), (_vt+0)
    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(2), (_vt+2)
    R4_DS_BPERMUTE_B32   (_vt+3), (_vt+2), (_vt+1)
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 (_vt+1), R_VSRC(_vt+1), (_vt+3)

    R4_V_MUL_F32_LIT     (_vt+4), 0x3C010204, (_vt+1)
    R4_V_RCP_F32_E32     (_vt+2), R_VSRC(_vt+1)
    R4_V_MUL_F32_LIT     (_vt+2), 0x42FE0000, (_vt+2)
    R4_V_CMP_LT_F32_E32  R_IMM(0), (_vt+1)
    R4_V_CNDMASK_B32_E32 (_vt+2), R_IMM(0), (_vt+2)

    R4_V_MUL_F32_E32     (_vt+3), R_VSRC(_val), (_vt+2)
    R4_V_RNDNE_F32_E32   (_vt+3), R_VSRC(_vt+3)
    R4_V_CMP_EQ_F32_E32  R_VSRC(_vt+3), (_vt+3)
    R4_V_CNDMASK_B32_E32 (_vt+3), R_IMM(0), (_vt+3)
    R4_S_MOV_B32_LIT     (_st+2), 0x42FE0000
    R4_S_MOV_B32_LIT     (_st+3), 0xC2FE0000
    R4_V_MIN_NUM_F32_E32 (_vt+3), (_st+2), (_vt+3)
    R4_V_MAX_NUM_F32_E32 (_vt+3), (_st+3), (_vt+3)
    R4_V_CVT_I32_F32_E32 (_vt+5), R_VSRC(_vt+3)

    R4_V_MOV_B32_E32     (_vt+6), R_VSRC(_vt+3)
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x00B1
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x004E
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x0164
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x0168
    R4_V_XOR_B32_E32     (_vt+2), R_IMM(16), (_vt+0)
    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(2), (_vt+2)
    R4_DS_BPERMUTE_B32   (_vt+7), (_vt+2), (_vt+6)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     (_vt+6), R_VSRC(_vt+6), (_vt+7)
    R4_V_MUL_F32_E32     (_vt+6), R_VSRC(_vt+4), (_vt+6)

    R4_S_MOV_B32_LIT     (_st+2), 0xFF
    R4_V_AND_B32_E32     (_vt+5), (_st+2), (_vt+5)
    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(4), (_vt+0)
    R4_V_ADD_NC_U32_E32  (_vt+3), R_IMM(4), (_vt+2)
    R4_V_ADD_NC_U32_E32  (_vt+7), R_IMM(8), (_vt+2)
    R4_V_ADD_NC_U32_E32  (_vt+1), R_IMM(12), (_vt+2)
    R4_DS_BPERMUTE_B32   (_vt+8), (_vt+2), (_vt+5)
    R4_DS_BPERMUTE_B32   (_vt+9), (_vt+3), (_vt+5)
    R4_DS_BPERMUTE_B32   (_vt+10), (_vt+7), (_vt+5)
    R4_DS_BPERMUTE_B32   (_vt+11), (_vt+1), (_vt+5)
    R4_S_WAIT_DSCNT      0

    R4_V_LSHLREV_B32_E32 (_vt+9), R_IMM(8), (_vt+9)
    R4_V_OR_B32_E32      (_vt+8), R_VSRC(_vt+8), (_vt+9)
    R4_V_LSHLREV_B32_E32 (_vt+10), R_IMM(16), (_vt+10)
    R4_V_OR_B32_E32      (_vt+8), R_VSRC(_vt+8), (_vt+10)
    R4_V_LSHLREV_B32_E32 (_vt+11), R_IMM(24), (_vt+11)
    R4_V_OR_B32_E32      (_vt+8), R_VSRC(_vt+8), (_vt+11)

    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(2), (_vt+0)
    R4_V_CMP_GT_U32_E32  R_IMM(8), (_vt+0)
    R4_S_AND_SAVEEXEC_B32 (_st+4), S_VCC_LO
    R4_GLOBAL_STORE_B32  (_vt+2), (_vt+8), (_st+0), 8

    R4_V_CMP_EQ_U32_E32  R_IMM(0), (_vt+0)
    R4_S_AND_SAVEEXEC_B32 (_st+5), S_VCC_LO
    R4_GLOBAL_STORE_B32  (_vt+2), (_vt+4), (_st+0), 0
    R4_GLOBAL_STORE_B32  (_vt+2), (_vt+6), (_st+0), 4
    R4_S_MOV_B32         S_EXEC_LO, (_st+4)
%endmacro

%macro EPILOGUE_GU_SLAB 2
%if (%1) > 0
    R4_S_CMP_LT_U32      R_IMM((%1) * 16), 33
    R4_S_CBRANCH_SCC0    .epi_done
%endif
%assign _r 0
%rep 8
    R4_DS_STORE_B32      55, ((%2) + _r), (_r * 128)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32         34, R_IMM(0)
%%q_loop:
    R4_S_LSHL_B32        38, 20, R_IMM(2)
    R4_S_ADD_CO_U32      38, 38, 34
    R4_S_ADD_CO_U32      35, 38, R_IMM((%1) * 16)
    R4_S_CMP_LT_U32      35, 33
    R4_S_CBRANCH_SCC0    %%q_done

    R4_S_LSHL_B32        40, 35, R_IMM(2)
    R4_V_MOV_B32_E32     56, 40
    R4_DS_LOAD_B32       56, 56, 0                  ; packed[t_idx]

    R4_S_LSHL_B32        40, 38, R_IMM(7)
    R4_V_LSHLREV_B32_E32 59, R_IMM(2), 52
    R4_V_ADD_NC_U32_E32  59, 40, 59
    R4_DS_LOAD_B32       57, 59, 256                ; gate
    R4_DS_LOAD_B32       58, 59, 2304               ; up
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 40, 56
    R4_S_MOV_B32_LIT     41, 1440
    R4_S_MUL_I32         50, 40, 41
    R4_S_MUL_HI_U32      51, 40, 41
    R4_S_MUL_I32         41, 17, R_IMM(40)
    R4_S_ADD_CO_U32      50, 50, 41
    R4_S_ADD_CO_CI_U32   51, 51, R_IMM(0)
    R4_S_ADD_CO_U32      36, 4, 50
    R4_S_ADD_CO_CI_U32   37, 5, 51

    ; SITU(g, u)
    R4_V_MUL_F32_LIT     59, 0x3E800000, 57
    STABLE_TANH          60, 59, 61, 62
    R4_V_MUL_F32_E32     60, R_F4, 60

    R4_V_MUL_F32_LIT     61, 0xBFB8AA3B, 57
    R4_V_EXP_F32_E32     61, R_VSRC(61)
    R4_V_ADD_F32_E32     61, R_F1, 61
    R4_V_RCP_F32_E32     61, R_VSRC(61)
    R4_V_MUL_F32_E32     60, R_VSRC(60), 61

    R4_V_MUL_F32_LIT     59, 0x3D23D70A, 58
    STABLE_TANH          61, 59, 62, 63
    R4_V_MUL_F32_LIT     61, 0x41C80000, 61
    R4_V_MUL_F32_E32     57, R_VSRC(60), 61

    WAVE32_QUANT_Q8_1    57, 52, 36, 60, 52

    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_CMP_LT_U32      34, R_IMM(4)
    R4_S_CBRANCH_SCC1    %%q_loop
%%q_done:
    R4_S_BARRIER
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = e * 36 + out_blk
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=mid, s[6:7]=W, s[8:9]=x, s[10:11]=cnt
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=off, s[14:15]=sorted
    R4_S_WAIT_KMCNT      0

    ; Exact divmod by 36: s16 = e (0..127), s17 = out_blk (0..35)
    R4_COLL_S_MUL_HI_U32_LIT 16, 2, 0xE38E38E4
    R4_S_LSHR_B32        16, 16, R_IMM(5)
    R4_S_MUL_I32         17, 16, R_IMM(36)
    R4_S_SUB_CO_U32      17, 2, 17

    R4_S_LSHL_B32        18, 16, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 18
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B32        18, 10, 0                  ; s18 = exp_cnt[e]
    R4_S_LOAD_B32        19, 12, 0                  ; s19 = exp_off[e]
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; Wave geometry: waves 0..1 = Gate (0..15 / 16..31), waves 2..3 = Up (0..15 / 16..31)
    R4_V_LSHRREV_B32_E32 68, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 20, 68                   ; s20 = wave_id (0..3)

    ; W_wave_base = W_q5k + e * 3649536 + (out_blk*32 + (wave_id&1)*16 + (wave_id>>1)*1152)*1584
    R4_S_MOV_B32_LIT     40, 3649536
    R4_S_MUL_I32         50, 16, 40
    R4_S_MUL_HI_U32      51, 16, 40
    R4_S_ADD_CO_U32      22, 6, 50
    R4_S_ADD_CO_CI_U32   23, 7, 51

    R4_S_LSHL_B32        40, 17, R_IMM(5)
    R4_S_AND_B32         41, 20, R_IMM(1)
    R4_S_LSHL_B32        41, 41, R_IMM(4)
    R4_S_ADD_CO_U32      40, 40, 41
    R4_S_LSHR_B32        41, 20, R_IMM(1)
    R4_S_MOV_B32_LIT     50, 1152
    R4_S_MUL_I32         41, 41, 50
    R4_S_ADD_CO_U32      40, 40, 41
    R4_S_MOV_B32_LIT     50, 1584
    R4_S_MUL_I32         50, 40, 50
    R4_S_ADD_CO_U32      22, 22, 50
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)

    ; Per-lane WMMA and weight offsets
    R4_V_AND_B32_E32     68, R_IMM(31), 0           ; lane
    R4_V_AND_B32_E32     69, R_IMM(15), 68          ; col (0..15)
    R4_V_LSHRREV_B32_E32 70, R_IMM(4), 68           ; k_half (0 or 1)

    ; LDS_X at [256..8959] (64 x 136 B), LDS_DX at [8960..9983], LDS_SX at [9984..11007]
    R4_S_MOV_B32_LIT     40, 136
    R4_V_MUL_LO_U32      1, R_VSRC(69), 40
    R4_V_LSHLREV_B32_E32 71, R_IMM(3), 70
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 71
    R4_V_MOV_B32_LIT     71, 256
    R4_V_ADD_NC_U32_E32  1, R_VSRC(71), 1

    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 70
    R4_V_MOV_B32_LIT     71, 8960
    R4_V_ADD_NC_U32_E32  2, R_VSRC(71), 2

    ; v3 = col * 1584; v4 = v3 + k_half * 8
    R4_S_MOV_B32_LIT     40, 1584
    R4_V_MUL_LO_U32      3, R_VSRC(69), 40
    R4_V_LSHLREV_B32_E32 71, R_IMM(3), 70
    R4_V_ADD_NC_U32_E32  4, R_VSRC(3), 71

    ; Cooperative X load addressing: t_local = tid >> 3 (v40), s_sub = tid & 7
    R4_V_LSHRREV_B32_E32 40, R_IMM(3), 0
    R4_V_AND_B32_E32     68, R_IMM(7), 0            ; s_sub (0..7)
    R4_V_LSHRREV_B32_E32 69, R_IMM(1), 68           ; q8_blk (0..3)
    R4_V_AND_B32_E32     7, R_IMM(1), 68            ; q8_half (0 or 1)

    ; v5 = 256 + t_local * 136 + s_sub * 16
    R4_S_MOV_B32_LIT     40, 136
    R4_V_MUL_LO_U32      5, R_VSRC(40), 40
    R4_V_LSHLREV_B32_E32 70, R_IMM(4), 68
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 70
    R4_V_MOV_B32_LIT     70, 256
    R4_V_ADD_NC_U32_E32  5, R_VSRC(70), 5

    ; v6 = 8960 + q8_blk * 256 + t_local * 4
    R4_V_LSHLREV_B32_E32 6, R_IMM(8), 69
    R4_V_LSHLREV_B32_E32 70, R_IMM(2), 40
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 70
    R4_V_MOV_B32_LIT     70, 8960
    R4_V_ADD_NC_U32_E32  6, R_VSRC(70), 6

    ; Q5_K masks and constants
    R4_S_MOV_B32_LIT     42, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     43, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     44, 0x30303030
    R4_S_MOV_B32_LIT     45, 0x01010101
    R4_S_MOV_B32_LIT     46, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     47, 0x80000000
    R4_S_MOV_B32_LIT     48, 176
    R4_S_MOV_B32_LIT     49, 160

    R4_S_MOV_B32         32, R_IMM(0)               ; m0 = 0, 64, ... < cnt

.tile_loop:
    R4_S_SUB_CO_U32      33, 18, 32
    R4_S_CMP_LT_U32      33, R_IMM(64)
    R4_S_CBRANCH_SCC1    .tn_ok
    R4_S_MOV_B32         33, R_IMM(64)
.tn_ok:

    ; Threads 0..tile_n-1 load packed into LDS[0..255]
    R4_V_CMP_GT_U32_E32  33, 0
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_pk
    R4_S_ADD_CO_U32      41, 19, 32
    R4_V_ADD_NC_U32_E32  68, 41, 0
    R4_V_LSHLREV_B32_E32 68, R_IMM(2), 68
    R4_GLOBAL_LOAD_B32   69, 68, 14, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 68, R_IMM(2), 0
    R4_DS_STORE_B32      68, 69, 0
    R4_S_WAIT_DSCNT      0
.skip_pk:
    R4_S_MOV_B32         S_EXEC_LO, 40
    R4_S_BARRIER

    ; Per-thread x_q8 offsets for all 4 slabs -> v[41:48]
    R4_V_LSHLREV_B32_E32 68, R_IMM(2), 40
    R4_DS_LOAD_B32       69, 68, 0
    R4_DS_LOAD_B32       70, 68, 64
    R4_DS_LOAD_B32       71, 68, 128
    R4_DS_LOAD_B32       72, 68, 192
    R4_S_WAIT_DSCNT      0
    R4_V_LSHRREV_B32_E32 69, R_IMM(3), 69
    R4_V_LSHRREV_B32_E32 70, R_IMM(3), 70
    R4_V_LSHRREV_B32_E32 71, R_IMM(3), 71
    R4_V_LSHRREV_B32_E32 72, R_IMM(3), 72

    R4_V_AND_B32_E32     73, R_IMM(7), 0
    R4_V_LSHRREV_B32_E32 73, R_IMM(1), 73
    R4_V_MUL_LO_U32      73, R_VSRC(73), R_IMM(40)
    R4_V_LSHLREV_B32_E32 74, R_IMM(4), 7

    R4_S_MOV_B32_LIT     40, 2880
    R4_V_MUL_LO_U32      41, R_VSRC(69), 40
    R4_V_ADD_NC_U32_E32  41, R_VSRC(41), 73
    R4_V_ADD_NC_U32_E32  42, R_VSRC(41), 74

    R4_V_MUL_LO_U32      43, R_VSRC(70), 40
    R4_V_ADD_NC_U32_E32  43, R_VSRC(43), 73
    R4_V_ADD_NC_U32_E32  44, R_VSRC(43), 74

    R4_V_MUL_LO_U32      45, R_VSRC(71), 40
    R4_V_ADD_NC_U32_E32  45, R_VSRC(45), 73
    R4_V_ADD_NC_U32_E32  46, R_VSRC(45), 74

    R4_V_MUL_LO_U32      47, R_VSRC(72), 40
    R4_V_ADD_NC_U32_E32  47, R_VSRC(47), 73
    R4_V_ADD_NC_U32_E32  48, R_VSRC(47), 74

%assign _r 8
%rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         24, 22                     ; W_cur
    R4_S_MOV_B32         25, 23
    R4_S_MOV_B32         26, 8                      ; X_cur
    R4_S_MOV_B32         27, 9
    R4_S_MOV_B32         34, R_IMM(0)               ; sb = 0..8

.sb_loop:
    ; Load Q5_K header and qh[0..31] once per super-block
    R4_GLOBAL_LOAD_B128  68, 3, 24, 0               ; d, dmin, scales[12]
    R4_GLOBAL_LOAD_B64   56, 4, 24, 16              ; qh_h0
    R4_GLOBAL_LOAD_B64   58, 4, 24, 32              ; qh_h1
    R4_S_WAIT_LOADCNT    2

    R4_V_CVT_F32_F16_E32 49, R_VSRC(68)             ; d
    R4_V_LSHRREV_B32_E32 72, R_IMM(16), 68
    R4_V_CVT_F32_F16_E32 50, R_VSRC(72)             ; dmin

    R4_V_AND_B32_E32     51, 42, 69                 ; sc[0..3]
    R4_V_AND_B32_E32     52, 42, 70                 ; m[0..3]

    R4_V_AND_B32_E32     53, 43, 71                 ; w3 & 0x0F0F0F0F
    R4_V_LSHRREV_B32_E32 72, R_IMM(2), 69
    R4_V_AND_B32_E32     72, 44, 72
    R4_V_OR_B32_E32      53, R_VSRC(53), 72         ; sc[4..7]

    R4_V_LSHRREV_B32_E32 54, R_IMM(4), 71
    R4_V_AND_B32_E32     54, 43, 54
    R4_V_LSHRREV_B32_E32 72, R_IMM(2), 70
    R4_V_AND_B32_E32     72, 44, 72
    R4_V_OR_B32_E32      54, R_VSRC(54), 72         ; m[4..7]

    R4_S_WAIT_LOADCNT    0

    R4_S_ADD_CO_U32      28, 24, R_IMM(48)          ; W_qs = W_cur + 48
    R4_S_ADD_CO_CI_U32   29, 25, R_IMM(0)
    R4_S_MOV_B32         30, R_IMM(0)               ; stage = 0..1

.stage_loop:
    LOAD_X_SLAB          0, 41, 42, 68, 84
    LOAD_X_SLAB          1, 43, 44, 72, 86
    LOAD_X_SLAB          2, 45, 46, 76, 88
    LOAD_X_SLAB          3, 47, 48, 80, 90

    ; Overlap qs loads for g_local=0 and g_local=1 (4 loads) with X LDS staging
    R4_GLOBAL_LOAD_B64   60, 4, 28, 0
    R4_GLOBAL_LOAD_B64   62, 4, 28, 16
    R4_GLOBAL_LOAD_B64   64, 4, 28, 32
    R4_GLOBAL_LOAD_B64   66, 4, 28, 48

    R4_S_WAIT_LOADCNT    4

    STORE_X_SLAB         0, 68, 84
    STORE_X_SLAB         1, 72, 86
    STORE_X_SLAB         2, 76, 88
    STORE_X_SLAB         3, 80, 90

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_WAIT_LOADCNT    2
    WMMA_Q5K_GRP_BM64    0, 60, 62

    R4_S_WAIT_LOADCNT    0
    WMMA_Q5K_GRP_BM64    1, 64, 66

    R4_S_BARRIER

    R4_S_ADD_CO_U32      26, 26, 49                 ; X_cur += 160
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)

    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .stage_done
    R4_S_MOV_B32         30, R_IMM(1)
    R4_S_ADD_CO_U32      28, 28, R_IMM(64)          ; W_qs += 64
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_V_MOV_B32_E32     51, R_VSRC(53)             ; sc[4..7]
    R4_V_MOV_B32_E32     52, R_VSRC(54)             ; m[4..7]
    R4_V_LSHRREV_B32_E32 56, R_IMM(4), 56           ; qh bits 4..7 -> 0..3
    R4_V_LSHRREV_B32_E32 57, R_IMM(4), 57
    R4_V_LSHRREV_B32_E32 58, R_IMM(4), 58
    R4_V_LSHRREV_B32_E32 59, R_IMM(4), 59
    R4_S_BRANCH          .stage_loop

.stage_done:
    R4_S_ADD_CO_U32      24, 24, 48                 ; W_cur += 176
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_CMP_LT_U32      34, R_IMM(9)
    R4_S_CBRANCH_SCC1    .sb_loop

    ; Epilogue: waves 0..1 write Gate to LDS[256..2303], waves 2..3 write Up to LDS[2304..4351]
    R4_V_AND_B32_E32     52, R_IMM(31), 0           ; lane
    R4_V_AND_B32_E32     53, R_IMM(15), 52          ; col
    R4_V_LSHRREV_B32_E32 54, R_IMM(4), 52           ; k_half

    R4_S_LSHR_B32        40, 20, R_IMM(1)
    R4_S_MOV_B32_LIT     41, 2048
    R4_S_MUL_I32         40, 40, 41
    R4_S_MOV_B32_LIT     41, 256
    R4_S_ADD_CO_U32      40, 40, 41                 ; 256 or 2304
    R4_S_AND_B32         41, 20, R_IMM(1)
    R4_S_LSHL_B32        41, 41, R_IMM(6)
    R4_S_ADD_CO_U32      40, 40, 41

    R4_V_LSHLREV_B32_E32 55, R_IMM(10), 54
    R4_V_LSHLREV_B32_E32 53, R_IMM(2), 53
    R4_V_ADD_NC_U32_E32  55, R_VSRC(55), 53
    R4_V_ADD_NC_U32_E32  55, 40, 55

    EPILOGUE_GU_SLAB     0, 8
    EPILOGUE_GU_SLAB     1, 16
    EPILOGUE_GU_SLAB     2, 24
    EPILOGUE_GU_SLAB     3, 32

.epi_done:
    R4_S_ADD_CO_U32      32, 32, R_IMM(64)
    R4_S_CMP_LT_U32      32, 18
    R4_S_CBRANCH_SCC1    .tile_loop

.done:
    R4_S_ENDPGM
