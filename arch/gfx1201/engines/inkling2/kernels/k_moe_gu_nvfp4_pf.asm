; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_moe_gu_nvfp4_pf.asm
; RDNA4 (gfx1201) Grouped-Expert Prefill MoE Gate+Up NVFP4 x Q8_1 WMMA + SITU.
;
; Consumes LPT-ordered 64-token slab worklist at exp_cnt + 0x2000 emitted by
; k_moe_group_tokens, using a persistent stride loop (wid += 4608) to support
; arbitrary B (1..2048) with zero straggler tail and zero empty-WG work.
; Bank-conflict-free 136 B/row LDS_X fits in 11264 B (5 WGs/CU on gfx1201).
;
; Kernarg (64B):
;   +0x00 u64 mid_q8    (Q8_1[B, 8, 36], slot_stride=1440 B)
;   +0x08 u64 W_nvfp4   (NVFP4[128, 2304, 2304], row=1296 B, exp=2985984 B)
;   +0x10 u64 scale_f32 (F32[128], or 0 for 1.0f)
;   +0x18 u64 x_q8      (Q8_1[B, 72], tok_stride=2880 B)
;   +0x20 u64 exp_cnt   (U32[128]; worklist at +0x2000)
;   +0x28 u64 exp_off   (U32[129])
;   +0x30 u64 sorted    (U32[B * 8], packed = (tok << 3) | slot)
;   +0x38 u64 ue4m3_lut (F32[256])
; Launch: block_x = 128, grid_x = 128 * 36 * 128, lds_bytes = 11264
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 64, 11264, 128, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_BFI_B32 4
    dd (0xD6120000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B64 3
    dd (0xD9340000 | ((%3) & 0xFFFF))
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

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MOV_B32 4
    dd (0xCA100000 | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%3) >> 1) & 0x7F) << 17) | ((%4) & 0x1FF))
%endmacro

; Unpack 4 E2M1 nibbles (shift v4) into signed i8x4 using v40..v46 LUTs; scratch v108, v109, v127.
%macro NVFP4_UNPACK4 2
    R4_V_LSHRREV_B32_E32 108, R_VSRC(4), %2
    R4_V_AND_B32_E32     109, R_VSRC(44), 108
    R4_V_AND_B32_E32     108, R_VSRC(45), 108
    R4_V_PERM_B32        %1,  R_VSRC(41), R_VSRC(40), R_VSRC(109)
    R4_V_PERM_B32        127, R_VSRC(43), R_VSRC(42), R_VSRC(109)
    R4_V_PERM_B32        108, R_IMM(0),   R_VSRC(46), R_VSRC(108)
    R4_V_BFI_B32         %1,  R_VSRC(108), R_VSRC(127), R_VSRC(%1)
%endmacro

; Zero-bank-conflict paired scale-fold:
;   c0 (bank 2,3,0,1: v78..85 or v86..93), c1 (bank 0,1,2,3: v100..107),
;   dw0 in v109 (OpX, bank 1) / v108 (OpY, bank 0), dw1 in v125 (OpX, bank 1) / v126 (OpY, bank 2).
; Groups all 16 cvts before the VOPD fmac sequence.
%macro FOLD_PAIR32_ACC 2            ; c0_reg, c1_reg
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 ((%1) + _r), R_VSRC((%1) + _r)
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 ((%2) + _r), R_VSRC((%2) + _r)
%assign _r (_r + 1)
%endrep
    R4_V_DUAL_MUL_F32    ((%1)+0), R_VSRC(109), ((%1)+0), ((%1)+1), R_VSRC(108), ((%1)+1)
    R4_V_DUAL_MUL_F32    ((%1)+2), R_VSRC(109), ((%1)+2), ((%1)+3), R_VSRC(108), ((%1)+3)
    R4_V_DUAL_MUL_F32    ((%1)+4), R_VSRC(109), ((%1)+4), ((%1)+5), R_VSRC(108), ((%1)+5)
    R4_V_DUAL_MUL_F32    ((%1)+6), R_VSRC(109), ((%1)+6), ((%1)+7), R_VSRC(108), ((%1)+7)
    R4_V_DUAL_FMAC_F32   ((%1)+0), R_VSRC(125), ((%2)+0), ((%1)+1), R_VSRC(126), ((%2)+1)
    R4_V_DUAL_FMAC_F32   ((%1)+2), R_VSRC(125), ((%2)+2), ((%1)+3), R_VSRC(126), ((%2)+3)
    R4_V_DUAL_FMAC_F32   ((%1)+4), R_VSRC(125), ((%2)+4), ((%1)+5), R_VSRC(126), ((%2)+5)
    R4_V_DUAL_FMAC_F32   ((%1)+6), R_VSRC(125), ((%2)+6), ((%1)+7), R_VSRC(126), ((%2)+7)
%endmacro

; Zero-bank-conflict acc (bank 0,1,2,3) += dx (v69..76: bank 1,2,3,0) * src (bank 2,3,0,1)
%macro VOPD_ACC8_DX 2               ; acc_reg, src_reg
    R4_V_DUAL_FMAC_F32   ((%1)+0), R_VSRC(69), ((%2)+0), ((%1)+1), R_VSRC(70), ((%2)+1)
    R4_V_DUAL_FMAC_F32   ((%1)+2), R_VSRC(71), ((%2)+2), ((%1)+3), R_VSRC(72), ((%2)+3)
    R4_V_DUAL_FMAC_F32   ((%1)+4), R_VSRC(73), ((%2)+4), ((%1)+5), R_VSRC(74), ((%2)+5)
    R4_V_DUAL_FMAC_F32   ((%1)+6), R_VSRC(75), ((%2)+6), ((%1)+7), R_VSRC(76), ((%2)+7)
%endmacro

; Paired Q8_1 chunk (2 x NVFP4 sub16 sharing dx) over up to 4 M-slabs.
; LDS_X layout: 64 rows x 136 B/row (slab stride = 2176 B, sub16 stride = 16 B).
%macro WMMA_NVFP4_PAIR32_K128 8     ; q0, q1, q2, q3, a_off, dx_off, dw0, dw1
    R4_DS_LOAD_B64       68,  1, (%5 + 0)
    R4_DS_LOAD_B64       72,  1, (%5 + 16)
    R4_DS_LOAD_B64       110, 1, (%5 + 2176)
    R4_DS_LOAD_B64       64,  1, (%5 + 2192)
    NVFP4_UNPACK4        66, %1
    NVFP4_UNPACK4        67, %2
    NVFP4_UNPACK4        94, %3
    NVFP4_UNPACK4        95, %4
    R4_S_WAIT_DSCNT      0

    R4_V_DUAL_MOV_B32    108, R_VSRC(%7), 109, R_VSRC(%7)
    R4_V_DUAL_MOV_B32    126, R_VSRC(%8), 125, R_VSRC(%8)

    R4_V_WMMA_I32_16X16X16_I8 78,  R_VSRC(68), R_VSRC(66), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 100, R_VSRC(72), R_VSRC(94), R_IMM(0)
    R4_DS_LOAD_B128      69, 2, (%6 + 0)
    R4_DS_LOAD_B128      73, 2, (%6 + 16)

    R4_S_CMP_LT_U32      R_IMM(16), 33
    R4_S_CBRANCH_SCC0    %%m0_only

    R4_V_WMMA_I32_16X16X16_I8 86, R_VSRC(110), R_VSRC(66), R_IMM(0)
    FOLD_PAIR32_ACC      78, 100
    R4_S_WAIT_DSCNT      0
    VOPD_ACC8_DX         8, 78

    R4_V_WMMA_I32_16X16X16_I8 100, R_VSRC(64), R_VSRC(94), R_IMM(0)
    R4_DS_LOAD_B128      69, 2, (%6 + 64)
    R4_DS_LOAD_B128      73, 2, (%6 + 80)

    R4_S_CMP_LT_U32      R_IMM(32), 33
    R4_S_CBRANCH_SCC0    %%m1_finish

    R4_DS_LOAD_B64       78,  1, (%5 + 4352)
    R4_DS_LOAD_B64       80,  1, (%5 + 4368)
    R4_DS_LOAD_B64       110, 1, (%5 + 6528)
    R4_DS_LOAD_B64       112, 1, (%5 + 6544)
    FOLD_PAIR32_ACC      86, 100
    R4_S_WAIT_DSCNT      4
    VOPD_ACC8_DX         16, 86

    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 86,  R_VSRC(78), R_VSRC(66), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 100, R_VSRC(80), R_VSRC(94), R_IMM(0)
    R4_DS_LOAD_B128      69, 2, (%6 + 128)
    R4_DS_LOAD_B128      73, 2, (%6 + 144)

    R4_S_CMP_LT_U32      R_IMM(48), 33
    R4_S_CBRANCH_SCC0    %%m2_only

    R4_V_WMMA_I32_16X16X16_I8 78, R_VSRC(110), R_VSRC(66), R_IMM(0)
    FOLD_PAIR32_ACC      86, 100
    R4_S_WAIT_DSCNT      0
    VOPD_ACC8_DX         24, 86

    R4_V_WMMA_I32_16X16X16_I8 100, R_VSRC(112), R_VSRC(94), R_IMM(0)
    R4_DS_LOAD_B128      69, 2, (%6 + 192)
    R4_DS_LOAD_B128      73, 2, (%6 + 208)
    FOLD_PAIR32_ACC      78, 100
    R4_S_WAIT_DSCNT      0
    VOPD_ACC8_DX         32, 78
    R4_S_BRANCH          %%sub_done

%%m1_finish:
    FOLD_PAIR32_ACC      86, 100
    R4_S_WAIT_DSCNT      0
    VOPD_ACC8_DX         16, 86
    R4_S_BRANCH          %%sub_done

%%m0_only:
    FOLD_PAIR32_ACC      78, 100
    R4_S_WAIT_DSCNT      0
    VOPD_ACC8_DX         8, 78
    R4_S_BRANCH          %%sub_done

%%m2_only:
    FOLD_PAIR32_ACC      86, 100
    R4_S_WAIT_DSCNT      0
    VOPD_ACC8_DX         24, 86
%%sub_done:
%endmacro

%macro LOAD_X_SLAB_FULL 4           ; v_dx, v_qx, dst_qx, dst_dx
    R4_GLOBAL_LOAD_B128  (%3), (%2), 30, 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 41, S_VCC_LO
    R4_GLOBAL_LOAD_B32   (%4), (%1), 30, 0
    R4_S_MOV_B32         S_EXEC_LO, 41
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
    R4_V_MOV_B32_E32     (%5),     R_IMM(0)
%if (%1) == 0
    R4_V_CMP_GT_U32_E32  33, 51
%else
    R4_V_ADD_NC_U32_E32  92, R_IMM((%1) * 16), 51
    R4_V_CMP_GT_U32_E32  33, 92
%endif
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_GLOBAL_LOAD_B128  (%4), (%3), 30, 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 41, S_VCC_LO
    R4_GLOBAL_LOAD_B32   (%5), (%2), 30, 0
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
    R4_DS_STORE_B32      6, (%3), ((%1) * 64)
    R4_S_MOV_B32         S_EXEC_LO, 40
%%skip_st:
%endmacro

; Quantize v57 (32 lanes -> 1 Q8_1 block at s[36:37]), temps v[60:71], s[38:43].
%macro WAVE32_QUANT_Q8_1_GU 0
    R4_V_AND_B32_E32     60, R_IMM(31), 0
    R4_V_AND_B32_E32     61, 46, 57                 ; |val|
    R4_COLL_V_MAX_NUM_F32_DPP 61, 61, 61, 0x00B1
    R4_COLL_V_MAX_NUM_F32_DPP 61, 61, 61, 0x004E
    R4_COLL_V_MAX_NUM_F32_DPP 61, 61, 61, 0x0164
    R4_COLL_V_MAX_NUM_F32_DPP 61, 61, 61, 0x0168
    R4_V_XOR_B32_E32     62, R_IMM(16), 60
    R4_V_LSHLREV_B32_E32 62, R_IMM(2), 62
    R4_DS_BPERMUTE_B32   63, 62, 61
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 61, R_VSRC(61), 63

    R4_V_MUL_F32_LIT     64, 0x3C010204, 61         ; d = amax / 127
    R4_V_RCP_F32_E32     62, R_VSRC(61)
    R4_V_MUL_F32_LIT     62, 0x42FE0000, 62
    R4_V_CMP_LT_F32_E32  R_IMM(0), 61
    R4_V_CNDMASK_B32_E32 62, R_IMM(0), 62

    R4_V_MUL_F32_E32     63, R_VSRC(57), 62
    R4_V_RNDNE_F32_E32   63, R_VSRC(63)
    R4_V_CMP_EQ_F32_E32  R_VSRC(63), 63
    R4_V_CNDMASK_B32_E32 63, R_IMM(0), 63
    R4_S_MOV_B32_LIT     40, 0x42FE0000
    R4_S_MOV_B32_LIT     41, 0xC2FE0000
    R4_V_MIN_NUM_F32_E32 63, 40, 63
    R4_V_MAX_NUM_F32_E32 63, 41, 63
    R4_V_CVT_I32_F32_E32 66, R_VSRC(63)

    R4_V_MOV_B32_E32     65, R_VSRC(63)
    R4_V_ADD_F32_DPP     65, 65, 65, 0x00B1
    R4_V_ADD_F32_DPP     65, 65, 65, 0x004E
    R4_V_ADD_F32_DPP     65, 65, 65, 0x0164
    R4_V_ADD_F32_DPP     65, 65, 65, 0x0168
    R4_V_XOR_B32_E32     62, R_IMM(16), 60
    R4_V_LSHLREV_B32_E32 62, R_IMM(2), 62
    R4_DS_BPERMUTE_B32   67, 62, 65
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     65, R_VSRC(65), 67
    R4_V_MUL_F32_E32     65, R_VSRC(64), 65         ; s = d * sum(q), adjacent to d (v64)

    R4_V_AND_B32_E32     66, 50, 66
    R4_V_LSHLREV_B32_E32 62, R_IMM(4), 60
    R4_V_ADD_NC_U32_E32  63, R_IMM(4), 62
    R4_V_ADD_NC_U32_E32  67, R_IMM(8), 62
    R4_V_ADD_NC_U32_E32  61, R_IMM(12), 62
    R4_DS_BPERMUTE_B32   68, 62, 66
    R4_DS_BPERMUTE_B32   69, 63, 66
    R4_DS_BPERMUTE_B32   70, 67, 66
    R4_DS_BPERMUTE_B32   71, 61, 66
    R4_S_WAIT_DSCNT      0

    R4_V_LSHLREV_B32_E32 69, R_IMM(8), 69
    R4_V_OR_B32_E32      68, R_VSRC(68), 69
    R4_V_LSHLREV_B32_E32 70, R_IMM(16), 70
    R4_V_OR_B32_E32      68, R_VSRC(68), 70
    R4_V_LSHLREV_B32_E32 71, R_IMM(24), 71
    R4_V_OR_B32_E32      68, R_VSRC(68), 71

    R4_V_LSHLREV_B32_E32 62, R_IMM(2), 60
    R4_V_CMP_GT_U32_E32  R_IMM(8), 60
    R4_S_AND_SAVEEXEC_B32 42, S_VCC_LO
    R4_GLOBAL_STORE_B32  62, 68, 36, 8

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 60
    R4_S_AND_SAVEEXEC_B32 43, S_VCC_LO
    R4_COLL_GLOBAL_STORE_B64 62, 64, 36, 0
    R4_S_MOV_B32         S_EXEC_LO, 42
%endmacro

%macro EPILOGUE_GU_RUN_SLAB 2       ; slab_idx (0..3), lds_base (1536 or 5632)
    R4_S_MOV_B32         34, R_IMM(0)
%%q_loop:
    R4_S_LSHL_B32        44, 25, R_IMM(2)
    R4_S_ADD_CO_U32      44, 44, 34
    R4_S_ADD_CO_U32      35, 44, R_IMM((%1) * 16)
    R4_S_CMP_LT_U32      35, 33
    R4_S_CBRANCH_SCC0    %%q_done

    R4_S_LSHL_B32        40, 35, R_IMM(2)
    R4_V_MOV_B32_E32     56, 40
    R4_DS_LOAD_B32       56, 56, 1024

    R4_S_LSHL_B32        40, 44, R_IMM(7)
    R4_V_LSHLREV_B32_E32 59, R_IMM(2), 52
    R4_V_ADD_NC_U32_E32  59, 40, 59
    R4_DS_LOAD_B32       57, 59, (%2 + 0)
    R4_DS_LOAD_B32       58, 59, (%2 + 2048)
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 40, 56
    R4_S_MOV_B32_LIT     41, 1440
    R4_S_MUL_I32         42, 40, 41
    R4_S_MUL_HI_U32      43, 40, 41
    R4_S_MUL_I32         41, 21, R_IMM(40)
    R4_S_ADD_CO_U32      42, 42, 41
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_ADD_CO_U32      36, 4, 42
    R4_S_ADD_CO_CI_U32   37, 5, 43

    ; Interleaved 3-SFU SITU: 100 * tanh(0.25*g) * sigmoid(g) * tanh(0.04*u)
    R4_V_MUL_F32_E32     57, 24, 57                 ; g
    R4_V_MUL_F32_E32     58, 24, 58                 ; u

    R4_V_AND_B32_E32     60, 46, 57                 ; |g|
    R4_V_AND_B32_E32     63, 47, 57                 ; sgn(g)
    R4_V_AND_B32_E32     62, 46, 58                 ; |u|
    R4_V_AND_B32_E32     64, 47, 58                 ; sgn(u)

    R4_V_MUL_F32_LIT     60, 0xBF38AA3B, 60         ; -2 * 0.25 * |g| / ln2 = -0.5/ln2 * |g|
    R4_V_MUL_F32_LIT     61, 0xBFB8AA3B, 57         ; -g / ln2
    R4_V_MUL_F32_LIT     62, 0xBDEC5F03, 62         ; -2 * 0.04 * |u| / ln2 = -0.08/ln2 * |u|

    R4_V_EXP_F32_E32     60, R_VSRC(60)             ; e1
    R4_V_EXP_F32_E32     61, R_VSRC(61)             ; e2
    R4_V_EXP_F32_E32     62, R_VSRC(62)             ; e3

    R4_V_SUB_F32_E32     57, R_F1, 60               ; 1 - e1
    R4_V_ADD_F32_E32     60, R_F1, 60               ; 1 + e1
    R4_V_ADD_F32_E32     61, R_F1, 61               ; 1 + e2
    R4_V_SUB_F32_E32     58, R_F1, 62               ; 1 - e3
    R4_V_ADD_F32_E32     62, R_F1, 62               ; 1 + e3

    R4_V_RCP_F32_E32     60, R_VSRC(60)
    R4_V_RCP_F32_E32     61, R_VSRC(61)
    R4_V_RCP_F32_E32     62, R_VSRC(62)

    R4_V_MUL_F32_E32     57, R_VSRC(57), 60         ; |tanh(0.25*g)|
    R4_V_OR_B32_E32      57, R_VSRC(57), 63         ; tanh(0.25*g)
    R4_V_MUL_F32_E32     58, R_VSRC(58), 62         ; |tanh(0.04*u)|
    R4_V_OR_B32_E32      58, R_VSRC(58), 64         ; tanh(0.04*u)
    R4_V_MUL_F32_E32     57, R_VSRC(57), 61         ; tanh(0.25*g) * sigmoid(g)
    R4_V_MUL_F32_E32     57, R_VSRC(57), 58
    R4_V_MUL_F32_LIT     57, 0x42C80000, 57         ; * 100.0f

    WAVE32_QUANT_Q8_1_GU

    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_CMP_LT_U32      34, R_IMM(4)
    R4_S_CBRANCH_SCC1    %%q_loop
%%q_done:
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wid
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     40, 0x2000
    R4_S_ADD_CO_U32      52, 12, 40
    R4_S_ADD_CO_CI_U32   53, 13, R_IMM(0)
    R4_S_LOAD_B32        54, 52, 4                  ; s54 = total_work (n_tiles * 36)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 54
    R4_S_CBRANCH_SCC0    .done

    ; Cooperative UE4M3 LUT load into LDS[0..1023]
    R4_V_CMP_GT_U32_E32  R_IMM(64), 0
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lut
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_GLOBAL_LOAD_B128  4, 1, 18, 0
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     1, 4, 0
    R4_S_WAIT_DSCNT      0
.skip_lut:
    R4_S_MOV_B32         S_EXEC_LO, 40
    R4_S_BARRIER

    R4_V_LSHRREV_B32_E32 68, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 25, 68

    R4_V_AND_B32_E32     68, R_IMM(31), 0
    R4_V_AND_B32_E32     69, R_IMM(15), 68          ; row (0..15)
    R4_V_LSHRREV_B32_E32 70, R_IMM(4), 68           ; half (0..1)

    ; LDS_X at [1536..10239] (64 x 136 B), LDS_DX at [10240..11263] (4 x 256 B)
    R4_S_MOV_B32_LIT     40, 136
    R4_V_MUL_LO_U32      1,  R_VSRC(69), 40
    R4_V_LSHLREV_B32_E32 71, R_IMM(3), 70
    R4_V_ADD_NC_U32_E32  1,  R_VSRC(1), 71
    R4_V_MOV_B32_LIT     71, 1536
    R4_V_ADD_NC_U32_E32  1,  R_VSRC(71), 1

    R4_V_LSHLREV_B32_E32 2,  R_IMM(5), 70
    R4_V_MOV_B32_LIT     71, 10240
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(71), 2

    R4_S_MOV_B32_LIT     40, 1296
    R4_V_MUL_LO_U32      3,  R_VSRC(69), 40

    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 70

    R4_V_LSHRREV_B32_E32 51, R_IMM(3), 0            ; tok (0..15)
    R4_V_AND_B32_E32     68, R_IMM(7), 0            ; sub16 (0..7)
    R4_V_LSHRREV_B32_E32 69, R_IMM(1), 68           ; q8_blk (0..3)
    R4_V_AND_B32_E32     7,  R_IMM(1), 68           ; half16 (0..1)

    R4_S_MOV_B32_LIT     40, 136
    R4_V_MUL_LO_U32      5,   R_VSRC(51), 40
    R4_V_LSHLREV_B32_E32 70,  R_IMM(4), 68
    R4_V_ADD_NC_U32_E32  5,   R_VSRC(5), 70
    R4_V_MOV_B32_LIT     70,  1536
    R4_V_ADD_NC_U32_E32  5,   R_VSRC(70), 5

    R4_V_LSHLREV_B32_E32 6,   R_IMM(8), 69
    R4_V_LSHLREV_B32_E32 70,  R_IMM(2), 51
    R4_V_ADD_NC_U32_E32  6,   R_VSRC(6), 70
    R4_V_MOV_B32_LIT     70,  10240
    R4_V_ADD_NC_U32_E32  6,   R_VSRC(70), 6

    R4_V_MOV_B32_LIT     40, 0x03020100
    R4_V_MOV_B32_LIT     41, 0x0C080604
    R4_V_MOV_B32_LIT     42, 0xFDFEFF00
    R4_V_MOV_B32_LIT     43, 0xF4F8FAFC
    R4_V_MOV_B32_LIT     44, 0x07070707
    R4_V_MOV_B32_LIT     45, 0x08080808
    R4_V_MOV_B32_LIT     46, 0x00008000

    R4_S_MOV_B32_LIT     46, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     47, 0x80000000
    R4_S_MOV_B32_LIT     48, 72
    R4_S_MOV_B32_LIT     49, 160
    R4_S_MOV_B32_LIT     50, 0x000000FF

.work_loop:
    R4_COLL_S_MUL_HI_U32_LIT 20, 2, 0xE38E38E4
    R4_S_LSHR_B32        20, 20, R_IMM(5)
    R4_S_MUL_I32         21, 20, R_IMM(36)
    R4_S_SUB_CO_U32      21, 2, 21

    R4_S_LSHL_B32        40, 20, R_IMM(3)
    R4_S_ADD_CO_U32      42, 52, 40
    R4_S_ADD_CO_CI_U32   43, 53, R_IMM(0)
    R4_S_LOAD_B64        22, 42, 16
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     40, 0xFFFF
    R4_S_AND_B32         20, 22, 40
    R4_S_LSHR_B32        33, 22, R_IMM(16)

    R4_S_MOV_B32_LIT     24, 0x3F800000
    R4_S_OR_B32          40, 8, 9
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .scale_ok
    R4_S_LSHL_B32        40, 20, R_IMM(2)
    R4_S_ADD_CO_U32      42, 8, 40
    R4_S_ADD_CO_CI_U32   43, 9, R_IMM(0)
    R4_S_LOAD_B32        24, 42, 0
    R4_S_WAIT_KMCNT      0
.scale_ok:

    R4_S_MOV_B32_LIT     40, 2985984
    R4_S_MUL_I32         42, 20, 40
    R4_S_MUL_HI_U32      43, 20, 40
    R4_S_ADD_CO_U32      26, 6, 42
    R4_S_ADD_CO_CI_U32   27, 7, 43

    R4_S_LSHL_B32        40, 21, R_IMM(5)
    R4_S_AND_B32         41, 25, R_IMM(1)
    R4_S_LSHL_B32        41, 41, R_IMM(4)
    R4_S_ADD_CO_U32      40, 40, 41
    R4_S_LSHR_B32        41, 25, R_IMM(1)
    R4_S_MOV_B32_LIT     42, 1152
    R4_S_MUL_I32         41, 41, 42
    R4_S_ADD_CO_U32      40, 40, 41
    R4_S_MOV_B32_LIT     41, 1296
    R4_S_MUL_I32         42, 40, 41
    R4_S_ADD_CO_U32      26, 26, 42
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)

    R4_V_CMP_GT_U32_E32  33, 0
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_pk
    R4_V_ADD_NC_U32_E32  68, 23, 0
    R4_V_LSHLREV_B32_E32 68, R_IMM(2), 68
    R4_GLOBAL_LOAD_B32   69, 68, 16, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 68, R_IMM(2), 0
    R4_DS_STORE_B32      68, 69, 1024
    R4_S_WAIT_DSCNT      0
.skip_pk:
    R4_S_MOV_B32         S_EXEC_LO, 40
    R4_S_BARRIER

    R4_V_LSHLREV_B32_E32 68, R_IMM(2), 51
    R4_DS_LOAD_B32       69, 68, 1024
    R4_DS_LOAD_B32       70, 68, 1088
    R4_DS_LOAD_B32       71, 68, 1152
    R4_DS_LOAD_B32       72, 68, 1216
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
    R4_V_MUL_LO_U32      47, R_VSRC(69), 40
    R4_V_ADD_NC_U32_E32  47, R_VSRC(47), 73
    R4_V_ADD_NC_U32_E32  48, R_VSRC(47), 74

    R4_V_MUL_LO_U32      49, R_VSRC(70), 40
    R4_V_ADD_NC_U32_E32  49, R_VSRC(49), 73
    R4_V_ADD_NC_U32_E32  50, R_VSRC(49), 74

    R4_V_MUL_LO_U32      96, R_VSRC(71), 40
    R4_V_ADD_NC_U32_E32  96, R_VSRC(96), 73
    R4_V_ADD_NC_U32_E32  97, R_VSRC(96), 74

    R4_V_MUL_LO_U32      98, R_VSRC(72), 40
    R4_V_ADD_NC_U32_E32  98, R_VSRC(98), 73
    R4_V_ADD_NC_U32_E32  99, R_VSRC(98), 74

%assign _r 8
%rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         28, 26
    R4_S_MOV_B32         29, 27
    R4_S_MOV_B32         30, 10
    R4_S_MOV_B32         31, 11
    R4_S_MOV_B32         34, R_IMM(0)

    R4_GLOBAL_LOAD_B128  52, 3, 28, 0
    R4_GLOBAL_LOAD_B128  56, 3, 28, 16

.k_loop:
    R4_S_CMP_EQ_U32      33, R_IMM(64)
    R4_S_CBRANCH_SCC0    .ld_x_partial
    LOAD_X_SLAB_FULL     47, 48, 68,  72
    LOAD_X_SLAB_FULL     49, 50, 76,  80
    LOAD_X_SLAB_FULL     96, 97, 100, 104
    LOAD_X_SLAB_FULL     98, 99, 108, 112
    R4_S_BRANCH          .ld_w_tail
.ld_x_partial:
    LOAD_X_SLAB          0, 47, 48, 68,  72
    LOAD_X_SLAB          1, 49, 50, 76,  80
    LOAD_X_SLAB          2, 96, 97, 100, 104
    LOAD_X_SLAB          3, 98, 99, 108, 112
.ld_w_tail:
    R4_GLOBAL_LOAD_B128  114, 3, 28, 32
    R4_GLOBAL_LOAD_B128  118, 3, 28, 48
    R4_GLOBAL_LOAD_B64   122, 3, 28, 64

    R4_S_WAIT_LOADCNT    3

    STORE_X_SLAB         0, 68,  72
    STORE_X_SLAB         1, 76,  80
    STORE_X_SLAB         2, 100, 104
    STORE_X_SLAB         3, 108, 112

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_AND_B32_E32     60, 50, 52
    R4_V_LSHLREV_B32_E32 60, R_IMM(2), 60
    R4_V_BFE_U32         61, R_VSRC(52), R_IMM(8), R_IMM(8)
    R4_V_LSHLREV_B32_E32 61, R_IMM(2), 61
    R4_V_BFE_U32         62, R_VSRC(52), R_IMM(16), R_IMM(8)
    R4_V_LSHLREV_B32_E32 62, R_IMM(2), 62
    R4_V_BFE_U32         63, R_VSRC(52), R_IMM(24), R_IMM(8)
    R4_V_LSHLREV_B32_E32 63, R_IMM(2), 63

    R4_DS_LOAD_B32       60, 60, 0
    R4_DS_LOAD_B32       61, 61, 0
    R4_DS_LOAD_B32       62, 62, 0
    R4_DS_LOAD_B32       63, 63, 0

    WMMA_NVFP4_PAIR32_K128 53, 54, 55, 56, 0,  0,   60, 61
    R4_S_WAIT_LOADCNT    2
    WMMA_NVFP4_PAIR32_K128 57, 58, 59, 114, 32, 256, 62, 63

    R4_S_ADD_CO_U32      28, 28, 48
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 49
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_CMP_LT_U32      34, R_IMM(18)
    R4_S_CBRANCH_SCC0    .no_pref_w
    R4_GLOBAL_LOAD_B128  52, 3, 28, 0
    R4_GLOBAL_LOAD_B128  56, 3, 28, 16
    R4_S_WAIT_LOADCNT    3
    R4_S_BRANCH          .do_blk1
.no_pref_w:
    R4_S_WAIT_LOADCNT    1
.do_blk1:
    R4_V_AND_B32_E32     60, 50, 115
    R4_V_LSHLREV_B32_E32 60, R_IMM(2), 60
    R4_V_BFE_U32         61, R_VSRC(115), R_IMM(8), R_IMM(8)
    R4_V_LSHLREV_B32_E32 61, R_IMM(2), 61
    R4_V_BFE_U32         62, R_VSRC(115), R_IMM(16), R_IMM(8)
    R4_V_LSHLREV_B32_E32 62, R_IMM(2), 62
    R4_V_BFE_U32         63, R_VSRC(115), R_IMM(24), R_IMM(8)
    R4_V_LSHLREV_B32_E32 63, R_IMM(2), 63

    R4_DS_LOAD_B32       60, 60, 0
    R4_DS_LOAD_B32       61, 61, 0
    R4_DS_LOAD_B32       62, 62, 0
    R4_DS_LOAD_B32       63, 63, 0

    WMMA_NVFP4_PAIR32_K128 116, 117, 118, 119, 64, 512, 60, 61
    R4_S_CMP_LT_U32      34, R_IMM(18)
    R4_S_CBRANCH_SCC0    .wait_last_w
    R4_S_WAIT_LOADCNT    2
    R4_S_BRANCH          .do_p3
.wait_last_w:
    R4_S_WAIT_LOADCNT    0
.do_p3:
    WMMA_NVFP4_PAIR32_K128 120, 121, 122, 123, 96, 768, 62, 63

    R4_S_BARRIER
    R4_S_CMP_LT_U32      34, R_IMM(18)
    R4_S_CBRANCH_SCC1    .k_loop

    ; Double-buffered 2-slab epilogue: LDS[1536..5631] + LDS[5632..9727] (<= 10752 B)
    R4_V_AND_B32_E32     52, R_IMM(31), 0
    R4_V_AND_B32_E32     53, R_IMM(15), 52
    R4_V_LSHRREV_B32_E32 54, R_IMM(4), 52

    R4_S_LSHR_B32        40, 25, R_IMM(1)
    R4_S_MOV_B32_LIT     41, 2048
    R4_S_MUL_I32         40, 40, 41
    R4_S_MOV_B32_LIT     41, 1536
    R4_S_ADD_CO_U32      40, 40, 41
    R4_S_AND_B32         41, 25, R_IMM(1)
    R4_S_LSHL_B32        41, 41, R_IMM(6)
    R4_S_ADD_CO_U32      40, 40, 41

    R4_V_LSHLREV_B32_E32 55, R_IMM(10), 54
    R4_V_LSHLREV_B32_E32 53, R_IMM(2), 53
    R4_V_ADD_NC_U32_E32  55, R_VSRC(55), 53
    R4_V_ADD_NC_U32_E32  55, 40, 55

%assign _r 0
%rep 8
    R4_DS_STORE_B32      55, (8 + _r), (_r * 128)
%assign _r (_r + 1)
%endrep
    R4_S_CMP_LT_U32      R_IMM(16), 33
    R4_S_CBRANCH_SCC0    .epi_01_bar
%assign _r 0
%rep 8
    R4_DS_STORE_B32      55, (16 + _r), (4096 + _r * 128)
%assign _r (_r + 1)
%endrep
.epi_01_bar:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    EPILOGUE_GU_RUN_SLAB 0, 1536
    R4_S_CMP_LT_U32      R_IMM(16), 33
    R4_S_CBRANCH_SCC0    .epi_done
    EPILOGUE_GU_RUN_SLAB 1, 5632

    R4_S_CMP_LT_U32      R_IMM(32), 33
    R4_S_CBRANCH_SCC0    .epi_done
    R4_S_BARRIER

%assign _r 0
%rep 8
    R4_DS_STORE_B32      55, (24 + _r), (_r * 128)
%assign _r (_r + 1)
%endrep
    R4_S_CMP_LT_U32      R_IMM(48), 33
    R4_S_CBRANCH_SCC0    .epi_23_bar
%assign _r 0
%rep 8
    R4_DS_STORE_B32      55, (32 + _r), (4096 + _r * 128)
%assign _r (_r + 1)
%endrep
.epi_23_bar:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    EPILOGUE_GU_RUN_SLAB 2, 1536
    R4_S_CMP_LT_U32      R_IMM(48), 33
    R4_S_CBRANCH_SCC0    .epi_done
    EPILOGUE_GU_RUN_SLAB 3, 5632

.epi_done:
    R4_S_MOV_B32_LIT     40, 4608
    R4_S_ADD_CO_U32      2, 2, 40
    R4_S_CMP_LT_U32      2, 54
    R4_S_CBRANCH_SCC0    .done
    R4_S_BARRIER
    R4_S_BRANCH          .work_loop

.done:
    R4_S_ENDPGM
