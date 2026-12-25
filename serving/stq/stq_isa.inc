; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/stq/stq_isa.inc - Shared RDNA4 (gfx1201) ISA Macros for STQ Kernels
;
; Every encoding is verified against `/opt/rocm/llvm/bin/llvm-mc --mcpu=gfx1201`
; and translates cleanly to gfx1151 via arch/gfx1151/translate/plasm_isa.py.
; ============================================================================

%ifndef STQ_ISA_INC
%define STQ_ISA_INC

; VOP3: v_alignbit_b32 vdst, src0, src1, src2 (op=0x216)
%macro R4_V_ALIGNBIT_B32 4
    dd (0xD6160000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3P: v_pk_add_f16 vdst, src0, src1 (op=0x0F, op_sel_hi=[1,1])
%macro R4_V_PK_ADD_F16 3
    dd (0xCC0F4000 | ((%1) & 0xFF))
    dd (0x1A000000 | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3P: v_pk_mul_f16 vdst, src0, src1 (op=0x10, op_sel_hi=[1,1])
%macro R4_V_PK_MUL_F16 3
    dd (0xCC104000 | ((%1) & 0xFF))
    dd (0x1A000000 | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3P: v_dot2_f32_f16 vdst, src0, src1, src2 (op=0x13, op_sel_hi=[1,1,1])
%macro R4_V_DOT2_F32_F16 4
    dd (0xCC134000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP2: v_min_u32_e32 vdst, src0, vsrc1 (op=0x13)
%macro R4_V_MIN_U32_E32 3
    dd ((0x13 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP1 DPP: v_mov_b32_dpp vdst, vsrc0, dpp_ctrl16 (row_mask=0xf, bank_mask=0xf)
%macro R4_V_MOV_B32_DPP 3
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; VOP2: v_cvt_pk_rtz_f16_f32_e32 vdst, src0, vsrc1 (op=0x2F)
%macro R4_V_CVT_PK_RTZ_F16_F32_E32 3
    dd ((0x2F << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; ds_store_b64 (vaddr, vdata, off16)
%macro R4_DS_STORE_B64 3
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; ds_load_b64 (vdst, vaddr, off16)
%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

; global_store_{b16,b64,b128} (vaddr, vdata, saddr, off)
%macro R4_GLOBAL_STORE_B16 4
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_GLOBAL_STORE_B64 4
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; SOP2: s_mul_hi_u32 sdst, ssrc0, ssrc1
%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; SOPC: s_bitcmp1_b32 ssrc0, ssrc1 -> scc = ((ssrc0 >> (ssrc1 & 31)) & 1)
%macro R4_S_BITCMP1_B32 2
    dd (0xBF0D0000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; VOP2: v_mul_u32_u24_e32 vdst, src0, vsrc1 (op=0x0B)
%macro R4_V_MUL_U32_U24_E32 3
    dd ((0x0B << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3: v_lshl_add_u32 vdst, src0, src1, src2 (op=0x246)
%macro R4_V_LSHL_ADD_U32 4
    dd (0xD6460000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3: v_and_or_b32 vdst, src0, src1, src2 (op=0x257)
%macro R4_V_AND_OR_B32 4
    dd (0xD6570000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP1: v_cvt_f16_f32_e32 vdst, src0 (op=0x0A)
%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

; ds_load_b128 (vdst, vaddr, off16)
%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

; ds_store_b128 (vaddr, vdata, off16)
%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; ds_store_b16 (vaddr, vdata, off16)
%macro R4_DS_STORE_B16 3
    dd (0xD87C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; DS: ds_load_u16 vdst, vaddr, offset16
%macro R4_DS_LOAD_U16 3
    dd (0xD8F00000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

; VOP3: v_add_f32_e64 / v_max_num_f32_dpp (alias of R4_COLL_V_MAX_NUM_F32_DPP)
%macro R4_V_MAX_NUM_F32_DPP 4
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; VOP2 true16: v_add_f16_e32 vdst.l, vsrc.l, vsrc.h (op=0x32, v0..v127)
%macro R4_V_ADD_F16_LO_E32 2
    dd ((0x32 << 25) | (((%1) & 0x7F) << 17) | ((128 + ((%2) & 0x7F)) << 9) | (256 + ((%2) & 0x7F)))
%endmacro

; VOP2 true16: v_add_f16_e32 vdst.h, vsrc.l, vsrc.h (op=0x32, preserves vdst.l)
%macro R4_V_ADD_F16_HI_E32 2
    dd ((0x32 << 25) | ((128 + ((%1) & 0x7F)) << 17) | ((128 + ((%2) & 0x7F)) << 9) | (256 + ((%2) & 0x7F)))
%endmacro

; VOPD: v_dual_dot2acc_f32_f16 dstX, src0X, vsrc1X :: v_dual_dot2acc_f32_f16 dstY, src0Y, vsrc1Y
; Bank rules (gfx11+gfx12): (dstX^dstY)&1==1, src0X%4!=src0Y%4, vsrc1X%4!=vsrc1Y%4.
%macro R4_V_DUAL_DOT2ACC_F32_F16 6
    dd (0xCB180000 | (((%3) & 0xFF) << 9) | (256 + ((%2) & 0xFF)))
    dd ((((%1) & 0xFF) << 24) | ((((%4) & 0xFF) >> 1) << 17) | (((%6) & 0xFF) << 9) | (256 + ((%5) & 0xFF)))
%endmacro

; Parameterized 128-point register FWHT on v24..v27 (uses v28..v34, v1=lane, %1=(lane^16)*4)
%macro STQ_FWHT128_V24_27_REG 1
    R4_V_ADD_F32_E32     28, R_VSRC(24), 25
    R4_V_SUB_F32_E32     29, R_VSRC(24), 25
    R4_V_ADD_F32_E32     30, R_VSRC(26), 27
    R4_V_SUB_F32_E32     31, R_VSRC(26), 27
    R4_V_ADD_F32_E32     24, R_VSRC(28), 30
    R4_V_ADD_F32_E32     25, R_VSRC(29), 31
    R4_V_SUB_F32_E32     26, R_VSRC(28), 30
    R4_V_SUB_F32_E32     27, R_VSRC(29), 31
    STQ_FWHT_DPP_STAGE   0x00B1, 1
    STQ_FWHT_DPP_STAGE   0x004E, 2
    STQ_FWHT_DPP_STAGE   0x0164, 4
    STQ_FWHT_DPP_STAGE   0x0168, 8
    R4_DS_BPERMUTE_B32   28, %1, 24
    R4_DS_BPERMUTE_B32   29, %1, 25
    R4_DS_BPERMUTE_B32   30, %1, 26
    R4_DS_BPERMUTE_B32   31, %1, 27
    R4_S_WAIT_DSCNT      0
    R4_V_AND_B32_E32     34, R_IMM(16), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 34
    R4_V_ADD_F32_E32     32, R_VSRC(24), 28
    R4_V_SUB_F32_E32     33, R_VSRC(28), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(25), 29
    R4_V_SUB_F32_E32     33, R_VSRC(29), 25
    R4_V_CNDMASK_B32_E32 25, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(26), 30
    R4_V_SUB_F32_E32     33, R_VSRC(30), 26
    R4_V_CNDMASK_B32_E32 26, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(27), 31
    R4_V_SUB_F32_E32     33, R_VSRC(31), 27
    R4_V_CNDMASK_B32_E32 27, R_VSRC(32), 33
%endmacro

; 4-lane DPP K-reduction on a pair of f32 accumulators (lanes 0..3 -> lane 0, etc.)
%macro STQ_K_RED4_2 2
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
%endmacro

; Scratch-safe 128-point register-only FWHT on v24..v27 (uses v28..v34 only).
; Requires v1 = lane (0..31), v42 = (lane ^ 16) * 4.
%macro STQ_FWHT_DPP_STAGE 2
    R4_V_MOV_B32_DPP     28, 24, %1
    R4_V_MOV_B32_DPP     29, 25, %1
    R4_V_MOV_B32_DPP     30, 26, %1
    R4_V_MOV_B32_DPP     31, 27, %1
    R4_V_AND_B32_E32     34, R_IMM(%2), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 34
    R4_V_ADD_F32_E32     32, R_VSRC(24), 28
    R4_V_SUB_F32_E32     33, R_VSRC(28), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(25), 29
    R4_V_SUB_F32_E32     33, R_VSRC(29), 25
    R4_V_CNDMASK_B32_E32 25, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(26), 30
    R4_V_SUB_F32_E32     33, R_VSRC(30), 26
    R4_V_CNDMASK_B32_E32 26, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(27), 31
    R4_V_SUB_F32_E32     33, R_VSRC(31), 27
    R4_V_CNDMASK_B32_E32 27, R_VSRC(32), 33
%endmacro

%macro STQ_FWHT128_V24_27 0
    R4_V_ADD_F32_E32     28, R_VSRC(24), 25
    R4_V_SUB_F32_E32     29, R_VSRC(24), 25
    R4_V_ADD_F32_E32     30, R_VSRC(26), 27
    R4_V_SUB_F32_E32     31, R_VSRC(26), 27
    R4_V_ADD_F32_E32     24, R_VSRC(28), 30
    R4_V_ADD_F32_E32     25, R_VSRC(29), 31
    R4_V_SUB_F32_E32     26, R_VSRC(28), 30
    R4_V_SUB_F32_E32     27, R_VSRC(29), 31
    STQ_FWHT_DPP_STAGE   0x00B1, 1
    STQ_FWHT_DPP_STAGE   0x004E, 2
    STQ_FWHT_DPP_STAGE   0x0164, 4
    STQ_FWHT_DPP_STAGE   0x0168, 8
    R4_DS_BPERMUTE_B32   28, 42, 24
    R4_DS_BPERMUTE_B32   29, 42, 25
    R4_DS_BPERMUTE_B32   30, 42, 26
    R4_DS_BPERMUTE_B32   31, 42, 27
    R4_S_WAIT_DSCNT      0
    R4_V_AND_B32_E32     34, R_IMM(16), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 34
    R4_V_ADD_F32_E32     32, R_VSRC(24), 28
    R4_V_SUB_F32_E32     33, R_VSRC(28), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(25), 29
    R4_V_SUB_F32_E32     33, R_VSRC(29), 25
    R4_V_CNDMASK_B32_E32 25, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(26), 30
    R4_V_SUB_F32_E32     33, R_VSRC(30), 26
    R4_V_CNDMASK_B32_E32 26, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(27), 31
    R4_V_SUB_F32_E32     33, R_VSRC(31), 27
    R4_V_CNDMASK_B32_E32 27, R_VSRC(32), 33
%endmacro

%endif
