; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; dsv41_moe_isa.inc - Extra RDNA4 (gfx1201) ISA Macros for DeepSeek-V4.1 MoE
;
; Encodings verified against llvm-mc --mcpu=gfx1201 and translated cleanly
; to gfx1151 via arch/gfx1151/translate/plasm_isa.py.
; ============================================================================

%ifndef DSV41_MOE_ISA_INC
%define DSV41_MOE_ISA_INC

; VOP1: v_sqrt_f32_e32 vdst, src0 (op=0x33)
%macro R4_V_SQRT_F32_E32 2
    dd (0x7E006600 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

; VOPC: v_cmp_eq_f32_e32 vcc_lo, src0, vsrc1 (op=0x12)
%macro R4_V_CMP_EQ_F32_E32 2
    dd (0x7C240000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

; VOP2 literal variants
%macro R4_V_AND_B32_LIT 3           ; vdst, imm32, vsrc1
    dd ((0x1B << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro

%macro R4_V_OR_B32_LIT 3            ; vdst, imm32, vsrc1
    dd ((0x1C << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro

%macro R4_V_XOR_B32_LIT 3           ; vdst, imm32, vsrc1
    dd ((0x1D << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro

%macro R4_V_MIN_NUM_F32_LIT 3       ; vdst, imm32, vsrc1
    dd ((0x15 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro

%macro R4_V_MAX_NUM_F32_LIT 3       ; vdst, imm32, vsrc1
    dd ((0x16 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro

; SOP2: s_mul_hi_u32 sdst, ssrc0, ssrc1
%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; SOP2 literal variants
%macro R4_S_XOR_B32_LIT 3           ; sdst, ssrc0, imm32
    dd (0x8D00FF00 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
    dd (%3)
%endmacro

%macro R4_S_ADD_CO_U32_LIT 3        ; sdst, ssrc0, imm32
    dd (0x8000FF00 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
    dd (%3)
%endmacro

; GLOBAL: global_store_b128 vaddr, vdata, saddr, offset
%macro R4_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Refine r = rcp(d) with one Newton-Raphson step: r = r * (2.0f - d * r)
; Clobbers v_tmp.
%macro R4_RCP_NR_F32 3              ; v_r, v_d, v_tmp
    R4_V_RCP_F32_E32     %1, R_VSRC(%2)
    R4_V_MUL_F32_E32     %3, R_VSRC(%2), %1
    R4_V_SUB_F32_E32     %3, R_F2, %3
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), %3
%endmacro

; Refine r = rsqrt(x) with one Newton-Raphson step: r = r * (1.5f - 0.5f * x * r * r)
; Clobbers v_tmp0, v_tmp1.
%macro R4_RSQ_NR_F32 4              ; v_r, v_x, v_tmp0, v_tmp1
    R4_V_RSQ_F32_E32     %1, R_VSRC(%2)
    R4_V_MUL_F32_E32     %3, R_F05, %2
    R4_V_MUL_F32_E32     %4, R_VSRC(%1), %1
    R4_V_MUL_F32_E32     %3, R_VSRC(%3), %4
    R4_V_MOV_B32_LIT     %4, 0x3FC00000             ; 1.5f
    R4_V_SUB_F32_E32     %3, R_VSRC(%4), %3
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), %3
%endmacro

%endif
