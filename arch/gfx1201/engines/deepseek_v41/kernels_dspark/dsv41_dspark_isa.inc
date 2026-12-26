; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/kernels_dspark/dsv41_dspark_isa.inc
; Shared RDNA4 (gfx1201) ISA helpers for DeepSeek-V4.1 DSpark MTP kernels.
; Every encoding translates cleanly to gfx1151 via plasm_isa.py.
; ============================================================================

%ifndef DSV41_DSPARK_ISA_INC
%define DSV41_DSPARK_ISA_INC

%include "dsv41_attn_isa.inc"

; VOP1: v_sqrt_f32_e32 vdst, src0 (op=0x33)
%macro R4_V_SQRT_F32_E32 2
    dd (0x7E006600 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

; Refine r = rcp(d) with one Newton-Raphson step: r = r * (2.0f - d * r)
%macro R4_RCP_NR_F32 3              ; v_r, v_d, v_tmp
    R4_V_RCP_F32_E32     %1, R_VSRC(%2)
    R4_V_MUL_F32_E32     %3, R_VSRC(%2), %1
    R4_V_SUB_F32_E32     %3, R_F2, %3
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), %3
%endmacro

; Refine r = rsqrt(x) with one Newton-Raphson step: r = r * (1.5f - 0.5f * x * r * r)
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
