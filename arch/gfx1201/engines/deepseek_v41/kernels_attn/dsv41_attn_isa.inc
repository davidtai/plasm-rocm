; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/kernels_attn/dsv41_attn_isa.inc
; Shared RDNA4 (gfx1201) ISA macros and numeric helpers for DeepSeek-V4.1
; CSA/MLA sparse attention and indexer kernels.
;
; Every encoding is verified against llvm-mc --mcpu=gfx1201 and translates
; cleanly to gfx1151 via arch/gfx1151/translate/plasm_isa.py.
; ============================================================================

%ifndef DSV41_ATTN_ISA_INC
%define DSV41_ATTN_ISA_INC

; --- Common FP32 constants ---
%define DSV41_LOG2_E            0x3FB8AA3B  ; log2(e) = 1.44269504f
%define DSV41_NEG_INF           0xFF800000  ; -INFINITY
%define DSV41_POS_INF           0x7F800000  ; +INFINITY
%define DSV41_ATTN_SCALE        0x3D3504F3  ; 1.0 / sqrt(512.0) = 0.044194174f
%define DSV41_IDX_WSCALE        0x3C800000  ; 1.0 / (sqrt(128) * sqrt(32)) = 1/64
%define DSV41_INV_512           0x3B000000  ; 1.0 / 512.0f
%define DSV41_INV_128           0x3C000000  ; 1.0 / 128.0f
%define DSV41_INV_1280          0x3A4CCCCD  ; 1.0 / 1280.0f

; 3-term Cody-Waite 2*pi constants (P0 + P1 + P2 = 2*pi to ~48 bits).
; P0 = 6.28125f (15 trailing zero bits, exact for |k| < 32768).
; P1 = 0.0019350051879882812f (13 trailing zero bits).
; P2 = 3.019916244e-7f.
%define DSV41_TWOPI_P0_NEG      0xC0C90000  ; -6.28125f
%define DSV41_TWOPI_P1_NEG      0xBAFDA000  ; -0.0019350051879882812f
%define DSV41_TWOPI_P2_NEG      0xB4A22169  ; -3.019915979507e-7f

; --- Additional verified RDNA4 (gfx1201) instruction encodings ---

; SOP1: s_bcnt1_i32_b32 sdst, ssrc0 (op=0x18)
%macro R4_S_BCNT1_I32_B32 2
    dd (0xBE801800 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
%endmacro

; SOP2: s_ashr_i32 sdst, ssrc0, ssrc1 (op=0x0C)
%macro R4_S_ASHR_I32 3
    dd (0x86000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; SOP2: s_min_u32 sdst, ssrc0, ssrc1 (op=0x13)
%macro R4_S_MIN_U32 3
    dd (0x89800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; SOP2: s_max_u32 sdst, ssrc0, ssrc1 (op=0x15)
%macro R4_S_MAX_U32 3
    dd (0x8A800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; SOP2: s_mul_hi_u32 sdst, ssrc0, ssrc1 (op=0x2D)
%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; SOPC: s_bitcmp1_b32 ssrc0, ssrc1 -> scc = ((ssrc0 >> (ssrc1 & 31)) & 1)
%macro R4_S_BITCMP1_B32 2
    dd (0xBF0D0000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; SOPC compares
%macro R4_S_CMP_GE_I32 2            ; ssrc0 >= ssrc1 (signed, op=0x03)
    dd (0xBF030000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_S_CMP_LT_I32 2            ; ssrc0 < ssrc1 (signed, op=0x04)
    dd (0xBF040000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_S_CMP_LG_U32 2            ; ssrc0 != ssrc1 (op=0x07)
    dd (0xBF070000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_S_CMP_GT_U32 2            ; ssrc0 > ssrc1 (op=0x08)
    dd (0xBF080000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_S_CMP_LE_U32 2            ; ssrc0 <= ssrc1 (op=0x0B)
    dd (0xBF0B0000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; VOP1: v_not_b32_e32 vdst, src0 (op=0x37)
%macro R4_V_NOT_B32_E32 2
    dd (0x7E006E00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

; VOP1 DPP: v_mov_b32_dpp vdst, vsrc0, dpp_ctrl16
%macro R4_V_MOV_B32_DPP 3
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; VOP2 with 32-bit literal src0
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

%macro R4_V_ADD_NC_U32_LIT 3        ; vdst, imm32, vsrc1
    dd ((0x25 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro

; VOPC compares (src0 is 9-bit, vsrc1 is 8-bit VGPR -> vcc_lo)
%macro R4_V_CMP_EQ_F32_E32 2        ; src0 == vsrc1 (op=0x12)
    dd (0x7C240000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_LE_F32_E32 2        ; src0 <= vsrc1 (op=0x13)
    dd (0x7C260000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_GE_F32_E32 2        ; src0 >= vsrc1 (op=0x16)
    dd (0x7C2C0000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_U_F32_E32 2         ; unordered (NaN) (op=0x18)
    dd (0x7C300000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_LT_I32_E32 2        ; src0 < vsrc1 signed (op=0x41)
    dd (0x7C820000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_GT_I32_E32 2        ; src0 > vsrc1 signed (op=0x44)
    dd (0x7C880000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_GE_I32_E32 2        ; src0 >= vsrc1 signed (op=0x46)
    dd (0x7C8C0000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

; VOP3: v_fma_f32 vdst, src0, imm32, src2
%macro R4_V_FMA_F32_LIT1 4          ; vdst, src0, imm32, src2
    dd (0xD6130000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (0xFF << 9) | ((%2) & 0x1FF))
    dd (%3)
%endmacro

; VOP3: v_mbcnt_lo_u32_b32 vdst, src0, 0 (op=0x31F, src1=R_IMM(0), src2=0)
%macro R4_V_MBCNT_LO_U32_ZERO 2     ; vdst, src0
    dd (0xD71F0000 | ((%1) & 0xFF))
    dd (0x00010000 | ((%2) & 0x1FF))
%endmacro

; DS: ds_add_u32 vaddr, vdata, offset16 (LDS atomic add, op=0x00)
%macro R4_DS_ADD_U32 3
    dd (0xD8000000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; GLOBAL stores (b64, b128)
%macro R4_GLOBAL_STORE_B64 4        ; vaddr, vdata, saddr, offset
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_GLOBAL_STORE_B128 4       ; vaddr, vdata, saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; ============================================================================
; Helper: Exact IEEE-754 RNE pack of two f32 VGPRs -> 1 packed bf16x2 u32
;   DSV41_PACK_BF16X2 vdst, v_lo_f32, v_hi_f32, vtmp0, vtmp1
;   Result: vdst[15:0] = bf16_rne(v_lo_f32), vdst[31:16] = bf16_rne(v_hi_f32)
; ============================================================================
%macro DSV41_PACK_BF16X2 5
    ; low half: bf16 = (x + 0x7FFF + ((x >> 16) & 1)) >> 16
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %2
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_LIT  %4, 0x00007FFF, %4
    R4_V_ADD_NC_U32_E32  %4, R_VSRC(%2), %4
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %4
    ; high half: bf16_hi = (y + 0x7FFF + ((y >> 16) & 1)) & 0xFFFF0000
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_LIT  %5, 0x00007FFF, %5
    R4_V_ADD_NC_U32_E32  %5, R_VSRC(%3), %5
    R4_V_AND_B32_LIT     %5, 0xFFFF0000, %5
    R4_V_OR_B32_E32      %1, R_VSRC(%4), %5
%endmacro

; ============================================================================
; Helper: Unpack 1 packed bf16x2 u32 -> two f32 VGPRs
;   DSV41_UNPACK_BF16X2 v_lo_f32, v_hi_f32, v_packed
;   Note: v_lo_f32 and v_hi_f32 must not alias v_packed if lo written first.
; ============================================================================
%macro DSV41_UNPACK_BF16X2 3
    R4_V_LSHLREV_B32_E32 %1, R_IMM(16), %3
    R4_V_AND_B32_LIT     %2, 0xFFFF0000, %3
%endmacro

; ============================================================================
; Helper: Cody-Waite range-reduced cos/sin of angle v_theta (radians)
;   DSV41_SINCOS_F32 v_cos, v_sin, v_theta, v_tmp0, v_tmp1
;   Computes cos(v_theta) and sin(v_theta) accurately up to 1M context.
; ============================================================================
%macro DSV41_SINCOS_F32 5
    R4_V_MUL_F32_E32     %4, R_INV2PI, %3           ; turns = theta / (2*pi)
    R4_V_RNDNE_F32_E32   %4, R_VSRC(%4)             ; k = rndne(turns)
    R4_V_FMA_F32_LIT1    %5, R_VSRC(%4), DSV41_TWOPI_P0_NEG, R_VSRC(%3)
    R4_V_FMA_F32_LIT1    %5, R_VSRC(%4), DSV41_TWOPI_P1_NEG, R_VSRC(%5)
    R4_V_FMA_F32_LIT1    %5, R_VSRC(%4), DSV41_TWOPI_P2_NEG, R_VSRC(%5)
    R4_V_MUL_F32_E32     %5, R_INV2PI, %5           ; reduced turns in [-0.5, 0.5]
    R4_V_COS_F32_E32     %1, R_VSRC(%5)
    R4_V_SIN_F32_E32     %2, R_VSRC(%5)
%endmacro

; ============================================================================
; Helper: sushi_float_key_nan_high(f32) -> sortable u32
;   DSV41_FLOAT_SORT_KEY v_key, v_f32, v_tmp0, v_tmp1
;   Matches Sushi src/metal_keys.zig:
;     -0.0 -> +0.0, NaN -> 0xFFFFFFFF, neg -> ~u, non-neg -> u | 0x80000000
; ============================================================================
%macro DSV41_FLOAT_SORT_KEY 4
    ; Canonicalize -0.0 -> +0.0: if (f == 0.0f) canon = 0 else f
    R4_V_MOV_B32_E32     %4, R_IMM(0)
    R4_V_CMP_EQ_F32_E32  R_IMM(0), %2
    R4_V_CNDMASK_B32_E32 %3, R_VSRC(%2), %4         ; v_tmp0 = canon bits
    ; Map sign: neg (i32(canon) < 0 <=> 0 > i32(canon)) -> ~canon, else canon | 0x80000000
    R4_V_NOT_B32_E32     %4, R_VSRC(%3)             ; ~canon
    R4_V_OR_B32_LIT      %1, 0x80000000, %3         ; canon | 0x80000000
    R4_V_CMP_GT_I32_E32  R_IMM(0), %3               ; vcc = (0 > i32(canon))
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), %4         ; v_key
    ; NaN -> 0xFFFFFFFF (nan_high)
    R4_V_MOV_B32_E32     %4, R_NEG(1)               ; 0xFFFFFFFF
    R4_V_CMP_U_F32_E32   R_VSRC(%2), %2             ; vcc = isnan(f)
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), %4
%endmacro

%endif
