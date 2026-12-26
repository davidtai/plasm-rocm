; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; dsv41_pf_isa.inc - Shared RDNA4 (gfx1201) ISA & WMMA Macros for
; DeepSeek-V4.1-Flash Batched Prefill Kernels
;
; Every encoding matches llvm-mc --mcpu=gfx1201 (verified via amdgpu.py).
; Non-WMMA kernels translate to gfx1151 via arch/gfx1151/translate/plasm_isa.py;
; WMMA kernels have native RDNA3.5 siblings in gfx1151/*.s.
; ============================================================================

%ifndef DSV41_PF_ISA_INC
%define DSV41_PF_ISA_INC

; VOP3P WMMA: v_wmma_f32_16x16x16_f16 vdst[8], src0[4], src1[4], src2[8]
%macro R4_V_WMMA_F32_16X16X16_F16 4
    dd (0xCC404000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; Canonical VOP3P v_pk_add_f16 / v_pk_mul_f16 (op_sel_hi=[1,1,0], passes both ROCm & LLVM-21)
%macro PF_V_PK_ADD_F16 3
    dd (0xCC0F4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro PF_V_PK_MUL_F16 3
    dd (0xCC104000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; Pack two f32 VGPRs into RNE fp16x2 using v_perm_lo = 0x05040100. Clobbers v_tmp.
%macro PF_PACK_RNE_F16 5            ; v_dst, v_f0, v_f1, v_tmp, v_perm_lo
    R4_V_CVT_F16_F32_E32 %1, R_VSRC(%2)
    R4_V_CVT_F16_F32_E32 %4, R_VSRC(%3)
    R4_V_PERM_B32        %1, R_VSRC(%4), R_VSRC(%1), R_VSRC(%5)
%endmacro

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

; SOP2 literal variants
%macro R4_S_XOR_B32_LIT 3           ; sdst, ssrc0, imm32
    dd (0x8D00FF00 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
    dd (%3)
%endmacro

%macro R4_S_ADD_CO_U32_LIT 3        ; sdst, ssrc0, imm32
    dd (0x8000FF00 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
    dd (%3)
%endmacro

; Refine r = rcp(d) with one Newton-Raphson step: r = r * (2.0f - d * r)
%macro R4_RCP_NR_F32 3              ; v_r, v_d, v_tmp
    R4_V_RCP_F32_E32     %1, R_VSRC(%2)
    R4_V_MUL_F32_E32     %3, R_VSRC(%2), %1
    R4_V_SUB_F32_E32     %3, R_F2, %3
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), %3
%endmacro

; Refine r = rsqrt(x) with one Newton-Raphson step
%macro R4_RSQ_NR_F32 4              ; v_r, v_x, v_tmp0, v_tmp1
    R4_V_RSQ_F32_E32     %1, R_VSRC(%2)
    R4_V_MUL_F32_E32     %3, R_F05, %2
    R4_V_MUL_F32_E32     %4, R_VSRC(%1), %1
    R4_V_MUL_F32_E32     %3, R_VSRC(%3), %4
    R4_V_MOV_B32_LIT     %4, 0x3FC00000
    R4_V_SUB_F32_E32     %3, R_VSRC(%4), %3
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), %3
%endmacro

; General 128-point register-only FWHT on v[base..base+3] using 7 scratch regs
; v[tmp..tmp+6], v_lane (0..31), and v_x16 ((lane ^ 16) * 4).
%macro PF_FWHT_DPP_STAGE 5          ; base, tmp, v_lane, dpp_ctrl, bit_mask
    R4_V_MOV_B32_DPP     ((%2) + 0), ((%1) + 0), %4
    R4_V_MOV_B32_DPP     ((%2) + 1), ((%1) + 1), %4
    R4_V_MOV_B32_DPP     ((%2) + 2), ((%1) + 2), %4
    R4_V_MOV_B32_DPP     ((%2) + 3), ((%1) + 3), %4
    R4_V_AND_B32_E32     ((%2) + 6), R_IMM(%5), %3
    R4_V_CMP_NE_U32_E32  R_IMM(0), ((%2) + 6)
    R4_V_ADD_F32_E32     ((%2) + 4), R_VSRC((%1) + 0), ((%2) + 0)
    R4_V_SUB_F32_E32     ((%2) + 5), R_VSRC((%2) + 0), ((%1) + 0)
    R4_V_CNDMASK_B32_E32 ((%1) + 0), R_VSRC((%2) + 4), ((%2) + 5)
    R4_V_ADD_F32_E32     ((%2) + 4), R_VSRC((%1) + 1), ((%2) + 1)
    R4_V_SUB_F32_E32     ((%2) + 5), R_VSRC((%2) + 1), ((%1) + 1)
    R4_V_CNDMASK_B32_E32 ((%1) + 1), R_VSRC((%2) + 4), ((%2) + 5)
    R4_V_ADD_F32_E32     ((%2) + 4), R_VSRC((%1) + 2), ((%2) + 2)
    R4_V_SUB_F32_E32     ((%2) + 5), R_VSRC((%2) + 2), ((%1) + 2)
    R4_V_CNDMASK_B32_E32 ((%1) + 2), R_VSRC((%2) + 4), ((%2) + 5)
    R4_V_ADD_F32_E32     ((%2) + 4), R_VSRC((%1) + 3), ((%2) + 3)
    R4_V_SUB_F32_E32     ((%2) + 5), R_VSRC((%2) + 3), ((%1) + 3)
    R4_V_CNDMASK_B32_E32 ((%1) + 3), R_VSRC((%2) + 4), ((%2) + 5)
%endmacro

%macro PF_FWHT128 4                 ; base(4), tmp(7), v_lane, v_x16
    R4_V_ADD_F32_E32     ((%2) + 0), R_VSRC((%1) + 0), ((%1) + 1)
    R4_V_SUB_F32_E32     ((%2) + 1), R_VSRC((%1) + 0), ((%1) + 1)
    R4_V_ADD_F32_E32     ((%2) + 2), R_VSRC((%1) + 2), ((%1) + 3)
    R4_V_SUB_F32_E32     ((%2) + 3), R_VSRC((%1) + 2), ((%1) + 3)
    R4_V_ADD_F32_E32     ((%1) + 0), R_VSRC((%2) + 0), ((%2) + 2)
    R4_V_ADD_F32_E32     ((%1) + 1), R_VSRC((%2) + 1), ((%2) + 3)
    R4_V_SUB_F32_E32     ((%1) + 2), R_VSRC((%2) + 0), ((%2) + 2)
    R4_V_SUB_F32_E32     ((%1) + 3), R_VSRC((%2) + 1), ((%2) + 3)
    PF_FWHT_DPP_STAGE    %1, %2, %3, 0x00B1, 1
    PF_FWHT_DPP_STAGE    %1, %2, %3, 0x004E, 2
    PF_FWHT_DPP_STAGE    %1, %2, %3, 0x0164, 4
    PF_FWHT_DPP_STAGE    %1, %2, %3, 0x0168, 8
    R4_DS_BPERMUTE_B32   ((%2) + 0), %4, ((%1) + 0)
    R4_DS_BPERMUTE_B32   ((%2) + 1), %4, ((%1) + 1)
    R4_DS_BPERMUTE_B32   ((%2) + 2), %4, ((%1) + 2)
    R4_DS_BPERMUTE_B32   ((%2) + 3), %4, ((%1) + 3)
    R4_S_WAIT_DSCNT      0
    R4_V_AND_B32_E32     ((%2) + 6), R_IMM(16), %3
    R4_V_CMP_NE_U32_E32  R_IMM(0), ((%2) + 6)
    R4_V_ADD_F32_E32     ((%2) + 4), R_VSRC((%1) + 0), ((%2) + 0)
    R4_V_SUB_F32_E32     ((%2) + 5), R_VSRC((%2) + 0), ((%1) + 0)
    R4_V_CNDMASK_B32_E32 ((%1) + 0), R_VSRC((%2) + 4), ((%2) + 5)
    R4_V_ADD_F32_E32     ((%2) + 4), R_VSRC((%1) + 1), ((%2) + 1)
    R4_V_SUB_F32_E32     ((%2) + 5), R_VSRC((%2) + 1), ((%1) + 1)
    R4_V_CNDMASK_B32_E32 ((%1) + 1), R_VSRC((%2) + 4), ((%2) + 5)
    R4_V_ADD_F32_E32     ((%2) + 4), R_VSRC((%1) + 2), ((%2) + 2)
    R4_V_SUB_F32_E32     ((%2) + 5), R_VSRC((%2) + 2), ((%1) + 2)
    R4_V_CNDMASK_B32_E32 ((%1) + 2), R_VSRC((%2) + 4), ((%2) + 5)
    R4_V_ADD_F32_E32     ((%2) + 4), R_VSRC((%1) + 3), ((%2) + 3)
    R4_V_SUB_F32_E32     ((%2) + 5), R_VSRC((%2) + 3), ((%1) + 3)
    R4_V_CNDMASK_B32_E32 ((%1) + 3), R_VSRC((%2) + 4), ((%2) + 5)
%endmacro

; Register-only STQ TENSOR_CORE_PERM (p0, p1, p2, p3) -> gfx1201 WMMA 16x16 fragment.
; Inputs:
;   v_p0..v_p3 : scaled fp16x2 weights (p0=k0..7/n0..7, p1=k8..15/n0..7,
;                p2=k0..7/n8..15, p3=k8..15/n8..15)
;   v_dst      : 4 consecutive VGPRs receiving WMMA fragment (n=lane&15, k=half*8+0..7)
;   v_tmp      : 4 consecutive scratch VGPRs (t0, t1, s0, s1)
;   v_b        : 4 consecutive scratch VGPRs (b0..b3, may alias v_p0..v_p3 if separate)
;   v_perm_w   : (4*(lane&7) + 2*(lane>>4) + ((lane>>3)&1)) * 4
;   s_q0, s_q1 : 0xAAAAAAAA, 0xCCCCCCCC
%macro STQ_W_TRANSPOSE_G12 9        ; v_dst, v_p0, v_p1, v_p2, v_p3, v_tmp4, v_perm_w, s_q0, s_q1
    ; Stage 1: swap odd/even lanes within each 4-lane quad (a0=p0, a1=p2, a2=p1, a3=p3)
    R4_S_MOV_B32         S_VCC_LO, %8
    R4_V_CNDMASK_B32_E32 ((%6) + 0), R_VSRC(%4), %2     ; t0 = (q&1) ? p0 : p2
    R4_V_CNDMASK_B32_E32 ((%6) + 1), R_VSRC(%5), %3     ; t1 = (q&1) ? p1 : p3
    R4_V_MOV_B32_DPP     ((%6) + 2), ((%6) + 0), 0x00B1 ; s0 = dpp_x1(t0)
    R4_V_MOV_B32_DPP     ((%6) + 3), ((%6) + 1), 0x00B1 ; s1 = dpp_x1(t1)
    R4_V_CNDMASK_B32_E32 %2, R_VSRC(%2), ((%6) + 2)     ; b0 = (q&1) ? s0 : p0
    R4_V_CNDMASK_B32_E32 %4, R_VSRC((%6) + 2), %4       ; b1 = (q&1) ? p2 : s0
    R4_V_CNDMASK_B32_E32 %3, R_VSRC(%3), ((%6) + 3)     ; b2 = (q&1) ? s1 : p1
    R4_V_CNDMASK_B32_E32 %5, R_VSRC((%6) + 3), %5       ; b3 = (q&1) ? p3 : s1

    ; Stage 2: swap low/high pairs within each 4-lane quad
    R4_S_MOV_B32         S_VCC_LO, %9
    R4_V_CNDMASK_B32_E32 ((%6) + 0), R_VSRC(%3), %2     ; t0 = (q&2) ? b0 : b2
    R4_V_CNDMASK_B32_E32 ((%6) + 1), R_VSRC(%5), %4     ; t1 = (q&2) ? b1 : b3
    R4_V_MOV_B32_DPP     ((%6) + 2), ((%6) + 0), 0x004E ; s0 = dpp_x2(t0)
    R4_V_MOV_B32_DPP     ((%6) + 3), ((%6) + 1), 0x004E ; s1 = dpp_x2(t1)
    R4_V_CNDMASK_B32_E32 %2, R_VSRC(%2), ((%6) + 2)     ; w0
    R4_V_CNDMASK_B32_E32 %4, R_VSRC(%4), ((%6) + 3)     ; w1
    R4_V_CNDMASK_B32_E32 %3, R_VSRC((%6) + 2), %3       ; w2
    R4_V_CNDMASK_B32_E32 %5, R_VSRC((%6) + 3), %5       ; w3

    ; Stage 3: gather into WMMA lane layout (n=lane&15, half=lane>>4)
    R4_DS_BPERMUTE_B32   ((%1) + 0), %7, %2
    R4_DS_BPERMUTE_B32   ((%1) + 1), %7, %4
    R4_DS_BPERMUTE_B32   ((%1) + 2), %7, %3
    R4_DS_BPERMUTE_B32   ((%1) + 3), %7, %5
    R4_S_WAIT_DSCNT      0
%endmacro

; --- Shared-KV CSA helpers (Mode 6 of k_dsv41_pf_glue.asm) ---
%define PF_LOG2_E               0x3FB8AA3B
%define PF_NEG_INF              0xFF800000
%define PF_TWOPI_P0_NEG         0xC0C90000
%define PF_TWOPI_P1_NEG         0xBAFDA000
%define PF_TWOPI_P2_NEG         0xB4A22169

%macro PF_S_MIN_U32 3
    dd (0x89800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro PF_S_MAX_U32 3
    dd (0x8A800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro PF_S_CMP_LT_I32 2
    dd (0xBF040000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro PF_V_ADD_NC_U32_LIT 3
    dd ((0x25 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro

%macro PF_V_FMA_F32_LIT1 4
    dd (0xD6130000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (0xFF << 9) | ((%2) & 0x1FF))
    dd (%3)
%endmacro

%macro PF_UNPACK_BF16X2 3
    R4_V_LSHLREV_B32_E32 %1, R_IMM(16), %3
    R4_V_AND_B32_LIT     %2, 0xFFFF0000, %3
%endmacro

%macro PF_SINCOS_F32 5
    R4_V_MUL_F32_E32     %4, R_INV2PI, %3
    R4_V_RNDNE_F32_E32   %4, R_VSRC(%4)
    PF_V_FMA_F32_LIT1    %5, R_VSRC(%4), PF_TWOPI_P0_NEG, R_VSRC(%3)
    PF_V_FMA_F32_LIT1    %5, R_VSRC(%4), PF_TWOPI_P1_NEG, R_VSRC(%5)
    PF_V_FMA_F32_LIT1    %5, R_VSRC(%4), PF_TWOPI_P2_NEG, R_VSRC(%5)
    R4_V_MUL_F32_E32     %5, R_INV2PI, %5
    R4_V_COS_F32_E32     %1, R_VSRC(%5)
    R4_V_SIN_F32_E32     %2, R_VSRC(%5)
%endmacro

%endif
