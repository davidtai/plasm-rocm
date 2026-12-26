// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// gfx1151/k_stq_dequant_i8.s - Native RDNA3.5 (gfx1151) Zero-LDS Decode-Once
// STQ -> INT8 (SPEC1 n=64, SPEC1 n=96, PAIR1 n=24..64; exact 96B ABI match)
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_stq_dequant_i8
.p2align 8
.type k_stq_dequant_i8,@function

// Register-only STQ TENSOR_CORE_PERM -> (row=lane&15, half=lane>>4, k=half*8+0..7)
.macro G11_DQ_TRANSPOSE dst_base, p0, p1, p2, p3
    s_mov_b32            vcc_lo, s62
    v_cndmask_b32_e32    v56, \p2, \p0, vcc_lo
    v_cndmask_b32_e32    v57, \p3, \p1, vcc_lo
    v_mov_b32_dpp        v58, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v59, v57 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cndmask_b32_e32    \p0, \p0, v58, vcc_lo
    v_cndmask_b32_e32    \p2, v58, \p2, vcc_lo
    v_cndmask_b32_e32    \p1, \p1, v59, vcc_lo
    v_cndmask_b32_e32    \p3, v59, \p3, vcc_lo

    s_mov_b32            vcc_lo, s63
    v_cndmask_b32_e32    v56, \p1, \p0, vcc_lo
    v_cndmask_b32_e32    v57, \p3, \p2, vcc_lo
    v_mov_b32_dpp        v58, v56 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v59, v57 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cndmask_b32_e32    \p0, \p0, v58, vcc_lo
    v_cndmask_b32_e32    \p2, \p2, v59, vcc_lo
    v_cndmask_b32_e32    \p1, v58, \p1, vcc_lo
    v_cndmask_b32_e32    \p3, v59, \p3, vcc_lo

    ds_bpermute_b32      v[\dst_base + 0], v41, \p0
    ds_bpermute_b32      v[\dst_base + 1], v41, \p2
    ds_bpermute_b32      v[\dst_base + 2], v41, \p1
    ds_bpermute_b32      v[\dst_base + 3], v41, \p3
    s_waitcnt            lgkmcnt(0)
.endm

.macro G11_DQ_SPEC1_PAIR dst, cw0, cw1
    v_and_b32_e32        v60, s35, \cw0
    v_and_b32_e32        v61, s35, \cw1
    v_mul_u32_u24_e32    v62, s65, v60
    v_mul_u32_u24_e32    v63, s65, v61
    v_mul_u32_u24_e32    v60, s64, v60
    v_mul_u32_u24_e32    v61, s64, v61
    v_lshl_add_u32       v60, v62, 16, v60
    v_lshl_add_u32       v61, v63, 16, v61
    v_and_b32_e32        v62, s34, v60
    v_and_b32_e32        v63, s34, v61
    v_add_f16_e32        \dst\().l, v62.l, v62.h
    v_add_f16_e32        \dst\().h, v63.l, v63.h
    v_pk_mul_f16         \dst, \dst, v44
.endm

.macro G11_DQ_SPEC1_N64_KT kt, w_reg
    .if \kt < 7
        s_waitcnt        vmcnt(1)
    .else
        s_waitcnt        vmcnt(0)
    .endif
    v_mov_b32_e32        v50, \w_reg
    ds_bpermute_b32      v51, v4, v50
    .if \kt < 6
        global_load_b32  \w_reg, v2, s[6:7]
        s_add_u32        s6, s6, s22
        s_addc_u32       s7, s7, 0
    .endif
    s_waitcnt            lgkmcnt(0)

    v_alignbit_b32       v56, v51, v50, 28
    v_alignbit_b32       v57, v51, v50, 24
    G11_DQ_SPEC1_PAIR    v52, v56, v57

    v_alignbit_b32       v56, v51, v50, 20
    v_alignbit_b32       v57, v51, v50, 16
    G11_DQ_SPEC1_PAIR    v53, v56, v57

    v_lshrrev_b32_e32    v56, 12, v50
    v_lshrrev_b32_e32    v57, 8,  v50
    G11_DQ_SPEC1_PAIR    v54, v56, v57

    v_lshrrev_b32_e32    v56, 4,  v50
    G11_DQ_SPEC1_PAIR    v55, v56, v50

    G11_DQ_TRANSPOSE     (8 + \kt * 4), v52, v53, v54, v55
.endm

.macro G11_DQ_SPEC1_N96_KT kt, wA, wB
    .if \kt < 7
        s_waitcnt        vmcnt(2)
    .else
        s_waitcnt        vmcnt(0)
    .endif
    ds_bpermute_b32      v50, v4, \wA
    ds_bpermute_b32      v53, v4, \wB
    ds_bpermute_b32      v51, v5, \wA
    ds_bpermute_b32      v54, v5, \wB
    ds_bpermute_b32      v52, v6, \wA
    ds_bpermute_b32      v55, v6, \wB
    s_waitcnt            lgkmcnt(0)

    s_mov_b32            vcc_lo, s56
    v_cndmask_b32_e32    v50, v50, v53, vcc_lo
    s_mov_b32            vcc_lo, s57
    v_cndmask_b32_e32    v51, v51, v54, vcc_lo
    s_mov_b32            vcc_lo, s58
    v_cndmask_b32_e32    v52, v52, v55, vcc_lo

    .if \kt < 6
        global_load_b32  \wA, v2, s[6:7]
        global_load_b32  \wB, v3, s[6:7]
        s_add_u32        s6, s6, s22
        s_addc_u32       s7, s7, 0
    .endif

    v_alignbit_b32       v58, v51, v50, v7
    v_alignbit_b32       v59, v52, v51, v7

    v_lshrrev_b32_e32    v56, 10, v59
    v_lshrrev_b32_e32    v57, 4,  v59
    G11_DQ_SPEC1_PAIR    v52, v56, v57

    v_alignbit_b32       v56, v59, v58, 30
    v_alignbit_b32       v57, v59, v58, 24
    G11_DQ_SPEC1_PAIR    v53, v56, v57

    v_alignbit_b32       v56, v59, v58, 18
    v_alignbit_b32       v57, v59, v58, 12
    G11_DQ_SPEC1_PAIR    v54, v56, v57

    v_alignbit_b32       v56, v59, v58, 6
    G11_DQ_SPEC1_PAIR    v55, v56, v58

    G11_DQ_TRANSPOSE     (8 + \kt * 4), v52, v53, v54, v55
.endm

.macro G11_DQ_PAIR1_KT kt, w_reg
    .if \kt < 6
        s_waitcnt        vmcnt(2)
    .elseif \kt == 6
        s_waitcnt        vmcnt(1)
    .else
        s_waitcnt        vmcnt(0)
    .endif
    ds_bpermute_b32      v50, v3, \w_reg
    ds_bpermute_b32      v51, v4, \w_reg
    ds_bpermute_b32      v52, v5, \w_reg
    s_waitcnt            lgkmcnt(0)

    .if \kt < 5
        global_load_b32  \w_reg, v2, s[6:7]
        s_add_u32        s6, s6, s22
        s_addc_u32       s7, s7, 0
    .endif

    v_alignbit_b32       v59, v51, v50, v6
    v_alignbit_b32       v58, v52, v51, v6

    v_alignbit_b32       v52, v58, v59, s37
    v_alignbit_b32       v53, v58, v59, s38
    v_lshrrev_b32_e32    v54, s39, v59
    v_and_b32_e32        v52, s36, v52
    v_and_b32_e32        v53, s36, v53
    v_and_b32_e32        v54, s36, v54
    v_and_b32_e32        v55, s36, v59

    v_mul_u32_u24_e32    v60, s65, v52
    v_mul_u32_u24_e32    v61, s65, v53
    v_mul_u32_u24_e32    v62, s65, v54
    v_mul_u32_u24_e32    v63, s65, v55
    v_mul_u32_u24_e32    v52, s64, v52
    v_mul_u32_u24_e32    v53, s64, v53
    v_mul_u32_u24_e32    v54, s64, v54
    v_mul_u32_u24_e32    v55, s64, v55
    v_lshl_add_u32       v52, v60, 16, v52
    v_lshl_add_u32       v53, v61, 16, v53
    v_lshl_add_u32       v54, v62, 16, v54
    v_lshl_add_u32       v55, v63, 16, v55
    v_alignbit_b32       v60, v52, v52, s33
    v_alignbit_b32       v61, v53, v53, s33
    v_alignbit_b32       v62, v54, v54, s33
    v_alignbit_b32       v63, v55, v55, s33
    v_and_b32_e32        v52, s34, v52
    v_and_b32_e32        v53, s34, v53
    v_and_b32_e32        v54, s34, v54
    v_and_b32_e32        v55, s34, v55
    v_and_b32_e32        v60, s35, v60
    v_and_b32_e32        v61, s35, v61
    v_and_b32_e32        v62, s35, v62
    v_and_b32_e32        v63, s35, v63
    v_add_f16_e32        v52.l, v52.l, v52.h
    v_add_f16_e32        v53.l, v53.l, v53.h
    v_add_f16_e32        v54.l, v54.l, v54.h
    v_add_f16_e32        v55.l, v55.l, v55.h
    v_add_f16_e32        v52.h, v60.l, v60.h
    v_add_f16_e32        v53.h, v61.l, v61.h
    v_add_f16_e32        v54.h, v62.l, v62.h
    v_add_f16_e32        v55.h, v63.l, v63.h
    v_pk_mul_f16         v52, v52, v44
    v_pk_mul_f16         v53, v53, v44
    v_pk_mul_f16         v54, v54, v44
    v_pk_mul_f16         v55, v55, v44

    G11_DQ_TRANSPOSE     (8 + \kt * 4), v52, v53, v54, v55
.endm

k_stq_dequant_i8:
    s_load_b256          s[4:11],  s[0:1], 0x0
    s_load_b256          s[12:19], s[0:1], 0x20
    s_load_b128          s[20:23], s[0:1], 0x40
    s_waitcnt            lgkmcnt(0)

    s_mov_b32            s28, s6
    s_mov_b32            s29, s7
    s_mov_b32            s6,  s8
    s_mov_b32            s7,  s9
    s_mov_b32            s8,  s28
    s_mov_b32            s9,  s29
    s_mov_b32            s24, s23
    s_mov_b32            s23, s22

    s_cmp_eq_u32         s16, 0
    s_cbranch_scc0       .Lhave_G
    s_mov_b32            s16, 1
.Lhave_G:
    s_cmp_eq_u32         s17, 0
    s_cbranch_scc0       .Lhave_U
    s_mov_b32            s17, 1
.Lhave_U:

    v_and_b32_e32        v1, 31, v0
    v_lshrrev_b32_e32    v50, 5, v0
    v_readfirstlane_b32  s29, v50

    s_lshl_b32           s30, s2, 2
    s_add_u32            s30, s30, s29

    s_lshr_b32           s42, s14, 4
    s_lshr_b32           s43, s15, 7
    s_mul_i32            s44, s43, s42
    s_mul_i32            s45, s16, s44
    s_mul_i32            s46, s17, s45
    s_cmp_lt_u32         s30, s46
    s_cbranch_scc0       .Lexit

    s_mov_b32            s25, 0
    s_mov_b32            s47, s30
    s_cmp_eq_u32         s17, 1
    s_cbranch_scc1       .Ldiv_u_done
.Ldiv_u:
    s_cmp_lt_u32         s47, s45
    s_cbranch_scc1       .Ldiv_u_done
    s_sub_u32            s47, s47, s45
    s_add_u32            s25, s25, 1
    s_branch             .Ldiv_u
.Ldiv_u_done:

    s_mov_b32            s26, 0
    s_cmp_eq_u32         s16, 1
    s_cbranch_scc1       .Ldiv_g_done
.Ldiv_g:
    s_cmp_lt_u32         s47, s44
    s_cbranch_scc1       .Ldiv_g_done
    s_sub_u32            s47, s47, s44
    s_add_u32            s26, s26, 1
    s_branch             .Ldiv_g
.Ldiv_g_done:

    v_cvt_f32_u32_e32    v50, s42
    v_rcp_f32_e32        v50, v50
    v_cvt_f32_u32_e32    v51, s47
    v_mul_f32_e32        v50, v51, v50
    v_cvt_i32_f32_e32    v50, v50
    v_readfirstlane_b32  s27, v50
    s_mul_i32            s48, s27, s42
.Ldiv_kb_dec:
    s_cmp_ge_u32         s47, s48
    s_cbranch_scc1       .Ldiv_kb_ok
    s_sub_u32            s27, s27, 1
    s_sub_u32            s48, s48, s42
    s_branch             .Ldiv_kb_dec
.Ldiv_kb_ok:
    s_sub_u32            s28, s47, s48
.Ldiv_kb_inc:
    s_cmp_ge_u32         s28, s42
    s_cbranch_scc0       .Ldiv_kb_done
    s_add_u32            s27, s27, 1
    s_sub_u32            s28, s28, s42
    s_branch             .Ldiv_kb_inc
.Ldiv_kb_done:

    s_bitcmp1_b32        s19, 3
    s_cbranch_scc0       .Lhave_tptr
    s_lshl_b32           s47, s25, 3
    s_add_u32            s48, s6,  s47
    s_addc_u32           s49, s7,  0
    s_load_b64           s[6:7], s[48:49], 0x0
    s_or_b32             s47, s12, s13
    s_cmp_eq_u32         s47, 0
    s_cbranch_scc1       .Lwait_tptr
    s_lshl_b32           s47, s25, 2
    s_add_u32            s48, s12, s47
    s_addc_u32           s49, s13, 0
    s_load_b32           s20, s[48:49], 0x0
.Lwait_tptr:
    s_waitcnt            lgkmcnt(0)
.Lhave_tptr:
    s_or_b32             s47, s6, s7
    s_cmp_eq_u32         s47, 0
    s_cbranch_scc1       .Lexit

    s_mov_b32            s47, 2048
    s_mul_i32            s48, s30, s47
    s_mul_hi_u32         s49, s30, s47
    s_add_u32            s4,  s4,  s48
    s_addc_u32           s5,  s5,  s49

    s_mov_b32            s47, 64
    s_mul_i32            s48, s30, s47
    s_mul_hi_u32         s49, s30, s47
    s_add_u32            s8,  s8,  s48
    s_addc_u32           s9,  s9,  s49

    v_and_b32_e32        v41, 7, v1
    v_lshlrev_b32_e32    v41, 2, v41
    v_lshrrev_b32_e32    v50, 4, v1
    v_lshlrev_b32_e32    v51, 1, v50
    v_add_nc_u32_e32     v41, v41, v51
    v_lshrrev_b32_e32    v51, 3, v1
    v_and_b32_e32        v51, 1, v51
    v_add_nc_u32_e32     v41, v41, v51
    v_lshlrev_b32_e32    v41, 2, v41

    v_xor_b32_e32        v42, 16, v1
    v_lshlrev_b32_e32    v42, 2, v42

    v_and_b32_e32        v43, 15, v1
    v_lshlrev_b32_e32    v43, 4, v43
    v_lshlrev_b32_e32    v51, 3, v50
    v_add_nc_u32_e32     v43, v43, v51

    v_mov_b32_e32        v44, 0x6C006C00
    v_mov_b32_e32        v45, 0x7FFF7FFF
    s_mov_b32            s62, 0xAAAAAAAA
    s_mov_b32            s63, 0xCCCCCCCC

    s_cmp_eq_u32         s18, 0
    s_cbranch_scc1       .Ltb_n64
    s_cmp_eq_u32         s18, 1
    s_cbranch_scc1       .Ltb_n96
    s_lshl_b32           s50, s20, 1
    s_branch             .Ltb_ready
.Ltb_n64:
    s_mov_b32            s50, 128
    s_branch             .Ltb_ready
.Ltb_n96:
    s_mov_b32            s50, 192
.Ltb_ready:

    s_lshr_b32           s51, s15, 4
    s_lshl_b32           s52, s27, 3
    s_mul_i32            s53, s51, s42
    s_mul_i32            s53, s26, s53

    s_bitcmp1_b32        s19, 0
    s_cbranch_scc1       .Lpm_stride

    s_mul_i32            s22, s42, s50
    s_mul_i32            s54, s52, s42
    s_add_u32            s54, s54, s28
    s_add_u32            s53, s53, s54
    s_branch             .Ladd_t_off

.Lpm_stride:
    s_lshl_b32           s22, s50, 1
    s_lshr_b32           s54, s28, 1
    s_mul_i32            s54, s54, s51
    s_add_u32            s54, s54, s52
    s_lshl_b32           s54, s54, 1
    s_and_b32            s55, s28, 1
    s_or_b32             s54, s54, s55
    s_add_u32            s53, s53, s54

.Ladd_t_off:
    s_mul_i32            s54, s53, s50
    s_mul_hi_u32         s55, s53, s50
    s_add_u32            s6,  s6,  s54
    s_addc_u32           s7,  s7,  s55

    s_cmp_eq_u32         s18, 0
    s_cbranch_scc1       .Ldo_spec1_n64
    s_cmp_eq_u32         s18, 1
    s_cbranch_scc1       .Ldo_spec1_n96
    s_branch             .Ldo_pair1

.Ldo_spec1_n64:
    s_cmp_eq_u32         s21, 0
    s_cbranch_scc0       .Ln64_have_m
    s_mov_b32            s21, 0x3FED4CEF
.Ln64_have_m:
    s_and_b32            s64, s21, 0xFFFF
    s_lshr_b32           s65, s21, 16
    s_mov_b32            s34, s23
    s_cmp_eq_u32         s34, 0
    s_cbranch_scc0       .Ln64_have_k
    s_mov_b32            s34, 0x8FF08FF0
.Ln64_have_k:
    s_mov_b32            s35, s24
    s_cmp_eq_u32         s35, 0
    s_cbranch_scc0       .Ln64_have_w
    s_mov_b32            s35, 0x7FFF
.Ln64_have_w:

    v_lshlrev_b32_e32    v2, 2, v1
    v_add_nc_u32_e32     v4, -1, v1
    v_and_b32_e32        v4, 31, v4
    v_lshlrev_b32_e32    v4, 2, v4

    global_load_b32      v46, v2, s[6:7]
    s_add_u32            s6, s6, s22
    s_addc_u32           s7, s7, 0
    global_load_b32      v47, v2, s[6:7]
    s_add_u32            s6, s6, s22
    s_addc_u32           s7, s7, 0

    G11_DQ_SPEC1_N64_KT  0, v46
    G11_DQ_SPEC1_N64_KT  1, v47
    G11_DQ_SPEC1_N64_KT  2, v46
    G11_DQ_SPEC1_N64_KT  3, v47
    G11_DQ_SPEC1_N64_KT  4, v46
    G11_DQ_SPEC1_N64_KT  5, v47
    G11_DQ_SPEC1_N64_KT  6, v46
    G11_DQ_SPEC1_N64_KT  7, v47
    s_branch             .Lquant_store

.Ldo_spec1_n96:
    s_cmp_eq_u32         s21, 0
    s_cbranch_scc0       .Ln96_have_m
    s_mov_b32            s21, 0xD0003751
.Ln96_have_m:
    s_and_b32            s64, s21, 0xFFFF
    s_lshr_b32           s65, s21, 16
    s_mov_b32            s34, s23
    s_cmp_eq_u32         s34, 0
    s_cbranch_scc0       .Ln96_have_k
    s_mov_b32            s34, 0x8FF98FFF
.Ln96_have_k:
    s_mov_b32            s35, s24
    s_cmp_eq_u32         s35, 0
    s_cbranch_scc0       .Ln96_have_w
    s_mov_b32            s35, 0x7FFF
.Ln96_have_w:

    v_lshlrev_b32_e32    v2, 2, v1
    v_add_nc_u32_e32     v3, 32, v1
    v_min_u32_e32        v3, 47, v3
    v_lshlrev_b32_e32    v3, 2, v3

    v_add_nc_u32_e32     v50, 1, v1
    v_mul_lo_u32         v50, v50, 48
    v_sub_nc_u32_e32     v7,  0, v50
    v_and_b32_e32        v7,  31, v7
    v_add_nc_u32_e32     v4,  -1, v50
    v_lshrrev_b32_e32    v4,  5, v4
    v_mov_b32_e32        v51, 47
    v_add_nc_u32_e32     v5,  -1, v4
    v_cmp_eq_u32_e32     vcc_lo, 0, v4
    v_cndmask_b32_e32    v5,  v5, v51, vcc_lo
    v_add_nc_u32_e32     v6,  -1, v5
    v_cmp_eq_u32_e32     vcc_lo, 0, v5
    v_cndmask_b32_e32    v6,  v6, v51, vcc_lo

    v_cmp_le_u32_e32     vcc_lo, 32, v4
    s_mov_b32            s56, vcc_lo
    v_cmp_le_u32_e32     vcc_lo, 32, v5
    s_mov_b32            s57, vcc_lo
    v_cmp_le_u32_e32     vcc_lo, 32, v6
    s_mov_b32            s58, vcc_lo
    v_and_b32_e32        v4,  31, v4
    v_and_b32_e32        v5,  31, v5
    v_and_b32_e32        v6,  31, v6
    v_lshlrev_b32_e32    v4,  2, v4
    v_lshlrev_b32_e32    v5,  2, v5
    v_lshlrev_b32_e32    v6,  2, v6

    global_load_b32      v46, v2, s[6:7]
    global_load_b32      v47, v3, s[6:7]
    s_add_u32            s6, s6, s22
    s_addc_u32           s7, s7, 0
    global_load_b32      v48, v2, s[6:7]
    global_load_b32      v49, v3, s[6:7]
    s_add_u32            s6, s6, s22
    s_addc_u32           s7, s7, 0

    G11_DQ_SPEC1_N96_KT  0, v46, v47
    G11_DQ_SPEC1_N96_KT  1, v48, v49
    G11_DQ_SPEC1_N96_KT  2, v46, v47
    G11_DQ_SPEC1_N96_KT  3, v48, v49
    G11_DQ_SPEC1_N96_KT  4, v46, v47
    G11_DQ_SPEC1_N96_KT  5, v48, v49
    G11_DQ_SPEC1_N96_KT  6, v46, v47
    G11_DQ_SPEC1_N96_KT  7, v48, v49
    s_branch             .Lquant_store

.Ldo_pair1:
    s_sub_u32            s50, s20, 24
    s_lshl_b32           s50, s50, 3
    s_add_u32            s52, s10, s50
    s_addc_u32           s53, s11, 0
    s_load_b128          s[32:35], s[52:53], 0x0
    s_waitcnt            lgkmcnt(0)
    s_and_b32            s64, s32, 0xFFFF
    s_lshr_b32           s65, s32, 16

    s_mov_b32            s36, 0xFFFF
    s_lshr_b32           s50, s19, 1
    s_and_b32            s50, s50, 3
    s_cmp_eq_u32         s50, 0
    s_cbranch_scc1       .Lp1_win_done
    s_cmp_eq_u32         s50, 1
    s_cbranch_scc1       .Lp1_win_18
    s_cmp_ge_u32         s20, 48
    s_cbranch_scc0       .Lp1_win_done
.Lp1_win_18:
    s_mov_b32            s36, 0x3FFFF
.Lp1_win_done:

    s_lshr_b32           s50, s20, 1
    s_sub_u32            s51, s50, 1
    s_lshr_b32           s37, s20, 3
    s_sub_u32            s37, s50, s37
    s_lshr_b32           s38, s20, 2
    s_sub_u32            s38, s50, s38
    s_mul_i32            s39, s20, 3
    s_lshr_b32           s39, s39, 3
    s_sub_u32            s39, s50, s39

    v_min_u32_e32        v2, s51, v1
    v_lshlrev_b32_e32    v2, 2, v2

    v_mov_b32_e32        v52, s51
    v_add_nc_u32_e32     v53, 1, v1
    v_mul_lo_u32         v53, v53, s50
    v_sub_nc_u32_e32     v6,  0, v53
    v_and_b32_e32        v6,  31, v6
    v_add_nc_u32_e32     v3,  -1, v53
    v_lshrrev_b32_e32    v3,  5, v3
    v_add_nc_u32_e32     v4,  -1, v3
    v_cmp_eq_u32_e32     vcc_lo, 0, v3
    v_cndmask_b32_e32    v4,  v4, v52, vcc_lo
    v_add_nc_u32_e32     v5,  -1, v4
    v_cmp_eq_u32_e32     vcc_lo, 0, v4
    v_cndmask_b32_e32    v5,  v5, v52, vcc_lo
    v_lshlrev_b32_e32    v3,  2, v3
    v_lshlrev_b32_e32    v4,  2, v4
    v_lshlrev_b32_e32    v5,  2, v5

    global_load_b32      v46, v2, s[6:7]
    s_add_u32            s6, s6, s22
    s_addc_u32           s7, s7, 0
    global_load_b32      v47, v2, s[6:7]
    s_add_u32            s6, s6, s22
    s_addc_u32           s7, s7, 0
    global_load_b32      v48, v2, s[6:7]
    s_add_u32            s6, s6, s22
    s_addc_u32           s7, s7, 0

    G11_DQ_PAIR1_KT      0, v46
    G11_DQ_PAIR1_KT      1, v47
    G11_DQ_PAIR1_KT      2, v48
    G11_DQ_PAIR1_KT      3, v46
    G11_DQ_PAIR1_KT      4, v47
    G11_DQ_PAIR1_KT      5, v48
    G11_DQ_PAIR1_KT      6, v46
    G11_DQ_PAIR1_KT      7, v47

.Lquant_store:
    v_and_b32_e32        v40, v45, v8
    .irp r, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39
        v_and_b32_e32    v50, v45, v\r
        v_pk_max_f16     v40, v40, v50
    .endr

    v_lshrrev_b32_e32    v51, 16, v40
    v_cvt_f32_f16_e32    v50, v40.l
    v_cvt_f32_f16_e32    v51, v51.l
    v_max_f32_e32        v50, v50, v51
    ds_bpermute_b32      v51, v42, v50
    s_waitcnt            lgkmcnt(0)
    v_max_f32_e32        v50, v50, v51

    s_mov_b32            s50, 0x3C010204
    v_mul_f32_e32        v51, s50, v50

    v_rcp_f32_e32        v52, v50
    v_mul_f32_e32        v53, v50, v52
    v_sub_f32_e32        v53, 2.0, v53
    v_mul_f32_e32        v52, v52, v53
    s_mov_b32            s50, 0x42FE0000
    v_mul_f32_e32        v52, s50, v52
    v_cmp_lt_f32_e32     vcc_lo, 0, v50
    v_cndmask_b32_e32    v52, 0, v52, vcc_lo

    v_cmp_gt_u32_e32     vcc_lo, 16, v1
    s_and_saveexec_b32   s50, vcc_lo
    s_cbranch_execz      .Lskip_wscale_st
    v_lshlrev_b32_e32    v53, 2, v1
    global_store_b32     v53, v51, s[8:9]
.Lskip_wscale_st:
    s_mov_b32            exec_lo, s50

    v_mov_b32_e32        v53, 0x43000000
    s_mov_b32            s51, 0x80808080

    .irp kt, 0, 1, 2, 3, 4, 5, 6, 7
        v_lshrrev_b32_e32 v55, 16, v[8 + \kt * 4 + 0]
        v_lshrrev_b32_e32 v57, 16, v[8 + \kt * 4 + 1]
        v_cvt_f32_f16_e32 v54, v[8 + \kt * 4 + 0].l
        v_cvt_f32_f16_e32 v55, v55.l
        v_cvt_f32_f16_e32 v56, v[8 + \kt * 4 + 1].l
        v_cvt_f32_f16_e32 v57, v57.l
        v_fma_f32         v54, v54, v52, v53
        v_fma_f32         v55, v55, v52, v53
        v_fma_f32         v56, v56, v52, v53
        v_fma_f32         v57, v57, v52, v53
        v_cvt_pk_u8_f32   v62, v54, 0, 0
        v_cvt_pk_u8_f32   v62, v55, 1, v62
        v_cvt_pk_u8_f32   v62, v56, 2, v62
        v_cvt_pk_u8_f32   v62, v57, 3, v62
        v_xor_b32_e32     v62, s51, v62

        v_lshrrev_b32_e32 v55, 16, v[8 + \kt * 4 + 2]
        v_lshrrev_b32_e32 v57, 16, v[8 + \kt * 4 + 3]
        v_cvt_f32_f16_e32 v54, v[8 + \kt * 4 + 2].l
        v_cvt_f32_f16_e32 v55, v55.l
        v_cvt_f32_f16_e32 v56, v[8 + \kt * 4 + 3].l
        v_cvt_f32_f16_e32 v57, v57.l
        v_fma_f32         v54, v54, v52, v53
        v_fma_f32         v55, v55, v52, v53
        v_fma_f32         v56, v56, v52, v53
        v_fma_f32         v57, v57, v52, v53
        v_cvt_pk_u8_f32   v63, v54, 0, 0
        v_cvt_pk_u8_f32   v63, v55, 1, v63
        v_cvt_pk_u8_f32   v63, v56, 2, v63
        v_cvt_pk_u8_f32   v63, v57, 3, v63
        v_xor_b32_e32     v63, s51, v63

        global_store_b64  v43, v[62:63], s[4:5] offset:(\kt * 256)
    .endr

.Lexit:
    s_endpgm
.Lfunc_end0:
.size k_stq_dequant_i8, .Lfunc_end0 - k_stq_dequant_i8

.rodata
.p2align 6
.amdhsa_kernel k_stq_dequant_i8
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 96
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 96
    .amdhsa_next_free_sgpr 72
    .amdhsa_reserve_vcc 1
    .amdhsa_wavefront_size32 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version:
  - 1
  - 2
amdhsa.kernels:
  - .name:           k_stq_dequant_i8
    .symbol:         k_stq_dequant_i8.kd
    .kernarg_segment_size: 96
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .wavefront_size: 32
    .sgpr_count:     72
    .vgpr_count:     96
    .max_flat_workgroup_size: 128
...
.end_amdgpu_metadata
