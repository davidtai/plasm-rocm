// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/inkling2/k_q8_wmma_b16_i8.s
// Native RDNA3.5 (gfx1151) Pure INT8-WMMA Q8_0 x Q8_1 GEMM (B = 1..16, zero LDS)
//
// Double-buffered block pipeline, 64 VGPRs, 0 LDS, 0 barriers, 0 W-bpermutes.
// Exact 48B kernarg ABI of k_gemv_q8_fast (supports flags bit 0 accum_add).
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_q8_wmma_b16_i8
.p2align 8
.type k_q8_wmma_b16_i8,@function

.macro EMIT_LOAD_BLK dw_v, dx_v, w_v, x_v
    global_load_u16  v\dw_v, v4, s[6:7]
    global_load_b128 v[\w_v : \w_v + 3], v5, s[6:7]
    global_load_b128 v[\w_v + 4 : \w_v + 7], v5, s[6:7] offset:16
    global_load_b32  v\dx_v, v6, s[8:9]
    global_load_b128 v[\x_v : \x_v + 3], v7, s[8:9]
    global_load_b128 v[\x_v + 4 : \x_v + 7], v7, s[8:9] offset:16
    s_add_u32  s6, s6, 34
    s_addc_u32 s7, s7, 0
    s_add_u32  s8, s8, 40
    s_addc_u32 s9, s9, 0
.endm

.macro EMIT_COMP_BLK dw_v, dx_v, w_v, x_v
    v_wmma_i32_16x16x16_iu8 v[16:23], v[\x_v : \x_v + 3], v[\w_v : \w_v + 3], 0 neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[16:23], v[\x_v + 4 : \x_v + 7], v[\w_v + 4 : \w_v + 7], v[16:23] neg_lo:[1,1,0]
    v_cvt_f32_f16_e32 v62, v\dw_v
    v_mov_b32_e32 v24, v25
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
        .if \t > 0
            v_add_nc_u32_e32 v24, 8, v24
        .endif
        ds_bpermute_b32 v63, v24, v\dx_v
        s_waitcnt lgkmcnt(0)
        v_cvt_f32_i32_e32 v[16 + \t], v[16 + \t]
        v_mul_f32_e32 v63, v63, v62
        v_fma_f32 v[8 + \t], v[16 + \t], v63, v[8 + \t]
    .endr
.endm

k_q8_wmma_b16_i8:
    s_load_b256 s[4:11], s[0:1], 0x0        // s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    s_load_b128 s[12:15], s[0:1], 0x20      // s12=B, s13=y_stride, s14=x_stride, s15=flags
    s_waitcnt lgkmcnt(0)

    s_lshr_b32 s16, s11, 5                  // blk_total = K / 32
    v_and_b32_e32 v1, 31, v0
    v_lshrrev_b32_e32 v2, 5, v0
    v_readfirstlane_b32 s23, v2             // wave (0..3)

    s_lshl_b32 s24, s2, 6
    s_lshl_b32 s25, s23, 4
    s_add_u32 s24, s24, s25                 // n_wave = nb * 64 + wave * 16

    s_mul_i32 s25, s16, 34                  // w_row_stride = (K / 32) * 34
    s_mul_i32 s26, s24, s25
    s_mul_hi_u32 s27, s24, s25
    s_add_u32 s6, s6, s26
    s_addc_u32 s7, s7, s27

    v_and_b32_e32 v2, 15, v1                // row (0..15)
    v_lshrrev_b32_e32 v3, 4, v1             // half (0 or 1)
    v_mul_lo_u32 v4, v2, s25
    v_add_nc_u32_e32 v5, 2, v4

    s_sub_u32 s26, s12, 1
    v_min_u32_e32 v24, s26, v2
    v_mul_lo_u32 v6, v24, s14
    v_add_nc_u32_e32 v7, 8, v6

    v_lshlrev_b32_e32 v25, 2, v3            // half * 4 (t = half + 2*r -> lane t*4)

    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
        v_mov_b32_e32 v[8 + \t], 0
    .endr

    EMIT_LOAD_BLK 26, 27, 28, 36
    s_mov_b32 s28, 0

.Lblk_lp:
    s_add_u32 s28, s28, 1
    s_cmp_lt_u32 s28, s16
    s_cbranch_scc0 .Lblk_last0
    EMIT_LOAD_BLK 44, 45, 46, 54
    s_waitcnt vmcnt(6)
    EMIT_COMP_BLK 26, 27, 28, 36

    s_add_u32 s28, s28, 1
    s_cmp_lt_u32 s28, s16
    s_cbranch_scc0 .Lblk_last1
    EMIT_LOAD_BLK 26, 27, 28, 36
    s_waitcnt vmcnt(6)
    EMIT_COMP_BLK 44, 45, 46, 54
    s_branch .Lblk_lp

.Lblk_last0:
    s_waitcnt vmcnt(0)
    EMIT_COMP_BLK 26, 27, 28, 36
    s_branch .Lepi

.Lblk_last1:
    s_waitcnt vmcnt(0)
    EMIT_COMP_BLK 44, 45, 46, 54

.Lepi:
    s_lshl_b32 s27, s24, 2
    s_add_u32 s4, s4, s27
    s_addc_u32 s5, s5, 0

    v_lshlrev_b32_e32 v28, 2, v2            // row * 4
    v_mov_b32_e32 v29, v3                   // t0 = half
    v_mul_lo_u32 v30, v29, s13
    v_add_nc_u32_e32 v30, v30, v28
    s_lshl_b32 s29, s13, 1                  // 2 * y_stride

    s_and_b32 s27, s15, 1
    s_cmp_eq_u32 s27, 0
    s_cbranch_scc0 .Lepi_add

    s_mov_b32 s30, exec_lo
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32 vcc_lo, s12, v29
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lst_skip_\t
        global_store_b32 v30, v[8 + \t], s[4:5]
.Lst_skip_\t:
        s_mov_b32 exec_lo, s30
        .if \t < 7
            v_add_nc_u32_e32 v29, 2, v29
            v_add_nc_u32_e32 v30, s29, v30
        .endif
    .endr
    s_endpgm

.Lepi_add:
    s_mov_b32 s30, exec_lo
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32 vcc_lo, s12, v29
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lad_skip_\t
        global_load_b32 v31, v30, s[4:5]
        s_waitcnt vmcnt(0)
        v_add_f32_e32 v[8 + \t], v[8 + \t], v31
        global_store_b32 v30, v[8 + \t], s[4:5]
.Lad_skip_\t:
        s_mov_b32 exec_lo, s30
        .if \t < 7
            v_add_nc_u32_e32 v29, 2, v29
            v_add_nc_u32_e32 v30, s29, v30
        .endif
    .endr
    s_endpgm
.size k_q8_wmma_b16_i8, .-k_q8_wmma_b16_i8

.rodata
.p2align 6
.amdhsa_kernel k_q8_wmma_b16_i8
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 48
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_next_free_vgpr 64
    .amdhsa_next_free_sgpr 36
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
.end_amdhsa_kernel
