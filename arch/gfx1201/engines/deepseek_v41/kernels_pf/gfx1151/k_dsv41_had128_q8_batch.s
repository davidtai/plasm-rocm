// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// gfx1151/k_dsv41_had128_q8_batch.s - Native RDNA3.5 (gfx1151) Zero-LDS
// Batched H128(x*suh) -> Q8_128 (exact 96B ABI match to gfx1201 version)
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_dsv41_had128_q8_batch
.p2align 8
.type k_dsv41_had128_q8_batch,@function

.macro G11_FWHT_DPP_V24_27 dpp_op, bit_mask
    v_mov_b32_dpp        v28, v24 \dpp_op row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v29, v25 \dpp_op row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v30, v26 \dpp_op row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v31, v27 \dpp_op row_mask:0xf bank_mask:0xf
    v_and_b32_e32        v34, \bit_mask, v1
    v_cmp_ne_u32_e32     vcc_lo, 0, v34
    v_add_f32_e32        v32, v24, v28
    v_sub_f32_e32        v33, v28, v24
    v_cndmask_b32_e32    v24, v32, v33, vcc_lo
    v_add_f32_e32        v32, v25, v29
    v_sub_f32_e32        v33, v29, v25
    v_cndmask_b32_e32    v25, v32, v33, vcc_lo
    v_add_f32_e32        v32, v26, v30
    v_sub_f32_e32        v33, v30, v26
    v_cndmask_b32_e32    v26, v32, v33, vcc_lo
    v_add_f32_e32        v32, v27, v31
    v_sub_f32_e32        v33, v31, v27
    v_cndmask_b32_e32    v27, v32, v33, vcc_lo
.endm

k_dsv41_had128_q8_batch:
    s_load_b256          s[4:11],  s[0:1], 0x0
    s_load_b256          s[12:19], s[0:1], 0x20
    s_load_b256          s[20:27], s[0:1], 0x40
    s_waitcnt            lgkmcnt(0)

    s_cmp_eq_u32         s20, 0
    s_cbranch_scc0       .Lhave_G
    s_mov_b32            s20, 1
.Lhave_G:
    s_cmp_eq_u32         s21, 0
    s_cbranch_scc0       .Lhave_xrs
    s_lshl_b32           s21, s19, 2
.Lhave_xrs:
    s_cmp_eq_u32         s22, 0
    s_cbranch_scc0       .Lhave_xgs
    s_mul_i32            s22, s18, s21
.Lhave_xgs:

    v_and_b32_e32        v1, 31, v0
    v_lshrrev_b32_e32    v2, 5, v0
    v_readfirstlane_b32  s28, v2

    s_lshl_b32           s29, s2, 2
    s_add_u32            s29, s29, s28

    s_lshr_b32           s30, s19, 7
    s_mul_i32            s31, s18, s30
    s_mul_i32            s32, s20, s31
    s_cmp_lt_u32         s29, s32
    s_cbranch_scc0       .Lexit

    s_mov_b32            s33, 0
    s_mov_b32            s34, s29
    s_cmp_eq_u32         s20, 1
    s_cbranch_scc1       .Ldiv_g_done
.Ldiv_g:
    s_cmp_lt_u32         s34, s31
    s_cbranch_scc1       .Ldiv_g_done
    s_sub_u32            s34, s34, s31
    s_add_u32            s33, s33, 1
    s_branch             .Ldiv_g
.Ldiv_g_done:

    v_cvt_f32_u32_e32    v2, s30
    v_rcp_f32_e32        v2, v2
    v_cvt_f32_u32_e32    v3, s34
    v_mul_f32_e32        v2, v3, v2
    v_cvt_i32_f32_e32    v2, v2
    v_readfirstlane_b32  s35, v2
    s_mul_i32            s37, s35, s30
.Ldiv_b_dec:
    s_cmp_ge_u32         s34, s37
    s_cbranch_scc1       .Ldiv_b_ok
    s_sub_u32            s35, s35, 1
    s_sub_u32            s37, s37, s30
    s_branch             .Ldiv_b_dec
.Ldiv_b_ok:
    s_sub_u32            s36, s34, s37
.Ldiv_b_inc:
    s_cmp_ge_u32         s36, s30
    s_cbranch_scc0       .Ldiv_b_done
    s_add_u32            s35, s35, 1
    s_sub_u32            s36, s36, s30
    s_branch             .Ldiv_b_inc
.Ldiv_b_done:

    s_mov_b32            s38, s35
    s_or_b32             s39, s12, s13
    s_cmp_eq_u32         s39, 0
    s_cbranch_scc1       .Lhave_src_row

    s_lshl_b32           s39, s35, 2
    s_add_u32            s40, s12, s39
    s_addc_u32           s41, s13, 0
    s_load_b32           s38, s[40:41], 0x0
    s_or_b32             s42, s14, s15
    s_cmp_eq_u32         s42, 0
    s_cbranch_scc1       .Lwait_tok_only
    s_add_u32            s40, s14, s39
    s_addc_u32           s41, s15, 0
    s_load_b32           s42, s[40:41], 0x0
    s_waitcnt            lgkmcnt(0)
    s_mul_i32            s38, s38, s23
    s_add_u32            s38, s38, s42
    s_branch             .Lhave_src_row
.Lwait_tok_only:
    s_waitcnt            lgkmcnt(0)
.Lhave_src_row:

    s_bitcmp1_b32        s24, 0
    s_cbranch_scc0       .Lsuh_direct

    s_mov_b32            s39, 0
    s_or_b32             s40, s16, s17
    s_cmp_eq_u32         s40, 0
    s_cbranch_scc1       .Lsuh_deref
    s_lshl_b32           s40, s35, 2
    s_add_u32            s40, s16, s40
    s_addc_u32           s41, s17, 0
    s_load_b32           s39, s[40:41], 0x0
    s_waitcnt            lgkmcnt(0)
.Lsuh_deref:
    s_lshl_b32           s39, s39, 3
    s_add_u32            s40, s10, s39
    s_addc_u32           s41, s11, 0
    s_load_b64           s[10:11], s[40:41], 0x0
    s_waitcnt            lgkmcnt(0)
    s_lshl_b32           s39, s36, 8
    s_add_u32            s10, s10, s39
    s_addc_u32           s11, s11, 0
    s_branch             .Lsuh_ready

.Lsuh_direct:
    s_lshl_b32           s39, s19, 1
    s_mul_i32            s40, s33, s39
    s_mul_hi_u32         s41, s33, s39
    s_add_u32            s10, s10, s40
    s_addc_u32           s11, s11, s41
    s_lshl_b32           s39, s36, 8
    s_add_u32            s10, s10, s39
    s_addc_u32           s11, s11, 0
.Lsuh_ready:

    s_mul_i32            s40, s33, s22
    s_mul_hi_u32         s41, s33, s22
    s_add_u32            s8,  s8,  s40
    s_addc_u32           s9,  s9,  s41
    s_mul_i32            s40, s38, s21
    s_mul_hi_u32         s41, s38, s21
    s_add_u32            s8,  s8,  s40
    s_addc_u32           s9,  s9,  s41
    s_lshl_b32           s40, s36, 9
    s_add_u32            s8,  s8,  s40
    s_addc_u32           s9,  s9,  0

    s_mov_b32            s39, 128
    s_mul_i32            s40, s29, s39
    s_mul_hi_u32         s41, s29, s39
    s_add_u32            s4,  s4,  s40
    s_addc_u32           s5,  s5,  s41

    s_mul_i32            s39, s33, s30
    s_add_u32            s39, s39, s36
    s_mul_i32            s40, s39, s18
    s_add_u32            s40, s40, s35
    s_lshl_b32           s41, s40, 2
    s_lshr_b32           s42, s40, 30
    s_add_u32            s6,  s6,  s41
    s_addc_u32           s7,  s7,  s42

    v_lshlrev_b32_e32    v40, 4, v1
    v_lshlrev_b32_e32    v6,  3, v1
    v_lshlrev_b32_e32    v41, 2, v1
    v_xor_b32_e32        v42, 16, v1
    v_lshlrev_b32_e32    v42, 2, v42

    global_load_b128     v[24:27], v40, s[8:9]
    global_load_b64      v[28:29], v6,  s[10:11]
    s_waitcnt            vmcnt(0)

    v_lshrrev_b32_e32    v30, 16, v28
    v_lshrrev_b32_e32    v31, 16, v29
    v_cvt_f32_f16_e32    v28, v28.l
    v_cvt_f32_f16_e32    v30, v30.l
    v_cvt_f32_f16_e32    v29, v29.l
    v_cvt_f32_f16_e32    v31, v31.l

    v_mul_f32_e32        v24, v28, v24
    v_mul_f32_e32        v25, v30, v25
    v_mul_f32_e32        v26, v29, v26
    v_mul_f32_e32        v27, v31, v27

    v_add_f32_e32        v28, v24, v25
    v_sub_f32_e32        v29, v24, v25
    v_add_f32_e32        v30, v26, v27
    v_sub_f32_e32        v31, v26, v27
    v_add_f32_e32        v24, v28, v30
    v_add_f32_e32        v25, v29, v31
    v_sub_f32_e32        v26, v28, v30
    v_sub_f32_e32        v27, v29, v31
    G11_FWHT_DPP_V24_27  "quad_perm:[1,0,3,2]", 1
    G11_FWHT_DPP_V24_27  "quad_perm:[2,3,0,1]", 2
    G11_FWHT_DPP_V24_27  "row_xmask:4",         4
    G11_FWHT_DPP_V24_27  "row_xmask:8",         8
    ds_bpermute_b32      v28, v42, v24
    ds_bpermute_b32      v29, v42, v25
    ds_bpermute_b32      v30, v42, v26
    ds_bpermute_b32      v31, v42, v27
    s_waitcnt            lgkmcnt(0)
    v_and_b32_e32        v34, 16, v1
    v_cmp_ne_u32_e32     vcc_lo, 0, v34
    v_add_f32_e32        v32, v24, v28
    v_sub_f32_e32        v33, v28, v24
    v_cndmask_b32_e32    v24, v32, v33, vcc_lo
    v_add_f32_e32        v32, v25, v29
    v_sub_f32_e32        v33, v29, v25
    v_cndmask_b32_e32    v25, v32, v33, vcc_lo
    v_add_f32_e32        v32, v26, v30
    v_sub_f32_e32        v33, v30, v26
    v_cndmask_b32_e32    v26, v32, v33, vcc_lo
    v_add_f32_e32        v32, v27, v31
    v_sub_f32_e32        v33, v31, v27
    v_cndmask_b32_e32    v27, v32, v33, vcc_lo

    // Block-128 amax across 4 elements/lane x 32 lanes
    s_mov_b32            s39, 0x7FFFFFFF
    v_and_b32_e32        v35, s39, v24
    v_and_b32_e32        v36, s39, v25
    v_and_b32_e32        v37, s39, v26
    v_and_b32_e32        v38, s39, v27
    v_max_f32_e32        v35, v35, v36
    v_max_f32_e32        v37, v37, v38
    v_max_f32_e32        v35, v35, v37

    v_max_f32_dpp        v35, v35, v35 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp        v35, v35, v35 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp        v35, v35, v35 row_xmask:4         row_mask:0xf bank_mask:0xf
    v_max_f32_dpp        v35, v35, v35 row_xmask:8         row_mask:0xf bank_mask:0xf
    ds_bpermute_b32      v36, v42, v35
    s_waitcnt            lgkmcnt(0)
    v_max_f32_e32        v35, v35, v36

    // x_scale = amax_raw * (STQ_HAD_SCALE / 127.0f)
    s_mov_b32            s39, 0x3A3671D7
    v_mul_f32_e32        v39, s39, v35

    // inv_s = (amax_raw > 0) ? (127.0f / amax_raw) : 0.0f
    v_rcp_f32_e32        v36, v35
    v_mul_f32_e32        v37, v35, v36
    v_sub_f32_e32        v37, 2.0, v37
    v_mul_f32_e32        v36, v36, v37
    s_mov_b32            s40, 0x42FE0000
    v_mul_f32_e32        v36, s40, v36
    v_cmp_lt_f32_e32     vcc_lo, 0, v35
    v_cndmask_b32_e32    v36, 0, v36, vcc_lo

    v_mov_b32_e32        v37, 0x43000000
    v_fma_f32            v24, v24, v36, v37
    v_fma_f32            v25, v25, v36, v37
    v_fma_f32            v26, v26, v36, v37
    v_fma_f32            v27, v27, v36, v37

    v_cvt_pk_u8_f32      v38, v24, 0, 0
    v_cvt_pk_u8_f32      v38, v25, 1, v38
    v_cvt_pk_u8_f32      v38, v26, 2, v38
    v_cvt_pk_u8_f32      v38, v27, 3, v38
    s_mov_b32            s40, 0x80808080
    v_xor_b32_e32        v38, s40, v38

    global_store_b32     v41, v38, s[4:5]

    v_cmp_eq_u32_e32     vcc_lo, 0, v1
    s_and_saveexec_b32   s40, vcc_lo
    s_cbranch_execz      .Lexit
    v_mov_b32_e32        v43, 0
    global_store_b32     v43, v39, s[6:7]

.Lexit:
    s_endpgm
.Lfunc_end0:
.size k_dsv41_had128_q8_batch, .Lfunc_end0 - k_dsv41_had128_q8_batch

.rodata
.p2align 6
.amdhsa_kernel k_dsv41_had128_q8_batch
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 96
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 48
    .amdhsa_next_free_sgpr 48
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
  - .name:           k_dsv41_had128_q8_batch
    .symbol:         k_dsv41_had128_q8_batch.kd
    .kernarg_segment_size: 96
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .wavefront_size: 32
    .sgpr_count:     48
    .vgpr_count:     48
    .max_flat_workgroup_size: 128
...
.end_amdgpu_metadata
