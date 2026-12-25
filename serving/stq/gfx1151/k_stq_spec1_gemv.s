; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_mov_b32 s3, s2
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[12:19], s[0:1], 0x20
  s_load_b128 s[36:39], s[0:1], 0x40
  s_load_b32 s40, s[0:1], 0x50
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s20, s14
  s_mov_b32 s21, s15
  s_mov_b32 s25, s16
  s_mov_b32 s15, s17
  s_mov_b32 s32, s18
  s_mov_b32 s33, s19
  s_mov_b32 s34, s36
  s_mov_b32 s35, s37
  s_mov_b32 s36, s38
  s_mov_b32 s37, s39
  s_mov_b32 s38, s40
  s_lshr_b32 s40, s20, 7
  s_mov_b32 s39, 0
  s_mov_b32 s2, s3
.LK_000060:
  s_cmp_lt_u32 s2, s40
  s_cbranch_scc1 .LK_000074
  s_sub_u32 s2, s2, s40
  s_add_u32 s39, s39, 1
  s_branch .LK_000060
.LK_000074:
  s_lshr_b32 s40, s21, 7
  s_mov_b32 s17, 0
.LK_00007c:
  s_cmp_lt_u32 s40, s37
  s_cbranch_scc1 .LK_000090
  s_sub_u32 s40, s40, s37
  s_add_u32 s17, s17, 1
  s_branch .LK_00007c
.LK_000090:
  s_mul_i32 s41, s39, s17
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s16, v2
  s_lshr_b32 s42, s32, 1
  s_sub_u32 s43, s42, 1
  s_lshr_b32 s44, s32, 4
  s_sub_u32 s44, s42, s44
  s_lshr_b32 s45, s32, 3
  s_sub_u32 s45, s42, s45
  s_mul_i32 s46, s32, 3
  s_lshr_b32 s46, s46, 4
  s_sub_u32 s46, s42, s46
  s_lshr_b32 s47, s32, 2
  s_sub_u32 s47, s42, s47
  s_mul_i32 s48, s32, 5
  s_lshr_b32 s48, s48, 4
  s_sub_u32 s48, s42, s48
  s_mul_i32 s49, s32, 3
  s_lshr_b32 s49, s49, 3
  s_sub_u32 s49, s42, s49
  s_mul_i32 s50, s32, 7
  s_lshr_b32 s50, s50, 4
  s_sub_u32 s50, s42, s50
  s_lshl_b32 s51, s2, 3
  s_add_u32 s51, s51, s16
  s_lshl_b32 s52, s32, 1
  s_lshl_b32 s53, s41, 3
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc0 .LK_00011c
  s_lshr_b32 s54, s20, 4
  s_mul_i32 s22, s54, s52
  s_mul_i32 s54, s53, s54
  s_add_u32 s54, s54, s51
  s_branch .LK_00013c
.LK_00011c:
  s_lshl_b32 s22, s52, 1
  s_lshr_b32 s54, s51, 1
  s_lshr_b32 s55, s21, 4
  s_mul_i32 s54, s54, s55
  s_add_u32 s54, s54, s53
  s_lshl_b32 s54, s54, 1
  s_and_b32 s55, s51, 1
  s_or_b32 s54, s54, s55
.LK_00013c:
  s_mul_hi_u32 s55, s54, s52
  s_mul_i32 s54, s54, s52
  s_add_u32 s6, s6, s54
  s_addc_u32 s7, s7, s55
  s_lshl_b32 s54, s21, 2
  s_mul_i32 s54, s16, s54
  s_lshl_b32 s55, s41, 9
  s_add_u32 s54, s54, s55
  s_add_u32 s8, s8, s54
  s_addc_u32 s9, s9, 0
  s_lshl_b32 s54, s41, 8
  s_add_u32 s10, s10, s54
  s_addc_u32 s11, s11, 0
  v_min_u32_e32 v2, s43, v1
  v_lshlrev_b32_e32 v2, 2, v2
  v_add_nc_u32_e32 v3, 32, v1
  v_min_u32_e32 v3, s43, v3
  v_lshlrev_b32_e32 v3, 2, v3
  v_mov_b32_e32 v28, s43
  v_add_nc_u32_e32 v29, 1, v1
  v_mul_lo_u32 v29, v29, s42
  v_sub_nc_u32_e32 v53, 0, v29
  v_and_b32_e32 v53, 31, v53
  v_add_nc_u32_e32 v4, -1, v29
  v_lshrrev_b32_e32 v4, 5, v4
  v_add_nc_u32_e32 v50, -1, v4
  v_cmp_eq_u32_e32 vcc_lo, 0, v4
  v_cndmask_b32_e32 v50, v50, v28, vcc_lo
  v_add_nc_u32_e32 v51, -1, v50
  v_cmp_eq_u32_e32 vcc_lo, 0, v50
  v_cndmask_b32_e32 v51, v51, v28, vcc_lo
  v_add_nc_u32_e32 v52, -1, v51
  v_cmp_eq_u32_e32 vcc_lo, 0, v51
  v_cndmask_b32_e32 v52, v52, v28, vcc_lo
  s_cmp_lt_u32 32, s42
  s_cbranch_scc1 .LK_0001dc
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshlrev_b32_e32 v50, 2, v50
  v_lshlrev_b32_e32 v51, 2, v51
.LK_0001dc:
  v_and_b32_e32 v5, 3, v1
  v_lshlrev_b32_e32 v5, 2, v5
  v_lshlrev_b32_e32 v6, 3, v1
  s_lshl_b32 s54, s16, 8
  v_add_nc_u32_e32 v7, s54, v6
  v_lshlrev_b32_e32 v40, 4, v1
  v_xor_b32_e32 v42, 16, v1
  v_lshlrev_b32_e32 v42, 2, v42
  v_mov_b32_e32 v48, 0x5040100
  v_mov_b32_e32 v49, 0x7060302
  s_mov_b32 s23, 0x3db504f3
  s_mov_b32 s24, 0x43b504f3
  s_mov_b32 s28, 0x100
  s_mov_b32 s29, 0x200
  v_mov_b32_e32 v8, 0
  v_mov_b32_e32 v9, 0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v12, 0
  v_mov_b32_e32 v13, 0
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v15, 0
  v_mov_b32_e32 v16, 0
  v_mov_b32_e32 v17, 0
  v_mov_b32_e32 v18, 0
  v_mov_b32_e32 v19, 0
  v_mov_b32_e32 v20, 0
  v_mov_b32_e32 v21, 0
  v_mov_b32_e32 v22, 0
  v_mov_b32_e32 v23, 0
  s_mov_b32 s26, 0
  s_mov_b32 s54, 0x60
  s_cmp_eq_u32 s32, s54
  s_cbranch_scc1 .LK_000998
.LK_000280:
  s_cmp_lt_u32 s16, s15
  s_cbranch_scc0 .LK_0004c8
  global_load_b128 v[24:27], v40, s[8:9]
  global_load_b64 v[28:29], v6, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v30, 16, v28
  v_lshrrev_b32_e32 v31, 16, v29
  v_cvt_f32_f16_e32 v28, v28.l
  v_cvt_f32_f16_e32 v30, v30.l
  v_cvt_f32_f16_e32 v29, v29.l
  v_cvt_f32_f16_e32 v31, v31.l
  v_mul_f32_e32 v24, v28, v24
  v_mul_f32_e32 v25, v30, v25
  v_mul_f32_e32 v26, v29, v26
  v_mul_f32_e32 v27, v31, v27
  v_add_f32_e32 v28, v24, v25
  v_sub_f32_e32 v29, v24, v25
  v_add_f32_e32 v30, v26, v27
  v_sub_f32_e32 v31, v26, v27
  v_add_f32_e32 v24, v28, v30
  v_add_f32_e32 v25, v29, v31
  v_sub_f32_e32 v26, v28, v30
  v_sub_f32_e32 v27, v29, v31
  v_mov_b32_dpp v28, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 1, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mov_b32_dpp v28, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 2, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mov_b32_dpp v28, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 4, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mov_b32_dpp v28, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 8, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  ds_bpermute_b32 v28, v42, v24
  ds_bpermute_b32 v29, v42, v25
  ds_bpermute_b32 v30, v42, v26
  ds_bpermute_b32 v31, v42, v27
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32 v34, 16, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mul_f32_e32 v24, s23, v24
  v_mul_f32_e32 v25, s23, v25
  v_mul_f32_e32 v26, s23, v26
  v_mul_f32_e32 v27, s23, v27
  v_cvt_pk_rtz_f16_f32_e32 v28, v24, v25
  v_cvt_pk_rtz_f16_f32_e32 v29, v26, v27
  ds_store_b64 v7, v[28:29]
.LK_0004c8:
  global_load_b32 v46, v2, s[6:7]
  s_cmp_lt_u32 32, s42
  s_cbranch_scc0 .LK_0004e8
  global_load_b32 v47, v3, s[6:7]
.LK_0004e8:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_add_u32 s8, s8, s29
  s_addc_u32 s9, s9, 0
  s_add_u32 s10, s10, s28
  s_addc_u32 s11, s11, 0
  s_mov_b32 s27, 0
  v_mov_b32_e32 v41, v5
.LK_00050c:
  s_waitcnt vmcnt(0)
  s_cmp_lt_u32 32, s42
  s_cbranch_scc1 .LK_00053c
  ds_bpermute_b32 v57, v4, v46
  ds_bpermute_b32 v58, v50, v46
  ds_bpermute_b32 v59, v51, v46
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v60, 0
  s_branch .LK_0005cc
.LK_00053c:
  v_and_b32_e32 v33, 31, v4
  v_lshlrev_b32_e32 v33, 2, v33
  ds_bpermute_b32 v34, v33, v46
  ds_bpermute_b32 v35, v33, v47
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32_e32 vcc_lo, 32, v4
  v_cndmask_b32_e32 v57, v34, v35, vcc_lo
  v_and_b32_e32 v33, 31, v50
  v_lshlrev_b32_e32 v33, 2, v33
  ds_bpermute_b32 v34, v33, v46
  ds_bpermute_b32 v35, v33, v47
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32_e32 vcc_lo, 32, v50
  v_cndmask_b32_e32 v58, v34, v35, vcc_lo
  v_and_b32_e32 v33, 31, v51
  v_lshlrev_b32_e32 v33, 2, v33
  ds_bpermute_b32 v34, v33, v46
  ds_bpermute_b32 v35, v33, v47
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32_e32 vcc_lo, 32, v51
  v_cndmask_b32_e32 v59, v34, v35, vcc_lo
  v_and_b32_e32 v33, 31, v52
  v_lshlrev_b32_e32 v33, 2, v33
  ds_bpermute_b32 v34, v33, v46
  ds_bpermute_b32 v35, v33, v47
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32_e32 vcc_lo, 32, v52
  v_cndmask_b32_e32 v60, v34, v35, vcc_lo
.LK_0005cc:
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_add_u32 s27, s27, 1
  s_cmp_lt_u32 s27, 8
  s_cbranch_scc0 .LK_000600
  global_load_b32 v46, v2, s[6:7]
  s_cmp_lt_u32 32, s42
  s_cbranch_scc0 .LK_000600
  global_load_b32 v47, v3, s[6:7]
.LK_000600:
  v_alignbit_b32 v54, v58, v57, v53.l
  v_alignbit_b32 v55, v59, v58, v53.l
  v_alignbit_b32 v56, v60, v59, v53.l
  s_cmp_lt_u32 s44, 32
  s_cbranch_scc0 .LK_00062c
  v_alignbit_b32 v36, v55, v54, s44
  s_branch .LK_000638
.LK_00062c:
  s_sub_u32 s55, s44, 32
  v_alignbit_b32 v36, v56, v55, s55
.LK_000638:
  s_cmp_lt_u32 s45, 32
  s_cbranch_scc0 .LK_00064c
  v_alignbit_b32 v37, v55, v54, s45
  s_branch .LK_000658
.LK_00064c:
  s_sub_u32 s55, s45, 32
  v_alignbit_b32 v37, v56, v55, s55
.LK_000658:
  v_and_b32_e32 v28, s35, v36
  v_and_b32_e32 v29, s35, v37
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_and_b32_e32 v30, s34, v28
  v_and_b32_e32 v31, s34, v29
  v_perm_b32 v28, v31, v30, v48
  v_perm_b32 v29, v31, v30, v49
  v_pk_add_f16 v24, v28, v29
  s_cmp_lt_u32 s46, 32
  s_cbranch_scc0 .LK_0006a4
  v_alignbit_b32 v36, v55, v54, s46
  s_branch .LK_0006b0
.LK_0006a4:
  s_sub_u32 s55, s46, 32
  v_alignbit_b32 v36, v56, v55, s55
.LK_0006b0:
  s_cmp_lt_u32 s47, 32
  s_cbranch_scc0 .LK_0006c4
  v_alignbit_b32 v37, v55, v54, s47
  s_branch .LK_0006d0
.LK_0006c4:
  s_sub_u32 s55, s47, 32
  v_alignbit_b32 v37, v56, v55, s55
.LK_0006d0:
  v_and_b32_e32 v28, s35, v36
  v_and_b32_e32 v29, s35, v37
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_and_b32_e32 v30, s34, v28
  v_and_b32_e32 v31, s34, v29
  v_perm_b32 v28, v31, v30, v48
  v_perm_b32 v29, v31, v30, v49
  v_pk_add_f16 v25, v28, v29
  s_cmp_lt_u32 s48, 32
  s_cbranch_scc0 .LK_00071c
  v_alignbit_b32 v36, v55, v54, s48
  s_branch .LK_000728
.LK_00071c:
  s_sub_u32 s55, s48, 32
  v_alignbit_b32 v36, v56, v55, s55
.LK_000728:
  s_cmp_lt_u32 s49, 32
  s_cbranch_scc0 .LK_00073c
  v_alignbit_b32 v37, v55, v54, s49
  s_branch .LK_000748
.LK_00073c:
  s_sub_u32 s55, s49, 32
  v_alignbit_b32 v37, v56, v55, s55
.LK_000748:
  v_and_b32_e32 v28, s35, v36
  v_and_b32_e32 v29, s35, v37
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_and_b32_e32 v30, s34, v28
  v_and_b32_e32 v31, s34, v29
  v_perm_b32 v28, v31, v30, v48
  v_perm_b32 v29, v31, v30, v49
  v_pk_add_f16 v26, v28, v29
  s_cmp_lt_u32 s50, 32
  s_cbranch_scc0 .LK_000794
  v_alignbit_b32 v36, v55, v54, s50
  s_branch .LK_0007a0
.LK_000794:
  s_sub_u32 s55, s50, 32
  v_alignbit_b32 v36, v56, v55, s55
.LK_0007a0:
  v_and_b32_e32 v28, s35, v36
  v_and_b32_e32 v29, s35, v54
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_and_b32_e32 v30, s34, v28
  v_and_b32_e32 v31, s34, v29
  v_perm_b32 v28, v31, v30, v48
  v_perm_b32 v29, v31, v30, v49
  v_pk_add_f16 v27, v28, v29
  ds_load_b32 v30, v41
  ds_load_b32 v31, v41 offset:16
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v8, v24, v30, v8
  v_dot2_f32_f16 v8, v25, v31, v8
  v_dot2_f32_f16 v16, v26, v30, v16
  v_dot2_f32_f16 v16, v27, v31, v16
  s_cmp_eq_u32 s15, 1
  s_cbranch_scc1 .LK_000974
  ds_load_b32 v32, v41 offset:256
  ds_load_b32 v33, v41 offset:272
  ds_load_b32 v34, v41 offset:512
  ds_load_b32 v35, v41 offset:528
  ds_load_b32 v36, v41 offset:768
  ds_load_b32 v37, v41 offset:784
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v9, v24, v32, v9
  v_dot2_f32_f16 v9, v25, v33, v9
  v_dot2_f32_f16 v17, v26, v32, v17
  v_dot2_f32_f16 v17, v27, v33, v17
  v_dot2_f32_f16 v10, v24, v34, v10
  v_dot2_f32_f16 v10, v25, v35, v10
  v_dot2_f32_f16 v18, v26, v34, v18
  v_dot2_f32_f16 v18, v27, v35, v18
  v_dot2_f32_f16 v11, v24, v36, v11
  v_dot2_f32_f16 v11, v25, v37, v11
  v_dot2_f32_f16 v19, v26, v36, v19
  v_dot2_f32_f16 v19, v27, v37, v19
  s_cmp_lt_u32 4, s15
  s_cbranch_scc0 .LK_000974
  ds_load_b32 v30, v41 offset:1024
  ds_load_b32 v31, v41 offset:1040
  ds_load_b32 v32, v41 offset:1280
  ds_load_b32 v33, v41 offset:1296
  ds_load_b32 v34, v41 offset:1536
  ds_load_b32 v35, v41 offset:1552
  ds_load_b32 v36, v41 offset:1792
  ds_load_b32 v37, v41 offset:1808
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v12, v24, v30, v12
  v_dot2_f32_f16 v12, v25, v31, v12
  v_dot2_f32_f16 v20, v26, v30, v20
  v_dot2_f32_f16 v20, v27, v31, v20
  v_dot2_f32_f16 v13, v24, v32, v13
  v_dot2_f32_f16 v13, v25, v33, v13
  v_dot2_f32_f16 v21, v26, v32, v21
  v_dot2_f32_f16 v21, v27, v33, v21
  v_dot2_f32_f16 v14, v24, v34, v14
  v_dot2_f32_f16 v14, v25, v35, v14
  v_dot2_f32_f16 v22, v26, v34, v22
  v_dot2_f32_f16 v22, v27, v35, v22
  v_dot2_f32_f16 v15, v24, v36, v15
  v_dot2_f32_f16 v15, v25, v37, v15
  v_dot2_f32_f16 v23, v26, v36, v23
  v_dot2_f32_f16 v23, v27, v37, v23
.LK_000974:
  v_add_nc_u32_e32 v41, 32, v41
  s_cmp_lt_u32 s27, 8
  s_cbranch_scc1 .LK_00050c
  s_barrier
  s_add_u32 s26, s26, 1
  s_cmp_lt_u32 s26, s17
  s_cbranch_scc1 .LK_000280
  s_branch .LK_001650
.LK_000998:
  v_lshrrev_b32_e32 v28, 1, v1
  v_mul_u32_u24_e32 v29, 3, v28
  v_add_nc_u32_e32 v29, -1, v29
  v_lshlrev_b32_e32 v29, 2, v29
  v_cmp_eq_u32_e32 vcc_lo, 0, v28
  v_cndmask_b32_e32 v2, v29, v28, vcc_lo
  s_mov_b32 s56, 0xaaaaaaaa
  s_lshl_b32 s59, s17, 3
  global_load_b128 v[56:59], v2, s[6:7]
  s_load_b32 s57, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  global_load_b128 v[60:63], v2, s[6:7]
  s_load_b32 s58, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s59, s59, 2
  s_mov_b32 s60, 0
.LK_0009fc:
  s_cmp_lt_u32 s16, s15
  s_cbranch_scc0 .LK_000c4c
  global_load_b128 v[24:27], v40, s[8:9]
  global_load_b64 v[28:29], v6, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v30, 16, v28
  v_lshrrev_b32_e32 v31, 16, v29
  v_cvt_f32_f16_e32 v28, v28.l
  v_cvt_f32_f16_e32 v30, v30.l
  v_cvt_f32_f16_e32 v29, v29.l
  v_cvt_f32_f16_e32 v31, v31.l
  v_mul_f32_e32 v24, v28, v24
  v_mul_f32_e32 v25, v30, v25
  v_mul_f32_e32 v26, v29, v26
  v_mul_f32_e32 v27, v31, v27
  v_add_f32_e32 v28, v24, v25
  v_sub_f32_e32 v29, v24, v25
  v_add_f32_e32 v30, v26, v27
  v_sub_f32_e32 v31, v26, v27
  v_add_f32_e32 v24, v28, v30
  v_add_f32_e32 v25, v29, v31
  v_sub_f32_e32 v26, v28, v30
  v_sub_f32_e32 v27, v29, v31
  v_mov_b32_dpp v28, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 1, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mov_b32_dpp v28, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 2, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mov_b32_dpp v28, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 4, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mov_b32_dpp v28, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 8, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  ds_bpermute_b32 v28, v42, v24
  ds_bpermute_b32 v29, v42, v25
  ds_bpermute_b32 v30, v42, v26
  ds_bpermute_b32 v31, v42, v27
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32 v34, 16, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mul_f32_e32 v24, s23, v24
  v_mul_f32_e32 v25, s23, v25
  v_mul_f32_e32 v26, s23, v26
  v_mul_f32_e32 v27, s23, v27
  v_cvt_pk_rtz_f16_f32_e32 v28, v24, v25
  v_cvt_pk_rtz_f16_f32_e32 v29, v26, v27
  v_add_nc_u32_e32 v32, s60, v7
  ds_store_b64 v32, v[28:29]
  s_waitcnt lgkmcnt(0)
.LK_000c4c:
  s_barrier
  s_add_u32 s8, s8, s29
  s_addc_u32 s9, s9, 0
  s_add_u32 s10, s10, s28
  s_addc_u32 s11, s11, 0
  v_add_nc_u32_e32 v41, s60, v5
  s_mov_b32 s27, 0
  s_cmp_eq_u32 s15, 1
  s_cbranch_scc0 .LK_001000
.LK_000c74:
  ds_load_b32 v36, v41
  ds_load_b32 v37, v41 offset:16
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .LK_000c94
  s_waitcnt vmcnt(1)
  s_branch .LK_000c98
.LK_000c94:
  s_waitcnt vmcnt(0)
.LK_000c98:
  s_waitcnt lgkmcnt(0)
  s_mov_b32 vcc_lo, -2
  v_cndmask_b32_e32 v58, v57, v58, vcc_lo
  v_cndmask_b32_e32 v57, v56, v57, vcc_lo
  v_cndmask_b32_e32 v56, s57, v56, vcc_lo
  s_mov_b32 vcc_lo, 2
  v_cndmask_b32_e32 v59, v59, v58, vcc_lo
  v_cndmask_b32_e32 v58, v58, v57, vcc_lo
  v_alignbit_b32 v54, v57, v58, 16
  v_alignbit_b32 v55, v56, v57, 16
  s_mov_b32 vcc_lo, s56
  v_cndmask_b32_e32 v54, v54, v59, vcc_lo
  v_cndmask_b32_e32 v55, v55, v58, vcc_lo
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .LK_000ce8
  global_load_b128 v[56:59], v2, s[6:7]
.LK_000ce8:
  v_lshrrev_b32_e32 v28, 10, v55
  v_lshrrev_b32_e32 v29, 4, v55
  v_alignbit_b32 v30, v55, v54, 30
  v_alignbit_b32 v31, v55, v54, 24
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_mul_lo_u32 v30, v30, s33
  v_mul_lo_u32 v31, v31, s33
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_perm_b32 v32, v29, v28, v48
  v_perm_b32 v33, v29, v28, v49
  v_perm_b32 v34, v31, v30, v48
  v_perm_b32 v35, v31, v30, v49
  v_pk_add_f16 v24, v32, v33
  v_pk_add_f16 v25, v34, v35
  v_alignbit_b32 v28, v55, v54, 18
  v_lshrrev_b32_e32 v29, 12, v54
  v_lshrrev_b32_e32 v30, 6, v54
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v54
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_mul_lo_u32 v30, v30, s33
  v_mul_lo_u32 v31, v31, s33
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_perm_b32 v32, v29, v28, v48
  v_perm_b32 v33, v29, v28, v49
  v_perm_b32 v34, v31, v30, v48
  v_perm_b32 v35, v31, v30, v49
  v_pk_add_f16 v26, v32, v33
  v_pk_add_f16 v27, v34, v35
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .LK_000e10
  s_load_b32 s57, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s59, s59, 1
.LK_000e10:
  v_dot2_f32_f16 v8, v24, v36, v8
  v_dot2_f32_f16 v8, v25, v37, v8
  v_dot2_f32_f16 v16, v26, v36, v16
  v_dot2_f32_f16 v16, v27, v37, v16
  ds_load_b32 v36, v41 offset:32
  ds_load_b32 v37, v41 offset:48
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .LK_000e50
  s_waitcnt vmcnt(1)
  s_branch .LK_000e54
.LK_000e50:
  s_waitcnt vmcnt(0)
.LK_000e54:
  s_waitcnt lgkmcnt(0)
  s_mov_b32 vcc_lo, -2
  v_cndmask_b32_e32 v62, v61, v62, vcc_lo
  v_cndmask_b32_e32 v61, v60, v61, vcc_lo
  v_cndmask_b32_e32 v60, s58, v60, vcc_lo
  s_mov_b32 vcc_lo, 2
  v_cndmask_b32_e32 v63, v63, v62, vcc_lo
  v_cndmask_b32_e32 v62, v62, v61, vcc_lo
  v_alignbit_b32 v54, v61, v62, 16
  v_alignbit_b32 v55, v60, v61, 16
  s_mov_b32 vcc_lo, s56
  v_cndmask_b32_e32 v54, v54, v63, vcc_lo
  v_cndmask_b32_e32 v55, v55, v62, vcc_lo
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .LK_000ea4
  global_load_b128 v[60:63], v2, s[6:7]
.LK_000ea4:
  v_lshrrev_b32_e32 v28, 10, v55
  v_lshrrev_b32_e32 v29, 4, v55
  v_alignbit_b32 v30, v55, v54, 30
  v_alignbit_b32 v31, v55, v54, 24
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_mul_lo_u32 v30, v30, s33
  v_mul_lo_u32 v31, v31, s33
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_perm_b32 v32, v29, v28, v48
  v_perm_b32 v33, v29, v28, v49
  v_perm_b32 v34, v31, v30, v48
  v_perm_b32 v35, v31, v30, v49
  v_pk_add_f16 v24, v32, v33
  v_pk_add_f16 v25, v34, v35
  v_alignbit_b32 v28, v55, v54, 18
  v_lshrrev_b32_e32 v29, 12, v54
  v_lshrrev_b32_e32 v30, 6, v54
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v54
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_mul_lo_u32 v30, v30, s33
  v_mul_lo_u32 v31, v31, s33
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_perm_b32 v32, v29, v28, v48
  v_perm_b32 v33, v29, v28, v49
  v_perm_b32 v34, v31, v30, v48
  v_perm_b32 v35, v31, v30, v49
  v_pk_add_f16 v26, v32, v33
  v_pk_add_f16 v27, v34, v35
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .LK_000fcc
  s_load_b32 s58, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s59, s59, 1
.LK_000fcc:
  v_dot2_f32_f16 v8, v24, v36, v8
  v_dot2_f32_f16 v8, v25, v37, v8
  v_dot2_f32_f16 v16, v26, v36, v16
  v_dot2_f32_f16 v16, v27, v37, v16
  v_add_nc_u32_e32 v41, 64, v41
  s_add_u32 s27, s27, 1
  s_cmp_lt_u32 s27, 4
  s_cbranch_scc1 .LK_000c74
  s_branch .LK_001630
.LK_001000:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .LK_001010
  s_waitcnt vmcnt(1)
  s_branch .LK_001014
.LK_001010:
  s_waitcnt vmcnt(0)
.LK_001014:
  s_waitcnt lgkmcnt(0)
  s_mov_b32 vcc_lo, -2
  v_cndmask_b32_e32 v58, v57, v58, vcc_lo
  v_cndmask_b32_e32 v57, v56, v57, vcc_lo
  v_cndmask_b32_e32 v56, s57, v56, vcc_lo
  s_mov_b32 vcc_lo, 2
  v_cndmask_b32_e32 v59, v59, v58, vcc_lo
  v_cndmask_b32_e32 v58, v58, v57, vcc_lo
  v_alignbit_b32 v54, v57, v58, 16
  v_alignbit_b32 v55, v56, v57, 16
  s_mov_b32 vcc_lo, s56
  v_cndmask_b32_e32 v54, v54, v59, vcc_lo
  v_cndmask_b32_e32 v55, v55, v58, vcc_lo
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .LK_001078
  global_load_b128 v[56:59], v2, s[6:7]
  s_load_b32 s57, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s59, s59, 1
.LK_001078:
  v_lshrrev_b32_e32 v28, 10, v55
  v_lshrrev_b32_e32 v29, 4, v55
  v_alignbit_b32 v30, v55, v54, 30
  v_alignbit_b32 v31, v55, v54, 24
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_mul_lo_u32 v30, v30, s33
  v_mul_lo_u32 v31, v31, s33
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_perm_b32 v32, v29, v28, v48
  v_perm_b32 v33, v29, v28, v49
  v_perm_b32 v34, v31, v30, v48
  v_perm_b32 v35, v31, v30, v49
  v_pk_add_f16 v24, v32, v33
  v_pk_add_f16 v25, v34, v35
  v_alignbit_b32 v28, v55, v54, 18
  v_lshrrev_b32_e32 v29, 12, v54
  v_lshrrev_b32_e32 v30, 6, v54
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v54
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_mul_lo_u32 v30, v30, s33
  v_mul_lo_u32 v31, v31, s33
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_perm_b32 v32, v29, v28, v48
  v_perm_b32 v33, v29, v28, v49
  v_perm_b32 v34, v31, v30, v48
  v_perm_b32 v35, v31, v30, v49
  v_pk_add_f16 v26, v32, v33
  v_pk_add_f16 v27, v34, v35
  ds_load_b32 v30, v41
  ds_load_b32 v31, v41 offset:16
  ds_load_b32 v32, v41 offset:256
  ds_load_b32 v33, v41 offset:272
  ds_load_b32 v34, v41 offset:512
  ds_load_b32 v35, v41 offset:528
  ds_load_b32 v36, v41 offset:768
  ds_load_b32 v37, v41 offset:784
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v8, v24, v30, v8
  v_dot2_f32_f16 v8, v25, v31, v8
  v_dot2_f32_f16 v16, v26, v30, v16
  v_dot2_f32_f16 v16, v27, v31, v16
  v_dot2_f32_f16 v9, v24, v32, v9
  v_dot2_f32_f16 v9, v25, v33, v9
  v_dot2_f32_f16 v17, v26, v32, v17
  v_dot2_f32_f16 v17, v27, v33, v17
  v_dot2_f32_f16 v10, v24, v34, v10
  v_dot2_f32_f16 v10, v25, v35, v10
  v_dot2_f32_f16 v18, v26, v34, v18
  v_dot2_f32_f16 v18, v27, v35, v18
  v_dot2_f32_f16 v11, v24, v36, v11
  v_dot2_f32_f16 v11, v25, v37, v11
  v_dot2_f32_f16 v19, v26, v36, v19
  v_dot2_f32_f16 v19, v27, v37, v19
  s_cmp_lt_u32 4, s15
  s_cbranch_scc0 .LK_001310
  ds_load_b32 v30, v41 offset:1024
  ds_load_b32 v31, v41 offset:1040
  ds_load_b32 v32, v41 offset:1280
  ds_load_b32 v33, v41 offset:1296
  ds_load_b32 v34, v41 offset:1536
  ds_load_b32 v35, v41 offset:1552
  ds_load_b32 v36, v41 offset:1792
  ds_load_b32 v37, v41 offset:1808
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v12, v24, v30, v12
  v_dot2_f32_f16 v12, v25, v31, v12
  v_dot2_f32_f16 v20, v26, v30, v20
  v_dot2_f32_f16 v20, v27, v31, v20
  v_dot2_f32_f16 v13, v24, v32, v13
  v_dot2_f32_f16 v13, v25, v33, v13
  v_dot2_f32_f16 v21, v26, v32, v21
  v_dot2_f32_f16 v21, v27, v33, v21
  v_dot2_f32_f16 v14, v24, v34, v14
  v_dot2_f32_f16 v14, v25, v35, v14
  v_dot2_f32_f16 v22, v26, v34, v22
  v_dot2_f32_f16 v22, v27, v35, v22
  v_dot2_f32_f16 v15, v24, v36, v15
  v_dot2_f32_f16 v15, v25, v37, v15
  v_dot2_f32_f16 v23, v26, v36, v23
  v_dot2_f32_f16 v23, v27, v37, v23
.LK_001310:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .LK_001320
  s_waitcnt vmcnt(1)
  s_branch .LK_001324
.LK_001320:
  s_waitcnt vmcnt(0)
.LK_001324:
  s_waitcnt lgkmcnt(0)
  s_mov_b32 vcc_lo, -2
  v_cndmask_b32_e32 v62, v61, v62, vcc_lo
  v_cndmask_b32_e32 v61, v60, v61, vcc_lo
  v_cndmask_b32_e32 v60, s58, v60, vcc_lo
  s_mov_b32 vcc_lo, 2
  v_cndmask_b32_e32 v63, v63, v62, vcc_lo
  v_cndmask_b32_e32 v62, v62, v61, vcc_lo
  v_alignbit_b32 v54, v61, v62, 16
  v_alignbit_b32 v55, v60, v61, 16
  s_mov_b32 vcc_lo, s56
  v_cndmask_b32_e32 v54, v54, v63, vcc_lo
  v_cndmask_b32_e32 v55, v55, v62, vcc_lo
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .LK_001388
  global_load_b128 v[60:63], v2, s[6:7]
  s_load_b32 s58, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s59, s59, 1
.LK_001388:
  v_lshrrev_b32_e32 v28, 10, v55
  v_lshrrev_b32_e32 v29, 4, v55
  v_alignbit_b32 v30, v55, v54, 30
  v_alignbit_b32 v31, v55, v54, 24
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_mul_lo_u32 v30, v30, s33
  v_mul_lo_u32 v31, v31, s33
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_perm_b32 v32, v29, v28, v48
  v_perm_b32 v33, v29, v28, v49
  v_perm_b32 v34, v31, v30, v48
  v_perm_b32 v35, v31, v30, v49
  v_pk_add_f16 v24, v32, v33
  v_pk_add_f16 v25, v34, v35
  v_alignbit_b32 v28, v55, v54, 18
  v_lshrrev_b32_e32 v29, 12, v54
  v_lshrrev_b32_e32 v30, 6, v54
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v54
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_mul_lo_u32 v30, v30, s33
  v_mul_lo_u32 v31, v31, s33
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_perm_b32 v32, v29, v28, v48
  v_perm_b32 v33, v29, v28, v49
  v_perm_b32 v34, v31, v30, v48
  v_perm_b32 v35, v31, v30, v49
  v_pk_add_f16 v26, v32, v33
  v_pk_add_f16 v27, v34, v35
  ds_load_b32 v30, v41 offset:32
  ds_load_b32 v31, v41 offset:48
  ds_load_b32 v32, v41 offset:288
  ds_load_b32 v33, v41 offset:304
  ds_load_b32 v34, v41 offset:544
  ds_load_b32 v35, v41 offset:560
  ds_load_b32 v36, v41 offset:800
  ds_load_b32 v37, v41 offset:816
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v8, v24, v30, v8
  v_dot2_f32_f16 v8, v25, v31, v8
  v_dot2_f32_f16 v16, v26, v30, v16
  v_dot2_f32_f16 v16, v27, v31, v16
  v_dot2_f32_f16 v9, v24, v32, v9
  v_dot2_f32_f16 v9, v25, v33, v9
  v_dot2_f32_f16 v17, v26, v32, v17
  v_dot2_f32_f16 v17, v27, v33, v17
  v_dot2_f32_f16 v10, v24, v34, v10
  v_dot2_f32_f16 v10, v25, v35, v10
  v_dot2_f32_f16 v18, v26, v34, v18
  v_dot2_f32_f16 v18, v27, v35, v18
  v_dot2_f32_f16 v11, v24, v36, v11
  v_dot2_f32_f16 v11, v25, v37, v11
  v_dot2_f32_f16 v19, v26, v36, v19
  v_dot2_f32_f16 v19, v27, v37, v19
  s_cmp_lt_u32 4, s15
  s_cbranch_scc0 .LK_001620
  ds_load_b32 v30, v41 offset:1056
  ds_load_b32 v31, v41 offset:1072
  ds_load_b32 v32, v41 offset:1312
  ds_load_b32 v33, v41 offset:1328
  ds_load_b32 v34, v41 offset:1568
  ds_load_b32 v35, v41 offset:1584
  ds_load_b32 v36, v41 offset:1824
  ds_load_b32 v37, v41 offset:1840
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v12, v24, v30, v12
  v_dot2_f32_f16 v12, v25, v31, v12
  v_dot2_f32_f16 v20, v26, v30, v20
  v_dot2_f32_f16 v20, v27, v31, v20
  v_dot2_f32_f16 v13, v24, v32, v13
  v_dot2_f32_f16 v13, v25, v33, v13
  v_dot2_f32_f16 v21, v26, v32, v21
  v_dot2_f32_f16 v21, v27, v33, v21
  v_dot2_f32_f16 v14, v24, v34, v14
  v_dot2_f32_f16 v14, v25, v35, v14
  v_dot2_f32_f16 v22, v26, v34, v22
  v_dot2_f32_f16 v22, v27, v35, v22
  v_dot2_f32_f16 v15, v24, v36, v15
  v_dot2_f32_f16 v15, v25, v37, v15
  v_dot2_f32_f16 v23, v26, v36, v23
  v_dot2_f32_f16 v23, v27, v37, v23
.LK_001620:
  v_add_nc_u32_e32 v41, 64, v41
  s_add_u32 s27, s27, 1
  s_cmp_lt_u32 s27, 4
  s_cbranch_scc1 .LK_001000
.LK_001630:
  s_mov_b32 s54, 0x800
  s_xor_b32 s60, s60, s54
  s_add_u32 s26, s26, 1
  s_cmp_lt_u32 s26, s17
  s_cbranch_scc1 .LK_0009fc
  s_barrier
.LK_001650:
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v11, v11, v11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v19, v19, v19 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v11, v11, v11 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v19, v19, v19 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v20, v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v20, v20, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v13, v13, v13 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v21, v21, v21 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v13, v13, v13 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v21, v21, v21 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v22, v22, v22 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v22, v22, v22 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v15, v15, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v23, v23, v23 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v15, v15, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v23, v23, v23 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v28, 3, v1
  v_cmp_eq_u32_e32 vcc_lo, 0, v28
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .LK_0017f0
  v_lshrrev_b32_e32 v29, 2, v1
  s_lshl_b32 s55, s16, 4
  v_add_nc_u32_e32 v29, s55, v29
  v_lshlrev_b32_e32 v29, 2, v29
  ds_store_b32 v29, v8
  ds_store_b32 v29, v16 offset:32
  ds_store_b32 v29, v9 offset:512
  ds_store_b32 v29, v17 offset:544
  ds_store_b32 v29, v10 offset:1024
  ds_store_b32 v29, v18 offset:1056
  ds_store_b32 v29, v11 offset:1536
  ds_store_b32 v29, v19 offset:1568
  ds_store_b32 v29, v12 offset:2048
  ds_store_b32 v29, v20 offset:2080
  ds_store_b32 v29, v13 offset:2560
  ds_store_b32 v29, v21 offset:2592
  ds_store_b32 v29, v14 offset:3072
  ds_store_b32 v29, v22 offset:3104
  ds_store_b32 v29, v15 offset:3584
  ds_store_b32 v29, v23 offset:3616
.LK_0017f0:
  s_mov_b32 exec_lo, s54
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_lt_u32 s16, s15
  s_cbranch_scc0 .LK_001a8c
  s_lshl_b32 s54, s16, 9
  v_add_nc_u32_e32 v29, s54, v40
  ds_load_b32 v24, v29
  ds_load_b32 v25, v29 offset:4
  ds_load_b32 v26, v29 offset:8
  ds_load_b32 v27, v29 offset:12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v28, v24, v25
  v_sub_f32_e32 v29, v24, v25
  v_add_f32_e32 v30, v26, v27
  v_sub_f32_e32 v31, v26, v27
  v_add_f32_e32 v24, v28, v30
  v_add_f32_e32 v25, v29, v31
  v_sub_f32_e32 v26, v28, v30
  v_sub_f32_e32 v27, v29, v31
  v_mov_b32_dpp v28, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 1, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mov_b32_dpp v28, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 2, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mov_b32_dpp v28, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 4, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mov_b32_dpp v28, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 8, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  ds_bpermute_b32 v28, v42, v24
  ds_bpermute_b32 v29, v42, v25
  ds_bpermute_b32 v30, v42, v26
  ds_bpermute_b32 v31, v42, v27
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32 v34, 16, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  s_lshl_b32 s54, s2, 8
  s_add_u32 s12, s12, s54
  s_addc_u32 s13, s13, 0
  global_load_b64 v[28:29], v6, s[12:13]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v30, 16, v28
  v_lshrrev_b32_e32 v31, 16, v29
  v_cvt_f32_f16_e32 v28, v28.l
  v_cvt_f32_f16_e32 v30, v30.l
  v_cvt_f32_f16_e32 v29, v29.l
  v_cvt_f32_f16_e32 v31, v31.l
  v_mul_f32_e32 v24, s24, v24
  v_mul_f32_e32 v25, s24, v25
  v_mul_f32_e32 v26, s24, v26
  v_mul_f32_e32 v27, s24, v27
  v_mul_f32_e32 v24, v28, v24
  v_mul_f32_e32 v25, v30, v25
  v_mul_f32_e32 v26, v29, v26
  v_mul_f32_e32 v27, v31, v27
  s_mul_i32 s54, s16, s25
  s_lshl_b32 s55, s2, 9
  s_add_u32 s54, s54, s55
  s_mul_i32 s55, s39, s38
  s_add_u32 s54, s54, s55
  s_add_u32 s4, s4, s54
  s_addc_u32 s5, s5, 0
  global_store_b128 v40, v[24:27], s[4:5]
.LK_001a8c:
  s_endpgm
