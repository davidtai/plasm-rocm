; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_mov_b32 s3, s2
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[12:19], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s20, s12
  s_mov_b32 s21, s13
  s_mov_b32 s33, s14
  s_mov_b32 s34, s15
  s_mov_b32 s35, s16
  s_mov_b32 s37, s17
  s_lshr_b32 s25, s21, 7
  s_mov_b32 s2, 0
  s_mov_b32 s26, s3
.LK_00003c:
  s_cmp_lt_u32 s26, s25
  s_cbranch_scc1 .LK_000050
  s_sub_u32 s26, s26, s25
  s_add_u32 s2, s2, 1
  s_branch .LK_00003c
.LK_000050:
  s_mov_b32 s28, 0x1100
  s_mul_hi_u32 s29, s3, s28
  s_mul_i32 s28, s3, s28
  s_add_u32 s4, s4, s28
  s_addc_u32 s5, s5, s29
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s16, v2
  s_lshl_b32 s51, s2, 3
  s_add_u32 s51, s51, s16
  s_mov_b32 s52, 0xc0
  s_lshl_b32 s53, s26, 3
  s_cmp_eq_u32 s37, 0
  s_cbranch_scc0 .LK_0000a4
  s_lshr_b32 s54, s20, 4
  s_mul_i32 s22, s54, s52
  s_mul_i32 s54, s53, s54
  s_add_u32 s54, s54, s51
  s_branch .LK_0000c8
.LK_0000a4:
  s_mov_b32 s22, 0x180
  s_lshr_b32 s54, s51, 1
  s_lshr_b32 s55, s21, 4
  s_mul_i32 s54, s54, s55
  s_add_u32 s54, s54, s53
  s_lshl_b32 s54, s54, 1
  s_and_b32 s55, s51, 1
  s_or_b32 s54, s54, s55
.LK_0000c8:
  s_mul_hi_u32 s55, s54, s52
  s_mul_i32 s54, s54, s52
  s_add_u32 s6, s6, s54
  s_addc_u32 s7, s7, s55
  v_lshrrev_b32_e32 v28, 1, v1
  v_mul_u32_u24_e32 v29, 3, v28
  v_add_nc_u32_e32 v29, -1, v29
  v_lshlrev_b32_e32 v29, 2, v29
  v_cmp_eq_u32_e32 vcc_lo, 0, v28
  v_cndmask_b32_e32 v2, v29, v28, vcc_lo
  s_mov_b32 s18, 0xaaaaaaaa
  s_mov_b32 s36, 0x6c006c00
  s_mov_b32 s60, 0x5040100
  s_mov_b32 s61, 0x7060302
  s_mov_b32 s23, 0x3db504f3
  v_xor_b32_e32 v7, 16, v1
  v_lshlrev_b32_e32 v7, 2, v7
  v_and_b32_e32 v28, 3, v1
  v_lshlrev_b32_e32 v28, 9, v28
  v_lshrrev_b32_e32 v29, 2, v1
  s_lshl_b32 s28, s16, 4
  v_add_nc_u32_e32 v29, s28, v29
  v_lshlrev_b32_e32 v29, 1, v29
  v_add_nc_u32_e32 v3, v28, v29
  s_mov_b32 s27, 0
.LK_000140:
  global_load_b128 v[36:39], v2, s[6:7]
  s_load_b32 s19, s[6:7], 0xbc
  s_waitcnt vmcnt(0)
  s_waitcnt lgkmcnt(0)
  s_mov_b32 vcc_lo, -2
  v_cndmask_b32_e32 v38, v37, v38, vcc_lo
  v_cndmask_b32_e32 v37, v36, v37, vcc_lo
  v_cndmask_b32_e32 v36, s19, v36, vcc_lo
  s_mov_b32 vcc_lo, 2
  v_cndmask_b32_e32 v39, v39, v38, vcc_lo
  v_cndmask_b32_e32 v38, v38, v37, vcc_lo
  v_alignbit_b32 v46, v37, v38, 16
  v_alignbit_b32 v47, v36, v37, 16
  s_mov_b32 vcc_lo, s18
  v_cndmask_b32_e32 v46, v46, v39, vcc_lo
  v_cndmask_b32_e32 v47, v47, v38, vcc_lo
  v_lshrrev_b32_e32 v28, 10, v47
  v_lshrrev_b32_e32 v29, 4, v47
  v_alignbit_b32 v30, v47, v46, 30
  v_alignbit_b32 v31, v47, v46, 24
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
  v_perm_b32 v32, v29, v28, s60
  v_perm_b32 v33, v29, v28, s61
  v_perm_b32 v34, v31, v30, s60
  v_perm_b32 v35, v31, v30, s61
  v_pk_add_f16 v24, v32, v33
  v_pk_add_f16 v25, v34, v35
  v_alignbit_b32 v28, v47, v46, 18
  v_lshrrev_b32_e32 v29, 12, v46
  v_lshrrev_b32_e32 v30, 6, v46
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v46
  v_mul_lo_u32 v28, v28, s33
  v_mul_lo_u32 v29, v29, s33
  v_mul_lo_u32 v30, v30, s33
  v_mul_lo_u32 v31, v31, s33
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_perm_b32 v32, v29, v28, s60
  v_perm_b32 v33, v29, v28, s61
  v_perm_b32 v34, v31, v30, s60
  v_perm_b32 v35, v31, v30, s61
  v_pk_add_f16 v26, v32, v33
  v_pk_add_f16 v27, v34, v35
  v_pk_mul_f16 v24, v24, s36
  v_pk_mul_f16 v25, v25, s36
  v_pk_mul_f16 v26, v26, s36
  v_pk_mul_f16 v27, v27, s36
  v_lshrrev_b32_e32 v28, 16, v24
  v_lshrrev_b32_e32 v29, 16, v25
  v_lshrrev_b32_e32 v30, 16, v26
  v_lshrrev_b32_e32 v31, 16, v27
  ds_store_b16 v3, v24
  ds_store_b16 v3, v28 offset:256
  ds_store_b16 v3, v25 offset:2048
  ds_store_b16 v3, v29 offset:2304
  ds_store_b16 v3, v26 offset:16
  ds_store_b16 v3, v30 offset:272
  ds_store_b16 v3, v27 offset:2064
  ds_store_b16 v3, v31 offset:2320
  v_mov_b32_e32 v32, 0x1000
  v_add_nc_u32_e32 v3, v3, v32
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_add_u32 s27, s27, 1
  s_cmp_lt_u32 s27, 8
  s_cbranch_scc1 .LK_000140
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_lshlrev_b32_e32 v4, 3, v1
  s_lshl_b32 s28, s26, 8
  s_add_u32 s8, s8, s28
  s_addc_u32 s9, s9, 0
  global_load_b64 v[28:29], v4, s[8:9]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v30, 16, v28
  v_lshrrev_b32_e32 v31, 16, v29
  v_cvt_f32_f16_e32 v8, v28.l
  v_cvt_f32_f16_e32 v9, v30.l
  v_cvt_f32_f16_e32 v10, v29.l
  v_cvt_f32_f16_e32 v11, v31.l
  v_mul_f32_e32 v8, s23, v8
  v_mul_f32_e32 v9, s23, v9
  v_mul_f32_e32 v10, s23, v10
  v_mul_f32_e32 v11, s23, v11
  v_lshlrev_b32_e32 v3, 10, v1
  s_lshl_b32 s28, s16, 1
  v_add_nc_u32_e32 v3, s28, v3
  s_mov_b32 s27, 0
.LK_000390:
  ds_load_u16 v24, v3
  ds_load_u16 v25, v3 offset:256
  ds_load_u16 v26, v3 offset:512
  ds_load_u16 v27, v3 offset:768
  s_waitcnt lgkmcnt(0)
  v_cvt_f32_f16_e32 v24, v24.l
  v_cvt_f32_f16_e32 v25, v25.l
  v_cvt_f32_f16_e32 v26, v26.l
  v_cvt_f32_f16_e32 v27, v27.l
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
  ds_bpermute_b32 v28, v7, v24
  ds_bpermute_b32 v29, v7, v25
  ds_bpermute_b32 v30, v7, v26
  ds_bpermute_b32 v31, v7, v27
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
  v_mul_f32_e32 v24, v8, v24
  v_mul_f32_e32 v25, v9, v25
  v_mul_f32_e32 v26, v10, v26
  v_mul_f32_e32 v27, v11, v27
  v_cvt_f16_f32_e32 v24.l, v24
  v_cvt_f16_f32_e32 v25.l, v25
  v_cvt_f16_f32_e32 v26.l, v26
  v_cvt_f16_f32_e32 v27.l, v27
  ds_store_b16 v3, v24
  ds_store_b16 v3, v25 offset:256
  ds_store_b16 v3, v26 offset:512
  ds_store_b16 v3, v27 offset:768
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v3, 16, v3
  s_add_u32 s27, s27, 1
  s_cmp_lt_u32 s27, 16
  s_cbranch_scc1 .LK_000390
  s_barrier
  s_lshl_b32 s28, s2, 8
  s_add_u32 s10, s10, s28
  s_addc_u32 s11, s11, 0
  global_load_b64 v[28:29], v4, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v30, 16, v28
  v_lshrrev_b32_e32 v31, 16, v29
  v_cvt_f32_f16_e32 v8, v28.l
  v_cvt_f32_f16_e32 v9, v30.l
  v_cvt_f32_f16_e32 v10, v29.l
  v_cvt_f32_f16_e32 v11, v31.l
  v_mul_f32_e32 v8, s23, v8
  v_mul_f32_e32 v9, s23, v9
  v_mul_f32_e32 v10, s23, v10
  v_mul_f32_e32 v11, s23, v11
  s_lshl_b32 s28, s16, 8
  v_add_nc_u32_e32 v3, s28, v4
  s_mov_b32 s27, 0
.LK_00064c:
  ds_load_b64 v[28:29], v3
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v30, 16, v28
  v_lshrrev_b32_e32 v31, 16, v29
  v_cvt_f32_f16_e32 v24, v28.l
  v_cvt_f32_f16_e32 v25, v30.l
  v_cvt_f32_f16_e32 v26, v29.l
  v_cvt_f32_f16_e32 v27, v31.l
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
  ds_bpermute_b32 v28, v7, v24
  ds_bpermute_b32 v29, v7, v25
  ds_bpermute_b32 v30, v7, v26
  ds_bpermute_b32 v31, v7, v27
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
  v_mul_f32_e32 v24, v8, v24
  v_mul_f32_e32 v25, v9, v25
  v_mul_f32_e32 v26, v10, v26
  v_mul_f32_e32 v27, v11, v27
  v_cvt_pk_rtz_f16_f32_e32 v28, v24, v25
  v_cvt_pk_rtz_f16_f32_e32 v29, v26, v27
  ds_store_b64 v3, v[28:29]
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v32, 0x800
  v_add_nc_u32_e32 v3, v3, v32
  s_add_u32 s27, s27, 1
  s_cmp_lt_u32 s27, 16
  s_cbranch_scc1 .LK_00064c
  s_barrier
  v_lshlrev_b32_e32 v3, 10, v1
  s_lshl_b32 s28, s16, 1
  v_add_nc_u32_e32 v3, s28, v3
  v_and_b32_e32 v5, 3, v1
  v_lshlrev_b32_e32 v5, 1, v5
  v_lshrrev_b32_e32 v28, 2, v1
  v_and_b32_e32 v29, 3, v28
  v_lshlrev_b32_e32 v29, 2, v29
  v_mov_b32_e32 v30, 0x100
  v_mov_b32_e32 v31, 0x900
  v_cmp_le_u32_e32 vcc_lo, 4, v28
  v_cndmask_b32_e32 v30, v30, v31, vcc_lo
  v_add_nc_u32_e32 v6, v30, v29
  s_mov_b32 s40, 0x3c000000
  s_mov_b32 s41, 0x2edbe6ff
  s_mov_b32 s42, 0x80000000
  s_mov_b32 s43, 0xbfc00000
  s_mov_b32 s27, 0
  s_mov_b32 s44, s16
.LK_0008f4:
  ds_load_u16 v24, v3
  ds_load_u16 v25, v3 offset:256
  ds_load_u16 v26, v3 offset:512
  ds_load_u16 v27, v3 offset:768
  s_waitcnt lgkmcnt(0)
  v_cvt_f32_f16_e32 v24, v24.l
  v_cvt_f32_f16_e32 v25, v25.l
  v_cvt_f32_f16_e32 v26, v26.l
  v_cvt_f32_f16_e32 v27, v27.l
  v_mul_f32_e32 v28, v24, v24
  v_fmac_f32_e32 v28, v25, v25
  v_fmac_f32_e32 v28, v26, v26
  v_fmac_f32_e32 v28, v27, v27
  v_add_f32_dpp v28, v28, v28 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v28, v28, v28 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v28, v28, v28 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v28, v28, v28 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v29, 64
  ds_bpermute_b32 v29, v29, v28
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v28, v28, v29
  v_mul_f32_e32 v28, s40, v28
  v_max_f32_e32 v28, s41, v28
  v_rsq_f32_e32 v29, v28
  v_mul_f32_e32 v28, v28, v29
  v_readfirstlane_b32 s46, v28
  s_xor_b32 s47, s46, s42
  v_mov_b32_e32 v20, 0
  v_cmp_lt_f32_e32 vcc_lo, s47, v24
  v_add_nc_u32_e32 v35, 1, v20
  v_cndmask_b32_e32 v20, v20, v35, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v24
  v_add_nc_u32_e32 v35, 1, v20
  v_cndmask_b32_e32 v20, v20, v35, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, s46, v24
  v_add_nc_u32_e32 v35, 1, v20
  v_cndmask_b32_e32 v20, v20, v35, vcc_lo
  v_mov_b32_e32 v21, 0
  v_cmp_lt_f32_e32 vcc_lo, s47, v25
  v_add_nc_u32_e32 v35, 1, v21
  v_cndmask_b32_e32 v21, v21, v35, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v25
  v_add_nc_u32_e32 v35, 1, v21
  v_cndmask_b32_e32 v21, v21, v35, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, s46, v25
  v_add_nc_u32_e32 v35, 1, v21
  v_cndmask_b32_e32 v21, v21, v35, vcc_lo
  v_mov_b32_e32 v22, 0
  v_cmp_lt_f32_e32 vcc_lo, s47, v26
  v_add_nc_u32_e32 v35, 1, v22
  v_cndmask_b32_e32 v22, v22, v35, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v26
  v_add_nc_u32_e32 v35, 1, v22
  v_cndmask_b32_e32 v22, v22, v35, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, s46, v26
  v_add_nc_u32_e32 v35, 1, v22
  v_cndmask_b32_e32 v22, v22, v35, vcc_lo
  v_mov_b32_e32 v23, 0
  v_cmp_lt_f32_e32 vcc_lo, s47, v27
  v_add_nc_u32_e32 v35, 1, v23
  v_cndmask_b32_e32 v23, v23, v35, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v27
  v_add_nc_u32_e32 v35, 1, v23
  v_cndmask_b32_e32 v23, v23, v35, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, s46, v27
  v_add_nc_u32_e32 v35, 1, v23
  v_cndmask_b32_e32 v23, v23, v35, vcc_lo
  v_cvt_f32_u32_e32 v28, v20
  v_cvt_f32_u32_e32 v29, v21
  v_cvt_f32_u32_e32 v30, v22
  v_cvt_f32_u32_e32 v31, v23
  v_add_f32_e32 v28, s43, v28
  v_add_f32_e32 v29, s43, v29
  v_add_f32_e32 v30, s43, v30
  v_add_f32_e32 v31, s43, v31
  v_mul_f32_e32 v32, v24, v28
  v_fmac_f32_e32 v32, v25, v29
  v_fmac_f32_e32 v32, v26, v30
  v_fmac_f32_e32 v32, v27, v31
  v_mul_f32_e32 v33, v28, v28
  v_fmac_f32_e32 v33, v29, v29
  v_fmac_f32_e32 v33, v30, v30
  v_fmac_f32_e32 v33, v31, v31
  v_add_f32_dpp v32, v32, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v32, v32, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v34, 64
  ds_bpermute_b32 v34, v34, v32
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v32, v32, v34
  v_add_f32_dpp v33, v33, v33 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v33, v33, v33 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v33, v33, v33 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v34, 64
  ds_bpermute_b32 v34, v34, v33
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v33, v33, v34
  v_max_f32_e32 v33, s41, v33
  v_rcp_f32_e32 v33, v33
  v_mul_f32_e32 v32, v32, v33
  v_cvt_f16_f32_e32 v32.l, v32
  v_lshlrev_b32_e32 v21, 8, v21
  v_lshlrev_b32_e32 v22, 16, v22
  v_lshlrev_b32_e32 v23, 24, v23
  v_or_b32_e32 v20, v20, v21
  v_or_b32_e32 v22, v22, v23
  v_or_b32_e32 v20, v20, v22
  v_lshlrev_b32_e32 v20, v5, v20
  v_mov_b32_dpp v21, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_or_b32_e32 v20, v20, v21
  v_mov_b32_dpp v21, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_or_b32_e32 v20, v20, v21
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s48, vcc_lo
  s_lshl_b32 s49, s44, 1
  v_mov_b32_e32 v34, s49
  global_store_b16 v34, v32, s[4:5]
  s_mov_b32 exec_lo, s48
  v_and_b32_e32 v34, 3, v1
  v_cmp_eq_u32_e32 vcc_lo, 0, v34
  s_and_saveexec_b32 s48, vcc_lo
  s_lshl_b32 s49, s44, 4
  v_add_nc_u32_e32 v34, s49, v6
  global_store_b32 v34, v20, s[4:5]
  s_mov_b32 exec_lo, s48
  v_add_nc_u32_e32 v3, 16, v3
  s_add_u32 s44, s44, 8
  s_add_u32 s27, s27, 1
  s_cmp_lt_u32 s27, 16
  s_cbranch_scc1 .LK_0008f4
  s_endpgm
