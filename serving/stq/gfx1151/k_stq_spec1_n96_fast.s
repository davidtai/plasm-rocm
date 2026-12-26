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
  s_load_b128 s[40:43], s[0:1], 0x50
  s_load_b128 s[44:47], s[0:1], 0x60
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s20, s14
  s_mov_b32 s21, s15
  s_mov_b32 s25, s16
  s_mov_b32 s15, s17
  s_mov_b32 s33, s19
  s_mov_b32 s34, s36
  s_mov_b32 s35, s37
  s_mov_b32 s36, s38
  s_mov_b32 s37, s39
  s_mov_b32 s38, s40
  s_mov_b32 s40, s41
  s_cmp_eq_u32 s40, 0
  s_cbranch_scc0 .LK_000068
  s_mov_b32 s40, 1
.LK_000068:
  s_lshr_b32 s48, s20, 7
  s_mov_b32 s49, 0
  s_mov_b32 s2, s3
.LK_000074:
  s_cmp_lt_u32 s2, s48
  s_cbranch_scc1 .LK_000088
  s_sub_u32 s2, s2, s48
  s_add_u32 s49, s49, 1
  s_branch .LK_000074
.LK_000088:
  s_mov_b32 s3, 0
  s_mov_b32 s39, s49
.LK_000090:
  s_cmp_lt_u32 s39, s37
  s_cbranch_scc1 .LK_0000a4
  s_sub_u32 s39, s39, s37
  s_add_u32 s3, s3, 1
  s_branch .LK_000090
.LK_0000a4:
  s_lshr_b32 s48, s21, 7
  s_mov_b32 s17, 0
.LK_0000ac:
  s_cmp_lt_u32 s48, s37
  s_cbranch_scc1 .LK_0000c0
  s_sub_u32 s48, s48, s37
  s_add_u32 s17, s17, 1
  s_branch .LK_0000ac
.LK_0000c0:
  s_mul_i32 s41, s39, s17
  s_cmp_lt_u32 s39, s48
  s_cbranch_scc0 .LK_0000d8
  s_add_u32 s41, s41, s39
  s_add_u32 s17, s17, 1
  s_branch .LK_0000dc
.LK_0000d8:
  s_add_u32 s41, s41, s48
.LK_0000dc:
  s_cmp_eq_u32 s17, 0
  s_cbranch_scc1 .LK_001f38
  s_cmp_eq_u32 s40, 1
  s_cbranch_scc1 .LK_0001dc
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc0 .LK_0000f8
  s_lshl_b32 s44, s21, 2
.LK_0000f8:
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc0 .LK_000104
  s_lshl_b32 s45, s20, 2
.LK_000104:
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc0 .LK_000114
  s_lshl_b32 s46, s21, 2
  s_mul_i32 s46, s46, s40
.LK_000114:
  s_mul_i32 s48, s3, s44
  s_mul_hi_u32 s49, s3, s44
  s_add_u32 s8, s8, s48
  s_addc_u32 s9, s9, s49
  s_mul_i32 s48, s3, s45
  s_mul_hi_u32 s49, s3, s45
  s_add_u32 s4, s4, s48
  s_addc_u32 s5, s5, s49
  s_bitcmp1_b32 s36, 1
  s_cbranch_scc1 .LK_0001a0
  s_or_b32 s48, s42, s43
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc0 .LK_000164
  s_lshr_b32 s48, s21, 4
  s_lshr_b32 s49, s20, 4
  s_mul_i32 s48, s48, s49
  s_mov_b32 s49, 0xc0
  s_mul_hi_u32 s43, s48, s49
  s_mul_i32 s42, s48, s49
.LK_000164:
  s_mul_hi_u32 s49, s3, s42
  s_mul_i32 s48, s3, s42
  s_mul_i32 s50, s3, s43
  s_add_u32 s49, s49, s50
  s_add_u32 s6, s6, s48
  s_addc_u32 s7, s7, s49
  s_lshl_b32 s48, s21, 1
  s_mul_i32 s48, s3, s48
  s_add_u32 s10, s10, s48
  s_addc_u32 s11, s11, 0
  s_lshl_b32 s48, s20, 1
  s_mul_i32 s48, s3, s48
  s_add_u32 s12, s12, s48
  s_addc_u32 s13, s13, 0
  s_branch .LK_0001e8
.LK_0001a0:
  s_lshl_b32 s48, s3, 3
  s_add_u32 s50, s6, s48
  s_addc_u32 s51, s7, 0
  s_add_u32 s52, s10, s48
  s_addc_u32 s53, s11, 0
  s_add_u32 s54, s12, s48
  s_addc_u32 s55, s13, 0
  s_load_b64 s[6:7], s[50:51], 0x0
  s_load_b64 s[10:11], s[52:53], 0x0
  s_load_b64 s[12:13], s[54:55], 0x0
  s_waitcnt lgkmcnt(0)
  s_branch .LK_0001e8
.LK_0001dc:
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc0 .LK_0001e8
  s_lshl_b32 s46, s21, 2
.LK_0001e8:
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s16, v2
  s_lshl_b32 s51, s2, 3
  s_add_u32 s51, s51, s16
  s_mov_b32 s52, 0xc0
  s_lshl_b32 s53, s41, 3
  s_and_b32 s48, s36, 1
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc0 .LK_000228
  s_lshr_b32 s54, s20, 4
  s_mul_i32 s22, s54, s52
  s_mul_i32 s54, s53, s54
  s_add_u32 s54, s54, s51
  s_branch .LK_00024c
.LK_000228:
  s_mov_b32 s22, 0x180
  s_lshr_b32 s54, s51, 1
  s_lshr_b32 s55, s21, 4
  s_mul_i32 s54, s54, s55
  s_add_u32 s54, s54, s53
  s_lshl_b32 s54, s54, 1
  s_and_b32 s55, s51, 1
  s_or_b32 s54, s54, s55
.LK_00024c:
  s_mul_hi_u32 s55, s54, s52
  s_mul_i32 s54, s54, s52
  s_add_u32 s6, s6, s54
  s_addc_u32 s7, s7, s55
  s_cmp_eq_u32 s15, 1
  s_cbranch_scc0 .LK_000284
  s_add_u32 s54, s41, s16
  s_lshl_b32 s48, s54, 9
  s_add_u32 s8, s8, s48
  s_addc_u32 s9, s9, 0
  s_lshl_b32 s48, s54, 8
  s_add_u32 s10, s10, s48
  s_addc_u32 s11, s11, 0
  s_branch .LK_0002ac
.LK_000284:
  s_mul_i32 s54, s16, s46
  s_mul_hi_u32 s55, s16, s46
  s_lshl_b32 s48, s41, 9
  s_add_u32 s54, s54, s48
  s_addc_u32 s55, s55, 0
  s_add_u32 s8, s8, s54
  s_addc_u32 s9, s9, s55
  s_lshl_b32 s54, s41, 8
  s_add_u32 s10, s10, s54
  s_addc_u32 s11, s11, 0
.LK_0002ac:
  v_lshrrev_b32_e32 v28, 1, v1
  v_mul_u32_u24_e32 v29, 3, v28
  v_add_nc_u32_e32 v29, -1, v29
  v_lshlrev_b32_e32 v29, 2, v29
  v_cmp_eq_u32_e32 vcc_lo, 0, v28
  v_cndmask_b32_e32 v2, v29, v28, vcc_lo
  v_and_b32_e32 v3, 3, v1
  v_lshlrev_b32_e32 v3, 2, v3
  v_lshlrev_b32_e32 v4, 3, v1
  s_lshl_b32 s54, s16, 8
  v_add_nc_u32_e32 v5, s54, v4
  v_lshlrev_b32_e32 v6, 4, v1
  v_xor_b32_e32 v7, 16, v1
  v_lshlrev_b32_e32 v7, 2, v7
  s_mov_b32 s18, 0xaaaaaaaa
  s_mov_b32 s60, 0x5040100
  s_mov_b32 s61, 0x7060302
  s_mov_b32 s23, 0x3db504f3
  s_mov_b32 s24, 0x43b504f3
  s_mov_b32 s28, 0x100
  s_mov_b32 s29, 0x200
  s_mov_b32 s56, 0x80
  s_mov_b32 s48, 0xffff
  s_and_b32 s62, s33, s48
  s_lshr_b32 s63, s33, 16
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
  s_mov_b32 s31, 0
  s_cmp_eq_u32 s15, 1
  s_cbranch_scc0 .LK_000c74
.LK_000384:
  s_add_u32 s48, s26, s16
  s_cmp_lt_u32 s48, s17
  s_cbranch_scc0 .LK_0003c8
  global_load_b128 v[24:27], v6, s[8:9]
  global_load_b64 v[28:29], v4, s[10:11]
  s_mov_b32 s49, 0x1000
  s_add_u32 s8, s8, s49
  s_addc_u32 s9, s9, 0
  s_mov_b32 s49, 0x800
  s_add_u32 s10, s10, s49
  s_addc_u32 s11, s11, 0
.LK_0003c8:
  global_load_b128 v[36:39], v2, s[6:7]
  s_load_b32 s19, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  global_load_b128 v[40:43], v2, s[6:7]
  s_load_b32 s30, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_cmp_lt_u32 s48, s17
  s_cbranch_scc0 .LK_000638
  s_waitcnt vmcnt(2)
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
  v_mul_f32_e32 v24, s23, v24
  v_mul_f32_e32 v25, s23, v25
  v_mul_f32_e32 v26, s23, v26
  v_mul_f32_e32 v27, s23, v27
  v_cvt_pk_rtz_f16_f32_e32 v28, v24, v25
  v_cvt_pk_rtz_f16_f32_e32 v29, v26, v27
  v_add_nc_u32_e32 v32, s31, v5
  ds_store_b64 v32, v[28:29]
  s_waitcnt lgkmcnt(0)
.LK_000638:
  s_barrier
  s_sub_u32 s48, s17, s26
  s_cmp_lt_u32 s48, 8
  s_cbranch_scc1 .LK_000650
  s_mov_b32 s48, 8
.LK_000650:
  s_lshl_b32 s27, s48, 2
  s_sub_u32 s27, s27, 1
  v_add_nc_u32_e32 v0, s31, v3
.LK_00065c:
  ds_load_b32 v44, v0
  ds_load_b32 v45, v0 offset:16
  s_waitcnt vmcnt(1)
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
  global_load_b128 v[36:39], v2, s[6:7]
  s_load_b32 s19, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  v_lshrrev_b32_e32 v28, 10, v47
  v_lshrrev_b32_e32 v29, 4, v47
  v_alignbit_b32 v30, v47, v46, 30
  v_alignbit_b32 v31, v47, v46, 24
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v24.l, v28.l, v28.h
  v_add_f16_e32 v25.l, v30.l, v30.h
  v_add_f16_e32 v24.h, v29.l, v29.h
  v_add_f16_e32 v25.h, v31.l, v31.h
  v_alignbit_b32 v28, v47, v46, 18
  v_lshrrev_b32_e32 v29, 12, v46
  v_lshrrev_b32_e32 v30, 6, v46
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v46
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v26.l, v28.l, v28.h
  v_add_f16_e32 v27.l, v30.l, v30.h
  v_add_f16_e32 v26.h, v29.l, v29.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  s_waitcnt lgkmcnt(0)
  v_dual_dot2acc_f32_f16 v8, v24, v44 :: v_dual_dot2acc_f32_f16 v23, v27, v45
  v_dual_dot2acc_f32_f16 v8, v25, v45 :: v_dual_dot2acc_f32_f16 v23, v26, v44
  ds_load_b32 v44, v0 offset:32
  ds_load_b32 v45, v0 offset:48
  s_waitcnt vmcnt(1)
  s_waitcnt lgkmcnt(0)
  s_mov_b32 vcc_lo, -2
  v_cndmask_b32_e32 v42, v41, v42, vcc_lo
  v_cndmask_b32_e32 v41, v40, v41, vcc_lo
  v_cndmask_b32_e32 v40, s30, v40, vcc_lo
  s_mov_b32 vcc_lo, 2
  v_cndmask_b32_e32 v43, v43, v42, vcc_lo
  v_cndmask_b32_e32 v42, v42, v41, vcc_lo
  v_alignbit_b32 v46, v41, v42, 16
  v_alignbit_b32 v47, v40, v41, 16
  s_mov_b32 vcc_lo, s18
  v_cndmask_b32_e32 v46, v46, v43, vcc_lo
  v_cndmask_b32_e32 v47, v47, v42, vcc_lo
  global_load_b128 v[40:43], v2, s[6:7]
  s_load_b32 s30, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  v_lshrrev_b32_e32 v28, 10, v47
  v_lshrrev_b32_e32 v29, 4, v47
  v_alignbit_b32 v30, v47, v46, 30
  v_alignbit_b32 v31, v47, v46, 24
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v24.l, v28.l, v28.h
  v_add_f16_e32 v25.l, v30.l, v30.h
  v_add_f16_e32 v24.h, v29.l, v29.h
  v_add_f16_e32 v25.h, v31.l, v31.h
  v_alignbit_b32 v28, v47, v46, 18
  v_lshrrev_b32_e32 v29, 12, v46
  v_lshrrev_b32_e32 v30, 6, v46
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v46
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v26.l, v28.l, v28.h
  v_add_f16_e32 v27.l, v30.l, v30.h
  v_add_f16_e32 v26.h, v29.l, v29.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  s_waitcnt lgkmcnt(0)
  v_dual_dot2acc_f32_f16 v8, v24, v44 :: v_dual_dot2acc_f32_f16 v23, v27, v45
  v_dual_dot2acc_f32_f16 v8, v25, v45 :: v_dual_dot2acc_f32_f16 v23, v26, v44
  v_add_nc_u32_e32 v0, 64, v0
  s_sub_u32 s27, s27, 1
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .LK_00065c
  ds_load_b32 v44, v0
  ds_load_b32 v45, v0 offset:16
  s_waitcnt vmcnt(1)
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
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v24.l, v28.l, v28.h
  v_add_f16_e32 v25.l, v30.l, v30.h
  v_add_f16_e32 v24.h, v29.l, v29.h
  v_add_f16_e32 v25.h, v31.l, v31.h
  v_alignbit_b32 v28, v47, v46, 18
  v_lshrrev_b32_e32 v29, 12, v46
  v_lshrrev_b32_e32 v30, 6, v46
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v46
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v26.l, v28.l, v28.h
  v_add_f16_e32 v27.l, v30.l, v30.h
  v_add_f16_e32 v26.h, v29.l, v29.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  s_waitcnt lgkmcnt(0)
  v_dual_dot2acc_f32_f16 v8, v24, v44 :: v_dual_dot2acc_f32_f16 v23, v27, v45
  v_dual_dot2acc_f32_f16 v8, v25, v45 :: v_dual_dot2acc_f32_f16 v23, v26, v44
  ds_load_b32 v44, v0 offset:32
  ds_load_b32 v45, v0 offset:48
  s_waitcnt vmcnt(0)
  s_waitcnt lgkmcnt(0)
  s_mov_b32 vcc_lo, -2
  v_cndmask_b32_e32 v42, v41, v42, vcc_lo
  v_cndmask_b32_e32 v41, v40, v41, vcc_lo
  v_cndmask_b32_e32 v40, s30, v40, vcc_lo
  s_mov_b32 vcc_lo, 2
  v_cndmask_b32_e32 v43, v43, v42, vcc_lo
  v_cndmask_b32_e32 v42, v42, v41, vcc_lo
  v_alignbit_b32 v46, v41, v42, 16
  v_alignbit_b32 v47, v40, v41, 16
  s_mov_b32 vcc_lo, s18
  v_cndmask_b32_e32 v46, v46, v43, vcc_lo
  v_cndmask_b32_e32 v47, v47, v42, vcc_lo
  v_lshrrev_b32_e32 v28, 10, v47
  v_lshrrev_b32_e32 v29, 4, v47
  v_alignbit_b32 v30, v47, v46, 30
  v_alignbit_b32 v31, v47, v46, 24
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v24.l, v28.l, v28.h
  v_add_f16_e32 v25.l, v30.l, v30.h
  v_add_f16_e32 v24.h, v29.l, v29.h
  v_add_f16_e32 v25.h, v31.l, v31.h
  v_alignbit_b32 v28, v47, v46, 18
  v_lshrrev_b32_e32 v29, 12, v46
  v_lshrrev_b32_e32 v30, 6, v46
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v46
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v26.l, v28.l, v28.h
  v_add_f16_e32 v27.l, v30.l, v30.h
  v_add_f16_e32 v26.h, v29.l, v29.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  s_waitcnt lgkmcnt(0)
  v_dual_dot2acc_f32_f16 v8, v24, v44 :: v_dual_dot2acc_f32_f16 v23, v27, v45
  v_dual_dot2acc_f32_f16 v8, v25, v45 :: v_dual_dot2acc_f32_f16 v23, v26, v44
  s_mov_b32 s48, 0x800
  s_xor_b32 s31, s31, s48
  s_add_u32 s26, s26, 8
  s_cmp_lt_u32 s26, s17
  s_cbranch_scc1 .LK_000384
  v_mov_b32_e32 v16, v23
  s_branch .LK_001ae4
.LK_000c74:
  s_cmp_lt_u32 s16, s15
  s_cbranch_scc0 .LK_000c94
  global_load_b128 v[24:27], v6, s[8:9]
  global_load_b64 v[28:29], v4, s[10:11]
.LK_000c94:
  global_load_b128 v[36:39], v2, s[6:7]
  s_load_b32 s19, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  global_load_b128 v[40:43], v2, s[6:7]
  s_load_b32 s30, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_cmp_lt_u32 s16, s15
  s_cbranch_scc0 .LK_000f04
  s_waitcnt vmcnt(2)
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
  v_mul_f32_e32 v24, s23, v24
  v_mul_f32_e32 v25, s23, v25
  v_mul_f32_e32 v26, s23, v26
  v_mul_f32_e32 v27, s23, v27
  v_cvt_pk_rtz_f16_f32_e32 v28, v24, v25
  v_cvt_pk_rtz_f16_f32_e32 v29, v26, v27
  v_add_nc_u32_e32 v32, s31, v5
  ds_store_b64 v32, v[28:29]
  s_waitcnt lgkmcnt(0)
.LK_000f04:
  s_barrier
  s_add_u32 s8, s8, s29
  s_addc_u32 s9, s9, 0
  s_add_u32 s10, s10, s28
  s_addc_u32 s11, s11, 0
  v_add_nc_u32_e32 v0, s31, v3
  s_mov_b32 s27, 0
.LK_000f24:
  s_waitcnt vmcnt(1)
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
  global_load_b128 v[36:39], v2, s[6:7]
  s_load_b32 s19, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  v_lshrrev_b32_e32 v28, 10, v47
  v_lshrrev_b32_e32 v29, 4, v47
  v_alignbit_b32 v30, v47, v46, 30
  v_alignbit_b32 v31, v47, v46, 24
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v24.l, v28.l, v28.h
  v_add_f16_e32 v25.l, v30.l, v30.h
  v_add_f16_e32 v24.h, v29.l, v29.h
  v_add_f16_e32 v25.h, v31.l, v31.h
  v_alignbit_b32 v28, v47, v46, 18
  v_lshrrev_b32_e32 v29, 12, v46
  v_lshrrev_b32_e32 v30, 6, v46
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v46
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v26.l, v28.l, v28.h
  v_add_f16_e32 v27.l, v30.l, v30.h
  v_add_f16_e32 v26.h, v29.l, v29.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  ds_load_b32 v28, v0
  ds_load_b32 v29, v0 offset:16
  ds_load_b32 v30, v0 offset:256
  ds_load_b32 v31, v0 offset:272
  ds_load_b32 v32, v0 offset:512
  ds_load_b32 v33, v0 offset:528
  ds_load_b32 v34, v0 offset:768
  ds_load_b32 v35, v0 offset:784
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v8, v24, v28, v8
  v_dot2_f32_f16 v8, v25, v29, v8
  v_dot2_f32_f16 v16, v26, v28, v16
  v_dot2_f32_f16 v16, v27, v29, v16
  v_dot2_f32_f16 v9, v24, v30, v9
  v_dot2_f32_f16 v9, v25, v31, v9
  v_dot2_f32_f16 v17, v26, v30, v17
  v_dot2_f32_f16 v17, v27, v31, v17
  v_dot2_f32_f16 v10, v24, v32, v10
  v_dot2_f32_f16 v10, v25, v33, v10
  v_dot2_f32_f16 v18, v26, v32, v18
  v_dot2_f32_f16 v18, v27, v33, v18
  v_dot2_f32_f16 v11, v24, v34, v11
  v_dot2_f32_f16 v11, v25, v35, v11
  v_dot2_f32_f16 v19, v26, v34, v19
  v_dot2_f32_f16 v19, v27, v35, v19
  s_cmp_lt_u32 4, s15
  s_cbranch_scc0 .LK_001218
  ds_load_b32 v28, v0 offset:1024
  ds_load_b32 v29, v0 offset:1040
  ds_load_b32 v30, v0 offset:1280
  ds_load_b32 v31, v0 offset:1296
  ds_load_b32 v32, v0 offset:1536
  ds_load_b32 v33, v0 offset:1552
  ds_load_b32 v34, v0 offset:1792
  ds_load_b32 v35, v0 offset:1808
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v12, v24, v28, v12
  v_dot2_f32_f16 v12, v25, v29, v12
  v_dot2_f32_f16 v20, v26, v28, v20
  v_dot2_f32_f16 v20, v27, v29, v20
  v_dot2_f32_f16 v13, v24, v30, v13
  v_dot2_f32_f16 v13, v25, v31, v13
  v_dot2_f32_f16 v21, v26, v30, v21
  v_dot2_f32_f16 v21, v27, v31, v21
  v_dot2_f32_f16 v14, v24, v32, v14
  v_dot2_f32_f16 v14, v25, v33, v14
  v_dot2_f32_f16 v22, v26, v32, v22
  v_dot2_f32_f16 v22, v27, v33, v22
  v_dot2_f32_f16 v15, v24, v34, v15
  v_dot2_f32_f16 v15, v25, v35, v15
  v_dot2_f32_f16 v23, v26, v34, v23
  v_dot2_f32_f16 v23, v27, v35, v23
.LK_001218:
  s_waitcnt vmcnt(1)
  s_waitcnt lgkmcnt(0)
  s_mov_b32 vcc_lo, -2
  v_cndmask_b32_e32 v42, v41, v42, vcc_lo
  v_cndmask_b32_e32 v41, v40, v41, vcc_lo
  v_cndmask_b32_e32 v40, s30, v40, vcc_lo
  s_mov_b32 vcc_lo, 2
  v_cndmask_b32_e32 v43, v43, v42, vcc_lo
  v_cndmask_b32_e32 v42, v42, v41, vcc_lo
  v_alignbit_b32 v46, v41, v42, 16
  v_alignbit_b32 v47, v40, v41, 16
  s_mov_b32 vcc_lo, s18
  v_cndmask_b32_e32 v46, v46, v43, vcc_lo
  v_cndmask_b32_e32 v47, v47, v42, vcc_lo
  global_load_b128 v[40:43], v2, s[6:7]
  s_load_b32 s30, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  v_lshrrev_b32_e32 v28, 10, v47
  v_lshrrev_b32_e32 v29, 4, v47
  v_alignbit_b32 v30, v47, v46, 30
  v_alignbit_b32 v31, v47, v46, 24
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v24.l, v28.l, v28.h
  v_add_f16_e32 v25.l, v30.l, v30.h
  v_add_f16_e32 v24.h, v29.l, v29.h
  v_add_f16_e32 v25.h, v31.l, v31.h
  v_alignbit_b32 v28, v47, v46, 18
  v_lshrrev_b32_e32 v29, 12, v46
  v_lshrrev_b32_e32 v30, 6, v46
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v46
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v26.l, v28.l, v28.h
  v_add_f16_e32 v27.l, v30.l, v30.h
  v_add_f16_e32 v26.h, v29.l, v29.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  ds_load_b32 v28, v0 offset:32
  ds_load_b32 v29, v0 offset:48
  ds_load_b32 v30, v0 offset:288
  ds_load_b32 v31, v0 offset:304
  ds_load_b32 v32, v0 offset:544
  ds_load_b32 v33, v0 offset:560
  ds_load_b32 v34, v0 offset:800
  ds_load_b32 v35, v0 offset:816
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v8, v24, v28, v8
  v_dot2_f32_f16 v8, v25, v29, v8
  v_dot2_f32_f16 v16, v26, v28, v16
  v_dot2_f32_f16 v16, v27, v29, v16
  v_dot2_f32_f16 v9, v24, v30, v9
  v_dot2_f32_f16 v9, v25, v31, v9
  v_dot2_f32_f16 v17, v26, v30, v17
  v_dot2_f32_f16 v17, v27, v31, v17
  v_dot2_f32_f16 v10, v24, v32, v10
  v_dot2_f32_f16 v10, v25, v33, v10
  v_dot2_f32_f16 v18, v26, v32, v18
  v_dot2_f32_f16 v18, v27, v33, v18
  v_dot2_f32_f16 v11, v24, v34, v11
  v_dot2_f32_f16 v11, v25, v35, v11
  v_dot2_f32_f16 v19, v26, v34, v19
  v_dot2_f32_f16 v19, v27, v35, v19
  s_cmp_lt_u32 4, s15
  s_cbranch_scc0 .LK_00150c
  ds_load_b32 v28, v0 offset:1056
  ds_load_b32 v29, v0 offset:1072
  ds_load_b32 v30, v0 offset:1312
  ds_load_b32 v31, v0 offset:1328
  ds_load_b32 v32, v0 offset:1568
  ds_load_b32 v33, v0 offset:1584
  ds_load_b32 v34, v0 offset:1824
  ds_load_b32 v35, v0 offset:1840
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v12, v24, v28, v12
  v_dot2_f32_f16 v12, v25, v29, v12
  v_dot2_f32_f16 v20, v26, v28, v20
  v_dot2_f32_f16 v20, v27, v29, v20
  v_dot2_f32_f16 v13, v24, v30, v13
  v_dot2_f32_f16 v13, v25, v31, v13
  v_dot2_f32_f16 v21, v26, v30, v21
  v_dot2_f32_f16 v21, v27, v31, v21
  v_dot2_f32_f16 v14, v24, v32, v14
  v_dot2_f32_f16 v14, v25, v33, v14
  v_dot2_f32_f16 v22, v26, v32, v22
  v_dot2_f32_f16 v22, v27, v33, v22
  v_dot2_f32_f16 v15, v24, v34, v15
  v_dot2_f32_f16 v15, v25, v35, v15
  v_dot2_f32_f16 v23, v26, v34, v23
  v_dot2_f32_f16 v23, v27, v35, v23
.LK_00150c:
  v_add_nc_u32_e32 v0, 64, v0
  s_add_u32 s27, s27, 1
  s_cmp_lt_u32 s27, 3
  s_cbranch_scc1 .LK_000f24
  s_waitcnt vmcnt(1)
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
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v24.l, v28.l, v28.h
  v_add_f16_e32 v25.l, v30.l, v30.h
  v_add_f16_e32 v24.h, v29.l, v29.h
  v_add_f16_e32 v25.h, v31.l, v31.h
  v_alignbit_b32 v28, v47, v46, 18
  v_lshrrev_b32_e32 v29, 12, v46
  v_lshrrev_b32_e32 v30, 6, v46
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v46
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v26.l, v28.l, v28.h
  v_add_f16_e32 v27.l, v30.l, v30.h
  v_add_f16_e32 v26.h, v29.l, v29.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  ds_load_b32 v28, v0
  ds_load_b32 v29, v0 offset:16
  ds_load_b32 v30, v0 offset:256
  ds_load_b32 v31, v0 offset:272
  ds_load_b32 v32, v0 offset:512
  ds_load_b32 v33, v0 offset:528
  ds_load_b32 v34, v0 offset:768
  ds_load_b32 v35, v0 offset:784
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v8, v24, v28, v8
  v_dot2_f32_f16 v8, v25, v29, v8
  v_dot2_f32_f16 v16, v26, v28, v16
  v_dot2_f32_f16 v16, v27, v29, v16
  v_dot2_f32_f16 v9, v24, v30, v9
  v_dot2_f32_f16 v9, v25, v31, v9
  v_dot2_f32_f16 v17, v26, v30, v17
  v_dot2_f32_f16 v17, v27, v31, v17
  v_dot2_f32_f16 v10, v24, v32, v10
  v_dot2_f32_f16 v10, v25, v33, v10
  v_dot2_f32_f16 v18, v26, v32, v18
  v_dot2_f32_f16 v18, v27, v33, v18
  v_dot2_f32_f16 v11, v24, v34, v11
  v_dot2_f32_f16 v11, v25, v35, v11
  v_dot2_f32_f16 v19, v26, v34, v19
  v_dot2_f32_f16 v19, v27, v35, v19
  s_cmp_lt_u32 4, s15
  s_cbranch_scc0 .LK_0017f4
  ds_load_b32 v28, v0 offset:1024
  ds_load_b32 v29, v0 offset:1040
  ds_load_b32 v30, v0 offset:1280
  ds_load_b32 v31, v0 offset:1296
  ds_load_b32 v32, v0 offset:1536
  ds_load_b32 v33, v0 offset:1552
  ds_load_b32 v34, v0 offset:1792
  ds_load_b32 v35, v0 offset:1808
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v12, v24, v28, v12
  v_dot2_f32_f16 v12, v25, v29, v12
  v_dot2_f32_f16 v20, v26, v28, v20
  v_dot2_f32_f16 v20, v27, v29, v20
  v_dot2_f32_f16 v13, v24, v30, v13
  v_dot2_f32_f16 v13, v25, v31, v13
  v_dot2_f32_f16 v21, v26, v30, v21
  v_dot2_f32_f16 v21, v27, v31, v21
  v_dot2_f32_f16 v14, v24, v32, v14
  v_dot2_f32_f16 v14, v25, v33, v14
  v_dot2_f32_f16 v22, v26, v32, v22
  v_dot2_f32_f16 v22, v27, v33, v22
  v_dot2_f32_f16 v15, v24, v34, v15
  v_dot2_f32_f16 v15, v25, v35, v15
  v_dot2_f32_f16 v23, v26, v34, v23
  v_dot2_f32_f16 v23, v27, v35, v23
.LK_0017f4:
  s_waitcnt vmcnt(0)
  s_waitcnt lgkmcnt(0)
  s_mov_b32 vcc_lo, -2
  v_cndmask_b32_e32 v42, v41, v42, vcc_lo
  v_cndmask_b32_e32 v41, v40, v41, vcc_lo
  v_cndmask_b32_e32 v40, s30, v40, vcc_lo
  s_mov_b32 vcc_lo, 2
  v_cndmask_b32_e32 v43, v43, v42, vcc_lo
  v_cndmask_b32_e32 v42, v42, v41, vcc_lo
  v_alignbit_b32 v46, v41, v42, 16
  v_alignbit_b32 v47, v40, v41, 16
  s_mov_b32 vcc_lo, s18
  v_cndmask_b32_e32 v46, v46, v43, vcc_lo
  v_cndmask_b32_e32 v47, v47, v42, vcc_lo
  v_lshrrev_b32_e32 v28, 10, v47
  v_lshrrev_b32_e32 v29, 4, v47
  v_alignbit_b32 v30, v47, v46, 30
  v_alignbit_b32 v31, v47, v46, 24
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v24.l, v28.l, v28.h
  v_add_f16_e32 v25.l, v30.l, v30.h
  v_add_f16_e32 v24.h, v29.l, v29.h
  v_add_f16_e32 v25.h, v31.l, v31.h
  v_alignbit_b32 v28, v47, v46, 18
  v_lshrrev_b32_e32 v29, 12, v46
  v_lshrrev_b32_e32 v30, 6, v46
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v46
  v_mul_u32_u24_e32 v32, s63, v28
  v_mul_u32_u24_e32 v33, s63, v29
  v_mul_u32_u24_e32 v34, s63, v30
  v_mul_u32_u24_e32 v35, s63, v31
  v_mul_u32_u24_e32 v28, s62, v28
  v_mul_u32_u24_e32 v29, s62, v29
  v_mul_u32_u24_e32 v30, s62, v30
  v_mul_u32_u24_e32 v31, s62, v31
  v_lshl_add_u32 v28, v32, 16, v28
  v_lshl_add_u32 v29, v33, 16, v29
  v_lshl_add_u32 v30, v34, 16, v30
  v_lshl_add_u32 v31, v35, 16, v31
  v_and_b32_e32 v28, s34, v28
  v_and_b32_e32 v29, s34, v29
  v_and_b32_e32 v30, s34, v30
  v_and_b32_e32 v31, s34, v31
  v_add_f16_e32 v26.l, v28.l, v28.h
  v_add_f16_e32 v27.l, v30.l, v30.h
  v_add_f16_e32 v26.h, v29.l, v29.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  ds_load_b32 v28, v0 offset:32
  ds_load_b32 v29, v0 offset:48
  ds_load_b32 v30, v0 offset:288
  ds_load_b32 v31, v0 offset:304
  ds_load_b32 v32, v0 offset:544
  ds_load_b32 v33, v0 offset:560
  ds_load_b32 v34, v0 offset:800
  ds_load_b32 v35, v0 offset:816
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v8, v24, v28, v8
  v_dot2_f32_f16 v8, v25, v29, v8
  v_dot2_f32_f16 v16, v26, v28, v16
  v_dot2_f32_f16 v16, v27, v29, v16
  v_dot2_f32_f16 v9, v24, v30, v9
  v_dot2_f32_f16 v9, v25, v31, v9
  v_dot2_f32_f16 v17, v26, v30, v17
  v_dot2_f32_f16 v17, v27, v31, v17
  v_dot2_f32_f16 v10, v24, v32, v10
  v_dot2_f32_f16 v10, v25, v33, v10
  v_dot2_f32_f16 v18, v26, v32, v18
  v_dot2_f32_f16 v18, v27, v33, v18
  v_dot2_f32_f16 v11, v24, v34, v11
  v_dot2_f32_f16 v11, v25, v35, v11
  v_dot2_f32_f16 v19, v26, v34, v19
  v_dot2_f32_f16 v19, v27, v35, v19
  s_cmp_lt_u32 4, s15
  s_cbranch_scc0 .LK_001acc
  ds_load_b32 v28, v0 offset:1056
  ds_load_b32 v29, v0 offset:1072
  ds_load_b32 v30, v0 offset:1312
  ds_load_b32 v31, v0 offset:1328
  ds_load_b32 v32, v0 offset:1568
  ds_load_b32 v33, v0 offset:1584
  ds_load_b32 v34, v0 offset:1824
  ds_load_b32 v35, v0 offset:1840
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v12, v24, v28, v12
  v_dot2_f32_f16 v12, v25, v29, v12
  v_dot2_f32_f16 v20, v26, v28, v20
  v_dot2_f32_f16 v20, v27, v29, v20
  v_dot2_f32_f16 v13, v24, v30, v13
  v_dot2_f32_f16 v13, v25, v31, v13
  v_dot2_f32_f16 v21, v26, v30, v21
  v_dot2_f32_f16 v21, v27, v31, v21
  v_dot2_f32_f16 v14, v24, v32, v14
  v_dot2_f32_f16 v14, v25, v33, v14
  v_dot2_f32_f16 v22, v26, v32, v22
  v_dot2_f32_f16 v22, v27, v33, v22
  v_dot2_f32_f16 v15, v24, v34, v15
  v_dot2_f32_f16 v15, v25, v35, v15
  v_dot2_f32_f16 v23, v26, v34, v23
  v_dot2_f32_f16 v23, v27, v35, v23
.LK_001acc:
  s_mov_b32 s48, 0x800
  s_xor_b32 s31, s31, s48
  s_add_u32 s26, s26, 1
  s_cmp_lt_u32 s26, s17
  s_cbranch_scc1 .LK_000c74
.LK_001ae4:
  s_barrier
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_cmp_eq_u32 s15, 1
  s_cbranch_scc1 .LK_001bf4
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
.LK_001bf4:
  v_and_b32_e32 v28, 3, v1
  v_cmp_eq_u32_e32 vcc_lo, 0, v28
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .LK_001c9c
  v_lshrrev_b32_e32 v29, 2, v1
  s_lshl_b32 s55, s16, 4
  v_add_nc_u32_e32 v29, s55, v29
  v_lshlrev_b32_e32 v29, 2, v29
  ds_store_b32 v29, v8
  ds_store_b32 v29, v16 offset:32
  s_cmp_eq_u32 s15, 1
  s_cbranch_scc1 .LK_001c9c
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
.LK_001c9c:
  s_mov_b32 exec_lo, s54
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_lt_u32 s16, s15
  s_cbranch_scc0 .LK_001f38
  s_lshl_b32 s54, s16, 9
  v_add_nc_u32_e32 v29, s54, v6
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
  s_lshl_b32 s54, s2, 8
  s_add_u32 s12, s12, s54
  s_addc_u32 s13, s13, 0
  global_load_b64 v[28:29], v4, s[12:13]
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
  global_store_b128 v6, v[24:27], s[4:5]
.LK_001f38:
  s_endpgm
