; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[44:51], s[0:1], 0x50
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s21, s45, 7
  s_mov_b32 s52, 0
  s_mov_b32 s15, s2
.LK_00001c:
  s_cmp_lt_u32 s15, s21
  s_cbranch_scc1 .LK_000030
  s_sub_u32 s15, s15, s21
  s_add_u32 s52, s52, 1
  s_branch .LK_00001c
.LK_000030:
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s16, v2
  s_lshr_b32 s17, s44, 7
  v_and_b32_e32 v5, 3, v1
  v_lshlrev_b32_e32 v5, 2, v5
  v_lshlrev_b32_e32 v6, 3, v1
  s_lshl_b32 s21, s16, 8
  v_add_nc_u32_e32 v7, s21, v6
  v_lshlrev_b32_e32 v40, 4, v1
  v_xor_b32_e32 v42, 16, v1
  v_lshlrev_b32_e32 v42, 2, v42
  s_mov_b32 s60, 0x5040100
  s_mov_b32 s61, 0x7060302
  s_mov_b32 s23, 0x3db504f3
  s_mov_b32 s24, 0x43b504f3
  s_mov_b32 s28, 0x100
  s_mov_b32 s29, 0x200
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_mov_b32 s20, s52
.LK_0000a4:
  s_cmp_lt_u32 s20, s50
  s_cbranch_scc0 .LK_002a00
  s_load_b64 s[4:5], s[0:1], 0x18
  s_load_b64 s[54:55], s[0:1], 0x38
  s_load_b64 s[56:57], s[0:1], 0x40
  s_load_b64 s[58:59], s[0:1], 0x30
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s21, s20, 3
  s_add_u32 s4, s4, s21
  s_addc_u32 s5, s5, 0
  s_lshl_b32 s21, s20, 2
  s_add_u32 s54, s54, s21
  s_addc_u32 s55, s55, 0
  s_add_u32 s56, s56, s21
  s_addc_u32 s57, s57, 0
  s_add_u32 s58, s58, s21
  s_addc_u32 s59, s59, 0
  s_load_b64 s[6:7], s[4:5], 0x0
  s_load_b32 s13, s[54:55], 0x0
  s_load_b32 s14, s[56:57], 0x0
  s_load_b32 s40, s[58:59], 0x0
  s_waitcnt lgkmcnt(0)
  s_or_b32 s21, s6, s7
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc1 .LK_002a00
  s_cmp_eq_u32 s13, 0
  s_cbranch_scc1 .LK_0029f8
  s_load_b64 s[54:55], s[0:1], 0x20
  s_load_b64 s[10:11], s[0:1], 0x8
  s_load_b64 s[56:57], s[0:1], 0x48
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s21, s20, 3
  s_add_u32 s54, s54, s21
  s_addc_u32 s55, s55, 0
  s_sub_u32 s21, s40, 24
  s_lshl_b32 s21, s21, 3
  s_add_u32 s56, s56, s21
  s_addc_u32 s57, s57, 0
  s_load_b64 s[8:9], s[54:55], 0x0
  s_load_b128 s[32:35], s[56:57], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s36, 0xffff
  s_lshr_b32 s21, s49, 1
  s_and_b32 s21, s21, 3
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc1 .LK_0001ac
  s_cmp_eq_u32 s21, 1
  s_cbranch_scc1 .LK_0001a4
  s_cmp_ge_u32 s40, 48
  s_cbranch_scc0 .LK_0001ac
.LK_0001a4:
  s_mov_b32 s36, 0x3ffff
.LK_0001ac:
  s_lshr_b32 s41, s40, 1
  s_sub_u32 s42, s41, 1
  s_lshr_b32 s37, s40, 3
  s_sub_u32 s37, s41, s37
  s_lshr_b32 s38, s40, 2
  s_sub_u32 s38, s41, s38
  s_mul_i32 s39, s40, 3
  s_lshr_b32 s39, s39, 3
  s_sub_u32 s39, s41, s39
  v_min_u32_e32 v2, s42, v1
  v_lshlrev_b32_e32 v2, 2, v2
  v_mov_b32_e32 v28, s42
  v_add_nc_u32_e32 v29, 1, v1
  v_mul_lo_u32 v29, v29, s41
  v_sub_nc_u32_e32 v45, 0, v29
  v_and_b32_e32 v45, 31, v45
  v_add_nc_u32_e32 v3, -1, v29
  v_lshrrev_b32_e32 v3, 5, v3
  v_add_nc_u32_e32 v4, -1, v3
  v_cmp_eq_u32_e32 vcc_lo, 0, v3
  v_cndmask_b32_e32 v4, v4, v28, vcc_lo
  v_add_nc_u32_e32 v44, -1, v4
  v_cmp_eq_u32_e32 vcc_lo, 0, v4
  v_cndmask_b32_e32 v44, v44, v28, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v3
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshlrev_b32_e32 v44, 2, v44
  s_lshl_b32 s21, s15, 3
  s_add_u32 s21, s21, s16
  s_lshl_b32 s42, s40, 1
  s_and_b32 s25, s49, 1
  s_cmp_eq_u32 s25, 0
  s_cbranch_scc0 .LK_000248
  s_lshr_b32 s22, s45, 4
  s_mul_i32 s22, s22, s42
  s_mul_i32 s25, s21, s42
  s_mul_hi_u32 s43, s21, s42
  s_branch .LK_000268
.LK_000248:
  s_lshl_b32 s22, s42, 1
  s_lshr_b32 s25, s21, 1
  s_lshr_b32 s43, s44, 3
  s_mul_i32 s25, s25, s43
  s_and_b32 s43, s21, 1
  s_or_b32 s25, s25, s43
  s_mul_hi_u32 s43, s25, s42
  s_mul_i32 s25, s25, s42
.LK_000268:
  s_add_u32 s6, s6, s25
  s_addc_u32 s7, s7, s43
  s_lshl_b32 s21, s16, 2
  s_lshr_b32 s31, s14, s21
  s_and_b32 s31, s31, 15
  s_mul_i32 s21, s16, s47
  s_add_u32 s21, s21, s31
  s_lshl_b32 s25, s44, 2
  s_mul_i32 s21, s21, s25
  s_add_u32 s10, s10, s21
  s_addc_u32 s11, s11, 0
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
  s_sub_u32 s66, s13, 1
  s_and_b32 s66, s13, s66
  s_cmp_eq_u32 s66, 0
  s_cbranch_scc0 .LK_00030c
  s_ctz_i32_b32 s62, s13
  s_mov_b32 s66, 0xffff
  s_and_b32 s67, s32, s66
  s_lshr_b32 s68, s32, 16
  s_cmp_lt_u32 32, s40
  s_cbranch_scc0 .LK_000b84
  s_cmp_eq_u32 s40, 48
  s_cbranch_scc1 .LK_001790
.LK_00030c:
  s_bitcmp1_b32 s13, s16
  s_cbranch_scc0 .LK_000554
  global_load_b128 v[24:27], v40, s[10:11]
  global_load_b64 v[28:29], v6, s[8:9]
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
.LK_000554:
  global_load_b32 v47, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  global_load_b32 v43, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_add_u32 s8, s8, s28
  s_addc_u32 s9, s9, 0
  s_add_u32 s10, s10, s29
  s_addc_u32 s11, s11, 0
  s_mov_b32 s27, 0
  v_mov_b32_e32 v41, v5
.LK_0005a0:
  s_waitcnt vmcnt(1)
  ds_bpermute_b32 v32, v3, v47
  ds_bpermute_b32 v33, v4, v47
  ds_bpermute_b32 v34, v44, v47
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s27, 3
  s_cbranch_scc0 .LK_0005dc
  global_load_b32 v47, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
.LK_0005dc:
  v_alignbit_b32 v28, v33, v32, v45.l
  v_alignbit_b32 v32, v34, v33, v45.l
  v_mov_b32_e32 v33, v28
  v_alignbit_b32 v24, v32, v33, s37
  v_alignbit_b32 v25, v32, v33, s38
  v_lshrrev_b32_e32 v26, s39, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_lo_u32 v24, v24, s32
  v_mul_lo_u32 v25, v25, s32
  v_mul_lo_u32 v26, v26, s32
  v_mul_lo_u32 v27, v27, s32
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  s_bitcmp1_b32 s13, 0
  s_cbranch_scc0 .LK_0006d0
  ds_load_b32 v30, v41
  ds_load_b32 v31, v41 offset:16
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v8, v24, v30, v8
  v_dot2_f32_f16 v8, v25, v31, v8
  v_dot2_f32_f16 v16, v26, v30, v16
  v_dot2_f32_f16 v16, v27, v31, v16
.LK_0006d0:
  s_bitcmp1_b32 s13, 1
  s_cbranch_scc0 .LK_00070c
  ds_load_b32 v30, v41 offset:256
  ds_load_b32 v31, v41 offset:272
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v9, v24, v30, v9
  v_dot2_f32_f16 v9, v25, v31, v9
  v_dot2_f32_f16 v17, v26, v30, v17
  v_dot2_f32_f16 v17, v27, v31, v17
.LK_00070c:
  s_bitcmp1_b32 s13, 2
  s_cbranch_scc0 .LK_000748
  ds_load_b32 v30, v41 offset:512
  ds_load_b32 v31, v41 offset:528
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v10, v24, v30, v10
  v_dot2_f32_f16 v10, v25, v31, v10
  v_dot2_f32_f16 v18, v26, v30, v18
  v_dot2_f32_f16 v18, v27, v31, v18
.LK_000748:
  s_bitcmp1_b32 s13, 3
  s_cbranch_scc0 .LK_000784
  ds_load_b32 v30, v41 offset:768
  ds_load_b32 v31, v41 offset:784
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v11, v24, v30, v11
  v_dot2_f32_f16 v11, v25, v31, v11
  v_dot2_f32_f16 v19, v26, v30, v19
  v_dot2_f32_f16 v19, v27, v31, v19
.LK_000784:
  s_bitcmp1_b32 s13, 4
  s_cbranch_scc0 .LK_0007c0
  ds_load_b32 v30, v41 offset:1024
  ds_load_b32 v31, v41 offset:1040
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v12, v24, v30, v12
  v_dot2_f32_f16 v12, v25, v31, v12
  v_dot2_f32_f16 v20, v26, v30, v20
  v_dot2_f32_f16 v20, v27, v31, v20
.LK_0007c0:
  s_bitcmp1_b32 s13, 5
  s_cbranch_scc0 .LK_0007fc
  ds_load_b32 v30, v41 offset:1280
  ds_load_b32 v31, v41 offset:1296
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v13, v24, v30, v13
  v_dot2_f32_f16 v13, v25, v31, v13
  v_dot2_f32_f16 v21, v26, v30, v21
  v_dot2_f32_f16 v21, v27, v31, v21
.LK_0007fc:
  s_bitcmp1_b32 s13, 6
  s_cbranch_scc0 .LK_000838
  ds_load_b32 v30, v41 offset:1536
  ds_load_b32 v31, v41 offset:1552
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v14, v24, v30, v14
  v_dot2_f32_f16 v14, v25, v31, v14
  v_dot2_f32_f16 v22, v26, v30, v22
  v_dot2_f32_f16 v22, v27, v31, v22
.LK_000838:
  s_bitcmp1_b32 s13, 7
  s_cbranch_scc0 .LK_000874
  ds_load_b32 v30, v41 offset:1792
  ds_load_b32 v31, v41 offset:1808
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v15, v24, v30, v15
  v_dot2_f32_f16 v15, v25, v31, v15
  v_dot2_f32_f16 v23, v26, v30, v23
  v_dot2_f32_f16 v23, v27, v31, v23
.LK_000874:
  v_add_nc_u32_e32 v41, 32, v41
  s_cmp_lt_u32 s27, 3
  s_cbranch_scc0 .LK_000888
  s_waitcnt vmcnt(1)
  s_branch .LK_00088c
.LK_000888:
  s_waitcnt vmcnt(0)
.LK_00088c:
  ds_bpermute_b32 v32, v3, v43
  ds_bpermute_b32 v33, v4, v43
  ds_bpermute_b32 v34, v44, v43
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s27, 3
  s_cbranch_scc0 .LK_0008c4
  global_load_b32 v43, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
.LK_0008c4:
  v_alignbit_b32 v28, v33, v32, v45.l
  v_alignbit_b32 v32, v34, v33, v45.l
  v_mov_b32_e32 v33, v28
  v_alignbit_b32 v24, v32, v33, s37
  v_alignbit_b32 v25, v32, v33, s38
  v_lshrrev_b32_e32 v26, s39, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_lo_u32 v24, v24, s32
  v_mul_lo_u32 v25, v25, s32
  v_mul_lo_u32 v26, v26, s32
  v_mul_lo_u32 v27, v27, s32
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  s_bitcmp1_b32 s13, 0
  s_cbranch_scc0 .LK_0009b8
  ds_load_b32 v30, v41
  ds_load_b32 v31, v41 offset:16
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v8, v24, v30, v8
  v_dot2_f32_f16 v8, v25, v31, v8
  v_dot2_f32_f16 v16, v26, v30, v16
  v_dot2_f32_f16 v16, v27, v31, v16
.LK_0009b8:
  s_bitcmp1_b32 s13, 1
  s_cbranch_scc0 .LK_0009f4
  ds_load_b32 v30, v41 offset:256
  ds_load_b32 v31, v41 offset:272
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v9, v24, v30, v9
  v_dot2_f32_f16 v9, v25, v31, v9
  v_dot2_f32_f16 v17, v26, v30, v17
  v_dot2_f32_f16 v17, v27, v31, v17
.LK_0009f4:
  s_bitcmp1_b32 s13, 2
  s_cbranch_scc0 .LK_000a30
  ds_load_b32 v30, v41 offset:512
  ds_load_b32 v31, v41 offset:528
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v10, v24, v30, v10
  v_dot2_f32_f16 v10, v25, v31, v10
  v_dot2_f32_f16 v18, v26, v30, v18
  v_dot2_f32_f16 v18, v27, v31, v18
.LK_000a30:
  s_bitcmp1_b32 s13, 3
  s_cbranch_scc0 .LK_000a6c
  ds_load_b32 v30, v41 offset:768
  ds_load_b32 v31, v41 offset:784
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v11, v24, v30, v11
  v_dot2_f32_f16 v11, v25, v31, v11
  v_dot2_f32_f16 v19, v26, v30, v19
  v_dot2_f32_f16 v19, v27, v31, v19
.LK_000a6c:
  s_bitcmp1_b32 s13, 4
  s_cbranch_scc0 .LK_000aa8
  ds_load_b32 v30, v41 offset:1024
  ds_load_b32 v31, v41 offset:1040
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v12, v24, v30, v12
  v_dot2_f32_f16 v12, v25, v31, v12
  v_dot2_f32_f16 v20, v26, v30, v20
  v_dot2_f32_f16 v20, v27, v31, v20
.LK_000aa8:
  s_bitcmp1_b32 s13, 5
  s_cbranch_scc0 .LK_000ae4
  ds_load_b32 v30, v41 offset:1280
  ds_load_b32 v31, v41 offset:1296
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v13, v24, v30, v13
  v_dot2_f32_f16 v13, v25, v31, v13
  v_dot2_f32_f16 v21, v26, v30, v21
  v_dot2_f32_f16 v21, v27, v31, v21
.LK_000ae4:
  s_bitcmp1_b32 s13, 6
  s_cbranch_scc0 .LK_000b20
  ds_load_b32 v30, v41 offset:1536
  ds_load_b32 v31, v41 offset:1552
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v14, v24, v30, v14
  v_dot2_f32_f16 v14, v25, v31, v14
  v_dot2_f32_f16 v22, v26, v30, v22
  v_dot2_f32_f16 v22, v27, v31, v22
.LK_000b20:
  s_bitcmp1_b32 s13, 7
  s_cbranch_scc0 .LK_000b5c
  ds_load_b32 v30, v41 offset:1792
  ds_load_b32 v31, v41 offset:1808
  s_waitcnt lgkmcnt(0)
  v_dot2_f32_f16 v15, v24, v30, v15
  v_dot2_f32_f16 v15, v25, v31, v15
  v_dot2_f32_f16 v23, v26, v30, v23
  v_dot2_f32_f16 v23, v27, v31, v23
.LK_000b5c:
  v_add_nc_u32_e32 v41, 32, v41
  s_add_u32 s27, s27, 1
  s_cmp_lt_u32 s27, 4
  s_cbranch_scc1 .LK_0005a0
  s_barrier
  s_add_u32 s26, s26, 1
  s_cmp_lt_u32 s26, s17
  s_cbranch_scc1 .LK_00030c
  s_branch .LK_00250c
.LK_000b84:
  s_load_b64 s[10:11], s[0:1], 0x8
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s66, s62, 2
  s_lshr_b32 s66, s14, s66
  s_and_b32 s66, s66, 15
  s_mul_i32 s21, s62, s47
  s_add_u32 s21, s21, s66
  s_lshl_b32 s66, s44, 2
  s_mul_i32 s21, s21, s66
  s_lshl_b32 s66, s16, 9
  s_add_u32 s21, s21, s66
  s_add_u32 s10, s10, s21
  s_addc_u32 s11, s11, 0
  s_lshl_b32 s21, s16, 8
  s_add_u32 s8, s8, s21
  s_addc_u32 s9, s9, 0
  s_sub_u32 s66, s41, 1
  s_lshl_b32 s64, s22, 1
  v_and_b32_e32 v28, 15, v1
  v_min_u32_e32 v28, s66, v28
  v_lshlrev_b32_e32 v15, 2, v28
  v_add_nc_u32_e32 v29, s22, v15
  v_cmp_le_u32_e32 vcc_lo, 16, v1
  v_cndmask_b32_e32 v15, v15, v29, vcc_lo
  v_add_nc_u32_e32 v13, 64, v3
  v_add_nc_u32_e32 v14, 64, v4
  s_lshl_b32 s63, s17, 2
  global_load_b32 v9, v15, s[6:7]
  s_add_u32 s6, s6, s64
  s_addc_u32 s7, s7, 0
  global_load_b32 v10, v15, s[6:7]
  s_add_u32 s6, s6, s64
  s_addc_u32 s7, s7, 0
  global_load_b32 v11, v15, s[6:7]
  s_add_u32 s6, s6, s64
  s_addc_u32 s7, s7, 0
  global_load_b32 v12, v15, s[6:7]
  s_add_u32 s6, s6, s64
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 4
  s_mov_b32 s65, 0
.LK_000c4c:
  s_add_u32 s66, s26, s16
  s_cmp_lt_u32 s66, s17
  s_cbranch_scc0 .LK_000ec0
  global_load_b128 v[24:27], v40, s[10:11]
  global_load_b64 v[28:29], v6, s[8:9]
  s_mov_b32 s21, 0x1000
  s_add_u32 s10, s10, s21
  s_addc_u32 s11, s11, 0
  s_mov_b32 s21, 0x800
  s_add_u32 s8, s8, s21
  s_addc_u32 s9, s9, 0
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
  v_add_nc_u32_e32 v32, s65, v7
  ds_store_b64 v32, v[28:29]
  s_waitcnt lgkmcnt(0)
.LK_000ec0:
  s_barrier
  s_sub_u32 s66, s17, s26
  s_cmp_lt_u32 s66, 8
  s_cbranch_scc1 .LK_000ed8
  s_mov_b32 s66, 8
.LK_000ed8:
  v_add_nc_u32_e32 v41, s65, v5
.LK_000edc:
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_000eec
  s_waitcnt vmcnt(3)
  s_branch .LK_000ef0
.LK_000eec:
  s_waitcnt vmcnt(0)
.LK_000ef0:
  ds_bpermute_b32 v32, v3, v9
  ds_bpermute_b32 v33, v4, v9
  ds_bpermute_b32 v21, v13, v9
  ds_bpermute_b32 v22, v14, v9
  ds_load_b32 v17, v41
  ds_load_b32 v18, v41 offset:16
  ds_load_b32 v19, v41 offset:32
  ds_load_b32 v20, v41 offset:48
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_000f54
  global_load_b32 v9, v15, s[6:7]
  s_add_u32 s6, s6, s64
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 1
.LK_000f54:
  v_alignbit_b32 v33, v33, v32, v45.l
  v_lshrrev_b32_e32 v24, s37, v33
  v_lshrrev_b32_e32 v25, s38, v33
  v_lshrrev_b32_e32 v26, s39, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v17 :: v_dual_dot2acc_f32_f16 v23, v27, v18
  v_dual_dot2acc_f32_f16 v8, v25, v18 :: v_dual_dot2acc_f32_f16 v23, v26, v17
  v_alignbit_b32 v33, v22, v21, v45.l
  v_lshrrev_b32_e32 v24, s37, v33
  v_lshrrev_b32_e32 v25, s38, v33
  v_lshrrev_b32_e32 v26, s39, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v19 :: v_dual_dot2acc_f32_f16 v23, v27, v20
  v_dual_dot2acc_f32_f16 v8, v25, v20 :: v_dual_dot2acc_f32_f16 v23, v26, v19
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_00110c
  s_waitcnt vmcnt(3)
  s_branch .LK_001110
.LK_00110c:
  s_waitcnt vmcnt(0)
.LK_001110:
  ds_bpermute_b32 v32, v3, v10
  ds_bpermute_b32 v33, v4, v10
  ds_bpermute_b32 v21, v13, v10
  ds_bpermute_b32 v22, v14, v10
  ds_load_b32 v17, v41 offset:64
  ds_load_b32 v18, v41 offset:80
  ds_load_b32 v19, v41 offset:96
  ds_load_b32 v20, v41 offset:112
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_001174
  global_load_b32 v10, v15, s[6:7]
  s_add_u32 s6, s6, s64
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 1
.LK_001174:
  v_alignbit_b32 v33, v33, v32, v45.l
  v_lshrrev_b32_e32 v24, s37, v33
  v_lshrrev_b32_e32 v25, s38, v33
  v_lshrrev_b32_e32 v26, s39, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v17 :: v_dual_dot2acc_f32_f16 v23, v27, v18
  v_dual_dot2acc_f32_f16 v8, v25, v18 :: v_dual_dot2acc_f32_f16 v23, v26, v17
  v_alignbit_b32 v33, v22, v21, v45.l
  v_lshrrev_b32_e32 v24, s37, v33
  v_lshrrev_b32_e32 v25, s38, v33
  v_lshrrev_b32_e32 v26, s39, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v19 :: v_dual_dot2acc_f32_f16 v23, v27, v20
  v_dual_dot2acc_f32_f16 v8, v25, v20 :: v_dual_dot2acc_f32_f16 v23, v26, v19
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_00132c
  s_waitcnt vmcnt(3)
  s_branch .LK_001330
.LK_00132c:
  s_waitcnt vmcnt(0)
.LK_001330:
  ds_bpermute_b32 v32, v3, v11
  ds_bpermute_b32 v33, v4, v11
  ds_bpermute_b32 v21, v13, v11
  ds_bpermute_b32 v22, v14, v11
  ds_load_b32 v17, v41 offset:128
  ds_load_b32 v18, v41 offset:144
  ds_load_b32 v19, v41 offset:160
  ds_load_b32 v20, v41 offset:176
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_001394
  global_load_b32 v11, v15, s[6:7]
  s_add_u32 s6, s6, s64
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 1
.LK_001394:
  v_alignbit_b32 v33, v33, v32, v45.l
  v_lshrrev_b32_e32 v24, s37, v33
  v_lshrrev_b32_e32 v25, s38, v33
  v_lshrrev_b32_e32 v26, s39, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v17 :: v_dual_dot2acc_f32_f16 v23, v27, v18
  v_dual_dot2acc_f32_f16 v8, v25, v18 :: v_dual_dot2acc_f32_f16 v23, v26, v17
  v_alignbit_b32 v33, v22, v21, v45.l
  v_lshrrev_b32_e32 v24, s37, v33
  v_lshrrev_b32_e32 v25, s38, v33
  v_lshrrev_b32_e32 v26, s39, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v19 :: v_dual_dot2acc_f32_f16 v23, v27, v20
  v_dual_dot2acc_f32_f16 v8, v25, v20 :: v_dual_dot2acc_f32_f16 v23, v26, v19
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_00154c
  s_waitcnt vmcnt(3)
  s_branch .LK_001550
.LK_00154c:
  s_waitcnt vmcnt(0)
.LK_001550:
  ds_bpermute_b32 v32, v3, v12
  ds_bpermute_b32 v33, v4, v12
  ds_bpermute_b32 v21, v13, v12
  ds_bpermute_b32 v22, v14, v12
  ds_load_b32 v17, v41 offset:192
  ds_load_b32 v18, v41 offset:208
  ds_load_b32 v19, v41 offset:224
  ds_load_b32 v20, v41 offset:240
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_0015b4
  global_load_b32 v12, v15, s[6:7]
  s_add_u32 s6, s6, s64
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 1
.LK_0015b4:
  v_alignbit_b32 v33, v33, v32, v45.l
  v_lshrrev_b32_e32 v24, s37, v33
  v_lshrrev_b32_e32 v25, s38, v33
  v_lshrrev_b32_e32 v26, s39, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v17 :: v_dual_dot2acc_f32_f16 v23, v27, v18
  v_dual_dot2acc_f32_f16 v8, v25, v18 :: v_dual_dot2acc_f32_f16 v23, v26, v17
  v_alignbit_b32 v33, v22, v21, v45.l
  v_lshrrev_b32_e32 v24, s37, v33
  v_lshrrev_b32_e32 v25, s38, v33
  v_lshrrev_b32_e32 v26, s39, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v19 :: v_dual_dot2acc_f32_f16 v23, v27, v20
  v_dual_dot2acc_f32_f16 v8, v25, v20 :: v_dual_dot2acc_f32_f16 v23, v26, v19
  v_add_nc_u32_e32 v41, s28, v41
  s_sub_u32 s66, s66, 1
  s_cmp_eq_u32 s66, 0
  s_cbranch_scc0 .LK_000edc
  s_mov_b32 s66, 0x800
  s_xor_b32 s65, s65, s66
  s_add_u32 s26, s26, 8
  s_cmp_lt_u32 s26, s17
  s_cbranch_scc1 .LK_000c4c
  s_barrier
  s_branch .LK_0024b0
.LK_001790:
  s_load_b64 s[10:11], s[0:1], 0x8
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s66, s62, 2
  s_lshr_b32 s66, s14, s66
  s_and_b32 s66, s66, 15
  s_mul_i32 s21, s62, s47
  s_add_u32 s21, s21, s66
  s_lshl_b32 s66, s44, 2
  s_mul_i32 s21, s21, s66
  s_lshl_b32 s66, s16, 9
  s_add_u32 s21, s21, s66
  s_add_u32 s10, s10, s21
  s_addc_u32 s11, s11, 0
  s_lshl_b32 s21, s16, 8
  s_add_u32 s8, s8, s21
  s_addc_u32 s9, s9, 0
  s_lshl_b32 s63, s17, 3
  global_load_b32 v9, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  global_load_b32 v10, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  global_load_b32 v11, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  global_load_b32 v12, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 4
  s_mov_b32 s65, 0
.LK_001830:
  s_add_u32 s66, s26, s16
  s_cmp_lt_u32 s66, s17
  s_cbranch_scc0 .LK_001aa4
  global_load_b128 v[24:27], v40, s[10:11]
  global_load_b64 v[28:29], v6, s[8:9]
  s_mov_b32 s21, 0x1000
  s_add_u32 s10, s10, s21
  s_addc_u32 s11, s11, 0
  s_mov_b32 s21, 0x800
  s_add_u32 s8, s8, s21
  s_addc_u32 s9, s9, 0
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
  v_add_nc_u32_e32 v32, s65, v7
  ds_store_b64 v32, v[28:29]
  s_waitcnt lgkmcnt(0)
.LK_001aa4:
  s_barrier
  s_sub_u32 s66, s17, s26
  s_cmp_lt_u32 s66, 8
  s_cbranch_scc1 .LK_001abc
  s_mov_b32 s66, 8
.LK_001abc:
  v_add_nc_u32_e32 v41, s65, v5
.LK_001ac0:
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_001ad0
  s_waitcnt vmcnt(3)
  s_branch .LK_001ad4
.LK_001ad0:
  s_waitcnt vmcnt(0)
.LK_001ad4:
  ds_bpermute_b32 v32, v3, v9
  ds_bpermute_b32 v33, v4, v9
  ds_load_b32 v17, v41
  ds_load_b32 v18, v41 offset:16
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_001b18
  global_load_b32 v9, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 1
.LK_001b18:
  v_alignbit_b32 v28, v33, v32, v45.l
  v_lshrrev_b32_e32 v32, v45, v33
  v_mov_b32_e32 v33, v28
  v_alignbit_b32 v24, v32, v33, 18
  v_lshrrev_b32_e32 v25, 12, v33
  v_lshrrev_b32_e32 v26, 6, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v17 :: v_dual_dot2acc_f32_f16 v23, v27, v18
  v_dual_dot2acc_f32_f16 v8, v25, v18 :: v_dual_dot2acc_f32_f16 v23, v26, v17
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_001c08
  s_waitcnt vmcnt(3)
  s_branch .LK_001c0c
.LK_001c08:
  s_waitcnt vmcnt(0)
.LK_001c0c:
  ds_bpermute_b32 v32, v3, v10
  ds_bpermute_b32 v33, v4, v10
  ds_load_b32 v17, v41 offset:32
  ds_load_b32 v18, v41 offset:48
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_001c50
  global_load_b32 v10, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 1
.LK_001c50:
  v_alignbit_b32 v28, v33, v32, v45.l
  v_lshrrev_b32_e32 v32, v45, v33
  v_mov_b32_e32 v33, v28
  v_alignbit_b32 v24, v32, v33, 18
  v_lshrrev_b32_e32 v25, 12, v33
  v_lshrrev_b32_e32 v26, 6, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v17 :: v_dual_dot2acc_f32_f16 v23, v27, v18
  v_dual_dot2acc_f32_f16 v8, v25, v18 :: v_dual_dot2acc_f32_f16 v23, v26, v17
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_001d40
  s_waitcnt vmcnt(3)
  s_branch .LK_001d44
.LK_001d40:
  s_waitcnt vmcnt(0)
.LK_001d44:
  ds_bpermute_b32 v32, v3, v11
  ds_bpermute_b32 v33, v4, v11
  ds_load_b32 v17, v41 offset:64
  ds_load_b32 v18, v41 offset:80
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_001d88
  global_load_b32 v11, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 1
.LK_001d88:
  v_alignbit_b32 v28, v33, v32, v45.l
  v_lshrrev_b32_e32 v32, v45, v33
  v_mov_b32_e32 v33, v28
  v_alignbit_b32 v24, v32, v33, 18
  v_lshrrev_b32_e32 v25, 12, v33
  v_lshrrev_b32_e32 v26, 6, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v17 :: v_dual_dot2acc_f32_f16 v23, v27, v18
  v_dual_dot2acc_f32_f16 v8, v25, v18 :: v_dual_dot2acc_f32_f16 v23, v26, v17
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_001e78
  s_waitcnt vmcnt(3)
  s_branch .LK_001e7c
.LK_001e78:
  s_waitcnt vmcnt(0)
.LK_001e7c:
  ds_bpermute_b32 v32, v3, v12
  ds_bpermute_b32 v33, v4, v12
  ds_load_b32 v17, v41 offset:96
  ds_load_b32 v18, v41 offset:112
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_001ec0
  global_load_b32 v12, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 1
.LK_001ec0:
  v_alignbit_b32 v28, v33, v32, v45.l
  v_lshrrev_b32_e32 v32, v45, v33
  v_mov_b32_e32 v33, v28
  v_alignbit_b32 v24, v32, v33, 18
  v_lshrrev_b32_e32 v25, 12, v33
  v_lshrrev_b32_e32 v26, 6, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v17 :: v_dual_dot2acc_f32_f16 v23, v27, v18
  v_dual_dot2acc_f32_f16 v8, v25, v18 :: v_dual_dot2acc_f32_f16 v23, v26, v17
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_001fb0
  s_waitcnt vmcnt(3)
  s_branch .LK_001fb4
.LK_001fb0:
  s_waitcnt vmcnt(0)
.LK_001fb4:
  ds_bpermute_b32 v32, v3, v9
  ds_bpermute_b32 v33, v4, v9
  ds_load_b32 v17, v41 offset:128
  ds_load_b32 v18, v41 offset:144
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_001ff8
  global_load_b32 v9, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 1
.LK_001ff8:
  v_alignbit_b32 v28, v33, v32, v45.l
  v_lshrrev_b32_e32 v32, v45, v33
  v_mov_b32_e32 v33, v28
  v_alignbit_b32 v24, v32, v33, 18
  v_lshrrev_b32_e32 v25, 12, v33
  v_lshrrev_b32_e32 v26, 6, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v17 :: v_dual_dot2acc_f32_f16 v23, v27, v18
  v_dual_dot2acc_f32_f16 v8, v25, v18 :: v_dual_dot2acc_f32_f16 v23, v26, v17
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_0020e8
  s_waitcnt vmcnt(3)
  s_branch .LK_0020ec
.LK_0020e8:
  s_waitcnt vmcnt(0)
.LK_0020ec:
  ds_bpermute_b32 v32, v3, v10
  ds_bpermute_b32 v33, v4, v10
  ds_load_b32 v17, v41 offset:160
  ds_load_b32 v18, v41 offset:176
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_002130
  global_load_b32 v10, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 1
.LK_002130:
  v_alignbit_b32 v28, v33, v32, v45.l
  v_lshrrev_b32_e32 v32, v45, v33
  v_mov_b32_e32 v33, v28
  v_alignbit_b32 v24, v32, v33, 18
  v_lshrrev_b32_e32 v25, 12, v33
  v_lshrrev_b32_e32 v26, 6, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v17 :: v_dual_dot2acc_f32_f16 v23, v27, v18
  v_dual_dot2acc_f32_f16 v8, v25, v18 :: v_dual_dot2acc_f32_f16 v23, v26, v17
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_002220
  s_waitcnt vmcnt(3)
  s_branch .LK_002224
.LK_002220:
  s_waitcnt vmcnt(0)
.LK_002224:
  ds_bpermute_b32 v32, v3, v11
  ds_bpermute_b32 v33, v4, v11
  ds_load_b32 v17, v41 offset:192
  ds_load_b32 v18, v41 offset:208
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_002268
  global_load_b32 v11, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 1
.LK_002268:
  v_alignbit_b32 v28, v33, v32, v45.l
  v_lshrrev_b32_e32 v32, v45, v33
  v_mov_b32_e32 v33, v28
  v_alignbit_b32 v24, v32, v33, 18
  v_lshrrev_b32_e32 v25, 12, v33
  v_lshrrev_b32_e32 v26, 6, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v17 :: v_dual_dot2acc_f32_f16 v23, v27, v18
  v_dual_dot2acc_f32_f16 v8, v25, v18 :: v_dual_dot2acc_f32_f16 v23, v26, v17
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_002358
  s_waitcnt vmcnt(3)
  s_branch .LK_00235c
.LK_002358:
  s_waitcnt vmcnt(0)
.LK_00235c:
  ds_bpermute_b32 v32, v3, v12
  ds_bpermute_b32 v33, v4, v12
  ds_load_b32 v17, v41 offset:224
  ds_load_b32 v18, v41 offset:240
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .LK_0023a0
  global_load_b32 v12, v2, s[6:7]
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s63, s63, 1
.LK_0023a0:
  v_alignbit_b32 v28, v33, v32, v45.l
  v_lshrrev_b32_e32 v32, v45, v33
  v_mov_b32_e32 v33, v28
  v_alignbit_b32 v24, v32, v33, 18
  v_lshrrev_b32_e32 v25, 12, v33
  v_lshrrev_b32_e32 v26, 6, v33
  v_and_b32_e32 v24, s36, v24
  v_and_b32_e32 v25, s36, v25
  v_and_b32_e32 v26, s36, v26
  v_and_b32_e32 v27, s36, v33
  v_mul_u32_u24_e32 v28, s68, v24
  v_mul_u32_u24_e32 v29, s68, v25
  v_mul_u32_u24_e32 v30, s68, v26
  v_mul_u32_u24_e32 v31, s68, v27
  v_mul_u32_u24_e32 v24, s67, v24
  v_mul_u32_u24_e32 v25, s67, v25
  v_mul_u32_u24_e32 v26, s67, v26
  v_mul_u32_u24_e32 v27, s67, v27
  v_lshl_add_u32 v24, v28, 16, v24
  v_lshl_add_u32 v25, v29, 16, v25
  v_lshl_add_u32 v26, v30, 16, v26
  v_lshl_add_u32 v27, v31, 16, v27
  v_alignbit_b32 v28, v24, v24, s33
  v_alignbit_b32 v29, v25, v25, s33
  v_alignbit_b32 v30, v26, v26, s33
  v_alignbit_b32 v31, v27, v27, s33
  v_and_b32_e32 v24, s34, v24
  v_and_b32_e32 v25, s34, v25
  v_and_b32_e32 v26, s34, v26
  v_and_b32_e32 v27, s34, v27
  v_and_b32_e32 v28, s35, v28
  v_and_b32_e32 v29, s35, v29
  v_and_b32_e32 v30, s35, v30
  v_and_b32_e32 v31, s35, v31
  v_add_f16_e32 v24.l, v24.l, v24.h
  v_add_f16_e32 v25.l, v25.l, v25.h
  v_add_f16_e32 v26.l, v26.l, v26.h
  v_add_f16_e32 v27.l, v27.l, v27.h
  v_add_f16_e32 v24.h, v28.l, v28.h
  v_add_f16_e32 v25.h, v29.l, v29.h
  v_add_f16_e32 v26.h, v30.l, v30.h
  v_add_f16_e32 v27.h, v31.l, v31.h
  v_dual_dot2acc_f32_f16 v8, v24, v17 :: v_dual_dot2acc_f32_f16 v23, v27, v18
  v_dual_dot2acc_f32_f16 v8, v25, v18 :: v_dual_dot2acc_f32_f16 v23, v26, v17
  v_add_nc_u32_e32 v41, s28, v41
  s_sub_u32 s66, s66, 1
  s_cmp_eq_u32 s66, 0
  s_cbranch_scc0 .LK_001ac0
  s_mov_b32 s66, 0x800
  s_xor_b32 s65, s65, s66
  s_add_u32 s26, s26, 8
  s_cmp_lt_u32 s26, s17
  s_cbranch_scc1 .LK_001830
  s_barrier
.LK_0024b0:
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v23, v23, v23 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v23, v23, v23 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v28, 3, v1
  v_cmp_eq_u32_e32 vcc_lo, 0, v28
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .LK_00272c
  v_lshrrev_b32_e32 v29, 2, v1
  s_lshl_b32 s21, s16, 4
  v_add_nc_u32_e32 v29, s21, v29
  v_lshlrev_b32_e32 v29, 2, v29
  s_lshl_b32 s66, s62, 9
  v_add_nc_u32_e32 v29, s66, v29
  ds_store_b32 v29, v8
  ds_store_b32 v29, v23 offset:32
  s_branch .LK_00272c
.LK_00250c:
  s_bitcmp1_b32 s13, 0
  s_cbranch_scc0 .LK_002534
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
.LK_002534:
  s_bitcmp1_b32 s13, 1
  s_cbranch_scc0 .LK_00255c
  v_add_f32_dpp v9, v9, v9 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
.LK_00255c:
  s_bitcmp1_b32 s13, 2
  s_cbranch_scc0 .LK_002584
  v_add_f32_dpp v10, v10, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
.LK_002584:
  s_bitcmp1_b32 s13, 3
  s_cbranch_scc0 .LK_0025ac
  v_add_f32_dpp v11, v11, v11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v19, v19, v19 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v11, v11, v11 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v19, v19, v19 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
.LK_0025ac:
  s_bitcmp1_b32 s13, 4
  s_cbranch_scc0 .LK_0025d4
  v_add_f32_dpp v12, v12, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v20, v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v20, v20, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
.LK_0025d4:
  s_bitcmp1_b32 s13, 5
  s_cbranch_scc0 .LK_0025fc
  v_add_f32_dpp v13, v13, v13 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v21, v21, v21 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v13, v13, v13 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v21, v21, v21 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
.LK_0025fc:
  s_bitcmp1_b32 s13, 6
  s_cbranch_scc0 .LK_002624
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v22, v22, v22 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v22, v22, v22 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
.LK_002624:
  s_bitcmp1_b32 s13, 7
  s_cbranch_scc0 .LK_00264c
  v_add_f32_dpp v15, v15, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v23, v23, v23 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v15, v15, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v23, v23, v23 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
.LK_00264c:
  v_and_b32_e32 v28, 3, v1
  v_cmp_eq_u32_e32 vcc_lo, 0, v28
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .LK_00272c
  v_lshrrev_b32_e32 v29, 2, v1
  s_lshl_b32 s21, s16, 4
  v_add_nc_u32_e32 v29, s21, v29
  v_lshlrev_b32_e32 v29, 2, v29
  s_bitcmp1_b32 s13, 0
  s_cbranch_scc0 .LK_002684
  ds_store_b32 v29, v8
  ds_store_b32 v29, v16 offset:32
.LK_002684:
  s_bitcmp1_b32 s13, 1
  s_cbranch_scc0 .LK_00269c
  ds_store_b32 v29, v9 offset:512
  ds_store_b32 v29, v17 offset:544
.LK_00269c:
  s_bitcmp1_b32 s13, 2
  s_cbranch_scc0 .LK_0026b4
  ds_store_b32 v29, v10 offset:1024
  ds_store_b32 v29, v18 offset:1056
.LK_0026b4:
  s_bitcmp1_b32 s13, 3
  s_cbranch_scc0 .LK_0026cc
  ds_store_b32 v29, v11 offset:1536
  ds_store_b32 v29, v19 offset:1568
.LK_0026cc:
  s_bitcmp1_b32 s13, 4
  s_cbranch_scc0 .LK_0026e4
  ds_store_b32 v29, v12 offset:2048
  ds_store_b32 v29, v20 offset:2080
.LK_0026e4:
  s_bitcmp1_b32 s13, 5
  s_cbranch_scc0 .LK_0026fc
  ds_store_b32 v29, v13 offset:2560
  ds_store_b32 v29, v21 offset:2592
.LK_0026fc:
  s_bitcmp1_b32 s13, 6
  s_cbranch_scc0 .LK_002714
  ds_store_b32 v29, v14 offset:3072
  ds_store_b32 v29, v22 offset:3104
.LK_002714:
  s_bitcmp1_b32 s13, 7
  s_cbranch_scc0 .LK_00272c
  ds_store_b32 v29, v15 offset:3584
  ds_store_b32 v29, v23 offset:3616
.LK_00272c:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_bitcmp1_b32 s13, s16
  s_cbranch_scc0 .LK_0029f0
  s_lshl_b32 s21, s16, 9
  v_add_nc_u32_e32 v29, s21, v40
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
  s_load_b64 s[54:55], s[0:1], 0x28
  s_load_b64 s[10:11], s[0:1], 0x10
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s21, s20, 3
  s_add_u32 s54, s54, s21
  s_addc_u32 s55, s55, 0
  s_load_b64 s[4:5], s[54:55], 0x0
  s_mul_i32 s21, s16, s47
  s_add_u32 s21, s21, s31
  s_lshl_b32 s21, s21, 2
  s_add_u32 s10, s10, s21
  s_addc_u32 s11, s11, 0
  s_load_b32 s21, s[10:11], 0x0
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s25, s15, 8
  s_add_u32 s4, s4, s25
  s_addc_u32 s5, s5, 0
  global_load_b64 v[28:29], v6, s[4:5]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v30, 16, v28
  v_lshrrev_b32_e32 v31, 16, v29
  v_cvt_f32_f16_e32 v28, v28.l
  v_cvt_f32_f16_e32 v30, v30.l
  v_cvt_f32_f16_e32 v29, v29.l
  v_cvt_f32_f16_e32 v31, v31.l
  v_mov_b32_e32 v32, s24
  v_mul_f32_e32 v32, s21, v32
  v_mul_f32_e32 v28, v32, v28
  v_mul_f32_e32 v30, v32, v30
  v_mul_f32_e32 v29, v32, v29
  v_mul_f32_e32 v31, v32, v31
  v_fmac_f32_e32 v36, v28, v24
  v_fmac_f32_e32 v37, v30, v25
  v_fmac_f32_e32 v38, v29, v26
  v_fmac_f32_e32 v39, v31, v27
.LK_0029f0:
  s_barrier
.LK_0029f8:
  s_add_u32 s20, s20, s48
  s_branch .LK_0000a4
.LK_002a00:
  s_cmp_lt_u32 s16, s46
  s_cbranch_scc0 .LK_002a40
  s_load_b64 s[4:5], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  s_mul_i32 s21, s52, s46
  s_add_u32 s21, s21, s16
  s_lshl_b32 s25, s45, 2
  s_mul_i32 s21, s21, s25
  s_lshl_b32 s25, s15, 9
  s_add_u32 s21, s21, s25
  s_add_u32 s4, s4, s21
  s_addc_u32 s5, s5, 0
  global_store_b128 v40, v[36:39], s[4:5]
.LK_002a40:
  s_endpgm
