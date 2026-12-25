; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_mov_b32 s3, s2
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[12:19], s[0:1], 0x20
  s_load_b256 s[36:43], s[0:1], 0x40
  s_waitcnt lgkmcnt(0)
  s_mul_i32 s44, s37, s36
  s_cmp_lt_u32 s3, s44
  s_cbranch_scc0 .LK_000ba4
  s_mov_b32 s45, 0
  s_mov_b32 s46, s3
.LK_000034:
  s_cmp_lt_u32 s46, s36
  s_cbranch_scc1 .LK_000048
  s_sub_u32 s46, s46, s36
  s_add_u32 s45, s45, 1
  s_branch .LK_000034
.LK_000048:
  s_lshl_b32 s46, s3, 2
  s_add_u32 s48, s8, s46
  s_addc_u32 s49, s9, 0
  s_load_b32 s2, s[48:49], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s20, s18
  s_mov_b32 s21, s19
  s_mov_b32 s33, s38
  s_mov_b32 s34, s39
  s_mov_b32 s35, s40
  s_mov_b32 s42, s41
  s_mov_b32 s50, s16
  s_mov_b32 s51, s17
  s_mov_b32 s52, s4
  s_mov_b32 s53, s5
  s_mov_b32 s54, s6
  s_mov_b32 s55, s7
  s_mov_b32 s6, s10
  s_mov_b32 s7, s11
  s_lshl_b32 s46, s21, 2
  s_mul_i32 s46, s45, s46
  s_add_u32 s8, s12, s46
  s_addc_u32 s9, s13, 0
  s_mov_b32 s10, s14
  s_mov_b32 s11, s15
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s16, v2
  s_lshr_b32 s17, s21, 7
  s_lshl_b32 s46, s2, 3
  s_add_u32 s46, s46, s16
  s_mov_b32 s47, 0xc0
  s_cmp_eq_u32 s42, 0
  s_cbranch_scc0 .LK_0000e8
  s_lshr_b32 s48, s20, 4
  s_mul_i32 s22, s48, s47
  s_mov_b32 s48, s46
  s_branch .LK_000108
.LK_0000e8:
  s_mov_b32 s22, 0x180
  s_lshr_b32 s48, s46, 1
  s_lshr_b32 s49, s21, 4
  s_mul_i32 s48, s48, s49
  s_lshl_b32 s48, s48, 1
  s_and_b32 s49, s46, 1
  s_or_b32 s48, s48, s49
.LK_000108:
  s_mul_hi_u32 s49, s48, s47
  s_mul_i32 s48, s48, s47
  s_add_u32 s6, s6, s48
  s_addc_u32 s7, s7, s49
  v_lshrrev_b32_e32 v28, 1, v1
  v_mul_u32_u24_e32 v29, 3, v28
  v_add_nc_u32_e32 v29, -1, v29
  v_lshlrev_b32_e32 v29, 2, v29
  v_cmp_eq_u32_e32 vcc_lo, 0, v28
  v_cndmask_b32_e32 v2, v29, v28, vcc_lo
  v_and_b32_e32 v3, 3, v1
  v_lshlrev_b32_e32 v3, 2, v3
  v_lshlrev_b32_e32 v4, 3, v1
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
  v_mov_b32_e32 v8, 0
  v_mov_b32_e32 v16, 0
  s_lshl_b32 s32, s17, 3
  global_load_b128 v[36:39], v2, s[6:7]
  s_load_b32 s19, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  global_load_b128 v[40:43], v2, s[6:7]
  s_load_b32 s30, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s32, s32, 2
  s_mov_b32 s26, 0
  s_mov_b32 s31, 0
.LK_0001d0:
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc0 .LK_000420
  global_load_b128 v[24:27], v6, s[8:9]
  global_load_b64 v[28:29], v4, s[10:11]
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
  v_add_nc_u32_e32 v32, s31, v4
  ds_store_b64 v32, v[28:29]
  s_waitcnt lgkmcnt(0)
.LK_000420:
  s_barrier
  s_add_u32 s8, s8, s29
  s_addc_u32 s9, s9, 0
  s_add_u32 s10, s10, s28
  s_addc_u32 s11, s11, 0
  v_add_nc_u32_e32 v0, s31, v3
  s_mov_b32 s27, 0
.LK_000440:
  ds_load_b32 v44, v0
  ds_load_b32 v45, v0 offset:16
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .LK_000460
  s_waitcnt vmcnt(1)
  s_branch .LK_000464
.LK_000460:
  s_waitcnt vmcnt(0)
.LK_000464:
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
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .LK_0004b4
  global_load_b128 v[36:39], v2, s[6:7]
.LK_0004b4:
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
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .LK_0005dc
  s_load_b32 s19, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s32, s32, 1
.LK_0005dc:
  v_dot2_f32_f16 v8, v24, v44, v8
  v_dot2_f32_f16 v8, v25, v45, v8
  v_dot2_f32_f16 v16, v26, v44, v16
  v_dot2_f32_f16 v16, v27, v45, v16
  ds_load_b32 v44, v0 offset:32
  ds_load_b32 v45, v0 offset:48
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .LK_00061c
  s_waitcnt vmcnt(1)
  s_branch .LK_000620
.LK_00061c:
  s_waitcnt vmcnt(0)
.LK_000620:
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
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .LK_000670
  global_load_b128 v[40:43], v2, s[6:7]
.LK_000670:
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
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .LK_000798
  s_load_b32 s30, s[6:7], 0xbc
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, 0
  s_sub_u32 s32, s32, 1
.LK_000798:
  v_dot2_f32_f16 v8, v24, v44, v8
  v_dot2_f32_f16 v8, v25, v45, v8
  v_dot2_f32_f16 v16, v26, v44, v16
  v_dot2_f32_f16 v16, v27, v45, v16
  v_add_nc_u32_e32 v0, 64, v0
  s_add_u32 s27, s27, 1
  s_cmp_lt_u32 s27, 4
  s_cbranch_scc1 .LK_000440
  s_mov_b32 s48, 0x800
  s_xor_b32 s31, s31, s48
  s_add_u32 s26, s26, 1
  s_cmp_lt_u32 s26, s17
  s_cbranch_scc1 .LK_0001d0
  s_barrier
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v28, 3, v1
  v_cmp_eq_u32_e32 vcc_lo, 0, v28
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_000838
  v_lshrrev_b32_e32 v29, 2, v1
  s_lshl_b32 s49, s16, 4
  v_add_nc_u32_e32 v29, s49, v29
  v_lshlrev_b32_e32 v29, 2, v29
  ds_store_b32 v29, v8
  ds_store_b32 v29, v16 offset:32
.LK_000838:
  s_mov_b32 exec_lo, s48
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc0 .LK_000ba4
  ds_load_b32 v24, v6
  ds_load_b32 v25, v6 offset:4
  ds_load_b32 v26, v6 offset:8
  ds_load_b32 v27, v6 offset:12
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
  s_lshl_b32 s48, s2, 8
  s_add_u32 s50, s50, s48
  s_addc_u32 s51, s51, 0
  global_load_b64 v[28:29], v4, s[50:51]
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
  s_lshl_b32 s48, s2, 7
  v_lshlrev_b32_e32 v20, 2, v1
  v_add_nc_u32_e32 v20, s48, v20
  v_mov_b32_e32 v33, v24
  v_mov_b32_e32 v34, v20
  v_add_nc_u32_e32 v20, 1, v20
  v_cmp_gt_f32_e32 vcc_lo, v25, v33
  v_cndmask_b32_e32 v33, v33, v25, vcc_lo
  v_cndmask_b32_e32 v34, v34, v20, vcc_lo
  v_add_nc_u32_e32 v20, 1, v20
  v_cmp_gt_f32_e32 vcc_lo, v26, v33
  v_cndmask_b32_e32 v33, v33, v26, vcc_lo
  v_cndmask_b32_e32 v34, v34, v20, vcc_lo
  v_add_nc_u32_e32 v20, 1, v20
  v_cmp_gt_f32_e32 vcc_lo, v27, v33
  v_cndmask_b32_e32 v33, v33, v27, vcc_lo
  v_cndmask_b32_e32 v34, v34, v20, vcc_lo
  v_mov_b32_dpp v28, v33 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32 vcc_lo, v28, v33
  v_cndmask_b32_e32 v33, v33, v28, vcc_lo
  v_cndmask_b32_e32 v34, v34, v29, vcc_lo
  v_mov_b32_dpp v28, v33 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32 vcc_lo, v28, v33
  v_cndmask_b32_e32 v33, v33, v28, vcc_lo
  v_cndmask_b32_e32 v34, v34, v29, vcc_lo
  v_mov_b32_dpp v28, v33 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32 vcc_lo, v28, v33
  v_cndmask_b32_e32 v33, v33, v28, vcc_lo
  v_cndmask_b32_e32 v34, v34, v29, vcc_lo
  v_mov_b32_dpp v28, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32 vcc_lo, v28, v33
  v_cndmask_b32_e32 v33, v33, v28, vcc_lo
  v_cndmask_b32_e32 v34, v34, v29, vcc_lo
  ds_bpermute_b32 v28, v7, v33
  ds_bpermute_b32 v29, v7, v34
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32 vcc_lo, v28, v33
  v_cndmask_b32_e32 v33, v33, v28, vcc_lo
  v_cndmask_b32_e32 v34, v34, v29, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_000ba4
  s_lshl_b32 s49, s3, 2
  v_mov_b32_e32 v20, s49
  global_store_b32 v20, v33, s[52:53]
  global_store_b32 v20, v34, s[54:55]
.LK_000ba4:
  s_endpgm
