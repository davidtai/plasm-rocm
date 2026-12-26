; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s15, s12, 7
  s_lshr_b32 s16, s13, 7
  s_cmp_lt_u32 s2, s15
  s_cbranch_scc0 .LK_002840
  s_mov_b32 s17, 0x1100
  s_mul_i32 s18, s2, s16
  s_mul_hi_u32 s20, s18, s17
  s_mul_i32 s18, s18, s17
  s_add_u32 s8, s8, s18
  s_addc_u32 s9, s9, s20
  v_and_b32_e32 v45, 31, v0
  v_lshrrev_b32_e32 v46, 5, v0
  v_readfirstlane_b32 s21, v46
  v_lshlrev_b32_e32 v1, 4, v0
  v_lshlrev_b32_e32 v2, 1, v0
  v_lshlrev_b32_e32 v43, 2, v0
  v_xor_b32_e32 v42, 16, v45
  v_lshlrev_b32_e32 v42, 2, v42
  v_mov_b32_e32 v44, 0
  s_mul_i32 s22, s21, 40
  v_lshrrev_b32_e32 v47, 2, v45
  v_lshlrev_b32_e32 v47, 2, v47
  v_add_nc_u32_e32 v47, 8, v47
  v_add_nc_u32_e32 v47, s22, v47
  v_mov_b32_e32 v8, 0
  v_mov_b32_e32 v9, 0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v12, 0
  v_mov_b32_e32 v13, 0
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v15, 0
  v_mov_b32_e32 v26, 0xbfc00000
  s_mov_b32 s19, 0x3030303
  s_mov_b32 s23, 0x7fffffff
  s_mov_b32 s24, 0x3c010204
  s_mov_b32 s25, 0x42fe0000
  s_mov_b32 s26, 0xc2fe0000
  s_mov_b32 s27, 0x1100
  s_lshl_b32 s28, s13, 2
  s_mov_b32 s29, 0x200
  s_mov_b32 s36, 0xff
  s_mov_b32 s30, 0
  s_cmp_eq_u32 s14, 1
  s_cbranch_scc0 .LK_00052c
  global_load_b32 v25, v43, s[10:11]
  s_add_u32 s10, s10, s29
  s_addc_u32 s11, s11, 0
  global_load_u16 v27, v2, s[8:9]
  global_load_b128 v[4:7], v1, s[8:9] offset:256
  global_load_b128 v[28:31], v1, s[8:9] offset:2304
.LK_00012c:
  s_waitcnt vmcnt(3)
  v_mov_b32_e32 v16, v25
  v_and_b32_e32 v17, s23, v16
  v_max_f32_dpp v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v19, v42, v17
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v17, v17, v19
  v_mov_b32_e32 v18, v16
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v19, 64
  ds_bpermute_b32 v19, v19, v18
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v19, s24, v17
  v_rcp_f32_e32 v20, v19
  v_mov_b32_e32 v21, 0
  v_cmp_lt_f32_e32 vcc_lo, 0, v17
  v_cndmask_b32_e32 v20, v21, v20, vcc_lo
  v_mul_f32_e32 v20, v16, v20
  v_rndne_f32_e32 v20, v20
  v_min_f32_e32 v20, s25, v20
  v_max_f32_e32 v20, s26, v20
  v_cvt_i32_f32_e32 v20, v20
  v_and_b32_e32 v20, s36, v20
  v_mov_b32_dpp v21, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_mov_b32_dpp v21, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 16, v21
  v_or_b32_e32 v20, v20, v21
  v_and_b32_e32 v21, 3, v45
  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v47, v20
  s_mov_b32 exec_lo, s35
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  v_mov_b32_e32 v22, s22
  ds_store_b32 v22, v19
  ds_store_b32 v22, v18 offset:4
  s_mov_b32 exec_lo, s35
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_waitcnt vmcnt(1)
  v_cvt_f32_f16_e32 v3, v27.l
  v_and_b32_e32 v16, s19, v4
  v_lshrrev_b32_e32 v17, 2, v4
  v_lshrrev_b32_e32 v18, 4, v4
  v_lshrrev_b32_e32 v19, 6, v4
  v_and_b32_e32 v17, s19, v17
  v_and_b32_e32 v18, s19, v18
  v_and_b32_e32 v19, s19, v19
  v_and_b32_e32 v20, s19, v5
  v_lshrrev_b32_e32 v21, 2, v5
  v_lshrrev_b32_e32 v22, 4, v5
  v_lshrrev_b32_e32 v23, 6, v5
  v_and_b32_e32 v21, s19, v21
  v_and_b32_e32 v22, s19, v22
  v_and_b32_e32 v23, s19, v23
  ds_load_b64 v[40:41], v44
  ds_load_b128 v[32:35], v44 offset:8
  ds_load_b128 v[36:39], v44 offset:24
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v8, v3, v24
  v_and_b32_e32 v16, s19, v6
  v_lshrrev_b32_e32 v17, 2, v6
  v_lshrrev_b32_e32 v18, 4, v6
  v_lshrrev_b32_e32 v19, 6, v6
  v_and_b32_e32 v17, s19, v17
  v_and_b32_e32 v18, s19, v18
  v_and_b32_e32 v19, s19, v19
  v_and_b32_e32 v20, s19, v7
  v_lshrrev_b32_e32 v21, 2, v7
  v_lshrrev_b32_e32 v22, 4, v7
  v_lshrrev_b32_e32 v23, 6, v7
  v_and_b32_e32 v21, s19, v21
  v_and_b32_e32 v22, s19, v22
  v_and_b32_e32 v23, s19, v23
  ds_load_b64 v[40:41], v44 offset:40
  ds_load_b128 v[32:35], v44 offset:48
  ds_load_b128 v[36:39], v44 offset:64
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v8, v3, v24
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v16, s19, v28
  v_lshrrev_b32_e32 v17, 2, v28
  v_lshrrev_b32_e32 v18, 4, v28
  v_lshrrev_b32_e32 v19, 6, v28
  v_and_b32_e32 v17, s19, v17
  v_and_b32_e32 v18, s19, v18
  v_and_b32_e32 v19, s19, v19
  v_and_b32_e32 v20, s19, v29
  v_lshrrev_b32_e32 v21, 2, v29
  v_lshrrev_b32_e32 v22, 4, v29
  v_lshrrev_b32_e32 v23, 6, v29
  v_and_b32_e32 v21, s19, v21
  v_and_b32_e32 v22, s19, v22
  v_and_b32_e32 v23, s19, v23
  ds_load_b64 v[40:41], v44 offset:80
  ds_load_b128 v[32:35], v44 offset:88
  ds_load_b128 v[36:39], v44 offset:104
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v8, v3, v24
  v_and_b32_e32 v16, s19, v30
  v_lshrrev_b32_e32 v17, 2, v30
  v_lshrrev_b32_e32 v18, 4, v30
  v_lshrrev_b32_e32 v19, 6, v30
  v_and_b32_e32 v17, s19, v17
  v_and_b32_e32 v18, s19, v18
  v_and_b32_e32 v19, s19, v19
  v_and_b32_e32 v20, s19, v31
  v_lshrrev_b32_e32 v21, 2, v31
  v_lshrrev_b32_e32 v22, 4, v31
  v_lshrrev_b32_e32 v23, 6, v31
  v_and_b32_e32 v21, s19, v21
  v_and_b32_e32 v22, s19, v22
  v_and_b32_e32 v23, s19, v23
  s_add_u32 s30, s30, 1
  s_cmp_lt_u32 s30, s16
  s_cbranch_scc0 .LK_0004ac
  global_load_b32 v25, v43, s[10:11]
  s_add_u32 s10, s10, s29
  s_addc_u32 s11, s11, 0
  s_add_u32 s8, s8, s27
  s_addc_u32 s9, s9, 0
  global_load_u16 v27, v2, s[8:9]
  global_load_b128 v[4:7], v1, s[8:9] offset:256
  global_load_b128 v[28:31], v1, s[8:9] offset:2304
.LK_0004ac:
  ds_load_b64 v[40:41], v44 offset:120
  ds_load_b128 v[32:35], v44 offset:128
  ds_load_b128 v[36:39], v44 offset:144
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v8, v3, v24
  s_cmp_lt_u32 s30, s16
  s_cbranch_scc0 .LK_001d9c
  s_barrier
  s_branch .LK_00012c
.LK_00052c:
  s_mov_b32 s32, s10
  s_mov_b32 s33, s11
  s_cmp_lt_u32 0, s14
  s_cbranch_scc0 .LK_000614
  global_load_b32 v32, v43, s[32:33]
  s_add_u32 s32, s32, s28
  s_addc_u32 s33, s33, 0
  s_cmp_lt_u32 1, s14
  s_cbranch_scc0 .LK_000614
  global_load_b32 v33, v43, s[32:33]
  s_add_u32 s32, s32, s28
  s_addc_u32 s33, s33, 0
  s_cmp_lt_u32 2, s14
  s_cbranch_scc0 .LK_000614
  global_load_b32 v34, v43, s[32:33]
  s_add_u32 s32, s32, s28
  s_addc_u32 s33, s33, 0
  s_cmp_lt_u32 3, s14
  s_cbranch_scc0 .LK_000614
  global_load_b32 v35, v43, s[32:33]
  s_add_u32 s32, s32, s28
  s_addc_u32 s33, s33, 0
  s_cmp_lt_u32 4, s14
  s_cbranch_scc0 .LK_000614
  global_load_b32 v36, v43, s[32:33]
  s_add_u32 s32, s32, s28
  s_addc_u32 s33, s33, 0
  s_cmp_lt_u32 5, s14
  s_cbranch_scc0 .LK_000614
  global_load_b32 v37, v43, s[32:33]
  s_add_u32 s32, s32, s28
  s_addc_u32 s33, s33, 0
  s_cmp_lt_u32 6, s14
  s_cbranch_scc0 .LK_000614
  global_load_b32 v38, v43, s[32:33]
  s_add_u32 s32, s32, s28
  s_addc_u32 s33, s33, 0
  s_cmp_lt_u32 7, s14
  s_cbranch_scc0 .LK_000614
  global_load_b32 v39, v43, s[32:33]
  s_add_u32 s32, s32, s28
  s_addc_u32 s33, s33, 0
.LK_000614:
  global_load_u16 v27, v2, s[8:9]
  global_load_b128 v[4:7], v1, s[8:9] offset:256
  global_load_b128 v[28:31], v1, s[8:9] offset:2304
  s_add_u32 s8, s8, s27
  s_addc_u32 s9, s9, 0
  s_add_u32 s10, s10, s29
  s_addc_u32 s11, s11, 0
  s_waitcnt vmcnt(3)
  s_cmp_lt_u32 0, s14
  s_cbranch_scc0 .LK_000e2c
  v_mov_b32_e32 v16, v32
  v_and_b32_e32 v17, s23, v16
  v_max_f32_dpp v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v19, v42, v17
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v17, v17, v19
  v_mov_b32_e32 v18, v16
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v19, 64
  ds_bpermute_b32 v19, v19, v18
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v19, s24, v17
  v_rcp_f32_e32 v20, v19
  v_mov_b32_e32 v21, 0
  v_cmp_lt_f32_e32 vcc_lo, 0, v17
  v_cndmask_b32_e32 v20, v21, v20, vcc_lo
  v_mul_f32_e32 v20, v16, v20
  v_rndne_f32_e32 v20, v20
  v_min_f32_e32 v20, s25, v20
  v_max_f32_e32 v20, s26, v20
  v_cvt_i32_f32_e32 v20, v20
  v_and_b32_e32 v20, s36, v20
  v_mov_b32_dpp v21, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_mov_b32_dpp v21, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 16, v21
  v_or_b32_e32 v20, v20, v21
  v_and_b32_e32 v21, 3, v45
  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v47, v20
  s_mov_b32 exec_lo, s35
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  v_mov_b32_e32 v22, s22
  ds_store_b32 v22, v19
  ds_store_b32 v22, v18 offset:4
  s_mov_b32 exec_lo, s35
  s_cmp_lt_u32 1, s14
  s_cbranch_scc0 .LK_000e2c
  v_mov_b32_e32 v16, v33
  v_and_b32_e32 v17, s23, v16
  v_max_f32_dpp v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v19, v42, v17
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v17, v17, v19
  v_mov_b32_e32 v18, v16
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v19, 64
  ds_bpermute_b32 v19, v19, v18
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v19, s24, v17
  v_rcp_f32_e32 v20, v19
  v_mov_b32_e32 v21, 0
  v_cmp_lt_f32_e32 vcc_lo, 0, v17
  v_cndmask_b32_e32 v20, v21, v20, vcc_lo
  v_mul_f32_e32 v20, v16, v20
  v_rndne_f32_e32 v20, v20
  v_min_f32_e32 v20, s25, v20
  v_max_f32_e32 v20, s26, v20
  v_cvt_i32_f32_e32 v20, v20
  v_and_b32_e32 v20, s36, v20
  v_mov_b32_dpp v21, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_mov_b32_dpp v21, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 16, v21
  v_or_b32_e32 v20, v20, v21
  v_and_b32_e32 v21, 3, v45
  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v47, v20 offset:160
  s_mov_b32 exec_lo, s35
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  v_mov_b32_e32 v22, s22
  ds_store_b32 v22, v19 offset:160
  ds_store_b32 v22, v18 offset:164
  s_mov_b32 exec_lo, s35
  s_cmp_lt_u32 2, s14
  s_cbranch_scc0 .LK_000e2c
  v_mov_b32_e32 v16, v34
  v_and_b32_e32 v17, s23, v16
  v_max_f32_dpp v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v19, v42, v17
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v17, v17, v19
  v_mov_b32_e32 v18, v16
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v19, 64
  ds_bpermute_b32 v19, v19, v18
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v19, s24, v17
  v_rcp_f32_e32 v20, v19
  v_mov_b32_e32 v21, 0
  v_cmp_lt_f32_e32 vcc_lo, 0, v17
  v_cndmask_b32_e32 v20, v21, v20, vcc_lo
  v_mul_f32_e32 v20, v16, v20
  v_rndne_f32_e32 v20, v20
  v_min_f32_e32 v20, s25, v20
  v_max_f32_e32 v20, s26, v20
  v_cvt_i32_f32_e32 v20, v20
  v_and_b32_e32 v20, s36, v20
  v_mov_b32_dpp v21, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_mov_b32_dpp v21, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 16, v21
  v_or_b32_e32 v20, v20, v21
  v_and_b32_e32 v21, 3, v45
  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v47, v20 offset:320
  s_mov_b32 exec_lo, s35
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  v_mov_b32_e32 v22, s22
  ds_store_b32 v22, v19 offset:320
  ds_store_b32 v22, v18 offset:324
  s_mov_b32 exec_lo, s35
  s_cmp_lt_u32 3, s14
  s_cbranch_scc0 .LK_000e2c
  v_mov_b32_e32 v16, v35
  v_and_b32_e32 v17, s23, v16
  v_max_f32_dpp v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v19, v42, v17
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v17, v17, v19
  v_mov_b32_e32 v18, v16
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v19, 64
  ds_bpermute_b32 v19, v19, v18
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v19, s24, v17
  v_rcp_f32_e32 v20, v19
  v_mov_b32_e32 v21, 0
  v_cmp_lt_f32_e32 vcc_lo, 0, v17
  v_cndmask_b32_e32 v20, v21, v20, vcc_lo
  v_mul_f32_e32 v20, v16, v20
  v_rndne_f32_e32 v20, v20
  v_min_f32_e32 v20, s25, v20
  v_max_f32_e32 v20, s26, v20
  v_cvt_i32_f32_e32 v20, v20
  v_and_b32_e32 v20, s36, v20
  v_mov_b32_dpp v21, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_mov_b32_dpp v21, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 16, v21
  v_or_b32_e32 v20, v20, v21
  v_and_b32_e32 v21, 3, v45
  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v47, v20 offset:480
  s_mov_b32 exec_lo, s35
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  v_mov_b32_e32 v22, s22
  ds_store_b32 v22, v19 offset:480
  ds_store_b32 v22, v18 offset:484
  s_mov_b32 exec_lo, s35
  s_cmp_lt_u32 4, s14
  s_cbranch_scc0 .LK_000e2c
  v_mov_b32_e32 v16, v36
  v_and_b32_e32 v17, s23, v16
  v_max_f32_dpp v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v19, v42, v17
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v17, v17, v19
  v_mov_b32_e32 v18, v16
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v19, 64
  ds_bpermute_b32 v19, v19, v18
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v19, s24, v17
  v_rcp_f32_e32 v20, v19
  v_mov_b32_e32 v21, 0
  v_cmp_lt_f32_e32 vcc_lo, 0, v17
  v_cndmask_b32_e32 v20, v21, v20, vcc_lo
  v_mul_f32_e32 v20, v16, v20
  v_rndne_f32_e32 v20, v20
  v_min_f32_e32 v20, s25, v20
  v_max_f32_e32 v20, s26, v20
  v_cvt_i32_f32_e32 v20, v20
  v_and_b32_e32 v20, s36, v20
  v_mov_b32_dpp v21, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_mov_b32_dpp v21, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 16, v21
  v_or_b32_e32 v20, v20, v21
  v_and_b32_e32 v21, 3, v45
  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v47, v20 offset:640
  s_mov_b32 exec_lo, s35
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  v_mov_b32_e32 v22, s22
  ds_store_b32 v22, v19 offset:640
  ds_store_b32 v22, v18 offset:644
  s_mov_b32 exec_lo, s35
  s_cmp_lt_u32 5, s14
  s_cbranch_scc0 .LK_000e2c
  v_mov_b32_e32 v16, v37
  v_and_b32_e32 v17, s23, v16
  v_max_f32_dpp v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v19, v42, v17
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v17, v17, v19
  v_mov_b32_e32 v18, v16
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v19, 64
  ds_bpermute_b32 v19, v19, v18
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v19, s24, v17
  v_rcp_f32_e32 v20, v19
  v_mov_b32_e32 v21, 0
  v_cmp_lt_f32_e32 vcc_lo, 0, v17
  v_cndmask_b32_e32 v20, v21, v20, vcc_lo
  v_mul_f32_e32 v20, v16, v20
  v_rndne_f32_e32 v20, v20
  v_min_f32_e32 v20, s25, v20
  v_max_f32_e32 v20, s26, v20
  v_cvt_i32_f32_e32 v20, v20
  v_and_b32_e32 v20, s36, v20
  v_mov_b32_dpp v21, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_mov_b32_dpp v21, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 16, v21
  v_or_b32_e32 v20, v20, v21
  v_and_b32_e32 v21, 3, v45
  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v47, v20 offset:800
  s_mov_b32 exec_lo, s35
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  v_mov_b32_e32 v22, s22
  ds_store_b32 v22, v19 offset:800
  ds_store_b32 v22, v18 offset:804
  s_mov_b32 exec_lo, s35
  s_cmp_lt_u32 6, s14
  s_cbranch_scc0 .LK_000e2c
  v_mov_b32_e32 v16, v38
  v_and_b32_e32 v17, s23, v16
  v_max_f32_dpp v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v19, v42, v17
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v17, v17, v19
  v_mov_b32_e32 v18, v16
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v19, 64
  ds_bpermute_b32 v19, v19, v18
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v19, s24, v17
  v_rcp_f32_e32 v20, v19
  v_mov_b32_e32 v21, 0
  v_cmp_lt_f32_e32 vcc_lo, 0, v17
  v_cndmask_b32_e32 v20, v21, v20, vcc_lo
  v_mul_f32_e32 v20, v16, v20
  v_rndne_f32_e32 v20, v20
  v_min_f32_e32 v20, s25, v20
  v_max_f32_e32 v20, s26, v20
  v_cvt_i32_f32_e32 v20, v20
  v_and_b32_e32 v20, s36, v20
  v_mov_b32_dpp v21, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_mov_b32_dpp v21, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 16, v21
  v_or_b32_e32 v20, v20, v21
  v_and_b32_e32 v21, 3, v45
  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v47, v20 offset:960
  s_mov_b32 exec_lo, s35
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  v_mov_b32_e32 v22, s22
  ds_store_b32 v22, v19 offset:960
  ds_store_b32 v22, v18 offset:964
  s_mov_b32 exec_lo, s35
  s_cmp_lt_u32 7, s14
  s_cbranch_scc0 .LK_000e2c
  v_mov_b32_e32 v16, v39
  v_and_b32_e32 v17, s23, v16
  v_max_f32_dpp v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v19, v42, v17
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v17, v17, v19
  v_mov_b32_e32 v18, v16
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v19, 64
  ds_bpermute_b32 v19, v19, v18
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v19, s24, v17
  v_rcp_f32_e32 v20, v19
  v_mov_b32_e32 v21, 0
  v_cmp_lt_f32_e32 vcc_lo, 0, v17
  v_cndmask_b32_e32 v20, v21, v20, vcc_lo
  v_mul_f32_e32 v20, v16, v20
  v_rndne_f32_e32 v20, v20
  v_min_f32_e32 v20, s25, v20
  v_max_f32_e32 v20, s26, v20
  v_cvt_i32_f32_e32 v20, v20
  v_and_b32_e32 v20, s36, v20
  v_mov_b32_dpp v21, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_mov_b32_dpp v21, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_lshlrev_b32_e32 v21, 16, v21
  v_or_b32_e32 v20, v20, v21
  v_and_b32_e32 v21, 3, v45
  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v47, v20 offset:1120
  s_mov_b32 exec_lo, s35
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  v_mov_b32_e32 v22, s22
  ds_store_b32 v22, v19 offset:1120
  ds_store_b32 v22, v18 offset:1124
  s_mov_b32 exec_lo, s35
.LK_000e2c:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_waitcnt vmcnt(1)
  v_cvt_f32_f16_e32 v3, v27.l
  v_and_b32_e32 v16, s19, v4
  v_lshrrev_b32_e32 v17, 2, v4
  v_lshrrev_b32_e32 v18, 4, v4
  v_lshrrev_b32_e32 v19, 6, v4
  v_and_b32_e32 v17, s19, v17
  v_and_b32_e32 v18, s19, v18
  v_and_b32_e32 v19, s19, v19
  v_and_b32_e32 v20, s19, v5
  v_lshrrev_b32_e32 v21, 2, v5
  v_lshrrev_b32_e32 v22, 4, v5
  v_lshrrev_b32_e32 v23, 6, v5
  v_and_b32_e32 v21, s19, v21
  v_and_b32_e32 v22, s19, v22
  v_and_b32_e32 v23, s19, v23
  ds_load_b64 v[40:41], v44
  ds_load_b128 v[32:35], v44 offset:8
  ds_load_b128 v[36:39], v44 offset:24
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v8, v3, v24
  s_cmp_eq_u32 s14, 1
  s_cbranch_scc1 .LK_001210
  ds_load_b64 v[40:41], v44 offset:160
  ds_load_b128 v[32:35], v44 offset:168
  ds_load_b128 v[36:39], v44 offset:184
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v9, v3, v24
  s_cmp_lt_u32 2, s14
  s_cbranch_scc0 .LK_001210
  ds_load_b64 v[40:41], v44 offset:320
  ds_load_b128 v[32:35], v44 offset:328
  ds_load_b128 v[36:39], v44 offset:344
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v10, v3, v24
  s_cmp_lt_u32 3, s14
  s_cbranch_scc0 .LK_001210
  ds_load_b64 v[40:41], v44 offset:480
  ds_load_b128 v[32:35], v44 offset:488
  ds_load_b128 v[36:39], v44 offset:504
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v11, v3, v24
  s_cmp_lt_u32 4, s14
  s_cbranch_scc0 .LK_001210
  ds_load_b64 v[40:41], v44 offset:640
  ds_load_b128 v[32:35], v44 offset:648
  ds_load_b128 v[36:39], v44 offset:664
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v12, v3, v24
  s_cmp_lt_u32 5, s14
  s_cbranch_scc0 .LK_001210
  ds_load_b64 v[40:41], v44 offset:800
  ds_load_b128 v[32:35], v44 offset:808
  ds_load_b128 v[36:39], v44 offset:824
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v13, v3, v24
  s_cmp_lt_u32 6, s14
  s_cbranch_scc0 .LK_001210
  ds_load_b64 v[40:41], v44 offset:960
  ds_load_b128 v[32:35], v44 offset:968
  ds_load_b128 v[36:39], v44 offset:984
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v14, v3, v24
  s_cmp_lt_u32 7, s14
  s_cbranch_scc0 .LK_001210
  ds_load_b64 v[40:41], v44 offset:1120
  ds_load_b128 v[32:35], v44 offset:1128
  ds_load_b128 v[36:39], v44 offset:1144
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v15, v3, v24
.LK_001210:
  v_and_b32_e32 v16, s19, v6
  v_lshrrev_b32_e32 v17, 2, v6
  v_lshrrev_b32_e32 v18, 4, v6
  v_lshrrev_b32_e32 v19, 6, v6
  v_and_b32_e32 v17, s19, v17
  v_and_b32_e32 v18, s19, v18
  v_and_b32_e32 v19, s19, v19
  v_and_b32_e32 v20, s19, v7
  v_lshrrev_b32_e32 v21, 2, v7
  v_lshrrev_b32_e32 v22, 4, v7
  v_lshrrev_b32_e32 v23, 6, v7
  v_and_b32_e32 v21, s19, v21
  v_and_b32_e32 v22, s19, v22
  v_and_b32_e32 v23, s19, v23
  ds_load_b64 v[40:41], v44 offset:40
  ds_load_b128 v[32:35], v44 offset:48
  ds_load_b128 v[36:39], v44 offset:64
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v8, v3, v24
  s_cmp_eq_u32 s14, 1
  s_cbranch_scc1 .LK_0015e0
  ds_load_b64 v[40:41], v44 offset:200
  ds_load_b128 v[32:35], v44 offset:208
  ds_load_b128 v[36:39], v44 offset:224
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v9, v3, v24
  s_cmp_lt_u32 2, s14
  s_cbranch_scc0 .LK_0015e0
  ds_load_b64 v[40:41], v44 offset:360
  ds_load_b128 v[32:35], v44 offset:368
  ds_load_b128 v[36:39], v44 offset:384
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v10, v3, v24
  s_cmp_lt_u32 3, s14
  s_cbranch_scc0 .LK_0015e0
  ds_load_b64 v[40:41], v44 offset:520
  ds_load_b128 v[32:35], v44 offset:528
  ds_load_b128 v[36:39], v44 offset:544
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v11, v3, v24
  s_cmp_lt_u32 4, s14
  s_cbranch_scc0 .LK_0015e0
  ds_load_b64 v[40:41], v44 offset:680
  ds_load_b128 v[32:35], v44 offset:688
  ds_load_b128 v[36:39], v44 offset:704
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v12, v3, v24
  s_cmp_lt_u32 5, s14
  s_cbranch_scc0 .LK_0015e0
  ds_load_b64 v[40:41], v44 offset:840
  ds_load_b128 v[32:35], v44 offset:848
  ds_load_b128 v[36:39], v44 offset:864
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v13, v3, v24
  s_cmp_lt_u32 6, s14
  s_cbranch_scc0 .LK_0015e0
  ds_load_b64 v[40:41], v44 offset:1000
  ds_load_b128 v[32:35], v44 offset:1008
  ds_load_b128 v[36:39], v44 offset:1024
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v14, v3, v24
  s_cmp_lt_u32 7, s14
  s_cbranch_scc0 .LK_0015e0
  ds_load_b64 v[40:41], v44 offset:1160
  ds_load_b128 v[32:35], v44 offset:1168
  ds_load_b128 v[36:39], v44 offset:1184
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v15, v3, v24
.LK_0015e0:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v16, s19, v28
  v_lshrrev_b32_e32 v17, 2, v28
  v_lshrrev_b32_e32 v18, 4, v28
  v_lshrrev_b32_e32 v19, 6, v28
  v_and_b32_e32 v17, s19, v17
  v_and_b32_e32 v18, s19, v18
  v_and_b32_e32 v19, s19, v19
  v_and_b32_e32 v20, s19, v29
  v_lshrrev_b32_e32 v21, 2, v29
  v_lshrrev_b32_e32 v22, 4, v29
  v_lshrrev_b32_e32 v23, 6, v29
  v_and_b32_e32 v21, s19, v21
  v_and_b32_e32 v22, s19, v22
  v_and_b32_e32 v23, s19, v23
  ds_load_b64 v[40:41], v44 offset:80
  ds_load_b128 v[32:35], v44 offset:88
  ds_load_b128 v[36:39], v44 offset:104
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v8, v3, v24
  s_cmp_eq_u32 s14, 1
  s_cbranch_scc1 .LK_0019b4
  ds_load_b64 v[40:41], v44 offset:240
  ds_load_b128 v[32:35], v44 offset:248
  ds_load_b128 v[36:39], v44 offset:264
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v9, v3, v24
  s_cmp_lt_u32 2, s14
  s_cbranch_scc0 .LK_0019b4
  ds_load_b64 v[40:41], v44 offset:400
  ds_load_b128 v[32:35], v44 offset:408
  ds_load_b128 v[36:39], v44 offset:424
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v10, v3, v24
  s_cmp_lt_u32 3, s14
  s_cbranch_scc0 .LK_0019b4
  ds_load_b64 v[40:41], v44 offset:560
  ds_load_b128 v[32:35], v44 offset:568
  ds_load_b128 v[36:39], v44 offset:584
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v11, v3, v24
  s_cmp_lt_u32 4, s14
  s_cbranch_scc0 .LK_0019b4
  ds_load_b64 v[40:41], v44 offset:720
  ds_load_b128 v[32:35], v44 offset:728
  ds_load_b128 v[36:39], v44 offset:744
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v12, v3, v24
  s_cmp_lt_u32 5, s14
  s_cbranch_scc0 .LK_0019b4
  ds_load_b64 v[40:41], v44 offset:880
  ds_load_b128 v[32:35], v44 offset:888
  ds_load_b128 v[36:39], v44 offset:904
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v13, v3, v24
  s_cmp_lt_u32 6, s14
  s_cbranch_scc0 .LK_0019b4
  ds_load_b64 v[40:41], v44 offset:1040
  ds_load_b128 v[32:35], v44 offset:1048
  ds_load_b128 v[36:39], v44 offset:1064
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v14, v3, v24
  s_cmp_lt_u32 7, s14
  s_cbranch_scc0 .LK_0019b4
  ds_load_b64 v[40:41], v44 offset:1200
  ds_load_b128 v[32:35], v44 offset:1208
  ds_load_b128 v[36:39], v44 offset:1224
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v15, v3, v24
.LK_0019b4:
  v_and_b32_e32 v16, s19, v30
  v_lshrrev_b32_e32 v17, 2, v30
  v_lshrrev_b32_e32 v18, 4, v30
  v_lshrrev_b32_e32 v19, 6, v30
  v_and_b32_e32 v17, s19, v17
  v_and_b32_e32 v18, s19, v18
  v_and_b32_e32 v19, s19, v19
  v_and_b32_e32 v20, s19, v31
  v_lshrrev_b32_e32 v21, 2, v31
  v_lshrrev_b32_e32 v22, 4, v31
  v_lshrrev_b32_e32 v23, 6, v31
  v_and_b32_e32 v21, s19, v21
  v_and_b32_e32 v22, s19, v22
  v_and_b32_e32 v23, s19, v23
  ds_load_b64 v[40:41], v44 offset:120
  ds_load_b128 v[32:35], v44 offset:128
  ds_load_b128 v[36:39], v44 offset:144
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v8, v3, v24
  s_cmp_eq_u32 s14, 1
  s_cbranch_scc1 .LK_001d84
  ds_load_b64 v[40:41], v44 offset:280
  ds_load_b128 v[32:35], v44 offset:288
  ds_load_b128 v[36:39], v44 offset:304
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v9, v3, v24
  s_cmp_lt_u32 2, s14
  s_cbranch_scc0 .LK_001d84
  ds_load_b64 v[40:41], v44 offset:440
  ds_load_b128 v[32:35], v44 offset:448
  ds_load_b128 v[36:39], v44 offset:464
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v10, v3, v24
  s_cmp_lt_u32 3, s14
  s_cbranch_scc0 .LK_001d84
  ds_load_b64 v[40:41], v44 offset:600
  ds_load_b128 v[32:35], v44 offset:608
  ds_load_b128 v[36:39], v44 offset:624
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v11, v3, v24
  s_cmp_lt_u32 4, s14
  s_cbranch_scc0 .LK_001d84
  ds_load_b64 v[40:41], v44 offset:760
  ds_load_b128 v[32:35], v44 offset:768
  ds_load_b128 v[36:39], v44 offset:784
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v12, v3, v24
  s_cmp_lt_u32 5, s14
  s_cbranch_scc0 .LK_001d84
  ds_load_b64 v[40:41], v44 offset:920
  ds_load_b128 v[32:35], v44 offset:928
  ds_load_b128 v[36:39], v44 offset:944
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v13, v3, v24
  s_cmp_lt_u32 6, s14
  s_cbranch_scc0 .LK_001d84
  ds_load_b64 v[40:41], v44 offset:1080
  ds_load_b128 v[32:35], v44 offset:1088
  ds_load_b128 v[36:39], v44 offset:1104
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v14, v3, v24
  s_cmp_lt_u32 7, s14
  s_cbranch_scc0 .LK_001d84
  ds_load_b64 v[40:41], v44 offset:1240
  ds_load_b128 v[32:35], v44 offset:1248
  ds_load_b128 v[36:39], v44 offset:1264
  s_waitcnt lgkmcnt(0)
  v_dot4_i32_iu8 v24, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v17, v33, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v18, v34, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v19, v35, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v20, v36, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v21, v37, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v22, v38, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v23, v39, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v24, v40, v24
  v_fmac_f32_e32 v24, v41, v26
  v_fmac_f32_e32 v15, v3, v24
.LK_001d84:
  s_add_u32 s30, s30, 1
  s_cmp_lt_u32 s30, s16
  s_cbranch_scc0 .LK_001d9c
  s_barrier
  s_branch .LK_00052c
.LK_001d9c:
  s_lshl_b32 s17, s2, 7
  v_add_nc_u32_e32 v16, s17, v0
  v_lshlrev_b32_e32 v3, 2, v46
  v_xor_b32_e32 v24, 16, v45
  v_lshlrev_b32_e32 v24, 2, v24
  v_xor_b32_e32 v25, 8, v45
  v_lshlrev_b32_e32 v25, 2, v25
  v_xor_b32_e32 v26, 4, v45
  v_lshlrev_b32_e32 v26, 2, v26
  v_xor_b32_e32 v27, 2, v45
  v_lshlrev_b32_e32 v27, 2, v27
  v_xor_b32_e32 v28, 1, v45
  v_lshlrev_b32_e32 v28, 2, v28
  s_barrier
  s_cmp_lt_u32 0, s14
  s_cbranch_scc0 .LK_001f08
  v_mov_b32_e32 v20, v8
  v_mov_b32_e32 v21, v16
  ds_bpermute_b32 v22, v24, v20
  ds_bpermute_b32 v23, v24, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v25, v20
  ds_bpermute_b32 v23, v25, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v26, v20
  ds_bpermute_b32 v23, v26, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v27, v20
  ds_bpermute_b32 v23, v27, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v28, v20
  ds_bpermute_b32 v23, v28, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v3, v20
  ds_store_b32 v3, v21 offset:128
  s_mov_b32 exec_lo, s35
.LK_001f08:
  s_cmp_lt_u32 1, s14
  s_cbranch_scc0 .LK_002038
  v_mov_b32_e32 v20, v9
  v_mov_b32_e32 v21, v16
  ds_bpermute_b32 v22, v24, v20
  ds_bpermute_b32 v23, v24, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v25, v20
  ds_bpermute_b32 v23, v25, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v26, v20
  ds_bpermute_b32 v23, v26, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v27, v20
  ds_bpermute_b32 v23, v27, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v28, v20
  ds_bpermute_b32 v23, v28, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v3, v20 offset:16
  ds_store_b32 v3, v21 offset:144
  s_mov_b32 exec_lo, s35
.LK_002038:
  s_cmp_lt_u32 2, s14
  s_cbranch_scc0 .LK_002168
  v_mov_b32_e32 v20, v10
  v_mov_b32_e32 v21, v16
  ds_bpermute_b32 v22, v24, v20
  ds_bpermute_b32 v23, v24, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v25, v20
  ds_bpermute_b32 v23, v25, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v26, v20
  ds_bpermute_b32 v23, v26, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v27, v20
  ds_bpermute_b32 v23, v27, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v28, v20
  ds_bpermute_b32 v23, v28, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v3, v20 offset:32
  ds_store_b32 v3, v21 offset:160
  s_mov_b32 exec_lo, s35
.LK_002168:
  s_cmp_lt_u32 3, s14
  s_cbranch_scc0 .LK_002298
  v_mov_b32_e32 v20, v11
  v_mov_b32_e32 v21, v16
  ds_bpermute_b32 v22, v24, v20
  ds_bpermute_b32 v23, v24, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v25, v20
  ds_bpermute_b32 v23, v25, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v26, v20
  ds_bpermute_b32 v23, v26, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v27, v20
  ds_bpermute_b32 v23, v27, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v28, v20
  ds_bpermute_b32 v23, v28, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v3, v20 offset:48
  ds_store_b32 v3, v21 offset:176
  s_mov_b32 exec_lo, s35
.LK_002298:
  s_cmp_lt_u32 4, s14
  s_cbranch_scc0 .LK_0023c8
  v_mov_b32_e32 v20, v12
  v_mov_b32_e32 v21, v16
  ds_bpermute_b32 v22, v24, v20
  ds_bpermute_b32 v23, v24, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v25, v20
  ds_bpermute_b32 v23, v25, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v26, v20
  ds_bpermute_b32 v23, v26, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v27, v20
  ds_bpermute_b32 v23, v27, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v28, v20
  ds_bpermute_b32 v23, v28, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v3, v20 offset:64
  ds_store_b32 v3, v21 offset:192
  s_mov_b32 exec_lo, s35
.LK_0023c8:
  s_cmp_lt_u32 5, s14
  s_cbranch_scc0 .LK_0024f8
  v_mov_b32_e32 v20, v13
  v_mov_b32_e32 v21, v16
  ds_bpermute_b32 v22, v24, v20
  ds_bpermute_b32 v23, v24, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v25, v20
  ds_bpermute_b32 v23, v25, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v26, v20
  ds_bpermute_b32 v23, v26, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v27, v20
  ds_bpermute_b32 v23, v27, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v28, v20
  ds_bpermute_b32 v23, v28, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v3, v20 offset:80
  ds_store_b32 v3, v21 offset:208
  s_mov_b32 exec_lo, s35
.LK_0024f8:
  s_cmp_lt_u32 6, s14
  s_cbranch_scc0 .LK_002628
  v_mov_b32_e32 v20, v14
  v_mov_b32_e32 v21, v16
  ds_bpermute_b32 v22, v24, v20
  ds_bpermute_b32 v23, v24, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v25, v20
  ds_bpermute_b32 v23, v25, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v26, v20
  ds_bpermute_b32 v23, v26, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v27, v20
  ds_bpermute_b32 v23, v27, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v28, v20
  ds_bpermute_b32 v23, v28, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v3, v20 offset:96
  ds_store_b32 v3, v21 offset:224
  s_mov_b32 exec_lo, s35
.LK_002628:
  s_cmp_lt_u32 7, s14
  s_cbranch_scc0 .LK_002758
  v_mov_b32_e32 v20, v15
  v_mov_b32_e32 v21, v16
  ds_bpermute_b32 v22, v24, v20
  ds_bpermute_b32 v23, v24, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v25, v20
  ds_bpermute_b32 v23, v25, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v26, v20
  ds_bpermute_b32 v23, v26, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v27, v20
  ds_bpermute_b32 v23, v27, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  ds_bpermute_b32 v22, v28, v20
  ds_bpermute_b32 v23, v28, v21
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32 v3, v20 offset:112
  ds_store_b32 v3, v21 offset:240
  s_mov_b32 exec_lo, s35
.LK_002758:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_gt_u32_e32 vcc_lo, s14, v0
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .LK_002840
  v_lshlrev_b32_e32 v3, 4, v0
  ds_load_b32 v20, v3
  ds_load_b32 v21, v3 offset:128
  ds_load_b32 v22, v3 offset:4
  ds_load_b32 v23, v3 offset:132
  ds_load_b32 v24, v3 offset:8
  ds_load_b32 v25, v3 offset:136
  ds_load_b32 v26, v3 offset:12
  ds_load_b32 v27, v3 offset:140
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v22, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v23, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cndmask_b32_e32 v21, v21, v23, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v26, v24
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v27, v25
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v26, v24
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v24, v24, v26, vcc_lo
  v_cndmask_b32_e32 v25, v25, v27, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v24, v20
  s_mov_b32 s38, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v25, v21
  s_and_b32 s38, s38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v24, v20
  s_or_b32 vcc_lo, vcc_lo, s38
  v_cndmask_b32_e32 v20, v20, v24, vcc_lo
  v_cndmask_b32_e32 v21, v21, v25, vcc_lo
  v_mul_lo_u32 v22, v0, s15
  v_add_nc_u32_e32 v22, s2, v22
  v_lshlrev_b32_e32 v22, 2, v22
  global_store_b32 v22, v20, s[4:5]
  global_store_b32 v22, v21, s[6:7]
.LK_002840:
  s_endpgm
