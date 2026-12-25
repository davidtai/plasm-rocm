; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b32 s16, s[0:1], 0x30
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s2, 4
  s_cbranch_scc0 .LK_0004ec
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc0 .LK_000038
  s_mov_b32 s16, 0x1e3ce508
.LK_000038:
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s17, v2
  s_and_b32 s15, s15, 1
  s_or_b32 s18, s12, s13
  s_lshl_b32 s19, s14, 2
  s_lshl_b32 s20, s14, 1
  s_lshl_b32 s21, s19, 2
  s_add_u32 s22, s8, s21
  s_addc_u32 s23, s9, 0
  s_mul_i32 s21, s2, s19
  s_add_u32 s4, s4, s21
  s_addc_u32 s5, s5, 0
  s_add_u32 s6, s6, s21
  s_addc_u32 s7, s7, 0
  s_add_u32 s8, s8, s21
  s_addc_u32 s9, s9, 0
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc1 .LK_000088
  s_mul_i32 s21, s2, s20
.LK_000088:
  s_add_u32 s10, s10, s21
  s_addc_u32 s11, s11, 0
  s_add_u32 s12, s12, s21
  s_addc_u32 s13, s13, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_lshlrev_b32_e32 v3, 4, v0
  v_lshlrev_b32_e32 v7, 3, v0
  s_mov_b32 s24, 0x1000
  s_mov_b32 s25, 0x800
.LK_0000bc:
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .LK_0001e4
  global_load_b128 v[8:11], v3, s[6:7]
  global_load_b128 v[12:15], v3, s[8:9]
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .LK_000128
  global_load_b128 v[16:19], v3, s[10:11]
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_000108
  global_load_b128 v[20:23], v3, s[12:13]
.LK_000108:
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_000194
  v_mul_f32_e32 v16, v16, v20
  v_mul_f32_e32 v17, v17, v21
  v_mul_f32_e32 v18, v18, v22
  v_mul_f32_e32 v19, v19, v23
  s_branch .LK_000194
.LK_000128:
  global_load_b64 v[16:17], v7, s[10:11]
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_000148
  global_load_b64 v[20:21], v7, s[12:13]
.LK_000148:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v19, 0xffff0000, v17
  v_lshlrev_b32_e32 v18, 16, v17
  v_and_b32_e32 v17, 0xffff0000, v16
  v_lshlrev_b32_e32 v16, 16, v16
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_000194
  v_and_b32_e32 v23, 0xffff0000, v21
  v_lshlrev_b32_e32 v22, 16, v21
  v_and_b32_e32 v21, 0xffff0000, v20
  v_lshlrev_b32_e32 v20, 16, v20
  v_mul_f32_e32 v16, v16, v20
  v_mul_f32_e32 v17, v17, v21
  v_mul_f32_e32 v18, v18, v22
  v_mul_f32_e32 v19, v19, v23
.LK_000194:
  v_fmac_f32_e32 v4, v8, v8
  v_fmac_f32_e32 v4, v9, v9
  v_fmac_f32_e32 v4, v10, v10
  v_fmac_f32_e32 v4, v11, v11
  v_fmac_f32_e32 v5, v12, v12
  v_fmac_f32_e32 v5, v13, v13
  v_fmac_f32_e32 v5, v14, v14
  v_fmac_f32_e32 v5, v15, v15
  v_mul_f32_e32 v24, v8, v16
  v_mul_f32_e32 v25, v9, v17
  v_mul_f32_e32 v26, v10, v18
  v_mul_f32_e32 v27, v11, v19
  v_fmac_f32_e32 v6, v24, v12
  v_fmac_f32_e32 v6, v25, v13
  v_fmac_f32_e32 v6, v26, v14
  v_fmac_f32_e32 v6, v27, v15
  v_add_nc_u32_e32 v3, s24, v3
  v_add_nc_u32_e32 v7, s25, v7
  s_mov_b32 exec_lo, s26
  s_branch .LK_0000bc
.LK_0001e4:
  s_mov_b32 exec_lo, s26
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v8, v8, v4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v8
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v8, v8, v5
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v5, v5, v8
  v_add_f32_dpp v6, v6, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v8, v8, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v6, v6, v8
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s26, vcc_lo
  s_lshl_b32 s27, s17, 2
  v_mov_b32_e32 v3, s27
  ds_store_b32 v3, v4
  ds_store_b32 v3, v5 offset:32
  ds_store_b32 v3, v6 offset:64
  s_mov_b32 exec_lo, s26
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s17, 0
  s_cbranch_scc0 .LK_000474
  v_cmp_gt_u32_e32 vcc_lo, 8, v1
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  s_and_saveexec_b32 s26, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v1
  ds_load_b32 v4, v3
  ds_load_b32 v5, v3 offset:32
  ds_load_b32 v6, v3 offset:64
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s26
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v8, v8, v4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v8
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v8, v8, v5
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v5, v5, v8
  v_add_f32_dpp v6, v6, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v8, v8, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v6, v6, v8
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s26, vcc_lo
  v_cvt_f32_u32_e32 v8, s14
  v_rcp_f32_e32 v9, v8
  v_mul_f32_e32 v10, v8, v9
  v_sub_f32_e32 v10, 2.0, v10
  v_mul_f32_e32 v9, v9, v10
  v_rsq_f32_e32 v10, v8
  v_mul_f32_e32 v11, 0.5, v8
  v_mul_f32_e32 v12, v10, v10
  v_mul_f32_e32 v11, v11, v12
  v_mov_b32_e32 v12, 0x3fc00000
  v_sub_f32_e32 v11, v12, v11
  v_mul_f32_e32 v10, v10, v11
  v_mul_f32_e32 v4, v4, v9
  v_add_f32_e32 v4, s16, v4
  v_rsq_f32_e32 v11, v4
  v_mul_f32_e32 v12, 0.5, v4
  v_mul_f32_e32 v13, v11, v11
  v_mul_f32_e32 v12, v12, v13
  v_mov_b32_e32 v13, 0x3fc00000
  v_sub_f32_e32 v12, v13, v12
  v_mul_f32_e32 v11, v11, v12
  v_mul_f32_e32 v5, v5, v9
  v_add_f32_e32 v5, s16, v5
  v_rsq_f32_e32 v12, v5
  v_mul_f32_e32 v13, 0.5, v5
  v_mul_f32_e32 v14, v12, v12
  v_mul_f32_e32 v13, v13, v14
  v_mov_b32_e32 v14, 0x3fc00000
  v_sub_f32_e32 v13, v14, v13
  v_mul_f32_e32 v12, v12, v13
  v_mul_f32_e32 v11, v11, v12
  v_mul_f32_e32 v6, v6, v11
  v_mul_f32_e32 v6, v6, v10
  v_and_b32_e32 v13, 0x7fffffff, v6
  v_max_f32_e32 v13, 0x358637bd, v13
  v_sqrt_f32_e32 v13, v13
  v_mul_f32_e32 v14, 0x3fb8aa3b, v13
  v_exp_f32_e32 v14, v14
  v_add_f32_e32 v14, 1.0, v14
  v_rcp_f32_e32 v15, v14
  v_sub_f32_e32 v16, 1.0, v15
  v_cmp_gt_f32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v15, v16, v15, vcc_lo
  v_mov_b32_e32 v3, 0
  ds_store_b32 v3, v15 offset:96
  s_mov_b32 exec_lo, s26
.LK_000474:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32_e32 v3, 0
  ds_load_b32 v15, v3 offset:96
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s28, v15
  v_lshlrev_b32_e32 v3, 4, v0
.LK_000498:
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .LK_0004e8
  global_load_b128 v[8:11], v3, s[6:7]
  global_load_b128 v[12:15], v3, s[22:23]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v8, s28, v12
  v_fmac_f32_e32 v9, s28, v13
  v_fmac_f32_e32 v10, s28, v14
  v_fmac_f32_e32 v11, s28, v15
  global_store_b128 v3, v[8:11], s[4:5]
  v_add_nc_u32_e32 v3, s24, v3
  s_mov_b32 exec_lo, s26
  s_branch .LK_000498
.LK_0004e8:
  s_mov_b32 exec_lo, s26
.LK_0004ec:
  s_endpgm
