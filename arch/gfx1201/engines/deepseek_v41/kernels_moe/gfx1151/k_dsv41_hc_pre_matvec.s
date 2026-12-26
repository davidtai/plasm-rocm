; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s24, v2
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s11, 0
  s_cbranch_scc0 .LK_000028
  s_mov_b32 s11, 4
.LK_000028:
  s_mov_b32 s12, 0xaaaaaaab
  s_mul_hi_u32 s13, s2, s12
  s_lshr_b32 s13, s13, 4
  s_mul_i32 s14, s13, 24
  s_sub_u32 s15, s2, s14
  s_mov_b32 s16, 0
  s_mov_b32 s17, s11
.LK_000048:
  s_cmp_ge_u32 s17, 2
  s_cbranch_scc0 .LK_00005c
  s_lshr_b32 s17, s17, 1
  s_add_u32 s16, s16, 1
  s_branch .LK_000048
.LK_00005c:
  s_lshl_b32 s18, s10, 4
  s_lshr_b32 s19, s18, s16
  s_mul_i32 s20, s13, s19
  s_mul_i32 s21, s15, s18
  s_mul_hi_u32 s22, s15, s18
  s_add_u32 s26, s6, s20
  s_addc_u32 s27, s7, 0
  s_add_u32 s28, s8, s21
  s_addc_u32 s29, s9, s22
  s_add_u32 s28, s28, s20
  s_addc_u32 s29, s29, 0
  s_lshr_b32 s21, s19, 12
  s_mov_b32 s22, 0xfff
  s_and_b32 s22, s19, s22
  s_mov_b32 s23, 0x1000
  v_lshlrev_b32_e32 v3, 4, v0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc1 .LK_0001c0
  global_load_b128 v[8:11], v3, s[26:27]
  global_load_b128 v[12:15], v3, s[28:29]
  v_add_nc_u32_e32 v3, s23, v3
  s_sub_u32 s21, s21, 1
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc1 .LK_000174
.LK_0000dc:
  global_load_b128 v[16:19], v3, s[26:27]
  global_load_b128 v[20:23], v3, s[28:29]
  v_add_nc_u32_e32 v3, s23, v3
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v4, v8, v12
  v_fmac_f32_e32 v4, v9, v13
  v_fmac_f32_e32 v4, v10, v14
  v_fmac_f32_e32 v4, v11, v15
  v_fmac_f32_e32 v5, v8, v8
  v_fmac_f32_e32 v5, v9, v9
  v_fmac_f32_e32 v5, v10, v10
  v_fmac_f32_e32 v5, v11, v11
  s_sub_u32 s21, s21, 1
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc1 .LK_00019c
  global_load_b128 v[8:11], v3, s[26:27]
  global_load_b128 v[12:15], v3, s[28:29]
  v_add_nc_u32_e32 v3, s23, v3
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v4, v16, v20
  v_fmac_f32_e32 v4, v17, v21
  v_fmac_f32_e32 v4, v18, v22
  v_fmac_f32_e32 v4, v19, v23
  v_fmac_f32_e32 v5, v16, v16
  v_fmac_f32_e32 v5, v17, v17
  v_fmac_f32_e32 v5, v18, v18
  v_fmac_f32_e32 v5, v19, v19
  s_sub_u32 s21, s21, 1
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc0 .LK_0000dc
.LK_000174:
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v8, v12
  v_fmac_f32_e32 v4, v9, v13
  v_fmac_f32_e32 v4, v10, v14
  v_fmac_f32_e32 v4, v11, v15
  v_fmac_f32_e32 v5, v8, v8
  v_fmac_f32_e32 v5, v9, v9
  v_fmac_f32_e32 v5, v10, v10
  v_fmac_f32_e32 v5, v11, v11
  s_branch .LK_0001c0
.LK_00019c:
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v16, v20
  v_fmac_f32_e32 v4, v17, v21
  v_fmac_f32_e32 v4, v18, v22
  v_fmac_f32_e32 v4, v19, v23
  v_fmac_f32_e32 v5, v16, v16
  v_fmac_f32_e32 v5, v17, v17
  v_fmac_f32_e32 v5, v18, v18
  v_fmac_f32_e32 v5, v19, v19
.LK_0001c0:
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc1 .LK_000214
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .LK_000210
  global_load_b128 v[8:11], v3, s[26:27]
  global_load_b128 v[12:15], v3, s[28:29]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v8, v12
  v_fmac_f32_e32 v4, v9, v13
  v_fmac_f32_e32 v4, v10, v14
  v_fmac_f32_e32 v4, v11, v15
  v_fmac_f32_e32 v5, v8, v8
  v_fmac_f32_e32 v5, v9, v9
  v_fmac_f32_e32 v5, v10, v10
  v_fmac_f32_e32 v5, v11, v11
.LK_000210:
  s_mov_b32 exec_lo, s25
.LK_000214:
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v6, 64
  ds_bpermute_b32 v6, v6, v4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v6
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .LK_000284
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v6, 64
  ds_bpermute_b32 v6, v6, v5
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v5, v5, v6
.LK_000284:
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s25, vcc_lo
  s_lshl_b32 s21, s24, 2
  v_mov_b32_e32 v3, s21
  ds_store_b32 v3, v4
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .LK_0002ac
  ds_store_b32 v3, v5 offset:32
.LK_0002ac:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc0 .LK_0003b4
  v_cmp_gt_u32_e32 vcc_lo, 8, v1
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  s_and_saveexec_b32 s25, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v1
  ds_load_b32 v4, v3
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .LK_0002f0
  ds_load_b32 v5, v3 offset:32
.LK_0002f0:
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s25
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v6, 64
  ds_bpermute_b32 v6, v6, v4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v6
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .LK_000368
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v6, 64
  ds_bpermute_b32 v6, v6, v5
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v5, v5, v6
.LK_000368:
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s25, vcc_lo
  s_mul_i32 s21, s15, s11
  s_add_u32 s21, s21, s13
  s_lshl_b32 s21, s21, 2
  v_mov_b32_e32 v3, s21
  global_store_b32 v3, v4, s[4:5]
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .LK_0003b0
  s_mul_i32 s22, s11, 24
  s_add_u32 s22, s22, s13
  s_lshl_b32 s22, s22, 2
  v_mov_b32_e32 v3, s22
  global_store_b32 v3, v5, s[4:5]
.LK_0003b0:
  s_mov_b32 exec_lo, s25
.LK_0003b4:
  s_endpgm
