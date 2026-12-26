; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s2, s14
  s_cbranch_scc0 .LK_000424
  v_and_b32_e32 v1, 31, v0
  v_xor_b32_e32 v16, 16, v1
  v_lshlrev_b32_e32 v16, 2, v16
  v_mov_b32_e32 v17, 0xf1000000
  s_mul_i32 s16, s2, s12
  s_lshl_b32 s16, s16, 2
  s_add_u32 s8, s8, s16
  s_addc_u32 s9, s9, 0
  s_add_u32 s10, s10, s16
  s_addc_u32 s11, s11, 0
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .LK_00028c
  s_mul_i32 s16, s2, s13
  s_lshl_b32 s16, s16, 2
  s_add_u32 s4, s4, s16
  s_addc_u32 s5, s5, 0
  s_mov_b32 s18, 0x7f
  s_add_u32 s17, s12, s18
  s_mov_b32 s18, 0xffffff80
  s_and_b32 s17, s17, s18
  s_mov_b32 s18, 0
.LK_000080:
  v_add_nc_u32_e32 v2, s18, v1
  v_lshlrev_b32_e32 v3, 2, v2
  v_mov_b32_e32 v4, v17
  v_cmp_gt_u32_e32 vcc_lo, s12, v2
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .LK_0000a8
  global_load_b32 v4, v3, s[8:9]
  s_waitcnt vmcnt(0)
.LK_0000a8:
  s_mov_b32 exec_lo, s19
  ds_store_b32 v3, v4
  s_add_u32 s18, s18, 32
  s_cmp_lt_u32 s18, s17
  s_cbranch_scc1 .LK_000080
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v18, 2, v1
  s_mov_b32 s22, 0x80
  s_mov_b32 s20, 0
.LK_0000d4:
  v_mov_b32_e32 v12, v17
  v_mov_b32_e32 v13, -1
  s_mov_b32 s18, 0
.LK_0000e0:
  s_lshl_b32 s21, s18, 2
  v_add_nc_u32_e32 v3, s21, v18
  ds_load_b32 v4, v3
  ds_load_b32 v5, v3 offset:128
  ds_load_b32 v6, v3 offset:256
  ds_load_b32 v7, v3 offset:384
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v2, s18, v1
  v_cmp_gt_f32_e32 vcc_lo, v4, v12
  v_cndmask_b32_e32 v12, v12, v4, vcc_lo
  v_cndmask_b32_e32 v13, v13, v2, vcc_lo
  v_add_nc_u32_e32 v2, 32, v2
  v_cmp_gt_f32_e32 vcc_lo, v5, v12
  v_cndmask_b32_e32 v12, v12, v5, vcc_lo
  v_cndmask_b32_e32 v13, v13, v2, vcc_lo
  v_add_nc_u32_e32 v2, 32, v2
  v_cmp_gt_f32_e32 vcc_lo, v6, v12
  v_cndmask_b32_e32 v12, v12, v6, vcc_lo
  v_cndmask_b32_e32 v13, v13, v2, vcc_lo
  v_add_nc_u32_e32 v2, 32, v2
  v_cmp_gt_f32_e32 vcc_lo, v7, v12
  v_cndmask_b32_e32 v12, v12, v7, vcc_lo
  v_cndmask_b32_e32 v13, v13, v2, vcc_lo
  s_add_u32 s18, s18, s22
  s_cmp_lt_u32 s18, s17
  s_cbranch_scc1 .LK_0000e0
  v_mov_b32_dpp v14, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v15, v13 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_cmp_eq_f32_e32 vcc_lo, v14, v12
  s_mov_b32 s23, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v15, v13
  s_and_b32 s23, s23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v12
  s_or_b32 vcc_lo, vcc_lo, s23
  v_cndmask_b32_e32 v12, v12, v14, vcc_lo
  v_cndmask_b32_e32 v13, v13, v15, vcc_lo
  v_mov_b32_dpp v14, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v15, v13 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_cmp_eq_f32_e32 vcc_lo, v14, v12
  s_mov_b32 s23, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v15, v13
  s_and_b32 s23, s23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v12
  s_or_b32 vcc_lo, vcc_lo, s23
  v_cndmask_b32_e32 v12, v12, v14, vcc_lo
  v_cndmask_b32_e32 v13, v13, v15, vcc_lo
  v_mov_b32_dpp v14, v12 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v15, v13 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_cmp_eq_f32_e32 vcc_lo, v14, v12
  s_mov_b32 s23, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v15, v13
  s_and_b32 s23, s23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v12
  s_or_b32 vcc_lo, vcc_lo, s23
  v_cndmask_b32_e32 v12, v12, v14, vcc_lo
  v_cndmask_b32_e32 v13, v13, v15, vcc_lo
  v_mov_b32_dpp v14, v12 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v15, v13 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_cmp_eq_f32_e32 vcc_lo, v14, v12
  s_mov_b32 s23, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v15, v13
  s_and_b32 s23, s23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v12
  s_or_b32 vcc_lo, vcc_lo, s23
  v_cndmask_b32_e32 v12, v12, v14, vcc_lo
  v_cndmask_b32_e32 v13, v13, v15, vcc_lo
  ds_bpermute_b32 v14, v16, v12
  ds_bpermute_b32 v15, v16, v13
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v14, v12
  s_mov_b32 s23, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v15, v13
  s_and_b32 s23, s23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v12
  s_or_b32 vcc_lo, vcc_lo, s23
  v_cndmask_b32_e32 v12, v12, v14, vcc_lo
  v_cndmask_b32_e32 v13, v13, v15, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s19, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v13
  ds_store_b32 v3, v17
  s_lshl_b32 s21, s20, 2
  v_mov_b32_e32 v2, s21
  global_store_b32 v2, v13, s[4:5]
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s19
  s_add_u32 s20, s20, 1
  s_cmp_lt_u32 s20, s13
  s_cbranch_scc1 .LK_0000d4
  s_branch .LK_000424
.LK_00028c:
  v_mov_b32_e32 v12, v17
  v_mov_b32_e32 v13, -1
  s_mov_b32 s18, 0
.LK_000298:
  v_add_nc_u32_e32 v3, s18, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v3
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .LK_0002e8
  v_lshlrev_b32_e32 v2, 2, v3
  global_load_b32 v14, v2, s[8:9]
  global_load_b32 v15, v2, s[10:11]
  s_waitcnt vmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v14, v12
  s_mov_b32 s23, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v15, v13
  s_and_b32 s23, s23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v12
  s_or_b32 vcc_lo, vcc_lo, s23
  v_cndmask_b32_e32 v12, v12, v14, vcc_lo
  v_cndmask_b32_e32 v13, v13, v15, vcc_lo
.LK_0002e8:
  s_mov_b32 exec_lo, s19
  s_add_u32 s18, s18, 32
  s_cmp_lt_u32 s18, s12
  s_cbranch_scc1 .LK_000298
  v_mov_b32_dpp v14, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v15, v13 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_cmp_eq_f32_e32 vcc_lo, v14, v12
  s_mov_b32 s23, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v15, v13
  s_and_b32 s23, s23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v12
  s_or_b32 vcc_lo, vcc_lo, s23
  v_cndmask_b32_e32 v12, v12, v14, vcc_lo
  v_cndmask_b32_e32 v13, v13, v15, vcc_lo
  v_mov_b32_dpp v14, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v15, v13 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_cmp_eq_f32_e32 vcc_lo, v14, v12
  s_mov_b32 s23, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v15, v13
  s_and_b32 s23, s23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v12
  s_or_b32 vcc_lo, vcc_lo, s23
  v_cndmask_b32_e32 v12, v12, v14, vcc_lo
  v_cndmask_b32_e32 v13, v13, v15, vcc_lo
  v_mov_b32_dpp v14, v12 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v15, v13 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_cmp_eq_f32_e32 vcc_lo, v14, v12
  s_mov_b32 s23, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v15, v13
  s_and_b32 s23, s23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v12
  s_or_b32 vcc_lo, vcc_lo, s23
  v_cndmask_b32_e32 v12, v12, v14, vcc_lo
  v_cndmask_b32_e32 v13, v13, v15, vcc_lo
  v_mov_b32_dpp v14, v12 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v15, v13 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_cmp_eq_f32_e32 vcc_lo, v14, v12
  s_mov_b32 s23, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v15, v13
  s_and_b32 s23, s23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v12
  s_or_b32 vcc_lo, vcc_lo, s23
  v_cndmask_b32_e32 v12, v12, v14, vcc_lo
  v_cndmask_b32_e32 v13, v13, v15, vcc_lo
  ds_bpermute_b32 v14, v16, v12
  ds_bpermute_b32 v15, v16, v13
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32 vcc_lo, v14, v12
  s_mov_b32 s23, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v15, v13
  s_and_b32 s23, s23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v12
  s_or_b32 vcc_lo, vcc_lo, s23
  v_cndmask_b32_e32 v12, v12, v14, vcc_lo
  v_cndmask_b32_e32 v13, v13, v15, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .LK_000424
  s_lshl_b32 s16, s2, 2
  v_mov_b32_e32 v2, s16
  global_store_b32 v2, v13, s[4:5]
  s_or_b32 s17, s6, s7
  s_cmp_eq_u32 s17, 0
  s_cbranch_scc1 .LK_000424
  global_store_b32 v2, v12, s[6:7]
.LK_000424:
  s_endpgm
