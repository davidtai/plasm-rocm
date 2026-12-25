; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[12:19], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc1 .LK_000034
  s_cmp_eq_u32 s15, 1
  s_cbranch_scc1 .LK_00036c
  s_cmp_eq_u32 s15, 2
  s_cbranch_scc1 .LK_0003e0
  s_branch .LK_000404
.LK_000034:
  s_cmp_eq_u32 s17, 0
  s_cbranch_scc0 .LK_000044
  s_mov_b32 s17, 0x1e3ce508
.LK_000044:
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s18, v2
  s_lshl_b32 s19, s14, 2
  s_or_b32 s20, s12, s13
  s_mov_b32 s21, 0x1000
  v_mov_b32_e32 v4, 0
  v_lshlrev_b32_e32 v3, 4, v0
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .LK_00014c
  s_load_b128 s[32:35], s[12:13], 0x0
  s_add_u32 s22, s8, s19
  s_addc_u32 s23, s9, 0
  s_add_u32 s24, s22, s19
  s_addc_u32 s25, s23, 0
  s_add_u32 s26, s24, s19
  s_addc_u32 s27, s25, 0
  s_waitcnt lgkmcnt(0)
.LK_000094:
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .LK_00013c
  global_load_b128 v[8:11], v3, s[8:9]
  global_load_b128 v[12:15], v3, s[22:23]
  global_load_b128 v[16:19], v3, s[24:25]
  global_load_b128 v[20:23], v3, s[26:27]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v24, s32, v8
  v_mul_f32_e32 v25, s32, v9
  v_mul_f32_e32 v26, s32, v10
  v_mul_f32_e32 v27, s32, v11
  v_fmac_f32_e32 v24, s33, v12
  v_fmac_f32_e32 v25, s33, v13
  v_fmac_f32_e32 v26, s33, v14
  v_fmac_f32_e32 v27, s33, v15
  v_fmac_f32_e32 v24, s34, v16
  v_fmac_f32_e32 v25, s34, v17
  v_fmac_f32_e32 v26, s34, v18
  v_fmac_f32_e32 v27, s34, v19
  v_fmac_f32_e32 v24, s35, v20
  v_fmac_f32_e32 v25, s35, v21
  v_fmac_f32_e32 v26, s35, v22
  v_fmac_f32_e32 v27, s35, v23
  v_fmac_f32_e32 v4, v24, v24
  v_fmac_f32_e32 v4, v25, v25
  v_fmac_f32_e32 v4, v26, v26
  v_fmac_f32_e32 v4, v27, v27
  global_store_b128 v3, v[24:27], s[4:5]
  v_add_nc_u32_e32 v3, s21, v3
  s_mov_b32 exec_lo, s28
  s_branch .LK_000094
.LK_00013c:
  s_mov_b32 exec_lo, s28
  s_mov_b32 s8, s4
  s_mov_b32 s9, s5
  s_branch .LK_000188
.LK_00014c:
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .LK_000184
  global_load_b128 v[8:11], v3, s[8:9]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v8, v8
  v_fmac_f32_e32 v4, v9, v9
  v_fmac_f32_e32 v4, v10, v10
  v_fmac_f32_e32 v4, v11, v11
  v_add_nc_u32_e32 v3, s21, v3
  s_mov_b32 exec_lo, s28
  s_branch .LK_00014c
.LK_000184:
  s_mov_b32 exec_lo, s28
.LK_000188:
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v5, 64
  ds_bpermute_b32 v5, v5, v4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_lshl_b32 s29, s18, 2
  v_mov_b32_e32 v3, s29
  ds_store_b32 v3, v4
  s_mov_b32 exec_lo, s28
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc0 .LK_000294
  v_cmp_gt_u32_e32 vcc_lo, 8, v1
  v_mov_b32_e32 v4, 0
  s_and_saveexec_b32 s28, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v1
  ds_load_b32 v4, v3
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s28
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v5, 64
  ds_bpermute_b32 v5, v5, v4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s28, vcc_lo
  v_cvt_f32_u32_e32 v6, s14
  v_rcp_f32_e32 v7, v6
  v_mul_f32_e32 v8, v6, v7
  v_sub_f32_e32 v8, 2.0, v8
  v_mul_f32_e32 v7, v7, v8
  v_mul_f32_e32 v4, v4, v7
  v_add_f32_e32 v4, s17, v4
  v_rsq_f32_e32 v5, v4
  v_mul_f32_e32 v6, 0.5, v4
  v_mul_f32_e32 v7, v5, v5
  v_mul_f32_e32 v6, v6, v7
  v_mov_b32_e32 v7, 0x3fc00000
  v_sub_f32_e32 v6, v7, v6
  v_mul_f32_e32 v5, v5, v6
  v_mov_b32_e32 v3, 0
  ds_store_b32 v3, v5
  s_mov_b32 exec_lo, s28
.LK_000294:
  s_waitcnt lgkmcnt(0)
  s_waitcnt_vscnt null, 0
  s_barrier
  v_mov_b32_e32 v3, 0
  ds_load_b32 v5, v3
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s30, v5
  s_and_b32 s16, s16, 1
  v_lshlrev_b32_e32 v3, 4, v0
  v_lshlrev_b32_e32 v5, 3, v0
  s_mov_b32 s22, 0x800
.LK_0002cc:
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .LK_000364
  global_load_b128 v[8:11], v3, s[8:9]
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc0 .LK_000318
  global_load_b64 v[12:13], v5, s[10:11]
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v15, 0xffff0000, v13
  v_lshlrev_b32_e32 v14, 16, v13
  v_and_b32_e32 v13, 0xffff0000, v12
  v_lshlrev_b32_e32 v12, 16, v12
  s_branch .LK_000328
.LK_000318:
  global_load_b128 v[12:15], v3, s[10:11]
  s_waitcnt vmcnt(0)
.LK_000328:
  v_mul_f32_e32 v8, s30, v8
  v_mul_f32_e32 v9, s30, v9
  v_mul_f32_e32 v10, s30, v10
  v_mul_f32_e32 v11, s30, v11
  v_mul_f32_e32 v8, v8, v12
  v_mul_f32_e32 v9, v9, v13
  v_mul_f32_e32 v10, v10, v14
  v_mul_f32_e32 v11, v11, v15
  global_store_b128 v3, v[8:11], s[4:5]
  v_add_nc_u32_e32 v3, s21, v3
  v_add_nc_u32_e32 v5, s22, v5
  s_mov_b32 exec_lo, s28
  s_branch .LK_0002cc
.LK_000364:
  s_mov_b32 exec_lo, s28
  s_endpgm
.LK_00036c:
  s_lshl_b32 s18, s2, 8
  s_mov_b32 s19, 0x10000
  v_mov_b32_e32 v1, 0xff800000
  v_mov_b32_e32 v2, -1
  v_add_nc_u32_e32 v3, s18, v0
.LK_000388:
  v_cmp_gt_u32_e32 vcc_lo, s14, v3
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_0003d8
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v5, v4, s[8:9]
  s_waitcnt vmcnt(0)
  v_cmp_gt_f32_e32 vcc_lo, v5, v1
  s_mov_b32 s26, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v5, v1
  s_mov_b32 s27, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v3, v2
  s_and_b32 s27, s27, vcc_lo
  s_or_b32 vcc_lo, s26, s27
  v_cndmask_b32_e32 v1, v1, v5, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_add_nc_u32_e32 v3, s19, v3
  s_mov_b32 exec_lo, s20
  s_branch .LK_000388
.LK_0003d8:
  s_mov_b32 exec_lo, s20
  s_branch .LK_000470
.LK_0003e0:
  v_lshlrev_b32_e32 v4, 2, v0
  global_load_b32 v1, v4, s[8:9]
  global_load_b32 v2, v4, s[10:11]
  s_waitcnt vmcnt(0)
  s_branch .LK_000470
.LK_000404:
  s_mov_b32 s19, 0x100
  v_mov_b32_e32 v1, 0xff800000
  v_mov_b32_e32 v2, -1
  v_mov_b32_e32 v3, v0
.LK_00041c:
  v_cmp_gt_u32_e32 vcc_lo, s14, v3
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_00046c
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v5, v4, s[8:9]
  s_waitcnt vmcnt(0)
  v_cmp_gt_f32_e32 vcc_lo, v5, v1
  s_mov_b32 s26, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v5, v1
  s_mov_b32 s27, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v3, v2
  s_and_b32 s27, s27, vcc_lo
  s_or_b32 vcc_lo, s26, s27
  v_cndmask_b32_e32 v1, v1, v5, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_add_nc_u32_e32 v3, s19, v3
  s_mov_b32 exec_lo, s20
  s_branch .LK_00041c
.LK_00046c:
  s_mov_b32 exec_lo, s20
.LK_000470:
  v_lshlrev_b32_e32 v6, 2, v0
  ds_store_b32 v6, v1
  ds_store_b32 v6, v2 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s21, 0x80
.LK_000498:
  v_cmp_gt_u32_e32 vcc_lo, s21, v0
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_0004f8
  v_add_nc_u32_e32 v7, s21, v0
  v_lshlrev_b32_e32 v7, 2, v7
  ds_load_b32 v8, v7
  ds_load_b32 v9, v7 offset:1024
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32 vcc_lo, v8, v1
  s_mov_b32 s26, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v8, v1
  s_mov_b32 s27, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v9, v2
  s_and_b32 s27, s27, vcc_lo
  s_or_b32 vcc_lo, s26, s27
  v_cndmask_b32_e32 v1, v1, v8, vcc_lo
  v_cndmask_b32_e32 v2, v2, v9, vcc_lo
  ds_store_b32 v6, v1
  ds_store_b32 v6, v2 offset:1024
  s_waitcnt lgkmcnt(0)
.LK_0004f8:
  s_mov_b32 exec_lo, s20
  s_barrier
  s_lshr_b32 s21, s21, 1
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc0 .LK_000498
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s20, vcc_lo
  s_cmp_eq_u32 s15, 1
  s_cbranch_scc0 .LK_000544
  s_lshl_b32 s22, s2, 2
  v_mov_b32_e32 v7, s22
  global_store_b32 v7, v1, s[4:5]
  global_store_b32 v7, v2, s[6:7]
  s_endpgm
.LK_000544:
  v_mov_b32_e32 v7, 0
  global_store_b32 v7, v2, s[4:5]
  s_or_b32 s22, s6, s7
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc1 .LK_00056c
  global_store_b32 v7, v1, s[6:7]
.LK_00056c:
  s_endpgm
