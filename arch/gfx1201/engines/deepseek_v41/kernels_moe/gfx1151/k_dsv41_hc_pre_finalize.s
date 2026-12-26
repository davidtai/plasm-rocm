; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b128 s[20:23], s[0:1], 0x50
  s_load_b128 s[4:7], s[0:1], 0x20
  s_load_b64 s[8:9], s[0:1], 0x30
  s_load_b32 s38, s[0:1], 0x60
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc0 .LK_000034
  s_mov_b32 s22, 0x1e3ce508
.LK_000034:
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc0 .LK_000044
  s_mov_b32 s23, 0x358637bd
.LK_000044:
  s_cmp_eq_u32 s38, 0
  s_cbranch_scc0 .LK_000050
  s_mov_b32 s38, 4
.LK_000050:
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s24, v2
  s_lshl_b32 s25, s20, 2
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc0 .LK_00031c
  s_load_b64 s[10:11], s[0:1], 0x8
  s_load_b64 s[12:13], s[0:1], 0x10
  s_load_b64 s[14:15], s[0:1], 0x18
  s_load_b128 s[16:19], s[0:1], 0x38
  s_waitcnt lgkmcnt(0)
  s_load_b64 s[32:33], s[16:17], 0x0
  s_load_b32 s34, s[16:17], 0x8
  v_mov_b32_e32 v4, 0
  v_cmp_gt_u32_e32 vcc_lo, 25, v1
  s_and_saveexec_b32 s29, vcc_lo
  s_cmp_eq_u32 s38, 4
  s_cbranch_scc0 .LK_0000cc
  v_lshlrev_b32_e32 v3, 4, v1
  global_load_b128 v[4:7], v3, s[8:9]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_add_f32_e32 v4, v4, v6
  v_add_f32_e32 v4, v4, v7
  s_branch .LK_000100
.LK_0000cc:
  v_mul_lo_u32 v3, s38, v1
  v_lshlrev_b32_e32 v3, 2, v3
  s_mov_b32 s30, 0
.LK_0000dc:
  global_load_b32 v5, v3, s[8:9]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_add_nc_u32_e32 v3, 4, v3
  s_add_u32 s30, s30, 1
  s_cmp_lt_u32 s30, s38
  s_cbranch_scc1 .LK_0000dc
.LK_000100:
  s_mov_b32 exec_lo, s29
  v_mov_b32_e32 v3, 0x60
  ds_bpermute_b32 v5, v3, v4
  s_waitcnt lgkmcnt(0)
  v_cvt_f32_u32_e32 v6, s25
  v_rcp_f32_e32 v7, v6
  v_mul_f32_e32 v8, v6, v7
  v_sub_f32_e32 v8, 2.0, v8
  v_mul_f32_e32 v7, v7, v8
  v_mul_f32_e32 v5, v5, v7
  v_add_f32_e32 v5, s22, v5
  v_rsq_f32_e32 v6, v5
  v_mul_f32_e32 v7, 0.5, v5
  v_mul_f32_e32 v8, v6, v6
  v_mul_f32_e32 v7, v7, v8
  v_mov_b32_e32 v8, 0x3fc00000
  v_sub_f32_e32 v7, v8, v7
  v_mul_f32_e32 v6, v6, v7
  v_mul_f32_e32 v4, v4, v6
  v_cmp_gt_u32_e32 vcc_lo, 24, v1
  s_and_saveexec_b32 s29, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v1
  ds_store_b32 v3, v4
  s_mov_b32 exec_lo, s29
  s_waitcnt lgkmcnt(0)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_u32_e32 vcc_lo, 4, v1
  s_and_saveexec_b32 s29, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v1
  ds_load_b32 v4, v3
  ds_load_b32 v5, v3 offset:16
  global_load_b32 v6, v3, s[18:19]
  global_load_b32 v7, v3, s[18:19] offset:16
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, s32, v4
  v_add_f32_e32 v4, v4, v6
  v_mul_f32_e32 v8, 0xbfb8aa3b, v4
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v9, v8
  v_add_f32_e32 v9, s23, v9
  global_store_b32 v3, v9, s[10:11]
  ds_store_b32 v3, v9 offset:128
  v_mul_f32_e32 v5, s33, v5
  v_add_f32_e32 v5, v5, v7
  v_mul_f32_e32 v8, 0xbfb8aa3b, v5
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v9, v8
  v_add_f32_e32 v9, v9, v9
  global_store_b32 v3, v9, s[12:13]
  s_mov_b32 exec_lo, s29
  v_and_b32_e32 v3, 15, v1
  v_lshlrev_b32_e32 v3, 2, v3
  ds_load_b32 v4, v3 offset:32
  global_load_b32 v5, v3, s[18:19] offset:32
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, s34, v4
  v_add_f32_e32 v4, v4, v5
  v_mov_b32_e32 v5, v4
  v_max_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_sub_f32_e32 v4, v4, v5
  v_mul_f32_e32 v4, 0x3fb8aa3b, v4
  v_exp_f32_e32 v4, v4
  v_mov_b32_e32 v5, v4
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_rcp_f32_e32 v6, v5
  v_mul_f32_e32 v7, v5, v6
  v_sub_f32_e32 v7, 2.0, v7
  v_mul_f32_e32 v6, v6, v7
  v_mul_f32_e32 v4, v4, v6
  v_add_f32_e32 v4, s23, v4
  s_mov_b32 s30, 0
.LK_000298:
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .LK_0002cc
  v_mov_b32_e32 v5, v4
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_e32 v5, s23, v5
  v_rcp_f32_e32 v6, v5
  v_mul_f32_e32 v7, v5, v6
  v_sub_f32_e32 v7, 2.0, v7
  v_mul_f32_e32 v6, v6, v7
  v_mul_f32_e32 v4, v4, v6
.LK_0002cc:
  v_mov_b32_e32 v5, v4
  v_add_f32_dpp v5, v5, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_e32 v5, s23, v5
  v_rcp_f32_e32 v6, v5
  v_mul_f32_e32 v7, v5, v6
  v_sub_f32_e32 v7, 2.0, v7
  v_mul_f32_e32 v6, v6, v7
  v_mul_f32_e32 v4, v4, v6
  s_add_u32 s30, s30, 1
  s_cmp_lt_u32 s30, 20
  s_cbranch_scc1 .LK_000298
  v_cmp_gt_u32_e32 vcc_lo, 16, v1
  s_and_saveexec_b32 s29, vcc_lo
  global_store_b32 v3, v4, s[14:15]
  s_mov_b32 exec_lo, s29
.LK_00031c:
  s_load_b64 s[8:9], s[0:1], 0x0
  s_load_b64 s[10:11], s[0:1], 0x48
  s_waitcnt lgkmcnt(0)
  s_or_b32 s28, s6, s7
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .LK_00034c
  s_load_b128 s[32:35], s[6:7], 0x0
  s_waitcnt lgkmcnt(0)
  s_branch .LK_000390
.LK_00034c:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32_e32 v3, 0
  ds_load_b32 v4, v3 offset:128
  ds_load_b32 v5, v3 offset:132
  ds_load_b32 v6, v3 offset:136
  ds_load_b32 v7, v3 offset:140
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s32, v4
  v_readfirstlane_b32 s33, v5
  v_readfirstlane_b32 s34, v6
  v_readfirstlane_b32 s35, v7
.LK_000390:
  s_lshl_b32 s28, s20, 2
  s_add_u32 s12, s4, s28
  s_addc_u32 s13, s5, 0
  s_add_u32 s14, s12, s28
  s_addc_u32 s15, s13, 0
  s_add_u32 s16, s14, s28
  s_addc_u32 s17, s15, 0
  s_mov_b32 s30, 0x1400
  s_cmp_eq_u32 s20, s30
  s_cbranch_scc0 .LK_000b14
  v_mov_b32_e32 v4, 0
  v_lshlrev_b32_e32 v3, 4, v0
  s_mov_b32 s30, 0x1000
  global_load_b128 v[8:11], v3, s[4:5]
  global_load_b128 v[12:15], v3, s[12:13]
  global_load_b128 v[16:19], v3, s[14:15]
  global_load_b128 v[20:23], v3, s[16:17]
  s_waitcnt vmcnt(3)
  v_mul_f32_e32 v24, s32, v8
  v_mul_f32_e32 v25, s32, v9
  v_mul_f32_e32 v26, s32, v10
  v_mul_f32_e32 v27, s32, v11
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v24, s33, v12
  v_fmac_f32_e32 v25, s33, v13
  v_fmac_f32_e32 v26, s33, v14
  v_fmac_f32_e32 v27, s33, v15
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v24, s34, v16
  v_fmac_f32_e32 v25, s34, v17
  v_fmac_f32_e32 v26, s34, v18
  v_fmac_f32_e32 v27, s34, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v24, s35, v20
  v_fmac_f32_e32 v25, s35, v21
  v_fmac_f32_e32 v26, s35, v22
  v_fmac_f32_e32 v27, s35, v23
  v_fmac_f32_e32 v4, v24, v24
  v_fmac_f32_e32 v4, v25, v25
  v_fmac_f32_e32 v4, v26, v26
  v_fmac_f32_e32 v4, v27, v27
  v_add_nc_u32_e32 v3, s30, v3
  global_load_b128 v[8:11], v3, s[4:5]
  global_load_b128 v[12:15], v3, s[12:13]
  global_load_b128 v[16:19], v3, s[14:15]
  global_load_b128 v[20:23], v3, s[16:17]
  s_waitcnt vmcnt(3)
  v_mul_f32_e32 v28, s32, v8
  v_mul_f32_e32 v29, s32, v9
  v_mul_f32_e32 v30, s32, v10
  v_mul_f32_e32 v31, s32, v11
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v28, s33, v12
  v_fmac_f32_e32 v29, s33, v13
  v_fmac_f32_e32 v30, s33, v14
  v_fmac_f32_e32 v31, s33, v15
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v28, s34, v16
  v_fmac_f32_e32 v29, s34, v17
  v_fmac_f32_e32 v30, s34, v18
  v_fmac_f32_e32 v31, s34, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v28, s35, v20
  v_fmac_f32_e32 v29, s35, v21
  v_fmac_f32_e32 v30, s35, v22
  v_fmac_f32_e32 v31, s35, v23
  v_fmac_f32_e32 v4, v28, v28
  v_fmac_f32_e32 v4, v29, v29
  v_fmac_f32_e32 v4, v30, v30
  v_fmac_f32_e32 v4, v31, v31
  v_add_nc_u32_e32 v3, s30, v3
  global_load_b128 v[8:11], v3, s[4:5]
  global_load_b128 v[12:15], v3, s[12:13]
  global_load_b128 v[16:19], v3, s[14:15]
  global_load_b128 v[20:23], v3, s[16:17]
  s_waitcnt vmcnt(3)
  v_mul_f32_e32 v32, s32, v8
  v_mul_f32_e32 v33, s32, v9
  v_mul_f32_e32 v34, s32, v10
  v_mul_f32_e32 v35, s32, v11
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v32, s33, v12
  v_fmac_f32_e32 v33, s33, v13
  v_fmac_f32_e32 v34, s33, v14
  v_fmac_f32_e32 v35, s33, v15
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v32, s34, v16
  v_fmac_f32_e32 v33, s34, v17
  v_fmac_f32_e32 v34, s34, v18
  v_fmac_f32_e32 v35, s34, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v32, s35, v20
  v_fmac_f32_e32 v33, s35, v21
  v_fmac_f32_e32 v34, s35, v22
  v_fmac_f32_e32 v35, s35, v23
  v_fmac_f32_e32 v4, v32, v32
  v_fmac_f32_e32 v4, v33, v33
  v_fmac_f32_e32 v4, v34, v34
  v_fmac_f32_e32 v4, v35, v35
  v_add_nc_u32_e32 v3, s30, v3
  global_load_b128 v[8:11], v3, s[4:5]
  global_load_b128 v[12:15], v3, s[12:13]
  global_load_b128 v[16:19], v3, s[14:15]
  global_load_b128 v[20:23], v3, s[16:17]
  s_waitcnt vmcnt(3)
  v_mul_f32_e32 v36, s32, v8
  v_mul_f32_e32 v37, s32, v9
  v_mul_f32_e32 v38, s32, v10
  v_mul_f32_e32 v39, s32, v11
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v36, s33, v12
  v_fmac_f32_e32 v37, s33, v13
  v_fmac_f32_e32 v38, s33, v14
  v_fmac_f32_e32 v39, s33, v15
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v36, s34, v16
  v_fmac_f32_e32 v37, s34, v17
  v_fmac_f32_e32 v38, s34, v18
  v_fmac_f32_e32 v39, s34, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v36, s35, v20
  v_fmac_f32_e32 v37, s35, v21
  v_fmac_f32_e32 v38, s35, v22
  v_fmac_f32_e32 v39, s35, v23
  v_fmac_f32_e32 v4, v36, v36
  v_fmac_f32_e32 v4, v37, v37
  v_fmac_f32_e32 v4, v38, v38
  v_fmac_f32_e32 v4, v39, v39
  v_add_nc_u32_e32 v3, s30, v3
  global_load_b128 v[8:11], v3, s[4:5]
  global_load_b128 v[12:15], v3, s[12:13]
  global_load_b128 v[16:19], v3, s[14:15]
  global_load_b128 v[20:23], v3, s[16:17]
  s_waitcnt vmcnt(3)
  v_mul_f32_e32 v40, s32, v8
  v_mul_f32_e32 v41, s32, v9
  v_mul_f32_e32 v42, s32, v10
  v_mul_f32_e32 v43, s32, v11
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v40, s33, v12
  v_fmac_f32_e32 v41, s33, v13
  v_fmac_f32_e32 v42, s33, v14
  v_fmac_f32_e32 v43, s33, v15
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v40, s34, v16
  v_fmac_f32_e32 v41, s34, v17
  v_fmac_f32_e32 v42, s34, v18
  v_fmac_f32_e32 v43, s34, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v40, s35, v20
  v_fmac_f32_e32 v41, s35, v21
  v_fmac_f32_e32 v42, s35, v22
  v_fmac_f32_e32 v43, s35, v23
  v_fmac_f32_e32 v4, v40, v40
  v_fmac_f32_e32 v4, v41, v41
  v_fmac_f32_e32 v4, v42, v42
  v_fmac_f32_e32 v4, v43, v43
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v5, 64
  ds_bpermute_b32 v5, v5, v4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s29, vcc_lo
  s_lshl_b32 s31, s24, 2
  v_mov_b32_e32 v3, s31
  ds_store_b32 v3, v4 offset:160
  s_mov_b32 exec_lo, s29
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc0 .LK_0007b8
  v_cmp_gt_u32_e32 vcc_lo, 8, v1
  v_mov_b32_e32 v4, 0
  s_and_saveexec_b32 s29, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v1
  ds_load_b32 v4, v3 offset:160
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s29
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v5, 64
  ds_bpermute_b32 v5, v5, v4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s29, vcc_lo
  v_cvt_f32_u32_e32 v6, s20
  v_rcp_f32_e32 v7, v6
  v_mul_f32_e32 v12, v6, v7
  v_sub_f32_e32 v12, 2.0, v12
  v_mul_f32_e32 v7, v7, v12
  v_mul_f32_e32 v4, v4, v7
  v_add_f32_e32 v4, s22, v4
  v_rsq_f32_e32 v5, v4
  v_mul_f32_e32 v6, 0.5, v4
  v_mul_f32_e32 v7, v5, v5
  v_mul_f32_e32 v6, v6, v7
  v_mov_b32_e32 v7, 0x3fc00000
  v_sub_f32_e32 v6, v7, v6
  v_mul_f32_e32 v5, v5, v6
  v_mov_b32_e32 v3, 0
  ds_store_b32 v3, v5 offset:192
  s_mov_b32 exec_lo, s29
.LK_0007b8:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32_e32 v3, 0
  ds_load_b32 v5, v3 offset:192
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s36, v5
  s_and_b32 s21, s21, 1
  v_lshlrev_b32_e32 v3, 4, v0
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc0 .LK_0009bc
  v_lshlrev_b32_e32 v5, 3, v0
  s_mov_b32 s31, 0x800
  global_load_b64 v[8:9], v5, s[10:11]
  v_add_nc_u32_e32 v5, s31, v5
  global_load_b64 v[10:11], v5, s[10:11]
  v_add_nc_u32_e32 v5, s31, v5
  global_load_b64 v[12:13], v5, s[10:11]
  v_add_nc_u32_e32 v5, s31, v5
  global_load_b64 v[14:15], v5, s[10:11]
  v_add_nc_u32_e32 v5, s31, v5
  global_load_b64 v[16:17], v5, s[10:11]
  s_waitcnt vmcnt(4)
  v_and_b32_e32 v21, 0xffff0000, v9
  v_lshlrev_b32_e32 v20, 16, v9
  v_and_b32_e32 v19, 0xffff0000, v8
  v_lshlrev_b32_e32 v18, 16, v8
  v_mul_f32_e32 v24, s36, v24
  v_mul_f32_e32 v25, s36, v25
  v_mul_f32_e32 v26, s36, v26
  v_mul_f32_e32 v27, s36, v27
  v_mul_f32_e32 v24, v24, v18
  v_mul_f32_e32 v25, v25, v19
  v_mul_f32_e32 v26, v26, v20
  v_mul_f32_e32 v27, v27, v21
  global_store_b128 v3, v[24:27], s[8:9]
  v_add_nc_u32_e32 v3, s30, v3
  s_waitcnt vmcnt(3)
  v_and_b32_e32 v21, 0xffff0000, v11
  v_lshlrev_b32_e32 v20, 16, v11
  v_and_b32_e32 v19, 0xffff0000, v10
  v_lshlrev_b32_e32 v18, 16, v10
  v_mul_f32_e32 v28, s36, v28
  v_mul_f32_e32 v29, s36, v29
  v_mul_f32_e32 v30, s36, v30
  v_mul_f32_e32 v31, s36, v31
  v_mul_f32_e32 v28, v28, v18
  v_mul_f32_e32 v29, v29, v19
  v_mul_f32_e32 v30, v30, v20
  v_mul_f32_e32 v31, v31, v21
  global_store_b128 v3, v[28:31], s[8:9]
  v_add_nc_u32_e32 v3, s30, v3
  s_waitcnt vmcnt(2)
  v_and_b32_e32 v21, 0xffff0000, v13
  v_lshlrev_b32_e32 v20, 16, v13
  v_and_b32_e32 v19, 0xffff0000, v12
  v_lshlrev_b32_e32 v18, 16, v12
  v_mul_f32_e32 v32, s36, v32
  v_mul_f32_e32 v33, s36, v33
  v_mul_f32_e32 v34, s36, v34
  v_mul_f32_e32 v35, s36, v35
  v_mul_f32_e32 v32, v32, v18
  v_mul_f32_e32 v33, v33, v19
  v_mul_f32_e32 v34, v34, v20
  v_mul_f32_e32 v35, v35, v21
  global_store_b128 v3, v[32:35], s[8:9]
  v_add_nc_u32_e32 v3, s30, v3
  s_waitcnt vmcnt(1)
  v_and_b32_e32 v21, 0xffff0000, v15
  v_lshlrev_b32_e32 v20, 16, v15
  v_and_b32_e32 v19, 0xffff0000, v14
  v_lshlrev_b32_e32 v18, 16, v14
  v_mul_f32_e32 v36, s36, v36
  v_mul_f32_e32 v37, s36, v37
  v_mul_f32_e32 v38, s36, v38
  v_mul_f32_e32 v39, s36, v39
  v_mul_f32_e32 v36, v36, v18
  v_mul_f32_e32 v37, v37, v19
  v_mul_f32_e32 v38, v38, v20
  v_mul_f32_e32 v39, v39, v21
  global_store_b128 v3, v[36:39], s[8:9]
  v_add_nc_u32_e32 v3, s30, v3
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v21, 0xffff0000, v17
  v_lshlrev_b32_e32 v20, 16, v17
  v_and_b32_e32 v19, 0xffff0000, v16
  v_lshlrev_b32_e32 v18, 16, v16
  v_mul_f32_e32 v40, s36, v40
  v_mul_f32_e32 v41, s36, v41
  v_mul_f32_e32 v42, s36, v42
  v_mul_f32_e32 v43, s36, v43
  v_mul_f32_e32 v40, v40, v18
  v_mul_f32_e32 v41, v41, v19
  v_mul_f32_e32 v42, v42, v20
  v_mul_f32_e32 v43, v43, v21
  global_store_b128 v3, v[40:43], s[8:9]
  s_endpgm
.LK_0009bc:
  v_mov_b32_e32 v5, v3
  global_load_b128 v[8:11], v5, s[10:11]
  v_add_nc_u32_e32 v5, s30, v5
  global_load_b128 v[12:15], v5, s[10:11]
  v_add_nc_u32_e32 v5, s30, v5
  s_waitcnt vmcnt(1)
  v_mul_f32_e32 v24, s36, v24
  v_mul_f32_e32 v25, s36, v25
  v_mul_f32_e32 v26, s36, v26
  v_mul_f32_e32 v27, s36, v27
  v_mul_f32_e32 v24, v24, v8
  v_mul_f32_e32 v25, v25, v9
  v_mul_f32_e32 v26, v26, v10
  v_mul_f32_e32 v27, v27, v11
  global_store_b128 v3, v[24:27], s[8:9]
  global_load_b128 v[8:11], v5, s[10:11]
  v_add_nc_u32_e32 v5, s30, v5
  v_add_nc_u32_e32 v3, s30, v3
  s_waitcnt vmcnt(1)
  v_mul_f32_e32 v28, s36, v28
  v_mul_f32_e32 v29, s36, v29
  v_mul_f32_e32 v30, s36, v30
  v_mul_f32_e32 v31, s36, v31
  v_mul_f32_e32 v28, v28, v12
  v_mul_f32_e32 v29, v29, v13
  v_mul_f32_e32 v30, v30, v14
  v_mul_f32_e32 v31, v31, v15
  global_store_b128 v3, v[28:31], s[8:9]
  global_load_b128 v[12:15], v5, s[10:11]
  v_add_nc_u32_e32 v5, s30, v5
  v_add_nc_u32_e32 v3, s30, v3
  s_waitcnt vmcnt(1)
  v_mul_f32_e32 v32, s36, v32
  v_mul_f32_e32 v33, s36, v33
  v_mul_f32_e32 v34, s36, v34
  v_mul_f32_e32 v35, s36, v35
  v_mul_f32_e32 v32, v32, v8
  v_mul_f32_e32 v33, v33, v9
  v_mul_f32_e32 v34, v34, v10
  v_mul_f32_e32 v35, v35, v11
  global_store_b128 v3, v[32:35], s[8:9]
  global_load_b128 v[8:11], v5, s[10:11]
  v_add_nc_u32_e32 v5, s30, v5
  v_add_nc_u32_e32 v3, s30, v3
  s_waitcnt vmcnt(1)
  v_mul_f32_e32 v36, s36, v36
  v_mul_f32_e32 v37, s36, v37
  v_mul_f32_e32 v38, s36, v38
  v_mul_f32_e32 v39, s36, v39
  v_mul_f32_e32 v36, v36, v12
  v_mul_f32_e32 v37, v37, v13
  v_mul_f32_e32 v38, v38, v14
  v_mul_f32_e32 v39, v39, v15
  global_store_b128 v3, v[36:39], s[8:9]
  v_add_nc_u32_e32 v3, s30, v3
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v40, s36, v40
  v_mul_f32_e32 v41, s36, v41
  v_mul_f32_e32 v42, s36, v42
  v_mul_f32_e32 v43, s36, v43
  v_mul_f32_e32 v40, v40, v8
  v_mul_f32_e32 v41, v41, v9
  v_mul_f32_e32 v42, v42, v10
  v_mul_f32_e32 v43, v43, v11
  global_store_b128 v3, v[40:43], s[8:9]
  s_endpgm
.LK_000b14:
  v_mov_b32_e32 v4, 0
  v_lshlrev_b32_e32 v3, 4, v0
  s_mov_b32 s30, 0x1000
.LK_000b24:
  v_cmp_gt_u32_e32 vcc_lo, s28, v3
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000bcc
  global_load_b128 v[8:11], v3, s[4:5]
  global_load_b128 v[12:15], v3, s[12:13]
  global_load_b128 v[16:19], v3, s[14:15]
  global_load_b128 v[20:23], v3, s[16:17]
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
  global_store_b128 v3, v[24:27], s[8:9]
  v_add_nc_u32_e32 v3, s30, v3
  s_mov_b32 exec_lo, s29
  s_branch .LK_000b24
.LK_000bcc:
  s_mov_b32 exec_lo, s29
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v5, 64
  ds_bpermute_b32 v5, v5, v4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s29, vcc_lo
  s_lshl_b32 s31, s24, 2
  v_mov_b32_e32 v3, s31
  ds_store_b32 v3, v4 offset:160
  s_mov_b32 exec_lo, s29
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc0 .LK_000cdc
  v_cmp_gt_u32_e32 vcc_lo, 8, v1
  v_mov_b32_e32 v4, 0
  s_and_saveexec_b32 s29, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v1
  ds_load_b32 v4, v3 offset:160
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s29
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v5, 64
  ds_bpermute_b32 v5, v5, v4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s29, vcc_lo
  v_cvt_f32_u32_e32 v6, s20
  v_rcp_f32_e32 v7, v6
  v_mul_f32_e32 v12, v6, v7
  v_sub_f32_e32 v12, 2.0, v12
  v_mul_f32_e32 v7, v7, v12
  v_mul_f32_e32 v4, v4, v7
  v_add_f32_e32 v4, s22, v4
  v_rsq_f32_e32 v5, v4
  v_mul_f32_e32 v6, 0.5, v4
  v_mul_f32_e32 v7, v5, v5
  v_mul_f32_e32 v6, v6, v7
  v_mov_b32_e32 v7, 0x3fc00000
  v_sub_f32_e32 v6, v7, v6
  v_mul_f32_e32 v5, v5, v6
  v_mov_b32_e32 v3, 0
  ds_store_b32 v3, v5 offset:192
  s_mov_b32 exec_lo, s29
.LK_000cdc:
  s_waitcnt lgkmcnt(0)
  s_waitcnt_vscnt null, 0
  s_barrier
  v_mov_b32_e32 v3, 0
  ds_load_b32 v5, v3 offset:192
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s36, v5
  s_and_b32 s21, s21, 1
  v_lshlrev_b32_e32 v3, 4, v0
  v_lshlrev_b32_e32 v5, 3, v0
  s_mov_b32 s31, 0x800
.LK_000d14:
  v_cmp_gt_u32_e32 vcc_lo, s28, v3
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000dac
  global_load_b128 v[8:11], v3, s[8:9]
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc0 .LK_000d60
  global_load_b64 v[12:13], v5, s[10:11]
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v15, 0xffff0000, v13
  v_lshlrev_b32_e32 v14, 16, v13
  v_and_b32_e32 v13, 0xffff0000, v12
  v_lshlrev_b32_e32 v12, 16, v12
  s_branch .LK_000d70
.LK_000d60:
  global_load_b128 v[12:15], v3, s[10:11]
  s_waitcnt vmcnt(0)
.LK_000d70:
  v_mul_f32_e32 v8, s36, v8
  v_mul_f32_e32 v9, s36, v9
  v_mul_f32_e32 v10, s36, v10
  v_mul_f32_e32 v11, s36, v11
  v_mul_f32_e32 v8, v8, v12
  v_mul_f32_e32 v9, v9, v13
  v_mul_f32_e32 v10, v10, v14
  v_mul_f32_e32 v11, v11, v15
  global_store_b128 v3, v[8:11], s[8:9]
  v_add_nc_u32_e32 v3, s30, v3
  v_add_nc_u32_e32 v5, s31, v5
  s_mov_b32 exec_lo, s29
  s_branch .LK_000d14
.LK_000dac:
  s_mov_b32 exec_lo, s29
  s_endpgm
