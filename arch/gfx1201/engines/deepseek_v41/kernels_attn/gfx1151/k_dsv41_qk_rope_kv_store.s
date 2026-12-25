; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[12:19], s[0:1], 0x20
  s_load_b256 s[20:27], s[0:1], 0x40
  s_load_b256 s[28:35], s[0:1], 0x60
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_lshlrev_b32_e32 v3, 3, v0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s34, 0
  s_cbranch_scc1 .LK_000048
  s_cmp_eq_u32 s34, 1
  s_cbranch_scc1 .LK_000700
  s_branch .LK_0009a0
.LK_000048:
  s_lshl_b32 s36, s31, 6
  s_cmp_lt_u32 s2, s36
  s_cbranch_scc0 .LK_00011c
  s_lshr_b32 s37, s2, 6
  s_add_u32 s38, s30, s37
  s_lshl_b32 s50, s2, 11
  s_lshr_b32 s51, s2, 21
  s_add_u32 s40, s6, s50
  s_addc_u32 s41, s7, s51
  s_lshl_b32 s50, s2, 11
  s_lshr_b32 s51, s2, 21
  s_add_u32 s42, s4, s50
  s_addc_u32 s43, s5, s51
  global_load_b64 v[4:5], v3, s[40:41]
  s_waitcnt vmcnt(0)
  v_cmp_eq_u32_e32 vcc_lo, 7, v2
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_000108
  v_lshlrev_b32_e32 v8, 2, v1
  global_load_b32 v8, v8, s[14:15]
  v_cvt_f32_u32_e32 v9, s38
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v8, v9, v8
  v_mul_f32_e32 v11, 0.15915494, v8
  v_rndne_f32_e32 v11, v11
  v_fma_f32 v18, v11, 0xc0c90000, v8
  v_fma_f32 v18, v11, 0xbafda000, v18
  v_fma_f32 v18, v11, 0xb4a22169, v18
  v_mul_f32_e32 v18, 0.15915494, v18
  v_cos_f32_e32 v9, v18
  v_sin_f32_e32 v10, v18
  v_mul_f32_e32 v11, v4, v9
  v_mul_f32_e32 v18, v5, v10
  v_sub_f32_e32 v11, v11, v18
  v_mul_f32_e32 v18, v4, v10
  v_fmac_f32_e32 v18, v5, v9
  v_mov_b32_e32 v4, v11
  v_mov_b32_e32 v5, v18
.LK_000108:
  s_mov_b32 exec_lo, s48
  global_store_b64 v3, v[4:5], s[42:43]
  s_endpgm
.LK_00011c:
  s_add_u32 s37, s36, s31
  s_cmp_lt_u32 s2, s37
  s_cbranch_scc0 .LK_000364
  s_sub_u32 s37, s2, s36
  s_add_u32 s38, s30, s37
  s_lshl_b32 s50, s37, 11
  s_lshr_b32 s51, s37, 21
  s_add_u32 s40, s8, s50
  s_addc_u32 s41, s9, s51
  global_load_b64 v[4:5], v3, s[40:41]
  global_load_b64 v[6:7], v3, s[10:11]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v8, v4, v4
  v_fmac_f32_e32 v8, v5, v5
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v9, 64
  ds_bpermute_b32 v9, v9, v8
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v8, v8, v9
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_0001b4
  v_lshlrev_b32_e32 v9, 2, v2
  ds_store_b32 v9, v8
  s_waitcnt lgkmcnt(0)
.LK_0001b4:
  s_mov_b32 exec_lo, s48
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v2
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_000228
  v_and_b32_e32 v9, 7, v1
  v_lshlrev_b32_e32 v9, 2, v9
  ds_load_b32 v8, v9
  s_waitcnt lgkmcnt(0)
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mul_f32_e32 v8, 0x3b000000, v8
  v_add_f32_e32 v8, s35, v8
  v_rsq_f32_e32 v8, v8
  v_mov_b32_e32 v9, 32
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s49, vcc_lo
  s_cbranch_execz .LK_000224
  ds_store_b32 v9, v8
  s_waitcnt lgkmcnt(0)
.LK_000224:
  s_mov_b32 exec_lo, s49
.LK_000228:
  s_mov_b32 exec_lo, s48
  s_barrier
  v_mov_b32_e32 v9, 32
  ds_load_b32 v8, v9
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v8
  v_mul_f32_e32 v4, v4, v6
  v_mul_f32_e32 v5, v5, v7
  v_cmp_eq_u32_e32 vcc_lo, 7, v2
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_0002d8
  v_lshlrev_b32_e32 v8, 2, v1
  global_load_b32 v8, v8, s[14:15]
  v_cvt_f32_u32_e32 v9, s38
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v8, v9, v8
  v_mul_f32_e32 v11, 0.15915494, v8
  v_rndne_f32_e32 v11, v11
  v_fma_f32 v18, v11, 0xc0c90000, v8
  v_fma_f32 v18, v11, 0xbafda000, v18
  v_fma_f32 v18, v11, 0xb4a22169, v18
  v_mul_f32_e32 v18, 0.15915494, v18
  v_cos_f32_e32 v9, v18
  v_sin_f32_e32 v10, v18
  v_mul_f32_e32 v11, v4, v9
  v_mul_f32_e32 v18, v5, v10
  v_sub_f32_e32 v11, v11, v18
  v_mul_f32_e32 v18, v4, v10
  v_fmac_f32_e32 v18, v5, v9
  v_mov_b32_e32 v4, v11
  v_mov_b32_e32 v5, v18
.LK_0002d8:
  s_mov_b32 exec_lo, s48
  s_sub_u32 s39, s32, 1
  s_and_b32 s40, s32, s39
  s_cmp_eq_u32 s40, 0
  s_cbranch_scc0 .LK_0002f4
  s_and_b32 s39, s38, s39
  s_branch .LK_000308
.LK_0002f4:
  s_mov_b32 s39, s38
.LK_0002f8:
  s_cmp_lt_u32 s39, s32
  s_cbranch_scc1 .LK_000308
  s_sub_u32 s39, s39, s32
  s_branch .LK_0002f8
.LK_000308:
  s_lshl_b32 s50, s39, 10
  s_lshr_b32 s51, s39, 22
  s_add_u32 s42, s12, s50
  s_addc_u32 s43, s13, s51
  v_lshrrev_b32_e32 v11, 16, v4
  v_and_b32_e32 v11, 1, v11
  v_add_nc_u32_e32 v11, 0x7fff, v11
  v_add_nc_u32_e32 v11, v4, v11
  v_lshrrev_b32_e32 v11, 16, v11
  v_lshrrev_b32_e32 v18, 16, v5
  v_and_b32_e32 v18, 1, v18
  v_add_nc_u32_e32 v18, 0x7fff, v18
  v_add_nc_u32_e32 v18, v5, v18
  v_and_b32_e32 v18, 0xffff0000, v18
  v_or_b32_e32 v10, v11, v18
  v_lshlrev_b32_e32 v11, 2, v0
  global_store_b32 v11, v10, s[42:43]
  s_endpgm
.LK_000364:
  s_cmp_eq_u32 s33, 0
  s_cbranch_scc0 .LK_000370
  s_endpgm
.LK_000370:
  s_mov_b32 s36, 0
  s_mov_b32 s37, 0
  global_load_b64 v[6:7], v3, s[20:21]
  s_waitcnt vmcnt(0)
.LK_000388:
  s_cmp_lt_u32 s36, s31
  s_cbranch_scc1 .LK_000394
  s_endpgm
.LK_000394:
  s_add_u32 s38, s30, s36
  s_lshl_b32 s50, s36, 11
  s_lshr_b32 s51, s36, 21
  s_add_u32 s40, s16, s50
  s_addc_u32 s41, s17, s51
  s_cmp_eq_u32 s33, 1
  s_cbranch_scc1 .LK_0004dc
  s_lshl_b32 s50, s36, 11
  s_lshr_b32 s51, s36, 21
  s_add_u32 s42, s18, s50
  s_addc_u32 s43, s19, s51
  s_and_b32 s39, s38, 1
  s_cmp_eq_u32 s39, 0
  s_cbranch_scc0 .LK_000414
  global_load_b64 v[4:5], v3, s[40:41]
  global_load_b64 v[12:13], v3, s[42:43]
  s_waitcnt vmcnt(0)
  global_store_b64 v3, v[4:5], s[22:23]
  global_store_b64 v3, v[12:13], s[24:25]
  s_waitcnt_vscnt null, 0
  s_barrier
  s_add_u32 s36, s36, 1
  s_branch .LK_000388
.LK_000414:
  global_load_b64 v[12:13], v3, s[22:23]
  global_load_b64 v[14:15], v3, s[24:25]
  global_load_b64 v[4:5], v3, s[40:41]
  global_load_b64 v[16:17], v3, s[42:43]
  s_waitcnt vmcnt(0)
  v_max_f32_e32 v19, v14, v16
  v_sub_f32_e32 v20, v14, v19
  v_mul_f32_e32 v20, 0x3fb8aa3b, v20
  v_exp_f32_e32 v20, v20
  v_sub_f32_e32 v21, v16, v19
  v_mul_f32_e32 v21, 0x3fb8aa3b, v21
  v_exp_f32_e32 v21, v21
  v_add_f32_e32 v22, v20, v21
  v_rcp_f32_e32 v23, v22
  v_mul_f32_e32 v24, v22, v23
  v_sub_f32_e32 v24, 2.0, v24
  v_mul_f32_e32 v23, v23, v24
  v_mul_f32_e32 v19, v12, v20
  v_fmac_f32_e32 v19, v4, v21
  v_mul_f32_e32 v4, v19, v23
  v_max_f32_e32 v19, v15, v17
  v_sub_f32_e32 v20, v15, v19
  v_mul_f32_e32 v20, 0x3fb8aa3b, v20
  v_exp_f32_e32 v20, v20
  v_sub_f32_e32 v21, v17, v19
  v_mul_f32_e32 v21, 0x3fb8aa3b, v21
  v_exp_f32_e32 v21, v21
  v_add_f32_e32 v22, v20, v21
  v_rcp_f32_e32 v23, v22
  v_mul_f32_e32 v24, v22, v23
  v_sub_f32_e32 v24, 2.0, v24
  v_mul_f32_e32 v23, v23, v24
  v_mul_f32_e32 v19, v13, v20
  v_fmac_f32_e32 v19, v5, v21
  v_mul_f32_e32 v5, v19, v23
  s_lshr_b32 s44, s38, 1
  s_sub_u32 s45, s38, 1
  s_branch .LK_0004f4
.LK_0004dc:
  global_load_b64 v[4:5], v3, s[40:41]
  s_waitcnt vmcnt(0)
  s_mov_b32 s44, s38
  s_mov_b32 s45, s38
.LK_0004f4:
  v_mul_f32_e32 v8, v4, v4
  v_fmac_f32_e32 v8, v5, v5
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v9, 64
  ds_bpermute_b32 v9, v9, v8
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v8, v8, v9
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_00054c
  v_lshlrev_b32_e32 v9, 2, v2
  ds_store_b32 v9, v8
  s_waitcnt lgkmcnt(0)
.LK_00054c:
  s_mov_b32 exec_lo, s48
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v2
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_0005c0
  v_and_b32_e32 v9, 7, v1
  v_lshlrev_b32_e32 v9, 2, v9
  ds_load_b32 v8, v9
  s_waitcnt lgkmcnt(0)
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mul_f32_e32 v8, 0x3b000000, v8
  v_add_f32_e32 v8, s35, v8
  v_rsq_f32_e32 v8, v8
  v_mov_b32_e32 v9, 32
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s49, vcc_lo
  s_cbranch_execz .LK_0005bc
  ds_store_b32 v9, v8
  s_waitcnt lgkmcnt(0)
.LK_0005bc:
  s_mov_b32 exec_lo, s49
.LK_0005c0:
  s_mov_b32 exec_lo, s48
  s_barrier
  v_mov_b32_e32 v9, 32
  ds_load_b32 v8, v9
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v8
  v_mul_f32_e32 v4, v4, v6
  v_mul_f32_e32 v5, v5, v7
  s_or_b32 s46, s26, s27
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .LK_00061c
  s_lshl_b32 s50, s37, 11
  s_lshr_b32 s51, s37, 21
  s_add_u32 s46, s26, s50
  s_addc_u32 s47, s27, s51
  global_store_b64 v3, v[4:5], s[46:47]
.LK_00061c:
  v_cmp_eq_u32_e32 vcc_lo, 7, v2
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_000698
  v_lshlrev_b32_e32 v8, 2, v1
  global_load_b32 v8, v8, s[14:15]
  v_cvt_f32_u32_e32 v9, s45
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v8, v9, v8
  v_mul_f32_e32 v11, 0.15915494, v8
  v_rndne_f32_e32 v11, v11
  v_fma_f32 v18, v11, 0xc0c90000, v8
  v_fma_f32 v18, v11, 0xbafda000, v18
  v_fma_f32 v18, v11, 0xb4a22169, v18
  v_mul_f32_e32 v18, 0.15915494, v18
  v_cos_f32_e32 v9, v18
  v_sin_f32_e32 v10, v18
  v_mul_f32_e32 v11, v4, v9
  v_mul_f32_e32 v18, v5, v10
  v_sub_f32_e32 v11, v11, v18
  v_mul_f32_e32 v18, v4, v10
  v_fmac_f32_e32 v18, v5, v9
  v_mov_b32_e32 v4, v11
  v_mov_b32_e32 v5, v18
.LK_000698:
  s_mov_b32 exec_lo, s48
  s_lshl_b32 s50, s44, 10
  s_lshr_b32 s51, s44, 22
  s_add_u32 s46, s28, s50
  s_addc_u32 s47, s29, s51
  v_lshrrev_b32_e32 v11, 16, v4
  v_and_b32_e32 v11, 1, v11
  v_add_nc_u32_e32 v11, 0x7fff, v11
  v_add_nc_u32_e32 v11, v4, v11
  v_lshrrev_b32_e32 v11, 16, v11
  v_lshrrev_b32_e32 v18, 16, v5
  v_and_b32_e32 v18, 1, v18
  v_add_nc_u32_e32 v18, 0x7fff, v18
  v_add_nc_u32_e32 v18, v5, v18
  v_and_b32_e32 v18, 0xffff0000, v18
  v_or_b32_e32 v10, v11, v18
  v_lshlrev_b32_e32 v11, 2, v0
  global_store_b32 v11, v10, s[46:47]
  s_add_u32 s37, s37, 1
  s_add_u32 s36, s36, 1
  s_branch .LK_000388
.LK_000700:
  s_lshl_b32 s36, s31, 5
  s_cmp_lt_u32 s2, s36
  s_cbranch_scc0 .LK_0007d4
  s_lshr_b32 s37, s2, 5
  s_add_u32 s38, s30, s37
  s_lshl_b32 s50, s2, 9
  s_lshr_b32 s51, s2, 23
  s_add_u32 s40, s6, s50
  s_addc_u32 s41, s7, s51
  s_lshl_b32 s50, s2, 9
  s_lshr_b32 s51, s2, 23
  s_add_u32 s42, s4, s50
  s_addc_u32 s43, s5, s51
  global_load_b64 v[4:5], v3, s[40:41]
  s_waitcnt vmcnt(0)
  v_cmp_eq_u32_e32 vcc_lo, 1, v2
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_0007c0
  v_lshlrev_b32_e32 v8, 2, v1
  global_load_b32 v8, v8, s[14:15]
  v_cvt_f32_u32_e32 v9, s38
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v8, v9, v8
  v_mul_f32_e32 v11, 0.15915494, v8
  v_rndne_f32_e32 v11, v11
  v_fma_f32 v18, v11, 0xc0c90000, v8
  v_fma_f32 v18, v11, 0xbafda000, v18
  v_fma_f32 v18, v11, 0xb4a22169, v18
  v_mul_f32_e32 v18, 0.15915494, v18
  v_cos_f32_e32 v9, v18
  v_sin_f32_e32 v10, v18
  v_mul_f32_e32 v11, v4, v9
  v_mul_f32_e32 v18, v5, v10
  v_sub_f32_e32 v11, v11, v18
  v_mul_f32_e32 v18, v4, v10
  v_fmac_f32_e32 v18, v5, v9
  v_mov_b32_e32 v4, v11
  v_mov_b32_e32 v5, v18
.LK_0007c0:
  s_mov_b32 exec_lo, s48
  global_store_b64 v3, v[4:5], s[42:43]
  s_endpgm
.LK_0007d4:
  s_sub_u32 s37, s2, s36
  s_cmp_eq_u32 s33, 2
  s_cbranch_scc1 .LK_0007ec
  s_add_u32 s44, s30, s37
  s_mov_b32 s45, s44
  s_branch .LK_0007f8
.LK_0007ec:
  s_lshr_b32 s44, s30, 1
  s_add_u32 s44, s44, s37
  s_lshl_b32 s45, s44, 1
.LK_0007f8:
  s_lshl_b32 s50, s37, 9
  s_lshr_b32 s51, s37, 23
  s_add_u32 s40, s8, s50
  s_addc_u32 s41, s9, s51
  global_load_b64 v[4:5], v3, s[40:41]
  global_load_b64 v[6:7], v3, s[10:11]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v8, v4, v4
  v_fmac_f32_e32 v8, v5, v5
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v9, 64
  ds_bpermute_b32 v9, v9, v8
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v8, v8, v9
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_00087c
  v_lshlrev_b32_e32 v9, 2, v2
  ds_store_b32 v9, v8
  s_waitcnt lgkmcnt(0)
.LK_00087c:
  s_mov_b32 exec_lo, s48
  s_barrier
  v_mov_b32_e32 v9, 0
  ds_load_b32 v8, v9
  ds_load_b32 v10, v9 offset:4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v8, v8, v10
  v_mul_f32_e32 v8, 0x3c000000, v8
  v_add_f32_e32 v8, s35, v8
  v_rsq_f32_e32 v8, v8
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v8
  v_mul_f32_e32 v4, v4, v6
  v_mul_f32_e32 v5, v5, v7
  v_cmp_eq_u32_e32 vcc_lo, 1, v2
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_000940
  v_lshlrev_b32_e32 v8, 2, v1
  global_load_b32 v8, v8, s[14:15]
  v_cvt_f32_u32_e32 v9, s45
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v8, v9, v8
  v_mul_f32_e32 v11, 0.15915494, v8
  v_rndne_f32_e32 v11, v11
  v_fma_f32 v18, v11, 0xc0c90000, v8
  v_fma_f32 v18, v11, 0xbafda000, v18
  v_fma_f32 v18, v11, 0xb4a22169, v18
  v_mul_f32_e32 v18, 0.15915494, v18
  v_cos_f32_e32 v9, v18
  v_sin_f32_e32 v10, v18
  v_mul_f32_e32 v11, v4, v9
  v_mul_f32_e32 v18, v5, v10
  v_sub_f32_e32 v11, v11, v18
  v_mul_f32_e32 v18, v4, v10
  v_fmac_f32_e32 v18, v5, v9
  v_mov_b32_e32 v4, v11
  v_mov_b32_e32 v5, v18
.LK_000940:
  s_mov_b32 exec_lo, s48
  s_lshl_b32 s50, s44, 8
  s_lshr_b32 s51, s44, 24
  s_add_u32 s42, s12, s50
  s_addc_u32 s43, s13, s51
  v_lshrrev_b32_e32 v11, 16, v4
  v_and_b32_e32 v11, 1, v11
  v_add_nc_u32_e32 v11, 0x7fff, v11
  v_add_nc_u32_e32 v11, v4, v11
  v_lshrrev_b32_e32 v11, 16, v11
  v_lshrrev_b32_e32 v18, 16, v5
  v_and_b32_e32 v18, 1, v18
  v_add_nc_u32_e32 v18, 0x7fff, v18
  v_add_nc_u32_e32 v18, v5, v18
  v_and_b32_e32 v18, 0xffff0000, v18
  v_or_b32_e32 v10, v11, v18
  v_lshlrev_b32_e32 v11, 2, v0
  global_store_b32 v11, v10, s[42:43]
  s_endpgm
.LK_0009a0:
  s_mov_b32 s36, 0x1400
  s_mul_i32 s37, s2, s36
  s_mul_hi_u32 s38, s2, s36
  s_add_u32 s40, s6, s37
  s_addc_u32 s41, s7, s38
  s_add_u32 s42, s4, s37
  s_addc_u32 s43, s5, s38
  v_lshlrev_b32_e32 v3, 2, v0
  s_mov_b32 s44, 0x1000
  s_add_u32 s46, s40, s44
  s_addc_u32 s47, s41, 0
  s_add_u32 s50, s10, s44
  s_addc_u32 s51, s11, 0
  s_add_u32 s52, s42, s44
  s_addc_u32 s53, s43, 0
  global_load_b32 v12, v3, s[40:41]
  global_load_b32 v13, v3, s[40:41] offset:1024
  global_load_b32 v14, v3, s[40:41] offset:2048
  global_load_b32 v15, v3, s[40:41] offset:3072
  global_load_b32 v16, v3, s[46:47]
  global_load_b32 v17, v3, s[10:11]
  global_load_b32 v18, v3, s[10:11] offset:1024
  global_load_b32 v19, v3, s[10:11] offset:2048
  global_load_b32 v20, v3, s[10:11] offset:3072
  global_load_b32 v21, v3, s[50:51]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v8, v12, v12
  v_fmac_f32_e32 v8, v13, v13
  v_fmac_f32_e32 v8, v14, v14
  v_fmac_f32_e32 v8, v15, v15
  v_fmac_f32_e32 v8, v16, v16
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v9, 64
  ds_bpermute_b32 v9, v9, v8
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v8, v8, v9
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_000ac4
  v_lshlrev_b32_e32 v9, 2, v2
  ds_store_b32 v9, v8
  s_waitcnt lgkmcnt(0)
.LK_000ac4:
  s_mov_b32 exec_lo, s48
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v2
  s_and_saveexec_b32 s48, vcc_lo
  s_cbranch_execz .LK_000b38
  v_and_b32_e32 v9, 7, v1
  v_lshlrev_b32_e32 v9, 2, v9
  ds_load_b32 v8, v9
  s_waitcnt lgkmcnt(0)
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mul_f32_e32 v8, 0x3a4ccccd, v8
  v_add_f32_e32 v8, s35, v8
  v_rsq_f32_e32 v8, v8
  v_mov_b32_e32 v9, 32
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s49, vcc_lo
  s_cbranch_execz .LK_000b34
  ds_store_b32 v9, v8
  s_waitcnt lgkmcnt(0)
.LK_000b34:
  s_mov_b32 exec_lo, s49
.LK_000b38:
  s_mov_b32 exec_lo, s48
  s_barrier
  v_mov_b32_e32 v9, 32
  ds_load_b32 v8, v9
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v12, v12, v8
  v_mul_f32_e32 v12, v12, v17
  v_mul_f32_e32 v13, v13, v8
  v_mul_f32_e32 v13, v13, v18
  v_mul_f32_e32 v14, v14, v8
  v_mul_f32_e32 v14, v14, v19
  v_mul_f32_e32 v15, v15, v8
  v_mul_f32_e32 v15, v15, v20
  v_mul_f32_e32 v16, v16, v8
  v_mul_f32_e32 v16, v16, v21
  global_store_b32 v3, v12, s[42:43]
  global_store_b32 v3, v13, s[42:43] offset:1024
  global_store_b32 v3, v14, s[42:43] offset:2048
  global_store_b32 v3, v15, s[42:43] offset:3072
  global_store_b32 v3, v16, s[52:53]
  s_endpgm
