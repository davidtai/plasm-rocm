; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b128 s[40:43], s[0:1], 0x50
  s_load_b128 s[44:47], s[0:1], 0x60
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s43, 0
  s_cbranch_scc1 .LK_00004c
  s_cmp_eq_u32 s43, 1
  s_cbranch_scc1 .LK_00029c
  s_cmp_eq_u32 s43, 2
  s_cbranch_scc1 .LK_000b78
  s_cmp_eq_u32 s43, 3
  s_cbranch_scc1 .LK_000e1c
  s_cmp_eq_u32 s43, 4
  s_cbranch_scc1 .LK_001ab8
  s_cmp_eq_u32 s43, 5
  s_cbranch_scc1 .LK_0021ec
  s_endpgm
.LK_00004c:
  s_cmp_lt_u32 s2, s40
  s_cbranch_scc0 .LK_0024f8
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s18, s2, 2
  s_add_u32 s14, s14, s18
  s_addc_u32 s15, s15, 0
  s_load_b32 s16, s[14:15], 0x0
  s_waitcnt lgkmcnt(0)
  s_or_b32 s18, s6, s7
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_0000bc
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s20, vcc_lo
  s_lshl_b32 s18, s2, 4
  v_mov_b32_e32 v2, s18
  v_mov_b32_e32 v4, 1.0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  global_store_b128 v2, v[4:7], s[6:7]
  s_mov_b32 exec_lo, s20
.LK_0000bc:
  s_lshl_b32 s18, s41, 4
  s_mul_i32 s22, s2, s18
  s_mul_hi_u32 s23, s2, s18
  s_add_u32 s4, s4, s22
  s_addc_u32 s5, s5, s23
  s_lshr_b32 s21, s41, 1
  s_mul_i32 s22, s16, s21
  s_mul_hi_u32 s23, s16, s21
  s_add_u32 s8, s8, s22
  s_addc_u32 s9, s9, s23
  s_lshr_b32 s21, s41, 5
  s_mul_i32 s22, s16, s21
  s_mul_hi_u32 s23, s16, s21
  s_add_u32 s10, s10, s22
  s_addc_u32 s11, s11, s23
  s_add_u32 s12, s12, s22
  s_addc_u32 s13, s13, s23
  s_lshr_b32 s19, s41, 3
  s_lshl_b32 s21, s41, 2
  s_mov_b32 s24, 0x100
  v_mov_b32_e32 v1, v0
.LK_000114:
  v_cmp_gt_u32_e32 vcc_lo, s19, v1
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_000294
  v_lshlrev_b32_e32 v2, 2, v1
  v_lshrrev_b32_e32 v3, 3, v1
  v_lshlrev_b32_e32 v3, 1, v3
  global_load_b32 v4, v2, s[8:9]
  global_load_u16 v5, v3, s[10:11]
  global_load_u16 v6, v3, s[12:13]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v5, 16, v5
  v_lshlrev_b32_e32 v6, 16, v6
  v_bfe_u32 v8, v4, 0, 4
  v_cvt_f32_u32_e32 v8, v8
  v_mul_f32_e32 v8, v8, v5
  v_add_f32_e32 v8, v8, v6
  v_bfe_u32 v9, v4, 4, 4
  v_cvt_f32_u32_e32 v9, v9
  v_mul_f32_e32 v9, v9, v5
  v_add_f32_e32 v9, v9, v6
  v_bfe_u32 v10, v4, 8, 4
  v_cvt_f32_u32_e32 v10, v10
  v_mul_f32_e32 v10, v10, v5
  v_add_f32_e32 v10, v10, v6
  v_bfe_u32 v11, v4, 12, 4
  v_cvt_f32_u32_e32 v11, v11
  v_mul_f32_e32 v11, v11, v5
  v_add_f32_e32 v11, v11, v6
  v_bfe_u32 v12, v4, 16, 4
  v_cvt_f32_u32_e32 v12, v12
  v_mul_f32_e32 v12, v12, v5
  v_add_f32_e32 v12, v12, v6
  v_bfe_u32 v13, v4, 20, 4
  v_cvt_f32_u32_e32 v13, v13
  v_mul_f32_e32 v13, v13, v5
  v_add_f32_e32 v13, v13, v6
  v_bfe_u32 v14, v4, 24, 4
  v_cvt_f32_u32_e32 v14, v14
  v_mul_f32_e32 v14, v14, v5
  v_add_f32_e32 v14, v14, v6
  v_bfe_u32 v15, v4, 28, 4
  v_cvt_f32_u32_e32 v15, v15
  v_mul_f32_e32 v15, v15, v5
  v_add_f32_e32 v15, v15, v6
  v_lshlrev_b32_e32 v2, 5, v1
  s_mov_b32 s26, s4
  s_mov_b32 s27, s5
  global_store_b128 v2, v[8:11], s[26:27]
  global_store_b128 v2, v[12:15], s[26:27] offset:16
  s_add_u32 s26, s26, s21
  s_addc_u32 s27, s27, 0
  global_store_b128 v2, v[8:11], s[26:27]
  global_store_b128 v2, v[12:15], s[26:27] offset:16
  s_add_u32 s26, s26, s21
  s_addc_u32 s27, s27, 0
  global_store_b128 v2, v[8:11], s[26:27]
  global_store_b128 v2, v[12:15], s[26:27] offset:16
  s_add_u32 s26, s26, s21
  s_addc_u32 s27, s27, 0
  global_store_b128 v2, v[8:11], s[26:27]
  global_store_b128 v2, v[12:15], s[26:27] offset:16
  s_add_u32 s26, s26, s21
  s_addc_u32 s27, s27, 0
  v_add_nc_u32_e32 v1, s24, v1
  s_mov_b32 exec_lo, s20
  s_branch .LK_000114
.LK_000294:
  s_mov_b32 exec_lo, s20
  s_endpgm
.LK_00029c:
  s_cmp_lt_u32 s2, s40
  s_cbranch_scc0 .LK_0024f8
  s_mov_b32 s20, s41
  s_mov_b32 s21, s45
  s_mov_b32 s22, s46
  s_mov_b32 s23, s47
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc0 .LK_0002c4
  s_mov_b32 s22, 0x1e3ce508
.LK_0002c4:
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc0 .LK_0002d4
  s_mov_b32 s23, 0x358637bd
.LK_0002d4:
  s_load_b128 s[4:7], s[0:1], 0x20
  s_load_b64 s[8:9], s[0:1], 0x30
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s24, v2
  s_lshl_b32 s25, s20, 2
  s_lshl_b32 s26, s25, 2
  s_mul_i32 s28, s2, s26
  s_mul_hi_u32 s29, s2, s26
  s_add_u32 s4, s4, s28
  s_addc_u32 s5, s5, s29
  s_or_b32 s28, s6, s7
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .LK_000324
  s_lshl_b32 s28, s2, 4
  s_add_u32 s6, s6, s28
  s_addc_u32 s7, s7, 0
.LK_000324:
  v_mov_b32_e32 v4, 0
  v_lshlrev_b32_e32 v3, 4, v0
  s_mov_b32 s28, 0x1000
.LK_000334:
  v_cmp_gt_u32_e32 vcc_lo, s26, v3
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_00036c
  global_load_b128 v[8:11], v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v8, v8
  v_fmac_f32_e32 v4, v9, v9
  v_fmac_f32_e32 v4, v10, v10
  v_fmac_f32_e32 v4, v11, v11
  v_add_nc_u32_e32 v3, s28, v3
  s_mov_b32 exec_lo, s29
  s_branch .LK_000334
.LK_00036c:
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
  s_lshl_b32 s28, s24, 2
  v_mov_b32_e32 v3, s28
  ds_store_b32 v3, v4
  s_mov_b32 exec_lo, s29
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc0 .LK_00047c
  v_cmp_gt_u32_e32 vcc_lo, 8, v1
  v_mov_b32_e32 v4, 0
  s_and_saveexec_b32 s29, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v1
  ds_load_b32 v4, v3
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
  v_cvt_f32_u32_e32 v6, s25
  v_rcp_f32_e32 v7, v6
  v_mul_f32_e32 v8, v6, v7
  v_sub_f32_e32 v8, 2.0, v8
  v_mul_f32_e32 v7, v7, v8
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
  ds_store_b32 v3, v5
  s_mov_b32 exec_lo, s29
.LK_00047c:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32_e32 v3, 0
  ds_load_b32 v5, v3
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s27, v5
  s_barrier
  s_mul_i32 s28, s24, 3
  s_mul_i32 s30, s28, s26
  s_mul_hi_u32 s31, s28, s26
  s_add_u32 s10, s8, s30
  s_addc_u32 s11, s9, s31
  s_add_u32 s12, s10, s26
  s_addc_u32 s13, s11, 0
  s_add_u32 s14, s12, s26
  s_addc_u32 s15, s13, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_lshlrev_b32_e32 v3, 4, v1
  s_mov_b32 s30, 0x200
  s_mov_b32 s31, 0
.LK_0004e4:
  s_cmp_lt_u32 s31, s26
  s_cbranch_scc0 .LK_00055c
  global_load_b128 v[8:11], v3, s[4:5]
  global_load_b128 v[12:15], v3, s[10:11]
  global_load_b128 v[16:19], v3, s[12:13]
  global_load_b128 v[20:23], v3, s[14:15]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v8, v12
  v_fmac_f32_e32 v4, v9, v13
  v_fmac_f32_e32 v4, v10, v14
  v_fmac_f32_e32 v4, v11, v15
  v_fmac_f32_e32 v5, v8, v16
  v_fmac_f32_e32 v5, v9, v17
  v_fmac_f32_e32 v5, v10, v18
  v_fmac_f32_e32 v5, v11, v19
  v_fmac_f32_e32 v6, v8, v20
  v_fmac_f32_e32 v6, v9, v21
  v_fmac_f32_e32 v6, v10, v22
  v_fmac_f32_e32 v6, v11, v23
  v_add_nc_u32_e32 v3, s30, v3
  s_add_u32 s31, s31, s30
  s_branch .LK_0004e4
.LK_00055c:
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
  v_mul_f32_e32 v4, s27, v4
  v_mul_f32_e32 v5, s27, v5
  v_mul_f32_e32 v6, s27, v6
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s29, vcc_lo
  s_lshl_b32 s30, s28, 2
  v_mov_b32_e32 v3, s30
  ds_store_b32 v3, v4
  ds_store_b32 v3, v5 offset:4
  ds_store_b32 v3, v6 offset:8
  s_mov_b32 exec_lo, s29
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc0 .LK_000838
  s_load_b64 s[10:11], s[0:1], 0x8
  s_load_b64 s[12:13], s[0:1], 0x10
  s_load_b64 s[14:15], s[0:1], 0x18
  s_load_b128 s[16:19], s[0:1], 0x38
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s28, s2, 4
  s_add_u32 s10, s10, s28
  s_addc_u32 s11, s11, 0
  s_add_u32 s12, s12, s28
  s_addc_u32 s13, s13, 0
  s_lshl_b32 s28, s2, 6
  s_add_u32 s14, s14, s28
  s_addc_u32 s15, s15, 0
  s_load_b64 s[32:33], s[16:17], 0x0
  s_load_b32 s34, s[16:17], 0x8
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
.LK_0007b4:
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .LK_0007e8
  v_mov_b32_e32 v5, v4
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_e32 v5, s23, v5
  v_rcp_f32_e32 v6, v5
  v_mul_f32_e32 v7, v5, v6
  v_sub_f32_e32 v7, 2.0, v7
  v_mul_f32_e32 v6, v6, v7
  v_mul_f32_e32 v4, v4, v6
.LK_0007e8:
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
  s_cbranch_scc1 .LK_0007b4
  v_cmp_gt_u32_e32 vcc_lo, 16, v1
  s_and_saveexec_b32 s29, vcc_lo
  global_store_b32 v3, v4, s[14:15]
  s_mov_b32 exec_lo, s29
.LK_000838:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_load_b64 s[8:9], s[0:1], 0x0
  s_load_b64 s[10:11], s[0:1], 0x48
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s28, s20, 2
  s_mul_i32 s30, s2, s28
  s_mul_hi_u32 s31, s2, s28
  s_add_u32 s8, s8, s30
  s_addc_u32 s9, s9, s31
  s_or_b32 s30, s6, s7
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .LK_000888
  s_load_b128 s[32:35], s[6:7], 0x0
  s_waitcnt lgkmcnt(0)
  s_branch .LK_0008c0
.LK_000888:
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
.LK_0008c0:
  s_add_u32 s12, s4, s28
  s_addc_u32 s13, s5, 0
  s_add_u32 s14, s12, s28
  s_addc_u32 s15, s13, 0
  s_add_u32 s16, s14, s28
  s_addc_u32 s17, s15, 0
  v_mov_b32_e32 v4, 0
  v_lshlrev_b32_e32 v3, 4, v0
  s_mov_b32 s30, 0x1000
.LK_0008e8:
  v_cmp_gt_u32_e32 vcc_lo, s28, v3
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000990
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
  s_branch .LK_0008e8
.LK_000990:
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
  ds_store_b32 v3, v4
  s_mov_b32 exec_lo, s29
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc0 .LK_000aa0
  v_cmp_gt_u32_e32 vcc_lo, 8, v1
  v_mov_b32_e32 v4, 0
  s_and_saveexec_b32 s29, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v1
  ds_load_b32 v4, v3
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
  ds_store_b32 v3, v5
  s_mov_b32 exec_lo, s29
.LK_000aa0:
  s_waitcnt lgkmcnt(0)
  s_waitcnt_vscnt null, 0
  s_barrier
  v_mov_b32_e32 v3, 0
  ds_load_b32 v5, v3
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s36, v5
  s_and_b32 s21, s21, 1
  v_lshlrev_b32_e32 v3, 4, v0
  v_lshlrev_b32_e32 v5, 3, v0
  s_mov_b32 s31, 0x800
.LK_000ad8:
  v_cmp_gt_u32_e32 vcc_lo, s28, v3
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000b70
  global_load_b128 v[8:11], v3, s[8:9]
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc0 .LK_000b24
  global_load_b64 v[12:13], v5, s[10:11]
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v15, 0xffff0000, v13
  v_lshlrev_b32_e32 v14, 16, v13
  v_and_b32_e32 v13, 0xffff0000, v12
  v_lshlrev_b32_e32 v12, 16, v12
  s_branch .LK_000b34
.LK_000b24:
  global_load_b128 v[12:15], v3, s[10:11]
  s_waitcnt vmcnt(0)
.LK_000b34:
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
  s_branch .LK_000ad8
.LK_000b70:
  s_mov_b32 exec_lo, s29
  s_endpgm
.LK_000b78:
  s_cmp_lt_u32 s2, s40
  s_cbranch_scc0 .LK_0024f8
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[12:13], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s17, s41, 2
  s_lshl_b32 s18, s41, 4
  s_mul_i32 s14, s2, s18
  s_mul_hi_u32 s15, s2, s18
  s_add_u32 s4, s4, s14
  s_addc_u32 s5, s5, s15
  s_add_u32 s6, s6, s14
  s_addc_u32 s7, s7, s15
  s_mul_i32 s14, s2, s17
  s_mul_hi_u32 s15, s2, s17
  s_add_u32 s8, s8, s14
  s_addc_u32 s9, s9, s15
  s_lshl_b32 s14, s2, 4
  s_add_u32 s10, s10, s14
  s_addc_u32 s11, s11, 0
  s_lshl_b32 s14, s2, 6
  s_add_u32 s12, s12, s14
  s_addc_u32 s13, s13, 0
  s_load_b128 s[20:23], s[10:11], 0x0
  s_load_b128 s[24:27], s[12:13], 0x0
  s_load_b128 s[28:31], s[12:13], 0x10
  s_load_b128 s[32:35], s[12:13], 0x20
  s_load_b128 s[36:39], s[12:13], 0x30
  s_waitcnt lgkmcnt(0)
  s_add_u32 s10, s6, s17
  s_addc_u32 s11, s7, 0
  s_add_u32 s12, s10, s17
  s_addc_u32 s13, s11, 0
  s_add_u32 s14, s12, s17
  s_addc_u32 s15, s13, 0
  v_lshlrev_b32_e32 v2, 4, v0
  s_mov_b32 s18, 0x1000
.LK_000c2c:
  v_cmp_gt_u32_e32 vcc_lo, s17, v2
  s_and_saveexec_b32 s16, vcc_lo
  s_cbranch_execz .LK_000e14
  global_load_b128 v[4:7], v2, s[8:9]
  global_load_b128 v[8:11], v2, s[6:7]
  global_load_b128 v[12:15], v2, s[10:11]
  global_load_b128 v[16:19], v2, s[12:13]
  global_load_b128 v[20:23], v2, s[14:15]
  s_waitcnt vmcnt(0)
  s_mov_b32 s48, s4
  s_mov_b32 s49, s5
  v_mul_f32_e32 v24, s20, v4
  v_mul_f32_e32 v25, s20, v5
  v_mul_f32_e32 v26, s20, v6
  v_mul_f32_e32 v27, s20, v7
  v_fmac_f32_e32 v24, s24, v8
  v_fmac_f32_e32 v25, s24, v9
  v_fmac_f32_e32 v26, s24, v10
  v_fmac_f32_e32 v27, s24, v11
  v_fmac_f32_e32 v24, s28, v12
  v_fmac_f32_e32 v25, s28, v13
  v_fmac_f32_e32 v26, s28, v14
  v_fmac_f32_e32 v27, s28, v15
  v_fmac_f32_e32 v24, s32, v16
  v_fmac_f32_e32 v25, s32, v17
  v_fmac_f32_e32 v26, s32, v18
  v_fmac_f32_e32 v27, s32, v19
  v_fmac_f32_e32 v24, s36, v20
  v_fmac_f32_e32 v25, s36, v21
  v_fmac_f32_e32 v26, s36, v22
  v_fmac_f32_e32 v27, s36, v23
  global_store_b128 v2, v[24:27], s[48:49]
  s_add_u32 s48, s48, s17
  s_addc_u32 s49, s49, 0
  v_mul_f32_e32 v24, s21, v4
  v_mul_f32_e32 v25, s21, v5
  v_mul_f32_e32 v26, s21, v6
  v_mul_f32_e32 v27, s21, v7
  v_fmac_f32_e32 v24, s25, v8
  v_fmac_f32_e32 v25, s25, v9
  v_fmac_f32_e32 v26, s25, v10
  v_fmac_f32_e32 v27, s25, v11
  v_fmac_f32_e32 v24, s29, v12
  v_fmac_f32_e32 v25, s29, v13
  v_fmac_f32_e32 v26, s29, v14
  v_fmac_f32_e32 v27, s29, v15
  v_fmac_f32_e32 v24, s33, v16
  v_fmac_f32_e32 v25, s33, v17
  v_fmac_f32_e32 v26, s33, v18
  v_fmac_f32_e32 v27, s33, v19
  v_fmac_f32_e32 v24, s37, v20
  v_fmac_f32_e32 v25, s37, v21
  v_fmac_f32_e32 v26, s37, v22
  v_fmac_f32_e32 v27, s37, v23
  global_store_b128 v2, v[24:27], s[48:49]
  s_add_u32 s48, s48, s17
  s_addc_u32 s49, s49, 0
  v_mul_f32_e32 v24, s22, v4
  v_mul_f32_e32 v25, s22, v5
  v_mul_f32_e32 v26, s22, v6
  v_mul_f32_e32 v27, s22, v7
  v_fmac_f32_e32 v24, s26, v8
  v_fmac_f32_e32 v25, s26, v9
  v_fmac_f32_e32 v26, s26, v10
  v_fmac_f32_e32 v27, s26, v11
  v_fmac_f32_e32 v24, s30, v12
  v_fmac_f32_e32 v25, s30, v13
  v_fmac_f32_e32 v26, s30, v14
  v_fmac_f32_e32 v27, s30, v15
  v_fmac_f32_e32 v24, s34, v16
  v_fmac_f32_e32 v25, s34, v17
  v_fmac_f32_e32 v26, s34, v18
  v_fmac_f32_e32 v27, s34, v19
  v_fmac_f32_e32 v24, s38, v20
  v_fmac_f32_e32 v25, s38, v21
  v_fmac_f32_e32 v26, s38, v22
  v_fmac_f32_e32 v27, s38, v23
  global_store_b128 v2, v[24:27], s[48:49]
  s_add_u32 s48, s48, s17
  s_addc_u32 s49, s49, 0
  v_mul_f32_e32 v24, s23, v4
  v_mul_f32_e32 v25, s23, v5
  v_mul_f32_e32 v26, s23, v6
  v_mul_f32_e32 v27, s23, v7
  v_fmac_f32_e32 v24, s27, v8
  v_fmac_f32_e32 v25, s27, v9
  v_fmac_f32_e32 v26, s27, v10
  v_fmac_f32_e32 v27, s27, v11
  v_fmac_f32_e32 v24, s31, v12
  v_fmac_f32_e32 v25, s31, v13
  v_fmac_f32_e32 v26, s31, v14
  v_fmac_f32_e32 v27, s31, v15
  v_fmac_f32_e32 v24, s35, v16
  v_fmac_f32_e32 v25, s35, v17
  v_fmac_f32_e32 v26, s35, v18
  v_fmac_f32_e32 v27, s35, v19
  v_fmac_f32_e32 v24, s39, v20
  v_fmac_f32_e32 v25, s39, v21
  v_fmac_f32_e32 v26, s39, v22
  v_fmac_f32_e32 v27, s39, v23
  global_store_b128 v2, v[24:27], s[48:49]
  v_add_nc_u32_e32 v2, s18, v2
  s_mov_b32 exec_lo, s16
  s_branch .LK_000c2c
.LK_000e14:
  s_mov_b32 exec_lo, s16
  s_endpgm
.LK_000e1c:
  s_cmp_eq_u32 s44, 1
  s_cbranch_scc1 .LK_000fb8
  s_load_b128 s[4:7], s[0:1], 0x0
  s_load_b64 s[8:9], s[0:1], 0x10
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s13, v2
  s_add_u32 s14, s42, 7
  s_lshr_b32 s14, s14, 3
  s_mov_b32 s15, 0
  s_mov_b32 s16, s2
.LK_000e54:
  s_cmp_lt_u32 s16, s14
  s_cbranch_scc1 .LK_000e68
  s_sub_u32 s16, s16, s14
  s_add_u32 s15, s15, 1
  s_branch .LK_000e54
.LK_000e68:
  s_cmp_lt_u32 s15, s40
  s_cbranch_scc0 .LK_0024f8
  s_lshl_b32 s16, s16, 3
  s_add_u32 s16, s16, s13
  s_cmp_lt_u32 s16, s42
  s_cbranch_scc0 .LK_0024f8
  s_and_b32 s12, s45, 1
  s_lshl_b32 s14, s41, 2
  s_mul_i32 s17, s15, s14
  s_mul_hi_u32 s18, s15, s14
  s_add_u32 s6, s6, s17
  s_addc_u32 s7, s7, s18
  s_lshl_b32 s17, s41, 1
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .LK_000ea8
  s_mov_b32 s17, s14
.LK_000ea8:
  s_mul_i32 s18, s16, s17
  s_mul_hi_u32 s19, s16, s17
  s_add_u32 s8, s8, s18
  s_addc_u32 s9, s9, s19
  s_mul_i32 s17, s15, s42
  s_add_u32 s17, s17, s16
  s_lshl_b32 s17, s17, 2
  s_add_u32 s4, s4, s17
  s_addc_u32 s5, s5, 0
  v_mov_b32_e32 v4, 0
  v_lshlrev_b32_e32 v3, 4, v1
  v_lshlrev_b32_e32 v5, 3, v1
  s_mov_b32 s18, 0x200
  s_mov_b32 s19, 0x100
.LK_000ee8:
  v_cmp_gt_u32_e32 vcc_lo, s14, v3
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_000f64
  global_load_b128 v[8:11], v3, s[6:7]
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc0 .LK_000f34
  global_load_b64 v[12:13], v5, s[8:9]
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v15, 0xffff0000, v13
  v_lshlrev_b32_e32 v14, 16, v13
  v_and_b32_e32 v13, 0xffff0000, v12
  v_lshlrev_b32_e32 v12, 16, v12
  s_branch .LK_000f44
.LK_000f34:
  global_load_b128 v[12:15], v3, s[8:9]
  s_waitcnt vmcnt(0)
.LK_000f44:
  v_fmac_f32_e32 v4, v8, v12
  v_fmac_f32_e32 v4, v9, v13
  v_fmac_f32_e32 v4, v10, v14
  v_fmac_f32_e32 v4, v11, v15
  v_add_nc_u32_e32 v3, s18, v3
  v_add_nc_u32_e32 v5, s19, v5
  s_mov_b32 exec_lo, s20
  s_branch .LK_000ee8
.LK_000f64:
  s_mov_b32 exec_lo, s20
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v6, 64
  ds_bpermute_b32 v6, v6, v4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v6
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s20, vcc_lo
  v_mov_b32_e32 v3, 0
  global_store_b32 v3, v4, s[4:5]
  s_endpgm
.LK_000fb8:
  v_and_b32_e32 v40, 31, v0
  v_lshrrev_b32_e32 v41, 5, v0
  v_readfirstlane_b32 s13, v41
  s_lshl_b32 s14, s2, 3
  s_add_u32 s14, s14, s13
  s_cmp_lt_u32 s14, s40
  s_cbranch_scc0 .LK_0024f8
  s_load_b256 s[4:11], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s18, s46
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc0 .LK_000ff4
  s_mov_b32 s18, 0x3fc00000
.LK_000ff4:
  s_mov_b32 s19, s42
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc0 .LK_001008
  s_mov_b32 s19, 0x180
.LK_001008:
  s_or_b32 s24, s10, s11
  s_mul_i32 s15, s14, 24
  s_add_u32 s4, s4, s15
  s_addc_u32 s5, s5, 0
  s_add_u32 s6, s6, s15
  s_addc_u32 s7, s7, 0
  s_mul_i32 s15, s14, s19
  s_lshl_b32 s15, s15, 2
  s_add_u32 s8, s8, s15
  s_addc_u32 s9, s9, 0
  v_lshlrev_b32_e32 v1, 2, v40
  s_mov_b32 s20, 0xbfb8aa3b
  s_mov_b32 s21, 0x3f317218
  s_mov_b32 s22, 0xff800000
  v_mov_b32_e32 v39, v40
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v16, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_0010dc
  global_load_b32 v28, v1, s[8:9]
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_001088
  global_load_b32 v29, v1, s[10:11]
.LK_001088:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0x7fffffff, v28
  v_mul_f32_e32 v30, s20, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v31, 1.0, v30
  v_log_f32_e32 v32, v31
  v_mul_f32_e32 v32, s21, v32
  v_add_f32_e32 v33, -1.0, v31
  v_rcp_f32_e32 v34, v33
  v_mul_f32_e32 v35, v33, v34
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v34, v34, v35
  v_mul_f32_e32 v32, v32, v34
  v_mul_f32_e32 v32, v30, v32
  v_cmp_eq_f32_e32 vcc_lo, 1.0, v31
  v_cndmask_b32_e32 v32, v32, v30, vcc_lo
  v_max_f32_e32 v33, 0, v28
  v_add_f32_e32 v33, v33, v32
  v_sqrt_f32_e32 v4, v33
  v_add_f32_e32 v16, v4, v29
.LK_0010dc:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v17, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_001170
  global_load_b32 v28, v1, s[8:9] offset:128
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_00111c
  global_load_b32 v29, v1, s[10:11] offset:128
.LK_00111c:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0x7fffffff, v28
  v_mul_f32_e32 v30, s20, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v31, 1.0, v30
  v_log_f32_e32 v32, v31
  v_mul_f32_e32 v32, s21, v32
  v_add_f32_e32 v33, -1.0, v31
  v_rcp_f32_e32 v34, v33
  v_mul_f32_e32 v35, v33, v34
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v34, v34, v35
  v_mul_f32_e32 v32, v32, v34
  v_mul_f32_e32 v32, v30, v32
  v_cmp_eq_f32_e32 vcc_lo, 1.0, v31
  v_cndmask_b32_e32 v32, v32, v30, vcc_lo
  v_max_f32_e32 v33, 0, v28
  v_add_f32_e32 v33, v33, v32
  v_sqrt_f32_e32 v5, v33
  v_add_f32_e32 v17, v5, v29
.LK_001170:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v18, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_001204
  global_load_b32 v28, v1, s[8:9] offset:256
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_0011b0
  global_load_b32 v29, v1, s[10:11] offset:256
.LK_0011b0:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0x7fffffff, v28
  v_mul_f32_e32 v30, s20, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v31, 1.0, v30
  v_log_f32_e32 v32, v31
  v_mul_f32_e32 v32, s21, v32
  v_add_f32_e32 v33, -1.0, v31
  v_rcp_f32_e32 v34, v33
  v_mul_f32_e32 v35, v33, v34
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v34, v34, v35
  v_mul_f32_e32 v32, v32, v34
  v_mul_f32_e32 v32, v30, v32
  v_cmp_eq_f32_e32 vcc_lo, 1.0, v31
  v_cndmask_b32_e32 v32, v32, v30, vcc_lo
  v_max_f32_e32 v33, 0, v28
  v_add_f32_e32 v33, v33, v32
  v_sqrt_f32_e32 v6, v33
  v_add_f32_e32 v18, v6, v29
.LK_001204:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v19, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_001298
  global_load_b32 v28, v1, s[8:9] offset:384
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_001244
  global_load_b32 v29, v1, s[10:11] offset:384
.LK_001244:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0x7fffffff, v28
  v_mul_f32_e32 v30, s20, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v31, 1.0, v30
  v_log_f32_e32 v32, v31
  v_mul_f32_e32 v32, s21, v32
  v_add_f32_e32 v33, -1.0, v31
  v_rcp_f32_e32 v34, v33
  v_mul_f32_e32 v35, v33, v34
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v34, v34, v35
  v_mul_f32_e32 v32, v32, v34
  v_mul_f32_e32 v32, v30, v32
  v_cmp_eq_f32_e32 vcc_lo, 1.0, v31
  v_cndmask_b32_e32 v32, v32, v30, vcc_lo
  v_max_f32_e32 v33, 0, v28
  v_add_f32_e32 v33, v33, v32
  v_sqrt_f32_e32 v7, v33
  v_add_f32_e32 v19, v7, v29
.LK_001298:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v8, 0
  v_mov_b32_e32 v20, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_00132c
  global_load_b32 v28, v1, s[8:9] offset:512
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_0012d8
  global_load_b32 v29, v1, s[10:11] offset:512
.LK_0012d8:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0x7fffffff, v28
  v_mul_f32_e32 v30, s20, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v31, 1.0, v30
  v_log_f32_e32 v32, v31
  v_mul_f32_e32 v32, s21, v32
  v_add_f32_e32 v33, -1.0, v31
  v_rcp_f32_e32 v34, v33
  v_mul_f32_e32 v35, v33, v34
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v34, v34, v35
  v_mul_f32_e32 v32, v32, v34
  v_mul_f32_e32 v32, v30, v32
  v_cmp_eq_f32_e32 vcc_lo, 1.0, v31
  v_cndmask_b32_e32 v32, v32, v30, vcc_lo
  v_max_f32_e32 v33, 0, v28
  v_add_f32_e32 v33, v33, v32
  v_sqrt_f32_e32 v8, v33
  v_add_f32_e32 v20, v8, v29
.LK_00132c:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v9, 0
  v_mov_b32_e32 v21, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_0013c0
  global_load_b32 v28, v1, s[8:9] offset:640
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_00136c
  global_load_b32 v29, v1, s[10:11] offset:640
.LK_00136c:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0x7fffffff, v28
  v_mul_f32_e32 v30, s20, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v31, 1.0, v30
  v_log_f32_e32 v32, v31
  v_mul_f32_e32 v32, s21, v32
  v_add_f32_e32 v33, -1.0, v31
  v_rcp_f32_e32 v34, v33
  v_mul_f32_e32 v35, v33, v34
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v34, v34, v35
  v_mul_f32_e32 v32, v32, v34
  v_mul_f32_e32 v32, v30, v32
  v_cmp_eq_f32_e32 vcc_lo, 1.0, v31
  v_cndmask_b32_e32 v32, v32, v30, vcc_lo
  v_max_f32_e32 v33, 0, v28
  v_add_f32_e32 v33, v33, v32
  v_sqrt_f32_e32 v9, v33
  v_add_f32_e32 v21, v9, v29
.LK_0013c0:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v22, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_001454
  global_load_b32 v28, v1, s[8:9] offset:768
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_001400
  global_load_b32 v29, v1, s[10:11] offset:768
.LK_001400:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0x7fffffff, v28
  v_mul_f32_e32 v30, s20, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v31, 1.0, v30
  v_log_f32_e32 v32, v31
  v_mul_f32_e32 v32, s21, v32
  v_add_f32_e32 v33, -1.0, v31
  v_rcp_f32_e32 v34, v33
  v_mul_f32_e32 v35, v33, v34
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v34, v34, v35
  v_mul_f32_e32 v32, v32, v34
  v_mul_f32_e32 v32, v30, v32
  v_cmp_eq_f32_e32 vcc_lo, 1.0, v31
  v_cndmask_b32_e32 v32, v32, v30, vcc_lo
  v_max_f32_e32 v33, 0, v28
  v_add_f32_e32 v33, v33, v32
  v_sqrt_f32_e32 v10, v33
  v_add_f32_e32 v22, v10, v29
.LK_001454:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v23, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_0014e8
  global_load_b32 v28, v1, s[8:9] offset:896
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_001494
  global_load_b32 v29, v1, s[10:11] offset:896
.LK_001494:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0x7fffffff, v28
  v_mul_f32_e32 v30, s20, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v31, 1.0, v30
  v_log_f32_e32 v32, v31
  v_mul_f32_e32 v32, s21, v32
  v_add_f32_e32 v33, -1.0, v31
  v_rcp_f32_e32 v34, v33
  v_mul_f32_e32 v35, v33, v34
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v34, v34, v35
  v_mul_f32_e32 v32, v32, v34
  v_mul_f32_e32 v32, v30, v32
  v_cmp_eq_f32_e32 vcc_lo, 1.0, v31
  v_cndmask_b32_e32 v32, v32, v30, vcc_lo
  v_max_f32_e32 v33, 0, v28
  v_add_f32_e32 v33, v33, v32
  v_sqrt_f32_e32 v11, v33
  v_add_f32_e32 v23, v11, v29
.LK_0014e8:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v12, 0
  v_mov_b32_e32 v24, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_00157c
  global_load_b32 v28, v1, s[8:9] offset:1024
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_001528
  global_load_b32 v29, v1, s[10:11] offset:1024
.LK_001528:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0x7fffffff, v28
  v_mul_f32_e32 v30, s20, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v31, 1.0, v30
  v_log_f32_e32 v32, v31
  v_mul_f32_e32 v32, s21, v32
  v_add_f32_e32 v33, -1.0, v31
  v_rcp_f32_e32 v34, v33
  v_mul_f32_e32 v35, v33, v34
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v34, v34, v35
  v_mul_f32_e32 v32, v32, v34
  v_mul_f32_e32 v32, v30, v32
  v_cmp_eq_f32_e32 vcc_lo, 1.0, v31
  v_cndmask_b32_e32 v32, v32, v30, vcc_lo
  v_max_f32_e32 v33, 0, v28
  v_add_f32_e32 v33, v33, v32
  v_sqrt_f32_e32 v12, v33
  v_add_f32_e32 v24, v12, v29
.LK_00157c:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v13, 0
  v_mov_b32_e32 v25, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_001610
  global_load_b32 v28, v1, s[8:9] offset:1152
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_0015bc
  global_load_b32 v29, v1, s[10:11] offset:1152
.LK_0015bc:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0x7fffffff, v28
  v_mul_f32_e32 v30, s20, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v31, 1.0, v30
  v_log_f32_e32 v32, v31
  v_mul_f32_e32 v32, s21, v32
  v_add_f32_e32 v33, -1.0, v31
  v_rcp_f32_e32 v34, v33
  v_mul_f32_e32 v35, v33, v34
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v34, v34, v35
  v_mul_f32_e32 v32, v32, v34
  v_mul_f32_e32 v32, v30, v32
  v_cmp_eq_f32_e32 vcc_lo, 1.0, v31
  v_cndmask_b32_e32 v32, v32, v30, vcc_lo
  v_max_f32_e32 v33, 0, v28
  v_add_f32_e32 v33, v33, v32
  v_sqrt_f32_e32 v13, v33
  v_add_f32_e32 v25, v13, v29
.LK_001610:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v26, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_0016a4
  global_load_b32 v28, v1, s[8:9] offset:1280
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_001650
  global_load_b32 v29, v1, s[10:11] offset:1280
.LK_001650:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0x7fffffff, v28
  v_mul_f32_e32 v30, s20, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v31, 1.0, v30
  v_log_f32_e32 v32, v31
  v_mul_f32_e32 v32, s21, v32
  v_add_f32_e32 v33, -1.0, v31
  v_rcp_f32_e32 v34, v33
  v_mul_f32_e32 v35, v33, v34
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v34, v34, v35
  v_mul_f32_e32 v32, v32, v34
  v_mul_f32_e32 v32, v30, v32
  v_cmp_eq_f32_e32 vcc_lo, 1.0, v31
  v_cndmask_b32_e32 v32, v32, v30, vcc_lo
  v_max_f32_e32 v33, 0, v28
  v_add_f32_e32 v33, v33, v32
  v_sqrt_f32_e32 v14, v33
  v_add_f32_e32 v26, v14, v29
.LK_0016a4:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v15, 0
  v_mov_b32_e32 v27, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_001738
  global_load_b32 v28, v1, s[8:9] offset:1408
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_0016e4
  global_load_b32 v29, v1, s[10:11] offset:1408
.LK_0016e4:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0x7fffffff, v28
  v_mul_f32_e32 v30, s20, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v31, 1.0, v30
  v_log_f32_e32 v32, v31
  v_mul_f32_e32 v32, s21, v32
  v_add_f32_e32 v33, -1.0, v31
  v_rcp_f32_e32 v34, v33
  v_mul_f32_e32 v35, v33, v34
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v34, v34, v35
  v_mul_f32_e32 v32, v32, v34
  v_mul_f32_e32 v32, v30, v32
  v_cmp_eq_f32_e32 vcc_lo, 1.0, v31
  v_cndmask_b32_e32 v32, v32, v30, vcc_lo
  v_max_f32_e32 v33, 0, v28
  v_add_f32_e32 v33, v33, v32
  v_sqrt_f32_e32 v15, v33
  v_add_f32_e32 v27, v15, v29
.LK_001738:
  s_mov_b32 exec_lo, s23
  v_mov_b32_e32 v2, -1
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v38, s22
  s_mov_b32 s25, 0
  v_mov_b32_e32 v37, 0
.LK_001750:
  v_mov_b32_e32 v28, v16
  v_mov_b32_e32 v29, v40
  v_mov_b32_e32 v30, v4
  v_mov_b32_e32 v31, v40
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_gt_f32_e32 vcc_lo, v17, v28
  v_cndmask_b32_e32 v28, v28, v17, vcc_lo
  v_cndmask_b32_e32 v29, v29, v31, vcc_lo
  v_cndmask_b32_e32 v30, v30, v5, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_gt_f32_e32 vcc_lo, v18, v28
  v_cndmask_b32_e32 v28, v28, v18, vcc_lo
  v_cndmask_b32_e32 v29, v29, v31, vcc_lo
  v_cndmask_b32_e32 v30, v30, v6, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_gt_f32_e32 vcc_lo, v19, v28
  v_cndmask_b32_e32 v28, v28, v19, vcc_lo
  v_cndmask_b32_e32 v29, v29, v31, vcc_lo
  v_cndmask_b32_e32 v30, v30, v7, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_gt_f32_e32 vcc_lo, v20, v28
  v_cndmask_b32_e32 v28, v28, v20, vcc_lo
  v_cndmask_b32_e32 v29, v29, v31, vcc_lo
  v_cndmask_b32_e32 v30, v30, v8, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_gt_f32_e32 vcc_lo, v21, v28
  v_cndmask_b32_e32 v28, v28, v21, vcc_lo
  v_cndmask_b32_e32 v29, v29, v31, vcc_lo
  v_cndmask_b32_e32 v30, v30, v9, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_gt_f32_e32 vcc_lo, v22, v28
  v_cndmask_b32_e32 v28, v28, v22, vcc_lo
  v_cndmask_b32_e32 v29, v29, v31, vcc_lo
  v_cndmask_b32_e32 v30, v30, v10, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_gt_f32_e32 vcc_lo, v23, v28
  v_cndmask_b32_e32 v28, v28, v23, vcc_lo
  v_cndmask_b32_e32 v29, v29, v31, vcc_lo
  v_cndmask_b32_e32 v30, v30, v11, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_gt_f32_e32 vcc_lo, v24, v28
  v_cndmask_b32_e32 v28, v28, v24, vcc_lo
  v_cndmask_b32_e32 v29, v29, v31, vcc_lo
  v_cndmask_b32_e32 v30, v30, v12, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_gt_f32_e32 vcc_lo, v25, v28
  v_cndmask_b32_e32 v28, v28, v25, vcc_lo
  v_cndmask_b32_e32 v29, v29, v31, vcc_lo
  v_cndmask_b32_e32 v30, v30, v13, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_gt_f32_e32 vcc_lo, v26, v28
  v_cndmask_b32_e32 v28, v28, v26, vcc_lo
  v_cndmask_b32_e32 v29, v29, v31, vcc_lo
  v_cndmask_b32_e32 v30, v30, v14, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_gt_f32_e32 vcc_lo, v27, v28
  v_cndmask_b32_e32 v28, v28, v27, vcc_lo
  v_cndmask_b32_e32 v29, v29, v31, vcc_lo
  v_cndmask_b32_e32 v30, v30, v15, vcc_lo
  v_xor_b32_e32 v32, 16, v40
  v_lshlrev_b32_e32 v32, 2, v32
  ds_bpermute_b32 v33, v32, v28
  ds_bpermute_b32 v34, v32, v29
  ds_bpermute_b32 v35, v32, v30
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32 vcc_lo, v33, v28
  s_mov_b32 s26, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v33, v28
  s_mov_b32 s27, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v34, v29
  s_and_b32 s27, s27, vcc_lo
  s_or_b32 vcc_lo, s26, s27
  v_cndmask_b32_e32 v28, v28, v33, vcc_lo
  v_cndmask_b32_e32 v29, v29, v34, vcc_lo
  v_cndmask_b32_e32 v30, v30, v35, vcc_lo
  v_xor_b32_e32 v32, 8, v40
  v_lshlrev_b32_e32 v32, 2, v32
  ds_bpermute_b32 v33, v32, v28
  ds_bpermute_b32 v34, v32, v29
  ds_bpermute_b32 v35, v32, v30
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32 vcc_lo, v33, v28
  s_mov_b32 s26, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v33, v28
  s_mov_b32 s27, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v34, v29
  s_and_b32 s27, s27, vcc_lo
  s_or_b32 vcc_lo, s26, s27
  v_cndmask_b32_e32 v28, v28, v33, vcc_lo
  v_cndmask_b32_e32 v29, v29, v34, vcc_lo
  v_cndmask_b32_e32 v30, v30, v35, vcc_lo
  v_xor_b32_e32 v32, 4, v40
  v_lshlrev_b32_e32 v32, 2, v32
  ds_bpermute_b32 v33, v32, v28
  ds_bpermute_b32 v34, v32, v29
  ds_bpermute_b32 v35, v32, v30
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32 vcc_lo, v33, v28
  s_mov_b32 s26, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v33, v28
  s_mov_b32 s27, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v34, v29
  s_and_b32 s27, s27, vcc_lo
  s_or_b32 vcc_lo, s26, s27
  v_cndmask_b32_e32 v28, v28, v33, vcc_lo
  v_cndmask_b32_e32 v29, v29, v34, vcc_lo
  v_cndmask_b32_e32 v30, v30, v35, vcc_lo
  v_xor_b32_e32 v32, 2, v40
  v_lshlrev_b32_e32 v32, 2, v32
  ds_bpermute_b32 v33, v32, v28
  ds_bpermute_b32 v34, v32, v29
  ds_bpermute_b32 v35, v32, v30
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32 vcc_lo, v33, v28
  s_mov_b32 s26, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v33, v28
  s_mov_b32 s27, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v34, v29
  s_and_b32 s27, s27, vcc_lo
  s_or_b32 vcc_lo, s26, s27
  v_cndmask_b32_e32 v28, v28, v33, vcc_lo
  v_cndmask_b32_e32 v29, v29, v34, vcc_lo
  v_cndmask_b32_e32 v30, v30, v35, vcc_lo
  v_xor_b32_e32 v32, 1, v40
  v_lshlrev_b32_e32 v32, 2, v32
  ds_bpermute_b32 v33, v32, v28
  ds_bpermute_b32 v34, v32, v29
  ds_bpermute_b32 v35, v32, v30
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32 vcc_lo, v33, v28
  s_mov_b32 s26, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v33, v28
  s_mov_b32 s27, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v34, v29
  s_and_b32 s27, s27, vcc_lo
  s_or_b32 vcc_lo, s26, s27
  v_cndmask_b32_e32 v28, v28, v33, vcc_lo
  v_cndmask_b32_e32 v29, v29, v34, vcc_lo
  v_cndmask_b32_e32 v30, v30, v35, vcc_lo
  v_readfirstlane_b32 s26, v29
  v_readfirstlane_b32 s27, v30
  v_mov_b32_e32 v29, s26
  v_mov_b32_e32 v30, s27
  v_mov_b32_e32 v31, v40
  v_cmp_eq_u32_e32 vcc_lo, s26, v31
  v_cndmask_b32_e32 v16, v16, v38, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_eq_u32_e32 vcc_lo, s26, v31
  v_cndmask_b32_e32 v17, v17, v38, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_eq_u32_e32 vcc_lo, s26, v31
  v_cndmask_b32_e32 v18, v18, v38, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_eq_u32_e32 vcc_lo, s26, v31
  v_cndmask_b32_e32 v19, v19, v38, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_eq_u32_e32 vcc_lo, s26, v31
  v_cndmask_b32_e32 v20, v20, v38, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_eq_u32_e32 vcc_lo, s26, v31
  v_cndmask_b32_e32 v21, v21, v38, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_eq_u32_e32 vcc_lo, s26, v31
  v_cndmask_b32_e32 v22, v22, v38, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_eq_u32_e32 vcc_lo, s26, v31
  v_cndmask_b32_e32 v23, v23, v38, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_eq_u32_e32 vcc_lo, s26, v31
  v_cndmask_b32_e32 v24, v24, v38, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_eq_u32_e32 vcc_lo, s26, v31
  v_cndmask_b32_e32 v25, v25, v38, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_eq_u32_e32 vcc_lo, s26, v31
  v_cndmask_b32_e32 v26, v26, v38, vcc_lo
  v_add_nc_u32_e32 v31, 32, v31
  v_cmp_eq_u32_e32 vcc_lo, s26, v31
  v_cndmask_b32_e32 v27, v27, v38, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, s25, v40
  v_cndmask_b32_e32 v2, v2, v29, vcc_lo
  v_cndmask_b32_e32 v3, v3, v30, vcc_lo
  v_add_f32_e32 v37, v37, v30
  s_add_u32 s25, s25, 1
  s_cmp_lt_u32 s25, 6
  s_cbranch_scc1 .LK_001750
  v_add_f32_e32 v37, 0x1e3ce508, v37
  v_rcp_f32_e32 v36, v37
  v_mul_f32_e32 v35, v37, v36
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v36, v36, v35
  v_mul_f32_e32 v3, v3, v36
  v_mul_f32_e32 v3, s18, v3
  v_cmp_gt_u32_e32 vcc_lo, 6, v40
  s_and_saveexec_b32 s23, vcc_lo
  global_store_b32 v1, v2, s[4:5]
  global_store_b32 v1, v3, s[6:7]
  s_endpgm
.LK_001ab8:
  s_cmp_eq_u32 s44, 1
  s_cbranch_scc1 .LK_001cc8
  s_load_b128 s[4:7], s[0:1], 0x0
  s_load_b64 s[8:9], s[0:1], 0x10
  s_waitcnt lgkmcnt(0)
  s_mul_i32 s10, s40, s42
  s_lshr_b32 s11, s10, 2
  s_lshl_b32 s12, s2, 8
  v_add_nc_u32_e32 v1, s12, v0
  v_cmp_gt_u32_e32 vcc_lo, s11, v1
  s_and_saveexec_b32 s12, vcc_lo
  s_cbranch_execz .LK_0024f8
  s_mov_b32 s16, 0x78
  s_mov_b32 s17, 0x3b000000
  s_mov_b32 s18, 0x7f
  v_mov_b32_e32 v19, 0x7fc00000
  v_lshlrev_b32_e32 v2, 2, v1
  v_lshrrev_b32_e32 v3, 3, v1
  global_load_b32 v4, v2, s[6:7]
  global_load_u8 v5, v3, s[8:9]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v6, 23, v5
  v_mov_b32_e32 v7, 0x400000
  v_cmp_eq_u32_e32 vcc_lo, 0, v5
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  s_mov_b32 s13, 0xff
  v_cmp_eq_u32_e32 vcc_lo, s13, v5
  v_cndmask_b32_e32 v6, v6, v19, vcc_lo
  v_and_b32_e32 v7, 0xff, v4
  v_and_b32_e32 v12, 0x80, v7
  v_lshlrev_b32_e32 v12, 24, v12
  v_bfe_u32 v13, v7, 3, 4
  v_and_b32_e32 v14, 7, v7
  v_add_nc_u32_e32 v15, s16, v13
  v_lshlrev_b32_e32 v15, 23, v15
  v_lshlrev_b32_e32 v16, 20, v14
  v_or_b32_e32 v15, v15, v16
  v_cvt_f32_u32_e32 v16, v14
  v_mul_f32_e32 v16, s17, v16
  v_cmp_eq_u32_e32 vcc_lo, 0, v13
  v_cndmask_b32_e32 v15, v15, v16, vcc_lo
  v_and_b32_e32 v16, 0x7f, v7
  v_cmp_eq_u32_e32 vcc_lo, s18, v16
  v_cndmask_b32_e32 v15, v15, v19, vcc_lo
  v_or_b32_e32 v8, v15, v12
  v_mul_f32_e32 v8, v8, v6
  v_bfe_u32 v7, v4, 8, 8
  v_and_b32_e32 v12, 0x80, v7
  v_lshlrev_b32_e32 v12, 24, v12
  v_bfe_u32 v13, v7, 3, 4
  v_and_b32_e32 v14, 7, v7
  v_add_nc_u32_e32 v15, s16, v13
  v_lshlrev_b32_e32 v15, 23, v15
  v_lshlrev_b32_e32 v16, 20, v14
  v_or_b32_e32 v15, v15, v16
  v_cvt_f32_u32_e32 v16, v14
  v_mul_f32_e32 v16, s17, v16
  v_cmp_eq_u32_e32 vcc_lo, 0, v13
  v_cndmask_b32_e32 v15, v15, v16, vcc_lo
  v_and_b32_e32 v16, 0x7f, v7
  v_cmp_eq_u32_e32 vcc_lo, s18, v16
  v_cndmask_b32_e32 v15, v15, v19, vcc_lo
  v_or_b32_e32 v9, v15, v12
  v_mul_f32_e32 v9, v9, v6
  v_bfe_u32 v7, v4, 16, 8
  v_and_b32_e32 v12, 0x80, v7
  v_lshlrev_b32_e32 v12, 24, v12
  v_bfe_u32 v13, v7, 3, 4
  v_and_b32_e32 v14, 7, v7
  v_add_nc_u32_e32 v15, s16, v13
  v_lshlrev_b32_e32 v15, 23, v15
  v_lshlrev_b32_e32 v16, 20, v14
  v_or_b32_e32 v15, v15, v16
  v_cvt_f32_u32_e32 v16, v14
  v_mul_f32_e32 v16, s17, v16
  v_cmp_eq_u32_e32 vcc_lo, 0, v13
  v_cndmask_b32_e32 v15, v15, v16, vcc_lo
  v_and_b32_e32 v16, 0x7f, v7
  v_cmp_eq_u32_e32 vcc_lo, s18, v16
  v_cndmask_b32_e32 v15, v15, v19, vcc_lo
  v_or_b32_e32 v10, v15, v12
  v_mul_f32_e32 v10, v10, v6
  v_lshrrev_b32_e32 v7, 24, v4
  v_and_b32_e32 v12, 0x80, v7
  v_lshlrev_b32_e32 v12, 24, v12
  v_bfe_u32 v13, v7, 3, 4
  v_and_b32_e32 v14, 7, v7
  v_add_nc_u32_e32 v15, s16, v13
  v_lshlrev_b32_e32 v15, 23, v15
  v_lshlrev_b32_e32 v16, 20, v14
  v_or_b32_e32 v15, v15, v16
  v_cvt_f32_u32_e32 v16, v14
  v_mul_f32_e32 v16, s17, v16
  v_cmp_eq_u32_e32 vcc_lo, 0, v13
  v_cndmask_b32_e32 v15, v15, v16, vcc_lo
  v_and_b32_e32 v16, 0x7f, v7
  v_cmp_eq_u32_e32 vcc_lo, s18, v16
  v_cndmask_b32_e32 v15, v15, v19, vcc_lo
  v_or_b32_e32 v11, v15, v12
  v_mul_f32_e32 v11, v11, v6
  v_lshlrev_b32_e32 v2, 4, v1
  global_store_b128 v2, v[8:11], s[4:5]
  s_endpgm
.LK_001cc8:
  s_lshr_b32 s29, s2, 2
  s_and_b32 s2, s2, 3
  s_cmp_lt_u32 s29, s40
  s_cbranch_scc0 .LK_0024f8
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[12:13], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s14, s41
  s_mov_b32 s15, s45
  s_mov_b32 s16, s46
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc0 .LK_001d08
  s_mov_b32 s16, 0x1e3ce508
.LK_001d08:
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s17, v2
  s_and_b32 s15, s15, 1
  s_or_b32 s18, s12, s13
  s_lshl_b32 s19, s14, 2
  s_lshl_b32 s20, s14, 1
  s_lshl_b32 s21, s19, 2
  s_mul_i32 s22, s29, s21
  s_mul_hi_u32 s23, s29, s21
  s_add_u32 s4, s4, s22
  s_addc_u32 s5, s5, s23
  s_add_u32 s6, s6, s22
  s_addc_u32 s7, s7, s23
  s_mul_i32 s24, s19, 5
  s_mul_i32 s22, s29, s24
  s_mul_hi_u32 s23, s29, s24
  s_add_u32 s8, s8, s22
  s_addc_u32 s9, s9, s23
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
  s_cbranch_scc1 .LK_001d84
  s_mul_i32 s21, s2, s20
.LK_001d84:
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
.LK_001db8:
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .LK_001ee0
  global_load_b128 v[8:11], v3, s[6:7]
  global_load_b128 v[12:15], v3, s[8:9]
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .LK_001e24
  global_load_b128 v[16:19], v3, s[10:11]
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_001e04
  global_load_b128 v[20:23], v3, s[12:13]
.LK_001e04:
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_001e90
  v_mul_f32_e32 v16, v16, v20
  v_mul_f32_e32 v17, v17, v21
  v_mul_f32_e32 v18, v18, v22
  v_mul_f32_e32 v19, v19, v23
  s_branch .LK_001e90
.LK_001e24:
  global_load_b64 v[16:17], v7, s[10:11]
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_001e44
  global_load_b64 v[20:21], v7, s[12:13]
.LK_001e44:
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v19, 0xffff0000, v17
  v_lshlrev_b32_e32 v18, 16, v17
  v_and_b32_e32 v17, 0xffff0000, v16
  v_lshlrev_b32_e32 v16, 16, v16
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_001e90
  v_and_b32_e32 v23, 0xffff0000, v21
  v_lshlrev_b32_e32 v22, 16, v21
  v_and_b32_e32 v21, 0xffff0000, v20
  v_lshlrev_b32_e32 v20, 16, v20
  v_mul_f32_e32 v16, v16, v20
  v_mul_f32_e32 v17, v17, v21
  v_mul_f32_e32 v18, v18, v22
  v_mul_f32_e32 v19, v19, v23
.LK_001e90:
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
  s_branch .LK_001db8
.LK_001ee0:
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
  s_cbranch_scc0 .LK_002170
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
.LK_002170:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32_e32 v3, 0
  ds_load_b32 v15, v3 offset:96
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s28, v15
  v_lshlrev_b32_e32 v3, 4, v0
.LK_002194:
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .LK_0021e4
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
  s_branch .LK_002194
.LK_0021e4:
  s_mov_b32 exec_lo, s26
  s_endpgm
.LK_0021ec:
  s_cmp_eq_u32 s44, 2
  s_cbranch_scc1 .LK_002330
  s_cmp_eq_u32 s44, 3
  s_cbranch_scc1 .LK_002460
  s_load_b128 s[4:7], s[0:1], 0x0
  s_load_b64 s[8:9], s[0:1], 0x10
  s_waitcnt lgkmcnt(0)
  s_mul_i32 s10, s40, s41
  s_lshr_b32 s13, s10, 2
  s_lshl_b32 s14, s2, 8
  v_add_nc_u32_e32 v1, s14, v0
  v_cmp_gt_u32_e32 vcc_lo, s13, v1
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .LK_0024f8
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128 v[4:7], v2, s[6:7]
  global_load_b128 v[8:11], v2, s[8:9]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s44, 1
  s_cbranch_scc1 .LK_002310
  s_mov_b32 s12, s46
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .LK_002298
  s_xor_b32 s15, s12, 0x80000000
  v_min_f32_e32 v4, s12, v4
  v_min_f32_e32 v8, s12, v8
  v_max_f32_e32 v8, s15, v8
  v_min_f32_e32 v5, s12, v5
  v_min_f32_e32 v9, s12, v9
  v_max_f32_e32 v9, s15, v9
  v_min_f32_e32 v6, s12, v6
  v_min_f32_e32 v10, s12, v10
  v_max_f32_e32 v10, s15, v10
  v_min_f32_e32 v7, s12, v7
  v_min_f32_e32 v11, s12, v11
  v_max_f32_e32 v11, s15, v11
.LK_002298:
  s_mov_b32 s16, 0xbfb8aa3b
  v_mul_f32_e32 v12, s16, v4
  v_exp_f32_e32 v12, v12
  v_add_f32_e32 v12, 1.0, v12
  v_rcp_f32_e32 v13, v12
  v_mul_f32_e32 v4, v4, v13
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v12, s16, v5
  v_exp_f32_e32 v12, v12
  v_add_f32_e32 v12, 1.0, v12
  v_rcp_f32_e32 v13, v12
  v_mul_f32_e32 v5, v5, v13
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v12, s16, v6
  v_exp_f32_e32 v12, v12
  v_add_f32_e32 v12, 1.0, v12
  v_rcp_f32_e32 v13, v12
  v_mul_f32_e32 v6, v6, v13
  v_mul_f32_e32 v6, v6, v10
  v_mul_f32_e32 v12, s16, v7
  v_exp_f32_e32 v12, v12
  v_add_f32_e32 v12, 1.0, v12
  v_rcp_f32_e32 v13, v12
  v_mul_f32_e32 v7, v7, v13
  v_mul_f32_e32 v7, v7, v11
  global_store_b128 v2, v[4:7], s[4:5]
  s_endpgm
.LK_002310:
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v5, v5, v9
  v_add_f32_e32 v6, v6, v10
  v_add_f32_e32 v7, v7, v11
  global_store_b128 v2, v[4:7], s[4:5]
  s_endpgm
.LK_002330:
  s_cmp_lt_u32 s2, s40
  s_cbranch_scc0 .LK_0024f8
  s_load_b256 s[4:11], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s14, s41, 2
  s_mov_b32 s15, s42
  s_or_b32 s16, s8, s9
  s_or_b32 s17, s10, s11
  s_mul_i32 s18, s2, s14
  s_mul_hi_u32 s19, s2, s14
  s_add_u32 s4, s4, s18
  s_addc_u32 s5, s5, s19
  s_add_u32 s8, s8, s18
  s_addc_u32 s9, s9, s19
  s_mul_i32 s20, s2, s15
  s_mul_i32 s18, s20, s14
  s_mul_hi_u32 s19, s20, s14
  s_add_u32 s6, s6, s18
  s_addc_u32 s7, s7, s19
  s_lshl_b32 s18, s20, 2
  s_add_u32 s10, s10, s18
  s_addc_u32 s11, s11, 0
  v_lshlrev_b32_e32 v2, 4, v0
  s_mov_b32 s21, 0x1000
.LK_002398:
  v_cmp_gt_u32_e32 vcc_lo, s14, v2
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .LK_002458
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc0 .LK_0023c0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  s_branch .LK_0023d0
.LK_0023c0:
  global_load_b128 v[4:7], v2, s[8:9]
  s_waitcnt vmcnt(0)
.LK_0023d0:
  s_mov_b32 s24, s6
  s_mov_b32 s25, s7
  s_mov_b32 s26, s10
  s_mov_b32 s27, s11
  s_mov_b32 s28, 0
.LK_0023e4:
  s_cmp_lt_u32 s28, s15
  s_cbranch_scc0 .LK_002440
  global_load_b128 v[8:11], v2, s[24:25]
  s_mov_b32 s29, lit(0x3f800000)
  s_cmp_eq_u32 s17, 0
  s_cbranch_scc1 .LK_002414
  s_load_b32 s29, s[26:27], 0x0
  s_waitcnt lgkmcnt(0)
.LK_002414:
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, s29, v8
  v_fmac_f32_e32 v5, s29, v9
  v_fmac_f32_e32 v6, s29, v10
  v_fmac_f32_e32 v7, s29, v11
  s_add_u32 s24, s24, s14
  s_addc_u32 s25, s25, 0
  s_add_u32 s26, s26, 4
  s_addc_u32 s27, s27, 0
  s_add_u32 s28, s28, 1
  s_branch .LK_0023e4
.LK_002440:
  global_store_b128 v2, v[4:7], s[4:5]
  v_add_nc_u32_e32 v2, s21, v2
  s_mov_b32 exec_lo, s22
  s_branch .LK_002398
.LK_002458:
  s_mov_b32 exec_lo, s22
  s_endpgm
.LK_002460:
  s_load_b128 s[4:7], s[0:1], 0x0
  s_load_b32 s12, s[0:1], 0x70
  s_waitcnt lgkmcnt(0)
  s_mul_i32 s10, s40, s41
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc0 .LK_002484
  s_lshl_b32 s12, s10, 2
.LK_002484:
  s_lshr_b32 s13, s10, 2
  s_lshl_b32 s14, s2, 8
  v_add_nc_u32_e32 v1, s14, v0
  v_cmp_gt_u32_e32 vcc_lo, s13, v1
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .LK_0024f8
  v_lshlrev_b32_e32 v2, 4, v1
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  s_mov_b32 s15, 0
.LK_0024b4:
  s_cmp_lt_u32 s15, s42
  s_cbranch_scc0 .LK_0024ec
  global_load_b128 v[8:11], v2, s[6:7]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v5, v5, v9
  v_add_f32_e32 v6, v6, v10
  v_add_f32_e32 v7, v7, v11
  s_add_u32 s6, s6, s12
  s_addc_u32 s7, s7, 0
  s_add_u32 s15, s15, 1
  s_branch .LK_0024b4
.LK_0024ec:
  global_store_b128 v2, v[4:7], s[4:5]
.LK_0024f8:
  s_endpgm
