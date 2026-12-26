; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[12:19], s[0:1], 0x20
  s_load_b128 s[20:23], s[0:1], 0x40
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s21, 2
  s_cbranch_scc1 .LK_000a9c
  s_lshl_b32 s24, s2, 8
  v_add_nc_u32_e32 v21, s24, v0
  v_mov_b32_e32 v23, 0
  v_mov_b32_e32 v22, 0
  s_cmp_eq_u32 s21, 1
  s_cbranch_scc1 .LK_00005c
  v_cmp_gt_u32_e32 vcc_lo, s18, v21
  v_mov_b32_e32 v4, 1
  v_cndmask_b32_e32 v23, 0, v4, vcc_lo
  v_cndmask_b32_e32 v22, 0, v21, vcc_lo
  s_branch .LK_0000ac
.LK_00005c:
  v_cmp_gt_u32_e32 vcc_lo, s19, v21
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_0000a8
  v_lshrrev_b32_e32 v4, 3, v21
  v_lshlrev_b32_e32 v4, 2, v4
  global_load_b32 v5, v4, s[12:13]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v6, 3, v5
  v_and_b32_e32 v7, 7, v21
  v_add_nc_u32_e32 v6, v6, v7
  v_cmp_gt_i32_e32 vcc_lo, 0, v5
  s_mov_b32 s30, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s18, v6
  s_and_not1_b32 vcc_lo, vcc_lo, s30
  v_mov_b32_e32 v4, 1
  v_cndmask_b32_e32 v23, 0, v4, vcc_lo
  v_cndmask_b32_e32 v22, 0, v6, vcc_lo
.LK_0000a8:
  s_mov_b32 exec_lo, s29
.LK_0000ac:
  v_mov_b32_e32 v24, 0xff800000
  v_cmp_ne_u32_e32 vcc_lo, 0, v23
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .LK_0009ec
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  v_mov_b32_e32 v40, 0
  v_mov_b32_e32 v41, 0
  v_mov_b32_e32 v42, 0
  v_mov_b32_e32 v43, 0
  v_mov_b32_e32 v44, 0
  v_mov_b32_e32 v45, 0
  v_mov_b32_e32 v46, 0
  v_mov_b32_e32 v47, 0
  v_mov_b32_e32 v48, 0
  v_mov_b32_e32 v49, 0
  v_mov_b32_e32 v50, 0
  v_mov_b32_e32 v51, 0
  v_mov_b32_e32 v52, 0
  v_mov_b32_e32 v53, 0
  v_mov_b32_e32 v54, 0
  v_mov_b32_e32 v55, 0
  v_mov_b32_e32 v56, 0
  v_mov_b32_e32 v57, 0
  v_mov_b32_e32 v58, 0
  v_mov_b32_e32 v59, 0
  v_mov_b32_e32 v60, 0
  v_mov_b32_e32 v61, 0
  v_mov_b32_e32 v62, 0
  v_mov_b32_e32 v63, 0
  v_and_b32_e32 v16, 3, v1
  v_lshlrev_b32_e32 v17, 4, v16
  v_lshrrev_b32_e32 v18, 2, v1
  v_add_nc_u32_e32 v19, 0, v18
  v_lshlrev_b32_e32 v19, 2, v19
  ds_bpermute_b32 v4, v19, v22
  ds_bpermute_b32 v5, v19, v23
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v25, 8, v4
  v_add_nc_u32_e32 v25, v25, v17
  v_cmp_ne_u32_e32 vcc_lo, 0, v5
  s_mov_b32 s24, vcc_lo
  v_add_nc_u32_e32 v19, 8, v18
  v_lshlrev_b32_e32 v19, 2, v19
  ds_bpermute_b32 v4, v19, v22
  ds_bpermute_b32 v5, v19, v23
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v26, 8, v4
  v_add_nc_u32_e32 v26, v26, v17
  v_cmp_ne_u32_e32 vcc_lo, 0, v5
  s_mov_b32 s25, vcc_lo
  v_add_nc_u32_e32 v19, 16, v18
  v_lshlrev_b32_e32 v19, 2, v19
  ds_bpermute_b32 v4, v19, v22
  ds_bpermute_b32 v5, v19, v23
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v27, 8, v4
  v_add_nc_u32_e32 v27, v27, v17
  v_cmp_ne_u32_e32 vcc_lo, 0, v5
  s_mov_b32 s26, vcc_lo
  v_add_nc_u32_e32 v19, 24, v18
  v_lshlrev_b32_e32 v19, 2, v19
  ds_bpermute_b32 v4, v19, v22
  ds_bpermute_b32 v5, v19, v23
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v28, 8, v4
  v_add_nc_u32_e32 v28, v28, v17
  v_cmp_ne_u32_e32 vcc_lo, 0, v5
  s_mov_b32 s27, vcc_lo
  v_lshrrev_b32_e32 v30, 1, v1
  v_and_b32_e32 v30, 3, v30
  v_lshrrev_b32_e32 v19, 3, v1
  v_and_b32_e32 v19, 3, v19
  v_xor_b32_e32 v19, v16, v19
  v_lshlrev_b32_e32 v19, 4, v19
  v_lshlrev_b32_e32 v20, 11, v2
  v_lshlrev_b32_e32 v29, 6, v1
  v_add_nc_u32_e32 v29, v20, v29
  v_lshlrev_b32_e32 v18, 6, v18
  v_add_nc_u32_e32 v20, v20, v18
  v_add_nc_u32_e32 v20, v20, v19
  s_mov_b32 s28, 4
.LK_000230:
  s_and_saveexec_b32 s29, s24
  global_load_b128 v[4:7], v25, s[8:9]
  s_mov_b32 exec_lo, s29
  v_add_nc_u32_e32 v25, 64, v25
  s_and_saveexec_b32 s29, s25
  global_load_b128 v[8:11], v26, s[8:9]
  s_mov_b32 exec_lo, s29
  v_add_nc_u32_e32 v26, 64, v26
  s_and_saveexec_b32 s29, s26
  global_load_b128 v[12:15], v27, s[8:9]
  s_mov_b32 exec_lo, s29
  v_add_nc_u32_e32 v27, 64, v27
  s_and_saveexec_b32 s29, s27
  global_load_b128 v[16:19], v28, s[8:9]
  s_mov_b32 exec_lo, s29
  v_add_nc_u32_e32 v28, 64, v28
  s_waitcnt vmcnt(0)
  ds_store_b128 v20, v[4:7]
  ds_store_b128 v20, v[8:11] offset:512
  ds_store_b128 v20, v[12:15] offset:1024
  ds_store_b128 v20, v[16:19] offset:1536
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s30, 0
.LK_0002bc:
  v_xor_b32_e32 v31, s30, v30
  v_lshlrev_b32_e32 v31, 4, v31
  v_add_nc_u32_e32 v31, v29, v31
  ds_load_b128 v[4:7], v31
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v8, 16, v4
  v_and_b32_e32 v9, 0xffff0000, v4
  v_lshlrev_b32_e32 v10, 16, v5
  v_and_b32_e32 v11, 0xffff0000, v5
  v_lshlrev_b32_e32 v12, 16, v6
  v_and_b32_e32 v13, 0xffff0000, v6
  v_lshlrev_b32_e32 v14, 16, v7
  v_and_b32_e32 v15, 0xffff0000, v7
  s_load_b256 s[32:39], s[6:7], 0x0
  s_load_b256 s[40:47], s[6:7], 0x200
  s_load_b256 s[48:55], s[6:7], 0x400
  s_load_b256 s[56:63], s[6:7], 0x600
  s_load_b256 s[64:71], s[6:7], 0x800
  s_load_b256 s[72:79], s[6:7], 0xa00
  s_load_b256 s[80:87], s[6:7], 0xc00
  s_load_b256 s[88:95], s[6:7], 0xe00
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v32, s32, v8
  v_fmac_f32_e32 v33, s40, v8
  v_fmac_f32_e32 v34, s48, v8
  v_fmac_f32_e32 v35, s56, v8
  v_fmac_f32_e32 v36, s64, v8
  v_fmac_f32_e32 v37, s72, v8
  v_fmac_f32_e32 v38, s80, v8
  v_fmac_f32_e32 v39, s88, v8
  v_fmac_f32_e32 v32, s33, v9
  v_fmac_f32_e32 v33, s41, v9
  v_fmac_f32_e32 v34, s49, v9
  v_fmac_f32_e32 v35, s57, v9
  v_fmac_f32_e32 v36, s65, v9
  v_fmac_f32_e32 v37, s73, v9
  v_fmac_f32_e32 v38, s81, v9
  v_fmac_f32_e32 v39, s89, v9
  v_fmac_f32_e32 v32, s34, v10
  v_fmac_f32_e32 v33, s42, v10
  v_fmac_f32_e32 v34, s50, v10
  v_fmac_f32_e32 v35, s58, v10
  v_fmac_f32_e32 v36, s66, v10
  v_fmac_f32_e32 v37, s74, v10
  v_fmac_f32_e32 v38, s82, v10
  v_fmac_f32_e32 v39, s90, v10
  v_fmac_f32_e32 v32, s35, v11
  v_fmac_f32_e32 v33, s43, v11
  v_fmac_f32_e32 v34, s51, v11
  v_fmac_f32_e32 v35, s59, v11
  v_fmac_f32_e32 v36, s67, v11
  v_fmac_f32_e32 v37, s75, v11
  v_fmac_f32_e32 v38, s83, v11
  v_fmac_f32_e32 v39, s91, v11
  v_fmac_f32_e32 v32, s36, v12
  v_fmac_f32_e32 v33, s44, v12
  v_fmac_f32_e32 v34, s52, v12
  v_fmac_f32_e32 v35, s60, v12
  v_fmac_f32_e32 v36, s68, v12
  v_fmac_f32_e32 v37, s76, v12
  v_fmac_f32_e32 v38, s84, v12
  v_fmac_f32_e32 v39, s92, v12
  v_fmac_f32_e32 v32, s37, v13
  v_fmac_f32_e32 v33, s45, v13
  v_fmac_f32_e32 v34, s53, v13
  v_fmac_f32_e32 v35, s61, v13
  v_fmac_f32_e32 v36, s69, v13
  v_fmac_f32_e32 v37, s77, v13
  v_fmac_f32_e32 v38, s85, v13
  v_fmac_f32_e32 v39, s93, v13
  v_fmac_f32_e32 v32, s38, v14
  v_fmac_f32_e32 v33, s46, v14
  v_fmac_f32_e32 v34, s54, v14
  v_fmac_f32_e32 v35, s62, v14
  v_fmac_f32_e32 v36, s70, v14
  v_fmac_f32_e32 v37, s78, v14
  v_fmac_f32_e32 v38, s86, v14
  v_fmac_f32_e32 v39, s94, v14
  v_fmac_f32_e32 v32, s39, v15
  v_fmac_f32_e32 v33, s47, v15
  v_fmac_f32_e32 v34, s55, v15
  v_fmac_f32_e32 v35, s63, v15
  v_fmac_f32_e32 v36, s71, v15
  v_fmac_f32_e32 v37, s79, v15
  v_fmac_f32_e32 v38, s87, v15
  v_fmac_f32_e32 v39, s95, v15
  s_load_b256 s[32:39], s[6:7], 0x1000
  s_load_b256 s[40:47], s[6:7], 0x1200
  s_load_b256 s[48:55], s[6:7], 0x1400
  s_load_b256 s[56:63], s[6:7], 0x1600
  s_load_b256 s[64:71], s[6:7], 0x1800
  s_load_b256 s[72:79], s[6:7], 0x1a00
  s_load_b256 s[80:87], s[6:7], 0x1c00
  s_load_b256 s[88:95], s[6:7], 0x1e00
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v40, s32, v8
  v_fmac_f32_e32 v41, s40, v8
  v_fmac_f32_e32 v42, s48, v8
  v_fmac_f32_e32 v43, s56, v8
  v_fmac_f32_e32 v44, s64, v8
  v_fmac_f32_e32 v45, s72, v8
  v_fmac_f32_e32 v46, s80, v8
  v_fmac_f32_e32 v47, s88, v8
  v_fmac_f32_e32 v40, s33, v9
  v_fmac_f32_e32 v41, s41, v9
  v_fmac_f32_e32 v42, s49, v9
  v_fmac_f32_e32 v43, s57, v9
  v_fmac_f32_e32 v44, s65, v9
  v_fmac_f32_e32 v45, s73, v9
  v_fmac_f32_e32 v46, s81, v9
  v_fmac_f32_e32 v47, s89, v9
  v_fmac_f32_e32 v40, s34, v10
  v_fmac_f32_e32 v41, s42, v10
  v_fmac_f32_e32 v42, s50, v10
  v_fmac_f32_e32 v43, s58, v10
  v_fmac_f32_e32 v44, s66, v10
  v_fmac_f32_e32 v45, s74, v10
  v_fmac_f32_e32 v46, s82, v10
  v_fmac_f32_e32 v47, s90, v10
  v_fmac_f32_e32 v40, s35, v11
  v_fmac_f32_e32 v41, s43, v11
  v_fmac_f32_e32 v42, s51, v11
  v_fmac_f32_e32 v43, s59, v11
  v_fmac_f32_e32 v44, s67, v11
  v_fmac_f32_e32 v45, s75, v11
  v_fmac_f32_e32 v46, s83, v11
  v_fmac_f32_e32 v47, s91, v11
  v_fmac_f32_e32 v40, s36, v12
  v_fmac_f32_e32 v41, s44, v12
  v_fmac_f32_e32 v42, s52, v12
  v_fmac_f32_e32 v43, s60, v12
  v_fmac_f32_e32 v44, s68, v12
  v_fmac_f32_e32 v45, s76, v12
  v_fmac_f32_e32 v46, s84, v12
  v_fmac_f32_e32 v47, s92, v12
  v_fmac_f32_e32 v40, s37, v13
  v_fmac_f32_e32 v41, s45, v13
  v_fmac_f32_e32 v42, s53, v13
  v_fmac_f32_e32 v43, s61, v13
  v_fmac_f32_e32 v44, s69, v13
  v_fmac_f32_e32 v45, s77, v13
  v_fmac_f32_e32 v46, s85, v13
  v_fmac_f32_e32 v47, s93, v13
  v_fmac_f32_e32 v40, s38, v14
  v_fmac_f32_e32 v41, s46, v14
  v_fmac_f32_e32 v42, s54, v14
  v_fmac_f32_e32 v43, s62, v14
  v_fmac_f32_e32 v44, s70, v14
  v_fmac_f32_e32 v45, s78, v14
  v_fmac_f32_e32 v46, s86, v14
  v_fmac_f32_e32 v47, s94, v14
  v_fmac_f32_e32 v40, s39, v15
  v_fmac_f32_e32 v41, s47, v15
  v_fmac_f32_e32 v42, s55, v15
  v_fmac_f32_e32 v43, s63, v15
  v_fmac_f32_e32 v44, s71, v15
  v_fmac_f32_e32 v45, s79, v15
  v_fmac_f32_e32 v46, s87, v15
  v_fmac_f32_e32 v47, s95, v15
  s_load_b256 s[32:39], s[6:7], 0x2000
  s_load_b256 s[40:47], s[6:7], 0x2200
  s_load_b256 s[48:55], s[6:7], 0x2400
  s_load_b256 s[56:63], s[6:7], 0x2600
  s_load_b256 s[64:71], s[6:7], 0x2800
  s_load_b256 s[72:79], s[6:7], 0x2a00
  s_load_b256 s[80:87], s[6:7], 0x2c00
  s_load_b256 s[88:95], s[6:7], 0x2e00
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v48, s32, v8
  v_fmac_f32_e32 v49, s40, v8
  v_fmac_f32_e32 v50, s48, v8
  v_fmac_f32_e32 v51, s56, v8
  v_fmac_f32_e32 v52, s64, v8
  v_fmac_f32_e32 v53, s72, v8
  v_fmac_f32_e32 v54, s80, v8
  v_fmac_f32_e32 v55, s88, v8
  v_fmac_f32_e32 v48, s33, v9
  v_fmac_f32_e32 v49, s41, v9
  v_fmac_f32_e32 v50, s49, v9
  v_fmac_f32_e32 v51, s57, v9
  v_fmac_f32_e32 v52, s65, v9
  v_fmac_f32_e32 v53, s73, v9
  v_fmac_f32_e32 v54, s81, v9
  v_fmac_f32_e32 v55, s89, v9
  v_fmac_f32_e32 v48, s34, v10
  v_fmac_f32_e32 v49, s42, v10
  v_fmac_f32_e32 v50, s50, v10
  v_fmac_f32_e32 v51, s58, v10
  v_fmac_f32_e32 v52, s66, v10
  v_fmac_f32_e32 v53, s74, v10
  v_fmac_f32_e32 v54, s82, v10
  v_fmac_f32_e32 v55, s90, v10
  v_fmac_f32_e32 v48, s35, v11
  v_fmac_f32_e32 v49, s43, v11
  v_fmac_f32_e32 v50, s51, v11
  v_fmac_f32_e32 v51, s59, v11
  v_fmac_f32_e32 v52, s67, v11
  v_fmac_f32_e32 v53, s75, v11
  v_fmac_f32_e32 v54, s83, v11
  v_fmac_f32_e32 v55, s91, v11
  v_fmac_f32_e32 v48, s36, v12
  v_fmac_f32_e32 v49, s44, v12
  v_fmac_f32_e32 v50, s52, v12
  v_fmac_f32_e32 v51, s60, v12
  v_fmac_f32_e32 v52, s68, v12
  v_fmac_f32_e32 v53, s76, v12
  v_fmac_f32_e32 v54, s84, v12
  v_fmac_f32_e32 v55, s92, v12
  v_fmac_f32_e32 v48, s37, v13
  v_fmac_f32_e32 v49, s45, v13
  v_fmac_f32_e32 v50, s53, v13
  v_fmac_f32_e32 v51, s61, v13
  v_fmac_f32_e32 v52, s69, v13
  v_fmac_f32_e32 v53, s77, v13
  v_fmac_f32_e32 v54, s85, v13
  v_fmac_f32_e32 v55, s93, v13
  v_fmac_f32_e32 v48, s38, v14
  v_fmac_f32_e32 v49, s46, v14
  v_fmac_f32_e32 v50, s54, v14
  v_fmac_f32_e32 v51, s62, v14
  v_fmac_f32_e32 v52, s70, v14
  v_fmac_f32_e32 v53, s78, v14
  v_fmac_f32_e32 v54, s86, v14
  v_fmac_f32_e32 v55, s94, v14
  v_fmac_f32_e32 v48, s39, v15
  v_fmac_f32_e32 v49, s47, v15
  v_fmac_f32_e32 v50, s55, v15
  v_fmac_f32_e32 v51, s63, v15
  v_fmac_f32_e32 v52, s71, v15
  v_fmac_f32_e32 v53, s79, v15
  v_fmac_f32_e32 v54, s87, v15
  v_fmac_f32_e32 v55, s95, v15
  s_load_b256 s[32:39], s[6:7], 0x3000
  s_load_b256 s[40:47], s[6:7], 0x3200
  s_load_b256 s[48:55], s[6:7], 0x3400
  s_load_b256 s[56:63], s[6:7], 0x3600
  s_load_b256 s[64:71], s[6:7], 0x3800
  s_load_b256 s[72:79], s[6:7], 0x3a00
  s_load_b256 s[80:87], s[6:7], 0x3c00
  s_load_b256 s[88:95], s[6:7], 0x3e00
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v56, s32, v8
  v_fmac_f32_e32 v57, s40, v8
  v_fmac_f32_e32 v58, s48, v8
  v_fmac_f32_e32 v59, s56, v8
  v_fmac_f32_e32 v60, s64, v8
  v_fmac_f32_e32 v61, s72, v8
  v_fmac_f32_e32 v62, s80, v8
  v_fmac_f32_e32 v63, s88, v8
  v_fmac_f32_e32 v56, s33, v9
  v_fmac_f32_e32 v57, s41, v9
  v_fmac_f32_e32 v58, s49, v9
  v_fmac_f32_e32 v59, s57, v9
  v_fmac_f32_e32 v60, s65, v9
  v_fmac_f32_e32 v61, s73, v9
  v_fmac_f32_e32 v62, s81, v9
  v_fmac_f32_e32 v63, s89, v9
  v_fmac_f32_e32 v56, s34, v10
  v_fmac_f32_e32 v57, s42, v10
  v_fmac_f32_e32 v58, s50, v10
  v_fmac_f32_e32 v59, s58, v10
  v_fmac_f32_e32 v60, s66, v10
  v_fmac_f32_e32 v61, s74, v10
  v_fmac_f32_e32 v62, s82, v10
  v_fmac_f32_e32 v63, s90, v10
  v_fmac_f32_e32 v56, s35, v11
  v_fmac_f32_e32 v57, s43, v11
  v_fmac_f32_e32 v58, s51, v11
  v_fmac_f32_e32 v59, s59, v11
  v_fmac_f32_e32 v60, s67, v11
  v_fmac_f32_e32 v61, s75, v11
  v_fmac_f32_e32 v62, s83, v11
  v_fmac_f32_e32 v63, s91, v11
  v_fmac_f32_e32 v56, s36, v12
  v_fmac_f32_e32 v57, s44, v12
  v_fmac_f32_e32 v58, s52, v12
  v_fmac_f32_e32 v59, s60, v12
  v_fmac_f32_e32 v60, s68, v12
  v_fmac_f32_e32 v61, s76, v12
  v_fmac_f32_e32 v62, s84, v12
  v_fmac_f32_e32 v63, s92, v12
  v_fmac_f32_e32 v56, s37, v13
  v_fmac_f32_e32 v57, s45, v13
  v_fmac_f32_e32 v58, s53, v13
  v_fmac_f32_e32 v59, s61, v13
  v_fmac_f32_e32 v60, s69, v13
  v_fmac_f32_e32 v61, s77, v13
  v_fmac_f32_e32 v62, s85, v13
  v_fmac_f32_e32 v63, s93, v13
  v_fmac_f32_e32 v56, s38, v14
  v_fmac_f32_e32 v57, s46, v14
  v_fmac_f32_e32 v58, s54, v14
  v_fmac_f32_e32 v59, s62, v14
  v_fmac_f32_e32 v60, s70, v14
  v_fmac_f32_e32 v61, s78, v14
  v_fmac_f32_e32 v62, s86, v14
  v_fmac_f32_e32 v63, s94, v14
  v_fmac_f32_e32 v56, s39, v15
  v_fmac_f32_e32 v57, s47, v15
  v_fmac_f32_e32 v58, s55, v15
  v_fmac_f32_e32 v59, s63, v15
  v_fmac_f32_e32 v60, s71, v15
  v_fmac_f32_e32 v61, s79, v15
  v_fmac_f32_e32 v62, s87, v15
  v_fmac_f32_e32 v63, s95, v15
  s_add_u32 s6, s6, 32
  s_addc_u32 s7, s7, 0
  s_add_u32 s30, s30, 1
  s_cmp_lt_u32 s30, 4
  s_cbranch_scc1 .LK_0002bc
  s_sub_u32 s28, s28, 1
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc0 .LK_000230
  s_load_b256 s[32:39], s[10:11], 0x0
  s_load_b256 s[40:47], s[10:11], 0x20
  s_load_b256 s[48:55], s[10:11], 0x40
  s_load_b256 s[56:63], s[10:11], 0x60
  s_waitcnt lgkmcnt(0)
  v_cmp_ne_u32_e32 vcc_lo, 0, v23
  s_and_saveexec_b32 s29, vcc_lo
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v17, s23
  v_mul_f32_e32 v18, s32, v17
  v_max_f32_e32 v32, 0, v32
  v_fmac_f32_e32 v24, v18, v32
  v_mul_f32_e32 v18, s33, v17
  v_max_f32_e32 v33, 0, v33
  v_fmac_f32_e32 v24, v18, v33
  v_mul_f32_e32 v18, s34, v17
  v_max_f32_e32 v34, 0, v34
  v_fmac_f32_e32 v24, v18, v34
  v_mul_f32_e32 v18, s35, v17
  v_max_f32_e32 v35, 0, v35
  v_fmac_f32_e32 v24, v18, v35
  v_mul_f32_e32 v18, s36, v17
  v_max_f32_e32 v36, 0, v36
  v_fmac_f32_e32 v24, v18, v36
  v_mul_f32_e32 v18, s37, v17
  v_max_f32_e32 v37, 0, v37
  v_fmac_f32_e32 v24, v18, v37
  v_mul_f32_e32 v18, s38, v17
  v_max_f32_e32 v38, 0, v38
  v_fmac_f32_e32 v24, v18, v38
  v_mul_f32_e32 v18, s39, v17
  v_max_f32_e32 v39, 0, v39
  v_fmac_f32_e32 v24, v18, v39
  v_mul_f32_e32 v18, s40, v17
  v_max_f32_e32 v40, 0, v40
  v_fmac_f32_e32 v24, v18, v40
  v_mul_f32_e32 v18, s41, v17
  v_max_f32_e32 v41, 0, v41
  v_fmac_f32_e32 v24, v18, v41
  v_mul_f32_e32 v18, s42, v17
  v_max_f32_e32 v42, 0, v42
  v_fmac_f32_e32 v24, v18, v42
  v_mul_f32_e32 v18, s43, v17
  v_max_f32_e32 v43, 0, v43
  v_fmac_f32_e32 v24, v18, v43
  v_mul_f32_e32 v18, s44, v17
  v_max_f32_e32 v44, 0, v44
  v_fmac_f32_e32 v24, v18, v44
  v_mul_f32_e32 v18, s45, v17
  v_max_f32_e32 v45, 0, v45
  v_fmac_f32_e32 v24, v18, v45
  v_mul_f32_e32 v18, s46, v17
  v_max_f32_e32 v46, 0, v46
  v_fmac_f32_e32 v24, v18, v46
  v_mul_f32_e32 v18, s47, v17
  v_max_f32_e32 v47, 0, v47
  v_fmac_f32_e32 v24, v18, v47
  v_mul_f32_e32 v18, s48, v17
  v_max_f32_e32 v48, 0, v48
  v_fmac_f32_e32 v24, v18, v48
  v_mul_f32_e32 v18, s49, v17
  v_max_f32_e32 v49, 0, v49
  v_fmac_f32_e32 v24, v18, v49
  v_mul_f32_e32 v18, s50, v17
  v_max_f32_e32 v50, 0, v50
  v_fmac_f32_e32 v24, v18, v50
  v_mul_f32_e32 v18, s51, v17
  v_max_f32_e32 v51, 0, v51
  v_fmac_f32_e32 v24, v18, v51
  v_mul_f32_e32 v18, s52, v17
  v_max_f32_e32 v52, 0, v52
  v_fmac_f32_e32 v24, v18, v52
  v_mul_f32_e32 v18, s53, v17
  v_max_f32_e32 v53, 0, v53
  v_fmac_f32_e32 v24, v18, v53
  v_mul_f32_e32 v18, s54, v17
  v_max_f32_e32 v54, 0, v54
  v_fmac_f32_e32 v24, v18, v54
  v_mul_f32_e32 v18, s55, v17
  v_max_f32_e32 v55, 0, v55
  v_fmac_f32_e32 v24, v18, v55
  v_mul_f32_e32 v18, s56, v17
  v_max_f32_e32 v56, 0, v56
  v_fmac_f32_e32 v24, v18, v56
  v_mul_f32_e32 v18, s57, v17
  v_max_f32_e32 v57, 0, v57
  v_fmac_f32_e32 v24, v18, v57
  v_mul_f32_e32 v18, s58, v17
  v_max_f32_e32 v58, 0, v58
  v_fmac_f32_e32 v24, v18, v58
  v_mul_f32_e32 v18, s59, v17
  v_max_f32_e32 v59, 0, v59
  v_fmac_f32_e32 v24, v18, v59
  v_mul_f32_e32 v18, s60, v17
  v_max_f32_e32 v60, 0, v60
  v_fmac_f32_e32 v24, v18, v60
  v_mul_f32_e32 v18, s61, v17
  v_max_f32_e32 v61, 0, v61
  v_fmac_f32_e32 v24, v18, v61
  v_mul_f32_e32 v18, s62, v17
  v_max_f32_e32 v62, 0, v62
  v_fmac_f32_e32 v24, v18, v62
  v_mul_f32_e32 v18, s63, v17
  v_max_f32_e32 v63, 0, v63
  v_fmac_f32_e32 v24, v18, v63
  s_mov_b32 exec_lo, s29
.LK_0009ec:
  v_cmp_gt_u32_e32 vcc_lo, s19, v21
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000a08
  v_lshlrev_b32_e32 v4, 2, v21
  global_store_b32 v4, v24, s[4:5]
.LK_000a08:
  s_mov_b32 exec_lo, s29
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc0 .LK_000a98
  s_or_b32 s24, s14, s15
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_000a98
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_000a98
  v_max_f32_dpp v24, v24, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v24, v24, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v24, v24, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v4, 7, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v4
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000a94
  v_lshrrev_b32_e32 v5, 3, v21
  s_add_u32 s25, s18, 7
  s_lshr_b32 s25, s25, 3
  s_sub_u32 s26, s18, 1
  s_lshr_b32 s26, s26, 3
  v_mov_b32_e32 v6, 0x7f800000
  v_cmp_eq_u32_e32 vcc_lo, s26, v5
  v_cndmask_b32_e32 v24, v24, v6, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s25, v5
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .LK_000a90
  v_lshlrev_b32_e32 v6, 2, v5
  global_store_b32 v6, v24, s[14:15]
.LK_000a90:
  s_mov_b32 exec_lo, s30
.LK_000a94:
  s_mov_b32 exec_lo, s29
.LK_000a98:
  s_endpgm
.LK_000a9c:
  s_cmp_le_u32 s19, s20
  s_cbranch_scc0 .LK_000b64
  v_mov_b32_e32 v3, v0
.LK_000aa8:
  v_cmp_gt_u32_e32 vcc_lo, s20, v3
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000b5c
  v_mov_b32_e32 v4, -1
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .LK_000b38
  v_mov_b32_e32 v4, v3
  s_bitcmp1_b32 s22, 1
  s_cbranch_scc0 .LK_000b08
  v_lshrrev_b32_e32 v5, 3, v3
  v_lshlrev_b32_e32 v5, 2, v5
  global_load_b32 v6, v5, s[12:13]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v7, 3, v6
  v_and_b32_e32 v8, 7, v3
  v_add_nc_u32_e32 v7, v7, v8
  v_cmp_gt_i32_e32 vcc_lo, 0, v6
  s_mov_b32 s31, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s18, v7
  s_and_not1_b32 vcc_lo, vcc_lo, s31
  v_cndmask_b32_e32 v4, -1, v7, vcc_lo
.LK_000b08:
  s_bitcmp1_b32 s22, 0
  s_cbranch_scc0 .LK_000b38
  v_lshlrev_b32_e32 v5, 2, v3
  global_load_b32 v6, v5, s[4:5]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v7, 0xff800000
  v_cmp_eq_u32_e32 vcc_lo, v7, v6
  v_mov_b32_e32 v8, -1
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
.LK_000b38:
  s_mov_b32 exec_lo, s30
  v_lshlrev_b32_e32 v5, 2, v3
  global_store_b32 v5, v4, s[16:17]
  s_mov_b32 exec_lo, s29
  v_add_nc_u32_e32 v3, 0x100, v3
  s_branch .LK_000aa8
.LK_000b5c:
  s_mov_b32 exec_lo, s29
  s_endpgm
.LK_000b64:
  s_mov_b32 s24, 0
  s_mov_b32 s25, s20
  s_mov_b32 s26, 0
  s_mov_b32 s27, 24
  v_lshlrev_b32_e32 v20, 2, v0
  v_mov_b32_e32 v21, 1
.LK_000b7c:
  v_mov_b32_e32 v4, 0
  ds_store_b32 v20, v4
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s28, 0
.LK_000b98:
  s_cmp_lt_u32 s28, s19
  s_cbranch_scc0 .LK_000c34
  v_add_nc_u32_e32 v3, s28, v0
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000c1c
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v5, v4, s[4:5]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v8, 0
  v_cmp_eq_f32_e32 vcc_lo, 0, v5
  v_cndmask_b32_e32 v7, v5, v8, vcc_lo
  v_not_b32_e32 v8, v7
  v_or_b32_e32 v6, 0x80000000, v7
  v_cmp_gt_i32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  v_mov_b32_e32 v8, -1
  v_cmp_u_f32_e32 vcc_lo, v5, v5
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  v_and_b32_e32 v7, s26, v6
  v_cmp_eq_u32_e32 vcc_lo, s24, v7
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .LK_000c18
  v_lshrrev_b32_e32 v8, s27, v6
  v_and_b32_e32 v8, 0xff, v8
  v_lshlrev_b32_e32 v8, 2, v8
  ds_add_u32 v8, v21
.LK_000c18:
  s_mov_b32 exec_lo, s30
.LK_000c1c:
  s_mov_b32 exec_lo, s29
  s_add_u32 s28, s28, 64
  s_add_u32 s28, s28, 64
  s_add_u32 s28, s28, 64
  s_add_u32 s28, s28, 64
  s_branch .LK_000b98
.LK_000c34:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000cd4
  s_mov_b32 s31, 0
  s_mov_b32 s32, 0xff
.LK_000c58:
  v_mov_b32_e32 v4, s32
  v_lshlrev_b32_e32 v4, 2, v4
  ds_load_b32 v5, v4
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s33, v5
  s_add_u32 s34, s31, s33
  s_cmp_ge_u32 s34, s25
  s_cbranch_scc1 .LK_000c88
  s_mov_b32 s31, s34
  s_sub_u32 s32, s32, 1
  s_branch .LK_000c58
.LK_000c88:
  s_lshl_b32 s35, s32, s27
  s_or_b32 s24, s24, s35
  s_sub_u32 s25, s25, s31
  s_mov_b32 s35, 0xff
  s_lshl_b32 s35, s35, s27
  s_or_b32 s26, s26, s35
  v_mov_b32_e32 v4, 0x400
  v_mov_b32_e32 v5, s24
  v_mov_b32_e32 v6, s25
  v_mov_b32_e32 v7, s26
  ds_store_b32 v4, v5
  ds_store_b32 v4, v6 offset:4
  ds_store_b32 v4, v7 offset:8
  s_waitcnt lgkmcnt(0)
.LK_000cd4:
  s_mov_b32 exec_lo, s29
  s_barrier
  v_mov_b32_e32 v4, 0x400
  ds_load_b32 v5, v4
  ds_load_b32 v6, v4 offset:4
  ds_load_b32 v7, v4 offset:8
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s24, v5
  v_readfirstlane_b32 s25, v6
  v_readfirstlane_b32 s26, v7
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .LK_000d20
  s_sub_u32 s27, s27, 8
  s_branch .LK_000b7c
.LK_000d20:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000d4c
  v_mov_b32_e32 v4, 0x490
  v_mov_b32_e32 v5, 0
  ds_store_b32 v4, v5
  ds_store_b32 v4, v5 offset:4
  s_waitcnt lgkmcnt(0)
.LK_000d4c:
  s_mov_b32 exec_lo, s29
  s_barrier
  s_mov_b32 s28, 0
.LK_000d5c:
  s_cmp_lt_u32 s28, s19
  s_cbranch_scc0 .LK_000fc8
  v_add_nc_u32_e32 v3, s28, v0
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_mov_b32 s31, vcc_lo
  v_mov_b32_e32 v5, 0xff800000
  s_and_saveexec_b32 s29, s31
  s_cbranch_execz .LK_000d94
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v5, v4, s[4:5]
  s_waitcnt vmcnt(0)
.LK_000d94:
  s_mov_b32 exec_lo, s29
  v_mov_b32_e32 v8, 0
  v_cmp_eq_f32_e32 vcc_lo, 0, v5
  v_cndmask_b32_e32 v7, v5, v8, vcc_lo
  v_not_b32_e32 v8, v7
  v_or_b32_e32 v6, 0x80000000, v7
  v_cmp_gt_i32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  v_mov_b32_e32 v8, -1
  v_cmp_u_f32_e32 vcc_lo, v5, v5
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, s24, v6
  s_and_b32 s32, vcc_lo, s31
  v_cmp_eq_u32_e32 vcc_lo, s24, v6
  s_and_b32 s33, vcc_lo, s31
  s_bcnt1_i32_b32 s34, s32
  s_bcnt1_i32_b32 s35, s33
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000e08
  v_lshlrev_b32_e32 v4, 2, v2
  v_mov_b32_e32 v7, s34
  v_mov_b32_e32 v8, s35
  ds_store_b32 v4, v7 offset:1040
  ds_store_b32 v4, v8 offset:1072
  s_waitcnt lgkmcnt(0)
.LK_000e08:
  s_mov_b32 exec_lo, s29
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000ed8
  v_mov_b32_e32 v4, 0x490
  ds_load_b32 v7, v4
  ds_load_b32 v8, v4 offset:4
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s36, v7
  v_readfirstlane_b32 s37, v8
  s_mov_b32 s38, 0
.LK_000e48:
  v_mov_b32_e32 v4, s38
  v_lshlrev_b32_e32 v4, 2, v4
  ds_load_b32 v7, v4 offset:1040
  ds_load_b32 v8, v4 offset:1072
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s39, v7
  v_readfirstlane_b32 s40, v8
  v_mov_b32_e32 v7, s36
  v_mov_b32_e32 v8, s37
  ds_store_b32 v4, v7 offset:1104
  ds_store_b32 v4, v8 offset:1136
  s_cmp_lt_u32 s37, s25
  s_cbranch_scc0 .LK_000e98
  s_sub_u32 s41, s25, s37
  s_min_u32 s41, s40, s41
  s_branch .LK_000e9c
.LK_000e98:
  s_mov_b32 s41, 0
.LK_000e9c:
  s_add_u32 s36, s36, s39
  s_add_u32 s36, s36, s41
  s_add_u32 s37, s37, s40
  s_add_u32 s38, s38, 1
  s_cmp_lt_u32 s38, 8
  s_cbranch_scc1 .LK_000e48
  v_mov_b32_e32 v4, 0x490
  v_mov_b32_e32 v7, s36
  v_mov_b32_e32 v8, s37
  ds_store_b32 v4, v7
  ds_store_b32 v4, v8 offset:4
  s_waitcnt lgkmcnt(0)
.LK_000ed8:
  s_mov_b32 exec_lo, s29
  s_barrier
  v_lshlrev_b32_e32 v4, 2, v2
  ds_load_b32 v7, v4 offset:1104
  ds_load_b32 v8, v4 offset:1136
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s36, v7
  v_readfirstlane_b32 s37, v8
  v_mbcnt_lo_u32_b32 v7, s33, 0
  v_add_nc_u32_e32 v7, s37, v7
  v_cmp_gt_u32_e32 vcc_lo, s25, v7
  s_and_b32 s38, vcc_lo, s33
  s_or_b32 s39, s32, s38
  s_cmp_eq_u32 s39, 0
  s_cbranch_scc1 .LK_000fac
  v_mbcnt_lo_u32_b32 v7, s39, 0
  v_add_nc_u32_e32 v7, s36, v7
  s_and_saveexec_b32 s29, s39
  s_cbranch_execz .LK_000fa8
  v_mov_b32_e32 v4, v3
  s_bitcmp1_b32 s22, 1
  s_cbranch_scc0 .LK_000f7c
  v_lshrrev_b32_e32 v8, 3, v3
  v_lshlrev_b32_e32 v8, 2, v8
  global_load_b32 v9, v8, s[12:13]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v10, 3, v9
  v_and_b32_e32 v11, 7, v3
  v_add_nc_u32_e32 v10, v10, v11
  v_cmp_gt_i32_e32 vcc_lo, 0, v9
  s_mov_b32 s40, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s18, v10
  s_and_not1_b32 vcc_lo, vcc_lo, s40
  v_cndmask_b32_e32 v4, -1, v10, vcc_lo
.LK_000f7c:
  s_bitcmp1_b32 s22, 0
  s_cbranch_scc0 .LK_000f98
  v_mov_b32_e32 v8, 0xff800000
  v_cmp_eq_u32_e32 vcc_lo, v8, v5
  v_mov_b32_e32 v9, -1
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
.LK_000f98:
  v_lshlrev_b32_e32 v8, 2, v7
  global_store_b32 v8, v4, s[16:17]
.LK_000fa8:
  s_mov_b32 exec_lo, s29
.LK_000fac:
  s_barrier
  s_add_u32 s28, s28, 64
  s_add_u32 s28, s28, 64
  s_add_u32 s28, s28, 64
  s_add_u32 s28, s28, 64
  s_branch .LK_000d5c
.LK_000fc8:
  s_endpgm
