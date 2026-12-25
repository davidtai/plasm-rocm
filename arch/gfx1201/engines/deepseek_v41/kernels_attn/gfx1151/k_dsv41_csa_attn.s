; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[12:19], s[0:1], 0x20
  s_load_b256 s[20:27], s[0:1], 0x40
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_lshlrev_b32_e32 v3, 6, v1
  v_lshlrev_b32_e32 v4, 5, v1
  v_readfirstlane_b32 s28, v2
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s29, s2, 6
  s_and_b32 s30, s2, 63
  s_add_u32 s31, s18, s29
  s_lshl_b32 s50, s2, 11
  s_lshr_b32 s51, s2, 21
  s_add_u32 s32, s6, s50
  s_addc_u32 s33, s7, s51
  global_load_b128 v[16:19], v3, s[32:33]
  global_load_b128 v[20:23], v3, s[32:33] offset:16
  global_load_b128 v[24:27], v3, s[32:33] offset:32
  global_load_b128 v[28:31], v3, s[32:33] offset:48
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
  v_mov_b32_e32 v5, 0xff800000
  v_mov_b32_e32 v6, 0
  s_sub_u32 s34, s20, 1
  s_cmp_ge_u32 s31, s34
  s_cbranch_scc0 .LK_0000e0
  s_sub_u32 s34, s31, s34
  s_branch .LK_0000e4
.LK_0000e0:
  s_mov_b32 s34, 0
.LK_0000e4:
  s_max_u32 s34, s34, s25
  s_sub_u32 s35, s31, s34
  s_add_u32 s35, s35, 1
  s_mov_b32 s36, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_000120
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .LK_000120
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc1 .LK_000120
  s_add_u32 s37, s31, 1
  s_cmp_eq_u32 s24, 2
  s_cbranch_scc0 .LK_00011c
  s_lshr_b32 s37, s37, 1
.LK_00011c:
  s_min_u32 s36, s23, s37
.LK_000120:
  s_add_u32 s37, s35, s36
  s_mul_i32 s40, s29, s23
  s_lshl_b32 s50, s40, 2
  s_lshr_b32 s51, s40, 30
  s_add_u32 s38, s12, s50
  s_addc_u32 s39, s13, s51
  s_sub_u32 s40, s21, 1
  s_and_b32 s41, s21, s40
  s_cmp_eq_u32 s41, 0
  s_cbranch_scc1 .LK_00014c
  s_mov_b32 s40, 0
.LK_00014c:
  s_waitcnt vmcnt(0)
  s_mov_b32 s42, s28
.LK_000154:
  s_cmp_lt_u32 s42, s37
  s_cbranch_scc0 .LK_000394
  s_cmp_lt_u32 s42, s35
  s_cbranch_scc0 .LK_000198
  s_add_u32 s43, s34, s42
  s_cmp_eq_u32 s40, 0
  s_cbranch_scc0 .LK_000180
.LK_000170:
  s_cmp_lt_u32 s43, s21
  s_cbranch_scc1 .LK_000184
  s_sub_u32 s43, s43, s21
  s_branch .LK_000170
.LK_000180:
  s_and_b32 s43, s43, s40
.LK_000184:
  s_lshl_b32 s50, s43, 10
  s_lshr_b32 s51, s43, 22
  s_add_u32 s44, s8, s50
  s_addc_u32 s45, s9, s51
  s_branch .LK_0001d4
.LK_000198:
  s_sub_u32 s43, s42, s35
  s_lshl_b32 s43, s43, 2
  s_add_u32 s46, s38, s43
  s_addc_u32 s47, s39, 0
  s_load_b32 s43, s[46:47], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_i32 s43, 0
  s_cbranch_scc1 .LK_00038c
  s_cmp_ge_u32 s43, s22
  s_cbranch_scc1 .LK_00038c
  s_lshl_b32 s50, s43, 10
  s_lshr_b32 s51, s43, 22
  s_add_u32 s44, s10, s50
  s_addc_u32 s45, s11, s51
.LK_0001d4:
  global_load_b128 v[7:10], v4, s[44:45]
  global_load_b128 v[11:14], v4, s[44:45] offset:16
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v48, 16, v7
  v_and_b32_e32 v49, 0xffff0000, v7
  v_lshlrev_b32_e32 v50, 16, v8
  v_and_b32_e32 v51, 0xffff0000, v8
  v_lshlrev_b32_e32 v52, 16, v9
  v_and_b32_e32 v53, 0xffff0000, v9
  v_lshlrev_b32_e32 v54, 16, v10
  v_and_b32_e32 v55, 0xffff0000, v10
  v_lshlrev_b32_e32 v56, 16, v11
  v_and_b32_e32 v57, 0xffff0000, v11
  v_lshlrev_b32_e32 v58, 16, v12
  v_and_b32_e32 v59, 0xffff0000, v12
  v_lshlrev_b32_e32 v60, 16, v13
  v_and_b32_e32 v61, 0xffff0000, v13
  v_lshlrev_b32_e32 v62, 16, v14
  v_and_b32_e32 v63, 0xffff0000, v14
  v_mul_f32_e32 v7, v16, v48
  v_fmac_f32_e32 v7, v17, v49
  v_fmac_f32_e32 v7, v18, v50
  v_fmac_f32_e32 v7, v19, v51
  v_fmac_f32_e32 v7, v20, v52
  v_fmac_f32_e32 v7, v21, v53
  v_fmac_f32_e32 v7, v22, v54
  v_fmac_f32_e32 v7, v23, v55
  v_fmac_f32_e32 v7, v24, v56
  v_fmac_f32_e32 v7, v25, v57
  v_fmac_f32_e32 v7, v26, v58
  v_fmac_f32_e32 v7, v27, v59
  v_fmac_f32_e32 v7, v28, v60
  v_fmac_f32_e32 v7, v29, v61
  v_fmac_f32_e32 v7, v30, v62
  v_fmac_f32_e32 v7, v31, v63
  v_add_f32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v8, v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v7, v7, v8
  v_readfirstlane_b32 s46, v7
  v_mov_b32_e32 v7, s46
  v_mul_f32_e32 v7, s27, v7
  v_max_f32_e32 v8, v5, v7
  v_sub_f32_e32 v9, v5, v8
  v_mul_f32_e32 v9, 0x3fb8aa3b, v9
  v_exp_f32_e32 v9, v9
  v_mov_b32_e32 v10, 0
  v_cmp_eq_f32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v9, v9, v10, vcc_lo
  v_sub_f32_e32 v10, v7, v8
  v_mul_f32_e32 v10, 0x3fb8aa3b, v10
  v_exp_f32_e32 v10, v10
  v_mul_f32_e32 v6, v6, v9
  v_add_f32_e32 v6, v6, v10
  v_mov_b32_e32 v5, v8
  v_mul_f32_e32 v32, v32, v9
  v_fmac_f32_e32 v32, v10, v48
  v_mul_f32_e32 v33, v33, v9
  v_fmac_f32_e32 v33, v10, v49
  v_mul_f32_e32 v34, v34, v9
  v_fmac_f32_e32 v34, v10, v50
  v_mul_f32_e32 v35, v35, v9
  v_fmac_f32_e32 v35, v10, v51
  v_mul_f32_e32 v36, v36, v9
  v_fmac_f32_e32 v36, v10, v52
  v_mul_f32_e32 v37, v37, v9
  v_fmac_f32_e32 v37, v10, v53
  v_mul_f32_e32 v38, v38, v9
  v_fmac_f32_e32 v38, v10, v54
  v_mul_f32_e32 v39, v39, v9
  v_fmac_f32_e32 v39, v10, v55
  v_mul_f32_e32 v40, v40, v9
  v_fmac_f32_e32 v40, v10, v56
  v_mul_f32_e32 v41, v41, v9
  v_fmac_f32_e32 v41, v10, v57
  v_mul_f32_e32 v42, v42, v9
  v_fmac_f32_e32 v42, v10, v58
  v_mul_f32_e32 v43, v43, v9
  v_fmac_f32_e32 v43, v10, v59
  v_mul_f32_e32 v44, v44, v9
  v_fmac_f32_e32 v44, v10, v60
  v_mul_f32_e32 v45, v45, v9
  v_fmac_f32_e32 v45, v10, v61
  v_mul_f32_e32 v46, v46, v9
  v_fmac_f32_e32 v46, v10, v62
  v_mul_f32_e32 v47, v47, v9
  v_fmac_f32_e32 v47, v10, v63
.LK_00038c:
  s_add_u32 s42, s42, 4
  s_branch .LK_000154
.LK_000394:
  s_lshl_b32 s43, s28, 11
  v_add_nc_u32_e32 v7, s43, v3
  ds_store_b32 v7, v32
  ds_store_b32 v7, v33 offset:4
  ds_store_b32 v7, v34 offset:8
  ds_store_b32 v7, v35 offset:12
  ds_store_b32 v7, v36 offset:16
  ds_store_b32 v7, v37 offset:20
  ds_store_b32 v7, v38 offset:24
  ds_store_b32 v7, v39 offset:28
  ds_store_b32 v7, v40 offset:32
  ds_store_b32 v7, v41 offset:36
  ds_store_b32 v7, v42 offset:40
  ds_store_b32 v7, v43 offset:44
  ds_store_b32 v7, v44 offset:48
  ds_store_b32 v7, v45 offset:52
  ds_store_b32 v7, v46 offset:56
  ds_store_b32 v7, v47 offset:60
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz .LK_00043c
  v_lshlrev_b32_e32 v8, 2, v2
  ds_store_b32 v8, v5 offset:8192
  ds_store_b32 v8, v6 offset:8208
.LK_00043c:
  s_mov_b32 exec_lo, s44
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .LK_000458
  s_endpgm
.LK_000458:
  s_lshl_b32 s43, s30, 2
  s_add_u32 s46, s14, s43
  s_addc_u32 s47, s15, 0
  s_load_b32 s45, s[46:47], 0x0
  v_mov_b32_e32 v15, 0
  ds_load_b32 v7, v15 offset:8192
  ds_load_b32 v8, v15 offset:8196
  ds_load_b32 v9, v15 offset:8200
  ds_load_b32 v10, v15 offset:8204
  ds_load_b32 v11, v15 offset:8208
  ds_load_b32 v12, v15 offset:8212
  ds_load_b32 v13, v15 offset:8216
  ds_load_b32 v14, v15 offset:8220
  s_waitcnt lgkmcnt(0)
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v5, s45
  v_mov_b32_e32 v15, 0xff800000
  v_cmp_lt_f32_e32 vcc_lo, 0, v11
  v_cndmask_b32_e32 v16, v15, v7, vcc_lo
  v_max_f32_e32 v5, v5, v16
  v_cmp_lt_f32_e32 vcc_lo, 0, v12
  v_cndmask_b32_e32 v16, v15, v8, vcc_lo
  v_max_f32_e32 v5, v5, v16
  v_cmp_lt_f32_e32 vcc_lo, 0, v13
  v_cndmask_b32_e32 v16, v15, v9, vcc_lo
  v_max_f32_e32 v5, v5, v16
  v_cmp_lt_f32_e32 vcc_lo, 0, v14
  v_cndmask_b32_e32 v16, v15, v10, vcc_lo
  v_max_f32_e32 v5, v5, v16
  v_sub_f32_e32 v6, s45, v5
  v_mul_f32_e32 v6, 0x3fb8aa3b, v6
  v_exp_f32_e32 v6, v6
  v_mov_b32_e32 v15, 0
  v_sub_f32_e32 v16, v7, v5
  v_mul_f32_e32 v16, 0x3fb8aa3b, v16
  v_exp_f32_e32 v16, v16
  v_cmp_lt_f32_e32 vcc_lo, 0, v11
  v_cndmask_b32_e32 v16, 0, v16, vcc_lo
  v_fmac_f32_e32 v6, v11, v16
  v_sub_f32_e32 v17, v8, v5
  v_mul_f32_e32 v17, 0x3fb8aa3b, v17
  v_exp_f32_e32 v17, v17
  v_cmp_lt_f32_e32 vcc_lo, 0, v12
  v_cndmask_b32_e32 v17, 0, v17, vcc_lo
  v_fmac_f32_e32 v6, v12, v17
  v_sub_f32_e32 v18, v9, v5
  v_mul_f32_e32 v18, 0x3fb8aa3b, v18
  v_exp_f32_e32 v18, v18
  v_cmp_lt_f32_e32 vcc_lo, 0, v13
  v_cndmask_b32_e32 v18, 0, v18, vcc_lo
  v_fmac_f32_e32 v6, v13, v18
  v_sub_f32_e32 v19, v10, v5
  v_mul_f32_e32 v19, 0x3fb8aa3b, v19
  v_exp_f32_e32 v19, v19
  v_cmp_lt_f32_e32 vcc_lo, 0, v14
  v_cndmask_b32_e32 v19, 0, v19, vcc_lo
  v_fmac_f32_e32 v6, v14, v19
  v_rcp_f32_e32 v7, v6
  v_mul_f32_e32 v8, v6, v7
  v_sub_f32_e32 v8, 2.0, v8
  v_mul_f32_e32 v7, v7, v8
  v_cmp_lt_f32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v6, 0, v7, vcc_lo
  v_mul_f32_e32 v32, v32, v16
  v_mul_f32_e32 v33, v33, v16
  v_mul_f32_e32 v34, v34, v16
  v_mul_f32_e32 v35, v35, v16
  v_mul_f32_e32 v36, v36, v16
  v_mul_f32_e32 v37, v37, v16
  v_mul_f32_e32 v38, v38, v16
  v_mul_f32_e32 v39, v39, v16
  v_mul_f32_e32 v40, v40, v16
  v_mul_f32_e32 v41, v41, v16
  v_mul_f32_e32 v42, v42, v16
  v_mul_f32_e32 v43, v43, v16
  v_mul_f32_e32 v44, v44, v16
  v_mul_f32_e32 v45, v45, v16
  v_mul_f32_e32 v46, v46, v16
  v_mul_f32_e32 v47, v47, v16
  ds_load_b32 v48, v3 offset:2048
  ds_load_b32 v49, v3 offset:2052
  ds_load_b32 v50, v3 offset:2056
  ds_load_b32 v51, v3 offset:2060
  ds_load_b32 v52, v3 offset:2064
  ds_load_b32 v53, v3 offset:2068
  ds_load_b32 v54, v3 offset:2072
  ds_load_b32 v55, v3 offset:2076
  ds_load_b32 v56, v3 offset:2080
  ds_load_b32 v57, v3 offset:2084
  ds_load_b32 v58, v3 offset:2088
  ds_load_b32 v59, v3 offset:2092
  ds_load_b32 v60, v3 offset:2096
  ds_load_b32 v61, v3 offset:2100
  ds_load_b32 v62, v3 offset:2104
  ds_load_b32 v63, v3 offset:2108
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v32, v17, v48
  v_fmac_f32_e32 v33, v17, v49
  v_fmac_f32_e32 v34, v17, v50
  v_fmac_f32_e32 v35, v17, v51
  v_fmac_f32_e32 v36, v17, v52
  v_fmac_f32_e32 v37, v17, v53
  v_fmac_f32_e32 v38, v17, v54
  v_fmac_f32_e32 v39, v17, v55
  v_fmac_f32_e32 v40, v17, v56
  v_fmac_f32_e32 v41, v17, v57
  v_fmac_f32_e32 v42, v17, v58
  v_fmac_f32_e32 v43, v17, v59
  v_fmac_f32_e32 v44, v17, v60
  v_fmac_f32_e32 v45, v17, v61
  v_fmac_f32_e32 v46, v17, v62
  v_fmac_f32_e32 v47, v17, v63
  ds_load_b32 v48, v3 offset:4096
  ds_load_b32 v49, v3 offset:4100
  ds_load_b32 v50, v3 offset:4104
  ds_load_b32 v51, v3 offset:4108
  ds_load_b32 v52, v3 offset:4112
  ds_load_b32 v53, v3 offset:4116
  ds_load_b32 v54, v3 offset:4120
  ds_load_b32 v55, v3 offset:4124
  ds_load_b32 v56, v3 offset:4128
  ds_load_b32 v57, v3 offset:4132
  ds_load_b32 v58, v3 offset:4136
  ds_load_b32 v59, v3 offset:4140
  ds_load_b32 v60, v3 offset:4144
  ds_load_b32 v61, v3 offset:4148
  ds_load_b32 v62, v3 offset:4152
  ds_load_b32 v63, v3 offset:4156
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v32, v18, v48
  v_fmac_f32_e32 v33, v18, v49
  v_fmac_f32_e32 v34, v18, v50
  v_fmac_f32_e32 v35, v18, v51
  v_fmac_f32_e32 v36, v18, v52
  v_fmac_f32_e32 v37, v18, v53
  v_fmac_f32_e32 v38, v18, v54
  v_fmac_f32_e32 v39, v18, v55
  v_fmac_f32_e32 v40, v18, v56
  v_fmac_f32_e32 v41, v18, v57
  v_fmac_f32_e32 v42, v18, v58
  v_fmac_f32_e32 v43, v18, v59
  v_fmac_f32_e32 v44, v18, v60
  v_fmac_f32_e32 v45, v18, v61
  v_fmac_f32_e32 v46, v18, v62
  v_fmac_f32_e32 v47, v18, v63
  ds_load_b32 v48, v3 offset:6144
  ds_load_b32 v49, v3 offset:6148
  ds_load_b32 v50, v3 offset:6152
  ds_load_b32 v51, v3 offset:6156
  ds_load_b32 v52, v3 offset:6160
  ds_load_b32 v53, v3 offset:6164
  ds_load_b32 v54, v3 offset:6168
  ds_load_b32 v55, v3 offset:6172
  ds_load_b32 v56, v3 offset:6176
  ds_load_b32 v57, v3 offset:6180
  ds_load_b32 v58, v3 offset:6184
  ds_load_b32 v59, v3 offset:6188
  ds_load_b32 v60, v3 offset:6192
  ds_load_b32 v61, v3 offset:6196
  ds_load_b32 v62, v3 offset:6200
  ds_load_b32 v63, v3 offset:6204
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v32, v19, v48
  v_fmac_f32_e32 v33, v19, v49
  v_fmac_f32_e32 v34, v19, v50
  v_fmac_f32_e32 v35, v19, v51
  v_fmac_f32_e32 v36, v19, v52
  v_fmac_f32_e32 v37, v19, v53
  v_fmac_f32_e32 v38, v19, v54
  v_fmac_f32_e32 v39, v19, v55
  v_fmac_f32_e32 v40, v19, v56
  v_fmac_f32_e32 v41, v19, v57
  v_fmac_f32_e32 v42, v19, v58
  v_fmac_f32_e32 v43, v19, v59
  v_fmac_f32_e32 v44, v19, v60
  v_fmac_f32_e32 v45, v19, v61
  v_fmac_f32_e32 v46, v19, v62
  v_fmac_f32_e32 v47, v19, v63
  v_mul_f32_e32 v32, v32, v6
  v_mul_f32_e32 v33, v33, v6
  v_mul_f32_e32 v34, v34, v6
  v_mul_f32_e32 v35, v35, v6
  v_mul_f32_e32 v36, v36, v6
  v_mul_f32_e32 v37, v37, v6
  v_mul_f32_e32 v38, v38, v6
  v_mul_f32_e32 v39, v39, v6
  v_mul_f32_e32 v40, v40, v6
  v_mul_f32_e32 v41, v41, v6
  v_mul_f32_e32 v42, v42, v6
  v_mul_f32_e32 v43, v43, v6
  v_mul_f32_e32 v44, v44, v6
  v_mul_f32_e32 v45, v45, v6
  v_mul_f32_e32 v46, v46, v6
  v_mul_f32_e32 v47, v47, v6
  v_cmp_le_u32_e32 vcc_lo, 28, v1
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz .LK_000b54
  v_add_nc_u32_e32 v7, 0xffffffe4, v1
  v_lshlrev_b32_e32 v7, 5, v7
  global_load_b128 v[48:51], v7, s[16:17]
  global_load_b128 v[52:55], v7, s[16:17] offset:16
  v_cvt_f32_u32_e32 v15, s31
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v7, v15, v48
  v_mul_f32_e32 v10, 0.15915494, v7
  v_rndne_f32_e32 v10, v10
  v_fma_f32 v11, v10, 0xc0c90000, v7
  v_fma_f32 v11, v10, 0xbafda000, v11
  v_fma_f32 v11, v10, 0xb4a22169, v11
  v_mul_f32_e32 v11, 0.15915494, v11
  v_cos_f32_e32 v8, v11
  v_sin_f32_e32 v9, v11
  v_mul_f32_e32 v10, v32, v8
  v_fmac_f32_e32 v10, v33, v9
  v_mul_f32_e32 v11, v33, v8
  v_mul_f32_e32 v12, v32, v9
  v_sub_f32_e32 v11, v11, v12
  v_mov_b32_e32 v32, v10
  v_mov_b32_e32 v33, v11
  v_mul_f32_e32 v7, v15, v49
  v_mul_f32_e32 v10, 0.15915494, v7
  v_rndne_f32_e32 v10, v10
  v_fma_f32 v11, v10, 0xc0c90000, v7
  v_fma_f32 v11, v10, 0xbafda000, v11
  v_fma_f32 v11, v10, 0xb4a22169, v11
  v_mul_f32_e32 v11, 0.15915494, v11
  v_cos_f32_e32 v8, v11
  v_sin_f32_e32 v9, v11
  v_mul_f32_e32 v10, v34, v8
  v_fmac_f32_e32 v10, v35, v9
  v_mul_f32_e32 v11, v35, v8
  v_mul_f32_e32 v12, v34, v9
  v_sub_f32_e32 v11, v11, v12
  v_mov_b32_e32 v34, v10
  v_mov_b32_e32 v35, v11
  v_mul_f32_e32 v7, v15, v50
  v_mul_f32_e32 v10, 0.15915494, v7
  v_rndne_f32_e32 v10, v10
  v_fma_f32 v11, v10, 0xc0c90000, v7
  v_fma_f32 v11, v10, 0xbafda000, v11
  v_fma_f32 v11, v10, 0xb4a22169, v11
  v_mul_f32_e32 v11, 0.15915494, v11
  v_cos_f32_e32 v8, v11
  v_sin_f32_e32 v9, v11
  v_mul_f32_e32 v10, v36, v8
  v_fmac_f32_e32 v10, v37, v9
  v_mul_f32_e32 v11, v37, v8
  v_mul_f32_e32 v12, v36, v9
  v_sub_f32_e32 v11, v11, v12
  v_mov_b32_e32 v36, v10
  v_mov_b32_e32 v37, v11
  v_mul_f32_e32 v7, v15, v51
  v_mul_f32_e32 v10, 0.15915494, v7
  v_rndne_f32_e32 v10, v10
  v_fma_f32 v11, v10, 0xc0c90000, v7
  v_fma_f32 v11, v10, 0xbafda000, v11
  v_fma_f32 v11, v10, 0xb4a22169, v11
  v_mul_f32_e32 v11, 0.15915494, v11
  v_cos_f32_e32 v8, v11
  v_sin_f32_e32 v9, v11
  v_mul_f32_e32 v10, v38, v8
  v_fmac_f32_e32 v10, v39, v9
  v_mul_f32_e32 v11, v39, v8
  v_mul_f32_e32 v12, v38, v9
  v_sub_f32_e32 v11, v11, v12
  v_mov_b32_e32 v38, v10
  v_mov_b32_e32 v39, v11
  v_mul_f32_e32 v7, v15, v52
  v_mul_f32_e32 v10, 0.15915494, v7
  v_rndne_f32_e32 v10, v10
  v_fma_f32 v11, v10, 0xc0c90000, v7
  v_fma_f32 v11, v10, 0xbafda000, v11
  v_fma_f32 v11, v10, 0xb4a22169, v11
  v_mul_f32_e32 v11, 0.15915494, v11
  v_cos_f32_e32 v8, v11
  v_sin_f32_e32 v9, v11
  v_mul_f32_e32 v10, v40, v8
  v_fmac_f32_e32 v10, v41, v9
  v_mul_f32_e32 v11, v41, v8
  v_mul_f32_e32 v12, v40, v9
  v_sub_f32_e32 v11, v11, v12
  v_mov_b32_e32 v40, v10
  v_mov_b32_e32 v41, v11
  v_mul_f32_e32 v7, v15, v53
  v_mul_f32_e32 v10, 0.15915494, v7
  v_rndne_f32_e32 v10, v10
  v_fma_f32 v11, v10, 0xc0c90000, v7
  v_fma_f32 v11, v10, 0xbafda000, v11
  v_fma_f32 v11, v10, 0xb4a22169, v11
  v_mul_f32_e32 v11, 0.15915494, v11
  v_cos_f32_e32 v8, v11
  v_sin_f32_e32 v9, v11
  v_mul_f32_e32 v10, v42, v8
  v_fmac_f32_e32 v10, v43, v9
  v_mul_f32_e32 v11, v43, v8
  v_mul_f32_e32 v12, v42, v9
  v_sub_f32_e32 v11, v11, v12
  v_mov_b32_e32 v42, v10
  v_mov_b32_e32 v43, v11
  v_mul_f32_e32 v7, v15, v54
  v_mul_f32_e32 v10, 0.15915494, v7
  v_rndne_f32_e32 v10, v10
  v_fma_f32 v11, v10, 0xc0c90000, v7
  v_fma_f32 v11, v10, 0xbafda000, v11
  v_fma_f32 v11, v10, 0xb4a22169, v11
  v_mul_f32_e32 v11, 0.15915494, v11
  v_cos_f32_e32 v8, v11
  v_sin_f32_e32 v9, v11
  v_mul_f32_e32 v10, v44, v8
  v_fmac_f32_e32 v10, v45, v9
  v_mul_f32_e32 v11, v45, v8
  v_mul_f32_e32 v12, v44, v9
  v_sub_f32_e32 v11, v11, v12
  v_mov_b32_e32 v44, v10
  v_mov_b32_e32 v45, v11
  v_mul_f32_e32 v7, v15, v55
  v_mul_f32_e32 v10, 0.15915494, v7
  v_rndne_f32_e32 v10, v10
  v_fma_f32 v11, v10, 0xc0c90000, v7
  v_fma_f32 v11, v10, 0xbafda000, v11
  v_fma_f32 v11, v10, 0xb4a22169, v11
  v_mul_f32_e32 v11, 0.15915494, v11
  v_cos_f32_e32 v8, v11
  v_sin_f32_e32 v9, v11
  v_mul_f32_e32 v10, v46, v8
  v_fmac_f32_e32 v10, v47, v9
  v_mul_f32_e32 v11, v47, v8
  v_mul_f32_e32 v12, v46, v9
  v_sub_f32_e32 v11, v11, v12
  v_mov_b32_e32 v46, v10
  v_mov_b32_e32 v47, v11
.LK_000b54:
  s_mov_b32 exec_lo, s44
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .LK_000b7c
  s_lshr_b32 s43, s30, 3
  s_and_b32 s44, s30, 7
  s_mul_i32 s43, s43, s19
  s_add_u32 s43, s43, s29
  s_lshl_b32 s43, s43, 3
  s_add_u32 s43, s43, s44
  s_branch .LK_000b80
.LK_000b7c:
  s_mov_b32 s43, s2
.LK_000b80:
  s_lshl_b32 s50, s43, 11
  s_lshr_b32 s51, s43, 21
  s_add_u32 s46, s4, s50
  s_addc_u32 s47, s5, s51
  global_store_b128 v3, v[32:35], s[46:47]
  global_store_b128 v3, v[36:39], s[46:47] offset:16
  global_store_b128 v3, v[40:43], s[46:47] offset:32
  global_store_b128 v3, v[44:47], s[46:47] offset:48
  s_endpgm
