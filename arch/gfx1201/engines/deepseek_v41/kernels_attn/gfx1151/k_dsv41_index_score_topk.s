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
  s_cbranch_scc1 .LK_0012a8
  s_mov_b32 s24, s6
  s_mov_b32 s25, s7
  s_mov_b32 s26, 0x1000
  s_mov_b32 s27, 0
  s_mov_b32 s28, 4
  v_lshlrev_b32_e32 v3, 4, v0
.LK_00004c:
  global_load_b128 v[4:7], v3, s[24:25]
  v_add_nc_u32_e32 v8, s27, v3
  s_waitcnt vmcnt(0)
  ds_store_b32 v8, v4
  ds_store_b32 v8, v5 offset:4
  ds_store_b32 v8, v6 offset:8
  ds_store_b32 v8, v7 offset:12
  s_add_u32 s24, s24, s26
  s_addc_u32 s25, s25, 0
  s_add_u32 s27, s27, s26
  s_sub_u32 s28, s28, 1
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc0 .LK_00004c
  v_cmp_gt_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_0000d0
  v_lshlrev_b32_e32 v4, 2, v0
  global_load_b32 v5, v4, s[10:11]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v5, s23, v5
  v_add_nc_u32_e32 v4, 0x4000, v4
  ds_store_b32 v4, v5
  s_waitcnt lgkmcnt(0)
.LK_0000d0:
  s_mov_b32 exec_lo, s29
  s_barrier
  s_lshl_b32 s24, s2, 8
  v_add_nc_u32_e32 v21, s24, v0
  v_mov_b32_e32 v23, 0
  v_mov_b32_e32 v22, 0
  s_cmp_eq_u32 s21, 1
  s_cbranch_scc1 .LK_000108
  v_cmp_gt_u32_e32 vcc_lo, s18, v21
  v_mov_b32_e32 v4, 1
  v_cndmask_b32_e32 v23, 0, v4, vcc_lo
  v_cndmask_b32_e32 v22, 0, v21, vcc_lo
  s_branch .LK_000158
.LK_000108:
  v_cmp_gt_u32_e32 vcc_lo, s19, v21
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_000154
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
.LK_000154:
  s_mov_b32 exec_lo, s29
.LK_000158:
  v_mov_b32_e32 v24, 0xff800000
  v_cmp_ne_u32_e32 vcc_lo, 0, v23
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_0011f4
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
  v_lshlrev_b32_e32 v25, 8, v22
  v_mov_b32_e32 v16, 0
  s_mov_b32 s28, 16
.LK_0001f8:
  global_load_b128 v[4:7], v25, s[8:9]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v8, 16, v4
  v_and_b32_e32 v9, 0xffff0000, v4
  v_lshlrev_b32_e32 v10, 16, v5
  v_and_b32_e32 v11, 0xffff0000, v5
  v_lshlrev_b32_e32 v12, 16, v6
  v_and_b32_e32 v13, 0xffff0000, v6
  v_lshlrev_b32_e32 v14, 16, v7
  v_and_b32_e32 v15, 0xffff0000, v7
  ds_load_b32 v17, v16
  ds_load_b32 v18, v16 offset:512
  ds_load_b32 v19, v16 offset:1024
  ds_load_b32 v20, v16 offset:1536
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v32, v17, v8
  v_fmac_f32_e32 v33, v18, v8
  v_fmac_f32_e32 v34, v19, v8
  v_fmac_f32_e32 v35, v20, v8
  ds_load_b32 v17, v16 offset:2048
  ds_load_b32 v18, v16 offset:2560
  ds_load_b32 v19, v16 offset:3072
  ds_load_b32 v20, v16 offset:3584
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v36, v17, v8
  v_fmac_f32_e32 v37, v18, v8
  v_fmac_f32_e32 v38, v19, v8
  v_fmac_f32_e32 v39, v20, v8
  ds_load_b32 v17, v16 offset:4096
  ds_load_b32 v18, v16 offset:4608
  ds_load_b32 v19, v16 offset:5120
  ds_load_b32 v20, v16 offset:5632
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v40, v17, v8
  v_fmac_f32_e32 v41, v18, v8
  v_fmac_f32_e32 v42, v19, v8
  v_fmac_f32_e32 v43, v20, v8
  ds_load_b32 v17, v16 offset:6144
  ds_load_b32 v18, v16 offset:6656
  ds_load_b32 v19, v16 offset:7168
  ds_load_b32 v20, v16 offset:7680
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v44, v17, v8
  v_fmac_f32_e32 v45, v18, v8
  v_fmac_f32_e32 v46, v19, v8
  v_fmac_f32_e32 v47, v20, v8
  ds_load_b32 v17, v16 offset:8192
  ds_load_b32 v18, v16 offset:8704
  ds_load_b32 v19, v16 offset:9216
  ds_load_b32 v20, v16 offset:9728
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v48, v17, v8
  v_fmac_f32_e32 v49, v18, v8
  v_fmac_f32_e32 v50, v19, v8
  v_fmac_f32_e32 v51, v20, v8
  ds_load_b32 v17, v16 offset:10240
  ds_load_b32 v18, v16 offset:10752
  ds_load_b32 v19, v16 offset:11264
  ds_load_b32 v20, v16 offset:11776
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v52, v17, v8
  v_fmac_f32_e32 v53, v18, v8
  v_fmac_f32_e32 v54, v19, v8
  v_fmac_f32_e32 v55, v20, v8
  ds_load_b32 v17, v16 offset:12288
  ds_load_b32 v18, v16 offset:12800
  ds_load_b32 v19, v16 offset:13312
  ds_load_b32 v20, v16 offset:13824
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v56, v17, v8
  v_fmac_f32_e32 v57, v18, v8
  v_fmac_f32_e32 v58, v19, v8
  v_fmac_f32_e32 v59, v20, v8
  ds_load_b32 v17, v16 offset:14336
  ds_load_b32 v18, v16 offset:14848
  ds_load_b32 v19, v16 offset:15360
  ds_load_b32 v20, v16 offset:15872
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v60, v17, v8
  v_fmac_f32_e32 v61, v18, v8
  v_fmac_f32_e32 v62, v19, v8
  v_fmac_f32_e32 v63, v20, v8
  v_add_nc_u32_e32 v16, 4, v16
  ds_load_b32 v17, v16
  ds_load_b32 v18, v16 offset:512
  ds_load_b32 v19, v16 offset:1024
  ds_load_b32 v20, v16 offset:1536
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v32, v17, v9
  v_fmac_f32_e32 v33, v18, v9
  v_fmac_f32_e32 v34, v19, v9
  v_fmac_f32_e32 v35, v20, v9
  ds_load_b32 v17, v16 offset:2048
  ds_load_b32 v18, v16 offset:2560
  ds_load_b32 v19, v16 offset:3072
  ds_load_b32 v20, v16 offset:3584
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v36, v17, v9
  v_fmac_f32_e32 v37, v18, v9
  v_fmac_f32_e32 v38, v19, v9
  v_fmac_f32_e32 v39, v20, v9
  ds_load_b32 v17, v16 offset:4096
  ds_load_b32 v18, v16 offset:4608
  ds_load_b32 v19, v16 offset:5120
  ds_load_b32 v20, v16 offset:5632
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v40, v17, v9
  v_fmac_f32_e32 v41, v18, v9
  v_fmac_f32_e32 v42, v19, v9
  v_fmac_f32_e32 v43, v20, v9
  ds_load_b32 v17, v16 offset:6144
  ds_load_b32 v18, v16 offset:6656
  ds_load_b32 v19, v16 offset:7168
  ds_load_b32 v20, v16 offset:7680
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v44, v17, v9
  v_fmac_f32_e32 v45, v18, v9
  v_fmac_f32_e32 v46, v19, v9
  v_fmac_f32_e32 v47, v20, v9
  ds_load_b32 v17, v16 offset:8192
  ds_load_b32 v18, v16 offset:8704
  ds_load_b32 v19, v16 offset:9216
  ds_load_b32 v20, v16 offset:9728
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v48, v17, v9
  v_fmac_f32_e32 v49, v18, v9
  v_fmac_f32_e32 v50, v19, v9
  v_fmac_f32_e32 v51, v20, v9
  ds_load_b32 v17, v16 offset:10240
  ds_load_b32 v18, v16 offset:10752
  ds_load_b32 v19, v16 offset:11264
  ds_load_b32 v20, v16 offset:11776
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v52, v17, v9
  v_fmac_f32_e32 v53, v18, v9
  v_fmac_f32_e32 v54, v19, v9
  v_fmac_f32_e32 v55, v20, v9
  ds_load_b32 v17, v16 offset:12288
  ds_load_b32 v18, v16 offset:12800
  ds_load_b32 v19, v16 offset:13312
  ds_load_b32 v20, v16 offset:13824
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v56, v17, v9
  v_fmac_f32_e32 v57, v18, v9
  v_fmac_f32_e32 v58, v19, v9
  v_fmac_f32_e32 v59, v20, v9
  ds_load_b32 v17, v16 offset:14336
  ds_load_b32 v18, v16 offset:14848
  ds_load_b32 v19, v16 offset:15360
  ds_load_b32 v20, v16 offset:15872
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v60, v17, v9
  v_fmac_f32_e32 v61, v18, v9
  v_fmac_f32_e32 v62, v19, v9
  v_fmac_f32_e32 v63, v20, v9
  v_add_nc_u32_e32 v16, 4, v16
  ds_load_b32 v17, v16
  ds_load_b32 v18, v16 offset:512
  ds_load_b32 v19, v16 offset:1024
  ds_load_b32 v20, v16 offset:1536
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v32, v17, v10
  v_fmac_f32_e32 v33, v18, v10
  v_fmac_f32_e32 v34, v19, v10
  v_fmac_f32_e32 v35, v20, v10
  ds_load_b32 v17, v16 offset:2048
  ds_load_b32 v18, v16 offset:2560
  ds_load_b32 v19, v16 offset:3072
  ds_load_b32 v20, v16 offset:3584
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v36, v17, v10
  v_fmac_f32_e32 v37, v18, v10
  v_fmac_f32_e32 v38, v19, v10
  v_fmac_f32_e32 v39, v20, v10
  ds_load_b32 v17, v16 offset:4096
  ds_load_b32 v18, v16 offset:4608
  ds_load_b32 v19, v16 offset:5120
  ds_load_b32 v20, v16 offset:5632
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v40, v17, v10
  v_fmac_f32_e32 v41, v18, v10
  v_fmac_f32_e32 v42, v19, v10
  v_fmac_f32_e32 v43, v20, v10
  ds_load_b32 v17, v16 offset:6144
  ds_load_b32 v18, v16 offset:6656
  ds_load_b32 v19, v16 offset:7168
  ds_load_b32 v20, v16 offset:7680
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v44, v17, v10
  v_fmac_f32_e32 v45, v18, v10
  v_fmac_f32_e32 v46, v19, v10
  v_fmac_f32_e32 v47, v20, v10
  ds_load_b32 v17, v16 offset:8192
  ds_load_b32 v18, v16 offset:8704
  ds_load_b32 v19, v16 offset:9216
  ds_load_b32 v20, v16 offset:9728
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v48, v17, v10
  v_fmac_f32_e32 v49, v18, v10
  v_fmac_f32_e32 v50, v19, v10
  v_fmac_f32_e32 v51, v20, v10
  ds_load_b32 v17, v16 offset:10240
  ds_load_b32 v18, v16 offset:10752
  ds_load_b32 v19, v16 offset:11264
  ds_load_b32 v20, v16 offset:11776
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v52, v17, v10
  v_fmac_f32_e32 v53, v18, v10
  v_fmac_f32_e32 v54, v19, v10
  v_fmac_f32_e32 v55, v20, v10
  ds_load_b32 v17, v16 offset:12288
  ds_load_b32 v18, v16 offset:12800
  ds_load_b32 v19, v16 offset:13312
  ds_load_b32 v20, v16 offset:13824
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v56, v17, v10
  v_fmac_f32_e32 v57, v18, v10
  v_fmac_f32_e32 v58, v19, v10
  v_fmac_f32_e32 v59, v20, v10
  ds_load_b32 v17, v16 offset:14336
  ds_load_b32 v18, v16 offset:14848
  ds_load_b32 v19, v16 offset:15360
  ds_load_b32 v20, v16 offset:15872
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v60, v17, v10
  v_fmac_f32_e32 v61, v18, v10
  v_fmac_f32_e32 v62, v19, v10
  v_fmac_f32_e32 v63, v20, v10
  v_add_nc_u32_e32 v16, 4, v16
  ds_load_b32 v17, v16
  ds_load_b32 v18, v16 offset:512
  ds_load_b32 v19, v16 offset:1024
  ds_load_b32 v20, v16 offset:1536
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v32, v17, v11
  v_fmac_f32_e32 v33, v18, v11
  v_fmac_f32_e32 v34, v19, v11
  v_fmac_f32_e32 v35, v20, v11
  ds_load_b32 v17, v16 offset:2048
  ds_load_b32 v18, v16 offset:2560
  ds_load_b32 v19, v16 offset:3072
  ds_load_b32 v20, v16 offset:3584
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v36, v17, v11
  v_fmac_f32_e32 v37, v18, v11
  v_fmac_f32_e32 v38, v19, v11
  v_fmac_f32_e32 v39, v20, v11
  ds_load_b32 v17, v16 offset:4096
  ds_load_b32 v18, v16 offset:4608
  ds_load_b32 v19, v16 offset:5120
  ds_load_b32 v20, v16 offset:5632
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v40, v17, v11
  v_fmac_f32_e32 v41, v18, v11
  v_fmac_f32_e32 v42, v19, v11
  v_fmac_f32_e32 v43, v20, v11
  ds_load_b32 v17, v16 offset:6144
  ds_load_b32 v18, v16 offset:6656
  ds_load_b32 v19, v16 offset:7168
  ds_load_b32 v20, v16 offset:7680
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v44, v17, v11
  v_fmac_f32_e32 v45, v18, v11
  v_fmac_f32_e32 v46, v19, v11
  v_fmac_f32_e32 v47, v20, v11
  ds_load_b32 v17, v16 offset:8192
  ds_load_b32 v18, v16 offset:8704
  ds_load_b32 v19, v16 offset:9216
  ds_load_b32 v20, v16 offset:9728
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v48, v17, v11
  v_fmac_f32_e32 v49, v18, v11
  v_fmac_f32_e32 v50, v19, v11
  v_fmac_f32_e32 v51, v20, v11
  ds_load_b32 v17, v16 offset:10240
  ds_load_b32 v18, v16 offset:10752
  ds_load_b32 v19, v16 offset:11264
  ds_load_b32 v20, v16 offset:11776
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v52, v17, v11
  v_fmac_f32_e32 v53, v18, v11
  v_fmac_f32_e32 v54, v19, v11
  v_fmac_f32_e32 v55, v20, v11
  ds_load_b32 v17, v16 offset:12288
  ds_load_b32 v18, v16 offset:12800
  ds_load_b32 v19, v16 offset:13312
  ds_load_b32 v20, v16 offset:13824
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v56, v17, v11
  v_fmac_f32_e32 v57, v18, v11
  v_fmac_f32_e32 v58, v19, v11
  v_fmac_f32_e32 v59, v20, v11
  ds_load_b32 v17, v16 offset:14336
  ds_load_b32 v18, v16 offset:14848
  ds_load_b32 v19, v16 offset:15360
  ds_load_b32 v20, v16 offset:15872
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v60, v17, v11
  v_fmac_f32_e32 v61, v18, v11
  v_fmac_f32_e32 v62, v19, v11
  v_fmac_f32_e32 v63, v20, v11
  v_add_nc_u32_e32 v16, 4, v16
  ds_load_b32 v17, v16
  ds_load_b32 v18, v16 offset:512
  ds_load_b32 v19, v16 offset:1024
  ds_load_b32 v20, v16 offset:1536
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v32, v17, v12
  v_fmac_f32_e32 v33, v18, v12
  v_fmac_f32_e32 v34, v19, v12
  v_fmac_f32_e32 v35, v20, v12
  ds_load_b32 v17, v16 offset:2048
  ds_load_b32 v18, v16 offset:2560
  ds_load_b32 v19, v16 offset:3072
  ds_load_b32 v20, v16 offset:3584
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v36, v17, v12
  v_fmac_f32_e32 v37, v18, v12
  v_fmac_f32_e32 v38, v19, v12
  v_fmac_f32_e32 v39, v20, v12
  ds_load_b32 v17, v16 offset:4096
  ds_load_b32 v18, v16 offset:4608
  ds_load_b32 v19, v16 offset:5120
  ds_load_b32 v20, v16 offset:5632
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v40, v17, v12
  v_fmac_f32_e32 v41, v18, v12
  v_fmac_f32_e32 v42, v19, v12
  v_fmac_f32_e32 v43, v20, v12
  ds_load_b32 v17, v16 offset:6144
  ds_load_b32 v18, v16 offset:6656
  ds_load_b32 v19, v16 offset:7168
  ds_load_b32 v20, v16 offset:7680
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v44, v17, v12
  v_fmac_f32_e32 v45, v18, v12
  v_fmac_f32_e32 v46, v19, v12
  v_fmac_f32_e32 v47, v20, v12
  ds_load_b32 v17, v16 offset:8192
  ds_load_b32 v18, v16 offset:8704
  ds_load_b32 v19, v16 offset:9216
  ds_load_b32 v20, v16 offset:9728
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v48, v17, v12
  v_fmac_f32_e32 v49, v18, v12
  v_fmac_f32_e32 v50, v19, v12
  v_fmac_f32_e32 v51, v20, v12
  ds_load_b32 v17, v16 offset:10240
  ds_load_b32 v18, v16 offset:10752
  ds_load_b32 v19, v16 offset:11264
  ds_load_b32 v20, v16 offset:11776
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v52, v17, v12
  v_fmac_f32_e32 v53, v18, v12
  v_fmac_f32_e32 v54, v19, v12
  v_fmac_f32_e32 v55, v20, v12
  ds_load_b32 v17, v16 offset:12288
  ds_load_b32 v18, v16 offset:12800
  ds_load_b32 v19, v16 offset:13312
  ds_load_b32 v20, v16 offset:13824
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v56, v17, v12
  v_fmac_f32_e32 v57, v18, v12
  v_fmac_f32_e32 v58, v19, v12
  v_fmac_f32_e32 v59, v20, v12
  ds_load_b32 v17, v16 offset:14336
  ds_load_b32 v18, v16 offset:14848
  ds_load_b32 v19, v16 offset:15360
  ds_load_b32 v20, v16 offset:15872
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v60, v17, v12
  v_fmac_f32_e32 v61, v18, v12
  v_fmac_f32_e32 v62, v19, v12
  v_fmac_f32_e32 v63, v20, v12
  v_add_nc_u32_e32 v16, 4, v16
  ds_load_b32 v17, v16
  ds_load_b32 v18, v16 offset:512
  ds_load_b32 v19, v16 offset:1024
  ds_load_b32 v20, v16 offset:1536
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v32, v17, v13
  v_fmac_f32_e32 v33, v18, v13
  v_fmac_f32_e32 v34, v19, v13
  v_fmac_f32_e32 v35, v20, v13
  ds_load_b32 v17, v16 offset:2048
  ds_load_b32 v18, v16 offset:2560
  ds_load_b32 v19, v16 offset:3072
  ds_load_b32 v20, v16 offset:3584
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v36, v17, v13
  v_fmac_f32_e32 v37, v18, v13
  v_fmac_f32_e32 v38, v19, v13
  v_fmac_f32_e32 v39, v20, v13
  ds_load_b32 v17, v16 offset:4096
  ds_load_b32 v18, v16 offset:4608
  ds_load_b32 v19, v16 offset:5120
  ds_load_b32 v20, v16 offset:5632
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v40, v17, v13
  v_fmac_f32_e32 v41, v18, v13
  v_fmac_f32_e32 v42, v19, v13
  v_fmac_f32_e32 v43, v20, v13
  ds_load_b32 v17, v16 offset:6144
  ds_load_b32 v18, v16 offset:6656
  ds_load_b32 v19, v16 offset:7168
  ds_load_b32 v20, v16 offset:7680
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v44, v17, v13
  v_fmac_f32_e32 v45, v18, v13
  v_fmac_f32_e32 v46, v19, v13
  v_fmac_f32_e32 v47, v20, v13
  ds_load_b32 v17, v16 offset:8192
  ds_load_b32 v18, v16 offset:8704
  ds_load_b32 v19, v16 offset:9216
  ds_load_b32 v20, v16 offset:9728
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v48, v17, v13
  v_fmac_f32_e32 v49, v18, v13
  v_fmac_f32_e32 v50, v19, v13
  v_fmac_f32_e32 v51, v20, v13
  ds_load_b32 v17, v16 offset:10240
  ds_load_b32 v18, v16 offset:10752
  ds_load_b32 v19, v16 offset:11264
  ds_load_b32 v20, v16 offset:11776
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v52, v17, v13
  v_fmac_f32_e32 v53, v18, v13
  v_fmac_f32_e32 v54, v19, v13
  v_fmac_f32_e32 v55, v20, v13
  ds_load_b32 v17, v16 offset:12288
  ds_load_b32 v18, v16 offset:12800
  ds_load_b32 v19, v16 offset:13312
  ds_load_b32 v20, v16 offset:13824
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v56, v17, v13
  v_fmac_f32_e32 v57, v18, v13
  v_fmac_f32_e32 v58, v19, v13
  v_fmac_f32_e32 v59, v20, v13
  ds_load_b32 v17, v16 offset:14336
  ds_load_b32 v18, v16 offset:14848
  ds_load_b32 v19, v16 offset:15360
  ds_load_b32 v20, v16 offset:15872
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v60, v17, v13
  v_fmac_f32_e32 v61, v18, v13
  v_fmac_f32_e32 v62, v19, v13
  v_fmac_f32_e32 v63, v20, v13
  v_add_nc_u32_e32 v16, 4, v16
  ds_load_b32 v17, v16
  ds_load_b32 v18, v16 offset:512
  ds_load_b32 v19, v16 offset:1024
  ds_load_b32 v20, v16 offset:1536
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v32, v17, v14
  v_fmac_f32_e32 v33, v18, v14
  v_fmac_f32_e32 v34, v19, v14
  v_fmac_f32_e32 v35, v20, v14
  ds_load_b32 v17, v16 offset:2048
  ds_load_b32 v18, v16 offset:2560
  ds_load_b32 v19, v16 offset:3072
  ds_load_b32 v20, v16 offset:3584
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v36, v17, v14
  v_fmac_f32_e32 v37, v18, v14
  v_fmac_f32_e32 v38, v19, v14
  v_fmac_f32_e32 v39, v20, v14
  ds_load_b32 v17, v16 offset:4096
  ds_load_b32 v18, v16 offset:4608
  ds_load_b32 v19, v16 offset:5120
  ds_load_b32 v20, v16 offset:5632
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v40, v17, v14
  v_fmac_f32_e32 v41, v18, v14
  v_fmac_f32_e32 v42, v19, v14
  v_fmac_f32_e32 v43, v20, v14
  ds_load_b32 v17, v16 offset:6144
  ds_load_b32 v18, v16 offset:6656
  ds_load_b32 v19, v16 offset:7168
  ds_load_b32 v20, v16 offset:7680
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v44, v17, v14
  v_fmac_f32_e32 v45, v18, v14
  v_fmac_f32_e32 v46, v19, v14
  v_fmac_f32_e32 v47, v20, v14
  ds_load_b32 v17, v16 offset:8192
  ds_load_b32 v18, v16 offset:8704
  ds_load_b32 v19, v16 offset:9216
  ds_load_b32 v20, v16 offset:9728
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v48, v17, v14
  v_fmac_f32_e32 v49, v18, v14
  v_fmac_f32_e32 v50, v19, v14
  v_fmac_f32_e32 v51, v20, v14
  ds_load_b32 v17, v16 offset:10240
  ds_load_b32 v18, v16 offset:10752
  ds_load_b32 v19, v16 offset:11264
  ds_load_b32 v20, v16 offset:11776
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v52, v17, v14
  v_fmac_f32_e32 v53, v18, v14
  v_fmac_f32_e32 v54, v19, v14
  v_fmac_f32_e32 v55, v20, v14
  ds_load_b32 v17, v16 offset:12288
  ds_load_b32 v18, v16 offset:12800
  ds_load_b32 v19, v16 offset:13312
  ds_load_b32 v20, v16 offset:13824
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v56, v17, v14
  v_fmac_f32_e32 v57, v18, v14
  v_fmac_f32_e32 v58, v19, v14
  v_fmac_f32_e32 v59, v20, v14
  ds_load_b32 v17, v16 offset:14336
  ds_load_b32 v18, v16 offset:14848
  ds_load_b32 v19, v16 offset:15360
  ds_load_b32 v20, v16 offset:15872
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v60, v17, v14
  v_fmac_f32_e32 v61, v18, v14
  v_fmac_f32_e32 v62, v19, v14
  v_fmac_f32_e32 v63, v20, v14
  v_add_nc_u32_e32 v16, 4, v16
  ds_load_b32 v17, v16
  ds_load_b32 v18, v16 offset:512
  ds_load_b32 v19, v16 offset:1024
  ds_load_b32 v20, v16 offset:1536
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v32, v17, v15
  v_fmac_f32_e32 v33, v18, v15
  v_fmac_f32_e32 v34, v19, v15
  v_fmac_f32_e32 v35, v20, v15
  ds_load_b32 v17, v16 offset:2048
  ds_load_b32 v18, v16 offset:2560
  ds_load_b32 v19, v16 offset:3072
  ds_load_b32 v20, v16 offset:3584
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v36, v17, v15
  v_fmac_f32_e32 v37, v18, v15
  v_fmac_f32_e32 v38, v19, v15
  v_fmac_f32_e32 v39, v20, v15
  ds_load_b32 v17, v16 offset:4096
  ds_load_b32 v18, v16 offset:4608
  ds_load_b32 v19, v16 offset:5120
  ds_load_b32 v20, v16 offset:5632
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v40, v17, v15
  v_fmac_f32_e32 v41, v18, v15
  v_fmac_f32_e32 v42, v19, v15
  v_fmac_f32_e32 v43, v20, v15
  ds_load_b32 v17, v16 offset:6144
  ds_load_b32 v18, v16 offset:6656
  ds_load_b32 v19, v16 offset:7168
  ds_load_b32 v20, v16 offset:7680
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v44, v17, v15
  v_fmac_f32_e32 v45, v18, v15
  v_fmac_f32_e32 v46, v19, v15
  v_fmac_f32_e32 v47, v20, v15
  ds_load_b32 v17, v16 offset:8192
  ds_load_b32 v18, v16 offset:8704
  ds_load_b32 v19, v16 offset:9216
  ds_load_b32 v20, v16 offset:9728
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v48, v17, v15
  v_fmac_f32_e32 v49, v18, v15
  v_fmac_f32_e32 v50, v19, v15
  v_fmac_f32_e32 v51, v20, v15
  ds_load_b32 v17, v16 offset:10240
  ds_load_b32 v18, v16 offset:10752
  ds_load_b32 v19, v16 offset:11264
  ds_load_b32 v20, v16 offset:11776
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v52, v17, v15
  v_fmac_f32_e32 v53, v18, v15
  v_fmac_f32_e32 v54, v19, v15
  v_fmac_f32_e32 v55, v20, v15
  ds_load_b32 v17, v16 offset:12288
  ds_load_b32 v18, v16 offset:12800
  ds_load_b32 v19, v16 offset:13312
  ds_load_b32 v20, v16 offset:13824
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v56, v17, v15
  v_fmac_f32_e32 v57, v18, v15
  v_fmac_f32_e32 v58, v19, v15
  v_fmac_f32_e32 v59, v20, v15
  ds_load_b32 v17, v16 offset:14336
  ds_load_b32 v18, v16 offset:14848
  ds_load_b32 v19, v16 offset:15360
  ds_load_b32 v20, v16 offset:15872
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v60, v17, v15
  v_fmac_f32_e32 v61, v18, v15
  v_fmac_f32_e32 v62, v19, v15
  v_fmac_f32_e32 v63, v20, v15
  v_add_nc_u32_e32 v16, 4, v16
  v_add_nc_u32_e32 v25, 16, v25
  s_sub_u32 s28, s28, 1
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc0 .LK_0001f8
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v16, 0x4000
  ds_load_b32 v17, v16
  v_max_f32_e32 v32, 0, v32
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v32
  ds_load_b32 v17, v16 offset:4
  v_max_f32_e32 v33, 0, v33
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v33
  ds_load_b32 v17, v16 offset:8
  v_max_f32_e32 v34, 0, v34
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v34
  ds_load_b32 v17, v16 offset:12
  v_max_f32_e32 v35, 0, v35
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v35
  ds_load_b32 v17, v16 offset:16
  v_max_f32_e32 v36, 0, v36
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v36
  ds_load_b32 v17, v16 offset:20
  v_max_f32_e32 v37, 0, v37
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v37
  ds_load_b32 v17, v16 offset:24
  v_max_f32_e32 v38, 0, v38
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v38
  ds_load_b32 v17, v16 offset:28
  v_max_f32_e32 v39, 0, v39
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v39
  ds_load_b32 v17, v16 offset:32
  v_max_f32_e32 v40, 0, v40
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v40
  ds_load_b32 v17, v16 offset:36
  v_max_f32_e32 v41, 0, v41
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v41
  ds_load_b32 v17, v16 offset:40
  v_max_f32_e32 v42, 0, v42
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v42
  ds_load_b32 v17, v16 offset:44
  v_max_f32_e32 v43, 0, v43
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v43
  ds_load_b32 v17, v16 offset:48
  v_max_f32_e32 v44, 0, v44
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v44
  ds_load_b32 v17, v16 offset:52
  v_max_f32_e32 v45, 0, v45
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v45
  ds_load_b32 v17, v16 offset:56
  v_max_f32_e32 v46, 0, v46
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v46
  ds_load_b32 v17, v16 offset:60
  v_max_f32_e32 v47, 0, v47
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v47
  ds_load_b32 v17, v16 offset:64
  v_max_f32_e32 v48, 0, v48
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v48
  ds_load_b32 v17, v16 offset:68
  v_max_f32_e32 v49, 0, v49
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v49
  ds_load_b32 v17, v16 offset:72
  v_max_f32_e32 v50, 0, v50
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v50
  ds_load_b32 v17, v16 offset:76
  v_max_f32_e32 v51, 0, v51
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v51
  ds_load_b32 v17, v16 offset:80
  v_max_f32_e32 v52, 0, v52
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v52
  ds_load_b32 v17, v16 offset:84
  v_max_f32_e32 v53, 0, v53
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v53
  ds_load_b32 v17, v16 offset:88
  v_max_f32_e32 v54, 0, v54
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v54
  ds_load_b32 v17, v16 offset:92
  v_max_f32_e32 v55, 0, v55
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v55
  ds_load_b32 v17, v16 offset:96
  v_max_f32_e32 v56, 0, v56
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v56
  ds_load_b32 v17, v16 offset:100
  v_max_f32_e32 v57, 0, v57
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v57
  ds_load_b32 v17, v16 offset:104
  v_max_f32_e32 v58, 0, v58
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v58
  ds_load_b32 v17, v16 offset:108
  v_max_f32_e32 v59, 0, v59
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v59
  ds_load_b32 v17, v16 offset:112
  v_max_f32_e32 v60, 0, v60
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v60
  ds_load_b32 v17, v16 offset:116
  v_max_f32_e32 v61, 0, v61
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v61
  ds_load_b32 v17, v16 offset:120
  v_max_f32_e32 v62, 0, v62
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v62
  ds_load_b32 v17, v16 offset:124
  v_max_f32_e32 v63, 0, v63
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v24, v17, v63
.LK_0011f4:
  s_mov_b32 exec_lo, s29
  v_cmp_gt_u32_e32 vcc_lo, s19, v21
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_001214
  v_lshlrev_b32_e32 v4, 2, v21
  global_store_b32 v4, v24, s[4:5]
.LK_001214:
  s_mov_b32 exec_lo, s29
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc0 .LK_0012a4
  s_or_b32 s24, s14, s15
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_0012a4
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_0012a4
  v_max_f32_dpp v24, v24, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v24, v24, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v24, v24, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v4, 7, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v4
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_0012a0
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
  s_cbranch_execz .LK_00129c
  v_lshlrev_b32_e32 v6, 2, v5
  global_store_b32 v6, v24, s[14:15]
.LK_00129c:
  s_mov_b32 exec_lo, s30
.LK_0012a0:
  s_mov_b32 exec_lo, s29
.LK_0012a4:
  s_endpgm
.LK_0012a8:
  s_cmp_le_u32 s19, s20
  s_cbranch_scc0 .LK_001370
  v_mov_b32_e32 v3, v0
.LK_0012b4:
  v_cmp_gt_u32_e32 vcc_lo, s20, v3
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_001368
  v_mov_b32_e32 v4, -1
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .LK_001344
  v_mov_b32_e32 v4, v3
  s_bitcmp1_b32 s22, 1
  s_cbranch_scc0 .LK_001314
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
.LK_001314:
  s_bitcmp1_b32 s22, 0
  s_cbranch_scc0 .LK_001344
  v_lshlrev_b32_e32 v5, 2, v3
  global_load_b32 v6, v5, s[4:5]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v7, 0xff800000
  v_cmp_eq_u32_e32 vcc_lo, v7, v6
  v_mov_b32_e32 v8, -1
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
.LK_001344:
  s_mov_b32 exec_lo, s30
  v_lshlrev_b32_e32 v5, 2, v3
  global_store_b32 v5, v4, s[16:17]
  s_mov_b32 exec_lo, s29
  v_add_nc_u32_e32 v3, 0x100, v3
  s_branch .LK_0012b4
.LK_001368:
  s_mov_b32 exec_lo, s29
  s_endpgm
.LK_001370:
  s_mov_b32 s24, 0
  s_mov_b32 s25, s20
  s_mov_b32 s26, 0
  s_mov_b32 s27, 24
  v_lshlrev_b32_e32 v20, 2, v0
  v_mov_b32_e32 v21, 1
.LK_001388:
  v_mov_b32_e32 v4, 0
  ds_store_b32 v20, v4
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s28, 0
.LK_0013a4:
  s_cmp_lt_u32 s28, s19
  s_cbranch_scc0 .LK_001440
  v_add_nc_u32_e32 v3, s28, v0
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_001428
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
  s_cbranch_execz .LK_001424
  v_lshrrev_b32_e32 v8, s27, v6
  v_and_b32_e32 v8, 0xff, v8
  v_lshlrev_b32_e32 v8, 2, v8
  ds_add_u32 v8, v21
.LK_001424:
  s_mov_b32 exec_lo, s30
.LK_001428:
  s_mov_b32 exec_lo, s29
  s_add_u32 s28, s28, 64
  s_add_u32 s28, s28, 64
  s_add_u32 s28, s28, 64
  s_add_u32 s28, s28, 64
  s_branch .LK_0013a4
.LK_001440:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_0014e0
  s_mov_b32 s31, 0
  s_mov_b32 s32, 0xff
.LK_001464:
  v_mov_b32_e32 v4, s32
  v_lshlrev_b32_e32 v4, 2, v4
  ds_load_b32 v5, v4
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s33, v5
  s_add_u32 s34, s31, s33
  s_cmp_ge_u32 s34, s25
  s_cbranch_scc1 .LK_001494
  s_mov_b32 s31, s34
  s_sub_u32 s32, s32, 1
  s_branch .LK_001464
.LK_001494:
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
.LK_0014e0:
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
  s_cbranch_scc1 .LK_00152c
  s_sub_u32 s27, s27, 8
  s_branch .LK_001388
.LK_00152c:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_001558
  v_mov_b32_e32 v4, 0x490
  v_mov_b32_e32 v5, 0
  ds_store_b32 v4, v5
  ds_store_b32 v4, v5 offset:4
  s_waitcnt lgkmcnt(0)
.LK_001558:
  s_mov_b32 exec_lo, s29
  s_barrier
  s_mov_b32 s28, 0
.LK_001568:
  s_cmp_lt_u32 s28, s19
  s_cbranch_scc0 .LK_0017d4
  v_add_nc_u32_e32 v3, s28, v0
  v_cmp_gt_u32_e32 vcc_lo, s19, v3
  s_mov_b32 s31, vcc_lo
  v_mov_b32_e32 v5, 0xff800000
  s_and_saveexec_b32 s29, s31
  s_cbranch_execz .LK_0015a0
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v5, v4, s[4:5]
  s_waitcnt vmcnt(0)
.LK_0015a0:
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
  s_cbranch_execz .LK_001614
  v_lshlrev_b32_e32 v4, 2, v2
  v_mov_b32_e32 v7, s34
  v_mov_b32_e32 v8, s35
  ds_store_b32 v4, v7 offset:1040
  ds_store_b32 v4, v8 offset:1072
  s_waitcnt lgkmcnt(0)
.LK_001614:
  s_mov_b32 exec_lo, s29
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .LK_0016e4
  v_mov_b32_e32 v4, 0x490
  ds_load_b32 v7, v4
  ds_load_b32 v8, v4 offset:4
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s36, v7
  v_readfirstlane_b32 s37, v8
  s_mov_b32 s38, 0
.LK_001654:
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
  s_cbranch_scc0 .LK_0016a4
  s_sub_u32 s41, s25, s37
  s_min_u32 s41, s40, s41
  s_branch .LK_0016a8
.LK_0016a4:
  s_mov_b32 s41, 0
.LK_0016a8:
  s_add_u32 s36, s36, s39
  s_add_u32 s36, s36, s41
  s_add_u32 s37, s37, s40
  s_add_u32 s38, s38, 1
  s_cmp_lt_u32 s38, 8
  s_cbranch_scc1 .LK_001654
  v_mov_b32_e32 v4, 0x490
  v_mov_b32_e32 v7, s36
  v_mov_b32_e32 v8, s37
  ds_store_b32 v4, v7
  ds_store_b32 v4, v8 offset:4
  s_waitcnt lgkmcnt(0)
.LK_0016e4:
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
  s_cbranch_scc1 .LK_0017b8
  v_mbcnt_lo_u32_b32 v7, s39, 0
  v_add_nc_u32_e32 v7, s36, v7
  s_and_saveexec_b32 s29, s39
  s_cbranch_execz .LK_0017b4
  v_mov_b32_e32 v4, v3
  s_bitcmp1_b32 s22, 1
  s_cbranch_scc0 .LK_001788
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
.LK_001788:
  s_bitcmp1_b32 s22, 0
  s_cbranch_scc0 .LK_0017a4
  v_mov_b32_e32 v8, 0xff800000
  v_cmp_eq_u32_e32 vcc_lo, v8, v5
  v_mov_b32_e32 v9, -1
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
.LK_0017a4:
  v_lshlrev_b32_e32 v8, 2, v7
  global_store_b32 v8, v4, s[16:17]
.LK_0017b4:
  s_mov_b32 exec_lo, s29
.LK_0017b8:
  s_barrier
  s_add_u32 s28, s28, 64
  s_add_u32 s28, s28, 64
  s_add_u32 s28, s28, 64
  s_add_u32 s28, s28, 64
  s_branch .LK_001568
.LK_0017d4:
  s_endpgm
