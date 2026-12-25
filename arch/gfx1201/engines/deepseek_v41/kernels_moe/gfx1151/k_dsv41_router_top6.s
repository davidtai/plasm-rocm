; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[12:19], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc0 .LK_000024
  s_mov_b32 s18, 0x3fc00000
.LK_000024:
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc0 .LK_000034
  s_mov_b32 s19, 0x180
.LK_000034:
  s_or_b32 s24, s10, s11
  v_lshlrev_b32_e32 v1, 2, v0
  s_mov_b32 s20, 0xbfb8aa3b
  s_mov_b32 s21, 0x3f317218
  s_mov_b32 s22, 0xff800000
  v_mov_b32_e32 v39, v0
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v16, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_0000e4
  global_load_b32 v28, v1, s[8:9]
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_000090
  global_load_b32 v29, v1, s[10:11]
.LK_000090:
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
.LK_0000e4:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v17, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_000178
  global_load_b32 v28, v1, s[8:9] offset:128
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_000124
  global_load_b32 v29, v1, s[10:11] offset:128
.LK_000124:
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
.LK_000178:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v18, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_00020c
  global_load_b32 v28, v1, s[8:9] offset:256
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_0001b8
  global_load_b32 v29, v1, s[10:11] offset:256
.LK_0001b8:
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
.LK_00020c:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v19, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_0002a0
  global_load_b32 v28, v1, s[8:9] offset:384
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_00024c
  global_load_b32 v29, v1, s[10:11] offset:384
.LK_00024c:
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
.LK_0002a0:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v8, 0
  v_mov_b32_e32 v20, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_000334
  global_load_b32 v28, v1, s[8:9] offset:512
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_0002e0
  global_load_b32 v29, v1, s[10:11] offset:512
.LK_0002e0:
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
.LK_000334:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v9, 0
  v_mov_b32_e32 v21, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_0003c8
  global_load_b32 v28, v1, s[8:9] offset:640
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_000374
  global_load_b32 v29, v1, s[10:11] offset:640
.LK_000374:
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
.LK_0003c8:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v22, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_00045c
  global_load_b32 v28, v1, s[8:9] offset:768
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_000408
  global_load_b32 v29, v1, s[10:11] offset:768
.LK_000408:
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
.LK_00045c:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v23, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_0004f0
  global_load_b32 v28, v1, s[8:9] offset:896
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_00049c
  global_load_b32 v29, v1, s[10:11] offset:896
.LK_00049c:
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
.LK_0004f0:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v12, 0
  v_mov_b32_e32 v24, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_000584
  global_load_b32 v28, v1, s[8:9] offset:1024
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_000530
  global_load_b32 v29, v1, s[10:11] offset:1024
.LK_000530:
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
.LK_000584:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v13, 0
  v_mov_b32_e32 v25, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_000618
  global_load_b32 v28, v1, s[8:9] offset:1152
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_0005c4
  global_load_b32 v29, v1, s[10:11] offset:1152
.LK_0005c4:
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
.LK_000618:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v26, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_0006ac
  global_load_b32 v28, v1, s[8:9] offset:1280
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_000658
  global_load_b32 v29, v1, s[10:11] offset:1280
.LK_000658:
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
.LK_0006ac:
  s_mov_b32 exec_lo, s23
  v_add_nc_u32_e32 v39, 32, v39
  v_cmp_gt_u32_e32 vcc_lo, s19, v39
  v_mov_b32_e32 v15, 0
  v_mov_b32_e32 v27, s22
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .LK_000740
  global_load_b32 v28, v1, s[8:9] offset:1408
  v_mov_b32_e32 v29, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_0006ec
  global_load_b32 v29, v1, s[10:11] offset:1408
.LK_0006ec:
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
.LK_000740:
  s_mov_b32 exec_lo, s23
  v_mov_b32_e32 v2, -1
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v38, s22
  s_mov_b32 s25, 0
  v_mov_b32_e32 v37, 0
.LK_000758:
  v_mov_b32_e32 v28, v16
  v_mov_b32_e32 v29, v0
  v_mov_b32_e32 v30, v4
  v_mov_b32_e32 v31, v0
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
  v_xor_b32_e32 v32, 16, v0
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
  v_xor_b32_e32 v32, 8, v0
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
  v_xor_b32_e32 v32, 4, v0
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
  v_xor_b32_e32 v32, 2, v0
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
  v_xor_b32_e32 v32, 1, v0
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
  v_mov_b32_e32 v31, v0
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
  v_cmp_eq_u32_e32 vcc_lo, s25, v0
  v_cndmask_b32_e32 v2, v2, v29, vcc_lo
  v_cndmask_b32_e32 v3, v3, v30, vcc_lo
  v_add_f32_e32 v37, v37, v30
  s_add_u32 s25, s25, 1
  s_cmp_lt_u32 s25, 6
  s_cbranch_scc1 .LK_000758
  v_add_f32_e32 v37, 0x1e3ce508, v37
  v_rcp_f32_e32 v36, v37
  v_mul_f32_e32 v35, v37, v36
  v_sub_f32_e32 v35, 2.0, v35
  v_mul_f32_e32 v36, v36, v35
  v_mul_f32_e32 v3, v3, v36
  v_mul_f32_e32 v3, s18, v3
  v_cmp_gt_u32_e32 vcc_lo, 6, v0
  s_and_saveexec_b32 s23, vcc_lo
  global_store_b32 v1, v2, s[4:5]
  global_store_b32 v1, v3, s[6:7]
  s_mov_b32 exec_lo, s23
  s_or_b32 s24, s12, s13
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .LK_000b2c
  v_cmp_gt_u32_e32 vcc_lo, 6, v0
  v_mov_b32_e32 v28, 1
  v_cndmask_b32_e32 v28, 0, v28, vcc_lo
  v_cndmask_b32_e32 v29, 0, v0, vcc_lo
  v_mov_b32_e32 v30, -1
  v_mov_b32_e32 v31, 0
  global_store_b32 v1, v2, s[12:13]
  global_store_b32 v1, v30, s[12:13] offset:128
  global_store_b32 v1, v28, s[14:15]
  global_store_b32 v1, v31, s[14:15] offset:128
  global_store_b32 v1, v29, s[16:17]
  global_store_b32 v1, v31, s[16:17] offset:128
.LK_000b2c:
  s_endpgm
