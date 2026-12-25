; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b32 s12, s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s13, s2, 8
  v_add_nc_u32_e32 v1, s13, v0
  s_lshr_b32 s13, s10, 2
  v_cmp_gt_u32_e32 vcc_lo, s13, v1
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .LK_00012c
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128 v[4:7], v2, s[6:7]
  global_load_b128 v[8:11], v2, s[8:9]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s11, 1
  s_cbranch_scc1 .LK_000110
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .LK_000098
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
.LK_000098:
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
  s_branch .LK_00012c
.LK_000110:
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v5, v5, v9
  v_add_f32_e32 v6, v6, v10
  v_add_f32_e32 v7, v7, v11
  global_store_b128 v2, v[4:7], s[4:5]
.LK_00012c:
  s_endpgm
