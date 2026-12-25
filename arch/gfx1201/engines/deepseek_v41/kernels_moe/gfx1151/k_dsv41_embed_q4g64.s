; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b64 s[16:17], s[0:1], 0x30
  s_waitcnt lgkmcnt(0)
  s_or_b32 s18, s14, s15
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_000038
  s_load_b32 s16, s[14:15], 0x0
  s_waitcnt lgkmcnt(0)
.LK_000038:
  s_lshl_b32 s18, s2, 6
  v_add_nc_u32_e32 v1, s18, v0
  s_or_b32 s19, s6, s7
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc1 .LK_000080
  s_cmp_eq_u32 s2, 0
  s_cbranch_scc0 .LK_000080
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s20, vcc_lo
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v4, 1.0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  global_store_b128 v2, v[4:7], s[6:7]
  s_mov_b32 exec_lo, s20
.LK_000080:
  s_lshr_b32 s19, s17, 3
  v_cmp_gt_u32_e32 vcc_lo, s19, v1
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_00021c
  s_lshr_b32 s21, s17, 1
  s_mul_i32 s22, s16, s21
  s_mul_hi_u32 s23, s16, s21
  s_add_u32 s8, s8, s22
  s_addc_u32 s9, s9, s23
  s_lshr_b32 s21, s17, 5
  s_mul_i32 s22, s16, s21
  s_mul_hi_u32 s23, s16, s21
  s_add_u32 s10, s10, s22
  s_addc_u32 s11, s11, s23
  s_add_u32 s12, s12, s22
  s_addc_u32 s13, s13, s23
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
  s_lshl_b32 s21, s17, 2
  v_lshlrev_b32_e32 v2, 5, v1
  global_store_b128 v2, v[8:11], s[4:5]
  global_store_b128 v2, v[12:15], s[4:5] offset:16
  s_add_u32 s4, s4, s21
  s_addc_u32 s5, s5, 0
  global_store_b128 v2, v[8:11], s[4:5]
  global_store_b128 v2, v[12:15], s[4:5] offset:16
  s_add_u32 s4, s4, s21
  s_addc_u32 s5, s5, 0
  global_store_b128 v2, v[8:11], s[4:5]
  global_store_b128 v2, v[12:15], s[4:5] offset:16
  s_add_u32 s4, s4, s21
  s_addc_u32 s5, s5, 0
  global_store_b128 v2, v[8:11], s[4:5]
  global_store_b128 v2, v[12:15], s[4:5] offset:16
.LK_00021c:
  s_endpgm
