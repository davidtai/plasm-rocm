; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s11, s2, 8
  v_add_nc_u32_e32 v1, s11, v0
  s_lshr_b32 s11, s10, 2
  v_cmp_gt_u32_e32 vcc_lo, s11, v1
  s_and_saveexec_b32 s12, vcc_lo
  s_cbranch_execz .LK_0001fc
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
.LK_0001fc:
  s_endpgm
