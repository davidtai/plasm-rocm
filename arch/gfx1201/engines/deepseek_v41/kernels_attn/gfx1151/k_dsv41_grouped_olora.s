; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s11, 0
  s_cbranch_scc1 .LK_00002c
  s_cmp_eq_u32 s11, 1
  s_cbranch_scc1 .LK_0000b0
  s_branch .LK_00010c
.LK_00002c:
  s_lshr_b32 s16, s2, 3
  s_and_b32 s17, s2, 7
  s_mov_b32 s18, 0x4000
  s_mul_i32 s44, s2, s18
  s_mul_hi_u32 s45, s2, s18
  s_add_u32 s20, s6, s44
  s_addc_u32 s21, s7, s45
  s_mul_i32 s19, s17, s10
  s_add_u32 s19, s19, s16
  s_mul_i32 s44, s19, s18
  s_mul_hi_u32 s45, s19, s18
  s_add_u32 s22, s4, s44
  s_addc_u32 s23, s5, s45
  v_lshlrev_b32_e32 v1, 4, v0
  s_mov_b32 s24, 0x1000
  s_mov_b32 s25, 4
.LK_000074:
  global_load_b128 v[4:7], v1, s[20:21]
  s_waitcnt vmcnt(0)
  global_store_b128 v1, v[4:7], s[22:23]
  s_add_u32 s20, s20, s24
  s_addc_u32 s21, s21, 0
  s_add_u32 s22, s22, s24
  s_addc_u32 s23, s23, 0
  s_sub_u32 s25, s25, 1
  s_cmp_eq_u32 s25, 0
  s_cbranch_scc0 .LK_000074
  s_endpgm
.LK_0000b0:
  s_lshr_b32 s16, s2, 3
  s_and_b32 s17, s2, 7
  s_mov_b32 s18, 0x1000
  s_mul_i32 s19, s17, s10
  s_add_u32 s19, s19, s16
  s_mul_i32 s44, s19, s18
  s_mul_hi_u32 s45, s19, s18
  s_add_u32 s20, s6, s44
  s_addc_u32 s21, s7, s45
  s_mul_i32 s44, s2, s18
  s_mul_hi_u32 s45, s2, s18
  s_add_u32 s22, s4, s44
  s_addc_u32 s23, s5, s45
  v_lshlrev_b32_e32 v1, 4, v0
  global_load_b128 v[4:7], v1, s[20:21]
  s_waitcnt vmcnt(0)
  global_store_b128 v1, v[4:7], s[22:23]
  s_endpgm
.LK_00010c:
  s_lshr_b32 s16, s15, 3
  s_sub_u32 s17, s16, 1
  s_and_b32 s18, s2, s17
  s_mov_b32 s19, 0
  s_mov_b32 s20, s2
.LK_000120:
  s_cmp_lt_u32 s20, s16
  s_cbranch_scc1 .LK_000134
  s_sub_u32 s20, s20, s16
  s_add_u32 s19, s19, 1
  s_branch .LK_000120
.LK_000134:
  s_mov_b32 s18, s20
  s_lshr_b32 s21, s19, 3
  s_and_b32 s22, s19, 7
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s23, v2
  s_lshl_b32 s24, s18, 3
  s_add_u32 s24, s24, s23
  s_lshl_b32 s25, s14, 2
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .LK_00016c
  s_mul_i32 s26, s22, s10
  s_add_u32 s26, s26, s21
  s_branch .LK_000170
.LK_00016c:
  s_mov_b32 s26, s19
.LK_000170:
  s_mul_i32 s44, s26, s25
  s_mul_hi_u32 s45, s26, s25
  s_add_u32 s28, s6, s44
  s_addc_u32 s29, s7, s45
  s_mul_i32 s26, s22, s15
  s_add_u32 s26, s26, s24
  s_mul_i32 s44, s26, s25
  s_mul_hi_u32 s45, s26, s25
  s_add_u32 s30, s8, s44
  s_addc_u32 s31, s9, s45
  v_lshlrev_b32_e32 v3, 4, v1
  v_mov_b32_e32 v12, 0
  s_lshr_b32 s32, s14, 7
  s_mov_b32 s33, 0x200
.LK_0001ac:
  global_load_b128 v[4:7], v3, s[28:29]
  global_load_b128 v[8:11], v3, s[30:31]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v12, v4, v8
  v_fmac_f32_e32 v12, v5, v9
  v_fmac_f32_e32 v12, v6, v10
  v_fmac_f32_e32 v12, v7, v11
  s_add_u32 s28, s28, s33
  s_addc_u32 s29, s29, 0
  s_add_u32 s30, s30, s33
  s_addc_u32 s31, s31, 0
  s_sub_u32 s32, s32, 1
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc0 .LK_0001ac
  v_add_f32_dpp v12, v12, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v13, 64
  ds_bpermute_b32 v13, v13, v12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v12, v12, v13
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s34, vcc_lo
  s_cbranch_execz .LK_000260
  s_mul_i32 s26, s19, s15
  s_add_u32 s26, s26, s24
  s_mov_b32 s35, 4
  s_mul_i32 s44, s26, s35
  s_mul_hi_u32 s45, s26, s35
  s_add_u32 s36, s4, s44
  s_addc_u32 s37, s5, s45
  v_mov_b32_e32 v3, 0
  global_store_b32 v3, v12, s[36:37]
.LK_000260:
  s_endpgm
