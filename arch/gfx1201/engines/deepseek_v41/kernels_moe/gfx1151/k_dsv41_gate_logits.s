; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b32 s12, s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s2, s10
  s_cbranch_scc0 .LK_00019c
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s13, v2
  s_and_b32 s12, s12, 1
  s_lshl_b32 s14, s11, 2
  s_lshl_b32 s15, s11, 1
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .LK_000044
  s_mov_b32 s15, s14
.LK_000044:
  s_mul_i32 s16, s2, s15
  s_mul_hi_u32 s17, s2, s15
  s_add_u32 s8, s8, s16
  s_addc_u32 s9, s9, s17
  v_mov_b32_e32 v4, 0
  v_lshlrev_b32_e32 v3, 4, v0
  v_lshlrev_b32_e32 v5, 3, v0
  s_mov_b32 s18, 0x800
  s_mov_b32 s19, 0x400
.LK_000070:
  v_cmp_gt_u32_e32 vcc_lo, s14, v3
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_0000ec
  global_load_b128 v[8:11], v3, s[6:7]
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc0 .LK_0000bc
  global_load_b64 v[12:13], v5, s[8:9]
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v15, 0xffff0000, v13
  v_lshlrev_b32_e32 v14, 16, v13
  v_and_b32_e32 v13, 0xffff0000, v12
  v_lshlrev_b32_e32 v12, 16, v12
  s_branch .LK_0000cc
.LK_0000bc:
  global_load_b128 v[12:15], v3, s[8:9]
  s_waitcnt vmcnt(0)
.LK_0000cc:
  v_fmac_f32_e32 v4, v8, v12
  v_fmac_f32_e32 v4, v9, v13
  v_fmac_f32_e32 v4, v10, v14
  v_fmac_f32_e32 v4, v11, v15
  v_add_nc_u32_e32 v3, s18, v3
  v_add_nc_u32_e32 v5, s19, v5
  s_mov_b32 exec_lo, s20
  s_branch .LK_000070
.LK_0000ec:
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
  s_lshl_b32 s16, s13, 2
  v_mov_b32_e32 v3, s16
  ds_store_b32 v3, v4
  s_mov_b32 exec_lo, s20
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s20, vcc_lo
  v_mov_b32_e32 v3, 0
  ds_load_b32 v8, v3
  ds_load_b32 v9, v3 offset:4
  ds_load_b32 v10, v3 offset:8
  ds_load_b32 v11, v3 offset:12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v8, v8, v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v8, v8, v10
  s_lshl_b32 s16, s2, 2
  v_mov_b32_e32 v3, s16
  global_store_b32 v3, v8, s[4:5]
.LK_00019c:
  s_endpgm
