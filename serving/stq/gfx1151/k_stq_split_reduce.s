; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s12, s2, 8
  v_add_nc_u32_e32 v1, s12, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s13, vcc_lo
  s_cbranch_execz .LK_0000a4
  v_lshlrev_b32_e32 v2, 2, v1
  s_and_b32 s14, s11, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_00004c
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  s_branch .LK_00005c
.LK_00004c:
  global_load_b128 v[4:7], v2, s[4:5]
  s_waitcnt vmcnt(0)
.LK_00005c:
  s_mov_b32 s15, 0
.LK_000060:
  s_cmp_lt_u32 s15, s9
  s_cbranch_scc0 .LK_000098
  global_load_b128 v[8:11], v2, s[6:7]
  s_add_u32 s6, s6, s10
  s_addc_u32 s7, s7, 0
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v5, v5, v9
  v_add_f32_e32 v6, v6, v10
  v_add_f32_e32 v7, v7, v11
  s_add_u32 s15, s15, 1
  s_branch .LK_000060
.LK_000098:
  global_store_b128 v2, v[4:7], s[4:5]
.LK_0000a4:
  s_endpgm
