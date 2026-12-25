; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s15, s2, 8
  v_add_nc_u32_e32 v1, s15, v0
  s_lshr_b32 s15, s14, 2
  v_cmp_gt_u32_e32 vcc_lo, s15, v1
  s_and_saveexec_b32 s16, vcc_lo
  s_cbranch_execz .LK_000244
  s_load_b128 s[20:23], s[10:11], 0x0
  s_load_b128 s[24:27], s[12:13], 0x0
  s_load_b128 s[28:31], s[12:13], 0x10
  s_load_b128 s[32:35], s[12:13], 0x20
  s_load_b128 s[36:39], s[12:13], 0x30
  s_lshl_b32 s17, s14, 2
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128 v[4:7], v2, s[8:9]
  global_load_b128 v[8:11], v2, s[6:7]
  s_add_u32 s6, s6, s17
  s_addc_u32 s7, s7, 0
  global_load_b128 v[12:15], v2, s[6:7]
  s_add_u32 s6, s6, s17
  s_addc_u32 s7, s7, 0
  global_load_b128 v[16:19], v2, s[6:7]
  s_add_u32 s6, s6, s17
  s_addc_u32 s7, s7, 0
  global_load_b128 v[20:23], v2, s[6:7]
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v24, s20, v4
  v_mul_f32_e32 v25, s20, v5
  v_mul_f32_e32 v26, s20, v6
  v_mul_f32_e32 v27, s20, v7
  v_fmac_f32_e32 v24, s24, v8
  v_fmac_f32_e32 v25, s24, v9
  v_fmac_f32_e32 v26, s24, v10
  v_fmac_f32_e32 v27, s24, v11
  v_fmac_f32_e32 v24, s28, v12
  v_fmac_f32_e32 v25, s28, v13
  v_fmac_f32_e32 v26, s28, v14
  v_fmac_f32_e32 v27, s28, v15
  v_fmac_f32_e32 v24, s32, v16
  v_fmac_f32_e32 v25, s32, v17
  v_fmac_f32_e32 v26, s32, v18
  v_fmac_f32_e32 v27, s32, v19
  v_fmac_f32_e32 v24, s36, v20
  v_fmac_f32_e32 v25, s36, v21
  v_fmac_f32_e32 v26, s36, v22
  v_fmac_f32_e32 v27, s36, v23
  global_store_b128 v2, v[24:27], s[4:5]
  s_add_u32 s4, s4, s17
  s_addc_u32 s5, s5, 0
  v_mul_f32_e32 v24, s21, v4
  v_mul_f32_e32 v25, s21, v5
  v_mul_f32_e32 v26, s21, v6
  v_mul_f32_e32 v27, s21, v7
  v_fmac_f32_e32 v24, s25, v8
  v_fmac_f32_e32 v25, s25, v9
  v_fmac_f32_e32 v26, s25, v10
  v_fmac_f32_e32 v27, s25, v11
  v_fmac_f32_e32 v24, s29, v12
  v_fmac_f32_e32 v25, s29, v13
  v_fmac_f32_e32 v26, s29, v14
  v_fmac_f32_e32 v27, s29, v15
  v_fmac_f32_e32 v24, s33, v16
  v_fmac_f32_e32 v25, s33, v17
  v_fmac_f32_e32 v26, s33, v18
  v_fmac_f32_e32 v27, s33, v19
  v_fmac_f32_e32 v24, s37, v20
  v_fmac_f32_e32 v25, s37, v21
  v_fmac_f32_e32 v26, s37, v22
  v_fmac_f32_e32 v27, s37, v23
  global_store_b128 v2, v[24:27], s[4:5]
  s_add_u32 s4, s4, s17
  s_addc_u32 s5, s5, 0
  v_mul_f32_e32 v24, s22, v4
  v_mul_f32_e32 v25, s22, v5
  v_mul_f32_e32 v26, s22, v6
  v_mul_f32_e32 v27, s22, v7
  v_fmac_f32_e32 v24, s26, v8
  v_fmac_f32_e32 v25, s26, v9
  v_fmac_f32_e32 v26, s26, v10
  v_fmac_f32_e32 v27, s26, v11
  v_fmac_f32_e32 v24, s30, v12
  v_fmac_f32_e32 v25, s30, v13
  v_fmac_f32_e32 v26, s30, v14
  v_fmac_f32_e32 v27, s30, v15
  v_fmac_f32_e32 v24, s34, v16
  v_fmac_f32_e32 v25, s34, v17
  v_fmac_f32_e32 v26, s34, v18
  v_fmac_f32_e32 v27, s34, v19
  v_fmac_f32_e32 v24, s38, v20
  v_fmac_f32_e32 v25, s38, v21
  v_fmac_f32_e32 v26, s38, v22
  v_fmac_f32_e32 v27, s38, v23
  global_store_b128 v2, v[24:27], s[4:5]
  s_add_u32 s4, s4, s17
  s_addc_u32 s5, s5, 0
  v_mul_f32_e32 v24, s23, v4
  v_mul_f32_e32 v25, s23, v5
  v_mul_f32_e32 v26, s23, v6
  v_mul_f32_e32 v27, s23, v7
  v_fmac_f32_e32 v24, s27, v8
  v_fmac_f32_e32 v25, s27, v9
  v_fmac_f32_e32 v26, s27, v10
  v_fmac_f32_e32 v27, s27, v11
  v_fmac_f32_e32 v24, s31, v12
  v_fmac_f32_e32 v25, s31, v13
  v_fmac_f32_e32 v26, s31, v14
  v_fmac_f32_e32 v27, s31, v15
  v_fmac_f32_e32 v24, s35, v16
  v_fmac_f32_e32 v25, s35, v17
  v_fmac_f32_e32 v26, s35, v18
  v_fmac_f32_e32 v27, s35, v19
  v_fmac_f32_e32 v24, s39, v20
  v_fmac_f32_e32 v25, s39, v21
  v_fmac_f32_e32 v26, s39, v22
  v_fmac_f32_e32 v27, s39, v23
  global_store_b128 v2, v[24:27], s[4:5]
.LK_000244:
  s_endpgm
