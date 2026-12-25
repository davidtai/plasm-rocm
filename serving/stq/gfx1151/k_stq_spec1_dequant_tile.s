; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s18, 0
  s_mov_b32 s19, 0
  s_mov_b32 s20, 23
.LK_000024:
  s_lshl_b32 s19, s19, 1
  s_lshr_b32 s21, s2, s20
  s_and_b32 s21, s21, 1
  s_or_b32 s19, s19, s21
  s_cmp_ge_u32 s19, s9
  s_cbranch_scc0 .LK_000048
  s_sub_u32 s19, s19, s9
  s_lshl_b32 s21, 1, s20
  s_or_b32 s18, s18, s21
.LK_000048:
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .LK_000058
  s_sub_u32 s20, s20, 1
  s_branch .LK_000024
.LK_000058:
  s_cmp_eq_u32 s11, 0
  s_cbranch_scc0 .LK_00006c
  s_mul_i32 s22, s18, s9
  s_add_u32 s22, s22, s19
  s_branch .LK_000084
.LK_00006c:
  s_lshr_b32 s22, s19, 1
  s_mul_i32 s22, s22, s8
  s_add_u32 s22, s22, s18
  s_lshl_b32 s22, s22, 1
  s_and_b32 s21, s19, 1
  s_or_b32 s22, s22, s21
.LK_000084:
  s_lshl_b32 s23, s10, 1
  s_mul_i32 s24, s22, s23
  s_mul_hi_u32 s25, s22, s23
  s_add_u32 s6, s6, s24
  s_addc_u32 s7, s7, s25
  s_lshr_b32 s26, s10, 1
  s_sub_u32 s27, s26, 1
  v_min_u32_e32 v1, s27, v0
  v_lshlrev_b32_e32 v1, 2, v1
  global_load_b32 v2, v1, s[6:7]
  v_mov_b32_e32 v3, 0
  s_cmp_lt_u32 32, s26
  s_cbranch_scc0 .LK_0000d8
  v_add_nc_u32_e32 v1, 32, v0
  v_min_u32_e32 v1, s27, v1
  v_lshlrev_b32_e32 v1, 2, v1
  global_load_b32 v3, v1, s[6:7]
.LK_0000d8:
  v_mov_b32_e32 v4, s27
  v_add_nc_u32_e32 v5, 1, v0
  v_mul_lo_u32 v5, v5, s26
  v_sub_nc_u32_e32 v35, 0, v5
  v_and_b32_e32 v35, 31, v35
  v_add_nc_u32_e32 v6, -1, v5
  v_lshrrev_b32_e32 v6, 5, v6
  v_add_nc_u32_e32 v7, -1, v6
  v_cmp_eq_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v4, vcc_lo
  v_add_nc_u32_e32 v8, -1, v7
  v_cmp_eq_u32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v8, v8, v4, vcc_lo
  v_add_nc_u32_e32 v9, -1, v8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v9, v9, v4, vcc_lo
  s_lshr_b32 s32, s10, 4
  s_sub_u32 s32, s26, s32
  s_lshr_b32 s33, s10, 3
  s_sub_u32 s33, s26, s33
  s_mul_i32 s34, s10, 3
  s_lshr_b32 s34, s34, 4
  s_sub_u32 s34, s26, s34
  s_lshr_b32 s35, s10, 2
  s_sub_u32 s35, s26, s35
  s_mul_i32 s36, s10, 5
  s_lshr_b32 s36, s36, 4
  s_sub_u32 s36, s26, s36
  s_mul_i32 s37, s10, 3
  s_lshr_b32 s37, s37, 3
  s_sub_u32 s37, s26, s37
  s_mul_i32 s38, s10, 7
  s_lshr_b32 s38, s38, 4
  s_sub_u32 s38, s26, s38
  v_mov_b32_e32 v22, 0x5040100
  v_mov_b32_e32 v23, 0x7060302
  v_mov_b32_e32 v24, 0x6c006c00
  s_waitcnt vmcnt(0)
  s_cmp_lt_u32 32, s26
  s_cbranch_scc1 .LK_0001b8
  v_lshlrev_b32_e32 v6, 2, v6
  v_lshlrev_b32_e32 v7, 2, v7
  v_lshlrev_b32_e32 v8, 2, v8
  ds_bpermute_b32 v10, v6, v2
  ds_bpermute_b32 v11, v7, v2
  ds_bpermute_b32 v32, v8, v2
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v33, 0
  s_branch .LK_000248
.LK_0001b8:
  v_and_b32_e32 v36, 31, v6
  v_lshlrev_b32_e32 v36, 2, v36
  ds_bpermute_b32 v37, v36, v2
  ds_bpermute_b32 v38, v36, v3
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32_e32 vcc_lo, 32, v6
  v_cndmask_b32_e32 v10, v37, v38, vcc_lo
  v_and_b32_e32 v36, 31, v7
  v_lshlrev_b32_e32 v36, 2, v36
  ds_bpermute_b32 v37, v36, v2
  ds_bpermute_b32 v38, v36, v3
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32_e32 vcc_lo, 32, v7
  v_cndmask_b32_e32 v11, v37, v38, vcc_lo
  v_and_b32_e32 v36, 31, v8
  v_lshlrev_b32_e32 v36, 2, v36
  ds_bpermute_b32 v37, v36, v2
  ds_bpermute_b32 v38, v36, v3
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32_e32 vcc_lo, 32, v8
  v_cndmask_b32_e32 v32, v37, v38, vcc_lo
  v_and_b32_e32 v36, 31, v9
  v_lshlrev_b32_e32 v36, 2, v36
  ds_bpermute_b32 v37, v36, v2
  ds_bpermute_b32 v38, v36, v3
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32_e32 vcc_lo, 32, v9
  v_cndmask_b32_e32 v33, v37, v38, vcc_lo
.LK_000248:
  v_alignbit_b32 v12, v11, v10, v35.l
  v_alignbit_b32 v13, v32, v11, v35.l
  v_alignbit_b32 v14, v33, v32, v35.l
  s_cmp_lt_u32 s32, 32
  s_cbranch_scc0 .LK_000274
  v_alignbit_b32 v36, v13, v12, s32
  s_branch .LK_000280
.LK_000274:
  s_sub_u32 s31, s32, 32
  v_alignbit_b32 v36, v14, v13, s31
.LK_000280:
  s_cmp_lt_u32 s33, 32
  s_cbranch_scc0 .LK_000294
  v_alignbit_b32 v37, v13, v12, s33
  s_branch .LK_0002a0
.LK_000294:
  s_sub_u32 s31, s33, 32
  v_alignbit_b32 v37, v14, v13, s31
.LK_0002a0:
  v_and_b32_e32 v28, s14, v36
  v_and_b32_e32 v29, s14, v37
  v_mul_lo_u32 v28, v28, s12
  v_mul_lo_u32 v29, v29, s12
  v_and_b32_e32 v30, s13, v28
  v_and_b32_e32 v31, s13, v29
  v_perm_b32 v28, v31, v30, v22
  v_perm_b32 v29, v31, v30, v23
  v_pk_add_f16 v15, v28, v29
  v_pk_mul_f16 v15, v15, v24
  s_cmp_lt_u32 s34, 32
  s_cbranch_scc0 .LK_0002f4
  v_alignbit_b32 v36, v13, v12, s34
  s_branch .LK_000300
.LK_0002f4:
  s_sub_u32 s31, s34, 32
  v_alignbit_b32 v36, v14, v13, s31
.LK_000300:
  s_cmp_lt_u32 s35, 32
  s_cbranch_scc0 .LK_000314
  v_alignbit_b32 v37, v13, v12, s35
  s_branch .LK_000320
.LK_000314:
  s_sub_u32 s31, s35, 32
  v_alignbit_b32 v37, v14, v13, s31
.LK_000320:
  v_and_b32_e32 v28, s14, v36
  v_and_b32_e32 v29, s14, v37
  v_mul_lo_u32 v28, v28, s12
  v_mul_lo_u32 v29, v29, s12
  v_and_b32_e32 v30, s13, v28
  v_and_b32_e32 v31, s13, v29
  v_perm_b32 v28, v31, v30, v22
  v_perm_b32 v29, v31, v30, v23
  v_pk_add_f16 v16, v28, v29
  v_pk_mul_f16 v16, v16, v24
  s_cmp_lt_u32 s36, 32
  s_cbranch_scc0 .LK_000374
  v_alignbit_b32 v36, v13, v12, s36
  s_branch .LK_000380
.LK_000374:
  s_sub_u32 s31, s36, 32
  v_alignbit_b32 v36, v14, v13, s31
.LK_000380:
  s_cmp_lt_u32 s37, 32
  s_cbranch_scc0 .LK_000394
  v_alignbit_b32 v37, v13, v12, s37
  s_branch .LK_0003a0
.LK_000394:
  s_sub_u32 s31, s37, 32
  v_alignbit_b32 v37, v14, v13, s31
.LK_0003a0:
  v_and_b32_e32 v28, s14, v36
  v_and_b32_e32 v29, s14, v37
  v_mul_lo_u32 v28, v28, s12
  v_mul_lo_u32 v29, v29, s12
  v_and_b32_e32 v30, s13, v28
  v_and_b32_e32 v31, s13, v29
  v_perm_b32 v28, v31, v30, v22
  v_perm_b32 v29, v31, v30, v23
  v_pk_add_f16 v17, v28, v29
  v_pk_mul_f16 v17, v17, v24
  s_cmp_lt_u32 s38, 32
  s_cbranch_scc0 .LK_0003f4
  v_alignbit_b32 v36, v13, v12, s38
  s_branch .LK_000400
.LK_0003f4:
  s_sub_u32 s31, s38, 32
  v_alignbit_b32 v36, v14, v13, s31
.LK_000400:
  v_and_b32_e32 v28, s14, v36
  v_and_b32_e32 v29, s14, v12
  v_mul_lo_u32 v28, v28, s12
  v_mul_lo_u32 v29, v29, s12
  v_and_b32_e32 v30, s13, v28
  v_and_b32_e32 v31, s13, v29
  v_perm_b32 v28, v31, v30, v22
  v_perm_b32 v29, v31, v30, v23
  v_pk_add_f16 v18, v28, v29
  v_pk_mul_f16 v18, v18, v24
  s_lshl_b32 s20, s9, 5
  s_lshl_b32 s21, s18, 4
  s_mul_i32 s24, s21, s20
  s_mul_hi_u32 s25, s21, s20
  s_lshl_b32 s21, s19, 5
  s_add_u32 s24, s24, s21
  s_addc_u32 s25, s25, 0
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, s25
  v_and_b32_e32 v19, 3, v0
  v_lshlrev_b32_e32 v19, 1, v19
  v_mul_lo_u32 v19, v19, s20
  v_lshrrev_b32_e32 v20, 2, v0
  v_lshlrev_b32_e32 v20, 1, v20
  v_add_nc_u32_e32 v19, v19, v20
  s_lshl_b32 s21, s20, 3
  global_store_b16 v19, v15, s[4:5]
  v_lshrrev_b32_e32 v25, 16, v15
  v_add_nc_u32_e32 v26, s20, v19
  global_store_b16 v26, v25, s[4:5]
  v_add_nc_u32_e32 v27, s21, v19
  global_store_b16 v27, v16, s[4:5]
  v_lshrrev_b32_e32 v25, 16, v16
  v_add_nc_u32_e32 v26, s20, v27
  global_store_b16 v26, v25, s[4:5]
  v_add_nc_u32_e32 v19, 16, v19
  global_store_b16 v19, v17, s[4:5]
  v_lshrrev_b32_e32 v25, 16, v17
  v_add_nc_u32_e32 v26, s20, v19
  global_store_b16 v26, v25, s[4:5]
  v_add_nc_u32_e32 v27, s21, v19
  global_store_b16 v27, v18, s[4:5]
  v_lshrrev_b32_e32 v25, 16, v18
  v_add_nc_u32_e32 v26, s20, v27
  global_store_b16 v26, v25, s[4:5]
  s_endpgm
