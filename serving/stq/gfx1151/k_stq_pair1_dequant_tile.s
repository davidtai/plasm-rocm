; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b32 s16, s[0:1], 0x30
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s18, 0
  s_mov_b32 s19, 0
  s_mov_b32 s20, 23
.LK_00002c:
  s_lshl_b32 s19, s19, 1
  s_lshr_b32 s21, s2, s20
  s_and_b32 s21, s21, 1
  s_or_b32 s19, s19, s21
  s_cmp_ge_u32 s19, s9
  s_cbranch_scc0 .LK_000050
  s_sub_u32 s19, s19, s9
  s_lshl_b32 s21, 1, s20
  s_or_b32 s18, s18, s21
.LK_000050:
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .LK_000060
  s_sub_u32 s20, s20, 1
  s_branch .LK_00002c
.LK_000060:
  s_cmp_eq_u32 s11, 0
  s_cbranch_scc0 .LK_000074
  s_mul_i32 s22, s18, s9
  s_add_u32 s22, s22, s19
  s_branch .LK_00008c
.LK_000074:
  s_lshr_b32 s22, s19, 1
  s_mul_i32 s22, s22, s8
  s_add_u32 s22, s22, s18
  s_lshl_b32 s22, s22, 1
  s_and_b32 s21, s19, 1
  s_or_b32 s22, s22, s21
.LK_00008c:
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
  v_mov_b32_e32 v3, s27
  v_add_nc_u32_e32 v4, 1, v0
  v_mul_lo_u32 v4, v4, s26
  v_sub_nc_u32_e32 v5, 0, v4
  v_and_b32_e32 v5, 31, v5
  v_add_nc_u32_e32 v6, -1, v4
  v_lshrrev_b32_e32 v6, 5, v6
  v_add_nc_u32_e32 v7, -1, v6
  v_cmp_eq_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v3, vcc_lo
  v_add_nc_u32_e32 v8, -1, v7
  v_cmp_eq_u32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v8, v8, v3, vcc_lo
  v_lshlrev_b32_e32 v6, 2, v6
  v_lshlrev_b32_e32 v7, 2, v7
  v_lshlrev_b32_e32 v8, 2, v8
  s_lshr_b32 s28, s10, 3
  s_sub_u32 s28, s26, s28
  s_lshr_b32 s29, s10, 2
  s_sub_u32 s29, s26, s29
  s_mul_i32 s30, s10, 3
  s_lshr_b32 s30, s30, 3
  s_sub_u32 s30, s26, s30
  v_mov_b32_e32 v22, 0x5040100
  v_mov_b32_e32 v23, 0x7060302
  v_mov_b32_e32 v24, 0x6c006c00
  s_waitcnt vmcnt(0)
  ds_bpermute_b32 v9, v6, v2
  ds_bpermute_b32 v10, v7, v2
  ds_bpermute_b32 v11, v8, v2
  s_waitcnt lgkmcnt(0)
  v_alignbit_b32 v12, v10, v9, v5.l
  v_alignbit_b32 v13, v11, v10, v5.l
  v_alignbit_b32 v18, v13, v12, s28
  v_and_b32_e32 v28, s16, v18
  v_mul_lo_u32 v28, v28, s12
  v_alignbit_b32 v29, v28, v28, s13
  v_and_b32_e32 v30, s14, v28
  v_and_b32_e32 v31, s15, v29
  v_perm_b32 v28, v31, v30, v22
  v_perm_b32 v29, v31, v30, v23
  v_pk_add_f16 v14, v28, v29
  v_pk_mul_f16 v14, v14, v24
  v_alignbit_b32 v18, v13, v12, s29
  v_and_b32_e32 v28, s16, v18
  v_mul_lo_u32 v28, v28, s12
  v_alignbit_b32 v29, v28, v28, s13
  v_and_b32_e32 v30, s14, v28
  v_and_b32_e32 v31, s15, v29
  v_perm_b32 v28, v31, v30, v22
  v_perm_b32 v29, v31, v30, v23
  v_pk_add_f16 v15, v28, v29
  v_pk_mul_f16 v15, v15, v24
  v_lshrrev_b32_e32 v18, s30, v12
  v_and_b32_e32 v28, s16, v18
  v_mul_lo_u32 v28, v28, s12
  v_alignbit_b32 v29, v28, v28, s13
  v_and_b32_e32 v30, s14, v28
  v_and_b32_e32 v31, s15, v29
  v_perm_b32 v28, v31, v30, v22
  v_perm_b32 v29, v31, v30, v23
  v_pk_add_f16 v16, v28, v29
  v_pk_mul_f16 v16, v16, v24
  v_and_b32_e32 v28, s16, v12
  v_mul_lo_u32 v28, v28, s12
  v_alignbit_b32 v29, v28, v28, s13
  v_and_b32_e32 v30, s14, v28
  v_and_b32_e32 v31, s15, v29
  v_perm_b32 v28, v31, v30, v22
  v_perm_b32 v29, v31, v30, v23
  v_pk_add_f16 v17, v28, v29
  v_pk_mul_f16 v17, v17, v24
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
  global_store_b16 v19, v14, s[4:5]
  v_lshrrev_b32_e32 v25, 16, v14
  v_add_nc_u32_e32 v26, s20, v19
  global_store_b16 v26, v25, s[4:5]
  v_add_nc_u32_e32 v27, s21, v19
  global_store_b16 v27, v15, s[4:5]
  v_lshrrev_b32_e32 v25, 16, v15
  v_add_nc_u32_e32 v26, s20, v27
  global_store_b16 v26, v25, s[4:5]
  v_add_nc_u32_e32 v19, 16, v19
  global_store_b16 v19, v16, s[4:5]
  v_lshrrev_b32_e32 v25, 16, v16
  v_add_nc_u32_e32 v26, s20, v19
  global_store_b16 v26, v25, s[4:5]
  v_add_nc_u32_e32 v27, s21, v19
  global_store_b16 v27, v17, s[4:5]
  v_lshrrev_b32_e32 v25, 16, v17
  v_add_nc_u32_e32 v26, s20, v27
  global_store_b16 v26, v25, s[4:5]
  s_endpgm
