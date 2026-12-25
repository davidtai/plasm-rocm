; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151
.text
.p2align 8
plasm_kernel:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc0 .LK_000024
  s_mov_b32 s12, 1
.LK_000024:
  s_cmp_eq_u32 s13, 0
  s_cbranch_scc0 .LK_000030
  s_lshl_b32 s13, s11, 2
.LK_000030:
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_00003c
  s_mul_i32 s14, s10, s13
.LK_00003c:
  v_and_b32_e32 v1, 31, v0
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s16, v2
  s_lshl_b32 s17, s2, 2
  s_add_u32 s17, s17, s16
  s_lshr_b32 s18, s11, 7
  s_mul_i32 s19, s10, s18
  s_mul_i32 s20, s12, s19
  s_cmp_lt_u32 s17, s20
  s_cbranch_scc0 .LK_00037c
  s_mov_b32 s21, 0
  s_mov_b32 s22, s17
.LK_00006c:
  s_cmp_lt_u32 s22, s19
  s_cbranch_scc1 .LK_000080
  s_sub_u32 s22, s22, s19
  s_add_u32 s21, s21, 1
  s_branch .LK_00006c
.LK_000080:
  s_mov_b32 s23, 0
  s_mov_b32 s24, s22
.LK_000088:
  s_cmp_lt_u32 s24, s18
  s_cbranch_scc1 .LK_00009c
  s_sub_u32 s24, s24, s18
  s_add_u32 s23, s23, 1
  s_branch .LK_000088
.LK_00009c:
  s_mul_i32 s25, s21, s14
  s_mul_hi_u32 s26, s21, s14
  s_add_u32 s6, s6, s25
  s_addc_u32 s7, s7, s26
  s_mul_i32 s25, s23, s13
  s_mul_hi_u32 s26, s23, s13
  s_add_u32 s6, s6, s25
  s_addc_u32 s7, s7, s26
  s_lshl_b32 s25, s24, 9
  s_add_u32 s6, s6, s25
  s_addc_u32 s7, s7, 0
  s_lshl_b32 s27, s11, 1
  s_mul_i32 s25, s21, s27
  s_mul_hi_u32 s26, s21, s27
  s_add_u32 s8, s8, s25
  s_addc_u32 s9, s9, s26
  s_lshl_b32 s25, s24, 8
  s_add_u32 s8, s8, s25
  s_addc_u32 s9, s9, 0
  s_mov_b32 s27, 0x100
  s_mul_i32 s25, s17, s27
  s_mul_hi_u32 s26, s17, s27
  s_add_u32 s4, s4, s25
  s_addc_u32 s5, s5, s26
  v_lshlrev_b32_e32 v40, 4, v1
  v_lshlrev_b32_e32 v6, 3, v1
  v_xor_b32_e32 v42, 16, v1
  v_lshlrev_b32_e32 v42, 2, v42
  global_load_b128 v[24:27], v40, s[6:7]
  global_load_b64 v[28:29], v6, s[8:9]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v30, 16, v28
  v_lshrrev_b32_e32 v31, 16, v29
  v_cvt_f32_f16_e32 v28, v28.l
  v_cvt_f32_f16_e32 v30, v30.l
  v_cvt_f32_f16_e32 v29, v29.l
  v_cvt_f32_f16_e32 v31, v31.l
  v_mul_f32_e32 v24, v28, v24
  v_mul_f32_e32 v25, v30, v25
  v_mul_f32_e32 v26, v29, v26
  v_mul_f32_e32 v27, v31, v27
  v_add_f32_e32 v28, v24, v25
  v_sub_f32_e32 v29, v24, v25
  v_add_f32_e32 v30, v26, v27
  v_sub_f32_e32 v31, v26, v27
  v_add_f32_e32 v24, v28, v30
  v_add_f32_e32 v25, v29, v31
  v_sub_f32_e32 v26, v28, v30
  v_sub_f32_e32 v27, v29, v31
  v_mov_b32_dpp v28, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 1, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mov_b32_dpp v28, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 2, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mov_b32_dpp v28, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 4, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  v_mov_b32_dpp v28, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v29, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v30, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v31, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_and_b32_e32 v34, 8, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  ds_bpermute_b32 v28, v42, v24
  ds_bpermute_b32 v29, v42, v25
  ds_bpermute_b32 v30, v42, v26
  ds_bpermute_b32 v31, v42, v27
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32 v34, 16, v1
  v_cmp_ne_u32_e32 vcc_lo, 0, v34
  v_add_f32_e32 v32, v24, v28
  v_sub_f32_e32 v33, v28, v24
  v_cndmask_b32_e32 v24, v32, v33, vcc_lo
  v_add_f32_e32 v32, v25, v29
  v_sub_f32_e32 v33, v29, v25
  v_cndmask_b32_e32 v25, v32, v33, vcc_lo
  v_add_f32_e32 v32, v26, v30
  v_sub_f32_e32 v33, v30, v26
  v_cndmask_b32_e32 v26, v32, v33, vcc_lo
  v_add_f32_e32 v32, v27, v31
  v_sub_f32_e32 v33, v31, v27
  v_cndmask_b32_e32 v27, v32, v33, vcc_lo
  s_mov_b32 s28, 0x3db504f3
  v_mul_f32_e32 v24, s28, v24
  v_mul_f32_e32 v25, s28, v25
  v_mul_f32_e32 v26, s28, v26
  v_mul_f32_e32 v27, s28, v27
  v_mov_b32_e32 v31, 0x5040100
  v_cvt_f16_f32_e32 v28.l, v24
  v_cvt_f16_f32_e32 v30.l, v25
  v_perm_b32 v28, v30, v28, v31
  v_cvt_f16_f32_e32 v29.l, v26
  v_cvt_f16_f32_e32 v30.l, v27
  v_perm_b32 v29, v30, v29, v31
  global_store_b64 v6, v[28:29], s[4:5]
.LK_00037c:
  s_endpgm
