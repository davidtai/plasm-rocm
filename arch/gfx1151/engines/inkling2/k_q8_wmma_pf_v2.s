// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/inkling2/k_q8_wmma_pf_v2.s
// RDNA3.5 (gfx1151) BM=64 x BN=128 8-wave VOPD Q8_0 x Q8_1 prefill WMMA GEMM.
//
// 2M x 4N wave grid (block_x=256): my = wave_id >> 2 (32 tokens in two 16-tok
// slabs), nx = wave_id & 3 (32 rows in two 16-row tiles). Cooperative X_q8_1
// staging loads 64 tokens x 4 Q8 blocks (128 K elements) into 9,216 B LDS.
// d_x is stored even/odd interleaved to match gfx1151 WMMA output rows.
//
// Kernarg (48B):
//   +0x00: u64 y_f32    (float[B, y_stride/4])
//   +0x08: u64 W_q8_0   (M rows of (K/32)*34 bytes)
//   +0x10: u64 x_q8_1   (Q8_1[B, x_stride/40])
//   +0x18: u32 M        (output rows)
//   +0x1C: u32 K        (multiple of 32)
//   +0x20: u32 B        (tokens, 1..512+)
//   +0x24: u32 y_stride (bytes between output rows)
//   +0x28: u32 x_stride (bytes between input rows)
//   +0x2C: u32 flags    (reserved, 0)
//
// Launch: block_x=256, grid_x=ceil(M/128)*ceil(B/64)*256, lds_bytes=9216
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_q8_wmma_pf_v2
.p2align 8
.type k_q8_wmma_pf_v2,@function

.macro VOPD_Q8_ACC4 c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3, a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3, dx0, dx1, dx2, dx3, wds
    v_cvt_f32_i32_e32 \c0_0, \c0_0
    v_cvt_f32_i32_e32 \c0_1, \c0_1
    v_cvt_f32_i32_e32 \c0_2, \c0_2
    v_cvt_f32_i32_e32 \c0_3, \c0_3
    v_cvt_f32_i32_e32 \c1_0, \c1_0
    v_cvt_f32_i32_e32 \c1_1, \c1_1
    v_cvt_f32_i32_e32 \c1_2, \c1_2
    v_cvt_f32_i32_e32 \c1_3, \c1_3

    .if \wds >= 0
        s_waitcnt lgkmcnt(\wds)
    .endif

    v_dual_mul_f32 \c0_0, \dx0, \c0_0 :: v_dual_mul_f32 \c0_1, \dx1, \c0_1
    v_dual_mul_f32 \c0_2, \dx2, \c0_2 :: v_dual_mul_f32 \c0_3, \dx3, \c0_3
    v_dual_mul_f32 \c1_0, \dx0, \c1_0 :: v_dual_mul_f32 \c1_1, \dx1, \c1_1
    v_dual_mul_f32 \c1_2, \dx2, \c1_2 :: v_dual_mul_f32 \c1_3, \dx3, \c1_3

    v_dual_fmac_f32 \a0_0, v42, \c0_0 :: v_dual_fmac_f32 \a1_1, v43, \c1_1
    v_dual_fmac_f32 \a1_0, v43, \c1_0 :: v_dual_fmac_f32 \a0_1, v42, \c0_1
    v_dual_fmac_f32 \a0_2, v42, \c0_2 :: v_dual_fmac_f32 \a1_3, v43, \c1_3
    v_dual_fmac_f32 \a1_2, v43, \c1_2 :: v_dual_fmac_f32 \a0_3, v42, \c0_3
.endm

// One 32-element Q8_0 x Q8_1 block b (0..3) across 2M x 2N = 32x32.
.macro WMMA_Q8_BLK_V2 b
    .if \b > 0
        s_cmp_lt_u32 \b, s23
        s_cbranch_scc0 .Lblk_done_\@
    .endif

    // Zero W_n0 (v42, v[44:51]) and W_n1 (v43, v[52:59]) before guarded loads
    v_mov_b32_e32 v42, 0
    v_mov_b32_e32 v43, 0
    .irp wr, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59
        v_mov_b32_e32 v\wr, 0
    .endr

    s_and_saveexec_b32 s27, s29
    global_load_u16  v42,      v5, s[6:7]   offset:(\b * 34)
    global_load_b128 v[44:47], v6, s[6:7]   offset:(\b * 34)
    global_load_b128 v[48:51], v6, s[6:7]   offset:(\b * 34 + 16)
    s_mov_b32 exec_lo, s27

    s_cmp_eq_u32 s34, 0
    s_cbranch_scc1 .Lskip_w1_\@
    s_and_saveexec_b32 s27, s34
    global_load_u16  v43,      v5, s[30:31] offset:(\b * 34)
    global_load_b128 v[52:55], v6, s[30:31] offset:(\b * 34)
    global_load_b128 v[56:59], v6, s[30:31] offset:(\b * 34 + 16)
    s_mov_b32 exec_lo, s27
.Lskip_w1_\@:

    // Load A_m0 (v[60:67]) and A_m1 (v[68:75]) from LDS
    ds_load_b128 v[60:63], v3 offset:(\b * 512 + 0)
    ds_load_b128 v[64:67], v3 offset:(\b * 512 + 256)
    ds_load_b128 v[68:71], v3 offset:(2048 + \b * 512 + 0)
    ds_load_b128 v[72:75], v3 offset:(2048 + \b * 512 + 256)

    s_waitcnt vmcnt(0)
    v_cvt_f32_f16_e32 v42, v42
    v_cvt_f32_f16_e32 v43, v43
    s_waitcnt lgkmcnt(2)

    // 4 m0 WMMAs (n0 and n1, k=0..15 and k=16..31)
    v_wmma_i32_16x16x16_iu8 v[76:83], v[60:63], v[44:47], 0        neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[84:91], v[60:63], v[52:55], 0        neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[76:83], v[64:67], v[48:51], v[76:83] neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[84:91], v[64:67], v[56:59], v[84:91] neg_lo:[1,1,0]

    // Reuse v[60:67] for m0 d_x[0..7]
    ds_load_b128 v[60:63], v4 offset:(\b * 64 + 0)
    ds_load_b128 v[64:67], v4 offset:(\b * 64 + 16)

    s_cmp_lt_u32 16, s15
    s_cbranch_scc0 .Lm0_only_\@

    s_waitcnt lgkmcnt(2)

    // 4 m1 WMMAs
    v_wmma_i32_16x16x16_iu8 v[92:99],   v[68:71], v[44:47], 0          neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[100:107], v[68:71], v[52:55], 0          neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[92:99],   v[72:75], v[48:51], v[92:99]   neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[100:107], v[72:75], v[56:59], v[100:107] neg_lo:[1,1,0]

    // Reuse v[68:75] for m1 d_x[0..7]
    ds_load_b128 v[68:71], v4 offset:(256 + \b * 64 + 0)
    ds_load_b128 v[72:75], v4 offset:(256 + \b * 64 + 16)

    VOPD_Q8_ACC4 v76, v77, v78, v79, v84, v85, v86, v87, v8,  v9,  v10, v11, v16, v17, v18, v19, v60, v61, v62, v63, 2
    VOPD_Q8_ACC4 v80, v81, v82, v83, v88, v89, v90, v91, v12, v13, v14, v15, v20, v21, v22, v23, v64, v65, v66, v67, -1
    VOPD_Q8_ACC4 v92, v93, v94, v95, v100, v101, v102, v103, v24, v25, v26, v27, v32, v33, v34, v35, v68, v69, v70, v71, 0
    VOPD_Q8_ACC4 v96, v97, v98, v99, v104, v105, v106, v107, v28, v29, v30, v31, v36, v37, v38, v39, v72, v73, v74, v75, -1
    s_branch .Lblk_done_\@

.Lm0_only_\@:
    VOPD_Q8_ACC4 v76, v77, v78, v79, v84, v85, v86, v87, v8,  v9,  v10, v11, v16, v17, v18, v19, v60, v61, v62, v63, 0
    VOPD_Q8_ACC4 v80, v81, v82, v83, v88, v89, v90, v91, v12, v13, v14, v15, v20, v21, v22, v23, v64, v65, v66, v67, -1
.Lblk_done_\@:
.endm

.macro STORE_Y_PAIR_G reg0, reg1, do_step
    v_cmp_gt_u32_e32 vcc_lo, s15, v56
    s_mov_b32 s28, vcc_lo
    s_and_b32 s26, s28, s29
    s_and_saveexec_b32 s27, s26
    global_store_b32 v7, \reg0, s[4:5]
    s_mov_b32 exec_lo, s27

    s_and_b32 s26, s28, s34
    s_cmp_eq_u32 s26, 0
    s_cbranch_scc1 .Lskip_n1_\@
    s_and_saveexec_b32 s27, s26
    global_store_b32 v7, \reg1, s[32:33]
    s_mov_b32 exec_lo, s27
.Lskip_n1_\@:
    .if \do_step != 0
        v_add_nc_u32_e32 v56, 2, v56
        v_add_nc_u32_e32 v7, s36, v7
    .endif
.endm

k_q8_wmma_pf_v2:
    s_load_b256 s[4:11], s[0:1], 0x0        // y, W, x, M, K
    s_load_b128 s[12:15], s[0:1], 0x20      // B, y_stride, x_stride, flags
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s12, 0
    s_cbranch_scc1 .Ldone

    // Decompose tgid (s2) -> (wg_m = s2, wg_b = s24) with n_btiles = ceil(B/64)
    s_add_u32  s28, s12, 63
    s_lshr_b32 s28, s28, 6

    s_cmp_eq_u32 s28, 8
    s_cbranch_scc1 .Ldiv_8
    s_cmp_eq_u32 s28, 4
    s_cbranch_scc1 .Ldiv_4
    s_cmp_eq_u32 s28, 2
    s_cbranch_scc1 .Ldiv_2
    s_cmp_eq_u32 s28, 1
    s_cbranch_scc1 .Ldiv_1
    s_cmp_eq_u32 s28, 6
    s_cbranch_scc1 .Ldiv_6
    s_cmp_eq_u32 s28, 3
    s_cbranch_scc1 .Ldiv_3

    s_mov_b32 s24, s2
    s_mov_b32 s2, 0
.Ldiv_lp:
    s_cmp_ge_u32 s24, s28
    s_cbranch_scc0 .Ldiv_done
    s_sub_u32 s24, s24, s28
    s_add_u32 s2, s2, 1
    s_branch .Ldiv_lp

.Ldiv_8:
    s_and_b32  s24, s2, 7
    s_lshr_b32 s2,  s2, 3
    s_branch .Ldiv_done
.Ldiv_4:
    s_and_b32  s24, s2, 3
    s_lshr_b32 s2,  s2, 2
    s_branch .Ldiv_done
.Ldiv_2:
    s_and_b32  s24, s2, 1
    s_lshr_b32 s2,  s2, 1
    s_branch .Ldiv_done
.Ldiv_1:
    s_mov_b32 s24, 0
    s_branch .Ldiv_done
.Ldiv_6:
    s_lshr_b32 s26, s2, 1
    s_mul_i32  s26, s26, 21846
    s_lshr_b32 s26, s26, 16
    s_mul_i32  s24, s26, 6
    s_sub_u32  s24, s2, s24
    s_mov_b32  s2, s26
    s_branch .Ldiv_done
.Ldiv_3:
    s_mul_i32  s26, s2, 21846
    s_lshr_b32 s26, s26, 16
    s_mul_i32  s24, s26, 3
    s_sub_u32  s24, s2, s24
    s_mov_b32  s2, s26

.Ldiv_done:
    // wg_tok_base = wg_b * 64 -> s24; wg_n_tok = min(64, B - wg_tok_base) -> s35
    s_lshl_b32 s24, s24, 6
    s_sub_u32  s35, s12, s24
    s_cmp_lt_u32 s35, 64
    s_cbranch_scc1 .Lwg_ntok_ok
    s_mov_b32 s35, 64
.Lwg_ntok_ok:

    // 2M x 4N wave geometry: my = wave_id >> 2 (s25), nx = wave_id & 3 (s21)
    v_lshrrev_b32_e32 v55, 5, v0
    v_readfirstlane_b32 s21, v55
    s_lshr_b32 s25, s21, 2
    s_and_b32  s21, s21, 3

    // wave_n_tok = clamp(wg_n_tok - my*32, 0, 32) -> s15
    s_lshl_b32 s28, s25, 5
    s_cmp_lt_u32 s28, s35
    s_cbranch_scc1 .Lwave_has_tok
    s_mov_b32 s15, 0
    s_branch .Lwave_ntok_ok
.Lwave_has_tok:
    s_sub_u32 s15, s35, s28
    s_cmp_lt_u32 s15, 32
    s_cbranch_scc1 .Lwave_ntok_ok
    s_mov_b32 s15, 32
.Lwave_ntok_ok:

    // row_base = wg_m * 128 + nx * 32 -> s22
    s_lshl_b32 s22, s2, 7
    s_lshl_b32 s28, s21, 5
    s_add_u32  s22, s22, s28

    // n_blks = K >> 5 -> s17; w_row_stride = n_blks * 34 -> s16
    s_lshr_b32 s17, s11, 5
    s_mul_i32  s16, s17, 34
    s_mov_b32  s19, 136                     // 4 * 34
    s_mov_b32  s20, 160                     // 4 * 40

    // W0_ptr (s[6:7]) += row_base * w_row_stride; W1_ptr (s[30:31]) = W0 + 16 * w_row_stride
    s_mul_i32    s26, s22, s16
    s_mul_hi_u32 s28, s22, s16
    s_add_u32    s6,  s6,  s26
    s_addc_u32   s7,  s7,  s28
    s_lshl_b32   s26, s16, 4
    s_lshr_b32   s28, s16, 28
    s_add_u32    s30, s6,  s26
    s_addc_u32   s31, s7,  s28

    // X_ptr (s[8:9]) += wg_tok_base * x_stride
    s_mul_i32    s26, s24, s14
    s_mul_hi_u32 s28, s24, s14
    s_add_u32    s8,  s8,  s26
    s_addc_u32   s9,  s9,  s28

    // Y0_ptr (s[4:5]) += (wg_tok_base + my*32) * y_stride + row_base * 4; Y1_ptr = Y0 + 64
    s_lshl_b32   s26, s25, 5
    s_add_u32    s26, s24, s26
    s_mul_hi_u32 s28, s26, s13
    s_mul_i32    s26, s26, s13
    s_add_u32    s4,  s4,  s26
    s_addc_u32   s5,  s5,  s28
    s_lshl_b32   s26, s22, 2
    s_lshr_b32   s28, s22, 30
    s_add_u32    s4,  s4,  s26
    s_addc_u32   s5,  s5,  s28
    s_add_u32    s32, s4,  64
    s_addc_u32   s33, s5,  0

    // Per-lane addressing: col = lane & 15, half = lane >> 4
    v_and_b32_e32     v54, 31, v0
    v_and_b32_e32     v55, 15, v54
    v_lshrrev_b32_e32 v56, 4,  v54

    // Row-in-bounds masks for n0 (s29) and n1 (s34)
    v_add_nc_u32_e32 v54, s22, v55
    v_cmp_gt_u32_e32 vcc_lo, s10, v54
    s_mov_b32 s29, vcc_lo
    v_add_nc_u32_e32 v54, 16, v54
    v_cmp_gt_u32_e32 vcc_lo, s10, v54
    s_mov_b32 s34, vcc_lo
    s_or_b32 s26, s29, s34
    s_cmp_eq_u32 s26, 0
    s_cbranch_scc0 .Lwave_rows_ok
    s_mov_b32 s15, 0
.Lwave_rows_ok:

    // v3 = my*4096 + col*16 (LDS A read offset, replicated across half-waves)
    v_lshlrev_b32_e32 v3, 4, v55
    s_lshl_b32 s26, s25, 12
    v_add_nc_u32_e32  v3, s26, v3

    // v4 = 8192 + my*512 + half*32 (LDS d_x even/odd read offset)
    v_lshlrev_b32_e32 v4, 5, v56
    s_lshl_b32 s26, s25, 9
    s_add_u32  s26, s26, 8192
    v_add_nc_u32_e32  v4, s26, v4

    // v5 = col * w_row_stride (W d offset); v6 = v5 + 2 (W qs offset)
    v_mul_lo_u32     v5, v55, s16
    v_add_nc_u32_e32 v6, 2, v5

    // Cooperative BM=64 X load addressing: tok = tid >> 2 (v40), blk = tid & 3 (v41)
    v_lshrrev_b32_e32 v40, 2, v0
    v_and_b32_e32     v41, 3, v0

    // v7 = tok * x_stride + blk * 40
    v_mul_lo_u32     v7,  v40, s14
    v_mul_lo_u32     v54, v41, 40
    v_add_nc_u32_e32 v7,  v7,  v54

    // slab = tok >> 4 (v55), r = tok & 15 (v56)
    v_lshrrev_b32_e32 v55, 4, v40
    v_and_b32_e32     v56, 15, v40

    // v1 = slab*2048 + blk*512 + r*16 (LDS qs store offset)
    v_lshlrev_b32_e32 v1,  11, v55
    v_lshlrev_b32_e32 v52, 9,  v41
    v_add_nc_u32_e32  v1,  v1, v52
    v_lshlrev_b32_e32 v52, 4,  v56
    v_add_nc_u32_e32  v1,  v1, v52

    // v2 = 8192 + slab*256 + blk*64 + (r & 1)*32 + (r >> 1)*4 (even/odd d_x)
    v_lshlrev_b32_e32 v2,  8, v55
    v_lshlrev_b32_e32 v52, 6, v41
    v_add_nc_u32_e32  v2,  v2, v52
    v_and_b32_e32     v52, 1, v56
    v_lshlrev_b32_e32 v52, 5, v52
    v_add_nc_u32_e32  v2,  v2, v52
    v_lshrrev_b32_e32 v52, 1, v56
    v_lshlrev_b32_e32 v52, 2, v52
    v_add_nc_u32_e32  v2,  v2, v52
    v_add_nc_u32_e32  v2,  8192, v2

    // Zero all 32 FP32 accumulators v[8:39]
    .irp acc, 8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39
        v_mov_b32_e32 v\acc, 0
    .endr

    s_mov_b32 s18, 0
    s_cmp_lt_u32 s18, s17
    s_cbranch_scc0 .Lepilogue

.Lk_loop:
    // rem_blks = min(4, n_blks - blk_idx) -> s23
    s_sub_u32 s23, s17, s18
    s_cmp_lt_u32 s23, 4
    s_cbranch_scc1 .Lrem_ok
    s_mov_b32 s23, 4
.Lrem_ok:

    // Cooperative X_q8_1 load (guarded by tok < wg_n_tok and blk < rem_blks)
    v_mov_b32_e32 v42, 0
    .irp zr, 52, 53, 54, 55, 56, 57, 58, 59
        v_mov_b32_e32 v\zr, 0
    .endr
    v_cmp_gt_u32_e32 vcc_lo, s35, v40
    s_mov_b32 s26, vcc_lo
    v_cmp_gt_u32_e32 vcc_lo, s23, v41
    s_and_b32 s26, s26, vcc_lo
    s_and_saveexec_b32 s27, s26
    global_load_b32  v42,      v7, s[8:9] offset:0
    global_load_b128 v[52:55], v7, s[8:9] offset:8
    global_load_b128 v[56:59], v7, s[8:9] offset:24
    s_mov_b32 exec_lo, s27
    s_waitcnt vmcnt(0)

    ds_store_b128 v1, v[52:55] offset:0
    ds_store_b128 v1, v[56:59] offset:256
    ds_store_b32  v2, v42      offset:0
    s_waitcnt lgkmcnt(0)
    s_barrier

    s_cmp_eq_u32 s15, 0
    s_cbranch_scc1 .Lk_skip_wave

    WMMA_Q8_BLK_V2 0
    WMMA_Q8_BLK_V2 1
    WMMA_Q8_BLK_V2 2
    WMMA_Q8_BLK_V2 3

.Lk_skip_wave:
    s_barrier

    s_add_u32  s6,  s6,  s19
    s_addc_u32 s7,  s7,  0
    s_add_u32  s30, s30, s19
    s_addc_u32 s31, s31, 0
    s_add_u32  s8,  s8,  s20
    s_addc_u32 s9,  s9,  0
    s_add_u32  s18, s18, 4
    s_cmp_lt_u32 s18, s17
    s_cbranch_scc1 .Lk_loop

.Lepilogue:
    s_cmp_eq_u32 s15, 0
    s_cbranch_scc1 .Ldone

    v_and_b32_e32     v54, 31, v0
    v_and_b32_e32     v55, 15, v54          // col (0..15)
    v_lshrrev_b32_e32 v56, 4,  v54          // local_tok = half (0 or 1)

    s_lshl_b32 s36, s13, 1                  // 2 * y_stride
    v_mul_lo_u32     v7,  v56, s13
    v_lshlrev_b32_e32 v55, 2,  v55
    v_add_nc_u32_e32 v7,  v7,  v55

    // Slab 0 (tokens 0..15, interleaved by half + 2*r)
    STORE_Y_PAIR_G v8,  v16, 1
    STORE_Y_PAIR_G v9,  v17, 1
    STORE_Y_PAIR_G v10, v18, 1
    STORE_Y_PAIR_G v11, v19, 1
    STORE_Y_PAIR_G v12, v20, 1
    STORE_Y_PAIR_G v13, v21, 1
    STORE_Y_PAIR_G v14, v22, 1
    STORE_Y_PAIR_G v15, v23, 1

    // Slab 1 (tokens 16..31; v56 is now 16 + half and v7 is already advanced)
    s_cmp_lt_u32 16, s15
    s_cbranch_scc0 .Ldone
    STORE_Y_PAIR_G v24, v32, 1
    STORE_Y_PAIR_G v25, v33, 1
    STORE_Y_PAIR_G v26, v34, 1
    STORE_Y_PAIR_G v27, v35, 1
    STORE_Y_PAIR_G v28, v36, 1
    STORE_Y_PAIR_G v29, v37, 1
    STORE_Y_PAIR_G v30, v38, 1
    STORE_Y_PAIR_G v31, v39, 0

.Ldone:
    s_endpgm
.Lk_q8_wmma_pf_v2_end:
.size k_q8_wmma_pf_v2, .Lk_q8_wmma_pf_v2_end-k_q8_wmma_pf_v2

.rodata
.p2align 6
.amdhsa_kernel k_q8_wmma_pf_v2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 9216
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 108
    .amdhsa_next_free_sgpr 44
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
