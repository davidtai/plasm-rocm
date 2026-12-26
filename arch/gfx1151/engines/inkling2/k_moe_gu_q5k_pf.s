// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/inkling2/k_moe_gu_q5k_pf.s
// RDNA3.5 (gfx1151) Grouped-Expert Prefill MoE Gate+Up Q5_K x Q8_1 WMMA + SITU.
//
// Grid: 128 experts x 36 output blocks of 32 pairs (4608 WGs), block_x = 128.
// Waves 0..1 compute Gate rows 0..15 / 16..31; Waves 2..3 compute Up rows
// 0..15 / 16..31 in 64-token tiles (4 x 16-token slabs), 2 x 128-K stages per
// Q5_K super-block (9 super-blocks = K 2304).
//
// Kernarg (48B):
//   +0x00 u64 mid_q8  (Q8_1[B, 8, 36], slot_stride=1440 B)
//   +0x08 u64 W_q5k   (Q5_K[128, 2304, 2304], row=1584 B, exp=3649536 B)
//   +0x10 u64 x_q8    (Q8_1[B, 72], tok_stride=2880 B)
//   +0x18 u64 exp_cnt (U32[128])
//   +0x20 u64 exp_off (U32[129])
//   +0x28 u64 sorted  (U32[B * 8], packed = (tok << 3) | slot)
// Launch: block_x = 128, grid_x = 128 * 36 * 128, lds_bytes = 11008
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_moe_gu_q5k_pf
.p2align 8
.type k_moe_gu_q5k_pf,@function

// Unpack one 32-element block (hi_nib=0 for b0, hi_nib=1 for b1) from qs_h0/h1
// and qh (v[56:59], v[60:63]) into v[104:107] (h0) and v[108:111] (h1).
.macro Q5K_UNPACK_BLK32 qs_h0, qs_h1, qh_bit, hi_nib
    .irp j, 0, 1, 2, 3
        .if \hi_nib == 0
            v_and_b32_e32 v[104 + \j], s43, v[\qs_h0 + \j]
        .else
            v_lshrrev_b32_e32 v[104 + \j], 4, v[\qs_h0 + \j]
            v_and_b32_e32     v[104 + \j], s43, v[104 + \j]
        .endif
        .if \qh_bit > 0
            v_lshrrev_b32_e32 v124, \qh_bit, v[56 + \j]
            v_and_b32_e32     v124, s45, v124
        .else
            v_and_b32_e32     v124, s45, v[56 + \j]
        .endif
        v_lshlrev_b32_e32 v124, 4, v124
        v_or_b32_e32      v[104 + \j], v[104 + \j], v124

        .if \hi_nib == 0
            v_and_b32_e32 v[108 + \j], s43, v[\qs_h1 + \j]
        .else
            v_lshrrev_b32_e32 v[108 + \j], 4, v[\qs_h1 + \j]
            v_and_b32_e32     v[108 + \j], s43, v[108 + \j]
        .endif
        .if \qh_bit > 0
            v_lshrrev_b32_e32 v124, \qh_bit, v[60 + \j]
            v_and_b32_e32     v124, s45, v124
        .else
            v_and_b32_e32     v124, s45, v[60 + \j]
        .endif
        v_lshlrev_b32_e32 v124, 4, v124
        v_or_b32_e32      v[108 + \j], v[108 + \j], v124
    .endr
.endm

// Accumulate a_r += (sc * dx) * c_r - (m * sx) using VOPD dual-issue.
// Inputs: dx in v[64:71], sx in v[72:79], sc in v120/v121, m in v122/v123.
.macro VOPD_Q5K_ACC8 c_r, a_r
    v_dual_mul_f32  v64, v120, v64 :: v_dual_mul_f32  v65, v121, v65
    v_dual_mul_f32  v66, v120, v66 :: v_dual_mul_f32  v67, v121, v67
    v_dual_mul_f32  v68, v120, v68 :: v_dual_mul_f32  v69, v121, v69
    v_dual_mul_f32  v70, v120, v70 :: v_dual_mul_f32  v71, v121, v71
    v_dual_mul_f32  v72, v122, v72 :: v_dual_mul_f32  v73, v123, v73
    v_dual_mul_f32  v74, v122, v74 :: v_dual_mul_f32  v75, v123, v75
    v_dual_mul_f32  v76, v122, v76 :: v_dual_mul_f32  v77, v123, v77
    v_dual_mul_f32  v78, v122, v78 :: v_dual_mul_f32  v79, v123, v79
    v_dual_fmac_f32 v[\a_r + 0], v64, v[\c_r + 0] :: v_dual_fmac_f32 v[\a_r + 1], v65, v[\c_r + 1]
    v_dual_fmac_f32 v[\a_r + 2], v66, v[\c_r + 2] :: v_dual_fmac_f32 v[\a_r + 3], v67, v[\c_r + 3]
    v_dual_fmac_f32 v[\a_r + 4], v68, v[\c_r + 4] :: v_dual_fmac_f32 v[\a_r + 5], v69, v[\c_r + 5]
    v_dual_fmac_f32 v[\a_r + 6], v70, v[\c_r + 6] :: v_dual_fmac_f32 v[\a_r + 7], v71, v[\c_r + 7]
    v_dual_fmac_f32 v[\a_r + 0], -1.0, v72 :: v_dual_fmac_f32 v[\a_r + 1], -1.0, v73
    v_dual_fmac_f32 v[\a_r + 2], -1.0, v74 :: v_dual_fmac_f32 v[\a_r + 3], -1.0, v75
    v_dual_fmac_f32 v[\a_r + 4], -1.0, v76 :: v_dual_fmac_f32 v[\a_r + 5], -1.0, v77
    v_dual_fmac_f32 v[\a_r + 6], -1.0, v78 :: v_dual_fmac_f32 v[\a_r + 7], -1.0, v79
.endm

// Compute one 32-element Q5_K sub-block (W in v[104:111], sc in v120/121, -m in v122/123).
.macro WMMA_Q5K_BLK32 a_off, dx_off
    ds_load_b128 v[64:67], v1 offset:(\a_off + 0)
    s_cmp_lt_u32 16, s33
    s_cbranch_scc0 .Lm0_only_\@
    ds_load_b128 v[68:71], v1 offset:(\a_off + 2048)
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[80:87], v[64:67], v[104:107], 0 neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[88:95], v[68:71], v[104:107], 0 neg_lo:[1,1,0]

    ds_load_b128 v[64:67], v1 offset:(\a_off + 256)
    ds_load_b128 v[68:71], v1 offset:(\a_off + 256 + 2048)
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[80:87], v[64:67], v[108:111], v[80:87] neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[88:95], v[68:71], v[108:111], v[88:95] neg_lo:[1,1,0]

    ds_load_b128 v[64:67], v2 offset:(\dx_off + 0)
    ds_load_b128 v[68:71], v2 offset:(\dx_off + 16)
    ds_load_b128 v[72:75], v2 offset:(1024 + \dx_off + 0)
    ds_load_b128 v[76:79], v2 offset:(1024 + \dx_off + 16)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[80 + \rr], v[80 + \rr]
    .endr
    s_waitcnt lgkmcnt(0)
    VOPD_Q5K_ACC8 80, 8

    ds_load_b128 v[64:67], v2 offset:(\dx_off + 64)
    ds_load_b128 v[68:71], v2 offset:(\dx_off + 80)
    ds_load_b128 v[72:75], v2 offset:(1024 + \dx_off + 64)
    ds_load_b128 v[76:79], v2 offset:(1024 + \dx_off + 80)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[88 + \rr], v[88 + \rr]
    .endr
    s_waitcnt lgkmcnt(0)
    VOPD_Q5K_ACC8 88, 16

    s_cmp_lt_u32 32, s33
    s_cbranch_scc0 .Lblk_done_\@

    ds_load_b128 v[64:67], v1 offset:(\a_off + 4096)
    s_cmp_lt_u32 48, s33
    s_cbranch_scc0 .Lm2_only_\@
    ds_load_b128 v[68:71], v1 offset:(\a_off + 6144)
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[80:87], v[64:67], v[104:107], 0 neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[88:95], v[68:71], v[104:107], 0 neg_lo:[1,1,0]

    ds_load_b128 v[64:67], v1 offset:(\a_off + 256 + 4096)
    ds_load_b128 v[68:71], v1 offset:(\a_off + 256 + 6144)
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[80:87], v[64:67], v[108:111], v[80:87] neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[88:95], v[68:71], v[108:111], v[88:95] neg_lo:[1,1,0]

    ds_load_b128 v[64:67], v2 offset:(\dx_off + 128)
    ds_load_b128 v[68:71], v2 offset:(\dx_off + 144)
    ds_load_b128 v[72:75], v2 offset:(1024 + \dx_off + 128)
    ds_load_b128 v[76:79], v2 offset:(1024 + \dx_off + 144)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[80 + \rr], v[80 + \rr]
    .endr
    s_waitcnt lgkmcnt(0)
    VOPD_Q5K_ACC8 80, 24

    ds_load_b128 v[64:67], v2 offset:(\dx_off + 192)
    ds_load_b128 v[68:71], v2 offset:(\dx_off + 208)
    ds_load_b128 v[72:75], v2 offset:(1024 + \dx_off + 192)
    ds_load_b128 v[76:79], v2 offset:(1024 + \dx_off + 208)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[88 + \rr], v[88 + \rr]
    .endr
    s_waitcnt lgkmcnt(0)
    VOPD_Q5K_ACC8 88, 32
    s_branch .Lblk_done_\@

.Lm0_only_\@:
    ds_load_b128 v[68:71], v1 offset:(\a_off + 256)
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[80:87], v[64:67], v[104:107], 0        neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[80:87], v[68:71], v[108:111], v[80:87] neg_lo:[1,1,0]

    ds_load_b128 v[64:67], v2 offset:(\dx_off + 0)
    ds_load_b128 v[68:71], v2 offset:(\dx_off + 16)
    ds_load_b128 v[72:75], v2 offset:(1024 + \dx_off + 0)
    ds_load_b128 v[76:79], v2 offset:(1024 + \dx_off + 16)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[80 + \rr], v[80 + \rr]
    .endr
    s_waitcnt lgkmcnt(0)
    VOPD_Q5K_ACC8 80, 8
    s_branch .Lblk_done_\@

.Lm2_only_\@:
    ds_load_b128 v[68:71], v1 offset:(\a_off + 256 + 4096)
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[80:87], v[64:67], v[104:107], 0        neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[80:87], v[68:71], v[108:111], v[80:87] neg_lo:[1,1,0]

    ds_load_b128 v[64:67], v2 offset:(\dx_off + 128)
    ds_load_b128 v[68:71], v2 offset:(\dx_off + 144)
    ds_load_b128 v[72:75], v2 offset:(1024 + \dx_off + 128)
    ds_load_b128 v[76:79], v2 offset:(1024 + \dx_off + 144)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[80 + \rr], v[80 + \rr]
    .endr
    s_waitcnt lgkmcnt(0)
    VOPD_Q5K_ACC8 80, 24
.Lblk_done_\@:
.endm

// One 64-weight Q5_K group g_local (0..1) inside the 128-K stage.
.macro WMMA_Q5K_GRP_BM64 g_local, qs_h0, qs_h1
    // Block 2*g_local
    v_bfe_u32         v120, v51, (\g_local * 16), 8
    v_bfe_u32         v122, v52, (\g_local * 16), 8
    v_cvt_f32_u32_e32 v120, v120
    v_cvt_f32_u32_e32 v122, v122
    v_mul_f32_e32     v120, v49, v120
    v_mul_f32_e32     v122, v50, v122
    v_mov_b32_e32     v121, v120
    v_mov_b32_e32     v123, v122
    Q5K_UNPACK_BLK32  \qs_h0, \qs_h1, (2 * \g_local), 0
    WMMA_Q5K_BLK32    ((2 * \g_local) * 512), ((2 * \g_local) * 256)

    // Block 2*g_local + 1
    v_bfe_u32         v120, v51, (\g_local * 16 + 8), 8
    v_bfe_u32         v122, v52, (\g_local * 16 + 8), 8
    v_cvt_f32_u32_e32 v120, v120
    v_cvt_f32_u32_e32 v122, v122
    v_mul_f32_e32     v120, v49, v120
    v_mul_f32_e32     v122, v50, v122
    v_mov_b32_e32     v121, v120
    v_mov_b32_e32     v123, v122
    Q5K_UNPACK_BLK32  \qs_h0, \qs_h1, (2 * \g_local + 1), 1
    WMMA_Q5K_BLK32    ((2 * \g_local + 1) * 512), ((2 * \g_local + 1) * 256)
.endm

.macro LOAD_X_SLAB slab, v_dx, v_qx, dst_qx, dst_dxsx
    .if \slab > 0
        s_cmp_lt_u32 (\slab * 16), s33
        s_cbranch_scc0 .Lskip_ld_\@
    .endif
    v_mov_b32_e32 v[\dst_qx + 0], 0
    v_mov_b32_e32 v[\dst_qx + 1], 0
    v_mov_b32_e32 v[\dst_qx + 2], 0
    v_mov_b32_e32 v[\dst_qx + 3], 0
    v_mov_b32_e32 v[\dst_dxsx + 0], 0
    v_mov_b32_e32 v[\dst_dxsx + 1], 0
    .if \slab == 0
        v_cmp_gt_u32_e32 vcc_lo, s33, v40
    .else
        v_add_nc_u32_e32 v124, (\slab * 16), v40
        v_cmp_gt_u32_e32 vcc_lo, s33, v124
    .endif
    s_and_saveexec_b32 s40, vcc_lo
    global_load_b128 v[\dst_qx:\dst_qx+3], v\v_qx, s[26:27] offset:8
    v_cmp_eq_u32_e32 vcc_lo, 0, v7
    s_and_saveexec_b32 s41, vcc_lo
    global_load_b64 v[\dst_dxsx:\dst_dxsx+1], v\v_dx, s[26:27] offset:0
    s_mov_b32 exec_lo, s40
.Lskip_ld_\@:
.endm

.macro STORE_X_SLAB slab, src_qx, src_dxsx
    .if \slab > 0
        s_cmp_lt_u32 (\slab * 16), s33
        s_cbranch_scc0 .Lskip_st_\@
    .endif
    ds_store_b128 v5, v[\src_qx:\src_qx+3] offset:(\slab * 2048)
    v_cmp_eq_u32_e32 vcc_lo, 0, v7
    s_and_saveexec_b32 s40, vcc_lo
    ds_store_b32 v6, v[\src_dxsx + 0] offset:(\slab * 64)
    ds_store_b32 v6, v[\src_dxsx + 1] offset:(1024 + \slab * 64)
    s_mov_b32 exec_lo, s40
.Lskip_st_\@:
.endm

.macro STABLE_TANH dst_v, x_v, t0, t1
    v_and_b32_e32 \t0, s46, \x_v
    v_and_b32_e32 \t1, s47, \x_v
    v_mul_f32_e32 \t0, 0xC038AA3B, \t0
    v_exp_f32_e32 \t0, \t0
    v_sub_f32_e32 \dst_v, 1.0, \t0
    v_add_f32_e32 \t0, 1.0, \t0
    v_rcp_f32_e32 \t0, \t0
    v_mul_f32_e32 \dst_v, \dst_v, \t0
    v_or_b32_e32  \dst_v, \dst_v, \t1
.endm

// Quantize v57 (gid=v52) to Q8_1 at s[36:37], temps v[60:71], s[52:57].
.macro WAVE32_QUANT_Q8_1_Q5K
    v_and_b32_e32 v60, 31, v0
    v_lshrrev_b32_e32 v61, 5, v52
    v_readfirstlane_b32 s54, v61
    s_mul_i32 s54, s54, 40
    s_add_u32  s52, s36, s54
    s_addc_u32 s53, s37, 0

    s_mov_b32 s54, 0x7FFFFFFF
    v_and_b32_e32 v61, s54, v57
    v_max_f32_dpp v61, v61, v61 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v61, v61, v61 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v61, v61, v61 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v61, v61, v61 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_xor_b32_e32 v62, 16, v60
    v_lshlrev_b32_e32 v62, 2, v62
    ds_bpermute_b32 v63, v62, v61
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32 v61, v61, v63

    v_mul_f32_e32 v64, 0x3C010204, v61
    v_rcp_f32_e32 v62, v61
    v_mul_f32_e32 v62, 0x42FE0000, v62
    v_cmp_lt_f32_e32 vcc_lo, 0, v61
    v_cndmask_b32_e32 v62, 0, v62, vcc_lo

    v_mul_f32_e32 v63, v57, v62
    v_rndne_f32_e32 v63, v63
    v_cmp_eq_f32_e32 vcc_lo, v63, v63
    v_cndmask_b32_e32 v63, 0, v63, vcc_lo
    s_mov_b32 s54, 0x42FE0000
    s_mov_b32 s55, 0xC2FE0000
    v_min_f32_e32 v63, s54, v63
    v_max_f32_e32 v63, s55, v63
    v_cvt_i32_f32_e32 v65, v63

    v_mov_b32_e32 v66, v63
    v_add_f32_dpp v66, v66, v66 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v66, v66, v66 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v66, v66, v66 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v66, v66, v66 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_xor_b32_e32 v62, 16, v60
    v_lshlrev_b32_e32 v62, 2, v62
    ds_bpermute_b32 v67, v62, v66
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v66, v66, v67
    v_mul_f32_e32 v66, v64, v66

    s_mov_b32 s54, 0xFF
    v_and_b32_e32 v65, s54, v65
    v_lshlrev_b32_e32 v62, 4, v60
    v_add_nc_u32_e32 v63, 4, v62
    v_add_nc_u32_e32 v67, 8, v62
    v_add_nc_u32_e32 v61, 12, v62
    ds_bpermute_b32 v68, v62, v65
    ds_bpermute_b32 v69, v63, v65
    ds_bpermute_b32 v70, v67, v65
    ds_bpermute_b32 v71, v61, v65
    s_waitcnt lgkmcnt(0)

    v_lshlrev_b32_e32 v69, 8, v69
    v_or_b32_e32 v68, v68, v69
    v_lshlrev_b32_e32 v70, 16, v70
    v_or_b32_e32 v68, v68, v70
    v_lshlrev_b32_e32 v71, 24, v71
    v_or_b32_e32 v68, v68, v71

    v_lshlrev_b32_e32 v62, 2, v60
    v_cmp_gt_u32_e32 vcc_lo, 8, v60
    s_and_saveexec_b32 s56, vcc_lo
    global_store_b32 v62, v68, s[52:53] offset:8

    v_cmp_eq_u32_e32 vcc_lo, 0, v60
    s_and_saveexec_b32 s57, vcc_lo
    global_store_b32 v62, v64, s[52:53] offset:0
    global_store_b32 v62, v66, s[52:53] offset:4
    s_mov_b32 exec_lo, s56
.endm

.macro EPILOGUE_GU_SLAB slab, acc_base
    .if \slab > 0
        s_cmp_lt_u32 (\slab * 16), s33
        s_cbranch_scc0 .Lepi_done
    .endif
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v55, v[\acc_base + \rr] offset:(\rr * 256)
    .endr
    s_waitcnt lgkmcnt(0)
    s_barrier

    s_mov_b32 s34, 0
.Lq_loop_\@:
    s_lshl_b32 s38, s20, 2
    s_add_u32  s38, s38, s34
    s_add_u32  s35, s38, (\slab * 16)
    s_cmp_lt_u32 s35, s33
    s_cbranch_scc0 .Lq_done_\@

    s_lshl_b32 s40, s35, 2
    v_mov_b32_e32 v56, s40
    ds_load_b32   v56, v56 offset:0

    s_lshl_b32 s40, s38, 7
    v_lshlrev_b32_e32 v59, 2, v52
    v_add_nc_u32_e32  v59, s40, v59
    ds_load_b32 v57, v59 offset:256         // gate
    ds_load_b32 v58, v59 offset:2304        // up
    s_waitcnt lgkmcnt(0)

    v_readfirstlane_b32 s40, v56
    s_mov_b32    s41, 1440
    s_mul_i32    s50, s40, s41
    s_mul_hi_u32 s51, s40, s41
    s_mul_i32    s41, s17, 40
    s_add_u32    s50, s50, s41
    s_addc_u32   s51, s51, 0
    s_add_u32    s36, s4,  s50
    s_addc_u32   s37, s5,  s51

    // SITU(g, u)
    v_mul_f32_e32 v59, 0x3E800000, v57
    STABLE_TANH   v60, v59, v61, v62
    v_mul_f32_e32 v60, 4.0, v60

    v_mul_f32_e32 v61, 0xBFB8AA3B, v57
    v_exp_f32_e32 v61, v61
    v_add_f32_e32 v61, 1.0, v61
    v_rcp_f32_e32 v61, v61
    v_mul_f32_e32 v60, v60, v61

    v_mul_f32_e32 v59, 0x3D23D70A, v58
    STABLE_TANH   v61, v59, v62, v63
    v_mul_f32_e32 v61, 0x41C80000, v61
    v_mul_f32_e32 v57, v60, v61

    WAVE32_QUANT_Q8_1_Q5K

    s_add_u32 s34, s34, 1
    s_cmp_lt_u32 s34, 4
    s_cbranch_scc1 .Lq_loop_\@
.Lq_done_\@:
    s_barrier
.endm

k_moe_gu_q5k_pf:
    s_load_b256 s[4:11],  s[0:1], 0x0       // mid, W, x, cnt
    s_load_b128 s[12:15], s[0:1], 0x20      // off, sorted
    s_waitcnt lgkmcnt(0)

    // Divmod s2 by 36: s16 = e (0..127), s17 = out_blk (0..35)
    s_mul_hi_u32 s16, s2, 0xE38E38E4
    s_lshr_b32   s16, s16, 5
    s_mul_i32    s17, s16, 36
    s_sub_u32    s17, s2, s17

    s_lshl_b32 s18, s16, 2
    s_add_u32  s10, s10, s18
    s_addc_u32 s11, s11, 0
    s_add_u32  s12, s12, s18
    s_addc_u32 s13, s13, 0
    s_load_b32 s18, s[10:11], 0x0           // s18 = exp_cnt[e]
    s_load_b32 s19, s[12:13], 0x0           // s19 = exp_off[e]
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Ldone

    // Wave geometry: waves 0..1 = Gate (0..15 / 16..31), waves 2..3 = Up (0..15 / 16..31)
    v_lshrrev_b32_e32 v68, 5, v0
    v_readfirstlane_b32 s20, v68

    // W_wave_base = W_q5k + e*3649536 + (out_blk*32 + (wave_id&1)*16 + (wave_id>>1)*1152)*1584
    s_mov_b32    s40, 3649536
    s_mul_i32    s50, s16, s40
    s_mul_hi_u32 s51, s16, s40
    s_add_u32    s22, s6, s50
    s_addc_u32   s23, s7, s51

    s_lshl_b32 s40, s17, 5
    s_and_b32  s41, s20, 1
    s_lshl_b32 s41, s41, 4
    s_add_u32  s40, s40, s41
    s_lshr_b32 s41, s20, 1
    s_mul_i32  s41, s41, 1152
    s_add_u32  s40, s40, s41
    s_mul_i32  s50, s40, 1584
    s_add_u32  s22, s22, s50
    s_addc_u32 s23, s23, 0

    // Per-lane WMMA and weight offsets
    v_and_b32_e32     v68, 31, v0           // lane
    v_and_b32_e32     v69, 15, v68          // col (0..15)
    v_lshrrev_b32_e32 v70, 4,  v68          // half (0 or 1)

    // LDS_X at [256..8447] (4 x 2048 B), LDS_DX at [8448..9471], LDS_SX at [9472..10495]
    v_lshlrev_b32_e32 v1, 4, v69
    v_add_nc_u32_e32  v1, 256, v1

    v_lshlrev_b32_e32 v2, 5, v70
    v_add_nc_u32_e32  v2, 8448, v2

    // v3 = col * 1584
    s_mov_b32    s40, 1584
    v_mul_lo_u32 v3, v69, s40

    // Cooperative X load addressing: t_local = tid >> 3 (v40), s_sub = tid & 7
    v_lshrrev_b32_e32 v40, 3, v0
    v_and_b32_e32     v68, 7, v0
    v_lshrrev_b32_e32 v69, 1, v68           // q8_blk (0..3)
    v_and_b32_e32     v7,  1, v68           // q8_half (0 or 1)

    // v5 = 256 + s_sub * 256 + t_local * 16
    v_lshlrev_b32_e32 v5,  8, v68
    v_lshlrev_b32_e32 v70, 4, v40
    v_add_nc_u32_e32  v5,  v5, v70
    v_add_nc_u32_e32  v5,  256, v5

    // v6 = 8448 + q8_blk * 256 + (t_local & 1)*32 + (t_local >> 1)*4
    v_lshlrev_b32_e32 v6,  8, v69
    v_and_b32_e32     v70, 1, v40
    v_lshlrev_b32_e32 v70, 5, v70
    v_add_nc_u32_e32  v6,  v6, v70
    v_lshrrev_b32_e32 v70, 1, v40
    v_lshlrev_b32_e32 v70, 2, v70
    v_add_nc_u32_e32  v6,  v6, v70
    v_add_nc_u32_e32  v6,  8448, v6

    // Q5_K masks and constants
    s_mov_b32 s42, 0x3F3F3F3F
    s_mov_b32 s43, 0x0F0F0F0F
    s_mov_b32 s44, 0x30303030
    s_mov_b32 s45, 0x01010101
    s_mov_b32 s46, 0x7FFFFFFF
    s_mov_b32 s47, 0x80000000
    s_mov_b32 s48, 176
    s_mov_b32 s49, 160

    s_mov_b32 s32, 0                        // m0 = 0, 64, ... < cnt

.Ltile_loop:
    s_sub_u32 s33, s18, s32
    s_cmp_lt_u32 s33, 64
    s_cbranch_scc1 .Ltn_ok
    s_mov_b32 s33, 64
.Ltn_ok:

    // Threads 0..tile_n-1 load packed into LDS[0..255]
    v_cmp_gt_u32_e32 vcc_lo, s33, v0
    s_and_saveexec_b32 s40, vcc_lo
    s_cbranch_execz .Lskip_pk
    s_add_u32         s41, s19, s32
    v_add_nc_u32_e32  v68, s41, v0
    v_lshlrev_b32_e32 v68, 2, v68
    global_load_b32   v69, v68, s[14:15] offset:0
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v68, 2, v0
    ds_store_b32      v68, v69 offset:0
    s_waitcnt lgkmcnt(0)
.Lskip_pk:
    s_mov_b32 exec_lo, s40
    s_barrier

    // Per-thread x_q8 offsets for all 4 slabs -> v[41:48]
    v_lshlrev_b32_e32 v68, 2, v40
    ds_load_b32       v69, v68 offset:0
    ds_load_b32       v70, v68 offset:64
    ds_load_b32       v71, v68 offset:128
    ds_load_b32       v72, v68 offset:192
    s_waitcnt lgkmcnt(0)
    v_lshrrev_b32_e32 v69, 3, v69
    v_lshrrev_b32_e32 v70, 3, v70
    v_lshrrev_b32_e32 v71, 3, v71
    v_lshrrev_b32_e32 v72, 3, v72

    v_and_b32_e32     v73, 7, v0
    v_lshrrev_b32_e32 v73, 1, v73
    v_mul_lo_u32      v73, v73, 40
    v_lshlrev_b32_e32 v74, 4, v7

    s_mov_b32         s40, 2880
    v_mul_lo_u32      v41, v69, s40
    v_add_nc_u32_e32  v41, v41, v73
    v_add_nc_u32_e32  v42, v41, v74

    v_mul_lo_u32      v43, v70, s40
    v_add_nc_u32_e32  v43, v43, v73
    v_add_nc_u32_e32  v44, v43, v74

    v_mul_lo_u32      v45, v71, s40
    v_add_nc_u32_e32  v45, v45, v73
    v_add_nc_u32_e32  v46, v45, v74

    v_mul_lo_u32      v47, v72, s40
    v_add_nc_u32_e32  v47, v47, v73
    v_add_nc_u32_e32  v48, v47, v74

    .irp acc, 8,9,10,11,12,13,14,15, 16,17,18,19,20,21,22,23, 24,25,26,27,28,29,30,31, 32,33,34,35,36,37,38,39
        v_mov_b32_e32 v\acc, 0
    .endr

    s_mov_b32 s24, s22                      // W_cur
    s_mov_b32 s25, s23
    s_mov_b32 s26, s8                       // X_cur
    s_mov_b32 s27, s9
    s_mov_b32 s34, 0                        // sb = 0..8

.Lsb_loop:
    // Load Q5_K header and qh[0..31] once per super-block
    global_load_b128 v[64:67], v3, s[24:25] offset:0
    global_load_b128 v[56:59], v3, s[24:25] offset:16
    global_load_b128 v[60:63], v3, s[24:25] offset:32
    s_waitcnt vmcnt(2)

    v_cvt_f32_f16_e32 v49, v64              // d
    v_lshrrev_b32_e32 v68, 16, v64
    v_cvt_f32_f16_e32 v50, v68              // dmin

    v_and_b32_e32     v51, s42, v65         // sc[0..3]
    v_and_b32_e32     v52, s42, v66         // m[0..3]

    v_and_b32_e32     v53, s43, v67
    v_lshrrev_b32_e32 v68, 2,   v65
    v_and_b32_e32     v68, s44, v68
    v_or_b32_e32      v53, v53, v68         // sc[4..7]

    v_lshrrev_b32_e32 v54, 4,   v67
    v_and_b32_e32     v54, s43, v54
    v_lshrrev_b32_e32 v68, 2,   v66
    v_and_b32_e32     v68, s44, v68
    v_or_b32_e32      v54, v54, v68         // m[4..7]

    s_waitcnt vmcnt(0)

    s_add_u32  s28, s24, 48                 // W_qs = W_cur + 48
    s_addc_u32 s29, s25, 0
    s_mov_b32  s30, 0                       // stage = 0..1

.Lstage_loop:
    LOAD_X_SLAB 0, 41, 42, 64, 80
    LOAD_X_SLAB 1, 43, 44, 68, 82
    LOAD_X_SLAB 2, 45, 46, 72, 84
    LOAD_X_SLAB 3, 47, 48, 76, 86

    // Overlap qs loads for g_local=0 (v[112:119]) and g_local=1 (v[96:103]) with X LDS staging
    global_load_b128 v[112:115], v3, s[28:29] offset:0
    global_load_b128 v[116:119], v3, s[28:29] offset:16
    global_load_b128 v[96:99],   v3, s[28:29] offset:32
    global_load_b128 v[100:103], v3, s[28:29] offset:48

    s_waitcnt vmcnt(4)

    STORE_X_SLAB 0, 64, 80
    STORE_X_SLAB 1, 68, 82
    STORE_X_SLAB 2, 72, 84
    STORE_X_SLAB 3, 76, 86

    s_waitcnt lgkmcnt(0)
    s_barrier

    s_waitcnt vmcnt(2)
    WMMA_Q5K_GRP_BM64 0, 112, 116

    s_waitcnt vmcnt(0)
    WMMA_Q5K_GRP_BM64 1, 96, 100

    s_barrier

    s_add_u32  s26, s26, s49                // X_cur += 160
    s_addc_u32 s27, s27, 0

    s_cmp_eq_u32 s30, 0
    s_cbranch_scc0 .Lstage_done
    s_mov_b32  s30, 1
    s_add_u32  s28, s28, 64                 // W_qs += 64
    s_addc_u32 s29, s29, 0
    v_mov_b32_e32 v51, v53
    v_mov_b32_e32 v52, v54
    .irp qhr, 56, 57, 58, 59, 60, 61, 62, 63
        v_lshrrev_b32_e32 v\qhr, 4, v\qhr
    .endr
    s_branch .Lstage_loop

.Lstage_done:
    s_add_u32  s24, s24, s48                // W_cur += 176
    s_addc_u32 s25, s25, 0
    s_add_u32  s34, s34, 1
    s_cmp_lt_u32 s34, 9
    s_cbranch_scc1 .Lsb_loop

    // Epilogue: waves 0..1 write Gate to LDS[256..2303], waves 2..3 write Up to LDS[2304..4351]
    v_and_b32_e32     v52, 31, v0           // lane
    v_and_b32_e32     v53, 15, v52          // col
    v_lshrrev_b32_e32 v54, 4,  v52          // half (0 or 1)

    s_lshr_b32 s40, s20, 1
    s_mul_i32  s40, s40, 2048
    s_add_u32  s40, s40, 256
    s_and_b32  s41, s20, 1
    s_lshl_b32 s41, s41, 6
    s_add_u32  s40, s40, s41

    v_lshlrev_b32_e32 v55, 7, v54           // half * 128
    v_lshlrev_b32_e32 v53, 2, v53           // col * 4
    v_add_nc_u32_e32  v55, v55, v53
    v_add_nc_u32_e32  v55, s40, v55

    EPILOGUE_GU_SLAB 0, 8
    EPILOGUE_GU_SLAB 1, 16
    EPILOGUE_GU_SLAB 2, 24
    EPILOGUE_GU_SLAB 3, 32

.Lepi_done:
    s_add_u32 s32, s32, 64
    s_cmp_lt_u32 s32, s18
    s_cbranch_scc1 .Ltile_loop

.Ldone:
    s_endpgm
.Lk_moe_gu_q5k_pf_end:
.size k_moe_gu_q5k_pf, .Lk_moe_gu_q5k_pf_end-k_moe_gu_q5k_pf

.rodata
.p2align 6
.amdhsa_kernel k_moe_gu_q5k_pf
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 11008
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 128
    .amdhsa_next_free_sgpr 64
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
