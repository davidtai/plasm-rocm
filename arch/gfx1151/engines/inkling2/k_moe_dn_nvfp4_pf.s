// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/inkling2/k_moe_dn_nvfp4_pf.s
// RDNA3.5 (gfx1151) Grouped-Expert Prefill MoE Down NVFP4 x Q8_1 WMMA.
//
// Consumes LPT-ordered 64-token slab worklist at exp_cnt + 0x2000 emitted by
// k_moe_group_tokens, using a persistent stride loop (wid += 4608) to support
// arbitrary B (1..2048) with zero straggler tail and zero empty-WG work.
// 4 waves each own 16 output rows over K=1152 (9 chunks of 128 K).
//
// Kernarg (72B):
//   +0x00 u64 part_f32  (F32[B, 8, 2304], slot_stride=9216 B)
//   +0x08 u64 W_nvfp4   (NVFP4[128, 2304, 1152], row=648 B, exp=1492992 B)
//   +0x10 u64 scale_f32 (F32[128], or 0 for 1.0f)
//   +0x18 u64 mid_q8    (Q8_1[B, 8, 36], slot_stride=1440 B)
//   +0x20 u64 topk_w    (F32[B, 8])
//   +0x28 u64 exp_cnt   (U32[128]; worklist at +0x2000)
//   +0x30 u64 exp_off   (U32[129])
//   +0x38 u64 sorted    (U32[B * 8], packed = (tok << 3) | slot)
//   +0x40 u64 ue4m3_lut (F32[256])
// Launch: block_x = 128, grid_x = 128 * 36 * 128, lds_bytes = 11264
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_moe_dn_nvfp4_pf
.p2align 8
.type k_moe_dn_nvfp4_pf,@function

.macro NVFP4_UNPACK4 dst_v, src_v, hi
    .if \hi == 0
        v_and_b32_e32     v109, v44, \src_v
        v_and_b32_e32     v108, v45, \src_v
    .else
        v_lshrrev_b32_e32 v108, 4, \src_v
        v_and_b32_e32     v109, v44, v108
        v_and_b32_e32     v108, v45, v108
    .endif
    v_perm_b32 \dst_v, v41, v40, v109
    v_perm_b32 v127,   v43, v42, v109
    v_perm_b32 v108,   0,   v46, v108
    v_bfi_b32  \dst_v, v108, v127, \dst_v
.endm

.macro FOLD_PAIR32_ACC
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[78 + \rr], v[78 + \rr]
    .endr
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[88 + \rr], v[88 + \rr]
    .endr
    v_dual_mul_f32  v78, v109, v78 :: v_dual_mul_f32  v79, v108, v79
    v_dual_mul_f32  v80, v109, v80 :: v_dual_mul_f32  v81, v108, v81
    v_dual_mul_f32  v82, v109, v82 :: v_dual_mul_f32  v83, v108, v83
    v_dual_mul_f32  v84, v109, v84 :: v_dual_mul_f32  v85, v108, v85
    v_dual_fmac_f32 v78, v125, v88 :: v_dual_fmac_f32 v79, v126, v89
    v_dual_fmac_f32 v80, v125, v90 :: v_dual_fmac_f32 v81, v126, v91
    v_dual_fmac_f32 v82, v125, v92 :: v_dual_fmac_f32 v83, v126, v93
    v_dual_fmac_f32 v84, v125, v94 :: v_dual_fmac_f32 v85, v126, v95
.endm

.macro VOPD_ACC8_DX a_r
    v_dual_fmac_f32 v[\a_r + 0], v69, v78 :: v_dual_fmac_f32 v[\a_r + 1], v70, v79
    v_dual_fmac_f32 v[\a_r + 2], v71, v80 :: v_dual_fmac_f32 v[\a_r + 3], v72, v81
    v_dual_fmac_f32 v[\a_r + 4], v73, v82 :: v_dual_fmac_f32 v[\a_r + 5], v74, v83
    v_dual_fmac_f32 v[\a_r + 6], v75, v84 :: v_dual_fmac_f32 v[\a_r + 7], v76, v85
.endm

.macro WMMA_NVFP4_PAIR32_K128 q0_v, q1_v, q2_v, q3_v, a_off, dx_off, dw0_v, dw1_v
    ds_load_b128 v[68:71], v1 offset:(\a_off + 0)
    ds_load_b128 v[72:75], v1 offset:(\a_off + 256)
    NVFP4_UNPACK4 v64,  \q0_v, 0
    NVFP4_UNPACK4 v65,  \q1_v, 0
    NVFP4_UNPACK4 v66,  \q0_v, 1
    NVFP4_UNPACK4 v67,  \q1_v, 1
    NVFP4_UNPACK4 v100, \q2_v, 0
    NVFP4_UNPACK4 v101, \q3_v, 0
    NVFP4_UNPACK4 v102, \q2_v, 1
    NVFP4_UNPACK4 v103, \q3_v, 1
    s_waitcnt lgkmcnt(0)

    v_dual_mov_b32 v108, \dw0_v :: v_dual_mov_b32 v125, \dw1_v
    v_dual_mov_b32 v126, \dw1_v :: v_dual_mov_b32 v109, \dw0_v

    v_wmma_i32_16x16x16_iu8 v[78:85], v[68:71], v[64:67],   0 neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[88:95], v[72:75], v[100:103], 0 neg_lo:[1,1,0]
    ds_load_b128 v[69:72], v2 offset:(\dx_off + 0)
    ds_load_b128 v[73:76], v2 offset:(\dx_off + 16)

    s_cmp_lt_u32 16, s33
    s_cbranch_scc0 .Lm0_only_\@

    ds_load_b128 v[104:107], v1 offset:(\a_off + 2048)
    ds_load_b128 v[110:113], v1 offset:(\a_off + 2304)
    FOLD_PAIR32_ACC
    s_waitcnt lgkmcnt(2)
    VOPD_ACC8_DX 8

    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[78:85], v[104:107], v[64:67],   0 neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[88:95], v[110:113], v[100:103], 0 neg_lo:[1,1,0]
    ds_load_b128 v[69:72], v2 offset:(\dx_off + 64)
    ds_load_b128 v[73:76], v2 offset:(\dx_off + 80)

    s_cmp_lt_u32 32, s33
    s_cbranch_scc0 .Lm1_only_\@

    ds_load_b128 v[104:107], v1 offset:(\a_off + 4096)
    ds_load_b128 v[110:113], v1 offset:(\a_off + 4352)
    FOLD_PAIR32_ACC
    s_waitcnt lgkmcnt(2)
    VOPD_ACC8_DX 16

    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[78:85], v[104:107], v[64:67],   0 neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[88:95], v[110:113], v[100:103], 0 neg_lo:[1,1,0]
    ds_load_b128 v[69:72], v2 offset:(\dx_off + 128)
    ds_load_b128 v[73:76], v2 offset:(\dx_off + 144)

    s_cmp_lt_u32 48, s33
    s_cbranch_scc0 .Lm2_only_\@

    ds_load_b128 v[104:107], v1 offset:(\a_off + 6144)
    ds_load_b128 v[110:113], v1 offset:(\a_off + 6400)
    FOLD_PAIR32_ACC
    s_waitcnt lgkmcnt(2)
    VOPD_ACC8_DX 24

    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[78:85], v[104:107], v[64:67],   0 neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[88:95], v[110:113], v[100:103], 0 neg_lo:[1,1,0]
    ds_load_b128 v[69:72], v2 offset:(\dx_off + 192)
    ds_load_b128 v[73:76], v2 offset:(\dx_off + 208)
    FOLD_PAIR32_ACC
    s_waitcnt lgkmcnt(0)
    VOPD_ACC8_DX 32
    s_branch .Lsub_done_\@

.Lm0_only_\@:
    FOLD_PAIR32_ACC
    s_waitcnt lgkmcnt(0)
    VOPD_ACC8_DX 8
    s_branch .Lsub_done_\@

.Lm1_only_\@:
    FOLD_PAIR32_ACC
    s_waitcnt lgkmcnt(0)
    VOPD_ACC8_DX 16
    s_branch .Lsub_done_\@

.Lm2_only_\@:
    FOLD_PAIR32_ACC
    s_waitcnt lgkmcnt(0)
    VOPD_ACC8_DX 24
.Lsub_done_\@:
.endm

.macro LOAD_X_SLAB_FULL v_dx, v_qx, dst_qx, dst_dx
    global_load_b128 v[\dst_qx:\dst_qx+3], v\v_qx, s[30:31] offset:8
    v_cmp_eq_u32_e32 vcc_lo, 0, v7
    s_and_saveexec_b32 s41, vcc_lo
    global_load_b32 v\dst_dx, v\v_dx, s[30:31] offset:0
    s_mov_b32 exec_lo, s41
.endm

.macro LOAD_X_SLAB slab, v_dx, v_qx, dst_qx, dst_dx
    .if \slab > 0
        s_cmp_lt_u32 (\slab * 16), s33
        s_cbranch_scc0 .Lskip_ld_\@
    .endif
    v_mov_b32_e32 v[\dst_qx + 0], 0
    v_mov_b32_e32 v[\dst_qx + 1], 0
    v_mov_b32_e32 v[\dst_qx + 2], 0
    v_mov_b32_e32 v[\dst_qx + 3], 0
    v_mov_b32_e32 v\dst_dx, 0
    .if \slab == 0
        v_cmp_gt_u32_e32 vcc_lo, s33, v51
    .else
        v_add_nc_u32_e32 v92, (\slab * 16), v51
        v_cmp_gt_u32_e32 vcc_lo, s33, v92
    .endif
    s_and_saveexec_b32 s40, vcc_lo
    global_load_b128 v[\dst_qx:\dst_qx+3], v\v_qx, s[30:31] offset:8
    v_cmp_eq_u32_e32 vcc_lo, 0, v7
    s_and_saveexec_b32 s41, vcc_lo
    global_load_b32 v\dst_dx, v\v_dx, s[30:31] offset:0
    s_mov_b32 exec_lo, s40
.Lskip_ld_\@:
.endm

.macro STORE_X_SLAB slab, src_qx, src_dx
    .if \slab > 0
        s_cmp_lt_u32 (\slab * 16), s33
        s_cbranch_scc0 .Lskip_st_\@
    .endif
    ds_store_b128 v5, v[\src_qx:\src_qx+3] offset:(\slab * 2048)
    v_cmp_eq_u32_e32 vcc_lo, 0, v7
    s_and_saveexec_b32 s40, vcc_lo
    ds_store_b32 v6, v\src_dx offset:(\slab * 64)
    s_mov_b32 exec_lo, s40
.Lskip_st_\@:
.endm

.macro STORE_DN_SLAB slab, acc_base
    .if \slab > 0
        s_cmp_lt_u32 (\slab * 16), s33
        s_cbranch_scc0 .Lepi_done
    .endif
    ds_load_b128 v[68:71], v66 offset:(1024 + \slab * 64 + 0)
    ds_load_b128 v[72:75], v66 offset:(1024 + \slab * 64 + 16)
    ds_load_b128 v[76:79], v66 offset:(1280 + \slab * 64 + 0)
    ds_load_b128 v[80:83], v66 offset:(1280 + \slab * 64 + 16)
    s_waitcnt lgkmcnt(0)

    s_cmp_lt_u32 s33, ((\slab + 1) * 16)
    s_cbranch_scc1 .Ltail_\@

    // Full 16-token slab fast path
    v_dual_mul_f32 v84, v[\acc_base + 0], v76 :: v_dual_mul_f32 v85, v[\acc_base + 1], v77
    v_dual_mul_f32 v86, v[\acc_base + 2], v78 :: v_dual_mul_f32 v87, v[\acc_base + 3], v79
    v_dual_mul_f32 v88, v[\acc_base + 4], v80 :: v_dual_mul_f32 v89, v[\acc_base + 5], v81
    v_dual_mul_f32 v90, v[\acc_base + 6], v82 :: v_dual_mul_f32 v91, v[\acc_base + 7], v83
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_mad_u32_u24    v92, v[68 + \rr], s37, v65
        global_store_b32 v92, v[84 + \rr], s[56:57] offset:0
    .endr
    s_branch .Ldn_done_\@

.Ltail_\@:
    .if \slab == 0
        v_mov_b32_e32 v67, v64
    .else
        v_add_nc_u32_e32 v67, (\slab * 16), v64
    .endif
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32   vcc_lo, s33, v67
        s_and_saveexec_b32 s40, vcc_lo
        v_mul_f32_e32      v84, v[\acc_base + \rr], v[76 + \rr]
        v_mad_u32_u24      v85, v[68 + \rr], s37, v65
        global_store_b32   v85, v84, s[56:57] offset:0
        s_mov_b32          exec_lo, s40
        v_add_nc_u32_e32   v67, 2, v67
    .endr
.Ldn_done_\@:
.endm

k_moe_dn_nvfp4_pf:
    s_load_b256 s[4:11],  s[0:1], 0x0
    s_load_b256 s[12:19], s[0:1], 0x20
    s_load_b64  s[20:21], s[0:1], 0x40
    s_waitcnt lgkmcnt(0)

    s_add_u32  s52, s14, 0x2000
    s_addc_u32 s53, s15, 0
    s_load_b32 s54, s[52:53], 0x4
    s_waitcnt lgkmcnt(0)

    s_cmp_lt_u32 s2, s54
    s_cbranch_scc0 .Ldone

    v_cmp_gt_u32_e32 vcc_lo, 64, v0
    s_and_saveexec_b32 s40, vcc_lo
    s_cbranch_execz .Lskip_lut
    v_lshlrev_b32_e32 v1, 4, v0
    global_load_b128 v[4:7], v1, s[20:21] offset:0
    s_waitcnt vmcnt(0)
    ds_store_b128 v1, v[4:7] offset:0
    s_waitcnt lgkmcnt(0)
.Lskip_lut:
    s_mov_b32 exec_lo, s40
    s_barrier

    v_lshrrev_b32_e32 v68, 5, v0
    v_readfirstlane_b32 s36, v68

    v_and_b32_e32     v68, 31, v0
    v_and_b32_e32     v69, 15, v68
    v_lshrrev_b32_e32 v70, 4,  v68

    v_lshlrev_b32_e32 v1, 4, v69
    v_add_nc_u32_e32  v1, 1536, v1

    v_lshlrev_b32_e32 v2, 5, v70
    v_add_nc_u32_e32  v2, 9728, v2

    s_mov_b32    s40, 648
    v_mul_lo_u32 v3, v69, s40

    v_lshrrev_b32_e32 v51, 3, v0
    v_and_b32_e32     v68, 7, v0
    v_lshrrev_b32_e32 v69, 1, v68
    v_and_b32_e32     v7,  1, v68

    v_lshlrev_b32_e32 v5,  8, v68
    v_lshlrev_b32_e32 v70, 4, v51
    v_add_nc_u32_e32  v5,  v5, v70
    v_add_nc_u32_e32  v5,  1536, v5

    v_lshlrev_b32_e32 v6,  8, v69
    v_and_b32_e32     v70, 1, v51
    v_lshlrev_b32_e32 v70, 5, v70
    v_add_nc_u32_e32  v6,  v6, v70
    v_lshrrev_b32_e32 v70, 1, v51
    v_lshlrev_b32_e32 v70, 2, v70
    v_add_nc_u32_e32  v6,  v6, v70
    v_add_nc_u32_e32  v6,  9728, v6

    v_mov_b32_e32 v40, 0x03020100
    v_mov_b32_e32 v41, 0x0C080604
    v_mov_b32_e32 v42, 0xFDFEFF00
    v_mov_b32_e32 v43, 0xF4F8FAFC
    v_mov_b32_e32 v44, 0x07070707
    v_mov_b32_e32 v45, 0x08080808
    v_mov_b32_e32 v46, 0x00008000

    s_mov_b32 s48, 72
    s_mov_b32 s49, 160
    s_mov_b32 s37, 9216
    s_mov_b32 s46, 0x000000FF

.Lwork_loop:
    s_mul_hi_u32 s22, s2, 0xE38E38E4
    s_lshr_b32   s22, s22, 5
    s_mul_i32    s23, s22, 36
    s_sub_u32    s23, s2, s23

    s_lshl_b32 s40, s22, 3
    s_add_u32  s42, s52, s40
    s_addc_u32 s43, s53, 0
    s_load_b64 s[24:25], s[42:43], 0x10
    s_waitcnt lgkmcnt(0)

    s_and_b32  s22, s24, 0xFFFF
    s_lshr_b32 s33, s24, 16

    s_mov_b32 s35, 0x3F800000
    s_or_b32  s40, s8, s9
    s_cmp_eq_u32 s40, 0
    s_cbranch_scc1 .Lscale_ok
    s_lshl_b32 s40, s22, 2
    s_add_u32  s42, s8, s40
    s_addc_u32 s43, s9, 0
    s_load_b32 s35, s[42:43], 0x0
    s_waitcnt lgkmcnt(0)
.Lscale_ok:

    s_lshl_b32 s40, s23, 6
    s_lshl_b32 s41, s36, 4
    s_add_u32  s40, s40, s41

    s_mov_b32    s41, 1492992
    s_mul_i32    s42, s22, s41
    s_mul_hi_u32 s43, s22, s41
    s_add_u32    s26, s6, s42
    s_addc_u32   s27, s7, s43

    s_mul_i32  s42, s40, 648
    s_add_u32  s26, s26, s42
    s_addc_u32 s27, s27, 0

    s_lshl_b32 s42, s40, 2
    s_add_u32  s56, s4,  s42
    s_addc_u32 s57, s5,  0

    // Store packed[0..tn-1] and w_tok[0..tn-1] in per-slab even/odd order
    v_cmp_gt_u32_e32 vcc_lo, s33, v0
    s_and_saveexec_b32 s40, vcc_lo
    s_cbranch_execz .Lskip_pk
    v_add_nc_u32_e32  v68, s25, v0
    v_lshlrev_b32_e32 v68, 2, v68
    global_load_b32   v69, v68, s[18:19] offset:0
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v70, 2, v69
    global_load_b32   v71, v70, s[12:13] offset:0
    s_waitcnt vmcnt(0)
    v_mul_f32_e32     v71, s35, v71
    v_and_b32_e32     v68, 0x30, v0
    v_lshlrev_b32_e32 v68, 2, v68
    v_and_b32_e32     v70, 1, v0
    v_lshlrev_b32_e32 v70, 5, v70
    v_add_nc_u32_e32  v68, v68, v70
    v_and_b32_e32     v70, 15, v0
    v_lshrrev_b32_e32 v70, 1, v70
    v_lshlrev_b32_e32 v70, 2, v70
    v_add_nc_u32_e32  v68, v68, v70
    ds_store_b32      v68, v69 offset:1024
    ds_store_b32      v68, v71 offset:1280
    s_waitcnt lgkmcnt(0)
.Lskip_pk:
    s_mov_b32 exec_lo, s40
    s_barrier

    v_and_b32_e32     v68, 1, v51
    v_lshlrev_b32_e32 v68, 5, v68
    v_lshrrev_b32_e32 v70, 1, v51
    v_lshlrev_b32_e32 v70, 2, v70
    v_add_nc_u32_e32  v68, v68, v70
    ds_load_b32       v69, v68 offset:1024
    ds_load_b32       v70, v68 offset:1088
    ds_load_b32       v71, v68 offset:1152
    ds_load_b32       v72, v68 offset:1216
    s_waitcnt lgkmcnt(0)

    v_and_b32_e32     v73, 7, v0
    v_lshrrev_b32_e32 v73, 1, v73
    v_mul_lo_u32      v73, v73, 40
    v_lshlrev_b32_e32 v74, 4, v7

    s_mov_b32         s40, 1440
    v_mul_lo_u32      v47, v69, s40
    v_add_nc_u32_e32  v47, v47, v73
    v_add_nc_u32_e32  v48, v47, v74

    v_mul_lo_u32      v49, v70, s40
    v_add_nc_u32_e32  v49, v49, v73
    v_add_nc_u32_e32  v50, v49, v74

    v_mul_lo_u32      v96, v71, s40
    v_add_nc_u32_e32  v96, v96, v73
    v_add_nc_u32_e32  v97, v96, v74

    v_mul_lo_u32      v98, v72, s40
    v_add_nc_u32_e32  v98, v98, v73
    v_add_nc_u32_e32  v99, v98, v74

    .irp acc, 8,9,10,11,12,13,14,15, 16,17,18,19,20,21,22,23, 24,25,26,27,28,29,30,31, 32,33,34,35,36,37,38,39
        v_mov_b32_e32 v\acc, 0
    .endr

    s_mov_b32 s28, s26
    s_mov_b32 s29, s27
    s_mov_b32 s30, s10
    s_mov_b32 s31, s11
    s_mov_b32 s34, 0

    global_load_b128 v[52:55], v3, s[28:29] offset:0
    global_load_b128 v[56:59], v3, s[28:29] offset:16

.Lk_loop:
    s_cmp_eq_u32 s33, 64
    s_cbranch_scc0 .Lld_x_partial
    LOAD_X_SLAB_FULL 47, 48, 68,  72
    LOAD_X_SLAB_FULL 49, 50, 76,  80
    LOAD_X_SLAB_FULL 96, 97, 84,  88
    LOAD_X_SLAB_FULL 98, 99, 104, 108
    s_branch .Lld_w_tail
.Lld_x_partial:
    LOAD_X_SLAB 0, 47, 48, 68,  72
    LOAD_X_SLAB 1, 49, 50, 76,  80
    LOAD_X_SLAB 2, 96, 97, 84,  88
    LOAD_X_SLAB 3, 98, 99, 104, 108
.Lld_w_tail:
    global_load_b128 v[114:117], v3, s[28:29] offset:32
    global_load_b128 v[118:121], v3, s[28:29] offset:48
    global_load_b64  v[122:123], v3, s[28:29] offset:64

    s_waitcnt vmcnt(3)

    STORE_X_SLAB 0, 68,  72
    STORE_X_SLAB 1, 76,  80
    STORE_X_SLAB 2, 84,  88
    STORE_X_SLAB 3, 104, 108

    s_waitcnt lgkmcnt(0)
    s_barrier

    v_and_b32_e32     v60, s46, v52
    v_lshlrev_b32_e32 v60, 2, v60
    v_bfe_u32         v61, v52, 8, 8
    v_lshlrev_b32_e32 v61, 2, v61
    v_bfe_u32         v62, v52, 16, 8
    v_lshlrev_b32_e32 v62, 2, v62
    v_bfe_u32         v63, v52, 24, 8
    v_lshlrev_b32_e32 v63, 2, v63

    ds_load_b32 v60, v60 offset:0
    ds_load_b32 v61, v61 offset:0
    ds_load_b32 v62, v62 offset:0
    ds_load_b32 v63, v63 offset:0

    WMMA_NVFP4_PAIR32_K128 v53, v54, v55, v56, 0,   0,   v60, v61
    s_waitcnt vmcnt(2)
    WMMA_NVFP4_PAIR32_K128 v57, v58, v59, v114, 512, 256, v62, v63

    s_add_u32  s28, s28, s48
    s_addc_u32 s29, s29, 0
    s_add_u32  s30, s30, s49
    s_addc_u32 s31, s31, 0
    s_add_u32  s34, s34, 1
    s_cmp_lt_u32 s34, 9
    s_cbranch_scc0 .Lno_pref_w
    global_load_b128 v[52:55], v3, s[28:29] offset:0
    global_load_b128 v[56:59], v3, s[28:29] offset:16
    s_waitcnt vmcnt(3)
    s_branch .Ldo_blk1
.Lno_pref_w:
    s_waitcnt vmcnt(1)
.Ldo_blk1:
    v_and_b32_e32     v60, s46, v115
    v_lshlrev_b32_e32 v60, 2, v60
    v_bfe_u32         v61, v115, 8, 8
    v_lshlrev_b32_e32 v61, 2, v61
    v_bfe_u32         v62, v115, 16, 8
    v_lshlrev_b32_e32 v62, 2, v62
    v_bfe_u32         v63, v115, 24, 8
    v_lshlrev_b32_e32 v63, 2, v63

    ds_load_b32 v60, v60 offset:0
    ds_load_b32 v61, v61 offset:0
    ds_load_b32 v62, v62 offset:0
    ds_load_b32 v63, v63 offset:0

    WMMA_NVFP4_PAIR32_K128 v116, v117, v118, v119, 1024, 512, v60, v61
    s_cmp_lt_u32 s34, 9
    s_cbranch_scc0 .Lwait_last_w
    s_waitcnt vmcnt(2)
    s_branch .Ldo_p3
.Lwait_last_w:
    s_waitcnt vmcnt(0)
.Ldo_p3:
    WMMA_NVFP4_PAIR32_K128 v120, v121, v122, v123, 1536, 768, v62, v63

    s_barrier
    s_cmp_lt_u32 s34, 9
    s_cbranch_scc1 .Lk_loop

    v_and_b32_e32     v65, 31, v0
    v_lshrrev_b32_e32 v64, 4,  v65
    v_and_b32_e32     v65, 15, v65
    v_lshlrev_b32_e32 v65, 2,  v65
    v_lshlrev_b32_e32 v66, 5,  v64

    STORE_DN_SLAB 0, 8
    STORE_DN_SLAB 1, 16
    STORE_DN_SLAB 2, 24
    STORE_DN_SLAB 3, 32

.Lepi_done:
    s_add_u32 s2, s2, 4608
    s_cmp_lt_u32 s2, s54
    s_cbranch_scc0 .Ldone
    s_barrier
    s_branch .Lwork_loop

.Ldone:
    s_endpgm
.Lk_moe_dn_nvfp4_pf_end:
.size k_moe_dn_nvfp4_pf, .Lk_moe_dn_nvfp4_pf_end-k_moe_dn_nvfp4_pf

.rodata
.p2align 6
.amdhsa_kernel k_moe_dn_nvfp4_pf
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 72
    .amdhsa_group_segment_fixed_size 11264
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
