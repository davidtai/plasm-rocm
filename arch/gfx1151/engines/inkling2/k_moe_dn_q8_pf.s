// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/inkling2/k_moe_dn_q8_pf.s
// RDNA3.5 (gfx1151) Grouped-Expert Prefill MoE Down Q8_0 x Q8_1 WMMA * topk_w.
//
// Grid: 128 experts x 36 row tiles of 64 rows (4608 WGs), block_x = 128.
// 4 waves each own 16 output rows and process 64-token tiles (4 x 16-token
// slabs) via v_wmma_i32_16x16x16_iu8 over K=1152 (9 x 4-block = 128 K steps).
//
// Kernarg (56B):
//   +0x00 u64 part_f32 (F32[B, 8, 2304], slot_stride=9216 B)
//   +0x08 u64 W_q8     (Q8_0[128, 2304, 1152], row=1224 B, exp=2820096 B)
//   +0x10 u64 mid_q8   (Q8_1[B, 8, 36], slot_stride=1440 B)
//   +0x18 u64 topk_w   (F32[B, 8])
//   +0x20 u64 exp_cnt  (U32[128])
//   +0x28 u64 exp_off  (U32[129])
//   +0x30 u64 sorted   (U32[B * 8], packed = (tok << 3) | slot)
// Launch: block_x = 128, grid_x = 128 * 36 * 128, lds_bytes = 10240
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_moe_dn_q8_pf
.p2align 8
.type k_moe_dn_q8_pf,@function

.macro VOPD_ACC8 c_r, a_r
    v_dual_mul_f32  v[\c_r + 0], v88, v[\c_r + 0] :: v_dual_mul_f32  v[\c_r + 1], v89, v[\c_r + 1]
    v_dual_mul_f32  v[\c_r + 2], v90, v[\c_r + 2] :: v_dual_mul_f32  v[\c_r + 3], v91, v[\c_r + 3]
    v_dual_mul_f32  v[\c_r + 4], v92, v[\c_r + 4] :: v_dual_mul_f32  v[\c_r + 5], v93, v[\c_r + 5]
    v_dual_mul_f32  v[\c_r + 6], v94, v[\c_r + 6] :: v_dual_mul_f32  v[\c_r + 7], v95, v[\c_r + 7]
    v_dual_fmac_f32 v[\a_r + 0], v112, v[\c_r + 0] :: v_dual_fmac_f32 v[\a_r + 1], v113, v[\c_r + 1]
    v_dual_fmac_f32 v[\a_r + 2], v112, v[\c_r + 2] :: v_dual_fmac_f32 v[\a_r + 3], v113, v[\c_r + 3]
    v_dual_fmac_f32 v[\a_r + 4], v112, v[\c_r + 4] :: v_dual_fmac_f32 v[\a_r + 5], v113, v[\c_r + 5]
    v_dual_fmac_f32 v[\a_r + 6], v112, v[\c_r + 6] :: v_dual_fmac_f32 v[\a_r + 7], v113, v[\c_r + 7]
.endm

// Q8_0 k-step b (0..3); see gfx1201 k_moe_dn_q8_pf.asm.
.macro WMMA_Q8_BLK_BM64 b, wait_cnt
    s_waitcnt vmcnt(\wait_cnt)
    v_cvt_f32_f16_e32 v112, v[52 + \b]
    v_mov_b32_e32     v113, v112

    ds_load_b128 v[88:91], v1 offset:(\b * 512 + 0)
    s_cmp_lt_u32 16, s33
    s_cbranch_scc0 .Lm0_only_\@
    ds_load_b128 v[92:95], v1 offset:(\b * 512 + 2048)
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[96:103],  v[88:91], v[56 + \b * 8 : 59 + \b * 8], 0 neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[104:111], v[92:95], v[56 + \b * 8 : 59 + \b * 8], 0 neg_lo:[1,1,0]

    ds_load_b128 v[88:91], v1 offset:(\b * 512 + 256)
    ds_load_b128 v[92:95], v1 offset:(\b * 512 + 256 + 2048)
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[96:103],  v[88:91], v[60 + \b * 8 : 63 + \b * 8], v[96:103]  neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[104:111], v[92:95], v[60 + \b * 8 : 63 + \b * 8], v[104:111] neg_lo:[1,1,0]

    ds_load_b128 v[88:91], v2 offset:(\b * 256 + 0)
    ds_load_b128 v[92:95], v2 offset:(\b * 256 + 16)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[96 + \rr], v[96 + \rr]
    .endr
    s_waitcnt lgkmcnt(0)
    VOPD_ACC8 96, 8

    ds_load_b128 v[88:91], v2 offset:(\b * 256 + 64)
    ds_load_b128 v[92:95], v2 offset:(\b * 256 + 80)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[104 + \rr], v[104 + \rr]
    .endr
    s_waitcnt lgkmcnt(0)
    VOPD_ACC8 104, 16

    s_cmp_lt_u32 32, s33
    s_cbranch_scc0 .Lblk_done_\@

    ds_load_b128 v[88:91], v1 offset:(\b * 512 + 4096)
    s_cmp_lt_u32 48, s33
    s_cbranch_scc0 .Lm2_only_\@
    ds_load_b128 v[92:95], v1 offset:(\b * 512 + 6144)
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[96:103],  v[88:91], v[56 + \b * 8 : 59 + \b * 8], 0 neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[104:111], v[92:95], v[56 + \b * 8 : 59 + \b * 8], 0 neg_lo:[1,1,0]

    ds_load_b128 v[88:91], v1 offset:(\b * 512 + 256 + 4096)
    ds_load_b128 v[92:95], v1 offset:(\b * 512 + 256 + 6144)
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[96:103],  v[88:91], v[60 + \b * 8 : 63 + \b * 8], v[96:103]  neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[104:111], v[92:95], v[60 + \b * 8 : 63 + \b * 8], v[104:111] neg_lo:[1,1,0]

    ds_load_b128 v[88:91], v2 offset:(\b * 256 + 128)
    ds_load_b128 v[92:95], v2 offset:(\b * 256 + 144)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[96 + \rr], v[96 + \rr]
    .endr
    s_waitcnt lgkmcnt(0)
    VOPD_ACC8 96, 24

    ds_load_b128 v[88:91], v2 offset:(\b * 256 + 192)
    ds_load_b128 v[92:95], v2 offset:(\b * 256 + 208)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[104 + \rr], v[104 + \rr]
    .endr
    s_waitcnt lgkmcnt(0)
    VOPD_ACC8 104, 32
    s_branch .Lblk_done_\@

.Lm0_only_\@:
    ds_load_b128 v[92:95], v1 offset:(\b * 512 + 256)
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[96:103], v[88:91], v[56 + \b * 8 : 59 + \b * 8], 0         neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[96:103], v[92:95], v[60 + \b * 8 : 63 + \b * 8], v[96:103] neg_lo:[1,1,0]

    ds_load_b128 v[88:91], v2 offset:(\b * 256 + 0)
    ds_load_b128 v[92:95], v2 offset:(\b * 256 + 16)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[96 + \rr], v[96 + \rr]
    .endr
    s_waitcnt lgkmcnt(0)
    VOPD_ACC8 96, 8
    s_branch .Lblk_done_\@

.Lm2_only_\@:
    ds_load_b128 v[92:95], v1 offset:(\b * 512 + 256 + 4096)
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[96:103], v[88:91], v[56 + \b * 8 : 59 + \b * 8], 0         neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[96:103], v[92:95], v[60 + \b * 8 : 63 + \b * 8], v[96:103] neg_lo:[1,1,0]

    ds_load_b128 v[88:91], v2 offset:(\b * 256 + 128)
    ds_load_b128 v[92:95], v2 offset:(\b * 256 + 144)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[96 + \rr], v[96 + \rr]
    .endr
    s_waitcnt lgkmcnt(0)
    VOPD_ACC8 96, 24
.Lblk_done_\@:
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
        v_cmp_gt_u32_e32 vcc_lo, s33, v40
    .else
        v_add_nc_u32_e32 v108, (\slab * 16), v40
        v_cmp_gt_u32_e32 vcc_lo, s33, v108
    .endif
    s_and_saveexec_b32 s40, vcc_lo
    global_load_b128 v[\dst_qx:\dst_qx+3], v\v_qx, s[26:27] offset:8
    v_cmp_eq_u32_e32 vcc_lo, 0, v7
    s_and_saveexec_b32 s41, vcc_lo
    global_load_b32 v\dst_dx, v\v_dx, s[26:27] offset:0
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
    ds_load_b128 v[68:71], v66 offset:(\slab * 64 + 0)
    ds_load_b128 v[72:75], v66 offset:(\slab * 64 + 16)
    ds_load_b128 v[76:79], v66 offset:(256 + \slab * 64 + 0)
    ds_load_b128 v[80:83], v66 offset:(256 + \slab * 64 + 16)
    s_waitcnt lgkmcnt(0)
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32   vcc_lo, s33, v67
        s_and_saveexec_b32 s40, vcc_lo
        v_mul_f32_e32      v84, v[\acc_base + \rr], v[76 + \rr]
        v_mul_lo_u32       v85, v[68 + \rr], s37
        v_add_nc_u32_e32   v85, v85, v65
        global_store_b32   v85, v84, s[4:5] offset:0
        s_mov_b32          exec_lo, s40
        v_add_nc_u32_e32   v67, 2, v67
    .endr
.endm

k_moe_dn_q8_pf:
    s_load_b256 s[4:11],  s[0:1], 0x0       // part, W, mid, w
    s_load_b128 s[12:15], s[0:1], 0x20      // cnt, off
    s_load_b64  s[16:17], s[0:1], 0x30      // sorted
    s_waitcnt lgkmcnt(0)

    // Divmod s2 by 36: s18 = e (0..127), s19 = r_tile (0..35)
    s_mul_hi_u32 s18, s2, 0xE38E38E4
    s_lshr_b32   s18, s18, 5
    s_mul_i32    s19, s18, 36
    s_sub_u32    s19, s2, s19

    s_lshl_b32 s20, s18, 2
    s_add_u32  s12, s12, s20
    s_addc_u32 s13, s13, 0
    s_add_u32  s14, s14, s20
    s_addc_u32 s15, s15, 0
    s_load_b32 s20, s[12:13], 0x0           // s20 = exp_cnt[e]
    s_load_b32 s21, s[14:15], 0x0           // s21 = exp_off[e]
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s20, 0
    s_cbranch_scc1 .Ldone

    // Wave geometry: row_base = r_tile * 64 + wave_id * 16
    v_lshrrev_b32_e32 v50, 5, v0
    v_readfirstlane_b32 s35, v50
    s_lshl_b32 s40, s19, 6
    s_lshl_b32 s41, s35, 4
    s_add_u32  s40, s40, s41

    // W_wave_base = W_q8 + e * 2820096 + row_base * 1224 -> s[22:23]
    s_mov_b32    s41, 2820096
    s_mul_i32    s42, s18, s41
    s_mul_hi_u32 s43, s18, s41
    s_add_u32    s22, s6, s42
    s_addc_u32   s23, s7, s43

    s_mul_i32  s42, s40, 1224
    s_add_u32  s22, s22, s42
    s_addc_u32 s23, s23, 0

    // part_f32 += row_base * 4 -> s[4:5]
    s_lshl_b32 s42, s40, 2
    s_add_u32  s4,  s4, s42
    s_addc_u32 s5,  s5, 0

    // Per-lane addressing: col = lane & 15, half = lane >> 4
    v_and_b32_e32     v50, 31, v0
    v_and_b32_e32     v51, 15, v50
    v_lshrrev_b32_e32 v52, 4,  v50

    // LDS_X at [512..8703] (4 x 2048 B), LDS_DX at [8704..9727] (4 x 256 B)
    v_lshlrev_b32_e32 v1, 4, v51
    v_add_nc_u32_e32  v1, 512, v1

    v_lshlrev_b32_e32 v2, 5, v52
    v_add_nc_u32_e32  v2, 8704, v2

    // v3 = col * 1224; v4 = v3 + 2
    s_mov_b32        s40, 1224
    v_mul_lo_u32     v3, v51, s40
    v_add_nc_u32_e32 v4, 2, v3

    // Cooperative X load addressing: t_local = tid >> 3 (v40), s_sub = tid & 7
    v_lshrrev_b32_e32 v40, 3, v0
    v_and_b32_e32     v50, 7, v0
    v_lshrrev_b32_e32 v51, 1, v50           // q8_blk (0..3)
    v_and_b32_e32     v7,  1, v50           // q8_half (0 or 1)

    // v5 = 512 + s_sub * 256 + t_local * 16
    v_lshlrev_b32_e32 v5,  8, v50
    v_lshlrev_b32_e32 v52, 4, v40
    v_add_nc_u32_e32  v5,  v5, v52
    v_add_nc_u32_e32  v5,  512, v5

    // v6 = 8704 + q8_blk*256 + (t_local & 1)*32 + (t_local >> 1)*4
    v_lshlrev_b32_e32 v6,  8, v51
    v_and_b32_e32     v52, 1, v40
    v_lshlrev_b32_e32 v52, 5, v52
    v_add_nc_u32_e32  v6,  v6, v52
    v_lshrrev_b32_e32 v52, 1, v40
    v_lshlrev_b32_e32 v52, 2, v52
    v_add_nc_u32_e32  v6,  v6, v52
    v_add_nc_u32_e32  v6,  8704, v6

    s_mov_b32 s48, 136                      // 4 * 34 B W step
    s_mov_b32 s49, 160                      // 4 * 40 B X step
    s_mov_b32 s37, 9216

    s_mov_b32 s32, 0                        // m0 = 0, 64, ... < cnt

.Ltile_loop:
    s_sub_u32 s33, s20, s32
    s_cmp_lt_u32 s33, 64
    s_cbranch_scc1 .Ltn_ok
    s_mov_b32 s33, 64
.Ltn_ok:

    // Store packed[0..tile_n-1] and w_tok[0..tile_n-1] in per-slab even/odd order
    v_cmp_gt_u32_e32 vcc_lo, s33, v0
    s_and_saveexec_b32 s40, vcc_lo
    s_cbranch_execz .Lskip_pk
    s_add_u32         s41, s21, s32
    v_add_nc_u32_e32  v68, s41, v0
    v_lshlrev_b32_e32 v68, 2, v68
    global_load_b32   v69, v68, s[16:17] offset:0
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v70, 2, v69
    global_load_b32   v71, v70, s[10:11] offset:0
    s_waitcnt vmcnt(0)
    v_and_b32_e32     v68, 0x30, v0
    v_lshlrev_b32_e32 v68, 2, v68
    v_and_b32_e32     v70, 1, v0
    v_lshlrev_b32_e32 v70, 5, v70
    v_add_nc_u32_e32  v68, v68, v70
    v_and_b32_e32     v70, 15, v0
    v_lshrrev_b32_e32 v70, 1, v70
    v_lshlrev_b32_e32 v70, 2, v70
    v_add_nc_u32_e32  v68, v68, v70
    ds_store_b32      v68, v69 offset:0
    ds_store_b32      v68, v71 offset:256
    s_waitcnt lgkmcnt(0)
.Lskip_pk:
    s_mov_b32 exec_lo, s40
    s_barrier

    // Per-thread mid_q8 offsets for all 4 slabs -> v[41:48]
    v_and_b32_e32     v68, 1, v40
    v_lshlrev_b32_e32 v68, 5, v68
    v_lshrrev_b32_e32 v70, 1, v40
    v_lshlrev_b32_e32 v70, 2, v70
    v_add_nc_u32_e32  v68, v68, v70
    ds_load_b32       v69, v68 offset:0
    ds_load_b32       v70, v68 offset:64
    ds_load_b32       v71, v68 offset:128
    ds_load_b32       v72, v68 offset:192
    s_waitcnt lgkmcnt(0)

    v_and_b32_e32     v73, 7, v0
    v_lshrrev_b32_e32 v73, 1, v73
    v_mul_lo_u32      v73, v73, 40
    v_lshlrev_b32_e32 v74, 4, v7

    s_mov_b32         s40, 1440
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
    s_mov_b32 s26, s8                       // mid_cur
    s_mov_b32 s27, s9
    s_mov_b32 s34, 0                        // k_iter = 0..8

.Lk_loop:
    LOAD_X_SLAB 0, 41, 42, 88,  104
    LOAD_X_SLAB 1, 43, 44, 92,  105
    LOAD_X_SLAB 2, 45, 46, 96,  106
    LOAD_X_SLAB 3, 47, 48, 100, 107

    // Overlap all 4 Q8_0 weight block loads (12 loads) with X LDS staging
    .irp b, 0, 1, 2, 3
        global_load_u16  v[52 + \b],                 v3, s[24:25] offset:(\b * 34)
        global_load_b128 v[56 + \b * 8 : 59 + \b * 8], v4, s[24:25] offset:(\b * 34)
        global_load_b128 v[60 + \b * 8 : 63 + \b * 8], v4, s[24:25] offset:(\b * 34 + 16)
    .endr

    s_waitcnt vmcnt(12)

    STORE_X_SLAB 0, 88,  104
    STORE_X_SLAB 1, 92,  105
    STORE_X_SLAB 2, 96,  106
    STORE_X_SLAB 3, 100, 107

    s_waitcnt lgkmcnt(0)
    s_barrier

    WMMA_Q8_BLK_BM64 0, 9
    WMMA_Q8_BLK_BM64 1, 6
    WMMA_Q8_BLK_BM64 2, 3
    WMMA_Q8_BLK_BM64 3, 0

    s_barrier

    s_add_u32  s24, s24, s48
    s_addc_u32 s25, s25, 0
    s_add_u32  s26, s26, s49
    s_addc_u32 s27, s27, 0
    s_add_u32  s34, s34, 1
    s_cmp_lt_u32 s34, 9
    s_cbranch_scc1 .Lk_loop

    // Epilogue: scale by topk_w and scatter to part_f32[packed, row] (tok = half + 2*r)
    v_and_b32_e32     v65, 31, v0
    v_lshrrev_b32_e32 v67, 4,  v65          // local_tok = half (0 or 1)
    v_and_b32_e32     v65, 15, v65          // col (0..15)
    v_lshlrev_b32_e32 v65, 2,  v65          // col * 4
    v_lshlrev_b32_e32 v66, 5,  v67          // half * 32

    STORE_DN_SLAB 0, 8
    STORE_DN_SLAB 1, 16
    STORE_DN_SLAB 2, 24
    STORE_DN_SLAB 3, 32

.Lepi_done:
    s_barrier
    s_add_u32 s32, s32, 64
    s_cmp_lt_u32 s32, s20
    s_cbranch_scc1 .Ltile_loop

.Ldone:
    s_endpgm
.Lk_moe_dn_q8_pf_end:
.size k_moe_dn_q8_pf, .Lk_moe_dn_q8_pf_end-k_moe_dn_q8_pf

.rodata
.p2align 6
.amdhsa_kernel k_moe_dn_q8_pf
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 56
    .amdhsa_group_segment_fixed_size 10240
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 120
    .amdhsa_next_free_sgpr 56
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
