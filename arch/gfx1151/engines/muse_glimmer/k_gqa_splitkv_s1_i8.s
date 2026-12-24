// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/muse_glimmer/k_gqa_splitkv_s1_i8.s
// Native RDNA3.5 (gfx1151) 8-Wave Cooperative INT8-WMMA BQ=8 Split-KV Flash-GQA
// Stage 1 (32 Q / 2 KV = 16 Q heads per KV head, HD=128, F16 KV cache)
//
// Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
//   - Replaces all 16x v_wmma_f32_16x16x16_f16 per 16-pos KV tile with
//     16x v_wmma_i32_16x16x16_iu8 (2x peak WMMA TOPS on RDNA3.5).
//   - Keeps S and m_run in RAW unscaled domain -> 100% compatible with
//     k_gqa_splitkv_s2
//
// Kernarg (64B): exact match to k_gqa_splitkv_s1.s.
// Launch: block_x = 256, grid_x = ((B + 7) >> 3) * 2 * (1 << log2_splits) * 256,
//         lds_bytes = 16384
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_gqa_splitkv_s1_i8
.p2align 8
.type k_gqa_splitkv_s1_i8,@function

.set LDS_VT_I8,   0
.set LDS_V_SCALE, 2048
.set LDS_V_F16,   4096
.set LDS_K_I8,    8192
.set LDS_K_SCALE, 10496

.macro Q4_I8_PACK dst, f0, f1, f2, f3, vinv, vt0, vt1
    v_mul_f32_e32     \vt0, \f0, \vinv
    v_rndne_f32_e32   \vt0, \vt0
    v_min_f32_e32     \vt0, s36, \vt0
    v_max_f32_e32     \vt0, s37, \vt0
    v_cvt_i32_f32_e32 \dst, \vt0
    v_and_b32_e32     \dst, s25, \dst

    v_mul_f32_e32     \vt0, \f1, \vinv
    v_rndne_f32_e32   \vt0, \vt0
    v_min_f32_e32     \vt0, s36, \vt0
    v_max_f32_e32     \vt0, s37, \vt0
    v_cvt_i32_f32_e32 \vt1, \vt0
    v_and_b32_e32     \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 8, \vt1
    v_or_b32_e32      \dst, \dst, \vt1

    v_mul_f32_e32     \vt0, \f2, \vinv
    v_rndne_f32_e32   \vt0, \vt0
    v_min_f32_e32     \vt0, s36, \vt0
    v_max_f32_e32     \vt0, s37, \vt0
    v_cvt_i32_f32_e32 \vt1, \vt0
    v_and_b32_e32     \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 16, \vt1
    v_or_b32_e32      \dst, \dst, \vt1

    v_mul_f32_e32     \vt0, \f3, \vinv
    v_rndne_f32_e32   \vt0, \vt0
    v_min_f32_e32     \vt0, s36, \vt0
    v_max_f32_e32     \vt0, s37, \vt0
    v_cvt_i32_f32_e32 \vt1, \vt0
    v_lshlrev_b32_e32 \vt1, 24, \vt1
    v_or_b32_e32      \dst, \dst, \vt1
.endm

// Online softmax in RAW unscaled domain (matches k_gqa_splitkv_s2) + pack replicated P_u8 -> v[112:115]
.macro ONLINE_SOFTMAX_U8_RESCALE skip_lbl
    v_max_f32_e32 v124, v72, v73
    v_max_f32_e32 v125, v74, v75
    v_max_f32_e32 v126, v76, v77
    v_max_f32_e32 v127, v78, v79
    v_max_f32_e32 v124, v124, v125
    v_max_f32_e32 v126, v126, v127
    v_max_f32_e32 v124, v124, v126
    ds_bpermute_b32 v125, v4, v124
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32 v124, v124, v125

    v_max_f32_e32 v137, v5, v124
    v_sub_f32_e32 v136, v5, v137
    v_mul_f32_e32 v136, 0x3E0295B5, v136
    v_exp_f32_e32 v136, v136
    v_mov_b32_e32 v5, v137

    .irp sr, v72, v73, v74, v75, v76, v77, v78, v79
        v_sub_f32_e32 \sr, \sr, v137
        v_mul_f32_e32 \sr, 0x3E0295B5, \sr
        v_exp_f32_e32 \sr, \sr
    .endr

    v_add_f32_e32 v124, v72, v73
    v_add_f32_e32 v125, v74, v75
    v_add_f32_e32 v126, v76, v77
    v_add_f32_e32 v127, v78, v79
    v_add_f32_e32 v124, v124, v125
    v_add_f32_e32 v126, v126, v127
    v_add_f32_e32 v124, v124, v126
    ds_bpermute_b32 v125, v4, v124
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v124, v124, v125
    v_fmac_f32_e32 v124, v6, v136
    v_mov_b32_e32 v6, v124

    s_mov_b32 s33, 0x437F0000
    v_mul_f32_e32 v126, s33, v72
    v_rndne_f32_e32 v126, v126
    v_min_f32_e32 v126, s33, v126
    v_cvt_u32_f32_e32 v124, v126
    .irp idx, 1, 2, 3
        v_mul_f32_e32 v126, s33, v[72 + \idx]
        v_rndne_f32_e32 v126, v126
        v_min_f32_e32 v126, s33, v126
        v_cvt_u32_f32_e32 v127, v126
        v_lshlrev_b32_e32 v127, (\idx * 8), v127
        v_or_b32_e32 v124, v124, v127
    .endr

    v_mul_f32_e32 v126, s33, v76
    v_rndne_f32_e32 v126, v126
    v_min_f32_e32 v126, s33, v126
    v_cvt_u32_f32_e32 v125, v126
    .irp idx, 1, 2, 3
        v_mul_f32_e32 v126, s33, v[76 + \idx]
        v_rndne_f32_e32 v126, v126
        v_min_f32_e32 v126, s33, v126
        v_cvt_u32_f32_e32 v127, v126
        v_lshlrev_b32_e32 v127, (\idx * 8), v127
        v_or_b32_e32 v125, v125, v127
    .endr

    ds_bpermute_b32 v126, v4, v124
    ds_bpermute_b32 v127, v4, v125
    s_waitcnt lgkmcnt(0)
    v_and_b32_e32 v128, 16, v0
    v_cmp_eq_u32_e32 vcc_lo, 0, v128
    v_cndmask_b32_e32 v128, v126, v124, vcc_lo
    v_cndmask_b32_e32 v129, v124, v126, vcc_lo
    v_cndmask_b32_e32 v130, v127, v125, vcc_lo
    v_cndmask_b32_e32 v131, v125, v127, vcc_lo
    s_mov_b32 s42, 0x05010400
    s_mov_b32 s43, 0x07030602
    v_perm_b32 v112, v129, v128, s42
    v_perm_b32 v113, v129, v128, s43
    v_perm_b32 v114, v131, v130, s42
    v_perm_b32 v115, v131, v130, s43

    s_cmp_eq_u32 s30, 0
    s_cbranch_scc0 \skip_lbl
    v_mov_b32_e32 v137, v136
    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v136, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v137, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v136, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v137, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v136, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v137, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v136, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v137, v[\ob + 7]
    .endr
\skip_lbl:
    s_mov_b32 s30, 0
.endm

.macro WMMA_PV_I8_PAIR db0, db1
    ds_load_b128 v[124:127], v3 offset:(\db0 * 256)
    ds_load_b128 v[128:131], v3 offset:(\db1 * 256)
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_load_b32 v[132 + \r], v118 offset:(\db0 * 64 + \r * 8)
    .endr
    s_waitcnt lgkmcnt(9)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[112:115], 0 neg_lo:[1,0,0]
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \r], v[72 + \r]
        v_fmac_f32_e32 v[8 + \db0 * 8 + \r], v[132 + \r], v[72 + \r]
    .endr

    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_load_b32 v[132 + \r], v118 offset:(\db1 * 64 + \r * 8)
    .endr
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[112:115], 0 neg_lo:[1,0,0]
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \r], v[72 + \r]
        v_fmac_f32_e32 v[8 + \db1 * 8 + \r], v[132 + \r], v[72 + \r]
    .endr
.endm

k_gqa_splitkv_s1_i8:
    s_load_b256 s[4:11],  s[0:1], 0x0
    s_load_b128 s[12:15], s[0:1], 0x20
    s_load_b128 s[56:59], s[0:1], 0x30
    s_waitcnt lgkmcnt(0)

    s_mov_b32  s38, s56
    s_mov_b32  s60, 1
    s_lshl_b32 s60, s60, s57
    s_sub_u32  s61, s60, 1
    s_and_b32  s61, s2, s61
    s_lshr_b32 s2,  s2, s57

    s_lshr_b32 s39, s2, 1
    s_lshl_b32 s39, s39, 3
    s_and_b32  s18, s2, 1

    v_lshrrev_b32_e32 v124, 5, v0
    v_readfirstlane_b32 s17, v124
    s_add_u32 s16, s39, s17

    s_mov_b32 s40, 0
    s_add_u32 s19, s39, 7
    s_cmp_lt_u32 s19, s38
    s_cbranch_scc0 .Lcoop_chk_done

    s_lshl_b32 s19, s39, 3
    s_add_u32  s32, s12, s19
    s_addc_u32 s33, s13, 0
    s_load_b256 s[40:47], s[32:33], 0x0
    s_load_b256 s[48:55], s[32:33], 0x20
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s41, s43
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s45
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s47
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s49
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s51
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s53
    s_cbranch_scc0 .Lnot_coop
    s_cmp_eq_u32 s41, s55
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s42, s40
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s44, s42
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s46, s44
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s48, s46
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s50, s48
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s52, s50
    s_cbranch_scc0 .Lnot_coop
    s_cmp_ge_u32 s54, s52
    s_cbranch_scc0 .Lnot_coop
    s_sub_u32 s19, s54, s40
    s_cmp_lt_u32 s19, 16
    s_cbranch_scc0 .Lnot_coop

    s_mov_b32 s28, s54
    s_mov_b32 s24, s40
    s_mov_b32 s40, 1
    s_branch .Lcoop_chk_done
.Lnot_coop:
    s_mov_b32 s40, 0
.Lcoop_chk_done:

    s_cmp_lt_u32 s16, s38
    s_cbranch_scc1 .Lrow_in_bounds
    s_endpgm
.Lrow_in_bounds:

    s_mul_i32  s19, s61, s38
    s_add_u32  s19, s19, s16
    s_lshl_b32 s32, s19, 14
    s_lshl_b32 s33, s18, 13
    s_add_u32  s32, s32, s33
    s_add_u32  s4,  s4, s32
    s_addc_u32 s5,  s5, 0

    s_lshl_b32 s32, s19, 8
    s_lshl_b32 s33, s18, 7
    s_add_u32  s32, s32, s33
    s_add_u32  s58, s58, s32
    s_addc_u32 s59, s59, 0

    s_cmp_eq_u32 s40, 0
    s_cbranch_scc0 .Lchk_coop_split
    s_cmp_eq_u32 s61, 0
    s_cbranch_scc1 .Lneed_compute
    s_branch .Lstore_empty_ml

.Lchk_coop_split:
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lwg_ts_zero
    s_cmp_ge_u32 s24, 2048
    s_cbranch_scc0 .Lwg_ts_zero
    s_sub_u32 s24, s24, 2047
    s_lshr_b32 s24, s24, 4
    s_lshl_b32 s24, s24, 4
    s_branch .Lwg_ts_done
.Lwg_ts_zero:
    s_mov_b32 s24, 0
.Lwg_ts_done:

    s_sub_u32  s62, s28, s24
    s_lshr_b32 s62, s62, 4
    s_add_u32  s62, s62, 1
    s_add_u32  s63, s62, s60
    s_sub_u32  s63, s63, 1
    s_lshr_b32 s63, s63, s57
    s_mul_i32  s64, s61, s63
    s_cmp_lt_u32 s64, s62
    s_cbranch_scc0 .Lstore_empty_ml
    s_add_u32  s65, s64, s63
    s_cmp_lt_u32 s65, s62
    s_cbranch_scc1 .Lthi_ok
    s_mov_b32  s65, s62
.Lthi_ok:
    s_lshl_b32 s64, s64, 4
    s_add_u32  s64, s24, s64
    s_lshl_b32 s65, s65, 4
    s_add_u32  s65, s24, s65
    s_sub_u32  s65, s65, 1
    s_cmp_lt_u32 s65, s28
    s_cbranch_scc0 .Ltend_ok
    s_mov_b32  s28, s65
.Ltend_ok:
    s_mov_b32  s24, s64

.Lneed_compute:
    s_lshl_b32 s19, s16, 3
    s_add_u32  s12, s12, s19
    s_addc_u32 s13, s13, 0
    s_load_b64 s[20:21], s[12:13], 0x0
    s_waitcnt lgkmcnt(0)

    s_mul_i32  s19, s16, 34816
    s_lshl_b32 s32, s18, 13
    s_add_u32  s19, s19, s32
    s_add_u32  s6, s6, s19
    s_addc_u32 s7, s7, 0

    s_mul_i32  s19, s21, s15
    s_lshl_b32 s32, s18, 8
    s_add_u32  s19, s19, s32
    s_add_u32  s8, s8, s19
    s_addc_u32 s9, s9, 0
    s_add_u32  s10, s10, s19
    s_addc_u32 s11, s11, 0

    v_and_b32_e32 v124, 31, v0
    v_and_b32_e32 v1, 15, v124
    v_lshrrev_b32_e32 v122, 4, v124
    v_xor_b32_e32 v4, 16, v124
    v_lshlrev_b32_e32 v4, 2, v4

    s_mov_b32 s25, 0xFF
    s_mov_b32 s34, 0x7FFFFFFF
    s_mov_b32 s35, 0xFFFF
    s_mov_b32 s36, 0x42FE0000
    s_mov_b32 s37, 0xC2FE0000

    // Quantize Q[16, 128] ONCE -> replicated Q_i8 in v[80:111], v116 = amax_q / 127.0f (RAW)
    v_lshlrev_b32_e32 v72, 9, v1
    v_mov_b32_e32 v73, v72
    v_mov_b32_e32 v124, 0
    s_mov_b32 s33, 0
.Lq_amax_lp:
    global_load_b128 v[128:131], v73, s[6:7] offset:0
    global_load_b128 v[132:135], v73, s[6:7] offset:16
    global_load_b128 v[136:139], v73, s[6:7] offset:32
    global_load_b128 v[140:143], v73, s[6:7] offset:48
    s_waitcnt vmcnt(0)
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        v_and_b32_e32 v125, s34, v[128 + \j]
        v_max_f32_e32 v124, v124, v125
    .endr
    v_add_nc_u32_e32 v73, 64, v73
    s_add_u32 s33, s33, 1
    s_cmp_lt_u32 s33, 8
    s_cbranch_scc1 .Lq_amax_lp

    v_mul_f32_e32 v116, 0x3C010204, v124    // RAW q_scale = amax_q / 127.0f
    v_rcp_f32_e32 v126, v124
    v_mul_f32_e32 v126, s36, v126
    v_cmp_lt_f32_e32 vcc_lo, 0, v124
    v_cndmask_b32_e32 v126, 0, v126, vcc_lo

    .irp db, 0, 1, 2, 3, 4, 5, 6, 7
        global_load_b128 v[128:131], v72, s[6:7] offset:(\db * 64 + 0)
        global_load_b128 v[132:135], v72, s[6:7] offset:(\db * 64 + 16)
        global_load_b128 v[136:139], v72, s[6:7] offset:(\db * 64 + 32)
        global_load_b128 v[140:143], v72, s[6:7] offset:(\db * 64 + 48)
        s_waitcnt vmcnt(0)
        Q4_I8_PACK v[80 + \db * 4 + 0], v128, v129, v130, v131, v126, v124, v125
        Q4_I8_PACK v[80 + \db * 4 + 1], v132, v133, v134, v135, v126, v124, v125
        Q4_I8_PACK v[80 + \db * 4 + 2], v136, v137, v138, v139, v126, v124, v125
        Q4_I8_PACK v[80 + \db * 4 + 3], v140, v141, v142, v143, v126, v124, v125
    .endr

    s_mov_b32 s26, 0
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lown_ts_done
    s_cmp_ge_u32 s20, 2048
    s_cbranch_scc0 .Lown_ts_done
    s_sub_u32 s26, s20, 2047
.Lown_ts_done:

    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_mov_b32_e32 v[\ob + 0], 0
        v_mov_b32_e32 v[\ob + 1], 0
        v_mov_b32_e32 v[\ob + 2], 0
        v_mov_b32_e32 v[\ob + 3], 0
        v_mov_b32_e32 v[\ob + 4], 0
        v_mov_b32_e32 v[\ob + 5], 0
        v_mov_b32_e32 v[\ob + 6], 0
        v_mov_b32_e32 v[\ob + 7], 0
    .endr
    v_mov_b32_e32 v5, 0xF1000000
    v_mov_b32_e32 v6, 0
    s_mov_b32 s27, 4095
    s_mov_b32 s29, 0xF1000000
    s_mov_b32 s30, 1

    s_cmp_eq_u32 s40, 0
    s_cbranch_scc1 .Lfallback_path

    // ========================================================================
    // FAST 8-WAVE COOPERATIVE INT8-WMMA PATH (s24 = t_blk_start, s28 = t_end)
    // ========================================================================
    v_mul_lo_u32 v2, 144, v1
    v_add_nc_u32_e32 v2, LDS_K_I8, v2

    v_lshlrev_b32_e32 v3, 4, v1

    v_lshlrev_b32_e32 v117, 2, v122
    v_add_nc_u32_e32 v118, LDS_V_SCALE, v117
    v_add_nc_u32_e32 v117, LDS_K_SCALE, v117

    v_lshrrev_b32_e32 v124, 4, v0
    v_and_b32_e32 v125, 15, v0
    v_mul_lo_u32 v7, 144, v124
    v_lshlrev_b32_e32 v126, 3, v125
    v_add_nc_u32_e32 v7, v7, v126
    v_add_nc_u32_e32 v7, LDS_K_I8, v7

    v_lshlrev_b32_e32 v119, 8, v124
    v_lshlrev_b32_e32 v126, 4, v125
    v_add_nc_u32_e32 v119, v119, v126
    v_add_nc_u32_e32 v119, LDS_V_F16, v119

    v_lshlrev_b32_e32 v120, 8, v125
    v_lshlrev_b32_e32 v126, 4, v124
    v_add_nc_u32_e32 v120, v120, v126
    v_add_nc_u32_e32 v120, LDS_V_F16, v120

    v_lshlrev_b32_e32 v121, 7, v124
    v_add_nc_u32_e32 v121, v121, v125

.Lcoop_loop:
    v_lshrrev_b32_e32 v124, 4, v0
    v_add_nc_u32_e32 v124, s24, v124
    v_cmp_ge_u32_e32 vcc_lo, s28, v124
    s_mov_b32 s31, vcc_lo

    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lcoop_nowrap
    v_and_b32_e32 v124, s27, v124
.Lcoop_nowrap:
    v_lshlrev_b32_e32 v124, 9, v124
    v_and_b32_e32 v125, 15, v0
    v_lshlrev_b32_e32 v125, 4, v125
    v_add_nc_u32_e32 v128, v124, v125

    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s28, s19
    s_cbranch_scc0 .Lcoop_load_part

    global_load_b128 v[124:127], v128, s[8:9]
    global_load_b128 v[144:147], v128, s[10:11]
    s_branch .Lcoop_k_quant

.Lcoop_load_part:
    v_mov_b32_e32 v124, 0
    v_mov_b32_e32 v125, 0
    v_mov_b32_e32 v126, 0
    v_mov_b32_e32 v127, 0
    v_mov_b32_e32 v144, 0
    v_mov_b32_e32 v145, 0
    v_mov_b32_e32 v146, 0
    v_mov_b32_e32 v147, 0
    s_and_saveexec_b32 s32, s31
    global_load_b128 v[124:127], v128, s[8:9]
    global_load_b128 v[144:147], v128, s[10:11]
    s_mov_b32 exec_lo, s32

.Lcoop_k_quant:
    s_waitcnt vmcnt(1)
    .irp k, 0, 1, 2, 3
        v_and_b32_e32     v128, s35, v[124 + \k]
        v_lshrrev_b32_e32 v129, 16, v[124 + \k]
        v_cvt_f32_f16_e64 v[132 + \k * 2 + 0], v128
        v_cvt_f32_f16_e64 v[132 + \k * 2 + 1], v129
    .endr

    v_and_b32_e32 v124, s34, v132
    .irp k, 1, 2, 3, 4, 5, 6, 7
        v_and_b32_e32 v125, s34, v[132 + \k]
        v_max_f32_e32 v124, v124, v125
    .endr
    v_max_f32_dpp v124, v124, v124 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v124, v124, v124 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v124, v124, v124 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v124, v124, v124 row_xmask:8 row_mask:0xf bank_mask:0xf

    v_mul_f32_e32 v125, 0x3C010204, v124
    v_rcp_f32_e32 v126, v124
    v_mul_f32_e32 v126, s36, v126
    v_cmp_lt_f32_e32 vcc_lo, 0, v124
    v_cndmask_b32_e32 v126, 0, v126, vcc_lo

    Q4_I8_PACK v128, v132, v133, v134, v135, v126, v127, v130
    Q4_I8_PACK v129, v136, v137, v138, v139, v126, v127, v130
    ds_store_b64 v7, v[128:129]

    v_and_b32_e32 v127, 15, v0
    v_cmp_eq_u32_e32 vcc_lo, 0, v127
    s_and_saveexec_b32 s32, vcc_lo
    v_lshrrev_b32_e32 v127, 4, v0
    v_lshlrev_b32_e32 v127, 2, v127
    ds_store_b32 v127, v125 offset:LDS_K_SCALE
    s_mov_b32 exec_lo, s32

    s_waitcnt lgkmcnt(0)
    s_barrier

    s_cmp_ge_u32 s20, s24
    s_cbranch_scc0 .Lcoop_v_store
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s19, s26
    s_cbranch_scc0 .Lcoop_v_store

    ds_load_b128 v[124:127], v2 offset:0
    ds_load_b128 v[128:131], v2 offset:16
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[80:83], 0 neg_lo:[1,1,0]
    ds_load_b128 v[124:127], v2 offset:32
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[84:87], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[128:131], v2 offset:48
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[88:91], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[124:127], v2 offset:64
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[92:95], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[128:131], v2 offset:80
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[96:99], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[124:127], v2 offset:96
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[100:103], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[128:131], v2 offset:112
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[104:107], v[72:79] neg_lo:[1,1,0]
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[108:111], v[72:79] neg_lo:[1,1,0]

    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_load_b32 v[132 + \r], v117 offset:(\r * 8)
    .endr
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \r], v[72 + \r]
        v_mul_f32_e32 v[132 + \r], v[132 + \r], v116
        v_mul_f32_e32 v[72 + \r], v[72 + \r], v[132 + \r]
    .endr

    s_cmp_ge_u32 s24, s26
    s_cbranch_scc0 .Lcoop_mask
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s20, s19
    s_cbranch_scc1 .Lcoop_softmax

.Lcoop_mask:
    v_add_nc_u32_e32 v138, s24, v122
    v_mov_b32_e32 v137, s29
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_le_u32_e32 vcc_lo, s26, v138
        s_mov_b32 s31, vcc_lo
        v_cmp_ge_u32_e32 vcc_lo, s20, v138
        s_and_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32_e32 v[72 + \r], v137, v[72 + \r], vcc_lo
        .if \r < 7
            v_add_nc_u32_e32 v138, 2, v138
        .endif
    .endr

.Lcoop_softmax:
    ONLINE_SOFTMAX_U8_RESCALE .Lcoop_skip_resc

.Lcoop_v_store:
    s_waitcnt vmcnt(0)
    ds_store_b128 v119, v[144:147]
    s_waitcnt lgkmcnt(0)
    s_barrier

    ds_load_b128 v[124:127], v120
    s_waitcnt lgkmcnt(0)
    .irp k, 0, 1, 2, 3
        v_and_b32_e32     v128, s35, v[124 + \k]
        v_lshrrev_b32_e32 v129, 16, v[124 + \k]
        v_cvt_f32_f16_e64 v[132 + \k * 2 + 0], v128
        v_cvt_f32_f16_e64 v[132 + \k * 2 + 1], v129
    .endr

    v_lshrrev_b32_e32 v140, 4, v0
    v_lshlrev_b32_e32 v140, 5, v140
    v_add_nc_u32_e32  v140, LDS_V_SCALE, v140
    v_and_b32_e32     v141, 15, v0
    v_cmp_eq_u32_e32  vcc_lo, 0, v141
    s_mov_b32         s31, vcc_lo

    .irp d, 0, 1, 2, 3, 4, 5, 6, 7
        v_and_b32_e32 v124, s34, v[132 + \d]
        v_max_f32_dpp v124, v124, v124 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_max_f32_dpp v124, v124, v124 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_max_f32_dpp v124, v124, v124 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_f32_dpp v124, v124, v124 row_xmask:8 row_mask:0xf bank_mask:0xf

        v_mul_f32_e32 v125, 0x38018388, v124
        s_and_saveexec_b32 s32, s31
        ds_store_b32 v140, v125 offset:(\d * 4)
        s_mov_b32 exec_lo, s32

        v_rcp_f32_e32 v126, v124
        v_mul_f32_e32 v126, s36, v126
        v_cmp_lt_f32_e32 vcc_lo, 0, v124
        v_cndmask_b32_e32 v126, 0, v126, vcc_lo

        v_mul_f32_e32 v127, v[132 + \d], v126
        v_rndne_f32_e32 v127, v127
        v_min_f32_e32 v127, s36, v127
        v_max_f32_e32 v127, s37, v127
        v_cvt_i32_f32_e32 v127, v127
        ds_store_b8 v121, v127 offset:(\d * 16)
    .endr

    s_waitcnt lgkmcnt(0)
    s_barrier

    s_cmp_ge_u32 s20, s24
    s_cbranch_scc0 .Lcoop_next_blk
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s19, s26
    s_cbranch_scc0 .Lcoop_next_blk

    WMMA_PV_I8_PAIR 0, 1
    WMMA_PV_I8_PAIR 2, 3
    WMMA_PV_I8_PAIR 4, 5
    WMMA_PV_I8_PAIR 6, 7

.Lcoop_next_blk:
    s_add_u32 s24, s24, 16
    s_cmp_ge_u32 s28, s24
    s_cbranch_scc1 .Lcoop_loop

    s_barrier
    s_branch .Lsplit_epilogue

    // ========================================================================
    // BARRIER-FREE FALLBACK PATH (split_id == 0 only, private 2 KiB LDS/wave)
    // ========================================================================
.Lfallback_path:
    s_lshr_b32 s24, s26, 4
    s_lshl_b32 s24, s24, 4
    s_lshl_b32 s32, s17, 11

    v_lshlrev_b32_e32 v117, 2, v122
    v_add_nc_u32_e32  v117, 1280, v117
    v_add_nc_u32_e32  v117, s32, v117

    v_lshlrev_b32_e32 v118, 2, v122
    v_add_nc_u32_e32  v118, 1024, v118
    v_add_nc_u32_e32  v118, s32, v118

    v_lshlrev_b32_e32 v3, 4, v1
    v_add_nc_u32_e32  v3, s32, v3

.Lfb_loop:
    v_add_nc_u32_e32 v144, s24, v1
    v_cmp_le_u32_e32 vcc_lo, s26, v144
    s_mov_b32 s31, vcc_lo
    v_cmp_ge_u32_e32 vcc_lo, s20, v144
    s_and_b32 s28, vcc_lo, s31
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lfb_nowrap
    v_and_b32_e32 v144, s27, v144
.Lfb_nowrap:
    v_lshlrev_b32_e32 v144, 9, v144

    v_mov_b32_e32 v145, 0
    v_mov_b32_e32 v146, v144
    s_mov_b32 s33, 0
.Lfb_kamax_lp:
    v_mov_b32_e32 v124, 0
    v_mov_b32_e32 v125, 0
    v_mov_b32_e32 v126, 0
    v_mov_b32_e32 v127, 0
    v_mov_b32_e32 v128, 0
    v_mov_b32_e32 v129, 0
    v_mov_b32_e32 v130, 0
    v_mov_b32_e32 v131, 0
    s_and_saveexec_b32 s31, s28
    global_load_b128 v[124:127], v146, s[8:9] offset:0
    global_load_b128 v[128:131], v146, s[8:9] offset:16
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)
    .irp k, 0, 1, 2, 3, 4, 5, 6, 7
        v_and_b32_e32     v132, s35, v[124 + \k]
        v_lshrrev_b32_e32 v133, 16, v[124 + \k]
        v_cvt_f32_f16_e64 v132, v132
        v_cvt_f32_f16_e64 v133, v133
        v_and_b32_e32     v132, s34, v132
        v_and_b32_e32     v133, s34, v133
        v_max_f32_e32     v145, v145, v132
        v_max_f32_e32     v145, v145, v133
    .endr
    v_add_nc_u32_e32 v146, 32, v146
    s_add_u32 s33, s33, 1
    s_cmp_lt_u32 s33, 8
    s_cbranch_scc1 .Lfb_kamax_lp

    v_mul_f32_e32 v132, 0x3C010204, v145
    v_cmp_eq_u32_e32 vcc_lo, 0, v122
    s_and_saveexec_b32 s31, vcc_lo
    v_lshlrev_b32_e32 v133, 2, v1
    v_add_nc_u32_e32  v133, s32, v133
    ds_store_b32 v133, v132 offset:1280
    s_mov_b32 exec_lo, s31

    v_rcp_f32_e32 v146, v145
    v_mul_f32_e32 v146, s36, v146
    v_cmp_lt_f32_e32 vcc_lo, 0, v145
    v_cndmask_b32_e32 v146, 0, v146, vcc_lo

    v_mov_b32_e32 v147, v144
    s_mov_b32 s33, 0
.Lfb_kpass:
    v_mov_b32_e32 v121, v3
    s_mov_b32 s19, 0
.Lfb_kq_lp:
    v_mov_b32_e32 v124, 0
    v_mov_b32_e32 v125, 0
    v_mov_b32_e32 v126, 0
    v_mov_b32_e32 v127, 0
    v_mov_b32_e32 v128, 0
    v_mov_b32_e32 v129, 0
    v_mov_b32_e32 v130, 0
    v_mov_b32_e32 v131, 0
    s_and_saveexec_b32 s31, s28
    global_load_b128 v[124:127], v147, s[8:9] offset:0
    global_load_b128 v[128:131], v147, s[8:9] offset:16
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)
    .irp q, 0, 1, 2, 3
        v_and_b32_e32     v132, s35, v[124 + \q * 2 + 0]
        v_lshrrev_b32_e32 v133, 16, v[124 + \q * 2 + 0]
        v_and_b32_e32     v134, s35, v[124 + \q * 2 + 1]
        v_lshrrev_b32_e32 v135, 16, v[124 + \q * 2 + 1]
        v_cvt_f32_f16_e64 v132, v132
        v_cvt_f32_f16_e64 v133, v133
        v_cvt_f32_f16_e64 v134, v134
        v_cvt_f32_f16_e64 v135, v135
        Q4_I8_PACK v[140 + \q], v132, v133, v134, v135, v146, v136, v137
    .endr
    v_cmp_eq_u32_e32 vcc_lo, 0, v122
    s_and_saveexec_b32 s31, vcc_lo
    ds_store_b128 v121, v[140:143]
    s_mov_b32 exec_lo, s31
    v_add_nc_u32_e32 v147, 32, v147
    v_add_nc_u32_e32 v121, 256, v121
    s_add_u32 s19, s19, 1
    s_cmp_lt_u32 s19, 4
    s_cbranch_scc1 .Lfb_kq_lp
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s33, 0
    s_cbranch_scc0 .Lfb_kwmma_hi
    ds_load_b128 v[124:127], v3 offset:0
    ds_load_b128 v[128:131], v3 offset:256
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[80:83], 0 neg_lo:[1,1,0]
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[84:87], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[124:127], v3 offset:512
    ds_load_b128 v[128:131], v3 offset:768
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[88:91], v[72:79] neg_lo:[1,1,0]
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[92:95], v[72:79] neg_lo:[1,1,0]
    s_mov_b32 s33, 1
    s_branch .Lfb_kpass
.Lfb_kwmma_hi:
    ds_load_b128 v[124:127], v3 offset:0
    ds_load_b128 v[128:131], v3 offset:256
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[96:99], v[72:79] neg_lo:[1,1,0]
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[100:103], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[124:127], v3 offset:512
    ds_load_b128 v[128:131], v3 offset:768
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[104:107], v[72:79] neg_lo:[1,1,0]
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[108:111], v[72:79] neg_lo:[1,1,0]

    s_waitcnt lgkmcnt(0)
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_load_b32 v[132 + \r], v117 offset:(\r * 8)
    .endr
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \r], v[72 + \r]
        v_mul_f32_e32 v[132 + \r], v[132 + \r], v116
        v_mul_f32_e32 v[72 + \r], v[72 + \r], v[132 + \r]
    .endr

    s_cmp_ge_u32 s24, s26
    s_cbranch_scc0 .Lfb_mask
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s20, s19
    s_cbranch_scc1 .Lfb_softmax
.Lfb_mask:
    v_add_nc_u32_e32 v138, s24, v122
    v_mov_b32_e32 v137, s29
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_le_u32_e32 vcc_lo, s26, v138
        s_mov_b32 s31, vcc_lo
        v_cmp_ge_u32_e32 vcc_lo, s20, v138
        s_and_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32_e32 v[72 + \r], v137, v[72 + \r], vcc_lo
        .if \r < 7
            v_add_nc_u32_e32 v138, 2, v138
        .endif
    .endr

.Lfb_softmax:
    ONLINE_SOFTMAX_U8_RESCALE .Lfb_skip_resc

    v_lshlrev_b32_e32 v147, 4, v122
    v_add_nc_u32_e32  v147, v144, v147
    s_mov_b32 s41, 0
.Lfb_vpass:
    v_lshlrev_b32_e32 v121, 7, v122
    v_add_nc_u32_e32  v121, v121, v1
    v_add_nc_u32_e32  v121, s32, v121

    v_lshlrev_b32_e32 v140, 5, v122
    v_add_nc_u32_e32  v140, 1024, v140
    v_add_nc_u32_e32  v140, s32, v140

    s_mov_b32 s19, 0
.Lfb_vq_lp:
    v_mov_b32_e32 v124, 0
    v_mov_b32_e32 v125, 0
    v_mov_b32_e32 v126, 0
    v_mov_b32_e32 v127, 0
    s_and_saveexec_b32 s31, s28
    global_load_b128 v[124:127], v147, s[10:11]
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)
    .irp k, 0, 1, 2, 3
        v_and_b32_e32     v128, s35, v[124 + \k]
        v_lshrrev_b32_e32 v129, 16, v[124 + \k]
        v_cvt_f32_f16_e64 v[132 + \k * 2 + 0], v128
        v_cvt_f32_f16_e64 v[132 + \k * 2 + 1], v129
    .endr

    v_cmp_eq_u32_e32 vcc_lo, 0, v1
    s_mov_b32 s33, vcc_lo
    .irp d, 0, 1, 2, 3, 4, 5, 6, 7
        v_and_b32_e32 v124, s34, v[132 + \d]
        v_max_f32_dpp v124, v124, v124 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_max_f32_dpp v124, v124, v124 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_max_f32_dpp v124, v124, v124 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_f32_dpp v124, v124, v124 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_e32 v125, 0x38018388, v124
        s_and_saveexec_b32 s31, s33
        ds_store_b32 v140, v125 offset:(\d * 4)
        s_mov_b32 exec_lo, s31
        v_rcp_f32_e32 v126, v124
        v_mul_f32_e32 v126, s36, v126
        v_cmp_lt_f32_e32 vcc_lo, 0, v124
        v_cndmask_b32_e32 v126, 0, v126, vcc_lo
        v_mul_f32_e32 v127, v[132 + \d], v126
        v_rndne_f32_e32 v127, v127
        v_min_f32_e32 v127, s36, v127
        v_max_f32_e32 v127, s37, v127
        v_cvt_i32_f32_e32 v127, v127
        ds_store_b8 v121, v127 offset:(\d * 16)
    .endr
    v_add_nc_u32_e32 v147, 32, v147
    v_add_nc_u32_e32 v121, 256, v121
    v_add_nc_u32_e32 v140, 64, v140
    s_add_u32 s19, s19, 1
    s_cmp_lt_u32 s19, 4
    s_cbranch_scc1 .Lfb_vq_lp
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s41, 0
    s_cbranch_scc0 .Lfb_vwmma_hi
    .irp ldb, 0, 1, 2, 3
        ds_load_b128 v[124:127], v3 offset:(\ldb * 256)
        .irp r, 0, 1, 2, 3, 4, 5, 6, 7
            ds_load_b32 v[132 + \r], v118 offset:(\ldb * 64 + \r * 8)
        .endr
        s_waitcnt lgkmcnt(0)
        v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[112:115], 0 neg_lo:[1,0,0]
        .irp r, 0, 1, 2, 3, 4, 5, 6, 7
            v_cvt_f32_i32_e32 v[72 + \r], v[72 + \r]
            v_fmac_f32_e32 v[8 + \ldb * 8 + \r], v[132 + \r], v[72 + \r]
        .endr
    .endr
    s_mov_b32 s41, 1
    s_branch .Lfb_vpass
.Lfb_vwmma_hi:
    .irp ldb, 0, 1, 2, 3
        ds_load_b128 v[124:127], v3 offset:(\ldb * 256)
        .irp r, 0, 1, 2, 3, 4, 5, 6, 7
            ds_load_b32 v[132 + \r], v118 offset:(\ldb * 64 + \r * 8)
        .endr
        s_waitcnt lgkmcnt(0)
        v_wmma_i32_16x16x16_iu8 v[72:79], v[124:127], v[112:115], 0 neg_lo:[1,0,0]
        .irp r, 0, 1, 2, 3, 4, 5, 6, 7
            v_cvt_f32_i32_e32 v[72 + \r], v[72 + \r]
            v_fmac_f32_e32 v[40 + \ldb * 8 + \r], v[132 + \r], v[72 + \r]
        .endr
    .endr

    s_add_u32 s24, s24, 16
    s_cmp_ge_u32 s20, s24
    s_cbranch_scc1 .Lfb_loop

    // ========================================================================
    // SPLIT-KV EPILOGUE: store (m, l) to ml_part + unnormalized O to O_part
    // ========================================================================
.Lsplit_epilogue:
    v_and_b32_e32     v124, 31, v0
    v_lshlrev_b32_e32 v125, 3, v124
    v_cmp_gt_u32_e32  vcc_lo, 16, v124
    s_and_saveexec_b32 s32, vcc_lo
    global_store_b32  v125, v5, s[58:59] offset:0
    global_store_b32  v125, v6, s[58:59] offset:4
    s_mov_b32 exec_lo, s32

    s_cmp_eq_u32 s30, 0
    s_cbranch_scc1 .Lstore_o_part
    s_endpgm

.Lstore_empty_ml:
    v_and_b32_e32     v124, 31, v0
    v_lshlrev_b32_e32 v125, 3, v124
    v_mov_b32_e32     v5, 0xF1000000
    v_mov_b32_e32     v6, 0
    v_cmp_gt_u32_e32  vcc_lo, 16, v124
    s_and_saveexec_b32 s32, vcc_lo
    global_store_b32  v125, v5, s[58:59] offset:0
    global_store_b32  v125, v6, s[58:59] offset:4
    s_mov_b32 exec_lo, s32
    s_endpgm

.Lstore_o_part:
    s_lshl_b32        s28, s17, 11
    v_lshlrev_b32_e32 v2, 2, v124
    v_lshrrev_b32_e32 v125, 4, v124
    v_lshlrev_b32_e32 v138, 7, v1
    v_lshlrev_b32_e32 v139, 2, v125
    v_add_nc_u32_e32  v138, v138, v139
    v_add_nc_u32_e32  v138, s28, v138

    s_mov_b32 s29, 128
    s_mov_b32 s30, 512
    s_mov_b32 s40, 0
.Lso_ch_lp:
    s_cmp_eq_u32 s40, 0
    s_cbranch_scc0 .Lso_chk1
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v138, v[8 + \r]  offset:(\r * 8)
        ds_store_b32 v138, v[16 + \r] offset:(64 + \r * 8)
    .endr
    s_branch .Lso_st_done
.Lso_chk1:
    s_cmp_eq_u32 s40, 1
    s_cbranch_scc0 .Lso_chk2
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v138, v[24 + \r] offset:(\r * 8)
        ds_store_b32 v138, v[32 + \r] offset:(64 + \r * 8)
    .endr
    s_branch .Lso_st_done
.Lso_chk2:
    s_cmp_eq_u32 s40, 2
    s_cbranch_scc0 .Lso_chk3
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v138, v[40 + \r] offset:(\r * 8)
        ds_store_b32 v138, v[48 + \r] offset:(64 + \r * 8)
    .endr
    s_branch .Lso_st_done
.Lso_chk3:
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v138, v[56 + \r] offset:(\r * 8)
        ds_store_b32 v138, v[64 + \r] offset:(64 + \r * 8)
    .endr
.Lso_st_done:
    s_waitcnt lgkmcnt(0)

    v_add_nc_u32_e32 v7, s28, v2
    s_lshl_b32 s24, s40, 7
    s_add_u32  s24, s4, s24
    s_addc_u32 s25, s5, 0
    s_mov_b32  s26, 0
.Loch_lp:
    ds_load_b32 v134, v7
    s_waitcnt lgkmcnt(0)
    global_store_b32 v2, v134, s[24:25]
    v_add_nc_u32_e32 v7, s29, v7
    s_add_u32  s24, s24, s30
    s_addc_u32 s25, s25, 0
    s_add_u32  s26, s26, 1
    s_cmp_lt_u32 s26, 16
    s_cbranch_scc1 .Loch_lp

    s_add_u32 s40, s40, 1
    s_cmp_lt_u32 s40, 4
    s_cbranch_scc1 .Lso_ch_lp

    s_endpgm
.size k_gqa_splitkv_s1_i8, .-k_gqa_splitkv_s1_i8

.rodata
.p2align 6
.amdhsa_kernel k_gqa_splitkv_s1_i8
    .amdhsa_group_segment_fixed_size 16384
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 64
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_next_free_vgpr 152
    .amdhsa_next_free_sgpr 72
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
.end_amdhsa_kernel
