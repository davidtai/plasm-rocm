// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// gfx1151/k_dsv41_wmma_i8_gemm.s - Native RDNA3.5 (gfx1151) Peak-TOPS INT8
// WMMA GEMM v4 (BM=64 x BN=128 x BK=128, 4 Waves/WG = 2x2 Wave Grid!)
//
// Exact 144B kernarg ABI match to gfx1201 k_dsv41_wmma_i8_gemm.asm!
// Launch: block_x = 128 (4 Wave32s),
//         grid_x  = (U * G * (N/128) * max_bm) * 128,
//         lds_bytes = 24576, VGPRs = 224 (4 WGs/WGP = 4 waves/SIMD!)
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_dsv41_wmma_i8_gemm
.p2align 8
.type k_dsv41_wmma_i8_gemm,@function

// Staggered 0-bank-conflict ds_load_b128 + 8x RDNA3.5 INT8 WMMA per kt!
.macro G11V4_KT kt
    ds_load_b128         v[144:147], v2 offset:(0    + \kt * 256)
    ds_load_b128         v[160:163], v[136 + \kt] offset:0
    ds_load_b128         v[148:151], v2 offset:(2048 + \kt * 256)
    ds_load_b128         v[152:155], v2 offset:(4096 + \kt * 256)
    ds_load_b128         v[156:159], v2 offset:(6144 + \kt * 256)
    ds_load_b128         v[164:167], v[136 + \kt] offset:2048
    s_waitcnt            lgkmcnt(4)
    .if \kt == 0
        v_wmma_i32_16x16x16_iu8 v[72:79],   v[144:147], v[160:163], 0 neg_lo:[1,1,0]
        s_waitcnt        lgkmcnt(3)
        v_wmma_i32_16x16x16_iu8 v[80:87],   v[148:151], v[160:163], 0 neg_lo:[1,1,0]
        s_waitcnt        lgkmcnt(2)
        v_wmma_i32_16x16x16_iu8 v[88:95],   v[152:155], v[160:163], 0 neg_lo:[1,1,0]
        s_waitcnt        lgkmcnt(1)
        v_wmma_i32_16x16x16_iu8 v[96:103],  v[156:159], v[160:163], 0 neg_lo:[1,1,0]
        s_waitcnt        lgkmcnt(0)
        v_wmma_i32_16x16x16_iu8 v[104:111], v[144:147], v[164:167], 0 neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[148:151], v[164:167], 0 neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[152:155], v[164:167], 0 neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[156:159], v[164:167], 0 neg_lo:[1,1,0]
    .else
        v_wmma_i32_16x16x16_iu8 v[72:79],   v[144:147], v[160:163], v[72:79]   neg_lo:[1,1,0]
        s_waitcnt        lgkmcnt(3)
        v_wmma_i32_16x16x16_iu8 v[80:87],   v[148:151], v[160:163], v[80:87]   neg_lo:[1,1,0]
        s_waitcnt        lgkmcnt(2)
        v_wmma_i32_16x16x16_iu8 v[88:95],   v[152:155], v[160:163], v[88:95]   neg_lo:[1,1,0]
        s_waitcnt        lgkmcnt(1)
        v_wmma_i32_16x16x16_iu8 v[96:103],  v[156:159], v[160:163], v[96:103]  neg_lo:[1,1,0]
        s_waitcnt        lgkmcnt(0)
        v_wmma_i32_16x16x16_iu8 v[104:111], v[144:147], v[164:167], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[148:151], v[164:167], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[152:155], v[164:167], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[156:159], v[164:167], v[128:135] neg_lo:[1,1,0]
    .endif
.endm

// Fold 8 f32-converted accumulators using ws_base (even) and xs in v202/v203 (bank 2/3)
.macro G11V4_FOLD_TILE acc_base, i32_base, ws_base
    .irp t, 0, 1, 2, 3
        v_dual_mul_f32   v200, v202, v[\ws_base + 2 * \t] :: v_dual_mul_f32 v201, v203, v[\ws_base + 2 * \t + 1]
        v_dual_fmac_f32  v[\acc_base + 2 * \t], v200, v[\i32_base + 2 * \t] :: v_dual_fmac_f32 v[\acc_base + 2 * \t + 1], v201, v[\i32_base + 2 * \t + 1]
    .endr
.endm

.macro G11V4_PREF_WX lbl
    global_load_b128     v[168:171], v3, s[6:7]
    global_load_b128     v[172:175], v3, s[6:7] offset:2048
    s_add_u32            s6,  s6,  4096
    s_addc_u32           s7,  s7,  0
    global_load_b128     v[176:179], v3, s[6:7]
    global_load_b128     v[180:183], v3, s[6:7] offset:2048
    s_add_u32            s6,  s6,  4096
    s_addc_u32           s7,  s7,  0
    global_load_b128     v[184:187], v3, s[6:7]
    global_load_b128     v[188:191], v3, s[6:7] offset:2048
    s_add_u32            s6,  s6,  4096
    s_addc_u32           s7,  s7,  0
    global_load_b128     v[192:195], v3, s[6:7]
    global_load_b128     v[196:199], v3, s[6:7] offset:2048
    s_add_u32            s6,  s6,  s50
    s_addc_u32           s7,  s7,  0

    s_cmp_eq_u32         s43, 64
    s_cbranch_scc0       .Lxpart_\lbl
    global_load_b128     v[200:203], v4,   s[10:11]
    global_load_b128     v[204:207], v5,   s[10:11]
    global_load_b128     v[208:211], v216, s[10:11]
    global_load_b128     v[212:215], v217, s[10:11]
    s_branch             .Lxadv_\lbl
.Lxpart_\lbl:
    .irp r, 200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215
        v_mov_b32_e32    v\r, 0
    .endr
    s_and_saveexec_b32   s46, s54
    global_load_b128     v[200:203], v4,   s[10:11]
    s_mov_b32            exec_lo, s46
    s_and_saveexec_b32   s46, s55
    global_load_b128     v[204:207], v5,   s[10:11]
    s_mov_b32            exec_lo, s46
    s_and_saveexec_b32   s46, s58
    global_load_b128     v[208:211], v216, s[10:11]
    s_mov_b32            exec_lo, s46
    s_and_saveexec_b32   s46, s59
    global_load_b128     v[212:215], v217, s[10:11]
    s_mov_b32            exec_lo, s46
.Lxadv_\lbl:
    s_add_u32            s10, s10, s53
    s_addc_u32           s11, s11, 0
.endm

// Register-only 128-point FWHT on v[80:83], scratch v[88:94], v1=lane, v79=(lane^16)*4
.macro G11V4_EP_FWHT_DPP dpp_op, bit_mask
    v_mov_b32_dpp        v88, v80 \dpp_op row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v89, v81 \dpp_op row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v90, v82 \dpp_op row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v91, v83 \dpp_op row_mask:0xf bank_mask:0xf
    v_and_b32_e32        v94, \bit_mask, v1
    v_cmp_ne_u32_e32     vcc_lo, 0, v94
    v_add_f32_e32        v92, v80, v88
    v_sub_f32_e32        v93, v88, v80
    v_cndmask_b32_e32    v80, v92, v93, vcc_lo
    v_add_f32_e32        v92, v81, v89
    v_sub_f32_e32        v93, v89, v81
    v_cndmask_b32_e32    v81, v92, v93, vcc_lo
    v_add_f32_e32        v92, v82, v90
    v_sub_f32_e32        v93, v90, v82
    v_cndmask_b32_e32    v82, v92, v93, vcc_lo
    v_add_f32_e32        v92, v83, v91
    v_sub_f32_e32        v93, v91, v83
    v_cndmask_b32_e32    v83, v92, v93, vcc_lo
.endm

.macro G11V4_EP_FWHT128
    v_add_f32_e32        v88, v80, v81
    v_sub_f32_e32        v89, v80, v81
    v_add_f32_e32        v90, v82, v83
    v_sub_f32_e32        v91, v82, v83
    v_add_f32_e32        v80, v88, v90
    v_add_f32_e32        v81, v89, v91
    v_sub_f32_e32        v82, v88, v90
    v_sub_f32_e32        v83, v89, v91
    G11V4_EP_FWHT_DPP    "quad_perm:[1,0,3,2]", 1
    G11V4_EP_FWHT_DPP    "quad_perm:[2,3,0,1]", 2
    G11V4_EP_FWHT_DPP    "row_xmask:4",         4
    G11V4_EP_FWHT_DPP    "row_xmask:8",         8
    ds_bpermute_b32      v88, v79, v80
    ds_bpermute_b32      v89, v79, v81
    ds_bpermute_b32      v90, v79, v82
    ds_bpermute_b32      v91, v79, v83
    s_waitcnt            lgkmcnt(0)
    v_and_b32_e32        v94, 16, v1
    v_cmp_ne_u32_e32     vcc_lo, 0, v94
    v_add_f32_e32        v92, v80, v88
    v_sub_f32_e32        v93, v88, v80
    v_cndmask_b32_e32    v80, v92, v93, vcc_lo
    v_add_f32_e32        v92, v81, v89
    v_sub_f32_e32        v93, v89, v81
    v_cndmask_b32_e32    v81, v92, v93, vcc_lo
    v_add_f32_e32        v92, v82, v90
    v_sub_f32_e32        v93, v90, v82
    v_cndmask_b32_e32    v82, v92, v93, vcc_lo
    v_add_f32_e32        v92, v83, v91
    v_sub_f32_e32        v93, v91, v83
    v_cndmask_b32_e32    v83, v92, v93, vcc_lo
.endm

k_dsv41_wmma_i8_gemm:
    s_load_b256          s[4:11],  s[0:1], 0x0
    s_load_b128          s[12:15], s[0:1], 0x20
    s_load_b256          s[20:27], s[0:1], 0x58
    s_load_b128          s[28:31], s[0:1], 0x78
    s_waitcnt            lgkmcnt(0)

    s_cmp_eq_u32         s23, 0
    s_cbranch_scc0       .Lhave_G
    s_mov_b32            s23, 1
.Lhave_G:
    s_cmp_eq_u32         s24, 0
    s_cbranch_scc0       .Lhave_U
    s_mov_b32            s24, 1
.Lhave_U:
    s_cmp_eq_u32         s25, 0
    s_cbranch_scc0       .Lhave_mbm
    s_add_u32            s25, s22, 63
    s_lshr_b32           s25, s25, 6
.Lhave_mbm:
    s_cmp_eq_u32         s26, 0
    s_cbranch_scc0       .Lhave_yrs
    s_lshl_b32           s26, s20, 2
.Lhave_yrs:

    v_cvt_f32_u32_e32    v10, s25
    v_rcp_f32_e32        v10, v10
    v_cvt_f32_u32_e32    v11, s2
    v_mul_f32_e32        v10, v11, v10
    v_cvt_i32_f32_e32    v10, v10
    v_readfirstlane_b32  s32, v10
    s_mul_i32            s34, s32, s25
.Ldiv_bm_dec:
    s_cmp_ge_u32         s2, s34
    s_cbranch_scc1       .Ldiv_bm_ok
    s_sub_u32            s32, s32, 1
    s_sub_u32            s34, s34, s25
    s_branch             .Ldiv_bm_dec
.Ldiv_bm_ok:
    s_sub_u32            s33, s2, s34
.Ldiv_bm_inc:
    s_cmp_ge_u32         s33, s25
    s_cbranch_scc0       .Ldiv_bm_done
    s_add_u32            s32, s32, 1
    s_sub_u32            s33, s33, s25
    s_branch             .Ldiv_bm_inc
.Ldiv_bm_done:

    s_lshr_b32           s36, s20, 7
    v_cvt_f32_u32_e32    v10, s36
    v_rcp_f32_e32        v10, v10
    v_cvt_f32_u32_e32    v11, s32
    v_mul_f32_e32        v10, v11, v10
    v_cvt_i32_f32_e32    v10, v10
    v_readfirstlane_b32  s34, v10
    s_mul_i32            s37, s34, s36
.Ldiv_nb_dec:
    s_cmp_ge_u32         s32, s37
    s_cbranch_scc1       .Ldiv_nb_ok
    s_sub_u32            s34, s34, 1
    s_sub_u32            s37, s37, s36
    s_branch             .Ldiv_nb_dec
.Ldiv_nb_ok:
    s_sub_u32            s35, s32, s37
.Ldiv_nb_inc:
    s_cmp_ge_u32         s35, s36
    s_cbranch_scc0       .Ldiv_nb_done
    s_add_u32            s34, s34, 1
    s_sub_u32            s35, s35, s36
    s_branch             .Ldiv_nb_inc
.Ldiv_nb_done:

    s_bitcmp1_b32        s29, 0
    s_cbranch_scc1       .Lmoe_meta

    s_mov_b32            s41, 0
    s_mov_b32            s40, s34
    s_mov_b32            s38, s22
    s_mov_b32            s39, 0
    s_branch             .Lmeta_ready

.Lmoe_meta:
    s_mov_b32            s41, s34
    s_mov_b32            s40, 0
    s_load_b128          s[44:47], s[0:1], 0x38
    s_waitcnt            lgkmcnt(0)
    s_lshl_b32           s48, s41, 2
    s_add_u32            s44, s44, s48
    s_addc_u32           s45, s45, 0
    s_add_u32            s46, s46, s48
    s_addc_u32           s47, s47, 0
    s_load_b32           s38, s[44:45], 0x0
    s_load_b32           s39, s[46:47], 0x0
    s_waitcnt            lgkmcnt(0)

.Lmeta_ready:
    s_lshl_b32           s42, s33, 6
    s_cmp_lt_u32         s42, s38
    s_cbranch_scc0       .Lexit

    s_sub_u32            s43, s38, s42
    s_cmp_lt_u32         s43, 64
    s_cbranch_scc1       .Ltok_ok
    s_mov_b32            s43, 64
.Ltok_ok:

    // 2 x 2 wave grid (4 waves/WG): wm = wave >> 1 (0..1), wn = wave & 1 (0..1)
    v_and_b32_e32        v1, 31, v0
    v_lshrrev_b32_e32    v10, 5, v0
    v_readfirstlane_b32  s16, v10
    s_lshr_b32           s17, s16, 1
    s_and_b32            s18, s16, 1
    s_lshr_b32           s19, s21, 7

    s_mul_i32            s44, s20, s21
    s_mul_hi_u32         s45, s34, s44
    s_mul_i32            s44, s34, s44
    s_lshl_b32           s46, s35, 14
    s_add_u32            s44, s44, s46
    s_addc_u32           s45, s45, 0
    s_add_u32            s6,  s6,  s44
    s_addc_u32           s7,  s7,  s45

    s_mul_i32            s44, s19, s20
    s_mul_i32            s44, s34, s44
    s_lshl_b32           s46, s35, 7
    s_lshl_b32           s47, s18, 6
    s_add_u32            s44, s44, s46
    s_add_u32            s44, s44, s47
    s_lshl_b32           s46, s44, 2
    s_lshr_b32           s47, s44, 30
    s_add_u32            s8,  s8,  s46
    s_addc_u32           s9,  s9,  s47

    s_add_u32            s48, s39, s42

    s_mul_i32            s44, s40, s22
    s_add_u32            s44, s44, s48
    s_mul_hi_u32         s45, s44, s21
    s_mul_i32            s44, s44, s21
    s_add_u32            s10, s10, s44
    s_addc_u32           s11, s11, s45

    s_mul_i32            s44, s19, s22
    s_mul_i32            s44, s40, s44
    s_add_u32            s44, s44, s48
    s_lshl_b32           s46, s44, 2
    s_lshr_b32           s47, s44, 30
    s_add_u32            s12, s12, s46
    s_addc_u32           s13, s13, s47

    s_lshl_b32           s50, s20, 7
    s_sub_u32            s50, s50, 12288
    s_lshl_b32           s51, s20, 2
    s_lshl_b32           s52, s22, 2
    s_mov_b32            s53, 128

    // Static VGPR offsets
    v_lshlrev_b32_e32    v3,  4, v0                 // v3 = tid * 16 (128*16=2048B/pass)
    v_and_b32_e32        v10, 15, v1                // r = lane & 15
    v_lshrrev_b32_e32    v11, 4,  v1                // h = lane >> 4
    s_lshl_b32           s44, s18, 13               // wn * 8192
    v_lshlrev_b32_e32    v2,  4,  v10               // r * 16
    v_add_nc_u32_e32     v2,  s44, v2
    v_lshlrev_b32_e32    v7,  2,  v1                // v7 = lane * 4
    v_lshlrev_b32_e32    v223, 2, v11               // v223 = (lane >> 4) * 4

    // Cooperative X_i8 loads (128 threads = 16 rows x 8 chunks x 4 passes = 64 rows)
    v_lshrrev_b32_e32    v13, 3, v0
    v_and_b32_e32        v14, 7, v0
    v_mul_lo_u32         v4,  v13, s21
    v_lshlrev_b32_e32    v15, 4, v14
    v_add_nc_u32_e32     v4,  v4, v15
    s_lshl_b32           s44, s21, 4                // 16 * K
    v_add_nc_u32_e32     v5,   s44, v4
    v_add_nc_u32_e32     v216, s44, v5
    v_add_nc_u32_e32     v217, s44, v216

    v_cmp_gt_u32_e32     vcc_lo, s43, v13
    s_mov_b32            s54, vcc_lo
    v_add_nc_u32_e32     v15, 16, v13
    v_cmp_gt_u32_e32     vcc_lo, s43, v15
    s_mov_b32            s55, vcc_lo
    v_add_nc_u32_e32     v15, 32, v13
    v_cmp_gt_u32_e32     vcc_lo, s43, v15
    s_mov_b32            s58, vcc_lo
    v_add_nc_u32_e32     v15, 48, v13
    v_cmp_gt_u32_e32     vcc_lo, s43, v15
    s_mov_b32            s59, vcc_lo

    // v6 = v_xst = 16384 + row0*128 + ((c ^ (row0 & 7)) * 16)
    v_and_b32_e32        v15, 7, v13
    v_xor_b32_e32        v15, v14, v15
    v_lshlrev_b32_e32    v15, 4, v15
    v_lshlrev_b32_e32    v6,  7, v13
    v_add_nc_u32_e32     v6,  v6, v15
    s_mov_b32            s44, 16384
    v_add_nc_u32_e32     v6,  s44, v6

    // 8 XOR-swizzled LDS read offsets for X_i8: v[136..143]
    s_lshl_b32           s45, s17, 12
    s_add_u32            s45, s45, s44
    v_lshlrev_b32_e32    v13, 7, v10
    v_add_nc_u32_e32     v13, s45, v13
    v_and_b32_e32        v14, 7, v10
    .irp k, 0, 1, 2, 3, 4, 5, 6, 7
        v_xor_b32_e32        v[136 + \k], \k, v14
        v_lshlrev_b32_e32    v[136 + \k], 4, v[136 + \k]
        v_add_nc_u32_e32     v[136 + \k], v13, v[136 + \k]
    .endr

    // Clamped x_scale offsets: v218 (M-tile 0), v0 (M-tile 1)
    s_sub_u32            s44, s43, 1
    s_lshl_b32           s45, s17, 5
    v_add_nc_u32_e32     v218, s45, v10
    v_min_u32_e32        v218, s44, v218
    v_lshlrev_b32_e32    v218, 2, v218
    s_add_u32            s45, s45, 16
    v_add_nc_u32_e32     v0, s45, v10
    v_min_u32_e32        v0, s44, v0
    v_lshlrev_b32_e32    v0, 2, v0

    // Zero 64 FP32 accumulators v[8..71]
    .irp r, 8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39
        v_mov_b32_e32    v\r, 0
    .endr
    .irp r, 40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71
        v_mov_b32_e32    v\r, 0
    .endr

    // Prologue: Load kb = 0 (24 KiB) into LDS
    G11V4_PREF_WX        pro
    s_waitcnt            vmcnt(0)
    ds_store_b128        v3, v[168:171] offset:0
    ds_store_b128        v3, v[172:175] offset:2048
    ds_store_b128        v3, v[176:179] offset:4096
    ds_store_b128        v3, v[180:183] offset:6144
    ds_store_b128        v3, v[184:187] offset:8192
    ds_store_b128        v3, v[188:191] offset:10240
    ds_store_b128        v3, v[192:195] offset:12288
    ds_store_b128        v3, v[196:199] offset:14336
    ds_store_b128        v6, v[200:203] offset:0
    ds_store_b128        v6, v[204:207] offset:2048
    ds_store_b128        v6, v[208:211] offset:4096
    ds_store_b128        v6, v[212:215] offset:6144
    s_waitcnt            lgkmcnt(0)
    s_barrier

    s_mov_b32            s56, 0

.Lkb_loop:
    // Load x_scale[kb] (v219, v220) + w_scale[kb] (v221, v222) + prefetch kb+1 (24 KiB)
    global_load_b32      v219, v218, s[12:13]
    global_load_b32      v220, v0,   s[12:13]
    global_load_b32      v221, v7,   s[8:9]
    global_load_b32      v222, v7,   s[8:9] offset:128
    s_add_u32            s12,  s12,  s52
    s_addc_u32           s13,  s13,  0
    s_add_u32            s8,   s8,   s51
    s_addc_u32           s9,   s9,   0

    s_add_u32            s57, s56, 1
    s_cmp_lt_u32         s57, s19
    s_cbranch_scc0       .Lno_next_pf
    G11V4_PREF_WX        lp
.Lno_next_pf:

    // 8 K-steps x 8 WMMAs = 64 peak-TOPS RDNA3.5 INT8 WMMAs!
    G11V4_KT             0
    G11V4_KT             1
    G11V4_KT             2
    G11V4_KT             3
    G11V4_KT             4
    G11V4_KT             5
    G11V4_KT             6
    G11V4_KT             7

    s_waitcnt            vmcnt(0)
    s_cmp_lt_u32         s57, s19
    s_cbranch_scc0       .Lskip_lds_st
    s_barrier
    ds_store_b128        v3, v[168:171] offset:0
    ds_store_b128        v3, v[172:175] offset:2048
    ds_store_b128        v3, v[176:179] offset:4096
    ds_store_b128        v3, v[180:183] offset:6144
    ds_store_b128        v3, v[184:187] offset:8192
    ds_store_b128        v3, v[188:191] offset:10240
    ds_store_b128        v3, v[192:195] offset:12288
    ds_store_b128        v3, v[196:199] offset:14336
    ds_store_b128        v6, v[200:203] offset:0
    ds_store_b128        v6, v[204:207] offset:2048
    ds_store_b128        v6, v[208:211] offset:4096
    ds_store_b128        v6, v[212:215] offset:6144
.Lskip_lds_st:

    // Gather N0..N2 w_scale into dead A/B v[144..167] overlapped with ds_store + 64 cvts!
    v_mov_b32_e32        v204, v223
    .irp t, 0,1,2,3,4,5,6,7
        .if \t > 0
            v_add_nc_u32_e32 v204, 8, v204
        .endif
        ds_bpermute_b32  v[144 + \t], v204, v221
        ds_bpermute_b32  v[160 + \t], v204, v222
    .endr
    .irp t, 0,1,2,3,4,5,6,7
        v_add_nc_u32_e32 v204, 8, v204
        ds_bpermute_b32  v[152 + \t], v204, v221
    .endr

    // Convert all 64 i32 accumulators -> f32 overlapped with 12x ds_store_b128 + 24x bpermute!
    .irp r, 72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103
        v_cvt_f32_i32_e32 v\r, v\r
    .endr
    .irp r, 104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,134,135
        v_cvt_f32_i32_e32 v\r, v\r
    .endr

    // Wait ds_store_b128 + N0..N2 bpermute -> v[168..215] 100% SAFE!
    s_waitcnt            lgkmcnt(0)

    // Gather N3 w_scale into v[168..175] overlapped with folding N0..N2!
    v_add_nc_u32_e32     v204, 64, v223
    .irp t, 0,1,2,3,4,5,6,7
        .if \t > 0
            v_add_nc_u32_e32 v204, 8, v204
        .endif
        ds_bpermute_b32  v[168 + \t], v204, v222
    .endr

    v_mov_b32_e32        v202, v219
    v_mov_b32_e32        v203, v219
    G11V4_FOLD_TILE      8,  72,  144
    G11V4_FOLD_TILE      16, 80,  152
    G11V4_FOLD_TILE      24, 88,  160

    v_mov_b32_e32        v202, v220
    v_mov_b32_e32        v203, v220
    G11V4_FOLD_TILE      40, 104, 144
    G11V4_FOLD_TILE      48, 112, 152
    G11V4_FOLD_TILE      56, 120, 160

    s_waitcnt            lgkmcnt(0)
    G11V4_FOLD_TILE      64, 128, 168
    v_mov_b32_e32        v202, v219
    v_mov_b32_e32        v203, v219
    G11V4_FOLD_TILE      32, 96,  168

    s_mov_b32            s56, s57
    s_cmp_lt_u32         s56, s19
    s_cbranch_scc0       .Lepilogue

    s_barrier
    s_branch             .Lkb_loop

.Lepilogue:
    s_barrier

    s_bitcmp1_b32        s29, 3
    s_cbranch_scc1       .Lep_skip_svh

    s_bitcmp1_b32        s29, 0
    s_cbranch_scc0       .Lep_svh_direct
    s_lshl_b32           s44, s41, 3
    s_add_u32            s46, s14, s44
    s_addc_u32           s47, s15, 0
    s_load_b64           s[14:15], s[46:47], 0x0
    s_waitcnt            lgkmcnt(0)
    s_branch             .Lep_svh_nb
.Lep_svh_direct:
    s_lshl_b32           s44, s20, 1
    s_mul_i32            s46, s40, s44
    s_mul_hi_u32         s47, s40, s44
    s_add_u32            s14, s14, s46
    s_addc_u32           s15, s15, s47
.Lep_svh_nb:
    s_lshl_b32           s44, s35, 8
    s_add_u32            s14, s14, s44
    s_addc_u32           s15, s15, 0

    v_lshlrev_b32_e32    v80, 3, v1
    global_load_b64      v[84:85], v80, s[14:15]
    s_waitcnt            vmcnt(0)
    v_lshrrev_b32_e32    v86, 16, v84
    v_lshrrev_b32_e32    v87, 16, v85
    v_cvt_f32_f16_e32    v84, v84.l
    v_cvt_f32_f16_e32    v80, v86.l
    v_cvt_f32_f16_e32    v86, v85.l
    v_mov_b32_e32        v85, v80
    v_cvt_f32_f16_e32    v87, v87.l
    s_mov_b32            s44, 0x3DB504F3
    v_mul_f32_e32        v84, s44, v84
    v_mul_f32_e32        v85, s44, v85
    v_mul_f32_e32        v86, s44, v86
    v_mul_f32_e32        v87, s44, v87
.Lep_skip_svh:

    s_load_b64           s[58:59], s[0:1], 0x30
    s_load_b128          s[60:63], s[0:1], 0x48
    s_waitcnt            lgkmcnt(0)

    s_lshr_b32           s64, s29, 1
    s_and_b32            s64, s64, 3

    s_mul_i32            s44, s40, s27
    s_mul_hi_u32         s45, s40, s27
    s_add_u32            s4,  s4,  s44
    s_addc_u32           s5,  s5,  s45
    s_lshl_b32           s44, s35, 9
    s_add_u32            s4,  s4,  s44
    s_addc_u32           s5,  s5,  0

    // RDNA3.5 epilogue LDS store addr: (wm*16 + (lane&15))*512 + wn*256 + (lane>>4)*4
    v_and_b32_e32        v76, 15, v1
    s_lshl_b32           s44, s17, 4
    v_add_nc_u32_e32     v76, s44, v76
    v_lshlrev_b32_e32    v76, 9, v76
    s_lshl_b32           s44, s18, 8
    v_add_nc_u32_e32     v76, s44, v76
    v_add_nc_u32_e32     v76, v76, v223

    v_lshlrev_b32_e32    v77, 4, v1
    s_lshl_b32           s44, s16, 9
    v_add_nc_u32_e32     v78, s44, v77
    v_xor_b32_e32        v79, 16, v1
    v_lshlrev_b32_e32    v79, 2, v79

.macro G11V4_EP_FINISH_ROW lds_off
    s_cmp_lt_u32         s49, s43
    s_cbranch_scc0       .Lskip_row_\@

    ds_load_b128         v[80:83], v78 offset:\lds_off
    s_waitcnt            lgkmcnt(0)

    s_bitcmp1_b32        s29, 3
    s_cbranch_scc1       .Lno_fwht_\@
    G11V4_EP_FWHT128
    v_mul_f32_e32        v80, v80, v84
    v_mul_f32_e32        v81, v81, v85
    v_mul_f32_e32        v82, v82, v86
    v_mul_f32_e32        v83, v83, v87
.Lno_fwht_\@:

    s_add_u32            s50, s48, s49

    s_cmp_eq_u32         s64, 2
    s_cbranch_scc0       .Lchk_ep1_\@

    s_mul_i32            s44, s50, s26
    s_mul_hi_u32         s45, s50, s26
    s_lshl_b32           s46, s35, 9
    s_add_u32            s44, s44, s46
    s_addc_u32           s45, s45, 0
    s_add_u32            s46, s58, s44
    s_addc_u32           s47, s59, s45
    global_load_b128     v[96:99], v77, s[46:47]
    s_waitcnt            vmcnt(0)

    s_cmp_eq_u32         s30, 0
    s_cbranch_scc1       .Lsw_noclamp_\@
    s_bitcmp1_b32        s30, 31
    s_cbranch_scc1       .Lsw_noclamp_\@
    s_xor_b32            s44, s30, 0x80000000
    v_min_f32_e32        v96, s30, v96
    v_min_f32_e32        v97, s30, v97
    v_min_f32_e32        v98, s30, v98
    v_min_f32_e32        v99, s30, v99
    v_min_f32_e32        v80, s30, v80
    v_min_f32_e32        v81, s30, v81
    v_min_f32_e32        v82, s30, v82
    v_min_f32_e32        v83, s30, v83
    v_max_f32_e32        v80, s44, v80
    v_max_f32_e32        v81, s44, v81
    v_max_f32_e32        v82, s44, v82
    v_max_f32_e32        v83, s44, v83
.Lsw_noclamp_\@:
    s_mov_b32            s44, 0xBFB8AA3B
    .irp c, 0, 1, 2, 3
        v_mul_f32_e32    v88, s44, v[96 + \c]
        v_exp_f32_e32    v88, v88
        v_add_f32_e32    v88, 1.0, v88
        v_rcp_f32_e32    v88, v88
        v_mul_f32_e32    v88, v[96 + \c], v88
        v_mul_f32_e32    v[80 + \c], v88, v[80 + \c]
    .endr
    s_branch             .Lresolve_out_\@

.Lchk_ep1_\@:
    s_cmp_eq_u32         s64, 1
    s_cbranch_scc0       .Lstore_row_\@

.Lresolve_out_\@:
    s_or_b32             s44, s60, s61
    s_cmp_eq_u32         s44, 0
    s_cbranch_scc1       .Lhave_flat_\@
    s_lshl_b32           s44, s50, 2
    s_add_u32            s46, s60, s44
    s_addc_u32           s47, s61, 0
    s_load_b32           s51, s[46:47], 0x0
    s_add_u32            s46, s62, s44
    s_addc_u32           s47, s63, 0
    s_load_b32           s52, s[46:47], 0x0
    s_waitcnt            lgkmcnt(0)
    s_mul_i32            s50, s51, s28
    s_add_u32            s50, s50, s52
.Lhave_flat_\@:
    s_cmp_eq_u32         s64, 1
    s_cbranch_scc0       .Lstore_row_\@
    s_or_b32             s44, s58, s59
    s_cmp_eq_u32         s44, 0
    s_cbranch_scc1       .Lstore_row_\@
    s_lshl_b32           s44, s50, 2
    s_add_u32            s46, s58, s44
    s_addc_u32           s47, s59, 0
    s_load_b32           s44, s[46:47], 0x0
    s_waitcnt            lgkmcnt(0)
    v_mul_f32_e32        v80, s44, v80
    v_mul_f32_e32        v81, s44, v81
    v_mul_f32_e32        v82, s44, v82
    v_mul_f32_e32        v83, s44, v83

.Lstore_row_\@:
    s_mul_i32            s44, s50, s26
    s_mul_hi_u32         s45, s50, s26
    s_add_u32            s46, s4,  s44
    s_addc_u32           s47, s5,  s45
    global_store_b128    v77, v[80:83], s[46:47]
.Lskip_row_\@:
.endm

.macro G11V4_EP_PHASE phase, m_base
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32     v76, v[\m_base + 0  + \t] offset:(0   + \t * 8)
        ds_store_b32     v76, v[\m_base + 8  + \t] offset:(64  + \t * 8)
        ds_store_b32     v76, v[\m_base + 16 + \t] offset:(128 + \t * 8)
        ds_store_b32     v76, v[\m_base + 24 + \t] offset:(192 + \t * 8)
    .endr
    s_waitcnt            lgkmcnt(0)
    s_barrier

    s_add_u32            s49, s16, (\phase * 16 + 0)
    G11V4_EP_FINISH_ROW  0
    s_add_u32            s49, s16, (\phase * 16 + 4)
    G11V4_EP_FINISH_ROW  2048
    s_add_u32            s49, s16, (\phase * 16 + 8)
    G11V4_EP_FINISH_ROW  4096
    s_add_u32            s49, s16, (\phase * 16 + 12)
    G11V4_EP_FINISH_ROW  6144
    s_add_u32            s49, s16, (32 + \phase * 16 + 0)
    G11V4_EP_FINISH_ROW  8192
    s_add_u32            s49, s16, (32 + \phase * 16 + 4)
    G11V4_EP_FINISH_ROW  10240
    s_add_u32            s49, s16, (32 + \phase * 16 + 8)
    G11V4_EP_FINISH_ROW  12288
    s_add_u32            s49, s16, (32 + \phase * 16 + 12)
    G11V4_EP_FINISH_ROW  14336
    .if \phase == 0
        s_barrier
    .endif
.endm

    G11V4_EP_PHASE       0, 8
    G11V4_EP_PHASE       1, 40

.Lexit:
    s_endpgm
.Lfunc_end0:
.size k_dsv41_wmma_i8_gemm, .Lfunc_end0 - k_dsv41_wmma_i8_gemm

.rodata
.p2align 6
.amdhsa_kernel k_dsv41_wmma_i8_gemm
    .amdhsa_group_segment_fixed_size 24576
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 144
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 224
    .amdhsa_next_free_sgpr 72
    .amdhsa_reserve_vcc 1
    .amdhsa_wavefront_size32 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 0
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version:
  - 1
  - 2
amdhsa.kernels:
  - .name:           k_dsv41_wmma_i8_gemm
    .symbol:         k_dsv41_wmma_i8_gemm.kd
    .kernarg_segment_size: 144
    .group_segment_fixed_size: 24576
    .private_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .wavefront_size: 32
    .sgpr_count:     72
    .vgpr_count:     224
    .max_flat_workgroup_size: 128
...
.end_amdgpu_metadata
