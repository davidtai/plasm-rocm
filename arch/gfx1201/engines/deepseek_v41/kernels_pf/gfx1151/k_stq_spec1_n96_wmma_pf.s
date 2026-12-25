// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// gfx1151/k_stq_spec1_n96_wmma_pf.s - Native RDNA3.5 (gfx1151) FP16 WMMA STQ
// SPEC1 n=96 w15 Batched Prefill GEMM (exact ABI match to gfx1201 version)
//
// Shape-optimized 8-wave WG (block_x=256, 8192 B LDS, 112 VGPRs):
//   - Wave w (0..7) decodes SPEC1 n=96 in registers, scales x4096 BEFORE WMMA,
//     repacks directly into replicated 8-VGPR RDNA3.5 FP16 WMMA B-fragment.
//   - Cooperative 32B-chunk XOR-swizzled X_h[64, 64] (8 KiB LDS).
//   - Fused FWHT128 * HAD_SCALE * svh epilogue reusing the same 8 KiB LDS.
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_stq_spec1_n96_wmma_pf
.p2align 8
.type k_stq_spec1_n96_wmma_pf,@function

// Decode two SPEC1 codewords -> x4096 scaled fp16x2 in dst
// Uses s64=mult_lo16, s65=mult_hi16, s34=mask, s35=win_mask, v84=PERM_LO, v85=PERM_HI, v86=4096x2
// Clobbers v94..v97
.macro SPEC1_DEC_PAIR_SCALED dst, cw0, cw1
    v_and_b32_e32        v94, s35, \cw0
    v_and_b32_e32        v95, s35, \cw1
    v_mul_u32_u24_e32    v96, s65, v94
    v_mul_u32_u24_e32    v97, s65, v95
    v_mul_u32_u24_e32    v94, s64, v94
    v_mul_u32_u24_e32    v95, s64, v95
    v_lshl_add_u32       v94, v96, 16, v94
    v_lshl_add_u32       v95, v97, 16, v95
    v_and_b32_e32        v96, s34, v94
    v_and_b32_e32        v97, s34, v95
    v_perm_b32           v94, v97, v96, v84
    v_perm_b32           v95, v97, v96, v85
    v_pk_add_f16         \dst, v94, v95
    v_pk_mul_f16         \dst, \dst, v86
.endm

// Register-only STQ TENSOR_CORE_PERM (p0..p3) -> RDNA3.5 8-VGPR WMMA fragment v[40:47]
// Uses v74=v_perm_lo, v75=v_perm_hi, s62=0xAAAAAAAA, s63=0xCCCCCCCC
// Clobbers p0..p3 and v94..v97
.macro STQ_W_TRANSPOSE_G11 p0, p1, p2, p3
    s_mov_b32            vcc_lo, s62
    v_cndmask_b32_e32    v94, \p2, \p0, vcc_lo
    v_cndmask_b32_e32    v95, \p3, \p1, vcc_lo
    v_mov_b32_dpp        v96, v94 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v97, v95 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cndmask_b32_e32    \p0, \p0, v96, vcc_lo
    v_cndmask_b32_e32    \p2, v96, \p2, vcc_lo
    v_cndmask_b32_e32    \p1, \p1, v97, vcc_lo
    v_cndmask_b32_e32    \p3, v97, \p3, vcc_lo

    s_mov_b32            vcc_lo, s63
    v_cndmask_b32_e32    v94, \p1, \p0, vcc_lo
    v_cndmask_b32_e32    v95, \p3, \p2, vcc_lo
    v_mov_b32_dpp        v96, v94 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v97, v95 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cndmask_b32_e32    \p0, \p0, v96, vcc_lo
    v_cndmask_b32_e32    \p2, \p2, v97, vcc_lo
    v_cndmask_b32_e32    \p1, v96, \p1, vcc_lo
    v_cndmask_b32_e32    \p3, v97, \p3, vcc_lo

    ds_bpermute_b32      v40, v74, \p0
    ds_bpermute_b32      v41, v74, \p2
    ds_bpermute_b32      v42, v74, \p1
    ds_bpermute_b32      v43, v74, \p3
    ds_bpermute_b32      v44, v75, \p0
    ds_bpermute_b32      v45, v75, \p2
    ds_bpermute_b32      v46, v75, \p1
    ds_bpermute_b32      v47, v75, \p3
    s_waitcnt            lgkmcnt(0)
.endm

// Register-only 128-point FWHT on v[88:91], scratch v[94:100], v1=lane, v87=(lane^16)*4
.macro G11_FWHT_DPP_STAGE dpp_op, bit_mask
    v_mov_b32_dpp        v94, v88 \dpp_op row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v95, v89 \dpp_op row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v96, v90 \dpp_op row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v97, v91 \dpp_op row_mask:0xf bank_mask:0xf
    v_and_b32_e32        v100, \bit_mask, v1
    v_cmp_ne_u32_e32     vcc_lo, 0, v100
    v_add_f32_e32        v98, v88, v94
    v_sub_f32_e32        v99, v94, v88
    v_cndmask_b32_e32    v88, v98, v99, vcc_lo
    v_add_f32_e32        v98, v89, v95
    v_sub_f32_e32        v99, v95, v89
    v_cndmask_b32_e32    v89, v98, v99, vcc_lo
    v_add_f32_e32        v98, v90, v96
    v_sub_f32_e32        v99, v96, v90
    v_cndmask_b32_e32    v90, v98, v99, vcc_lo
    v_add_f32_e32        v98, v91, v97
    v_sub_f32_e32        v99, v97, v91
    v_cndmask_b32_e32    v91, v98, v99, vcc_lo
.endm

.macro G11_FWHT128_V88_91
    v_add_f32_e32        v94, v88, v89
    v_sub_f32_e32        v95, v88, v89
    v_add_f32_e32        v96, v90, v91
    v_sub_f32_e32        v97, v90, v91
    v_add_f32_e32        v88, v94, v96
    v_add_f32_e32        v89, v95, v97
    v_sub_f32_e32        v90, v94, v96
    v_sub_f32_e32        v91, v95, v97
    G11_FWHT_DPP_STAGE   "quad_perm:[1,0,3,2]", 1
    G11_FWHT_DPP_STAGE   "quad_perm:[2,3,0,1]", 2
    G11_FWHT_DPP_STAGE   "row_xmask:4",         4
    G11_FWHT_DPP_STAGE   "row_xmask:8",         8
    ds_bpermute_b32      v94, v87, v88
    ds_bpermute_b32      v95, v87, v89
    ds_bpermute_b32      v96, v87, v90
    ds_bpermute_b32      v97, v87, v91
    s_waitcnt            lgkmcnt(0)
    v_and_b32_e32        v100, 16, v1
    v_cmp_ne_u32_e32     vcc_lo, 0, v100
    v_add_f32_e32        v98, v88, v94
    v_sub_f32_e32        v99, v94, v88
    v_cndmask_b32_e32    v88, v98, v99, vcc_lo
    v_add_f32_e32        v98, v89, v95
    v_sub_f32_e32        v99, v95, v89
    v_cndmask_b32_e32    v89, v98, v99, vcc_lo
    v_add_f32_e32        v98, v90, v96
    v_sub_f32_e32        v99, v96, v90
    v_cndmask_b32_e32    v90, v98, v99, vcc_lo
    v_add_f32_e32        v98, v91, v97
    v_sub_f32_e32        v99, v97, v91
    v_cndmask_b32_e32    v91, v98, v99, vcc_lo
.endm

// One K-tile decode + 1..4 M-tile RDNA3.5 FP16 WMMAs (xrd = v80..v83, double-buffered wA/wB)
.macro SPEC1_N96_KTILE kt_idx, xrd_reg, wA, wB
    .if \kt_idx < 3
        s_waitcnt        vmcnt(2)
    .else
        s_waitcnt        vmcnt(0)
    .endif

    ds_bpermute_b32      v88, v4, \wA
    ds_bpermute_b32      v91, v4, \wB
    ds_bpermute_b32      v89, v5, \wA
    ds_bpermute_b32      v92, v5, \wB
    ds_bpermute_b32      v90, v6, \wA
    ds_bpermute_b32      v93, v6, \wB
    s_waitcnt            lgkmcnt(0)

    s_mov_b32            vcc_lo, s56
    v_cndmask_b32_e32    v88, v88, v91, vcc_lo      // w_last
    s_mov_b32            vcc_lo, s57
    v_cndmask_b32_e32    v89, v89, v92, vcc_lo      // w_prev1
    s_mov_b32            vcc_lo, s58
    v_cndmask_b32_e32    v90, v90, v93, vcc_lo      // w_prev2

    .if \kt_idx < 2
        global_load_b32  \wA, v2, s[6:7] offset:0
        global_load_b32  \wB, v3, s[6:7] offset:0
        s_add_u32        s6, s6, s22
        s_addc_u32       s7, s7, 0
    .endif

    v_alignbit_b32       v91, v89, v88, v7          // d0
    v_alignbit_b32       v92, v90, v89, v7          // d1

    v_lshrrev_b32_e32    v98, 10, v92
    v_lshrrev_b32_e32    v99, 4,  v92
    SPEC1_DEC_PAIR_SCALED v88, v98, v99             // p0

    v_alignbit_b32       v98, v92, v91, 30
    v_alignbit_b32       v99, v92, v91, 24
    SPEC1_DEC_PAIR_SCALED v89, v98, v99             // p1

    v_alignbit_b32       v98, v92, v91, 18
    v_alignbit_b32       v99, v92, v91, 12
    SPEC1_DEC_PAIR_SCALED v90, v98, v99             // p2

    v_alignbit_b32       v98, v92, v91, 6
    SPEC1_DEC_PAIR_SCALED v93, v98, v91             // p3

    // Load M-tile 0 X_frag (32B = 2 b128) overlapped with W transpose bpermutes
    ds_load_b128         v[48:51], \xrd_reg offset:0
    ds_load_b128         v[52:55], \xrd_reg offset:16
    STQ_W_TRANSPOSE_G11  v88, v89, v90, v93

    s_cmp_lt_u32         1, s43
    s_cbranch_scc0       .Lmt0_only_\@

    ds_load_b128         v[56:59], \xrd_reg offset:2048
    ds_load_b128         v[60:63], \xrd_reg offset:2064
    v_wmma_f32_16x16x16_f16 v[8:15],  v[40:47], v[48:55], v[8:15]
    s_waitcnt            lgkmcnt(0)

    s_cmp_lt_u32         2, s43
    s_cbranch_scc0       .Lmt1_last_\@

    ds_load_b128         v[48:51], \xrd_reg offset:4096
    ds_load_b128         v[52:55], \xrd_reg offset:4112
    v_wmma_f32_16x16x16_f16 v[16:23], v[40:47], v[56:63], v[16:23]
    s_waitcnt            lgkmcnt(0)

    s_cmp_lt_u32         3, s43
    s_cbranch_scc0       .Lmt2_last_\@

    ds_load_b128         v[56:59], \xrd_reg offset:6144
    ds_load_b128         v[60:63], \xrd_reg offset:6160
    v_wmma_f32_16x16x16_f16 v[24:31], v[40:47], v[48:55], v[24:31]
    s_waitcnt            lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[32:39], v[40:47], v[56:63], v[32:39]
    s_branch             .Lkt_done_\@

.Lmt0_only_\@:
    v_wmma_f32_16x16x16_f16 v[8:15],  v[40:47], v[48:55], v[8:15]
    s_branch             .Lkt_done_\@
.Lmt1_last_\@:
    v_wmma_f32_16x16x16_f16 v[16:23], v[40:47], v[56:63], v[16:23]
    s_branch             .Lkt_done_\@
.Lmt2_last_\@:
    v_wmma_f32_16x16x16_f16 v[24:31], v[40:47], v[48:55], v[24:31]
.Lkt_done_\@:
.endm

k_stq_spec1_n96_wmma_pf:
    // s2 = workgroup_id_x (gfx1151 system SGPR)
    s_load_b256          s[4:11],  s[0:1], 0x0
    s_load_b256          s[12:19], s[0:1], 0x20
    s_load_b128          s[48:51], s[0:1], 0x40
    s_load_b64           s[44:45], s[0:1], 0x50
    s_waitcnt            lgkmcnt(0)

    s_mov_b32            s20, s12                   // N
    s_mov_b32            s21, s13                   // K
    s_mov_b32            s23, s14                   // B
    s_mov_b32            s25, s15                   // y_row_stride
    s_mov_b32            s26, s16                   // y_group_stride
    s_mov_b32            s27, s17                   // G
    s_mov_b32            s37, s18                   // split_k
    s_mov_b32            s38, s19                   // split_out_stride
    s_mov_b32            s33, s48                   // mult
    s_mov_b32            s34, s49                   // mask
    s_mov_b32            s35, s50                   // win_mask
    s_mov_b32            s36, s51                   // tile_order

    s_cmp_eq_u32         s25, 0
    s_cbranch_scc0       .Lhave_yrs
    s_lshl_b32           s25, s20, 2
.Lhave_yrs:
    s_cmp_eq_u32         s27, 0
    s_cbranch_scc0       .Lhave_G
    s_mov_b32            s27, 1
.Lhave_G:
    s_cmp_eq_u32         s37, 0
    s_cbranch_scc0       .Lhave_sk
    s_mov_b32            s37, 1
.Lhave_sk:
    s_cmp_eq_u32         s33, 0
    s_cbranch_scc0       .Lhave_mult
    s_mov_b32            s33, 0xD0003751
.Lhave_mult:
    s_and_b32            s64, s33, 0xFFFF
    s_lshr_b32           s65, s33, 16
    s_cmp_eq_u32         s34, 0
    s_cbranch_scc0       .Lhave_mask
    s_mov_b32            s34, 0x8FF98FFF
.Lhave_mask:
    s_cmp_eq_u32         s35, 0
    s_cbranch_scc0       .Lhave_wmask
    s_mov_b32            s35, 0x7FFF
.Lhave_wmask:
    s_cmp_eq_u32         s44, 0
    s_cbranch_scc0       .Lhave_xrs
    s_lshl_b32           s44, s21, 1
.Lhave_xrs:
    s_cmp_eq_u32         s45, 0
    s_cbranch_scc0       .Lhave_xgs
    s_mul_i32            s45, s23, s44
.Lhave_xgs:

    // Decode tgid -> nb (s15), bm (s40), split_id (s39), g (s41)
    s_lshr_b32           s46, s20, 7
    s_mov_b32            s47, 0
    s_mov_b32            s15, s2
.Ldiv_nb:
    s_cmp_lt_u32         s15, s46
    s_cbranch_scc1       .Ldiv_nb_done
    s_sub_u32            s15, s15, s46
    s_add_u32            s47, s47, 1
    s_branch             .Ldiv_nb
.Ldiv_nb_done:

    s_add_u32            s46, s23, 63
    s_lshr_b32           s46, s46, 6
    s_mov_b32            s48, 0
    s_mov_b32            s40, s47
.Ldiv_bm:
    s_cmp_lt_u32         s40, s46
    s_cbranch_scc1       .Ldiv_bm_done
    s_sub_u32            s40, s40, s46
    s_add_u32            s48, s48, 1
    s_branch             .Ldiv_bm
.Ldiv_bm_done:

    s_mov_b32            s41, 0
    s_mov_b32            s39, s48
.Ldiv_sk:
    s_cmp_lt_u32         s39, s37
    s_cbranch_scc1       .Ldiv_sk_done
    s_sub_u32            s39, s39, s37
    s_add_u32            s41, s41, 1
    s_branch             .Ldiv_sk
.Ldiv_sk_done:

    s_lshl_b32           s42, s40, 6                // b0
    s_sub_u32            s30, s23, s42
    s_cmp_lt_u32         s30, 64
    s_cbranch_scc1       .Ltok_clamped
    s_mov_b32            s30, 64
.Ltok_clamped:
    s_add_u32            s43, s30, 15
    s_lshr_b32           s43, s43, 4                // m_tiles (1..4)

    s_lshr_b32           s46, s21, 6                // K / 64
    s_mov_b32            s17, 0
.Ldiv_kc:
    s_cmp_lt_u32         s46, s37
    s_cbranch_scc1       .Ldiv_kc_done
    s_sub_u32            s46, s46, s37
    s_add_u32            s17, s17, 1
    s_branch             .Ldiv_kc
.Ldiv_kc_done:
    s_mul_i32            s49, s39, s17              // kc_start

    v_and_b32_e32        v1, 31, v0                 // lane
    v_lshrrev_b32_e32    v88, 5, v0
    v_readfirstlane_b32  s16, v88                   // wave (0..7)

    // Advance trellis ptr
    s_lshr_b32           s50, s21, 4                // IT
    s_lshr_b32           s51, s20, 4                // OT
    s_mul_i32            s52, s50, s51
    s_mul_i32            s52, s41, s52              // g * IT * OT
    s_lshl_b32           s53, s15, 3
    s_add_u32            s53, s53, s16              // tn
    s_lshl_b32           s54, s49, 2                // kt_start
    s_mov_b32            s55, 192

    s_cmp_eq_u32         s36, 0
    s_cbranch_scc0       .Lpm_stride
    s_mul_i32            s22, s51, s55
    s_mul_i32            s46, s54, s51
    s_add_u32            s46, s46, s53
    s_add_u32            s52, s52, s46
    s_branch             .Ladd_t_off
.Lpm_stride:
    s_lshl_b32           s22, s55, 1
    s_lshr_b32           s46, s53, 1
    s_mul_i32            s46, s46, s50
    s_add_u32            s46, s46, s54
    s_lshl_b32           s46, s46, 1
    s_and_b32            s47, s53, 1
    s_or_b32             s46, s46, s47
    s_add_u32            s52, s52, s46
.Ladd_t_off:
    s_mul_i32            s46, s52, s55
    s_mul_hi_u32         s47, s52, s55
    s_add_u32            s6,  s6,  s46
    s_addc_u32           s7,  s7,  s47

    // Advance x_h_fp16
    s_mul_i32            s46, s41, s45
    s_mul_hi_u32         s47, s41, s45
    s_add_u32            s8,  s8,  s46
    s_addc_u32           s9,  s9,  s47
    s_mul_i32            s46, s42, s44
    s_mul_hi_u32         s47, s42, s44
    s_add_u32            s8,  s8,  s46
    s_addc_u32           s9,  s9,  s47
    s_lshl_b32           s46, s49, 7
    s_add_u32            s8,  s8,  s46
    s_addc_u32           s9,  s9,  0

    // Advance svh_fp16
    s_lshl_b32           s46, s20, 1
    s_mul_i32            s47, s41, s46
    s_mul_hi_u32         s48, s41, s46
    s_add_u32            s10, s10, s47
    s_addc_u32           s11, s11, s48
    s_lshl_b32           s46, s15, 8
    s_add_u32            s10, s10, s46
    s_addc_u32           s11, s11, 0

    // Precompute n=96 (W=48) bit-window geometry
    v_lshlrev_b32_e32    v2,  2, v1
    v_add_nc_u32_e32     v3,  32, v1
    v_min_u32_e32        v3,  47, v3
    v_lshlrev_b32_e32    v3,  2, v3

    v_add_nc_u32_e32     v88, 1, v1
    v_mul_lo_u32         v88, v88, 48
    v_sub_nc_u32_e32     v7,  0, v88
    v_and_b32_e32        v7,  31, v7                // s
    v_add_nc_u32_e32     v4,  -1, v88
    v_lshrrev_b32_e32    v4,  5, v4                 // last
    v_mov_b32_e32        v89, 47
    v_add_nc_u32_e32     v5,  -1, v4
    v_cmp_eq_u32_e32     vcc_lo, 0, v4
    v_cndmask_b32_e32    v5,  v5, v89, vcc_lo       // prev1
    v_add_nc_u32_e32     v6,  -1, v5
    v_cmp_eq_u32_e32     vcc_lo, 0, v5
    v_cndmask_b32_e32    v6,  v6, v89, vcc_lo       // prev2

    v_cmp_le_u32_e32     vcc_lo, 32, v4
    s_mov_b32            s56, vcc_lo
    v_cmp_le_u32_e32     vcc_lo, 32, v5
    s_mov_b32            s57, vcc_lo
    v_cmp_le_u32_e32     vcc_lo, 32, v6
    s_mov_b32            s58, vcc_lo
    v_and_b32_e32        v4,  31, v4
    v_and_b32_e32        v5,  31, v5
    v_and_b32_e32        v6,  31, v6
    v_lshlrev_b32_e32    v4,  2, v4
    v_lshlrev_b32_e32    v5,  2, v5
    v_lshlrev_b32_e32    v6,  2, v6

    // RDNA3.5 W-transpose bpermute addrs:
    //   v74 = (4*(lane&7) + ((lane>>3)&1)) * 4
    //   v75 = v74 + 8
    v_and_b32_e32        v74, 7, v1
    v_lshlrev_b32_e32    v74, 2, v74
    v_lshrrev_b32_e32    v88, 3, v1
    v_and_b32_e32        v88, 1, v88
    v_add_nc_u32_e32     v74, v74, v88
    v_lshlrev_b32_e32    v74, 2, v74
    v_add_nc_u32_e32     v75, 8, v74

    // Cooperative X_h load/store: 32B-chunk XOR swizzle for zero bank conflicts!
    //   row_a (v78) = tid >> 3 (0..31), row_b (v79) = row_a + 32, chunk8 = tid & 7
    //   lds_xst (v67) = row_a*128 + (((chunk8>>1) ^ (row_a&3)) << 5) + ((chunk8&1) << 4)
    v_lshrrev_b32_e32    v78, 3, v0
    v_add_nc_u32_e32     v79, 32, v78
    v_and_b32_e32        v88, 7, v0                 // chunk8
    v_mul_lo_u32         v68, v78, s44
    v_lshlrev_b32_e32    v89, 4, v88
    v_add_nc_u32_e32     v68, v68, v89              // v68 = x_off_a
    s_lshl_b32           s46, s44, 5                // 32 * x_rs
    v_add_nc_u32_e32     v69, s46, v68              // v69 = x_off_b

    v_lshrrev_b32_e32    v89, 1, v88                // chunk8 >> 1 (0..3)
    v_and_b32_e32        v90, 1, v88                // chunk8 & 1
    v_and_b32_e32        v91, 3, v78                // row_a & 3
    v_xor_b32_e32        v89, v89, v91
    v_lshlrev_b32_e32    v89, 5, v89
    v_lshlrev_b32_e32    v90, 4, v90
    v_lshlrev_b32_e32    v67, 7, v78                // row_a * 128
    v_add_nc_u32_e32     v67, v67, v89
    v_add_nc_u32_e32     v67, v67, v90              // v67 = lds_xst

    // Precompute 4 XOR-swizzled LDS read addresses v80..v83 for kt = 0..3:
    //   v_xrd[kt] = (lane&15)*128 + ((kt ^ (lane&3)) << 5)
    v_and_b32_e32        v88, 15, v1                // tok16
    v_lshlrev_b32_e32    v88, 7, v88                // tok16 * 128
    v_and_b32_e32        v89, 3, v1                 // tok16 & 3
    v_lshlrev_b32_e32    v80, 5, v89
    v_add_nc_u32_e32     v80, v88, v80
    v_xor_b32_e32        v81, 1, v89
    v_lshlrev_b32_e32    v81, 5, v81
    v_add_nc_u32_e32     v81, v88, v81
    v_xor_b32_e32        v82, 2, v89
    v_lshlrev_b32_e32    v82, 5, v82
    v_add_nc_u32_e32     v82, v88, v82
    v_xor_b32_e32        v83, 3, v89
    v_lshlrev_b32_e32    v83, 5, v83
    v_add_nc_u32_e32     v83, v88, v83

    // Epilogue LDS store address (RDNA3.5 D[r] = col 2*r + half):
    //   v76 = (lane&15)*512 + wave*64 + (lane>>4)*4
    v_and_b32_e32        v76, 15, v1
    v_lshlrev_b32_e32    v76, 9, v76
    s_lshl_b32           s46, s16, 6
    v_add_nc_u32_e32     v76, s46, v76
    v_lshrrev_b32_e32    v88, 4, v1
    v_lshlrev_b32_e32    v88, 2, v88
    v_add_nc_u32_e32     v76, v76, v88

    // FWHT x16 permute addr
    v_xor_b32_e32        v87, 16, v1
    v_lshlrev_b32_e32    v87, 2, v87

    // Constants
    v_mov_b32_e32        v84, 0x05040100            // STQ_PERM_LO
    v_mov_b32_e32        v85, 0x07060302            // STQ_PERM_HI
    v_mov_b32_e32        v86, 0x6C006C00            // fp16x2(4096.0, 4096.0)
    s_mov_b32            s62, 0xAAAAAAAA
    s_mov_b32            s63, 0xCCCCCCCC
    s_mov_b32            s29, 128

    v_cmp_gt_u32_e32     vcc_lo, s30, v78
    s_mov_b32            s59, vcc_lo
    v_cmp_gt_u32_e32     vcc_lo, s30, v79
    s_mov_b32            s60, vcc_lo

    // Zero accumulators v[8:39]
    .irp reg, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39
        v_mov_b32_e32    \reg, 0
    .endr

    s_mov_b32            s24, 0

.Lkc_loop:
    s_cmp_eq_u32         s30, 64
    s_cbranch_scc0       .Lx_load_partial

    global_load_b128     v[100:103], v68, s[8:9] offset:0
    global_load_b128     v[104:107], v69, s[8:9] offset:0
    global_load_b32      v64,  v2, s[6:7] offset:0
    global_load_b32      v65,  v3, s[6:7] offset:0
    s_add_u32            s6, s6, s22
    s_addc_u32           s7, s7, 0
    global_load_b32      v108, v2, s[6:7] offset:0
    global_load_b32      v109, v3, s[6:7] offset:0
    s_add_u32            s6, s6, s22
    s_addc_u32           s7, s7, 0
    s_waitcnt            vmcnt(4)
    ds_store_b128        v67, v[100:103] offset:0
    ds_store_b128        v67, v[104:107] offset:4096
    s_branch             .Lx_store_sync

.Lx_load_partial:
    v_mov_b32_e32        v100, 0
    v_mov_b32_e32        v101, 0
    v_mov_b32_e32        v102, 0
    v_mov_b32_e32        v103, 0
    s_and_saveexec_b32   s46, s59
    global_load_b128     v[100:103], v68, s[8:9] offset:0
    s_mov_b32            exec_lo, s46

    s_cmp_lt_u32         32, s30
    s_cbranch_scc0       .Lx_part_no_b
    v_mov_b32_e32        v104, 0
    v_mov_b32_e32        v105, 0
    v_mov_b32_e32        v106, 0
    v_mov_b32_e32        v107, 0
    s_and_saveexec_b32   s46, s60
    global_load_b128     v[104:107], v69, s[8:9] offset:0
    s_mov_b32            exec_lo, s46
.Lx_part_no_b:
    s_waitcnt            vmcnt(0)
    ds_store_b128        v67, v[100:103] offset:0
    s_cmp_lt_u32         32, s30
    s_cbranch_scc0       .Lx_part_pf
    ds_store_b128        v67, v[104:107] offset:4096
.Lx_part_pf:
    global_load_b32      v64,  v2, s[6:7] offset:0
    global_load_b32      v65,  v3, s[6:7] offset:0
    s_add_u32            s6, s6, s22
    s_addc_u32           s7, s7, 0
    global_load_b32      v108, v2, s[6:7] offset:0
    global_load_b32      v109, v3, s[6:7] offset:0
    s_add_u32            s6, s6, s22
    s_addc_u32           s7, s7, 0

.Lx_store_sync:
    s_waitcnt            lgkmcnt(0)
    s_barrier

    s_add_u32            s8, s8, s29
    s_addc_u32           s9, s9, 0

    SPEC1_N96_KTILE      0, v80, v64,  v65
    SPEC1_N96_KTILE      1, v81, v108, v109
    SPEC1_N96_KTILE      2, v82, v64,  v65
    SPEC1_N96_KTILE      3, v83, v108, v109

    s_barrier
    s_add_u32            s24, s24, 1
    s_cmp_lt_u32         s24, s17
    s_cbranch_scc1       .Lkc_loop

    // ========================================================================
    // Epilogue: Preload svh_f32 * HAD_SCALE -> v[104:107]
    // ========================================================================
    v_lshlrev_b32_e32    v88, 3, v1
    global_load_b64      v[104:105], v88, s[10:11] offset:0
    s_waitcnt            vmcnt(0)

    v_lshrrev_b32_e32    v106, 16, v104
    v_lshrrev_b32_e32    v107, 16, v105
    v_cvt_f32_f16_e32    v104, v104
    v_cvt_f32_f16_e32    v106, v106
    v_cvt_f32_f16_e32    v105, v105
    v_cvt_f32_f16_e32    v107, v107

    s_mov_b32            s46, 0x3DB504F3            // HAD_SCALE = 1/sqrt(128)
    v_mul_f32_e32        v104, s46, v104            // svh0 * HAD_SCALE
    v_mul_f32_e32        v88,  s46, v106            // svh1 * HAD_SCALE
    v_mul_f32_e32        v106, s46, v105            // svh2 * HAD_SCALE
    v_mov_b32_e32        v105, v88
    v_mul_f32_e32        v107, s46, v107            // svh3 * HAD_SCALE

    // Advance y base
    s_mul_i32            s46, s39, s38
    s_mul_hi_u32         s47, s39, s38
    s_add_u32            s4,  s4,  s46
    s_addc_u32           s5,  s5,  s47
    s_mul_i32            s46, s41, s26
    s_mul_hi_u32         s47, s41, s26
    s_add_u32            s4,  s4,  s46
    s_addc_u32           s5,  s5,  s47
    s_mul_i32            s46, s42, s25
    s_mul_hi_u32         s47, s42, s25
    s_add_u32            s4,  s4,  s46
    s_addc_u32           s5,  s5,  s47
    s_lshl_b32           s46, s15, 9
    s_add_u32            s4,  s4,  s46
    s_addc_u32           s5,  s5,  0

    v_lshlrev_b32_e32    v77, 4, v1                 // lane * 16
    s_lshl_b32           s46, s16, 9                // wave * 512
    v_add_nc_u32_e32     v101, s46, v77             // LDS epilogue read

.macro EPILOGUE_MT mt, a0, a1, a2, a3, a4, a5, a6, a7
    s_cmp_lt_u32         \mt, s43
    s_cbranch_scc0       .Ldone

    ds_store_b32         v76, \a0 offset:0
    ds_store_b32         v76, \a1 offset:8
    ds_store_b32         v76, \a2 offset:16
    ds_store_b32         v76, \a3 offset:24
    ds_store_b32         v76, \a4 offset:32
    ds_store_b32         v76, \a5 offset:40
    ds_store_b32         v76, \a6 offset:48
    ds_store_b32         v76, \a7 offset:56
    s_waitcnt            lgkmcnt(0)
    s_barrier

    // Token A: mt*16 + wave
    s_add_u32            s48, s16, (\mt * 16)
    s_cmp_lt_u32         s48, s30
    s_cbranch_scc0       .Lskip_ta_\@
    ds_load_b128         v[88:91], v101 offset:0
    s_waitcnt            lgkmcnt(0)
    G11_FWHT128_V88_91
    v_mul_f32_e32        v88, v88, v104
    v_mul_f32_e32        v89, v89, v105
    v_mul_f32_e32        v90, v90, v106
    v_mul_f32_e32        v91, v91, v107
    s_mul_i32            s46, s48, s25
    s_mul_hi_u32         s47, s48, s25
    s_add_u32            s50, s4,  s46
    s_addc_u32           s51, s5,  s47
    global_store_b128    v77, v[88:91], s[50:51] offset:0
.Lskip_ta_\@:

    // Token B: mt*16 + wave + 8
    s_add_u32            s48, s16, (\mt * 16 + 8)
    s_cmp_lt_u32         s48, s30
    s_cbranch_scc0       .Lskip_tb_\@
    ds_load_b128         v[88:91], v101 offset:4096
    s_waitcnt            lgkmcnt(0)
    G11_FWHT128_V88_91
    v_mul_f32_e32        v88, v88, v104
    v_mul_f32_e32        v89, v89, v105
    v_mul_f32_e32        v90, v90, v106
    v_mul_f32_e32        v91, v91, v107
    s_mul_i32            s46, s48, s25
    s_mul_hi_u32         s47, s48, s25
    s_add_u32            s50, s4,  s46
    s_addc_u32           s51, s5,  s47
    global_store_b128    v77, v[88:91], s[50:51] offset:0
.Lskip_tb_\@:
    .if \mt < 3
        s_barrier
    .endif
.endm

    EPILOGUE_MT          0, v8,  v9,  v10, v11, v12, v13, v14, v15
    EPILOGUE_MT          1, v16, v17, v18, v19, v20, v21, v22, v23
    EPILOGUE_MT          2, v24, v25, v26, v27, v28, v29, v30, v31
    EPILOGUE_MT          3, v32, v33, v34, v35, v36, v37, v38, v39

.Ldone:
    s_endpgm
.Lfunc_end0:
.size k_stq_spec1_n96_wmma_pf, .Lfunc_end0 - k_stq_spec1_n96_wmma_pf

.rodata
.p2align 6
.amdhsa_kernel k_stq_spec1_n96_wmma_pf
    .amdhsa_group_segment_fixed_size 8192
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 96
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 112
    .amdhsa_next_free_sgpr 68
    .amdhsa_reserve_vcc 1
    .amdhsa_wavefront_size32 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version:
  - 1
  - 2
amdhsa.kernels:
  - .name:           k_stq_spec1_n96_wmma_pf
    .symbol:         k_stq_spec1_n96_wmma_pf.kd
    .kernarg_segment_size: 96
    .group_segment_fixed_size: 8192
    .private_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .wavefront_size: 32
    .sgpr_count:     68
    .vgpr_count:     112
    .max_flat_workgroup_size: 256
...
.end_amdgpu_metadata
