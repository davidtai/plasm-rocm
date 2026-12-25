// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// gfx1151/k_stq_pair1_wmma_moe_gu.s - Native RDNA3.5 (gfx1151) FP16 WMMA
// Batched Deduplicated STQ PAIR1 MoE Gate + Up + Clamped SwiGLU (cnt=1..64)
//
// Exact ABI match to k_stq_pair1_wmma_moe_gu.asm (gfx1201):
//   block_x = 256, grid_x = (n_uniq * (N/128)) * 256, lds_bytes = 16384,
//   VGPRs = 128 (v[96:127] hold Pass 0 SiLU(gate), zero global round-trip).
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_stq_pair1_wmma_moe_gu
.p2align 8
.type k_stq_pair1_wmma_moe_gu,@function

// Decode 4 PAIR1 pairs from (v89=hi32, v90=lo32) -> x4096 scaled fp16x2 in v[83:86]
// Uses s64=mult_lo16, s65=mult_hi16, s33=rshift, s34=mask0, s35=mask1, s36=win_mask,
//      s37..s39=sh1/3/5, v74=PERM_LO, v75=PERM_HI, v76=4096x2. Clobbers v87..v92.
.macro PAIR1_DEC_4_SCALED
    v_alignbit_b32       v83, v89, v90, s37
    v_alignbit_b32       v84, v89, v90, s38
    v_lshrrev_b32_e32    v85, s39, v90
    v_and_b32_e32        v83, s36, v83
    v_and_b32_e32        v84, s36, v84
    v_and_b32_e32        v85, s36, v85
    v_and_b32_e32        v86, s36, v90
    v_mul_u32_u24_e32    v87, s65, v83
    v_mul_u32_u24_e32    v88, s65, v84
    v_mul_u32_u24_e32    v89, s65, v85
    v_mul_u32_u24_e32    v90, s65, v86
    v_mul_u32_u24_e32    v83, s64, v83
    v_mul_u32_u24_e32    v84, s64, v84
    v_mul_u32_u24_e32    v85, s64, v85
    v_mul_u32_u24_e32    v86, s64, v86
    v_lshl_add_u32       v83, v87, 16, v83
    v_lshl_add_u32       v84, v88, 16, v84
    v_lshl_add_u32       v85, v89, 16, v85
    v_lshl_add_u32       v86, v90, 16, v86
    v_alignbit_b32       v87, v83, v83, s33
    v_alignbit_b32       v88, v84, v84, s33
    v_alignbit_b32       v89, v85, v85, s33
    v_alignbit_b32       v90, v86, v86, s33
    v_and_b32_e32        v83, s34, v83
    v_and_b32_e32        v84, s34, v84
    v_and_b32_e32        v85, s34, v85
    v_and_b32_e32        v86, s34, v86
    v_and_b32_e32        v87, s35, v87
    v_and_b32_e32        v88, s35, v88
    v_and_b32_e32        v89, s35, v89
    v_and_b32_e32        v90, s35, v90
    v_perm_b32           v91, v87, v83, v74
    v_perm_b32           v92, v87, v83, v75
    v_pk_add_f16         v83, v91, v92
    v_perm_b32           v91, v88, v84, v74
    v_perm_b32           v92, v88, v84, v75
    v_pk_add_f16         v84, v91, v92
    v_perm_b32           v91, v89, v85, v74
    v_perm_b32           v92, v89, v85, v75
    v_pk_add_f16         v85, v91, v92
    v_perm_b32           v91, v90, v86, v74
    v_perm_b32           v92, v90, v86, v75
    v_pk_add_f16         v86, v91, v92
    v_pk_mul_f16         v83, v83, v76
    v_pk_mul_f16         v84, v84, v76
    v_pk_mul_f16         v85, v85, v76
    v_pk_mul_f16         v86, v86, v76
.endm

// Register-only STQ transpose (v83..v86) -> RDNA3.5 8-VGPR WMMA fragment v[40:47]
.macro STQ_W_TRANSPOSE_G11
    s_mov_b32            vcc_lo, s62
    v_cndmask_b32_e32    v87, v85, v83, vcc_lo
    v_cndmask_b32_e32    v88, v86, v84, vcc_lo
    v_mov_b32_dpp        v89, v87 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v90, v88 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cndmask_b32_e32    v83, v83, v89, vcc_lo
    v_cndmask_b32_e32    v85, v89, v85, vcc_lo
    v_cndmask_b32_e32    v84, v84, v90, vcc_lo
    v_cndmask_b32_e32    v86, v90, v86, vcc_lo

    s_mov_b32            vcc_lo, s63
    v_cndmask_b32_e32    v87, v84, v83, vcc_lo
    v_cndmask_b32_e32    v88, v86, v85, vcc_lo
    v_mov_b32_dpp        v89, v87 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v90, v88 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cndmask_b32_e32    v83, v83, v89, vcc_lo
    v_cndmask_b32_e32    v85, v85, v90, vcc_lo
    v_cndmask_b32_e32    v84, v89, v84, vcc_lo
    v_cndmask_b32_e32    v86, v90, v86, vcc_lo

    ds_bpermute_b32      v40, v68, v83
    ds_bpermute_b32      v41, v68, v85
    ds_bpermute_b32      v42, v68, v84
    ds_bpermute_b32      v43, v68, v86
    ds_bpermute_b32      v44, v69, v83
    ds_bpermute_b32      v45, v69, v85
    ds_bpermute_b32      v46, v69, v84
    ds_bpermute_b32      v47, v69, v86
    s_waitcnt            lgkmcnt(0)
.endm

// Register-only 128-point FWHT on v[83:86], scratch v[87:93], v1=lane, v70=(lane^16)*4
.macro G11_FWHT_DPP_STAGE dpp_op, bit_mask
    v_mov_b32_dpp        v87, v83 \dpp_op row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v88, v84 \dpp_op row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v89, v85 \dpp_op row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp        v90, v86 \dpp_op row_mask:0xf bank_mask:0xf
    v_and_b32_e32        v93, \bit_mask, v1
    v_cmp_ne_u32_e32     vcc_lo, 0, v93
    v_add_f32_e32        v91, v83, v87
    v_sub_f32_e32        v92, v87, v83
    v_cndmask_b32_e32    v83, v91, v92, vcc_lo
    v_add_f32_e32        v91, v84, v88
    v_sub_f32_e32        v92, v88, v84
    v_cndmask_b32_e32    v84, v91, v92, vcc_lo
    v_add_f32_e32        v91, v85, v89
    v_sub_f32_e32        v92, v89, v85
    v_cndmask_b32_e32    v85, v91, v92, vcc_lo
    v_add_f32_e32        v91, v86, v90
    v_sub_f32_e32        v92, v90, v86
    v_cndmask_b32_e32    v86, v91, v92, vcc_lo
.endm

.macro G11_FWHT128_V83_86
    v_add_f32_e32        v87, v83, v84
    v_sub_f32_e32        v88, v83, v84
    v_add_f32_e32        v89, v85, v86
    v_sub_f32_e32        v90, v85, v86
    v_add_f32_e32        v83, v87, v89
    v_add_f32_e32        v84, v88, v90
    v_sub_f32_e32        v85, v87, v89
    v_sub_f32_e32        v86, v88, v90
    G11_FWHT_DPP_STAGE   "quad_perm:[1,0,3,2]", 1
    G11_FWHT_DPP_STAGE   "quad_perm:[2,3,0,1]", 2
    G11_FWHT_DPP_STAGE   "row_xmask:4",         4
    G11_FWHT_DPP_STAGE   "row_xmask:8",         8
    ds_bpermute_b32      v87, v70, v83
    ds_bpermute_b32      v88, v70, v84
    ds_bpermute_b32      v89, v70, v85
    ds_bpermute_b32      v90, v70, v86
    s_waitcnt            lgkmcnt(0)
    v_and_b32_e32        v93, 16, v1
    v_cmp_ne_u32_e32     vcc_lo, 0, v93
    v_add_f32_e32        v91, v83, v87
    v_sub_f32_e32        v92, v87, v83
    v_cndmask_b32_e32    v83, v91, v92, vcc_lo
    v_add_f32_e32        v91, v84, v88
    v_sub_f32_e32        v92, v88, v84
    v_cndmask_b32_e32    v84, v91, v92, vcc_lo
    v_add_f32_e32        v91, v85, v89
    v_sub_f32_e32        v92, v89, v85
    v_cndmask_b32_e32    v85, v91, v92, vcc_lo
    v_add_f32_e32        v91, v86, v90
    v_sub_f32_e32        v92, v90, v86
    v_cndmask_b32_e32    v86, v91, v92, vcc_lo
.endm

.macro PAIR1_WMMA_KTILE kt_idx, v_tw, xrd_reg, xoff
    .if \kt_idx < 5
        s_waitcnt        vmcnt(3)
    .elseif \kt_idx == 5
        s_waitcnt        vmcnt(2)
    .elseif \kt_idx == 6
        s_waitcnt        vmcnt(1)
    .else
        s_waitcnt        vmcnt(0)
    .endif
    ds_bpermute_b32      v87, v3, \v_tw
    ds_bpermute_b32      v88, v4, \v_tw
    ds_bpermute_b32      v89, v5, \v_tw
    s_waitcnt            lgkmcnt(0)

    .if \kt_idx < 4
        global_load_b32  \v_tw, v2, s[6:7] offset:0
        s_add_u32        s6, s6, s22
        s_addc_u32       s7, s7, 0
    .endif

    v_alignbit_b32       v90, v88, v87, v6          // lo32
    v_alignbit_b32       v89, v89, v88, v6          // hi32
    PAIR1_DEC_4_SCALED

    ds_load_b128         v[48:51], \xrd_reg offset:(\xoff + 0)
    ds_load_b128         v[52:55], \xrd_reg offset:(\xoff + 16)
    STQ_W_TRANSPOSE_G11

    s_cmp_lt_u32         1, s49
    s_cbranch_scc0       .Lmt0_only_\@

    ds_load_b128         v[56:59], \xrd_reg offset:(\xoff + 4096)
    ds_load_b128         v[60:63], \xrd_reg offset:(\xoff + 4112)
    v_wmma_f32_16x16x16_f16 v[8:15],  v[40:47], v[48:55], v[8:15]
    s_waitcnt            lgkmcnt(0)

    s_cmp_lt_u32         2, s49
    s_cbranch_scc0       .Lmt1_last_\@

    ds_load_b128         v[48:51], \xrd_reg offset:(\xoff + 8192)
    ds_load_b128         v[52:55], \xrd_reg offset:(\xoff + 8208)
    v_wmma_f32_16x16x16_f16 v[16:23], v[40:47], v[56:63], v[16:23]
    s_waitcnt            lgkmcnt(0)

    s_cmp_lt_u32         3, s49
    s_cbranch_scc0       .Lmt2_last_\@

    ds_load_b128         v[56:59], \xrd_reg offset:(\xoff + 12288)
    ds_load_b128         v[60:63], \xrd_reg offset:(\xoff + 12304)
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

k_stq_pair1_wmma_moe_gu:
    s_load_b128          s[44:47], s[0:1], 0x78
    s_load_b128          s[4:7],   s[0:1], 0x50
    s_waitcnt            lgkmcnt(0)

    s_mov_b32            s18, s44                   // K
    s_mov_b32            s19, s45                   // N
    s_mov_b32            s30, s46                   // topk
    s_mov_b32            s31, s47                   // flags

    s_lshr_b32           s21, s19, 7
    s_mov_b32            s3,  0
    s_mov_b32            s15, s2
.Ldiv_u:
    s_cmp_lt_u32         s15, s21
    s_cbranch_scc1       .Ldiv_u_done
    s_sub_u32            s15, s15, s21
    s_add_u32            s3,  s3,  1
    s_branch             .Ldiv_u
.Ldiv_u_done:

    s_lshl_b32           s21, s3, 2
    s_add_u32            s4,  s4, s21
    s_addc_u32           s5,  s5, 0
    s_add_u32            s6,  s6, s21
    s_addc_u32           s7,  s7, 0
    s_load_b32           s13, s[4:5], 0x0           // cnt
    s_load_b32           s14, s[6:7], 0x0           // off
    s_waitcnt            lgkmcnt(0)

    s_cmp_eq_u32         s13, 0
    s_cbranch_scc1       .Lexit

    s_add_u32            s49, s13, 15
    s_lshr_b32           s49, s49, 4                // m_tiles
    s_lshl_b32           s50, s49, 4                // cnt_pad16

    v_and_b32_e32        v1, 31, v0
    v_lshrrev_b32_e32    v87, 5, v0
    v_readfirstlane_b32  s16, v87                   // wave
    s_lshr_b32           s17, s18, 7                // K / 128

    v_lshlrev_b32_e32    v72, 4, v1                 // lane * 16
    v_lshlrev_b32_e32    v73, 3, v1                 // lane * 8
    v_xor_b32_e32        v70, 16, v1
    v_lshlrev_b32_e32    v70, 2, v70                // (lane^16)*4

    // W-transpose bpermute addrs: v68 (k0..7), v69 (k8..15)
    v_and_b32_e32        v68, 7, v1
    v_lshlrev_b32_e32    v68, 2, v68
    v_lshrrev_b32_e32    v87, 3, v1
    v_and_b32_e32        v87, 1, v87
    v_add_nc_u32_e32     v68, v68, v87
    v_lshlrev_b32_e32    v68, 2, v68
    v_add_nc_u32_e32     v69, 8, v68

    // 32B-chunk XOR-swizzled LDS read addresses v64..v67 for kt=0..3 (+128 for kt=4..7):
    //   v_xrd[k] = (lane&15)*256 + ((k ^ (lane&3)) << 5)
    v_and_b32_e32        v87, 15, v1
    v_lshlrev_b32_e32    v87, 8, v87                // tok16 * 256
    v_and_b32_e32        v88, 3, v1                 // tok16 & 3
    v_lshlrev_b32_e32    v64, 5, v88
    v_add_nc_u32_e32     v64, v87, v64
    v_xor_b32_e32        v65, 1, v88
    v_lshlrev_b32_e32    v65, 5, v65
    v_add_nc_u32_e32     v65, v87, v65
    v_xor_b32_e32        v66, 2, v88
    v_lshlrev_b32_e32    v66, 5, v66
    v_add_nc_u32_e32     v66, v87, v66
    v_xor_b32_e32        v67, 3, v88
    v_lshlrev_b32_e32    v67, 5, v67
    v_add_nc_u32_e32     v67, v87, v67

    // Epilogue LDS store address (RDNA3.5 D[r] = col 2*r + half):
    //   v71 = (lane&15)*512 + wave*64 + (lane>>4)*4
    v_and_b32_e32        v71, 15, v1
    v_lshlrev_b32_e32    v71, 9, v71
    s_lshl_b32           s21, s16, 6
    v_add_nc_u32_e32     v71, s21, v71
    v_lshrrev_b32_e32    v87, 4, v1
    v_lshlrev_b32_e32    v87, 2, v87
    v_add_nc_u32_e32     v71, v71, v87

    s_lshl_b32           s21, s16, 9
    v_add_nc_u32_e32     v82, s21, v72              // LDS epilogue read

    v_mov_b32_e32        v74, 0x05040100
    v_mov_b32_e32        v75, 0x07060302
    v_mov_b32_e32        v76, 0x6C006C00
    s_mov_b32            s62, 0xAAAAAAAA
    s_mov_b32            s63, 0xCCCCCCCC
    s_mov_b32            s23, 0x3DB504F3
    s_mov_b32            s28, 256
    s_mov_b32            s29, 512

    s_load_b128          s[52:55], s[0:1], 0x60     // tok_list, slot_list
    s_waitcnt            lgkmcnt(0)
    s_lshl_b32           s21, s14, 2
    s_add_u32            s52, s52, s21
    s_addc_u32           s53, s53, 0
    s_add_u32            s54, s54, s21
    s_addc_u32           s55, s55, 0

    s_mov_b32            s20, 0

.Lpass_start:
    s_cmp_eq_u32         s20, 0
    s_cbranch_scc0       .Lload_up_ptrs
    s_load_b64           s[4:5],   s[0:1], 0x10
    s_load_b64           s[8:9],   s[0:1], 0x20
    s_load_b64           s[42:43], s[0:1], 0x40
    s_load_b64           s[10:11], s[0:1], 0x08
    s_branch             .Lderef_ptrs
.Lload_up_ptrs:
    s_load_b64           s[4:5],   s[0:1], 0x18
    s_load_b64           s[8:9],   s[0:1], 0x30
    s_load_b64           s[42:43], s[0:1], 0x48
    s_load_b64           s[10:11], s[0:1], 0x08
.Lderef_ptrs:
    s_waitcnt            lgkmcnt(0)

    s_lshl_b32           s21, s3, 3
    s_add_u32            s4,  s4, s21
    s_addc_u32           s5,  s5, 0
    s_add_u32            s8,  s8, s21
    s_addc_u32           s9,  s9, 0
    s_lshl_b32           s21, s3, 2
    s_add_u32            s42, s42, s21
    s_addc_u32           s43, s43, 0

    s_load_b64           s[6:7],   s[4:5],   0x0
    s_load_b64           s[56:57], s[8:9],   0x0
    s_load_b32           s40,      s[42:43], 0x0
    s_load_b64           s[58:59], s[0:1],   0x70
    s_waitcnt            lgkmcnt(0)
    s_mov_b32            s8, s56
    s_mov_b32            s9, s57

    s_or_b32             s21, s6, s7
    s_cmp_eq_u32         s21, 0
    s_cbranch_scc1       .Lexit

    s_sub_u32            s21, s40, 24
    s_lshl_b32           s21, s21, 3
    s_add_u32            s4,  s58, s21
    s_addc_u32           s5,  s59, 0
    s_load_b128          s[32:35], s[4:5], 0x0
    s_waitcnt            lgkmcnt(0)
    s_and_b32            s64, s32, 0xFFFF
    s_lshr_b32           s65, s32, 16

    s_mov_b32            s36, 0xFFFF
    s_lshr_b32           s21, s31, 1
    s_and_b32            s21, s21, 3
    s_cmp_eq_u32         s21, 0
    s_cbranch_scc1       .Lwin_done
    s_cmp_eq_u32         s21, 1
    s_cbranch_scc1       .Lwin_18
    s_cmp_ge_u32         s40, 48
    s_cbranch_scc0       .Lwin_done
.Lwin_18:
    s_mov_b32            s36, 0x3FFFF
.Lwin_done:

    s_lshr_b32           s41, s40, 1
    s_sub_u32            s42, s41, 1
    s_lshr_b32           s37, s40, 3
    s_sub_u32            s37, s41, s37
    s_lshr_b32           s38, s40, 2
    s_sub_u32            s38, s41, s38
    s_mul_i32            s39, s40, 3
    s_lshr_b32           s39, s39, 3
    s_sub_u32            s39, s41, s39

    v_min_u32_e32        v2,  s42, v1
    v_lshlrev_b32_e32    v2,  2, v2

    v_mov_b32_e32        v87, s42
    v_add_nc_u32_e32     v88, 1, v1
    v_mul_lo_u32         v88, v88, s41
    v_sub_nc_u32_e32     v6,  0, v88
    v_and_b32_e32        v6,  31, v6
    v_add_nc_u32_e32     v3,  -1, v88
    v_lshrrev_b32_e32    v3,  5, v3
    v_add_nc_u32_e32     v4,  -1, v3
    v_cmp_eq_u32_e32     vcc_lo, 0, v3
    v_cndmask_b32_e32    v4,  v4, v87, vcc_lo
    v_add_nc_u32_e32     v5,  -1, v4
    v_cmp_eq_u32_e32     vcc_lo, 0, v4
    v_cndmask_b32_e32    v5,  v5, v87, vcc_lo
    v_lshlrev_b32_e32    v3,  2, v3
    v_lshlrev_b32_e32    v4,  2, v4
    v_lshlrev_b32_e32    v5,  2, v5

    s_lshl_b32           s21, s15, 3
    s_add_u32            s21, s21, s16
    s_lshl_b32           s42, s40, 1
    s_and_b32            s25, s31, 1
    s_cmp_eq_u32         s25, 0
    s_cbranch_scc0       .Lpm_stride
    s_lshr_b32           s22, s19, 4
    s_mul_i32            s22, s22, s42
    s_mul_i32            s25, s21, s42
    s_mul_hi_u32         s43, s21, s42
    s_branch             .Ladd_t_off
.Lpm_stride:
    s_lshl_b32           s22, s42, 1
    s_lshr_b32           s25, s21, 1
    s_lshr_b32           s43, s18, 3
    s_mul_i32            s25, s25, s43
    s_and_b32            s43, s21, 1
    s_or_b32             s25, s25, s43
    s_mul_hi_u32         s43, s25, s42
    s_mul_i32            s25, s25, s42
.Ladd_t_off:
    s_add_u32            s6,  s6,  s25
    s_addc_u32           s7,  s7,  s43

    .irp reg, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39
        v_mov_b32_e32    \reg, 0
    .endr

    s_mov_b32            s26, 0

.Lkb_loop:
    global_load_b64      v[77:78], v73, s[8:9] offset:0
    s_waitcnt            vmcnt(0)
    v_lshrrev_b32_e32    v79, 16, v77
    v_lshrrev_b32_e32    v80, 16, v78
    v_cvt_f32_f16_e32    v77, v77
    v_cvt_f32_f16_e32    v87, v79
    v_cvt_f32_f16_e32    v79, v78
    v_mov_b32_e32        v78, v87
    v_cvt_f32_f16_e32    v80, v80

    s_mov_b32            s27, s16
.Lrot_tok_lp:
    s_cmp_lt_u32         s27, s50
    s_cbranch_scc0       .Lrot_tok_done

    // 32B-chunk XOR swizzle LDS store: i*256 + (((lane>>2) ^ (i&3)) << 5) + ((lane&3) << 3)
    s_and_b32            s25, s27, 3
    v_lshrrev_b32_e32    v94, 2, v1
    v_xor_b32_e32        v94, s25, v94
    v_lshlrev_b32_e32    v94, 5, v94
    v_and_b32_e32        v95, 3, v1
    v_lshlrev_b32_e32    v95, 3, v95
    v_add_nc_u32_e32     v94, v94, v95
    s_lshl_b32           s25, s27, 8
    v_add_nc_u32_e32     v94, s25, v94

    s_cmp_lt_u32         s27, s13
    s_cbranch_scc0       .Lrot_pad_zero

    s_lshl_b32           s25, s27, 2
    s_add_u32            s4,  s52, s25
    s_addc_u32           s5,  s53, 0
    s_load_b32           s42, s[4:5], 0x0
    s_waitcnt            lgkmcnt(0)

    s_lshl_b32           s25, s18, 2
    s_mul_i32            s43, s42, s25
    s_mul_hi_u32         s21, s42, s25
    s_add_u32            s4,  s10, s43
    s_addc_u32           s5,  s11, s21
    global_load_b128     v[83:86], v72, s[4:5] offset:0
    s_waitcnt            vmcnt(0)

    v_mul_f32_e32        v83, v77, v83
    v_mul_f32_e32        v84, v78, v84
    v_mul_f32_e32        v85, v79, v85
    v_mul_f32_e32        v86, v80, v86
    G11_FWHT128_V83_86
    v_mul_f32_e32        v83, s23, v83
    v_mul_f32_e32        v84, s23, v84
    v_mul_f32_e32        v85, s23, v85
    v_mul_f32_e32        v86, s23, v86
    v_cvt_f16_f32_e32    v87, v83
    v_cvt_f16_f32_e32    v89, v84
    v_perm_b32           v87, v89, v87, v74
    v_cvt_f16_f32_e32    v88, v85
    v_cvt_f16_f32_e32    v89, v86
    v_perm_b32           v88, v89, v88, v74
    ds_store_b64         v94, v[87:88] offset:0
    s_branch             .Lrot_tok_next

.Lrot_pad_zero:
    v_mov_b32_e32        v87, 0
    v_mov_b32_e32        v88, 0
    ds_store_b64         v94, v[87:88] offset:0

.Lrot_tok_next:
    s_add_u32            s27, s27, 8
    s_branch             .Lrot_tok_lp

.Lrot_tok_done:
    global_load_b32      v7,  v2, s[6:7] offset:0
    s_add_u32            s6,  s6, s22
    s_addc_u32           s7,  s7, 0
    global_load_b32      v81, v2, s[6:7] offset:0
    s_add_u32            s6,  s6, s22
    s_addc_u32           s7,  s7, 0
    global_load_b32      v94, v2, s[6:7] offset:0
    s_add_u32            s6,  s6, s22
    s_addc_u32           s7,  s7, 0
    global_load_b32      v95, v2, s[6:7] offset:0
    s_add_u32            s6,  s6, s22
    s_addc_u32           s7,  s7, 0
    s_waitcnt            lgkmcnt(0)
    s_barrier

    s_add_u32            s8,  s8,  s28
    s_addc_u32           s9,  s9,  0
    s_add_u32            s10, s10, s29
    s_addc_u32           s11, s11, 0

    PAIR1_WMMA_KTILE     0, v7,  v64, 0
    PAIR1_WMMA_KTILE     1, v81, v65, 0
    PAIR1_WMMA_KTILE     2, v94, v66, 0
    PAIR1_WMMA_KTILE     3, v95, v67, 0
    PAIR1_WMMA_KTILE     4, v7,  v64, 128
    PAIR1_WMMA_KTILE     5, v81, v65, 128
    PAIR1_WMMA_KTILE     6, v94, v66, 128
    PAIR1_WMMA_KTILE     7, v95, v67, 128

    s_barrier
    s_add_u32            s26, s26, 1
    s_cmp_lt_u32         s26, s17
    s_cbranch_scc1       .Lkb_loop

    // Epilogue: load svh_f32 * HAD_SCALE -> v[77:80]
    s_cmp_eq_u32         s20, 0
    s_cbranch_scc0       .Lld_up_svh
    s_load_b64           s[4:5], s[0:1], 0x28
    s_branch             .Lsvh_ptr_ok
.Lld_up_svh:
    s_load_b64           s[4:5], s[0:1], 0x38
.Lsvh_ptr_ok:
    s_load_b32           s41,      s[0:1], 0x88     // swiglu_limit
    s_load_b64           s[58:59], s[0:1], 0x00     // out_f32
    s_waitcnt            lgkmcnt(0)

    s_lshl_b32           s21, s3, 3
    s_add_u32            s4,  s4, s21
    s_addc_u32           s5,  s5, 0
    s_load_b64           s[4:5], s[4:5], 0x0
    s_waitcnt            lgkmcnt(0)
    s_lshl_b32           s21, s15, 8
    s_add_u32            s4,  s4, s21
    s_addc_u32           s5,  s5, 0
    global_load_b64      v[77:78], v73, s[4:5] offset:0
    s_waitcnt            vmcnt(0)

    v_lshrrev_b32_e32    v79, 16, v77
    v_lshrrev_b32_e32    v80, 16, v78
    v_cvt_f32_f16_e32    v77, v77
    v_cvt_f32_f16_e32    v87, v79
    v_cvt_f32_f16_e32    v79, v78
    v_mov_b32_e32        v78, v87
    v_cvt_f32_f16_e32    v80, v80
    v_mul_f32_e32        v77, s23, v77
    v_mul_f32_e32        v78, s23, v78
    v_mul_f32_e32        v79, s23, v79
    v_mul_f32_e32        v80, s23, v80

.macro MOE_GU_FINISH_1TOK lds_off, g0, g1, g2, g3
    s_cmp_lt_u32         s42, s13
    s_cbranch_scc0       .Lskip_tok_\@

    ds_load_b128         v[83:86], v82 offset:\lds_off
    s_waitcnt            lgkmcnt(0)
    G11_FWHT128_V83_86
    v_mul_f32_e32        v83, v83, v77
    v_mul_f32_e32        v84, v84, v78
    v_mul_f32_e32        v85, v85, v79
    v_mul_f32_e32        v86, v86, v80

    s_cmp_eq_u32         s20, 0
    s_cbranch_scc0       .Lup_store_\@

    s_cmp_eq_u32         s41, 0
    s_cbranch_scc1       .Lg_noclamp_\@
    s_bitcmp1_b32        s41, 31
    s_cbranch_scc1       .Lg_noclamp_\@
    v_min_f32_e32        v83, s41, v83
    v_min_f32_e32        v84, s41, v84
    v_min_f32_e32        v85, s41, v85
    v_min_f32_e32        v86, s41, v86
.Lg_noclamp_\@:
    s_mov_b32            s21, 0xBFB8AA3B
    v_mul_f32_e32        v87, s21, v83
    v_exp_f32_e32        v87, v87
    v_add_f32_e32        v87, 1.0, v87
    v_rcp_f32_e32        v87, v87
    v_mul_f32_e32        \g0, v83, v87
    v_mul_f32_e32        v87, s21, v84
    v_exp_f32_e32        v87, v87
    v_add_f32_e32        v87, 1.0, v87
    v_rcp_f32_e32        v87, v87
    v_mul_f32_e32        \g1, v84, v87
    v_mul_f32_e32        v87, s21, v85
    v_exp_f32_e32        v87, v87
    v_add_f32_e32        v87, 1.0, v87
    v_rcp_f32_e32        v87, v87
    v_mul_f32_e32        \g2, v85, v87
    v_mul_f32_e32        v87, s21, v86
    v_exp_f32_e32        v87, v87
    v_add_f32_e32        v87, 1.0, v87
    v_rcp_f32_e32        v87, v87
    v_mul_f32_e32        \g3, v86, v87
    s_branch             .Lskip_tok_\@

.Lup_store_\@:
    s_cmp_eq_u32         s41, 0
    s_cbranch_scc1       .Lu_noclamp_\@
    s_bitcmp1_b32        s41, 31
    s_cbranch_scc1       .Lu_noclamp_\@
    s_xor_b32            s21, s41, 0x80000000
    v_min_f32_e32        v83, s41, v83
    v_min_f32_e32        v84, s41, v84
    v_min_f32_e32        v85, s41, v85
    v_min_f32_e32        v86, s41, v86
    v_max_f32_e32        v83, s21, v83
    v_max_f32_e32        v84, s21, v84
    v_max_f32_e32        v85, s21, v85
    v_max_f32_e32        v86, s21, v86
.Lu_noclamp_\@:
    v_mul_f32_e32        v83, \g0, v83
    v_mul_f32_e32        v84, \g1, v84
    v_mul_f32_e32        v85, \g2, v85
    v_mul_f32_e32        v86, \g3, v86

    s_lshl_b32           s25, s42, 2
    s_add_u32            s4,  s52, s25
    s_addc_u32           s5,  s53, 0
    s_add_u32            s8,  s54, s25
    s_addc_u32           s9,  s55, 0
    s_load_b32           s21, s[4:5], 0x0
    s_load_b32           s25, s[8:9], 0x0
    s_waitcnt            lgkmcnt(0)

    s_mul_i32            s21, s21, s30
    s_add_u32            s21, s21, s25
    s_lshl_b32           s25, s19, 2
    s_mul_hi_u32         s43, s21, s25
    s_mul_i32            s21, s21, s25
    s_lshl_b32           s25, s15, 9
    s_add_u32            s21, s21, s25
    s_addc_u32           s43, s43, 0
    s_add_u32            s4,  s58, s21
    s_addc_u32           s5,  s59, s43
    global_store_b128    v72, v[83:86], s[4:5] offset:0
.Lskip_tok_\@:
.endm

.macro MOE_GU_EPILOGUE_MT mt, a0, a1, a2, a3, a4, a5, a6, a7, ga0, ga1, ga2, ga3, gb0, gb1, gb2, gb3
    s_cmp_lt_u32         \mt, s49
    s_cbranch_scc0       .Lafter_pass_ep
    ds_store_b32         v71, \a0 offset:0
    ds_store_b32         v71, \a1 offset:8
    ds_store_b32         v71, \a2 offset:16
    ds_store_b32         v71, \a3 offset:24
    ds_store_b32         v71, \a4 offset:32
    ds_store_b32         v71, \a5 offset:40
    ds_store_b32         v71, \a6 offset:48
    ds_store_b32         v71, \a7 offset:56
    s_waitcnt            lgkmcnt(0)
    s_barrier
    s_add_u32            s42, s16, (\mt * 16)
    MOE_GU_FINISH_1TOK   0,    \ga0, \ga1, \ga2, \ga3
    s_add_u32            s42, s16, (\mt * 16 + 8)
    MOE_GU_FINISH_1TOK   4096, \gb0, \gb1, \gb2, \gb3
    .if \mt < 3
        s_barrier
    .endif
.endm

    MOE_GU_EPILOGUE_MT   0, v8,  v9,  v10, v11, v12, v13, v14, v15, v96,  v97,  v98,  v99,  v100, v101, v102, v103
    MOE_GU_EPILOGUE_MT   1, v16, v17, v18, v19, v20, v21, v22, v23, v104, v105, v106, v107, v108, v109, v110, v111
    MOE_GU_EPILOGUE_MT   2, v24, v25, v26, v27, v28, v29, v30, v31, v112, v113, v114, v115, v116, v117, v118, v119
    MOE_GU_EPILOGUE_MT   3, v32, v33, v34, v35, v36, v37, v38, v39, v120, v121, v122, v123, v124, v125, v126, v127

.Lafter_pass_ep:
    s_cmp_eq_u32         s20, 0
    s_cbranch_scc0       .Lexit
    s_barrier
    s_mov_b32            s20, 1
    s_branch             .Lpass_start

.Lexit:
    s_endpgm
.Lfunc_end0:
.size k_stq_pair1_wmma_moe_gu, .Lfunc_end0 - k_stq_pair1_wmma_moe_gu

.rodata
.p2align 6
.amdhsa_kernel k_stq_pair1_wmma_moe_gu
    .amdhsa_group_segment_fixed_size 16384
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 144
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 128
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
  - .name:           k_stq_pair1_wmma_moe_gu
    .symbol:         k_stq_pair1_wmma_moe_gu.kd
    .kernarg_segment_size: 144
    .group_segment_fixed_size: 16384
    .private_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .wavefront_size: 32
    .sgpr_count:     68
    .vgpr_count:     128
    .max_flat_workgroup_size: 256
...
.end_amdgpu_metadata
