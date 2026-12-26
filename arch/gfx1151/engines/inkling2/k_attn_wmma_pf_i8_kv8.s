// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/inkling2/k_attn_wmma_pf_i8_kv8.s
// Native RDNA3.5 (gfx1151) Cooperative Hybrid INT8-QK / FP16-PV WMMA Flash-GQA
// prefill attention on 8.5-bit affine KV8 cache (bits=8, group_size=64).
//
// Opt-in KV8 + INT8 WMMA path (--wmma-i8 --kv8 / PLASM_WMMA_I8=1 PLASM_KV8=1):
//   - Split K-loop: zero-branch software-pipelined far-range loop (dist >= 1024)
//     + 2-barrier near-range loop (SWA-1024, rel_bias, causal mask, partial tail)
//   - QK (INT8 WMMA, 2x peak TOPS): reads KV8 K_q_u8 directly via 1x b128 +
//     1x b64 sb_f16 into XOR-swizzled LDS (zero K dequant); 8x ping-pong
//     v_wmma_i32_16x16x16_iu8 + single q_scale + hoisted q_gsum0/1 + VOPD dequant
//   - PV (FP16 WMMA): loads KV8 V via 1x b128 + 1x b32 sb_f16 -> 24-op packed
//     FP16x2 v_pk_fma_f16 dequant + 1-cycle DPP row_xmask:8 -> zero-conflict
//     LDS_VT_F16 (48 B row stride); 4-bpermute v_cvt_pk_rtz_f16_f32 P pack;
//     8x ping-pong v_wmma_f32_16x16x16_f16 directly into F32 O[8..71]
//   - All loader offsets precomputed once in v1, v119, v150..v153; 160 VGPRs
//
// Launch: block_x=192, grid_x=ceil(B/32)*8*192, lds_bytes=12288, vgprs=160
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_attn_wmma_pf_i8_kv8
.p2align 8
.type k_attn_wmma_pf_i8_kv8,@function

// LDS map during loop (10,368 B <= 12,288 B; epilogue reuses 0..12287): (see k_attn_wmma_pf_i8.s)
//   0     .. 2,047 : K_u8[16, 128] (16B XOR swizzle: pos*128 + ((pos&7)^db)*16)
//   2,048 .. 2,303 : interleaved K_s0, K_b0, K_s1, K_b1 (64 B each)
//   4,096 .. 10,367: V_T_f16[8, 16, 16] (db stride 784 B, row stride 48 B)
.set LDS_K_U8,   0
.set LDS_K_S0,   2048
.set LDS_K_B0,   2112
.set LDS_K_S1,   2176
.set LDS_K_B1,   2240
.set LDS_VT_F16, 4096

// Quantize 4 floats -> packed i8x4 in dst (Q setup only). Uses s25=0xFF, s41=+127, s42=-127.
.macro QUANT4_I8_PACK dst, f0, f1, f2, f3, vinv, vt0, vt1
    v_mul_f32_e32   \vt0, \f0, \vinv
    v_rndne_f32_e32 \vt0, \vt0
    v_min_f32_e32   \vt0, s41, \vt0
    v_max_f32_e32   \vt0, s42, \vt0
    v_cvt_i32_f32_e32 \dst, \vt0
    v_and_b32_e32   \dst, s25, \dst

    v_mul_f32_e32   \vt0, \f1, \vinv
    v_rndne_f32_e32 \vt0, \vt0
    v_min_f32_e32   \vt0, s41, \vt0
    v_max_f32_e32   \vt0, s42, \vt0
    v_cvt_i32_f32_e32 \vt1, \vt0
    v_and_b32_e32   \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 8, \vt1
    v_or_b32_e32    \dst, \dst, \vt1

    v_mul_f32_e32   \vt0, \f2, \vinv
    v_rndne_f32_e32 \vt0, \vt0
    v_min_f32_e32   \vt0, s41, \vt0
    v_max_f32_e32   \vt0, s42, \vt0
    v_cvt_i32_f32_e32 \vt1, \vt0
    v_and_b32_e32   \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 16, \vt1
    v_or_b32_e32    \dst, \dst, \vt1

    v_mul_f32_e32   \vt0, \f3, \vinv
    v_rndne_f32_e32 \vt0, \vt0
    v_min_f32_e32   \vt0, s41, \vt0
    v_max_f32_e32   \vt0, s42, \vt0
    v_cvt_i32_f32_e32 \vt1, \vt0
    v_and_b32_e32   \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 24, \vt1
    v_or_b32_e32    \dst, \dst, \vt1
.endm

// Dequantize 4 u8 bytes -> 2 packed FP16x2 VGPRs via 1024+u8 trick + v_pk_fma_f16.
// Uses s45=0x64646464, s51=0x04010400, s52=0x04030402, s53=0xE400E400.
.macro DEQUANT4_PACK2_F16_S src_v, sb_v, dst0, dst1, t0, t1
    v_perm_b32   \t0, s45, \src_v, s51
    v_perm_b32   \t1, s45, \src_v, s52
    v_pk_add_f16 \t0, \t0, s53
    v_pk_add_f16 \t1, \t1, s53
    v_pk_fma_f16 \dst0, \t0, \sb_v, \sb_v op_sel:[0,0,1] op_sel_hi:[1,0,1]
    v_pk_fma_f16 \dst1, \t1, \sb_v, \sb_v op_sel:[0,0,1] op_sel_hi:[1,0,1]
.endm

// Compute near-range tile pointers (64-bit safe, handles SWA ring-2048): (see k_attn_wmma_pf_i8.s)
//   s[32:33]=K_q, s[34:35]=V_q, s[58:59]=K_sb, s[60:61]=V_sb
.macro COMPUTE_KV_PTRS
    s_mov_b32 s19, s24
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lslot_ok_\@
    s_and_b32 s19, s19, s47
.Lslot_ok_\@:
    s_lshl_b32 s32, s19, 10
    s_lshr_b32 s33, s19, 22
    s_add_u32  s34, s14, s32
    s_addc_u32 s35, s15, s33
    s_add_u32  s32, s12, s32
    s_addc_u32 s33, s13, s33
    s_lshl_b32 s58, s19, 6
    s_lshr_b32 s59, s19, 26
    s_add_u32  s60, s56, s58
    s_addc_u32 s61, s57, s59
    s_add_u32  s58, s54, s58
    s_addc_u32 s59, s55, s59
.endm

// Full-tile K load -> v[154:159] (1x b128 q_u8 + 1x b64 sb on s40=0x01010101 lanes).
.macro FAR_ISSUE_K_KV8
    global_load_b128 v[154:157], v1, s[32:33] offset:0
    s_and_saveexec_b32 s31, s40
    global_load_b64  v[158:159], v150, s[58:59] offset:0
    s_mov_b32 exec_lo, s31
.endm

// Full-tile V load -> v[154:158] (1x b128 q_u8 + 1x b32 sb_f16).
.macro FAR_ISSUE_V_KV8
    global_load_b128 v[154:157], v1,   s[34:35] offset:0
    global_load_b32  v158,       v119, s[60:61] offset:0
.endm

// Partial-safe K load -> v[154:159].
.macro NEAR_ISSUE_K_KV8
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s27, s19
    s_cbranch_scc0 .Lk_part_\@
    FAR_ISSUE_K_KV8
    s_branch .Lk_done_\@
.Lk_part_\@:
    .irp zr, 154,155,156,157,158,159
        v_mov_b32_e32 v\zr, 0
    .endr
    v_lshrrev_b32_e32 v128, 3, v0
    v_add_nc_u32_e32  v128, s24, v128
    v_cmp_ge_u32_e32  vcc_lo, s27, v128
    s_and_saveexec_b32 s31, vcc_lo
    global_load_b128 v[154:157], v1, s[32:33] offset:0
    s_and_saveexec_b32 s19, s40
    global_load_b64  v[158:159], v150, s[58:59] offset:0
    s_mov_b32 exec_lo, s31
.Lk_done_\@:
.endm

// Partial-safe V load -> v[154:158].
.macro NEAR_ISSUE_V_KV8
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s27, s19
    s_cbranch_scc0 .Lv_part_\@
    FAR_ISSUE_V_KV8
    s_branch .Lv_done_\@
.Lv_part_\@:
    .irp zr, 154,155,156,157,158
        v_mov_b32_e32 v\zr, 0
    .endr
    v_lshrrev_b32_e32 v128, 3, v0
    v_add_nc_u32_e32  v128, s24, v128
    v_cmp_ge_u32_e32  vcc_lo, s27, v128
    s_and_saveexec_b32 s31, vcc_lo
    FAR_ISSUE_V_KV8
    s_mov_b32 exec_lo, s31
.Lv_done_\@:
.endm

// Stage K_u8 (v[154:157]) + interleaved K_sb (v[158:159]) -> LDS via precomputed v151, v152.
.macro STAGE_K_LDS_COOP
    ds_store_b128 v151, v[154:157] offset:LDS_K_U8
    s_and_saveexec_b32 s31, s40
    v_cvt_f32_f16_e64 v128, v158
    v_lshrrev_b32_e32 v129, 16, v158
    v_cvt_f32_f16_e64 v129, v129
    v_cvt_f32_f16_e64 v130, v159
    v_lshrrev_b32_e32 v131, 16, v159
    v_cvt_f32_f16_e64 v131, v131
    ds_store_b32      v152, v128 offset:LDS_K_S0
    ds_store_b32      v152, v129 offset:LDS_K_B0
    ds_store_b32      v152, v130 offset:LDS_K_S1
    ds_store_b32      v152, v131 offset:LDS_K_B1
    s_mov_b32 exec_lo, s31
.endm

// Dequantize V[16,128] (v[154:158]) -> FP16, swap halves via 1-cycle DPP row_xmask:8,
// pack (pos0, pos1) pairs and store 8x b32 into LDS_VT_F16 via precomputed v153.
// Preserves v[72:79] and v[150:153]. Uses v[128:139].
.macro STAGE_VT_F16_COOP
    DEQUANT4_PACK2_F16_S v154, v158, v128, v129, v136, v137
    DEQUANT4_PACK2_F16_S v155, v158, v130, v131, v136, v137
    DEQUANT4_PACK2_F16_S v156, v158, v132, v133, v136, v137
    DEQUANT4_PACK2_F16_S v157, v158, v134, v135, v136, v137

    s_mov_b32 vcc_lo, s41                   // VCC = even_p (0x00FF00FF)
    v_cndmask_b32_e32 v136, v128, v132, vcc_lo
    v_cndmask_b32_e32 v137, v129, v133, vcc_lo
    v_cndmask_b32_e32 v138, v130, v134, vcc_lo
    v_cndmask_b32_e32 v139, v131, v135, vcc_lo
    v_mov_b32_dpp     v136, v136 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp     v137, v137 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp     v138, v138 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp     v139, v139 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_cndmask_b32_e32 v128, v136, v128, vcc_lo
    v_cndmask_b32_e32 v129, v137, v129, vcc_lo
    v_cndmask_b32_e32 v130, v138, v130, vcc_lo
    v_cndmask_b32_e32 v131, v139, v131, vcc_lo
    v_cndmask_b32_e32 v132, v132, v136, vcc_lo
    v_cndmask_b32_e32 v133, v133, v137, vcc_lo
    v_cndmask_b32_e32 v134, v134, v138, vcc_lo
    v_cndmask_b32_e32 v135, v135, v139, vcc_lo

    v_perm_b32   v136, v132, v128, s42
    v_perm_b32   v137, v132, v128, s43
    v_perm_b32   v138, v133, v129, s42
    v_perm_b32   v139, v133, v129, s43
    ds_store_b32 v153, v136 offset:(0 * 48)
    ds_store_b32 v153, v137 offset:(1 * 48)
    ds_store_b32 v153, v138 offset:(2 * 48)
    ds_store_b32 v153, v139 offset:(3 * 48)

    v_perm_b32   v136, v134, v130, s42
    v_perm_b32   v137, v134, v130, s43
    v_perm_b32   v138, v135, v131, s42
    v_perm_b32   v139, v135, v131, s43
    ds_store_b32 v153, v136 offset:(4 * 48)
    ds_store_b32 v153, v137 offset:(5 * 48)
    ds_store_b32 v153, v138 offset:(6 * 48)
    ds_store_b32 v153, v139 offset:(7 * 48)
.endm

// 8x ping-pong INT8 QK WMMA (u8 x i8) + single-q_scale ping-pong VOPD affine dequant -> v[72:79].
// Preserves v[112:119] and v[150:159] (precomputed addrs & in-flight V[t]). Uses v[120:145].
.macro QK_I8_WMMA_AND_DEQUANT
    ds_load_b128 v[128:131], v2   offset:0
    ds_load_b128 v[132:135], v7   offset:0
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[80:83], 0 neg_lo:[0,1,0]
    ds_load_b128 v[128:131], v114 offset:0

    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[132:135], v[84:87], v[72:79] neg_lo:[0,1,0]
    ds_load_b128 v[132:135], v115 offset:0

    v_xor_b32_e32 v2,   64, v2
    v_xor_b32_e32 v7,   64, v7
    v_xor_b32_e32 v114, 64, v114
    v_xor_b32_e32 v115, 64, v115

    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[128:131], v[88:91], v[72:79] neg_lo:[0,1,0]
    ds_load_b128 v[128:131], v2   offset:0
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[132:135], v[92:95], v[72:79] neg_lo:[0,1,0]
    ds_load_b128 v[132:135], v7   offset:0

    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[120:127], v[128:131], v[96:99], 0 neg_lo:[0,1,0]
    ds_load_b128 v[128:131], v114 offset:0

    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[120:127], v[132:135], v[100:103], v[120:127] neg_lo:[0,1,0]
    ds_load_b128 v[132:135], v115 offset:0

    v_xor_b32_e32 v2,   64, v2
    v_xor_b32_e32 v7,   64, v7
    v_xor_b32_e32 v114, 64, v114
    v_xor_b32_e32 v115, 64, v115

    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[120:127], v[128:131], v[104:107], v[120:127] neg_lo:[0,1,0]
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[120:127], v[132:135], v[108:111], v[120:127] neg_lo:[0,1,0]

    // Ping-pong VOPD affine dequant: v118 = half*32, q_scale in v112(b0)/v113(b1),
    // q_gsum0 in v116(b0), q_gsum1 in v117(b1).
    ds_load_b128 v[136:139], v118 offset:(LDS_K_S0 + 0)
    ds_load_b128 v[140:143], v118 offset:(LDS_K_S0 + 16)
    .irp sr, 0,1,2,3,4,5,6,7
        v_cvt_f32_i32_e32 v[72 + \sr],  v[72 + \sr]
        v_cvt_f32_i32_e32 v[120 + \sr], v[120 + \sr]
    .endr

    s_waitcnt lgkmcnt(1)
    v_dual_mul_f32 v72, v136, v72 :: v_dual_mul_f32 v73, v137, v73
    v_dual_mul_f32 v74, v138, v74 :: v_dual_mul_f32 v75, v139, v75
    ds_load_b128 v[136:139], v118 offset:(LDS_K_S1 + 0)

    s_waitcnt lgkmcnt(1)
    v_dual_mul_f32 v76, v140, v76 :: v_dual_mul_f32 v77, v141, v77
    v_dual_mul_f32 v78, v142, v78 :: v_dual_mul_f32 v79, v143, v79
    ds_load_b128 v[140:143], v118 offset:(LDS_K_S1 + 16)

    s_waitcnt lgkmcnt(1)
    v_dual_fmac_f32 v72, v120, v136 :: v_dual_fmac_f32 v73, v121, v137
    v_dual_fmac_f32 v74, v122, v138 :: v_dual_fmac_f32 v75, v123, v139
    ds_load_b128 v[136:139], v118 offset:(LDS_K_B0 + 0)
    v_dual_mul_f32  v72, v112, v72  :: v_dual_mul_f32  v73, v113, v73
    v_dual_mul_f32  v74, v112, v74  :: v_dual_mul_f32  v75, v113, v75

    s_waitcnt lgkmcnt(1)
    v_dual_fmac_f32 v76, v124, v140 :: v_dual_fmac_f32 v77, v125, v141
    v_dual_fmac_f32 v78, v126, v142 :: v_dual_fmac_f32 v79, v127, v143
    ds_load_b128 v[140:143], v118 offset:(LDS_K_B0 + 16)
    v_dual_mul_f32  v76, v112, v76  :: v_dual_mul_f32  v77, v113, v77
    v_dual_mul_f32  v78, v112, v78  :: v_dual_mul_f32  v79, v113, v79

    // S += q_gsum0 * K_b0 (v116 bank 0, v145 bank 1)
    v_mov_b32_e32 v145, v116
    s_waitcnt lgkmcnt(1)
    v_dual_fmac_f32 v72, v116, v136 :: v_dual_fmac_f32 v73, v145, v137
    v_dual_fmac_f32 v74, v116, v138 :: v_dual_fmac_f32 v75, v145, v139
    ds_load_b128 v[136:139], v118 offset:(LDS_K_B1 + 0)

    s_waitcnt lgkmcnt(1)
    v_dual_fmac_f32 v76, v116, v140 :: v_dual_fmac_f32 v77, v145, v141
    v_dual_fmac_f32 v78, v116, v142 :: v_dual_fmac_f32 v79, v145, v143
    ds_load_b128 v[140:143], v118 offset:(LDS_K_B1 + 16)

    // S += q_gsum1 * K_b1 (v144 bank 0, v117 bank 1)
    v_mov_b32_e32 v144, v117
    s_waitcnt lgkmcnt(1)
    v_dual_fmac_f32 v72, v144, v136 :: v_dual_fmac_f32 v73, v117, v137
    v_dual_fmac_f32 v74, v144, v138 :: v_dual_fmac_f32 v75, v117, v139

    s_waitcnt lgkmcnt(0)
    v_dual_fmac_f32 v76, v144, v140 :: v_dual_fmac_f32 v77, v117, v141
    v_dual_fmac_f32 v78, v144, v142 :: v_dual_fmac_f32 v79, v117, v143
.endm

// Skip-rescale online softmax + 4-bpermute replicated FP16x2 P pack -> v[72:79]. (see k_attn_wmma_pf.s)
// Preserves v[112:119] and v[150:159] (in-flight K[t+1]). Uses v[128:143].
.macro ONLINE_SOFTMAX_F16_SKIP
    v_dual_max_f32 v128, v72, v73 :: v_dual_max_f32 v129, v74, v75
    v_dual_max_f32 v130, v76, v77 :: v_dual_max_f32 v131, v78, v79
    v_dual_max_f32 v128, v128, v129 :: v_dual_max_f32 v131, v130, v131
    v_max_f32_e32  v128, v128, v131
    ds_bpermute_b32 v129, v4, v128
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32 v128, v128, v129

    v_cmp_gt_f32_e32 vcc_lo, v128, v5
    s_cbranch_vccz .Lsm_no_resc_\@

    v_max_f32_e32 v133, v5, v128
    v_sub_f32_e32 v132, v5, v133
    v_mul_f32_e32 v132, s50, v132
    v_exp_f32_e32 v132, v132
    v_mov_b32_e32 v5,   v133
    v_mul_f32_e32 v6,   v6, v132
    v_mov_b32_e32 v133, v132
    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v132, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v133, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v132, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v133, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v132, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v133, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v132, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v133, v[\ob + 7]
    .endr

.Lsm_no_resc_\@:
    v_mul_f32_e32 v132, 0xBFB8AA3B, v5
    v_mov_b32_e32 v133, v132
    v_dual_fmamk_f32 v72, v72, 0x3FB8AA3B, v132 :: v_dual_fmamk_f32 v73, v73, 0x3FB8AA3B, v133
    v_dual_fmamk_f32 v74, v74, 0x3FB8AA3B, v132 :: v_dual_fmamk_f32 v75, v75, 0x3FB8AA3B, v133
    v_dual_fmamk_f32 v76, v76, 0x3FB8AA3B, v132 :: v_dual_fmamk_f32 v77, v77, 0x3FB8AA3B, v133
    v_dual_fmamk_f32 v78, v78, 0x3FB8AA3B, v132 :: v_dual_fmamk_f32 v79, v79, 0x3FB8AA3B, v133
    .irp sreg, v72, v73, v74, v75, v76, v77, v78, v79
        v_exp_f32_e32 \sreg, \sreg
    .endr

    v_dual_add_f32 v128, v72, v73 :: v_dual_add_f32 v129, v74, v75
    v_dual_add_f32 v130, v76, v77 :: v_dual_add_f32 v131, v78, v79
    v_dual_add_f32 v128, v128, v129 :: v_dual_add_f32 v131, v130, v131
    v_add_f32_e32  v128, v128, v131
    ds_bpermute_b32 v129, v4, v128
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v128, v128, v129
    v_add_f32_e32 v6,   v6,   v128

    // 4x v_cvt_pk_rtz_f16_f32 + 4x bpermute + 8x cndmask + 8x v_perm -> replicated v[72:79]
    v_cvt_pk_rtz_f16_f32_e32 v72, v72, v73
    v_cvt_pk_rtz_f16_f32_e32 v73, v74, v75
    v_cvt_pk_rtz_f16_f32_e32 v74, v76, v77
    v_cvt_pk_rtz_f16_f32_e32 v75, v78, v79
    ds_bpermute_b32 v128, v4, v72
    ds_bpermute_b32 v129, v4, v73
    ds_bpermute_b32 v130, v4, v74
    ds_bpermute_b32 v131, v4, v75
    s_mov_b32 vcc_lo, s62                   // half == 0 mask (0x0000FFFF)
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e32 v132, v128, v72, vcc_lo
    v_cndmask_b32_e32 v136, v72, v128, vcc_lo
    v_cndmask_b32_e32 v133, v129, v73, vcc_lo
    v_cndmask_b32_e32 v137, v73, v129, vcc_lo
    v_cndmask_b32_e32 v134, v130, v74, vcc_lo
    v_cndmask_b32_e32 v138, v74, v130, vcc_lo
    v_cndmask_b32_e32 v135, v131, v75, vcc_lo
    v_cndmask_b32_e32 v139, v75, v131, vcc_lo
    v_perm_b32 v72, v136, v132, s42
    v_perm_b32 v73, v136, v132, s43
    v_perm_b32 v74, v137, v133, s42
    v_perm_b32 v75, v137, v133, s43
    v_perm_b32 v76, v138, v134, s42
    v_perm_b32 v77, v138, v134, s43
    v_perm_b32 v78, v139, v135, s42
    v_perm_b32 v79, v139, v135, s43
.endm

// Continuous ping-pong O += V_T @ P^T (8 FP16 WMMAs directly into F32 O[8..71]).
// Preserves v[112:119] and v[150:159] (in-flight K[t+1]). Uses v[128:143].
.macro WMMA_PV_FP16_PIPELINED
    ds_load_b128 v[128:131], v3 offset:(0 * 784 + 0)
    ds_load_b128 v[132:135], v3 offset:(0 * 784 + 16)
    ds_load_b128 v[136:139], v3 offset:(1 * 784 + 0)
    ds_load_b128 v[140:143], v3 offset:(1 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[8:15],  v[128:135], v[72:79], v[8:15]
    ds_load_b128 v[128:131], v3 offset:(2 * 784 + 0)
    ds_load_b128 v[132:135], v3 offset:(2 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[16:23], v[136:143], v[72:79], v[16:23]
    ds_load_b128 v[136:139], v3 offset:(3 * 784 + 0)
    ds_load_b128 v[140:143], v3 offset:(3 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[24:31], v[128:135], v[72:79], v[24:31]
    ds_load_b128 v[128:131], v3 offset:(4 * 784 + 0)
    ds_load_b128 v[132:135], v3 offset:(4 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[32:39], v[136:143], v[72:79], v[32:39]
    ds_load_b128 v[136:139], v3 offset:(5 * 784 + 0)
    ds_load_b128 v[140:143], v3 offset:(5 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[40:47], v[128:135], v[72:79], v[40:47]
    ds_load_b128 v[128:131], v3 offset:(6 * 784 + 0)
    ds_load_b128 v[132:135], v3 offset:(6 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[48:55], v[136:143], v[72:79], v[48:55]
    ds_load_b128 v[136:139], v3 offset:(7 * 784 + 0)
    ds_load_b128 v[140:143], v3 offset:(7 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[56:63], v[128:135], v[72:79], v[56:63]
    s_waitcnt lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[64:71], v[136:143], v[72:79], v[64:71]
.endm

// Interior staggered VOPD rel_bias chunk c (0..3). Preserves v[150:159]. (see k_attn_wmma_pf_i8.s)
// Uses v148 = col * 34304, v149 = d0 * 64, v[128:139] + v[140:141].
.macro REL_BIAS_FAST_CHUNK4 c
    global_load_b128 v[128:131], v148, s[36:37] offset:(\c * 16)
    v_mov_b32_e32    v140, v149
    v_add_nc_u32_e32 v141, s48, v140
    global_load_b128 v[132:135], v140, s[8:9] offset:(\c * 16)
    global_load_b128 v[136:139], v141, s[8:9] offset:(\c * 16)
    .irp rp, 0, 1, 2, 3
        s_waitcnt vmcnt(0)
        v_fmac_f32_e32  v[72 + \rp*2], v128, v132
        v_dual_fmac_f32 v[72 + \rp*2], v129, v133 :: v_dual_fmac_f32 v[73 + \rp*2], v128, v136
        v_dual_fmac_f32 v[72 + \rp*2], v130, v134 :: v_dual_fmac_f32 v[73 + \rp*2], v129, v137
        v_dual_fmac_f32 v[72 + \rp*2], v131, v135 :: v_dual_fmac_f32 v[73 + \rp*2], v130, v138
        v_fmac_f32_e32  v[73 + \rp*2], v131, v139
        .if \rp < 3
            v_add_nc_u32_e32 v140, s48, v141
            v_add_nc_u32_e32 v141, s48, v140
            global_load_b128 v[132:135], v140, s[8:9] offset:(\c * 16)
            global_load_b128 v[136:139], v141, s[8:9] offset:(\c * 16)
        .endif
    .endr
.endm

// Inline Wave32 FP32 -> Q8_1 quantizer using v[80:91] and s[40:45].
.macro GATE_QUANT_IK val_v, gate_v
    v_mul_f32_e32 \gate_v, 0xBFB8AA3B, \gate_v
    v_exp_f32_e32 \gate_v, \gate_v
    v_add_f32_e32 \gate_v, 1.0, \gate_v
    v_rcp_f32_e32 \gate_v, \gate_v
    v_mul_f32_e32 \val_v, \val_v, \gate_v

    v_and_b32_e32 v80, 31, v0
    v_lshrrev_b32_e32 v81, 5, v6
    v_readfirstlane_b32 s42, v81
    s_mul_i32 s42, s42, 40
    s_add_u32  s40, s34, s42
    s_addc_u32 s41, s35, 0

    s_mov_b32 s42, 0x7FFFFFFF
    v_and_b32_e32 v81, s42, \val_v
    v_max_f32_dpp v81, v81, v81 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v81, v81, v81 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v81, v81, v81 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v81, v81, v81 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_xor_b32_e32 v82, 16, v80
    v_lshlrev_b32_e32 v82, 2, v82
    ds_bpermute_b32 v83, v82, v81
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32 v81, v81, v83

    v_mul_f32_e32 v84, 0x3C010204, v81
    v_rcp_f32_e32 v82, v81
    v_mul_f32_e32 v82, 0x42FE0000, v82
    v_cmp_lt_f32_e32 vcc_lo, 0, v81
    v_cndmask_b32_e32 v82, 0, v82, vcc_lo

    v_mul_f32_e32 v83, \val_v, v82
    v_rndne_f32_e32 v83, v83
    s_mov_b32 s42, 0x42FE0000
    s_mov_b32 s43, 0xC2FE0000
    v_min_f32_e32 v83, s42, v83
    v_max_f32_e32 v83, s43, v83
    v_cvt_i32_f32_e32 v85, v83

    v_mov_b32_e32 v86, v83
    v_add_f32_dpp v86, v86, v86 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v86, v86, v86 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v86, v86, v86 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v86, v86, v86 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_xor_b32_e32 v82, 16, v80
    v_lshlrev_b32_e32 v82, 2, v82
    ds_bpermute_b32 v87, v82, v86
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v86, v86, v87
    v_mul_f32_e32 v86, v84, v86

    s_mov_b32 s42, 0xFF
    v_and_b32_e32 v85, s42, v85
    v_lshlrev_b32_e32 v82, 4, v80
    v_add_nc_u32_e32 v83, 4, v82
    v_add_nc_u32_e32 v87, 8, v82
    v_add_nc_u32_e32 v81, 12, v82
    ds_bpermute_b32 v88, v82, v85
    ds_bpermute_b32 v89, v83, v85
    ds_bpermute_b32 v90, v87, v85
    ds_bpermute_b32 v91, v81, v85
    s_waitcnt lgkmcnt(0)

    v_lshlrev_b32_e32 v89, 8, v89
    v_or_b32_e32 v88, v88, v89
    v_lshlrev_b32_e32 v90, 16, v90
    v_or_b32_e32 v88, v88, v90
    v_lshlrev_b32_e32 v91, 24, v91
    v_or_b32_e32 v88, v88, v91

    v_lshlrev_b32_e32 v82, 2, v80
    v_cmp_gt_u32_e32 vcc_lo, 8, v80
    s_and_saveexec_b32 s44, vcc_lo
    global_store_b32 v82, v88, s[40:41] offset:8

    v_cmp_eq_u32_e32 vcc_lo, 0, v80
    s_and_saveexec_b32 s45, vcc_lo
    global_store_b32 v82, v84, s[40:41] offset:0
    global_store_b32 v82, v86, s[40:41] offset:4
    s_mov_b32 exec_lo, s44
.endm

k_attn_wmma_pf_i8_kv8:
    s_load_b256 s[4:11],  s[0:1], 0x0
    s_load_b256 s[12:19], s[0:1], 0x20
    s_waitcnt lgkmcnt(0)
    s_mov_b32 s53, s19                      // s53 = kv_cap (temp until KV8 bases computed)
    s_cmp_eq_u32 s16, 0
    s_cbranch_scc1 .Lexit

    s_and_b32  s20, s2, 7
    s_lshr_b32 s2,  s2, 3
    s_lshl_b32 s2,  s2, 5

    s_cmp_lt_u32 s2, s16
    s_cbranch_scc0 .Lexit

    s_sub_u32 s44, s16, s2
    s_cmp_lt_u32 s44, 32
    s_cbranch_scc1 .Lwgnq_ok
    s_mov_b32 s44, 32
.Lwgnq_ok:

    v_lshrrev_b32_e32 v128, 5, v0
    v_readfirstlane_b32 s21, v128
    s_mov_b32 s45, 0
    s_mov_b32 s22, s21
    s_cmp_lt_u32 s21, 3
    s_cbranch_scc1 .Lqsub_ok
    s_mov_b32 s45, 1
    s_sub_u32 s22, s21, 3
.Lqsub_ok:
    s_mul_i32 s19, s20, 3
    s_add_u32 s22, s19, s22

    s_add_u32 s26, s17, s2
    s_add_u32 s27, s26, s44
    s_sub_u32 s27, s27, 1

    s_lshl_b32 s19, s45, 4
    s_add_u32  s2,  s2,  s19
    s_mov_b32  s23, 0
    s_cmp_lt_u32 s2, s16
    s_cbranch_scc0 .Lsubnq_ok
    s_sub_u32 s23, s16, s2
    s_cmp_lt_u32 s23, 16
    s_cbranch_scc1 .Lsubnq_ok
    s_mov_b32 s23, 16
.Lsubnq_ok:
    s_add_u32 s49, s17, s2

    s_mov_b32    s19, 3840
    s_mul_i32    s32, s2, s19
    s_mul_hi_u32 s33, s2, s19
    s_add_u32    s4,  s4, s32
    s_addc_u32   s5,  s5, s33

    s_mov_b32    s19, 34304
    s_mul_i32    s32, s2, s19
    s_mul_hi_u32 s33, s2, s19
    s_add_u32    s6,  s6, s32
    s_addc_u32   s7,  s7, s33

    s_lshl_b32 s32, s22, 6
    s_add_u32  s19, s32, 12288
    s_add_u32  s36, s6,  s19
    s_addc_u32 s37, s7,  0

    s_lshl_b32 s32, s22, 9
    s_add_u32  s19, s32, 13824
    s_add_u32  s38, s6,  s19
    s_addc_u32 s39, s7,  0

    s_mul_i32  s32, s2,  96
    s_lshl_b32 s19, s22, 2
    s_add_u32  s32, s32, s19
    s_add_u32  s10, s10, s32
    s_addc_u32 s11, s11, 0

    // KV8 bases (64-bit safe): s[54:55]=k_sb_base, s[56:57]=v_sb_base
    s_lshl_b32 s32, s53, 10
    s_lshr_b32 s33, s53, 22
    s_lshl_b32 s19, s20, 3
    s_add_u32  s32, s32, s19
    s_addc_u32 s33, s33, 0
    s_add_u32  s54, s12, s32
    s_addc_u32 s55, s13, s33
    s_add_u32  s56, s14, s32
    s_addc_u32 s57, s15, s33

    s_lshl_b32 s19, s20, 7
    s_add_u32  s12, s12, s19
    s_addc_u32 s13, s13, 0
    s_add_u32  s14, s14, s19
    s_addc_u32 s15, s15, 0

    // Q-setup scalar constants (s40..s42 overwritten with loop masks after Q quant)
    s_mov_b32 s25, 0xFF
    s_mov_b32 s29, 0xF1000000
    s_mov_b32 s40, 0x7FFFFFFF
    s_mov_b32 s41, 0x42FE0000
    s_mov_b32 s42, 0xC2FE0000

    v_and_b32_e32     v128, 31, v0
    v_and_b32_e32     v1,   15, v128
    v_xor_b32_e32     v4,   16, v128
    v_lshlrev_b32_e32 v4,   2,  v4

    v_cmp_gt_u32_e32 vcc_lo, s23, v1
    s_mov_b32 s28, vcc_lo

    v_mov_b32_e32 v5, 0
    s_mov_b32     s19, 96
    v_mul_lo_u32  v129, v1, s19
    s_and_saveexec_b32 s31, s28
    global_load_b32 v5, v129, s[10:11] offset:0
    s_mov_b32 exec_lo, s31
    v_mov_b32_e32 v6, 1.0

    // Load Q[q0_w + col, h, 0..127] (replicated): single maxabs -> v112, q_gsum0 -> v116, q_gsum1 -> v117
    s_lshl_b32 s19, s22, 9
    s_add_u32  s32, s6, s19
    s_addc_u32 s33, s7, 0
    s_mov_b32  s19, 34304
    v_mul_lo_u32 v72, v1, s19

    v_mov_b32_e32 v112, 0
    v_mov_b32_e32 v116, 0
    v_mov_b32_e32 v74, v72
    s_mov_b32 s30, 0
.Lq_g0_lp:
    .irp zr, 128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143
        v_mov_b32_e32 v\zr, 0
    .endr
    s_and_saveexec_b32 s31, s28
    global_load_b128 v[128:131], v74, s[32:33] offset:0
    global_load_b128 v[132:135], v74, s[32:33] offset:16
    global_load_b128 v[136:139], v74, s[32:33] offset:32
    global_load_b128 v[140:143], v74, s[32:33] offset:48
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)
    .irp sr, 128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143
        v_add_f32_e32 v116, v116, v\sr
        v_and_b32_e32 v\sr, s40, v\sr
        v_max_f32_e32 v112, v112, v\sr
    .endr
    v_add_nc_u32_e32 v74, 64, v74
    s_add_u32 s30, s30, 1
    s_cmp_lt_u32 s30, 4
    s_cbranch_scc1 .Lq_g0_lp

    v_mov_b32_e32 v117, 0
    s_mov_b32 s30, 0
.Lq_g1_lp:
    .irp zr, 128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143
        v_mov_b32_e32 v\zr, 0
    .endr
    s_and_saveexec_b32 s31, s28
    global_load_b128 v[128:131], v74, s[32:33] offset:0
    global_load_b128 v[132:135], v74, s[32:33] offset:16
    global_load_b128 v[136:139], v74, s[32:33] offset:32
    global_load_b128 v[140:143], v74, s[32:33] offset:48
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)
    .irp sr, 128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143
        v_add_f32_e32 v117, v117, v\sr
        v_and_b32_e32 v\sr, s40, v\sr
        v_max_f32_e32 v112, v112, v\sr
    .endr
    v_add_nc_u32_e32 v74, 64, v74
    s_add_u32 s30, s30, 1
    s_cmp_lt_u32 s30, 4
    s_cbranch_scc1 .Lq_g1_lp

    v_rcp_f32_e32 v75, v112
    v_mul_f32_e32 v75, s41, v75
    v_cmp_lt_f32_e32 vcc_lo, 0, v112
    v_cndmask_b32_e32 v75, 0, v75, vcc_lo

    v_mul_f32_e32 v112, 0x3A3671D7, v112    // q_scale (bank 0)
    v_mov_b32_e32 v113, v112                // q_scale copy (bank 1)
    v_mul_f32_e32 v116, 0x3DB504F3, v116    // q_gsum0 (bank 0)
    v_mul_f32_e32 v117, 0x3DB504F3, v117    // q_gsum1 (bank 1)

    .macro LOAD_Q_I8_BLK db, q0, q1, q2, q3
        .irp zr, 128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143
            v_mov_b32_e32 v\zr, 0
        .endr
        s_and_saveexec_b32 s31, s28
        global_load_b128 v[128:131], v72, s[32:33] offset:(\db * 64 + 0)
        global_load_b128 v[132:135], v72, s[32:33] offset:(\db * 64 + 16)
        global_load_b128 v[136:139], v72, s[32:33] offset:(\db * 64 + 32)
        global_load_b128 v[140:143], v72, s[32:33] offset:(\db * 64 + 48)
        s_mov_b32 exec_lo, s31
        s_waitcnt vmcnt(0)
        QUANT4_I8_PACK \q0, v128, v129, v130, v131, v75, v73, v74
        QUANT4_I8_PACK \q1, v132, v133, v134, v135, v75, v73, v74
        QUANT4_I8_PACK \q2, v136, v137, v138, v139, v75, v73, v74
        QUANT4_I8_PACK \q3, v140, v141, v142, v143, v75, v73, v74
    .endm

    LOAD_Q_I8_BLK 0, v80,  v81,  v82,  v83
    LOAD_Q_I8_BLK 1, v84,  v85,  v86,  v87
    LOAD_Q_I8_BLK 2, v88,  v89,  v90,  v91
    LOAD_Q_I8_BLK 3, v92,  v93,  v94,  v95
    LOAD_Q_I8_BLK 4, v96,  v97,  v98,  v99
    LOAD_Q_I8_BLK 5, v100, v101, v102, v103
    LOAD_Q_I8_BLK 6, v104, v105, v106, v107
    LOAD_Q_I8_BLK 7, v108, v109, v110, v111

    // Loop scalar constants (64 SGPRs total: s0..s62)
    s_mov_b32 s40, 0x01010101               // db == 0 lane mask
    s_mov_b32 s41, 0x00FF00FF               // even_p lane mask ((tid & 8) == 0)
    s_mov_b32 s42, 0x05040100               // v_perm pair lo
    s_mov_b32 s43, 0x07060302               // v_perm pair hi
    s_mov_b32 s45, 0x64646464               // FP16 1024+u8 high bytes
    s_mov_b32 s46, 1024
    s_mov_b32 s47, 2047
    s_mov_b32 s48, 0xFFFFFF80               // -128 (step -2 rows)
    s_mov_b32 s50, 0x3FB8AA3B               // log2(e)
    s_mov_b32 s51, 0x04010400               // v_perm u8[0,1] -> f16x2
    s_mov_b32 s52, 0x04030402               // v_perm u8[2,3] -> f16x2
    s_mov_b32 s53, 0xE400E400               // f16x2(-1024.0, -1024.0)
    s_mov_b32 s62, 0x0000FFFF               // half == 0 mask

    // K_u8 LDS read bases for db=0..3 (XOR 64 for db=4..7): v2, v7, v114, v115
    v_and_b32_e32     v128, 7, v1
    v_lshlrev_b32_e32 v129, 7, v1
    v_lshlrev_b32_e32 v2,   4, v128
    v_add_nc_u32_e32  v2,   v129, v2
    v_xor_b32_e32     v7,   1, v128
    v_lshlrev_b32_e32 v7,   4, v7
    v_add_nc_u32_e32  v7,   v129, v7
    v_xor_b32_e32     v114, 2, v128
    v_lshlrev_b32_e32 v114, 4, v114
    v_add_nc_u32_e32  v114, v129, v114
    v_xor_b32_e32     v115, 3, v128
    v_lshlrev_b32_e32 v115, 4, v115
    v_add_nc_u32_e32  v115, v129, v115

    // v3 = 4096 + col * 48 (zero-conflict V_T_f16 ds_load_b128 read base)
    s_mov_b32         s19, 48
    v_mul_lo_u32      v3, v1, s19
    v_add_nc_u32_e32  v3, LDS_VT_F16, v3

    // v118 = half * 32 (LDS_K_S/B read addr)
    v_and_b32_e32     v118, 16, v0
    v_lshlrev_b32_e32 v118, 1, v118

    // Precompute ALL cooperative loader offsets ONCE (v1, v119, v150..v153): (see k_attn_wmma_pf_i8.s)
    v_lshrrev_b32_e32 v128, 3, v0           // pos (0..15)
    v_and_b32_e32     v129, 7, v0           // db  (0..7)
    v_lshlrev_b32_e32 v1,   10, v128        // pos * 1024
    v_lshlrev_b32_e32 v130, 4,  v129        // db * 16
    v_add_nc_u32_e32  v1,   v1, v130        // v1 = g_q_off

    v_lshlrev_b32_e32 v150, 6, v128         // v150 = g_k_sb_off = pos * 64
    v_and_b32_e32     v130, 4, v0           // g * 4
    v_add_nc_u32_e32  v119, v150, v130      // v119 = g_v_sb_off = pos*64 + g*4

    v_and_b32_e32     v130, 7, v128         // pos & 7
    v_xor_b32_e32     v130, v130, v129      // (pos & 7) ^ db
    v_lshlrev_b32_e32 v130, 4, v130
    v_lshlrev_b32_e32 v151, 7, v128         // pos * 128
    v_add_nc_u32_e32  v151, v151, v130      // v151 = k_st_addr

    v_and_b32_e32     v130, 1, v128
    v_lshlrev_b32_e32 v130, 5, v130         // (pos & 1) * 32
    v_lshrrev_b32_e32 v131, 1, v128
    v_lshlrev_b32_e32 v131, 2, v131         // (pos >> 1) * 4
    v_add_nc_u32_e32  v152, v130, v131      // v152 = interleaved k_sb_st_addr

    s_mov_b32         s19, 784
    v_mul_lo_u32      v153, v129, s19       // db * 784
    v_and_b32_e32     v130, 1, v128         // odd_p
    s_mov_b32         s19, 384
    v_mul_lo_u32      v130, v130, s19       // odd_p * 384
    v_add_nc_u32_e32  v153, v153, v130
    v_lshrrev_b32_e32 v130, 1, v128         // p = pos >> 1
    v_lshlrev_b32_e32 v130, 2, v130         // p * 4
    v_add_nc_u32_e32  v153, v153, v130
    v_add_nc_u32_e32  v153, LDS_VT_F16, v153 // v153 = vt_st_addr

    // Zero O[0..63] = v[8:71]
    .irp r, 8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71
        v_mov_b32_e32 v\r, 0
    .endr

    // k_base (s24)
    s_mov_b32 s24, 0
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lkstart_done
    s_cmp_ge_u32 s26, s46
    s_cbranch_scc0 .Lkstart_done
    s_sub_u32  s24, s26, 1023
    s_lshr_b32 s24, s24, 4
    s_lshl_b32 s24, s24, 4
.Lkstart_done:

    // =========================================================================
    // PHASE 1: Zero-Branch Software-Pipelined Far-Range Loop (dist >= 1024) (see k_attn_wmma_pf_i8.s)
    // =========================================================================
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc0 .Lnear_enter
    s_cmp_ge_u32 s26, 1039
    s_cbranch_scc0 .Lnear_enter

    s_sub_u32  s25, s26, 1023
    s_lshr_b32 s25, s25, 4
    s_lshl_b32 s25, s25, 4

    s_mov_b32 s32, s12
    s_mov_b32 s33, s13
    s_mov_b32 s34, s14
    s_mov_b32 s35, s15
    s_mov_b32 s58, s54
    s_mov_b32 s59, s55
    s_mov_b32 s60, s56
    s_mov_b32 s61, s57
    s_mov_b32 s30, 16384

    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lfar_pro_bar
    FAR_ISSUE_K_KV8
    s_waitcnt vmcnt(0)
    STAGE_K_LDS_COOP
    FAR_ISSUE_V_KV8
    s_waitcnt lgkmcnt(0)
.Lfar_pro_bar:
    s_barrier
    s_add_u32  s32, s32, s30
    s_addc_u32 s33, s33, 0
    s_add_u32  s34, s34, s30
    s_addc_u32 s35, s35, 0
    s_add_u32  s58, s58, s46
    s_addc_u32 s59, s59, 0
    s_add_u32  s60, s60, s46
    s_addc_u32 s61, s61, 0

.Lfar_loop:
    QK_I8_WMMA_AND_DEQUANT

    s_add_u32 s24, s24, 16
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lfar_sm
    s_waitcnt vmcnt(0)
    STAGE_VT_F16_COOP
    s_cmp_lt_u32 s24, s25
    s_cbranch_scc0 .Lfar_sm
    FAR_ISSUE_K_KV8
    s_add_u32  s32, s32, s30
    s_addc_u32 s33, s33, 0
    s_add_u32  s58, s58, s46
    s_addc_u32 s59, s59, 0

.Lfar_sm:
    ONLINE_SOFTMAX_F16_SKIP

    s_waitcnt lgkmcnt(0)
    s_barrier
    WMMA_PV_FP16_PIPELINED

    s_cmp_lt_u32 s24, s25
    s_cbranch_scc0 .Lnear_enter

    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lfar_bar2
    s_waitcnt vmcnt(0)
    STAGE_K_LDS_COOP
    FAR_ISSUE_V_KV8
    s_add_u32  s34, s34, s30
    s_addc_u32 s35, s35, 0
    s_add_u32  s60, s60, s46
    s_addc_u32 s61, s61, 0
    s_waitcnt lgkmcnt(0)
.Lfar_bar2:
    s_barrier
    s_branch .Lfar_loop

    // =========================================================================
    // PHASE 2: 2-Barrier Near-Range & Boundary KV Loop (see k_attn_wmma_pf_i8.s)
    // =========================================================================
.Lnear_enter:
    s_cmp_ge_u32 s27, s24
    s_cbranch_scc0 .Lepilogue

    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lnear_pro_bar
    COMPUTE_KV_PTRS
    NEAR_ISSUE_K_KV8
    s_waitcnt vmcnt(0)
    STAGE_K_LDS_COOP
    NEAR_ISSUE_V_KV8
    s_waitcnt lgkmcnt(0)
.Lnear_pro_bar:
    s_barrier

.Lnear_loop:
    QK_I8_WMMA_AND_DEQUANT

    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lnrel_chk
    s_waitcnt vmcnt(0)
    STAGE_VT_F16_COOP

.Lnrel_chk:
    s_add_u32 s19, s24, 1039
    s_cmp_lt_u32 s49, s19
    s_cbranch_scc0 .Lnrel_done
    s_cmp_eq_u32 s28, 0
    s_cbranch_scc1 .Lnrel_done

    v_and_b32_e32     v128, 15, v0
    s_mov_b32         s19, 34304
    v_mul_lo_u32      v148, v128, s19
    v_add_nc_u32_e32  v149, s49, v128
    v_and_b32_e32     v129, 16, v0
    v_lshrrev_b32_e32 v129, 4,  v129
    v_add_nc_u32_e32  v129, s24, v129
    v_sub_nc_u32_e32  v149, v149, v129

    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s49, s19
    s_cbranch_scc0 .Lnrel_guard
    s_add_u32 s19, s49, s23
    s_sub_u32 s19, s19, 1
    s_sub_u32 s19, s19, s24
    s_cmp_lt_u32 s19, s46
    s_cbranch_scc0 .Lnrel_guard

    v_lshlrev_b32_e32 v149, 6, v149
    s_and_saveexec_b32 s31, s28
    REL_BIAS_FAST_CHUNK4 0
    REL_BIAS_FAST_CHUNK4 1
    REL_BIAS_FAST_CHUNK4 2
    REL_BIAS_FAST_CHUNK4 3
    s_mov_b32 exec_lo, s31
    s_branch .Lnrel_done

.Lnrel_guard:
    s_mov_b32 s30, 0
.Lrel_g_lp:
    v_mov_b32_e32 v128, 0
    v_mov_b32_e32 v129, 0
    v_mov_b32_e32 v130, 0
    v_mov_b32_e32 v131, 0
    v_add_nc_u32_e32 v136, s30, v148
    s_and_saveexec_b32 s31, s28
    global_load_b128 v[128:131], v136, s[36:37] offset:0
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)

    v_mov_b32_e32 v136, v149
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32 vcc_lo, s46, v136
        s_and_b32 s19, vcc_lo, s28
        s_and_saveexec_b32 s31, s19
        s_cbranch_execz .Lrg_sk_\rr
        v_lshlrev_b32_e32 v137, 6, v136
        v_add_nc_u32_e32  v137, s30, v137
        global_load_b128 v[132:135], v137, s[8:9] offset:0
        s_waitcnt vmcnt(0)
        v_fmac_f32_e32 v[72 + \rr], v128, v132
        v_fmac_f32_e32 v[72 + \rr], v129, v133
        v_fmac_f32_e32 v[72 + \rr], v130, v134
        v_fmac_f32_e32 v[72 + \rr], v131, v135
    .Lrg_sk_\rr:
        s_mov_b32 exec_lo, s31
        .if \rr < 7
            v_add_nc_u32_e32 v136, -2, v136
        .endif
    .endr

    s_add_u32 s30, s30, 16
    s_cmp_lt_u32 s30, 64
    s_cbranch_scc1 .Lrel_g_lp
.Lnrel_done:

    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s49, s19
    s_cbranch_scc0 .Lndo_mask
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lndo_sm
    s_add_u32 s19, s49, s23
    s_sub_u32 s19, s19, 1
    s_sub_u32 s19, s19, s24
    s_cmp_lt_u32 s19, s46
    s_cbranch_scc1 .Lndo_sm

.Lndo_mask:
    v_and_b32_e32     v139, 15, v0
    v_add_nc_u32_e32  v139, s49, v139
    v_and_b32_e32     v138, 16, v0
    v_lshrrev_b32_e32 v138, 4,  v138
    v_add_nc_u32_e32  v138, s24, v138
    v_mov_b32_e32     v137, s29

    s_cmp_eq_u32 s18, 0
    s_cbranch_scc0 .Lnmask_swa
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_ge_u32_e32  vcc_lo, v139, v138
        v_cndmask_b32_e32 v[72 + \rr], v137, v[72 + \rr], vcc_lo
        .if \rr < 7
            v_add_nc_u32_e32 v138, 2, v138
        .endif
    .endr
    s_branch .Lndo_sm

.Lnmask_swa:
    v_sub_nc_u32_e32 v138, v139, v138
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32  vcc_lo, s46, v138
        v_cndmask_b32_e32 v[72 + \rr], v137, v[72 + \rr], vcc_lo
        .if \rr < 7
            v_add_nc_u32_e32 v138, -2, v138
        .endif
    .endr

.Lndo_sm:
    ONLINE_SOFTMAX_F16_SKIP

    s_add_u32 s24, s24, 16
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lnear_bar1
    s_cmp_ge_u32 s27, s24
    s_cbranch_scc0 .Lnear_bar1
    COMPUTE_KV_PTRS
    NEAR_ISSUE_K_KV8
.Lnear_bar1:
    s_waitcnt lgkmcnt(0)
    s_barrier
    WMMA_PV_FP16_PIPELINED

    s_cmp_ge_u32 s27, s24
    s_cbranch_scc0 .Lepilogue

    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lnear_bar2
    s_waitcnt vmcnt(0)
    STAGE_K_LDS_COOP
    NEAR_ISSUE_V_KV8
    s_waitcnt lgkmcnt(0)
.Lnear_bar2:
    s_barrier
    s_branch .Lnear_loop

    // =========================================================================
    // Epilogue: normalize O / l, apply sigmoid(Gate), quantize to Q8_1 (see k_attn_wmma_pf.s)
    // =========================================================================
.Lepilogue:
    s_barrier
    s_cmp_eq_u32 s23, 0
    s_cbranch_scc1 .Lexit

    v_rcp_f32_e32 v136, v6
    v_mov_b32_e32 v137, v136
    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v136, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v137, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v136, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v137, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v136, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v137, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v136, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v137, v[\ob + 7]
    .endr

    s_lshl_b32 s28, s21, 11
    v_and_b32_e32     v128, 31, v0
    v_and_b32_e32     v1,   15, v128
    v_lshlrev_b32_e32 v2,   2,  v128
    v_lshrrev_b32_e32 v129, 4,  v128

    v_lshlrev_b32_e32 v138, 7, v1
    v_lshlrev_b32_e32 v139, 2, v129
    v_add_nc_u32_e32  v138, v138, v139
    v_add_nc_u32_e32  v138, s28,  v138

    s_mov_b32 s29, 128
    s_mov_b32 s30, 34304
    s_mov_b32 s31, 3840

    .macro EPILOGUE_CHUNK_IK ch, ob0, ob1
        ds_store_b32 v138, v[\ob0 + 0] offset:0
        ds_store_b32 v138, v[\ob0 + 1] offset:8
        ds_store_b32 v138, v[\ob0 + 2] offset:16
        ds_store_b32 v138, v[\ob0 + 3] offset:24
        ds_store_b32 v138, v[\ob0 + 4] offset:32
        ds_store_b32 v138, v[\ob0 + 5] offset:40
        ds_store_b32 v138, v[\ob0 + 6] offset:48
        ds_store_b32 v138, v[\ob0 + 7] offset:56
        ds_store_b32 v138, v[\ob1 + 0] offset:64
        ds_store_b32 v138, v[\ob1 + 1] offset:72
        ds_store_b32 v138, v[\ob1 + 2] offset:80
        ds_store_b32 v138, v[\ob1 + 3] offset:88
        ds_store_b32 v138, v[\ob1 + 4] offset:96
        ds_store_b32 v138, v[\ob1 + 5] offset:104
        ds_store_b32 v138, v[\ob1 + 6] offset:112
        ds_store_b32 v138, v[\ob1 + 7] offset:120
        s_waitcnt lgkmcnt(0)

        v_add_nc_u32_e32 v7, s28, v2
        s_mov_b32 s32, s38
        s_mov_b32 s33, s39
        s_mov_b32 s34, s4
        s_mov_b32 s35, s5
        s_mov_b32 s26, 0

        s_lshl_b32 s19, s22, 7
        .if \ch > 0
            s_add_u32 s19, s19, (\ch * 32)
        .endif
        v_and_b32_e32    v6, 31, v0
        v_add_nc_u32_e32 v6, s19, v6

    .Lch_lp_\ch:
        ds_load_b32     v132, v7 offset:0
        global_load_b32 v133, v2, s[32:33] offset:(\ch * 128)
        s_waitcnt vmcnt(0) lgkmcnt(0)

        GATE_QUANT_IK v132, v133

        v_add_nc_u32_e32 v7,  s29, v7
        s_add_u32        s32, s32, s30
        s_addc_u32       s33, s33, 0
        s_add_u32        s34, s34, s31
        s_addc_u32       s35, s35, 0
        s_add_u32        s26, s26, 1
        s_cmp_lt_u32     s26, s23
        s_cbranch_scc1 .Lch_lp_\ch
    .endm

    EPILOGUE_CHUNK_IK 0, 8,  16
    EPILOGUE_CHUNK_IK 1, 24, 32
    EPILOGUE_CHUNK_IK 2, 40, 48
    EPILOGUE_CHUNK_IK 3, 56, 64

.Lexit:
    s_endpgm
.Lk_attn_wmma_pf_i8_kv8_end:
.size k_attn_wmma_pf_i8_kv8, .Lk_attn_wmma_pf_i8_kv8_end-k_attn_wmma_pf_i8_kv8

.rodata
.p2align 6
.amdhsa_kernel k_attn_wmma_pf_i8_kv8
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 64
    .amdhsa_group_segment_fixed_size 12288
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 160
    .amdhsa_next_free_sgpr 64
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
