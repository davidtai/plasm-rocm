// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/inkling2/k_attn_wmma_pf_kv8.s
// RDNA3.5 (gfx1151) Cooperative FP16-WMMA Flash-GQA prefill attention on
// Sushi-style 8.5-bit affine KV8 cache (bits=8, group_size=64).
//
// Identical FP16 WMMA QK/PV math, 12,288 B LDS, and 176 VGPRs as
// k_attn_wmma_pf.s, reading 8.5-bit KV8 (1088 B/pos: q_u8[kv_cap,8,128]
// + sb_f16[kv_cap,8,4]) at 1088 B/pos vs 2048 B/pos (see PR #173) and dequantizing
// scale*u8 + bias -> RNE FP16 on load (64-bit safe to 1M+ ctx).
//
// Kernarg (64B):
//   +0x00: u64 out_q8     (Q8_1[B, 96], stride 3840 B)
//   +0x08: u64 qrgkv_f32  (float[B, 8576], stride 34304 B)
//   +0x10: u64 rel_bias   (float[1024, 16], stride 64 B)
//   +0x18: u64 sinks_f32  (float[B, 24], stride 96 B)
//   +0x20: u64 k_cache    (KV8: q_u8[kv_cap,8,128] then sb_f16[kv_cap,8,4])
//   +0x28: u64 v_cache    (KV8: q_u8[kv_cap,8,128] then sb_f16[kv_cap,8,4])
//   +0x30: u32 B          (1..1024)
//   +0x34: u32 pos0       (sequence position of row 0)
//   +0x38: u32 is_swa     (1 = SWA-1024 ring-2048, 0 = Full causal)
//   +0x3C: u32 kv_cap     (2048 for SWA, IK_MAX_SEQ for Full)
//
// Launch: block_x=192, grid_x=ceil(B/32)*8*192, lds_bytes=12288
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_attn_wmma_pf_kv8
.p2align 8
.type k_attn_wmma_pf_kv8,@function

.macro PACK_RNE_F16 dst, f_lo, f_hi, vtmp
    v_cvt_f16_f32_e64 \dst, \f_lo
    v_cvt_f16_f32_e64 \vtmp, \f_hi
    v_pack_b32_f16    \dst, \dst, \vtmp
.endm

// Issue full-tile cooperative KV8 global loads (Waves 0..3):
//   1x b128 (16 u8 dims for 1 pos) -> v[168:171], 1x b32 (sb_f16) -> v172.
//   Uses precomputed v173 = g_sb_off; preserves v173..v175.
.macro FAR_ISSUE_KV8_COOP q_lo, q_hi, sb_lo, sb_hi
    global_load_b128 v[168:171], v1,   s[\q_lo:\q_hi]   offset:0
    global_load_b32  v172,       v173, s[\sb_lo:\sb_hi] offset:0
.endm

// Dequantize 4 u8 bytes -> 2 packed FP16x2 VGPRs via bit-exact 1024+u8 trick + v_pk_fma_f16. (see k_attn_wmma_pf_i8_kv8.s)
// Uses s60=0x64646464, s61=0x04010400, s62=0x04030402, s63=0xE400E400 (-1024.0f16x2).
.macro DEQUANT4_PACK2_F16_S src_v, sb_v, dst0, dst1, t0, t1
    v_perm_b32   \t0, s60, \src_v, s61
    v_perm_b32   \t1, s60, \src_v, s62
    v_pk_add_f16 \t0, \t0, s63
    v_pk_add_f16 \t1, \t1, s63
    v_pk_fma_f16 \dst0, \t0, \sb_v, \sb_v op_sel:[0,0,1] op_sel_hi:[1,0,1]
    v_pk_fma_f16 \dst1, \t1, \sb_v, \sb_v op_sel:[0,0,1] op_sel_hi:[1,0,1]
.endm

// QK^T 8-WMMA ping-pong: K from LDS 0..4095 -> v[144:159], Q in v[80:143].
// Preserves v[168:175] (in-flight V global loads).
.macro WMMA_QK_PIPELINED
    ds_load_b128 v[144:147], v2   offset:0
    ds_load_b128 v[148:151], v2   offset:16
    ds_load_b128 v[152:155], v7   offset:0
    ds_load_b128 v[156:159], v7   offset:16

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[80:87], 0
    ds_load_b128 v[144:147], v163 offset:0
    ds_load_b128 v[148:151], v163 offset:16

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[72:79], v[152:159], v[88:95], v[72:79]
    ds_load_b128 v[152:155], v164 offset:0
    ds_load_b128 v[156:159], v164 offset:16

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[96:103], v[72:79]
    ds_load_b128 v[144:147], v2   offset:128
    ds_load_b128 v[148:151], v2   offset:144

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[72:79], v[152:159], v[104:111], v[72:79]
    ds_load_b128 v[152:155], v7   offset:128
    ds_load_b128 v[156:159], v7   offset:144

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[112:119], v[72:79]
    ds_load_b128 v[144:147], v163 offset:128
    ds_load_b128 v[148:151], v163 offset:144

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[72:79], v[152:159], v[120:127], v[72:79]
    ds_load_b128 v[152:155], v164 offset:128
    ds_load_b128 v[156:159], v164 offset:144

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[128:135], v[72:79]
    s_waitcnt lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[72:79], v[152:159], v[136:143], v[72:79]
.endm

// Continuous ping-pong O += V_T @ P^T (8 WMMAs): preserves v[168:175] (in-flight K[t+1]).
.macro WMMA_PV_PIPELINED
    ds_load_b128 v[144:147], v3 offset:(0 * 784 + 0)
    ds_load_b128 v[148:151], v3 offset:(0 * 784 + 16)
    ds_load_b128 v[152:155], v3 offset:(1 * 784 + 0)
    ds_load_b128 v[156:159], v3 offset:(1 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[8:15],  v[144:151], v[72:79], v[8:15]
    ds_load_b128 v[144:147], v3 offset:(2 * 784 + 0)
    ds_load_b128 v[148:151], v3 offset:(2 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[16:23], v[152:159], v[72:79], v[16:23]
    ds_load_b128 v[152:155], v3 offset:(3 * 784 + 0)
    ds_load_b128 v[156:159], v3 offset:(3 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[24:31], v[144:151], v[72:79], v[24:31]
    ds_load_b128 v[144:147], v3 offset:(4 * 784 + 0)
    ds_load_b128 v[148:151], v3 offset:(4 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[32:39], v[152:159], v[72:79], v[32:39]
    ds_load_b128 v[152:155], v3 offset:(5 * 784 + 0)
    ds_load_b128 v[156:159], v3 offset:(5 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[40:47], v[144:151], v[72:79], v[40:47]
    ds_load_b128 v[144:147], v3 offset:(6 * 784 + 0)
    ds_load_b128 v[148:151], v3 offset:(6 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[48:55], v[152:159], v[72:79], v[48:55]
    ds_load_b128 v[152:155], v3 offset:(7 * 784 + 0)
    ds_load_b128 v[156:159], v3 offset:(7 * 784 + 16)

    s_waitcnt lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[56:63], v[144:151], v[72:79], v[56:63]
    s_waitcnt lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[64:71], v[152:159], v[72:79], v[64:71]
.endm

// Dequantize K[16,128] (v[168:172]) -> FP16 & store to 32B-swizzled LDS 0..4095. (see k_attn_wmma_pf_i8_kv8.s)
// Uses precomputed v174 = k_st_addr (32B chunk: offset:0 and offset:16). Preserves v173..v175.
.macro STORE_K_LDS_COOP
    DEQUANT4_PACK2_F16_S v168, v172, v144, v145, v152, v153
    DEQUANT4_PACK2_F16_S v169, v172, v146, v147, v152, v153
    ds_store_b128        v174, v[144:147] offset:0
    DEQUANT4_PACK2_F16_S v170, v172, v148, v149, v152, v153
    DEQUANT4_PACK2_F16_S v171, v172, v150, v151, v152, v153
    ds_store_b128        v174, v[148:151] offset:16
.endm

// Dequantize V[16,128] (v[168:172]) -> FP16, swap halves via 1-cycle DPP row_xmask:8,
// pack (pos0, pos1) pairs and store 8x b32 into LDS_V_T via precomputed v175.
.macro STORE_VT_LDS_COOP
    DEQUANT4_PACK2_F16_S v168, v172, v144, v145, v152, v153
    DEQUANT4_PACK2_F16_S v169, v172, v146, v147, v152, v153
    DEQUANT4_PACK2_F16_S v170, v172, v148, v149, v152, v153
    DEQUANT4_PACK2_F16_S v171, v172, v150, v151, v152, v153

    s_mov_b32 vcc_lo, s41                   // VCC = even_p (0x00FF00FF)
    v_cndmask_b32_e32 v152, v144, v148, vcc_lo
    v_cndmask_b32_e32 v153, v145, v149, vcc_lo
    v_cndmask_b32_e32 v154, v146, v150, vcc_lo
    v_cndmask_b32_e32 v155, v147, v151, vcc_lo
    v_mov_b32_dpp     v152, v152 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp     v153, v153 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp     v154, v154 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp     v155, v155 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_cndmask_b32_e32 v144, v152, v144, vcc_lo
    v_cndmask_b32_e32 v145, v153, v145, vcc_lo
    v_cndmask_b32_e32 v146, v154, v146, vcc_lo
    v_cndmask_b32_e32 v147, v155, v147, vcc_lo
    v_cndmask_b32_e32 v148, v148, v152, vcc_lo
    v_cndmask_b32_e32 v149, v149, v153, vcc_lo
    v_cndmask_b32_e32 v150, v150, v154, vcc_lo
    v_cndmask_b32_e32 v151, v151, v155, vcc_lo

    v_perm_b32   v152, v148, v144, s42
    v_perm_b32   v153, v148, v144, s43
    v_perm_b32   v154, v149, v145, s42
    v_perm_b32   v155, v149, v145, s43
    ds_store_b32 v175, v152 offset:(0 * 48)
    ds_store_b32 v175, v153 offset:(1 * 48)
    ds_store_b32 v175, v154 offset:(2 * 48)
    ds_store_b32 v175, v155 offset:(3 * 48)

    v_perm_b32   v152, v150, v146, s42
    v_perm_b32   v153, v150, v146, s43
    v_perm_b32   v154, v151, v147, s42
    v_perm_b32   v155, v151, v147, s43
    ds_store_b32 v175, v152 offset:(4 * 48)
    ds_store_b32 v175, v153 offset:(5 * 48)
    ds_store_b32 v175, v154 offset:(6 * 48)
    ds_store_b32 v175, v155 offset:(7 * 48)
.endm

// Fast online softmax + skip-rescale O *= alpha + 4-bpermute replicated FP16x2 P pack. (see k_attn_wmma_pf.s)
// Uses v[144:159] only; preserves v[168:175] (in-flight K[t+1]).
.macro ONLINE_SOFTMAX_SKIP
    v_dual_max_f32 v144, v72, v73 :: v_dual_max_f32 v145, v74, v75
    v_dual_max_f32 v146, v76, v77 :: v_dual_max_f32 v147, v78, v79
    v_dual_max_f32 v144, v144, v145 :: v_dual_max_f32 v147, v146, v147
    v_max_f32_e32  v144, v144, v147
    ds_bpermute_b32 v145, v4, v144
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32 v144, v144, v145          // v144 = m_tile

    v_cmp_gt_f32_e32 vcc_lo, v144, v5
    s_cbranch_vccz .Lsm_no_resc_\@

    v_max_f32_e32 v157, v5, v144
    v_sub_f32_e32 v156, v5, v157
    v_mul_f32_e32 v156, s50, v156
    v_exp_f32_e32 v156, v156
    v_mov_b32_e32 v5,   v157
    v_mul_f32_e32 v6,   v6, v156
    v_mov_b32_e32 v157, v156
    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v156, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v157, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v156, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v157, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v156, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v157, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v156, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v157, v[\ob + 7]
    .endr

.Lsm_no_resc_\@:
    v_mov_b32_e32 v156, v5
    v_dual_sub_f32 v72, v72, v156 :: v_dual_sub_f32 v73, v73, v5
    v_dual_sub_f32 v74, v74, v156 :: v_dual_sub_f32 v75, v75, v5
    v_dual_sub_f32 v76, v76, v156 :: v_dual_sub_f32 v77, v77, v5
    v_dual_sub_f32 v78, v78, v156 :: v_dual_sub_f32 v79, v79, v5
    v_mov_b32_e32 v156, s50
    v_mov_b32_e32 v157, s50
    v_dual_mul_f32 v72, v156, v72 :: v_dual_mul_f32 v73, v157, v73
    v_dual_mul_f32 v74, v156, v74 :: v_dual_mul_f32 v75, v157, v75
    v_dual_mul_f32 v76, v156, v76 :: v_dual_mul_f32 v77, v157, v77
    v_dual_mul_f32 v78, v156, v78 :: v_dual_mul_f32 v79, v157, v79
    .irp sreg, v72, v73, v74, v75, v76, v77, v78, v79
        v_exp_f32_e32 \sreg, \sreg
    .endr

    v_dual_add_f32 v144, v72, v73 :: v_dual_add_f32 v145, v74, v75
    v_dual_add_f32 v146, v76, v77 :: v_dual_add_f32 v147, v78, v79
    v_dual_add_f32 v144, v144, v145 :: v_dual_add_f32 v147, v146, v147
    v_add_f32_e32  v144, v144, v147
    ds_bpermute_b32 v145, v4, v144
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v144, v144, v145
    v_add_f32_e32 v6,   v6,   v144

    // Pack RNE pairs into 4 FP16x2 regs, 4x bpermute across halves, interleave -> v[72:79]
    PACK_RNE_F16 v72, v72, v73, v144
    PACK_RNE_F16 v73, v74, v75, v144
    PACK_RNE_F16 v74, v76, v77, v144
    PACK_RNE_F16 v75, v78, v79, v144
    ds_bpermute_b32 v144, v4, v72
    ds_bpermute_b32 v145, v4, v73
    ds_bpermute_b32 v146, v4, v74
    ds_bpermute_b32 v147, v4, v75
    s_mov_b32 vcc_lo, s40                   // half == 0 mask (0x0000FFFF)
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e32 v148, v144, v72, vcc_lo
    v_cndmask_b32_e32 v152, v72, v144, vcc_lo
    v_cndmask_b32_e32 v149, v145, v73, vcc_lo
    v_cndmask_b32_e32 v153, v73, v145, vcc_lo
    v_cndmask_b32_e32 v150, v146, v74, vcc_lo
    v_cndmask_b32_e32 v154, v74, v146, vcc_lo
    v_cndmask_b32_e32 v151, v147, v75, vcc_lo
    v_cndmask_b32_e32 v155, v75, v147, vcc_lo
    v_perm_b32 v72, v152, v148, s42
    v_perm_b32 v73, v152, v148, s43
    v_perm_b32 v74, v153, v149, s42
    v_perm_b32 v75, v153, v149, s43
    v_perm_b32 v76, v154, v150, s42
    v_perm_b32 v77, v154, v150, s43
    v_perm_b32 v78, v155, v151, s42
    v_perm_b32 v79, v155, v151, s43
.endm

.macro REL_BIAS_FAST_CHUNK4 c
    global_load_b128 v[144:147], v166, s[36:37] offset:(\c * 16)
    v_mov_b32_e32    v156, v167
    v_add_nc_u32_e32 v157, s48, v156
    global_load_b128 v[148:151], v156, s[8:9] offset:(\c * 16)
    global_load_b128 v[152:155], v157, s[8:9] offset:(\c * 16)

    .irp rp, 0, 1, 2, 3
        s_waitcnt vmcnt(0)
        v_fmac_f32_e32  v[72 + \rp*2], v144, v148
        v_dual_fmac_f32 v[72 + \rp*2], v145, v149 :: v_dual_fmac_f32 v[73 + \rp*2], v144, v152
        v_dual_fmac_f32 v[72 + \rp*2], v146, v150 :: v_dual_fmac_f32 v[73 + \rp*2], v145, v153
        v_dual_fmac_f32 v[72 + \rp*2], v147, v151 :: v_dual_fmac_f32 v[73 + \rp*2], v146, v154
        v_fmac_f32_e32  v[73 + \rp*2], v147, v155
        .if \rp < 3
            v_add_nc_u32_e32 v156, s48, v157
            v_add_nc_u32_e32 v157, s48, v156
            global_load_b128 v[148:151], v156, s[8:9] offset:(\c * 16)
            global_load_b128 v[152:155], v157, s[8:9] offset:(\c * 16)
        .endif
    .endr
.endm

// Cooperative KV8 global load for near-range tile s24 (handles partial tail). (see k_attn_wmma_pf.s)
.macro NEAR_ISSUE_KV8_COOP q_lo, q_hi, sb_lo, sb_hi
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s27, s19
    s_cbranch_scc0 .Lnpart_\@
    FAR_ISSUE_KV8_COOP \q_lo, \q_hi, \sb_lo, \sb_hi
    s_branch .Lndone_\@
.Lnpart_\@:
    .irp zr, 168,169,170,171,172
        v_mov_b32_e32 v\zr, 0
    .endr
    v_lshrrev_b32_e32 v146, 3, v0
    v_add_nc_u32_e32  v146, s24, v146
    v_cmp_ge_u32_e32  vcc_lo, s27, v146
    s_and_saveexec_b32 s31, vcc_lo
    FAR_ISSUE_KV8_COOP \q_lo, \q_hi, \sb_lo, \sb_hi
    s_mov_b32 exec_lo, s31
.Lndone_\@:
.endm

.macro REL_BIAS_ROW c, rr
    v_cmp_gt_u32_e32 vcc_lo, s46, v152
    s_and_b32 s19, vcc_lo, s28
    s_and_saveexec_b32 s31, s19
    s_cbranch_execz .Lrel_skip_\@
    v_lshlrev_b32_e32 v153, 6, v152
    global_load_b128 v[148:151], v153, s[8:9] offset:(\c * 16)
    s_waitcnt vmcnt(0)
    v_fmac_f32_e32 v[72 + \rr], v144, v148
    v_fmac_f32_e32 v[72 + \rr], v145, v149
    v_fmac_f32_e32 v[72 + \rr], v146, v150
    v_fmac_f32_e32 v[72 + \rr], v147, v151
.Lrel_skip_\@:
    s_mov_b32 exec_lo, s31
    .if \rr < 7
        v_add_nc_u32_e32 v152, -2, v152
    .endif
.endm

.macro REL_BIAS_GUARD_CHUNK4 c
    v_mov_b32_e32 v144, 0
    v_mov_b32_e32 v145, 0
    v_mov_b32_e32 v146, 0
    v_mov_b32_e32 v147, 0
    s_and_saveexec_b32 s31, s28
    global_load_b128 v[144:147], v166, s[36:37] offset:(\c * 16)
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)

    v_mov_b32_e32 v152, v167
    REL_BIAS_ROW \c, 0
    REL_BIAS_ROW \c, 1
    REL_BIAS_ROW \c, 2
    REL_BIAS_ROW \c, 3
    REL_BIAS_ROW \c, 4
    REL_BIAS_ROW \c, 5
    REL_BIAS_ROW \c, 6
    REL_BIAS_ROW \c, 7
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

k_attn_wmma_pf_kv8:
    s_load_b256 s[4:11],  s[0:1], 0x0       // out_q8, qrgkv, rel_bias, sinks
    s_load_b256 s[12:19], s[0:1], 0x20      // kc, vc, B, pos0, is_swa, kv_cap
    s_waitcnt lgkmcnt(0)
    s_mov_b32 s51, s19                      // s51 = kv_cap

    s_cmp_eq_u32 s16, 0
    s_cbranch_scc1 .Lexit

    // Decompose tgid (s2): kvh = tgid & 7 (s20), q0_wg = (tgid >> 3) * 32 (s2)
    s_and_b32  s20, s2, 7
    s_lshr_b32 s2,  s2, 3
    s_lshl_b32 s2,  s2, 5

    s_cmp_lt_u32 s2, s16
    s_cbranch_scc0 .Lexit

    // wg_n_q = min(32, B - q0_wg) -> s44
    s_sub_u32 s44, s16, s2
    s_cmp_lt_u32 s44, 32
    s_cbranch_scc1 .Lwgnq_ok
    s_mov_b32 s44, 32
.Lwgnq_ok:

    // wave_id = tid >> 5 (0..5) -> s21; q_sub (s45) = wave_id >= 3; h = kvh*3 + g -> s22
    v_lshrrev_b32_e32 v144, 5, v0
    v_readfirstlane_b32 s21, v144
    s_mov_b32 s45, 0
    s_mov_b32 s22, s21
    s_cmp_lt_u32 s21, 3
    s_cbranch_scc1 .Lqsub_ok
    s_mov_b32 s45, 1
    s_sub_u32 s22, s21, 3
.Lqsub_ok:
    s_mul_i32 s19, s20, 3
    s_add_u32 s22, s19, s22

    // WG-wide q_pos range
    s_add_u32 s26, s17, s2
    s_add_u32 s27, s26, s44
    s_sub_u32 s27, s27, 1

    // Per-wave q0_w -> s2; sub_n_q -> s23; q_pos_min_w -> s49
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

    // Offset out_q8 += q0_w * 3840
    s_mov_b32    s19, 3840
    s_mul_i32    s32, s2, s19
    s_mul_hi_u32 s33, s2, s19
    s_add_u32    s4,  s4, s32
    s_addc_u32   s5,  s5, s33

    // Offset qrgkv += q0_w * 34304
    s_mov_b32    s19, 34304
    s_mul_i32    s32, s2, s19
    s_mul_hi_u32 s33, s2, s19
    s_add_u32    s6,  s6, s32
    s_addc_u32   s7,  s7, s33

    // s_r_base (s[36:37]) = qrgkv + 12288 + h * 64
    s_lshl_b32 s32, s22, 6
    s_add_u32  s19, s32, 12288
    s_add_u32  s36, s6,  s19
    s_addc_u32 s37, s7,  0

    // s_gate_base (s[38:39]) = qrgkv + 13824 + h * 512
    s_lshl_b32 s32, s22, 9
    s_add_u32  s19, s32, 13824
    s_add_u32  s38, s6,  s19
    s_addc_u32 s39, s7,  0

    // Offset sinks_f32 += q0_w * 96 + h * 4
    s_mul_i32  s32, s2,  96
    s_lshl_b32 s19, s22, 2
    s_add_u32  s32, s32, s19
    s_add_u32  s10, s10, s32
    s_addc_u32 s11, s11, 0

    // Compute 64-bit KV8 bases (safe at 1M+ ctx):
    //   s[52:53] = k_sb_base = k_cache + (kv_cap << 10) + kvh * 8
    //   s[54:55] = v_sb_base = v_cache + (kv_cap << 10) + kvh * 8
    //   s[12:13] = k_q_base  = k_cache + kvh * 128
    //   s[14:15] = v_q_base  = v_cache + kvh * 128
    s_lshl_b32 s32, s51, 10
    s_lshr_b32 s33, s51, 22
    s_lshl_b32 s19, s20, 3
    s_add_u32  s32, s32, s19
    s_addc_u32 s33, s33, 0
    s_add_u32  s52, s12, s32
    s_addc_u32 s53, s13, s33
    s_add_u32  s54, s14, s32
    s_addc_u32 s55, s15, s33

    s_lshl_b32 s19, s20, 7
    s_add_u32  s12, s12, s19
    s_addc_u32 s13, s13, 0
    s_add_u32  s14, s14, s19
    s_addc_u32 s15, s15, 0

    // Per-lane constants: v1 = col (0..15), v4 = (lane ^ 16) * 4
    v_and_b32_e32     v144, 31, v0
    v_and_b32_e32     v1,   15, v144
    v_xor_b32_e32     v4,   16, v144
    v_lshlrev_b32_e32 v4,   2,  v4

    // s28 = s_q_valid (sub_n_q > col)
    v_cmp_gt_u32_e32 vcc_lo, s23, v1
    s_mov_b32 s28, vcc_lo

    // Load sink[q0_w + col, h] -> v5 (m_run); l_run (v6) = 1.0f
    v_mov_b32_e32 v5, 0
    s_mov_b32     s19, 96
    v_mul_lo_u32  v145, v1, s19
    s_and_saveexec_b32 s31, s28
    global_load_b32 v5, v145, s[10:11] offset:0
    s_mov_b32 exec_lo, s31
    v_mov_b32_e32 v6, 1.0

    // Load Q[q0_w + col, h, 0..127] (replicated), scale by 1/sqrt(128), pack RNE FP16 -> v[80:143]
    s_lshl_b32 s19, s22, 9
    s_add_u32  s32, s6, s19
    s_addc_u32 s33, s7, 0
    s_mov_b32  s19, 34304
    v_mul_lo_u32 v72, v1, s19

    .macro LOAD_Q_BLK_IK db, q0, q1, q2, q3, q4, q5, q6, q7
        .irp zr, 144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159
            v_mov_b32_e32 v\zr, 0
        .endr
        s_and_saveexec_b32 s31, s28
        global_load_b128 v[144:147], v72, s[32:33] offset:(\db * 64 + 0)
        global_load_b128 v[148:151], v72, s[32:33] offset:(\db * 64 + 16)
        global_load_b128 v[152:155], v72, s[32:33] offset:(\db * 64 + 32)
        global_load_b128 v[156:159], v72, s[32:33] offset:(\db * 64 + 48)
        s_mov_b32 exec_lo, s31
        s_waitcnt vmcnt(0)
        .irp sr, 144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159
            v_mul_f32_e32 v\sr, 0x3DB504F3, v\sr
        .endr
        PACK_RNE_F16 \q0, v144, v145, v73
        PACK_RNE_F16 \q1, v146, v147, v73
        PACK_RNE_F16 \q2, v148, v149, v73
        PACK_RNE_F16 \q3, v150, v151, v73
        PACK_RNE_F16 \q4, v152, v153, v73
        PACK_RNE_F16 \q5, v154, v155, v73
        PACK_RNE_F16 \q6, v156, v157, v73
        PACK_RNE_F16 \q7, v158, v159, v73
    .endm

    LOAD_Q_BLK_IK 0, v80,  v81,  v82,  v83,  v84,  v85,  v86,  v87
    LOAD_Q_BLK_IK 1, v88,  v89,  v90,  v91,  v92,  v93,  v94,  v95
    LOAD_Q_BLK_IK 2, v96,  v97,  v98,  v99,  v100, v101, v102, v103
    LOAD_Q_BLK_IK 3, v104, v105, v106, v107, v108, v109, v110, v111
    LOAD_Q_BLK_IK 4, v112, v113, v114, v115, v116, v117, v118, v119
    LOAD_Q_BLK_IK 5, v120, v121, v122, v123, v124, v125, v126, v127
    LOAD_Q_BLK_IK 6, v128, v129, v130, v131, v132, v133, v134, v135
    LOAD_Q_BLK_IK 7, v136, v137, v138, v139, v140, v141, v142, v143

    // 32B-chunk XOR-swizzled K LDS read bases for db=0..3 (+128 for db=4..7): v2, v7, v163, v164
    v_and_b32_e32     v144, 3, v1
    v_lshlrev_b32_e32 v145, 8, v1
    v_lshlrev_b32_e32 v2,   5, v144
    v_add_nc_u32_e32  v2,   v145, v2
    v_xor_b32_e32     v7,   1, v144
    v_lshlrev_b32_e32 v7,   5, v7
    v_add_nc_u32_e32  v7,   v145, v7
    v_xor_b32_e32     v163, 2, v144
    v_lshlrev_b32_e32 v163, 5, v163
    v_add_nc_u32_e32  v163, v145, v163
    v_xor_b32_e32     v164, 3, v144
    v_lshlrev_b32_e32 v164, 5, v164
    v_add_nc_u32_e32  v164, v145, v164

    // v3 = 4096 + col * 48 (zero-conflict V_T ds_load_b128 read base)
    s_mov_b32         s19, 48
    v_mul_lo_u32      v3, v1, s19
    v_add_nc_u32_e32  v3, 4096, v3

    // Precompute cooperative KV8 loader VGPRs (Waves 0..3):
    //   v1   = g_q_off    = pos*1024 + db*16
    //   v173 = g_sb_off   = pos*64 + g*4
    //   v174 = k_st_addr  = pos*256 + ((pos & 3) ^ db) * 32
    //   v175 = vt_st_addr = 4096 + db*784 + (pos & 1)*384 + (pos >> 1)*4
    v_lshrrev_b32_e32 v144, 3, v0           // pos (0..15)
    v_and_b32_e32     v145, 7, v0           // db  (0..7)
    v_lshlrev_b32_e32 v1,   10, v144        // pos * 1024
    v_lshlrev_b32_e32 v146, 4,  v145        // db * 16
    v_add_nc_u32_e32  v1,   v1, v146        // v1 = g_q_off

    v_lshlrev_b32_e32 v173, 6, v144         // pos * 64
    v_and_b32_e32     v146, 4, v0           // g * 4
    v_add_nc_u32_e32  v173, v173, v146      // v173 = g_sb_off

    v_and_b32_e32     v146, 3, v144         // pos & 3
    v_xor_b32_e32     v146, v145, v146      // db ^ (pos & 3)
    v_lshlrev_b32_e32 v146, 5, v146         // swiz32 * 32
    v_lshlrev_b32_e32 v174, 8, v144         // pos * 256
    v_add_nc_u32_e32  v174, v174, v146      // v174 = k_st_addr

    s_mov_b32         s19, 784
    v_mul_lo_u32      v175, v145, s19       // db * 784
    v_and_b32_e32     v146, 1, v144         // odd_p
    s_mov_b32         s19, 384
    v_mul_lo_u32      v146, v146, s19       // odd_p * 384
    v_add_nc_u32_e32  v175, v175, v146
    v_lshrrev_b32_e32 v146, 1, v144         // p = pos >> 1
    v_lshlrev_b32_e32 v146, 2, v146         // p * 4
    v_add_nc_u32_e32  v175, v175, v146
    v_add_nc_u32_e32  v175, 4096, v175      // v175 = vt_st_addr

    // Zero O[0..63] = v[8:71]
    .irp r, 8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71
        v_mov_b32_e32 v\r, 0
    .endr

    s_mov_b32 s40, 0x0000FFFF               // half == 0 mask
    s_mov_b32 s41, 0x00FF00FF               // even_p mask ((tid & 8) == 0)
    s_mov_b32 s42, 0x05040100
    s_mov_b32 s43, 0x07060302
    s_mov_b32 s46, 1024
    s_mov_b32 s47, 2047
    s_mov_b32 s48, 0xFFFFFF80
    s_mov_b32 s50, 0x3FB8AA3B
    s_mov_b32 s29, 0xF1000000
    s_mov_b32 s60, 0x64646464
    s_mov_b32 s61, 0x04010400
    s_mov_b32 s62, 0x04030402
    s_mov_b32 s63, 0xE400E400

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
    // Phase 1: far-range KV loop (dist >= 1024)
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
    s_mov_b32 s56, s52
    s_mov_b32 s57, s53
    s_mov_b32 s58, s54
    s_mov_b32 s59, s55
    s_mov_b32 s30, 16384                    // 16 * 1024 B/tile (sb step is s46=1024)

    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lfar_pro_bar
    FAR_ISSUE_KV8_COOP 32, 33, 56, 57
    s_waitcnt vmcnt(0)
    STORE_K_LDS_COOP
    FAR_ISSUE_KV8_COOP 34, 35, 58, 59
    s_waitcnt lgkmcnt(0)
.Lfar_pro_bar:
    s_barrier
    s_add_u32  s32, s32, s30
    s_addc_u32 s33, s33, 0
    s_add_u32  s34, s34, s30
    s_addc_u32 s35, s35, 0
    s_add_u32  s56, s56, s46
    s_addc_u32 s57, s57, 0
    s_add_u32  s58, s58, s46
    s_addc_u32 s59, s59, 0

.Lfar_loop:
    WMMA_QK_PIPELINED

    s_add_u32 s24, s24, 16
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lfar_sm
    s_waitcnt vmcnt(0)
    STORE_VT_LDS_COOP
    s_cmp_lt_u32 s24, s25
    s_cbranch_scc0 .Lfar_sm
    FAR_ISSUE_KV8_COOP 32, 33, 56, 57
    s_add_u32  s32, s32, s30
    s_addc_u32 s33, s33, 0
    s_add_u32  s56, s56, s46
    s_addc_u32 s57, s57, 0

.Lfar_sm:
    ONLINE_SOFTMAX_SKIP

    s_waitcnt lgkmcnt(0)
    s_barrier
    WMMA_PV_PIPELINED

    s_cmp_lt_u32 s24, s25
    s_cbranch_scc0 .Lnear_enter

    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lfar_bar2
    s_waitcnt vmcnt(0)
    STORE_K_LDS_COOP
    FAR_ISSUE_KV8_COOP 34, 35, 58, 59
    s_add_u32  s34, s34, s30
    s_addc_u32 s35, s35, 0
    s_add_u32  s58, s58, s46
    s_addc_u32 s59, s59, 0
    s_waitcnt lgkmcnt(0)
.Lfar_bar2:
    s_barrier
    s_branch .Lfar_loop

    // =========================================================================
    // Phase 2: near-range & boundary KV loop
    // =========================================================================
.Lnear_enter:
    s_cmp_ge_u32 s27, s24
    s_cbranch_scc0 .Lepilogue

    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lnear_pro_bar
    s_mov_b32 s19, s24
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lnp_slot_ok
    s_and_b32 s19, s19, s47
.Lnp_slot_ok:
    s_lshl_b32 s32, s19, 10
    s_lshr_b32 s33, s19, 22
    s_add_u32  s34, s14, s32
    s_addc_u32 s35, s15, s33
    s_add_u32  s32, s12, s32
    s_addc_u32 s33, s13, s33
    s_lshl_b32 s56, s19, 6
    s_lshr_b32 s57, s19, 26
    s_add_u32  s58, s54, s56
    s_addc_u32 s59, s55, s57
    s_add_u32  s56, s52, s56
    s_addc_u32 s57, s53, s57
    NEAR_ISSUE_KV8_COOP 32, 33, 56, 57
    s_waitcnt vmcnt(0)
    STORE_K_LDS_COOP
    NEAR_ISSUE_KV8_COOP 34, 35, 58, 59
    s_waitcnt lgkmcnt(0)
.Lnear_pro_bar:
    s_barrier

.Lnear_loop:
    WMMA_QK_PIPELINED

    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lnrel_chk
    s_waitcnt vmcnt(0)
    STORE_VT_LDS_COOP

.Lnrel_chk:
    s_add_u32 s19, s24, 1039
    s_cmp_lt_u32 s49, s19
    s_cbranch_scc0 .Lnrel_done
    s_cmp_eq_u32 s28, 0
    s_cbranch_scc1 .Lnrel_done

    v_and_b32_e32     v144, 15, v0
    s_mov_b32         s19, 34304
    v_mul_lo_u32      v166, v144, s19
    v_add_nc_u32_e32  v167, s49, v144
    v_and_b32_e32     v152, 16, v0
    v_lshrrev_b32_e32 v152, 4,  v152
    v_add_nc_u32_e32  v152, s24, v152
    v_sub_nc_u32_e32  v167, v167, v152

    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s49, s19
    s_cbranch_scc0 .Lnrel_guard
    s_add_u32 s19, s49, s23
    s_sub_u32 s19, s19, 1
    s_sub_u32 s19, s19, s24
    s_cmp_lt_u32 s19, s46
    s_cbranch_scc0 .Lnrel_guard

    v_lshlrev_b32_e32 v167, 6, v167
    s_and_saveexec_b32 s31, s28
    REL_BIAS_FAST_CHUNK4 0
    REL_BIAS_FAST_CHUNK4 1
    REL_BIAS_FAST_CHUNK4 2
    REL_BIAS_FAST_CHUNK4 3
    s_mov_b32 exec_lo, s31
    s_branch .Lnrel_done

.Lnrel_guard:
    REL_BIAS_GUARD_CHUNK4 0
    REL_BIAS_GUARD_CHUNK4 1
    REL_BIAS_GUARD_CHUNK4 2
    REL_BIAS_GUARD_CHUNK4 3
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
    v_and_b32_e32     v159, 15, v0
    v_add_nc_u32_e32  v159, s49, v159
    v_and_b32_e32     v158, 16, v0
    v_lshrrev_b32_e32 v158, 4,  v158
    v_add_nc_u32_e32  v158, s24, v158
    v_mov_b32_e32     v157, s29

    s_cmp_eq_u32 s18, 0
    s_cbranch_scc0 .Lnmask_swa

    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_ge_u32_e32  vcc_lo, v159, v158
        v_cndmask_b32_e32 v[72 + \rr], v157, v[72 + \rr], vcc_lo
        .if \rr < 7
            v_add_nc_u32_e32 v158, 2, v158
        .endif
    .endr
    s_branch .Lndo_sm

.Lnmask_swa:
    v_sub_nc_u32_e32 v158, v159, v158
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32  vcc_lo, s46, v158
        v_cndmask_b32_e32 v[72 + \rr], v157, v[72 + \rr], vcc_lo
        .if \rr < 7
            v_add_nc_u32_e32 v158, -2, v158
        .endif
    .endr

.Lndo_sm:
    ONLINE_SOFTMAX_SKIP

    s_add_u32 s24, s24, 16
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lnear_bar1
    s_cmp_ge_u32 s27, s24
    s_cbranch_scc0 .Lnear_bar1
    s_mov_b32 s19, s24
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lnn_slot_ok
    s_and_b32 s19, s19, s47
.Lnn_slot_ok:
    s_lshl_b32 s32, s19, 10
    s_lshr_b32 s33, s19, 22
    s_add_u32  s34, s14, s32
    s_addc_u32 s35, s15, s33
    s_add_u32  s32, s12, s32
    s_addc_u32 s33, s13, s33
    s_lshl_b32 s56, s19, 6
    s_lshr_b32 s57, s19, 26
    s_add_u32  s58, s54, s56
    s_addc_u32 s59, s55, s57
    s_add_u32  s56, s52, s56
    s_addc_u32 s57, s53, s57
    NEAR_ISSUE_KV8_COOP 32, 33, 56, 57
.Lnear_bar1:
    s_waitcnt lgkmcnt(0)
    s_barrier
    WMMA_PV_PIPELINED

    s_cmp_ge_u32 s27, s24
    s_cbranch_scc0 .Lepilogue

    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lnear_bar2
    s_waitcnt vmcnt(0)
    STORE_K_LDS_COOP
    NEAR_ISSUE_KV8_COOP 34, 35, 58, 59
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

    v_rcp_f32_e32 v156, v6
    v_mov_b32_e32 v157, v156
    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v156, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v157, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v156, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v157, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v156, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v157, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v156, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v157, v[\ob + 7]
    .endr

    s_lshl_b32 s28, s21, 11
    v_and_b32_e32     v144, 31, v0
    v_and_b32_e32     v1,   15, v144
    v_lshlrev_b32_e32 v2,   2,  v144
    v_lshrrev_b32_e32 v145, 4,  v144

    v_lshlrev_b32_e32 v158, 7, v1
    v_lshlrev_b32_e32 v159, 2, v145
    v_add_nc_u32_e32  v158, v158, v159
    v_add_nc_u32_e32  v158, s28,  v158

    s_mov_b32 s29, 128
    s_mov_b32 s30, 34304
    s_mov_b32 s31, 3840

    .macro EPILOGUE_CHUNK_IK ch, ob0, ob1
        ds_store_b32 v158, v[\ob0 + 0] offset:0
        ds_store_b32 v158, v[\ob0 + 1] offset:8
        ds_store_b32 v158, v[\ob0 + 2] offset:16
        ds_store_b32 v158, v[\ob0 + 3] offset:24
        ds_store_b32 v158, v[\ob0 + 4] offset:32
        ds_store_b32 v158, v[\ob0 + 5] offset:40
        ds_store_b32 v158, v[\ob0 + 6] offset:48
        ds_store_b32 v158, v[\ob0 + 7] offset:56
        ds_store_b32 v158, v[\ob1 + 0] offset:64
        ds_store_b32 v158, v[\ob1 + 1] offset:72
        ds_store_b32 v158, v[\ob1 + 2] offset:80
        ds_store_b32 v158, v[\ob1 + 3] offset:88
        ds_store_b32 v158, v[\ob1 + 4] offset:96
        ds_store_b32 v158, v[\ob1 + 5] offset:104
        ds_store_b32 v158, v[\ob1 + 6] offset:112
        ds_store_b32 v158, v[\ob1 + 7] offset:120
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
        ds_load_b32     v152, v7 offset:0
        global_load_b32 v153, v2, s[32:33] offset:(\ch * 128)
        s_waitcnt vmcnt(0) lgkmcnt(0)

        GATE_QUANT_IK v152, v153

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
.Lk_attn_wmma_pf_kv8_end:
.size k_attn_wmma_pf_kv8, .Lk_attn_wmma_pf_kv8_end-k_attn_wmma_pf_kv8

.rodata
.p2align 6
.amdhsa_kernel k_attn_wmma_pf_kv8
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 64
    .amdhsa_group_segment_fixed_size 12288
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 176
    .amdhsa_next_free_sgpr 64
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
