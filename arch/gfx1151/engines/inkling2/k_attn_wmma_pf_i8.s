// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/inkling2/k_attn_wmma_pf_i8.s
// Native RDNA3.5 (gfx1151) Cooperative INT8-WMMA Flash-GQA prefill attention.
//
// Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
//   - Replaces all 16x v_wmma_f32_16x16x16_f16 per 16-pos KV tile with
//     16x v_wmma_i32_16x16x16_iu8 (2x peak WMMA TOPS on RDNA3.5):
//       * Q[16, 128] quantized once per query -> 32 VGPRs (v[80:111]) + q_scale (v112)
//       * K[16, 128] quantized cooperatively per pos (8-lane DPP maxabs)
//         -> 2,048 B XOR-swizzled LDS + 64 B interleaved k_scale (2x ds_load_b128)
//       * S_i32 = K_i8 @ Q_i8^T (8x v_wmma_i32_16x16x16_iu8 neg_lo:[1,1,0])
//       * Exact F32 rel_bias[1024, 16], sinks, SWA-1024 / Full causal mask, skip-rescale softmax
//       * P_u8 in [0, 255] packed into 4 replicated VGPRs (v[72:75]) via 2 bpermutes + 4 v_perm
//       * V[16, 128] loaded per-dim (128 threads, coalesced 64B lines), quantized per dim
//         -> 2,048 B zero-conflict LDS_VT (stride 16 B) + 512 B interleaved v_scale/255
//       * O += float(V_T_i8 @ P_u8) * (v_scale[d] / 255) (8x iu8 neg_lo:[1,0,0])
//   - 2-barrier software-pipelined KV loop: V[t] overlapped with QK, K[t+1] with PV.
//   - Exact 64B kernarg ABI, launch grid, and inline Q8_1 epilogue of k_attn_wmma_pf.s.
//
// Launch: block_x=192, grid_x=ceil(B/32)*8*192, lds_bytes=12288, vgprs=160
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_attn_wmma_pf_i8
.p2align 8
.type k_attn_wmma_pf_i8,@function

// LDS map during loop (6,656 B total; epilogue reuses 0..12287):
//   0     .. 2,047 : K_i8[16, 128] (16B XOR swizzle: pos*128 + ((pos&7)^db)*16)
//   2,048 .. 2,111 : k_scale[16] interleaved by (pos&1)*32 + (pos>>1)*4
//   4,096 .. 6,143 : V_T_i8[128, 16] (stride 16 B -> 0 bank conflicts on ds_load_b128)
//   6,144 .. 6,655 : v_scale[128] interleaved by db*64 + (dl&1)*32 + (dl>>1)*4
.set LDS_K_I8,    0
.set LDS_K_SCALE, 2048
.set LDS_VT_I8,   4096
.set LDS_V_SCALE, 6144

// Quantize 4 floats -> packed i8x4 in dst. Uses s25=0xFF, s41=+127.0f, s42=-127.0f.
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

// Quantize 4 P floats in [0, 1] -> packed u8x4 in dst. Uses s51=255.0f, s25=0xFF.
.macro QUANT4_U8_PACK dst, f0, f1, f2, f3, vt0, vt1
    v_mul_f32_e32   \vt0, s51, \f0
    v_rndne_f32_e32 \vt0, \vt0
    v_cvt_u32_f32_e32 \dst, \vt0
    v_and_b32_e32   \dst, s25, \dst

    v_mul_f32_e32   \vt0, s51, \f1
    v_rndne_f32_e32 \vt0, \vt0
    v_cvt_u32_f32_e32 \vt1, \vt0
    v_and_b32_e32   \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 8, \vt1
    v_or_b32_e32    \dst, \dst, \vt1

    v_mul_f32_e32   \vt0, s51, \f2
    v_rndne_f32_e32 \vt0, \vt0
    v_cvt_u32_f32_e32 \vt1, \vt0
    v_and_b32_e32   \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 16, \vt1
    v_or_b32_e32    \dst, \dst, \vt1

    v_mul_f32_e32   \vt0, s51, \f3
    v_rndne_f32_e32 \vt0, \vt0
    v_cvt_u32_f32_e32 \vt1, \vt0
    v_and_b32_e32   \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 24, \vt1
    v_or_b32_e32    \dst, \dst, \vt1
.endm

// Compute tile pointers s[32:33]=K[s24], s[34:35]=V[s24] (handles SWA ring-2048).
.macro COMPUTE_KV_PTRS
    s_mov_b32 s19, s24
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lslot_ok_\@
    s_and_b32 s19, s19, s47
.Lslot_ok_\@:
    s_lshl_b32 s32, s19, 11
    s_lshr_b32 s33, s19, 21
    s_add_u32  s34, s14, s32
    s_addc_u32 s35, s15, s33
    s_add_u32  s32, s12, s32
    s_addc_u32 s33, s13, s33
.endm

// Issue K[s24] -> v[144:151] (Waves 0..3). Uses v152, s19, s31.
.macro ISSUE_K_COOP
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s27, s19
    s_cbranch_scc0 .Lk_part_\@
    global_load_b128 v[144:147], v1, s[32:33] offset:0
    global_load_b128 v[148:151], v1, s[32:33] offset:16
    s_branch .Lk_done_\@
.Lk_part_\@:
    .irp zr, 144,145,146,147,148,149,150,151
        v_mov_b32_e32 v\zr, 0
    .endr
    v_lshrrev_b32_e32 v152, 3, v0
    v_add_nc_u32_e32  v152, s24, v152
    v_cmp_ge_u32_e32  vcc_lo, s27, v152
    s_and_saveexec_b32 s31, vcc_lo
    global_load_b128 v[144:147], v1, s[32:33] offset:0
    global_load_b128 v[148:151], v1, s[32:33] offset:16
    s_mov_b32 exec_lo, s31
.Lk_done_\@:
.endm

// Interior staggered VOPD rel_bias chunk c (0..3). Uses v[140:157].
.macro REL_BIAS_FAST_CHUNK4 c
    global_load_b128 v[140:143], v158, s[36:37] offset:(\c * 16)
    v_mov_b32_e32    v152, v159
    v_add_nc_u32_e32 v153, s48, v152
    global_load_b128 v[144:147], v152, s[8:9] offset:(\c * 16)
    global_load_b128 v[148:151], v153, s[8:9] offset:(\c * 16)
    .irp rp, 0, 1, 2, 3
        s_waitcnt vmcnt(0)
        v_fmac_f32_e32  v[72 + \rp*2], v140, v144
        v_dual_fmac_f32 v[72 + \rp*2], v141, v145 :: v_dual_fmac_f32 v[73 + \rp*2], v140, v148
        v_dual_fmac_f32 v[72 + \rp*2], v142, v146 :: v_dual_fmac_f32 v[73 + \rp*2], v141, v149
        v_dual_fmac_f32 v[72 + \rp*2], v143, v147 :: v_dual_fmac_f32 v[73 + \rp*2], v142, v150
        v_fmac_f32_e32  v[73 + \rp*2], v143, v151
        .if \rp < 3
            v_add_nc_u32_e32 v152, s48, v153
            v_add_nc_u32_e32 v153, s48, v152
            global_load_b128 v[144:147], v152, s[8:9] offset:(\c * 16)
            global_load_b128 v[148:151], v153, s[8:9] offset:(\c * 16)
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

k_attn_wmma_pf_i8:
    s_load_b256 s[4:11],  s[0:1], 0x0       // out_q8, qrgkv, rel_bias, sinks
    s_load_b256 s[12:19], s[0:1], 0x20      // kc, vc, B, pos0, is_swa, pad
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s16, 0
    s_cbranch_scc1 .Lexit

    // Decompose tgid (s2): kvh = tgid & 7 (s20), q0_wg = (tgid >> 3) * 32 (s2)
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

    v_lshrrev_b32_e32 v140, 5, v0
    v_readfirstlane_b32 s21, v140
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

    // Offset k_cache and v_cache by kvh * 256
    s_lshl_b32 s19, s20, 8
    s_add_u32  s12, s12, s19
    s_addc_u32 s13, s13, 0
    s_add_u32  s14, s14, s19
    s_addc_u32 s15, s15, 0

    // Scalar constants
    s_mov_b32 s25, 0xFF
    s_mov_b32 s29, 0xF1000000               // -2^99
    s_mov_b32 s40, 0x7FFFFFFF               // abs mask
    s_mov_b32 s41, 0x42FE0000               // +127.0f
    s_mov_b32 s42, 0xC2FE0000               // -127.0f
    s_mov_b32 s43, 0x3C010204               // 1/127.0f
    s_mov_b32 s46, 1024
    s_mov_b32 s47, 2047
    s_mov_b32 s48, 0xFFFFFF80               // -128 (step -2 rows * 64 B)
    s_mov_b32 s50, 0x3FB8AA3B               // log2(e)
    s_mov_b32 s51, 0x437F0000               // 255.0f
    s_mov_b32 s52, 0x38018388               // 1/(127*255)
    s_mov_b32 s53, 0x05010400               // byte interleave lo
    s_mov_b32 s54, 0x07030602               // byte interleave hi

    // Per-lane constants: v1 = col (0..15), v4 = (lane ^ 16) * 4
    v_and_b32_e32     v140, 31, v0
    v_and_b32_e32     v1,   15, v140
    v_xor_b32_e32     v4,   16, v140
    v_lshlrev_b32_e32 v4,   2,  v4

    v_cmp_gt_u32_e32 vcc_lo, s23, v1
    s_mov_b32 s28, vcc_lo

    // Load sink[q0_w + col, h] -> v5; l_run (v6) = 1.0f
    v_mov_b32_e32 v5, 0
    s_mov_b32     s19, 96
    v_mul_lo_u32  v141, v1, s19
    s_and_saveexec_b32 s31, s28
    global_load_b32 v5, v141, s[10:11] offset:0
    s_mov_b32 exec_lo, s31
    v_mov_b32_e32 v6, 1.0

    // =========================================================================
    // Load Q[q0_w + col, h, 0..127] (replicated) -> Q_i8 in v[80:111], q_scale in v112
    // =========================================================================
    s_lshl_b32 s19, s22, 9
    s_add_u32  s32, s6, s19
    s_addc_u32 s33, s7, 0
    s_mov_b32  s19, 34304
    v_mul_lo_u32 v72, v1, s19

    // Pass 1: maxabs over all 128 dims (8 iters x 16 floats) -> v112
    v_mov_b32_e32 v112, 0
    v_mov_b32_e32 v74, v72
    s_mov_b32 s30, 0
.Lq_p1_lp:
    .irp zr, 140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155
        v_mov_b32_e32 v\zr, 0
    .endr
    s_and_saveexec_b32 s31, s28
    global_load_b128 v[140:143], v74, s[32:33] offset:0
    global_load_b128 v[144:147], v74, s[32:33] offset:16
    global_load_b128 v[148:151], v74, s[32:33] offset:32
    global_load_b128 v[152:155], v74, s[32:33] offset:48
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)
    .irp sr, 140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155
        v_and_b32_e32 v\sr, s40, v\sr
        v_max_f32_e32 v112, v112, v\sr
    .endr
    v_add_nc_u32_e32 v74, 64, v74
    s_add_u32 s30, s30, 1
    s_cmp_lt_u32 s30, 8
    s_cbranch_scc1 .Lq_p1_lp

    // inv_q -> v75; q_scale = maxabs / (127 * sqrt(128)) -> v112
    v_rcp_f32_e32 v75, v112
    v_mul_f32_e32 v75, s41, v75
    v_cmp_lt_f32_e32 vcc_lo, 0, v112
    v_cndmask_b32_e32 v75, 0, v75, vcc_lo
    v_mul_f32_e32 v112, 0x3A3671D7, v112

    // Pass 2: reload from L1$ and quantize Q -> v[80:111] (32 VGPRs, 4 per db)
    .macro LOAD_Q_I8_BLK db, q0, q1, q2, q3
        .irp zr, 140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155
            v_mov_b32_e32 v\zr, 0
        .endr
        s_and_saveexec_b32 s31, s28
        global_load_b128 v[140:143], v72, s[32:33] offset:(\db * 64 + 0)
        global_load_b128 v[144:147], v72, s[32:33] offset:(\db * 64 + 16)
        global_load_b128 v[148:151], v72, s[32:33] offset:(\db * 64 + 32)
        global_load_b128 v[152:155], v72, s[32:33] offset:(\db * 64 + 48)
        s_mov_b32 exec_lo, s31
        s_waitcnt vmcnt(0)
        QUANT4_I8_PACK \q0, v140, v141, v142, v143, v75, v73, v74
        QUANT4_I8_PACK \q1, v144, v145, v146, v147, v75, v73, v74
        QUANT4_I8_PACK \q2, v148, v149, v150, v151, v75, v73, v74
        QUANT4_I8_PACK \q3, v152, v153, v154, v155, v75, v73, v74
    .endm

    LOAD_Q_I8_BLK 0, v80,  v81,  v82,  v83
    LOAD_Q_I8_BLK 1, v84,  v85,  v86,  v87
    LOAD_Q_I8_BLK 2, v88,  v89,  v90,  v91
    LOAD_Q_I8_BLK 3, v92,  v93,  v94,  v95
    LOAD_Q_I8_BLK 4, v96,  v97,  v98,  v99
    LOAD_Q_I8_BLK 5, v100, v101, v102, v103
    LOAD_Q_I8_BLK 6, v104, v105, v106, v107
    LOAD_Q_I8_BLK 7, v108, v109, v110, v111

    // K_i8 LDS read bases for db=0..3 (XOR 64 for db=4..7): v2, v7, v114, v115
    v_and_b32_e32     v140, 7, v1
    v_lshlrev_b32_e32 v141, 7, v1           // col * 128
    v_lshlrev_b32_e32 v2,   4, v140
    v_add_nc_u32_e32  v2,   v141, v2
    v_xor_b32_e32     v7,   1, v140
    v_lshlrev_b32_e32 v7,   4, v7
    v_add_nc_u32_e32  v7,   v141, v7
    v_xor_b32_e32     v114, 2, v140
    v_lshlrev_b32_e32 v114, 4, v114
    v_add_nc_u32_e32  v114, v141, v114
    v_xor_b32_e32     v115, 3, v140
    v_lshlrev_b32_e32 v115, 4, v115
    v_add_nc_u32_e32  v115, v141, v115

    // v3 = LDS_VT_I8 + col * 16 (zero-conflict ds_load_b128; db step = 256)
    v_lshlrev_b32_e32 v3, 4, v1
    v_add_nc_u32_e32  v3, LDS_VT_I8, v3

    // Cooperative loader global offsets (Waves 0..3): v1 = g_off_k, v113 = g_off_v
    v_lshrrev_b32_e32 v140, 3, v0           // pos
    v_and_b32_e32     v141, 7, v0           // db
    v_lshlrev_b32_e32 v1,   11, v140
    v_lshlrev_b32_e32 v141, 5, v141
    v_add_nc_u32_e32  v1,   v1, v141
    v_lshlrev_b32_e32 v113, 1, v0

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

    s_cmp_ge_u32 s27, s24
    s_cbranch_scc0 .Lepilogue

    // Prologue: issue K[k_base] -> v[144:151] (Waves 0..3)
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lkv_loop
    COMPUTE_KV_PTRS
    ISSUE_K_COOP

    // =========================================================================
    // Main 2-Barrier Software-Pipelined INT8-WMMA KV Loop
    // =========================================================================
.Lkv_loop:
    // 1. Stage K[t] in v[144:151] -> K_i8 (see header) + interleaved k_scale,
    //    then issue V[t] -> v[116:131] (overlapped with QK WMMA)
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lbar_after_k
    s_waitcnt vmcnt(0)

    v_mov_b32_e32 v132, 0
    .irp ki, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_f16_e64 v[116 + \ki*2], v[144 + \ki]
        v_lshrrev_b32_e32 v133, 16, v[144 + \ki]
        v_cvt_f32_f16_e64 v[117 + \ki*2], v133
        v_and_b32_e32 v134, s40, v[116 + \ki*2]
        v_and_b32_e32 v135, s40, v[117 + \ki*2]
        v_max_f32_e32 v132, v132, v134
        v_max_f32_e32 v132, v132, v135
    .endr

    // 8-lane DPP maxabs across db=0..7
    v_max_f32_dpp v132, v132, v132 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v132, v132, v132 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v132, v132, v132 row_xmask:4 row_mask:0xf bank_mask:0xf

    // Store interleaved k_scale at LDS_K_SCALE + (pos&1)*32 + (pos>>1)*4 (lane db==0)
    v_mul_f32_e32     v133, s43, v132
    v_and_b32_e32     v134, 7, v0           // db
    v_lshrrev_b32_e32 v135, 3, v0           // pos
    v_cmp_eq_u32_e32  vcc_lo, 0, v134
    s_and_saveexec_b32 s31, vcc_lo
    v_and_b32_e32     v136, 1, v135
    v_lshlrev_b32_e32 v136, 5, v136         // (pos & 1) * 32
    v_lshrrev_b32_e32 v137, 1, v135
    v_lshlrev_b32_e32 v137, 2, v137         // (pos >> 1) * 4
    v_add_nc_u32_e32  v136, v136, v137
    ds_store_b32      v136, v133 offset:LDS_K_SCALE
    s_mov_b32 exec_lo, s31

    // inv_k -> v133
    v_rcp_f32_e32     v133, v132
    v_mul_f32_e32     v133, s41, v133
    v_cmp_lt_f32_e32  vcc_lo, 0, v132
    v_cndmask_b32_e32 v133, 0, v133, vcc_lo

    QUANT4_I8_PACK v144, v116, v117, v118, v119, v133, v136, v137
    QUANT4_I8_PACK v145, v120, v121, v122, v123, v133, v136, v137
    QUANT4_I8_PACK v146, v124, v125, v126, v127, v133, v136, v137
    QUANT4_I8_PACK v147, v128, v129, v130, v131, v133, v136, v137

    v_and_b32_e32     v136, 7, v135
    v_xor_b32_e32     v136, v136, v134
    v_lshlrev_b32_e32 v136, 4, v136
    v_lshlrev_b32_e32 v137, 7, v135
    v_add_nc_u32_e32  v136, v137, v136
    ds_store_b128     v136, v[144:147] offset:LDS_K_I8

    // Issue V[t] -> v[116:131] (8 pairs stepping s[34:35] by +4096 for 13-bit offset)
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s27, s19
    s_cbranch_scc0 .Lv_part
    .irp vp, 0, 1, 2, 3, 4, 5, 6, 7
        global_load_u16 v[116 + \vp*2 + 0], v113, s[34:35] offset:0
        global_load_u16 v[116 + \vp*2 + 1], v113, s[34:35] offset:2048
        .if \vp < 7
            s_add_u32  s34, s34, 4096
            s_addc_u32 s35, s35, 0
        .endif
    .endr
    s_branch .Lv_issued
.Lv_part:
    .irp vp, 0, 1, 2, 3, 4, 5, 6, 7
        v_mov_b32_e32 v[116 + \vp*2 + 0], 0
        v_mov_b32_e32 v[116 + \vp*2 + 1], 0
        s_add_u32 s19, s24, (\vp*2 + 0)
        s_cmp_ge_u32 s27, s19
        s_cbranch_scc0 .Lv_ps0_\vp
        global_load_u16 v[116 + \vp*2 + 0], v113, s[34:35] offset:0
.Lv_ps0_\vp:
        s_add_u32 s19, s24, (\vp*2 + 1)
        s_cmp_ge_u32 s27, s19
        s_cbranch_scc0 .Lv_ps1_\vp
        global_load_u16 v[116 + \vp*2 + 1], v113, s[34:35] offset:2048
.Lv_ps1_\vp:
        .if \vp < 7
            s_add_u32  s34, s34, 4096
            s_addc_u32 s35, s35, 0
        .endif
    .endr
.Lv_issued:
    s_waitcnt lgkmcnt(0)
.Lbar_after_k:
    s_barrier

    // 2. S_i32 = K_i8 @ Q_i8^T (8x ping-pong v_wmma_i32_16x16x16_iu8 neg_lo:[1,1,0])
    //    Preserves v[116:131] (in-flight V[t]). Uses v[132:139] for K_A ping-pong.
    ds_load_b128 v[132:135], v2   offset:0
    ds_load_b128 v[136:139], v7   offset:0
    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[132:135], v[80:83],   0       neg_lo:[1,1,0]
    ds_load_b128 v[132:135], v114 offset:0

    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[136:139], v[84:87],   v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[136:139], v115 offset:0

    v_xor_b32_e32 v2,   64, v2
    v_xor_b32_e32 v7,   64, v7
    v_xor_b32_e32 v114, 64, v114
    v_xor_b32_e32 v115, 64, v115

    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[132:135], v[88:91],   v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[132:135], v2   offset:0

    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[136:139], v[92:95],   v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[136:139], v7   offset:0

    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[132:135], v[96:99],   v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[132:135], v114 offset:0

    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[136:139], v[100:103], v[72:79] neg_lo:[1,1,0]
    ds_load_b128 v[136:139], v115 offset:0

    v_xor_b32_e32 v2,   64, v2
    v_xor_b32_e32 v7,   64, v7
    v_xor_b32_e32 v114, 64, v114
    v_xor_b32_e32 v115, 64, v115

    s_waitcnt lgkmcnt(1)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[132:135], v[104:107], v[72:79] neg_lo:[1,1,0]
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[72:79], v[136:139], v[108:111], v[72:79] neg_lo:[1,1,0]

    // Dequantize S_f32[r] = float(S_i32[r]) * q_scale * k_scale_interleaved[half*8 + r]
    v_and_b32_e32     v140, 16, v0
    v_lshlrev_b32_e32 v140, 1, v140         // half * 32
    ds_load_b128 v[144:147], v140 offset:(LDS_K_SCALE + 0)
    ds_load_b128 v[148:151], v140 offset:(LDS_K_SCALE + 16)
    .irp sr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \sr], v[72 + \sr]
    .endr
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v140, v112
    v_mov_b32_e32 v141, v112
    .irp sr, 0, 2, 4, 6
        v_dual_mul_f32 v[144 + \sr], v140, v[144 + \sr] :: v_dual_mul_f32 v[145 + \sr], v141, v[145 + \sr]
        v_dual_mul_f32 v[72 + \sr],  v[144 + \sr], v[72 + \sr] :: v_dual_mul_f32 v[73 + \sr], v[145 + \sr], v[73 + \sr]
    .endr

    // 3. Stage V[t] in v[116:131] -> V_T (see header)_i8 + interleaved v_scale/255
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lrel_chk
    s_waitcnt vmcnt(0)

    v_mov_b32_e32 v132, 0
    .irp vp, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_cvt_f32_f16_e64 v[116 + \vp], v[116 + \vp]
        v_and_b32_e32 v133, s40, v[116 + \vp]
        v_max_f32_e32 v132, v132, v133
    .endr

    // Store interleaved v_scale_div255 at LDS_V_SCALE + db*64 + (dl&1)*32 + (dl>>1)*4
    v_mul_f32_e32     v133, s52, v132
    v_lshrrev_b32_e32 v134, 4, v0           // db (0..7)
    v_and_b32_e32     v135, 15, v0          // dl (0..15)
    v_lshlrev_b32_e32 v134, 6, v134         // db * 64
    v_and_b32_e32     v136, 1, v135
    v_lshlrev_b32_e32 v136, 5, v136         // (dl & 1) * 32
    v_lshrrev_b32_e32 v137, 1, v135
    v_lshlrev_b32_e32 v137, 2, v137         // (dl >> 1) * 4
    v_add_nc_u32_e32  v134, v134, v136
    v_add_nc_u32_e32  v134, v134, v137
    ds_store_b32      v134, v133 offset:LDS_V_SCALE

    v_rcp_f32_e32     v133, v132
    v_mul_f32_e32     v133, s41, v133
    v_cmp_lt_f32_e32  vcc_lo, 0, v132
    v_cndmask_b32_e32 v133, 0, v133, vcc_lo

    QUANT4_I8_PACK v144, v116, v117, v118, v119, v133, v136, v137
    QUANT4_I8_PACK v145, v120, v121, v122, v123, v133, v136, v137
    QUANT4_I8_PACK v146, v124, v125, v126, v127, v133, v136, v137
    QUANT4_I8_PACK v147, v128, v129, v130, v131, v133, v136, v137

    v_lshlrev_b32_e32 v134, 4, v0           // d * 16
    ds_store_b128     v134, v[144:147] offset:LDS_VT_I8

.Lrel_chk:
    // 4. Relative bias (skipped in 2 cycles when dist >= 1024)
    s_add_u32 s19, s24, 1039
    s_cmp_lt_u32 s49, s19
    s_cbranch_scc0 .Lrel_done
    s_cmp_eq_u32 s28, 0
    s_cbranch_scc1 .Lrel_done

    v_and_b32_e32     v140, 15, v0
    s_mov_b32         s19, 34304
    v_mul_lo_u32      v158, v140, s19       // col * 34304
    v_add_nc_u32_e32  v159, s49, v140       // q_pos = q_pos_min_w + col
    v_and_b32_e32     v141, 16, v0
    v_lshrrev_b32_e32 v141, 4, v141         // half (0 or 1)
    v_add_nc_u32_e32  v141, s24, v141       // k_base + half
    v_sub_nc_u32_e32  v159, v159, v141      // d0 = q_pos - (k_base + half)

    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s49, s19
    s_cbranch_scc0 .Lrel_guard
    s_add_u32 s19, s49, s23
    s_sub_u32 s19, s19, 1
    s_sub_u32 s19, s19, s24
    s_cmp_lt_u32 s19, s46
    s_cbranch_scc0 .Lrel_guard

    v_lshlrev_b32_e32 v159, 6, v159
    s_and_saveexec_b32 s31, s28
    REL_BIAS_FAST_CHUNK4 0
    REL_BIAS_FAST_CHUNK4 1
    REL_BIAS_FAST_CHUNK4 2
    REL_BIAS_FAST_CHUNK4 3
    s_mov_b32 exec_lo, s31
    s_branch .Lrel_done

.Lrel_guard:
    s_mov_b32 s30, 0
.Lrel_g_lp:
    v_mov_b32_e32 v140, 0
    v_mov_b32_e32 v141, 0
    v_mov_b32_e32 v142, 0
    v_mov_b32_e32 v143, 0
    v_add_nc_u32_e32 v150, s30, v158
    s_and_saveexec_b32 s31, s28
    global_load_b128 v[140:143], v150, s[36:37] offset:0
    s_mov_b32 exec_lo, s31
    s_waitcnt vmcnt(0)
    v_mov_b32_e32 v148, v159
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32 vcc_lo, s46, v148
        s_and_b32 s19, vcc_lo, s28
        s_and_saveexec_b32 s31, s19
        s_cbranch_execz .Lrg_sk_\rr
        v_lshlrev_b32_e32 v149, 6, v148
        v_add_nc_u32_e32  v149, s30, v149
        global_load_b128 v[144:147], v149, s[8:9] offset:0
        s_waitcnt vmcnt(0)
        v_fmac_f32_e32 v[72 + \rr], v140, v144
        v_fmac_f32_e32 v[72 + \rr], v141, v145
        v_fmac_f32_e32 v[72 + \rr], v142, v146
        v_fmac_f32_e32 v[72 + \rr], v143, v147
.Lrg_sk_\rr:
        s_mov_b32 exec_lo, s31
        .if \rr < 7
            v_add_nc_u32_e32 v148, -2, v148
        .endif
    .endr
    s_add_u32 s30, s30, 16
    s_cmp_lt_u32 s30, 64
    s_cbranch_scc1 .Lrel_g_lp
.Lrel_done:

    // 5. Masking (see k_attn_wmma_pf.s)
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s49, s19
    s_cbranch_scc0 .Ldo_mask
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Ldo_sm
    s_add_u32 s19, s49, s23
    s_sub_u32 s19, s19, 1
    s_sub_u32 s19, s19, s24
    s_cmp_lt_u32 s19, s46
    s_cbranch_scc1 .Ldo_sm

.Ldo_mask:
    v_and_b32_e32     v155, 15, v0
    v_add_nc_u32_e32  v155, s49, v155
    v_and_b32_e32     v154, 16, v0
    v_lshrrev_b32_e32 v154, 4, v154
    v_add_nc_u32_e32  v154, s24, v154
    v_mov_b32_e32     v153, s29

    s_cmp_eq_u32 s18, 0
    s_cbranch_scc0 .Lmask_swa
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_ge_u32_e32  vcc_lo, v155, v154
        v_cndmask_b32_e32 v[72 + \rr], v153, v[72 + \rr], vcc_lo
        .if \rr < 7
            v_add_nc_u32_e32 v154, 2, v154
        .endif
    .endr
    s_branch .Ldo_sm

.Lmask_swa:
    v_sub_nc_u32_e32 v154, v155, v154
    .irp rr, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32  vcc_lo, s46, v154
        v_cndmask_b32_e32 v[72 + \rr], v153, v[72 + \rr], vcc_lo
        .if \rr < 7
            v_add_nc_u32_e32 v154, -2, v154
        .endif
    .endr

.Ldo_sm:
    // 6. Skip-rescale online softmax + pack replicated P_u8 -> v[72:75] (only 2 bpermutes)
    v_max_f32_e32 v140, v72, v73
    v_max_f32_e32 v141, v74, v75
    v_max_f32_e32 v142, v76, v77
    v_max_f32_e32 v143, v78, v79
    v_max_f32_e32 v140, v140, v141
    v_max_f32_e32 v142, v142, v143
    v_max_f32_e32 v140, v140, v142
    ds_bpermute_b32 v141, v4, v140
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32 v140, v140, v141

    v_cmp_gt_f32_e32 vcc_lo, v140, v5
    s_cbranch_vccz .Lsm_no_resc

    v_max_f32_e32 v143, v5, v140
    v_sub_f32_e32 v142, v5, v143
    v_mul_f32_e32 v142, s50, v142
    v_exp_f32_e32 v142, v142
    v_mov_b32_e32 v5,   v143
    v_mul_f32_e32 v6,   v6, v142
    v_mov_b32_e32 v143, v142
    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v142, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v143, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v142, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v143, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v142, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v143, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v142, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v143, v[\ob + 7]
    .endr

.Lsm_no_resc:
    v_mov_b32_e32 v142, v5
    v_dual_sub_f32 v72, v72, v142 :: v_dual_sub_f32 v73, v73, v5
    v_dual_sub_f32 v74, v74, v142 :: v_dual_sub_f32 v75, v75, v5
    v_dual_sub_f32 v76, v76, v142 :: v_dual_sub_f32 v77, v77, v5
    v_dual_sub_f32 v78, v78, v142 :: v_dual_sub_f32 v79, v79, v5
    v_mov_b32_e32 v142, s50
    v_mov_b32_e32 v143, s50
    v_dual_mul_f32 v72, v142, v72 :: v_dual_mul_f32 v73, v143, v73
    v_dual_mul_f32 v74, v142, v74 :: v_dual_mul_f32 v75, v143, v75
    v_dual_mul_f32 v76, v142, v76 :: v_dual_mul_f32 v77, v143, v77
    v_dual_mul_f32 v78, v142, v78 :: v_dual_mul_f32 v79, v143, v79
    .irp sreg, v72, v73, v74, v75, v76, v77, v78, v79
        v_exp_f32_e32 \sreg, \sreg
    .endr

    v_add_f32_e32 v140, v72, v73
    v_add_f32_e32 v141, v74, v75
    v_add_f32_e32 v142, v76, v77
    v_add_f32_e32 v143, v78, v79
    v_add_f32_e32 v140, v140, v141
    v_add_f32_e32 v142, v142, v143
    v_add_f32_e32 v140, v140, v142
    ds_bpermute_b32 v141, v4, v140
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v140, v140, v141
    v_add_f32_e32 v6,   v6,   v140

    // Pack even/odd P_u8 into 2 DWORDs, exchange via 2 bpermutes, interleave via v_perm -> v[72:75]
    QUANT4_U8_PACK v72, v72, v73, v74, v75, v140, v141
    QUANT4_U8_PACK v73, v76, v77, v78, v79, v140, v141
    ds_bpermute_b32 v140, v4, v72
    ds_bpermute_b32 v141, v4, v73
    s_waitcnt lgkmcnt(0)
    v_and_b32_e32    v142, 16, v0
    v_cmp_eq_u32_e32 vcc_lo, 0, v142
    v_cndmask_b32_e32 v152, v140, v72,  vcc_lo  // even_lo = [p0,p2,p4,p6]
    v_cndmask_b32_e32 v153, v72,  v140, vcc_lo  // odd_lo  = [p1,p3,p5,p7]
    v_cndmask_b32_e32 v154, v141, v73,  vcc_lo  // even_hi = [p8,p10,p12,p14]
    v_cndmask_b32_e32 v155, v73,  v141, vcc_lo  // odd_hi  = [p9,p11,p13,p15]
    v_perm_b32 v72, v153, v152, s53
    v_perm_b32 v73, v153, v152, s54
    v_perm_b32 v74, v155, v154, s53
    v_perm_b32 v75, v155, v154, s54

    // 7. Advance k_base; Waves 0..3 prefetch K[t+1] -> v[144:151] (overlapped with PV)
    s_add_u32 s24, s24, 16
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lbar_before_pv
    s_cmp_ge_u32 s27, s24
    s_cbranch_scc0 .Lbar_before_pv
    COMPUTE_KV_PTRS
    ISSUE_K_COOP
.Lbar_before_pv:
    s_waitcnt lgkmcnt(0)
    s_barrier

    // 8. O += float(V_T_i8 @ P_u8) * v_scale_div255 (8x ping-pong iu8 neg_lo:[1,0,0])
    //    Preserves v[144:151] (in-flight K[t+1]).
    //    v140 = half*32, v[116:123] = C_i32, v[124:131] = V_A ping-pong, v[132:139] = v_scale.
    v_and_b32_e32     v140, 16, v0
    v_lshlrev_b32_e32 v140, 1, v140

    ds_load_b128 v[124:127], v3 offset:(0 * 256)
    ds_load_b128 v[128:131], v3 offset:(1 * 256)
    .irp db, 0, 1, 2, 3, 4, 5, 6, 7
        ds_load_b128 v[132:135], v140 offset:(LDS_V_SCALE + \db * 64 + 0)
        ds_load_b128 v[136:139], v140 offset:(LDS_V_SCALE + \db * 64 + 16)
        .if \db < 6
            s_waitcnt lgkmcnt(3)
        .else
            s_waitcnt lgkmcnt(2)
        .endif
        .if (\db & 1) == 0
            v_wmma_i32_16x16x16_iu8 v[116:123], v[124:127], v[72:75], 0 neg_lo:[1,0,0]
        .else
            v_wmma_i32_16x16x16_iu8 v[116:123], v[128:131], v[72:75], 0 neg_lo:[1,0,0]
        .endif
        .if \db < 6
            .if (\db & 1) == 0
                ds_load_b128 v[124:127], v3 offset:((\db + 2) * 256)
            .else
                ds_load_b128 v[128:131], v3 offset:((\db + 2) * 256)
            .endif
            s_waitcnt lgkmcnt(1)
        .else
            s_waitcnt lgkmcnt(0)
        .endif
        .irp vr, 0, 1, 2, 3, 4, 5, 6, 7
            v_cvt_f32_i32_e32 v[116 + \vr], v[116 + \vr]
            v_fmac_f32_e32    v[8 + \db * 8 + \vr], v[116 + \vr], v[132 + \vr]
        .endr
    .endr

    s_cmp_ge_u32 s27, s24
    s_cbranch_scc1 .Lkv_loop

    // Epilogue (see k_attn_wmma_pf.s)
.Lepilogue:
    s_barrier
    s_cmp_eq_u32 s23, 0
    s_cbranch_scc1 .Lexit

    v_rcp_f32_e32 v142, v6
    v_mov_b32_e32 v143, v142
    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v142, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v143, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v142, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v143, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v142, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v143, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v142, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v143, v[\ob + 7]
    .endr

    s_lshl_b32 s28, s21, 11
    v_and_b32_e32     v140, 31, v0
    v_and_b32_e32     v1,   15, v140
    v_lshlrev_b32_e32 v2,   2,  v140
    v_lshrrev_b32_e32 v141, 4,  v140

    v_lshlrev_b32_e32 v142, 7, v1
    v_lshlrev_b32_e32 v143, 2, v141
    v_add_nc_u32_e32  v142, v142, v143
    v_add_nc_u32_e32  v142, s28,  v142

    s_mov_b32 s29, 128
    s_mov_b32 s30, 34304
    s_mov_b32 s31, 3840

    .macro EPILOGUE_CHUNK_IK ch, ob0, ob1
        ds_store_b32 v142, v[\ob0 + 0] offset:0
        ds_store_b32 v142, v[\ob0 + 1] offset:8
        ds_store_b32 v142, v[\ob0 + 2] offset:16
        ds_store_b32 v142, v[\ob0 + 3] offset:24
        ds_store_b32 v142, v[\ob0 + 4] offset:32
        ds_store_b32 v142, v[\ob0 + 5] offset:40
        ds_store_b32 v142, v[\ob0 + 6] offset:48
        ds_store_b32 v142, v[\ob0 + 7] offset:56
        ds_store_b32 v142, v[\ob1 + 0] offset:64
        ds_store_b32 v142, v[\ob1 + 1] offset:72
        ds_store_b32 v142, v[\ob1 + 2] offset:80
        ds_store_b32 v142, v[\ob1 + 3] offset:88
        ds_store_b32 v142, v[\ob1 + 4] offset:96
        ds_store_b32 v142, v[\ob1 + 5] offset:104
        ds_store_b32 v142, v[\ob1 + 6] offset:112
        ds_store_b32 v142, v[\ob1 + 7] offset:120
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
        ds_load_b32     v144, v7 offset:0
        global_load_b32 v145, v2, s[32:33] offset:(\ch * 128)
        s_waitcnt vmcnt(0) lgkmcnt(0)

        GATE_QUANT_IK v144, v145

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
.Lk_attn_wmma_pf_i8_end:
.size k_attn_wmma_pf_i8, .Lk_attn_wmma_pf_i8_end-k_attn_wmma_pf_i8

.rodata
.p2align 6
.amdhsa_kernel k_attn_wmma_pf_i8
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 64
    .amdhsa_group_segment_fixed_size 12288
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 160
    .amdhsa_next_free_sgpr 60
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
