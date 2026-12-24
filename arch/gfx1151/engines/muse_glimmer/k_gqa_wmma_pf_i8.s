// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/muse_glimmer/k_gqa_wmma_pf_i8.s
// Native RDNA3.5 (gfx1151) 8-Wave Cooperative INT8-WMMA Flash-GQA Prefill SDPA
// (32 Q / 2 KV = 16 Q heads per KV head, HD=128, F16 KV cache)
// + SWA-2048 Ring / Global Full Causal + Sigmoid Output Gate + inline Q8_1
//
// Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
//   - Replaces all 16x v_wmma_f32_16x16x16_f16 per 16-pos KV tile with
//     16x v_wmma_i32_16x16x16_iu8 (2x peak WMMA TOPS on RDNA3.5):
//       * Q_i8[16, 128] quantized once per head -> 32 VGPRs (half of FP16 Q)
//       * K_i8[16, 128] quantized cooperatively per pos -> 2,304 B LDS (stride 144 B)
//       * S_i32 = K_i8 @ Q_i8^T (8x v_wmma_i32_16x16x16_iu8 neg_lo:[1,1,0])
//       * P_u8 = clamp(rndne(P * 255), 0, 255) -> 4 replicated VGPRs (2 bpermutes)
//       * V_T_i8[128, 16] cooperatively transposed & quantized per dim (2,048 B LDS)
//       * O_i32 = V_T_i8 @ P_u8 (8x v_wmma_i32_16x16x16_iu8 neg_lo:[1,0,0])
//       * O += float(O_i32) * (scale_v[d] / 255.0f)
//   - Exact 56B kernarg ABI & launch grid of k_gqa_wmma_pf.s
//
// Launch: block_x = 256, grid_x = ((B + 7) >> 3) * 2 * 256, lds_bytes = 16384
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_gqa_wmma_pf_i8
.p2align 8
.type k_gqa_wmma_pf_i8,@function

.set LDS_VT_I8,   0
.set LDS_V_SCALE, 2048
.set LDS_V_F16,   4096
.set LDS_K_I8,    8192
.set LDS_K_SCALE, 10496

// Pack 4 f32 values to i8x4 (see k_gqa_wmma_pf_i8.asm). Clobbers vt0, vt1.
// Uses s25=0xFF, s36=0x42FE0000 (+127), s37=0xC2FE0000 (-127).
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

// Online softmax in log2 domain + pack replicated unsigned P_u8 into v[112:115] + O *= alpha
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
    v_exp_f32_e32 v136, v136                // alpha
    v_mov_b32_e32 v5, v137                  // m_run = m_new

    .irp sr, v72, v73, v74, v75, v76, v77, v78, v79
        v_sub_f32_e32 \sr, \sr, v137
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

    // Quantize P[2*r + half] -> u8 [0..255], pack own 8 bytes into v124 (r=0..3) & v125 (r=4..7)
    s_mov_b32 s33, 0x437F0000               // 255.0f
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

    // Swap even/odd half-waves (only 2 bpermutes) -> interleave into replicated v[112:115]
    ds_bpermute_b32 v126, v4, v124
    ds_bpermute_b32 v127, v4, v125
    s_waitcnt lgkmcnt(0)
    v_and_b32_e32 v128, 16, v0
    v_cmp_eq_u32_e32 vcc_lo, 0, v128        // vcc = 1 iff half == 0
    v_cndmask_b32_e32 v128, v126, v124, vcc_lo  // even0 = [P0, P2, P4, P6]
    v_cndmask_b32_e32 v129, v124, v126, vcc_lo  // odd0  = [P1, P3, P5, P7]
    v_cndmask_b32_e32 v130, v127, v125, vcc_lo  // even1 = [P8, P10, P12, P14]
    v_cndmask_b32_e32 v131, v125, v127, vcc_lo  // odd1  = [P9, P11, P13, P15]
    s_mov_b32 s42, 0x05010400               // interleave lo: [odd0, even0] -> [o1,e1,o0,e0]
    s_mov_b32 s43, 0x07030602               // interleave hi: [odd0, even0] -> [o3,e3,o2,e2]
    v_perm_b32 v112, v129, v128, s42        // [P3, P2, P1, P0]
    v_perm_b32 v113, v129, v128, s43        // [P7, P6, P5, P4]
    v_perm_b32 v114, v131, v130, s42        // [P11, P10, P9, P8]
    v_perm_b32 v115, v131, v130, s43        // [P15, P14, P13, P12]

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

// Native gfx1151 V_T_i8 @ P_u8 pair (2x ds_load_b128 + 2x INT8 WMMA + broadcast scale_v fold)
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

// Inline Wave32 FP32 -> Q8_1 quantizer (identical to k_gqa_wmma_pf.s)
.macro GATE_QUANT_EP val_v, gate_v
    v_mul_f32_e32 \gate_v, 0xBFB8AA3B, \gate_v
    v_exp_f32_e32 \gate_v, \gate_v
    v_add_f32_e32 \gate_v, 1.0, \gate_v
    v_rcp_f32_e32 \gate_v, \gate_v
    v_mul_f32_e32 \val_v, \val_v, \gate_v

    v_and_b32_e32 v80, 31, v0
    v_lshrrev_b32_e32 v81, 5, v6
    v_readfirstlane_b32 s34, v81
    s_mul_i32 s34, s34, 40
    s_add_u32 s32, s4, s34
    s_addc_u32 s33, s5, 0

    s_mov_b32 s34, 0x7FFFFFFF
    v_and_b32_e32 v81, s34, \val_v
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
    s_mov_b32 s34, 0x42FE0000
    s_mov_b32 s35, 0xC2FE0000
    v_min_f32_e32 v83, s34, v83
    v_max_f32_e32 v83, s35, v83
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

    s_mov_b32 s34, 0xFF
    v_and_b32_e32 v85, s34, v85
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
    s_and_saveexec_b32 s36, vcc_lo
    global_store_b32 v82, v88, s[32:33] offset:8

    v_cmp_eq_u32_e32 vcc_lo, 0, v80
    s_and_saveexec_b32 s37, vcc_lo
    global_store_b32 v82, v84, s[32:33]
    global_store_b32 v82, v86, s[32:33] offset:4
    s_mov_b32 exec_lo, s36
.endm

k_gqa_wmma_pf_i8:
    s_load_b256 s[4:11], s[0:1], 0x0
    s_load_b128 s[12:15], s[0:1], 0x20
    s_load_b32  s38, s[0:1], 0x30
    s_waitcnt lgkmcnt(0)

    s_lshr_b32 s39, s2, 1
    s_lshl_b32 s39, s39, 3                  // r0 = (tgid >> 1) * 8
    s_and_b32  s18, s2, 1                   // kvh

    v_lshrrev_b32_e32 v124, 5, v0
    v_readfirstlane_b32 s17, v124           // wave_id (0..7)
    s_add_u32 s16, s39, s17                 // row

    // Cooperative eligibility check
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

    s_mov_b32 s46, s40                      // min_pos = p0
    s_mov_b32 s28, s54                      // max_pos = p7
    s_mov_b32 s40, 1
    s_branch .Lcoop_chk_done
.Lnot_coop:
    s_mov_b32 s40, 0
.Lcoop_chk_done:

    s_cmp_lt_u32 s16, s38
    s_cbranch_scc1 .Lrow_in_bounds
    s_endpgm
.Lrow_in_bounds:

    s_lshl_b32 s19, s16, 3
    s_add_u32  s12, s12, s19
    s_addc_u32 s13, s13, 0
    s_load_b64 s[20:21], s[12:13], 0x0
    s_waitcnt lgkmcnt(0)

    s_mul_i32  s19, s16, 5120
    s_add_u32  s4, s4, s19
    s_addc_u32 s5, s5, 0

    s_mul_i32  s19, s16, 34816
    s_lshl_b32 s32, s18, 13
    s_add_u32  s19, s19, s32
    s_add_u32  s6, s6, s19
    s_addc_u32 s7, s7, 0
    s_add_u32  s22, s6, 18432
    s_addc_u32 s23, s7, 0

    s_mul_i32  s19, s21, s15
    s_lshl_b32 s32, s18, 8
    s_add_u32  s19, s19, s32
    s_add_u32  s8, s8, s19
    s_addc_u32 s9, s9, 0
    s_add_u32  s10, s10, s19
    s_addc_u32 s11, s11, 0

    v_and_b32_e32 v124, 31, v0
    v_and_b32_e32 v1, 15, v124              // v1 = col = m (0..15)
    v_lshrrev_b32_e32 v122, 4, v124         // v122 = half (0 or 1)
    v_xor_b32_e32 v4, 16, v124
    v_lshlrev_b32_e32 v4, 2, v4             // v4 = (lane ^ 16) * 4

    s_mov_b32 s25, 0xFF
    s_mov_b32 s34, 0x7FFFFFFF
    s_mov_b32 s35, 0xFFFF
    s_mov_b32 s36, 0x42FE0000
    s_mov_b32 s37, 0xC2FE0000

    // ------------------------------------------------------------------------
    // Quantize Q[16, 128] ONCE -> replicated Q_i8 in v[80:111] (32 VGPRs)
    // and v116 = (amax_q / 127) * (1/sqrt(128)) * log2(e)
    // ------------------------------------------------------------------------
    v_lshlrev_b32_e32 v72, 9, v1            // col * 512 (replicated across both half-waves)
    v_mov_b32_e32 v73, v72                  // running Q addr for Pass 1
    v_mov_b32_e32 v124, 0                   // amax_q = 0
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

    v_mul_f32_e32 v116, 0x3A839B24, v124    // q_eff_scale = log2(e) / (127 * sqrt(128))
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

    // Own t_start -> s26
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
    // FAST 8-WAVE COOPERATIVE INT8-WMMA PATH (strictly interior tiles only so
    // V_T_i8 per-dim amax never sees future or out-of-window positions, making
    // cooperative output bit-identical to fallback regardless of row%8/batch)
    // ========================================================================
    s_mov_b32 s47, 0                        // s47 = coop_start
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lcoop_enter
    s_cmp_ge_u32 s28, 2048
    s_cbranch_scc0 .Lcoop_enter
    // SWA with max_pos >= 2048: coop_start = align_up_16(max_pos - 2047) = (max_pos - 2032) & ~15
    s_sub_u32 s47, s28, 2032
    s_lshr_b32 s47, s47, 4
    s_lshl_b32 s47, s47, 4
    // Process any per-wave left SWA boundary tile(s) [align_down_16(s26) .. s47-1] via private LDS
    s_lshr_b32 s24, s26, 4
    s_lshl_b32 s24, s24, 4
    s_sub_u32 s48, s47, 1
    s_cmp_ge_u32 s48, s24
    s_cbranch_scc1 .Lfb_setup
.Lswa_left_done:
    s_barrier

.Lcoop_enter:
    s_mov_b32 s24, s47
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s46, s19
    s_cbranch_scc0 .Lfb_from_coop

    // Compute cooperative LDS offsets (see header):
    //   v2   = LDS_K_I8 + m * 144                         (16B-aligned K_i8 WMMA A read)
    //   v3   = LDS_VT_I8 + m * 16                         (16B-aligned V_T_i8 WMMA A read)
    //   v7   = LDS_K_I8 + pos_t * 144 + col_t * 8         (K_i8 store)
    //   v117 = LDS_K_SCALE + half * 4                     (scale_k[2*r + half] broadcast)
    //   v118 = LDS_V_SCALE + half * 4                     (scale_v[2*r + half] broadcast)
    //   v119 = LDS_V_F16 + pos_t * 256 + col_t * 16       (raw V_f16 store)
    //   v120 = LDS_V_F16 + (tid&15)*256 + (tid>>4)*16     (transposed V_f16 read)
    //   v121 = LDS_VT_I8 + ((tid>>4)*8)*16 + (tid&15)     (transposed V_T_i8 b8 store)
    v_mul_lo_u32 v2, 144, v1
    v_add_nc_u32_e32 v2, LDS_K_I8, v2

    v_lshlrev_b32_e32 v3, 4, v1             // m * 16 (LDS_VT_I8 = 0)

    v_lshlrev_b32_e32 v117, 2, v122         // half * 4
    v_add_nc_u32_e32 v118, LDS_V_SCALE, v117
    v_add_nc_u32_e32 v117, LDS_K_SCALE, v117

    v_lshrrev_b32_e32 v124, 4, v0           // pos_t = tid >> 4
    v_and_b32_e32 v125, 15, v0              // col_t = tid & 15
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

    v_lshlrev_b32_e32 v121, 7, v124         // (tid >> 4) * 128
    v_add_nc_u32_e32 v121, v121, v125       // + t

.Lcoop_loop:
    // Strictly interior tile: s26 <= t_blk and t_blk + 15 <= s46 <= s20 for all 8 waves
    v_lshrrev_b32_e32 v124, 4, v0
    v_add_nc_u32_e32 v124, s24, v124

    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lcoop_nowrap
    v_and_b32_e32 v124, s27, v124
.Lcoop_nowrap:
    v_lshlrev_b32_e32 v124, 9, v124
    v_and_b32_e32 v125, 15, v0
    v_lshlrev_b32_e32 v125, 4, v125
    v_add_nc_u32_e32 v128, v124, v125

    global_load_b128 v[124:127], v128, s[8:9]
    global_load_b128 v[144:147], v128, s[10:11]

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

    v_mul_f32_e32 v125, 0x3C010204, v124    // scale_k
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

    // S_i32 = K_i8 @ Q_i8^T (8x native gfx1151 INT8 WMMA)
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

    // Broadcast-load scale_k[2*r + half] -> v[132:139]
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_load_b32 v[132 + \r], v117 offset:(\r * 8)
    .endr
    s_waitcnt lgkmcnt(0)
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[72 + \r], v[72 + \r]
        v_mul_f32_e32 v[132 + \r], v[132 + \r], v116
        v_mul_f32_e32 v[72 + \r], v[72 + \r], v[132 + \r]
    .endr

    // Causal / SWA mask check (D11 row = 2*r + half)
    s_cmp_ge_u32 s24, s26
    s_cbranch_scc0 .Lcoop_mask
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s20, s19
    s_cbranch_scc1 .Lcoop_softmax

.Lcoop_mask:
    v_add_nc_u32_e32 v138, s24, v122         // t_blk + half (step +2 per r)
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

    // Cooperative transpose + per-dim V quantization -> LDS_VT_I8 + LDS_V_SCALE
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
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s46, s19
    s_cbranch_scc1 .Lcoop_loop

    s_barrier
.Lfb_from_coop:
    // Diagonal right-boundary tile(s) [s24 .. s20] via private 2 KiB LDS (strictly causal)
    s_mov_b32 s48, s20
    s_cmp_ge_u32 s20, s24
    s_cbranch_scc0 .Lepilogue
    s_branch .Lfb_setup

    // ========================================================================
    // BARRIER-FREE FALLBACK PATH (<=1% tail or multi-slot boundary WGs)
    // Each wave uses its own private 2 KiB LDS slice (wave_id * 2048).
    // ========================================================================
.Lfallback_path:
    s_lshr_b32 s24, s26, 4
    s_lshl_b32 s24, s24, 4
    s_mov_b32 s48, s20
.Lfb_setup:
    s_lshl_b32 s32, s17, 11                 // wave_id * 2048

    v_lshlrev_b32_e32 v117, 2, v122
    v_add_nc_u32_e32  v117, 1280, v117
    v_add_nc_u32_e32  v117, s32, v117       // wave_lds + 1280 + half*4

    v_lshlrev_b32_e32 v118, 2, v122
    v_add_nc_u32_e32  v118, 1024, v118
    v_add_nc_u32_e32  v118, s32, v118       // wave_lds + 1024 + half*4

    v_lshlrev_b32_e32 v3, 4, v1
    v_add_nc_u32_e32  v3, s32, v3           // wave_lds + m*16

.Lfb_loop:
    v_add_nc_u32_e32 v144, s24, v1          // t = t_blk + m
    v_cmp_le_u32_e32 vcc_lo, s26, v144
    s_mov_b32 s31, vcc_lo
    v_cmp_ge_u32_e32 vcc_lo, s20, v144
    s_and_b32 s28, vcc_lo, s31              // valid_kv_mask
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lfb_nowrap
    v_and_b32_e32 v144, s27, v144
.Lfb_nowrap:
    v_lshlrev_b32_e32 v144, 9, v144         // v144 = slot * 512 (replicated)

    // Pass 1: find amax_k[m] across all 128 dims (compact loop db=0..7)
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

    // Store scale_k[m] to wave_lds + 1280 + m*4 (half==0 only)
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

    // Pass 2: 2x4 compact loop quantizing K -> private LDS (wave_lds + 0..1023) -> 8x INT8 WMMA
    v_mov_b32_e32 v147, v144
    s_mov_b32 s33, 0
.Lfb_kpass:
    v_mov_b32_e32 v121, v3                  // wave_lds + m*16 (step +256 per ldb)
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

    // Fallback V: 2 passes x 4 dim blocks (1,024 B V_T_i8 + 256 B scale_v per pass; compact 1x loop)
    v_lshlrev_b32_e32 v147, 4, v122         // half * 16 (V offset per half-wave)
    v_add_nc_u32_e32  v147, v144, v147
    s_mov_b32 s41, 0
.Lfb_vpass:
    v_lshlrev_b32_e32 v121, 7, v122         // half * 128
    v_add_nc_u32_e32  v121, v121, v1        // + t
    v_add_nc_u32_e32  v121, s32, v121       // wave_lds + half*128 + t

    v_lshlrev_b32_e32 v140, 5, v122         // half * 32
    v_add_nc_u32_e32  v140, 1024, v140
    v_add_nc_u32_e32  v140, s32, v140       // wave_lds + 1024 + half*32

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
    s_cmp_ge_u32 s48, s24
    s_cbranch_scc1 .Lfb_loop
    s_cmp_eq_u32 s48, s20
    s_cbranch_scc0 .Lswa_left_done

    // ========================================================================
    // PARALLEL 8-WAVE EPILOGUE (Identical to k_gqa_wmma_pf.s)
    // ========================================================================
.Lepilogue:
    v_rcp_f32_e32 v136, v6
    v_mov_b32_e32 v137, v136

    s_lshl_b32 s28, s17, 11                 // wave_id * 2048
    v_and_b32_e32 v124, 31, v0
    v_lshlrev_b32_e32 v2, 2, v124
    v_lshrrev_b32_e32 v125, 4, v124         // half

    // D11 O store addr: wave_id*2048 + col*128 + half*4 (step +8 per r)
    v_lshlrev_b32_e32 v138, 7, v1
    v_lshlrev_b32_e32 v139, 2, v125
    v_add_nc_u32_e32  v138, v138, v139
    v_add_nc_u32_e32  v138, s28, v138

    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v136, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v137, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v136, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v137, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v136, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v137, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v136, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v137, v[\ob + 7]
    .endr

    s_mov_b32 s29, 128
    s_mov_b32 s30, 512
    s_mov_b32 s40, 0                        // ch = 0..3
.Lepi_ch_lp:
    s_cmp_eq_u32 s40, 0
    s_cbranch_scc0 .Lepi_chk1
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v138, v[8 + \r]      offset:(\r * 8)
        ds_store_b32 v138, v[16 + \r]     offset:(64 + \r * 8)
    .endr
    s_branch .Lepi_st_done
.Lepi_chk1:
    s_cmp_eq_u32 s40, 1
    s_cbranch_scc0 .Lepi_chk2
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v138, v[24 + \r]     offset:(\r * 8)
        ds_store_b32 v138, v[32 + \r]     offset:(64 + \r * 8)
    .endr
    s_branch .Lepi_st_done
.Lepi_chk2:
    s_cmp_eq_u32 s40, 2
    s_cbranch_scc0 .Lepi_chk3
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v138, v[40 + \r]     offset:(\r * 8)
        ds_store_b32 v138, v[48 + \r]     offset:(64 + \r * 8)
    .endr
    s_branch .Lepi_st_done
.Lepi_chk3:
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        ds_store_b32 v138, v[56 + \r]     offset:(\r * 8)
        ds_store_b32 v138, v[64 + \r]     offset:(64 + \r * 8)
    .endr
.Lepi_st_done:
    s_waitcnt lgkmcnt(0)

    v_add_nc_u32_e32 v7, s28, v2
    s_lshl_b32 s24, s40, 7                  // ch * 128
    s_add_u32  s24, s22, s24
    s_addc_u32 s25, s23, 0
    s_lshl_b32 s19, s18, 4
    s_mov_b32  s26, 0
    s_lshl_b32 s41, s40, 5                  // ch * 32
.Lch_lp:
    ds_load_b32     v134, v7
    global_load_b32 v135, v2, s[24:25]
    s_waitcnt vmcnt(0) lgkmcnt(0)

    s_lshl_b32 s27, s19, 7
    s_add_u32  s27, s27, s41
    v_and_b32_e32    v6, 31, v0
    v_add_nc_u32_e32 v6, s27, v6

    GATE_QUANT_EP v134, v135

    v_add_nc_u32_e32 v7, s29, v7
    s_add_u32  s24, s24, s30
    s_addc_u32 s25, s25, 0
    s_add_u32  s19, s19, 1
    s_add_u32  s26, s26, 1
    s_cmp_lt_u32 s26, 16
    s_cbranch_scc1 .Lch_lp

    s_add_u32 s40, s40, 1
    s_cmp_lt_u32 s40, 4
    s_cbranch_scc1 .Lepi_ch_lp

    s_endpgm
.size k_gqa_wmma_pf_i8, .-k_gqa_wmma_pf_i8

.rodata
.p2align 6
.amdhsa_kernel k_gqa_wmma_pf_i8
    .amdhsa_group_segment_fixed_size 16384
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 56
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_next_free_vgpr 152
    .amdhsa_next_free_sgpr 64
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
.end_amdhsa_kernel
