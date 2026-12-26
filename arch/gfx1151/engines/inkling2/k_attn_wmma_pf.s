// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/inkling2/k_attn_wmma_pf.s
// RDNA3.5 (gfx1151) Cooperative FP16-WMMA Flash-GQA prefill attention.
//
// Geometry: 24 Q heads / 8 KV heads (3:1 GQA), head_dim=128, F16 KV cache.
// 6 Wave32s per WG (block_x=192): 2 Q-blocks of 16 x 3 Q heads sharing one
// KV head (96 query vectors sharing one K[16,128] + transposed V_T[128,16]
// tile in 12,288 B LDS).
//
// Optimizations (mirrors gfx1201 k_attn_wmma_pf.asm):
//   - Q_tile=32 (block_x=192): 2x KV reuse, 128-thread balanced KV loader
//   - Split K-loop: zero-branch software-pipelined far-range loop (dist >= 1024:
//     no rel_bias, no causal/SWA mask, K[t+1]/V[t] overlapped with continuous
//     ping-pong QK & PV WMMAs) + 2-barrier pipelined near-range loop (dist < 1024)
//   - Transposed V_T[8, 16, 48B] in LDS (db*784 zero-conflict layout: in-register
//     v_perm_b32 transpose -> 16 zero-conflict ds_load_b128 instead of 128 u16)
//   - Bit-exact skip-rescale online softmax (skips O *= alpha when m_tile <= m_run)
//   - 5-cycle staggered VOPD interior rel_bias (exact 0+1+2+3 sum order)
//
// Kernarg (64B):
//   +0x00: u64 out_q8     (Q8_1[B, 96], stride 3840 B)
//   +0x08: u64 qrgkv_f32  (float[B, 8576], stride 34304 B)
//   +0x10: u64 rel_bias   (float[1024, 16], stride 64 B)
//   +0x18: u64 sinks_f32  (float[B, 24], stride 96 B)
//   +0x20: u64 k_cache    (F16[kv_cap, 8, 128], pos stride 2048 B)
//   +0x28: u64 v_cache    (F16[kv_cap, 8, 128], pos stride 2048 B)
//   +0x30: u32 B          (1..1024)
//   +0x34: u32 pos0       (sequence position of row 0)
//   +0x38: u32 is_swa     (1 = SWA-1024 ring-2048, 0 = Full causal)
//   +0x3C: u32 pad
//
// Launch: block_x=192, grid_x=ceil(B/32)*8*192, lds_bytes=12288
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_attn_wmma_pf
.p2align 8
.type k_attn_wmma_pf,@function

.macro PACK_RNE_F16 dst, f_lo, f_hi, vtmp
    v_cvt_f16_f32_e64 \dst, \f_lo
    v_cvt_f16_f32_e64 \vtmp, \f_hi
    v_pack_b32_f16    \dst, \dst, \vtmp
.endm

// QK^T 8-WMMA ping-pong: K from LDS 0..4095 -> v[144:159], Q in v[80:143] (see gfx1201 k_attn_wmma_pf.asm).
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

// Continuous ping-pong O += V_T @ P^T (8 WMMAs): 16 zero-conflict ds_load_b128 from LDS_V_T.
// Uses v[144:159] for ping-pong A operand; never touches v[168:175] (in-flight K[t+1]).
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

// Store K[16,128] from v[168:175] (Waves 0..3: pos0=2*(tid>>4), pos1=pos0+1) to 32B-swizzled LDS 0..4095.
.macro STORE_K_LDS_COOP
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lskip_k_\@
    v_lshrrev_b32_e32 v146, 4,  v0          // p = tid >> 4 (0..7)
    v_lshlrev_b32_e32 v146, 1,  v146        // pos0 = 2*p (even: 0,2,...,14)
    v_and_b32_e32     v147, 15, v0          // col_t (0..15)
    v_lshrrev_b32_e32 v148, 1,  v147        // col_t >> 1
    v_and_b32_e32     v149, 1,  v147
    v_lshlrev_b32_e32 v149, 4,  v149        // (col_t & 1) << 4
    v_and_b32_e32     v144, 3,  v146        // pos0 & 3 (even: 0 or 2)
    v_xor_b32_e32     v144, v148, v144
    v_lshlrev_b32_e32 v144, 5,  v144        // swiz32 << 5
    v_lshlrev_b32_e32 v145, 8,  v146        // pos0 * 256
    v_add_nc_u32_e32  v144, v145, v144
    v_add_nc_u32_e32  v144, v144, v149      // k_st0
    v_xor_b32_e32     v145, 32, v144        // pos1=pos0+1 flips bit 0 of (pos&3) -> ^32
    ds_store_b128     v144, v[168:171] offset:0
    ds_store_b128     v145, v[172:175] offset:256
.Lskip_k_\@:
.endm

// Transpose V[2p] (v[168:171]) & V[2p+1] (v[172:175]) in-register and store 8x b32 into LDS_V_T.
.macro STORE_VT_LDS_COOP
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lskip_v_\@
    v_and_b32_e32     v149, 15, v0          // col_t
    v_lshrrev_b32_e32 v148, 1,  v149        // db = col_t >> 1
    s_mov_b32         s19, 784
    v_mul_lo_u32      v148, v148, s19       // db * 784
    v_and_b32_e32     v149, 1,  v149        // col_t & 1
    s_mov_b32         s19, 384
    v_mul_lo_u32      v149, v149, s19       // (col_t & 1) * 384
    v_add_nc_u32_e32  v148, v148, v149
    v_lshrrev_b32_e32 v149, 4,  v0          // p = tid >> 4
    v_lshlrev_b32_e32 v149, 2,  v149        // p * 4
    v_add_nc_u32_e32  v148, v148, v149
    v_add_nc_u32_e32  v148, 4096, v148

    v_perm_b32 v144, v172, v168, s42
    v_perm_b32 v145, v172, v168, s43
    v_perm_b32 v146, v173, v169, s42
    v_perm_b32 v147, v173, v169, s43
    ds_store_b32 v148, v144 offset:(0 * 48)
    ds_store_b32 v148, v145 offset:(1 * 48)
    ds_store_b32 v148, v146 offset:(2 * 48)
    ds_store_b32 v148, v147 offset:(3 * 48)

    v_perm_b32 v144, v174, v170, s42
    v_perm_b32 v145, v174, v170, s43
    v_perm_b32 v146, v175, v171, s42
    v_perm_b32 v147, v175, v171, s43
    ds_store_b32 v148, v144 offset:(4 * 48)
    ds_store_b32 v148, v145 offset:(5 * 48)
    ds_store_b32 v148, v146 offset:(6 * 48)
    ds_store_b32 v148, v147 offset:(7 * 48)
.Lskip_v_\@:
.endm

// Bit-exact online softmax + skip-rescale O *= alpha + replicated FP16x2 P pack.
// Uses v[144:159] only; preserves v[168:175] (in-flight K[t+1]).
.macro ONLINE_SOFTMAX_SKIP
    v_max_f32_e32 v144, v72, v73
    v_max_f32_e32 v145, v74, v75
    v_max_f32_e32 v146, v76, v77
    v_max_f32_e32 v147, v78, v79
    v_max_f32_e32 v144, v144, v145
    v_max_f32_e32 v146, v146, v147
    v_max_f32_e32 v144, v144, v146
    ds_bpermute_b32 v145, v4, v144
    s_waitcnt lgkmcnt(0)
    v_max_f32_e32 v144, v144, v145          // v144 = m_tile

    // Skip-rescale check: if m_tile <= m_run across all 32 lanes, skip alpha & O *= alpha
    v_cmp_gt_f32_e32 vcc_lo, v144, v5
    s_cbranch_vccz .Lsm_no_resc_\@

    v_max_f32_e32 v157, v5, v144            // m_new
    v_sub_f32_e32 v156, v5, v157            // m_run - m_new
    v_mul_f32_e32 v156, s50, v156           // * log2(e)
    v_exp_f32_e32 v156, v156                // v156 = alpha (even)
    v_mov_b32_e32 v5,   v157                // m_run = m_new
    v_mul_f32_e32 v6,   v6, v156            // l_run *= alpha
    v_mov_b32_e32 v157, v156                // v157 = alpha (odd)
    .irp ob, 8, 16, 24, 32, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v156, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v157, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v156, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v157, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v156, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v157, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v156, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v157, v[\ob + 7]
    .endr

.Lsm_no_resc_\@:
    v_mov_b32_e32 v156, v5                  // even
    v_dual_sub_f32 v72, v72, v156 :: v_dual_sub_f32 v73, v73, v5
    v_dual_sub_f32 v74, v74, v156 :: v_dual_sub_f32 v75, v75, v5
    v_dual_sub_f32 v76, v76, v156 :: v_dual_sub_f32 v77, v77, v5
    v_dual_sub_f32 v78, v78, v156 :: v_dual_sub_f32 v79, v79, v5
    v_mov_b32_e32 v156, s50                 // log2(e) even
    v_mov_b32_e32 v157, s50                 // log2(e) odd
    v_dual_mul_f32 v72, v156, v72 :: v_dual_mul_f32 v73, v157, v73
    v_dual_mul_f32 v74, v156, v74 :: v_dual_mul_f32 v75, v157, v75
    v_dual_mul_f32 v76, v156, v76 :: v_dual_mul_f32 v77, v157, v77
    v_dual_mul_f32 v78, v156, v78 :: v_dual_mul_f32 v79, v157, v79
    .irp sreg, v72, v73, v74, v75, v76, v77, v78, v79
        v_exp_f32_e32 \sreg, \sreg
    .endr

    v_add_f32_e32 v144, v72, v73
    v_add_f32_e32 v145, v74, v75
    v_add_f32_e32 v146, v76, v77
    v_add_f32_e32 v147, v78, v79
    v_add_f32_e32 v144, v144, v145
    v_add_f32_e32 v146, v146, v147
    v_add_f32_e32 v144, v144, v146
    ds_bpermute_b32 v145, v4, v144
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v144, v144, v145
    v_add_f32_e32 v6,   v6,   v144

    // Pack even/odd P into 8 replicated FP16x2 VGPRs v[72:79] via v_pack_b32_f16
    .irp sreg, v72, v73, v74, v75, v76, v77, v78, v79
        v_cvt_f16_f32_e32 \sreg, \sreg
    .endr
    ds_bpermute_b32 v144, v4, v72
    ds_bpermute_b32 v145, v4, v73
    ds_bpermute_b32 v146, v4, v74
    ds_bpermute_b32 v147, v4, v75
    ds_bpermute_b32 v148, v4, v76
    ds_bpermute_b32 v149, v4, v77
    ds_bpermute_b32 v150, v4, v78
    ds_bpermute_b32 v151, v4, v79
    s_waitcnt lgkmcnt(0)
    v_and_b32_e32    v154, 16, v0
    v_cmp_eq_u32_e32 vcc_lo, 0, v154
    .irp pi, 0, 1, 2, 3, 4, 5, 6, 7
        v_cndmask_b32_e32 v152, v[144 + \pi], v[72 + \pi], vcc_lo
        v_cndmask_b32_e32 v153, v[72 + \pi], v[144 + \pi], vcc_lo
        v_pack_b32_f16    v[72 + \pi], v152, v153
    .endr
.endm

// Interior (all 0 <= d_r < 1024) rel_bias chunk c (0..3); see gfx1201 k_attn_wmma_pf.asm.
// Caller masked EXEC by s28; v166 = col * 34304, v167 = d0 * 64, s48 = -128 (step -2 rows).
// Staggered VOPD preserves 0+1+2+3 sum order (bit-exact parity) in 5 cycles/pair.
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

// Cooperative K or V global load for near-range tile s24 (handles partial tail).
.macro NEAR_ISSUE_KV_COOP ptr_lo, ptr_hi
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s27, s19
    s_cbranch_scc0 .Lnpart_\@
    global_load_b128 v[168:171], v1, s[\ptr_lo:\ptr_hi] offset:0
    global_load_b128 v[172:175], v1, s[\ptr_lo:\ptr_hi] offset:2048
    s_branch .Lndone_\@
.Lnpart_\@:
    .irp zr, 168,169,170,171,172,173,174,175
        v_mov_b32_e32 v\zr, 0
    .endr
    v_lshrrev_b32_e32 v144, 4, v0
    v_lshlrev_b32_e32 v144, 1, v144
    v_add_nc_u32_e32  v144, s24, v144
    v_cmp_ge_u32_e32  vcc_lo, s27, v144
    s_and_saveexec_b32 s31, vcc_lo
    global_load_b128 v[168:171], v1, s[\ptr_lo:\ptr_hi] offset:0
    s_mov_b32 exec_lo, s31
    v_add_nc_u32_e32  v144, 1, v144
    v_cmp_ge_u32_e32  vcc_lo, s27, v144
    s_and_saveexec_b32 s31, vcc_lo
    global_load_b128 v[172:175], v1, s[\ptr_lo:\ptr_hi] offset:2048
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
    v_cmp_eq_f32_e32 vcc_lo, v83, v83
    v_cndmask_b32_e32 v83, 0, v83, vcc_lo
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

k_attn_wmma_pf:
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

    // WG-wide q_pos range: s26 = pos0 + q0_wg, s27 = s26 + wg_n_q - 1
    s_add_u32 s26, s17, s2
    s_add_u32 s27, s26, s44
    s_sub_u32 s27, s27, 1

    // Per-wave q0_w = q0_wg + q_sub*16 -> s2; sub_n_q -> s23; q_pos_min_w -> s49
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

    // Reuse v1 as cooperative global KV load offset for Waves 0..3: (2*p)*2048 + col_t*16
    v_lshrrev_b32_e32 v144, 4,  v0          // p = tid >> 4
    v_and_b32_e32     v145, 15, v0          // col_t
    v_lshlrev_b32_e32 v1,   12, v144        // p * 4096
    v_lshlrev_b32_e32 v145, 4,  v145        // col_t * 16
    v_add_nc_u32_e32  v1,   v1, v145        // v1 = g_off (pos1 is offset:2048)

    // Zero O[0..63] = v[8:71]
    .irp r, 8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71
        v_mov_b32_e32 v\r, 0
    .endr

    s_mov_b32 s42, 0x05040100               // v_perm_b32 lo
    s_mov_b32 s43, 0x07060302               // v_perm_b32 hi
    s_mov_b32 s46, 1024
    s_mov_b32 s47, 2047
    s_mov_b32 s48, 0xFFFFFF80               // -128 (step -2 rows * 64 B/row for interleaved rel_bias)
    s_mov_b32 s50, 0x3FB8AA3B               // log2(e)
    s_mov_b32 s29, 0xF1000000               // -2^99

    // k_base (s24) = is_swa && q_pos_min_wg >= 1024 ? ((q_pos_min_wg - 1023) & ~15) : 0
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
    // Phase 1: far-range KV loop (dist >= 1024; see gfx1201 k_attn_wmma_pf.asm)
    // =========================================================================
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc0 .Lnear_enter
    s_cmp_ge_u32 s26, 1039
    s_cbranch_scc0 .Lnear_enter

    s_sub_u32  s25, s26, 1023
    s_lshr_b32 s25, s25, 4
    s_lshl_b32 s25, s25, 4                  // s25 = far_end (>= 16)

    s_mov_b32 s32, s12
    s_mov_b32 s33, s13
    s_mov_b32 s34, s14
    s_mov_b32 s35, s15
    s_mov_b32 s30, 32768                    // 16 * 2048 B/tile

    // Prologue: load K[0] -> LDS_K, prefetch V[0] -> v[168:175], barrier
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lfar_pro_bar
    global_load_b128 v[168:171], v1, s[32:33] offset:0
    global_load_b128 v[172:175], v1, s[32:33] offset:2048
    s_waitcnt vmcnt(0)
    STORE_K_LDS_COOP
    global_load_b128 v[168:171], v1, s[34:35] offset:0
    global_load_b128 v[172:175], v1, s[34:35] offset:2048
    s_waitcnt lgkmcnt(0)
.Lfar_pro_bar:
    s_barrier
    s_add_u32  s32, s32, s30
    s_addc_u32 s33, s33, 0
    s_add_u32  s34, s34, s30
    s_addc_u32 s35, s35, 0

.Lfar_loop:
    // 1. S = K[t] @ Q^T (overlapped with V[t] global load)
    WMMA_QK_PIPELINED

    // 2. Wait V[t], transpose & store V_T -> LDS_V_T, prefetch K[t+1]
    s_add_u32 s24, s24, 16
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lfar_sm
    s_waitcnt vmcnt(0)
    STORE_VT_LDS_COOP
    s_cmp_lt_u32 s24, s25
    s_cbranch_scc0 .Lfar_sm
    global_load_b128 v[168:171], v1, s[32:33] offset:0
    global_load_b128 v[172:175], v1, s[32:33] offset:2048
    s_add_u32  s32, s32, s30
    s_addc_u32 s33, s33, 0

.Lfar_sm:
    // 3. Skip-rescale online softmax (uses v[144:159] only; v[168:175] untouched)
    ONLINE_SOFTMAX_SKIP

    // 4. Barrier, then O += V_T[t] @ P^T (overlapped with K[t+1] global load)
    s_waitcnt lgkmcnt(0)
    s_barrier
    WMMA_PV_PIPELINED

    // 5. Next far tile: commit K[t+1] -> LDS_K, issue V[t+1], barrier, loop
    s_cmp_lt_u32 s24, s25
    s_cbranch_scc0 .Lnear_enter

    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lfar_bar2
    s_waitcnt vmcnt(0)
    STORE_K_LDS_COOP
    global_load_b128 v[168:171], v1, s[34:35] offset:0
    global_load_b128 v[172:175], v1, s[34:35] offset:2048
    s_add_u32  s34, s34, s30
    s_addc_u32 s35, s35, 0
    s_waitcnt lgkmcnt(0)
.Lfar_bar2:
    s_barrier
    s_branch .Lfar_loop

    // =========================================================================
    // Phase 2: near-range & boundary KV loop (see gfx1201 k_attn_wmma_pf.asm)
    // =========================================================================
.Lnear_enter:
    s_cmp_ge_u32 s27, s24
    s_cbranch_scc0 .Lepilogue

    // Near prologue: load K[k_base] -> LDS_K, prefetch V[k_base] -> v[168:175], barrier
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lnear_pro_bar
    s_mov_b32 s19, s24
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lnp_slot_ok
    s_and_b32 s19, s19, s47
.Lnp_slot_ok:
    s_lshl_b32 s32, s19, 11
    s_lshr_b32 s33, s19, 21
    s_add_u32  s34, s14, s32
    s_addc_u32 s35, s15, s33
    s_add_u32  s32, s12, s32
    s_addc_u32 s33, s13, s33
    NEAR_ISSUE_KV_COOP 32, 33
    s_waitcnt vmcnt(0)
    STORE_K_LDS_COOP
    NEAR_ISSUE_KV_COOP 34, 35
    s_waitcnt lgkmcnt(0)
.Lnear_pro_bar:
    s_barrier

.Lnear_loop:
    // 1. S = K[t] @ Q^T (overlapped with V[t] global load)
    WMMA_QK_PIPELINED

    // 2. Store V_T[t] -> LDS_V_T (Waves 0..3)
    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lnrel_chk
    s_waitcnt vmcnt(0)
    STORE_VT_LDS_COOP

.Lnrel_chk:
    // 4. Relative bias (per-wave check using s49 = q_pos_min_w)
    s_add_u32 s19, s24, 1039
    s_cmp_lt_u32 s49, s19
    s_cbranch_scc0 .Lnrel_done
    s_cmp_eq_u32 s28, 0
    s_cbranch_scc1 .Lnrel_done

    v_and_b32_e32     v144, 15, v0          // col
    s_mov_b32         s19, 34304
    v_mul_lo_u32      v166, v144, s19       // col * 34304
    v_add_nc_u32_e32  v167, s49, v144       // q_pos = q_pos_min_w + col
    v_and_b32_e32     v152, 16, v0
    v_lshrrev_b32_e32 v152, 4,  v152        // half (0 or 1)
    v_add_nc_u32_e32  v152, s24, v152       // k_base + half
    v_sub_nc_u32_e32  v167, v167, v152      // d0 = q_pos - (k_base + half)

    // Fast interior rel_bias check
    s_add_u32 s19, s24, 15
    s_cmp_ge_u32 s49, s19
    s_cbranch_scc0 .Lnrel_guard
    s_add_u32 s19, s49, s23
    s_sub_u32 s19, s19, 1
    s_sub_u32 s19, s19, s24
    s_cmp_lt_u32 s19, s46
    s_cbranch_scc0 .Lnrel_guard

    v_lshlrev_b32_e32 v167, 6, v167         // d0 * 64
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

    // 5. Causal / SWA-1024 masking (per-wave fast skip for interior tiles)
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
    v_and_b32_e32     v159, 15, v0          // col
    v_add_nc_u32_e32  v159, s49, v159       // q_pos = q_pos_min_w + col
    v_and_b32_e32     v158, 16, v0
    v_lshrrev_b32_e32 v158, 4,  v158        // half (0 or 1)
    v_add_nc_u32_e32  v158, s24, v158       // k_pos = k_base + half
    v_mov_b32_e32     v157, s29             // -2^99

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
    // 5. Skip-rescale online softmax + prefetch K[t+1] (Waves 0..3) + barrier + O += V_T @ P^T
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
    s_lshl_b32 s32, s19, 11
    s_lshr_b32 s33, s19, 21
    s_add_u32  s34, s14, s32
    s_addc_u32 s35, s15, s33
    s_add_u32  s32, s12, s32
    s_addc_u32 s33, s13, s33
    NEAR_ISSUE_KV_COOP 32, 33
.Lnear_bar1:
    s_waitcnt lgkmcnt(0)
    s_barrier
    WMMA_PV_PIPELINED

    // 6. Next near tile: commit K[t+1] -> LDS_K, issue V[t+1], barrier, loop
    s_cmp_ge_u32 s27, s24
    s_cbranch_scc0 .Lepilogue

    s_cmp_lt_u32 s21, 4
    s_cbranch_scc0 .Lnear_bar2
    s_waitcnt vmcnt(0)
    STORE_K_LDS_COOP
    NEAR_ISSUE_KV_COOP 34, 35
    s_waitcnt lgkmcnt(0)
.Lnear_bar2:
    s_barrier
    s_branch .Lnear_loop

    // =========================================================================
    // Epilogue: normalize O / l, apply sigmoid(Gate), quantize to Q8_1
    // Each of the 6 waves uses its private 2,048 B LDS slice (12,288 B total).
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

    s_lshl_b32 s28, s21, 11                 // s28 = wave_id * 2048
    v_and_b32_e32     v144, 31, v0          // lane
    v_and_b32_e32     v1,   15, v144        // restore v1 = col
    v_lshlrev_b32_e32 v2,   2,  v144        // v2 = lane * 4
    v_lshrrev_b32_e32 v145, 4,  v144        // half

    // v158 = wave_id*2048 + col*128 + half*4 (interleaved d_local = half + 2*r)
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
.Lk_attn_wmma_pf_end:
.size k_attn_wmma_pf, .Lk_attn_wmma_pf_end-k_attn_wmma_pf

.rodata
.p2align 6
.amdhsa_kernel k_attn_wmma_pf
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 64
    .amdhsa_group_segment_fixed_size 12288
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 176
    .amdhsa_next_free_sgpr 56
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
