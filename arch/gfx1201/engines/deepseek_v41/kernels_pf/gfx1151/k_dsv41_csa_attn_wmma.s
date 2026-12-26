// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ============================================================================
// gfx1151/k_dsv41_csa_attn_wmma.s - Native RDNA3.5 (gfx1151) BF16 WMMA FlashMLA
// Kernel for DeepSeek-V4.1-Flash Sparse CSA Attention (64 Q / 1 KV, D=512)
//
// V3 Shape-Optimized 32-Head/WG Software-Pipelined BF16 WMMA Design:
//   - Exact ABI & numerical sibling of k_dsv41_csa_attn_wmma.asm (gfx1201)!
//   - 1 WG (256 threads = 8 Wave32s) = 1 token x 32 query heads (hg = 0..1:
//     sub-group A = heads h0..h0+15, sub-group B = heads h0+16..h0+31).
//   - Software-pipelined KV prefetch: next tile's topk_idx + 4x coalesced 512B
//     global_load_b128 into v[166:181] runs 100% overlapped with Softmax A&B +
//     Barrier 3 + VOPD O-rescale + all 8 PV WMMAs (0 extra VGPRs, 0 extra LDS!).
//   - Q_bf16[32, 64] (64 VGPRs, replicated RDNA3.5) and O_f32[32, 64] (64 VGPRs)
//     stay 100% resident in VGPRs (200 VGPRs, 33.5 KiB LDS -> 3 WGs/WGP!).
//   - Pipelined epilogue: exact per-head sink merge, Wave-7-only inverse tail-64
//     RoPE, batched 4-deep ds_load_b64 + global_store_b64.
//
// Launch: block_x = 256, grid_x = (n_tok * 2) * 256, lds_bytes = 34304
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_dsv41_csa_attn_wmma
.p2align 8
.type k_dsv41_csa_attn_wmma,@function

.macro CSA_ADD_PTR_SHL sdst_lo, sdst_hi, sbase_lo, sbase_hi, sidx, sh, rsh
    s_lshl_b32           s50, \sidx, \sh
    s_lshr_b32           s51, \sidx, \rsh
    s_add_u32            \sdst_lo, \sbase_lo, s50
    s_addc_u32           \sdst_hi, \sbase_hi, s51
.endm

.macro CSA_PACK_RNE_BF16 vdst, vlo, vhi, vt0, vt1
    v_bfe_u32            \vt0, \vlo, 16, 1
    v_bfe_u32            \vt1, \vhi, 16, 1
    v_add_nc_u32_e32     \vlo, s59, \vlo
    v_add_nc_u32_e32     \vhi, s59, \vhi
    v_add_nc_u32_e32     \vlo, \vt0, \vlo
    v_add_nc_u32_e32     \vhi, \vt1, \vhi
    v_perm_b32           \vdst, \vhi, \vlo, v148
.endm

.macro CSA_SINCOS_F32 vcos, vsin, vang, vt0, vt1
    v_mul_f32_e32        \vt0, 0.15915494, \vang
    v_rndne_f32_e32      \vt0, \vt0
    v_fma_f32            \vt1, \vt0, 0xC0C90000, \vang
    v_fma_f32            \vt1, \vt0, 0xBAFDA000, \vt1
    v_fma_f32            \vt1, \vt0, 0xB4A22169, \vt1
    v_mul_f32_e32        \vt1, 0.15915494, \vt1
    v_cos_f32_e32        \vcos, \vt1
    v_sin_f32_e32        \vsin, \vt1
.endm

.macro CSA_WMMA_PV_PAIR_AB db0, db1, oa0_lo, oa0_hi, ob0_lo, ob0_hi, oa1_lo, oa1_hi, ob1_lo, ob1_hi
    ds_load_u16          v182, v142 offset:(0  * 128 + (\db0 ^ 0) * 32)
    ds_load_u16          v183, v142 offset:(2  * 128 + (\db0 ^ 2) * 32)
    ds_load_u16          v184, v142 offset:(4  * 128 + (\db0 ^ 0) * 32)
    ds_load_u16          v185, v142 offset:(6  * 128 + (\db0 ^ 2) * 32)
    ds_load_u16          v186, v142 offset:(8  * 128 + (\db0 ^ 0) * 32)
    ds_load_u16          v187, v142 offset:(10 * 128 + (\db0 ^ 2) * 32)
    ds_load_u16          v188, v142 offset:(12 * 128 + (\db0 ^ 0) * 32)
    ds_load_u16          v189, v142 offset:(14 * 128 + (\db0 ^ 2) * 32)
    ds_load_u16          v190, v142 offset:(0  * 128 + (\db1 ^ 0) * 32)
    ds_load_u16          v191, v142 offset:(2  * 128 + (\db1 ^ 2) * 32)
    ds_load_u16          v192, v142 offset:(4  * 128 + (\db1 ^ 0) * 32)
    ds_load_u16          v193, v142 offset:(6  * 128 + (\db1 ^ 2) * 32)
    ds_load_u16          v194, v142 offset:(8  * 128 + (\db1 ^ 0) * 32)
    ds_load_u16          v195, v142 offset:(10 * 128 + (\db1 ^ 2) * 32)
    ds_load_u16          v196, v142 offset:(12 * 128 + (\db1 ^ 0) * 32)
    ds_load_u16          v197, v142 offset:(14 * 128 + (\db1 ^ 2) * 32)
    s_waitcnt            lgkmcnt(8)
    ds_load_u16_d16_hi   v182, v142 offset:(1  * 128 + (\db0 ^ 1) * 32)
    ds_load_u16_d16_hi   v183, v142 offset:(3  * 128 + (\db0 ^ 3) * 32)
    ds_load_u16_d16_hi   v184, v142 offset:(5  * 128 + (\db0 ^ 1) * 32)
    ds_load_u16_d16_hi   v185, v142 offset:(7  * 128 + (\db0 ^ 3) * 32)
    ds_load_u16_d16_hi   v186, v142 offset:(9  * 128 + (\db0 ^ 1) * 32)
    ds_load_u16_d16_hi   v187, v142 offset:(11 * 128 + (\db0 ^ 3) * 32)
    ds_load_u16_d16_hi   v188, v142 offset:(13 * 128 + (\db0 ^ 1) * 32)
    ds_load_u16_d16_hi   v189, v142 offset:(15 * 128 + (\db0 ^ 3) * 32)
    s_waitcnt            lgkmcnt(8)
    ds_load_u16_d16_hi   v190, v142 offset:(1  * 128 + (\db1 ^ 1) * 32)
    ds_load_u16_d16_hi   v191, v142 offset:(3  * 128 + (\db1 ^ 3) * 32)
    ds_load_u16_d16_hi   v192, v142 offset:(5  * 128 + (\db1 ^ 1) * 32)
    ds_load_u16_d16_hi   v193, v142 offset:(7  * 128 + (\db1 ^ 3) * 32)
    ds_load_u16_d16_hi   v194, v142 offset:(9  * 128 + (\db1 ^ 1) * 32)
    ds_load_u16_d16_hi   v195, v142 offset:(11 * 128 + (\db1 ^ 3) * 32)
    ds_load_u16_d16_hi   v196, v142 offset:(13 * 128 + (\db1 ^ 1) * 32)
    ds_load_u16_d16_hi   v197, v142 offset:(15 * 128 + (\db1 ^ 3) * 32)
    s_waitcnt            lgkmcnt(8)
    v_wmma_f32_16x16x16_bf16 v[\oa0_lo:\oa0_hi], v[182:189], v[150:157], v[\oa0_lo:\oa0_hi]
    v_wmma_f32_16x16x16_bf16 v[\ob0_lo:\ob0_hi], v[182:189], v[158:165], v[\ob0_lo:\ob0_hi]
    s_waitcnt            lgkmcnt(0)
    v_wmma_f32_16x16x16_bf16 v[\oa1_lo:\oa1_hi], v[190:197], v[150:157], v[\oa1_lo:\oa1_hi]
    v_wmma_f32_16x16x16_bf16 v[\ob1_lo:\ob1_hi], v[190:197], v[158:165], v[\ob1_lo:\ob1_hi]
.endm

.macro CSA_SOFTMAX_GRP s_off, p_off, corr_off, vmx, vden
    ds_load_b32          v182, v144 offset:(\s_off + 0)
    ds_load_b32          v183, v144 offset:(\s_off + 1024)
    ds_load_b32          v184, v144 offset:(\s_off + 2048)
    ds_load_b32          v185, v144 offset:(\s_off + 3072)
    ds_load_b32          v186, v144 offset:(\s_off + 4096)
    ds_load_b32          v187, v144 offset:(\s_off + 5120)
    ds_load_b32          v188, v144 offset:(\s_off + 6144)
    ds_load_b32          v189, v144 offset:(\s_off + 7168)
    s_waitcnt            lgkmcnt(0)
    v_add_f32_e32        v182, v182, v183
    v_add_f32_e32        v184, v184, v185
    v_add_f32_e32        v186, v186, v187
    v_add_f32_e32        v188, v188, v189
    v_add_f32_e32        v182, v182, v184
    v_add_f32_e32        v186, v186, v188
    v_add_f32_e32        v182, v182, v186

    v_mul_f32_e32        v182, s27, v182
    v_and_b32_e32        v198, s42, v3
    v_cmp_ne_u32_e32     vcc_lo, 0, v198
    v_cndmask_b32_e32    v182, v149, v182, vcc_lo

    v_mov_b32_e32        v183, v182
    v_max_f32_dpp        v183, v183, v183 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp        v183, v183, v183 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp        v183, v183, v183 row_xmask:4         row_mask:0xf bank_mask:0xf
    v_max_f32_dpp        v183, v183, v183 row_xmask:8         row_mask:0xf bank_mask:0xf

    v_max_f32_e32        v184, \vmx, v183
    v_sub_f32_e32        v185, \vmx, v184
    v_mul_f32_e32        v185, s56, v185
    v_exp_f32_e32        v185, v185
    v_cmp_lt_f32_e32     vcc_lo, 0, \vden
    v_cndmask_b32_e32    v185, 0, v185, vcc_lo

    v_sub_f32_e32        v186, v182, v184
    v_mul_f32_e32        v186, s56, v186
    v_exp_f32_e32        v186, v186
    v_cmp_ne_u32_e32     vcc_lo, 0, v198
    v_cndmask_b32_e32    v186, 0, v186, vcc_lo

    v_mov_b32_e32        v187, v186
    v_add_f32_dpp        v187, v187, v187 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp        v187, v187, v187 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp        v187, v187, v187 row_xmask:4         row_mask:0xf bank_mask:0xf
    v_add_f32_dpp        v187, v187, v187 row_xmask:8         row_mask:0xf bank_mask:0xf

    v_mul_f32_e32        \vden, \vden, v185
    v_add_f32_e32        \vden, \vden, v187
    v_mov_b32_e32        \vmx, v184

    v_bfe_u32            v188, v186, 16, 1
    v_add_nc_u32_e32     v186, s59, v186
    v_add_nc_u32_e32     v186, v188, v186
    v_mov_b32_dpp        v187, v186 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_perm_b32           v186, v187, v186, v148

    v_and_b32_e32        v188, 1, v0
    v_cmp_eq_u32_e32     vcc_lo, 0, v188
    s_and_saveexec_b32   s52, vcc_lo
    ds_store_b32         v145, v186 offset:(\p_off)
    s_mov_b32            exec_lo, s52

    v_cmp_eq_u32_e32     vcc_lo, 0, v1
    s_and_saveexec_b32   s52, vcc_lo
    s_lshl_b32           s53, s28, 3
    v_lshlrev_b32_e32    v188, 2, v2
    v_add_nc_u32_e32     v188, s53, v188
    ds_store_b32         v188, v185 offset:(\corr_off)
    s_mov_b32            exec_lo, s52
.endm

.macro CSA_RESOLVE_KEY sval, sptr_lo, sptr_hi, koff
    s_mov_b32            \sval, 0
    s_add_u32            s52, s41, \koff
    s_cmp_lt_u32         s52, s37
    s_cbranch_scc0       .Lrk_done_\@

    s_cmp_lt_u32         s52, s35
    s_cbranch_scc0       .Lrk_comp_\@

    s_add_u32            s52, s34, s52
    s_cmp_eq_u32         s40, 0
    s_cbranch_scc0       .Lrk_pow2_\@
.Lrk_mod_\@:
    s_cmp_lt_u32         s52, s21
    s_cbranch_scc1       .Lrk_wptr_\@
    s_sub_u32            s52, s52, s21
    s_branch             .Lrk_mod_\@
.Lrk_pow2_\@:
    s_and_b32            s52, s52, s40
.Lrk_wptr_\@:
    CSA_ADD_PTR_SHL      \sptr_lo, \sptr_hi, s8, s9, s52, 10, 22
    s_mov_b32            \sval, 1
    s_branch             .Lrk_done_\@

.Lrk_comp_\@:
    s_sub_u32            s52, s52, s35
    s_lshl_b32           s52, s52, 2
    s_add_u32            s50, s38, s52
    s_addc_u32           s51, s39, 0
    s_load_b32           s52, s[50:51], 0x0
    s_waitcnt            lgkmcnt(0)
    s_cmp_lt_i32         s52, 0
    s_cbranch_scc1       .Lrk_done_\@
    s_cmp_ge_u32         s52, s22
    s_cbranch_scc1       .Lrk_done_\@
    CSA_ADD_PTR_SHL      \sptr_lo, \sptr_hi, s10, s11, s52, 10, 22
    s_mov_b32            \sval, 1
.Lrk_done_\@:
.endm

// Non-blocking KV prefetch for tile at s41 -> v[166:181], s43/s44
.macro CSA_PREFETCH_KV tag
    s_lshl_b32           s54, s28, 1
    s_add_u32            s52, s41, s54
    s_cmp_ge_u32         s52, s35
    s_cbranch_scc0       .Lrk_slow_\tag
    s_add_u32            s53, s52, 1
    s_cmp_lt_u32         s53, s37
    s_cbranch_scc0       .Lrk_slow_\tag

    s_sub_u32            s52, s52, s35
    s_lshl_b32           s52, s52, 2
    s_add_u32            s50, s38, s52
    s_addc_u32           s51, s39, 0
    s_load_b32           s52, s[50:51], 0x0
    s_load_b32           s53, s[50:51], 0x4
    s_mov_b32            s43, 0
    s_mov_b32            s44, 0
    s_waitcnt            lgkmcnt(0)

    s_cmp_lt_i32         s52, 0
    s_cbranch_scc1       .Lrk_fc1_\tag
    s_cmp_ge_u32         s52, s22
    s_cbranch_scc1       .Lrk_fc1_\tag
    CSA_ADD_PTR_SHL      s46, s47, s10, s11, s52, 10, 22
    s_mov_b32            s43, 1
.Lrk_fc1_\tag:
    s_cmp_lt_i32         s53, 0
    s_cbranch_scc1       .Lkv_iss_\tag
    s_cmp_ge_u32         s53, s22
    s_cbranch_scc1       .Lkv_iss_\tag
    CSA_ADD_PTR_SHL      s48, s49, s10, s11, s53, 10, 22
    s_mov_b32            s44, 1
    s_branch             .Lkv_iss_\tag

.Lrk_slow_\tag:
    CSA_RESOLVE_KEY      s43, s46, s47, s54
    s_add_u32            s54, s54, 1
    CSA_RESOLVE_KEY      s44, s48, s49, s54

.Lkv_iss_\tag:
    s_cmp_eq_u32         s43, 0
    s_cbranch_scc1       .Lk0_z_\tag
    global_load_b128     v[166:169], v147, s[46:47] offset:0
    global_load_b128     v[170:173], v147, s[46:47] offset:512
    s_branch             .Lk1_i_\tag
.Lk0_z_\tag:
    .irp reg, v166, v167, v168, v169, v170, v171, v172, v173
        v_mov_b32_e32    \reg, 0
    .endr

.Lk1_i_\tag:
    s_cmp_eq_u32         s44, 0
    s_cbranch_scc1       .Lk1_z_\tag
    global_load_b128     v[174:177], v147, s[48:49] offset:0
    global_load_b128     v[178:181], v147, s[48:49] offset:512
    s_branch             .Lpf_done_\tag
.Lk1_z_\tag:
    .irp reg, v174, v175, v176, v177, v178, v179, v180, v181
        v_mov_b32_e32    \reg, 0
    .endr
.Lpf_done_\tag:
.endm

k_dsv41_csa_attn_wmma:
    // =========================================================================
    // 1. Prologue & Kernarg Unpack
    // =========================================================================
    s_load_b256          s[4:11],  s[0:1], 0x0
    s_load_b128          s[12:15], s[0:1], 0x20
    s_load_b64           s[16:17], s[0:1], 0x30
    s_load_b64           s[62:63], s[0:1], 0x38
    s_load_b128          s[40:43], s[0:1], 0x50
    s_load_b128          s[44:47], s[0:1], 0x60
    s_load_b32           s22,      s[0:1], 0x70
    s_load_b32           s60,      s[0:1], 0x74

    v_lshrrev_b32_e32    v198, 5, v0
    v_readfirstlane_b32  s28, v198
    v_and_b32_e32        v0, 31, v0
    v_and_b32_e32        v1, 15, v0
    v_lshrrev_b32_e32    v2, 4,  v0
    v_mov_b32_e32        v198, 1
    v_lshlrev_b32_e32    v3, v1, v198

    s_waitcnt            lgkmcnt(0)

    s_mov_b32            s19, s40
    s_mov_b32            s18, s41
    s_and_b32            s20, s42, 0xFFFF
    s_lshr_b32           s21, s42, 16
    s_and_b32            s23, s44, 0xFFFF
    s_lshr_b32           s24, s44, 16
    s_lshr_b32           s25, s45, 1
    s_and_b32            s26, s45, 1
    s_mov_b32            s27, s46

    s_mov_b32            s61, 0
    s_mov_b32            s51, s2
    s_cmp_eq_u32         s60, 0
    s_cbranch_scc1       .Ltg_nosk
    s_mov_b32            s50, 1
    s_lshl_b32           s50, s50, s60
    s_sub_u32            s50, s50, 1
    s_and_b32            s61, s2, s50
    s_lshr_b32           s51, s2, s60
.Ltg_nosk:
    s_lshr_b32           s29, s51, 1
    s_cmp_lt_u32         s29, s19
    s_cbranch_scc0       .Lexit
    s_and_b32            s30, s51, 1
    s_add_u32            s31, s18, s29

    s_mov_b32            s56, 0x3FB8AA3B
    s_mov_b32            s57, 0xFF800000
    s_mov_b32            s58, 0x07060302
    s_mov_b32            s59, 0x7FFF
    v_mov_b32_e32        v148, s58
    v_mov_b32_e32        v149, s57

    // =========================================================================
    // 2. Load Q_A[16, 64] -> v[72:103] and Q_B[16, 64] -> v[104:135] (RNE BF16!)
    // =========================================================================
    s_lshl_b32           s52, s29, 6
    s_lshl_b32           s53, s30, 5
    s_or_b32             s52, s52, s53
    CSA_ADD_PTR_SHL      s32, s33, s6, s7, s52, 11, 21
    s_lshl_b32           s52, s28, 8
    s_add_u32            s32, s32, s52
    s_addc_u32           s33, s33, 0
    s_add_u32            s46, s32, 32768
    s_addc_u32           s47, s33, 0

    v_lshlrev_b32_e32    v198, 11, v1

    .macro LOAD_Q_DB sptr_lo, sptr_hi, db, q0, q1, q2, q3, q4, q5, q6, q7
        global_load_b128 v[166:169], v198, s[\sptr_lo:\sptr_hi] offset:(\db * 64 + 0)
        global_load_b128 v[170:173], v198, s[\sptr_lo:\sptr_hi] offset:(\db * 64 + 16)
        global_load_b128 v[174:177], v198, s[\sptr_lo:\sptr_hi] offset:(\db * 64 + 32)
        global_load_b128 v[178:181], v198, s[\sptr_lo:\sptr_hi] offset:(\db * 64 + 48)
        s_waitcnt        vmcnt(0)
        CSA_PACK_RNE_BF16 \q0, v166, v167, v182, v183
        CSA_PACK_RNE_BF16 \q1, v168, v169, v182, v183
        CSA_PACK_RNE_BF16 \q2, v170, v171, v182, v183
        CSA_PACK_RNE_BF16 \q3, v172, v173, v182, v183
        CSA_PACK_RNE_BF16 \q4, v174, v175, v182, v183
        CSA_PACK_RNE_BF16 \q5, v176, v177, v182, v183
        CSA_PACK_RNE_BF16 \q6, v178, v179, v182, v183
        CSA_PACK_RNE_BF16 \q7, v180, v181, v182, v183
    .endm

    LOAD_Q_DB 32, 33, 0, v72,  v73,  v74,  v75,  v76,  v77,  v78,  v79
    LOAD_Q_DB 32, 33, 1, v80,  v81,  v82,  v83,  v84,  v85,  v86,  v87
    LOAD_Q_DB 32, 33, 2, v88,  v89,  v90,  v91,  v92,  v93,  v94,  v95
    LOAD_Q_DB 32, 33, 3, v96,  v97,  v98,  v99,  v100, v101, v102, v103

    LOAD_Q_DB 46, 47, 0, v104, v105, v106, v107, v108, v109, v110, v111
    LOAD_Q_DB 46, 47, 1, v112, v113, v114, v115, v116, v117, v118, v119
    LOAD_Q_DB 46, 47, 2, v120, v121, v122, v123, v124, v125, v126, v127
    LOAD_Q_DB 46, 47, 3, v128, v129, v130, v131, v132, v133, v134, v135

    // =========================================================================
    // 3. Init O_A[8..39], O_B[40..71] = 0, mx/den A&B, and LDS Addresses
    // =========================================================================
    .irp reg, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, v65, v66, v67, v68, v69, v70, v71
        v_mov_b32_e32    \reg, 0
    .endr
    v_mov_b32_e32        v4, s57
    v_mov_b32_e32        v5, 0
    v_mov_b32_e32        v6, s57
    v_mov_b32_e32        v7, 0

    v_lshrrev_b32_e32    v198, 3, v0
    v_lshlrev_b32_e32    v198, 11, v198
    v_and_b32_e32        v199, 1, v0
    v_lshlrev_b32_e32    v199, 4, v199
    v_add_nc_u32_e32     v198, v198, v199
    v_lshrrev_b32_e32    v199, 1, v0
    v_and_b32_e32        v199, 3, v199

    s_lshl_b32           s52, s28, 1
    s_and_b32            s53, s52, 3
    v_xor_b32_e32        v136, s53, v199
    v_lshlrev_b32_e32    v136, 5, v136
    s_lshl_b32           s53, s52, 7
    v_add_nc_u32_e32     v136, s53, v136
    v_add_nc_u32_e32     v136, v198, v136

    s_add_u32            s52, s52, 1
    s_and_b32            s53, s52, 3
    v_xor_b32_e32        v137, s53, v199
    v_lshlrev_b32_e32    v137, 5, v137
    s_lshl_b32           s53, s52, 7
    v_add_nc_u32_e32     v137, s53, v137
    v_add_nc_u32_e32     v137, v198, v137

    s_lshl_b32           s52, s28, 11
    v_lshlrev_b32_e32    v198, 7, v1
    v_add_nc_u32_e32     v198, s52, v198
    v_and_b32_e32        v199, 3, v1

    v_lshlrev_b32_e32    v138, 5, v199
    v_add_nc_u32_e32     v138, v198, v138
    v_xor_b32_e32        v139, 1, v199
    v_lshlrev_b32_e32    v139, 5, v139
    v_add_nc_u32_e32     v139, v198, v139
    v_xor_b32_e32        v140, 2, v199
    v_lshlrev_b32_e32    v140, 5, v140
    v_add_nc_u32_e32     v140, v198, v140
    v_xor_b32_e32        v141, 3, v199
    v_lshlrev_b32_e32    v141, 5, v141
    v_add_nc_u32_e32     v141, v198, v141

    v_lshlrev_b32_e32    v142, 1, v1
    v_add_nc_u32_e32     v142, s52, v142

    s_lshl_b32           s52, s28, 10
    s_add_u32            s52, s52, 16384
    v_lshlrev_b32_e32    v143, 6, v1
    v_lshlrev_b32_e32    v198, 5, v2
    v_add_nc_u32_e32     v143, v143, v198
    v_add_nc_u32_e32     v143, s52, v143

    s_lshl_b32           s52, s28, 7
    s_add_u32            s52, s52, 16384
    v_lshlrev_b32_e32    v144, 6, v2
    v_and_b32_e32        v198, 1, v1
    v_lshlrev_b32_e32    v198, 5, v198
    v_lshrrev_b32_e32    v199, 1, v1
    v_lshlrev_b32_e32    v199, 2, v199
    v_add_nc_u32_e32     v144, v144, v198
    v_add_nc_u32_e32     v144, v144, v199
    v_add_nc_u32_e32     v144, s52, v144

    s_lshl_b32           s52, s28, 6
    s_add_u32            s52, s52, 32768
    v_lshlrev_b32_e32    v145, 5, v2
    v_lshlrev_b32_e32    v198, 1, v1
    v_add_nc_u32_e32     v145, v145, v198
    v_add_nc_u32_e32     v145, s52, v145

    v_lshlrev_b32_e32    v146, 5, v1
    v_add_nc_u32_e32     v146, 32768, v146

    v_lshlrev_b32_e32    v147, 4, v0

    // =========================================================================
    // 4. Window & Compressed Key Counts (exact match to mode=6)
    // =========================================================================
    s_sub_u32            s34, s20, 1
    s_cmp_ge_u32         s31, s34
    s_cbranch_scc0       .Llo_zero
    s_sub_u32            s34, s31, s34
    s_branch             .Llo_floor
.Llo_zero:
    s_mov_b32            s34, 0
.Llo_floor:
    s_max_u32            s34, s34, s25
    s_sub_u32            s35, s31, s34
    s_add_u32            s35, s35, 1

    s_mov_b32            s36, 0
    s_cmp_eq_u32         s24, 0
    s_cbranch_scc1       .Lki_done
    s_cmp_eq_u32         s23, 0
    s_cbranch_scc1       .Lki_done
    s_cmp_eq_u32         s22, 0
    s_cbranch_scc1       .Lki_done
    s_add_u32            s37, s31, 1
    s_cmp_eq_u32         s24, 2
    s_cbranch_scc0       .Lki_r1
    s_lshr_b32           s37, s37, 1
.Lki_r1:
    s_min_u32            s36, s23, s37
.Lki_done:
    s_add_u32            s37, s35, s36

    s_mul_i32            s52, s29, s23
    CSA_ADD_PTR_SHL      s38, s39, s12, s13, s52, 2, 30

    s_sub_u32            s40, s21, 1
    s_and_b32            s52, s21, s40
    s_cmp_eq_u32         s52, 0
    s_cbranch_scc1       .Lpow2_ok
    s_mov_b32            s40, 0
.Lpow2_ok:

    // =========================================================================
    // 5. Software-Pipelined KT = 16 Tile Loop (32 heads/WG!)
    // =========================================================================
    s_mov_b32            s41, 0
    s_cmp_eq_u32         s60, 0
    s_cbranch_scc1       .Lsk_range_ok
    s_add_u32            s50, s37, 15
    s_lshr_b32           s50, s50, 4
    s_mov_b32            s51, 1
    s_lshl_b32           s51, s51, s60
    s_sub_u32            s51, s51, 1
    s_add_u32            s52, s50, s51
    s_lshr_b32           s52, s52, s60
    s_mul_i32            s41, s61, s52
    s_lshl_b32           s41, s41, 4
    s_add_u32            s53, s61, 1
    s_mul_i32            s53, s53, s52
    s_lshl_b32           s53, s53, 4
    s_min_u32            s37, s37, s53
.Lsk_range_ok:
    s_cmp_lt_u32         s41, s37
    s_cbranch_scc0       .Ltile_done

    CSA_PREFETCH_KV      pro

.Ltile_lp:
    // --- 5a. Commit prefetched KV tile to LDS[0..16383] & valid_flags -> LDS[33920] ---
    v_cmp_eq_u32_e32     vcc_lo, 0, v0
    s_and_saveexec_b32   s52, vcc_lo
    s_lshl_b32           s53, s28, 3
    v_mov_b32_e32        v182, s53
    v_mov_b32_e32        v183, s43
    v_mov_b32_e32        v184, s44
    ds_store_b64         v182, v[183:184] offset:33920
    s_mov_b32            exec_lo, s52

    s_waitcnt            vmcnt(0)                   // 0-cycle wait on tiles 1..N-1!
    ds_store_b128        v136, v[166:169] offset:0
    ds_store_b128        v136, v[170:173] offset:8192
    ds_store_b128        v137, v[174:177] offset:0
    ds_store_b128        v137, v[178:181] offset:8192
    s_waitcnt            lgkmcnt(0)
    s_barrier

    // --- 5b. Read 16-bit valid_mask; advance t_base += 16 ---
    v_lshlrev_b32_e32    v182, 2, v1
    ds_load_b32          v183, v182 offset:33920
    s_add_u32            s41, s41, 16
    s_waitcnt            lgkmcnt(0)
    v_cmp_ne_u32_e32     vcc_lo, 0, v183
    s_and_b32            s42, vcc_lo, 0xFFFF
    s_cmp_eq_u32         s42, 0
    s_cbranch_scc1       .Ltile_empty

    // --- 5c. QK^T for BOTH A & B (4x K loads -> 8x RDNA3.5 BF16 WMMA!) ---
    ds_load_b128         v[182:185], v138 offset:0
    ds_load_b128         v[186:189], v138 offset:16
    ds_load_b128         v[190:193], v139 offset:0
    ds_load_b128         v[194:197], v139 offset:16
    s_waitcnt            lgkmcnt(2)
    v_wmma_f32_16x16x16_bf16 v[166:173], v[182:189], v[72:79],   0
    v_wmma_f32_16x16x16_bf16 v[174:181], v[182:189], v[104:111], 0
    ds_load_b128         v[182:185], v140 offset:0
    ds_load_b128         v[186:189], v140 offset:16
    s_waitcnt            lgkmcnt(2)
    v_wmma_f32_16x16x16_bf16 v[166:173], v[190:197], v[80:87],   v[166:173]
    v_wmma_f32_16x16x16_bf16 v[174:181], v[190:197], v[112:119], v[174:181]
    ds_load_b128         v[190:193], v141 offset:0
    ds_load_b128         v[194:197], v141 offset:16
    s_waitcnt            lgkmcnt(2)
    v_wmma_f32_16x16x16_bf16 v[166:173], v[182:189], v[88:95],   v[166:173]
    v_wmma_f32_16x16x16_bf16 v[174:181], v[182:189], v[120:127], v[174:181]
    s_waitcnt            lgkmcnt(0)
    v_wmma_f32_16x16x16_bf16 v[166:173], v[190:197], v[96:103],  v[166:173]
    v_wmma_f32_16x16x16_bf16 v[174:181], v[190:197], v[128:135], v[174:181]

    ds_store_b128        v143, v[166:169] offset:0
    ds_store_b128        v143, v[170:173] offset:16
    ds_store_b128        v143, v[174:177] offset:8192
    ds_store_b128        v143, v[178:181] offset:8208
    s_waitcnt            lgkmcnt(0)
    s_barrier

    // --- 5d. OVERLAPPED NEXT-TILE KV PREFETCH (runs in parallel with Softmax + PV!) ---
    s_cmp_lt_u32         s41, s37
    s_cbranch_scc0       .Lskip_pf
    CSA_PREFETCH_KV      lp
.Lskip_pf:

    // --- 5e. Parallel 8-Wave S Reduction + Online Softmax for A & B ---
    CSA_SOFTMAX_GRP      0,    0,   33792, v4, v5
    CSA_SOFTMAX_GRP      8192, 512, 33856, v6, v7
    s_waitcnt            lgkmcnt(0)
    s_barrier

    // --- 5f. Load corr A&B + P A&B, VOPD Rescale O_A & O_B, PV (8x WMMA!) ---
    v_lshlrev_b32_e32    v182, 2, v1
    ds_load_b32          v198, v182 offset:33792
    ds_load_b32          v183, v182 offset:33856
    ds_load_b128         v[150:153], v146 offset:0
    ds_load_b128         v[154:157], v146 offset:16
    ds_load_b128         v[158:161], v146 offset:512
    ds_load_b128         v[162:165], v146 offset:528
    s_waitcnt            lgkmcnt(5)
    v_mov_b32_e32        v199, v198
    .irp ob, 8, 16, 24, 32
        v_dual_mul_f32 v[\ob + 0], v198, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v199, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v198, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v199, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v198, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v199, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v198, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v199, v[\ob + 7]
    .endr
    s_waitcnt            lgkmcnt(4)
    v_mov_b32_e32        v198, v183
    v_mov_b32_e32        v199, v183
    .irp ob, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v198, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v199, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v198, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v199, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v198, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v199, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v198, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v199, v[\ob + 7]
    .endr
    s_waitcnt            lgkmcnt(0)

    CSA_WMMA_PV_PAIR_AB  0, 1, 8,  15, 40, 47, 16, 23, 48, 55
    CSA_WMMA_PV_PAIR_AB  2, 3, 24, 31, 56, 63, 32, 39, 64, 71

    s_barrier
    s_cmp_lt_u32         s41, s37
    s_cbranch_scc1       .Ltile_lp
    s_branch             .Ltile_done

.Ltile_empty:
    s_barrier
    s_cmp_lt_u32         s41, s37
    s_cbranch_scc0       .Ltile_done
    CSA_PREFETCH_KV      emp
    s_branch             .Ltile_lp

    // =========================================================================
    // 6. Pipelined Epilogue: Sink Merge (A & B) + Wave-7 RoPE + Batched Store
    // =========================================================================
.Ltile_done:
    s_cmp_eq_u32         s60, 0
    s_cbranch_scc0       .Lep_splitk
    .macro CSA_SINK_GRP hoff, corr_lds, vmx, vden
        s_lshl_b32           s52, s30, 5
        s_lshl_b32           s53, s28, 1
        s_add_u32            s52, s52, s53
        .if \hoff > 0
            s_add_u32        s52, s52, \hoff
        .endif
        v_add_nc_u32_e32     v182, s52, v2
        v_lshlrev_b32_e32    v182, 2, v182
        global_load_b32      v182, v182, s[14:15] offset:0
        s_waitcnt            vmcnt(0)

        v_cmp_lt_f32_e32     vcc_lo, 0, \vden
        v_cndmask_b32_e32    v184, v149, \vmx, vcc_lo
        v_max_f32_e32        v183, v182, v184

        v_sub_f32_e32        v184, \vmx, v183
        v_mul_f32_e32        v184, s56, v184
        v_exp_f32_e32        v184, v184
        v_cmp_lt_f32_e32     vcc_lo, 0, \vden
        v_cndmask_b32_e32    v184, 0, v184, vcc_lo

        v_sub_f32_e32        v185, v182, v183
        v_mul_f32_e32        v185, s56, v185
        v_exp_f32_e32        v185, v185
        v_fmac_f32_e32       v185, \vden, v184

        v_rcp_f32_e32        v186, v185
        v_mul_f32_e32        v187, v185, v186
        v_sub_f32_e32        v187, 2.0, v187
        v_mul_f32_e32        v186, v186, v187
        v_cmp_lt_f32_e32     vcc_lo, 0, v185
        v_cndmask_b32_e32    v186, 0, v186, vcc_lo
        v_mul_f32_e32        v186, v184, v186

        v_cmp_eq_u32_e32     vcc_lo, 0, v1
        s_and_saveexec_b32   s52, vcc_lo
        s_lshl_b32           s53, s28, 3
        v_lshlrev_b32_e32    v188, 2, v2
        v_add_nc_u32_e32     v188, s53, v188
        ds_store_b32         v188, v186 offset:(\corr_lds)
        s_mov_b32            exec_lo, s52
    .endm

    CSA_SINK_GRP         0,  33792, v4, v5
    CSA_SINK_GRP         16, 33856, v6, v7
    s_waitcnt            lgkmcnt(0)
    s_barrier

    v_lshlrev_b32_e32    v182, 2, v1
    ds_load_b32          v198, v182 offset:33792
    ds_load_b32          v183, v182 offset:33856
    s_waitcnt            lgkmcnt(1)
    v_mov_b32_e32        v199, v198
    .irp ob, 8, 16, 24, 32
        v_dual_mul_f32 v[\ob + 0], v198, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v199, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v198, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v199, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v198, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v199, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v198, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v199, v[\ob + 7]
    .endr
    s_waitcnt            lgkmcnt(0)
    v_mov_b32_e32        v198, v183
    v_mov_b32_e32        v199, v183
    .irp ob, 40, 48, 56, 64
        v_dual_mul_f32 v[\ob + 0], v198, v[\ob + 0] :: v_dual_mul_f32 v[\ob + 1], v199, v[\ob + 1]
        v_dual_mul_f32 v[\ob + 2], v198, v[\ob + 2] :: v_dual_mul_f32 v[\ob + 3], v199, v[\ob + 3]
        v_dual_mul_f32 v[\ob + 4], v198, v[\ob + 4] :: v_dual_mul_f32 v[\ob + 5], v199, v[\ob + 5]
        v_dual_mul_f32 v[\ob + 6], v198, v[\ob + 6] :: v_dual_mul_f32 v[\ob + 7], v199, v[\ob + 7]
    .endr

    s_mov_b32            s55, 0
    s_cmp_eq_u32         s28, 7
    s_cbranch_scc0       .Lep_no_rope
    s_mov_b32            s55, 1
    v_lshlrev_b32_e32    v182, 2, v1
    global_load_b32      v170, v182, s[16:17] offset:0
    global_load_b32      v171, v182, s[16:17] offset:64
    v_cvt_f32_u32_e32    v172, s31
    s_waitcnt            vmcnt(0)
    v_mul_f32_e32        v170, v172, v170
    CSA_SINCOS_F32       v166, v167, v170, v182, v183
    v_mul_f32_e32        v171, v172, v171
    CSA_SINCOS_F32       v168, v169, v171, v182, v183
    s_branch             .Lep_no_rope

.Lep_splitk:
    s_lshl_b32           s52, s29, s60
    s_or_b32             s52, s52, s61
    s_lshl_b32           s52, s52, 6
    s_lshl_b32           s53, s30, 5
    s_or_b32             s52, s52, s53
    CSA_ADD_PTR_SHL      s46, s47, s62, s63, s52, 3, 29
    v_cmp_eq_u32_e32     vcc_lo, 0, v1
    s_and_saveexec_b32   s54, vcc_lo
    s_lshl_b32           s53, s28, 4
    v_lshlrev_b32_e32    v182, 3, v2
    v_add_nc_u32_e32     v182, s53, v182
    global_store_b64     v182, v[4:5], s[46:47] offset:0
    global_store_b64     v182, v[6:7], s[46:47] offset:128
    s_mov_b32            exec_lo, s54
    s_mov_b32            s55, 0
.Lep_no_rope:

    s_lshl_b32           s52, s28, 11
    v_lshlrev_b32_e32    v142, 7, v1
    v_lshlrev_b32_e32    v182, 2, v2
    v_add_nc_u32_e32     v142, v142, v182
    v_add_nc_u32_e32     v142, s52, v142

    v_lshlrev_b32_e32    v143, 7, v2
    v_lshlrev_b32_e32    v182, 3, v1
    v_add_nc_u32_e32     v143, v143, v182
    v_add_nc_u32_e32     v143, s52, v143

    v_lshlrev_b32_e32    v144, 11, v2
    v_add_nc_u32_e32     v144, v144, v182

    s_cmp_eq_u32         s60, 0
    s_cbranch_scc0       .Lep_sk_flat
    s_cmp_eq_u32         s26, 0
    s_cbranch_scc1       .Lep_flat
    s_lshl_b32           s52, s30, 2
    s_mul_i32            s52, s52, s19
    s_add_u32            s52, s52, s29
    s_lshl_b32           s52, s52, 3
    s_lshl_b32           s54, s19, 3
    s_branch             .Lep_ptrs
.Lep_sk_flat:
    s_lshl_b32           s52, s29, s60
    s_or_b32             s52, s52, s61
    s_lshl_b32           s52, s52, 6
    s_lshl_b32           s53, s30, 5
    s_or_b32             s52, s52, s53
    s_mov_b32            s54, 8
    s_branch             .Lep_ptrs
.Lep_flat:
    s_lshl_b32           s52, s29, 6
    s_lshl_b32           s53, s30, 5
    s_or_b32             s52, s52, s53
    s_mov_b32            s54, 8
.Lep_ptrs:
    CSA_ADD_PTR_SHL      s46, s47, s4, s5, s52, 11, 21
    s_lshl_b32           s53, s28, 8
    s_add_u32            s46, s46, s53
    s_addc_u32           s47, s47, 0
    s_lshl_b32           s32, s54, 11
    s_lshr_b32           s33, s54, 21
    s_add_u32            s48, s46, s32
    s_addc_u32           s49, s47, s33

    // Batched 4-deep ds_load_b64 + single wait + Wave-7 RoPE + 4-deep global_store_b64!
    .macro CSA_EP_BATCH4 lds_off, sp_lo, sp_hi, g_off, vcos, vsin
        ds_load_b64      v[182:183], v143 offset:(\lds_off + 0)
        ds_load_b64      v[184:185], v143 offset:(\lds_off + 256)
        ds_load_b64      v[186:187], v143 offset:(\lds_off + 512)
        ds_load_b64      v[188:189], v143 offset:(\lds_off + 768)
        s_waitcnt        lgkmcnt(0)
        s_cmp_eq_u32     s55, 1
        s_cbranch_scc0   .Lnr_\@
        .irp j, 0, 2, 4, 6
            v_mul_f32_e32    v190, v[182 + \j], \vcos
            v_fmac_f32_e32   v190, v[183 + \j], \vsin
            v_mul_f32_e32    v191, v[183 + \j], \vcos
            v_mul_f32_e32    v192, v[182 + \j], \vsin
            v_sub_f32_e32    v[183 + \j], v191, v192
            v_mov_b32_e32    v[182 + \j], v190
        .endr
.Lnr_\@:
        s_mov_b32        s50, \sp_lo
        s_mov_b32        s51, \sp_hi
        global_store_b64 v144, v[182:183], s[50:51] offset:(\g_off)
        s_add_u32        s50, s50, 4096
        s_addc_u32       s51, s51, 0
        global_store_b64 v144, v[184:185], s[50:51] offset:(\g_off)
        s_add_u32        s50, s50, 4096
        s_addc_u32       s51, s51, 0
        global_store_b64 v144, v[186:187], s[50:51] offset:(\g_off)
        s_add_u32        s50, s50, 4096
        s_addc_u32       s51, s51, 0
        global_store_b64 v144, v[188:189], s[50:51] offset:(\g_off)
    .endm

    .macro CSA_EP_PASS o0, o1, g_off, vcos, vsin
        ds_store_b32     v142, v[\o0 + 0] offset:0
        ds_store_b32     v142, v[\o0 + 1] offset:8
        ds_store_b32     v142, v[\o0 + 2] offset:16
        ds_store_b32     v142, v[\o0 + 3] offset:24
        ds_store_b32     v142, v[\o0 + 4] offset:32
        ds_store_b32     v142, v[\o0 + 5] offset:40
        ds_store_b32     v142, v[\o0 + 6] offset:48
        ds_store_b32     v142, v[\o0 + 7] offset:56
        ds_store_b32     v142, v[\o1 + 0] offset:64
        ds_store_b32     v142, v[\o1 + 1] offset:72
        ds_store_b32     v142, v[\o1 + 2] offset:80
        ds_store_b32     v142, v[\o1 + 3] offset:88
        ds_store_b32     v142, v[\o1 + 4] offset:96
        ds_store_b32     v142, v[\o1 + 5] offset:104
        ds_store_b32     v142, v[\o1 + 6] offset:112
        ds_store_b32     v142, v[\o1 + 7] offset:120
        s_waitcnt        lgkmcnt(0)
        CSA_EP_BATCH4    0,    s46, s47, \g_off, \vcos, \vsin
        CSA_EP_BATCH4    1024, s48, s49, \g_off, \vcos, \vsin
    .endm

    CSA_EP_PASS          8,  16, 0,   v166, v167
    CSA_EP_PASS          24, 32, 128, v168, v169

    s_add_u32            s46, s48, s32
    s_addc_u32           s47, s49, s33
    s_add_u32            s48, s46, s32
    s_addc_u32           s49, s47, s33

    CSA_EP_PASS          40, 48, 0,   v166, v167
    CSA_EP_PASS          56, 64, 128, v168, v169

.Lexit:
    s_endpgm
.Lfunc_end0:
.size k_dsv41_csa_attn_wmma, .Lfunc_end0 - k_dsv41_csa_attn_wmma

.rodata
.p2align 6
.amdhsa_kernel k_dsv41_csa_attn_wmma
    .amdhsa_group_segment_fixed_size 34304
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 128
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 200
    .amdhsa_next_free_sgpr 64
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
  - .name:           k_dsv41_csa_attn_wmma
    .symbol:         k_dsv41_csa_attn_wmma.kd
    .kernarg_segment_size: 128
    .group_segment_fixed_size: 34304
    .private_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .wavefront_size: 32
    .sgpr_count:     64
    .vgpr_count:     200
    .max_flat_workgroup_size: 256
...
.end_amdgpu_metadata
