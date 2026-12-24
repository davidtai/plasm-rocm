// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/inkling2/k_head_screen_2bit_ik_i8.s
// Native RDNA3.5 (gfx1151) INT8-WMMA 2-Bit LM-Head Screen (K=2304, M=200058, B=1..8)
//
// Exact 48B kernarg ABI of k_head_screen_2bit_ik.asm.
// Uses replicated A/B v_wmma_i32_16x16x16_iu8 (neg_lo:[1,1,0]):
//   - Half 0 holds even tokens {0, 2, 4, 6}, Half 1 holds odd tokens {1, 3, 5, 7}
//     (4 accumulators/tile, single interleaved ds_load_b128 for d_x & S_g).
//   - Zero-shuffle 2-bit unpack into 4 VGPRs (v[48:51]).
//
// Launch: block_x = 128, grid_x = n_chunks * 128, lds_bytes = 2048, vgprs = 56
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_head_screen_2bit_ik_i8
.p2align 8
.type k_head_screen_2bit_ik_i8,@function

// One 32-elem block (2 x K=16 WMMA) for one 16-row tile (4 tokens per half-wave)
// v3 = (lane&7)*16, v26 = half*16, s17 = 0x03030303. Clobbers v[36:51].
.macro WMMA_2BIT_TILE_G11 blk, wlo, whi, vsc, acc_base, pf_dst, pf_off
    ds_load_b128 v[44:47], v3 offset:(\blk * 128)
    v_and_b32_e32     v48, s17, v\wlo
    v_lshrrev_b32_e32 v49, 2, v\wlo
    v_lshrrev_b32_e32 v50, 4, v\wlo
    v_lshrrev_b32_e32 v51, 6, v\wlo
    v_and_b32_e32     v49, s17, v49
    v_and_b32_e32     v50, s17, v50
    v_and_b32_e32     v51, s17, v51
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[36:43], v[44:47], v[48:51], 0 neg_lo:[1,1,0]

    ds_load_b128 v[44:47], v3 offset:(512 + \blk * 128)
    v_and_b32_e32     v48, s17, v\whi
    v_lshrrev_b32_e32 v49, 2, v\whi
    v_lshrrev_b32_e32 v50, 4, v\whi
    v_lshrrev_b32_e32 v51, 6, v\whi
    v_and_b32_e32     v49, s17, v49
    v_and_b32_e32     v50, s17, v50
    v_and_b32_e32     v51, s17, v51
    .if \pf_dst != 0
        global_load_b128 v[\pf_dst : \pf_dst + 3], v7, s[8:9] offset:\pf_off
    .endif
    s_waitcnt lgkmcnt(0)
    v_wmma_i32_16x16x16_iu8 v[36:43], v[44:47], v[48:51], v[36:43] neg_lo:[1,1,0]

    // Dequantize this half-wave's 4 tokens (v[36:39] = rows 0,2,4,6 or 1,3,5,7)
    ds_load_b128 v[44:47], v26 offset:(1024 + \blk * 32)
    v_cvt_f32_i32_e32 v36, v36
    v_cvt_f32_i32_e32 v37, v37
    v_cvt_f32_i32_e32 v38, v38
    v_cvt_f32_i32_e32 v39, v39
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32  v36, v44, v36
    v_mul_f32_e32  v37, v45, v37
    v_mul_f32_e32  v38, v46, v38
    v_mul_f32_e32  v39, v47, v39
    v_fmac_f32_e32 v[\acc_base + 0], v\vsc, v36
    v_fmac_f32_e32 v[\acc_base + 1], v\vsc, v37
    v_fmac_f32_e32 v[\acc_base + 2], v\vsc, v38
    v_fmac_f32_e32 v[\acc_base + 3], v\vsc, v39
.endm

k_head_screen_2bit_ik_i8:
    s_load_b256 s[4:11],  s[0:1], 0x0       // p_val, p_idx, W_2bit, x0
    s_load_b128 s[12:15], s[0:1], 0x20      // M, n_chunks, B, x_stride
    s_waitcnt lgkmcnt(0)

    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Ldone
    s_cmp_lt_u32 s14, 9
    s_cbranch_scc1 .Lb_ok
    s_mov_b32 s14, 8
.Lb_ok:
    s_lshl_b32 s16, s2, 7                   // row_base = tgid * 128
    s_cmp_ge_u32 s16, s12
    s_cbranch_scc1 .Ldone

    s_mov_b32 s22, 78336
    s_mul_i32 s22, s2, s22
    s_add_u32  s8, s8, s22
    s_addc_u32 s9, s9, 0

    v_lshrrev_b32_e32 v44, 5, v0
    v_readfirstlane_b32 s23, v44            // wave_id (0..3)
    s_sub_u32 s24, s14, 1                   // B - 1
    v_and_b32_e32 v45, 31, v0               // lane
    v_and_b32_e32 v46, 15, v45              // col (0..15)
    v_lshrrev_b32_e32 v47, 4, v45           // half (0 or 1)

    // v3 = (lane & 7) * 16 (replicated 16B A read); v26 = half * 16 (interleaved d_x / S_g read)
    v_and_b32_e32     v3, 7, v45
    v_lshlrev_b32_e32 v3, 4, v3
    v_lshlrev_b32_e32 v26, 4, v47

    // v6 = (wave*32 + col) * 2; v7 = (wave*32 + col) * 16
    s_lshl_b32 s22, s23, 5
    v_add_nc_u32_e32  v44, s22, v46
    v_lshlrev_b32_e32 v6, 1, v44
    v_lshlrev_b32_e32 v7, 4, v44

    // Cooperative X addressing (Waves 0..1 load q_x; Wave 2 loads interleaved d_x & S_g)
    s_cmp_lt_u32 s23, 2
    s_cbranch_scc0 .Lsetup_w2
    v_lshrrev_b32_e32 v44, 3, v0            // tok_q (0..7)
    v_min_u32_e32     v43, s24, v44
    v_lshrrev_b32_e32 v45, 1, v0
    v_and_b32_e32     v45, 3, v45           // blk_q (0..3)
    v_and_b32_e32     v46, 1, v0            // half_q (0..1)
    v_mul_lo_u32      v4, v43, s15
    v_mul_lo_u32      v47, v45, 40
    v_add_nc_u32_e32  v4, v4, v47
    v_lshlrev_b32_e32 v47, 4, v46
    v_add_nc_u32_e32  v47, 8, v47
    v_add_nc_u32_e32  v4, v4, v47
    v_lshlrev_b32_e32 v5, 9, v46
    v_lshlrev_b32_e32 v47, 7, v45
    v_add_nc_u32_e32  v5, v5, v47
    v_lshlrev_b32_e32 v47, 4, v44
    v_add_nc_u32_e32  v5, v5, v47
    s_branch .Lsetup_x_done
.Lsetup_w2:
    s_cmp_eq_u32 s23, 2
    s_cbranch_scc0 .Lsetup_x_done
    v_lshrrev_b32_e32 v44, 2, v45           // tok_d (0..7)
    v_min_u32_e32     v43, s24, v44
    v_and_b32_e32     v46, 3, v45           // blk_d (0..3)
    v_mul_lo_u32      v4, v43, s15
    v_mul_lo_u32      v47, v46, 40
    v_add_nc_u32_e32  v4, v4, v47
    // Interleaved tok offset: (tok_d & 1)*16 + (tok_d >> 1)*4 -> v47
    v_and_b32_e32     v48, 1, v44
    v_lshlrev_b32_e32 v48, 4, v48
    v_lshrrev_b32_e32 v47, 1, v44
    v_lshlrev_b32_e32 v47, 2, v47
    v_add_nc_u32_e32  v47, v48, v47
    // v5 = 1024 + blk_d*32 + interleave(tok_d)
    v_lshlrev_b32_e32 v5, 5, v46
    v_add_nc_u32_e32  v5, v5, v47
    v_add_nc_u32_e32  v5, 1024, v5
    // v27 = 1152 + interleave(tok_d)
    v_add_nc_u32_e32  v27, 1152, v47
.Lsetup_x_done:

    s_mov_b32 s17, 0x03030303
    s_mov_b32 s18, 0xBFC00000               // -1.5f
    s_mov_b32 s19, 4352
    s_mov_b32 s20, 160
    s_mov_b32 s21, 0                        // g = 0..17

    .irp r, 8, 9, 10, 11, 12, 13, 14, 15
        v_mov_b32_e32 v\r, 0
    .endr

.Lg_loop:
    s_cmp_lt_u32 s23, 2
    s_cbranch_scc0 .Lxld_w2
    global_load_b128 v[44:47], v4, s[10:11]
    s_branch .Lxld_done
.Lxld_w2:
    s_cmp_eq_u32 s23, 2
    s_cbranch_scc0 .Lxld_done
    global_load_b64 v[44:45], v4, s[10:11]
.Lxld_done:

    global_load_u16  v24, v6, s[8:9] offset:0
    global_load_u16  v25, v6, s[8:9] offset:32
    global_load_b128 v[28:31], v7, s[8:9] offset:256
    global_load_b128 v[32:35], v7, s[8:9] offset:512

    s_waitcnt vmcnt(4)
    s_cmp_lt_u32 s23, 2
    s_cbranch_scc0 .Lxst_w2
    ds_store_b128 v5, v[44:47]
    s_branch .Lxst_done
.Lxst_w2:
    s_cmp_eq_u32 s23, 2
    s_cbranch_scc0 .Lxst_done
    ds_store_b32 v5, v44
    v_add_f32_dpp v45, v45, v45 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v45, v45, v45 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mul_f32_e32 v45, s18, v45
    ds_store_b32 v27, v45
.Lxst_done:
    s_waitcnt lgkmcnt(0)
    s_barrier

    s_waitcnt vmcnt(0)
    ds_load_b128 v[44:47], v26 offset:1152
    v_cvt_f32_f16_e32 v24, v24
    v_cvt_f32_f16_e32 v25, v25
    s_waitcnt lgkmcnt(0)
    v_fmac_f32_e32 v8,  v24, v44
    v_fmac_f32_e32 v9,  v24, v45
    v_fmac_f32_e32 v10, v24, v46
    v_fmac_f32_e32 v11, v24, v47
    v_fmac_f32_e32 v12, v25, v44
    v_fmac_f32_e32 v13, v25, v45
    v_fmac_f32_e32 v14, v25, v46
    v_fmac_f32_e32 v15, v25, v47

    WMMA_2BIT_TILE_G11 0, 28, 29, 24, 8,  0,  0
    WMMA_2BIT_TILE_G11 0, 32, 33, 25, 12, 0,  0
    WMMA_2BIT_TILE_G11 1, 30, 31, 24, 8,  28, 2304
    WMMA_2BIT_TILE_G11 1, 34, 35, 25, 12, 32, 2560

    s_waitcnt vmcnt(0)
    WMMA_2BIT_TILE_G11 2, 28, 29, 24, 8,  0,  0
    WMMA_2BIT_TILE_G11 2, 32, 33, 25, 12, 0,  0
    WMMA_2BIT_TILE_G11 3, 30, 31, 24, 8,  0,  0
    WMMA_2BIT_TILE_G11 3, 34, 35, 25, 12, 0,  0

    s_add_u32  s8,  s8,  s19
    s_addc_u32 s9,  s9,  0
    s_add_u32  s10, s10, s20
    s_addc_u32 s11, s11, 0
    s_barrier
    s_add_u32 s21, s21, 1
    s_cmp_lt_u32 s21, 18
    s_cbranch_scc1 .Lg_loop

    // Epilogue: each half-wave reduces its 4 tokens across its 16 lanes
    // Lane 0 stores tok {0,2,4,6} at (t*16 + wave*4); Lane 16 stores tok {1,3,5,7} at (t*16 + wave*4).
    v_and_b32_e32     v1, 31, v0            // lane
    v_and_b32_e32     v2, 15, v1            // col (0..15)
    v_lshrrev_b32_e32 v4, 4,  v1            // half (0 or 1)
    s_lshl_b32 s22, s23, 5
    s_add_u32  s22, s16, s22
    v_add_nc_u32_e32 v28, s22, v2           // row0
    v_add_nc_u32_e32 v29, 16,  v28          // row1
    v_mov_b32_e32 v30, 0xF1000000

    v_cmp_gt_u32_e32 vcc_lo, s12, v28
    .irp r, 0, 1, 2, 3
        v_cndmask_b32_e32 v[8 + \r], v30, v[8 + \r], vcc_lo
    .endr
    v_cmp_gt_u32_e32 vcc_lo, s12, v29
    .irp r, 0, 1, 2, 3
        v_cndmask_b32_e32 v[12 + \r], v30, v[12 + \r], vcc_lo
    .endr

    // v3 = half * 16 + wave * 4 (LDS store addr for tok 2*r + half -> offset r*32)
    s_lshl_b32 s22, s23, 2
    v_lshlrev_b32_e32 v3, 4, v4
    v_add_nc_u32_e32  v3, s22, v3

    // 4 intra-half bpermute addresses (xor 8, 4, 2, 1 keeps lanes 0..15 and 16..31 separate)
    v_xor_b32_e32 v32, 8, v1
    v_lshlrev_b32_e32 v32, 2, v32
    v_xor_b32_e32 v33, 4, v1
    v_lshlrev_b32_e32 v33, 2, v33
    v_xor_b32_e32 v34, 2, v1
    v_lshlrev_b32_e32 v34, 2, v34
    v_xor_b32_e32 v35, 1, v1
    v_lshlrev_b32_e32 v35, 2, v35

    .irp r, 0, 1, 2, 3
        v_cmp_gt_f32_e32  vcc_lo, v[12 + \r], v[8 + \r]
        v_cndmask_b32_e32 v24, v[8 + \r], v[12 + \r], vcc_lo
        v_cndmask_b32_e32 v25, v28, v29, vcc_lo
        .irp bp, v32, v33, v34, v35
            ds_bpermute_b32 v26, \bp, v24
            ds_bpermute_b32 v27, \bp, v25
            s_waitcnt lgkmcnt(0)
            v_cmp_gt_f32_e32  vcc_lo, v26, v24
            v_cndmask_b32_e32 v24, v24, v26, vcc_lo
            v_cndmask_b32_e32 v25, v25, v27, vcc_lo
        .endr
        v_cmp_eq_u32_e32 vcc_lo, 0, v2      // col == 0 (lane 0 & lane 16)
        s_and_saveexec_b32 s28, vcc_lo
        ds_store_b32 v3, v24 offset:(\r * 32)
        ds_store_b32 v3, v25 offset:(128 + \r * 32)
        s_mov_b32 exec_lo, s28
    .endr

    s_waitcnt lgkmcnt(0)
    s_barrier

    // Lanes 0 .. B-1 reduce the 4 wave winners and write global partials
    v_cmp_gt_u32_e32 vcc_lo, s14, v0
    s_and_saveexec_b32 s28, vcc_lo
    s_cbranch_execz .Ldone

    v_lshlrev_b32_e32 v3, 4, v0
    ds_load_b32 v20, v3 offset:0
    ds_load_b32 v21, v3 offset:128
    ds_load_b32 v22, v3 offset:4
    ds_load_b32 v23, v3 offset:132
    ds_load_b32 v24, v3 offset:8
    ds_load_b32 v25, v3 offset:136
    ds_load_b32 v26, v3 offset:12
    ds_load_b32 v27, v3 offset:140
    s_waitcnt lgkmcnt(0)

    v_cmp_gt_f32_e32  vcc_lo, v22, v20
    v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    v_cndmask_b32_e32 v21, v21, v23, vcc_lo

    v_cmp_gt_f32_e32  vcc_lo, v26, v24
    v_cndmask_b32_e32 v24, v24, v26, vcc_lo
    v_cndmask_b32_e32 v25, v25, v27, vcc_lo

    v_cmp_gt_f32_e32  vcc_lo, v24, v20
    v_cndmask_b32_e32 v20, v20, v24, vcc_lo
    v_cndmask_b32_e32 v21, v21, v25, vcc_lo

    v_mul_lo_u32      v22, v0, s13
    v_add_nc_u32_e32  v22, s2, v22
    v_lshlrev_b32_e32 v22, 2, v22
    global_store_b32  v22, v20, s[4:5]
    global_store_b32  v22, v21, s[6:7]

.Ldone:
    s_endpgm
.size k_head_screen_2bit_ik_i8, .-k_head_screen_2bit_ik_i8

.rodata
.p2align 6
.amdhsa_kernel k_head_screen_2bit_ik_i8
    .amdhsa_group_segment_fixed_size 2048
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 48
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_next_free_vgpr 56
    .amdhsa_next_free_sgpr 36
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
.end_amdhsa_kernel
