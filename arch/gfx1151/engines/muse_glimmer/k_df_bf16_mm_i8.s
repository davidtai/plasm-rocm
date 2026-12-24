// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/muse_glimmer/k_df_bf16_mm_i8.s
// Native RDNA3.5 (gfx1151) 4-Wave Hardware INT8-WMMA BF16 x F32 GEMM
// for DFlash-2 conv_proj (M=1664, K=6656) & selector_hidden (M=256, K=6656)
//
// Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
//   - Exact 32B kernarg ABI of k_df_bf16_mm.asm
//   - Tile: BN = 64 (4 Wave32s x 16 rows/wave), BM = 16, BK = 32 (640 B LDS).
//   - Native gfx1151 replicated A/B operands: zero W bpermutes
//
// Launch: block_x = 128, grid_x = (M / 64) * ceil(B / 16) * 128, lds_bytes = 640
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_df_bf16_mm_i8
.p2align 8
.type k_df_bf16_mm_i8,@function

.macro Q4_PACK dst, f0, f1, f2, f3, vinv, vt0, vt1
    v_mul_f32_e32     \vt0, \f0, \vinv
    v_rndne_f32_e32   \vt0, \vt0
    v_min_f32_e32     \vt0, s26, \vt0
    v_max_f32_e32     \vt0, s27, \vt0
    v_cvt_i32_f32_e32 \dst, \vt0
    v_and_b32_e32     \dst, s25, \dst

    v_mul_f32_e32     \vt0, \f1, \vinv
    v_rndne_f32_e32   \vt0, \vt0
    v_min_f32_e32     \vt0, s26, \vt0
    v_max_f32_e32     \vt0, s27, \vt0
    v_cvt_i32_f32_e32 \vt1, \vt0
    v_and_b32_e32     \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 8, \vt1
    v_or_b32_e32      \dst, \dst, \vt1

    v_mul_f32_e32     \vt0, \f2, \vinv
    v_rndne_f32_e32   \vt0, \vt0
    v_min_f32_e32     \vt0, s26, \vt0
    v_max_f32_e32     \vt0, s27, \vt0
    v_cvt_i32_f32_e32 \vt1, \vt0
    v_and_b32_e32     \vt1, s25, \vt1
    v_lshlrev_b32_e32 \vt1, 16, \vt1
    v_or_b32_e32      \dst, \dst, \vt1

    v_mul_f32_e32     \vt0, \f3, \vinv
    v_rndne_f32_e32   \vt0, \vt0
    v_min_f32_e32     \vt0, s26, \vt0
    v_max_f32_e32     \vt0, s27, \vt0
    v_cvt_i32_f32_e32 \vt1, \vt0
    v_lshlrev_b32_e32 \vt1, 24, \vt1
    v_or_b32_e32      \dst, \dst, \vt1
.endm

k_df_bf16_mm_i8:
    s_load_b256 s[4:11], s[0:1], 0x0        // s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=B
    s_waitcnt lgkmcnt(0)

    s_lshr_b32 s14, s10, 6                  // n_nb = M / 64
    s_mov_b32 s12, 0
.Ldiv_lp:
    s_cmp_lt_u32 s2, s14
    s_cbranch_scc1 .Ldiv_done
    s_sub_u32 s2, s2, s14
    s_add_u32 s12, s12, 1
    s_branch .Ldiv_lp
.Ldiv_done:
    s_mov_b32 s13, s2                       // nb

    s_lshl_b32 s12, s12, 4                  // b_base
    s_sub_u32 s15, s11, s12
    s_cmp_lt_u32 s15, 16
    s_cbranch_scc1 .Lbcnt_ok
    s_mov_b32 s15, 16
.Lbcnt_ok:

    v_and_b32_e32 v1, 31, v0                // lane
    v_lshrrev_b32_e32 v2, 5, v0
    v_readfirstlane_b32 s16, v2             // wave (0..3)
    s_lshl_b32 s17, s13, 6
    s_lshl_b32 s18, s16, 4
    s_add_u32 s17, s17, s18                 // n_wave

    s_mov_b32 s18, 13312
    s_mul_i32 s19, s17, s18
    s_add_u32 s6, s6, s19
    s_addc_u32 s7, s7, 0

    s_mov_b32 s19, 26624
    s_mul_i32 s20, s12, s19
    s_add_u32 s8, s8, s20
    s_addc_u32 s9, s9, 0

    s_lshl_b32 s21, s10, 2                  // y_stride = M * 4
    s_mul_i32 s20, s12, s21
    s_lshl_b32 s22, s17, 2
    s_add_u32 s20, s20, s22
    s_add_u32 s4, s4, s20
    s_addc_u32 s5, s5, 0

    s_mov_b32 s24, 0xFFFF0000
    s_mov_b32 s25, 0xFF
    s_mov_b32 s26, 0x42FE0000
    s_mov_b32 s27, 0xC2FE0000
    s_mov_b32 s28, 0x7FFFFFFF

    v_and_b32_e32 v2, 15, v1                // col (0..15)
    v_lshrrev_b32_e32 v3, 4, v1             // half (0 or 1)
    v_mul_lo_u32 v4, s18, v2                // W_bf16 offset = col * 13312 (replicated)

    // Cooperative X_f32 loader (128 threads = 16 rows x 8 threads/row)
    v_lshrrev_b32_e32 v5, 3, v0             // x_row (0..15)
    s_sub_u32 s22, s15, 1
    v_min_u32_e32 v6, s22, v5
    v_mul_lo_u32 v6, s19, v6
    v_and_b32_e32 v7, 7, v0                 // x_col (0..7)
    v_lshlrev_b32_e32 v24, 4, v7
    v_add_nc_u32_e32 v6, v6, v24

    v_lshlrev_b32_e32 v25, 5, v5            // x_row * 32
    v_lshlrev_b32_e32 v24, 2, v7            // x_col * 4
    v_add_nc_u32_e32 v25, v25, v24          // LDS X_i8 store
    v_lshlrev_b32_e32 v26, 2, v5            // x_row * 4 (d_x store at +512)

    v_lshlrev_b32_e32 v27, 5, v2            // col * 32 (16B-aligned X_i8 WMMA A read)
    v_lshlrev_b32_e32 v28, 2, v3            // half * 4 (d_x[2*t + half] broadcast at +512)

    .irp r, 8, 9, 10, 11, 12, 13, 14, 15
        v_mov_b32_e32 v\r, 0
    .endr

    s_mov_b32 s23, 0
    s_mov_b32 s29, 208

.Lk_loop:
    global_load_b128 v[32:35], v6, s[8:9]
    global_load_b128 v[36:39], v4, s[6:7] offset:0
    global_load_b128 v[40:43], v4, s[6:7] offset:16
    global_load_b128 v[44:47], v4, s[6:7] offset:32
    global_load_b128 v[48:51], v4, s[6:7] offset:48
    s_add_u32 s6, s6, 64
    s_addc_u32 s7, s7, 0
    s_add_u32 s8, s8, 128
    s_addc_u32 s9, s9, 0

    // Quantize X_f32 -> X_i8 + d_x in LDS while W loads complete
    s_waitcnt vmcnt(4)
    v_and_b32_e32 v52, s28, v32
    v_and_b32_e32 v53, s28, v33
    v_max_f32_e32 v52, v52, v53
    v_and_b32_e32 v53, s28, v34
    v_max_f32_e32 v52, v52, v53
    v_and_b32_e32 v53, s28, v35
    v_max_f32_e32 v52, v52, v53
    v_max_f32_dpp v52, v52, v52 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v52, v52, v52 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp v52, v52, v52 row_xmask:4 row_mask:0xf bank_mask:0xf

    v_mul_f32_e32 v53, 0x3C010204, v52
    v_rcp_f32_e32 v54, v52
    v_mul_f32_e32 v54, s26, v54
    v_cmp_lt_f32_e32 vcc_lo, 0, v52
    v_cndmask_b32_e32 v54, 0, v54, vcc_lo

    Q4_PACK v55, v32, v33, v34, v35, v54, v56, v57
    ds_store_b32 v25, v55

    v_cmp_eq_u32_e32 vcc_lo, 0, v7
    s_and_saveexec_b32 s30, vcc_lo
    ds_store_b32 v26, v53 offset:512
    s_mov_b32 exec_lo, s30

    // Wait for W_bf16 (all 32 elements in v[36:51]) -> quantize directly to B0 v[52:55], B1 v[56:59]
    s_waitcnt vmcnt(0)
    v_mov_b32_e32 v60, 0
    .irp w, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        v_lshlrev_b32_e32 v61, 16, v[36 + \w]
        v_and_b32_e32     v62, s24, v[36 + \w]
        v_and_b32_e32     v61, s28, v61
        v_and_b32_e32     v62, s28, v62
        v_max_f32_e32     v60, v60, v61
        v_max_f32_e32     v60, v60, v62
    .endr

    v_mul_f32_e32 v64, 0x3C010204, v60      // v64 = d_w
    v_rcp_f32_e32 v65, v60
    v_mul_f32_e32 v65, s26, v65
    v_cmp_lt_f32_e32 vcc_lo, 0, v60
    v_cndmask_b32_e32 v65, 0, v65, vcc_lo   // v65 = inv_dw

    .irp q, 0, 1, 2, 3, 4, 5, 6, 7
        v_lshlrev_b32_e32 v60, 16, v[36 + \q * 2 + 0]
        v_and_b32_e32     v61, s24, v[36 + \q * 2 + 0]
        v_lshlrev_b32_e32 v62, 16, v[36 + \q * 2 + 1]
        v_and_b32_e32     v63, s24, v[36 + \q * 2 + 1]
        Q4_PACK v[52 + \q], v60, v61, v62, v63, v65, v66, v67
    .endr

    s_waitcnt lgkmcnt(0)
    s_barrier

    ds_load_b128 v[32:35], v27 offset:0
    ds_load_b128 v[36:39], v27 offset:16
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
        ds_load_b32 v[40 + \t], v28 offset:(512 + \t * 8)
    .endr
    s_waitcnt lgkmcnt(8)
    v_wmma_i32_16x16x16_iu8 v[16:23], v[32:35], v[52:55], 0 neg_lo:[1,1,0]
    v_wmma_i32_16x16x16_iu8 v[16:23], v[36:39], v[56:59], v[16:23] neg_lo:[1,1,0]

    s_waitcnt lgkmcnt(0)
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
        v_cvt_f32_i32_e32 v[16 + \t], v[16 + \t]
        v_mul_f32_e32 v60, v[40 + \t], v64
        v_fma_f32 v[8 + \t], v[16 + \t], v60, v[8 + \t]
    .endr

    s_barrier
    s_add_u32 s23, s23, 1
    s_cmp_lt_u32 s23, s29
    s_cbranch_scc1 .Lk_loop

    // Store y[b_base + 2*t + half, n_wave + col]
    v_lshlrev_b32_e32 v32, 2, v2            // col * 4
    v_mov_b32_e32 v33, v3                   // m = half (step +2)
    v_mul_lo_u32 v34, s21, v33
    v_add_nc_u32_e32 v34, v34, v32
    s_lshl_b32 s22, s21, 1                  // 2 * y_stride

    s_mov_b32 s30, exec_lo
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
        v_cmp_gt_u32_e32 vcc_lo, s15, v33
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lst_skip_\t
        global_store_b32 v34, v[8 + \t], s[4:5]
.Lst_skip_\t:
        s_mov_b32 exec_lo, s30
        .if \t < 7
            v_add_nc_u32_e32 v33, 2, v33
            v_add_nc_u32_e32 v34, s22, v34
        .endif
    .endr

    s_endpgm
.size k_df_bf16_mm_i8, .-k_df_bf16_mm_i8

.rodata
.p2align 6
.amdhsa_kernel k_df_bf16_mm_i8
    .amdhsa_group_segment_fixed_size 640
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 32
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_next_free_vgpr 72
    .amdhsa_next_free_sgpr 40
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
.end_amdhsa_kernel
