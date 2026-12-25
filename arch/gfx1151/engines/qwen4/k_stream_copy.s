// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// ============================================================================
// arch/gfx1151/engines/qwen4/k_stream_copy.s
// RDNA3.5 (gfx1151) Multi-Job Pipelined B128 Copy Kernel.
//
// Kernarg (16 B):
//   +0x00 : u64 jobs_ptr    (WsCopyJob[n_jobs], 32 B/job)
//   +0x08 : u32 n_jobs
//   +0x0C : u32 wgs_shift   (log2(wgs_per_job))
//
// WsCopyJob (32 B):
//   +0x00 : u64 src_va      (16-byte aligned)
//   +0x08 : u64 dst_va      (16-byte aligned)
//   +0x10 : u32 n_vec4      (16-byte vector count = bytes >> 4)
//   +0x14 : u32 _pad[3]
//
// Launch: block_x = 256, grid_x = (n_jobs << wgs_shift) * 256
// ============================================================================
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_stream_copy
.p2align 8
.type k_stream_copy,@function

k_stream_copy:
    s_load_b128 s[4:7], s[0:1], 0x0         // s[4:5]=jobs_ptr, s6=n_jobs, s7=wgs_shift
    s_waitcnt lgkmcnt(0)

    s_lshr_b32 s8, s2, s7                   // s8 = job_idx = wg_id >> wgs_shift
    s_cmp_ge_u32 s8, s6
    s_cbranch_scc1 .Ldone

    s_lshl_b32 s9, 1, s7                    // s9 = wgs_per_job
    s_sub_u32 s10, s9, 1                    // s10 = wgs_per_job - 1
    s_and_b32 s11, s2, s10                  // s11 = sub_wg

    s_lshl_b32 s12, s8, 5                   // job_idx * 32
    s_add_u32 s4, s4, s12
    s_addc_u32 s5, s5, 0

    s_load_b128 s[12:15], s[4:5], 0x0       // s[12:13]=src_va, s[14:15]=dst_va
    s_load_b32 s16, s[4:5], 0x10            // s16 = n_vec4
    s_waitcnt lgkmcnt(0)

    s_lshl_b32 s17, s9, 8                   // s17 = stride_vec4 = wgs_per_job * 256
    s_lshl_b32 s18, s11, 8                  // s18 = sub_wg * 256
    v_add_nc_u32_e32 v1, s18, v0            // v1 = vec4_idx
    s_lshl_b32 s19, s17, 4                  // s19 = stride_bytes
    s_lshl_b32 s20, s17, 1                  // s20 = 2 * stride_vec4
    s_mov_b32 s21, 0                        // s21 = base_vec4

.Lloop2:
    s_add_u32 s22, s21, s20
    s_cmp_lt_u32 s16, s22
    s_cbranch_scc1 .Ltail

    v_lshlrev_b32_e32 v2, 4, v1
    v_add_nc_u32_e32 v3, s19, v2

    global_load_b128 v[4:7], v2, s[12:13]
    global_load_b128 v[8:11], v3, s[12:13]
    s_waitcnt vmcnt(1)
    global_store_b128 v2, v[4:7], s[14:15]
    s_waitcnt vmcnt(0)
    global_store_b128 v3, v[8:11], s[14:15]

    v_add_nc_u32_e32 v1, s20, v1
    s_mov_b32 s21, s22
    s_branch .Lloop2

.Ltail:
    s_cmp_ge_u32 s21, s16
    s_cbranch_scc1 .Ldone
    v_cmp_gt_u32_e32 vcc_lo, s16, v1
    s_and_saveexec_b32 s23, vcc_lo
    s_cbranch_execz .Ltail_next
    v_lshlrev_b32_e32 v2, 4, v1
    global_load_b128 v[4:7], v2, s[12:13]
    s_waitcnt vmcnt(0)
    global_store_b128 v2, v[4:7], s[14:15]
.Ltail_next:
    s_mov_b32 exec_lo, s23
    v_add_nc_u32_e32 v1, s17, v1
    s_add_u32 s21, s21, s17
    s_branch .Ltail

.Ldone:
    s_waitcnt_vscnt null, 0
    s_endpgm
.size k_stream_copy, .-k_stream_copy

.rodata
.p2align 6
.amdhsa_kernel k_stream_copy
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 16
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_next_free_vgpr 16
    .amdhsa_next_free_sgpr 28
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
.end_amdhsa_kernel
