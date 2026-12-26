; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; serving/k_stream_copy.asm - RDNA4 (gfx1201) Multi-Job Pipelined B128 Copy
; Copies a batch of (src_va, dst_va, n_vec4) weight records between Pool B
; (pinned GTT System RAM) and Pool A (GPU VRAM) in one dispatch.
;
; Kernarg (16 B):
;   +0x00 : u64 jobs_ptr    (WsCopyJob[n_jobs], 32 B/job)
;   +0x08 : u32 n_jobs
;   +0x0C : u32 wgs_shift   (log2(wgs_per_job), e.g. 3 -> 8 WGs/job)
;
; WsCopyJob (32 B):
;   +0x00 : u64 src_va      (16-byte aligned)
;   +0x08 : u64 dst_va      (16-byte aligned)
;   +0x10 : u32 n_vec4      (number of 16-byte vectors = bytes >> 4)
;   +0x14 : u32 _pad[3]
;
; Launch: block_x = 256, grid_x = (n_jobs << wgs_shift) * 256
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 16, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=jobs_ptr, s6=n_jobs, s7=wgs_shift
    R4_S_WAIT_KMCNT      0

    ; job_idx = wg_id >> wgs_shift; sub_wg = wg_id & ((1 << wgs_shift) - 1)
    R4_S_LSHR_B32        8, 2, 7                    ; s8 = job_idx
    R4_S_CMP_GE_U32      8, 6
    R4_S_CBRANCH_SCC1    .done

    R4_S_LSHL_B32        9, R_IMM(1), 7             ; s9 = wgs_per_job
    R4_S_SUB_CO_U32      10, 9, R_IMM(1)            ; s10 = wgs_per_job - 1
    R4_S_AND_B32         11, 2, 10                  ; s11 = sub_wg

    ; job_ptr = jobs_ptr + job_idx * 32
    R4_S_LSHL_B32        12, 8, R_IMM(5)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Load job: s[12:13]=src_va, s[14:15]=dst_va, s16=n_vec4
    R4_S_LOAD_B128       12, 4, 0
    R4_S_LOAD_B32        16, 4, 16
    R4_S_WAIT_KMCNT      0

    ; stride_vec4 = wgs_per_job * 256; start_vec4 = sub_wg * 256 + tid
    R4_S_LSHL_B32        17, 9, R_IMM(8)            ; s17 = stride_vec4
    R4_S_LSHL_B32        18, 11, R_IMM(8)           ; s18 = sub_wg * 256
    R4_V_ADD_NC_U32_E32  1, 18, 0                   ; v1 = vec4_idx
    R4_S_LSHL_B32        19, 17, R_IMM(4)           ; s19 = stride_bytes

    ; Fast 4x-unrolled pipelined main loop: processes 4 * stride_vec4 per iter (v4..v19)
    R4_S_LSHL_B32        20, 17, R_IMM(2)           ; s20 = 4 * stride_vec4
    R4_S_MOV_B32         21, R_IMM(0)               ; s21 = base_vec4
.loop4:
    R4_S_ADD_CO_U32      22, 21, 20                 ; base + 4*stride
    R4_S_CMP_LT_U32      16, 22                     ; n_vec4 < base + 4*stride?
    R4_S_CBRANCH_SCC1    .tail

    R4_V_LSHLREV_B32_E32 2,  R_IMM(4), 1            ; v2  = off0 (bytes)
    R4_V_ADD_NC_U32_E32  3,  19, 2                  ; v3  = off1 = off0 + stride_bytes
    R4_V_ADD_NC_U32_E32  20, 19, 3                  ; v20 = off2 = off1 + stride_bytes
    R4_V_ADD_NC_U32_E32  21, 19, 20                 ; v21 = off3 = off2 + stride_bytes

    R4_GLOBAL_LOAD_B128  4,  2,  12, 0              ; v[4:7]   = src[off0]
    R4_GLOBAL_LOAD_B128  8,  3,  12, 0              ; v[8:11]  = src[off1]
    R4_GLOBAL_LOAD_B128  12, 20, 12, 0              ; v[12:15] = src[off2]
    R4_GLOBAL_LOAD_B128  16, 21, 12, 0              ; v[16:19] = src[off3]
    R4_S_WAIT_LOADCNT    3
    R4_COLL_GLOBAL_STORE_B128 2,  4,  14, 0         ; dst[off0] = v[4:7]
    R4_S_WAIT_LOADCNT    2
    R4_COLL_GLOBAL_STORE_B128 3,  8,  14, 0         ; dst[off1] = v[8:11]
    R4_S_WAIT_LOADCNT    1
    R4_COLL_GLOBAL_STORE_B128 20, 12, 14, 0         ; dst[off2] = v[12:15]
    R4_S_WAIT_LOADCNT    0
    R4_COLL_GLOBAL_STORE_B128 21, 16, 14, 0         ; dst[off3] = v[16:19]

    R4_V_ADD_NC_U32_E32  1, 20, 1                   ; v1 += 4 * stride_vec4
    R4_S_MOV_B32         21, 22
    R4_S_BRANCH          .loop4

.tail:
    ; Remainder iterations (0, 1, or partial 2nd stride)
    R4_S_CMP_GE_U32      21, 16
    R4_S_CBRANCH_SCC1    .done
    R4_V_CMP_GT_U32_E32  16, 1                      ; vcc = (n_vec4 > v1)
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tail_next
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1
    R4_GLOBAL_LOAD_B128  4, 2, 12, 0
    R4_S_WAIT_LOADCNT    0
    R4_COLL_GLOBAL_STORE_B128 2, 4, 14, 0
.tail_next:
    R4_S_MOV_B32         S_EXEC_LO, 23
    R4_V_ADD_NC_U32_E32  1, 17, 1
    R4_S_ADD_CO_U32      21, 21, 17
    R4_S_BRANCH          .tail

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
