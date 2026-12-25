; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; ============================================================================
; serving/stq/k_stq_split_reduce.asm - RDNA4 (gfx1201) Vectorized Split-K /
; Split-U Partial Buffer Reducer (optional residual add)
;
; Sums n_splits contiguous f32 slices of length total_elems into out_f32:
;   out[i] = (flags & 1 ? out[i] : 0) + sum_{s=0..n_splits-1} partial[s*stride + i]
;
; Kernarg (40B):
;   +0x00: u64 out_f32            (f32[total_elems], 16B-aligned)
;   +0x08: u64 partial_f32        (f32[n_splits, ...], 16B-aligned per split)
;   +0x10: u32 total_elems        (multiple of 4)
;   +0x14: u32 n_splits           (>= 1)
;   +0x18: u32 split_stride_bytes (byte stride between splits)
;   +0x1C: u32 flags              (bit 0: 1 = accumulate into out_f32)
;   +0x20: u64 reserved
;
; Launch: block_x = 256, grid_x = ((total_elems + 1023) / 1024) * 256, lds = 0
; VGPRs: 16 (v0..v15)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2,  S_TTMP9                ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=partial, s8=total, s9=n_splits, s10=stride, s11=flags
    R4_S_WAIT_KMCNT      0

    ; elem_idx = (tgid * 256 + tid) * 4 -> v1; byte_off = elem_idx * 4 -> v2
    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1,  12, 0
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1
    R4_V_CMP_GT_U32_E32  8,  1                      ; total_elems > elem_idx
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2,  R_IMM(2), 1            ; byte_off = elem_idx * 4

    ; Initialize accumulator v4..v7 from out_f32 (if flags & 1) or zero
    R4_S_AND_B32         14, 11, R_IMM(1)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_init
    R4_V_MOV_B32_E32     4,  R_IMM(0)
    R4_V_MOV_B32_E32     5,  R_IMM(0)
    R4_V_MOV_B32_E32     6,  R_IMM(0)
    R4_V_MOV_B32_E32     7,  R_IMM(0)
    R4_S_BRANCH          .init_done
.load_init:
    R4_GLOBAL_LOAD_B128  4,  2, 4, 0
    R4_S_WAIT_LOADCNT    0
.init_done:

    R4_S_MOV_B32         15, R_IMM(0)               ; s = 0
.sp_loop:
    R4_S_CMP_LT_U32      15, 9
    R4_S_CBRANCH_SCC0    .sp_done
    R4_GLOBAL_LOAD_B128  8,  2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 10
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4,  R_VSRC(4), 8
    R4_V_ADD_F32_E32     5,  R_VSRC(5), 9
    R4_V_ADD_F32_E32     6,  R_VSRC(6), 10
    R4_V_ADD_F32_E32     7,  R_VSRC(7), 11
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .sp_loop

.sp_done:
    R4_GLOBAL_STORE_B128 2,  4, 4, 0

.done:
    R4_S_ENDPGM
