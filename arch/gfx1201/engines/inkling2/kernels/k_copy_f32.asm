; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_copy_f32.asm
; Elementwise F32 VRAM copy for Inkling-2-Mini.
;
; Kernarg (24B):
;   +0x00 u64 dst
;   +0x08 u64 src
;   +0x10 u32 N
;   +0x14 u32 pad
; Launch: block_x = 256, grid_x = ceil(N / 256) * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 24, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=dst, s[6:7]=src
    R4_S_LOAD_B32        8, 0, 16                   ; s8 = N
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        10, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 10, 0                   ; idx = tgid * 256 + tid
    R4_V_CMP_GT_U32_E32  8, 1                       ; N > idx
    R4_S_AND_SAVEEXEC_B32 12, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; idx * 4
    R4_GLOBAL_LOAD_B32   4, 2, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  2, 4, 4, 0
.done:
    R4_S_ENDPGM
