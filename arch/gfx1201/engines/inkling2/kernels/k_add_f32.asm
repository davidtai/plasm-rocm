; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_add_f32.asm
; Elementwise F32 vector add: dst[i] = a[i] + b[i] for i in 0..N-1.
;
; Kernarg (32B):
;   +0x00: u64 dst
;   +0x08: u64 a
;   +0x10: u64 b
;   +0x18: u32 N
;   +0x1C: u32 pad
; Launch: block_x = 256, grid_x = ((N + 255) & ~255), lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s4:5=dst, s6:7=a, s8:9=b, s10=N
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        2, 2, R_IMM(8)             ; tgid * 256
    R4_V_ADD_NC_U32_E32  1, 2, 0                    ; idx = tgid * 256 + tid
    R4_V_CMP_GT_U32_E32  10, 1                      ; N > idx
    R4_S_AND_SAVEEXEC_B32 12, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; idx * 4
    R4_GLOBAL_LOAD_B32   3, 2, 6, 0
    R4_GLOBAL_LOAD_B32   4, 2, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     3, R_VSRC(3), 4
    R4_GLOBAL_STORE_B32  2, 3, 4, 0

.done:
    R4_S_ENDPGM
