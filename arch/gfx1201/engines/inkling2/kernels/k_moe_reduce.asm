; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_moe_reduce.asm
; RDNA4 (gfx1201) Deterministic Top-8 MoE Partial Sum Reduction.
; Sums part_f32[tok, slot = 0..7, col] in fixed slot order into out_f32[tok, col],
; with optional fused residual add (flags & 1: out_f32[tok, col] += sum).
;
; Kernarg (24B):
;   +0x00 u64 out_f32  (F32[B, 2304])
;   +0x08 u64 part_f32 (F32[B, 8, 2304])
;   +0x10 u32 B
;   +0x14 u32 flags    (bit 0: accum_add)
; Launch: block_x = 256, grid_x = B * 9 * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 24, 0, 16, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tok * 9 + blk
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out_f32, s[6:7]=part_f32
    R4_S_LOAD_B64        8, 0, 16                   ; s8 = B, s9 = flags
    R4_S_WAIT_KMCNT      0

    ; Exact integer divmod by 9: s10 = tok, s11 = blk (0..8)
    R4_S_MOV_B32         13, R_IMM(9)
    R4_V_CVT_F32_U32_E32 1, 13
    R4_V_RCP_F32_E32     1, R_VSRC(1)
    R4_V_CVT_F32_U32_E32 2, 2
    R4_V_MUL_F32_E32     1, R_VSRC(2), 1
    R4_V_CVT_I32_F32_E32 1, R_VSRC(1)
    R4_V_READFIRSTLANE_B32 10, 1
    R4_S_MUL_I32         12, 10, R_IMM(9)
.div_hi:
    R4_S_CMP_GE_U32      2, 12
    R4_S_CBRANCH_SCC1    .div_hi_ok
    R4_S_SUB_CO_U32      10, 10, R_IMM(1)
    R4_S_SUB_CO_U32      12, 12, R_IMM(9)
    R4_S_BRANCH          .div_hi
.div_hi_ok:
    R4_S_SUB_CO_U32      11, 2, 12
.div_lo:
    R4_S_CMP_LT_U32      11, R_IMM(9)
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_ADD_CO_U32      10, 10, R_IMM(1)
    R4_S_SUB_CO_U32      11, 11, R_IMM(9)
    R4_S_BRANCH          .div_lo
.div_done:

    R4_S_CMP_LT_U32      10, 8
    R4_S_CBRANCH_SCC0    .done

    ; out_f32 += tok * 9216; part_f32 += tok * 73728
    R4_S_MOV_B32_LIT     12, 9216
    R4_S_MUL_I32         14, 10, 12
    R4_S_MUL_HI_U32      15, 10, 12
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, 15

    R4_S_MOV_B32_LIT     13, 73728
    R4_S_MUL_I32         14, 10, 13
    R4_S_MUL_HI_U32      15, 10, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, 15

    ; v1 = (blk * 256 + tid) * 4
    R4_S_LSHL_B32        11, 11, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 11, 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1

    R4_GLOBAL_LOAD_B32   2, 1, 6, 0
    R4_GLOBAL_LOAD_B32   3, 1, 6, 9216
    R4_GLOBAL_LOAD_B32   4, 1, 6, 18432
    R4_GLOBAL_LOAD_B32   5, 1, 6, 27648
    R4_GLOBAL_LOAD_B32   6, 1, 6, 36864
    R4_GLOBAL_LOAD_B32   7, 1, 6, 46080
    R4_GLOBAL_LOAD_B32   8, 1, 6, 55296
    R4_GLOBAL_LOAD_B32   9, 1, 6, 64512
    R4_COLL_S_BITCMP1_B32 9, R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_acc_ld
    R4_GLOBAL_LOAD_B32   10, 1, 4, 0
.no_acc_ld:
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     2, R_VSRC(2), 5
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6
    R4_V_ADD_F32_E32     2, R_VSRC(2), 7
    R4_V_ADD_F32_E32     2, R_VSRC(2), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 9

    R4_COLL_S_BITCMP1_B32 9, R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_acc_add
    R4_V_ADD_F32_E32     2, R_VSRC(2), 10
.no_acc_add:
    R4_GLOBAL_STORE_B32  1, 2, 4, 0

.done:
    R4_S_ENDPGM
