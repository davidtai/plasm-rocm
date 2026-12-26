; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_argmax_partials.asm
; RDNA4 (gfx1201) 8-Wave Argmax Partials Reduction for B tokens.
; Reduces n_chunks (p_val, p_idx) pairs per token into out_tok[b], out_val[b].
; Ties break to lowest token id.
;
; Kernarg (40B):
;   +0x00 u64 out_tok  (U32[B])
;   +0x08 u64 out_val  (F32[B])
;   +0x10 u64 p_val    (F32[B, n_chunks])
;   +0x18 u64 p_idx    (U32[B, n_chunks])
;   +0x20 u32 B
;   +0x24 u32 n_chunks (1563)
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 2048
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 40, 2048, 16, 0, 0x80
times (256 - 64) db 0

; Compare (v1, v2) against candidate (v5, v6); replace when v5 > v1 or (v5 == v1 && v6 < v2).
%macro ARGMAX_MERGE 0
    R4_V_CMP_LT_F32_E32  R_VSRC(1), 5               ; v1 < v5 (ordered)
    R4_S_MOV_B32         15, S_VCC_LO
    R4_V_CMP_EQ_F32_E32  R_VSRC(1), 5               ; v1 == v5 (ordered; false on NaN)
    R4_S_MOV_B32         16, S_VCC_LO
    R4_V_CMP_GT_U32_E32  R_VSRC(2), 6               ; v2 > v6
    R4_S_AND_B32         16, S_VCC_LO, 16           ; (v1 == v5) && (v6 < v2)
    R4_S_OR_B32          S_VCC_LO, 15, 16
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 6
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_tok, s[6:7]=out_val, s[8:9]=p_val, s[10:11]=p_idx
    R4_S_LOAD_B64        12, 0, 32                  ; s12=B, s13=n_chunks
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC0    .done

    ; Offset p_val, p_idx by tok * n_chunks * 4; out_tok, out_val by tok * 4
    R4_S_MUL_I32         14, 2, 13
    R4_S_LSHL_B32        14, 14, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 14
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_LSHL_B32        14, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_MOV_B32_LIT     1, 0xF149F2CA              ; best_val = -1e30f
    R4_V_MOV_B32_LIT     2, 0xFFFFFFFF              ; best_id
    R4_V_MOV_B32_E32     3, R_VSRC(0)               ; idx = tid
    R4_S_MOV_B32_LIT     17, 256

.scan_lp:
    R4_V_CMP_GT_U32_E32  13, 3                      ; n_chunks > idx
    R4_S_CBRANCH_VCCZ    .wave_red
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 8, 0
    R4_GLOBAL_LOAD_B32   6, 4, 10, 0
    R4_S_WAIT_LOADCNT    0
    ARGMAX_MERGE
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_V_ADD_NC_U32_E32  3, 17, 3
    R4_S_BRANCH          .scan_lp

.wave_red:
    R4_V_AND_B32_E32     7, R_IMM(31), 0            ; v7 = lane (0..31)
    R4_V_LSHRREV_B32_E32 8, R_IMM(5), 0             ; v8 = wave_id (0..7)

%assign _stride 16
%rep 5
    R4_V_XOR_B32_E32     4, R_IMM(_stride), 7
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_BPERMUTE_B32   5, 4, 1
    R4_DS_BPERMUTE_B32   6, 4, 2
    R4_S_WAIT_DSCNT      0
    ARGMAX_MERGE
%assign _stride (_stride >> 1)
%endrep

    ; Lane 0 of each wave writes (v1, v2) to LDS[wave_id*4] and LDS[32 + wave_id*4]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 8
    R4_DS_STORE_B32      4, 1, 0
    R4_DS_STORE_B32      4, 2, 32
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER

    ; Wave 0 lanes 0..7 reduce the 8 wave winners
    R4_V_CMP_GT_U32_E32  R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_MOV_B32_LIT     1, 0xF149F2CA
    R4_V_MOV_B32_LIT     2, 0xFFFFFFFF
    R4_V_CMP_GT_U32_E32  R_IMM(8), 7
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 7
    R4_DS_LOAD_B32       1, 4, 0
    R4_DS_LOAD_B32       2, 4, 32
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 18

%assign _stride 4
%rep 3
    R4_V_XOR_B32_E32     4, R_IMM(_stride), 7
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_BPERMUTE_B32   5, 4, 1
    R4_DS_BPERMUTE_B32   6, 4, 2
    R4_S_WAIT_DSCNT      0
    ARGMAX_MERGE
%assign _stride (_stride >> 1)
%endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_GLOBAL_STORE_B32  4, 2, 4, 0
    R4_GLOBAL_STORE_B32  4, 1, 6, 0

.done:
    R4_S_ENDPGM
