; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; k_dsv41_swiglu_clamp_add.asm - DeepSeek-V4.1 clamped SwiGLU & residual add.
; mode=0: silu(min(g, L)) * clip(u, -L, L); mode=1: a + b (in-place safe).
; ABI and grid: see dsv41_moe_abi.md.
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_moe_isa.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 20, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; wg_id
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=a, s[8:9]=b, s10=N, s11=mode
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = limit_bits
    R4_S_WAIT_KMCNT      0

    ; q = wg_id * 256 + tid (4 floats/thread)
    R4_S_LSHL_B32        13, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 13, 0                   ; v1 = q
    R4_S_LSHR_B32        13, 10, R_IMM(2)           ; N / 4
    R4_V_CMP_GT_U32_E32  13, 1
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1             ; q * 16
    R4_GLOBAL_LOAD_B128  4, 2, 6, 0                 ; a[0..3] (gate)
    R4_GLOBAL_LOAD_B128  8, 2, 8, 0                 ; b[0..3] (up)
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_EQ_U32      11, R_IMM(1)
    R4_S_CBRANCH_SCC1    .do_add

    ; Mode 0: Clamped SwiGLU
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_clamp
    R4_S_XOR_B32_LIT     15, 12, 0x80000000         ; s15 = -limit
%assign _k 0
%rep 4
    R4_V_MIN_NUM_F32_E32 (4 + _k), 12, (4 + _k)     ; g = min(g, limit)
    R4_V_MIN_NUM_F32_E32 (8 + _k), 12, (8 + _k)     ; u = min(u, limit)
    R4_V_MAX_NUM_F32_E32 (8 + _k), 15, (8 + _k)     ; u = max(u, -limit)
%assign _k (_k + 1)
%endrep

.no_clamp:
    R4_S_MOV_B32_LIT     16, 0xBFB8AA3B             ; -log2(e)
%assign _k 0
%rep 4
    R4_V_MUL_F32_E32     12, 16, (4 + _k)           ; -g * log2(e)
    R4_V_EXP_F32_E32     12, R_VSRC(12)             ; exp(-g)
    R4_V_ADD_F32_E32     12, R_F1, 12               ; 1 + exp(-g)
    R4_V_RCP_F32_E32     13, R_VSRC(12)             ; sigmoid(g)
    R4_V_MUL_F32_E32     (4 + _k), R_VSRC(4 + _k), 13 ; g * sigmoid(g)
    R4_V_MUL_F32_E32     (4 + _k), R_VSRC(4 + _k), (8 + _k) ; * u
%assign _k (_k + 1)
%endrep
    R4_GLOBAL_STORE_B128 2, 4, 4, 0
    R4_S_BRANCH          .exit

.do_add:
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11
    R4_GLOBAL_STORE_B128 2, 4, 4, 0

.exit:
    R4_S_ENDPGM
