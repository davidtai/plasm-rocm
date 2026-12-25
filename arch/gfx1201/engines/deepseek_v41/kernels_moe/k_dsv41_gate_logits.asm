; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; k_dsv41_gate_logits.asm - DeepSeek-V4.1 router GEMV (BF16/F32 gate_w @ x).
; 1 WG (4 Wave32s) per expert row -> f32 logits[E]. ABI: see dsv41_moe_abi.md.
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_moe_isa.inc"

RDNA4_KERNEL_DESC 256, 40, 32, 20, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = expert e
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=x, s[8:9]=w, s10=E, s11=D
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = flags
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC0    .exit

    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..3)
    R4_V_READFIRSTLANE_B32 13, 2                    ; s13 = wave (0..3)

    R4_S_AND_B32         12, 12, R_IMM(1)           ; 0=bf16, 1=f32
    R4_S_LSHL_B32        14, 11, R_IMM(2)           ; s14 = D * 4 (x row bytes)

    ; Advance gate_w to row e: stride = D*2 (bf16) or D*4 (f32)
    R4_S_LSHL_B32        15, 11, R_IMM(1)           ; D * 2
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC1    .stride_ok
    R4_S_MOV_B32         15, 14                     ; D * 4
.stride_ok:
    R4_S_MUL_I32         16, 2, 15
    R4_S_MUL_HI_U32      17, 2, 15
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, 17

    R4_V_MOV_B32_E32     4, R_IMM(0)                ; acc = 0.0f
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16 (x byte off)
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 0             ; v5 = tid * 8  (bf16 byte off)
    R4_S_MOV_B32_LIT     18, 2048                   ; 128 * 16 (x step)
    R4_S_MOV_B32_LIT     19, 1024                   ; 128 * 8  (bf16 step)

.k_lp:
    R4_V_CMP_GT_U32_E32  14, 3
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .k_done
    R4_GLOBAL_LOAD_B128  8, 3, 6, 0                 ; x[k..k+3]
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ld_f32
    R4_GLOBAL_LOAD_B64   12, 5, 8, 0                ; 4 bf16 weights
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_LIT     15, 0xFFFF0000, 13         ; w3
    R4_V_LSHLREV_B32_E32 14, R_IMM(16),  13         ; w2
    R4_V_AND_B32_LIT     13, 0xFFFF0000, 12         ; w1
    R4_V_LSHLREV_B32_E32 12, R_IMM(16),  12         ; w0
    R4_S_BRANCH          .do_fma
.ld_f32:
    R4_GLOBAL_LOAD_B128  12, 3, 8, 0
    R4_S_WAIT_LOADCNT    0
.do_fma:
    R4_V_FMAC_F32_E32    4, R_VSRC(8),  12
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  13
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 15
    R4_V_ADD_NC_U32_E32  3, 18, 3
    R4_V_ADD_NC_U32_E32  5, 19, 5
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BRANCH          .k_lp

.k_done:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_WAVE32_SUM_F32    4, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_LSHL_B32        16, 13, R_IMM(2)           ; wave * 4
    R4_V_MOV_B32_E32     3, 16
    R4_DS_STORE_B32      3, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       8,  3, 0
    R4_DS_LOAD_B32       9,  3, 4
    R4_DS_LOAD_B32       10, 3, 8
    R4_DS_LOAD_B32       11, 3, 12
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     8, R_VSRC(8), 10
    R4_S_LSHL_B32        16, 2, R_IMM(2)            ; e * 4
    R4_V_MOV_B32_E32     3, 16
    R4_GLOBAL_STORE_B32  3, 8, 4, 0

.exit:
    R4_S_ENDPGM
