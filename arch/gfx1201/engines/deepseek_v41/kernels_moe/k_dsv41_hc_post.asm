; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; k_dsv41_hc_post.asm - DeepSeek-V4.1 4-stream Hyper-Connections post-sublayer.
; Computes out[k, c] = post[k] * y[c] + sum_j comb[j, k] * x[j, c] (in-place
; safe). ABI and grid: see dsv41_moe_abi.md.
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_moe_isa.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=in_x, s[8:9]=y, s[10:11]=post
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=comb, s14=D
    R4_S_WAIT_KMCNT      0

    ; Global quad index: q = wg_id * 256 + tid; c0 = q * 4
    R4_S_LSHL_B32        15, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 15, 0                   ; v1 = q
    R4_S_LSHR_B32        15, 14, R_IMM(2)           ; s15 = D / 4
    R4_V_CMP_GT_U32_E32  15, 1
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit

    ; Scalar-load post[0..3] -> s[20:23] and comb[0..15] -> s[24:39]
    R4_S_LOAD_B128       20, 10, 0                  ; post[0..3]
    R4_S_LOAD_B128       24, 12, 0                  ; comb[0, 0..3]
    R4_S_LOAD_B128       28, 12, 16                 ; comb[1, 0..3]
    R4_S_LOAD_B128       32, 12, 32                 ; comb[2, 0..3]
    R4_S_LOAD_B128       36, 12, 48                 ; comb[3, 0..3]

    ; Compute stream base pointers for in_x: stream stride = D * 4
    R4_S_LSHL_B32        17, 14, R_IMM(2)           ; s17 = D * 4
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1             ; v2 = q * 16 (byte offset in stream)

    ; Load y[c0..c0+3] -> v4..v7, x[0..3, c0..c0+3] -> v8..v23
    R4_GLOBAL_LOAD_B128  4,  2, 8, 0                ; y
    R4_GLOBAL_LOAD_B128  8,  2, 6, 0                ; x[0]
    R4_S_ADD_CO_U32      6,  6, 17
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  12, 2, 6, 0                ; x[1]
    R4_S_ADD_CO_U32      6,  6, 17
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  16, 2, 6, 0                ; x[2]
    R4_S_ADD_CO_U32      6,  6, 17
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  20, 2, 6, 0                ; x[3]
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    ; Output stream k = 0..3: o = post[k]*y + sum_j comb[j, k]*x[j]
%assign _k 0
%rep 4
    R4_V_MUL_F32_E32     24, (20 + _k), 4
    R4_V_MUL_F32_E32     25, (20 + _k), 5
    R4_V_MUL_F32_E32     26, (20 + _k), 6
    R4_V_MUL_F32_E32     27, (20 + _k), 7
    R4_V_FMAC_F32_E32    24, (24 + _k), 8
    R4_V_FMAC_F32_E32    25, (24 + _k), 9
    R4_V_FMAC_F32_E32    26, (24 + _k), 10
    R4_V_FMAC_F32_E32    27, (24 + _k), 11
    R4_V_FMAC_F32_E32    24, (28 + _k), 12
    R4_V_FMAC_F32_E32    25, (28 + _k), 13
    R4_V_FMAC_F32_E32    26, (28 + _k), 14
    R4_V_FMAC_F32_E32    27, (28 + _k), 15
    R4_V_FMAC_F32_E32    24, (32 + _k), 16
    R4_V_FMAC_F32_E32    25, (32 + _k), 17
    R4_V_FMAC_F32_E32    26, (32 + _k), 18
    R4_V_FMAC_F32_E32    27, (32 + _k), 19
    R4_V_FMAC_F32_E32    24, (36 + _k), 20
    R4_V_FMAC_F32_E32    25, (36 + _k), 21
    R4_V_FMAC_F32_E32    26, (36 + _k), 22
    R4_V_FMAC_F32_E32    27, (36 + _k), 23
    R4_GLOBAL_STORE_B128 2, 24, 4, 0
%if _k < 3
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
%endif
%assign _k (_k + 1)
%endrep

.exit:
    R4_S_ENDPGM
