; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; k_dsv41_embed_q4g64.asm - DeepSeek-V4.1 4-bit g64 affine embedding lookup.
; Dequantizes one row (U32 nibbles + BF16 scales/biases) into 4 HC streams
; and optional initial cpre={1,0,0,0}. ABI and grid: see dsv41_moe_abi.md.
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_moe_isa.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_x, s[6:7]=out_cpre, s[8:9]=emb_w, s[10:11]=scales
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=biases, s[14:15]=tok_id_ptr
    R4_S_LOAD_B64        16, 0, 48                  ; s16=tok_id, s17=H
    R4_S_WAIT_KMCNT      0

    ; Resolve token id from GPU pointer if non-null
    R4_S_OR_B32          18, 14, 15
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .have_tok
    R4_S_LOAD_B32        16, 14, 0
    R4_S_WAIT_KMCNT      0
.have_tok:

    ; Compute global word index: widx = wg_id * 64 + tid
    R4_S_LSHL_B32        18, 2, R_IMM(6)            ; wg_id * 64
    R4_V_ADD_NC_U32_E32  1, 18, 0                   ; v1 = widx (0..H/8-1)

    ; Optional initial cpre[4] = {1.0f, 0.0f, 0.0f, 0.0f} by global thread 0
    R4_S_OR_B32          19, 6, 7
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_cpre
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_cpre
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_F1
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_GLOBAL_STORE_B128 2, 4, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 20
.skip_cpre:

    ; Bounds check: widx < (H >> 3)
    R4_S_LSHR_B32        19, 17, R_IMM(3)           ; s19 = H / 8
    R4_V_CMP_GT_U32_E32  19, 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit

    ; Advance row pointers by tok_id * row_bytes (64-bit safe)
    ; emb_w row_bytes = (H / 8) * 4 = H >> 1
    R4_S_LSHR_B32        21, 17, R_IMM(1)
    R4_S_MUL_I32         22, 16, 21
    R4_S_MUL_HI_U32      23, 16, 21
    R4_S_ADD_CO_U32      8, 8, 22
    R4_S_ADD_CO_CI_U32   9, 9, 23

    ; scales/biases row_bytes = (H / 64) * 2 = H >> 5
    R4_S_LSHR_B32        21, 17, R_IMM(5)
    R4_S_MUL_I32         22, 16, 21
    R4_S_MUL_HI_U32      23, 16, 21
    R4_S_ADD_CO_U32      10, 10, 22
    R4_S_ADD_CO_CI_U32   11, 11, 23
    R4_S_ADD_CO_U32      12, 12, 22
    R4_S_ADD_CO_CI_U32   13, 13, 23

    ; Load packed U32 (8 nibbles) and group BF16 scale + bias
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = widx * 4
    R4_V_LSHRREV_B32_E32 3, R_IMM(3), 1             ; v3 = group = widx >> 3
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3             ; v3 = group * 2
    R4_GLOBAL_LOAD_B32   4, 2, 8, 0                 ; v4 = packed u32
    R4_GLOBAL_LOAD_U16   5, 3, 10, 0                ; v5 = scale bf16
    R4_GLOBAL_LOAD_U16   6, 3, 12, 0                ; v6 = bias bf16
    R4_S_WAIT_LOADCNT    0

    ; Convert BF16 scale/bias to F32
    R4_V_LSHLREV_B32_E32 5, R_IMM(16), 5            ; v5 = scale_f32
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 6            ; v6 = bias_f32

    ; Unpack 8 nibbles -> v8..v15 as float(nib) * scale + bias
%assign _k 0
%rep 8
    R4_V_BFE_U32         (8 + _k), R_VSRC(4), R_IMM(_k * 4), R_IMM(4)
    R4_V_CVT_F32_U32_E32 (8 + _k), R_VSRC(8 + _k)
    R4_V_MUL_F32_E32     (8 + _k), R_VSRC(8 + _k), 5
    R4_V_ADD_F32_E32     (8 + _k), R_VSRC(8 + _k), 6
%assign _k (_k + 1)
%endrep

    ; Store 8 f32s (32 bytes) to all 4 HC streams: stream_stride = H * 4
    R4_S_LSHL_B32        21, 17, R_IMM(2)           ; s21 = H * 4
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 1             ; v2 = widx * 32

    ; Stream 0
    R4_GLOBAL_STORE_B128 2, 8,  4, 0
    R4_GLOBAL_STORE_B128 2, 12, 4, 16
    ; Stream 1
    R4_S_ADD_CO_U32      4, 4, 21
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B128 2, 8,  4, 0
    R4_GLOBAL_STORE_B128 2, 12, 4, 16
    ; Stream 2
    R4_S_ADD_CO_U32      4, 4, 21
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B128 2, 8,  4, 0
    R4_GLOBAL_STORE_B128 2, 12, 4, 16
    ; Stream 3
    R4_S_ADD_CO_U32      4, 4, 21
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B128 2, 8,  4, 0
    R4_GLOBAL_STORE_B128 2, 12, 4, 16

.exit:
    R4_S_ENDPGM
