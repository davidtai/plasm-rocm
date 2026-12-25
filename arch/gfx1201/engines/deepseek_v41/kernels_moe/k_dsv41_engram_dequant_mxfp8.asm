; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; k_dsv41_engram_dequant_mxfp8.asm - DeepSeek-V4.1 Engram MXFP8 dequant.
; Pure bitwise FP8 E4M3FN + UE8M0 decode -> f32[n_elems] (24x256 = 6144).
; ABI and grid: see dsv41_moe_abi.md.
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_moe_isa.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 20, 0, 0x80
times (256 - 64) db 0

; Decode one FP8 E4M3FN byte in v_code -> f32 in v_dst, multiplied by v_scale.
; Clobbers v12..v16.
%macro DECODE_E4M3_SCALED 3         ; v_dst, v_code, v_scale
    ; s = (code >> 7) << 31
    R4_V_AND_B32_LIT     12, 0x00000080, %2
    R4_V_LSHLREV_B32_E32 12, R_IMM(24), 12          ; v12 = sign << 31
    ; e = (code >> 3) & 15, m = code & 7
    R4_V_BFE_U32         13, R_VSRC(%2), R_IMM(3), R_IMM(4) ; v13 = e
    R4_V_AND_B32_E32     14, R_IMM(7), %2           ; v14 = m

    ; Normal path: ((e + 120) << 23) | (m << 20)
    R4_V_ADD_NC_U32_E32  15, 16, 13                 ; s16 = 120
    R4_V_LSHLREV_B32_E32 15, R_IMM(23), 15
    R4_V_LSHLREV_B32_E32 16, R_IMM(20), 14
    R4_V_OR_B32_E32      15, R_VSRC(15), 16         ; v15 = normal magnitude bits

    ; Subnormal path (e == 0): float(m) * 2^-9 (0x3B000000)
    R4_V_CVT_F32_U32_E32 16, R_VSRC(14)
    R4_V_MUL_F32_E32     16, 17, 16                 ; s17 = 0x3B000000 (2^-9)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 16

    ; NaN path ((code & 0x7F) == 0x7F): 0x7FC00000
    R4_V_AND_B32_LIT     16, 0x0000007F, %2
    R4_V_CMP_EQ_U32_E32  18, 16                     ; s18 = 0x7F
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 19         ; v19 = 0x7FC00000

    ; Apply sign and multiply by UE8M0 scale
    R4_V_OR_B32_E32      %1, R_VSRC(15), 12
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), %3
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; wg_id
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=w, s[8:9]=s, s10=n_elems
    R4_S_WAIT_KMCNT      0

    ; q = wg_id * 256 + tid (each thread decodes 4 consecutive elements)
    R4_S_LSHL_B32        11, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 11, 0                   ; v1 = q
    R4_S_LSHR_B32        11, 10, R_IMM(2)           ; s11 = n_elems / 4
    R4_V_CMP_GT_U32_E32  11, 1
    R4_S_AND_SAVEEXEC_B32 12, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit

    ; Constants
    R4_S_MOV_B32_LIT     16, 120
    R4_S_MOV_B32_LIT     17, 0x3B000000             ; 2^-9
    R4_S_MOV_B32_LIT     18, 0x7F
    R4_V_MOV_B32_LIT     19, 0x7FC00000             ; qNaN

    ; Load 4 FP8 bytes (u32 at q*4) and 1 UE8M0 scale byte (at q >> 3)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = q * 4
    R4_V_LSHRREV_B32_E32 3, R_IMM(3), 1             ; v3 = q >> 3 (group of 32)
    R4_GLOBAL_LOAD_B32   4, 2, 6, 0                 ; v4 = 4x e4m3fn
    R4_GLOBAL_LOAD_U8    5, 3, 8, 0                 ; v5 = ue8m0 scale byte
    R4_S_WAIT_LOADCNT    0

    ; Convert UE8M0 scale byte -> f32:
    ;   sb in 1..254 -> sb << 23
    ;   sb == 0      -> 0x00400000 (2^-127)
    ;   sb == 255    -> 0x7FC00000 (qNaN)
    R4_V_LSHLREV_B32_E32 6, R_IMM(23), 5
    R4_V_MOV_B32_LIT     7, 0x00400000
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7
    R4_S_MOV_B32_LIT     13, 255
    R4_V_CMP_EQ_U32_E32  13, 5
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 19           ; v6 = scale_f32

    ; Unpack & decode 4 bytes -> v8..v11
    R4_V_AND_B32_LIT     7, 0x000000FF, 4
    DECODE_E4M3_SCALED   8, 7, 6
    R4_V_BFE_U32         7, R_VSRC(4), R_IMM(8),  R_IMM(8)
    DECODE_E4M3_SCALED   9, 7, 6
    R4_V_BFE_U32         7, R_VSRC(4), R_IMM(16), R_IMM(8)
    DECODE_E4M3_SCALED   10, 7, 6
    R4_V_LSHRREV_B32_E32 7, R_IMM(24), 4
    DECODE_E4M3_SCALED   11, 7, 6

    ; Store 4 f32 outputs (q * 16)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1
    R4_GLOBAL_STORE_B128 2, 8, 4, 0

.exit:
    R4_S_ENDPGM
