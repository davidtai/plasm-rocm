; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_df2_concat_q8.asm
; Concatenates 4 target taps [4, 1024, 2304] F32 into Q8_1 [B, 288] for fc.
;
; 288 Q8_1 blocks per token across 36 workgroups of 8 waves (block_x = 256).
;
; Kernarg (32B):
;   +0x00: u64 out_q8      (Q8_1[B, 288], row stride 11520 B)
;   +0x08: u64 taps        (F32[4, 1024, 2304], row stride 9216 B)
;   +0x10: u32 B           (1..1024)
;   +0x14: u32 tap_stride  (bytes between tap planes; 0 defaults to 0x900000)
;   +0x18: u64 row_idx_ptr (optional U32[B] gather map into taps; 0 = identity)
; Launch: block_x = 256, grid_x = B * 36 * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0 .. B*36 - 1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=taps, s8=B, s9=tap_stride, s[10:11]=row_idx_ptr
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         18, 10                     ; s[18:19] = row_idx_ptr
    R4_S_MOV_B32         19, 11

    ; Exact divmod by 36 for B <= 1024: tok = ((tgid >> 2) * 116509) >> 20
    R4_S_LSHR_B32        10, 2, R_IMM(2)
    R4_S_MOV_B32_LIT     11, 116509
    R4_S_MUL_I32         10, 10, 11
    R4_S_LSHR_B32        10, 10, R_IMM(20)          ; s10 = tok
    R4_S_CMP_LT_U32      10, 8
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:
    R4_S_MUL_I32         11, 10, R_IMM(36)
    R4_S_SUB_CO_U32      11, 2, 11                  ; s11 = wg_in_tok (0..35)

    ; blk = wg_in_tok * 8 + wave_id (0..287)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 12, 1
    R4_S_LSHL_B32        11, 11, R_IMM(3)
    R4_S_ADD_CO_U32      11, 11, 12                 ; s11 = blk (0..287)

    ; Default tap_stride = 0x900000 (1024 * 2304 * 4) if 0
    R4_S_CMP_EQ_U32      9, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ts_ok
    R4_S_MOV_B32_LIT     9, 0x900000
.ts_ok:

    ; out_q8 += tok * 11520
    R4_S_MOV_B32_LIT     12, 11520
    R4_S_MUL_I32         12, 10, 12
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Optional gather: src_tok = row_idx_ptr ? row_idx_ptr[tok] : tok
    R4_S_OR_B32          12, 18, 19
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC1    .src_tok_ok
    R4_S_LSHL_B32        12, 10, R_IMM(2)
    R4_S_ADD_CO_U32      18, 18, 12
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LOAD_B32        10, 18, 0
    R4_S_WAIT_KMCNT      0
.src_tok_ok:

    ; tap_idx = (blk * 911) >> 16 (exact for blk in 0..287); sub_blk = blk - tap_idx * 72
    R4_S_MOV_B32_LIT     12, 911
    R4_S_MUL_I32         12, 11, 12
    R4_S_LSHR_B32        12, 12, R_IMM(16)          ; s12 = tap_idx (0..3)
    R4_S_MOV_B32_LIT     13, 72
    R4_S_MUL_I32         13, 12, 13
    R4_S_SUB_CO_U32      13, 11, 13                 ; s13 = sub_blk (0..71)

    ; taps += tap_idx * tap_stride + tok * 9216 + sub_blk * 128
    R4_S_MUL_I32         14, 12, 9
    R4_S_MOV_B32_LIT     15, 9216
    R4_S_MUL_I32         15, 10, 15
    R4_S_ADD_CO_U32      14, 14, 15
    R4_S_LSHL_B32        15, 13, R_IMM(7)
    R4_S_ADD_CO_U32      14, 14, 15
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_AND_B32_E32     4, R_IMM(31), 0            ; v4 = lane (0..31)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 4             ; v1 = lane * 4
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0
    R4_S_WAIT_LOADCNT    0

    ; gid = blk * 32 + lane -> v3
    R4_S_LSHL_B32        14, 11, R_IMM(5)
    R4_V_ADD_NC_U32_E32  3, 14, 4
    WAVE32_QUANT_Q8_1    2, 3, 4, 6, 16
    R4_S_ENDPGM
