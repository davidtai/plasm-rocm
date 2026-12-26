; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_df2_swiglu_q8.asm
; Fused SwiGLU(6912) + Q8_1 quantization for Inkling-2-Mini DFlash-2 FFN.
;
; 216 Q8_1 blocks per token across 27 workgroups of 8 waves (block_x = 256).
; For tok = 0..B-1 and blk = 0..215:
;   val = silu(ffn_gu[tok, blk*32 + lane]) * ffn_gu[tok, 6912 + blk*32 + lane]
;   stores 40-byte Q8_1 block at out_q8[tok, blk * 40].
;
; Kernarg (16B):
;   +0x00: u64 out_q8  (Q8_1[B, 216], stride 8640 B)
;   +0x08: u64 ffn_gu  (F32[B, 13824], gate at +0, up at +27648, stride 55296 B)
; Launch: block_x = 256, grid_x = B * 27 * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 16, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0 .. B*27 - 1)
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=ffn_gu

    ; Exact divmod by 27 for B <= 512: tok = (tgid * 38837) >> 20
    R4_S_MOV_B32_LIT     12, 38837
    R4_S_MUL_I32         10, 2, 12
    R4_S_LSHR_B32        10, 10, R_IMM(20)          ; s10 = tok
    R4_S_MUL_I32         12, 10, R_IMM(27)
    R4_S_SUB_CO_U32      11, 2, 12                  ; s11 = wg_in_tok (0..26)

    ; blk = wg_in_tok * 8 + wave_id (0..215)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 13, 1
    R4_S_LSHL_B32        11, 11, R_IMM(3)
    R4_S_ADD_CO_U32      11, 11, 13                 ; s11 = blk (0..215)

    R4_S_WAIT_KMCNT      0

    ; out_q8 += tok * 8640
    R4_S_MOV_B32_LIT     12, 8640
    R4_S_MUL_I32         12, 10, 12
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; gate = ffn_gu + tok * 55296 + blk * 128; up = gate + 27648
    R4_S_MOV_B32_LIT     12, 55296
    R4_S_MUL_I32         12, 10, 12
    R4_S_LSHL_B32        13, 11, R_IMM(7)
    R4_S_ADD_CO_U32      12, 12, 13
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     12, 27648
    R4_S_ADD_CO_U32      8, 6, 12
    R4_S_ADD_CO_CI_U32   9, 7, R_IMM(0)

    R4_V_AND_B32_E32     5, R_IMM(31), 0            ; v5 = lane (0..31)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 5             ; v1 = lane * 4
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0                 ; v2 = gate
    R4_GLOBAL_LOAD_B32   3, 1, 8, 0                 ; v3 = up
    R4_S_WAIT_LOADCNT    0

    ; val = (gate * sigmoid(gate)) * up
    R4_V_MUL_F32_LIT     4, 0xBFB8AA3B, 2           ; -gate * log2(e)
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_RCP_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4
    R4_V_MUL_F32_E32     2, R_VSRC(2), 3

    ; gid = blk * 32 + lane -> v5
    R4_S_LSHL_B32        12, 11, R_IMM(5)
    R4_V_ADD_NC_U32_E32  5, 12, 5
    WAVE32_QUANT_Q8_1    2, 5, 4, 6, 14

    R4_S_ENDPGM
