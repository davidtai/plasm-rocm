; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_df2_dyn_conv_q8.asm
; Inkling-2-Mini DFlash-2 dynamic 2-tap grouped conv (D=2304, group=16, 144 groups)
; with optional residual add, F32 store, and Q8_1 output.
;
; For t in 0..B-1, c in 0..2303, g = c >> 4 (0..143):
;   y[t, c] = (base[side, 0, c] + dyn[t, side, 0, g]) * x[t, c]
;           + (t > 0 ? (base[side, 1, c] + dyn[t, side, 1, g]) * x[t-1, c] : 0)
;           + (res != 0 ? res[t, c] : 0)
;
; Strides:
;   x / out_f32 / res: row = 9216 B (2304 * 4)
;   base [2304, 2, 2]: tap = 9216 B, side = 18432 B
;   dyn  [144, 2, 2, B]: tap = 576 B, side = 1152 B, tok = 2304 B
;   out_q8: row = 2880 B (72 * 40)
;
; Kernarg (56B):
;   +0x00: u64 out_f32   (0 skips F32 store)
;   +0x08: u64 x
;   +0x10: u64 dyn
;   +0x18: u64 base
;   +0x20: u64 res       (0 skips residual add)
;   +0x28: u64 out_q8    (0 skips Q8_1 store)
;   +0x30: u32 side      (0 or 1)
;   +0x34: u32 B         (1..512)
; Launch: block_x = 256, grid_x = B * 9 * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 56, 0, 28, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0 .. B*9 - 1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_f32, s[6:7]=x, s[8:9]=dyn, s[10:11]=base
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=res, s[14:15]=out_q8, s16=side, s17=B
    R4_S_WAIT_KMCNT      0

    ; Exact divmod by 9 for B <= 512: t = (tgid * 116509) >> 20
    R4_S_MOV_B32_LIT     20, 116509
    R4_S_MUL_I32         28, 2, 20
    R4_S_LSHR_B32        28, 28, R_IMM(20)          ; s28 = t (0..B-1)
    R4_S_CMP_LT_U32      28, 17
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:
    R4_S_MUL_I32         20, 28, R_IMM(9)
    R4_S_SUB_CO_U32      29, 2, 20                  ; s29 = wg_in_tok (0..8)

    ; blk = wg_in_tok * 8 + wave_id (0..71)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 20, 1
    R4_S_LSHL_B32        29, 29, R_IMM(3)
    R4_S_ADD_CO_U32      29, 29, 20                 ; s29 = blk (0..71)

    ; lane = tid & 31 -> v3; c = blk * 32 + lane -> v1; c * 4 -> v2; g * 4 -> v4
    R4_V_AND_B32_E32     3, R_IMM(31), 0
    R4_S_LSHL_B32        20, 29, R_IMM(5)
    R4_V_ADD_NC_U32_E32  1, 20, 3                   ; v1 = c (0..2303)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = c * 4
    R4_V_LSHRREV_B32_E32 4, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = g * 4

    ; row_off = t * 9216 -> s20
    R4_S_MOV_B32_LIT     21, 9216
    R4_S_MUL_I32         20, 28, 21

    ; base_side = base + side * 18432
    R4_S_MOV_B32_LIT     21, 18432
    R4_S_MUL_I32         21, 16, 21
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; dyn_t_side = dyn + t * 2304 + side * 1152
    R4_S_MOV_B32_LIT     21, 2304
    R4_S_MUL_I32         21, 28, 21
    R4_S_MOV_B32_LIT     22, 1152
    R4_S_MUL_I32         22, 16, 22
    R4_S_ADD_CO_U32      21, 21, 22
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; x_t = x + row_off -> s[22:23]
    R4_S_ADD_CO_U32      22, 6, 20
    R4_S_ADD_CO_CI_U32   23, 7, R_IMM(0)

    ; Tap 0: x[t, c], base[side, 0, c], dyn[t, side, 0, g]
    R4_GLOBAL_LOAD_B32   5, 2, 22, 0
    R4_GLOBAL_LOAD_B32   6, 2, 10, 0
    R4_GLOBAL_LOAD_B32   7, 4, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_MUL_F32_E32     5, R_VSRC(5), 6            ; v5 = acc

    ; Tap 1 if (t & 7) > 0 (supports batched M x 8-token DFlash-2 blocks); keep s20 = row_off
    R4_S_AND_B32         21, 28, R_IMM(7)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_tap1

    R4_S_MOV_B32_LIT     21, 9216
    R4_S_SUB_CO_U32      24, 20, 21                 ; (t - 1) * 9216
    R4_S_ADD_CO_U32      24, 6, 24
    R4_S_ADD_CO_CI_U32   25, 7, R_IMM(0)            ; x_{t-1}

    ; base_side_tap1 = base_side + 9216 -> s[26:27]
    R4_S_ADD_CO_U32      26, 10, 21
    R4_S_ADD_CO_CI_U32   27, 11, R_IMM(0)

    R4_GLOBAL_LOAD_B32   6, 2, 24, 0                ; x[t-1, c]
    R4_GLOBAL_LOAD_B32   7, 2, 26, 0                ; base[side, 1, c]
    R4_GLOBAL_LOAD_B32   8, 4, 8, 576               ; dyn[t, side, 1, g]
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     7, R_VSRC(7), 8
    R4_V_FMAC_F32_E32    5, R_VSRC(6), 7

.skip_tap1:
    ; Optional residual add
    R4_S_OR_B32          21, 12, 13
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_res
    R4_S_ADD_CO_U32      12, 12, 20
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B32   6, 2, 12, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 6

.skip_res:
    ; Optional F32 store
    R4_S_OR_B32          21, 4, 5
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_f32
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 5, 4, 0

.skip_f32:
    ; Optional Q8_1 store (out_q8 += t * 2880, gid = c)
    R4_S_OR_B32          21, 14, 15
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_S_MOV_B32_LIT     21, 2880
    R4_S_MUL_I32         21, 28, 21
    R4_S_ADD_CO_U32      14, 14, 21
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    WAVE32_QUANT_Q8_1    5, 1, 14, 6, 22

.done:
    R4_S_ENDPGM
