; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_lmhead_q8_full.asm
; RDNA4 (gfx1201) 4-Wave Q8_0 x Q8_1 LM Head + Partial Argmax (200058 vocab).
; Evaluates 128 vocab rows per WG (32 rows/wave), K = 2304 (72 Q8_0 blocks),
; B = 1..16 (up to 8 tokens/pass), optional 30 * tanh(x / 30) softcap (flags&1),
; optional full logits output (stride 200064 * 4 B/token), and chunk argmax.
;
; Kernarg (56B):
;   +0x00 u64 p_val      (F32[B, 1563])
;   +0x08 u64 p_idx      (U32[B, 1563])
;   +0x10 u64 logits_out (F32[B, 200064] or 0)
;   +0x18 u64 W_q8_0     (Q8_0[200058, 2304], row_bytes = 2448)
;   +0x20 u64 x_q8_1     (Q8_1[B, 72], tok_stride = 2880)
;   +0x28 u32 B          (1..16)
;   +0x2C u32 flags      (bit 0: softcap30)
; Launch: block_x = 128, grid_x = 1563 * 128, lds_bytes = 2048
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 56, 2048, 48, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro LM_Q8_DOT32 4                ; acc_v, dx_v, qxlo_base, qxhi_base
    R4_V_DOT4_I32_I8     44, R_VSRC(16), R_VSRC(%3 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     44, R_VSRC(17), R_VSRC(%3 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(18), R_VSRC(%3 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(19), R_VSRC(%3 + 3), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(20), R_VSRC(%4 + 0), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(21), R_VSRC(%4 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(22), R_VSRC(%4 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(23), R_VSRC(%4 + 3), R_VSRC(44)
    R4_V_CVT_F32_I32_E32 44, R_VSRC(44)
    R4_V_MUL_F32_E32     45, R_VSRC(14), %2
    R4_V_FMAC_F32_E32    %1, R_VSRC(45), 44
%endmacro

%macro LM_DPP_RED4 4
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x00B1
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x004E
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x004E
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0164
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0164
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x0164
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0168
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0168
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x0168
%endmacro

; Apply 30.0f * tanh(v * (1/30.0f)) in place using stable exp2(-2*log2(e)*|x|).
; Clobbers v30..v33; uses s54 = 0x7FFFFFFF, s55 = 0x80000000.
%macro SOFTCAP30_INPLACE 1
    R4_V_MUL_F32_LIT     30, 0x3D088889, %1         ; x = val / 30.0f
    R4_V_AND_B32_E32     31, 54, 30                 ; |x|
    R4_V_AND_B32_E32     32, 55, 30                 ; sign(x)
    R4_V_MUL_F32_LIT     31, 0xC038AA3B, 31         ; -2 * log2(e) * |x|
    R4_V_EXP_F32_E32     31, R_VSRC(31)             ; e
    R4_V_SUB_F32_E32     33, R_F1, 31               ; 1 - e
    R4_V_ADD_F32_E32     31, R_F1, 31               ; 1 + e
    R4_V_RCP_F32_E32     31, R_VSRC(31)
    R4_V_MUL_F32_E32     31, R_VSRC(33), 31         ; |tanh(x)|
    R4_V_OR_B32_E32      31, R_VSRC(31), 32         ; copysign
    R4_V_MUL_F32_LIT     %1, 0x41F00000, 31         ; 30.0f * tanh(x)
%endmacro

; Lane 0 helper: optional softcap, optional logits store, and LDS wave argmax update.
; Args: tok_slot (0..7), acc_v
%macro LM_EPILOGUE_TOK 2
%if %1 > 0
    R4_S_CMP_LT_U32      R_IMM(%1), 20
    R4_S_CBRANCH_SCC0    .ep_end
%endif
    R4_S_AND_B32         60, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      60, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%no_sc
    SOFTCAP30_INPLACE    %2
%%no_sc:
    R4_S_CMP_EQ_U32      56, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%no_lg
    R4_GLOBAL_STORE_B32  46, %2, 58, 0
    R4_S_ADD_CO_U32      58, 58, 57
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
%%no_lg:
    R4_DS_LOAD_B32       44, 13, (%1 * 8)
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_LT_F32_E32  R_VSRC(44), %2
    R4_S_CBRANCH_VCCZ    %%no_upd
    R4_DS_STORE_B32      13, %2, (%1 * 8)
    R4_DS_STORE_B32      13, 47, (%1 * 8 + 4)
%%no_upd:
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = chunk (0..1562)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=logits, s[10:11]=W
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=x_q8, s14=B, s15=flags
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     16, 1563
    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC0    .done
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; wave_id = tid >> 5 -> s17 (0..3); lane = tid & 31 -> v3
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 17, 1
    R4_V_AND_B32_E32     3, R_IMM(31), 0

    ; w_row0 = chunk * 128 + wave_id * 32 -> s18
    R4_S_LSHL_B32        16, 2, R_IMM(7)
    R4_S_LSHL_B32        18, 17, R_IMM(5)
    R4_S_ADD_CO_U32      18, 16, 18

    ; W_wave_base = W_q8_0 + w_row0 * 2448 -> s[22:23]
    R4_S_MOV_B32_LIT     44, 2448                   ; row_bytes
    R4_S_MUL_I32         45, 18, 44
    R4_S_MUL_HI_U32      46, 18, 44
    R4_S_ADD_CO_U32      22, 10, 45
    R4_S_ADD_CO_CI_U32   23, 11, 46

    ; Constants
    R4_S_MOV_B32_LIT     48, 2880                   ; x_q8_1 tok stride
    R4_S_MOV_B32_LIT     49, 1088                   ; 32 * 34 B/iter for W
    R4_S_MOV_B32_LIT     50, 1280                   ; 32 * 40 B/iter for x
    R4_S_MOV_B32_LIT     51, 200058                 ; IK_VOCAB
    R4_S_MOV_B32_LIT     52, 6252                   ; 1563 * 4 B (p_val/p_idx tok stride)
    R4_S_MOV_B32_LIT     54, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     55, 0x80000000
    R4_S_OR_B32          56, 8, 9                   ; s56 != 0 iff logits_out != 0
    R4_S_MOV_B32_LIT     57, 800256                 ; 200064 * 4 B (logits_out tok stride)

    R4_V_MUL_LO_U32      10, R_VSRC(3), R_IMM(40)   ; v10 = lane * 40
    R4_V_MUL_LO_U32      12, R_VSRC(3), R_IMM(34)   ; v12 = lane * 34
    R4_S_LSHL_B32        45, 17, R_IMM(6)           ; wave_id * 64
    R4_V_MOV_B32_E32     13, 45                     ; v13 = wave LDS base (0, 64, 128, 192)

    R4_S_MOV_B32         19, R_IMM(0)               ; s19 = b0 = 0

.pass_loop:
    ; n_tok = min(8, B - b0) -> s20
    R4_S_SUB_CO_U32      20, 14, 19
    R4_S_CMP_LT_U32      20, R_IMM(9)
    R4_S_CBRANCH_SCC1    .ntok_ok
    R4_S_MOV_B32         20, R_IMM(8)
.ntok_ok:

    ; Initialize wave LDS argmax slots [wave_id*64 + t*8 + 0/4]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_V_MOV_B32_LIT     44, 0xF149F2CA             ; -1e30f
    R4_V_MOV_B32_LIT     45, 0xFFFFFFFF
%assign _t 0
%rep 8
    R4_DS_STORE_B32      13, 44, (_t * 8)
    R4_DS_STORE_B32      13, 45, (_t * 8 + 4)
%assign _t (_t + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 45

    ; Base x_q8_1 pointers for this pass: s[64:65] = x_q8_1 + b0 * 2880
    R4_S_MUL_I32         45, 19, 48
    R4_S_MUL_HI_U32      46, 19, 48
    R4_S_ADD_CO_U32      64, 12, 45
    R4_S_ADD_CO_CI_U32   65, 13, 46

    ; Base logits_out pointer for this pass & wave: s[66:67] = logits_out + b0 * 800256 + w_row0 * 4
    R4_S_MUL_I32         45, 19, 57
    R4_S_MUL_HI_U32      46, 19, 57
    R4_S_LSHL_B32        47, 18, R_IMM(2)
    R4_S_ADD_CO_U32      45, 45, 47
    R4_S_ADD_CO_CI_U32   46, 46, R_IMM(0)
    R4_S_ADD_CO_U32      66, 8, 45
    R4_S_ADD_CO_CI_U32   67, 9, 46

    ; W_row cursor = W_wave_base -> s[24:25]; r = 0..31 -> s21
    R4_S_MOV_B32         24, 22
    R4_S_MOV_B32         25, 23
    R4_S_MOV_B32         21, R_IMM(0)

.row_loop:
    R4_S_ADD_CO_U32      53, 18, 21                 ; s53 = cur_row = w_row0 + r
    R4_S_CMP_LT_U32      53, 51                     ; cur_row < 200058
    R4_S_CBRANCH_SCC1    .row_valid

    ; Padded tail row (200058..200063): fill logits_out with -1e30f if enabled
    R4_S_CMP_EQ_U32      56, R_IMM(0)
    R4_S_CBRANCH_SCC1    .row_next
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .pad_done
    R4_S_MOV_B32         58, 66
    R4_S_MOV_B32         59, 67
    R4_V_MOV_B32_E32     46, R_IMM(0)
    R4_V_MOV_B32_LIT     44, 0xF149F2CA
    R4_S_MOV_B32         60, R_IMM(0)
.pad_lp:
    R4_GLOBAL_STORE_B32  46, 44, 58, 0
    R4_S_ADD_CO_U32      58, 58, 57
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
    R4_S_ADD_CO_U32      60, 60, R_IMM(1)
    R4_S_CMP_LT_U32      60, 20
    R4_S_CBRANCH_SCC1    .pad_lp
.pad_done:
    R4_S_MOV_B32         S_EXEC_LO, 45
    R4_S_BRANCH          .row_next

.row_valid:
    ; Set up running W_blk = s[26:27] and x_blk pointers s[28:29]..s[42:43]
    R4_S_MOV_B32         26, 24
    R4_S_MOV_B32         27, 25
    R4_S_MOV_B32         28, 64
    R4_S_MOV_B32         29, 65

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_S_MOV_B32         60, R_IMM(0)               ; s60 = blk_base (0, 32, 64)

    R4_S_CMP_EQ_U32      20, R_IMM(1)
    R4_S_CBRANCH_SCC0    .row_multi

    ; --- Single-token dot product (72 blocks = 32 + 32 + 8) ---
.b1_blk:
    R4_V_ADD_NC_U32_E32  11, 60, 3                  ; blk = blk_base + lane
    R4_S_MOV_B32_LIT     61, 72
    R4_V_CMP_GT_U32_E32  61, 11
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_GLOBAL_LOAD_U16   14, 12, 26, 0
    R4_GLOBAL_LOAD_B128  16, 12, 26, 2
    R4_GLOBAL_LOAD_B128  20, 12, 26, 18
    R4_GLOBAL_LOAD_B32   24, 10, 28, 0
    R4_GLOBAL_LOAD_B128  26, 10, 28, 8
    R4_GLOBAL_LOAD_B128  30, 10, 28, 24
    R4_S_WAIT_LOADCNT    0
    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)
    LM_Q8_DOT32          1, 24, 26, 30
    R4_S_MOV_B32         S_EXEC_LO, 45

    R4_S_ADD_CO_U32      60, 60, R_IMM(32)
    R4_S_CMP_LT_U32      60, 61
    R4_S_CBRANCH_SCC0    .b1_red
    R4_S_ADD_CO_U32      26, 26, 49
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 50
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_BRANCH          .b1_blk

.b1_red:
    R4_WAVE32_SUM_F32    1, 11
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_MOV_B32         58, 66
    R4_S_MOV_B32         59, 67
    R4_V_MOV_B32_E32     46, R_IMM(0)
    R4_V_MOV_B32_E32     47, 53                     ; cur_row
    LM_EPILOGUE_TOK      0, 1
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 45
    R4_S_BRANCH          .row_next

    ; --- Multi-token dot product (n_tok = 2..8, reads W once) ---
.row_multi:
    R4_S_ADD_CO_U32      30, 28, 48
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_S_ADD_CO_U32      32, 30, 48
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)
    R4_S_ADD_CO_U32      34, 32, 48
    R4_S_ADD_CO_CI_U32   35, 33, R_IMM(0)
    R4_S_ADD_CO_U32      36, 34, 48
    R4_S_ADD_CO_CI_U32   37, 35, R_IMM(0)
    R4_S_ADD_CO_U32      38, 36, 48
    R4_S_ADD_CO_CI_U32   39, 37, R_IMM(0)
    R4_S_ADD_CO_U32      40, 38, 48
    R4_S_ADD_CO_CI_U32   41, 39, R_IMM(0)
    R4_S_ADD_CO_U32      42, 40, 48
    R4_S_ADD_CO_CI_U32   43, 41, R_IMM(0)

    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_V_MOV_B32_E32     9, R_IMM(0)

.bn_blk:
    R4_V_ADD_NC_U32_E32  11, 60, 3
    R4_S_MOV_B32_LIT     61, 72
    R4_V_CMP_GT_U32_E32  61, 11
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO

    R4_GLOBAL_LOAD_U16   14, 12, 26, 0
    R4_GLOBAL_LOAD_B128  16, 12, 26, 2
    R4_GLOBAL_LOAD_B128  20, 12, 26, 18
    R4_GLOBAL_LOAD_B32   24, 10, 28, 0
    R4_GLOBAL_LOAD_B128  26, 10, 28, 8
    R4_GLOBAL_LOAD_B128  30, 10, 28, 24
    R4_GLOBAL_LOAD_B32   34, 10, 30, 0
    R4_GLOBAL_LOAD_B128  36, 10, 30, 8
    R4_GLOBAL_LOAD_B128  40, 10, 30, 24
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)

    LM_Q8_DOT32          1, 24, 26, 30
    R4_S_CMP_LT_U32      R_IMM(2), 20
    R4_S_CBRANCH_SCC0    .lm_t1
    R4_GLOBAL_LOAD_B32   24, 10, 32, 0
    R4_GLOBAL_LOAD_B128  26, 10, 32, 8
    R4_GLOBAL_LOAD_B128  30, 10, 32, 24
.lm_t1:
    LM_Q8_DOT32          2, 34, 36, 40
    R4_S_CMP_LT_U32      R_IMM(2), 20
    R4_S_CBRANCH_SCC0    .bn_blk_next

    R4_S_CMP_LT_U32      R_IMM(3), 20
    R4_S_CBRANCH_SCC0    .lm_w23
    R4_GLOBAL_LOAD_B32   34, 10, 34, 0
    R4_GLOBAL_LOAD_B128  36, 10, 34, 8
    R4_GLOBAL_LOAD_B128  40, 10, 34, 24
.lm_w23:
    R4_S_WAIT_LOADCNT    0
    LM_Q8_DOT32          4, 24, 26, 30
    R4_S_CMP_LT_U32      R_IMM(3), 20
    R4_S_CBRANCH_SCC0    .bn_blk_next
    R4_S_CMP_LT_U32      R_IMM(4), 20
    R4_S_CBRANCH_SCC0    .lm_t3
    R4_GLOBAL_LOAD_B32   24, 10, 36, 0
    R4_GLOBAL_LOAD_B128  26, 10, 36, 8
    R4_GLOBAL_LOAD_B128  30, 10, 36, 24
.lm_t3:
    LM_Q8_DOT32          5, 34, 36, 40
    R4_S_CMP_LT_U32      R_IMM(4), 20
    R4_S_CBRANCH_SCC0    .bn_blk_next

    R4_S_CMP_LT_U32      R_IMM(5), 20
    R4_S_CBRANCH_SCC0    .lm_w45
    R4_GLOBAL_LOAD_B32   34, 10, 38, 0
    R4_GLOBAL_LOAD_B128  36, 10, 38, 8
    R4_GLOBAL_LOAD_B128  40, 10, 38, 24
.lm_w45:
    R4_S_WAIT_LOADCNT    0
    LM_Q8_DOT32          6, 24, 26, 30
    R4_S_CMP_LT_U32      R_IMM(5), 20
    R4_S_CBRANCH_SCC0    .bn_blk_next
    R4_S_CMP_LT_U32      R_IMM(6), 20
    R4_S_CBRANCH_SCC0    .lm_t5
    R4_GLOBAL_LOAD_B32   24, 10, 40, 0
    R4_GLOBAL_LOAD_B128  26, 10, 40, 8
    R4_GLOBAL_LOAD_B128  30, 10, 40, 24
.lm_t5:
    LM_Q8_DOT32          7, 34, 36, 40
    R4_S_CMP_LT_U32      R_IMM(6), 20
    R4_S_CBRANCH_SCC0    .bn_blk_next

    R4_S_CMP_LT_U32      R_IMM(7), 20
    R4_S_CBRANCH_SCC0    .lm_w67
    R4_GLOBAL_LOAD_B32   34, 10, 42, 0
    R4_GLOBAL_LOAD_B128  36, 10, 42, 8
    R4_GLOBAL_LOAD_B128  40, 10, 42, 24
.lm_w67:
    R4_S_WAIT_LOADCNT    0
    LM_Q8_DOT32          8, 24, 26, 30
    R4_S_CMP_LT_U32      R_IMM(7), 20
    R4_S_CBRANCH_SCC0    .bn_blk_next
    LM_Q8_DOT32          9, 34, 36, 40

.bn_blk_next:
    R4_S_MOV_B32         S_EXEC_LO, 45
    R4_S_ADD_CO_U32      60, 60, R_IMM(32)
    R4_S_CMP_LT_U32      60, 61
    R4_S_CBRANCH_SCC0    .bn_red

    R4_S_ADD_CO_U32      26, 26, 49
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 50
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 50
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      32, 32, 50
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 50
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, 50
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_ADD_CO_U32      38, 38, 50
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
    R4_S_ADD_CO_U32      40, 40, 50
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_ADD_CO_U32      42, 42, 50
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_BRANCH          .bn_blk

.bn_red:
    LM_DPP_RED4          1, 2, 4, 5
    LM_DPP_RED4          6, 7, 8, 9
    R4_V_MOV_B32_E32     11, R_IMM(64)
    R4_DS_BPERMUTE_B32   14, 11, 1
    R4_DS_BPERMUTE_B32   15, 11, 2
    R4_DS_BPERMUTE_B32   16, 11, 4
    R4_DS_BPERMUTE_B32   17, 11, 5
    R4_DS_BPERMUTE_B32   18, 11, 6
    R4_DS_BPERMUTE_B32   19, 11, 7
    R4_DS_BPERMUTE_B32   20, 11, 8
    R4_DS_BPERMUTE_B32   21, 11, 9
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 14
    R4_V_ADD_F32_E32     2, R_VSRC(2), 15
    R4_V_ADD_F32_E32     4, R_VSRC(4), 16
    R4_V_ADD_F32_E32     5, R_VSRC(5), 17
    R4_V_ADD_F32_E32     6, R_VSRC(6), 18
    R4_V_ADD_F32_E32     7, R_VSRC(7), 19
    R4_V_ADD_F32_E32     8, R_VSRC(8), 20
    R4_V_ADD_F32_E32     9, R_VSRC(9), 21

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_MOV_B32         58, 66
    R4_S_MOV_B32         59, 67
    R4_V_MOV_B32_E32     46, R_IMM(0)
    R4_V_MOV_B32_E32     47, 53
    LM_EPILOGUE_TOK      0, 1
    LM_EPILOGUE_TOK      1, 2
    LM_EPILOGUE_TOK      2, 4
    LM_EPILOGUE_TOK      3, 5
    LM_EPILOGUE_TOK      4, 6
    LM_EPILOGUE_TOK      5, 7
    LM_EPILOGUE_TOK      6, 8
    LM_EPILOGUE_TOK      7, 9
.ep_end:
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 45

.row_next:
    R4_S_ADD_CO_U32      24, 24, 44                 ; W_cur += 2448
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      66, 66, R_IMM(4)           ; logits_out += 4
    R4_S_ADD_CO_CI_U32   67, 67, R_IMM(0)
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_LT_U32      21, R_IMM(32)
    R4_S_CBRANCH_SCC1    .row_loop

    ; Merge the 4 waves' argmax entries across LDS[0..255]
    R4_S_BARRIER

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .after_merge

    ; p_val_cur = p_val + (b0 * 1563 + chunk) * 4; p_idx_cur similarly
    R4_S_MUL_I32         60, 19, 52
    R4_S_LSHL_B32        61, 2, R_IMM(2)
    R4_S_ADD_CO_U32      60, 60, 61
    R4_S_ADD_CO_U32      58, 4, 60
    R4_S_ADD_CO_CI_U32   59, 5, R_IMM(0)
    R4_S_ADD_CO_U32      62, 6, 60
    R4_S_ADD_CO_CI_U32   63, 7, R_IMM(0)

    R4_S_MOV_B32         60, R_IMM(0)               ; t = 0..n_tok-1
    R4_V_MOV_B32_E32     46, R_IMM(0)
.merge_tok_lp:
    R4_S_LSHL_B32        61, 60, R_IMM(3)           ; t * 8
    R4_V_MOV_B32_E32     47, 61
    R4_DS_LOAD_B32       1, 47, 0
    R4_DS_LOAD_B32       2, 47, 4
    R4_DS_LOAD_B32       4, 47, 64
    R4_DS_LOAD_B32       5, 47, 68
    R4_DS_LOAD_B32       6, 47, 128
    R4_DS_LOAD_B32       7, 47, 132
    R4_DS_LOAD_B32       8, 47, 192
    R4_DS_LOAD_B32       9, 47, 196
    R4_S_WAIT_DSCNT      0

    ; Increasing wave order (0, 1, 2, 3) with strict < keeps lowest row id on ties
    R4_V_CMP_LT_F32_E32  R_VSRC(1), 4
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 4
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 5
    R4_V_CMP_LT_F32_E32  R_VSRC(1), 6
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 6
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 7
    R4_V_CMP_LT_F32_E32  R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 9

    R4_GLOBAL_STORE_B32  46, 1, 58, 0
    R4_GLOBAL_STORE_B32  46, 2, 62, 0
    R4_S_ADD_CO_U32      58, 58, 52
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
    R4_S_ADD_CO_U32      62, 62, 52
    R4_S_ADD_CO_CI_U32   63, 63, R_IMM(0)
    R4_S_ADD_CO_U32      60, 60, R_IMM(1)
    R4_S_CMP_LT_U32      60, 20
    R4_S_CBRANCH_SCC1    .merge_tok_lp

.after_merge:
    R4_S_MOV_B32         S_EXEC_LO, 45
    R4_S_ADD_CO_U32      19, 19, R_IMM(8)
    R4_S_CMP_LT_U32      19, 14
    R4_S_CBRANCH_SCC0    .done
    R4_S_BARRIER
    R4_S_BRANCH          .pass_loop

.done:
    R4_S_ENDPGM
