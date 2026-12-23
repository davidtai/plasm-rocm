; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_head_verify_q8_ik.asm
; RDNA4 (gfx1201) Q8_0 x Q8_1 Hot-Chunk LM-Head Verifier (K=2304, B=1..8).
;
; Supports legacy 1-WG-per-token direct mode (flags[2:1] == 0) and parallel
; multi-WG partial modes (flags[2:1] == 1/2/3 -> 1/2/4 WGs per hot chunk)
; writing P = H * splits partials per token compatible with k_argmax_partials.
; Each wave caches all 72 Q8_1 blocks of token b in VGPRs once, overlaps W
; block loads across 2 banks with 2-acc DP4A, applies optional 30*tanh(x/30)
; softcap (flags & 1), and reduces the 8 wave winners via LDS (lowest id wins
; exact ties).
;
; Kernarg (56B):
;   +0x00: u64 out_tok     (u32[B] if split_mode==0, else u32[B, P])
;   +0x08: u64 out_val     (f32[B] if split_mode==0, else f32[B, P])
;   +0x10: u64 hot_chunks  (u32[B, H])
;   +0x18: u64 W_q8_0      (Q8_0[M, 2304], row_bytes = 2448)
;   +0x20: u64 x_q8_base   (Q8_1[B, 72], tok_stride = 2880)
;   +0x28: u32 B           (1..8)
;   +0x2C: u32 H
;   +0x30: u32 M           (200058)
;   +0x34: u32 flags       (bit 0: softcap30; bits [2:1]: split_mode 0..3)
; Launch: block_x = 256, lds_bytes = 256
;   split_mode == 0: grid_x = B * 256
;   split_mode == 1: grid_x = B * H * 256        (P = H)
;   split_mode == 2: grid_x = B * H * 2 * 256    (P = 2 * H)
;   split_mode == 3: grid_x = B * H * 4 * 256    (P = 4 * H)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 56, 256, 64, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; 2-accumulator DP4A dot for 32-element W block (dw_v, qw_lo..+3, qw_hi..+3)
; against cached x block (dx_v, qx_lo..+3, qx_hi..+3). Clobbers v8, v9.
%macro VERIFY_DOT32 7               ; acc_v, dw_v, qw_lo, qw_hi, dx_v, qx_lo, qx_hi
    R4_V_DOT4_I32_I8     8, R_VSRC(%3 + 0), R_VSRC(%6 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     9, R_VSRC(%3 + 1), R_VSRC(%6 + 1), R_IMM(0)
    R4_V_DOT4_I32_I8     8, R_VSRC(%3 + 2), R_VSRC(%6 + 2), R_VSRC(8)
    R4_V_DOT4_I32_I8     9, R_VSRC(%3 + 3), R_VSRC(%6 + 3), R_VSRC(9)
    R4_V_DOT4_I32_I8     8, R_VSRC(%4 + 0), R_VSRC(%7 + 0), R_VSRC(8)
    R4_V_DOT4_I32_I8     9, R_VSRC(%4 + 1), R_VSRC(%7 + 1), R_VSRC(9)
    R4_V_DOT4_I32_I8     8, R_VSRC(%4 + 2), R_VSRC(%7 + 2), R_VSRC(8)
    R4_V_DOT4_I32_I8     9, R_VSRC(%4 + 3), R_VSRC(%7 + 3), R_VSRC(9)
    R4_V_ADD_NC_U32_E32  8, R_VSRC(8), 9
    R4_V_CVT_F32_I32_E32 8, R_VSRC(8)
    R4_V_MUL_F32_E32     9, R_VSRC(%2), %5
    R4_V_FMAC_F32_E32    %1, R_VSRC(9), 8
%endmacro

; Merge candidate (c_val, c_tok) into best (v4, v5); lowest id wins exact ties.
; Clobbers s46, s47, vcc_lo.
%macro VERIFY_MERGE 2               ; c_val, c_tok
    R4_V_CMP_LT_F32_E32  R_VSRC(4), %1              ; best_val < c_val
    R4_S_MOV_B32         46, S_VCC_LO
    R4_V_CMP_LT_F32_E32  R_VSRC(%1), 4              ; c_val < best_val
    R4_S_OR_B32          47, 46, S_VCC_LO           ; best_val != c_val
    R4_V_CMP_GT_U32_E32  R_VSRC(5), %2              ; best_tok > c_tok
    R4_S_AND_NOT1_B32    47, S_VCC_LO, 47           ; (best_val == c_val) && (c_tok < best_tok)
    R4_S_OR_B32          S_VCC_LO, 46, 47
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), %1
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), %2
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_tok, s[6:7]=out_val, s[8:9]=hot_c, s[10:11]=W
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=x_q8, s14=B, s15=H
    R4_S_LOAD_B64        16, 0, 48                  ; s16=M, s17=flags
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; Decode split_mode = (flags >> 1) & 3 -> s32
    R4_S_LSHR_B32        32, 17, R_IMM(1)
    R4_S_AND_B32         32, 32, R_IMM(3)
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mode_split

    ; Legacy direct mode: 1 WG per token (b = tgid, h = 0..H-1, 16 rows/wave)
    R4_S_MOV_B32         33, 2                      ; s33 = b
    R4_S_CMP_LT_U32      33, 14
    R4_S_CBRANCH_SCC0    .done
    R4_S_MOV_B32         34, R_IMM(0)               ; s34 = h_start = 0
    R4_S_MOV_B32         35, 15                     ; s35 = h_end = H
    R4_S_MOV_B32         36, R_IMM(0)               ; s36 = split_row_off = 0
    R4_S_MOV_B32         37, R_IMM(16)              ; s37 = rows_per_wave = 16
    R4_S_MOV_B32         38, 2                      ; s38 = out_idx = b
    R4_S_BRANCH          .setup_common

.mode_split:
    ; Parallel partial mode: splits = 1 << (split_mode - 1), P = H << s_sh
    R4_S_SUB_CO_U32      39, 32, R_IMM(1)           ; s39 = s_sh (0, 1, or 2)
    R4_S_LSHL_B32        40, 15, 39                 ; s40 = P = H * splits
    R4_S_MOV_B32         33, R_IMM(0)               ; s33 = b = tgid / P
    R4_S_MOV_B32         41, 2                      ; s41 = p = tgid % P
.div_p_lp:
    R4_S_CMP_LT_U32      41, 40
    R4_S_CBRANCH_SCC1    .div_p_done
    R4_S_SUB_CO_U32      41, 41, 40
    R4_S_ADD_CO_U32      33, 33, R_IMM(1)
    R4_S_BRANCH          .div_p_lp
.div_p_done:
    R4_S_CMP_LT_U32      33, 14
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHR_B32        34, 41, 39                 ; s34 = h = p >> s_sh
    R4_S_ADD_CO_U32      35, 34, R_IMM(1)           ; s35 = h_end = h + 1
    R4_S_LSHL_B32        42, R_IMM(1), 39           ; splits = 1 << s_sh
    R4_S_SUB_CO_U32      42, 42, R_IMM(1)           ; splits - 1
    R4_S_AND_B32         43, 41, 42                 ; split = p & (splits - 1)
    R4_S_LSHR_B32        37, R_IMM(16), 39          ; s37 = rows_per_wave (16, 8, 4)
    R4_S_MOV_B32_LIT     44, 128
    R4_S_LSHR_B32        44, 44, 39                 ; rows_per_split (128, 64, 32)
    R4_S_MUL_I32         36, 43, 44                 ; s36 = split_row_off
    R4_S_MOV_B32         38, 2                      ; s38 = out_idx = tgid = b * P + p

.setup_common:
    ; Advance hot_chunks += (b * H + h_start) * 4
    R4_S_MUL_I32         18, 33, 15
    R4_S_ADD_CO_U32      18, 18, 34
    R4_S_LSHL_B32        18, 18, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Advance x_q8 += b * 2880
    R4_S_MOV_B32_LIT     18, 2880
    R4_S_MUL_I32         18, 33, 18
    R4_S_ADD_CO_U32      12, 12, 18
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Lane / wave decomposition
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 19, 2                    ; s19 = wave_id (0..7)
    R4_V_MUL_LO_U32      3, R_VSRC(1), R_IMM(34)    ; v3 = lane * 34 (W block off)
    R4_V_MUL_LO_U32      45, R_VSRC(1), R_IMM(40)   ; v45 = lane * 40 (x block off)

    ; Cache x_q8_1 blocks 0..31 -> v10..v18, 32..63 -> v19..v27, 64..71 -> v28..v36
    R4_GLOBAL_LOAD_B32   10, 45, 12, 0
    R4_GLOBAL_LOAD_B128  11, 45, 12, 8
    R4_GLOBAL_LOAD_B128  15, 45, 12, 24

    R4_GLOBAL_LOAD_B32   19, 45, 12, 1280
    R4_GLOBAL_LOAD_B128  20, 45, 12, 1288
    R4_GLOBAL_LOAD_B128  24, 45, 12, 1304

    R4_V_MOV_B32_E32     28, R_IMM(0)
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_GLOBAL_LOAD_B32   28, 45, 12, 2560
    R4_GLOBAL_LOAD_B128  29, 45, 12, 2568
    R4_GLOBAL_LOAD_B128  33, 45, 12, 2584
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_WAIT_LOADCNT    0

    ; Initialize per-wave best (val, tok)
    R4_V_MOV_B32_LIT     4, 0xF149F2CA              ; -1e30f
    R4_V_MOV_B32_E32     5, R_NEG(1)

    ; Wave base row offset within chunk: s45 = split_row_off + wave_id * rows_per_wave
    R4_S_MUL_I32         45, 19, 37
    R4_S_ADD_CO_U32      45, 36, 45

    R4_S_MOV_B32_LIT     22, 2448                   ; W row_bytes
    R4_S_MOV_B32_LIT     30, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     31, 0x80000000
    R4_S_MOV_B32         24, 34                     ; h = h_start..h_end-1

.h_loop:
    R4_S_LOAD_B32        25, 8, 0                   ; chunk_id = hot_chunks[h]
    R4_S_WAIT_KMCNT      0

    ; row_cur = chunk_id * 128 + wave_chunk_off -> s26
    R4_S_LSHL_B32        26, 25, R_IMM(7)
    R4_S_ADD_CO_U32      26, 26, 45

    ; W_row = W_q8_0 + row_cur * 2448 -> s[28:29]
    R4_S_MUL_I32         20, 26, 22
    R4_S_MUL_HI_U32      21, 26, 22
    R4_S_ADD_CO_U32      28, 10, 20
    R4_S_ADD_CO_CI_U32   29, 11, 21

    R4_S_MOV_B32         27, R_IMM(0)               ; sub = 0..rows_per_wave-1
.r_loop:
    R4_S_CMP_LT_U32      26, 16                     ; row < M (monotonic)
    R4_S_CBRANCH_SCC0    .h_next

    R4_V_MOV_B32_E32     6, R_IMM(0)                ; acc = 0

    ; 2-bank W pipeline: issue blocks 0..31 (Bank A) and 32..63 (Bank B) together
    R4_GLOBAL_LOAD_U16   7,  3, 28, 0
    R4_GLOBAL_LOAD_B128  37, 3, 28, 2
    R4_GLOBAL_LOAD_B128  41, 3, 28, 18

    R4_GLOBAL_LOAD_U16   48, 3, 28, 1088
    R4_GLOBAL_LOAD_B128  49, 3, 28, 1090
    R4_GLOBAL_LOAD_B128  53, 3, 28, 1106

    R4_S_WAIT_LOADCNT    3                          ; Bank A ready; Bank B (3) in flight
    R4_V_CVT_F32_F16_E32 7, R_VSRC(7)
    VERIFY_DOT32         6, 7, 37, 41, 10, 11, 15

    ; Issue blocks 64..71 into Bank A (lanes 0..7) while Bank B finishes
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_GLOBAL_LOAD_U16   7,  3, 28, 2176
    R4_GLOBAL_LOAD_B128  37, 3, 28, 2178
    R4_GLOBAL_LOAD_B128  41, 3, 28, 2194
    R4_S_MOV_B32         S_EXEC_LO, 20

    R4_S_WAIT_LOADCNT    3                          ; Bank B ready; 64..71 (3) in flight
    R4_V_CVT_F32_F16_E32 48, R_VSRC(48)
    VERIFY_DOT32         6, 48, 49, 53, 19, 20, 24

    R4_S_WAIT_LOADCNT    0                          ; 64..71 ready
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_V_CVT_F32_F16_E32 7, R_VSRC(7)
    VERIFY_DOT32         6, 7, 37, 41, 28, 29, 33
    R4_S_MOV_B32         S_EXEC_LO, 20

    ; Reduce 32 lanes -> lane 0
    R4_WAVE32_SUM_F32    6, 8

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_COLL_S_BITCMP1_B32 17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_sc
    R4_V_MUL_F32_LIT     45, 0x3D088889, 6
    R4_V_AND_B32_E32     46, 30, 45
    R4_V_AND_B32_E32     47, 31, 45
    R4_V_MUL_F32_LIT     46, 0xC038AA3B, 46
    R4_V_EXP_F32_E32     46, R_VSRC(46)
    R4_V_SUB_F32_E32     8, R_F1, 46
    R4_V_ADD_F32_E32     46, R_F1, 46
    R4_V_RCP_F32_E32     46, R_VSRC(46)
    R4_V_MUL_F32_E32     46, R_VSRC(8), 46
    R4_V_OR_B32_E32      46, R_VSRC(46), 47
    R4_V_MUL_F32_LIT     6, 0x41F00000, 46
.no_sc:
    R4_V_MOV_B32_E32     9, 26                      ; cur row id
    VERIFY_MERGE         6, 9
    R4_S_MOV_B32         S_EXEC_LO, 20

    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_ADD_CO_U32      28, 28, 22
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, 37
    R4_S_CBRANCH_SCC1    .r_loop

.h_next:
    R4_S_ADD_CO_U32      8, 8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_LT_U32      24, 35
    R4_S_CBRANCH_SCC1    .h_loop

    ; Lane 0 of each wave stores (best_val, best_tok) to LDS[wave*8]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_V_LSHLREV_B32_E32 8, R_IMM(3), 2
    R4_DS_STORE_B32      8, 4, 0
    R4_DS_STORE_B32      8, 5, 4
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Thread 0 reduces 8 waves and stores out_tok[out_idx], out_val[out_idx]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_DS_LOAD_B32       4, 8, 0
    R4_DS_LOAD_B32       5, 8, 4
    R4_S_WAIT_DSCNT      0

%assign _w 1
%rep 7
    R4_DS_LOAD_B32       6, 8, (_w * 8)
    R4_DS_LOAD_B32       7, 8, (_w * 8 + 4)
    R4_S_WAIT_DSCNT      0
    VERIFY_MERGE         6, 7
%assign _w (_w + 1)
%endrep

    R4_S_LSHL_B32        18, 38, R_IMM(2)
    R4_V_MOV_B32_E32     8, 18
    R4_GLOBAL_STORE_B32  8, 5, 4, 0                 ; out_tok[out_idx]
    R4_GLOBAL_STORE_B32  8, 4, 6, 0                 ; out_val[out_idx]

.done:
    R4_S_ENDPGM
