; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_gemv_q8_fast.asm
; RDNA4 (gfx1201) sub-wave Q8_0 x Q8_1 GEMV for B >= 1, K % 32 == 0.
;
; 4 Wave32s per WG (block_x=128), 4 output rows per wave, 8 lanes per row
; (16 output rows per WG). Each main iteration processes 8 Q8_0 blocks (256
; elements) across the 8 lanes with 3-step DPP reduction and 0 bytes LDS.
; B == 1 uses a 2-deep (MLP=2, loadcnt 6) W+X pipeline; n_tok == 8 uses a
; branchless double-buffered W pipeline; n_tok == 2..7 uses the generic path.
;
; Kernarg (48B, matches k_gemv_q8_b16):
;   +0x00: u64 y_f32
;   +0x08: u64 W_q8_0
;   +0x10: u64 x_q8_1
;   +0x18: u32 M
;   +0x1C: u32 K
;   +0x20: u32 B
;   +0x24: u32 y_stride (bytes per token)
;   +0x28: u32 x_stride (bytes per token)
;   +0x2C: u32 flags    (bit 0: accum_add -> y[b, row] += dot)
;
; Launch: block_x=128, grid_x=ceil(M/16)*128, lds_bytes=0, vgprs=64
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 64, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; 32-element Q8_0 x Q8_1 dot product (2-acc DP4A to halve RAW latency).
%macro Q8_DOT32_BANK 7              ; acc_v, dw_v, qwlo_v, qwhi_v, dx_v, qxlo_v, qxhi_v
    R4_V_DOT4_I32_I8     44, R_VSRC(%3 + 0), R_VSRC(%6 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     45, R_VSRC(%3 + 1), R_VSRC(%6 + 1), R_IMM(0)
    R4_V_DOT4_I32_I8     44, R_VSRC(%3 + 2), R_VSRC(%6 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     45, R_VSRC(%3 + 3), R_VSRC(%6 + 3), R_VSRC(45)
    R4_V_DOT4_I32_I8     44, R_VSRC(%4 + 0), R_VSRC(%7 + 0), R_VSRC(44)
    R4_V_DOT4_I32_I8     45, R_VSRC(%4 + 1), R_VSRC(%7 + 1), R_VSRC(45)
    R4_V_DOT4_I32_I8     44, R_VSRC(%4 + 2), R_VSRC(%7 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     45, R_VSRC(%4 + 3), R_VSRC(%7 + 3), R_VSRC(45)
    R4_V_ADD_NC_U32_E32  44, R_VSRC(44), 45
    R4_V_CVT_F32_I32_E32 44, R_VSRC(44)
    R4_V_MUL_F32_E32     45, R_VSRC(%2), %5
    R4_V_FMAC_F32_E32    %1, R_VSRC(45), 44
%endmacro

; Issue 1 block of W_q8_0 + x_q8_1 into a B=1 bank.
%macro LOAD_B1_BANK 6               ; dw_v, qwlo_v, qwhi_v, dx_v, qxlo_v, qxhi_v
    R4_GLOBAL_LOAD_U16   %1, 9, 6, 0
    R4_GLOBAL_LOAD_B128  %2, 9, 6, 2
    R4_GLOBAL_LOAD_B128  %3, 9, 6, 18
    R4_GLOBAL_LOAD_B32   %4, 10, 8, 0
    R4_GLOBAL_LOAD_B128  %5, 10, 8, 8
    R4_GLOBAL_LOAD_B128  %6, 10, 8, 24
%endmacro

; 8-lane sub-wave DPP reduction for 4 accumulators.
%macro DPP_RED8_4 4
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
%endmacro

%macro Q8_DOT32_BN8 7               ; acc_v, dw_v, qwlo_v, qwhi_v, dx_v, qxlo_v, qxhi_v (uses v58, v59, v62, v63)
    R4_V_DOT4_I32_I8     58, R_VSRC(%3 + 0), R_VSRC(%6 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     59, R_VSRC(%3 + 1), R_VSRC(%6 + 1), R_IMM(0)
    R4_V_DOT4_I32_I8     62, R_VSRC(%3 + 2), R_VSRC(%6 + 2), R_IMM(0)
    R4_V_DOT4_I32_I8     63, R_VSRC(%3 + 3), R_VSRC(%6 + 3), R_IMM(0)
    R4_V_DOT4_I32_I8     58, R_VSRC(%4 + 0), R_VSRC(%7 + 0), R_VSRC(58)
    R4_V_DOT4_I32_I8     59, R_VSRC(%4 + 1), R_VSRC(%7 + 1), R_VSRC(59)
    R4_V_DOT4_I32_I8     62, R_VSRC(%4 + 2), R_VSRC(%7 + 2), R_VSRC(62)
    R4_V_DOT4_I32_I8     63, R_VSRC(%4 + 3), R_VSRC(%7 + 3), R_VSRC(63)
    R4_V_ADD_NC_U32_E32  58, R_VSRC(58), 59
    R4_V_ADD_NC_U32_E32  62, R_VSRC(62), 63
    R4_V_ADD_NC_U32_E32  58, R_VSRC(58), 62
    R4_V_CVT_F32_I32_E32 58, R_VSRC(58)
    R4_V_MUL_F32_E32     59, R_VSRC(%2), %5
    R4_V_FMAC_F32_E32    %1, R_VSRC(59), 58
%endmacro

; 3-bank X (X0=22,23..26,27..30; X1=31,32..35,36..39; X2=40,41..44,45..48) + 2-bank W
; (W0=13,14..17,18..21; W1=49,50..53,54..57). Keeps 2 X loads in flight across tok 0..7
; and overlaps next W[k+1] across tok 5 + tok 6 + tok 7.
%macro BN8_STEP 7                   ; w_dw, w_lo, w_hi, nw_dw, nw_lo, nw_hi, prefetch_next
    ; Entry: in flight = W[k] (3) + X[k, tok0] (X0, 3) + X[k, tok1] (X1, 3)
    R4_S_WAIT_LOADCNT    3                          ; W[k] + X0 (tok0) ready; X1 (tok1) in flight
    R4_V_CVT_F32_F16_E32 %1, R_VSRC(%1)

    R4_GLOBAL_LOAD_B32   40, 10, 30, 0              ; X[tok2] -> X2
    R4_GLOBAL_LOAD_B128  41, 10, 30, 8
    R4_GLOBAL_LOAD_B128  45, 10, 30, 24
    Q8_DOT32_BN8         1, %1, %2, %3, 22, 23, 27  ; tok 0 (X0)
    R4_S_WAIT_LOADCNT    3                          ; X1 (tok1) ready; X2 (tok2) in flight

    R4_GLOBAL_LOAD_B32   22, 10, 32, 0              ; X[tok3] -> X0
    R4_GLOBAL_LOAD_B128  23, 10, 32, 8
    R4_GLOBAL_LOAD_B128  27, 10, 32, 24
    Q8_DOT32_BN8         2, %1, %2, %3, 31, 32, 36  ; tok 1 (X1)
    R4_S_WAIT_LOADCNT    3                          ; X2 (tok2) ready; X0 (tok3) in flight

    R4_GLOBAL_LOAD_B32   31, 10, 34, 0              ; X[tok4] -> X1
    R4_GLOBAL_LOAD_B128  32, 10, 34, 8
    R4_GLOBAL_LOAD_B128  36, 10, 34, 24
    Q8_DOT32_BN8         3, %1, %2, %3, 40, 41, 45  ; tok 2 (X2)
    R4_S_WAIT_LOADCNT    3                          ; X0 (tok3) ready; X1 (tok4) in flight

    R4_GLOBAL_LOAD_B32   40, 10, 36, 0              ; X[tok5] -> X2
    R4_GLOBAL_LOAD_B128  41, 10, 36, 8
    R4_GLOBAL_LOAD_B128  45, 10, 36, 24
    Q8_DOT32_BN8         4, %1, %2, %3, 22, 23, 27  ; tok 3 (X0)
    R4_S_WAIT_LOADCNT    3                          ; X1 (tok4) ready; X2 (tok5) in flight

    R4_GLOBAL_LOAD_B32   22, 10, 38, 0              ; X[tok6] -> X0
    R4_GLOBAL_LOAD_B128  23, 10, 38, 8
    R4_GLOBAL_LOAD_B128  27, 10, 38, 24
    Q8_DOT32_BN8         5, %1, %2, %3, 31, 32, 36  ; tok 4 (X1)
    R4_S_WAIT_LOADCNT    3                          ; X2 (tok5) ready; X0 (tok6) in flight

    R4_GLOBAL_LOAD_B32   31, 10, 40, 0              ; X[tok7] -> X1
    R4_GLOBAL_LOAD_B128  32, 10, 40, 8
    R4_GLOBAL_LOAD_B128  36, 10, 40, 24
%if %7 == 1
    ; Prefetch next W[k+1] now (overlaps tok 5 + tok 6 + tok 7)
    R4_GLOBAL_LOAD_U16   %4, 9, 6, 272
    R4_GLOBAL_LOAD_B128  %5, 9, 6, 274
    R4_GLOBAL_LOAD_B128  %6, 9, 6, 290
    Q8_DOT32_BN8         6, %1, %2, %3, 40, 41, 45  ; tok 5 (X2)
    R4_S_WAIT_LOADCNT    6                          ; X0 (tok6) ready; X1(tok7)+W[k+1] in flight
    Q8_DOT32_BN8         7, %1, %2, %3, 22, 23, 27  ; tok 6 (X0)
    R4_S_WAIT_LOADCNT    3                          ; X1 (tok7) ready; W[k+1] in flight
    R4_GLOBAL_LOAD_B32   22, 10, 8, 320             ; prefetch next X[k+1, tok0] -> X0
    R4_GLOBAL_LOAD_B128  23, 10, 8, 328
    R4_GLOBAL_LOAD_B128  27, 10, 8, 344
    Q8_DOT32_BN8         8, %1, %2, %3, 31, 32, 36  ; tok 7 (X1)
    R4_V_ADD_NC_U32_E32  9, 44, 9
    R4_V_ADD_NC_U32_E32  10, 45, 10
    R4_GLOBAL_LOAD_B32   31, 10, 28, 0              ; prefetch next X[k+1, tok1] -> X1
    R4_GLOBAL_LOAD_B128  32, 10, 28, 8
    R4_GLOBAL_LOAD_B128  36, 10, 28, 24
%else
    Q8_DOT32_BN8         6, %1, %2, %3, 40, 41, 45  ; tok 5 (X2)
    R4_S_WAIT_LOADCNT    3                          ; X0 (tok6) ready; X1 (tok7) in flight
    Q8_DOT32_BN8         7, %1, %2, %3, 22, 23, 27  ; tok 6 (X0)
    R4_S_WAIT_LOADCNT    0                          ; X1 (tok7) ready
    Q8_DOT32_BN8         8, %1, %2, %3, 31, 32, 36  ; tok 7 (X1)
    R4_V_ADD_NC_U32_E32  9, 44, 9
    R4_V_ADD_NC_U32_E32  10, 45, 10
%endif
%endmacro

; Compute multi-token body for generic n_tok = 2..7 (and tail).
%macro BN_EVAL_BLK 0
    R4_GLOBAL_LOAD_U16   13, 9, 6, 0
    R4_GLOBAL_LOAD_B128  14, 9, 6, 2
    R4_GLOBAL_LOAD_B128  18, 9, 6, 18
    R4_GLOBAL_LOAD_B32   22, 10, 8, 0
    R4_GLOBAL_LOAD_B128  24, 10, 8, 8
    R4_GLOBAL_LOAD_B128  28, 10, 8, 24
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 13, R_VSRC(13)

    R4_GLOBAL_LOAD_B32   32, 10, 28, 0
    R4_GLOBAL_LOAD_B128  34, 10, 28, 8
    R4_GLOBAL_LOAD_B128  38, 10, 28, 24
    Q8_DOT32_BANK        1, 13, 14, 18, 22, 24, 28
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_LT_U32      R_IMM(2), 25
    R4_S_CBRANCH_SCC0    %%t1_last
    R4_GLOBAL_LOAD_B32   22, 10, 30, 0
    R4_GLOBAL_LOAD_B128  24, 10, 30, 8
    R4_GLOBAL_LOAD_B128  28, 10, 30, 24
%%t1_last:
    Q8_DOT32_BANK        2, 13, 14, 18, 32, 34, 38
    R4_S_CMP_LT_U32      R_IMM(2), 25
    R4_S_CBRANCH_SCC0    %%eval_done
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_LT_U32      R_IMM(3), 25
    R4_S_CBRANCH_SCC0    %%t2_last
    R4_GLOBAL_LOAD_B32   32, 10, 32, 0
    R4_GLOBAL_LOAD_B128  34, 10, 32, 8
    R4_GLOBAL_LOAD_B128  38, 10, 32, 24
%%t2_last:
    Q8_DOT32_BANK        3, 13, 14, 18, 22, 24, 28
    R4_S_CMP_LT_U32      R_IMM(3), 25
    R4_S_CBRANCH_SCC0    %%eval_done
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_LT_U32      R_IMM(4), 25
    R4_S_CBRANCH_SCC0    %%t3_last
    R4_GLOBAL_LOAD_B32   22, 10, 34, 0
    R4_GLOBAL_LOAD_B128  24, 10, 34, 8
    R4_GLOBAL_LOAD_B128  28, 10, 34, 24
%%t3_last:
    Q8_DOT32_BANK        4, 13, 14, 18, 32, 34, 38
    R4_S_CMP_LT_U32      R_IMM(4), 25
    R4_S_CBRANCH_SCC0    %%eval_done
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_LT_U32      R_IMM(5), 25
    R4_S_CBRANCH_SCC0    %%t4_last
    R4_GLOBAL_LOAD_B32   32, 10, 36, 0
    R4_GLOBAL_LOAD_B128  34, 10, 36, 8
    R4_GLOBAL_LOAD_B128  38, 10, 36, 24
%%t4_last:
    Q8_DOT32_BANK        5, 13, 14, 18, 22, 24, 28
    R4_S_CMP_LT_U32      R_IMM(5), 25
    R4_S_CBRANCH_SCC0    %%eval_done
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_LT_U32      R_IMM(6), 25
    R4_S_CBRANCH_SCC0    %%t5_last
    R4_GLOBAL_LOAD_B32   22, 10, 38, 0
    R4_GLOBAL_LOAD_B128  24, 10, 38, 8
    R4_GLOBAL_LOAD_B128  28, 10, 38, 24
%%t5_last:
    Q8_DOT32_BANK        6, 13, 14, 18, 32, 34, 38
    R4_S_CMP_LT_U32      R_IMM(6), 25
    R4_S_CBRANCH_SCC0    %%eval_done
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_LT_U32      R_IMM(7), 25
    R4_S_CBRANCH_SCC0    %%t6_last
    R4_GLOBAL_LOAD_B32   32, 10, 40, 0
    R4_GLOBAL_LOAD_B128  34, 10, 40, 8
    R4_GLOBAL_LOAD_B128  38, 10, 40, 24
%%t6_last:
    Q8_DOT32_BANK        7, 13, 14, 18, 22, 24, 28
    R4_S_CMP_LT_U32      R_IMM(7), 25
    R4_S_CBRANCH_SCC0    %%eval_done
    R4_S_WAIT_LOADCNT    0

    Q8_DOT32_BANK        8, 13, 14, 18, 32, 34, 38
%%eval_done:
%endmacro

    ; Load kernargs
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    R4_S_LOAD_B128       12, 0, 32                  ; s12=B, s13=y_stride, s14=x_stride, s15=flags
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; Wave and lane geometry: wave_id (s49), lane (v44), sub_row (v45), k_lane (v12)
    R4_V_LSHRREV_B32_E32 44, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 49, 44                   ; s49 = wave_id (0..3)
    R4_V_AND_B32_E32     44, R_IMM(31), 0           ; lane (0..31)
    R4_V_LSHRREV_B32_E32 45, R_IMM(3), 44           ; sub_row (0..3)
    R4_V_AND_B32_E32     12, R_IMM(7), 44           ; v12 = k_lane (0..7)

    ; wave_row_base = tgid * 16 + wave_id * 4 -> s50
    R4_S_LSHL_B32        50, 2, R_IMM(4)
    R4_S_LSHL_B32        18, 49, R_IMM(2)
    R4_S_ADD_CO_U32      50, 50, 18

    ; Per-lane row bounds mask -> s46; exit if entire wave is out of bounds
    R4_V_ADD_NC_U32_E32  46, 50, 45                 ; row = wave_row_base + sub_row
    R4_V_CMP_GT_U32_E32  10, 46                     ; M > row
    R4_S_MOV_B32         46, S_VCC_LO
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; Store mask: (k_lane == 0) & (row < M) -> s48
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 12
    R4_S_AND_B32         48, S_VCC_LO, 46

    ; n_blks = K >> 5 -> s16; n_full = n_blks & ~7 -> s47; row_bytes = n_blks * 34 -> s17
    R4_S_LSHR_B32        16, 11, R_IMM(5)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_S_AND_B32         47, 16, R_NEG(8)
    R4_S_MUL_I32         17, 16, R_IMM(34)

    ; W_wave_base = W_q8_0 + wave_row_base * row_bytes -> s[20:21]
    R4_S_MUL_I32         18, 50, 17
    R4_S_MUL_HI_U32      19, 50, 17
    R4_S_ADD_CO_U32      20, 6, 18
    R4_S_ADD_CO_CI_U32   21, 7, 19

    ; Save x_base in s[22:23]; y_pass_base = y_f32 + wave_row_base * 4 -> s[42:43]
    R4_S_MOV_B32         22, 8
    R4_S_MOV_B32         23, 9
    R4_S_LSHL_B32        18, 50, R_IMM(2)
    R4_S_LSHR_B32        19, 50, R_IMM(30)
    R4_S_ADD_CO_U32      42, 4, 18
    R4_S_ADD_CO_CI_U32   43, 5, 19

    ; Initial per-lane byte offsets saved in v60 (W) and v61 (X)
    R4_S_MOV_B32_LIT     44, 272                    ; 8 * 34 B/iter for W
    R4_S_MOV_B32_LIT     45, 320                    ; 8 * 40 B/iter for x
    R4_V_MUL_LO_U32      60, R_VSRC(45), 17         ; sub_row * row_bytes
    R4_V_MUL_LO_U32      46, R_VSRC(12), R_IMM(34)  ; k_lane * 34
    R4_V_ADD_NC_U32_E32  60, R_VSRC(60), 46         ; v60 = initial W lane offset
    R4_V_MUL_LO_U32      61, R_VSRC(12), R_IMM(40)  ; v61 = initial x lane offset
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 45           ; v11 = y lane offset (sub_row * 4)

    R4_S_MOV_B32         24, R_IMM(0)               ; s24 = b0 = 0

.pass_loop:
    ; n_tok = min(8, B - b0) -> s25
    R4_S_SUB_CO_U32      25, 12, 24
    R4_S_CMP_LT_U32      25, R_IMM(9)
    R4_S_CBRANCH_SCC1    .ntok_ok
    R4_S_MOV_B32         25, R_IMM(8)
.ntok_ok:
    R4_S_MOV_B32         6, 20                      ; s[6:7] = W_cur
    R4_S_MOV_B32         7, 21
    R4_S_MUL_I32         18, 24, 14
    R4_S_MUL_HI_U32      19, 24, 14
    R4_S_ADD_CO_U32      8, 22, 18                  ; s[8:9] = x[b0]
    R4_S_ADD_CO_CI_U32   9, 23, 19
    R4_V_MOV_B32_E32     9, R_VSRC(60)
    R4_V_MOV_B32_E32     10, R_VSRC(61)

    R4_S_CMP_EQ_U32      25, R_IMM(1)
    R4_S_CBRANCH_SCC0    .multi_tok

    ; =========================================================================
    ; Single-token path (B == 1 or tail token): true 2-deep (loadcnt 6) pipeline
    ; =========================================================================
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_S_MOV_B32         26, R_IMM(0)               ; s26 = blk_base

    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC1    .b1_tail_chk

    R4_S_AND_SAVEEXEC_B32 27, 46
    LOAD_B1_BANK         13, 14, 18, 22, 24, 28     ; prefetch iter 0 -> Bank A
    R4_S_ADD_CO_U32      6, 6, 44
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 45
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_MOV_B32         26, R_IMM(8)

    R4_S_CMP_LT_U32      26, 47
    R4_S_CBRANCH_SCC0    .b1_finish_a_only

    LOAD_B1_BANK         2, 32, 36, 3, 4, 40        ; prefetch iter 1 -> Bank B (12 loads in flight)
    R4_S_ADD_CO_U32      6, 6, 44
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 45
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_MOV_B32         26, R_IMM(16)

.b1_pipe:
    R4_S_CMP_LT_U32      26, 47
    R4_S_CBRANCH_SCC0    .b1_drain_ab

    R4_S_WAIT_LOADCNT    6                          ; Bank A ready; Bank B (6 loads) in flight
    R4_V_CVT_F32_F16_E32 13, R_VSRC(13)
    Q8_DOT32_BANK        1, 13, 14, 18, 22, 24, 28  ; compute Bank A
    LOAD_B1_BANK         13, 14, 18, 22, 24, 28     ; prefetch iter -> Bank A
    R4_S_ADD_CO_U32      6, 6, 44
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 45
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, R_IMM(8)

    R4_S_CMP_LT_U32      26, 47
    R4_S_CBRANCH_SCC0    .b1_drain_ba

    R4_S_WAIT_LOADCNT    6                          ; Bank B ready; Bank A (6 loads) in flight
    R4_V_CVT_F32_F16_E32 2, R_VSRC(2)
    Q8_DOT32_BANK        1, 2, 32, 36, 3, 4, 40     ; compute Bank B
    LOAD_B1_BANK         2, 32, 36, 3, 4, 40        ; prefetch iter -> Bank B
    R4_S_ADD_CO_U32      6, 6, 44
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 45
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, R_IMM(8)
    R4_S_BRANCH          .b1_pipe

.b1_drain_ab:
    R4_S_WAIT_LOADCNT    6
    R4_V_CVT_F32_F16_E32 13, R_VSRC(13)
    Q8_DOT32_BANK        1, 13, 14, 18, 22, 24, 28
    R4_S_WAIT_LOADCNT    0
    R4_V_CVT_F32_F16_E32 2, R_VSRC(2)
    Q8_DOT32_BANK        1, 2, 32, 36, 3, 4, 40
    R4_S_BRANCH          .b1_pipe_done

.b1_drain_ba:
    R4_S_WAIT_LOADCNT    6
    R4_V_CVT_F32_F16_E32 2, R_VSRC(2)
    Q8_DOT32_BANK        1, 2, 32, 36, 3, 4, 40
    R4_S_WAIT_LOADCNT    0
    R4_V_CVT_F32_F16_E32 13, R_VSRC(13)
    Q8_DOT32_BANK        1, 13, 14, 18, 22, 24, 28
    R4_S_BRANCH          .b1_pipe_done

.b1_finish_a_only:
    R4_S_WAIT_LOADCNT    0
    R4_V_CVT_F32_F16_E32 13, R_VSRC(13)
    Q8_DOT32_BANK        1, 13, 14, 18, 22, 24, 28

.b1_pipe_done:
    R4_S_MOV_B32         S_EXEC_LO, 27

.b1_tail_chk:
    R4_S_CMP_LT_U32      26, 16
    R4_S_CBRANCH_SCC0    .b1_reduce
    R4_V_ADD_NC_U32_E32  46, 26, 12
    R4_V_CMP_GT_U32_E32  16, 46
    R4_S_AND_B32         18, S_VCC_LO, 46
    R4_S_AND_SAVEEXEC_B32 27, 18
    LOAD_B1_BANK         13, 14, 18, 22, 24, 28
    R4_S_WAIT_LOADCNT    0
    R4_V_CVT_F32_F16_E32 13, R_VSRC(13)
    Q8_DOT32_BANK        1, 13, 14, 18, 22, 24, 28
    R4_S_MOV_B32         S_EXEC_LO, 27

.b1_reduce:
    R4_V_ADD_F32_DPP     1, 1, 1, 0x00B1
    R4_V_ADD_F32_DPP     1, 1, 1, 0x004E
    R4_V_ADD_F32_DPP     1, 1, 1, 0x0164

    R4_S_AND_SAVEEXEC_B32 27, 48
    R4_COLL_S_BITCMP1_B32 15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .b1_store_go
    R4_GLOBAL_LOAD_B32   44, 11, 42, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 44
.b1_store_go:
    R4_GLOBAL_STORE_B32  11, 1, 42, 0
    R4_S_MOV_B32         S_EXEC_LO, 27
    R4_S_BRANCH          .next_pass

    ; =========================================================================
    ; Multi-token path (n_tok = 2..8): share W across up to 8 tokens
    ; =========================================================================
.multi_tok:
    R4_S_ADD_CO_U32      28, 8, 14                  ; tok 1
    R4_S_ADD_CO_CI_U32   29, 9, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 14                 ; tok 2
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_S_ADD_CO_U32      32, 30, 14                 ; tok 3
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)
    R4_S_ADD_CO_U32      34, 32, 14                 ; tok 4
    R4_S_ADD_CO_CI_U32   35, 33, R_IMM(0)
    R4_S_ADD_CO_U32      36, 34, 14                 ; tok 5
    R4_S_ADD_CO_CI_U32   37, 35, R_IMM(0)
    R4_S_ADD_CO_U32      38, 36, 14                 ; tok 6
    R4_S_ADD_CO_CI_U32   39, 37, R_IMM(0)
    R4_S_ADD_CO_U32      40, 38, 14                 ; tok 7
    R4_S_ADD_CO_CI_U32   41, 39, R_IMM(0)

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)

    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC1    .bn_tail_chk

    R4_S_AND_SAVEEXEC_B32 27, 46

    ; Fast branchless double-buffered W path for n_tok == 8
    R4_S_CMP_EQ_U32      25, R_IMM(8)
    R4_S_CBRANCH_SCC0    .bn_loop

    ; Prologue: issue W[0] (W0) + X[0, tok 0] (X0) + X[0, tok 1] (X1)
    R4_GLOBAL_LOAD_U16   13, 9, 6, 0
    R4_GLOBAL_LOAD_B128  14, 9, 6, 2
    R4_GLOBAL_LOAD_B128  18, 9, 6, 18
    R4_GLOBAL_LOAD_B32   22, 10, 8, 0
    R4_GLOBAL_LOAD_B128  23, 10, 8, 8
    R4_GLOBAL_LOAD_B128  27, 10, 8, 24
    R4_GLOBAL_LOAD_B32   31, 10, 28, 0
    R4_GLOBAL_LOAD_B128  32, 10, 28, 8
    R4_GLOBAL_LOAD_B128  36, 10, 28, 24

.bn8_loop:
    R4_S_ADD_CO_U32      26, 26, R_IMM(8)
    R4_S_CMP_LT_U32      26, 47
    R4_S_CBRANCH_SCC0    .bn8_last_a
    BN8_STEP             13, 14, 18, 49, 50, 54, 1

    R4_S_ADD_CO_U32      26, 26, R_IMM(8)
    R4_S_CMP_LT_U32      26, 47
    R4_S_CBRANCH_SCC0    .bn8_last_b
    BN8_STEP             49, 50, 54, 13, 14, 18, 1
    R4_S_BRANCH          .bn8_loop

.bn8_last_a:
    BN8_STEP             13, 14, 18, 49, 50, 54, 0
    R4_S_BRANCH          .bn_loop_done

.bn8_last_b:
    BN8_STEP             49, 50, 54, 13, 14, 18, 0
    R4_S_BRANCH          .bn_loop_done

    ; Generic n_tok = 2..7 loop (advances v9, v10 instead of 9 SGPR pairs)
.bn_loop:
    BN_EVAL_BLK
    R4_V_ADD_NC_U32_E32  9, 44, 9
    R4_V_ADD_NC_U32_E32  10, 45, 10
    R4_S_ADD_CO_U32      26, 26, R_IMM(8)
    R4_S_CMP_LT_U32      26, 47
    R4_S_CBRANCH_SCC1    .bn_loop

.bn_loop_done:
    R4_S_MOV_B32         S_EXEC_LO, 27

.bn_tail_chk:
    R4_S_CMP_LT_U32      26, 16
    R4_S_CBRANCH_SCC0    .bn_reduce
    R4_V_ADD_NC_U32_E32  46, 26, 12
    R4_V_CMP_GT_U32_E32  16, 46
    R4_S_AND_B32         18, S_VCC_LO, 46
    R4_S_AND_SAVEEXEC_B32 27, 18
    BN_EVAL_BLK
    R4_S_MOV_B32         S_EXEC_LO, 27

.bn_reduce:
    DPP_RED8_4           1, 2, 3, 4
    R4_S_CMP_LT_U32      R_IMM(4), 25
    R4_S_CBRANCH_SCC0    .bn_store
    DPP_RED8_4           5, 6, 7, 8

.bn_store:
    R4_S_AND_SAVEEXEC_B32 27, 48
    R4_COLL_S_BITCMP1_B32 15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .bn_store_direct

    R4_S_MOV_B32         4, 42
    R4_S_MOV_B32         5, 43
    R4_GLOBAL_LOAD_B32   13, 11, 4, 0
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B32   14, 11, 4, 0
    R4_S_CMP_LT_U32      R_IMM(2), 25
    R4_S_CBRANCH_SCC0    .bn_acc_wait
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B32   15, 11, 4, 0
    R4_S_CMP_LT_U32      R_IMM(3), 25
    R4_S_CBRANCH_SCC0    .bn_acc_wait
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B32   16, 11, 4, 0
    R4_S_CMP_LT_U32      R_IMM(4), 25
    R4_S_CBRANCH_SCC0    .bn_acc_wait
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B32   17, 11, 4, 0
    R4_S_CMP_LT_U32      R_IMM(5), 25
    R4_S_CBRANCH_SCC0    .bn_acc_wait
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B32   18, 11, 4, 0
    R4_S_CMP_LT_U32      R_IMM(6), 25
    R4_S_CBRANCH_SCC0    .bn_acc_wait
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B32   19, 11, 4, 0
    R4_S_CMP_LT_U32      R_IMM(7), 25
    R4_S_CBRANCH_SCC0    .bn_acc_wait
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B32   20, 11, 4, 0

.bn_acc_wait:
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 13
    R4_V_ADD_F32_E32     2, R_VSRC(2), 14
    R4_V_ADD_F32_E32     3, R_VSRC(3), 15
    R4_V_ADD_F32_E32     4, R_VSRC(4), 16
    R4_V_ADD_F32_E32     5, R_VSRC(5), 17
    R4_V_ADD_F32_E32     6, R_VSRC(6), 18
    R4_V_ADD_F32_E32     7, R_VSRC(7), 19
    R4_V_ADD_F32_E32     8, R_VSRC(8), 20

.bn_store_direct:
    R4_S_MOV_B32         4, 42
    R4_S_MOV_B32         5, 43
    R4_GLOBAL_STORE_B32  11, 1, 4, 0
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  11, 2, 4, 0
    R4_S_CMP_LT_U32      R_IMM(2), 25
    R4_S_CBRANCH_SCC0    .bn_store_done
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  11, 3, 4, 0
    R4_S_CMP_LT_U32      R_IMM(3), 25
    R4_S_CBRANCH_SCC0    .bn_store_done
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  11, 4, 4, 0
    R4_S_CMP_LT_U32      R_IMM(4), 25
    R4_S_CBRANCH_SCC0    .bn_store_done
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  11, 5, 4, 0
    R4_S_CMP_LT_U32      R_IMM(5), 25
    R4_S_CBRANCH_SCC0    .bn_store_done
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  11, 6, 4, 0
    R4_S_CMP_LT_U32      R_IMM(6), 25
    R4_S_CBRANCH_SCC0    .bn_store_done
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  11, 7, 4, 0
    R4_S_CMP_LT_U32      R_IMM(7), 25
    R4_S_CBRANCH_SCC0    .bn_store_done
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  11, 8, 4, 0

.bn_store_done:
    R4_S_MOV_B32         S_EXEC_LO, 27

.next_pass:
    R4_S_ADD_CO_U32      24, 24, R_IMM(8)
    R4_S_CMP_LT_U32      24, 12
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        18, 13, R_IMM(3)
    R4_S_LSHR_B32        19, 13, R_IMM(29)
    R4_S_ADD_CO_U32      42, 42, 18
    R4_S_ADD_CO_CI_U32   43, 43, 19
    R4_S_BRANCH          .pass_loop

.done:
    R4_S_ENDPGM
