; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_head_screen_2bit_ik.asm
; RDNA4 (gfx1201) 1-Lane-Per-Row 2-Bit LM-Head Screen (K=2304, M=200058, B=1..8)
;
; 1563 WGs (128 rows/WG), block_x = 128 (4 Wave32s), 32 VGPRs, 2048 B LDS.
; W_2bit chunk layout (78,336 B/chunk = 18 groups x 4,352 B/group):
;   +0..+255     : scales[128]   (f16)
;   +256..+2303  : codes_lo[128] (u32x4 per row, elements 0..63)
;   +2304..+4351 : codes_hi[128] (u32x4 per row, elements 64..127)
; Rows >= M are masked to -2^99 prior to chunk argmax reduction.
;
; Kernarg (48B):
;   +0x00: u64 p_val      (f32[B, n_chunks], stride n_chunks*4)
;   +0x08: u64 p_idx      (u32[B, n_chunks], stride n_chunks*4)
;   +0x10: u64 W_2bit     (n_chunks * 78336 bytes)
;   +0x18: u64 x_q8_base  (B tokens, stride x_stride = 2880 B)
;   +0x20: u32 M          (200058)
;   +0x24: u32 n_chunks   (1563)
;   +0x28: u32 B          (1..8)
;   +0x2C: u32 x_stride   (2880)
; Launch: block_x = 128, grid_x = n_chunks * 128, lds_bytes = 2048
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 48, 2048, 32, 0, 0x80
times (256 - 64) db 0

; Unpack 64-bit packed 2-bit codes (v_lo, v_hi) -> v16..v23 using s19 = 0x03030303
%macro UNPACK_64B_TO_8 2
    R4_V_AND_B32_E32     16, 19, %1
    R4_V_LSHRREV_B32_E32 17, R_IMM(2), %1
    R4_V_LSHRREV_B32_E32 18, R_IMM(4), %1
    R4_V_LSHRREV_B32_E32 19, R_IMM(6), %1
    R4_V_AND_B32_E32     17, 19, 17
    R4_V_AND_B32_E32     18, 19, 18
    R4_V_AND_B32_E32     19, 19, 19

    R4_V_AND_B32_E32     20, 19, %2
    R4_V_LSHRREV_B32_E32 21, R_IMM(2), %2
    R4_V_LSHRREV_B32_E32 22, R_IMM(4), %2
    R4_V_LSHRREV_B32_E32 23, R_IMM(6), %2
    R4_V_AND_B32_E32     21, 19, 21
    R4_V_AND_B32_E32     22, 19, 22
    R4_V_AND_B32_E32     23, 19, 23
%endmacro

%macro SLOAD_X_BLK 4
    R4_S_LOAD_B64        %3, %1, (%2 + 0)
    R4_S_LOAD_B256       %4, %1, (%2 + 8)
%endmacro

; Interleaved DP4A for two tokens against unpacked codes in v16..v23
%macro Q2_SMEM_2TOK_BANK 6
    R4_V_DOT4_I32_I8     24, R_VSRC(16), (%4+0), R_IMM(0)
    R4_V_DOT4_I32_I8     25, R_VSRC(16), (%6+0), R_IMM(0)
    R4_V_DOT4_I32_I8     24, R_VSRC(17), (%4+1), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(17), (%6+1), R_VSRC(25)
    R4_V_DOT4_I32_I8     24, R_VSRC(18), (%4+2), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(18), (%6+2), R_VSRC(25)
    R4_V_DOT4_I32_I8     24, R_VSRC(19), (%4+3), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(19), (%6+3), R_VSRC(25)
    R4_V_DOT4_I32_I8     24, R_VSRC(20), (%4+4), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(20), (%6+4), R_VSRC(25)
    R4_V_DOT4_I32_I8     24, R_VSRC(21), (%4+5), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(21), (%6+5), R_VSRC(25)
    R4_V_DOT4_I32_I8     24, R_VSRC(22), (%4+6), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(22), (%6+6), R_VSRC(25)
    R4_V_DOT4_I32_I8     24, R_VSRC(23), (%4+7), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(23), (%6+7), R_VSRC(25)

    R4_V_CVT_F32_I32_E32 24, R_VSRC(24)
    R4_V_CVT_F32_I32_E32 25, R_VSRC(25)
    R4_V_MUL_F32_E32     24, (%3+0), 24
    R4_V_MUL_F32_E32     25, (%5+0), 25
    R4_V_FMAC_F32_E32    24, (%3+1), 26
    R4_V_FMAC_F32_E32    25, (%5+1), 26
    R4_V_FMAC_F32_E32    %1, R_VSRC(3), 24
    R4_V_FMAC_F32_E32    %2, R_VSRC(3), 25
%endmacro

%macro EVAL_8TOK_BLK 1
    SLOAD_X_BLK          20, %1, 40, 44
    SLOAD_X_BLK          22, %1, 52, 56
    SLOAD_X_BLK          24, %1, 64, 68
    SLOAD_X_BLK          26, %1, 76, 80
    R4_S_WAIT_KMCNT      0
    Q2_SMEM_2TOK_BANK    8,  9, 40, 44, 52, 56
    Q2_SMEM_2TOK_BANK    10, 11, 64, 68, 76, 80

    SLOAD_X_BLK          28, %1, 40, 44
    SLOAD_X_BLK          30, %1, 52, 56
    SLOAD_X_BLK          32, %1, 64, 68
    SLOAD_X_BLK          34, %1, 76, 80
    R4_S_WAIT_KMCNT      0
    Q2_SMEM_2TOK_BANK    12, 13, 40, 44, 52, 56
    Q2_SMEM_2TOK_BANK    14, 15, 64, 68, 76, 80
%endmacro

; Initialize token t pointer in s[20+2*t : 21+2*t], clamped to tok 0 if t >= B
%macro SET_TOK_PTR 1
    R4_S_CMP_LT_U32      R_IMM(%1), 14
    R4_S_CBRANCH_SCC0    %%clamp
    R4_S_MUL_I32         18, R_IMM(%1), 15
    R4_S_ADD_CO_U32      (20 + 2 * (%1)), 10, 18
    R4_S_ADD_CO_CI_U32   (21 + 2 * (%1)), 11, R_IMM(0)
    R4_S_BRANCH          %%done_p
%%clamp:
    R4_S_MOV_B32         (20 + 2 * (%1)), 10
    R4_S_MOV_B32         (21 + 2 * (%1)), 11
%%done_p:
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = chunk id
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=W_2bit, s[10:11]=x0
    R4_S_LOAD_B128       12, 0, 32                  ; s12=M, s13=n_chunks, s14=B, s15=x_stride
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_S_LSHL_B32        16, 2, R_IMM(7)            ; row_base = tgid * 128
    R4_S_CMP_GE_U32      16, 12
    R4_S_CBRANCH_SCC1    .done

    R4_S_MOV_B32_LIT     17, 78336                  ; 18 * 4352 B/chunk
    R4_S_MUL_I32         18, 2, 17
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Clamp B to 8
    R4_S_CMP_LT_U32      14, R_IMM(9)
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_MOV_B32         14, R_IMM(8)
.b_ok:

    R4_S_MOV_B32         20, 10
    R4_S_MOV_B32         21, 11
    SET_TOK_PTR          1
    SET_TOK_PTR          2
    SET_TOK_PTR          3
    SET_TOK_PTR          4
    SET_TOK_PTR          5
    SET_TOK_PTR          6
    SET_TOK_PTR          7

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 0             ; v2 = tid * 2
    R4_V_MOV_B32_LIT     26, 0xBFC00000             ; v26 = -1.5f

%assign _t 0
%rep 8
    R4_V_MOV_B32_E32     (8 + _t), R_IMM(0)
%assign _t (_t + 1)
%endrep

    ; Prefetch group 0
    R4_GLOBAL_LOAD_U16   27, 2, 8, 0
    R4_GLOBAL_LOAD_B128  4,  1, 8, 256
    R4_GLOBAL_LOAD_B128  28, 1, 8, 2304

    R4_S_MOV_B32_LIT     19, 0x03030303
    R4_S_MOV_B32_LIT     36, 4352
    R4_S_MOV_B32_LIT     37, 160                    ; 4 Q8_1 blocks = 160 B
    R4_S_MOV_B32         38, R_IMM(0)               ; g = 0..17

.g_loop:
    R4_S_WAIT_LOADCNT    0
    R4_V_CVT_F32_F16_E32 3, R_VSRC(27)

    UNPACK_64B_TO_8      4, 5
    EVAL_8TOK_BLK        0

    UNPACK_64B_TO_8      6, 7
    EVAL_8TOK_BLK        40

    UNPACK_64B_TO_8      28, 29
    EVAL_8TOK_BLK        80

    UNPACK_64B_TO_8      30, 31

    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(18)
    R4_S_CBRANCH_SCC0    .no_gpf
    R4_S_ADD_CO_U32      8, 8, 36
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_U16   27, 2, 8, 0
    R4_GLOBAL_LOAD_B128  4,  1, 8, 256
    R4_GLOBAL_LOAD_B128  28, 1, 8, 2304
.no_gpf:

    EVAL_8TOK_BLK        120

%assign _t 0
%rep 8
    R4_S_ADD_CO_U32      (20 + 2*_t), (20 + 2*_t), 37
    R4_S_ADD_CO_CI_U32   (21 + 2*_t), (21 + 2*_t), R_IMM(0)
%assign _t (_t + 1)
%endrep

    R4_S_CMP_LT_U32      38, R_IMM(18)
    R4_S_CBRANCH_SCC1    .g_loop

    ; Mask rows >= M to -2^99
    R4_V_ADD_NC_U32_E32  16, 16, 0                  ; global row idx
    R4_V_MOV_B32_LIT     17, 0xF1000000
    R4_V_CMP_GT_U32_E32  12, 16
%assign _t 0
%rep 8
    R4_V_CNDMASK_B32_E32 (8 + _t), R_VSRC(17), (8 + _t)
%assign _t (_t + 1)
%endrep

    ; Wave32 argmax reduction per token -> LDS
    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0
    R4_V_LSHLREV_B32_E32 3, R_IMM(2),  2

    R4_V_XOR_B32_E32     24, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 24, R_IMM(2),  24
    R4_V_XOR_B32_E32     25, R_IMM(8),  1
    R4_V_LSHLREV_B32_E32 25, R_IMM(2),  25
    R4_V_XOR_B32_E32     26, R_IMM(4),  1
    R4_V_LSHLREV_B32_E32 26, R_IMM(2),  26
    R4_V_XOR_B32_E32     27, R_IMM(2),  1
    R4_V_LSHLREV_B32_E32 27, R_IMM(2),  27
    R4_V_XOR_B32_E32     28, R_IMM(1),  1
    R4_V_LSHLREV_B32_E32 28, R_IMM(2),  28

%assign _t 0
%rep 8
    R4_V_MOV_B32_E32     20, R_VSRC(8 + _t)
    R4_V_MOV_B32_E32     21, R_VSRC(16)
%assign _s 0
%rep 5
    R4_DS_BPERMUTE_B32   22, (24 + _s), 20
    R4_DS_BPERMUTE_B32   23, (24 + _s), 21
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(22), 20
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 22
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 23
%assign _s (_s + 1)
%endrep
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_DS_STORE_B32      3, 20, (_t * 16)
    R4_DS_STORE_B32      3, 21, (128 + _t * 16)
    R4_S_MOV_B32         S_EXEC_LO, 28
%assign _t (_t + 1)
%endrep

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Lanes 0..B-1 merge 4 wave winners and store partials
    R4_V_CMP_GT_U32_E32  14, 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_DS_LOAD_B32       20, 3, 0
    R4_DS_LOAD_B32       21, 3, 128
    R4_DS_LOAD_B32       22, 3, 4
    R4_DS_LOAD_B32       23, 3, 132
    R4_DS_LOAD_B32       24, 3, 8
    R4_DS_LOAD_B32       25, 3, 136
    R4_DS_LOAD_B32       26, 3, 12
    R4_DS_LOAD_B32       27, 3, 140
    R4_S_WAIT_DSCNT      0

    R4_V_CMP_GT_F32_E32  R_VSRC(22), 20
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 22
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 23

    R4_V_CMP_GT_F32_E32  R_VSRC(26), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 26
    R4_V_CNDMASK_B32_E32 25, R_VSRC(25), 27

    R4_V_CMP_GT_F32_E32  R_VSRC(24), 20
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 24
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 25

    R4_V_MUL_LO_U32      22, R_VSRC(0), 13          ; tok * n_chunks
    R4_V_ADD_NC_U32_E32  22, 2, 22                  ; + tgid
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22           ; * 4
    R4_GLOBAL_STORE_B32  22, 20, 4, 0
    R4_GLOBAL_STORE_B32  22, 21, 6, 0

.done:
    R4_S_ENDPGM
