; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; ============================================================================
; serving/stq/k_stq_head_screen_2bit.asm - RDNA4 (gfx1201) Self-Contained
; 2-Bit Lloyd-Max LM Head Screen (B = 1..8, any N/K multiples of 128)
;
; Takes raw f32 x[B, K], quantizes each 128-elem group into 4 q8_1 blocks in
; 2 KiB LDS (1 Wave32 per 32-elem block), evaluates 128 vocab rows per WG
; (1 lane = 1 row) via v_dot4_i32_i8 against W_2bit, and writes per-chunk
; max score and row index for each token.
;
; Kernarg (48B):
;   +0x00: u64 partials_val  (f32[B * n_chunks], stride n_chunks * 4)
;   +0x08: u64 partials_idx  (u32[B * n_chunks], stride n_chunks * 4)
;   +0x10: u64 W_2bit        (n_chunks * (K/128) * 4352 bytes)
;   +0x18: u64 x_f32         (f32[B, K], unrotated)
;   +0x20: u32 N             (vocab size, multiple of 128)
;   +0x24: u32 K             (hidden dim, multiple of 128)
;   +0x28: u32 n_tok         (B in 1..8)
;   +0x2C: u32 reserved
;
; Launch: block_x = 128 (4 Wave32s), grid_x = (N/128) * 128, lds_bytes = 2048
; VGPRs: 48 (v0..v47)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"

RDNA4_KERNEL_DESC 256, 48, 2048, 48, 0, 0x80
times (256 - 64) db 0

; Unpack 64-bit packed 2-bit codes (v_lo, v_hi) -> v16..v23 (8 x i8x4 in {0,1,2,3})
; Uses s19 = 0x03030303.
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

; Dot unpacked v16..v23 against q8_1 block at LDS offset (v_zero + %2) -> acc %1.
; Uses v3=scale, v26=-1.5f, v44=0. Clobbers v24, v32..v41.
%macro EVAL_1TOK_BLK 2              ; v_acc, lds_off_imm
    R4_DS_LOAD_B64       40, 44, (%2 + 0)           ; v40=dx, v41=sx
    R4_DS_LOAD_B128      32, 44, (%2 + 8)           ; v32..v35 = qx[0..3]
    R4_DS_LOAD_B128      36, 44, (%2 + 24)          ; v36..v39 = qx[4..7]
    R4_S_WAIT_DSCNT      0
    R4_V_DOT4_I32_I8     24, R_VSRC(16), R_VSRC(32), R_IMM(0)
    R4_V_DOT4_I32_I8     24, R_VSRC(17), R_VSRC(33), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(18), R_VSRC(34), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(19), R_VSRC(35), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(20), R_VSRC(36), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(21), R_VSRC(37), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(22), R_VSRC(38), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(23), R_VSRC(39), R_VSRC(24)
    R4_V_CVT_F32_I32_E32 24, R_VSRC(24)
    R4_V_MUL_F32_E32     24, R_VSRC(40), 24
    R4_V_FMAC_F32_E32    24, R_VSRC(41), 26
    R4_V_FMAC_F32_E32    %1, R_VSRC(3),  24
%endmacro

; Evaluate all active tokens (1..8) for block offset %1 (0, 40, 80, 120).
%macro EVAL_ALL_TOK_BLK 1
    EVAL_1TOK_BLK        8,  (0 * 160 + %1)
    R4_S_CMP_EQ_U32      14, R_IMM(1)
    R4_S_CBRANCH_SCC1    %%done
    EVAL_1TOK_BLK        9,  (1 * 160 + %1)
    R4_S_CMP_LT_U32      R_IMM(2), 14
    R4_S_CBRANCH_SCC0    %%done
    EVAL_1TOK_BLK        10, (2 * 160 + %1)
    R4_S_CMP_LT_U32      R_IMM(3), 14
    R4_S_CBRANCH_SCC0    %%done
    EVAL_1TOK_BLK        11, (3 * 160 + %1)
    R4_S_CMP_LT_U32      R_IMM(4), 14
    R4_S_CBRANCH_SCC0    %%done
    EVAL_1TOK_BLK        12, (4 * 160 + %1)
    R4_S_CMP_LT_U32      R_IMM(5), 14
    R4_S_CBRANCH_SCC0    %%done
    EVAL_1TOK_BLK        13, (5 * 160 + %1)
    R4_S_CMP_LT_U32      R_IMM(6), 14
    R4_S_CBRANCH_SCC0    %%done
    EVAL_1TOK_BLK        14, (6 * 160 + %1)
    R4_S_CMP_LT_U32      R_IMM(7), 14
    R4_S_CBRANCH_SCC0    %%done
    EVAL_1TOK_BLK        15, (7 * 160 + %1)
%%done:
%endmacro

    ; --- Load kernargs ---
    R4_S_MOV_B32         2,  S_TTMP9                ; s2 = nb (chunk id)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=W_2bit, s[10:11]=x_f32
    R4_S_LOAD_B128       12, 0, 32                  ; s12=N, s13=K, s14=n_tok, s15=rsv
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        15, 12, R_IMM(7)           ; s15 = n_chunks = N >> 7
    R4_S_LSHR_B32        16, 13, R_IMM(7)           ; s16 = n_groups = K >> 7
    R4_S_CMP_LT_U32      2,  15
    R4_S_CBRANCH_SCC0    .done

    ; Advance W_2bit by nb * n_groups * 4352 (64-bit)
    R4_S_MOV_B32_LIT     17, 4352
    R4_S_MUL_I32         18, 2,  16                 ; nb * n_groups
    R4_S_MUL_HI_U32      20, 18, 17
    R4_S_MUL_I32         18, 18, 17
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  20

    ; Lane / wave geometry for x_f32 quantization
    R4_V_AND_B32_E32     45, R_IMM(31), 0           ; v45 = lane (0..31)
    R4_V_LSHRREV_B32_E32 46, R_IMM(5),  0           ; v46 = wave (0..3)
    R4_V_READFIRSTLANE_B32 21, 46                   ; s21 = wave (0..3)

    R4_V_LSHLREV_B32_E32 1,  R_IMM(4), 0            ; v1 = tid * 16 (codes off)
    R4_V_LSHLREV_B32_E32 2,  R_IMM(1), 0            ; v2 = tid * 2  (scale off)
    R4_V_LSHLREV_B32_E32 43, R_IMM(2), 0            ; v43 = tid * 4 (x_f32 off)
    R4_V_XOR_B32_E32     42, R_IMM(16), 45
    R4_V_LSHLREV_B32_E32 42, R_IMM(2), 42           ; v42 = (lane ^ 16) * 4
    R4_V_MOV_B32_E32     44, R_IMM(0)               ; v44 = 0 (broadcast LDS addr)

    ; Precompute LDS store offset for q8_1 block (wave * 40 + 8 + (lane>>2)*4) -> v47
    R4_S_MUL_I32         22, 21, R_IMM(40)          ; s22 = wave * 40
    R4_V_LSHRREV_B32_E32 47, R_IMM(2), 45           ; lane >> 2 (0..7)
    R4_V_LSHLREV_B32_E32 47, R_IMM(2), 47           ; * 4
    R4_V_ADD_NC_U32_E32  47, R_IMM(8), 47
    R4_V_ADD_NC_U32_E32  47, 22, 47                 ; v47 = wave*40 + 8 + (lane>>2)*4

    ; Zero 8 token accumulators v8..v15
%assign _t 0
%rep 8
    R4_V_MOV_B32_E32     (8 + _t), R_IMM(0)
%assign _t (_t + 1)
%endrep

    ; Prefetch group 0 W_2bit
    R4_GLOBAL_LOAD_U16   27, 2, 8, 0
    R4_GLOBAL_LOAD_B128  4,  1, 8, 256
    R4_GLOBAL_LOAD_B128  28, 1, 8, 2304

    ; Constants
    R4_V_MOV_B32_LIT     26, 0xBFC00000             ; -1.5f
    R4_S_MOV_B32_LIT     19, 0x03030303
    R4_S_MOV_B32_LIT     23, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     24, 0x3C010204             ; 1.0f / 127.0f
    R4_S_MOV_B32_LIT     25, 0x42FE0000             ; +127.0f
    R4_S_MOV_B32_LIT     26, 0xC2FE0000             ; -127.0f
    R4_S_MOV_B32_LIT     27, 4352                   ; W_2bit group stride
    R4_S_LSHL_B32        28, 13, R_IMM(2)           ; x_tok_stride = K * 4
    R4_S_MOV_B32_LIT     29, 512                    ; x group step (128 * 4)
    R4_S_MOV_B32_LIT     36, 255                    ; byte mask 0xFF
    R4_S_MOV_B32         30, R_IMM(0)               ; g = 0 .. n_groups - 1

    ; ========================================================================
    ; Group Loop (128 cols per group)
    ; ========================================================================
.g_loop:
    ; Quantize x_f32[t, g*128 + tid] -> LDS q8_1 for t = 0 .. n_tok - 1
    R4_S_MOV_B32         31, R_IMM(0)               ; t = 0
    R4_S_MOV_B32         32, 10                     ; cur_x lo
    R4_S_MOV_B32         33, 11                     ; cur_x hi
    R4_S_MOV_B32         34, R_IMM(0)               ; t * 160 (LDS tok base)
.qx_loop:
    R4_GLOBAL_LOAD_B32   16, 43, 32, 0
    R4_S_WAIT_LOADCNT    0

    ; Wave32 absmax -> v17, Wave32 sum -> v18
    R4_V_AND_B32_E32     17, 23, 16                 ; |x|
    R4_V_MAX_NUM_F32_DPP 17, 17, 17, 0x00B1
    R4_V_MAX_NUM_F32_DPP 17, 17, 17, 0x004E
    R4_V_MAX_NUM_F32_DPP 17, 17, 17, 0x0164
    R4_V_MAX_NUM_F32_DPP 17, 17, 17, 0x0168
    R4_DS_BPERMUTE_B32   19, 42, 17
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 17, R_VSRC(17), 19         ; amax across all 32 lanes

    R4_V_MOV_B32_E32     18, R_VSRC(16)
    R4_WAVE32_SUM_F32    18, 19                     ; lane 0: sx = sum(x)

    ; dx = amax / 127.0f -> v19; inv_dx = (amax > 0) ? 127.0f / amax : 0 -> v20
    R4_V_MUL_F32_E32     19, 24, 17                 ; dx
    R4_V_RCP_F32_E32     20, R_VSRC(19)             ; 1 / dx
    R4_V_MOV_B32_E32     21, R_IMM(0)
    R4_V_CMP_LT_F32_E32  R_IMM(0), 17               ; 0 < amax?
    R4_V_CNDMASK_B32_E32 20, R_VSRC(21), 20

    ; q = clamp(round(x * inv_dx), -127, 127) -> low 8 bits
    R4_V_MUL_F32_E32     20, R_VSRC(16), 20
    R4_V_RNDNE_F32_E32   20, R_VSRC(20)
    R4_V_MIN_NUM_F32_E32 20, 25, 20
    R4_V_MAX_NUM_F32_E32 20, 26, 20
    R4_V_CVT_I32_F32_E32 20, R_VSRC(20)
    R4_V_AND_B32_E32     20, 36, 20                 ; byte 0

    ; Pack 4 consecutive lanes into i8x4 dword in lanes 0,4,8,12,16,20,24,28
    R4_V_MOV_B32_DPP     21, 20, 0x00B1             ; lane+1 byte
    R4_V_LSHLREV_B32_E32 21, R_IMM(8), 21
    R4_V_OR_B32_E32      20, R_VSRC(20), 21         ; [b0, b1]
    R4_V_MOV_B32_DPP     21, 20, 0x004E             ; lane+2 [b2, b3]
    R4_V_LSHLREV_B32_E32 21, R_IMM(16), 21
    R4_V_OR_B32_E32      20, R_VSRC(20), 21         ; packed i8x4

    ; Store packed qx words (lanes (lane & 3) == 0)
    R4_V_AND_B32_E32     21, R_IMM(3), 45
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 21
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_V_ADD_NC_U32_E32  22, 34, 47
    R4_DS_STORE_B32      22, 20, 0
    R4_S_MOV_B32         S_EXEC_LO, 35

    ; Store (dx, sx) from lane 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 45
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_S_ADD_CO_U32      37, 34, 22                 ; t*160 + wave*40
    R4_V_MOV_B32_E32     22, 37
    R4_DS_STORE_B32      22, 19, 0
    R4_DS_STORE_B32      22, 18, 4
    R4_S_MOV_B32         S_EXEC_LO, 35

    R4_S_ADD_CO_U32      32, 32, 28                 ; cur_x += K * 4
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_MOV_B32_LIT     37, 160
    R4_S_ADD_CO_U32      34, 34, 37
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_LT_U32      31, 14
    R4_S_CBRANCH_SCC1    .qx_loop

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; W_2bit for group g already landed (drained by loadcnt 0 above)
    R4_V_CVT_F32_F16_E32 3,  R_VSRC(27)

    UNPACK_64B_TO_8      4,  5
    EVAL_ALL_TOK_BLK     0

    UNPACK_64B_TO_8      6,  7
    EVAL_ALL_TOK_BLK     40

    UNPACK_64B_TO_8      28, 29
    EVAL_ALL_TOK_BLK     80

    UNPACK_64B_TO_8      30, 31

    ; Prefetch group g+1 W_2bit into v27, v4..v7, v28..v31
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, 16
    R4_S_CBRANCH_SCC0    .no_gpf
    R4_S_ADD_CO_U32      8,  8,  27
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_GLOBAL_LOAD_U16   27, 2, 8, 0
    R4_GLOBAL_LOAD_B128  4,  1, 8, 256
    R4_GLOBAL_LOAD_B128  28, 1, 8, 2304
.no_gpf:

    EVAL_ALL_TOK_BLK     120

    R4_S_ADD_CO_U32      10, 10, 29                 ; x_f32 += 512
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_CMP_LT_U32      30, 16
    R4_S_CBRANCH_SCC0    .g_done
    R4_S_BARRIER
    R4_S_BRANCH          .g_loop
.g_done:

    ; ========================================================================
    ; 1-Barrier Wave32 Argmax for active tokens -> partials_val / partials_idx
    ; ========================================================================
    R4_S_LSHL_B32        17, 2, R_IMM(7)            ; row_base = nb * 128
    R4_V_ADD_NC_U32_E32  16, 17, 0                  ; v16 = global row id
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 46           ; v3 = wave * 4

    ; Precompute 5 bpermute lane-xor addresses in v24..v28
    R4_V_XOR_B32_E32     24, R_IMM(16), 45
    R4_V_LSHLREV_B32_E32 24, R_IMM(2),  24
    R4_V_XOR_B32_E32     25, R_IMM(8),  45
    R4_V_LSHLREV_B32_E32 25, R_IMM(2),  25
    R4_V_XOR_B32_E32     26, R_IMM(4),  45
    R4_V_LSHLREV_B32_E32 26, R_IMM(2),  26
    R4_V_XOR_B32_E32     27, R_IMM(2),  45
    R4_V_LSHLREV_B32_E32 27, R_IMM(2),  27
    R4_V_XOR_B32_E32     28, R_IMM(1),  45
    R4_V_LSHLREV_B32_E32 28, R_IMM(2),  28

    ; Barrier before reusing LDS for wave-max reduction
    R4_S_BARRIER

%assign _t 0
%rep 8
    R4_S_CMP_LT_U32      R_IMM(_t), 14
    R4_S_CBRANCH_SCC0    .skip_red_%[_t]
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
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 45
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_DS_STORE_B32      3, 20, (_t * 16)
    R4_DS_STORE_B32      3, 21, (128 + _t * 16)
    R4_S_MOV_B32         S_EXEC_LO, 35
.skip_red_%[_t]:
%assign _t (_t + 1)
%endrep

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Lanes 0..n_tok-1 reduce the 4 wave winners and write partials
    R4_V_CMP_GT_U32_E32  14, 0                      ; n_tok > tid
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 3,  R_IMM(4), 0            ; tok * 16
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

    ; Global store offset = (tok * n_chunks + nb) * 4
    R4_V_MUL_LO_U32      22, R_VSRC(0), 15
    R4_V_ADD_NC_U32_E32  22, 2, 22
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22
    R4_GLOBAL_STORE_B32  22, 20, 4, 0
    R4_GLOBAL_STORE_B32  22, 21, 6, 0

.done:
    R4_S_ENDPGM
