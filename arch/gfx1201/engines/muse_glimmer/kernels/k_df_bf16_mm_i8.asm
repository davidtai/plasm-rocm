; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/muse_glimmer/kernels/k_df_bf16_mm_i8.asm
; Pure-NASM RDNA4 (gfx1201) 4-Wave Hardware INT8-WMMA BF16 x F32 GEMM
; for DFlash-2 conv_proj (M=1664, K=6656) & selector_hidden (M=256, K=6656)
;
; Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
;   - Exact 32B kernarg ABI of k_df_bf16_mm.asm
;   - Tile: BN = 64 (4 Wave32s x 16 rows/wave), BM = 16 (16 tokens/tile), BK = 32.
;   - Shapes: M in {256, 1664} -> exact multiples of 64 (4, 26 tiles, 0% padding);
;     K = 6656 -> exact multiple of 32 (208 blocks, 0% padding).
;   - Per 32-K block:
;       * All 4 waves cooperatively load & quantize X_f32[16, 32] -> X_i8[16, 32] (512 B LDS)
;         + d_x[16] (64 B LDS) on-the-fly (no standalone quant pass).
;       * Each wave loads W_bf16[16, 32] -> quantizes per-row in registers to W_i8[16, 32]
;         + d_w[16] (via 1x bpermute xor 16).
;       * 2x v_wmma_i32_16x16x16_iu8 (neg_lo:[1,1,0]) -> acc[t] += float(C) * (d_w * d_x[t])
;
; Kernarg (32B):
;   +0x00: u64 y        (float[B, M])
;   +0x08: u64 W_bf16   (bf16[M, 6656], stride 13312 B)
;   +0x10: u64 x_f32    (float[B, 6656], stride 26624 B)
;   +0x18: u32 M        (multiple of 64: 256, 1664)
;   +0x1C: u32 B        (1..64)
; Launch: block_x = 128, grid_x = (M / 64) * ceil(B / 16) * 128, lds_bytes = 640
; VGPRs: 64 (v0..v63)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MAX_NUM_F32_DPP 4
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_STORE_B64 3
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_MIN_U32_E32 3
    dd ((0x13 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; Pack 4 f32 values to i8x4 (see k_gqa_wmma_pf_i8.asm). Clobbers vt0, vt1.
; Uses s25=0xFF, s26=0x42FE0000 (+127), s27=0xC2FE0000 (-127).
%macro Q4_PACK 8                        ; dst, f0, f1, f2, f3, v_inv, vt0, vt1
    R4_V_MUL_F32_E32     %7, R_VSRC(%2), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 26, %7
    R4_V_MAX_NUM_F32_E32 %7, 27, %7
    R4_V_CVT_I32_F32_E32 %1, R_VSRC(%7)
    R4_V_AND_B32_E32     %1, 25, %1

    R4_V_MUL_F32_E32     %7, R_VSRC(%3), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 26, %7
    R4_V_MAX_NUM_F32_E32 %7, 27, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_AND_B32_E32     %8, 25, %8
    R4_V_LSHLREV_B32_E32 %8, R_IMM(8), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8

    R4_V_MUL_F32_E32     %7, R_VSRC(%4), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 26, %7
    R4_V_MAX_NUM_F32_E32 %7, 27, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_AND_B32_E32     %8, 25, %8
    R4_V_LSHLREV_B32_E32 %8, R_IMM(16), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8

    R4_V_MUL_F32_E32     %7, R_VSRC(%5), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 26, %7
    R4_V_MAX_NUM_F32_E32 %7, 27, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_LSHLREV_B32_E32 %8, R_IMM(24), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8
%endmacro

RDNA4_KERNEL_DESC 256, 32, 640, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = bt * n_nb + nb
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=B
    R4_S_WAIT_KMCNT      0

    ; tgid = bt * (M/64) + nb -> bt (s12, 0..3), nb (s13)
    R4_S_LSHR_B32        14, 10, R_IMM(6)           ; n_nb = M / 64
    R4_S_MOV_B32         12, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      2, 2, 14
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:
    R4_S_MOV_B32         13, 2                      ; s13 = nb

    ; b_base = bt * 16 -> s12; b_cnt = min(16, B - b_base) -> s15
    R4_S_LSHL_B32        12, 12, R_IMM(4)
    R4_S_SUB_CO_U32      15, 11, 12
    R4_S_CMP_LT_U32      15, R_IMM(16)
    R4_S_CBRANCH_SCC1    .bcnt_ok
    R4_S_MOV_B32         15, R_IMM(16)
.bcnt_ok:

    ; wave (s16) = tid >> 5; n_wave (s17) = nb * 64 + wave * 16
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..3)
    R4_S_LSHL_B32        17, 13, R_IMM(6)
    R4_S_LSHL_B32        18, 16, R_IMM(4)
    R4_S_ADD_CO_U32      17, 17, 18                 ; s17 = n_wave

    ; Advance W += n_wave * 13312
    R4_S_MOV_B32_LIT     18, 13312
    R4_S_MUL_I32         19, 17, 18
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance X += b_base * 26624
    R4_S_MOV_B32_LIT     19, 26624
    R4_S_MUL_I32         20, 12, 19
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Advance y += b_base * (M * 4) + n_wave * 4
    R4_S_LSHL_B32        21, 10, R_IMM(2)           ; s21 = y_stride = M * 4
    R4_S_MUL_I32         20, 12, 21
    R4_S_LSHL_B32        22, 17, R_IMM(2)
    R4_S_ADD_CO_U32      20, 20, 22
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Constants
    R4_S_MOV_B32_LIT     24, 0xFFFF0000             ; hi16 bf16 mask
    R4_S_MOV_B32_LIT     25, 0xFF
    R4_S_MOV_B32_LIT     26, 0x42FE0000             ; +127.0f
    R4_S_MOV_B32_LIT     27, 0xC2FE0000             ; -127.0f
    R4_S_MOV_B32_LIT     28, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     31, 128                    ; X stride per K=32 step (32 f32 = 128 B)

    ; Per-lane addressing:
    ;   v2 = col = lane & 15; v3 = half = lane >> 4 (0 or 1)
    R4_V_AND_B32_E32     2, R_IMM(15), 1
    R4_V_LSHRREV_B32_E32 3, R_IMM(4), 1

    ; v4 = W_bf16 offset = col * 13312 + half * 32 (each lane loads 16 bf16 = 32 B = 2x b128)
    R4_V_MUL_LO_U32      4, 18, R_VSRC(2)
    R4_V_LSHLREV_B32_E32 5, R_IMM(5), 3
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 5

    ; Cooperative X_f32 loader (128 threads = 16 rows x 8 threads/row, each thread loads 4 f32 = 16 B):
    ;   x_row = tid >> 3 (0..15, clamped to b_cnt - 1); x_col = tid & 7 (0..7 -> k = x_col*4 .. +3)
    ;   Note: 8 threads of x_row are consecutive lanes in a 16-lane half-wave -> 3 DPP max reductions
    R4_V_LSHRREV_B32_E32 5, R_IMM(3), 0             ; x_row (0..15)
    R4_S_SUB_CO_U32      22, 15, R_IMM(1)           ; b_cnt - 1
    R4_V_MIN_U32_E32     6, 22, 5                   ; clamped x_row
    R4_V_MUL_LO_U32      6, 19, R_VSRC(6)           ; clamped_row * 26624
    R4_V_AND_B32_E32     7, R_IMM(7), 0             ; x_col (0..7)
    R4_V_LSHLREV_B32_E32 24, R_IMM(4), 7            ; x_col * 16
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 24           ; v6 = X_f32 global offset

    ; LDS map (640 B):
    ;   0   .. 511 : X_i8[16 rows, 32 B] (v25 = x_row * 32 + x_col * 4 for b32 store)
    ;   512 .. 575 : d_x[16] (f32, 64 B)
    R4_V_LSHLREV_B32_E32 25, R_IMM(5), 5            ; x_row * 32
    R4_V_LSHLREV_B32_E32 24, R_IMM(2), 7            ; x_col * 4
    R4_V_ADD_NC_U32_E32  25, R_VSRC(25), 24         ; v25 = LDS X_i8 store addr
    R4_V_LSHLREV_B32_E32 26, R_IMM(2), 5            ; x_row * 4 (for d_x store at +512)

    ; WMMA A read addr: v27 = col * 32 + half * 8 (k0: +0, k1: +16)
    R4_V_LSHLREV_B32_E32 27, R_IMM(5), 2
    R4_V_LSHLREV_B32_E32 24, R_IMM(3), 3
    R4_V_ADD_NC_U32_E32  27, R_VSRC(27), 24

    ; d_x broadcast read addr: v28 = 512 + half * 32
    R4_V_LSHLREV_B32_E32 28, R_IMM(5), 3
    R4_V_MOV_B32_LIT     24, 512
    R4_V_ADD_NC_U32_E32  28, R_VSRC(28), 24

    ; v29 = (lane ^ 16) * 4 (for W bpermute between half=0 and half=1)
    R4_V_XOR_B32_E32     29, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29

    ; Zero 8 FP32 accumulators v[8:15]
%assign _r 8
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         23, R_IMM(0)               ; blk = 0 .. 207
    R4_S_MOV_B32_LIT     29, 208                    ; 6656 / 32

.k_loop:
    ; 1. Load X_f32 (4 floats) & W_bf16 (16 bf16 = 2x b128)
    R4_GLOBAL_LOAD_B128  32, 6, 8, 0                ; v[32:35] = X_f32[x_row, x_col*4..+3]
    R4_GLOBAL_LOAD_B128  36, 4, 6, 0                ; v[36:39] = W_bf16[col, half*16 + 0..7]
    R4_GLOBAL_LOAD_B128  40, 4, 6, 16               ; v[40:43] = W_bf16[col, half*16 + 8..15]
    R4_S_ADD_CO_U32      6, 6, R_IMM(64)            ; W += 32 bf16 = 64 B
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 31                   ; X += 32 f32 = 128 B
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Wait for X_f32 (W loads stay in flight) -> quantize X_f32 -> X_i8 + d_x in LDS
    R4_S_WAIT_LOADCNT    2
    R4_V_AND_B32_E32     44, 28, 32
    R4_V_AND_B32_E32     45, 28, 33
    R4_V_MAX_NUM_F32_E32 44, R_VSRC(44), 45
    R4_V_AND_B32_E32     45, 28, 34
    R4_V_MAX_NUM_F32_E32 44, R_VSRC(44), 45
    R4_V_AND_B32_E32     45, 28, 35
    R4_V_MAX_NUM_F32_E32 44, R_VSRC(44), 45
    ; 3 DPP max reductions across 8 consecutive lanes (x_col = 0..7)
    R4_V_MAX_NUM_F32_DPP 44, 44, 44, 0x00B1         ; xor 1
    R4_V_MAX_NUM_F32_DPP 44, 44, 44, 0x004E         ; xor 2
    R4_V_MAX_NUM_F32_DPP 44, 44, 44, 0x0164         ; xor 4 -> v44 = amax_x[x_row]

    R4_V_MUL_F32_LIT     45, 0x3C010204, 44         ; d_x = amax_x / 127.0f
    R4_V_RCP_F32_E32     46, R_VSRC(44)
    R4_V_MUL_F32_E32     46, 26, 46
    R4_V_CMP_LT_F32_E32  R_IMM(0), 44
    R4_V_CNDMASK_B32_E32 46, R_IMM(0), 46           ; inv_dx

    Q4_PACK              47, 32, 33, 34, 35, 46, 48, 49
    R4_DS_STORE_B32      25, 47, 0                  ; X_i8 -> LDS

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7                ; x_col == 0?
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_DS_STORE_B32      26, 45, 512                ; d_x -> LDS
    R4_S_MOV_B32         S_EXEC_LO, 30

    ; Wait for W_bf16 -> compute per-row amax_w across half=0 (16 bf16) and half=1 (16 bf16)
    R4_S_WAIT_LOADCNT    0
    R4_V_MOV_B32_E32     44, R_IMM(0)               ; local amax_w
%assign _w 0
%rep 8
    R4_V_LSHLREV_B32_E32 45, R_IMM(16), (36 + _w)
    R4_V_AND_B32_E32     46, 24, (36 + _w)
    R4_V_AND_B32_E32     45, 28, 45
    R4_V_AND_B32_E32     46, 28, 46
    R4_V_MAX_NUM_F32_E32 44, R_VSRC(44), 45
    R4_V_MAX_NUM_F32_E32 44, R_VSRC(44), 46
%assign _w (_w + 1)
%endrep
    R4_DS_BPERMUTE_B32   45, 29, 44
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 44, R_VSRC(44), 45         ; v44 = amax_w[col]

    R4_V_MUL_F32_LIT     50, 0x3C010204, 44         ; v50 = d_w
    R4_V_RCP_F32_E32     51, R_VSRC(44)
    R4_V_MUL_F32_E32     51, 26, 51
    R4_V_CMP_LT_F32_E32  R_IMM(0), 44
    R4_V_CNDMASK_B32_E32 51, R_IMM(0), 51           ; v51 = inv_dw

    ; Quantize 16 bf16 -> 4 packed i8x4 dwords in v[52:55]:
    ;   half=0 holds k=0..15 in v[52:55] (k=0..7 in v52:53, k=8..15 in v54:55)
    ;   half=1 holds k=16..31 in v[52:55] (k=16..23 in v52:53, k=24..31 in v54:55)
%assign _q 0
%rep 4
    R4_V_LSHLREV_B32_E32 44, R_IMM(16), (36 + _q * 2 + 0)
    R4_V_AND_B32_E32     45, 24, (36 + _q * 2 + 0)
    R4_V_LSHLREV_B32_E32 46, R_IMM(16), (36 + _q * 2 + 1)
    R4_V_AND_B32_E32     47, 24, (36 + _q * 2 + 1)
    Q4_PACK              (52 + _q), 44, 45, 46, 47, 51, 48, 49
%assign _q (_q + 1)
%endrep

    ; Swap halves via bpermute xor 16 to form WMMA B-fragments:
    ;   B0 (k=0..15):  half=0 gets own v52:53, half=1 gets peer(half=0) v54:55 -> v[56:57]
    ;   B1 (k=16..31): half=0 gets peer(half=1) v52:53, half=1 gets own v54:55 -> v[58:59]
    R4_DS_BPERMUTE_B32   44, 29, 54
    R4_DS_BPERMUTE_B32   45, 29, 55
    R4_DS_BPERMUTE_B32   46, 29, 52
    R4_DS_BPERMUTE_B32   47, 29, 53
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; ensure X_i8 + d_x visible in LDS

    R4_V_CMP_NE_U32_E32  R_IMM(0), 3                ; vcc = (half != 0)
    R4_V_CNDMASK_B32_E32 56, R_VSRC(52), 44
    R4_V_CNDMASK_B32_E32 57, R_VSRC(53), 45
    R4_V_CNDMASK_B32_E32 58, R_VSRC(46), 54
    R4_V_CNDMASK_B32_E32 59, R_VSRC(47), 55

    ; Load X_i8 A0 (k=0..15 -> v32:33), A1 (k=16..31 -> v34:35) and d_x[half*8+0..7] -> v[36:43]
    R4_DS_LOAD_B64       32, 27, 0
    R4_DS_LOAD_B64       34, 27, 16
    R4_DS_LOAD_B128      36, 28, 0
    R4_DS_LOAD_B128      40, 28, 16
    R4_S_WAIT_DSCNT      2

    ; 2x INT8 WMMA covering all 32 elements -> v[16:23]
    R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(32), R_VSRC(56), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(34), R_VSRC(58), R_VSRC(16)

    R4_S_WAIT_DSCNT      0
%assign _t 0
%rep 8
    R4_V_CVT_F32_I32_E32 (16 + _t), R_VSRC(16 + _t)
    R4_V_MUL_F32_E32     44, R_VSRC(36 + _t), 50
    R4_V_FMA_F32         (8 + _t), R_VSRC(16 + _t), R_VSRC(44), R_VSRC(8 + _t)
%assign _t (_t + 1)
%endrep

    R4_S_BARRIER
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_CMP_LT_U32      23, 29
    R4_S_CBRANCH_SCC1    .k_loop

    ; Store y[b_base + half*8 + t, n_wave + col]
    R4_V_LSHLREV_B32_E32 32, R_IMM(2), 2            ; col * 4
    R4_V_LSHLREV_B32_E32 33, R_IMM(3), 3            ; m = half * 8
    R4_V_MUL_LO_U32      34, 21, R_VSRC(33)         ; m * y_stride
    R4_V_ADD_NC_U32_E32  34, R_VSRC(34), 32

    R4_S_MOV_B32         30, S_EXEC_LO
%assign _t 0
%rep 8
    R4_V_CMP_GT_U32_E32  15, 33                     ; b_cnt > m?
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .st_skip_%[_t]
    R4_GLOBAL_STORE_B32  34, (8 + _t), 4, 0
.st_skip_%[_t]:
    R4_S_MOV_B32         S_EXEC_LO, 30
%if _t < 7
    R4_V_ADD_NC_U32_E32  33, R_IMM(1), 33
    R4_V_ADD_NC_U32_E32  34, 21, 34
%endif
%assign _t (_t + 1)
%endrep

    R4_S_ENDPGM
