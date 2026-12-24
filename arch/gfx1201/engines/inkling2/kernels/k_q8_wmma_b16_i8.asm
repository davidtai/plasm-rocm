; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_q8_wmma_b16_i8.asm
; RDNA4 (gfx1201) Pure INT8-WMMA Q8_0 x Q8_1 GEMM (B = 1..16, zero LDS)
;
; Uses native hardware v_wmma_i32_16x16x16_iu8 (neg_lo:[1,1,0]):
;   - BN = 64 (4 Wave32s/WG x 16 rows/wave), 0 LDS, 0 barriers, 64 VGPRs.
;   - Exact 48B kernarg ABI of k_gemv_q8_fast (supports flags bit 0 accum_add).
;   - Q8_0 (34B/blk) loaded via 1x u16 + 1x b128/lane + 2x ds_bpermute (xor 16).
;   - Q8_1 (40B/blk) loaded directly from L1$ with m = min(lane & 15, B - 1).
;
; Kernarg (48B, matches k_gemv_q8_fast):
;   +0x00: u64 y_f32    (float[B, y_stride/4])
;   +0x08: u64 W_q8_0   (Q8_0[M, K], row stride (K/32)*34 bytes)
;   +0x10: u64 x_q8_1   (Q8_1[B, x_stride/40])
;   +0x18: u32 M        (multiple of 64)
;   +0x1C: u32 K        (multiple of 32)
;   +0x20: u32 B        (1..16)
;   +0x24: u32 y_stride (bytes per token)
;   +0x28: u32 x_stride (bytes per token)
;   +0x2C: u32 flags    (bit 0: accum_add -> y[b, row] += dot)
;
; Launch: block_x = 128, grid_x = (M / 64) * 128, lds_bytes = 0, vgprs = 64
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_MIN_U32_E32 3
    dd ((0x13 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

RDNA4_KERNEL_DESC 256, 48, 0, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = nb (0 .. M/64 - 1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    R4_S_LOAD_B128       12, 0, 32                  ; s12=B, s13=y_stride, s14=x_stride, s15=flags
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        16, 11, R_IMM(5)           ; s16 = blk_total = K / 32

    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0
    R4_V_READFIRSTLANE_B32 23, 2                    ; wave (0..3)

    R4_S_LSHL_B32        24, 2,  R_IMM(6)
    R4_S_LSHL_B32        25, 23, R_IMM(4)
    R4_S_ADD_CO_U32      24, 24, 25                 ; n_wave = nb * 64 + wave * 16

    R4_S_MUL_I32         25, 16, R_IMM(34)          ; w_row_stride = (K / 32) * 34
    R4_S_MUL_I32         26, 24, 25
    R4_S_MUL_HI_U32      27, 24, 25
    R4_S_ADD_CO_U32      6,  6,  26
    R4_S_ADD_CO_CI_U32   7,  7,  27

    R4_V_AND_B32_E32     2, R_IMM(15), 1            ; row (0..15)
    R4_V_LSHRREV_B32_E32 3, R_IMM(4),  1            ; k_half (0 or 1)

    R4_V_MUL_LO_U32      4, R_VSRC(2), 25           ; row * w_row_stride
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 3             ; k_half * 16
    R4_V_ADD_NC_U32_E32  5, R_IMM(2), 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 5            ; w_qs_off

    R4_S_SUB_CO_U32      26, 12, R_IMM(1)           ; B - 1
    R4_V_MIN_U32_E32     24, 26, 2                  ; min(row, B - 1)
    R4_V_MUL_LO_U32      6, R_VSRC(24), 14          ; x_d_off
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 3             ; k_half * 8
    R4_V_ADD_NC_U32_E32  7, R_IMM(8), 7
    R4_V_ADD_NC_U32_E32  7, R_VSRC(6), 7            ; x_qs_off

    R4_V_XOR_B32_E32     25, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 25           ; (lane ^ 16) * 4
    R4_V_LSHLREV_B32_E32 26, R_IMM(5), 3            ; k_half * 32

%assign _r 8
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; Prologue load blk 0
    R4_GLOBAL_LOAD_U16   27, 4, 6, 0
    R4_GLOBAL_LOAD_B128  28, 5, 6, 0
    R4_GLOBAL_LOAD_B32   32, 6, 8, 0
    R4_GLOBAL_LOAD_B64   34, 7, 8, 0
    R4_GLOBAL_LOAD_B64   36, 7, 8, 16
    R4_S_ADD_CO_U32      6, 6, R_IMM(34)
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, R_IMM(40)
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_MOV_B32         28, R_IMM(0)

.blk_loop:
    R4_S_WAIT_LOADCNT    0

    R4_DS_BPERMUTE_B32   38, 25, 30
    R4_DS_BPERMUTE_B32   39, 25, 31
    R4_DS_BPERMUTE_B32   40, 25, 28
    R4_DS_BPERMUTE_B32   41, 25, 29
    R4_V_CVT_F32_F16_E32 51, R_VSRC(27)
    R4_V_MOV_B32_E32     50, R_VSRC(32)
    R4_V_MOV_B32_E32     52, R_VSRC(34)
    R4_V_MOV_B32_E32     53, R_VSRC(35)
    R4_V_MOV_B32_E32     54, R_VSRC(36)
    R4_V_MOV_B32_E32     55, R_VSRC(37)
    R4_S_WAIT_DSCNT      0

    R4_V_CMP_NE_U32_E32  R_IMM(0), 3
    R4_V_CNDMASK_B32_E32 42, R_VSRC(28), 38
    R4_V_CNDMASK_B32_E32 43, R_VSRC(29), 39
    R4_V_CNDMASK_B32_E32 44, R_VSRC(40), 30
    R4_V_CNDMASK_B32_E32 45, R_VSRC(41), 31

    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 16
    R4_S_CBRANCH_SCC0    .no_next_pf
    R4_GLOBAL_LOAD_U16   27, 4, 6, 0
    R4_GLOBAL_LOAD_B128  28, 5, 6, 0
    R4_GLOBAL_LOAD_B32   32, 6, 8, 0
    R4_GLOBAL_LOAD_B64   34, 7, 8, 0
    R4_GLOBAL_LOAD_B64   36, 7, 8, 16
    R4_S_ADD_CO_U32      6, 6, R_IMM(34)
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, R_IMM(40)
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
.no_next_pf:

    R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(52), R_VSRC(42), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(54), R_VSRC(44), R_VSRC(16)

    R4_V_MOV_B32_E32     46, R_VSRC(26)
%assign _t 0
%rep 8
%if _t > 0
    R4_V_ADD_NC_U32_E32  46, R_IMM(4), 46
%endif
    R4_DS_BPERMUTE_B32   (38 + _t), 46, 50
%assign _t (_t + 1)
%endrep
    R4_S_WAIT_DSCNT      0

%assign _t 0
%rep 8
    R4_V_CVT_F32_I32_E32 (16 + _t), R_VSRC(16 + _t)
    R4_V_MUL_F32_E32     47, R_VSRC(38 + _t), 51
    R4_V_FMA_F32         (8 + _t), R_VSRC(16 + _t), R_VSRC(47), R_VSRC(8 + _t)
%assign _t (_t + 1)
%endrep

    R4_S_CMP_LT_U32      28, 16
    R4_S_CBRANCH_SCC1    .blk_loop

    ; Epilogue: y_f32 += n_wave * 4
    R4_S_LSHL_B32        27, 24, R_IMM(2)
    R4_S_ADD_CO_U32      4,  4,  27
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 28, R_IMM(2), 2            ; row * 4
    R4_V_LSHLREV_B32_E32 29, R_IMM(3), 3            ; t0 = k_half * 8
    R4_V_MUL_LO_U32      30, R_VSRC(29), 13         ; t0 * y_stride
    R4_V_ADD_NC_U32_E32  30, R_VSRC(30), 28         ; off = t0 * y_stride + row * 4

    R4_S_AND_B32         27, 15, R_IMM(1)           ; flags & 1 (accum_add)
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC0    .epi_add

    R4_S_MOV_B32         29, S_EXEC_LO
%assign _t 0
%rep 8
    R4_V_CMP_GT_U32_E32  12, 29
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .st_skip_%[_t]
    R4_GLOBAL_STORE_B32  30, (8 + _t), 4, 0
.st_skip_%[_t]:
    R4_S_MOV_B32         S_EXEC_LO, 29
%if _t < 7
    R4_V_ADD_NC_U32_E32  29, R_IMM(1), 29
    R4_V_ADD_NC_U32_E32  30, 13, 30
%endif
%assign _t (_t + 1)
%endrep
    R4_S_ENDPGM

.epi_add:
    R4_S_MOV_B32         29, S_EXEC_LO
%assign _t 0
%rep 8
    R4_V_CMP_GT_U32_E32  12, 29
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ad_skip_%[_t]
    R4_GLOBAL_LOAD_B32   31, 30, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     (8 + _t), R_VSRC(8 + _t), 31
    R4_GLOBAL_STORE_B32  30, (8 + _t), 4, 0
.ad_skip_%[_t]:
    R4_S_MOV_B32         S_EXEC_LO, 29
%if _t < 7
    R4_V_ADD_NC_U32_E32  29, R_IMM(1), 29
    R4_V_ADD_NC_U32_E32  30, 13, 30
%endif
%assign _t (_t + 1)
%endrep
    R4_S_ENDPGM
