; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; k_dsv41_hc_pre_matvec.asm - DeepSeek-V4.1 parallel HC-pre matvec stage.
; Computes deterministic split-K partial dot products partials[r * split_k + s]
; for r in 0..23 and partial sum-of-squares partials[24 * split_k + s] on r=0.
; ABI and grid: see dsv41_moe_abi.md.
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_moe_isa.inc"

RDNA4_KERNEL_DESC 256, 48, 64, 32, 0, 0x80
times (256 - 64) db 0

    ; Load kernargs (48B)
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0 .. 24*split_k - 1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=partials, s[6:7]=x_hc, s[8:9]=fn_w, s10=D, s11=split_k
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 24, 2                    ; s24 = wave (0..7)
    R4_S_WAIT_KMCNT      0

    ; Default split_k = 4 when 0
    R4_S_CMP_EQ_U32      11, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_sk
    R4_S_MOV_B32         11, R_IMM(4)
.have_sk:

    ; Decompose tgid = s * 24 + r (s13 = s, s15 = r in 0..23)
    R4_S_MOV_B32_LIT     12, 0xAAAAAAAB
    R4_S_MUL_HI_U32      13, 2, 12
    R4_S_LSHR_B32        13, 13, R_IMM(4)           ; s13 = s = tgid / 24
    R4_S_MUL_I32         14, 13, R_IMM(24)
    R4_S_SUB_CO_U32      15, 2, 14                  ; s15 = r = tgid - s * 24

    ; log2_sk in s16 (supports power-of-2 split_k in 1..16)
    R4_S_MOV_B32         16, R_IMM(0)
    R4_S_MOV_B32         17, 11
.log2_lp:
    R4_S_CMP_GE_U32      17, R_IMM(2)
    R4_S_CBRANCH_SCC0    .log2_done
    R4_S_LSHR_B32        17, 17, R_IMM(1)
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_BRANCH          .log2_lp
.log2_done:

    ; Byte ranges: total_bytes = 16*D, split_bytes = total_bytes >> log2_sk
    R4_S_LSHL_B32        18, 10, R_IMM(4)           ; s18 = total_bytes (16*D)
    R4_S_LSHR_B32        19, 18, 16                 ; s19 = split_bytes
    R4_S_MUL_I32         20, 13, 19                 ; s20 = start_byte = s * split_bytes

    ; Row byte offset = r * total_bytes (64-bit)
    R4_S_MUL_I32         21, 15, 18
    R4_S_MUL_HI_U32      22, 15, 18

    ; Pointers: s[26:27] = x_hc + start_byte, s[28:29] = fn_w + row_off + start_byte
    R4_S_ADD_CO_U32      26, 6, 20
    R4_S_ADD_CO_CI_U32   27, 7, R_IMM(0)
    R4_S_ADD_CO_U32      28, 8, 21
    R4_S_ADD_CO_CI_U32   29, 9, 22
    R4_S_ADD_CO_U32      28, 28, 20
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)

    ; Full 4096B step count and tail byte count
    R4_S_LSHR_B32        21, 19, R_IMM(12)          ; s21 = n_full = split_bytes / 4096
    R4_S_MOV_B32_LIT     22, 4095
    R4_S_AND_B32         22, 19, 22                 ; s22 = rem_bytes = split_bytes & 4095
    R4_S_MOV_B32_LIT     23, 4096                   ; step = 256 threads * 16 bytes

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = acc_dot
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = acc_ss

    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tail_check

    ; Double-buffered b128 load pipeline: A = v[8:15], B = v[16:23]
    R4_GLOBAL_LOAD_B128  8,  3, 26, 0               ; xA
    R4_GLOBAL_LOAD_B128  12, 3, 28, 0               ; wA
    R4_V_ADD_NC_U32_E32  3, 23, 3
    R4_S_SUB_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .epilogue_a

.pipe_lp:
    R4_GLOBAL_LOAD_B128  16, 3, 26, 0               ; xB
    R4_GLOBAL_LOAD_B128  20, 3, 28, 0               ; wB
    R4_V_ADD_NC_U32_E32  3, 23, 3
    R4_S_WAIT_LOADCNT    2
    R4_V_FMAC_F32_E32    4, R_VSRC(8),  12
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  13
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 15
    R4_V_FMAC_F32_E32    5, R_VSRC(8),  8
    R4_V_FMAC_F32_E32    5, R_VSRC(9),  9
    R4_V_FMAC_F32_E32    5, R_VSRC(10), 10
    R4_V_FMAC_F32_E32    5, R_VSRC(11), 11
    R4_S_SUB_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .epilogue_b

    R4_GLOBAL_LOAD_B128  8,  3, 26, 0               ; xA
    R4_GLOBAL_LOAD_B128  12, 3, 28, 0               ; wA
    R4_V_ADD_NC_U32_E32  3, 23, 3
    R4_S_WAIT_LOADCNT    2
    R4_V_FMAC_F32_E32    4, R_VSRC(16), 20
    R4_V_FMAC_F32_E32    4, R_VSRC(17), 21
    R4_V_FMAC_F32_E32    4, R_VSRC(18), 22
    R4_V_FMAC_F32_E32    4, R_VSRC(19), 23
    R4_V_FMAC_F32_E32    5, R_VSRC(16), 16
    R4_V_FMAC_F32_E32    5, R_VSRC(17), 17
    R4_V_FMAC_F32_E32    5, R_VSRC(18), 18
    R4_V_FMAC_F32_E32    5, R_VSRC(19), 19
    R4_S_SUB_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pipe_lp

.epilogue_a:
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(8),  12
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  13
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 15
    R4_V_FMAC_F32_E32    5, R_VSRC(8),  8
    R4_V_FMAC_F32_E32    5, R_VSRC(9),  9
    R4_V_FMAC_F32_E32    5, R_VSRC(10), 10
    R4_V_FMAC_F32_E32    5, R_VSRC(11), 11
    R4_S_BRANCH          .tail_check

.epilogue_b:
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(16), 20
    R4_V_FMAC_F32_E32    4, R_VSRC(17), 21
    R4_V_FMAC_F32_E32    4, R_VSRC(18), 22
    R4_V_FMAC_F32_E32    4, R_VSRC(19), 23
    R4_V_FMAC_F32_E32    5, R_VSRC(16), 16
    R4_V_FMAC_F32_E32    5, R_VSRC(17), 17
    R4_V_FMAC_F32_E32    5, R_VSRC(18), 18
    R4_V_FMAC_F32_E32    5, R_VSRC(19), 19

.tail_check:
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .reduce
    R4_V_CMP_GT_U32_E32  19, 3                      ; vcc = (split_bytes > v3)
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tail_skip
    R4_GLOBAL_LOAD_B128  8,  3, 26, 0
    R4_GLOBAL_LOAD_B128  12, 3, 28, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(8),  12
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  13
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 15
    R4_V_FMAC_F32_E32    5, R_VSRC(8),  8
    R4_V_FMAC_F32_E32    5, R_VSRC(9),  9
    R4_V_FMAC_F32_E32    5, R_VSRC(10), 10
    R4_V_FMAC_F32_E32    5, R_VSRC(11), 11
.tail_skip:
    R4_S_MOV_B32         S_EXEC_LO, 25

.reduce:
    ; Wave32 sum -> LDS[0..31] (dot) and LDS[32..63] (ss for r == 0)
    R4_WAVE32_SUM_F32    4, 6
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_ss_wave
    R4_WAVE32_SUM_F32    5, 6
.no_ss_wave:
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_LSHL_B32        21, 24, R_IMM(2)
    R4_V_MOV_B32_E32     3, 21
    R4_DS_STORE_B32      3, 4, 0
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_ss_lds
    R4_DS_STORE_B32      3, 5, 32
.no_ss_lds:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Wave 0 reduces 8 waves and writes partials[r*split_k + s] (and partials[24*split_k + s] if r==0)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .done
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_DS_LOAD_B32       4, 3, 0
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_ss_ld
    R4_DS_LOAD_B32       5, 3, 32
.no_ss_ld:
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 25

    R4_WAVE32_SUM_F32    4, 6
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_ss_fin
    R4_WAVE32_SUM_F32    5, 6
.no_ss_fin:
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_MUL_I32         21, 15, 11                 ; r * split_k
    R4_S_ADD_CO_U32      21, 21, 13                 ; r * split_k + s
    R4_S_LSHL_B32        21, 21, R_IMM(2)
    R4_V_MOV_B32_E32     3, 21
    R4_GLOBAL_STORE_B32  3, 4, 4, 0
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .done_st
    R4_S_MUL_I32         22, 11, R_IMM(24)          ; 24 * split_k
    R4_S_ADD_CO_U32      22, 22, 13                 ; 24 * split_k + s
    R4_S_LSHL_B32        22, 22, R_IMM(2)
    R4_V_MOV_B32_E32     3, 22
    R4_GLOBAL_STORE_B32  3, 5, 4, 0
.done_st:
    R4_S_MOV_B32         S_EXEC_LO, 25
.done:
    R4_S_ENDPGM
