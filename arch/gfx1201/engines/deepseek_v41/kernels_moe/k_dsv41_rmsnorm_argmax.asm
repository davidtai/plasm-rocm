; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; k_dsv41_rmsnorm_argmax.asm - DeepSeek-V4.1 final RMSNorm & vocab argmax.
; mode=0: collapse+RMSNorm (eps=1e-20f); mode=1..2: 2-stage argmax; mode=3:
; 1-WG argmax (lowest-index tie-break). ABI and grid: see dsv41_moe_abi.md.
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_moe_isa.inc"

RDNA4_KERNEL_DESC 256, 64, 2048, 32, 0, 0x80
times (256 - 64) db 0

; Deterministic argmax update: if (v_cand_val > v_best_val) || (== && cand_idx < best_idx)
; Clobbers s26, s27, vcc.
%macro ARGMAX_UPDATE 4              ; v_best_val, v_best_idx, v_cand_val, v_cand_idx
    R4_V_CMP_GT_F32_E32  R_VSRC(%3), %1
    R4_S_MOV_B32         26, S_VCC_LO
    R4_V_CMP_EQ_F32_E32  R_VSRC(%3), %1
    R4_S_MOV_B32         27, S_VCC_LO
    R4_V_CMP_LT_U32_E32  R_VSRC(%4), %2
    R4_S_AND_B32         27, 27, S_VCC_LO
    R4_S_OR_B32          S_VCC_LO, 26, 27
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), %3
    R4_V_CNDMASK_B32_E32 %2, R_VSRC(%2), %4
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; wg_id
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_a, s[6:7]=out_b, s[8:9]=in_a, s[10:11]=in_b
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=aux, s14=N, s15=mode, s16=flags, s17=eps
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .mode_rmsnorm
    R4_S_CMP_EQ_U32      15, R_IMM(1)
    R4_S_CBRANCH_SCC1    .mode_argmax_s1
    R4_S_CMP_EQ_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC1    .mode_argmax_s2
    R4_S_BRANCH          .mode_argmax_1wg

    ; ========================================================================
    ; Mode 0: Optional 4-stream collapse + RMSNorm(eps=1e-20f)
    ; ========================================================================
.mode_rmsnorm:
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rms_have_eps
    R4_S_MOV_B32_LIT     17, 0x1E3CE508             ; 1e-20f
.rms_have_eps:
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; lane
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; wave
    R4_V_READFIRSTLANE_B32 18, 2                    ; s18 = wave (0..7)

    R4_S_LSHL_B32        19, 14, R_IMM(2)           ; s19 = H * 4
    R4_S_OR_B32          20, 12, 13                 ; s20 = (cpre != 0)
    R4_S_MOV_B32_LIT     21, 4096                   ; 256 * 16 bytes
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; sum_sq
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; tid * 16

    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .rms_1stream

    ; 4-stream collapse by cpre[0..3]
    R4_S_LOAD_B128       32, 12, 0                  ; s[32:35] = cpre[0..3]
    R4_S_ADD_CO_U32      22, 8,  19                 ; x1
    R4_S_ADD_CO_CI_U32   23, 9,  R_IMM(0)
    R4_S_ADD_CO_U32      24, 22, 19                 ; x2
    R4_S_ADD_CO_CI_U32   25, 23, R_IMM(0)
    R4_S_ADD_CO_U32      26, 24, 19                 ; x3
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)
    R4_S_WAIT_KMCNT      0

.rms_col_lp:
    R4_V_CMP_GT_U32_E32  19, 3
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .rms_col_done
    R4_GLOBAL_LOAD_B128  8,  3, 8,  0
    R4_GLOBAL_LOAD_B128  12, 3, 22, 0
    R4_GLOBAL_LOAD_B128  16, 3, 24, 0
    R4_GLOBAL_LOAD_B128  20, 3, 26, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     24, 32, 8
    R4_V_MUL_F32_E32     25, 32, 9
    R4_V_MUL_F32_E32     26, 32, 10
    R4_V_MUL_F32_E32     27, 32, 11
    R4_V_FMAC_F32_E32    24, 33, 12
    R4_V_FMAC_F32_E32    25, 33, 13
    R4_V_FMAC_F32_E32    26, 33, 14
    R4_V_FMAC_F32_E32    27, 33, 15
    R4_V_FMAC_F32_E32    24, 34, 16
    R4_V_FMAC_F32_E32    25, 34, 17
    R4_V_FMAC_F32_E32    26, 34, 18
    R4_V_FMAC_F32_E32    27, 34, 19
    R4_V_FMAC_F32_E32    24, 35, 20
    R4_V_FMAC_F32_E32    25, 35, 21
    R4_V_FMAC_F32_E32    26, 35, 22
    R4_V_FMAC_F32_E32    27, 35, 23
    R4_V_FMAC_F32_E32    4, R_VSRC(24), 24
    R4_V_FMAC_F32_E32    4, R_VSRC(25), 25
    R4_V_FMAC_F32_E32    4, R_VSRC(26), 26
    R4_V_FMAC_F32_E32    4, R_VSRC(27), 27
    R4_GLOBAL_STORE_B128 3, 24, 4, 0                ; temp u in out_a
    R4_V_ADD_NC_U32_E32  3, 21, 3
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BRANCH          .rms_col_lp
.rms_col_done:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_MOV_B32         8, 4                       ; Pass 2 reads temp u from out_a
    R4_S_MOV_B32         9, 5
    R4_S_BRANCH          .rms_reduce

.rms_1stream:
    R4_V_CMP_GT_U32_E32  19, 3
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .rms_1s_done
    R4_GLOBAL_LOAD_B128  8, 3, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(8),  8
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  9
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 10
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 11
    R4_V_ADD_NC_U32_E32  3, 21, 3
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BRANCH          .rms_1stream
.rms_1s_done:
    R4_S_MOV_B32         S_EXEC_LO, 28

.rms_reduce:
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_LSHL_B32        29, 18, R_IMM(2)
    R4_V_MOV_B32_E32     3, 29
    R4_DS_STORE_B32      3, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rms_wait_rs
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_DS_LOAD_B32       4, 3, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_CVT_F32_U32_E32 6, 14                      ; float(H)
    R4_RCP_NR_F32        7, 6, 8
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_ADD_F32_E32     4, 17, 4
    R4_RSQ_NR_F32        5, 4, 6, 7
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_STORE_B32      3, 5, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
.rms_wait_rs:
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_STORECNT   0
    R4_S_BARRIER
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       5, 3, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 30, 5                    ; s30 = rs

    R4_S_AND_B32         16, 16, R_IMM(1)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; tid * 16
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 0             ; tid * 8
    R4_S_MOV_B32_LIT     22, 2048
.rms_out_lp:
    R4_V_CMP_GT_U32_E32  19, 3
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .rms_done
    R4_GLOBAL_LOAD_B128  8, 3, 8, 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rms_wf32
    R4_GLOBAL_LOAD_B64   12, 5, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_LIT     15, 0xFFFF0000, 13
    R4_V_LSHLREV_B32_E32 14, R_IMM(16),  13
    R4_V_AND_B32_LIT     13, 0xFFFF0000, 12
    R4_V_LSHLREV_B32_E32 12, R_IMM(16),  12
    R4_S_BRANCH          .rms_apply
.rms_wf32:
    R4_GLOBAL_LOAD_B128  12, 3, 10, 0
    R4_S_WAIT_LOADCNT    0
.rms_apply:
    R4_V_MUL_F32_E32     8,  30, 8
    R4_V_MUL_F32_E32     9,  30, 9
    R4_V_MUL_F32_E32     10, 30, 10
    R4_V_MUL_F32_E32     11, 30, 11
    R4_V_MUL_F32_E32     8,  R_VSRC(8),  12
    R4_V_MUL_F32_E32     9,  R_VSRC(9),  13
    R4_V_MUL_F32_E32     10, R_VSRC(10), 14
    R4_V_MUL_F32_E32     11, R_VSRC(11), 15
    R4_GLOBAL_STORE_B128 3, 8, 4, 0
    R4_V_ADD_NC_U32_E32  3, 21, 3
    R4_V_ADD_NC_U32_E32  5, 22, 5
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BRANCH          .rms_out_lp
.rms_done:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ENDPGM

    ; ========================================================================
    ; Mode 1: Argmax Stage 1 (256 WGs x 256 threads, stride 65536)
    ; ========================================================================
.mode_argmax_s1:
    R4_S_LSHL_B32        18, 2, R_IMM(8)            ; wg * 256
    R4_S_MOV_B32_LIT     19, 65536                  ; grid stride
    R4_V_MOV_B32_LIT     1, 0xFF800000              ; best_val = -inf
    R4_V_MOV_B32_E32     2, R_NEG(1)                ; best_idx = 0xFFFFFFFF
    R4_V_ADD_NC_U32_E32  3, 18, 0                   ; idx = wg*256 + tid
.s1_scan:
    R4_V_CMP_GT_U32_E32  14, 3
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .s1_scan_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 8, 0
    R4_S_WAIT_LOADCNT    0
    ARGMAX_UPDATE        1, 2, 5, 3
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BRANCH          .s1_scan
.s1_scan_done:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BRANCH          .wg_reduce_argmax

    ; ========================================================================
    ; Mode 2: Argmax Stage 2 (1 WG x 256 threads reduces 256 partials)
    ; ========================================================================
.mode_argmax_s2:
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 0             ; tid * 4
    R4_GLOBAL_LOAD_B32   1, 4, 8,  0                ; part_val[tid]
    R4_GLOBAL_LOAD_B32   2, 4, 10, 0                ; part_idx[tid]
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .wg_reduce_argmax

    ; ========================================================================
    ; Mode 3: Single-dispatch 1-WG Argmax (256 threads, stride 256)
    ; ========================================================================
.mode_argmax_1wg:
    R4_S_MOV_B32_LIT     19, 256
    R4_V_MOV_B32_LIT     1, 0xFF800000              ; -inf
    R4_V_MOV_B32_E32     2, R_NEG(1)                ; 0xFFFFFFFF
    R4_V_MOV_B32_E32     3, R_VSRC(0)               ; idx = tid
.m3_scan:
    R4_V_CMP_GT_U32_E32  14, 3
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m3_scan_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 8, 0
    R4_S_WAIT_LOADCNT    0
    ARGMAX_UPDATE        1, 2, 5, 3
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BRANCH          .m3_scan
.m3_scan_done:
    R4_S_MOV_B32         S_EXEC_LO, 20

    ; ========================================================================
    ; Shared 256-thread LDS argmax reduction (v1=val, v2=idx)
    ; ========================================================================
.wg_reduce_argmax:
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0             ; tid * 4
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     21, 128
.arg_red_lp:
    R4_V_CMP_GT_U32_E32  21, 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .arg_red_skip
    R4_V_ADD_NC_U32_E32  7, 21, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_S_WAIT_DSCNT      0
    ARGMAX_UPDATE        1, 2, 8, 9
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_S_WAIT_DSCNT      0
.arg_red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER
    R4_S_LSHR_B32        21, 21, R_IMM(1)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .arg_red_lp

    ; Thread 0 writes result according to mode
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CMP_EQ_U32      15, R_IMM(1)
    R4_S_CBRANCH_SCC0    .store_final_idx
    ; Mode 1: out_a[wg] = val, out_b[wg] = idx
    R4_S_LSHL_B32        22, 2, R_IMM(2)
    R4_V_MOV_B32_E32     7, 22
    R4_GLOBAL_STORE_B32  7, 1, 4, 0
    R4_GLOBAL_STORE_B32  7, 2, 6, 0
    R4_S_ENDPGM

.store_final_idx:
    ; Mode 2 / Mode 3: out_a[0] = idx, optional out_b[0] = val
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_GLOBAL_STORE_B32  7, 2, 4, 0
    R4_S_OR_B32          22, 6, 7
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done_final
    R4_GLOBAL_STORE_B32  7, 1, 6, 0
.done_final:
    R4_S_ENDPGM
