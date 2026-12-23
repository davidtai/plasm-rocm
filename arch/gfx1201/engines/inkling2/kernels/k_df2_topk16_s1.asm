; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_df2_topk16_s1.asm
; Top-16 Stage 1 over R rows x 64 WGs/row, clamped to IK_VOCAB (200058).
;
; Each WG (block_x=256) scans logits[row, 0..V_clamped-1] with stride 16384,
; keeps per-thread top-2 (512 in LDS), and writes WG top-16 into out_val/out_idx.
;
; LDS layout (6144 bytes):
;   +0x0000: pool_val[512]   (2048 B)
;   +0x0800: pool_idx[512]   (2048 B)
;   +0x1000: red_val[256]    (1024 B)
;   +0x1400: red_slot[256]   (1024 B)
;
; Kernarg (32B):
;   +0x00: u64 out_val   (F32[R * 64 * 16])
;   +0x08: u64 out_idx   (U32[R * 64 * 16])
;   +0x10: u64 logits    (F32[R, stride], starting at row 0 of R rows)
;   +0x18: u32 V         (vocab length, clamped to <= 200058)
;   +0x1C: u32 stride    (row stride in elements; 0 defaults to V)
;
; Launch: block_x = 256, grid_x = (R * 64) * 256, lds_bytes = 6144
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%define IK_VOCAB_MAX        200058

RDNA4_KERNEL_DESC 256, 32, 6144, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = row * 64 + wg
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=logits, s10=V, s11=stride
    R4_S_WAIT_KMCNT      0

    ; Default stride = V if 0, then clamp V <= IK_VOCAB_MAX (200058)
    R4_S_CMP_EQ_U32      11, R_IMM(0)
    R4_S_CBRANCH_SCC0    .str_ok
    R4_S_MOV_B32         11, 10
.str_ok:
    R4_S_MOV_B32_LIT     12, IK_VOCAB_MAX
    R4_S_CMP_LT_U32      12, 10
    R4_S_CBRANCH_SCC0    .v_ok
    R4_S_MOV_B32         10, 12
.v_ok:

    ; row = tgid >> 6, wg = tgid & 63
    R4_S_LSHR_B32        21, 2, R_IMM(6)            ; s21 = row
    R4_S_AND_B32         12, 2, R_IMM(63)           ; s12 = wg

    ; logits += row * stride * 4
    R4_S_LSHL_B32        13, 11, R_IMM(2)           ; stride * 4
    R4_S_MUL_I32         14, 21, 13                 ; row * stride * 4
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; out_val/out_idx += tgid * 16 * 4
    R4_S_LSHL_B32        14, 2, R_IMM(6)
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Per-thread top-2 scan: idx = wg*256 + tid, stride = 16384
    R4_S_LSHL_B32        15, 12, R_IMM(8)           ; wg * 256
    R4_S_MOV_B32_LIT     16, 16384                  ; 64 * 256
    R4_V_MOV_B32_LIT     1, 0xF1000000              ; v1 = top1_val
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = top1_idx
    R4_V_MOV_B32_LIT     10, 0xF1000000             ; v10 = top2_val
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = top2_idx
    R4_V_ADD_NC_U32_E32  3, 15, 0                   ; v3 = idx

.scan_lp:
    R4_V_CMP_GT_U32_E32  10, 3                      ; V_clamped > idx
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .scan_exit
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_GT_F32_E32  R_VSRC(5), 1
    R4_V_CNDMASK_B32_E32 12, R_VSRC(5), 1
    R4_V_CNDMASK_B32_E32 13, R_VSRC(3), 2
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 3

    R4_V_CMP_GT_F32_E32  R_VSRC(12), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 12
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 13

    R4_V_ADD_NC_U32_E32  3, 16, 3
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BRANCH          .scan_lp
.scan_exit:
    R4_S_MOV_B32         S_EXEC_LO, 17

    ; Store 512 candidates into LDS pool
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0             ; v6 = tid * 4
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 10, 1024
    R4_DS_STORE_B32      6, 2, 2048
    R4_DS_STORE_B32      6, 11, 3072
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Extract top-16 via 16 iterations of 256-thread WG argmax
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = k (0..15)
    R4_V_ADD_NC_U32_E32  14, R_IMM(0), 0            ; v14 = tid
    R4_S_MOV_B32_LIT     19, 256
    R4_V_ADD_NC_U32_E32  15, 19, 0                  ; v15 = tid + 256

.topk_lp:
    R4_DS_LOAD_B32       1, 6, 0
    R4_DS_LOAD_B32       8, 6, 1024
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     2, R_VSRC(14)
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 15

    R4_DS_STORE_B32      6, 1, 4096
    R4_DS_STORE_B32      6, 2, 5120
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     15, 128
.red_lp:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  7, 15, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 4096
    R4_DS_LOAD_B32       9, 7, 5120
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 9
    R4_DS_STORE_B32      6, 1, 4096
    R4_DS_STORE_B32      6, 2, 5120
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_lp

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .t0_skip
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 2
    R4_DS_LOAD_B32       8, 7, 2048
    R4_V_MOV_B32_LIT     9, 0xF1000000
    R4_DS_STORE_B32      7, 9, 0
    R4_S_WAIT_DSCNT      0
    R4_S_LSHL_B32        20, 18, R_IMM(2)
    R4_V_MOV_B32_E32     7, 20
    R4_GLOBAL_STORE_B32  7, 1, 4, 0
    R4_GLOBAL_STORE_B32  7, 8, 6, 0
.t0_skip:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BARRIER

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, R_IMM(16)
    R4_S_CBRANCH_SCC1    .topk_lp

    R4_S_ENDPGM
