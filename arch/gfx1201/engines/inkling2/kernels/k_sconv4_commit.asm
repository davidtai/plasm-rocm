; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_sconv4_commit.asm
; Commits k accepted tokens (1 <= k <= 8) from a speculative verify step into
; the 48-slot short-conv state arena using saved per-channel hist8 buffers.
;
; For each cache slot s = 0..47 and channel c = 0..6655:
;   Let H[-3..-1] = old_state[0..2], H[0..7] = hist8[s, c, 0..7].
;   new_state[0..2] = [H[k - 3], H[k - 2], H[k - 1]].
;
; Kernarg (32B):
;   +0x00 u64 conv_state_seq  (slot's 48 * 0x14000 B conv state base)
;   +0x08 u64 conv_hist8      (48 * 6656 * 32 B = 10,223,616 B)
;   +0x10 u32 n_accept        (k in 1..8)
;   +0x14 u32 pad
; Launch: block_x = 256, grid_x = 48 * 26 * 256 (1248 * 256), lds = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%define IK_CONV_SLOT_BYTES  0x14000
%define IK_CONV_HIST_SLOT   (6656 * 32)             ; 212,992 B per cache slot

RDNA4_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..1247)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=state, s[6:7]=hist8, s8=k
    R4_S_WAIT_KMCNT      0

    ; Guard against k == 0 (would underflow k-3) and clamp k <= 8 (hist8 stride = 8 floats)
    R4_S_CMP_EQ_U32      8, R_IMM(0)
    R4_S_CBRANCH_SCC0    .k_nz
    R4_S_ENDPGM
.k_nz:
    R4_S_CMP_LT_U32      8, R_IMM(9)
    R4_S_CBRANCH_SCC1    .k_ok
    R4_S_MOV_B32         8, R_IMM(8)
.k_ok:

    ; Decompose tgid -> cs = tgid / 26, blk = tgid % 26
    ; 1/26 fixed-point: mul_hi(tgid, 0x4EC4EC4F) >> 3 (exact for tgid < 1248)
    R4_COLL_S_MUL_HI_U32_LIT 10, 2, 0x4EC4EC4F
    R4_S_LSHR_B32        10, 10, R_IMM(3)           ; s10 = cs (0..47)
    R4_S_MUL_I32         11, 10, R_IMM(26)
    R4_S_SUB_CO_U32      11, 2, 11                  ; s11 = blk (0..25)

    ; Channel c = blk * 256 + tid (0..6655)
    R4_S_LSHL_B32        12, 11, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; v1 = c

    ; Advance state += cs * 0x14000, hist8 += cs * (6656 * 32)
    R4_S_MOV_B32_LIT     12, IK_CONV_SLOT_BYTES
    R4_S_MUL_I32         12, 10, 12
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MOV_B32_LIT     12, IK_CONV_HIST_SLOT
    R4_S_MUL_I32         12, 10, 12
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; v2 = c * 12 (state offset), v3 = c * 32 (hist8 base offset)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 1
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 3            ; c * 12
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 1             ; c * 32

    ; Load old state (v4=old0, v5=old1, v6=old2)
    R4_GLOBAL_LOAD_B32   4, 2, 4, 0
    R4_GLOBAL_LOAD_B32   5, 2, 4, 4
    R4_GLOBAL_LOAD_B32   6, 2, 4, 8

    ; Branch on k = 1, 2, or >= 3
    R4_S_CMP_EQ_U32      8, R_IMM(1)
    R4_S_CBRANCH_SCC0    .chk_k2
    ; k == 1: new = [old1, old2, hist[0]]
    R4_GLOBAL_LOAD_B32   7, 3, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  2, 5, 4, 0
    R4_GLOBAL_STORE_B32  2, 6, 4, 4
    R4_GLOBAL_STORE_B32  2, 7, 4, 8
    R4_S_ENDPGM

.chk_k2:
    R4_S_CMP_EQ_U32      8, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_ge3
    ; k == 2: new = [old2, hist[0], hist[1]]
    R4_GLOBAL_LOAD_B32   7, 3, 6, 0
    R4_GLOBAL_LOAD_B32   8, 3, 6, 4
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  2, 6, 4, 0
    R4_GLOBAL_STORE_B32  2, 7, 4, 4
    R4_GLOBAL_STORE_B32  2, 8, 4, 8
    R4_S_ENDPGM

.k_ge3:
    ; k >= 3: new = [hist[k-3], hist[k-2], hist[k-1]]
    R4_S_SUB_CO_U32      12, 8, R_IMM(3)
    R4_S_LSHL_B32        12, 12, R_IMM(2)           ; (k - 3) * 4
    R4_V_ADD_NC_U32_E32  9, 12, 3
    R4_GLOBAL_LOAD_B32   7, 9, 6, 0
    R4_GLOBAL_LOAD_B32   8, 9, 6, 4
    R4_GLOBAL_LOAD_B32   10, 9, 6, 8
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  2, 7, 4, 0
    R4_GLOBAL_STORE_B32  2, 8, 4, 4
    R4_GLOBAL_STORE_B32  2, 10, 4, 8
    R4_S_ENDPGM
