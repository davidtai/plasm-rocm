; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_df2_noncausal_gqa_q8.asm
; Cooperative 8-wave 2-way split-KV, 2-row/wave LDS-tiled non-causal SWA-2048
; GQA SDPA + Q8_1 output (DFlash-2).
;
; 32 Q heads / 8 KV heads (4:1 GQA), HD = 128, 4096-entry F16 KV ring
; (slot_bytes = 8 MiB). Each WG handles 2 rows x 4 Q heads per KV head using
; 8 waves split into two 4-wave halves (half 0: tile pos 0..7, half 1: tile
; pos 8..15). All 256 threads cooperatively load 16 KV positions into 16 KiB
; ping-pong LDS via b128 bursts with software-pipelined prefetch, and each wave
; shares K/V LDS reads and F16->F32 unpacks across both rows before merging.
;
; Kernarg (72B):
;   +0x00: u64 out_q8    (Q8_1[B, 128], stride 5120 B)
;   +0x08: u64 Q_buf     (F32[B, 4096], stride q_stride)
;   +0x10: u64 K_buf     (F32[B, 1024], stride kv_stride)
;   +0x18: u64 V_buf     (F32[B, 1024], stride kv_stride)
;   +0x20: u64 K_cache   (F16[MAX_SLOTS, 4096, 8, 128], slot_bytes = 8 MiB)
;   +0x28: u64 V_cache   (F16[MAX_SLOTS, 4096, 8, 128], slot_bytes = 8 MiB)
;   +0x30: u32 base_pos
;   +0x34: u32 slot_id
;   +0x38: u32 B         (block size, e.g. 8)
;   +0x3C: u32 q_stride  (bytes/row; 0 defaults to 16384)
;   +0x40: u32 kv_stride (bytes/row; 0 defaults to 4096)
;   +0x44: u32 pad
;
; Launch: block_x = 256, grid_x = ((B + 1) >> 1) * 8 * 256, lds_bytes = 16384
;   (static in kernel descriptor; drop-in with existing 8192 caller arg)
;   tgid = (row_pair << 3) | kvh
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 72, 16384, 96, 0, 0x80
times (256 - 64) db 0

%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_DOT2_F32_F16 4
    dd (0xCC134000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6         ; vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6          ; vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro UNPACK_F16X4 6               ; d0, d1, d2, d3, s_lo, s_hi
    R4_V_LSHRREV_B32_E32 %2, R_IMM(16), %5
    R4_V_CVT_F32_F16_E32 %1, R_VSRC(%5)
    R4_V_CVT_F32_F16_E32 %2, R_VSRC(%2)
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %6
    R4_V_CVT_F32_F16_E32 %3, R_VSRC(%6)
    R4_V_CVT_F32_F16_E32 %4, R_VSRC(%4)
%endmacro

%macro PACK_F16_PAIR 6              ; dst, a, b, s_mask, t0, t1
    R4_V_CVT_F16_F32_E32 %5, R_VSRC(%2)
    R4_V_CVT_F16_F32_E32 %6, R_VSRC(%3)
    R4_V_AND_B32_E32     %5, %4, %5
    R4_V_LSHLREV_B32_E32 %6, R_IMM(16), %6
    R4_V_OR_B32_E32      %1, R_VSRC(%5), %6
%endmacro

; Fused 8-wide Wave32 sum reduction of v50..v57 using v58..v65 temps (1 wait_dscnt 0).
%macro WAVE32_SUM8_50 0
%assign _r 50
%rep 8
    R4_V_ADD_F32_DPP     _r, _r, _r, 0x00B1
%assign _r (_r + 1)
%endrep
%assign _r 50
%rep 8
    R4_V_ADD_F32_DPP     _r, _r, _r, 0x004E
%assign _r (_r + 1)
%endrep
%assign _r 50
%rep 8
    R4_V_ADD_F32_DPP     _r, _r, _r, 0x0164
%assign _r (_r + 1)
%endrep
%assign _r 50
%rep 8
    R4_V_ADD_F32_DPP     _r, _r, _r, 0x0168
%assign _r (_r + 1)
%endrep
%assign _i 0
%rep 8
    R4_DS_BPERMUTE_B32   (58 + _i), 2, (50 + _i)
%assign _i (_i + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _i 0
%rep 8
    R4_V_ADD_F32_E32     (50 + _i), R_VSRC(50 + _i), (58 + _i)
%assign _i (_i + 1)
%endrep
%endmacro

; Cooperative 16-pos b128 K/V tile load into v26..v33 (256 threads = 16 pos x 16 chunks).
; Uses v6 = t_sub (0..15), v7 = d_sub * 16 (0..240), s25 = 4095, s16 = base_pos.
%macro ISSUE_TILE16_LOAD 1
    R4_V_ADD_NC_U32_E32  5, %1, 6
    R4_V_AND_B32_E32     79, 25, 5
    R4_V_LSHLREV_B32_E32 79, R_IMM(11), 79
    R4_V_ADD_NC_U32_E32  79, R_VSRC(79), 7
    R4_V_CMP_GT_U32_E32  16, 5
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_GLOBAL_LOAD_B128  26, 79, 12, 0
    R4_GLOBAL_LOAD_B128  30, 79, 14, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
%endmacro

; Process 4 consecutive KV positions from active LDS ping-pong buffer (v9 = rd_base).
; v9 = lds_buf_off + half*2048 + lane*8; Q0 in v10..11, Q1 in v12..13; O0=v14..17, m0=v18, l0=v19;
; O1=v20..23, m1=v24, l1=v25; K in v34..41, V in v42..49; s0 in v50..53, s1 in v54..57.
%macro COMPUTE4_2ROW_FULL 1         ; off_k (0 or 1024)
    R4_DS_LOAD_B64       34, 9, (%1 + 0)
    R4_DS_LOAD_B64       36, 9, (%1 + 256)
    R4_DS_LOAD_B64       38, 9, (%1 + 512)
    R4_DS_LOAD_B64       40, 9, (%1 + 768)
    R4_S_WAIT_DSCNT      0

    R4_DS_LOAD_B64       42, 9, (%1 + 4096)
    R4_DS_LOAD_B64       44, 9, (%1 + 4352)
    R4_DS_LOAD_B64       46, 9, (%1 + 4608)
    R4_DS_LOAD_B64       48, 9, (%1 + 4864)

%assign _p 0
%rep 4
    R4_V_DOT2_F32_F16    (50 + _p), R_VSRC(10), R_VSRC(34 + _p * 2),     R_IMM(0)
    R4_V_DOT2_F32_F16    (50 + _p), R_VSRC(11), R_VSRC(34 + _p * 2 + 1), R_VSRC(50 + _p)
    R4_V_DOT2_F32_F16    (54 + _p), R_VSRC(12), R_VSRC(34 + _p * 2),     R_IMM(0)
    R4_V_DOT2_F32_F16    (54 + _p), R_VSRC(13), R_VSRC(34 + _p * 2 + 1), R_VSRC(54 + _p)
%assign _p (_p + 1)
%endrep

    WAVE32_SUM8_50

    ; Rescale row0 (v14..17, v18, v19) using VOPD dual_mul (v74 even, v75 odd = alpha)
    R4_V_MAX_NUM_F32_E32 62, R_VSRC(50), 51
    R4_V_MAX_NUM_F32_E32 63, R_VSRC(52), 53
    R4_V_MAX_NUM_F32_E32 62, R_VSRC(62), 63
    R4_V_MAX_NUM_F32_E32 62, R_VSRC(18), 62
    R4_V_SUB_F32_E32     74, R_VSRC(18), 62
    R4_V_EXP_F32_E32     74, R_VSRC(74)
    R4_V_MOV_B32_E32     18, R_VSRC(62)
    R4_V_MOV_B32_E32     75, R_VSRC(74)
    R4_V_MUL_F32_E32     19, R_VSRC(19), 74
    R4_V_DUAL_MUL_F32    14, R_VSRC(74), 14, 15, R_VSRC(75), 15
    R4_V_DUAL_MUL_F32    16, R_VSRC(74), 16, 17, R_VSRC(75), 17

    ; Rescale row1 (v20..23, v24, v25) using VOPD dual_mul
    R4_V_MAX_NUM_F32_E32 64, R_VSRC(54), 55
    R4_V_MAX_NUM_F32_E32 63, R_VSRC(56), 57
    R4_V_MAX_NUM_F32_E32 64, R_VSRC(64), 63
    R4_V_MAX_NUM_F32_E32 64, R_VSRC(24), 64
    R4_V_SUB_F32_E32     74, R_VSRC(24), 64
    R4_V_EXP_F32_E32     74, R_VSRC(74)
    R4_V_MOV_B32_E32     24, R_VSRC(64)
    R4_V_MOV_B32_E32     75, R_VSRC(74)
    R4_V_MUL_F32_E32     25, R_VSRC(25), 74
    R4_V_DUAL_MUL_F32    20, R_VSRC(74), 20, 21, R_VSRC(75), 21
    R4_V_DUAL_MUL_F32    22, R_VSRC(74), 22, 23, R_VSRC(75), 23

    ; Unpack each V_p once into v58..61 and accumulate into both row0 and row1 via VOPD dual_fmac
%assign _p 0
%rep 4
    UNPACK_F16X4         58, 59, 60, 61, (42 + _p * 2), (42 + _p * 2 + 1)
    R4_V_SUB_F32_E32     74, R_VSRC(50 + _p), 62
    R4_V_EXP_F32_E32     74, R_VSRC(74)
    R4_V_MOV_B32_E32     75, R_VSRC(74)
    R4_V_ADD_F32_E32     19, R_VSRC(19), 74
    R4_V_DUAL_FMAC_F32   14, R_VSRC(74), 58, 15, R_VSRC(75), 59
    R4_V_DUAL_FMAC_F32   16, R_VSRC(74), 60, 17, R_VSRC(75), 61

    R4_V_SUB_F32_E32     74, R_VSRC(54 + _p), 64
    R4_V_EXP_F32_E32     74, R_VSRC(74)
    R4_V_MOV_B32_E32     75, R_VSRC(74)
    R4_V_ADD_F32_E32     25, R_VSRC(25), 74
    R4_V_DUAL_FMAC_F32   20, R_VSRC(74), 58, 21, R_VSRC(75), 59
    R4_V_DUAL_FMAC_F32   22, R_VSRC(74), 60, 23, R_VSRC(75), 61
%assign _p (_p + 1)
%endrep
%endmacro

; 1-position online softmax update for one row (o_base, m_v, l_v, score_v; V in v58..61).
%macro UPDATE_1ROW_POS 4            ; o_base, m_v, l_v, s_v
    R4_V_MAX_NUM_F32_E32 62, R_VSRC(%2), %4
    R4_V_SUB_F32_E32     63, R_VSRC(%2), 62
    R4_V_EXP_F32_E32     63, R_VSRC(63)
    R4_V_SUB_F32_E32     64, R_VSRC(%4), 62
    R4_V_EXP_F32_E32     64, R_VSRC(64)
    R4_V_MOV_B32_E32     %2, R_VSRC(62)
    R4_V_MUL_F32_E32     %3, R_VSRC(%3), 63
    R4_V_ADD_F32_E32     %3, R_VSRC(%3), 64
    R4_V_MUL_F32_E32     (%1 + 0), R_VSRC(%1 + 0), 63
    R4_V_FMAC_F32_E32    (%1 + 0), R_VSRC(64), 58
    R4_V_MUL_F32_E32     (%1 + 1), R_VSRC(%1 + 1), 63
    R4_V_FMAC_F32_E32    (%1 + 1), R_VSRC(64), 59
    R4_V_MUL_F32_E32     (%1 + 2), R_VSRC(%1 + 2), 63
    R4_V_FMAC_F32_E32    (%1 + 2), R_VSRC(64), 60
    R4_V_MUL_F32_E32     (%1 + 3), R_VSRC(%1 + 3), 63
    R4_V_FMAC_F32_E32    (%1 + 3), R_VSRC(64), 61
%endmacro

; Merge half 1 (O1 in v58..61, m1 in v50, l1 in v51) into half 0 (o_base, m_v, l_v).
%macro MERGE_HALF1_ROW 3            ; o_base, m_v, l_v
    R4_V_READFIRSTLANE_B32 28, 51
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip
    R4_V_MAX_NUM_F32_E32 62, R_VSRC(%2), 50
    R4_V_SUB_F32_E32     63, R_VSRC(%2), 62
    R4_V_EXP_F32_E32     63, R_VSRC(63)
    R4_V_SUB_F32_E32     64, R_VSRC(50), 62
    R4_V_EXP_F32_E32     64, R_VSRC(64)
    R4_V_MOV_B32_E32     %2, R_VSRC(62)
    R4_V_MUL_F32_E32     %3, R_VSRC(%3), 63
    R4_V_FMAC_F32_E32    %3, R_VSRC(51), 64
    R4_V_MUL_F32_E32     (%1 + 0), R_VSRC(%1 + 0), 63
    R4_V_FMAC_F32_E32    (%1 + 0), R_VSRC(58), 64
    R4_V_MUL_F32_E32     (%1 + 1), R_VSRC(%1 + 1), 63
    R4_V_FMAC_F32_E32    (%1 + 1), R_VSRC(59), 64
    R4_V_MUL_F32_E32     (%1 + 2), R_VSRC(%1 + 2), 63
    R4_V_FMAC_F32_E32    (%1 + 2), R_VSRC(60), 64
    R4_V_MUL_F32_E32     (%1 + 3), R_VSRC(%1 + 3), 63
    R4_V_FMAC_F32_E32    (%1 + 3), R_VSRC(61), 64
%%skip:
%endmacro

; ============================================================================
; Kernel Entry
; ============================================================================
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = (rp << 3) | kvh
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_q8, s[6:7]=Q, s[8:9]=K_buf, s[10:11]=V_buf
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Kc, s[14:15]=Vc, s16=base_pos, s17=slot, s18=B, s19=q_stride
    R4_S_LOAD_B64        34, 0, 64                  ; s34=kv_stride, s35=pad
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC0    .qs_ok
    R4_S_MOV_B32_LIT     19, 16384
.qs_ok:
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .kvs_ok
    R4_S_MOV_B32_LIT     34, 4096
.kvs_ok:
    R4_S_MOV_B32         36, 19                     ; s36 = q_stride

    ; WG decomposition: kvh = tgid & 7, row0 = (tgid >> 3) * 2
    R4_S_AND_B32         22, 2, R_IMM(7)            ; s22 = kvh
    R4_S_LSHR_B32        20, 2, R_IMM(3)
    R4_S_LSHL_B32        20, 20, R_IMM(1)           ; s20 = row0
    R4_S_CMP_LT_U32      20, 18
    R4_S_CBRANCH_SCC0    .done
    R4_S_ADD_CO_U32      37, 20, R_IMM(1)           ; s37 = row1 = row0 + 1

    ; Wave decomposition: wave_id = tid >> 5 (0..7), half = wave_id >> 2, q_sub = wave_id & 3
    R4_V_LSHRREV_B32_E32 5, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 23, 5                    ; s23 = wave_id
    R4_S_LSHR_B32        32, 23, R_IMM(2)           ; s32 = half (0 or 1)
    R4_S_AND_B32         33, 23, R_IMM(3)           ; s33 = q_sub (0..3)
    R4_S_LSHL_B32        21, 22, R_IMM(2)
    R4_S_ADD_CO_U32      21, 21, 33                 ; s21 = h = kvh*4 + q_sub

    ; out_q8 += row0 * 5120
    R4_S_MOV_B32_LIT     24, 5120
    R4_S_MUL_I32         24, 20, 24
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Q_ptr0 = Q_buf + row0 * q_stride + h * 512; Q_ptr1 (s[38:39]) = Q_ptr0 + q_stride
    R4_S_MUL_I32         24, 20, 36
    R4_S_LSHL_B32        25, 21, R_IMM(9)
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      38, 6, 36
    R4_S_ADD_CO_CI_U32   39, 7, R_IMM(0)

    ; K_buf/V_buf += kvh * 512 (F32)
    R4_S_LSHL_B32        24, 22, R_IMM(9)
    R4_S_ADD_CO_U32      8,  8,  24
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 24
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; K_cache/V_cache += slot_id * 8 MiB + kvh * 256 (F16)
    R4_S_LSHL_B32        24, 17, R_IMM(23)
    R4_S_LSHL_B32        25, 22, R_IMM(8)
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_ADD_CO_U32      12, 12, 24
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 24
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Per-lane and cooperative 16-pos tile addressing (keep v0 intact for WAVE32_QUANT_Q8_1)
    R4_V_AND_B32_E32     5,  R_IMM(31), 0           ; lane
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 5            ; lane * 8
    R4_S_LSHL_B32        24, 32, R_IMM(11)          ; half * 2048 (8 pos x 256 B)
    R4_V_ADD_NC_U32_E32  1,  24, 1                  ; v1 = half * 2048 + lane * 8
    R4_V_XOR_B32_E32     2,  R_IMM(16), 5
    R4_V_LSHLREV_B32_E32 2,  R_IMM(2), 2            ; v2 = (lane ^ 16) * 4
    R4_V_MOV_B32_LIT     3,  0xF1000000             ; v3 = -2^99f
    R4_V_LSHLREV_B32_E32 4,  R_IMM(4), 5            ; v4 = lane * 16

    R4_V_LSHRREV_B32_E32 6,  R_IMM(4), 0            ; v6 = t_sub (0..15)
    R4_V_AND_B32_E32     7,  R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 7,  R_IMM(4), 7            ; v7 = d_sub * 16 (0..240)
    R4_V_LSHLREV_B32_E32 5,  R_IMM(8), 6
    R4_V_ADD_NC_U32_E32  8,  R_VSRC(5), 7           ; v8 = LDS store offset (0..4080)

    ; Load Q_row0 -> v66..69 and Q_row1 -> v70..73 (guarded by row1 < B)
    R4_GLOBAL_LOAD_B128  66, 4, 6, 0
    R4_V_MOV_B32_E32     70, R_IMM(0)
    R4_V_MOV_B32_E32     71, R_IMM(0)
    R4_V_MOV_B32_E32     72, R_IMM(0)
    R4_V_MOV_B32_E32     73, R_IMM(0)
    R4_S_CMP_LT_U32      37, 18
    R4_S_CBRANCH_SCC0    .q1_skip
    R4_GLOBAL_LOAD_B128  70, 4, 38, 0
.q1_skip:

    ; Init O0 (v14..17), m0 (v18), l0 (v19), O1 (v20..23), m1 (v24), l1 (v25)
    R4_V_MOV_B32_E32     14, R_IMM(0)
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_V_MOV_B32_E32     16, R_IMM(0)
    R4_V_MOV_B32_E32     17, R_IMM(0)
    R4_V_MOV_B32_E32     18, R_VSRC(3)
    R4_V_MOV_B32_E32     19, R_IMM(0)
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_V_MOV_B32_E32     21, R_IMM(0)
    R4_V_MOV_B32_E32     22, R_IMM(0)
    R4_V_MOV_B32_E32     23, R_IMM(0)
    R4_V_MOV_B32_E32     24, R_VSRC(3)
    R4_V_MOV_B32_E32     25, R_IMM(0)
    R4_S_WAIT_LOADCNT    0

    ; Pre-scale Q0 (v66..69) and Q1 (v70..73) by log2(e)/sqrt(128) (kept live for Loop 2)
    R4_V_MUL_F32_LIT     66, 0x3E0295B5, 66
    R4_V_MUL_F32_LIT     67, 0x3E0295B5, 67
    R4_V_MUL_F32_LIT     68, 0x3E0295B5, 68
    R4_V_MUL_F32_LIT     69, 0x3E0295B5, 69
    R4_V_MUL_F32_LIT     70, 0x3E0295B5, 70
    R4_V_MUL_F32_LIT     71, 0x3E0295B5, 71
    R4_V_MUL_F32_LIT     72, 0x3E0295B5, 72
    R4_V_MUL_F32_LIT     73, 0x3E0295B5, 73

    ; Window starts: s26 = t_start0 = max(0, base_pos + row0 - 2047), s27 = t_start1
    R4_S_MOV_B32_LIT     25, 2047
    R4_S_ADD_CO_U32      24, 16, 20
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_CMP_LT_U32      25, 24
    R4_S_CBRANCH_SCC0    .ts0_ok
    R4_S_SUB_CO_U32      26, 24, 25
.ts0_ok:
    R4_S_ADD_CO_U32      24, 16, 37
    R4_S_MOV_B32         27, R_IMM(0)
    R4_S_CMP_LT_U32      25, 24
    R4_S_CBRANCH_SCC0    .ts1_ok
    R4_S_SUB_CO_U32      27, 24, 25
.ts1_ok:
    R4_S_CMP_LT_U32      26, 16
    R4_S_CBRANCH_SCC0    .ctx_skip

    ; Pack Q0 -> v10..11 and Q1 -> v12..13 in F16x2
    R4_S_MOV_B32_LIT     31, 0xFFFF
    PACK_F16_PAIR        10, 66, 67, 31, 58, 59
    PACK_F16_PAIR        11, 68, 69, 31, 58, 59
    PACK_F16_PAIR        12, 70, 71, 31, 58, 59
    PACK_F16_PAIR        13, 72, 73, 31, 58, 59

    R4_S_MOV_B32_LIT     25, 4095                   ; ring mask
    R4_S_MOV_B32         42, R_IMM(0)               ; s42 = LDS ping-pong offset (0 or 8192)
    R4_S_MOV_B32_LIT     43, 8192
    ISSUE_TILE16_LOAD    26

.tile_lp:
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_NC_U32_E32  5, 42, 8                   ; active LDS store offset
    R4_DS_STORE_B128     5, 26, 0
    R4_DS_STORE_B128     5, 30, 4096
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_ADD_CO_U32      29, 26, R_IMM(16)
    R4_S_CMP_LT_U32      29, 16
    R4_S_CBRANCH_SCC0    .no_next_tile
    ISSUE_TILE16_LOAD    29
.no_next_tile:

    R4_V_ADD_NC_U32_E32  9, 42, 1                   ; v9 = active LDS read base
    ; Fast unmasked path iff t_blk >= t_start1 and t_blk + 16 <= base_pos
    R4_S_CMP_GE_U32      26, 27
    R4_S_CBRANCH_SCC0    .partial_tile
    R4_S_CMP_GE_U32      16, 29
    R4_S_CBRANCH_SCC0    .partial_tile

    COMPUTE4_2ROW_FULL   0
    COMPUTE4_2ROW_FULL   1024
    R4_S_BRANCH          .tile_next

.partial_tile:
    ; Half 0 processes j = 0..7, half 1 processes j = 8..15
    R4_S_LSHL_B32        31, 32, R_IMM(3)           ; j0 = half * 8
    R4_S_ADD_CO_U32      40, 31, R_IMM(8)           ; j_end = j0 + 8
    R4_V_MOV_B32_E32     5, R_VSRC(9)
    R4_S_MOV_B32_LIT     30, 256
.j_lp:
    R4_S_ADD_CO_U32      41, 26, 31                 ; t = t_blk + j
    R4_S_CMP_LT_U32      41, 16
    R4_S_CBRANCH_SCC0    .tile_next
    R4_DS_LOAD_B64       34, 5, 0
    R4_DS_LOAD_B64       42, 5, 4096
    R4_S_WAIT_DSCNT      0
    R4_V_DOT2_F32_F16    50, R_VSRC(10), R_VSRC(34), R_IMM(0)
    R4_V_DOT2_F32_F16    50, R_VSRC(11), R_VSRC(35), R_VSRC(50)
    R4_V_DOT2_F32_F16    54, R_VSRC(12), R_VSRC(34), R_IMM(0)
    R4_V_DOT2_F32_F16    54, R_VSRC(13), R_VSRC(35), R_VSRC(54)
    R4_V_ADD_F32_DPP     50, 50, 50, 0x00B1
    R4_V_ADD_F32_DPP     54, 54, 54, 0x00B1
    R4_V_ADD_F32_DPP     50, 50, 50, 0x004E
    R4_V_ADD_F32_DPP     54, 54, 54, 0x004E
    R4_V_ADD_F32_DPP     50, 50, 50, 0x0164
    R4_V_ADD_F32_DPP     54, 54, 54, 0x0164
    R4_V_ADD_F32_DPP     50, 50, 50, 0x0168
    R4_V_ADD_F32_DPP     54, 54, 54, 0x0168
    R4_DS_BPERMUTE_B32   51, 2, 50
    R4_DS_BPERMUTE_B32   55, 2, 54
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     50, R_VSRC(50), 51
    R4_V_ADD_F32_E32     54, R_VSRC(54), 55
    UNPACK_F16X4         58, 59, 60, 61, 42, 43

    UPDATE_1ROW_POS      14, 18, 19, 50
    R4_S_CMP_GE_U32      41, 27                     ; t >= t_start1
    R4_S_CBRANCH_SCC0    .j_next
    UPDATE_1ROW_POS      20, 24, 25, 54
.j_next:
    R4_V_ADD_NC_U32_E32  5, 30, 5
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_LT_U32      31, 40
    R4_S_CBRANCH_SCC1    .j_lp

.tile_next:
    R4_S_CMP_LT_U32      29, 16
    R4_S_CBRANCH_SCC0    .ctx_done_merge
    R4_S_XOR_B32         42, 42, 43                 ; flip LDS ping-pong buffer (no trailing barrier)
    R4_S_MOV_B32         26, 29
    R4_S_BRANCH          .tile_lp

.ctx_done_merge:
    ; Barrier before reusing 8 KiB LDS to merge half 1 into half 0
    R4_S_BARRIER
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .half0_merge

    ; Half 1 writes O0 (q_sub*512), O1 (2048 + q_sub*512), and ml0/ml1 (4096 + q_sub*16)
    R4_S_LSHL_B32        24, 33, R_IMM(9)
    R4_V_ADD_NC_U32_E32  5, 24, 4
    R4_DS_STORE_B128     5, 14, 0
    R4_DS_STORE_B128     5, 20, 2048
    R4_S_LSHL_B32        24, 33, R_IMM(4)
    R4_V_MOV_B32_E32     5, 24
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_DS_STORE_B32      5, 18, 4096
    R4_DS_STORE_B32      5, 19, 4100
    R4_DS_STORE_B32      5, 24, 4104
    R4_DS_STORE_B32      5, 25, 4108
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_ENDPGM

.half0_merge:
    R4_S_BARRIER
    ; Merge row0 from half 1
    R4_S_LSHL_B32        24, 33, R_IMM(4)
    R4_V_MOV_B32_E32     5, 24
    R4_DS_LOAD_B32       50, 5, 4096
    R4_DS_LOAD_B32       51, 5, 4100
    R4_S_LSHL_B32        24, 33, R_IMM(9)
    R4_V_ADD_NC_U32_E32  5, 24, 4
    R4_DS_LOAD_B128      58, 5, 0
    R4_S_WAIT_DSCNT      0
    MERGE_HALF1_ROW      14, 18, 19

    ; Merge row1 from half 1
    R4_S_LSHL_B32        24, 33, R_IMM(4)
    R4_V_MOV_B32_E32     5, 24
    R4_DS_LOAD_B32       50, 5, 4104
    R4_DS_LOAD_B32       51, 5, 4108
    R4_S_LSHL_B32        24, 33, R_IMM(9)
    R4_V_ADD_NC_U32_E32  5, 24, 4
    R4_DS_LOAD_B128      58, 5, 2048
    R4_S_WAIT_DSCNT      0
    MERGE_HALF1_ROW      20, 24, 25
    R4_S_BRANCH          .dft_start

.ctx_skip:
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC0    .done

.dft_start:
    ; Loop 2 (half 0 only): all B draft tokens [0..B-1] shared across row0 and row1
    ; Q0_f32 in v66..69, Q1_f32 in v70..73 (already scaled by log2(e)/sqrt(128))
    R4_S_MOV_B32         26, R_IMM(0)
.dft_lp:
    R4_GLOBAL_LOAD_B128  34, 4, 8,  0
    R4_GLOBAL_LOAD_B128  58, 4, 10, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     50, R_VSRC(66), 34
    R4_V_FMAC_F32_E32    50, R_VSRC(67), 35
    R4_V_FMAC_F32_E32    50, R_VSRC(68), 36
    R4_V_FMAC_F32_E32    50, R_VSRC(69), 37
    R4_V_MUL_F32_E32     54, R_VSRC(70), 34
    R4_V_FMAC_F32_E32    54, R_VSRC(71), 35
    R4_V_FMAC_F32_E32    54, R_VSRC(72), 36
    R4_V_FMAC_F32_E32    54, R_VSRC(73), 37

    R4_V_ADD_F32_DPP     50, 50, 50, 0x00B1
    R4_V_ADD_F32_DPP     54, 54, 54, 0x00B1
    R4_V_ADD_F32_DPP     50, 50, 50, 0x004E
    R4_V_ADD_F32_DPP     54, 54, 54, 0x004E
    R4_V_ADD_F32_DPP     50, 50, 50, 0x0164
    R4_V_ADD_F32_DPP     54, 54, 54, 0x0164
    R4_V_ADD_F32_DPP     50, 50, 50, 0x0168
    R4_V_ADD_F32_DPP     54, 54, 54, 0x0168
    R4_DS_BPERMUTE_B32   51, 2, 50
    R4_DS_BPERMUTE_B32   55, 2, 54
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     50, R_VSRC(50), 51
    R4_V_ADD_F32_E32     54, R_VSRC(54), 55

    UPDATE_1ROW_POS      14, 18, 19, 50
    UPDATE_1ROW_POS      20, 24, 25, 54

    R4_S_ADD_CO_U32      8,  8,  34
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 34
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 18
    R4_S_CBRANCH_SCC1    .dft_lp

    ; Normalize and quantize row0 -> out_q8[row0] (temp VGPRs v34..45, SGPRs s24..29)
    R4_V_RCP_F32_E32     19, R_VSRC(19)
    R4_V_MUL_F32_E32     14, R_VSRC(14), 19
    R4_V_MUL_F32_E32     15, R_VSRC(15), 19
    R4_V_MUL_F32_E32     16, R_VSRC(16), 19
    R4_V_MUL_F32_E32     17, R_VSRC(17), 19

    R4_S_LSHL_B32        24, 33, R_IMM(9)           ; q_sub * 512
    R4_V_ADD_NC_U32_E32  5, 24, 4
    R4_DS_STORE_B128     5, 14, 0
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     10, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 10
    R4_V_ADD_NC_U32_E32  5, 24, 5
    R4_DS_LOAD_B32       14, 5, 0
    R4_DS_LOAD_B32       15, 5, 128
    R4_DS_LOAD_B32       16, 5, 256
    R4_DS_LOAD_B32       17, 5, 384
    R4_S_WAIT_DSCNT      0

    R4_S_LSHL_B32        24, 21, R_IMM(7)
    R4_V_ADD_NC_U32_E32  6, 24, 10
    WAVE32_QUANT_Q8_1    14, 6, 4, 34, 24
    R4_V_ADD_NC_U32_E32  6, R_IMM(32), 6
    WAVE32_QUANT_Q8_1    15, 6, 4, 34, 24
    R4_V_ADD_NC_U32_E32  6, R_IMM(32), 6
    WAVE32_QUANT_Q8_1    16, 6, 4, 34, 24
    R4_V_ADD_NC_U32_E32  6, R_IMM(32), 6
    WAVE32_QUANT_Q8_1    17, 6, 4, 34, 24

    ; Normalize and quantize row1 -> out_q8[row1] if row1 < B
    R4_S_CMP_LT_U32      37, 18
    R4_S_CBRANCH_SCC0    .done
    R4_S_MOV_B32_LIT     24, 5120
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_V_RCP_F32_E32     25, R_VSRC(25)
    R4_V_MUL_F32_E32     20, R_VSRC(20), 25
    R4_V_MUL_F32_E32     21, R_VSRC(21), 25
    R4_V_MUL_F32_E32     22, R_VSRC(22), 25
    R4_V_MUL_F32_E32     23, R_VSRC(23), 25

    R4_S_LSHL_B32        24, 33, R_IMM(9)
    R4_V_ADD_NC_U32_E32  5, 24, 4
    R4_DS_STORE_B128     5, 20, 0
    R4_S_WAIT_DSCNT      0

    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 10
    R4_V_ADD_NC_U32_E32  5, 24, 5
    R4_DS_LOAD_B32       20, 5, 0
    R4_DS_LOAD_B32       21, 5, 128
    R4_DS_LOAD_B32       22, 5, 256
    R4_DS_LOAD_B32       23, 5, 384
    R4_S_WAIT_DSCNT      0

    R4_S_LSHL_B32        24, 21, R_IMM(7)
    R4_V_ADD_NC_U32_E32  6, 24, 10
    WAVE32_QUANT_Q8_1    20, 6, 4, 34, 24
    R4_V_ADD_NC_U32_E32  6, R_IMM(32), 6
    WAVE32_QUANT_Q8_1    21, 6, 4, 34, 24
    R4_V_ADD_NC_U32_E32  6, R_IMM(32), 6
    WAVE32_QUANT_Q8_1    22, 6, 4, 34, 24
    R4_V_ADD_NC_U32_E32  6, R_IMM(32), 6
    WAVE32_QUANT_Q8_1    23, 6, 4, 34, 24

.done:
    R4_S_ENDPGM
