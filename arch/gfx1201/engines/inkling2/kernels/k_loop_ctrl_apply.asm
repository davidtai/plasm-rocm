; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_loop_ctrl_apply.asm
; Loop controller gain/forget gate application:
;   g = tanh(dot(W_gain[col], z[tok]))
;   f = tanh(dot(W_forget[col], z[tok]))
;   out[tok, col] = (1.0f - f) * h[tok, col] + g * m[tok, col]
;
; Kernarg (56B):
;   +0x00 u64 out_f32   (F32[B, 2304])
;   +0x08 u64 h_f32     (F32[B, 2304])
;   +0x10 u64 m_f32     (F32[B, 2304])
;   +0x18 u64 z_f32     (F32[B, 64])
;   +0x20 u64 W_gain    (F32[2304, 64])
;   +0x28 u64 W_forget  (F32[2304, 64])
;   +0x30 u32 B
;   +0x34 u32 pad
;
; Launch: block_x = 64, grid_x = ((B + 31) >> 5) * 2304, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%define IK_D_MODEL          2304
%define F32_NEG_2LOG2E      0xC038AA3B

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

; Stable tanh(vx) using exp2(-2*log2(e)*|x|); clobbers vt0, vt1, vt2.
; Assumes s21 = 0x7FFFFFFF and s22 = 0x80000000.
%macro TANH_F32 4               ; vx (in/out), vt0, vt1, vt2
    R4_V_AND_B32_E32     %2, 22, %1
    R4_V_AND_B32_E32     %3, 21, %1
    R4_V_MUL_F32_LIT     %3, F32_NEG_2LOG2E, %3
    R4_V_EXP_F32_E32     %3, R_VSRC(%3)
    R4_V_SUB_F32_E32     %4, R_F1, %3
    R4_V_ADD_F32_E32     %3, R_F1, %3
    R4_V_RCP_F32_E32     %3, R_VSRC(%3)
    R4_V_MUL_F32_E32     %1, R_VSRC(%4), %3
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %2
%endmacro

; Dot 4 K-elements (wg_base even, wf_base odd) across N tokens (8 or 32)
; into interleaved accumulators dot_g[t]=v(24+2t), dot_f[t]=v(25+2t).
%macro DOT_K4_BURST 3           ; N (8 or 32), wg_base, wf_base
    %if (%1) == 8
        %assign _t 0
        %rep 8
            R4_S_LOAD_B128       32 + _t * 4, 24, _t * 256
            %assign _t _t + 1
        %endrep
        R4_S_WAIT_KMCNT      0
        %assign _t 0
        %rep 8
            %assign _sz (32 + _t * 4)
            %assign _dg (24 + _t * 2)
            %assign _df (25 + _t * 2)
            R4_V_DUAL_FMAC_F32   _dg, _sz + 0, %2 + 0, _df, _sz + 0, %3 + 0
            R4_V_DUAL_FMAC_F32   _dg, _sz + 1, %2 + 1, _df, _sz + 1, %3 + 1
            R4_V_DUAL_FMAC_F32   _dg, _sz + 2, %2 + 2, _df, _sz + 2, %3 + 2
            R4_V_DUAL_FMAC_F32   _dg, _sz + 3, %2 + 3, _df, _sz + 3, %3 + 3
            %assign _t _t + 1
        %endrep
    %else
        %assign _half 0
        %rep 2
            %assign _j 0
            %rep 16
                R4_S_LOAD_B128       32 + _j * 4, 24, (_half * 16 + _j) * 256
                %assign _j _j + 1
            %endrep
            R4_S_WAIT_KMCNT      0
            %assign _j 0
            %rep 16
                %assign _t (_half * 16 + _j)
                %assign _sz (32 + _j * 4)
                %assign _dg (24 + _t * 2)
                %assign _df (25 + _t * 2)
                R4_V_DUAL_FMAC_F32   _dg, _sz + 0, %2 + 0, _df, _sz + 0, %3 + 0
                R4_V_DUAL_FMAC_F32   _dg, _sz + 1, %2 + 1, _df, _sz + 1, %3 + 1
                R4_V_DUAL_FMAC_F32   _dg, _sz + 2, %2 + 2, _df, _sz + 2, %3 + 2
                R4_V_DUAL_FMAC_F32   _dg, _sz + 3, %2 + 3, _df, _sz + 3, %3 + 3
                %assign _j _j + 1
            %endrep
            %assign _half _half + 1
        %endrep
    %endif
%endmacro

; Apply tile of N tokens (8 or 32) with double-buffered W loads (W_A: v4..7/v9..12,
; W_B: v14..17/v19..22) and 8-token batched epilogue.
%macro APPLY_TILE_BATCH 2       ; N, label_prefix
    %assign _t 0
    %rep %1
        R4_V_MOV_B32_E32     24 + _t * 2, R_IMM(0)
        R4_V_MOV_B32_E32     25 + _t * 2, R_IMM(0)
        %assign _t _t + 1
    %endrep

    R4_V_MOV_B32_E32     3, R_VSRC(2)               ; v3 = tid * 256
    R4_S_MOV_B32         24, 10                     ; s[24:25] = z_k_ptr
    R4_S_MOV_B32         25, 11

    ; Prime k = 0 into W_A (W_gain in v4..7, W_forget in v9..12)
    R4_GLOBAL_LOAD_B128  4, 3, 12, 0
    R4_GLOBAL_LOAD_B128  9, 3, 14, 0
    R4_V_ADD_NC_U32_E32  3, R_IMM(16), 3

    R4_S_MOV_B32         20, R_IMM(0)               ; pair iter = 0..7
%2_klp:
    ; Prefetch k_odd into W_B (W_gain in v14..17, W_forget in v19..22)
    R4_GLOBAL_LOAD_B128  14, 3, 12, 0
    R4_GLOBAL_LOAD_B128  19, 3, 14, 0
    R4_V_ADD_NC_U32_E32  3, R_IMM(16), 3
    R4_S_WAIT_LOADCNT    2

    DOT_K4_BURST         %1, 4, 9

    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)

    R4_S_CMP_LT_U32      20, R_IMM(7)
    R4_S_CBRANCH_SCC0    %2_last_wait
    R4_GLOBAL_LOAD_B128  4, 3, 12, 0
    R4_GLOBAL_LOAD_B128  9, 3, 14, 0
    R4_V_ADD_NC_U32_E32  3, R_IMM(16), 3
    R4_S_WAIT_LOADCNT    2
    R4_S_BRANCH          %2_do_b
%2_last_wait:
    R4_S_WAIT_LOADCNT    0
%2_do_b:
    DOT_K4_BURST         %1, 14, 19

    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_LT_U32      20, R_IMM(8)
    R4_S_CBRANCH_SCC1    %2_klp

    ; 8-token batched epilogue: issue 8 pairs of (h, m) loads into v4..v19,
    ; evaluate 16 tanh ops while loads are in flight, wait once, store 8 rows.
    %assign _blk 0
    %rep (%1) / 8
        %assign _j 0
        %rep 8
            R4_GLOBAL_LOAD_B32   4  + _j, 1, 6, 0
            R4_GLOBAL_LOAD_B32   12 + _j, 1, 8, 0
            R4_S_ADD_CO_U32      6, 6, 23
            R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
            R4_S_ADD_CO_U32      8, 8, 23
            R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
            %assign _j _j + 1
        %endrep

        %assign _j 0
        %rep 8
            %assign _t (_blk * 8 + _j)
            TANH_F32             24 + _t * 2, 20, 21, 22
            TANH_F32             25 + _t * 2, 20, 21, 22
            %assign _j _j + 1
        %endrep

        R4_S_WAIT_LOADCNT    0

        %assign _j 0
        %rep 8
            %assign _t (_blk * 8 + _j)
            R4_V_SUB_F32_E32     20, R_F1, 25 + _t * 2
            R4_V_MUL_F32_E32     20, R_VSRC(20), 4 + _j
            R4_V_FMAC_F32_E32    20, R_VSRC(24 + _t * 2), 12 + _j
            R4_GLOBAL_STORE_B32  1, 20, 4, 0
            R4_S_ADD_CO_U32      4, 4, 23
            R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
            %assign _j _j + 1
        %endrep
        %assign _blk _blk + 1
    %endrep

    R4_S_MOV_B32_LIT     20, (%1) * 256
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_SUB_CO_U32      17, 17, R_IMM(%1)
%endmacro

RDNA4_KERNEL_DESC 256, 56, 0, 88, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=h, s[8:9]=m, s[10:11]=z
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=W_gain, s[14:15]=W_forget
    R4_S_LOAD_B32        16, 0, 48                  ; s16 = B
    R4_S_WAIT_KMCNT      0

    ; t_blk = tgid / 36 = (tgid >> 2) / 9; c_blk = tgid - t_blk * 36 (0..35)
    R4_S_LSHR_B32        18, 2, R_IMM(2)
    R4_COLL_S_MUL_HI_U32_LIT 18, 18, 0x38E38E39
    R4_S_LSHR_B32        18, 18, R_IMM(1)           ; s18 = t_blk
    R4_S_MUL_I32         19, 18, R_IMM(36)
    R4_S_SUB_CO_U32      19, 2, 19                  ; s19 = c_blk (0..35)

    R4_S_LSHL_B32        18, 18, R_IMM(5)           ; s18 = t0 = t_blk * 32
    R4_S_CMP_LT_U32      18, 16
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:
    ; s17 = ntok = min(32, B - t0)
    R4_S_SUB_CO_U32      17, 16, 18
    R4_S_CMP_LT_U32      R_IMM(32), 17
    R4_S_CBRANCH_SCC0    .ntok_ok
    R4_S_MOV_B32         17, R_IMM(32)
.ntok_ok:
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_LSHLREV_B32_E32 2, R_IMM(8), 0             ; v2 = tid * 256

    ; Advance W_gain, W_forget by c_blk * 64 * 64 * 4 = c_blk << 14
    R4_S_LSHL_B32        20, 19, R_IMM(14)
    R4_S_ADD_CO_U32      12, 12, 20
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 20
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Advance out, h, m by t0 * 9216 + c_blk * 256; z by t0 * 256
    R4_S_MOV_B32_LIT     23, IK_D_MODEL * 4         ; s23 = 9216
    R4_S_MUL_I32         20, 18, 23
    R4_S_LSHL_B32        26, 19, R_IMM(8)           ; c_blk * 256
    R4_S_ADD_CO_U32      20, 20, 26
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHL_B32        20, 18, R_IMM(8)           ; t0 * 256
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MOV_B32_LIT     21, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     22, 0x80000000

    ; Full 32-token tile
    R4_S_CMP_EQ_U32      17, R_IMM(32)
    R4_S_CBRANCH_SCC0    .try_t8
    APPLY_TILE_BATCH     32, .t32
    R4_S_ENDPGM

    ; 8-token tiles
.try_t8:
    R4_S_CMP_GE_U32      17, R_IMM(8)
    R4_S_CBRANCH_SCC0    .try_t1
    APPLY_TILE_BATCH     8, .t8
    R4_S_BRANCH          .try_t8

    ; 1-token loop (handles B = 1 and any 1..7 remainder)
.try_t1:
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

.t1_lp:
    R4_V_MOV_B32_E32     24, R_IMM(0)               ; dot_g
    R4_V_MOV_B32_E32     25, R_IMM(0)               ; dot_f
    R4_V_MOV_B32_E32     3, R_VSRC(2)
    R4_S_MOV_B32         24, 10
    R4_S_MOV_B32         25, 11
    R4_S_MOV_B32         20, R_IMM(0)

    R4_GLOBAL_LOAD_B128  4, 3, 12, 0
    R4_GLOBAL_LOAD_B128  9, 3, 14, 0
    R4_V_ADD_NC_U32_E32  3, R_IMM(16), 3

.t1_klp:
    R4_GLOBAL_LOAD_B128  14, 3, 12, 0
    R4_GLOBAL_LOAD_B128  19, 3, 14, 0
    R4_V_ADD_NC_U32_E32  3, R_IMM(16), 3
    R4_S_LOAD_B256       32, 24, 0                  ; 8 floats of z (k_even + k_odd)
    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_KMCNT      0

    R4_V_DUAL_FMAC_F32   24, 32, 4, 25, 32, 9
    R4_V_DUAL_FMAC_F32   24, 33, 5, 25, 33, 10
    R4_V_DUAL_FMAC_F32   24, 34, 6, 25, 34, 11
    R4_V_DUAL_FMAC_F32   24, 35, 7, 25, 35, 12

    R4_S_CMP_LT_U32      20, R_IMM(7)
    R4_S_CBRANCH_SCC0    .t1_last_wait
    R4_GLOBAL_LOAD_B128  4, 3, 12, 0
    R4_GLOBAL_LOAD_B128  9, 3, 14, 0
    R4_V_ADD_NC_U32_E32  3, R_IMM(16), 3
    R4_S_WAIT_LOADCNT    2
    R4_S_BRANCH          .t1_do_b
.t1_last_wait:
    R4_S_WAIT_LOADCNT    0
.t1_do_b:
    R4_V_DUAL_FMAC_F32   24, 36, 14, 25, 36, 19
    R4_V_DUAL_FMAC_F32   24, 37, 15, 25, 37, 20
    R4_V_DUAL_FMAC_F32   24, 38, 16, 25, 38, 21
    R4_V_DUAL_FMAC_F32   24, 39, 17, 25, 39, 22

    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_LT_U32      20, R_IMM(8)
    R4_S_CBRANCH_SCC1    .t1_klp

    R4_GLOBAL_LOAD_B32   4, 1, 6, 0
    R4_GLOBAL_LOAD_B32   5, 1, 8, 0
    TANH_F32             24, 20, 21, 22
    TANH_F32             25, 20, 21, 22
    R4_S_WAIT_LOADCNT    0

    R4_V_SUB_F32_E32     20, R_F1, 25
    R4_V_MUL_F32_E32     20, R_VSRC(20), 4
    R4_V_FMAC_F32_E32    20, R_VSRC(24), 5
    R4_GLOBAL_STORE_B32  1, 20, 4, 0

    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 23
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_MOV_B32_LIT     20, 256
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_SUB_CO_U32      17, 17, R_IMM(1)
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .t1_lp

.done:
    R4_S_ENDPGM
