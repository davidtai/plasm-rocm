; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_moe_dn_q8_b8_sr.asm
; RDNA4 (gfx1201) Deduplicated B=1..8 MoE Down Q8_0 x Q8_1 * topk_w.
;
; 4 Wave32s/WG (block_x=128), 8 rows per wave (4 lanes per row, 9 steps for
; 36 Q8_0 blocks = K=1152) = 32 output rows per WG (72 row blocks cover M=2304).
; Reads W_q8 once per unique expert u across all active tokens in uniq_mask[u].
;
; Kernarg (64B):
;   +0x00 u64 part_f32   (F32[B, 8, 2304], slot_stride=9216 B)
;   +0x08 u64 W_q8       (Q8_0[128, 2304, 1152], row=1224 B, exp=2820096 B)
;   +0x10 u64 mid_q8     (Q8_1[B, 8, 36], slot_stride=1440 B)
;   +0x18 u64 uniq_ids   (U32[64])
;   +0x20 u64 uniq_mask  (U32[64])
;   +0x28 u64 uniq_slots (U32[64])
;   +0x30 u64 topk_w     (F32[B, 8])
;   +0x38 u32 max_u      (min(64, B * 8))
;   +0x3C u32 pad
; Launch: block_x = 128, grid_x = max_u * 72 * 128, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 48, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro Q8_DOT_TOK 3                 ; tok_idx (0..7), acc_v, done_lbl
    R4_COLL_S_BITCMP1_B32 39, R_IMM(%1)
    R4_S_CBRANCH_SCC0    %%skip_t

%if (%1) == 0
    R4_S_AND_B32         40, 24, R_IMM(7)
%else
    R4_S_LSHR_B32        40, 24, R_IMM((%1) * 4)
    R4_S_AND_B32         40, 40, R_IMM(7)
    R4_S_ADD_CO_U32      40, 40, R_IMM((%1) * 8)
%endif
    R4_S_MOV_B32_LIT     41, 1440
    R4_S_MUL_I32         40, 40, 41
    R4_S_ADD_CO_U32      42, 8, 40
    R4_S_ADD_CO_CI_U32   43, 9, R_IMM(0)

    R4_GLOBAL_LOAD_B32   22, 2, 42, 0
    R4_GLOBAL_LOAD_B128  24, 2, 42, 8
    R4_GLOBAL_LOAD_B128  28, 2, 42, 24
    R4_S_WAIT_LOADCNT    0

    R4_V_DOT4_I32_I8     32, R_VSRC(14), R_VSRC(24), R_IMM(0)
    R4_V_DOT4_I32_I8     32, R_VSRC(15), R_VSRC(25), R_VSRC(32)
    R4_V_DOT4_I32_I8     32, R_VSRC(16), R_VSRC(26), R_VSRC(32)
    R4_V_DOT4_I32_I8     32, R_VSRC(17), R_VSRC(27), R_VSRC(32)
    R4_V_DOT4_I32_I8     32, R_VSRC(18), R_VSRC(28), R_VSRC(32)
    R4_V_DOT4_I32_I8     32, R_VSRC(19), R_VSRC(29), R_VSRC(32)
    R4_V_DOT4_I32_I8     32, R_VSRC(20), R_VSRC(30), R_VSRC(32)
    R4_V_DOT4_I32_I8     32, R_VSRC(21), R_VSRC(31), R_VSRC(32)
    R4_V_CVT_F32_I32_E32 32, R_VSRC(32)
    R4_V_MUL_F32_E32     33, R_VSRC(12), 22
    R4_V_FMAC_F32_E32    %2, R_VSRC(33), 32

    R4_COLL_S_BITSET0_B32 39, R_IMM(%1)
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC1    %3
%%skip_t:
%endmacro

%macro STORE_TOK 2                  ; tok_idx, acc_v
    R4_COLL_S_BITCMP1_B32 23, R_IMM(%1)
    R4_S_CBRANCH_SCC0    %%skip_s

    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E

%if (%1) == 0
    R4_S_AND_B32         40, 24, R_IMM(7)
%else
    R4_S_LSHR_B32        40, 24, R_IMM((%1) * 4)
    R4_S_AND_B32         40, 40, R_IMM(7)
    R4_S_ADD_CO_U32      40, 40, R_IMM((%1) * 8)
%endif
    R4_S_LSHL_B32        41, 40, R_IMM(2)
    R4_S_ADD_CO_U32      42, 16, 41
    R4_S_ADD_CO_CI_U32   43, 17, R_IMM(0)
    R4_S_LOAD_B32        44, 42, 0

    R4_S_MOV_B32_LIT     41, 9216
    R4_S_MUL_I32         40, 40, 41
    R4_S_ADD_CO_U32      42, 4, 40
    R4_S_ADD_CO_CI_U32   43, 5, R_IMM(0)
    R4_S_WAIT_KMCNT      0

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_V_MUL_F32_E32     %2, 44, %2
    R4_GLOBAL_STORE_B32  4, %2, 42, 0
    R4_S_MOV_B32         S_EXEC_LO, 45
%%skip_s:
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = u * 72 + rblk
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=part, s[6:7]=W, s[8:9]=mid, s[10:11]=ids
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=mask, s[14:15]=slots, s[16:17]=w, s18=max_u
    R4_S_WAIT_KMCNT      0

    ; Exact divmod by 72: s20 = u, s21 = rblk (0..71)
    R4_COLL_S_MUL_HI_U32_LIT 20, 2, 0xE38E38E4
    R4_S_LSHR_B32        20, 20, R_IMM(6)
    R4_S_MOV_B32_LIT     21, 72
    R4_S_MUL_I32         21, 20, 21
    R4_S_SUB_CO_U32      21, 2, 21

    R4_S_CMP_LT_U32      20, 18
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        22, 20, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 22
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 22
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 22
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        22, 10, 0                  ; s22 = exp_id
    R4_S_LOAD_B32        23, 12, 0                  ; s23 = uniq_mask
    R4_S_LOAD_B32        24, 14, 0                  ; s24 = uniq_slots
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      22, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; Wave and lane geometry: 4 waves x 8 rows (4 lanes per row)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 25, 1                    ; s25 = wave_id (0..3)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; lane (0..31)
    R4_V_LSHRREV_B32_E32 5, R_IMM(2), 1             ; r_in_w (0..7)
    R4_V_AND_B32_E32     3, R_IMM(3), 1             ; v3 = k_lane (0..3)

    ; row_base = rblk * 32 + wave_id * 8 -> s26
    R4_S_LSHL_B32        26, 21, R_IMM(5)
    R4_S_LSHL_B32        40, 25, R_IMM(3)
    R4_S_ADD_CO_U32      26, 26, 40

    ; W_q8 += exp_id * 2820096 + row_base * 1224
    R4_S_MOV_B32_LIT     40, 2820096
    R4_S_MUL_I32         42, 22, 40
    R4_S_MUL_HI_U32      43, 22, 40
    R4_S_ADD_CO_U32      6, 6, 42
    R4_S_ADD_CO_CI_U32   7, 7, 43

    R4_S_MOV_B32_LIT     40, 1224
    R4_S_MUL_I32         42, 26, 40
    R4_S_ADD_CO_U32      6, 6, 42
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; part_f32 += row_base * 4; v4 = r_in_w * 4
    R4_S_LSHL_B32        40, 26, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 40
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 5

    ; v1 = r_in_w * 1224 + k_lane * 34; v2 = k_lane * 40
    R4_S_MOV_B32_LIT     40, 1224
    R4_V_MUL_LO_U32      1, R_VSRC(5), 40
    R4_V_MUL_LO_U32      6, R_VSRC(3), R_IMM(34)
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 6
    R4_V_MUL_LO_U32      2, R_VSRC(3), R_IMM(40)

%assign _r 34
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32_LIT     36, 136                    ; 4 * 34 B W step
    R4_S_MOV_B32_LIT     37, 160                    ; 4 * 40 B X step
    R4_S_MOV_B32         35, R_IMM(0)

.k_loop:
    R4_GLOBAL_LOAD_U16   12, 1, 6, 0
    R4_GLOBAL_LOAD_B128  14, 1, 6, 2
    R4_GLOBAL_LOAD_B128  18, 1, 6, 18
    R4_S_WAIT_LOADCNT    0
    R4_V_CVT_F32_F16_E32 12, R_VSRC(12)

    R4_S_MOV_B32         39, 23
%assign _t 0
%rep 8
    Q8_DOT_TOK           _t, (34 + _t), .k_toks_done
%assign _t (_t + 1)
%endrep
.k_toks_done:

    R4_V_ADD_NC_U32_E32  1, 36, 1
    R4_V_ADD_NC_U32_E32  2, 37, 2
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_LT_U32      35, R_IMM(9)
    R4_S_CBRANCH_SCC1    .k_loop

%assign _t 0
%rep 8
    STORE_TOK            _t, (34 + _t)
%assign _t (_t + 1)
%endrep

.done:
    R4_S_ENDPGM
