; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_moe_dn_nvfp4_b8_sr.asm
; RDNA4 (gfx1201) Deduplicated B=1..8 MoE Down NVFP4 x Q8_1 * scale * topk_w.
;
; 4 Wave32s/WG (block_x=128), 8 rows per wave (4 lanes per row) = 32 output
; rows per WG (72 row blocks cover M=2304). Single-token unique experts
; (popcount(uniq_mask) == 1) use a double-buffered W/X pipeline with 4-way
; interleaved zero-stall NVFP4 unpack; multi-token experts reuse 4-way unpacked
; W across active tokens.
;
; Kernarg (80B):
;   +0x00 u64 part_f32   (F32[B, 8, 2304], slot_stride=9216 B)
;   +0x08 u64 W_nvfp4    (NVFP4[128, 2304, 1152], row=648 B, exp=1492992 B)
;   +0x10 u64 scale_f32  (F32[128], or 0 for 1.0f)
;   +0x18 u64 mid_q8     (Q8_1[B, 8, 36], slot_stride=1440 B)
;   +0x20 u64 uniq_ids   (U32[64])
;   +0x28 u64 uniq_mask  (U32[64])
;   +0x30 u64 uniq_slots (U32[64])
;   +0x38 u64 topk_w     (F32[B, 8])
;   +0x40 u64 ue4m3_lut  (F32[256])
;   +0x48 u32 max_u      (min(64, B * 8))
;   +0x4C u32 pad
; Launch: block_x = 128, grid_x = max_u * 72 * 128, lds_bytes = 1024
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 80, 1024, 64, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_BFI_B32 4               ; vdst, mask, true_v, false_v (VOP3 op=0x212)
    dd (0xD6120000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; Unpack 16 NVFP4 weights -> signed i8x4 (v50..v57 scratch).
; Unpacks (w0 lo, w1 lo, w0 hi, w1 hi) -> (d0, d0+1, d0+2, d0+3).
%macro NVFP4_UNPACK16_MT 3          ; dst_base, w0_v, w1_v
    R4_V_AND_B32_E32     50, R_VSRC(6), %2
    R4_V_AND_B32_E32     51, R_VSRC(6), %3
    R4_V_LSHRREV_B32_E32 52, R_IMM(4), %2
    R4_V_LSHRREV_B32_E32 53, R_IMM(4), %3
    R4_V_LSHLREV_B32_E32 54, R_IMM(4), %2
    R4_V_LSHLREV_B32_E32 55, R_IMM(4), %3
    R4_V_AND_B32_E32     52, R_VSRC(6), 52
    R4_V_AND_B32_E32     53, R_VSRC(6), 53
    R4_V_AND_B32_E32     54, R_VSRC(7), 54
    R4_V_AND_B32_E32     55, R_VSRC(7), 55
    R4_V_AND_B32_E32     56, R_VSRC(7), %2
    R4_V_AND_B32_E32     57, R_VSRC(7), %3
    R4_V_PERM_B32        54, R_NEG(1), R_IMM(0), R_VSRC(54)
    R4_V_PERM_B32        55, R_NEG(1), R_IMM(0), R_VSRC(55)
    R4_V_PERM_B32        56, R_NEG(1), R_IMM(0), R_VSRC(56)
    R4_V_PERM_B32        57, R_NEG(1), R_IMM(0), R_VSRC(57)
    R4_V_PERM_B32        (%1 + 0), R_VSRC(3), R_VSRC(2), R_VSRC(50)
    R4_V_PERM_B32        (%1 + 1), R_VSRC(3), R_VSRC(2), R_VSRC(51)
    R4_V_PERM_B32        (%1 + 2), R_VSRC(3), R_VSRC(2), R_VSRC(52)
    R4_V_PERM_B32        (%1 + 3), R_VSRC(3), R_VSRC(2), R_VSRC(53)
    R4_V_PERM_B32        50, R_VSRC(5), R_VSRC(4), R_VSRC(50)
    R4_V_PERM_B32        51, R_VSRC(5), R_VSRC(4), R_VSRC(51)
    R4_V_PERM_B32        52, R_VSRC(5), R_VSRC(4), R_VSRC(52)
    R4_V_PERM_B32        53, R_VSRC(5), R_VSRC(4), R_VSRC(53)
    R4_V_BFI_B32         (%1 + 0), R_VSRC(54), R_VSRC(50), R_VSRC(%1 + 0)
    R4_V_BFI_B32         (%1 + 1), R_VSRC(55), R_VSRC(51), R_VSRC(%1 + 1)
    R4_V_BFI_B32         (%1 + 2), R_VSRC(56), R_VSRC(52), R_VSRC(%1 + 2)
    R4_V_BFI_B32         (%1 + 3), R_VSRC(57), R_VSRC(53), R_VSRC(%1 + 3)
%endmacro

; Single-token fast path helpers (v60 holds store offset; 12 free temps:
; m=v0,1,8,23; s=v32,33,59,61; d=v57,58,62,63)
%macro S1_LOAD_W 3                  ; sc_v, lo_v, hi_v
    R4_GLOBAL_LOAD_B32   %1, 9, 6, 0
    R4_GLOBAL_LOAD_B128  %2, 9, 6, 4
    R4_GLOBAL_LOAD_B128  %3, 9, 6, 20
%endmacro

%macro S1_LOAD_X_LO 0
    R4_GLOBAL_LOAD_B32   34, 10, 10, 0
    R4_GLOBAL_LOAD_B128  36, 10, 10, 8
    R4_GLOBAL_LOAD_B128  40, 10, 10, 24
%endmacro

%macro S1_LOAD_X_HI 0
    R4_GLOBAL_LOAD_B32   35, 10, 10, 40
    R4_GLOBAL_LOAD_B128  44, 10, 10, 48
    R4_GLOBAL_LOAD_B128  48, 10, 10, 64
%endmacro

%macro S1_LOAD_X 0
    S1_LOAD_X_LO
    S1_LOAD_X_HI
%endmacro

; 4-way zero-stall unpack + 2-acc DP4A for 16 weights (wait_ds=1 inserts s_wait_dscnt 0)
%macro S1_DOT16_4W 7                ; acc_v, w0_v, w1_v, qx_base, dx_v, sw_v, wait_ds
    R4_V_AND_B32_E32     0,  R_VSRC(6), %2
    R4_V_AND_B32_E32     1,  R_VSRC(6), %3
    R4_V_LSHRREV_B32_E32 8,  R_IMM(4), %2
    R4_V_LSHRREV_B32_E32 23, R_IMM(4), %3
    R4_V_LSHLREV_B32_E32 32, R_IMM(4), %2
    R4_V_LSHLREV_B32_E32 33, R_IMM(4), %3
    R4_V_AND_B32_E32     8,  R_VSRC(6), 8
    R4_V_AND_B32_E32     23, R_VSRC(6), 23
    R4_V_AND_B32_E32     32, R_VSRC(7), 32
    R4_V_AND_B32_E32     33, R_VSRC(7), 33
    R4_V_AND_B32_E32     59, R_VSRC(7), %2
    R4_V_AND_B32_E32     61, R_VSRC(7), %3
    R4_V_PERM_B32        32, R_NEG(1), R_IMM(0), R_VSRC(32)
    R4_V_PERM_B32        33, R_NEG(1), R_IMM(0), R_VSRC(33)
    R4_V_PERM_B32        59, R_NEG(1), R_IMM(0), R_VSRC(59)
    R4_V_PERM_B32        61, R_NEG(1), R_IMM(0), R_VSRC(61)
    R4_V_PERM_B32        57, R_VSRC(3), R_VSRC(2), R_VSRC(0)
    R4_V_PERM_B32        58, R_VSRC(3), R_VSRC(2), R_VSRC(1)
    R4_V_PERM_B32        62, R_VSRC(3), R_VSRC(2), R_VSRC(8)
    R4_V_PERM_B32        63, R_VSRC(3), R_VSRC(2), R_VSRC(23)
    R4_V_PERM_B32        0,  R_VSRC(5), R_VSRC(4), R_VSRC(0)
    R4_V_PERM_B32        1,  R_VSRC(5), R_VSRC(4), R_VSRC(1)
    R4_V_PERM_B32        8,  R_VSRC(5), R_VSRC(4), R_VSRC(8)
    R4_V_PERM_B32        23, R_VSRC(5), R_VSRC(4), R_VSRC(23)
    R4_V_BFI_B32         57, R_VSRC(32), R_VSRC(0),  R_VSRC(57)
    R4_V_BFI_B32         58, R_VSRC(33), R_VSRC(1),  R_VSRC(58)
    R4_V_BFI_B32         62, R_VSRC(59), R_VSRC(8),  R_VSRC(62)
    R4_V_BFI_B32         63, R_VSRC(61), R_VSRC(23), R_VSRC(63)
    R4_V_DOT4_I32_I8     56, R_VSRC(57), R_VSRC(%4 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     0,  R_VSRC(58), R_VSRC(%4 + 1), R_IMM(0)
    R4_V_DOT4_I32_I8     56, R_VSRC(62), R_VSRC(%4 + 2), R_VSRC(56)
    R4_V_DOT4_I32_I8     0,  R_VSRC(63), R_VSRC(%4 + 3), R_VSRC(0)
    R4_V_ADD_NC_U32_E32  56, R_VSRC(56), 0
    R4_V_CVT_F32_I32_E32 56, R_VSRC(56)
%if %7 == 1
    R4_S_WAIT_DSCNT      0
%endif
    R4_V_MUL_F32_E32     58, R_VSRC(%5), %6
    R4_V_FMAC_F32_E32    %1, R_VSRC(58), 56
%endmacro

%macro S1_COMPUTE_LO 3              ; acc_v, sc_v, lo_v
    R4_V_BFE_U32         52, R_VSRC(%2), R_IMM(0), R_IMM(8)
    R4_V_BFE_U32         53, R_VSRC(%2), R_IMM(8), R_IMM(8)
    R4_V_BFE_U32         54, R_VSRC(%2), R_IMM(16), R_IMM(8)
    R4_V_BFE_U32         55, R_VSRC(%2), R_IMM(24), R_IMM(8)
    R4_V_LSHLREV_B32_E32 52, R_IMM(2), 52
    R4_V_LSHLREV_B32_E32 53, R_IMM(2), 53
    R4_V_LSHLREV_B32_E32 54, R_IMM(2), 54
    R4_V_LSHLREV_B32_E32 55, R_IMM(2), 55

    R4_DS_LOAD_B32       52, 52, 0
    R4_DS_LOAD_B32       53, 53, 0
    R4_DS_LOAD_B32       54, 54, 0
    R4_DS_LOAD_B32       55, 55, 0

    S1_DOT16_4W          %1, (%3 + 0), (%3 + 1), 36, 34, 52, 1
    S1_DOT16_4W          %1, (%3 + 2), (%3 + 3), 40, 34, 53, 0
%endmacro

%macro S1_COMPUTE_HI 2              ; acc_v, hi_v
    S1_DOT16_4W          %1, (%2 + 0), (%2 + 1), 44, 35, 54, 0
    S1_DOT16_4W          %1, (%2 + 2), (%2 + 3), 48, 35, 55, 0
%endmacro

; Load 64-weight NVFP4 block at (s[6:7] + v9) into scales v20..v23 and i8x4 v24..v39.
%macro NVFP4_LOAD_UNPACK_BLK64 0
    R4_GLOBAL_LOAD_B32   40, 9, 6, 0
    R4_GLOBAL_LOAD_B128  42, 9, 6, 4
    R4_GLOBAL_LOAD_B128  46, 9, 6, 20
    R4_S_WAIT_LOADCNT    0

    R4_V_BFE_U32         20, R_VSRC(40), R_IMM(0), R_IMM(8)
    R4_V_BFE_U32         21, R_VSRC(40), R_IMM(8), R_IMM(8)
    R4_V_BFE_U32         22, R_VSRC(40), R_IMM(16), R_IMM(8)
    R4_V_BFE_U32         23, R_VSRC(40), R_IMM(24), R_IMM(8)
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 20
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22
    R4_V_LSHLREV_B32_E32 23, R_IMM(2), 23

    R4_DS_LOAD_B32       20, 20, 0
    R4_DS_LOAD_B32       21, 21, 0
    R4_DS_LOAD_B32       22, 22, 0
    R4_DS_LOAD_B32       23, 23, 0

    NVFP4_UNPACK16_MT    24, 42, 43
    NVFP4_UNPACK16_MT    28, 44, 45
    NVFP4_UNPACK16_MT    32, 46, 47
    NVFP4_UNPACK16_MT    36, 48, 49
    R4_S_WAIT_DSCNT      0
%endmacro

%macro NVFP4_DOT_TOK 3              ; tok_idx (0..7), acc_v, done_lbl
    R4_COLL_S_BITCMP1_B32 39, R_IMM(%1)
    R4_S_CBRANCH_SCC0    %%skip_t

%if (%1) == 0
    R4_S_AND_B32         40, 28, R_IMM(7)
%else
    R4_S_LSHR_B32        40, 28, R_IMM((%1) * 4)
    R4_S_AND_B32         40, 40, R_IMM(7)
    R4_S_ADD_CO_U32      40, 40, R_IMM((%1) * 8)
%endif
    R4_S_MOV_B32_LIT     41, 1440
    R4_S_MUL_I32         40, 40, 41
    R4_S_ADD_CO_U32      42, 10, 40
    R4_S_ADD_CO_CI_U32   43, 11, R_IMM(0)

    R4_GLOBAL_LOAD_B32   40, 10, 42, 0
    R4_GLOBAL_LOAD_B128  42, 10, 42, 8
    R4_GLOBAL_LOAD_B128  46, 10, 42, 24
    R4_GLOBAL_LOAD_B32   41, 10, 42, 40
    R4_GLOBAL_LOAD_B128  50, 10, 42, 48
    R4_GLOBAL_LOAD_B128  54, 10, 42, 64
    R4_S_WAIT_LOADCNT    0

    R4_V_DOT4_I32_I8     58, R_VSRC(24), R_VSRC(42), R_IMM(0)
    R4_V_DOT4_I32_I8     59, R_VSRC(25), R_VSRC(43), R_IMM(0)
    R4_V_DOT4_I32_I8     58, R_VSRC(26), R_VSRC(44), R_VSRC(58)
    R4_V_DOT4_I32_I8     59, R_VSRC(27), R_VSRC(45), R_VSRC(59)
    R4_V_ADD_NC_U32_E32  58, R_VSRC(58), 59
    R4_V_CVT_F32_I32_E32 58, R_VSRC(58)
    R4_V_MUL_F32_E32     59, R_VSRC(40), 20
    R4_V_FMAC_F32_E32    %2, R_VSRC(59), 58

    R4_V_DOT4_I32_I8     58, R_VSRC(28), R_VSRC(46), R_IMM(0)
    R4_V_DOT4_I32_I8     59, R_VSRC(29), R_VSRC(47), R_IMM(0)
    R4_V_DOT4_I32_I8     58, R_VSRC(30), R_VSRC(48), R_VSRC(58)
    R4_V_DOT4_I32_I8     59, R_VSRC(31), R_VSRC(49), R_VSRC(59)
    R4_V_ADD_NC_U32_E32  58, R_VSRC(58), 59
    R4_V_CVT_F32_I32_E32 58, R_VSRC(58)
    R4_V_MUL_F32_E32     59, R_VSRC(40), 21
    R4_V_FMAC_F32_E32    %2, R_VSRC(59), 58

    R4_V_DOT4_I32_I8     58, R_VSRC(32), R_VSRC(50), R_IMM(0)
    R4_V_DOT4_I32_I8     59, R_VSRC(33), R_VSRC(51), R_IMM(0)
    R4_V_DOT4_I32_I8     58, R_VSRC(34), R_VSRC(52), R_VSRC(58)
    R4_V_DOT4_I32_I8     59, R_VSRC(35), R_VSRC(53), R_VSRC(59)
    R4_V_ADD_NC_U32_E32  58, R_VSRC(58), 59
    R4_V_CVT_F32_I32_E32 58, R_VSRC(58)
    R4_V_MUL_F32_E32     59, R_VSRC(41), 22
    R4_V_FMAC_F32_E32    %2, R_VSRC(59), 58

    R4_V_DOT4_I32_I8     58, R_VSRC(36), R_VSRC(54), R_IMM(0)
    R4_V_DOT4_I32_I8     59, R_VSRC(37), R_VSRC(55), R_IMM(0)
    R4_V_DOT4_I32_I8     58, R_VSRC(38), R_VSRC(56), R_VSRC(58)
    R4_V_DOT4_I32_I8     59, R_VSRC(39), R_VSRC(57), R_VSRC(59)
    R4_V_ADD_NC_U32_E32  58, R_VSRC(58), 59
    R4_V_CVT_F32_I32_E32 58, R_VSRC(58)
    R4_V_MUL_F32_E32     59, R_VSRC(41), 23
    R4_V_FMAC_F32_E32    %2, R_VSRC(59), 58

    R4_COLL_S_BITSET0_B32 39, R_IMM(%1)
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC1    %3
%%skip_t:
%endmacro

%macro NVFP4_DOT_ACTIVE_ALL 0
    R4_S_MOV_B32         39, 27
%assign _t 0
%rep 8
    NVFP4_DOT_TOK        _t, (12 + _t), %%toks_done
%assign _t (_t + 1)
%endrep
%%toks_done:
%endmacro

%macro STORE_TOK 2                  ; tok_idx, acc_v
    R4_COLL_S_BITCMP1_B32 27, R_IMM(%1)
    R4_S_CBRANCH_SCC0    %%skip_s

    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E

%if (%1) == 0
    R4_S_AND_B32         40, 28, R_IMM(7)
%else
    R4_S_LSHR_B32        40, 28, R_IMM((%1) * 4)
    R4_S_AND_B32         40, 40, R_IMM(7)
    R4_S_ADD_CO_U32      40, 40, R_IMM((%1) * 8)
%endif
    R4_S_LSHL_B32        41, 40, R_IMM(2)
    R4_S_ADD_CO_U32      42, 18, 41
    R4_S_ADD_CO_CI_U32   43, 19, R_IMM(0)
    R4_S_LOAD_B32        44, 42, 0                  ; topk_w[ts]

    R4_S_MOV_B32_LIT     41, 9216                   ; 2304 * 4
    R4_S_MUL_I32         40, 40, 41
    R4_S_ADD_CO_U32      42, 4, 40
    R4_S_ADD_CO_CI_U32   43, 5, R_IMM(0)
    R4_S_WAIT_KMCNT      0

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_V_MUL_F32_E32     %2, 29, %2                 ; * exp_scale
    R4_V_MUL_F32_E32     %2, 44, %2                 ; * topk_w
    R4_GLOBAL_STORE_B32  60, %2, 42, 0
    R4_S_MOV_B32         S_EXEC_LO, 45
%%skip_s:
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = u * 72 + rblk
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=part, s[6:7]=W, s[8:9]=scale, s[10:11]=mid
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=ids, s[14:15]=mask, s[16:17]=slots, s[18:19]=w
    R4_S_LOAD_B128       20, 0, 64                  ; s[20:21]=lut, s22=max_u, s23=pad
    R4_S_WAIT_KMCNT      0

    ; Exact divmod by 72: s24 = u, s25 = rblk (0..71)
    R4_COLL_S_MUL_HI_U32_LIT 24, 2, 0xE38E38E4
    R4_S_LSHR_B32        24, 24, R_IMM(6)
    R4_S_MOV_B32_LIT     25, 72
    R4_S_MUL_I32         25, 24, 25
    R4_S_SUB_CO_U32      25, 2, 25

    R4_S_CMP_LT_U32      24, 22
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        26, 24, R_IMM(2)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 26
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 26
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        26, 12, 0                  ; s26 = exp_id
    R4_S_LOAD_B32        27, 14, 0                  ; s27 = uniq_mask
    R4_S_LOAD_B32        28, 16, 0                  ; s28 = uniq_slots
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      26, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; Cooperative UE4M3 LUT load into LDS[0..1023] (threads 0..63)
    R4_V_CMP_GT_U32_E32  R_IMM(64), 0
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lut
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_GLOBAL_LOAD_B128  4, 1, 20, 0
    R4_S_WAIT_LOADCNT    0
    R4_COLL_DS_STORE_B128 1, 4, 0
    R4_S_WAIT_DSCNT      0
.skip_lut:
    R4_S_MOV_B32         S_EXEC_LO, 40
    R4_S_BARRIER

    ; Load exp_scale -> s29 (1.0f if scale_f32 == 0)
    R4_S_MOV_B32         29, R_F1
    R4_S_OR_B32          40, 8, 9
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .scale_ok
    R4_S_LSHL_B32        40, 26, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 40
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LOAD_B32        29, 8, 0
    R4_S_WAIT_KMCNT      0
.scale_ok:

    ; Wave and lane geometry: 4 waves x 8 rows (4 lanes per row)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 30, 1                    ; s30 = wave_id (0..3)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 58, R_IMM(2), 1            ; r_in_w (0..7)
    R4_V_AND_B32_E32     11, R_IMM(3), 1            ; v11 = k_lane (0..3)

    ; row_base = rblk * 32 + wave_id * 8 -> s31
    R4_S_LSHL_B32        31, 25, R_IMM(5)
    R4_S_LSHL_B32        40, 30, R_IMM(3)
    R4_S_ADD_CO_U32      31, 31, 40

    ; W_nvfp4 += exp_id * 1492992 + row_base * 648
    R4_S_MOV_B32_LIT     40, 1492992
    R4_S_MUL_I32         42, 26, 40
    R4_S_MUL_HI_U32      43, 26, 40
    R4_S_ADD_CO_U32      6, 6, 42
    R4_S_ADD_CO_CI_U32   7, 7, 43

    R4_S_MOV_B32_LIT     40, 648
    R4_S_MUL_I32         42, 31, 40
    R4_S_ADD_CO_U32      6, 6, 42
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Offset part_f32 base by row_base * 4; v60 = r_in_w * 4
    R4_S_LSHL_B32        40, 31, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 40
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 60, R_IMM(2), 58

    ; Preload NVFP4 unpack LUT constants into v2..v7
    R4_V_MOV_B32_LIT     2, 0x03020100
    R4_V_MOV_B32_LIT     3, 0x0C080604
    R4_V_MOV_B32_LIT     4, 0xFDFEFF00
    R4_V_MOV_B32_LIT     5, 0xF4F8FAFC
    R4_V_MOV_B32_LIT     6, 0x07070707
    R4_V_MOV_B32_LIT     7, 0x80808080

    ; v9 = r_in_w * 648 + k_lane * 36; v10 = k_lane * 80
    R4_S_MOV_B32_LIT     40, 648
    R4_V_MUL_LO_U32      9, R_VSRC(58), 40
    R4_V_MUL_LO_U32      59, R_VSRC(11), R_IMM(36)
    R4_V_ADD_NC_U32_E32  9, R_VSRC(9), 59

    R4_S_MOV_B32_LIT     40, 80
    R4_V_MUL_LO_U32      10, R_VSRC(11), 40

    R4_S_MOV_B32_LIT     36, 144                    ; 4 * 36 B W step
    R4_S_MOV_B32_LIT     37, 320                    ; 4 * 80 B X step

    ; Fast path when uniq_mask has a single active token: (mask & (mask - 1)) == 0
    R4_S_SUB_CO_U32      40, 27, R_IMM(1)
    R4_S_AND_B32         40, 27, 40
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    .multi_tok

    ; =========================================================================
    ; Single-token double-buffered W/X path with 4-way zero-stall unpack
    ; =========================================================================
    R4_COLL_S_CTZ_I32_B32 39, 27                    ; s39 = active token t (0..7)
    R4_S_LSHL_B32        40, 39, R_IMM(2)           ; t * 4
    R4_S_LSHR_B32        40, 28, 40
    R4_S_AND_B32         40, 40, R_IMM(7)           ; slot
    R4_S_LSHL_B32        41, 39, R_IMM(3)           ; t * 8
    R4_S_OR_B32          40, 40, 41                 ; s40 = ts

    ; Pre-issue topk_w[ts] load (overlaps with entire K-loop)
    R4_S_LSHL_B32        41, 40, R_IMM(2)
    R4_S_ADD_CO_U32      42, 18, 41
    R4_S_ADD_CO_CI_U32   43, 19, R_IMM(0)
    R4_S_LOAD_B32        44, 42, 0                  ; s44 = topk_w[ts]

    ; Advance part_f32 (s[4:5]) by ts * 9216 and mid_q8 (s[10:11]) by ts * 1440
    R4_S_MOV_B32_LIT     41, 9216
    R4_S_MUL_I32         42, 40, 41
    R4_S_ADD_CO_U32      4, 4, 42
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MOV_B32_LIT     41, 1440
    R4_S_MUL_I32         42, 40, 41
    R4_S_ADD_CO_U32      10, 10, 42
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_MOV_B32_E32     12, R_IMM(0)               ; acc

    ; Prologue: issue W[0] (Bank A), X[0], and W[1] (Bank B)
    S1_LOAD_W            13, 14, 18
    S1_LOAD_X
    R4_V_ADD_NC_U32_E32  9, 36, 9
    R4_V_ADD_NC_U32_E32  10, 37, 10
    S1_LOAD_W            22, 24, 28
    R4_V_ADD_NC_U32_E32  9, 36, 9

    R4_V_CMP_GT_U32_E32  R_IMM(2), 11
    R4_S_MOV_B32         38, S_VCC_LO               ; s38 = tail mask (k_lane < 2)
    R4_S_MOV_B32         35, R_IMM(0)
.s1_pair_loop:
    ; Even step k (0 or 2): Bank A x X[k]; in flight: W[k], X_lo[k], X_hi[k], W[k+1]
    R4_S_WAIT_LOADCNT    6                          ; W[k] + X_lo[k] ready
    S1_COMPUTE_LO        12, 13, 14
    S1_LOAD_X_LO                                    ; prefetch X_lo[k+1]
    R4_S_WAIT_LOADCNT    6                          ; X_hi[k] ready; W[k+1] + X_lo[k+1] in flight
    S1_COMPUTE_HI        12, 18
    S1_LOAD_X_HI                                    ; prefetch X_hi[k+1]
    R4_V_ADD_NC_U32_E32  10, 37, 10
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s1_pref_tail_w
    S1_LOAD_W            13, 14, 18                 ; prefetch W[2] -> Bank A
    R4_V_ADD_NC_U32_E32  9, 36, 9
    R4_S_BRANCH          .s1_odd_step
.s1_pref_tail_w:
    ; k == 2: prefetch tail W[4] (k_lane < 2) -> Bank A
    R4_S_AND_SAVEEXEC_B32 45, 38
    S1_LOAD_W            13, 14, 18
    R4_S_MOV_B32         S_EXEC_LO, 45

.s1_odd_step:
    ; Odd step k+1 (1 or 3): Bank B x X[k+1]; in flight: W[k+1], X_lo[k+1], X_hi[k+1], W[k+2]
    R4_S_WAIT_LOADCNT    6                          ; W[k+1] + X_lo[k+1] ready
    S1_COMPUTE_LO        12, 22, 24
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s1_pref_tail_xlo
    S1_LOAD_X_LO                                    ; prefetch X_lo[2]
    R4_S_BRANCH          .s1_odd_hi
.s1_pref_tail_xlo:
    R4_S_AND_SAVEEXEC_B32 45, 38
    S1_LOAD_X_LO                                    ; prefetch tail X_lo[4]
    R4_S_MOV_B32         S_EXEC_LO, 45
.s1_odd_hi:
    R4_S_WAIT_LOADCNT    6                          ; X_hi[k+1] ready; W[k+2] + X_lo[k+2] in flight
    S1_COMPUTE_HI        12, 28
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s1_do_tail
    S1_LOAD_X_HI                                    ; prefetch X_hi[2]
    R4_V_ADD_NC_U32_E32  10, 37, 10
    S1_LOAD_W            22, 24, 28                 ; prefetch W[3] -> Bank B
    R4_V_ADD_NC_U32_E32  9, 36, 9
    R4_S_MOV_B32         35, R_IMM(1)
    R4_S_BRANCH          .s1_pair_loop

.s1_do_tail:
    ; Tail step k = 4 (blocks 16..17, k_lane < 2); W[4] + X_lo[4] already in flight
    R4_S_AND_SAVEEXEC_B32 45, 38
    S1_LOAD_X_HI                                    ; prefetch tail X_hi[4]
    R4_S_WAIT_LOADCNT    3                          ; W[4] + X_lo[4] ready; X_hi[4] in flight
    S1_COMPUTE_LO        12, 13, 14
    R4_S_WAIT_LOADCNT    0                          ; X_hi[4] ready
    S1_COMPUTE_HI        12, 18
    R4_S_MOV_B32         S_EXEC_LO, 45

    ; 4-lane DPP reduction + store
    R4_V_ADD_F32_DPP     12, 12, 12, 0x00B1
    R4_V_ADD_F32_DPP     12, 12, 12, 0x004E
    R4_S_WAIT_KMCNT      0

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_V_MUL_F32_E32     12, 29, 12                 ; * exp_scale
    R4_V_MUL_F32_E32     12, 44, 12                 ; * topk_w
    R4_GLOBAL_STORE_B32  60, 12, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 45
    R4_S_BRANCH          .done

    ; =========================================================================
    ; Multi-token path (popcount(uniq_mask) >= 2): reuse unpacked W across toks
    ; =========================================================================
.multi_tok:
%assign _r 12
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; 4 full steps covering blocks 0..15
    R4_S_MOV_B32         35, R_IMM(0)
.k_loop:
    NVFP4_LOAD_UNPACK_BLK64
    NVFP4_DOT_ACTIVE_ALL
    R4_V_ADD_NC_U32_E32  9, 36, 9
    R4_V_ADD_NC_U32_E32  10, 37, 10
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_LT_U32      35, R_IMM(4)
    R4_S_CBRANCH_SCC1    .k_loop

    ; Tail step covering blocks 16..17 (k_lane < 2)
    R4_V_CMP_GT_U32_E32  R_IMM(2), 11
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    NVFP4_LOAD_UNPACK_BLK64
    NVFP4_DOT_ACTIVE_ALL
    R4_S_MOV_B32         S_EXEC_LO, 38

%assign _t 0
%rep 8
    STORE_TOK            _t, (12 + _t)
%assign _t (_t + 1)
%endrep

.done:
    R4_S_ENDPGM
