; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_moe_gu_nvfp4_b8_sr.asm
; RDNA4 (gfx1201) Deduplicated B=1..8 MoE Gate+Up NVFP4 x Q8_1 + SITU -> Q8_1.
;
; 8 Wave32s/WG (block_x=256), 4 rows per wave (8 lanes per row) = 32 output
; pairs per WG. Single-token unique experts (popcount(uniq_mask) == 1) use a
; fused Gate+Up double-buffered pipeline that reads x_q8 once and overlaps
; W_gate/W_up fetches; multi-token experts reuse unpacked W across active tokens.
; LDS[0..1023] = UE4M3 LUT, LDS[1024..2047] = gate/SITU scratch [8][32].
;
; Kernarg (72B):
;   +0x00 u64 mid_q8     (Q8_1[B, 8, 36], slot_stride=1440 B)
;   +0x08 u64 W_nvfp4    (NVFP4[128, 2304, 2304], row=1296 B, exp=2985984 B)
;   +0x10 u64 scale_f32  (F32[128], or 0 for 1.0f)
;   +0x18 u64 x_q8       (Q8_1[B, 72], tok_stride=2880 B)
;   +0x20 u64 uniq_ids   (U32[64])
;   +0x28 u64 uniq_mask  (U32[64])
;   +0x30 u64 uniq_slots (U32[64])
;   +0x38 u64 ue4m3_lut  (F32[256])
;   +0x40 u32 max_u      (min(64, B * 8))
;   +0x44 u32 pad
; Launch: block_x = 256, grid_x = max_u * 36 * 256, lds_bytes = 2048
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 72, 2048, 64, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_BFI_B32 4               ; vdst, mask, true_v, false_v (VOP3 op=0x212)
    dd (0xD6120000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; Unpack 16 NVFP4 weights -> signed i8x4 (see k_moe_dn_nvfp4_b8_sr.asm).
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

; 2-way interleaved unpack for single-token path (free temps: v0,8,15,25,57,58,59,60,61,63)
%macro S1_UNPACK_PAIR_LO 2          ; w0, w1 -> dst0=57, dst1=8
    R4_V_AND_B32_E32     59, R_VSRC(6), %1
    R4_V_AND_B32_E32     0,  R_VSRC(6), %2
    R4_V_LSHLREV_B32_E32 60, R_IMM(4), %1
    R4_V_LSHLREV_B32_E32 15, R_IMM(4), %2
    R4_V_AND_B32_E32     60, R_VSRC(7), 60
    R4_V_AND_B32_E32     15, R_VSRC(7), 15
    R4_V_PERM_B32        60, R_NEG(1), R_IMM(0), R_VSRC(60)
    R4_V_PERM_B32        15, R_NEG(1), R_IMM(0), R_VSRC(15)
    R4_V_PERM_B32        57, R_VSRC(3), R_VSRC(2), R_VSRC(59)
    R4_V_PERM_B32        8,  R_VSRC(3), R_VSRC(2), R_VSRC(0)
    R4_V_PERM_B32        61, R_VSRC(5), R_VSRC(4), R_VSRC(59)
    R4_V_PERM_B32        25, R_VSRC(5), R_VSRC(4), R_VSRC(0)
    R4_V_BFI_B32         57, R_VSRC(60), R_VSRC(61), R_VSRC(57)
    R4_V_BFI_B32         8,  R_VSRC(15), R_VSRC(25), R_VSRC(8)
%endmacro

%macro S1_UNPACK_PAIR_HI 2          ; w0, w1 -> dst0=57, dst1=8
    R4_V_LSHRREV_B32_E32 59, R_IMM(4), %1
    R4_V_LSHRREV_B32_E32 0,  R_IMM(4), %2
    R4_V_AND_B32_E32     59, R_VSRC(6), 59
    R4_V_AND_B32_E32     0,  R_VSRC(6), 0
    R4_V_AND_B32_E32     60, R_VSRC(7), %1
    R4_V_AND_B32_E32     15, R_VSRC(7), %2
    R4_V_PERM_B32        60, R_NEG(1), R_IMM(0), R_VSRC(60)
    R4_V_PERM_B32        15, R_NEG(1), R_IMM(0), R_VSRC(15)
    R4_V_PERM_B32        57, R_VSRC(3), R_VSRC(2), R_VSRC(59)
    R4_V_PERM_B32        8,  R_VSRC(3), R_VSRC(2), R_VSRC(0)
    R4_V_PERM_B32        61, R_VSRC(5), R_VSRC(4), R_VSRC(59)
    R4_V_PERM_B32        25, R_VSRC(5), R_VSRC(4), R_VSRC(0)
    R4_V_BFI_B32         57, R_VSRC(60), R_VSRC(61), R_VSRC(57)
    R4_V_BFI_B32         8,  R_VSRC(15), R_VSRC(25), R_VSRC(8)
%endmacro

; Single-token fast path helpers: 3-load W fetch, 6-load X fetch, fused unpack+dot4.
%macro S1_LOAD_W 4                  ; sc_v, lo_v, hi_v, s_base
    R4_GLOBAL_LOAD_B32   %1, 9, %4, 0
    R4_GLOBAL_LOAD_B128  %2, 9, %4, 4
    R4_GLOBAL_LOAD_B128  %3, 9, %4, 20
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

%macro S1_DOT16 7                   ; acc_v, w0_v, w1_v, qx_base, dx_v, sw_v, wait_ds
    S1_UNPACK_PAIR_LO    %2, %3
    R4_V_DOT4_I32_I8     56, R_VSRC(57), R_VSRC(%4 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     63, R_VSRC(8),  R_VSRC(%4 + 1), R_IMM(0)
    S1_UNPACK_PAIR_HI    %2, %3
    R4_V_DOT4_I32_I8     56, R_VSRC(57), R_VSRC(%4 + 2), R_VSRC(56)
    R4_V_DOT4_I32_I8     63, R_VSRC(8),  R_VSRC(%4 + 3), R_VSRC(63)
    R4_V_ADD_NC_U32_E32  56, R_VSRC(56), 63
    R4_V_CVT_F32_I32_E32 56, R_VSRC(56)
%if %7 == 1
    R4_S_WAIT_DSCNT      0
%endif
    R4_V_MUL_F32_E32     58, R_VSRC(%5), %6
    R4_V_FMAC_F32_E32    %1, R_VSRC(58), 56
%endmacro

; Compute W_gate[k]: W_gate[k] + X_lo[k] already ready (wait_loadcnt 6);
; X_hi[k] (3) + W_up[k] (3) stay in flight during sub-blocks 0..1.
%macro S1_COMPUTE_GATE 4            ; acc_v, sc_v, lo_v, hi_v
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

    S1_DOT16             %1, (%3 + 0), (%3 + 1), 36, 34, 52, 1
    S1_DOT16             %1, (%3 + 2), (%3 + 3), 40, 34, 53, 0
    R4_S_WAIT_LOADCNT    3                          ; X_hi ready; W_up (3) still in flight
    S1_DOT16             %1, (%4 + 0), (%4 + 1), 44, 35, 54, 0
    S1_DOT16             %1, (%4 + 2), (%4 + 3), 48, 35, 55, 0
%endmacro

; Compute W_up[k] sub-blocks 0..1 (leaves X_lo dead so X_lo[k+1] can prefetch)
%macro S1_COMPUTE_UP_LO 4           ; acc_v, sc_v, lo_v, hi_v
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

    S1_DOT16             %1, (%3 + 0), (%3 + 1), 36, 34, 52, 1
    S1_DOT16             %1, (%3 + 2), (%3 + 3), 40, 34, 53, 0
%endmacro

%macro S1_COMPUTE_UP_HI 2           ; acc_v, hi_v
    S1_DOT16             %1, (%2 + 0), (%2 + 1), 44, 35, 54, 0
    S1_DOT16             %1, (%2 + 2), (%2 + 3), 48, 35, 55, 0
%endmacro

; Load 64-weight NVFP4 block at (s[36:37] + v9) into scales v20..v23 and i8x4 v24..v39.
%macro NVFP4_LOAD_UNPACK_BLK64 0
    R4_GLOBAL_LOAD_B32   40, 9, 36, 0
    R4_GLOBAL_LOAD_B128  42, 9, 36, 4
    R4_GLOBAL_LOAD_B128  46, 9, 36, 20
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
    R4_GLOBAL_LOAD_B32   40, 10, 10, 0
    R4_GLOBAL_LOAD_B128  42, 10, 10, 8
    R4_GLOBAL_LOAD_B128  46, 10, 10, 24
    R4_GLOBAL_LOAD_B32   41, 10, 10, 40
    R4_GLOBAL_LOAD_B128  50, 10, 10, 48
    R4_GLOBAL_LOAD_B128  54, 10, 10, 64
%else
    R4_S_MOV_B32_LIT     44, ((%1) * 2880)
    R4_S_ADD_CO_U32      42, 10, 44
    R4_S_ADD_CO_CI_U32   43, 11, R_IMM(0)
    R4_GLOBAL_LOAD_B32   40, 10, 42, 0
    R4_GLOBAL_LOAD_B128  42, 10, 42, 8
    R4_GLOBAL_LOAD_B128  46, 10, 42, 24
    R4_GLOBAL_LOAD_B32   41, 10, 42, 40
    R4_GLOBAL_LOAD_B128  50, 10, 42, 48
    R4_GLOBAL_LOAD_B128  54, 10, 42, 64
%endif
    R4_S_WAIT_LOADCNT    0

    R4_V_DOT4_I32_I8     58, R_VSRC(24), R_VSRC(42), R_IMM(0)
    R4_V_DOT4_I32_I8     58, R_VSRC(25), R_VSRC(43), R_VSRC(58)
    R4_V_DOT4_I32_I8     58, R_VSRC(26), R_VSRC(44), R_VSRC(58)
    R4_V_DOT4_I32_I8     58, R_VSRC(27), R_VSRC(45), R_VSRC(58)
    R4_V_CVT_F32_I32_E32 58, R_VSRC(58)
    R4_V_MUL_F32_E32     59, R_VSRC(40), 20
    R4_V_FMAC_F32_E32    %2, R_VSRC(59), 58

    R4_V_DOT4_I32_I8     58, R_VSRC(28), R_VSRC(46), R_IMM(0)
    R4_V_DOT4_I32_I8     58, R_VSRC(29), R_VSRC(47), R_VSRC(58)
    R4_V_DOT4_I32_I8     58, R_VSRC(30), R_VSRC(48), R_VSRC(58)
    R4_V_DOT4_I32_I8     58, R_VSRC(31), R_VSRC(49), R_VSRC(58)
    R4_V_CVT_F32_I32_E32 58, R_VSRC(58)
    R4_V_MUL_F32_E32     59, R_VSRC(40), 21
    R4_V_FMAC_F32_E32    %2, R_VSRC(59), 58

    R4_V_DOT4_I32_I8     58, R_VSRC(32), R_VSRC(50), R_IMM(0)
    R4_V_DOT4_I32_I8     58, R_VSRC(33), R_VSRC(51), R_VSRC(58)
    R4_V_DOT4_I32_I8     58, R_VSRC(34), R_VSRC(52), R_VSRC(58)
    R4_V_DOT4_I32_I8     58, R_VSRC(35), R_VSRC(53), R_VSRC(58)
    R4_V_CVT_F32_I32_E32 58, R_VSRC(58)
    R4_V_MUL_F32_E32     59, R_VSRC(41), 22
    R4_V_FMAC_F32_E32    %2, R_VSRC(59), 58

    R4_V_DOT4_I32_I8     58, R_VSRC(36), R_VSRC(54), R_IMM(0)
    R4_V_DOT4_I32_I8     58, R_VSRC(37), R_VSRC(55), R_VSRC(58)
    R4_V_DOT4_I32_I8     58, R_VSRC(38), R_VSRC(56), R_VSRC(58)
    R4_V_DOT4_I32_I8     58, R_VSRC(39), R_VSRC(57), R_VSRC(58)
    R4_V_CVT_F32_I32_E32 58, R_VSRC(58)
    R4_V_MUL_F32_E32     59, R_VSRC(41), 23
    R4_V_FMAC_F32_E32    %2, R_VSRC(59), 58

    R4_COLL_S_BITSET0_B32 39, R_IMM(%1)
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC1    %3
%%skip_t:
%endmacro

%macro NVFP4_DOT_ACTIVE_ALL 0
    R4_S_MOV_B32         39, 25
%assign _t 0
%rep 8
    NVFP4_DOT_TOK        _t, (12 + _t), %%toks_done
%assign _t (_t + 1)
%endrep
%%toks_done:
%endmacro

%macro STABLE_TANH 4                ; dst_v, x_v, v_t0, v_t1 (s46=0x7FFFFFFF, s47=0x80000000)
    R4_V_AND_B32_E32     %3, 46, %2
    R4_V_AND_B32_E32     %4, 47, %2
    R4_V_MUL_F32_LIT     %3, 0xC038AA3B, %3
    R4_V_EXP_F32_E32     %3, R_VSRC(%3)
    R4_V_SUB_F32_E32     %1, R_F1, %3
    R4_V_ADD_F32_E32     %3, R_F1, %3
    R4_V_RCP_F32_E32     %3, R_VSRC(%3)
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), %3
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %4
%endmacro

%macro REDUCE_PASS_TOK 2            ; tok_idx, acc_v
    R4_COLL_S_BITCMP1_B32 25, R_IMM(%1)
    R4_S_CBRANCH_SCC0    %%skip_r

    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0164

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%up_situ
    R4_DS_STORE_B32      62, %2, ((%1) * 128)
    R4_S_BRANCH          %%restore_exec

%%up_situ:
    R4_DS_LOAD_B32       40, 62, ((%1) * 128)
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     40, 27, 40                 ; g * exp_scale
    R4_V_MUL_F32_E32     41, 27, %2                 ; u * exp_scale

    R4_V_MUL_F32_LIT     42, 0x3E800000, 40
    STABLE_TANH          43, 42, 44, 45
    R4_V_MUL_F32_E32     43, R_F4, 43

    R4_V_MUL_F32_LIT     44, 0xBFB8AA3B, 40
    R4_V_EXP_F32_E32     44, R_VSRC(44)
    R4_V_ADD_F32_E32     44, R_F1, 44
    R4_V_RCP_F32_E32     44, R_VSRC(44)
    R4_V_MUL_F32_E32     43, R_VSRC(43), 44

    R4_V_MUL_F32_LIT     42, 0x3D23D70A, 41
    STABLE_TANH          44, 42, 45, 46
    R4_V_MUL_F32_LIT     44, 0x41C80000, 44
    R4_V_MUL_F32_E32     43, R_VSRC(43), 44
    R4_DS_STORE_B32      62, 43, ((%1) * 128)

%%restore_exec:
    R4_S_MOV_B32         S_EXEC_LO, 40
%%skip_r:
%endmacro

%macro WAVE32_QUANT_Q8_1 5          ; val_v, gid_v, out_sbase, v_tmp_base(12), s_tmp_base(6, even)
    %assign _val  (%1)
    %assign _gid  (%2)
    %assign _sbas (%3)
    %assign _vt   (%4)
    %assign _st   (%5)

    R4_V_MOV_B32_E32     (_vt+0), R_VSRC(1)
    R4_V_LSHRREV_B32_E32 (_vt+1), R_IMM(5), _gid
    R4_V_READFIRSTLANE_B32 (_st+2), (_vt+1)
    R4_S_MUL_I32         (_st+2), (_st+2), R_IMM(40)
    R4_S_ADD_CO_U32      (_st+0), (_sbas+0), (_st+2)
    R4_S_ADD_CO_CI_U32   (_st+1), (_sbas+1), R_IMM(0)

    R4_S_MOV_B32_LIT     (_st+2), 0x7FFFFFFF
    R4_V_AND_B32_E32     (_vt+1), (_st+2), _val
    R4_COLL_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x00B1
    R4_COLL_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x004E
    R4_COLL_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x0164
    R4_COLL_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x0168
    R4_V_XOR_B32_E32     (_vt+2), R_IMM(16), (_vt+0)
    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(2), (_vt+2)
    R4_DS_BPERMUTE_B32   (_vt+3), (_vt+2), (_vt+1)
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 (_vt+1), R_VSRC(_vt+1), (_vt+3)

    R4_V_MUL_F32_LIT     (_vt+4), 0x3C010204, (_vt+1)
    R4_V_RCP_F32_E32     (_vt+2), R_VSRC(_vt+1)
    R4_V_MUL_F32_LIT     (_vt+2), 0x42FE0000, (_vt+2)
    R4_V_CMP_LT_F32_E32  R_IMM(0), (_vt+1)
    R4_V_CNDMASK_B32_E32 (_vt+2), R_IMM(0), (_vt+2)

    R4_V_MUL_F32_E32     (_vt+3), R_VSRC(_val), (_vt+2)
    R4_V_RNDNE_F32_E32   (_vt+3), R_VSRC(_vt+3)
    R4_V_CMP_EQ_F32_E32  R_VSRC(_vt+3), (_vt+3)
    R4_V_CNDMASK_B32_E32 (_vt+3), R_IMM(0), (_vt+3)
    R4_S_MOV_B32_LIT     (_st+2), 0x42FE0000
    R4_S_MOV_B32_LIT     (_st+3), 0xC2FE0000
    R4_V_MIN_NUM_F32_E32 (_vt+3), (_st+2), (_vt+3)
    R4_V_MAX_NUM_F32_E32 (_vt+3), (_st+3), (_vt+3)
    R4_V_CVT_I32_F32_E32 (_vt+5), R_VSRC(_vt+3)

    R4_V_MOV_B32_E32     (_vt+6), R_VSRC(_vt+3)
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x00B1
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x004E
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x0164
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x0168
    R4_V_XOR_B32_E32     (_vt+2), R_IMM(16), (_vt+0)
    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(2), (_vt+2)
    R4_DS_BPERMUTE_B32   (_vt+7), (_vt+2), (_vt+6)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     (_vt+6), R_VSRC(_vt+6), (_vt+7)
    R4_V_MUL_F32_E32     (_vt+6), R_VSRC(_vt+4), (_vt+6)

    R4_S_MOV_B32_LIT     (_st+2), 0xFF
    R4_V_AND_B32_E32     (_vt+5), (_st+2), (_vt+5)
    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(4), (_vt+0)
    R4_V_ADD_NC_U32_E32  (_vt+3), R_IMM(4), (_vt+2)
    R4_V_ADD_NC_U32_E32  (_vt+7), R_IMM(8), (_vt+2)
    R4_V_ADD_NC_U32_E32  (_vt+1), R_IMM(12), (_vt+2)
    R4_DS_BPERMUTE_B32   (_vt+8), (_vt+2), (_vt+5)
    R4_DS_BPERMUTE_B32   (_vt+9), (_vt+3), (_vt+5)
    R4_DS_BPERMUTE_B32   (_vt+10), (_vt+7), (_vt+5)
    R4_DS_BPERMUTE_B32   (_vt+11), (_vt+1), (_vt+5)
    R4_S_WAIT_DSCNT      0

    R4_V_LSHLREV_B32_E32 (_vt+9), R_IMM(8), (_vt+9)
    R4_V_OR_B32_E32      (_vt+8), R_VSRC(_vt+8), (_vt+9)
    R4_V_LSHLREV_B32_E32 (_vt+10), R_IMM(16), (_vt+10)
    R4_V_OR_B32_E32      (_vt+8), R_VSRC(_vt+8), (_vt+10)
    R4_V_LSHLREV_B32_E32 (_vt+11), R_IMM(24), (_vt+11)
    R4_V_OR_B32_E32      (_vt+8), R_VSRC(_vt+8), (_vt+11)

    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(2), (_vt+0)
    R4_V_CMP_GT_U32_E32  R_IMM(8), (_vt+0)
    R4_S_AND_SAVEEXEC_B32 (_st+4), S_VCC_LO
    R4_GLOBAL_STORE_B32  (_vt+2), (_vt+8), (_st+0), 8

    R4_V_CMP_EQ_U32_E32  R_IMM(0), (_vt+0)
    R4_S_AND_SAVEEXEC_B32 (_st+5), S_VCC_LO
    R4_GLOBAL_STORE_B32  (_vt+2), (_vt+4), (_st+0), 0
    R4_GLOBAL_STORE_B32  (_vt+2), (_vt+6), (_st+0), 4
    R4_S_MOV_B32         S_EXEC_LO, (_st+4)
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = u * 36 + out_blk
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=mid, s[6:7]=W, s[8:9]=scale, s[10:11]=x
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=ids, s[14:15]=mask, s[16:17]=slots, s[18:19]=lut
    R4_S_LOAD_B32        20, 0, 64                  ; s20 = max_u
    R4_S_WAIT_KMCNT      0

    ; Exact divmod by 36: s22 = u, s23 = out_blk (0..35)
    R4_COLL_S_MUL_HI_U32_LIT 22, 2, 0xE38E38E4
    R4_S_LSHR_B32        22, 22, R_IMM(5)
    R4_S_MUL_I32         23, 22, R_IMM(36)
    R4_S_SUB_CO_U32      23, 2, 23

    R4_S_CMP_LT_U32      22, 20
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        24, 22, R_IMM(2)
    R4_S_ADD_CO_U32      12, 12, 24
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 24
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 24
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        24, 12, 0                  ; s24 = exp_id
    R4_S_LOAD_B32        25, 14, 0                  ; s25 = uniq_mask
    R4_S_LOAD_B32        26, 16, 0                  ; s26 = uniq_slots
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      24, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; Cooperative UE4M3 LUT load into LDS[0..1023] (threads 0..63)
    R4_V_CMP_GT_U32_E32  R_IMM(64), 0
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lut
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_GLOBAL_LOAD_B128  4, 1, 18, 0
    R4_S_WAIT_LOADCNT    0
    R4_COLL_DS_STORE_B128 1, 4, 0
    R4_S_WAIT_DSCNT      0
.skip_lut:
    R4_S_MOV_B32         S_EXEC_LO, 40
    R4_S_BARRIER

    ; Load exp_scale -> s27 (1.0f if scale_f32 == 0)
    R4_S_MOV_B32         27, R_F1
    R4_S_OR_B32          40, 8, 9
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .scale_ok
    R4_S_LSHL_B32        40, 24, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 40
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LOAD_B32        27, 8, 0
    R4_S_WAIT_KMCNT      0
.scale_ok:

    ; Wave and lane geometry
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 28, 1                    ; s28 = wave_id (0..7)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 58, R_IMM(3), 1            ; r_in_w (0..3)
    R4_V_AND_B32_E32     11, R_IMM(7), 1            ; v11 = k_lane (0..7)

    ; W_gate_base = W_nvfp4 + exp_id * 2985984 + (out_blk*32 + wave_id*4) * 1296
    R4_S_MOV_B32_LIT     40, 2985984
    R4_S_MUL_I32         42, 24, 40
    R4_S_MUL_HI_U32      43, 24, 40
    R4_S_ADD_CO_U32      30, 6, 42
    R4_S_ADD_CO_CI_U32   31, 7, 43

    R4_S_LSHL_B32        40, 23, R_IMM(5)           ; out_blk * 32
    R4_S_LSHL_B32        41, 28, R_IMM(2)           ; wave_id * 4
    R4_S_ADD_CO_U32      40, 40, 41
    R4_S_MOV_B32_LIT     41, 1296
    R4_S_MUL_I32         42, 40, 41
    R4_S_ADD_CO_U32      30, 30, 42
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)

    ; W_up_base = W_gate_base + 1492992
    R4_S_MOV_B32_LIT     40, 1492992
    R4_S_ADD_CO_U32      32, 30, 40
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)

    ; Preload NVFP4 unpack LUT constants into v2..v7
    R4_V_MOV_B32_LIT     2, 0x03020100
    R4_V_MOV_B32_LIT     3, 0x0C080604
    R4_V_MOV_B32_LIT     4, 0xFDFEFF00
    R4_V_MOV_B32_LIT     5, 0xF4F8FAFC
    R4_V_MOV_B32_LIT     6, 0x07070707
    R4_V_MOV_B32_LIT     7, 0x80808080

    ; Initial per-lane byte offsets: v9 (W), v10 (X), v62 (LDS row)
    R4_S_MOV_B32_LIT     40, 1296
    R4_V_MUL_LO_U32      9, R_VSRC(58), 40
    R4_V_MUL_LO_U32      59, R_VSRC(11), R_IMM(36)
    R4_V_ADD_NC_U32_E32  9, R_VSRC(9), 59

    R4_S_MOV_B32_LIT     40, 80
    R4_V_MUL_LO_U32      10, R_VSRC(11), 40

    R4_S_LSHL_B32        40, 28, R_IMM(4)           ; wave_id * 16
    R4_S_MOV_B32_LIT     41, 1024
    R4_S_ADD_CO_U32      40, 40, 41                 ; 1024 + wave_id * 16
    R4_V_LSHLREV_B32_E32 62, R_IMM(2), 58           ; r_in_w * 4
    R4_V_ADD_NC_U32_E32  62, 40, 62                 ; 1024 + (wave_id*4 + r_in_w)*4

    R4_S_MOV_B32_LIT     46, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     47, 0x80000000
    R4_S_MOV_B32_LIT     48, 288                    ; 8 * 36 B W step
    R4_S_MOV_B32_LIT     49, 640                    ; 8 * 80 B X step

    ; Fast path when uniq_mask has a single active token: (mask & (mask - 1)) == 0
    R4_S_SUB_CO_U32      40, 25, R_IMM(1)
    R4_S_AND_B32         40, 25, 40
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    .multi_tok

    ; =========================================================================
    ; Single-token fused Gate+Up double-buffered path (k = 0..4 unified loop)
    ; =========================================================================
    R4_COLL_S_CTZ_I32_B32 39, 25                    ; s39 = active token t (0..7)
    R4_S_MOV_B32_LIT     40, 2880
    R4_S_MUL_I32         40, 39, 40
    R4_S_ADD_CO_U32      10, 10, 40
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_MOV_B32_E32     12, R_IMM(0)               ; acc_gate
    R4_V_MOV_B32_E32     13, R_IMM(0)               ; acc_up

    R4_V_CMP_GT_U32_E32  R_IMM(4), 11
    R4_S_MOV_B32         38, S_VCC_LO               ; s38 = tail mask (k_lane < 4)
    R4_S_MOV_B32         41, S_EXEC_LO              ; s41 = full wave exec

    ; Prologue: issue W_gate[0] (3) + X[0] (6) + W_up[0] (3)
    S1_LOAD_W            14, 16, 20, 30
    S1_LOAD_X
    S1_LOAD_W            24, 26, 30, 32
    R4_V_ADD_NC_U32_E32  9, 48, 9
    R4_V_ADD_NC_U32_E32  10, 49, 10

    R4_S_MOV_B32         35, R_IMM(0)               ; s35 = step 0..4
.s1_k_loop:
    R4_S_CMP_EQ_U32      35, R_IMM(4)
    R4_S_CBRANCH_SCC0    .s1_gate_full
    R4_S_MOV_B32         S_EXEC_LO, 38              ; tail step: k_lane < 4
.s1_gate_full:
    R4_S_WAIT_LOADCNT    6                          ; W_gate[k] + X_lo[k] ready; X_hi[k] (3) + W_up[k] (3) in flight
    S1_COMPUTE_GATE      12, 14, 16, 20

    ; Prefetch W_gate[k+1] (full for k<3, masked for k==3, none for k==4)
    R4_S_CMP_LT_U32      35, R_IMM(3)
    R4_S_CBRANCH_SCC0    .s1_wg_chk3
    S1_LOAD_W            14, 16, 20, 30
    R4_S_WAIT_LOADCNT    3
    R4_S_BRANCH          .s1_do_up
.s1_wg_chk3:
    R4_S_CMP_EQ_U32      35, R_IMM(3)
    R4_S_CBRANCH_SCC0    .s1_wg_tail_wait
    R4_S_MOV_B32         S_EXEC_LO, 38
    S1_LOAD_W            14, 16, 20, 30
    R4_S_MOV_B32         S_EXEC_LO, 41
    R4_S_WAIT_LOADCNT    3
    R4_S_BRANCH          .s1_do_up
.s1_wg_tail_wait:
    R4_S_WAIT_LOADCNT    0

.s1_do_up:
    S1_COMPUTE_UP_LO     13, 24, 26, 30
    ; X_lo[k] is now dead: prefetch X_lo[k+1] before computing W_up[k] sub-blocks 2..3
    R4_S_CMP_LT_U32      35, R_IMM(3)
    R4_S_CBRANCH_SCC0    .s1_xlo_chk3
    S1_LOAD_X_LO
    R4_S_BRANCH          .s1_do_up_hi
.s1_xlo_chk3:
    R4_S_CMP_EQ_U32      35, R_IMM(3)
    R4_S_CBRANCH_SCC0    .s1_do_up_hi
    R4_S_MOV_B32         S_EXEC_LO, 38
    S1_LOAD_X_LO
    R4_S_MOV_B32         S_EXEC_LO, 41

.s1_do_up_hi:
    S1_COMPUTE_UP_HI     13, 30

    ; X_hi[k] and W_up[k] are now dead: prefetch X_hi[k+1] + W_up[k+1]
    R4_S_CMP_LT_U32      35, R_IMM(3)
    R4_S_CBRANCH_SCC0    .s1_wu_chk3
    S1_LOAD_X_HI
    S1_LOAD_W            24, 26, 30, 32
    R4_V_ADD_NC_U32_E32  9, 48, 9
    R4_V_ADD_NC_U32_E32  10, 49, 10
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)
    R4_S_BRANCH          .s1_k_loop
.s1_wu_chk3:
    R4_S_CMP_EQ_U32      35, R_IMM(3)
    R4_S_CBRANCH_SCC0    .s1_k_done
    R4_S_MOV_B32         S_EXEC_LO, 38
    S1_LOAD_X_HI
    S1_LOAD_W            24, 26, 30, 32
    R4_S_MOV_B32         S_EXEC_LO, 41
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)
    R4_S_BRANCH          .s1_k_loop

.s1_k_done:
    R4_S_MOV_B32         S_EXEC_LO, 41

    ; Interleaved 8-lane DPP reduction for gate (v12) and up (v13)
    R4_V_ADD_F32_DPP     12, 12, 12, 0x00B1
    R4_V_ADD_F32_DPP     13, 13, 13, 0x00B1
    R4_V_ADD_F32_DPP     12, 12, 12, 0x004E
    R4_V_ADD_F32_DPP     13, 13, 13, 0x004E
    R4_V_ADD_F32_DPP     12, 12, 12, 0x0164
    R4_V_ADD_F32_DPP     13, 13, 13, 0x0164

    ; Register-only SITU + single LDS store per row (k_lane == 0)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_V_MUL_F32_E32     40, 27, 12                 ; g * exp_scale
    R4_V_MUL_F32_E32     41, 27, 13                 ; u * exp_scale

    R4_V_MUL_F32_LIT     42, 0x3E800000, 40
    STABLE_TANH          43, 42, 44, 45
    R4_V_MUL_F32_E32     43, R_F4, 43

    R4_V_MUL_F32_LIT     44, 0xBFB8AA3B, 40
    R4_V_EXP_F32_E32     44, R_VSRC(44)
    R4_V_ADD_F32_E32     44, R_F1, 44
    R4_V_RCP_F32_E32     44, R_VSRC(44)
    R4_V_MUL_F32_E32     43, R_VSRC(43), 44

    R4_V_MUL_F32_LIT     42, 0x3D23D70A, 41
    STABLE_TANH          44, 42, 45, 46
    R4_V_MUL_F32_LIT     44, 0x41C80000, 44
    R4_V_MUL_F32_E32     43, R_VSRC(43), 44
    R4_DS_STORE_B32      62, 43, 0
    R4_S_MOV_B32         S_EXEC_LO, 40

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Wave 0 quantizes the 32 SITU outputs for token s39 -> mid_q8
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC0    .done

    R4_V_LSHLREV_B32_E32 40, R_IMM(2), 1
    R4_DS_LOAD_B32       12, 40, 1024
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         28, 39                     ; quantize token t = s39
    R4_S_BRANCH          .quant_emit

    ; =========================================================================
    ; Multi-token path (popcount(uniq_mask) >= 2): reuse unpacked W across toks
    ; =========================================================================
.multi_tok:
    R4_V_MOV_B32_E32     60, R_VSRC(9)
    R4_V_MOV_B32_E32     61, R_VSRC(10)
    R4_S_MOV_B32         34, R_IMM(0)               ; pass: 0=gate, 1=up

.pass_loop:
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .use_up
    R4_S_MOV_B32         36, 30
    R4_S_MOV_B32         37, 31
    R4_S_BRANCH          .w_set
.use_up:
    R4_S_MOV_B32         36, 32
    R4_S_MOV_B32         37, 33
.w_set:
    R4_V_MOV_B32_E32     9, R_VSRC(60)
    R4_V_MOV_B32_E32     10, R_VSRC(61)

%assign _r 12
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; 4 full steps covering blocks 0..31
    R4_S_MOV_B32         35, R_IMM(0)
.k_loop:
    NVFP4_LOAD_UNPACK_BLK64
    NVFP4_DOT_ACTIVE_ALL
    R4_V_ADD_NC_U32_E32  9, 48, 9
    R4_V_ADD_NC_U32_E32  10, 49, 10
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_LT_U32      35, R_IMM(4)
    R4_S_CBRANCH_SCC1    .k_loop

    ; Tail step covering blocks 32..35 (k_lane < 4)
    R4_V_CMP_GT_U32_E32  R_IMM(4), 11
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    NVFP4_LOAD_UNPACK_BLK64
    NVFP4_DOT_ACTIVE_ALL
    R4_S_MOV_B32         S_EXEC_LO, 40

%assign _t 0
%rep 8
    REDUCE_PASS_TOK      _t, (12 + _t)
%assign _t (_t + 1)
%endrep

    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_CMP_LT_U32      34, R_IMM(2)
    R4_S_CBRANCH_SCC1    .pass_loop

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Wave w (0..7) quantizes token w if bit w is set in uniq_mask
    R4_S_LSHR_B32        40, 25, 28
    R4_S_AND_B32         40, 40, R_IMM(1)
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_S_LSHL_B32        40, 28, R_IMM(7)           ; w * 128
    R4_S_MOV_B32_LIT     41, 1024
    R4_S_ADD_CO_U32      40, 40, 41
    R4_V_LSHLREV_B32_E32 40, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  40, 40, 40
    R4_DS_LOAD_B32       12, 40, 0
    R4_S_WAIT_DSCNT      0

.quant_emit:
    ; dst = mid_q8 + (s28*8 + slot)*1440 + out_blk*40
    R4_S_LSHL_B32        40, 28, R_IMM(2)           ; tok * 4
    R4_S_LSHR_B32        40, 26, 40
    R4_S_AND_B32         40, 40, R_IMM(7)           ; slot
    R4_S_LSHL_B32        41, 28, R_IMM(3)           ; tok * 8
    R4_S_OR_B32          40, 40, 41                 ; ts
    R4_S_MOV_B32_LIT     41, 1440
    R4_S_MUL_I32         40, 40, 41
    R4_S_MUL_I32         41, 23, R_IMM(40)
    R4_S_ADD_CO_U32      40, 40, 41
    R4_S_ADD_CO_U32      42, 4, 40
    R4_S_ADD_CO_CI_U32   43, 5, R_IMM(0)

    WAVE32_QUANT_Q8_1    12, 1, 42, 20, 44

.done:
    R4_S_ENDPGM
