; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_attn_dec_s1.asm
; RDNA4 (gfx1201) Split-KV F16 Decode Attention Stage 1 (Inkling-2).
; 24 Q heads, 8 KV heads (kv_h = q_h / 3), D = 128, F16 KV cache (2048 B/pos).
; Score = dot(Q, K) * (1/sqrt(128)) + (dist < 1024 ? dot(R, rel_bias[dist]) : 0).
;
; Three specialized paths sharing block_x = 96 (3 Wave32s, 6144 B LDS, 96 VGPRs):
;   Path 1 (n_tok == 1):  32 lanes = 4 dims/lane, 4-pos ping-pong, VOPD.
;   Path 2 (n_tok 2..4):  4 sub-waves x 8 lanes (16 dims/lane), b128 KV, v_fma_mix.
;   Path 3 (n_tok 5..8):  4 sub-waves x 8 lanes x 2 token-halves (A: 0..3, B: 4..7),
;     cooperative 96-thread 6-pos ping-pong LDS (1.0x global KV reads, 4-way
;     zero-bank-conflict LDS broadcast), interleaved dot2/DPP/exp/v_fma_mix,
;     zero-branch fast loops for interior Full (no-rb) and interior SWA (always-rb).
;
; Kernarg (88B):
;   +0x00 u64 O_part        (F32[B, 24, n_chunks, 128])
;   +0x08 u64 ML_part       (F32[B, 24, n_chunks, 2])
;   +0x10 u64 qrgkv_f32     (F32[B, 8576], Q at +0, R at +3072*4)
;   +0x18 u64 rel_bias      (F32[1024, 16])
;   +0x20 u64 k_cache_base  (F16[kv_cap, 8, 128])
;   +0x28 u64 v_cache_base  (F16[kv_cap, 8, 128])
;   +0x30 u64 kv_seq_stride (bytes between sequence slots)
;   +0x38 u64 pos_ptr       (U32[B])
;   +0x40 u64 slot_ids      (U32[B] or 0)
;   +0x48 u32 B
;   +0x4C u32 n_chunks
;   +0x50 u32 chunk_len
;   +0x54 u32 flags         (bit 0: is_swa, bit 1: cb_per_row, bit 2: grp8_wg,
;                            bit 3: cb_spec_grp with K=(flags>>8)&15 per group)
;
; Launch:
;   block_x   = 96 (3 Wave32s, 1 per Q head sharing kv_h)
;   n_groups  = (flags & 8) ? M : ((flags & 2) ? B : ((flags & 4) ? ((B + 7) >> 3) : ((B + 3) >> 2)))
;   grid_x    = n_groups * 8 * n_chunks * 96
;   lds_bytes = 0 (6144 B static in descriptor)
;   tgid      = (grp * n_chunks + chunk) * 8 + kv_h
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 88, 6144, 96, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_DOT2_F32_F16 4
    dd (0xCC134000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_FMA_MIX_LO_F32 3        ; vdst, vw_vreg, vpk_vreg
    dd (0xCC200000 | ((%1) & 0xFF))
    dd (0x10000000 | ((R_VSRC(%1) & 0x1FF) << 18) | ((R_VSRC(%3) & 0x1FF) << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro

%macro R4_V_FMA_MIX_HI_F32 3        ; vdst, vw_vreg, vpk_vreg
    dd (0xCC201000 | ((%1) & 0xFF))
    dd (0x10000000 | ((R_VSRC(%1) & 0x1FF) << 18) | ((R_VSRC(%3) & 0x1FF) << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_ADD_F32 6
    dd (0xC9080000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro S_UDIVMOD 7
    R4_V_CVT_F32_U32_E32 %6, %4
    R4_V_RCP_F32_E32     %6, R_VSRC(%6)
    R4_V_CVT_F32_U32_E32 %7, %3
    R4_V_MUL_F32_E32     %6, R_VSRC(%7), %6
    R4_V_CVT_I32_F32_E32 %6, R_VSRC(%6)
    R4_V_READFIRSTLANE_B32 %1, %6
    R4_S_MUL_I32         %5, %1, %4
%%fix_hi:
    R4_S_CMP_GE_U32      %3, %5
    R4_S_CBRANCH_SCC1    %%hi_ok
    R4_S_SUB_CO_U32      %1, %1, R_IMM(1)
    R4_S_SUB_CO_U32      %5, %5, %4
    R4_S_BRANCH          %%fix_hi
%%hi_ok:
    R4_S_SUB_CO_U32      %2, %3, %5
%%fix_lo:
    R4_S_CMP_LT_U32      %2, %4
    R4_S_CBRANCH_SCC1    %%done
    R4_S_ADD_CO_U32      %1, %1, R_IMM(1)
    R4_S_SUB_CO_U32      %2, %2, %4
    R4_S_BRANCH          %%fix_lo
%%done:
%endmacro

%macro WAVE32_SUM4 8
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x00B1
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x004E
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x004E
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0164
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0164
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x0164
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0168
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0168
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x0168
    R4_DS_BPERMUTE_B32   %5, 1, %1
    R4_DS_BPERMUTE_B32   %6, 1, %2
    R4_DS_BPERMUTE_B32   %7, 1, %3
    R4_DS_BPERMUTE_B32   %8, 1, %4
    R4_S_WAIT_DSCNT      0
    R4_V_DUAL_ADD_F32    %1, R_VSRC(%1), %5, %2, R_VSRC(%2), %6
    R4_V_DUAL_ADD_F32    %3, R_VSRC(%3), %7, %4, R_VSRC(%4), %8
%endmacro

%macro UNPACK_F16X4 6
    R4_V_LSHRREV_B32_E32 %2, R_IMM(16), %5
    R4_V_CVT_F32_F16_E32 %1, R_VSRC(%5)
    R4_V_CVT_F32_F16_E32 %2, R_VSRC(%2)
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %6
    R4_V_CVT_F32_F16_E32 %3, R_VSRC(%6)
    R4_V_CVT_F32_F16_E32 %4, R_VSRC(%4)
%endmacro

%macro PACK_F16_PAIR 6
    R4_V_CVT_F16_F32_E32 %5, R_VSRC(%2)
    R4_V_CVT_F16_F32_E32 %6, R_VSRC(%3)
    R4_V_AND_B32_E32     %5, %4, %5
    R4_V_LSHLREV_B32_E32 %6, R_IMM(16), %6
    R4_V_OR_B32_E32      %1, R_VSRC(%5), %6
%endmacro

; ============================================================================
; Path 1 Macros (1 token/wave, 32 lanes = 4 dims/lane)
; ============================================================================
%macro LOAD4_KV 4
    R4_S_ADD_CO_U32      40, %1, R_IMM(3)
    R4_S_CMP_GE_U32      37, 40
    R4_S_CBRANCH_SCC0    %%slow
    R4_S_AND_B32         40, %1, 16
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%fast
    R4_S_MOV_B32_LIT     41, 2044
    R4_S_CMP_GE_U32      41, 40
    R4_S_CBRANCH_SCC0    %%slow
%%fast:
    R4_S_LSHL_B32        40, 40, R_IMM(11)
    R4_V_ADD_NC_U32_E32  %4, 40, 0
    R4_GLOBAL_LOAD_B64   (%2 + 0), %4, 12, 0
    R4_GLOBAL_LOAD_B64   (%3 + 0), %4, 14, 0
    R4_GLOBAL_LOAD_B64   (%2 + 2), %4, 12, 2048
    R4_GLOBAL_LOAD_B64   (%3 + 2), %4, 14, 2048
    R4_V_ADD_NC_U32_E32  %4, 39, %4
    R4_GLOBAL_LOAD_B64   (%2 + 4), %4, 12, 0
    R4_GLOBAL_LOAD_B64   (%3 + 4), %4, 14, 0
    R4_GLOBAL_LOAD_B64   (%2 + 6), %4, 12, 2048
    R4_GLOBAL_LOAD_B64   (%3 + 6), %4, 14, 2048
    R4_S_BRANCH          %%done
%%slow:
%assign _p 0
%rep 4
    R4_S_ADD_CO_U32      40, %1, R_IMM(_p)
    R4_S_CMP_GE_U32      37, 40
    R4_S_CBRANCH_SCC0    %%done
    R4_S_AND_B32         40, 40, 16
    R4_S_LSHL_B32        40, 40, R_IMM(11)
    R4_V_ADD_NC_U32_E32  %4, 40, 0
    R4_GLOBAL_LOAD_B64   (%2 + _p * 2), %4, 12, 0
    R4_GLOBAL_LOAD_B64   (%3 + _p * 2), %4, 14, 0
%assign _p (_p + 1)
%endrep
%%done:
%endmacro

%macro STEP4_1TOK 4
    R4_S_SUB_CO_U32      40, 33, 36
    R4_S_MOV_B32_LIT     41, 1027
    R4_S_CMP_LT_U32      40, 41
    R4_S_CBRANCH_SCC0    %%dot_norb_or_slow
    R4_S_CMP_LT_U32      40, 43
    R4_S_CBRANCH_SCC0    %%dot_norb_or_slow
    R4_S_ADD_CO_U32      41, 36, R_IMM(3)
    R4_S_CMP_GE_U32      37, 41
    R4_S_CBRANCH_SCC0    %%dot_norb_or_slow

    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_S_LSHL_B32        41, 40, R_IMM(6)
    R4_V_ADD_NC_U32_E32  4, 41, 3
    R4_GLOBAL_LOAD_B32   52, 4, 10, 0
    R4_GLOBAL_LOAD_B32   53, 4, 10, -64
    R4_GLOBAL_LOAD_B32   54, 4, 10, -128
    R4_GLOBAL_LOAD_B32   55, 4, 10, -192
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_LOADCNT    4
%assign _p 0
%rep 4
    R4_V_DOT2_F32_F16    (56 + _p), R_VSRC(10), R_VSRC(%1 + _p * 2),     R_IMM(0)
    R4_V_DOT2_F32_F16    (56 + _p), R_VSRC(11), R_VSRC(%1 + _p * 2 + 1), R_VSRC(56 + _p)
%assign _p (_p + 1)
%endrep
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_V_FMAC_F32_E32    56, R_VSRC(14), 52
    R4_V_FMAC_F32_E32    57, R_VSRC(14), 53
    R4_V_FMAC_F32_E32    58, R_VSRC(14), 54
    R4_V_FMAC_F32_E32    59, R_VSRC(14), 55
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_BRANCH          %%after_rb

%%dot_norb_or_slow:
    R4_S_WAIT_LOADCNT    0
%assign _p 0
%rep 4
    R4_V_DOT2_F32_F16    (56 + _p), R_VSRC(10), R_VSRC(%1 + _p * 2),     R_IMM(0)
    R4_V_DOT2_F32_F16    (56 + _p), R_VSRC(11), R_VSRC(%1 + _p * 2 + 1), R_VSRC(56 + _p)
%assign _p (_p + 1)
%endrep
    R4_S_CMP_LT_U32      40, 41
    R4_S_CBRANCH_SCC0    %%after_rb
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_S_MOV_B32         44, R_IMM(0)
%assign _p 0
%rep 4
    R4_S_ADD_CO_U32      40, 36, R_IMM(_p)
    R4_S_CMP_GE_U32      37, 40
    R4_S_CBRANCH_SCC0    %%rb1_ld_%+_p
    R4_S_SUB_CO_U32      41, 33, 40
    R4_S_CMP_LT_U32      41, 43
    R4_S_CBRANCH_SCC0    %%rb1_ld_%+_p
    R4_S_OR_B32          44, 44, R_IMM(1 << _p)
    R4_S_LSHL_B32        41, 41, R_IMM(6)
    R4_V_ADD_NC_U32_E32  4, 41, 3
    R4_GLOBAL_LOAD_B32   (52 + _p), 4, 10, 0
%%rb1_ld_%+_p:
%assign _p (_p + 1)
%endrep
    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%rb1_rest
    R4_S_WAIT_LOADCNT    0
%assign _p 0
%rep 4
    R4_COLL_S_BITCMP1_B32 44, R_IMM(_p)
    R4_S_CBRANCH_SCC0    %%rb1_acc_%+_p
    R4_V_FMAC_F32_E32    (56 + _p), R_VSRC(14), (52 + _p)
%%rb1_acc_%+_p:
%assign _p (_p + 1)
%endrep
%%rb1_rest:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)

%%after_rb:
    R4_S_ADD_CO_U32      45, 36, R_IMM(4)
    R4_S_CMP_GE_U32      37, 45
    R4_S_CBRANCH_SCC0    %%no_pref
    LOAD4_KV             45, %3, %4, 4
%%no_pref:

    WAVE32_SUM4          56, 57, 58, 59, 60, 61, 62, 63

%assign _p 1
%rep 3
    R4_S_ADD_CO_U32      40, 36, R_IMM(_p)
    R4_S_CMP_GE_U32      37, 40
    R4_S_CBRANCH_SCC1    %%sc_ok_%+_p
    R4_V_MOV_B32_E32     (56 + _p), R_VSRC(2)
%%sc_ok_%+_p:
%assign _p (_p + 1)
%endrep

    R4_V_MAX_NUM_F32_E32 64, R_VSRC(56), 57
    R4_V_MAX_NUM_F32_E32 65, R_VSRC(58), 59
    R4_V_MAX_NUM_F32_E32 64, R_VSRC(64), 65
    R4_V_MAX_NUM_F32_E32 64, R_VSRC(18), 64

    R4_V_SUB_F32_E32     65, R_VSRC(18), 64
    R4_V_EXP_F32_E32     65, R_VSRC(65)
    R4_V_MOV_B32_E32     18, R_VSRC(64)
    R4_V_SUB_F32_E32     56, R_VSRC(56), 64
    R4_V_SUB_F32_E32     57, R_VSRC(57), 64
    R4_V_SUB_F32_E32     58, R_VSRC(58), 64
    R4_V_SUB_F32_E32     59, R_VSRC(59), 64
    R4_V_READFIRSTLANE_B32 56, 65
    R4_V_MUL_F32_E32     19, 56, 19
    R4_V_DUAL_MUL_F32    6,  56, 6, 7, 56, 7
    R4_V_DUAL_MUL_F32    8,  56, 8, 9, 56, 9

    R4_V_EXP_F32_E32     56, R_VSRC(56)
    R4_V_EXP_F32_E32     57, R_VSRC(57)
    R4_V_EXP_F32_E32     58, R_VSRC(58)
    R4_V_EXP_F32_E32     59, R_VSRC(59)

%assign _p 0
%rep 4
%if _p > 0
    R4_S_ADD_CO_U32      40, 36, R_IMM(_p)
    R4_S_CMP_GE_U32      37, 40
    R4_S_CBRANCH_SCC0    %%acc_done
%endif
    UNPACK_F16X4         60, 61, 62, 63, (%2 + _p * 2), (%2 + _p * 2 + 1)
    R4_V_READFIRSTLANE_B32 56, (56 + _p)
    R4_V_ADD_F32_E32     19, 56, 19
    R4_V_DUAL_FMAC_F32   6,  56, 60, 7, 56, 61
    R4_V_DUAL_FMAC_F32   8,  56, 62, 9, 56, 63
%assign _p (_p + 1)
%endrep
%%acc_done:
    R4_S_MOV_B32         36, 45
%endmacro

; ============================================================================
; Path 2/3 Cooperative 6-Pos LDS Tile Load (96 threads = 6 pos x 16 B/chunk)
;   v88 = t_sub*256 + d_sub*16 (LDS store offset)
;   Loads 1x b128 K -> v68..v71, 1x b128 V -> v72..v75 (1.0x global traffic)
; ============================================================================
%macro COOP6_LOAD_MASKED 1          ; kp_sreg (clobbers v90, v91, s40, s59)
    R4_V_LSHRREV_B32_E32 90, R_IMM(8), 88           ; t_sub (0..5)
    R4_S_MOV_B32_LIT     40, 255
    R4_V_AND_B32_E32     91, 40, 88                 ; d_sub * 16
    R4_V_ADD_NC_U32_E32  90, %1, 90                 ; t_pos = kp + t_sub
    R4_V_CMP_GE_U32_E32  37, 90                     ; c_end_incl >= t_pos
    R4_S_AND_SAVEEXEC_B32 59, S_VCC_LO
    R4_V_AND_B32_E32     90, 16, 90                 ; t_pos & ring_mask
    R4_V_LSHLREV_B32_E32 90, R_IMM(11), 90
    R4_V_ADD_NC_U32_E32  90, R_VSRC(90), 91
    R4_GLOBAL_LOAD_B128  68, 90, 12, 0
    R4_GLOBAL_LOAD_B128  72, 90, 14, 0
    R4_S_MOV_B32         S_EXEC_LO, 59
%endmacro

; Store v68..v75 into LDS buffer at byte offset s_buf (0 or 3072) + barrier.
%macro COOP6_STORE_LDS 1            ; s_buf_sreg (clobbers v90)
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_NC_U32_E32  90, %1, 88
    R4_DS_STORE_B128     90, 68, 0
    R4_DS_STORE_B128     90, 72, 1536
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
%endmacro

; Full 6-pos unrolled compute step inside Fast Loop A (immediate LDS offsets, 0 loop branches).
%macro FA_STEP_J 1                  ; j in 0..5
    R4_S_WAIT_DSCNT      0
    R4_DS_LOAD_B128      60, 89, (1536 + (%1) * 256)
    R4_DS_LOAD_B128      64, 89, (1664 + (%1) * 256)

    R4_V_DOT2_F32_F16    94, R_VSRC(36), R_VSRC(52), R_IMM(0)
    R4_V_DOT2_F32_F16    95, R_VSRC(44), R_VSRC(52), R_IMM(0)
%assign _k 1
%rep 7
    R4_V_DOT2_F32_F16    94, R_VSRC(36 + _k), R_VSRC(52 + _k), R_VSRC(94)
    R4_V_DOT2_F32_F16    95, R_VSRC(44 + _k), R_VSRC(52 + _k), R_VSRC(95)
%assign _k (_k + 1)
%endrep

    R4_V_ADD_F32_DPP     94, 94, 94, 0x00B1
    R4_V_ADD_F32_DPP     95, 95, 95, 0x00B1
    R4_V_ADD_F32_DPP     94, 94, 94, 0x004E
    R4_V_ADD_F32_DPP     95, 95, 95, 0x004E
    R4_V_ADD_F32_DPP     94, 94, 94, 0x0164
    R4_V_ADD_F32_DPP     95, 95, 95, 0x0164

    R4_V_CMP_LT_F32_E32  R_VSRC(80), 94
    R4_S_CBRANCH_VCCZ    %%nr_a
    R4_V_MAX_NUM_F32_E32 90, R_VSRC(80), 94
    R4_V_SUB_F32_E32     91, R_VSRC(80), 90
    R4_V_EXP_F32_E32     91, R_VSRC(91)
    R4_V_MOV_B32_E32     80, R_VSRC(90)
    R4_V_MOV_B32_E32     90, R_VSRC(91)
    R4_V_MUL_F32_E32     81, R_VSRC(81), 90
%assign _i 0
%rep 8
    R4_V_DUAL_MUL_F32    (4 + _i * 2), R_VSRC(90), (4 + _i * 2), (5 + _i * 2), R_VSRC(91), (5 + _i * 2)
%assign _i (_i + 1)
%endrep
%%nr_a:
    R4_V_CMP_LT_F32_E32  R_VSRC(82), 95
    R4_S_CBRANCH_VCCZ    %%nr_b
    R4_V_MAX_NUM_F32_E32 92, R_VSRC(82), 95
    R4_V_SUB_F32_E32     93, R_VSRC(82), 92
    R4_V_EXP_F32_E32     93, R_VSRC(93)
    R4_V_MOV_B32_E32     82, R_VSRC(92)
    R4_V_MOV_B32_E32     92, R_VSRC(93)
    R4_V_MUL_F32_E32     83, R_VSRC(83), 92
%assign _i 0
%rep 8
    R4_V_DUAL_MUL_F32    (20 + _i * 2), R_VSRC(92), (20 + _i * 2), (21 + _i * 2), R_VSRC(93), (21 + _i * 2)
%assign _i (_i + 1)
%endrep
%%nr_b:
    R4_V_SUB_F32_E32     90, R_VSRC(94), 80
    R4_V_SUB_F32_E32     92, R_VSRC(95), 82
    R4_V_EXP_F32_E32     90, R_VSRC(90)
    R4_V_EXP_F32_E32     92, R_VSRC(92)
    R4_S_WAIT_DSCNT      0
%if (%1) < 5
    R4_DS_LOAD_B128      52, 89, (((%1) + 1) * 256)
    R4_DS_LOAD_B128      56, 89, (((%1) + 1) * 256 + 128)
%endif
    R4_V_ADD_F32_E32     81, R_VSRC(81), 90
    R4_V_ADD_F32_E32     83, R_VSRC(83), 92
%assign _k 0
%rep 8
    R4_V_FMA_MIX_LO_F32  (4  + _k * 2),     90, (60 + _k)
    R4_V_FMA_MIX_HI_F32  (4  + _k * 2 + 1), 90, (60 + _k)
    R4_V_FMA_MIX_LO_F32  (20 + _k * 2),     92, (60 + _k)
    R4_V_FMA_MIX_HI_F32  (20 + _k * 2 + 1), 92, (60 + _k)
%assign _k (_k + 1)
%endrep
%endmacro

; ============================================================================
; Path 3 Compute Body (shared across Fast Loop A & B after scores v94/v95 ready)
;   V is already issued in LDS (wait_dscnt 0 right before 32x v_fma_mix_f32).
; ============================================================================
%macro SOFTMAX_VACC_8TOK_UNMASKED 0
    R4_V_ADD_F32_DPP     94, 94, 94, 0x00B1
    R4_V_ADD_F32_DPP     95, 95, 95, 0x00B1
    R4_V_ADD_F32_DPP     94, 94, 94, 0x004E
    R4_V_ADD_F32_DPP     95, 95, 95, 0x004E
    R4_V_ADD_F32_DPP     94, 94, 94, 0x0164
    R4_V_ADD_F32_DPP     95, 95, 95, 0x0164

    R4_V_CMP_LT_F32_E32  R_VSRC(80), 94
    R4_S_CBRANCH_VCCZ    %%no_rsc_a
    R4_V_MAX_NUM_F32_E32 90, R_VSRC(80), 94
    R4_V_SUB_F32_E32     91, R_VSRC(80), 90
    R4_V_EXP_F32_E32     91, R_VSRC(91)
    R4_V_MOV_B32_E32     80, R_VSRC(90)
    R4_V_MOV_B32_E32     90, R_VSRC(91)
    R4_V_MUL_F32_E32     81, R_VSRC(81), 90
%assign _i 0
%rep 8
    R4_V_DUAL_MUL_F32    (4 + _i * 2), R_VSRC(90), (4 + _i * 2), (5 + _i * 2), R_VSRC(91), (5 + _i * 2)
%assign _i (_i + 1)
%endrep
%%no_rsc_a:
    R4_V_CMP_LT_F32_E32  R_VSRC(82), 95
    R4_S_CBRANCH_VCCZ    %%no_rsc_b
    R4_V_MAX_NUM_F32_E32 92, R_VSRC(82), 95
    R4_V_SUB_F32_E32     93, R_VSRC(82), 92
    R4_V_EXP_F32_E32     93, R_VSRC(93)
    R4_V_MOV_B32_E32     82, R_VSRC(92)
    R4_V_MOV_B32_E32     92, R_VSRC(93)
    R4_V_MUL_F32_E32     83, R_VSRC(83), 92
%assign _i 0
%rep 8
    R4_V_DUAL_MUL_F32    (20 + _i * 2), R_VSRC(92), (20 + _i * 2), (21 + _i * 2), R_VSRC(93), (21 + _i * 2)
%assign _i (_i + 1)
%endrep
%%no_rsc_b:

    R4_V_SUB_F32_E32     90, R_VSRC(94), 80
    R4_V_SUB_F32_E32     92, R_VSRC(95), 82
    R4_V_EXP_F32_E32     90, R_VSRC(90)
    R4_V_EXP_F32_E32     92, R_VSRC(92)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     81, R_VSRC(81), 90
    R4_V_ADD_F32_E32     83, R_VSRC(83), 92
%assign _k 0
%rep 8
    R4_V_FMA_MIX_LO_F32  (4  + _k * 2),     90, (60 + _k)
    R4_V_FMA_MIX_HI_F32  (4  + _k * 2 + 1), 90, (60 + _k)
    R4_V_FMA_MIX_LO_F32  (20 + _k * 2),     92, (60 + _k)
    R4_V_FMA_MIX_HI_F32  (20 + _k * 2 + 1), 92, (60 + _k)
%assign _k (_k + 1)
%endrep
%endmacro

; ============================================================================
; Kernel Entry
; ============================================================================
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = (grp*n_chunks + chunk)*8 + kv_h
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=O_p, s[6:7]=ML_p, s[8:9]=qrgkv, s[10:11]=rel_b
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Kc, s[14:15]=Vc, s[16:17]=kv_str, s[18:19]=pos
    R4_S_LOAD_B64        20, 0, 64                  ; s[20:21]=slot_ids
    R4_S_LOAD_B128       24, 0, 72                  ; s24=B, s25=n_chunks, s26=chunk_len, s27=flags
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid -> kv_h (s32), grp (s30), chunk (s29)
    ; Schedule BOTH boundary chunks (n_chunks-1 AND 0) FIRST so neither becomes a wave-tail
    ; straggler: raw=0 -> n_chunks-1, raw=1 -> 0, raw>=2 -> n_chunks-raw.
    R4_S_AND_B32         32, 2, R_IMM(7)
    R4_S_LSHR_B32        28, 2, R_IMM(3)
    S_UDIVMOD            30, 29, 28, 25, 40, 1, 2
    R4_S_CMP_EQ_U32      25, R_IMM(1)
    R4_S_CBRANCH_SCC1    .chk_ord_done
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC0    .chk_ord_nz
    R4_S_SUB_CO_U32      29, 25, R_IMM(1)
    R4_S_BRANCH          .chk_ord_done
.chk_ord_nz:
    R4_S_CMP_EQ_U32      29, R_IMM(1)
    R4_S_CBRANCH_SCC0    .chk_ord_mid
    R4_S_MOV_B32         29, R_IMM(0)
    R4_S_BRANCH          .chk_ord_done
.chk_ord_mid:
    R4_S_SUB_CO_U32      29, 25, 29
.chk_ord_done:

    ; Wave & lane setup (block_x = 96 -> wave_id in 0..2, lane in 0..31)
    ; Keep tid in v88 before overwriting v0
    R4_V_LSHRREV_B32_E32 90, R_IMM(4), 0            ; t_sub = tid >> 4 (0..5)
    R4_V_AND_B32_E32     91, R_IMM(15), 0           ; d_sub = tid & 15 (0..15)
    R4_V_LSHLREV_B32_E32 90, R_IMM(8), 90           ; t_sub * 256
    R4_V_LSHLREV_B32_E32 91, R_IMM(4), 91           ; d_sub * 16
    R4_V_ADD_NC_U32_E32  88, R_VSRC(90), 91         ; v88 = t_sub*256 + d_sub*16

    R4_V_AND_B32_E32     5, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 22, 1
    R4_S_MUL_I32         31, 32, R_IMM(3)
    R4_S_ADD_CO_U32      31, 31, 22                 ; s31 = h = kv_h * 3 + wave_id

    ; Determine tok_base (s30) and n_tok (s23: 1 in CB, 1..4 if !grp8, 1..8 if grp8)
    R4_S_AND_B32         40, 27, R_IMM(2)
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ss_grp
    R4_S_MOV_B32         23, R_IMM(1)
    R4_S_CMP_LT_U32      30, 24
    R4_S_CBRANCH_SCC0    .done
    R4_S_BRANCH          .grp_ok

.ss_grp:
    R4_S_AND_B32         40, 27, R_IMM(8)
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ss_grp_nospec
    R4_S_LSHR_B32        40, 27, R_IMM(8)
    R4_S_AND_B32         40, 40, R_IMM(15)          ; K in 1..8
    R4_S_MUL_I32         30, 30, 40                 ; tok_base = grp * K
    R4_S_CMP_LT_U32      30, 24
    R4_S_CBRANCH_SCC0    .done
    R4_S_SUB_CO_U32      23, 24, 30
    R4_S_CMP_LT_U32      23, 40
    R4_S_CBRANCH_SCC1    .grp_ok
    R4_S_MOV_B32         23, 40
    R4_S_BRANCH          .grp_ok
.ss_grp_nospec:
    R4_S_AND_B32         40, 27, R_IMM(4)
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ss_grp4
    R4_S_LSHL_B32        30, 30, R_IMM(3)
    R4_S_CMP_LT_U32      30, 24
    R4_S_CBRANCH_SCC0    .done
    R4_S_SUB_CO_U32      23, 24, 30
    R4_S_CMP_LT_U32      23, R_IMM(8)
    R4_S_CBRANCH_SCC1    .grp_ok
    R4_S_MOV_B32         23, R_IMM(8)
    R4_S_BRANCH          .grp_ok
.ss_grp4:
    R4_S_LSHL_B32        30, 30, R_IMM(2)
    R4_S_CMP_LT_U32      30, 24
    R4_S_CBRANCH_SCC0    .done
    R4_S_SUB_CO_U32      23, 24, 30
    R4_S_CMP_LT_U32      23, R_IMM(4)
    R4_S_CBRANCH_SCC1    .grp_ok
    R4_S_MOV_B32         23, R_IMM(4)

.grp_ok:
    R4_S_MOV_B32         34, R_IMM(0)
    R4_S_OR_B32          41, 20, 21
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_ready
    R4_S_AND_B32         41, 27, R_IMM(10)          ; cb_per_row (2) or cb_spec_grp (8)
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_ld
    R4_S_LSHL_B32        40, 30, R_IMM(2)
    R4_S_ADD_CO_U32      20, 20, 40
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
.slot_ld:
    R4_S_LOAD_B32        34, 20, 0
    R4_S_WAIT_KMCNT      0
.slot_ready:

    ; Offset K_cache & V_cache by slot_id * kv_seq_stride + kv_h * 256 (64-bit)
    R4_S_MUL_I32         40, 34, 16
    R4_S_MUL_HI_U32      41, 34, 16
    R4_S_MUL_I32         42, 34, 17
    R4_S_ADD_CO_U32      41, 41, 42
    R4_S_LSHL_B32        42, 32, R_IMM(8)
    R4_S_ADD_CO_U32      40, 40, 42
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 40
    R4_S_ADD_CO_CI_U32   13, 13, 41
    R4_S_ADD_CO_U32      14, 14, 40
    R4_S_ADD_CO_CI_U32   15, 15, 41

    ; Offset qrgkv_f32 by tok_base * 34304 (64-bit)
    R4_S_MOV_B32_LIT     40, 34304
    R4_S_MUL_I32         41, 30, 40
    R4_S_MUL_HI_U32      42, 30, 40
    R4_S_ADD_CO_U32      8,  8,  41
    R4_S_ADD_CO_CI_U32   9,  9,  42

    R4_S_MOV_B32_LIT     39, 4096
    R4_S_MOV_B32_LIT     42, 2047
    R4_S_MOV_B32_LIT     43, 1024
    R4_S_MOV_B32_LIT     46, 0x0000FFFF
    R4_S_AND_B32         47, 27, R_IMM(1)
    R4_S_MOV_B32         16, R_NEG(1)
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC1    .rmask_ok
    R4_S_MOV_B32         16, 42
.rmask_ok:

    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC0    .path_multi

; ============================================================================
; Path 1: Single Token (B=1 decode, CB multi-slot, or tail == 1)
; ============================================================================
    R4_V_LSHLREV_B32_E32 0, R_IMM(3), 5
    R4_V_XOR_B32_E32     1, R_IMM(16), 5
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1
    R4_V_MOV_B32_LIT     2, 0xF149F2CA
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 5

    R4_S_LSHL_B32        40, 30, R_IMM(2)
    R4_S_ADD_CO_U32      18, 18, 40
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LOAD_B32        33, 18, 0
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         40, 30, R_IMM(24)
    R4_S_ADD_CO_U32      40, 40, 31
    R4_S_MUL_I32         40, 40, 25
    R4_S_ADD_CO_U32      40, 40, 29
    R4_S_LSHL_B32        41, 40, R_IMM(9)
    R4_S_LSHR_B32        44, 40, R_IMM(23)
    R4_S_ADD_CO_U32      4, 4, 41
    R4_S_ADD_CO_CI_U32   5, 5, 44
    R4_S_LSHL_B32        41, 40, R_IMM(3)
    R4_S_LSHR_B32        44, 40, R_IMM(29)
    R4_S_ADD_CO_U32      6, 6, 41
    R4_S_ADD_CO_CI_U32   7, 7, 44

    R4_S_MOV_B32         35, R_IMM(0)
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ts1_done
    R4_S_CMP_GE_U32      33, 43
    R4_S_CBRANCH_SCC0    .ts1_done
    R4_S_MOV_B32_LIT     40, 1023
    R4_S_SUB_CO_U32      35, 33, 40
.ts1_done:
    R4_S_MUL_I32         40, 29, 26
    R4_S_ADD_CO_U32      36, 35, 40

    R4_S_CMP_GE_U32      33, 36
    R4_S_CBRANCH_SCC1    .non_empty_1

    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     4,  R_IMM(0)
    R4_V_MOV_B32_E32     19, R_IMM(0)
    R4_GLOBAL_STORE_B32  4, 2,  6, 0
    R4_GLOBAL_STORE_B32  4, 19, 6, 4
    R4_S_ENDPGM

.non_empty_1:
    R4_S_ADD_CO_U32      37, 36, 26
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_LT_U32      37, 33
    R4_S_CBRANCH_SCC1    .ce1_ok
    R4_S_MOV_B32         37, 33
.ce1_ok:

    R4_V_LSHLREV_B32_E32 5, R_IMM(1), 0
    R4_S_LSHL_B32        40, 31, R_IMM(9)
    R4_V_ADD_NC_U32_E32  4, 40, 5
    R4_GLOBAL_LOAD_B128  20, 4, 8, 0

    R4_S_MOV_B32_LIT     40, 12288
    R4_S_LSHL_B32        41, 31, R_IMM(6)
    R4_S_ADD_CO_U32      40, 40, 41
    R4_S_ADD_CO_U32      8,  8,  40
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_GLOBAL_LOAD_B32   14, 3, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_LIT     20, 0x3E0295B5, 20
    R4_V_MUL_F32_LIT     21, 0x3E0295B5, 21
    R4_V_MUL_F32_LIT     22, 0x3E0295B5, 22
    R4_V_MUL_F32_LIT     23, 0x3E0295B5, 23
    R4_V_MUL_F32_LIT     14, 0x3FB8AA3B, 14
    PACK_F16_PAIR        10, 20, 21, 46, 60, 61
    PACK_F16_PAIR        11, 22, 23, 46, 60, 61

    R4_V_MOV_B32_E32     6,  R_IMM(0)
    R4_V_MOV_B32_E32     7,  R_IMM(0)
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)
    R4_V_MOV_B32_E32     18, R_VSRC(2)
    R4_V_MOV_B32_E32     19, R_IMM(0)
    LOAD4_KV             36, 20, 28, 4

.kv_1tok_lp:
    STEP4_1TOK           20, 28, 36, 44
    R4_S_CMP_GE_U32      37, 36
    R4_S_CBRANCH_SCC0    .store_1tok
    STEP4_1TOK           36, 44, 20, 28
    R4_S_CMP_GE_U32      37, 36
    R4_S_CBRANCH_SCC1    .kv_1tok_lp

.store_1tok:
    R4_V_MUL_F32_LIT     18, 0x3F317218, 18
    R4_COLL_GLOBAL_STORE_B128 5, 6, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_GLOBAL_STORE_B32  4, 18, 6, 0
    R4_GLOBAL_STORE_B32  4, 19, 6, 4
    R4_S_ENDPGM

; ============================================================================
; Path 2 & 3 Shared Setup (n_tok in 2..8, 4 quarters x 8 lanes, 6-pos Coop LDS)
; ============================================================================
.path_multi:
    R4_V_AND_B32_E32     90, R_IMM(7), 5            ; dl = 0..7
    R4_V_LSHLREV_B32_E32 0,  R_IMM(4), 90           ; v0 = dl * 16 (LDS b128 broadcast off)
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 90           ; v1 = dl * 8  (R / rel_bias b64)
    R4_V_MOV_B32_LIT     87, 0xF149F2CA             ; v87 = -1e30f
    R4_V_MOV_B32_E32     2,  R_IMM(0)               ; v_qpos_A
    R4_V_MOV_B32_E32     3,  R_NEG(1)               ; v_tstart_A
    R4_V_MOV_B32_E32     84, R_IMM(0)               ; v_qpos_B
    R4_V_MOV_B32_E32     85, R_NEG(1)               ; v_tstart_B

    R4_S_LSHL_B32        40, 30, R_IMM(2)
    R4_S_ADD_CO_U32      18, 18, 40
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    R4_S_MOV_B32         33, R_IMM(0)               ; q_pos_max
    R4_S_MOV_B32         34, R_NEG(1)               ; q_pos_min
    R4_S_MOV_B32         35, R_NEG(1)               ; t_start_grp (min)
    R4_S_MOV_B32         38, R_IMM(0)               ; t_start_max

    ; Fast batch load of all 8 positions in 1 single S_LOAD_B256 when n_tok == 8
    R4_S_CMP_EQ_U32      23, R_IMM(8)
    R4_S_CBRANCH_SCC0    .pos_slow_init
    R4_S_LOAD_B256       48, 18, 0                  ; s[48:55] = pos[0..7] in 1 request
    R4_S_WAIT_KMCNT      0
%assign _u 0
%rep 8
    R4_S_CMP_LT_U32      33, (48 + _u)
    R4_S_CBRANCH_SCC0    .p8_qmax_%+_u
    R4_S_MOV_B32         33, (48 + _u)
.p8_qmax_%+_u:
    R4_S_CMP_LT_U32      (48 + _u), 34
    R4_S_CBRANCH_SCC0    .p8_qmin_%+_u
    R4_S_MOV_B32         34, (48 + _u)
.p8_qmin_%+_u:
    R4_S_MOV_B32         56, R_IMM(0)
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p8_tst_%+_u
    R4_S_CMP_GE_U32      (48 + _u), 43
    R4_S_CBRANCH_SCC0    .p8_tst_%+_u
    R4_S_MOV_B32_LIT     40, 1023
    R4_S_SUB_CO_U32      56, (48 + _u), 40
.p8_tst_%+_u:
    R4_S_CMP_LT_U32      56, 35
    R4_S_CBRANCH_SCC0    .p8_tsmin_%+_u
    R4_S_MOV_B32         35, 56
.p8_tsmin_%+_u:
    R4_S_CMP_LT_U32      38, 56
    R4_S_CBRANCH_SCC0    .p8_tsmax_%+_u
    R4_S_MOV_B32         38, 56
.p8_tsmax_%+_u:
    R4_S_MOV_B32_LIT     S_EXEC_LO, (0xFF << ((_u & 3) * 8))
%if _u < 4
    R4_V_MOV_B32_E32     2, (48 + _u)
    R4_V_MOV_B32_E32     3, 56
%else
    R4_V_MOV_B32_E32     84, (48 + _u)
    R4_V_MOV_B32_E32     85, 56
%endif
%assign _u (_u + 1)
%endrep
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_BRANCH          .pos_all_done

.pos_slow_init:
    R4_S_MOV_B32         48, R_IMM(0)
.pos_lp:
    R4_S_LSHL_B32        40, 48, R_IMM(2)
    R4_S_ADD_CO_U32      56, 18, 40
    R4_S_ADD_CO_CI_U32   57, 19, R_IMM(0)
    R4_S_LOAD_B32        49, 56, 0
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      33, 49
    R4_S_CBRANCH_SCC0    .pm_qmax
    R4_S_MOV_B32         33, 49
.pm_qmax:
    R4_S_CMP_LT_U32      49, 34
    R4_S_CBRANCH_SCC0    .pm_qmin
    R4_S_MOV_B32         34, 49
.pm_qmin:
    R4_S_MOV_B32         50, R_IMM(0)
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pm_tst
    R4_S_CMP_GE_U32      49, 43
    R4_S_CBRANCH_SCC0    .pm_tst
    R4_S_MOV_B32_LIT     40, 1023
    R4_S_SUB_CO_U32      50, 49, 40
.pm_tst:
    R4_S_CMP_LT_U32      50, 35
    R4_S_CBRANCH_SCC0    .pm_tsmin
    R4_S_MOV_B32         35, 50
.pm_tsmin:
    R4_S_CMP_LT_U32      38, 50
    R4_S_CBRANCH_SCC0    .pm_tsmax
    R4_S_MOV_B32         38, 50
.pm_tsmax:
    R4_S_AND_B32         40, 48, R_IMM(3)
    R4_S_LSHL_B32        40, 40, R_IMM(3)
    R4_S_MOV_B32_LIT     41, 0xFF
    R4_S_LSHL_B32        41, 41, 40
    R4_S_MOV_B32         S_EXEC_LO, 41
    R4_S_CMP_LT_U32      48, R_IMM(4)
    R4_S_CBRANCH_SCC0    .pm_set_b
    R4_V_MOV_B32_E32     2,  49
    R4_V_MOV_B32_E32     3,  50
    R4_S_BRANCH          .pm_set_ok
.pm_set_b:
    R4_V_MOV_B32_E32     84, 49
    R4_V_MOV_B32_E32     85, 50
.pm_set_ok:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_ADD_CO_U32      48, 48, R_IMM(1)
    R4_S_CMP_LT_U32      48, 23
    R4_S_CBRANCH_SCC1    .pos_lp
.pos_all_done:

    R4_S_MUL_I32         40, 29, 26
    R4_S_ADD_CO_U32      36, 35, 40                 ; kp = t_start_grp + chunk * chunk_len

    R4_S_CMP_GE_U32      33, 36
    R4_S_CBRANCH_SCC1    .non_empty_m

    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     90, R_IMM(0)
    R4_V_MOV_B32_E32     91, R_IMM(0)
    R4_S_MOV_B32         45, R_IMM(0)
.empm_lp:
    R4_S_ADD_CO_U32      40, 30, 45
    R4_S_MUL_I32         40, 40, R_IMM(24)
    R4_S_ADD_CO_U32      40, 40, 31
    R4_S_MUL_I32         40, 40, 25
    R4_S_ADD_CO_U32      40, 40, 29
    R4_S_LSHL_B32        41, 40, R_IMM(3)
    R4_S_LSHR_B32        44, 40, R_IMM(29)
    R4_S_ADD_CO_U32      40, 6,  41
    R4_S_ADD_CO_CI_U32   41, 7,  44
    R4_GLOBAL_STORE_B32  90, 87, 40, 0
    R4_GLOBAL_STORE_B32  90, 91, 40, 4
    R4_S_ADD_CO_U32      45, 45, R_IMM(1)
    R4_S_CMP_LT_U32      45, 23
    R4_S_CBRANCH_SCC1    .empm_lp
    R4_S_ENDPGM

.non_empty_m:
    R4_S_ADD_CO_U32      40, 29, R_IMM(1)
    R4_S_CMP_EQ_U32      40, 25
    R4_S_CBRANCH_SCC1    .cem_last
    R4_S_ADD_CO_U32      37, 36, 26
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_LT_U32      37, 33
    R4_S_CBRANCH_SCC1    .cem_ok
.cem_last:
    R4_S_MOV_B32         37, 33
.cem_ok:

    ; Load Q_A -> v4..v19, R_A -> v76..v77; Q_B -> v20..v35, R_B -> v78..v79
    R4_V_LSHLREV_B32_E32 90, R_IMM(1), 0            ; dl * 32
    R4_S_LSHL_B32        44, 31, R_IMM(9)
    R4_S_MOV_B32_LIT     45, 12288
    R4_S_LSHL_B32        41, 31, R_IMM(6)
    R4_S_ADD_CO_U32      45, 45, 41
    R4_S_MOV_B32_LIT     56, 34304
    R4_V_ADD_NC_U32_E32  91, 44, 90

    ; Skip zeroing Q/R when n_tok == 8 (all 32 lanes overwritten immediately)
    R4_S_CMP_EQ_U32      23, R_IMM(8)
    R4_S_CBRANCH_SCC1    .qr_skip_zero
    R4_V_MOV_B32_E32     76, R_IMM(0)
    R4_V_MOV_B32_E32     77, R_IMM(0)
    R4_V_MOV_B32_E32     78, R_IMM(0)
    R4_V_MOV_B32_E32     79, R_IMM(0)
%assign _r 4
%rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
.qr_skip_zero:

%assign _u 0
%rep 4
    R4_S_CMP_LT_U32      R_IMM(_u), 23
    R4_S_CBRANCH_SCC0    .qa_done
    R4_S_MOV_B32_LIT     S_EXEC_LO, (0xFF << (_u * 8))
    R4_GLOBAL_LOAD_B128  4,  91, 8, 0
    R4_GLOBAL_LOAD_B128  8,  91, 8, 16
    R4_GLOBAL_LOAD_B128  12, 91, 8, 256
    R4_GLOBAL_LOAD_B128  16, 91, 8, 272
    R4_S_ADD_CO_U32      40, 8,  45
    R4_S_ADD_CO_CI_U32   41, 9,  R_IMM(0)
    R4_GLOBAL_LOAD_B64   76, 1,  40, 0
    R4_S_ADD_CO_U32      8,  8,  56
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
%assign _u (_u + 1)
%endrep
.qa_done:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)

    R4_S_CMP_LT_U32      R_IMM(4), 23
    R4_S_CBRANCH_SCC0    .qb_done
%assign _u 0
%rep 4
    R4_S_CMP_LT_U32      R_IMM(_u + 4), 23
    R4_S_CBRANCH_SCC0    .qb_done
    R4_S_MOV_B32_LIT     S_EXEC_LO, (0xFF << (_u * 8))
    R4_GLOBAL_LOAD_B128  20, 91, 8, 0
    R4_GLOBAL_LOAD_B128  24, 91, 8, 16
    R4_GLOBAL_LOAD_B128  28, 91, 8, 256
    R4_GLOBAL_LOAD_B128  32, 91, 8, 272
    R4_S_ADD_CO_U32      40, 8,  45
    R4_S_ADD_CO_CI_U32   41, 9,  R_IMM(0)
    R4_GLOBAL_LOAD_B64   78, 1,  40, 0
    R4_S_ADD_CO_U32      8,  8,  56
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
%assign _u (_u + 1)
%endrep
.qb_done:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_LOADCNT    0

    ; Scale & pack Q_A -> v36..v43, R_A -> v76..v77
%assign _r 4
%rep 16
    R4_V_MUL_F32_LIT     _r, 0x3E0295B5, _r
%assign _r (_r + 1)
%endrep
    R4_V_MUL_F32_LIT     76, 0x3FB8AA3B, 76
    R4_V_MUL_F32_LIT     77, 0x3FB8AA3B, 77
%assign _k 0
%rep 8
    PACK_F16_PAIR        (36 + _k), (4 + _k * 2), (5 + _k * 2), 46, 90, 91
%assign _k (_k + 1)
%endrep
%assign _r 4
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_E32     80, R_VSRC(87)
    R4_V_MOV_B32_E32     81, R_IMM(0)

    ; Scale & pack Q_B -> v44..v51, R_B -> v78..v79 (even if n_tok<=4, harmless zeros)
%assign _r 20
%rep 16
    R4_V_MUL_F32_LIT     _r, 0x3E0295B5, _r
%assign _r (_r + 1)
%endrep
    R4_V_MUL_F32_LIT     78, 0x3FB8AA3B, 78
    R4_V_MUL_F32_LIT     79, 0x3FB8AA3B, 79
%assign _k 0
%rep 8
    PACK_F16_PAIR        (44 + _k), (20 + _k * 2), (21 + _k * 2), 46, 90, 91
%assign _k (_k + 1)
%endrep
%assign _r 20
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_E32     82, R_VSRC(87)
    R4_V_MOV_B32_E32     83, R_IMM(0)

    ; Common scalar constants for LDS ping-pong
    R4_S_MOV_B32         48, R_IMM(0)               ; s48 = active LDS buf offset (0 or 3072)
    R4_S_MOV_B32_LIT     49, 3072                   ; ping-pong toggle mask
    R4_S_MOV_B32_LIT     50, 256                    ; LDS pos stride

    ; Dispatch to fast loops when entire chunk is unmasked for all 8 tokens
    R4_S_CMP_EQ_U32      23, R_IMM(8)
    R4_S_CBRANCH_SCC0    .enter_gen_lds
    R4_S_CMP_GE_U32      36, 38
    R4_S_CBRANCH_SCC0    .enter_gen_lds
    R4_S_CMP_GE_U32      34, 37
    R4_S_CBRANCH_SCC0    .enter_gen_lds

    ; Fast Loop A: Full linear & no rel_bias for entire chunk (q_pos_min - c_end_incl >= 1024)
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC0    .chk_fast_rb
    R4_S_SUB_CO_U32      40, 34, 37
    R4_S_CMP_GE_U32      40, 43
    R4_S_CBRANCH_SCC0    .chk_fast_rb

    ; Init linear prefetch offset v86 = (kp + t_sub) * 2048 + d_sub * 16; s39 = 12288 (6 * 2048)
    R4_V_LSHRREV_B32_E32 90, R_IMM(8), 88
    R4_S_MOV_B32_LIT     40, 255
    R4_V_AND_B32_E32     91, 40, 88
    R4_V_ADD_NC_U32_E32  90, 36, 90
    R4_V_LSHLREV_B32_E32 90, R_IMM(11), 90
    R4_V_ADD_NC_U32_E32  86, R_VSRC(90), 91
    R4_S_MOV_B32_LIT     39, 12288

    ; Prologue load first 6 positions into LDS buf 0
    COOP6_LOAD_MASKED    36
    COOP6_STORE_LDS      48

.fa_tile_lp:
    ; Issue prefetch of next 6 positions (kp + 6) into v68..v75 behind all 6 compute steps
    R4_S_ADD_CO_U32      45, 36, R_IMM(6)
    R4_S_CMP_GE_U32      37, 45
    R4_S_CBRANCH_SCC0    .fa_nopf
    R4_V_ADD_NC_U32_E32  86, 39, 86
    R4_S_ADD_CO_U32      40, 45, R_IMM(5)
    R4_S_CMP_GE_U32      37, 40
    R4_S_CBRANCH_SCC0    .fa_pf_tail
    R4_GLOBAL_LOAD_B128  68, 86, 12, 0
    R4_GLOBAL_LOAD_B128  72, 86, 14, 0
    R4_S_BRANCH          .fa_nopf
.fa_pf_tail:
    COOP6_LOAD_MASKED    45
.fa_nopf:

    ; Compute tile from LDS buf s48: full 6-pos unrolled fast path when kp + 5 <= c_end_incl
    R4_V_ADD_NC_U32_E32  89, 48, 0                  ; v89 = buf + dl * 16
    R4_DS_LOAD_B128      52, 89, 0
    R4_DS_LOAD_B128      56, 89, 128
    R4_S_ADD_CO_U32      40, 36, R_IMM(5)
    R4_S_CMP_GE_U32      37, 40
    R4_S_CBRANCH_SCC0    .fa_j_tail

    FA_STEP_J            0
    FA_STEP_J            1
    FA_STEP_J            2
    FA_STEP_J            3
    FA_STEP_J            4
    FA_STEP_J            5
    R4_S_ADD_CO_U32      36, 36, R_IMM(6)
    R4_S_CMP_GE_U32      37, 36
    R4_S_CBRANCH_SCC0    .store_multi
    R4_S_XOR_B32         48, 48, 49
    COOP6_STORE_LDS      48
    R4_S_BRANCH          .fa_tile_lp

.fa_j_tail:
    R4_S_MOV_B32         51, R_IMM(0)
.fa_j_lp:
    R4_S_WAIT_DSCNT      0
    R4_DS_LOAD_B128      60, 89, 1536
    R4_DS_LOAD_B128      64, 89, 1664

    R4_V_DOT2_F32_F16    94, R_VSRC(36), R_VSRC(52), R_IMM(0)
    R4_V_DOT2_F32_F16    95, R_VSRC(44), R_VSRC(52), R_IMM(0)
%assign _k 1
%rep 7
    R4_V_DOT2_F32_F16    94, R_VSRC(36 + _k), R_VSRC(52 + _k), R_VSRC(94)
    R4_V_DOT2_F32_F16    95, R_VSRC(44 + _k), R_VSRC(52 + _k), R_VSRC(95)
%assign _k (_k + 1)
%endrep

    SOFTMAX_VACC_8TOK_UNMASKED

    R4_V_ADD_NC_U32_E32  89, 50, 89
    R4_S_ADD_CO_U32      36, 36, R_IMM(1)
    R4_S_CMP_GE_U32      37, 36
    R4_S_CBRANCH_SCC0    .store_multi
    R4_DS_LOAD_B128      52, 89, 0
    R4_DS_LOAD_B128      56, 89, 128
    R4_S_ADD_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_LT_U32      51, R_IMM(6)
    R4_S_CBRANCH_SCC1    .fa_j_lp
    R4_S_BRANCH          .store_multi

    ; ---- Fast Loop B: Unmasked all 8 tokens, always-rel_bias (q_pos_max - kp < 1024) ----
.chk_fast_rb:
    R4_S_SUB_CO_U32      40, 33, 36
    R4_S_CMP_LT_U32      40, 43
    R4_S_CBRANCH_SCC0    .enter_gen_lds

    ; v86 = rb_addr_A = (v_qpos_A - kp)*64 + dl*8; v87 = rb_addr_B = (v_qpos_B - kp)*64 + dl*8
    R4_V_MOV_B32_E32     90, 36
    R4_V_SUB_NC_U32_E32  86, R_VSRC(2),  90
    R4_V_SUB_NC_U32_E32  87, R_VSRC(84), 90
    R4_V_LSHLREV_B32_E32 86, R_IMM(6), 86
    R4_V_LSHLREV_B32_E32 87, R_IMM(6), 87
    R4_V_ADD_NC_U32_E32  86, R_VSRC(86), 1
    R4_V_ADD_NC_U32_E32  87, R_VSRC(87), 1
    R4_S_MOV_B32_LIT     58, 0xFFFFFFC0             ; -64

    COOP6_LOAD_MASKED    36
    COOP6_STORE_LDS      48

.fb_tile_lp:
    R4_V_ADD_NC_U32_E32  89, 48, 0
    R4_DS_LOAD_B128      52, 89, 0
    R4_DS_LOAD_B128      56, 89, 128
    R4_S_MOV_B32         51, R_IMM(0)
.fb_j_lp:
    R4_GLOBAL_LOAD_B64   90, 86, 10, 0
    R4_GLOBAL_LOAD_B64   92, 87, 10, 0
    R4_S_WAIT_DSCNT      0
    R4_DS_LOAD_B128      60, 89, 1536
    R4_DS_LOAD_B128      64, 89, 1664

    R4_V_DOT2_F32_F16    94, R_VSRC(36), R_VSRC(52), R_IMM(0)
    R4_V_DOT2_F32_F16    95, R_VSRC(44), R_VSRC(52), R_IMM(0)
%assign _k 1
%rep 7
    R4_V_DOT2_F32_F16    94, R_VSRC(36 + _k), R_VSRC(52 + _k), R_VSRC(94)
    R4_V_DOT2_F32_F16    95, R_VSRC(44 + _k), R_VSRC(52 + _k), R_VSRC(95)
%assign _k (_k + 1)
%endrep
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    94, R_VSRC(76), 90
    R4_V_FMAC_F32_E32    95, R_VSRC(78), 92
    R4_V_FMAC_F32_E32    94, R_VSRC(77), 91
    R4_V_FMAC_F32_E32    95, R_VSRC(79), 93
    R4_V_ADD_NC_U32_E32  86, 58, 86
    R4_V_ADD_NC_U32_E32  87, 58, 87

    ; On j == 0 (first pos of tile), issue next 6-pos KV prefetch behind all 6 positions
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fb_nopf
    R4_S_ADD_CO_U32      45, 36, R_IMM(6)
    R4_S_CMP_GE_U32      37, 45
    R4_S_CBRANCH_SCC0    .fb_nopf
    COOP6_LOAD_MASKED    45
.fb_nopf:

    R4_V_ADD_F32_DPP     94, 94, 94, 0x00B1
    R4_V_ADD_F32_DPP     95, 95, 95, 0x00B1
    R4_V_ADD_F32_DPP     94, 94, 94, 0x004E
    R4_V_ADD_F32_DPP     95, 95, 95, 0x004E
    R4_V_ADD_F32_DPP     94, 94, 94, 0x0164
    R4_V_ADD_F32_DPP     95, 95, 95, 0x0164

    R4_V_CMP_LT_F32_E32  R_VSRC(80), 94
    R4_S_CBRANCH_VCCZ    .fb_nr_a
    R4_V_MAX_NUM_F32_E32 90, R_VSRC(80), 94
    R4_V_SUB_F32_E32     91, R_VSRC(80), 90
    R4_V_EXP_F32_E32     91, R_VSRC(91)
    R4_V_MOV_B32_E32     80, R_VSRC(90)
    R4_V_MOV_B32_E32     90, R_VSRC(91)
    R4_V_MUL_F32_E32     81, R_VSRC(81), 90
%assign _i 0
%rep 8
    R4_V_DUAL_MUL_F32    (4 + _i * 2), R_VSRC(90), (4 + _i * 2), (5 + _i * 2), R_VSRC(91), (5 + _i * 2)
%assign _i (_i + 1)
%endrep
.fb_nr_a:
    R4_V_CMP_LT_F32_E32  R_VSRC(82), 95
    R4_S_CBRANCH_VCCZ    .fb_nr_b
    R4_V_MAX_NUM_F32_E32 92, R_VSRC(82), 95
    R4_V_SUB_F32_E32     93, R_VSRC(82), 92
    R4_V_EXP_F32_E32     93, R_VSRC(93)
    R4_V_MOV_B32_E32     82, R_VSRC(92)
    R4_V_MOV_B32_E32     92, R_VSRC(93)
    R4_V_MUL_F32_E32     83, R_VSRC(83), 92
%assign _i 0
%rep 8
    R4_V_DUAL_MUL_F32    (20 + _i * 2), R_VSRC(92), (20 + _i * 2), (21 + _i * 2), R_VSRC(93), (21 + _i * 2)
%assign _i (_i + 1)
%endrep
.fb_nr_b:
    R4_V_SUB_F32_E32     90, R_VSRC(94), 80
    R4_V_SUB_F32_E32     92, R_VSRC(95), 82
    R4_V_EXP_F32_E32     90, R_VSRC(90)
    R4_V_EXP_F32_E32     92, R_VSRC(92)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  89, 50, 89
    R4_S_ADD_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_LT_U32      51, R_IMM(6)
    R4_S_CBRANCH_SCC0    .fb_nokpf
    R4_S_ADD_CO_U32      52, 36, R_IMM(1)
    R4_S_CMP_GE_U32      37, 52
    R4_S_CBRANCH_SCC0    .fb_nokpf
    R4_DS_LOAD_B128      52, 89, 0
    R4_DS_LOAD_B128      56, 89, 128
.fb_nokpf:
    R4_V_ADD_F32_E32     81, R_VSRC(81), 90
    R4_V_ADD_F32_E32     83, R_VSRC(83), 92
%assign _k 0
%rep 8
    R4_V_FMA_MIX_LO_F32  (4  + _k * 2),     90, (60 + _k)
    R4_V_FMA_MIX_HI_F32  (4  + _k * 2 + 1), 90, (60 + _k)
    R4_V_FMA_MIX_LO_F32  (20 + _k * 2),     92, (60 + _k)
    R4_V_FMA_MIX_HI_F32  (20 + _k * 2 + 1), 92, (60 + _k)
%assign _k (_k + 1)
%endrep

    R4_S_ADD_CO_U32      36, 36, R_IMM(1)
    R4_S_CMP_GE_U32      37, 36
    R4_S_CBRANCH_SCC0    .fb_done
    R4_S_CMP_LT_U32      51, R_IMM(6)
    R4_S_CBRANCH_SCC1    .fb_j_lp

    R4_S_XOR_B32         48, 48, 49
    COOP6_STORE_LDS      48
    R4_S_BRANCH          .fb_tile_lp

.fb_done:
    R4_V_MOV_B32_LIT     87, 0xF149F2CA
    R4_S_BRANCH          .store_multi

    ; ---- Generic Cooperative 6-Pos LDS Loop (n_tok in 2..7 or boundary chunk) ----
.enter_gen_lds:
    COOP6_LOAD_MASKED    36
    COOP6_STORE_LDS      48

.fg_tile_lp:
    R4_V_ADD_NC_U32_E32  89, 48, 0
    R4_DS_LOAD_B128      52, 89, 0
    R4_DS_LOAD_B128      56, 89, 128
    R4_S_MOV_B32         51, R_IMM(0)
.fg_j_lp:
    R4_S_WAIT_DSCNT      0
    R4_DS_LOAD_B128      60, 89, 1536
    R4_DS_LOAD_B128      64, 89, 1664

    R4_V_DOT2_F32_F16    94, R_VSRC(36), R_VSRC(52), R_IMM(0)
    R4_V_DOT2_F32_F16    95, R_VSRC(44), R_VSRC(52), R_IMM(0)
%assign _k 1
%rep 7
    R4_V_DOT2_F32_F16    94, R_VSRC(36 + _k), R_VSRC(52 + _k), R_VSRC(94)
    R4_V_DOT2_F32_F16    95, R_VSRC(44 + _k), R_VSRC(52 + _k), R_VSRC(95)
%assign _k (_k + 1)
%endrep

    ; Optional per-lane rel_bias for A and B
    R4_S_CMP_LT_U32      36, 34
    R4_S_CBRANCH_SCC0    .fg_rb
    R4_S_SUB_CO_U32      40, 34, 36
    R4_S_CMP_LT_U32      40, 43
    R4_S_CBRANCH_SCC0    .fg_norb
.fg_rb:
    R4_V_MOV_B32_E32     86, 36
    R4_V_SUB_NC_U32_E32  90, R_VSRC(2),  86
    R4_V_SUB_NC_U32_E32  92, R_VSRC(84), 86
    R4_V_CMP_GT_U32_E32  43, 90
    R4_S_MOV_B32         57, S_VCC_LO
    R4_V_CMP_GT_U32_E32  43, 92
    R4_S_MOV_B32         58, S_VCC_LO
    R4_S_OR_B32          40, 57, 58
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fg_norb

    R4_S_AND_SAVEEXEC_B32 59, 57
    R4_S_CBRANCH_EXECZ   .fg_rba_sk
    R4_V_LSHLREV_B32_E32 90, R_IMM(6), 90
    R4_V_ADD_NC_U32_E32  90, R_VSRC(90), 1
    R4_GLOBAL_LOAD_B64   90, 90, 10, 0
.fg_rba_sk:
    R4_S_MOV_B32         S_EXEC_LO, 59
    R4_S_AND_SAVEEXEC_B32 59, 58
    R4_S_CBRANCH_EXECZ   .fg_rbb_sk
    R4_V_LSHLREV_B32_E32 92, R_IMM(6), 92
    R4_V_ADD_NC_U32_E32  92, R_VSRC(92), 1
    R4_GLOBAL_LOAD_B64   92, 92, 10, 0
.fg_rbb_sk:
    R4_S_MOV_B32         S_EXEC_LO, 59
    R4_S_WAIT_LOADCNT    0
    R4_S_AND_SAVEEXEC_B32 59, 57
    R4_V_FMAC_F32_E32    94, R_VSRC(76), 90
    R4_V_FMAC_F32_E32    94, R_VSRC(77), 91
    R4_S_MOV_B32         S_EXEC_LO, 59
    R4_S_AND_SAVEEXEC_B32 59, 58
    R4_V_FMAC_F32_E32    95, R_VSRC(78), 92
    R4_V_FMAC_F32_E32    95, R_VSRC(79), 93
    R4_S_MOV_B32         S_EXEC_LO, 59
.fg_norb:
    ; On j == 0, prefetch next 6-pos KV tile behind all 6 positions of this tile
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fg_nopf
    R4_S_ADD_CO_U32      45, 36, R_IMM(6)
    R4_S_CMP_GE_U32      37, 45
    R4_S_CBRANCH_SCC0    .fg_nopf
    COOP6_LOAD_MASKED    45
.fg_nopf:

    R4_V_ADD_F32_DPP     94, 94, 94, 0x00B1
    R4_V_ADD_F32_DPP     95, 95, 95, 0x00B1
    R4_V_ADD_F32_DPP     94, 94, 94, 0x004E
    R4_V_ADD_F32_DPP     95, 95, 95, 0x004E
    R4_V_ADD_F32_DPP     94, 94, 94, 0x0164
    R4_V_ADD_F32_DPP     95, 95, 95, 0x0164
    R4_S_WAIT_DSCNT      0

    R4_V_CMP_GE_U32_E32  36, 3
    R4_S_MOV_B32         57, S_VCC_LO
    R4_V_CMP_LE_U32_E32  36, 2
    R4_S_AND_B32         57, 57, S_VCC_LO
    R4_V_CMP_GE_U32_E32  36, 85
    R4_S_MOV_B32         58, S_VCC_LO
    R4_V_CMP_LE_U32_E32  36, 84
    R4_S_AND_B32         58, 58, S_VCC_LO

    R4_S_CMP_EQ_U32      57, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fg_sk_a
    R4_S_MOV_B32         S_VCC_LO, 57
    R4_V_CNDMASK_B32_E32 94, R_VSRC(87), 94
    R4_V_CMP_LT_F32_E32  R_VSRC(80), 94
    R4_S_CBRANCH_VCCZ    .fg_nr_a
    R4_V_MAX_NUM_F32_E32 90, R_VSRC(80), 94
    R4_V_SUB_F32_E32     91, R_VSRC(80), 90
    R4_V_EXP_F32_E32     91, R_VSRC(91)
    R4_V_MOV_B32_E32     80, R_VSRC(90)
    R4_V_MOV_B32_E32     90, R_VSRC(91)
    R4_V_MUL_F32_E32     81, R_VSRC(81), 90
%assign _i 0
%rep 8
    R4_V_DUAL_MUL_F32    (4 + _i * 2), R_VSRC(90), (4 + _i * 2), (5 + _i * 2), R_VSRC(91), (5 + _i * 2)
%assign _i (_i + 1)
%endrep
.fg_nr_a:
    R4_V_SUB_F32_E32     90, R_VSRC(94), 80
    R4_V_EXP_F32_E32     90, R_VSRC(90)
    R4_S_MOV_B32         S_VCC_LO, 57
    R4_V_CNDMASK_B32_E32 90, R_IMM(0), 90
    R4_V_ADD_F32_E32     81, R_VSRC(81), 90
%assign _k 0
%rep 8
    R4_V_FMA_MIX_LO_F32  (4 + _k * 2),     90, (60 + _k)
    R4_V_FMA_MIX_HI_F32  (4 + _k * 2 + 1), 90, (60 + _k)
%assign _k (_k + 1)
%endrep
.fg_sk_a:

    R4_S_CMP_EQ_U32      58, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fg_sk_b
    R4_S_MOV_B32         S_VCC_LO, 58
    R4_V_CNDMASK_B32_E32 95, R_VSRC(87), 95
    R4_V_CMP_LT_F32_E32  R_VSRC(82), 95
    R4_S_CBRANCH_VCCZ    .fg_nr_b
    R4_V_MAX_NUM_F32_E32 92, R_VSRC(82), 95
    R4_V_SUB_F32_E32     93, R_VSRC(82), 92
    R4_V_EXP_F32_E32     93, R_VSRC(93)
    R4_V_MOV_B32_E32     82, R_VSRC(92)
    R4_V_MOV_B32_E32     92, R_VSRC(93)
    R4_V_MUL_F32_E32     83, R_VSRC(83), 92
%assign _i 0
%rep 8
    R4_V_DUAL_MUL_F32    (20 + _i * 2), R_VSRC(92), (20 + _i * 2), (21 + _i * 2), R_VSRC(93), (21 + _i * 2)
%assign _i (_i + 1)
%endrep
.fg_nr_b:
    R4_V_SUB_F32_E32     92, R_VSRC(95), 82
    R4_V_EXP_F32_E32     92, R_VSRC(92)
    R4_S_MOV_B32         S_VCC_LO, 58
    R4_V_CNDMASK_B32_E32 92, R_IMM(0), 92
    R4_V_ADD_F32_E32     83, R_VSRC(83), 92
%assign _k 0
%rep 8
    R4_V_FMA_MIX_LO_F32  (20 + _k * 2),     92, (60 + _k)
    R4_V_FMA_MIX_HI_F32  (20 + _k * 2 + 1), 92, (60 + _k)
%assign _k (_k + 1)
%endrep
.fg_sk_b:

    R4_V_ADD_NC_U32_E32  89, 50, 89
    R4_S_ADD_CO_U32      36, 36, R_IMM(1)
    R4_S_CMP_GE_U32      37, 36
    R4_S_CBRANCH_SCC0    .store_multi
    R4_S_ADD_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_LT_U32      51, R_IMM(6)
    R4_S_CBRANCH_SCC0    .fg_next_tile
    R4_DS_LOAD_B128      52, 89, 0
    R4_DS_LOAD_B128      56, 89, 128
    R4_S_BRANCH          .fg_j_lp

.fg_next_tile:
    R4_S_XOR_B32         48, 48, 49
    COOP6_STORE_LDS      48
    R4_S_BRANCH          .fg_tile_lp

; ============================================================================
; Store O_part and ML_part for tokens 0..n_tok-1 (half A: 0..3, half B: 4..7)
; ============================================================================
.store_multi:
    R4_V_MUL_F32_LIT     90, 0x3F317218, 80
    R4_V_CMP_LT_F32_E32  R_IMM(0), 81
    R4_V_CNDMASK_B32_E32 80, R_VSRC(87), 90
    R4_V_MUL_F32_LIT     92, 0x3F317218, 82
    R4_V_CMP_LT_F32_E32  R_IMM(0), 83
    R4_V_CNDMASK_B32_E32 82, R_VSRC(87), 92

    R4_V_LSHLREV_B32_E32 89, R_IMM(1), 0            ; dl * 32 (F32 b128 store)
    R4_V_MOV_B32_E32     86, R_IMM(0)

%assign _u 0
%rep 4
    R4_S_CMP_LT_U32      R_IMM(_u), 23
    R4_S_CBRANCH_SCC0    .done
    R4_S_ADD_CO_U32      40, 30, R_IMM(_u)
    R4_S_MUL_I32         40, 40, R_IMM(24)
    R4_S_ADD_CO_U32      40, 40, 31
    R4_S_MUL_I32         40, 40, 25
    R4_S_ADD_CO_U32      40, 40, 29
    R4_S_LSHL_B32        41, 40, R_IMM(9)
    R4_S_LSHR_B32        44, 40, R_IMM(23)
    R4_S_ADD_CO_U32      56, 4,  41
    R4_S_ADD_CO_CI_U32   57, 5,  44

    R4_S_MOV_B32_LIT     S_EXEC_LO, (0xFF << (_u * 8))
    R4_COLL_GLOBAL_STORE_B128 89, 4,  56, 0
    R4_COLL_GLOBAL_STORE_B128 89, 8,  56, 16
    R4_COLL_GLOBAL_STORE_B128 89, 12, 56, 256
    R4_COLL_GLOBAL_STORE_B128 89, 16, 56, 272

    R4_S_LSHL_B32        41, 40, R_IMM(3)
    R4_S_LSHR_B32        44, 40, R_IMM(29)
    R4_S_ADD_CO_U32      56, 6,  41
    R4_S_ADD_CO_CI_U32   57, 7,  44
%if _u == 0
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
%else
    R4_S_MOV_B32_LIT     S_EXEC_LO, (1 << (_u * 8))
%endif
    R4_GLOBAL_STORE_B32  86, 80, 56, 0
    R4_GLOBAL_STORE_B32  86, 81, 56, 4
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
%assign _u (_u + 1)
%endrep

%assign _u 0
%rep 4
    R4_S_CMP_LT_U32      R_IMM(_u + 4), 23
    R4_S_CBRANCH_SCC0    .done
    R4_S_ADD_CO_U32      40, 30, R_IMM(_u + 4)
    R4_S_MUL_I32         40, 40, R_IMM(24)
    R4_S_ADD_CO_U32      40, 40, 31
    R4_S_MUL_I32         40, 40, 25
    R4_S_ADD_CO_U32      40, 40, 29
    R4_S_LSHL_B32        41, 40, R_IMM(9)
    R4_S_LSHR_B32        44, 40, R_IMM(23)
    R4_S_ADD_CO_U32      56, 4,  41
    R4_S_ADD_CO_CI_U32   57, 5,  44

    R4_S_MOV_B32_LIT     S_EXEC_LO, (0xFF << (_u * 8))
    R4_COLL_GLOBAL_STORE_B128 89, 20, 56, 0
    R4_COLL_GLOBAL_STORE_B128 89, 24, 56, 16
    R4_COLL_GLOBAL_STORE_B128 89, 28, 56, 256
    R4_COLL_GLOBAL_STORE_B128 89, 32, 56, 272

    R4_S_LSHL_B32        41, 40, R_IMM(3)
    R4_S_LSHR_B32        44, 40, R_IMM(29)
    R4_S_ADD_CO_U32      56, 6,  41
    R4_S_ADD_CO_CI_U32   57, 7,  44
%if _u == 0
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
%else
    R4_S_MOV_B32_LIT     S_EXEC_LO, (1 << (_u * 8))
%endif
    R4_GLOBAL_STORE_B32  86, 82, 56, 0
    R4_GLOBAL_STORE_B32  86, 83, 56, 4
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
%assign _u (_u + 1)
%endrep

.done:
    R4_S_ENDPGM
