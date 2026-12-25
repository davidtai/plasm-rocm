; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_attn_wmma_pf_i8_kv8.asm
; Cooperative Hybrid INT8-QK / FP16-PV WMMA Flash-GQA prefill attention on
; 8.5-bit affine KV8 cache (bits=8, group_size=64) for Inkling-2-Mini.
;
; Opt-in KV8 + INT8 WMMA path (--wmma-i8 --kv8 / PLASM_WMMA_I8=1 PLASM_KV8=1):
;   - Reads Sushi-style 8.5-bit affine KV8 directly (1088 B/pos vs 2048 B/pos FP16):
;       * K: 1x global_load_b128 (q_u8) + 1x global_load_b64 (sb_f16) -> stored
;            directly as u8 in XOR-swizzled LDS (zero K dequant)
;       * QK: 8x v_wmma_i32_16x16x16_iu8 (2x peak TOPS) + hoisted q_gsum0/1 +
;            ping-pong VOPD affine scale/bias dequant (only 2 scale folds/128)
;       * V: 1x global_load_b128 (q_u8) + 1x global_load_b32 (sb_f16) ->
;            24-op packed FP16x2 v_pk_fma_f16 dequant + 1-cycle DPP row_xmask:8
;            -> zero-conflict LDS_V_T (48 B row stride)
;       * PV: 8x v_wmma_f32_16x16x16_f16 directly accumulating into F32 O[8..71]
;            (eliminates per-pos P*V_s prep, bias dot products, i32->f32 folds)
;   - All loader offsets (g_q_off, g_v_sb_off, g_k_sb_off, k_st, vt_st, k_sb_st)
;     precomputed once in v1, v100..v105 (zero address math inside far/near loops).
;
; Launch: block_x=192, grid_x=ceil(B/32)*8*192, lds_bytes=12288, vgprs=128
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; v_wmma_i32_16x16x16_iu8 neg_lo:[0,1,0] (A=u8, B=i8)
%macro R4_V_WMMA_I32_16X16X16_U8_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x58000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_WMMA_F32_16X16X16_F16 4
    dd (0xCC404000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_PK_ADD_F16 3
    dd (0xCC0F4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%3) & 0x1FF) << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro

%macro R4_V_PK_FMA_F16_SB 3
    dd (0xCC0E6000 | ((%1) & 0xFF))
    dd (0x08000000 | ((R_VSRC(%3) & 0x1FF) << 18) | ((R_VSRC(%3) & 0x1FF) << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro

%macro R4_V_PACK_B32_F16 3
    dd (0xD7110000 | ((%1) & 0xFF))
    dd ((((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_PK_RTZ_F16_F32 3
    dd (0x5E000000 | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MOV_B32_DPP 3
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0xFFFF) << 8) | ((%2) & 0xFF))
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

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_ADD_F32 6
    dd (0xC9080000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_SUB_F32 6
    dd (0xC94A0000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MAX_NUM_F32 6
    dd (0xCA940000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAMK_F32 7
    dd (0xC8840000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
    dd (%7)
%endmacro

%macro PACK_RNE_F16 4
    R4_V_CVT_F16_F32_E32 %1, R_VSRC(%2)
    R4_V_CVT_F16_F32_E32 %4, R_VSRC(%3)
    R4_V_PACK_B32_F16    %1, R_VSRC(%1), R_VSRC(%4)
%endmacro

; LDS map during loop (10,368 B <= 12,288 B; epilogue reuses 0..12287): (see k_attn_wmma_pf_i8.s)
;   0     .. 2,047 : K_u8[16, 128] (16B XOR swizzle)
;   2,048 .. 2,111 : K_s0[16] F32
;   2,112 .. 2,175 : K_b0[16] F32
;   2,176 .. 2,239 : K_s1[16] F32
;   2,240 .. 2,303 : K_b1[16] F32
;   4,096 .. 10,367: V_T_f16[8, 16, 16] (db stride 784 B, row stride 48 B -> 0 conflicts)
%define LDS_K_U8        0
%define LDS_K_S0        2048
%define LDS_K_B0        2112
%define LDS_K_S1        2176
%define LDS_K_B1        2240
%define LDS_VT_F16      4096

; Quantize 4 floats -> packed i8x4 in dst (Q setup only). Uses s25=0xFF, s41=+127, s42=-127.
%macro QUANT4_I8_PACK 8
    R4_V_MUL_F32_E32     %7, R_VSRC(%2), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 41, %7
    R4_V_MAX_NUM_F32_E32 %7, 42, %7
    R4_V_CVT_I32_F32_E32 %1, R_VSRC(%7)
    R4_V_AND_B32_E32     %1, 25, %1

    R4_V_MUL_F32_E32     %7, R_VSRC(%3), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 41, %7
    R4_V_MAX_NUM_F32_E32 %7, 42, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_AND_B32_E32     %8, 25, %8
    R4_V_LSHLREV_B32_E32 %8, R_IMM(8), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8

    R4_V_MUL_F32_E32     %7, R_VSRC(%4), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 41, %7
    R4_V_MAX_NUM_F32_E32 %7, 42, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_AND_B32_E32     %8, 25, %8
    R4_V_LSHLREV_B32_E32 %8, R_IMM(16), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8

    R4_V_MUL_F32_E32     %7, R_VSRC(%5), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 41, %7
    R4_V_MAX_NUM_F32_E32 %7, 42, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_AND_B32_E32     %8, 25, %8
    R4_V_LSHLREV_B32_E32 %8, R_IMM(24), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8
%endmacro

; Dequantize 4 u8 bytes -> 2 packed FP16x2 VGPRs via 1024+u8 trick + v_pk_fma_f16. (see k_attn_wmma_pf_i8_kv8.s)
; Uses s45=0x64646464, s51=0x04010400, s52=0x04030402, s53=0xE400E400.
%macro DEQUANT4_PACK2_F16_S 6
    R4_V_PERM_B32        %5, 45, R_VSRC(%1), 51
    R4_V_PERM_B32        %6, 45, R_VSRC(%1), 52
    R4_V_PK_ADD_F16      %5, %5, 53
    R4_V_PK_ADD_F16      %6, %6, 53
    R4_V_PK_FMA_F16_SB   %3, %5, %2
    R4_V_PK_FMA_F16_SB   %4, %6, %2
%endmacro

; Interior staggered VOPD rel_bias chunk c (0..3). Preserves v96..v111. (see k_attn_wmma_pf_i8.s)
%macro REL_BIAS_FAST_CHUNK4 1
    %assign _coff ((%1) * 16)
    R4_GLOBAL_LOAD_B128  112, 126, 36, _coff
    R4_V_MOV_B32_E32     124, R_VSRC(127)
    R4_V_ADD_NC_U32_E32  125, 48, 124
    R4_GLOBAL_LOAD_B128  116, 124, 8, _coff
    R4_GLOBAL_LOAD_B128  120, 125, 8, _coff
%assign _rp 0
%rep 4
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    (72 + _rp*2), R_VSRC(112), 116
    R4_V_DUAL_FMAC_F32   (72 + _rp*2), R_VSRC(113), 117, (73 + _rp*2), R_VSRC(112), 120
    R4_V_DUAL_FMAC_F32   (72 + _rp*2), R_VSRC(114), 118, (73 + _rp*2), R_VSRC(113), 121
    R4_V_DUAL_FMAC_F32   (72 + _rp*2), R_VSRC(115), 119, (73 + _rp*2), R_VSRC(114), 122
    R4_V_FMAC_F32_E32    (73 + _rp*2), R_VSRC(115), 123
%if _rp < 3
    R4_V_ADD_NC_U32_E32  124, 48, 125
    R4_V_ADD_NC_U32_E32  125, 48, 124
    R4_GLOBAL_LOAD_B128  116, 124, 8, _coff
    R4_GLOBAL_LOAD_B128  120, 125, 8, _coff
%endif
%assign _rp (_rp + 1)
%endrep
%endmacro

; Compute tile pointers for near-range tile s24 (handles SWA ring-2048): (see k_attn_wmma_pf_i8.s)
;   s[32:33]=K_q, s[34:35]=V_q, s[58:59]=K_sb, s[60:61]=V_sb
%macro COMPUTE_KV_PTRS 0
    R4_S_MOV_B32         19, 24
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%slot_ok
    R4_S_AND_B32         19, 19, 47
%%slot_ok:
    R4_S_LSHL_B32        32, 19, R_IMM(10)
    R4_S_LSHR_B32        33, 19, R_IMM(22)
    R4_S_ADD_CO_U32      34, 14, 32
    R4_S_ADD_CO_CI_U32   35, 15, 33
    R4_S_ADD_CO_U32      32, 12, 32
    R4_S_ADD_CO_CI_U32   33, 13, 33
    R4_S_LSHL_B32        58, 19, R_IMM(6)
    R4_S_LSHR_B32        59, 19, R_IMM(26)
    R4_S_ADD_CO_U32      60, 56, 58
    R4_S_ADD_CO_CI_U32   61, 57, 59
    R4_S_ADD_CO_U32      58, 54, 58
    R4_S_ADD_CO_CI_U32   59, 55, 59
%endmacro

; Full-tile K load -> v106..v111 (1x b128 q_u8 + 1x b64 sb on db==0 lanes, Waves 0..3).
; Uses precomputed v1 (g_q_off), v101 (g_k_sb_off), s62 = 0x01010101 (db==0 mask).
%macro FAR_ISSUE_K_KV8 0
    R4_GLOBAL_LOAD_B128  106, 1, 32, 0
    R4_S_AND_SAVEEXEC_B32 31, 62
    R4_GLOBAL_LOAD_B64   110, 101, 58, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
%endmacro

; Full-tile V load -> v106..v110 (1x b128 q_u8 + 1x b32 sb_f16, Waves 0..3).
; Uses precomputed v1 (g_q_off) and v100 (g_v_sb_off).
%macro FAR_ISSUE_V_KV8 0
    R4_GLOBAL_LOAD_B128  106, 1,   34, 0
    R4_GLOBAL_LOAD_B32   110, 100, 60, 0
%endmacro

; Partial-safe K load -> v106..v111 (Waves 0..3).
%macro NEAR_ISSUE_K_KV8 0
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      27, 19
    R4_S_CBRANCH_SCC0    %%kpart
    FAR_ISSUE_K_KV8
    R4_S_BRANCH          %%kdone
%%kpart:
%assign _z 106
%rep 6
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep
    R4_V_LSHRREV_B32_E32 112, R_IMM(3), 0
    R4_V_ADD_NC_U32_E32  112, 24, 112
    R4_V_CMP_GE_U32_E32  27, 112
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_GLOBAL_LOAD_B128  106, 1, 32, 0
    R4_V_AND_B32_E32     112, R_IMM(7), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 112
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_GLOBAL_LOAD_B64   110, 101, 58, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
%%kdone:
%endmacro

; Partial-safe V load -> v106..v110 (Waves 0..3).
%macro NEAR_ISSUE_V_KV8 0
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      27, 19
    R4_S_CBRANCH_SCC0    %%vpart
    FAR_ISSUE_V_KV8
    R4_S_BRANCH          %%vdone
%%vpart:
%assign _z 106
%rep 5
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep
    R4_V_LSHRREV_B32_E32 112, R_IMM(3), 0
    R4_V_ADD_NC_U32_E32  112, 24, 112
    R4_V_CMP_GE_U32_E32  27, 112
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    FAR_ISSUE_V_KV8
    R4_S_MOV_B32         S_EXEC_LO, 31
%%vdone:
%endmacro

; Stage K_u8 (v106..v109) + K_sb (v110..v111) -> LDS using precomputed v102, v104, s62 (Waves 0..3).
%macro STAGE_K_LDS_COOP 0
    R4_DS_STORE_B128     102, 106, LDS_K_U8
    R4_S_AND_SAVEEXEC_B32 31, 62
    R4_V_CVT_F32_F16_E32 112, R_VSRC(110)
    R4_V_LSHRREV_B32_E32 113, R_IMM(16), 110
    R4_V_CVT_F32_F16_E32 113, R_VSRC(113)
    R4_V_CVT_F32_F16_E32 114, R_VSRC(111)
    R4_V_LSHRREV_B32_E32 115, R_IMM(16), 111
    R4_V_CVT_F32_F16_E32 115, R_VSRC(115)
    R4_DS_STORE_B32      104, 112, LDS_K_S0
    R4_DS_STORE_B32      104, 113, LDS_K_B0
    R4_DS_STORE_B32      104, 114, LDS_K_S1
    R4_DS_STORE_B32      104, 115, LDS_K_B1
    R4_S_MOV_B32         S_EXEC_LO, 31
%endmacro

; Stage V_T_f16 from KV8 in v106..v110 -> 24-op packed FP16x2 dequant + 1-cycle DPP row_xmask:8 (see k_attn_wmma_pf_i8.s)
; -> 8x ds_store_b32 into zero-conflict LDS_V_T via precomputed v103, s63 (Waves 0..3).
; Preserves v72..v79 and v100..v105. Uses v112..v127.
%macro STAGE_VT_F16_COOP 0
    DEQUANT4_PACK2_F16_S 106, 110, 120, 121, 112, 113
    DEQUANT4_PACK2_F16_S 107, 110, 122, 123, 112, 113
    DEQUANT4_PACK2_F16_S 108, 110, 124, 125, 112, 113
    DEQUANT4_PACK2_F16_S 109, 110, 126, 127, 112, 113

    R4_S_MOV_B32         S_VCC_LO, 63               ; VCC = even_p (0x00FF00FF)
    R4_V_CNDMASK_B32_E32 112, R_VSRC(120), 124
    R4_V_CNDMASK_B32_E32 113, R_VSRC(121), 125
    R4_V_CNDMASK_B32_E32 114, R_VSRC(122), 126
    R4_V_CNDMASK_B32_E32 115, R_VSRC(123), 127
    R4_V_MOV_B32_DPP     112, 112, 0x0168           ; row_xmask:8 (pos 2p <-> 2p+1)
    R4_V_MOV_B32_DPP     113, 113, 0x0168
    R4_V_MOV_B32_DPP     114, 114, 0x0168
    R4_V_MOV_B32_DPP     115, 115, 0x0168
    R4_V_CNDMASK_B32_E32 120, R_VSRC(112), 120      ; pos0
    R4_V_CNDMASK_B32_E32 121, R_VSRC(113), 121
    R4_V_CNDMASK_B32_E32 122, R_VSRC(114), 122
    R4_V_CNDMASK_B32_E32 123, R_VSRC(115), 123
    R4_V_CNDMASK_B32_E32 124, R_VSRC(124), 112      ; pos1
    R4_V_CNDMASK_B32_E32 125, R_VSRC(125), 113
    R4_V_CNDMASK_B32_E32 126, R_VSRC(126), 114
    R4_V_CNDMASK_B32_E32 127, R_VSRC(127), 115

    R4_V_PERM_B32        112, R_VSRC(124), R_VSRC(120), 43
    R4_V_PERM_B32        113, R_VSRC(124), R_VSRC(120), 44
    R4_V_PERM_B32        114, R_VSRC(125), R_VSRC(121), 43
    R4_V_PERM_B32        115, R_VSRC(125), R_VSRC(121), 44
    R4_DS_STORE_B32      103, 112, (0 * 48)
    R4_DS_STORE_B32      103, 113, (1 * 48)
    R4_DS_STORE_B32      103, 114, (2 * 48)
    R4_DS_STORE_B32      103, 115, (3 * 48)

    R4_V_PERM_B32        116, R_VSRC(126), R_VSRC(122), 43
    R4_V_PERM_B32        117, R_VSRC(126), R_VSRC(122), 44
    R4_V_PERM_B32        118, R_VSRC(127), R_VSRC(123), 43
    R4_V_PERM_B32        119, R_VSRC(127), R_VSRC(123), 44
    R4_DS_STORE_B32      103, 116, (4 * 48)
    R4_DS_STORE_B32      103, 117, (5 * 48)
    R4_DS_STORE_B32      103, 118, (6 * 48)
    R4_DS_STORE_B32      103, 119, (7 * 48)
%endmacro

; 8x ping-pong INT8 QK WMMA (u8 x i8) + ping-pong VOPD affine dequantize -> v72..v79. (see k_attn_wmma_pf_i8_kv8.s)
; Preserves v96..v111 (q_scale/gsum, precomputed addrs, in-flight V[t]). Uses v112..v127.
; Uses precomputed v105 = half * 32.
%macro QK_I8_WMMA_AND_DEQUANT 0
    R4_DS_LOAD_B64       120, 2, 0                  ; db=0
    R4_DS_LOAD_B64       122, 7, 0                  ; db=1
    R4_V_XOR_B32_E32     2, R_IMM(32), 2
    R4_V_XOR_B32_E32     7, R_IMM(32), 7

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_I8 72, R_VSRC(120), R_VSRC(80), R_IMM(0)
    R4_DS_LOAD_B64       120, 2, 0                  ; db=2

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_I8 72, R_VSRC(122), R_VSRC(82), R_VSRC(72)
    R4_DS_LOAD_B64       122, 7, 0                  ; db=3

    R4_V_XOR_B32_E32     2, R_IMM(32), 2
    R4_V_XOR_B32_E32     7, R_IMM(32), 7
    R4_V_XOR_B32_E32     2, R_IMM(64), 2
    R4_V_XOR_B32_E32     7, R_IMM(64), 7

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_I8 72, R_VSRC(120), R_VSRC(84), R_VSRC(72)
    R4_DS_LOAD_B64       120, 2, 0                  ; db=4

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_I8 72, R_VSRC(122), R_VSRC(86), R_VSRC(72)
    R4_DS_LOAD_B64       122, 7, 0                  ; db=5

    R4_V_XOR_B32_E32     2, R_IMM(32), 2
    R4_V_XOR_B32_E32     7, R_IMM(32), 7

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_I8 112, R_VSRC(120), R_VSRC(88), R_IMM(0)
    R4_DS_LOAD_B64       120, 2, 0                  ; db=6

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_I8 112, R_VSRC(122), R_VSRC(90), R_VSRC(112)
    R4_DS_LOAD_B64       122, 7, 0                  ; db=7

    R4_V_XOR_B32_E32     2, R_IMM(32), 2
    R4_V_XOR_B32_E32     7, R_IMM(32), 7
    R4_V_XOR_B32_E32     2, R_IMM(64), 2
    R4_V_XOR_B32_E32     7, R_IMM(64), 7

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_I8 112, R_VSRC(120), R_VSRC(92), R_VSRC(112)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_U8_I8 112, R_VSRC(122), R_VSRC(94), R_VSRC(112)

    ; Ping-pong VOPD affine dequant: single q_scale in v96 (bank 0) & v97 (bank 1),
    ; q_gsum0 in v98 (bank 2), q_gsum1 in v99 (bank 3), v105 = half * 32.
    ; S = q_scale * (S0*K_s0 + S1*K_s1) + q_gsum0*K_b0 + q_gsum1*K_b1
    R4_DS_LOAD_B128      120, 105, (LDS_K_S0 + 0)
    R4_DS_LOAD_B128      124, 105, (LDS_K_S0 + 16)
%assign _sr 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _sr),  R_VSRC(72 + _sr)
    R4_V_CVT_F32_I32_E32 (112 + _sr), R_VSRC(112 + _sr)
%assign _sr (_sr + 1)
%endrep

    ; S = S0 * K_s0
    R4_S_WAIT_DSCNT      1
    R4_V_DUAL_MUL_F32    72, R_VSRC(120), 72, 73, R_VSRC(121), 73
    R4_V_DUAL_MUL_F32    74, R_VSRC(122), 74, 75, R_VSRC(123), 75
    R4_DS_LOAD_B128      120, 105, (LDS_K_S1 + 0)

    R4_S_WAIT_DSCNT      1
    R4_V_DUAL_MUL_F32    76, R_VSRC(124), 76, 77, R_VSRC(125), 77
    R4_V_DUAL_MUL_F32    78, R_VSRC(126), 78, 79, R_VSRC(127), 79
    R4_DS_LOAD_B128      124, 105, (LDS_K_S1 + 16)

    ; S = q_scale * (S + S1 * K_s1); prefetch K_b0 behind q_scale muls
    R4_S_WAIT_DSCNT      1
    R4_V_DUAL_FMAC_F32   72, R_VSRC(112), 120, 73, R_VSRC(113), 121
    R4_V_DUAL_FMAC_F32   74, R_VSRC(114), 122, 75, R_VSRC(115), 123
    R4_DS_LOAD_B128      120, 105, (LDS_K_B0 + 0)
    R4_V_DUAL_MUL_F32    72, R_VSRC(96),  72,  73, R_VSRC(97),  73
    R4_V_DUAL_MUL_F32    74, R_VSRC(96),  74,  75, R_VSRC(97),  75

    R4_S_WAIT_DSCNT      1
    R4_V_DUAL_FMAC_F32   76, R_VSRC(116), 124, 77, R_VSRC(117), 125
    R4_V_DUAL_FMAC_F32   78, R_VSRC(118), 126, 79, R_VSRC(119), 127
    R4_DS_LOAD_B128      124, 105, (LDS_K_B0 + 16)
    R4_V_DUAL_MUL_F32    76, R_VSRC(96),  76,  77, R_VSRC(97),  77
    R4_V_DUAL_MUL_F32    78, R_VSRC(96),  78,  79, R_VSRC(97),  79

    ; S += q_gsum0 * K_b0 (v98 bank 2, v113 bank 1)
    R4_V_MOV_B32_E32     113, R_VSRC(98)
    R4_S_WAIT_DSCNT      1
    R4_V_DUAL_FMAC_F32   72, R_VSRC(98), 120, 73, R_VSRC(113), 121
    R4_V_DUAL_FMAC_F32   74, R_VSRC(98), 122, 75, R_VSRC(113), 123
    R4_DS_LOAD_B128      120, 105, (LDS_K_B1 + 0)

    R4_S_WAIT_DSCNT      1
    R4_V_DUAL_FMAC_F32   76, R_VSRC(98), 124, 77, R_VSRC(113), 125
    R4_V_DUAL_FMAC_F32   78, R_VSRC(98), 126, 79, R_VSRC(113), 127
    R4_DS_LOAD_B128      124, 105, (LDS_K_B1 + 16)

    ; S += q_gsum1 * K_b1 (v112 bank 0, v99 bank 3)
    R4_V_MOV_B32_E32     112, R_VSRC(99)
    R4_S_WAIT_DSCNT      1
    R4_V_DUAL_FMAC_F32   72, R_VSRC(112), 120, 73, R_VSRC(99), 121
    R4_V_DUAL_FMAC_F32   74, R_VSRC(112), 122, 75, R_VSRC(99), 123

    R4_S_WAIT_DSCNT      0
    R4_V_DUAL_FMAC_F32   76, R_VSRC(112), 124, 77, R_VSRC(99), 125
    R4_V_DUAL_FMAC_F32   78, R_VSRC(112), 126, 79, R_VSRC(99), 127
%endmacro

; Base-2 skip-rescale online softmax + packed FP16 P -> v72..v75. (see k_attn_wmma_pf.s)
; Preserves v96..v111 (including in-flight K[t+1]). Uses v120..v125.
%macro ONLINE_SOFTMAX_F16_SKIP 0
    R4_V_DUAL_MAX_NUM_F32 120, R_VSRC(72), 73, 121, R_VSRC(74), 75
    R4_V_DUAL_MAX_NUM_F32 122, R_VSRC(76), 77, 123, R_VSRC(78), 79
    R4_V_DUAL_MAX_NUM_F32 120, R_VSRC(120), 121, 123, R_VSRC(122), 123
    R4_V_MAX_NUM_F32_E32 120, R_VSRC(120), 123
    R4_DS_BPERMUTE_B32   121, 4, 120
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 120, R_VSRC(120), 121

    R4_V_CMP_GT_F32_E32  R_VSRC(120), 5
    R4_S_CBRANCH_VCCZ    %%sm_no_resc

    R4_V_MAX_NUM_F32_E32 121, R_VSRC(5), 120
    R4_V_SUB_F32_E32     122, R_VSRC(5), 121
    R4_V_MUL_F32_E32     122, 50, 122
    R4_V_EXP_F32_E32     122, R_VSRC(122)
    R4_V_MOV_B32_E32     5, R_VSRC(121)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 122
    R4_V_MOV_B32_E32     123, R_VSRC(122)
%assign _or 8
%rep 32
    R4_V_DUAL_MUL_F32    _or, R_VSRC(122), _or, (_or + 1), R_VSRC(123), (_or + 1)
%assign _or (_or + 2)
%endrep

%%sm_no_resc:
    R4_V_MUL_F32_LIT     124, 0xBFB8AA3B, 5
    R4_V_MOV_B32_E32     125, R_VSRC(124)
    R4_V_DUAL_FMAMK_F32  72, R_VSRC(72), 124, 73, R_VSRC(73), 125, 0x3FB8AA3B
    R4_V_DUAL_FMAMK_F32  74, R_VSRC(74), 124, 75, R_VSRC(75), 125, 0x3FB8AA3B
    R4_V_DUAL_FMAMK_F32  76, R_VSRC(76), 124, 77, R_VSRC(77), 125, 0x3FB8AA3B
    R4_V_DUAL_FMAMK_F32  78, R_VSRC(78), 124, 79, R_VSRC(79), 125, 0x3FB8AA3B
%assign _er 72
%rep 8
    R4_V_EXP_F32_E32     _er, R_VSRC(_er)
%assign _er (_er + 1)
%endrep

    R4_V_DUAL_ADD_F32    120, R_VSRC(72), 73, 121, R_VSRC(74), 75
    R4_V_DUAL_ADD_F32    122, R_VSRC(76), 77, 123, R_VSRC(78), 79
    R4_V_DUAL_ADD_F32    120, R_VSRC(120), 121, 123, R_VSRC(122), 123
    R4_V_ADD_F32_E32     120, R_VSRC(120), 123
    R4_DS_BPERMUTE_B32   121, 4, 120
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     120, R_VSRC(120), 121
    R4_V_ADD_F32_E32     6, R_VSRC(6), 120

    R4_V_CVT_PK_RTZ_F16_F32 72, R_VSRC(72), 73
    R4_V_CVT_PK_RTZ_F16_F32 73, R_VSRC(74), 75
    R4_V_CVT_PK_RTZ_F16_F32 74, R_VSRC(76), 77
    R4_V_CVT_PK_RTZ_F16_F32 75, R_VSRC(78), 79
%endmacro

; 8x ping-pong FP16 PV WMMA directly accumulating into F32 O[8..71].
; Preserves v96..v111 (in-flight K[t+1]). Uses v120..v127.
%macro WMMA_PV_FP16_PIPELINED 0
    R4_DS_LOAD_B128      120, 3, (0 * 784)
    R4_DS_LOAD_B128      124, 3, (1 * 784)
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 8,  R_VSRC(120), R_VSRC(72), R_VSRC(8)
    R4_DS_LOAD_B128      120, 3, (2 * 784)
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 16, R_VSRC(124), R_VSRC(72), R_VSRC(16)
    R4_DS_LOAD_B128      124, 3, (3 * 784)
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 24, R_VSRC(120), R_VSRC(72), R_VSRC(24)
    R4_DS_LOAD_B128      120, 3, (4 * 784)
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 32, R_VSRC(124), R_VSRC(72), R_VSRC(32)
    R4_DS_LOAD_B128      124, 3, (5 * 784)
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 40, R_VSRC(120), R_VSRC(72), R_VSRC(40)
    R4_DS_LOAD_B128      120, 3, (6 * 784)
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 48, R_VSRC(124), R_VSRC(72), R_VSRC(48)
    R4_DS_LOAD_B128      124, 3, (7 * 784)
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 56, R_VSRC(120), R_VSRC(72), R_VSRC(56)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_F32_16X16X16_F16 64, R_VSRC(124), R_VSRC(72), R_VSRC(64)
%endmacro

RDNA4_KERNEL_DESC 256, 64, 12288, 128, 0, 0x80
times (256 - 64) db 0

    ; Load kernargs (64B)
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         53, 19                     ; s53 = kv_cap (temp until KV8 ptrs computed)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    ; Decompose tgid: kvh = tgid & 7 (s20), q0_wg = (tgid >> 3) * 32 (s2)
    R4_S_AND_B32         20, 2, R_IMM(7)
    R4_S_LSHR_B32        2, 2, R_IMM(3)
    R4_S_LSHL_B32        2, 2, R_IMM(5)

    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC0    .exit

    ; wg_n_q = min(32, B - q0_wg) -> s44
    R4_S_SUB_CO_U32      44, 16, 2
    R4_S_CMP_LT_U32      44, R_IMM(32)
    R4_S_CBRANCH_SCC1    .wgnq_ok
    R4_S_MOV_B32         44, R_IMM(32)
.wgnq_ok:

    ; wave_id = tid >> 5 (0..5) -> s21; q_sub -> s45; h = kvh*3 + g -> s22
    R4_V_LSHRREV_B32_E32 112, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 21, 112
    R4_S_MOV_B32         45, R_IMM(0)
    R4_S_MOV_B32         22, 21
    R4_S_CMP_LT_U32      21, R_IMM(3)
    R4_S_CBRANCH_SCC1    .qsub_ok
    R4_S_MOV_B32         45, R_IMM(1)
    R4_S_SUB_CO_U32      22, 21, R_IMM(3)
.qsub_ok:
    R4_S_MUL_I32         19, 20, R_IMM(3)
    R4_S_ADD_CO_U32      22, 19, 22

    ; WG-wide q_pos range
    R4_S_ADD_CO_U32      26, 17, 2
    R4_S_ADD_CO_U32      27, 26, 44
    R4_S_SUB_CO_U32      27, 27, R_IMM(1)

    ; Per-wave q0_w -> s2; sub_n_q -> s23; q_pos_min_w -> s49
    R4_S_LSHL_B32        19, 45, R_IMM(4)
    R4_S_ADD_CO_U32      2, 2, 19
    R4_S_MOV_B32         23, R_IMM(0)
    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC0    .subnq_ok
    R4_S_SUB_CO_U32      23, 16, 2
    R4_S_CMP_LT_U32      23, R_IMM(16)
    R4_S_CBRANCH_SCC1    .subnq_ok
    R4_S_MOV_B32         23, R_IMM(16)
.subnq_ok:
    R4_S_ADD_CO_U32      49, 17, 2

    ; Offset out_q8 += q0_w * 3840
    R4_S_MOV_B32_LIT     19, 3840
    R4_S_MUL_I32         32, 2, 19
    R4_S_MUL_HI_U32      33, 2, 19
    R4_S_ADD_CO_U32      4, 4, 32
    R4_S_ADD_CO_CI_U32   5, 5, 33

    ; Offset qrgkv += q0_w * 34304
    R4_S_MOV_B32_LIT     19, 34304
    R4_S_MUL_I32         32, 2, 19
    R4_S_MUL_HI_U32      33, 2, 19
    R4_S_ADD_CO_U32      6, 6, 32
    R4_S_ADD_CO_CI_U32   7, 7, 33

    ; s_r_base (s[36:37]) = qrgkv + 12288 + h * 64
    R4_S_MOV_B32_LIT     19, 12288
    R4_S_LSHL_B32        32, 22, R_IMM(6)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      36, 6, 19
    R4_S_ADD_CO_CI_U32   37, 7, R_IMM(0)

    ; s_gate_base (s[38:39]) = qrgkv + 13824 + h * 512
    R4_S_MOV_B32_LIT     19, 13824
    R4_S_LSHL_B32        32, 22, R_IMM(9)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      38, 6, 19
    R4_S_ADD_CO_CI_U32   39, 7, R_IMM(0)

    ; Offset sinks_f32 += q0_w * 96 + h * 4
    R4_S_MOV_B32_LIT     19, 96
    R4_S_MUL_I32         32, 2, 19
    R4_S_LSHL_B32        19, 22, R_IMM(2)
    R4_S_ADD_CO_U32      32, 32, 19
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Compute KV8 base pointers (64-bit safe at 1M ctx)
    R4_S_LSHL_B32        32, 53, R_IMM(10)
    R4_S_LSHR_B32        33, 53, R_IMM(22)
    R4_S_LSHL_B32        19, 20, R_IMM(3)
    R4_S_ADD_CO_U32      32, 32, 19
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      54, 12, 32
    R4_S_ADD_CO_CI_U32   55, 13, 33
    R4_S_ADD_CO_U32      56, 14, 32
    R4_S_ADD_CO_CI_U32   57, 15, 33

    R4_S_LSHL_B32        19, 20, R_IMM(7)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 19
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Q-setup & loop constants (s51..s53 set after Q setup; s40..s42 used in Q setup)
    R4_S_MOV_B32_LIT     25, 0xFF
    R4_S_MOV_B32_LIT     29, 0xF1000000
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     41, 0x42FE0000
    R4_S_MOV_B32_LIT     42, 0xC2FE0000
    R4_S_MOV_B32_LIT     43, 0x05040100             ; v_perm V_T pair lo
    R4_S_MOV_B32_LIT     44, 0x07060302             ; v_perm V_T pair hi
    R4_S_MOV_B32_LIT     45, 0x64646464             ; FP16 1024+u8 high bytes
    R4_S_MOV_B32_LIT     46, 1024
    R4_S_MOV_B32_LIT     47, 2047
    R4_S_MOV_B32_LIT     48, 0xFFFFFFC0
    R4_S_MOV_B32_LIT     50, 0x3FB8AA3B
    R4_S_MOV_B32_LIT     51, 0x04010400             ; v_perm u8[0,1] -> f16x2
    R4_S_MOV_B32_LIT     52, 0x04030402             ; v_perm u8[2,3] -> f16x2
    R4_S_MOV_B32_LIT     53, 0xE400E400             ; f16x2(-1024.0, -1024.0)
    R4_S_MOV_B32_LIT     62, 0x01010101             ; db == 0 lane mask
    R4_S_MOV_B32_LIT     63, 0x00FF00FF             ; even_p lane mask ((tid & 8) == 0)

    ; Per-lane constants: v1 = col (0..15), v113 = half (0..1), v4 = (lane ^ 16) * 4
    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_AND_B32_E32     1, R_IMM(15), 112
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 112
    R4_V_XOR_B32_E32     4, R_IMM(16), 112
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4

    R4_V_CMP_GT_U32_E32  23, 1
    R4_S_MOV_B32         28, S_VCC_LO

    ; Load sink[q0_w + col, h] -> v5 (m_run); l_run (v6) = 1.0f
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_S_MOV_B32_LIT     19, 96
    R4_V_MUL_LO_U32      114, R_VSRC(1), 19
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B32   5, 114, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_V_MOV_B32_E32     6, R_F1

    ; =========================================================================
    ; Load Q[q0_w + col, h, 0..127] -> per-group Q_i8 (v80..v95), q_scale0/1 (v96..97), q_gsum0/1 (v98..99)
    ; =========================================================================
    R4_S_LSHL_B32        19, 22, R_IMM(9)
    R4_S_ADD_CO_U32      32, 6, 19
    R4_S_ADD_CO_CI_U32   33, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     19, 34304
    R4_V_MUL_LO_U32      72, R_VSRC(1), 19
    R4_V_LSHLREV_B32_E32 73, R_IMM(5), 113
    R4_V_ADD_NC_U32_E32  72, R_VSRC(72), 73

    ; Pass 1a: Group 0 (db=0..3) maxabs -> v96, sum -> v98
    R4_V_MOV_B32_E32     96, R_IMM(0)
    R4_V_MOV_B32_E32     98, R_IMM(0)
    R4_V_MOV_B32_E32     74, R_VSRC(72)
    R4_S_MOV_B32         30, R_IMM(0)
.q_g0_lp:
%assign _z 112
%rep 8
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B128  112, 74, 32, 0
    R4_GLOBAL_LOAD_B128  116, 74, 32, 16
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
%assign _qi 112
%rep 8
    R4_V_ADD_F32_E32     98, R_VSRC(98), _qi
    R4_V_AND_B32_E32     _qi, 40, _qi
    R4_V_MAX_NUM_F32_E32 96, R_VSRC(96), _qi
%assign _qi (_qi + 1)
%endrep
    R4_V_ADD_NC_U32_E32  74, R_IMM(64), 74
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, R_IMM(4)
    R4_S_CBRANCH_SCC1    .q_g0_lp

    R4_DS_BPERMUTE_B32   112, 4, 96
    R4_DS_BPERMUTE_B32   113, 4, 98
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 96, R_VSRC(96), 112
    R4_V_ADD_F32_E32     98, R_VSRC(98), 113

    ; Pass 1b: Group 1 (db=4..7) maxabs -> v97, sum -> v99
    R4_V_MOV_B32_E32     97, R_IMM(0)
    R4_V_MOV_B32_E32     99, R_IMM(0)
    R4_S_MOV_B32         30, R_IMM(0)
.q_g1_lp:
%assign _z 112
%rep 8
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B128  112, 74, 32, 0
    R4_GLOBAL_LOAD_B128  116, 74, 32, 16
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
%assign _qi 112
%rep 8
    R4_V_ADD_F32_E32     99, R_VSRC(99), _qi
    R4_V_AND_B32_E32     _qi, 40, _qi
    R4_V_MAX_NUM_F32_E32 97, R_VSRC(97), _qi
%assign _qi (_qi + 1)
%endrep
    R4_V_ADD_NC_U32_E32  74, R_IMM(64), 74
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, R_IMM(4)
    R4_S_CBRANCH_SCC1    .q_g1_lp

    R4_DS_BPERMUTE_B32   112, 4, 97
    R4_DS_BPERMUTE_B32   113, 4, 99
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 97, R_VSRC(97), 112
    R4_V_ADD_F32_E32     99, R_VSRC(99), 113

    R4_V_MAX_NUM_F32_E32 96, R_VSRC(96), 97         ; single maxabs across all 128 dims
    R4_V_RCP_F32_E32     75, R_VSRC(96)
    R4_V_MUL_F32_E32     75, 41, 75
    R4_V_CMP_LT_F32_E32  R_IMM(0), 96
    R4_V_CNDMASK_B32_E32 75, R_IMM(0), 75

    R4_V_MUL_F32_LIT     96, 0x3A3671D7, 96         ; q_scale (bank 0)
    R4_V_MOV_B32_E32     97, R_VSRC(96)             ; q_scale copy (bank 1)
    R4_V_MUL_F32_LIT     98, 0x3DB504F3, 98
    R4_V_MUL_F32_LIT     99, 0x3DB504F3, 99

%assign _db 0
%rep 8
%assign _z 112
%rep 8
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B128  112, 72, 32, (_db * 64 + 0)
    R4_GLOBAL_LOAD_B128  116, 72, 32, (_db * 64 + 16)
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
    QUANT4_I8_PACK       (80 + _db * 2 + 0), 112, 113, 114, 115, 75, 73, 74
    QUANT4_I8_PACK       (80 + _db * 2 + 1), 116, 117, 118, 119, 75, 73, 74
%assign _db (_db + 1)
%endrep

    ; Precompute LDS read addresses:
    ;   v2   = K_u8 rd db=0: col*128 + (col & 7)*16 + half*8
    ;   v7   = v2 ^ 16
    ;   v3   = V_T_f16 rd db=0: 4096 + col*48 + half*16 (db step = 784 B)
    ;   v105 = half * 32 (LDS_K_S/B read addr)
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 105, R_IMM(1), 112         ; v105 = half * 32
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112         ; half (0 or 1)
    R4_V_LSHLREV_B32_E32 115, R_IMM(3), 112         ; half * 8
    R4_V_AND_B32_E32     113, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 114, R_IMM(7), 1

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 113
    R4_V_ADD_NC_U32_E32  2, R_VSRC(114), 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 115
    R4_V_XOR_B32_E32     7, R_IMM(16), 2

    R4_S_MOV_B32_LIT     19, 48
    R4_V_MUL_LO_U32      3, R_VSRC(1), 19
    R4_V_LSHLREV_B32_E32 113, R_IMM(4), 112         ; half * 16
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113
    R4_V_MOV_B32_LIT     114, LDS_VT_F16
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 114

    ; Precompute ALL cooperative loader offsets ONCE (v1, v100..v104; never clobbered in loop): (see k_attn_wmma_pf_i8.s)
    ;   pos = tid >> 3 (0..15), db = tid & 7 (0..7)
    R4_V_LSHRREV_B32_E32 113, R_IMM(3), 0           ; pos
    R4_V_AND_B32_E32     114, R_IMM(7), 0           ; db
    R4_V_LSHLREV_B32_E32 1, R_IMM(10), 113          ; pos * 1024
    R4_V_LSHLREV_B32_E32 115, R_IMM(4), 114         ; db * 16
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 115          ; v1 = g_q_off (pos*1024 + db*16)

    R4_V_LSHLREV_B32_E32 101, R_IMM(6), 113         ; v101 = g_k_sb_off = pos * 64
    R4_V_AND_B32_E32     115, R_IMM(4), 0           ; g * 4
    R4_V_ADD_NC_U32_E32  100, R_VSRC(101), 115      ; v100 = g_v_sb_off = pos*64 + g*4

    R4_V_AND_B32_E32     115, R_IMM(7), 113         ; pos & 7
    R4_V_XOR_B32_E32     115, R_VSRC(115), 114      ; (pos & 7) ^ db
    R4_V_LSHLREV_B32_E32 115, R_IMM(4), 115
    R4_V_LSHLREV_B32_E32 102, R_IMM(7), 113         ; pos * 128
    R4_V_ADD_NC_U32_E32  102, R_VSRC(102), 115      ; v102 = k_st_addr

    R4_V_LSHLREV_B32_E32 104, R_IMM(2), 113         ; v104 = k_sb_st_addr = pos * 4

    R4_S_MOV_B32_LIT     19, 784
    R4_V_MUL_LO_U32      103, R_VSRC(114), 19       ; db * 784
    R4_V_AND_B32_E32     115, R_IMM(1), 113         ; odd_p
    R4_S_MOV_B32_LIT     19, 384
    R4_V_MUL_LO_U32      115, R_VSRC(115), 19       ; odd_p * 384
    R4_V_ADD_NC_U32_E32  103, R_VSRC(103), 115
    R4_V_LSHRREV_B32_E32 115, R_IMM(1), 113         ; p = pos >> 1
    R4_V_LSHLREV_B32_E32 115, R_IMM(2), 115         ; p * 4
    R4_V_ADD_NC_U32_E32  103, R_VSRC(103), 115
    R4_V_MOV_B32_LIT     115, LDS_VT_F16
    R4_V_ADD_NC_U32_E32  103, R_VSRC(103), 115      ; v103 = vt_st_addr

    ; Zero O[0..63] = v[8..71]
%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; k_base (s24)
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .kstart_done
    R4_S_CMP_GE_U32      26, 46
    R4_S_CBRANCH_SCC0    .kstart_done
    R4_S_MOV_B32_LIT     19, 1023
    R4_S_SUB_CO_U32      24, 26, 19
    R4_S_LSHR_B32        24, 24, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)
.kstart_done:

    ; =========================================================================
    ; PHASE 1: Zero-Branch Software-Pipelined Far-Range Loop (dist >= 1024) (see k_attn_wmma_pf_i8.s)
    ; =========================================================================
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC0    .near_enter
    R4_S_MOV_B32_LIT     19, 1039
    R4_S_CMP_GE_U32      26, 19
    R4_S_CBRANCH_SCC0    .near_enter

    R4_S_MOV_B32_LIT     19, 1023
    R4_S_SUB_CO_U32      25, 26, 19
    R4_S_LSHR_B32        25, 25, R_IMM(4)
    R4_S_LSHL_B32        25, 25, R_IMM(4)

    R4_S_MOV_B32         32, 12
    R4_S_MOV_B32         33, 13
    R4_S_MOV_B32         34, 14
    R4_S_MOV_B32         35, 15
    R4_S_MOV_B32         58, 54
    R4_S_MOV_B32         59, 55
    R4_S_MOV_B32         60, 56
    R4_S_MOV_B32         61, 57
    R4_S_MOV_B32_LIT     30, 16384

    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .far_pro_bar
    FAR_ISSUE_K_KV8
    R4_S_WAIT_LOADCNT    0
    STAGE_K_LDS_COOP
    FAR_ISSUE_V_KV8
    R4_S_WAIT_DSCNT      0
.far_pro_bar:
    R4_S_BARRIER
    R4_S_ADD_CO_U32      32, 32, 30
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 30
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      58, 58, 46
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
    R4_S_ADD_CO_U32      60, 60, 46
    R4_S_ADD_CO_CI_U32   61, 61, R_IMM(0)

.far_loop:
    QK_I8_WMMA_AND_DEQUANT

    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .far_sm
    R4_S_WAIT_LOADCNT    0
    STAGE_VT_F16_COOP
    R4_S_CMP_LT_U32      24, 25
    R4_S_CBRANCH_SCC0    .far_sm
    FAR_ISSUE_K_KV8
    R4_S_ADD_CO_U32      32, 32, 30
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      58, 58, 46
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)

.far_sm:
    ONLINE_SOFTMAX_F16_SKIP

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    WMMA_PV_FP16_PIPELINED

    R4_S_CMP_LT_U32      24, 25
    R4_S_CBRANCH_SCC0    .near_enter

    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .far_bar2
    R4_S_WAIT_LOADCNT    0
    STAGE_K_LDS_COOP
    FAR_ISSUE_V_KV8
    R4_S_ADD_CO_U32      34, 34, 30
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      60, 60, 46
    R4_S_ADD_CO_CI_U32   61, 61, R_IMM(0)
    R4_S_WAIT_DSCNT      0
.far_bar2:
    R4_S_BARRIER
    R4_S_BRANCH          .far_loop

    ; =========================================================================
    ; PHASE 2: 2-Barrier Near-Range & Boundary KV Loop (see k_attn_wmma_pf_i8.s)
    ; =========================================================================
.near_enter:
    R4_S_CMP_GE_U32      27, 24
    R4_S_CBRANCH_SCC0    .epilogue

    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .near_pro_bar
    COMPUTE_KV_PTRS
    NEAR_ISSUE_K_KV8
    R4_S_WAIT_LOADCNT    0
    STAGE_K_LDS_COOP
    NEAR_ISSUE_V_KV8
    R4_S_WAIT_DSCNT      0
.near_pro_bar:
    R4_S_BARRIER

.near_loop:
    QK_I8_WMMA_AND_DEQUANT

    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .rel_chk
    R4_S_WAIT_LOADCNT    0
    STAGE_VT_F16_COOP

.rel_chk:
    R4_S_MOV_B32_LIT     19, 1039
    R4_S_ADD_CO_U32      19, 24, 19
    R4_S_CMP_LT_U32      49, 19
    R4_S_CBRANCH_SCC0    .rel_done
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .rel_done

    R4_V_AND_B32_E32     120, R_IMM(15), 0
    R4_S_MOV_B32_LIT     19, 34304
    R4_V_MUL_LO_U32      126, R_VSRC(120), 19
    R4_V_ADD_NC_U32_E32  127, 49, 120
    R4_V_AND_B32_E32     121, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 121, R_IMM(1), 121
    R4_V_ADD_NC_U32_E32  121, 24, 121
    R4_V_SUB_NC_U32_E32  127, R_VSRC(127), 121

    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      49, 19
    R4_S_CBRANCH_SCC0    .rel_guard
    R4_S_ADD_CO_U32      19, 49, 23
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)
    R4_S_SUB_CO_U32      19, 19, 24
    R4_S_CMP_LT_U32      19, 46
    R4_S_CBRANCH_SCC0    .rel_guard

    R4_V_LSHLREV_B32_E32 127, R_IMM(6), 127
    R4_S_AND_SAVEEXEC_B32 31, 28
    REL_BIAS_FAST_CHUNK4 0
    REL_BIAS_FAST_CHUNK4 1
    REL_BIAS_FAST_CHUNK4 2
    REL_BIAS_FAST_CHUNK4 3
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_BRANCH          .rel_done

.rel_guard:
    R4_S_MOV_B32         30, R_IMM(0)
.rel_g_lp:
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     115, R_IMM(0)
    R4_V_ADD_NC_U32_E32  122, 30, 126
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B128  112, 122, 36, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
    R4_V_MOV_B32_E32     120, R_VSRC(127)
%assign _rr 0
%rep 8
    R4_V_CMP_GT_U32_E32  46, 120
    R4_S_AND_B32         19, S_VCC_LO, 28
    R4_S_AND_SAVEEXEC_B32 31, 19
    R4_S_CBRANCH_EXECZ   .rg_sk_%[_rr]
    R4_V_LSHLREV_B32_E32 121, R_IMM(6), 120
    R4_V_ADD_NC_U32_E32  121, 30, 121
    R4_GLOBAL_LOAD_B128  116, 121, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    (72 + _rr), R_VSRC(112), 116
    R4_V_FMAC_F32_E32    (72 + _rr), R_VSRC(113), 117
    R4_V_FMAC_F32_E32    (72 + _rr), R_VSRC(114), 118
    R4_V_FMAC_F32_E32    (72 + _rr), R_VSRC(115), 119
.rg_sk_%[_rr]:
    R4_S_MOV_B32         S_EXEC_LO, 31
%if _rr < 7
    R4_V_ADD_NC_U32_E32  120, R_NEG(1), 120
%endif
%assign _rr (_rr + 1)
%endrep
    R4_S_ADD_CO_U32      30, 30, R_IMM(16)
    R4_S_CMP_LT_U32      30, R_IMM(64)
    R4_S_CBRANCH_SCC1    .rel_g_lp
.rel_done:

    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      49, 19
    R4_S_CBRANCH_SCC0    .do_mask
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_sm
    R4_S_ADD_CO_U32      19, 49, 23
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)
    R4_S_SUB_CO_U32      19, 19, 24
    R4_S_CMP_LT_U32      19, 46
    R4_S_CBRANCH_SCC1    .do_sm

.do_mask:
    R4_V_AND_B32_E32     119, R_IMM(15), 0
    R4_V_ADD_NC_U32_E32  119, 49, 119
    R4_V_AND_B32_E32     118, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 118, R_IMM(1), 118
    R4_V_ADD_NC_U32_E32  118, 24, 118
    R4_V_MOV_B32_E32     117, 29

    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mask_swa
%assign _r 0
%rep 8
    R4_V_CMP_GE_U32_E32  R_VSRC(119), 118
    R4_V_CNDMASK_B32_E32 (72 + _r), R_VSRC(117), (72 + _r)
%if _r < 7
    R4_V_ADD_NC_U32_E32  118, R_IMM(1), 118
%endif
%assign _r (_r + 1)
%endrep
    R4_S_BRANCH          .do_sm

.mask_swa:
    R4_V_SUB_NC_U32_E32  118, R_VSRC(119), 118
%assign _r 0
%rep 8
    R4_V_CMP_GT_U32_E32  46, 118
    R4_V_CNDMASK_B32_E32 (72 + _r), R_VSRC(117), (72 + _r)
%if _r < 7
    R4_V_ADD_NC_U32_E32  118, R_NEG(1), 118
%endif
%assign _r (_r + 1)
%endrep

.do_sm:
    ONLINE_SOFTMAX_F16_SKIP

    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .near_bar1
    R4_S_CMP_GE_U32      27, 24
    R4_S_CBRANCH_SCC0    .near_bar1
    COMPUTE_KV_PTRS
    NEAR_ISSUE_K_KV8
.near_bar1:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    WMMA_PV_FP16_PIPELINED

    R4_S_CMP_GE_U32      27, 24
    R4_S_CBRANCH_SCC0    .epilogue

    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .near_bar2
    R4_S_WAIT_LOADCNT    0
    STAGE_K_LDS_COOP
    NEAR_ISSUE_V_KV8
    R4_S_WAIT_DSCNT      0
.near_bar2:
    R4_S_BARRIER
    R4_S_BRANCH          .near_loop

    ; =========================================================================
    ; Epilogue: normalize O / l, apply sigmoid(Gate), quantize to Q8_1 (see k_attn_wmma_pf.s)
    ; =========================================================================
.epilogue:
    R4_S_BARRIER
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    R4_V_RCP_F32_E32     116, R_VSRC(6)
    R4_V_MOV_B32_E32     117, R_VSRC(116)
%assign _r 8
%rep 32
    R4_V_DUAL_MUL_F32    _r, R_VSRC(116), _r, (_r + 1), R_VSRC(117), (_r + 1)
%assign _r (_r + 2)
%endrep

    R4_S_LSHL_B32        28, 21, R_IMM(11)
    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_AND_B32_E32     1, R_IMM(15), 112
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 112
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 112

    R4_V_LSHLREV_B32_E32 118, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 119, R_IMM(5), 113
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119
    R4_V_ADD_NC_U32_E32  118, 28, 118

    R4_S_MOV_B32_LIT     29, 128
    R4_S_MOV_B32_LIT     30, 34304
    R4_S_MOV_B32_LIT     31, 3840

%macro EPILOGUE_CHUNK_IK 1
    %assign _ob0 (8 + (%1) * 16)
    %assign _ob1 (_ob0 + 8)
    R4_DS_STORE_B128     118, (_ob0 + 0), 0
    R4_DS_STORE_B128     118, (_ob0 + 4), 16
    R4_DS_STORE_B128     118, (_ob1 + 0), 64
    R4_DS_STORE_B128     118, (_ob1 + 4), 80
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_NC_U32_E32  7, 28, 2
    R4_S_MOV_B32         32, 38
    R4_S_MOV_B32         33, 39
    R4_S_MOV_B32         34, 4
    R4_S_MOV_B32         35, 5
    R4_S_MOV_B32         26, R_IMM(0)

    R4_S_LSHL_B32        19, 22, R_IMM(7)
%if (%1) > 0
    R4_S_MOV_B32_LIT     27, ((%1) * 32)
    R4_S_ADD_CO_U32      19, 19, 27
%endif
    R4_V_AND_B32_E32     6, R_IMM(31), 0
    R4_V_ADD_NC_U32_E32  6, 19, 6

%%ch_lp:
    R4_DS_LOAD_B32       114, 7, 0
    R4_GLOBAL_LOAD_B32   115, 2, 32, ((%1) * 128)
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0

    R4_V_MUL_F32_LIT     115, 0xBFB8AA3B, 115
    R4_V_EXP_F32_E32     115, R_VSRC(115)
    R4_V_ADD_F32_E32     115, R_F1, 115
    R4_V_RCP_F32_E32     115, R_VSRC(115)
    R4_V_MUL_F32_E32     114, R_VSRC(114), 115

    WAVE32_QUANT_Q8_1    114, 6, 34, 80, 40

    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_S_ADD_CO_U32      32, 32, 30
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 31
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 23
    R4_S_CBRANCH_SCC1    %%ch_lp
%endmacro

    EPILOGUE_CHUNK_IK    0
    EPILOGUE_CHUNK_IK    1
    EPILOGUE_CHUNK_IK    2
    EPILOGUE_CHUNK_IK    3

.exit:
    R4_S_ENDPGM
