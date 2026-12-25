; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_attn_dec_s1_kv8.asm
; RDNA4 (gfx1201) Split-KV 8.5-bit Affine KV8 Decode Attention Stage 1.
; 24 Q heads, 8 KV heads (kv_h = q_h / 3), D = 128, KV8 cache (1088 B/pos).
; Score = dot(Q, K_hat) * (1/sqrt(128)) + (dist < 1024 ? dot(R, rel_bias[dist]) : 0).
;
; Exact 88B kernarg ABI, launch grid, and O_part/ML_part output format of
; k_attn_dec_s1.asm (zero changes to k_attn_dec_s2.asm). 64-bit safe at 1M ctx.
;
; Three paths sharing block_x = 96 (3 Wave32s, 8192 B static LDS, 96 VGPRs):
;   Path 1 (n_tok == 1):  32 lanes = 4 dims/lane, 4-pos ping-pong,
;     global_load_b32 for q_K/q_V (128 B/pos) + scalar s_load_b64 for sb_K/sb_V.
;   Path 2/3 (n_tok 2..8): 4 sub-waves x 8 lanes (16 contiguous dims/lane, 1 group/lane),
;     cooperative 96-thread 12-pos ping-pong LDS (1.0x global KV reads, full b128 loads),
;     exact v_fma_mix QK dot + FP32 affine V accumulation.
;
; Kernarg (88B):
;   +0x00 u64 O_part        (F32[B, 24, n_chunks, 128])
;   +0x08 u64 ML_part       (F32[B, 24, n_chunks, 2])
;   +0x10 u64 qrgkv_f32     (F32[B, 8576], Q at +0, R at +3072*4)
;   +0x18 u64 rel_bias      (F32[1024, 16])
;   +0x20 u64 k_cache_base  (KV8[MAX_SLOTS, kv_cap, ...])
;   +0x28 u64 v_cache_base  (KV8[MAX_SLOTS, kv_cap, ...])
;   +0x30 u64 kv_seq_stride (bytes between sequence slots = kv_cap * 1088)
;   +0x38 u64 pos_ptr       (U32[B])
;   +0x40 u64 slot_ids      (U32[B] or 0)
;   +0x48 u32 B
;   +0x4C u32 n_chunks
;   +0x50 u32 chunk_len
;   +0x54 u32 flags         (bit 0: is_swa, bit 1: cb_per_row, bit 2: grp8_wg,
;                            bit 3: cb_spec_grp with K=(flags>>8)&15 per group)
; Launch: block_x = 96, lds_bytes = 0 (8192 B static in descriptor)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 88, 8192, 96, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_F32_UBYTE0_E32 2
    dd (0x7E002200 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_F32_UBYTE1_E32 2
    dd (0x7E002400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_F32_UBYTE2_E32 2
    dd (0x7E002600 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_F32_UBYTE3_E32 2
    dd (0x7E002800 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_FMA_MIX_LO_F32 3        ; vdst, vw_vreg, vpk_vreg
    dd (0xCC200000 | ((%1) & 0xFF))
    dd (0x10000000 | ((R_VSRC(%1) & 0x1FF) << 18) | ((R_VSRC(%3) & 0x1FF) << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro

%macro R4_V_FMA_MIX_HI_F32 3        ; vdst, vw_vreg, vpk_vreg
    dd (0xCC201000 | ((%1) & 0xFF))
    dd (0x10000000 | ((R_VSRC(%1) & 0x1FF) << 18) | ((R_VSRC(%3) & 0x1FF) << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_ADD_F32 6
    dd (0xC9080000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B64 3
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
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

%macro PACK_F16_PAIR 6
    R4_V_CVT_F16_F32_E32 %5, R_VSRC(%2)
    R4_V_CVT_F16_F32_E32 %6, R_VSRC(%3)
    R4_V_AND_B32_E32     %5, %4, %5
    R4_V_LSHLREV_B32_E32 %6, R_IMM(16), %6
    R4_V_OR_B32_E32      %1, R_VSRC(%5), %6
%endmacro

; ============================================================================
; Path 1 Macros (1 token/wave, 32 lanes = 4 dims/lane)
;   LOAD4_KV_KV8 kp_sreg, vk_base, vv_base, sk_base, sv_base, vtmp
; ============================================================================
%macro LOAD4_KV_KV8 6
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
    ; q_K/q_V: offsets 0, 1024, 2048, 3072 fit in 13-bit signed.
    R4_S_LSHL_B32        41, 40, R_IMM(10)
    R4_V_ADD_NC_U32_E32  %6, 41, 0
    R4_GLOBAL_LOAD_B32   (%2 + 0), %6, 12, 0
    R4_GLOBAL_LOAD_B32   (%3 + 0), %6, 14, 0
    R4_GLOBAL_LOAD_B32   (%2 + 1), %6, 12, 1024
    R4_GLOBAL_LOAD_B32   (%3 + 1), %6, 14, 1024
    R4_GLOBAL_LOAD_B32   (%2 + 2), %6, 12, 2048
    R4_GLOBAL_LOAD_B32   (%3 + 2), %6, 14, 2048
    R4_GLOBAL_LOAD_B32   (%2 + 3), %6, 12, 3072
    R4_GLOBAL_LOAD_B32   (%3 + 3), %6, 14, 3072
    ; sb_K/sb_V: scalar loads at +0, +64, +128, +192 (64-bit safe)
    R4_S_LSHL_B32        41, 40, R_IMM(6)
    R4_S_LSHR_B32        50, 40, R_IMM(26)
    R4_S_ADD_CO_U32      52, 60, 41
    R4_S_ADD_CO_CI_U32   53, 61, 50
    R4_S_ADD_CO_U32      54, 62, 41
    R4_S_ADD_CO_CI_U32   55, 63, 50
    R4_S_LOAD_B64        (%4 + 0), 52, 0
    R4_S_LOAD_B64        (%5 + 0), 54, 0
    R4_S_LOAD_B64        (%4 + 2), 52, 64
    R4_S_LOAD_B64        (%5 + 2), 54, 64
    R4_S_LOAD_B64        (%4 + 4), 52, 128
    R4_S_LOAD_B64        (%5 + 4), 54, 128
    R4_S_LOAD_B64        (%4 + 6), 52, 192
    R4_S_LOAD_B64        (%5 + 6), 54, 192
    R4_S_BRANCH          %%done
%%slow:
%assign _p 0
%rep 4
    R4_S_ADD_CO_U32      40, %1, R_IMM(_p)
    R4_S_CMP_GE_U32      37, 40
    R4_S_CBRANCH_SCC0    %%done
    R4_S_AND_B32         40, 40, 16
    R4_S_LSHL_B32        41, 40, R_IMM(10)
    R4_V_ADD_NC_U32_E32  %6, 41, 0
    R4_GLOBAL_LOAD_B32   (%2 + _p), %6, 12, 0
    R4_GLOBAL_LOAD_B32   (%3 + _p), %6, 14, 0
    R4_S_LSHL_B32        41, 40, R_IMM(6)
    R4_S_LSHR_B32        50, 40, R_IMM(26)
    R4_S_ADD_CO_U32      52, 60, 41
    R4_S_ADD_CO_CI_U32   53, 61, 50
    R4_S_ADD_CO_U32      54, 62, 41
    R4_S_ADD_CO_CI_U32   55, 63, 50
    R4_S_LOAD_B64        (%4 + _p * 2), 52, 0
    R4_S_LOAD_B64        (%5 + _p * 2), 54, 0
%assign _p (_p + 1)
%endrep
%%done:
%endmacro

; Compute 4-dim lane Q.K_hat dot product into v_dst (uses v10..v13=Q, v15=q_sum, s46=0xFFFF)
%macro DOT4_1TOK_KV8 3              ; v_dst, v_ku8, s_sbk_even
    R4_S_MOV_B32         S_VCC_LO, 46
    R4_V_MOV_B32_E32     60, (%3 + 0)               ; group 0 [s0, b0]
    R4_V_CNDMASK_B32_E32 60, (%3 + 1), 60           ; lane<16 ? g0 : g1
    R4_V_CVT_F32_F16_E32 61, R_VSRC(60)             ; scale_k
    R4_V_LSHRREV_B32_E32 60, R_IMM(16), 60
    R4_V_CVT_F32_F16_E32 60, R_VSRC(60)             ; bias_k

    R4_V_CVT_F32_UBYTE0_E32 62, R_VSRC(%2)
    R4_V_CVT_F32_UBYTE1_E32 63, R_VSRC(%2)
    R4_V_MUL_F32_E32     %1, R_VSRC(62), 10
    R4_V_FMAC_F32_E32    %1, R_VSRC(63), 11
    R4_V_CVT_F32_UBYTE2_E32 62, R_VSRC(%2)
    R4_V_CVT_F32_UBYTE3_E32 63, R_VSRC(%2)
    R4_V_FMAC_F32_E32    %1, R_VSRC(62), 12
    R4_V_FMAC_F32_E32    %1, R_VSRC(63), 13

    R4_V_MUL_F32_E32     %1, R_VSRC(%1), 61         ; * scale_k
    R4_V_FMAC_F32_E32    %1, R_VSRC(15), 60         ; + q_sum_lane * bias_k
%endmacro

; STEP4_1TOK_KV8 cur_vk, cur_vv, cur_sk, cur_sv, nxt_vk, nxt_vv, nxt_sk, nxt_sv
%macro STEP4_1TOK_KV8 8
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
    R4_S_WAIT_KMCNT      0
%assign _p 0
%rep 4
    DOT4_1TOK_KV8        (56 + _p), (%1 + _p), (%3 + _p * 2)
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
    R4_S_WAIT_KMCNT      0
%assign _p 0
%rep 4
    DOT4_1TOK_KV8        (56 + _p), (%1 + _p), (%3 + _p * 2)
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
    LOAD4_KV_KV8         45, %5, %6, %7, %8, 4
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
    R4_V_MUL_F32_E32     17, 56, 17                 ; rescale deferred V bias accumulator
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
    R4_V_READFIRSTLANE_B32 56, (56 + _p)
    R4_V_ADD_F32_E32     19, 56, 19
    R4_S_MOV_B32         S_VCC_LO, 46
    R4_V_MOV_B32_E32     60, (%4 + _p * 2 + 0)
    R4_V_CNDMASK_B32_E32 60, (%4 + _p * 2 + 1), 60
    R4_V_CVT_F32_F16_E32 61, R_VSRC(60)             ; scale_v
    R4_V_LSHRREV_B32_E32 60, R_IMM(16), 60
    R4_V_CVT_F32_F16_E32 60, R_VSRC(60)             ; bias_v
    R4_V_MUL_F32_E32     61, 56, 61                 ; w_s = p_w * scale_v
    R4_V_FMAC_F32_E32    17, 56, 60                 ; v17 += p_w * bias_v (deferred)
    R4_V_CVT_F32_UBYTE0_E32 62, R_VSRC(%2 + _p)
    R4_V_CVT_F32_UBYTE1_E32 63, R_VSRC(%2 + _p)
    R4_V_CVT_F32_UBYTE2_E32 64, R_VSRC(%2 + _p)
    R4_V_CVT_F32_UBYTE3_E32 65, R_VSRC(%2 + _p)
    R4_V_FMAC_F32_E32    6, R_VSRC(61), 62
    R4_V_FMAC_F32_E32    7, R_VSRC(61), 63
    R4_V_FMAC_F32_E32    8, R_VSRC(61), 64
    R4_V_FMAC_F32_E32    9, R_VSRC(61), 65
%assign _p (_p + 1)
%endrep
%%acc_done:
    R4_S_MOV_B32         36, 45
%endmacro

; ============================================================================
; Path 2/3 Cooperative 12-Pos LDS Tile Load (96 threads = 12 pos x 8 chunks x 16 B)
;   v88 = t_sub*128 + d_sub*16 (LDS store offset)
;   Loads q_K (b128 -> v68..v71), q_V (b128 -> v72..v75),
;         sb_K (b64 -> v58..v59), sb_V (b64 -> v66..v67) on d_sub==0.
; ============================================================================
%macro COOP12_LOAD_MASKED 1         ; kp_sreg (clobbers v90, v91, s40, s59)
    R4_V_LSHRREV_B32_E32 90, R_IMM(7), 88           ; t_sub (0..11)
    R4_S_MOV_B32_LIT     40, 127
    R4_V_AND_B32_E32     91, 40, 88                 ; d_sub * 16
    R4_V_ADD_NC_U32_E32  90, %1, 90                 ; t_pos = kp + t_sub
    R4_V_CMP_GE_U32_E32  37, 90                     ; c_end_incl >= t_pos
    R4_S_AND_SAVEEXEC_B32 59, S_VCC_LO
    R4_V_AND_B32_E32     90, 16, 90                 ; t_pos & ring_mask
    R4_V_LSHLREV_B32_E32 91, R_IMM(0), 91           ; keep d_sub*16 in v91
    R4_V_LSHLREV_B32_E32 90, R_IMM(10), 90          ; pos * 1024
    R4_V_ADD_NC_U32_E32  91, R_VSRC(90), 91
    R4_GLOBAL_LOAD_B128  68, 91, 12, 0
    R4_GLOBAL_LOAD_B128  72, 91, 14, 0
    ; sb_K / sb_V on d_sub == 0 lanes (v90 >> 4 == pos * 64)
    R4_V_AND_B32_E32     91, 40, 88
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 91
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_V_LSHRREV_B32_E32 90, R_IMM(4), 90           ; pos * 64
    R4_GLOBAL_LOAD_B64   58, 90, 60, 0
    R4_GLOBAL_LOAD_B64   66, 90, 62, 0
    R4_S_MOV_B32         S_EXEC_LO, 59
%endmacro

; Store v68..v75 and v58..v59/v66..v67 into LDS buffer s_buf (0 or 4096) + barrier.
%macro COOP12_STORE_LDS 1           ; s_buf_sreg (clobbers v90, v91, s40, s59)
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_NC_U32_E32  90, %1, 88
    R4_DS_STORE_B128     90, 68, 0                  ; q_K at buf + 0
    R4_DS_STORE_B128     90, 72, 1536               ; q_V at buf + 1536
    R4_S_MOV_B32_LIT     40, 127
    R4_V_AND_B32_E32     91, 40, 88
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 91
    R4_S_AND_SAVEEXEC_B32 59, S_VCC_LO
    R4_V_LSHRREV_B32_E32 90, R_IMM(7), 88           ; t_sub
    R4_V_LSHLREV_B32_E32 90, R_IMM(3), 90           ; t_sub * 8
    R4_V_ADD_NC_U32_E32  90, %1, 90
    R4_DS_STORE_B64      90, 58, 3072               ; sb_K at buf + 3072
    R4_DS_STORE_B64      90, 66, 3200               ; sb_V at buf + 3200
    R4_S_MOV_B32         S_EXEC_LO, 59
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
%endmacro

; Load LDS K_u8 (v52..v55) and sb_K (v64) for step j (s51) in buf (s48)
%macro LDS_ISSUE_K_KV8 0            ; uses v89 (q off), s48 (buf), s51 (j), v0 (dl*16); clobbers v90, v91
    R4_DS_LOAD_B128      52, 89, 0
    R4_V_AND_B32_E32     90, R_IMM(64), 0           ; (dl >= 4) ? 64 : 0
    R4_V_LSHRREV_B32_E32 90, R_IMM(4), 90           ; g * 4 (0 or 4)
    R4_S_LSHL_B32        40, 51, R_IMM(3)           ; j * 8
    R4_S_ADD_CO_U32      40, 48, 40                 ; buf + j * 8
    R4_V_ADD_NC_U32_E32  90, 40, 90                 ; buf + j*8 + g*4
    R4_DS_LOAD_B32       64, 90, 3072
%endmacro

; Load LDS V_u8 (v60..v63) and sb_V (v65) for step j (s51) in buf (s48)
%macro LDS_ISSUE_V_KV8 0            ; uses v89, s48, s51, v0; clobbers v90, s40
    R4_DS_LOAD_B128      60, 89, 1536
    R4_V_AND_B32_E32     90, R_IMM(64), 0
    R4_V_LSHRREV_B32_E32 90, R_IMM(4), 90           ; g * 4
    R4_S_LSHL_B32        40, 51, R_IMM(3)
    R4_S_ADD_CO_U32      40, 48, 40
    R4_V_ADD_NC_U32_E32  90, 40, 90
    R4_DS_LOAD_B32       65, 90, 3200
%endmacro

; Compute 16-dim lane Q_A.K_hat -> v94 and Q_B.K_hat -> v95 (v52..v55=K_u8, v64=sb_K)
%macro DOT16_AB_KV8 0               ; clobbers v90..v93
    R4_V_MOV_B32_E32     94, R_IMM(0)
    R4_V_MOV_B32_E32     95, R_IMM(0)
%assign _dw 0
%rep 4
    R4_V_CVT_F32_UBYTE0_E32 90, R_VSRC(52 + _dw)
    R4_V_CVT_F32_UBYTE1_E32 91, R_VSRC(52 + _dw)
    R4_V_FMA_MIX_LO_F32  94, 90, (36 + _dw*2)
    R4_V_FMA_MIX_HI_F32  94, 91, (36 + _dw*2)
    R4_V_FMA_MIX_LO_F32  95, 90, (44 + _dw*2)
    R4_V_FMA_MIX_HI_F32  95, 91, (44 + _dw*2)
    R4_V_CVT_F32_UBYTE2_E32 90, R_VSRC(52 + _dw)
    R4_V_CVT_F32_UBYTE3_E32 91, R_VSRC(52 + _dw)
    R4_V_FMA_MIX_LO_F32  94, 90, (36 + _dw*2 + 1)
    R4_V_FMA_MIX_HI_F32  94, 91, (36 + _dw*2 + 1)
    R4_V_FMA_MIX_LO_F32  95, 90, (44 + _dw*2 + 1)
    R4_V_FMA_MIX_HI_F32  95, 91, (44 + _dw*2 + 1)
%assign _dw (_dw + 1)
%endrep
    R4_V_CVT_F32_F16_E32 90, R_VSRC(64)             ; scale_k
    R4_V_LSHRREV_B32_E32 91, R_IMM(16), 64
    R4_V_CVT_F32_F16_E32 91, R_VSRC(91)             ; bias_k
    R4_V_MUL_F32_E32     94, R_VSRC(94), 90
    R4_V_FMAC_F32_E32    94, R_VSRC(56), 91         ; + q_sum_A * bias_k
    R4_V_MUL_F32_E32     95, R_VSRC(95), 90
    R4_V_FMAC_F32_E32    95, R_VSRC(57), 91         ; + q_sum_B * bias_k
%endmacro

; Accumulate O_A (v4..v19) and O_B (v20..v35) with V_u8 (v60..v63) and sb_V (v65)
; Expects p_A in v90, p_B in v92. Clobbers v90..v95.
%macro VACC16_AB_KV8 0
    R4_V_CVT_F32_F16_E32 94, R_VSRC(65)             ; scale_v
    R4_V_LSHRREV_B32_E32 95, R_IMM(16), 65
    R4_V_CVT_F32_F16_E32 95, R_VSRC(95)             ; bias_v
    R4_V_MUL_F32_E32     91, R_VSRC(90), 95         ; w_bA = p_A * bias_v
    R4_V_MUL_F32_E32     90, R_VSRC(90), 94         ; w_sA = p_A * scale_v
    R4_V_MUL_F32_E32     93, R_VSRC(92), 95         ; w_bB = p_B * bias_v
    R4_V_MUL_F32_E32     92, R_VSRC(92), 94         ; w_sB = p_B * scale_v
%assign _dw 0
%rep 4
    R4_V_CVT_F32_UBYTE0_E32 94, R_VSRC(60 + _dw)
    R4_V_CVT_F32_UBYTE1_E32 95, R_VSRC(60 + _dw)
    R4_V_ADD_F32_E32     (4  + _dw*4 + 0), R_VSRC(4  + _dw*4 + 0), 91
    R4_V_ADD_F32_E32     (4  + _dw*4 + 1), R_VSRC(4  + _dw*4 + 1), 91
    R4_V_FMAC_F32_E32    (4  + _dw*4 + 0), R_VSRC(90), 94
    R4_V_FMAC_F32_E32    (4  + _dw*4 + 1), R_VSRC(90), 95
    R4_V_ADD_F32_E32     (20 + _dw*4 + 0), R_VSRC(20 + _dw*4 + 0), 93
    R4_V_ADD_F32_E32     (20 + _dw*4 + 1), R_VSRC(20 + _dw*4 + 1), 93
    R4_V_FMAC_F32_E32    (20 + _dw*4 + 0), R_VSRC(92), 94
    R4_V_FMAC_F32_E32    (20 + _dw*4 + 1), R_VSRC(92), 95
    R4_V_CVT_F32_UBYTE2_E32 94, R_VSRC(60 + _dw)
    R4_V_CVT_F32_UBYTE3_E32 95, R_VSRC(60 + _dw)
    R4_V_ADD_F32_E32     (4  + _dw*4 + 2), R_VSRC(4  + _dw*4 + 2), 91
    R4_V_ADD_F32_E32     (4  + _dw*4 + 3), R_VSRC(4  + _dw*4 + 3), 91
    R4_V_FMAC_F32_E32    (4  + _dw*4 + 2), R_VSRC(90), 94
    R4_V_FMAC_F32_E32    (4  + _dw*4 + 3), R_VSRC(90), 95
    R4_V_ADD_F32_E32     (20 + _dw*4 + 2), R_VSRC(20 + _dw*4 + 2), 93
    R4_V_ADD_F32_E32     (20 + _dw*4 + 3), R_VSRC(20 + _dw*4 + 3), 93
    R4_V_FMAC_F32_E32    (20 + _dw*4 + 2), R_VSRC(92), 94
    R4_V_FMAC_F32_E32    (20 + _dw*4 + 3), R_VSRC(92), 95
%assign _dw (_dw + 1)
%endrep
%endmacro

; Single-half V accumulation (for masked generic loop): o_base (4 or 20), p_vreg (90 or 92), vt0, vt1
%macro VACC16_ONE_KV8 4             ; o_base, p_vreg, vt0, vt1 (clobbers p_vreg, p_vreg+1, vt0, vt1)
    R4_V_CVT_F32_F16_E32 %3, R_VSRC(65)             ; scale_v
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), 65
    R4_V_CVT_F32_F16_E32 %4, R_VSRC(%4)             ; bias_v
    R4_V_MUL_F32_E32     (%2 + 1), R_VSRC(%2), %4   ; w_b
    R4_V_MUL_F32_E32     %2,       R_VSRC(%2), %3   ; w_s
%assign _dw 0
%rep 4
    R4_V_CVT_F32_UBYTE0_E32 %3, R_VSRC(60 + _dw)
    R4_V_CVT_F32_UBYTE1_E32 %4, R_VSRC(60 + _dw)
    R4_V_ADD_F32_E32     (%1 + _dw*4 + 0), R_VSRC(%1 + _dw*4 + 0), (%2 + 1)
    R4_V_ADD_F32_E32     (%1 + _dw*4 + 1), R_VSRC(%1 + _dw*4 + 1), (%2 + 1)
    R4_V_FMAC_F32_E32    (%1 + _dw*4 + 0), R_VSRC(%2), %3
    R4_V_FMAC_F32_E32    (%1 + _dw*4 + 1), R_VSRC(%2), %4
    R4_V_CVT_F32_UBYTE2_E32 %3, R_VSRC(60 + _dw)
    R4_V_CVT_F32_UBYTE3_E32 %4, R_VSRC(60 + _dw)
    R4_V_ADD_F32_E32     (%1 + _dw*4 + 2), R_VSRC(%1 + _dw*4 + 2), (%2 + 1)
    R4_V_ADD_F32_E32     (%1 + _dw*4 + 3), R_VSRC(%1 + _dw*4 + 3), (%2 + 1)
    R4_V_FMAC_F32_E32    (%1 + _dw*4 + 2), R_VSRC(%2), %3
    R4_V_FMAC_F32_E32    (%1 + _dw*4 + 3), R_VSRC(%2), %4
%assign _dw (_dw + 1)
%endrep
%endmacro

; Shared softmax + V-acc for unmasked 8-token Fast Loop A & B
%macro SOFTMAX_VACC_8TOK_KV8 0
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
    R4_V_ADD_F32_E32     81, R_VSRC(81), 90
    R4_V_ADD_F32_E32     83, R_VSRC(83), 92
    VACC16_AB_KV8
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
    ; 12-pos coop LDS offset: v88 = (tid >> 3)*128 + (tid & 7)*16
    R4_V_LSHRREV_B32_E32 90, R_IMM(3), 0            ; t_sub = tid >> 3 (0..11)
    R4_V_AND_B32_E32     91, R_IMM(7), 0            ; d_sub = tid & 7 (0..7)
    R4_V_LSHLREV_B32_E32 90, R_IMM(7), 90           ; t_sub * 128
    R4_V_LSHLREV_B32_E32 91, R_IMM(4), 91           ; d_sub * 16
    R4_V_ADD_NC_U32_E32  88, R_VSRC(90), 91         ; v88 = t_sub*128 + d_sub*16

    R4_V_AND_B32_E32     5, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 22, 1
    R4_S_MUL_I32         31, 32, R_IMM(3)
    R4_S_ADD_CO_U32      31, 31, 22                 ; s31 = h = kv_h * 3 + wave_id

    ; Determine tok_base (s30) and n_tok (s23)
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
    R4_S_AND_B32         40, 40, R_IMM(15)
    R4_S_MUL_I32         30, 30, 40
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
    R4_S_AND_B32         41, 27, R_IMM(10)
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_ld
    R4_S_LSHL_B32        40, 30, R_IMM(2)
    R4_S_ADD_CO_U32      20, 20, 40
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
.slot_ld:
    R4_S_LOAD_B32        34, 20, 0
    R4_S_WAIT_KMCNT      0
.slot_ready:

    ; Derive n_pos = (kv_seq_stride >> 6) / 17, sb_off = n_pos << 10 (64-bit safe at 1M ctx)
    R4_S_LSHR_B32        44, 16, R_IMM(6)
    R4_S_LSHL_B32        45, 17, R_IMM(26)
    R4_S_OR_B32          44, 44, 45
    R4_COLL_S_MUL_HI_U32_LIT 44, 44, 0xF0F0F0F1
    R4_S_LSHR_B32        44, 44, R_IMM(4)           ; s44 = n_pos
    R4_S_LSHR_B32        45, 44, R_IMM(22)          ; sb_off hi
    R4_S_LSHL_B32        44, 44, R_IMM(10)          ; sb_off lo

    ; slot_off (s[40:41]) = slot_id (s34) * kv_seq_stride (s[16:17])
    R4_S_MUL_I32         40, 34, 16
    R4_S_MUL_HI_U32      41, 34, 16
    R4_S_MUL_I32         42, 34, 17
    R4_S_ADD_CO_U32      41, 41, 42

    ; k_sb_base (s[60:61]) = Kc + slot_off + sb_off + kv_h * 8
    ; v_sb_base (s[62:63]) = Vc + slot_off + sb_off + kv_h * 8
    R4_S_ADD_CO_U32      44, 44, 40
    R4_S_ADD_CO_CI_U32   45, 45, 41
    R4_S_LSHL_B32        42, 32, R_IMM(3)           ; kv_h * 8
    R4_S_ADD_CO_U32      44, 44, 42
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)
    R4_S_ADD_CO_U32      60, 12, 44
    R4_S_ADD_CO_CI_U32   61, 13, 45
    R4_S_ADD_CO_U32      62, 14, 44
    R4_S_ADD_CO_CI_U32   63, 15, 45

    ; k_q_base (s[12:13]) = Kc + slot_off + kv_h * 128
    ; v_q_base (s[14:15]) = Vc + slot_off + kv_h * 128
    R4_S_LSHL_B32        42, 32, R_IMM(7)           ; kv_h * 128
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
    R4_V_LSHLREV_B32_E32 0, R_IMM(2), 5             ; v0 = lane * 4 (q_K/q_V byte off)
    R4_V_XOR_B32_E32     1, R_IMM(16), 5
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1             ; v1 = (lane ^ 16) * 4
    R4_V_MOV_B32_LIT     2, 0xF149F2CA              ; v2 = -1e30f
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 5             ; v3 = lane * 4 (rel_bias)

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

    ; Load Q[4] -> v10..v13 (exact F32, pre-scaled by log2(e)/sqrt(128)) and R -> v14
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0             ; v5 = lane * 16 (F32 b128 off)
    R4_S_LSHL_B32        40, 31, R_IMM(9)
    R4_V_ADD_NC_U32_E32  4, 40, 5
    R4_GLOBAL_LOAD_B128  10, 4, 8, 0

    R4_S_MOV_B32_LIT     40, 12288
    R4_S_LSHL_B32        41, 31, R_IMM(6)
    R4_S_ADD_CO_U32      40, 40, 41
    R4_S_ADD_CO_U32      8,  8,  40
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_GLOBAL_LOAD_B32   14, 3, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_LIT     10, 0x3E0295B5, 10
    R4_V_MUL_F32_LIT     11, 0x3E0295B5, 11
    R4_V_MUL_F32_LIT     12, 0x3E0295B5, 12
    R4_V_MUL_F32_LIT     13, 0x3E0295B5, 13
    R4_V_MUL_F32_LIT     14, 0x3FB8AA3B, 14
    R4_V_ADD_F32_E32     15, R_VSRC(10), 11
    R4_V_ADD_F32_E32     60, R_VSRC(12), 13
    R4_V_ADD_F32_E32     15, R_VSRC(15), 60         ; v15 = q_sum_lane

    R4_V_MOV_B32_E32     6,  R_IMM(0)
    R4_V_MOV_B32_E32     7,  R_IMM(0)
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)
    R4_V_MOV_B32_E32     17, R_IMM(0)               ; deferred V bias accumulator
    R4_V_MOV_B32_E32     18, R_VSRC(2)
    R4_V_MOV_B32_E32     19, R_IMM(0)
    LOAD4_KV_KV8         36, 20, 24, 64, 72, 4

.kv_1tok_lp:
    STEP4_1TOK_KV8       20, 24, 64, 72, 28, 32, 80, 88
    R4_S_CMP_GE_U32      37, 36
    R4_S_CBRANCH_SCC0    .store_1tok
    STEP4_1TOK_KV8       28, 32, 80, 88, 20, 24, 64, 72
    R4_S_CMP_GE_U32      37, 36
    R4_S_CBRANCH_SCC1    .kv_1tok_lp

.store_1tok:
    R4_V_ADD_F32_E32     6, R_VSRC(6), 17
    R4_V_ADD_F32_E32     7, R_VSRC(7), 17
    R4_V_ADD_F32_E32     8, R_VSRC(8), 17
    R4_V_ADD_F32_E32     9, R_VSRC(9), 17
    R4_V_MUL_F32_LIT     18, 0x3F317218, 18
    R4_COLL_GLOBAL_STORE_B128 5, 6, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_GLOBAL_STORE_B32  4, 18, 6, 0
    R4_GLOBAL_STORE_B32  4, 19, 6, 4
    R4_S_ENDPGM

; ============================================================================
; Path 2 & 3 Shared Setup (n_tok in 2..8, 4 quarters x 8 lanes, 12-pos Coop LDS)
;   Lane dl = 0..7 owns contiguous 16 dims [dl*16 .. dl*16+15] (purely in group dl>>2).
; ============================================================================
.path_multi:
    R4_V_AND_B32_E32     90, R_IMM(7), 5            ; dl = 0..7
    R4_V_LSHLREV_B32_E32 0,  R_IMM(4), 90           ; v0 = dl * 16 (LDS q b128 off)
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

    R4_S_CMP_EQ_U32      23, R_IMM(8)
    R4_S_CBRANCH_SCC0    .pos_slow_init
    R4_S_LOAD_B256       48, 18, 0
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

    ; Load contiguous Q_A -> v4..v19, R_A -> v76..v77; Q_B -> v20..v35, R_B -> v78..v79
    ; Offset per lane = dl * 64 = v0 << 2 (contiguous 16 floats per lane)
    R4_V_LSHLREV_B32_E32 90, R_IMM(2), 0            ; dl * 64
    R4_S_LSHL_B32        44, 31, R_IMM(9)
    R4_S_MOV_B32_LIT     45, 12288
    R4_S_LSHL_B32        41, 31, R_IMM(6)
    R4_S_ADD_CO_U32      45, 45, 41
    R4_S_MOV_B32_LIT     56, 34304
    R4_V_ADD_NC_U32_E32  91, 44, 90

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
    R4_GLOBAL_LOAD_B128  12, 91, 8, 32
    R4_GLOBAL_LOAD_B128  16, 91, 8, 48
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
    R4_GLOBAL_LOAD_B128  28, 91, 8, 32
    R4_GLOBAL_LOAD_B128  32, 91, 8, 48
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

    ; Scale & pack Q_A -> v36..v43, exact q_sum_A -> v56, R_A -> v76..v77
    R4_V_MOV_B32_E32     56, R_IMM(0)
%assign _r 4
%rep 16
    R4_V_MUL_F32_LIT     _r, 0x3E0295B5, _r
    R4_V_ADD_F32_E32     56, R_VSRC(56), _r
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

    ; Scale & pack Q_B -> v44..v51, exact q_sum_B -> v57, R_B -> v78..v79
    R4_V_MOV_B32_E32     57, R_IMM(0)
%assign _r 20
%rep 16
    R4_V_MUL_F32_LIT     _r, 0x3E0295B5, _r
    R4_V_ADD_F32_E32     57, R_VSRC(57), _r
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

    ; Common scalar constants for 12-pos LDS ping-pong
    R4_S_MOV_B32         48, R_IMM(0)               ; s48 = active LDS buf (0 or 4096)
    R4_S_MOV_B32_LIT     49, 4096                   ; ping-pong toggle mask
    R4_S_MOV_B32_LIT     50, 128                    ; LDS q pos stride (128 B/pos)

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

    COOP12_LOAD_MASKED   36
    COOP12_STORE_LDS     48

.fa_tile_lp:
    ; Prefetch next 12 positions (kp + 12) behind all 12 compute steps of this tile
    R4_S_ADD_CO_U32      45, 36, R_IMM(12)
    R4_S_CMP_GE_U32      37, 45
    R4_S_CBRANCH_SCC0    .fa_nopf
    COOP12_LOAD_MASKED   45
.fa_nopf:

    R4_V_ADD_NC_U32_E32  89, 48, 0                  ; v89 = buf + dl * 16
    R4_S_MOV_B32         51, R_IMM(0)
    LDS_ISSUE_K_KV8
.fa_j_lp:
    R4_S_WAIT_DSCNT      0
    LDS_ISSUE_V_KV8
    DOT16_AB_KV8
    SOFTMAX_VACC_8TOK_KV8

    R4_V_ADD_NC_U32_E32  89, 50, 89
    R4_S_ADD_CO_U32      36, 36, R_IMM(1)
    R4_S_CMP_GE_U32      37, 36
    R4_S_CBRANCH_SCC0    .store_multi
    R4_S_ADD_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_LT_U32      51, R_IMM(12)
    R4_S_CBRANCH_SCC0    .fa_next_tile
    LDS_ISSUE_K_KV8
    R4_S_BRANCH          .fa_j_lp

.fa_next_tile:
    R4_S_XOR_B32         48, 48, 49
    COOP12_STORE_LDS     48
    R4_S_BRANCH          .fa_tile_lp

    ; ---- Fast Loop B: Unmasked all 8 tokens, always-rel_bias (q_pos_max - kp < 1024) ----
.chk_fast_rb:
    R4_S_SUB_CO_U32      40, 33, 36
    R4_S_CMP_LT_U32      40, 43
    R4_S_CBRANCH_SCC0    .enter_gen_lds

    R4_V_MOV_B32_E32     90, 36
    R4_V_SUB_NC_U32_E32  86, R_VSRC(2),  90
    R4_V_SUB_NC_U32_E32  87, R_VSRC(84), 90
    R4_V_LSHLREV_B32_E32 86, R_IMM(6), 86
    R4_V_LSHLREV_B32_E32 87, R_IMM(6), 87
    R4_V_ADD_NC_U32_E32  86, R_VSRC(86), 1
    R4_V_ADD_NC_U32_E32  87, R_VSRC(87), 1
    R4_S_MOV_B32_LIT     58, 0xFFFFFFC0             ; -64

    COOP12_LOAD_MASKED   36
    COOP12_STORE_LDS     48

.fb_tile_lp:
    R4_V_ADD_NC_U32_E32  89, 48, 0
    R4_S_MOV_B32         51, R_IMM(0)
    LDS_ISSUE_K_KV8
.fb_j_lp:
    R4_S_WAIT_DSCNT      0
    LDS_ISSUE_V_KV8
    DOT16_AB_KV8
    R4_GLOBAL_LOAD_B64   90, 86, 10, 0
    R4_GLOBAL_LOAD_B64   92, 87, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    94, R_VSRC(76), 90
    R4_V_FMAC_F32_E32    95, R_VSRC(78), 92
    R4_V_FMAC_F32_E32    94, R_VSRC(77), 91
    R4_V_FMAC_F32_E32    95, R_VSRC(79), 93
    R4_V_ADD_NC_U32_E32  86, 58, 86
    R4_V_ADD_NC_U32_E32  87, 58, 87

    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fb_nopf
    R4_S_ADD_CO_U32      45, 36, R_IMM(12)
    R4_S_CMP_GE_U32      37, 45
    R4_S_CBRANCH_SCC0    .fb_nopf
    COOP12_LOAD_MASKED   45
.fb_nopf:
    SOFTMAX_VACC_8TOK_KV8

    R4_V_ADD_NC_U32_E32  89, 50, 89
    R4_S_ADD_CO_U32      36, 36, R_IMM(1)
    R4_S_CMP_GE_U32      37, 36
    R4_S_CBRANCH_SCC0    .fb_done
    R4_S_ADD_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_LT_U32      51, R_IMM(12)
    R4_S_CBRANCH_SCC0    .fb_next_tile
    LDS_ISSUE_K_KV8
    R4_S_BRANCH          .fb_j_lp

.fb_next_tile:
    R4_S_XOR_B32         48, 48, 49
    COOP12_STORE_LDS     48
    R4_S_BRANCH          .fb_tile_lp

.fb_done:
    R4_V_MOV_B32_LIT     87, 0xF149F2CA
    R4_S_BRANCH          .store_multi

    ; ---- Generic Cooperative 12-Pos LDS Loop (n_tok in 2..7 or boundary chunk) ----
.enter_gen_lds:
    COOP12_LOAD_MASKED   36
    COOP12_STORE_LDS     48

.fg_tile_lp:
    R4_V_ADD_NC_U32_E32  89, 48, 0
    R4_S_MOV_B32         51, R_IMM(0)
    LDS_ISSUE_K_KV8
.fg_j_lp:
    R4_S_WAIT_DSCNT      0
    LDS_ISSUE_V_KV8
    DOT16_AB_KV8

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
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fg_nopf
    R4_S_ADD_CO_U32      45, 36, R_IMM(12)
    R4_S_CMP_GE_U32      37, 45
    R4_S_CBRANCH_SCC0    .fg_nopf
    COOP12_LOAD_MASKED   45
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
    VACC16_ONE_KV8       4, 90, 92, 93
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
    VACC16_ONE_KV8       20, 92, 94, 95
.fg_sk_b:

    R4_V_ADD_NC_U32_E32  89, 50, 89
    R4_S_ADD_CO_U32      36, 36, R_IMM(1)
    R4_S_CMP_GE_U32      37, 36
    R4_S_CBRANCH_SCC0    .store_multi
    R4_S_ADD_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_LT_U32      51, R_IMM(12)
    R4_S_CBRANCH_SCC0    .fg_next_tile
    LDS_ISSUE_K_KV8
    R4_S_BRANCH          .fg_j_lp

.fg_next_tile:
    R4_S_XOR_B32         48, 48, 49
    COOP12_STORE_LDS     48
    R4_S_BRANCH          .fg_tile_lp

; ============================================================================
; Store O_part and ML_part for tokens 0..n_tok-1 (contiguous dl*64 + 0,16,32,48)
; ============================================================================
.store_multi:
    R4_V_MUL_F32_LIT     90, 0x3F317218, 80
    R4_V_CMP_LT_F32_E32  R_IMM(0), 81
    R4_V_CNDMASK_B32_E32 80, R_VSRC(87), 90
    R4_V_MUL_F32_LIT     92, 0x3F317218, 82
    R4_V_CMP_LT_F32_E32  R_IMM(0), 83
    R4_V_CNDMASK_B32_E32 82, R_VSRC(87), 92

    R4_V_LSHLREV_B32_E32 89, R_IMM(2), 0            ; dl * 64 (contiguous F32 b128 store)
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
    R4_COLL_GLOBAL_STORE_B128 89, 12, 56, 32
    R4_COLL_GLOBAL_STORE_B128 89, 16, 56, 48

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
    R4_COLL_GLOBAL_STORE_B128 89, 28, 56, 32
    R4_COLL_GLOBAL_STORE_B128 89, 32, 56, 48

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
