; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/muse_glimmer/kernels/k_gqa_wmma_pf_i8.asm
; Pure-NASM RDNA4 (gfx1201) 8-Wave Cooperative INT8-WMMA Flash-GQA Prefill SDPA
; (32 Q / 2 KV = 16 Q heads per KV head, HD=128, F16 KV cache)
; + SWA-2048 Ring / Global Full Causal + Sigmoid Output Gate + inline Q8_1
;
; Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
;   - Replaces all 16x v_wmma_f32_16x16x16_f16 per 16-pos KV tile with
;     16x v_wmma_i32_16x16x16_iu8 (2x peak WMMA TOPS on RDNA4):
;       * Q[16, 128] quantized once per head -> 16 VGPRs (half of FP16 Q)
;       * K[16, 128] quantized cooperatively per pos -> 2,176 B LDS (stride 136 B, 0 bank conflicts)
;       * S_i32 = K_i8 @ Q_i8^T (8x v_wmma_i32_16x16x16_iu8 neg_lo:[1,1,0])
;       * P_u8 = clamp(rndne(P * 255), 0, 255) (unsigned 0..255 -> 2 VGPRs, 0 bpermutes)
;       * V[16, 128] cooperatively transposed & quantized per dim -> V_T_i8 (stride 24 B, 0 bank conflicts)
;       * O_i32 = V_T_i8 @ P_u8 (8x v_wmma_i32_16x16x16_iu8 neg_lo:[1,0,0])
;       * O += float(O_i32) * (scale_v[d] / 255.0f)
;   - Exact same 56B kernarg ABI, launch grid, and epilogue as k_gqa_wmma_pf.asm
;
; Kernarg (56B):
;   +0x00: u64 out_q8       (Q8_1[B, 128], stride 5120 B)
;   +0x08: u64 qkvg         (float[B, 8704], Q at +0, Gate at +18432, stride 34816 B)
;   +0x10: u64 K_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x18: u64 V_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x20: u64 row_meta     ({u32 pos, u32 slot}[B])
;   +0x28: u32 is_swa
;   +0x2C: u32 slot_bytes
;   +0x30: u32 B
;   +0x34: u32 pad
; Launch: block_x = 256, grid_x = ((B + 7) >> 3) * 2 * 256, lds_bytes = 16384
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

; VOP3P WMMA: signed i8 x signed i8 -> i32 (neg_lo:[1,1,0])
%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3P WMMA: signed i8 x unsigned u8 -> i32 (neg_lo:[1,0,0])
%macro R4_V_WMMA_I32_16X16X16_I8_U8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x38000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_U32_F32_E32 2
    dd (0x7E000E00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B8 3
    dd (0xD8780000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_STORE_B64 3
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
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

; LDS map during cooperative loop (10,432 B total; disjoint K_i8 vs V_T_i8):
;   0     .. 3,071  : V_T_i8[128 dim, 16 pos] (stride 24 B -> 0 bank conflicts on ds_load_b64)
;   3,072 .. 3,583  : scale_v_div255[128] (512 B)
;   4,096 .. 8,191  : V_f16[16 pos, 128] (4,096 B raw coalesced staging)
;   8,192 .. 10,367 : K_i8[16 pos, 128] (stride 136 B -> 0 bank conflicts on ds_load_b64)
;   10,368 .. 10,431: scale_k[16] (64 B)
%define LDS_VT_I8       0
%define LDS_V_SCALE     3072
%define LDS_V_F16       4096
%define LDS_K_I8        8192
%define LDS_K_SCALE     10368

; Quantize 4 floats (f0..f3) using v_inv_s -> packed i8x4 in dst. Clobbers vt0, vt1.
; Uses s25 = 0xFF, s36 = 0x42FE0000 (+127.0f), s37 = 0xC2FE0000 (-127.0f).
%macro QUANT4_I8_PACK 8                 ; dst, f0, f1, f2, f3, v_inv_s, vt0, vt1
    R4_V_MUL_F32_E32     %7, R_VSRC(%2), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 36, %7
    R4_V_MAX_NUM_F32_E32 %7, 37, %7
    R4_V_CVT_I32_F32_E32 %1, R_VSRC(%7)
    R4_V_AND_B32_E32     %1, 25, %1

    R4_V_MUL_F32_E32     %7, R_VSRC(%3), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 36, %7
    R4_V_MAX_NUM_F32_E32 %7, 37, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_AND_B32_E32     %8, 25, %8
    R4_V_LSHLREV_B32_E32 %8, R_IMM(8), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8

    R4_V_MUL_F32_E32     %7, R_VSRC(%4), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 36, %7
    R4_V_MAX_NUM_F32_E32 %7, 37, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_AND_B32_E32     %8, 25, %8
    R4_V_LSHLREV_B32_E32 %8, R_IMM(16), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8

    R4_V_MUL_F32_E32     %7, R_VSRC(%5), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 36, %7
    R4_V_MAX_NUM_F32_E32 %7, 37, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_LSHLREV_B32_E32 %8, R_IMM(24), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8
%endmacro

; Online softmax in log2 domain + pack unsigned P_u8 [0..255] into v[102:103] + O *= alpha
; Input: S_log2[0..7] in v[72:79] (already scaled by q_eff_scale * scale_k and masked).
%macro ONLINE_SOFTMAX_U8_RESCALE 1      ; skip_rescale_label
    ; 1. Tile max across 16 positions (v[72:79] + bpermute xor 16)
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(72), 73
    R4_V_MAX_NUM_F32_E32 105, R_VSRC(74), 75
    R4_V_MAX_NUM_F32_E32 106, R_VSRC(76), 77
    R4_V_MAX_NUM_F32_E32 107, R_VSRC(78), 79
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105
    R4_V_MAX_NUM_F32_E32 106, R_VSRC(106), 107
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 106
    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105      ; v104 = m_tile (log2 domain)

    ; 2. m_new = max(m_run, m_tile); alpha = exp2(m_run - m_new) -> v116; m_run = m_new
    R4_V_MAX_NUM_F32_E32 117, R_VSRC(5), 104        ; v117 = m_new
    R4_V_SUB_F32_E32     116, R_VSRC(5), 117        ; m_run - m_new
    R4_V_EXP_F32_E32     116, R_VSRC(116)           ; v116 = alpha
    R4_V_MOV_B32_E32     5, R_VSRC(117)             ; m_run = m_new

    ; 3. P[r] = exp2(S_log2[r] - m_new)
%assign _r 0
%rep 8
    R4_V_SUB_F32_E32     (72 + _r), R_VSRC(72 + _r), 117
    R4_V_EXP_F32_E32     (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep

    ; 4. l_tile = sum(P[0..15]); l_run = l_run * alpha + l_tile
    R4_V_ADD_F32_E32     104, R_VSRC(72), 73
    R4_V_ADD_F32_E32     105, R_VSRC(74), 75
    R4_V_ADD_F32_E32     106, R_VSRC(76), 77
    R4_V_ADD_F32_E32     107, R_VSRC(78), 79
    R4_V_ADD_F32_E32     104, R_VSRC(104), 105
    R4_V_ADD_F32_E32     106, R_VSRC(106), 107
    R4_V_ADD_F32_E32     104, R_VSRC(104), 106
    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     104, R_VSRC(104), 105
    R4_V_FMAC_F32_E32    104, R_VSRC(6), 116
    R4_V_MOV_B32_E32     6, R_VSRC(104)

    ; 5. Pack unsigned P_u8 = clamp(rndne(P * 255.0f), 0, 255) -> v102 (P[0..3]), v103 (P[4..7])
    R4_S_MOV_B32_LIT     33, 0x437F0000             ; 255.0f
    R4_V_MUL_F32_E32     104, 33, 72
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 102, R_VSRC(104)

    R4_V_MUL_F32_E32     104, 33, 73
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 105, R_VSRC(104)
    R4_V_LSHLREV_B32_E32 105, R_IMM(8), 105
    R4_V_OR_B32_E32      102, R_VSRC(102), 105

    R4_V_MUL_F32_E32     104, 33, 74
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 105, R_VSRC(104)
    R4_V_LSHLREV_B32_E32 105, R_IMM(16), 105
    R4_V_OR_B32_E32      102, R_VSRC(102), 105

    R4_V_MUL_F32_E32     104, 33, 75
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 105, R_VSRC(104)
    R4_V_LSHLREV_B32_E32 105, R_IMM(24), 105
    R4_V_OR_B32_E32      102, R_VSRC(102), 105

    R4_V_MUL_F32_E32     104, 33, 76
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 103, R_VSRC(104)

    R4_V_MUL_F32_E32     104, 33, 77
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 105, R_VSRC(104)
    R4_V_LSHLREV_B32_E32 105, R_IMM(8), 105
    R4_V_OR_B32_E32      103, R_VSRC(103), 105

    R4_V_MUL_F32_E32     104, 33, 78
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 105, R_VSRC(104)
    R4_V_LSHLREV_B32_E32 105, R_IMM(16), 105
    R4_V_OR_B32_E32      103, R_VSRC(103), 105

    R4_V_MUL_F32_E32     104, 33, 79
    R4_V_RNDNE_F32_E32   104, R_VSRC(104)
    R4_V_MIN_NUM_F32_E32 104, 33, 104
    R4_V_CVT_U32_F32_E32 105, R_VSRC(104)
    R4_V_LSHLREV_B32_E32 105, R_IMM(24), 105
    R4_V_OR_B32_E32      103, R_VSRC(103), 105

    ; 6. Rescale O[0..63] *= alpha via VOPD dual_mul_f32 (skip on first tile)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    %1
    R4_V_MOV_B32_E32     117, R_VSRC(116)
%assign _sr 8
%rep 32
    R4_V_DUAL_MUL_F32    _sr, R_VSRC(116), _sr, (_sr + 1), R_VSRC(117), (_sr + 1)
%assign _sr (_sr + 2)
%endrep
%1:
    R4_S_MOV_B32         30, R_IMM(0)
%endmacro

; Issue 2x V_T_i8 ds_load_b64 + 2x INT8 WMMA (signed V_i8 x unsigned P_u8) + F32 scale fold
; Uses v3 = LDS_VT_I8 + m * 24 + half * 8 (stride 24 B, db stride = 16 * 24 = 384 B).
; Uses v98 = LDS_V_SCALE + half * 32 (scale_v_div255[db*16 + half*8 + 0..7], broadcast load).
%macro WMMA_PV_I8_PAIR 2                ; db0, db1
    R4_DS_LOAD_B64       104, 3,   ((%1) * 384)
    R4_DS_LOAD_B64       106, 3,   ((%2) * 384)
    R4_DS_LOAD_B128      108, 98,  ((%1) * 64 + 0)
    R4_DS_LOAD_B128      112, 98,  ((%1) * 64 + 16)
    R4_S_WAIT_DSCNT      3
    R4_V_WMMA_I32_16X16X16_I8_U8 72, R_VSRC(104), R_VSRC(102), R_IMM(0)
    R4_S_WAIT_DSCNT      0
%assign _k 0
%rep 4
    R4_V_CVT_F32_I32_E32 (72 + _k), R_VSRC(72 + _k)
    R4_V_FMAC_F32_E32    (8 + (%1) * 8 + _k), R_VSRC(108 + _k), (72 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_CVT_F32_I32_E32 (76 + _k), R_VSRC(76 + _k)
    R4_V_FMAC_F32_E32    (8 + (%1) * 8 + 4 + _k), R_VSRC(112 + _k), (76 + _k)
%assign _k (_k + 1)
%endrep

    R4_DS_LOAD_B128      108, 98,  ((%2) * 64 + 0)
    R4_DS_LOAD_B128      112, 98,  ((%2) * 64 + 16)
    R4_V_WMMA_I32_16X16X16_I8_U8 72, R_VSRC(106), R_VSRC(102), R_IMM(0)
    R4_S_WAIT_DSCNT      0
%assign _k 0
%rep 4
    R4_V_CVT_F32_I32_E32 (72 + _k), R_VSRC(72 + _k)
    R4_V_FMAC_F32_E32    (8 + (%2) * 8 + _k), R_VSRC(108 + _k), (72 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_CVT_F32_I32_E32 (76 + _k), R_VSRC(76 + _k)
    R4_V_FMAC_F32_E32    (8 + (%2) * 8 + 4 + _k), R_VSRC(112 + _k), (76 + _k)
%assign _k (_k + 1)
%endrep
%endmacro

RDNA4_KERNEL_DESC 256, 56, 16384, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0 .. n_rtiles*2 - 1)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_q8, s[6:7]=qkvg, s[8:9]=Kc, s[10:11]=Vc
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=row_meta, s14=is_swa, s15=slot_bytes
    R4_S_LOAD_B32        38, 0, 48                  ; s38 = B
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        39, 2, R_IMM(1)            ; row_blk = tgid >> 1
    R4_S_LSHL_B32        39, 39, R_IMM(3)           ; s39 = r0 = row_blk * 8 (BQ=8)
    R4_S_AND_B32         18, 2, R_IMM(1)            ; s18 = kvh (0 or 1)

    ; wave_id = tid >> 5 -> s17 (0..7); row = r0 + wave_id -> s16
    R4_V_LSHRREV_B32_E32 112, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 17, 112
    R4_S_ADD_CO_U32      16, 39, 17                 ; s16 = row

    ; Check cooperative eligibility: (r0 + 7 < B) && same slot_id && 0 <= pos7-pos0 <= 15 && monotone
    R4_S_MOV_B32         40, R_IMM(0)               ; s40 = is_coop = 0
    R4_S_ADD_CO_U32      19, 39, R_IMM(7)
    R4_S_CMP_LT_U32      19, 38
    R4_S_CBRANCH_SCC0    .coop_chk_done

    R4_S_LSHL_B32        19, 39, R_IMM(3)
    R4_S_ADD_CO_U32      32, 12, 19
    R4_S_ADD_CO_CI_U32   33, 13, R_IMM(0)
    R4_S_LOAD_B256       40, 32, 0
    R4_S_LOAD_B256       48, 32, 32
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      41, 43
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_EQ_U32      41, 45
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_EQ_U32      41, 47
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_EQ_U32      41, 49
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_EQ_U32      41, 51
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_EQ_U32      41, 53
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_EQ_U32      41, 55
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      42, 40
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      44, 42
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      46, 44
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      48, 46
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      50, 48
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      52, 50
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      54, 52
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_SUB_CO_U32      19, 54, 40
    R4_S_CMP_LT_U32      19, R_IMM(16)
    R4_S_CBRANCH_SCC0    .not_coop

    R4_S_MOV_B32         46, 40                     ; s46 = pos_min_wg = p0
    R4_S_MOV_B32         28, 54                     ; s28 = pos_max_wg = p7
    R4_S_MOV_B32         40, R_IMM(1)               ; is_coop = 1
    R4_S_BRANCH          .coop_chk_done
.not_coop:
    R4_S_MOV_B32         40, R_IMM(0)
.coop_chk_done:

    R4_S_CMP_LT_U32      16, 38
    R4_S_CBRANCH_SCC1    .row_in_bounds
    R4_S_ENDPGM
.row_in_bounds:

    ; Load own {cur_pos (s20), slot_id (s21)}
    R4_S_LSHL_B32        19, 16, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B64        20, 12, 0
    R4_S_WAIT_KMCNT      0

    ; Offset out_q8 += row * 5120
    R4_S_MOV_B32_LIT     19, 5120
    R4_S_MUL_I32         19, 16, 19
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Offset qkvg += row * 34816 + kvh * 8192; Gate = Q + 18432
    R4_S_MOV_B32_LIT     19, 34816
    R4_S_MUL_I32         19, 16, 19
    R4_S_LSHL_B32        32, 18, R_IMM(13)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     19, 18432
    R4_S_ADD_CO_U32      22, 6, 19
    R4_S_ADD_CO_CI_U32   23, 7, R_IMM(0)

    ; Offset K_cache, V_cache by slot_id * slot_bytes + kvh * 256
    R4_S_MUL_I32         19, 21, 15
    R4_S_LSHL_B32        32, 18, R_IMM(8)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Per-lane constants
    R4_V_AND_B32_E32     112, R_IMM(31), 0          ; lane (0..31)
    R4_V_AND_B32_E32     1, R_IMM(15), 112          ; v1 = m = col (0..15)
    R4_V_LSHRREV_B32_E32 74, R_IMM(4), 112          ; v74 = half (0 or 1)
    R4_V_XOR_B32_E32     4, R_IMM(16), 112
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = (lane ^ 16) * 4

    ; Scalar quant constants (kept live across entire loop)
    R4_S_MOV_B32_LIT     25, 0xFF
    R4_S_MOV_B32_LIT     34, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     35, 0xFFFF                 ; lo16 mask
    R4_S_MOV_B32_LIT     36, 0x42FE0000             ; +127.0f
    R4_S_MOV_B32_LIT     37, 0xC2FE0000             ; -127.0f

    ; -------------------------------------------------------------------------
    ; Quantize Q [16 Q heads, 128 F32] ONCE -> Q_i8 in v[80:95] (16 VGPRs)
    ; and v96 = (amax_q / 127.0f) * (1/sqrt(128)) * log2(e)
    ; -------------------------------------------------------------------------
    R4_V_LSHLREV_B32_E32 72, R_IMM(9), 1            ; col * 512
    R4_V_LSHLREV_B32_E32 75, R_IMM(5), 74           ; half * 32
    R4_V_ADD_NC_U32_E32  72, R_VSRC(72), 75         ; Q addr for (col, half)
    R4_V_MOV_B32_E32     104, R_IMM(0)              ; local amax_q = 0

%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  108, 72, 6, (_db * 64 + 0)
    R4_GLOBAL_LOAD_B128  112, 72, 6, (_db * 64 + 16)
    R4_S_WAIT_LOADCNT    0
%assign _j 0
%rep 8
    R4_V_AND_B32_E32     105, 34, (108 + _j)
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105
%assign _j (_j + 1)
%endrep
%assign _db (_db + 1)
%endrep

    ; Combine half=0 and half=1 amax_q across lane ^ 16
    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105      ; v104 = amax_q[h]

    ; v96 = (amax_q / 127.0f) * (log2(e) / sqrt(128)) = amax_q * 0x3A839B24
    R4_V_MUL_F32_LIT     96, 0x3A839B24, 104
    ; v106 = inv_sq = (amax_q > 0) ? 127.0f / amax_q : 0
    R4_V_RCP_F32_E32     106, R_VSRC(104)
    R4_V_MUL_F32_E32     106, 36, 106
    R4_V_CMP_LT_F32_E32  R_IMM(0), 104
    R4_V_CNDMASK_B32_E32 106, R_IMM(0), 106

    ; Pass 2 (100% L1$ hit): quantize Q -> Q_i8 in v[80:95]
%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  108, 72, 6, (_db * 64 + 0)
    R4_GLOBAL_LOAD_B128  112, 72, 6, (_db * 64 + 16)
    R4_S_WAIT_LOADCNT    0
    QUANT4_I8_PACK       (80 + _db * 2 + 0), 108, 109, 110, 111, 106, 104, 105
    QUANT4_I8_PACK       (80 + _db * 2 + 1), 112, 113, 114, 115, 106, 104, 105
%assign _db (_db + 1)
%endrep

    ; Compute own t_start -> s26
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .own_ts_done
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC0    .own_ts_done
    R4_S_MOV_B32_LIT     19, 2047
    R4_S_SUB_CO_U32      26, 20, 19
.own_ts_done:

    ; Initialize O[0..63] = 0, m_run (v5) = -2^99, l_run (v6) = 0
%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_S_MOV_B32_LIT     27, 4095
    R4_S_MOV_B32_LIT     29, 0xF1000000
    R4_S_MOV_B32         30, R_IMM(1)               ; first_tile = 1

    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fallback_path

    ; =========================================================================
    ; FAST 8-WAVE COOPERATIVE INT8-WMMA PATH (strictly interior tiles only so
    ; V_T_i8 per-dim amax never sees future or out-of-window positions, making
    ; cooperative output bit-identical to fallback regardless of row%8/batch)
    ; =========================================================================
    R4_S_MOV_B32         47, R_IMM(0)               ; s47 = coop_start = 0
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .coop_enter
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      28, 19
    R4_S_CBRANCH_SCC0    .coop_enter
    ; SWA with max_pos >= 2048: coop_start = align_up_16(max_pos - 2047) = (max_pos - 2032) & ~15
    R4_S_MOV_B32_LIT     19, 2032
    R4_S_SUB_CO_U32      47, 28, 19
    R4_S_LSHR_B32        47, 47, R_IMM(4)
    R4_S_LSHL_B32        47, 47, R_IMM(4)
    ; Process any per-wave left SWA boundary tile(s) [align_down_16(s26) .. s47-1] via private LDS
    R4_S_LSHR_B32        24, 26, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)
    R4_S_SUB_CO_U32      48, 47, R_IMM(1)
    R4_S_CMP_GE_U32      48, 24
    R4_S_CBRANCH_SCC1    .fb_setup
.swa_left_done:
    R4_S_BARRIER

.coop_enter:
    R4_S_MOV_B32         24, 47
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      46, 19
    R4_S_CBRANCH_SCC0    .fb_from_coop

    ; Precompute cooperative LDS addresses:
    ;   v2   = LDS_K_I8 + m * 136 + half * 8            (K_i8 WMMA A read, 0 bank conflicts)
    ;   v3   = LDS_VT_I8 + m * 24 + half * 8            (V_T_i8 WMMA A read, 0 bank conflicts)
    ;   v7   = LDS_K_I8 + pos_t * 136 + col_t * 8       (K_i8 store)
    ;   v97  = LDS_K_SCALE + half * 32                  (scale_k broadcast read)
    ;   v98  = LDS_V_SCALE + half * 32                  (scale_v_div255 broadcast read)
    ;   v99  = LDS_V_F16 + pos_t * 256 + col_t * 16     (raw V_f16 store)
    ;   v100 = LDS_V_F16 + (tid & 15) * 256 + (tid >> 4) * 16  (transposed V_f16 read)
    ;   v101 = LDS_VT_I8 + ((tid >> 4) * 8) * 24 + (tid & 15)  (transposed V_T_i8 b8 store)
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112         ; half (0 or 1)

    R4_S_MOV_B32_LIT     19, 136
    R4_V_MUL_LO_U32      2, 19, R_VSRC(1)           ; m * 136
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 112         ; half * 8
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 113
    R4_V_MOV_B32_LIT     114, LDS_K_I8
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 114          ; v2

    R4_V_MUL_LO_U32      3, R_IMM(24), R_VSRC(1)    ; m * 24
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113          ; v3 (LDS_VT_I8 = 0)

    R4_V_LSHLREV_B32_E32 97, R_IMM(5), 112          ; half * 32
    R4_V_MOV_B32_LIT     114, LDS_V_SCALE
    R4_V_ADD_NC_U32_E32  98, R_VSRC(97), 114        ; v98
    R4_V_MOV_B32_LIT     114, LDS_K_SCALE
    R4_V_ADD_NC_U32_E32  97, R_VSRC(97), 114        ; v97

    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 0           ; pos_t = tid >> 4 (0..15)
    R4_V_AND_B32_E32     114, R_IMM(15), 0          ; col_t = tid & 15 (0..15)
    R4_V_MUL_LO_U32      7, 19, R_VSRC(113)         ; pos_t * 136
    R4_V_LSHLREV_B32_E32 115, R_IMM(3), 114         ; col_t * 8
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 115
    R4_V_MOV_B32_LIT     115, LDS_K_I8
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 115          ; v7

    R4_V_LSHLREV_B32_E32 99, R_IMM(8), 113          ; pos_t * 256
    R4_V_LSHLREV_B32_E32 115, R_IMM(4), 114         ; col_t * 16
    R4_V_ADD_NC_U32_E32  99, R_VSRC(99), 115
    R4_V_MOV_B32_LIT     115, LDS_V_F16
    R4_V_ADD_NC_U32_E32  99, R_VSRC(99), 115        ; v99

    R4_V_LSHLREV_B32_E32 100, R_IMM(8), 114         ; (tid & 15) * 256
    R4_V_LSHLREV_B32_E32 115, R_IMM(4), 113         ; (tid >> 4) * 16
    R4_V_ADD_NC_U32_E32  100, R_VSRC(100), 115
    R4_V_MOV_B32_LIT     115, LDS_V_F16
    R4_V_ADD_NC_U32_E32  100, R_VSRC(100), 115      ; v100

    R4_S_MOV_B32_LIT     19, 192                    ; 8 dims * 24 B
    R4_V_MUL_LO_U32      101, 19, R_VSRC(113)       ; (tid >> 4) * 192
    R4_V_ADD_NC_U32_E32  101, R_VSRC(101), 114      ; v101 (+ t)

.coop_loop:
    ; 1. Coalesced K_f16 (v112..v115) + overlapped V_f16 (v120..v123) global loads
    ;    (strictly interior tile: s26 <= t_blk and t_blk + 15 <= s46 <= s20 for all 8 waves)
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  112, 24, 112               ; t_abs = t_blk + pos_t

    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .coop_nowrap
    R4_V_AND_B32_E32     112, 27, 112
.coop_nowrap:
    R4_V_LSHLREV_B32_E32 112, R_IMM(9), 112
    R4_V_AND_B32_E32     113, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 113, R_IMM(4), 113
    R4_V_ADD_NC_U32_E32  116, R_VSRC(112), 113

    R4_GLOBAL_LOAD_B128  112, 116, 8,  0            ; K_f16 (8 f16)
    R4_GLOBAL_LOAD_B128  120, 116, 10, 0            ; V_f16 (8 f16, overlapped)

.coop_k_quant:
    ; Wait for K_f16 (V_f16 remains in flight) -> unpack 8 f16 -> 8 f32 in v[104:111]
    R4_S_WAIT_LOADCNT    1
%assign _k 0
%rep 4
    R4_V_AND_B32_E32     116, 35, (112 + _k)
    R4_V_LSHRREV_B32_E32 117, R_IMM(16), (112 + _k)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 0), R_VSRC(116)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 1), R_VSRC(117)
%assign _k (_k + 1)
%endrep

    ; Per-position maxabs across all 16 lanes of half-wave (4 DPP max, zero bpermutes)
    R4_V_AND_B32_E32     112, 34, 104
%assign _k 1
%rep 7
    R4_V_AND_B32_E32     113, 34, (104 + _k)
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(112), 113
%assign _k (_k + 1)
%endrep
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x00B1
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x004E
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0164
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0168      ; v112 = amax_k[pos_t]

    ; scale_k = amax_k / 127.0f -> v113; inv_sk = (amax_k > 0) ? 127/amax_k : 0 -> v114
    R4_V_MUL_F32_LIT     113, 0x3C010204, 112
    R4_V_RCP_F32_E32     114, R_VSRC(112)
    R4_V_MUL_F32_E32     114, 36, 114
    R4_V_CMP_LT_F32_E32  R_IMM(0), 112
    R4_V_CNDMASK_B32_E32 114, R_IMM(0), 114

    ; Quantize 8 floats -> 2 dwords (v116, v117) -> store K_i8 to LDS_K_I8
    QUANT4_I8_PACK       116, 104, 105, 106, 107, 114, 115, 118
    QUANT4_I8_PACK       117, 108, 109, 110, 111, 114, 115, 118
    R4_DS_STORE_B64      7, 116, 0

    ; Lane (tid & 15) == 0 writes scale_k[pos_t] -> LDS_K_SCALE
    R4_V_AND_B32_E32     115, R_IMM(15), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 115
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_V_LSHRREV_B32_E32 115, R_IMM(4), 0           ; pos_t
    R4_V_LSHLREV_B32_E32 115, R_IMM(2), 115         ; pos_t * 4
    R4_DS_STORE_B32      115, 113, LDS_K_SCALE
    R4_S_MOV_B32         S_EXEC_LO, 32

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 2. Skip S & softmax if wave has 0 valid positions in [t_blk..t_blk+15]
    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC0    .coop_v_store
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      19, 26
    R4_S_CBRANCH_SCC0    .coop_v_store

    ; 3. S_i32 = K_i8 @ Q_i8^T via 8x v_wmma_i32_16x16x16_iu8 (ping-pong v104:105 & v106:107)
    R4_DS_LOAD_B64       104, 2, 0
    R4_DS_LOAD_B64       106, 2, 16
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(80), R_IMM(0)
    R4_DS_LOAD_B64       104, 2, 32
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(82), R_VSRC(72)
    R4_DS_LOAD_B64       106, 2, 48
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(84), R_VSRC(72)
    R4_DS_LOAD_B64       104, 2, 64
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(86), R_VSRC(72)
    R4_DS_LOAD_B64       106, 2, 80
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(88), R_VSRC(72)
    R4_DS_LOAD_B64       104, 2, 96
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(90), R_VSRC(72)
    R4_DS_LOAD_B64       106, 2, 112
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(92), R_VSRC(72)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(94), R_VSRC(72)

    ; Broadcast-load scale_k[half*8 + 0..7] -> v[108:115], convert S_i32 -> S_log2
    R4_DS_LOAD_B128      108, 97, 0
    R4_DS_LOAD_B128      112, 97, 16
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _r), R_VSRC(72 + _r)
    R4_V_MUL_F32_E32     (108 + _r), R_VSRC(108 + _r), 96
    R4_V_MUL_F32_E32     (72 + _r), R_VSRC(72 + _r), (108 + _r)
%assign _r (_r + 1)
%endrep

    ; Causal / SWA mask check
    R4_S_CMP_GE_U32      24, 26
    R4_S_CBRANCH_SCC0    .coop_mask
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC1    .coop_softmax

.coop_mask:
    R4_V_AND_B32_E32     118, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 118, R_IMM(1), 118
    R4_V_ADD_NC_U32_E32  118, 24, 118
    R4_V_MOV_B32_E32     117, 29
%assign _r 0
%rep 8
    R4_V_CMP_LE_U32_E32  26, 118
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 118
    R4_S_AND_B32         S_VCC_LO, S_VCC_LO, 31
    R4_V_CNDMASK_B32_E32 (72 + _r), R_VSRC(117), (72 + _r)
%if _r < 7
    R4_V_ADD_NC_U32_E32  118, R_IMM(1), 118
%endif
%assign _r (_r + 1)
%endrep

.coop_softmax:
    ONLINE_SOFTMAX_U8_RESCALE .coop_skip_resc

.coop_v_store:
    ; 4. Store prefetched V_f16 -> LDS_V_F16 (4096..8191) + barrier
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     99, 120, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 5. Cooperative transpose + per-dim V quantization:
    ;    16 half-waves (hw = tid >> 4 = 0..15) x 16 lanes (t = tid & 15 = 0..15).
    ;    Each thread loads V[t, hw*8 .. hw*8+7] (8 f16) from LDS_V_F16, computes
    ;    per-dim amax_v[d] across t=0..15 via 4 DPP max, stores V_T_i8[d, t] to LDS_VT_I8
    ;    (stride 24 B) and scale_v[d]/255.0f to LDS_V_SCALE
    R4_DS_LOAD_B128      112, 100, 0
    R4_S_WAIT_DSCNT      0

    ; Unpack 8 f16 -> 8 f32 in v[104:111]
%assign _k 0
%rep 4
    R4_V_AND_B32_E32     116, 35, (112 + _k)
    R4_V_LSHRREV_B32_E32 117, R_IMM(16), (112 + _k)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 0), R_VSRC(116)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 1), R_VSRC(117)
%assign _k (_k + 1)
%endrep

    ; Prepare scale_v store address for t == 0: LDS_V_SCALE + (tid >> 4) * 32
    R4_V_LSHRREV_B32_E32 118, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 118, R_IMM(5), 118         ; hw * 32
    R4_V_MOV_B32_LIT     119, LDS_V_SCALE
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119
    R4_V_AND_B32_E32     119, R_IMM(15), 0          ; t = tid & 15
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 119
    R4_S_MOV_B32         31, S_VCC_LO               ; s31 = (t == 0) mask

%assign _d 0
%rep 8
    ; amax_v[d] across t=0..15 in 4 DPP max instructions
    R4_V_AND_B32_E32     112, 34, (104 + _d)
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x00B1
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x004E
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0164
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0168      ; v112 = amax_v[hw*8 + _d]

    ; scale_v_div255 = amax_v / (127.0f * 255.0f) = amax_v * (1/32385.0f = 0x38018388)
    R4_V_MUL_F32_LIT     113, 0x38018388, 112
    R4_S_AND_SAVEEXEC_B32 32, 31
    R4_DS_STORE_B32      118, 113, (_d * 4)
    R4_S_MOV_B32         S_EXEC_LO, 32

    ; inv_sv = (amax_v > 0) ? 127.0f / amax_v : 0 -> v114
    R4_V_RCP_F32_E32     114, R_VSRC(112)
    R4_V_MUL_F32_E32     114, 36, 114
    R4_V_CMP_LT_F32_E32  R_IMM(0), 112
    R4_V_CNDMASK_B32_E32 114, R_IMM(0), 114

    ; q_v = clamp(rndne(val * inv_sv), -127, 127) -> ds_store_b8 at v101 + _d * 24
    R4_V_MUL_F32_E32     115, R_VSRC(104 + _d), 114
    R4_V_RNDNE_F32_E32   115, R_VSRC(115)
    R4_V_MIN_NUM_F32_E32 115, 36, 115
    R4_V_MAX_NUM_F32_E32 115, 37, 115
    R4_V_CVT_I32_F32_E32 115, R_VSRC(115)
    R4_DS_STORE_B8       101, 115, (_d * 24)
%assign _d (_d + 1)
%endrep

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 6. O += (V_T_i8 @ P_u8) * scale_v_div255 (skip if 0 valid positions)
    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC0    .coop_next_blk
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      19, 26
    R4_S_CBRANCH_SCC0    .coop_next_blk

    WMMA_PV_I8_PAIR      0, 1
    WMMA_PV_I8_PAIR      2, 3
    WMMA_PV_I8_PAIR      4, 5
    WMMA_PV_I8_PAIR      6, 7

.coop_next_blk:
    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      46, 19
    R4_S_CBRANCH_SCC1    .coop_loop

    R4_S_BARRIER
.fb_from_coop:
    ; Diagonal right-boundary tile(s) [s24 .. s20] via private 2 KiB LDS (strictly causal)
    R4_S_MOV_B32         48, 20
    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC0    .epilogue
    R4_S_BRANCH          .fb_setup

    ; =========================================================================
    ; BARRIER-FREE FALLBACK PATH (<=1% tail or multi-slot boundary WGs)
    ; Each active wave uses only its private 2 KiB LDS slice (wave_id * 2048)
    ; =========================================================================
.fallback_path:
    R4_S_LSHR_B32        24, 26, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)
    R4_S_MOV_B32         48, 20
.fb_setup:
    R4_S_LSHL_B32        32, 17, R_IMM(11)          ; s32 = wave_id * 2048 (private 2 KiB LDS)
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112         ; half (0 or 1)
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 112           ; v7 = half * 8

    ; Private LDS layout (2,048 B/wave, 2 passes of 64 dims for V_T_i8):
    ;   +0    .. +1023 : V_f16[16 pos, 32] / V_T_i8[64 dim, 16 pos] (stride 16 B)
    ;   +1024 .. +1279 : scale_v_div255[64] (256 B)
    ;   +1280 .. +1343 : scale_k[16] (64 B)
    R4_V_LSHLREV_B32_E32 97, R_IMM(5), 112          ; half * 32
    R4_V_MOV_B32_LIT     113, 1280
    R4_V_ADD_NC_U32_E32  97, R_VSRC(97), 113
    R4_V_ADD_NC_U32_E32  97, 32, 97                 ; v97 = wave_lds + 1280 + half * 32

    R4_V_LSHLREV_B32_E32 98, R_IMM(5), 112          ; half * 32
    R4_V_MOV_B32_LIT     113, 1024
    R4_V_ADD_NC_U32_E32  98, R_VSRC(98), 113
    R4_V_ADD_NC_U32_E32  98, 32, 98                 ; v98 = wave_lds + 1024 + half * 32

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; m * 16
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 112         ; half * 8
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113
    R4_V_ADD_NC_U32_E32  3, 32, 3                   ; v3 = wave_lds + m * 16 + half * 8

.fb_loop:
    R4_V_ADD_NC_U32_E32  124, 24, 1                 ; t = t_blk + m
    R4_V_CMP_LE_U32_E32  26, 124
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 124
    R4_S_AND_B32         28, S_VCC_LO, 31           ; valid_kv_mask
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fb_nowrap
    R4_V_AND_B32_E32     124, 27, 124
.fb_nowrap:
    R4_V_LSHLREV_B32_E32 124, R_IMM(9), 124
    R4_V_LSHLREV_B32_E32 118, R_IMM(1), 7           ; half * 16
    R4_V_ADD_NC_U32_E32  124, R_VSRC(124), 118      ; v124 = v_k_base

    ; Pass 1: find amax_k[m] across all 128 dims (compact loop db=0..7)
    R4_V_MOV_B32_E32     125, R_IMM(0)              ; local amax_k = 0
    R4_V_MOV_B32_E32     126, R_VSRC(124)           ; running k offset
    R4_S_MOV_B32         33, R_IMM(0)
.fb_kamax_lp:
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     115, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B128  112, 126, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
%assign _k 0
%rep 4
    R4_V_AND_B32_E32     116, 35, (112 + _k)
    R4_V_LSHRREV_B32_E32 117, R_IMM(16), (112 + _k)
    R4_V_CVT_F32_F16_E32 116, R_VSRC(116)
    R4_V_CVT_F32_F16_E32 117, R_VSRC(117)
    R4_V_AND_B32_E32     116, 34, 116
    R4_V_AND_B32_E32     117, 34, 117
    R4_V_MAX_NUM_F32_E32 125, R_VSRC(125), 116
    R4_V_MAX_NUM_F32_E32 125, R_VSRC(125), 117
%assign _k (_k + 1)
%endrep
    R4_V_ADD_NC_U32_E32  126, R_IMM(32), 126
    R4_S_ADD_CO_U32      33, 33, R_IMM(1)
    R4_S_CMP_LT_U32      33, R_IMM(8)
    R4_S_CBRANCH_SCC1    .fb_kamax_lp

    R4_DS_BPERMUTE_B32   116, 4, 125
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 125, R_VSRC(125), 116      ; v125 = amax_k[m]

    ; Store scale_k[m] = amax_k / 127.0f to wave_lds + 1280 + m*4 (half==0 only)
    R4_V_MUL_F32_LIT     116, 0x3C010204, 125
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_V_LSHLREV_B32_E32 117, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  117, 32, 117
    R4_DS_STORE_B32      117, 116, 1280
    R4_S_MOV_B32         S_EXEC_LO, 31

    ; v126 = inv_sk
    R4_V_RCP_F32_E32     126, R_VSRC(125)
    R4_V_MUL_F32_E32     126, 36, 126
    R4_V_CMP_LT_F32_E32  R_IMM(0), 125
    R4_V_CNDMASK_B32_E32 126, R_IMM(0), 126

    ; Pass 2: quantize K_f16 -> K_i8 into private LDS (wave_lds + 0..1023, 64 B/db -> wait: 16*16=256B/db)
    ; Even simpler: 2x4 loop using wave_lds + 0..1023 for 4 dbs at a time (16 pos * 64 B = 1,024 B)
    ; Or direct in-register loop writing K_i8[db] into wave_lds[0..255] -> only 1 copy of QUANT4
    R4_V_MOV_B32_E32     127, R_VSRC(124)           ; running k offset
    R4_V_LSHLREV_B32_E32 125, R_IMM(4), 1           ; m * 16
    R4_V_ADD_NC_U32_E32  125, R_VSRC(125), 7        ; m * 16 + half * 8
    R4_V_ADD_NC_U32_E32  125, 32, 125               ; wave_lds + m*16 + half*8 (256 B per db)
    R4_S_MOV_B32         33, R_IMM(0)               ; pass = 0..1 (4 dbs = 1024 B each)
.fb_kpass:
    R4_V_MOV_B32_E32     101, R_VSRC(125)           ; running LDS dst
    R4_S_MOV_B32         19, R_IMM(0)               ; ldb = 0..3
.fb_kq_lp:
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     115, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B128  112, 127, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
%assign _k 0
%rep 4
    R4_V_AND_B32_E32     116, 35, (112 + _k)
    R4_V_LSHRREV_B32_E32 117, R_IMM(16), (112 + _k)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 0), R_VSRC(116)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 1), R_VSRC(117)
%assign _k (_k + 1)
%endrep
    QUANT4_I8_PACK       116, 104, 105, 106, 107, 126, 118, 119
    QUANT4_I8_PACK       117, 108, 109, 110, 111, 126, 118, 119
    R4_DS_STORE_B64      101, 116, 0
    R4_V_ADD_NC_U32_E32  127, R_IMM(32), 127
    R4_V_MOV_B32_LIT     118, 256
    R4_V_ADD_NC_U32_E32  101, R_VSRC(101), 118
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, R_IMM(4)
    R4_S_CBRANCH_SCC1    .fb_kq_lp
    R4_S_WAIT_DSCNT      0

    R4_S_CMP_EQ_U32      33, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fb_kwmma_hi
    R4_DS_LOAD_B64       104, 3, 0
    R4_DS_LOAD_B64       106, 3, 256
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(80), R_IMM(0)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(82), R_VSRC(72)
    R4_DS_LOAD_B64       104, 3, 512
    R4_DS_LOAD_B64       106, 3, 768
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(84), R_VSRC(72)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(86), R_VSRC(72)
    R4_S_MOV_B32         33, R_IMM(1)
    R4_S_BRANCH          .fb_kpass
.fb_kwmma_hi:
    R4_DS_LOAD_B64       104, 3, 0
    R4_DS_LOAD_B64       106, 3, 256
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(88), R_VSRC(72)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(90), R_VSRC(72)
    R4_DS_LOAD_B64       104, 3, 512
    R4_DS_LOAD_B64       106, 3, 768
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(92), R_VSRC(72)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(94), R_VSRC(72)

    R4_DS_LOAD_B128      108, 97, 0
    R4_DS_LOAD_B128      112, 97, 16
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _r), R_VSRC(72 + _r)
    R4_V_MUL_F32_E32     (108 + _r), R_VSRC(108 + _r), 96
    R4_V_MUL_F32_E32     (72 + _r), R_VSRC(72 + _r), (108 + _r)
%assign _r (_r + 1)
%endrep

    R4_S_CMP_GE_U32      24, 26
    R4_S_CBRANCH_SCC0    .fb_mask
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC1    .fb_softmax
.fb_mask:
    R4_V_ADD_NC_U32_E32  118, 24, 7
    R4_V_MOV_B32_E32     117, 29
%assign _r 0
%rep 8
    R4_V_CMP_LE_U32_E32  26, 118
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 118
    R4_S_AND_B32         S_VCC_LO, S_VCC_LO, 31
    R4_V_CNDMASK_B32_E32 (72 + _r), R_VSRC(117), (72 + _r)
%if _r < 7
    R4_V_ADD_NC_U32_E32  118, R_IMM(1), 118
%endif
%assign _r (_r + 1)
%endrep

.fb_softmax:
    ONLINE_SOFTMAX_U8_RESCALE .fb_skip_resc

    ; Fallback V: 2 passes x 4 dim blocks (1,024 B V_T_i8 + 256 B scale_v per pass; compact 1x loop)
    R4_V_MOV_B32_E32     127, R_VSRC(124)           ; running V global offset
    R4_S_MOV_B32         41, R_IMM(0)               ; pass = 0 (db=0..3) or 1 (db=4..7)
.fb_vpass:
    R4_V_LSHLREV_B32_E32 101, R_IMM(4), 7           ; half * 128
    R4_V_ADD_NC_U32_E32  101, R_VSRC(101), 1        ; + t
    R4_V_ADD_NC_U32_E32  101, 32, 101               ; wave_lds + half*128 + t (step +256 per ldb)

    R4_V_LSHLREV_B32_E32 118, R_IMM(2), 7           ; half * 32
    R4_V_MOV_B32_LIT     119, 1024
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119
    R4_V_ADD_NC_U32_E32  118, 32, 118               ; wave_lds + 1024 + half*32 (step +64 per ldb)

    R4_S_MOV_B32         19, R_IMM(0)               ; ldb = 0..3
.fb_vq_lp:
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     115, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B128  112, 127, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
%assign _k 0
%rep 4
    R4_V_AND_B32_E32     116, 35, (112 + _k)
    R4_V_LSHRREV_B32_E32 117, R_IMM(16), (112 + _k)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 0), R_VSRC(116)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 1), R_VSRC(117)
%assign _k (_k + 1)
%endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1                ; t == 0?
    R4_S_MOV_B32         33, S_VCC_LO
%assign _d 0
%rep 8
    R4_V_AND_B32_E32     112, 34, (104 + _d)
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x00B1
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x004E
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0164
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0168
    R4_V_MUL_F32_LIT     113, 0x38018388, 112
    R4_S_AND_SAVEEXEC_B32 31, 33
    R4_DS_STORE_B32      118, 113, (_d * 4)
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_V_RCP_F32_E32     114, R_VSRC(112)
    R4_V_MUL_F32_E32     114, 36, 114
    R4_V_CMP_LT_F32_E32  R_IMM(0), 112
    R4_V_CNDMASK_B32_E32 114, R_IMM(0), 114
    R4_V_MUL_F32_E32     115, R_VSRC(104 + _d), 114
    R4_V_RNDNE_F32_E32   115, R_VSRC(115)
    R4_V_MIN_NUM_F32_E32 115, 36, 115
    R4_V_MAX_NUM_F32_E32 115, 37, 115
    R4_V_CVT_I32_F32_E32 115, R_VSRC(115)
    R4_DS_STORE_B8       101, 115, (_d * 16)
%assign _d (_d + 1)
%endrep
    R4_V_ADD_NC_U32_E32  127, R_IMM(32), 127
    R4_V_MOV_B32_LIT     119, 256
    R4_V_ADD_NC_U32_E32  101, R_VSRC(101), 119
    R4_V_ADD_NC_U32_E32  118, R_IMM(64), 118
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, R_IMM(4)
    R4_S_CBRANCH_SCC1    .fb_vq_lp
    R4_S_WAIT_DSCNT      0

%macro FB_PV_1 2                        ; db_out, ldb (0..3)
    R4_DS_LOAD_B64       104, 3, ((%2) * 256)
    R4_DS_LOAD_B128      108, 98, ((%2) * 64 + 0)
    R4_DS_LOAD_B128      112, 98, ((%2) * 64 + 16)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8_U8 72, R_VSRC(104), R_VSRC(102), R_IMM(0)
%assign _k 0
%rep 4
    R4_V_CVT_F32_I32_E32 (72 + _k), R_VSRC(72 + _k)
    R4_V_FMAC_F32_E32    (8 + (%1) * 8 + _k), R_VSRC(108 + _k), (72 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_CVT_F32_I32_E32 (76 + _k), R_VSRC(76 + _k)
    R4_V_FMAC_F32_E32    (8 + (%1) * 8 + 4 + _k), R_VSRC(112 + _k), (76 + _k)
%assign _k (_k + 1)
%endrep
%endmacro

    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fb_vwmma_hi
    FB_PV_1              0, 0
    FB_PV_1              1, 1
    FB_PV_1              2, 2
    FB_PV_1              3, 3
    R4_S_MOV_B32         41, R_IMM(1)
    R4_S_BRANCH          .fb_vpass
.fb_vwmma_hi:
    FB_PV_1              4, 0
    FB_PV_1              5, 1
    FB_PV_1              6, 2
    FB_PV_1              7, 3

    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_GE_U32      48, 24
    R4_S_CBRANCH_SCC1    .fb_loop
    R4_S_CMP_EQ_U32      48, 20
    R4_S_CBRANCH_SCC0    .swa_left_done

    ; =========================================================================
    ; PARALLEL 8-WAVE EPILOGUE (Identical to k_gqa_wmma_pf.asm)
    ; =========================================================================
.epilogue:
    R4_V_RCP_F32_E32     116, R_VSRC(6)
    R4_V_MOV_B32_E32     117, R_VSRC(116)

    R4_S_LSHL_B32        28, 17, R_IMM(11)          ; wave_id * 2048
    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 112
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 112

    R4_V_LSHLREV_B32_E32 118, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 119, R_IMM(5), 113
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119
    R4_V_ADD_NC_U32_E32  118, 28, 118

%assign _r 8
%rep 32
    R4_V_DUAL_MUL_F32    _r, R_VSRC(116), _r, (_r + 1), R_VSRC(117), (_r + 1)
%assign _r (_r + 2)
%endrep

    R4_S_MOV_B32_LIT     29, 128
    R4_S_MOV_B32_LIT     30, 512

%macro EPILOGUE_CHUNK 1
    %assign _ob0 (8 + (%1) * 16)
    %assign _ob1 (_ob0 + 8)
    R4_DS_STORE_B128     118, (_ob0 + 0), 0
    R4_DS_STORE_B128     118, (_ob0 + 4), 16
    R4_DS_STORE_B128     118, (_ob1 + 0), 64
    R4_DS_STORE_B128     118, (_ob1 + 4), 80
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_NC_U32_E32  7, 28, 2
    R4_S_MOV_B32         24, 22
    R4_S_MOV_B32         25, 23
    R4_S_LSHL_B32        19, 18, R_IMM(4)
    R4_S_MOV_B32         26, R_IMM(0)
%%ch_lp:
    R4_DS_LOAD_B32       114, 7, 0
    R4_GLOBAL_LOAD_B32   115, 2, 24, ((%1) * 128)
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0

    R4_V_MUL_F32_LIT     115, 0xBFB8AA3B, 115
    R4_V_EXP_F32_E32     115, R_VSRC(115)
    R4_V_ADD_F32_E32     115, R_F1, 115
    R4_V_RCP_F32_E32     115, R_VSRC(115)
    R4_V_MUL_F32_E32     114, R_VSRC(114), 115

    R4_S_LSHL_B32        27, 19, R_IMM(7)
%if (%1) > 0
    R4_S_MOV_B32_LIT     31, ((%1) * 32)
    R4_S_ADD_CO_U32      27, 27, 31
%endif
    R4_V_AND_B32_E32     6, R_IMM(31), 0
    R4_V_ADD_NC_U32_E32  6, 27, 6

    WAVE32_QUANT_Q8_1    114, 6, 4, 80, 32

    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, R_IMM(16)
    R4_S_CBRANCH_SCC1    %%ch_lp
%endmacro

    EPILOGUE_CHUNK       0
    EPILOGUE_CHUNK       1
    EPILOGUE_CHUNK       2
    EPILOGUE_CHUNK       3

    R4_S_ENDPGM
