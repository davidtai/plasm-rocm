; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/muse_glimmer/kernels/k_gqa_splitkv_s1_i8.asm
; Pure-NASM RDNA4 (gfx1201) 8-Wave Cooperative INT8-WMMA BQ=8 Split-KV Flash-GQA
; Stage 1 (32 Q / 2 KV = 16 Q heads per KV head, HD=128, F16 KV cache)
;
; Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
;   - Replaces all 16x v_wmma_f32_16x16x16_f16 per 16-pos KV tile with
;     16x v_wmma_i32_16x16x16_iu8 (2x peak WMMA TOPS on RDNA4):
;       * Q_i8[16, 128] quantized once per head (raw unscaled q_scale = amax/127)
;       * K_i8[16, 128] quantized cooperatively per pos (stride 136 B, 0 bank conflicts)
;       * S_i32 = K_i8 @ Q_i8^T (8x v_wmma_i32_16x16x16_iu8 neg_lo:[1,1,0])
;       * S_f32 = float(S_i32) * q_scale * scale_k (raw domain for k_gqa_splitkv_s2)
;       * P_u8 = clamp(rndne(P * 255), 0, 255) (unsigned 0..255 -> 2 VGPRs)
;       * V_T_i8[128, 16] cooperatively transposed & quantized per dim (stride 24 B)
;       * O_i32 = V_T_i8 @ P_u8 (8x v_wmma_i32_16x16x16_iu8 neg_lo:[1,0,0])
;       * O += float(O_i32) * (scale_v[d] / 255.0f)
;   - Exact same 64B kernarg ABI, launch grid, and O_part/ml_part output as
;     k_gqa_splitkv_s1.asm -> 100% compatible with k_gqa_splitkv_s2
;
; Kernarg (64B):
;   +0x00: u64 O_part       (float[n_splits, B, 32, 128], split_stride = B * 16384 B)
;   +0x08: u64 qkvg         (float[B, 8704], Q at +0, stride 34816 B)
;   +0x10: u64 K_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x18: u64 V_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x20: u64 row_meta     ({u32 pos, u32 slot}[B])
;   +0x28: u32 is_swa
;   +0x2C: u32 slot_bytes
;   +0x30: u32 B
;   +0x34: u32 log2_splits  (1..5 -> n_splits = 2..32)
;   +0x38: u64 ml_part      (float2[n_splits, B, 32], split_stride = B * 256 B)
; Launch: block_x = 256, grid_x = ((B + 7) >> 3) * 2 * (1 << log2_splits) * 256,
;         lds_bytes = 16384
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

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

%define LDS_VT_I8       0
%define LDS_V_SCALE     3072
%define LDS_V_F16       4096
%define LDS_K_I8        8192
%define LDS_K_SCALE     10368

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

; Online softmax in RAW unscaled domain (matches k_gqa_splitkv_s2) + pack P_u8 -> v[102:103]
%macro ONLINE_SOFTMAX_U8_RESCALE 1
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(72), 73
    R4_V_MAX_NUM_F32_E32 105, R_VSRC(74), 75
    R4_V_MAX_NUM_F32_E32 106, R_VSRC(76), 77
    R4_V_MAX_NUM_F32_E32 107, R_VSRC(78), 79
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105
    R4_V_MAX_NUM_F32_E32 106, R_VSRC(106), 107
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 106
    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105      ; v104 = m_tile (raw)

    R4_V_MAX_NUM_F32_E32 117, R_VSRC(5), 104        ; v117 = m_new (raw)
    R4_V_SUB_F32_E32     116, R_VSRC(5), 117
    R4_V_MUL_F32_LIT     116, 0x3E0295B5, 116       ; * log2(e)/sqrt(128)
    R4_V_EXP_F32_E32     116, R_VSRC(116)           ; v116 = alpha
    R4_V_MOV_B32_E32     5, R_VSRC(117)             ; m_run = m_new (raw)

%assign _r 0
%rep 8
    R4_V_SUB_F32_E32     (72 + _r), R_VSRC(72 + _r), 117
    R4_V_MUL_F32_LIT     (72 + _r), 0x3E0295B5, (72 + _r)
    R4_V_EXP_F32_E32     (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep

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

    ; Pack unsigned P_u8 = clamp(rndne(P * 255.0f), 0, 255) -> v102 (P[0..3]), v103 (P[4..7])
    R4_S_MOV_B32_LIT     33, 0x437F0000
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

RDNA4_KERNEL_DESC 256, 64, 16384, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=O_part, s[6:7]=qkvg, s[8:9]=Kc, s[10:11]=Vc
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=row_meta, s14=is_swa, s15=slot_bytes
    R4_S_LOAD_B128       56, 0, 48                  ; s56=B, s57=log2_splits, s[58:59]=ml_part
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         38, 56                     ; s38 = B
    R4_S_MOV_B32         60, R_IMM(1)
    R4_S_LSHL_B32        60, 60, 57                 ; s60 = n_splits = 1 << log2_splits
    R4_S_SUB_CO_U32      61, 60, R_IMM(1)
    R4_S_AND_B32         61, 2, 61                  ; s61 = split_id
    R4_S_LSHR_B32        2,  2, 57                  ; s2 = base_tgid

    R4_S_LSHR_B32        39, 2, R_IMM(1)
    R4_S_LSHL_B32        39, 39, R_IMM(3)           ; s39 = r0 = row_blk * 8
    R4_S_AND_B32         18, 2, R_IMM(1)            ; s18 = kvh

    R4_V_LSHRREV_B32_E32 112, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 17, 112                  ; s17 = wave_id (0..7)
    R4_S_ADD_CO_U32      16, 39, 17                 ; s16 = row

    ; Cooperative eligibility check (8 consecutive rows in 1 slot, span <= 15)
    R4_S_MOV_B32         40, R_IMM(0)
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

    R4_S_MOV_B32         28, 54                     ; s28 = pos_max_wg = p7
    R4_S_MOV_B32         24, 40                     ; s24 = p0
    R4_S_MOV_B32         40, R_IMM(1)               ; s40 = is_coop = 1
    R4_S_BRANCH          .coop_chk_done
.not_coop:
    R4_S_MOV_B32         40, R_IMM(0)
.coop_chk_done:

    R4_S_CMP_LT_U32      16, 38
    R4_S_CBRANCH_SCC1    .row_in_bounds
    R4_S_ENDPGM
.row_in_bounds:

    ; Offset O_part (s[4:5]) += (split_id * B + row) * 16384 + kvh * 8192
    ; Offset ml_part (s[58:59]) += (split_id * B + row) * 256 + kvh * 128
    R4_S_MUL_I32         19, 61, 38
    R4_S_ADD_CO_U32      19, 19, 16
    R4_S_LSHL_B32        32, 19, R_IMM(14)
    R4_S_LSHL_B32        33, 18, R_IMM(13)
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      4, 4, 32
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        32, 19, R_IMM(8)
    R4_S_LSHL_B32        33, 18, R_IMM(7)
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      58, 58, 32
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)

    ; Fallback splits with split_id > 0 exit immediately with empty (m=-inf, l=0)
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    .chk_coop_split
    R4_S_CMP_EQ_U32      61, R_IMM(0)
    R4_S_CBRANCH_SCC1    .need_compute
    R4_S_BRANCH          .store_empty_ml

.chk_coop_split:
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wg_ts_zero
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      24, 19
    R4_S_CBRANCH_SCC0    .wg_ts_zero
    R4_S_MOV_B32_LIT     19, 2047
    R4_S_SUB_CO_U32      24, 24, 19
    R4_S_LSHR_B32        24, 24, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)
    R4_S_BRANCH          .wg_ts_done
.wg_ts_zero:
    R4_S_MOV_B32         24, R_IMM(0)
.wg_ts_done:

    R4_S_SUB_CO_U32      62, 28, 24
    R4_S_LSHR_B32        62, 62, R_IMM(4)
    R4_S_ADD_CO_U32      62, 62, R_IMM(1)           ; n_tiles
    R4_S_ADD_CO_U32      63, 62, 60
    R4_S_SUB_CO_U32      63, 63, R_IMM(1)
    R4_S_LSHR_B32        63, 63, 57                 ; tps
    R4_S_MUL_I32         64, 61, 63                 ; tile_lo
    R4_S_CMP_LT_U32      64, 62
    R4_S_CBRANCH_SCC0    .store_empty_ml
    R4_S_ADD_CO_U32      65, 64, 63                 ; tile_hi
    R4_S_CMP_LT_U32      65, 62
    R4_S_CBRANCH_SCC1    .thi_ok
    R4_S_MOV_B32         65, 62
.thi_ok:
    R4_S_LSHL_B32        64, 64, R_IMM(4)
    R4_S_ADD_CO_U32      64, 24, 64                 ; t_blk_start
    R4_S_LSHL_B32        65, 65, R_IMM(4)
    R4_S_ADD_CO_U32      65, 24, 65
    R4_S_SUB_CO_U32      65, 65, R_IMM(1)           ; t_end_candidate
    R4_S_CMP_LT_U32      65, 28
    R4_S_CBRANCH_SCC0    .tend_ok
    R4_S_MOV_B32         28, 65
.tend_ok:
    R4_S_MOV_B32         24, 64

.need_compute:
    R4_S_LSHL_B32        19, 16, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B64        20, 12, 0
    R4_S_WAIT_KMCNT      0

    ; Offset qkvg += row * 34816 + kvh * 8192
    R4_S_MOV_B32_LIT     19, 34816
    R4_S_MUL_I32         19, 16, 19
    R4_S_LSHL_B32        32, 18, R_IMM(13)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Offset K_cache, V_cache by slot_id * slot_bytes + kvh * 256
    R4_S_MUL_I32         19, 21, 15
    R4_S_LSHL_B32        32, 18, R_IMM(8)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_AND_B32_E32     1, R_IMM(15), 112          ; v1 = m = col (0..15)
    R4_V_LSHRREV_B32_E32 74, R_IMM(4), 112          ; v74 = half (0 or 1)
    R4_V_XOR_B32_E32     4, R_IMM(16), 112
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = (lane ^ 16) * 4

    R4_S_MOV_B32_LIT     25, 0xFF
    R4_S_MOV_B32_LIT     34, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     35, 0xFFFF
    R4_S_MOV_B32_LIT     36, 0x42FE0000             ; +127.0f
    R4_S_MOV_B32_LIT     37, 0xC2FE0000             ; -127.0f

    ; Quantize Q [16 Q heads, 128 F32] ONCE -> Q_i8 in v[80:95], v96 = amax_q / 127.0f (RAW)
    R4_V_LSHLREV_B32_E32 72, R_IMM(9), 1
    R4_V_LSHLREV_B32_E32 75, R_IMM(5), 74
    R4_V_ADD_NC_U32_E32  72, R_VSRC(72), 75
    R4_V_MOV_B32_E32     104, R_IMM(0)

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

    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105

    ; RAW unscaled q_scale = amax_q / 127.0f -> v96
    R4_V_MUL_F32_LIT     96, 0x3C010204, 104
    R4_V_RCP_F32_E32     106, R_VSRC(104)
    R4_V_MUL_F32_E32     106, 36, 106
    R4_V_CMP_LT_F32_E32  R_IMM(0), 104
    R4_V_CNDMASK_B32_E32 106, R_IMM(0), 106

%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  108, 72, 6, (_db * 64 + 0)
    R4_GLOBAL_LOAD_B128  112, 72, 6, (_db * 64 + 16)
    R4_S_WAIT_LOADCNT    0
    QUANT4_I8_PACK       (80 + _db * 2 + 0), 108, 109, 110, 111, 106, 104, 105
    QUANT4_I8_PACK       (80 + _db * 2 + 1), 112, 113, 114, 115, 106, 104, 105
%assign _db (_db + 1)
%endrep

    ; Own t_start -> s26
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .own_ts_done
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC0    .own_ts_done
    R4_S_MOV_B32_LIT     19, 2047
    R4_S_SUB_CO_U32      26, 20, 19
.own_ts_done:

%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_S_MOV_B32_LIT     27, 4095
    R4_S_MOV_B32_LIT     29, 0xF1000000
    R4_S_MOV_B32         30, R_IMM(1)

    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fallback_path

    ; =========================================================================
    ; FAST 8-WAVE COOPERATIVE INT8-WMMA PATH (s24 = t_blk_start, s28 = t_end)
    ; =========================================================================
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112

    R4_S_MOV_B32_LIT     19, 136
    R4_V_MUL_LO_U32      2, 19, R_VSRC(1)
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 112
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 113
    R4_V_MOV_B32_LIT     114, LDS_K_I8
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 114

    R4_V_MUL_LO_U32      3, R_IMM(24), R_VSRC(1)
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113

    R4_V_LSHLREV_B32_E32 97, R_IMM(5), 112
    R4_V_MOV_B32_LIT     114, LDS_V_SCALE
    R4_V_ADD_NC_U32_E32  98, R_VSRC(97), 114
    R4_V_MOV_B32_LIT     114, LDS_K_SCALE
    R4_V_ADD_NC_U32_E32  97, R_VSRC(97), 114

    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 0
    R4_V_AND_B32_E32     114, R_IMM(15), 0
    R4_V_MUL_LO_U32      7, 19, R_VSRC(113)
    R4_V_LSHLREV_B32_E32 115, R_IMM(3), 114
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 115
    R4_V_MOV_B32_LIT     115, LDS_K_I8
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 115

    R4_V_LSHLREV_B32_E32 99, R_IMM(8), 113
    R4_V_LSHLREV_B32_E32 115, R_IMM(4), 114
    R4_V_ADD_NC_U32_E32  99, R_VSRC(99), 115
    R4_V_MOV_B32_LIT     115, LDS_V_F16
    R4_V_ADD_NC_U32_E32  99, R_VSRC(99), 115

    R4_V_LSHLREV_B32_E32 100, R_IMM(8), 114
    R4_V_LSHLREV_B32_E32 115, R_IMM(4), 113
    R4_V_ADD_NC_U32_E32  100, R_VSRC(100), 115
    R4_V_MOV_B32_LIT     115, LDS_V_F16
    R4_V_ADD_NC_U32_E32  100, R_VSRC(100), 115

    R4_S_MOV_B32_LIT     19, 192
    R4_V_MUL_LO_U32      101, 19, R_VSRC(113)
    R4_V_ADD_NC_U32_E32  101, R_VSRC(101), 114

.coop_loop:
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  112, 24, 112
    R4_V_CMP_GE_U32_E32  28, 112
    R4_S_MOV_B32         31, S_VCC_LO

    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .coop_nowrap
    R4_V_AND_B32_E32     112, 27, 112
.coop_nowrap:
    R4_V_LSHLREV_B32_E32 112, R_IMM(9), 112
    R4_V_AND_B32_E32     113, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 113, R_IMM(4), 113
    R4_V_ADD_NC_U32_E32  116, R_VSRC(112), 113

    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      28, 19
    R4_S_CBRANCH_SCC0    .coop_load_part

    R4_GLOBAL_LOAD_B128  112, 116, 8,  0
    R4_GLOBAL_LOAD_B128  120, 116, 10, 0
    R4_S_BRANCH          .coop_k_quant

.coop_load_part:
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     115, R_IMM(0)
    R4_V_MOV_B32_E32     120, R_IMM(0)
    R4_V_MOV_B32_E32     121, R_IMM(0)
    R4_V_MOV_B32_E32     122, R_IMM(0)
    R4_V_MOV_B32_E32     123, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 32, 31
    R4_GLOBAL_LOAD_B128  112, 116, 8,  0
    R4_GLOBAL_LOAD_B128  120, 116, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 32

.coop_k_quant:
    R4_S_WAIT_LOADCNT    1
%assign _k 0
%rep 4
    R4_V_AND_B32_E32     116, 35, (112 + _k)
    R4_V_LSHRREV_B32_E32 117, R_IMM(16), (112 + _k)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 0), R_VSRC(116)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 1), R_VSRC(117)
%assign _k (_k + 1)
%endrep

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
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0168

    R4_V_MUL_F32_LIT     113, 0x3C010204, 112
    R4_V_RCP_F32_E32     114, R_VSRC(112)
    R4_V_MUL_F32_E32     114, 36, 114
    R4_V_CMP_LT_F32_E32  R_IMM(0), 112
    R4_V_CNDMASK_B32_E32 114, R_IMM(0), 114

    QUANT4_I8_PACK       116, 104, 105, 106, 107, 114, 115, 118
    QUANT4_I8_PACK       117, 108, 109, 110, 111, 114, 115, 118
    R4_DS_STORE_B64      7, 116, 0

    R4_V_AND_B32_E32     115, R_IMM(15), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 115
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_V_LSHRREV_B32_E32 115, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 115, R_IMM(2), 115
    R4_DS_STORE_B32      115, 113, LDS_K_SCALE
    R4_S_MOV_B32         S_EXEC_LO, 32

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC0    .coop_v_store
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      19, 26
    R4_S_CBRANCH_SCC0    .coop_v_store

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
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     99, 120, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_DS_LOAD_B128      112, 100, 0
    R4_S_WAIT_DSCNT      0

%assign _k 0
%rep 4
    R4_V_AND_B32_E32     116, 35, (112 + _k)
    R4_V_LSHRREV_B32_E32 117, R_IMM(16), (112 + _k)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 0), R_VSRC(116)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 1), R_VSRC(117)
%assign _k (_k + 1)
%endrep

    R4_V_LSHRREV_B32_E32 118, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 118, R_IMM(5), 118
    R4_V_MOV_B32_LIT     119, LDS_V_SCALE
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119
    R4_V_AND_B32_E32     119, R_IMM(15), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 119
    R4_S_MOV_B32         31, S_VCC_LO

%assign _d 0
%rep 8
    R4_V_AND_B32_E32     112, 34, (104 + _d)
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x00B1
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x004E
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0164
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0168

    R4_V_MUL_F32_LIT     113, 0x38018388, 112
    R4_S_AND_SAVEEXEC_B32 32, 31
    R4_DS_STORE_B32      118, 113, (_d * 4)
    R4_S_MOV_B32         S_EXEC_LO, 32

    R4_V_RCP_F32_E32     114, R_VSRC(112)
    R4_V_MUL_F32_E32     114, 36, 114
    R4_V_CMP_LT_F32_E32  R_IMM(0), 112
    R4_V_CNDMASK_B32_E32 114, R_IMM(0), 114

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
    R4_S_CMP_GE_U32      28, 24
    R4_S_CBRANCH_SCC1    .coop_loop

    R4_S_BARRIER
    R4_S_BRANCH          .split_epilogue

    ; =========================================================================
    ; BARRIER-FREE FALLBACK PATH (split_id == 0 only, private 2 KiB LDS/wave)
    ; =========================================================================
.fallback_path:
    R4_S_LSHR_B32        24, 26, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)
    R4_S_LSHL_B32        32, 17, R_IMM(11)
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 112

    R4_V_LSHLREV_B32_E32 97, R_IMM(5), 112
    R4_V_MOV_B32_LIT     113, 1280
    R4_V_ADD_NC_U32_E32  97, R_VSRC(97), 113
    R4_V_ADD_NC_U32_E32  97, 32, 97

    R4_V_LSHLREV_B32_E32 98, R_IMM(5), 112
    R4_V_MOV_B32_LIT     113, 1024
    R4_V_ADD_NC_U32_E32  98, R_VSRC(98), 113
    R4_V_ADD_NC_U32_E32  98, 32, 98

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 112
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113
    R4_V_ADD_NC_U32_E32  3, 32, 3

.fb_loop:
    R4_V_ADD_NC_U32_E32  124, 24, 1
    R4_V_CMP_LE_U32_E32  26, 124
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 124
    R4_S_AND_B32         28, S_VCC_LO, 31
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fb_nowrap
    R4_V_AND_B32_E32     124, 27, 124
.fb_nowrap:
    R4_V_LSHLREV_B32_E32 124, R_IMM(9), 124
    R4_V_LSHLREV_B32_E32 118, R_IMM(1), 7
    R4_V_ADD_NC_U32_E32  124, R_VSRC(124), 118

    R4_V_MOV_B32_E32     125, R_IMM(0)
    R4_V_MOV_B32_E32     126, R_VSRC(124)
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
    R4_V_MAX_NUM_F32_E32 125, R_VSRC(125), 116

    R4_V_MUL_F32_LIT     116, 0x3C010204, 125
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_V_LSHLREV_B32_E32 117, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  117, 32, 117
    R4_DS_STORE_B32      117, 116, 1280
    R4_S_MOV_B32         S_EXEC_LO, 31

    R4_V_RCP_F32_E32     126, R_VSRC(125)
    R4_V_MUL_F32_E32     126, 36, 126
    R4_V_CMP_LT_F32_E32  R_IMM(0), 125
    R4_V_CNDMASK_B32_E32 126, R_IMM(0), 126

    R4_V_MOV_B32_E32     127, R_VSRC(124)
    R4_V_LSHLREV_B32_E32 125, R_IMM(4), 1
    R4_V_ADD_NC_U32_E32  125, R_VSRC(125), 7
    R4_V_ADD_NC_U32_E32  125, 32, 125
    R4_S_MOV_B32         33, R_IMM(0)
.fb_kpass:
    R4_V_MOV_B32_E32     101, R_VSRC(125)
    R4_S_MOV_B32         19, R_IMM(0)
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

    R4_V_MOV_B32_E32     127, R_VSRC(124)
    R4_S_MOV_B32         41, R_IMM(0)
.fb_vpass:
    R4_V_LSHLREV_B32_E32 101, R_IMM(4), 7
    R4_V_ADD_NC_U32_E32  101, R_VSRC(101), 1
    R4_V_ADD_NC_U32_E32  101, 32, 101

    R4_V_LSHLREV_B32_E32 118, R_IMM(2), 7
    R4_V_MOV_B32_LIT     119, 1024
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119
    R4_V_ADD_NC_U32_E32  118, 32, 118

    R4_S_MOV_B32         19, R_IMM(0)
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

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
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

%macro FB_PV_1 2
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
    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC1    .fb_loop

    ; =========================================================================
    ; SPLIT-KV EPILOGUE: store (m, l) to ml_part + unnormalized O to O_part
    ; =========================================================================
.split_epilogue:
    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 112
    R4_V_CMP_GT_U32_E32  R_IMM(16), 112
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  113, 5, 58, 0
    R4_GLOBAL_STORE_B32  113, 6, 58, 4
    R4_S_MOV_B32         S_EXEC_LO, 32

    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store_o_part
    R4_S_ENDPGM

.store_empty_ml:
    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 112
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 112
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  113, 5, 58, 0
    R4_GLOBAL_STORE_B32  113, 6, 58, 4
    R4_S_MOV_B32         S_EXEC_LO, 32
    R4_S_ENDPGM

.store_o_part:
    R4_S_LSHL_B32        28, 17, R_IMM(11)          ; wave_id * 2048
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 112           ; lane * 4
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 112         ; half
    R4_V_LSHLREV_B32_E32 118, R_IMM(7), 1           ; col * 128
    R4_V_LSHLREV_B32_E32 119, R_IMM(5), 113         ; half * 32
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119
    R4_V_ADD_NC_U32_E32  118, 28, 118

    R4_S_MOV_B32_LIT     29, 128
    R4_S_MOV_B32_LIT     30, 512

%macro STORE_O_CHUNK 1
    %assign _ob0 (8 + (%1) * 16)
    %assign _ob1 (_ob0 + 8)
    R4_DS_STORE_B128     118, (_ob0 + 0), 0
    R4_DS_STORE_B128     118, (_ob0 + 4), 16
    R4_DS_STORE_B128     118, (_ob1 + 0), 64
    R4_DS_STORE_B128     118, (_ob1 + 4), 80
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_NC_U32_E32  7, 28, 2
    R4_S_MOV_B32         24, 4
    R4_S_MOV_B32         25, 5
    R4_S_MOV_B32         26, R_IMM(0)
%%och_lp:
    R4_DS_LOAD_B32       114, 7, 0
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  2, 114, 24, ((%1) * 128)
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, R_IMM(16)
    R4_S_CBRANCH_SCC1    %%och_lp
%endmacro

    STORE_O_CHUNK        0
    STORE_O_CHUNK        1
    STORE_O_CHUNK        2
    STORE_O_CHUNK        3

    R4_S_ENDPGM
