; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_dspark_attn.asm
; RDNA4 (gfx1201) DSpark Non-Causal 24Q/8KV Attention (SWA-1025 or Full) -> Q8_1.
;
; Cooperative 3-wave WG (block_x = 96, 6144 B static LDS, 96 VGPRs):
;   - 6-pos ping-pong cooperative LDS KV loader (1.0x global KV traffic, 4-way LDS broadcast)
;   - 8 tokens/wave (4 sub-waves x 8 lanes x 2 halves A:0..3, B:4..7, 16 dims/lane)
;   - Interleaved V_DOT2_F32_F16, 3-step intra-8-lane DPP reduce, base-2 softmax, V_FMA_MIX_F32.
; Modes (via flags at +0x48):
;   flags & 4 (Split-KV S1): block_x=96, grid_x=n_chunks*8*96; chunk 0 also attends to B F32 block K/V; writes O_part (+0x00) & ML_part (+0x50).
;   flags & 2 (Split-KV S2): block_x=128, grid_x=B*24*128; merges O_part (+0x08) & ML_part (+0x10) -> out_q8 (+0x00).
;   (flags & 6) == 0 (Single-pass, ctx_len <= 128): block_x=96, grid_x=8*96 -> out_q8 (+0x00).
;
; Kernarg (96B):
;   +0x00: u64 out_ptr       (out_q8 in S2/single-pass; O_part in S1)
;   +0x08: u64 Q_or_Opart    (Q_buf in S1/single-pass; O_part in S2)
;   +0x10: u64 K_or_MLpart   (K_buf in S1/single-pass; ML_part in S2)
;   +0x18: u64 V_buf         (F32[B, ...], stride qkv_stride)
;   +0x20: u64 K_cache       (F16[MAX_SLOTS, kv_cap, 8, 128])
;   +0x28: u64 V_cache       (F16[MAX_SLOTS, kv_cap, 8, 128])
;   +0x30: u64 kv_seq_stride (bytes per sequence slot in K or V cache)
;   +0x38: u32 ctx_len       (number of context positions 0..ctx_len-1)
;   +0x3C: u32 slot_id
;   +0x40: u32 B             (1..8, typically 8)
;   +0x44: u32 qkv_stride    (bytes per token in Q/K/V, e.g. 20480)
;   +0x48: u32 flags         (bit0 = is_swa, bit1 = is_reduce, bit2 = is_split_s1)
;   +0x4C: u32 n_chunks      (chunks in S1/S2; ignored in single-pass)
;   +0x50: u64 ML_part       (F32[B, 24, n_chunks, 2] in S1)
;   +0x58: u32 chunk_len     (positions per chunk in S1)
;   +0x5C: u32 reserved
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 96, 6144, 96, 0, 0x80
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

%macro R4_V_FMA_MIX_LO_F32 3
    dd (0xCC200000 | ((%1) & 0xFF))
    dd (0x10000000 | ((R_VSRC(%1) & 0x1FF) << 18) | ((R_VSRC(%3) & 0x1FF) << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro

%macro R4_V_FMA_MIX_HI_F32 3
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

%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro PACK_F16_PAIR 6
    R4_V_CVT_F16_F32_E32 %5, R_VSRC(%2)
    R4_V_CVT_F16_F32_E32 %6, R_VSRC(%3)
    R4_V_AND_B32_E32     %5, %4, %5
    R4_V_LSHLREV_B32_E32 %6, R_IMM(16), %6
    R4_V_OR_B32_E32      %1, R_VSRC(%5), %6
%endmacro

; Inline Wave32 FP32 -> Q8_1 quantizer (40 B/block at out_sbase + (gid >> 5) * 40).
; Uses v_lane (lane 0..31) explicitly so it works even after v0 is overwritten.
%macro DS_QUANT_Q8_1 6              ; val_v, gid_v, out_sbase, v_lane, v_tmp(12), s_tmp(6, even)
    %assign _val  (%1)
    %assign _gid  (%2)
    %assign _sbas (%3)
    %assign _vl   (%4)
    %assign _vt   (%5)
    %assign _st   (%6)

    R4_V_MOV_B32_E32     (_vt+0), R_VSRC(_vl)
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

%macro COOP6_LOAD_MASKED 1          ; kp_sreg (clobbers v90, v91, s40, s59)
    R4_V_LSHRREV_B32_E32 90, R_IMM(8), 88
    R4_S_MOV_B32_LIT     40, 255
    R4_V_AND_B32_E32     91, 40, 88
    R4_V_ADD_NC_U32_E32  90, %1, 90
    R4_V_CMP_GT_U32_E32  37, 90                     ; c_end_excl > t_pos
    R4_S_AND_SAVEEXEC_B32 59, S_VCC_LO
    R4_V_AND_B32_E32     90, 26, 90                 ; t_pos & ring_mask
    R4_V_LSHLREV_B32_E32 90, R_IMM(11), 90
    R4_V_ADD_NC_U32_E32  90, R_VSRC(90), 91
    R4_GLOBAL_LOAD_B128  68, 90, 12, 0
    R4_GLOBAL_LOAD_B128  72, 90, 14, 0
    R4_S_MOV_B32         S_EXEC_LO, 59
%endmacro

%macro COOP6_STORE_LDS 1
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_NC_U32_E32  90, %1, 88
    R4_DS_STORE_B128     90, 68, 0
    R4_DS_STORE_B128     90, 72, 1536
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
%endmacro

; Unrolled 6-pos step for DSpark context tile (immediate LDS offsets, 0 loop branches).
%macro DS_STEP_J 1                  ; j in 0..5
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
; Kernel Entry
; ============================================================================
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=Q/Op, s[8:9]=K/MLp, s[10:11]=Vb
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Kc, s[14:15]=Vc, s[16:17]=kv_str, s18=ctx, s19=slot
    R4_S_LOAD_B256       20, 0, 64                  ; s20=B, s21=qkv_str, s22=flags, s23=n_chunks, s[24:25]=ML_p, s26=chunk_len
    R4_S_WAIT_KMCNT      0

    ; Dispatch Stage 2 reduce if flags & 2
    R4_S_AND_B32         40, 22, R_IMM(2)
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    .stage2_reduce

; ============================================================================
; Stage 1 (flags & 4) or Single-Pass ((flags & 6) == 0), block_x = 96
;   tgid = (chunk << 3) | kv_h
; ============================================================================
    R4_S_AND_B32         32, 2, R_IMM(7)            ; s32 = kv_h (0..7)
    R4_S_LSHR_B32        29, 2, R_IMM(3)            ; s29 = chunk (0 in single-pass)

    ; Preserve cooperative 6-pos LDS store offset in v88 before overwriting v0
    R4_V_LSHRREV_B32_E32 90, R_IMM(4), 0            ; t_sub = tid >> 4 (0..5)
    R4_V_AND_B32_E32     91, R_IMM(15), 0           ; d_sub = tid & 15
    R4_V_LSHLREV_B32_E32 90, R_IMM(8), 90           ; t_sub * 256
    R4_V_LSHLREV_B32_E32 91, R_IMM(4), 91           ; d_sub * 16
    R4_V_ADD_NC_U32_E32  88, R_VSRC(90), 91         ; v88 = t_sub*256 + d_sub*16

    R4_V_AND_B32_E32     2,  R_IMM(31), 0           ; v2 = lane (0..31)
    R4_V_LSHRREV_B32_E32 90, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 28, 90                   ; s28 = wave_id (0..2)
    R4_S_MUL_I32         31, 32, R_IMM(3)
    R4_S_ADD_CO_U32      31, 31, 28                 ; s31 = h = kv_h * 3 + wave_id

    R4_V_AND_B32_E32     90, R_IMM(7), 2            ; dl = lane & 7
    R4_V_LSHLREV_B32_E32 0,  R_IMM(4), 90           ; v0 = dl * 16 (LDS broadcast off)
    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 90           ; v1 = dl * 32 (F32 b128 off)
    R4_V_MOV_B32_LIT     87, 0xF149F2CA             ; v87 = -1e30f
    R4_S_MOV_B32_LIT     46, 0x0000FFFF

    ; Offset K_cache & V_cache by slot_id * kv_seq_stride + kv_h * 256 (64-bit)
    R4_S_MUL_I32         40, 19, 16
    R4_S_MUL_HI_U32      41, 19, 16
    R4_S_MUL_I32         42, 19, 17
    R4_S_ADD_CO_U32      41, 41, 42
    R4_S_LSHL_B32        42, 32, R_IMM(8)
    R4_S_ADD_CO_U32      40, 40, 42
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 40
    R4_S_ADD_CO_CI_U32   13, 13, 41
    R4_S_ADD_CO_U32      14, 14, 40
    R4_S_ADD_CO_CI_U32   15, 15, 41

    ; Offset K_buf & V_buf by kv_h * 512
    R4_S_LSHL_B32        40, 32, R_IMM(9)
    R4_S_ADD_CO_U32      8,  8,  40
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 40
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Load Q[0..B-1, h] -> half A (v4..v19), half B (v20..v35), pre-scaled by log2(e)/sqrt(128)
    R4_S_LSHL_B32        40, 31, R_IMM(9)
    R4_S_ADD_CO_U32      6,  6,  40
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
%assign _r 4
%rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

%assign _u 0
%rep 4
    R4_S_CMP_LT_U32      R_IMM(_u), 20
    R4_S_CBRANCH_SCC0    .qa_ok
    R4_S_MOV_B32_LIT     S_EXEC_LO, (0xFF << (_u * 8))
    R4_GLOBAL_LOAD_B128  4,  1, 6, 0
    R4_GLOBAL_LOAD_B128  8,  1, 6, 16
    R4_GLOBAL_LOAD_B128  12, 1, 6, 256
    R4_GLOBAL_LOAD_B128  16, 1, 6, 272
    R4_S_ADD_CO_U32      6,  6, 21
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%assign _u (_u + 1)
%endrep
.qa_ok:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)

%assign _u 0
%rep 4
    R4_S_CMP_LT_U32      R_IMM(_u + 4), 20
    R4_S_CBRANCH_SCC0    .qb_ok
    R4_S_MOV_B32_LIT     S_EXEC_LO, (0xFF << (_u * 8))
    R4_GLOBAL_LOAD_B128  20, 1, 6, 0
    R4_GLOBAL_LOAD_B128  24, 1, 6, 16
    R4_GLOBAL_LOAD_B128  28, 1, 6, 256
    R4_GLOBAL_LOAD_B128  32, 1, 6, 272
    R4_S_ADD_CO_U32      6,  6, 21
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%assign _u (_u + 1)
%endrep
.qb_ok:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_LOADCNT    0

%assign _r 4
%rep 32
    R4_V_MUL_F32_LIT     _r, 0x3E0295B5, _r
%assign _r (_r + 1)
%endrep
%assign _k 0
%rep 8
    PACK_F16_PAIR        (36 + _k), (4  + _k * 2), (5  + _k * 2), 46, 90, 91
    PACK_F16_PAIR        (44 + _k), (20 + _k * 2), (21 + _k * 2), 46, 90, 91
%assign _k (_k + 1)
%endrep
%assign _r 4
%rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_E32     80, R_VSRC(87)             ; m_A = -1e30f
    R4_V_MOV_B32_E32     81, R_IMM(0)               ; l_A = 0
    R4_V_MOV_B32_E32     82, R_VSRC(87)             ; m_B = -1e30f
    R4_V_MOV_B32_E32     83, R_IMM(0)               ; l_B = 0

    ; Context range [c_start (s36) .. c_end_excl (s37) - 1], ring_mask (s26 -> save chunk_len in s33 first)
    R4_S_MOV_B32         33, 26                     ; s33 = chunk_len
    R4_S_MOV_B32         35, R_IMM(0)               ; s35 = t_start
    R4_S_MOV_B32         26, R_NEG(1)               ; s26 = ring_mask (-1 for Full)
    R4_S_AND_B32         47, 22, R_IMM(1)           ; s47 = is_swa
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC1    .win_ok
    R4_S_MOV_B32_LIT     26, 2047
    R4_S_MOV_B32_LIT     40, 1024
    R4_S_CMP_LT_U32      40, 18
    R4_S_CBRANCH_SCC0    .win_ok
    R4_S_SUB_CO_U32      35, 18, 40
.win_ok:
    R4_S_MOV_B32         36, 35                     ; c_start = t_start
    R4_S_MOV_B32         37, 18                     ; c_end_excl = ctx_len
    R4_S_AND_B32         40, 22, R_IMM(4)
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slice_ok
    ; Split-KV S1 slice: c_start = t_start + chunk * chunk_len
    R4_S_MUL_I32         40, 29, 33
    R4_S_ADD_CO_U32      36, 35, 40
    R4_S_ADD_CO_U32      40, 29, R_IMM(1)
    R4_S_CMP_EQ_U32      40, 23
    R4_S_CBRANCH_SCC1    .slice_ok                  ; last chunk runs to ctx_len
    R4_S_ADD_CO_U32      40, 36, 33
    R4_S_CMP_LT_U32      40, 37
    R4_S_CBRANCH_SCC0    .slice_ok
    R4_S_MOV_B32         37, 40
.slice_ok:

    R4_S_CMP_LT_U32      36, 37
    R4_S_CBRANCH_SCC0    .ctx_done

    ; Cooperative 6-pos ping-pong LDS loop over [s36 .. s37 - 1]
    R4_S_MOV_B32         48, R_IMM(0)               ; active LDS buf (0 or 3072)
    R4_S_MOV_B32_LIT     49, 3072
    R4_S_MOV_B32_LIT     50, 256
    R4_S_MOV_B32_LIT     39, 12288                  ; 6 * 2048 for Full linear prefetch

    ; Init v86 linear prefetch offset (used when is_swa == 0)
    R4_V_LSHRREV_B32_E32 90, R_IMM(8), 88
    R4_S_MOV_B32_LIT     40, 255
    R4_V_AND_B32_E32     91, 40, 88
    R4_V_ADD_NC_U32_E32  90, 36, 90
    R4_V_LSHLREV_B32_E32 90, R_IMM(11), 90
    R4_V_ADD_NC_U32_E32  86, R_VSRC(90), 91

    COOP6_LOAD_MASKED    36
    COOP6_STORE_LDS      48

.ds_tile_lp:
    ; Prefetch next 6 positions (kp + 6) into v68..v75 behind all 6 compute steps
    R4_S_ADD_CO_U32      45, 36, R_IMM(6)
    R4_S_CMP_LT_U32      45, 37
    R4_S_CBRANCH_SCC0    .ds_nopf
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ds_pf_swa
    R4_V_ADD_NC_U32_E32  86, 39, 86
    R4_S_ADD_CO_U32      40, 45, R_IMM(6)
    R4_S_CMP_GE_U32      37, 40
    R4_S_CBRANCH_SCC0    .ds_pf_swa
    R4_GLOBAL_LOAD_B128  68, 86, 12, 0
    R4_GLOBAL_LOAD_B128  72, 86, 14, 0
    R4_S_BRANCH          .ds_nopf
.ds_pf_swa:
    COOP6_LOAD_MASKED    45
.ds_nopf:

    ; Compute tile from LDS buf s48: full 6-pos unrolled fast path when kp + 6 <= c_end_excl
    R4_V_ADD_NC_U32_E32  89, 48, 0
    R4_DS_LOAD_B128      52, 89, 0
    R4_DS_LOAD_B128      56, 89, 128
    R4_S_ADD_CO_U32      40, 36, R_IMM(6)
    R4_S_CMP_GE_U32      37, 40
    R4_S_CBRANCH_SCC0    .ds_j_tail

    DS_STEP_J            0
    DS_STEP_J            1
    DS_STEP_J            2
    DS_STEP_J            3
    DS_STEP_J            4
    DS_STEP_J            5
    R4_S_ADD_CO_U32      36, 36, R_IMM(6)
    R4_S_CMP_LT_U32      36, 37
    R4_S_CBRANCH_SCC0    .ctx_done
    R4_S_XOR_B32         48, 48, 49
    COOP6_STORE_LDS      48
    R4_S_BRANCH          .ds_tile_lp

.ds_j_tail:
    R4_S_MOV_B32         51, R_IMM(0)
.ds_j_lp:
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

    R4_V_ADD_F32_DPP     94, 94, 94, 0x00B1
    R4_V_ADD_F32_DPP     95, 95, 95, 0x00B1
    R4_V_ADD_F32_DPP     94, 94, 94, 0x004E
    R4_V_ADD_F32_DPP     95, 95, 95, 0x004E
    R4_V_ADD_F32_DPP     94, 94, 94, 0x0164
    R4_V_ADD_F32_DPP     95, 95, 95, 0x0164

    R4_V_CMP_LT_F32_E32  R_VSRC(80), 94
    R4_S_CBRANCH_VCCZ    .ds_nr_a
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
.ds_nr_a:
    R4_V_CMP_LT_F32_E32  R_VSRC(82), 95
    R4_S_CBRANCH_VCCZ    .ds_nr_b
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
.ds_nr_b:
    R4_V_SUB_F32_E32     90, R_VSRC(94), 80
    R4_V_SUB_F32_E32     92, R_VSRC(95), 82
    R4_V_EXP_F32_E32     90, R_VSRC(90)
    R4_V_EXP_F32_E32     92, R_VSRC(92)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  89, 50, 89
    R4_S_ADD_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_LT_U32      51, R_IMM(6)
    R4_S_CBRANCH_SCC0    .ds_nokpf
    R4_S_ADD_CO_U32      52, 36, R_IMM(1)
    R4_S_CMP_LT_U32      52, 37
    R4_S_CBRANCH_SCC0    .ds_nokpf
    R4_DS_LOAD_B128      52, 89, 0
    R4_DS_LOAD_B128      56, 89, 128
.ds_nokpf:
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
    R4_S_CMP_LT_U32      36, 37
    R4_S_CBRANCH_SCC0    .ctx_done
    R4_S_CMP_LT_U32      51, R_IMM(6)
    R4_S_CBRANCH_SCC1    .ds_j_lp
    R4_S_BRANCH          .ctx_done

.ctx_done:
    ; Non-causal F32 block K/V loop (only on chunk == 0, which also covers single-pass)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC0    .finish_s1

    R4_S_MOV_B32         36, R_IMM(0)
.blk_lp:
    ; Load F32 K_buf[b] -> v60..v75, pack to F16x2 v52..v59, load F32 V_buf[b] -> v60..v75
    R4_GLOBAL_LOAD_B128  60, 1, 8, 0
    R4_GLOBAL_LOAD_B128  64, 1, 8, 16
    R4_GLOBAL_LOAD_B128  68, 1, 8, 256
    R4_GLOBAL_LOAD_B128  72, 1, 8, 272
    R4_S_WAIT_LOADCNT    0
%assign _k 0
%rep 8
    PACK_F16_PAIR        (52 + _k), (60 + _k * 2), (61 + _k * 2), 46, 90, 91
%assign _k (_k + 1)
%endrep
    R4_GLOBAL_LOAD_B128  60, 1, 10, 0
    R4_GLOBAL_LOAD_B128  64, 1, 10, 16
    R4_GLOBAL_LOAD_B128  68, 1, 10, 256
    R4_GLOBAL_LOAD_B128  72, 1, 10, 272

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
    R4_S_CBRANCH_VCCZ    .blk_nr_a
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
.blk_nr_a:
    R4_V_CMP_LT_F32_E32  R_VSRC(82), 95
    R4_S_CBRANCH_VCCZ    .blk_nr_b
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
.blk_nr_b:
    R4_V_SUB_F32_E32     90, R_VSRC(94), 80
    R4_V_SUB_F32_E32     92, R_VSRC(95), 82
    R4_V_EXP_F32_E32     90, R_VSRC(90)
    R4_V_EXP_F32_E32     92, R_VSRC(92)
    R4_S_WAIT_LOADCNT    0
    R4_V_MOV_B32_E32     91, R_VSRC(90)
    R4_V_MOV_B32_E32     93, R_VSRC(92)
    R4_V_ADD_F32_E32     81, R_VSRC(81), 90
    R4_V_ADD_F32_E32     83, R_VSRC(83), 92
%assign _i 0
%rep 8
    R4_V_DUAL_FMAC_F32   (4  + _i * 2), R_VSRC(90), (60 + _i * 2), (5  + _i * 2), R_VSRC(91), (61 + _i * 2)
    R4_V_DUAL_FMAC_F32   (20 + _i * 2), R_VSRC(92), (60 + _i * 2), (21 + _i * 2), R_VSRC(93), (61 + _i * 2)
%assign _i (_i + 1)
%endrep

    R4_S_ADD_CO_U32      8,  8,  21
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, R_IMM(1)
    R4_S_CMP_LT_U32      36, 20
    R4_S_CBRANCH_SCC1    .blk_lp

.finish_s1:
    ; Branch: Split-KV S1 (flags & 4) stores O_part/ML_part; Single-pass quantizes directly to Q8_1
    R4_S_AND_B32         40, 22, R_IMM(4)
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .single_pass_q8

    ; Store O_part (s[4:5]) & base-2 ML_part (s[24:25]) for tok 0..B-1
    R4_V_MOV_B32_E32     86, R_IMM(0)
%assign _u 0
%rep 4
    R4_S_CMP_LT_U32      R_IMM(_u), 20
    R4_S_CBRANCH_SCC0    .done
    R4_S_MOV_B32         40, R_IMM(_u)
    R4_S_MUL_I32         40, 40, R_IMM(24)
    R4_S_ADD_CO_U32      40, 40, 31
    R4_S_MUL_I32         40, 40, 23
    R4_S_ADD_CO_U32      40, 40, 29
    R4_S_LSHL_B32        41, 40, R_IMM(9)
    R4_S_LSHR_B32        44, 40, R_IMM(23)
    R4_S_ADD_CO_U32      56, 4,  41
    R4_S_ADD_CO_CI_U32   57, 5,  44

    R4_S_MOV_B32_LIT     S_EXEC_LO, (0xFF << (_u * 8))
    R4_COLL_GLOBAL_STORE_B128 1, 4,  56, 0
    R4_COLL_GLOBAL_STORE_B128 1, 8,  56, 16
    R4_COLL_GLOBAL_STORE_B128 1, 12, 56, 256
    R4_COLL_GLOBAL_STORE_B128 1, 16, 56, 272

    R4_S_LSHL_B32        41, 40, R_IMM(3)
    R4_S_LSHR_B32        44, 40, R_IMM(29)
    R4_S_ADD_CO_U32      56, 24, 41
    R4_S_ADD_CO_CI_U32   57, 25, 44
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
    R4_S_CMP_LT_U32      R_IMM(_u + 4), 20
    R4_S_CBRANCH_SCC0    .done
    R4_S_MOV_B32         40, R_IMM(_u + 4)
    R4_S_MUL_I32         40, 40, R_IMM(24)
    R4_S_ADD_CO_U32      40, 40, 31
    R4_S_MUL_I32         40, 40, 23
    R4_S_ADD_CO_U32      40, 40, 29
    R4_S_LSHL_B32        41, 40, R_IMM(9)
    R4_S_LSHR_B32        44, 40, R_IMM(23)
    R4_S_ADD_CO_U32      56, 4,  41
    R4_S_ADD_CO_CI_U32   57, 5,  44

    R4_S_MOV_B32_LIT     S_EXEC_LO, (0xFF << (_u * 8))
    R4_COLL_GLOBAL_STORE_B128 1, 20, 56, 0
    R4_COLL_GLOBAL_STORE_B128 1, 24, 56, 16
    R4_COLL_GLOBAL_STORE_B128 1, 28, 56, 256
    R4_COLL_GLOBAL_STORE_B128 1, 32, 56, 272

    R4_S_LSHL_B32        41, 40, R_IMM(3)
    R4_S_LSHR_B32        44, 40, R_IMM(29)
    R4_S_ADD_CO_U32      56, 24, 41
    R4_S_ADD_CO_CI_U32   57, 25, 44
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
    R4_S_ENDPGM

; ============================================================================
; Single-Pass Direct-to-Q8_1 (uses 512 B LDS per wave to transpose 8x16 -> 32x4)
; ============================================================================
.single_pass_q8:
    R4_S_BARRIER                                    ; ensure all waves done with KV LDS
    R4_V_RCP_F32_E32     90, R_VSRC(81)
    R4_V_MOV_B32_E32     91, R_VSRC(90)
    R4_V_RCP_F32_E32     92, R_VSRC(83)
    R4_V_MOV_B32_E32     93, R_VSRC(92)
%assign _i 0
%rep 8
    R4_V_DUAL_MUL_F32    (4  + _i * 2), R_VSRC(90), (4  + _i * 2), (5  + _i * 2), R_VSRC(91), (5  + _i * 2)
    R4_V_DUAL_MUL_F32    (20 + _i * 2), R_VSRC(92), (20 + _i * 2), (21 + _i * 2), R_VSRC(93), (21 + _i * 2)
%assign _i (_i + 1)
%endrep

    ; Each wave owns a private 512 B LDS scratch at wave_id * 512
    R4_S_LSHL_B32        48, 28, R_IMM(9)           ; s48 = wave_id * 512
    R4_V_ADD_NC_U32_E32  88, 48, 1                  ; v88 = wave_base + dl * 32 (store)
    R4_V_LSHLREV_B32_E32 89, R_IMM(2), 2            ; lane * 4
    R4_V_ADD_NC_U32_E32  89, 48, 89                 ; v89 = wave_base + lane * 4 (load)
    R4_S_LSHL_B32        49, 31, R_IMM(7)           ; s49 = h * 128
    R4_S_MOV_B32_LIT     50, 3840                   ; Q8_1 row stride

    ; Loop u = 0..B-1: transpose O[u] through LDS, quantize 4 Q8_1 blocks with 1 macro copy
    R4_S_MOV_B32         36, R_IMM(0)               ; u = 0..B-1
.sp_u_lp:
    R4_S_AND_B32         40, 36, R_IMM(3)
    R4_S_LSHL_B32        40, 40, R_IMM(3)
    R4_S_MOV_B32_LIT     41, 0xFF
    R4_S_LSHL_B32        41, 41, 40
    R4_S_MOV_B32         S_EXEC_LO, 41
    R4_S_CMP_LT_U32      36, R_IMM(4)
    R4_S_CBRANCH_SCC0    .sp_st_b
    R4_DS_STORE_B128     88, 4,  0
    R4_DS_STORE_B128     88, 8,  16
    R4_DS_STORE_B128     88, 12, 256
    R4_DS_STORE_B128     88, 16, 272
    R4_S_BRANCH          .sp_st_ok
.sp_st_b:
    R4_DS_STORE_B128     88, 20, 0
    R4_DS_STORE_B128     88, 24, 16
    R4_DS_STORE_B128     88, 28, 256
    R4_DS_STORE_B128     88, 32, 272
.sp_st_ok:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_NC_U32_E32  56, 49, 2                  ; gid = h * 128 + lane
    R4_V_MOV_B32_E32     57, R_VSRC(89)             ; LDS read addr
    R4_S_MOV_B32         37, R_IMM(0)               ; blk = 0..3
.sp_blk_lp:
    R4_DS_LOAD_B32       52, 57, 0
    R4_S_WAIT_DSCNT      0
    DS_QUANT_Q8_1        52, 56, 4, 2, 60, 52
    R4_V_ADD_NC_U32_E32  56, R_IMM(32), 56
    R4_S_MOV_B32_LIT     40, 128
    R4_V_ADD_NC_U32_E32  57, 40, 57
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_LT_U32      37, R_IMM(4)
    R4_S_CBRANCH_SCC1    .sp_blk_lp

    R4_S_ADD_CO_U32      4, 4, 50
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, R_IMM(1)
    R4_S_CMP_LT_U32      36, 20
    R4_S_CBRANCH_SCC1    .sp_u_lp
    R4_S_ENDPGM

; ============================================================================
; Stage 2 Split-KV Reduce (flags & 2), block_x = 128, grid_x = B * 24 * 128
;   s[4:5]=out_q8, s[6:7]=O_part, s[8:9]=ML_part, s20=B, s23=n_chunks
; ============================================================================
.stage2_reduce:
    ; Exact integer divmod by 24: s16 = tok, s17 = h (0..23)
    R4_S_MOV_B32         18, R_IMM(24)
    R4_V_CVT_F32_U32_E32 1, 18
    R4_V_RCP_F32_E32     1, R_VSRC(1)
    R4_V_CVT_F32_U32_E32 2, 2
    R4_V_MUL_F32_E32     1, R_VSRC(2), 1
    R4_V_CVT_I32_F32_E32 1, R_VSRC(1)
    R4_V_READFIRSTLANE_B32 16, 1
    R4_S_MUL_I32         19, 16, R_IMM(24)
.s2_dhi:
    R4_S_CMP_GE_U32      2, 19
    R4_S_CBRANCH_SCC1    .s2_dhi_ok
    R4_S_SUB_CO_U32      16, 16, R_IMM(1)
    R4_S_SUB_CO_U32      19, 19, R_IMM(24)
    R4_S_BRANCH          .s2_dhi
.s2_dhi_ok:
    R4_S_SUB_CO_U32      17, 2, 19
.s2_dlo:
    R4_S_CMP_LT_U32      17, R_IMM(24)
    R4_S_CBRANCH_SCC1    .s2_ddone
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_SUB_CO_U32      17, 17, R_IMM(24)
    R4_S_BRANCH          .s2_dlo
.s2_ddone:
    R4_S_CMP_LT_U32      16, 20
    R4_S_CBRANCH_SCC0    .done

    ; out_q8 += tok * 3840
    R4_S_MOV_B32_LIT     19, 3840
    R4_S_MUL_I32         24, 16, 19
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; O_part += (tgid * n_chunks) * 512; ML_part += (tgid * n_chunks) * 8
    R4_S_MUL_I32         19, 2, 23
    R4_S_LSHL_B32        24, 19, R_IMM(9)
    R4_S_LSHR_B32        25, 19, R_IMM(23)
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, 25

    R4_S_LSHL_B32        24, 19, R_IMM(3)
    R4_S_LSHR_B32        25, 19, R_IMM(29)
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, 25

    ; Merge base-2 partials: init m = -1e30f, l = 0.0f, O = 0.0f
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = d * 4
    R4_V_MOV_B32_LIT     2, 0xF149F2CA              ; m_tot = -1e30f
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; l_tot = 0
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; o_tot = 0
    R4_S_MOV_B32_LIT     26, 512
    R4_S_MOV_B32         27, R_IMM(0)

    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .s2_mdone

.s2_mlp:
    R4_S_LOAD_B64        24, 8, 0                   ; s24 = m_c (base-2), s25 = l_c
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .s2_mnext

    R4_GLOBAL_LOAD_B32   5, 1, 6, 0                 ; v5 = O_part[c, d]
    R4_V_MAX_NUM_F32_E32 6, 24, 2                   ; m_new = max(m_tot, m_c)
    R4_V_SUB_F32_E32     7, R_VSRC(2), 6
    R4_V_EXP_F32_E32     7, R_VSRC(7)               ; scale_old = exp2(m_tot - m_new)
    R4_V_SUB_F32_E32     8, 24, 6
    R4_V_EXP_F32_E32     8, R_VSRC(8)               ; scale_c = exp2(m_c - m_new)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 7
    R4_V_FMAC_F32_E32    3, 25, 8
    R4_V_MOV_B32_E32     2, R_VSRC(6)

    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_FMAC_F32_E32    4, R_VSRC(5), 8

.s2_mnext:
    R4_S_ADD_CO_U32      6, 6, 26
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, R_IMM(8)
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, 23
    R4_S_CBRANCH_SCC1    .s2_mlp

.s2_mdone:
    R4_V_RCP_F32_E32     3, R_VSRC(3)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 3
    R4_S_LSHL_B32        19, 17, R_IMM(7)
    R4_V_ADD_NC_U32_E32  6, 19, 0
    R4_V_AND_B32_E32     7, R_IMM(31), 0
    DS_QUANT_Q8_1        4, 6, 4, 7, 8, 28

.done:
    R4_S_ENDPGM
