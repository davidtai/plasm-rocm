; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_attn_wmma_pf_kv8.asm
; Cooperative FP16-WMMA Flash-GQA prefill attention on 8.5-bit affine KV8
; cache (bits=8, group_size=64) for Inkling-2-Mini (--kv8 / PLASM_KV8=1).
;
; Identical FP16 WMMA QK/PV math, 12,288 B LDS, and 128 VGPRs as
; k_attn_wmma_pf.asm, reading 8.5-bit KV8 (1088 B/pos: q_u8[kv_cap,8,128]
; + sb_f16[kv_cap,8,4]) at 1088 B/pos vs 2048 B/pos (see PR #173) and dequantizing
; scale*u8 + bias -> RNE FP16 on load (64-bit safe to 1M+ ctx).
;
; Kernarg (64B):
;   +0x00: u64 out_q8     (Q8_1[B, 96], stride 3840 B)
;   +0x08: u64 qrgkv_f32  (float[B, 8576], stride 34304 B)
;   +0x10: u64 rel_bias   (float[1024, 16], stride 64 B)
;   +0x18: u64 sinks_f32  (float[B, 24], stride 96 B)
;   +0x20: u64 k_cache    (KV8: q_u8[kv_cap,8,128] then sb_f16[kv_cap,8,4])
;   +0x28: u64 v_cache    (KV8: q_u8[kv_cap,8,128] then sb_f16[kv_cap,8,4])
;   +0x30: u32 B          (1..1024)
;   +0x34: u32 pos0       (sequence position of row 0)
;   +0x38: u32 is_swa     (1 = SWA-1024 ring-2048, 0 = Full causal)
;   +0x3C: u32 kv_cap     (2048 for SWA, IK_MAX_SEQ for Full)
;
; Launch: block_x=192, grid_x=ceil(B/32)*8*192, lds_bytes=12288, vgprs=128
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_WMMA_F32_16X16X16_F16 4         ; vdst(8), src0(4), src1(4), src2(8 or R_IMM(0))
    dd (0xCC404000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_F16_F32_E32 2               ; vdst, src0 (RNE)
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_PK_ADD_F16 3                     ; vdst, vsrc0, src1(9b) (op_sel_hi:[1,1])
    dd (0xCC0F4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%3) & 0x1FF) << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro

%macro R4_V_PK_FMA_F16_SB 3                 ; vdst, vsrc0(f16x2), vsrc_sb(f16 scale|bias)
    dd (0xCC0E6000 | ((%1) & 0xFF))
    dd (0x08000000 | ((R_VSRC(%3) & 0x1FF) << 18) | ((R_VSRC(%3) & 0x1FF) << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro

%macro R4_V_MOV_B32_DPP 3                   ; vdst, vsrc0, dpp_ctrl16
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_PACK_B32_F16 3                  ; vdst, src0(9b), src1(9b)
    dd (0xD7110000 | ((%1) & 0xFF))
    dd (((( %3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_PK_RTZ_F16_F32 3            ; vdst, src0(9b), vsrc1
    dd (0x5E000000 | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B128 3                   ; vaddr, vdata(4), offset16
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3                    ; vdst(4), vaddr, offset16
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6                  ; vdstX, srcX0(9b), vsrcX1, vdstY, srcY0(9b), vsrcY1
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_SUB_F32 6                  ; vdstX, srcX0(9b), vsrcX1, vdstY, srcY0(9b), vsrcY1
    dd (0xC94A0000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6                 ; vdstX(even), srcX0(9b), vsrcX1, vdstY(odd), srcY0(9b), vsrcY1
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_ADD_F32 6                  ; vdstX(even), srcX0(9b), vsrcX1, vdstY(odd), srcY0(9b), vsrcY1
    dd (0xC9080000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MAX_NUM_F32 6              ; vdstX(even), srcX0(9b), vsrcX1, vdstY(odd), srcY0(9b), vsrcY1
    dd (0xCA940000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAMK_F32 7                ; vdstX(even), srcX0(9b), vsrcX1, vdstY(odd), srcY0(9b), vsrcY1, lit32
    dd (0xC8840000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
    dd (%7)
%endmacro

%macro PACK_RNE_F16 4                       ; dst, f_lo, f_hi, v_tmp
    R4_V_CVT_F16_F32_E32 %1, R_VSRC(%2)
    R4_V_CVT_F16_F32_E32 %4, R_VSRC(%3)
    R4_V_PACK_B32_F16    %1, R_VSRC(%1), R_VSRC(%4)
%endmacro

; Precompute cooperative KV8 loader VGPRs (Waves 0..3):
;   v117 = g_sb_off   = pos*64 + g*4
;   v118 = k_st_addr  = pos*256 + ((pos & 7) ^ (db*2)) * 16
;   v119 = vt_st_addr = 4096 + db*784 + (pos & 1)*384 + (pos >> 1)*4
%macro PRECOMPUTE_KV8_ADDRS 0
    R4_V_LSHRREV_B32_E32 120, R_IMM(3), 0           ; pos (0..15)
    R4_V_AND_B32_E32     121, R_IMM(7), 0           ; db  (0..7)

    R4_V_LSHLREV_B32_E32 117, R_IMM(6), 120         ; pos * 64
    R4_V_AND_B32_E32     122, R_IMM(4), 0           ; g * 4
    R4_V_ADD_NC_U32_E32  117, R_VSRC(117), 122      ; v117 = g_sb_off

    R4_V_AND_B32_E32     122, R_IMM(7), 120         ; pos & 7
    R4_V_LSHLREV_B32_E32 123, R_IMM(1), 121         ; db * 2
    R4_V_XOR_B32_E32     122, R_VSRC(122), 123
    R4_V_LSHLREV_B32_E32 122, R_IMM(4), 122         ; swiz0 * 16
    R4_V_LSHLREV_B32_E32 123, R_IMM(8), 120         ; pos * 256
    R4_V_ADD_NC_U32_E32  118, R_VSRC(123), 122      ; v118 = k_st_addr

    R4_S_MOV_B32_LIT     19, 784
    R4_V_MUL_LO_U32      119, R_VSRC(121), 19       ; db * 784
    R4_V_AND_B32_E32     122, R_IMM(1), 120         ; odd_p = pos & 1
    R4_S_MOV_B32_LIT     19, 384
    R4_V_MUL_LO_U32      122, R_VSRC(122), 19       ; odd_p * 384
    R4_V_ADD_NC_U32_E32  119, R_VSRC(119), 122
    R4_V_LSHRREV_B32_E32 122, R_IMM(1), 120         ; p = pos >> 1
    R4_V_LSHLREV_B32_E32 122, R_IMM(2), 122         ; p * 4
    R4_V_ADD_NC_U32_E32  119, R_VSRC(119), 122
    R4_V_MOV_B32_LIT     122, 4096
    R4_V_ADD_NC_U32_E32  119, R_VSRC(119), 122      ; v119 = vt_st_addr
%endmacro

; Issue full-tile cooperative KV8 global loads (Waves 0..3):
;   1x b128 (16 u8 dims for 1 pos) -> v[112:115], 1x b32 (sb_f16) -> v116.
;   Matches fp16_fp16's 2 VMEM ops/stage (1088 vs 2048 B/pos); preserves v117..v119.
%macro FAR_ISSUE_KV8_COOP 2                 ; q_sreg, sb_sreg
    R4_GLOBAL_LOAD_B128  112, 1,   %1, 0
    R4_GLOBAL_LOAD_B32   116, 117, %2, 0
%endmacro

; Dequantize 4 u8 bytes -> 2 packed FP16x2 VGPRs via bit-exact 1024+u8 trick + v_pk_fma_f16. (see k_attn_wmma_pf_i8_kv8.s)
; Uses s60=0x64646464, s61=0x04010400, s62=0x04030402, s63=0xE400E400 (-1024.0f16x2).
%macro DEQUANT4_PACK2_F16_S 6               ; src_u32_v, v_sb, dst0_v, dst1_v, tmp0_v, tmp1_v
    R4_V_PERM_B32        %5, 60, R_VSRC(%1), 61
    R4_V_PERM_B32        %6, 60, R_VSRC(%1), 62
    R4_V_PK_ADD_F16      %5, %5, 63
    R4_V_PK_ADD_F16      %6, %6, 63
    R4_V_PK_FMA_F16_SB   %3, %5, %2
    R4_V_PK_FMA_F16_SB   %4, %6, %2
%endmacro

; Continuous ping-pong QK^T (8 WMMAs): K from LDS 0..4095 -> v120..v127, Q in v80..v111 -> S in v72..v79. (see k_attn_wmma_pf_kv8.s)
; Preserves v112..v119 (in-flight V global loads).
%macro WMMA_QK_PIPELINED 0
    R4_DS_LOAD_B128      120, 2, 0                  ; db=0
    R4_DS_LOAD_B128      124, 7, 0                  ; db=1
    R4_V_XOR_B32_E32     2, R_IMM(64), 2            ; v2 -> db=2
    R4_V_XOR_B32_E32     7, R_IMM(64), 7            ; v7 -> db=3

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(120), R_VSRC(80), R_IMM(0)
    R4_DS_LOAD_B128      120, 2, 0                  ; db=2

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(124), R_VSRC(84), R_VSRC(72)
    R4_DS_LOAD_B128      124, 7, 0                  ; db=3

    R4_V_XOR_B32_E32     2, R_IMM(64), 2            ; restore v2 -> db=0 (+128 = db=4)
    R4_V_XOR_B32_E32     7, R_IMM(64), 7            ; restore v7 -> db=1 (+128 = db=5)

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(120), R_VSRC(88), R_VSRC(72)
    R4_DS_LOAD_B128      120, 2, 128                ; db=4

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(124), R_VSRC(92), R_VSRC(72)
    R4_DS_LOAD_B128      124, 7, 128                ; db=5

    R4_V_XOR_B32_E32     2, R_IMM(64), 2            ; v2 -> db=2 (+128 = db=6)
    R4_V_XOR_B32_E32     7, R_IMM(64), 7            ; v7 -> db=3 (+128 = db=7)

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(120), R_VSRC(96), R_VSRC(72)
    R4_DS_LOAD_B128      120, 2, 128                ; db=6

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(124), R_VSRC(100), R_VSRC(72)
    R4_DS_LOAD_B128      124, 7, 128                ; db=7

    R4_V_XOR_B32_E32     2, R_IMM(64), 2            ; restore v2 -> db=0
    R4_V_XOR_B32_E32     7, R_IMM(64), 7            ; restore v7 -> db=1

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(120), R_VSRC(104), R_VSRC(72)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(124), R_VSRC(108), R_VSRC(72)
%endmacro

; O += V_T @ P^T (8 WMMAs): zero-conflict ds_load_b128 from LDS_V_T (db*784).
; Uses v120..v127 for A operand; preserves v112..v119 (in-flight K[t+1]).
%macro WMMA_PV_PIPELINED 0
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

; Dequantize K[16,128] (v112..v116) -> FP16 and store to XOR-swizzled LDS 0..4095 (Waves 0..3). (see k_attn_wmma_pf_i8_kv8.s)
; Uses precomputed v118 = k_st_addr (second 16B is v118 ^ 16). Preserves v117..v119.
%macro STORE_K_LDS_COOP 0
    DEQUANT4_PACK2_F16_S 112, 116, 120, 121, 124, 125
    DEQUANT4_PACK2_F16_S 113, 116, 122, 123, 124, 125
    R4_DS_STORE_B128     118, 120, 0
    DEQUANT4_PACK2_F16_S 114, 116, 124, 125, 112, 113
    DEQUANT4_PACK2_F16_S 115, 116, 126, 127, 112, 113
    R4_V_XOR_B32_E32     112, R_IMM(16), 118
    R4_DS_STORE_B128     112, 124, 0
%endmacro

; Dequantize V[16,128] (v112..v116) -> FP16, swap halves via 1-cycle DPP row_xmask:8, (see k_attn_wmma_pf_i8_kv8.s)
; pack (pos0, pos1) pairs and store 8x b32 into LDS_V_T via precomputed v119 (Waves 0..3).
; Preserves v117..v119.
%macro STORE_VT_LDS_COOP 0
    DEQUANT4_PACK2_F16_S 112, 116, 120, 121, 126, 127
    DEQUANT4_PACK2_F16_S 113, 116, 122, 123, 112, 126
    DEQUANT4_PACK2_F16_S 114, 116, 124, 125, 112, 113
    DEQUANT4_PACK2_F16_S 115, 116, 126, 127, 112, 113

    R4_S_MOV_B32         S_VCC_LO, 41               ; VCC = even_p (0x00FF00FF)
    R4_V_CNDMASK_B32_E32 112, R_VSRC(120), 124      ; send = even ? hi : lo
    R4_V_CNDMASK_B32_E32 113, R_VSRC(121), 125
    R4_V_CNDMASK_B32_E32 114, R_VSRC(122), 126
    R4_V_CNDMASK_B32_E32 115, R_VSRC(123), 127
    R4_V_MOV_B32_DPP     112, 112, 0x0168           ; row_xmask:8 (pos 2p <-> 2p+1)
    R4_V_MOV_B32_DPP     113, 113, 0x0168
    R4_V_MOV_B32_DPP     114, 114, 0x0168
    R4_V_MOV_B32_DPP     115, 115, 0x0168
    R4_V_CNDMASK_B32_E32 120, R_VSRC(112), 120      ; pos0 = even ? lo : recv
    R4_V_CNDMASK_B32_E32 121, R_VSRC(113), 121
    R4_V_CNDMASK_B32_E32 122, R_VSRC(114), 122
    R4_V_CNDMASK_B32_E32 123, R_VSRC(115), 123
    R4_V_CNDMASK_B32_E32 124, R_VSRC(124), 112      ; pos1 = even ? recv : hi
    R4_V_CNDMASK_B32_E32 125, R_VSRC(125), 113
    R4_V_CNDMASK_B32_E32 126, R_VSRC(126), 114
    R4_V_CNDMASK_B32_E32 127, R_VSRC(127), 115

    R4_V_PERM_B32        112, R_VSRC(124), R_VSRC(120), 42
    R4_V_PERM_B32        113, R_VSRC(124), R_VSRC(120), 43
    R4_V_PERM_B32        114, R_VSRC(125), R_VSRC(121), 42
    R4_V_PERM_B32        115, R_VSRC(125), R_VSRC(121), 43
    R4_DS_STORE_B32      119, 112, (0 * 48)
    R4_DS_STORE_B32      119, 113, (1 * 48)
    R4_DS_STORE_B32      119, 114, (2 * 48)
    R4_DS_STORE_B32      119, 115, (3 * 48)

    R4_V_PERM_B32        120, R_VSRC(126), R_VSRC(122), 42
    R4_V_PERM_B32        121, R_VSRC(126), R_VSRC(122), 43
    R4_V_PERM_B32        122, R_VSRC(127), R_VSRC(123), 42
    R4_V_PERM_B32        123, R_VSRC(127), R_VSRC(123), 43
    R4_DS_STORE_B32      119, 120, (4 * 48)
    R4_DS_STORE_B32      119, 121, (5 * 48)
    R4_DS_STORE_B32      119, 122, (6 * 48)
    R4_DS_STORE_B32      119, 123, (7 * 48)
%endmacro

; Fast base-2 online softmax + skip-rescale O *= alpha + packed FP16 P. (see k_attn_wmma_pf.s)
; Uses v120..v125 only; preserves v112..v119 (in-flight K[t+1]).
%macro ONLINE_SOFTMAX_BASE2_SKIP 0
    R4_V_DUAL_MAX_NUM_F32 120, R_VSRC(72), 73, 121, R_VSRC(74), 75
    R4_V_DUAL_MAX_NUM_F32 122, R_VSRC(76), 77, 123, R_VSRC(78), 79
    R4_V_DUAL_MAX_NUM_F32 120, R_VSRC(120), 121, 123, R_VSRC(122), 123
    R4_V_MAX_NUM_F32_E32 120, R_VSRC(120), 123
    R4_DS_BPERMUTE_B32   121, 4, 120
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 120, R_VSRC(120), 121      ; v120 = m_tile

    R4_V_CMP_GT_F32_E32  R_VSRC(120), 5             ; vcc_lo = (m_tile > m_run)
    R4_S_CBRANCH_VCCZ    %%fast_no_resc

    R4_V_MAX_NUM_F32_E32 121, R_VSRC(5), 120        ; m_new
    R4_V_SUB_F32_E32     122, R_VSRC(5), 121        ; m_run - m_new
    R4_V_MUL_F32_E32     122, 50, 122               ; * log2(e)
    R4_V_EXP_F32_E32     122, R_VSRC(122)           ; v122 = alpha (bank 2)
    R4_V_MOV_B32_E32     5, R_VSRC(121)             ; m_run = m_new
    R4_V_MUL_F32_E32     6, R_VSRC(6), 122          ; l_run *= alpha
    R4_V_MOV_B32_E32     123, R_VSRC(122)           ; v123 = alpha (bank 3)
%assign _or 8
%rep 32
    R4_V_DUAL_MUL_F32    _or, R_VSRC(122), _or, (_or + 1), R_VSRC(123), (_or + 1)
%assign _or (_or + 2)
%endrep

%%fast_no_resc:
    R4_V_MOV_B32_E32     124, R_VSRC(5)             ; bank 0
    R4_V_DUAL_SUB_F32    72, R_VSRC(72), 124, 73, R_VSRC(73), 5
    R4_V_DUAL_SUB_F32    74, R_VSRC(74), 124, 75, R_VSRC(75), 5
    R4_V_DUAL_SUB_F32    76, R_VSRC(76), 124, 77, R_VSRC(77), 5
    R4_V_DUAL_SUB_F32    78, R_VSRC(78), 124, 79, R_VSRC(79), 5
    R4_V_MOV_B32_E32     124, 50                    ; log2(e) bank 0
    R4_V_MOV_B32_E32     125, 50                    ; log2(e) bank 1
    R4_V_DUAL_MUL_F32    72, R_VSRC(124), 72, 73, R_VSRC(125), 73
    R4_V_DUAL_MUL_F32    74, R_VSRC(124), 74, 75, R_VSRC(125), 75
    R4_V_DUAL_MUL_F32    76, R_VSRC(124), 76, 77, R_VSRC(125), 77
    R4_V_DUAL_MUL_F32    78, R_VSRC(124), 78, 79, R_VSRC(125), 79
    R4_V_EXP_F32_E32     72, R_VSRC(72)
    R4_V_EXP_F32_E32     73, R_VSRC(73)
    R4_V_EXP_F32_E32     74, R_VSRC(74)
    R4_V_EXP_F32_E32     75, R_VSRC(75)
    R4_V_EXP_F32_E32     76, R_VSRC(76)
    R4_V_EXP_F32_E32     77, R_VSRC(77)
    R4_V_EXP_F32_E32     78, R_VSRC(78)
    R4_V_EXP_F32_E32     79, R_VSRC(79)

    R4_V_DUAL_ADD_F32    120, R_VSRC(72), 73, 121, R_VSRC(74), 75
    R4_V_DUAL_ADD_F32    122, R_VSRC(76), 77, 123, R_VSRC(78), 79
    R4_V_DUAL_ADD_F32    120, R_VSRC(120), 121, 123, R_VSRC(122), 123
    R4_V_ADD_F32_E32     120, R_VSRC(120), 123
    R4_DS_BPERMUTE_B32   121, 4, 120
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     120, R_VSRC(120), 121
    R4_V_ADD_F32_E32     6, R_VSRC(6), 120

    PACK_RNE_F16         72, 72, 73, 124
    PACK_RNE_F16         73, 74, 75, 124
    PACK_RNE_F16         74, 76, 77, 124
    PACK_RNE_F16         75, 78, 79, 124
%endmacro

%macro REL_BIAS_FAST_CHUNK4 1               ; c = 0..3
    %assign _coff ((%1) * 16)
    R4_GLOBAL_LOAD_B128  112, 126, 36, _coff        ; R[q, c*4..c*4+3]
    R4_V_MOV_B32_E32     124, R_VSRC(127)           ; d0 * 64
    R4_V_ADD_NC_U32_E32  125, 48, 124               ; (d0 - 1) * 64
    R4_GLOBAL_LOAD_B128  116, 124, 8, _coff         ; P_rel[d0]
    R4_GLOBAL_LOAD_B128  120, 125, 8, _coff         ; P_rel[d1]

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

%macro REL_BIAS_GUARD_CHUNK4 1              ; c = 0..3
    %assign _coff ((%1) * 16)
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     115, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B128  112, 126, 36, _coff
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0

    R4_V_MOV_B32_E32     120, R_VSRC(127)
%assign _rr 0
%rep 8
    R4_V_CMP_GT_U32_E32  46, 120
    R4_S_AND_B32         19, S_VCC_LO, 28
    R4_S_AND_SAVEEXEC_B32 31, 19
    R4_S_CBRANCH_EXECZ   %%sk_r_%1_%+_rr
    R4_V_LSHLREV_B32_E32 121, R_IMM(6), 120
    R4_GLOBAL_LOAD_B128  116, 121, 8, _coff
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    (72 + _rr), R_VSRC(112), 116
    R4_V_FMAC_F32_E32    (72 + _rr), R_VSRC(113), 117
    R4_V_FMAC_F32_E32    (72 + _rr), R_VSRC(114), 118
    R4_V_FMAC_F32_E32    (72 + _rr), R_VSRC(115), 119
%%sk_r_%1_%+_rr:
    R4_S_MOV_B32         S_EXEC_LO, 31
%if _rr < 7
    R4_V_ADD_NC_U32_E32  120, R_NEG(1), 120
%endif
%assign _rr (_rr + 1)
%endrep
%endmacro

; Cooperative KV8 global load for near-range tile s24 (handles SWA wrap + partial tail). (see k_attn_wmma_pf.s)
; q_sreg = 32 (K) or 34 (V); sb_sreg = 56 (K) or 58 (V); dst = v112..v116 (Waves 0..3 only).
; Uses precomputed v117 = g_sb_off.
%macro NEAR_ISSUE_KV8_COOP 2                ; q_sreg, sb_sreg
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      27, 19                     ; full tile?
    R4_S_CBRANCH_SCC0    %%part
    FAR_ISSUE_KV8_COOP   %1, %2
    R4_S_BRANCH          %%done
%%part:
%assign _z 112
%rep 5
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep
    R4_V_LSHRREV_B32_E32 120, R_IMM(3), 0           ; pos (0..15)
    R4_V_ADD_NC_U32_E32  120, 24, 120               ; k_base + pos
    R4_V_CMP_GE_U32_E32  27, 120
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    FAR_ISSUE_KV8_COOP   %1, %2
    R4_S_MOV_B32         S_EXEC_LO, 31
%%done:
%endmacro

RDNA4_KERNEL_DESC 256, 64, 12288, 128, 0, 0x80
times (256 - 64) db 0

    ; Load kernargs
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = q_tile32 * 8 + kvh
    R4_S_LOAD_B256       4, 0, 0                    ; s4:5=out_q8, s6:7=qrgkv, s8:9=rel_bias, s10:11=sinks
    R4_S_LOAD_B256       12, 0, 32                  ; s12:13=kc, s14:15=vc, s16=B, s17=pos0, s18=is_swa, s19=kv_cap
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         51, 19                     ; s51 = kv_cap (2048 or IK_MAX_SEQ)

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    ; Decompose tgid: kvh = tgid & 7 (s20), q0_wg = (tgid >> 3) * 32 (s2)
    R4_S_AND_B32         20, 2, R_IMM(7)
    R4_S_LSHR_B32        2, 2, R_IMM(3)
    R4_S_LSHL_B32        2, 2, R_IMM(5)             ; s2 = q0_wg

    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC0    .exit

    ; wg_n_q = min(32, B - q0_wg) -> s44
    R4_S_SUB_CO_U32      44, 16, 2
    R4_S_CMP_LT_U32      44, R_IMM(32)
    R4_S_CBRANCH_SCC1    .wgnq_ok
    R4_S_MOV_B32         44, R_IMM(32)
.wgnq_ok:

    ; wave_id = tid >> 5 (0..5) -> s21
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
    R4_S_ADD_CO_U32      22, 19, 22                 ; s22 = h (0..23)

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

    ; Compute 64-bit KV8 bases (safe at 1M+ ctx):
    ;   s[52:53] = k_sb_base = k_cache + (kv_cap << 10) + kvh * 8
    ;   s[54:55] = v_sb_base = v_cache + (kv_cap << 10) + kvh * 8
    ;   s[12:13] = k_q_base  = k_cache + kvh * 128
    ;   s[14:15] = v_q_base  = v_cache + kvh * 128
    R4_S_LSHL_B32        32, 51, R_IMM(10)
    R4_S_LSHR_B32        33, 51, R_IMM(22)
    R4_S_LSHL_B32        19, 20, R_IMM(3)
    R4_S_ADD_CO_U32      32, 32, 19
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      52, 12, 32
    R4_S_ADD_CO_CI_U32   53, 13, 33
    R4_S_ADD_CO_U32      54, 14, 32
    R4_S_ADD_CO_CI_U32   55, 15, 33

    R4_S_LSHL_B32        19, 20, R_IMM(7)           ; kvh * 128
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 19
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Per-lane constants: lane (v112), col = lane & 15 (v1), half = lane >> 4 (v113)
    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_AND_B32_E32     1, R_IMM(15), 112
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 112

    ; v4 = (lane ^ 16) * 4 (bpermute partner)
    R4_V_XOR_B32_E32     4, R_IMM(16), 112
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4

    ; s_q_valid (s28) = (sub_n_q > col)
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

    ; Load Q[q0_w + col, h, 0..127], pre-scale by 1/sqrt(128), pack RNE FP16 -> v[80:111]
    R4_S_LSHL_B32        19, 22, R_IMM(9)
    R4_S_ADD_CO_U32      32, 6, 19
    R4_S_ADD_CO_CI_U32   33, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     19, 34304
    R4_V_MUL_LO_U32      72, R_VSRC(1), 19
    R4_V_LSHLREV_B32_E32 73, R_IMM(5), 113          ; half * 32
    R4_V_ADD_NC_U32_E32  72, R_VSRC(72), 73

%assign _db 0
%rep 8
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     115, R_IMM(0)
    R4_V_MOV_B32_E32     116, R_IMM(0)
    R4_V_MOV_B32_E32     117, R_IMM(0)
    R4_V_MOV_B32_E32     118, R_IMM(0)
    R4_V_MOV_B32_E32     119, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B128  112, 72, 32, (_db * 64 + 0)
    R4_GLOBAL_LOAD_B128  116, 72, 32, (_db * 64 + 16)
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_LIT     112, 0x3DB504F3, 112
    R4_V_MUL_F32_LIT     113, 0x3DB504F3, 113
    R4_V_MUL_F32_LIT     114, 0x3DB504F3, 114
    R4_V_MUL_F32_LIT     115, 0x3DB504F3, 115
    R4_V_MUL_F32_LIT     116, 0x3DB504F3, 116
    R4_V_MUL_F32_LIT     117, 0x3DB504F3, 117
    R4_V_MUL_F32_LIT     118, 0x3DB504F3, 118
    R4_V_MUL_F32_LIT     119, 0x3DB504F3, 119
    PACK_RNE_F16         (80 + _db * 4 + 0), 112, 113, 73
    PACK_RNE_F16         (80 + _db * 4 + 1), 114, 115, 73
    PACK_RNE_F16         (80 + _db * 4 + 2), 116, 117, 73
    PACK_RNE_F16         (80 + _db * 4 + 3), 118, 119, 73
%assign _db (_db + 1)
%endrep

    ; Precompute XOR-swizzled K LDS read addrs (v2 = db=0, v7 = db=1) and V_T LDS read addr (v3)
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112
    R4_V_AND_B32_E32     113, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 114, R_IMM(8), 1

    R4_V_XOR_B32_E32     2, R_VSRC(112), 113
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(114), 2

    R4_V_OR_B32_E32      7, R_IMM(2), 112
    R4_V_XOR_B32_E32     7, R_VSRC(7), 113
    R4_V_LSHLREV_B32_E32 7, R_IMM(4), 7
    R4_V_ADD_NC_U32_E32  7, R_VSRC(114), 7

    R4_S_MOV_B32_LIT     19, 48
    R4_V_MUL_LO_U32      3, R_VSRC(1), 19
    R4_V_LSHLREV_B32_E32 113, R_IMM(4), 112
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113
    R4_V_MOV_B32_LIT     113, 4096
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113

    ; Reuse v1 as cooperative global q_u8 load offset for Waves 0..3: (see k_attn_wmma_pf.s)
    ;   pos = tid >> 3 (0..15), db = tid & 7 (0..7) -> v1 = pos*1024 + db*16
    R4_V_LSHRREV_B32_E32 113, R_IMM(3), 0
    R4_V_AND_B32_E32     114, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(10), 113          ; pos * 1024
    R4_V_LSHLREV_B32_E32 114, R_IMM(4), 114         ; db * 16
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 114          ; v1 = g_q_off (16B per thread)
    PRECOMPUTE_KV8_ADDRS

    ; Zero O[0..63] = v[8..71]
%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; Loop constants: s42/s43 = v_perm_b32 masks, s46=1024, s47=2047, s48=-64, s50=log2(e), s29=-2^99
    ;                 s60..s63 = packed FP16x2 KV8 dequant constants
    R4_S_MOV_B32_LIT     41, 0x00FF00FF             ; even_p lane mask ((tid & 8) == 0)
    R4_S_MOV_B32_LIT     42, 0x05040100
    R4_S_MOV_B32_LIT     43, 0x07060302
    R4_S_MOV_B32_LIT     46, 1024
    R4_S_MOV_B32_LIT     47, 2047
    R4_S_MOV_B32_LIT     48, 0xFFFFFFC0             ; -64
    R4_S_MOV_B32_LIT     50, 0x3FB8AA3B             ; log2(e)
    R4_S_MOV_B32_LIT     29, 0xF1000000
    R4_S_MOV_B32_LIT     60, 0x64646464             ; high byte for FP16 1024.0 + u8
    R4_S_MOV_B32_LIT     61, 0x04010400             ; v_perm u8[0,1] -> f16x2(1024+b0, 1024+b1)
    R4_S_MOV_B32_LIT     62, 0x04030402             ; v_perm u8[2,3] -> f16x2(1024+b2, 1024+b3)
    R4_S_MOV_B32_LIT     63, 0xE400E400             ; f16x2(-1024.0, -1024.0)

    ; k_base (s24) = is_swa && q_pos_min_wg >= 1024 ? ((q_pos_min_wg - 1023) & ~15) : 0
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
    R4_S_LSHL_B32        25, 25, R_IMM(4)           ; s25 = far_end (>= 16)

    ; Running tile ptrs: q steps by s30=16384 B/tile; sb steps by s46=1024 B/tile
    R4_S_MOV_B32         32, 12
    R4_S_MOV_B32         33, 13
    R4_S_MOV_B32         34, 14
    R4_S_MOV_B32         35, 15
    R4_S_MOV_B32         56, 52
    R4_S_MOV_B32         57, 53
    R4_S_MOV_B32         58, 54
    R4_S_MOV_B32         59, 55
    R4_S_MOV_B32_LIT     30, 16384                  ; 16 * 1024 B

    ; Prologue: load K[0], dequant & store to LDS_K, issue V[0] -> v112..v117, barrier
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .far_pro_bar
    FAR_ISSUE_KV8_COOP   32, 56
    R4_S_WAIT_LOADCNT    0
    STORE_K_LDS_COOP
    FAR_ISSUE_KV8_COOP   34, 58                     ; prefetch V[0]
    R4_S_WAIT_DSCNT      0
.far_pro_bar:
    R4_S_BARRIER
    R4_S_ADD_CO_U32      32, 32, 30
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 30
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      56, 56, 46
    R4_S_ADD_CO_CI_U32   57, 57, R_IMM(0)
    R4_S_ADD_CO_U32      58, 58, 46
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)

.far_loop:
    ; 1. S = K[t] @ Q^T (8 ping-pong WMMAs overlapped with V[t] KV8 load)
    WMMA_QK_PIPELINED

    ; 2. Wait V[t], dequant, transpose & store V_T[t] -> LDS_V_T, prefetch K[t+1]
    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .far_sm
    R4_S_WAIT_LOADCNT    0
    STORE_VT_LDS_COOP
    R4_S_CMP_LT_U32      24, 25
    R4_S_CBRANCH_SCC0    .far_sm
    FAR_ISSUE_KV8_COOP   32, 56                     ; prefetch K[t+1] overlapped with softmax + PV
    R4_S_ADD_CO_U32      32, 32, 30
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      56, 56, 46
    R4_S_ADD_CO_CI_U32   57, 57, R_IMM(0)

.far_sm:
    ; 3. Base-2 skip-rescale online softmax (preserves v112..v119) (see k_attn_wmma_pf.s)
    ONLINE_SOFTMAX_BASE2_SKIP

    ; 4. Barrier, then O += V_T[t] @ P^T (8 ping-pong WMMAs)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    WMMA_PV_PIPELINED

    ; 5. If more far tiles: dequant & store K[t+1] -> LDS_K, issue V[t+1], barrier, loop
    R4_S_CMP_LT_U32      24, 25
    R4_S_CBRANCH_SCC0    .near_enter

    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .far_bar2
    R4_S_WAIT_LOADCNT    0
    STORE_K_LDS_COOP
    FAR_ISSUE_KV8_COOP   34, 58                     ; prefetch V[t+1] overlapped with next QK
    R4_S_ADD_CO_U32      34, 34, 30
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      58, 58, 46
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
    R4_S_WAIT_DSCNT      0
.far_bar2:
    R4_S_BARRIER
    R4_S_BRANCH          .far_loop

    ; =========================================================================
    ; PHASE 2: 2-Barrier Software-Pipelined Near-Range & Boundary KV Loop (see k_attn_wmma_pf_i8.s)
    ; =========================================================================
.near_enter:
    R4_S_CMP_GE_U32      27, 24
    R4_S_CBRANCH_SCC0    .epilogue

    ; Near prologue: load K[k_base] -> LDS_K, prefetch V[k_base] -> v112..v117, barrier
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .near_pro_bar
    R4_S_MOV_B32         19, 24
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .np_slot_ok
    R4_S_AND_B32         19, 19, 47
.np_slot_ok:
    R4_S_LSHL_B32        32, 19, R_IMM(10)
    R4_S_LSHR_B32        33, 19, R_IMM(22)
    R4_S_ADD_CO_U32      34, 14, 32
    R4_S_ADD_CO_CI_U32   35, 15, 33
    R4_S_ADD_CO_U32      32, 12, 32
    R4_S_ADD_CO_CI_U32   33, 13, 33
    R4_S_LSHL_B32        56, 19, R_IMM(6)
    R4_S_LSHR_B32        57, 19, R_IMM(26)
    R4_S_ADD_CO_U32      58, 54, 56
    R4_S_ADD_CO_CI_U32   59, 55, 57
    R4_S_ADD_CO_U32      56, 52, 56
    R4_S_ADD_CO_CI_U32   57, 53, 57
    NEAR_ISSUE_KV8_COOP  32, 56
    R4_S_WAIT_LOADCNT    0
    STORE_K_LDS_COOP
    NEAR_ISSUE_KV8_COOP  34, 58
    R4_S_WAIT_DSCNT      0
.near_pro_bar:
    R4_S_BARRIER

.near_loop:
    ; 1. S = K[t] @ Q^T (overlapped with V[t] KV8 load)
    WMMA_QK_PIPELINED

    ; 2. Dequant & store V_T[t] -> LDS_V_T (Waves 0..3; frees v112..v119)
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .nrel_chk
    R4_S_WAIT_LOADCNT    0
    STORE_VT_LDS_COOP

.nrel_chk:
    ; 3. Relative bias (per-wave check using s49 = q_pos_min_w)
    R4_S_MOV_B32_LIT     19, 1039
    R4_S_ADD_CO_U32      19, 24, 19
    R4_S_CMP_LT_U32      49, 19
    R4_S_CBRANCH_SCC0    .nrel_done
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .nrel_done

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
    R4_S_CBRANCH_SCC0    .nrel_guard
    R4_S_ADD_CO_U32      19, 49, 23
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)
    R4_S_SUB_CO_U32      19, 19, 24
    R4_S_CMP_LT_U32      19, 46
    R4_S_CBRANCH_SCC0    .nrel_guard

    R4_V_LSHLREV_B32_E32 127, R_IMM(6), 127
    R4_S_AND_SAVEEXEC_B32 31, 28
    REL_BIAS_FAST_CHUNK4 0
    REL_BIAS_FAST_CHUNK4 1
    REL_BIAS_FAST_CHUNK4 2
    REL_BIAS_FAST_CHUNK4 3
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_BRANCH          .nrel_done

.nrel_guard:
    REL_BIAS_GUARD_CHUNK4 0
    REL_BIAS_GUARD_CHUNK4 1
    REL_BIAS_GUARD_CHUNK4 2
    REL_BIAS_GUARD_CHUNK4 3
.nrel_done:

    ; 4. Causal / SWA-1024 masking
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      49, 19
    R4_S_CBRANCH_SCC0    .ndo_mask
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ndo_sm
    R4_S_ADD_CO_U32      19, 49, 23
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)
    R4_S_SUB_CO_U32      19, 19, 24
    R4_S_CMP_LT_U32      19, 46
    R4_S_CBRANCH_SCC1    .ndo_sm

.ndo_mask:
    R4_V_AND_B32_E32     119, R_IMM(15), 0
    R4_V_ADD_NC_U32_E32  119, 49, 119
    R4_V_AND_B32_E32     118, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 118, R_IMM(1), 118
    R4_V_ADD_NC_U32_E32  118, 24, 118
    R4_V_MOV_B32_E32     117, 29

    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC0    .nmask_swa
%assign _r 0
%rep 8
    R4_V_CMP_GE_U32_E32  R_VSRC(119), 118
    R4_V_CNDMASK_B32_E32 (72 + _r), R_VSRC(117), (72 + _r)
%if _r < 7
    R4_V_ADD_NC_U32_E32  118, R_IMM(1), 118
%endif
%assign _r (_r + 1)
%endrep
    R4_S_BRANCH          .ndo_sm

.nmask_swa:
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

.ndo_sm:
    ; 5. Online softmax + prefetch K[t+1] (Waves 0..3) + barrier + O += V_T @ P^T (see k_attn_wmma_pf.s)
    ONLINE_SOFTMAX_BASE2_SKIP

    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .near_bar1
    R4_S_CMP_GE_U32      27, 24
    R4_S_CBRANCH_SCC0    .near_bar1
    R4_S_MOV_B32         19, 24
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .nn_slot_ok
    R4_S_AND_B32         19, 19, 47
.nn_slot_ok:
    R4_S_LSHL_B32        32, 19, R_IMM(10)
    R4_S_LSHR_B32        33, 19, R_IMM(22)
    R4_S_ADD_CO_U32      34, 14, 32
    R4_S_ADD_CO_CI_U32   35, 15, 33
    R4_S_ADD_CO_U32      32, 12, 32
    R4_S_ADD_CO_CI_U32   33, 13, 33
    R4_S_LSHL_B32        56, 19, R_IMM(6)
    R4_S_LSHR_B32        57, 19, R_IMM(26)
    R4_S_ADD_CO_U32      58, 54, 56
    R4_S_ADD_CO_CI_U32   59, 55, 57
    R4_S_ADD_CO_U32      56, 52, 56
    R4_S_ADD_CO_CI_U32   57, 53, 57
    PRECOMPUTE_KV8_ADDRS                            ; restore v117..v119 after rel_bias/mask
    NEAR_ISSUE_KV8_COOP  32, 56                     ; prefetch K[t+1] overlapped with PV
.near_bar1:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    WMMA_PV_PIPELINED

    ; 6. If more near tiles: dequant & store K[t+1] -> LDS_K, prefetch V[t+1], barrier, loop
    R4_S_CMP_GE_U32      27, 24
    R4_S_CBRANCH_SCC0    .epilogue

    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .near_bar2
    R4_S_WAIT_LOADCNT    0
    STORE_K_LDS_COOP
    NEAR_ISSUE_KV8_COOP  34, 58                     ; prefetch V[t+1] overlapped with next QK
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
