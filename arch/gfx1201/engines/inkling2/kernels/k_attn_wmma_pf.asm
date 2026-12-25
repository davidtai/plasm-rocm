; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_attn_wmma_pf.asm
; Cooperative FP16-WMMA Flash-GQA prefill attention for Inkling-2-Mini.
;
; Geometry: 24 Q heads / 8 KV heads (3:1 GQA), head_dim=128, F16 KV cache.
; 6 Wave32s per WG (block_x=192): 2 Q-blocks of 16 x 3 Q heads sharing one
; KV head (96 query vectors sharing one K[16,128] + transposed V_T[128,16]
; tile in 12,288 B LDS).
;
; Optimizations:
;   - Q_tile=32 (block_x=192): 2x KV reuse (96 FLOPs/B), 128-thread balanced KV loader
;   - Split K-loop: zero-branch software-pipelined far-range loop (dist >= 1024:
;     no rel_bias, no causal/SWA mask, K[t+1]/V[t] global loads overlapped
;     with continuous ping-pong QK & PV WMMAs) + fast near-range loop (dist < 1024)
;   - Transposed V_T[8, 16, 48B] in LDS (db*784 zero-conflict layout: in-register
;     v_perm_b32 transpose on write -> 8 zero-conflict ds_load_b128 instead of 64 u16)
;   - Bit-exact skip-rescale online softmax (skips O *= alpha on >95% of tiles)
;     + RNE v_pack_b32_f16
;   - 2-barrier software-pipelined near-range loop (K[t+1] overlapped with PV)
;     + 5-cycle staggered VOPD interior rel_bias (exact 0+1+2+3 sum order)
;
; Kernarg (64B):
;   +0x00: u64 out_q8     (Q8_1[B, 96], stride 3840 B)
;   +0x08: u64 qrgkv_f32  (float[B, 8576], stride 34304 B)
;   +0x10: u64 rel_bias   (float[1024, 16], stride 64 B)
;   +0x18: u64 sinks_f32  (float[B, 24], stride 96 B)
;   +0x20: u64 k_cache    (F16[kv_cap, 8, 128], pos stride 2048 B)
;   +0x28: u64 v_cache    (F16[kv_cap, 8, 128], pos stride 2048 B)
;   +0x30: u32 B          (1..1024)
;   +0x34: u32 pos0       (sequence position of row 0)
;   +0x38: u32 is_swa     (1 = SWA-1024 ring-2048, 0 = Full causal)
;   +0x3C: u32 pad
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

%macro R4_V_PACK_B32_F16 3                  ; vdst, src0(9b), src1(9b)
    dd (0xD7110000 | ((%1) & 0xFF))
    dd ((((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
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

%macro PACK_RNE_F16 4                       ; dst, f_lo, f_hi, v_tmp
    R4_V_CVT_F16_F32_E32 %1, R_VSRC(%2)
    R4_V_CVT_F16_F32_E32 %4, R_VSRC(%3)
    R4_V_PACK_B32_F16    %1, R_VSRC(%1), R_VSRC(%4)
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

; Store K[16,128] from v112..v119 (Waves 0..3 only: pos0=2*(tid>>4), pos1=pos0+1) to XOR-swizzled LDS 0..4095.
; Uses v120..v123 as scratch (dead after PV WMMAs).
%macro STORE_K_LDS_COOP 0
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    %%skip_k
    R4_V_LSHRREV_B32_E32 122, R_IMM(4), 0           ; p = tid >> 4 (0..7)
    R4_V_LSHLREV_B32_E32 122, R_IMM(1), 122         ; pos0 = 2*p (even: 0,2,...,14)
    R4_V_AND_B32_E32     123, R_IMM(15), 0          ; col_t (0..15)
    R4_V_AND_B32_E32     120, R_IMM(7), 122         ; pos0 & 7 (even)
    R4_V_XOR_B32_E32     120, R_VSRC(123), 120
    R4_V_LSHLREV_B32_E32 120, R_IMM(4), 120         ; swiz0 * 16
    R4_V_LSHLREV_B32_E32 121, R_IMM(8), 122         ; pos0 * 256
    R4_V_ADD_NC_U32_E32  120, R_VSRC(121), 120      ; k_st0
    R4_V_XOR_B32_E32     121, R_IMM(16), 120        ; pos1=pos0+1 flips bit 0 of (pos&7) -> ^16
    R4_DS_STORE_B128     120, 112, 0
    R4_DS_STORE_B128     121, 116, 256
%%skip_k:
%endmacro

; Transpose V[2p] (v112..v115) and V[2p+1] (v116..v119) in-register and store 8x b32 into LDS_V_T (Waves 0..3 only).
; Uses s42 = 0x05040100, s43 = 0x07060302, v120..v125 as scratch.
%macro STORE_VT_LDS_COOP 0
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    %%skip_v
    ; Compute v124 = 4096 + (col_t >> 1)*784 + (col_t & 1)*384 + p*4
    R4_V_AND_B32_E32     125, R_IMM(15), 0          ; col_t
    R4_V_LSHRREV_B32_E32 124, R_IMM(1), 125         ; db = col_t >> 1 (0..7)
    R4_S_MOV_B32_LIT     19, 784
    R4_V_MUL_LO_U32      124, R_VSRC(124), 19       ; db * 784
    R4_V_AND_B32_E32     125, R_IMM(1), 125         ; col_t & 1
    R4_S_MOV_B32_LIT     19, 384
    R4_V_MUL_LO_U32      125, R_VSRC(125), 19       ; (col_t & 1) * 384
    R4_V_ADD_NC_U32_E32  124, R_VSRC(124), 125
    R4_V_LSHRREV_B32_E32 125, R_IMM(4), 0           ; p = tid >> 4 (0..7)
    R4_V_LSHLREV_B32_E32 125, R_IMM(2), 125         ; p * 4
    R4_V_ADD_NC_U32_E32  124, R_VSRC(124), 125
    R4_V_MOV_B32_LIT     125, 4096
    R4_V_ADD_NC_U32_E32  124, R_VSRC(124), 125

    R4_V_PERM_B32        120, R_VSRC(116), R_VSRC(112), 42
    R4_V_PERM_B32        121, R_VSRC(116), R_VSRC(112), 43
    R4_V_PERM_B32        122, R_VSRC(117), R_VSRC(113), 42
    R4_V_PERM_B32        123, R_VSRC(117), R_VSRC(113), 43
    R4_DS_STORE_B32      124, 120, (0 * 48)
    R4_DS_STORE_B32      124, 121, (1 * 48)
    R4_DS_STORE_B32      124, 122, (2 * 48)
    R4_DS_STORE_B32      124, 123, (3 * 48)

    R4_V_PERM_B32        120, R_VSRC(118), R_VSRC(114), 42
    R4_V_PERM_B32        121, R_VSRC(118), R_VSRC(114), 43
    R4_V_PERM_B32        122, R_VSRC(119), R_VSRC(115), 42
    R4_V_PERM_B32        123, R_VSRC(119), R_VSRC(115), 43
    R4_DS_STORE_B32      124, 120, (4 * 48)
    R4_DS_STORE_B32      124, 121, (5 * 48)
    R4_DS_STORE_B32      124, 122, (6 * 48)
    R4_DS_STORE_B32      124, 123, (7 * 48)
%%skip_v:
%endmacro

; Bit-exact online softmax + skip-rescale O *= alpha + RNE FP16 P pack. (see k_attn_wmma_pf.s)
; Q is pre-scaled by 1/sqrt(128) (matches original bit-for-bit); s50 = log2(e) = 0x3FB8AA3B.
; Uses v120..v125 only; preserves v112..v119 (in-flight K[t+1]).
%macro ONLINE_SOFTMAX_BASE2_SKIP 0
    R4_V_MAX_NUM_F32_E32 120, R_VSRC(72), 73
    R4_V_MAX_NUM_F32_E32 121, R_VSRC(74), 75
    R4_V_MAX_NUM_F32_E32 122, R_VSRC(76), 77
    R4_V_MAX_NUM_F32_E32 123, R_VSRC(78), 79
    R4_V_MAX_NUM_F32_E32 120, R_VSRC(120), 121
    R4_V_MAX_NUM_F32_E32 122, R_VSRC(122), 123
    R4_V_MAX_NUM_F32_E32 120, R_VSRC(120), 122
    R4_DS_BPERMUTE_B32   121, 4, 120
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 120, R_VSRC(120), 121      ; v120 = m_tile

    ; Fast skip-rescale check: if m_tile <= m_run for all 32 lanes, skip alpha & O *= alpha
    R4_V_CMP_GT_F32_E32  R_VSRC(120), 5             ; vcc_lo = (m_tile > m_run)
    R4_S_CBRANCH_VCCZ    %%fast_no_resc

    ; Slow path (any lane increased m_run): update m_run, rescale l_run and O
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
    ; P = exp2((S - m_run) * log2(e)) using VOPD dual_sub + dual_mul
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

    R4_V_ADD_F32_E32     120, R_VSRC(72), 73
    R4_V_ADD_F32_E32     121, R_VSRC(74), 75
    R4_V_ADD_F32_E32     122, R_VSRC(76), 77
    R4_V_ADD_F32_E32     123, R_VSRC(78), 79
    R4_V_ADD_F32_E32     120, R_VSRC(120), 121
    R4_V_ADD_F32_E32     122, R_VSRC(122), 123
    R4_V_ADD_F32_E32     120, R_VSRC(120), 122
    R4_DS_BPERMUTE_B32   121, 4, 120
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     120, R_VSRC(120), 121
    R4_V_ADD_F32_E32     6, R_VSRC(6), 120

    PACK_RNE_F16         72, 72, 73, 124
    PACK_RNE_F16         73, 74, 75, 124
    PACK_RNE_F16         74, 76, 77, 124
    PACK_RNE_F16         75, 78, 79, 124
%endmacro

; Interior (all 0 <= d_r < 1024) staggered VOPD rel_bias chunk c (0..3). (see k_attn_wmma_pf_i8.s)
; Caller masked EXEC by s28. Expects v126 = col * 34304, v127 = d0 * 64, s48 = -64.
; Staggered VOPD preserves 0+1+2+3 sum order (0.00e+00 bit-exact) in 5 cycles/pair.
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
    R4_V_ADD_NC_U32_E32  124, 48, 125               ; d_{2rp+2} * 64
    R4_V_ADD_NC_U32_E32  125, 48, 124               ; d_{2rp+3} * 64
    R4_GLOBAL_LOAD_B128  116, 124, 8, _coff
    R4_GLOBAL_LOAD_B128  120, 125, 8, _coff
%endif
%assign _rp (_rp + 1)
%endrep
%endmacro

; Guarded boundary rel_bias chunk c (0..3) when some d_r may be outside [0, 1024).
; Expects v126 = col * 34304, v127 = d0 = q_pos - (k_base + half*8).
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
    R4_V_CMP_GT_U32_E32  46, 120                    ; 1024 > d_r?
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

; Cooperative K or V global load for near-range tile s24 (handles SWA wrap + partial tail). (see k_attn_wmma_pf.s)
; ptr_sreg = 32 (k_tile_ptr) or 34 (v_tile_ptr); dst = v112..v119 (Waves 0..3 only).
%macro NEAR_ISSUE_KV_COOP 1                 ; ptr_sreg (32 for K, 34 for V)
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      27, 19                     ; full tile?
    R4_S_CBRANCH_SCC0    %%part
    R4_GLOBAL_LOAD_B128  112, 1, %1, 0
    R4_GLOBAL_LOAD_B128  116, 1, %1, 2048
    R4_S_BRANCH          %%done
%%part:
%assign _z 112
%rep 8
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep
    R4_V_LSHRREV_B32_E32 120, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 120, R_IMM(1), 120         ; 2*p
    R4_V_ADD_NC_U32_E32  120, 24, 120               ; k_base + 2*p
    R4_V_CMP_GE_U32_E32  27, 120
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_GLOBAL_LOAD_B128  112, 1, %1, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_V_ADD_NC_U32_E32  120, R_IMM(1), 120
    R4_V_CMP_GE_U32_E32  27, 120
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_GLOBAL_LOAD_B128  116, 1, %1, 2048
    R4_S_MOV_B32         S_EXEC_LO, 31
%%done:
%endmacro

RDNA4_KERNEL_DESC 256, 64, 12288, 128, 0, 0x80
times (256 - 64) db 0

    ; Load kernargs
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = q_tile32 * 8 + kvh
    R4_S_LOAD_B256       4, 0, 0                    ; s4:5=out_q8, s6:7=qrgkv, s8:9=rel_bias, s10:11=sinks
    R4_S_LOAD_B256       12, 0, 32                  ; s12:13=kc, s14:15=vc, s16=B, s17=pos0, s18=is_swa
    R4_S_WAIT_KMCNT      0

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
    ; q_sub = (wave_id >= 3) ? 1 : 0 -> s45; g = wave_id - q_sub*3 -> s22; h = kvh*3 + g -> s22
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

    ; WG-wide q_pos range: s26 = q_pos_min_wg = pos0 + q0_wg; s27 = q_pos_max_wg = s26 + wg_n_q - 1
    R4_S_ADD_CO_U32      26, 17, 2
    R4_S_ADD_CO_U32      27, 26, 44
    R4_S_SUB_CO_U32      27, 27, R_IMM(1)

    ; Per-wave q0_w = q0_wg + q_sub * 16 -> s2; sub_n_q = clamp(B - q0_w, 0, 16) -> s23
    R4_S_LSHL_B32        19, 45, R_IMM(4)
    R4_S_ADD_CO_U32      2, 2, 19                   ; s2 = q0_w
    R4_S_MOV_B32         23, R_IMM(0)
    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC0    .subnq_ok
    R4_S_SUB_CO_U32      23, 16, 2
    R4_S_CMP_LT_U32      23, R_IMM(16)
    R4_S_CBRANCH_SCC1    .subnq_ok
    R4_S_MOV_B32         23, R_IMM(16)
.subnq_ok:
    ; Per-wave q_pos_min_w = pos0 + q0_w -> s49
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

    ; Offset k_cache and v_cache by kvh * 256
    R4_S_LSHL_B32        19, 20, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 19
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Per-lane constants: lane (v112), col = lane & 15 (v1), half = lane >> 4 (v113)
    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_AND_B32_E32     1, R_IMM(15), 112          ; v1 = col (0..15)
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 112         ; v113 = half (0 or 1)

    ; v4 = (lane ^ 16) * 4 (bpermute partner)
    R4_V_XOR_B32_E32     4, R_IMM(16), 112
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4

    ; s_q_valid (s28) = (sub_n_q > col)
    R4_V_CMP_GT_U32_E32  23, 1
    R4_S_MOV_B32         28, S_VCC_LO

    ; Load sink[q0_w + col, h] * log2(e) -> v5 (m_run, base-2); l_run (v6) = 1.0f
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_S_MOV_B32_LIT     19, 96
    R4_V_MUL_LO_U32      114, R_VSRC(1), 19
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B32   5, 114, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_V_MOV_B32_E32     6, R_F1

    ; Load Q[q0_w + col, h, 0..127], pre-scale by 1/sqrt(128) = 0x3DB504F3, pack RNE FP16 -> v[80:111]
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
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112         ; half (0 or 1)
    R4_V_AND_B32_E32     113, R_IMM(7), 1           ; col & 7
    R4_V_LSHLREV_B32_E32 114, R_IMM(8), 1           ; col * 256

    R4_V_XOR_B32_E32     2, R_VSRC(112), 113
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(114), 2          ; v2 = K rd db=0

    R4_V_OR_B32_E32      7, R_IMM(2), 112
    R4_V_XOR_B32_E32     7, R_VSRC(7), 113
    R4_V_LSHLREV_B32_E32 7, R_IMM(4), 7
    R4_V_ADD_NC_U32_E32  7, R_VSRC(114), 7          ; v7 = K rd db=1

    ; v3 = 4096 + col * 48 + half * 16 (zero-conflict V_T ds_load_b128 read base)
    R4_S_MOV_B32_LIT     19, 48
    R4_V_MUL_LO_U32      3, R_VSRC(1), 19
    R4_V_LSHLREV_B32_E32 113, R_IMM(4), 112         ; half * 16
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113
    R4_V_MOV_B32_LIT     113, 4096
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113

    ; Reuse v1 as cooperative global KV load offset for Waves 0..3: (see k_attn_wmma_pf.s)
    ;   p = tid >> 4 (0..7), pos0 = 2*p, col_t = tid & 15 -> v1 = (2*p)*2048 + col_t*16
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 0
    R4_V_AND_B32_E32     114, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(12), 113          ; (2*p) * 2048 = p * 4096
    R4_V_LSHLREV_B32_E32 114, R_IMM(4), 114         ; col_t * 16
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 114          ; v1 = g_off (pos1 is +2048)

    ; Zero O[0..63] = v[8..71]
%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; Loop constants: s42/s43 = v_perm_b32 masks, s46=1024, s47=2047, s48=-64, s50=log2(e), s29=-2^99
    R4_S_MOV_B32_LIT     42, 0x05040100
    R4_S_MOV_B32_LIT     43, 0x07060302
    R4_S_MOV_B32_LIT     46, 1024
    R4_S_MOV_B32_LIT     47, 2047
    R4_S_MOV_B32_LIT     48, 0xFFFFFFC0             ; -64
    R4_S_MOV_B32_LIT     50, 0x3FB8AA3B             ; log2(e)
    R4_S_MOV_B32_LIT     29, 0xF1000000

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
    ;   Active when is_swa == 0 && q_pos_min_wg >= 1039.
    ;   far_end (s25) = ((q_pos_min_wg - 1023) & ~15).
    ;   Every tile k_base = 0, 16, ..., far_end - 16 has dist >= 1024 and k < q.
    ; =========================================================================
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC0    .near_enter
    R4_S_MOV_B32_LIT     19, 1039
    R4_S_CMP_GE_U32      26, 19                     ; q_pos_min_wg >= 1039?
    R4_S_CBRANCH_SCC0    .near_enter

    R4_S_MOV_B32_LIT     19, 1023
    R4_S_SUB_CO_U32      25, 26, 19
    R4_S_LSHR_B32        25, 25, R_IMM(4)
    R4_S_LSHL_B32        25, 25, R_IMM(4)           ; s25 = far_end (>= 16)

    ; Running k_ptr (s[32:33]) and v_ptr (s[34:35]) start at k_cache, v_cache; step by 32768 B/tile
    R4_S_MOV_B32         32, 12
    R4_S_MOV_B32         33, 13
    R4_S_MOV_B32         34, 14
    R4_S_MOV_B32         35, 15
    R4_S_MOV_B32_LIT     30, 32768                  ; 16 * 2048 B

    ; Prologue: load K[0], store to LDS_K, issue V[0] -> v112..v119, barrier
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .far_pro_bar
    R4_GLOBAL_LOAD_B128  112, 1, 32, 0
    R4_GLOBAL_LOAD_B128  116, 1, 32, 2048
    R4_S_WAIT_LOADCNT    0
    STORE_K_LDS_COOP
    R4_GLOBAL_LOAD_B128  112, 1, 34, 0              ; prefetch V[0]
    R4_GLOBAL_LOAD_B128  116, 1, 34, 2048
    R4_S_WAIT_DSCNT      0
.far_pro_bar:
    R4_S_BARRIER
    R4_S_ADD_CO_U32      32, 32, 30
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 30
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)

    ; s24 tracks k_base of current tile (0 .. far_end - 16)
.far_loop:
    ; 1. S = K[t] @ Q^T (8 ping-pong WMMAs overlapped with V[t] global load)
    WMMA_QK_PIPELINED

    ; 2. Wait V[t], transpose & store V_T[t] -> LDS_V_T, issue K[t+1]
    R4_S_ADD_CO_U32      24, 24, R_IMM(16)          ; next k_base
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .far_sm
    R4_S_WAIT_LOADCNT    0
    STORE_VT_LDS_COOP
    R4_S_CMP_LT_U32      24, 25                     ; more far tiles?
    R4_S_CBRANCH_SCC0    .far_sm
    R4_GLOBAL_LOAD_B128  112, 1, 32, 0              ; prefetch K[t+1] overlapped with softmax + PV
    R4_GLOBAL_LOAD_B128  116, 1, 32, 2048
    R4_S_ADD_CO_U32      32, 32, 30
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)

.far_sm:
    ; 3. Base-2 skip-rescale online softmax (uses v120..v124 only, v112..v119 untouched)
    ONLINE_SOFTMAX_BASE2_SKIP

    ; 4. Barrier for LDS_V_T writes & LDS_K reads, then O += V_T[t] @ P^T (8 ping-pong WMMAs)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    WMMA_PV_PIPELINED

    ; 5. If more far tiles: store K[t+1] -> LDS_K, issue V[t+1], barrier, loop
    R4_S_CMP_LT_U32      24, 25
    R4_S_CBRANCH_SCC0    .near_enter

    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .far_bar2
    R4_S_WAIT_LOADCNT    0
    STORE_K_LDS_COOP
    R4_GLOBAL_LOAD_B128  112, 1, 34, 0              ; prefetch V[t+1] overlapped with next QK
    R4_GLOBAL_LOAD_B128  116, 1, 34, 2048
    R4_S_ADD_CO_U32      34, 34, 30
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_WAIT_DSCNT      0
.far_bar2:
    R4_S_BARRIER
    R4_S_BRANCH          .far_loop

    ; =========================================================================
    ; PHASE 2: 2-Barrier Software-Pipelined Near-Range & Boundary KV Loop (see k_attn_wmma_pf_i8.s)
    ;   Handles SWA-1024, Full near-range (dist < 1024), causal mask, partial tail.
    ;   Overlaps V[t] with QK WMMA and K[t+1] with PV WMMA; reads R from LDS_R.
    ; =========================================================================
.near_enter:
    R4_S_CMP_GE_U32      27, 24                     ; any near tiles left?
    R4_S_CBRANCH_SCC0    .epilogue

    ; Near prologue: load K[k_base] -> LDS_K, prefetch V[k_base] -> v112..v119, barrier
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .near_pro_bar
    R4_S_MOV_B32         19, 24
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .np_slot_ok
    R4_S_AND_B32         19, 19, 47
.np_slot_ok:
    R4_S_LSHL_B32        32, 19, R_IMM(11)
    R4_S_LSHR_B32        33, 19, R_IMM(21)
    R4_S_ADD_CO_U32      34, 14, 32
    R4_S_ADD_CO_CI_U32   35, 15, 33
    R4_S_ADD_CO_U32      32, 12, 32
    R4_S_ADD_CO_CI_U32   33, 13, 33
    NEAR_ISSUE_KV_COOP   32
    R4_S_WAIT_LOADCNT    0
    STORE_K_LDS_COOP
    NEAR_ISSUE_KV_COOP   34
    R4_S_WAIT_DSCNT      0
.near_pro_bar:
    R4_S_BARRIER

.near_loop:
    ; 1. S = K[t] @ Q^T (8 ping-pong WMMAs overlapped with V[t] global loads)
    WMMA_QK_PIPELINED

    ; 2. Store V_T[t] -> LDS_V_T (Waves 0..3 only; v112..v119 freed afterwards)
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
    R4_S_CMP_EQ_U32      28, R_IMM(0)               ; wave has 0 valid queries?
    R4_S_CBRANCH_SCC1    .nrel_done

    ; Compute v126 = col * 34304, v127 = d0 = (q_pos_min_w + col) - (k_base + half*8)
    R4_V_AND_B32_E32     120, R_IMM(15), 0          ; col
    R4_S_MOV_B32_LIT     19, 34304
    R4_V_MUL_LO_U32      126, R_VSRC(120), 19
    R4_V_ADD_NC_U32_E32  127, 49, 120               ; q_pos = q_pos_min_w + col
    R4_V_AND_B32_E32     121, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 121, R_IMM(1), 121         ; half * 8
    R4_V_ADD_NC_U32_E32  121, 24, 121               ; k_base + half * 8
    R4_V_SUB_NC_U32_E32  127, R_VSRC(127), 121      ; v127 = d0

    ; Fast interior rel_bias check
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      49, 19
    R4_S_CBRANCH_SCC0    .nrel_guard
    R4_S_ADD_CO_U32      19, 49, 23
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)
    R4_S_SUB_CO_U32      19, 19, 24
    R4_S_CMP_LT_U32      19, 46                     ; < 1024?
    R4_S_CBRANCH_SCC0    .nrel_guard

    ; Interior rel_bias fast path (single saveexec; see REL_BIAS_FAST_CHUNK4)
    R4_V_LSHLREV_B32_E32 127, R_IMM(6), 127         ; d0 * 64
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

    ; 4. Causal / SWA-1024 masking (per-wave fast skip for interior tiles)
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      49, 19                     ; q_pos_min_w >= k_base + 15?
    R4_S_CBRANCH_SCC0    .ndo_mask
    R4_S_CMP_EQ_U32      18, R_IMM(0)               ; full attention?
    R4_S_CBRANCH_SCC1    .ndo_sm
    R4_S_ADD_CO_U32      19, 49, 23
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)
    R4_S_SUB_CO_U32      19, 19, 24
    R4_S_CMP_LT_U32      19, 46
    R4_S_CBRANCH_SCC1    .ndo_sm

.ndo_mask:
    R4_V_AND_B32_E32     119, R_IMM(15), 0          ; col
    R4_V_ADD_NC_U32_E32  119, 49, 119               ; q_pos = q_pos_min_w + col
    R4_V_AND_B32_E32     118, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 118, R_IMM(1), 118         ; half * 8
    R4_V_ADD_NC_U32_E32  118, 24, 118               ; k_pos = k_base + half * 8
    R4_V_MOV_B32_E32     117, 29                    ; -2^99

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
    ; 5. Skip-rescale online softmax + prefetch K[t+1] (Waves 0..3) + barrier + O += V_T @ P^T (see k_attn_wmma_pf.s)
    ONLINE_SOFTMAX_BASE2_SKIP

    R4_S_ADD_CO_U32      24, 24, R_IMM(16)          ; next k_base
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .near_bar1
    R4_S_CMP_GE_U32      27, 24                     ; more near tiles?
    R4_S_CBRANCH_SCC0    .near_bar1
    R4_S_MOV_B32         19, 24
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .nn_slot_ok
    R4_S_AND_B32         19, 19, 47
.nn_slot_ok:
    R4_S_LSHL_B32        32, 19, R_IMM(11)
    R4_S_LSHR_B32        33, 19, R_IMM(21)
    R4_S_ADD_CO_U32      34, 14, 32
    R4_S_ADD_CO_CI_U32   35, 15, 33
    R4_S_ADD_CO_U32      32, 12, 32
    R4_S_ADD_CO_CI_U32   33, 13, 33
    NEAR_ISSUE_KV_COOP   32                         ; prefetch K[t+1] overlapped with PV
.near_bar1:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    WMMA_PV_PIPELINED

    ; 6. If more near tiles: store K[t+1] -> LDS_K, prefetch V[t+1], barrier, loop
    R4_S_CMP_GE_U32      27, 24
    R4_S_CBRANCH_SCC0    .epilogue

    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .near_bar2
    R4_S_WAIT_LOADCNT    0
    STORE_K_LDS_COOP
    NEAR_ISSUE_KV_COOP   34                         ; prefetch V[t+1] overlapped with next QK
    R4_S_WAIT_DSCNT      0
.near_bar2:
    R4_S_BARRIER
    R4_S_BRANCH          .near_loop

    ; =========================================================================
    ; Epilogue: normalize O / l, apply sigmoid(Gate), quantize to Q8_1 (see k_attn_wmma_pf.s)
    ; Each of the 6 waves uses its private 2,048 B LDS slice (wave_id * 2048, 12,288 B total).
    ; =========================================================================
.epilogue:
    R4_S_BARRIER
    R4_S_CMP_EQ_U32      23, R_IMM(0)               ; sub_n_q == 0 (tail q_sub=1)?
    R4_S_CBRANCH_SCC1    .exit

    R4_V_RCP_F32_E32     116, R_VSRC(6)
    R4_V_MOV_B32_E32     117, R_VSRC(116)
%assign _r 8
%rep 32
    R4_V_DUAL_MUL_F32    _r, R_VSRC(116), _r, (_r + 1), R_VSRC(117), (_r + 1)
%assign _r (_r + 2)
%endrep

    R4_S_LSHL_B32        28, 21, R_IMM(11)          ; s28 = wave_id * 2048
    R4_V_AND_B32_E32     112, R_IMM(31), 0          ; lane
    R4_V_AND_B32_E32     1, R_IMM(15), 112          ; restore v1 = col
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 112           ; v2 = lane * 4
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 112         ; half

    ; v118 = wave_id*2048 + col*128 + half*32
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

    R4_V_ADD_NC_U32_E32  7, 28, 2                   ; wave_id*2048 + lane*4
    R4_S_MOV_B32         32, 38                     ; Gate_ptr copy
    R4_S_MOV_B32         33, 39
    R4_S_MOV_B32         34, 4                      ; out_q8 copy
    R4_S_MOV_B32         35, 5
    R4_S_MOV_B32         26, R_IMM(0)               ; q_local = 0..sub_n_q-1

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
