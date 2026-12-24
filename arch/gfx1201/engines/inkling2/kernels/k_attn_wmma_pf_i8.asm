; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_attn_wmma_pf_i8.asm
; Cooperative INT8-WMMA Flash-GQA prefill attention for Inkling-2-Mini.
;
; Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
;   - Replaces all 16x v_wmma_f32_16x16x16_f16 per 16-pos KV tile with
;     16x v_wmma_i32_16x16x16_iu8 (2x peak WMMA TOPS on RDNA4):
;       * Q[16, 128] quantized once per query -> 16 VGPRs (v80..v95) + q_scale (v96)
;       * K[16, 128] quantized cooperatively per pos (8-lane DPP maxabs, 0 barriers)
;         -> 2,048 B XOR-swizzled LDS + 64 B k_scale
;       * S_i32 = K_i8 @ Q_i8^T (8x v_wmma_i32_16x16x16_iu8 neg_lo:[1,1,0])
;       * Exact F32 rel_bias[1024, 16], sinks, SWA-1024 / Full causal mask, skip-rescale softmax
;       * P_u8 = clamp(rndne(P * 255), 0, 255) -> 2 VGPRs (v72..v73), 0 bpermutes
;       * V[16, 128] loaded per-dim (128 threads, coalesced 64B lines), quantized per dim
;         -> 3,072 B zero-conflict LDS_VT (stride 24 B) + 512 B v_scale/255
;       * O += float(V_T_i8 @ P_u8) * (v_scale[d] / 255) (8x iu8 neg_lo:[1,0,0])
;   - 2-barrier software-pipelined KV loop: V[t] overlapped with QK, K[t+1] with PV.
;   - Exact 64B kernarg ABI, launch grid, and inline Q8_1 epilogue of k_attn_wmma_pf.
;
; Launch: block_x=192, grid_x=ceil(B/32)*8*192, lds_bytes=12288, vgprs=128
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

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

%macro R4_V_DUAL_SUB_F32 6
    dd (0xC94A0000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

; LDS map during loop (7,680 B total; epilogue reuses 0..12287):
;   0     .. 2,047 : K_i8[16, 128] (16B XOR swizzle: pos*128 + ((pos&7)^db)*16)
;   2,048 .. 2,111 : k_scale[16] (F32)
;   4,096 .. 7,167 : V_T_i8[128, 16] (stride 24 B -> 0 bank conflicts on ds_load_b64)
;   7,168 .. 7,679 : v_scale[128] (F32, pre-scaled by 1/(127*255))
%define LDS_K_I8        0
%define LDS_K_SCALE     2048
%define LDS_VT_I8       4096
%define LDS_V_SCALE     7168

; Quantize 4 floats (f0..f3) using v_inv -> packed i8x4 in dst. Clobbers vt0, vt1.
; Uses s25 = 0xFF, s41 = +127.0f, s42 = -127.0f.
%macro QUANT4_I8_PACK 8                 ; dst, f0, f1, f2, f3, v_inv, vt0, vt1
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

; Quantize 4 P floats in [0, 1] -> packed u8x4 in dst. Uses s51 = 255.0f, s25 = 0xFF.
%macro QUANT4_U8_PACK 7                 ; dst, f0, f1, f2, f3, vt0, vt1
    R4_V_MUL_F32_E32     %6, 51, %2
    R4_V_RNDNE_F32_E32   %6, R_VSRC(%6)
    R4_V_CVT_U32_F32_E32 %1, R_VSRC(%6)
    R4_V_AND_B32_E32     %1, 25, %1

    R4_V_MUL_F32_E32     %6, 51, %3
    R4_V_RNDNE_F32_E32   %6, R_VSRC(%6)
    R4_V_CVT_U32_F32_E32 %7, R_VSRC(%6)
    R4_V_AND_B32_E32     %7, 25, %7
    R4_V_LSHLREV_B32_E32 %7, R_IMM(8), %7
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %7

    R4_V_MUL_F32_E32     %6, 51, %4
    R4_V_RNDNE_F32_E32   %6, R_VSRC(%6)
    R4_V_CVT_U32_F32_E32 %7, R_VSRC(%6)
    R4_V_AND_B32_E32     %7, 25, %7
    R4_V_LSHLREV_B32_E32 %7, R_IMM(16), %7
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %7

    R4_V_MUL_F32_E32     %6, 51, %5
    R4_V_RNDNE_F32_E32   %6, R_VSRC(%6)
    R4_V_CVT_U32_F32_E32 %7, R_VSRC(%6)
    R4_V_AND_B32_E32     %7, 25, %7
    R4_V_LSHLREV_B32_E32 %7, R_IMM(24), %7
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %7
%endmacro

; Interior staggered VOPD rel_bias chunk c (0..3). Preserves v96..v97.
; Caller masked EXEC by s28. Uses v112..v127 (v126 = col*34304, v127 = d0*64, s48 = -64).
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

; Issue K[s24] -> v120..v127 (Waves 0..3). Expects s[32:33]=k_tile_ptr. Clobbers v114, s19, s31.
%macro ISSUE_K_COOP 0
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      27, 19
    R4_S_CBRANCH_SCC0    %%k_part
    R4_GLOBAL_LOAD_B128  120, 1, 32, 0
    R4_GLOBAL_LOAD_B128  124, 1, 32, 16
    R4_S_BRANCH          %%k_done
%%k_part:
%assign _z 120
%rep 8
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep
    R4_V_LSHRREV_B32_E32 114, R_IMM(3), 0           ; pos (0..15)
    R4_V_ADD_NC_U32_E32  114, 24, 114
    R4_V_CMP_GE_U32_E32  27, 114
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_GLOBAL_LOAD_B128  120, 1, 32, 0
    R4_GLOBAL_LOAD_B128  124, 1, 32, 16
    R4_S_MOV_B32         S_EXEC_LO, 31
%%k_done:
%endmacro

; Compute tile pointers s[32:33]=K[s24], s[34:35]=V[s24] (handles SWA ring-2048). Clobbers s19.
%macro COMPUTE_KV_PTRS 0
    R4_S_MOV_B32         19, 24
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%slot_ok
    R4_S_AND_B32         19, 19, 47
%%slot_ok:
    R4_S_LSHL_B32        32, 19, R_IMM(11)
    R4_S_LSHR_B32        33, 19, R_IMM(21)
    R4_S_ADD_CO_U32      34, 14, 32
    R4_S_ADD_CO_CI_U32   35, 15, 33
    R4_S_ADD_CO_U32      32, 12, 32
    R4_S_ADD_CO_CI_U32   33, 13, 33
%endmacro

RDNA4_KERNEL_DESC 256, 64, 12288, 128, 0, 0x80
times (256 - 64) db 0

    ; Load kernargs (64B)
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = q_tile32 * 8 + kvh
    R4_S_LOAD_B256       4, 0, 0                    ; s4:5=out_q8, s6:7=qrgkv, s8:9=rel_bias, s10:11=sinks
    R4_S_LOAD_B256       12, 0, 32                  ; s12:13=kc, s14:15=vc, s16=B, s17=pos0, s18=is_swa
    R4_S_WAIT_KMCNT      0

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
    R4_S_ADD_CO_U32      22, 19, 22                 ; s22 = h (0..23)

    ; WG-wide q_pos range: s26 = pos0 + q0_wg; s27 = s26 + wg_n_q - 1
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

    ; Offset k_cache and v_cache by kvh * 256
    R4_S_LSHL_B32        19, 20, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 19
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Loop & quantization scalar constants
    R4_S_MOV_B32_LIT     25, 0xFF
    R4_S_MOV_B32_LIT     29, 0xF1000000             ; -2^99
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     41, 0x42FE0000             ; +127.0f
    R4_S_MOV_B32_LIT     42, 0xC2FE0000             ; -127.0f
    R4_S_MOV_B32_LIT     43, 0x3C010204             ; 1/127.0f
    R4_S_MOV_B32_LIT     46, 1024
    R4_S_MOV_B32_LIT     47, 2047
    R4_S_MOV_B32_LIT     48, 0xFFFFFFC0             ; -64
    R4_S_MOV_B32_LIT     50, 0x3FB8AA3B             ; log2(e)
    R4_S_MOV_B32_LIT     51, 0x437F0000             ; 255.0f
    R4_S_MOV_B32_LIT     52, 0x38018388             ; 1/(127*255)

    ; Per-lane constants: v1 = col (0..15), v113 = half (0..1), v4 = (lane ^ 16) * 4
    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_AND_B32_E32     1, R_IMM(15), 112
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 112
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

    ; =========================================================================
    ; Load Q[q0_w + col, h, 0..127] -> per-query maxabs -> Q_i8 in v80..v95, q_scale in v96
    ; =========================================================================
    R4_S_LSHL_B32        19, 22, R_IMM(9)
    R4_S_ADD_CO_U32      32, 6, 19
    R4_S_ADD_CO_CI_U32   33, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     19, 34304
    R4_V_MUL_LO_U32      72, R_VSRC(1), 19
    R4_V_LSHLREV_B32_E32 73, R_IMM(5), 113          ; half * 32
    R4_V_ADD_NC_U32_E32  72, R_VSRC(72), 73

    ; Pass 1: find maxabs over all 64 floats owned by this lane (8 iters x 8 floats)
    R4_V_MOV_B32_E32     96, R_IMM(0)
    R4_V_MOV_B32_E32     74, R_VSRC(72)
    R4_S_MOV_B32         30, R_IMM(0)
.q_p1_lp:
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
    R4_V_AND_B32_E32     _qi, 40, _qi
    R4_V_MAX_NUM_F32_E32 96, R_VSRC(96), _qi
%assign _qi (_qi + 1)
%endrep
    R4_V_ADD_NC_U32_E32  74, R_IMM(64), 74
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, R_IMM(8)
    R4_S_CBRANCH_SCC1    .q_p1_lp

    R4_DS_BPERMUTE_B32   112, 4, 96
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 96, R_VSRC(96), 112        ; v96 = maxabs(Q[col, 0..127])

    ; inv_q = (maxabs > 0) ? 127.0 / maxabs : 0 -> v75; q_scale = maxabs / (127 * sqrt(128)) -> v96
    R4_V_RCP_F32_E32     75, R_VSRC(96)
    R4_V_MUL_F32_E32     75, 41, 75
    R4_V_CMP_LT_F32_E32  R_IMM(0), 96
    R4_V_CNDMASK_B32_E32 75, R_IMM(0), 75
    R4_V_MUL_F32_LIT     96, 0x3A3671D7, 96

    ; Pass 2: reload from L1$ and quantize Q -> v80..v95 (16 VGPRs, 2 per db)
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
    ;   v2 = K_i8 rd db=0: col*128 + ((col & 7) ^ 0)*16 + half*8
    ;   v7 = K_i8 rd db=1: col*128 + ((col & 7) ^ 1)*16 + half*8
    ;   v3 = V_T_i8 rd db=0: 4096 + col*24 + half*8
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112         ; half (0 or 1)
    R4_V_LSHLREV_B32_E32 115, R_IMM(3), 112         ; half * 8
    R4_V_AND_B32_E32     113, R_IMM(7), 1           ; col & 7
    R4_V_LSHLREV_B32_E32 114, R_IMM(7), 1           ; col * 128

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 113
    R4_V_ADD_NC_U32_E32  2, R_VSRC(114), 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 115

    R4_V_XOR_B32_E32     7, R_IMM(1), 113
    R4_V_LSHLREV_B32_E32 7, R_IMM(4), 7
    R4_V_ADD_NC_U32_E32  7, R_VSRC(114), 7
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 115

    R4_S_MOV_B32_LIT     19, 24
    R4_V_MUL_LO_U32      3, R_VSRC(1), 19
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 115
    R4_V_MOV_B32_LIT     114, LDS_VT_I8
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 114

    ; Cooperative loader global offsets (Waves 0..3):
    ;   v1  = g_off_k = (tid >> 3) * 2048 + (tid & 7) * 32
    ;   v97 = g_off_v = tid * 2
    R4_V_LSHRREV_B32_E32 113, R_IMM(3), 0
    R4_V_AND_B32_E32     114, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(11), 113
    R4_V_LSHLREV_B32_E32 114, R_IMM(5), 114
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 114
    R4_V_LSHLREV_B32_E32 97, R_IMM(1), 0

    ; Zero O[0..63] = v[8..71]
%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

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

    R4_S_CMP_GE_U32      27, 24
    R4_S_CBRANCH_SCC0    .epilogue

    ; Prologue: compute tile pointers and issue K[k_base] -> v120..v127 (Waves 0..3)
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .kv_loop
    COMPUTE_KV_PTRS
    ISSUE_K_COOP

    ; =========================================================================
    ; Main 2-Barrier Software-Pipelined INT8-WMMA KV Loop
    ; =========================================================================
.kv_loop:
    ; 1. Stage K[t] -> K_i8 + k_scale (see header) and issue V[t] -> v98..v113
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .bar_after_k
    R4_S_WAIT_LOADCNT    0

    R4_V_MOV_B32_E32     114, R_IMM(0)
%assign _ki 0
%rep 8
    R4_V_CVT_F32_F16_E32 (98 + _ki*2), R_VSRC(120 + _ki)
    R4_V_LSHRREV_B32_E32 115, R_IMM(16), (120 + _ki)
    R4_V_CVT_F32_F16_E32 (99 + _ki*2), R_VSRC(115)
    R4_V_AND_B32_E32     116, 40, (98 + _ki*2)
    R4_V_AND_B32_E32     117, 40, (99 + _ki*2)
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 116
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 117
%assign _ki (_ki + 1)
%endrep

    ; 8-lane DPP maxabs across db=0..7 (exact 128-dim per-pos maxabs, 0 barriers)
    R4_V_MAX_NUM_F32_DPP 114, 114, 114, 0x00B1
    R4_V_MAX_NUM_F32_DPP 114, 114, 114, 0x004E
    R4_V_MAX_NUM_F32_DPP 114, 114, 114, 0x0164

    ; k_scale = maxabs / 127 -> LDS_K_SCALE + pos*4 (lane db==0)
    R4_V_MUL_F32_E32     115, 43, 114
    R4_V_AND_B32_E32     116, R_IMM(7), 0           ; db
    R4_V_LSHRREV_B32_E32 117, R_IMM(3), 0           ; pos
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 116
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_V_LSHLREV_B32_E32 118, R_IMM(2), 117
    R4_DS_STORE_B32      118, 115, LDS_K_SCALE
    R4_S_MOV_B32         S_EXEC_LO, 31

    ; inv_k = (maxabs > 0) ? 127.0 / maxabs : 0 -> v115
    R4_V_RCP_F32_E32     115, R_VSRC(114)
    R4_V_MUL_F32_E32     115, 41, 115
    R4_V_CMP_LT_F32_E32  R_IMM(0), 114
    R4_V_CNDMASK_B32_E32 115, R_IMM(0), 115

    QUANT4_I8_PACK       120, 98,  99,  100, 101, 115, 118, 119
    QUANT4_I8_PACK       121, 102, 103, 104, 105, 115, 118, 119
    QUANT4_I8_PACK       122, 106, 107, 108, 109, 115, 118, 119
    QUANT4_I8_PACK       123, 110, 111, 112, 113, 115, 118, 119

    R4_V_AND_B32_E32     118, R_IMM(7), 117
    R4_V_XOR_B32_E32     118, R_VSRC(118), 116
    R4_V_LSHLREV_B32_E32 118, R_IMM(4), 118
    R4_V_LSHLREV_B32_E32 119, R_IMM(7), 117
    R4_V_ADD_NC_U32_E32  118, R_VSRC(119), 118
    R4_DS_STORE_B128     118, 120, LDS_K_I8

    ; Issue V[t] -> v98..v113 (16x coalesced global_load_u16 across 128 dims)
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      27, 19
    R4_S_CBRANCH_SCC0    .v_part
%assign _vp 0
%rep 16
    R4_GLOBAL_LOAD_U16   (98 + _vp), 97, 34, (_vp * 2048)
%assign _vp (_vp + 1)
%endrep
    R4_S_BRANCH          .v_issued
.v_part:
%assign _vp 0
%rep 16
    R4_V_MOV_B32_E32     (98 + _vp), R_IMM(0)
    R4_S_ADD_CO_U32      19, 24, R_IMM(_vp)
    R4_S_CMP_GE_U32      27, 19
    R4_S_CBRANCH_SCC0    .v_part_skip_%[_vp]
    R4_GLOBAL_LOAD_U16   (98 + _vp), 97, 34, (_vp * 2048)
.v_part_skip_%[_vp]:
%assign _vp (_vp + 1)
%endrep
.v_issued:
    R4_S_WAIT_DSCNT      0
.bar_after_k:
    R4_S_BARRIER

    ; 2. S_i32 = K_i8 @ Q_i8^T (8x ping-pong v_wmma_i32_16x16x16_iu8 neg_lo:[1,1,0])
    ;    Preserves v98..v113 (in-flight V[t]). Uses v114..v117 for K_A.
    R4_DS_LOAD_B64       114, 2, 0                  ; db=0
    R4_DS_LOAD_B64       116, 7, 0                  ; db=1
    R4_V_XOR_B32_E32     2, R_IMM(32), 2            ; v2 -> db=2
    R4_V_XOR_B32_E32     7, R_IMM(32), 7            ; v7 -> db=3

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(114), R_VSRC(80), R_IMM(0)
    R4_DS_LOAD_B64       114, 2, 0                  ; db=2

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(116), R_VSRC(82), R_VSRC(72)
    R4_DS_LOAD_B64       116, 7, 0                  ; db=3

    R4_V_XOR_B32_E32     2, R_IMM(32), 2            ; restore db=0
    R4_V_XOR_B32_E32     7, R_IMM(32), 7            ; restore db=1
    R4_V_XOR_B32_E32     2, R_IMM(64), 2            ; v2 -> db=4
    R4_V_XOR_B32_E32     7, R_IMM(64), 7            ; v7 -> db=5

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(114), R_VSRC(84), R_VSRC(72)
    R4_DS_LOAD_B64       114, 2, 0                  ; db=4

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(116), R_VSRC(86), R_VSRC(72)
    R4_DS_LOAD_B64       116, 7, 0                  ; db=5

    R4_V_XOR_B32_E32     2, R_IMM(32), 2            ; v2 -> db=6
    R4_V_XOR_B32_E32     7, R_IMM(32), 7            ; v7 -> db=7

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(114), R_VSRC(88), R_VSRC(72)
    R4_DS_LOAD_B64       114, 2, 0                  ; db=6

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(116), R_VSRC(90), R_VSRC(72)
    R4_DS_LOAD_B64       116, 7, 0                  ; db=7

    R4_V_XOR_B32_E32     2, R_IMM(32), 2            ; v2 -> db=4
    R4_V_XOR_B32_E32     7, R_IMM(32), 7            ; v7 -> db=5
    R4_V_XOR_B32_E32     2, R_IMM(64), 2            ; restore v2 -> db=0
    R4_V_XOR_B32_E32     7, R_IMM(64), 7            ; restore v7 -> db=1

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(114), R_VSRC(92), R_VSRC(72)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(116), R_VSRC(94), R_VSRC(72)

    ; Dequantize S_f32[r] = float(S_i32[r]) * q_scale * k_scale[half*8 + r]
    ; Preserves v98..v113 (V[t]). Uses v118..v127.
    R4_V_AND_B32_E32     118, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 118, R_IMM(1), 118         ; half * 32
    R4_DS_LOAD_B128      120, 118, (LDS_K_SCALE + 0)
    R4_DS_LOAD_B128      124, 118, (LDS_K_SCALE + 16)
%assign _sr 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _sr), R_VSRC(72 + _sr)
%assign _sr (_sr + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     119, R_VSRC(96)            ; q_scale (odd bank)
    R4_V_MOV_B32_E32     118, R_VSRC(96)            ; q_scale (even bank)
%assign _sr 0
%rep 4
    R4_V_DUAL_MUL_F32    (120 + _sr*2), R_VSRC(118), (120 + _sr*2), (121 + _sr*2), R_VSRC(119), (121 + _sr*2)
%assign _sr (_sr + 1)
%endrep
%assign _sr 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + _sr*2), R_VSRC(120 + _sr*2), (72 + _sr*2), (73 + _sr*2), R_VSRC(121 + _sr*2), (73 + _sr*2)
%assign _sr (_sr + 1)
%endrep

    ; 3. Stage V[t] in v98..v113 -> V_T_ (see header)i8 + v_scale/255
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .rel_chk
    R4_S_WAIT_LOADCNT    0

    R4_V_MOV_B32_E32     114, R_IMM(0)
%assign _vp 0
%rep 16
    R4_V_CVT_F32_F16_E32 (98 + _vp), R_VSRC(98 + _vp)
    R4_V_AND_B32_E32     115, 40, (98 + _vp)
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
%assign _vp (_vp + 1)
%endrep

    ; v_scale_div255[d] = maxabs / (127 * 255) -> LDS_V_SCALE + d*4
    R4_V_MUL_F32_E32     115, 52, 114
    R4_V_LSHLREV_B32_E32 116, R_IMM(2), 0           ; d * 4
    R4_DS_STORE_B32      116, 115, LDS_V_SCALE

    ; inv_v = (maxabs > 0) ? 127.0 / maxabs : 0 -> v115
    R4_V_RCP_F32_E32     115, R_VSRC(114)
    R4_V_MUL_F32_E32     115, 41, 115
    R4_V_CMP_LT_F32_E32  R_IMM(0), 114
    R4_V_CNDMASK_B32_E32 115, R_IMM(0), 115

    QUANT4_I8_PACK       120, 98,  99,  100, 101, 115, 118, 119
    QUANT4_I8_PACK       121, 102, 103, 104, 105, 115, 118, 119
    QUANT4_I8_PACK       122, 106, 107, 108, 109, 115, 118, 119
    QUANT4_I8_PACK       123, 110, 111, 112, 113, 115, 118, 119

    R4_S_MOV_B32_LIT     19, 24
    R4_V_MUL_LO_U32      116, R_VSRC(0), 19         ; d * 24
    R4_DS_STORE_B128     116, 120, LDS_VT_I8

.rel_chk:
    ; 4. Relative bias (skipped in 2 scalar cycles when dist >= 1024)
    R4_S_MOV_B32_LIT     19, 1039
    R4_S_ADD_CO_U32      19, 24, 19
    R4_S_CMP_LT_U32      49, 19
    R4_S_CBRANCH_SCC0    .rel_done
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .rel_done

    R4_V_AND_B32_E32     120, R_IMM(15), 0
    R4_S_MOV_B32_LIT     19, 34304
    R4_V_MUL_LO_U32      126, R_VSRC(120), 19       ; col * 34304
    R4_V_ADD_NC_U32_E32  127, 49, 120               ; q_pos = q_pos_min_w + col
    R4_V_AND_B32_E32     121, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 121, R_IMM(1), 121         ; half * 8
    R4_V_ADD_NC_U32_E32  121, 24, 121
    R4_V_SUB_NC_U32_E32  127, R_VSRC(127), 121      ; d0 = q_pos - (k_base + half*8)

    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      49, 19
    R4_S_CBRANCH_SCC0    .rel_guard
    R4_S_ADD_CO_U32      19, 49, 23
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)
    R4_S_SUB_CO_U32      19, 19, 24
    R4_S_CMP_LT_U32      19, 46
    R4_S_CBRANCH_SCC0    .rel_guard

    ; Fast interior rel_bias
    R4_V_LSHLREV_B32_E32 127, R_IMM(6), 127
    R4_S_AND_SAVEEXEC_B32 31, 28
    REL_BIAS_FAST_CHUNK4 0
    REL_BIAS_FAST_CHUNK4 1
    REL_BIAS_FAST_CHUNK4 2
    REL_BIAS_FAST_CHUNK4 3
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_BRANCH          .rel_done

.rel_guard:
    ; Compact guarded rel_bias loop over c = 0..3 (omits ~1.8 KB code)
    R4_S_MOV_B32         30, R_IMM(0)               ; c_off = 0, 16, 32, 48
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

    ; 5. Masking (see k_attn_wmma_pf.asm)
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
    ; 6. Skip-rescale online softmax + pack P_u8 in [0, 255] -> v72..v73
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(72), 73
    R4_V_MAX_NUM_F32_E32 113, R_VSRC(74), 75
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(76), 77
    R4_V_MAX_NUM_F32_E32 115, R_VSRC(78), 79
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(112), 113
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(112), 114
    R4_DS_BPERMUTE_B32   113, 4, 112
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(112), 113      ; m_tile

    R4_V_CMP_GT_F32_E32  R_VSRC(112), 5
    R4_S_CBRANCH_VCCZ    .sm_no_resc

    R4_V_MAX_NUM_F32_E32 113, R_VSRC(5), 112
    R4_V_SUB_F32_E32     114, R_VSRC(5), 113
    R4_V_MUL_F32_E32     114, 50, 114
    R4_V_EXP_F32_E32     114, R_VSRC(114)           ; alpha (even)
    R4_V_MOV_B32_E32     5, R_VSRC(113)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 114
    R4_V_MOV_B32_E32     115, R_VSRC(114)           ; alpha (odd)
%assign _or 8
%rep 32
    R4_V_DUAL_MUL_F32    _or, R_VSRC(114), _or, (_or + 1), R_VSRC(115), (_or + 1)
%assign _or (_or + 2)
%endrep

.sm_no_resc:
    R4_V_MOV_B32_E32     116, R_VSRC(5)
    R4_V_DUAL_SUB_F32    72, R_VSRC(72), 116, 73, R_VSRC(73), 5
    R4_V_DUAL_SUB_F32    74, R_VSRC(74), 116, 75, R_VSRC(75), 5
    R4_V_DUAL_SUB_F32    76, R_VSRC(76), 116, 77, R_VSRC(77), 5
    R4_V_DUAL_SUB_F32    78, R_VSRC(78), 116, 79, R_VSRC(79), 5
    R4_V_MOV_B32_E32     116, 50
    R4_V_MOV_B32_E32     117, 50
    R4_V_DUAL_MUL_F32    72, R_VSRC(116), 72, 73, R_VSRC(117), 73
    R4_V_DUAL_MUL_F32    74, R_VSRC(116), 74, 75, R_VSRC(117), 75
    R4_V_DUAL_MUL_F32    76, R_VSRC(116), 76, 77, R_VSRC(117), 77
    R4_V_DUAL_MUL_F32    78, R_VSRC(116), 78, 79, R_VSRC(117), 79
%assign _er 72
%rep 8
    R4_V_EXP_F32_E32     _er, R_VSRC(_er)
%assign _er (_er + 1)
%endrep

    R4_V_ADD_F32_E32     112, R_VSRC(72), 73
    R4_V_ADD_F32_E32     113, R_VSRC(74), 75
    R4_V_ADD_F32_E32     114, R_VSRC(76), 77
    R4_V_ADD_F32_E32     115, R_VSRC(78), 79
    R4_V_ADD_F32_E32     112, R_VSRC(112), 113
    R4_V_ADD_F32_E32     114, R_VSRC(114), 115
    R4_V_ADD_F32_E32     112, R_VSRC(112), 114
    R4_DS_BPERMUTE_B32   113, 4, 112
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     112, R_VSRC(112), 113
    R4_V_ADD_F32_E32     6, R_VSRC(6), 112

    ; Quantize P[0..7] in [0, 1] -> packed u8x4 in v72, v73 (0 bpermutes)
    QUANT4_U8_PACK       72, 72, 73, 74, 75, 114, 115
    QUANT4_U8_PACK       73, 76, 77, 78, 79, 114, 115

    ; 7. Advance k_base; Waves 0..3 prefetch K[t+1] -> v120..v127 (overlapped with PV)
    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_LT_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .bar_before_pv
    R4_S_CMP_GE_U32      27, 24
    R4_S_CBRANCH_SCC0    .bar_before_pv
    COMPUTE_KV_PTRS
    ISSUE_K_COOP
.bar_before_pv:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 8. O += float(V_T_i8 @ P_u8) * v_scale_div255 (8x ping-pong iu8 neg_lo:[1,0,0])
    ;    Preserves v120..v127 (in-flight K[t+1]).
    ;    v98 = half*32 (v_scale base), v100..v107 = C_i32, v108..v111 = V_A ping-pong, v112..v119 = v_scale.
    R4_V_AND_B32_E32     98, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 98, R_IMM(1), 98           ; half * 32

    R4_DS_LOAD_B64       108, 3, (0 * 384)
    R4_DS_LOAD_B64       110, 3, (1 * 384)
%assign _db 0
%rep 8
    %assign _ob (8 + _db * 8)
    %assign _va (108 + (_db & 1) * 2)
    %assign _nx (108 + ((_db + 2) & 1) * 2)
    R4_DS_LOAD_B128      112, 98, (LDS_V_SCALE + _db * 64 + 0)
    R4_DS_LOAD_B128      116, 98, (LDS_V_SCALE + _db * 64 + 16)
%if _db < 6
    R4_S_WAIT_DSCNT      3                          ; wait for _va (2 loads ahead + 2 v_scale loads -> wait until _va done)
%else
    R4_S_WAIT_DSCNT      2
%endif
    R4_V_WMMA_I32_16X16X16_I8_U8 100, R_VSRC(_va), R_VSRC(72), R_IMM(0)
%if _db < 6
    R4_DS_LOAD_B64       _nx, 3, ((_db + 2) * 384)
    R4_S_WAIT_DSCNT      1
%else
    R4_S_WAIT_DSCNT      0
%endif
%assign _vr 0
%rep 8
    R4_V_CVT_F32_I32_E32 (100 + _vr), R_VSRC(100 + _vr)
    R4_V_FMAC_F32_E32    (_ob + _vr), R_VSRC(100 + _vr), (112 + _vr)
%assign _vr (_vr + 1)
%endrep
%assign _db (_db + 1)
%endrep

    R4_S_CMP_GE_U32      27, 24
    R4_S_CBRANCH_SCC1    .kv_loop

    ; Epilogue (see k_attn_wmma_pf.asm)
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

    R4_S_LSHL_B32        28, 21, R_IMM(11)          ; s28 = wave_id * 2048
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
