; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_qkvr_prep_kv8.asm
; Fused Q/R clip + tau scaling, K norm-clip + 8.5-bit affine KV8 cache write,
; and V RMSNorm_0 + 8.5-bit affine KV8 cache write (--wmma-i8 / PLASM_WMMA_I8=1).
;
; Sushi-style 8.5-bit affine KV layout per sequence slot (bits=8, group_size=64):
;   kv_seq_stride = n_pos * 1088  (n_pos = 2048 for SWA, IK_MAX_SEQ for Full)
;   q_u8   at [0 .. n_pos*1024 - 1]     : [n_pos, 8, 128] uint8 (1024 B/pos, 128 B/head)
;   sb_f16 at [n_pos*1024 .. stride - 1]: [n_pos, 8, 4]   f16   (64 B/pos, 8 B/head: s0,b0,s1,b1)
;
; Workgroups per token = 40:
;   w = 0..23  : Q head h=w (128 lanes) and R head h=w (lanes 0..15) in-place
;   w = 24..31 : K head kh=w-24 from k_conv -> KV8 k_cache
;   w = 32..39 : V head vh=w-32 from v_conv -> KV8 v_cache
;
; Kernarg (88B, identical to k_qkvr_prep.asm):
;   +0x00 u64 qrgkv_f32     (F32[B, 8576])
;   +0x08 u64 k_conv_f32    (F32[B, 1024])
;   +0x10 u64 v_conv_f32    (F32[B, 1024])
;   +0x18 u64 q_clip        (F32[24, 128])
;   +0x20 u64 rel_clip      (F32[24, 16])
;   +0x28 u64 k_cache_base  (KV8[MAX_SLOTS, cap, ...])
;   +0x30 u64 v_cache_base  (KV8[MAX_SLOTS, cap, ...])
;   +0x38 u64 kv_seq_stride (bytes per sequence slot = n_pos * 1088)
;   +0x40 u64 pos_ptr       (U32[B])
;   +0x48 u64 slot_ids      (U32[B] or U32[1])
;   +0x50 u32 B
;   +0x54 u32 flags         (bit0=is_swa, bit1=cb_per_row)
; Launch: block_x = 128, grid_x = B * 40 * 128, lds_bytes = 512
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%define IK_OFF_R            3072
%define IK_QRGKV_STRIDE     (8576 * 4)
%define IK_SWA_MASK         2047
%define F32_EPS_1E6         0x358637BD
%define F32_INV_128         0x3C000000
%define F32_INV_255         0x3B808081
%define F32_255             0x437F0000
%define F32_QK_CLIP         0x41B504F3
%define F32_REL_CLIP        0x41000000
%define F32_LOG_ALPHA       0x3DCCCCCD

; VOP1: v_cvt_f16_f32_e32 vdst, src0 (op=0x0A)
%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

; VOP1: v_cvt_u32_f32_e32 vdst, src0 (op=0x07)
%macro R4_V_CVT_U32_F32_E32 2
    dd (0x7E000E00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

; VOP1: v_sqrt_f32_e32 vdst, src0 (op=0x33)
%macro R4_V_SQRT_F32_E32 2
    dd (0x7E006600 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

; SOP2: s_mul_hi_u32 sdst, ssrc0, ssrc1 (op=0x2D)
%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; VOP2 DPP: v_min_num_f32_dpp (op=0x15)
%macro R4_V_MIN_NUM_F32_DPP 4
    dd (0x2A0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; Reduce 128-lane sum of squares of v_val into v_out across 4 waves via LDS[0..12]
%macro REDUCE_128_SS 4          ; v_out, v_val, v_tmp0, v_tmp1 (uses v2=wave, v3=lane, s38=exec)
    R4_V_MUL_F32_E32     %1, R_VSRC(%2), %2
    R4_WAVE32_SUM_F32    %1, %3
    R4_V_LSHLREV_B32_E32 %3, R_IMM(2), 2
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_DS_STORE_B32      %3, %1, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_S_BARRIER
    R4_V_MOV_B32_E32     %3, R_IMM(0)
    R4_DS_LOAD_B32       %1, %3, 0
    R4_DS_LOAD_B32       %4, %3, 4
    R4_DS_LOAD_B32       10, %3, 8
    R4_DS_LOAD_B32       11, %3, 12
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     %1, R_VSRC(%1), %4
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     %1, R_VSRC(%1), 10
%endmacro

RDNA4_KERNEL_DESC 256, 88, 512, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=qrgkv, s[6:7]=k_conv, s[8:9]=v_conv, s[10:11]=q_clip
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=rel_clip, s[14:15]=Kc, s[16:17]=Vc, s[18:19]=kv_stride
    R4_S_LOAD_B128       20, 0, 64                  ; s[20:21]=pos_ptr, s[22:23]=slot_ids
    R4_S_LOAD_B64        24, 0, 80                  ; s24=B, s25=flags
    R4_S_WAIT_KMCNT      0

    ; tok = (tgid >> 3) / 5 = mul_hi(tgid >> 3, 0xCCCCCCCD) >> 2; w = tgid - tok * 40
    R4_S_LSHR_B32        26, 2, R_IMM(3)
    R4_COLL_S_MUL_HI_U32_LIT 26, 26, 0xCCCCCCCD
    R4_S_LSHR_B32        26, 26, R_IMM(2)           ; s26 = tok
    R4_S_MUL_I32         27, 26, R_IMM(40)
    R4_S_SUB_CO_U32      27, 2, 27                  ; s27 = w (0..39)

    R4_S_CMP_LT_U32      26, 24
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:
    ; Load p = pos_ptr[tok] -> s28; slot = (flags & 2) ? slot_ids[tok] : slot_ids[0] -> s29
    R4_S_LSHL_B32        30, 26, R_IMM(2)
    R4_S_ADD_CO_U32      20, 20, 30
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B32        28, 20, 0

    R4_S_AND_B32         31, 25, R_IMM(2)
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_zero
    R4_S_ADD_CO_U32      22, 22, 30
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
.slot_zero:
    R4_S_LOAD_B32        29, 22, 0
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = d * 4
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave_id (0..3)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)

    R4_S_CMP_LT_U32      27, R_IMM(24)
    R4_S_CBRANCH_SCC0    .do_kv

    ; ------------------------------------------------------------------------
    ; w < 24: Q head h = w (128 lanes) and R head h = w (lanes 0..15)
    ; ------------------------------------------------------------------------
    R4_V_MOV_B32_E32     4, R_F1                    ; v4 = tau = 1.0f
    R4_S_AND_B32         30, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tau_ready

    ; Full attention tau = 1.0f + 0.1f * max(0.0f, log2((p + 1) / 8192.0f) * ln(2))
    R4_S_ADD_CO_U32      30, 28, R_IMM(1)
    R4_V_CVT_F32_U32_E32 4, 30
    R4_V_MUL_F32_LIT     4, 0x39000000, 4           ; * (1.0f / 8192.0f)
    R4_V_LOG_F32_E32     4, R_VSRC(4)               ; log2
    R4_V_MUL_F32_LIT     4, 0x3F317218, 4           ; * ln(2)
    R4_V_MAX_NUM_F32_E32 4, R_IMM(0), 4             ; max(0.0f, ...)
    R4_V_MUL_F32_LIT     4, F32_LOG_ALPHA, 4        ; * 0.1f
    R4_V_ADD_F32_E32     4, R_F1, 4                 ; + 1.0f
.tau_ready:

    ; qrgkv_row = qrgkv_f32 + tok * IK_QRGKV_STRIDE
    R4_S_MOV_B32_LIT     30, IK_QRGKV_STRIDE
    R4_S_MUL_I32         30, 26, 30
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Q head h: ptr = qrgkv_row + h * 512, clip = q_clip + h * 512
    R4_S_LSHL_B32        31, 27, R_IMM(9)
    R4_S_ADD_CO_U32      32, 4, 31
    R4_S_ADD_CO_CI_U32   33, 5, R_IMM(0)
    R4_S_ADD_CO_U32      34, 10, 31
    R4_S_ADD_CO_CI_U32   35, 11, R_IMM(0)

    R4_GLOBAL_LOAD_B32   5, 1, 32, 0
    R4_GLOBAL_LOAD_B32   6, 1, 34, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     5, R_VSRC(5), 6            ; q *= q_clip

    REDUCE_128_SS        6, 5, 7, 8
    R4_V_SQRT_F32_E32    7, R_VSRC(6)               ; norm = sqrt(sum_sq)
    R4_S_MOV_B32_LIT     36, F32_QK_CLIP
    R4_V_RCP_F32_E32     8, R_VSRC(7)
    R4_V_MUL_F32_E32     8, 36, 8                   ; clip / norm
    R4_V_CMP_LT_F32_E32  36, 7                      ; clip < norm
    R4_V_CNDMASK_B32_E32 8, R_F1, 8                 ; scale = min(1, clip/norm)
    R4_V_MUL_F32_E32     8, R_VSRC(8), 4            ; * tau
    R4_V_MUL_F32_E32     5, R_VSRC(5), 8
    R4_GLOBAL_STORE_B32  1, 5, 32, 0

    ; R head h (lanes d < 16 in wave 0)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_S_MOV_B32_LIT     30, IK_OFF_R * 4
    R4_S_LSHL_B32        31, 27, R_IMM(6)           ; h * 64
    R4_S_ADD_CO_U32      30, 30, 31
    R4_S_ADD_CO_U32      32, 4, 30
    R4_S_ADD_CO_CI_U32   33, 5, R_IMM(0)
    R4_S_ADD_CO_U32      34, 12, 31
    R4_S_ADD_CO_CI_U32   35, 13, R_IMM(0)

    R4_GLOBAL_LOAD_B32   5, 1, 32, 0
    R4_GLOBAL_LOAD_B32   6, 1, 34, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     5, R_VSRC(5), 6            ; r *= rel_clip

    ; 16-lane DPP sum within lanes 0..15
    R4_V_MUL_F32_E32     6, R_VSRC(5), 5
    R4_V_ADD_F32_DPP     6, 6, 6, 0x00B1
    R4_V_ADD_F32_DPP     6, 6, 6, 0x004E
    R4_V_ADD_F32_DPP     6, 6, 6, 0x0164
    R4_V_ADD_F32_DPP     6, 6, 6, 0x0168

    R4_V_SQRT_F32_E32    7, R_VSRC(6)
    R4_S_MOV_B32_LIT     36, F32_REL_CLIP
    R4_V_RCP_F32_E32     8, R_VSRC(7)
    R4_V_MUL_F32_E32     8, 36, 8
    R4_V_CMP_LT_F32_E32  36, 7
    R4_V_CNDMASK_B32_E32 8, R_F1, 8
    R4_V_MUL_F32_E32     8, R_VSRC(8), 4
    R4_V_MUL_F32_E32     5, R_VSRC(5), 8
    R4_GLOBAL_STORE_B32  1, 5, 32, 0
    R4_S_ENDPGM

.do_kv:
    ; ------------------------------------------------------------------------
    ; w = 24..39: K norm-clip (w=24..31) or V RMSNorm_0 (w=32..39) -> v5
    ;             Sets s[14:15] = target cache base, s30 = head (0..7)
    ; ------------------------------------------------------------------------
    R4_S_CMP_LT_U32      27, R_IMM(32)
    R4_S_CBRANCH_SCC0    .do_v

    ; K head kh = w - 24
    R4_S_SUB_CO_U32      30, 27, R_IMM(24)          ; kh (0..7)
    R4_S_LSHL_B32        31, 26, R_IMM(12)          ; tok * 4096
    R4_S_LSHL_B32        34, 30, R_IMM(9)           ; kh * 512
    R4_S_ADD_CO_U32      31, 31, 34
    R4_S_ADD_CO_U32      34, 6, 31                  ; k_conv + tok*4096 + kh*512
    R4_S_ADD_CO_CI_U32   35, 7, R_IMM(0)

    R4_GLOBAL_LOAD_B32   5, 1, 34, 0
    R4_S_WAIT_LOADCNT    0

    REDUCE_128_SS        6, 5, 7, 8
    R4_V_SQRT_F32_E32    7, R_VSRC(6)
    R4_S_MOV_B32_LIT     36, F32_QK_CLIP
    R4_V_RCP_F32_E32     8, R_VSRC(7)
    R4_V_MUL_F32_E32     8, 36, 8
    R4_V_CMP_LT_F32_E32  36, 7
    R4_V_CNDMASK_B32_E32 8, R_F1, 8
    R4_V_MUL_F32_E32     5, R_VSRC(5), 8
    R4_S_BRANCH          .quant_store_kv8

.do_v:
    ; V head vh = w - 32
    R4_S_SUB_CO_U32      30, 27, R_IMM(32)          ; vh (0..7)
    R4_S_LSHL_B32        31, 26, R_IMM(12)          ; tok * 4096
    R4_S_LSHL_B32        34, 30, R_IMM(9)           ; vh * 512
    R4_S_ADD_CO_U32      31, 31, 34
    R4_S_ADD_CO_U32      34, 8, 31                  ; v_conv + tok*4096 + vh*512
    R4_S_ADD_CO_CI_U32   35, 9, R_IMM(0)

    R4_GLOBAL_LOAD_B32   5, 1, 34, 0
    R4_S_WAIT_LOADCNT    0

    REDUCE_128_SS        6, 5, 7, 8
    R4_V_MUL_F32_LIT     6, F32_INV_128, 6
    R4_V_ADD_F32_LIT     6, F32_EPS_1E6, 6
    R4_V_RSQ_F32_E32     6, R_VSRC(6)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 6
    R4_S_MOV_B32         14, 16                     ; target cache = v_cache_base
    R4_S_MOV_B32         15, 17

.quant_store_kv8:
    ; ------------------------------------------------------------------------
    ; Sushi 8.5-bit affine quantization (bits=8, group_size=64) on v5[0..127]
    ;   Group 0 = waves 0..1 (d=0..63), Group 1 = waves 2..3 (d=64..127)
    ;   Uses LDS[32..63] (disjoint from REDUCE_128_SS LDS[0..15] -> 0 WAR hazard)
    ; ------------------------------------------------------------------------
    R4_V_MOV_B32_E32     6, R_VSRC(5)               ; wave min
    R4_V_MOV_B32_E32     7, R_VSRC(5)               ; wave max

    R4_V_MIN_NUM_F32_DPP 6, 6, 6, 0x00B1
    R4_COLL_V_MAX_NUM_F32_DPP 7, 7, 7, 0x00B1
    R4_V_MIN_NUM_F32_DPP 6, 6, 6, 0x004E
    R4_COLL_V_MAX_NUM_F32_DPP 7, 7, 7, 0x004E
    R4_V_MIN_NUM_F32_DPP 6, 6, 6, 0x0164
    R4_COLL_V_MAX_NUM_F32_DPP 7, 7, 7, 0x0164
    R4_V_MIN_NUM_F32_DPP 6, 6, 6, 0x0168
    R4_COLL_V_MAX_NUM_F32_DPP 7, 7, 7, 0x0168

    R4_V_MOV_B32_E32     8, R_IMM(64)               ; lane 16 * 4
    R4_DS_BPERMUTE_B32   9, 8, 6
    R4_DS_BPERMUTE_B32   10, 8, 7
    R4_S_WAIT_DSCNT      0
    R4_V_MIN_NUM_F32_E32 6, R_VSRC(6), 9
    R4_V_MAX_NUM_F32_E32 7, R_VSRC(7), 10

    ; Lane 0 of each wave writes wave min to LDS[32 + w*4] and wave max to LDS[48 + w*4]
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 2
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_DS_STORE_B32      8, 6, 32
    R4_DS_STORE_B32      8, 7, 48
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_S_BARRIER

    ; Load all 4 wave mins/maxes across all lanes
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_DS_LOAD_B32       6,  8, 32                  ; mn_w0
    R4_DS_LOAD_B32       9,  8, 36                  ; mn_w1
    R4_DS_LOAD_B32       7,  8, 48                  ; mx_w0
    R4_DS_LOAD_B32       10, 8, 52                  ; mx_w1
    R4_DS_LOAD_B32       11, 8, 40                  ; mn_w2
    R4_DS_LOAD_B32       12, 8, 44                  ; mn_w3
    R4_DS_LOAD_B32       13, 8, 56                  ; mx_w2
    R4_DS_LOAD_B32       14, 8, 60                  ; mx_w3
    R4_S_WAIT_DSCNT      0

    R4_V_MIN_NUM_F32_E32 6,  R_VSRC(6),  9          ; v6  = mn0
    R4_V_MAX_NUM_F32_E32 7,  R_VSRC(7),  10         ; v7  = mx0
    R4_V_MIN_NUM_F32_E32 11, R_VSRC(11), 12         ; v11 = mn1
    R4_V_MAX_NUM_F32_E32 13, R_VSRC(13), 14         ; v13 = mx1

    R4_S_MOV_B32_LIT     36, 0xFFFF

    ; Group 0: scale0_f16, bias0_f16 -> v16 (packed), s0_q -> v7, b0_q -> v6
    R4_V_SUB_F32_E32     7, R_VSRC(7), 6
    R4_V_MUL_F32_LIT     7, F32_INV_255, 7          ; (mx0 - mn0) / 255
    R4_V_CVT_F16_F32_E32 9, R_VSRC(7)               ; s0_f16
    R4_V_CVT_F16_F32_E32 10, R_VSRC(6)              ; b0_f16
    R4_V_CVT_F32_F16_E32 7, R_VSRC(9)               ; s0_q (f32 matching f16 dequant)
    R4_V_CVT_F32_F16_E32 6, R_VSRC(10)              ; b0_q
    R4_V_AND_B32_E32     9, 36, 9
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 10
    R4_V_OR_B32_E32      16, R_VSRC(9), 10          ; v16 = [s0_f16, b0_f16]

    ; Group 1: scale1_f16, bias1_f16 -> v17 (packed), s1_q -> v13, b1_q -> v11
    R4_V_SUB_F32_E32     13, R_VSRC(13), 11
    R4_V_MUL_F32_LIT     13, F32_INV_255, 13        ; (mx1 - mn1) / 255
    R4_V_CVT_F16_F32_E32 9, R_VSRC(13)              ; s1_f16
    R4_V_CVT_F16_F32_E32 10, R_VSRC(11)             ; b1_f16
    R4_V_CVT_F32_F16_E32 13, R_VSRC(9)              ; s1_q
    R4_V_CVT_F32_F16_E32 11, R_VSRC(10)             ; b1_q
    R4_V_AND_B32_E32     9, 36, 9
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 10
    R4_V_OR_B32_E32      17, R_VSRC(9), 10          ; v17 = [s1_f16, b1_f16]

    ; Select (s_q -> v7, b_q -> v6) for this lane's group (g = wave_id >= 2)
    R4_V_CMP_LT_U32_E32  R_IMM(1), 2
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 13
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 11

    ; inv_s = (s_q > 0) ? 1.0f / s_q : 0.0f -> v8
    R4_V_RCP_F32_E32     8, R_VSRC(7)
    R4_V_CMP_LT_F32_E32  R_IMM(0), 7
    R4_V_CNDMASK_B32_E32 8, R_IMM(0), 8

    ; q_u8 = clamp(rndne((x - b_q) * inv_s), 0, 255) -> v9
    R4_V_SUB_F32_E32     9, R_VSRC(5), 6
    R4_V_MUL_F32_E32     9, R_VSRC(9), 8
    R4_V_RNDNE_F32_E32   9, R_VSRC(9)
    R4_S_MOV_B32_LIT     37, F32_255
    R4_V_MIN_NUM_F32_E32 9, 37, 9
    R4_V_MAX_NUM_F32_E32 9, R_IMM(0), 9
    R4_V_CVT_U32_F32_E32 9, R_VSRC(9)
    R4_S_MOV_B32_LIT     38, 0xFF
    R4_V_AND_B32_E32     9, 38, 9

    ; Pack 4 consecutive q_u8 bytes across lanes into 8 DWORDs per wave (lanes 0..7)
    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 3            ; (4*lane + 0) * 4
    R4_V_ADD_NC_U32_E32  11, R_IMM(4), 10
    R4_V_ADD_NC_U32_E32  12, R_IMM(8), 10
    R4_V_ADD_NC_U32_E32  13, R_IMM(12), 10
    R4_DS_BPERMUTE_B32   18, 10, 9
    R4_DS_BPERMUTE_B32   19, 11, 9
    R4_DS_BPERMUTE_B32   20, 12, 9
    R4_DS_BPERMUTE_B32   21, 13, 9
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 19, R_IMM(8), 19
    R4_V_OR_B32_E32      18, R_VSRC(18), 19
    R4_V_LSHLREV_B32_E32 20, R_IMM(16), 20
    R4_V_OR_B32_E32      18, R_VSRC(18), 20
    R4_V_LSHLREV_B32_E32 21, R_IMM(24), 21
    R4_V_OR_B32_E32      18, R_VSRC(18), 21         ; v18 = packed u8x4

    ; Compute 64-bit slot_base = cache_base + slot * kv_seq_stride (64-bit safe at 1M ctx)
    R4_S_MOV_B32         31, 28                     ; p_idx = p
    R4_S_AND_B32         32, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pidx_ok
    R4_S_MOV_B32_LIT     32, IK_SWA_MASK
    R4_S_AND_B32         31, 31, 32                 ; p & 2047
.pidx_ok:
    R4_S_MUL_I32         32, 29, 18
    R4_S_MUL_HI_U32      33, 29, 18
    R4_S_MUL_I32         34, 29, 19
    R4_S_ADD_CO_U32      33, 33, 34
    R4_S_ADD_CO_U32      14, 14, 32                 ; s[14:15] = slot_base
    R4_S_ADD_CO_CI_U32   15, 15, 33

    ; Derive n_pos = (kv_seq_stride >> 6) / 17, then sb_off = n_pos << 10 (64-bit)
    R4_S_LSHR_B32        34, 18, R_IMM(6)
    R4_S_LSHL_B32        35, 19, R_IMM(26)
    R4_S_OR_B32          34, 34, 35
    R4_COLL_S_MUL_HI_U32_LIT 34, 34, 0xF0F0F0F1
    R4_S_LSHR_B32        34, 34, R_IMM(4)           ; s34 = n_pos
    R4_S_LSHR_B32        35, 34, R_IMM(22)          ; sb_off hi
    R4_S_LSHL_B32        34, 34, R_IMM(10)          ; sb_off lo

    ; sb_dst (s[36:37]) = slot_base + sb_off + (p_idx << 6) + (head << 3)
    R4_S_ADD_CO_U32      36, 14, 34
    R4_S_ADD_CO_CI_U32   37, 15, 35
    R4_S_LSHL_B32        32, 31, R_IMM(6)
    R4_S_LSHR_B32        33, 31, R_IMM(26)
    R4_S_ADD_CO_U32      36, 36, 32
    R4_S_ADD_CO_CI_U32   37, 37, 33
    R4_S_LSHL_B32        32, 30, R_IMM(3)           ; head * 8
    R4_S_ADD_CO_U32      36, 36, 32
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)

    ; q_dst (s[14:15]) = slot_base + (p_idx << 10) + (head << 7)
    R4_S_LSHL_B32        32, 31, R_IMM(10)
    R4_S_LSHR_B32        33, 31, R_IMM(22)
    R4_S_ADD_CO_U32      14, 14, 32
    R4_S_ADD_CO_CI_U32   15, 15, 33
    R4_S_LSHL_B32        32, 30, R_IMM(7)           ; head * 128
    R4_S_ADD_CO_U32      14, 14, 32
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Store q_u8[128] via 32 coalesced global_store_b32 (lanes 0..7 of each wave)
    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2            ; wave * 32
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 3            ; lane * 4
    R4_V_OR_B32_E32      10, R_VSRC(10), 11
    R4_V_CMP_GT_U32_E32  R_IMM(8), 3
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_GLOBAL_STORE_B32  10, 18, 14, 0
    R4_S_MOV_B32         S_EXEC_LO, 38

    ; Store sb_f16[4] (8 B) from thread 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B64 10, 16, 36, 0
    R4_S_MOV_B32         S_EXEC_LO, 38

.done:
    R4_S_ENDPGM
