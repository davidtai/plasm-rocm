; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_dspark_rope_kv.asm
; DSpark Per-Head RMSNorm (eps=1e-6f, HD=128) + NeoX RoPE (theta=1e6) + KV Store.
;
; 24 Q heads / 8 KV heads, HD = 128, supports SWA-2048 ring and Full KV cache:
;   - mode == 0 (INJECT, flags&1 == 0): grid = B * 16 * 32 (row = tgid>>4, idx = tgid&15):
;       idx < 8  : K head idx -> RMSNorm(k_norm) + NeoX RoPE(pos) -> F16 K_cache
;       idx >= 8 : V head idx-8 -> F16 V_cache
;   - mode == 1 (BLOCK,  flags&1 == 1): grid = B * 32 * 32 (row = tgid>>5, idx = tgid&31):
;       idx < 24 : Q head idx -> RMSNorm(q_norm) + NeoX RoPE(pos) in-place
;       24..31   : K head idx-24 -> RMSNorm(k_norm) + NeoX RoPE(pos) in-place
;
; Kernarg (96B):
;   +0x00: u64 Q_buf         (F32, stride kv_stride; unused in mode 0)
;   +0x08: u64 K_buf         (F32, stride kv_stride)
;   +0x10: u64 V_buf         (F32, stride kv_stride; unused in mode 1)
;   +0x18: u64 K_cache       (F16[MAX_SLOTS, kv_cap, 8, 128]; unused in mode 1)
;   +0x20: u64 V_cache       (F16[MAX_SLOTS, kv_cap, 8, 128]; unused in mode 1)
;   +0x28: u64 q_norm        (F32[128]; unused in mode 0)
;   +0x30: u64 k_norm        (F32[128]: attn_k_ctx_norm or attn_k_norm)
;   +0x38: u64 rope_freq     (F32[64], turns = 1e6^(-i/64) / (2*pi))
;   +0x40: u64 kv_seq_stride (bytes per sequence slot in K or V cache)
;   +0x48: u64 pos_ptr       (U32[B])
;   +0x50: u64 slot_ids      (U32[B] or U32[1])
;   +0x58: u32 kv_stride     (bytes per token in Q/K/V buffers, e.g. 8192 or 20480)
;   +0x5C: u32 flags         (bit0=mode, bit1=is_swa, bit2=cb_per_row)
; Launch: block_x = 32, grid_x = B * (16 or 32) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%define F32_EPS_1E6         0x358637BD
%define F32_INV_128         0x3C000000

%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

RDNA4_KERNEL_DESC 256, 96, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=Q, s[6:7]=K, s[8:9]=V, s[10:11]=Kc
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Vc, s[14:15]=qn, s[16:17]=kn, s[18:19]=rope
    R4_S_LOAD_B256       20, 0, 64                  ; s[20:21]=kv_stride_seq, s[22:23]=pos, s[24:25]=slots, s26=buf_stride, s27=flags
    R4_S_WAIT_KMCNT      0

    R4_S_AND_B32         28, 27, R_IMM(1)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .mode_inject

    ; Mode 1 (BLOCK): row = tgid >> 5, idx = tgid & 31 (0..23=Q, 24..31=K)
    R4_S_LSHR_B32        28, 2, R_IMM(5)            ; s28 = row
    R4_S_AND_B32         29, 2, R_IMM(31)           ; s29 = idx

    R4_S_LSHL_B32        30, 28, R_IMM(2)
    R4_S_ADD_CO_U32      22, 22, 30
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_LOAD_B32        30, 22, 0                  ; s30 = pos
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         31, 28, 26                 ; row * kv_stride
    R4_S_CMP_LT_U32      29, R_IMM(24)
    R4_S_CBRANCH_SCC0    .block_k

    ; Q head h = idx (0..23)
    R4_S_LSHL_B32        32, 29, R_IMM(9)           ; h * 512
    R4_S_ADD_CO_U32      31, 31, 32
    R4_S_ADD_CO_U32      32, 4, 31
    R4_S_ADD_CO_CI_U32   33, 5, R_IMM(0)            ; s[32:33] = src/dst
    R4_S_MOV_B32         34, 14
    R4_S_MOV_B32         35, 15                     ; s[34:35] = q_norm
    R4_S_BRANCH          .do_norm_rope

.block_k:
    ; K head kh = idx - 24 (0..7)
    R4_S_SUB_CO_U32      29, 29, R_IMM(24)
    R4_S_LSHL_B32        32, 29, R_IMM(9)
    R4_S_ADD_CO_U32      31, 31, 32
    R4_S_ADD_CO_U32      32, 6, 31
    R4_S_ADD_CO_CI_U32   33, 7, R_IMM(0)
    R4_S_MOV_B32         34, 16
    R4_S_MOV_B32         35, 17                     ; s[34:35] = k_norm
    R4_S_BRANCH          .do_norm_rope

    ; Mode 0 (INJECT): row = tgid >> 4, idx = tgid & 15 (0..7=K, 8..15=V)
.mode_inject:
    R4_S_LSHR_B32        28, 2, R_IMM(4)            ; s28 = row
    R4_S_AND_B32         29, 2, R_IMM(15)           ; s29 = idx

    R4_S_LSHL_B32        30, 28, R_IMM(2)
    R4_S_ADD_CO_U32      22, 22, 30
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_LOAD_B32        30, 22, 0                  ; s30 = pos

    R4_S_AND_B32         31, 27, R_IMM(4)           ; cb_per_row
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_zero
    R4_S_LSHL_B32        31, 28, R_IMM(2)
    R4_S_ADD_CO_U32      24, 24, 31
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
.slot_zero:
    R4_S_LOAD_B32        31, 24, 0                  ; s31 = slot
    R4_S_WAIT_KMCNT      0

    ; p_idx = (flags & 2) ? (pos & 2047) : pos
    R4_S_MOV_B32         36, 30
    R4_S_AND_B32         37, 27, R_IMM(2)
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pidx_ok
    R4_S_MOV_B32_LIT     37, 2047
    R4_S_AND_B32         36, 36, 37
.pidx_ok:
    ; 64-bit cache_off = slot * kv_seq_stride + p_idx * 2048 + kvh * 256 -> s[38:39]
    R4_S_MUL_I32         38, 31, 20
    R4_S_MUL_HI_U32      39, 31, 20
    R4_S_MUL_I32         37, 31, 21
    R4_S_ADD_CO_U32      39, 39, 37

    R4_S_LSHL_B32        37, 36, R_IMM(11)          ; p_idx * 2048 lo
    R4_S_LSHR_B32        36, 36, R_IMM(21)          ; p_idx * 2048 hi
    R4_S_ADD_CO_U32      38, 38, 37
    R4_S_ADD_CO_CI_U32   39, 39, 36

    R4_S_AND_B32         36, 29, R_IMM(7)           ; s36 = kvh (0..7)
    R4_S_LSHL_B32        37, 36, R_IMM(8)           ; kvh * 256
    R4_S_ADD_CO_U32      38, 38, 37
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)

    ; Buffer offset = row * kv_stride + kvh * 512 -> s37
    R4_S_MUL_I32         37, 28, 26
    R4_S_LSHL_B32        36, 36, R_IMM(9)
    R4_S_ADD_CO_U32      37, 37, 36

    R4_S_CMP_LT_U32      29, R_IMM(8)
    R4_S_CBRANCH_SCC0    .inject_v

    ; Inject K
    R4_S_ADD_CO_U32      32, 6, 37
    R4_S_ADD_CO_CI_U32   33, 7, R_IMM(0)            ; s[32:33] = src
    R4_S_ADD_CO_U32      36, 10, 38
    R4_S_ADD_CO_CI_U32   37, 11, 39                 ; s[36:37] = K_cache dst
    R4_S_MOV_B32         34, 16
    R4_S_MOV_B32         35, 17                     ; s[34:35] = k_norm
    R4_S_BRANCH          .do_norm_rope

.inject_v:
    ; Inject V (no norm, no RoPE) -> packed F16 store to V_cache
    R4_S_ADD_CO_U32      32, 8, 37
    R4_S_ADD_CO_CI_U32   33, 9, R_IMM(0)            ; s[32:33] = V src
    R4_S_ADD_CO_U32      36, 12, 38
    R4_S_ADD_CO_CI_U32   37, 13, 39                 ; s[36:37] = V_cache dst

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; lane * 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; lane * 4
    R4_GLOBAL_LOAD_B64   4, 1, 32, 0
    R4_GLOBAL_LOAD_B64   6, 1, 32, 256
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32_LIT     38, 0xFFFF
    R4_V_CVT_F16_F32_E32 4, R_VSRC(4)
    R4_V_CVT_F16_F32_E32 5, R_VSRC(5)
    R4_V_AND_B32_E32     4, 38, 4
    R4_V_LSHLREV_B32_E32 5, R_IMM(16), 5
    R4_V_OR_B32_E32      4, R_VSRC(4), 5
    R4_V_CVT_F16_F32_E32 6, R_VSRC(6)
    R4_V_CVT_F16_F32_E32 7, R_VSRC(7)
    R4_V_AND_B32_E32     6, 38, 6
    R4_V_LSHLREV_B32_E32 7, R_IMM(16), 7
    R4_V_OR_B32_E32      6, R_VSRC(6), 7
    R4_GLOBAL_STORE_B32  2, 4, 36, 0
    R4_GLOBAL_STORE_B32  2, 6, 36, 128
    R4_S_ENDPGM

    ; Common RMSNorm (eps=1e-6f) + NeoX RoPE (s[32:33]=src, s[34:35]=norm_w, s30=pos)
.do_norm_rope:
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; v2 = lane * 4
    R4_GLOBAL_LOAD_B32   4,  2, 32, 0               ; x[l]
    R4_GLOBAL_LOAD_B32   6,  2, 32, 128             ; x[32+l]
    R4_GLOBAL_LOAD_B32   5,  2, 32, 256             ; x[64+l]
    R4_GLOBAL_LOAD_B32   7,  2, 32, 384             ; x[96+l]
    R4_GLOBAL_LOAD_B32   8,  2, 34, 0               ; w[l]
    R4_GLOBAL_LOAD_B32   10, 2, 34, 128             ; w[32+l]
    R4_GLOBAL_LOAD_B32   9,  2, 34, 256             ; w[64+l]
    R4_GLOBAL_LOAD_B32   11, 2, 34, 384             ; w[96+l]
    R4_GLOBAL_LOAD_B32   12, 2, 18, 0               ; freq[l]
    R4_GLOBAL_LOAD_B32   13, 2, 18, 128             ; freq[32+l]
    R4_S_WAIT_LOADCNT    0

    ; RMSNorm (eps = 1e-6f)
    R4_V_MUL_F32_E32     14, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    14, R_VSRC(5), 5
    R4_V_FMAC_F32_E32    14, R_VSRC(6), 6
    R4_V_FMAC_F32_E32    14, R_VSRC(7), 7
    R4_WAVE32_SUM_F32    14, 15
    R4_V_READFIRSTLANE_B32 38, 14
    R4_V_MOV_B32_E32     14, 38
    R4_V_MUL_F32_LIT     14, F32_INV_128, 14
    R4_V_ADD_F32_LIT     14, F32_EPS_1E6, 14
    R4_V_RSQ_F32_E32     14, R_VSRC(14)

    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_MUL_F32_E32     6, R_VSRC(6), 14
    R4_V_MUL_F32_E32     7, R_VSRC(7), 14
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9
    R4_V_MUL_F32_E32     6, R_VSRC(6), 10
    R4_V_MUL_F32_E32     7, R_VSRC(7), 11

    ; NeoX RoPE pairs: (v4=x[l], v5=x[64+l]) and (v6=x[32+l], v7=x[96+l])
    R4_V_CVT_F32_U32_E32 15, 30
    R4_V_MUL_F32_E32     12, R_VSRC(15), 12
    R4_V_RNDNE_F32_E32   16, R_VSRC(12)
    R4_V_SUB_F32_E32     12, R_VSRC(12), 16
    R4_V_COS_F32_E32     16, R_VSRC(12)
    R4_V_SIN_F32_E32     17, R_VSRC(12)
    R4_V_MUL_F32_E32     18, R_VSRC(4), 16
    R4_V_MUL_F32_E32     19, R_VSRC(5), 17
    R4_V_SUB_F32_E32     20, R_VSRC(18), 19
    R4_V_MUL_F32_E32     18, R_VSRC(4), 17
    R4_V_FMAC_F32_E32    18, R_VSRC(5), 16
    R4_V_MOV_B32_E32     4, R_VSRC(20)
    R4_V_MOV_B32_E32     5, R_VSRC(18)

    R4_V_MUL_F32_E32     13, R_VSRC(15), 13
    R4_V_RNDNE_F32_E32   16, R_VSRC(13)
    R4_V_SUB_F32_E32     13, R_VSRC(13), 16
    R4_V_COS_F32_E32     16, R_VSRC(13)
    R4_V_SIN_F32_E32     17, R_VSRC(13)
    R4_V_MUL_F32_E32     18, R_VSRC(6), 16
    R4_V_MUL_F32_E32     19, R_VSRC(7), 17
    R4_V_SUB_F32_E32     20, R_VSRC(18), 19
    R4_V_MUL_F32_E32     18, R_VSRC(6), 17
    R4_V_FMAC_F32_E32    18, R_VSRC(7), 16
    R4_V_MOV_B32_E32     6, R_VSRC(20)
    R4_V_MOV_B32_E32     7, R_VSRC(18)

    R4_S_AND_B32         38, 27, R_IMM(1)
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store_k_f16

    ; Mode 1 (BLOCK): store F32 in-place
    R4_GLOBAL_STORE_B32  2, 4, 32, 0
    R4_GLOBAL_STORE_B32  2, 6, 32, 128
    R4_GLOBAL_STORE_B32  2, 5, 32, 256
    R4_GLOBAL_STORE_B32  2, 7, 32, 384
    R4_S_ENDPGM

.store_k_f16:
    ; Mode 0 (INJECT): pack F16 pairs via bpermute -> K_cache (s[36:37])
    R4_S_MOV_B32_LIT     38, 0xFFFF
    R4_V_CVT_F16_F32_E32 4, R_VSRC(4)
    R4_V_CVT_F16_F32_E32 6, R_VSRC(6)
    R4_V_CVT_F16_F32_E32 5, R_VSRC(5)
    R4_V_CVT_F16_F32_E32 7, R_VSRC(7)
    R4_V_AND_B32_E32     4, 38, 4
    R4_V_AND_B32_E32     6, 38, 6
    R4_V_AND_B32_E32     5, 38, 5
    R4_V_AND_B32_E32     7, 38, 7

    R4_V_LSHLREV_B32_E32 20, R_IMM(3), 0
    R4_V_ADD_NC_U32_E32  21, R_IMM(4), 20

    R4_DS_BPERMUTE_B32   10, 20, 4
    R4_DS_BPERMUTE_B32   8,  21, 4
    R4_DS_BPERMUTE_B32   11, 20, 6
    R4_DS_BPERMUTE_B32   9,  21, 6
    R4_DS_BPERMUTE_B32   12, 20, 5
    R4_DS_BPERMUTE_B32   14, 21, 5
    R4_DS_BPERMUTE_B32   13, 20, 7
    R4_DS_BPERMUTE_B32   15, 21, 7
    R4_S_WAIT_DSCNT      0

    R4_V_LSHLREV_B32_E32 8,  R_IMM(16), 8
    R4_V_OR_B32_E32      10, R_VSRC(10), 8
    R4_V_LSHLREV_B32_E32 9,  R_IMM(16), 9
    R4_V_OR_B32_E32      11, R_VSRC(11), 9
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 14
    R4_V_OR_B32_E32      12, R_VSRC(12), 14
    R4_V_LSHLREV_B32_E32 15, R_IMM(16), 15
    R4_V_OR_B32_E32      13, R_VSRC(13), 15

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_GLOBAL_STORE_B32  2, 10, 36, 0
    R4_GLOBAL_STORE_B32  2, 11, 36, 64
    R4_GLOBAL_STORE_B32  2, 12, 36, 128
    R4_GLOBAL_STORE_B32  2, 13, 36, 192
    R4_S_ENDPGM
