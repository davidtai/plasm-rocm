; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/kernels_dspark/k_dsv41_dspark_attn.asm
; DeepSeek-V4.1 DSpark Stage Bidirectional Attention (64 Q heads x 1 KV head,
; head_dim=512, sliding window <= 128 committed keys + B bidirectional block
; keys, per-head attention sink, exact FP32 softmax, inverse tail-64 RoPE).
;
; Kernarg (80B):
;   +0x00: u64 out            ; f32[B,64,512] (out_grouped=0) or f32[8,B,4096] (out_grouped=1)
;   +0x08: u64 Q              ; f32[B,64,512] (tail-64 RoPE applied at pos0..pos0+B-1)
;   +0x10: u64 win_ring       ; bf16[ring_cap,512] (committed stage KV ring [0..pos0-1])
;   +0x18: u64 blk_kv         ; bf16[B,512] (draft block KV rows at pos0..pos0+B-1)
;   +0x20: u64 sinks          ; f32[64] (per-head learnable attention sink)
;   +0x28: u64 freqs          ; f32[32] (freqs_plain for inverse tail-64 RoPE)
;   +0x30: u32 pos0           ; committed sequence length before draft block
;   +0x34: u32 n_tok          ; draft block size B (e.g. 5)
;   +0x38: u32 window         ; sliding window size (128)
;   +0x3C: u32 ring_cap       ; stage ring capacity (512)
;   +0x40: u32 floor_pos      ; earliest valid committed pos in win_ring (0 normally)
;   +0x44: u32 out_grouped    ; 0=[B,64,512], 1=[8,B,4096]
;   +0x48: f32 scale          ; 1.0 / sqrt(512.0) = 0.044194174f (0x3D3504F3)
;   +0x4C: u32 reserved
;
; Launch: block_x=128 (4 Wave32s), grid_x=(n_tok * 64) * 128, lds=8256
; VGPRs: 64 (v0..v63)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_dspark_isa.inc"

RDNA4_KERNEL_DESC 256, 80, 8256, 64, 0, 0x80
times (256 - 64) db 0

%macro ADD_PTR_SHL 5                                ; s_dst, s_base, s_idx, sh, 32_minus_sh
    R4_S_LSHL_B32        50, %3, R_IMM(%4)
    R4_S_LSHR_B32        51, %3, R_IMM(%5)
    R4_S_ADD_CO_U32      %1, %2, 50
    R4_S_ADD_CO_CI_U32   (%1 + 1), (%2 + 1), 51
%endmacro

    ; --- Load 80B kernarg ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tok*64 + h
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=Q, s[8:9]=win_ring, s[10:11]=blk_kv
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=sinks, s[14:15]=freqs, s16=pos0, s17=n_tok, s18=win, s19=ring_cap
    R4_S_LOAD_B128       20, 0, 64                  ; s20=floor_pos, s21=out_grouped, s22=scale, s23=rsv
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = sg (0..3)
    R4_V_LSHLREV_B32_E32 3, R_IMM(6), 1             ; v3 = lane * 64 (f32 byte off)
    R4_V_LSHLREV_B32_E32 4, R_IMM(5), 1             ; v4 = lane * 32 (bf16 byte off)
    R4_V_READFIRSTLANE_B32 28, 2                    ; s28 = sg (0..3)
    R4_S_WAIT_KMCNT      0

    ; Decode tok = tgid >> 6, h = tgid & 63, pos = pos0 + tok
    R4_S_LSHR_B32        29, 2, R_IMM(6)            ; s29 = tok
    R4_S_AND_B32         30, 2, R_IMM(63)           ; s30 = h (0..63)
    R4_S_ADD_CO_U32      31, 16, 29                 ; s31 = pos = pos0 + tok

    ; Load Q[tok, h, lane*16..lane*16+15] -> v16..v31
    ADD_PTR_SHL          32, 6, 2, 11, 21           ; s[32:33] = Q + tgid*2048
    R4_GLOBAL_LOAD_B128  16, 3, 32, 0
    R4_GLOBAL_LOAD_B128  20, 3, 32, 16
    R4_GLOBAL_LOAD_B128  24, 3, 32, 32
    R4_GLOBAL_LOAD_B128  28, 3, 32, 48

    ; Zero acc[0..15] (v32..v47), mx = -INF (v5), den = 0.0f (v6)
%assign _d 0
%rep 16
    R4_V_MOV_B32_E32     (32 + _d), R_IMM(0)
%assign _d (_d + 1)
%endrep
    R4_V_MOV_B32_LIT     5, DSV41_NEG_INF           ; v5 = mx
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; v6 = den

    ; Committed window: lo = min(pos0, max(floor_pos, pos0 > window ? pos0 - window : 0))
    ;                   nw = pos0 - lo; total_keys = nw + n_tok (bidirectional block)
    R4_S_CMP_GT_U32      16, 18                     ; pos0 > window?
    R4_S_CBRANCH_SCC0    .lo_zero
    R4_S_SUB_CO_U32      34, 16, 18                 ; pos0 - window
    R4_S_BRANCH          .lo_floor
.lo_zero:
    R4_S_MOV_B32         34, R_IMM(0)
.lo_floor:
    R4_S_MAX_U32         34, 34, 20                 ; max(lo, floor_pos)
    R4_S_MIN_U32         34, 34, 16                 ; clamp <= pos0
    R4_S_SUB_CO_U32      35, 16, 34                 ; s35 = nw = pos0 - lo
    R4_S_ADD_CO_U32      37, 35, 17                 ; s37 = total_keys = nw + n_tok

    ; Power-of-two ring_cap mask: s40 = (pow2 ? ring_cap - 1 : 0)
    R4_S_SUB_CO_U32      40, 19, R_IMM(1)
    R4_S_AND_B32         41, 19, 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pow2_ok
    R4_S_MOV_B32         40, R_IMM(0)
.pow2_ok:
    R4_S_WAIT_LOADCNT    0                          ; Q[0..15] ready

    ; --- Key Loop: t = sg; t < nw + n_tok; t += 4 ---
    R4_S_MOV_B32         42, 28                     ; s42 = t = sg (0..3)
.key_lp:
    R4_S_CMP_LT_U32      42, 37
    R4_S_CBRANCH_SCC0    .key_done

    R4_S_CMP_LT_U32      42, 35                     ; t < nw?
    R4_S_CBRANCH_SCC0    .key_blk

    ; Committed window key: slot = (lo + t) % ring_cap
    R4_S_ADD_CO_U32      43, 34, 42
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    .win_pow2
.win_mod_lp:
    R4_S_CMP_LT_U32      43, 19
    R4_S_CBRANCH_SCC1    .win_ptr
    R4_S_SUB_CO_U32      43, 43, 19
    R4_S_BRANCH          .win_mod_lp
.win_pow2:
    R4_S_AND_B32         43, 43, 40
.win_ptr:
    ADD_PTR_SHL          44, 8, 43, 10, 22          ; s[44:45] = win_ring + slot*1024
    R4_S_BRANCH          .key_load

.key_blk:
    ; Block key: j = t - nw -> blk_kv[j]
    R4_S_SUB_CO_U32      43, 42, 35
    ADD_PTR_SHL          44, 10, 43, 10, 22         ; s[44:45] = blk_kv + j*1024

.key_load:
    R4_GLOBAL_LOAD_B128  7,  4, 44, 0
    R4_GLOBAL_LOAD_B128  11, 4, 44, 16
    R4_S_WAIT_LOADCNT    0

    DSV41_UNPACK_BF16X2  48, 49, 7
    DSV41_UNPACK_BF16X2  50, 51, 8
    DSV41_UNPACK_BF16X2  52, 53, 9
    DSV41_UNPACK_BF16X2  54, 55, 10
    DSV41_UNPACK_BF16X2  56, 57, 11
    DSV41_UNPACK_BF16X2  58, 59, 12
    DSV41_UNPACK_BF16X2  60, 61, 13
    DSV41_UNPACK_BF16X2  62, 63, 14

    ; 512-dim Q.K dot product
    R4_V_MUL_F32_E32     7, R_VSRC(16), 48
%assign _d 1
%rep 15
    R4_V_FMAC_F32_E32    7, R_VSRC(16 + _d), (48 + _d)
%assign _d (_d + 1)
%endrep
    R4_WAVE32_SUM_F32    7, 8
    R4_V_READFIRSTLANE_B32 46, 7
    R4_V_MOV_B32_E32     7, 46
    R4_V_MUL_F32_E32     7, 22, 7                   ; s = dot * scale

    ; NaN-proof online softmax update
    R4_V_MAX_NUM_F32_E32 8, R_VSRC(5), 7            ; nm = max(mx, s)
    R4_V_SUB_F32_E32     9, R_VSRC(5), 8            ; mx - nm
    R4_V_MUL_F32_LIT     9, DSV41_LOG2_E, 9
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_CMP_EQ_F32_E32  R_IMM(0), 6                ; den == 0?
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 10           ; corr

    R4_V_SUB_F32_E32     10, R_VSRC(7), 8           ; s - nm
    R4_V_MUL_F32_LIT     10, DSV41_LOG2_E, 10
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; p

    R4_V_MUL_F32_E32     6, R_VSRC(6), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10           ; den = den * corr + p
    R4_V_MOV_B32_E32     5, R_VSRC(8)               ; mx = nm

%assign _d 0
%rep 16
    R4_V_MUL_F32_E32     (32 + _d), R_VSRC(32 + _d), 9
    R4_V_FMAC_F32_E32    (32 + _d), R_VSRC(10), (48 + _d)
%assign _d (_d + 1)
%endrep

    R4_S_ADD_CO_U32      42, 42, R_IMM(4)
    R4_S_BRANCH          .key_lp

.key_done:
    ; Spill per-wave partials to LDS
    R4_S_LSHL_B32        43, 28, R_IMM(11)          ; sg * 2048
    R4_V_ADD_NC_U32_E32  7, 43, 3                   ; sg*2048 + lane*64
%assign _d 0
%rep 16
    R4_DS_STORE_B32      7, (32 + _d), (_d * 4)
%assign _d (_d + 1)
%endrep
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .spill_md_skip
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 2
    R4_DS_STORE_B32      8, 5, 8192
    R4_DS_STORE_B32      8, 6, 8208
.spill_md_skip:
    R4_S_MOV_B32         S_EXEC_LO, 44
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .merge_w0
    R4_S_ENDPGM

.merge_w0:
    ; Load sink[h] -> s45
    R4_S_LSHL_B32        43, 30, R_IMM(2)
    R4_S_ADD_CO_U32      46, 12, 43
    R4_S_ADD_CO_CI_U32   47, 13, R_IMM(0)
    R4_S_LOAD_B32        45, 46, 0
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_DS_LOAD_B32       7,  15, 8192
    R4_DS_LOAD_B32       8,  15, 8196
    R4_DS_LOAD_B32       9,  15, 8200
    R4_DS_LOAD_B32       10, 15, 8204
    R4_DS_LOAD_B32       11, 15, 8208
    R4_DS_LOAD_B32       12, 15, 8212
    R4_DS_LOAD_B32       13, 15, 8216
    R4_DS_LOAD_B32       14, 15, 8220
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_DSCNT      0

    R4_V_MOV_B32_E32     5, 45                      ; M = sink[h]
    R4_V_MOV_B32_LIT     15, DSV41_NEG_INF
%assign _g 0
%rep 4
    R4_V_CMP_LT_F32_E32  R_IMM(0), (11 + _g)
    R4_V_CNDMASK_B32_E32 16, R_VSRC(15), (7 + _g)
    R4_V_MAX_NUM_F32_E32 5, R_VSRC(5), 16
%assign _g (_g + 1)
%endrep

    R4_V_SUB_F32_E32     6, 45, 5                   ; sk - M
    R4_V_MUL_F32_LIT     6, DSV41_LOG2_E, 6
    R4_V_EXP_F32_E32     6, R_VSRC(6)               ; total = exp(sk - M)

    R4_V_MOV_B32_E32     15, R_IMM(0)
%assign _g 0
%rep 4
    R4_V_SUB_F32_E32     (16 + _g), R_VSRC(7 + _g), 5
    R4_V_MUL_F32_LIT     (16 + _g), DSV41_LOG2_E, (16 + _g)
    R4_V_EXP_F32_E32     (16 + _g), R_VSRC(16 + _g)
    R4_V_CMP_LT_F32_E32  R_IMM(0), (11 + _g)
    R4_V_CNDMASK_B32_E32 (16 + _g), R_IMM(0), (16 + _g)
    R4_V_FMAC_F32_E32    6, R_VSRC(11 + _g), (16 + _g)
%assign _g (_g + 1)
%endrep

    R4_RCP_NR_F32        7, 6, 8
    R4_V_CMP_LT_F32_E32  R_IMM(0), 6
    R4_V_CNDMASK_B32_E32 6, R_IMM(0), 7             ; inv_total

%assign _d 0
%rep 16
    R4_V_MUL_F32_E32     (32 + _d), R_VSRC(32 + _d), 16
%assign _d (_d + 1)
%endrep
%assign _g 1
%rep 3
%assign _d 0
%rep 16
    R4_DS_LOAD_B32       (48 + _d), 3, (_g * 2048 + _d * 4)
%assign _d (_d + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _d 0
%rep 16
    R4_V_FMAC_F32_E32    (32 + _d), R_VSRC(16 + _g), (48 + _d)
%assign _d (_d + 1)
%endrep
%assign _g (_g + 1)
%endrep
%assign _d 0
%rep 16
    R4_V_MUL_F32_E32     (32 + _d), R_VSRC(32 + _d), 6
%assign _d (_d + 1)
%endrep

    ; Inverse tail-64 RoPE on dims 448..511 (lanes 28..31) at pos = pos0 + tok
    R4_V_CMP_LE_U32_E32  R_IMM(28), 1
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .unrope_skip
    R4_V_ADD_NC_U32_LIT  7, 0xFFFFFFE4, 1           ; lane - 28
    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 7
    R4_GLOBAL_LOAD_B128  48, 7, 14, 0
    R4_GLOBAL_LOAD_B128  52, 7, 14, 16
    R4_V_CVT_F32_U32_E32 15, 31                     ; float(pos)
    R4_S_WAIT_LOADCNT    0

%assign _p 0
%rep 8
    R4_V_MUL_F32_E32     7, R_VSRC(15), (48 + _p)
    DSV41_SINCOS_F32     8, 9, 7, 10, 11
    R4_V_MUL_F32_E32     10, R_VSRC(32 + 2*_p), 8
    R4_V_FMAC_F32_E32    10, R_VSRC(32 + 2*_p + 1), 9
    R4_V_MUL_F32_E32     11, R_VSRC(32 + 2*_p + 1), 8
    R4_V_MUL_F32_E32     12, R_VSRC(32 + 2*_p), 9
    R4_V_SUB_F32_E32     11, R_VSRC(11), 12
    R4_V_MOV_B32_E32     (32 + 2*_p), R_VSRC(10)
    R4_V_MOV_B32_E32     (32 + 2*_p + 1), R_VSRC(11)
%assign _p (_p + 1)
%endrep

.unrope_skip:
    R4_S_MOV_B32         S_EXEC_LO, 44

    ; Store output: flat [B,64,512] or grouped [8,B,4096]
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .out_flat
    R4_S_LSHR_B32        43, 30, R_IMM(3)           ; grp = h >> 3
    R4_S_AND_B32         44, 30, R_IMM(7)           ; lh  = h & 7
    R4_S_MUL_I32         43, 43, 17                 ; grp * n_tok
    R4_S_ADD_CO_U32      43, 43, 29                 ; grp * n_tok + tok
    R4_S_LSHL_B32        43, 43, R_IMM(3)
    R4_S_ADD_CO_U32      43, 43, 44
    R4_S_BRANCH          .out_store
.out_flat:
    R4_S_MOV_B32         43, 2
.out_store:
    ADD_PTR_SHL          46, 4, 43, 11, 21
    R4_GLOBAL_STORE_B128 3, 32, 46, 0
    R4_GLOBAL_STORE_B128 3, 36, 46, 16
    R4_GLOBAL_STORE_B128 3, 40, 46, 32
    R4_GLOBAL_STORE_B128 3, 44, 46, 48
    R4_S_ENDPGM
