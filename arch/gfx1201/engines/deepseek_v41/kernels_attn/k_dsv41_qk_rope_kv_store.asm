; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/kernels_attn/k_dsv41_qk_rope_kv_store.asm
; DeepSeek-V4.1-Flash Q/K RMSNorm (eps=1e-20), Tail-64 YaRN/Plain RoPE,
; Sliding-Window-128 Ring Store (bf16), and KV Source Compression (ratio 1 & 2).
;
; Kernarg (128B):
;   +0x00: u64 Q_out          ; f32[n_tok,64,512] (m0) | idx_q_out f32[n_tok,32,128] (m1) | qr_out f32[n_tok,1280] (m2)
;   +0x08: u64 Q_in           ; f32[n_tok,64,512] (m0) | idx_q_in  f32[n_tok,32,128] (m1) | qr_in  f32[n_tok,1280] (m2)
;   +0x10: u64 KV_in          ; f32[n_tok,512] (m0) | idx_k_in f32[n_emit,128] (m1, NULL if non-owner)
;   +0x18: u64 kv_norm        ; f32[512] (m0) | idx_k_norm f32[128] (m1) | q_norm f32[1280] (m2)
;   +0x20: u64 win_ring       ; bf16[ring_cap,512] (m0) | idx_k_cache bf16[max_comp,128] (m1)
;   +0x28: u64 freqs          ; f32[32] inv_freqs (plain theta=10000 or YaRN theta=160000 factor=16 orig=65536)
;   +0x30: u64 comp_kv_in     ; f32[n_tok,512] (m0, KV sources [2,8,14,20])
;   +0x38: u64 comp_gate_in   ; f32[n_tok,512] (m0, ratio==2 KV sources [2,8,14])
;   +0x40: u64 comp_norm      ; f32[512] (m0, KV sources)
;   +0x48: u64 pend_kv        ; f32[512] (m0, ratio==2 pending even token)
;   +0x50: u64 pend_gate      ; f32[512] (m0, ratio==2 pending even token)
;   +0x58: u64 latent_out     ; f32[n_emit,512] (m0, unrotated latent for idx_wk, NULL ok)
;   +0x60: u64 comp_kv_cache  ; bf16[max_comp,512] (m0, shared compressed KV cache)
;   +0x68: u32 pos0           ; starting sequence position
;   +0x6C: u32 n_tok          ; tokens in batch (>= 1)
;   +0x70: u32 ring_cap       ; sliding-window ring capacity (e.g. 128)
;   +0x74: u32 compress_ratio ; 0=window-only/non-src, 1=L20 KV src, 2=L2/8/14 KV src
;   +0x78: u32 mode           ; 0=Q+KV+compress, 1=idx_q+idx_k, 2=q_lora RMSNorm (1280)
;   +0x7C: f32 eps            ; RMSNorm eps (1e-20f = 0x1E3CE508)
;
; Launch:
;   mode 0: block_x=256, grid_x=(65*n_tok + (compress_ratio>0 ? 1 : 0))*256, lds=64
;   mode 1: block_x=64,  grid_x=(32*n_tok + n_emit)*64, lds=64
;   mode 2: block_x=256, grid_x=n_tok*256, lds=64
; VGPRs: 32 (v0..v31)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_attn_isa.inc"

RDNA4_KERNEL_DESC 256, 128, 64, 32, 0, 0x80
times (256 - 64) db 0

; Macro: 256-thread RMSNorm on pair (v4, v5) with norm weights (v6, v7), D=512, eps in s35.
; Uses v1=lane, v2=wave, v8..v11 scratch, LDS[0..35]. Result written back to (v4, v5).
%macro RMSNORM_512_PAIR 0
    R4_V_MUL_F32_E32     8, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    8, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    8, 9
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 48, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%st_skip
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 2
    R4_DS_STORE_B32      9, 8, 0
    R4_S_WAIT_DSCNT      0
%%st_skip:
    R4_S_MOV_B32         S_EXEC_LO, 48
    R4_S_BARRIER
    ; Wave 0 lanes 0..7 sum 8 wave partials via 3 DPP steps
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_S_AND_SAVEEXEC_B32 48, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%w0_skip
    R4_V_AND_B32_E32     9, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    R4_DS_LOAD_B32       8, 9, 0
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_DPP     8, 8, 8, 0x00B1            ; xor 1
    R4_V_ADD_F32_DPP     8, 8, 8, 0x004E            ; xor 2
    R4_V_ADD_F32_DPP     8, 8, 8, 0x0164            ; xor 4
    R4_V_MUL_F32_LIT     8, DSV41_INV_512, 8
    R4_V_ADD_F32_E32     8, 35, 8                   ; + eps
    R4_V_RSQ_F32_E32     8, R_VSRC(8)
    R4_V_MOV_B32_E32     9, R_IMM(32)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 49, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%inv_skip
    R4_DS_STORE_B32      9, 8, 0
    R4_S_WAIT_DSCNT      0
%%inv_skip:
    R4_S_MOV_B32         S_EXEC_LO, 49
%%w0_skip:
    R4_S_MOV_B32         S_EXEC_LO, 48
    R4_S_BARRIER
    R4_V_MOV_B32_E32     9, R_IMM(32)
    R4_DS_LOAD_B32       8, 9, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_V_MUL_F32_E32     5, R_VSRC(5), 8
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7
%endmacro

; Note: for tail_wave 7 (D=512, dims 448..511) or wave 1 (D=128, dims 64..127),
; pair index p IS v1 (lane 0..31). Scalar pos in %2, freqs ptr in s[14:15].
%macro TAIL_ROPE_FWD_LANE 2                         ; tail_wave_id, s_pos
    R4_V_CMP_EQ_U32_E32  R_IMM(%1), 2               ; vcc = (wave == tail_wave_id)
    R4_S_AND_SAVEEXEC_B32 48, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%rope_skip
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 1             ; p * 4
    R4_GLOBAL_LOAD_B32   8, 8, 14, 0                ; freqs[p]
    R4_V_CVT_F32_U32_E32 9, %2                      ; float(pos)
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     8, R_VSRC(9), 8            ; theta = float(pos) * freqs[p]
    DSV41_SINCOS_F32     9, 10, 8, 11, 18           ; v9=cos, v10=sin
    ; o0 = x0 * cos - x1 * sin, o1 = x0 * sin + x1 * cos
    R4_V_MUL_F32_E32     11, R_VSRC(4), 9           ; x0 * cos
    R4_V_MUL_F32_E32     18, R_VSRC(5), 10          ; x1 * sin
    R4_V_SUB_F32_E32     11, R_VSRC(11), 18         ; o0
    R4_V_MUL_F32_E32     18, R_VSRC(4), 10          ; x0 * sin
    R4_V_FMAC_F32_E32    18, R_VSRC(5), 9           ; o1
    R4_V_MOV_B32_E32     4, R_VSRC(11)
    R4_V_MOV_B32_E32     5, R_VSRC(18)
%%rope_skip:
    R4_S_MOV_B32         S_EXEC_LO, 48
%endmacro

; Macro: 64-bit pointer offset add: (s_dst_lo:hi) = (s_base_lo:hi) + (u64(s_idx) << shift)
; Uses s50, s51 as temporaries. shift in 1..31.
%macro ADD_PTR_SHL 5                                ; s_dst, s_base, s_idx, shift, 32_minus_shift
    R4_S_LSHL_B32        50, %3, R_IMM(%4)
    R4_S_LSHR_B32        51, %3, R_IMM(%5)
    R4_S_ADD_CO_U32      %1, %2, 50
    R4_S_ADD_CO_CI_U32   (%1 + 1), (%2 + 1), 51
%endmacro

    ; --- Load all 128B kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=Q_out, s[6:7]=Q_in, s[8:9]=KV_in, s[10:11]=kv_norm
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=win_ring, s[14:15]=freqs, s[16:17]=comp_kv, s[18:19]=comp_gate
    R4_S_LOAD_B256       20, 0, 64                  ; s[20:21]=comp_norm, s[22:23]=pend_kv, s[24:25]=pend_gate, s[26:27]=latent_out
    R4_S_LOAD_B256       28, 0, 96                  ; s[28:29]=comp_cache, s30=pos0, s31=n_tok, s32=ring_cap, s33=ratio, s34=mode, s35=eps
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave (0..7)
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0             ; v3 = tid * 8 (f32 pair byte offset)
    R4_S_WAIT_KMCNT      0

    ; Dispatch by mode (0, 1, 2)
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .mode0
    R4_S_CMP_EQ_U32      34, R_IMM(1)
    R4_S_CBRANCH_SCC1    .mode1
    R4_S_BRANCH          .mode2

; ============================================================================
; MODE 0: Q tail-RoPE (WGs 0..64*n_tok-1) | KV ring (64*n_tok..65*n_tok-1) |
;         KV source compressor (WG 65*n_tok)
; ============================================================================
.mode0:
    R4_S_LSHL_B32        36, 31, R_IMM(6)           ; s36 = 64 * n_tok
    R4_S_CMP_LT_U32      2, 36
    R4_S_CBRANCH_SCC0    .m0_not_q

    ; --- Q head tail-RoPE: tok = tgid >> 6, pos = pos0 + tok ---
    R4_S_LSHR_B32        37, 2, R_IMM(6)            ; tok
    R4_S_ADD_CO_U32      38, 30, 37                 ; s38 = pos
    ; byte offset = tgid * 2048 = tgid << 11
    ADD_PTR_SHL          40, 6, 2, 11, 21           ; s[40:41] = Q_in + tgid*2048
    ADD_PTR_SHL          42, 4, 2, 11, 21           ; s[42:43] = Q_out + tgid*2048
    R4_GLOBAL_LOAD_B64   4, 3, 40, 0
    R4_S_WAIT_LOADCNT    0
    TAIL_ROPE_FWD_LANE   7, 38
    R4_GLOBAL_STORE_B64  3, 4, 42, 0
    R4_S_ENDPGM

.m0_not_q:
    R4_S_ADD_CO_U32      37, 36, 31                 ; s37 = 65 * n_tok
    R4_S_CMP_LT_U32      2, 37
    R4_S_CBRANCH_SCC0    .m0_compress

    ; --- KV window RMSNorm + tail-RoPE + bf16 ring store ---
    R4_S_SUB_CO_U32      37, 2, 36                  ; tok = tgid - 64*n_tok
    R4_S_ADD_CO_U32      38, 30, 37                 ; s38 = pos = pos0 + tok
    ADD_PTR_SHL          40, 8, 37, 11, 21          ; s[40:41] = KV_in + tok*2048
    R4_GLOBAL_LOAD_B64   4, 3, 40, 0                ; (kv0, kv1)
    R4_GLOBAL_LOAD_B64   6, 3, 10, 0                ; (w0, w1)
    R4_S_WAIT_LOADCNT    0
    RMSNORM_512_PAIR
    TAIL_ROPE_FWD_LANE   7, 38

    ; slot = pos % ring_cap (fast path for power-of-2 ring_cap)
    R4_S_SUB_CO_U32      39, 32, R_IMM(1)           ; ring_cap - 1
    R4_S_AND_B32         40, 32, 39
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m0_mod_slow
    R4_S_AND_B32         39, 38, 39                 ; slot = pos & (ring_cap - 1)
    R4_S_BRANCH          .m0_mod_done
.m0_mod_slow:
    ; Restoring modulo for non-pow2 ring_cap: s39 = s38 % s32
    R4_S_MOV_B32         39, 38
.m0_mod_lp:
    R4_S_CMP_LT_U32      39, 32
    R4_S_CBRANCH_SCC1    .m0_mod_done
    R4_S_SUB_CO_U32      39, 39, 32
    R4_S_BRANCH          .m0_mod_lp
.m0_mod_done:
    ; win_ring dst = win_ring + slot * 1024 (slot << 10)
    ADD_PTR_SHL          42, 12, 39, 10, 22         ; s[42:43] = win_ring + slot*1024
    DSV41_PACK_BF16X2    10, 4, 5, 11, 18
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 0            ; tid * 4
    R4_GLOBAL_STORE_B32  11, 10, 42, 0
    R4_S_ENDPGM

    ; --- KV Source Compressor (WG 65*n_tok, sequential over t=0..n_tok-1) ---
.m0_compress:
    R4_S_CMP_EQ_U32      33, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m0_comp_go
    R4_S_ENDPGM
.m0_comp_go:
    R4_S_MOV_B32         36, R_IMM(0)               ; s36 = t (0..n_tok-1)
    R4_S_MOV_B32         37, R_IMM(0)               ; s37 = emit_idx
    ; Load comp_norm once into v6, v7
    R4_GLOBAL_LOAD_B64   6, 3, 20, 0
    R4_S_WAIT_LOADCNT    0

.m0_comp_lp:
    R4_S_CMP_LT_U32      36, 31
    R4_S_CBRANCH_SCC1    .m0_comp_body
    R4_S_ENDPGM
.m0_comp_body:
    R4_S_ADD_CO_U32      38, 30, 36                 ; s38 = pos = pos0 + t
    ADD_PTR_SHL          40, 16, 36, 11, 21         ; s[40:41] = comp_kv_in + t*2048
    R4_S_CMP_EQ_U32      33, R_IMM(1)
    R4_S_CBRANCH_SCC1    .m0_comp_r1

    ; --- compress_ratio == 2 (L2, L8, L14) ---
    ADD_PTR_SHL          42, 18, 36, 11, 21         ; s[42:43] = comp_gate_in + t*2048
    R4_S_AND_B32         39, 38, R_IMM(1)
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m0_comp_r2_odd

    ; Even token: save comp_kv_in -> pend_kv, comp_gate_in -> pend_gate
    R4_GLOBAL_LOAD_B64   4, 3, 40, 0
    R4_GLOBAL_LOAD_B64   12, 3, 42, 0
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B64  3, 4, 22, 0
    R4_GLOBAL_STORE_B64  3, 12, 24, 0
    R4_S_WAIT_STORECNT   0
    R4_S_BARRIER
    R4_S_ADD_CO_U32      36, 36, R_IMM(1)
    R4_S_BRANCH          .m0_comp_lp

.m0_comp_r2_odd:
    ; Odd token: softmax pool (pend, curr) in f32
    R4_GLOBAL_LOAD_B64   12, 3, 22, 0               ; (kv0_a, kv0_b) = pend_kv
    R4_GLOBAL_LOAD_B64   14, 3, 24, 0               ; (g0_a, g0_b)   = pend_gate
    R4_GLOBAL_LOAD_B64   4,  3, 40, 0               ; (kv1_a, kv1_b) = curr_kv
    R4_GLOBAL_LOAD_B64   16, 3, 42, 0               ; (g1_a, g1_b)   = curr_gate
    R4_S_WAIT_LOADCNT    0
    ; Channel a: v12=kv0, v4=kv1, v14=g0, v16=g1 -> result in v4
    R4_V_MAX_NUM_F32_E32 19, R_VSRC(14), 16         ; m
    R4_V_SUB_F32_E32     20, R_VSRC(14), 19         ; g0 - m
    R4_V_MUL_F32_LIT     20, DSV41_LOG2_E, 20
    R4_V_EXP_F32_E32     20, R_VSRC(20)             ; e0
    R4_V_SUB_F32_E32     21, R_VSRC(16), 19         ; g1 - m
    R4_V_MUL_F32_LIT     21, DSV41_LOG2_E, 21
    R4_V_EXP_F32_E32     21, R_VSRC(21)             ; e1
    R4_V_ADD_F32_E32     22, R_VSRC(20), 21         ; sum = e0 + e1
    R4_V_RCP_F32_E32     23, R_VSRC(22)             ; rcp0
    R4_V_MUL_F32_E32     24, R_VSRC(22), 23
    R4_V_SUB_F32_E32     24, R_F2, 24               ; 2 - sum*rcp0
    R4_V_MUL_F32_E32     23, R_VSRC(23), 24         ; rcp (NR refined)
    R4_V_MUL_F32_E32     19, R_VSRC(12), 20         ; kv0 * e0
    R4_V_FMAC_F32_E32    19, R_VSRC(4), 21          ; + kv1 * e1
    R4_V_MUL_F32_E32     4, R_VSRC(19), 23          ; pooled_a
    ; Channel b: v13=kv0, v5=kv1, v15=g0, v17=g1 -> result in v5
    R4_V_MAX_NUM_F32_E32 19, R_VSRC(15), 17
    R4_V_SUB_F32_E32     20, R_VSRC(15), 19
    R4_V_MUL_F32_LIT     20, DSV41_LOG2_E, 20
    R4_V_EXP_F32_E32     20, R_VSRC(20)
    R4_V_SUB_F32_E32     21, R_VSRC(17), 19
    R4_V_MUL_F32_LIT     21, DSV41_LOG2_E, 21
    R4_V_EXP_F32_E32     21, R_VSRC(21)
    R4_V_ADD_F32_E32     22, R_VSRC(20), 21
    R4_V_RCP_F32_E32     23, R_VSRC(22)
    R4_V_MUL_F32_E32     24, R_VSRC(22), 23
    R4_V_SUB_F32_E32     24, R_F2, 24
    R4_V_MUL_F32_E32     23, R_VSRC(23), 24
    R4_V_MUL_F32_E32     19, R_VSRC(13), 20
    R4_V_FMAC_F32_E32    19, R_VSRC(5), 21
    R4_V_MUL_F32_E32     5, R_VSRC(19), 23          ; pooled_b
    ; Group index g = pos >> 1, rope_pos = g * 2 = pos - 1
    R4_S_LSHR_B32        44, 38, R_IMM(1)           ; s44 = g
    R4_S_SUB_CO_U32      45, 38, R_IMM(1)           ; s45 = rope_pos = g * 2
    R4_S_BRANCH          .m0_comp_emit

.m0_comp_r1:
    ; --- compress_ratio == 1 (L20) ---
    R4_GLOBAL_LOAD_B64   4, 3, 40, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         44, 38                     ; s44 = g = pos
    R4_S_MOV_B32         45, 38                     ; s45 = rope_pos = pos

.m0_comp_emit:
    ; RMSNorm(pooled, comp_norm, eps) -> unrotated latent in (v4, v5)
    RMSNORM_512_PAIR
    ; Store unrotated latent_out[emit_idx] if latent_out != NULL
    R4_S_OR_B32          46, 26, 27
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m0_comp_no_lat
    ADD_PTR_SHL          46, 26, 37, 11, 21         ; latent_out + emit_idx*2048
    R4_GLOBAL_STORE_B64  3, 4, 46, 0
.m0_comp_no_lat:
    ; Tail-RoPE at rope_pos = s45 -> bf16 append to comp_kv_cache[g]
    TAIL_ROPE_FWD_LANE   7, 45
    ADD_PTR_SHL          46, 28, 44, 10, 22         ; comp_kv_cache + g*1024
    DSV41_PACK_BF16X2    10, 4, 5, 11, 18
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 0            ; tid * 4
    R4_GLOBAL_STORE_B32  11, 10, 46, 0
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)           ; emit_idx++
    R4_S_ADD_CO_U32      36, 36, R_IMM(1)           ; t++
    R4_S_BRANCH          .m0_comp_lp

; ============================================================================
; MODE 1: Indexer Q tail-RoPE (WGs 0..32*n_tok-1, D=128, block_x=64) |
;         Indexer K RMSNorm + tail-RoPE + bf16 store (WGs 32*n_tok.., owners)
; ============================================================================
.mode1:
    R4_S_LSHL_B32        36, 31, R_IMM(5)           ; s36 = 32 * n_tok
    R4_S_CMP_LT_U32      2, 36
    R4_S_CBRANCH_SCC0    .m1_idx_k

    ; --- Indexer Q head tail-RoPE (dims 64..127 = wave 1) ---
    R4_S_LSHR_B32        37, 2, R_IMM(5)            ; tok
    R4_S_ADD_CO_U32      38, 30, 37                 ; pos = pos0 + tok
    ; byte offset = tgid * 512 (128 floats) = tgid << 9
    ADD_PTR_SHL          40, 6, 2, 9, 23            ; Q_in (idx_q_in) + tgid*512
    ADD_PTR_SHL          42, 4, 2, 9, 23            ; Q_out (idx_q_out) + tgid*512
    R4_GLOBAL_LOAD_B64   4, 3, 40, 0
    R4_S_WAIT_LOADCNT    0
    TAIL_ROPE_FWD_LANE   1, 38
    R4_GLOBAL_STORE_B64  3, 4, 42, 0
    R4_S_ENDPGM

.m1_idx_k:
    ; --- Indexer K RMSNorm (D=128, eps=1e-20) + tail-RoPE at g*r + bf16 store ---
    R4_S_SUB_CO_U32      37, 2, 36                  ; c = emit index (0..n_emit-1)
    ; g = (pos0 / r) + c; r is 1 or 2
    R4_S_CMP_EQ_U32      33, R_IMM(2)
    R4_S_CBRANCH_SCC1    .m1_r2
    R4_S_ADD_CO_U32      44, 30, 37                 ; g = pos0 + c
    R4_S_MOV_B32         45, 44                     ; rope_pos = g
    R4_S_BRANCH          .m1_g_done
.m1_r2:
    R4_S_LSHR_B32        44, 30, R_IMM(1)           ; pos0 >> 1
    R4_S_ADD_CO_U32      44, 44, 37                 ; g = (pos0 >> 1) + c
    R4_S_LSHL_B32        45, 44, R_IMM(1)           ; rope_pos = g * 2
.m1_g_done:
    ADD_PTR_SHL          40, 8, 37, 9, 23           ; idx_k_in + c*512
    R4_GLOBAL_LOAD_B64   4, 3, 40, 0                ; (k0, k1)
    R4_GLOBAL_LOAD_B64   6, 3, 10, 0                ; (w0, w1) = idx_k_norm
    R4_S_WAIT_LOADCNT    0
    ; 2-wave (64-thread) RMSNorm for D=128
    R4_V_MUL_F32_E32     8, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    8, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    8, 9
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 48, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m1_st_skip
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 2
    R4_DS_STORE_B32      9, 8, 0
    R4_S_WAIT_DSCNT      0
.m1_st_skip:
    R4_S_MOV_B32         S_EXEC_LO, 48
    R4_S_BARRIER
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_DS_LOAD_B32       8, 9, 0
    R4_DS_LOAD_B32       10, 9, 4
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     8, R_VSRC(8), 10
    R4_V_MUL_F32_LIT     8, DSV41_INV_128, 8
    R4_V_ADD_F32_E32     8, 35, 8
    R4_V_RSQ_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_V_MUL_F32_E32     5, R_VSRC(5), 8
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7
    ; Tail-RoPE on wave 1 (dims 64..127) at rope_pos = s45
    TAIL_ROPE_FWD_LANE   1, 45
    ; Pack bf16x2 -> idx_k_cache[g] (256 bytes/row = g << 8)
    ADD_PTR_SHL          42, 12, 44, 8, 24          ; idx_k_cache + g*256
    DSV41_PACK_BF16X2    10, 4, 5, 11, 18
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 0            ; tid * 4
    R4_GLOBAL_STORE_B32  11, 10, 42, 0
    R4_S_ENDPGM

; ============================================================================
; MODE 2: q_lora RMSNorm (D=1280, eps=1e-20, block_x=256, 5 elems/thread)
; ============================================================================
.mode2:
    ; tok = tgid; row byte offset = tok * 5120
    R4_S_MOV_B32_LIT     36, 5120
    R4_S_MUL_I32         37, 2, 36
    R4_S_MUL_HI_U32      38, 2, 36
    R4_S_ADD_CO_U32      40, 6, 37                  ; Q_in (qr_in) + tok*5120
    R4_S_ADD_CO_CI_U32   41, 7, 38
    R4_S_ADD_CO_U32      42, 4, 37                  ; Q_out (qr_out) + tok*5120
    R4_S_ADD_CO_CI_U32   43, 5, 38
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; tid * 4

    ; Load 5 elements x[tid + j*256] (v12..v16) and weights w[tid + j*256] (v17..v21)
    ; Stride = 256 * 4 = 1024 bytes (offsets 0..3072 fit 13-bit signed; 5th element uses +4096 base)
    ; Keep offsets <= 3072: base + 0, 1024, 2048, 3072, and (base + 4096) + 0
    R4_S_MOV_B32_LIT     44, 4096
    R4_S_ADD_CO_U32      46, 40, 44
    R4_S_ADD_CO_CI_U32   47, 41, R_IMM(0)
    R4_S_ADD_CO_U32      50, 10, 44
    R4_S_ADD_CO_CI_U32   51, 11, R_IMM(0)
    R4_S_ADD_CO_U32      52, 42, 44
    R4_S_ADD_CO_CI_U32   53, 43, R_IMM(0)

    R4_GLOBAL_LOAD_B32   12, 3, 40, 0
    R4_GLOBAL_LOAD_B32   13, 3, 40, 1024
    R4_GLOBAL_LOAD_B32   14, 3, 40, 2048
    R4_GLOBAL_LOAD_B32   15, 3, 40, 3072
    R4_GLOBAL_LOAD_B32   16, 3, 46, 0
    R4_GLOBAL_LOAD_B32   17, 3, 10, 0
    R4_GLOBAL_LOAD_B32   18, 3, 10, 1024
    R4_GLOBAL_LOAD_B32   19, 3, 10, 2048
    R4_GLOBAL_LOAD_B32   20, 3, 10, 3072
    R4_GLOBAL_LOAD_B32   21, 3, 50, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     8, R_VSRC(12), 12
    R4_V_FMAC_F32_E32    8, R_VSRC(13), 13
    R4_V_FMAC_F32_E32    8, R_VSRC(14), 14
    R4_V_FMAC_F32_E32    8, R_VSRC(15), 15
    R4_V_FMAC_F32_E32    8, R_VSRC(16), 16
    R4_WAVE32_SUM_F32    8, 9
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 48, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m2_st_skip
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 2
    R4_DS_STORE_B32      9, 8, 0
    R4_S_WAIT_DSCNT      0
.m2_st_skip:
    R4_S_MOV_B32         S_EXEC_LO, 48
    R4_S_BARRIER
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_S_AND_SAVEEXEC_B32 48, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m2_w0_skip
    R4_V_AND_B32_E32     9, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    R4_DS_LOAD_B32       8, 9, 0
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_DPP     8, 8, 8, 0x00B1
    R4_V_ADD_F32_DPP     8, 8, 8, 0x004E
    R4_V_ADD_F32_DPP     8, 8, 8, 0x0164
    R4_V_MUL_F32_LIT     8, DSV41_INV_1280, 8
    R4_V_ADD_F32_E32     8, 35, 8
    R4_V_RSQ_F32_E32     8, R_VSRC(8)
    R4_V_MOV_B32_E32     9, R_IMM(32)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 49, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m2_inv_skip
    R4_DS_STORE_B32      9, 8, 0
    R4_S_WAIT_DSCNT      0
.m2_inv_skip:
    R4_S_MOV_B32         S_EXEC_LO, 49
.m2_w0_skip:
    R4_S_MOV_B32         S_EXEC_LO, 48
    R4_S_BARRIER
    R4_V_MOV_B32_E32     9, R_IMM(32)
    R4_DS_LOAD_B32       8, 9, 0
    R4_S_WAIT_DSCNT      0

    R4_V_MUL_F32_E32     12, R_VSRC(12), 8
    R4_V_MUL_F32_E32     12, R_VSRC(12), 17
    R4_V_MUL_F32_E32     13, R_VSRC(13), 8
    R4_V_MUL_F32_E32     13, R_VSRC(13), 18
    R4_V_MUL_F32_E32     14, R_VSRC(14), 8
    R4_V_MUL_F32_E32     14, R_VSRC(14), 19
    R4_V_MUL_F32_E32     15, R_VSRC(15), 8
    R4_V_MUL_F32_E32     15, R_VSRC(15), 20
    R4_V_MUL_F32_E32     16, R_VSRC(16), 8
    R4_V_MUL_F32_E32     16, R_VSRC(16), 21

    R4_GLOBAL_STORE_B32  3, 12, 42, 0
    R4_GLOBAL_STORE_B32  3, 13, 42, 1024
    R4_GLOBAL_STORE_B32  3, 14, 42, 2048
    R4_GLOBAL_STORE_B32  3, 15, 42, 3072
    R4_GLOBAL_STORE_B32  3, 16, 52, 0
    R4_S_ENDPGM
