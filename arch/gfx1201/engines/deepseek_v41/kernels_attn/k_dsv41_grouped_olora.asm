; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/kernels_attn/k_dsv41_grouped_olora.asm
; DeepSeek-V4.1-Flash Grouped o_lora (o_groups=8, group_in=4096, o_lora=1024)
; Layout Bridge and Dense Grouped Contraction Kernel.
;
; Kernarg (64B):
;   +0x00: u64 dst         ; m0: f32[8, n_tok, 4096] | m1/m2: f32[n_tok, 8192]
;   +0x08: u64 src         ; m0: f32[n_tok, 64, 512] | m1: f32[8, n_tok, 1024]
;                          ; m2: f32[n_tok, 64, 512] (src_grouped=0) or f32[8, n_tok, 4096] (src_grouped=1)
;   +0x10: u64 w_oa        ; m2 only: f32[8, 1024, 4096] (NULL for m0/m1)
;   +0x18: u32 n_tok       ; tokens in batch (>= 1)
;   +0x1C: u32 mode        ; 0=repack heads->grouped, 1=interleave grouped->flat, 2=dense grouped wo_a
;   +0x20: u32 src_grouped ; m2 only: 0=[n_tok,8,4096], 1=[8,n_tok,4096]
;   +0x24: u32 o_groups    ; 8
;   +0x28: u32 group_in    ; 4096
;   +0x2C: u32 o_lora_rank ; 1024
;   +0x30..0x3F: reserved
;
; Launch:
;   mode 0: block_x=256, grid_x=(n_tok * 8) * 256, lds=0
;   mode 1: block_x=256, grid_x=(n_tok * 8) * 256, lds=0
;   mode 2: block_x=256, grid_x=(n_tok * 8 * (o_lora_rank / 8)) * 256, lds=0
; VGPRs: 32 (v0..v31)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_attn_isa.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 32, 0, 0x80
times (256 - 64) db 0

; 64-bit add: s[dst:dst+1] = s[base:base+1] + (u64(s_a) * u64(s_b))
%macro ADD_PTR_MUL 4                                ; s_dst, s_base, s_a, s_b (clobbers s44, s45)
    R4_S_MUL_I32         44, %3, %4
    R4_S_MUL_HI_U32      45, %3, %4
    R4_S_ADD_CO_U32      %1, %2, 44
    R4_S_ADD_CO_CI_U32   (%1 + 1), (%2 + 1), 45
%endmacro

    ; --- Load 64B kernarg ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=dst, s[6:7]=src, s[8:9]=w_oa, s10=n_tok, s11=mode
    R4_S_LOAD_B128       12, 0, 32                  ; s12=src_grouped, s13=o_groups, s14=group_in, s15=o_lora_rank
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      11, R_IMM(0)
    R4_S_CBRANCH_SCC1    .mode0
    R4_S_CMP_EQ_U32      11, R_IMM(1)
    R4_S_CBRANCH_SCC1    .mode1
    R4_S_BRANCH          .mode2

; ============================================================================
; MODE 0: Repack [n_tok, 8, 4096] -> [8, n_tok, 4096]
;   tgid = tok * 8 + g; 256 threads copy 4096 floats (4 x b128 = 16 floats/thr)
; ============================================================================
.mode0:
    R4_S_LSHR_B32        16, 2, R_IMM(3)            ; s16 = tok = tgid >> 3
    R4_S_AND_B32         17, 2, R_IMM(7)            ; s17 = g   = tgid & 7
    ; src_off = (tok * 8 + g) * 4096 * 4 = tgid * 16384
    R4_S_MOV_B32_LIT     18, 16384
    ADD_PTR_MUL          20, 6, 2, 18               ; s[20:21] = src_ptr
    ; dst_off = (g * n_tok + tok) * 16384
    R4_S_MUL_I32         19, 17, 10                 ; g * n_tok
    R4_S_ADD_CO_U32      19, 19, 16                 ; g * n_tok + tok
    ADD_PTR_MUL          22, 4, 19, 18              ; s[22:23] = dst_ptr

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (0..4080)
    R4_S_MOV_B32_LIT     24, 4096
    R4_S_MOV_B32         25, R_IMM(4)               ; 4 chunks of 4096 bytes
.m0_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 20, 0
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B128 1, 4, 22, 0
    R4_S_ADD_CO_U32      20, 20, 24
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 24
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m0_lp
    R4_S_ENDPGM

; ============================================================================
; MODE 1: Interleave [8, n_tok, 1024] -> [n_tok, 8192]
;   tgid = tok * 8 + g; 256 threads copy 1024 floats (1 x b128 = 4 floats/thr)
; ============================================================================
.mode1:
    R4_S_LSHR_B32        16, 2, R_IMM(3)            ; tok
    R4_S_AND_B32         17, 2, R_IMM(7)            ; g
    R4_S_MOV_B32_LIT     18, 4096                   ; 1024 * 4 bytes
    ; src_off = (g * n_tok + tok) * 4096
    R4_S_MUL_I32         19, 17, 10
    R4_S_ADD_CO_U32      19, 19, 16
    ADD_PTR_MUL          20, 6, 19, 18              ; src_ptr
    ; dst_off = (tok * 8 + g) * 4096 = tgid * 4096
    ADD_PTR_MUL          22, 4, 2, 18               ; dst_ptr
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; tid * 16
    R4_GLOBAL_LOAD_B128  4, 1, 20, 0
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B128 1, 4, 22, 0
    R4_S_ENDPGM

; ============================================================================
; MODE 2: Dense Grouped wo_a Contraction
;   dst[tok, g*1024 + r] = dot(src[tok, g, 0..4095], w_oa[g, r, 0..4095])
;   grid_wgs = n_tok * 8 * (o_lora_rank / 8); block_x = 256 (8 waves = 8 rows)
;   tgid = (tok * 8 + g) * (o_lora_rank / 8) + r_blk
; ============================================================================
.mode2:
    R4_S_LSHR_B32        16, 15, R_IMM(3)           ; s16 = blocks_per_grp = o_lora_rank >> 3 (128)
    ; Decode r_blk = tgid % blocks_per_grp, tg_grp = tgid / blocks_per_grp (pow2 fast path)
    R4_S_SUB_CO_U32      17, 16, R_IMM(1)           ; blocks_per_grp - 1 (127)
    R4_S_AND_B32         18, 2, 17                  ; s18 = r_blk (0..127)
    ; Compute log2 shift for pow2 blocks_per_grp (128 -> shift 7, general loop for other sizes)
    R4_S_MOV_B32         19, R_IMM(0)               ; s19 = tg_grp = tok * 8 + g
    R4_S_MOV_B32         20, 2
.m2_div:
    R4_S_CMP_LT_U32      20, 16
    R4_S_CBRANCH_SCC1    .m2_div_done
    R4_S_SUB_CO_U32      20, 20, 16
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_BRANCH          .m2_div
.m2_div_done:
    R4_S_MOV_B32         18, 20                     ; s18 = r_blk
    R4_S_LSHR_B32        21, 19, R_IMM(3)           ; s21 = tok = tg_grp >> 3
    R4_S_AND_B32         22, 19, R_IMM(7)           ; s22 = g   = tg_grp & 7

    ; wave = tid >> 5 (0..7), lane = tid & 31 (0..31)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave
    R4_V_READFIRSTLANE_B32 23, 2                    ; s23 = wave (uniform per wave32)
    R4_S_LSHL_B32        24, 18, R_IMM(3)           ; r_blk * 8
    R4_S_ADD_CO_U32      24, 24, 23                 ; s24 = r = r_blk*8 + wave (0..1023)

    ; Compute x_ptr = src + (src_grouped ? (g*n_tok + tok) : (tok*8 + g)) * group_in * 4
    R4_S_LSHL_B32        25, 14, R_IMM(2)           ; s25 = group_in_bytes (16384)
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m2_src_flat
    R4_S_MUL_I32         26, 22, 10                 ; g * n_tok
    R4_S_ADD_CO_U32      26, 26, 21                 ; + tok
    R4_S_BRANCH          .m2_src_ptr
.m2_src_flat:
    R4_S_MOV_B32         26, 19                     ; tok * 8 + g
.m2_src_ptr:
    ADD_PTR_MUL          28, 6, 26, 25              ; s[28:29] = x_ptr

    ; Compute w_ptr = w_oa + (g * o_lora_rank + r) * group_in_bytes
    R4_S_MUL_I32         26, 22, 15                 ; g * o_lora_rank
    R4_S_ADD_CO_U32      26, 26, 24                 ; g * o_lora_rank + r
    ADD_PTR_MUL          30, 8, 26, 25              ; s[30:31] = w_ptr

    ; Dot product over group_in (4096): 32 lanes * 4 floats = 128 floats (512B) per iter
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; v3 = lane * 16 (0..496)
    R4_V_MOV_B32_E32     12, R_IMM(0)               ; v12 = acc = 0.0f
    R4_S_LSHR_B32        32, 14, R_IMM(7)           ; s32 = iters = group_in / 128 (32)
    R4_S_MOV_B32_LIT     33, 512                    ; step = 512 bytes
.m2_k_lp:
    R4_GLOBAL_LOAD_B128  4, 3, 28, 0                ; x[0..3]
    R4_GLOBAL_LOAD_B128  8, 3, 30, 0                ; w[0..3]
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    12, R_VSRC(4), 8
    R4_V_FMAC_F32_E32    12, R_VSRC(5), 9
    R4_V_FMAC_F32_E32    12, R_VSRC(6), 10
    R4_V_FMAC_F32_E32    12, R_VSRC(7), 11
    R4_S_ADD_CO_U32      28, 28, 33
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 33
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_SUB_CO_U32      32, 32, R_IMM(1)
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m2_k_lp

    ; Reduce across Wave32 -> lane 0 writes dst[tok, g*o_lora_rank + r]
    R4_WAVE32_SUM_F32    12, 13
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 34, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m2_done
    ; out_idx = (tok * 8 + g) * o_lora_rank + r
    R4_S_MUL_I32         26, 19, 15
    R4_S_ADD_CO_U32      26, 26, 24
    R4_S_MOV_B32         35, R_IMM(4)
    ADD_PTR_MUL          36, 4, 26, 35              ; s[36:37] = &dst[out_idx]
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_GLOBAL_STORE_B32  3, 12, 36, 0
.m2_done:
    R4_S_ENDPGM
