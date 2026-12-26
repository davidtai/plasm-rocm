; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/kernels_dspark/k_dsv41_dspark_glue.asm
; DeepSeek-V4.1 DSpark MTP Multi-Mode Helper Kernel (block_x=256, lds=256).
;
; Uniform 128B kernarg:
;   +0x00..+0x3F: u64 ptr0..ptr7
;   +0x40: u32 B        +0x44: u32 D        +0x48: u32 param0   +0x4C: u32 param1
;   +0x50: u32 mode     +0x54: u32 flags    +0x58: u32 fparam0  +0x5C: u32 fparam1
;
; Modes:
;   mode=0: Capture target mean(x_hc[B, 4, D], axis=1) -> targets[B, 3*D] at slot=param0 (0..2)
;           grid_x = B * ((D/4 + 255) / 256) * 256; ptr0=targets, ptr1=x_hc
;   mode=1: Batched optional 4-stream collapse + RMSNorm(eps=fparam0)
;           grid_x = B * 256; ptr0=out_norm[B,D], ptr1=out_hout[B,D](opt),
;           ptr2=in_x([B,4,D] if ptr4!=0 else [B,D]), ptr3=norm_w(flags[0]:0=bf16,1=f32),
;           ptr4=cpre[B,4](opt)
;   mode=2: Batched KV-only RMSNorm + tail-64 RoPE + BF16 store (flat or ring)
;           grid_x = B * 256; ptr0=out_bf16, ptr1=kv_in[B,512], ptr2=kv_norm_f32[512],
;           ptr3=freqs[32]; param0=pos0, param1=ring_cap(0=flat), fparam0=eps
;   mode=3: Batched DSpark Router Top-3 (E=128, topk=3, B=1..8)
;           grid_x = ((B+7)/8) * 256; ptr0=topk_ids[B,3], ptr1=topk_w[B,3],
;           ptr2=logits[B,128], ptr3=bias[128](opt); fparam0=route_scale(1.5f)
;   mode=4: Copy D f32s (dst = src, D multiple of 4)
;           grid_x = ((D/4 + 255) / 256) * 256; ptr0=dst, ptr1=src
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_dspark_isa.inc"

RDNA4_KERNEL_DESC 256, 128, 256, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id
    R4_S_LOAD_B256       4,  0, 0                   ; ptr0..ptr3
    R4_S_LOAD_B256       12, 0, 32                  ; ptr4..ptr7
    R4_S_LOAD_B256       20, 0, 64                  ; s20=B, s21=D, s22=p0, s23=p1, s24=mode, s25=flags, s26=fp0, s27=fp1
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 28, 2                    ; s28 = wave (0..7)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .mode0_target_mean
    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC1    .mode1_rms_collapse
    R4_S_CMP_EQ_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC1    .mode2_kv_store
    R4_S_CMP_EQ_U32      24, R_IMM(3)
    R4_S_CBRANCH_SCC1    .mode3_router_top3
    R4_S_CMP_EQ_U32      24, R_IMM(4)
    R4_S_CBRANCH_SCC1    .mode4_copy
    R4_S_ENDPGM

; ============================================================================
; MODE 0: Capture target mean(x_hc[B, 4, D], axis=1) -> targets[B, 3*D]
;   slot = s22 (0, 1, or 2). grid_x = B * n_wg_per_tok * 256.
;   D = 5120 -> n_wg_per_tok = 5 (each thread processes 4 f32s = 16B).
; ============================================================================
.mode0_target_mean:
    ; n_wg_per_tok = ((D >> 2) + 255) >> 8 -> s29
    R4_S_LSHR_B32        29, 21, R_IMM(2)
    R4_S_MOV_B32_LIT     30, 255
    R4_S_ADD_CO_U32      29, 29, 30
    R4_S_LSHR_B32        29, 29, R_IMM(8)

    ; Integer div: b = wg_id / n_wg_per_tok (s30), cwg = wg_id % n_wg_per_tok (s31)
    ; (B <= 8 so simple subtraction loop is <= 8 iters, exact for any D!)
    R4_S_MOV_B32         30, R_IMM(0)
    R4_S_MOV_B32         31, 2
.m0_div:
    R4_S_CMP_GE_U32      31, 29
    R4_S_CBRANCH_SCC0    .m0_div_done
    R4_S_SUB_CO_U32      31, 31, 29
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_BRANCH          .m0_div
.m0_div_done:
    R4_S_CMP_LT_U32      30, 20                     ; b < B?
    R4_S_CBRANCH_SCC0    .exit

    ; col_vec = cwg * 256 + tid -> byte_off v3 = col_vec * 16
    R4_S_LSHL_B32        32, 31, R_IMM(8)
    R4_V_ADD_NC_U32_E32  3, 32, 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3             ; v3 = col * 4 (byte off)
    R4_S_LSHL_B32        33, 21, R_IMM(2)           ; s33 = D * 4 (stream stride)
    R4_V_CMP_GT_U32_E32  33, 3
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit

    ; x_hc[b, 0..3] base pointers
    R4_S_LSHL_B32        34, 33, R_IMM(2)           ; 4 * D * 4
    R4_S_MUL_I32         35, 30, 34                 ; b * 4 * D * 4
    R4_S_ADD_CO_U32      6,  6,  35                 ; x0
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      36, 6,  33                 ; x1
    R4_S_ADD_CO_CI_U32   37, 7,  R_IMM(0)
    R4_S_ADD_CO_U32      38, 36, 33                 ; x2
    R4_S_ADD_CO_CI_U32   39, 37, R_IMM(0)
    R4_S_ADD_CO_U32      40, 38, 33                 ; x3
    R4_S_ADD_CO_CI_U32   41, 39, R_IMM(0)

    R4_GLOBAL_LOAD_B128  8,  3, 6,  0
    R4_GLOBAL_LOAD_B128  12, 3, 36, 0
    R4_GLOBAL_LOAD_B128  16, 3, 38, 0
    R4_GLOBAL_LOAD_B128  20, 3, 40, 0
    R4_S_WAIT_LOADCNT    0

    R4_S_MOV_B32_LIT     42, 0x3E800000             ; 0.25f
%assign _k 0
%rep 4
    R4_V_ADD_F32_E32     (8 + _k), R_VSRC(8 + _k), (12 + _k)
    R4_V_ADD_F32_E32     (16 + _k), R_VSRC(16 + _k), (20 + _k)
    R4_V_ADD_F32_E32     (8 + _k), R_VSRC(8 + _k), (16 + _k)
    R4_V_MUL_F32_E32     (8 + _k), 42, (8 + _k)
%assign _k (_k + 1)
%endrep

    ; dst = targets + (b * 3 + slot) * D * 4
    R4_S_MUL_I32         35, 30, R_IMM(3)
    R4_S_ADD_CO_U32      35, 35, 22                 ; b * 3 + slot
    R4_S_MUL_I32         35, 35, 33
    R4_S_ADD_CO_U32      4,  4,  35
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_STORE_B128 3,  8,  4, 0
    R4_S_ENDPGM

; ============================================================================
; MODE 1: Batched Optional 4-Stream Collapse + RMSNorm (grid = B * 256)
;   ptr0=out_norm[B,D], ptr1=out_hout[B,D](opt), ptr2=in_x, ptr3=norm_w, ptr4=cpre(opt)
;   flags[0]: 0=bf16 norm_w, 1=f32 norm_w; fparam0=eps
; ============================================================================
.mode1_rms_collapse:
    R4_S_CMP_LT_U32      2, 20                      ; b = wg_id < B?
    R4_S_CBRANCH_SCC0    .exit

    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1_eps_ok
    R4_S_MOV_B32_LIT     26, 0x1E3CE508             ; 1e-20f
.m1_eps_ok:
    R4_S_LSHL_B32        29, 21, R_IMM(2)           ; s29 = D * 4
    R4_S_MUL_I32         30, 2,  29                 ; b * D * 4
    ; Advance out_norm += b * D * 4
    R4_S_ADD_CO_U32      4,  4,  30
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    ; Optional out_hout += b * D * 4
    R4_S_OR_B32          31, 6,  7                  ; s31 = (out_hout != 0)
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m1_no_hout_adv
    R4_S_ADD_CO_U32      6,  6,  30
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
.m1_no_hout_adv:
    R4_S_OR_B32          32, 12, 13                 ; s32 = (cpre != 0)
    R4_S_MOV_B32_LIT     33, 4096                   ; 256 * 16 bytes
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = sum_sq
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16

    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m1_1s

    ; 4-stream collapse: load cpre[b, 0..3] -> s[36..39]
    R4_S_LSHL_B32        34, 2, R_IMM(4)            ; b * 16
    R4_S_ADD_CO_U32      12, 12, 34
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B128       36, 12, 0                  ; s[36..39] = cpre[0..3]
    ; Advance in_x += b * 4 * D * 4
    R4_S_LSHL_B32        34, 30, R_IMM(2)
    R4_S_ADD_CO_U32      8,  8,  34                 ; x0
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      40, 8,  29                 ; x1
    R4_S_ADD_CO_CI_U32   41, 9,  R_IMM(0)
    R4_S_ADD_CO_U32      42, 40, 29                 ; x2
    R4_S_ADD_CO_CI_U32   43, 41, R_IMM(0)
    R4_S_ADD_CO_U32      44, 42, 29                 ; x3
    R4_S_ADD_CO_CI_U32   45, 43, R_IMM(0)
    R4_S_WAIT_KMCNT      0

.m1_c_lp:
    R4_V_CMP_GT_U32_E32  29, 3
    R4_S_AND_SAVEEXEC_B32 46, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m1_c_done
    R4_GLOBAL_LOAD_B128  8,  3, 8,  0
    R4_GLOBAL_LOAD_B128  12, 3, 40, 0
    R4_GLOBAL_LOAD_B128  16, 3, 42, 0
    R4_GLOBAL_LOAD_B128  20, 3, 44, 0
    R4_S_WAIT_LOADCNT    0
%assign _k 0
%rep 4
    R4_V_MUL_F32_E32     (8 + _k), 36, (8 + _k)
    R4_V_FMAC_F32_E32    (8 + _k), 37, (12 + _k)
    R4_V_FMAC_F32_E32    (8 + _k), 38, (16 + _k)
    R4_V_FMAC_F32_E32    (8 + _k), 39, (20 + _k)
    R4_V_FMAC_F32_E32    4, R_VSRC(8 + _k), (8 + _k)
%assign _k (_k + 1)
%endrep
    ; Temporarily store collapsed vector into out_norm (and out_hout if non-null)
    R4_GLOBAL_STORE_B128 3, 8, 4, 0
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m1_c_no_hout
    R4_GLOBAL_STORE_B128 3, 8, 6, 0
.m1_c_no_hout:
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_V_ADD_NC_U32_E32  3, 33, 3
    R4_S_BRANCH          .m1_c_lp
.m1_c_done:
    R4_S_MOV_B32         S_EXEC_LO, 46
    ; Second pass reads from out_norm (already collapsed!)
    R4_S_MOV_B32         8, 4
    R4_S_MOV_B32         9, 5
    R4_S_BRANCH          .m1_reduce

.m1_1s:
    ; Single-stream: advance in_x += b * D * 4
    R4_S_ADD_CO_U32      8, 8, 30
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
.m1_1s_lp:
    R4_V_CMP_GT_U32_E32  29, 3
    R4_S_AND_SAVEEXEC_B32 46, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m1_1s_done
    R4_GLOBAL_LOAD_B128  8, 3, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(8),  8
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  9
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 10
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 11
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_V_ADD_NC_U32_E32  3, 33, 3
    R4_S_BRANCH          .m1_1s_lp
.m1_1s_done:
    R4_S_MOV_B32         S_EXEC_LO, 46

.m1_reduce:
    ; Reduce sum_sq across 256 threads
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 46, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m1_sp_skip
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 2
    R4_DS_STORE_B32      6, 4, 0
.m1_sp_skip:
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_DS_LOAD_B32       6,  5, 0
    R4_DS_LOAD_B32       7,  5, 4
    R4_DS_LOAD_B32       12, 5, 8
    R4_DS_LOAD_B32       13, 5, 12
    R4_DS_LOAD_B32       14, 5, 16
    R4_DS_LOAD_B32       15, 5, 20
    R4_DS_LOAD_B32       16, 5, 24
    R4_DS_LOAD_B32       17, 5, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  7
    R4_V_ADD_F32_E32     12, R_VSRC(12), 13
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     16, R_VSRC(16), 17
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  12
    R4_V_ADD_F32_E32     14, R_VSRC(14), 16
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  14

    ; inv_rms = rsqrt_nr(sum_sq / float(D) + eps) -> v5
    R4_V_CVT_F32_U32_E32 7, 21
    R4_RCP_NR_F32        12, 7, 13
    R4_V_MUL_F32_E32     6, R_VSRC(6), 12
    R4_V_ADD_F32_E32     6, 26, 6
    R4_RSQ_NR_F32        5, 6, 12, 13               ; v5 = inv_rms

    ; Pass 2: out_norm[i] = x[i] * inv_rms * norm_w[i]
    R4_S_WAIT_STORECNT   0
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
.m1_p2:
    R4_V_CMP_GT_U32_E32  29, 3
    R4_S_AND_SAVEEXEC_B32 46, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit
    R4_GLOBAL_LOAD_B128  8, 3, 8, 0
    R4_S_AND_B32         34, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1_wf32
    ; BF16 norm_w: 4 bf16s = 8 bytes at v3 >> 1
    R4_V_LSHRREV_B32_E32 6, R_IMM(1), 3
    R4_GLOBAL_LOAD_B64   16, 6, 10, 0
    R4_S_WAIT_LOADCNT    0
    DSV41_UNPACK_BF16X2  12, 13, 16
    DSV41_UNPACK_BF16X2  14, 15, 17
    R4_S_BRANCH          .m1_mul
.m1_wf32:
    R4_GLOBAL_LOAD_B128  12, 3, 10, 0
    R4_S_WAIT_LOADCNT    0
.m1_mul:
%assign _k 0
%rep 4
    R4_V_MUL_F32_E32     (8 + _k), R_VSRC(8 + _k), 5
    R4_V_MUL_F32_E32     (8 + _k), R_VSRC(8 + _k), (12 + _k)
%assign _k (_k + 1)
%endrep
    R4_GLOBAL_STORE_B128 3, 8, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_V_ADD_NC_U32_E32  3, 33, 3
    R4_S_BRANCH          .m1_p2

; ============================================================================
; MODE 2: Batched KV-only RMSNorm + Tail-64 RoPE + BF16 Store (grid = B * 256)
;   ptr0=out_bf16, ptr1=kv_in[B,512], ptr2=kv_norm_f32[512], ptr3=freqs[32]
;   param0=pos0, param1=ring_cap (0=flat [B,512], >0=ring at (pos0+b)%ring_cap)
; ============================================================================
.mode2_kv_store:
    R4_S_CMP_LT_U32      2, 20                      ; b = wg_id < B?
    R4_S_CBRANCH_SCC0    .exit
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m2_eps_ok
    R4_S_MOV_B32_LIT     26, 0x1E3CE508             ; 1e-20f
.m2_eps_ok:
    ; Each thread owns 2 dims: (2*tid, 2*tid+1) -> byte off = tid * 8
    R4_S_LSHL_B32        29, 2, R_IMM(11)           ; b * 2048 (512 * 4)
    R4_S_ADD_CO_U32      6,  6, 29                  ; kv_in[b]
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0             ; tid * 8
    R4_GLOBAL_LOAD_B64   8,  3, 6, 0                ; v8=x0, v9=x1
    R4_GLOBAL_LOAD_B64   10, 3, 8, 0                ; v10=w0, v11=w1
    R4_S_WAIT_LOADCNT    0

    ; Sum of squares across 256 threads (512 dims)
    R4_V_MUL_F32_E32     12, R_VSRC(8), 8
    R4_V_FMAC_F32_E32    12, R_VSRC(9), 9
    R4_WAVE32_SUM_F32    12, 13
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m2_sp_skip
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 2
    R4_DS_STORE_B32      4, 12, 0
.m2_sp_skip:
    R4_S_MOV_B32         S_EXEC_LO, 44
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_DS_LOAD_B32       12, 4, 0
    R4_DS_LOAD_B32       13, 4, 4
    R4_DS_LOAD_B32       14, 4, 8
    R4_DS_LOAD_B32       15, 4, 12
    R4_DS_LOAD_B32       16, 4, 16
    R4_DS_LOAD_B32       17, 4, 20
    R4_DS_LOAD_B32       18, 4, 24
    R4_DS_LOAD_B32       19, 4, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     12, R_VSRC(12), 13
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     16, R_VSRC(16), 17
    R4_V_ADD_F32_E32     18, R_VSRC(18), 19
    R4_V_ADD_F32_E32     12, R_VSRC(12), 14
    R4_V_ADD_F32_E32     16, R_VSRC(16), 18
    R4_V_ADD_F32_E32     12, R_VSRC(12), 16
    R4_V_MUL_F32_LIT     12, DSV41_INV_512, 12
    R4_V_ADD_F32_E32     12, 26, 12
    R4_RSQ_NR_F32        13, 12, 14, 15             ; v13 = inv_rms

    R4_V_MUL_F32_E32     8, R_VSRC(8), 13
    R4_V_MUL_F32_E32     8, R_VSRC(8), 10
    R4_V_MUL_F32_E32     9, R_VSRC(9), 13
    R4_V_MUL_F32_E32     9, R_VSRC(9), 11

    ; Forward tail-64 RoPE on dims 448..511 (tid = 224..255, pair p = tid - 224)
    R4_S_ADD_CO_U32      30, 22, 2                  ; s30 = pos = pos0 + b
    R4_S_CMP_EQ_U32      28, R_IMM(7)               ; wave 7 = tid 224..255!
    R4_S_CBRANCH_SCC0    .m2_pack
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 1             ; lane * 4 (p = lane 0..31!)
    R4_GLOBAL_LOAD_B32   14, 4, 10, 0               ; freqs[p]
    R4_V_CVT_F32_U32_E32 15, 30                     ; float(pos)
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     14, R_VSRC(15), 14         ; theta = pos * freqs[p]
    DSV41_SINCOS_F32     15, 16, 14, 17, 18         ; v15=cos, v16=sin
    ; Forward RoPE: o0 = x0*cos - x1*sin, o1 = x0*sin + x1*cos
    R4_V_MUL_F32_E32     17, R_VSRC(8),  15
    R4_V_MUL_F32_E32     18, R_VSRC(9),  16
    R4_V_SUB_F32_E32     17, R_VSRC(17), 18
    R4_V_MUL_F32_E32     18, R_VSRC(8),  16
    R4_V_FMAC_F32_E32    18, R_VSRC(9),  15
    R4_V_MOV_B32_E32     8,  R_VSRC(17)
    R4_V_MOV_B32_E32     9,  R_VSRC(18)

.m2_pack:
    DSV41_PACK_BF16X2    12, 8, 9, 14, 15           ; 1 packed bf16x2 per thread

    ; Compute dst row slot: flat b if ring_cap == 0, else (pos0 + b) % ring_cap
    R4_S_MOV_B32         31, 2                      ; default flat slot = b
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m2_store
    R4_S_MOV_B32         31, 30                     ; pos = pos0 + b
    ; Fast power-of-two mod check
    R4_S_SUB_CO_U32      32, 23, R_IMM(1)
    R4_S_AND_B32         33, 23, 32
    R4_S_CMP_EQ_U32      33, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m2_mod_lp
    R4_S_AND_B32         31, 31, 32
    R4_S_BRANCH          .m2_store
.m2_mod_lp:
    R4_S_CMP_LT_U32      31, 23
    R4_S_CBRANCH_SCC1    .m2_store
    R4_S_SUB_CO_U32      31, 31, 23
    R4_S_BRANCH          .m2_mod_lp
.m2_store:
    ; dst_ptr = out_bf16 + slot * 1024
    R4_S_LSHL_B32        32, 31, R_IMM(10)
    R4_S_LSHR_B32        33, 31, R_IMM(22)
    R4_S_ADD_CO_U32      4,  4,  32
    R4_S_ADD_CO_CI_U32   5,  5,  33
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 0             ; tid * 4 bytes
    R4_GLOBAL_STORE_B32  4, 12, 4, 0
    R4_S_ENDPGM

; ============================================================================
; MODE 3: Batched DSpark Router Top-3 (E=128, topk=3, B=1..8)
;   1 Wave32 per token (4 experts/lane), grid_x = ((B + 7) / 8) * 256
;   ptr0=topk_ids[B,3], ptr1=topk_w[B,3], ptr2=logits[B,128], ptr3=bias[128]
;   fparam0=route_scale (1.5f)
; ============================================================================
.mode3_router_top3:
    ; tok b = wg_id * 8 + wave
    R4_S_LSHL_B32        29, 2, R_IMM(3)
    R4_S_ADD_CO_U32      29, 29, 28                 ; s29 = b
    R4_S_CMP_LT_U32      29, 20                     ; b < B?
    R4_S_CBRANCH_SCC0    .exit

    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m3_sc_ok
    R4_S_MOV_B32_LIT     26, 0x3FC00000             ; 1.5f
.m3_sc_ok:
    R4_S_OR_B32          30, 10, 11                 ; s30 = (bias != 0)
    ; Advance logits += b * 128 * 4 (b << 9), ids/w += b * 3 * 4 (b * 12)
    R4_S_LSHL_B32        31, 29, R_IMM(9)
    R4_S_ADD_CO_U32      8,  8,  31
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_MUL_I32         31, 29, R_IMM(12)
    R4_S_ADD_CO_U32      4,  4,  31
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  31
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1             ; v3 = lane * 4
    R4_S_MOV_B32_LIT     32, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     33, 0x3F317218             ; ln(2)
    R4_S_MOV_B32_LIT     34, 0xFF800000             ; -inf

    ; Load 4 experts per lane: v4..v7 = score[j], v16..v19 = sel[j] = score[j] + bias[j]
%assign _j 0
%rep 4
    R4_GLOBAL_LOAD_B32   28, 3, 8, (_j * 128)
    R4_V_MOV_B32_E32     29, R_IMM(0)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3_nb_%[_j]
    R4_GLOBAL_LOAD_B32   29, 3, 10, (_j * 128)
.m3_nb_%[_j]:
    R4_S_WAIT_LOADCNT    0

    ; Exact Kahan/Sterbenz sqrtsoftplus(z)
    R4_V_AND_B32_LIT     30, 0x7FFFFFFF, 28
    R4_V_MUL_F32_E32     30, 32, 30
    R4_V_EXP_F32_E32     30, R_VSRC(30)             ; y
    R4_V_ADD_F32_E32     31, R_F1, 30               ; yp = 1 + y
    R4_V_LOG_F32_E32     32, R_VSRC(31)
    R4_V_MUL_F32_E32     32, 33, 32                 ; ln(yp)
    R4_V_ADD_F32_E32     33, R_FN1, 31              ; yp - 1
    R4_RCP_NR_F32        34, 33, 35
    R4_V_MUL_F32_E32     32, R_VSRC(32), 34
    R4_V_MUL_F32_E32     32, R_VSRC(30), 32
    R4_V_CMP_EQ_F32_E32  R_F1, 31
    R4_V_CNDMASK_B32_E32 32, R_VSRC(32), 30         ; lp
    R4_V_MAX_NUM_F32_E32 33, R_IMM(0), 28
    R4_V_ADD_F32_E32     33, R_VSRC(33), 32
    R4_V_SQRT_F32_E32    (4 + _j), R_VSRC(33)       ; score
    R4_V_ADD_F32_E32     (16 + _j), R_VSRC(4 + _j), 29 ; sel
%assign _j (_j + 1)
%endrep

    ; Select Top-3 with deterministic lowest-index tie-break
    R4_V_MOV_B32_E32     10, R_NEG(1)               ; pick_id[lane]
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; pick_score[lane]
    R4_V_MOV_B32_E32     38, 34                     ; -inf
    R4_V_MOV_B32_E32     37, R_IMM(0)               ; w_sum
    R4_S_MOV_B32         35, R_IMM(0)               ; r = 0..2

.m3_topk_lp:
    R4_V_MOV_B32_E32     28, R_VSRC(16)
    R4_V_MOV_B32_E32     29, R_VSRC(1)              ; lane
    R4_V_MOV_B32_E32     30, R_VSRC(4)
    R4_V_MOV_B32_E32     31, R_VSRC(1)
%assign _j 1
%rep 3
    R4_V_ADD_NC_U32_E32  31, R_IMM(32), 31
    R4_V_CMP_GT_F32_E32  R_VSRC(16 + _j), 28
    R4_V_CNDMASK_B32_E32 28, R_VSRC(28), (16 + _j)
    R4_V_CNDMASK_B32_E32 29, R_VSRC(29), 31
    R4_V_CNDMASK_B32_E32 30, R_VSRC(30), (4 + _j)
%assign _j (_j + 1)
%endrep

    ; Wave32 XOR bpermute reduction (lowest-index tie-break)
%assign _st 16
%rep 5
    R4_V_XOR_B32_E32     32, R_IMM(_st), 1
    R4_V_LSHLREV_B32_E32 32, R_IMM(2), 32
    R4_DS_BPERMUTE_B32   33, 32, 28
    R4_DS_BPERMUTE_B32   34, 32, 29
    R4_DS_BPERMUTE_B32   35, 32, 30
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(33), 28
    R4_S_MOV_B32         36, S_VCC_LO
    R4_V_CMP_EQ_F32_E32  R_VSRC(33), 28
    R4_S_MOV_B32         37, S_VCC_LO
    R4_V_CMP_LT_U32_E32  R_VSRC(34), 29
    R4_S_AND_B32         37, 37, S_VCC_LO
    R4_S_OR_B32          S_VCC_LO, 36, 37
    R4_V_CNDMASK_B32_E32 28, R_VSRC(28), 33
    R4_V_CNDMASK_B32_E32 29, R_VSRC(29), 34
    R4_V_CNDMASK_B32_E32 30, R_VSRC(30), 35
%assign _st (_st >> 1)
%endrep

    ; Broadcast winner and mask its slot to -inf (4 slots per lane)
    R4_ROUTER_BROADCAST_MASK_WINNER 29, 30, 36, 37, 1, 31, 16, 4, 38

    R4_V_CMP_EQ_U32_E32  35, 1
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 29
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 30
    R4_V_ADD_F32_E32     37, R_VSRC(37), 30

    R4_S_ADD_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_LT_U32      35, R_IMM(3)
    R4_S_CBRANCH_SCC1    .m3_topk_lp

    ; Normalize weights: w[r] = (score[r] / (w_sum + 1e-20f)) * route_scale
    R4_V_ADD_F32_LIT     37, 0x1E3CE508, 37
    R4_RCP_NR_F32        36, 37, 35
    R4_V_MUL_F32_E32     11, R_VSRC(11), 36
    R4_V_MUL_F32_E32     11, 26, 11

    ; Lanes 0..2 store topk_ids[b, 0..2] and topk_w[b, 0..2]
    R4_V_CMP_GT_U32_E32  R_IMM(3), 1
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_GLOBAL_STORE_B32  3, 10, 4, 0
    R4_GLOBAL_STORE_B32  3, 11, 6, 0
    R4_S_ENDPGM

; ============================================================================
; MODE 4: Copy D f32s (dst = src, D multiple of 4)
;   grid_x = ((D/4 + 255) / 256) * 256; ptr0=dst, ptr1=src
; ============================================================================
.mode4_copy:
    R4_S_LSHL_B32        29, 2, R_IMM(8)            ; wg_id * 256
    R4_V_ADD_NC_U32_E32  3, 29, 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3             ; byte off = idx * 16
    R4_S_LSHL_B32        30, 21, R_IMM(2)           ; D * 4
    R4_V_CMP_GT_U32_E32  30, 3
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit
    R4_GLOBAL_LOAD_B128  8, 3, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B128 3, 8, 4, 0

.exit:
    R4_S_ENDPGM
