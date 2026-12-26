; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_dsv41_pf_glue.asm - DeepSeek-V4.1-Flash Batched Prefill Glue Kernels
;
; Uniform 128B kernarg, block_x = 256, lds_bytes = 256, VGPRs = 48.
; Auto-translates cleanly to gfx1151 via arch/gfx1151/translate/plasm_isa.py.
;
; Modes (selected by u32 mode at +0x5C, submode at +0x60):
;   mode=0: Batched embed_q4g64       (grid = B * 256)
;   mode=1: Batched hc_pre            (grid = B * 256)
;   mode=2: Batched hc_post           (grid = B * 256)
;   mode=3: sub=0 gate_logits         (grid = B * ((E+7)/8) * 256)
;           sub=1 router_top6         (grid = ((B+7)/8) * 256)
;   mode=4: sub=0 engram_dequant_mxfp8(grid = ((B*n_elems/4 + 255)/256) * 256)
;           sub=1 engram_apply        (grid = B * 4 * 256)
;   mode=5: sub=0 swiglu_clamp        (grid = ((B*D/4 + 255)/256) * 256)
;           sub=1 vec_add             (grid = ((B*D/4 + 255)/256) * 256)
;           sub=2 moe_slot_reduce     (grid = B * 256)
;           sub=3 split_k_reduce      (grid = ((B*D/4 + 255)/256) * 256)
;           sub=4 lm_scatter_add      (grid = B * 256; deterministic wave CSR add)
;
; Kernarg (128B):
;   +0x00..+0x4F: u64 ptr0..ptr9
;   +0x50: u32 B        +0x54: u32 D        +0x58: u32 param0   +0x5C: u32 mode
;   +0x60: u32 submode  +0x64: u32 flags    +0x68: u32 fparam0  +0x6C: u32 fparam1
;   +0x70: u32 param1   +0x74..+0x7F: reserved
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "dsv41_pf_isa.inc"

RDNA4_KERNEL_DESC 256, 128, 256, 64, 0, 0x80
times (256 - 64) db 0

; 64-bit add: s[dst:dst+1] = s[base:base+1] + (u64(s_idx) << sh) (clobbers s50,s51)
%macro PF_ADD_PTR_SHL 5
    R4_S_LSHL_B32        50, %3, R_IMM(%4)
    R4_S_LSHR_B32        51, %3, R_IMM(%5)
    R4_S_ADD_CO_U32      %1, %2, 50
    R4_S_ADD_CO_CI_U32   (%1 + 1), (%2 + 1), 51
%endmacro

; Decode one FP8 E4M3FN byte in v_code -> f32 in v_dst, multiplied by v_scale.
%macro DECODE_E4M3_SCALED 3         ; v_dst, v_code, v_scale
    R4_V_AND_B32_LIT     12, 0x00000080, %2
    R4_V_LSHLREV_B32_E32 12, R_IMM(24), 12
    R4_V_BFE_U32         13, R_VSRC(%2), R_IMM(3), R_IMM(4)
    R4_V_AND_B32_E32     14, R_IMM(7), %2
    R4_V_ADD_NC_U32_E32  15, 16, 13
    R4_V_LSHLREV_B32_E32 15, R_IMM(23), 15
    R4_V_LSHLREV_B32_E32 16, R_IMM(20), 14
    R4_V_OR_B32_E32      15, R_VSRC(15), 16
    R4_V_CVT_F32_U32_E32 16, R_VSRC(14)
    R4_V_MUL_F32_E32     16, 17, 16
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 16
    R4_V_AND_B32_LIT     16, 0x0000007F, %2
    R4_V_CMP_EQ_U32_E32  18, 16
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 19
    R4_V_OR_B32_E32      %1, R_VSRC(15), 12
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), %3
%endmacro

    ; --- Dispatch on mode (+0x5C) ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id
    R4_S_LOAD_B128       40, 0, 80                  ; s40=B, s41=D, s42=param0, s43=mode
    R4_S_LOAD_B128       44, 0, 96                  ; s44=submode, s45=flags, s46=fparam0, s47=fparam1
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      43, R_IMM(0)
    R4_S_CBRANCH_SCC1    .mode0_embed
    R4_S_CMP_EQ_U32      43, R_IMM(1)
    R4_S_CBRANCH_SCC1    .mode1_hc_pre
    R4_S_CMP_EQ_U32      43, R_IMM(2)
    R4_S_CBRANCH_SCC1    .mode2_hc_post
    R4_S_CMP_EQ_U32      43, R_IMM(3)
    R4_S_CBRANCH_SCC1    .mode3_router
    R4_S_CMP_EQ_U32      43, R_IMM(4)
    R4_S_CBRANCH_SCC1    .mode4_engram
    R4_S_CMP_EQ_U32      43, R_IMM(5)
    R4_S_CBRANCH_SCC1    .mode5_reduce
    R4_S_CMP_EQ_U32      43, R_IMM(6)
    R4_S_CBRANCH_SCC1    .mode6_csa8
    R4_S_ENDPGM

; ============================================================================
; MODE 0: Batched embed_q4g64 (grid = B * 256, 1 WG per token b = wg_id)
;   ptr0=out_x_hc[B,4,H], ptr1=out_cpre[B,4](opt), ptr2=embed_w,
;   ptr3=scales, ptr4=biases, ptr5=tok_ids[B]
; ============================================================================
.mode0_embed:
    R4_S_CMP_LT_U32      2, 40
    R4_S_CBRANCH_SCC0    .exit

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_x, s[6:7]=out_cpre, s[8:9]=emb_w, s[10:11]=scales
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=biases, s[14:15]=tok_ids
    R4_S_WAIT_KMCNT      0

    ; Load tok_id = tok_ids[b]
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 18
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        16, 14, 0                  ; s16 = tok_id
    R4_S_WAIT_KMCNT      0

    ; Optional cpre[b] = {1, 0, 0, 0} by thread 0
    R4_S_OR_B32          18, 6, 7
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m0_no_cpre
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_LSHL_B32        18, 2, R_IMM(4)            ; b * 16
    R4_V_MOV_B32_E32     2, 18
    R4_V_MOV_B32_E32     4, R_F1
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_GLOBAL_STORE_B128 2, 4, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 20
.m0_no_cpre:

    ; Advance out_x_hc += b * 4 * H * 4 = b * (H << 4)
    R4_S_LSHL_B32        18, 41, R_IMM(4)           ; 16 * H
    R4_S_MUL_I32         22, 2, 18
    R4_S_MUL_HI_U32      23, 2, 18
    R4_S_ADD_CO_U32      4,  4, 22
    R4_S_ADD_CO_CI_U32   5,  5, 23

    ; Advance emb_w += tok_id * (H >> 1); scales/biases += tok_id * (H >> 5)
    R4_S_LSHR_B32        21, 41, R_IMM(1)
    R4_S_MUL_I32         22, 16, 21
    R4_S_MUL_HI_U32      23, 16, 21
    R4_S_ADD_CO_U32      8,  8,  22
    R4_S_ADD_CO_CI_U32   9,  9,  23

    R4_S_LSHR_B32        21, 41, R_IMM(5)
    R4_S_MUL_I32         22, 16, 21
    R4_S_MUL_HI_U32      23, 16, 21
    R4_S_ADD_CO_U32      10, 10, 22
    R4_S_ADD_CO_CI_U32   11, 11, 23
    R4_S_ADD_CO_U32      12, 12, 22
    R4_S_ADD_CO_CI_U32   13, 13, 23

    ; Loop widx = tid, tid+256, ... < H/8
    R4_S_LSHR_B32        19, 41, R_IMM(3)           ; s19 = H / 8
    R4_S_LSHL_B32        21, 41, R_IMM(2)           ; s21 = H * 4 (stream stride)
    R4_S_MOV_B32_LIT     24, 256
    R4_V_MOV_B32_E32     1, R_VSRC(0)               ; v1 = widx

.m0_lp:
    R4_V_CMP_GT_U32_E32  19, 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m0_done

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1
    R4_V_LSHRREV_B32_E32 3, R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3
    R4_GLOBAL_LOAD_B32   4, 2, 8,  0
    R4_GLOBAL_LOAD_U16   5, 3, 10, 0
    R4_GLOBAL_LOAD_U16   6, 3, 12, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 5, R_IMM(16), 5
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 6

%assign _k 0
%rep 8
    R4_V_BFE_U32         (8 + _k), R_VSRC(4), R_IMM(_k * 4), R_IMM(4)
    R4_V_CVT_F32_U32_E32 (8 + _k), R_VSRC(8 + _k)
    R4_V_MUL_F32_E32     (8 + _k), R_VSRC(8 + _k), 5
    R4_V_ADD_F32_E32     (8 + _k), R_VSRC(8 + _k), 6
%assign _k (_k + 1)
%endrep

    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 1
    R4_S_MOV_B32         26, 4
    R4_S_MOV_B32         27, 5
%rep 4
    R4_GLOBAL_STORE_B128 2, 8,  26, 0
    R4_GLOBAL_STORE_B128 2, 12, 26, 16
    R4_S_ADD_CO_U32      26, 26, 21
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
%endrep

    R4_V_ADD_NC_U32_E32  1, 24, 1
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BRANCH          .m0_lp
.m0_done:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_ENDPGM

; ============================================================================
; MODE 1: Batched hc_pre (grid = B * 256, 1 WG per token b = wg_id)
;   ptr0=out_h[B,D], ptr1=out_pre[B,4], ptr2=out_post[B,4], ptr3=out_comb[B,4,4],
;   ptr4=x_hc[B,4,D], ptr5=cpre[B,4](opt), ptr6=fn_w[24,4*D], ptr7=scale[3],
;   ptr8=base[24], ptr9=norm_w[D]
; ============================================================================
.mode1_hc_pre:
    R4_S_CMP_EQ_U32      44, R_IMM(1)
    R4_S_CBRANCH_SCC1    .m1_batch4

    R4_S_CMP_LT_U32      2, 40
    R4_S_CBRANCH_SCC0    .exit

    R4_S_MOV_B32         20, 41                     ; s20 = D
    R4_S_MOV_B32         21, 45                     ; s21 = flags
    R4_S_MOV_B32         22, 46                     ; s22 = rms_eps
    R4_S_MOV_B32         23, 47                     ; s23 = hc_eps
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1_have_rms
    R4_S_MOV_B32_LIT     22, 0x1E3CE508
.m1_have_rms:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1_have_hc
    R4_S_MOV_B32_LIT     23, 0x358637BD
.m1_have_hc:

    R4_S_LOAD_B128       4,  0, 32                  ; s[4:5]=x_hc, s[6:7]=cpre
    R4_S_LOAD_B64        8,  0, 48                  ; s[8:9]=fn_w
    R4_S_WAIT_KMCNT      0

    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0
    R4_V_READFIRSTLANE_B32 24, 2                    ; s24 = wave (0..7)

    R4_S_LSHL_B32        25, 20, R_IMM(2)           ; 4*D
    R4_S_LSHL_B32        26, 25, R_IMM(2)           ; 16*D

    ; Offset x_hc += b * 16*D; cpre += b * 16 (if non-null)
    R4_S_MUL_I32         28, 2, 26
    R4_S_MUL_HI_U32      29, 2, 26
    R4_S_ADD_CO_U32      4,  4, 28
    R4_S_ADD_CO_CI_U32   5,  5, 29
    R4_S_OR_B32          28, 6, 7
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m1_cpre_ok
    R4_S_LSHL_B32        28, 2, R_IMM(4)
    R4_S_ADD_CO_U32      6,  6, 28
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
.m1_cpre_ok:

    ; Pass 1: sum_flat2 -> rs_flat in s27
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_S_MOV_B32_LIT     28, 4096
.m1_flat_lp:
    R4_V_CMP_GT_U32_E32  26, 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m1_flat_done
    R4_GLOBAL_LOAD_B128  8, 3, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(8),  8
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  9
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 10
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 11
    R4_V_ADD_NC_U32_E32  3, 28, 3
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BRANCH          .m1_flat_lp
.m1_flat_done:
    R4_S_MOV_B32         S_EXEC_LO, 29

    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_LSHL_B32        28, 24, R_IMM(2)
    R4_V_MOV_B32_E32     3, 28
    R4_DS_STORE_B32      3, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1_wait_rsf
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_DS_LOAD_B32       4, 3, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_CVT_F32_U32_E32 6, 25
    R4_RCP_NR_F32        7, 6, 8
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_ADD_F32_E32     4, 22, 4
    R4_RSQ_NR_F32        5, 4, 6, 7
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_STORE_B32      3, 5, 0
    R4_S_MOV_B32         S_EXEC_LO, 29
.m1_wait_rsf:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       5, 3, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 27, 5
    R4_S_BARRIER

    ; Pass 2: mixes[0..23]
    R4_S_MUL_I32         28, 24, R_IMM(3)
    R4_S_MUL_I32         30, 28, 26
    R4_S_MUL_HI_U32      31, 28, 26
    R4_S_ADD_CO_U32      10, 8,  30
    R4_S_ADD_CO_CI_U32   11, 9,  31
    R4_S_ADD_CO_U32      12, 10, 26
    R4_S_ADD_CO_CI_U32   13, 11, R_IMM(0)
    R4_S_ADD_CO_U32      14, 12, 26
    R4_S_ADD_CO_CI_U32   15, 13, R_IMM(0)

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1
    R4_S_MOV_B32_LIT     30, 512
    R4_S_MOV_B32         31, R_IMM(0)
.m1_mix_lp:
    R4_S_CMP_LT_U32      31, 26
    R4_S_CBRANCH_SCC0    .m1_mix_done
    R4_GLOBAL_LOAD_B128  8,  3, 4,  0
    R4_GLOBAL_LOAD_B128  12, 3, 10, 0
    R4_GLOBAL_LOAD_B128  16, 3, 12, 0
    R4_GLOBAL_LOAD_B128  20, 3, 14, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(8),  12
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  13
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 15
    R4_V_FMAC_F32_E32    5, R_VSRC(8),  16
    R4_V_FMAC_F32_E32    5, R_VSRC(9),  17
    R4_V_FMAC_F32_E32    5, R_VSRC(10), 18
    R4_V_FMAC_F32_E32    5, R_VSRC(11), 19
    R4_V_FMAC_F32_E32    6, R_VSRC(8),  20
    R4_V_FMAC_F32_E32    6, R_VSRC(9),  21
    R4_V_FMAC_F32_E32    6, R_VSRC(10), 22
    R4_V_FMAC_F32_E32    6, R_VSRC(11), 23
    R4_V_ADD_NC_U32_E32  3, 30, 3
    R4_S_ADD_CO_U32      31, 31, 30
    R4_S_BRANCH          .m1_mix_lp
.m1_mix_done:
    R4_WAVE32_SUM_F32    4, 8
    R4_WAVE32_SUM_F32    5, 8
    R4_WAVE32_SUM_F32    6, 8
    R4_V_MUL_F32_E32     4, 27, 4
    R4_V_MUL_F32_E32     5, 27, 5
    R4_V_MUL_F32_E32     6, 27, 6

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_LSHL_B32        30, 28, R_IMM(2)
    R4_V_MOV_B32_E32     3, 30
    R4_DS_STORE_B32      3, 4, 0
    R4_DS_STORE_B32      3, 5, 4
    R4_DS_STORE_B32      3, 6, 8
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Pass 3: Wave 0 Sinkhorn-20 -> out_pre[b], out_post[b], out_comb[b]
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1_after_sink

    R4_S_LOAD_B64        10, 0, 8                   ; out_pre
    R4_S_LOAD_B64        12, 0, 16                  ; out_post
    R4_S_LOAD_B64        14, 0, 24                  ; out_comb
    R4_S_LOAD_B128       16, 0, 56                  ; scale, base
    R4_S_WAIT_KMCNT      0

    ; Offset out_pre/out_post by b*16, out_comb by b*64
    R4_S_LSHL_B32        28, 2, R_IMM(4)
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 28
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LSHL_B32        28, 2, R_IMM(6)
    R4_S_ADD_CO_U32      14, 14, 28
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    R4_S_LOAD_B96        32, 16, 0
    R4_S_WAIT_KMCNT      0

    R4_V_CMP_GT_U32_E32  R_IMM(4), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_DS_LOAD_B32       4, 3, 0
    R4_DS_LOAD_B32       5, 3, 16
    R4_GLOBAL_LOAD_B32   6, 3, 18, 0
    R4_GLOBAL_LOAD_B32   7, 3, 18, 16
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, 32, 4
    R4_V_ADD_F32_E32     4, R_VSRC(4), 6
    R4_V_MUL_F32_LIT     8, 0xBFB8AA3B, 4
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     9, R_VSRC(8)
    R4_V_ADD_F32_E32     9, 23, 9
    R4_GLOBAL_STORE_B32  3, 9, 10, 0
    R4_DS_STORE_B32      3, 9, 128

    R4_V_MUL_F32_E32     5, 33, 5
    R4_V_ADD_F32_E32     5, R_VSRC(5), 7
    R4_V_MUL_F32_LIT     8, 0xBFB8AA3B, 5
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     9, R_VSRC(8)
    R4_V_ADD_F32_E32     9, R_VSRC(9), 9
    R4_GLOBAL_STORE_B32  3, 9, 12, 0
    R4_S_MOV_B32         S_EXEC_LO, 29

    R4_V_AND_B32_E32     3, R_IMM(15), 1
    R4_V_LSHLREV_B32_E32 3, R_IMM(2),  3
    R4_DS_LOAD_B32       4, 3, 32
    R4_GLOBAL_LOAD_B32   5, 3, 18, 32
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, 34, 4
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_COLL_V_MAX_NUM_F32_DPP 5, 5, 5, 0x00B1
    R4_COLL_V_MAX_NUM_F32_DPP 5, 5, 5, 0x004E
    R4_V_SUB_F32_E32     4, R_VSRC(4), 5
    R4_V_MUL_F32_LIT     4, 0x3FB8AA3B, 4
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_V_ADD_F32_DPP     5, 5, 5, 0x00B1
    R4_V_ADD_F32_DPP     5, 5, 5, 0x004E
    R4_RCP_NR_F32        6, 5, 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6
    R4_V_ADD_F32_E32     4, 23, 4

    R4_S_MOV_B32         30, R_IMM(0)
.m1_sink_lp:
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m1_sink_col
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_V_ADD_F32_DPP     5, 5, 5, 0x00B1
    R4_V_ADD_F32_DPP     5, 5, 5, 0x004E
    R4_V_ADD_F32_E32     5, 23, 5
    R4_RCP_NR_F32        6, 5, 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6
.m1_sink_col:
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0164
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0168
    R4_V_ADD_F32_E32     5, 23, 5
    R4_RCP_NR_F32        6, 5, 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, R_IMM(20)
    R4_S_CBRANCH_SCC1    .m1_sink_lp

    R4_V_CMP_GT_U32_E32  R_IMM(16), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_GLOBAL_STORE_B32  3, 4, 14, 0
    R4_S_MOV_B32         S_EXEC_LO, 29

.m1_after_sink:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Pass 4: Collapse + RMSNorm -> out_h[b, D]
    R4_S_LOAD_B64        8,  0, 0                   ; out_h
    R4_S_LOAD_B64        10, 0, 72                  ; norm_w
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        28, 20, R_IMM(2)           ; D * 4
    R4_S_MUL_I32         30, 2,  28
    R4_S_MUL_HI_U32      31, 2,  28
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  31

    R4_S_OR_B32          30, 6, 7
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m1_cp_lds
    R4_S_LOAD_B128       32, 6, 0
    R4_S_WAIT_KMCNT      0
    R4_S_BRANCH          .m1_cp_ok
.m1_cp_lds:
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       4, 3, 128
    R4_DS_LOAD_B32       5, 3, 132
    R4_DS_LOAD_B32       6, 3, 136
    R4_DS_LOAD_B32       7, 3, 140
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 32, 4
    R4_V_READFIRSTLANE_B32 33, 5
    R4_V_READFIRSTLANE_B32 34, 6
    R4_V_READFIRSTLANE_B32 35, 7
.m1_cp_ok:

    R4_S_ADD_CO_U32      12, 4,  28
    R4_S_ADD_CO_CI_U32   13, 5,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 12, 28
    R4_S_ADD_CO_CI_U32   15, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 14, 28
    R4_S_ADD_CO_CI_U32   17, 15, R_IMM(0)

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_S_MOV_B32_LIT     30, 4096
.m1_col_lp:
    R4_V_CMP_GT_U32_E32  28, 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m1_col_done
    R4_GLOBAL_LOAD_B128  8,  3, 4,  0
    R4_GLOBAL_LOAD_B128  12, 3, 12, 0
    R4_GLOBAL_LOAD_B128  16, 3, 14, 0
    R4_GLOBAL_LOAD_B128  20, 3, 16, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     24, 32, 8
    R4_V_MUL_F32_E32     25, 32, 9
    R4_V_MUL_F32_E32     26, 32, 10
    R4_V_MUL_F32_E32     27, 32, 11
    R4_V_FMAC_F32_E32    24, 33, 12
    R4_V_FMAC_F32_E32    25, 33, 13
    R4_V_FMAC_F32_E32    26, 33, 14
    R4_V_FMAC_F32_E32    27, 33, 15
    R4_V_FMAC_F32_E32    24, 34, 16
    R4_V_FMAC_F32_E32    25, 34, 17
    R4_V_FMAC_F32_E32    26, 34, 18
    R4_V_FMAC_F32_E32    27, 34, 19
    R4_V_FMAC_F32_E32    24, 35, 20
    R4_V_FMAC_F32_E32    25, 35, 21
    R4_V_FMAC_F32_E32    26, 35, 22
    R4_V_FMAC_F32_E32    27, 35, 23
    R4_V_FMAC_F32_E32    4, R_VSRC(24), 24
    R4_V_FMAC_F32_E32    4, R_VSRC(25), 25
    R4_V_FMAC_F32_E32    4, R_VSRC(26), 26
    R4_V_FMAC_F32_E32    4, R_VSRC(27), 27
    R4_GLOBAL_STORE_B128 3, 24, 8, 0
    R4_V_ADD_NC_U32_E32  3, 30, 3
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BRANCH          .m1_col_lp
.m1_col_done:
    R4_S_MOV_B32         S_EXEC_LO, 29

    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_LSHL_B32        31, 24, R_IMM(2)
    R4_V_MOV_B32_E32     3, 31
    R4_DS_STORE_B32      3, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1_wait_rsu
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_DS_LOAD_B32       4, 3, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_CVT_F32_U32_E32 6, 20
    R4_RCP_NR_F32        7, 6, 12
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_ADD_F32_E32     4, 22, 4
    R4_RSQ_NR_F32        5, 4, 6, 7
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_STORE_B32      3, 5, 0
    R4_S_MOV_B32         S_EXEC_LO, 29
.m1_wait_rsu:
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_STORECNT   0
    R4_S_BARRIER
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       5, 3, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 36, 5

    R4_S_AND_B32         21, 21, R_IMM(1)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 0
    R4_S_MOV_B32_LIT     31, 2048
.m1_norm_lp:
    R4_V_CMP_GT_U32_E32  28, 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m1_norm_done
    R4_GLOBAL_LOAD_B128  8, 3, 8, 0
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1_nw_f32
    R4_GLOBAL_LOAD_B64   12, 5, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_LIT     15, 0xFFFF0000, 13
    R4_V_LSHLREV_B32_E32 14, R_IMM(16),  13
    R4_V_AND_B32_LIT     13, 0xFFFF0000, 12
    R4_V_LSHLREV_B32_E32 12, R_IMM(16),  12
    R4_S_BRANCH          .m1_nw_apply
.m1_nw_f32:
    R4_GLOBAL_LOAD_B128  12, 3, 10, 0
    R4_S_WAIT_LOADCNT    0
.m1_nw_apply:
    R4_V_MUL_F32_E32     8,  36, 8
    R4_V_MUL_F32_E32     9,  36, 9
    R4_V_MUL_F32_E32     10, 36, 10
    R4_V_MUL_F32_E32     11, 36, 11
    R4_V_MUL_F32_E32     8,  R_VSRC(8),  12
    R4_V_MUL_F32_E32     9,  R_VSRC(9),  13
    R4_V_MUL_F32_E32     10, R_VSRC(10), 14
    R4_V_MUL_F32_E32     11, R_VSRC(11), 15
    R4_GLOBAL_STORE_B128 3, 8, 8, 0
    R4_V_ADD_NC_U32_E32  3, 30, 3
    R4_V_ADD_NC_U32_E32  5, 31, 5
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BRANCH          .m1_norm_lp
.m1_norm_done:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_ENDPGM

; ============================================================================
; MODE 1, SUB=1: 4-Token Batched hc_pre (4x less fn_w DRAM + 4x parallel Sinkhorn!)
;   grid = ((B + 3) / 4) * 256, block_x = 256, lds_bytes = 512
;   LDS: [0..383]=mixes[4][24], [384..447]=cpre_lds[4][4],
;        [448..479]=wave_red[8], [480..495]=rs_flat[4]
; ============================================================================
.m1_batch4:
    R4_S_LSHL_B32        60, 2, R_IMM(2)            ; s60 = b0 = wg_id * 4
    R4_S_CMP_LT_U32      60, 40
    R4_S_CBRANCH_SCC0    .exit

    R4_S_SUB_CO_U32      61, 40, 60
    PF_S_MIN_U32         61, 61, R_IMM(4)           ; s61 = n_tok (1..4)

    R4_S_MOV_B32         20, 41                     ; s20 = D
    R4_S_MOV_B32         21, 45                     ; s21 = flags
    R4_S_MOV_B32         22, 46                     ; s22 = rms_eps
    R4_S_MOV_B32         23, 47                     ; s23 = hc_eps
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1b_have_rms
    R4_S_MOV_B32_LIT     22, 0x1E3CE508
.m1b_have_rms:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1b_have_hc
    R4_S_MOV_B32_LIT     23, 0x358637BD
.m1b_have_hc:

    R4_S_LOAD_B128       4,  0, 32                  ; s[4:5]=x_hc, s[6:7]=cpre
    R4_S_LOAD_B64        8,  0, 48                  ; s[8:9]=fn_w
    R4_S_WAIT_KMCNT      0

    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0
    R4_V_READFIRSTLANE_B32 24, 2                    ; s24 = wave (0..7)

    R4_S_LSHL_B32        25, 20, R_IMM(2)           ; 4*D
    R4_S_LSHL_B32        26, 25, R_IMM(2)           ; 16*D

    ; Precompute 4 token x_hc pointers in s[48:55], clamping b0+t to B-1
    R4_S_SUB_CO_U32      62, 40, R_IMM(1)           ; s62 = B - 1
%assign _t 0
%rep 4
    R4_S_ADD_CO_U32      28, 60, R_IMM(_t)
    PF_S_MIN_U32         28, 28, 62
    R4_S_MUL_I32         30, 28, 26
    R4_S_MUL_HI_U32      31, 28, 26
    R4_S_ADD_CO_U32      (48 + 2*_t), 4, 30
    R4_S_ADD_CO_CI_U32   (49 + 2*_t), 5, 31
%assign _t (_t + 1)
%endrep

    ; Pass 1: sum_flat2 for all 4 tokens -> LDS[480..495] (rs_flat[0..3])
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_S_MOV_B32_LIT     28, 4096
.m1b_flat_lp:
    R4_V_CMP_GT_U32_E32  26, 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m1b_flat_done
    R4_GLOBAL_LOAD_B128  8,  3, 48, 0
    R4_GLOBAL_LOAD_B128  12, 3, 50, 0
    R4_GLOBAL_LOAD_B128  16, 3, 52, 0
    R4_GLOBAL_LOAD_B128  20, 3, 54, 0
    R4_S_WAIT_LOADCNT    0
%assign _t 0
%rep 4
    R4_V_FMAC_F32_E32    (4 + _t), R_VSRC(8 + 4*_t),  (8 + 4*_t)
    R4_V_FMAC_F32_E32    (4 + _t), R_VSRC(9 + 4*_t),  (9 + 4*_t)
    R4_V_FMAC_F32_E32    (4 + _t), R_VSRC(10 + 4*_t), (10 + 4*_t)
    R4_V_FMAC_F32_E32    (4 + _t), R_VSRC(11 + 4*_t), (11 + 4*_t)
%assign _t (_t + 1)
%endrep
    R4_V_ADD_NC_U32_E32  3, 28, 3
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BRANCH          .m1b_flat_lp
.m1b_flat_done:
    R4_S_MOV_B32         S_EXEC_LO, 29

%assign _t 0
%rep 4
    R4_WAVE32_SUM_F32    (4 + _t), 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_LSHL_B32        28, 24, R_IMM(2)
    R4_V_MOV_B32_E32     3, 28
    R4_DS_STORE_B32      3, (4 + _t), 448
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1b_wrsf_%[_t]
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_DS_LOAD_B32       8, 3, 448
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_WAVE32_SUM_F32    8, 9
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_CVT_F32_U32_E32 10, 25
    R4_RCP_NR_F32        11, 10, 12
    R4_V_MUL_F32_E32     8, R_VSRC(8), 11
    R4_V_ADD_F32_E32     8, 22, 8
    R4_RSQ_NR_F32        9, 8, 10, 11
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_STORE_B32      3, 9, (480 + _t * 4)
    R4_S_MOV_B32         S_EXEC_LO, 29
.m1b_wrsf_%[_t]:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
%assign _t (_t + 1)
%endrep

    ; Load rs_flat[0..3] into s56..s59
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       4, 3, 480
    R4_DS_LOAD_B32       5, 3, 484
    R4_DS_LOAD_B32       6, 3, 488
    R4_DS_LOAD_B32       7, 3, 492
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 56, 4
    R4_V_READFIRSTLANE_B32 57, 5
    R4_V_READFIRSTLANE_B32 58, 6
    R4_V_READFIRSTLANE_B32 59, 7
    R4_S_BARRIER

    ; Pass 2: mixes[0..3][0..23] reading fn_w ONCE per 4 tokens (4x less DRAM!)
    R4_S_MUL_I32         28, 24, R_IMM(3)
    R4_S_MUL_I32         30, 28, 26
    R4_S_MUL_HI_U32      31, 28, 26
    R4_S_ADD_CO_U32      10, 8,  30
    R4_S_ADD_CO_CI_U32   11, 9,  31
    R4_S_ADD_CO_U32      12, 10, 26
    R4_S_ADD_CO_CI_U32   13, 11, R_IMM(0)
    R4_S_ADD_CO_U32      14, 12, 26
    R4_S_ADD_CO_CI_U32   15, 13, R_IMM(0)

%assign _a 4
%rep 12
    R4_V_MOV_B32_E32     _a, R_IMM(0)
%assign _a (_a + 1)
%endrep

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; lane * 16
    R4_S_MOV_B32_LIT     30, 512
    R4_S_MOV_B32         31, R_IMM(0)
.m1b_mix_lp:
    R4_S_CMP_LT_U32      31, 26
    R4_S_CBRANCH_SCC0    .m1b_mix_done
    R4_GLOBAL_LOAD_B128  16, 3, 10, 0               ; fn_w row 0
    R4_GLOBAL_LOAD_B128  20, 3, 12, 0               ; fn_w row 1
    R4_GLOBAL_LOAD_B128  24, 3, 14, 0               ; fn_w row 2
    R4_GLOBAL_LOAD_B128  28, 3, 48, 0               ; x tok 0
    R4_GLOBAL_LOAD_B128  32, 3, 50, 0               ; x tok 1
    R4_GLOBAL_LOAD_B128  36, 3, 52, 0               ; x tok 2
    R4_GLOBAL_LOAD_B128  40, 3, 54, 0               ; x tok 3
    R4_S_WAIT_LOADCNT    0
%assign _t 0
%rep 4
    %assign _xv (28 + 4*_t)
    %assign _av (4  + 3*_t)
    R4_V_FMAC_F32_E32    (_av + 0), R_VSRC(_xv + 0), 16
    R4_V_FMAC_F32_E32    (_av + 0), R_VSRC(_xv + 1), 17
    R4_V_FMAC_F32_E32    (_av + 0), R_VSRC(_xv + 2), 18
    R4_V_FMAC_F32_E32    (_av + 0), R_VSRC(_xv + 3), 19
    R4_V_FMAC_F32_E32    (_av + 1), R_VSRC(_xv + 0), 20
    R4_V_FMAC_F32_E32    (_av + 1), R_VSRC(_xv + 1), 21
    R4_V_FMAC_F32_E32    (_av + 1), R_VSRC(_xv + 2), 22
    R4_V_FMAC_F32_E32    (_av + 1), R_VSRC(_xv + 3), 23
    R4_V_FMAC_F32_E32    (_av + 2), R_VSRC(_xv + 0), 24
    R4_V_FMAC_F32_E32    (_av + 2), R_VSRC(_xv + 1), 25
    R4_V_FMAC_F32_E32    (_av + 2), R_VSRC(_xv + 2), 26
    R4_V_FMAC_F32_E32    (_av + 2), R_VSRC(_xv + 3), 27
%assign _t (_t + 1)
%endrep
    R4_V_ADD_NC_U32_E32  3, 30, 3
    R4_S_ADD_CO_U32      31, 31, 30
    R4_S_BRANCH          .m1b_mix_lp
.m1b_mix_done:

%assign _t 0
%rep 4
    R4_WAVE32_SUM_F32    (4 + 3*_t + 0), 16
    R4_WAVE32_SUM_F32    (4 + 3*_t + 1), 16
    R4_WAVE32_SUM_F32    (4 + 3*_t + 2), 16
    R4_V_MUL_F32_E32     (4 + 3*_t + 0), (56 + _t), (4 + 3*_t + 0)
    R4_V_MUL_F32_E32     (4 + 3*_t + 1), (56 + _t), (4 + 3*_t + 1)
    R4_V_MUL_F32_E32     (4 + 3*_t + 2), (56 + _t), (4 + 3*_t + 2)
%assign _t (_t + 1)
%endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_LSHL_B32        30, 28, R_IMM(2)
    R4_V_MOV_B32_E32     3, 30
%assign _t 0
%rep 4
    R4_DS_STORE_B32      3, (4 + 3*_t + 0), (_t * 96 + 0)
    R4_DS_STORE_B32      3, (4 + 3*_t + 1), (_t * 96 + 4)
    R4_DS_STORE_B32      3, (4 + 3*_t + 2), (_t * 96 + 8)
%assign _t (_t + 1)
%endrep
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Pass 3: Waves 0..n_tok-1 run Sinkhorn-20 in parallel!
    R4_S_CMP_LT_U32      24, 61
    R4_S_CBRANCH_SCC0    .m1b_after_sink

    R4_S_LOAD_B64        10, 0, 8                   ; out_pre
    R4_S_LOAD_B64        12, 0, 16                  ; out_post
    R4_S_LOAD_B64        14, 0, 24                  ; out_comb
    R4_S_LOAD_B128       16, 0, 56                  ; scale, base
    R4_S_WAIT_KMCNT      0

    R4_S_ADD_CO_U32      27, 60, 24                 ; b = b0 + wave
    R4_S_LSHL_B32        28, 27, R_IMM(4)
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 28
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LSHL_B32        28, 27, R_IMM(6)
    R4_S_ADD_CO_U32      14, 14, 28
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    R4_S_LOAD_B96        32, 16, 0
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     36, 96
    R4_S_MUL_I32         36, 24, 36                 ; s36 = wave * 96 (LDS mixes base)
    R4_S_LSHL_B32        37, 24, R_IMM(4)           ; s37 = wave * 16 (LDS cpre base)

    R4_V_CMP_GT_U32_E32  R_IMM(4), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1             ; lane * 4
    R4_V_ADD_NC_U32_E32  10, 36, 3                  ; wave*96 + lane*4
    R4_V_ADD_NC_U32_E32  11, 37, 3                  ; wave*16 + lane*4
    R4_DS_LOAD_B32       4, 10, 0
    R4_DS_LOAD_B32       5, 10, 16
    R4_GLOBAL_LOAD_B32   6, 3, 18, 0
    R4_GLOBAL_LOAD_B32   7, 3, 18, 16
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, 32, 4
    R4_V_ADD_F32_E32     4, R_VSRC(4), 6
    R4_V_MUL_F32_LIT     8, 0xBFB8AA3B, 4
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     9, R_VSRC(8)
    R4_V_ADD_F32_E32     9, 23, 9
    R4_GLOBAL_STORE_B32  3,  9, 10, 0
    R4_DS_STORE_B32      11, 9, 384                 ; cpre_lds[wave][lane]

    R4_V_MUL_F32_E32     5, 33, 5
    R4_V_ADD_F32_E32     5, R_VSRC(5), 7
    R4_V_MUL_F32_LIT     8, 0xBFB8AA3B, 5
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     9, R_VSRC(8)
    R4_V_ADD_F32_E32     9, R_VSRC(9), 9
    R4_GLOBAL_STORE_B32  3,  9, 12, 0
    R4_S_MOV_B32         S_EXEC_LO, 29

    R4_V_AND_B32_E32     3, R_IMM(15), 1
    R4_V_LSHLREV_B32_E32 3, R_IMM(2),  3
    R4_V_ADD_NC_U32_E32  10, 36, 3
    R4_DS_LOAD_B32       4, 10, 32
    R4_GLOBAL_LOAD_B32   5, 3, 18, 32
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, 34, 4
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_COLL_V_MAX_NUM_F32_DPP 5, 5, 5, 0x00B1
    R4_COLL_V_MAX_NUM_F32_DPP 5, 5, 5, 0x004E
    R4_V_SUB_F32_E32     4, R_VSRC(4), 5
    R4_V_MUL_F32_LIT     4, 0x3FB8AA3B, 4
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_V_ADD_F32_DPP     5, 5, 5, 0x00B1
    R4_V_ADD_F32_DPP     5, 5, 5, 0x004E
    R4_RCP_NR_F32        6, 5, 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6
    R4_V_ADD_F32_E32     4, 23, 4

    R4_S_MOV_B32         30, R_IMM(0)
.m1b_sink_lp:
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m1b_sink_col
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_V_ADD_F32_DPP     5, 5, 5, 0x00B1
    R4_V_ADD_F32_DPP     5, 5, 5, 0x004E
    R4_V_ADD_F32_E32     5, 23, 5
    R4_RCP_NR_F32        6, 5, 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6
.m1b_sink_col:
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0164
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0168
    R4_V_ADD_F32_E32     5, 23, 5
    R4_RCP_NR_F32        6, 5, 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, R_IMM(20)
    R4_S_CBRANCH_SCC1    .m1b_sink_lp

    R4_V_CMP_GT_U32_E32  R_IMM(16), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_GLOBAL_STORE_B32  3, 4, 14, 0
    R4_S_MOV_B32         S_EXEC_LO, 29

.m1b_after_sink:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Pass 4: Collapse + RMSNorm for t = 0 .. n_tok - 1 -> out_h[b0+t, D]
    R4_S_LOAD_B64        42, 0, 0                   ; out_h_base
    R4_S_LOAD_B64        10, 0, 72                  ; norm_w
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        28, 20, R_IMM(2)           ; D * 4
    R4_S_AND_B32         21, 21, R_IMM(1)
    R4_S_MOV_B32_LIT     30, 4096
    R4_S_MOV_B32_LIT     31, 2048
    R4_S_MOV_B32         63, R_IMM(0)               ; s63 = t = 0 .. n_tok-1

.m1b_p4_tok:
    R4_S_CMP_LT_U32      63, 61
    R4_S_CBRANCH_SCC0    .exit

    R4_S_ADD_CO_U32      62, 60, 63                 ; b = b0 + t
    ; x_hc[b] -> s[4:5]
    R4_S_MUL_I32         38, 62, 26
    R4_S_MUL_HI_U32      39, 62, 26
    R4_S_LOAD_B64        4,  0,  32
    R4_S_WAIT_KMCNT      0
    R4_S_ADD_CO_U32      4,  4,  38
    R4_S_ADD_CO_CI_U32   5,  5,  39

    ; out_h[b] -> s[8:9]
    R4_S_MUL_I32         38, 62, 28
    R4_S_MUL_HI_U32      39, 62, 28
    R4_S_ADD_CO_U32      8,  42, 38
    R4_S_ADD_CO_CI_U32   9,  43, 39

    ; Load cpre[b] from ptr5 or LDS[384 + t*16] -> s32..s35
    R4_S_OR_B32          38, 6, 7
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m1b_cp_lds
    R4_S_LSHL_B32        38, 62, R_IMM(4)
    R4_S_ADD_CO_U32      12, 6, 38
    R4_S_ADD_CO_CI_U32   13, 7, R_IMM(0)
    R4_S_LOAD_B128       32, 12, 0
    R4_S_WAIT_KMCNT      0
    R4_S_BRANCH          .m1b_cp_ok
.m1b_cp_lds:
    R4_S_LSHL_B32        38, 63, R_IMM(4)
    R4_V_MOV_B32_E32     3, 38
    R4_DS_LOAD_B32       4, 3, 384
    R4_DS_LOAD_B32       5, 3, 388
    R4_DS_LOAD_B32       6, 3, 392
    R4_DS_LOAD_B32       7, 3, 396
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 32, 4
    R4_V_READFIRSTLANE_B32 33, 5
    R4_V_READFIRSTLANE_B32 34, 6
    R4_V_READFIRSTLANE_B32 35, 7
.m1b_cp_ok:

    R4_S_ADD_CO_U32      12, 4,  28
    R4_S_ADD_CO_CI_U32   13, 5,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 12, 28
    R4_S_ADD_CO_CI_U32   15, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 14, 28
    R4_S_ADD_CO_CI_U32   17, 15, R_IMM(0)

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
.m1b_col_lp:
    R4_V_CMP_GT_U32_E32  28, 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m1b_col_done
    R4_GLOBAL_LOAD_B128  8,  3, 4,  0
    R4_GLOBAL_LOAD_B128  12, 3, 12, 0
    R4_GLOBAL_LOAD_B128  16, 3, 14, 0
    R4_GLOBAL_LOAD_B128  20, 3, 16, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     24, 32, 8
    R4_V_MUL_F32_E32     25, 32, 9
    R4_V_MUL_F32_E32     26, 32, 10
    R4_V_MUL_F32_E32     27, 32, 11
    R4_V_FMAC_F32_E32    24, 33, 12
    R4_V_FMAC_F32_E32    25, 33, 13
    R4_V_FMAC_F32_E32    26, 33, 14
    R4_V_FMAC_F32_E32    27, 33, 15
    R4_V_FMAC_F32_E32    24, 34, 16
    R4_V_FMAC_F32_E32    25, 34, 17
    R4_V_FMAC_F32_E32    26, 34, 18
    R4_V_FMAC_F32_E32    27, 34, 19
    R4_V_FMAC_F32_E32    24, 35, 20
    R4_V_FMAC_F32_E32    25, 35, 21
    R4_V_FMAC_F32_E32    26, 35, 22
    R4_V_FMAC_F32_E32    27, 35, 23
    R4_V_FMAC_F32_E32    4, R_VSRC(24), 24
    R4_V_FMAC_F32_E32    4, R_VSRC(25), 25
    R4_V_FMAC_F32_E32    4, R_VSRC(26), 26
    R4_V_FMAC_F32_E32    4, R_VSRC(27), 27
    R4_GLOBAL_STORE_B128 3, 24, 8, 0
    R4_V_ADD_NC_U32_E32  3, 30, 3
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BRANCH          .m1b_col_lp
.m1b_col_done:
    R4_S_MOV_B32         S_EXEC_LO, 29

    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_LSHL_B32        38, 24, R_IMM(2)
    R4_V_MOV_B32_E32     3, 38
    R4_DS_STORE_B32      3, 4, 448
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1b_wait_rsu
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_DS_LOAD_B32       4, 3, 448
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_CVT_F32_U32_E32 6, 20
    R4_RCP_NR_F32        7, 6, 12
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_ADD_F32_E32     4, 22, 4
    R4_RSQ_NR_F32        5, 4, 6, 7
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_STORE_B32      3, 5, 448
    R4_S_MOV_B32         S_EXEC_LO, 29
.m1b_wait_rsu:
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_STORECNT   0
    R4_S_BARRIER
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       5, 3, 448
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 36, 5

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 0
.m1b_norm_lp:
    R4_V_CMP_GT_U32_E32  28, 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m1b_norm_done
    R4_GLOBAL_LOAD_B128  8, 3, 8, 0
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m1b_nw_f32
    R4_GLOBAL_LOAD_B64   12, 5, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_LIT     15, 0xFFFF0000, 13
    R4_V_LSHLREV_B32_E32 14, R_IMM(16),  13
    R4_V_AND_B32_LIT     13, 0xFFFF0000, 12
    R4_V_LSHLREV_B32_E32 12, R_IMM(16),  12
    R4_S_BRANCH          .m1b_nw_apply
.m1b_nw_f32:
    R4_GLOBAL_LOAD_B128  12, 3, 10, 0
    R4_S_WAIT_LOADCNT    0
.m1b_nw_apply:
    R4_V_MUL_F32_E32     8,  36, 8
    R4_V_MUL_F32_E32     9,  36, 9
    R4_V_MUL_F32_E32     10, 36, 10
    R4_V_MUL_F32_E32     11, 36, 11
    R4_V_MUL_F32_E32     8,  R_VSRC(8),  12
    R4_V_MUL_F32_E32     9,  R_VSRC(9),  13
    R4_V_MUL_F32_E32     10, R_VSRC(10), 14
    R4_V_MUL_F32_E32     11, R_VSRC(11), 15
    R4_GLOBAL_STORE_B128 3, 8, 8, 0
    R4_V_ADD_NC_U32_E32  3, 30, 3
    R4_V_ADD_NC_U32_E32  5, 31, 5
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BRANCH          .m1b_norm_lp
.m1b_norm_done:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER
    R4_S_ADD_CO_U32      63, 63, R_IMM(1)
    R4_S_BRANCH          .m1b_p4_tok

; ============================================================================
; MODE 2: Batched hc_post (grid = B * 256, 1 WG per token b = wg_id)
;   ptr0=out_x_hc[B,4,D], ptr1=in_x_hc[B,4,D], ptr2=sublayer_out[B,D],
;   ptr3=post[B,4], ptr4=comb[B,4,4]
; ============================================================================
.mode2_hc_post:
    R4_S_CMP_LT_U32      2, 40
    R4_S_CBRANCH_SCC0    .exit

    R4_S_LOAD_B256       4,  0, 0                   ; out, in_x, y, post
    R4_S_LOAD_B64        12, 0, 32                  ; comb
    R4_S_WAIT_KMCNT      0

    ; Offset pointers by b
    R4_S_LSHL_B32        17, 41, R_IMM(2)           ; D * 4
    R4_S_LSHL_B32        18, 41, R_IMM(4)           ; 4 * D * 4
    R4_S_MUL_I32         14, 2, 18
    R4_S_MUL_HI_U32      15, 2, 18
    R4_S_ADD_CO_U32      4,  4, 14
    R4_S_ADD_CO_CI_U32   5,  5, 15
    R4_S_ADD_CO_U32      6,  6, 14
    R4_S_ADD_CO_CI_U32   7,  7, 15

    R4_S_MUL_I32         14, 2, 17
    R4_S_MUL_HI_U32      15, 2, 17
    R4_S_ADD_CO_U32      8,  8, 14
    R4_S_ADD_CO_CI_U32   9,  9, 15

    R4_S_LSHL_B32        14, 2, R_IMM(4)            ; b * 16
    R4_S_ADD_CO_U32      10, 10, 14
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LSHL_B32        14, 2, R_IMM(6)            ; b * 64
    R4_S_ADD_CO_U32      12, 12, 14
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_LOAD_B128       20, 10, 0                  ; post[0..3]
    R4_S_LOAD_B128       24, 12, 0                  ; comb[0]
    R4_S_LOAD_B128       28, 12, 16                 ; comb[1]
    R4_S_LOAD_B128       32, 12, 32                 ; comb[2]
    R4_S_LOAD_B128       36, 12, 48                 ; comb[3]
    R4_S_WAIT_KMCNT      0

    ; Stream pointers for in_x: s[6:7], s[10:11], s[12:13], s[14:15]
    R4_S_ADD_CO_U32      10, 6,  17
    R4_S_ADD_CO_CI_U32   11, 7,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 10, 17
    R4_S_ADD_CO_CI_U32   13, 11, R_IMM(0)
    R4_S_ADD_CO_U32      14, 12, 17
    R4_S_ADD_CO_CI_U32   15, 13, R_IMM(0)

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; tid * 16
    R4_S_MOV_B32_LIT     18, 4096                   ; 256 * 16

.m2_lp:
    R4_V_CMP_GT_U32_E32  17, 2
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m2_done

    R4_GLOBAL_LOAD_B128  4,  2, 8,  0               ; y
    R4_GLOBAL_LOAD_B128  8,  2, 6,  0               ; x0
    R4_GLOBAL_LOAD_B128  12, 2, 10, 0               ; x1
    R4_GLOBAL_LOAD_B128  16, 2, 12, 0               ; x2
    R4_GLOBAL_LOAD_B128  20, 2, 14, 0               ; x3
    R4_S_WAIT_LOADCNT    0

    R4_S_MOV_B32         48, 4
    R4_S_MOV_B32         49, 5
%assign _k 0
%rep 4
    R4_V_MUL_F32_E32     24, (20 + _k), 4
    R4_V_MUL_F32_E32     25, (20 + _k), 5
    R4_V_MUL_F32_E32     26, (20 + _k), 6
    R4_V_MUL_F32_E32     27, (20 + _k), 7
    R4_V_FMAC_F32_E32    24, (24 + _k), 8
    R4_V_FMAC_F32_E32    25, (24 + _k), 9
    R4_V_FMAC_F32_E32    26, (24 + _k), 10
    R4_V_FMAC_F32_E32    27, (24 + _k), 11
    R4_V_FMAC_F32_E32    24, (28 + _k), 12
    R4_V_FMAC_F32_E32    25, (28 + _k), 13
    R4_V_FMAC_F32_E32    26, (28 + _k), 14
    R4_V_FMAC_F32_E32    27, (28 + _k), 15
    R4_V_FMAC_F32_E32    24, (32 + _k), 16
    R4_V_FMAC_F32_E32    25, (32 + _k), 17
    R4_V_FMAC_F32_E32    26, (32 + _k), 18
    R4_V_FMAC_F32_E32    27, (32 + _k), 19
    R4_V_FMAC_F32_E32    24, (36 + _k), 20
    R4_V_FMAC_F32_E32    25, (36 + _k), 21
    R4_V_FMAC_F32_E32    26, (36 + _k), 22
    R4_V_FMAC_F32_E32    27, (36 + _k), 23
    R4_GLOBAL_STORE_B128 2, 24, 48, 0
%if _k < 3
    R4_S_ADD_CO_U32      48, 48, 17
    R4_S_ADD_CO_CI_U32   49, 49, R_IMM(0)
%endif
%assign _k (_k + 1)
%endrep

    R4_V_ADD_NC_U32_E32  2, 18, 2
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_BRANCH          .m2_lp
.m2_done:
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_ENDPGM

; ============================================================================
; MODE 3: Batched gate_logits (sub=0) & router_top6 (sub=1)
;   sub=0: ptr0=logits[B,E], ptr1=x[B,D], ptr2=gate_w[E,D], param0=E, flags=dtype
;          grid = B * ((E+7)/8) * 256 (8 waves = 8 experts per WG for token b)
;   sub=1: ptr0=topk_ids[B,6], ptr1=topk_w[B,6], ptr2=logits[B,E], ptr3=bias[E]
;          param0=E (0->384), fparam0=route_scale (0->1.5f), grid = ((B+7)/8) * 256
; ============================================================================
.mode3_router:
    R4_S_CMP_EQ_U32      44, R_IMM(1)
    R4_S_CBRANCH_SCC1    .m3_top6
    R4_S_CMP_EQ_U32      44, R_IMM(2)
    R4_S_CBRANCH_SCC1    .m3_logits8

    ; --- sub=0: Batched gate_logits (1 Wave32 per (b, e), zero LDS!) ---
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=logits, s[6:7]=x
    R4_S_LOAD_B64        8, 0, 16                   ; s[8:9]=gate_w
    R4_S_WAIT_KMCNT      0

    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; lane
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0
    R4_V_READFIRSTLANE_B32 13, 2                    ; wave (0..7)

    ; wgs_per_tok = (E + 7) >> 3; b = wg_id / wgs_per_tok; eb = wg_id % wgs_per_tok
    R4_S_ADD_CO_U32      14, 42, R_IMM(7)
    R4_S_LSHR_B32        14, 14, R_IMM(3)
    R4_S_MOV_B32         15, R_IMM(0)               ; s15 = b
    R4_S_MOV_B32         16, 2                      ; s16 = eb
.m3_div_b:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .m3_div_b_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .m3_div_b
.m3_div_b_done:
    R4_S_CMP_LT_U32      15, 40
    R4_S_CBRANCH_SCC0    .exit
    R4_S_LSHL_B32        16, 16, R_IMM(3)
    R4_S_ADD_CO_U32      16, 16, 13                 ; s16 = e = eb*8 + wave
    R4_S_CMP_LT_U32      16, 42
    R4_S_CBRANCH_SCC0    .exit

    R4_S_AND_B32         12, 45, R_IMM(1)           ; 0=bf16, 1=f32
    R4_S_LSHL_B32        14, 41, R_IMM(2)           ; D * 4

    ; Advance x += b * D * 4
    R4_S_MUL_I32         17, 15, 14
    R4_S_MUL_HI_U32      18, 15, 14
    R4_S_ADD_CO_U32      6,  6,  17
    R4_S_ADD_CO_CI_U32   7,  7,  18

    ; Advance gate_w += e * (bf16 ? D*2 : D*4)
    R4_S_LSHL_B32        17, 41, R_IMM(1)
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3_ws_ok
    R4_S_MOV_B32         17, 14
.m3_ws_ok:
    R4_S_MUL_I32         18, 16, 17
    R4_S_MUL_HI_U32      19, 16, 17
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  19

    ; Advance logits += (b * E + e) * 4
    R4_S_MUL_I32         17, 15, 42
    R4_S_ADD_CO_U32      17, 17, 16
    R4_S_LSHL_B32        17, 17, R_IMM(2)
    R4_S_ADD_CO_U32      4,  4,  17
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; lane * 16
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 1             ; lane * 8
    R4_S_MOV_B32_LIT     18, 512                    ; 32 * 16
    R4_S_MOV_B32_LIT     19, 256                    ; 32 * 8

.m3_k_lp:
    R4_V_CMP_GT_U32_E32  14, 3
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m3_k_done
    R4_GLOBAL_LOAD_B128  8, 3, 6, 0
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m3_ld_f32
    R4_GLOBAL_LOAD_B64   12, 5, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_LIT     15, 0xFFFF0000, 13
    R4_V_LSHLREV_B32_E32 14, R_IMM(16),  13
    R4_V_AND_B32_LIT     13, 0xFFFF0000, 12
    R4_V_LSHLREV_B32_E32 12, R_IMM(16),  12
    R4_S_BRANCH          .m3_do_fma
.m3_ld_f32:
    R4_GLOBAL_LOAD_B128  12, 3, 8, 0
    R4_S_WAIT_LOADCNT    0
.m3_do_fma:
    R4_V_FMAC_F32_E32    4, R_VSRC(8),  12
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  13
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 15
    R4_V_ADD_NC_U32_E32  3, 18, 3
    R4_V_ADD_NC_U32_E32  5, 19, 5
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BRANCH          .m3_k_lp
.m3_k_done:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_WAVE32_SUM_F32    4, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_GLOBAL_STORE_B32  3, 4, 4, 0
    R4_S_ENDPGM

    ; --- sub=2: 8-Token Batched gate_logits (1 Wave32 = 8 tokens x 1 expert, 8x less DRAM!) ---
    ;   grid = ((B+7)/8) * ((E+7)/8) * 256, block_x = 256, lds = 256
.m3_logits8:
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=logits, s[6:7]=x
    R4_S_LOAD_B64        8, 0, 16                   ; s[8:9]=gate_w
    R4_S_WAIT_KMCNT      0

    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; lane
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0
    R4_V_READFIRSTLANE_B32 13, 2                    ; wave (0..7)

    ; eb_cnt = (E + 7) >> 3; bt = wg_id / eb_cnt; eb = wg_id % eb_cnt
    R4_S_ADD_CO_U32      14, 42, R_IMM(7)
    R4_S_LSHR_B32        14, 14, R_IMM(3)
    R4_S_MOV_B32         15, R_IMM(0)               ; bt
    R4_S_MOV_B32         16, 2                      ; eb
.m3b_div:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .m3b_div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .m3b_div
.m3b_div_done:
    R4_S_LSHL_B32        15, 15, R_IMM(3)           ; s15 = b0 = bt * 8
    R4_S_CMP_LT_U32      15, 40
    R4_S_CBRANCH_SCC0    .exit
    R4_S_LSHL_B32        16, 16, R_IMM(3)
    R4_S_ADD_CO_U32      16, 16, 13                 ; s16 = e = eb*8 + wave
    R4_S_CMP_LT_U32      16, 42
    R4_S_CBRANCH_SCC0    .exit

    R4_S_SUB_CO_U32      21, 40, 15                 ; B - b0
    PF_S_MIN_U32         21, 21, R_IMM(8)           ; s21 = n_tok (1..8)
    R4_S_AND_B32         12, 45, R_IMM(1)           ; 0=bf16, 1=f32
    R4_S_LSHL_B32        14, 41, R_IMM(2)           ; s14 = D * 4

    ; Advance gate_w += e * (bf16 ? D*2 : D*4)
    R4_S_LSHL_B32        17, 41, R_IMM(1)
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3b_ws_ok
    R4_S_MOV_B32         17, 14
.m3b_ws_ok:
    R4_S_MUL_I32         18, 16, 17
    R4_S_MUL_HI_U32      19, 16, 17
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  19

    ; Precompute 8 token x pointers in s[24:39], clamping b0+t to B-1
    R4_S_SUB_CO_U32      22, 40, R_IMM(1)           ; s22 = B - 1
%assign _t 0
%rep 8
    R4_S_ADD_CO_U32      17, 15, R_IMM(_t)
    PF_S_MIN_U32         17, 17, 22
    R4_S_MUL_I32         18, 17, 14
    R4_S_MUL_HI_U32      19, 17, 14
    R4_S_ADD_CO_U32      (24 + 2*_t), 6, 18
    R4_S_ADD_CO_CI_U32   (25 + 2*_t), 7, 19
%assign _t (_t + 1)
%endrep

    ; Zero 8 FP32 accumulators v4..v11
%assign _t 0
%rep 8
    R4_V_MOV_B32_E32     (4 + _t), R_IMM(0)
%assign _t (_t + 1)
%endrep

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; lane * 16
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 1             ; lane * 8
    R4_S_MOV_B32_LIT     18, 512
    R4_S_MOV_B32_LIT     19, 256

.m3b_k_lp:
    R4_V_CMP_GT_U32_E32  14, 3
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m3b_k_done

    ; Load gate_w[e, k..k+3] ONCE -> v12..v15
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m3b_ld_f32
    R4_GLOBAL_LOAD_B64   12, 2, 8, 0
    R4_GLOBAL_LOAD_B128  16, 3, 24, 0
    R4_GLOBAL_LOAD_B128  20, 3, 26, 0
    R4_GLOBAL_LOAD_B128  24, 3, 28, 0
    R4_GLOBAL_LOAD_B128  28, 3, 30, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_LIT     15, 0xFFFF0000, 13
    R4_V_LSHLREV_B32_E32 14, R_IMM(16),  13
    R4_V_AND_B32_LIT     13, 0xFFFF0000, 12
    R4_V_LSHLREV_B32_E32 12, R_IMM(16),  12
    R4_S_BRANCH          .m3b_fma0
.m3b_ld_f32:
    R4_GLOBAL_LOAD_B128  12, 3, 8,  0
    R4_GLOBAL_LOAD_B128  16, 3, 24, 0
    R4_GLOBAL_LOAD_B128  20, 3, 26, 0
    R4_GLOBAL_LOAD_B128  24, 3, 28, 0
    R4_GLOBAL_LOAD_B128  28, 3, 30, 0
    R4_S_WAIT_LOADCNT    0
.m3b_fma0:
    ; Load tokens 4..7 while FMACing tokens 0..3!
    R4_GLOBAL_LOAD_B128  32, 3, 32, 0
    R4_GLOBAL_LOAD_B128  36, 3, 34, 0
    R4_GLOBAL_LOAD_B128  40, 3, 36, 0
    R4_GLOBAL_LOAD_B128  44, 3, 38, 0
%assign _t 0
%rep 4
    R4_V_FMAC_F32_E32    (4 + _t), R_VSRC(16 + 4*_t), 12
    R4_V_FMAC_F32_E32    (4 + _t), R_VSRC(17 + 4*_t), 13
    R4_V_FMAC_F32_E32    (4 + _t), R_VSRC(18 + 4*_t), 14
    R4_V_FMAC_F32_E32    (4 + _t), R_VSRC(19 + 4*_t), 15
%assign _t (_t + 1)
%endrep
    R4_S_WAIT_LOADCNT    0
%assign _t 0
%rep 4
    R4_V_FMAC_F32_E32    (8 + _t), R_VSRC(32 + 4*_t), 12
    R4_V_FMAC_F32_E32    (8 + _t), R_VSRC(33 + 4*_t), 13
    R4_V_FMAC_F32_E32    (8 + _t), R_VSRC(34 + 4*_t), 14
    R4_V_FMAC_F32_E32    (8 + _t), R_VSRC(35 + 4*_t), 15
%assign _t (_t + 1)
%endrep
    R4_V_ADD_NC_U32_E32  3, 18, 3
    R4_V_ADD_NC_U32_E32  2, 19, 2
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BRANCH          .m3b_k_lp
.m3b_k_done:
    R4_S_MOV_B32         S_EXEC_LO, 20

%assign _t 0
%rep 8
    R4_WAVE32_SUM_F32    (4 + _t), 12
%assign _t (_t + 1)
%endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit

    ; Advance logits += (b0 * E + e) * 4, row stride = E * 4 (s22)
    R4_S_MUL_I32         17, 15, 42
    R4_S_ADD_CO_U32      17, 17, 16
    R4_S_LSHL_B32        17, 17, R_IMM(2)
    R4_S_ADD_CO_U32      4,  4,  17
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_LSHL_B32        22, 42, R_IMM(2)
    R4_V_MOV_B32_E32     3, R_IMM(0)

%assign _t 0
%rep 8
    R4_S_CMP_LT_U32      R_IMM(_t), 21
    R4_S_CBRANCH_SCC0    .exit
    R4_GLOBAL_STORE_B32  3, (4 + _t), 4, 0
%if _t < 7
    R4_S_ADD_CO_U32      4, 4, 22
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
%endif
%assign _t (_t + 1)
%endrep
    R4_S_ENDPGM

    ; --- sub=1: Batched router_top6 (1 Wave32 per token b = wg_id*8 + wave) ---
.m3_top6:
    R4_V_AND_B32_E32     40, R_IMM(31), 0           ; v40 = lane (0..31)
    R4_V_LSHRREV_B32_E32 41, R_IMM(5),  0
    R4_V_READFIRSTLANE_B32 13, 41                   ; wave (0..7)
    R4_S_LSHL_B32        14, 2, R_IMM(3)
    R4_S_ADD_CO_U32      14, 14, 13                 ; s14 = b
    R4_S_CMP_LT_U32      14, 40
    R4_S_CBRANCH_SCC0    .exit

    R4_S_LOAD_B256       4, 0, 0                    ; topk_ids, topk_w, logits, bias
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         18, 46                     ; route_scale
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m3t_scale_ok
    R4_S_MOV_B32_LIT     18, 0x3FC00000             ; 1.5f
.m3t_scale_ok:
    R4_S_MOV_B32         19, 42                     ; E
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m3t_E_ok
    R4_S_MOV_B32_LIT     19, 384
.m3t_E_ok:
    R4_S_OR_B32          24, 10, 11                 ; bias != 0

    ; Offset topk_ids/topk_w by b*24, logits by b*E*4
    R4_S_MUL_I32         15, 14, R_IMM(24)
    R4_S_ADD_CO_U32      4,  4, 15
    R4_S_ADD_CO_CI_U32   5,  5, R_IMM(0)
    R4_S_ADD_CO_U32      6,  6, 15
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_MUL_I32         15, 14, 19
    R4_S_LSHL_B32        15, 15, R_IMM(2)
    R4_S_ADD_CO_U32      8,  8, 15
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 40            ; lane * 4
    R4_S_MOV_B32_LIT     20, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     21, 0x3F317218             ; ln(2)
    R4_S_MOV_B32_LIT     22, 0xFF800000             ; -inf

    R4_V_MOV_B32_E32     39, R_VSRC(40)
%assign _j 0
%rep 12
    R4_V_CMP_GT_U32_E32  19, 39
    R4_V_MOV_B32_E32     (4  + _j), R_IMM(0)
    R4_V_MOV_B32_E32     (16 + _j), 22
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m3t_skip_%[_j]
    R4_GLOBAL_LOAD_B32   28, 1, 8, (_j * 128)
    R4_V_MOV_B32_E32     29, R_IMM(0)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3t_nb_%[_j]
    R4_GLOBAL_LOAD_B32   29, 1, 10, (_j * 128)
.m3t_nb_%[_j]:
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_LIT     30, 0x7FFFFFFF, 28
    R4_V_MUL_F32_E32     30, 20, 30
    R4_V_EXP_F32_E32     30, R_VSRC(30)
    R4_V_ADD_F32_E32     31, R_F1, 30
    R4_V_LOG_F32_E32     32, R_VSRC(31)
    R4_V_MUL_F32_E32     32, 21, 32
    R4_V_ADD_F32_E32     33, R_FN1, 31
    R4_RCP_NR_F32        34, 33, 35
    R4_V_MUL_F32_E32     32, R_VSRC(32), 34
    R4_V_MUL_F32_E32     32, R_VSRC(30), 32
    R4_V_CMP_EQ_F32_E32  R_F1, 31
    R4_V_CNDMASK_B32_E32 32, R_VSRC(32), 30
    R4_V_MAX_NUM_F32_E32 33, R_IMM(0), 28
    R4_V_ADD_F32_E32     33, R_VSRC(33), 32
    R4_V_SQRT_F32_E32    (4 + _j), R_VSRC(33)
    R4_V_ADD_F32_E32     (16 + _j), R_VSRC(4 + _j), 29
.m3t_skip_%[_j]:
    R4_S_MOV_B32         S_EXEC_LO, 23
%if _j < 11
    R4_V_ADD_NC_U32_E32  39, R_IMM(32), 39
%endif
%assign _j (_j + 1)
%endrep

    R4_V_MOV_B32_E32     2, R_NEG(1)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_V_MOV_B32_E32     38, 22
    R4_S_MOV_B32         25, R_IMM(0)
    R4_V_MOV_B32_E32     37, R_IMM(0)

.m3t_lp:
    R4_V_MOV_B32_E32     28, R_VSRC(16)
    R4_V_MOV_B32_E32     29, R_VSRC(40)
    R4_V_MOV_B32_E32     30, R_VSRC(4)
    R4_V_MOV_B32_E32     31, R_VSRC(40)
%assign _j 1
%rep 11
    R4_V_ADD_NC_U32_E32  31, R_IMM(32), 31
    R4_V_CMP_GT_F32_E32  R_VSRC(16 + _j), 28
    R4_V_CNDMASK_B32_E32 28, R_VSRC(28), (16 + _j)
    R4_V_CNDMASK_B32_E32 29, R_VSRC(29), 31
    R4_V_CNDMASK_B32_E32 30, R_VSRC(30), (4 + _j)
%assign _j (_j + 1)
%endrep

%assign _st 16
%rep 5
    R4_V_XOR_B32_E32     32, R_IMM(_st), 40
    R4_V_LSHLREV_B32_E32 32, R_IMM(2), 32
    R4_DS_BPERMUTE_B32   33, 32, 28
    R4_DS_BPERMUTE_B32   34, 32, 29
    R4_DS_BPERMUTE_B32   35, 32, 30
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(33), 28
    R4_S_MOV_B32         26, S_VCC_LO
    R4_V_CMP_EQ_F32_E32  R_VSRC(33), 28
    R4_S_MOV_B32         27, S_VCC_LO
    R4_V_CMP_LT_U32_E32  R_VSRC(34), 29
    R4_S_AND_B32         27, 27, S_VCC_LO
    R4_S_OR_B32          S_VCC_LO, 26, 27
    R4_V_CNDMASK_B32_E32 28, R_VSRC(28), 33
    R4_V_CNDMASK_B32_E32 29, R_VSRC(29), 34
    R4_V_CNDMASK_B32_E32 30, R_VSRC(30), 35
%assign _st (_st >> 1)
%endrep

    R4_ROUTER_BROADCAST_MASK_WINNER 29, 30, 26, 27, 40, 31, 16, 12, 38

    R4_V_CMP_EQ_U32_E32  25, 40
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 29
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 30
    R4_V_ADD_F32_E32     37, R_VSRC(37), 30

    R4_S_ADD_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_LT_U32      25, R_IMM(6)
    R4_S_CBRANCH_SCC1    .m3t_lp

    R4_V_ADD_F32_LIT     37, 0x1E3CE508, 37
    R4_RCP_NR_F32        36, 37, 35
    R4_V_MUL_F32_E32     3, R_VSRC(3), 36
    R4_V_MUL_F32_E32     3, 18, 3

    R4_V_CMP_GT_U32_E32  R_IMM(6), 40
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_GLOBAL_STORE_B32  1, 3, 6, 0
    R4_S_ENDPGM

; ============================================================================
; MODE 4: Batched engram_dequant_mxfp8 (sub=0) & engram_apply (sub=1)
;   sub=0: ptr0=out_f32[B,n_elems], ptr1=raw_w[B,n_elems], ptr2=raw_s[B,n_elems/32]
;          param0=n_elems (6144), grid = ((B*n_elems/4 + 255)/256) * 256
;   sub=1: ptr0=out_x_hc[B,4,D], ptr1=x_hc[B,4,D], ptr2=kv[B,5,D],
;          ptr3=q_w[4,D], ptr4=k_w[4,D](opt), flags=dtype, fparam0=eps
;          grid = B * 4 * 256 (b = wg_id >> 2, stream j = wg_id & 3)
; ============================================================================
.mode4_engram:
    R4_S_CMP_EQ_U32      44, R_IMM(1)
    R4_S_CBRANCH_SCC1    .m4_apply

    ; --- sub=0: Batched MXFP8 dequant ---
    R4_S_LOAD_B128       4, 0, 0                    ; out_f32, raw_w
    R4_S_LOAD_B64        8, 0, 16                   ; raw_s
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         10, 40, 42                 ; total_elems = B * n_elems
    R4_S_LSHR_B32        11, 10, R_IMM(2)           ; total_quads = total_elems / 4
    R4_S_LSHL_B32        12, 2,  R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; v1 = q
    R4_V_CMP_GT_U32_E32  11, 1
    R4_S_AND_SAVEEXEC_B32 12, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit

    R4_S_MOV_B32_LIT     16, 120
    R4_S_MOV_B32_LIT     17, 0x3B000000
    R4_S_MOV_B32_LIT     18, 0x7F
    R4_V_MOV_B32_LIT     19, 0x7FC00000

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1
    R4_V_LSHRREV_B32_E32 3, R_IMM(3), 1
    R4_GLOBAL_LOAD_B32   4, 2, 6, 0
    R4_GLOBAL_LOAD_U8    5, 3, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 6, R_IMM(23), 5
    R4_V_MOV_B32_LIT     7, 0x00400000
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7
    R4_S_MOV_B32_LIT     13, 255
    R4_V_CMP_EQ_U32_E32  13, 5
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 19

    R4_V_AND_B32_LIT     7, 0x000000FF, 4
    DECODE_E4M3_SCALED   8, 7, 6
    R4_V_BFE_U32         7, R_VSRC(4), R_IMM(8),  R_IMM(8)
    DECODE_E4M3_SCALED   9, 7, 6
    R4_V_BFE_U32         7, R_VSRC(4), R_IMM(16), R_IMM(8)
    DECODE_E4M3_SCALED   10, 7, 6
    R4_V_LSHRREV_B32_E32 7, R_IMM(24), 4
    DECODE_E4M3_SCALED   11, 7, 6

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1
    R4_GLOBAL_STORE_B128 2, 8, 4, 0
    R4_S_ENDPGM

    ; --- sub=1: Batched engram_apply (b = wg_id >> 2, j = wg_id & 3) ---
.m4_apply:
    R4_S_LSHR_B32        29, 2, R_IMM(2)            ; s29 = b
    R4_S_AND_B32         2,  2, R_IMM(3)            ; s2  = stream j (0..3)
    R4_S_CMP_LT_U32      29, 40
    R4_S_CBRANCH_SCC0    .exit

    R4_S_LOAD_B256       4,  0, 0                   ; out, x, kv, q_w
    R4_S_LOAD_B64        12, 0, 32                  ; k_w
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         14, 41                     ; D
    R4_S_MOV_B32         15, 45                     ; flags
    R4_S_MOV_B32         16, 46                     ; eps
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m4a_eps_ok
    R4_S_MOV_B32_LIT     16, 0x1E3CE508
.m4a_eps_ok:

    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0
    R4_V_READFIRSTLANE_B32 17, 2                    ; wave (0..7)

    R4_S_AND_B32         15, 15, R_IMM(1)
    R4_S_OR_B32          18, 12, 13
    R4_S_LSHL_B32        19, 14, R_IMM(2)           ; D * 4
    R4_S_LSHL_B32        20, 14, R_IMM(1)           ; D * 2

    ; Offset out, x by b * 4*D*4; kv by b * 5*D*4
    R4_S_LSHL_B32        21, 19, R_IMM(2)           ; 4*D*4
    R4_S_MUL_I32         22, 29, 21
    R4_S_MUL_HI_U32      23, 29, 21
    R4_S_ADD_CO_U32      4,  4, 22
    R4_S_ADD_CO_CI_U32   5,  5, 23
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, 23

    R4_S_MUL_I32         24, 19, R_IMM(5)           ; 5*D*4
    R4_S_MUL_I32         22, 29, 24
    R4_S_MUL_HI_U32      23, 29, 24
    R4_S_ADD_CO_U32      8,  8, 22
    R4_S_ADD_CO_CI_U32   9,  9, 23

    ; Shared value ptr = kv[b] + 4*D*4 -> s[22:23]
    R4_S_ADD_CO_U32      22, 8, 21
    R4_S_ADD_CO_CI_U32   23, 9, R_IMM(0)

    ; Offset out, x, kv by j * D*4
    R4_S_MUL_I32         21, 2, 19
    R4_S_ADD_CO_U32      4,  4, 21
    R4_S_ADD_CO_CI_U32   5,  5, R_IMM(0)
    R4_S_ADD_CO_U32      6,  6, 21
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, 21
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)

    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m4a_qw_f32
    R4_S_MUL_I32         21, 2, 20
.m4a_qw_f32:
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 21
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Pass 1: reduce sh, sk, sd
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 0
    R4_S_MOV_B32_LIT     24, 4096
    R4_S_MOV_B32_LIT     25, 2048

.m4a_red_lp:
    R4_V_CMP_GT_U32_E32  19, 3
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m4a_red_done
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 8, 0
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m4a_bf16
    R4_GLOBAL_LOAD_B128  16, 3, 10, 0
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m4a_wf32
    R4_GLOBAL_LOAD_B128  20, 3, 12, 0
.m4a_wf32:
    R4_S_WAIT_LOADCNT    0
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m4a_qk_ok
    R4_V_MUL_F32_E32     16, R_VSRC(16), 20
    R4_V_MUL_F32_E32     17, R_VSRC(17), 21
    R4_V_MUL_F32_E32     18, R_VSRC(18), 22
    R4_V_MUL_F32_E32     19, R_VSRC(19), 23
    R4_S_BRANCH          .m4a_qk_ok
.m4a_bf16:
    R4_GLOBAL_LOAD_B64   16, 7, 10, 0
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m4a_wbf16
    R4_GLOBAL_LOAD_B64   20, 7, 12, 0
.m4a_wbf16:
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_LIT     19, 0xFFFF0000, 17
    R4_V_LSHLREV_B32_E32 18, R_IMM(16),  17
    R4_V_AND_B32_LIT     17, 0xFFFF0000, 16
    R4_V_LSHLREV_B32_E32 16, R_IMM(16),  16
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m4a_qk_ok
    R4_V_AND_B32_LIT     23, 0xFFFF0000, 21
    R4_V_LSHLREV_B32_E32 22, R_IMM(16),  21
    R4_V_AND_B32_LIT     21, 0xFFFF0000, 20
    R4_V_LSHLREV_B32_E32 20, R_IMM(16),  20
    R4_V_MUL_F32_E32     16, R_VSRC(16), 20
    R4_V_MUL_F32_E32     17, R_VSRC(17), 21
    R4_V_MUL_F32_E32     18, R_VSRC(18), 22
    R4_V_MUL_F32_E32     19, R_VSRC(19), 23
.m4a_qk_ok:
    R4_V_FMAC_F32_E32    4, R_VSRC(8),  8
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  9
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 10
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 11
    R4_V_FMAC_F32_E32    5, R_VSRC(12), 12
    R4_V_FMAC_F32_E32    5, R_VSRC(13), 13
    R4_V_FMAC_F32_E32    5, R_VSRC(14), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 15
    R4_V_MUL_F32_E32     24, R_VSRC(8),  16
    R4_V_MUL_F32_E32     25, R_VSRC(9),  17
    R4_V_MUL_F32_E32     26, R_VSRC(10), 18
    R4_V_MUL_F32_E32     27, R_VSRC(11), 19
    R4_V_FMAC_F32_E32    6, R_VSRC(24), 12
    R4_V_FMAC_F32_E32    6, R_VSRC(25), 13
    R4_V_FMAC_F32_E32    6, R_VSRC(26), 14
    R4_V_FMAC_F32_E32    6, R_VSRC(27), 15
    R4_V_ADD_NC_U32_E32  3, 24, 3
    R4_V_ADD_NC_U32_E32  7, 25, 7
    R4_S_MOV_B32         S_EXEC_LO, 26
    R4_S_BRANCH          .m4a_red_lp
.m4a_red_done:
    R4_S_MOV_B32         S_EXEC_LO, 26

    R4_WAVE32_SUM_F32    4, 8
    R4_WAVE32_SUM_F32    5, 8
    R4_WAVE32_SUM_F32    6, 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_LSHL_B32        27, 17, R_IMM(2)
    R4_V_MOV_B32_E32     3, 27
    R4_DS_STORE_B32      3, 4, 0
    R4_DS_STORE_B32      3, 5, 32
    R4_DS_STORE_B32      3, 6, 64
    R4_S_MOV_B32         S_EXEC_LO, 26
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m4a_wait_g
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_DS_LOAD_B32       4, 3, 0
    R4_DS_LOAD_B32       5, 3, 32
    R4_DS_LOAD_B32       6, 3, 64
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 26
    R4_WAVE32_SUM_F32    4, 8
    R4_WAVE32_SUM_F32    5, 8
    R4_WAVE32_SUM_F32    6, 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_V_CVT_F32_U32_E32 8, 14
    R4_RCP_NR_F32        9, 8, 10
    R4_RSQ_NR_F32        10, 8, 11, 12
    R4_V_MUL_F32_E32     4, R_VSRC(4), 9
    R4_V_ADD_F32_E32     4, 16, 4
    R4_RSQ_NR_F32        11, 4, 12, 13
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     5, 16, 5
    R4_RSQ_NR_F32        12, 5, 13, 14
    R4_V_MUL_F32_E32     11, R_VSRC(11), 12
    R4_V_MUL_F32_E32     6,  R_VSRC(6),  11
    R4_V_MUL_F32_E32     6,  R_VSRC(6),  10
    R4_V_AND_B32_LIT     13, 0x7FFFFFFF, 6
    R4_V_MAX_NUM_F32_LIT 13, 0x358637BD, 13
    R4_V_SQRT_F32_E32    13, R_VSRC(13)
    R4_V_MUL_F32_LIT     14, 0x3FB8AA3B, 13
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_ADD_F32_E32     14, R_F1, 14
    R4_V_RCP_F32_E32     15, R_VSRC(14)
    R4_V_SUB_F32_E32     16, R_F1, 15
    R4_V_CMP_GT_F32_E32  R_IMM(0), 6
    R4_V_CNDMASK_B32_E32 15, R_VSRC(16), 15
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_STORE_B32      3, 15, 96
    R4_S_MOV_B32         S_EXEC_LO, 26
.m4a_wait_g:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       15, 3, 96
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 28, 15

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
.m4a_add_lp:
    R4_V_CMP_GT_U32_E32  19, 3
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m4a_add_done
    R4_GLOBAL_LOAD_B128  8,  3, 6,  0
    R4_GLOBAL_LOAD_B128  12, 3, 22, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    8,  28, 12
    R4_V_FMAC_F32_E32    9,  28, 13
    R4_V_FMAC_F32_E32    10, 28, 14
    R4_V_FMAC_F32_E32    11, 28, 15
    R4_GLOBAL_STORE_B128 3,  8,  4, 0
    R4_V_ADD_NC_U32_E32  3,  24, 3
    R4_S_MOV_B32         S_EXEC_LO, 26
    R4_S_BRANCH          .m4a_add_lp
.m4a_add_done:
    R4_S_MOV_B32         S_EXEC_LO, 26
    R4_S_ENDPGM

; ============================================================================
; MODE 5: Batched swiglu_clamp (sub=0), vec_add (sub=1),
;         moe_slot_reduce (sub=2), split_k_reduce (sub=3)
; ============================================================================
.mode5_reduce:
    R4_S_CMP_EQ_U32      44, R_IMM(2)
    R4_S_CBRANCH_SCC1    .m5_moe_reduce
    R4_S_CMP_EQ_U32      44, R_IMM(3)
    R4_S_CBRANCH_SCC1    .m5_splitk_reduce
    R4_S_CMP_EQ_U32      44, R_IMM(4)
    R4_S_CBRANCH_SCC1    .m5_lm_scatter_add

    ; --- sub=0 (swiglu_clamp) & sub=1 (vec_add) over total = B * D elements ---
    R4_S_LOAD_B128       4, 0, 0                    ; out, in_a
    R4_S_LOAD_B64        8, 0, 16                   ; in_b
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         10, 40, 41                 ; B * D
    R4_S_LSHR_B32        13, 10, R_IMM(2)           ; (B * D) / 4
    R4_S_LSHL_B32        14, 2,  R_IMM(8)
    R4_V_ADD_NC_U32_E32  1,  14, 0
    R4_V_CMP_GT_U32_E32  13, 1
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1
    R4_GLOBAL_LOAD_B128  4, 2, 6, 0
    R4_GLOBAL_LOAD_B128  8, 2, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_EQ_U32      44, R_IMM(1)
    R4_S_CBRANCH_SCC1    .m5_do_add

    R4_S_MOV_B32         12, 46                     ; limit_bits
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m5_no_clamp
    R4_S_XOR_B32_LIT     15, 12, 0x80000000
%assign _k 0
%rep 4
    R4_V_MIN_NUM_F32_E32 (4 + _k), 12, (4 + _k)
    R4_V_MIN_NUM_F32_E32 (8 + _k), 12, (8 + _k)
    R4_V_MAX_NUM_F32_E32 (8 + _k), 15, (8 + _k)
%assign _k (_k + 1)
%endrep
.m5_no_clamp:
    R4_S_MOV_B32_LIT     16, 0xBFB8AA3B
%assign _k 0
%rep 4
    R4_V_MUL_F32_E32     12, 16, (4 + _k)
    R4_V_EXP_F32_E32     12, R_VSRC(12)
    R4_V_ADD_F32_E32     12, R_F1, 12
    R4_V_RCP_F32_E32     13, R_VSRC(12)
    R4_V_MUL_F32_E32     (4 + _k), R_VSRC(4 + _k), 13
    R4_V_MUL_F32_E32     (4 + _k), R_VSRC(4 + _k), (8 + _k)
%assign _k (_k + 1)
%endrep
    R4_GLOBAL_STORE_B128 2, 4, 4, 0
    R4_S_ENDPGM

.m5_do_add:
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11
    R4_GLOBAL_STORE_B128 2, 4, 4, 0
    R4_S_ENDPGM

    ; --- sub=2: Batched moe_slot_reduce (grid = B * 256, 1 WG per token b = wg_id) ---
    ;   out[b,h] = sum_{s=0..topk-1} (topk_w ? topk_w[b,s] : 1) * dn_slot[b,s,h]
    ;              + (shared ? shared[b,h] : 0)
    ;   ptr0=out[B,D], ptr1=dn_slot[B,topk,D], ptr2=shared[B,D](opt), ptr3=topk_w[B,topk](opt)
.m5_moe_reduce:
    R4_S_CMP_LT_U32      2, 40
    R4_S_CBRANCH_SCC0    .exit

    R4_S_LOAD_B256       4, 0, 0                    ; out, dn_slot, shared, topk_w
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        14, 41, R_IMM(2)           ; s14 = D * 4 (row bytes)
    R4_S_MOV_B32         15, 42                     ; s15 = topk (e.g. 6)
    R4_S_OR_B32          16, 8,  9                  ; s16 = (shared != NULL)
    R4_S_OR_B32          17, 10, 11                 ; s17 = (topk_w != NULL)

    ; Offset out += b*D*4, shared += b*D*4
    R4_S_MUL_I32         18, 2, 14
    R4_S_MUL_HI_U32      19, 2, 14
    R4_S_ADD_CO_U32      4,  4, 18
    R4_S_ADD_CO_CI_U32   5,  5, 19
    R4_S_ADD_CO_U32      8,  8, 18
    R4_S_ADD_CO_CI_U32   9,  9, 19

    ; Offset dn_slot += b * topk * D * 4
    R4_S_MUL_I32         20, 2,  15                 ; b * topk
    R4_S_MUL_I32         18, 20, 14
    R4_S_MUL_HI_U32      19, 20, 14
    R4_S_ADD_CO_U32      6,  6,  18
    R4_S_ADD_CO_CI_U32   7,  7,  19

    ; Offset topk_w += b * topk * 4
    R4_S_LSHL_B32        18, 20, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; tid * 16
    R4_S_MOV_B32_LIT     21, 4096                   ; 256 * 16

.m5r_col_lp:
    R4_V_CMP_GT_U32_E32  14, 2
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m5r_done

    ; Init acc = shared[b, c..c+3] or 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m5r_ld_sh
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_BRANCH          .m5r_slot_init
.m5r_ld_sh:
    R4_GLOBAL_LOAD_B128  4, 2, 8, 0
    R4_S_WAIT_LOADCNT    0

.m5r_slot_init:
    R4_S_MOV_B32         24, 6                      ; cur_dn_ptr lo
    R4_S_MOV_B32         25, 7                      ; cur_dn_ptr hi
    R4_S_MOV_B32         26, 10                     ; cur_w_ptr lo
    R4_S_MOV_B32         27, 11                     ; cur_w_ptr hi
    R4_S_MOV_B32         28, R_IMM(0)               ; s = 0 .. topk - 1

.m5r_slot_lp:
    R4_S_CMP_LT_U32      28, 15
    R4_S_CBRANCH_SCC0    .m5r_slot_done
    R4_GLOBAL_LOAD_B128  8, 2, 24, 0
    R4_S_MOV_B32_LIT     29, 0x3F800000             ; 1.0f
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m5r_no_w
    R4_S_LOAD_B32        29, 26, 0
    R4_S_WAIT_KMCNT      0
.m5r_no_w:
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, 29, 8
    R4_V_FMAC_F32_E32    5, 29, 9
    R4_V_FMAC_F32_E32    6, 29, 10
    R4_V_FMAC_F32_E32    7, 29, 11

    R4_S_ADD_CO_U32      24, 24, 14
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, R_IMM(4)
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_BRANCH          .m5r_slot_lp

.m5r_slot_done:
    R4_GLOBAL_STORE_B128 2, 4, 4, 0
    R4_V_ADD_NC_U32_E32  2, 21, 2
    R4_S_MOV_B32         S_EXEC_LO, 22
    R4_S_BRANCH          .m5r_col_lp
.m5r_done:
    R4_S_MOV_B32         S_EXEC_LO, 22
    R4_S_ENDPGM

    ; --- sub=3: Batched split_k_reduce (grid = ((B*D/4 + 255)/256) * 256) ---
    ;   ptr0=out[B,D], ptr1=partials[split_k, ...], param0=split_k, param1=split_stride_bytes (0->B*D*4)
.m5_splitk_reduce:
    R4_S_LOAD_B128       4,  0, 0                   ; out, partials
    R4_S_LOAD_B32        12, 0, 112                 ; s12 = param1 (+0x70) = split_stride_bytes
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         10, 40, 41                 ; B * D
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m5s_str_ok
    R4_S_LSHL_B32        12, 10, R_IMM(2)
.m5s_str_ok:
    R4_S_LSHR_B32        13, 10, R_IMM(2)
    R4_S_LSHL_B32        14, 2,  R_IMM(8)
    R4_V_ADD_NC_U32_E32  1,  14, 0
    R4_V_CMP_GT_U32_E32  13, 1
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_MOV_B32         15, R_IMM(0)
.m5s_lp:
    R4_S_CMP_LT_U32      15, 42                     ; s < split_k
    R4_S_CBRANCH_SCC0    .m5s_store
    R4_GLOBAL_LOAD_B128  8, 2, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .m5s_lp
.m5s_store:
    R4_GLOBAL_STORE_B128 2, 4, 4, 0
    R4_S_ENDPGM

    ; --- sub=4: Deterministic wave CSR scatter-add (grid = n_act * 256) ---
    ;   1 WG per active token k = wg_id in [0 .. B - 1]:
    ;     tok = tok_id[k], p in [tok_off[k] .. tok_off[k+1]):
    ;     lm_moe_out[tok, :] += dn_tmp[src_row[p], :]
    ;   ptr0=lm_moe_out[N,D], ptr1=dn_tmp[W,D], ptr2=tok_id[B],
    ;   ptr3=tok_off[B+1], ptr4=src_row[W]
.m5_lm_scatter_add:
    R4_S_CMP_LT_U32      2, 40
    R4_S_CBRANCH_SCC0    .exit

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=dn_tmp, s[8:9]=tok_id, s[10:11]=tok_off
    R4_S_LOAD_B64        12, 0, 32                  ; s[12:13]=src_row
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        14, 41, R_IMM(2)           ; s14 = D * 4 (row bytes)
    R4_S_LSHL_B32        15, 2,  R_IMM(2)           ; k * 4
    R4_S_ADD_CO_U32      8,  8,  15
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 15
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B32        16, 8,  0                  ; s16 = tok
    R4_S_LOAD_B32        18, 10, 0                  ; s18 = p_start
    R4_S_LOAD_B32        19, 10, 4                  ; s19 = p_end
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      18, 19
    R4_S_CBRANCH_SCC0    .exit

    ; dst_ptr = out + tok * D * 4
    R4_S_MUL_I32         20, 16, 14
    R4_S_MUL_HI_U32      21, 16, 14
    R4_S_ADD_CO_U32      4,  4,  20
    R4_S_ADD_CO_CI_U32   5,  5,  21

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; tid * 16
    R4_S_MOV_B32_LIT     22, 4096                   ; 256 * 16

.m5lm_col_lp:
    R4_V_CMP_GT_U32_E32  14, 2
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m5lm_done

    R4_GLOBAL_LOAD_B128  4, 2, 4, 0                 ; acc = lm_moe_out[tok, c..c+3]
    R4_S_WAIT_LOADCNT    0

    R4_S_MOV_B32         24, 18                     ; p = p_start
.m5lm_row_lp:
    R4_S_CMP_LT_U32      24, 19
    R4_S_CBRANCH_SCC0    .m5lm_store
    R4_S_LSHL_B32        25, 24, R_IMM(2)
    R4_S_ADD_CO_U32      26, 12, 25
    R4_S_ADD_CO_CI_U32   27, 13, R_IMM(0)
    R4_S_LOAD_B32        25, 26, 0                  ; s25 = src_row[p]
    R4_S_WAIT_KMCNT      0
    R4_S_MUL_I32         26, 25, 14
    R4_S_MUL_HI_U32      27, 25, 14
    R4_S_ADD_CO_U32      26, 6,  26
    R4_S_ADD_CO_CI_U32   27, 7,  27                 ; s[26:27] = dn_tmp + src_row * D * 4
    R4_GLOBAL_LOAD_B128  8,  2,  26, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .m5lm_row_lp

.m5lm_store:
    R4_GLOBAL_STORE_B128 2, 4, 4, 0
    R4_V_ADD_NC_U32_E32  2, 22, 2
    R4_S_MOV_B32         S_EXEC_LO, 23
    R4_S_BRANCH          .m5lm_col_lp
.m5lm_done:
    R4_S_MOV_B32         S_EXEC_LO, 23
    R4_S_ENDPGM

; ============================================================================
; MODE 6: Shared-KV 8-Head CSA/MLA Sparse Attention (exact FP32 parity)
;   1 WG (256 threads = 8 Wave32s) = 1 token x 8 heads (1 head group g = 0..7).
;   8 waves cooperatively load 8 KV rows into 8 KiB LDS (8x less KV DRAM &
;   topk_idx traffic, zero 4-wave split-K LDS spill/merge!).
;
;   Kernarg mapping:
;     ptr0=out, ptr1=Q, ptr2=win_ring, ptr3=comp_kv, ptr4=topk_idx,
;     ptr5=sinks, ptr6=freqs
;     B(+0x50)=n_tok, D(+0x54)=pos0, param0(+0x58)=(ring_cap<<16)|window,
;     mode(+0x5C)=6, submode(+0x60)=(ratio<<16)|topk_k,
;     flags(+0x64)=(floor_pos<<1)|out_grouped, fparam0(+0x68)=scale,
;     param1(+0x70)=n_comp
;   Launch: block_x = 256, grid_x = (n_tok * 8) * 256, lds_bytes = 8256
; ============================================================================
.mode6_csa8:
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=Q, s[8:9]=win_ring, s[10:11]=comp_kv
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=topk_idx, s[14:15]=sinks
    R4_S_LOAD_B64        16, 0, 48                  ; s[16:17]=freqs
    R4_S_LOAD_B32        22, 0, 112                 ; s22 = param1 (+0x70) = n_comp
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_LSHLREV_B32_E32 3, R_IMM(6),  1            ; v3 = lane * 64 (16 f32s)
    R4_V_LSHLREV_B32_E32 4, R_IMM(5),  1            ; v4 = lane * 32 (16 bf16s)
    R4_V_READFIRSTLANE_B32 28, 2                    ; s28 = wave (0..7)
    R4_S_WAIT_KMCNT      0

    ; Unpack scalar params from s40..s46
    R4_S_MOV_B32         19, 40                     ; s19 = n_tok
    R4_S_MOV_B32         18, 41                     ; s18 = pos0
    R4_S_MOV_B32_LIT     50, 0xFFFF
    R4_S_AND_B32         20, 42, 50                 ; s20 = window
    R4_S_LSHR_B32        21, 42, R_IMM(16)          ; s21 = ring_cap
    R4_S_AND_B32         23, 44, 50                 ; s23 = topk_k
    R4_S_LSHR_B32        24, 44, R_IMM(16)          ; s24 = ratio
    R4_S_LSHR_B32        25, 45, R_IMM(1)           ; s25 = floor_pos
    R4_S_AND_B32         26, 45, R_IMM(1)           ; s26 = out_grouped
    R4_S_MOV_B32         27, 46                     ; s27 = scale

    ; Decode wg_id -> tok (s29), grp (s52), h (s30), pos (s31)
    R4_S_LSHR_B32        29, 2, R_IMM(3)            ; tok = wg_id >> 3
    R4_S_CMP_LT_U32      29, 19
    R4_S_CBRANCH_SCC0    .exit
    R4_S_AND_B32         52, 2, R_IMM(7)            ; grp (0..7)
    R4_S_LSHL_B32        30, 52, R_IMM(3)
    R4_S_OR_B32          30, 30, 28                 ; h = grp*8 + wave (0..63)
    R4_S_ADD_CO_U32      31, 18, 29                 ; pos = pos0 + tok

    ; Load Q[tok, h, lane*16..+15] into v16..v31
    R4_S_LSHL_B32        53, 29, R_IMM(6)
    R4_S_OR_B32          53, 53, 30                 ; tok*64 + h
    PF_ADD_PTR_SHL       32, 6, 53, 11, 21          ; Q + (tok*64+h)*2048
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
    R4_V_MOV_B32_LIT     5, PF_NEG_INF
    R4_V_MOV_B32_E32     6, R_IMM(0)

    ; Cooperative LDS store address: v15 = wave*1024 + lane*32
    R4_S_LSHL_B32        53, 28, R_IMM(10)
    R4_V_ADD_NC_U32_E32  15, 53, 4

    ; Compute window range: lo (s34), nw (s35)
    R4_S_SUB_CO_U32      34, 20, R_IMM(1)
    R4_S_CMP_GE_U32      31, 34
    R4_S_CBRANCH_SCC0    .m6_lo_zero
    R4_S_SUB_CO_U32      34, 31, 34
    R4_S_BRANCH          .m6_lo_floor
.m6_lo_zero:
    R4_S_MOV_B32         34, R_IMM(0)
.m6_lo_floor:
    PF_S_MAX_U32         34, 34, 25                 ; lo
    R4_S_SUB_CO_U32      35, 31, 34
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)           ; nw

    ; Compute Ki (s36) & total_keys = nw + Ki (s37)
    R4_S_MOV_B32         36, R_IMM(0)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m6_ki_done
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m6_ki_done
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m6_ki_done
    R4_S_ADD_CO_U32      37, 31, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .m6_ki_r1
    R4_S_LSHR_B32        37, 37, R_IMM(1)
.m6_ki_r1:
    PF_S_MIN_U32         36, 23, 37
.m6_ki_done:
    R4_S_ADD_CO_U32      37, 35, 36                 ; total_keys = nw + Ki

    ; topk_row_ptr = topk_idx + tok * topk_k * 4 -> s[38:39]
    R4_S_MUL_I32         40, 29, 23
    PF_ADD_PTR_SHL       38, 12, 40, 2, 30

    ; ring_cap pow2 mask -> s40
    R4_S_SUB_CO_U32      40, 21, R_IMM(1)
    R4_S_AND_B32         41, 21, 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m6_pow2_ok
    R4_S_MOV_B32         40, R_IMM(0)
.m6_pow2_ok:

    R4_S_WAIT_LOADCNT    0                          ; Q ready

    ; --- Shared-KV 8-Row Tile Loop: t_base = 0; t_base < total_keys; t_base += 8 ---
    R4_S_MOV_B32         42, R_IMM(0)
.m6_tile_lp:
    R4_S_CMP_LT_U32      42, 37
    R4_S_CBRANCH_SCC0    .m6_tile_done

    ; Wave w (s28) cooperatively fetches key t = t_base + w -> LDS[w*1024]
    R4_S_MOV_B32         54, R_IMM(0)               ; valid = 0
    R4_S_ADD_CO_U32      43, 42, 28                 ; t = t_base + wave
    R4_S_CMP_LT_U32      43, 37
    R4_S_CBRANCH_SCC0    .m6_kv_store_valid

    R4_S_CMP_LT_U32      43, 35                     ; t < nw?
    R4_S_CBRANCH_SCC0    .m6_kv_comp

    ; Window key
    R4_S_ADD_CO_U32      43, 34, 43                 ; lo + t
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m6_win_pow2
.m6_win_mod:
    R4_S_CMP_LT_U32      43, 21
    R4_S_CBRANCH_SCC1    .m6_win_ptr
    R4_S_SUB_CO_U32      43, 43, 21
    R4_S_BRANCH          .m6_win_mod
.m6_win_pow2:
    R4_S_AND_B32         43, 43, 40
.m6_win_ptr:
    PF_ADD_PTR_SHL       44, 8, 43, 10, 22
    R4_S_MOV_B32         54, R_IMM(1)
    R4_S_BRANCH          .m6_kv_load

.m6_kv_comp:
    R4_S_SUB_CO_U32      43, 43, 35                 ; j = t - nw
    R4_S_LSHL_B32        43, 43, R_IMM(2)
    R4_S_ADD_CO_U32      46, 38, 43
    R4_S_ADD_CO_CI_U32   47, 39, R_IMM(0)
    R4_S_LOAD_B32        43, 46, 0                  ; c = topk_idx[tok, j]
    R4_S_WAIT_KMCNT      0
    PF_S_CMP_LT_I32      43, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m6_kv_store_valid
    R4_S_CMP_GE_U32      43, 22
    R4_S_CBRANCH_SCC1    .m6_kv_store_valid
    PF_ADD_PTR_SHL       44, 10, 43, 10, 22
    R4_S_MOV_B32         54, R_IMM(1)

.m6_kv_load:
    R4_GLOBAL_LOAD_B128  48, 4, 44, 0
    R4_GLOBAL_LOAD_B128  52, 4, 44, 16
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     15, 48, 0
    R4_DS_STORE_B128     15, 52, 16

.m6_kv_store_valid:
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_LSHL_B32        50, 28, R_IMM(2)
    R4_V_MOV_B32_E32     7, 50
    R4_V_MOV_B32_E32     8, 54
    R4_DS_STORE_B32      7, 8, 8192
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Build 8-bit valid_mask in s56 across all 8 waves
    R4_V_AND_B32_E32     7, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 8192
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_NE_U32_E32  R_IMM(0), 8
    R4_S_MOV_B32_LIT     50, 0xFF
    R4_S_AND_B32         56, S_VCC_LO, 50
    R4_S_CMP_EQ_U32      56, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m6_tile_nx

    ; All 8 heads consume valid KV rows j = 0..7 from LDS!
    R4_S_MOV_B32         55, R_IMM(0)
.m6_j_lp:
    R4_S_BITCMP1_B32     56, 55
    R4_S_CBRANCH_SCC0    .m6_j_nx

    R4_S_LSHL_B32        50, 55, R_IMM(10)          ; j * 1024
    R4_V_ADD_NC_U32_E32  0, 50, 4                   ; j*1024 + lane*32
    R4_DS_LOAD_B128      7,  0, 0
    R4_DS_LOAD_B128      11, 0, 16
    R4_S_WAIT_DSCNT      0

    PF_UNPACK_BF16X2     48, 49, 7
    PF_UNPACK_BF16X2     50, 51, 8
    PF_UNPACK_BF16X2     52, 53, 9
    PF_UNPACK_BF16X2     54, 55, 10
    PF_UNPACK_BF16X2     56, 57, 11
    PF_UNPACK_BF16X2     58, 59, 12
    PF_UNPACK_BF16X2     60, 61, 13
    PF_UNPACK_BF16X2     62, 63, 14

    R4_V_MUL_F32_E32     7, R_VSRC(16), 48
%assign _d 1
%rep 15
    R4_V_FMAC_F32_E32    7, R_VSRC(16 + _d), (48 + _d)
%assign _d (_d + 1)
%endrep
    R4_WAVE32_SUM_F32    7, 8
    R4_V_READFIRSTLANE_B32 46, 7
    R4_V_MOV_B32_E32     7, 46
    R4_V_MUL_F32_E32     7, 27, 7                   ; s = dot * scale

    ; Exact NaN-proof online softmax update
    R4_V_MAX_NUM_F32_E32 8, R_VSRC(5), 7            ; nm = max(mx, s)
    R4_V_SUB_F32_E32     9, R_VSRC(5), 8            ; mx - nm
    R4_V_MUL_F32_LIT     9, PF_LOG2_E, 9
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_CMP_EQ_F32_E32  R_IMM(0), 6
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 10           ; corr

    R4_V_SUB_F32_E32     10, R_VSRC(7), 8           ; s - nm
    R4_V_MUL_F32_LIT     10, PF_LOG2_E, 10
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; p

    R4_V_MUL_F32_E32     6, R_VSRC(6), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10           ; den
    R4_V_MOV_B32_E32     5, R_VSRC(8)               ; mx

%assign _d 0
%rep 16
    R4_V_MUL_F32_E32     (32 + _d), R_VSRC(32 + _d), 9
    R4_V_FMAC_F32_E32    (32 + _d), R_VSRC(10), (48 + _d)
%assign _d (_d + 1)
%endrep

.m6_j_nx:
    R4_S_ADD_CO_U32      55, 55, R_IMM(1)
    R4_S_CMP_LT_U32      55, R_IMM(8)
    R4_S_CBRANCH_SCC1    .m6_j_lp

.m6_tile_nx:
    R4_S_BARRIER
    R4_S_ADD_CO_U32      42, 42, R_IMM(8)
    R4_S_BRANCH          .m6_tile_lp

.m6_tile_done:
    ; --- Finalize per-head sink + inverse tail-64 RoPE (ZERO split-K LDS merge!) ---
    R4_S_LSHL_B32        43, 30, R_IMM(2)           ; h * 4
    R4_S_ADD_CO_U32      46, 14, 43
    R4_S_ADD_CO_CI_U32   47, 15, R_IMM(0)
    R4_S_LOAD_B32        45, 46, 0                  ; s45 = sk = sinks[h]
    R4_S_WAIT_KMCNT      0

    ; M = (den > 0) ? max(sk, mx) : sk -> v8
    R4_V_MOV_B32_E32     8, 45
    R4_V_MOV_B32_LIT     15, PF_NEG_INF
    R4_V_CMP_LT_F32_E32  R_IMM(0), 6                ; 0 < den
    R4_V_CNDMASK_B32_E32 9, R_VSRC(15), 5           ; valid ? mx : -INF
    R4_V_MAX_NUM_F32_E32 8, R_VSRC(8), 9            ; v8 = M

    ; w_acc = (den > 0) ? exp(mx - M) : 0.0f -> v9
    R4_V_SUB_F32_E32     9, R_VSRC(5), 8
    R4_V_MUL_F32_LIT     9, PF_LOG2_E, 9
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_CMP_LT_F32_E32  R_IMM(0), 6
    R4_V_CNDMASK_B32_E32 9, R_IMM(0), 9

    ; total = exp(sk - M) + den * w_acc -> v10
    R4_V_SUB_F32_E32     10, 45, 8
    R4_V_MUL_F32_LIT     10, PF_LOG2_E, 10
    R4_V_EXP_F32_E32     10, R_VSRC(10)
    R4_V_FMAC_F32_E32    10, R_VSRC(6), 9

    ; inv_total = (total > 0) ? rcp_nr(total) : 0.0f -> v11; scale_out = w_acc * inv_total
    R4_RCP_NR_F32        11, 10, 12
    R4_V_CMP_LT_F32_E32  R_IMM(0), 10
    R4_V_CNDMASK_B32_E32 11, R_IMM(0), 11
    R4_V_MUL_F32_E32     11, R_VSRC(9), 11

%assign _d 0
%rep 16
    R4_V_MUL_F32_E32     (32 + _d), R_VSRC(32 + _d), 11
%assign _d (_d + 1)
%endrep

    ; Inverse Tail-64 RoPE on dims 448..511 (lanes 28..31)
    R4_V_CMP_LT_U32_E32  R_IMM(27), 1               ; 27 < lane <=> lane >= 28
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m6_unrope_skip
    PF_V_ADD_NC_U32_LIT  7, 0xFFFFFFE4, 1           ; lane - 28
    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 7             ; (lane - 28) * 32
    R4_GLOBAL_LOAD_B128  48, 7, 16, 0
    R4_GLOBAL_LOAD_B128  52, 7, 16, 16
    R4_V_CVT_F32_U32_E32 15, 31                     ; float(pos)
    R4_S_WAIT_LOADCNT    0

%assign _p 0
%rep 8
    R4_V_MUL_F32_E32     7, R_VSRC(15), (48 + _p)
    PF_SINCOS_F32        8, 9, 7, 10, 11
    R4_V_MUL_F32_E32     10, R_VSRC(32 + 2*_p), 8
    R4_V_FMAC_F32_E32    10, R_VSRC(32 + 2*_p + 1), 9
    R4_V_MUL_F32_E32     11, R_VSRC(32 + 2*_p + 1), 8
    R4_V_MUL_F32_E32     12, R_VSRC(32 + 2*_p), 9
    R4_V_SUB_F32_E32     11, R_VSRC(11), 12
    R4_V_MOV_B32_E32     (32 + 2*_p), R_VSRC(10)
    R4_V_MOV_B32_E32     (32 + 2*_p + 1), R_VSRC(11)
%assign _p (_p + 1)
%endrep

.m6_unrope_skip:
    R4_S_MOV_B32         S_EXEC_LO, 44

    ; Store output: flat [n_tok,64,512] (out_grouped=0) or [8,n_tok,4096] (out_grouped=1)
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m6_out_flat
    R4_S_MUL_I32         43, 52, 19                 ; grp * n_tok
    R4_S_ADD_CO_U32      43, 43, 29                 ; grp * n_tok + tok
    R4_S_LSHL_B32        43, 43, R_IMM(3)           ; * 8
    R4_S_OR_B32          43, 43, 28                 ; + wave (lh)
    R4_S_BRANCH          .m6_out_store
.m6_out_flat:
    R4_S_LSHL_B32        43, 29, R_IMM(6)
    R4_S_OR_B32          43, 43, 30
.m6_out_store:
    PF_ADD_PTR_SHL       46, 4, 43, 11, 21
    R4_GLOBAL_STORE_B128 3, 32, 46, 0
    R4_GLOBAL_STORE_B128 3, 36, 46, 16
    R4_GLOBAL_STORE_B128 3, 40, 46, 32
    R4_GLOBAL_STORE_B128 3, 44, 46, 48

.exit:
    R4_S_ENDPGM
