; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/kernels_dspark/k_dsv41_dspark_markov.asm
; DeepSeek-V4.1 DSpark Fused Markov Bias + Confidence + Global Argmax.
;
; Dual-mode kernel (block_x = 256 = 8 Wave32s, lds = 256, VGPRs = 40):
;   mode=0 (grid_x = ceil(V / 256) * 256 = 505 * 256):
;     - Reads prev = prev_tok_ptr[0].
;     - Loads me[lane*8..lane*8+7] from markov_embed[prev, 0..255] (BF16->F32)
;       directly into VGPRs v8..v15 (zero LDS reads in inner loop).
;     - Each Wave32 processes 32 vocab rows with 100% coalesced 512B/row
;       global_load_b128 reads of markov_head[v, 0..255] (BF16), computes
;       score(v) = logits[step, v] + dot(me, markov_head[v]), and reduces to
;       per-WG (part_val[wg_id], part_idx[wg_id]) with lowest-index tie-break.
;     - WG 0 also computes conf_out[step] = dot(hout[step, 0..D-1], cw[0..D-1])
;       + dot(me[0..255], cw[D..D+255]) when conf_w != 0 && conf_out != 0.
;   mode=1 (grid_x = 256):
;     - Reduces part_val[0..n_wg-1], part_idx[0..n_wg-1] (V field = n_wg)
;       with exact lowest-index tie-break, writes pick to picks_out[step]
;       AND updates prev_tok_ptr[0] on GPU for zero-sync chaining of k=0..4!
;
; Kernarg (96B):
;   +0x00: u64 logits         ; f32[B, V]
;   +0x08: u64 markov_head    ; bf16[V, 256] (512B/row)
;   +0x10: u64 markov_embed   ; bf16[V, 256] (512B/row)
;   +0x18: u64 prev_tok_ptr   ; u32[1] (GPU-side prev token ID)
;   +0x20: u64 hout           ; f32[B, D] (un-normed collapse of stage 2)
;   +0x28: u64 conf_w         ; f32[D + 256] (NULL to skip confidence)
;   +0x30: u64 part_val       ; f32[n_wg]
;   +0x38: u64 part_idx       ; u32[n_wg]
;   +0x40: u64 picks_out      ; u32[B]
;   +0x48: u64 conf_out       ; f32[B] (NULL to skip confidence)
;   +0x50: u32 V              ; vocab size (mode 0) or n_wg (mode 1)
;   +0x54: u32 D              ; hidden size (5120)
;   +0x58: u32 step           ; k in 0..B-1
;   +0x5C: u32 mode           ; 0 = score+conf, 1 = global pick
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_dspark_isa.inc"

RDNA4_KERNEL_DESC 256, 96, 256, 40, 0, 0x80
times (256 - 64) db 0

; Deterministic argmax update: (cand_v > best_v) || (cand_v == best_v && cand_i < best_i)
; Clobbers s50, s51, vcc.
%macro MK_ARGMAX_UPD 4              ; v_best_v, v_best_i, v_cand_v, v_cand_i
    R4_V_CMP_GT_F32_E32  R_VSRC(%3), %1
    R4_S_MOV_B32         50, S_VCC_LO
    R4_V_CMP_EQ_F32_E32  R_VSRC(%3), %1
    R4_S_MOV_B32         51, S_VCC_LO
    R4_V_CMP_LT_U32_E32  R_VSRC(%4), %2
    R4_S_AND_B32         51, 51, S_VCC_LO
    R4_S_OR_B32          S_VCC_LO, 50, 51
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), %3
    R4_V_CNDMASK_B32_E32 %2, R_VSRC(%2), %4
%endmacro

    ; --- Load 96B kernarg ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=logits, s[6:7]=mhead, s[8:9]=membed, s[10:11]=prev_ptr
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=hout, s[14:15]=conf_w, s[16:17]=pval, s[18:19]=pidx
    R4_S_LOAD_B256       20, 0, 64                  ; s[20:21]=picks, s[22:23]=conf_out, s24=V/n_wg, s25=D, s26=step, s27=mode
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 28, 2                    ; s28 = wave (0..7)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      27, R_IMM(1)
    R4_S_CBRANCH_SCC1    .mode_pick

    ; ========================================================================
    ; Mode 0: Score 256 vocab rows per WG (8 waves x 32 rows) + WG 0 conf
    ; ========================================================================
    ; Load prev = prev_tok_ptr[0]
    R4_S_LOAD_B32        29, 10, 0                  ; s29 = prev
    R4_S_WAIT_KMCNT      0

    ; me_ptr = markov_embed + u64(prev) * 512
    R4_S_LSHL_B32        30, 29, R_IMM(9)
    R4_S_LSHR_B32        31, 29, R_IMM(23)
    R4_S_ADD_CO_U32      30, 8,  30
    R4_S_ADD_CO_CI_U32   31, 9,  31

    ; Each lane loads 8 BF16s (16B) of me[lane*8 .. lane*8+7] -> unpack to v8..v15
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; v3 = lane * 16
    R4_GLOBAL_LOAD_B128  16, 3, 30, 0
    R4_S_WAIT_LOADCNT    0
    DSV41_UNPACK_BF16X2  8,  9,  16
    DSV41_UNPACK_BF16X2  10, 11, 17
    DSV41_UNPACK_BF16X2  12, 13, 18
    DSV41_UNPACK_BF16X2  14, 15, 19

    ; Advance logits pointer to &logits[step * V]
    R4_S_MUL_I32         32, 26, 24                 ; step * V
    R4_S_LSHL_B32        34, 32, R_IMM(2)
    R4_S_LSHR_B32        35, 32, R_IMM(30)
    R4_S_ADD_CO_U32      4,  4,  34
    R4_S_ADD_CO_CI_U32   5,  5,  35

    ; Wave row base: s32 = wg_id * 256 + wave * 32
    R4_S_LSHL_B32        32, 2,  R_IMM(8)
    R4_S_LSHL_B32        33, 28, R_IMM(5)
    R4_S_ADD_CO_U32      32, 32, 33                 ; s32 = v = v_base

    ; Running wave best (in lane 0, kept uniform via scalar tracking s38=best_v, s39=best_i)
    R4_V_MOV_B32_LIT     6, DSV41_NEG_INF           ; v6 = best_val
    R4_V_MOV_B32_LIT     7, 0x7FFFFFFF              ; v7 = best_idx

    ; Initial markov_head row pointer s[34:35] = markov_head + u64(v_base) * 512
    R4_S_LSHL_B32        34, 32, R_IMM(9)
    R4_S_LSHR_B32        35, 32, R_IMM(23)
    R4_S_ADD_CO_U32      34, 6,  34
    R4_S_ADD_CO_CI_U32   35, 7,  35

    ; Initial logits row pointer s[36:37] = &logits[step*V + v_base]
    R4_S_LSHL_B32        36, 32, R_IMM(2)
    R4_S_LSHR_B32        37, 32, R_IMM(30)
    R4_S_ADD_CO_U32      36, 4,  36
    R4_S_ADD_CO_CI_U32   37, 5,  37

    ; Loop 32 rows per wave: s33 = r (0..31)
    R4_S_MOV_B32         33, R_IMM(0)
.row_lp:
    R4_S_CMP_LT_U32      33, R_IMM(32)
    R4_S_CBRANCH_SCC0    .rows_done
    R4_S_CMP_LT_U32      32, 24                     ; v < V?
    R4_S_CBRANCH_SCC0    .rows_done

    ; Issue coalesced 512B/row BF16 load + scalar base logit load concurrently
    R4_GLOBAL_LOAD_B128  16, 3, 34, 0               ; 8 BF16s per lane
    R4_S_LOAD_B32        40, 36, 0                  ; s40 = logits[step, v]
    R4_S_WAIT_LOADCNT    0

    DSV41_UNPACK_BF16X2  20, 21, 16
    DSV41_UNPACK_BF16X2  22, 23, 17
    DSV41_UNPACK_BF16X2  24, 25, 18
    DSV41_UNPACK_BF16X2  26, 27, 19

    ; 8-elem dot per lane -> Wave32 sum -> lane 0 has full 256-dim dot
    R4_V_MUL_F32_E32     28, R_VSRC(8),  20
    R4_V_FMAC_F32_E32    28, R_VSRC(9),  21
    R4_V_FMAC_F32_E32    28, R_VSRC(10), 22
    R4_V_FMAC_F32_E32    28, R_VSRC(11), 23
    R4_V_FMAC_F32_E32    28, R_VSRC(12), 24
    R4_V_FMAC_F32_E32    28, R_VSRC(13), 25
    R4_V_FMAC_F32_E32    28, R_VSRC(14), 26
    R4_V_FMAC_F32_E32    28, R_VSRC(15), 27
    R4_WAVE32_SUM_F32    28, 29
    R4_S_WAIT_KMCNT      0
    R4_V_ADD_F32_E32     28, 40, 28                 ; v28 (lane 0) = logits[k,v] + dot

    ; Strict > preserves lowest-index tie-break (v increases monotonically)
    R4_V_MOV_B32_E32     29, 32                     ; v29 = v
    R4_V_CMP_GT_F32_E32  R_VSRC(28), 6
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 28
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 29

    ; Advance v, mh_row += 512, logits_ptr += 4
    R4_S_ADD_CO_U32      32, 32, R_IMM(1)
    R4_S_ADD_CO_U32      33, 33, R_IMM(1)
    R4_S_MOV_B32_LIT     41, 512
    R4_S_ADD_CO_U32      34, 34, 41
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, R_IMM(4)
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_BRANCH          .row_lp

.rows_done:
    ; Spill each wave's lane-0 (v6=best_val, v7=best_idx) to LDS[0..63]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1                ; lane == 0
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sp_skip
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 2             ; wave * 4
    R4_DS_STORE_B32      4, 6, 0                    ; LDS[wave*4] = best_val
    R4_DS_STORE_B32      4, 7, 32                   ; LDS[32 + wave*4] = best_idx
.sp_skip:
    R4_S_MOV_B32         S_EXEC_LO, 44

    ; WG 0 optional confidence logit: dot(hout[step, 0..D-1], cw[0..D-1]) + dot(me[0..255], cw[D..D+255])
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_conf
    R4_S_OR_B32          42, 14, 15                 ; conf_w != 0?
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_conf
    R4_S_OR_B32          42, 22, 23                 ; conf_out != 0?
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_conf

    ; hout_row = hout + step * D * 4
    R4_S_MUL_I32         42, 26, 25
    R4_S_LSHL_B32        42, 42, R_IMM(2)
    R4_S_ADD_CO_U32      46, 12, 42
    R4_S_ADD_CO_CI_U32   47, 13, R_IMM(0)

    R4_V_MOV_B32_E32     30, R_IMM(0)               ; v30 = conf acc
    R4_V_MOV_B32_E32     31, R_VSRC(0)              ; v31 = i = tid (0..255)
.conf_lp:
    R4_V_CMP_GT_U32_E32  25, 31                     ; i < D?
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .conf_hout_done
    R4_V_LSHLREV_B32_E32 32, R_IMM(2), 31
    R4_GLOBAL_LOAD_B32   33, 32, 46, 0              ; hout[step, i]
    R4_GLOBAL_LOAD_B32   34, 32, 14, 0              ; conf_w[i]
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    30, R_VSRC(33), 34
    R4_S_MOV_B32         S_EXEC_LO, 45
    R4_V_ADD_NC_U32_LIT  31, 256, 31
    R4_S_BRANCH          .conf_lp
.conf_hout_done:
    R4_S_MOV_B32         S_EXEC_LO, 45

    ; Wave 0 adds dot(me[lane*8..lane*8+7], conf_w[D + lane*8..lane*8+7])
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC0    .conf_wsum
    R4_S_LSHL_B32        42, 25, R_IMM(2)           ; D * 4
    R4_S_ADD_CO_U32      46, 14, 42
    R4_S_ADD_CO_CI_U32   47, 15, R_IMM(0)
    R4_V_LSHLREV_B32_E32 32, R_IMM(5), 1            ; lane * 32 bytes (8 f32s)
    R4_GLOBAL_LOAD_B128  20, 32, 46, 0
    R4_GLOBAL_LOAD_B128  24, 32, 46, 16
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    30, R_VSRC(8),  20
    R4_V_FMAC_F32_E32    30, R_VSRC(9),  21
    R4_V_FMAC_F32_E32    30, R_VSRC(10), 22
    R4_V_FMAC_F32_E32    30, R_VSRC(11), 23
    R4_V_FMAC_F32_E32    30, R_VSRC(12), 24
    R4_V_FMAC_F32_E32    30, R_VSRC(13), 25
    R4_V_FMAC_F32_E32    30, R_VSRC(14), 26
    R4_V_FMAC_F32_E32    30, R_VSRC(15), 27

.conf_wsum:
    R4_WAVE32_SUM_F32    30, 31
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .conf_sp_skip
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 2
    R4_DS_STORE_B32      4, 30, 64                  ; LDS[64 + wave*4] = wave conf sum
.conf_sp_skip:
    R4_S_MOV_B32         S_EXEC_LO, 45

.no_conf:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Wave 0 merges 8 waves' (best_val, best_idx) and (on WG 0) 8 waves' conf sum
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m0_w0
    R4_S_ENDPGM

.m0_w0:
    ; Lanes 0..7 load LDS[lane*4] and LDS[32 + lane*4]; lanes 8..31 get (-INF, 0x7FFFFFFF)
    R4_V_MOV_B32_LIT     6, DSV41_NEG_INF
    R4_V_MOV_B32_LIT     7, 0x7FFFFFFF
    R4_V_MOV_B32_E32     30, R_IMM(0)               ; conf partial
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 1
    R4_DS_LOAD_B32       6,  4, 0
    R4_DS_LOAD_B32       7,  4, 32
    R4_DS_LOAD_B32       30, 4, 64
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 44

    ; 3-step XOR bpermute over lanes 0..7
%assign _st 4
%rep 3
    R4_V_XOR_B32_E32     4, R_IMM(_st), 1
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_BPERMUTE_B32   28, 4, 6
    R4_DS_BPERMUTE_B32   29, 4, 7
    R4_S_WAIT_DSCNT      0
    MK_ARGMAX_UPD        6, 7, 28, 29
%assign _st (_st >> 1)
%endrep

    ; Also reduce conf sum in wave 0 (only used on WG 0 when conf_w && conf_out)
    R4_WAVE32_SUM_F32    30, 31

    ; Lane 0 writes part_val[wg_id], part_idx[wg_id] (and conf_out[step] on WG 0)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m0_exit
    R4_S_LSHL_B32        42, 2, R_IMM(2)            ; wg_id * 4
    R4_V_MOV_B32_E32     4, 42
    R4_GLOBAL_STORE_B32  4, 6, 16, 0                ; part_val[wg_id]
    R4_GLOBAL_STORE_B32  4, 7, 18, 0                ; part_idx[wg_id]

    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m0_exit
    R4_S_OR_B32          42, 14, 15
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m0_exit
    R4_S_OR_B32          42, 22, 23
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m0_exit
    R4_S_LSHL_B32        42, 26, R_IMM(2)           ; step * 4
    R4_V_MOV_B32_E32     4, 42
    R4_GLOBAL_STORE_B32  4, 30, 22, 0               ; conf_out[step]
.m0_exit:
    R4_S_ENDPGM

    ; ========================================================================
    ; Mode 1: Global Argmax over part_val[0..n_wg-1], part_idx[0..n_wg-1]
    ; Writes picks_out[step] AND prev_tok_ptr[0] = best_idx.
    ; ========================================================================
.mode_pick:
    R4_V_MOV_B32_LIT     6, DSV41_NEG_INF           ; best_val
    R4_V_MOV_B32_LIT     7, 0x7FFFFFFF              ; best_idx
    R4_V_MOV_B32_E32     3, R_VSRC(0)               ; i = tid
.pk_lp:
    R4_V_CMP_GT_U32_E32  24, 3                      ; i < n_wg?
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .pk_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   28, 4, 16, 0               ; part_val[i]
    R4_GLOBAL_LOAD_B32   29, 4, 18, 0               ; part_idx[i]
    R4_S_WAIT_LOADCNT    0
    MK_ARGMAX_UPD        6, 7, 28, 29
    R4_S_MOV_B32         S_EXEC_LO, 44
    R4_V_ADD_NC_U32_LIT  3, 256, 3
    R4_S_BRANCH          .pk_lp
.pk_done:
    R4_S_MOV_B32         S_EXEC_LO, 44

    ; Wave32 reduction
%assign _st 16
%rep 5
    R4_V_XOR_B32_E32     4, R_IMM(_st), 1
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_BPERMUTE_B32   28, 4, 6
    R4_DS_BPERMUTE_B32   29, 4, 7
    R4_S_WAIT_DSCNT      0
    MK_ARGMAX_UPD        6, 7, 28, 29
%assign _st (_st >> 1)
%endrep

    ; Spill 8 waves to LDS
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .pk_sp_skip
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 2
    R4_DS_STORE_B32      4, 6, 0
    R4_DS_STORE_B32      4, 7, 32
.pk_sp_skip:
    R4_S_MOV_B32         S_EXEC_LO, 44
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pk_w0
    R4_S_ENDPGM

.pk_w0:
    R4_V_MOV_B32_LIT     6, DSV41_NEG_INF
    R4_V_MOV_B32_LIT     7, 0x7FFFFFFF
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 1
    R4_DS_LOAD_B32       6, 4, 0
    R4_DS_LOAD_B32       7, 4, 32
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 44

%assign _st 4
%rep 3
    R4_V_XOR_B32_E32     4, R_IMM(_st), 1
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_BPERMUTE_B32   28, 4, 6
    R4_DS_BPERMUTE_B32   29, 4, 7
    R4_S_WAIT_DSCNT      0
    MK_ARGMAX_UPD        6, 7, 28, 29
%assign _st (_st >> 1)
%endrep

    ; Lane 0 writes picks_out[step] and updates prev_tok_ptr[0]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .pk_exit
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_S_OR_B32          42, 10, 11
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pk_no_prev
    R4_GLOBAL_STORE_B32  4, 7, 10, 0                ; prev_tok_ptr[0] = best_idx
.pk_no_prev:
    R4_S_LSHL_B32        42, 26, R_IMM(2)           ; step * 4
    R4_V_MOV_B32_E32     4, 42
    R4_GLOBAL_STORE_B32  4, 7, 20, 0                ; picks_out[step] = best_idx
.pk_exit:
    R4_S_ENDPGM
