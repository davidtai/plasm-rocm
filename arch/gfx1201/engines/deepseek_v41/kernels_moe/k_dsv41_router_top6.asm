; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; k_dsv41_router_top6.asm - DeepSeek-V4.1 384-expert sqrtsoftplus top-6 router.
; 1 Wave32 (12 experts/lane): sqrtsoftplus + bias selection + unbiased norm*1.5
; + single-token uniq_{ids,mask,slots}[64]. ABI: see dsv41_moe_abi.md.
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_moe_isa.inc"

RDNA4_KERNEL_DESC 256, 80, 0, 40, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=ids, s[6:7]=w, s[8:9]=logits, s[10:11]=bias
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=u_ids, s[14:15]=u_mask, s[16:17]=u_slots, s18=scale, s19=E
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_scale
    R4_S_MOV_B32_LIT     18, 0x3FC00000             ; 1.5f
.have_scale:
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_E
    R4_S_MOV_B32_LIT     19, 384
.have_E:
    R4_S_OR_B32          24, 10, 11                 ; s24 = (bias != 0)

    ; v0 = lane (0..31), v1 = lane * 4
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0

    ; Scalar constants:
    ;   s20 = -log2(e) = 0xBFB8AA3B
    ;   s21 = ln(2)    = 0x3F317218
    ;   s22 = -inf     = 0xFF800000
    R4_S_MOV_B32_LIT     20, 0xBFB8AA3B
    R4_S_MOV_B32_LIT     21, 0x3F317218
    R4_S_MOV_B32_LIT     22, 0xFF800000

    ; Load 12 slots per lane:
    ;   v4..v15  : unbiased score[j]
    ;   v16..v27 : selection score[j] = score[j] + bias[j] (masked to -inf on pick)
    R4_V_MOV_B32_E32     39, R_VSRC(0)              ; v39 = e = lane
%assign _j 0
%rep 12
    R4_V_CMP_GT_U32_E32  19, 39                     ; vcc = (e < E)
    R4_V_MOV_B32_E32     (4  + _j), R_IMM(0)
    R4_V_MOV_B32_E32     (16 + _j), 22              ; -inf
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ld_skip_%[_j]
    R4_GLOBAL_LOAD_B32   28, 1, 8, (_j * 128)       ; v28 = z = logits[e]
    R4_V_MOV_B32_E32     29, R_IMM(0)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_bias_%[_j]
    R4_GLOBAL_LOAD_B32   29, 1, 10, (_j * 128)      ; v29 = bias[e]
.no_bias_%[_j]:
    R4_S_WAIT_LOADCNT    0

    ; Kahan/Sterbenz log1p(exp(-|z|)):
    ;   y  = exp(-|z|)
    ;   yp = 1.0f + y
    ;   lp = (yp == 1.0f) ? y : y * (ln(yp) / (yp - 1.0f))
    ;   s  = sqrt(max(z, 0.0f) + lp)
    R4_V_AND_B32_LIT     30, 0x7FFFFFFF, 28         ; |z|
    R4_V_MUL_F32_E32     30, 20, 30                 ; -|z| * log2(e)
    R4_V_EXP_F32_E32     30, R_VSRC(30)             ; v30 = y
    R4_V_ADD_F32_E32     31, R_F1, 30               ; v31 = yp = 1 + y
    R4_V_LOG_F32_E32     32, R_VSRC(31)             ; log2(yp)
    R4_V_MUL_F32_E32     32, 21, 32                 ; ln(yp)
    R4_V_ADD_F32_E32     33, R_FN1, 31              ; v33 = yp - 1.0f
    R4_RCP_NR_F32        34, 33, 35                 ; 1 / (yp - 1)
    R4_V_MUL_F32_E32     32, R_VSRC(32), 34         ; ln(yp) / (yp - 1)
    R4_V_MUL_F32_E32     32, R_VSRC(30), 32         ; y * ln(yp) / (yp - 1)
    R4_V_CMP_EQ_F32_E32  R_F1, 31                   ; vcc = (yp == 1.0f)
    R4_V_CNDMASK_B32_E32 32, R_VSRC(32), 30         ; lp
    R4_V_MAX_NUM_F32_E32 33, R_IMM(0), 28           ; max(z, 0.0f)
    R4_V_ADD_F32_E32     33, R_VSRC(33), 32         ; softplus(z)
    R4_V_SQRT_F32_E32    (4 + _j), R_VSRC(33)       ; score[e]
    R4_V_ADD_F32_E32     (16 + _j), R_VSRC(4 + _j), 29 ; sel[e] = score[e] + bias[e]
.ld_skip_%[_j]:
    R4_S_MOV_B32         S_EXEC_LO, 23
%if _j < 11
    R4_V_ADD_NC_U32_E32  39, R_IMM(32), 39
%endif
%assign _j (_j + 1)
%endrep

    ; ========================================================================
    ; Select Top-6 with deterministic lowest-index tie-breaking.
    ; Save picks into scalar registers:
    ;   s[40..45] = pick_id[0..5], s[48..53] = pick_score[0..5]
    ; Also accumulate pick_id in v2 (lane r holds pick_id[r]) and score in v3.
    ; ========================================================================
    R4_V_MOV_B32_E32     2, R_NEG(1)                ; v2 = uniq_id (0xFFFFFFFF default)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = pick_score[lane]
    R4_V_MOV_B32_E32     38, 22                     ; v38 = -inf
    R4_S_MOV_B32         25, R_IMM(0)               ; s25 = r = 0..5
    R4_V_MOV_B32_E32     37, R_IMM(0)               ; v37 = w_sum = 0.0f

.topk_lp:
    ; Intra-lane best over j = 0..11 (ascending index -> strict > breaks ties to lower index)
    R4_V_MOV_B32_E32     28, R_VSRC(16)             ; v28 = best_sel
    R4_V_MOV_B32_E32     29, R_VSRC(0)              ; v29 = best_id = lane
    R4_V_MOV_B32_E32     30, R_VSRC(4)              ; v30 = best_score
    R4_V_MOV_B32_E32     31, R_VSRC(0)              ; v31 = cur_id
%assign _j 1
%rep 11
    R4_V_ADD_NC_U32_E32  31, R_IMM(32), 31
    R4_V_CMP_GT_F32_E32  R_VSRC(16 + _j), 28
    R4_V_CNDMASK_B32_E32 28, R_VSRC(28), (16 + _j)
    R4_V_CNDMASK_B32_E32 29, R_VSRC(29), 31
    R4_V_CNDMASK_B32_E32 30, R_VSRC(30), (4 + _j)
%assign _j (_j + 1)
%endrep

    ; Wave32 XOR bpermute reduction with lowest-index tie-break
%assign _st 16
%rep 5
    R4_V_XOR_B32_E32     32, R_IMM(_st), 0
    R4_V_LSHLREV_B32_E32 32, R_IMM(2), 32
    R4_DS_BPERMUTE_B32   33, 32, 28                 ; p_sel
    R4_DS_BPERMUTE_B32   34, 32, 29                 ; p_id
    R4_DS_BPERMUTE_B32   35, 32, 30                 ; p_score
    R4_S_WAIT_DSCNT      0
    ; take partner iff (p_sel > best_sel) || (p_sel == best_sel && p_id < best_id)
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

    ; Broadcast lane-0 canonical winner and mask its slot to -inf
    R4_ROUTER_BROADCAST_MASK_WINNER 29, 30, 26, 27, 0, 31, 16, 12, 38

    ; Record winner in lane r (v2=pick_id, v3=pick_score) and accumulate w_sum (v37)
    R4_V_CMP_EQ_U32_E32  25, 0
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 29
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 30
    R4_V_ADD_F32_E32     37, R_VSRC(37), 30

    R4_S_ADD_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_LT_U32      25, R_IMM(6)
    R4_S_CBRANCH_SCC1    .topk_lp

    ; Normalize weights: w[r] = (score[r] / (w_sum + 1e-20f)) * route_scale
    R4_V_ADD_F32_LIT     37, 0x1E3CE508, 37         ; w_sum + 1e-20f
    R4_RCP_NR_F32        36, 37, 35                 ; 1 / (w_sum + 1e-20f)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 36
    R4_V_MUL_F32_E32     3, 18, 3                   ; * route_scale

    ; Lanes 0..5 store topk_ids[0..5] and topk_w[0..5]
    R4_V_CMP_GT_U32_E32  R_IMM(6), 0
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_GLOBAL_STORE_B32  1, 3, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 23

    ; Optional single-token uniq_ids[64], uniq_mask[64], uniq_slots[64]
    R4_S_OR_B32          24, 12, 13
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    ; Lanes 0..5: mask=1, slots=lane; lanes 6..31: id=0xFFFFFFFF, mask=0, slots=0
    R4_V_CMP_GT_U32_E32  R_IMM(6), 0
    R4_V_MOV_B32_E32     28, R_IMM(1)
    R4_V_CNDMASK_B32_E32 28, R_IMM(0), 28           ; v28 = uniq_mask[0..31]
    R4_V_CNDMASK_B32_E32 29, R_IMM(0), 0            ; v29 = uniq_slots[0..31]
    R4_V_MOV_B32_E32     30, R_NEG(1)               ; 0xFFFFFFFF
    R4_V_MOV_B32_E32     31, R_IMM(0)               ; 0

    R4_GLOBAL_STORE_B32  1, 2,  12, 0               ; uniq_ids[0..31]
    R4_GLOBAL_STORE_B32  1, 30, 12, 128             ; uniq_ids[32..63] = 0xFFFFFFFF
    R4_GLOBAL_STORE_B32  1, 28, 14, 0               ; uniq_mask[0..31]
    R4_GLOBAL_STORE_B32  1, 31, 14, 128             ; uniq_mask[32..63] = 0
    R4_GLOBAL_STORE_B32  1, 29, 16, 0               ; uniq_slots[0..31]
    R4_GLOBAL_STORE_B32  1, 31, 16, 128             ; uniq_slots[32..63] = 0

.exit:
    R4_S_ENDPGM
