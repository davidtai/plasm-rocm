; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; k_dsv41_hc_pre.asm - DeepSeek-V4.1 4-stream Hyper-Connections pre-sublayer.
; Computes mixes[24], Sinkhorn-20 (pre[4], post[4], comb[4,4]), stream
; collapse, and RMSNorm (eps=1e-20f). ABI and grid: see dsv41_moe_abi.md.
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_moe_isa.inc"

RDNA4_KERNEL_DESC 256, 96, 256, 32, 0, 0x80
times (256 - 64) db 0

    ; Load scalar geometry & flags
    R4_S_LOAD_B128       20, 0, 80                  ; s20=D, s21=flags, s22=rms_eps, s23=hc_eps
    R4_S_LOAD_B128       4,  0, 32                  ; s[4:5]=x_hc, s[6:7]=cpre
    R4_S_LOAD_B64        8,  0, 48                  ; s[8:9]=fn_w
    R4_S_WAIT_KMCNT      0

    ; Default epsilons when 0
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_rms_eps
    R4_S_MOV_B32_LIT     22, 0x1E3CE508             ; 1e-20f
.have_rms_eps:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_hc_eps
    R4_S_MOV_B32_LIT     23, 0x358637BD             ; 1e-6f
.have_hc_eps:

    ; Lane & wave geometry
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 24, 2                    ; s24 = wave (0..7)

    R4_S_LSHL_B32        25, 20, R_IMM(2)           ; s25 = 4*D (flat element count)
    R4_S_LSHL_B32        26, 25, R_IMM(2)           ; s26 = 16*D (flat byte size)

    ; ========================================================================
    ; Pass 1: sum_flat2 = sum_{k=0..4*D-1} flat[k]^2 -> rs_flat in s27
    ; ========================================================================
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = sum_flat2
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16 (byte off)
    R4_S_MOV_B32_LIT     28, 4096                   ; 256 threads * 16 bytes
.flat_sq_lp:
    R4_V_CMP_GT_U32_E32  26, 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .flat_sq_done
    R4_GLOBAL_LOAD_B128  8, 3, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(8),  8
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  9
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 10
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 11
    R4_V_ADD_NC_U32_E32  3, 28, 3
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BRANCH          .flat_sq_lp
.flat_sq_done:
    R4_S_MOV_B32         S_EXEC_LO, 29

    ; Wave32 -> LDS[0..31] -> 8-wave sum
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_LSHL_B32        28, 24, R_IMM(2)
    R4_V_MOV_B32_E32     3, 28
    R4_DS_STORE_B32      3, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Wave 0 lane 0 computes rs_flat = rsqrt(sum / (4*D) + rms_eps) -> LDS[0]
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .wait_rs_flat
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
    R4_V_CVT_F32_U32_E32 6, 25                      ; float(4*D)
    R4_RCP_NR_F32        7, 6, 8                    ; 1.0f / (4*D)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7            ; mean
    R4_V_ADD_F32_E32     4, 22, 4                   ; mean + rms_eps
    R4_RSQ_NR_F32        5, 4, 6, 7                 ; rs_flat
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_STORE_B32      3, 5, 0
    R4_S_MOV_B32         S_EXEC_LO, 29
.wait_rs_flat:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       5, 3, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 27, 5                    ; s27 = rs_flat
    R4_S_BARRIER

    ; ========================================================================
    ; Pass 2: mixes[0..23] = (flat @ fn_w^T) * rs_flat
    ; Wave w (0..7) computes 3 rows: r0 = w*3, r1 = w*3+1, r2 = w*3+2
    ; ========================================================================
    R4_S_MUL_I32         28, 24, R_IMM(3)           ; s28 = r0 = wave * 3
    ; Row byte offset = r0 * (16 * D) (64-bit)
    R4_S_MUL_I32         30, 28, 26
    R4_S_MUL_HI_U32      31, 28, 26
    R4_S_ADD_CO_U32      10, 8, 30                  ; s[10:11] = fn_w[r0]
    R4_S_ADD_CO_CI_U32   11, 9, 31
    R4_S_ADD_CO_U32      12, 10, 26                 ; s[12:13] = fn_w[r1]
    R4_S_ADD_CO_CI_U32   13, 11, R_IMM(0)
    R4_S_ADD_CO_U32      14, 12, 26                 ; s[14:15] = fn_w[r2]
    R4_S_ADD_CO_CI_U32   15, 13, R_IMM(0)

    R4_V_MOV_B32_E32     4, R_IMM(0)                ; acc0
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; acc1
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; acc2
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; v3 = lane * 16
    R4_S_MOV_B32_LIT     30, 512                    ; 32 lanes * 16 bytes
    R4_S_MOV_B32         31, R_IMM(0)               ; byte cursor

.mix_lp:
    R4_S_CMP_LT_U32      31, 26
    R4_S_CBRANCH_SCC0    .mix_done
    R4_GLOBAL_LOAD_B128  8,  3, 4,  0               ; x[k..k+3]
    R4_GLOBAL_LOAD_B128  12, 3, 10, 0               ; fn_w[r0]
    R4_GLOBAL_LOAD_B128  16, 3, 12, 0               ; fn_w[r1]
    R4_GLOBAL_LOAD_B128  20, 3, 14, 0               ; fn_w[r2]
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
    R4_S_BRANCH          .mix_lp

.mix_done:
    R4_WAVE32_SUM_F32    4, 8
    R4_WAVE32_SUM_F32    5, 8
    R4_WAVE32_SUM_F32    6, 8
    R4_V_MUL_F32_E32     4, 27, 4
    R4_V_MUL_F32_E32     5, 27, 5
    R4_V_MUL_F32_E32     6, 27, 6

    ; Lane 0 of each wave writes mixes[r0..r0+2] to LDS[0..95]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_LSHL_B32        30, 28, R_IMM(2)           ; r0 * 4
    R4_V_MOV_B32_E32     3, 30
    R4_DS_STORE_B32      3, 4, 0
    R4_DS_STORE_B32      3, 5, 4
    R4_DS_STORE_B32      3, 6, 8
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Pass 3: Wave 0 computes pre[4], post[4], and Sinkhorn-20 comb[4,4]
    ; ========================================================================
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .after_sinkhorn

    R4_S_LOAD_B64        10, 0, 8                   ; s[10:11]=out_pre
    R4_S_LOAD_B64        12, 0, 16                  ; s[12:13]=out_post
    R4_S_LOAD_B64        14, 0, 24                  ; s[14:15]=out_comb
    R4_S_LOAD_B128       16, 0, 56                  ; s[16:17]=scale, s[18:19]=base
    R4_S_WAIT_KMCNT      0

    R4_S_LOAD_B96        32, 16, 0                  ; s32=scale[0], s33=scale[1], s34=scale[2]
    R4_S_WAIT_KMCNT      0

    ; Lanes 0..3: pre[0..3] and post[0..3]
    R4_V_CMP_GT_U32_E32  R_IMM(4), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1             ; lane * 4
    R4_DS_LOAD_B32       4, 3, 0                    ; mixes[0..3]
    R4_DS_LOAD_B32       5, 3, 16                   ; mixes[4..7]
    R4_GLOBAL_LOAD_B32   6, 3, 18, 0                ; base[0..3]
    R4_GLOBAL_LOAD_B32   7, 3, 18, 16               ; base[4..7]
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0

    ; pre[j] = 1 / (1 + exp(-z)) + hc_eps
    R4_V_MUL_F32_E32     4, 32, 4
    R4_V_ADD_F32_E32     4, R_VSRC(4), 6            ; z_pre
    R4_V_MUL_F32_LIT     8, 0xBFB8AA3B, 4           ; -z * log2(e)
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     9, R_VSRC(8)
    R4_V_ADD_F32_E32     9, 23, 9                   ; + hc_eps
    R4_GLOBAL_STORE_B32  3, 9, 10, 0                ; out_pre[j]
    R4_DS_STORE_B32      3, 9, 128                  ; LDS[128 + j*4] = out_pre[j]

    ; post[j] = 2 / (1 + exp(-z))
    R4_V_MUL_F32_E32     5, 33, 5
    R4_V_ADD_F32_E32     5, R_VSRC(5), 7            ; z_post
    R4_V_MUL_F32_LIT     8, 0xBFB8AA3B, 5
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     9, R_VSRC(8)
    R4_V_ADD_F32_E32     9, R_VSRC(9), 9            ; * 2.0f
    R4_GLOBAL_STORE_B32  3, 9, 12, 0                ; out_post[j]
    R4_S_MOV_B32         S_EXEC_LO, 29

    ; Sinkhorn-20 on 4x4 matrix: lanes 0..15 hold m[j, k] where j = lane>>2, k = lane&3.
    ; Lanes 16..31 mirror lane&15 so DPP stays clean with full EXEC mask.
    R4_V_AND_B32_E32     3, R_IMM(15), 1            ; lane & 15
    R4_V_LSHLREV_B32_E32 3, R_IMM(2),  3            ; (lane & 15) * 4
    R4_DS_LOAD_B32       4, 3, 32                   ; mixes[8 + (lane&15)]
    R4_GLOBAL_LOAD_B32   5, 3, 18, 32               ; base[8 + (lane&15)]
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, 34, 4
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5            ; v4 = m[j, k]

    ; Row softmax: mx = max over quad (xor 1, xor 2)
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_COLL_V_MAX_NUM_F32_DPP 5, 5, 5, 0x00B1
    R4_COLL_V_MAX_NUM_F32_DPP 5, 5, 5, 0x004E
    R4_V_SUB_F32_E32     4, R_VSRC(4), 5
    R4_V_MUL_F32_LIT     4, 0x3FB8AA3B, 4           ; * log2(e)
    R4_V_EXP_F32_E32     4, R_VSRC(4)               ; exp(m - mx)

    ; Row sum over quad -> m = exp / sum + hc_eps
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_V_ADD_F32_DPP     5, 5, 5, 0x00B1
    R4_V_ADD_F32_DPP     5, 5, 5, 0x004E
    R4_RCP_NR_F32        6, 5, 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6
    R4_V_ADD_F32_E32     4, 23, 4                   ; + hc_eps

    ; Sinkhorn-20 loop (it = 0..19)
    R4_S_MOV_B32         30, R_IMM(0)
.sink_lp:
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sink_col
    ; Row normalize (quad sum)
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_V_ADD_F32_DPP     5, 5, 5, 0x00B1
    R4_V_ADD_F32_DPP     5, 5, 5, 0x004E
    R4_V_ADD_F32_E32     5, 23, 5                   ; sum + hc_eps
    R4_RCP_NR_F32        6, 5, 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6
.sink_col:
    ; Column normalize (row_xmask:4, row_xmask:8 within lanes 0..15)
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0164
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0168
    R4_V_ADD_F32_E32     5, 23, 5                   ; sum + hc_eps
    R4_RCP_NR_F32        6, 5, 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6

    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, R_IMM(20)
    R4_S_CBRANCH_SCC1    .sink_lp

    ; Store comb[0..15] from lanes 0..15
    R4_V_CMP_GT_U32_E32  R_IMM(16), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_GLOBAL_STORE_B32  3, 4, 14, 0
    R4_S_MOV_B32         S_EXEC_LO, 29

.after_sinkhorn:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Pass 4: Collapse x_hc by cp[0..3] + RMSNorm(eps=rms_eps) * norm_w -> out_h
    ; ========================================================================
    R4_S_LOAD_B64        8,  0, 0                   ; s[8:9]=out_h
    R4_S_LOAD_B64        10, 0, 72                  ; s[10:11]=norm_w
    R4_S_WAIT_KMCNT      0

    ; Load cp[0..3] into s[32:35] (from cpre if != 0, else LDS[128..143])
    R4_S_OR_B32          28, 6, 7
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .cp_from_lds
    R4_S_LOAD_B128       32, 6, 0
    R4_S_WAIT_KMCNT      0
    R4_S_BRANCH          .cp_ready
.cp_from_lds:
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
.cp_ready:

    ; Stream pointers: s[4:5]=x0, s[12:13]=x1, s[14:15]=x2, s[16:17]=x3
    R4_S_LSHL_B32        28, 20, R_IMM(2)           ; s28 = D * 4 (stream byte stride)
    R4_S_ADD_CO_U32      12, 4, 28
    R4_S_ADD_CO_CI_U32   13, 5, R_IMM(0)
    R4_S_ADD_CO_U32      14, 12, 28
    R4_S_ADD_CO_CI_U32   15, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 14, 28
    R4_S_ADD_CO_CI_U32   17, 15, R_IMM(0)

    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = sum_u2
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16
    R4_S_MOV_B32_LIT     30, 4096                   ; 256 * 16 bytes
.col_lp:
    R4_V_CMP_GT_U32_E32  28, 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .col_done
    R4_GLOBAL_LOAD_B128  8,  3, 4,  0               ; x0
    R4_GLOBAL_LOAD_B128  12, 3, 12, 0               ; x1
    R4_GLOBAL_LOAD_B128  16, 3, 14, 0               ; x2
    R4_GLOBAL_LOAD_B128  20, 3, 16, 0               ; x3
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

    R4_GLOBAL_STORE_B128 3, 24, 8, 0                ; temp store u in out_h
    R4_V_ADD_NC_U32_E32  3, 30, 3
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BRANCH          .col_lp
.col_done:
    R4_S_MOV_B32         S_EXEC_LO, 29

    ; Reduce sum_u2 across 8 waves -> rs_u in s36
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
    R4_S_CBRANCH_SCC0    .wait_rs_u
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
    R4_V_CVT_F32_U32_E32 6, 20                      ; float(D)
    R4_RCP_NR_F32        7, 6, 12                   ; 1.0f / D
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7            ; mean(u^2)
    R4_V_ADD_F32_E32     4, 22, 4                   ; + rms_eps
    R4_RSQ_NR_F32        5, 4, 6, 7                 ; rs_u
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_STORE_B32      3, 5, 0
    R4_S_MOV_B32         S_EXEC_LO, 29
.wait_rs_u:
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_STORECNT   0
    R4_S_BARRIER
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       5, 3, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 36, 5                    ; s36 = rs_u

    ; Scale out_h[c] = u[c] * rs_u * norm_w[c]
    R4_S_AND_B32         21, 21, R_IMM(1)           ; bit 0: 0=bf16, 1=f32
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16 (f32 off)
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 0             ; v5 = tid * 8  (bf16 off)
    R4_S_MOV_B32_LIT     31, 2048                   ; 256 * 8 bytes (bf16 step)
.norm_lp:
    R4_V_CMP_GT_U32_E32  28, 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .norm_done
    R4_GLOBAL_LOAD_B128  8, 3, 8, 0                 ; u[0..3]
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .nw_f32
    R4_GLOBAL_LOAD_B64   12, 5, 10, 0               ; 4 bf16 weights
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_LIT     15, 0xFFFF0000, 13         ; w3
    R4_V_LSHLREV_B32_E32 14, R_IMM(16),  13         ; w2
    R4_V_AND_B32_LIT     13, 0xFFFF0000, 12         ; w1
    R4_V_LSHLREV_B32_E32 12, R_IMM(16),  12         ; w0
    R4_S_BRANCH          .nw_apply
.nw_f32:
    R4_GLOBAL_LOAD_B128  12, 3, 10, 0               ; 4 f32 weights
    R4_S_WAIT_LOADCNT    0
.nw_apply:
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
    R4_S_BRANCH          .norm_lp
.norm_done:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_ENDPGM
