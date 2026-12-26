; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; k_dsv41_hc_pre_finalize.asm - DeepSeek-V4.1 HC-pre finalize stage.
; Reduces split-K partials in fixed order, runs Sinkhorn-20, collapses x_hc[4,D]
; into registers (D=5120) with RMSNorm, and writes out_h[D]. ABI: dsv41_moe_abi.md.
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_moe_isa.inc"

RDNA4_KERNEL_DESC 256, 112, 256, 48, 0, 0x80
times (256 - 64) db 0

    ; Load scalar geometry, flags, pointers, split_k
    R4_S_LOAD_B128       20, 0, 80                  ; s20=D, s21=flags, s22=rms_eps, s23=hc_eps
    R4_S_LOAD_B128       4,  0, 32                  ; s[4:5]=x_hc, s[6:7]=cpre
    R4_S_LOAD_B64        8,  0, 48                  ; s[8:9]=partials
    R4_S_LOAD_B32        38, 0, 96                  ; s38=split_k
    R4_S_WAIT_KMCNT      0

    ; Defaults when 0
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_rms_eps
    R4_S_MOV_B32_LIT     22, 0x1E3CE508             ; 1e-20f
.have_rms_eps:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_hc_eps
    R4_S_MOV_B32_LIT     23, 0x358637BD             ; 1e-6f
.have_hc_eps:
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_sk
    R4_S_MOV_B32         38, R_IMM(4)
.have_sk:

    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 24, 2                    ; s24 = wave (0..7)
    R4_S_LSHL_B32        25, 20, R_IMM(2)           ; s25 = 4*D

    ; ========================================================================
    ; Pass 1 (Wave 0): reduce partials -> mixes[24], pre[4], post[4], Sinkhorn-20
    ; ========================================================================
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .after_sinkhorn

    R4_S_LOAD_B64        10, 0, 8                   ; s[10:11]=out_pre
    R4_S_LOAD_B64        12, 0, 16                  ; s[12:13]=out_post
    R4_S_LOAD_B64        14, 0, 24                  ; s[14:15]=out_comb
    R4_S_LOAD_B128       16, 0, 56                  ; s[16:17]=scale, s[18:19]=base
    R4_S_WAIT_KMCNT      0
    R4_S_LOAD_B96        32, 16, 0                  ; s[32:34]=scale[0..2]

    ; Lanes 0..24 reduce row partials (0..23 = dots, 24 = sum_flat2)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_CMP_GT_U32_E32  R_IMM(25), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CMP_EQ_U32      38, R_IMM(4)
    R4_S_CBRANCH_SCC0    .red_gen
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; lane * 16 bytes
    R4_GLOBAL_LOAD_B128  4, 3, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     4, R_VSRC(4), 6
    R4_V_ADD_F32_E32     4, R_VSRC(4), 7
    R4_S_BRANCH          .red_done
.red_gen:
    R4_V_MUL_LO_U32      3, 38, R_VSRC(1)           ; lane * split_k
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3             ; byte offset
    R4_S_MOV_B32         30, R_IMM(0)
.red_lp:
    R4_GLOBAL_LOAD_B32   5, 3, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_NC_U32_E32  3, R_IMM(4), 3
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, 38
    R4_S_CBRANCH_SCC1    .red_lp
.red_done:
    R4_S_MOV_B32         S_EXEC_LO, 29

    ; Broadcast lane 24 (sum_flat2) to all lanes of Wave 0 -> rs_flat
    R4_V_MOV_B32_LIT     3, 96                      ; 24 * 4
    R4_DS_BPERMUTE_B32   5, 3, 4
    R4_S_WAIT_DSCNT      0
    R4_V_CVT_F32_U32_E32 6, 25                      ; float(4*D)
    R4_RCP_NR_F32        7, 6, 8                    ; 1.0f / (4*D)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7            ; mean
    R4_V_ADD_F32_E32     5, 22, 5                   ; mean + rms_eps
    R4_RSQ_NR_F32        6, 5, 7, 8                 ; v6 = rs_flat
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6            ; mixes[lane] = dot * rs_flat

    ; Store mixes[0..23] to LDS[0..95]
    R4_V_CMP_GT_U32_E32  R_IMM(24), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_DS_STORE_B32      3, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_DSCNT      0

    ; Lanes 0..3: pre[0..3] and post[0..3]
    R4_V_CMP_GT_U32_E32  R_IMM(4), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_DS_LOAD_B32       4, 3, 0                    ; mixes[0..3]
    R4_DS_LOAD_B32       5, 3, 16                   ; mixes[4..7]
    R4_GLOBAL_LOAD_B32   6, 3, 18, 0                ; base[0..3]
    R4_GLOBAL_LOAD_B32   7, 3, 18, 16               ; base[4..7]
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0

    ; pre[j] = 1 / (1 + exp(-z)) + hc_eps
    R4_V_MUL_F32_E32     4, 32, 4
    R4_V_ADD_F32_E32     4, R_VSRC(4), 6
    R4_V_MUL_F32_LIT     8, 0xBFB8AA3B, 4
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     9, R_VSRC(8)
    R4_V_ADD_F32_E32     9, 23, 9
    R4_GLOBAL_STORE_B32  3, 9, 10, 0                ; out_pre[j]
    R4_DS_STORE_B32      3, 9, 128                  ; LDS[128 + j*4]

    ; post[j] = 2 / (1 + exp(-z))
    R4_V_MUL_F32_E32     5, 33, 5
    R4_V_ADD_F32_E32     5, R_VSRC(5), 7
    R4_V_MUL_F32_LIT     8, 0xBFB8AA3B, 5
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     9, R_VSRC(8)
    R4_V_ADD_F32_E32     9, R_VSRC(9), 9
    R4_GLOBAL_STORE_B32  3, 9, 12, 0                ; out_post[j]
    R4_S_MOV_B32         S_EXEC_LO, 29

    ; Sinkhorn-20 on 4x4 matrix in lanes 0..15 (mirrored in 16..31)
    R4_V_AND_B32_E32     3, R_IMM(15), 1
    R4_V_LSHLREV_B32_E32 3, R_IMM(2),  3
    R4_DS_LOAD_B32       4, 3, 32                   ; mixes[8 + (lane&15)]
    R4_GLOBAL_LOAD_B32   5, 3, 18, 32               ; base[8 + (lane&15)]
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, 34, 4
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5

    ; Row softmax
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
.sink_lp:
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sink_col
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_V_ADD_F32_DPP     5, 5, 5, 0x00B1
    R4_V_ADD_F32_DPP     5, 5, 5, 0x004E
    R4_V_ADD_F32_E32     5, 23, 5
    R4_RCP_NR_F32        6, 5, 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6
.sink_col:
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0164
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0168
    R4_V_ADD_F32_E32     5, 23, 5
    R4_RCP_NR_F32        6, 5, 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 6

    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, R_IMM(20)
    R4_S_CBRANCH_SCC1    .sink_lp

    R4_V_CMP_GT_U32_E32  R_IMM(16), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_GLOBAL_STORE_B32  3, 4, 14, 0                ; out_comb[0..15]
    R4_S_MOV_B32         S_EXEC_LO, 29

.after_sinkhorn:
    ; ========================================================================
    ; Pass 2 (All 8 waves): collapse x_hc[4,D] + RMSNorm * norm_w -> out_h[D]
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
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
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
    R4_S_LSHL_B32        28, 20, R_IMM(2)           ; s28 = D * 4
    R4_S_ADD_CO_U32      12, 4, 28
    R4_S_ADD_CO_CI_U32   13, 5, R_IMM(0)
    R4_S_ADD_CO_U32      14, 12, 28
    R4_S_ADD_CO_CI_U32   15, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 14, 28
    R4_S_ADD_CO_CI_U32   17, 15, R_IMM(0)

    R4_S_MOV_B32_LIT     30, 5120
    R4_S_CMP_EQ_U32      20, 30
    R4_S_CBRANCH_SCC0    .general_collapse

    ; --- Register-resident path for D == 5120 (u[0..19] in v24..v43) ---
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = sum_u2
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16
    R4_S_MOV_B32_LIT     30, 4096                   ; 256 * 16 bytes
%assign _i 0
%rep 5
    R4_GLOBAL_LOAD_B128  8,  3, 4,  0
    R4_GLOBAL_LOAD_B128  12, 3, 12, 0
    R4_GLOBAL_LOAD_B128  16, 3, 14, 0
    R4_GLOBAL_LOAD_B128  20, 3, 16, 0
    R4_S_WAIT_LOADCNT    3
    R4_V_MUL_F32_E32     (24 + _i*4 + 0), 32, 8
    R4_V_MUL_F32_E32     (24 + _i*4 + 1), 32, 9
    R4_V_MUL_F32_E32     (24 + _i*4 + 2), 32, 10
    R4_V_MUL_F32_E32     (24 + _i*4 + 3), 32, 11
    R4_S_WAIT_LOADCNT    2
    R4_V_FMAC_F32_E32    (24 + _i*4 + 0), 33, 12
    R4_V_FMAC_F32_E32    (24 + _i*4 + 1), 33, 13
    R4_V_FMAC_F32_E32    (24 + _i*4 + 2), 33, 14
    R4_V_FMAC_F32_E32    (24 + _i*4 + 3), 33, 15
    R4_S_WAIT_LOADCNT    1
    R4_V_FMAC_F32_E32    (24 + _i*4 + 0), 34, 16
    R4_V_FMAC_F32_E32    (24 + _i*4 + 1), 34, 17
    R4_V_FMAC_F32_E32    (24 + _i*4 + 2), 34, 18
    R4_V_FMAC_F32_E32    (24 + _i*4 + 3), 34, 19
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    (24 + _i*4 + 0), 35, 20
    R4_V_FMAC_F32_E32    (24 + _i*4 + 1), 35, 21
    R4_V_FMAC_F32_E32    (24 + _i*4 + 2), 35, 22
    R4_V_FMAC_F32_E32    (24 + _i*4 + 3), 35, 23
    R4_V_FMAC_F32_E32    4, R_VSRC(24 + _i*4 + 0), (24 + _i*4 + 0)
    R4_V_FMAC_F32_E32    4, R_VSRC(24 + _i*4 + 1), (24 + _i*4 + 1)
    R4_V_FMAC_F32_E32    4, R_VSRC(24 + _i*4 + 2), (24 + _i*4 + 2)
    R4_V_FMAC_F32_E32    4, R_VSRC(24 + _i*4 + 3), (24 + _i*4 + 3)
%if _i < 4
    R4_V_ADD_NC_U32_E32  3, 30, 3
%endif
%assign _i (_i + 1)
%endrep

    ; Reduce sum_u2 across 8 waves via LDS[160..191] -> rs_u in LDS[192]
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_LSHL_B32        31, 24, R_IMM(2)
    R4_V_MOV_B32_E32     3, 31
    R4_DS_STORE_B32      3, 4, 160
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .wait_rs_u_fast
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_DS_LOAD_B32       4, 3, 160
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
    R4_DS_STORE_B32      3, 5, 192
    R4_S_MOV_B32         S_EXEC_LO, 29
.wait_rs_u_fast:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       5, 3, 192
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 36, 5                    ; s36 = rs_u

    ; Scale u[0..19] in registers by rs_u * norm_w and store out_h[5120]
    R4_S_AND_B32         21, 21, R_IMM(1)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16 (out_h off)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fast_nw_f32

    ; BF16 norm_w: issue all 5 b64 loads upfront into v[8:17]
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 0             ; v5 = tid * 8
    R4_S_MOV_B32_LIT     31, 2048
%assign _i 0
%rep 5
    R4_GLOBAL_LOAD_B64   (8 + _i*2), 5, 10, 0
%if _i < 4
    R4_V_ADD_NC_U32_E32  5, 31, 5
%endif
%assign _i (_i + 1)
%endrep

%assign _i 0
%rep 5
    R4_S_WAIT_LOADCNT    (4 - _i)
    R4_V_AND_B32_LIT     21, 0xFFFF0000, (8 + _i*2 + 1)
    R4_V_LSHLREV_B32_E32 20, R_IMM(16),  (8 + _i*2 + 1)
    R4_V_AND_B32_LIT     19, 0xFFFF0000, (8 + _i*2 + 0)
    R4_V_LSHLREV_B32_E32 18, R_IMM(16),  (8 + _i*2 + 0)
    R4_V_MUL_F32_E32     (24 + _i*4 + 0), 36, (24 + _i*4 + 0)
    R4_V_MUL_F32_E32     (24 + _i*4 + 1), 36, (24 + _i*4 + 1)
    R4_V_MUL_F32_E32     (24 + _i*4 + 2), 36, (24 + _i*4 + 2)
    R4_V_MUL_F32_E32     (24 + _i*4 + 3), 36, (24 + _i*4 + 3)
    R4_V_MUL_F32_E32     (24 + _i*4 + 0), R_VSRC(24 + _i*4 + 0), 18
    R4_V_MUL_F32_E32     (24 + _i*4 + 1), R_VSRC(24 + _i*4 + 1), 19
    R4_V_MUL_F32_E32     (24 + _i*4 + 2), R_VSRC(24 + _i*4 + 2), 20
    R4_V_MUL_F32_E32     (24 + _i*4 + 3), R_VSRC(24 + _i*4 + 3), 21
    R4_GLOBAL_STORE_B128 3, (24 + _i*4), 8, 0
%if _i < 4
    R4_V_ADD_NC_U32_E32  3, 30, 3
%endif
%assign _i (_i + 1)
%endrep
    R4_S_ENDPGM

.fast_nw_f32:
    ; F32 norm_w: double-buffered b128 loads in v[8:11] and v[12:15]
    R4_V_MOV_B32_E32     5, R_VSRC(3)               ; v5 = load off
    R4_GLOBAL_LOAD_B128  8,  5, 10, 0               ; w0
    R4_V_ADD_NC_U32_E32  5, 30, 5
    R4_GLOBAL_LOAD_B128  12, 5, 10, 0               ; w1
    R4_V_ADD_NC_U32_E32  5, 30, 5

%assign _i 0
%rep 5
%if _i < 4
    R4_S_WAIT_LOADCNT    1
%else
    R4_S_WAIT_LOADCNT    0
%endif
%assign _wb (8 + ((_i & 1) * 4))
    R4_V_MUL_F32_E32     (24 + _i*4 + 0), 36, (24 + _i*4 + 0)
    R4_V_MUL_F32_E32     (24 + _i*4 + 1), 36, (24 + _i*4 + 1)
    R4_V_MUL_F32_E32     (24 + _i*4 + 2), 36, (24 + _i*4 + 2)
    R4_V_MUL_F32_E32     (24 + _i*4 + 3), 36, (24 + _i*4 + 3)
    R4_V_MUL_F32_E32     (24 + _i*4 + 0), R_VSRC(24 + _i*4 + 0), (_wb + 0)
    R4_V_MUL_F32_E32     (24 + _i*4 + 1), R_VSRC(24 + _i*4 + 1), (_wb + 1)
    R4_V_MUL_F32_E32     (24 + _i*4 + 2), R_VSRC(24 + _i*4 + 2), (_wb + 2)
    R4_V_MUL_F32_E32     (24 + _i*4 + 3), R_VSRC(24 + _i*4 + 3), (_wb + 3)
    R4_GLOBAL_STORE_B128 3, (24 + _i*4), 8, 0
%if _i < 3
    R4_GLOBAL_LOAD_B128  _wb, 5, 10, 0
    R4_V_ADD_NC_U32_E32  5, 30, 5
%endif
%if _i < 4
    R4_V_ADD_NC_U32_E32  3, 30, 3
%endif
%assign _i (_i + 1)
%endrep
    R4_S_ENDPGM

    ; --- General fallback path for D != 5120 ---
.general_collapse:
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_S_MOV_B32_LIT     30, 4096
.gcol_lp:
    R4_V_CMP_GT_U32_E32  28, 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .gcol_done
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
    R4_S_BRANCH          .gcol_lp
.gcol_done:
    R4_S_MOV_B32         S_EXEC_LO, 29

    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_LSHL_B32        31, 24, R_IMM(2)
    R4_V_MOV_B32_E32     3, 31
    R4_DS_STORE_B32      3, 4, 160
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .wait_rs_u_gen
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_DS_LOAD_B32       4, 3, 160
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
    R4_DS_STORE_B32      3, 5, 192
    R4_S_MOV_B32         S_EXEC_LO, 29
.wait_rs_u_gen:
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_STORECNT   0
    R4_S_BARRIER
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       5, 3, 192
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 36, 5

    R4_S_AND_B32         21, 21, R_IMM(1)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 0
    R4_S_MOV_B32_LIT     31, 2048
.gnorm_lp:
    R4_V_CMP_GT_U32_E32  28, 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .gnorm_done
    R4_GLOBAL_LOAD_B128  8, 3, 8, 0
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gnw_f32
    R4_GLOBAL_LOAD_B64   12, 5, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_LIT     15, 0xFFFF0000, 13
    R4_V_LSHLREV_B32_E32 14, R_IMM(16),  13
    R4_V_AND_B32_LIT     13, 0xFFFF0000, 12
    R4_V_LSHLREV_B32_E32 12, R_IMM(16),  12
    R4_S_BRANCH          .gnw_apply
.gnw_f32:
    R4_GLOBAL_LOAD_B128  12, 3, 10, 0
    R4_S_WAIT_LOADCNT    0
.gnw_apply:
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
    R4_S_BRANCH          .gnorm_lp
.gnorm_done:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_ENDPGM
