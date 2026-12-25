; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; k_dsv41_engram_apply.asm - DeepSeek-V4.1 Engram gated residual inject.
; 4 WGs (1 per HC stream) compute normalized dot gate + residual add of kv[4]
; matching Sushi ENGRAM_SOURCE. ABI and grid: see dsv41_moe_abi.md.
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_moe_isa.inc"

RDNA4_KERNEL_DESC 256, 64, 128, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = stream j (0..3)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=x, s[8:9]=kv, s[10:11]=q_w
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=k_w, s14=D, s15=flags
    R4_S_LOAD_B32        16, 0, 48                  ; s16 = eps_bits
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, R_IMM(4)
    R4_S_CBRANCH_SCC0    .exit

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_eps
    R4_S_MOV_B32_LIT     16, 0x1E3CE508             ; 1e-20f
.have_eps:

    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 17, 2                    ; s17 = wave (0..7)

    R4_S_AND_B32         15, 15, R_IMM(1)           ; 0=f32, 1=bf16
    R4_S_OR_B32          18, 12, 13                 ; s18 = (k_w != 0)
    R4_S_LSHL_B32        19, 14, R_IMM(2)           ; s19 = D * 4 (f32 row bytes)
    R4_S_LSHL_B32        20, 14, R_IMM(1)           ; s20 = D * 2 (bf16 row bytes)

    ; Shared value pointer: s[22:23] = kv + 4 * (D * 4)
    R4_S_LSHL_B32        21, 19, R_IMM(2)           ; 4 * D * 4
    R4_S_ADD_CO_U32      22, 8, 21
    R4_S_ADD_CO_CI_U32   23, 9, R_IMM(0)

    ; Offset out, x, kv (key_j) by j * (D * 4)
    R4_S_MUL_I32         21, 2, 19
    R4_S_ADD_CO_U32      4, 4, 21
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 21
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Offset q_w and k_w by j * (bf16 ? D*2 : D*4)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .qw_f32_off
    R4_S_MUL_I32         21, 2, 20
.qw_f32_off:
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 21
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; ========================================================================
    ; Pass 1: Reduce sh = sum(x^2), sk = sum(k^2), sd = sum((x*qk)*k)
    ; ========================================================================
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; sh
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; sk
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; sd
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16 (f32 off)
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 0             ; v7 = tid * 8  (bf16 off)
    R4_S_MOV_B32_LIT     24, 4096                   ; 256 * 16
    R4_S_MOV_B32_LIT     25, 2048                   ; 256 * 8

.red_lp:
    R4_V_CMP_GT_U32_E32  19, 3
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_done

    R4_GLOBAL_LOAD_B128  8,  3, 6, 0                ; x[0..3]
    R4_GLOBAL_LOAD_B128  12, 3, 8, 0                ; k[0..3]

    ; Load q_w (f32 or bf16) -> v16..v19
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ld_qw_bf16
    R4_GLOBAL_LOAD_B128  16, 3, 10, 0
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wait_qk_f32
    R4_GLOBAL_LOAD_B128  20, 3, 12, 0
.wait_qk_f32:
    R4_S_WAIT_LOADCNT    0
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .qk_ready
    R4_V_MUL_F32_E32     16, R_VSRC(16), 20
    R4_V_MUL_F32_E32     17, R_VSRC(17), 21
    R4_V_MUL_F32_E32     18, R_VSRC(18), 22
    R4_V_MUL_F32_E32     19, R_VSRC(19), 23
    R4_S_BRANCH          .qk_ready

.ld_qw_bf16:
    R4_GLOBAL_LOAD_B64   16, 7, 10, 0
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wait_qk_bf16
    R4_GLOBAL_LOAD_B64   20, 7, 12, 0
.wait_qk_bf16:
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_LIT     19, 0xFFFF0000, 17
    R4_V_LSHLREV_B32_E32 18, R_IMM(16),  17
    R4_V_AND_B32_LIT     17, 0xFFFF0000, 16
    R4_V_LSHLREV_B32_E32 16, R_IMM(16),  16
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .qk_ready
    R4_V_AND_B32_LIT     23, 0xFFFF0000, 21
    R4_V_LSHLREV_B32_E32 22, R_IMM(16),  21
    R4_V_AND_B32_LIT     21, 0xFFFF0000, 20
    R4_V_LSHLREV_B32_E32 20, R_IMM(16),  20
    R4_V_MUL_F32_E32     16, R_VSRC(16), 20
    R4_V_MUL_F32_E32     17, R_VSRC(17), 21
    R4_V_MUL_F32_E32     18, R_VSRC(18), 22
    R4_V_MUL_F32_E32     19, R_VSRC(19), 23

.qk_ready:
    ; sh += x^2, sk += k^2, sd += (x * qk) * k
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
    R4_S_BRANCH          .red_lp

.red_done:
    R4_S_MOV_B32         S_EXEC_LO, 26

    ; Wave32 sums -> LDS[0..95] (sh at +0, sk at +32, sd at +64)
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

    ; Wave 0 finishes 8-wave reduction and computes scalar gate g_j -> LDS[96]
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .wait_gate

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
    ; inv_D = 1 / float(D), inv_sqrt_D = rsqrt(float(D))
    R4_V_CVT_F32_U32_E32 8, 14                      ; float(D)
    R4_RCP_NR_F32        9, 8, 10                   ; 1 / D
    R4_RSQ_NR_F32        10, 8, 11, 12              ; 1 / sqrt(D)

    ; rh = rsqrt(sh / D + eps), rk = rsqrt(sk / D + eps)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 9
    R4_V_ADD_F32_E32     4, 16, 4
    R4_RSQ_NR_F32        11, 4, 12, 13              ; rh

    R4_V_MUL_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     5, 16, 5
    R4_RSQ_NR_F32        12, 5, 13, 14              ; rk

    ; dot = sd * (rh * rk) * (1 / sqrt(D))
    R4_V_MUL_F32_E32     11, R_VSRC(11), 12
    R4_V_MUL_F32_E32     6,  R_VSRC(6),  11
    R4_V_MUL_F32_E32     6,  R_VSRC(6),  10         ; v6 = dot

    ; mg = sqrt(max(|dot|, 1e-6f))
    R4_V_AND_B32_LIT     13, 0x7FFFFFFF, 6          ; |dot|
    R4_V_MAX_NUM_F32_LIT 13, 0x358637BD, 13         ; max(|dot|, 1e-6f)
    R4_V_SQRT_F32_E32    13, R_VSRC(13)             ; v13 = mg = |s|

    ; y = 1 / (1 + exp(mg)), g = (dot < 0) ? y : (1 - y)
    R4_V_MUL_F32_LIT     14, 0x3FB8AA3B, 13         ; mg * log2(e)
    R4_V_EXP_F32_E32     14, R_VSRC(14)             ; exp(mg)
    R4_V_ADD_F32_E32     14, R_F1, 14               ; 1 + exp(mg)
    R4_V_RCP_F32_E32     15, R_VSRC(14)             ; y
    R4_V_SUB_F32_E32     16, R_F1, 15               ; 1 - y
    R4_V_CMP_GT_F32_E32  R_IMM(0), 6                ; vcc = (0 > dot) = (dot < 0)
    R4_V_CNDMASK_B32_E32 15, R_VSRC(16), 15         ; g_j

    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_STORE_B32      3, 15, 96
    R4_S_MOV_B32         S_EXEC_LO, 26

.wait_gate:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_DS_LOAD_B32       15, 3, 96
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 28, 15                   ; s28 = g_j

    ; ========================================================================
    ; Pass 2: out_x_hc[j, c] = x_hc[j, c] + g_j * kv[4, c]
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16
.add_lp:
    R4_V_CMP_GT_U32_E32  19, 3
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .add_done
    R4_GLOBAL_LOAD_B128  8,  3, 6,  0               ; x[j]
    R4_GLOBAL_LOAD_B128  12, 3, 22, 0               ; v = kv[4]
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    8,  28, 12
    R4_V_FMAC_F32_E32    9,  28, 13
    R4_V_FMAC_F32_E32    10, 28, 14
    R4_V_FMAC_F32_E32    11, 28, 15
    R4_GLOBAL_STORE_B128 3,  8,  4, 0
    R4_V_ADD_NC_U32_E32  3,  24, 3
    R4_S_MOV_B32         S_EXEC_LO, 26
    R4_S_BRANCH          .add_lp
.add_done:
    R4_S_MOV_B32         S_EXEC_LO, 26

.exit:
    R4_S_ENDPGM
