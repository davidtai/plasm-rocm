; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_gemv_small.asm
; RDNA4 (gfx1201) Small GEMV / Double-Buffered 4-Wave Coop-LDS VOPD Small GEMM
; (BF16 if flags & 1, else F32).
; Computes y_f32[tok, row] = dot(W[row, 0..K-1], x_f32[tok, 0..K-1]).
;
; Three paths (all non-WMMA, gfx11-parity VOPD -> translates cleanly to gfx1151):
;   B == 1    : 2-wave split-K, 1 row/WG, bx=64, lds=64, grid_x = M * 64
;   2 <= B <=8: 2-wave split-K, 1 row x B tokens/WG, parallel x loads + VOPD,
;               bx=64, lds=64, grid_x = M * 64
;   B > 8     : 4-wave double-buffered coop-LDS 32 rows x 8 tokens/WG
;               (8 rows/wave, each wave loads 2 tokens of x -> 2x4 KiB LDS,
;               software-pipelined W[0..7] + x[0..1] prefetch overlapped with
;               128 VOPD dual-issue FMAs, 1 barrier/K-tile),
;               bx=128, lds=8192, grid_x = ceil(M/32) * ceil(B/8) * 128
;
; Kernarg (48B):
;   +0x00 u64 y_f32  (F32[B, M])
;   +0x08 u64 W_ptr  (BF16[M, K] or F32[M, K])
;   +0x10 u64 x_f32  (F32[B, K])
;   +0x18 u32 M      (24, 32, 128, 256, 576)
;   +0x1C u32 K      (2304)
;   +0x20 u32 B      (1..1024)
;   +0x24 u32 flags  (bit 0: BF16 weights)
; Launch:
;   B <= 8: block_x = 64,  lds_bytes = 64,   grid_x = M * 64
;   B >  8: block_x = 128, lds_bytes = 8192, grid_x = ceil(M/32) * ceil(B/8) * 128
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 152, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_STORE_B128 3                   ; vaddr, vdata(4), offset16
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3                    ; vdst(4), vaddr, offset16
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6                 ; vdstX(even), srcX0(9b), vsrcX1, vdstY(odd), srcY0(9b), vsrcY1
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

; VOPD 8-row x 4-elem FMA into acc[ab..ab+7] from W[wb..wb+31] and x[xb..xb+3] (xb=6 or 10).
; Alternating rows 0..3 and 4..7 gives >=4-op RAW spacing; bank-spread & gfx11 parity clean.
%macro PF_VOPD_8X4 3                        ; acc_base (0 mod 8), w_base (0 mod 4), x_base (2 mod 4)
    R4_V_DUAL_FMAC_F32 (%1 + 0), R_VSRC(%2 +  0), (%3 + 0), (%1 + 1), R_VSRC(%2 +  5), (%3 + 1)
    R4_V_DUAL_FMAC_F32 (%1 + 2), R_VSRC(%2 +  8), (%3 + 0), (%1 + 3), R_VSRC(%2 + 13), (%3 + 1)
    R4_V_DUAL_FMAC_F32 (%1 + 4), R_VSRC(%2 + 16), (%3 + 0), (%1 + 5), R_VSRC(%2 + 21), (%3 + 1)
    R4_V_DUAL_FMAC_F32 (%1 + 6), R_VSRC(%2 + 24), (%3 + 0), (%1 + 7), R_VSRC(%2 + 29), (%3 + 1)
    R4_V_DUAL_FMAC_F32 (%1 + 0), R_VSRC(%2 +  2), (%3 + 2), (%1 + 1), R_VSRC(%2 +  7), (%3 + 3)
    R4_V_DUAL_FMAC_F32 (%1 + 2), R_VSRC(%2 + 10), (%3 + 2), (%1 + 3), R_VSRC(%2 + 15), (%3 + 3)
    R4_V_DUAL_FMAC_F32 (%1 + 4), R_VSRC(%2 + 18), (%3 + 2), (%1 + 5), R_VSRC(%2 + 23), (%3 + 3)
    R4_V_DUAL_FMAC_F32 (%1 + 6), R_VSRC(%2 + 26), (%3 + 2), (%1 + 7), R_VSRC(%2 + 31), (%3 + 3)
    R4_V_DUAL_FMAC_F32 (%1 + 0), R_VSRC(%2 +  1), (%3 + 1), (%1 + 1), R_VSRC(%2 +  4), (%3 + 0)
    R4_V_DUAL_FMAC_F32 (%1 + 2), R_VSRC(%2 +  9), (%3 + 1), (%1 + 3), R_VSRC(%2 + 12), (%3 + 0)
    R4_V_DUAL_FMAC_F32 (%1 + 4), R_VSRC(%2 + 17), (%3 + 1), (%1 + 5), R_VSRC(%2 + 20), (%3 + 0)
    R4_V_DUAL_FMAC_F32 (%1 + 6), R_VSRC(%2 + 25), (%3 + 1), (%1 + 7), R_VSRC(%2 + 28), (%3 + 0)
    R4_V_DUAL_FMAC_F32 (%1 + 0), R_VSRC(%2 +  3), (%3 + 3), (%1 + 1), R_VSRC(%2 +  6), (%3 + 2)
    R4_V_DUAL_FMAC_F32 (%1 + 2), R_VSRC(%2 + 11), (%3 + 3), (%1 + 3), R_VSRC(%2 + 14), (%3 + 2)
    R4_V_DUAL_FMAC_F32 (%1 + 4), R_VSRC(%2 + 19), (%3 + 3), (%1 + 5), R_VSRC(%2 + 22), (%3 + 2)
    R4_V_DUAL_FMAC_F32 (%1 + 6), R_VSRC(%2 + 27), (%3 + 3), (%1 + 7), R_VSRC(%2 + 30), (%3 + 2)
%endmacro

%macro UNPACK_BF16_4 1                      ; base
    R4_V_LSHLREV_B32_E32 (%1 + 0), R_IMM(16), (%1 + 2)
    R4_V_AND_B32_E32     (%1 + 1), 26, (%1 + 2)
    R4_V_LSHLREV_B32_E32 (%1 + 2), R_IMM(16), (%1 + 3)
    R4_V_AND_B32_E32     (%1 + 3), 26, (%1 + 3)
%endmacro

%macro PF_ISSUE_XW 1                        ; w_vbase (88 or 120)
    R4_GLOBAL_LOAD_B128  14, 1, 48, 0               ; x_w[0]
    R4_GLOBAL_LOAD_B128  18, 1, 50, 0               ; x_w[1]
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%bf16
%assign _wi 0
%rep 8
    R4_GLOBAL_LOAD_B128  (%1 + _wi * 4), 1, (32 + _wi * 2), 0
%assign _wi (_wi + 1)
%endrep
    R4_S_BRANCH          %%step
%%bf16:
%assign _wi 0
%rep 8
    R4_GLOBAL_LOAD_B64   (%1 + _wi * 4 + 2), 3, (32 + _wi * 2), 0
%assign _wi (_wi + 1)
%endrep
%%step:
    R4_S_ADD_CO_U32      48, 48, 22
    R4_S_ADD_CO_CI_U32   49, 49, R_IMM(0)
    R4_S_ADD_CO_U32      50, 50, 22
    R4_S_ADD_CO_CI_U32   51, 51, R_IMM(0)
%assign _wi 0
%rep 8
    R4_S_ADD_CO_U32      (32 + _wi * 2), (32 + _wi * 2), 23
    R4_S_ADD_CO_CI_U32   (33 + _wi * 2), (33 + _wi * 2), R_IMM(0)
%assign _wi (_wi + 1)
%endrep
%endmacro

%macro PF_UNPACK_W8 1                       ; w_vbase
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%ok
%assign _wi 0
%rep 8
    UNPACK_BF16_4        (%1 + _wi * 4)
%assign _wi (_wi + 1)
%endrep
%%ok:
%endmacro

; Stream 8 tokens from LDS buffer (lds_base = 0 or 4096) with W in w_vbase.
%macro PF_COMPUTE_STAGE 2                   ; lds_base (0 or 4096), w_vbase (88 or 120)
    R4_DS_LOAD_B128      6, 1, (%1 + 0)
%assign _t 0
%rep 8
    %if (_t & 1) == 0
        %assign _xb  6
        %assign _xbn 10
    %else
        %assign _xb  10
        %assign _xbn 6
    %endif
    %if _t < 7
        R4_DS_LOAD_B128  _xbn, 1, (%1 + (_t + 1) * 512)
        R4_S_WAIT_DSCNT  1
    %else
        R4_S_WAIT_DSCNT  0
    %endif
    PF_VOPD_8X4          (24 + _t * 8), %2, _xb
%assign _t (_t + 1)
%endrep
%endmacro

; Exact (0,1,2,3) FMA order matching B==1 for bit-exact batch invariance across all B<=8 rows.
%macro B8_VOPD_PAIR 3                       ; acc_even, xb0, xb1
    R4_V_FMAC_F32_E32    (%1 + 0), R_VSRC(4), (%2 + 0)
    R4_V_FMAC_F32_E32    (%1 + 1), R_VSRC(4), (%3 + 0)
    R4_V_FMAC_F32_E32    (%1 + 0), R_VSRC(5), (%2 + 1)
    R4_V_FMAC_F32_E32    (%1 + 1), R_VSRC(5), (%3 + 1)
    R4_V_FMAC_F32_E32    (%1 + 0), R_VSRC(6), (%2 + 2)
    R4_V_FMAC_F32_E32    (%1 + 1), R_VSRC(6), (%3 + 2)
    R4_V_FMAC_F32_E32    (%1 + 0), R_VSRC(7), (%2 + 3)
    R4_V_FMAC_F32_E32    (%1 + 1), R_VSRC(7), (%3 + 3)
%endmacro

%macro WAVE32_SUM4_F32 1                    ; base
%assign _wi 0
%rep 4
    R4_V_ADD_F32_DPP     (%1 + _wi), (%1 + _wi), (%1 + _wi), 0x00B1
    R4_V_ADD_F32_DPP     (%1 + _wi), (%1 + _wi), (%1 + _wi), 0x004E
    R4_V_ADD_F32_DPP     (%1 + _wi), (%1 + _wi), (%1 + _wi), 0x0164
    R4_V_ADD_F32_DPP     (%1 + _wi), (%1 + _wi), (%1 + _wi), 0x0168
%assign _wi (_wi + 1)
%endrep
    R4_DS_BPERMUTE_B32   8,  6, (%1 + 0)
    R4_DS_BPERMUTE_B32   9,  6, (%1 + 1)
    R4_DS_BPERMUTE_B32   10, 6, (%1 + 2)
    R4_DS_BPERMUTE_B32   11, 6, (%1 + 3)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     (%1 + 0), R_VSRC(%1 + 0), 8
    R4_V_ADD_F32_E32     (%1 + 1), R_VSRC(%1 + 1), 9
    R4_V_ADD_F32_E32     (%1 + 2), R_VSRC(%1 + 2), 10
    R4_V_ADD_F32_E32     (%1 + 3), R_VSRC(%1 + 3), 11
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    R4_S_LOAD_B64        12, 0, 32                  ; s12=B, s13=flags
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_S_CMP_EQ_U32      10, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_S_CMP_LT_U32      R_IMM(8), 12               ; B > 8?
    R4_S_CBRANCH_SCC1    .pf_path
    R4_S_CMP_LT_U32      R_IMM(1), 12               ; 2 <= B <= 8?
    R4_S_CBRANCH_SCC1    .b8_path

    ; =========================================================================
    ; Path 1: B == 1 (2-wave split-K, 1 row/WG, tgid = row)
    ; =========================================================================
    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        16, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_S_LSHR_B32        20, 11, R_IMM(8)
    R4_S_LSHL_B32        21, 20, R_IMM(8)
    R4_S_MOV_B32_LIT     22, 1024
    R4_S_MOV_B32_LIT     23, 512
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0

    R4_S_AND_B32         16, 13, R_IMM(1)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .b1_bf16

    R4_S_LSHL_B32        18, 11, R_IMM(2)
    R4_S_MUL_I32         16, 2, 18
    R4_S_MUL_HI_U32      17, 2, 18
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, 17
    R4_S_MOV_B32         19, R_IMM(0)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .b1_f32_tail
.b1_f32_lp:
    R4_GLOBAL_LOAD_B128  4, 2, 6, 0
    R4_GLOBAL_LOAD_B128  8, 2, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    1, R_VSRC(4), 8
    R4_V_FMAC_F32_E32    1, R_VSRC(5), 9
    R4_V_FMAC_F32_E32    1, R_VSRC(6), 10
    R4_V_FMAC_F32_E32    1, R_VSRC(7), 11
    R4_S_ADD_CO_U32      6, 6, 22
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 22
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, 20
    R4_S_CBRANCH_SCC1    .b1_f32_lp

.b1_f32_tail:
    R4_S_CMP_LT_U32      21, 11
    R4_S_CBRANCH_SCC0    .b1_reduce
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 0
    R4_S_MOV_B32_LIT     24, 256
.b1_f32_tlp:
    R4_V_ADD_NC_U32_E32  13, 21, 0
    R4_V_CMP_GT_U32_E32  11, 13
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .b1_f32_tskip
    R4_GLOBAL_LOAD_B32   4, 12, 6, 0
    R4_GLOBAL_LOAD_B32   8, 12, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    1, R_VSRC(4), 8
.b1_f32_tskip:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      21, 21, R_IMM(64)
    R4_S_CMP_LT_U32      21, 11
    R4_S_CBRANCH_SCC1    .b1_f32_tlp
    R4_S_BRANCH          .b1_reduce

.b1_bf16:
    R4_S_LSHL_B32        18, 11, R_IMM(1)
    R4_S_MUL_I32         16, 2, 18
    R4_S_MUL_HI_U32      17, 2, 18
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, 17
    R4_S_MOV_B32_LIT     26, 0xFFFF0000
    R4_S_MOV_B32         19, R_IMM(0)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .b1_bf16_tail
.b1_bf16_lp:
    R4_GLOBAL_LOAD_B64   4, 3, 6, 0
    R4_GLOBAL_LOAD_B128  8, 2, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 4
    R4_V_AND_B32_E32     7, 26, 4
    R4_V_FMAC_F32_E32    1, R_VSRC(6), 8
    R4_V_FMAC_F32_E32    1, R_VSRC(7), 9
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 5
    R4_V_AND_B32_E32     7, 26, 5
    R4_V_FMAC_F32_E32    1, R_VSRC(6), 10
    R4_V_FMAC_F32_E32    1, R_VSRC(7), 11
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 22
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, 20
    R4_S_CBRANCH_SCC1    .b1_bf16_lp

.b1_bf16_tail:
    R4_S_CMP_LT_U32      21, 11
    R4_S_CBRANCH_SCC0    .b1_reduce
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 14, R_IMM(1), 0
    R4_S_MOV_B32_LIT     24, 256
    R4_S_MOV_B32_LIT     27, 128
.b1_bf16_tlp:
    R4_V_ADD_NC_U32_E32  13, 21, 0
    R4_V_CMP_GT_U32_E32  11, 13
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .b1_bf16_tskip
    R4_GLOBAL_LOAD_U16   4, 14, 6, 0
    R4_GLOBAL_LOAD_B32   8, 12, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), 4
    R4_V_FMAC_F32_E32    1, R_VSRC(4), 8
.b1_bf16_tskip:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_ADD_CO_U32      6, 6, 27
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      21, 21, R_IMM(64)
    R4_S_CMP_LT_U32      21, 11
    R4_S_CBRANCH_SCC1    .b1_bf16_tlp

.b1_reduce:
    R4_WAVE32_SUM_F32    1, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .b1_skip_w1
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_STORE_B32      6, 1, 0
    R4_S_WAIT_DSCNT      0
.b1_skip_w1:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_BARRIER
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 7
    R4_GLOBAL_STORE_B32  6, 1, 4, 0
    R4_S_ENDPGM

    ; =========================================================================
    ; Path 2: 2 <= B <= 8 (2-wave split-K, parallel x loads + VOPD, grid=M*64)
    ; =========================================================================
.b8_path:
    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        16, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        28, 10, R_IMM(2)

    R4_S_LSHL_B32        18, 11, R_IMM(2)
    R4_S_MOV_B32         40, 8
    R4_S_MOV_B32         41, 9
%assign _bt 1
%rep 7
    R4_S_CMP_LT_U32      R_IMM(_bt), 12
    R4_S_CBRANCH_SCC0    .b8_xclamp_%+_bt
    R4_S_ADD_CO_U32      (40 + _bt * 2), (40 + (_bt - 1) * 2), 18
    R4_S_ADD_CO_CI_U32   (41 + _bt * 2), (41 + (_bt - 1) * 2), R_IMM(0)
    R4_S_BRANCH          .b8_xok_%+_bt
.b8_xclamp_%+_bt:
    R4_S_MOV_B32         (40 + _bt * 2), 8
    R4_S_MOV_B32         (41 + _bt * 2), 9
.b8_xok_%+_bt:
%assign _bt (_bt + 1)
%endrep

%assign _z 16
%rep 8
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep

    R4_S_LSHR_B32        20, 11, R_IMM(8)
    R4_S_LSHL_B32        21, 20, R_IMM(8)
    R4_S_MOV_B32_LIT     22, 1024
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0

    R4_S_AND_B32         31, 13, R_IMM(1)
    R4_S_MOV_B32         19, 18
    R4_S_MOV_B32_LIT     23, 1024
    R4_S_MOV_B32_LIT     26, 0xFFFF0000
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .b8_ws_ok
    R4_S_LSHL_B32        19, 11, R_IMM(1)
    R4_S_MOV_B32_LIT     23, 512
.b8_ws_ok:
    R4_S_MUL_I32         16, 2, 19
    R4_S_MUL_HI_U32      17, 2, 19
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, 17
    R4_S_MOV_B32         19, R_IMM(0)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .b8_tail

.b8_lp:
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .b8_ld_bf16
    R4_GLOBAL_LOAD_B128  4, 2, 6, 0
    R4_S_BRANCH          .b8_ld_x
.b8_ld_bf16:
    R4_GLOBAL_LOAD_B64   6, 3, 6, 0
.b8_ld_x:
    R4_GLOBAL_LOAD_B128  32, 2, 40, 0
    R4_GLOBAL_LOAD_B128  36, 2, 42, 0
%assign _bt 2
%rep 6
    R4_S_CMP_LT_U32      R_IMM(_bt), 12
    R4_S_CBRANCH_SCC0    .b8_ld_done
    R4_GLOBAL_LOAD_B128  (32 + _bt * 4), 2, (40 + _bt * 2), 0
%assign _bt (_bt + 1)
%endrep
.b8_ld_done:
    R4_S_WAIT_LOADCNT    0
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .b8_fma
    UNPACK_BF16_4        4
.b8_fma:
    B8_VOPD_PAIR         16, 32, 36
    R4_S_CMP_LT_U32      R_IMM(2), 12
    R4_S_CBRANCH_SCC0    .b8_step
    B8_VOPD_PAIR         18, 40, 44
    R4_S_CMP_LT_U32      R_IMM(4), 12
    R4_S_CBRANCH_SCC0    .b8_step
    B8_VOPD_PAIR         20, 48, 52
    R4_S_CMP_LT_U32      R_IMM(6), 12
    R4_S_CBRANCH_SCC0    .b8_step
    B8_VOPD_PAIR         22, 56, 60
.b8_step:
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
%assign _bt 0
%rep 8
    R4_S_ADD_CO_U32      (40 + _bt * 2), (40 + _bt * 2), 22
    R4_S_ADD_CO_CI_U32   (41 + _bt * 2), (41 + _bt * 2), R_IMM(0)
%assign _bt (_bt + 1)
%endrep
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, 20
    R4_S_CBRANCH_SCC1    .b8_lp

.b8_tail:
    R4_S_CMP_LT_U32      21, 11
    R4_S_CBRANCH_SCC0    .b8_reduce
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 14, R_IMM(1), 0
    R4_S_MOV_B32_LIT     24, 256
    R4_S_MOV_B32_LIT     27, 256
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .b8_tlp
    R4_S_MOV_B32_LIT     27, 128
.b8_tlp:
    R4_V_ADD_NC_U32_E32  13, 21, 0
    R4_V_CMP_GT_U32_E32  11, 13
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .b8_tskip
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .b8_tbf16
    R4_GLOBAL_LOAD_B32   4, 12, 6, 0
    R4_S_BRANCH          .b8_tx
.b8_tbf16:
    R4_GLOBAL_LOAD_U16   4, 14, 6, 0
.b8_tx:
%assign _bt 0
%rep 8
    R4_GLOBAL_LOAD_B32   (32 + _bt), 12, (40 + _bt * 2), 0
%assign _bt (_bt + 1)
%endrep
    R4_S_WAIT_LOADCNT    0
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .b8_tfma
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), 4
.b8_tfma:
%assign _bt 0
%rep 8
    R4_V_FMAC_F32_E32    (16 + _bt), R_VSRC(4), (32 + _bt)
%assign _bt (_bt + 1)
%endrep
.b8_tskip:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_ADD_CO_U32      6, 6, 27
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
%assign _bt 0
%rep 8
    R4_S_ADD_CO_U32      (40 + _bt * 2), (40 + _bt * 2), 24
    R4_S_ADD_CO_CI_U32   (41 + _bt * 2), (41 + _bt * 2), R_IMM(0)
%assign _bt (_bt + 1)
%endrep
    R4_S_ADD_CO_U32      21, 21, R_IMM(64)
    R4_S_CMP_LT_U32      21, 11
    R4_S_CBRANCH_SCC1    .b8_tlp

.b8_reduce:
    R4_V_MOV_B32_E32     6, R_IMM(64)
    WAVE32_SUM4_F32      16
    WAVE32_SUM4_F32      20

    R4_V_CMP_EQ_U32_E32  R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .b8_skip_w1
    R4_V_MOV_B32_E32     6, R_IMM(0)
%assign _bt 0
%rep 8
    R4_DS_STORE_B32      6, (16 + _bt), (_bt * 4)
%assign _bt (_bt + 1)
%endrep
    R4_S_WAIT_DSCNT      0
.b8_skip_w1:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_BARRIER

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MOV_B32_E32     6, R_IMM(0)
%assign _bt 0
%rep 8
    R4_DS_LOAD_B32       (8 + _bt), 6, (_bt * 4)
%assign _bt (_bt + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _bt 0
%rep 8
    R4_S_CMP_LT_U32      R_IMM(_bt), 12
    R4_S_CBRANCH_SCC0    .done
    R4_V_ADD_F32_E32     (16 + _bt), R_VSRC(16 + _bt), (8 + _bt)
    R4_GLOBAL_STORE_B32  6, (16 + _bt), 4, 0
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
%assign _bt (_bt + 1)
%endrep
    R4_S_ENDPGM

    ; =========================================================================
    ; Path 3: B > 8 — Double-Buffered 4-Wave Coop-LDS 32 rows x 8 tokens/WG
    ;   block_x = 128 (4 Wave32s), lds_bytes = 8192 (2 x 4 KiB ping-pong)
    ;   grid_x  = ceil(M/32) * ceil(B/8) * 128
    ;   Each wave owns 8 rows (v88..v119 / v120..v151 double-buffered W),
    ;   loads 2 tokens of x -> 4 KiB LDS buf, streams 8 tokens x 16 VOPDs
    ; =========================================================================
.pf_path:
    R4_S_ADD_CO_U32      14, 10, R_IMM(31)
    R4_S_LSHR_B32        14, 14, R_IMM(5)           ; n_mtiles = ceil(M/32)

    ; Exact divmod: s15 = b_tile = tgid / n_mtiles, s16 = m_tile = tgid % n_mtiles
    R4_V_CVT_F32_U32_E32 2, 14
    R4_V_RCP_F32_E32     2, R_VSRC(2)
    R4_V_CVT_F32_U32_E32 3, 2
    R4_V_MUL_F32_E32     2, R_VSRC(3), 2
    R4_V_CVT_I32_F32_E32 2, R_VSRC(2)
    R4_V_READFIRSTLANE_B32 15, 2
    R4_S_MUL_I32         17, 15, 14
.pf_div_hi:
    R4_S_CMP_GE_U32      2, 17
    R4_S_CBRANCH_SCC1    .pf_div_hi_ok
    R4_S_SUB_CO_U32      15, 15, R_IMM(1)
    R4_S_SUB_CO_U32      17, 17, 14
    R4_S_BRANCH          .pf_div_hi
.pf_div_hi_ok:
    R4_S_SUB_CO_U32      16, 2, 17
.pf_div_lo:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .pf_div_done
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_BRANCH          .pf_div_lo
.pf_div_done:

    ; tok0 = b_tile * 8 (s15), row_wg = m_tile * 32 (s16)
    R4_S_LSHL_B32        15, 15, R_IMM(3)
    R4_S_LSHL_B32        16, 16, R_IMM(5)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC0    .done
    R4_S_CMP_LT_U32      16, 10
    R4_S_CBRANCH_SCC0    .done

    ; wave_id = tid >> 5 (0..3) -> s17; lane = tid & 31 -> v4
    R4_V_LSHRREV_B32_E32 5, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 17, 5
    R4_V_AND_B32_E32     4, R_IMM(31), 0

    ; row_w = row_wg + wave_id * 8 (s16); s28 = n_rows_w = clamp(M - row_w, 0, 8)
    R4_S_LSHL_B32        24, 17, R_IMM(3)
    R4_S_ADD_CO_U32      16, 16, 24
    R4_S_MOV_B32         28, R_IMM(0)
    R4_S_CMP_LT_U32      16, 10
    R4_S_CBRANCH_SCC0    .pf_nr_ok
    R4_S_SUB_CO_U32      28, 10, 16
    R4_S_CMP_LT_U32      28, R_IMM(8)
    R4_S_CBRANCH_SCC1    .pf_nr_ok
    R4_S_MOV_B32         28, R_IMM(8)
.pf_nr_ok:

    ; s29 = n_toks_wg = min(8, B - tok0)
    R4_S_SUB_CO_U32      29, 12, 15
    R4_S_CMP_LT_U32      29, R_IMM(8)
    R4_S_CBRANCH_SCC1    .pf_nt_ok
    R4_S_MOV_B32         29, R_IMM(8)
.pf_nt_ok:

    ; Build 2 clamped x pointers for this wave (tok0 + wave_id*2 + 0..1) -> s[48:51]
    R4_S_LSHL_B32        18, 11, R_IMM(2)
    R4_S_SUB_CO_U32      27, 12, R_IMM(1)
    R4_S_LSHL_B32        24, 17, R_IMM(1)
    R4_S_ADD_CO_U32      24, 15, 24
%assign _pt 0
%rep 2
    R4_S_ADD_CO_U32      25, 24, R_IMM(_pt)
    R4_S_CMP_LT_U32      27, 25
    R4_S_CBRANCH_SCC0    .pf_xok_%+_pt
    R4_S_MOV_B32         25, 27
.pf_xok_%+_pt:
    R4_S_MUL_I32         26, 25, 18
    R4_S_MUL_HI_U32      30, 25, 18
    R4_S_ADD_CO_U32      (48 + _pt * 2), 8, 26
    R4_S_ADD_CO_CI_U32   (49 + _pt * 2), 9, 30
%assign _pt (_pt + 1)
%endrep

    ; Build 8 clamped W pointers for this wave (row_w + 0..7) -> s[32:47]
    R4_S_MOV_B32         19, 18
    R4_S_AND_B32         31, 13, R_IMM(1)
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pf_ws_ok
    R4_S_LSHL_B32        19, 11, R_IMM(1)
.pf_ws_ok:
    R4_S_SUB_CO_U32      27, 10, R_IMM(1)
%assign _pm 0
%rep 8
    R4_S_ADD_CO_U32      25, 16, R_IMM(_pm)
    R4_S_CMP_LT_U32      27, 25
    R4_S_CBRANCH_SCC0    .pf_wok_%+_pm
    R4_S_MOV_B32         25, 27
.pf_wok_%+_pm:
    R4_S_MUL_I32         26, 25, 19
    R4_S_MUL_HI_U32      30, 25, 19
    R4_S_ADD_CO_U32      (32 + _pm * 2), 6, 26
    R4_S_ADD_CO_CI_U32   (33 + _pm * 2), 7, 30
%assign _pm (_pm + 1)
%endrep

    ; v1 = lane * 16 (LDS rd & F32 b128), v2 = wave*1024 + lane*16 (LDS st), v3 = lane * 8 (BF16 b64)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 4
    R4_S_LSHL_B32        24, 17, R_IMM(10)          ; wave_id * 1024
    R4_V_ADD_NC_U32_E32  2, 24, 1
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 4

    ; Zero 64 accumulators v24..v87 (8 tokens x 8 rows)
%assign _z 24
%rep 64
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep

    R4_S_LSHR_B32        20, 11, R_IMM(7)           ; s20 = K / 128
    R4_S_LSHL_B32        21, 20, R_IMM(7)
    R4_S_MOV_B32_LIT     22, 512
    R4_S_MOV_B32_LIT     23, 512
    R4_S_MOV_B32_LIT     26, 0xFFFF0000
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pf_wst_ok
    R4_S_MOV_B32_LIT     23, 256
.pf_wst_ok:

    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pf_tail

    ; --- Prologue: load tile 0 into buf0 (LDS 0..4095) and W0 (v88..v119) ---
    PF_ISSUE_XW          88
    R4_S_WAIT_LOADCNT    8
    R4_DS_STORE_B128     2, 14, 0
    R4_DS_STORE_B128     2, 18, 512
    R4_S_WAIT_LOADCNT_DSCNT 0
    PF_UNPACK_W8         88
    R4_S_BARRIER

    ; s24 = remaining tiles after tile 0 = n_vec128 - 1
    R4_S_SUB_CO_U32      24, 20, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pf_epilog_buf0

    ; --- Software-pipelined 2-stage loop (1 barrier/tile, 100% global-to-VOPD overlap) ---
.pf_pipe_lp:
    ; Stage 0: compute buf0+W0 while prefetching tile_next into W1+x_nxt -> buf1
    PF_ISSUE_XW          120
    PF_COMPUTE_STAGE     0, 88
    R4_S_WAIT_LOADCNT    8
    R4_DS_STORE_B128     2, 14, 4096
    R4_DS_STORE_B128     2, 18, 4608
    R4_S_WAIT_LOADCNT_DSCNT 0
    PF_UNPACK_W8         120
    R4_S_BARRIER

    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pf_epilog_buf1

    ; Stage 1: compute buf1+W1 while prefetching tile_next into W0+x_nxt -> buf0
    PF_ISSUE_XW          88
    PF_COMPUTE_STAGE     4096, 120
    R4_S_WAIT_LOADCNT    8
    R4_DS_STORE_B128     2, 14, 0
    R4_DS_STORE_B128     2, 18, 512
    R4_S_WAIT_LOADCNT_DSCNT 0
    PF_UNPACK_W8         88
    R4_S_BARRIER

    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pf_pipe_lp

.pf_epilog_buf0:
    PF_COMPUTE_STAGE     0, 88
    R4_S_BRANCH          .pf_tail

.pf_epilog_buf1:
    PF_COMPUTE_STAGE     4096, 120

    ; --- Arbitrary-K tail (steps of 32, coop-LDS 8 tokens x 128 B = 1024 B) ---
.pf_tail:
    R4_S_CMP_LT_U32      21, 11
    R4_S_CBRANCH_SCC0    .pf_reduce
    R4_S_BARRIER
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 4
    R4_V_LSHLREV_B32_E32 15, R_IMM(1), 4
    R4_S_LSHL_B32        24, 17, R_IMM(8)           ; wave_id * 256
    R4_V_ADD_NC_U32_E32  16, 24, 14
    R4_S_MOV_B32_LIT     22, 128
    R4_S_MOV_B32_LIT     23, 128
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pf_tlp
    R4_S_MOV_B32_LIT     23, 64
.pf_tlp:
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
%assign _wi 0
%rep 8
    R4_V_MOV_B32_E32     (88 + _wi), R_IMM(0)
%assign _wi (_wi + 1)
%endrep
    R4_V_ADD_NC_U32_E32  5, 21, 4
    R4_V_CMP_GT_U32_E32  11, 5
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .pf_t_ld_done
    R4_GLOBAL_LOAD_B32   6, 14, 48, 0
    R4_GLOBAL_LOAD_B32   7, 14, 50, 0
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pf_t_bf16
%assign _wi 0
%rep 8
    R4_GLOBAL_LOAD_B32   (88 + _wi), 14, (32 + _wi * 2), 0
%assign _wi (_wi + 1)
%endrep
    R4_S_BRANCH          .pf_t_ld_done
.pf_t_bf16:
%assign _wi 0
%rep 8
    R4_GLOBAL_LOAD_U16   (88 + _wi), 15, (32 + _wi * 2), 0
%assign _wi (_wi + 1)
%endrep
.pf_t_ld_done:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_LOADCNT    0
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pf_t_st
%assign _wi 0
%rep 8
    R4_V_LSHLREV_B32_E32 (88 + _wi), R_IMM(16), (88 + _wi)
%assign _wi (_wi + 1)
%endrep
.pf_t_st:
    R4_DS_STORE_B32      16, 6, 0
    R4_DS_STORE_B32      16, 7, 128
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
%assign _t 0
%rep 8
    R4_DS_LOAD_B32       6, 14, (_t * 128)
    R4_S_WAIT_DSCNT      0
%assign _wi 0
%rep 8
    R4_V_FMAC_F32_E32    (24 + _t * 8 + _wi), R_VSRC(88 + _wi), 6
%assign _wi (_wi + 1)
%endrep
%assign _t (_t + 1)
%endrep
    R4_S_BARRIER
    R4_S_ADD_CO_U32      48, 48, 22
    R4_S_ADD_CO_CI_U32   49, 49, R_IMM(0)
    R4_S_ADD_CO_U32      50, 50, 22
    R4_S_ADD_CO_CI_U32   51, 51, R_IMM(0)
%assign _wi 0
%rep 8
    R4_S_ADD_CO_U32      (32 + _wi * 2), (32 + _wi * 2), 23
    R4_S_ADD_CO_CI_U32   (33 + _wi * 2), (33 + _wi * 2), R_IMM(0)
%assign _wi (_wi + 1)
%endrep
    R4_S_ADD_CO_U32      21, 21, R_IMM(32)
    R4_S_CMP_LT_U32      21, 11
    R4_S_CBRANCH_SCC1    .pf_tlp

    ; --- Reduce 8 tokens x 8 rows per wave and coalesced 8-lane store ---
.pf_reduce:
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_S_MUL_I32         24, 15, 10
    R4_S_ADD_CO_U32      24, 24, 16
    R4_S_LSHL_B32        25, 24, R_IMM(2)
    R4_S_LSHR_B32        27, 24, R_IMM(30)
    R4_S_ADD_CO_U32      4, 4, 25
    R4_S_ADD_CO_CI_U32   5, 5, 27
    R4_S_LSHL_B32        30, 10, R_IMM(2)

    R4_V_MOV_B32_E32     6, R_IMM(64)
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 4
    R4_V_CMP_GT_U32_E32  28, 4
    R4_S_MOV_B32         27, S_VCC_LO

%assign _t 0
%rep 8
    R4_S_CMP_LT_U32      R_IMM(_t), 29
    R4_S_CBRANCH_SCC0    .done
    WAVE32_SUM4_F32      (24 + _t * 8 + 0)
    WAVE32_SUM4_F32      (24 + _t * 8 + 4)
    R4_V_MOV_B32_E32     12, R_VSRC(24 + _t * 8 + 0)
%assign _rm 1
%rep 7
    R4_V_CMP_EQ_U32_E32  R_IMM(_rm), 4
    R4_V_CNDMASK_B32_E32 12, R_VSRC(12), (24 + _t * 8 + _rm)
%assign _rm (_rm + 1)
%endrep
    R4_S_AND_SAVEEXEC_B32 25, 27
    R4_GLOBAL_STORE_B32  7, 12, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
%assign _t (_t + 1)
%endrep

.done:
    R4_S_ENDPGM
