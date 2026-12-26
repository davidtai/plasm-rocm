; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_rmsnorm_q8.asm
; RMSNorm (eps=1e-6f, optional weight) + optional F32 and Q8_1 outputs.
;
; Supports any D multiple of 32 up to 4096 (D=2304 -> 9 iterations of 256).
; Kernarg (48B):
;   +0x00 u64 out_q8    (Q8_1[B, D/32], stride (D/32)*40 B; 0 skips Q8_1)
;   +0x08 u64 out_f32   (F32[B, D], stride D*4 B; 0 skips F32)
;   +0x10 u64 x_f32     (F32[B, D], stride D*4 B)
;   +0x18 u64 w_f32     (F32[D]; 0 for unweighted RMSNorm_0)
;   +0x20 u32 B
;   +0x24 u32 D         (multiple of 32, default 2304)
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 512
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%define F32_EPS_1E6         0x358637BD

; VOP2 DPP: v_max_num_f32_dpp vdst, vsrc0, vsrc1, dpp_ctrl16
%macro R4_V_MAX_NUM_F32_DPP 4
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; Quantize 32 lane floats into 40-byte Q8_1 block at out_q8 + (gid >> 5) * 40
%macro IK_WAVE32_QUANT_Q8_1 5
    %assign _val  (%1)
    %assign _gid  (%2)
    %assign _sbas (%3)
    %assign _vt   (%4)
    %assign _st   (%5)

    R4_V_AND_B32_E32     (_vt+0), R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 (_vt+1), R_IMM(5), _gid
    R4_V_READFIRSTLANE_B32 (_st+2), (_vt+1)
    R4_S_MUL_I32         (_st+2), (_st+2), R_IMM(40)
    R4_S_ADD_CO_U32      (_st+0), (_sbas+0), (_st+2)
    R4_S_ADD_CO_CI_U32   (_st+1), (_sbas+1), R_IMM(0)

    R4_S_MOV_B32_LIT     (_st+2), 0x7FFFFFFF
    R4_V_AND_B32_E32     (_vt+1), (_st+2), _val
    R4_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x00B1
    R4_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x004E
    R4_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x0164
    R4_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x0168
    R4_V_XOR_B32_E32     (_vt+2), R_IMM(16), (_vt+0)
    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(2), (_vt+2)
    R4_DS_BPERMUTE_B32   (_vt+3), (_vt+2), (_vt+1)
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 (_vt+1), R_VSRC(_vt+1), (_vt+3)

    R4_V_MUL_F32_LIT     (_vt+4), 0x3C010204, (_vt+1)
    R4_V_RCP_F32_E32     (_vt+2), R_VSRC(_vt+1)
    R4_V_MUL_F32_LIT     (_vt+2), 0x42FE0000, (_vt+2)
    R4_V_CMP_LT_F32_E32  R_IMM(0), (_vt+1)
    R4_V_CNDMASK_B32_E32 (_vt+2), R_IMM(0), (_vt+2)

    R4_V_MUL_F32_E32     (_vt+3), R_VSRC(_val), (_vt+2)
    R4_V_RNDNE_F32_E32   (_vt+3), R_VSRC(_vt+3)
    R4_V_CMP_EQ_F32_E32  R_VSRC(_vt+3), (_vt+3)
    R4_V_CNDMASK_B32_E32 (_vt+3), R_IMM(0), (_vt+3)
    R4_S_MOV_B32_LIT     (_st+2), 0x42FE0000
    R4_S_MOV_B32_LIT     (_st+3), 0xC2FE0000
    R4_V_MIN_NUM_F32_E32 (_vt+3), (_st+2), (_vt+3)
    R4_V_MAX_NUM_F32_E32 (_vt+3), (_st+3), (_vt+3)
    R4_V_CVT_I32_F32_E32 (_vt+5), R_VSRC(_vt+3)

    R4_V_MOV_B32_E32     (_vt+6), R_VSRC(_vt+3)
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x00B1
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x004E
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x0164
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x0168
    R4_V_XOR_B32_E32     (_vt+2), R_IMM(16), (_vt+0)
    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(2), (_vt+2)
    R4_DS_BPERMUTE_B32   (_vt+7), (_vt+2), (_vt+6)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     (_vt+6), R_VSRC(_vt+6), (_vt+7)
    R4_V_MUL_F32_E32     (_vt+6), R_VSRC(_vt+4), (_vt+6)

    R4_S_MOV_B32_LIT     (_st+2), 0xFF
    R4_V_AND_B32_E32     (_vt+5), (_st+2), (_vt+5)
    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(4), (_vt+0)
    R4_V_ADD_NC_U32_E32  (_vt+3), R_IMM(4), (_vt+2)
    R4_V_ADD_NC_U32_E32  (_vt+7), R_IMM(8), (_vt+2)
    R4_V_ADD_NC_U32_E32  (_vt+1), R_IMM(12), (_vt+2)
    R4_DS_BPERMUTE_B32   (_vt+8), (_vt+2), (_vt+5)
    R4_DS_BPERMUTE_B32   (_vt+9), (_vt+3), (_vt+5)
    R4_DS_BPERMUTE_B32   (_vt+10), (_vt+7), (_vt+5)
    R4_DS_BPERMUTE_B32   (_vt+11), (_vt+1), (_vt+5)
    R4_S_WAIT_DSCNT      0

    R4_V_LSHLREV_B32_E32 (_vt+9), R_IMM(8), (_vt+9)
    R4_V_OR_B32_E32      (_vt+8), R_VSRC(_vt+8), (_vt+9)
    R4_V_LSHLREV_B32_E32 (_vt+10), R_IMM(16), (_vt+10)
    R4_V_OR_B32_E32      (_vt+8), R_VSRC(_vt+8), (_vt+10)
    R4_V_LSHLREV_B32_E32 (_vt+11), R_IMM(24), (_vt+11)
    R4_V_OR_B32_E32      (_vt+8), R_VSRC(_vt+8), (_vt+11)

    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(2), (_vt+0)
    R4_V_CMP_GT_U32_E32  R_IMM(8), (_vt+0)
    R4_S_AND_SAVEEXEC_B32 (_st+4), S_VCC_LO
    R4_GLOBAL_STORE_B32  (_vt+2), (_vt+8), (_st+0), 8

    R4_V_CMP_EQ_U32_E32  R_IMM(0), (_vt+0)
    R4_S_AND_SAVEEXEC_B32 (_st+5), S_VCC_LO
    R4_GLOBAL_STORE_B32  (_vt+2), (_vt+4), (_st+0), 0
    R4_GLOBAL_STORE_B32  (_vt+2), (_vt+6), (_st+0), 4
    R4_S_MOV_B32         S_EXEC_LO, (_st+4)
%endmacro

RDNA4_KERNEL_DESC 256, 48, 512, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=out_f32, s[8:9]=x_f32, s[10:11]=w_f32
    R4_S_LOAD_B64        12, 0, 32                  ; s12=B, s13=D
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:
    R4_S_OR_B32          16, 4, 5                   ; s16 != 0 iff out_q8 != 0
    R4_S_OR_B32          17, 6, 7                   ; s17 != 0 iff out_f32 != 0
    R4_S_OR_B32          18, 10, 11                 ; s18 != 0 iff w_f32 != 0

    ; Row offsets: q8_row = tok * (D >> 5) * 40, f32_row = tok * D * 4
    R4_S_LSHR_B32        26, 13, R_IMM(5)
    R4_S_MUL_I32         26, 26, R_IMM(40)
    R4_S_MUL_I32         26, 2, 26
    R4_S_ADD_CO_U32      4, 4, 26
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        26, 13, R_IMM(2)
    R4_S_MUL_I32         26, 2, 26
    R4_S_ADD_CO_U32      6, 6, 26
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave_id (0..7)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)

    ; Pass 1: sum of squares over gid = base + tid < D
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = ss
    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = base
    R4_S_MOV_B32_LIT     15, 256
.ss_loop:
    R4_V_ADD_NC_U32_E32  7, 14, 0                   ; v7 = gid
    R4_V_CMP_GT_U32_E32  13, 7                      ; D > gid
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ss_skip
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 7             ; v1 = gid * 4
    R4_GLOBAL_LOAD_B32   5, 1, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(5), 5
.ss_skip:
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_ADD_CO_U32      14, 14, 15
    R4_S_CMP_LT_U32      14, 13
    R4_S_CBRANCH_SCC1    .ss_loop

    ; Reduce across 8 waves via LDS[0..28]
    R4_WAVE32_SUM_F32    4, 5
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 2
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_DS_STORE_B32      5, 4, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_BARRIER

    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       4, 6, 0
    R4_DS_LOAD_B32       5, 6, 4
    R4_DS_LOAD_B32       7, 6, 8
    R4_DS_LOAD_B32       8, 6, 12
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     7, R_VSRC(7), 8
    R4_V_ADD_F32_E32     4, R_VSRC(4), 7
    R4_DS_LOAD_B32       5, 6, 16
    R4_DS_LOAD_B32       7, 6, 20
    R4_DS_LOAD_B32       8, 6, 24
    R4_DS_LOAD_B32       9, 6, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     5, R_VSRC(5), 8
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5            ; v4 = total ss

    ; rstd = rsq(ss / float(D) + 1e-6f) -> v6
    R4_V_CVT_F32_U32_E32 5, 13
    R4_V_RCP_F32_E32     5, R_VSRC(5)
    R4_V_MUL_F32_E32     6, R_VSRC(4), 5
    R4_V_ADD_F32_LIT     6, F32_EPS_1E6, 6
    R4_V_RSQ_F32_E32     6, R_VSRC(6)

    ; Pass 2: normalize, optional weight, optional F32 and Q8_1 stores
    R4_S_MOV_B32         14, R_IMM(0)               ; base = 0
.norm_loop:
    R4_V_ADD_NC_U32_E32  7, 14, 0                   ; v7 = gid
    R4_V_CMP_GT_U32_E32  13, 7                      ; D > gid
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .norm_next

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 7             ; v1 = gid * 4
    R4_GLOBAL_LOAD_B32   8, 1, 8, 0                 ; x[gid]
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_w
    R4_GLOBAL_LOAD_B32   9, 1, 10, 0                ; w[gid]
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     8, R_VSRC(8), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 9
    R4_S_BRANCH          .after_norm
.no_w:
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     8, R_VSRC(8), 6

.after_norm:
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_f32
    R4_GLOBAL_STORE_B32  1, 8, 6, 0
.skip_f32:
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .norm_next
    IK_WAVE32_QUANT_Q8_1 8, 7, 4, 10, 20

.norm_next:
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_ADD_CO_U32      14, 14, 15
    R4_S_CMP_LT_U32      14, 13
    R4_S_CBRANCH_SCC1    .norm_loop

    R4_S_ENDPGM
