; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_dspark_swiglu.asm
; DSpark Fused SwiGLU (D_FF = 9216, 288 Q8_1 blocks/token) -> Q8_1.
;
; 8-wave WG layout (block_x = 256, grid_x = B * 36 * 256, 0 B LDS, 24 VGPRs):
;   36 WGs per token x 8 waves = 288 Q8_1 blocks (9216 elements).
;   Reads gate from ffn_gu[tok, 0..9215] and up from ffn_gu[tok, 9216..18431],
;   computes silu(gate) * up, and quantizes inline to out_q8[tok, 0..287].
;
; Kernarg (24B):
;   +0x00: u64 out_q8    (Q8_1[B, 288], stride 11520 B)
;   +0x08: u64 ffn_gu    (F32[B, 18432], stride 73728 B; gate +0, up +36864)
;   +0x10: u32 B         (optional guard if non-zero)
;   +0x14: u32 reserved
; Launch: block_x = 256, grid_x = B * 36 * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_V_MAX_NUM_F32_DPP 4
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro DS_SWI_QUANT_Q8_1 5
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

RDNA4_KERNEL_DESC 256, 24, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0 .. B*36 - 1)
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=ffn_gu
    R4_S_LOAD_B32        8, 0, 16                   ; s8 = B

    ; tok = ((tgid >> 2) * 116509) >> 20; blk_grp = tgid - tok * 36
    R4_S_LSHR_B32        10, 2, R_IMM(2)
    R4_S_MOV_B32_LIT     12, 116509
    R4_S_MUL_I32         10, 10, 12
    R4_S_LSHR_B32        10, 10, R_IMM(20)          ; s10 = tok
    R4_S_MUL_I32         12, 10, R_IMM(36)
    R4_S_SUB_CO_U32      11, 2, 12                  ; s11 = blk_grp (0..35)

    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 13, 1                    ; s13 = wave_id (0..7)
    R4_S_LSHL_B32        11, 11, R_IMM(3)
    R4_S_ADD_CO_U32      11, 11, 13                 ; s11 = blk (0..287)

    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      8, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_CMP_LT_U32      10, 8
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; out_q8 += tok * 11520
    R4_S_MOV_B32_LIT     12, 11520
    R4_S_MUL_I32         12, 10, 12
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; gate = ffn_gu + tok * 73728 + blk * 128; up = gate + 36864
    R4_S_MOV_B32_LIT     12, 73728
    R4_S_MUL_I32         12, 10, 12
    R4_S_LSHL_B32        13, 11, R_IMM(7)
    R4_S_ADD_CO_U32      12, 12, 13
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     12, 36864
    R4_S_ADD_CO_U32      8, 6, 12
    R4_S_ADD_CO_CI_U32   9, 7, R_IMM(0)

    R4_V_AND_B32_E32     5, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 5
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0                 ; gate
    R4_GLOBAL_LOAD_B32   3, 1, 8, 0                 ; up
    R4_S_WAIT_LOADCNT    0

    ; val = (gate * sigmoid(gate)) * up
    R4_V_MUL_F32_LIT     4, 0xBFB8AA3B, 2
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_RCP_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4
    R4_V_MUL_F32_E32     2, R_VSRC(2), 3

    ; gid = blk * 32 + lane -> v5
    R4_S_LSHL_B32        12, 11, R_IMM(5)
    R4_V_ADD_NC_U32_E32  5, 12, 5
    DS_SWI_QUANT_Q8_1    2, 5, 4, 6, 14

    R4_S_ENDPGM
