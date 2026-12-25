; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_dsv41_had128_suh_batch.asm - Zero-LDS Batched H128(x * suh) -> fp16
;
; Pre-rotates an entire batch x_f32[G, B, K] with suh_fp16[G, K] + normalized
; 128-point Walsh-Hadamard transform -> x_h_fp16[G, B, K] (RTZ fp16) in one
; dispatch with zero LDS. Supports G=1 (standard) and G=8 (grouped wo_a).
;
; Kernarg (48B):
;   +0x00: u64 out_fp16         (fp16[G, B, K], contiguous stride K*2)
;   +0x08: u64 x_f32            (f32[G, B, K])
;   +0x10: u64 suh_fp16         (fp16[G, K])
;   +0x18: u32 B                (batch tokens >= 1)
;   +0x1C: u32 K                (input dim, multiple of 128)
;   +0x20: u32 G                (0 or 1 -> 1; 8 for grouped wo_a)
;   +0x24: u32 x_row_stride     (bytes between tokens in x_f32; 0 -> K*4)
;   +0x28: u32 x_group_stride   (bytes between groups in x_f32; 0 -> B*x_row_stride)
;   +0x2C: u32 reserved
;
; Launch: block_x = 128 (4 Wave32s), grid_x = ((G*B*(K/128) + 3)/4) * 128,
;         lds_bytes = 0, VGPRs = 48
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "stq_tables.inc"
%include "dsv41_pf_isa.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=x, s[8:9]=suh, s10=B, s11=K
    R4_S_LOAD_B128       12, 0, 32                  ; s12=G, s13=x_row_stride, s14=x_grp_stride, s15=rsv
    R4_S_WAIT_KMCNT      0

    ; Default G=1, x_row_stride=K*4, x_group_stride=B*x_row_stride
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_G
    R4_S_MOV_B32         12, R_IMM(1)
.have_G:
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_xrs
    R4_S_LSHL_B32        13, 11, R_IMM(2)
.have_xrs:
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_xgs
    R4_S_MUL_I32         14, 10, 13
.have_xgs:

    ; Wave & lane IDs: 4 Wave32s per WG, each processes one 128-elem block
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..3)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave

    R4_S_LSHL_B32        17, 2, R_IMM(2)            ; wg_id * 4
    R4_S_ADD_CO_U32      17, 17, 16                 ; s17 = blk_id

    ; total_blocks = G * B * kb_per_tok
    R4_S_LSHR_B32        18, 11, R_IMM(7)           ; s18 = kb_per_tok = K / 128
    R4_S_MUL_I32         19, 10, 18                 ; s19 = blk_per_grp = B * kb_per_tok
    R4_S_MUL_I32         20, 12, 19                 ; s20 = total_blocks
    R4_S_CMP_LT_U32      17, 20
    R4_S_CBRANCH_SCC0    .exit

    ; Decode g = blk_id / blk_per_grp, rem = blk_id % blk_per_grp
    R4_S_MOV_B32         21, R_IMM(0)               ; s21 = g
    R4_S_MOV_B32         22, 17                     ; s22 = rem
.div_g:
    R4_S_CMP_LT_U32      22, 19
    R4_S_CBRANCH_SCC1    .div_g_done
    R4_S_SUB_CO_U32      22, 22, 19
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_BRANCH          .div_g
.div_g_done:

    ; Decode b = rem / kb_per_tok, kb = rem % kb_per_tok
    R4_S_MOV_B32         23, R_IMM(0)               ; s23 = b
    R4_S_MOV_B32         24, 22                     ; s24 = kb
.div_b:
    R4_S_CMP_LT_U32      24, 18
    R4_S_CBRANCH_SCC1    .div_b_done
    R4_S_SUB_CO_U32      24, 24, 18
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_BRANCH          .div_b
.div_b_done:

    ; Compute x_f32 block ptr: x + g*x_grp_stride + b*x_row_stride + kb*512
    R4_S_MUL_I32         25, 21, 14
    R4_S_MUL_HI_U32      26, 21, 14
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  26
    R4_S_MUL_I32         25, 23, 13
    R4_S_MUL_HI_U32      26, 23, 13
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  26
    R4_S_LSHL_B32        25, 24, R_IMM(9)           ; kb * 512
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    ; Compute suh_fp16 block ptr: suh + g*K*2 + kb*256
    R4_S_LSHL_B32        27, 11, R_IMM(1)           ; K * 2
    R4_S_MUL_I32         25, 21, 27
    R4_S_MUL_HI_U32      26, 21, 27
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  26
    R4_S_LSHL_B32        25, 24, R_IMM(8)           ; kb * 256
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; Compute out_fp16 block ptr: out + blk_id * 256
    R4_S_MOV_B32_LIT     27, 256
    R4_S_MUL_I32         25, 17, 27
    R4_S_MUL_HI_U32      26, 17, 27
    R4_S_ADD_CO_U32      4,  4,  25
    R4_S_ADD_CO_CI_U32   5,  5,  26

    ; Lane byte offsets & FWHT x16 permute addr
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 1            ; lane * 16 (f32)
    R4_V_LSHLREV_B32_E32 6,  R_IMM(3), 1            ; lane * 8  (fp16)
    R4_V_XOR_B32_E32     42, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 42, R_IMM(2), 42           ; (lane ^ 16) * 4

    ; Load 4 floats x and 4 fp16 suh
    R4_GLOBAL_LOAD_B128  24, 40, 6, 0
    R4_GLOBAL_LOAD_B64   28, 6,  8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 28, R_VSRC(28)
    R4_V_CVT_F32_F16_E32 30, R_VSRC(30)
    R4_V_CVT_F32_F16_E32 29, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 31, R_VSRC(31)

    R4_V_MUL_F32_E32     24, R_VSRC(28), 24
    R4_V_MUL_F32_E32     25, R_VSRC(30), 25
    R4_V_MUL_F32_E32     26, R_VSRC(29), 26
    R4_V_MUL_F32_E32     27, R_VSRC(31), 27

    STQ_FWHT128_V24_27

    R4_S_MOV_B32_LIT     28, STQ_HAD_SCALE_F32
    R4_V_MUL_F32_E32     24, 28, 24
    R4_V_MUL_F32_E32     25, 28, 25
    R4_V_MUL_F32_E32     26, 28, 26
    R4_V_MUL_F32_E32     27, 28, 27

    R4_V_MOV_B32_LIT     31, STQ_PERM_LO
    PF_PACK_RNE_F16      28, 24, 25, 30, 31
    PF_PACK_RNE_F16      29, 26, 27, 30, 31
    R4_GLOBAL_STORE_B64  6, 28, 4, 0

.exit:
    R4_S_ENDPGM
