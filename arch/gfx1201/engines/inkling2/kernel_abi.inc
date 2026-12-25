; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernel_abi.inc
; Frozen kernel slot table and kernarg ABI contract for Inkling-2-Mini.
; ============================================================================

; Kernel slots in g_code_vram (16 KiB per slot; k_logit_sample gets 32 KiB)
%define KSLOT_RMSNORM_Q8        0x00000
%define KSLOT_ATTN_RES_MIX      0x04000
%define KSLOT_LOOP_CTRL_DOWN    0x08000
%define KSLOT_LOOP_CTRL_APPLY   0x0C000
%define KSLOT_SCONV4            0x10000
%define KSLOT_QKVR_PREP         0x14000
%define KSLOT_GEMV_Q8_FAST      0x18000
%define KSLOT_GEMV_SMALL        0x1C000
%define KSLOT_ATTN_DEC_S1       0x20000
%define KSLOT_ATTN_DEC_S2       0x24000
%define KSLOT_ROUTER_IK         0x28000
%define KSLOT_MOE_GU_NVFP4_B8   0x2C000
%define KSLOT_MOE_DN_NVFP4_B8   0x30000
%define KSLOT_MOE_GU_Q5K_B8     0x34000
%define KSLOT_MOE_DN_Q8_B8      0x38000
%define KSLOT_MOE_REDUCE        0x3C000
%define KSLOT_LMHEAD_Q8_FULL    0x40000
%define KSLOT_ARGMAX_PARTIALS   0x44000
%define KSLOT_HEAD_SCREEN_2BIT  0x48000
%define KSLOT_HEAD_VERIFY_Q8    0x4C000
%define KSLOT_Q8_WMMA_PF_V2     0x50000
%define KSLOT_ATTN_WMMA_PF      0x54000
%define KSLOT_LOGIT_SAMPLE      0x58000         ; 32 KiB slot (0x58000..0x5FFFF)
%define KSLOT_COPY_F32          0x60000
%define KSLOT_HEAD_PICK_TOPH    0x64000
%define KSLOT_SCONV4_COMMIT     0x68000
%define KSLOT_ADD_F32           0x6C000
%define KSLOT_DSPARK_CTX_MIX    0x70000
%define KSLOT_DSPARK_ROPE_KV    0x74000
%define KSLOT_DSPARK_ATTN       0x78000
%define KSLOT_DSPARK_SWIGLU     0x7C000
%define KSLOT_DSPARK_RNN_STEP   0x80000
%define KSLOT_DSPARK_MARKOV_LOG 0x84000
%define KSLOT_DF2_CONCAT_Q8     0x88000
%define KSLOT_DF2_DYN_CONV_Q8   0x8C000
%define KSLOT_DF2_QK_ROPE_KV    0x90000
%define KSLOT_DF2_NONCAUSAL_GQA 0x94000
%define KSLOT_DF2_SWIGLU_Q8     0x98000
%define KSLOT_DF2_TOPK16_S1     0x9C000
%define KSLOT_DF2_TOPK16_S2     0xA0000
%define KSLOT_ROUTER_DEDUP_IK   0xA4000
%define KSLOT_MOE_GROUP_TOKENS  0xA8000
%define KSLOT_MOE_GU_NVFP4_PF   0xAC000
%define KSLOT_MOE_DN_NVFP4_PF   0xB0000
%define KSLOT_MOE_GU_Q5K_PF     0xB4000
%define KSLOT_MOE_DN_Q8_PF      0xB8000
%define KSLOT_EMBED_TOKS        0xBC000
%define KSLOT_Q8_WMMA_B16_I8    0xC4000
%define KSLOT_HEAD_SCREEN_2BIT_I8 0xC8000
%define KSLOT_QKVR_PREP_KV8     0xCC000
%define KSLOT_ATTN_DEC_S1_KV8   0xD0000         ; 32 KiB slot (0xD0000..0xD7FFF)
%define KSLOT_ATTN_WMMA_PF_KV8  0xD8000         ; 32 KiB slot (0xD8000..0xDFFFF)
%define KSLOT_ATTN_WMMA_PF_I8_KV8 0xE0000       ; 32 KiB slot (0xE0000..0xE7FFF)
%define KSLOT_ATTN_WMMA_PF_I8   0xE8000         ; 32 KiB slot (0xE8000..0xEFFFF)
%define KSLOT_CODE_SIZE         0xF0000         ; 960 KiB executable VRAM

; Per-kernel kernarg layouts are documented in each kernel's header under kernels/.
