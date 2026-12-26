; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_dsv41_csa_attn_wmma.asm - RDNA4 (gfx1201) Native BF16 WMMA FlashMLA Kernel
; for DeepSeek-V4.1-Flash Sparse CSA Attention (64 Q heads / 1 KV head, D=512)
;
; V3 Shape-Optimized 32-Head/WG Software-Pipelined BF16 WMMA Design:
;   - 1 WG (256 threads = 8 Wave32s) = 1 token x 32 query heads (hg = 0..1:
;     sub-group A = heads h0..h0+15, sub-group B = heads h0+16..h0+31).
;   - 2x KV DRAM/L2 reuse, 2x fewer topk_idx loads, 2x fewer K & V^T LDS loads
;     (each K and V^T fragment drives TWO WMMAs: A & B!), 2x fewer barriers!
;   - Software-pipelined KV prefetch: next tile's topk_idx + 4x coalesced 512B
;     global_load_b128 into v[126:141] runs 100% overlapped with Softmax A&B +
;     Barrier 3 + VOPD O-rescale + all 8 PV WMMAs (0 extra VGPRs, 0 extra LDS!).
;   - D = 512 split across the 8 waves: wave w (0..7) owns dims [w*64..w*64+63].
;   - Q_bf16[32, 64] (32 VGPRs) and O_f32[32, 64] (64 VGPRs) stay 100% resident
;     in VGPRs (152 VGPRs, 33.5 KiB LDS -> 3 WGs/WGP = 24 waves/WGP!).
;   - Pipelined epilogue: exact per-head sink merge, inverse tail-64 RoPE ONLY
;     on Wave 7 (dims 448..511), batched 4-deep ds_load_b64 + global_store_b64
;     for flat [n_tok,64,512] or grouped [8,n_tok,8,512].
;
; Exact 128-byte Kernarg ABI Match to k_dsv41_pf_glue.asm mode=6:
;   +0x00: u64 out         (f32[n_tok,64,512] or f32[8,n_tok,8,512])
;   +0x08: u64 Q           (f32[n_tok,64,512])
;   +0x10: u64 win_ring    (bf16[ring_cap,512])
;   +0x18: u64 comp_kv     (bf16[n_comp,512])
;   +0x20: u64 topk_idx    (i32[n_tok,topk_k]; <0 or >=n_comp skipped)
;   +0x28: u64 sinks       (f32[64])
;   +0x30: u64 freqs       (f32[32]; inverse tail-64 RoPE on dims 448..511)
;   +0x50: u32 n_tok
;   +0x54: u32 pos0
;   +0x58: u32 (ring_cap << 16) | window
;   +0x5C: u32 mode        (ignored)
;   +0x60: u32 (ratio << 16) | topk_k
;   +0x64: u32 (floor_pos << 1) | out_grouped
;   +0x68: f32 scale       (DSV41_ATTN_SCALE_F32 = 1/sqrt(512))
;   +0x70: u32 n_comp
;
; Launch: block_x = 256, grid_x = (n_tok * 2) * 256, lds_bytes = 34304
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "dsv41_pf_isa.inc"

; --- Local GFX12 ISA macros (verified via llvm-mc --mcpu=gfx1201) ---
%macro CSA_V_WMMA_F32_16X16X16_BF16 4       ; vdst(8), src0(4), src1(4), src2(8 or R_IMM(0))
    dd (0xCC414000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro CSA_DS_LOAD_U16 3                    ; vdst, vaddr, offset16
    dd (0xD8F00000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro CSA_DS_LOAD_U16_D16_HI 3             ; vdst, vaddr, offset16
    dd (0xDA9C0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro CSA_V_DUAL_MUL_F32 6                 ; vdstX, srcX0(9b), vsrcX1, vdstY, srcY0(9b), vsrcY1
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

; 64-bit pointer add: s[dst:dst+1] = s[base:base+1] + (u64(s_idx) << sh) (clobbers s50, s51)
%macro CSA_ADD_PTR_SHL 5                    ; sdst, sbase, sidx, sh, (32-sh)
    R4_S_LSHL_B32        50, %3, R_IMM(%4)
    R4_S_LSHR_B32        51, %3, R_IMM(%5)
    R4_S_ADD_CO_U32      %1, %2, 50
    R4_S_ADD_CO_CI_U32   (%1 + 1), (%2 + 1), 51
%endmacro

; Pack two finite F32 VGPRs (v_lo, v_hi) -> RNE BF16x2 in v_dst.
; Uses s59 = 0x7FFF, v116 = 0x07060302. Clobbers v_lo, v_hi, v_t0, v_t1.
%macro CSA_PACK_RNE_BF16 5                  ; v_dst, v_lo, v_hi, v_t0, v_t1
    R4_V_BFE_U32         %4, R_VSRC(%2), R_IMM(16), R_IMM(1)
    R4_V_BFE_U32         %5, R_VSRC(%3), R_IMM(16), R_IMM(1)
    R4_V_ADD_NC_U32_E32  %2, 59, %2
    R4_V_ADD_NC_U32_E32  %3, 59, %3
    R4_V_ADD_NC_U32_E32  %2, R_VSRC(%4), %2
    R4_V_ADD_NC_U32_E32  %3, R_VSRC(%5), %3
    R4_V_PERM_B32        %1, R_VSRC(%3), R_VSRC(%2), R_VSRC(116)
%endmacro

; Pair-pipelined V^T LDS load (32B-chunk XOR-swizzled) + 4x BF16 WMMA (both A & B!).
%macro CSA_WMMA_PV_PAIR_AB 2                ; db0, db1
    CSA_DS_LOAD_U16        142, 110, (0 * 128 + ((%1) ^ 0) * 32)
    CSA_DS_LOAD_U16        143, 110, (2 * 128 + ((%1) ^ 2) * 32)
    CSA_DS_LOAD_U16        144, 110, (4 * 128 + ((%1) ^ 0) * 32)
    CSA_DS_LOAD_U16        145, 110, (6 * 128 + ((%1) ^ 2) * 32)
    CSA_DS_LOAD_U16        146, 110, (0 * 128 + ((%2) ^ 0) * 32)
    CSA_DS_LOAD_U16        147, 110, (2 * 128 + ((%2) ^ 2) * 32)
    CSA_DS_LOAD_U16        148, 110, (4 * 128 + ((%2) ^ 0) * 32)
    CSA_DS_LOAD_U16        149, 110, (6 * 128 + ((%2) ^ 2) * 32)
    R4_S_WAIT_DSCNT        4
    CSA_DS_LOAD_U16_D16_HI 142, 110, (1 * 128 + ((%1) ^ 1) * 32)
    CSA_DS_LOAD_U16_D16_HI 143, 110, (3 * 128 + ((%1) ^ 3) * 32)
    CSA_DS_LOAD_U16_D16_HI 144, 110, (5 * 128 + ((%1) ^ 1) * 32)
    CSA_DS_LOAD_U16_D16_HI 145, 110, (7 * 128 + ((%1) ^ 3) * 32)
    R4_S_WAIT_DSCNT        4
    CSA_DS_LOAD_U16_D16_HI 146, 110, (1 * 128 + ((%2) ^ 1) * 32)
    CSA_DS_LOAD_U16_D16_HI 147, 110, (3 * 128 + ((%2) ^ 3) * 32)
    CSA_DS_LOAD_U16_D16_HI 148, 110, (5 * 128 + ((%2) ^ 1) * 32)
    CSA_DS_LOAD_U16_D16_HI 149, 110, (7 * 128 + ((%2) ^ 3) * 32)
    R4_S_WAIT_DSCNT        4
    CSA_V_WMMA_F32_16X16X16_BF16 (8  + (%1) * 8), R_VSRC(142), R_VSRC(118), R_VSRC(8  + (%1) * 8)
    CSA_V_WMMA_F32_16X16X16_BF16 (40 + (%1) * 8), R_VSRC(142), R_VSRC(122), R_VSRC(40 + (%1) * 8)
    R4_S_WAIT_DSCNT        0
    CSA_V_WMMA_F32_16X16X16_BF16 (8  + (%2) * 8), R_VSRC(146), R_VSRC(118), R_VSRC(8  + (%2) * 8)
    CSA_V_WMMA_F32_16X16X16_BF16 (40 + (%2) * 8), R_VSRC(146), R_VSRC(122), R_VSRC(40 + (%2) * 8)
%endmacro

; Parallel 8-wave S reduction + online softmax + P_bf16 & corr LDS store for one 16-head group.
%macro CSA_SOFTMAX_GRP 5
    R4_DS_LOAD_B32       142, 112, ((%1) + 0)
    R4_DS_LOAD_B32       143, 112, ((%1) + 1024)
    R4_DS_LOAD_B32       144, 112, ((%1) + 2048)
    R4_DS_LOAD_B32       145, 112, ((%1) + 3072)
    R4_DS_LOAD_B32       146, 112, ((%1) + 4096)
    R4_DS_LOAD_B32       147, 112, ((%1) + 5120)
    R4_DS_LOAD_B32       148, 112, ((%1) + 6144)
    R4_DS_LOAD_B32       149, 112, ((%1) + 7168)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     142, R_VSRC(142), 143
    R4_V_ADD_F32_E32     144, R_VSRC(144), 145
    R4_V_ADD_F32_E32     146, R_VSRC(146), 147
    R4_V_ADD_F32_E32     148, R_VSRC(148), 149
    R4_V_ADD_F32_E32     142, R_VSRC(142), 144
    R4_V_ADD_F32_E32     146, R_VSRC(146), 148
    R4_V_ADD_F32_E32     142, R_VSRC(142), 146

    R4_V_MUL_F32_E32     142, 27, 142
    R4_V_AND_B32_E32     150, 42, 3
    R4_V_CMP_NE_U32_E32  R_IMM(0), 150
    R4_V_CNDMASK_B32_E32 142, R_VSRC(117), 142

    R4_V_MOV_B32_E32     143, R_VSRC(142)
    R4_COLL_V_MAX_NUM_F32_DPP 143, 143, 143, 0x00B1
    R4_COLL_V_MAX_NUM_F32_DPP 143, 143, 143, 0x004E
    R4_COLL_V_MAX_NUM_F32_DPP 143, 143, 143, 0x0164
    R4_COLL_V_MAX_NUM_F32_DPP 143, 143, 143, 0x0168

    R4_V_MAX_NUM_F32_E32 144, R_VSRC(%4), 143
    R4_V_SUB_F32_E32     145, R_VSRC(%4), 144
    R4_V_MUL_F32_E32     145, 56, 145
    R4_V_EXP_F32_E32     145, R_VSRC(145)
    R4_V_CMP_LT_F32_E32  R_IMM(0), %5
    R4_V_CNDMASK_B32_E32 145, R_IMM(0), 145

    R4_V_SUB_F32_E32     146, R_VSRC(142), 144
    R4_V_MUL_F32_E32     146, 56, 146
    R4_V_EXP_F32_E32     146, R_VSRC(146)
    R4_V_CMP_NE_U32_E32  R_IMM(0), 150
    R4_V_CNDMASK_B32_E32 146, R_IMM(0), 146

    R4_V_MOV_B32_E32     147, R_VSRC(146)
    R4_V_ADD_F32_DPP     147, 147, 147, 0x00B1
    R4_V_ADD_F32_DPP     147, 147, 147, 0x004E
    R4_V_ADD_F32_DPP     147, 147, 147, 0x0164
    R4_V_ADD_F32_DPP     147, 147, 147, 0x0168

    R4_V_MUL_F32_E32     %5, R_VSRC(%5), 145
    R4_V_ADD_F32_E32     %5, R_VSRC(%5), 147
    R4_V_MOV_B32_E32     %4, R_VSRC(144)

    R4_V_BFE_U32         148, R_VSRC(146), R_IMM(16), R_IMM(1)
    R4_V_ADD_NC_U32_E32  146, 59, 146
    R4_V_ADD_NC_U32_E32  146, R_VSRC(148), 146
    R4_V_MOV_B32_DPP     147, 146, 0x00B1
    R4_V_PERM_B32        146, R_VSRC(147), R_VSRC(146), R_VSRC(116)

    R4_V_AND_B32_E32     148, R_IMM(1), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 148
    R4_S_AND_SAVEEXEC_B32 52, S_VCC_LO
    R4_DS_STORE_B32      113, 146, (%2)
    R4_S_MOV_B32         S_EXEC_LO, 52

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 52, S_VCC_LO
    R4_S_LSHL_B32        53, 28, R_IMM(3)
    R4_V_LSHLREV_B32_E32 148, R_IMM(2), 2
    R4_V_ADD_NC_U32_E32  148, 53, 148
    R4_DS_STORE_B32      148, 145, (%3)
    R4_S_MOV_B32         S_EXEC_LO, 52
%endmacro

; Single-key fallback resolver (used for window / boundary tiles)
%macro CSA_RESOLVE_KEY 4                    ; s_val, s_ptr, k_off_reg, lbl_prefix
    R4_S_MOV_B32         %1, R_IMM(0)
    R4_S_ADD_CO_U32      52, 41, %3
    R4_S_CMP_LT_U32      52, 37
    R4_S_CBRANCH_SCC0    %%rk_done_%4

    R4_S_CMP_LT_U32      52, 35
    R4_S_CBRANCH_SCC0    %%rk_comp_%4

    R4_S_ADD_CO_U32      52, 34, 52
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%rk_pow2_%4
%%rk_mod_%4:
    R4_S_CMP_LT_U32      52, 21
    R4_S_CBRANCH_SCC1    %%rk_wptr_%4
    R4_S_SUB_CO_U32      52, 52, 21
    R4_S_BRANCH          %%rk_mod_%4
%%rk_pow2_%4:
    R4_S_AND_B32         52, 52, 40
%%rk_wptr_%4:
    CSA_ADD_PTR_SHL      %2, 8, 52, 10, 22
    R4_S_MOV_B32         %1, R_IMM(1)
    R4_S_BRANCH          %%rk_done_%4

%%rk_comp_%4:
    R4_S_SUB_CO_U32      52, 52, 35
    R4_S_LSHL_B32        52, 52, R_IMM(2)
    R4_S_ADD_CO_U32      50, 38, 52
    R4_S_ADD_CO_CI_U32   51, 39, R_IMM(0)
    R4_S_LOAD_B32        52, 50, 0
    R4_S_WAIT_KMCNT      0
    PF_S_CMP_LT_I32      52, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%rk_done_%4
    R4_S_CMP_GE_U32      52, 22
    R4_S_CBRANCH_SCC1    %%rk_done_%4
    CSA_ADD_PTR_SHL      %2, 10, 52, 10, 22
    R4_S_MOV_B32         %1, R_IMM(1)
%%rk_done_%4:
%endmacro

; Prefetch KV tile at t_base (s41): resolves k0=2*w, k1=2*w+1 -> s43/s44, s[46:49]
; and issues 4x coalesced global_load_b128 into v[126:133] & v[134:141] (non-blocking!).
%macro CSA_PREFETCH_KV 1                    ; tag
    R4_S_LSHL_B32        54, 28, R_IMM(1)
    R4_S_ADD_CO_U32      52, 41, 54
    R4_S_CMP_GE_U32      52, 35
    R4_S_CBRANCH_SCC0    %%rk_slow_%1
    R4_S_ADD_CO_U32      53, 52, R_IMM(1)
    R4_S_CMP_LT_U32      53, 37
    R4_S_CBRANCH_SCC0    %%rk_slow_%1

    ; Fast path: dual topk_idx load with 1 wait!
    R4_S_SUB_CO_U32      52, 52, 35
    R4_S_LSHL_B32        52, 52, R_IMM(2)
    R4_S_ADD_CO_U32      50, 38, 52
    R4_S_ADD_CO_CI_U32   51, 39, R_IMM(0)
    R4_S_LOAD_B32        52, 50, 0
    R4_S_LOAD_B32        53, 50, 4
    R4_S_MOV_B32         43, R_IMM(0)
    R4_S_MOV_B32         44, R_IMM(0)
    R4_S_WAIT_KMCNT      0

    PF_S_CMP_LT_I32      52, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%rk_fc1_%1
    R4_S_CMP_GE_U32      52, 22
    R4_S_CBRANCH_SCC1    %%rk_fc1_%1
    CSA_ADD_PTR_SHL      46, 10, 52, 10, 22
    R4_S_MOV_B32         43, R_IMM(1)
%%rk_fc1_%1:
    PF_S_CMP_LT_I32      53, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%kv_iss_%1
    R4_S_CMP_GE_U32      53, 22
    R4_S_CBRANCH_SCC1    %%kv_iss_%1
    CSA_ADD_PTR_SHL      48, 10, 53, 10, 22
    R4_S_MOV_B32         44, R_IMM(1)
    R4_S_BRANCH          %%kv_iss_%1

%%rk_slow_%1:
    CSA_RESOLVE_KEY      43, 46, 54, k0_%1
    R4_S_ADD_CO_U32      54, 54, R_IMM(1)
    CSA_RESOLVE_KEY      44, 48, 54, k1_%1

%%kv_iss_%1:
    R4_S_CMP_EQ_U32      43, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%k0_z_%1
    R4_GLOBAL_LOAD_B128  126, 115, 46, 0
    R4_GLOBAL_LOAD_B128  130, 115, 46, 512
    R4_S_BRANCH          %%k1_i_%1
%%k0_z_%1:
%assign _z 126
%rep 8
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep

%%k1_i_%1:
    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%k1_z_%1
    R4_GLOBAL_LOAD_B128  134, 115, 48, 0
    R4_GLOBAL_LOAD_B128  138, 115, 48, 512
    R4_S_BRANCH          %%pf_done_%1
%%k1_z_%1:
%assign _z 134
%rep 8
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep
%%pf_done_%1:
%endmacro

RDNA4_KERNEL_DESC 256, 128, 34304, 152, 0, 0x80
times (256 - 64) db 0

    ; =========================================================================
    ; 1. Prologue & Kernarg Unpack
    ; =========================================================================
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_LOAD_B64        16, 0, 48
    R4_S_LOAD_B64        62, 0, 56                  ; s[62:63] = partial_md (split-K)
    R4_S_LOAD_B128       40, 0, 80
    R4_S_LOAD_B128       44, 0, 96
    R4_S_LOAD_B32        22, 0, 112
    R4_S_LOAD_B32        60, 0, 116                 ; s60 = split_k_shift (0=full-K, 1..3=split 2..8)

    R4_V_LSHRREV_B32_E32 150, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 28, 150
    R4_V_AND_B32_E32     0, R_IMM(31), 0
    R4_V_AND_B32_E32     1, R_IMM(15), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4),  0
    R4_V_MOV_B32_E32     150, R_IMM(1)
    R4_V_LSHLREV_B32_E32 3, R_VSRC(1), 150

    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         19, 40
    R4_S_MOV_B32         18, 41
    R4_S_MOV_B32_LIT     50, 0xFFFF
    R4_S_AND_B32         20, 42, 50
    R4_S_LSHR_B32        21, 42, R_IMM(16)
    R4_S_AND_B32         23, 44, 50
    R4_S_LSHR_B32        24, 44, R_IMM(16)
    R4_S_LSHR_B32        25, 45, R_IMM(1)
    R4_S_AND_B32         26, 45, R_IMM(1)
    R4_S_MOV_B32         27, 46

    R4_S_MOV_B32         61, R_IMM(0)               ; s61 = sk_id = 0
    R4_S_MOV_B32         51, 2                      ; base_tg = tgid
    R4_S_CMP_EQ_U32      60, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tg_nosk
    R4_S_MOV_B32         50, R_IMM(1)
    R4_S_LSHL_B32        50, 50, 60                 ; split_k = 1 << split_k_shift
    R4_S_SUB_CO_U32      50, 50, R_IMM(1)           ; split_k - 1
    R4_S_AND_B32         61, 2, 50                  ; sk_id = tgid & (split_k - 1)
    R4_S_LSHR_B32        51, 2, 60                  ; base_tg = tgid >> split_k_shift
.tg_nosk:
    R4_S_LSHR_B32        29, 51, R_IMM(1)
    R4_S_CMP_LT_U32      29, 19
    R4_S_CBRANCH_SCC0    .exit
    R4_S_AND_B32         30, 51, R_IMM(1)
    R4_S_ADD_CO_U32      31, 18, 29

    R4_S_MOV_B32_LIT     56, PF_LOG2_E
    R4_S_MOV_B32_LIT     57, PF_NEG_INF
    R4_S_MOV_B32_LIT     58, 0x07060302
    R4_S_MOV_B32_LIT     59, 0x7FFF
    R4_V_MOV_B32_E32     116, 58
    R4_V_MOV_B32_E32     117, 57

    ; =========================================================================
    ; 2. Load Q_A[16, 64] -> v[72:87] and Q_B[16, 64] -> v[88:103] (RNE BF16!)
    ; =========================================================================
    R4_S_LSHL_B32        52, 29, R_IMM(6)
    R4_S_LSHL_B32        53, 30, R_IMM(5)
    R4_S_OR_B32          52, 52, 53
    CSA_ADD_PTR_SHL      32, 6, 52, 11, 21
    R4_S_LSHL_B32        52, 28, R_IMM(8)
    R4_S_ADD_CO_U32      32, 32, 52
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)

    R4_V_LSHLREV_B32_E32 150, R_IMM(11), 1
    R4_V_LSHLREV_B32_E32 151, R_IMM(5),  2
    R4_V_ADD_NC_U32_E32  150, R_VSRC(150), 151

%assign _db 0
%rep 4
    R4_GLOBAL_LOAD_B128  126, 150, 32, (_db * 64 + 0)
    R4_GLOBAL_LOAD_B128  130, 150, 32, (_db * 64 + 16)
    R4_GLOBAL_LOAD_B128  134, 150, 32, (32768 + _db * 64 + 0)
    R4_GLOBAL_LOAD_B128  138, 150, 32, (32768 + _db * 64 + 16)
    R4_S_WAIT_LOADCNT    2
    CSA_PACK_RNE_BF16    (72 + _db * 4 + 0), 126, 127, 142, 143
    CSA_PACK_RNE_BF16    (72 + _db * 4 + 1), 128, 129, 142, 143
    CSA_PACK_RNE_BF16    (72 + _db * 4 + 2), 130, 131, 142, 143
    CSA_PACK_RNE_BF16    (72 + _db * 4 + 3), 132, 133, 142, 143
    R4_S_WAIT_LOADCNT    0
    CSA_PACK_RNE_BF16    (88 + _db * 4 + 0), 134, 135, 142, 143
    CSA_PACK_RNE_BF16    (88 + _db * 4 + 1), 136, 137, 142, 143
    CSA_PACK_RNE_BF16    (88 + _db * 4 + 2), 138, 139, 142, 143
    CSA_PACK_RNE_BF16    (88 + _db * 4 + 3), 140, 141, 142, 143
%assign _db (_db + 1)
%endrep

    ; =========================================================================
    ; 3. Init O_A[8..39], O_B[40..71] = 0, mx/den A&B, and LDS Addresses
    ; =========================================================================
%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_E32     4, 57
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, 57
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_V_LSHRREV_B32_E32 150, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 150, R_IMM(11), 150
    R4_V_AND_B32_E32     151, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 151, R_IMM(4), 151
    R4_V_ADD_NC_U32_E32  150, R_VSRC(150), 151
    R4_V_LSHRREV_B32_E32 151, R_IMM(1), 0
    R4_V_AND_B32_E32     151, R_IMM(3), 151

    R4_S_LSHL_B32        52, 28, R_IMM(1)
    R4_S_AND_B32         53, 52, R_IMM(3)
    R4_V_XOR_B32_E32     104, 53, 151
    R4_V_LSHLREV_B32_E32 104, R_IMM(5), 104
    R4_S_LSHL_B32        53, 52, R_IMM(7)
    R4_V_ADD_NC_U32_E32  104, 53, 104
    R4_V_ADD_NC_U32_E32  104, R_VSRC(150), 104

    R4_S_ADD_CO_U32      52, 52, R_IMM(1)
    R4_S_AND_B32         53, 52, R_IMM(3)
    R4_V_XOR_B32_E32     105, 53, 151
    R4_V_LSHLREV_B32_E32 105, R_IMM(5), 105
    R4_S_LSHL_B32        53, 52, R_IMM(7)
    R4_V_ADD_NC_U32_E32  105, 53, 105
    R4_V_ADD_NC_U32_E32  105, R_VSRC(150), 105

    R4_S_LSHL_B32        52, 28, R_IMM(11)
    R4_V_LSHLREV_B32_E32 150, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 151, R_IMM(4), 2
    R4_V_ADD_NC_U32_E32  150, R_VSRC(150), 151
    R4_V_ADD_NC_U32_E32  150, 52, 150
    R4_V_AND_B32_E32     151, R_IMM(3), 1

    R4_V_LSHLREV_B32_E32 106, R_IMM(5), 151
    R4_V_ADD_NC_U32_E32  106, R_VSRC(150), 106
    R4_V_XOR_B32_E32     107, R_IMM(1), 151
    R4_V_LSHLREV_B32_E32 107, R_IMM(5), 107
    R4_V_ADD_NC_U32_E32  107, R_VSRC(150), 107
    R4_V_XOR_B32_E32     108, R_IMM(2), 151
    R4_V_LSHLREV_B32_E32 108, R_IMM(5), 108
    R4_V_ADD_NC_U32_E32  108, R_VSRC(150), 108
    R4_V_XOR_B32_E32     109, R_IMM(3), 151
    R4_V_LSHLREV_B32_E32 109, R_IMM(5), 109
    R4_V_ADD_NC_U32_E32  109, R_VSRC(150), 109

    R4_V_LSHLREV_B32_E32 110, R_IMM(10), 2
    R4_V_LSHLREV_B32_E32 150, R_IMM(1),  1
    R4_V_ADD_NC_U32_E32  110, R_VSRC(110), 150
    R4_V_ADD_NC_U32_E32  110, 52, 110

    R4_S_LSHL_B32        52, 28, R_IMM(10)
    R4_S_ADD_CO_U32_LIT  52, 52, 16384
    R4_V_LSHLREV_B32_E32 111, R_IMM(6), 1
    R4_V_LSHLREV_B32_E32 150, R_IMM(5), 2
    R4_V_ADD_NC_U32_E32  111, R_VSRC(111), 150
    R4_V_ADD_NC_U32_E32  111, 52, 111

    R4_S_LSHL_B32        52, 28, R_IMM(7)
    R4_S_ADD_CO_U32_LIT  52, 52, 16384
    R4_V_LSHLREV_B32_E32 112, R_IMM(6), 2
    R4_V_LSHLREV_B32_E32 150, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  112, R_VSRC(112), 150
    R4_V_ADD_NC_U32_E32  112, 52, 112

    R4_S_LSHL_B32        52, 28, R_IMM(6)
    R4_S_ADD_CO_U32_LIT  52, 52, 32768
    R4_V_LSHLREV_B32_E32 113, R_IMM(5), 2
    R4_V_LSHLREV_B32_E32 150, R_IMM(1), 1
    R4_V_ADD_NC_U32_E32  113, R_VSRC(113), 150
    R4_V_ADD_NC_U32_E32  113, 52, 113

    R4_V_LSHLREV_B32_E32 114, R_IMM(5), 1
    R4_V_LSHLREV_B32_E32 150, R_IMM(4), 2
    R4_V_ADD_NC_U32_E32  114, R_VSRC(114), 150
    PF_V_ADD_NC_U32_LIT  114, 32768, 114

    R4_V_LSHLREV_B32_E32 115, R_IMM(4), 0

    ; =========================================================================
    ; 4. Window & Compressed Key Counts (exact match to mode=6)
    ; =========================================================================
    R4_S_SUB_CO_U32      34, 20, R_IMM(1)
    R4_S_CMP_GE_U32      31, 34
    R4_S_CBRANCH_SCC0    .lo_zero
    R4_S_SUB_CO_U32      34, 31, 34
    R4_S_BRANCH          .lo_floor
.lo_zero:
    R4_S_MOV_B32         34, R_IMM(0)
.lo_floor:
    PF_S_MAX_U32         34, 34, 25
    R4_S_SUB_CO_U32      35, 31, 34
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)

    R4_S_MOV_B32         36, R_IMM(0)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ki_done
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ki_done
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ki_done
    R4_S_ADD_CO_U32      37, 31, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .ki_r1
    R4_S_LSHR_B32        37, 37, R_IMM(1)
.ki_r1:
    PF_S_MIN_U32         36, 23, 37
.ki_done:
    R4_S_ADD_CO_U32      37, 35, 36

    R4_S_MUL_I32         52, 29, 23
    CSA_ADD_PTR_SHL      38, 12, 52, 2, 30

    R4_S_SUB_CO_U32      40, 21, R_IMM(1)
    R4_S_AND_B32         52, 21, 40
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pow2_ok
    R4_S_MOV_B32         40, R_IMM(0)
.pow2_ok:

    ; =========================================================================
    ; 5. Software-Pipelined KT = 16 Tile Loop (32 heads/WG! Optional Split-K)
    ; =========================================================================
    R4_S_MOV_B32         41, R_IMM(0)               ; t_base = 0
    R4_S_CMP_EQ_U32      60, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk_range_ok
    R4_S_ADD_CO_U32      50, 37, R_IMM(15)
    R4_S_LSHR_B32        50, 50, R_IMM(4)           ; n_tiles = ceil(total_keys / 16)
    R4_S_MOV_B32         51, R_IMM(1)
    R4_S_LSHL_B32        51, 51, 60
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)           ; split_k - 1
    R4_S_ADD_CO_U32      52, 50, 51
    R4_S_LSHR_B32        52, 52, 60                 ; tiles_per_split
    R4_S_MUL_I32         41, 61, 52
    R4_S_LSHL_B32        41, 41, R_IMM(4)           ; t_start = (sk_id * tiles_per_split) << 4
    R4_S_ADD_CO_U32      53, 61, R_IMM(1)
    R4_S_MUL_I32         53, 53, 52
    R4_S_LSHL_B32        53, 53, R_IMM(4)           ; t_end_raw
    PF_S_MIN_U32         37, 37, 53                 ; s37 = t_end
.sk_range_ok:
    R4_S_CMP_LT_U32      41, 37
    R4_S_CBRANCH_SCC0    .tile_done

    ; Prologue prefetch of tile 0 -> v[126:141], s43/s44
    CSA_PREFETCH_KV      pro

.tile_lp:
    ; --- 5a. Commit prefetched KV tile to LDS[0..16383] & valid_flags -> LDS[33920] ---
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 52, S_VCC_LO
    R4_S_LSHL_B32        53, 28, R_IMM(3)
    R4_V_MOV_B32_E32     142, 53
    R4_V_MOV_B32_E32     143, 43
    R4_V_MOV_B32_E32     144, 44
    R4_DS_STORE_B64      142, 143, 33920
    R4_S_MOV_B32         S_EXEC_LO, 52

    R4_S_WAIT_LOADCNT    0                          ; 0-cycle wait on tiles 1..N-1!
    R4_DS_STORE_B128     104, 126, 0
    R4_DS_STORE_B128     104, 130, 8192
    R4_DS_STORE_B128     105, 134, 0
    R4_DS_STORE_B128     105, 138, 8192
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; --- 5b. Read 16-bit valid_mask; advance t_base += 16 ---
    R4_V_LSHLREV_B32_E32 142, R_IMM(2), 1
    R4_DS_LOAD_B32       143, 142, 33920
    R4_S_ADD_CO_U32      41, 41, R_IMM(16)          ; t_next = t_base + 16
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_NE_U32_E32  R_IMM(0), 143
    R4_S_MOV_B32_LIT     50, 0xFFFF
    R4_S_AND_B32         42, S_VCC_LO, 50
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tile_empty

    ; --- 5c. QK^T for BOTH A & B (4x K loads -> 8x BF16 WMMA!) ---
    R4_DS_LOAD_B128      142, 106, 0
    R4_DS_LOAD_B128      146, 107, 0
    R4_S_WAIT_DSCNT      1
    CSA_V_WMMA_F32_16X16X16_BF16 126, R_VSRC(142), R_VSRC(72),  R_IMM(0)
    CSA_V_WMMA_F32_16X16X16_BF16 134, R_VSRC(142), R_VSRC(88),  R_IMM(0)
    R4_DS_LOAD_B128      142, 108, 0
    R4_S_WAIT_DSCNT      1
    CSA_V_WMMA_F32_16X16X16_BF16 126, R_VSRC(146), R_VSRC(76),  R_VSRC(126)
    CSA_V_WMMA_F32_16X16X16_BF16 134, R_VSRC(146), R_VSRC(92),  R_VSRC(134)
    R4_DS_LOAD_B128      146, 109, 0
    R4_S_WAIT_DSCNT      1
    CSA_V_WMMA_F32_16X16X16_BF16 126, R_VSRC(142), R_VSRC(80),  R_VSRC(126)
    CSA_V_WMMA_F32_16X16X16_BF16 134, R_VSRC(142), R_VSRC(96),  R_VSRC(134)
    R4_S_WAIT_DSCNT      0
    CSA_V_WMMA_F32_16X16X16_BF16 126, R_VSRC(146), R_VSRC(84),  R_VSRC(126)
    CSA_V_WMMA_F32_16X16X16_BF16 134, R_VSRC(146), R_VSRC(100), R_VSRC(134)

    R4_DS_STORE_B128     111, 126, 0
    R4_DS_STORE_B128     111, 130, 16
    R4_DS_STORE_B128     111, 134, 8192
    R4_DS_STORE_B128     111, 138, 8208
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; --- 5d. OVERLAPPED NEXT-TILE KV PREFETCH (runs in parallel with Softmax + PV!) ---
    R4_S_CMP_LT_U32      41, 37
    R4_S_CBRANCH_SCC0    .skip_pf
    CSA_PREFETCH_KV      lp
.skip_pf:

    ; --- 5e. Parallel 8-Wave S Reduction + Online Softmax for A & B ---
    CSA_SOFTMAX_GRP      0,    0,   33792, 4, 5
    CSA_SOFTMAX_GRP      8192, 512, 33856, 6, 7
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; --- 5f. Load corr A&B + P A&B, VOPD Rescale O_A & O_B, PV (8x WMMA!) ---
    R4_V_LSHLREV_B32_E32 142, R_IMM(2), 1
    R4_DS_LOAD_B32       150, 142, 33792
    R4_DS_LOAD_B32       143, 142, 33856
    R4_DS_LOAD_B128      118, 114, 0
    R4_DS_LOAD_B128      122, 114, 512
    R4_S_WAIT_DSCNT      3
    R4_V_MOV_B32_E32     151, R_VSRC(150)
%assign _sr 8
%rep 16
    CSA_V_DUAL_MUL_F32   _sr, R_VSRC(150), _sr, (_sr + 1), R_VSRC(151), (_sr + 1)
%assign _sr (_sr + 2)
%endrep
    R4_S_WAIT_DSCNT      2
    R4_V_MOV_B32_E32     150, R_VSRC(143)
    R4_V_MOV_B32_E32     151, R_VSRC(143)
%assign _sr 40
%rep 16
    CSA_V_DUAL_MUL_F32   _sr, R_VSRC(150), _sr, (_sr + 1), R_VSRC(151), (_sr + 1)
%assign _sr (_sr + 2)
%endrep
    R4_S_WAIT_DSCNT      0

    CSA_WMMA_PV_PAIR_AB  0, 1
    CSA_WMMA_PV_PAIR_AB  2, 3

    R4_S_BARRIER
    R4_S_CMP_LT_U32      41, 37
    R4_S_CBRANCH_SCC1    .tile_lp
    R4_S_BRANCH          .tile_done

.tile_empty:
    R4_S_BARRIER
    R4_S_CMP_LT_U32      41, 37
    R4_S_CBRANCH_SCC0    .tile_done
    CSA_PREFETCH_KV      emp
    R4_S_BRANCH          .tile_lp

    ; =========================================================================
    ; 6. Pipelined Epilogue: Sink Merge (A & B) + Wave-7 RoPE + Batched Store
    ;    (or Split-K Partial Store of raw O + (mx, den) when s60 > 0)
    ; =========================================================================
.tile_done:
    R4_S_CMP_EQ_U32      60, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ep_splitk
%macro CSA_SINK_GRP 4
    R4_S_LSHL_B32        52, 30, R_IMM(5)
    R4_S_LSHL_B32        53, 28, R_IMM(1)
    R4_S_ADD_CO_U32      52, 52, 53
%if (%1) > 0
    R4_S_ADD_CO_U32      52, 52, R_IMM(%1)
%endif
    R4_V_ADD_NC_U32_E32  142, 52, 2
    R4_V_LSHLREV_B32_E32 142, R_IMM(2), 142
    R4_GLOBAL_LOAD_B32   142, 142, 14, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_LT_F32_E32  R_IMM(0), %4
    R4_V_CNDMASK_B32_E32 144, R_VSRC(117), %3
    R4_V_MAX_NUM_F32_E32 143, R_VSRC(142), 144

    R4_V_SUB_F32_E32     144, R_VSRC(%3), 143
    R4_V_MUL_F32_E32     144, 56, 144
    R4_V_EXP_F32_E32     144, R_VSRC(144)
    R4_V_CMP_LT_F32_E32  R_IMM(0), %4
    R4_V_CNDMASK_B32_E32 144, R_IMM(0), 144

    R4_V_SUB_F32_E32     145, R_VSRC(142), 143
    R4_V_MUL_F32_E32     145, 56, 145
    R4_V_EXP_F32_E32     145, R_VSRC(145)
    R4_V_FMAC_F32_E32    145, R_VSRC(%4), 144

    R4_RCP_NR_F32        146, 145, 147
    R4_V_CMP_LT_F32_E32  R_IMM(0), 145
    R4_V_CNDMASK_B32_E32 146, R_IMM(0), 146
    R4_V_MUL_F32_E32     146, R_VSRC(144), 146

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 52, S_VCC_LO
    R4_S_LSHL_B32        53, 28, R_IMM(3)
    R4_V_LSHLREV_B32_E32 148, R_IMM(2), 2
    R4_V_ADD_NC_U32_E32  148, 53, 148
    R4_DS_STORE_B32      148, 146, (%2)
    R4_S_MOV_B32         S_EXEC_LO, 52
%endmacro

    CSA_SINK_GRP         0,  33792, 4, 5
    CSA_SINK_GRP         16, 33856, 6, 7
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_LSHLREV_B32_E32 142, R_IMM(2), 1
    R4_DS_LOAD_B32       150, 142, 33792
    R4_DS_LOAD_B32       143, 142, 33856
    R4_S_WAIT_DSCNT      1
    R4_V_MOV_B32_E32     151, R_VSRC(150)
%assign _sr 8
%rep 16
    CSA_V_DUAL_MUL_F32   _sr, R_VSRC(150), _sr, (_sr + 1), R_VSRC(151), (_sr + 1)
%assign _sr (_sr + 2)
%endrep
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     150, R_VSRC(143)
    R4_V_MOV_B32_E32     151, R_VSRC(143)
%assign _sr 40
%rep 16
    CSA_V_DUAL_MUL_F32   _sr, R_VSRC(150), _sr, (_sr + 1), R_VSRC(151), (_sr + 1)
%assign _sr (_sr + 2)
%endrep

    R4_S_MOV_B32         55, R_IMM(0)
    R4_S_CMP_EQ_U32      28, R_IMM(7)
    R4_S_CBRANCH_SCC0    .ep_no_rope
    R4_S_MOV_B32         55, R_IMM(1)
    R4_V_LSHLREV_B32_E32 142, R_IMM(2), 1
    R4_GLOBAL_LOAD_B32   130, 142, 16, 0
    R4_GLOBAL_LOAD_B32   131, 142, 16, 64
    R4_V_CVT_F32_U32_E32 132, 31
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     130, R_VSRC(132), 130
    PF_SINCOS_F32        126, 127, 130, 142, 143
    R4_V_MUL_F32_E32     131, R_VSRC(132), 131
    PF_SINCOS_F32        128, 129, 131, 142, 143
    R4_S_BRANCH          .ep_no_rope

.ep_splitk:
    ; Store (mx, den) pairs to partial_md[tok, sk_id, hg*32 + h, 0..1]
    R4_S_LSHL_B32        52, 29, 60                 ; tok << split_k_shift
    R4_S_OR_B32          52, 52, 61                 ; flat_tok = tok*split_k + sk_id
    R4_S_LSHL_B32        52, 52, R_IMM(6)           ; flat_tok * 64
    R4_S_LSHL_B32        53, 30, R_IMM(5)           ; hg * 32
    R4_S_OR_B32          52, 52, 53                 ; md_head_base
    CSA_ADD_PTR_SHL      46, 62, 52, 3, 29          ; s[46:47] = partial_md + md_head_base*8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1                ; lane_in_16 == 0
    R4_S_AND_SAVEEXEC_B32 54, S_VCC_LO
    R4_S_LSHL_B32        53, 28, R_IMM(4)           ; wave * 16
    R4_V_LSHLREV_B32_E32 142, R_IMM(3), 2           ; v2 * 8
    R4_V_ADD_NC_U32_E32  142, 53, 142               ; (wave*2 + v2) * 8
    R4_GLOBAL_STORE_B64  142, 4, 46, 0              ; {mx_A, den_A}
    R4_GLOBAL_STORE_B64  142, 6, 46, 128            ; {mx_B, den_B}
    R4_S_MOV_B32         S_EXEC_LO, 54
    R4_S_MOV_B32         55, R_IMM(0)               ; no RoPE in split-K store!
.ep_no_rope:

    R4_S_LSHL_B32        52, 28, R_IMM(11)
    R4_V_LSHLREV_B32_E32 110, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 142, R_IMM(5), 2
    R4_V_ADD_NC_U32_E32  110, R_VSRC(110), 142
    R4_V_ADD_NC_U32_E32  110, 52, 110

    R4_V_LSHLREV_B32_E32 111, R_IMM(7), 2
    R4_V_LSHLREV_B32_E32 142, R_IMM(3), 1
    R4_V_ADD_NC_U32_E32  111, R_VSRC(111), 142
    R4_V_ADD_NC_U32_E32  111, 52, 111

    R4_V_LSHLREV_B32_E32 112, R_IMM(11), 2
    R4_V_ADD_NC_U32_E32  112, R_VSRC(112), 142

    R4_S_CMP_EQ_U32      60, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ep_sk_flat
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ep_flat
    R4_S_LSHL_B32        52, 30, R_IMM(2)
    R4_S_MUL_I32         52, 52, 19
    R4_S_ADD_CO_U32      52, 52, 29
    R4_S_LSHL_B32        52, 52, R_IMM(3)
    R4_S_LSHL_B32        54, 19, R_IMM(3)
    R4_S_BRANCH          .ep_ptrs
.ep_sk_flat:
    R4_S_LSHL_B32        52, 29, 60
    R4_S_OR_B32          52, 52, 61
    R4_S_LSHL_B32        52, 52, R_IMM(6)
    R4_S_LSHL_B32        53, 30, R_IMM(5)
    R4_S_OR_B32          52, 52, 53
    R4_S_MOV_B32         54, R_IMM(8)
    R4_S_BRANCH          .ep_ptrs
.ep_flat:
    R4_S_LSHL_B32        52, 29, R_IMM(6)
    R4_S_LSHL_B32        53, 30, R_IMM(5)
    R4_S_OR_B32          52, 52, 53
    R4_S_MOV_B32         54, R_IMM(8)
.ep_ptrs:
    CSA_ADD_PTR_SHL      46, 4, 52, 11, 21
    R4_S_LSHL_B32        53, 28, R_IMM(8)
    R4_S_ADD_CO_U32      46, 46, 53
    R4_S_ADD_CO_CI_U32   47, 47, R_IMM(0)
    R4_S_LSHL_B32        32, 54, R_IMM(11)
    R4_S_LSHR_B32        33, 54, R_IMM(21)
    R4_S_ADD_CO_U32      48, 46, 32
    R4_S_ADD_CO_CI_U32   49, 47, 33

; Batched 4-deep ds_load_b64 + single wait + Wave-7 RoPE + 4-deep global_store_b64!
%macro CSA_EP_BATCH4 4                      ; lds_base_off, s_ptr, g_byte_off, v_cos_base
    R4_DS_LOAD_B64       142, 111, ((%1) + 0)
    R4_DS_LOAD_B64       144, 111, ((%1) + 256)
    R4_DS_LOAD_B64       146, 111, ((%1) + 512)
    R4_DS_LOAD_B64       148, 111, ((%1) + 768)
    R4_S_WAIT_DSCNT      0
    R4_S_CMP_EQ_U32      55, R_IMM(1)
    R4_S_CBRANCH_SCC0    %%nr_%1_%2_%3
%assign _j 0
%rep 4
    R4_V_MUL_F32_E32     150, R_VSRC(142 + _j*2), %4
    R4_V_FMAC_F32_E32    150, R_VSRC(143 + _j*2), (%4 + 1)
    R4_V_MUL_F32_E32     151, R_VSRC(143 + _j*2), %4
    R4_V_MUL_F32_E32     134, R_VSRC(142 + _j*2), (%4 + 1)
    R4_V_SUB_F32_E32     (143 + _j*2), R_VSRC(151), 134
    R4_V_MOV_B32_E32     (142 + _j*2), R_VSRC(150)
%assign _j (_j + 1)
%endrep
%%nr_%1_%2_%3:
    R4_GLOBAL_STORE_B64  112, 142, %2, ((%3) + 0)
    R4_GLOBAL_STORE_B64  112, 144, %2, ((%3) + 4096)
    R4_GLOBAL_STORE_B64  112, 146, %2, ((%3) + 8192)
    R4_GLOBAL_STORE_B64  112, 148, %2, ((%3) + 12288)
%endmacro

%macro CSA_EP_PASS 4                        ; o0_base, o1_base, g_byte_off, v_cos_base
    R4_DS_STORE_B128     110, (%1 + 0), 0
    R4_DS_STORE_B128     110, (%1 + 4), 16
    R4_DS_STORE_B128     110, (%2 + 0), 64
    R4_DS_STORE_B128     110, (%2 + 4), 80
    R4_S_WAIT_DSCNT      0
    CSA_EP_BATCH4        0,    46, %3, %4
    CSA_EP_BATCH4        1024, 48, %3, %4
%endmacro

    CSA_EP_PASS          8,  16, 0,   126
    CSA_EP_PASS          24, 32, 128, 128

    R4_S_ADD_CO_U32      46, 48, 32
    R4_S_ADD_CO_CI_U32   47, 49, 33
    R4_S_ADD_CO_U32      48, 46, 32
    R4_S_ADD_CO_CI_U32   49, 47, 33

    CSA_EP_PASS          40, 48, 0,   126
    CSA_EP_PASS          56, 64, 128, 128

.exit:
    R4_S_ENDPGM
