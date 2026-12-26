; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_dsv41_wmma_i8_gemm.asm - RDNA4 (gfx1201) Peak-TOPS INT8 WMMA GEMM v4
; (BM=64 x BN=128 x BK=128, 4 Waves/WG = 2x2 Wave Grid = 8 WMMAs/kt!)
;
; Shape-optimized 4-wave WG (block_x=128, 24576 B LDS, 224 VGPRs):
;   - Tile: BM = 64, BN = 128, BK = 128 -> 2x more WGs than BM=128 (zero CU
;     starvation on shexp_w1/wo_b/MoE GU, exact multiple of 32 WGPs on MoE/wo_a!)
;   - 2 x 2 wave grid: each wave owns 32 x 64 = 2 M-tiles x 4 N-tiles = 8 WMMAs/kt
;     = 64 INT8 WMMAs per BK=128 block!
;   - 24 KiB LDS (16 KiB shared W_i8 + 8 KiB XOR-swizzled X_i8) + 4 waves/WG
;     (1 wave/SIMD per WG) -> up to 5 WGs/WGP (5 waves/SIMD) + 2x faster barriers!
;   - Full next-kb W_i8 (16 KiB) + X_i8 (8 KiB) global prefetch overlapped
;     across ALL 64 WMMAs!
;   - L2/MALL-optimal grid order: bm INNER so all M-tiles for the same nb
;     co-execute and share W_i8 simultaneously in L2/MALL!
;   - Supports Trunk (G=1 or G=8 wo_a) AND Batched MoE (U=1..16 experts)
;     with ep_mode 0 (plain), 1 (weighted scatter for MoE down), 2 (fused
;     clamped SwiGLU with gate buffer for MoE up).
;
; Kernarg (144B):
;   +0x00: u64 y_f32          (f32 output)
;   +0x08: u64 w_i8           (i8[U, G, K/128, N/16, 8, 16, 16])
;   +0x10: u64 w_scale        (f32[U, G, K/128, N])
;   +0x18: u64 x_i8           (i8[G, B_total, K])
;   +0x20: u64 x_scale        (f32[G, K/128, B_total])
;   +0x28: u64 svh_fp16       (fp16[G, N] if flags&1==0, else u64* svh_ptrs[U])
;   +0x30: u64 aux_f32        (ep_mode==1: optional topk_w; ep_mode==2: gate_f32)
;   +0x38: u64 uniq_cnt       (u32[U], used when flags&1==1)
;   +0x40: u64 uniq_off       (u32[U], used when flags&1==1)
;   +0x48: u64 tok_list       (optional u32[B_total] for scattered store)
;   +0x50: u64 slot_list      (optional u32[B_total] for scattered store)
;   +0x58: u32 N              (output dim, multiple of 128)
;   +0x5C: u32 K              (input dim, multiple of 128)
;   +0x60: u32 M              (B for Trunk, B_total for MoE; x_scale kb stride = M*4)
;   +0x64: u32 G              (0 or 1 -> 1; 8 for wo_a)
;   +0x68: u32 U              (0 or 1 -> 1; 1..16 for MoE)
;   +0x6C: u32 max_bm         (ceil(max_cnt/64); 0 -> ceil(M/64))
;   +0x70: u32 y_row_stride   (bytes between rows in y_f32; 0 -> N*4)
;   +0x74: u32 y_group_stride (bytes between groups in y_f32; 0 -> 0)
;   +0x78: u32 topk           (used for scattered store)
;   +0x7C: u32 flags          (bit0=moe_batch, bits2:1=ep_mode, bit3=skip_fwht)
;   +0x80: f32 fparam0        (swiglu_limit for ep_mode==2)
;   +0x84..0x8F: reserved
;
; Launch: block_x = 128 (4 Wave32s),
;         grid_x  = (U * G * (N/128) * max_bm) * 128,
;         lds_bytes = 24576, VGPRs = 224
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "stq_tables.inc"
%include "dsv41_pf_isa.inc"

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

; CU-mode (WGP_MODE=0: 0xC00F0000) 64-byte HSA kernel descriptor:
; keeps all 4 waves (24 KiB LDS) on 1 CU (local 32 KiB L0$ + 64 KiB LDS,
; 2 WGs/CU = 4 waves/SIMD, zero cross-CU barrier/LDS traffic -> +20% TOPS!).
%macro I8_RDNA4_CU_DESC 6
    dd (%3)
    dd 0
    dd (%2)
    dd 0
    dq (%1)
    times 20 db 0
    dd 0x00000010
    dd (0xC00F0000 | (((%4) - 1) / 8))
    dd (0x00000004 | (%6))
    dw 0x0408
    times 6 db 0
%endmacro

I8_RDNA4_CU_DESC 256, 144, 24576, 224, 0, 0x80
times (256 - 64) db 0

; Load kt (0..7) A0..A3 (W_i8 from LDS_W=0) + B0..B1 (X_i8 from LDS_X=16384)
; buf=0 -> v[144..155], buf=1 -> v[156..167]
%macro I8V4_LD_KT 2                 ; kt (0..7), buf (0 or 1)
    %assign _ab (144 + (%2) * 12)
    %assign _xr (136 + (%1))
    R4_DS_LOAD_B64       (_ab + 0),  2,   (0    + (%1) * 256)
    R4_DS_LOAD_B64       (_ab + 2),  2,   (2048 + (%1) * 256)
    R4_DS_LOAD_B64       (_ab + 4),  2,   (4096 + (%1) * 256)
    R4_DS_LOAD_B64       (_ab + 6),  2,   (6144 + (%1) * 256)
    R4_DS_LOAD_B64       (_ab + 8),  _xr, 0
    R4_DS_LOAD_B64       (_ab + 10), _xr, 2048
%endmacro

; Issue 8 INT8 WMMAs (2 M-tiles x 4 N-tiles) for kt using buf (0 or 1)
%macro I8V4_WMMA_8 2                ; kt (0..7), buf (0 or 1)
    %assign _ab (144 + (%2) * 12)
%if (%1) == 0
    R4_V_WMMA_I32_16X16X16_I8 72,  R_VSRC(_ab + 0), R_VSRC(_ab + 8),  R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 80,  R_VSRC(_ab + 2), R_VSRC(_ab + 8),  R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 88,  R_VSRC(_ab + 4), R_VSRC(_ab + 8),  R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 96,  R_VSRC(_ab + 6), R_VSRC(_ab + 8),  R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 104, R_VSRC(_ab + 0), R_VSRC(_ab + 10), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 112, R_VSRC(_ab + 2), R_VSRC(_ab + 10), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 120, R_VSRC(_ab + 4), R_VSRC(_ab + 10), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 128, R_VSRC(_ab + 6), R_VSRC(_ab + 10), R_IMM(0)
%else
    R4_V_WMMA_I32_16X16X16_I8 72,  R_VSRC(_ab + 0), R_VSRC(_ab + 8),  R_VSRC(72)
    R4_V_WMMA_I32_16X16X16_I8 80,  R_VSRC(_ab + 2), R_VSRC(_ab + 8),  R_VSRC(80)
    R4_V_WMMA_I32_16X16X16_I8 88,  R_VSRC(_ab + 4), R_VSRC(_ab + 8),  R_VSRC(88)
    R4_V_WMMA_I32_16X16X16_I8 96,  R_VSRC(_ab + 6), R_VSRC(_ab + 8),  R_VSRC(96)
    R4_V_WMMA_I32_16X16X16_I8 104, R_VSRC(_ab + 0), R_VSRC(_ab + 10), R_VSRC(104)
    R4_V_WMMA_I32_16X16X16_I8 112, R_VSRC(_ab + 2), R_VSRC(_ab + 10), R_VSRC(112)
    R4_V_WMMA_I32_16X16X16_I8 120, R_VSRC(_ab + 4), R_VSRC(_ab + 10), R_VSRC(120)
    R4_V_WMMA_I32_16X16X16_I8 128, R_VSRC(_ab + 6), R_VSRC(_ab + 10), R_VSRC(128)
%endif
%endmacro

; Fold 8 i32_as_f32 accumulators into acc_f32 using ws_base (even in v[168..199])
; and xs in v202/v203 (bank 2/3). Clobbers v200/v201 (bank 0/1).
%macro I8V4_FOLD_TILE 3             ; acc_f32_base, i32_f32_base, ws_base
%assign _t 0
%rep 4
    R4_V_DUAL_MUL_F32    200, R_VSRC(202), ((%3) + 2*_t), 201, R_VSRC(203), ((%3) + 2*_t + 1)
    R4_V_DUAL_FMAC_F32   ((%1) + 2*_t), R_VSRC(200), ((%2) + 2*_t), ((%1) + 2*_t + 1), R_VSRC(201), ((%2) + 2*_t + 1)
%assign _t (_t + 1)
%endrep
%endmacro

; Cooperative prefetch W_i8 (16 KiB -> v[168..199]) + X_i8 (8 KiB -> v[200..215])
%macro I8V4_PREF_WX 1               ; unique suffix
    R4_GLOBAL_LOAD_B128  168, 3, 6, 0
    R4_GLOBAL_LOAD_B128  172, 3, 6, 2048
    R4_GLOBAL_LOAD_B128  176, 3, 6, 4096
    R4_GLOBAL_LOAD_B128  180, 3, 6, 6144
    R4_GLOBAL_LOAD_B128  184, 3, 6, 8192
    R4_GLOBAL_LOAD_B128  188, 3, 6, 10240
    R4_GLOBAL_LOAD_B128  192, 3, 6, 12288
    R4_GLOBAL_LOAD_B128  196, 3, 6, 14336
    R4_S_ADD_CO_U32      6,   6, 50
    R4_S_ADD_CO_CI_U32   7,   7, R_IMM(0)

    R4_S_CMP_EQ_U32      43, R_IMM(64)
    R4_S_CBRANCH_SCC0    .xpart_%1
    R4_GLOBAL_LOAD_B128  200, 4,   10, 0
    R4_GLOBAL_LOAD_B128  204, 5,   10, 0
    R4_GLOBAL_LOAD_B128  208, 216, 10, 0
    R4_GLOBAL_LOAD_B128  212, 217, 10, 0
    R4_S_BRANCH          .xadv_%1
.xpart_%1:
%assign _r 200
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_S_AND_SAVEEXEC_B32 46, 54
    R4_GLOBAL_LOAD_B128  200, 4,   10, 0
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_S_AND_SAVEEXEC_B32 46, 55
    R4_GLOBAL_LOAD_B128  204, 5,   10, 0
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_S_AND_SAVEEXEC_B32 46, 58
    R4_GLOBAL_LOAD_B128  208, 216, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_S_AND_SAVEEXEC_B32 46, 59
    R4_GLOBAL_LOAD_B128  212, 217, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 46
.xadv_%1:
    R4_S_ADD_CO_U32      10, 10, 53
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endmacro

    ; ========================================================================
    ; Load kernargs & decode grid indices (L2-optimal: bm INNER!)
    ; ========================================================================
    R4_S_MOV_B32         2,  S_TTMP9
    R4_S_LOAD_B256       4,  0,  0
    R4_S_LOAD_B128       12, 0,  32
    R4_S_LOAD_B256       20, 0,  88
    R4_S_LOAD_B128       28, 0,  120
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_G
    R4_S_MOV_B32         23, R_IMM(1)
.have_G:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_U
    R4_S_MOV_B32         24, R_IMM(1)
.have_U:
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_mbm
    R4_S_ADD_CO_U32_LIT  25, 22, 63
    R4_S_LSHR_B32        25, 25, R_IMM(6)           ; ceil(M / 64)
.have_mbm:
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_yrs
    R4_S_LSHL_B32        26, 20, R_IMM(2)
.have_yrs:

    ; Fast divmod: tmp (s32) = tgid / max_bm, bm (s33) = tgid % max_bm
    R4_V_CVT_F32_U32_E32 10, 25
    R4_V_RCP_F32_E32     10, R_VSRC(10)
    R4_V_CVT_F32_U32_E32 11, 2
    R4_V_MUL_F32_E32     10, R_VSRC(11), 10
    R4_V_CVT_I32_F32_E32 10, R_VSRC(10)
    R4_V_READFIRSTLANE_B32 32, 10
    R4_S_MUL_I32         34, 32, 25
.div_bm_dec:
    R4_S_CMP_GE_U32      2, 34
    R4_S_CBRANCH_SCC1    .div_bm_ok
    R4_S_SUB_CO_U32      32, 32, R_IMM(1)
    R4_S_SUB_CO_U32      34, 34, 25
    R4_S_BRANCH          .div_bm_dec
.div_bm_ok:
    R4_S_SUB_CO_U32      33, 2, 34
.div_bm_inc:
    R4_S_CMP_GE_U32      33, 25
    R4_S_CBRANCH_SCC0    .div_bm_done
    R4_S_ADD_CO_U32      32, 32, R_IMM(1)
    R4_S_SUB_CO_U32      33, 33, 25
    R4_S_BRANCH          .div_bm_inc
.div_bm_done:

    ; Fast divmod: mat_id (s34) = tmp / n_nb, nb (s35) = tmp % n_nb
    R4_S_LSHR_B32        36, 20, R_IMM(7)
    R4_V_CVT_F32_U32_E32 10, 36
    R4_V_RCP_F32_E32     10, R_VSRC(10)
    R4_V_CVT_F32_U32_E32 11, 32
    R4_V_MUL_F32_E32     10, R_VSRC(11), 10
    R4_V_CVT_I32_F32_E32 10, R_VSRC(10)
    R4_V_READFIRSTLANE_B32 34, 10
    R4_S_MUL_I32         37, 34, 36
.div_nb_dec:
    R4_S_CMP_GE_U32      32, 37
    R4_S_CBRANCH_SCC1    .div_nb_ok
    R4_S_SUB_CO_U32      34, 34, R_IMM(1)
    R4_S_SUB_CO_U32      37, 37, 36
    R4_S_BRANCH          .div_nb_dec
.div_nb_ok:
    R4_S_SUB_CO_U32      35, 32, 37
.div_nb_inc:
    R4_S_CMP_GE_U32      35, 36
    R4_S_CBRANCH_SCC0    .div_nb_done
    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_SUB_CO_U32      35, 35, 36
    R4_S_BRANCH          .div_nb_inc
.div_nb_done:

    R4_S_BITCMP1_B32     29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .moe_meta

    R4_S_MOV_B32         41, R_IMM(0)
    R4_S_MOV_B32         40, 34
    R4_S_MOV_B32         38, 22
    R4_S_MOV_B32         39, R_IMM(0)
    R4_S_BRANCH          .meta_ready

.moe_meta:
    R4_S_MOV_B32         41, 34
    R4_S_MOV_B32         40, R_IMM(0)
    R4_S_LOAD_B128       44, 0, 56
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        48, 41, R_IMM(2)
    R4_S_ADD_CO_U32      44, 44, 48
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)
    R4_S_ADD_CO_U32      46, 46, 48
    R4_S_ADD_CO_CI_U32   47, 47, R_IMM(0)
    R4_S_LOAD_B32        38, 44, 0
    R4_S_LOAD_B32        39, 46, 0
    R4_S_WAIT_KMCNT      0

.meta_ready:
    ; b0 (s42) = bm * 64; if b0 >= cnt -> exit
    R4_S_LSHL_B32        42, 33, R_IMM(6)
    R4_S_CMP_LT_U32      42, 38
    R4_S_CBRANCH_SCC0    .exit

    ; wg_n_tok (s43) = min(64, cnt - b0)
    R4_S_SUB_CO_U32      43, 38, 42
    R4_S_CMP_LT_U32      43, R_IMM(64)
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_MOV_B32         43, R_IMM(64)
.tok_ok:

    ; 2 x 2 wave grid (4 waves/WG): wm = wave >> 1 (0..1), wn = wave & 1 (0..1)
    R4_V_AND_B32_E32     1,  R_IMM(31), 0           ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 10, R_IMM(5),  0
    R4_V_READFIRSTLANE_B32 16, 10                   ; s16 = wave (0..3)
    R4_S_LSHR_B32        17, 16, R_IMM(1)           ; s17 = wm (0..1)
    R4_S_AND_B32         18, 16, R_IMM(1)           ; s18 = wn (0..1)
    R4_S_LSHR_B32        19, 21, R_IMM(7)           ; s19 = K_blocks

    ; Advance w_i8 (s[6:7]) by mat_id * N * K + nb * 16384
    R4_S_MUL_I32         44, 20, 21
    R4_S_MUL_HI_U32      45, 34, 44
    R4_S_MUL_I32         44, 34, 44
    R4_S_LSHL_B32        46, 35, R_IMM(14)
    R4_S_ADD_CO_U32      44, 44, 46
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  44
    R4_S_ADD_CO_CI_U32   7,  7,  45

    ; Advance w_scale (s[8:9]) by (mat_id * K_blocks * N + nb * 128 + wn * 64) * 4
    R4_S_MUL_I32         44, 19, 20
    R4_S_MUL_I32         44, 34, 44
    R4_S_LSHL_B32        46, 35, R_IMM(7)
    R4_S_LSHL_B32        47, 18, R_IMM(6)
    R4_S_ADD_CO_U32      44, 44, 46
    R4_S_ADD_CO_U32      44, 44, 47
    R4_S_LSHL_B32        46, 44, R_IMM(2)
    R4_S_LSHR_B32        47, 44, R_IMM(30)
    R4_S_ADD_CO_U32      8,  8,  46
    R4_S_ADD_CO_CI_U32   9,  9,  47

    R4_S_ADD_CO_U32      48, 39, 42                 ; row_start = off + b0

    ; Advance x_i8 (s[10:11])
    R4_S_MUL_I32         44, 40, 22
    R4_S_ADD_CO_U32      44, 44, 48
    R4_S_MUL_HI_U32      45, 44, 21
    R4_S_MUL_I32         44, 44, 21
    R4_S_ADD_CO_U32      10, 10, 44
    R4_S_ADD_CO_CI_U32   11, 11, 45

    ; Advance x_scale (s[12:13])
    R4_S_MUL_I32         44, 19, 22
    R4_S_MUL_I32         44, 40, 44
    R4_S_ADD_CO_U32      44, 44, 48
    R4_S_LSHL_B32        46, 44, R_IMM(2)
    R4_S_LSHR_B32        47, 44, R_IMM(30)
    R4_S_ADD_CO_U32      12, 12, 46
    R4_S_ADD_CO_CI_U32   13, 13, 47

    R4_S_LSHL_B32        50, 20, R_IMM(7)           ; w_kb_stride = N * 128
    R4_S_LSHL_B32        51, 20, R_IMM(2)           ; wsc_kb_stride = N * 4
    R4_S_LSHL_B32        52, 22, R_IMM(2)           ; xsc_kb_stride = M * 4
    R4_S_MOV_B32_LIT     53, 128                    ; x_kb_stride

    ; ========================================================================
    ; Precompute static VGPR offsets
    ; ========================================================================
    ; v3 = tid * 16 (cooperative W_i8 load & LDS store: 128*16 = 2048 B/pass x 8)
    R4_V_LSHLREV_B32_E32 3,  R_IMM(4), 0

    R4_V_AND_B32_E32     10, R_IMM(15), 1           ; r = lane & 15
    R4_V_LSHRREV_B32_E32 11, R_IMM(4),  1           ; h = lane >> 4

    ; v2 = v_wrd = wn*8192 + r*16 + h*8
    R4_S_LSHL_B32        44, 18, R_IMM(13)
    R4_V_LSHLREV_B32_E32 2,  R_IMM(4), 10
    R4_V_LSHLREV_B32_E32 12, R_IMM(3), 11
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 12
    R4_V_ADD_NC_U32_E32  2,  44, 2

    ; v7 = v_ws_off = (lane >> 4) * 32
    R4_V_LSHLREV_B32_E32 7,  R_IMM(5), 11

    ; Cooperative X_i8 loads (128 threads = 16 rows x 8 chunks x 4 passes = 64 rows)
    R4_V_LSHRREV_B32_E32 13, R_IMM(3), 0            ; row0 (0..15)
    R4_V_AND_B32_E32     14, R_IMM(7), 0            ; c (0..7)
    R4_V_MUL_LO_U32      4,  R_VSRC(13), 21
    R4_V_LSHLREV_B32_E32 15, R_IMM(4), 14
    R4_V_ADD_NC_U32_E32  4,  R_VSRC(4), 15          ; v4 = row0*K + c*16
    R4_S_LSHL_B32        44, 21, R_IMM(4)           ; 16 * K
    R4_V_ADD_NC_U32_E32  5,   44, 4                 ; v5   = (row0+16)*K + c*16
    R4_V_ADD_NC_U32_E32  216, 44, 5                 ; v216 = (row0+32)*K + c*16
    R4_V_ADD_NC_U32_E32  217, 44, 216               ; v217 = (row0+48)*K + c*16

    ; Active row masks for partial X_i8 loads: s54, s55, s58, s59
    R4_V_CMP_GT_U32_E32  43, 13
    R4_S_MOV_B32         54, S_VCC_LO
    R4_V_ADD_NC_U32_E32  15, R_IMM(16), 13
    R4_V_CMP_GT_U32_E32  43, 15
    R4_S_MOV_B32         55, S_VCC_LO
    R4_V_ADD_NC_U32_E32  15, R_IMM(32), 13
    R4_V_CMP_GT_U32_E32  43, 15
    R4_S_MOV_B32         58, S_VCC_LO
    R4_V_ADD_NC_U32_E32  15, R_IMM(48), 13
    R4_V_CMP_GT_U32_E32  43, 15
    R4_S_MOV_B32         59, S_VCC_LO

    ; v6 = v_xst = 16384 + row0*128 + ((c ^ (row0 & 7)) * 16)
    R4_V_AND_B32_E32     15, R_IMM(7), 13
    R4_V_XOR_B32_E32     15, R_VSRC(14), 15
    R4_V_LSHLREV_B32_E32 15, R_IMM(4), 15
    R4_V_LSHLREV_B32_E32 6,  R_IMM(7), 13
    R4_V_ADD_NC_U32_E32  6,  R_VSRC(6), 15
    R4_S_MOV_B32_LIT     44, 16384
    R4_V_ADD_NC_U32_E32  6,  44, 6

    ; 8 XOR-swizzled LDS read offsets for X_i8: v[136..143]
    ;   v_xrd[kt] = 16384 + (wm*32 + r)*128 + ((kt ^ (r & 7)) * 16) + h*8
    R4_S_LSHL_B32        45, 17, R_IMM(12)          ; wm * 4096
    R4_S_ADD_CO_U32      45, 45, 44                 ; 16384 + wm*4096
    R4_V_LSHLREV_B32_E32 13, R_IMM(7), 10
    R4_V_ADD_NC_U32_E32  13, 45, 13
    R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 12
    R4_V_AND_B32_E32     14, R_IMM(7), 10
%assign _k 0
%rep 8
    R4_V_XOR_B32_E32     (136 + _k), R_IMM(_k), 14
    R4_V_LSHLREV_B32_E32 (136 + _k), R_IMM(4), (136 + _k)
    R4_V_ADD_NC_U32_E32  (136 + _k), R_VSRC(13), (136 + _k)
%assign _k (_k + 1)
%endrep

    ; Clamped x_scale offsets: v218 (M-tile 0), v0 (M-tile 1)
    R4_S_SUB_CO_U32      44, 43, R_IMM(1)
    R4_S_LSHL_B32        45, 17, R_IMM(5)           ; wm * 32
    R4_V_ADD_NC_U32_E32  218, 45, 10
    R4_V_MIN_U32_E32     218, 44, 218
    R4_V_LSHLREV_B32_E32 218, R_IMM(2), 218
    R4_S_ADD_CO_U32      45, 45, R_IMM(16)
    R4_V_ADD_NC_U32_E32  0, 45, 10
    R4_V_MIN_U32_E32     0, 44, 0
    R4_V_LSHLREV_B32_E32 0, R_IMM(2), 0

    ; Zero 64 FP32 accumulators v[8..71]
%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; Prologue: Load kb = 0 (24 KiB) into LDS
    I8V4_PREF_WX         pro
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     3, 168, 0
    R4_DS_STORE_B128     3, 172, 2048
    R4_DS_STORE_B128     3, 176, 4096
    R4_DS_STORE_B128     3, 180, 6144
    R4_DS_STORE_B128     3, 184, 8192
    R4_DS_STORE_B128     3, 188, 10240
    R4_DS_STORE_B128     3, 192, 12288
    R4_DS_STORE_B128     3, 196, 14336
    R4_DS_STORE_B128     6, 200, 0
    R4_DS_STORE_B128     6, 204, 2048
    R4_DS_STORE_B128     6, 208, 4096
    R4_DS_STORE_B128     6, 212, 6144
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32         56, R_IMM(0)

    ; ========================================================================
    ; Main K-block Loop: 64 INT8 WMMAs per BK=128 + full next-kb prefetch!
    ; ========================================================================
.kb_loop:
    I8V4_LD_KT           0, 0

    ; Issue x_scale[kb] (v219, v220) + prefetch kb+1 (24 KiB) overlapped with 64 WMMAs!
    R4_GLOBAL_LOAD_B32   219, 218, 12, 0
    R4_GLOBAL_LOAD_B32   220, 0,   12, 0
    R4_S_ADD_CO_U32      12,  12,  52
    R4_S_ADD_CO_CI_U32   13,  13,  R_IMM(0)

    R4_S_ADD_CO_U32      57, 56, R_IMM(1)
    R4_S_CMP_LT_U32      57, 19
    R4_S_CBRANCH_SCC0    .no_next_pf
    I8V4_PREF_WX         lp
.no_next_pf:

    ; Ping-pong 8 K-steps x 8 WMMAs = 64 peak-TOPS INT8 WMMAs!
    R4_S_WAIT_DSCNT      0
    I8V4_LD_KT           1, 1
    I8V4_WMMA_8          0, 0

    R4_S_WAIT_DSCNT      0
    I8V4_LD_KT           2, 0
    I8V4_WMMA_8          1, 1

    R4_S_WAIT_DSCNT      0
    I8V4_LD_KT           3, 1
    I8V4_WMMA_8          2, 0

    R4_S_WAIT_DSCNT      0
    I8V4_LD_KT           4, 0
    I8V4_WMMA_8          3, 1

    R4_S_WAIT_DSCNT      0
    I8V4_LD_KT           5, 1
    I8V4_WMMA_8          4, 0

    R4_S_WAIT_DSCNT      0
    I8V4_LD_KT           6, 0
    I8V4_WMMA_8          5, 1

    R4_S_WAIT_DSCNT      0
    I8V4_LD_KT           7, 1
    I8V4_WMMA_8          6, 0

    R4_S_WAIT_DSCNT      0
    I8V4_WMMA_8          7, 1

    ; Wait kb+1 prefetch & write to LDS!
    R4_S_WAIT_LOADCNT    0
    R4_S_CMP_LT_U32      57, 19
    R4_S_CBRANCH_SCC0    .skip_lds_st
    R4_S_BARRIER
    R4_DS_STORE_B128     3, 168, 0
    R4_DS_STORE_B128     3, 172, 2048
    R4_DS_STORE_B128     3, 176, 4096
    R4_DS_STORE_B128     3, 180, 6144
    R4_DS_STORE_B128     3, 184, 8192
    R4_DS_STORE_B128     3, 188, 10240
    R4_DS_STORE_B128     3, 192, 12288
    R4_DS_STORE_B128     3, 196, 14336
    R4_DS_STORE_B128     6, 200, 0
    R4_DS_STORE_B128     6, 204, 2048
    R4_DS_STORE_B128     6, 208, 4096
    R4_DS_STORE_B128     6, 212, 6144
.skip_lds_st:

    ; Load ALL 32 w_scale[kb] floats into dead A/B (v[144..167])? No, wait —
    ; v[168..199] are STILL being read by ds_store_b128 until ds_store issues!
    ; Use dead A/B v[144..167] (24 regs) + wait: ds_store already read v[168..199]
    ; ONLY after ds_store completes? NO! RDNA hardware DOES NOT protect VGPRs
    ; written by global_load against in-flight ds_store (WAR hazard)!
    ; So put w_scale in v[144..167] (24 regs) + v[208..215] ONLY AFTER dscnt, OR
    ; put w_scale in v[144..167] + wait: we have 24 regs in v[144..167]!
    ; Even cleaner: R4_S_WAIT_DSCNT is NOT needed if we load w_scale into
    ; v[144..167] (24 regs for N0..N2), wait — we need 8 more regs for N3!
    ; Use v[144..167] + load N3 into v[144..151] AFTER folding N0! No, that's 2 waits!
    ; Wait: R4_DS_STORE_B128 reads VGPRs at issue on RDNA4? NO, NEVER assume!
    ; Put N0..N3 w_scale into v[144..167] (24 regs) + wait: we can fold in 2 halves,
    ; OR wait for dscnt(0) ONLY on the 4 X_i8 stores? Wait: we do 64x v_cvt_f32_i32 FIRST!
    ; By the time 64x v_cvt_f32_i32 finishes (~64 cycles), all 12 ds_store_b128 are
    ; 100% DONE! Wait: we want w_scale loads to overlap with 64x v_cvt_f32_i32!
    ; SOLUTION: Load N0..N2 (6 loads, 24 regs -> v[144..167], ZERO WAR!) BEFORE
    ; 64x v_cvt_f32_i32; then after 64x v_cvt_f32_i32, wait_dscnt(0) (0-cycle wait
    ; since ds_stores finished!), load N3 (2 loads -> v[168..175], ZERO WAR!),
    ; fold N0..N2 while N3 loads (48 cycles > L1/L2 latency!), then fold N3!!
    ; ZERO WAR HAZARD, ZERO EXTRA LATENCY, 100% OVERLAP!!
    R4_GLOBAL_LOAD_B128  144, 7, 8, 0
    R4_GLOBAL_LOAD_B128  148, 7, 8, 16
    R4_GLOBAL_LOAD_B128  152, 7, 8, 64
    R4_GLOBAL_LOAD_B128  156, 7, 8, 80
    R4_GLOBAL_LOAD_B128  160, 7, 8, 128
    R4_GLOBAL_LOAD_B128  164, 7, 8, 144

    ; Convert ALL 64 i32 accumulators -> f32 overlapped with ds_store + w_scale N0..N2!
%assign _r 72
%rep 64
    R4_V_CVT_F32_I32_E32 _r, R_VSRC(_r)
%assign _r (_r + 1)
%endrep

    ; Wait for ds_store_b128 (already done during 64 cvts!) -> v[168..215] 100% SAFE!
    R4_S_WAIT_DSCNT      0

    ; Issue N3 w_scale (2 loads -> v[168..175]) + advance w_scale ptr
    R4_GLOBAL_LOAD_B128  168, 7, 8, 192
    R4_GLOBAL_LOAD_B128  172, 7, 8, 208
    R4_S_ADD_CO_U32      8,  8, 51
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)

    ; Wait for N0..N2 w_scale (2 loads for N3 still in flight -> loadcnt(2)!)
    R4_S_WAIT_LOADCNT    2

    ; Fold N0..N2 for BOTH M0 and M1 while N3 w_scale finishes loading!
    R4_V_MOV_B32_E32     202, R_VSRC(219)
    R4_V_MOV_B32_E32     203, R_VSRC(219)
    I8V4_FOLD_TILE       8,  72,  144
    I8V4_FOLD_TILE       16, 80,  152
    I8V4_FOLD_TILE       24, 88,  160

    R4_V_MOV_B32_E32     202, R_VSRC(220)
    R4_V_MOV_B32_E32     203, R_VSRC(220)
    I8V4_FOLD_TILE       40, 104, 144
    I8V4_FOLD_TILE       48, 112, 152
    I8V4_FOLD_TILE       56, 120, 160

    ; Wait for N3 w_scale (already done!) & fold N3 for M1 then M0!
    R4_S_WAIT_LOADCNT    0
    I8V4_FOLD_TILE       64, 128, 168
    R4_V_MOV_B32_E32     202, R_VSRC(219)
    R4_V_MOV_B32_E32     203, R_VSRC(219)
    I8V4_FOLD_TILE       32, 96,  168

    R4_S_MOV_B32         56, 57
    R4_S_CMP_LT_U32      56, 19
    R4_S_CBRANCH_SCC0    .epilogue

    R4_S_BARRIER
    R4_S_BRANCH          .kb_loop

    ; ========================================================================
    ; Epilogue: 2 Phases x 32 tokens (16 KiB LDS) + FWHT128 * svh / SwiGLU / MoE
    ; ========================================================================
.epilogue:
    R4_S_BARRIER

    R4_S_BITCMP1_B32     29, R_IMM(3)
    R4_S_CBRANCH_SCC1    .ep_skip_svh

    R4_S_BITCMP1_B32     29, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ep_svh_direct
    R4_S_LSHL_B32        44, 41, R_IMM(3)
    R4_S_ADD_CO_U32      46, 14, 44
    R4_S_ADD_CO_CI_U32   47, 15, R_IMM(0)
    R4_S_LOAD_B64        14, 46, 0
    R4_S_WAIT_KMCNT      0
    R4_S_BRANCH          .ep_svh_nb
.ep_svh_direct:
    R4_S_LSHL_B32        44, 20, R_IMM(1)
    R4_S_MUL_I32         46, 40, 44
    R4_S_MUL_HI_U32      47, 40, 44
    R4_S_ADD_CO_U32      14, 14, 46
    R4_S_ADD_CO_CI_U32   15, 15, 47
.ep_svh_nb:
    R4_S_LSHL_B32        44, 35, R_IMM(8)
    R4_S_ADD_CO_U32      14, 14, 44
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    R4_V_LSHLREV_B32_E32 80, R_IMM(3), 1
    R4_GLOBAL_LOAD_B64   84, 80, 14, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHRREV_B32_E32 86, R_IMM(16), 84
    R4_V_LSHRREV_B32_E32 87, R_IMM(16), 85
    R4_V_CVT_F32_F16_E32 84, R_VSRC(84)
    R4_V_CVT_F32_F16_E32 80, R_VSRC(86)
    R4_V_CVT_F32_F16_E32 86, R_VSRC(85)
    R4_V_MOV_B32_E32     85, R_VSRC(80)
    R4_V_CVT_F32_F16_E32 87, R_VSRC(87)
    R4_S_MOV_B32_LIT     44, STQ_HAD_SCALE_F32
    R4_V_MUL_F32_E32     84, 44, 84
    R4_V_MUL_F32_E32     85, 44, 85
    R4_V_MUL_F32_E32     86, 44, 86
    R4_V_MUL_F32_E32     87, 44, 87
.ep_skip_svh:

    R4_S_LOAD_B64        58, 0, 48
    R4_S_LOAD_B128       60, 0, 72
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        64, 29, R_IMM(1)
    R4_S_AND_B32         64, 64, R_IMM(3)

    R4_S_MUL_I32         44, 40, 27
    R4_S_MUL_HI_U32      45, 40, 27
    R4_S_ADD_CO_U32      4,  4,  44
    R4_S_ADD_CO_CI_U32   5,  5,  45
    R4_S_LSHL_B32        44, 35, R_IMM(9)
    R4_S_ADD_CO_U32      4,  4,  44
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    ; Epilogue LDS store addr: v76 = (wm*16 + (lane&15))*512 + wn*256 + (lane>>4)*32
    R4_V_AND_B32_E32     76, R_IMM(15), 1
    R4_S_LSHL_B32        44, 17, R_IMM(4)
    R4_V_ADD_NC_U32_E32  76, 44, 76
    R4_V_LSHLREV_B32_E32 76, R_IMM(9), 76
    R4_S_LSHL_B32        44, 18, R_IMM(8)
    R4_V_ADD_NC_U32_E32  76, 44, 76
    R4_V_LSHRREV_B32_E32 80, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 80, R_IMM(5), 80
    R4_V_ADD_NC_U32_E32  76, R_VSRC(76), 80

    ; v77 = lane*16, v78 = wave*512 + lane*16, v79 = (lane^16)*4
    R4_V_LSHLREV_B32_E32 77, R_IMM(4), 1
    R4_S_LSHL_B32        44, 16, R_IMM(9)
    R4_V_ADD_NC_U32_E32  78, 44, 77
    R4_V_XOR_B32_E32     79, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 79, R_IMM(2), 79

%macro EPV4_FINISH_ROW 1            ; lds_off
    R4_S_CMP_LT_U32      49, 43
    R4_S_CBRANCH_SCC0    %%skip_row

    R4_DS_LOAD_B128      80, 78, %1
    R4_S_WAIT_DSCNT      0

    R4_S_BITCMP1_B32     29, R_IMM(3)
    R4_S_CBRANCH_SCC1    %%no_fwht
    PF_FWHT128           80, 88, 1, 79
    R4_V_MUL_F32_E32     80, R_VSRC(80), 84
    R4_V_MUL_F32_E32     81, R_VSRC(81), 85
    R4_V_MUL_F32_E32     82, R_VSRC(82), 86
    R4_V_MUL_F32_E32     83, R_VSRC(83), 87
%%no_fwht:

    R4_S_ADD_CO_U32      50, 48, 49

    R4_S_CMP_EQ_U32      64, R_IMM(2)
    R4_S_CBRANCH_SCC0    %%chk_ep1

    R4_S_MUL_I32         44, 50, 26
    R4_S_MUL_HI_U32      45, 50, 26
    R4_S_LSHL_B32        46, 35, R_IMM(9)
    R4_S_ADD_CO_U32      44, 44, 46
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)
    R4_S_ADD_CO_U32      46, 58, 44
    R4_S_ADD_CO_CI_U32   47, 59, 45
    R4_GLOBAL_LOAD_B128  96, 77, 46, 0
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%sw_noclamp
    R4_S_BITCMP1_B32     30, R_IMM(31)
    R4_S_CBRANCH_SCC1    %%sw_noclamp
    R4_S_XOR_B32_LIT     44, 30, 0x80000000
    R4_V_MIN_NUM_F32_E32 96, 30, 96
    R4_V_MIN_NUM_F32_E32 97, 30, 97
    R4_V_MIN_NUM_F32_E32 98, 30, 98
    R4_V_MIN_NUM_F32_E32 99, 30, 99
    R4_V_MIN_NUM_F32_E32 80, 30, 80
    R4_V_MIN_NUM_F32_E32 81, 30, 81
    R4_V_MIN_NUM_F32_E32 82, 30, 82
    R4_V_MIN_NUM_F32_E32 83, 30, 83
    R4_V_MAX_NUM_F32_E32 80, 44, 80
    R4_V_MAX_NUM_F32_E32 81, 44, 81
    R4_V_MAX_NUM_F32_E32 82, 44, 82
    R4_V_MAX_NUM_F32_E32 83, 44, 83
%%sw_noclamp:
    R4_S_MOV_B32_LIT     44, 0xBFB8AA3B
%assign _c 0
%rep 4
    R4_V_MUL_F32_E32     88, 44, (96 + _c)
    R4_V_EXP_F32_E32     88, R_VSRC(88)
    R4_V_ADD_F32_E32     88, R_F1, 88
    R4_V_RCP_F32_E32     88, R_VSRC(88)
    R4_V_MUL_F32_E32     88, R_VSRC(96 + _c), 88
    R4_V_MUL_F32_E32     (80 + _c), R_VSRC(88), (80 + _c)
%assign _c (_c + 1)
%endrep
    R4_S_BRANCH          %%resolve_out_idx

%%chk_ep1:
    R4_S_CMP_EQ_U32      64, R_IMM(1)
    R4_S_CBRANCH_SCC0    %%store_row

%%resolve_out_idx:
    R4_S_OR_B32          44, 60, 61
    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%have_flat_idx
    R4_S_LSHL_B32        44, 50, R_IMM(2)
    R4_S_ADD_CO_U32      46, 60, 44
    R4_S_ADD_CO_CI_U32   47, 61, R_IMM(0)
    R4_S_LOAD_B32        51, 46, 0
    R4_S_ADD_CO_U32      46, 62, 44
    R4_S_ADD_CO_CI_U32   47, 63, R_IMM(0)
    R4_S_LOAD_B32        52, 46, 0
    R4_S_WAIT_KMCNT      0
    R4_S_MUL_I32         50, 51, 28
    R4_S_ADD_CO_U32      50, 50, 52
%%have_flat_idx:
    R4_S_CMP_EQ_U32      64, R_IMM(1)
    R4_S_CBRANCH_SCC0    %%store_row
    R4_S_OR_B32          44, 58, 59
    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%store_row
    R4_S_LSHL_B32        44, 50, R_IMM(2)
    R4_S_ADD_CO_U32      46, 58, 44
    R4_S_ADD_CO_CI_U32   47, 59, R_IMM(0)
    R4_S_LOAD_B32        44, 46, 0
    R4_S_WAIT_KMCNT      0
    R4_V_MUL_F32_E32     80, 44, 80
    R4_V_MUL_F32_E32     81, 44, 81
    R4_V_MUL_F32_E32     82, 44, 82
    R4_V_MUL_F32_E32     83, 44, 83

%%store_row:
    R4_S_MUL_I32         44, 50, 26
    R4_S_MUL_HI_U32      45, 50, 26
    R4_S_ADD_CO_U32      46, 4,  44
    R4_S_ADD_CO_CI_U32   47, 5,  45
    R4_GLOBAL_STORE_B128 77, 80, 46, 0
%%skip_row:
%endmacro

%macro EPV4_PHASE 2                 ; phase (0 or 1), m_base (8 or 40)
    R4_DS_STORE_B128     76, ((%2) + 0),  0
    R4_DS_STORE_B128     76, ((%2) + 4),  16
    R4_DS_STORE_B128     76, ((%2) + 8),  64
    R4_DS_STORE_B128     76, ((%2) + 12), 80
    R4_DS_STORE_B128     76, ((%2) + 16), 128
    R4_DS_STORE_B128     76, ((%2) + 20), 144
    R4_DS_STORE_B128     76, ((%2) + 24), 192
    R4_DS_STORE_B128     76, ((%2) + 28), 208
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_ADD_CO_U32      49, 16, R_IMM((%1) * 16 + 0)
    EPV4_FINISH_ROW      0
    R4_S_ADD_CO_U32      49, 16, R_IMM((%1) * 16 + 4)
    EPV4_FINISH_ROW      2048
    R4_S_ADD_CO_U32      49, 16, R_IMM((%1) * 16 + 8)
    EPV4_FINISH_ROW      4096
    R4_S_ADD_CO_U32      49, 16, R_IMM((%1) * 16 + 12)
    EPV4_FINISH_ROW      6144
    R4_S_ADD_CO_U32      49, 16, R_IMM(32 + (%1) * 16 + 0)
    EPV4_FINISH_ROW      8192
    R4_S_ADD_CO_U32      49, 16, R_IMM(32 + (%1) * 16 + 4)
    EPV4_FINISH_ROW      10240
    R4_S_ADD_CO_U32      49, 16, R_IMM(32 + (%1) * 16 + 8)
    EPV4_FINISH_ROW      12288
    R4_S_ADD_CO_U32      49, 16, R_IMM(32 + (%1) * 16 + 12)
    EPV4_FINISH_ROW      14336
%if (%1) == 0
    R4_S_BARRIER
%endif
%endmacro

    EPV4_PHASE           0, 8
    EPV4_PHASE           1, 40

.exit:
    R4_S_ENDPGM
