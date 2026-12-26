; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_stq_pair1_wmma_moe_gu.asm - RDNA4 (gfx1201) FP16 WMMA Batched Deduplicated
; STQ PAIR1 MoE Gate + Up + Clamped SwiGLU (cnt = 1..64, n in [24..64])
;
; Shape-optimized 8-wave WG (block_x=256, 16384 B LDS, 128 VGPRs):
;   - 1 WG per (unique_expert u, 128-col output block nb).
;   - Gathers cnt active tokens via tok_list[off..off+cnt-1], applies on-the-fly
;     H128(x * suh) -> XOR-swizzled 16 KiB LDS X_h[cnt_pad16, 128].
;   - Streams gate & up trellis ONCE per chunk, decodes PAIR1 + x4096 in regs,
;     transposes directly to WMMA fragment, executes 1..4 M-tile FP16 WMMAs.
;   - Keeps Pass 0 SiLU(min(gate, L)) in v[96:127] (zero global round-trip!),
;     writes deterministic exp_mid_f32[(tok * topk + slot) * N + nb*128].
;
; Kernarg (144B):
;   +0x00: u64 out_f32          (f32[B, topk, N])
;   +0x08: u64 x_f32            (f32[B, K], unrotated)
;   +0x10: u64 gate_ptrs        (u64[U_max]; 0 = skip)
;   +0x18: u64 up_ptrs          (u64[U_max])
;   +0x20: u64 gate_suh_ptrs    (u64[U_max])
;   +0x28: u64 gate_svh_ptrs    (u64[U_max])
;   +0x30: u64 up_suh_ptrs      (u64[U_max])
;   +0x38: u64 up_svh_ptrs      (u64[U_max])
;   +0x40: u64 gate_n           (u32[U_max])
;   +0x48: u64 up_n             (u32[U_max])
;   +0x50: u64 uniq_cnt         (u32[U_max], 0..64)
;   +0x58: u64 uniq_off         (u32[U_max])
;   +0x60: u64 tok_list         (u32[B*topk])
;   +0x68: u64 slot_list        (u32[B*topk])
;   +0x70: u64 pair1_table      (21x 16B: {mult, (32-rot)&31, mask0, mask1})
;   +0x78: u32 K                (multiple of 128; 5120)
;   +0x7C: u32 N                (multiple of 128; 2304)
;   +0x80: u32 topk             (6)
;   +0x84: u32 flags            (bit 0: 0=pack,1=pm; bits 2:1: 0=w16,1=w18,2=w16_18)
;   +0x88: f32 swiglu_limit     (0.0f = off; 10.0f clamps gate<=L, up in [-L,L])
;   +0x8C: u32 reserved
;
; Launch: block_x = 256, grid_x = (n_uniq * (N/128)) * 256, lds_bytes = 16384
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "stq_tables.inc"
%include "dsv41_pf_isa.inc"

RDNA4_KERNEL_DESC 256, 144, 16384, 128, 0, 0x80
times (256 - 64) db 0

; Decode 4 PAIR1 pairs from (v72=hi32, v73=lo32) -> x4096 scaled fp16x2 in v66..v69.
; Uses: s64=mult_lo16, s65=mult_hi16, s33=rshift, s34=mask0, s35=mask1, s36=win_mask,
;       s37..s39=sh1/3/5, v80=PERM_LO, v81=PERM_HI, v82=4096x2. Clobbers: v70..v75.
%macro PAIR1_DEC_4_SCALED 0
    R4_V_ALIGNBIT_B32    66, R_VSRC(72), R_VSRC(73), 37
    R4_V_ALIGNBIT_B32    67, R_VSRC(72), R_VSRC(73), 38
    R4_V_LSHRREV_B32_E32 68, 39, 73
    R4_V_AND_B32_E32     66, 36, 66
    R4_V_AND_B32_E32     67, 36, 67
    R4_V_AND_B32_E32     68, 36, 68
    R4_V_AND_B32_E32     69, 36, 73
    R4_V_MUL_U32_U24_E32 70, 65, 66
    R4_V_MUL_U32_U24_E32 71, 65, 67
    R4_V_MUL_U32_U24_E32 72, 65, 68
    R4_V_MUL_U32_U24_E32 73, 65, 69
    R4_V_MUL_U32_U24_E32 66, 64, 66
    R4_V_MUL_U32_U24_E32 67, 64, 67
    R4_V_MUL_U32_U24_E32 68, 64, 68
    R4_V_MUL_U32_U24_E32 69, 64, 69
    R4_V_LSHL_ADD_U32    66, R_VSRC(70), R_IMM(16), R_VSRC(66)
    R4_V_LSHL_ADD_U32    67, R_VSRC(71), R_IMM(16), R_VSRC(67)
    R4_V_LSHL_ADD_U32    68, R_VSRC(72), R_IMM(16), R_VSRC(68)
    R4_V_LSHL_ADD_U32    69, R_VSRC(73), R_IMM(16), R_VSRC(69)
    R4_V_ALIGNBIT_B32    70, R_VSRC(66), R_VSRC(66), 33
    R4_V_ALIGNBIT_B32    71, R_VSRC(67), R_VSRC(67), 33
    R4_V_ALIGNBIT_B32    72, R_VSRC(68), R_VSRC(68), 33
    R4_V_ALIGNBIT_B32    73, R_VSRC(69), R_VSRC(69), 33
    R4_V_AND_B32_E32     66, 34, 66
    R4_V_AND_B32_E32     67, 34, 67
    R4_V_AND_B32_E32     68, 34, 68
    R4_V_AND_B32_E32     69, 34, 69
    R4_V_AND_B32_E32     70, 35, 70
    R4_V_AND_B32_E32     71, 35, 71
    R4_V_AND_B32_E32     72, 35, 72
    R4_V_AND_B32_E32     73, 35, 73
    R4_V_ADD_F16_LO_E32  66, 66
    R4_V_ADD_F16_LO_E32  67, 67
    R4_V_ADD_F16_LO_E32  68, 68
    R4_V_ADD_F16_LO_E32  69, 69
    R4_V_ADD_F16_HI_E32  66, 70
    R4_V_ADD_F16_HI_E32  67, 71
    R4_V_ADD_F16_HI_E32  68, 72
    R4_V_ADD_F16_HI_E32  69, 73
    ; x4096 BEFORE WMMA so matrix unit never sees subnormals
    PF_V_PK_MUL_F16      66, R_VSRC(66), R_VSRC(82)
    PF_V_PK_MUL_F16      67, R_VSRC(67), R_VSRC(82)
    PF_V_PK_MUL_F16      68, R_VSRC(68), R_VSRC(82)
    PF_V_PK_MUL_F16      69, R_VSRC(69), R_VSRC(82)
%endmacro

; Fast bit-exact PAIR1 4-pair decode for n <= 32 & w16, UNSCALED (DOT2 path, True16 v_add_f16)
%macro PAIR1_DEC_4_LO32_UNSCALED 0
    R4_V_BFE_U32         66, R_VSRC(73), 37, R_IMM(16)
    R4_V_BFE_U32         67, R_VSRC(73), 38, R_IMM(16)
    R4_V_BFE_U32         68, R_VSRC(73), 39, R_IMM(16)
    R4_V_AND_B32_E32     69, 36, 73
    R4_V_MUL_U32_U24_E32 70, 65, 66
    R4_V_MUL_U32_U24_E32 71, 65, 67
    R4_V_MUL_U32_U24_E32 72, 65, 68
    R4_V_MUL_U32_U24_E32 73, 65, 69
    R4_V_MUL_U32_U24_E32 66, 64, 66
    R4_V_MUL_U32_U24_E32 67, 64, 67
    R4_V_MUL_U32_U24_E32 68, 64, 68
    R4_V_MUL_U32_U24_E32 69, 64, 69
    R4_V_LSHL_ADD_U32    66, R_VSRC(70), R_IMM(16), R_VSRC(66)
    R4_V_LSHL_ADD_U32    67, R_VSRC(71), R_IMM(16), R_VSRC(67)
    R4_V_LSHL_ADD_U32    68, R_VSRC(72), R_IMM(16), R_VSRC(68)
    R4_V_LSHL_ADD_U32    69, R_VSRC(73), R_IMM(16), R_VSRC(69)
    R4_V_ALIGNBIT_B32    70, R_VSRC(66), R_VSRC(66), 33
    R4_V_ALIGNBIT_B32    71, R_VSRC(67), R_VSRC(67), 33
    R4_V_ALIGNBIT_B32    72, R_VSRC(68), R_VSRC(68), 33
    R4_V_ALIGNBIT_B32    73, R_VSRC(69), R_VSRC(69), 33
    R4_V_AND_B32_E32     66, 34, 66
    R4_V_AND_B32_E32     67, 34, 67
    R4_V_AND_B32_E32     68, 34, 68
    R4_V_AND_B32_E32     69, 34, 69
    R4_V_AND_B32_E32     70, 35, 70
    R4_V_AND_B32_E32     71, 35, 71
    R4_V_AND_B32_E32     72, 35, 72
    R4_V_AND_B32_E32     73, 35, 73
    R4_V_ADD_F16_LO_E32  66, 66
    R4_V_ADD_F16_LO_E32  67, 67
    R4_V_ADD_F16_LO_E32  68, 68
    R4_V_ADD_F16_LO_E32  69, 69
    R4_V_ADD_F16_HI_E32  66, 70
    R4_V_ADD_F16_HI_E32  67, 71
    R4_V_ADD_F16_HI_E32  68, 72
    R4_V_ADD_F16_HI_E32  69, 73
%endmacro

%macro PAIR1_DEC_4_LO32_SCALED 0
    PAIR1_DEC_4_LO32_UNSCALED
    PF_V_PK_MUL_F16      66, R_VSRC(66), R_VSRC(82)
    PF_V_PK_MUL_F16      67, R_VSRC(67), R_VSRC(82)
    PF_V_PK_MUL_F16      68, R_VSRC(68), R_VSRC(82)
    PF_V_PK_MUL_F16      69, R_VSRC(69), R_VSRC(82)
%endmacro

; Dual-tile DOT2 consume for cnt <= 8 on RDNA4 (v66..v69 = weights, v40..v55 = X_h, v8..v23 = acc)
%macro PAIR1_DOT2_LD_X 2            ; n_toks, kt_off
    R4_DS_LOAD_B32       40, 79, ((%2) + 0)
    R4_DS_LOAD_B32       41, 79, ((%2) + 16)
%if (%1) >= 2
    R4_DS_LOAD_B32       42, 79, ((%2) + 256)
    R4_DS_LOAD_B32       43, 79, ((%2) + 272)
%endif
%if (%1) >= 4
    R4_DS_LOAD_B32       44, 79, ((%2) + 512)
    R4_DS_LOAD_B32       45, 79, ((%2) + 528)
    R4_DS_LOAD_B32       46, 79, ((%2) + 768)
    R4_DS_LOAD_B32       47, 79, ((%2) + 784)
%endif
%if (%1) >= 8
    R4_DS_LOAD_B32       48, 79, ((%2) + 1024)
    R4_DS_LOAD_B32       49, 79, ((%2) + 1040)
    R4_DS_LOAD_B32       50, 79, ((%2) + 1280)
    R4_DS_LOAD_B32       51, 79, ((%2) + 1296)
    R4_DS_LOAD_B32       52, 79, ((%2) + 1536)
    R4_DS_LOAD_B32       53, 79, ((%2) + 1552)
    R4_DS_LOAD_B32       54, 79, ((%2) + 1792)
    R4_DS_LOAD_B32       55, 79, ((%2) + 1808)
%endif
%endmacro

%macro PAIR1_DOT2_ACC 1             ; n_toks
%assign _t 0
%rep (%1)
    R4_V_DUAL_DOT2ACC_F32_F16 (8 + 2*_t), 66, (40 + 2*_t), (9 + 2*_t), 69, (41 + 2*_t)
    R4_V_DUAL_DOT2ACC_F32_F16 (8 + 2*_t), 67, (41 + 2*_t), (9 + 2*_t), 68, (40 + 2*_t)
%assign _t (_t + 1)
%endrep
%endmacro

%macro PAIR1_DOT2_2T 5              ; n_toks, wait_cnt, do_pf, v_tw, kt_off
    R4_S_WAIT_LOADCNT    %2
    R4_DS_BPERMUTE_B32   70, 3, %4
    R4_DS_BPERMUTE_B32   71, 4, %4
    R4_DS_BPERMUTE_B32   61, 5, %4
    R4_DS_BPERMUTE_B32   62, 0, %4
    PAIR1_DOT2_LD_X      %1, %5
    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    R4_GLOBAL_LOAD_B32   %4, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 66
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endif
    R4_V_ALIGNBIT_B32    73, R_VSRC(71), R_VSRC(70), R_VSRC(6)
    PAIR1_DEC_4_LO32_UNSCALED
    PAIR1_DOT2_ACC       %1

    PAIR1_DOT2_LD_X      %1, ((%5) + 32)
    R4_V_ALIGNBIT_B32    73, R_VSRC(62), R_VSRC(61), R_VSRC(6)
    PAIR1_DEC_4_LO32_UNSCALED
    R4_S_WAIT_DSCNT      0
    PAIR1_DOT2_ACC       %1
%endmacro

%macro PAIR1_DOT2_RUN_LOOP 2        ; n_toks, lbl
.dot2_inner_%2:
    R4_S_CMP_LT_U32      R_IMM(1), 47
    R4_S_CBRANCH_SCC0    .dot2_tail_%2
    PAIR1_DOT2_2T        %1, 3, 1, 7,  0
    PAIR1_DOT2_2T        %1, 3, 1, 83, 64
    PAIR1_DOT2_2T        %1, 3, 1, 84, 128
    PAIR1_DOT2_2T        %1, 3, 1, 90, 192
    R4_V_ADD_NC_U32_E32  79, 44, 79
    R4_S_SUB_CO_U32      47, 47, R_IMM(1)
    R4_S_BRANCH          .dot2_inner_%2
.dot2_tail_%2:
    PAIR1_DOT2_2T        %1, 3, 0, 7,  0
    PAIR1_DOT2_2T        %1, 2, 0, 83, 64
    PAIR1_DOT2_2T        %1, 1, 0, 84, 128
    PAIR1_DOT2_2T        %1, 0, 0, 90, 192
    R4_S_BRANCH          .dot2_sb_next
%endmacro

; One PAIR1 K-tile (kt_idx = 0..7): 4-deep prefetch (v7, v83, v84, v90) + decode + WMMAs.
%macro PAIR1_WMMA_KTILE 2           ; kt_idx (0..7), v_tw
    %assign _xrd  (52 + ((%1) & 3))
    %assign _xoff (((%1) >> 2) * 128)
%if (%1) < 5
    R4_S_WAIT_LOADCNT    3
%elif (%1) == 5
    R4_S_WAIT_LOADCNT    2
%elif (%1) == 6
    R4_S_WAIT_LOADCNT    1
%else
    R4_S_WAIT_LOADCNT    0
%endif
    R4_DS_BPERMUTE_B32   70, 3, %2                  ; w_last
    R4_DS_BPERMUTE_B32   71, 4, %2                  ; w_prev
    R4_DS_BPERMUTE_B32   72, 5, %2                  ; w_prev2
    R4_S_WAIT_DSCNT      0

%if (%1) < 4
    R4_GLOBAL_LOAD_B32   %2, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endif

    R4_V_ALIGNBIT_B32    73, R_VSRC(71), R_VSRC(70), R_VSRC(6)  ; lo32
    R4_V_ALIGNBIT_B32    72, R_VSRC(72), R_VSRC(71), R_VSRC(6)  ; hi32
    PAIR1_DEC_4_SCALED

    ; Prefetch M-tile 0 X_frag while W-transpose bpermutes execute!
    R4_DS_LOAD_B128      44, _xrd, (_xoff + 0)
    STQ_W_TRANSPOSE_G12  40, 66, 67, 68, 69, 70, 56, 62, 63

    R4_S_CMP_LT_U32      R_IMM(1), 49               ; m_tiles > 1?
    R4_S_CBRANCH_SCC0    %%mt0_only

    R4_DS_LOAD_B128      48, _xrd, (_xoff + 4096)
    R4_V_WMMA_F32_16X16X16_F16 8,  R_VSRC(40), R_VSRC(44), R_VSRC(8)
    R4_S_WAIT_DSCNT      0

    R4_S_CMP_LT_U32      R_IMM(2), 49               ; m_tiles > 2?
    R4_S_CBRANCH_SCC0    %%mt1_last

    R4_DS_LOAD_B128      44, _xrd, (_xoff + 8192)
    R4_V_WMMA_F32_16X16X16_F16 16, R_VSRC(40), R_VSRC(48), R_VSRC(16)
    R4_S_WAIT_DSCNT      0

    R4_S_CMP_LT_U32      R_IMM(3), 49               ; m_tiles > 3?
    R4_S_CBRANCH_SCC0    %%mt2_last

    R4_DS_LOAD_B128      48, _xrd, (_xoff + 12288)
    R4_V_WMMA_F32_16X16X16_F16 24, R_VSRC(40), R_VSRC(44), R_VSRC(24)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_F32_16X16X16_F16 32, R_VSRC(40), R_VSRC(48), R_VSRC(32)
    R4_S_BRANCH          %%kt_done

%%mt0_only:
    R4_V_WMMA_F32_16X16X16_F16 8,  R_VSRC(40), R_VSRC(44), R_VSRC(8)
    R4_S_BRANCH          %%kt_done
%%mt1_last:
    R4_V_WMMA_F32_16X16X16_F16 16, R_VSRC(40), R_VSRC(48), R_VSRC(16)
    R4_S_BRANCH          %%kt_done
%%mt2_last:
    R4_V_WMMA_F32_16X16X16_F16 24, R_VSRC(40), R_VSRC(44), R_VSRC(24)
%%kt_done:
%endmacro

    ; ========================================================================
    ; Load geometry & worklist entry for expert u
    ; ========================================================================
    R4_S_MOV_B32         2,  S_TTMP9                ; tgid = u * (N/128) + nb
    R4_S_LOAD_B128       44, 0, 120                 ; s44=K, s45=N, s46=topk, s47=flags (Note: 120=0x78)
    R4_S_LOAD_B128       4,  0, 80                  ; s[4:5]=uniq_cnt, s[6:7]=uniq_off
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         18, 44                     ; s18 = K
    R4_S_MOV_B32         19, 45                     ; s19 = N
    R4_S_MOV_B32         30, 46                     ; s30 = topk
    R4_S_MOV_B32         31, 47                     ; s31 = flags

    ; Decode u (s3) = tgid / (N/128), nb (s15) = tgid % (N/128)
    R4_S_LSHR_B32        21, 19, R_IMM(7)
    R4_S_MOV_B32         3,  R_IMM(0)
    R4_S_MOV_B32         15, 2
.div_u:
    R4_S_CMP_LT_U32      15, 21
    R4_S_CBRANCH_SCC1    .div_u_done
    R4_S_SUB_CO_U32      15, 15, 21
    R4_S_ADD_CO_U32      3,  3,  R_IMM(1)
    R4_S_BRANCH          .div_u
.div_u_done:

    ; Fetch cnt = uniq_cnt[u] (s13), off = uniq_off[u] (s14)
    R4_S_LSHL_B32        21, 3, R_IMM(2)
    R4_S_ADD_CO_U32      4,  4, 21
    R4_S_ADD_CO_CI_U32   5,  5, R_IMM(0)
    R4_S_ADD_CO_U32      6,  6, 21
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_LOAD_B32        13, 4, 0                   ; s13 = cnt (0..64)
    R4_S_LOAD_B32        14, 6, 0                   ; s14 = off
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    ; m_tiles (s49) = (cnt + 15) >> 4 (1..4); cnt_pad16 (s50) = m_tiles << 4 (16..64)
    R4_S_ADD_CO_U32      49, 13, R_IMM(15)
    R4_S_LSHR_B32        49, 49, R_IMM(4)
    R4_S_LSHL_B32        50, 49, R_IMM(4)

    ; Lane & wave geometry
    R4_V_AND_B32_E32     1,  R_IMM(31), 0           ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 70, R_IMM(5),  0
    R4_V_READFIRSTLANE_B32 16, 70                   ; s16 = wave (0..7)
    R4_S_LSHR_B32        17, 18, R_IMM(7)           ; s17 = K_blocks = K / 128

    ; Static lane offsets & permute addresses
    R4_V_LSHLREV_B32_E32 59, R_IMM(4), 1            ; v59 = lane * 16
    R4_V_LSHLREV_B32_E32 60, R_IMM(3), 1            ; v60 = lane * 8
    R4_V_XOR_B32_E32     57, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 57, R_IMM(2), 57           ; v57 = (lane ^ 16) * 4

    ; v56 = v_perm_w = (4*(lane&7) + 2*(lane>>4) + ((lane>>3)&1)) * 4
    R4_V_AND_B32_E32     56, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 56, R_IMM(2), 56
    R4_V_LSHRREV_B32_E32 70, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 70, R_IMM(1), 70
    R4_V_ADD_NC_U32_E32  56, R_VSRC(56), 70
    R4_V_LSHRREV_B32_E32 70, R_IMM(3), 1
    R4_V_AND_B32_E32     70, R_IMM(1), 70
    R4_V_ADD_NC_U32_E32  56, R_VSRC(56), 70
    R4_V_LSHLREV_B32_E32 56, R_IMM(2), 56

    ; Precompute 4 XOR-swizzled LDS read addresses v52..v55 for kt = 0..3 (+128 for kt = 4..7):
    ;   v_xrd[k] = (lane&15)*256 + (((k*2 + (lane>>4)) ^ (lane&7)) * 16)
    R4_V_AND_B32_E32     70, R_IMM(15), 1
    R4_V_LSHLREV_B32_E32 70, R_IMM(8), 70           ; tok16 * 256
    R4_V_AND_B32_E32     71, R_IMM(7), 1            ; tok16 & 7
    R4_V_LSHRREV_B32_E32 72, R_IMM(4), 1            ; half
%assign _k 0
%rep 4
    R4_V_ADD_NC_U32_E32  (52 + _k), R_IMM(_k * 2), 72
    R4_V_XOR_B32_E32     (52 + _k), R_VSRC(52 + _k), 71
    R4_V_LSHLREV_B32_E32 (52 + _k), R_IMM(4), (52 + _k)
    R4_V_ADD_NC_U32_E32  (52 + _k), R_VSRC(70), (52 + _k)
%assign _k (_k + 1)
%endrep

    ; Epilogue LDS store address: v58 = (lane&15)*512 + wave*64 + (lane>>4)*32
    R4_V_AND_B32_E32     58, R_IMM(15), 1
    R4_V_LSHLREV_B32_E32 58, R_IMM(9), 58
    R4_S_LSHL_B32        21, 16, R_IMM(6)
    R4_V_ADD_NC_U32_E32  58, 21, 58
    R4_V_LSHLREV_B32_E32 70, R_IMM(5), 72
    R4_V_ADD_NC_U32_E32  58, R_VSRC(58), 70

    ; Static constants
    R4_V_MOV_B32_LIT     80, STQ_PERM_LO
    R4_V_MOV_B32_LIT     81, STQ_PERM_HI
    R4_V_MOV_B32_LIT     82, STQ_SCALE_PK_F16
    R4_S_MOV_B32_LIT     62, 0xAAAAAAAA
    R4_S_MOV_B32_LIT     63, 0xCCCCCCCC
    R4_S_MOV_B32_LIT     23, STQ_HAD_SCALE_F32
    R4_S_MOV_B32_LIT     28, 256
    R4_S_MOV_B32_LIT     29, 512

    ; Precompute tok_list + off*4 in s[52:53] and slot_list + off*4 in s[54:55]
    R4_S_LOAD_B128       52, 0, 96                  ; s[52:53]=tok_list, s[54:55]=slot_list
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        21, 14, R_IMM(2)
    R4_S_ADD_CO_U32      52, 52, 21
    R4_S_ADD_CO_CI_U32   53, 53, R_IMM(0)
    R4_S_ADD_CO_U32      54, 54, 21
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)

    R4_S_MOV_B32         20, R_IMM(0)               ; s20 = pass (0=gate, 1=up)

    ; ========================================================================
    ; Shared 2-Pass Loop: Pass 0 = gate (-> v96..v127), Pass 1 = up -> store
    ; ========================================================================
.pass_start:
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_up_ptrs

    R4_S_LOAD_B64        4,  0, 16                  ; gate_ptrs
    R4_S_LOAD_B64        8,  0, 32                  ; gate_suh_ptrs
    R4_S_LOAD_B64        42, 0, 64                  ; gate_n
    R4_S_LOAD_B64        10, 0, 8                   ; x_f32
    R4_S_BRANCH          .deref_ptrs

.load_up_ptrs:
    R4_S_LOAD_B64        4,  0, 24                  ; up_ptrs
    R4_S_LOAD_B64        8,  0, 48                  ; up_suh_ptrs
    R4_S_LOAD_B64        42, 0, 72                  ; up_n
    R4_S_LOAD_B64        10, 0, 8                   ; x_f32

.deref_ptrs:
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 3, R_IMM(3)            ; u * 8
    R4_S_ADD_CO_U32      4,  4, 21
    R4_S_ADD_CO_CI_U32   5,  5, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, 21
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
    R4_S_LSHL_B32        21, 3, R_IMM(2)            ; u * 4
    R4_S_ADD_CO_U32      42, 42, 21
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)

    R4_S_LOAD_B64        6,  4,  0                  ; s[6:7] = trellis_va[u]
    R4_S_LOAD_B64        56, 8,  0                  ; suh_va[u]
    R4_S_LOAD_B32        40, 42, 0                  ; s40 = n (24..64)
    R4_S_LOAD_B64        58, 0,  112                ; pair1_table (+0x70)
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         8,  56
    R4_S_MOV_B32         9,  57

    R4_S_OR_B32          21, 6, 7
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    ; Lookup PAIR1 row {mult, rshift, mask0, mask1} -> s32..s35
    R4_S_SUB_CO_U32      21, 40, R_IMM(24)
    R4_S_LSHL_B32        21, 21, R_IMM(3)
    R4_S_ADD_CO_U32      4,  58, 21
    R4_S_ADD_CO_CI_U32   5,  59, R_IMM(0)
    R4_S_LOAD_B128       32, 4,  0
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     64, 0xFFFF
    R4_S_AND_B32         64, 32, 64                 ; s64 = mult_lo16
    R4_S_LSHR_B32        65, 32, R_IMM(16)          ; s65 = mult_hi16

    ; win_mask (s36) from flags[2:1]
    R4_S_MOV_B32_LIT     36, STQ_WIN_W16_MASK
    R4_S_LSHR_B32        21, 31, R_IMM(1)
    R4_S_AND_B32         21, 21, R_IMM(3)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .win_done
    R4_S_CMP_EQ_U32      21, R_IMM(1)
    R4_S_CBRANCH_SCC1    .win_18
    R4_S_CMP_GE_U32      40, R_IMM(48)
    R4_S_CBRANCH_SCC0    .win_done
.win_18:
    R4_S_MOV_B32_LIT     36, STQ_WIN_W18_MASK
.win_done:

    ; W = n >> 1, shifts sh1/sh3/sh5, per-lane bpermute geometry (v2, v3, v4, v5, v6)
    R4_S_LSHR_B32        41, 40, R_IMM(1)
    R4_S_SUB_CO_U32      42, 41, R_IMM(1)
    R4_S_LSHR_B32        37, 40, R_IMM(3)
    R4_S_SUB_CO_U32      37, 41, 37                 ; sh1
    R4_S_LSHR_B32        38, 40, R_IMM(2)
    R4_S_SUB_CO_U32      38, 41, 38                 ; sh3
    R4_S_MUL_I32         39, 40, R_IMM(3)
    R4_S_LSHR_B32        39, 39, R_IMM(3)
    R4_S_SUB_CO_U32      39, 41, 39                 ; sh5

    R4_V_MIN_U32_E32     2,  42, 1
    R4_V_LSHLREV_B32_E32 2,  R_IMM(2), 2            ; v2 = min(lane, W-1)*4

    R4_V_MOV_B32_E32     70, 42
    R4_V_ADD_NC_U32_E32  71, R_IMM(1), 1
    R4_V_MUL_LO_U32      71, R_VSRC(71), 41         ; end
    R4_V_SUB_NC_U32_E32  6,  R_IMM(0), 71
    R4_V_AND_B32_E32     6,  R_IMM(31), 6           ; v6 = s
    R4_V_ADD_NC_U32_E32  3,  R_NEG(1), 71
    R4_V_LSHRREV_B32_E32 3,  R_IMM(5), 3            ; last
    R4_V_ADD_NC_U32_E32  4,  R_NEG(1), 3
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(4), 70          ; prev
    R4_V_ADD_NC_U32_E32  5,  R_NEG(1), 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(5), 70          ; prev2
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 3
    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 4
    R4_V_LSHLREV_B32_E32 5,  R_IMM(2), 5

    ; Trellis base offset & k_stride_bytes (s22)
    R4_S_LSHL_B32        21, 15, R_IMM(3)
    R4_S_ADD_CO_U32      21, 21, 16                 ; tn = nb*8 + wave
    R4_S_LSHL_B32        42, 40, R_IMM(1)           ; tile_bytes = n * 2
    R4_S_AND_B32         25, 31, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pm_stride

    R4_S_LSHR_B32        22, 19, R_IMM(4)           ; OT
    R4_S_MUL_I32         22, 22, 42
    R4_S_MUL_I32         25, 21, 42
    R4_S_MUL_HI_U32      43, 21, 42
    R4_S_BRANCH          .add_t_off

.pm_stride:
    R4_S_LSHL_B32        22, 42, R_IMM(1)
    R4_S_LSHR_B32        25, 21, R_IMM(1)
    R4_S_LSHR_B32        43, 18, R_IMM(3)           ; IT * 2
    R4_S_MUL_I32         25, 25, 43
    R4_S_AND_B32         43, 21, R_IMM(1)
    R4_S_OR_B32          25, 25, 43
    R4_S_MUL_HI_U32      43, 25, 42
    R4_S_MUL_I32         25, 25, 42

.add_t_off:
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  43

    ; Zero 32 FP32 accumulators v8..v39
%assign _r 8
%rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         26, R_IMM(0)               ; s26 = kb = 0 .. K/128 - 1

    ; Fast path: cnt <= 8 && n <= 32 && w16 -> 8-kb superblock DOT2 (zero transpose, zero 4096 mul!)
    R4_S_CMP_LT_U32      R_IMM(8), 13               ; 8 < cnt?
    R4_S_CBRANCH_SCC1    .kb_loop
    R4_S_CMP_LT_U32      R_IMM(32), 40              ; 32 < n?
    R4_S_CBRANCH_SCC1    .kb_loop
    R4_S_MOV_B32_LIT     25, STQ_WIN_W16_MASK
    R4_S_CMP_EQ_U32      36, 25
    R4_S_CBRANCH_SCC0    .kb_loop

    ; Dual-tile coalesced load setup: lanes 0..15 -> tile kt, lanes 16..31 -> tile kt+1
    R4_S_LSHL_B32        66, 22, R_IMM(1)           ; s66 = 2 * k_stride_bytes
    R4_S_MOV_B32_LIT     44, 2048
    R4_S_SUB_CO_U32      25, 41, R_IMM(1)           ; s25 = W - 1
    R4_V_AND_B32_E32     70, R_IMM(15), 1
    R4_V_MIN_U32_E32     2,  25, 70
    R4_V_LSHLREV_B32_E32 2,  R_IMM(2), 2
    R4_V_MOV_B32_E32     70, 22
    R4_V_MOV_B32_E32     71, R_IMM(0)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 1               ; vcc = (lane < 16)
    R4_V_CNDMASK_B32_E32 70, R_VSRC(70), 71         ; 0 if lane<16 else s22
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 70
    R4_V_ADD_NC_U32_E32  5,  R_IMM(64), 3           ; tile 1 w_last bperm
    R4_V_ADD_NC_U32_E32  0,  R_IMM(64), 4           ; tile 1 w_prev bperm
    R4_S_BRANCH          .dot2_sb_loop

    ; ========================================================================
    ; Outer K-block Loop: rotate active tokens i = wave, wave+8, ... -> 16 KiB LDS
    ; ========================================================================
.kb_loop:
    ; Load suh[kb*128 + 4*lane + 0..3] ONCE per kb -> v61..v64
    R4_GLOBAL_LOAD_B64   61, 60, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHRREV_B32_E32 63, R_IMM(16), 61
    R4_V_LSHRREV_B32_E32 64, R_IMM(16), 62
    R4_V_CVT_F32_F16_E32 61, R_VSRC(61)             ; suh0
    R4_V_CVT_F32_F16_E32 70, R_VSRC(63)             ; suh1
    R4_V_CVT_F32_F16_E32 63, R_VSRC(62)             ; suh2
    R4_V_MOV_B32_E32     62, R_VSRC(70)             ; suh1
    R4_V_CVT_F32_F16_E32 64, R_VSRC(64)             ; suh3

    ; Loop i = wave, wave + 8, ... while i < cnt_pad16 (s50)
    R4_S_MOV_B32         27, 16                     ; s27 = i
.rot_tok_lp:
    R4_S_CMP_LT_U32      27, 50
    R4_S_CBRANCH_SCC0    .rot_tok_done

    ; Compute XOR-swizzled LDS store address for row i (s27) into v85 (safe across PF_FWHT128!):
    ;   v85 = i*256 + (((lane>>1) ^ (i&7)) * 16) + ((lane&1) * 8)
    R4_S_AND_B32         25, 27, R_IMM(7)
    R4_V_LSHRREV_B32_E32 85, R_IMM(1), 1
    R4_V_XOR_B32_E32     85, 25, 85
    R4_V_LSHLREV_B32_E32 85, R_IMM(4), 85
    R4_V_AND_B32_E32     77, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 77, R_IMM(3), 77
    R4_V_ADD_NC_U32_E32  85, R_VSRC(85), 77
    R4_S_LSHL_B32        25, 27, R_IMM(8)           ; i * 256
    R4_V_ADD_NC_U32_E32  85, 25, 85

    R4_S_CMP_LT_U32      27, 13                     ; i < cnt?
    R4_S_CBRANCH_SCC0    .rot_pad_zero

    ; Load tok = tok_list[off + i]
    R4_S_LSHL_B32        25, 27, R_IMM(2)
    R4_S_ADD_CO_U32      4,  52, 25
    R4_S_ADD_CO_CI_U32   5,  53, R_IMM(0)
    R4_S_LOAD_B32        42, 4,  0                  ; s42 = tok
    R4_S_WAIT_KMCNT      0

    ; x_ptr = x_f32 + tok * K * 4 + kb * 512 (s[10:11] already advanced by kb*512!)
    R4_S_LSHL_B32        25, 18, R_IMM(2)           ; K * 4
    R4_S_MUL_I32         43, 42, 25
    R4_S_MUL_HI_U32      21, 42, 25
    R4_S_ADD_CO_U32      4,  10, 43
    R4_S_ADD_CO_CI_U32   5,  11, 21
    R4_GLOBAL_LOAD_B128  66, 59, 4, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     66, R_VSRC(61), 66
    R4_V_MUL_F32_E32     67, R_VSRC(62), 67
    R4_V_MUL_F32_E32     68, R_VSRC(63), 68
    R4_V_MUL_F32_E32     69, R_VSRC(64), 69
    PF_FWHT128           66, 70, 1, 57
    R4_V_MUL_F32_E32     66, 23, 66
    R4_V_MUL_F32_E32     67, 23, 67
    R4_V_MUL_F32_E32     68, 23, 68
    R4_V_MUL_F32_E32     69, 23, 69
    PF_PACK_RNE_F16      70, 66, 67, 72, 80
    PF_PACK_RNE_F16      71, 68, 69, 72, 80
    R4_DS_STORE_B64      85, 70, 0
    R4_S_BRANCH          .rot_tok_next

.rot_pad_zero:
    R4_V_MOV_B32_E32     70, R_IMM(0)
    R4_V_MOV_B32_E32     71, R_IMM(0)
    R4_DS_STORE_B64      85, 70, 0

.rot_tok_next:
    R4_S_ADD_CO_U32      27, 27, R_IMM(8)
    R4_S_BRANCH          .rot_tok_lp

.rot_tok_done:
    ; Prefetch first 4 trellis tiles (v7, v83, v84, v90) while syncing LDS
    R4_GLOBAL_LOAD_B32   7,  2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   83, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   84, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   90, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_ADD_CO_U32      8,  8,  28                 ; suh += 256
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 29                 ; x_f32 += 512
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; 8 unrolled PAIR1 K-tiles (kt = 0..7)
    PAIR1_WMMA_KTILE     0, 7
    PAIR1_WMMA_KTILE     1, 83
    PAIR1_WMMA_KTILE     2, 84
    PAIR1_WMMA_KTILE     3, 90
    PAIR1_WMMA_KTILE     4, 7
    PAIR1_WMMA_KTILE     5, 83
    PAIR1_WMMA_KTILE     6, 84
    PAIR1_WMMA_KTILE     7, 90

    R4_S_BARRIER
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC1    .kb_loop
    R4_S_MOV_B32         48, R_IMM(0)
    R4_S_BRANCH          .ep_load_svh

    ; ========================================================================
    ; 8-kb Superblock DOT2 Fast Path (cnt <= 8, n <= 32, w16)
    ; ========================================================================
.dot2_sb_loop:
    R4_S_ADD_CO_U32      47, 26, 16                 ; kb + wave
    R4_S_CMP_LT_U32      47, 17
    R4_S_CBRANCH_SCC0    .dot2_rot_done

    ; Load suh[kb + wave] ONCE per wave
    R4_S_LSHL_B32        25, 16, R_IMM(8)
    R4_S_ADD_CO_U32      4,  8,  25
    R4_S_ADD_CO_CI_U32   5,  9,  R_IMM(0)
    R4_GLOBAL_LOAD_B64   61, 60, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHRREV_B32_E32 63, R_IMM(16), 61
    R4_V_LSHRREV_B32_E32 64, R_IMM(16), 62
    R4_V_CVT_F32_F16_E32 61, R_VSRC(61)
    R4_V_CVT_F32_F16_E32 70, R_VSRC(63)
    R4_V_CVT_F32_F16_E32 63, R_VSRC(62)
    R4_V_MOV_B32_E32     62, R_VSRC(70)
    R4_V_CVT_F32_F16_E32 64, R_VSRC(64)

    R4_S_LSHL_B32        48, 16, R_IMM(11)          ; wave * 2048
    R4_V_ADD_NC_U32_E32  79, 48, 60                 ; wave*2048 + lane*8
    R4_S_MOV_B32         27, R_IMM(0)
.dot2_rot_lp:
    R4_S_LSHL_B32        25, 27, R_IMM(2)
    R4_S_ADD_CO_U32      4,  52, 25
    R4_S_ADD_CO_CI_U32   5,  53, R_IMM(0)
    R4_S_LOAD_B32        42, 4,  0
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        25, 18, R_IMM(2)
    R4_S_MUL_I32         43, 42, 25
    R4_S_MUL_HI_U32      21, 42, 25
    R4_S_LSHL_B32        25, 16, R_IMM(9)           ; wave * 512
    R4_S_ADD_CO_U32      43, 43, 25
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      4,  10, 43
    R4_S_ADD_CO_CI_U32   5,  11, 21
    R4_GLOBAL_LOAD_B128  66, 59, 4, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     66, R_VSRC(61), 66
    R4_V_MUL_F32_E32     67, R_VSRC(62), 67
    R4_V_MUL_F32_E32     68, R_VSRC(63), 68
    R4_V_MUL_F32_E32     69, R_VSRC(64), 69
    PF_FWHT128           66, 70, 1, 57
    R4_V_MUL_F32_E32     66, 23, 66
    R4_V_MUL_F32_E32     67, 23, 67
    R4_V_MUL_F32_E32     68, 23, 68
    R4_V_MUL_F32_E32     69, 23, 69
    PF_PACK_RNE_F16      70, 66, 67, 72, 80
    PF_PACK_RNE_F16      71, 68, 69, 72, 80
    R4_DS_STORE_B64      79, 70, 0
    R4_V_ADD_NC_U32_E32  79, 28, 79                 ; + 256
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, 13
    R4_S_CBRANCH_SCC1    .dot2_rot_lp

.dot2_rot_done:
    R4_GLOBAL_LOAD_B32   7,  2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 66
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   83, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 66
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   84, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 66
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   90, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 66
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_ADD_CO_U32      8,  8,  44                 ; suh += 2048
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_MOV_B32_LIT     25, 4096
    R4_S_ADD_CO_U32      10, 10, 25                 ; x += 4096
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_SUB_CO_U32      47, 17, 26
    PF_S_MIN_U32         47, 47, R_IMM(8)
    R4_V_AND_B32_E32     79, R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 79, R_IMM(2), 79           ; (lane & 3) * 4

    R4_S_CMP_LT_U32      R_IMM(2), 13               ; 2 < cnt?
    R4_S_CBRANCH_SCC0    .dot2_inner_t2
    R4_S_CMP_LT_U32      R_IMM(4), 13               ; 4 < cnt?
    R4_S_CBRANCH_SCC0    .dot2_inner_t4
    R4_S_BRANCH          .dot2_inner_t8

    PAIR1_DOT2_RUN_LOOP  2, t2
    PAIR1_DOT2_RUN_LOOP  4, t4
    PAIR1_DOT2_RUN_LOOP  8, t8

.dot2_sb_next:
    R4_S_BARRIER
    R4_S_ADD_CO_U32      26, 26, R_IMM(8)
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC1    .dot2_sb_loop

    ; DOT2 Epilogue: 4-lane DPP K-reduce, x4096, scatter to LDS[t*512 + col*4]
    R4_S_MOV_B32_LIT     47, 0x45800000             ; 4096.0f
%assign _t 0
%rep 8
    R4_S_CMP_LT_U32      R_IMM(_t), 13
    R4_S_CBRANCH_SCC0    .dot2_red_done
    STQ_K_RED4_2         (8 + 2*_t), (9 + 2*_t)
    R4_V_MUL_F32_E32     (8 + 2*_t), 47, (8 + 2*_t)
    R4_V_MUL_F32_E32     (9 + 2*_t), 47, (9 + 2*_t)
%assign _t (_t + 1)
%endrep
.dot2_red_done:
    R4_V_AND_B32_E32     70, R_IMM(3), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 70
    R4_S_AND_SAVEEXEC_B32 48, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .dot2_st_skip
    R4_V_LSHRREV_B32_E32 71, R_IMM(2), 1
    R4_S_LSHL_B32        25, 16, R_IMM(4)
    R4_V_ADD_NC_U32_E32  71, 25, 71
    R4_V_LSHLREV_B32_E32 71, R_IMM(2), 71
%assign _t 0
%rep 8
    R4_S_CMP_LT_U32      R_IMM(_t), 13
    R4_S_CBRANCH_SCC0    .dot2_st_skip
    R4_DS_STORE_B32      71, (8 + 2*_t), (_t * 512 + 0)
    R4_DS_STORE_B32      71, (9 + 2*_t), (_t * 512 + 32)
%assign _t (_t + 1)
%endrep
.dot2_st_skip:
    R4_S_MOV_B32         S_EXEC_LO, 48
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32         48, R_IMM(1)

.ep_load_svh:
    ; ========================================================================
    ; Pass Epilogue: load svh_f32 * HAD_SCALE -> v86..v89, swiglu_limit -> s41
    ; ========================================================================
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ld_up_svh
    R4_S_LOAD_B64        4,  0, 40                  ; gate_svh_ptrs
    R4_S_BRANCH          .svh_ptr_ok
.ld_up_svh:
    R4_S_LOAD_B64        4,  0, 56                  ; up_svh_ptrs
.svh_ptr_ok:
    R4_S_LOAD_B32        41, 0, 136                 ; s41 = swiglu_limit (+0x88)
    R4_S_LOAD_B64        58, 0, 0                   ; s[58:59] = out_f32 (+0x00)
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 3, R_IMM(3)
    R4_S_ADD_CO_U32      4,  4, 21
    R4_S_ADD_CO_CI_U32   5,  5, R_IMM(0)
    R4_S_LOAD_B64        4,  4, 0                   ; svh_va[u]
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        21, 15, R_IMM(8)           ; nb * 256
    R4_S_ADD_CO_U32      4,  4,  21
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_LOAD_B64   86, 60, 4, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 88, R_IMM(16), 86
    R4_V_LSHRREV_B32_E32 89, R_IMM(16), 87
    R4_V_CVT_F32_F16_E32 86, R_VSRC(86)
    R4_V_CVT_F32_F16_E32 70, R_VSRC(88)
    R4_V_CVT_F32_F16_E32 88, R_VSRC(87)
    R4_V_MOV_B32_E32     87, R_VSRC(70)
    R4_V_CVT_F32_F16_E32 89, R_VSRC(89)
    R4_V_MUL_F32_E32     86, 23, 86
    R4_V_MUL_F32_E32     87, 23, 87
    R4_V_MUL_F32_E32     88, 23, 88
    R4_V_MUL_F32_E32     89, 23, 89

    ; v84 = wave*512 + lane*16 (LDS epilogue read)
    R4_S_LSHL_B32        21, 16, R_IMM(9)
    R4_V_ADD_NC_U32_E32  84, 21, 59

; Epilogue helper for one token (i_sreg=s42, lds_off=0 or 4096, gate_save_base=96..124)
%macro MOE_GU_FINISH_1TOK 2         ; lds_off, gate_save_base
    R4_S_CMP_LT_U32      42, 13                     ; i < cnt?
    R4_S_CBRANCH_SCC0    %%skip_tok

    R4_DS_LOAD_B128      66, 84, %1
    R4_S_WAIT_DSCNT      0
    PF_FWHT128           66, 70, 1, 57
    R4_V_MUL_F32_E32     66, R_VSRC(66), 86
    R4_V_MUL_F32_E32     67, R_VSRC(67), 87
    R4_V_MUL_F32_E32     68, R_VSRC(68), 88
    R4_V_MUL_F32_E32     69, R_VSRC(69), 89

    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%up_store

    ; Pass 0: optional upper clamp g = min(g, limit), then SiLU -> v[gate_save_base..+3]
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%g_noclamp
    R4_S_BITCMP1_B32     41, R_IMM(31)
    R4_S_CBRANCH_SCC1    %%g_noclamp
    R4_V_MIN_NUM_F32_E32 66, 41, 66
    R4_V_MIN_NUM_F32_E32 67, 41, 67
    R4_V_MIN_NUM_F32_E32 68, 41, 68
    R4_V_MIN_NUM_F32_E32 69, 41, 69
%%g_noclamp:
    R4_S_MOV_B32_LIT     21, 0xBFB8AA3B             ; -log2(e)
%assign _c 0
%rep 4
    R4_V_MUL_F32_E32     70, 21, (66 + _c)
    R4_V_EXP_F32_E32     70, R_VSRC(70)
    R4_V_ADD_F32_E32     70, R_F1, 70
    R4_V_RCP_F32_E32     70, R_VSRC(70)
    R4_V_MUL_F32_E32     ((%2) + _c), R_VSRC(66 + _c), 70
%assign _c (_c + 1)
%endrep
    R4_S_BRANCH          %%skip_tok

%%up_store:
    ; Pass 1: optional two-sided clamp u = clip(u, -limit, limit)
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%u_noclamp
    R4_S_BITCMP1_B32     41, R_IMM(31)
    R4_S_CBRANCH_SCC1    %%u_noclamp
    R4_S_XOR_B32_LIT     21, 41, 0x80000000
    R4_V_MIN_NUM_F32_E32 66, 41, 66
    R4_V_MIN_NUM_F32_E32 67, 41, 67
    R4_V_MIN_NUM_F32_E32 68, 41, 68
    R4_V_MIN_NUM_F32_E32 69, 41, 69
    R4_V_MAX_NUM_F32_E32 66, 21, 66
    R4_V_MAX_NUM_F32_E32 67, 21, 67
    R4_V_MAX_NUM_F32_E32 68, 21, 68
    R4_V_MAX_NUM_F32_E32 69, 21, 69
%%u_noclamp:
    R4_V_MUL_F32_E32     66, R_VSRC((%2) + 0), 66
    R4_V_MUL_F32_E32     67, R_VSRC((%2) + 1), 67
    R4_V_MUL_F32_E32     68, R_VSRC((%2) + 2), 68
    R4_V_MUL_F32_E32     69, R_VSRC((%2) + 3), 69

    ; Compact output mode (flags bit 3): flat_idx = off + i, else tok * topk + slot
    R4_S_BITCMP1_B32     31, R_IMM(3)
    R4_S_CBRANCH_SCC0    %%norm_idx
    R4_S_ADD_CO_U32      21, 14, 42
    R4_S_BRANCH          %%have_idx
%%norm_idx:
    ; Load tok = tok_list[off + i] and slot = slot_list[off + i]
    R4_S_LSHL_B32        25, 42, R_IMM(2)
    R4_S_ADD_CO_U32      4,  52, 25
    R4_S_ADD_CO_CI_U32   5,  53, R_IMM(0)
    R4_S_ADD_CO_U32      8,  54, 25
    R4_S_ADD_CO_CI_U32   9,  55, R_IMM(0)
    R4_S_LOAD_B32        21, 4,  0                  ; tok
    R4_S_LOAD_B32        25, 8,  0                  ; slot
    R4_S_WAIT_KMCNT      0

    ; out_ptr = out_f32 + ((tok * topk + slot) * N * 4) + nb * 512
    R4_S_MUL_I32         21, 21, 30
    R4_S_ADD_CO_U32      21, 21, 25
%%have_idx:
    R4_S_LSHL_B32        25, 19, R_IMM(2)           ; N * 4
    R4_S_MUL_HI_U32      43, 21, 25
    R4_S_MUL_I32         21, 21, 25
    R4_S_LSHL_B32        25, 15, R_IMM(9)           ; nb * 512
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_ADD_CO_U32      4,  58, 21
    R4_S_ADD_CO_CI_U32   5,  59, 43
    R4_GLOBAL_STORE_B128 59, 66, 4, 0
%%skip_tok:
%endmacro

%macro MOE_GU_EPILOGUE_MT 1
    R4_S_CMP_LT_U32      R_IMM(%1), 49
    R4_S_CBRANCH_SCC0    .after_pass_ep
    R4_DS_STORE_B128     58, (8 + (%1) * 8 + 0), 0
    R4_DS_STORE_B128     58, (8 + (%1) * 8 + 4), 16
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_ADD_CO_U32      42, 16, R_IMM((%1) * 16)
    MOE_GU_FINISH_1TOK   0,    (96 + (%1) * 8)
    R4_S_ADD_CO_U32      42, 16, R_IMM((%1) * 16 + 8)
    MOE_GU_FINISH_1TOK   4096, (96 + (%1) * 8 + 4)
%if (%1) < 3
    R4_S_BARRIER
%endif
%endmacro

    R4_S_CMP_EQ_U32      48, R_IMM(1)
    R4_S_CBRANCH_SCC0    .ep_wmma_go
    R4_S_MOV_B32         42, 16
    MOE_GU_FINISH_1TOK   0, 96
    R4_S_BRANCH          .after_pass_ep

.ep_wmma_go:
    MOE_GU_EPILOGUE_MT   0
    MOE_GU_EPILOGUE_MT   1
    MOE_GU_EPILOGUE_MT   2
    MOE_GU_EPILOGUE_MT   3

.after_pass_ep:
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .exit
    R4_S_BARRIER
    R4_S_MOV_B32         20, R_IMM(1)
    R4_S_BRANCH          .pass_start

.exit:
    R4_S_ENDPGM
