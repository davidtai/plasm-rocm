; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; ============================================================================
; serving/stq/k_stq_pair1_moe_dn.asm - RDNA4 (gfx1201) Single-Read Deduplicated
; STQ PAIR1 MoE Down-Reduce (B = 1..8, mixed rates n in [24..64],
; per-unique-expert pointers for resident / Pool A VRAM / Pool B GTT streaming,
; pack and pair_major tile orders, w16 / w18 / w16_18 windows, optional split_u)
;
; Kernarg (128B):
;   +0x00: u64 out_f32          (f32[split_u, B, N], stride n_tok*N*4 per split)
;   +0x08: u64 exp_in_f32       (f32[B, topk, K])
;   +0x10: u64 topk_w           (f32[B, topk])
;   +0x18: u64 dn_ptrs          (u64[64], GPU VA of down trellis; 0 = early break)
;   +0x20: u64 dn_suh_ptrs      (u64[64], GPU VA of down suh fp16[K])
;   +0x28: u64 dn_svh_ptrs      (u64[64], GPU VA of down svh fp16[N])
;   +0x30: u64 dn_n             (u32[64], even rate n in [24..64])
;   +0x38: u64 uniq_mask        (u32[64], 8-bit active token mask)
;   +0x40: u64 uniq_slots       (u32[64], 8x 4-bit nibbles, slot 0..topk-1)
;   +0x48: u64 pair1_table      (21x 16B: {mult, (32-rot)&31, mask0, mask1})
;   +0x50: u32 K                (intermediate dim, multiple of 128)
;   +0x54: u32 N                (hidden dim, multiple of 128)
;   +0x58: u32 n_tok            (B in 1..8)
;   +0x5C: u32 topk             (slots per token, e.g. 8)
;   +0x60: u32 split_u          (>= 1)
;   +0x64: u32 flags            (bit 0: tile_order 0=pack,1=pair_major;
;                                bits 2:1: win_mode 0=w16,1=w18,2=w16_18)
;   +0x68: u32 num_uniq         (max entries to scan, <= 64)
;   +0x6C: u32 reserved
;
; Launch: block_x = 256, grid_x = (split_u * (N / 128)) * 256, lds_bytes = 4096
; VGPRs: 48 (v0..v47)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "stq_tables.inc"

RDNA4_KERNEL_DESC 256, 128, 4096, 48, 0, 0x80
times (256 - 64) db 0

; Decode 4 PAIR1 pairs (v32=hi32, v33=lo32) -> unscaled fp16x2 in v24..v27.
; Full-rate u24 multiply (s67=mult&0xFFFF, s68=mult>>16) + True16 v_add_f16.
%macro PAIR1_DECODE_4_UNSCALED 0
    R4_V_ALIGNBIT_B32    24, R_VSRC(32), R_VSRC(33), 37
    R4_V_ALIGNBIT_B32    25, R_VSRC(32), R_VSRC(33), 38
    R4_V_LSHRREV_B32_E32 26, 39, 33
    R4_V_AND_B32_E32     24, 36, 24
    R4_V_AND_B32_E32     25, 36, 25
    R4_V_AND_B32_E32     26, 36, 26
    R4_V_AND_B32_E32     27, 36, 33
    R4_V_MUL_U32_U24_E32 28, 68, 24
    R4_V_MUL_U32_U24_E32 29, 68, 25
    R4_V_MUL_U32_U24_E32 30, 68, 26
    R4_V_MUL_U32_U24_E32 31, 68, 27
    R4_V_MUL_U32_U24_E32 24, 67, 24
    R4_V_MUL_U32_U24_E32 25, 67, 25
    R4_V_MUL_U32_U24_E32 26, 67, 26
    R4_V_MUL_U32_U24_E32 27, 67, 27
    R4_V_LSHL_ADD_U32    24, R_VSRC(28), R_IMM(16), R_VSRC(24)
    R4_V_LSHL_ADD_U32    25, R_VSRC(29), R_IMM(16), R_VSRC(25)
    R4_V_LSHL_ADD_U32    26, R_VSRC(30), R_IMM(16), R_VSRC(26)
    R4_V_LSHL_ADD_U32    27, R_VSRC(31), R_IMM(16), R_VSRC(27)
    R4_V_ALIGNBIT_B32    28, R_VSRC(24), R_VSRC(24), 33
    R4_V_ALIGNBIT_B32    29, R_VSRC(25), R_VSRC(25), 33
    R4_V_ALIGNBIT_B32    30, R_VSRC(26), R_VSRC(26), 33
    R4_V_ALIGNBIT_B32    31, R_VSRC(27), R_VSRC(27), 33
    R4_V_AND_B32_E32     24, 34, 24
    R4_V_AND_B32_E32     25, 34, 25
    R4_V_AND_B32_E32     26, 34, 26
    R4_V_AND_B32_E32     27, 34, 27
    R4_V_AND_B32_E32     28, 35, 28
    R4_V_AND_B32_E32     29, 35, 29
    R4_V_AND_B32_E32     30, 35, 30
    R4_V_AND_B32_E32     31, 35, 31
    R4_V_ADD_F16_LO_E32  24, 24
    R4_V_ADD_F16_LO_E32  25, 25
    R4_V_ADD_F16_LO_E32  26, 26
    R4_V_ADD_F16_LO_E32  27, 27
    R4_V_ADD_F16_HI_E32  24, 28
    R4_V_ADD_F16_HI_E32  25, 29
    R4_V_ADD_F16_HI_E32  26, 30
    R4_V_ADD_F16_HI_E32  27, 31
%endmacro

%macro DOT_TILE_1TOK 4
    R4_V_DOT2_F32_F16    %1, R_VSRC(24), R_VSRC(%3), R_VSRC(%1)
    R4_V_DOT2_F32_F16    %1, R_VSRC(25), R_VSRC(%4), R_VSRC(%1)
    R4_V_DOT2_F32_F16    %2, R_VSRC(26), R_VSRC(%3), R_VSRC(%2)
    R4_V_DOT2_F32_F16    %2, R_VSRC(27), R_VSRC(%4), R_VSRC(%2)
%endmacro

%macro DOT_TILE_1TOK_DUAL 4
    R4_V_DUAL_DOT2ACC_F32_F16 %1, 24, %3, %2, 27, %4
    R4_V_DUAL_DOT2ACC_F32_F16 %1, 25, %4, %2, 26, %3
%endmacro

; Fast bit-exact PAIR1 4-pair decode for n <= 32 (lo32=v33 -> v24..v27).
%macro PAIR1_DECODE_4_LO32 0
    R4_V_LSHRREV_B32_E32 24, 37, 33
    R4_V_LSHRREV_B32_E32 25, 38, 33
    R4_V_LSHRREV_B32_E32 26, 39, 33
    R4_V_AND_B32_E32     24, 36, 24
    R4_V_AND_B32_E32     25, 36, 25
    R4_V_AND_B32_E32     26, 36, 26
    R4_V_AND_B32_E32     27, 36, 33
    R4_V_MUL_U32_U24_E32 28, 68, 24
    R4_V_MUL_U32_U24_E32 29, 68, 25
    R4_V_MUL_U32_U24_E32 30, 68, 26
    R4_V_MUL_U32_U24_E32 31, 68, 27
    R4_V_MUL_U32_U24_E32 24, 67, 24
    R4_V_MUL_U32_U24_E32 25, 67, 25
    R4_V_MUL_U32_U24_E32 26, 67, 26
    R4_V_MUL_U32_U24_E32 27, 67, 27
    R4_V_LSHL_ADD_U32    24, R_VSRC(28), R_IMM(16), R_VSRC(24)
    R4_V_LSHL_ADD_U32    25, R_VSRC(29), R_IMM(16), R_VSRC(25)
    R4_V_LSHL_ADD_U32    26, R_VSRC(30), R_IMM(16), R_VSRC(26)
    R4_V_LSHL_ADD_U32    27, R_VSRC(31), R_IMM(16), R_VSRC(27)
    R4_V_ALIGNBIT_B32    28, R_VSRC(24), R_VSRC(24), 33
    R4_V_ALIGNBIT_B32    29, R_VSRC(25), R_VSRC(25), 33
    R4_V_ALIGNBIT_B32    30, R_VSRC(26), R_VSRC(26), 33
    R4_V_ALIGNBIT_B32    31, R_VSRC(27), R_VSRC(27), 33
    R4_V_AND_B32_E32     24, 34, 24
    R4_V_AND_B32_E32     25, 34, 25
    R4_V_AND_B32_E32     26, 34, 26
    R4_V_AND_B32_E32     27, 34, 27
    R4_V_AND_B32_E32     28, 35, 28
    R4_V_AND_B32_E32     29, 35, 29
    R4_V_AND_B32_E32     30, 35, 30
    R4_V_AND_B32_E32     31, 35, 31
    R4_V_ADD_F16_LO_E32  24, 24
    R4_V_ADD_F16_LO_E32  25, 25
    R4_V_ADD_F16_LO_E32  26, 26
    R4_V_ADD_F16_LO_E32  27, 27
    R4_V_ADD_F16_HI_E32  24, 28
    R4_V_ADD_F16_HI_E32  25, 29
    R4_V_ADD_F16_HI_E32  26, 30
    R4_V_ADD_F16_HI_E32  27, 31
%endmacro

; Branchless hot-loop dual-tile consume for n <= 32 (always prefetches next dual-tile)
%macro PAIR1_CONSUME_2T_PF 2
    R4_S_WAIT_LOADCNT    3
    R4_DS_BPERMUTE_B32   32, 3,  %1
    R4_DS_BPERMUTE_B32   33, 4,  %1
    R4_DS_BPERMUTE_B32   21, 13, %1
    R4_DS_BPERMUTE_B32   22, 14, %1
    R4_DS_LOAD_B32       17, 41, (%2 + 0)
    R4_DS_LOAD_B32       18, 41, (%2 + 16)
    R4_DS_LOAD_B32       19, 41, (%2 + 32)
    R4_DS_LOAD_B32       20, 41, (%2 + 48)
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_LOAD_B32   %1, 15, 6, 0
    R4_S_ADD_CO_U32      6,  6, 64
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_V_ALIGNBIT_B32    33, R_VSRC(33), R_VSRC(32), R_VSRC(45)
    PAIR1_DECODE_4_LO32
    DOT_TILE_1TOK_DUAL   8, 23, 17, 18
    R4_V_ALIGNBIT_B32    33, R_VSRC(22), R_VSRC(21), R_VSRC(45)
    PAIR1_DECODE_4_LO32
    DOT_TILE_1TOK_DUAL   8, 23, 19, 20
%endmacro

; Peeled final-kb dual-tile consume for n <= 32 (no prefetch, drains LOADCNT to 0)
%macro PAIR1_CONSUME_2T_TAIL 3
    R4_S_WAIT_LOADCNT    %3
    R4_DS_BPERMUTE_B32   32, 3,  %1
    R4_DS_BPERMUTE_B32   33, 4,  %1
    R4_DS_BPERMUTE_B32   21, 13, %1
    R4_DS_BPERMUTE_B32   22, 14, %1
    R4_DS_LOAD_B32       17, 41, (%2 + 0)
    R4_DS_LOAD_B32       18, 41, (%2 + 16)
    R4_DS_LOAD_B32       19, 41, (%2 + 32)
    R4_DS_LOAD_B32       20, 41, (%2 + 48)
    R4_S_WAIT_DSCNT      0
    R4_V_ALIGNBIT_B32    33, R_VSRC(33), R_VSRC(32), R_VSRC(45)
    PAIR1_DECODE_4_LO32
    DOT_TILE_1TOK_DUAL   8, 23, 17, 18
    R4_V_ALIGNBIT_B32    33, R_VSRC(22), R_VSRC(21), R_VSRC(45)
    PAIR1_DECODE_4_LO32
    DOT_TILE_1TOK_DUAL   8, 23, 19, 20
%endmacro

; Branchless hot-loop single-tile consume for ALL even n in [34..64] (always prefetches)
%macro PAIR1_CONSUME_HI64_PF 2
    R4_S_WAIT_LOADCNT    3
    R4_DS_BPERMUTE_B32   32, 3,  %1
    R4_DS_BPERMUTE_B32   33, 4,  %1
    R4_DS_BPERMUTE_B32   34, 44, %1
    R4_DS_LOAD_B32       17, 41, (%2 + 0)
    R4_DS_LOAD_B32       18, 41, (%2 + 16)
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_LOAD_B32   %1, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_V_ALIGNBIT_B32    28, R_VSRC(33), R_VSRC(32), R_VSRC(45)
    R4_V_ALIGNBIT_B32    32, R_VSRC(34), R_VSRC(33), R_VSRC(45)
    R4_V_MOV_B32_E32     33, R_VSRC(28)
    PAIR1_DECODE_4_UNSCALED
    DOT_TILE_1TOK_DUAL   8, 23, 17, 18
%endmacro

; Peeled final-4-tile consume for ALL even n in [34..64] (no prefetch, drains LOADCNT to 0)
%macro PAIR1_CONSUME_HI64_TAIL 3
    R4_S_WAIT_LOADCNT    %3
    R4_DS_BPERMUTE_B32   32, 3,  %1
    R4_DS_BPERMUTE_B32   33, 4,  %1
    R4_DS_BPERMUTE_B32   34, 44, %1
    R4_DS_LOAD_B32       17, 41, (%2 + 0)
    R4_DS_LOAD_B32       18, 41, (%2 + 16)
    R4_S_WAIT_DSCNT      0
    R4_V_ALIGNBIT_B32    28, R_VSRC(33), R_VSRC(32), R_VSRC(45)
    R4_V_ALIGNBIT_B32    32, R_VSRC(34), R_VSRC(33), R_VSRC(45)
    R4_V_MOV_B32_E32     33, R_VSRC(28)
    PAIR1_DECODE_4_UNSCALED
    DOT_TILE_1TOK_DUAL   8, 23, 17, 18
%endmacro

    ; --- Load geometry & scalar config ---
    R4_S_MOV_B32         2,  S_TTMP9                ; s2 = tgid = split_id * (N/128) + nb
    R4_S_LOAD_B256       44, 0, 80                  ; s44=K, s45=N, s46=n_tok, s47=topk,
                                                    ; s48=split_u, s49=flags, s50=num_uniq, s51=rsv
    R4_S_WAIT_KMCNT      0

    ; Decode split_id (s52) = tgid / (N/128), nb (s15) = tgid % (N/128)
    R4_S_LSHR_B32        21, 45, R_IMM(7)           ; nb_per_split = N >> 7
    R4_S_MOV_B32         52, R_IMM(0)               ; s52 = split_id
    R4_S_MOV_B32         15, 2                      ; s15 = nb
.div_sp:
    R4_S_CMP_LT_U32      15, 21
    R4_S_CBRANCH_SCC1    .div_sp_done
    R4_S_SUB_CO_U32      15, 15, 21
    R4_S_ADD_CO_U32      52, 52, R_IMM(1)
    R4_S_BRANCH          .div_sp
.div_sp_done:

    ; --- Lane & wave geometry ---
    R4_V_AND_B32_E32     1,  R_IMM(31), 0           ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2,  R_IMM(5),  0           ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..7)

    R4_S_LSHR_B32        17, 44, R_IMM(7)           ; s17 = K_blocks = K / 128

    ; Constant lane offsets
    R4_V_AND_B32_E32     5,  R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 5,  R_IMM(2), 5            ; v5 = (lane & 3) * 4
    R4_V_LSHLREV_B32_E32 6,  R_IMM(3), 1            ; v6 = lane * 8
    R4_S_LSHL_B32        21, 16, R_IMM(8)           ; wave * 256
    R4_V_ADD_NC_U32_E32  7,  21, 6                  ; v7 = wave * 256 + lane * 8
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 1            ; v40 = lane * 16
    R4_V_XOR_B32_E32     42, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 42, R_IMM(2),  42          ; v42 = (lane ^ 16) * 4

    ; Constants
    R4_S_MOV_B32_LIT     60, STQ_PERM_LO
    R4_S_MOV_B32_LIT     61, STQ_PERM_HI
    R4_S_MOV_B32_LIT     23, STQ_HAD_SCALE_F32
    R4_S_MOV_B32_LIT     24, STQ_HAD_SCALE_4096_F32
    R4_S_MOV_B32_LIT     28, 256
    R4_S_MOV_B32_LIT     29, 512

    ; Zero final output accumulators v36..v39 (4 cols for token t = wave)
    R4_V_MOV_B32_E32     36, R_IMM(0)
    R4_V_MOV_B32_E32     37, R_IMM(0)
    R4_V_MOV_B32_E32     38, R_IMM(0)
    R4_V_MOV_B32_E32     39, R_IMM(0)

    R4_S_MOV_B32         20, 52                     ; s20 = u = split_id, split_id + split_u, ...

    ; ========================================================================
    ; Outer loop over unique active experts u < num_uniq
    ; ========================================================================
.u_loop:
    R4_S_CMP_LT_U32      20, 50
    R4_S_CBRANCH_SCC0    .u_done

    ; Load table bases: dn_ptrs(+0x18), uniq_mask(+0x38), uniq_slots(+0x40), dn_n(+0x30)
    R4_S_LOAD_B64        4,  0, 24                  ; s[4:5]   = dn_ptrs
    R4_S_LOAD_B64        54, 0, 56                  ; s[54:55] = uniq_mask
    R4_S_LOAD_B64        56, 0, 64                  ; s[56:57] = uniq_slots
    R4_S_LOAD_B64        58, 0, 48                  ; s[58:59] = dn_n
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 20, R_IMM(3)           ; u * 8
    R4_S_ADD_CO_U32      4,  4,  21
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_LSHL_B32        21, 20, R_IMM(2)           ; u * 4
    R4_S_ADD_CO_U32      54, 54, 21
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)
    R4_S_ADD_CO_U32      56, 56, 21
    R4_S_ADD_CO_CI_U32   57, 57, R_IMM(0)
    R4_S_ADD_CO_U32      58, 58, 21
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)

    R4_S_LOAD_B64        6,  4,  0                  ; s[6:7] = dn_trellis_va[u]
    R4_S_LOAD_B32        13, 54, 0                  ; s13    = mask
    R4_S_LOAD_B32        14, 56, 0                  ; s14    = slots
    R4_S_LOAD_B32        40, 58, 0                  ; s40    = n
    R4_S_WAIT_KMCNT      0

    ; Early break on dn_trellis_va == 0
    R4_S_OR_B32          21, 6, 7
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .u_done
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC1    .u_next

    ; Load dn_suh_ptrs(+0x20), exp_in_f32(+0x08), pair1_table(+0x48)
    R4_S_LOAD_B64        54, 0, 32                  ; dn_suh_ptrs
    R4_S_LOAD_B64        10, 0, 8                   ; exp_in_f32
    R4_S_LOAD_B64        56, 0, 72                  ; pair1_table
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 20, R_IMM(3)           ; u * 8
    R4_S_ADD_CO_U32      54, 54, 21
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)
    R4_S_SUB_CO_U32      21, 40, R_IMM(24)
    R4_S_LSHL_B32        21, 21, R_IMM(3)           ; ((n - 24) >> 1) * 16
    R4_S_ADD_CO_U32      56, 56, 21
    R4_S_ADD_CO_CI_U32   57, 57, R_IMM(0)

    R4_S_LOAD_B64        8,  54, 0                  ; s[8:9] = dn_suh_va[u]
    R4_S_LOAD_B128       32, 56, 0                  ; s32=mult, s33=rshift, s34=mask0, s35=mask1
    R4_S_WAIT_KMCNT      0

    ; Compute win_mask (s36) from flags[2:1]
    R4_S_MOV_B32_LIT     36, STQ_WIN_W16_MASK
    R4_S_LSHR_B32        21, 49, R_IMM(1)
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

    ; Compute W = n >> 1, shifts sh1/sh3/sh5, and per-lane bpermute geometry
    R4_S_LSHR_B32        41, 40, R_IMM(1)           ; W
    R4_S_SUB_CO_U32      42, 41, R_IMM(1)           ; W - 1
    R4_S_LSHR_B32        37, 40, R_IMM(3)
    R4_S_SUB_CO_U32      37, 41, 37                 ; sh1
    R4_S_LSHR_B32        38, 40, R_IMM(2)
    R4_S_SUB_CO_U32      38, 41, 38                 ; sh3
    R4_S_MUL_I32         39, 40, R_IMM(3)
    R4_S_LSHR_B32        39, 39, R_IMM(3)
    R4_S_SUB_CO_U32      39, 41, 39                 ; sh5

    R4_V_MIN_U32_E32     2,  42, 1
    R4_V_LSHLREV_B32_E32 2,  R_IMM(2), 2            ; v2 = min(lane, W-1)*4

    R4_V_MOV_B32_E32     28, 42
    R4_V_ADD_NC_U32_E32  29, R_IMM(1), 1
    R4_V_MUL_LO_U32      29, R_VSRC(29), 41         ; end
    R4_V_SUB_NC_U32_E32  45, R_IMM(0), 29
    R4_V_AND_B32_E32     45, R_IMM(31), 45          ; v45 = s
    R4_V_ADD_NC_U32_E32  3,  R_NEG(1), 29
    R4_V_LSHRREV_B32_E32 3,  R_IMM(5), 3            ; last
    R4_V_ADD_NC_U32_E32  4,  R_NEG(1), 3
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(4), 28          ; prev
    R4_V_ADD_NC_U32_E32  44, R_NEG(1), 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_CNDMASK_B32_E32 44, R_VSRC(44), 28         ; prev2
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 3
    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 4
    R4_V_LSHLREV_B32_E32 44, R_IMM(2), 44

    ; Compute T_ptr(tk=0, tn=nb*8+wave) and k_stride_bytes (s22)
    R4_S_LSHL_B32        21, 15, R_IMM(3)
    R4_S_ADD_CO_U32      21, 21, 16                 ; tn
    R4_S_LSHL_B32        42, 40, R_IMM(1)           ; tile_bytes = n * 2
    R4_S_AND_B32         25, 49, R_IMM(1)           ; tile_order
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pm_stride

    R4_S_LSHR_B32        22, 45, R_IMM(4)           ; OT = N / 16
    R4_S_MUL_I32         22, 22, 42                 ; k_stride_bytes
    R4_S_MUL_I32         25, 21, 42
    R4_S_MUL_HI_U32      43, 21, 42
    R4_S_BRANCH          .add_t_off

.pm_stride:
    R4_S_LSHL_B32        22, 42, R_IMM(1)           ; 2 * tile_bytes
    R4_S_LSHR_B32        25, 21, R_IMM(1)           ; tn >> 1
    R4_S_LSHR_B32        43, 44, R_IMM(3)           ; IT * 2 = K >> 3
    R4_S_MUL_I32         25, 25, 43
    R4_S_AND_B32         43, 21, R_IMM(1)
    R4_S_OR_B32          25, 25, 43
    R4_S_MUL_HI_U32      43, 25, 42
    R4_S_MUL_I32         25, 25, 42

.add_t_off:
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  43

    ; slot_wave = (slots >> (wave * 4)) & 15 -> s31
    R4_S_LSHL_B32        21, 16, R_IMM(2)
    R4_S_LSHR_B32        31, 14, 21
    R4_S_AND_B32         31, 31, R_IMM(15)

    ; Advance exp_in += (wave * topk + slot_wave) * K * 4
    R4_S_MUL_I32         21, 16, 47
    R4_S_ADD_CO_U32      21, 21, 31
    R4_S_LSHL_B32        25, 44, R_IMM(2)           ; K * 4
    R4_S_MUL_I32         21, 21, 25
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Zero expert dot accumulators v8..v23
%assign _r 8
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         26, R_IMM(0)               ; kb = 0 .. K/128 - 1

    ; Pre-split 32-bit mult into u16 halves for full-rate v_mul_u32_u24 (all paths)
    R4_S_MOV_B32_LIT     66, 0xFFFF
    R4_S_AND_B32         67, 32, 66                 ; s67 = mult & 0xFFFF
    R4_S_LSHR_B32        68, 32, R_IMM(16)          ; s68 = mult >> 16

    ; Dispatch single-active-token fast paths for ALL even n in [24..64]
    R4_S_SUB_CO_U32      66, 13, R_IMM(1)
    R4_S_AND_B32         66, 13, 66
    R4_S_CMP_EQ_U32      66, R_IMM(0)
    R4_S_CBRANCH_SCC0    .kb_loop
    R4_COLL_S_CTZ_I32_B32 62, 13                    ; s62 = active token t (0..7)
    R4_S_CMP_LT_U32      R_IMM(32), 40
    R4_S_CBRANCH_SCC0    .fast_n32_entry
    R4_S_BRANCH          .fast_n64_entry

.kb_loop:
    R4_S_BITCMP1_B32     13, 16
    R4_S_CBRANCH_SCC0    .skip_rot

    R4_GLOBAL_LOAD_B128  24, 40, 10, 0
    R4_GLOBAL_LOAD_B64   28, 6,  8,  0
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

    R4_V_MUL_F32_E32     24, 23, 24
    R4_V_MUL_F32_E32     25, 23, 25
    R4_V_MUL_F32_E32     26, 23, 26
    R4_V_MUL_F32_E32     27, 23, 27
    R4_V_CVT_PK_RTZ_F16_F32_E32 28, R_VSRC(24), 25
    R4_V_CVT_PK_RTZ_F16_F32_E32 29, R_VSRC(26), 27
    R4_DS_STORE_B64      7, 28, 0

.skip_rot:
    R4_GLOBAL_LOAD_B32   47, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   43, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_ADD_CO_U32      8,  8,  28
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MOV_B32         27, R_IMM(0)
    R4_V_MOV_B32_E32     41, R_VSRC(5)

.kt_loop:
    ; --- Tile A (v47) ---
    R4_S_WAIT_LOADCNT    1
    R4_DS_BPERMUTE_B32   32, 3,  47
    R4_DS_BPERMUTE_B32   33, 4,  47
    R4_DS_BPERMUTE_B32   34, 44, 47
    R4_S_WAIT_DSCNT      0

    R4_S_CMP_LT_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .no_tpf_a
    R4_GLOBAL_LOAD_B32   47, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
.no_tpf_a:

    R4_V_ALIGNBIT_B32    28, R_VSRC(33), R_VSRC(32), R_VSRC(45)
    R4_V_ALIGNBIT_B32    32, R_VSRC(34), R_VSRC(33), R_VSRC(45)
    R4_V_MOV_B32_E32     33, R_VSRC(28)
    PAIR1_DECODE_4_UNSCALED

%assign _t 0
%rep 8
    R4_S_BITCMP1_B32     13, R_IMM(_t)
    R4_S_CBRANCH_SCC0    .skip_dota_%[_t]
    R4_DS_LOAD_B32       30, 41, (_t * 256 + 0)
    R4_DS_LOAD_B32       31, 41, (_t * 256 + 16)
    R4_S_WAIT_DSCNT      0
    DOT_TILE_1TOK        (8 + _t), (16 + _t), 30, 31
.skip_dota_%[_t]:
%assign _t (_t + 1)
%endrep

    R4_V_ADD_NC_U32_E32  41, R_IMM(32), 41

    ; --- Tile B (v43) ---
    R4_S_CMP_LT_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .wait_b0
    R4_S_WAIT_LOADCNT    1
    R4_S_BRANCH          .wait_b_ok
.wait_b0:
    R4_S_WAIT_LOADCNT    0
.wait_b_ok:
    R4_DS_BPERMUTE_B32   32, 3,  43
    R4_DS_BPERMUTE_B32   33, 4,  43
    R4_DS_BPERMUTE_B32   34, 44, 43
    R4_S_WAIT_DSCNT      0

    R4_S_CMP_LT_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .no_tpf_b
    R4_GLOBAL_LOAD_B32   43, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
.no_tpf_b:

    R4_V_ALIGNBIT_B32    28, R_VSRC(33), R_VSRC(32), R_VSRC(45)
    R4_V_ALIGNBIT_B32    32, R_VSRC(34), R_VSRC(33), R_VSRC(45)
    R4_V_MOV_B32_E32     33, R_VSRC(28)
    PAIR1_DECODE_4_UNSCALED

%assign _t 0
%rep 8
    R4_S_BITCMP1_B32     13, R_IMM(_t)
    R4_S_CBRANCH_SCC0    .skip_dotb_%[_t]
    R4_DS_LOAD_B32       30, 41, (_t * 256 + 0)
    R4_DS_LOAD_B32       31, 41, (_t * 256 + 16)
    R4_S_WAIT_DSCNT      0
    DOT_TILE_1TOK        (8 + _t), (16 + _t), 30, 31
.skip_dotb_%[_t]:
%assign _t (_t + 1)
%endrep

    R4_V_ADD_NC_U32_E32  41, R_IMM(32), 41
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(4)
    R4_S_CBRANCH_SCC1    .kt_loop

    R4_S_BARRIER
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC1    .kb_loop
    R4_S_BRANCH          .epilogue_multi

    ; Fast Path 1: n <= 32, 2 tiles/load, zero-drain superblock + peeled final kb
.fast_n32_entry:
    ; Set s[10:11] = exp_in_f32 + (s62*topk + slot_active)*K*4 + wave*512
    ; and s[8:9] = suh + wave*256
    R4_S_LOAD_B64        10, 0, 8
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        66, 62, R_IMM(2)
    R4_S_LSHR_B32        66, 14, 66
    R4_S_AND_B32         66, 66, R_IMM(15)          ; slot_active
    R4_S_MUL_I32         21, 62, 47                 ; s62 * topk
    R4_S_ADD_CO_U32      21, 21, 66
    R4_S_LSHL_B32        66, 44, R_IMM(2)           ; K * 4
    R4_S_MUL_I32         21, 21, 66
    R4_S_LSHL_B32        66, 16, R_IMM(9)           ; wave * 512
    R4_S_ADD_CO_U32      21, 21, 66
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LSHL_B32        21, 16, R_IMM(8)           ; wave * 256
    R4_S_ADD_CO_U32      8,  8,  21
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_SUB_CO_U32      66, 41, R_IMM(1)
    R4_S_LSHL_B32        64, 22, R_IMM(1)
    R4_V_AND_B32_E32     28, R_IMM(15), 1
    R4_V_MIN_U32_E32     28, 66, 28
    R4_V_LSHLREV_B32_E32 15, R_IMM(2), 28
    R4_V_ADD_NC_U32_E32  29, 22, 15
    R4_V_CMP_LE_U32_E32  R_IMM(16), 1
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 29
    R4_V_ADD_NC_U32_E32  13, R_IMM(64), 3
    R4_V_ADD_NC_U32_E32  14, R_IMM(64), 4
    R4_S_MOV_B32         65, R_IMM(0)

.fast_n32_kb:
    R4_S_ADD_CO_U32      66, 26, 16                 ; my_kb = kb_base + wave
    R4_S_CMP_LT_U32      66, 17
    R4_S_CBRANCH_SCC0    .fn32_pf_w_only

    R4_GLOBAL_LOAD_B128  24, 40, 10, 0
    R4_GLOBAL_LOAD_B64   28, 6,  8,  0
    R4_S_MOV_B32_LIT     21, 4096
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MOV_B32_LIT     21, 2048
    R4_S_ADD_CO_U32      8,  8,  21
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

.fn32_pf_w_only:
    R4_GLOBAL_LOAD_B32   9,  15, 6, 0
    R4_S_ADD_CO_U32      6,  6,  64
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_GLOBAL_LOAD_B32   10, 15, 6, 0
    R4_S_ADD_CO_U32      6,  6,  64
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_GLOBAL_LOAD_B32   11, 15, 6, 0
    R4_S_ADD_CO_U32      6,  6,  64
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_GLOBAL_LOAD_B32   12, 15, 6, 0
    R4_S_ADD_CO_U32      6,  6,  64
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_S_CMP_LT_U32      66, 17
    R4_S_CBRANCH_SCC0    .fn32_skip_rot
    R4_S_WAIT_LOADCNT    4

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

    R4_V_MUL_F32_E32     24, 23, 24
    R4_V_MUL_F32_E32     25, 23, 25
    R4_V_MUL_F32_E32     26, 23, 26
    R4_V_MUL_F32_E32     27, 23, 27
    R4_V_CVT_PK_RTZ_F16_F32_E32 28, R_VSRC(24), 25
    R4_V_CVT_PK_RTZ_F16_F32_E32 29, R_VSRC(26), 27
    R4_V_ADD_NC_U32_E32  32, 65, 7                  ; lds_ping + wave*256 + lane*8
    R4_DS_STORE_B64      32, 28, 0
    R4_S_WAIT_DSCNT      0

.fn32_skip_rot:
    R4_S_BARRIER
    R4_S_SUB_CO_U32      66, 17, 26
    R4_S_CMP_LT_U32      66, R_IMM(8)
    R4_S_CBRANCH_SCC1    .fn32_cnt_ok
    R4_S_MOV_B32         66, R_IMM(8)
.fn32_cnt_ok:
    R4_V_ADD_NC_U32_E32  41, 65, 5
    R4_S_SUB_CO_U32      66, 66, R_IMM(1)
    R4_S_CMP_EQ_U32      66, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fn32_tail

.fn32_inner:
    PAIR1_CONSUME_2T_PF  9,  0
    PAIR1_CONSUME_2T_PF  10, 64
    PAIR1_CONSUME_2T_PF  11, 128
    PAIR1_CONSUME_2T_PF  12, 192
    R4_V_ADD_NC_U32_E32  41, 28, 41                 ; + 256B next kb in LDS
    R4_S_SUB_CO_U32      66, 66, R_IMM(1)
    R4_S_CMP_EQ_U32      66, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fn32_inner

.fn32_tail:
    PAIR1_CONSUME_2T_TAIL 9,  0,   3
    PAIR1_CONSUME_2T_TAIL 10, 64,  2
    PAIR1_CONSUME_2T_TAIL 11, 128, 1
    PAIR1_CONSUME_2T_TAIL 12, 192, 0

    R4_S_MOV_B32_LIT     66, 2048
    R4_S_XOR_B32         65, 65, 66
    R4_S_ADD_CO_U32      26, 26, R_IMM(8)
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC1    .fast_n32_kb
    R4_S_BARRIER
    R4_S_BRANCH          .epilogue_single

    ; Fast Path 2: ALL even n in [34..64], 4-tile pipeline, zero-drain superblock + peeled tail
.fast_n64_entry:
    R4_S_LOAD_B64        10, 0, 8
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        66, 62, R_IMM(2)
    R4_S_LSHR_B32        66, 14, 66
    R4_S_AND_B32         66, 66, R_IMM(15)          ; slot_active
    R4_S_MUL_I32         21, 62, 47                 ; s62 * topk
    R4_S_ADD_CO_U32      21, 21, 66
    R4_S_LSHL_B32        66, 44, R_IMM(2)           ; K * 4
    R4_S_MUL_I32         21, 21, 66
    R4_S_LSHL_B32        66, 16, R_IMM(9)           ; wave * 512
    R4_S_ADD_CO_U32      21, 21, 66
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LSHL_B32        21, 16, R_IMM(8)           ; wave * 256
    R4_S_ADD_CO_U32      8,  8,  21
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_MOV_B32         65, R_IMM(0)

.fast_n64_kb:
    R4_S_ADD_CO_U32      66, 26, 16
    R4_S_CMP_LT_U32      66, 17
    R4_S_CBRANCH_SCC0    .fn64_pf_w_only

    R4_GLOBAL_LOAD_B128  24, 40, 10, 0
    R4_GLOBAL_LOAD_B64   28, 6,  8,  0
    R4_S_MOV_B32_LIT     21, 4096
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MOV_B32_LIT     21, 2048
    R4_S_ADD_CO_U32      8,  8,  21
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

.fn64_pf_w_only:
    R4_GLOBAL_LOAD_B32   9,  2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   10, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   11, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   12, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    R4_S_CMP_LT_U32      66, 17
    R4_S_CBRANCH_SCC0    .fn64_skip_rot
    R4_S_WAIT_LOADCNT    4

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

    R4_V_MUL_F32_E32     24, 23, 24
    R4_V_MUL_F32_E32     25, 23, 25
    R4_V_MUL_F32_E32     26, 23, 26
    R4_V_MUL_F32_E32     27, 23, 27
    R4_V_CVT_PK_RTZ_F16_F32_E32 28, R_VSRC(24), 25
    R4_V_CVT_PK_RTZ_F16_F32_E32 29, R_VSRC(26), 27
    R4_V_ADD_NC_U32_E32  32, 65, 7                  ; lds_ping + wave*256 + lane*8
    R4_DS_STORE_B64      32, 28, 0
    R4_S_WAIT_DSCNT      0

.fn64_skip_rot:
    R4_S_BARRIER
    R4_S_SUB_CO_U32      66, 17, 26
    R4_S_CMP_LT_U32      66, R_IMM(8)
    R4_S_CBRANCH_SCC1    .fn64_cnt_ok
    R4_S_MOV_B32         66, R_IMM(8)
.fn64_cnt_ok:
    R4_V_ADD_NC_U32_E32  41, 65, 5
    R4_S_SUB_CO_U32      66, 66, R_IMM(1)
    R4_S_CMP_EQ_U32      66, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fn64_tail

.fn64_inner:
    PAIR1_CONSUME_HI64_PF 9,  0
    PAIR1_CONSUME_HI64_PF 10, 32
    PAIR1_CONSUME_HI64_PF 11, 64
    PAIR1_CONSUME_HI64_PF 12, 96
    PAIR1_CONSUME_HI64_PF 9,  128
    PAIR1_CONSUME_HI64_PF 10, 160
    PAIR1_CONSUME_HI64_PF 11, 192
    PAIR1_CONSUME_HI64_PF 12, 224
    R4_V_ADD_NC_U32_E32  41, 28, 41                 ; + 256B next kb in LDS
    R4_S_SUB_CO_U32      66, 66, R_IMM(1)
    R4_S_CMP_EQ_U32      66, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fn64_inner

.fn64_tail:
    PAIR1_CONSUME_HI64_PF   9,  0
    PAIR1_CONSUME_HI64_PF   10, 32
    PAIR1_CONSUME_HI64_PF   11, 64
    PAIR1_CONSUME_HI64_PF   12, 96
    PAIR1_CONSUME_HI64_TAIL 9,  128, 3
    PAIR1_CONSUME_HI64_TAIL 10, 160, 2
    PAIR1_CONSUME_HI64_TAIL 11, 192, 1
    PAIR1_CONSUME_HI64_TAIL 12, 224, 0

    R4_S_MOV_B32_LIT     66, 2048
    R4_S_XOR_B32         65, 65, 66
    R4_S_ADD_CO_U32      26, 26, R_IMM(8)
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC1    .fast_n64_kb
    R4_S_BARRIER

.epilogue_single:
    STQ_K_RED4_2         8, 23
    R4_V_AND_B32_E32     28, R_IMM(3), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 28
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lds_skip
    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 1
    R4_S_LSHL_B32        21, 16, R_IMM(4)
    R4_V_ADD_NC_U32_E32  29, 21, 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29
    R4_S_LSHL_B32        66, 62, R_IMM(9)
    R4_V_ADD_NC_U32_E32  29, 66, 29
    R4_DS_STORE_B32      29, 8,  0
    R4_DS_STORE_B32      29, 23, 32
    R4_S_BRANCH          .lds_skip

    ; ========================================================================
    ; Expert Epilogue: K_RED4 -> LDS -> FWHT128 -> svh * HAD_SCALE_4096 * topk_w -> acc
    ; ========================================================================
.epilogue_multi:
%assign _t 0
%rep 8
    R4_S_BITCMP1_B32     13, R_IMM(_t)
    R4_S_CBRANCH_SCC0    .skip_red_%[_t]
    STQ_K_RED4_2         (8 + _t), (16 + _t)
.skip_red_%[_t]:
%assign _t (_t + 1)
%endrep

    R4_V_AND_B32_E32     28, R_IMM(3), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 28
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lds_skip

    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 1
    R4_S_LSHL_B32        21, 16, R_IMM(4)
    R4_V_ADD_NC_U32_E32  29, 21, 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29

%assign _t 0
%rep 8
    R4_S_BITCMP1_B32     13, R_IMM(_t)
    R4_S_CBRANCH_SCC0    .skip_st_%[_t]
    R4_DS_STORE_B32      29, (8  + _t), (_t * 512 + 0)
    R4_DS_STORE_B32      29, (16 + _t), (_t * 512 + 32)
.skip_st_%[_t]:
%assign _t (_t + 1)
%endrep

.lds_skip:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_BITCMP1_B32     13, 16
    R4_S_CBRANCH_SCC0    .u_barrier

    R4_S_LSHL_B32        21, 16, R_IMM(9)
    R4_V_ADD_NC_U32_E32  29, 21, 40
    R4_DS_LOAD_B32       24, 29, 0
    R4_DS_LOAD_B32       25, 29, 4
    R4_DS_LOAD_B32       26, 29, 8
    R4_DS_LOAD_B32       27, 29, 12
    R4_S_WAIT_DSCNT      0

    STQ_FWHT128_V24_27

    ; Load dn_svh_ptrs[u] (+0x28) + nb * 256, and topk_w (+0x10) + (wave*topk + slot_wave)*4
    R4_S_LOAD_B64        54, 0, 40                  ; dn_svh_ptrs
    R4_S_LOAD_B64        10, 0, 16                  ; topk_w
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 20, R_IMM(3)           ; u * 8
    R4_S_ADD_CO_U32      54, 54, 21
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)
    R4_S_LOAD_B64        4,  54, 0                  ; s[4:5] = dn_svh_va[u]

    R4_S_MUL_I32         21, 16, 47                 ; wave * topk
    R4_S_ADD_CO_U32      21, 21, 31                 ; + slot_wave
    R4_S_LSHL_B32        21, 21, R_IMM(2)           ; * 4
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B32        21, 10, 0                  ; s21 = topk_w[wave, slot_wave]
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        25, 15, R_IMM(8)           ; nb * 256
    R4_S_ADD_CO_U32      4,  4,  25
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_LOAD_B64   28, 6,  4, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 28, R_VSRC(28)
    R4_V_CVT_F32_F16_E32 30, R_VSRC(30)
    R4_V_CVT_F32_F16_E32 29, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 31, R_VSRC(31)

    ; scale = topk_w * HAD_SCALE_4096 (s24) -> v32
    R4_V_MOV_B32_E32     32, 24
    R4_V_MUL_F32_E32     32, 21, 32
    R4_V_MUL_F32_E32     28, R_VSRC(32), 28
    R4_V_MUL_F32_E32     30, R_VSRC(32), 30
    R4_V_MUL_F32_E32     29, R_VSRC(32), 29
    R4_V_MUL_F32_E32     31, R_VSRC(32), 31

    R4_V_FMAC_F32_E32    36, R_VSRC(28), 24
    R4_V_FMAC_F32_E32    37, R_VSRC(30), 25
    R4_V_FMAC_F32_E32    38, R_VSRC(29), 26
    R4_V_FMAC_F32_E32    39, R_VSRC(31), 27

.u_barrier:
    R4_S_BARRIER
.u_next:
    R4_S_ADD_CO_U32      20, 20, 48                 ; u += split_u
    R4_S_BRANCH          .u_loop

    ; ========================================================================
    ; Final Store: wave < n_tok -> out_f32[(split_id * n_tok + wave) * N * 4 + nb * 512 + lane * 16]
    ; ========================================================================
.u_done:
    R4_S_CMP_LT_U32      16, 46                     ; wave < n_tok?
    R4_S_CBRANCH_SCC0    .exit

    R4_S_LOAD_B64        4,  0, 0                   ; out_f32
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         21, 52, 46                 ; split_id * n_tok
    R4_S_ADD_CO_U32      21, 21, 16                 ; + wave
    R4_S_LSHL_B32        25, 45, R_IMM(2)           ; N * 4
    R4_S_MUL_I32         21, 21, 25
    R4_S_LSHL_B32        25, 15, R_IMM(9)           ; nb * 512
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_ADD_CO_U32      4,  4,  21
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_STORE_B128 40, 36, 4, 0

.exit:
    R4_S_ENDPGM
