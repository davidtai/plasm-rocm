; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; ============================================================================
; serving/stq/k_stq_spec1_gemv.asm - RDNA4 (gfx1201) Fused STQ SPEC1 / STD1
; Dense Trellis Matvec (B = 1..8, any even rate n in [16..128], w15 / w16,
; pack and pair_major tile orders, fused H128(x * suh) + FWHT128 * svh,
; optional split_k)
;
; Kernarg (96B):
;   +0x00: u64 y_f32            (f32[split_k, B, N])
;   +0x08: u64 trellis          (u16[K/16, N/16, n] pack or [N/32, K/16, 2, n] pair_major)
;   +0x10: u64 x_f32            (f32[B, K], unrotated, stride K*4)
;   +0x18: u64 suh_fp16         (fp16[K])
;   +0x20: u64 svh_fp16         (fp16[N])
;   +0x28: u32 N                (output dim, multiple of 128)
;   +0x2C: u32 K                (input dim, multiple of 128)
;   +0x30: u32 y_stride_bytes   (stride between tokens in y_f32, e.g. N*4)
;   +0x34: u32 n_tok            (B in 1..8)
;   +0x38: u32 n                (even rate in [16..128], e.g. 96 for K=6)
;   +0x3C: u32 mult             (SPEC1/STD1 mult)
;   +0x40: u32 mask             (SPEC1/STD1 mask)
;   +0x44: u32 win_mask         (0x7FFF for w15, 0xFFFF for w16)
;   +0x48: u32 tile_order       (0 = pack, 1 = pair_major)
;   +0x4C: u32 split_k          (>= 1, must divide K/128)
;   +0x50: u32 split_out_stride (bytes between splits when split_k > 1)
;   +0x54: u32 reserved
;
; Launch: block_x = 256, grid_x = (split_k * (N / 128)) * 256, lds_bytes = 4096
; VGPRs: 64 (v0..v63)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "stq_tables.inc"

RDNA4_KERNEL_DESC 256, 96, 4096, 64, 0, 0x80
times (256 - 64) db 0

; Gather word at index v_idx (0..W-1) from v_wA (words 0..31) and v_wB (words 32..W-1)
; Uses v33=addr, v34=valA, v35=valB
%macro GATHER_W64 4                 ; v_dst, v_idx, v_wA, v_wB
    R4_V_AND_B32_E32     33, R_IMM(31), %2
    R4_V_LSHLREV_B32_E32 33, R_IMM(2),  33
    R4_DS_BPERMUTE_B32   34, 33, %3
    R4_DS_BPERMUTE_B32   35, 33, %4
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_LE_U32_E32  R_IMM(32), %2
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(34), 35
%endmacro

; Extract codeword at uniform shift s_sh (0..56) from 96-bit window (v56=d2, v55=d1, v54=d0)
; into v_dst. Clobbers s55.
%macro EXTRACT_CW96 2               ; v_dst, s_sh
    R4_S_CMP_LT_U32      %2, R_IMM(32)
    R4_S_CBRANCH_SCC0    %%hi
    R4_V_ALIGNBIT_B32    %1, R_VSRC(55), R_VSRC(54), %2
    R4_S_BRANCH          %%done
%%hi:
    R4_S_SUB_CO_U32      55, %2, R_IMM(32)
    R4_V_ALIGNBIT_B32    %1, R_VSRC(56), R_VSRC(55), 55
%%done:
%endmacro

; Decode two SPEC1 codewords (v_cw0, v_cw1) -> unscaled fp16x2 in v_dst (x4096 folded into epilogue)
; Uses: s33=mult, s34=mask, s35=win_mask, v48=PERM_LO, v49=PERM_HI
; Clobbers: v28..v31
%macro SPEC1_DECODE_PAIR_UNSCALED 3 ; v_dst, v_cw0, v_cw1
    R4_V_AND_B32_E32     28, 35, %2
    R4_V_AND_B32_E32     29, 35, %3
    R4_V_MUL_LO_U32      28, R_VSRC(28), 33
    R4_V_MUL_LO_U32      29, R_VSRC(29), 33
    R4_V_AND_B32_E32     30, 34, 28
    R4_V_AND_B32_E32     31, 34, 29
    R4_V_PERM_B32        28, R_VSRC(31), R_VSRC(30), R_VSRC(48)
    R4_V_PERM_B32        29, R_VSRC(31), R_VSRC(30), R_VSRC(49)
    R4_V_PK_ADD_F16      %1, R_VSRC(28), R_VSRC(29)
%endmacro

; Unpack n=96 aligned window (v54=d0, v55=d1) from b128 quad (%1..%4) and scalar w[47] (%5).
; Uses s56 = 0xAAAAAAAA.
%macro SPEC1_N96_UNPACK_WIN_G 5
    R4_S_MOV_B32         S_VCC_LO, R_NEG(2)
    R4_V_CNDMASK_B32_E32 %3, R_VSRC(%2), %3
    R4_V_CNDMASK_B32_E32 %2, R_VSRC(%1), %2
    R4_V_CNDMASK_B32_E32 %1, %5,         %1
    R4_S_MOV_B32         S_VCC_LO, R_IMM(2)
    R4_V_CNDMASK_B32_E32 %4, R_VSRC(%4), %3
    R4_V_CNDMASK_B32_E32 %3, R_VSRC(%3), %2
    R4_V_ALIGNBIT_B32    54, R_VSRC(%2), R_VSRC(%3), R_IMM(16)
    R4_V_ALIGNBIT_B32    55, R_VSRC(%1), R_VSRC(%2), R_IMM(16)
    R4_S_MOV_B32         S_VCC_LO, 56
    R4_V_CNDMASK_B32_E32 54, R_VSRC(54), %4
    R4_V_CNDMASK_B32_E32 55, R_VSRC(55), %3
%endmacro

; Decode 8 SPEC1 n=96 weights from (v54=d0, v55=d1) -> v24..v27 (4-way interleaved).
%macro SPEC1_N96_DECODE_8_G 0
    R4_V_LSHRREV_B32_E32 28, R_IMM(10), 55
    R4_V_LSHRREV_B32_E32 29, R_IMM(4),  55
    R4_V_ALIGNBIT_B32    30, R_VSRC(55), R_VSRC(54), R_IMM(30)
    R4_V_ALIGNBIT_B32    31, R_VSRC(55), R_VSRC(54), R_IMM(24)
    R4_V_AND_B32_E32     28, 35, 28
    R4_V_AND_B32_E32     29, 35, 29
    R4_V_AND_B32_E32     30, 35, 30
    R4_V_AND_B32_E32     31, 35, 31
    R4_V_MUL_LO_U32      28, R_VSRC(28), 33
    R4_V_MUL_LO_U32      29, R_VSRC(29), 33
    R4_V_MUL_LO_U32      30, R_VSRC(30), 33
    R4_V_MUL_LO_U32      31, R_VSRC(31), 33
    R4_V_AND_B32_E32     28, 34, 28
    R4_V_AND_B32_E32     29, 34, 29
    R4_V_AND_B32_E32     30, 34, 30
    R4_V_AND_B32_E32     31, 34, 31
    R4_V_PERM_B32        32, R_VSRC(29), R_VSRC(28), R_VSRC(48)
    R4_V_PERM_B32        33, R_VSRC(29), R_VSRC(28), R_VSRC(49)
    R4_V_PERM_B32        34, R_VSRC(31), R_VSRC(30), R_VSRC(48)
    R4_V_PERM_B32        35, R_VSRC(31), R_VSRC(30), R_VSRC(49)
    R4_V_PK_ADD_F16      24, R_VSRC(32), R_VSRC(33)
    R4_V_PK_ADD_F16      25, R_VSRC(34), R_VSRC(35)

    R4_V_ALIGNBIT_B32    28, R_VSRC(55), R_VSRC(54), R_IMM(18)
    R4_V_LSHRREV_B32_E32 29, R_IMM(12), 54
    R4_V_LSHRREV_B32_E32 30, R_IMM(6),  54
    R4_V_AND_B32_E32     28, 35, 28
    R4_V_AND_B32_E32     29, 35, 29
    R4_V_AND_B32_E32     30, 35, 30
    R4_V_AND_B32_E32     31, 35, 54
    R4_V_MUL_LO_U32      28, R_VSRC(28), 33
    R4_V_MUL_LO_U32      29, R_VSRC(29), 33
    R4_V_MUL_LO_U32      30, R_VSRC(30), 33
    R4_V_MUL_LO_U32      31, R_VSRC(31), 33
    R4_V_AND_B32_E32     28, 34, 28
    R4_V_AND_B32_E32     29, 34, 29
    R4_V_AND_B32_E32     30, 34, 30
    R4_V_AND_B32_E32     31, 34, 31
    R4_V_PERM_B32        32, R_VSRC(29), R_VSRC(28), R_VSRC(48)
    R4_V_PERM_B32        33, R_VSRC(29), R_VSRC(28), R_VSRC(49)
    R4_V_PERM_B32        34, R_VSRC(31), R_VSRC(30), R_VSRC(48)
    R4_V_PERM_B32        35, R_VSRC(31), R_VSRC(30), R_VSRC(49)
    R4_V_PK_ADD_F16      26, R_VSRC(32), R_VSRC(33)
    R4_V_PK_ADD_F16      27, R_VSRC(34), R_VSRC(35)
%endmacro

%macro DOT_TILE_1TOK 4
    R4_V_DOT2_F32_F16    %1, R_VSRC(24), R_VSRC(%3), R_VSRC(%1)
    R4_V_DOT2_F32_F16    %1, R_VSRC(25), R_VSRC(%4), R_VSRC(%1)
    R4_V_DOT2_F32_F16    %2, R_VSRC(26), R_VSRC(%3), R_VSRC(%2)
    R4_V_DOT2_F32_F16    %2, R_VSRC(27), R_VSRC(%4), R_VSRC(%2)
%endmacro

    ; --- Load kernargs ---
    R4_S_MOV_B32         3,  S_TTMP9                ; s3 = tgid = split_id * (N/128) + nb
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=y, s[6:7]=trellis, s[8:9]=x_f32, s[10:11]=suh
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=svh, s14=N, s15=K, s16=y_stride, s17=n_tok, s18=n, s19=mult
    R4_S_LOAD_B128       36, 0, 64                  ; s36=mask, s37=win_mask, s38=tile_order, s39=split_k (4-aligned)
    R4_S_LOAD_B32        40, 0, 80                  ; s40=split_out_stride
    R4_S_WAIT_KMCNT      0

    ; Save scalar args into permanent regs
    R4_S_MOV_B32         20, 14                     ; s20 = N
    R4_S_MOV_B32         21, 15                     ; s21 = K
    R4_S_MOV_B32         25, 16                     ; s25 = y_stride_bytes
    R4_S_MOV_B32         15, 17                     ; s15 = n_tok
    R4_S_MOV_B32         32, 18                     ; s32 = n (16..128)
    R4_S_MOV_B32         33, 19                     ; s33 = mult
    R4_S_MOV_B32         34, 36                     ; s34 = mask
    R4_S_MOV_B32         35, 37                     ; s35 = win_mask
    R4_S_MOV_B32         36, 38                     ; s36 = tile_order
    R4_S_MOV_B32         37, 39                     ; s37 = split_k
    R4_S_MOV_B32         38, 40                     ; s38 = split_out_stride

    ; Decode split_id (s39) = tgid / (N/128), nb (s2) = tgid % (N/128)
    R4_S_LSHR_B32        40, 20, R_IMM(7)           ; nb_per_split = N >> 7
    R4_S_MOV_B32         39, R_IMM(0)               ; s39 = split_id
    R4_S_MOV_B32         2,  3                      ; s2 = nb
.div_sp:
    R4_S_CMP_LT_U32      2,  40
    R4_S_CBRANCH_SCC1    .div_sp_done
    R4_S_SUB_CO_U32      2,  2,  40
    R4_S_ADD_CO_U32      39, 39, R_IMM(1)
    R4_S_BRANCH          .div_sp
.div_sp_done:

    ; Compute kb_per_split (s17) = (K/128) / split_k, kb_start (s41) = split_id * kb_per_split
    R4_S_LSHR_B32        40, 21, R_IMM(7)           ; K_blocks = K >> 7
    R4_S_MOV_B32         17, R_IMM(0)
.div_kb:
    R4_S_CMP_LT_U32      40, 37
    R4_S_CBRANCH_SCC1    .div_kb_done
    R4_S_SUB_CO_U32      40, 40, 37
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_BRANCH          .div_kb
.div_kb_done:
    R4_S_MUL_I32         41, 39, 17                 ; s41 = kb_start

    ; --- Lane & wave geometry ---
    R4_V_AND_B32_E32     1,  R_IMM(31), 0           ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2,  R_IMM(5),  0           ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..7)

    ; W = n >> 1 (8..64), Wm1 = W - 1
    R4_S_LSHR_B32        42, 32, R_IMM(1)           ; s42 = W
    R4_S_SUB_CO_U32      43, 42, R_IMM(1)           ; s43 = W - 1

    ; Precompute shifts sh0..sh6 in s44..s50 (sh7 = 0)
    R4_S_LSHR_B32        44, 32, R_IMM(4)
    R4_S_SUB_CO_U32      44, 42, 44                 ; s44 = sh0
    R4_S_LSHR_B32        45, 32, R_IMM(3)
    R4_S_SUB_CO_U32      45, 42, 45                 ; s45 = sh1
    R4_S_MUL_I32         46, 32, R_IMM(3)
    R4_S_LSHR_B32        46, 46, R_IMM(4)
    R4_S_SUB_CO_U32      46, 42, 46                 ; s46 = sh2
    R4_S_LSHR_B32        47, 32, R_IMM(2)
    R4_S_SUB_CO_U32      47, 42, 47                 ; s47 = sh3
    R4_S_MUL_I32         48, 32, R_IMM(5)
    R4_S_LSHR_B32        48, 48, R_IMM(4)
    R4_S_SUB_CO_U32      48, 42, 48                 ; s48 = sh4
    R4_S_MUL_I32         49, 32, R_IMM(3)
    R4_S_LSHR_B32        49, 49, R_IMM(3)
    R4_S_SUB_CO_U32      49, 42, 49                 ; s49 = sh5
    R4_S_MUL_I32         50, 32, R_IMM(7)
    R4_S_LSHR_B32        50, 50, R_IMM(4)
    R4_S_SUB_CO_U32      50, 42, 50                 ; s50 = sh6

    ; Compute T_ptr(kt = kb_start*8, tn = nb*8 + wave) and k_stride_bytes (s22)
    R4_S_LSHL_B32        51, 2,  R_IMM(3)
    R4_S_ADD_CO_U32      51, 51, 16                 ; s51 = tn
    R4_S_LSHL_B32        52, 32, R_IMM(1)           ; s52 = tile_bytes = n * 2
    R4_S_LSHL_B32        53, 41, R_IMM(3)           ; s53 = kt_start = kb_start * 8
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pm_stride

    ; pack: tile_idx = kt_start * OT + tn, k_stride = OT * tile_bytes
    R4_S_LSHR_B32        54, 20, R_IMM(4)           ; OT = N / 16
    R4_S_MUL_I32         22, 54, 52                 ; k_stride_bytes
    R4_S_MUL_I32         54, 53, 54                 ; kt_start * OT
    R4_S_ADD_CO_U32      54, 54, 51                 ; + tn
    R4_S_BRANCH          .add_t_off

.pm_stride:
    ; pair_major: tile_idx = ((tn>>1)*IT + kt_start)*2 + (tn&1), k_stride = 2 * tile_bytes
    R4_S_LSHL_B32        22, 52, R_IMM(1)
    R4_S_LSHR_B32        54, 51, R_IMM(1)           ; tn >> 1
    R4_S_LSHR_B32        55, 21, R_IMM(4)           ; IT = K / 16
    R4_S_MUL_I32         54, 54, 55
    R4_S_ADD_CO_U32      54, 54, 53                 ; + kt_start
    R4_S_LSHL_B32        54, 54, R_IMM(1)           ; * 2
    R4_S_AND_B32         55, 51, R_IMM(1)
    R4_S_OR_B32          54, 54, 55

.add_t_off:
    R4_S_MUL_HI_U32      55, 54, 52
    R4_S_MUL_I32         54, 54, 52
    R4_S_ADD_CO_U32      6,  6,  54
    R4_S_ADD_CO_CI_U32   7,  7,  55

    ; Advance x_f32 (+ wave * K * 4 + kb_start * 512) and suh (+ kb_start * 256)
    R4_S_LSHL_B32        54, 21, R_IMM(2)
    R4_S_MUL_I32         54, 16, 54
    R4_S_LSHL_B32        55, 41, R_IMM(9)
    R4_S_ADD_CO_U32      54, 54, 55
    R4_S_ADD_CO_U32      8,  8,  54
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_LSHL_B32        54, 41, R_IMM(8)
    R4_S_ADD_CO_U32      10, 10, 54
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Precompute lane offsets & bit-window indices
    ;   v2 = min(lane, W-1) * 4       (wA load offset)
    ;   v3 = min(lane+32, W-1) * 4    (wB load offset)
    R4_V_MIN_U32_E32     2,  43, 1
    R4_V_LSHLREV_B32_E32 2,  R_IMM(2), 2
    R4_V_ADD_NC_U32_E32  3,  R_IMM(32), 1
    R4_V_MIN_U32_E32     3,  43, 3
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 3

    ;   v4 = last, v50 = prev1, v51 = prev2, v52 = prev3 (raw indices for W>32; *4 if W<=32)
    ;   v53 = s = (-end) & 31
    R4_V_MOV_B32_E32     28, 43                     ; W - 1
    R4_V_ADD_NC_U32_E32  29, R_IMM(1), 1
    R4_V_MUL_LO_U32      29, R_VSRC(29), 42         ; end = (lane+1)*W
    R4_V_SUB_NC_U32_E32  53, R_IMM(0), 29
    R4_V_AND_B32_E32     53, R_IMM(31), 53          ; v53 = s
    R4_V_ADD_NC_U32_E32  4,  R_NEG(1), 29
    R4_V_LSHRREV_B32_E32 4,  R_IMM(5), 4            ; v4 = last
    R4_V_ADD_NC_U32_E32  50, R_NEG(1), 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_CNDMASK_B32_E32 50, R_VSRC(50), 28         ; v50 = prev1
    R4_V_ADD_NC_U32_E32  51, R_NEG(1), 50
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 50
    R4_V_CNDMASK_B32_E32 51, R_VSRC(51), 28         ; v51 = prev2
    R4_V_ADD_NC_U32_E32  52, R_NEG(1), 51
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 51
    R4_V_CNDMASK_B32_E32 52, R_VSRC(52), 28         ; v52 = prev3

    ; For W <= 32, pre-multiply v4, v50, v51 by 4 for direct bpermute.
    R4_S_CMP_LT_U32      R_IMM(32), 42
    R4_S_CBRANCH_SCC1    .keep_raw_idx
    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 4
    R4_V_LSHLREV_B32_E32 50, R_IMM(2), 50
    R4_V_LSHLREV_B32_E32 51, R_IMM(2), 51
.keep_raw_idx:

    R4_V_AND_B32_E32     5,  R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 5,  R_IMM(2), 5            ; v5 = (lane & 3) * 4 (LDS xh read)
    R4_V_LSHLREV_B32_E32 6,  R_IMM(3), 1            ; v6 = lane * 8 (suh/svh load off)
    R4_S_LSHL_B32        54, 16, R_IMM(8)           ; wave * 256
    R4_V_ADD_NC_U32_E32  7,  54, 6                  ; v7 = wave*256 + lane*8 (LDS xh store)
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 1            ; v40 = lane * 16
    R4_V_XOR_B32_E32     42, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 42, R_IMM(2),  42          ; v42 = (lane ^ 16) * 4

    ; Constants
    R4_V_MOV_B32_LIT     48, STQ_PERM_LO
    R4_V_MOV_B32_LIT     49, STQ_PERM_HI
    R4_S_MOV_B32_LIT     23, STQ_HAD_SCALE_F32
    R4_S_MOV_B32_LIT     24, STQ_HAD_SCALE_4096_F32
    R4_S_MOV_B32_LIT     28, 256
    R4_S_MOV_B32_LIT     29, 512

    ; Zero 16 accumulators v8..v23
%assign _r 8
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         26, R_IMM(0)               ; kb = 0 .. kb_per_split - 1

    ; Specialized n=96 fast path (direct b128 tile loads, 0 bpermute)
    R4_S_MOV_B32_LIT     54, 96
    R4_S_CMP_EQ_U32      32, 54
    R4_S_CBRANCH_SCC1    .n96_fast_entry

    ; ========================================================================
    ; Outer K-block loop (generic n in [16..128])
    ; ========================================================================
.kb_loop:
    R4_S_CMP_LT_U32      16, 15                     ; wave < n_tok?
    R4_S_CBRANCH_SCC0    .skip_rot

    R4_GLOBAL_LOAD_B128  24, 40, 8,  0
    R4_GLOBAL_LOAD_B64   28, 6,  10, 0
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
    ; Prefetch first trellis tile (v46=wA, v47=wB) while syncing LDS
    R4_GLOBAL_LOAD_B32   46, 2, 6, 0
    R4_S_CMP_LT_U32      R_IMM(32), 42
    R4_S_CBRANCH_SCC0    .no_pf0_b
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
.no_pf0_b:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_ADD_CO_U32      8,  8,  29
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MOV_B32         27, R_IMM(0)               ; kt_sub = 0..7
    R4_V_MOV_B32_E32     41, R_VSRC(5)

.kt_loop:
    R4_S_WAIT_LOADCNT    0

    ; Gather w_last(v57), w_prev1(v58), w_prev2(v59), w_prev3(v60)
    R4_S_CMP_LT_U32      R_IMM(32), 42
    R4_S_CBRANCH_SCC1    .gather_w64

    R4_DS_BPERMUTE_B32   57, 4,  46
    R4_DS_BPERMUTE_B32   58, 50, 46
    R4_DS_BPERMUTE_B32   59, 51, 46
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     60, R_IMM(0)
    R4_S_BRANCH          .gather_done

.gather_w64:
    GATHER_W64           57, 4,  46, 47
    GATHER_W64           58, 50, 46, 47
    GATHER_W64           59, 51, 46, 47
    GATHER_W64           60, 52, 46, 47

.gather_done:
    ; Prefetch next tile into v46/v47 before decoding current tile.
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(8)
    R4_S_CBRANCH_SCC0    .no_tpf
    R4_GLOBAL_LOAD_B32   46, 2, 6, 0
    R4_S_CMP_LT_U32      R_IMM(32), 42
    R4_S_CBRANCH_SCC0    .no_tpf
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
.no_tpf:

    ; Build 96-bit aligned window: d0(v54), d1(v55), d2(v56)
    R4_V_ALIGNBIT_B32    54, R_VSRC(58), R_VSRC(57), R_VSRC(53)
    R4_V_ALIGNBIT_B32    55, R_VSRC(59), R_VSRC(58), R_VSRC(53)
    R4_V_ALIGNBIT_B32    56, R_VSRC(60), R_VSRC(59), R_VSRC(53)

    ; Decode 4 weight pairs -> v24..v27 (unscaled)
    EXTRACT_CW96         36, 44
    EXTRACT_CW96         37, 45
    SPEC1_DECODE_PAIR_UNSCALED 24, 36, 37

    EXTRACT_CW96         36, 46
    EXTRACT_CW96         37, 47
    SPEC1_DECODE_PAIR_UNSCALED 25, 36, 37

    EXTRACT_CW96         36, 48
    EXTRACT_CW96         37, 49
    SPEC1_DECODE_PAIR_UNSCALED 26, 36, 37

    EXTRACT_CW96         36, 50
    SPEC1_DECODE_PAIR_UNSCALED 27, 36, 54

    ; Tok 0 dot (always)
    R4_DS_LOAD_B32       30, 41, 0
    R4_DS_LOAD_B32       31, 41, 16
    R4_S_WAIT_DSCNT      0
    DOT_TILE_1TOK        8, 16, 30, 31

    R4_S_CMP_EQ_U32      15, R_IMM(1)
    R4_S_CBRANCH_SCC1    .after_dots

    ; Tok 1..3
    R4_DS_LOAD_B32       32, 41, 256
    R4_DS_LOAD_B32       33, 41, 272
    R4_DS_LOAD_B32       34, 41, 512
    R4_DS_LOAD_B32       35, 41, 528
    R4_DS_LOAD_B32       36, 41, 768
    R4_DS_LOAD_B32       37, 41, 784
    R4_S_WAIT_DSCNT      0

    DOT_TILE_1TOK        9,  17, 32, 33
    DOT_TILE_1TOK        10, 18, 34, 35
    DOT_TILE_1TOK        11, 19, 36, 37

    R4_S_CMP_LT_U32      R_IMM(4), 15
    R4_S_CBRANCH_SCC0    .after_dots

    ; Tok 4..7
    R4_DS_LOAD_B32       30, 41, 1024
    R4_DS_LOAD_B32       31, 41, 1040
    R4_DS_LOAD_B32       32, 41, 1280
    R4_DS_LOAD_B32       33, 41, 1296
    R4_DS_LOAD_B32       34, 41, 1536
    R4_DS_LOAD_B32       35, 41, 1552
    R4_DS_LOAD_B32       36, 41, 1792
    R4_DS_LOAD_B32       37, 41, 1808
    R4_S_WAIT_DSCNT      0

    DOT_TILE_1TOK        12, 20, 30, 31
    DOT_TILE_1TOK        13, 21, 32, 33
    DOT_TILE_1TOK        14, 22, 34, 35
    DOT_TILE_1TOK        15, 23, 36, 37

.after_dots:
    R4_V_ADD_NC_U32_E32  41, R_IMM(32), 41
    R4_S_CMP_LT_U32      27, R_IMM(8)
    R4_S_CBRANCH_SCC1    .kt_loop

    R4_S_BARRIER
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC1    .kb_loop
    R4_S_BRANCH          .epilogue

    ; ========================================================================
    ; Specialized n=96 Fast Path (v56..v59 Tile A, v60..v63 Tile B, ping-pong LDS)
    ; ========================================================================
.n96_fast_entry:
    R4_V_LSHRREV_B32_E32 28, R_IMM(1), 1
    R4_V_MUL_U32_U24_E32 29, R_IMM(3), 28
    R4_V_ADD_NC_U32_E32  29, R_NEG(1), 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 28
    R4_V_CNDMASK_B32_E32 2,  R_VSRC(29), 28

    R4_S_MOV_B32_LIT     56, 0xAAAAAAAA
    R4_S_LSHL_B32        59, 17, R_IMM(3)           ; tiles_left_pf = kb_per_split * 8
    R4_GLOBAL_LOAD_B128  56, 2, 6, 0
    R4_S_LOAD_B32        57, 6, 188
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  60, 2, 6, 0
    R4_S_LOAD_B32        58, 6, 188
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_SUB_CO_U32      59, 59, R_IMM(2)
    R4_S_MOV_B32         60, R_IMM(0)               ; lds_ping = 0 / 2048

.n96_kb_loop:
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC0    .n96_skip_rot

    R4_GLOBAL_LOAD_B128  24, 40, 8,  0
    R4_GLOBAL_LOAD_B64   28, 6,  10, 0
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
    R4_V_ADD_NC_U32_E32  32, 60, 7
    R4_DS_STORE_B64      32, 28, 0
    R4_S_WAIT_DSCNT      0

.n96_skip_rot:
    R4_S_BARRIER
    R4_S_ADD_CO_U32      8,  8,  29
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_ADD_NC_U32_E32  41, 60, 5
    R4_S_MOV_B32         27, R_IMM(0)

    R4_S_CMP_EQ_U32      15, R_IMM(1)
    R4_S_CBRANCH_SCC0    .n96_kt_multi

.n96_kt_b1:
    R4_DS_LOAD_B32       36, 41, 0
    R4_DS_LOAD_B32       37, 41, 16
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .n96_b1_wa0
    R4_S_WAIT_LOADCNT    1
    R4_S_BRANCH          .n96_b1_wa_ok
.n96_b1_wa0:
    R4_S_WAIT_LOADCNT    0
.n96_b1_wa_ok:
    R4_S_WAIT_KMCNT      0
    SPEC1_N96_UNPACK_WIN_G 56, 57, 58, 59, 57
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .n96_b1_no_pfa
    R4_GLOBAL_LOAD_B128  56, 2, 6, 0
.n96_b1_no_pfa:
    SPEC1_N96_DECODE_8_G
    R4_S_WAIT_DSCNT      0
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .n96_b1_no_sfa
    R4_S_LOAD_B32        57, 6, 188
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_SUB_CO_U32      59, 59, R_IMM(1)
.n96_b1_no_sfa:
    DOT_TILE_1TOK        8, 16, 36, 37

    R4_DS_LOAD_B32       36, 41, 32
    R4_DS_LOAD_B32       37, 41, 48
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .n96_b1_wb0
    R4_S_WAIT_LOADCNT    1
    R4_S_BRANCH          .n96_b1_wb_ok
.n96_b1_wb0:
    R4_S_WAIT_LOADCNT    0
.n96_b1_wb_ok:
    R4_S_WAIT_KMCNT      0
    SPEC1_N96_UNPACK_WIN_G 60, 61, 62, 63, 58
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .n96_b1_no_pfb
    R4_GLOBAL_LOAD_B128  60, 2, 6, 0
.n96_b1_no_pfb:
    SPEC1_N96_DECODE_8_G
    R4_S_WAIT_DSCNT      0
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .n96_b1_no_sfb
    R4_S_LOAD_B32        58, 6, 188
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_SUB_CO_U32      59, 59, R_IMM(1)
.n96_b1_no_sfb:
    DOT_TILE_1TOK        8, 16, 36, 37

    R4_V_ADD_NC_U32_E32  41, R_IMM(64), 41
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(4)
    R4_S_CBRANCH_SCC1    .n96_kt_b1
    R4_S_BRANCH          .n96_kb_next

.n96_kt_multi:
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .n96_bm_wa0
    R4_S_WAIT_LOADCNT    1
    R4_S_BRANCH          .n96_bm_wa_ok
.n96_bm_wa0:
    R4_S_WAIT_LOADCNT    0
.n96_bm_wa_ok:
    R4_S_WAIT_KMCNT      0
    SPEC1_N96_UNPACK_WIN_G 56, 57, 58, 59, 57
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .n96_bm_no_pfa
    R4_GLOBAL_LOAD_B128  56, 2, 6, 0
    R4_S_LOAD_B32        57, 6, 188
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_SUB_CO_U32      59, 59, R_IMM(1)
.n96_bm_no_pfa:
    SPEC1_N96_DECODE_8_G
    R4_DS_LOAD_B32       30, 41, 0
    R4_DS_LOAD_B32       31, 41, 16
    R4_DS_LOAD_B32       32, 41, 256
    R4_DS_LOAD_B32       33, 41, 272
    R4_DS_LOAD_B32       34, 41, 512
    R4_DS_LOAD_B32       35, 41, 528
    R4_DS_LOAD_B32       36, 41, 768
    R4_DS_LOAD_B32       37, 41, 784
    R4_S_WAIT_DSCNT      0
    DOT_TILE_1TOK        8,  16, 30, 31
    DOT_TILE_1TOK        9,  17, 32, 33
    DOT_TILE_1TOK        10, 18, 34, 35
    DOT_TILE_1TOK        11, 19, 36, 37
    R4_S_CMP_LT_U32      R_IMM(4), 15
    R4_S_CBRANCH_SCC0    .n96_bm_after_a
    R4_DS_LOAD_B32       30, 41, 1024
    R4_DS_LOAD_B32       31, 41, 1040
    R4_DS_LOAD_B32       32, 41, 1280
    R4_DS_LOAD_B32       33, 41, 1296
    R4_DS_LOAD_B32       34, 41, 1536
    R4_DS_LOAD_B32       35, 41, 1552
    R4_DS_LOAD_B32       36, 41, 1792
    R4_DS_LOAD_B32       37, 41, 1808
    R4_S_WAIT_DSCNT      0
    DOT_TILE_1TOK        12, 20, 30, 31
    DOT_TILE_1TOK        13, 21, 32, 33
    DOT_TILE_1TOK        14, 22, 34, 35
    DOT_TILE_1TOK        15, 23, 36, 37
.n96_bm_after_a:

    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .n96_bm_wb0
    R4_S_WAIT_LOADCNT    1
    R4_S_BRANCH          .n96_bm_wb_ok
.n96_bm_wb0:
    R4_S_WAIT_LOADCNT    0
.n96_bm_wb_ok:
    R4_S_WAIT_KMCNT      0
    SPEC1_N96_UNPACK_WIN_G 60, 61, 62, 63, 58
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .n96_bm_no_pfb
    R4_GLOBAL_LOAD_B128  60, 2, 6, 0
    R4_S_LOAD_B32        58, 6, 188
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_SUB_CO_U32      59, 59, R_IMM(1)
.n96_bm_no_pfb:
    SPEC1_N96_DECODE_8_G
    R4_DS_LOAD_B32       30, 41, 32
    R4_DS_LOAD_B32       31, 41, 48
    R4_DS_LOAD_B32       32, 41, 288
    R4_DS_LOAD_B32       33, 41, 304
    R4_DS_LOAD_B32       34, 41, 544
    R4_DS_LOAD_B32       35, 41, 560
    R4_DS_LOAD_B32       36, 41, 800
    R4_DS_LOAD_B32       37, 41, 816
    R4_S_WAIT_DSCNT      0
    DOT_TILE_1TOK        8,  16, 30, 31
    DOT_TILE_1TOK        9,  17, 32, 33
    DOT_TILE_1TOK        10, 18, 34, 35
    DOT_TILE_1TOK        11, 19, 36, 37
    R4_S_CMP_LT_U32      R_IMM(4), 15
    R4_S_CBRANCH_SCC0    .n96_bm_after_b
    R4_DS_LOAD_B32       30, 41, 1056
    R4_DS_LOAD_B32       31, 41, 1072
    R4_DS_LOAD_B32       32, 41, 1312
    R4_DS_LOAD_B32       33, 41, 1328
    R4_DS_LOAD_B32       34, 41, 1568
    R4_DS_LOAD_B32       35, 41, 1584
    R4_DS_LOAD_B32       36, 41, 1824
    R4_DS_LOAD_B32       37, 41, 1840
    R4_S_WAIT_DSCNT      0
    DOT_TILE_1TOK        12, 20, 30, 31
    DOT_TILE_1TOK        13, 21, 32, 33
    DOT_TILE_1TOK        14, 22, 34, 35
    DOT_TILE_1TOK        15, 23, 36, 37
.n96_bm_after_b:

    R4_V_ADD_NC_U32_E32  41, R_IMM(64), 41
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(4)
    R4_S_CBRANCH_SCC1    .n96_kt_multi

.n96_kb_next:
    R4_S_MOV_B32_LIT     54, 2048
    R4_S_XOR_B32         60, 60, 54
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC1    .n96_kb_loop
    R4_S_BARRIER

.epilogue:

    ; ========================================================================
    ; Epilogue 1: 4-lane DPP K-reduction -> 4 KiB LDS transpose [tok][128]
    ; ========================================================================
%assign _t 0
%rep 8
    STQ_K_RED4_2         (8 + _t), (16 + _t)
%assign _t (_t + 1)
%endrep

    R4_V_AND_B32_E32     28, R_IMM(3), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 28
    R4_S_AND_SAVEEXEC_B32 54, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lds_skip

    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 1
    R4_S_LSHL_B32        55, 16, R_IMM(4)
    R4_V_ADD_NC_U32_E32  29, 55, 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29

%assign _t 0
%rep 8
    R4_DS_STORE_B32      29, (8  + _t), (_t * 512 + 0)
    R4_DS_STORE_B32      29, (16 + _t), (_t * 512 + 32)
%assign _t (_t + 1)
%endrep

.lds_skip:
    R4_S_MOV_B32         S_EXEC_LO, 54
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Epilogue 2: wave (0..n_tok-1) -> FWHT128 * (HAD_SCALE * 4096) * svh -> store
    ; ========================================================================
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        54, 16, R_IMM(9)
    R4_V_ADD_NC_U32_E32  29, 54, 40
    R4_DS_LOAD_B32       24, 29, 0
    R4_DS_LOAD_B32       25, 29, 4
    R4_DS_LOAD_B32       26, 29, 8
    R4_DS_LOAD_B32       27, 29, 12
    R4_S_WAIT_DSCNT      0

    STQ_FWHT128_V24_27

    ; Load svh[nb*128 + 4*lane + 0..3]
    R4_S_LSHL_B32        54, 2, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 54
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B64   28, 6,  12, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 28, R_VSRC(28)
    R4_V_CVT_F32_F16_E32 30, R_VSRC(30)
    R4_V_CVT_F32_F16_E32 29, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 31, R_VSRC(31)

    ; Scale by HAD_SCALE * 4096 (s24) * svh
    R4_V_MUL_F32_E32     24, 24, 24
    R4_V_MUL_F32_E32     25, 24, 25
    R4_V_MUL_F32_E32     26, 24, 26
    R4_V_MUL_F32_E32     27, 24, 27
    R4_V_MUL_F32_E32     24, R_VSRC(28), 24
    R4_V_MUL_F32_E32     25, R_VSRC(30), 25
    R4_V_MUL_F32_E32     26, R_VSRC(29), 26
    R4_V_MUL_F32_E32     27, R_VSRC(31), 27

    ; Store y[split_id * split_out_stride + wave * y_stride + nb * 512 + lane * 16]
    R4_S_MUL_I32         54, 16, 25
    R4_S_LSHL_B32        55, 2,  R_IMM(9)
    R4_S_ADD_CO_U32      54, 54, 55
    R4_S_MUL_I32         55, 39, 38
    R4_S_ADD_CO_U32      54, 54, 55
    R4_S_ADD_CO_U32      4,  4,  54
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_STORE_B128 40, 24, 4, 0

.done:
    R4_S_ENDPGM
