; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; ============================================================================
; serving/stq/k_stq_build_head_2bit.asm - RDNA4 (gfx1201) Load-Time 2-Bit
; Lloyd-Max LM Head Shadow Builder from STQ SPEC1 n=96 Weights
;
; Decodes each 128x128 block (nb, g) of lm_head (W_inner -> H128_in * suh ->
; H128_out * svh -> W_eff[128, 128]) in 32 KiB LDS and quantizes each row's
; 128 elements to uniform 4-level 2-bit codes {-1.5, -0.5, +0.5, +1.5} * scale.
;
; Output W_2bit chunk-group layout at (nb * (K/128) + g) * 4352:
;   +0..+255:     scales[128]   (fp16, 1 per row in 128-row chunk)
;   +256..+2303:  codes_lo[128] (u32x4 per row = 64 2-bit codes for k=0..63)
;   +2304..+4351: codes_hi[128] (u32x4 per row = 64 2-bit codes for k=64..127)
;
; Kernarg (64B):
;   +0x00: u64 W_2bit      (output buffer, (N/128) * (K/128) * 4352 bytes)
;   +0x08: u64 trellis     (SPEC1 n=96 weights, pack or pair_major)
;   +0x10: u64 suh_fp16    (fp16[K])
;   +0x18: u64 svh_fp16    (fp16[N])
;   +0x20: u32 N           (vocab size, multiple of 128)
;   +0x24: u32 K           (hidden dim, multiple of 128)
;   +0x28: u32 mult        (SPEC1 mult, e.g. 0xD0003751 for spec1-w15 n=96)
;   +0x2C: u32 mask        (SPEC1 mask, e.g. 0x8FF98FFF for spec1-w15 n=96)
;   +0x30: u32 win_mask    (0x7FFF w15, 0xFFFF w16)
;   +0x34: u32 tile_order  (0 = pack, 1 = pair_major)
;   +0x38: u64 reserved
;
; Launch: block_x = 256 (8 Wave32s), grid_x = (N/128) * (K/128) * 256
; LDS: 32768 bytes (128x128 fp16), VGPRs: 48 (v0..v47)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "stq_tables.inc"

RDNA4_KERNEL_DESC 256, 64, 32768, 48, 0, 0x80
times (256 - 64) db 0

; Unpack n=96 window (v46=d0, v47=d1) from quad (v36..v39) and scalar w[47] (s19).
%macro BUILD_UNPACK_WIN 0
    R4_S_MOV_B32         S_VCC_LO, R_NEG(2)
    R4_V_CNDMASK_B32_E32 38, R_VSRC(37), 38
    R4_V_CNDMASK_B32_E32 37, R_VSRC(36), 37
    R4_V_CNDMASK_B32_E32 36, 19,         36
    R4_S_MOV_B32         S_VCC_LO, R_IMM(2)
    R4_V_CNDMASK_B32_E32 39, R_VSRC(39), 38
    R4_V_CNDMASK_B32_E32 38, R_VSRC(38), 37
    R4_V_ALIGNBIT_B32    46, R_VSRC(37), R_VSRC(38), R_IMM(16)
    R4_V_ALIGNBIT_B32    47, R_VSRC(36), R_VSRC(37), R_IMM(16)
    R4_S_MOV_B32         S_VCC_LO, 18
    R4_V_CNDMASK_B32_E32 46, R_VSRC(46), 39
    R4_V_CNDMASK_B32_E32 47, R_VSRC(47), 38
%endmacro

; Decode 8 SPEC1 n=96 weights from (v46=d0, v47=d1) -> scaled fp16x2 in v24..v27.
; Uses s33=mult, s34=mask, s35=win_mask, s60=PERM_LO, s61=PERM_HI, s36=SCALE_PK_F16.
%macro BUILD_DECODE_8_SCALED 0
    R4_V_LSHRREV_B32_E32 28, R_IMM(10), 47
    R4_V_LSHRREV_B32_E32 29, R_IMM(4),  47
    R4_V_ALIGNBIT_B32    30, R_VSRC(47), R_VSRC(46), R_IMM(30)
    R4_V_ALIGNBIT_B32    31, R_VSRC(47), R_VSRC(46), R_IMM(24)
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
    R4_V_PERM_B32        32, R_VSRC(29), R_VSRC(28), 60
    R4_V_PERM_B32        33, R_VSRC(29), R_VSRC(28), 61
    R4_V_PERM_B32        34, R_VSRC(31), R_VSRC(30), 60
    R4_V_PERM_B32        35, R_VSRC(31), R_VSRC(30), 61
    R4_V_PK_ADD_F16      24, R_VSRC(32), R_VSRC(33)
    R4_V_PK_ADD_F16      25, R_VSRC(34), R_VSRC(35)

    R4_V_ALIGNBIT_B32    28, R_VSRC(47), R_VSRC(46), R_IMM(18)
    R4_V_LSHRREV_B32_E32 29, R_IMM(12), 46
    R4_V_LSHRREV_B32_E32 30, R_IMM(6),  46
    R4_V_AND_B32_E32     28, 35, 28
    R4_V_AND_B32_E32     29, 35, 29
    R4_V_AND_B32_E32     30, 35, 30
    R4_V_AND_B32_E32     31, 35, 46
    R4_V_MUL_LO_U32      28, R_VSRC(28), 33
    R4_V_MUL_LO_U32      29, R_VSRC(29), 33
    R4_V_MUL_LO_U32      30, R_VSRC(30), 33
    R4_V_MUL_LO_U32      31, R_VSRC(31), 33
    R4_V_AND_B32_E32     28, 34, 28
    R4_V_AND_B32_E32     29, 34, 29
    R4_V_AND_B32_E32     30, 34, 30
    R4_V_AND_B32_E32     31, 34, 31
    R4_V_PERM_B32        32, R_VSRC(29), R_VSRC(28), 60
    R4_V_PERM_B32        33, R_VSRC(29), R_VSRC(28), 61
    R4_V_PERM_B32        34, R_VSRC(31), R_VSRC(30), 60
    R4_V_PERM_B32        35, R_VSRC(31), R_VSRC(30), 61
    R4_V_PK_ADD_F16      26, R_VSRC(32), R_VSRC(33)
    R4_V_PK_ADD_F16      27, R_VSRC(34), R_VSRC(35)

    R4_V_PK_MUL_F16      24, R_VSRC(24), 36
    R4_V_PK_MUL_F16      25, R_VSRC(25), 36
    R4_V_PK_MUL_F16      26, R_VSRC(26), 36
    R4_V_PK_MUL_F16      27, R_VSRC(27), 36
%endmacro

; Quantize f32 v_w (%2) against threshold s0 (s46) and -s0 (s47) -> code in {0,1,2,3} (%1).
; Uses vcc_lo, clobbers %1 and v35.
%macro QUANT_2BIT_1 2               ; v_q_dst, v_w_src
    R4_V_MOV_B32_E32     %1, R_IMM(0)
    R4_V_CMP_LT_F32_E32  47, %2                     ; -s0 < w?
    R4_V_ADD_NC_U32_E32  35, R_IMM(1), %1
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), 35
    R4_V_CMP_LT_F32_E32  R_IMM(0), %2               ; 0.0f < w?
    R4_V_ADD_NC_U32_E32  35, R_IMM(1), %1
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), 35
    R4_V_CMP_LT_F32_E32  46, %2                     ; +s0 < w?
    R4_V_ADD_NC_U32_E32  35, R_IMM(1), %1
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), 35
%endmacro

    ; --- Load kernargs ---
    R4_S_MOV_B32         3,  S_TTMP9                ; s3 = tgid = nb * (K/128) + g
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=W_2bit, s[6:7]=trellis, s[8:9]=suh, s[10:11]=svh
    R4_S_LOAD_B256       12, 0, 32                  ; s12=N, s13=K, s14=mult, s15=mask, s16=win_mask, s17=tile_order
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         20, 12                     ; s20 = N
    R4_S_MOV_B32         21, 13                     ; s21 = K
    R4_S_MOV_B32         33, 14                     ; s33 = mult
    R4_S_MOV_B32         34, 15                     ; s34 = mask
    R4_S_MOV_B32         35, 16                     ; s35 = win_mask
    R4_S_MOV_B32         37, 17                     ; s37 = tile_order

    ; Decompose tgid = nb * K_blocks + g
    R4_S_LSHR_B32        25, 21, R_IMM(7)           ; s25 = K_blocks = K >> 7
    R4_S_MOV_B32         2,  R_IMM(0)               ; s2  = nb
    R4_S_MOV_B32         26, 3                      ; s26 = g
.div_g:
    R4_S_CMP_LT_U32      26, 25
    R4_S_CBRANCH_SCC1    .div_g_done
    R4_S_SUB_CO_U32      26, 26, 25
    R4_S_ADD_CO_U32      2,  2,  R_IMM(1)
    R4_S_BRANCH          .div_g
.div_g_done:

    ; Advance W_2bit dst by tgid * 4352 (64-bit)
    R4_S_MOV_B32_LIT     28, 4352
    R4_S_MUL_HI_U32      29, 3, 28
    R4_S_MUL_I32         28, 3, 28
    R4_S_ADD_CO_U32      4,  4, 28
    R4_S_ADD_CO_CI_U32   5,  5, 29

    ; Lane & wave geometry
    R4_V_AND_B32_E32     1,  R_IMM(31), 0           ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2,  R_IMM(5),  0           ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..7)

    ; Compute T_ptr(kt = g*8, tn = nb*8 + wave) and k_stride_bytes (s22)
    R4_S_LSHL_B32        51, 2,  R_IMM(3)
    R4_S_ADD_CO_U32      51, 51, 16                 ; tn
    R4_S_MOV_B32_LIT     52, 192
    R4_S_LSHL_B32        53, 26, R_IMM(3)           ; kt_start = g * 8
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pm_stride

    R4_S_LSHR_B32        54, 20, R_IMM(4)           ; OT = N / 16
    R4_S_MUL_I32         22, 54, 52
    R4_S_MUL_I32         54, 53, 54
    R4_S_ADD_CO_U32      54, 54, 51
    R4_S_BRANCH          .add_t_off

.pm_stride:
    R4_S_MOV_B32_LIT     22, 384
    R4_S_LSHR_B32        54, 51, R_IMM(1)
    R4_S_LSHR_B32        55, 21, R_IMM(4)           ; IT = K / 16
    R4_S_MUL_I32         54, 54, 55
    R4_S_ADD_CO_U32      54, 54, 53
    R4_S_LSHL_B32        54, 54, R_IMM(1)
    R4_S_AND_B32         55, 51, R_IMM(1)
    R4_S_OR_B32          54, 54, 55

.add_t_off:
    R4_S_MUL_HI_U32      55, 54, 52
    R4_S_MUL_I32         54, 54, 52
    R4_S_ADD_CO_U32      6,  6,  54
    R4_S_ADD_CO_CI_U32   7,  7,  55

    ; Precompute v2 = n=96 b128 load offset per lane
    R4_V_LSHRREV_B32_E32 28, R_IMM(1), 1
    R4_V_MUL_U32_U24_E32 29, R_IMM(3), 28
    R4_V_ADD_NC_U32_E32  29, R_NEG(1), 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 28
    R4_V_CNDMASK_B32_E32 2,  R_VSRC(29), 28

    ; Constants
    R4_S_MOV_B32_LIT     18, 0xAAAAAAAA
    R4_S_MOV_B32_LIT     36, STQ_SCALE_PK_F16
    R4_S_MOV_B32_LIT     60, STQ_PERM_LO
    R4_S_MOV_B32_LIT     61, STQ_PERM_HI
    R4_S_MOV_B32_LIT     23, STQ_HAD_SCALE_F32

    R4_V_XOR_B32_E32     7,  R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 7,  R_IMM(2), 7            ; v7 = (lane ^ 16) * 4

    ; ========================================================================
    ; Phase 1: Decode 8x8 SPEC1 n=96 tiles -> LDS fp16[k=0..127][n=0..127]
    ;   LDS byte offset = k * 256 + n * 2.
    ;   For lane l: row0 = (l&3)*2, col0 = l>>2, n0 = wave*16 + col0.
    ; ========================================================================
    R4_V_AND_B32_E32     28, R_IMM(3), 1            ; l & 3
    R4_V_LSHLREV_B32_E32 28, R_IMM(9), 28           ; row0 * 256 = (l&3) * 512
    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 1            ; col0 (0..7)
    R4_S_LSHL_B32        28, 16, R_IMM(4)           ; wave * 16
    R4_V_ADD_NC_U32_E32  29, 28, 29                 ; n0 = wave*16 + col0
    R4_V_LSHLREV_B32_E32 29, R_IMM(1), 29           ; n0 * 2
    R4_V_ADD_NC_U32_E32  3,  R_VSRC(28), 29         ; v3 = row0*256 + n0*2

    R4_S_MOV_B32         27, R_IMM(0)               ; kt = 0..7
.ph1_loop:
    R4_GLOBAL_LOAD_B128  36, 2, 6, 0
    R4_S_LOAD_B32        19, 6, 188
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_KMCNT      0

    BUILD_UNPACK_WIN
    BUILD_DECODE_8_SCALED

    ; Extract hi16 halves and store all 8 fp16s to LDS[k][n]
    R4_V_LSHRREV_B32_E32 28, R_IMM(16), 24
    R4_V_LSHRREV_B32_E32 29, R_IMM(16), 25
    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 26
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 27

    R4_DS_STORE_B16      3, 24, 0                   ; (row0,   col0)
    R4_DS_STORE_B16      3, 28, 256                 ; (row0+1, col0)
    R4_DS_STORE_B16      3, 25, 2048                ; (row0+8, col0)
    R4_DS_STORE_B16      3, 29, 2304                ; (row0+9, col0)
    R4_DS_STORE_B16      3, 26, 16                  ; (row0,   col0+8)
    R4_DS_STORE_B16      3, 30, 272                 ; (row0+1, col0+8)
    R4_DS_STORE_B16      3, 27, 2064                ; (row0+8, col0+8)
    R4_DS_STORE_B16      3, 31, 2320                ; (row0+9, col0+8)

    R4_V_MOV_B32_LIT     32, 4096                   ; 16 rows * 256 B/row
    R4_V_ADD_NC_U32_E32  3,  R_VSRC(3), 32
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(8)
    R4_S_CBRANCH_SCC1    .ph1_loop

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Phase 2: H128 along K (128 rows) * suh[g*128..+127] for all 128 cols
    ;   Load suh[g*128 + 4*lane + 0..3] -> v8..v11 (f32, scaled by HAD_SCALE)
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 4,  R_IMM(3), 1            ; v4 = lane * 8
    R4_S_LSHL_B32        28, 26, R_IMM(8)           ; g * 256
    R4_S_ADD_CO_U32      8,  8,  28
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_GLOBAL_LOAD_B64   28, 4,  8,  0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 8,  R_VSRC(28)
    R4_V_CVT_F32_F16_E32 9,  R_VSRC(30)
    R4_V_CVT_F32_F16_E32 10, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 11, R_VSRC(31)
    R4_V_MUL_F32_E32     8,  23, 8
    R4_V_MUL_F32_E32     9,  23, 9
    R4_V_MUL_F32_E32     10, 23, 10
    R4_V_MUL_F32_E32     11, 23, 11

    ; Base LDS offset for (k = 4*lane, n = wave): (4*lane)*256 + wave*2 = lane*1024 + wave*2
    R4_V_LSHLREV_B32_E32 3,  R_IMM(10), 1           ; lane * 1024
    R4_S_LSHL_B32        28, 16, R_IMM(1)           ; wave * 2
    R4_V_ADD_NC_U32_E32  3,  28, 3                  ; v3 = col_lds_addr

    R4_S_MOV_B32         27, R_IMM(0)               ; c_iter = 0..15 (step 8 cols = 16 B)
.ph2_loop:
    R4_DS_LOAD_U16       24, 3, 0
    R4_DS_LOAD_U16       25, 3, 256
    R4_DS_LOAD_U16       26, 3, 512
    R4_DS_LOAD_U16       27, 3, 768
    R4_S_WAIT_DSCNT      0
    R4_V_CVT_F32_F16_E32 24, R_VSRC(24)
    R4_V_CVT_F32_F16_E32 25, R_VSRC(25)
    R4_V_CVT_F32_F16_E32 26, R_VSRC(26)
    R4_V_CVT_F32_F16_E32 27, R_VSRC(27)

    STQ_FWHT128_V24_27_REG 7

    R4_V_MUL_F32_E32     24, R_VSRC(8),  24
    R4_V_MUL_F32_E32     25, R_VSRC(9),  25
    R4_V_MUL_F32_E32     26, R_VSRC(10), 26
    R4_V_MUL_F32_E32     27, R_VSRC(11), 27

    R4_V_CVT_F16_F32_E32 24, R_VSRC(24)
    R4_V_CVT_F16_F32_E32 25, R_VSRC(25)
    R4_V_CVT_F16_F32_E32 26, R_VSRC(26)
    R4_V_CVT_F16_F32_E32 27, R_VSRC(27)

    R4_DS_STORE_B16      3, 24, 0
    R4_DS_STORE_B16      3, 25, 256
    R4_DS_STORE_B16      3, 26, 512
    R4_DS_STORE_B16      3, 27, 768
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_NC_U32_E32  3,  R_IMM(16), 3           ; next col (+8 cols = +16B)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(16)
    R4_S_CBRANCH_SCC1    .ph2_loop

    R4_S_BARRIER

    ; ========================================================================
    ; Phase 3: H128 along N (128 cols) * svh[nb*128..+127] for all 128 rows k
    ;   Load svh[nb*128 + 4*lane + 0..3] -> v8..v11 (f32, scaled by HAD_SCALE)
    ; ========================================================================
    R4_S_LSHL_B32        28, 2, R_IMM(8)            ; nb * 256
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_GLOBAL_LOAD_B64   28, 4,  10, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 8,  R_VSRC(28)
    R4_V_CVT_F32_F16_E32 9,  R_VSRC(30)
    R4_V_CVT_F32_F16_E32 10, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 11, R_VSRC(31)
    R4_V_MUL_F32_E32     8,  23, 8
    R4_V_MUL_F32_E32     9,  23, 9
    R4_V_MUL_F32_E32     10, 23, 10
    R4_V_MUL_F32_E32     11, 23, 11

    ; Base LDS offset for (k = wave, n = 4*lane): wave*256 + lane*8
    R4_S_LSHL_B32        28, 16, R_IMM(8)
    R4_V_ADD_NC_U32_E32  3,  28, 4                  ; v3 = row_lds_addr

    R4_S_MOV_B32         27, R_IMM(0)               ; k_iter = 0..15 (step 8 rows = 2048B)
.ph3_loop:
    R4_DS_LOAD_B64       28, 3, 0
    R4_S_WAIT_DSCNT      0
    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 24, R_VSRC(28)
    R4_V_CVT_F32_F16_E32 25, R_VSRC(30)
    R4_V_CVT_F32_F16_E32 26, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 27, R_VSRC(31)

    STQ_FWHT128_V24_27_REG 7

    R4_V_MUL_F32_E32     24, R_VSRC(8),  24
    R4_V_MUL_F32_E32     25, R_VSRC(9),  25
    R4_V_MUL_F32_E32     26, R_VSRC(10), 26
    R4_V_MUL_F32_E32     27, R_VSRC(11), 27

    R4_V_CVT_PK_RTZ_F16_F32_E32 28, R_VSRC(24), 25
    R4_V_CVT_PK_RTZ_F16_F32_E32 29, R_VSRC(26), 27
    R4_DS_STORE_B64      3,  28, 0
    R4_S_WAIT_DSCNT      0

    R4_V_MOV_B32_LIT     32, 2048
    R4_V_ADD_NC_U32_E32  3,  R_VSRC(3), 32
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(16)
    R4_S_CBRANCH_SCC1    .ph3_loop

    R4_S_BARRIER

    ; ========================================================================
    ; Phase 4: Quantize each row r in 0..127 across k=0..127 -> 2-bit Lloyd-Max
    ;   LDS holds W_eff[k][r] at k*256 + r*2.
    ;   Each wave handles r = wave + 8 * iter (iter = 0..15).
    ;   Lane l holds k = 4*l + 0..3.
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 3,  R_IMM(10), 1           ; lane * 1024
    R4_S_LSHL_B32        28, 16, R_IMM(1)           ; wave * 2
    R4_V_ADD_NC_U32_E32  3,  28, 3                  ; v3 = lds_addr(k=4*lane, r=wave)

    ; Precompute bit shift within packed word: 2 * (lane & 3) -> v5
    R4_V_AND_B32_E32     5,  R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 5,  R_IMM(1), 5            ; v5 = (lane & 3) * 2 (0,2,4,6)

    ; Precompute store offset for codes word w = lane >> 2 (0..7):
    ;   w < 4  -> 256  + w*4
    ;   w >= 4 -> 2304 + (w-4)*4
    R4_V_LSHRREV_B32_E32 28, R_IMM(2), 1            ; w = 0..7
    R4_V_AND_B32_E32     29, R_IMM(3), 28           ; w & 3
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29           ; (w & 3) * 4
    R4_V_MOV_B32_LIT     30, 256
    R4_V_MOV_B32_LIT     31, 2304
    R4_V_CMP_LE_U32_E32  R_IMM(4), 28
    R4_V_CNDMASK_B32_E32 30, R_VSRC(30), 31
    R4_V_ADD_NC_U32_E32  6,  R_VSRC(30), 29         ; v6 = base word offset in group

    R4_S_MOV_B32_LIT     40, 0x3C000000             ; 1/128 = 0.0078125f
    R4_S_MOV_B32_LIT     41, 0x2EDBE6FF             ; 1e-10f
    R4_S_MOV_B32_LIT     42, 0x80000000             ; f32 sign mask
    R4_S_MOV_B32_LIT     43, 0xBFC00000             ; -1.5f

    R4_S_MOV_B32         27, R_IMM(0)               ; iter = 0..15
    R4_S_MOV_B32         44, 16                     ; s44 = r = wave + 8 * iter
.ph4_loop:
    R4_DS_LOAD_U16       24, 3, 0
    R4_DS_LOAD_U16       25, 3, 256
    R4_DS_LOAD_U16       26, 3, 512
    R4_DS_LOAD_U16       27, 3, 768
    R4_S_WAIT_DSCNT      0
    R4_V_CVT_F32_F16_E32 24, R_VSRC(24)
    R4_V_CVT_F32_F16_E32 25, R_VSRC(25)
    R4_V_CVT_F32_F16_E32 26, R_VSRC(26)
    R4_V_CVT_F32_F16_E32 27, R_VSRC(27)

    ; Sum of squares -> rms = sqrt(ss / 128) -> initial threshold s0 = max(rms, 1e-6)
    R4_V_MUL_F32_E32     28, R_VSRC(24), 24
    R4_V_FMAC_F32_E32    28, R_VSRC(25), 25
    R4_V_FMAC_F32_E32    28, R_VSRC(26), 26
    R4_V_FMAC_F32_E32    28, R_VSRC(27), 27
    R4_WAVE32_SUM_F32    28, 29
    R4_V_MUL_F32_E32     28, 40, 28                 ; ss / 128
    R4_V_MAX_NUM_F32_E32 28, 41, 28                 ; max(1e-6, var)
    R4_V_RSQ_F32_E32     29, R_VSRC(28)             ; 1 / sqrt(var)
    R4_V_MUL_F32_E32     28, R_VSRC(28), 29         ; sqrt(var)
    R4_V_READFIRSTLANE_B32 46, 28                   ; s46 = s0
    R4_S_XOR_B32         47, 46, 42                 ; s47 = -s0

    ; Quantize w0..w3 -> q0..q3 in v20..v23 (values in 0..3)
    QUANT_2BIT_1         20, 24
    QUANT_2BIT_1         21, 25
    QUANT_2BIT_1         22, 26
    QUANT_2BIT_1         23, 27

    ; Least-squares scale: num = sum(w * (q - 1.5)), den = sum((q - 1.5)^2)
    R4_V_CVT_F32_U32_E32 28, R_VSRC(20)
    R4_V_CVT_F32_U32_E32 29, R_VSRC(21)
    R4_V_CVT_F32_U32_E32 30, R_VSRC(22)
    R4_V_CVT_F32_U32_E32 31, R_VSRC(23)
    R4_V_ADD_F32_E32     28, 43, 28
    R4_V_ADD_F32_E32     29, 43, 29
    R4_V_ADD_F32_E32     30, 43, 30
    R4_V_ADD_F32_E32     31, 43, 31

    R4_V_MUL_F32_E32     32, R_VSRC(24), 28
    R4_V_FMAC_F32_E32    32, R_VSRC(25), 29
    R4_V_FMAC_F32_E32    32, R_VSRC(26), 30
    R4_V_FMAC_F32_E32    32, R_VSRC(27), 31
    R4_V_MUL_F32_E32     33, R_VSRC(28), 28
    R4_V_FMAC_F32_E32    33, R_VSRC(29), 29
    R4_V_FMAC_F32_E32    33, R_VSRC(30), 30
    R4_V_FMAC_F32_E32    33, R_VSRC(31), 31

    R4_WAVE32_SUM_F32    32, 34                     ; lane 0: num
    R4_WAVE32_SUM_F32    33, 34                     ; lane 0: den
    R4_V_MAX_NUM_F32_E32 33, 41, 33                 ; max(1e-6, den)
    R4_V_RCP_F32_E32     33, R_VSRC(33)
    R4_V_MUL_F32_E32     32, R_VSRC(32), 33         ; scale_opt
    R4_V_CVT_F16_F32_E32 32, R_VSRC(32)             ; scale_f16 in lane 0

    ; Pack q0..q3 into byte-interleaved u32 per quad (lanes 0,4,8,12,16,20,24,28)
    R4_V_LSHLREV_B32_E32 21, R_IMM(8),  21
    R4_V_LSHLREV_B32_E32 22, R_IMM(16), 22
    R4_V_LSHLREV_B32_E32 23, R_IMM(24), 23
    R4_V_OR_B32_E32      20, R_VSRC(20), 21
    R4_V_OR_B32_E32      22, R_VSRC(22), 23
    R4_V_OR_B32_E32      20, R_VSRC(20), 22
    R4_V_LSHLREV_B32_E32 20, R_VSRC(5), 20          ; shift by 2 * (lane & 3)
    R4_V_MOV_B32_DPP     21, 20, 0x00B1             ; xor 1
    R4_V_OR_B32_E32      20, R_VSRC(20), 21
    R4_V_MOV_B32_DPP     21, 20, 0x004E             ; xor 2
    R4_V_OR_B32_E32      20, R_VSRC(20), 21         ; packed word in lanes 4*w

    ; Lane 0 writes scales[r] at W_2bit + r*2
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 48, S_VCC_LO
    R4_S_LSHL_B32        49, 44, R_IMM(1)
    R4_V_MOV_B32_E32     34, 49
    R4_GLOBAL_STORE_B16  34, 32, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 48

    ; Lanes (lane & 3) == 0 write 8 packed words at W_2bit + base_w + r*16
    R4_V_AND_B32_E32     34, R_IMM(3), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 34
    R4_S_AND_SAVEEXEC_B32 48, S_VCC_LO
    R4_S_LSHL_B32        49, 44, R_IMM(4)           ; r * 16
    R4_V_ADD_NC_U32_E32  34, 49, 6
    R4_GLOBAL_STORE_B32  34, 20, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 48

    R4_V_ADD_NC_U32_E32  3,  R_IMM(16), 3
    R4_S_ADD_CO_U32      44, 44, R_IMM(8)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(16)
    R4_S_CBRANCH_SCC1    .ph4_loop

    R4_S_ENDPGM
