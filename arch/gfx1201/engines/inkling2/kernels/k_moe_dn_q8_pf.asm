; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_moe_dn_q8_pf.asm
; RDNA4 (gfx1201) Grouped-Expert Prefill MoE Down Q8_0 x Q8_1 WMMA * topk_w.
;
; Grid: 128 experts x 36 row tiles of 64 rows (4608 WGs), block_x = 128.
; 4 waves each own 16 output rows and process 64-token tiles (4 x 16-token
; slabs) via v_wmma_i32_16x16x16_iu8 over K=1152 (9 x 4-block = 128 K steps).
;
; Kernarg (56B):
;   +0x00 u64 part_f32 (F32[B, 8, 2304], slot_stride=9216 B)
;   +0x08 u64 W_q8     (Q8_0[128, 2304, 1152], row=1224 B, exp=2820096 B)
;   +0x10 u64 mid_q8   (Q8_1[B, 8, 36], slot_stride=1440 B)
;   +0x18 u64 topk_w   (F32[B, 8])
;   +0x20 u64 exp_cnt  (U32[128])
;   +0x28 u64 exp_off  (U32[129])
;   +0x30 u64 sorted   (U32[B * 8], packed = (tok << 3) | slot)
; Launch: block_x = 128, grid_x = 128 * 36 * 128, lds_bytes = 10240
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 56, 10240, 104, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B64 3
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

; Scale c_r[0..7] by dx[0..7] in v72..v79 and accumulate dw * (dx * c_r) into a_r.
%macro VOPD_ACC8 2
    R4_V_DUAL_MUL_F32    ((%1)+0), R_VSRC(72), ((%1)+0), ((%1)+1), R_VSRC(73), ((%1)+1)
    R4_V_DUAL_MUL_F32    ((%1)+2), R_VSRC(74), ((%1)+2), ((%1)+3), R_VSRC(75), ((%1)+3)
    R4_V_DUAL_MUL_F32    ((%1)+4), R_VSRC(76), ((%1)+4), ((%1)+5), R_VSRC(77), ((%1)+5)
    R4_V_DUAL_MUL_F32    ((%1)+6), R_VSRC(78), ((%1)+6), ((%1)+7), R_VSRC(79), ((%1)+7)
    R4_V_DUAL_FMAC_F32   ((%2)+0), R_VSRC(96), ((%1)+0), ((%2)+1), R_VSRC(97), ((%1)+1)
    R4_V_DUAL_FMAC_F32   ((%2)+2), R_VSRC(96), ((%1)+2), ((%2)+3), R_VSRC(97), ((%1)+3)
    R4_V_DUAL_FMAC_F32   ((%2)+4), R_VSRC(96), ((%1)+4), ((%2)+5), R_VSRC(97), ((%1)+5)
    R4_V_DUAL_FMAC_F32   ((%2)+6), R_VSRC(96), ((%1)+6), ((%2)+7), R_VSRC(97), ((%1)+7)
%endmacro

; Q8_0 k-step b (0..3) over up to 4 M-slabs (136 B/row in LDS_X).
%macro WMMA_Q8_BLK_BM64 2           ; b (0..3), wait_cnt (9,6,3,0)
    %assign _b   (%1)
    %assign _w0  (56 + _b * 4)
    %assign _w1  (58 + _b * 4)
    %assign _ao  (_b * 32)
    %assign _do  (_b * 256)

    R4_S_WAIT_LOADCNT    (%2)
    R4_V_CVT_F32_F16_E32 96, R_VSRC(52 + _b)
    R4_V_MOV_B32_E32     97, R_VSRC(96)

    R4_DS_LOAD_B64       72, 1, (_ao + 0)
    R4_DS_LOAD_B64       74, 1, (_ao + 16)
    R4_S_CMP_LT_U32      R_IMM(16), 33
    R4_S_CBRANCH_SCC0    %%m0_only
    R4_DS_LOAD_B64       76, 1, (_ao + 2176)
    R4_DS_LOAD_B64       78, 1, (_ao + 2176 + 16)
    R4_S_WAIT_DSCNT      2
    R4_V_WMMA_I32_16X16X16_I8 80, R_VSRC(72), R_VSRC(_w0), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 80, R_VSRC(74), R_VSRC(_w1), R_VSRC(80)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 88, R_VSRC(76), R_VSRC(_w0), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 88, R_VSRC(78), R_VSRC(_w1), R_VSRC(88)

    R4_DS_LOAD_B128      72, 2, (_do + 0)
    R4_DS_LOAD_B128      76, 2, (_do + 16)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (80 + _r), R_VSRC(80 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    VOPD_ACC8            80, 8

    R4_DS_LOAD_B128      72, 2, (_do + 64)
    R4_DS_LOAD_B128      76, 2, (_do + 80)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (88 + _r), R_VSRC(88 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    VOPD_ACC8            88, 16

    R4_S_CMP_LT_U32      R_IMM(32), 33
    R4_S_CBRANCH_SCC0    %%blk_done

    R4_DS_LOAD_B64       72, 1, (_ao + 4352)
    R4_DS_LOAD_B64       74, 1, (_ao + 4352 + 16)
    R4_S_CMP_LT_U32      R_IMM(48), 33
    R4_S_CBRANCH_SCC0    %%m2_only
    R4_DS_LOAD_B64       76, 1, (_ao + 6528)
    R4_DS_LOAD_B64       78, 1, (_ao + 6528 + 16)
    R4_S_WAIT_DSCNT      2
    R4_V_WMMA_I32_16X16X16_I8 80, R_VSRC(72), R_VSRC(_w0), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 80, R_VSRC(74), R_VSRC(_w1), R_VSRC(80)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 88, R_VSRC(76), R_VSRC(_w0), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 88, R_VSRC(78), R_VSRC(_w1), R_VSRC(88)

    R4_DS_LOAD_B128      72, 2, (_do + 128)
    R4_DS_LOAD_B128      76, 2, (_do + 144)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (80 + _r), R_VSRC(80 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    VOPD_ACC8            80, 24

    R4_DS_LOAD_B128      72, 2, (_do + 192)
    R4_DS_LOAD_B128      76, 2, (_do + 208)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (88 + _r), R_VSRC(88 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    VOPD_ACC8            88, 32
    R4_S_BRANCH          %%blk_done

%%m0_only:
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 80, R_VSRC(72), R_VSRC(_w0), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 80, R_VSRC(74), R_VSRC(_w1), R_VSRC(80)
    R4_DS_LOAD_B128      72, 2, (_do + 0)
    R4_DS_LOAD_B128      76, 2, (_do + 16)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (80 + _r), R_VSRC(80 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    VOPD_ACC8            80, 8
    R4_S_BRANCH          %%blk_done

%%m2_only:
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 80, R_VSRC(72), R_VSRC(_w0), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 80, R_VSRC(74), R_VSRC(_w1), R_VSRC(80)
    R4_DS_LOAD_B128      72, 2, (_do + 128)
    R4_DS_LOAD_B128      76, 2, (_do + 144)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (80 + _r), R_VSRC(80 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    VOPD_ACC8            80, 24
%%blk_done:
%endmacro

%macro LOAD_X_SLAB 5
%if (%1) > 0
    R4_S_CMP_LT_U32      R_IMM((%1) * 16), 33
    R4_S_CBRANCH_SCC0    %%skip_ld
%endif
    R4_V_MOV_B32_E32     ((%4)+0), R_IMM(0)
    R4_V_MOV_B32_E32     ((%4)+1), R_IMM(0)
    R4_V_MOV_B32_E32     ((%4)+2), R_IMM(0)
    R4_V_MOV_B32_E32     ((%4)+3), R_IMM(0)
    R4_V_MOV_B32_E32     (%5),     R_IMM(0)
%if (%1) == 0
    R4_V_CMP_GT_U32_E32  33, 40
%else
    R4_V_ADD_NC_U32_E32  96, R_IMM((%1) * 16), 40
    R4_V_CMP_GT_U32_E32  33, 96
%endif
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_GLOBAL_LOAD_B128  (%4), (%3), 26, 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 41, S_VCC_LO
    R4_GLOBAL_LOAD_B32   (%5), (%2), 26, 0
    R4_S_MOV_B32         S_EXEC_LO, 40
%%skip_ld:
%endmacro

%macro STORE_X_SLAB 3
%if (%1) > 0
    R4_S_CMP_LT_U32      R_IMM((%1) * 16), 33
    R4_S_CBRANCH_SCC0    %%skip_st
%endif
    R4_DS_STORE_B64      5, ((%2)+0), ((%1) * 2176 + 0)
    R4_DS_STORE_B64      5, ((%2)+2), ((%1) * 2176 + 8)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_DS_STORE_B32      6, (%3), ((%1) * 64)
    R4_S_MOV_B32         S_EXEC_LO, 40
%%skip_st:
%endmacro

%macro STORE_DN_SLAB 2
%if (%1) > 0
    R4_S_CMP_LT_U32      R_IMM((%1) * 16), 33
    R4_S_CBRANCH_SCC0    .epi_done
%endif
    R4_DS_LOAD_B128      68, 66, ((%1) * 64 + 0)
    R4_DS_LOAD_B128      72, 66, ((%1) * 64 + 16)
    R4_DS_LOAD_B128      76, 66, (256 + (%1) * 64 + 0)
    R4_DS_LOAD_B128      80, 66, (256 + (%1) * 64 + 16)
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 8
    R4_V_CMP_GT_U32_E32  33, 67
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_V_MUL_F32_E32     84, R_VSRC((%2) + _r), (76 + _r)
    R4_V_MUL_LO_U32      85, R_VSRC(68 + _r), 37
    R4_V_ADD_NC_U32_E32  85, R_VSRC(85), 65
    R4_GLOBAL_STORE_B32  85, 84, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 40
    R4_V_ADD_NC_U32_E32  67, R_IMM(1), 67
%assign _r (_r + 1)
%endrep
%if (%1) < 3
    R4_V_ADD_NC_U32_E32  67, R_IMM(8), 67
%endif
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = e * 36 + r_tile
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=part, s[6:7]=W, s[8:9]=mid, s[10:11]=w
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=cnt, s[14:15]=off
    R4_S_LOAD_B64        16, 0, 48                  ; s[16:17]=sorted
    R4_S_WAIT_KMCNT      0

    ; Exact divmod by 36: s18 = e (0..127), s19 = r_tile (0..35)
    R4_COLL_S_MUL_HI_U32_LIT 18, 2, 0xE38E38E4
    R4_S_LSHR_B32        18, 18, R_IMM(5)
    R4_S_MUL_I32         19, 18, R_IMM(36)
    R4_S_SUB_CO_U32      19, 2, 19

    R4_S_LSHL_B32        20, 18, R_IMM(2)
    R4_S_ADD_CO_U32      12, 12, 20
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 20
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        20, 12, 0                  ; s20 = exp_cnt[e]
    R4_S_LOAD_B32        21, 14, 0                  ; s21 = exp_off[e]
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; Wave geometry: row_base = r_tile * 64 + wave_id * 16
    R4_V_LSHRREV_B32_E32 50, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 35, 50                   ; s35 = wave_id (0..3)
    R4_S_LSHL_B32        40, 19, R_IMM(6)
    R4_S_LSHL_B32        41, 35, R_IMM(4)
    R4_S_ADD_CO_U32      40, 40, 41                 ; row_base

    ; W_wave_base = W_q8 + e * 2820096 + row_base * 1224 -> s[22:23]
    R4_S_MOV_B32_LIT     41, 2820096
    R4_S_MUL_I32         42, 18, 41
    R4_S_MUL_HI_U32      43, 18, 41
    R4_S_ADD_CO_U32      22, 6, 42
    R4_S_ADD_CO_CI_U32   23, 7, 43

    R4_S_MOV_B32_LIT     41, 1224
    R4_S_MUL_I32         42, 40, 41
    R4_S_ADD_CO_U32      22, 22, 42
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)

    ; part_f32 += row_base * 4 -> s[4:5]
    R4_S_LSHL_B32        42, 40, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 42
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Per-lane WMMA and weight offsets
    R4_V_AND_B32_E32     50, R_IMM(31), 0           ; lane
    R4_V_AND_B32_E32     51, R_IMM(15), 50          ; col (0..15)
    R4_V_LSHRREV_B32_E32 52, R_IMM(4), 50           ; k_half (0 or 1)

    ; LDS_X at [512..9215] (64 x 136 B), LDS_DX at [9216..10239] (4 x 256 B)
    R4_S_MOV_B32_LIT     40, 136
    R4_V_MUL_LO_U32      1, R_VSRC(51), 40
    R4_V_LSHLREV_B32_E32 53, R_IMM(3), 52
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 53
    R4_V_MOV_B32_LIT     53, 512
    R4_V_ADD_NC_U32_E32  1, R_VSRC(53), 1

    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 52
    R4_V_MOV_B32_LIT     53, 9216
    R4_V_ADD_NC_U32_E32  2, R_VSRC(53), 2

    ; v3 = col * 1224; v4 = v3 + 2 + k_half * 8
    R4_S_MOV_B32_LIT     40, 1224
    R4_V_MUL_LO_U32      3, R_VSRC(51), 40
    R4_V_LSHLREV_B32_E32 53, R_IMM(3), 52
    R4_V_ADD_NC_U32_E32  53, R_IMM(2), 53
    R4_V_ADD_NC_U32_E32  4, R_VSRC(3), 53

    ; Cooperative X load addressing: t_local = tid >> 3 (v40), s_sub = tid & 7
    R4_V_LSHRREV_B32_E32 40, R_IMM(3), 0
    R4_V_AND_B32_E32     50, R_IMM(7), 0            ; s_sub (0..7)
    R4_V_LSHRREV_B32_E32 51, R_IMM(1), 50           ; q8_blk (0..3)
    R4_V_AND_B32_E32     7, R_IMM(1), 50            ; q8_half (0 or 1)

    ; v5 = 512 + t_local * 136 + s_sub * 16
    R4_S_MOV_B32_LIT     40, 136
    R4_V_MUL_LO_U32      5, R_VSRC(40), 40
    R4_V_LSHLREV_B32_E32 52, R_IMM(4), 50
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 52
    R4_V_MOV_B32_LIT     52, 512
    R4_V_ADD_NC_U32_E32  5, R_VSRC(52), 5

    ; v6 = 9216 + q8_blk * 256 + t_local * 4
    R4_V_LSHLREV_B32_E32 6, R_IMM(8), 51
    R4_V_LSHLREV_B32_E32 52, R_IMM(2), 40
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 52
    R4_V_MOV_B32_LIT     52, 9216
    R4_V_ADD_NC_U32_E32  6, R_VSRC(52), 6

    R4_S_MOV_B32_LIT     48, 136                    ; 4 * 34 B W step
    R4_S_MOV_B32_LIT     49, 160                    ; 4 * 40 B X step
    R4_S_MOV_B32_LIT     37, 9216

    R4_S_MOV_B32         32, R_IMM(0)               ; m0 = 0, 64, ... < cnt

.tile_loop:
    R4_S_SUB_CO_U32      33, 20, 32
    R4_S_CMP_LT_U32      33, R_IMM(64)
    R4_S_CBRANCH_SCC1    .tn_ok
    R4_S_MOV_B32         33, R_IMM(64)
.tn_ok:

    ; Threads 0..tile_n-1 load packed and topk_w into LDS[0..511]
    R4_V_CMP_GT_U32_E32  33, 0
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_pk
    R4_S_ADD_CO_U32      41, 21, 32
    R4_V_ADD_NC_U32_E32  68, 41, 0
    R4_V_LSHLREV_B32_E32 68, R_IMM(2), 68
    R4_GLOBAL_LOAD_B32   69, 68, 16, 0              ; packed
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 70, R_IMM(2), 69
    R4_GLOBAL_LOAD_B32   71, 70, 10, 0              ; topk_w[packed]
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 68, R_IMM(2), 0
    R4_DS_STORE_B32      68, 69, 0
    R4_DS_STORE_B32      68, 71, 256
    R4_S_WAIT_DSCNT      0
.skip_pk:
    R4_S_MOV_B32         S_EXEC_LO, 40
    R4_S_BARRIER

    ; Per-thread mid_q8 offsets for all 4 slabs -> v[41:48]
    R4_V_LSHLREV_B32_E32 68, R_IMM(2), 40
    R4_DS_LOAD_B32       69, 68, 0
    R4_DS_LOAD_B32       70, 68, 64
    R4_DS_LOAD_B32       71, 68, 128
    R4_DS_LOAD_B32       72, 68, 192
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     73, R_IMM(7), 0
    R4_V_LSHRREV_B32_E32 73, R_IMM(1), 73
    R4_V_MUL_LO_U32      73, R_VSRC(73), R_IMM(40)
    R4_V_LSHLREV_B32_E32 74, R_IMM(4), 7

    R4_S_MOV_B32_LIT     40, 1440
    R4_V_MUL_LO_U32      41, R_VSRC(69), 40
    R4_V_ADD_NC_U32_E32  41, R_VSRC(41), 73
    R4_V_ADD_NC_U32_E32  42, R_VSRC(41), 74

    R4_V_MUL_LO_U32      43, R_VSRC(70), 40
    R4_V_ADD_NC_U32_E32  43, R_VSRC(43), 73
    R4_V_ADD_NC_U32_E32  44, R_VSRC(43), 74

    R4_V_MUL_LO_U32      45, R_VSRC(71), 40
    R4_V_ADD_NC_U32_E32  45, R_VSRC(45), 73
    R4_V_ADD_NC_U32_E32  46, R_VSRC(45), 74

    R4_V_MUL_LO_U32      47, R_VSRC(72), 40
    R4_V_ADD_NC_U32_E32  47, R_VSRC(47), 73
    R4_V_ADD_NC_U32_E32  48, R_VSRC(47), 74

%assign _r 8
%rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         24, 22                     ; W_cur
    R4_S_MOV_B32         25, 23
    R4_S_MOV_B32         26, 8                      ; mid_cur
    R4_S_MOV_B32         27, 9
    R4_S_MOV_B32         34, R_IMM(0)               ; k_iter = 0..8

.k_loop:
    LOAD_X_SLAB          0, 41, 42, 72, 92
    LOAD_X_SLAB          1, 43, 44, 76, 93
    LOAD_X_SLAB          2, 45, 46, 80, 94
    LOAD_X_SLAB          3, 47, 48, 84, 95

    ; Overlap all 4 Q8_0 weight block loads (12 loads) with X LDS staging
%assign _b 0
%rep 4
    R4_GLOBAL_LOAD_U16   (52 + _b), 3, 24, (_b * 34)
    R4_GLOBAL_LOAD_B64   (56 + _b * 4), 4, 24, (_b * 34)
    R4_GLOBAL_LOAD_B64   (58 + _b * 4), 4, 24, (_b * 34 + 16)
%assign _b (_b + 1)
%endrep

    R4_S_WAIT_LOADCNT    12

    STORE_X_SLAB         0, 72, 92
    STORE_X_SLAB         1, 76, 93
    STORE_X_SLAB         2, 80, 94
    STORE_X_SLAB         3, 84, 95

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    WMMA_Q8_BLK_BM64     0, 9
    WMMA_Q8_BLK_BM64     1, 6
    WMMA_Q8_BLK_BM64     2, 3
    WMMA_Q8_BLK_BM64     3, 0

    R4_S_BARRIER

    R4_S_ADD_CO_U32      24, 24, 48
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, 49
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_CMP_LT_U32      34, R_IMM(9)
    R4_S_CBRANCH_SCC1    .k_loop

    ; Epilogue: scale by topk_w and scatter to part_f32[packed, row]
    R4_V_AND_B32_E32     65, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 66, R_IMM(4), 65           ; k_half
    R4_V_AND_B32_E32     65, R_IMM(15), 65          ; col
    R4_V_LSHLREV_B32_E32 65, R_IMM(2), 65           ; col * 4
    R4_V_LSHLREV_B32_E32 67, R_IMM(3), 66           ; local_tok = k_half * 8
    R4_V_LSHLREV_B32_E32 66, R_IMM(5), 66           ; k_half * 32

    STORE_DN_SLAB        0, 8
    STORE_DN_SLAB        1, 16
    STORE_DN_SLAB        2, 24
    STORE_DN_SLAB        3, 32

.epi_done:
    R4_S_BARRIER
    R4_S_ADD_CO_U32      32, 32, R_IMM(64)
    R4_S_CMP_LT_U32      32, 20
    R4_S_CBRANCH_SCC1    .tile_loop

.done:
    R4_S_ENDPGM
