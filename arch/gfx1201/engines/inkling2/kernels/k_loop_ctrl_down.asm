; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_loop_ctrl_down.asm
; Loop controller down-projection: z[tok, r] = dot(W_h[r], RMSNorm_0(h))
;                                            + dot(W_m[r], RMSNorm_0(m)).
;
; Kernarg (40B):
;   +0x00 u64 z_out   (F32[B, 64])
;   +0x08 u64 h_f32   (F32[B, 2304])
;   +0x10 u64 m_f32   (F32[B, 2304])
;   +0x18 u64 W_down  (F32[64, 4608])
;   +0x20 u32 B
;   +0x24 u32 pad
;
; Launch:
;   B <= 16: block_x = 192, grid_x = 64 * 192,               lds_bytes = 1024
;   B >  16: block_x = 256, grid_x = ((B + 7) >> 3) * 2 * 256, lds_bytes = 8192
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%define IK_D_MODEL          2304
%define F32_INV_2304        0x39E38E39
%define F32_EPS_1E6         0x358637BD

; GFX12/GFX1151 ds_load_b128 vdst[0:3], vaddr, offset16
%macro DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

; Reduce 4 VGPRs across Wave32 into lane 0 using 4 temps and v_lane16 (=64)
%macro WAVE32_SUM_F32_X4 9          ; v0, v1, v2, v3, t0, t1, t2, t3, v_l16
    %assign _r 0
    %rep 4
        %if _r == 0
            %define _vr %1
        %elif _r == 1
            %define _vr %2
        %elif _r == 2
            %define _vr %3
        %else
            %define _vr %4
        %endif
        R4_V_ADD_F32_DPP     _vr, _vr, _vr, 0x00B1
        R4_V_ADD_F32_DPP     _vr, _vr, _vr, 0x004E
        R4_V_ADD_F32_DPP     _vr, _vr, _vr, 0x0164
        R4_V_ADD_F32_DPP     _vr, _vr, _vr, 0x0168
        %assign _r _r + 1
    %endrep
    R4_DS_BPERMUTE_B32   %5, %9, %1
    R4_DS_BPERMUTE_B32   %6, %9, %2
    R4_DS_BPERMUTE_B32   %7, %9, %3
    R4_DS_BPERMUTE_B32   %8, %9, %4
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     %1, R_VSRC(%1), %5
    R4_V_ADD_F32_E32     %2, R_VSRC(%2), %6
    R4_V_ADD_F32_E32     %3, R_VSRC(%3), %7
    R4_V_ADD_F32_E32     %4, R_VSRC(%4), %8
%endmacro

RDNA4_KERNEL_DESC 256, 40, 0, 120, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=z, s[6:7]=h, s[8:9]=m, s[10:11]=W_down
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = B
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit_all

    ; Dispatch on B: B > 16 uses 256-thread 32x8 tiled path, B <= 16 uses 192-thread path
    R4_S_CMP_LT_U32      R_IMM(16), 12
    R4_S_CBRANCH_SCC1    .prefill_256

; ============================================================================
; Small-B path (B <= 16): block_x = 192 (6 waves), grid_x = 64 * 192,
; lds_bytes = 1024. 192 lanes * 4 floats * 3 iterations = 2304.
; ============================================================================
    R4_S_CMP_LT_U32      2, R_IMM(64)
    R4_S_CBRANCH_SCC1    .sb_r_ok
    R4_S_ENDPGM
.sb_r_ok:
    R4_S_MOV_B32         15, 2                      ; s15 = r (0..63)

    ; W_h = W_down + r * 18432; W_m = W_h + 9216
    R4_S_MOV_B32_LIT     16, (2 * IK_D_MODEL) * 4
    R4_S_MUL_I32         16, 15, 16
    R4_S_ADD_CO_U32      10, 10, 16                 ; s[10:11] = W_h
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MOV_B32_LIT     16, IK_D_MODEL * 4
    R4_S_ADD_CO_U32      18, 10, 16                 ; s[18:19] = W_m
    R4_S_ADD_CO_CI_U32   19, 11, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (0..3056)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave_id (0..5)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)

    R4_S_CMP_EQ_U32      12, R_IMM(1)
    R4_S_CBRANCH_SCC0    .sb_batch

; --- B == 1 path (3 b128 iterations, unrolled) ---
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; ss_h
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; ss_m
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; dot_h
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; dot_m
    R4_S_MOV_B32_LIT     17, 3072                   ; 192 lanes * 16 B
    R4_V_ADD_NC_U32_E32  24, 17, 1                  ; iter 1 offset
    R4_V_ADD_NC_U32_E32  25, 17, 24                 ; iter 2 offset

    ; Issue iter 0 and iter 1 loads together
    R4_GLOBAL_LOAD_B128  8, 1, 6, 0                 ; h0
    R4_GLOBAL_LOAD_B128  12, 1, 8, 0                ; m0
    R4_GLOBAL_LOAD_B128  16, 1, 10, 0               ; Wh0
    R4_GLOBAL_LOAD_B128  20, 1, 18, 0               ; Wm0

    R4_GLOBAL_LOAD_B128  28, 24, 6, 0               ; h1
    R4_GLOBAL_LOAD_B128  32, 24, 8, 0               ; m1
    R4_GLOBAL_LOAD_B128  36, 24, 10, 0              ; Wh1
    R4_GLOBAL_LOAD_B128  40, 24, 18, 0              ; Wm1
    R4_S_WAIT_LOADCNT    4

    %assign _e 0
    %rep 4
        R4_V_FMAC_F32_E32    4, R_VSRC(8 + _e), 8 + _e
        R4_V_FMAC_F32_E32    5, R_VSRC(12 + _e), 12 + _e
        R4_V_FMAC_F32_E32    6, R_VSRC(16 + _e), 8 + _e
        R4_V_FMAC_F32_E32    7, R_VSRC(20 + _e), 12 + _e
        %assign _e _e + 1
    %endrep

    ; Issue iter 2 while finishing iter 1
    R4_GLOBAL_LOAD_B128  8, 25, 6, 0                ; h2
    R4_GLOBAL_LOAD_B128  12, 25, 8, 0               ; m2
    R4_GLOBAL_LOAD_B128  16, 25, 10, 0              ; Wh2
    R4_GLOBAL_LOAD_B128  20, 25, 18, 0              ; Wm2
    R4_S_WAIT_LOADCNT    4

    %assign _e 0
    %rep 4
        R4_V_FMAC_F32_E32    4, R_VSRC(28 + _e), 28 + _e
        R4_V_FMAC_F32_E32    5, R_VSRC(32 + _e), 32 + _e
        R4_V_FMAC_F32_E32    6, R_VSRC(36 + _e), 28 + _e
        R4_V_FMAC_F32_E32    7, R_VSRC(40 + _e), 32 + _e
        %assign _e _e + 1
    %endrep

    R4_S_WAIT_LOADCNT    0
    %assign _e 0
    %rep 4
        R4_V_FMAC_F32_E32    4, R_VSRC(8 + _e), 8 + _e
        R4_V_FMAC_F32_E32    5, R_VSRC(12 + _e), 12 + _e
        R4_V_FMAC_F32_E32    6, R_VSRC(16 + _e), 8 + _e
        R4_V_FMAC_F32_E32    7, R_VSRC(20 + _e), 12 + _e
        %assign _e _e + 1
    %endrep

    R4_V_MOV_B32_E32     12, R_IMM(64)
    WAVE32_SUM_F32_X4    4, 5, 6, 7, 8, 9, 10, 11, 12

    ; Lane 0 of wave w (0..5) writes LDS[w*16 + {0,4,8,12}]
    R4_V_LSHLREV_B32_E32 12, R_IMM(4), 2
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_COLL_DS_STORE_B128 12, 4, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit_all

    R4_V_MOV_B32_E32     12, R_IMM(0)
    DS_LOAD_B128         4, 12, 0                   ; w0
    DS_LOAD_B128         8, 12, 16                  ; w1
    DS_LOAD_B128         16, 12, 32                 ; w2
    DS_LOAD_B128         20, 12, 48                 ; w3
    DS_LOAD_B128         24, 12, 64                 ; w4
    DS_LOAD_B128         28, 12, 80                 ; w5
    R4_S_WAIT_DSCNT      0

    %assign _k 0
    %rep 4
        R4_V_ADD_F32_E32     4 + _k, R_VSRC(4 + _k), 8 + _k
        R4_V_ADD_F32_E32     16 + _k, R_VSRC(16 + _k), 20 + _k
        R4_V_ADD_F32_E32     24 + _k, R_VSRC(24 + _k), 28 + _k
        R4_V_ADD_F32_E32     4 + _k, R_VSRC(4 + _k), 16 + _k
        R4_V_ADD_F32_E32     4 + _k, R_VSRC(4 + _k), 24 + _k
        %assign _k _k + 1
    %endrep

    R4_V_MUL_F32_LIT     4, F32_INV_2304, 4
    R4_V_ADD_F32_LIT     4, F32_EPS_1E6, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)

    R4_V_MUL_F32_LIT     5, F32_INV_2304, 5
    R4_V_ADD_F32_LIT     5, F32_EPS_1E6, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    R4_V_MUL_F32_E32     6, R_VSRC(6), 4
    R4_V_FMAC_F32_E32    6, R_VSRC(7), 5

    R4_S_LSHL_B32        16, 15, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  12, 6, 4, 0
    R4_S_ENDPGM

; --- Batched small-B path (2 <= B <= 16, 3 b128 iterations per 8 tokens) ---
.sb_batch:
    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = t_base
    R4_S_MOV_B32_LIT     21, IK_D_MODEL * 4         ; s21 = 9216
    R4_S_MOV_B32_LIT     22, 3072                   ; s22 = 192 * 16 B
    R4_S_SUB_CO_U32      23, 12, R_IMM(1)           ; s23 = B - 1

.b8_pass:
    R4_S_SUB_CO_U32      13, 12, 14
    R4_S_CMP_LT_U32      R_IMM(8), 13
    R4_S_CBRANCH_SCC0    .b8_ntok_ok
    R4_S_MOV_B32         13, R_IMM(8)
.b8_ntok_ok:

    %assign _t 0
    %rep 8
        R4_S_ADD_CO_U32      16, 14, R_IMM(_t)
        R4_S_CMP_LT_U32      23, 16
        R4_S_CBRANCH_SCC0    .b8_cl_%+_t
        R4_S_MOV_B32         16, 23
.b8_cl_%+_t:
        R4_S_MUL_I32         24 + _t, 16, 21
        %assign _t _t + 1
    %endrep

    %assign _a 20
    %rep 32
        R4_V_MOV_B32_E32     _a, R_IMM(0)
        %assign _a _a + 1
    %endrep

    R4_V_MOV_B32_E32     52, R_VSRC(1)              ; v52 = k_off
    R4_S_MOV_B32         16, R_IMM(0)               ; j = 0..2

.b8_lp:
    R4_GLOBAL_LOAD_B128  4, 52, 10, 0               ; W_h[0..3]
    R4_GLOBAL_LOAD_B128  8, 52, 18, 0               ; W_m[0..3]

    R4_V_ADD_NC_U32_E32  53, 24, 52
    R4_GLOBAL_LOAD_B128  12, 53, 6, 0
    R4_GLOBAL_LOAD_B128  16, 53, 8, 0

    %assign _t 0
    %rep 8
        %if (_t & 1) == 0
            %define _vh 12
            %define _vm 16
            %define _vhn 54
            %define _vmn 58
        %else
            %define _vh 54
            %define _vm 58
            %define _vhn 12
            %define _vmn 16
        %endif
        %if _t < 7
            R4_V_ADD_NC_U32_E32  53, 24 + _t + 1, 52
            R4_GLOBAL_LOAD_B128  _vhn, 53, 6, 0
            R4_GLOBAL_LOAD_B128  _vmn, 53, 8, 0
            R4_S_WAIT_LOADCNT    2
        %else
            R4_S_WAIT_LOADCNT    0
        %endif
        %assign _e 0
        %rep 4
            R4_V_FMAC_F32_E32    20 + _t, R_VSRC(_vh + _e), _vh + _e
            R4_V_FMAC_F32_E32    28 + _t, R_VSRC(_vm + _e), _vm + _e
            R4_V_FMAC_F32_E32    36 + _t, R_VSRC(4 + _e), _vh + _e
            R4_V_FMAC_F32_E32    44 + _t, R_VSRC(8 + _e), _vm + _e
            %assign _e _e + 1
        %endrep
        %assign _t _t + 1
    %endrep

    R4_V_ADD_NC_U32_E32  52, 22, 52
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_LT_U32      16, R_IMM(3)
    R4_S_CBRANCH_SCC1    .b8_lp

    R4_V_MOV_B32_E32     8, R_IMM(64)
    %assign _g 0
    %rep 8
        WAVE32_SUM_F32_X4    20 + _g*4, 21 + _g*4, 22 + _g*4, 23 + _g*4, 4, 5, 6, 7, 8
        %assign _g _g + 1
    %endrep

    ; Lane 0 of wave w (0..5) writes 32 floats (128 B) to LDS[w * 128] (768 B total)
    R4_V_LSHLREV_B32_E32 12, R_IMM(7), 2
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    %assign _g 0
    %rep 8
        R4_COLL_DS_STORE_B128 12, 20 + _g*4, _g*16
        %assign _g _g + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Lanes 0..ntok-1 sum all 6 waves and write z_out[(t_base + tid)*64 + r]
    R4_V_CMP_GT_U32_E32  13, 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .b8_after_store

    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 0            ; tid * 4
    R4_DS_LOAD_B32       4, 12, 0
    R4_DS_LOAD_B32       5, 12, 32
    R4_DS_LOAD_B32       6, 12, 64
    R4_DS_LOAD_B32       7, 12, 96
    %assign _w 1
    %rep 5
        R4_DS_LOAD_B32       8,  12, _w * 128 + 0
        R4_DS_LOAD_B32       9,  12, _w * 128 + 32
        R4_DS_LOAD_B32       10, 12, _w * 128 + 64
        R4_DS_LOAD_B32       11, 12, _w * 128 + 96
        R4_S_WAIT_DSCNT      0
        R4_V_ADD_F32_E32     4, R_VSRC(4), 8
        R4_V_ADD_F32_E32     5, R_VSRC(5), 9
        R4_V_ADD_F32_E32     6, R_VSRC(6), 10
        R4_V_ADD_F32_E32     7, R_VSRC(7), 11
        %assign _w _w + 1
    %endrep

    R4_V_MUL_F32_LIT     4, F32_INV_2304, 4
    R4_V_ADD_F32_LIT     4, F32_EPS_1E6, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)

    R4_V_MUL_F32_LIT     5, F32_INV_2304, 5
    R4_V_ADD_F32_LIT     5, F32_EPS_1E6, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    R4_V_MUL_F32_E32     6, R_VSRC(6), 4
    R4_V_FMAC_F32_E32    6, R_VSRC(7), 5

    R4_S_LSHL_B32        16, 14, R_IMM(6)
    R4_S_ADD_CO_U32      16, 16, 15
    R4_S_LSHL_B32        16, 16, R_IMM(2)
    R4_S_ADD_CO_U32      16, 4, 16
    R4_S_ADD_CO_CI_U32   17, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 13, R_IMM(8), 0
    R4_GLOBAL_STORE_B32  13, 6, 16, 0

.b8_after_store:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_ADD_CO_U32      14, 14, R_IMM(8)
    R4_S_CMP_LT_U32      14, 12
    R4_S_CBRANCH_SCC0    .exit_all
    R4_S_BARRIER
    R4_S_BRANCH          .b8_pass

; ============================================================================
; Prefill path (B > 16): block_x = 256, grid_x = ceil(B/8) * 2 * 256,
; lds_bytes = 8192. Each WG computes 32 rows (8 waves x 4 rows/wave) x 8 tokens.
; Wave w loads token w into LDS (4096 B h + 4096 B m) and computes ss_h/ss_m.
; ============================================================================
.prefill_256:
    R4_S_LSHR_B32        13, 2, R_IMM(1)            ; s13 = t_blk = tgid >> 1
    R4_S_AND_B32         14, 2, R_IMM(1)            ; s14 = r_blk = tgid & 1 (0 or 1)
    R4_S_LSHL_B32        13, 13, R_IMM(3)           ; s13 = t0 = t_blk * 8

    R4_S_CMP_LT_U32      13, 12
    R4_S_CBRANCH_SCC1    .pf_t_ok
    R4_S_ENDPGM
.pf_t_ok:
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave (0..7)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)
    R4_V_READFIRSTLANE_B32 15, 2                    ; s15 = wave (0..7)

    ; First row for this wave: r0 = r_blk * 32 + wave * 4 (owns r0..r0+3)
    R4_S_LSHL_B32        14, 14, R_IMM(5)           ; r_blk * 32
    R4_S_LSHL_B32        16, 15, R_IMM(2)           ; wave * 4
    R4_S_ADD_CO_U32      14, 14, 16                 ; s14 = r0

    ; Weight pointers for 4 rows:
    ;   W_h0 = s[10:11], W_m0 = s[18:19]
    ;   W_h1 = s[24:25], W_m1 = s[26:27]
    ;   W_h2 = s[28:29], W_m2 = s[30:31]
    ;   W_h3 = s[32:33], W_m3 = s[34:35]
    R4_S_MOV_B32_LIT     17, IK_D_MODEL * 4         ; s17 = 9216
    R4_S_MOV_B32_LIT     36, (2 * IK_D_MODEL) * 4   ; s36 = 18432
    R4_S_MUL_I32         16, 14, 36
    R4_S_ADD_CO_U32      10, 10, 16                 ; W_h0
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      18, 10, 17                 ; W_m0
    R4_S_ADD_CO_CI_U32   19, 11, R_IMM(0)

    R4_S_ADD_CO_U32      24, 10, 36                 ; W_h1
    R4_S_ADD_CO_CI_U32   25, 11, R_IMM(0)
    R4_S_ADD_CO_U32      26, 24, 17                 ; W_m1
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)

    R4_S_ADD_CO_U32      28, 24, 36                 ; W_h2
    R4_S_ADD_CO_CI_U32   29, 25, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 17                 ; W_m2
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)

    R4_S_ADD_CO_U32      32, 28, 36                 ; W_h3
    R4_S_ADD_CO_CI_U32   33, 29, R_IMM(0)
    R4_S_ADD_CO_U32      34, 32, 17                 ; W_m3
    R4_S_ADD_CO_CI_U32   35, 33, R_IMM(0)

    ; Clamped token for wave w: tok_w = min(t0 + w, B - 1)
    R4_S_SUB_CO_U32      37, 12, R_IMM(1)           ; B - 1
    R4_S_ADD_CO_U32      16, 13, 15
    R4_S_CMP_LT_U32      37, 16
    R4_S_CBRANCH_SCC0    .pf_tw_ok
    R4_S_MOV_B32         16, 37
.pf_tw_ok:
    R4_S_MUL_I32         16, 16, 17
    R4_S_ADD_CO_U32      20, 6, 16                  ; s[20:21] = h_w
    R4_S_ADD_CO_CI_U32   21, 7, R_IMM(0)
    R4_S_ADD_CO_U32      22, 8, 16                  ; s[22:23] = m_w
    R4_S_ADD_CO_CI_U32   23, 9, R_IMM(0)

    ; LDS offsets: v1 = lane*16 (read), v2 = wave*512 + lane*16 (write), v3 = k_off
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 3
    R4_V_LSHLREV_B32_E32 2, R_IMM(9), 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 1
    R4_V_MOV_B32_E32     3, R_VSRC(1)

    ; Zero ss_h (v4), ss_m (v5), dot_h[4][8] (v24..v55), dot_m[4][8] (v56..v87)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    %assign _a 24
    %rep 64
        R4_V_MOV_B32_E32     _a, R_IMM(0)
        %assign _a _a + 1
    %endrep

    R4_S_MOV_B32         16, R_IMM(0)               ; k_tile = 0..17
    R4_S_MOV_B32_LIT     38, 512                    ; 128 floats = 512 B

.pf_lp:
    ; Load h_w, m_w and all 4 rows of W_h, W_m
    R4_GLOBAL_LOAD_B128  6,   3, 20, 0              ; h_w
    R4_GLOBAL_LOAD_B128  10,  3, 22, 0              ; m_w
    R4_GLOBAL_LOAD_B128  88,  3, 10, 0              ; W_h0
    R4_GLOBAL_LOAD_B128  92,  3, 24, 0              ; W_h1
    R4_GLOBAL_LOAD_B128  96,  3, 28, 0              ; W_h2
    R4_GLOBAL_LOAD_B128  100, 3, 32, 0              ; W_h3
    R4_GLOBAL_LOAD_B128  104, 3, 18, 0              ; W_m0
    R4_GLOBAL_LOAD_B128  108, 3, 26, 0              ; W_m1
    R4_GLOBAL_LOAD_B128  112, 3, 30, 0              ; W_m2
    R4_GLOBAL_LOAD_B128  116, 3, 34, 0              ; W_m3
    R4_S_WAIT_LOADCNT    8                          ; wait for h_w, m_w

    R4_COLL_DS_STORE_B128 2, 6,  0                  ; LDS_H[w]
    R4_COLL_DS_STORE_B128 2, 10, 4096               ; LDS_M[w]

    %assign _e 0
    %rep 4
        R4_V_FMAC_F32_E32    4, R_VSRC(6 + _e),  6 + _e
        R4_V_FMAC_F32_E32    5, R_VSRC(10 + _e), 10 + _e
        %assign _e _e + 1
    %endrep

    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_S_BARRIER

    ; Double-buffered LDS reads across 8 tokens, 4 rows per wave (32 FMACs per t)
    DS_LOAD_B128         6,  1, 0                   ; h[0]
    DS_LOAD_B128         10, 1, 4096                ; m[0]

    %assign _t 0
    %rep 8
        %if (_t & 1) == 0
            %define _bh 6
            %define _bm 10
            %define _bhn 14
            %define _bmn 18
        %else
            %define _bh 14
            %define _bm 18
            %define _bhn 6
            %define _bmn 10
        %endif
        %if _t < 7
            DS_LOAD_B128         _bhn, 1, (_t + 1) * 512
            DS_LOAD_B128         _bmn, 1, 4096 + (_t + 1) * 512
            R4_S_WAIT_DSCNT      2
        %else
            R4_S_WAIT_DSCNT      0
        %endif
        %assign _r 0
        %rep 4
            %assign _dh (24 + _t*8 + _r*2)
            %assign _dm (25 + _t*8 + _r*2)
            %assign _wh (88 + _r*4)
            %assign _wm (104 + _r*4)
            R4_V_DUAL_FMAC_F32   _dh, R_VSRC(_wh + 0), _bh + 0, _dm, R_VSRC(_wm + 1), _bm + 1
            R4_V_DUAL_FMAC_F32   _dh, R_VSRC(_wh + 1), _bh + 1, _dm, R_VSRC(_wm + 0), _bm + 0
            R4_V_DUAL_FMAC_F32   _dh, R_VSRC(_wh + 2), _bh + 2, _dm, R_VSRC(_wm + 3), _bm + 3
            R4_V_DUAL_FMAC_F32   _dh, R_VSRC(_wh + 3), _bh + 3, _dm, R_VSRC(_wm + 2), _bm + 2
            %assign _r _r + 1
        %endrep
        %assign _t _t + 1
    %endrep

    R4_S_BARRIER
    R4_V_ADD_NC_U32_E32  3, 38, 3
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_LT_U32      16, R_IMM(18)
    R4_S_CBRANCH_SCC1    .pf_lp

    ; Reduce ss_h (v4) and ss_m (v5) per wave and write inv_rms to LDS[0..63]
    R4_WAVE32_SUM_F32    4, 6
    R4_WAVE32_SUM_F32    5, 6

    R4_V_MUL_F32_LIT     4, F32_INV_2304, 4
    R4_V_ADD_F32_LIT     4, F32_EPS_1E6, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)

    R4_V_MUL_F32_LIT     5, F32_INV_2304, 5
    R4_V_ADD_F32_LIT     5, F32_EPS_1E6, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; restore v3 = lane
    R4_S_LSHL_B32        16, 15, R_IMM(2)           ; wave * 4
    R4_V_MOV_B32_E32     2, 16
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_DS_STORE_B32      2, 4, 0                    ; inv_rms_h[w]
    R4_DS_STORE_B32      2, 5, 32                   ; inv_rms_m[w]
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Reduce all 64 dot accumulators (v24..v87) across Wave32
    R4_V_MOV_B32_E32     10, R_IMM(64)
    %assign _g 0
    %rep 16
        WAVE32_SUM_F32_X4    24 + _g*4, 25 + _g*4, 26 + _g*4, 27 + _g*4, 6, 7, 8, 9, 10
        %assign _g _g + 1
    %endrep

    ; Lane 0 writes 4 rows x min(8, B - t0) tokens to z_out[(t0 + t)*64 + r0 + r]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit_all

    R4_S_SUB_CO_U32      17, 12, 13
    R4_S_CMP_LT_U32      R_IMM(8), 17
    R4_S_CBRANCH_SCC0    .pf_ntok_ok
    R4_S_MOV_B32         17, R_IMM(8)
.pf_ntok_ok:

    R4_S_LSHL_B32        16, 13, R_IMM(6)
    R4_S_ADD_CO_U32      16, 16, 14
    R4_S_LSHL_B32        16, 16, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_V_MOV_B32_E32     2, R_IMM(0)
    DS_LOAD_B128         6,  2, 0                   ; inv_rms_h[0..3]
    DS_LOAD_B128         10, 2, 16                  ; inv_rms_h[4..7]
    DS_LOAD_B128         14, 2, 32                  ; inv_rms_m[0..3]
    DS_LOAD_B128         18, 2, 48                  ; inv_rms_m[4..7]
    R4_S_WAIT_DSCNT      0

    %assign _t 0
    %rep 8
        R4_S_CMP_LT_U32      R_IMM(_t), 17
        R4_S_CBRANCH_SCC0    .exit_all
        %assign _r 0
        %rep 4
            R4_V_MUL_F32_E32     24 + _t*8 + _r*2, R_VSRC(24 + _t*8 + _r*2), 6 + _t
            R4_V_FMAC_F32_E32    24 + _t*8 + _r*2, R_VSRC(25 + _t*8 + _r*2), 14 + _t
            R4_GLOBAL_STORE_B32  2, 24 + _t*8 + _r*2, 4, _t * 256 + _r * 4
            %assign _r _r + 1
        %endrep
        %assign _t _t + 1
    %endrep

.exit_all:
    R4_S_ENDPGM
