; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_attn_res_mix.asm
; Attention-residual state mixing over n_blk (0..4) saved states + cur_norm.
;
; D = 2304 = 9 * 256 (9 floats per lane in registers across all states).
; Kernarg (56B):
;   +0x00 u64 out_base      (plane stride IK_STATE_STRIDE)
;   +0x08 u64 blk_base      (plane stride IK_STATE_STRIDE)
;   +0x10 u64 cur_f32       (F32[B, 2304])
;   +0x18 u64 Q_f32         (F32[n_q, 2304])
;   +0x20 u64 save_norm_dst (F32[B, 2304] or 0)
;   +0x28 u32 B
;   +0x2C u32 n_blk         (0..4)
;   +0x30 u32 n_q           (1, 3, or 4)
;   +0x34 u32 flags         (bit0: cur is already RMSNorm_0)
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 256
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%define IK_D_MODEL          2304
%define IK_STATE_STRIDE     0x0900000
%define F32_INV_2304        0x39E38E39
%define F32_EPS_1E6         0x358637BD
%define F32_INV_SQRT_2304   0x3CAAAAAB
%define F32_LOG2E           0x3FB8AA3B

; Load 9 strided floats (stride 1024 B) from sbase + v1 into vdst..vdst+8
%macro LOAD_9_F32 2             ; vdst_base, sbase
    %assign _i 0
    %rep 9
    R4_GLOBAL_LOAD_B32 (%1 + _i), 1, %2, (_i * 1024)
    %assign _i _i + 1
    %endrep
%endmacro

; Store 9 strided floats (stride 1024 B) from vsrc..vsrc+8 to sbase + v1
%macro STORE_9_F32 2            ; vsrc_base, sbase
    %assign _i 0
    %rep 9
    R4_GLOBAL_STORE_B32 1, (%1 + _i), %2, (_i * 1024)
    %assign _i _i + 1
    %endrep
%endmacro

; Dot 9 floats in v_a..v_a+8 with v_b..v_b+8 into vdst
%macro DOT_9_F32 3              ; vdst, va_base, vb_base
    R4_V_MUL_F32_E32     %1, R_VSRC(%2), %3
    %assign _i 1
    %rep 8
    R4_V_FMAC_F32_E32    %1, R_VSRC(%2 + _i), (%3 + _i)
    %assign _i _i + 1
    %endrep
%endmacro

; Sum 8 wave partials from LDS[slot*32 .. slot*32+28] into vdst (clobbers v64..v67)
%macro SUM_8_LDS 2              ; vdst, slot_idx (0..4)
    %assign _base (%2) * 32
    R4_V_MOV_B32_E32     67, R_IMM(0)
    R4_DS_LOAD_B32       %1, 67, (_base + 0)
    R4_DS_LOAD_B32       64, 67, (_base + 4)
    R4_DS_LOAD_B32       65, 67, (_base + 8)
    R4_DS_LOAD_B32       66, 67, (_base + 12)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     %1, R_VSRC(%1), 64
    R4_V_ADD_F32_E32     65, R_VSRC(65), 66
    R4_V_ADD_F32_E32     %1, R_VSRC(%1), 65
    R4_DS_LOAD_B32       64, 67, (_base + 16)
    R4_DS_LOAD_B32       65, 67, (_base + 20)
    R4_DS_LOAD_B32       66, 67, (_base + 24)
    R4_DS_LOAD_B32       67, 67, (_base + 28)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     64, R_VSRC(64), 65
    R4_V_ADD_F32_E32     66, R_VSRC(66), 67
    R4_V_ADD_F32_E32     64, R_VSRC(64), 66
    R4_V_ADD_F32_E32     %1, R_VSRC(%1), 64
%endmacro

RDNA4_KERNEL_DESC 256, 56, 256, 72, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=blk, s[8:9]=cur, s[10:11]=Q
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=save_dst, s14=B, s15=n_blk
    R4_S_LOAD_B64        16, 0, 48                  ; s16=n_q, s17=flags
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:
    R4_S_OR_B32          18, 12, 13                 ; s18 != 0 iff save_norm_dst != 0

    ; Offset out, blk, cur, save_norm_dst by tok * 9216
    R4_S_MOV_B32_LIT     20, IK_D_MODEL * 4
    R4_S_MUL_I32         20, 2, 20
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 20
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave_id (0..7)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)

    ; Load cur[0..8] into v10..v18
    LOAD_9_F32           10, 8
    R4_S_WAIT_LOADCNT    0

    ; RMSNorm_0(cur, 1e-6) if (flags & 1) == 0
    R4_S_AND_B32         20, 17, R_IMM(1)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .cur_ready

    DOT_9_F32            9, 10, 10
    R4_WAVE32_SUM_F32    9, 64
    R4_V_LSHLREV_B32_E32 64, R_IMM(2), 2
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 21, S_VCC_LO
    R4_DS_STORE_B32      64, 9, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 21
    R4_S_BARRIER

    SUM_8_LDS            9, 0
    R4_V_MUL_F32_LIT     9, F32_INV_2304, 9
    R4_V_ADD_F32_LIT     9, F32_EPS_1E6, 9
    R4_V_RSQ_F32_E32     9, R_VSRC(9)

    %assign _j 0
    %rep 9
    R4_V_MUL_F32_E32     (10 + _j), R_VSRC(10 + _j), 9
    %assign _j _j + 1
    %endrep

.cur_ready:
    ; Optional save_norm_dst store
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .load_blks
    STORE_9_F32          10, 12

.load_blks:
    ; Load up to 4 pre-normalized block states into v19..v54
    R4_S_MOV_B32_LIT     22, IK_STATE_STRIDE
    R4_S_MOV_B32         24, 6
    R4_S_MOV_B32         25, 7

    R4_S_CMP_LT_U32      R_IMM(0), 15
    R4_S_CBRANCH_SCC0    .blks_loaded
    LOAD_9_F32           19, 24

    R4_S_CMP_LT_U32      R_IMM(1), 15
    R4_S_CBRANCH_SCC0    .blks_wait
    R4_S_ADD_CO_U32      24, 24, 22
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    LOAD_9_F32           28, 24

    R4_S_CMP_LT_U32      R_IMM(2), 15
    R4_S_CBRANCH_SCC0    .blks_wait
    R4_S_ADD_CO_U32      24, 24, 22
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    LOAD_9_F32           37, 24

    R4_S_CMP_LT_U32      R_IMM(3), 15
    R4_S_CBRANCH_SCC0    .blks_wait
    R4_S_ADD_CO_U32      24, 24, 22
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    LOAD_9_F32           46, 24

.blks_wait:
    R4_S_WAIT_LOADCNT    0

.blks_loaded:
    ; Loop over queries q = 0 .. n_q - 1
    R4_S_MOV_B32         26, R_IMM(0)               ; s26 = q
    R4_S_MOV_B32_LIT     27, IK_D_MODEL * 4         ; Q row stride = 9216
.q_loop:
    R4_S_CMP_LT_U32      26, 16
    R4_S_CBRANCH_SCC0    .done

    ; If n_blk == 0, output equals cur_norm without touching Q or blk
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .do_mix
    STORE_9_F32          10, 4
    R4_S_BRANCH          .next_q

.do_mix:
    ; Load Q[q] into v55..v63
    LOAD_9_F32           55, 10
    R4_S_WAIT_LOADCNT    0

    ; Compute wave-reduced dot products: v4..v7 = blk[0..3], v8 = cur_norm
    DOT_9_F32            8, 55, 10
    R4_WAVE32_SUM_F32    8, 64

    R4_S_CMP_LT_U32      R_IMM(0), 15
    R4_S_CBRANCH_SCC0    .store_lds
    DOT_9_F32            4, 55, 19
    R4_WAVE32_SUM_F32    4, 64

    R4_S_CMP_LT_U32      R_IMM(1), 15
    R4_S_CBRANCH_SCC0    .store_lds
    DOT_9_F32            5, 55, 28
    R4_WAVE32_SUM_F32    5, 64

    R4_S_CMP_LT_U32      R_IMM(2), 15
    R4_S_CBRANCH_SCC0    .store_lds
    DOT_9_F32            6, 55, 37
    R4_WAVE32_SUM_F32    6, 64

    R4_S_CMP_LT_U32      R_IMM(3), 15
    R4_S_CBRANCH_SCC0    .store_lds
    DOT_9_F32            7, 55, 46
    R4_WAVE32_SUM_F32    7, 64

.store_lds:
    ; Ensure all waves finished reading previous LDS slots before writing
    R4_S_BARRIER
    ; Lane 0 of each wave writes partials to LDS[slot * 32 + wave_id * 4]
    R4_V_LSHLREV_B32_E32 64, R_IMM(2), 2
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 21, S_VCC_LO
    R4_DS_STORE_B32      64, 8, 128                 ; slot 4 = cur_norm
    R4_S_CMP_LT_U32      R_IMM(0), 15
    R4_S_CBRANCH_SCC0    .lds_done
    R4_DS_STORE_B32      64, 4, 0                   ; slot 0 = blk 0
    R4_S_CMP_LT_U32      R_IMM(1), 15
    R4_S_CBRANCH_SCC0    .lds_done
    R4_DS_STORE_B32      64, 5, 32                  ; slot 1 = blk 1
    R4_S_CMP_LT_U32      R_IMM(2), 15
    R4_S_CBRANCH_SCC0    .lds_done
    R4_DS_STORE_B32      64, 6, 64                  ; slot 2 = blk 2
    R4_S_CMP_LT_U32      R_IMM(3), 15
    R4_S_CBRANCH_SCC0    .lds_done
    R4_DS_STORE_B32      64, 7, 96                  ; slot 3 = blk 3
.lds_done:
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 21
    R4_S_BARRIER

    ; Sum 8 waves and scale by 1/48, tracking max_s in v9
    SUM_8_LDS            8, 4
    R4_V_MUL_F32_LIT     8, F32_INV_SQRT_2304, 8
    R4_V_MOV_B32_E32     9, R_VSRC(8)               ; max_s = score[cur]

    R4_S_CMP_LT_U32      R_IMM(0), 15
    R4_S_CBRANCH_SCC0    .do_softmax
    SUM_8_LDS            4, 0
    R4_V_MUL_F32_LIT     4, F32_INV_SQRT_2304, 4
    R4_V_MAX_NUM_F32_E32 9, R_VSRC(9), 4

    R4_S_CMP_LT_U32      R_IMM(1), 15
    R4_S_CBRANCH_SCC0    .do_softmax
    SUM_8_LDS            5, 1
    R4_V_MUL_F32_LIT     5, F32_INV_SQRT_2304, 5
    R4_V_MAX_NUM_F32_E32 9, R_VSRC(9), 5

    R4_S_CMP_LT_U32      R_IMM(2), 15
    R4_S_CBRANCH_SCC0    .do_softmax
    SUM_8_LDS            6, 2
    R4_V_MUL_F32_LIT     6, F32_INV_SQRT_2304, 6
    R4_V_MAX_NUM_F32_E32 9, R_VSRC(9), 6

    R4_S_CMP_LT_U32      R_IMM(3), 15
    R4_S_CBRANCH_SCC0    .do_softmax
    SUM_8_LDS            7, 3
    R4_V_MUL_F32_LIT     7, F32_INV_SQRT_2304, 7
    R4_V_MAX_NUM_F32_E32 9, R_VSRC(9), 7

.do_softmax:
    ; w[i] = exp2((score[i] - max_s) * log2(e)), sum in v64
    R4_V_SUB_F32_E32     8, R_VSRC(8), 9
    R4_V_MUL_F32_LIT     8, F32_LOG2E, 8
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_MOV_B32_E32     64, R_VSRC(8)

    R4_S_CMP_LT_U32      R_IMM(0), 15
    R4_S_CBRANCH_SCC0    .norm_alpha
    R4_V_SUB_F32_E32     4, R_VSRC(4), 9
    R4_V_MUL_F32_LIT     4, F32_LOG2E, 4
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_ADD_F32_E32     64, R_VSRC(64), 4

    R4_S_CMP_LT_U32      R_IMM(1), 15
    R4_S_CBRANCH_SCC0    .norm_alpha
    R4_V_SUB_F32_E32     5, R_VSRC(5), 9
    R4_V_MUL_F32_LIT     5, F32_LOG2E, 5
    R4_V_EXP_F32_E32     5, R_VSRC(5)
    R4_V_ADD_F32_E32     64, R_VSRC(64), 5

    R4_S_CMP_LT_U32      R_IMM(2), 15
    R4_S_CBRANCH_SCC0    .norm_alpha
    R4_V_SUB_F32_E32     6, R_VSRC(6), 9
    R4_V_MUL_F32_LIT     6, F32_LOG2E, 6
    R4_V_EXP_F32_E32     6, R_VSRC(6)
    R4_V_ADD_F32_E32     64, R_VSRC(64), 6

    R4_S_CMP_LT_U32      R_IMM(3), 15
    R4_S_CBRANCH_SCC0    .norm_alpha
    R4_V_SUB_F32_E32     7, R_VSRC(7), 9
    R4_V_MUL_F32_LIT     7, F32_LOG2E, 7
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     64, R_VSRC(64), 7

.norm_alpha:
    R4_V_RCP_F32_E32     64, R_VSRC(64)             ; inv_sum
    R4_V_MUL_F32_E32     8, R_VSRC(8), 64

    ; Accumulate weighted sum into v55..v63 starting with alpha_cur * cur_norm
    %assign _j 0
    %rep 9
    R4_V_MUL_F32_E32     (55 + _j), R_VSRC(10 + _j), 8
    %assign _j _j + 1
    %endrep

    R4_S_CMP_LT_U32      R_IMM(0), 15
    R4_S_CBRANCH_SCC0    .store_q
    R4_V_MUL_F32_E32     4, R_VSRC(4), 64
    %assign _j 0
    %rep 9
    R4_V_FMAC_F32_E32    (55 + _j), R_VSRC(19 + _j), 4
    %assign _j _j + 1
    %endrep

    R4_S_CMP_LT_U32      R_IMM(1), 15
    R4_S_CBRANCH_SCC0    .store_q
    R4_V_MUL_F32_E32     5, R_VSRC(5), 64
    %assign _j 0
    %rep 9
    R4_V_FMAC_F32_E32    (55 + _j), R_VSRC(28 + _j), 5
    %assign _j _j + 1
    %endrep

    R4_S_CMP_LT_U32      R_IMM(2), 15
    R4_S_CBRANCH_SCC0    .store_q
    R4_V_MUL_F32_E32     6, R_VSRC(6), 64
    %assign _j 0
    %rep 9
    R4_V_FMAC_F32_E32    (55 + _j), R_VSRC(37 + _j), 6
    %assign _j _j + 1
    %endrep

    R4_S_CMP_LT_U32      R_IMM(3), 15
    R4_S_CBRANCH_SCC0    .store_q
    R4_V_MUL_F32_E32     7, R_VSRC(7), 64
    %assign _j 0
    %rep 9
    R4_V_FMAC_F32_E32    (55 + _j), R_VSRC(46 + _j), 7
    %assign _j _j + 1
    %endrep

.store_q:
    STORE_9_F32          55, 4

.next_q:
    R4_S_ADD_CO_U32      4, 4, 22                   ; out_base += IK_STATE_STRIDE
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 27                 ; Q_f32 += 9216
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_BRANCH          .q_loop

.done:
    R4_S_ENDPGM
