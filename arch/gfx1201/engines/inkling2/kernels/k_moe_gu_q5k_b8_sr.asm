; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_moe_gu_q5k_b8_sr.asm
; RDNA4 (gfx1201) Deduplicated B=1..8 MoE Gate+Up Q5_K x Q8_1 + SITU -> Q8_1.
;
; 8 Wave32s/WG (block_x=256), 4 rows per wave (8 lanes per row = 1 Q5_K
; super-block per step, 9 steps for K=2304). Reads W_gate and W_up once per
; unique expert u across all active tokens in uniq_mask[u].
;
; Kernarg (56B):
;   +0x00 u64 mid_q8     (Q8_1[B, 8, 36], slot_stride=1440 B)
;   +0x08 u64 W_q5k      (Q5_K[128, 2304, 2304], row=1584 B, exp=3649536 B)
;   +0x10 u64 x_q8       (Q8_1[B, 72], tok_stride=2880 B)
;   +0x18 u64 uniq_ids   (U32[64])
;   +0x20 u64 uniq_mask  (U32[64])
;   +0x28 u64 uniq_slots (U32[64])
;   +0x30 u32 max_u      (min(64, B * 8))
;   +0x34 u32 pad
; Launch: block_x = 256, grid_x = max_u * 36 * 256, lds_bytes = 1024
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 56, 1024, 48, 0, 0x80
times (256 - 64) db 0

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro Q5K_UNPACK_WEIGHTS 0
    R4_V_CVT_F32_F16_E32 16, R_VSRC(20)
    R4_V_LSHRREV_B32_E32 20, R_IMM(16), 20
    R4_V_CVT_F32_F16_E32 17, R_VSRC(20)

    R4_V_AND_B32_E32     18, 42, 21
    R4_V_AND_B32_E32     19, 43, 23
    R4_V_LSHRREV_B32_E32 20, R_IMM(2), 21
    R4_V_AND_B32_E32     20, 44, 20
    R4_V_OR_B32_E32      19, R_VSRC(19), 20
    R4_V_CMP_LE_U32_E32  R_IMM(2), 8
    R4_V_CNDMASK_B32_E32 20, R_VSRC(18), 19

    R4_V_AND_B32_E32     18, 42, 22
    R4_V_LSHRREV_B32_E32 19, R_IMM(4), 23
    R4_V_AND_B32_E32     19, 43, 19
    R4_V_LSHRREV_B32_E32 21, R_IMM(2), 22
    R4_V_AND_B32_E32     21, 44, 21
    R4_V_OR_B32_E32      19, R_VSRC(19), 21
    R4_V_CNDMASK_B32_E32 23, R_VSRC(18), 19

    R4_V_BFE_U32         21, R_VSRC(20), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         22, R_VSRC(23), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         18, R_VSRC(20), R_VSRC(7), R_IMM(8)
    R4_V_BFE_U32         19, R_VSRC(23), R_VSRC(7), R_IMM(8)
    R4_V_CVT_F32_U32_E32 21, R_VSRC(21)
    R4_V_CVT_F32_U32_E32 22, R_VSRC(22)
    R4_V_CVT_F32_U32_E32 18, R_VSRC(18)
    R4_V_CVT_F32_U32_E32 19, R_VSRC(19)
    R4_V_MUL_F32_E32     20, R_VSRC(16), 21
    R4_V_MUL_F32_E32     21, R_VSRC(17), 22
    R4_V_MUL_F32_E32     22, R_VSRC(16), 18
    R4_V_MUL_F32_E32     23, R_VSRC(17), 19

    R4_V_LSHLREV_B32_E32 16, R_IMM(1), 8            ; 2 * g
    R4_V_ADD_NC_U32_E32  17, R_IMM(1), 16           ; 2 * g + 1

%assign _j 0
%rep 4
    R4_V_LSHRREV_B32_E32 (28 + _j), R_IMM(4), (24 + _j)
    R4_V_AND_B32_E32     (28 + _j), 43, (28 + _j)
    R4_V_LSHRREV_B32_E32 18, R_VSRC(17), (12 + _j)
    R4_V_AND_B32_E32     18, 45, 18
    R4_V_LSHLREV_B32_E32 18, R_IMM(4), 18
    R4_V_OR_B32_E32      (28 + _j), R_VSRC(28 + _j), 18
%assign _j (_j + 1)
%endrep

%assign _j 0
%rep 4
    R4_V_AND_B32_E32     (24 + _j), 43, (24 + _j)
    R4_V_LSHRREV_B32_E32 18, R_VSRC(16), (12 + _j)
    R4_V_AND_B32_E32     18, 45, 18
    R4_V_LSHLREV_B32_E32 18, R_IMM(4), 18
    R4_V_OR_B32_E32      (24 + _j), R_VSRC(24 + _j), 18
%assign _j (_j + 1)
%endrep
%endmacro

%macro Q5K_DOT_TOK 3                ; tok_idx (0..7), acc_v, done_lbl
    R4_COLL_S_BITCMP1_B32 39, R_IMM(%1)
    R4_S_CBRANCH_SCC0    %%skip_t

%if (%1) == 0
    R4_GLOBAL_LOAD_B64   10, 4, 8, 0
    R4_GLOBAL_LOAD_B128  12, 5, 8, 0
    R4_GLOBAL_LOAD_B64   40, 4, 8, 40
    R4_GLOBAL_LOAD_B128  16, 5, 8, 40
%else
    R4_S_MOV_B32_LIT     50, ((%1) * 2880)
    R4_S_ADD_CO_U32      52, 8, 50
    R4_S_ADD_CO_CI_U32   53, 9, R_IMM(0)
    R4_GLOBAL_LOAD_B64   10, 4, 52, 0
    R4_GLOBAL_LOAD_B128  12, 5, 52, 0
    R4_GLOBAL_LOAD_B64   40, 4, 52, 40
    R4_GLOBAL_LOAD_B128  16, 5, 52, 40
%endif
    R4_S_WAIT_LOADCNT    0

    R4_V_DOT4_I32_I8     12, R_VSRC(12), R_VSRC(24), R_IMM(0)
    R4_V_DOT4_I32_I8     12, R_VSRC(13), R_VSRC(25), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(14), R_VSRC(26), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(15), R_VSRC(27), R_VSRC(12)
    R4_V_CVT_F32_I32_E32 12, R_VSRC(12)
    R4_V_MUL_F32_E32     13, R_VSRC(20), 10
    R4_V_FMAC_F32_E32    %2, R_VSRC(13), 12
    R4_V_MUL_F32_E32     13, R_VSRC(21), 11
    R4_V_FMAC_F32_E32    %2, R_FN05, 13

    R4_V_DOT4_I32_I8     16, R_VSRC(16), R_VSRC(28), R_IMM(0)
    R4_V_DOT4_I32_I8     16, R_VSRC(17), R_VSRC(29), R_VSRC(16)
    R4_V_DOT4_I32_I8     16, R_VSRC(18), R_VSRC(30), R_VSRC(16)
    R4_V_DOT4_I32_I8     16, R_VSRC(19), R_VSRC(31), R_VSRC(16)
    R4_V_CVT_F32_I32_E32 16, R_VSRC(16)
    R4_V_MUL_F32_E32     17, R_VSRC(22), 40
    R4_V_FMAC_F32_E32    %2, R_VSRC(17), 16
    R4_V_MUL_F32_E32     17, R_VSRC(23), 41
    R4_V_FMAC_F32_E32    %2, R_FN05, 17

    R4_COLL_S_BITSET0_B32 39, R_IMM(%1)
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC1    %3
%%skip_t:
%endmacro

%macro STABLE_TANH 4                ; dst_v, x_v, v_t0, v_t1 (s46=0x7FFFFFFF, s47=0x80000000)
    R4_V_AND_B32_E32     %3, 46, %2
    R4_V_AND_B32_E32     %4, 47, %2
    R4_V_MUL_F32_LIT     %3, 0xC038AA3B, %3
    R4_V_EXP_F32_E32     %3, R_VSRC(%3)
    R4_V_SUB_F32_E32     %1, R_F1, %3
    R4_V_ADD_F32_E32     %3, R_F1, %3
    R4_V_RCP_F32_E32     %3, R_VSRC(%3)
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), %3
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %4
%endmacro

%macro REDUCE_PASS_TOK 2            ; tok_idx, acc_v
    R4_COLL_S_BITCMP1_B32 21, R_IMM(%1)
    R4_S_CBRANCH_SCC0    %%skip_r

    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0164

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%up_situ
    R4_DS_STORE_B32      46, %2, ((%1) * 128)
    R4_S_BRANCH          %%restore_exec

%%up_situ:
    R4_DS_LOAD_B32       10, 46, ((%1) * 128)
    R4_S_WAIT_DSCNT      0

    R4_V_MUL_F32_LIT     12, 0x3E800000, 10
    STABLE_TANH          13, 12, 14, 15
    R4_V_MUL_F32_E32     13, R_F4, 13

    R4_V_MUL_F32_LIT     14, 0xBFB8AA3B, 10
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_ADD_F32_E32     14, R_F1, 14
    R4_V_RCP_F32_E32     14, R_VSRC(14)
    R4_V_MUL_F32_E32     13, R_VSRC(13), 14

    R4_V_MUL_F32_LIT     12, 0x3D23D70A, %2
    STABLE_TANH          14, 12, 15, 16
    R4_V_MUL_F32_LIT     14, 0x41C80000, 14
    R4_V_MUL_F32_E32     13, R_VSRC(13), 14
    R4_DS_STORE_B32      46, 13, ((%1) * 128)

%%restore_exec:
    R4_S_MOV_B32         S_EXEC_LO, 50
%%skip_r:
%endmacro

%macro WAVE32_QUANT_Q8_1 5
    %assign _val  (%1)
    %assign _gid  (%2)
    %assign _sbas (%3)
    %assign _vt   (%4)
    %assign _st   (%5)

    R4_V_AND_B32_E32     (_vt+0), R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 (_vt+1), R_IMM(5), _gid
    R4_V_READFIRSTLANE_B32 (_st+2), (_vt+1)
    R4_S_MUL_I32         (_st+2), (_st+2), R_IMM(40)
    R4_S_ADD_CO_U32      (_st+0), (_sbas+0), (_st+2)
    R4_S_ADD_CO_CI_U32   (_st+1), (_sbas+1), R_IMM(0)

    R4_S_MOV_B32_LIT     (_st+2), 0x7FFFFFFF
    R4_V_AND_B32_E32     (_vt+1), (_st+2), _val
    R4_COLL_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x00B1
    R4_COLL_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x004E
    R4_COLL_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x0164
    R4_COLL_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x0168
    R4_V_XOR_B32_E32     (_vt+2), R_IMM(16), (_vt+0)
    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(2), (_vt+2)
    R4_DS_BPERMUTE_B32   (_vt+3), (_vt+2), (_vt+1)
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 (_vt+1), R_VSRC(_vt+1), (_vt+3)

    R4_V_MUL_F32_LIT     (_vt+4), 0x3C010204, (_vt+1)
    R4_V_RCP_F32_E32     (_vt+2), R_VSRC(_vt+1)
    R4_V_MUL_F32_LIT     (_vt+2), 0x42FE0000, (_vt+2)
    R4_V_CMP_LT_F32_E32  R_IMM(0), (_vt+1)
    R4_V_CNDMASK_B32_E32 (_vt+2), R_IMM(0), (_vt+2)

    R4_V_MUL_F32_E32     (_vt+3), R_VSRC(_val), (_vt+2)
    R4_V_RNDNE_F32_E32   (_vt+3), R_VSRC(_vt+3)
    R4_V_CMP_EQ_F32_E32  R_VSRC(_vt+3), (_vt+3)
    R4_V_CNDMASK_B32_E32 (_vt+3), R_IMM(0), (_vt+3)
    R4_S_MOV_B32_LIT     (_st+2), 0x42FE0000
    R4_S_MOV_B32_LIT     (_st+3), 0xC2FE0000
    R4_V_MIN_NUM_F32_E32 (_vt+3), (_st+2), (_vt+3)
    R4_V_MAX_NUM_F32_E32 (_vt+3), (_st+3), (_vt+3)
    R4_V_CVT_I32_F32_E32 (_vt+5), R_VSRC(_vt+3)

    R4_V_MOV_B32_E32     (_vt+6), R_VSRC(_vt+3)
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x00B1
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x004E
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x0164
    R4_V_ADD_F32_DPP     (_vt+6), (_vt+6), (_vt+6), 0x0168
    R4_V_XOR_B32_E32     (_vt+2), R_IMM(16), (_vt+0)
    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(2), (_vt+2)
    R4_DS_BPERMUTE_B32   (_vt+7), (_vt+2), (_vt+6)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     (_vt+6), R_VSRC(_vt+6), (_vt+7)
    R4_V_MUL_F32_E32     (_vt+6), R_VSRC(_vt+4), (_vt+6)

    R4_S_MOV_B32_LIT     (_st+2), 0xFF
    R4_V_AND_B32_E32     (_vt+5), (_st+2), (_vt+5)
    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(4), (_vt+0)
    R4_V_ADD_NC_U32_E32  (_vt+3), R_IMM(4), (_vt+2)
    R4_V_ADD_NC_U32_E32  (_vt+7), R_IMM(8), (_vt+2)
    R4_V_ADD_NC_U32_E32  (_vt+1), R_IMM(12), (_vt+2)
    R4_DS_BPERMUTE_B32   (_vt+8), (_vt+2), (_vt+5)
    R4_DS_BPERMUTE_B32   (_vt+9), (_vt+3), (_vt+5)
    R4_DS_BPERMUTE_B32   (_vt+10), (_vt+7), (_vt+5)
    R4_DS_BPERMUTE_B32   (_vt+11), (_vt+1), (_vt+5)
    R4_S_WAIT_DSCNT      0

    R4_V_LSHLREV_B32_E32 (_vt+9), R_IMM(8), (_vt+9)
    R4_V_OR_B32_E32      (_vt+8), R_VSRC(_vt+8), (_vt+9)
    R4_V_LSHLREV_B32_E32 (_vt+10), R_IMM(16), (_vt+10)
    R4_V_OR_B32_E32      (_vt+8), R_VSRC(_vt+8), (_vt+10)
    R4_V_LSHLREV_B32_E32 (_vt+11), R_IMM(24), (_vt+11)
    R4_V_OR_B32_E32      (_vt+8), R_VSRC(_vt+8), (_vt+11)

    R4_V_LSHLREV_B32_E32 (_vt+2), R_IMM(2), (_vt+0)
    R4_V_CMP_GT_U32_E32  R_IMM(8), (_vt+0)
    R4_S_AND_SAVEEXEC_B32 (_st+4), S_VCC_LO
    R4_GLOBAL_STORE_B32  (_vt+2), (_vt+8), (_st+0), 8

    R4_V_CMP_EQ_U32_E32  R_IMM(0), (_vt+0)
    R4_S_AND_SAVEEXEC_B32 (_st+5), S_VCC_LO
    R4_GLOBAL_STORE_B32  (_vt+2), (_vt+4), (_st+0), 0
    R4_GLOBAL_STORE_B32  (_vt+2), (_vt+6), (_st+0), 4
    R4_S_MOV_B32         S_EXEC_LO, (_st+4)
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = u * 36 + out_blk
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=mid, s[6:7]=W, s[8:9]=x, s[10:11]=ids
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=mask, s[14:15]=slots
    R4_S_LOAD_B32        16, 0, 48                  ; s16 = max_u
    R4_S_WAIT_KMCNT      0

    ; Exact divmod by 36: s18 = u, s19 = out_blk (0..35)
    R4_COLL_S_MUL_HI_U32_LIT 18, 2, 0xE38E38E4
    R4_S_LSHR_B32        18, 18, R_IMM(5)
    R4_S_MUL_I32         19, 18, R_IMM(36)
    R4_S_SUB_CO_U32      19, 2, 19

    R4_S_CMP_LT_U32      18, 16
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        20, 18, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 20
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 20
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        20, 10, 0                  ; s20 = exp_id
    R4_S_LOAD_B32        21, 12, 0                  ; s21 = uniq_mask
    R4_S_LOAD_B32        22, 14, 0                  ; s22 = uniq_slots
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      20, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; Wave and lane geometry: 8 waves x 4 rows (8 lanes per row)
    R4_V_LSHRREV_B32_E32 10, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 23, 10                   ; s23 = wave_id (0..7)
    R4_V_AND_B32_E32     47, R_IMM(31), 0           ; v47 = lane (0..31)
    R4_V_LSHRREV_B32_E32 10, R_IMM(3), 47           ; r_in_w (0..3)
    R4_V_AND_B32_E32     9, R_IMM(7), 47            ; v9 = sub (0..7)
    R4_V_LSHRREV_B32_E32 8, R_IMM(1), 9             ; v8 = g (0..3)
    R4_V_AND_B32_E32     11, R_IMM(1), 9            ; h (0..1)

    ; W_gate_base = W_q5k + exp_id * 3649536 + (out_blk*32 + wave_id*4) * 1584
    R4_S_MOV_B32_LIT     50, 3649536
    R4_S_MUL_I32         52, 20, 50
    R4_S_MUL_HI_U32      53, 20, 50
    R4_S_ADD_CO_U32      24, 6, 52
    R4_S_ADD_CO_CI_U32   25, 7, 53

    R4_S_LSHL_B32        50, 19, R_IMM(5)
    R4_S_LSHL_B32        51, 23, R_IMM(2)
    R4_S_ADD_CO_U32      50, 50, 51
    R4_S_MOV_B32_LIT     51, 1584
    R4_S_MUL_I32         52, 50, 51
    R4_S_ADD_CO_U32      24, 24, 52
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)

    ; W_up_base = W_gate_base + 1824768
    R4_S_MOV_B32_LIT     50, 1824768
    R4_S_ADD_CO_U32      26, 24, 50
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)

    ; Q5_K constants and strides
    R4_S_MOV_B32_LIT     42, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     43, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     44, 0x30303030
    R4_S_MOV_B32_LIT     45, 0x01010101
    R4_S_MOV_B32_LIT     46, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     47, 0x80000000
    R4_S_MOV_B32_LIT     48, 176
    R4_S_MOV_B32_LIT     49, 320
    R4_S_MOV_B32_LIT     54, -1584                  ; -(9 * 176)
    R4_S_MOV_B32_LIT     55, -2880                  ; -(9 * 320)

    ; Per-lane offsets: v1=hdr, v2=qs, v3=qh, v4=x_hdr, v5=x_qs, v6/v7=scale shifts
    R4_S_MOV_B32_LIT     50, 1584
    R4_V_MUL_LO_U32      1, R_VSRC(10), 50
    R4_V_LSHLREV_B32_E32 12, R_IMM(4), 9
    R4_V_ADD_NC_U32_E32  2, R_IMM(48), 12
    R4_V_ADD_NC_U32_E32  2, R_VSRC(1), 2
    R4_V_LSHLREV_B32_E32 12, R_IMM(4), 11
    R4_V_ADD_NC_U32_E32  3, R_IMM(16), 12
    R4_V_ADD_NC_U32_E32  3, R_VSRC(1), 3

    R4_S_MOV_B32_LIT     50, 80
    R4_V_MUL_LO_U32      4, R_VSRC(8), 50
    R4_V_ADD_NC_U32_E32  5, R_IMM(8), 12
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 5

    R4_V_AND_B32_E32     6, R_IMM(1), 8
    R4_V_LSHLREV_B32_E32 6, R_IMM(4), 6
    R4_V_ADD_NC_U32_E32  7, R_IMM(8), 6

    ; LDS row offset v46 = (wave_id*4 + r_in_w) * 4
    R4_S_LSHL_B32        50, 23, R_IMM(4)
    R4_V_LSHLREV_B32_E32 46, R_IMM(2), 10
    R4_V_ADD_NC_U32_E32  46, 50, 46

    R4_S_MOV_B32         34, R_IMM(0)               ; pass: 0=gate, 1=up

.pass_loop:
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .use_up
    R4_S_MOV_B32         36, 24
    R4_S_MOV_B32         37, 25
    R4_S_BRANCH          .w_set
.use_up:
    R4_S_MOV_B32         36, 26
    R4_S_MOV_B32         37, 27
.w_set:

%assign _r 32
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         35, R_IMM(0)               ; sb = 0..8
.sb_loop:
    R4_GLOBAL_LOAD_B128  20, 1, 36, 0               ; hdr
    R4_GLOBAL_LOAD_B128  24, 2, 36, 0               ; qs
    R4_GLOBAL_LOAD_B128  12, 3, 36, 0               ; qh
    R4_S_WAIT_LOADCNT    0

    Q5K_UNPACK_WEIGHTS

    R4_S_MOV_B32         39, 21
%assign _t 0
%rep 8
    Q5K_DOT_TOK          _t, (32 + _t), .sb_toks_done
%assign _t (_t + 1)
%endrep
.sb_toks_done:

    R4_V_ADD_NC_U32_E32  1, 48, 1
    R4_V_ADD_NC_U32_E32  2, 48, 2
    R4_V_ADD_NC_U32_E32  3, 48, 3
    R4_V_ADD_NC_U32_E32  4, 49, 4
    R4_V_ADD_NC_U32_E32  5, 49, 5
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_LT_U32      35, R_IMM(9)
    R4_S_CBRANCH_SCC1    .sb_loop

%assign _t 0
%rep 8
    REDUCE_PASS_TOK      _t, (32 + _t)
%assign _t (_t + 1)
%endrep

    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_CMP_LT_U32      34, R_IMM(2)
    R4_S_CBRANCH_SCC0    .passes_done

    ; Reset per-lane offsets for up pass
    R4_V_ADD_NC_U32_E32  1, 54, 1
    R4_V_ADD_NC_U32_E32  2, 54, 2
    R4_V_ADD_NC_U32_E32  3, 54, 3
    R4_V_ADD_NC_U32_E32  4, 55, 4
    R4_V_ADD_NC_U32_E32  5, 55, 5
    R4_S_BRANCH          .pass_loop

.passes_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Wave w (0..7) quantizes token w if bit w is set in uniq_mask
    R4_S_LSHR_B32        50, 21, 23
    R4_S_AND_B32         50, 50, R_IMM(1)
    R4_S_CMP_EQ_U32      50, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_S_LSHL_B32        50, 23, R_IMM(7)           ; w * 128
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 47
    R4_V_ADD_NC_U32_E32  10, 50, 10
    R4_DS_LOAD_B32       32, 10, 0
    R4_S_WAIT_DSCNT      0

    R4_S_LSHL_B32        50, 23, R_IMM(2)
    R4_S_LSHR_B32        50, 22, 50
    R4_S_AND_B32         50, 50, R_IMM(7)
    R4_S_LSHL_B32        51, 23, R_IMM(3)
    R4_S_OR_B32          50, 50, 51
    R4_S_MOV_B32_LIT     51, 1440
    R4_S_MUL_I32         50, 50, 51
    R4_S_MUL_I32         51, 19, R_IMM(40)
    R4_S_ADD_CO_U32      50, 50, 51
    R4_S_ADD_CO_U32      52, 4, 50
    R4_S_ADD_CO_CI_U32   53, 5, R_IMM(0)

    WAVE32_QUANT_Q8_1    32, 47, 52, 10, 56

.done:
    R4_S_ENDPGM
