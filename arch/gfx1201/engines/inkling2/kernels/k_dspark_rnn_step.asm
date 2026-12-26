; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_dspark_rnn_step.asm
; DSpark Markov RNN Step (rank=256, joint_in=5120 -> 768, BF16 weights).
;
; 8 WGs (block_x = 256, 8 Wave32s/WG, 20736 B LDS, 40 VGPRs):
;   WG wg (0..7) computes k = wg*32 + 0..31:
;     joint_in = [state(256); markov_w1[prev](256); H_i(2304); f_rnn(2304)]
;     joint    = joint_proj @ joint_in + joint_proj_b
;     gate     = sigmoid(joint[0..255])
;     cand     = tanh(joint[256..511])
;     state    = cand + gate * (state - cand)   (updated in-place)
;     markov   = tanh(joint[512..767])          -> Q8_1 markov_q8[wg]
;
; Kernarg (80B):
;   +0x00: u64 markov_q8     (Q8_1[8], 320 B)
;   +0x08: u64 state_out_f32 (F32[256], written by WG wg=0..7)
;   +0x10: u64 prev_tok_ptr  (U32* GPU pointer to previous token id)
;   +0x18: u64 H_i_f32       (F32[2304], hidden state row i)
;   +0x20: u64 f_rnn_f32     (F32[2304])
;   +0x28: u64 markov_w1     (BF16[200058, 256], 512 B/row)
;   +0x30: u64 joint_proj    (BF16[768, 5120], 10240 B/row)
;   +0x38: u64 joint_proj_b  (F32[768])
;   +0x40: u32 flags         (bit 0: reset_state, treats input state as 0)
;   +0x44: u32 reserved
;   +0x48: u64 state_in_f32  (F32[256], read-only ping-pong input state)
; Launch: block_x = 256, grid_x = 8 * 256, lds_bytes = 20736
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_MAX_NUM_F32_DPP 4
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; Unpack 4 packed BF16 u32s (v_w..+3) and accumulate dot with v16..v23 into v_acc.
; Clobbers v36, v37; uses s48 = 0xFFFF0000.
%macro RNN_BF16_DOT8 2              ; v_acc, v_w_base
%assign _p 0
%rep 4
    R4_V_LSHLREV_B32_E32 36, R_IMM(16), (%2 + _p)
    R4_V_AND_B32_E32     37, 48, (%2 + _p)
    R4_V_FMAC_F32_E32    %1, R_VSRC(36), (16 + 2 * _p)
    R4_V_FMAC_F32_E32    %1, R_VSRC(37), (17 + 2 * _p)
%assign _p (_p + 1)
%endrep
%endmacro

; Stable tanh(v_x) in place. Clobbers v36..v39; uses s49=0x7FFFFFFF, s50=0x80000000.
%macro RNN_TANH_INPLACE 1
    R4_V_AND_B32_E32     36, 49, %1
    R4_V_AND_B32_E32     37, 50, %1
    R4_V_MUL_F32_LIT     36, 0xC038AA3B, 36
    R4_V_EXP_F32_E32     36, R_VSRC(36)
    R4_V_SUB_F32_E32     38, R_F1, 36
    R4_V_ADD_F32_E32     36, R_F1, 36
    R4_V_RCP_F32_E32     36, R_VSRC(36)
    R4_V_MUL_F32_E32     36, R_VSRC(38), 36
    R4_V_OR_B32_E32      %1, R_VSRC(36), 37
%endmacro

%macro DS_RNN_QUANT_Q8_1 5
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
    R4_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x00B1
    R4_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x004E
    R4_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x0164
    R4_V_MAX_NUM_F32_DPP (_vt+1), (_vt+1), (_vt+1), 0x0168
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

RDNA4_KERNEL_DESC 256, 80, 20736, 40, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg (0..7)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=markov_q8, s[6:7]=state_out, s[8:9]=prev_ptr, s[10:11]=H_i
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=f_rnn, s[14:15]=w1, s[16:17]=jproj, s[18:19]=jproj_b
    R4_S_LOAD_B32        20, 0, 64                  ; s20 = flags
    R4_S_LOAD_B64        58, 0, 72                  ; s[58:59] = state_in (ping-pong buffer, avoids WG race)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, R_IMM(8)
    R4_S_CBRANCH_SCC1    .wg_ok
    R4_S_ENDPGM
.wg_ok:

    ; Load prev = *prev_tok_ptr -> s21 (clamped < 200058); w1_row = markov_w1 + prev * 512 -> s[14:15]
    R4_S_LOAD_B32        21, 8, 0
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     22, 200058
    R4_S_CMP_LT_U32      21, 22
    R4_S_CBRANCH_SCC1    .prev_ok
    R4_S_MOV_B32         21, R_IMM(0)
.prev_ok:
    R4_S_LSHL_B32        22, 21, R_IMM(9)
    R4_S_LSHR_B32        23, 21, R_IMM(23)
    R4_S_ADD_CO_U32      14, 14, 22
    R4_S_ADD_CO_CI_U32   15, 15, 23

    ; Cooperatively load joint_in[0..5119] into LDS[0..20479]
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 0             ; v2 = tid * 2

    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_S_AND_B32         22, 20, R_IMM(1)           ; reset_state
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .state_zeroed
    R4_GLOBAL_LOAD_B32   3, 1, 58, 0                ; state_in[tid] (disjoint from state_out s[6:7])
.state_zeroed:
    R4_GLOBAL_LOAD_U16   4, 2, 14, 0                ; markov_w1[prev, tid] (BF16)
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), 4            ; BF16 -> F32
    R4_DS_STORE_B32      1, 3, 0                    ; LDS[0..1023] = state
    R4_DS_STORE_B32      1, 4, 1024                 ; LDS[1024..2047] = w1_prev

%assign _i 0
%rep 9
    R4_GLOBAL_LOAD_B32   3, 1, 10, (_i * 1024)
    R4_GLOBAL_LOAD_B32   4, 1, 12, (_i * 1024)
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B32      1, 3, (2048 + _i * 1024)
    R4_DS_STORE_B32      1, 4, (11264 + _i * 1024)
%assign _i (_i + 1)
%endrep

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Wave / lane setup
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 24, 3                    ; s24 = wave_id (0..7)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 3            ; v11 = lane * 16 (8 BF16 bytes)
    R4_V_LSHLREV_B32_E32 12, R_IMM(5), 3            ; v12 = lane * 32 (8 F32 LDS bytes)

    ; k_local0 = wave_id * 4 -> s25; k0 = wg * 32 + k_local0 -> s26
    R4_S_LSHL_B32        25, 24, R_IMM(2)
    R4_S_LSHL_B32        26, 2, R_IMM(5)
    R4_S_ADD_CO_U32      26, 26, 25

    ; Constants
    R4_S_MOV_B32_LIT     48, 0xFFFF0000
    R4_S_MOV_B32_LIT     49, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     50, 0x80000000
    R4_S_MOV_B32_LIT     51, 10240                  ; 5120 * 2 B/row
    R4_S_MOV_B32_LIT     52, 2621440                ; 256 * 10240 B (chunk stride)
    R4_S_MOV_B32_LIT     53, 512                    ; 256 * 2 B/iter
    R4_S_MOV_B32_LIT     54, 1024                   ; 256 * 4 B/iter (LDS stride)

    ; Base row pointers for k0: s[28:29] = row0, s[30:31] = row1, s[32:33] = row2
    R4_S_MUL_I32         22, 26, 51
    R4_S_MUL_HI_U32      23, 26, 51
    R4_S_ADD_CO_U32      28, 16, 22
    R4_S_ADD_CO_CI_U32   29, 17, 23
    R4_S_ADD_CO_U32      30, 28, 52
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_S_ADD_CO_U32      32, 30, 52
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)

    R4_S_MOV_B32         27, R_IMM(0)               ; sub = 0..3
.sub_lp:
    R4_S_MOV_B32         34, 28                     ; running row0
    R4_S_MOV_B32         35, 29
    R4_S_MOV_B32         36, 30                     ; running row1
    R4_S_MOV_B32         37, 31
    R4_S_MOV_B32         38, 32                     ; running row2
    R4_S_MOV_B32         39, 33

    R4_V_MOV_B32_E32     4, R_IMM(0)                ; acc0 (gate)
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; acc1 (cand)
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; acc2 (markov)
    R4_V_MOV_B32_E32     10, R_VSRC(12)             ; running LDS addr

    R4_S_MOV_B32         55, R_IMM(0)               ; blk = 0..19 (20 * 256 = 5120)
.k_lp:
    R4_DS_LOAD_B32       16, 10, 0
    R4_DS_LOAD_B32       17, 10, 4
    R4_DS_LOAD_B32       18, 10, 8
    R4_DS_LOAD_B32       19, 10, 12
    R4_DS_LOAD_B32       20, 10, 16
    R4_DS_LOAD_B32       21, 10, 20
    R4_DS_LOAD_B32       22, 10, 24
    R4_DS_LOAD_B32       23, 10, 28

    R4_GLOBAL_LOAD_B128  24, 11, 34, 0
    R4_GLOBAL_LOAD_B128  28, 11, 36, 0
    R4_GLOBAL_LOAD_B128  32, 11, 38, 0
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0

    RNN_BF16_DOT8        4, 24
    RNN_BF16_DOT8        5, 28
    RNN_BF16_DOT8        6, 32

    R4_V_ADD_NC_U32_E32  10, 54, 10
    R4_S_ADD_CO_U32      34, 34, 53
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, 53
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_ADD_CO_U32      38, 38, 53
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)

    R4_S_ADD_CO_U32      55, 55, R_IMM(1)
    R4_S_CMP_LT_U32      55, R_IMM(20)
    R4_S_CBRANCH_SCC1    .k_lp

    ; Reduce 32 lanes -> lane 0
    R4_WAVE32_SUM_F32    4, 16
    R4_WAVE32_SUM_F32    5, 16
    R4_WAVE32_SUM_F32    6, 16

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO

    ; k = s26 + sub; k_local = s25 + sub
    R4_S_ADD_CO_U32      56, 26, 27                 ; k
    R4_S_LSHL_B32        57, 56, R_IMM(2)           ; k * 4
    R4_V_MOV_B32_E32     16, 57

    R4_GLOBAL_LOAD_B32   17, 16, 18, 0              ; b[k]
    R4_GLOBAL_LOAD_B32   18, 16, 18, 1024           ; b[256 + k]
    R4_GLOBAL_LOAD_B32   19, 16, 18, 2048           ; b[512 + k]
    R4_DS_LOAD_B32       20, 16, 0                  ; state_old[k] from LDS
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 17           ; gate_pre
    R4_V_ADD_F32_E32     5, R_VSRC(5), 18           ; cand_pre
    R4_V_ADD_F32_E32     6, R_VSRC(6), 19           ; markov_pre

    ; gate = sigmoid(v4)
    R4_V_MUL_F32_LIT     36, 0xBFB8AA3B, 4
    R4_V_EXP_F32_E32     36, R_VSRC(36)
    R4_V_ADD_F32_E32     36, R_F1, 36
    R4_V_RCP_F32_E32     4, R_VSRC(36)

    ; cand = tanh(v5), markov = tanh(v6)
    RNN_TANH_INPLACE     5
    RNN_TANH_INPLACE     6

    ; state_new = cand + gate * (state_old - cand)
    R4_V_SUB_F32_E32     20, R_VSRC(20), 5
    R4_V_FMAC_F32_E32    5, R_VSRC(4), 20
    R4_GLOBAL_STORE_B32  16, 5, 6, 0

    ; Store markov[k_local] to LDS[20480 + k_local * 4]
    R4_S_ADD_CO_U32      56, 25, 27
    R4_S_LSHL_B32        56, 56, R_IMM(2)
    R4_V_MOV_B32_E32     17, 56
    R4_DS_STORE_B32      17, 6, 20480
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 55

    ; Advance row pointers by 1 row (10240 B)
    R4_S_ADD_CO_U32      28, 28, 51
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 51
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      32, 32, 51
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)

    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(4)
    R4_S_CBRANCH_SCC1    .sub_lp

    R4_S_BARRIER

    ; Wave 0 quantizes markov[wg*32 .. wg*32+31] into markov_q8[wg]
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .done

    R4_DS_LOAD_B32       7, 1, 20480                ; v1 = tid*4 = lane*4
    R4_S_WAIT_DSCNT      0
    R4_S_LSHL_B32        22, 2, R_IMM(5)            ; wg * 32
    R4_V_ADD_NC_U32_E32  8, 22, 0                   ; gid = wg*32 + lane
    DS_RNN_QUANT_Q8_1    7, 8, 4, 16, 40

.done:
    R4_S_ENDPGM
