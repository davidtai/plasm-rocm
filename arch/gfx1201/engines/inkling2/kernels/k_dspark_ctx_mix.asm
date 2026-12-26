; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_dspark_ctx_mix.asm
; Mixes 4 target feature taps + RMSNorm (eps=1e-6f, D=2304) -> F32 and/or Q8_1.
;
; For each token b = 0..B-1 and dim d = 0..2303:
;   m[d] = sum_{t=0..3} mix_w[t] * taps[t, src_tok_off + b, d]
;   y[d] = m[d] * rsq(mean(m^2) + 1e-6f) * norm_w[d]
;
; Kernarg (56B):
;   +0x00: u64 out_q8      (Q8_1[B, 72], stride 2880 B; 0 skips Q8_1)
;   +0x08: u64 out_f32     (F32[B, 2304], stride 9216 B; 0 skips F32)
;   +0x10: u64 taps_base   (F32[4, ..., 2304])
;   +0x18: u64 mix_w       (F32[4])
;   +0x20: u64 norm_w      (F32[2304])
;   +0x28: u32 B
;   +0x2C: u32 tap_stride  (bytes between taps, e.g. IK_TAP_STRIDE = 0x900000)
;   +0x30: u32 src_tok_off (starting token index in taps_base)
;   +0x34: u32 reserved
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 512
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%define F32_EPS_1E6         0x358637BD
%define F32_INV_2304        0x39E38E39

%macro R4_V_MAX_NUM_F32_DPP 4
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro DS_WAVE32_QUANT_Q8_1 5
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

RDNA4_KERNEL_DESC 256, 56, 512, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=out_f32, s[8:9]=taps, s[10:11]=mix_w
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=norm_w, s14=B, s15=tap_stride
    R4_S_LOAD_B32        16, 0, 48                  ; s16=src_tok_off
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:
    R4_S_LOAD_B128       28, 10, 0                  ; s28..s31 = mix_w[0..3]
    R4_S_OR_B32          17, 4, 5                   ; s17 != 0 iff out_q8 != 0
    R4_S_OR_B32          18, 6, 7                   ; s18 != 0 iff out_f32 != 0

    ; Output row pointers
    R4_S_MOV_B32_LIT     19, 2880
    R4_S_MUL_I32         19, 2, 19
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MOV_B32_LIT     19, 9216
    R4_S_MUL_I32         38, 2, 19
    R4_S_ADD_CO_U32      6, 6, 38
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Tap pointers s[20:21]..s[26:27] for token (src_tok_off + tok)
    R4_S_ADD_CO_U32      38, 16, 2
    R4_S_MUL_I32         38, 38, 19
    R4_S_ADD_CO_U32      20, 8, 38
    R4_S_ADD_CO_CI_U32   21, 9, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 15
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      24, 22, 15
    R4_S_ADD_CO_CI_U32   25, 23, R_IMM(0)
    R4_S_ADD_CO_U32      26, 24, 15
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave_id (0..7)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = ss

    R4_S_WAIT_KMCNT      0

    ; Mix 4 taps into v10..v18 (9 x 256 = 2304) and accumulate sum of squares
%assign _i 0
%rep 9
    R4_GLOBAL_LOAD_B32   5, 1, 20, (_i * 1024)
    R4_GLOBAL_LOAD_B32   7, 1, 22, (_i * 1024)
    R4_GLOBAL_LOAD_B32   8, 1, 24, (_i * 1024)
    R4_GLOBAL_LOAD_B32   9, 1, 26, (_i * 1024)
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     (10 + _i), 28, 5
    R4_V_FMAC_F32_E32    (10 + _i), 29, 7
    R4_V_FMAC_F32_E32    (10 + _i), 30, 8
    R4_V_FMAC_F32_E32    (10 + _i), 31, 9
    R4_V_FMAC_F32_E32    4, R_VSRC(10 + _i), (10 + _i)
%assign _i (_i + 1)
%endrep

    ; Reduce ss across 8 waves via LDS[0..28]
    R4_WAVE32_SUM_F32    4, 5
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 2
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_DS_STORE_B32      5, 4, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_BARRIER

    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       4, 6, 0
    R4_DS_LOAD_B32       5, 6, 4
    R4_DS_LOAD_B32       7, 6, 8
    R4_DS_LOAD_B32       8, 6, 12
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     7, R_VSRC(7), 8
    R4_V_ADD_F32_E32     4, R_VSRC(4), 7
    R4_DS_LOAD_B32       5, 6, 16
    R4_DS_LOAD_B32       7, 6, 20
    R4_DS_LOAD_B32       8, 6, 24
    R4_DS_LOAD_B32       9, 6, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     5, R_VSRC(5), 8
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5

    ; rstd = rsq(ss / 2304.0f + 1e-6f) -> v6
    R4_V_MUL_F32_LIT     6, F32_INV_2304, 4
    R4_V_ADD_F32_LIT     6, F32_EPS_1E6, 6
    R4_V_RSQ_F32_E32     6, R_VSRC(6)

    ; Normalize, multiply norm_w, and emit optional F32 and Q8_1
    R4_S_MOV_B32_LIT     39, 256
    R4_V_MOV_B32_E32     7, R_VSRC(0)               ; gid = tid

%assign _i 0
%rep 9
    R4_GLOBAL_LOAD_B32   8, 1, 12, (_i * 1024)
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     19, R_VSRC(10 + _i), 6
    R4_V_MUL_F32_E32     19, R_VSRC(19), 8

    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_f32_%[_i]
    R4_GLOBAL_STORE_B32  1, 19, 6, (_i * 1024)
.skip_f32_%[_i]:
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_q8_%[_i]
    DS_WAVE32_QUANT_Q8_1 19, 7, 4, 20, 32
.skip_q8_%[_i]:
%if _i < 8
    R4_V_ADD_NC_U32_E32  7, 39, 7
%endif
%assign _i (_i + 1)
%endrep

    R4_S_ENDPGM
