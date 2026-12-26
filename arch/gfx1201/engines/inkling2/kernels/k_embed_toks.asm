; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_embed_toks.asm
; RDNA4 (gfx1201) GPU Q8_0 Token Embedding Lookup + Optional RMSNorm (D=2304).
;
; 1 WG per token (block_x = 256 = 8 Wave32s, grid_x = B * 256, 32 VGPRs, 256 B LDS):
;   Each wave owns 9 Q8_0 blocks (blocks wave_id + 8 * it, it = 0..8), covering
;   all 72 blocks (2304 elements). All 9 blocks are loaded in a single VMEM
;   burst, dequantized into v10..v18, optionally RMSNorm-normalized (eps=1e-6)
;   with norm_w, and written coalesced to out_f32[b, 0..2303].
;
; Kernarg (48B):
;   +0x00 u64 out_f32     (F32[B, 2304], stride 9216 B)
;   +0x08 u64 tok_embd    (Q8_0[vocab_size, 2304], row_bytes = 2448 B)
;   +0x10 u64 norm_w      (F32[2304], or 0 for raw dequant without RMSNorm)
;   +0x18 u64 tok_ids     (U32[B], in VRAM or host-coherent arena)
;   +0x20 u32 B           (1..1024+)
;   +0x24 u32 vocab_size  (default 201024 if 0; ids >= vocab_size clamp to 0)
;   +0x28 u64 reserved
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 256
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%define F32_INV_2304        0x39E38E39
%define F32_EPS_1E6         0x358637BD
%define IK_VOCAB_DEFAULT    201024

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

RDNA4_KERNEL_DESC 256, 48, 256, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = token index b
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=embd, s[8:9]=norm_w, s[10:11]=tok_ids
    R4_S_LOAD_B64        12, 0, 32                  ; s12=B, s13=vocab_size
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC0    .vocab_ok
    R4_S_MOV_B32_LIT     13, IK_VOCAB_DEFAULT
.vocab_ok:

    ; Load tok_id = tok_ids[b] via vector global_load (never stale K$), clamp if >= vocab_size
    R4_S_LSHL_B32        14, 2, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 14
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_GLOBAL_LOAD_B32   1, 4, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 15, 1

    R4_S_CMP_LT_U32      15, 13
    R4_S_CBRANCH_SCC1    .id_ok
    R4_S_MOV_B32         15, R_IMM(0)
.id_ok:

    ; out_f32 += b * 9216
    R4_S_MOV_B32_LIT     16, 9216
    R4_S_MUL_I32         17, 2, 16
    R4_S_MUL_HI_U32      18, 2, 16
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, 18

    ; tok_embd += tok_id * 2448
    R4_S_MOV_B32_LIT     16, 2448
    R4_S_MUL_I32         17, 15, 16
    R4_S_MUL_HI_U32      18, 15, 16
    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, 18

    ; Wave / lane decomposition
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 19, 2                    ; s19 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = tid * 4 (0..1020)
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = 0

    ; Advance wave block pointer by wave_id * 34 (stride 272 B across 9 iters)
    R4_S_MUL_I32         20, 19, R_IMM(34)
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Single-burst load of all 9 Q8_0 blocks (d in v19..v27, q in v10..v18)
%assign _it 0
%rep 9
    R4_GLOBAL_LOAD_U16   (19 + _it), 4, 6, (_it * 272)
    R4_GLOBAL_LOAD_I8    (10 + _it), 1, 6, (_it * 272 + 2)
%assign _it (_it + 1)
%endrep
    R4_S_WAIT_LOADCNT    0

    ; Dequantize x[_it] = float(q) * fp16(d) and accumulate ss in v5
    R4_V_MOV_B32_E32     5, R_IMM(0)
%assign _it 0
%rep 9
    R4_V_CVT_F32_F16_E32 (19 + _it), R_VSRC(19 + _it)
    R4_V_CVT_F32_I32_E32 (10 + _it), R_VSRC(10 + _it)
    R4_V_MUL_F32_E32     (10 + _it), R_VSRC(10 + _it), (19 + _it)
    R4_V_FMAC_F32_E32    5, R_VSRC(10 + _it), (10 + _it)
%assign _it (_it + 1)
%endrep

    R4_S_MOV_B32_LIT     21, 4096

    ; Skip RMSNorm if norm_w == 0
    R4_S_OR_B32          20, 8, 9
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store_out

    ; Reduce ss across 8 waves via LDS[0..28]
    R4_WAVE32_SUM_F32    5, 6
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 2
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_DS_STORE_B32      6, 5, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 22
    R4_S_BARRIER

    R4_DS_LOAD_B32       6,  4, 0
    R4_DS_LOAD_B32       7,  4, 4
    R4_DS_LOAD_B32       8,  4, 8
    R4_DS_LOAD_B32       9,  4, 12
    R4_DS_LOAD_B32       19, 4, 16
    R4_DS_LOAD_B32       20, 4, 20
    R4_DS_LOAD_B32       21, 4, 24
    R4_DS_LOAD_B32       22, 4, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     6,  R_VSRC(6),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     19, R_VSRC(19), 20
    R4_V_ADD_F32_E32     21, R_VSRC(21), 22
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  8
    R4_V_ADD_F32_E32     19, R_VSRC(19), 21
    R4_V_ADD_F32_E32     5,  R_VSRC(6),  19

    ; rstd = rsq(ss * (1/2304) + 1e-6) -> v6
    R4_V_MUL_F32_LIT     6, F32_INV_2304, 5
    R4_V_ADD_F32_LIT     6, F32_EPS_1E6, 6
    R4_V_RSQ_F32_E32     6, R_VSRC(6)

    ; Single-burst load of norm_w[0..8] with 13-bit-safe offsets (<= 3072)
    R4_GLOBAL_LOAD_B32   19, 3, 8, 0
    R4_GLOBAL_LOAD_B32   20, 3, 8, 1024
    R4_GLOBAL_LOAD_B32   21, 3, 8, 2048
    R4_GLOBAL_LOAD_B32   22, 3, 8, 3072
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_B32   23, 3, 8, 0
    R4_GLOBAL_LOAD_B32   24, 3, 8, 1024
    R4_GLOBAL_LOAD_B32   25, 3, 8, 2048
    R4_GLOBAL_LOAD_B32   26, 3, 8, 3072
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_B32   27, 3, 8, 0
    R4_S_WAIT_LOADCNT    0

%assign _it 0
%rep 9
    R4_V_MUL_F32_E32     (10 + _it), R_VSRC(10 + _it), 6
    R4_V_MUL_F32_E32     (10 + _it), R_VSRC(10 + _it), (19 + _it)
%assign _it (_it + 1)
%endrep

.store_out:
    R4_GLOBAL_STORE_B32  3, 10, 4, 0
    R4_GLOBAL_STORE_B32  3, 11, 4, 1024
    R4_GLOBAL_STORE_B32  3, 12, 4, 2048
    R4_GLOBAL_STORE_B32  3, 13, 4, 3072
    R4_S_ADD_CO_U32      4, 4, 21
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  3, 14, 4, 0
    R4_GLOBAL_STORE_B32  3, 15, 4, 1024
    R4_GLOBAL_STORE_B32  3, 16, 4, 2048
    R4_GLOBAL_STORE_B32  3, 17, 4, 3072
    R4_S_ADD_CO_U32      4, 4, 21
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  3, 18, 4, 0

    R4_S_ENDPGM
