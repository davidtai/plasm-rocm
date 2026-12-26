; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_moe_group_tokens.asm
; RDNA4 (gfx1201) MoE Token Grouping + LPT Worklist for Prefill (128 experts).
;
; Single WG (block_x=128) counts (tok, slot) pairs per expert into exp_cnt[128],
; computes exclusive prefix sums into exp_off[129], scatters
; packed = (tok << 3) | slot into sorted[exp_off[e] .. exp_off[e]+exp_cnt[e]-1],
; and emits an LPT-ordered 64-token slab worklist at exp_cnt + 0x2000:
;   +0x2000: u32 n_tiles
;   +0x2004: u32 total_work (n_tiles * 36)
;   +0x2010: { u32 meta = (tile_n << 16) | e; u32 off = exp_off[e] + m_start; }[n_tiles]
;
; Kernarg (40B):
;   +0x00 u64 topk_ids (U32[B, 8])
;   +0x08 u64 exp_cnt  (U32[128], 64 KiB region; worklist at +0x2000)
;   +0x10 u64 exp_off  (U32[129])
;   +0x18 u64 sorted   (U32[B * 8])
;   +0x20 u32 B        (0..2048)
;   +0x24 u32 pad
; Launch: block_x = 128, grid_x = 128, lds_bytes = 1024
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 40, 1024, 24, 0, 0x80
times (256 - 64) db 0

%macro R4_DS_ADD_U32 3              ; vaddr, vdata, offset16
    dd (0xD8000000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_ADD_RTN_U32 4          ; vdst, vaddr, vdata, offset16
    dd (0xD8800000 | ((%4) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; 128-element exclusive prefix sum over in_v -> exc_v, total -> s_tot, inclusive -> v7.
; Requires v2=0, v8=lane(0..31), v9=wave_id(0..3). Uses LDS[512..527], v7, v10..v14, s16.
%macro SCAN128 3                    ; in_v, exc_v, s_tot
    R4_V_MOV_B32_E32     7, R_VSRC(%1)
%assign _d 1
%rep 5
    R4_V_ADD_NC_U32_E32  10, R_NEG(_d), 8
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_DS_BPERMUTE_B32   11, 10, 7
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  11, R_VSRC(7), 11
    R4_V_CMP_LE_U32_E32  R_IMM(_d), 8
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 11
%assign _d (_d << 1)
%endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(31), 8
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 9
    R4_DS_STORE_B32      10, 7, 512
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_DS_LOAD_B32       10, 2, 512                 ; w0
    R4_DS_LOAD_B32       11, 2, 516                 ; w1
    R4_DS_LOAD_B32       12, 2, 520                 ; w2
    R4_DS_LOAD_B32       13, 2, 524                 ; w3
    R4_S_WAIT_DSCNT      0

    R4_V_MOV_B32_E32     14, R_IMM(0)
    R4_V_CMP_LE_U32_E32  R_IMM(1), 9
    R4_V_ADD_NC_U32_E32  4, R_VSRC(14), 10
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 4
    R4_V_CMP_LE_U32_E32  R_IMM(2), 9
    R4_V_ADD_NC_U32_E32  4, R_VSRC(14), 11
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 4
    R4_V_CMP_LE_U32_E32  R_IMM(3), 9
    R4_V_ADD_NC_U32_E32  4, R_VSRC(14), 12
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 4

    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 14           ; global inclusive prefix
    R4_V_SUB_NC_U32_E32  %2, R_VSRC(7), %1          ; global exclusive prefix

    R4_V_ADD_NC_U32_E32  10, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32  12, R_VSRC(12), 13
    R4_V_ADD_NC_U32_E32  10, R_VSRC(10), 12
    R4_V_READFIRSTLANE_B32 %3, 10
    R4_S_BARRIER
%endmacro

; Emit single-slab bucket where lo < cnt <= hi (v16 = cnt, v15 = exp_off, s18 = cursor).
%macro EMIT_SINGLE_BUCKET 2         ; lo_excl, hi_incl
    R4_V_CMP_LT_U32_E32  R_IMM(%1), 16
    R4_S_MOV_B32         16, S_VCC_LO
    R4_V_CMP_GE_U32_E32  R_IMM(%2), 16
    R4_S_AND_B32         S_VCC_LO, S_VCC_LO, 16
    R4_V_CNDMASK_B32_E32 17, R_IMM(0), 3
    SCAN128              17, 18, 19
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip
    R4_V_CMP_NE_U32_E32  R_IMM(0), 17
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%restore
    R4_V_ADD_NC_U32_E32  19, 18, 18                 ; cursor + exc
    R4_V_LSHLREV_B32_E32 19, R_IMM(3), 19           ; * 8
    R4_V_LSHLREV_B32_E32 20, R_IMM(16), 16          ; cnt << 16
    R4_V_OR_B32_E32      20, R_VSRC(20), 0          ; meta = (cnt << 16) | e
    R4_GLOBAL_STORE_B32  19, 20, 20, 16
    R4_GLOBAL_STORE_B32  19, 15, 20, 20
%%restore:
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_ADD_CO_U32      18, 18, 19
%%skip:
%endmacro

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=ids, s[6:7]=cnt, s[8:9]=off, s[10:11]=sorted
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = B
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        14, 12, R_IMM(3)           ; s14 = N = B * 8
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(1)

    ; Zero LDS[0..511] expert histogram
    R4_DS_STORE_B32      1, 2, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Pass 1: count pairs per expert
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC0    .cnt_done
.cnt_lp:
    R4_V_ADD_NC_U32_E32  4, 15, 0
    R4_V_CMP_GT_U32_E32  14, 4                      ; N > i
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    R4_GLOBAL_LOAD_B32   6, 5, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_ADD_U32        6, 3, 0
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_MOV_B32_LIT     17, 128
    R4_S_ADD_CO_U32      15, 15, 17
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .cnt_lp
.cnt_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Pass 2: store exp_cnt[tid] and compute 128-element exclusive prefix sum
    R4_DS_LOAD_B32       16, 1, 0                   ; v16 = cnt[e]
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  1, 16, 6, 0

    R4_V_AND_B32_E32     8, R_IMM(31), 0            ; lane (0..31)
    R4_V_LSHRREV_B32_E32 9, R_IMM(5), 0             ; wave_id (0..3)

    SCAN128              16, 15, 19                 ; v15 = exp_off[e], v7 = inclusive

    ; Store exp_off[0..127] and LDS scatter cursors; thread 127 stores exp_off[128]
    R4_GLOBAL_STORE_B32  1, 15, 8, 0
    R4_DS_STORE_B32      1, 15, 512

    R4_S_MOV_B32_LIT     17, 127
    R4_V_CMP_EQ_U32_E32  17, 0
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_GLOBAL_STORE_B32  2, 7, 8, 512
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Pass 3: scatter packed = i = (tok << 3) | slot into sorted[pos]
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC0    .sct_done
.sct_lp:
    R4_V_ADD_NC_U32_E32  4, 15, 0
    R4_V_CMP_GT_U32_E32  14, 4
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    R4_GLOBAL_LOAD_B32   6, 5, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_ADD_RTN_U32    7, 6, 3, 512
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_GLOBAL_STORE_B32  7, 4, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_MOV_B32_LIT     17, 128
    R4_S_ADD_CO_U32      15, 15, 17
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .sct_lp
.sct_done:
    R4_S_BARRIER

    ; Pass 4: emit 4-bucket LPT 64-token slab worklist at exp_cnt + 0x2000
    ; s[20:21] = exp_cnt + 0x2000, s18 = running tile count
    R4_S_MOV_B32_LIT     17, 0x2000
    R4_S_ADD_CO_U32      20, 6, 17
    R4_S_ADD_CO_CI_U32   21, 7, R_IMM(0)
    R4_S_MOV_B32         18, R_IMM(0)

    ; Bucket 0: multi-slab hot experts (cnt > 64), emit all ceil(cnt/64) slabs consecutively
    R4_V_ADD_NC_U32_E32  17, R_IMM(63), 16
    R4_V_LSHRREV_B32_E32 17, R_IMM(6), 17           ; n_slabs = (cnt + 63) >> 6
    R4_V_CMP_LT_U32_E32  R_IMM(64), 16              ; 64 < cnt
    R4_V_CNDMASK_B32_E32 17, R_IMM(0), 17
    SCAN128              17, 18, 19
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .b0_done

    R4_V_CMP_NE_U32_E32  R_IMM(0), 17
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .b0_restore
    R4_V_MOV_B32_E32     19, R_IMM(0)               ; m_start = 0
    R4_V_MOV_B32_E32     21, R_VSRC(18)             ; tile_idx = exc
.b0_lp:
    R4_V_SUB_NC_U32_E32  20, R_VSRC(16), 19         ; rem = cnt - m_start
    R4_V_MOV_B32_E32     23, R_IMM(64)
    R4_V_CMP_LT_U32_E32  R_IMM(64), 20              ; 64 < rem
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 23         ; tile_n = min(64, rem)
    R4_V_LSHLREV_B32_E32 20, R_IMM(16), 20
    R4_V_OR_B32_E32      20, R_VSRC(20), 0          ; meta = (tile_n << 16) | e
    R4_V_ADD_NC_U32_E32  22, R_VSRC(15), 19         ; off = exp_off + m_start
    R4_V_LSHLREV_B32_E32 23, R_IMM(3), 21           ; byte_off = tile_idx * 8
    R4_GLOBAL_STORE_B32  23, 20, 20, 16
    R4_GLOBAL_STORE_B32  23, 22, 20, 20
    R4_V_ADD_NC_U32_E32  21, R_IMM(1), 21
    R4_V_ADD_NC_U32_E32  19, R_IMM(64), 19
    R4_V_CMP_LT_U32_E32  R_VSRC(19), 16             ; m_start < cnt
    R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
    R4_S_CBRANCH_EXECNZ  .b0_lp
.b0_restore:
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_ADD_CO_U32      18, 18, 19
.b0_done:

    ; Bucket 1: 32 < cnt <= 64
    EMIT_SINGLE_BUCKET   32, 64
    ; Bucket 2: 16 < cnt <= 32
    EMIT_SINGLE_BUCKET   16, 32
    ; Bucket 3: 0 < cnt <= 16
    EMIT_SINGLE_BUCKET   0, 16

    ; Thread 0 writes header: [exp_cnt + 0x2000] = n_tiles, [+0x2004] = n_tiles * 36
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_MUL_I32         22, 18, R_IMM(36)
    R4_V_MOV_B32_E32     19, 18
    R4_V_MOV_B32_E32     20, 22
    R4_GLOBAL_STORE_B32  2, 19, 20, 0
    R4_GLOBAL_STORE_B32  2, 20, 20, 4

.done:
    R4_S_ENDPGM
