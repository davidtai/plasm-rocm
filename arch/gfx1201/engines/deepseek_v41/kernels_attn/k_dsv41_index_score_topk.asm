; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/kernels_attn/k_dsv41_index_score_topk.asm
; DeepSeek-V4.1-Flash Sparse Indexer Scorer, L20 Candidate Block Maxima, and
; Exact 8+8+8+8 Radix Top-K Selector (lower index wins ties, ascending output).
;
; Kernarg (96B):
;   +0x00: u64 scores         ; f32[n_items] (m0/m1 out, m2 in)
;   +0x08: u64 idx_q          ; f32[32, 128] (m0/m1: query indexer heads)
;   +0x10: u64 idx_k_cache    ; bf16[max_comp, 128] (m0/m1: owner index keys)
;   +0x18: u64 idx_w          ; f32[32] (m0/m1: indexer head weights)
;   +0x20: u64 cand_blocks_in ; i32[n_cand_blocks] (m1 gather / m2 remap, NULL if direct)
;   +0x28: u64 block_max_out  ; f32[ceil(seen/8)] (m0 L20 block max + pin, NULL else)
;   +0x30: u64 topk_out       ; i32[topk_k] (m2 out: ascending indices, -1 invalid)
;   +0x38: u32 seen           ; visible compressed keys (pos + 1) / compress_ratio
;   +0x3C: u32 n_items        ; m0: seen | m1: n_cand_blocks*8 | m2: score count
;   +0x40: u32 topk_k         ; m2: 512 (keys) or 2048 (L20 candidate blocks)
;   +0x44: u32 mode           ; 0=direct score (+L20 block_max), 1=gather score, 2=radix top-K
;   +0x48: u32 flags          ; m2: bit0=drop -INF (-1), bit1=remap via cand_blocks_in
;   +0x4C: f32 wscale         ; 1.0 / (sqrt(128)*sqrt(32)) = 0.015625f (0x3C800000)
;   +0x50..0x5F: reserved
;
; Launch:
;   mode 0/1: block_x=256, grid_x=ceil(n_items/256)*256, lds=16384
;   mode 2:   block_x=256, grid_x=256, lds=16384 (uses 1280B)
; VGPRs: 64 (v0..v63)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "dsv41_attn_isa.inc"

RDNA4_KERNEL_DESC 256, 96, 16384, 64, 0, 0x80
times (256 - 64) db 0

; DS 128-bit vector load (vdst[0..3], vaddr, offset16)
%macro IDX_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

; Accumulate 8 dims (v8..v15) against 8 heads loaded in SGPRs s[32:95]
%macro IDX_DOT_8H_8D 1                              ; hbase (0, 8, 16, 24)
%assign _g 0
%rep 8
    R4_S_LOAD_B256       (32 + _g*8), 6, ((%1 + _g) * 512)
%assign _g (_g + 1)
%endrep
    R4_S_WAIT_KMCNT      0
%assign _d 0
%rep 8
    R4_V_FMAC_F32_E32    (32 + %1 + 0), (32 + 0*8 + _d), (8 + _d)
    R4_V_FMAC_F32_E32    (32 + %1 + 1), (32 + 1*8 + _d), (8 + _d)
    R4_V_FMAC_F32_E32    (32 + %1 + 2), (32 + 2*8 + _d), (8 + _d)
    R4_V_FMAC_F32_E32    (32 + %1 + 3), (32 + 3*8 + _d), (8 + _d)
    R4_V_FMAC_F32_E32    (32 + %1 + 4), (32 + 4*8 + _d), (8 + _d)
    R4_V_FMAC_F32_E32    (32 + %1 + 5), (32 + 5*8 + _d), (8 + _d)
    R4_V_FMAC_F32_E32    (32 + %1 + 6), (32 + 6*8 + _d), (8 + _d)
    R4_V_FMAC_F32_E32    (32 + %1 + 7), (32 + 7*8 + _d), (8 + _d)
%assign _d (_d + 1)
%endrep
%endmacro

    ; --- Load 96B kernarg ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=scores, s[6:7]=idx_q, s[8:9]=idx_k, s[10:11]=idx_w
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=cand_in, s[14:15]=bmax_out, s[16:17]=topk_out, s18=seen, s19=n_items
    R4_S_LOAD_B128       20, 0, 64                  ; s20=topk_k, s21=mode, s22=flags, s23=wscale
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave (0..7)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      21, R_IMM(2)
    R4_S_CBRANCH_SCC1    .mode2_topk

; ============================================================================
; MODE 0 (Direct) & MODE 1 (Candidate-Block Gather) Indexer Scorer
; ============================================================================
.score_entry:
    ; Compute slot = tgid * 256 + tid (v21), key_id (v22), valid (v23 = 1/0)
    R4_S_LSHL_B32        24, 2, R_IMM(8)            ; tgid * 256
    R4_V_ADD_NC_U32_E32  21, 24, 0                  ; v21 = slot
    R4_V_MOV_B32_E32     23, R_IMM(0)               ; v23 = valid = 0
    R4_V_MOV_B32_E32     22, R_IMM(0)               ; v22 = key_id = 0

    R4_S_CMP_EQ_U32      21, R_IMM(1)
    R4_S_CBRANCH_SCC1    .resolve_gather

    ; Mode 0 (Direct): valid = (slot < seen), key_id = valid ? slot : 0
    R4_V_CMP_GT_U32_E32  18, 21                     ; vcc = (seen > slot)
    R4_V_MOV_B32_E32     4, R_IMM(1)
    R4_V_CNDMASK_B32_E32 23, R_IMM(0), 4            ; valid = (slot < seen)
    R4_V_CNDMASK_B32_E32 22, R_IMM(0), 21           ; key_id = valid ? slot : 0
    R4_S_BRANCH          .resolve_done

.resolve_gather:
    ; Mode 1 (Gather): cb = slot >> 3, off = slot & 7
    R4_V_CMP_GT_U32_E32  19, 21                     ; vcc = (n_items > slot)
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .gath_skip
    R4_V_LSHRREV_B32_E32 4, R_IMM(3), 21            ; cb = slot >> 3
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; cb * 4
    R4_GLOBAL_LOAD_B32   5, 4, 12, 0                ; v5 = blk = cand_blocks_in[cb]
    R4_S_WAIT_LOADCNT    0
    ; valid iff (blk >= 0) && ((blk << 3) + (slot & 7) < seen)
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 5             ; blk * 8
    R4_V_AND_B32_E32     7, R_IMM(7), 21            ; off = slot & 7
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 7            ; gid = blk*8 + off
    ; blk < 0 iff (0 > i32(blk))
    R4_V_CMP_GT_I32_E32  R_IMM(0), 5                ; vcc = (0 > blk) = (blk < 0)
    R4_S_MOV_B32         30, S_VCC_LO
    R4_V_CMP_GT_U32_E32  18, 6                      ; vcc = (seen > gid)
    R4_S_AND_NOT1_B32    S_VCC_LO, S_VCC_LO, 30     ; vcc = (gid < seen) && !(blk < 0)
    R4_V_MOV_B32_E32     4, R_IMM(1)
    R4_V_CNDMASK_B32_E32 23, R_IMM(0), 4            ; valid
    R4_V_CNDMASK_B32_E32 22, R_IMM(0), 6            ; key_id = valid ? gid : 0
.gath_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29

.resolve_done:
    ; Initialize score = -INF (v24); skip wave if no lane is valid
    R4_V_MOV_B32_LIT     24, DSV41_NEG_INF
    R4_V_CMP_NE_U32_E32  R_IMM(0), 23
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    .dot_skip

    ; Zero dots[0..31] (v32..v63)
%assign _h 0
%rep 32
    R4_V_MOV_B32_E32     (32 + _h), R_IMM(0)
%assign _h (_h + 1)
%endrep

    ; Precompute 4-lane-per-64B-cacheline coalesced addresses for 4 groups of 8 keys
    ; q = lane >> 2 (0..7), f = lane & 3 (0..3)
    R4_V_AND_B32_E32     16, R_IMM(3), 1            ; v16 = f (0..3)
    R4_V_LSHLREV_B32_E32 17, R_IMM(4), 16           ; v17 = f * 16
    R4_V_LSHRREV_B32_E32 18, R_IMM(2), 1            ; v18 = q (0..7)
%assign _m 0
%rep 4
    R4_V_ADD_NC_U32_E32  19, R_IMM(_m * 8), 18      ; src_lane = m*8 + q
    R4_V_LSHLREV_B32_E32 19, R_IMM(2), 19           ; src_lane * 4
    R4_DS_BPERMUTE_B32   4, 19, 22                  ; key_id of m*8 + q
    R4_DS_BPERMUTE_B32   5, 19, 23                  ; valid of m*8 + q
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 (25 + _m), R_IMM(8), 4     ; key_id * 256
    R4_V_ADD_NC_U32_E32  (25 + _m), R_VSRC(25 + _m), 17 ; + f * 16
    R4_V_CMP_NE_U32_E32  R_IMM(0), 5
    R4_S_MOV_B32         (24 + _m), S_VCC_LO        ; s(24+m) = valid mask for group m
%assign _m (_m + 1)
%endrep

    ; Wave-private 2048B LDS slice with XOR bank swizzle (wave*2048)
    ; swz_f = (lane & 3) ^ ((lane >> 3) & 3)
    R4_V_LSHRREV_B32_E32 30, R_IMM(1), 1            ; lane >> 1
    R4_V_AND_B32_E32     30, R_IMM(3), 30           ; v30 = (lane >> 1) & 3 (read swizzle)
    R4_V_LSHRREV_B32_E32 19, R_IMM(3), 1            ; lane >> 3
    R4_V_AND_B32_E32     19, R_IMM(3), 19           ; (lane >> 3) & 3
    R4_V_XOR_B32_E32     19, R_VSRC(16), 19         ; swz_f
    R4_V_LSHLREV_B32_E32 19, R_IMM(4), 19           ; swz_f * 16
    R4_V_LSHLREV_B32_E32 20, R_IMM(11), 2           ; wave * 2048
    R4_V_LSHLREV_B32_E32 29, R_IMM(6), 1            ; lane * 64
    R4_V_ADD_NC_U32_E32  29, R_VSRC(20), 29         ; v29 = wave*2048 + lane*64 (read base)
    R4_V_LSHLREV_B32_E32 18, R_IMM(6), 18           ; q * 64
    R4_V_ADD_NC_U32_E32  20, R_VSRC(20), 18         ; wave*2048 + q*64
    R4_V_ADD_NC_U32_E32  20, R_VSRC(20), 19         ; v20 = store base (m*512 added via offset)

    ; 4 outer passes x 64B (32 bf16 dims per pass) = 128 dims
    R4_S_MOV_B32         28, R_IMM(4)
.pass_lp:
    ; Coalesced 64B cacheline loads for 4 groups of 8 keys -> v[4:19]
%assign _m 0
%rep 4
    R4_S_AND_SAVEEXEC_B32 29, (24 + _m)
    R4_GLOBAL_LOAD_B128  (4 + _m * 4), (25 + _m), 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_V_ADD_NC_U32_E32  (25 + _m), R_IMM(64), (25 + _m)
%assign _m (_m + 1)
%endrep
    R4_S_WAIT_LOADCNT    0
    R4_COLL_DS_STORE_B128 20, 4,  0
    R4_COLL_DS_STORE_B128 20, 8,  512
    R4_COLL_DS_STORE_B128 20, 12, 1024
    R4_COLL_DS_STORE_B128 20, 16, 1536
    R4_S_WAIT_DSCNT      0

    ; 4 inner chunks x 8 bf16 dims = 32 dims
    R4_S_MOV_B32         30, R_IMM(0)
.chunk_lp:
    R4_V_XOR_B32_E32     31, 30, 30                 ; c ^ ((lane >> 1) & 3)
    R4_V_LSHLREV_B32_E32 31, R_IMM(4), 31           ; * 16
    R4_V_ADD_NC_U32_E32  31, R_VSRC(29), 31         ; lds_read_addr
    IDX_DS_LOAD_B128     4, 31, 0
    R4_S_WAIT_DSCNT      0
    DSV41_UNPACK_BF16X2  8,  9,  4
    DSV41_UNPACK_BF16X2  10, 11, 5
    DSV41_UNPACK_BF16X2  12, 13, 6
    DSV41_UNPACK_BF16X2  14, 15, 7

    IDX_DOT_8H_8D        0
    IDX_DOT_8H_8D        8
    IDX_DOT_8H_8D        16
    IDX_DOT_8H_8D        24

    R4_S_ADD_CO_U32      6, 6, R_IMM(32)            ; idx_q += 8 f32s
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, R_IMM(4)
    R4_S_CBRANCH_SCC1    .chunk_lp

    R4_S_SUB_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pass_lp

    ; Load idx_w[0..31] into s[32:63] and sum ws[h] * max(dots[h], 0.0f) for valid lanes
    R4_S_LOAD_B256       32, 10, 0
    R4_S_LOAD_B256       40, 10, 32
    R4_S_LOAD_B256       48, 10, 64
    R4_S_LOAD_B256       56, 10, 96
    R4_S_WAIT_KMCNT      0
    R4_V_CMP_NE_U32_E32  R_IMM(0), 23
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_MOV_B32_E32     24, R_IMM(0)               ; score = 0.0f
    R4_V_MOV_B32_E32     17, 23                     ; v17 = wscale
%assign _h 0
%rep 32
    R4_V_MUL_F32_E32     18, (32 + _h), 17          ; ws[h] = idx_w[h] * wscale
    R4_V_MAX_NUM_F32_E32 (32 + _h), R_IMM(0), (32 + _h)
    R4_V_FMAC_F32_E32    24, R_VSRC(18), (32 + _h)
%assign _h (_h + 1)
%endrep
    R4_S_MOV_B32         S_EXEC_LO, 29

.dot_skip:

    ; Write scores[slot] for slot < n_items
    R4_V_CMP_GT_U32_E32  19, 21                     ; vcc = (n_items > slot)
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .st_sc_skip
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 21            ; slot * 4
    R4_GLOBAL_STORE_B32  4, 24, 4, 0
.st_sc_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29

    ; Mode 0 optional L20 candidate block max + pin newest block to +INF
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .score_done
    R4_S_OR_B32          24, 14, 15                 ; block_max_out != NULL?
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .score_done
    R4_S_CMP_EQ_U32      18, R_IMM(0)               ; seen == 0?
    R4_S_CBRANCH_SCC1    .score_done

    ; 8-lane DPP max across each block of 8 keys (xor 1, 2, 4)
    R4_COLL_V_MAX_NUM_F32_DPP 24, 24, 24, 0x00B1
    R4_COLL_V_MAX_NUM_F32_DPP 24, 24, 24, 0x004E
    R4_COLL_V_MAX_NUM_F32_DPP 24, 24, 24, 0x0164

    ; Lane (tid & 7) == 0 holds block b = slot >> 3
    R4_V_AND_B32_E32     4, R_IMM(7), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .bmax_skip
    R4_V_LSHRREV_B32_E32 5, R_IMM(3), 21            ; v5 = b = slot >> 3
    R4_S_ADD_CO_U32      25, 18, R_IMM(7)
    R4_S_LSHR_B32        25, 25, R_IMM(3)           ; s25 = n_blocks = (seen + 7) >> 3
    R4_S_SUB_CO_U32      26, 18, R_IMM(1)
    R4_S_LSHR_B32        26, 26, R_IMM(3)           ; s26 = last_block = (seen - 1) >> 3
    ; Pin newest block b == last_block to +INFINITY
    R4_V_MOV_B32_LIT     6, DSV41_POS_INF
    R4_V_CMP_EQ_U32_E32  26, 5                      ; vcc = (b == last_block)
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 6
    ; Store if b < n_blocks
    R4_V_CMP_GT_U32_E32  25, 5                      ; vcc = (n_blocks > b)
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .bmax_st_skip
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 5             ; b * 4
    R4_GLOBAL_STORE_B32  6, 24, 14, 0
.bmax_st_skip:
    R4_S_MOV_B32         S_EXEC_LO, 30
.bmax_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29
.score_done:
    R4_S_ENDPGM

; ============================================================================
; MODE 2: Exact 8+8+8+8 Radix Top-K Selector (1 WG of 256 threads)
;   Input: scores[0..n_items-1], topk_k, seen, flags, cand_blocks_in
;   Output: topk_out[0..topk_k-1] ascending, lower index wins ties
; ============================================================================
.mode2_topk:
    ; Fast path: n_items <= topk_k -> emit 0..n_items-1 (remapped/filtered) + -1 pad
    R4_S_CMP_LE_U32      19, 20                     ; n_items <= topk_k?
    R4_S_CBRANCH_SCC0    .radix_start

    R4_V_MOV_B32_E32     3, R_VSRC(0)               ; v3 = i = tid
.direct_lp:
    R4_V_CMP_GT_U32_E32  20, 3                      ; vcc = (topk_k > i)
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .direct_done
    R4_V_MOV_B32_E32     4, R_NEG(1)                ; default id = -1
    ; Active lanes with i < n_items resolve id
    R4_V_CMP_GT_U32_E32  19, 3                      ; vcc = (n_items > i)
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .direct_st
    R4_V_MOV_B32_E32     4, R_VSRC(3)               ; id = i
    ; If flags & 2: remap via cand_blocks_in[i >> 3] * 8 + (i & 7)
    R4_S_BITCMP1_B32     22, R_IMM(1)
    R4_S_CBRANCH_SCC0    .direct_no_remap
    R4_V_LSHRREV_B32_E32 5, R_IMM(3), 3             ; cb = i >> 3
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5             ; cb * 4
    R4_GLOBAL_LOAD_B32   6, 5, 12, 0                ; blk
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 6             ; blk * 8
    R4_V_AND_B32_E32     8, R_IMM(7), 3             ; off
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 8            ; gid
    R4_V_CMP_GT_I32_E32  R_IMM(0), 6                ; blk < 0?
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GT_U32_E32  18, 7                      ; gid < seen?
    R4_S_AND_NOT1_B32    S_VCC_LO, S_VCC_LO, 31
    R4_V_CNDMASK_B32_E32 4, R_NEG(1), 7
.direct_no_remap:
    ; If flags & 1: drop -INFINITY -> -1
    R4_S_BITCMP1_B32     22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .direct_st
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   6, 5, 4, 0                 ; scores[i]
    R4_S_WAIT_LOADCNT    0
    R4_V_MOV_B32_LIT     7, DSV41_NEG_INF
    R4_V_CMP_EQ_U32_E32  R_VSRC(7), 6               ; bits == -INF?
    R4_V_MOV_B32_E32     8, R_NEG(1)
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 8
.direct_st:
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 3
    R4_GLOBAL_STORE_B32  5, 4, 16, 0
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_V_ADD_NC_U32_LIT  3, 256, 3
    R4_S_BRANCH          .direct_lp
.direct_done:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_ENDPGM

    ; --- Full 4-pass 8-bit Radix Select (n_items > topk_k) ---
    ; s24=prefix, s25=k_rem, s26=mask, s27=shift (24,16,8,0)
.radix_start:
    R4_S_MOV_B32         24, R_IMM(0)               ; prefix = 0
    R4_S_MOV_B32         25, 20                     ; k_rem = topk_k
    R4_S_MOV_B32         26, R_IMM(0)               ; mask = 0
    R4_S_MOV_B32         27, R_IMM(24)              ; shift = 24
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 0            ; v20 = tid * 4 (LDS hist offset)
    R4_V_MOV_B32_E32     21, R_IMM(1)               ; v21 = 1 (atomic increment)

.rad_pass:
    ; 1. Zero hist[0..255]
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_DS_STORE_B32      20, 4, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 2. Histogram over scores[0..n_items-1]
    R4_S_MOV_B32         28, R_IMM(0)               ; base = 0
.hist_lp:
    R4_S_CMP_LT_U32      28, 19
    R4_S_CBRANCH_SCC0    .hist_done
    R4_V_ADD_NC_U32_E32  3, 28, 0                   ; i = base + tid
    R4_V_CMP_GT_U32_E32  19, 3                      ; vcc = (n_items > i)
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .hist_next
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3             ; i * 4
    R4_GLOBAL_LOAD_B32   5, 4, 4, 0                 ; f = scores[i]
    R4_S_WAIT_LOADCNT    0
    DSV41_FLOAT_SORT_KEY 6, 5, 7, 8                 ; v6 = sortable u32 key
    R4_V_AND_B32_E32     7, 26, 6                   ; key & mask
    R4_V_CMP_EQ_U32_E32  24, 7                      ; (key & mask) == prefix?
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .hist_nomatch
    R4_V_LSHRREV_B32_E32 8, 27, 6                   ; key >> shift
    R4_V_AND_B32_LIT     8, 0x000000FF, 8           ; bin (0..255)
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8             ; bin * 4
    R4_DS_ADD_U32        8, 21, 0                   ; hist[bin] += 1
.hist_nomatch:
    R4_S_MOV_B32         S_EXEC_LO, 30
.hist_next:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_ADD_CO_U32      28, 28, R_IMM(64)
    R4_S_ADD_CO_U32      28, 28, R_IMM(64)
    R4_S_ADD_CO_U32      28, 28, R_IMM(64)
    R4_S_ADD_CO_U32      28, 28, R_IMM(64)          ; base += 256
    R4_S_BRANCH          .hist_lp
.hist_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 3. Thread 0 scans hist[255..0] to pick threshold bin
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .scan_skip
    R4_S_MOV_B32         31, R_IMM(0)               ; acc = 0
    R4_S_MOV_B32_LIT     32, 255                    ; b = 255
.scan_lp:
    R4_V_MOV_B32_E32     4, 32
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; b * 4
    R4_DS_LOAD_B32       5, 4, 0                    ; c = hist[b]
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 33, 5                    ; s33 = c
    R4_S_ADD_CO_U32      34, 31, 33                 ; acc + c
    R4_S_CMP_GE_U32      34, 25                     ; (acc + c) >= k_rem?
    R4_S_CBRANCH_SCC1    .scan_found
    R4_S_MOV_B32         31, 34                     ; acc += c
    R4_S_SUB_CO_U32      32, 32, R_IMM(1)           ; b--
    R4_S_BRANCH          .scan_lp
.scan_found:
    R4_S_LSHL_B32        35, 32, 27                 ; b << shift
    R4_S_OR_B32          24, 24, 35                 ; prefix |= b << shift
    R4_S_SUB_CO_U32      25, 25, 31                 ; k_rem -= acc
    R4_S_MOV_B32_LIT     35, 0x000000FF
    R4_S_LSHL_B32        35, 35, 27
    R4_S_OR_B32          26, 26, 35                 ; mask |= 0xFF << shift
    ; Store (prefix, k_rem, mask) to LDS[1024..1032]
    R4_V_MOV_B32_LIT     4, 1024
    R4_V_MOV_B32_E32     5, 24
    R4_V_MOV_B32_E32     6, 25
    R4_V_MOV_B32_E32     7, 26
    R4_DS_STORE_B32      4, 5, 0
    R4_DS_STORE_B32      4, 6, 4
    R4_DS_STORE_B32      4, 7, 8
    R4_S_WAIT_DSCNT      0
.scan_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER

    ; Broadcast updated (prefix, k_rem, mask) to all waves
    R4_V_MOV_B32_LIT     4, 1024
    R4_DS_LOAD_B32       5, 4, 0
    R4_DS_LOAD_B32       6, 4, 4
    R4_DS_LOAD_B32       7, 4, 8
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 24, 5
    R4_V_READFIRSTLANE_B32 25, 6
    R4_V_READFIRSTLANE_B32 26, 7

    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .emit_start
    R4_S_SUB_CO_U32      27, 27, R_IMM(8)
    R4_S_BRANCH          .rad_pass

    ; --- Ascending Emission Pass ---
    ; s24 = thresh, s25 = eq_budget
.emit_start:
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .emit_init_skip
    R4_V_MOV_B32_LIT     4, 1168
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_DS_STORE_B32      4, 5, 0                    ; out_pos = 0
    R4_DS_STORE_B32      4, 5, 4                    ; eq_taken = 0
    R4_S_WAIT_DSCNT      0
.emit_init_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER

    R4_S_MOV_B32         28, R_IMM(0)               ; base = 0
.emit_lp:
    R4_S_CMP_LT_U32      28, 19
    R4_S_CBRANCH_SCC0    .emit_done
    R4_V_ADD_NC_U32_E32  3, 28, 0                   ; v3 = i = base + tid
    R4_V_CMP_GT_U32_E32  19, 3                      ; vcc = (n_items > i)
    R4_S_MOV_B32         31, S_VCC_LO               ; s31 = ib_mask

    ; Load f = in_bounds ? scores[i] : -INF
    R4_V_MOV_B32_LIT     5, DSV41_NEG_INF
    R4_S_AND_SAVEEXEC_B32 29, 31
    R4_S_CBRANCH_EXECZ   .emit_ld_skip
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 4, 0                 ; v5 = scores[i]
    R4_S_WAIT_LOADCNT    0
.emit_ld_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29

    DSV41_FLOAT_SORT_KEY 6, 5, 7, 8                 ; v6 = key
    ; gt_mask = ib_mask & (thresh < key)
    R4_V_CMP_LT_U32_E32  24, 6
    R4_S_AND_B32         32, S_VCC_LO, 31           ; s32 = gt_mask
    ; eq_mask = ib_mask & (thresh == key)
    R4_V_CMP_EQ_U32_E32  24, 6
    R4_S_AND_B32         33, S_VCC_LO, 31           ; s33 = eq_mask

    ; Per-wave gt_cnt and eq_cnt -> LDS[1040 + wave*4], LDS[1072 + wave*4]
    R4_S_BCNT1_I32_B32   34, 32                     ; gt_cnt
    R4_S_BCNT1_I32_B32   35, 33                     ; eq_cnt
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1                ; lane == 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .emit_cnt_skip
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 2             ; wave * 4
    R4_V_MOV_B32_E32     7, 34
    R4_V_MOV_B32_E32     8, 35
    R4_DS_STORE_B32      4, 7, 1040
    R4_DS_STORE_B32      4, 8, 1072
    R4_S_WAIT_DSCNT      0
.emit_cnt_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER

    ; Thread 0 computes 8-wave prefix offsets for pick_off[0..7] & eq_before[0..7]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .emit_pfx_skip
    R4_V_MOV_B32_LIT     4, 1168
    R4_DS_LOAD_B32       7, 4, 0                    ; cur_out
    R4_DS_LOAD_B32       8, 4, 4                    ; cur_eq
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 36, 7                    ; s36 = cur_out
    R4_V_READFIRSTLANE_B32 37, 8                    ; s37 = cur_eq
    R4_S_MOV_B32         38, R_IMM(0)               ; w = 0..7
.pfx_lp:
    R4_V_MOV_B32_E32     4, 38
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; w * 4
    R4_DS_LOAD_B32       7, 4, 1040                 ; gc
    R4_DS_LOAD_B32       8, 4, 1072                 ; ec
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 39, 7                    ; s39 = gc
    R4_V_READFIRSTLANE_B32 40, 8                    ; s40 = ec
    ; Store pick_off[w] = cur_out, eq_before[w] = cur_eq
    R4_V_MOV_B32_E32     7, 36
    R4_V_MOV_B32_E32     8, 37
    R4_DS_STORE_B32      4, 7, 1104
    R4_DS_STORE_B32      4, 8, 1136
    ; rem = (cur_eq < eq_budget) ? (eq_budget - cur_eq) : 0
    R4_S_CMP_LT_U32      37, 25
    R4_S_CBRANCH_SCC0    .pfx_no_rem
    R4_S_SUB_CO_U32      41, 25, 37                 ; rem
    R4_S_MIN_U32         41, 40, 41                 ; take = min(ec, rem)
    R4_S_BRANCH          .pfx_adv
.pfx_no_rem:
    R4_S_MOV_B32         41, R_IMM(0)
.pfx_adv:
    R4_S_ADD_CO_U32      36, 36, 39                 ; cur_out += gc
    R4_S_ADD_CO_U32      36, 36, 41                 ; cur_out += take
    R4_S_ADD_CO_U32      37, 37, 40                 ; cur_eq  += ec
    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(8)
    R4_S_CBRANCH_SCC1    .pfx_lp
    ; Write back updated cur_out, cur_eq
    R4_V_MOV_B32_LIT     4, 1168
    R4_V_MOV_B32_E32     7, 36
    R4_V_MOV_B32_E32     8, 37
    R4_DS_STORE_B32      4, 7, 0
    R4_DS_STORE_B32      4, 8, 4
    R4_S_WAIT_DSCNT      0
.emit_pfx_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER

    ; Each wave loads its pick_off[wave] (s36) and eq_before[wave] (s37)
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 2
    R4_DS_LOAD_B32       7, 4, 1104
    R4_DS_LOAD_B32       8, 4, 1136
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 36, 7                    ; my_out_base
    R4_V_READFIRSTLANE_B32 37, 8                    ; my_eq_before

    ; eq_rank = my_eq_before + mbcnt(eq_mask); take_eq = eq_mask & (eq_rank < eq_budget)
    R4_V_MBCNT_LO_U32_ZERO 7, 33                    ; lane exclusive popcount of eq_mask
    R4_V_ADD_NC_U32_E32  7, 37, 7                   ; eq_rank
    R4_V_CMP_GT_U32_E32  25, 7                      ; vcc = (eq_budget > eq_rank)
    R4_S_AND_B32         38, S_VCC_LO, 33           ; take_eq_mask
    R4_S_OR_B32          39, 32, 38                 ; pick_mask = gt_mask | take_eq_mask

    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC1    .emit_next

    ; Compute out_slot = my_out_base + mbcnt(pick_mask)
    R4_V_MBCNT_LO_U32_ZERO 7, 39
    R4_V_ADD_NC_U32_E32  7, 36, 7                   ; v7 = out_slot

    R4_S_AND_SAVEEXEC_B32 29, 39
    R4_S_CBRANCH_EXECZ   .emit_st_done
    R4_V_MOV_B32_E32     4, R_VSRC(3)               ; id = i
    ; Optional gather remap (flags & 2)
    R4_S_BITCMP1_B32     22, R_IMM(1)
    R4_S_CBRANCH_SCC0    .emit_no_remap
    R4_V_LSHRREV_B32_E32 8, R_IMM(3), 3             ; cb = i >> 3
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8             ; cb * 4
    R4_GLOBAL_LOAD_B32   9, 8, 12, 0                ; blk = cand_blocks_in[cb]
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 9            ; blk * 8
    R4_V_AND_B32_E32     11, R_IMM(7), 3            ; off
    R4_V_ADD_NC_U32_E32  10, R_VSRC(10), 11         ; gid
    R4_V_CMP_GT_I32_E32  R_IMM(0), 9                ; blk < 0?
    R4_S_MOV_B32         40, S_VCC_LO
    R4_V_CMP_GT_U32_E32  18, 10                     ; gid < seen?
    R4_S_AND_NOT1_B32    S_VCC_LO, S_VCC_LO, 40
    R4_V_CNDMASK_B32_E32 4, R_NEG(1), 10
.emit_no_remap:
    ; Optional drop -INF (flags & 1)
    R4_S_BITCMP1_B32     22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .emit_store
    R4_V_MOV_B32_LIT     8, DSV41_NEG_INF
    R4_V_CMP_EQ_U32_E32  R_VSRC(8), 5               ; scores[i] == -INF?
    R4_V_MOV_B32_E32     9, R_NEG(1)
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 9
.emit_store:
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 7             ; out_slot * 4
    R4_GLOBAL_STORE_B32  8, 4, 16, 0
.emit_st_done:
    R4_S_MOV_B32         S_EXEC_LO, 29

.emit_next:
    R4_S_BARRIER
    R4_S_ADD_CO_U32      28, 28, R_IMM(64)
    R4_S_ADD_CO_U32      28, 28, R_IMM(64)
    R4_S_ADD_CO_U32      28, 28, R_IMM(64)
    R4_S_ADD_CO_U32      28, 28, R_IMM(64)          ; base += 256
    R4_S_BRANCH          .emit_lp
.emit_done:
    R4_S_ENDPGM
