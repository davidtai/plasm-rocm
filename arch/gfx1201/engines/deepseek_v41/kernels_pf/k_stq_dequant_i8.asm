; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_stq_dequant_i8.asm - RDNA4 (gfx1201) Zero-LDS Decode-Once STQ -> INT8
;
; Decodes STQ SPEC1 n=64 (fmt=0), SPEC1 n=96 (fmt=1), or PAIR1 n=24..64 (fmt=2)
; weights (pack or pair_major, grouped G >= 1, batched U >= 1) into WMMA-tiled
; INT8 + per-(row, K/128) FP32 scale:
;   w_i8[u, g, kb, tn, kt, r, k16] : exact U * G * N * K bytes (zero padding!)
;   w_scale[u, g, kb, n]           : exact U * G * (K/128) * N * 4 bytes (f32)
;
; 1 Wave32 owns 1 block (u, g, kb, tn) = 16 output rows x 128 K-elements:
;   - Decodes 8 contiguous 16x16 trellis tiles in registers (32 VGPRs fp16x2),
;     finds per-row amax across all 128 K-elements via packed fp16 max + x16
;     bpermute, quantizes to signed i8 [-127..127] and writes 2048 contiguous
;     bytes (8 x 256B coalesced global_store_b64) + 16 contiguous f32 scales.
;
; Kernarg (96B):
;   +0x00: u64 w_i8          (i8[U, G, K/128, N/16, 8, 16, 16])
;   +0x08: u64 w_scale       (f32[U, G, K/128, N])
;   +0x10: u64 trellis       (u16* if flags&8==0, else u64* trellis_ptrs[U])
;   +0x18: u64 pair1_table   (PAIR1_GPU_TBL: 21 x 16B)
;   +0x20: u64 n_arr         (u32[U] rates n when fmt==2 & flags&8!=0)
;   +0x28: u32 N             (output dim, multiple of 128)
;   +0x2C: u32 K             (input dim, multiple of 128)
;   +0x30: u32 G             (0 or 1 -> 1; 8 for wo_a)
;   +0x34: u32 U             (0 or 1 -> 1; 1..16 for batched MoE)
;   +0x38: u32 fmt           (0=SPEC1_n64, 1=SPEC1_n96, 2=PAIR1)
;   +0x3C: u32 flags         (bit0: 0=pack,1=pm; bits2:1: 0=w16,1=w18,2=w16_18; bit3: ptr_array)
;   +0x40: u32 n_val         (scalar rate n when fmt==2 & flags&8==0)
;   +0x44: u32 mult          (0 -> default for SPEC1 n=64/96)
;   +0x48: u32 mask          (0 -> default for SPEC1 n=64/96)
;   +0x4C: u32 win_mask      (0 -> 0x7FFF w15)
;   +0x50..0x5F: reserved
;
; Launch: block_x = 128 (4 Wave32s),
;         grid_x  = ((U * G * (K/128) * (N/16) + 3) / 4) * 128,
;         lds_bytes = 0, VGPRs = 96
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "stq_tables.inc"
%include "dsv41_pf_isa.inc"

%macro R4_V_PK_MAX_NUM_F16 3
    dd (0xCC1C4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_PK_U8_F32 4
    dd (0xD6260000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | ((R_IMM(%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%define F32_INV_127             0x3C010204      ; 1.0f / 127.0f
%define F32_127                 0x42FE0000      ; 127.0f
%define F32_128_0               0x43000000      ; 128.0f (v_cvt_pk_u8_f32 uses RNE!)

RDNA4_KERNEL_DESC 256, 96, 0, 96, 0, 0x80
times (256 - 64) db 0

; Decode 2 SPEC1 codewords -> x4096 scaled fp16x2 in v_dst.
; Uses: s64=mult_lo16, s65=mult_hi16, s34=mask, s35=win_mask, v44=4096x2. Clobbers v60..v63.
%macro DQ_SPEC1_PAIR 3              ; v_dst, v_cw0, v_cw1
    R4_V_AND_B32_E32     60, 35, %2
    R4_V_AND_B32_E32     61, 35, %3
    R4_V_MUL_U32_U24_E32 62, 65, 60
    R4_V_MUL_U32_U24_E32 63, 65, 61
    R4_V_MUL_U32_U24_E32 60, 64, 60
    R4_V_MUL_U32_U24_E32 61, 64, 61
    R4_V_LSHL_ADD_U32    60, R_VSRC(62), R_IMM(16), R_VSRC(60)
    R4_V_LSHL_ADD_U32    61, R_VSRC(63), R_IMM(16), R_VSRC(61)
    R4_V_AND_B32_E32     62, 34, 60
    R4_V_AND_B32_E32     63, 34, 61
    R4_V_ADD_F16_LO_E32  %1, 62
    R4_V_ADD_F16_HI_E32  %1, 63
    PF_V_PK_MUL_F16      %1, R_VSRC(%1), R_VSRC(44)
%endmacro

; SPEC1 n=64 single K-tile decode -> transposed v[8 + kt*4 .. +3]
%macro DQ_SPEC1_N64_KT 2            ; kt (0..7), v_w
%if (%1) < 7
    R4_S_WAIT_LOADCNT    1
%else
    R4_S_WAIT_LOADCNT    0
%endif
    R4_V_MOV_B32_E32     50, R_VSRC(%2)
    R4_DS_BPERMUTE_B32   51, 4, 50
%if (%1) < 6
    R4_GLOBAL_LOAD_B32   %2, 2, 6, 0
    R4_S_ADD_CO_U32      6, 6, 22
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
%endif
    R4_S_WAIT_DSCNT      0

    R4_V_ALIGNBIT_B32    56, R_VSRC(51), R_VSRC(50), R_IMM(28)
    R4_V_ALIGNBIT_B32    57, R_VSRC(51), R_VSRC(50), R_IMM(24)
    DQ_SPEC1_PAIR        52, 56, 57

    R4_V_ALIGNBIT_B32    56, R_VSRC(51), R_VSRC(50), R_IMM(20)
    R4_V_ALIGNBIT_B32    57, R_VSRC(51), R_VSRC(50), R_IMM(16)
    DQ_SPEC1_PAIR        53, 56, 57

    R4_V_LSHRREV_B32_E32 56, R_IMM(12), 50
    R4_V_LSHRREV_B32_E32 57, R_IMM(8),  50
    DQ_SPEC1_PAIR        54, 56, 57

    R4_V_LSHRREV_B32_E32 56, R_IMM(4),  50
    DQ_SPEC1_PAIR        55, 56, 50

    STQ_W_TRANSPOSE_G12  (8 + (%1) * 4), 52, 53, 54, 55, 56, 41, 62, 63
%endmacro

; SPEC1 n=96 single K-tile decode -> transposed v[8 + kt*4 .. +3]
%macro DQ_SPEC1_N96_KT 3            ; kt (0..7), v_wA, v_wB
%if (%1) < 7
    R4_S_WAIT_LOADCNT    2
%else
    R4_S_WAIT_LOADCNT    0
%endif
    R4_DS_BPERMUTE_B32   50, 4, %2
    R4_DS_BPERMUTE_B32   53, 4, %3
    R4_DS_BPERMUTE_B32   51, 5, %2
    R4_DS_BPERMUTE_B32   54, 5, %3
    R4_DS_BPERMUTE_B32   52, 6, %2
    R4_DS_BPERMUTE_B32   55, 6, %3
    R4_S_WAIT_DSCNT      0

    R4_S_MOV_B32         S_VCC_LO, 56
    R4_V_CNDMASK_B32_E32 50, R_VSRC(50), 53         ; w_last
    R4_S_MOV_B32         S_VCC_LO, 57
    R4_V_CNDMASK_B32_E32 51, R_VSRC(51), 54         ; w_prev1
    R4_S_MOV_B32         S_VCC_LO, 58
    R4_V_CNDMASK_B32_E32 52, R_VSRC(52), 55         ; w_prev2

%if (%1) < 6
    R4_GLOBAL_LOAD_B32   %2, 2, 6, 0
    R4_GLOBAL_LOAD_B32   %3, 3, 6, 0
    R4_S_ADD_CO_U32      6, 6, 22
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
%endif

    R4_V_ALIGNBIT_B32    58, R_VSRC(51), R_VSRC(50), R_VSRC(7) ; d0
    R4_V_ALIGNBIT_B32    59, R_VSRC(52), R_VSRC(51), R_VSRC(7) ; d1

    R4_V_LSHRREV_B32_E32 56, R_IMM(10), 59
    R4_V_LSHRREV_B32_E32 57, R_IMM(4),  59
    DQ_SPEC1_PAIR        52, 56, 57

    R4_V_ALIGNBIT_B32    56, R_VSRC(59), R_VSRC(58), R_IMM(30)
    R4_V_ALIGNBIT_B32    57, R_VSRC(59), R_VSRC(58), R_IMM(24)
    DQ_SPEC1_PAIR        53, 56, 57

    R4_V_ALIGNBIT_B32    56, R_VSRC(59), R_VSRC(58), R_IMM(18)
    R4_V_ALIGNBIT_B32    57, R_VSRC(59), R_VSRC(58), R_IMM(12)
    DQ_SPEC1_PAIR        54, 56, 57

    R4_V_ALIGNBIT_B32    56, R_VSRC(59), R_VSRC(58), R_IMM(6)
    DQ_SPEC1_PAIR        55, 56, 58

    STQ_W_TRANSPOSE_G12  (8 + (%1) * 4), 52, 53, 54, 55, 56, 41, 62, 63
%endmacro

; PAIR1 single K-tile decode -> transposed v[8 + kt*4 .. +3]
%macro DQ_PAIR1_KT 2                ; kt (0..7), v_tw
%if (%1) < 6
    R4_S_WAIT_LOADCNT    2
%elif (%1) == 6
    R4_S_WAIT_LOADCNT    1
%else
    R4_S_WAIT_LOADCNT    0
%endif
    R4_DS_BPERMUTE_B32   50, 3, %2                  ; w_last
    R4_DS_BPERMUTE_B32   51, 4, %2                  ; w_prev
    R4_DS_BPERMUTE_B32   52, 5, %2                  ; w_prev2
    R4_S_WAIT_DSCNT      0

%if (%1) < 5
    R4_GLOBAL_LOAD_B32   %2, 2, 6, 0
    R4_S_ADD_CO_U32      6, 6, 22
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
%endif

    R4_V_ALIGNBIT_B32    59, R_VSRC(51), R_VSRC(50), R_VSRC(6)  ; lo32
    R4_V_ALIGNBIT_B32    58, R_VSRC(52), R_VSRC(51), R_VSRC(6)  ; hi32

    R4_V_ALIGNBIT_B32    52, R_VSRC(58), R_VSRC(59), 37
    R4_V_ALIGNBIT_B32    53, R_VSRC(58), R_VSRC(59), 38
    R4_V_LSHRREV_B32_E32 54, 39, 59
    R4_V_AND_B32_E32     52, 36, 52
    R4_V_AND_B32_E32     53, 36, 53
    R4_V_AND_B32_E32     54, 36, 54
    R4_V_AND_B32_E32     55, 36, 59

    R4_V_MUL_U32_U24_E32 60, 65, 52
    R4_V_MUL_U32_U24_E32 61, 65, 53
    R4_V_MUL_U32_U24_E32 62, 65, 54
    R4_V_MUL_U32_U24_E32 63, 65, 55
    R4_V_MUL_U32_U24_E32 52, 64, 52
    R4_V_MUL_U32_U24_E32 53, 64, 53
    R4_V_MUL_U32_U24_E32 54, 64, 54
    R4_V_MUL_U32_U24_E32 55, 64, 55
    R4_V_LSHL_ADD_U32    52, R_VSRC(60), R_IMM(16), R_VSRC(52)
    R4_V_LSHL_ADD_U32    53, R_VSRC(61), R_IMM(16), R_VSRC(53)
    R4_V_LSHL_ADD_U32    54, R_VSRC(62), R_IMM(16), R_VSRC(54)
    R4_V_LSHL_ADD_U32    55, R_VSRC(63), R_IMM(16), R_VSRC(55)
    R4_V_ALIGNBIT_B32    60, R_VSRC(52), R_VSRC(52), 33
    R4_V_ALIGNBIT_B32    61, R_VSRC(53), R_VSRC(53), 33
    R4_V_ALIGNBIT_B32    62, R_VSRC(54), R_VSRC(54), 33
    R4_V_ALIGNBIT_B32    63, R_VSRC(55), R_VSRC(55), 33
    R4_V_AND_B32_E32     52, 34, 52
    R4_V_AND_B32_E32     53, 34, 53
    R4_V_AND_B32_E32     54, 34, 54
    R4_V_AND_B32_E32     55, 34, 55
    R4_V_AND_B32_E32     60, 35, 60
    R4_V_AND_B32_E32     61, 35, 61
    R4_V_AND_B32_E32     62, 35, 62
    R4_V_AND_B32_E32     63, 35, 63
    R4_V_ADD_F16_LO_E32  52, 52
    R4_V_ADD_F16_LO_E32  53, 53
    R4_V_ADD_F16_LO_E32  54, 54
    R4_V_ADD_F16_LO_E32  55, 55
    R4_V_ADD_F16_HI_E32  52, 60
    R4_V_ADD_F16_HI_E32  53, 61
    R4_V_ADD_F16_HI_E32  54, 62
    R4_V_ADD_F16_HI_E32  55, 63
    PF_V_PK_MUL_F16      52, R_VSRC(52), R_VSRC(44)
    PF_V_PK_MUL_F16      53, R_VSRC(53), R_VSRC(44)
    PF_V_PK_MUL_F16      54, R_VSRC(54), R_VSRC(44)
    PF_V_PK_MUL_F16      55, R_VSRC(55), R_VSRC(44)

    STQ_W_TRANSPOSE_G12  (8 + (%1) * 4), 52, 53, 54, 55, 56, 41, 62, 63
%endmacro

    ; ========================================================================
    ; Load kernargs & decode blk_id -> (u, g, kb, tn)
    ; ========================================================================
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=w_i8, s[6:7]=w_scale, s[8:9]=trellis, s[10:11]=pair1_tbl
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=n_arr, s14=N, s15=K, s16=G, s17=U, s18=fmt, s19=flags
    R4_S_LOAD_B128       20, 0, 64                  ; s20=n_val, s21=mult, s23=mask, s24=win_mask
    R4_S_WAIT_KMCNT      0

    ; Move w_scale -> s[8:9] and trellis -> s[6:7] (swap so s[6:7]=trellis!)
    R4_S_MOV_B32         28, 6
    R4_S_MOV_B32         29, 7
    R4_S_MOV_B32         6,  8
    R4_S_MOV_B32         7,  9
    R4_S_MOV_B32         8,  28
    R4_S_MOV_B32         9,  29
    ; Fix: s23/s24 were loaded into s22/s23 by s_load_b128! Move s22->s23, s23->s24 cleanly:
    R4_S_MOV_B32         24, 23                     ; win_mask
    R4_S_MOV_B32         23, 22                     ; mask

    ; Defaults G=1, U=1
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_G
    R4_S_MOV_B32         16, R_IMM(1)
.have_G:
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_U
    R4_S_MOV_B32         17, R_IMM(1)
.have_U:

    ; Wave & lane IDs (4 Wave32s/WG)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 50, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 29, 50                   ; s29 = wave (0..3)

    R4_S_LSHL_B32        30, 2, R_IMM(2)
    R4_S_ADD_CO_U32      30, 30, 29                 ; s30 = blk_id

    ; ot = N/16, kb_cnt = K/128, blks_per_g = kb_cnt * ot, blks_per_u = G * blks_per_g
    R4_S_LSHR_B32        42, 14, R_IMM(4)           ; s42 = OT = N / 16
    R4_S_LSHR_B32        43, 15, R_IMM(7)           ; s43 = kb_cnt = K / 128
    R4_S_MUL_I32         44, 43, 42                 ; s44 = blks_per_g
    R4_S_MUL_I32         45, 16, 44                 ; s45 = blks_per_u
    R4_S_MUL_I32         46, 17, 45                 ; s46 = total_blks
    R4_S_CMP_LT_U32      30, 46
    R4_S_CBRANCH_SCC0    .exit

    ; u (s25) = blk_id / blks_per_u, rem = blk_id % blks_per_u
    R4_S_MOV_B32         25, R_IMM(0)
    R4_S_MOV_B32         47, 30
    R4_S_CMP_EQ_U32      17, R_IMM(1)
    R4_S_CBRANCH_SCC1    .div_u_done
.div_u:
    R4_S_CMP_LT_U32      47, 45
    R4_S_CBRANCH_SCC1    .div_u_done
    R4_S_SUB_CO_U32      47, 47, 45
    R4_S_ADD_CO_U32      25, 25, R_IMM(1)
    R4_S_BRANCH          .div_u
.div_u_done:

    ; g (s26) = rem / blks_per_g, rem2 = rem % blks_per_g
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_CMP_EQ_U32      16, R_IMM(1)
    R4_S_CBRANCH_SCC1    .div_g_done
.div_g:
    R4_S_CMP_LT_U32      47, 44
    R4_S_CBRANCH_SCC1    .div_g_done
    R4_S_SUB_CO_U32      47, 47, 44
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_BRANCH          .div_g
.div_g_done:

    ; Fast exact divmod: kb (s27) = rem2 / OT, tn (s28) = rem2 % OT
    R4_V_CVT_F32_U32_E32 50, 42
    R4_V_RCP_F32_E32     50, R_VSRC(50)
    R4_V_CVT_F32_U32_E32 51, 47
    R4_V_MUL_F32_E32     50, R_VSRC(51), 50
    R4_V_CVT_I32_F32_E32 50, R_VSRC(50)
    R4_V_READFIRSTLANE_B32 27, 50
    R4_S_MUL_I32         48, 27, 42
.div_kb_dec:
    R4_S_CMP_GE_U32      47, 48
    R4_S_CBRANCH_SCC1    .div_kb_ok
    R4_S_SUB_CO_U32      27, 27, R_IMM(1)
    R4_S_SUB_CO_U32      48, 48, 42
    R4_S_BRANCH          .div_kb_dec
.div_kb_ok:
    R4_S_SUB_CO_U32      28, 47, 48
.div_kb_inc:
    R4_S_CMP_GE_U32      28, 42
    R4_S_CBRANCH_SCC0    .div_kb_done
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_SUB_CO_U32      28, 28, 42
    R4_S_BRANCH          .div_kb_inc
.div_kb_done:

    ; Dereference trellis_ptrs[u] & n_arr[u] if flags bit 3 is set
    R4_S_BITCMP1_B32     19, R_IMM(3)
    R4_S_CBRANCH_SCC0    .have_trellis_ptr
    R4_S_LSHL_B32        47, 25, R_IMM(3)           ; u * 8
    R4_S_ADD_CO_U32      48, 6,  47
    R4_S_ADD_CO_CI_U32   49, 7,  R_IMM(0)
    R4_S_LOAD_B64        6,  48, 0                  ; s[6:7] = trellis_ptrs[u]
    R4_S_OR_B32          47, 12, 13
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wait_tptr
    R4_S_LSHL_B32        47, 25, R_IMM(2)           ; u * 4
    R4_S_ADD_CO_U32      48, 12, 47
    R4_S_ADD_CO_CI_U32   49, 13, R_IMM(0)
    R4_S_LOAD_B32        20, 48, 0                  ; s20 = n_arr[u]
.wait_tptr:
    R4_S_WAIT_KMCNT      0
.have_trellis_ptr:
    R4_S_OR_B32          47, 6, 7
    R4_S_CMP_EQ_U32      47, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    ; Output w_i8 ptr: w_i8 + blk_id * 2048 -> s[4:5]
    R4_S_MOV_B32_LIT     47, 2048
    R4_S_MUL_I32         48, 30, 47
    R4_S_MUL_HI_U32      49, 30, 47
    R4_S_ADD_CO_U32      4,  4,  48
    R4_S_ADD_CO_CI_U32   5,  5,  49

    ; Output w_scale ptr: w_scale + blk_id * 64 -> s[8:9]
    R4_S_MOV_B32_LIT     47, 64
    R4_S_MUL_I32         48, 30, 47
    R4_S_MUL_HI_U32      49, 30, 47
    R4_S_ADD_CO_U32      8,  8,  48
    R4_S_ADD_CO_CI_U32   9,  9,  49

    ; Common lane constants: v41=v_perm_w, v42=(lane^16)*4, v43=(lane&15)*16+(lane>>4)*8
    R4_V_AND_B32_E32     41, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 41, R_IMM(2), 41
    R4_V_LSHRREV_B32_E32 50, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 51, R_IMM(1), 50
    R4_V_ADD_NC_U32_E32  41, R_VSRC(41), 51
    R4_V_LSHRREV_B32_E32 51, R_IMM(3), 1
    R4_V_AND_B32_E32     51, R_IMM(1), 51
    R4_V_ADD_NC_U32_E32  41, R_VSRC(41), 51
    R4_V_LSHLREV_B32_E32 41, R_IMM(2), 41

    R4_V_XOR_B32_E32     42, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 42, R_IMM(2), 42

    R4_V_AND_B32_E32     43, R_IMM(15), 1
    R4_V_LSHLREV_B32_E32 43, R_IMM(4), 43
    R4_V_LSHLREV_B32_E32 51, R_IMM(3), 50
    R4_V_ADD_NC_U32_E32  43, R_VSRC(43), 51

    R4_V_MOV_B32_LIT     44, STQ_SCALE_PK_F16
    R4_V_MOV_B32_LIT     45, 0x7FFF7FFF
    R4_S_MOV_B32_LIT     62, 0xAAAAAAAA
    R4_S_MOV_B32_LIT     63, 0xCCCCCCCC

    ; Determine tile_bytes (s50 = n * 2) for trellis offset calculation
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tb_n64
    R4_S_CMP_EQ_U32      18, R_IMM(1)
    R4_S_CBRANCH_SCC1    .tb_n96
    R4_S_LSHL_B32        50, 20, R_IMM(1)           ; PAIR1: n * 2
    R4_S_BRANCH          .tb_ready
.tb_n64:
    R4_S_MOV_B32_LIT     50, 128
    R4_S_BRANCH          .tb_ready
.tb_n96:
    R4_S_MOV_B32_LIT     50, 192
.tb_ready:

    ; Compute trellis tile_idx & k_stride_bytes (s22)
    ; IT (s51) = K/16, OT (s42) = N/16, kt_start (s52) = kb * 8
    R4_S_LSHR_B32        51, 15, R_IMM(4)           ; IT
    R4_S_LSHL_B32        52, 27, R_IMM(3)           ; kt_start = kb * 8
    R4_S_MUL_I32         53, 51, 42                 ; IT * OT
    R4_S_MUL_I32         53, 26, 53                 ; g * IT * OT

    R4_S_BITCMP1_B32     19, R_IMM(0)               ; flags bit 0 = tile_order
    R4_S_CBRANCH_SCC1    .pm_stride

    ; pack: tile_idx = g*IT*OT + kt_start*OT + tn, k_stride = OT * tile_bytes
    R4_S_MUL_I32         22, 42, 50
    R4_S_MUL_I32         54, 52, 42
    R4_S_ADD_CO_U32      54, 54, 28
    R4_S_ADD_CO_U32      53, 53, 54
    R4_S_BRANCH          .add_t_off

.pm_stride:
    ; pair_major: tile_idx = g*IT*OT + ((tn>>1)*IT + kt_start)*2 + (tn&1), k_stride = 2*tile_bytes
    R4_S_LSHL_B32        22, 50, R_IMM(1)
    R4_S_LSHR_B32        54, 28, R_IMM(1)
    R4_S_MUL_I32         54, 54, 51
    R4_S_ADD_CO_U32      54, 54, 52
    R4_S_LSHL_B32        54, 54, R_IMM(1)
    R4_S_AND_B32         55, 28, R_IMM(1)
    R4_S_OR_B32          54, 54, 55
    R4_S_ADD_CO_U32      53, 53, 54

.add_t_off:
    R4_S_MUL_I32         54, 53, 50
    R4_S_MUL_HI_U32      55, 53, 50
    R4_S_ADD_CO_U32      6,  6,  54
    R4_S_ADD_CO_CI_U32   7,  7,  55

    ; Dispatch on fmt: 0=SPEC1_n64, 1=SPEC1_n96, 2=PAIR1
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_spec1_n64
    R4_S_CMP_EQ_U32      18, R_IMM(1)
    R4_S_CBRANCH_SCC1    .do_spec1_n96
    R4_S_BRANCH          .do_pair1

    ; ========================================================================
    ; Branch 0: SPEC1 n=64 (W=32, 128 B/tile)
    ; ========================================================================
.do_spec1_n64:
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .n64_have_m
    R4_S_MOV_B32_LIT     21, 0x3FED4CEF
.n64_have_m:
    R4_S_MOV_B32_LIT     64, 0xFFFF
    R4_S_AND_B32         64, 21, 64
    R4_S_LSHR_B32        65, 21, R_IMM(16)
    R4_S_MOV_B32         34, 23
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .n64_have_k
    R4_S_MOV_B32_LIT     34, 0x8FF08FF0
.n64_have_k:
    R4_S_MOV_B32         35, 24
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .n64_have_w
    R4_S_MOV_B32_LIT     35, STQ_WIN_W15_MASK
.n64_have_w:

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  4, R_NEG(1), 1
    R4_V_AND_B32_E32     4, R_IMM(31), 4
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4

    R4_GLOBAL_LOAD_B32   46, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   47, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    DQ_SPEC1_N64_KT      0, 46
    DQ_SPEC1_N64_KT      1, 47
    DQ_SPEC1_N64_KT      2, 46
    DQ_SPEC1_N64_KT      3, 47
    DQ_SPEC1_N64_KT      4, 46
    DQ_SPEC1_N64_KT      5, 47
    DQ_SPEC1_N64_KT      6, 46
    DQ_SPEC1_N64_KT      7, 47
    R4_S_BRANCH          .quant_store

    ; ========================================================================
    ; Branch 1: SPEC1 n=96 (W=48, 192 B/tile)
    ; ========================================================================
.do_spec1_n96:
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .n96_have_m
    R4_S_MOV_B32_LIT     21, 0xD0003751
.n96_have_m:
    R4_S_MOV_B32_LIT     64, 0xFFFF
    R4_S_AND_B32         64, 21, 64
    R4_S_LSHR_B32        65, 21, R_IMM(16)
    R4_S_MOV_B32         34, 23
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .n96_have_k
    R4_S_MOV_B32_LIT     34, 0x8FF98FFF
.n96_have_k:
    R4_S_MOV_B32         35, 24
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .n96_have_w
    R4_S_MOV_B32_LIT     35, STQ_WIN_W15_MASK
.n96_have_w:

    R4_V_LSHLREV_B32_E32 2,  R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  3,  R_IMM(32), 1
    R4_V_MIN_U32_E32     3,  R_IMM(47), 3
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 3

    R4_V_ADD_NC_U32_E32  50, R_IMM(1), 1
    R4_V_MUL_LO_U32      50, R_VSRC(50), R_IMM(48)
    R4_V_SUB_NC_U32_E32  7,  R_IMM(0), 50
    R4_V_AND_B32_E32     7,  R_IMM(31), 7
    R4_V_ADD_NC_U32_E32  4,  R_NEG(1), 50
    R4_V_LSHRREV_B32_E32 4,  R_IMM(5), 4
    R4_V_MOV_B32_E32     51, R_IMM(47)
    R4_V_ADD_NC_U32_E32  5,  R_NEG(1), 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(5), 51
    R4_V_ADD_NC_U32_E32  6,  R_NEG(1), 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(6), 51

    R4_V_CMP_LE_U32_E32  R_IMM(32), 4
    R4_S_MOV_B32         56, S_VCC_LO
    R4_V_CMP_LE_U32_E32  R_IMM(32), 5
    R4_S_MOV_B32         57, S_VCC_LO
    R4_V_CMP_LE_U32_E32  R_IMM(32), 6
    R4_S_MOV_B32         58, S_VCC_LO
    R4_V_AND_B32_E32     4,  R_IMM(31), 4
    R4_V_AND_B32_E32     5,  R_IMM(31), 5
    R4_V_AND_B32_E32     6,  R_IMM(31), 6
    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 4
    R4_V_LSHLREV_B32_E32 5,  R_IMM(2), 5
    R4_V_LSHLREV_B32_E32 6,  R_IMM(2), 6

    R4_GLOBAL_LOAD_B32   46, 2, 6, 0
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   48, 2, 6, 0
    R4_GLOBAL_LOAD_B32   49, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    DQ_SPEC1_N96_KT      0, 46, 47
    DQ_SPEC1_N96_KT      1, 48, 49
    DQ_SPEC1_N96_KT      2, 46, 47
    DQ_SPEC1_N96_KT      3, 48, 49
    DQ_SPEC1_N96_KT      4, 46, 47
    DQ_SPEC1_N96_KT      5, 48, 49
    DQ_SPEC1_N96_KT      6, 46, 47
    DQ_SPEC1_N96_KT      7, 48, 49
    R4_S_BRANCH          .quant_store

    ; ========================================================================
    ; Branch 2: PAIR1 n=24..64 (W = n/2, w16 / w18 / w16_18)
    ; ========================================================================
.do_pair1:
    R4_S_SUB_CO_U32      50, 20, R_IMM(24)
    R4_S_LSHL_B32        50, 50, R_IMM(3)           ; ((n-24)/2) * 16
    R4_S_ADD_CO_U32      52, 10, 50
    R4_S_ADD_CO_CI_U32   53, 11, R_IMM(0)
    R4_S_LOAD_B128       32, 52, 0                  ; s32=mult, s33=rshift, s34=mask0, s35=mask1
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     64, 0xFFFF
    R4_S_AND_B32         64, 32, 64
    R4_S_LSHR_B32        65, 32, R_IMM(16)

    ; win_mask (s36) from flags[2:1]
    R4_S_MOV_B32_LIT     36, STQ_WIN_W16_MASK
    R4_S_LSHR_B32        50, 19, R_IMM(1)
    R4_S_AND_B32         50, 50, R_IMM(3)
    R4_S_CMP_EQ_U32      50, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p1_win_done
    R4_S_CMP_EQ_U32      50, R_IMM(1)
    R4_S_CBRANCH_SCC1    .p1_win_18
    R4_S_CMP_GE_U32      20, R_IMM(48)
    R4_S_CBRANCH_SCC0    .p1_win_done
.p1_win_18:
    R4_S_MOV_B32_LIT     36, STQ_WIN_W18_MASK
.p1_win_done:

    R4_S_LSHR_B32        50, 20, R_IMM(1)           ; W = n >> 1
    R4_S_SUB_CO_U32      51, 50, R_IMM(1)           ; W - 1
    R4_S_LSHR_B32        37, 20, R_IMM(3)
    R4_S_SUB_CO_U32      37, 50, 37                 ; sh1
    R4_S_LSHR_B32        38, 20, R_IMM(2)
    R4_S_SUB_CO_U32      38, 50, 38                 ; sh3
    R4_S_MUL_I32         39, 20, R_IMM(3)
    R4_S_LSHR_B32        39, 39, R_IMM(3)
    R4_S_SUB_CO_U32      39, 50, 39                 ; sh5

    R4_V_MIN_U32_E32     2, 51, 1
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 2             ; v2 = min(lane, W-1)*4

    R4_V_MOV_B32_E32     52, 51
    R4_V_ADD_NC_U32_E32  53, R_IMM(1), 1
    R4_V_MUL_LO_U32      53, R_VSRC(53), 50         ; end
    R4_V_SUB_NC_U32_E32  6,  R_IMM(0), 53
    R4_V_AND_B32_E32     6,  R_IMM(31), 6           ; v6 = s
    R4_V_ADD_NC_U32_E32  3,  R_NEG(1), 53
    R4_V_LSHRREV_B32_E32 3,  R_IMM(5), 3            ; last
    R4_V_ADD_NC_U32_E32  4,  R_NEG(1), 3
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(4), 52          ; prev
    R4_V_ADD_NC_U32_E32  5,  R_NEG(1), 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(5), 52          ; prev2
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 3
    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 4
    R4_V_LSHLREV_B32_E32 5,  R_IMM(2), 5

    ; 3-deep prefetch (v46, v47, v48)
    R4_GLOBAL_LOAD_B32   46, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   47, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   48, 2, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    DQ_PAIR1_KT          0, 46
    DQ_PAIR1_KT          1, 47
    DQ_PAIR1_KT          2, 48
    DQ_PAIR1_KT          3, 46
    DQ_PAIR1_KT          4, 47
    DQ_PAIR1_KT          5, 48
    DQ_PAIR1_KT          6, 46
    DQ_PAIR1_KT          7, 47

    ; ========================================================================
    ; Shared Quantize + Store Epilogue: v[8..39] (32 fp16x2 = 64 weights/lane)
    ; ========================================================================
.quant_store:
    ; Packed fp16x2 amax over all 32 registers
    R4_V_AND_B32_E32     40, R_VSRC(45), 8
%assign _r 9
%rep 31
    R4_V_AND_B32_E32     50, R_VSRC(45), _r
    R4_V_PK_MAX_NUM_F16  40, R_VSRC(40), R_VSRC(50)
%assign _r (_r + 1)
%endrep

    ; Collapse fp16x2 -> f32 and reduce across halves (lane ^ 16)
    R4_V_LSHRREV_B32_E32 51, R_IMM(16), 40
    R4_V_CVT_F32_F16_E32 50, R_VSRC(40)
    R4_V_CVT_F32_F16_E32 51, R_VSRC(51)
    R4_V_MAX_NUM_F32_E32 50, R_VSRC(50), 51
    R4_DS_BPERMUTE_B32   51, 42, 50
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 50, R_VSRC(50), 51         ; v50 = per-(row, kb) amax across 128 K

    ; w_scale = amax * (1/127) -> store lanes 0..15
    R4_S_MOV_B32_LIT     50, F32_INV_127
    R4_V_MUL_F32_E32     51, 50, 50                 ; v51 = w_scale (wait: src0=s50, vsrc1=v50!)

    ; inv_s = (amax > 0) ? (127.0f / amax) : 0.0f
    R4_RCP_NR_F32        52, 50, 53
    R4_S_MOV_B32_LIT     50, F32_127
    R4_V_MUL_F32_E32     52, 50, 52
    R4_V_CMP_LT_F32_E32  R_IMM(0), 50               ; 0.0f < amax?
    R4_V_CNDMASK_B32_E32 52, R_IMM(0), 52           ; v52 = inv_s

    ; Store 16 contiguous f32 w_scale[u, g, kb, tn*16 + 0..15] (lanes 0..15)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 1
    R4_S_AND_SAVEEXEC_B32 50, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_wscale_st
    R4_V_LSHLREV_B32_E32 53, R_IMM(2), 1
    R4_GLOBAL_STORE_B32  53, 51, 8, 0
.skip_wscale_st:
    R4_S_MOV_B32         S_EXEC_LO, 50

    ; Quantize 8 K-tiles (4 fp16x2 -> 8 int8 = b64) and store coalesced 256B/kt
    R4_V_MOV_B32_LIT     53, F32_128_0
    R4_S_MOV_B32_LIT     51, 0x80808080

%assign _kt 0
%rep 8
    %assign _b (8 + _kt * 4)
    ; First 4 weights -> v62 (i8x4)
    R4_V_LSHRREV_B32_E32 55, R_IMM(16), (_b + 0)
    R4_V_LSHRREV_B32_E32 57, R_IMM(16), (_b + 1)
    R4_V_CVT_F32_F16_E32 54, R_VSRC(_b + 0)
    R4_V_CVT_F32_F16_E32 55, R_VSRC(55)
    R4_V_CVT_F32_F16_E32 56, R_VSRC(_b + 1)
    R4_V_CVT_F32_F16_E32 57, R_VSRC(57)
    R4_V_FMA_F32         54, R_VSRC(54), R_VSRC(52), R_VSRC(53)
    R4_V_FMA_F32         55, R_VSRC(55), R_VSRC(52), R_VSRC(53)
    R4_V_FMA_F32         56, R_VSRC(56), R_VSRC(52), R_VSRC(53)
    R4_V_FMA_F32         57, R_VSRC(57), R_VSRC(52), R_VSRC(53)
    R4_V_CVT_PK_U8_F32   62, R_VSRC(54), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   62, R_VSRC(55), 1, R_VSRC(62)
    R4_V_CVT_PK_U8_F32   62, R_VSRC(56), 2, R_VSRC(62)
    R4_V_CVT_PK_U8_F32   62, R_VSRC(57), 3, R_VSRC(62)
    R4_V_XOR_B32_E32     62, 51, 62

    ; Next 4 weights -> v63 (i8x4)
    R4_V_LSHRREV_B32_E32 55, R_IMM(16), (_b + 2)
    R4_V_LSHRREV_B32_E32 57, R_IMM(16), (_b + 3)
    R4_V_CVT_F32_F16_E32 54, R_VSRC(_b + 2)
    R4_V_CVT_F32_F16_E32 55, R_VSRC(55)
    R4_V_CVT_F32_F16_E32 56, R_VSRC(_b + 3)
    R4_V_CVT_F32_F16_E32 57, R_VSRC(57)
    R4_V_FMA_F32         54, R_VSRC(54), R_VSRC(52), R_VSRC(53)
    R4_V_FMA_F32         55, R_VSRC(55), R_VSRC(52), R_VSRC(53)
    R4_V_FMA_F32         56, R_VSRC(56), R_VSRC(52), R_VSRC(53)
    R4_V_FMA_F32         57, R_VSRC(57), R_VSRC(52), R_VSRC(53)
    R4_V_CVT_PK_U8_F32   63, R_VSRC(54), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   63, R_VSRC(55), 1, R_VSRC(63)
    R4_V_CVT_PK_U8_F32   63, R_VSRC(56), 2, R_VSRC(63)
    R4_V_CVT_PK_U8_F32   63, R_VSRC(57), 3, R_VSRC(63)
    R4_V_XOR_B32_E32     63, 51, 63

    R4_GLOBAL_STORE_B64  43, 62, 4, (_kt * 256)
%assign _kt (_kt + 1)
%endrep

.exit:
    R4_S_ENDPGM
