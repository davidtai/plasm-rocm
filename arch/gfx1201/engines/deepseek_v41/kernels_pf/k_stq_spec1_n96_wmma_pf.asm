; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_stq_spec1_n96_wmma_pf.asm - RDNA4 (gfx1201) FP16 WMMA STQ SPEC1 n=96 w15
; Batched Prefill GEMM (B = 1..64+, pack & pair_major, split_k, grouped G)
;
; Shape-optimized 8-wave WG (block_x=256, 8192 B LDS, 96 VGPRs):
;   - 1 WG computes 128 output cols x up to 64 tokens (4 M-tiles x 16).
;   - Wave w (0..7) decodes SPEC1 n=96 (W=48, branchless 64-bit window) in
;     registers, scales x4096 (0x6C006C00) BEFORE WMMA so matrix units never
;     see subnormals, transposes directly to WMMA fragment via DPP+bpermute.
;   - Cooperative XOR-swizzled X_h[64, 64] (8 KiB LDS) shared across 8 waves.
;   - Fused FWHT128 * HAD_SCALE * svh epilogue reusing the same 8 KiB LDS.
;
; Kernarg (96B):
;   +0x00: u64 y_f32                  (f32 output)
;   +0x08: u64 trellis                (u16[G, IT, OT, 96] pack or pair_major)
;   +0x10: u64 x_h_fp16               (fp16[G, B, K], pre-rotated H128(x*suh))
;   +0x18: u64 svh_fp16               (fp16[G, N])
;   +0x20: u32 N                      (output dim, multiple of 128)
;   +0x24: u32 K                      (input dim, multiple of 128)
;   +0x28: u32 B                      (batch tokens >= 1)
;   +0x2C: u32 y_row_stride_bytes     (0 -> N*4; wo_a -> 8192*4)
;   +0x30: u32 y_group_stride_bytes   (0 -> 0; wo_a -> 1024*4)
;   +0x34: u32 G                      (0 or 1 -> 1; 8 for grouped wo_a)
;   +0x38: u32 split_k                (0 or 1 -> 1; divides K/64)
;   +0x3C: u32 split_out_stride_bytes (bytes between splits when split_k > 1)
;   +0x40: u32 mult                   (0 -> 0xD0003751 SPEC1 n=96 w15)
;   +0x44: u32 mask                   (0 -> 0x8FF98FFF SPEC1 n=96 w15)
;   +0x48: u32 win_mask               (0 -> 0x7FFF w15)
;   +0x4C: u32 tile_order             (0 = pack, 1 = pair_major)
;   +0x50: u32 x_row_stride_bytes     (0 -> K*2)
;   +0x54: u32 x_group_stride_bytes   (0 -> B*x_row_stride_bytes)
;   +0x58: u64 reserved
;
; Launch: block_x = 256, grid_x = (G * split_k * ceil(B/64) * (N/128)) * 256,
;         lds_bytes = 8192, VGPRs = 96
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "stq_tables.inc"
%include "dsv41_pf_isa.inc"

RDNA4_KERNEL_DESC 256, 96, 8192, 96, 0, 0x80
times (256 - 64) db 0

; Decode two SPEC1 codewords (v_cw0, v_cw1) -> x4096 scaled fp16x2 in v_dst
; Uses: s64=mult_lo16, s65=mult_hi16, s34=mask, s35=win_mask, v64=PERM_LO, v65=PERM_HI, v66=4096x2
; Clobbers: v78..v81
%macro SPEC1_DEC_PAIR_SCALED 3      ; v_dst, v_cw0, v_cw1
    R4_V_AND_B32_E32     78, 35, %2
    R4_V_AND_B32_E32     79, 35, %3
    R4_V_MUL_U32_U24_E32 80, 65, 78
    R4_V_MUL_U32_U24_E32 81, 65, 79
    R4_V_MUL_U32_U24_E32 78, 64, 78
    R4_V_MUL_U32_U24_E32 79, 64, 79
    R4_V_LSHL_ADD_U32    78, R_VSRC(80), R_IMM(16), R_VSRC(78)
    R4_V_LSHL_ADD_U32    79, R_VSRC(81), R_IMM(16), R_VSRC(79)
    R4_V_AND_B32_E32     80, 34, 78
    R4_V_AND_B32_E32     81, 34, 79
    R4_V_PERM_B32        78, R_VSRC(81), R_VSRC(80), R_VSRC(64)
    R4_V_PERM_B32        79, R_VSRC(81), R_VSRC(80), R_VSRC(65)
    PF_V_PK_ADD_F16      %1, R_VSRC(78), R_VSRC(79)
    PF_V_PK_MUL_F16      %1, R_VSRC(%1), R_VSRC(66)
%endmacro

; One 16x16 K-tile decode (SPEC1 n=96, branchless 64-bit window) + 1..4 M-tile WMMAs.
; kt_idx = 0..3; v_wA/v_wB = double-buffered trellis regs (52/53 or 82/83).
%macro SPEC1_N96_KTILE 3            ; kt_idx (0..3), v_wA, v_wB
    %assign _xrd (60 + (%1))
%if (%1) < 3
    R4_S_WAIT_LOADCNT    2
%else
    R4_S_WAIT_LOADCNT    0
%endif

    ; Batched 6-way bpermute gather of w_last(v70), w_prev1(v71), w_prev2(v72)
    R4_DS_BPERMUTE_B32   70, 4, %2
    R4_DS_BPERMUTE_B32   73, 4, %3
    R4_DS_BPERMUTE_B32   71, 5, %2
    R4_DS_BPERMUTE_B32   74, 5, %3
    R4_DS_BPERMUTE_B32   72, 6, %2
    R4_DS_BPERMUTE_B32   75, 6, %3
    R4_S_WAIT_DSCNT      0

    R4_S_MOV_B32         S_VCC_LO, 56
    R4_V_CNDMASK_B32_E32 70, R_VSRC(70), 73         ; v70 = w_last
    R4_S_MOV_B32         S_VCC_LO, 57
    R4_V_CNDMASK_B32_E32 71, R_VSRC(71), 74         ; v71 = w_prev1
    R4_S_MOV_B32         S_VCC_LO, 58
    R4_V_CNDMASK_B32_E32 72, R_VSRC(72), 75         ; v72 = w_prev2

    ; Prefetch kt+2 into the just-consumed pair (%2, %3)
%if (%1) < 2
    R4_GLOBAL_LOAD_B32   %2, 2, 6, 0
    R4_GLOBAL_LOAD_B32   %3, 3, 6, 0
    R4_S_ADD_CO_U32      6, 6, 22
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
%endif

    ; 64-bit aligned window: d0(v73), d1(v74)
    R4_V_ALIGNBIT_B32    73, R_VSRC(71), R_VSRC(70), R_VSRC(7)
    R4_V_ALIGNBIT_B32    74, R_VSRC(72), R_VSRC(71), R_VSRC(7)

    ; Extract 8 codewords & decode 4 scaled fp16x2 pairs -> v70, v71, v72, v75
    ; Shifts for n=96: sh0=42(d1>>10), sh1=36(d1>>4), sh2=30, sh3=24, sh4=18, sh5=12, sh6=6, sh7=0
    R4_V_LSHRREV_B32_E32 76, R_IMM(10), 74
    R4_V_LSHRREV_B32_E32 77, R_IMM(4),  74
    SPEC1_DEC_PAIR_SCALED 70, 76, 77                ; p0

    R4_V_ALIGNBIT_B32    76, R_VSRC(74), R_VSRC(73), R_IMM(30)
    R4_V_ALIGNBIT_B32    77, R_VSRC(74), R_VSRC(73), R_IMM(24)
    SPEC1_DEC_PAIR_SCALED 71, 76, 77                ; p1

    R4_V_ALIGNBIT_B32    76, R_VSRC(74), R_VSRC(73), R_IMM(18)
    R4_V_ALIGNBIT_B32    77, R_VSRC(74), R_VSRC(73), R_IMM(12)
    SPEC1_DEC_PAIR_SCALED 72, 76, 77                ; p2

    R4_V_ALIGNBIT_B32    76, R_VSRC(74), R_VSRC(73), R_IMM(6)
    SPEC1_DEC_PAIR_SCALED 75, 76, 73                ; p3

    ; Transpose (p0=v70, p1=v71, p2=v72, p3=v75) -> WMMA fragment v[40:43]
    ; Also prefetch M-tile 0 X_frag into v[44:47] before waiting!
    R4_DS_LOAD_B128      44, _xrd, 0
    STQ_W_TRANSPOSE_G12  40, 70, 71, 72, 75, 76, 54, 62, 63

    ; M-tile 0..3 WMMAs with double-buffered X_frag (v44..47 / v48..51)
    R4_S_CMP_LT_U32      R_IMM(1), 43               ; m_tiles > 1?
    R4_S_CBRANCH_SCC0    %%mt0_only

    R4_DS_LOAD_B128      48, _xrd, 2048             ; prefetch M-tile 1
    R4_V_WMMA_F32_16X16X16_F16 8,  R_VSRC(40), R_VSRC(44), R_VSRC(8)
    R4_S_WAIT_DSCNT      0

    R4_S_CMP_LT_U32      R_IMM(2), 43               ; m_tiles > 2?
    R4_S_CBRANCH_SCC0    %%mt1_last

    R4_DS_LOAD_B128      44, _xrd, 4096             ; prefetch M-tile 2
    R4_V_WMMA_F32_16X16X16_F16 16, R_VSRC(40), R_VSRC(48), R_VSRC(16)
    R4_S_WAIT_DSCNT      0

    R4_S_CMP_LT_U32      R_IMM(3), 43               ; m_tiles > 3?
    R4_S_CBRANCH_SCC0    %%mt2_last

    R4_DS_LOAD_B128      48, _xrd, 6144             ; prefetch M-tile 3
    R4_V_WMMA_F32_16X16X16_F16 24, R_VSRC(40), R_VSRC(44), R_VSRC(24)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_F32_16X16X16_F16 32, R_VSRC(40), R_VSRC(48), R_VSRC(32)
    R4_S_BRANCH          %%kt_done

%%mt0_only:
    R4_V_WMMA_F32_16X16X16_F16 8,  R_VSRC(40), R_VSRC(44), R_VSRC(8)
    R4_S_BRANCH          %%kt_done
%%mt1_last:
    R4_V_WMMA_F32_16X16X16_F16 16, R_VSRC(40), R_VSRC(48), R_VSRC(16)
    R4_S_BRANCH          %%kt_done
%%mt2_last:
    R4_V_WMMA_F32_16X16X16_F16 24, R_VSRC(40), R_VSRC(44), R_VSRC(24)
%%kt_done:
%endmacro

    ; ========================================================================
    ; Load kernargs & decode grid indices (g, split_id, bm, nb)
    ; ========================================================================
    R4_S_MOV_B32         2,  S_TTMP9                ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=y, s[6:7]=trellis, s[8:9]=x_h, s[10:11]=svh
    R4_S_LOAD_B256       12, 0, 32                  ; s12=N, s13=K, s14=B, s15=y_rs, s16=y_gs, s17=G, s18=split_k, s19=sp_stride
    R4_S_LOAD_B128       48, 0, 64                  ; s48=mult, s49=mask, s50=win_mask, s51=tile_order
    R4_S_LOAD_B64        44, 0, 80                  ; s44=x_rs, s45=x_gs
    R4_S_WAIT_KMCNT      0

    ; Defaults for optional kernarg fields
    R4_S_MOV_B32         20, 12                     ; s20 = N
    R4_S_MOV_B32         21, 13                     ; s21 = K
    R4_S_MOV_B32         23, 14                     ; s23 = B
    R4_S_MOV_B32         25, 15                     ; s25 = y_row_stride
    R4_S_MOV_B32         26, 16                     ; s26 = y_group_stride
    R4_S_MOV_B32         27, 17                     ; s27 = G
    R4_S_MOV_B32         37, 18                     ; s37 = split_k
    R4_S_MOV_B32         38, 19                     ; s38 = split_out_stride
    R4_S_MOV_B32         33, 48                     ; s33 = mult
    R4_S_MOV_B32         34, 49                     ; s34 = mask
    R4_S_MOV_B32         35, 50                     ; s35 = win_mask
    R4_S_MOV_B32         36, 51                     ; s36 = tile_order

    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_yrs
    R4_S_LSHL_B32        25, 20, R_IMM(2)
.have_yrs:
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_G
    R4_S_MOV_B32         27, R_IMM(1)
.have_G:
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_sk
    R4_S_MOV_B32         37, R_IMM(1)
.have_sk:
    R4_S_CMP_EQ_U32      33, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_mult
    R4_S_MOV_B32_LIT     33, 0xD0003751             ; SPEC1 n=96 w15 mult
.have_mult:
    R4_S_MOV_B32_LIT     64, 0xFFFF
    R4_S_AND_B32         64, 33, 64                 ; s64 = mult_lo16
    R4_S_LSHR_B32        65, 33, R_IMM(16)          ; s65 = mult_hi16
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_mask
    R4_S_MOV_B32_LIT     34, 0x8FF98FFF             ; SPEC1 n=96 w15 mask
.have_mask:
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_wmask
    R4_S_MOV_B32_LIT     35, STQ_WIN_W15_MASK
.have_wmask:
    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_xrs
    R4_S_LSHL_B32        44, 21, R_IMM(1)           ; K * 2
.have_xrs:
    R4_S_CMP_EQ_U32      45, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_xgs
    R4_S_MUL_I32         45, 23, 44                 ; B * x_rs
.have_xgs:

    ; Decode tgid -> nb (s15), bm (s40), split_id (s39), g (s41)
    R4_S_LSHR_B32        46, 20, R_IMM(7)           ; nb_per_tile = N >> 7
    R4_S_MOV_B32         47, R_IMM(0)               ; rem = tgid / nb_per_tile
    R4_S_MOV_B32         15, 2                      ; nb
.div_nb:
    R4_S_CMP_LT_U32      15, 46
    R4_S_CBRANCH_SCC1    .div_nb_done
    R4_S_SUB_CO_U32      15, 15, 46
    R4_S_ADD_CO_U32      47, 47, R_IMM(1)
    R4_S_BRANCH          .div_nb
.div_nb_done:

    R4_S_ADD_CO_U32      46, 23, R_IMM(63)
    R4_S_LSHR_B32        46, 46, R_IMM(6)           ; n_btiles = (B + 63) >> 6
    R4_S_MOV_B32         48, R_IMM(0)               ; rem2 = rem / n_btiles
    R4_S_MOV_B32         40, 47                     ; bm
.div_bm:
    R4_S_CMP_LT_U32      40, 46
    R4_S_CBRANCH_SCC1    .div_bm_done
    R4_S_SUB_CO_U32      40, 40, 46
    R4_S_ADD_CO_U32      48, 48, R_IMM(1)
    R4_S_BRANCH          .div_bm
.div_bm_done:

    R4_S_MOV_B32         41, R_IMM(0)               ; g = rem2 / split_k
    R4_S_MOV_B32         39, 48                     ; split_id
.div_sk:
    R4_S_CMP_LT_U32      39, 37
    R4_S_CBRANCH_SCC1    .div_sk_done
    R4_S_SUB_CO_U32      39, 39, 37
    R4_S_ADD_CO_U32      41, 41, R_IMM(1)
    R4_S_BRANCH          .div_sk
.div_sk_done:

    ; b0 (s42) = bm * 64; wg_n_tok (s30) = min(64, B - b0); m_tiles (s43) = (wg_n_tok + 15) >> 4
    R4_S_LSHL_B32        42, 40, R_IMM(6)
    R4_S_SUB_CO_U32      30, 23, 42
    R4_S_CMP_LT_U32      30, R_IMM(64)
    R4_S_CBRANCH_SCC1    .tok_clamped
    R4_S_MOV_B32         30, R_IMM(64)
.tok_clamped:
    R4_S_ADD_CO_U32      43, 30, R_IMM(15)
    R4_S_LSHR_B32        43, 43, R_IMM(4)           ; m_tiles (1..4)

    ; K-chunk range: kc_total = K / 64, kc_per_split = kc_total / split_k
    R4_S_LSHR_B32        46, 21, R_IMM(6)           ; K / 64
    R4_S_MOV_B32         17, R_IMM(0)               ; s17 = kc_per_split
.div_kc:
    R4_S_CMP_LT_U32      46, 37
    R4_S_CBRANCH_SCC1    .div_kc_done
    R4_S_SUB_CO_U32      46, 46, 37
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_BRANCH          .div_kc
.div_kc_done:
    R4_S_MUL_I32         49, 39, 17                 ; s49 = kc_start

    ; Lane & wave geometry
    R4_V_AND_B32_E32     1,  R_IMM(31), 0           ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 70, R_IMM(5),  0           ; wave
    R4_V_READFIRSTLANE_B32 16, 70                   ; s16 = wave (0..7)

    ; Advance trellis by group g * (IT * OT * 192), plus (kt_start, tn = nb*8 + wave)
    R4_S_LSHR_B32        50, 21, R_IMM(4)           ; IT = K / 16
    R4_S_LSHR_B32        51, 20, R_IMM(4)           ; OT = N / 16
    R4_S_MUL_I32         52, 50, 51                 ; IT * OT (tiles per group)
    R4_S_MUL_I32         52, 41, 52                 ; g * IT * OT

    R4_S_LSHL_B32        53, 15, R_IMM(3)
    R4_S_ADD_CO_U32      53, 53, 16                 ; tn = nb * 8 + wave
    R4_S_LSHL_B32        54, 49, R_IMM(2)           ; kt_start = kc_start * 4
    R4_S_MOV_B32_LIT     55, 192                    ; tile_bytes = 96 * 2

    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pm_stride

    ; pack: tile_idx = g*IT*OT + kt_start*OT + tn, k_stride = OT * 192
    R4_S_MUL_I32         22, 51, 55                 ; s22 = k_stride_bytes
    R4_S_MUL_I32         46, 54, 51
    R4_S_ADD_CO_U32      46, 46, 53
    R4_S_ADD_CO_U32      52, 52, 46
    R4_S_BRANCH          .add_t_off

.pm_stride:
    ; pair_major: tile_idx = g*IT*OT + ((tn>>1)*IT + kt_start)*2 + (tn&1), k_stride = 384
    R4_S_LSHL_B32        22, 55, R_IMM(1)           ; 384
    R4_S_LSHR_B32        46, 53, R_IMM(1)           ; tn >> 1
    R4_S_MUL_I32         46, 46, 50                 ; * IT
    R4_S_ADD_CO_U32      46, 46, 54                 ; + kt_start
    R4_S_LSHL_B32        46, 46, R_IMM(1)           ; * 2
    R4_S_AND_B32         47, 53, R_IMM(1)
    R4_S_OR_B32          46, 46, 47
    R4_S_ADD_CO_U32      52, 52, 46

.add_t_off:
    R4_S_MUL_I32         46, 52, 55
    R4_S_MUL_HI_U32      47, 52, 55
    R4_S_ADD_CO_U32      6,  6,  46
    R4_S_ADD_CO_CI_U32   7,  7,  47

    ; Advance x_h_fp16 by g*x_gs + b0*x_rs + kc_start*128
    R4_S_MUL_I32         46, 41, 45
    R4_S_MUL_HI_U32      47, 41, 45
    R4_S_ADD_CO_U32      8,  8,  46
    R4_S_ADD_CO_CI_U32   9,  9,  47
    R4_S_MUL_I32         46, 42, 44
    R4_S_MUL_HI_U32      47, 42, 44
    R4_S_ADD_CO_U32      8,  8,  46
    R4_S_ADD_CO_CI_U32   9,  9,  47
    R4_S_LSHL_B32        46, 49, R_IMM(7)           ; kc_start * 128
    R4_S_ADD_CO_U32      8,  8,  46
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; Advance svh_fp16 by g*N*2 + nb*256
    R4_S_LSHL_B32        46, 20, R_IMM(1)           ; N * 2
    R4_S_MUL_I32         47, 41, 46
    R4_S_MUL_HI_U32      48, 41, 46
    R4_S_ADD_CO_U32      10, 10, 47
    R4_S_ADD_CO_CI_U32   11, 11, 48
    R4_S_LSHL_B32        46, 15, R_IMM(8)           ; nb * 256
    R4_S_ADD_CO_U32      10, 10, 46
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; ========================================================================
    ; Precompute static bit-window (n=96, W=48), transpose, and LDS addresses
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 2,  R_IMM(2), 1            ; v2 = lane * 4 (wA load off)
    R4_V_ADD_NC_U32_E32  3,  R_IMM(32), 1
    R4_V_MIN_U32_E32     3,  R_IMM(47), 3
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 3            ; v3 = min(lane+32, 47) * 4 (wB)

    ; end = (lane + 1) * 48; s = (-end) & 31; last, prev1, prev2 mod 48
    R4_V_ADD_NC_U32_E32  70, R_IMM(1), 1
    R4_V_MUL_LO_U32      70, R_VSRC(70), R_IMM(48)  ; end
    R4_V_SUB_NC_U32_E32  7,  R_IMM(0), 70
    R4_V_AND_B32_E32     7,  R_IMM(31), 7           ; v7 = s (16 or 0)
    R4_V_ADD_NC_U32_E32  4,  R_NEG(1), 70
    R4_V_LSHRREV_B32_E32 4,  R_IMM(5), 4            ; last
    R4_V_MOV_B32_E32     71, R_IMM(47)
    R4_V_ADD_NC_U32_E32  5,  R_NEG(1), 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(5), 71          ; prev1
    R4_V_ADD_NC_U32_E32  6,  R_NEG(1), 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(6), 71          ; prev2

    ; Capture static >=32 selector masks in s56, s57, s58, then mask &*4 for bpermute!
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

    ; v54 = v_perm_w = (4*(lane&7) + 2*(lane>>4) + ((lane>>3)&1)) * 4
    R4_V_AND_B32_E32     54, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 54, R_IMM(2), 54
    R4_V_LSHRREV_B32_E32 70, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 70, R_IMM(1), 70
    R4_V_ADD_NC_U32_E32  54, R_VSRC(54), 70
    R4_V_LSHRREV_B32_E32 70, R_IMM(3), 1
    R4_V_AND_B32_E32     70, R_IMM(1), 70
    R4_V_ADD_NC_U32_E32  54, R_VSRC(54), 70
    R4_V_LSHLREV_B32_E32 54, R_IMM(2), 54

    ; Cooperative X_h load/store geometry (256 threads = 32 rows x 8 chunks of 16B)
    R4_V_LSHRREV_B32_E32 58, R_IMM(3), 0            ; v58 = row_a (0..31)
    R4_V_ADD_NC_U32_E32  59, R_IMM(32), 58          ; v59 = row_b (32..63)
    R4_V_AND_B32_E32     70, R_IMM(7), 0            ; chunk8 (0..7)
    R4_V_MUL_LO_U32      56, R_VSRC(58), 44         ; row_a * x_rs
    R4_V_LSHLREV_B32_E32 71, R_IMM(4), 70           ; chunk8 * 16
    R4_V_ADD_NC_U32_E32  56, R_VSRC(56), 71         ; v56 = x_off_a
    R4_S_LSHL_B32        46, 44, R_IMM(5)           ; 32 * x_rs
    R4_V_ADD_NC_U32_E32  57, 46, 56                 ; v57 = x_off_b

    ; v55 = v_lds_xst = row_a * 128 + ((chunk8 ^ (row_a & 7)) * 16)
    R4_V_AND_B32_E32     71, R_IMM(7), 58
    R4_V_XOR_B32_E32     71, R_VSRC(70), 71
    R4_V_LSHLREV_B32_E32 71, R_IMM(4), 71
    R4_V_LSHLREV_B32_E32 55, R_IMM(7), 58
    R4_V_ADD_NC_U32_E32  55, R_VSRC(55), 71

    ; Precompute 4 XOR-swizzled LDS read addresses v60..v63 for kt = 0..3:
    ;   v_xrd[kt] = (lane&15)*128 + (((kt*2 + (lane>>4)) ^ (lane&7)) * 16)
    R4_V_AND_B32_E32     70, R_IMM(15), 1           ; tok16
    R4_V_LSHLREV_B32_E32 70, R_IMM(7), 70           ; tok16 * 128
    R4_V_AND_B32_E32     71, R_IMM(7), 1            ; tok16 & 7
    R4_V_LSHRREV_B32_E32 72, R_IMM(4), 1            ; half (0 or 1)
%assign _k 0
%rep 4
    R4_V_ADD_NC_U32_E32  (60 + _k), R_IMM(_k * 2), 72
    R4_V_XOR_B32_E32     (60 + _k), R_VSRC(60 + _k), 71
    R4_V_LSHLREV_B32_E32 (60 + _k), R_IMM(4), (60 + _k)
    R4_V_ADD_NC_U32_E32  (60 + _k), R_VSRC(70), (60 + _k)
%assign _k (_k + 1)
%endrep

    ; Epilogue LDS store address: v68 = (lane&15)*512 + wave*64 + (lane>>4)*32
    R4_V_AND_B32_E32     68, R_IMM(15), 1
    R4_V_LSHLREV_B32_E32 68, R_IMM(9), 68
    R4_S_LSHL_B32        46, 16, R_IMM(6)           ; wave * 64
    R4_V_ADD_NC_U32_E32  68, 46, 68
    R4_V_LSHLREV_B32_E32 70, R_IMM(5), 72           ; half * 32
    R4_V_ADD_NC_U32_E32  68, R_VSRC(68), 70

    ; FWHT x16 permute addr
    R4_V_XOR_B32_E32     67, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 67, R_IMM(2), 67

    ; Static constants
    R4_V_MOV_B32_LIT     64, STQ_PERM_LO
    R4_V_MOV_B32_LIT     65, STQ_PERM_HI
    R4_V_MOV_B32_LIT     66, STQ_SCALE_PK_F16
    R4_S_MOV_B32_LIT     62, 0xAAAAAAAA
    R4_S_MOV_B32_LIT     63, 0xCCCCCCCC
    R4_S_MOV_B32_LIT     29, 128                    ; X_h kc step (64 fp16 = 128 B)

    ; Precompute active-row masks for cooperative X_h loads (s59=row_a<wg_n_tok, s60=row_b<wg_n_tok)
    R4_V_CMP_GT_U32_E32  30, 58
    R4_S_MOV_B32         59, S_VCC_LO
    R4_V_CMP_GT_U32_E32  30, 59
    R4_S_MOV_B32         60, S_VCC_LO

    ; Zero 32 FP32 accumulators v8..v39
%assign _r 8
%rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         24, R_IMM(0)               ; s24 = kc = 0 .. kc_per_split - 1

    ; ========================================================================
    ; Main K-chunk Loop (64 input channels = 4 K-tiles per iteration)
    ; ========================================================================
.kc_loop:
    ; Cooperative load X_h[0..31, kc*64..+63] -> v[92:95]
    R4_S_CMP_EQ_U32      30, R_IMM(64)
    R4_S_CBRANCH_SCC0    .x_load_partial

    ; Fast full-64-token path (zero EXEC divergence!)
    R4_GLOBAL_LOAD_B128  92, 56, 8, 0
    R4_GLOBAL_LOAD_B128  88, 57, 8, 0
    ; Prefetch kt=0 (v52/53) and kt=1 (v82/83) right behind X_h loads!
    R4_GLOBAL_LOAD_B32   52, 2,  6, 0
    R4_GLOBAL_LOAD_B32   53, 3,  6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_GLOBAL_LOAD_B32   82, 2,  6, 0
    R4_GLOBAL_LOAD_B32   83, 3,  6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_WAIT_LOADCNT    4
    R4_DS_STORE_B128     55, 92, 0
    R4_DS_STORE_B128     55, 88, 4096
    R4_S_BRANCH          .x_store_sync

.x_load_partial:
    R4_V_MOV_B32_E32     92, R_IMM(0)
    R4_V_MOV_B32_E32     93, R_IMM(0)
    R4_V_MOV_B32_E32     94, R_IMM(0)
    R4_V_MOV_B32_E32     95, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 46, 59
    R4_GLOBAL_LOAD_B128  92, 56, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 46

    R4_S_CMP_LT_U32      R_IMM(32), 30
    R4_S_CBRANCH_SCC0    .x_part_no_b
    R4_V_MOV_B32_E32     88, R_IMM(0)
    R4_V_MOV_B32_E32     89, R_IMM(0)
    R4_V_MOV_B32_E32     90, R_IMM(0)
    R4_V_MOV_B32_E32     91, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 46, 60
    R4_GLOBAL_LOAD_B128  88, 57, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 46
.x_part_no_b:
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     55, 92, 0
    R4_S_CMP_LT_U32      R_IMM(32), 30
    R4_S_CBRANCH_SCC0    .x_part_pf
    R4_DS_STORE_B128     55, 88, 4096
.x_part_pf:
    R4_GLOBAL_LOAD_B32   52, 2,  6, 0
    R4_GLOBAL_LOAD_B32   53, 3,  6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_GLOBAL_LOAD_B32   82, 2,  6, 0
    R4_GLOBAL_LOAD_B32   83, 3,  6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

.x_store_sync:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_ADD_CO_U32      8,  8,  29
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; 4 unrolled K-tiles (kt = 0..3)
    SPEC1_N96_KTILE      0, 52, 53
    SPEC1_N96_KTILE      1, 82, 83
    SPEC1_N96_KTILE      2, 52, 53
    SPEC1_N96_KTILE      3, 82, 83

    R4_S_BARRIER
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_LT_U32      24, 17
    R4_S_CBRANCH_SCC1    .kc_loop

    ; ========================================================================
    ; Epilogue: Preload svh_f32[nb*128 + 4*lane + 0..3] * HAD_SCALE -> v[84:87]
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 70, R_IMM(3), 1            ; lane * 8
    R4_GLOBAL_LOAD_B64   84, 70, 10, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 86, R_IMM(16), 84
    R4_V_LSHRREV_B32_E32 87, R_IMM(16), 85
    R4_V_CVT_F32_F16_E32 84, R_VSRC(84)             ; svh0
    R4_V_CVT_F32_F16_E32 86, R_VSRC(86)             ; svh1
    R4_V_CVT_F32_F16_E32 85, R_VSRC(85)             ; svh2
    R4_V_CVT_F32_F16_E32 87, R_VSRC(87)             ; svh3

    R4_S_MOV_B32_LIT     46, STQ_HAD_SCALE_F32
    R4_V_MUL_F32_E32     84, 46, 84                 ; v84 = svh0 * HAD_SCALE
    R4_V_MUL_F32_E32     70, 46, 86                 ; tmp = svh1 * HAD_SCALE
    R4_V_MUL_F32_E32     86, 46, 85                 ; v86 = svh2 * HAD_SCALE
    R4_V_MOV_B32_E32     85, R_VSRC(70)             ; v85 = svh1 * HAD_SCALE
    R4_V_MUL_F32_E32     87, 46, 87                 ; v87 = svh3 * HAD_SCALE

    ; Base output pointer y_base = y + split_id*split_stride + g*y_gs + b0*y_rs + nb*512
    R4_S_MUL_I32         46, 39, 38
    R4_S_MUL_HI_U32      47, 39, 38
    R4_S_ADD_CO_U32      4,  4,  46
    R4_S_ADD_CO_CI_U32   5,  5,  47
    R4_S_MUL_I32         46, 41, 26
    R4_S_MUL_HI_U32      47, 41, 26
    R4_S_ADD_CO_U32      4,  4,  46
    R4_S_ADD_CO_CI_U32   5,  5,  47
    R4_S_MUL_I32         46, 42, 25
    R4_S_MUL_HI_U32      47, 42, 25
    R4_S_ADD_CO_U32      4,  4,  46
    R4_S_ADD_CO_CI_U32   5,  5,  47
    R4_S_LSHL_B32        46, 15, R_IMM(9)           ; nb * 512
    R4_S_ADD_CO_U32      4,  4,  46
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    ; v69 = lane * 16 (global store off), v79 = wave*512 + lane*16 (LDS epilogue read)
    R4_V_LSHLREV_B32_E32 69, R_IMM(4), 1
    R4_S_LSHL_B32        46, 16, R_IMM(9)           ; wave * 512
    R4_V_ADD_NC_U32_E32  79, 46, 69

    ; Macro for one M-tile epilogue (mt = 0..3, acc_base = 8 + mt*8)
%macro EPILOGUE_MT 1
    R4_S_CMP_LT_U32      R_IMM(%1), 43
    R4_S_CBRANCH_SCC0    .done

    R4_DS_STORE_B128     68, (8 + (%1) * 8 + 0), 0
    R4_DS_STORE_B128     68, (8 + (%1) * 8 + 4), 16
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Token A: t_local = mt*16 + wave
    R4_S_ADD_CO_U32      48, 16, R_IMM((%1) * 16)
    R4_S_CMP_LT_U32      48, 30
    R4_S_CBRANCH_SCC0    %%skip_ta

    R4_DS_LOAD_B128      70, 79, 0
    R4_S_WAIT_DSCNT      0
    PF_FWHT128           70, 88, 1, 67
    R4_V_MUL_F32_E32     70, R_VSRC(70), 84
    R4_V_MUL_F32_E32     71, R_VSRC(71), 85
    R4_V_MUL_F32_E32     72, R_VSRC(72), 86
    R4_V_MUL_F32_E32     73, R_VSRC(73), 87

    R4_S_MUL_I32         46, 48, 25
    R4_S_MUL_HI_U32      47, 48, 25
    R4_S_ADD_CO_U32      50, 4,  46
    R4_S_ADD_CO_CI_U32   51, 5,  47
    R4_GLOBAL_STORE_B128 69, 70, 50, 0
%%skip_ta:

    ; Token B: t_local = mt*16 + wave + 8
    R4_S_ADD_CO_U32      48, 16, R_IMM((%1) * 16 + 8)
    R4_S_CMP_LT_U32      48, 30
    R4_S_CBRANCH_SCC0    %%skip_tb

    R4_DS_LOAD_B128      70, 79, 4096
    R4_S_WAIT_DSCNT      0
    PF_FWHT128           70, 88, 1, 67
    R4_V_MUL_F32_E32     70, R_VSRC(70), 84
    R4_V_MUL_F32_E32     71, R_VSRC(71), 85
    R4_V_MUL_F32_E32     72, R_VSRC(72), 86
    R4_V_MUL_F32_E32     73, R_VSRC(73), 87

    R4_S_MUL_I32         46, 48, 25
    R4_S_MUL_HI_U32      47, 48, 25
    R4_S_ADD_CO_U32      50, 4,  46
    R4_S_ADD_CO_CI_U32   51, 5,  47
    R4_GLOBAL_STORE_B128 69, 70, 50, 0
%%skip_tb:
%if (%1) < 3
    R4_S_BARRIER
%endif
%endmacro

    EPILOGUE_MT          0
    EPILOGUE_MT          1
    EPILOGUE_MT          2
    EPILOGUE_MT          3

.done:
    R4_S_ENDPGM
