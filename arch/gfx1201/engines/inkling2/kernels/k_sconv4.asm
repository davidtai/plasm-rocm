; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/kernels/k_sconv4.asm
; Depthwise causal 4-tap short convolution with optional dynamic per-KV-head
; taps, residual add, and persistent 3-step history state.
;
; Kernarg (80B):
;   +0x00 u64 out_f32     (F32[B, C], stride C*4)
;   +0x08 u64 in_f32      (stride in_stride bytes)
;   +0x10 u64 W_conv      (F32[C, 4])
;   +0x18 u64 dyn_f32     (F32[B, 32] or 0)
;   +0x20 u64 res_f32     (F32[B, C] or 0)
;   +0x28 u64 state_base  (slot 0 + ch_off * 12)
;   +0x30 u64 slot_ids    (U32[B])
;   +0x38 u32 B
;   +0x3C u32 C           (1024 or 2304)
;   +0x40 u32 in_stride   (bytes per row of in_f32)
;   +0x44 u32 flags       (bit0=dyn, bit1=write_state, bit2=cb_per_row, bit3=save_hist8,
;                          bit4=cb_spec_grp with K=(flags>>8)&15 consecutive tokens/group)
;   +0x48 u64 hist_out    (F32[C, 8] scratch when flags&8 != 0, else 0;
;                          +grp*0x9C0000 per group when flags&16 != 0)
;
; Launch (block_x = 256, lds_bytes = 0):
;   flags & 16 != 0:               grid_x = M * C (M groups of K tokens)
;   flags & 4 != 0:                grid_x = B * C
;   flags & 4 == 0, (flags&8 || B<=16): grid_x = C
;   flags & 4 == 0, !(flags&8) && B>16: grid_x = ((B + 31) >> 5) * C
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%define IK_CONV_SEQ_BYTES   (48 * 0x14000)
%define F32_INV_SQRT_5      0x3EE4F92E
%define F32_INV_3           0x3EAAAAAB

; Static taps: v_out = x + w0*s0 + w1*s1 + w2*s2 + w3*x (w0..w3 in v8..v11)
%macro SCONV4_STATIC 5              ; v_out, v_s0, v_s1, v_s2, v_x
    R4_V_MOV_B32_E32     %1, R_VSRC(%5)
    R4_V_FMAC_F32_E32    %1, R_VSRC(8), %2
    R4_V_FMAC_F32_E32    %1, R_VSRC(9), %3
    R4_V_FMAC_F32_E32    %1, R_VSRC(10), %4
    R4_V_FMAC_F32_E32    %1, R_VSRC(11), %5
%endmacro

; Dynamic taps: v_out += d0*x + d1*s2 + d2*s1 + d3*s0 (d0..d3 in v_d..v_d+3)
%macro SCONV4_DYN 6                 ; v_out, v_s0, v_s1, v_s2, v_x, v_d
    R4_V_FMAC_F32_E32    %1, R_VSRC(%6 + 0), %5
    R4_V_FMAC_F32_E32    %1, R_VSRC(%6 + 1), %4
    R4_V_FMAC_F32_E32    %1, R_VSRC(%6 + 2), %3
    R4_V_FMAC_F32_E32    %1, R_VSRC(%6 + 3), %2
%endmacro

RDNA4_KERNEL_DESC 256, 80, 0, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=in, s[8:9]=W, s[10:11]=dyn
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=res, s[14:15]=state, s[16:17]=slots, s18=B, s19=C
    R4_S_LOAD_B128       20, 0, 64                  ; s20=in_stride, s21=flags, s[22:23]=hist_out
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         32, 22                     ; s[32:33] = hist_out
    R4_S_MOV_B32         33, 23
    R4_S_AND_B32         34, 21, R_IMM(8)           ; s34 = save_hist8
    R4_S_OR_B32          30, 12, 13                 ; s30 != 0 iff res_f32 != 0
    R4_S_AND_B32         31, 21, R_IMM(1)           ; s31 = has_dyn

    ; Decode (t_start=s22, t_end=s23, c_chunk=s24, slot=s25, write_st=s35, init_st=s36)
    R4_S_AND_B32         26, 21, R_IMM(20)          ; cb_per_row (4) or cb_spec_grp (16)
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .div_tgid                  ; CB mode needs divmod(tgid, n_chunks)

    ; Single-sequence mode: check if small (B <= 16 or save_hist8) vs prefill time-sliced
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mode_small
    R4_S_CMP_LT_U32      R_IMM(16), 18              ; B > 16?
    R4_S_CBRANCH_SCC1    .div_tgid                  ; Prefill sliced mode

.mode_small:
    R4_S_LSHR_B32        26, 19, R_IMM(8)           ; n_chunks = C >> 8
    R4_S_CMP_LT_U32      2, 26
    R4_S_CBRANCH_SCC1    .small_ok
    R4_S_ENDPGM
.small_ok:
    R4_S_MOV_B32         22, R_IMM(0)               ; t_start = 0
    R4_S_MOV_B32         23, 18                     ; t_end = B
    R4_S_MOV_B32         24, 2                      ; c_chunk = tgid
    R4_S_AND_B32         35, 21, R_IMM(2)           ; write_st = flags & 2
    R4_S_MOV_B32         36, R_IMM(1)               ; init_st = 1
    R4_S_MOV_B32         37, R_IMM(0)               ; eager_st = 0
    R4_S_LOAD_B32        25, 16, 0                  ; slot = slot_ids[0]
    R4_S_BRANCH          .mode_wait

; Shared divmod(tgid, n_chunks) -> s22 = quotient (row or slice), s24 = c_chunk
.div_tgid:
    R4_S_LSHR_B32        26, 19, R_IMM(8)           ; n_chunks = C >> 8
    R4_S_CMP_EQ_U32      26, R_IMM(4)
    R4_S_CBRANCH_SCC0    .div_chk9
    R4_S_LSHR_B32        22, 2, R_IMM(2)
    R4_S_AND_B32         24, 2, R_IMM(3)
    R4_S_BRANCH          .div_done

.div_chk9:
    R4_S_CMP_EQ_U32      26, R_IMM(9)
    R4_S_CBRANCH_SCC0    .div_generic
    R4_COLL_S_MUL_HI_U32_LIT 22, 2, 0x38E38E39
    R4_S_LSHR_B32        22, 22, R_IMM(1)
    R4_S_MUL_I32         24, 22, R_IMM(9)
    R4_S_SUB_CO_U32      24, 2, 24
    R4_S_BRANCH          .div_done

.div_generic:
    R4_S_MOV_B32         22, R_IMM(0)
    R4_S_MOV_B32         24, 2
.div_lp:
    R4_S_CMP_LT_U32      24, 26
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      24, 24, 26
    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_BRANCH          .div_lp

.div_done:
    R4_S_AND_B32         26, 21, R_IMM(16)
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mode_cb_spec

    R4_S_AND_B32         26, 21, R_IMM(4)
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .mode_pf_slice

    ; CB per-row mode: t_start = s22, t_end = s22 + 1, slot = slot_ids[t]
    R4_S_CMP_LT_U32      22, 18
    R4_S_CBRANCH_SCC1    .cb_t_ok
    R4_S_ENDPGM
.cb_t_ok:
    R4_S_ADD_CO_U32      23, 22, R_IMM(1)
    R4_S_AND_B32         35, 21, R_IMM(2)           ; write_st = flags & 2
    R4_S_MOV_B32         36, R_IMM(1)               ; init_st = 1
    R4_S_MOV_B32         37, R_IMM(0)               ; eager_st = 0
    R4_S_LSHL_B32        27, 22, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 27
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        25, 16, 0
    R4_S_BRANCH          .mode_wait

.mode_cb_spec:
    ; Batched spec mode: s22 = group (0..M-1), K = (flags >> 8) & 15
    R4_S_MOV_B32_LIT     26, 0x9C0000               ; 48 * 6656 * 32 B per group hist8
    R4_S_MUL_I32         26, 22, 26
    R4_S_ADD_CO_U32      32, 32, 26
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_LSHR_B32        27, 21, R_IMM(8)
    R4_S_AND_B32         27, 27, R_IMM(15)          ; K in 1..8
    R4_S_MUL_I32         22, 22, 27                 ; t_start = grp * K
    R4_S_CMP_LT_U32      22, 18
    R4_S_CBRANCH_SCC1    .cbs_t_ok
    R4_S_ENDPGM
.cbs_t_ok:
    R4_S_ADD_CO_U32      23, 22, 27                 ; t_end = min(t_start + K, B)
    R4_S_CMP_LT_U32      18, 23
    R4_S_CBRANCH_SCC0    .cbs_te_ok
    R4_S_MOV_B32         23, 18
.cbs_te_ok:
    R4_S_MOV_B32         35, R_IMM(0)               ; write_st = 0 (committed later)
    R4_S_MOV_B32         36, R_IMM(1)               ; init_st = 1
    R4_S_MOV_B32         37, R_IMM(0)               ; eager_st = 0
    R4_S_LSHL_B32        27, 22, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 27
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        25, 16, 0                  ; slot = slot_ids[t_start]
    R4_S_BRANCH          .mode_wait

.mode_pf_slice:
    ; Single-sequence prefill slice: 32 tokens per WG
    R4_S_LSHL_B32        22, 22, R_IMM(5)           ; t_start = slice * 32
    R4_S_CMP_LT_U32      22, 18
    R4_S_CBRANCH_SCC1    .pf_t_ok
    R4_S_ENDPGM
.pf_t_ok:
    R4_S_ADD_CO_U32      23, 22, R_IMM(32)          ; t_end = min(t_start + 32, B)
    R4_S_CMP_LT_U32      18, 23
    R4_S_CBRANCH_SCC0    .pf_tend_ok
    R4_S_MOV_B32         23, 18
.pf_tend_ok:
    ; Slice 0 owns conv_state read and write (no cross-WG race on conv_state)
    R4_S_MOV_B32         36, R_IMM(0)               ; init_st
    R4_S_MOV_B32         35, R_IMM(0)               ; write_st (at end of slice)
    R4_S_MOV_B32         37, R_IMM(0)               ; eager_st (write in[B-3..B-1] after init read)
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pf_st_ok
    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_AND_B32         27, 21, R_IMM(2)
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pf_st_ok
    R4_S_CMP_LT_U32      23, 18                     ; t_end < B -> multi-slice prefill
    R4_S_CBRANCH_SCC1    .pf_eager
    R4_S_MOV_B32         35, R_IMM(2)
    R4_S_BRANCH          .pf_st_ok
.pf_eager:
    R4_S_MOV_B32         37, R_IMM(1)
.pf_st_ok:
    R4_S_LOAD_B32        25, 16, 0                  ; slot = slot_ids[0]

.mode_wait:
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      22, 23
    R4_S_CBRANCH_SCC1    .has_work
    R4_S_ENDPGM
.has_work:
    ; Channel index c = c_chunk * 256 + tid
    R4_S_LSHL_B32        26, 24, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 26, 0                   ; v1 = c
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = c * 4
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 1             ; c * 8
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 2            ; v3 = c * 12
    R4_V_LSHLREV_B32_E32 4, R_IMM(4), 1             ; v4 = c * 16
    R4_V_LSHRREV_B32_E32 5, R_IMM(7), 1             ; h = c >> 7
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 5             ; v5 = h * 16 (dyn tap offset)

    ; state_ptr = state_base + slot * IK_CONV_SEQ_BYTES
    R4_S_MOV_B32_LIT     26, IK_CONV_SEQ_BYTES
    R4_S_MUL_I32         26, 25, 26
    R4_S_ADD_CO_U32      14, 14, 26
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Load W_conv[c, 0..3] -> v8..v11
    R4_GLOBAL_LOAD_B128  8, 4, 8, 0

    ; Load initial [s0, s1, s2] -> v12..v14 from conv_state or in_f32[t_start - 3..t_start - 1]
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC1    .init_from_in
    R4_GLOBAL_LOAD_B32   12, 3, 14, 0
    R4_GLOBAL_LOAD_B32   13, 3, 14, 4
    R4_GLOBAL_LOAD_B32   14, 3, 14, 8
    R4_S_BRANCH          .init_wait

.init_from_in:
    R4_S_SUB_CO_U32      27, 22, R_IMM(3)           ; t_start - 3
    R4_S_MUL_I32         27, 27, 20                 ; (t_start - 3) * in_stride
    R4_S_ADD_CO_U32      38, 6, 27
    R4_S_ADD_CO_CI_U32   39, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   12, 2, 38, 0               ; in[t_start - 3, c]
    R4_S_ADD_CO_U32      38, 38, 20
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
    R4_GLOBAL_LOAD_B32   13, 2, 38, 0               ; in[t_start - 2, c]
    R4_S_ADD_CO_U32      38, 38, 20
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
    R4_GLOBAL_LOAD_B32   14, 2, 38, 0               ; in[t_start - 1, c]

.init_wait:
    R4_S_WAIT_LOADCNT    0

    ; Multi-slice prefill: slice 0 writes final state in[B-3..B-1] after reading initial state
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC1    .eager_done
    R4_S_SUB_CO_U32      27, 18, R_IMM(3)           ; B - 3
    R4_S_MUL_I32         27, 27, 20                 ; (B - 3) * in_stride
    R4_S_ADD_CO_U32      38, 6, 27
    R4_S_ADD_CO_CI_U32   39, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   16, 2, 38, 0               ; in[B - 3, c]
    R4_S_ADD_CO_U32      38, 38, 20
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
    R4_GLOBAL_LOAD_B32   17, 2, 38, 0               ; in[B - 2, c]
    R4_S_ADD_CO_U32      38, 38, 20
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
    R4_GLOBAL_LOAD_B32   18, 2, 38, 0               ; in[B - 1, c]
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  3, 16, 14, 0
    R4_GLOBAL_STORE_B32  3, 17, 14, 4
    R4_GLOBAL_STORE_B32  3, 18, 14, 8
.eager_done:

    ; Scale factor in v15: 1/3 if dyn else 1/sqrt(5)
    R4_V_MOV_B32_LIT     15, F32_INV_SQRT_5
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .scale_ok
    R4_V_MOV_B32_LIT     15, F32_INV_3
.scale_ok:

    ; Save t_base in s45 for relative hist8 index (t - t_base)
    R4_S_MOV_B32         45, 22

    ; Advance row pointers to t_start (s26 = C * 4)
    R4_S_LSHL_B32        26, 19, R_IMM(2)
    R4_S_MUL_I32         27, 22, 26
    R4_S_ADD_CO_U32      4, 4, 27                   ; out_f32
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 27                 ; res_f32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_MUL_I32         27, 22, 20
    R4_S_ADD_CO_U32      6, 6, 27                   ; in_f32
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHL_B32        27, 22, R_IMM(7)           ; t_start * 128
    R4_S_ADD_CO_U32      10, 10, 27                 ; dyn_f32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MOV_B32_LIT     28, 128                    ; dyn row stride
    R4_S_MOV_B32_LIT     44, 512                    ; 4 * dyn row stride

; --- 4-token unrolled loop (processes 4 rows per wait) ---
.chk_step4:
    R4_S_SUB_CO_U32      27, 23, 22
    R4_S_CMP_GE_U32      27, R_IMM(4)
    R4_S_CBRANCH_SCC0    .chk_step1

.step4_lp:
    ; Load x0..x3 -> v16..v19
    R4_GLOBAL_LOAD_B32   16, 2, 6, 0
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   17, 2, 6, 0
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   18, 2, 6, 0
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   19, 2, 6, 0
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Optional dynamic taps for 4 rows -> v[24:39]
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .s4_no_dyn_ld
    R4_GLOBAL_LOAD_B128  24, 5, 10, 0
    R4_GLOBAL_LOAD_B128  28, 5, 10, 128
    R4_GLOBAL_LOAD_B128  32, 5, 10, 256
    R4_GLOBAL_LOAD_B128  36, 5, 10, 384
    R4_S_ADD_CO_U32      10, 10, 44
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
.s4_no_dyn_ld:

    ; Optional residual inputs for 4 rows -> v20..v23
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .s4_no_res_ld
    R4_GLOBAL_LOAD_B32   20, 2, 12, 0
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B32   21, 2, 12, 0
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B32   22, 2, 12, 0
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B32   23, 2, 12, 0
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
.s4_no_res_ld:
    R4_S_WAIT_LOADCNT    0

    ; Static 4-tap conv -> v40..v43
    SCONV4_STATIC        40, 12, 13, 14, 16
    SCONV4_STATIC        41, 13, 14, 16, 17
    SCONV4_STATIC        42, 14, 16, 17, 18
    SCONV4_STATIC        43, 16, 17, 18, 19

    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .s4_no_dyn_mac
    SCONV4_DYN           40, 12, 13, 14, 16, 24
    SCONV4_DYN           41, 13, 14, 16, 17, 28
    SCONV4_DYN           42, 14, 16, 17, 18, 32
    SCONV4_DYN           43, 16, 17, 18, 19, 36
.s4_no_dyn_mac:

    R4_V_MUL_F32_E32     40, R_VSRC(40), 15
    R4_V_MUL_F32_E32     41, R_VSRC(41), 15
    R4_V_MUL_F32_E32     42, R_VSRC(42), 15
    R4_V_MUL_F32_E32     43, R_VSRC(43), 15

    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .s4_no_res_add
    R4_V_ADD_F32_E32     40, R_VSRC(40), 20
    R4_V_ADD_F32_E32     41, R_VSRC(41), 21
    R4_V_ADD_F32_E32     42, R_VSRC(42), 22
    R4_V_ADD_F32_E32     43, R_VSRC(43), 23
.s4_no_res_add:

    R4_GLOBAL_STORE_B32  2, 40, 4, 0
    R4_S_ADD_CO_U32      4, 4, 26
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 41, 4, 0
    R4_S_ADD_CO_U32      4, 4, 26
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 42, 4, 0
    R4_S_ADD_CO_U32      4, 4, 26
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 43, 4, 0
    R4_S_ADD_CO_U32      4, 4, 26
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Optional save_hist8 for 4 steps
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .s4_no_hist
    R4_V_LSHLREV_B32_E32 6, R_IMM(5), 1             ; c * 32
    R4_S_SUB_CO_U32      29, 22, 45                 ; t - t_base
    R4_S_LSHL_B32        29, 29, R_IMM(2)           ; (t - t_base) * 4
    R4_V_ADD_NC_U32_E32  6, 29, 6                   ; c * 32 + (t - t_base) * 4
    R4_GLOBAL_STORE_B32  6, 16, 32, 0
    R4_GLOBAL_STORE_B32  6, 17, 32, 4
    R4_GLOBAL_STORE_B32  6, 18, 32, 8
    R4_GLOBAL_STORE_B32  6, 19, 32, 12
.s4_no_hist:

    ; Advance history window: s0=x1, s1=x2, s2=x3
    R4_V_MOV_B32_E32     12, R_VSRC(17)
    R4_V_MOV_B32_E32     13, R_VSRC(18)
    R4_V_MOV_B32_E32     14, R_VSRC(19)

    R4_S_ADD_CO_U32      22, 22, R_IMM(4)
    R4_S_SUB_CO_U32      27, 23, 22
    R4_S_CMP_GE_U32      27, R_IMM(4)
    R4_S_CBRANCH_SCC1    .step4_lp

; --- 1-token tail loop ---
.chk_step1:
    R4_S_CMP_LT_U32      22, 23
    R4_S_CBRANCH_SCC0    .write_state

.step_lp:
    R4_GLOBAL_LOAD_B32   6, 2, 6, 0                 ; x = in_f32[t, c]
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_dyn_ld
    R4_GLOBAL_LOAD_B128  24, 5, 10, 0               ; d0..d3
.no_dyn_ld:
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_res_ld
    R4_GLOBAL_LOAD_B32   7, 2, 12, 0                ; res[t, c]
.no_res_ld:
    R4_S_WAIT_LOADCNT    0

    SCONV4_STATIC        40, 12, 13, 14, 6

    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_dyn_mac
    SCONV4_DYN           40, 12, 13, 14, 6, 24
.no_dyn_mac:

    R4_V_MUL_F32_E32     40, R_VSRC(40), 15
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_res_add
    R4_V_ADD_F32_E32     40, R_VSRC(40), 7
.no_res_add:

    R4_GLOBAL_STORE_B32  2, 40, 4, 0

    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_hist
    R4_V_LSHLREV_B32_E32 21, R_IMM(5), 1            ; c * 32
    R4_S_SUB_CO_U32      29, 22, 45                 ; t - t_base
    R4_S_LSHL_B32        29, 29, R_IMM(2)           ; (t - t_base) * 4
    R4_V_ADD_NC_U32_E32  21, 29, 21                 ; c * 32 + (t - t_base) * 4
    R4_GLOBAL_STORE_B32  21, 6, 32, 0
.no_hist:

    R4_V_MOV_B32_E32     12, R_VSRC(13)
    R4_V_MOV_B32_E32     13, R_VSRC(14)
    R4_V_MOV_B32_E32     14, R_VSRC(6)

    R4_S_ADD_CO_U32      4, 4, 26
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_CMP_LT_U32      22, 23
    R4_S_CBRANCH_SCC1    .step_lp

.write_state:
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_GLOBAL_STORE_B32  3, 12, 14, 0
    R4_GLOBAL_STORE_B32  3, 13, 14, 4
    R4_GLOBAL_STORE_B32  3, 14, 14, 8

.done:
    R4_S_ENDPGM
