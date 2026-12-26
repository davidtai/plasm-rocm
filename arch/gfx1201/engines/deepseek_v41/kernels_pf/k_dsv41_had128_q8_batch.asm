; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_dsv41_had128_q8_batch.asm - RDNA4 (gfx1201) Zero-LDS Batched H128(x*suh) -> Q8_128
;
; Pre-rotates an entire Trunk batch x_f32[G, B, K] OR gathered MoE expert batch
; via tok_list / slot_list / suh_ptrs[row_exp[b]] with normalized 128-point
; Walsh-Hadamard transform and per-128-block symmetric INT8 quantization:
;   x_rot = FWHT128(x * suh)
;   amax  = max(|x_rot[0..127]|)
;   x_scale[g, kb, b] = amax * (STQ_HAD_SCALE / 127.0f)
;   x_i8[g, b, kb*128..+127] = round(x_rot * (127.0f / amax)) in [-127..127]
;
; Kernarg (96B):
;   +0x00: u64 x_i8            (i8[G, B, K], contiguous row stride K bytes)
;   +0x08: u64 x_scale         (f32[G, K/128, B], contiguous along B!)
;   +0x10: u64 x_f32           (f32 source activations)
;   +0x18: u64 suh_fp16        (fp16[G, K] if flags&1==0, else u64* suh_ptrs[U])
;   +0x20: u64 tok_list        (optional u32[B]; 0 -> src_row = b)
;   +0x28: u64 slot_list       (optional u32[B]; non-0 -> src_row = tok*topk + slot)
;   +0x30: u64 row_exp         (optional u32[B]; expert idx u for suh_ptrs[u])
;   +0x38: u32 B               (number of output rows)
;   +0x3C: u32 K               (input dim, multiple of 128)
;   +0x40: u32 G               (0 or 1 -> 1; 8 for grouped wo_a)
;   +0x44: u32 x_row_stride    (bytes between rows in x_f32; 0 -> K*4)
;   +0x48: u32 x_group_stride  (bytes between groups in x_f32; 0 -> B*x_row_stride)
;   +0x4C: u32 topk            (used when slot_list != 0)
;   +0x50: u32 flags           (bit 0: suh_fp16 is u64* suh_ptrs[U])
;   +0x54..0x5F: reserved
;
; Launch: block_x = 128 (4 Wave32s), grid_x = ((G*B*(K/128) + 3)/4) * 128,
;         lds_bytes = 0, VGPRs = 48
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "stq_isa.inc"
%include "stq_tables.inc"
%include "dsv41_pf_isa.inc"

%macro R4_V_CVT_PK_U8_F32 4
    dd (0xD6260000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | ((R_IMM(%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%define HAD_OVER_127_F32        0x3A3671D7      ; (1/sqrt(128)) / 127.0f
%define F32_127                 0x42FE0000      ; 127.0f
%define F32_128_0               0x43000000      ; 128.0f (v_cvt_pk_u8_f32 uses RNE!)

RDNA4_KERNEL_DESC 256, 96, 0, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=x_i8, s[6:7]=x_scale, s[8:9]=x_f32, s[10:11]=suh
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=tok, s[14:15]=slot, s[16:17]=row_exp, s18=B, s19=K
    R4_S_LOAD_B256       20, 0, 64                  ; s20=G, s21=x_rs, s22=x_gs, s23=topk, s24=flags
    R4_S_WAIT_KMCNT      0

    ; Defaults: G=1, x_row_stride=K*4, x_group_stride=B*x_row_stride
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_G
    R4_S_MOV_B32         20, R_IMM(1)
.have_G:
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_xrs
    R4_S_LSHL_B32        21, 19, R_IMM(2)
.have_xrs:
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_xgs
    R4_S_MUL_I32         22, 18, 21
.have_xgs:

    ; Wave & lane IDs (4 Wave32s/WG)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0
    R4_V_READFIRSTLANE_B32 28, 2                    ; s28 = wave (0..3)

    R4_S_LSHL_B32        29, 2, R_IMM(2)
    R4_S_ADD_CO_U32      29, 29, 28                 ; s29 = blk_id

    ; total_blocks = G * B * kb_per_tok
    R4_S_LSHR_B32        30, 19, R_IMM(7)           ; s30 = kb_per_tok = K / 128
    R4_S_MUL_I32         31, 18, 30                 ; s31 = blk_per_grp = B * kb_per_tok
    R4_S_MUL_I32         32, 20, 31                 ; s32 = total_blocks
    R4_S_CMP_LT_U32      29, 32
    R4_S_CBRANCH_SCC0    .exit

    ; Decode g (s33) = blk_id / blk_per_grp, rem (s34) = blk_id % blk_per_grp
    R4_S_MOV_B32         33, R_IMM(0)
    R4_S_MOV_B32         34, 29
    R4_S_CMP_EQ_U32      20, R_IMM(1)
    R4_S_CBRANCH_SCC1    .div_g_done
.div_g:
    R4_S_CMP_LT_U32      34, 31
    R4_S_CBRANCH_SCC1    .div_g_done
    R4_S_SUB_CO_U32      34, 34, 31
    R4_S_ADD_CO_U32      33, 33, R_IMM(1)
    R4_S_BRANCH          .div_g
.div_g_done:

    ; Fast exact divmod: b (s35) = rem / kb_per_tok, kb (s36) = rem % kb_per_tok
    R4_V_CVT_F32_U32_E32 2, 30
    R4_V_RCP_F32_E32     2, R_VSRC(2)
    R4_V_CVT_F32_U32_E32 3, 34
    R4_V_MUL_F32_E32     2, R_VSRC(3), 2
    R4_V_CVT_I32_F32_E32 2, R_VSRC(2)
    R4_V_READFIRSTLANE_B32 35, 2
    R4_S_MUL_I32         37, 35, 30
.div_b_dec:
    R4_S_CMP_GE_U32      34, 37
    R4_S_CBRANCH_SCC1    .div_b_ok
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_SUB_CO_U32      37, 37, 30
    R4_S_BRANCH          .div_b_dec
.div_b_ok:
    R4_S_SUB_CO_U32      36, 34, 37
.div_b_inc:
    R4_S_CMP_GE_U32      36, 30
    R4_S_CBRANCH_SCC0    .div_b_done
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)
    R4_S_SUB_CO_U32      36, 36, 30
    R4_S_BRANCH          .div_b_inc
.div_b_done:

    ; Resolve src_row (s38): if tok_list == 0 -> b; else tok = tok_list[b], if slot_list -> tok*topk + slot
    R4_S_MOV_B32         38, 35
    R4_S_OR_B32          39, 12, 13
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC1    .have_src_row

    R4_S_LSHL_B32        39, 35, R_IMM(2)
    R4_S_ADD_CO_U32      40, 12, 39
    R4_S_ADD_CO_CI_U32   41, 13, R_IMM(0)
    R4_S_LOAD_B32        38, 40, 0                  ; s38 = tok
    R4_S_OR_B32          42, 14, 15
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wait_tok_only
    R4_S_ADD_CO_U32      40, 14, 39
    R4_S_ADD_CO_CI_U32   41, 15, R_IMM(0)
    R4_S_LOAD_B32        42, 40, 0                  ; s42 = slot
    R4_S_WAIT_KMCNT      0
    R4_S_MUL_I32         38, 38, 23                 ; tok * topk
    R4_S_ADD_CO_U32      38, 38, 42                 ; + slot
    R4_S_BRANCH          .have_src_row
.wait_tok_only:
    R4_S_WAIT_KMCNT      0
.have_src_row:

    ; Resolve suh_fp16 block ptr in s[10:11]
    R4_S_BITCMP1_B32     24, R_IMM(0)               ; flags bit 0 = suh_ptrs[U]
    R4_S_CBRANCH_SCC0    .suh_direct

    R4_S_MOV_B32         39, R_IMM(0)
    R4_S_OR_B32          40, 16, 17
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .suh_deref
    R4_S_LSHL_B32        40, 35, R_IMM(2)
    R4_S_ADD_CO_U32      40, 16, 40
    R4_S_ADD_CO_CI_U32   41, 17, R_IMM(0)
    R4_S_LOAD_B32        39, 40, 0                  ; s39 = u = row_exp[b]
    R4_S_WAIT_KMCNT      0
.suh_deref:
    R4_S_LSHL_B32        39, 39, R_IMM(3)           ; u * 8
    R4_S_ADD_CO_U32      40, 10, 39
    R4_S_ADD_CO_CI_U32   41, 11, R_IMM(0)
    R4_S_LOAD_B64        10, 40, 0                  ; s[10:11] = suh_ptrs[u]
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        39, 36, R_IMM(8)           ; kb * 256
    R4_S_ADD_CO_U32      10, 10, 39
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_BRANCH          .suh_ready

.suh_direct:
    R4_S_LSHL_B32        39, 19, R_IMM(1)           ; K * 2
    R4_S_MUL_I32         40, 33, 39
    R4_S_MUL_HI_U32      41, 33, 39
    R4_S_ADD_CO_U32      10, 10, 40
    R4_S_ADD_CO_CI_U32   11, 11, 41
    R4_S_LSHL_B32        39, 36, R_IMM(8)           ; kb * 256
    R4_S_ADD_CO_U32      10, 10, 39
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
.suh_ready:

    ; x_f32 block ptr: x_f32 + g*x_gs + src_row*x_rs + kb*512 -> s[8:9]
    R4_S_MUL_I32         40, 33, 22
    R4_S_MUL_HI_U32      41, 33, 22
    R4_S_ADD_CO_U32      8,  8,  40
    R4_S_ADD_CO_CI_U32   9,  9,  41
    R4_S_MUL_I32         40, 38, 21
    R4_S_MUL_HI_U32      41, 38, 21
    R4_S_ADD_CO_U32      8,  8,  40
    R4_S_ADD_CO_CI_U32   9,  9,  41
    R4_S_LSHL_B32        40, 36, R_IMM(9)           ; kb * 512
    R4_S_ADD_CO_U32      8,  8,  40
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; x_i8 block ptr: x_i8 + blk_id * 128 -> s[4:5]
    R4_S_MOV_B32_LIT     39, 128
    R4_S_MUL_I32         40, 29, 39
    R4_S_MUL_HI_U32      41, 29, 39
    R4_S_ADD_CO_U32      4,  4,  40
    R4_S_ADD_CO_CI_U32   5,  5,  41

    ; x_scale element ptr: x_scale + ((g * kb_per_tok + kb) * B + b) * 4 -> s[6:7]
    R4_S_MUL_I32         39, 33, 30
    R4_S_ADD_CO_U32      39, 39, 36                 ; g * kb_per_tok + kb
    R4_S_MUL_I32         40, 39, 18
    R4_S_ADD_CO_U32      40, 40, 35                 ; (g * kb_per_tok + kb) * B + b
    R4_S_LSHL_B32        41, 40, R_IMM(2)
    R4_S_LSHR_B32        42, 40, R_IMM(30)
    R4_S_ADD_CO_U32      6,  6,  41
    R4_S_ADD_CO_CI_U32   7,  7,  42

    ; Lane byte offsets & FWHT x16 permute addr
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 1            ; lane * 16 (f32)
    R4_V_LSHLREV_B32_E32 6,  R_IMM(3), 1            ; lane * 8  (fp16)
    R4_V_LSHLREV_B32_E32 41, R_IMM(2), 1            ; lane * 4  (i8x4)
    R4_V_XOR_B32_E32     42, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 42, R_IMM(2), 42           ; (lane ^ 16) * 4

    ; Load 4 f32 activations and 4 fp16 suh
    R4_GLOBAL_LOAD_B128  24, 40, 8,  0
    R4_GLOBAL_LOAD_B64   28, 6,  10, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 28, R_VSRC(28)
    R4_V_CVT_F32_F16_E32 30, R_VSRC(30)
    R4_V_CVT_F32_F16_E32 29, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 31, R_VSRC(31)

    R4_V_MUL_F32_E32     24, R_VSRC(28), 24
    R4_V_MUL_F32_E32     25, R_VSRC(30), 25
    R4_V_MUL_F32_E32     26, R_VSRC(29), 26
    R4_V_MUL_F32_E32     27, R_VSRC(31), 27

    ; 128-point FWHT in registers (v24..v27; unscaled!)
    STQ_FWHT128_V24_27

    ; Block-128 amax across 4 elements/lane x 32 lanes
    R4_S_MOV_B32_LIT     39, 0x7FFFFFFF
    R4_V_AND_B32_E32     35, 39, 24
    R4_V_AND_B32_E32     36, 39, 25
    R4_V_AND_B32_E32     37, 39, 26
    R4_V_AND_B32_E32     38, 39, 27
    R4_V_MAX_NUM_F32_E32 35, R_VSRC(35), 36
    R4_V_MAX_NUM_F32_E32 37, R_VSRC(37), 38
    R4_V_MAX_NUM_F32_E32 35, R_VSRC(35), 37

    R4_V_MAX_NUM_F32_DPP 35, 35, 35, 0x00B1
    R4_V_MAX_NUM_F32_DPP 35, 35, 35, 0x004E
    R4_V_MAX_NUM_F32_DPP 35, 35, 35, 0x0164
    R4_V_MAX_NUM_F32_DPP 35, 35, 35, 0x0168
    R4_DS_BPERMUTE_B32   36, 42, 35
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 35, R_VSRC(35), 36         ; v35 = amax_raw (uniform across wave)

    ; x_scale = amax_raw * (STQ_HAD_SCALE / 127.0f)
    R4_S_MOV_B32_LIT     39, HAD_OVER_127_F32
    R4_V_MUL_F32_E32     39, 39, 35                 ; v39 = x_scale

    ; inv_s = (amax_raw > 0) ? (127.0f / amax_raw) : 0.0f
    R4_RCP_NR_F32        36, 35, 37
    R4_S_MOV_B32_LIT     40, F32_127
    R4_V_MUL_F32_E32     36, 40, 36
    R4_V_CMP_LT_F32_E32  R_IMM(0), 35               ; 0.0f < amax_raw?
    R4_V_CNDMASK_B32_E32 36, R_IMM(0), 36           ; v36 = inv_s

    ; Quantize v24..v27 -> packed signed i8x4 in v38
    R4_V_MOV_B32_LIT     37, F32_128_0
    R4_V_FMA_F32         24, R_VSRC(24), R_VSRC(36), R_VSRC(37)
    R4_V_FMA_F32         25, R_VSRC(25), R_VSRC(36), R_VSRC(37)
    R4_V_FMA_F32         26, R_VSRC(26), R_VSRC(36), R_VSRC(37)
    R4_V_FMA_F32         27, R_VSRC(27), R_VSRC(36), R_VSRC(37)

    R4_V_CVT_PK_U8_F32   38, R_VSRC(24), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   38, R_VSRC(25), 1, R_VSRC(38)
    R4_V_CVT_PK_U8_F32   38, R_VSRC(26), 2, R_VSRC(38)
    R4_V_CVT_PK_U8_F32   38, R_VSRC(27), 3, R_VSRC(38)
    R4_S_MOV_B32_LIT     40, 0x80808080
    R4_V_XOR_B32_E32     38, 40, 38

    ; Store 128 contiguous int8 bytes (32 lanes x 4B)
    R4_GLOBAL_STORE_B32  41, 38, 4, 0

    ; Lane 0 stores f32 x_scale[g, kb, b]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 40, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit
    R4_V_MOV_B32_E32     43, R_IMM(0)
    R4_GLOBAL_STORE_B32  43, 39, 6, 0

.exit:
    R4_S_ENDPGM
