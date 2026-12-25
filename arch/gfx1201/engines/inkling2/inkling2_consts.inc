; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/inkling2_consts.inc
; Model constants, activation layout & descriptors for Inkling-2-Mini (loop)
; ============================================================================

; Additional Linux x86-64 syscalls & flags
%define SYS_fstat           5
%define SYS_poll            7
%define MAP_PRIVATE         0x02
%define MAP_ANONYMOUS       0x20
%define POLLIN              1

; GGML tensor types used by Inkling-2-Mini and its drafters
%define GGML_TYPE_F32       0
%define GGML_TYPE_F16       1
%define GGML_TYPE_Q4_0      2
%define GGML_TYPE_Q8_0      8
%define GGML_TYPE_Q4_K      12
%define GGML_TYPE_Q5_K      13
%define GGML_TYPE_BF16      30
%define GGML_TYPE_NVFP4     40

; Inkling-2-Mini trunk dimensions (inkling2_loop)
%define IK_N_PHYS           24
%define IK_LOOP_START       6
%define IK_LOOP_END         18
%define IK_LOOP_COUNT       3
%define IK_LOOP_LEN         12              ; 18 - 6
%define IK_N_CACHE_SLOTS    48              ; 24 + 2 * 12
%define IK_N_VISITS         48
%define IK_BLOCK_SIZE       6               ; attn_res.block_size
%define IK_LOOP_RANK        64

%define IK_D_MODEL          2304            ; 72 * 32, 36 * 64, 9 * 256
%define IK_D_Q8_BLKS        72              ; 2304 / 32
%define IK_D_Q8_BYTES       (72 * 40)       ; 2880 B/tok (Q8_1)
%define IK_D_Q8_0_BYTES     (72 * 34)       ; 2448 B/row (Q8_0)
%define IK_D_NVFP4_BLKS     36              ; 2304 / 64
%define IK_D_NVFP4_BYTES    (36 * 36)       ; 1296 B/row (NVFP4)
%define IK_D_Q5K_BLKS       9               ; 2304 / 256
%define IK_D_Q5K_BYTES      (9 * 176)       ; 1584 B/row (Q5_K)

%define IK_D_FF             1152            ; 36 * 32, 18 * 64
%define IK_D_GU             2304            ; 1152 gate + 1152 up
%define IK_FF_Q8_BLKS       36              ; 1152 / 32
%define IK_FF_Q8_BYTES      (36 * 40)       ; 1440 B/tok (Q8_1)
%define IK_FF_Q8_0_BYTES    (36 * 34)       ; 1224 B/row (Q8_0)
%define IK_FF_NVFP4_BLKS    18              ; 1152 / 64
%define IK_FF_NVFP4_BYTES   (18 * 36)       ; 648 B/row (NVFP4)

%define IK_N_HEAD           24
%define IK_N_KV_HEAD        8
%define IK_GQA_RATIO        3               ; 24 / 8
%define IK_HEAD_DIM         128
%define IK_Q_DIM            3072            ; 24 * 128
%define IK_Q_Q8_BLKS        96              ; 3072 / 32
%define IK_Q_Q8_BYTES       (96 * 40)       ; 3840 B/tok
%define IK_Q_Q8_0_BYTES     (96 * 34)       ; 3264 B/row
%define IK_KV_DIM           1024            ; 8 * 128
%define IK_D_REL            16
%define IK_REL_DIM          384             ; 24 * 16
%define IK_REL_EXTENT       1024

; Concatenated attention projection layout: [Q(3072), R(384), Gate(3072), K(1024), V(1024)]
%define IK_OFF_Q            0
%define IK_OFF_R            3072
%define IK_OFF_GATE         3456            ; 3072 + 384
%define IK_OFF_K            6528            ; 3456 + 3072
%define IK_OFF_V            7552            ; 6528 + 1024
%define IK_QRG_DIM          6528            ; Q + R + Gate
%define IK_QRGKV_DIM        8576            ; Q + R + Gate + K + V

; MoE
%define IK_N_EXP            128
%define IK_TOP_K            8
%define IK_NVFP4_LAST_BLK   19              ; blk.0..19 NVFP4, blk.20..23 Q5_K/Q8_0

; Vocabulary & 2-bit LM head screen (cropped to unpadded 200058)
%define IK_VOCAB_PADDED     201024
%define IK_VOCAB            200058
%define IK_VOCAB_PAD128     200064          ; 1563 * 128
%define IK_LM_CHUNKS        1563            ; ceil(200058 / 128)
%define IK_LM_2BIT_GROUPS   18              ; 2304 / 128
%define IK_LM_2BIT_GRP_B    4352            ; 256 scales + 2048 lo + 2048 hi
%define IK_LM_2BIT_CHUNK_B  (18 * 4352)     ; 78336 B per 128-row chunk
%define IK_LM_2BIT_BYTES    (1563 * 78336)  ; 122,439,168 B (~116.8 MiB)

; Sliding window & short convolution
%define IK_SWA_WINDOW       1024
%define IK_SWA_RING         2048            ; >= 1024 + PF_CHUNK (1024), power of 2
%define IK_SWA_MASK         2047
%define IK_N_SWA_SLOTS      40              ; 48 - 8 full slots
%define IK_N_FULL_SLOTS     8               ; slots 5, 11, 17, 23, 29, 35, 41, 47
%define IK_CONV_K           4
%define IK_CONV_HIST        3               ; K - 1
%define IK_CONV_CH          6656            ; K(1024) + V(1024) + attn_post(2304) + ffn_post(2304)
%define IK_CONV_OFF_K       0
%define IK_CONV_OFF_V       1024
%define IK_CONV_OFF_APOST   2048
%define IK_CONV_OFF_FPOST   4352
%define IK_CONV_SLOT_BYTES  0x14000         ; 81920 B >= 6656 * 3 * 4 (79872 B)
%define IK_CONV_SEQ_BYTES   (48 * IK_CONV_SLOT_BYTES) ; 3,932,160 B (~3.75 MiB/seq)

; Batch & context limits
%define IK_MAX_B            16              ; decode/verify max batch rows
%define IK_PF_CHUNK         1024            ; chunked prefill rows
%ifndef IK_MAX_SLOTS
%define IK_MAX_SLOTS        8
%endif
%if IK_MAX_SLOTS > 16
%fatal "IK_MAX_SLOTS > 16 exceeds ACT_LM_LOGITS[16] and cb_spec_slots[16]"
%endif
%ifndef IK_MAX_SEQ
%define IK_MAX_SEQ          131072          ; 128K default for CLI; CB overrides to 32768
%endif
%define IK_KV_POS_BYTES     2048            ; 8 KV heads * 128 * 2 B (F16)
%define IK_SWA_SLOT_BYTES   (IK_SWA_RING * IK_KV_POS_BYTES)     ; 4 MiB per K or V
%define IK_FULL_SLOT_BYTES  (IK_MAX_SEQ * IK_KV_POS_BYTES)      ; 256 MiB at 128K per K or V

; Sushi-style 8.5-bit affine KV cache (bits=8, group_size=64, --wmma-i8 / PLASM_WMMA_I8=1):
;   q_u8[n_pos, 8, 128] (1024 B/pos) followed by sb_f16[n_pos, 8, 4] (64 B/pos) = 1088 B/pos.
%define IK_KV8_Q_POS_BYTES      1024        ; 8 KV heads * 128 * 1 B (uint8)
%define IK_KV8_SB_POS_BYTES     64          ; 8 KV heads * 4 * 2 B (f16 s0,b0,s1,b1)
%define IK_KV8_POS_BYTES        1088        ; 1024 + 64 = 8.5 bits/element (1.88x smaller)
%define IK_KV8_SWA_SLOT_BYTES   (IK_SWA_RING * IK_KV8_POS_BYTES)    ; 2.125 MiB per K or V
%define IK_KV8_FULL_SLOT_BYTES  (IK_MAX_SEQ * IK_KV8_POS_BYTES)     ; 136 MiB@128K, 1088 MiB@1M

; Split-KV decode attention chunking
%ifndef IK_DEC_LOG2_CHUNK
%define IK_DEC_LOG2_CHUNK   9               ; 512 positions per KV split chunk
%endif
%define IK_DEC_MAX_CHUNKS   256             ; 256 * 512 = 131072 (128K)

; Special tokens (Inkling-2-Mini)
%define IK_TOK_EOS          200006
%define IK_TOK_EOT          200006
%define IK_TOK_PAD          199999
%define IK_TOK_DF2_MASK     200056

; IEEE-754 float32 constants
%define F32_EPS_1E6         0x358637BD      ; 1e-6f
%define F32_EPS_1E20        0x1E3CE508      ; 1e-20f
%define F32_INV_2304        0x39E38E39      ; 1.0f / 2304.0f
%define F32_INV_128         0x3C000000      ; 1.0f / 128.0f
%define F32_INV_SQRT_2304   0x3CAAAAAB      ; 1.0f / 48.0f = 1 / sqrt(2304)
%define F32_ATTN_SCALE      0x3DB504F3      ; 1.0f / sqrt(128.0f)
%define F32_INV_SQRT_5      0x3EE4F92E      ; 1.0f / sqrt(5.0f) = 0.4472135955f
%define F32_INV_3           0x3EAAAAAB      ; 1.0f / 3.0f
%define F32_QK_CLIP         0x41B504F3      ; 22.627416610717773f (16*sqrt(2))
%define F32_REL_CLIP        0x41000000      ; 8.0f
%define F32_LOG_FLOOR       0x46000000      ; 8192.0f
%define F32_LOG_ALPHA       0x3DCCCCCD      ; 0.1f
%define F32_EXP_W_SCALE     0x41000000      ; 8.0f
%define F32_SITU_BETA       0x40800000      ; 4.0f
%define F32_SITU_INV_BETA   0x3E800000      ; 0.25f
%define F32_SITU_LBETA      0x41C80000      ; 25.0f
%define F32_SITU_INV_LBETA  0x3D23D70A      ; 0.04f
%define F32_SOFTCAP         0x41F00000      ; 30.0f
%define F32_INV_SOFTCAP     0x3D088889      ; 1.0f / 30.0f
%define F32_LOG2E           0x3FB8AA3B      ; log2(e)
%define F32_NEG_LOG2E       0xBFB8AA3B      ; -log2(e)
%define F32_NEG_2LOG2E      0xC038AA3B      ; -2 * log2(e)
%define F32_ONE             0x3F800000      ; 1.0f

; Per-physical-layer GPU weight descriptor (256 bytes x 24 layers)
struc IKPhysLayer
    ; Attention Q8_0 (concatenated [Q, R, Gate, K, V] + O)
    .attn_qrgkv:        resq 1      ; Q8_0 [8576, 2304]
    .attn_o:            resq 1      ; Q8_0 [2304, 3072]
    ; Attention norms & residual query
    .attn_res_query:    resq 1      ; F32 [2304] (SWA) or [3, 2304] (Full); 0 for blk.0
    .attn_norm_q:       resq 1      ; F32 [2304] (attn_norm for SWA; attn_q_inp_norm for Full)
    .attn_norm_k:       resq 1      ; F32 [2304] (attn_norm for SWA; attn_k_inp_norm for Full)
    .attn_norm_v:       resq 1      ; F32 [2304] (attn_norm for SWA; attn_v_inp_norm for Full)
    ; Short conv weights & dynamic conv projections
    .attn_k_conv:       resq 1      ; F32 [1024, 4] (gguf [4, 1024])
    .attn_v_conv:       resq 1      ; F32 [1024, 4]
    .attn_post_conv:    resq 1      ; F32 [2304, 4]
    .attn_k_conv_proj:  resq 1      ; BF16 [32, 2304] (Full only; 0 for SWA)
    .attn_v_conv_proj:  resq 1      ; BF16 [32, 2304] (Full only; 0 for SWA)
    ; Clips, relative bias & sink projection
    .attn_q_clip:       resq 1      ; F32 [24, 128] (gguf [128, 24])
    .attn_rel_clip:     resq 1      ; F32 [24, 16]  (gguf [16, 24])
    .attn_rel_bias:     resq 1      ; F32 [1024, 16] (gguf [16, 1024])
    .attn_sink_proj:    resq 1      ; BF16 [24, 2304]
    ; MoE weights & scales
    .ffn_res_query:     resq 1      ; F32 [2304]
    .ffn_norm:          resq 1      ; F32 [2304]
    .ffn_gate_inp:      resq 1      ; F32 [128, 2304]
    .exp_probs_b:       resq 1      ; F32 [128]
    .ffn_gu_exps:       resq 1      ; NVFP4 (blk.0..19) or Q5_K (blk.20..23) [128, 2304, 2304]
    .ffn_gu_scale:      resq 1      ; F32 [128] (blk.0..19; 0 for blk.20..23)
    .ffn_dn_exps:       resq 1      ; NVFP4 (blk.0..19) or Q8_0 (blk.20..23) [128, 2304, 1152]
    .ffn_dn_scale:      resq 1      ; F32 [128] (blk.0..19; 0 for blk.20..23)
    .ffn_post_conv:     resq 1      ; F32 [2304, 4]
    ; Flags
    .is_swa:            resd 1      ; 1 for SWA (il % 6 != 5), 0 for Full
    .is_nvfp4:          resd 1      ; 1 for blk.0..19, 0 for blk.20..23
    ._pad:              resq 7
endstruc

; Per-loop-layer controller descriptor (128 bytes x 12 loop layers: blk.6..17)
struc IKLoopLayer
    .msg_query:         resq 1      ; F32 [4, 2304]
    .ctrl_down:         resq 4      ; F32 [64, 4608] for q, k, v, ffn
    .ctrl_gain:         resq 4      ; F32 [2304, 64] for q, k, v, ffn
    .ctrl_forget:       resq 4      ; F32 [2304, 64] for q, k, v, ffn
    ._pad:              resq 3
endstruc

; Per-cache-slot KV & conv descriptor (64 bytes x 48 cache slots, slot 0 base)
; For CB sequence s, K/V add s * kv_seq_stride, conv adds s * IK_CONV_SEQ_BYTES.
struc IKCacheSlot
    .k_cache:           resq 1      ; F16 [kv_cap, 8, 128]
    .v_cache:           resq 1      ; F16 [kv_cap, 8, 128]
    .conv_state:        resq 1      ; F32 [6656, 3] (offset within conv arena)
    .kv_seq_stride:     resq 1      ; bytes between sequence slots for this cache slot
    .phys_layer:        resd 1      ; 0..23
    .is_swa:            resd 1      ; 1=SWA (cap=2048), 0=Full (cap=IK_MAX_SEQ)
    .kv_cap:            resd 1      ; 2048 or IK_MAX_SEQ
    .pass_idx:          resd 1      ; 0, 1, or 2
    ._pad:              resq 2
endstruc

; Activation buffer offsets inside g_act (406 MiB VRAM_PUBLIC, 64 KiB aligned, IK_PF_CHUNK=1024)
%define ACT_X               0x00000000  ; F32 [1024, 2304]       (9.00 MiB)
%define ACT_INPSA           0x00900000  ; F32 [1024, 2304]       (9.00 MiB)
%define ACT_PRELUDE         0x01200000  ; F32 [1024, 2304]       (9.00 MiB)
%define ACT_BLK_NORM        0x01B00000  ; F32 [4, 1024, 2304]   (36.00 MiB)
%define ACT_BANK_NORM       0x03F00000  ; F32 [2, 1024, 2304]   (18.00 MiB)
%define ACT_MSG             0x05100000  ; F32 [4, 1024, 2304]   (36.00 MiB)
%define ACT_INP             0x07500000  ; F32 [3, 1024, 2304]   (27.00 MiB)
%define ACT_XQ8             0x09000000  ; Q8_1 [3, 1024, 72]     (8.44 MiB -> 8.50 MiB)
%define ACT_QRGKV           0x09880000  ; F32 [1024, 8576]      (33.50 MiB)
%define ACT_SINKS           0x0BA00000  ; F32 [1024, 24]         (0.13 MiB)
%define ACT_DYN_K           0x0BA20000  ; F32 [1024, 32]         (0.13 MiB)
%define ACT_DYN_V           0x0BA40000  ; F32 [1024, 32]         (0.13 MiB)
%define ACT_K_CONV          0x0BA60000  ; F32 [1024, 1024]       (4.00 MiB)
%define ACT_V_CONV          0x0BE60000  ; F32 [1024, 1024]       (4.00 MiB)
%define ACT_ATTN_OUT        0x0C260000  ; F32 [1024, 3072]      (12.00 MiB)
%define ACT_ATTN_Q8         0x0CE60000  ; Q8_1 [1024, 96]        (4.00 MiB)
%define ACT_ATTN_POST       0x0D260000  ; F32 [1024, 2304]       (9.00 MiB)
%define ACT_SPLITKV_O       0x0DB60000  ; F32 [64, 24, 64, 128] (48.00 MiB)
; Cap split-KV decode chunks to 64 (chunk_len = max(512, ceil(kv_len/64))) -> 48 MiB O + 0.75 MiB ml
%define IK_SPLITKV_MAX_C    64
%define ACT_SPLITKV_ML      0x10B60000  ; F32 [64, 24, 64, 2]    (0.75 MiB)
%define ACT_ROUTER_LOGITS   0x10C20000  ; F32 [1024, 128]        (0.50 MiB)
%define ACT_TOPK_IDS        0x10CA0000  ; U32 [1024, 8]          (0.06 MiB)
%define ACT_TOPK_W          0x10CB0000  ; F32 [1024, 8]          (0.06 MiB)
%define ACT_MOE_UNIQ_IDS    0x10CC0000  ; U32 [128]              (0.06 MiB)
%define ACT_MOE_UNIQ_MASK   0x10CD0000  ; U32 [128]              (0.06 MiB)
%define ACT_MOE_UNIQ_SLOTS  0x10CE0000  ; U64 [128]              (0.06 MiB)
%define ACT_MOE_EXP_CNT     0x10CF0000  ; U32 [128] + offsets + worklist (0.13 MiB)
%define ACT_MOE_SORTED      0x10D10000  ; U32 [8192] (tok<<3|sl) (0.06 MiB)
%define ACT_MOE_MID_Q8      0x10D20000  ; Q8_1 [1024, 8, 36]    (11.25 MiB)
%define ACT_MOE_PART        0x11860000  ; F32 [1024, 8, 2304]   (72.00 MiB)
%define ACT_MOE_OUT         0x16060000  ; F32 [1024, 2304]       (9.00 MiB)
%define ACT_LOOP_Z          0x16960000  ; F32 [1024, 64]         (0.25 MiB)
%define ACT_LM_PVAL         0x169A0000  ; F32 [16, 1563]         (0.13 MiB)
%define ACT_LM_PID          0x169C0000  ; U32 [16, 1563]         (0.13 MiB)
%define ACT_LM_CAND_ID      0x169E0000  ; U32 [16, 256]          (0.06 MiB)
%define ACT_LM_CAND_VAL     0x169F0000  ; F32 [16, 256]          (0.06 MiB)
%define ACT_LM_LOGITS       0x16A00000  ; F32 [16, 200064]      (12.25 MiB)
%define ACT_TAPS            0x17640000  ; F32 [4, 1024, 2304]   (36.00 MiB)
%define ACT_UE4M3_LUT       0x19A40000  ; F32 [256]              (0.06 MiB)
%define ACT_TAU             0x19A50000  ; F32 [1024]             (0.06 MiB)
%define ACT_POS             0x19A60000  ; U32 [1024]             (0.06 MiB)
%define ACT_SLOT_IDS        0x19A70000  ; U32 [64]               (0.06 MiB)
%define ACT_TOK_IDS         0x19A80000  ; U32 [1024]             (0.06 MiB)
%define ACT_TOTAL_BYTES     0x19A90000  ; 410.56 MiB total

; Buffer strides inside ACT_BLK_NORM, ACT_BANK_NORM, ACT_MSG, ACT_INP, ACT_XQ8, ACT_TAPS
%define IK_STATE_STRIDE     0x0900000   ; 1024 * 2304 * 4 = 9,437,184 B
%define IK_XQ8_STRIDE       0x02D0000   ; 1024 * 2880 = 2,949,120 B (64 KiB aligned)
%define IK_XQ8_PLANE        0x02D0000   ; 3 * 0x2D0000 = 0x870000 <= 0x880000 (ACT_QRGKV - ACT_XQ8)
%define IK_QRGKV_STRIDE     (IK_QRGKV_DIM * 4) ; 34304 B
%define IK_TAP_STRIDE       IK_STATE_STRIDE

; Drafter constants (DSpark & DFlash-2 share tap visits [5, 23, 41, 48] and block_size = 8)
%define IK_SPEC_BLOCK       8
%define DSPARK_N_LAYER      3
%define DSPARK_D_FF         9216
%define DSPARK_N_HEAD       24
%define DSPARK_N_KV_HEAD    8
%define DSPARK_RANK         256
%define DSPARK_JOINT_IN     5120        ; 256 + 256 + 2304 + 2304
%define DSPARK_JOINT_OUT    768         ; 3 * 256

%define DF2_N_LAYER         5
%define DF2_D_FF            6912
%define DF2_N_HEAD          32
%define DF2_N_KV_HEAD       8
%define DF2_CONV_K          2
%define DF2_CONV_GROUP      16
%define DF2_CONV_PROJ       576         ; (2304/16) * 2 * 2
%define DF2_SEL_RANK        256
%define DF2_SEL_TOPK        16
