; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/dsv41_consts.inc
; DeepSeek-V4.1-Flash STQ Streaming Engine Constants & Struct Definitions.
;
; Targets beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw on gfx1201
; (R9700) and gfx1151 (Strix Halo). ABI: x86-64 System V, zero libc.
; ============================================================================

%ifndef DSV41_CONSTS_INC
%define DSV41_CONSTS_INC

%include "weight_stream_consts.inc"

; --- Linux x86-64 syscall numbers ---
%define DSV41_SYS_read              0
%define DSV41_SYS_open              2
%define DSV41_SYS_close             3
%define DSV41_SYS_fstat             5
%define DSV41_SYS_mmap              9
%define DSV41_SYS_munmap            11
%define DSV41_SYS_pread64           17
%define DSV41_SYS_io_uring_setup    425
%define DSV41_SYS_io_uring_enter    426

%define DSV41_O_RDONLY              0
%define DSV41_O_DIRECT              0x4000
%define DSV41_EINTR                 4
%define DSV41_EINVAL                22
%define DSV41_ENOENT                2
%define DSV41_PAGE_SIZE             4096
%define DSV41_PAGE_MASK             4095
%define DSV41_ST_PAGE_16K           16384
%define DSV41_ST_MASK_16K           16383
%define DSV41_STAT_SIZE_OFF         48          ; offsetof(struct stat, st_size) on x86-64 Linux

; --- DeepSeek-V4.1-Flash Architecture Dimensions ---
%define DSV41_N_LAYERS              40
%define DSV41_HIDDEN                5120
%define DSV41_MOE_INTER             2304
%define DSV41_VOCAB                 129280
%define DSV41_MAX_POS               1048576
%define DSV41_N_HEADS               64
%define DSV41_N_KV_HEADS            1
%define DSV41_HEAD_DIM              512
%define DSV41_ROPE_DIM              64
%define DSV41_Q_LORA                1280
%define DSV41_O_LORA                1024
%define DSV41_O_GROUPS              8
%define DSV41_N_EXPERTS             384
%define DSV41_N_SHARED_EXPERTS      1
%define DSV41_TOP_K                 6
%define DSV41_SLIDING_WIN           128
%define DSV41_SWIGLU_LIMIT          10
%define DSV41_SWIGLU_LIMIT_F32      0x41200000  ; 10.0f
%define DSV41_ROUTED_SCALE_F32      0x3FC00000  ; 1.5f
%define DSV41_RMS_EPS_F32           0x1E3CE508  ; 1e-20f
%define DSV41_ROPE_THETA_F32        0x461C4000  ; 10000.0f
%define DSV41_COMPRESS_ROPE_F32     0x481C4000  ; 160000.0f
%define DSV41_YARN_FACTOR           16
%define DSV41_YARN_ORIG_MAX_POS     65536

; --- Compression, Sparse Indexer & CED ---
%define DSV41_INDEX_N_HEADS         32
%define DSV41_INDEX_HEAD_DIM        128
%define DSV41_INDEX_TOPK            512
%define DSV41_CAND_SOURCE_LAYER     20
%define DSV41_CAND_TOPK_BLOCKS      2048
%define DSV41_CAND_BLOCK_SIZE       8
%define DSV41_CED_SPLIT_LAYER       20
%define DSV41_KV_SOURCE_MASK        0x0000000000104104  ; layers [2, 8, 14, 20]
%define DSV41_INDEX_SOURCE_MASK     0x0000001111104104  ; layers [2, 8, 14, 20, 24, 28, 32, 36]
%define DSV41_RATIO2_MASK           0x00000000000FFFFC  ; layers 2..19 (ratio 2)
%define DSV41_RATIO1_MASK           0x000000FFFFF00000  ; layers 20..39 (ratio 1)

; --- Hyper-Connections ---
%define DSV41_HC_STREAMS            4
%define DSV41_HC_DIM                20480       ; 4 * 5120
%define DSV41_HC_MIX                24          ; 4 pre + 4 post + 16 comb
%define DSV41_HC_SINKHORN_ITERS     20
%define DSV41_HC_EPS_F32            0x358637BD  ; 1e-6f

; --- Engram ---
%define DSV41_ENGRAM_N_MODULES      2
%define DSV41_ENGRAM_LAYER_0        1
%define DSV41_ENGRAM_LAYER_1        14
%define DSV41_ENGRAM_MASK           0x0000000000004002  ; layers [1, 14]
%define DSV41_ENGRAM_ROWS_0         384006168
%define DSV41_ENGRAM_ROWS_1         384016682
%define DSV41_ENGRAM_MAX_NGRAM      4
%define DSV41_ENGRAM_VOCAB_SIZE     16000000
%define DSV41_ENGRAM_N_HEADS        8
%define DSV41_ENGRAM_COLS           24          ; (4 - 1) * 8
%define DSV41_ENGRAM_HEAD_DIM       256
%define DSV41_ENGRAM_SDIM           8           ; 256 / 32
%define DSV41_ENGRAM_PAD_ID         2
%define DSV41_ENGRAM_COMP_VOCAB     99092
%define DSV41_ENGRAM_DEAD_ID        0xFFFFFFFF
%define DSV41_ENGRAM_CACHE_WAYS     8
%define DSV41_ENGRAM_CACHE_EMPTY    0xFFFFFFFF
%define DSV41_ENGRAM_AGE_TICK_MASK  0x00FFFFFF
%define DSV41_ENGRAM_URING_ENTRIES  128
%define DSV41_ENGRAM_BATCH_MAX      64          ; max distinct rows per io_uring wave (128 SQEs)

; --- DSpark MTP ---
%define DSV41_N_MTP                 3
%define DSV41_DSPARK_BLOCK          5
%define DSV41_DSPARK_NOISE_ID       128799
%define DSV41_DSPARK_MARKOV_RANK    256
%define DSV41_DSPARK_EXPERTS        128
%define DSV41_DSPARK_TOP_K          3

; --- STQ Routed Expert Tile Geometry ---
%define DSV41_MAX_RATE_GROUPS       32
%define DSV41_TOTAL_RECS            15360       ; 40 * 384
%define DSV41_GATE_OT_HALF          72          ; 2304 / 16 / 2
%define DSV41_GATE_IT               320         ; 5120 / 16
%define DSV41_DOWN_OT_HALF          160         ; 5120 / 16 / 2
%define DSV41_DOWN_IT               144         ; 2304 / 16
%define DSV41_TRELLIS_BYTES_PER_N   92160       ; 72*320*2*2 = 160*144*2*2
%define DSV41_SUH_GATE_BYTES        10240       ; 5120 * 2 (F16)
%define DSV41_SVH_GATE_BYTES        4608        ; 2304 * 2 (F16)
%define DSV41_SUH_DOWN_BYTES        4608        ; 2304 * 2 (F16)
%define DSV41_SVH_DOWN_BYTES        10240       ; 5120 * 2 (F16)

; --- Tensor Dtype Enum ---
%define DSV41_DT_UNKNOWN            0
%define DSV41_DT_U8                 1
%define DSV41_DT_I8                 2
%define DSV41_DT_U16                3
%define DSV41_DT_U32                4
%define DSV41_DT_F16                5
%define DSV41_DT_BF16               6
%define DSV41_DT_F32                7
%define DSV41_DT_F8_E4M3            8
%define DSV41_DT_F8_E8M0            9

; --- Tile Order & Linear Storage Format ---
%define DSV41_TILE_PACK             0
%define DSV41_TILE_PAIR_MAJOR       1

%define DSV41_LIN_ABSENT            0
%define DSV41_LIN_STQ               1
%define DSV41_LIN_FP8_BLOCK         2
%define DSV41_LIN_DENSE             3

; --- Shard Kinds ---
%define DSV41_SHARD_GLOBALS         0
%define DSV41_SHARD_TRUNK           1
%define DSV41_SHARD_EXPERT          2
%define DSV41_SHARD_ENGRAM          3
%define DSV41_SHARD_AUTO            4
%define DSV41_SHARD_MTP_TRUNK       5
%define DSV41_SHARD_MTP_EXPERT      6

; --- StTensorRef flags ---
%define ST_TF_PRESENT               1
%define ST_TF_ALIGN_4K              2
%define ST_TF_ALIGN_16K             4
%define ST_TF_PAIR_MAJOR            8

; --- StShardInfo meta_flags ---
%define ST_MF_HAS_META              1
%define ST_MF_FORMAT_STQ            2
%define ST_MF_CB_PAIR1              4
%define ST_MF_CB_SPEC1              8
%define ST_MF_TILE_PAIR_MAJOR       16

; --- Dsv41RateGroup flags ---
%define RG_F_GATE_TR                0x0001
%define RG_F_UP_TR                  0x0002
%define RG_F_DN_TR                  0x0004
%define RG_F_GATE_SUH               0x0008
%define RG_F_UP_SUH                 0x0010
%define RG_F_DN_SUH                 0x0020
%define RG_F_GATE_SVH               0x0040
%define RG_F_UP_SVH                 0x0080
%define RG_F_DN_SVH                 0x0100
%define RG_F_ALL_COMPLETE           0x01FF
%define RG_F_ALL_4K                 0x0200
%define RG_F_ALL_16K                0x0400

; --- Dsv41Layer flags ---
%define DSV41_LF_KV_SOURCE          0x0001
%define DSV41_LF_INDEX_SOURCE       0x0002
%define DSV41_LF_ENGRAM             0x0004
%define DSV41_LF_CAND_SOURCE        0x0008
%define DSV41_LF_TRUNK_LOADED       0x0010
%define DSV41_LF_EXPERTS_LOADED     0x0020

; --- Error codes (negative i32) ---
%define DSV41_ERR_OPEN              -1
%define DSV41_ERR_READ              -2
%define DSV41_ERR_HEADER            -3
%define DSV41_ERR_JSON              -4
%define DSV41_ERR_TILE_ORDER        -5
%define DSV41_ERR_GEOMETRY          -6
%define DSV41_ERR_GROUP             -7
%define DSV41_ERR_MMAP              -8
%define DSV41_ERR_PARAM             -9
%define DSV41_ERR_ROWS              -10

; ============================================================================
; StTensorRef (64 bytes) - single parsed tensor descriptor from safetensors
; ============================================================================
struc StTensorRef
    .file_off:          resq 1      ; +0x00 absolute file offset (8 + hdr_len + start)
    .byte_len:          resq 1      ; +0x08 end - start
    .shape:             resq 5      ; +0x10 shape[0..4]
    .ndim:              resb 1      ; +0x38 rank (0..5)
    .dtype:             resb 1      ; +0x39 DSV41_DT_*
    .file_idx:          resw 1      ; +0x3A shard file index
    .rate_n:            resw 1      ; +0x3C trellis halfwords/tile (last dim) or 0
    .flags:             resw 1      ; +0x3E ST_TF_*
endstruc                            ; 64 bytes (0x40)

; ============================================================================
; StShardInfo (64 bytes) - parsed safetensors header summary
; ============================================================================
struc StShardInfo
    .header_len:        resq 1      ; +0x00 JSON header length
    .data_start:        resq 1      ; +0x08 8 + header_len
    .file_size:         resq 1      ; +0x10 file byte size from fstat
    .n_tensors:         resd 1      ; +0x18 non-pad tensor count
    .n_pads:            resd 1      ; +0x1C skipped __pad__.* tensor count
    .tile_order:        resd 1      ; +0x20 DSV41_TILE_*
    .meta_flags:        resd 1      ; +0x24 ST_MF_*
    .meta_k_x100:       resd 1      ; +0x28 __metadata__.k * 100
    .meta_window:       resd 1      ; +0x2C __metadata__.window
    .file_idx:          resw 1      ; +0x30 shard file index
    ._pad:              resb 14     ; +0x32..0x3F
endstruc                            ; 64 bytes (0x40)

; ============================================================================
; Dsv41DenseRef (40 bytes) - dense / norm / affine / Engram tensor location
; ============================================================================
struc Dsv41DenseRef
    .gpu_va:            resq 1      ; +0x00 GPU VA (0 before upload)
    .file_off:          resq 1      ; +0x08 absolute file offset
    .byte_len:          resq 1      ; +0x10 byte length
    .dim0:              resd 1      ; +0x18 shape[0]
    .dim1:              resd 1      ; +0x1C shape[1] (0 if 1D)
    .file_idx:          resw 1      ; +0x20 shard file index
    .dtype:             resb 1      ; +0x22 DSV41_DT_*
    .flags:             resb 1      ; +0x23 ST_TF_*
    ._pad:              resd 1      ; +0x24
endstruc                            ; 40 bytes (0x28)

; ============================================================================
; Dsv41StqLin (80 bytes) - resident trunk linear (STQ SPEC1 / FP8 / Dense)
; ============================================================================
struc Dsv41StqLin
    .trellis_off:       resq 1      ; +0x00 file offset of trellis / weight
    .suh_off:           resq 1      ; +0x08 file offset of suh / scale
    .svh_off:           resq 1      ; +0x10 file offset of svh
    .trellis_va:        resq 1      ; +0x18 GPU VA (0 before upload)
    .suh_va:            resq 1      ; +0x20 GPU VA
    .svh_va:            resq 1      ; +0x28 GPU VA
    .trellis_bytes:     resq 1      ; +0x30 byte length of trellis / weight
    .suh_bytes:         resd 1      ; +0x38 byte length of suh / scale
    .svh_bytes:         resd 1      ; +0x3C byte length of svh
    .in_dim:            resd 1      ; +0x40 input width
    .out_dim:           resd 1      ; +0x44 output width
    .rate_n:            resw 1      ; +0x48 halfwords/tile (e.g. 96 for K6)
    .groups:            resw 1      ; +0x4A bank groups (8 for wo_a, else 1)
    .file_idx:          resw 1      ; +0x4C shard file index
    .fmt:               resb 1      ; +0x4E DSV41_LIN_*
    .dtype:             resb 1      ; +0x4F DSV41_DT_*
endstruc                            ; 80 bytes (0x50)

; ============================================================================
; Dsv41RateGroup (256 bytes) - one routed rate group gN of one MoE layer
; ============================================================================
struc Dsv41RateGroup
    .expert_start:      resw 1      ; +0x00 first global expert index [0..383]
    .expert_count:      resw 1      ; +0x02 E_g
    .n_gate:            resw 1      ; +0x04 halfwords/tile for gate_proj
    .n_up:              resw 1      ; +0x06 halfwords/tile for up_proj
    .n_dn:              resw 1      ; +0x08 halfwords/tile for down_proj
    .flags:             resw 1      ; +0x0A RG_F_*
    .file_idx:          resw 1      ; +0x0C shard file index (layer L)
    ._pad0:             resw 1      ; +0x0E
    .gate_tr_off:       resq 1      ; +0x10 file offset of gate_proj.gN.trellis_pm
    .up_tr_off:         resq 1      ; +0x18 file offset of up_proj.gN.trellis_pm
    .dn_tr_off:         resq 1      ; +0x20 file offset of down_proj.gN.trellis_pm
    .gate_tr_len:       resq 1      ; +0x28 byte length of gate trellis_pm
    .up_tr_len:         resq 1      ; +0x30 byte length of up trellis_pm
    .dn_tr_len:         resq 1      ; +0x38 byte length of down trellis_pm
    .gate_suh_off:      resq 1      ; +0x40 file offset of gate suh
    .gate_svh_off:      resq 1      ; +0x48 file offset of gate svh
    .up_suh_off:        resq 1      ; +0x50 file offset of up suh
    .up_svh_off:        resq 1      ; +0x58 file offset of up svh
    .dn_suh_off:        resq 1      ; +0x60 file offset of down suh
    .dn_svh_off:        resq 1      ; +0x68 file offset of down svh
    .gate_suh_va:       resq 1      ; +0x70 resident VRAM VA of gate suh
    .gate_svh_va:       resq 1      ; +0x78 resident VRAM VA of gate svh
    .up_suh_va:         resq 1      ; +0x80 resident VRAM VA of up suh
    .up_svh_va:         resq 1      ; +0x88 resident VRAM VA of up svh
    .dn_suh_va:         resq 1      ; +0x90 resident VRAM VA of down suh
    .dn_svh_va:         resq 1      ; +0x98 resident VRAM VA of down svh
    .rec_base_id:       resd 1      ; +0xA0 L * 384 + expert_start
    .gate_suh_len:      resd 1      ; +0xA4
    .gate_svh_len:      resd 1      ; +0xA8
    .up_suh_len:        resd 1      ; +0xAC
    .up_svh_len:        resd 1      ; +0xB0
    .dn_suh_len:        resd 1      ; +0xB4
    .dn_svh_len:        resd 1      ; +0xB8
    ._pad1:             resb 68     ; +0xBC..0xFF
endstruc                            ; 256 bytes (0x100)

; ============================================================================
; Dsv41Layer (10240 bytes = 0x2800) - per-layer trunk + 32 routed rate groups
; ============================================================================
struc Dsv41Layer
    ; Scalar header (+0x000..+0x03F)
    .layer_idx:         resd 1      ; +0x000
    .compress_ratio:    resd 1      ; +0x004 (0, 2, or 1)
    .flags:             resd 1      ; +0x008 DSV41_LF_*
    .rec_base_id:       resd 1      ; +0x00C layer_idx * 384
    .expert_file_idx:   resd 1      ; +0x010 model-layer-LL.safetensors
    .trunk_file_idx:    resd 1      ; +0x014 model-trunk-LL.safetensors
    .n_rate_groups:     resd 1      ; +0x018 active groups (0..32)
    .total_experts:     resd 1      ; +0x01C sum of expert_count (384)
    .trunk_bytes:       resq 1      ; +0x020 resident trunk bytes for layer
    .scale_bytes:       resq 1      ; +0x028 resident routed suh+svh bytes
    .trellis_bytes:     resq 1      ; +0x030 streamed routed trellis_pm bytes
    .n_trunk_tensors:   resd 1      ; +0x038 parsed trunk tensor count
    ._pad0:             resd 1      ; +0x03C
    ; 14 resident trunk linears (14 * 80 = 0x460, +0x0040..+0x049F)
    .wq_a:              resb Dsv41StqLin_size   ; +0x0040
    .wq_b:              resb Dsv41StqLin_size   ; +0x0090
    .wkv:               resb Dsv41StqLin_size   ; +0x00E0
    .wo_a:              resb Dsv41StqLin_size   ; +0x0130
    .wo_b:              resb Dsv41StqLin_size   ; +0x0180
    .shexp_w1:          resb Dsv41StqLin_size   ; +0x01D0
    .shexp_w3:          resb Dsv41StqLin_size   ; +0x0220
    .shexp_w2:          resb Dsv41StqLin_size   ; +0x0270
    .comp_wkv:          resb Dsv41StqLin_size   ; +0x02C0
    .comp_wgate:        resb Dsv41StqLin_size   ; +0x0310
    .idx_wq_b:          resb Dsv41StqLin_size   ; +0x0360
    .idx_wk:            resb Dsv41StqLin_size   ; +0x03B0
    .idx_weights_proj:  resb Dsv41StqLin_size   ; +0x0400
    .engram_wkv:        resb Dsv41StqLin_size   ; +0x0450
    ; 18 resident trunk dense/norm tensors (18 * 40 = 0x2D0, +0x04A0..+0x076F)
    .attn_norm:         resb Dsv41DenseRef_size ; +0x04A0
    .ffn_norm:          resb Dsv41DenseRef_size ; +0x04C8
    .q_norm:            resb Dsv41DenseRef_size ; +0x04F0
    .kv_norm:           resb Dsv41DenseRef_size ; +0x0518
    .attn_sink:         resb Dsv41DenseRef_size ; +0x0540
    .hc_attn_fn:        resb Dsv41DenseRef_size ; +0x0568
    .hc_attn_scale:     resb Dsv41DenseRef_size ; +0x0590
    .hc_attn_base:      resb Dsv41DenseRef_size ; +0x05B8
    .hc_ffn_fn:         resb Dsv41DenseRef_size ; +0x05E0
    .hc_ffn_scale:      resb Dsv41DenseRef_size ; +0x0608
    .hc_ffn_base:       resb Dsv41DenseRef_size ; +0x0630
    .gate_weight:       resb Dsv41DenseRef_size ; +0x0658
    .gate_bias:         resb Dsv41DenseRef_size ; +0x0680
    .gate_bias_vl:      resb Dsv41DenseRef_size ; +0x06A8
    .comp_norm:         resb Dsv41DenseRef_size ; +0x06D0
    .idx_k_norm:        resb Dsv41DenseRef_size ; +0x06F8
    .engram_q_weight:   resb Dsv41DenseRef_size ; +0x0720
    .engram_k_weight:   resb Dsv41DenseRef_size ; +0x0748
    ._pad1:             resb 144                ; +0x0770..+0x07FF
    ; 32 rate groups (32 * 256 = 0x2000, +0x0800..+0x27FF)
    .rate_groups:       resb DSV41_MAX_RATE_GROUPS * Dsv41RateGroup_size
endstruc                            ; 10240 bytes (0x2800)

; ============================================================================
; Dsv41Globals (512 bytes = 0x200) - embedding, final norm, lm_head, Engram
; ============================================================================
struc Dsv41Globals
    .embed_weight:          resb Dsv41DenseRef_size ; +0x000
    .embed_scales:          resb Dsv41DenseRef_size ; +0x028
    .embed_biases:          resb Dsv41DenseRef_size ; +0x050
    .final_norm:            resb Dsv41DenseRef_size ; +0x078
    .lm_head:               resb Dsv41StqLin_size   ; +0x0A0
    .engram_w0:             resb Dsv41DenseRef_size ; +0x0F0 (layer 1)
    .engram_s0:             resb Dsv41DenseRef_size ; +0x118 (layer 1)
    .engram_w1:             resb Dsv41DenseRef_size ; +0x140 (layer 14)
    .engram_s1:             resb Dsv41DenseRef_size ; +0x168 (layer 14)
    .globals_bytes:         resq 1                  ; +0x190
    .vision_skipped_bytes:  resq 1                  ; +0x198
    .mtp_skipped_bytes:     resq 1                  ; +0x1A0
    .embed_bits:            resd 1                  ; +0x1A8 (4)
    .embed_group_size:      resd 1                  ; +0x1AC (64)
    .vision_skipped_count:  resd 1                  ; +0x1B0
    .mtp_skipped_count:     resd 1                  ; +0x1B4
    .tile_order:            resd 1                  ; +0x1B8
    .globals_loaded:        resd 1                  ; +0x1BC
    .engram_loaded_mask:    resd 1                  ; +0x1C0 (bit0=L1, bit1=L14)
    .engram_file_idx0:      resw 1                  ; +0x1C4
    .engram_file_idx1:      resw 1                  ; +0x1C6
    ._pad:                  resb 56                 ; +0x1C8..0x1FF
endstruc                            ; 512 bytes (0x200)

; ============================================================================
; Dsv41DsparkIndex (0x7A00 bytes) - 3-stage DSpark MTP trunk + resident experts
; ============================================================================
struc Dsv41DsparkIndex
    .loaded_mtp_trunk_mask:  resd 1                  ; +0x000 bits 0..2
    .loaded_mtp_expert_mask: resd 1                  ; +0x004 bits 0..2
    .total_mtp_trunk_bytes:  resq 1                  ; +0x008
    .total_mtp_expert_bytes: resq 1                  ; +0x010
    .main_proj:              resb Dsv41StqLin_size   ; +0x018 (80 B)
    .main_norm:              resb Dsv41DenseRef_size ; +0x068 (40 B)
    .final_norm:             resb Dsv41DenseRef_size ; +0x090 (40 B)
    .markov_embed:           resb Dsv41DenseRef_size ; +0x0B8 (40 B)
    .markov_head:            resb Dsv41DenseRef_size ; +0x0E0 (40 B)
    .conf_proj:              resb Dsv41DenseRef_size ; +0x108 (40 B)
    .mtp_expert_gate_tr_va:  resq DSV41_N_MTP        ; +0x130 (24 B)
    .mtp_expert_up_tr_va:    resq DSV41_N_MTP        ; +0x148 (24 B)
    .mtp_expert_dn_tr_va:    resq DSV41_N_MTP        ; +0x160 (24 B)
    ._pad_ds:                resb 136                ; +0x178..+0x1FF
    .stages:                 resb DSV41_N_MTP * Dsv41Layer_size ; +0x200
endstruc                            ; 0x7A00 bytes

; ============================================================================
; Dsv41PackIndex (0x6BD00 bytes) - full catalog of a DeepSeek-V4.1 STQ pack
; ============================================================================
struc Dsv41PackIndex
    .globals:               resb Dsv41Globals_size  ; +0x000 (512 B)
    .loaded_trunk_mask:     resq 1                  ; +0x200
    .loaded_expert_mask:    resq 1                  ; +0x208
    .total_trunk_bytes:     resq 1                  ; +0x210
    .total_scale_bytes:     resq 1                  ; +0x218
    .total_trellis_bytes:   resq 1                  ; +0x220
    .trellis_spans_total:   resq 1                  ; +0x228
    .trellis_spans_4k:      resq 1                  ; +0x230
    .trellis_spans_16k:     resq 1                  ; +0x238
    .group_trellis_total:   resq 1                  ; +0x240
    .group_trellis_4k:      resq 1                  ; +0x248
    .group_trellis_16k:     resq 1                  ; +0x250
    .min_rec_bytes:         resd 1                  ; +0x258
    .max_rec_bytes:         resd 1                  ; +0x25C
    .n_pads_skipped:        resd 1                  ; +0x260
    .n_records_built:       resd 1                  ; +0x264
    .last_err:              resd 1                  ; +0x268
    ._pad:                  resb 148                ; +0x26C..+0x2FF
    .layers:                resb DSV41_N_LAYERS * Dsv41Layer_size ; +0x300
    .dspark:                resb Dsv41DsparkIndex_size            ; +0x64300
endstruc                            ; 0x6BD00 bytes

; ============================================================================
; EngramHash (1280 bytes = 0x500) - 4-gram hash tables for layers 1 and 14
; ============================================================================
struc EngramHash
    .n_layers:          resd 1      ; +0x000 (2)
    .max_ngram:         resd 1      ; +0x004 (4)
    .heads:             resd 1      ; +0x008 (8)
    .pad:               resd 1      ; +0x00C compressed pad token id
    .mult:              resq 8      ; +0x010 [2][4] odd multipliers
    .primes:            resq 48     ; +0x050 [2][24] prime bucket sizes
    .recip:             resq 48     ; +0x1D0 [2][24] floor((1<<(64+s))/p)
    .offsets:           resq 48     ; +0x350 [2][24] cumulative bucket offsets
    .rshift:            resb 48     ; +0x4D0 [2][24] clz-derived shift
endstruc                            ; 1280 bytes (0x500)

; ============================================================================
; EngramRowCache (128 bytes = 0x80) - 8-way set-associative host row cache
; ============================================================================
struc EngramRowCache
    .keys:              resq 1      ; +0x00 u32[cap_rows] (EMPTY=0xFFFFFFFF)
    .ages:              resq 1      ; +0x08 u32[cap_rows] ((freq<<24)|tick)
    .w:                 resq 1      ; +0x10 u8[cap_rows * wl]
    .s:                 resq 1      ; +0x18 u8[cap_rows * sl]
    .filter:            resq 1      ; +0x20 u64[2 * filter_gen_words]
    .filter_mask:       resq 1      ; +0x28 gen_bits - 1
    .filter_gen_words:  resq 1      ; +0x30 u64 words per generation
    .filter_bits_set:   resq 1      ; +0x38 set bits in active generation
    .hits:              resq 1      ; +0x40
    .misses:            resq 1      ; +0x48
    .evictions:         resq 1      ; +0x50
    .admit_rejects:     resq 1      ; +0x58
    .nsets:             resd 1      ; +0x60 power-of-two set count
    .nsets_mask:        resd 1      ; +0x64 nsets - 1
    .wl:                resd 1      ; +0x68 weight bytes per row (256)
    .sl:                resd 1      ; +0x6C scale bytes per row (8)
    .tick:              resd 1      ; +0x70 wrapping 24-bit tick
    .active_gen:        resd 1      ; +0x74 0 or 1
    .cap_rows:          resq 1      ; +0x78 nsets * 8
endstruc                            ; 128 bytes (0x80)

; ============================================================================
; EngramTable (256 bytes = 0x100) - SSD shard reader handle and ring state
; ============================================================================
struc EngramTable
    .fd:                resd 1      ; +0x00 open file descriptor (-1 if closed)
    .odirect:           resd 1      ; +0x04 1 if O_DIRECT active
    .rows:              resq 1      ; +0x08 total rows in table
    .w_off:             resq 1      ; +0x10 file offset of embed.weight
    .s_off:             resq 1      ; +0x18 file offset of embed.scale
    .w_row:             resd 1      ; +0x20 bytes per weight row (256)
    .sdim:              resd 1      ; +0x24 bytes per scale row (8)
    .cache:             resq 1      ; +0x28 optional EngramRowCache*
    .bounce_buf:        resq 1      ; +0x30 4 KiB-aligned mmap bounce buffer
    .bounce_sz:         resq 1      ; +0x38 bounce buffer size
    .ssd_reads:         resq 1      ; +0x40 total SSD read ops submitted
    .ssd_bytes:         resq 1      ; +0x48 total SSD bytes read (aligned)
    .uring_active:      resd 1      ; +0x50 1 if io_uring active, 0 if pread64
    .uring_fd:          resd 1      ; +0x54
    .uring_sq_entries:  resd 1      ; +0x58
    .uring_cq_entries:  resd 1      ; +0x5C
    .uring_sq_ring:     resq 1      ; +0x60
    .uring_sq_ring_sz:  resq 1      ; +0x68
    .uring_cq_ring:     resq 1      ; +0x70
    .uring_cq_ring_sz:  resq 1      ; +0x78
    .uring_sqes:        resq 1      ; +0x80
    .uring_sqes_sz:     resq 1      ; +0x88
    .uring_sq_head:     resq 1      ; +0x90
    .uring_sq_tail:     resq 1      ; +0x98
    .uring_sq_mask:     resd 1      ; +0xA0
    .uring_cq_mask:     resd 1      ; +0xA4
    .uring_sq_array:    resq 1      ; +0xA8
    .uring_cq_head:     resq 1      ; +0xB0
    .uring_cq_tail:     resq 1      ; +0xB8
    .uring_cqes:        resq 1      ; +0xC0
    .file_size:         resq 1      ; +0xC8
    ._pad:              resb 48     ; +0xD0..0xFF
endstruc                            ; 256 bytes (0x100)

; ============================================================================
; EngramTableCfg (64 bytes = 0x40) - configuration passed to engram_table_open
; ============================================================================
struc EngramTableCfg
    .path:              resq 1      ; +0x00 NUL-terminated path to engram shard
    .rows:              resq 1      ; +0x08 number of rows in table
    .w_off:             resq 1      ; +0x10 file offset of embed.weight
    .s_off:             resq 1      ; +0x18 file offset of embed.scale
    .cache:             resq 1      ; +0x20 optional EngramRowCache* (may be NULL)
    .w_row:             resd 1      ; +0x28 weight bytes per row (256)
    .sdim:              resd 1      ; +0x2C scale bytes per row (8)
    .use_uring:         resd 1      ; +0x30 1 = try io_uring, 0 = pread64
    .use_odirect:       resd 1      ; +0x34 1 = try O_DIRECT, 0 = buffered
    ._pad:              resq 1      ; +0x38
endstruc                            ; 64 bytes (0x40)

; --- Loader config flags ---
%define DSV41_LOAD_QUIET            1
%define DSV41_LOAD_ALLOW_PARTIAL    2
%define DSV41_LOAD_NO_MTP           4

; --- Multi-bucket size-class streaming constants ---
%define DSV41_N_SIZE_CLASSES        8
%define DSV41_N_BUCKETS             16          ; 0..7 = Card 0 (or 1-GPU all), 8..15 = Card 1 (--pp2)
%define DSV41_PP2_SPLIT_LAYER       30          ; Default --pp2 split (L30..39 100% VRAM-resident on Card 1; --pp2-split 20..37)
%define DSV41_BUCKET_CEIL_0         6635520     ; 6.328 MiB (sum_n=72,  3100 recs)
%define DSV41_BUCKET_CEIL_1         7004160     ; 6.680 MiB (sum_n=76,  3986 recs)
%define DSV41_BUCKET_CEIL_2         7372800     ; 7.031 MiB (sum_n=80,   107 recs)
%define DSV41_BUCKET_CEIL_3         7741440     ; 7.383 MiB (sum_n=84,  1983 recs)
%define DSV41_BUCKET_CEIL_4         8110080     ; 7.734 MiB (sum_n=88,  3477 recs)
%define DSV41_BUCKET_CEIL_5         8847360     ; 8.438 MiB (sum_n=92..96, 1841 recs)
%define DSV41_BUCKET_CEIL_6         10321920    ; 9.844 MiB (sum_n=104..112, 566 recs)
; Bucket 7: > 10321920                          ; 12.656 MiB (sum_n=144, 300 recs)
%define DSV41_BUCKET_MIN_SLOTS      16
%define DSV41_BUCKET_NONE           0xFF
%define DSV41_DEFAULT_WARM_PCT      99

; ============================================================================
; Dsv41LoadCfg (96 bytes = 0x60)
; ============================================================================
struc Dsv41LoadCfg
    .pack_dir:          resq 1      ; +0x00 NUL-terminated pack directory path
    .ws_mode:           resd 1      ; +0x08 0=auto, 1=RAM->VRAM, 2=SSD->RAM->VRAM, 3=SSD->Unified
    .is_unified:        resd 1      ; +0x0C 1=gfx1151 APU, 0=gfx1201 discrete
    .pool_a_bytes:      resq 1      ; +0x10 Pool A VRAM budget (0=default)
    .pool_b_bytes:      resq 1      ; +0x18 Pool B Host/Unified budget (0=default)
    .promote_thresh:    resd 1      ; +0x20 LFU threshold (0=default 2)
    .use_uring:         resd 1      ; +0x24 1=try io_uring, 0=pread64
    .use_odirect:       resd 1      ; +0x28 1=try O_DIRECT, 0=buffered
    .engram_cache_rows: resd 1      ; +0x2C RowCache rows per table (0=default 16384)
    .copy_ctx:          resq 1      ; +0x30 optional H2D copy backend context
    .copy_submit:       resq 1      ; +0x38 optional copy_submit callback
    .copy_done:         resq 1      ; +0x40 optional copy_done callback
    .copy_flush:        resq 1      ; +0x48 optional copy_flush callback
    .flags:             resd 1      ; +0x50 DSV41_LOAD_*
    .warm_cache:        resd 1      ; +0x54 0=auto (on unless PLASM_DSV41_NO_WARM=1), 1=on, -1=off
    .warm_pct:          resd 1      ; +0x58 0=default 95, else 1..100
    ._pad_end:          resd 1      ; +0x5C
    ; Appended 2-GPU pipeline split (--pp2) configuration
    .pp2:               resd 1      ; +0x60 1 = 2-GPU Layer-20 pipeline split
    .split_layer:       resd 1      ; +0x64 split layer (default 20)
    .pool_a1_bytes:     resq 1      ; +0x68 Card 1 Pool A VRAM budget (bytes)
    .copy_ctx_c1:       resq 1      ; +0x70 Card 1 WsKfdCopy*
    ._pad_pp2:          resq 1      ; +0x78
endstruc                            ; 128 bytes (0x80)

; ============================================================================
; Dsv41Pp2L20 (320 bytes = 0x140) - Card 0 replica of Layer 20 CED compressor
; ============================================================================
struc Dsv41Pp2L20
    .comp_wkv:          resb Dsv41StqLin_size   ; +0x000 (80 B)
    .idx_wk:            resb Dsv41StqLin_size   ; +0x050 (80 B)
    .attn_norm:         resb Dsv41DenseRef_size ; +0x0A0 (40 B)
    .hc_attn_fn:        resb Dsv41DenseRef_size ; +0x0C8 (40 B)
    .hc_attn_scale:     resb Dsv41DenseRef_size ; +0x0F0 (40 B)
    .hc_attn_base:      resb Dsv41DenseRef_size ; +0x118 (40 B)
endstruc                                        ; 320 bytes (0x140)

; ============================================================================
; Dsv41Weights (49280 bytes = 0xC080)
; ============================================================================
struc Dsv41Weights
    .idx:                   resq 1  ; +0x000 mmap'd Dsv41PackIndex*
    .ws_meta_mem:           resq 1  ; +0x008 mmap'd WsEngine metadata arena
    .ws_meta_bytes:         resq 1  ; +0x010
    .ptr_table_gpu:         resq 1  ; +0x018 GPU VA of u64[15360] live expert ptr table
    .resident_globals_va:   resq 1  ; +0x020
    .resident_globals_bytes:resq 1  ; +0x028
    .resident_trunk_va:     resq 1  ; +0x030
    .resident_trunk_bytes:  resq 1  ; +0x038
    .resident_scales_va:    resq 1  ; +0x040
    .resident_scales_bytes: resq 1  ; +0x048
    .pool_a_va:             resq 1  ; +0x050
    .pool_a_bytes:          resq 1  ; +0x058
    .pool_b_va:             resq 1  ; +0x060
    .pool_b_bytes:          resq 1  ; +0x068
    .slot_bytes:            resq 1  ; +0x070 max active bucket slot stride
    .load_time_ns:          resq 1  ; +0x078
    .engram_cache_mem0:     resq 1  ; +0x080
    .engram_cache_sz0:      resq 1  ; +0x088
    .engram_cache_mem1:     resq 1  ; +0x090
    .engram_cache_sz1:      resq 1  ; +0x098
    .pool_a_slots:          resd 1  ; +0x0A0 total Pool A slots across buckets
    .pool_b_slots:          resd 1  ; +0x0A4 total Pool B slots across buckets
    .ws_mode:               resd 1  ; +0x0A8
    .is_unified:            resd 1  ; +0x0AC
    .n_trunk_loaded:        resd 1  ; +0x0B0
    .n_expert_loaded:       resd 1  ; +0x0B4
    .n_records_loaded:      resd 1  ; +0x0B8
    .ws_active:             resd 1  ; +0x0BC
    .engram_open_mask:      resd 1  ; +0x0C0 bit0=L1, bit1=L14
    .odirect_active:        resd 1  ; +0x0C4
    .globals_loaded:        resd 1  ; +0x0C8
    .last_err:              resd 1  ; +0x0CC
    .layer_fds:             resd DSV41_N_LAYERS ; +0x0D0..+0x16F (160 B)
    ._pad0:                 resq 2              ; +0x170..+0x17F (16 B)
    .ws:                    resb WsEngine_size       ; +0x180..+0x34F (464 B) aggregate stats/mode mirror
    .engram_tab0:           resb EngramTable_size    ; +0x350..+0x44F (256 B)
    .engram_tab1:           resb EngramTable_size    ; +0x450..+0x54F (256 B)
    .engram_cache0:         resb EngramRowCache_size ; +0x550..+0x5CF (128 B)
    .engram_cache1:         resb EngramRowCache_size ; +0x5D0..+0x64F (128 B)
    .bucket_active_mask:    resd 1                   ; +0x650 bitmask of active size buckets (bits 0..2)
    .load_flags:            resd 1                   ; +0x654 copy of Dsv41LoadCfg.flags
    .warm_slots_loaded:     resd 1                   ; +0x658 Pool B slots pre-warmed at startup
    .warm_vram_loaded:      resd 1                   ; +0x65C Pool A VRAM slots pre-warmed at startup
    .warm_bytes_loaded:     resq 1                   ; +0x660 bytes read during pre-warm
    .warm_time_ns:          resq 1                   ; +0x668 pre-warm elapsed ns
    .bucket_slot_bytes:     resq DSV41_N_BUCKETS     ; +0x670..+0x687 (24 B)
    .bucket_pool_a_va:      resq DSV41_N_BUCKETS     ; +0x688..+0x69F (24 B)
    .bucket_pool_b_va:      resq DSV41_N_BUCKETS     ; +0x6A0..+0x6B7 (24 B)
    .bucket_pool_a_bytes:   resq DSV41_N_BUCKETS     ; +0x6B8..+0x6CF (24 B)
    .bucket_pool_b_bytes:   resq DSV41_N_BUCKETS     ; +0x6D0..+0x6E7 (24 B)
    .bucket_n_recs:         resd DSV41_N_BUCKETS     ; +0x6E8..+0x6F3 (12 B)
    .bucket_pool_a_slots:   resd DSV41_N_BUCKETS     ; +0x6F4..+0x6FF (12 B)
    .bucket_pool_b_slots:   resd DSV41_N_BUCKETS     ; +0x700..+0x70B (12 B)
    ._pad_b:                resd 1                   ; +0x70C..+0x70F (4 B)
    .ws_buckets:            resb DSV41_N_BUCKETS * WsEngine_size ; +0x710..+0xC7F (1392 B)
    .rec_bucket:            resb DSV41_TOTAL_RECS    ; +0xC80..+0x487F (15360 B)
    .rec_local_id:          resw DSV41_TOTAL_RECS    ; +0x4880..+0xC07F (30720 B)
    ; Appended DSpark MTP resident weight state (zero offset changes above)
    .resident_mtp_trunk_va:     resq 1
    .resident_mtp_trunk_bytes:  resq 1
    .resident_mtp_experts_va:   resq 1
    .resident_mtp_experts_bytes:resq 1
    .mtp_loaded:                resd 1
    ._pad_mtp:                  resd 1
    ; Appended 2-GPU --pp2 Card 1 resident weights + Card 0 L20 CED replica
    .pp2:                       resd 1
    .split_layer:               resd 1
    .resident_trunk_c1_va:      resq 1
    .resident_trunk_c1_bytes:   resq 1
    .resident_scales_c1_va:     resq 1
    .resident_scales_c1_bytes:  resq 1
    .resident_pp2_l20_va:       resq 1
    .resident_pp2_l20_bytes:    resq 1
    .pool_a1_va:                resq 1
    .pool_a1_bytes:             resq 1
    .pool_a1_slots:             resd 1
    ._pad_pp2_w:                resd 1
    .pp2_l20:                   resb Dsv41Pp2L20_size
endstruc

%endif
