; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/dsv41_engine.inc
; Shared Engine Config & Runtime Context Layout for dsv41_forward.asm and
; dsv41_main.asm (gfx1201 + gfx1151, zero libc).
; ============================================================================

%ifndef DSV41_ENGINE_INC
%define DSV41_ENGINE_INC

%include "dsv41_consts.inc"

%define DSV41_DEFAULT_MAX_SEQ       4096
%define DSV41_KARG_SLOTS            2048
%define DSV41_KARG_STRIDE           256
%define DSV41_WIN_RING_CAP          512
%define DSV41_DEFAULT_PF_CHUNK      256
%define DSV41_MAX_PF_CHUNK          64
%define DSV41_WIDE_PF_CHUNK         384
%define DSV41_HEAD_SCREEN_H         64
%define DSV41_HEAD_CHUNKS           (DSV41_VOCAB / 128)
%define DSV41_HEAD_W2BIT_BYTES      (((DSV41_HEAD_CHUNKS * (DSV41_HIDDEN / 128) * 4352) + 4095) & ~4095)
%define DSV41_ATTN_SCALE_F32        0x3D3504F3  ; 1.0 / sqrt(512.0)
%define DSV41_IDX_WSCALE_F32        0x3C800000  ; 1.0 / (sqrt(128)*sqrt(32)) = 0.015625f

; --- Engine error codes ---
%define DSV41_ENG_ERR_PARAM         -201
%define DSV41_ENG_ERR_KFD           -202
%define DSV41_ENG_ERR_COPY          -203
%define DSV41_ENG_ERR_WEIGHTS       -204
%define DSV41_ENG_ERR_MMAP          -205
%define DSV41_ENG_ERR_ENGRAM        -206
%define DSV41_ENG_ERR_DISPATCH      -207
%define DSV41_ENG_ERR_SEQ           -208

; ============================================================================
; Dsv41InitCfg (80 bytes = 0x50)
; ============================================================================
struc Dsv41InitCfg
    .pack_dir:          resq 1      ; +0x00 NUL-terminated pack directory path
    .ws_mode:           resd 1      ; +0x08 WS_MODE_* (0 = auto)
    .is_unified:        resd 1      ; +0x0C 1 = gfx1151 APU, 0 = gfx1201 discrete
    .pool_a_bytes:      resq 1      ; +0x10 Pool A VRAM budget (0 = default)
    .pool_b_bytes:      resq 1      ; +0x18 Pool B RAM/Unified budget (0 = default)
    .promote_thresh:    resd 1      ; +0x20 LFU threshold (0 = default 2)
    .use_odirect:       resd 1      ; +0x24 1 = O_DIRECT, 0 = buffered
    .max_seq:           resd 1      ; +0x28 max context length (0 = default 4096)
    .no_engram:         resd 1      ; +0x2C 1 = disable Engram even if shards present
    .debug_stats:       resd 1      ; +0x30 1 = print layer norms + top-5 logits
    .engram_cache_rows: resd 1      ; +0x34 RowCache rows/table (0 = default 16384)
    .no_head_screen:    resd 1      ; +0x38 1 = disable 2-bit lm_head screen
    .pf_chunk:          resd 1      ; +0x3C batched prefill chunk (0=64, 1=serial)
    .smoke_layers:      resd 1      ; +0x40 0 = all 40 layers, >0 = partial smoke N
    ._pad0:             resd 1      ; +0x44
    ._pad1:             resq 1      ; +0x48
    ; Appended DSpark MTP config fields (zero offset changes above)
    .no_mtp:            resd 1      ; +0x50 1 = disable DSpark MTP even if shards present
    .mtp_max_draft:     resd 1      ; +0x54 0 = default 5, else 1..5
    .mtp_fixed_r:       resd 1      ; +0x58 0 = adaptive confidence R, else fixed R in 1..6
    .no_ced:            resd 1      ; +0x5C 1 = disable CED split at Layer 20 (full L20..39)
    .pf_fp16:           resd 1      ; +0x60 1 = force FP16 WMMA prefill (disable INT8 prefill)
    .pp2:               resd 1      ; +0x64 1 = 2-GPU Layer-20 pipeline split
    .split_layer:       resd 1      ; +0x68 split layer (default 20)
    ._pad2:             resd 1      ; +0x6C
    .pool_a1_bytes:     resq 1      ; +0x70 Card 1 Pool A VRAM budget (bytes)
    ._pad3:             resq 1      ; +0x78
endstruc                            ; 128 bytes

; ============================================================================
; Dsv41Ctx - Complete zero-libc runtime state for DeepSeek-V4.1-Flash
; ============================================================================
struc Dsv41Ctx
    ; Embedded weights + streaming engine
    .weights:               resb Dsv41Weights_size
    ; Dedicated async copy queue for Mode 1/2 (128 B)
    .kfd_copy:              resb 128
    ; Engram 4-gram hash tables (1280 B)
    .engram_hash:           resb EngramHash_size

    ; Host scalar state
    .kfd_copy_active:       resd 1
    .is_unified:            resd 1
    .max_seq:               resd 1
    .max_comp2:             resd 1
    .engram_active_mask:    resd 1
    .debug_stats:           resd 1
    .cand_active:           resd 1
    .karg_cursor:           resd 1
    .has_prev_pins:         resd 1
    .last_err:              resd 1
    .n_layers:              resd 1
    .head_screen_active:    resd 1
    .pf_chunk:              resd 1
    .pf_prev_pin_cnt:       resd 1
    .head_build_ns:         resq 1
    .prev_rec_ids:          resd 6
    .engram_row_ids:        resd 48                 ; 2 modules x 24 cols
    .pf_prev_rec_ids:       resd DSV41_N_EXPERTS    ; deferred unpin for prefill wave
    .pf_cand_active:        resb DSV41_MAX_PF_CHUNK ; per-token L20 cand flag

    ; Host mmap pointers
    .token_map:             resq 1                  ; u32[129280]
    .token_map_sz:          resq 1
    .hist_buf:              resq 1                  ; u32[max_seq]
    .hist_buf_sz:           resq 1
    .expert_grp_tbl:        resq 1                  ; u8[40 * 384]
    .expert_grp_sz:         resq 1
    .pf_engram_rows:        resq 1                  ; u32[pf_chunk * 48] + [pf_chunk * 24]
    .pf_engram_rows_sz:     resq 1

    ; Total GPU bytes allocated by engine (weights + KV + scratch + kernels)
    .ctx_gpu_bytes:         resq 1
    .code_va:               resq 1
    .kv_arena_va:           resq 1
    .act_arena_va:          resq 1
    .gtt_hs_va:             resq 1
    .norms_f32_va:          resq 1
    .head_w2bit_va:         resq 1                  ; 167.7 MiB 2-bit lm_head shadow
    .pf_act_arena_va:       resq 1                  ; Batched prefill scratch arena
    .pf_gtt_hs_va:          resq 1                  ; Batched prefill GTT handshake

    ; GPU kernel descriptor VAs (29 kernels)
    .k_embed:               resq 1
    .k_hc_pre:              resq 1
    .k_hc_post:             resq 1
    .k_gate_logits:         resq 1
    .k_router_top6:         resq 1
    .k_engram_deq:          resq 1
    .k_engram_apply:        resq 1
    .k_swiglu_add:          resq 1
    .k_rms_argmax:          resq 1
    .k_qk_rope:             resq 1
    .k_idx_score:           resq 1
    .k_csa_attn:            resq 1
    .k_spec1:               resq 1
    .k_spec1_n64_fast:      resq 1
    .k_spec1_fast:          resq 1
    .k_split_reduce:        resq 1
    .k_moe_gu:              resq 1
    .k_moe_dn:              resq 1
    .k_stream_copy:         resq 1
    .k_build_head_2bit:     resq 1
    .k_head_screen_2bit:    resq 1
    .k_head_pick_toph:      resq 1
    .k_head_verify_n96:     resq 1
    .k_pf_had128:           resq 1
    .k_pf_spec1_n64_wmma:   resq 1
    .k_pf_spec1_wmma:       resq 1
    .k_pf_moe_gu:           resq 1
    .k_pf_moe_dn:           resq 1
    .k_pf_glue:             resq 1

    ; Constant table GPU VAs
    .pair1_table_va:        resq 1
    .freqs_plain_va:        resq 1
    .freqs_yarn_va:         resq 1

    ; Widened F32 attention/compressor/indexer norm VAs
    .q_norm_f32_va:         resq 1                  ; [40, 1280] f32
    .kv_norm_f32_va:        resq 1                  ; [40, 512] f32
    .comp_norm_f32_va:      resq 1                  ; [4, 512] f32
    .idx_k_norm_f32_va:     resq 1                  ; [4, 128] f32

    ; KV & Indexer cache GPU VAs
    .win_ring_va:           resq 1                  ; [40, 512, 512] bf16
    .comp_kv_va:            resq 4                  ; [2, 8, 14, 20]
    .idx_k_va:              resq 4                  ; [2, 8, 14, 20]
    .pend_kv_va:            resq 3                  ; [2, 8, 14]
    .pend_gate_va:          resq 3                  ; [2, 8, 14]
    .scores_va:             resq 1
    .bmax_va:               resq 1
    .cand_blocks_va:        resq 1
    .topk_idx_va:           resq 1

    ; Activation scratch GPU VAs (decode)
    .x_hc_va:               resq 1                  ; f32[4, 5120]
    .cpre_a_va:             resq 1                  ; f32[4]
    .cpre_b_va:             resq 1                  ; f32[4]
    .hc_post_va:            resq 1                  ; f32[4]
    .hc_comb_va:            resq 1                  ; f32[4, 4]
    .h_norm_va:             resq 1                  ; f32[5120]
    .qr_buf_va:             resq 1                  ; f32[1280]
    .q_buf_va:              resq 1                  ; f32[64, 512]
    .kv_in_va:              resq 1                  ; f32[512]
    .comp_kv_in_va:         resq 1                  ; f32[512]
    .comp_gate_in_va:       resq 1                  ; f32[512]
    .latent_out_va:         resq 1                  ; f32[512]
    .idx_q_buf_va:          resq 1                  ; f32[32, 128]
    .idx_k_in_va:           resq 1                  ; f32[128]
    .idx_w_buf_va:          resq 1                  ; f32[32]
    .attn_out_va:           resq 1                  ; f32[64, 512]
    .wo_mid_va:             resq 1                  ; f32[8192]
    .sublayer_out_va:       resq 1                  ; f32[5120]
    .router_logits_va:      resq 1                  ; f32[384]
    .moe_mid_va:            resq 1                  ; f32[6, 2304]
    .shexp_gate_va:         resq 1                  ; f32[2304]
    .shexp_up_va:           resq 1                  ; f32[2304]
    .shexp_out_va:          resq 1                  ; f32[5120]
    .engram_f32_va:         resq 1                  ; f32[6144]
    .engram_kv_va:          resq 1                  ; f32[25600]
    .logits_buf_va:         resq 1                  ; f32[129280]
    .argmax_pval_va:        resq 1                  ; f32[256]
    .argmax_pidx_va:        resq 1                  ; u32[256]
    .split_buf_va:          resq 1                  ; f32[8, 5120] = 160 KiB
    .head_part_val_va:      resq 1                  ; f32[1010]
    .head_part_idx_va:      resq 1                  ; u32[1010]
    .head_hot_chunks_va:    resq 1                  ; u32[64]
    .head_vfy_val_va:       resq 1                  ; f32[64]
    .head_vfy_idx_va:       resq 1                  ; u32[64]

    ; Coherent GTT handshake GPU VAs (decode + karg ring)
    .karg_ring_va:          resq 1                  ; 2048 x 256 B
    .gate_ptrs_va:          resq 1                  ; u64[64]
    .up_ptrs_va:            resq 1                  ; u64[64]
    .dn_ptrs_va:            resq 1                  ; u64[64]
    .gate_suh_ptrs_va:      resq 1                  ; u64[64]
    .gate_svh_ptrs_va:      resq 1                  ; u64[64]
    .up_suh_ptrs_va:        resq 1                  ; u64[64]
    .up_svh_ptrs_va:        resq 1                  ; u64[64]
    .dn_suh_ptrs_va:        resq 1                  ; u64[64]
    .dn_svh_ptrs_va:        resq 1                  ; u64[64]
    .gate_n_va:             resq 1                  ; u32[64]
    .up_n_va:               resq 1                  ; u32[64]
    .dn_n_va:               resq 1                  ; u32[64]
    .topk_ids_va:           resq 1                  ; u32[6]
    .topk_w_va:             resq 1                  ; f32[6]
    .uniq_ids_va:           resq 1                  ; u32[64]
    .uniq_mask_va:          resq 1                  ; u32[64]
    .uniq_slots_va:         resq 1                  ; u32[64]
    .argmax_id_va:          resq 1                  ; u32[1]
    .argmax_val_va:         resq 1                  ; f32[1]
    .engram_raw_w_va:       resq 1                  ; u8[6144]
    .engram_raw_s_va:       resq 1                  ; u8[192]

    ; Batched prefill GPU activation scratch VAs (allocated when pf_chunk > 1)
    .pf_x_hc_va:            resq 1                  ; f32[B, 4, 5120]
    .pf_cpre_a_va:          resq 1                  ; f32[B, 4]
    .pf_cpre_b_va:          resq 1                  ; f32[B, 4]
    .pf_hc_post_va:         resq 1                  ; f32[B, 4]
    .pf_hc_comb_va:         resq 1                  ; f32[B, 16]
    .pf_h_norm_va:          resq 1                  ; f32[B, 5120]
    .pf_xh_fp16_va:         resq 1                  ; fp16[8, B, 4096]
    .pf_qr_buf_va:          resq 1                  ; f32[B, 1280]
    .pf_q_buf_va:           resq 1                  ; f32[B, 64, 512]
    .pf_kv_in_va:           resq 1                  ; f32[B, 512]
    .pf_comp_kv_in_va:      resq 1                  ; f32[B, 512]
    .pf_comp_gate_in_va:    resq 1                  ; f32[B, 512]
    .pf_latent_out_va:      resq 1                  ; f32[B, 512]
    .pf_idx_q_buf_va:       resq 1                  ; f32[B, 32, 128]
    .pf_idx_k_in_va:        resq 1                  ; f32[B, 128]
    .pf_idx_w_buf_va:       resq 1                  ; f32[B, 32]
    .pf_attn_out_va:        resq 1                  ; f32[8, B, 4096]
    .pf_wo_mid_va:          resq 1                  ; f32[B, 8192]
    .pf_sublayer_out_va:    resq 1                  ; f32[B, 5120]
    .pf_router_logits_va:   resq 1                  ; f32[B, 384]
    .pf_moe_mid_va:         resq 1                  ; f32[B, 6, 2304]
    .pf_dn_slot_va:         resq 1                  ; f32[B, 6, 5120]
    .pf_shexp_gate_va:      resq 1                  ; f32[B, 2304]
    .pf_shexp_up_va:        resq 1                  ; f32[B, 2304]
    .pf_shexp_out_va:       resq 1                  ; f32[B, 5120]
    .pf_engram_f32_va:      resq 1                  ; f32[B, 6144]
    .pf_engram_kv_va:       resq 1                  ; f32[B, 25600]
    .pf_split_buf_va:       resq 1                  ; f32[4, B, 5120]
    .pf_topk_idx_va:        resq 1                  ; i32[B, 512]
    .pf_cand_blocks_va:     resq 1                  ; i32[B, 2048]

    ; Batched prefill coherent GTT handshake VAs
    .pf_tok_ids_va:         resq 1                  ; u32[B]
    .pf_topk_ids_va:        resq 1                  ; u32[B, 6]
    .pf_topk_w_va:          resq 1                  ; f32[B, 6]
    .pf_engram_raw_w_va:    resq 1                  ; u8[B * 6144]
    .pf_engram_raw_s_va:    resq 1                  ; u8[B * 192]
    .pf_gate_ptrs_va:       resq 1                  ; u64[384]
    .pf_up_ptrs_va:         resq 1                  ; u64[384]
    .pf_dn_ptrs_va:         resq 1                  ; u64[384]
    .pf_gate_suh_ptrs_va:   resq 1                  ; u64[384]
    .pf_gate_svh_ptrs_va:   resq 1                  ; u64[384]
    .pf_up_suh_ptrs_va:     resq 1                  ; u64[384]
    .pf_up_svh_ptrs_va:     resq 1                  ; u64[384]
    .pf_dn_suh_ptrs_va:     resq 1                  ; u64[384]
    .pf_dn_svh_ptrs_va:     resq 1                  ; u64[384]
    .pf_gate_n_va:          resq 1                  ; u32[384]
    .pf_up_n_va:            resq 1                  ; u32[384]
    .pf_dn_n_va:            resq 1                  ; u32[384]
    .pf_uniq_cnt_va:        resq 1                  ; u32[384]
    .pf_uniq_off_va:        resq 1                  ; u32[384]
    .pf_tok_list_va:        resq 1                  ; u32[B * 6]
    .pf_slot_list_va:       resq 1                  ; u32[B * 6]

    ; ========================================================================
    ; Appended DSpark 3-Stage MTP State & Scratch (zero offset changes above)
    ; ========================================================================
    ; New DSpark GPU kernel descriptor VAs (3 kernels)
    .k_dspark_attn:         resq 1
    .k_dspark_markov:       resq 1
    .k_dspark_glue:         resq 1

    ; DSpark host runtime state & metrics
    .ds_active:             resd 1                  ; 1 if resident DSpark active
    .ds_max_draft:          resd 1                  ; 1..5 (default 5)
    .ds_fixed_r:            resd 1                  ; 0 = adaptive, else 1..6
    .ds_win_start:          resd 1                  ; earliest committed pos in ds_win_ring
    .ds_rounds:             resq 1                  ; total verify rounds
    .ds_drafted:            resq 1                  ; total draft tokens verified
    .ds_accepted:           resq 1                  ; total draft tokens accepted
    .ds_draft_ns:           resq 1                  ; cumulative draft time (ns)
    .ds_verify_ns:          resq 1                  ; cumulative verify time (ns)
    .ds_ema_plain_ms:       resq 1                  ; f64 EMA plain 1-row step ms
    .ds_ema_step_ms:        resq 1                  ; f64 EMA marginal extra-row ms
    .ds_ema_draft_ms:       resq 1                  ; f64 EMA draft ms

    ; DSpark GPU arenas
    .ds_arena_va:           resq 1                  ; Device/GTT_CACHED arena (~14 MiB)
    .ds_arena_bytes:        resq 1
    .ds_gtt_hs_va:          resq 1                  ; Coherent GTT handshake (~128 KiB)

    ; DSpark stage KV rings & widened F32 norms
    .ds_win_ring_va:        resq DSV41_N_MTP        ; 3 x bf16[512, 512]
    .ds_q_norm_f32_va:      resq 1                  ; f32[3, 1280]
    .ds_kv_norm_f32_va:     resq 1                  ; f32[3, 512]
    .ds_main_norm_f32_va:   resq 1                  ; f32[5120]
    .ds_final_norm_f32_va:  resq 1                  ; f32[5120]
    .ds_conf_f32_va:        resq 1                  ; f32[5376]

    ; DSpark draft + target commit buffers
    .ds_targets_va:         resq 1                  ; f32[8, 15360] (L37, L38, L39 means)
    .ds_main_x_va:          resq 1                  ; f32[8, 5120]
    .ds_blk_kv_va:          resq 1                  ; bf16[8, 512]
    .ds_hout_va:            resq 1                  ; f32[8, 5120]
    .ds_logits_va:          resq 1                  ; f32[5, 129280] (2.59 MiB)
    .ds_mk_pval_va:         resq 1                  ; f32[1024]
    .ds_mk_pidx_va:         resq 1                  ; u32[1024]

    ; Saved ratio-2 comp_kv_in / comp_gate_in for exact verify rollback (3 x f32[8, 512])
    .ds_vfy_comp_kv_va:     resq 3
    .ds_vfy_comp_gate_va:   resq 3

    ; Batched verify / draft activation scratch (B <= 8, independent of pf_act_arena)
    .ds_vfy_x_hc_va:        resq 1                  ; f32[8, 4, 5120]
    .ds_vfy_cpre_a_va:      resq 1                  ; f32[8, 4]
    .ds_vfy_cpre_b_va:      resq 1                  ; f32[8, 4]
    .ds_vfy_hc_post_va:     resq 1                  ; f32[8, 4]
    .ds_vfy_hc_comb_va:     resq 1                  ; f32[8, 16]
    .ds_vfy_h_norm_va:      resq 1                  ; f32[8, 5120]
    .ds_vfy_qr_buf_va:      resq 1                  ; f32[8, 1280]
    .ds_vfy_q_buf_va:       resq 1                  ; f32[8, 64, 512]
    .ds_vfy_kv_in_va:       resq 1                  ; f32[8, 512]
    .ds_vfy_comp_kv_in_va:  resq 1                  ; f32[8, 512]
    .ds_vfy_comp_gate_in_va:resq 1                  ; f32[8, 512]
    .ds_vfy_latent_out_va:  resq 1                  ; f32[8, 512]
    .ds_vfy_idx_q_buf_va:   resq 1                  ; f32[8, 32, 128]
    .ds_vfy_idx_k_in_va:    resq 1                  ; f32[8, 128]
    .ds_vfy_idx_w_buf_va:   resq 1                  ; f32[8, 32]
    .ds_vfy_attn_out_va:    resq 1                  ; f32[8, 8, 4096]
    .ds_vfy_wo_mid_va:      resq 1                  ; f32[8, 8192]
    .ds_vfy_sublayer_out_va:resq 1                  ; f32[8, 5120]
    .ds_vfy_router_logits_va:resq 1                 ; f32[8, 384]
    .ds_vfy_moe_mid_va:     resq 1                  ; f32[8, 6, 2304]
    .ds_vfy_shexp_gate_va:  resq 1                  ; f32[8, 2304]
    .ds_vfy_shexp_up_va:    resq 1                  ; f32[8, 2304]
    .ds_vfy_shexp_out_va:   resq 1                  ; f32[8, 5120]
    .ds_vfy_engram_f32_va:  resq 1                  ; f32[8, 6144]
    .ds_vfy_engram_kv_va:   resq 1                  ; f32[8, 25600]
    .ds_vfy_split_buf_va:   resq 1                  ; f32[8, 8, 8192] (2 MiB)
    .ds_vfy_topk_idx_va:    resq 1                  ; i32[8, 512]
    .ds_vfy_cand_blocks_va: resq 1                  ; i32[8, 2048]
    .ds_vfy_head_pval_va:   resq 1                  ; f32[8 * 1010]
    .ds_vfy_head_pidx_va:   resq 1                  ; u32[8 * 1010]
    .ds_vfy_head_hot_va:    resq 1                  ; u32[8 * 64]
    .ds_vfy_head_vval_va:   resq 1                  ; f32[8 * 64]
    .ds_vfy_head_vidx_va:   resq 1                  ; u32[8 * 64]

    ; Coherent GTT handshake buffers for DSpark draft & verify
    .ds_tok_ids_va:         resq 1                  ; u32[8]
    .ds_prev_tok_va:        resq 1                  ; u32[1]
    .ds_picks_va:           resq 1                  ; u32[8]
    .ds_conf_out_va:        resq 1                  ; f32[8]
    .ds_topk_ids_va:        resq 1                  ; u32[8 * 6]
    .ds_topk_w_va:          resq 1                  ; f32[8 * 6]
    .ds_engram_raw_w_va:    resq 1                  ; u8[8 * 6144]
    .ds_engram_raw_s_va:    resq 1                  ; u8[8 * 192]

    ; Host scratch for verify deduplication, deferred unpin & Engram hashes
    .ds_vfy_cand_active:    resb 8
    .ds_vfy_prev_pin_cnt:   resd 1
    ._pad_ds_h:             resd 1
    .ds_vfy_prev_pins:      resd 64
    .ds_engram_row_ids:     resd 8 * 48
    .ds_engram_m_ids:       resd 8 * 24

    ; Appended parallel hc_pre & async Engram fields
    .k_hc_pre_matvec:       resq 1
    .k_hc_pre_finalize:     resq 1
    .hc_partials_va:        resq 1                  ; f32[25 * 4] = 512 B aligned
    .engram_raw_w1_va:      resq 1                  ; u8[6144] L14 async staging
    .engram_raw_s1_va:      resq 1                  ; u8[192]  L14 async staging
    .ds_engram_raw_w1_va:   resq 1                  ; u8[8 * 6144] L14 verify staging
    .ds_engram_raw_s1_va:   resq 1                  ; u8[8 * 192]  L14 verify staging
    .engram_async_mask:     resd 1                  ; bit0=L1, bit1=L14 pending async
    .no_ced:                resd 1                  ; 1 = disable CED split at Layer 20
    .pf_fp16:               resd 1                  ; 1 = force FP16 WMMA prefill
    ._pad_pf:               resd 1
    ; Wave 2 Lane B+C GPU kernel descriptor VAs (5 kernels) & Split-K CSA scratch
    .k_csa_attn_wmma:       resq 1
    .k_csa_split_merge:     resq 1
    .k_pf_had128_q8:        resq 1
    .k_stq_dequant_i8:      resq 1
    .k_pf_wmma_i8:          resq 1
    .csa_split_o_va:        resq 1                  ; f32[8, 64, 512] = 1 MiB
    .csa_split_md_va:       resq 1                  ; f32[8, 64, 2] = 4 KiB

    ; Appended 2-GPU Layer-20 Pipeline Split (--pp2) state & arenas
    .kfd_copy_c1:           resb 128                ; Card 1 async copy queue
    .kfd_copy_c1_active:    resd 1
    .pp2:                   resd 1                  ; 1 if --pp2 active
    .split_layer:           resd 1                  ; 20
    .pp2_cur_dev:           resd 1                  ; 0 or 1
    .pp2_job_cursor:        resd 1                  ; ring cursor 0..15
    ._pad_pp2_c:            resd 1

    .pp2_copy_jobs_va:      resq 1                  ; 16 * 32 B = 512 B in shared gtt_hs_va
    .pp2_hop_va:            resq 1                  ; shared GTT_NC cross-card hop arena
    .pp2_hop_bytes:         resq 1
    .hop_x_hc_va:           resq 1                  ; 128 * 81920 = 10 MiB
    .hop_cpre_a_va:         resq 1                  ; 4096 B
    .hop_ds_targets_va:     resq 1                  ; 128 * 15360 * 4 = 7.5 MiB
    .hop_comp_kv3_va:       resq 1                  ; max_seq * 1024 B
    .hop_idx_k3_va:         resq 1                  ; max_seq * 256 B

    .kv_arena_c1_va:        resq 1                  ; Card 1 KV + indexer arena
    .act_arena_c1_va:       resq 1                  ; Card 1 4 MiB decode activation arena
    .ds_arena_c1_va:        resq 1                  ; Card 1 16 MiB DSpark verify arena

    .c0_win_ring_va:        resq 1
    .c0_comp_kv3_va:        resq 1
    .c0_idx_k3_va:          resq 1
    .c0_scores_va:          resq 1
    .c0_bmax_va:            resq 1
    .c0_cand_blocks_va:     resq 1
    .c0_topk_idx_va:        resq 1

    .c1_win_ring_va:        resq 1
    .c1_comp_kv3_va:        resq 1
    .c1_idx_k3_va:          resq 1
    .c1_scores_va:          resq 1
    .c1_bmax_va:            resq 1
    .c1_cand_blocks_va:     resq 1
    .c1_topk_idx_va:        resq 1
endstruc

; ============================================================================
; Dsv41Prof - Zero-overhead-when-off --profile phase accumulators (.bss global)
; ============================================================================
; Prefill per-layer phase indices (each has [2]: idx 0 = L0..19, idx 1 = L20..39)
%define PROF_PF_ENGRAM_IO           0
%define PROF_PF_ENGRAM_GPU          1
%define PROF_PF_ATTN_HC_PROJ        2
%define PROF_PF_IDX_PROJ            3
%define PROF_PF_IDX_SCORE_TOPK      4
%define PROF_PF_CSA_ATTN            5
%define PROF_PF_ATTN_OUT            6
%define PROF_PF_FFN_HC_ROUTER       7
%define PROF_PF_SHEXP               8
%define PROF_PF_MOE_HOST_CSR        9
%define PROF_PF_MOE_IO_WAIT         10
%define PROF_PF_MOE_BOUNCE          11
%define PROF_PF_MOE_GU              12
%define PROF_PF_MOE_DN              13
%define PROF_PF_MOE_SCAT            14
%define PROF_PF_FFN_POST            15
%define PROF_PF_N_LAYER_PHASES      16

; Decode phase indices (accumulated across all dsv41_step_token calls)
%define PROF_DEC_EMBED              0
%define PROF_DEC_ENGRAM_IO          1
%define PROF_DEC_ENGRAM_GPU         2
%define PROF_DEC_ATTN_HC_PROJ       3
%define PROF_DEC_INDEXER            4
%define PROF_DEC_CSA_ATTN           5
%define PROF_DEC_ATTN_OUT           6
%define PROF_DEC_FFN_HC_ROUTER_SYNC 7
%define PROF_DEC_SHEXP              8
%define PROF_DEC_MOE_RESOLVE_IO     9
%define PROF_DEC_MOE_GU             10
%define PROF_DEC_MOE_DN             11
%define PROF_DEC_FFN_POST           12
%define PROF_DEC_FINAL_HEAD         13
%define PROF_DEC_N_PHASES           14

struc Dsv41Prof
    .enabled:           resd 1          ; +0x00: 1 if --profile active
    .pf_n_tok:          resd 1          ; +0x04: prompt tokens profiled in layer-major
    .pf_layers_lo:      resd 1          ; +0x08: layers executed in 0..19
    .pf_layers_hi:      resd 1          ; +0x0C: layers executed in 20..39
    .dec_steps:         resq 1          ; +0x10: total dsv41_step_token calls
    .pf_setup_ns:       resq 1          ; +0x18: lm_setup_buffers
    .pf_embed_ns:       resq 1          ; +0x20: engram hash + embed
    .pf_final_head_ns:  resq 1          ; +0x28: DSpark tail commit + final norm + lm_head
    .pf_total_ns:       resq 1          ; +0x30: total dsv41_prefill_layer_major wall ns
    .dec_total_ns:      resq 1          ; +0x38: total dsv41_step_token wall ns
    .pf_ns:             resq (PROF_PF_N_LAYER_PHASES * 2)
    .pf_moe_waves:      resq 2          ; wave count [L0..19, L20..39]
    .pf_moe_w_cnt:      resq 2          ; total work items w_cnt [L0..19, L20..39]
    .pf_moe_assign:     resq 2          ; total token-expert assignments [L0..19, L20..39]
    .pf_moe_hits:       resq 2          ; total hit unique experts [L0..19, L20..39]
    .pf_moe_misses:     resq 2          ; total cold miss unique experts [L0..19, L20..39]
    .dec_ns:            resq PROF_DEC_N_PHASES
    .cur_t0:            resq 1          ; active phase start timestamp
    .fn_t0:             resq 1          ; active function start timestamp
    .cur_half:          resd 1          ; current layer half (0 = L0..19, 1 = L20..39)
    ._pad:              resd 1
endstruc

%endif
