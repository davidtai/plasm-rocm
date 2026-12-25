; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/main.asm
; Zero-libc Inkling-2-Mini /dev/kfd Engine (gfx1201)
;
; Modes:
;   - Default (CLI): --ids-file <u32> [max_new], chunked B<=1024 prefill,
;     2-bit LM-head screen, optional DSpark or DFlash-2 speculative decoding,
;     and GPU card sampling (--temp, --top-p, --top-k, --min-p, --seed).
;   - -DSERVE_CB   : Continuous-batching server (up to IK_MAX_SLOTS slots)
;     speaking the binary stdin / line stdout protocol for openai_proxy.py.
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "inkling2_consts.inc"
%include "kernel_abi.inc"

%define IK_MAX_TOTAL        (IK_MAX_SEQ - IK_SPEC_BLOCK)
%define KSLOT_ARENA_SIZE    0x200000        ; 2 MiB host-coherent arena
%define KA_STRIDE           96              ; bytes per kernarg slot
%define DRAFT_HIST_STRIDE   0x9C0000        ; 48 * 6656 * 32 B = 10,223,616 B per slot
%define DRAFT_HIST_BYTES    (IK_MAX_SLOTS * DRAFT_HIST_STRIDE)
%ifndef IK_CB_SPEC_K
%define IK_CB_SPEC_K        4               ; verify width K per slot in batched CB DFlash-2 (2..8)
%endif

; Host-coherent arena offsets (g_arena, 2 MiB)
%define ARENA_OUT_IDS       0x00000         ; U32[64]
%define ARENA_OUT_VALS      0x00100         ; F32[64]
%define ARENA_DS_TOKS       0x00200         ; U32[8]
%define ARENA_DS_VALS       0x00300         ; F32[8]
%define ARENA_DS_META       0x00400         ; SampRowMeta[8] (256 B)
%define ARENA_DS_RNG        0x00500         ; U64[8]
%define ARENA_SAMP_META     0x00600         ; SampRowMeta[64] (2048 B)
%define ARENA_SAMP_RNG      0x00E00         ; U64[64] (512 B)
%define ARENA_SAMP_DRAFTS   0x01000         ; U32[64] (256 B)
%define ARENA_ROW_IDX       0x01200         ; U32[128] (512 B)
%define ARENA_DF2_UNARY     0x01400         ; F32[64, 16] (4 KiB)
%define ARENA_DF2_CAND      0x02400         ; U32[64, 16] (4 KiB)
%define ARENA_DF2_GATES     0x04000         ; F32[64, 256] (64 KiB)
%define ARENA_SAMP_PROB     0x14000         ; F32[64, 512] (128 KiB)
%define ARENA_SAMP_IDX      0x34000         ; U32[64, 512] (128 KiB)
%define ARENA_DS_PROB       0x54000         ; F32[7, 512] (14 KiB)
%define ARENA_DS_IDX        0x58000         ; U32[7, 512] (14 KiB)
%define ARENA_TOK_IDS       0x5C000         ; U32[4096] (16 KiB before KA ring)
%define ARENA_KA_BASE       0x60000         ; kernarg ring (1664 KiB)

; Dedicated drafter & rollback scratch offsets (g_draft_act, VRAM_PUBLIC)
%define DRAFT_CONV_HIST8    0x0000000       ; IK_MAX_SLOTS * 0x9C0000
%define DRAFT_DS_FRNN       (DRAFT_HIST_BYTES + 0x0000000) ; F32[16, 2304]
%define DRAFT_DS_X          (DRAFT_HIST_BYTES + 0x0030000) ; F32[8, 2304]
%define DRAFT_DS_NORM       (DRAFT_HIST_BYTES + 0x0050000) ; F32[8, 2304]
%define DRAFT_DS_Q8         (DRAFT_HIST_BYTES + 0x0070000) ; Q8_1[1024, 72]
%define DRAFT_DS_KV_CTX     (DRAFT_HIST_BYTES + 0x0340000) ; F32[1024, 2048]
%define DRAFT_DS_QKV        (DRAFT_HIST_BYTES + 0x0B40000) ; F32[8, 5120]
%define DRAFT_DS_ATTN_Q8    (DRAFT_HIST_BYTES + 0x0B70000) ; Q8_1[8, 96]
%define DRAFT_DS_TMP        (DRAFT_HIST_BYTES + 0x0B80000) ; F32[8, 2304]
%define DRAFT_DS_FFN_GU     (DRAFT_HIST_BYTES + 0x0BA0000) ; F32[8, 18432]
%define DRAFT_DS_FFN_Q8     (DRAFT_HIST_BYTES + 0x0C30000) ; Q8_1[8, 288]
%define DRAFT_DS_BASE_LOG   (DRAFT_HIST_BYTES + 0x0C50000) ; F32[7, 200064]
%define DRAFT_DS_COL_OUT    (DRAFT_HIST_BYTES + 0x11B0000) ; F32[200064]
%define DRAFT_DS_RNN_STATE  (DRAFT_HIST_BYTES + 0x1280000) ; F32[256]
%define DRAFT_DS_MARKOV_Q8  (DRAFT_HIST_BYTES + 0x1290000) ; Q8_1[8]
%define DRAFT_DS_POS        (DRAFT_HIST_BYTES + 0x12A0000) ; U32[1024]
%define DRAFT_DS_SLOTS      (DRAFT_HIST_BYTES + 0x12B0000) ; U32[1024]
%define DRAFT_DS_PVAL       (DRAFT_HIST_BYTES + 0x12C0000) ; F32[16, 1563]
%define DRAFT_DS_PID        (DRAFT_HIST_BYTES + 0x12E0000) ; U32[16, 1563]
%define DRAFT_DS_ANCHOR     (DRAFT_HIST_BYTES + 0x1300000) ; U32[1]
%define DRAFT_DF2_FC_Q8     (DRAFT_HIST_BYTES + 0x1310000) ; Q8_1[1024, 288]
%define DRAFT_DF2_FC_OUT    (DRAFT_HIST_BYTES + 0x1E50000) ; F32[1024, 2304]
%define DRAFT_DF2_ENC_Q8    (DRAFT_HIST_BYTES + 0x2750000) ; Q8_1[1024, 72]
%define DRAFT_DF2_KV_INJ    (DRAFT_HIST_BYTES + 0x2A20000) ; F32[1024, 2048]
%define DRAFT_DF2_X         (DRAFT_HIST_BYTES + 0x3220000) ; F32[128, 2304]
%define DRAFT_DF2_NORM      (DRAFT_HIST_BYTES + 0x3340000) ; F32[128, 2304]
%define DRAFT_DF2_DYN       (DRAFT_HIST_BYTES + 0x3460000) ; F32[128, 576]
%define DRAFT_DF2_CONV_Q8   (DRAFT_HIST_BYTES + 0x34B0000) ; Q8_1[128, 72]
%define DRAFT_DF2_QKV       (DRAFT_HIST_BYTES + 0x3510000) ; F32[128, 6144]
%define DRAFT_DF2_ATTN_Q8   (DRAFT_HIST_BYTES + 0x3810000) ; Q8_1[128, 128]
%define DRAFT_DF2_TMP       (DRAFT_HIST_BYTES + 0x38B0000) ; F32[128, 2304]
%define DRAFT_DF2_FFN_GU    (DRAFT_HIST_BYTES + 0x39D0000) ; F32[128, 13824]
%define DRAFT_DF2_FFN_Q8    (DRAFT_HIST_BYTES + 0x4090000) ; Q8_1[128, 216]
%define DRAFT_DF2_LOGITS    (DRAFT_HIST_BYTES + 0x41A0000) ; F32[16, 200064]
%define DRAFT_DF2_TOPK_PV   (DRAFT_HIST_BYTES + 0x4DE0000) ; F32[16, 1024]
%define DRAFT_DF2_TOPK_PI   (DRAFT_HIST_BYTES + 0x4DF0000) ; U32[16, 1024]
%define DRAFT_DF2_ROWMETA   (DRAFT_HIST_BYTES + 0x4E00000) ; {u32 pos, u32 slot}[1024]
%define DRAFT_HOT_CHUNKS    (DRAFT_HIST_BYTES + 0x4E10000) ; U32[16, 16]
%define DRAFT_TOTAL_BYTES   (DRAFT_HIST_BYTES + 0x4E20000)

%define IK_N_DRAFT          (IK_SPEC_BLOCK - 1) ; 7
%define IK_SCREEN_H         16
%define SLOT_FREE           0
%define SLOT_PREFILL        1
%define SLOT_DECODE         2

; Struct mirrors matching gguf_dspark.asm, gguf_dflash2.asm, sample_inkling2.asm
struc DSparkLayer
    .attn_norm:         resq 1
    .attn_qkv:          resq 1
    .attn_q_norm:       resq 1
    .attn_k_norm:       resq 1
    .attn_o:            resq 1
    .ctx_mix:           resq 1
    .ctx_norm:          resq 1
    .attn_kv_ctx:       resq 1
    .attn_k_ctx_norm:   resq 1
    .ffn_norm:          resq 1
    .ffn_gu:            resq 1
    .ffn_dn:            resq 1
    .k_cache:           resq 1
    .v_cache:           resq 1
    .kv_seq_stride:     resq 1
    .is_swa:            resd 1
    .kv_cap:            resd 1
endstruc

struc DF2Layer
    .attn_norm:         resq 1
    .attn_conv_base:    resq 1
    .attn_conv_proj:    resq 1
    .attn_qkv:          resq 1
    .attn_kv:           resq 1
    .attn_q_norm:       resq 1
    .attn_k_norm:       resq 1
    .attn_o:            resq 1
    .ffn_norm:          resq 1
    .ffn_conv_base:     resq 1
    .ffn_conv_proj:     resq 1
    .ffn_gu:            resq 1
    .ffn_down:          resq 1
    .k_cache:           resq 1
    .v_cache:           resq 1
    ._pad:              resq 1
endstruc

struc SampParams
    .temp:              resd 1
    .top_p:             resd 1
    .top_k:             resd 1
    .min_p:             resd 1
    .rng_state:         resq 1
endstruc

struc SampRowMeta
    .sampled_tok:       resd 1
    .sampled_prob:      resd 1
    .draft_prob:        resd 1
    .row_max:           resd 1
    .argmax_id:         resd 1
    .cand_count:        resd 1
    .kept_total:        resd 1
    .z_final:           resd 1
endstruc

struc IKSpecBlock
    .target_meta:       resq 1
    .target_probs:      resq 1
    .target_ids:        resq 1
    .params:            resq 1
    .draft_ids:         resq 1
    .q_ids:             resq 1
    .q_probs:           resq 1
    .out_tokens:        resq 1
    .n_draft:           resd 1
    .q_stride:          resd 1
endstruc

struc CBSlot
    .state:             resd 1      ; 0=FREE, 1=PREFILL, 2=DECODE
    .req_id:            resd 1
    .n_prompt:          resd 1
    .max_new:           resd 1
    .pf_pos:            resd 1
    .pos:               resd 1
    .emitted:           resd 1
    .last_tok:          resd 1
    .prompt_ptr:        resq 1
    .spec_synced:       resd 1      ; 1 iff drafter KV cache is synced for this slot
    .spec_attempts:     resd 1
    .spec_acc:          resd 1
    .spec_dft:          resd 1
    ; Embedded SampParams (24B) starting at .samp
    .temp:              resd 1
    .top_p:             resd 1
    .top_k:             resd 1
    .min_p:             resd 1
    .rng_state:         resq 1
    .draft_rng:         resq 1
endstruc

extern kfd_init
extern kfd_alloc
extern kfd_enqueue
extern kfd_kick
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

extern inkling2_load_model
extern inkling2_embed_tokens
extern inkling2_upload_ue4m3_lut
extern g_phys_layers
extern g_loop_layers
extern g_cache_slots
extern g_output_res_query
extern g_output_norm
extern g_output_w
extern g_tok_embd_gpu
extern g_tok_embd_norm_gpu
extern g_conv_base
extern g_lmh_w2bit

extern dspark_load_model
extern g_ds_enabled
extern g_ds_layers
extern g_ds_out_norm
extern g_ds_tok_norm
extern g_ds_mask_embd
extern g_ds_markov_ctx_mix
extern g_ds_markov_ctx_norm
extern g_ds_joint_proj
extern g_ds_joint_proj_b
extern g_ds_markov_w1
extern g_ds_markov_w2_q8
extern g_ds_markov_w2_b
extern g_ds_rope_freq

extern df2_load_model
extern df2_select_walk
extern df2_select_walk_sample
extern df2_chosen_conf
extern df2_walk_n_steps
extern g_df2_enabled
extern g_df2_layers
extern g_df2_fc_q8
extern g_df2_enc_norm
extern g_df2_out_norm
extern g_df2_sel_hidden

extern ik_splitmix64_seed
extern ik_spec_verify_block

section .rodata
rel_gguf:       db 'inkling2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf',0
rel_dspark:     db 'inkling2-mini/dspark-Inkling-2-Mini-Q8_0.gguf',0
opt_model:      db '--model',0
opt_ids_file:   db '--ids-file',0
opt_no_screen:  db '--no-screen',0
opt_no_spec:    db '--no-spec',0
opt_dspark:     db '--dspark',0
opt_dflash2:    db '--dflash2',0
opt_temp:       db '--temp',0
opt_top_p:      db '--top-p',0
opt_top_k:      db '--top-k',0
opt_min_p:      db '--min-p',0
opt_seed:       db '--seed',0
opt_no_vcut:    db '--no-verify-cut',0
opt_max_draft:  db '--max-draft',0
opt_wmma_i8:     db '--wmma-i8',0
opt_wmma_i8_dec: db '--wmma-i8-decode',0
opt_kv8:         db '--kv8',0
opt_tf:          db '--tf',0
env_wmma_i8:     db 'PLASM_WMMA_I8=',0
env_wmma_i8_dec: db 'PLASM_WMMA_I8_DECODE=1',0
env_kv8:         db 'PLASM_KV8=',0
env_kld_dump:    db 'PLASM_KLD_DUMP=',0
mslgt_magic:    db 'MSLGT001'
m_banner:       db '=== INKLING-2-MINI PURE-NASM ZERO-LIBC /dev/kfd ENGINE ===',10,0
m_fail:         db 'INKLING2-KFD FAIL code=0x',0
m_nl:           db 10,0
m_colon:        db ':',0
m_ctx:          db 'C:',0
m_slots:        db 'S:',0
m_ready:        db 'READY',10,0
m_tok:          db 'T:',0
m_spec:         db 'R:',0
m_done:         db 'D:',0
m_pf_ms:        db 'Prefill time (ms): ',0
m_dec_tok:      db 'Decoded tokens: ',0
m_dec_ms:       db '  Decode time (ms): ',0
m_dec_tps:      db '  Speed (tok/s x100): ',0
m_ds_acc:       db 'DSpark accepted/drafted: ',0
m_df2_acc:      db 'DFlash-2 accepted/drafted: ',0
m_slash:        db '/',0

align 8
f64_ten:        dq 0x4024000000000000       ; 10.0
f64_one:        dq 0x3FF0000000000000       ; 1.0
; Proportional verify+draft round cost for B = 2..8 (K = 1..7 drafts, 128-exp top-8 MoE curve)
align 4
vcut_cost_f32:  dd 0x41680000, 0x41866666, 0x41973333, 0x41A66666, 0x41B4CCCD, 0x41C26666, 0x41CF3333 ; 14.5,16.8,18.9,20.8,22.6,24.3,25.9
vcut_one_f32:   dd 0x3F800000

%macro INCBIN_K 2
align 64
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

INCBIN_K bk_rmsnorm_q8,         "build/k_rmsnorm_q8.bin"
INCBIN_K bk_attn_res_mix,       "build/k_attn_res_mix.bin"
INCBIN_K bk_loop_ctrl_down,     "build/k_loop_ctrl_down.bin"
INCBIN_K bk_loop_ctrl_apply,    "build/k_loop_ctrl_apply.bin"
INCBIN_K bk_sconv4,             "build/k_sconv4.bin"
INCBIN_K bk_sconv4_commit,      "build/k_sconv4_commit.bin"
INCBIN_K bk_qkvr_prep,          "build/k_qkvr_prep.bin"
INCBIN_K bk_gemv_q8_fast,       "build/k_gemv_q8_fast.bin"
INCBIN_K bk_gemv_small,         "build/k_gemv_small.bin"
INCBIN_K bk_attn_dec_s1,        "build/k_attn_dec_s1.bin"
INCBIN_K bk_attn_dec_s2,        "build/k_attn_dec_s2.bin"
INCBIN_K bk_router_ik,          "build/k_router_ik.bin"
INCBIN_K bk_router_dedup_ik,    "build/k_router_dedup_ik.bin"
INCBIN_K bk_moe_gu_nvfp4_b8,    "build/k_moe_gu_nvfp4_b8_sr.bin"
INCBIN_K bk_moe_dn_nvfp4_b8,    "build/k_moe_dn_nvfp4_b8_sr.bin"
INCBIN_K bk_moe_gu_q5k_b8,      "build/k_moe_gu_q5k_b8_sr.bin"
INCBIN_K bk_moe_dn_q8_b8,       "build/k_moe_dn_q8_b8_sr.bin"
INCBIN_K bk_moe_group_tokens,   "build/k_moe_group_tokens.bin"
INCBIN_K bk_moe_gu_nvfp4_pf,    "build/k_moe_gu_nvfp4_pf.bin"
INCBIN_K bk_moe_dn_nvfp4_pf,    "build/k_moe_dn_nvfp4_pf.bin"
INCBIN_K bk_moe_gu_q5k_pf,      "build/k_moe_gu_q5k_pf.bin"
INCBIN_K bk_moe_dn_q8_pf,       "build/k_moe_dn_q8_pf.bin"
INCBIN_K bk_moe_reduce,         "build/k_moe_reduce.bin"
INCBIN_K bk_lmhead_q8_full,     "build/k_lmhead_q8_full.bin"
INCBIN_K bk_argmax_partials,    "build/k_argmax_partials.bin"
INCBIN_K bk_head_screen_2bit,   "build/k_head_screen_2bit_ik.bin"
INCBIN_K bk_head_pick_toph,     "build/k_head_pick_toph_ik.bin"
INCBIN_K bk_head_verify_q8,     "build/k_head_verify_q8_ik.bin"
INCBIN_K bk_q8_wmma_pf_v2,      "build/k_q8_wmma_pf_v2.bin"
INCBIN_K bk_attn_wmma_pf,       "build/k_attn_wmma_pf.bin"
INCBIN_K bk_logit_sample,       "build/k_logit_sample.bin"
INCBIN_K bk_copy_f32,           "build/k_copy_f32.bin"
INCBIN_K bk_add_f32,            "build/k_add_f32.bin"
INCBIN_K bk_dspark_ctx_mix,     "build/k_dspark_ctx_mix.bin"
INCBIN_K bk_dspark_rope_kv,     "build/k_dspark_rope_kv.bin"
INCBIN_K bk_dspark_attn,        "build/k_dspark_attn.bin"
INCBIN_K bk_dspark_swiglu,      "build/k_dspark_swiglu.bin"
INCBIN_K bk_dspark_rnn_step,    "build/k_dspark_rnn_step.bin"
INCBIN_K bk_dspark_markov_log,  "build/k_dspark_markov_logits.bin"
INCBIN_K bk_df2_concat_q8,      "build/k_df2_concat_q8.bin"
INCBIN_K bk_df2_dyn_conv_q8,    "build/k_df2_dyn_conv_q8.bin"
INCBIN_K bk_df2_qk_rope_kv,     "build/k_df2_qk_rope_kv.bin"
INCBIN_K bk_df2_noncausal_gqa,  "build/k_df2_noncausal_gqa_q8.bin"
INCBIN_K bk_df2_swiglu_q8,      "build/k_df2_swiglu_q8.bin"
INCBIN_K bk_df2_topk16_s1,      "build/k_df2_topk16_s1.bin"
INCBIN_K bk_df2_topk16_s2,      "build/k_df2_topk16_s2.bin"
INCBIN_K bk_embed_toks,         "build/k_embed_toks.bin"
INCBIN_K bk_attn_wmma_pf_i8,    "build/k_attn_wmma_pf_i8.bin"
INCBIN_K bk_q8_wmma_b16_i8,     "build/k_q8_wmma_b16_i8.bin"
INCBIN_K bk_head_screen_2bit_i8,"build/k_head_screen_2bit_ik_i8.bin"
INCBIN_K bk_qkvr_prep_kv8,      "build/k_qkvr_prep_kv8.bin"
INCBIN_K bk_attn_dec_s1_kv8,    "build/k_attn_dec_s1_kv8.bin"
INCBIN_K bk_attn_wmma_pf_kv8,   "build/k_attn_wmma_pf_kv8.bin"
INCBIN_K bk_attn_wmma_pf_i8_kv8,"build/k_attn_wmma_pf_i8_kv8.bin"

section .bss
align 16
g_arena:        resq 1          ; 2 MiB GTT_COHERENT
g_code_vram:    resq 1          ; 672 KiB executable VRAM
g_act:          resq 1          ; 232 MiB VRAM_PUBLIC trunk activations
g_draft_act:    resq 1          ; 48 MiB VRAM_PUBLIC drafter + hist8 scratch
g_ka_ptr:       resq 1          ; bump pointer inside kernarg ring

; Forward pass state
g_cur_B:        resd 1
g_cur_pos0:     resd 1
g_cur_slot0:    resd 1
g_want_lm:      resd 1          ; 0=none, 1=last row, 2=all B rows
g_want_sample:  resd 1          ; 0=greedy, 1=full logits + k_logit_sample
g_save_taps:    resd 1          ; 1=capture ACT_TAPS[0..3]
g_fwd_cb:       resd 1          ; 1=multi-slot CB per-row mode
g_fwd_spec:     resd 1          ; 1=spec-verify B=8 (save_hist8, no conv write)
g_cur_samp:     resq 1          ; SampParams* for single-slot sampling
g_spec_mode:    resd 1          ; 0=none, 1=DSpark, 2=DFlash-2
g_cb_spec_m:    resd 1          ; active slot groups M in batched CB spec verify
g_cb_spec_k:    resd 1          ; verify width K per slot in batched CB spec verify
_pad_f0:        resd 1

; CLI options
cli_model_path: resq 1
cli_dspark_path:resq 1
cli_df2_path:   resq 1
cli_ids_path:   resq 1
cli_max_new:    resd 1
cli_no_screen:  resd 1
cli_no_spec:    resd 1
cli_no_vcut:    resd 1          ; 0 = adaptive verify-cut ON (default), 1 = fixed B=8
cli_max_draft:  resd 1          ; 0 -> default IK_N_DRAFT (7), else 1..7
g_last_n_draft: resd 1          ; actual draft tokens verified in last spec_run_round
g_pend_conv_n:  resd 1          ; >0: chain dispatch_sconv4_commit inside spec_inject_taps
global g_wmma_i8
global g_kv8
g_wmma_i8:      resd 1          ; 1 = opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1)
g_kv8:          resd 1          ; 1 = opt-in 8.5-bit affine KV8 cache (--kv8 / PLASM_KV8=1)
g_want_logits:  resd 1          ; 1 = force full LM head + write ACT_LM_LOGITS (--tf / KLD)
cli_tf_steps:   resd 1          ; >0: teacher-forcing steps for exact KLD / PPL measurement
g_kld_dump_fd:  resd 1          ; fd for PLASM_KLD_DUMP binary f32[N, IK_VOCAB], -1 if closed
g_kld_dump_path:resq 1          ; path from PLASM_KLD_DUMP=<file>
cli_samp:       resb SampParams_size
cli_draft_rng:  resq 1
cli_seed_val:   resq 1

gguf_path_buf:  resb 512
draft_path_buf: resb 512
dec_buf:        resb 32
hex8_buf:       resb 16
ts_t0:          resq 2
ts_t1:          resq 2
ts_t2:          resq 2

b_tok_ids:      resd IK_PF_CHUNK
b_row_pos:      resd IK_PF_CHUNK
b_row_slot:     resd IK_PF_CHUNK

; Speculative decoding buffers
spec_draft_ids: resd IK_N_DRAFT
spec_out_toks:  resd IK_SPEC_BLOCK
df2_embd_ids:   resd IK_SPEC_BLOCK
df2_draft_probs:resd (IK_N_DRAFT * DF2_SEL_TOPK)
spec_blk_arg:   resb IKSpecBlock_size
draft_samp_tmp: resb SampParams_size
spec_tot_acc:   resq 1
spec_tot_dft:   resq 1

%ifdef SERVE_CB
cb_slots:       resb IK_MAX_SLOTS * CBSlot_size
cb_prompts:     resd IK_MAX_SLOTS * IK_MAX_SEQ
cb_pollfd:      resq 1
cb_frame:       resb 48
cb_active:      resd 1
cb_eof:         resd 1
cb_spec_rr:     resd 1
_pad_cb0:       resd 1
cb_spec_slots:  resd 16
cb_spec_n_emit: resd 16
cb_spec_drafts: resd (16 * IK_N_DRAFT)
cb_spec_outs:   resd (16 * IK_SPEC_BLOCK)
cb_df2_probs:   resd (16 * IK_N_DRAFT * DF2_SEL_TOPK)
cb_df2_embd:    resd (16 * IK_SPEC_BLOCK)
cb_drain_buf:   resb 4096
%else
prompt_ids:     resd IK_MAX_SEQ
%endif

%include "model_paths.inc"

section .text
global _start

; ----------------------------------------------------------------------------
; Utility helpers
; ----------------------------------------------------------------------------
print_dec:
    lea rsi,[dec_buf+31]
    mov byte [rsi],0
    mov rax,rdi
    mov rcx,10
.lp:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rsi
    mov [rsi],dl
    test rax,rax
    jnz .lp
    mov rdi,rsi
    jmp kfd_print_str

print_hex32:
    lea rsi,[hex8_buf]
    mov ecx,8
.lp:
    rol edi,4
    mov eax,edi
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .st
    add al,('a' - '0' - 10)
.st:
    mov [rsi],al
    inc rsi
    dec ecx
    jnz .lp
    mov byte [rsi],0
    lea rdi,[hex8_buf]
    jmp kfd_print_str

parse_u64_zstr:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul rax,rax,10
    add rax,rcx
    inc rdi
    jmp .lp
.done:
    ret

; parse_f32_zstr(rdi = zstr) -> eax (IEEE-754 f32 bits, non-negative decimal)
parse_f32_zstr:
    xorpd xmm0,xmm0
    movsd xmm2,[f64_ten]
    movsd xmm3,[f64_one]
    xor ecx,ecx                 ; seen_dot
.lp:
    movzx eax,byte [rdi]
    cmp al,'.'
    jne .dig
    test ecx,ecx
    jnz .done
    mov ecx,1
    inc rdi
    jmp .lp
.dig:
    sub eax,'0'
    cmp eax,9
    ja .done
    cvtsi2sd xmm1,eax
    test ecx,ecx
    jnz .frac
    mulsd xmm0,xmm2
    addsd xmm0,xmm1
    inc rdi
    jmp .lp
.frac:
    mulsd xmm3,xmm2
    divsd xmm1,xmm3
    addsd xmm0,xmm1
    inc rdi
    jmp .lp
.done:
    cvtsd2ss xmm0,xmm0
    movd eax,xmm0
    ret

diff_time_ms:
    mov rax,[rsi]
    sub rax,[rdi]
    imul rax,rax,1000
    mov rcx,[rsi+8]
    sub rcx,[rdi+8]
    push rax
    mov rax,rcx
    cqo
    mov rcx,1000000
    idiv rcx
    pop rdx
    add rax,rdx
    ret

read_exact:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13,rsi
    mov r14,rdx
    xor ebx,ebx
.lp:
    cmp rbx,r14
    jae .ok
    mov edi,r12d
    lea rsi,[r13+rbx]
    mov rdx,r14
    sub rdx,rbx
    mov eax,SYS_read
    syscall
    test rax,rax
    js .out
    jz .eof
    add rbx,rax
    jmp .lp
.eof:
    test rbx,rbx
    jz .ok
    mov rax,-1
    jmp .out
.ok:
    mov rax,rbx
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

fail_exit:
    push rdi
    lea rdi,[m_fail]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

%macro ALLOC_KA 1
    mov %1,[g_ka_ptr]
    add qword [g_ka_ptr],KA_STRIDE
%endmacro

%macro ENQ_REG 5
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov edx,%2
    mov ecx,(%3)
    mov r8d,(%4)
    mov r9d,%5
    call kfd_enqueue
%endmacro

; ----------------------------------------------------------------------------
; Shared GPU dispatch helpers
; ----------------------------------------------------------------------------
dispatch_copy_f32:
    mov r10d,1
    jmp dispatch_copy_f32_b
dispatch_copy_f32_nb:
    xor r10d,r10d
dispatch_copy_f32_b:
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],edx
    mov dword [r9+0x14],0
    lea eax,[edx + 255]
    and eax,~255
    ENQ_REG KSLOT_COPY_F32, eax, 256, 0, r10d
    ret

dispatch_add_f32:
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov dword [r9+0x1C],0
    lea eax,[ecx + 255]
    and eax,~255
    ENQ_REG KSLOT_ADD_F32, eax, 256, 0, 1
    ret

dispatch_rmsnorm_q8:
    mov r10d,1
    jmp dispatch_rmsnorm_q8_b
dispatch_rmsnorm_q8_nb:
    xor r10d,r10d
dispatch_rmsnorm_q8_b:
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],rcx
    mov [r9+0x20],r8d
    mov dword [r9+0x24],IK_D_MODEL
    mov eax,r8d
    shl eax,8
    ENQ_REG KSLOT_RMSNORM_Q8, eax, 256, 512, r10d
    ret

; dispatch_embed_toks(rdi = out_f32, rsi = host_ids_u32, edx = B)
dispatch_embed_toks:
    mov r8,[g_act]
    lea r8,[r8 + ACT_TOK_IDS]
    xor ecx,ecx
.cp_id:
    cmp ecx,edx
    jae .cp_done
    mov eax,[rsi + rcx*4]
    mov [r8 + rcx*4],eax
    inc ecx
    jmp .cp_id
.cp_done:
    sfence
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov rax,[g_tok_embd_gpu]
    mov [r9+0x08],rax
    mov rax,[g_tok_embd_norm_gpu]
    mov [r9+0x10],rax
    mov [r9+0x18],r8
    mov [r9+0x20],edx
    mov dword [r9+0x24],IK_VOCAB_PADDED
    mov qword [r9+0x28],0
    mov eax,edx
    shl eax,8
    ENQ_REG KSLOT_EMBED_TOKS, eax, 256, 256, 1
    ret

dispatch_q8_mm_add:
    mov eax,1
    push rbx
    mov ebx,[g_cur_B]
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov [r9+0x20],ebx
    mov [r9+0x24],r10d
    mov [r9+0x28],r11d
    mov dword [r9+0x2C],1       ; bit 0 = accum_add (y += dot)
    cmp dword [g_wmma_i8],0
    je .add_gemv
    cmp ebx,4
    jb .add_gemv
    cmp ebx,16
    ja .add_gemv
    test ecx,63
    jnz .add_gemv
    test r8d,31
    jnz .add_gemv
    mov eax,ecx
    shr eax,6
    shl eax,7
    ENQ_REG KSLOT_Q8_WMMA_B16_I8, eax, 128, 0, 1
    pop rbx
    ret
.add_gemv:
    lea eax,[ecx + 15]
    shr eax,4
    shl eax,7
    ENQ_REG KSLOT_GEMV_Q8_FAST, eax, 128, 0, 1
    pop rbx
    ret

dispatch_q8_mm:
    mov eax,1
    jmp dispatch_q8_mm_b
dispatch_q8_mm_nb:
    xor eax,eax
dispatch_q8_mm_b:
    push rbx
    mov ebx,[g_cur_B]
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov [r9+0x20],ebx
    mov [r9+0x24],r10d
    mov [r9+0x28],r11d
    mov dword [r9+0x2C],0
    mov r10d,eax
    cmp dword [g_wmma_i8],0
    je .q8_def_path
    cmp ebx,4
    jb .q8_def_path
    cmp ebx,16
    ja .q8_def_path
    test ecx,63
    jnz .q8_def_path
    test r8d,31
    jnz .q8_def_path
    mov eax,ecx
    shr eax,6
    shl eax,7
    ENQ_REG KSLOT_Q8_WMMA_B16_I8, eax, 128, 0, r10d
    pop rbx
    ret
.q8_def_path:
    cmp ebx,IK_MAX_B
    ja .use_pf
    lea eax,[ecx + 15]
    shr eax,4
    shl eax,7
    ENQ_REG KSLOT_GEMV_Q8_FAST, eax, 128, 0, r10d
    pop rbx
    ret
.use_pf:
    lea eax,[ecx + 127]
    shr eax,7
    lea edx,[ebx + 63]
    shr edx,6
    imul eax,edx
    shl eax,8
    ENQ_REG KSLOT_Q8_WMMA_PF_V2, eax, 256, 9216, r10d
    pop rbx
    ret

dispatch_gemv_small:
    mov r11d,1
    jmp dispatch_gemv_small_b
dispatch_gemv_small_nb:
    xor r11d,r11d
dispatch_gemv_small_b:
    mov r10d,[g_cur_B]
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov dword [r9+0x1C],IK_D_MODEL
    mov [r9+0x20],r10d
    mov [r9+0x24],r8d
    cmp r10d,8
    ja .gemv_small_pf
    mov eax,ecx
    shl eax,6
    ENQ_REG KSLOT_GEMV_SMALL, eax, 64, 64, r11d
    ret
.gemv_small_pf:
    lea eax,[ecx + 31]
    shr eax,5
    lea edx,[r10d + 7]
    shr edx,3
    imul eax,edx
    shl eax,7
    ENQ_REG KSLOT_GEMV_SMALL, eax, 128, 8192, r11d
    ret

; dispatch_sconv4_commit(edi = slot_id, esi = n_commit 1..8)
dispatch_sconv4_commit:
    xor edx,edx
    mov ecx,1
; dispatch_sconv4_commit_grp(edi = slot_id, esi = n_commit, edx = hist_grp, ecx = barrier)
dispatch_sconv4_commit_grp:
    push rbx
    mov r10d,ecx
    mov eax,edi
    imul rax,rax,IK_CONV_SEQ_BYTES
    add rax,[g_conv_base]
    imul rdx,rdx,DRAFT_HIST_STRIDE
    add rdx,[g_draft_act]
    add rdx,DRAFT_CONV_HIST8
    ALLOC_KA r9
    mov [r9+0x00],rax
    mov [r9+0x08],rdx
    mov [r9+0x10],esi
    mov dword [r9+0x14],0
    ENQ_REG KSLOT_SCONV4_COMMIT, (48 * 26 * 256), 256, 0, r10d
    pop rbx
    ret

; dispatch_loop_ctrl(rdi = dst_h, rsi = src_h, rdx = msg_f32, rcx = loop_ptr, r8d = ctrl_idx)
dispatch_loop_ctrl:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    mov r14,rcx
    mov r10d,r8d
    mov r11d,[g_cur_B]
    mov rdi,[g_act]

    ALLOC_KA r9
    lea rax,[rdi + ACT_LOOP_Z]
    mov [r9+0x00],rax
    mov [r9+0x08],r12
    mov [r9+0x10],r13
    mov rax,[r14 + IKLoopLayer.ctrl_down + r10*8]
    mov [r9+0x18],rax
    mov [r9+0x20],r11d
    mov dword [r9+0x24],0
    push r10
    push r11
    cmp r11d,IK_MAX_B
    ja .down_pf
    ENQ_REG KSLOT_LOOP_CTRL_DOWN, (64 * 192), 192, 1024, 1
    jmp .down_done
.down_pf:
    lea eax,[r11d + 7]
    shr eax,3
    shl eax,9                   ; ceil(B / 8) * 2 * 256
    ENQ_REG KSLOT_LOOP_CTRL_DOWN, eax, 256, 8192, 1
.down_done:
    pop r11
    pop r10

    mov rdi,[g_act]
    ALLOC_KA r9
    mov [r9+0x00],rbx
    mov [r9+0x08],r12
    mov [r9+0x10],r13
    lea rax,[rdi + ACT_LOOP_Z]
    mov [r9+0x18],rax
    mov rax,[r14 + IKLoopLayer.ctrl_gain + r10*8]
    mov [r9+0x20],rax
    mov rax,[r14 + IKLoopLayer.ctrl_forget + r10*8]
    mov [r9+0x28],rax
    mov [r9+0x30],r11d
    mov dword [r9+0x34],0
    lea eax,[r11d + 31]
    shr eax,5
    imul eax,eax,IK_D_MODEL     ; ceil(B / 32) * 36 * 64
    ENQ_REG KSLOT_LOOP_CTRL_APPLY, eax, 64, 0, 1

    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Helper: compute sconv4 flags and grid_x for (dyn_bit=edi, C=esi, ch_off=edx, il_slot=ecx)
; Returns: eax = flags, r10d = grid_x, r11 = hist_out (0 unless g_fwd_spec != 0)
sconv4_mode_params:
    mov eax,edi
    xor r11d,r11d
    cmp dword [g_fwd_spec],0
    jne .spec_hist
    or eax,2                    ; write_state = 1
    mov r10d,esi
    cmp dword [g_fwd_cb],0
    je .chk_pf_slice
    or eax,4                    ; cb_per_row = 1
    imul r10d,[g_cur_B]
    ret
.chk_pf_slice:
    mov r8d,[g_cur_B]
    cmp r8d,IK_MAX_B
    jbe .done
    add r8d,31
    shr r8d,5
    imul r10d,r8d               ; ceil(B / 32) * C
    ret
.spec_hist:
    or eax,8                    ; save_hist8 = 1, write_state = 0
    mov r10d,esi
    cmp dword [g_fwd_cb],0
    je .spec_hist_solo
    mov r8d,[g_cb_spec_k]
    shl r8d,8
    or eax,16                   ; cb_spec_grp = 1
    or eax,r8d
    imul r10d,[g_cb_spec_m]
.spec_hist_solo:
    mov r11d,ecx
    imul r11,r11,IK_CONV_CH
    add r11,rdx
    shl r11,5                   ; (il_slot * 6656 + ch_off) * 32
    add r11,[g_draft_act]
    add r11,DRAFT_CONV_HIST8
.done:
    ret

; ----------------------------------------------------------------------------
; run_layer(edi = il_slot, esi = ip, edx = n_blk, ecx = has_msg) -> eax = n_blk_out
; ----------------------------------------------------------------------------
run_layer:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [rsp],edi               ; save il_slot on stack

    mov ebx,esi                 ; ebx = ip (0..23)
    mov ebp,edx                 ; ebp = n_blk
    mov r15,[g_act]

    mov eax,esi
    shl eax,8
    lea r12,[g_phys_layers]
    add r12,rax

    mov eax,edi
    shl eax,6
    lea r13,[g_cache_slots]
    add r13,rax

    xor r14d,r14d
    test ecx,ecx
    jz .loop_ptr_ok
    lea eax,[ebx - IK_LOOP_START]
    shl eax,7
    lea r14,[g_loop_layers]
    add r14,rax
.loop_ptr_ok:

    ; 1. Attention inputs (ACT_X stays untouched until post-attn sconv4 adds it in-place)
    test ebx,ebx
    jnz .ip_gt0

    lea rdi,[r15 + ACT_XQ8]
    lea rsi,[r15 + ACT_INP]
    lea rdx,[r15 + ACT_X]
    mov rcx,[r12 + IKPhysLayer.attn_norm_q]
    mov r8d,[g_cur_B]
    call dispatch_rmsnorm_q8
    jmp .attn_qkv

.ip_gt0:
    xor r8d,r8d
    cmp ebx,6
    je .set_save_norm
    cmp ebx,12
    je .set_save_norm
    cmp ebx,18
    jne .save_norm_ok
.set_save_norm:
    mov eax,ebp
    imul rax,rax,IK_STATE_STRIDE
    lea r8,[r15 + ACT_BLK_NORM + rax]
.save_norm_ok:
    mov eax,1
    cmp dword [r12 + IKPhysLayer.is_swa],0
    jne .nq_ok
    mov eax,3
.nq_ok:
    ALLOC_KA r9
    lea rdx,[r15 + ACT_INP]
    mov [r9+0x00],rdx
    lea rdx,[r15 + ACT_BLK_NORM]
    mov [r9+0x08],rdx
    lea rdx,[r15 + ACT_X]
    mov [r9+0x10],rdx
    mov rdx,[r12 + IKPhysLayer.attn_res_query]
    mov [r9+0x18],rdx
    mov [r9+0x20],r8
    mov ecx,[g_cur_B]
    mov [r9+0x28],ecx
    mov [r9+0x2C],ebp
    mov [r9+0x30],eax
    mov dword [r9+0x34],0
    shl ecx,8
    ENQ_REG KSLOT_ATTN_RES_MIX, ecx, 256, 256, 1

    test r14,r14
    jz .after_attn_msg

    ALLOC_KA r9
    lea rax,[r15 + ACT_MSG]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_BANK_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_BANK_NORM + IK_STATE_STRIDE]
    mov [r9+0x10],rax
    mov rax,[r14 + IKLoopLayer.msg_query]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    mov ecx,[g_cur_B]
    mov [r9+0x28],ecx
    mov dword [r9+0x2C],1
    mov dword [r9+0x30],4
    mov dword [r9+0x34],1
    shl ecx,8
    ENQ_REG KSLOT_ATTN_RES_MIX, ecx, 256, 256, 0

    ; Reverse order j = 2, 1, 0 preserves SWA ACT_INP[0] until j=0 writes it
    lea rdi,[r15 + ACT_INP + 2 * IK_STATE_STRIDE]
    lea rsi,[r15 + ACT_INP]
    cmp dword [r12 + IKPhysLayer.is_swa],0
    jne .ctrl_j2_src_ok
    mov rsi,rdi
.ctrl_j2_src_ok:
    lea rdx,[r15 + ACT_MSG + 2 * IK_STATE_STRIDE]
    mov rcx,r14
    mov r8d,2
    call dispatch_loop_ctrl

    lea rdi,[r15 + ACT_INP + 1 * IK_STATE_STRIDE]
    lea rsi,[r15 + ACT_INP]
    cmp dword [r12 + IKPhysLayer.is_swa],0
    jne .ctrl_j1_src_ok
    mov rsi,rdi
.ctrl_j1_src_ok:
    lea rdx,[r15 + ACT_MSG + 1 * IK_STATE_STRIDE]
    mov rcx,r14
    mov r8d,1
    call dispatch_loop_ctrl

    lea rdi,[r15 + ACT_INP]
    mov rsi,rdi
    lea rdx,[r15 + ACT_MSG]
    mov rcx,r14
    xor r8d,r8d
    call dispatch_loop_ctrl

.after_attn_msg:
    cmp dword [r12 + IKPhysLayer.is_swa],0
    je .norm_3way
    test r14,r14
    jnz .norm_3way

    lea rdi,[r15 + ACT_XQ8]
    lea rsi,[r15 + ACT_INP]
    mov rdx,rsi
    mov rcx,[r12 + IKPhysLayer.attn_norm_q]
    mov r8d,[g_cur_B]
    call dispatch_rmsnorm_q8
    jmp .attn_qkv

.norm_3way:
    lea rdi,[r15 + ACT_XQ8]
    lea rsi,[r15 + ACT_INP]
    mov rdx,rsi
    mov rcx,[r12 + IKPhysLayer.attn_norm_q]
    mov r8d,[g_cur_B]
    call dispatch_rmsnorm_q8

    lea rdi,[r15 + ACT_XQ8 + IK_XQ8_PLANE]
    lea rsi,[r15 + ACT_INP + IK_STATE_STRIDE]
    mov rdx,rsi
    mov rcx,[r12 + IKPhysLayer.attn_norm_k]
    mov r8d,[g_cur_B]
    call dispatch_rmsnorm_q8_nb

    lea rdi,[r15 + ACT_XQ8 + 2 * IK_XQ8_PLANE]
    lea rsi,[r15 + ACT_INP + 2 * IK_STATE_STRIDE]
    mov rdx,rsi
    mov rcx,[r12 + IKPhysLayer.attn_norm_v]
    mov r8d,[g_cur_B]
    call dispatch_rmsnorm_q8_nb

    ; 3. Q, K, V, R, Gate projections
.attn_qkv:
    cmp dword [r12 + IKPhysLayer.is_swa],0
    je .qkv_3way
    test r14,r14
    jnz .qkv_3way

    lea rdi,[r15 + ACT_QRGKV]
    mov rsi,[r12 + IKPhysLayer.attn_qrgkv]
    lea rdx,[r15 + ACT_XQ8]
    mov ecx,IK_QRGKV_DIM
    mov r8d,IK_D_MODEL
    mov r10d,IK_QRGKV_STRIDE
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm
    jmp .attn_sinks

.qkv_3way:
    lea rdi,[r15 + ACT_QRGKV]
    mov rsi,[r12 + IKPhysLayer.attn_qrgkv]
    lea rdx,[r15 + ACT_XQ8]
    mov ecx,IK_QRG_DIM
    mov r8d,IK_D_MODEL
    mov r10d,IK_QRGKV_STRIDE
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm

    lea rdi,[r15 + ACT_QRGKV + IK_OFF_K * 4]
    mov rsi,[r12 + IKPhysLayer.attn_qrgkv]
    add rsi,IK_OFF_K * IK_D_Q8_0_BYTES
    lea rdx,[r15 + ACT_XQ8 + IK_XQ8_PLANE]
    mov ecx,IK_KV_DIM
    mov r8d,IK_D_MODEL
    mov r10d,IK_QRGKV_STRIDE
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm_nb

    lea rdi,[r15 + ACT_QRGKV + IK_OFF_V * 4]
    mov rsi,[r12 + IKPhysLayer.attn_qrgkv]
    add rsi,IK_OFF_V * IK_D_Q8_0_BYTES
    lea rdx,[r15 + ACT_XQ8 + 2 * IK_XQ8_PLANE]
    mov ecx,IK_KV_DIM
    mov r8d,IK_D_MODEL
    mov r10d,IK_QRGKV_STRIDE
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm_nb

    ; 4. Sinks & dynamic conv projections (independent of QKV outputs)
.attn_sinks:
    lea rdi,[r15 + ACT_SINKS]
    mov rsi,[r12 + IKPhysLayer.attn_sink_proj]
    lea rdx,[r15 + ACT_INP]
    mov ecx,IK_N_HEAD
    mov r8d,1
    call dispatch_gemv_small_nb

    cmp dword [r12 + IKPhysLayer.is_swa],0
    jne .short_conv_kv

    lea rdi,[r15 + ACT_DYN_K]
    mov rsi,[r12 + IKPhysLayer.attn_k_conv_proj]
    lea rdx,[r15 + ACT_INP + IK_STATE_STRIDE]
    mov ecx,32
    mov r8d,1
    call dispatch_gemv_small_nb

    lea rdi,[r15 + ACT_DYN_V]
    mov rsi,[r12 + IKPhysLayer.attn_v_conv_proj]
    lea rdx,[r15 + ACT_INP + 2 * IK_STATE_STRIDE]
    mov ecx,32
    mov r8d,1
    call dispatch_gemv_small_nb

    ; 5. Short conv K & V (80B kernarg with hist_out)
.short_conv_kv:
    xor edi,edi
    cmp dword [r12 + IKPhysLayer.is_swa],0
    jne .sc_k_dyn_ok
    mov edi,1
.sc_k_dyn_ok:
    mov esi,IK_KV_DIM
    mov edx,IK_CONV_OFF_K
    mov ecx,[rsp]
    call sconv4_mode_params

    xor rdx,rdx
    cmp dword [r12 + IKPhysLayer.is_swa],0
    jne .sc_k_dp_ok
    lea rdx,[r15 + ACT_DYN_K]
.sc_k_dp_ok:
    ALLOC_KA r9
    lea r8,[r15 + ACT_K_CONV]
    mov [r9+0x00],r8
    lea r8,[r15 + ACT_QRGKV + IK_OFF_K * 4]
    mov [r9+0x08],r8
    mov r8,[r12 + IKPhysLayer.attn_k_conv]
    mov [r9+0x10],r8
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov r8,[r13 + IKCacheSlot.conv_state]
    mov [r9+0x28],r8
    lea r8,[r15 + ACT_SLOT_IDS]
    mov [r9+0x30],r8
    mov r8d,[g_cur_B]
    mov [r9+0x38],r8d
    mov dword [r9+0x3C],IK_KV_DIM
    mov dword [r9+0x40],IK_QRGKV_STRIDE
    mov [r9+0x44],eax
    mov [r9+0x48],r11
    ENQ_REG KSLOT_SCONV4, r10d, 256, 0, 1

    xor edi,edi
    cmp dword [r12 + IKPhysLayer.is_swa],0
    jne .sc_v_dyn_ok
    mov edi,1
.sc_v_dyn_ok:
    mov esi,IK_KV_DIM
    mov edx,IK_CONV_OFF_V
    mov ecx,[rsp]
    call sconv4_mode_params

    xor rdx,rdx
    cmp dword [r12 + IKPhysLayer.is_swa],0
    jne .sc_v_dp_ok
    lea rdx,[r15 + ACT_DYN_V]
.sc_v_dp_ok:
    ALLOC_KA r9
    lea r8,[r15 + ACT_V_CONV]
    mov [r9+0x00],r8
    lea r8,[r15 + ACT_QRGKV + IK_OFF_V * 4]
    mov [r9+0x08],r8
    mov r8,[r12 + IKPhysLayer.attn_v_conv]
    mov [r9+0x10],r8
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov r8,[r13 + IKCacheSlot.conv_state]
    add r8,IK_CONV_OFF_V * 12
    mov [r9+0x28],r8
    lea r8,[r15 + ACT_SLOT_IDS]
    mov [r9+0x30],r8
    mov r8d,[g_cur_B]
    mov [r9+0x38],r8d
    mov dword [r9+0x3C],IK_KV_DIM
    mov dword [r9+0x40],IK_QRGKV_STRIDE
    mov [r9+0x44],eax
    mov [r9+0x48],r11
    ENQ_REG KSLOT_SCONV4, r10d, 256, 0, 0

    ; 6. QKVR prep + F16 KV cache store
    ALLOC_KA r9
    lea rax,[r15 + ACT_QRGKV]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_K_CONV]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_V_CONV]
    mov [r9+0x10],rax
    mov rax,[r12 + IKPhysLayer.attn_q_clip]
    mov [r9+0x18],rax
    mov rax,[r12 + IKPhysLayer.attn_rel_clip]
    mov [r9+0x20],rax
    mov rax,[r13 + IKCacheSlot.k_cache]
    mov [r9+0x28],rax
    mov rax,[r13 + IKCacheSlot.v_cache]
    mov [r9+0x30],rax
    mov rax,[r13 + IKCacheSlot.kv_seq_stride]
    mov [r9+0x38],rax
    lea rax,[r15 + ACT_POS]
    mov [r9+0x40],rax
    lea rax,[r15 + ACT_SLOT_IDS]
    mov [r9+0x48],rax
    mov eax,[g_cur_B]
    mov [r9+0x50],eax
    mov edx,[r12 + IKPhysLayer.is_swa]
    cmp dword [g_fwd_cb],0
    je .qkvr_fl_ok
    or edx,2
.qkvr_fl_ok:
    mov [r9+0x54],edx
    imul eax,eax,40 * 128
    cmp dword [g_kv8],0
    jne .qkvr_kv8
    ENQ_REG KSLOT_QKVR_PREP, eax, 128, 512, 1
    jmp .qkvr_done
.qkvr_kv8:
    ENQ_REG KSLOT_QKVR_PREP_KV8, eax, 128, 512, 1
.qkvr_done:

    ; 7. Attention + output gate -> ACT_ATTN_Q8
    mov eax,[g_cur_B]
    cmp dword [g_fwd_cb],0
    jne .attn_dec_go
    cmp eax,IK_MAX_B
    ja .attn_prefill
.attn_dec_go:

    ; Compute max kv_len across active rows
    cmp dword [g_fwd_cb],0
    jne .kvlen_cb
    mov edx,[g_cur_pos0]
    add edx,eax
    jmp .kvlen_clamp
.kvlen_cb:
    xor edx,edx
    xor ecx,ecx
.kvl_lp:
    cmp ecx,eax
    jae .kvlen_clamp
    mov r8d,[b_row_pos + rcx*4]
    inc r8d
    cmp r8d,edx
    cmova edx,r8d
    inc ecx
    jmp .kvl_lp
.kvlen_clamp:
    cmp dword [r12 + IKPhysLayer.is_swa],0
    je .skv_full
    cmp edx,IK_SWA_WINDOW
    jbe .skv_full
    mov edx,IK_SWA_WINDOW
.skv_full:
    mov ecx,64
    lea r8d,[edx + 63]
    shr r8d,6
    cmp dword [r12 + IKPhysLayer.is_swa],0
    je .skv_chk_max
    cmp dword [g_fwd_cb],0
    jne .skv_chk_max
    cmp dword [g_cur_B],1
    jbe .skv_chk_max
    cmp edx,512
    jbe .skv_chk_max
    mov ecx,32
    lea r8d,[edx + 31]
    shr r8d,5
.skv_chk_max:
    cmp r8d,IK_SPLITKV_MAX_C
    jbe .skv_ok
    lea ecx,[edx + IK_SPLITKV_MAX_C - 1]
    shr ecx,6
    lea eax,[edx + ecx - 1]
    xor edx,edx
    div ecx
    mov r8d,eax
.skv_ok:
    push r8
    ALLOC_KA r9
    lea rax,[r15 + ACT_SPLITKV_O]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_SPLITKV_ML]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_QRGKV]
    mov [r9+0x10],rax
    mov rax,[r12 + IKPhysLayer.attn_rel_bias]
    mov [r9+0x18],rax
    mov rax,[r13 + IKCacheSlot.k_cache]
    mov [r9+0x20],rax
    mov rax,[r13 + IKCacheSlot.v_cache]
    mov [r9+0x28],rax
    mov rax,[r13 + IKCacheSlot.kv_seq_stride]
    mov [r9+0x30],rax
    lea rax,[r15 + ACT_POS]
    mov [r9+0x38],rax
    lea rax,[r15 + ACT_SLOT_IDS]
    mov [r9+0x40],rax
    mov eax,[g_cur_B]
    mov [r9+0x48],eax
    mov [r9+0x4C],r8d
    mov [r9+0x50],ecx
    mov edx,[r12 + IKPhysLayer.is_swa]
    cmp dword [g_fwd_cb],0
    jne .dec_fl_cb
    or edx,4                    ; bit 2: grp8_wg (8 tokens/WG sharing 1x KV load)
    jmp .dec_fl_ok
.dec_fl_cb:
    cmp dword [g_fwd_spec],0
    je .dec_fl_cb_plain
    mov eax,[g_cb_spec_k]
    shl eax,8
    or edx,8                    ; bit 3: cb_spec_grp (K tokens/WG sharing 1x KV load)
    or edx,eax
    jmp .dec_fl_ok
.dec_fl_cb_plain:
    or edx,2
.dec_fl_ok:
    mov [r9+0x54],edx
    mov eax,[g_cur_B]
    cmp dword [g_fwd_cb],0
    jne .dec_ng_cb
    add eax,7
    shr eax,3
    jmp .dec_ng_ok
.dec_ng_cb:
    cmp dword [g_fwd_spec],0
    je .dec_ng_ok
    mov eax,[g_cb_spec_m]
.dec_ng_ok:
    imul eax,r8d
    imul eax,eax,8 * 96
    cmp dword [g_kv8],0
    jne .dec_s1_kv8
    ENQ_REG KSLOT_ATTN_DEC_S1, eax, 96, 0, 1
    jmp .dec_s1_done
.dec_s1_kv8:
    ENQ_REG KSLOT_ATTN_DEC_S1_KV8, eax, 96, 0, 1
.dec_s1_done:
    pop r8

    ALLOC_KA r9
    lea rax,[r15 + ACT_ATTN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_SPLITKV_O]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_SPLITKV_ML]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_QRGKV]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_SINKS]
    mov [r9+0x20],rax
    mov eax,[g_cur_B]
    mov [r9+0x28],eax
    mov [r9+0x2C],r8d
    imul eax,eax,IK_N_HEAD * 128
    ENQ_REG KSLOT_ATTN_DEC_S2, eax, 128, 512, 1
    jmp .attn_oproj

.attn_prefill:
    ; Single-slot prefill: offset k_cache/v_cache by g_cur_slot0 * kv_seq_stride
    mov ecx,[g_cur_slot0]
    imul rcx,[r13 + IKCacheSlot.kv_seq_stride]
    ALLOC_KA r9
    lea rdx,[r15 + ACT_ATTN_Q8]
    mov [r9+0x00],rdx
    lea rdx,[r15 + ACT_QRGKV]
    mov [r9+0x08],rdx
    mov rdx,[r12 + IKPhysLayer.attn_rel_bias]
    mov [r9+0x10],rdx
    lea rdx,[r15 + ACT_SINKS]
    mov [r9+0x18],rdx
    mov rdx,[r13 + IKCacheSlot.k_cache]
    add rdx,rcx
    mov [r9+0x20],rdx
    mov rdx,[r13 + IKCacheSlot.v_cache]
    add rdx,rcx
    mov [r9+0x28],rdx
    mov [r9+0x30],eax
    mov edx,[g_cur_pos0]
    mov [r9+0x34],edx
    mov edx,[r12 + IKPhysLayer.is_swa]
    mov [r9+0x38],edx
    mov dword [r9+0x3C],0
    add eax,31
    shr eax,5
    imul eax,eax,1536
    cmp dword [g_kv8],0
    jne .attn_pf_kv8
    cmp dword [g_wmma_i8],1
    je .attn_pf_i8
    ENQ_REG KSLOT_ATTN_WMMA_PF, eax, 192, 12288, 1
    jmp .attn_oproj
.attn_pf_i8:
    ENQ_REG KSLOT_ATTN_WMMA_PF_I8, eax, 192, 12288, 1
    jmp .attn_oproj
.attn_pf_kv8:
    mov edx,[r13 + IKCacheSlot.kv_cap]
    mov [r9+0x3C],edx
    cmp dword [g_wmma_i8],1
    je .attn_pf_i8_kv8
    ENQ_REG KSLOT_ATTN_WMMA_PF_KV8, eax, 192, 12288, 1
    jmp .attn_oproj
.attn_pf_i8_kv8:
    ENQ_REG KSLOT_ATTN_WMMA_PF_I8_KV8, eax, 192, 12288, 1

    ; 8. Attention O-proj + post-conv + conditional residual
.attn_oproj:
    lea rdi,[r15 + ACT_ATTN_POST]
    mov rsi,[r12 + IKPhysLayer.attn_o]
    lea rdx,[r15 + ACT_ATTN_Q8]
    mov ecx,IK_D_MODEL
    mov r8d,IK_Q_DIM
    mov r10d,IK_D_MODEL * 4
    mov r11d,IK_Q_Q8_BYTES
    call dispatch_q8_mm

    lea r8,[r15 + ACT_X]
    test ebx,ebx
    jz .block_start
    cmp ebx,6
    je .block_start
    cmp ebx,12
    je .block_start
    cmp ebx,18
    jne .post_attn_conv
.block_start:
    xor r8d,r8d
    inc ebp
.post_attn_conv:
    push r8
    xor edi,edi
    mov esi,IK_D_MODEL
    mov edx,IK_CONV_OFF_APOST
    mov ecx,[rsp + 8]
    call sconv4_mode_params
    pop r8

    ALLOC_KA r9
    lea rdx,[r15 + ACT_X]
    mov [r9+0x00],rdx
    lea rdx,[r15 + ACT_ATTN_POST]
    mov [r9+0x08],rdx
    mov rdx,[r12 + IKPhysLayer.attn_post_conv]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov [r9+0x20],r8
    mov rdx,[r13 + IKCacheSlot.conv_state]
    add rdx,IK_CONV_OFF_APOST * 12
    mov [r9+0x28],rdx
    lea rdx,[r15 + ACT_SLOT_IDS]
    mov [r9+0x30],rdx
    mov edx,[g_cur_B]
    mov [r9+0x38],edx
    mov dword [r9+0x3C],IK_D_MODEL
    mov dword [r9+0x40],IK_D_MODEL * 4
    mov [r9+0x44],eax
    mov [r9+0x48],r11
    ENQ_REG KSLOT_SCONV4, r10d, 256, 0, 1

    ; 9. MoE FFN (ACT_X stays untouched until post-FFN sconv4 adds it in-place)
    ALLOC_KA r9
    lea rax,[r15 + ACT_INP]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_BLK_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_X]
    mov [r9+0x10],rax
    mov rax,[r12 + IKPhysLayer.ffn_res_query]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    mov eax,[g_cur_B]
    mov [r9+0x28],eax
    mov [r9+0x2C],ebp
    mov dword [r9+0x30],1
    mov dword [r9+0x34],0
    shl eax,8
    ENQ_REG KSLOT_ATTN_RES_MIX, eax, 256, 256, 1

    test r14,r14
    jz .ffn_norm
    lea rdi,[r15 + ACT_INP]
    mov rsi,rdi
    lea rdx,[r15 + ACT_MSG + 3 * IK_STATE_STRIDE]
    mov rcx,r14
    mov r8d,3
    call dispatch_loop_ctrl

.ffn_norm:
    lea rdi,[r15 + ACT_XQ8]
    lea rsi,[r15 + ACT_INP]
    mov rdx,rsi
    mov rcx,[r12 + IKPhysLayer.ffn_norm]
    mov r8d,[g_cur_B]
    call dispatch_rmsnorm_q8

    lea rdi,[r15 + ACT_ROUTER_LOGITS]
    mov rsi,[r12 + IKPhysLayer.ffn_gate_inp]
    lea rdx,[r15 + ACT_INP]
    mov ecx,IK_N_EXP
    xor r8d,r8d
    call dispatch_gemv_small

    ; Split MoE: B <= 8 deduplicated B8_SR vs B >= 9 grouped-expert WMMA prefill
    mov eax,[g_cur_B]
    cmp eax,8
    ja .moe_prefill

    ALLOC_KA r9
    lea rdx,[r15 + ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[r15 + ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[r15 + ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    mov rdx,[r12 + IKPhysLayer.exp_probs_b]
    mov [r9+0x18],rdx
    lea rdx,[r15 + ACT_MOE_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[r15 + ACT_MOE_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[r15 + ACT_MOE_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov [r9+0x38],eax
    mov dword [r9+0x3C],0
    ENQ_REG KSLOT_ROUTER_DEDUP_IK, 256, 256, 512, 1

    cmp dword [r12 + IKPhysLayer.is_nvfp4],0
    je .moe_b8_q5k_q8

    ALLOC_KA r9
    lea rax,[r15 + ACT_MOE_MID_Q8]
    mov [r9+0x00],rax
    mov rax,[r12 + IKPhysLayer.ffn_gu_exps]
    mov [r9+0x08],rax
    mov rax,[r12 + IKPhysLayer.ffn_gu_scale]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_XQ8]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_MOE_UNIQ_IDS]
    mov [r9+0x20],rax
    lea rax,[r15 + ACT_MOE_UNIQ_MASK]
    mov [r9+0x28],rax
    lea rax,[r15 + ACT_MOE_UNIQ_SLOTS]
    mov [r9+0x30],rax
    lea rax,[r15 + ACT_UE4M3_LUT]
    mov [r9+0x38],rax
    mov eax,[g_cur_B]
    shl eax,3                   ; max_u = B * 8 (<= 64)
    mov [r9+0x40],eax
    mov dword [r9+0x44],0
    imul eax,eax,36 * 256
    ENQ_REG KSLOT_MOE_GU_NVFP4_B8, eax, 256, 2048, 1

    ALLOC_KA r9
    lea rax,[r15 + ACT_MOE_PART]
    mov [r9+0x00],rax
    mov rax,[r12 + IKPhysLayer.ffn_dn_exps]
    mov [r9+0x08],rax
    mov rax,[r12 + IKPhysLayer.ffn_dn_scale]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_MOE_MID_Q8]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_MOE_UNIQ_IDS]
    mov [r9+0x20],rax
    lea rax,[r15 + ACT_MOE_UNIQ_MASK]
    mov [r9+0x28],rax
    lea rax,[r15 + ACT_MOE_UNIQ_SLOTS]
    mov [r9+0x30],rax
    lea rax,[r15 + ACT_TOPK_W]
    mov [r9+0x38],rax
    lea rax,[r15 + ACT_UE4M3_LUT]
    mov [r9+0x40],rax
    mov eax,[g_cur_B]
    shl eax,3
    mov [r9+0x48],eax
    mov dword [r9+0x4C],0
    imul eax,eax,72 * 128
    ENQ_REG KSLOT_MOE_DN_NVFP4_B8, eax, 128, 1024, 1
    jmp .moe_red

.moe_b8_q5k_q8:
    ALLOC_KA r9
    lea rax,[r15 + ACT_MOE_MID_Q8]
    mov [r9+0x00],rax
    mov rax,[r12 + IKPhysLayer.ffn_gu_exps]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_XQ8]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_MOE_UNIQ_IDS]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_MOE_UNIQ_MASK]
    mov [r9+0x20],rax
    lea rax,[r15 + ACT_MOE_UNIQ_SLOTS]
    mov [r9+0x28],rax
    mov eax,[g_cur_B]
    shl eax,3
    mov [r9+0x30],eax
    mov dword [r9+0x34],0
    imul eax,eax,36 * 256
    ENQ_REG KSLOT_MOE_GU_Q5K_B8, eax, 256, 1024, 1

    ALLOC_KA r9
    lea rax,[r15 + ACT_MOE_PART]
    mov [r9+0x00],rax
    mov rax,[r12 + IKPhysLayer.ffn_dn_exps]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_MOE_MID_Q8]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_MOE_UNIQ_IDS]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_MOE_UNIQ_MASK]
    mov [r9+0x20],rax
    lea rax,[r15 + ACT_MOE_UNIQ_SLOTS]
    mov [r9+0x28],rax
    lea rax,[r15 + ACT_TOPK_W]
    mov [r9+0x30],rax
    mov eax,[g_cur_B]
    shl eax,3
    mov [r9+0x38],eax
    mov dword [r9+0x3C],0
    imul eax,eax,72 * 128
    ENQ_REG KSLOT_MOE_DN_Q8_B8, eax, 128, 0, 1
    jmp .moe_red

.moe_prefill:
    ALLOC_KA r9
    lea rax,[r15 + ACT_TOPK_IDS]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_TOPK_W]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_ROUTER_LOGITS]
    mov [r9+0x10],rax
    mov rax,[r12 + IKPhysLayer.exp_probs_b]
    mov [r9+0x18],rax
    mov eax,[g_cur_B]
    mov [r9+0x20],eax
    mov dword [r9+0x24],0
    shl eax,7
    ENQ_REG KSLOT_ROUTER_IK, eax, 128, 512, 1

    ALLOC_KA r9
    lea rax,[r15 + ACT_TOPK_IDS]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_MOE_EXP_CNT]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_MOE_EXP_CNT + 0x1000]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_MOE_SORTED]
    mov [r9+0x18],rax
    mov eax,[g_cur_B]
    mov [r9+0x20],eax
    mov dword [r9+0x24],0
    ENQ_REG KSLOT_MOE_GROUP_TOKENS, 128, 128, 1024, 1

    cmp dword [r12 + IKPhysLayer.is_nvfp4],0
    je .moe_pf_q5k_q8

    ALLOC_KA r9
    lea rax,[r15 + ACT_MOE_MID_Q8]
    mov [r9+0x00],rax
    mov rax,[r12 + IKPhysLayer.ffn_gu_exps]
    mov [r9+0x08],rax
    mov rax,[r12 + IKPhysLayer.ffn_gu_scale]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_XQ8]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_MOE_EXP_CNT]
    mov [r9+0x20],rax
    lea rax,[r15 + ACT_MOE_EXP_CNT + 0x1000]
    mov [r9+0x28],rax
    lea rax,[r15 + ACT_MOE_SORTED]
    mov [r9+0x30],rax
    lea rax,[r15 + ACT_UE4M3_LUT]
    mov [r9+0x38],rax
    ENQ_REG KSLOT_MOE_GU_NVFP4_PF, (128 * 36 * 128), 128, 11264, 1

    ALLOC_KA r9
    lea rax,[r15 + ACT_MOE_PART]
    mov [r9+0x00],rax
    mov rax,[r12 + IKPhysLayer.ffn_dn_exps]
    mov [r9+0x08],rax
    mov rax,[r12 + IKPhysLayer.ffn_dn_scale]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_MOE_MID_Q8]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_TOPK_W]
    mov [r9+0x20],rax
    lea rax,[r15 + ACT_MOE_EXP_CNT]
    mov [r9+0x28],rax
    lea rax,[r15 + ACT_MOE_EXP_CNT + 0x1000]
    mov [r9+0x30],rax
    lea rax,[r15 + ACT_MOE_SORTED]
    mov [r9+0x38],rax
    lea rax,[r15 + ACT_UE4M3_LUT]
    mov [r9+0x40],rax
    ENQ_REG KSLOT_MOE_DN_NVFP4_PF, (128 * 36 * 128), 128, 11264, 1
    jmp .moe_red

.moe_pf_q5k_q8:
    ALLOC_KA r9
    lea rax,[r15 + ACT_MOE_MID_Q8]
    mov [r9+0x00],rax
    mov rax,[r12 + IKPhysLayer.ffn_gu_exps]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_XQ8]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_MOE_EXP_CNT]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_MOE_EXP_CNT + 0x1000]
    mov [r9+0x20],rax
    lea rax,[r15 + ACT_MOE_SORTED]
    mov [r9+0x28],rax
    ENQ_REG KSLOT_MOE_GU_Q5K_PF, (128 * 36 * 128), 128, 11008, 1

    ALLOC_KA r9
    lea rax,[r15 + ACT_MOE_PART]
    mov [r9+0x00],rax
    mov rax,[r12 + IKPhysLayer.ffn_dn_exps]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_MOE_MID_Q8]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_TOPK_W]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_MOE_EXP_CNT]
    mov [r9+0x20],rax
    lea rax,[r15 + ACT_MOE_EXP_CNT + 0x1000]
    mov [r9+0x28],rax
    lea rax,[r15 + ACT_MOE_SORTED]
    mov [r9+0x30],rax
    ENQ_REG KSLOT_MOE_DN_Q8_PF, (128 * 36 * 128), 128, 10240, 1

.moe_red:
    ALLOC_KA r9
    lea rax,[r15 + ACT_MOE_OUT]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_MOE_PART]
    mov [r9+0x08],rax
    mov eax,[g_cur_B]
    mov [r9+0x10],eax
    mov dword [r9+0x14],0
    imul eax,eax,9 * 256
    ENQ_REG KSLOT_MOE_REDUCE, eax, 256, 0, 1

    xor edi,edi
    mov esi,IK_D_MODEL
    mov edx,IK_CONV_OFF_FPOST
    mov ecx,[rsp]
    call sconv4_mode_params

    ALLOC_KA r9
    lea rdx,[r15 + ACT_X]
    mov [r9+0x00],rdx
    lea rdx,[r15 + ACT_MOE_OUT]
    mov [r9+0x08],rdx
    mov rdx,[r12 + IKPhysLayer.ffn_post_conv]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    lea rdx,[r15 + ACT_X]
    mov [r9+0x20],rdx
    mov rdx,[r13 + IKCacheSlot.conv_state]
    add rdx,IK_CONV_OFF_FPOST * 12
    mov [r9+0x28],rdx
    lea rdx,[r15 + ACT_SLOT_IDS]
    mov [r9+0x30],rdx
    mov edx,[g_cur_B]
    mov [r9+0x38],edx
    mov dword [r9+0x3C],IK_D_MODEL
    mov dword [r9+0x40],IK_D_MODEL * 4
    mov [r9+0x44],eax
    mov [r9+0x48],r11
    ENQ_REG KSLOT_SCONV4, r10d, 256, 0, 1

    mov eax,ebp
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

prepare_next_loop_pass:
    push r15
    mov r15,[g_act]

    lea rdi,[r15 + ACT_BANK_NORM]
    lea rsi,[r15 + ACT_BLK_NORM + 2 * IK_STATE_STRIDE]
    mov edx,[g_cur_B]
    imul edx,edx,IK_D_MODEL
    call dispatch_copy_f32

    xor edi,edi
    lea rsi,[r15 + ACT_BANK_NORM + IK_STATE_STRIDE]
    lea rdx,[r15 + ACT_X]
    xor ecx,ecx
    mov r8d,[g_cur_B]
    call dispatch_rmsnorm_q8_nb

    lea rdi,[r15 + ACT_X]
    lea rsi,[r15 + ACT_PRELUDE]
    mov edx,[g_cur_B]
    imul edx,edx,IK_D_MODEL
    call dispatch_copy_f32

    pop r15
    ret

; ----------------------------------------------------------------------------
; inkling2_forward(edi = B, esi = pos0, edx = want_lm, ecx = slot0)
;   Uses g_fwd_cb, g_fwd_spec, g_save_taps, g_want_sample, g_cur_samp.
; ----------------------------------------------------------------------------
inkling2_forward:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov [g_cur_B],edi
    mov [g_cur_pos0],esi
    mov [g_want_lm],edx
    mov [g_cur_slot0],ecx
    mov r15,[g_act]

    mov rax,[g_arena]
    add rax,ARENA_KA_BASE
    mov [g_ka_ptr],rax

    ; Populate ACT_POS and ACT_SLOT_IDS
    cmp dword [g_fwd_cb],0
    jne .meta_cb
    lea r8,[r15 + ACT_POS]
    xor r9d,r9d
.pos_lp:
    cmp r9d,edi
    jae .pos_done
    lea eax,[esi + r9d]
    mov [r8 + r9*4],eax
    inc r9d
    jmp .pos_lp
.pos_done:
    lea r8,[r15 + ACT_SLOT_IDS]
    mov [r8],ecx
    jmp .meta_done

.meta_cb:
    lea r8,[r15 + ACT_POS]
    lea r10,[r15 + ACT_SLOT_IDS]
    xor r9d,r9d
.cb_m_lp:
    cmp r9d,edi
    jae .meta_done
    mov eax,[b_row_pos + r9*4]
    mov [r8 + r9*4],eax
    mov eax,[b_row_slot + r9*4]
    mov [r10 + r9*4],eax
    inc r9d
    jmp .cb_m_lp
.meta_done:

    ; 1. Embedding + token_embd_norm (1e-6) -> ACT_X (GPU k_embed_toks)
    lea rdi,[r15 + ACT_X]
    lea rsi,[b_tok_ids]
    mov edx,[g_cur_B]
    call dispatch_embed_toks

    ; 2. Pre-norm h0 -> ACT_BLK_NORM[0]
    xor edi,edi
    lea rsi,[r15 + ACT_BLK_NORM]
    lea rdx,[r15 + ACT_X]
    xor ecx,ecx
    mov r8d,[g_cur_B]
    call dispatch_rmsnorm_q8

    ; 3a. Prelude: ip = 0..5, il = 0..5
    xor ebp,ebp
    xor ebx,ebx
.prelude_lp:
    cmp ebx,IK_LOOP_START
    jae .prelude_done
    cmp ebx,5
    jne .no_tap0
    cmp dword [g_save_taps],0
    je .no_tap0
    lea rdi,[r15 + ACT_TAPS + 0 * IK_TAP_STRIDE]
    lea rsi,[r15 + ACT_X]
    mov edx,[g_cur_B]
    imul edx,edx,IK_D_MODEL
    call dispatch_copy_f32
.no_tap0:
    mov edi,ebx
    mov esi,ebx
    mov edx,ebp
    xor ecx,ecx
    call run_layer
    mov ebp,eax
    inc ebx
    jmp .prelude_lp
.prelude_done:

    lea rdi,[r15 + ACT_PRELUDE]
    lea rsi,[r15 + ACT_X]
    mov edx,[g_cur_B]
    imul edx,edx,IK_D_MODEL
    call dispatch_copy_f32

    ; 3b. Loop Pass 0: ip = 6..17, il = 6..17
    mov ebx,IK_LOOP_START
.pass0_lp:
    cmp ebx,IK_LOOP_END
    jae .pass0_done
    mov edi,ebx
    mov esi,ebx
    mov edx,ebp
    xor ecx,ecx
    call run_layer
    mov ebp,eax
    inc ebx
    jmp .pass0_lp
.pass0_done:

    ; 3c. Loop Pass 1: ip = 6..17, il = 24..35 (tap 1 entering ip=11, visit 23)
    call prepare_next_loop_pass
    mov ebp,1
    mov ebx,IK_LOOP_START
.pass1_lp:
    cmp ebx,IK_LOOP_END
    jae .pass1_done
    cmp ebx,11
    jne .no_tap1
    cmp dword [g_save_taps],0
    je .no_tap1
    lea rdi,[r15 + ACT_TAPS + 1 * IK_TAP_STRIDE]
    lea rsi,[r15 + ACT_X]
    mov edx,[g_cur_B]
    imul edx,edx,IK_D_MODEL
    call dispatch_copy_f32
.no_tap1:
    lea edi,[ebx + IK_N_PHYS - IK_LOOP_START]
    mov esi,ebx
    mov edx,ebp
    mov ecx,1
    call run_layer
    mov ebp,eax
    inc ebx
    jmp .pass1_lp
.pass1_done:

    ; 3d. Loop Pass 2: ip = 6..17, il = 36..47 (tap 2 entering ip=17, visit 41)
    call prepare_next_loop_pass
    mov ebp,1
    mov ebx,IK_LOOP_START
.pass2_lp:
    cmp ebx,IK_LOOP_END
    jae .pass2_done
    cmp ebx,17
    jne .no_tap2
    cmp dword [g_save_taps],0
    je .no_tap2
    lea rdi,[r15 + ACT_TAPS + 2 * IK_TAP_STRIDE]
    lea rsi,[r15 + ACT_X]
    mov edx,[g_cur_B]
    imul edx,edx,IK_D_MODEL
    call dispatch_copy_f32
.no_tap2:
    lea edi,[ebx + IK_N_PHYS + IK_LOOP_LEN - IK_LOOP_START]
    mov esi,ebx
    mov edx,ebp
    mov ecx,1
    call run_layer
    mov ebp,eax
    inc ebx
    jmp .pass2_lp
.pass2_done:

    ; 3e. Postlude: ip = 18..23, il = 18..23
    mov ebx,IK_LOOP_END
.postlude_lp:
    cmp ebx,IK_N_PHYS
    jae .postlude_done
    mov edi,ebx
    mov esi,ebx
    mov edx,ebp
    xor ecx,ecx
    call run_layer
    mov ebp,eax
    inc ebx
    jmp .postlude_lp
.postlude_done:

    ; 4. Final output_res_mix + output_norm (run if want_lm != 0 or save_taps != 0)
    mov eax,[g_want_lm]
    or eax,[g_save_taps]
    jz .kick_sync

    ALLOC_KA r9
    lea rax,[r15 + ACT_INP]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_BLK_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_X]
    mov [r9+0x10],rax
    mov rax,[g_output_res_query]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    mov eax,[g_cur_B]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],4
    mov dword [r9+0x30],1
    mov dword [r9+0x34],0
    shl eax,8
    ENQ_REG KSLOT_ATTN_RES_MIX, eax, 256, 256, 1

    xor edi,edi
    cmp dword [g_want_lm],0
    je .out_q8_ok
    lea rdi,[r15 + ACT_XQ8]
.out_q8_ok:
    xor esi,esi
    cmp dword [g_save_taps],0
    je .out_f32_ok
    lea rsi,[r15 + ACT_TAPS + 3 * IK_TAP_STRIDE]
.out_f32_ok:
    lea rdx,[r15 + ACT_INP]
    mov rcx,[g_output_norm]
    mov r8d,[g_cur_B]
    call dispatch_rmsnorm_q8

    cmp dword [g_want_lm],0
    je .kick_sync

    ; Compute lm_B (r12d) and lm_x_q8 (r13)
    cmp dword [g_want_lm],1
    jne .lm_all_rows
    mov r12d,1
    mov eax,[g_cur_B]
    dec eax
    imul rax,rax,IK_D_Q8_BYTES
    lea r13,[r15 + ACT_XQ8 + rax]
    jmp .lm_select
.lm_all_rows:
    mov r12d,[g_cur_B]
    lea r13,[r15 + ACT_XQ8]

.lm_select:
    ; Use 2-bit head_screen when greedy, enabled, not dumping logits, and lm_B <= 8
    cmp dword [g_want_sample],0
    jne .lm_full
    cmp dword [g_want_logits],0
    jne .lm_full
    cmp dword [cli_no_screen],0
    jne .lm_full
    cmp qword [g_lmh_w2bit],0
    je .lm_full
    cmp r12d,8
    ja .lm_full

    ; Stage 1: k_head_screen_2bit_ik
    ALLOC_KA r9
    lea rax,[r15 + ACT_LM_PVAL]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_LM_PID]
    mov [r9+0x08],rax
    mov rax,[g_lmh_w2bit]
    mov [r9+0x10],rax
    mov [r9+0x18],r13
    mov dword [r9+0x20],IK_VOCAB
    mov dword [r9+0x24],IK_LM_CHUNKS
    mov [r9+0x28],r12d
    mov dword [r9+0x2C],IK_D_Q8_BYTES
    cmp dword [g_wmma_i8],0
    jne .lm_scr_i8
    ENQ_REG KSLOT_HEAD_SCREEN_2BIT, (IK_LM_CHUNKS * 128), 128, 2048, 1
    jmp .lm_scr_done
.lm_scr_i8:
    ENQ_REG KSLOT_HEAD_SCREEN_2BIT_I8, (IK_LM_CHUNKS * 128), 128, 2048, 1
.lm_scr_done:

    ; Stage 2: k_head_pick_toph_ik
    ALLOC_KA r9
    lea rax,[r15 + ACT_LM_PVAL]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_LM_PID]
    mov [r9+0x08],rax
    mov rax,[g_draft_act]
    add rax,DRAFT_HOT_CHUNKS
    mov [r9+0x10],rax
    mov qword [r9+0x18],0
    mov dword [r9+0x20],IK_LM_CHUNKS
    mov dword [r9+0x24],IK_SCREEN_H
    mov [r9+0x28],r12d
    mov dword [r9+0x2C],0
    mov eax,r12d
    shl eax,6                   ; lm_B * 64
    ENQ_REG KSLOT_HEAD_PICK_TOPH, eax, 64, 8704, 1

    ; Stage 3a: parallel k_head_verify_q8_ik -> ACT_LM_PID / ACT_LM_PVAL
    ; sm=3 (P=4H=64) for B=1, sm=2 (P=2H=32) for B=2..3, sm=1 (P=H=16) for B>=4
    mov ecx,1
    mov ebx,IK_SCREEN_H
    cmp r12d,1
    jne .hv_chk23
    mov ecx,3
    mov ebx,IK_SCREEN_H * 4
    jmp .hv_go
.hv_chk23:
    cmp r12d,3
    ja .hv_go
    mov ecx,2
    mov ebx,IK_SCREEN_H * 2
.hv_go:
    shl ecx,1
    or ecx,1                    ; bit0=softcap30 | (split_mode << 1)
    ALLOC_KA r9
    lea rax,[r15 + ACT_LM_PID]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_LM_PVAL]
    mov [r9+0x08],rax
    mov rax,[g_draft_act]
    add rax,DRAFT_HOT_CHUNKS
    mov [r9+0x10],rax
    mov rax,[g_output_w]
    mov [r9+0x18],rax
    mov [r9+0x20],r13
    mov [r9+0x28],r12d
    mov dword [r9+0x2C],IK_SCREEN_H
    mov dword [r9+0x30],IK_VOCAB
    mov [r9+0x34],ecx
    mov eax,r12d
    imul eax,ebx
    shl eax,8
    ENQ_REG KSLOT_HEAD_VERIFY_Q8, eax, 256, 256, 1

    ; Stage 3b: k_argmax_partials (n_chunks = P) -> ARENA_OUT_IDS / ARENA_OUT_VALS
    ALLOC_KA r9
    mov rdx,[g_arena]
    lea rax,[rdx + ARENA_OUT_IDS]
    mov [r9+0x00],rax
    lea rax,[rdx + ARENA_OUT_VALS]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_LM_PVAL]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_LM_PID]
    mov [r9+0x18],rax
    mov [r9+0x20],r12d
    mov [r9+0x24],ebx
    mov eax,r12d
    shl eax,8
    ENQ_REG KSLOT_ARGMAX_PARTIALS, eax, 256, 2048, 1
    jmp .kick_sync

.lm_full:
    ; Slice LM head + argmax/sampling in chunks <= 16 rows (fits ACT_LM_LOGITS[16])
    mov ebp,16                  ; slice_max
%ifdef SERVE_CB
    cmp dword [g_fwd_cb],0
    je .lmf_smax_ok
    cmp dword [g_fwd_spec],0
    je .lmf_smax_ok
    mov eax,16
    xor edx,edx
    div dword [g_cb_spec_k]     ; slots_per_slice = 16 / K
    imul eax,[g_cb_spec_k]
    mov ebp,eax
.lmf_smax_ok:
%endif
    xor r14d,r14d               ; row_off = 0
.lmf_slice_lp:
    cmp r14d,r12d
    jae .kick_sync
    mov ebx,r12d
    sub ebx,r14d
    cmp ebx,ebp
    jbe .lmf_sb_ok
    mov ebx,ebp                 ; ebx = slice_B
.lmf_sb_ok:
    xor r8d,r8d
    cmp dword [g_want_sample],0
    jne .lm_set_logits
    cmp dword [g_want_logits],0
    je .lm_full_go
.lm_set_logits:
    lea r8,[r15 + ACT_LM_LOGITS]
.lm_full_go:
    ALLOC_KA r9
    lea rax,[r15 + ACT_LM_PVAL]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_LM_PID]
    mov [r9+0x08],rax
    mov [r9+0x10],r8
    mov rax,[g_output_w]
    mov [r9+0x18],rax
    imul rax,r14,IK_D_Q8_BYTES
    add rax,r13
    mov [r9+0x20],rax
    mov [r9+0x28],ebx
    mov dword [r9+0x2C],1       ; softcap30
    ENQ_REG KSLOT_LMHEAD_Q8_FULL, (IK_LM_CHUNKS * 128), 128, 2048, 1

    cmp dword [g_want_sample],0
    jne .lm_sample_gpu

    ALLOC_KA r9
    mov rdx,[g_arena]
    lea rax,[rdx + ARENA_OUT_IDS + r14*4]
    mov [r9+0x00],rax
    lea rax,[rdx + ARENA_OUT_VALS + r14*4]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_LM_PVAL]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_LM_PID]
    mov [r9+0x18],rax
    mov [r9+0x20],ebx
    mov dword [r9+0x24],IK_LM_CHUNKS
    mov eax,ebx
    shl eax,8
    ENQ_REG KSLOT_ARGMAX_PARTIALS, eax, 256, 2048, 1
    add r14d,ebx
    jmp .lmf_slice_lp

.lm_sample_gpu:
%ifdef SERVE_CB
    cmp dword [g_fwd_cb],0
    je .lm_sample_single
    cmp dword [g_fwd_spec],0
    jne .lm_sample_cb_spec
    jmp .lm_sample_cb_rows
.lm_sample_single:
%endif
    ; Single-slot sampling (R = lm_B <= 8 rows sharing g_cur_samp)
    ; XOR with an independent domain constant so GPU k_logit_sample draws never collide
    ; with CPU ik_spec_verify_block acceptance uniforms derived from SampParams.rng_state.
    mov rbx,[g_cur_samp]
    mov rdx,[g_arena]
    mov rax,[rbx + SampParams.rng_state]
    mov r10,0x9E3779B97F4A7C15
    mov r8,0x6A09E667F3BCC908
    xor ecx,ecx
.srng_lp:
    cmp ecx,r12d
    jae .srng_done
    mov r9,rax
    xor r9,r8
    mov [rdx + ARENA_SAMP_RNG + rcx*8],r9
    add rax,r10
    inc ecx
    jmp .srng_lp
.srng_done:
    xor r8d,r8d
    cmp dword [g_fwd_spec],0
    je .sdft_ok
    lea r8,[rdx + ARENA_SAMP_DRAFTS]
    xor ecx,ecx
.sdft_lp:
    cmp ecx,IK_N_DRAFT
    jae .sdft_pad
    mov eax,[spec_draft_ids + rcx*4]
    mov [r8 + rcx*4],eax
    inc ecx
    jmp .sdft_lp
.sdft_pad:
    mov dword [r8 + IK_N_DRAFT * 4],0
.sdft_ok:
    sfence
    ALLOC_KA r9
    lea rax,[rdx + ARENA_SAMP_META]
    mov [r9+0x00],rax
    lea rax,[rdx + ARENA_SAMP_PROB]
    mov [r9+0x08],rax
    lea rax,[rdx + ARENA_SAMP_IDX]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_LM_LOGITS]
    mov [r9+0x18],rax
    lea rax,[rdx + ARENA_SAMP_RNG]
    mov [r9+0x20],rax
    mov [r9+0x28],r8
    mov dword [r9+0x30],IK_VOCAB
    mov dword [r9+0x34],IK_VOCAB_PAD128
    mov eax,[rbx + SampParams.temp]
    mov [r9+0x38],eax
    mov eax,[rbx + SampParams.top_p]
    mov [r9+0x3C],eax
    mov eax,[rbx + SampParams.top_k]
    mov [r9+0x40],eax
    mov eax,[rbx + SampParams.min_p]
    mov [r9+0x44],eax
    mov eax,r12d
    shl eax,8
    ENQ_REG KSLOT_LOGIT_SAMPLE, eax, 256, 3072, 1
    jmp .kick_sync

%ifdef SERVE_CB
.lm_sample_cb_spec:
    ; Batched CB spec sampling: slice_B rows = multiple of K, ARENA_SAMP_RNG/DRAFTS pre-filled
    push r12
    push r13
    push rbp
    xor r12d,r12d               ; local_r = 0..slice_B-1 step K
.cbs_sr_lp:
    cmp r12d,ebx
    jae .cbs_sr_done
    lea r13d,[r14d + r12d]      ; global row r
    mov ecx,[b_row_slot + r13*4]
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots + rax]
    mov rdx,[g_arena]
    ALLOC_KA r9
    mov rax,r13
    shl rax,5                   ; r * 32
    lea rcx,[rdx + ARENA_SAMP_META + rax]
    mov [r9+0x00],rcx
    mov rax,r13
    shl rax,11                  ; r * 2048 (512 * 4)
    lea rcx,[rdx + ARENA_SAMP_PROB + rax]
    mov [r9+0x08],rcx
    lea rcx,[rdx + ARENA_SAMP_IDX + rax]
    mov [r9+0x10],rcx
    imul rax,r12,IK_VOCAB_PAD128 * 4
    lea rcx,[r15 + ACT_LM_LOGITS + rax]
    mov [r9+0x18],rcx
    lea rcx,[rdx + ARENA_SAMP_RNG + r13*8]
    mov [r9+0x20],rcx
    lea rcx,[rdx + ARENA_SAMP_DRAFTS + r13*4]
    mov [r9+0x28],rcx
    mov dword [r9+0x30],IK_VOCAB
    mov dword [r9+0x34],IK_VOCAB_PAD128
    mov eax,[rbp + CBSlot.temp]
    mov [r9+0x38],eax
    mov eax,[rbp + CBSlot.top_p]
    mov [r9+0x3C],eax
    mov eax,[rbp + CBSlot.top_k]
    mov [r9+0x40],eax
    mov eax,[rbp + CBSlot.min_p]
    mov [r9+0x44],eax
    mov eax,[g_cb_spec_k]
    shl eax,8                   ; K * 256
    mov r10d,1
    test r12d,r12d
    jz .cbs_sr_b
    xor r10d,r10d
.cbs_sr_b:
    ENQ_REG KSLOT_LOGIT_SAMPLE, eax, 256, 3072, r10d
    add r12d,[g_cb_spec_k]
    jmp .cbs_sr_lp
.cbs_sr_done:
    pop rbp
    pop r13
    pop r12
    add r14d,ebx
    jmp .lmf_slice_lp

.lm_sample_cb_rows:
    ; Per-row plain CB sampling (lm_B <= 16)
    xor ebx,ebx
.cb_sr_lp:
    cmp ebx,r12d
    jae .kick_sync
    mov ecx,[b_row_slot + rbx*4]
    imul rax,rcx,CBSlot_size
    lea r14,[cb_slots + rax]
    mov rdx,[g_arena]
    mov rax,[r14 + CBSlot.rng_state]
    mov [rdx + ARENA_SAMP_RNG + rbx*8],rax
    sfence

    ALLOC_KA r9
    mov eax,ebx
    shl eax,5                   ; r * 32
    lea rcx,[rdx + ARENA_SAMP_META + rax]
    mov [r9+0x00],rcx
    mov qword [r9+0x08],0
    mov qword [r9+0x10],0
    imul rax,rbx,IK_VOCAB_PAD128 * 4
    lea rcx,[r15 + ACT_LM_LOGITS + rax]
    mov [r9+0x18],rcx
    lea rcx,[rdx + ARENA_SAMP_RNG + rbx*8]
    mov [r9+0x20],rcx
    mov qword [r9+0x28],0
    mov dword [r9+0x30],IK_VOCAB
    mov dword [r9+0x34],IK_VOCAB_PAD128
    mov eax,[r14 + CBSlot.temp]
    mov [r9+0x38],eax
    mov eax,[r14 + CBSlot.top_p]
    mov [r9+0x3C],eax
    mov eax,[r14 + CBSlot.top_k]
    mov [r9+0x40],eax
    mov eax,[r14 + CBSlot.min_p]
    mov [r9+0x44],eax
    ENQ_REG KSLOT_LOGIT_SAMPLE, 256, 256, 3072, 1
    inc ebx
    jmp .cb_sr_lp
%endif

.kick_sync:
    call kfd_kick
    call kfd_sync
    test rax,rax
    js .e_sync

    ; Post-sync: harvest sampled token(s) & updated RNG states
    cmp dword [g_want_lm],0
    je .fwd_ret
    cmp dword [g_want_sample],0
    je .fwd_ret

%ifdef SERVE_CB
    cmp dword [g_fwd_cb],0
    jne .harvest_cb_samp
%endif
    cmp dword [g_fwd_spec],0
    jne .fwd_ret
    mov rbx,[g_cur_samp]
    mov rdx,[g_arena]
    mov rax,[rdx + ARENA_SAMP_RNG]
    mov [rbx + SampParams.rng_state],rax
    mov eax,[rdx + ARENA_SAMP_META + SampRowMeta.sampled_tok]
    mov [rdx + ARENA_OUT_IDS],eax
    jmp .fwd_ret

%ifdef SERVE_CB
.harvest_cb_samp:
    cmp dword [g_fwd_spec],0
    jne .fwd_ret
    mov rdx,[g_arena]
    xor ebx,ebx
.hcb_lp:
    cmp ebx,r12d
    jae .fwd_ret
    mov ecx,[b_row_slot + rbx*4]
    imul rax,rcx,CBSlot_size
    lea r14,[cb_slots + rax]
    mov rax,[rdx + ARENA_SAMP_RNG + rbx*8]
    mov [r14 + CBSlot.rng_state],rax
    mov eax,ebx
    shl eax,5
    mov eax,[rdx + ARENA_SAMP_META + rax + SampRowMeta.sampled_tok]
    mov [rdx + ARENA_OUT_IDS + rbx*4],eax
    inc ebx
    jmp .hcb_lp
%endif

.fwd_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.e_sync:
    mov rdi,0xE020
    jmp fail_exit

; ----------------------------------------------------------------------------
; DSpark Drafter: Context Injection & 8-Token Block Draft
; ----------------------------------------------------------------------------

; dspark_inject_taps(edi = n_commit, esi = pos0, edx = slot_id)
; Uses ACT_TAPS[0..3] from the preceding target forward pass.
dspark_inject_taps:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; n_commit (1..1024)
    mov r13d,esi                ; pos0
    mov r14d,edx                ; slot_id
    mov r15,[g_draft_act]
    mov [g_cur_B],r12d

    mov rax,[g_arena]
    add rax,ARENA_KA_BASE
    mov [g_ka_ptr],rax

    ; Fill DRAFT_DS_POS[0..n_commit-1] = pos0 + t and DRAFT_DS_SLOTS[0] = slot_id
    ; BEFORE dispatch #0 so PM4_GCR_SYS_GFX12 (GL2_INV) covers these CPU writes.
    lea r8,[r15 + DRAFT_DS_POS]
    xor ecx,ecx
.pos_lp:
    cmp ecx,r12d
    jae .pos_done
    lea eax,[r13d + ecx]
    mov [r8 + rcx*4],eax
    inc ecx
    jmp .pos_lp
.pos_done:
    mov [r15 + DRAFT_DS_SLOTS],r14d
    sfence

    mov esi,[g_pend_conv_n]
    test esi,esi
    jz .ds_no_conv
    mov edi,r14d
    call dispatch_sconv4_commit
.ds_no_conv:

    ; 1. Compute f_rnn for the last committed token (src_tok_off = n_commit - 1)
    mov eax,r14d
    imul rax,rax,IK_D_MODEL * 4
    lea r8,[r15 + DRAFT_DS_FRNN + rax]
    ALLOC_KA r9
    mov qword [r9+0x00],0
    mov [r9+0x08],r8
    mov rax,[g_act]
    add rax,ACT_TAPS
    mov [r9+0x10],rax
    mov rax,[g_ds_markov_ctx_mix]
    mov [r9+0x18],rax
    mov rax,[g_ds_markov_ctx_norm]
    mov [r9+0x20],rax
    mov dword [r9+0x28],1
    mov dword [r9+0x2C],IK_TAP_STRIDE
    lea eax,[r12d - 1]
    mov [r9+0x30],eax
    mov dword [r9+0x34],0
    ENQ_REG KSLOT_DSPARK_CTX_MIX, 256, 256, 512, 1

    ; 2. Inject K_ctx / V_ctx into all 3 DSpark layers
    xor ebx,ebx
    lea rbp,[g_ds_layers]
.ds_inj_lp:
    cmp ebx,DSPARK_N_LAYER
    jae .ds_inj_sync

    ; k_dspark_ctx_mix -> Q8_1 in DRAFT_DS_Q8
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DS_Q8]
    mov [r9+0x00],rax
    mov qword [r9+0x08],0
    mov rax,[g_act]
    add rax,ACT_TAPS
    mov [r9+0x10],rax
    mov rax,[rbp + DSparkLayer.ctx_mix]
    mov [r9+0x18],rax
    mov rax,[rbp + DSparkLayer.ctx_norm]
    mov [r9+0x20],rax
    mov [r9+0x28],r12d
    mov dword [r9+0x2C],IK_TAP_STRIDE
    mov dword [r9+0x30],0
    mov dword [r9+0x34],0
    mov eax,r12d
    shl eax,8
    ENQ_REG KSLOT_DSPARK_CTX_MIX, eax, 256, 512, 1

    ; attn_kv_ctx (M=2048, K=2304) -> DRAFT_DS_KV_CTX (stride 8192 B)
    lea rdi,[r15 + DRAFT_DS_KV_CTX]
    mov rsi,[rbp + DSparkLayer.attn_kv_ctx]
    lea rdx,[r15 + DRAFT_DS_Q8]
    mov ecx,2048
    mov r8d,IK_D_MODEL
    mov r10d,8192
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm

    ; k_dspark_rope_kv mode=0 (inject)
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + DRAFT_DS_KV_CTX]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DS_KV_CTX + 4096]
    mov [r9+0x10],rax
    mov rax,[rbp + DSparkLayer.k_cache]
    mov [r9+0x18],rax
    mov rax,[rbp + DSparkLayer.v_cache]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov rax,[rbp + DSparkLayer.attn_k_ctx_norm]
    mov [r9+0x30],rax
    mov rax,[g_ds_rope_freq]
    mov [r9+0x38],rax
    mov rax,[rbp + DSparkLayer.kv_seq_stride]
    mov [r9+0x40],rax
    lea rax,[r15 + DRAFT_DS_POS]
    mov [r9+0x48],rax
    lea rax,[r15 + DRAFT_DS_SLOTS]
    mov [r9+0x50],rax
    mov dword [r9+0x58],8192
    mov eax,[rbp + DSparkLayer.is_swa]
    shl eax,1                   ; bit0=0 (inject), bit1=is_swa
    mov [r9+0x5C],eax
    mov eax,r12d
    shl eax,9                   ; n_commit * 16 * 32
    ENQ_REG KSLOT_DSPARK_ROPE_KV, eax, 32, 0, 1

    add rbp,DSparkLayer_size
    inc ebx
    jmp .ds_inj_lp

.ds_inj_sync:
    call kfd_kick
    call kfd_sync
    test rax,rax
    js .e_sync

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.e_sync:
    mov rdi,0xE021
    jmp fail_exit

; dspark_draft_block(edi = anchor_tok, esi = ctx_len, edx = slot_id,
;                    rcx = SampParams* samp_or_0, r8 = u64* draft_rng)
; Populates spec_draft_ids[0..6] (and ARENA_DS_PROB/IDX when temp > 0).
dspark_draft_block:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    mov [rsp+0],rcx             ; SampParams* (or 0)
    mov [rsp+8],r8              ; u64* draft_rng

    mov r12d,edi                ; anchor_tok
    mov r13d,esi                ; ctx_len (= pos)
    mov r14d,edx                ; slot_id
    mov r15,[g_draft_act]
    mov dword [g_cur_B],IK_SPEC_BLOCK

    mov rax,[g_arena]
    add rax,ARENA_KA_BASE
    mov [g_ka_ptr],rax

    ; Determine stochastic mode -> [rsp+16] (1 iff samp != 0 && temp > 0 && top_k != 1)
    mov dword [rsp+16],0
    test rcx,rcx
    jz .ds_embd
    movss xmm0,[rcx + SampParams.temp]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .ds_embd
    cmp dword [rcx + SampParams.top_k],1
    je .ds_embd
    mov dword [rsp+16],1
    mov rax,[r8]
    mov rdx,[g_arena]
    mov [rdx + ARENA_DS_RNG],rax

.ds_embd:
    ; 1. Write anchor token & block RoPE positions [ctx_len .. ctx_len+7] BEFORE dispatch #0
    mov [r15 + DRAFT_DS_ANCHOR],r12d
    lea r8,[r15 + DRAFT_DS_POS]
    xor ecx,ecx
.bpos_lp:
    cmp ecx,IK_SPEC_BLOCK
    jae .bpos_done
    lea eax,[r13d + ecx]
    mov [r8 + rcx*4],eax
    inc ecx
    jmp .bpos_lp
.bpos_done:
    mov [r15 + DRAFT_DS_SLOTS],r14d
    sfence

    ; Row 0: GPU embed + DSpark token_embd_norm(1e-6) -> DRAFT_DS_X[0]
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DS_X]
    mov [r9+0x00],rax
    mov rax,[g_tok_embd_gpu]
    mov [r9+0x08],rax
    mov rax,[g_ds_tok_norm]
    mov [r9+0x10],rax
    lea rax,[r15 + DRAFT_DS_ANCHOR]
    mov [r9+0x18],rax
    mov dword [r9+0x20],1
    mov dword [r9+0x24],IK_VOCAB_PADDED
    mov qword [r9+0x28],0
    ENQ_REG KSLOT_EMBED_TOKS, 256, 256, 256, 1

    ; Rows 1..7: GPU copy of mask_embd[0..6] -> DRAFT_DS_X[1..7]
    lea rdi,[r15 + DRAFT_DS_X + IK_D_MODEL * 4]
    mov rsi,[g_ds_mask_embd]
    mov edx,7 * IK_D_MODEL
    call dispatch_copy_f32

    ; 2. Three dense transformer layers
    xor ebx,ebx
    lea rbp,[g_ds_layers]
.ds_l_lp:
    cmp ebx,DSPARK_N_LAYER
    jae .ds_l_done

    ; Pre-attn RMSNorm -> DRAFT_DS_Q8
    lea rdi,[r15 + DRAFT_DS_Q8]
    xor esi,esi
    lea rdx,[r15 + DRAFT_DS_X]
    mov rcx,[rbp + DSparkLayer.attn_norm]
    mov r8d,IK_SPEC_BLOCK
    call dispatch_rmsnorm_q8

    ; QKV (M=5120, K=2304) -> DRAFT_DS_QKV (stride 20480)
    lea rdi,[r15 + DRAFT_DS_QKV]
    mov rsi,[rbp + DSparkLayer.attn_qkv]
    lea rdx,[r15 + DRAFT_DS_Q8]
    mov ecx,5120
    mov r8d,IK_D_MODEL
    mov r10d,20480
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm

    ; QK RMSNorm + RoPE in-place (mode=1)
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DS_QKV]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DS_QKV + 12288]
    mov [r9+0x08],rax
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rax,[rbp + DSparkLayer.attn_q_norm]
    mov [r9+0x28],rax
    mov rax,[rbp + DSparkLayer.attn_k_norm]
    mov [r9+0x30],rax
    mov rax,[g_ds_rope_freq]
    mov [r9+0x38],rax
    mov qword [r9+0x40],0
    lea rax,[r15 + DRAFT_DS_POS]
    mov [r9+0x48],rax
    lea rax,[r15 + DRAFT_DS_SLOTS]
    mov [r9+0x50],rax
    mov dword [r9+0x58],20480
    mov eax,[rbp + DSparkLayer.is_swa]
    shl eax,1
    or eax,1                    ; bit0=1 (block)
    mov [r9+0x5C],eax
    ENQ_REG KSLOT_DSPARK_ROPE_KV, (IK_SPEC_BLOCK * 32 * 32), 32, 0, 1

    ; Non-causal attention over [context, block] -> DRAFT_DS_ATTN_Q8
    ; Single-pass for eff_len <= 128; Split-KV S1+S2 reusing idle g_act ACT_SPLITKV_O/ML otherwise.
    mov edx,r13d                ; eff_len = ctx_len
    cmp dword [rbp + DSparkLayer.is_swa],0
    je .ds_eff_ok
    cmp edx,IK_SWA_WINDOW
    jbe .ds_eff_ok
    mov edx,IK_SWA_WINDOW
.ds_eff_ok:
    cmp edx,128
    ja .ds_split_kv

    ; Single-pass direct -> DRAFT_DS_ATTN_Q8 (block_x = 96, 8 WGs)
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DS_ATTN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DS_QKV]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DS_QKV + 12288]
    mov [r9+0x10],rax
    lea rax,[r15 + DRAFT_DS_QKV + 16384]
    mov [r9+0x18],rax
    mov rax,[rbp + DSparkLayer.k_cache]
    mov [r9+0x20],rax
    mov rax,[rbp + DSparkLayer.v_cache]
    mov [r9+0x28],rax
    mov rax,[rbp + DSparkLayer.kv_seq_stride]
    mov [r9+0x30],rax
    mov [r9+0x38],r13d          ; ctx_len
    mov [r9+0x3C],r14d          ; slot_id
    mov dword [r9+0x40],IK_SPEC_BLOCK
    mov dword [r9+0x44],20480
    mov eax,[rbp + DSparkLayer.is_swa]
    mov [r9+0x48],eax
    mov dword [r9+0x4C],1
    mov qword [r9+0x50],0
    mov qword [r9+0x58],0
    ENQ_REG KSLOT_DSPARK_ATTN, (8 * 96), 96, 0, 1
    jmp .ds_attn_done

.ds_split_kv:
    ; Compute chunk_len (ecx) & n_chunks (r8d <= 64); 32-pos chunks for eff_len <= 2048
    mov ecx,32
    lea r8d,[edx + 31]
    shr r8d,5
    cmp r8d,IK_SPLITKV_MAX_C
    jbe .ds_skv_ok
    lea ecx,[edx + IK_SPLITKV_MAX_C - 1]
    shr ecx,6
    lea eax,[edx + ecx - 1]
    xor edx,edx
    div ecx
    mov r8d,eax
.ds_skv_ok:
    push r8
    ALLOC_KA r9
    mov rax,[g_act]
    add rax,ACT_SPLITKV_O
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DS_QKV]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DS_QKV + 12288]
    mov [r9+0x10],rax
    lea rax,[r15 + DRAFT_DS_QKV + 16384]
    mov [r9+0x18],rax
    mov rax,[rbp + DSparkLayer.k_cache]
    mov [r9+0x20],rax
    mov rax,[rbp + DSparkLayer.v_cache]
    mov [r9+0x28],rax
    mov rax,[rbp + DSparkLayer.kv_seq_stride]
    mov [r9+0x30],rax
    mov [r9+0x38],r13d          ; ctx_len
    mov [r9+0x3C],r14d          ; slot_id
    mov dword [r9+0x40],IK_SPEC_BLOCK
    mov dword [r9+0x44],20480
    mov eax,[rbp + DSparkLayer.is_swa]
    or eax,4                    ; bit 2: Split-KV Stage 1
    mov [r9+0x48],eax
    mov [r9+0x4C],r8d           ; n_chunks
    mov rax,[g_act]
    add rax,ACT_SPLITKV_ML
    mov [r9+0x50],rax
    mov [r9+0x58],ecx           ; chunk_len
    mov dword [r9+0x5C],0
    imul eax,r8d,8 * 96
    ENQ_REG KSLOT_DSPARK_ATTN, eax, 96, 0, 1
    pop r8

    ; Stage 2 Split-KV reduce -> DRAFT_DS_ATTN_Q8 (block_x = 128, B*24 WGs)
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DS_ATTN_Q8]
    mov [r9+0x00],rax
    mov rax,[g_act]
    add rax,ACT_SPLITKV_O
    mov [r9+0x08],rax
    mov rax,[g_act]
    add rax,ACT_SPLITKV_ML
    mov [r9+0x10],rax
    mov dword [r9+0x40],IK_SPEC_BLOCK
    mov dword [r9+0x48],2       ; bit 1: Split-KV Stage 2 reduce
    mov [r9+0x4C],r8d           ; n_chunks
    ENQ_REG KSLOT_DSPARK_ATTN, (IK_SPEC_BLOCK * IK_N_HEAD * 128), 128, 0, 1
.ds_attn_done:

    ; O-proj (M=2304, K=3072) fused residual add -> DRAFT_DS_X
    lea rdi,[r15 + DRAFT_DS_X]
    mov rsi,[rbp + DSparkLayer.attn_o]
    lea rdx,[r15 + DRAFT_DS_ATTN_Q8]
    mov ecx,IK_D_MODEL
    mov r8d,IK_Q_DIM
    mov r10d,IK_D_MODEL * 4
    mov r11d,IK_Q_Q8_BYTES
    call dispatch_q8_mm_add

    ; Pre-FFN RMSNorm -> DRAFT_DS_Q8
    lea rdi,[r15 + DRAFT_DS_Q8]
    xor esi,esi
    lea rdx,[r15 + DRAFT_DS_X]
    mov rcx,[rbp + DSparkLayer.ffn_norm]
    mov r8d,IK_SPEC_BLOCK
    call dispatch_rmsnorm_q8

    ; FFN Gate+Up (M=18432, K=2304) -> DRAFT_DS_FFN_GU
    lea rdi,[r15 + DRAFT_DS_FFN_GU]
    mov rsi,[rbp + DSparkLayer.ffn_gu]
    lea rdx,[r15 + DRAFT_DS_Q8]
    mov ecx,DSPARK_D_FF * 2
    mov r8d,IK_D_MODEL
    mov r10d,DSPARK_D_FF * 8
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm

    ; Fused SwiGLU -> DRAFT_DS_FFN_Q8
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DS_FFN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DS_FFN_GU]
    mov [r9+0x08],rax
    mov dword [r9+0x10],IK_SPEC_BLOCK
    mov dword [r9+0x14],0
    ENQ_REG KSLOT_DSPARK_SWIGLU, (IK_SPEC_BLOCK * 36 * 256), 256, 0, 1

    ; FFN Down (M=2304, K=9216) fused residual add -> DRAFT_DS_X
    lea rdi,[r15 + DRAFT_DS_X]
    mov rsi,[rbp + DSparkLayer.ffn_dn]
    lea rdx,[r15 + DRAFT_DS_FFN_Q8]
    mov ecx,IK_D_MODEL
    mov r8d,DSPARK_D_FF
    mov r10d,IK_D_MODEL * 4
    mov r11d,(DSPARK_D_FF / 32) * 40
    call dispatch_q8_mm_add

    add rbp,DSparkLayer_size
    inc ebx
    jmp .ds_l_lp
.ds_l_done:

    ; 3. Final output norm -> DRAFT_DS_Q8 (Q8_1) & DRAFT_DS_NORM (F32)
    lea rdi,[r15 + DRAFT_DS_Q8]
    lea rsi,[r15 + DRAFT_DS_NORM]
    lea rdx,[r15 + DRAFT_DS_X]
    mov rcx,[g_ds_out_norm]
    mov r8d,IK_SPEC_BLOCK
    call dispatch_rmsnorm_q8

    ; 4. Base logits B_1..B_7 (uncapped, flags=0) via target g_output_w
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DS_PVAL]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DS_PID]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DS_BASE_LOG]
    mov [r9+0x10],rax
    mov rax,[g_output_w]
    mov [r9+0x18],rax
    lea rax,[r15 + DRAFT_DS_Q8 + IK_D_Q8_BYTES]
    mov [r9+0x20],rax
    mov dword [r9+0x28],IK_N_DRAFT
    mov dword [r9+0x2C],0
    ENQ_REG KSLOT_LMHEAD_Q8_FULL, (IK_LM_CHUNKS * 128), 128, 2048, 1

    ; 5. Seven chained Markov RNN steps on GPU (step = 0..6, corresponding to i = 1..7)
    mov eax,r14d
    imul rax,rax,IK_D_MODEL * 4
    lea r14,[r15 + DRAFT_DS_FRNN + rax]     ; r14 = slot's f_rnn pointer
    xor ebx,ebx
.mk_lp:
    cmp ebx,IK_N_DRAFT
    jae .mk_done

    ; prev_tok_ptr: anchor at step 0, else previous step's token output
    test ebx,ebx
    jnz .mk_prev_step
    lea rdx,[r15 + DRAFT_DS_ANCHOR]
    mov ecx,1                   ; flags = 1 (reset_state)
    jmp .mk_rnn
.mk_prev_step:
    xor ecx,ecx
    mov rdx,[g_arena]
    cmp dword [rsp+16],0
    jne .mk_prev_samp
    lea rax,[rbx - 1]
    lea rdx,[rdx + ARENA_DS_TOKS + rax*4]
    jmp .mk_rnn
.mk_prev_samp:
    lea rax,[rbx - 1]
    shl rax,5                   ; (step-1) * 32 -> SampRowMeta.sampled_tok at +0
    lea rdx,[rdx + ARENA_DS_META + rax]

.mk_rnn:
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DS_MARKOV_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DS_RNN_STATE]
    mov [r9+0x08],rax
    mov [r9+0x10],rdx
    lea eax,[ebx + 1]
    imul rax,rax,IK_D_MODEL * 4
    lea rax,[r15 + DRAFT_DS_NORM + rax]
    mov [r9+0x18],rax
    mov [r9+0x20],r14
    mov rax,[g_ds_markov_w1]
    mov [r9+0x28],rax
    mov rax,[g_ds_joint_proj]
    mov [r9+0x30],rax
    mov rax,[g_ds_joint_proj_b]
    mov [r9+0x38],rax
    mov [r9+0x40],ecx
    mov dword [r9+0x44],0
    ENQ_REG KSLOT_DSPARK_RNN_STEP, (8 * 256), 256, 20736, 1

    ; Markov bias + base logits + optional softcap30
    xor r8d,r8d
    xor ecx,ecx
    cmp dword [rsp+16],0
    je .mk_log_go
    lea r8,[r15 + DRAFT_DS_COL_OUT]
    mov ecx,1                   ; softcap30 for stochastic sampling
.mk_log_go:
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DS_PVAL]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DS_PID]
    mov [r9+0x08],rax
    mov [r9+0x10],r8
    imul rax,rbx,IK_VOCAB_PAD128 * 4
    lea rax,[r15 + DRAFT_DS_BASE_LOG + rax]
    mov [r9+0x18],rax
    mov rax,[g_ds_markov_w2_q8]
    mov [r9+0x20],rax
    mov rax,[g_ds_markov_w2_b]
    mov [r9+0x28],rax
    lea rax,[r15 + DRAFT_DS_MARKOV_Q8]
    mov [r9+0x30],rax
    mov dword [r9+0x38],IK_VOCAB
    mov [r9+0x3C],ecx
    ENQ_REG KSLOT_DSPARK_MARKOV_LOG, (IK_LM_CHUNKS * 128), 128, 256, 1

    cmp dword [rsp+16],0
    jne .mk_samp

    ; Greedy: k_argmax_partials -> ARENA_DS_TOKS[step]
    ALLOC_KA r9
    mov rdx,[g_arena]
    lea rax,[rdx + ARENA_DS_TOKS + rbx*4]
    mov [r9+0x00],rax
    lea rax,[rdx + ARENA_DS_VALS + rbx*4]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DS_PVAL]
    mov [r9+0x10],rax
    lea rax,[r15 + DRAFT_DS_PID]
    mov [r9+0x18],rax
    mov dword [r9+0x20],1
    mov dword [r9+0x24],IK_LM_CHUNKS
    ENQ_REG KSLOT_ARGMAX_PARTIALS, 256, 256, 2048, 1
    jmp .mk_next

.mk_samp:
    ; Stochastic: k_logit_sample (R=1) -> ARENA_DS_META[step], ARENA_DS_PROB/IDX[step]
    mov r10,[rsp+0]
    mov rdx,[g_arena]
    ALLOC_KA r9
    mov eax,ebx
    shl eax,5
    lea rcx,[rdx + ARENA_DS_META + rax]
    mov [r9+0x00],rcx
    mov eax,ebx
    shl eax,11                  ; step * 2048
    lea rcx,[rdx + ARENA_DS_PROB + rax]
    mov [r9+0x08],rcx
    lea rcx,[rdx + ARENA_DS_IDX + rax]
    mov [r9+0x10],rcx
    lea rcx,[r15 + DRAFT_DS_COL_OUT]
    mov [r9+0x18],rcx
    lea rcx,[rdx + ARENA_DS_RNG]
    mov [r9+0x20],rcx
    mov qword [r9+0x28],0
    mov dword [r9+0x30],IK_VOCAB
    mov dword [r9+0x34],IK_VOCAB_PAD128
    mov eax,[r10 + SampParams.temp]
    mov [r9+0x38],eax
    mov eax,[r10 + SampParams.top_p]
    mov [r9+0x3C],eax
    mov eax,[r10 + SampParams.top_k]
    mov [r9+0x40],eax
    mov eax,[r10 + SampParams.min_p]
    mov [r9+0x44],eax
    ENQ_REG KSLOT_LOGIT_SAMPLE, 256, 256, 3072, 1

.mk_next:
    inc ebx
    jmp .mk_lp
.mk_done:

    call kfd_kick
    call kfd_sync
    test rax,rax
    js .e_sync

    ; Copy 7 drafted tokens into spec_draft_ids[0..6]
    mov rdx,[g_arena]
    cmp dword [rsp+16],0
    jne .harvest_ds_samp
    xor ecx,ecx
.hds_g:
    cmp ecx,IK_N_DRAFT
    jae .ds_ret
    mov eax,[rdx + ARENA_DS_TOKS + rcx*4]
    mov [spec_draft_ids + rcx*4],eax
    inc ecx
    jmp .hds_g

.harvest_ds_samp:
    mov r8,[rsp+8]
    mov rax,[rdx + ARENA_DS_RNG]
    mov [r8],rax
    xor ecx,ecx
.hds_s:
    cmp ecx,IK_N_DRAFT
    jae .ds_ret
    mov eax,ecx
    shl eax,5
    mov eax,[rdx + ARENA_DS_META + rax + SampRowMeta.sampled_tok]
    mov [spec_draft_ids + rcx*4],eax
    inc ecx
    jmp .hds_s

.ds_ret:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.e_sync:
    mov rdi,0xE022
    jmp fail_exit

; ----------------------------------------------------------------------------
; DFlash-2 Drafter: Context Injection & 8-Token Block Draft
; ----------------------------------------------------------------------------

; df2_inject_taps(edi = n_commit, esi = pos0, edx = slot_id)
df2_inject_taps:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; n_commit
    mov r13d,esi                ; pos0
    mov r14d,edx                ; slot_id
    mov r15,[g_draft_act]
    mov [g_cur_B],r12d

    mov rax,[g_arena]
    add rax,ARENA_KA_BASE
    mov [g_ka_ptr],rax

    ; Fill DRAFT_DF2_ROWMETA[0..n_commit-1] = {pos0+t, slot_id} BEFORE dispatch #0
    lea r8,[r15 + DRAFT_DF2_ROWMETA]
    xor ecx,ecx
.rm_lp:
    cmp ecx,r12d
    jae .rm_done
    lea eax,[r13d + ecx]
    mov [r8 + rcx*8 + 0],eax
    mov [r8 + rcx*8 + 4],r14d
    inc ecx
    jmp .rm_lp
.rm_done:
    sfence

    mov esi,[g_pend_conv_n]
    test esi,esi
    jz .df2_no_conv
    mov edi,r14d
    call dispatch_sconv4_commit
.df2_no_conv:

    ; 1. k_df2_concat_q8(ACT_TAPS) -> DRAFT_DF2_FC_Q8
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_FC_Q8]
    mov [r9+0x00],rax
    mov rax,[g_act]
    add rax,ACT_TAPS
    mov [r9+0x08],rax
    mov [r9+0x10],r12d
    mov dword [r9+0x14],IK_TAP_STRIDE
    mov qword [r9+0x18],0
    mov eax,r12d
    imul eax,eax,36 * 256
    ENQ_REG KSLOT_DF2_CONCAT_Q8, eax, 256, 0, 1

    ; 2. fc (M=2304, K=9216) -> DRAFT_DF2_FC_OUT
    lea rdi,[r15 + DRAFT_DF2_FC_OUT]
    mov rsi,[g_df2_fc_q8]
    lea rdx,[r15 + DRAFT_DF2_FC_Q8]
    mov ecx,IK_D_MODEL
    mov r8d,4 * IK_D_MODEL
    mov r10d,IK_D_MODEL * 4
    mov r11d,288 * 40
    call dispatch_q8_mm

    ; 3. enc.output_norm -> DRAFT_DF2_ENC_Q8
    lea rdi,[r15 + DRAFT_DF2_ENC_Q8]
    xor esi,esi
    lea rdx,[r15 + DRAFT_DF2_FC_OUT]
    mov rcx,[g_df2_enc_norm]
    mov r8d,r12d
    call dispatch_rmsnorm_q8

    ; 4. Inject K/V for all 5 DFlash-2 layers
    xor ebx,ebx
    lea rbp,[g_df2_layers]
.df2_inj_lp:
    cmp ebx,DF2_N_LAYER
    jae .df2_inj_sync

    lea rdi,[r15 + DRAFT_DF2_KV_INJ]
    mov rsi,[rbp + DF2Layer.attn_kv]
    lea rdx,[r15 + DRAFT_DF2_ENC_Q8]
    mov ecx,2048
    mov r8d,IK_D_MODEL
    mov r10d,8192
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm

    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + DRAFT_DF2_KV_INJ]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_KV_INJ + 4096]
    mov [r9+0x10],rax
    mov rax,[rbp + DF2Layer.k_cache]
    mov [r9+0x18],rax
    mov rax,[rbp + DF2Layer.v_cache]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov rax,[rbp + DF2Layer.attn_k_norm]
    mov [r9+0x30],rax
    mov qword [r9+0x38],0
    lea rax,[r15 + DRAFT_DF2_ROWMETA]
    mov [r9+0x40],rax
    mov dword [r9+0x48],0       ; mode = 0 (inject)
    mov dword [r9+0x4C],0
    mov dword [r9+0x50],8192
    mov dword [r9+0x54],0
    mov eax,r12d
    shl eax,9                   ; n_commit * 16 * 32
    ENQ_REG KSLOT_DF2_QK_ROPE_KV, eax, 32, 0, 1

    add rbp,DF2Layer_size
    inc ebx
    jmp .df2_inj_lp

.df2_inj_sync:
    call kfd_kick
    call kfd_sync
    test rax,rax
    js .e_sync

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.e_sync:
    mov rdi,0xE023
    jmp fail_exit

; df2_draft_block(edi = anchor_tok, esi = base_pos, edx = slot_id,
;                 rcx = SampParams* samp_or_0, r8 = u64* draft_rng)
df2_draft_block:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    mov [rsp+0],rcx
    mov [rsp+8],r8

    mov r12d,edi                ; anchor_tok
    mov r13d,esi                ; base_pos
    mov r14d,edx                ; slot_id
    mov r15,[g_draft_act]
    mov dword [g_cur_B],IK_SPEC_BLOCK

    mov rax,[g_arena]
    add rax,ARENA_KA_BASE
    mov [g_ka_ptr],rax

    ; Populate DRAFT_DF2_ROWMETA BEFORE dispatch #0 so GL2_INV covers CPU writes
    lea r8,[r15 + DRAFT_DF2_ROWMETA]
    xor ecx,ecx
.drm_lp:
    cmp ecx,IK_SPEC_BLOCK
    jae .drm_done
    lea eax,[r13d + ecx]
    mov [r8 + rcx*8 + 0],eax
    mov [r8 + rcx*8 + 4],r14d
    inc ecx
    jmp .drm_lp
.drm_done:
    sfence

    ; 1. Target embed + target token_embd_norm on [anchor, 200056 x 7] -> DRAFT_DF2_X
    mov [df2_embd_ids],r12d
    mov ecx,1
.dm_lp:
    cmp ecx,IK_SPEC_BLOCK
    jae .dm_done
    mov dword [df2_embd_ids + rcx*4],IK_TOK_DF2_MASK
    inc ecx
    jmp .dm_lp
.dm_done:
    lea rdi,[r15 + DRAFT_DF2_X]
    lea rsi,[df2_embd_ids]
    mov edx,IK_SPEC_BLOCK
    call dispatch_embed_toks

    ; 2. Five DFlash-2 layers
    xor ebx,ebx
    lea rbp,[g_df2_layers]
.df2_l_lp:
    cmp ebx,DF2_N_LAYER
    jae .df2_l_done

    ; Pre-attn norm -> DRAFT_DF2_NORM (F32)
    xor edi,edi
    lea rsi,[r15 + DRAFT_DF2_NORM]
    lea rdx,[r15 + DRAFT_DF2_X]
    mov rcx,[rbp + DF2Layer.attn_norm]
    mov r8d,IK_SPEC_BLOCK
    call dispatch_rmsnorm_q8

    ; attn_conv_proj (BF16, M=576) -> DRAFT_DF2_DYN
    lea rdi,[r15 + DRAFT_DF2_DYN]
    mov rsi,[rbp + DF2Layer.attn_conv_proj]
    lea rdx,[r15 + DRAFT_DF2_NORM]
    mov ecx,DF2_CONV_PROJ
    mov r8d,1
    call dispatch_gemv_small

    ; Pre-attn dyn conv (side=0) -> DRAFT_DF2_CONV_Q8
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + DRAFT_DF2_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DF2Layer.attn_conv_base]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    lea rax,[r15 + DRAFT_DF2_CONV_Q8]
    mov [r9+0x28],rax
    mov dword [r9+0x30],0
    mov dword [r9+0x34],IK_SPEC_BLOCK
    ENQ_REG KSLOT_DF2_DYN_CONV_Q8, (IK_SPEC_BLOCK * 9 * 256), 256, 0, 1

    ; QKV (M=6144, K=2304) -> DRAFT_DF2_QKV (stride 24576)
    lea rdi,[r15 + DRAFT_DF2_QKV]
    mov rsi,[rbp + DF2Layer.attn_qkv]
    lea rdx,[r15 + DRAFT_DF2_CONV_Q8]
    mov ecx,6144
    mov r8d,IK_D_MODEL
    mov r10d,24576
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm

    ; QK RMSNorm + RoPE (mode=1)
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_QKV]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DF2_QKV + 16384]
    mov [r9+0x08],rax
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rax,[rbp + DF2Layer.attn_q_norm]
    mov [r9+0x28],rax
    mov rax,[rbp + DF2Layer.attn_k_norm]
    mov [r9+0x30],rax
    mov qword [r9+0x38],0
    lea rax,[r15 + DRAFT_DF2_ROWMETA]
    mov [r9+0x40],rax
    mov dword [r9+0x48],1
    mov dword [r9+0x4C],24576
    mov dword [r9+0x50],24576
    mov dword [r9+0x54],0
    ENQ_REG KSLOT_DF2_QK_ROPE_KV, (IK_SPEC_BLOCK * 64 * 32), 32, 0, 1

    ; Non-causal SWA-2048 GQA -> DRAFT_DF2_ATTN_Q8
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_ATTN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DF2_QKV]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_QKV + 16384]
    mov [r9+0x10],rax
    lea rax,[r15 + DRAFT_DF2_QKV + 20480]
    mov [r9+0x18],rax
    mov rax,[rbp + DF2Layer.k_cache]
    mov [r9+0x20],rax
    mov rax,[rbp + DF2Layer.v_cache]
    mov [r9+0x28],rax
    mov [r9+0x30],r13d          ; base_pos
    mov [r9+0x34],r14d          ; slot_id
    mov dword [r9+0x38],IK_SPEC_BLOCK
    mov dword [r9+0x3C],24576
    mov dword [r9+0x40],24576
    mov dword [r9+0x44],0
    ENQ_REG KSLOT_DF2_NONCAUSAL_GQA, (4 * 8 * 256), 256, 16384, 1

    ; O-proj (M=2304, K=4096) -> DRAFT_DF2_TMP
    lea rdi,[r15 + DRAFT_DF2_TMP]
    mov rsi,[rbp + DF2Layer.attn_o]
    lea rdx,[r15 + DRAFT_DF2_ATTN_Q8]
    mov ecx,IK_D_MODEL
    mov r8d,4096
    mov r10d,IK_D_MODEL * 4
    mov r11d,128 * 40
    call dispatch_q8_mm

    ; Post-attn dyn conv (side=1, res=DRAFT_DF2_X) -> DRAFT_DF2_X
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_X]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DF2_TMP]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DF2Layer.attn_conv_base]
    mov [r9+0x18],rax
    lea rax,[r15 + DRAFT_DF2_X]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov dword [r9+0x34],IK_SPEC_BLOCK
    ENQ_REG KSLOT_DF2_DYN_CONV_Q8, (IK_SPEC_BLOCK * 9 * 256), 256, 0, 1

    ; Pre-FFN norm -> DRAFT_DF2_NORM
    xor edi,edi
    lea rsi,[r15 + DRAFT_DF2_NORM]
    lea rdx,[r15 + DRAFT_DF2_X]
    mov rcx,[rbp + DF2Layer.ffn_norm]
    mov r8d,IK_SPEC_BLOCK
    call dispatch_rmsnorm_q8

    ; ffn_conv_proj (BF16, M=576) -> DRAFT_DF2_DYN
    lea rdi,[r15 + DRAFT_DF2_DYN]
    mov rsi,[rbp + DF2Layer.ffn_conv_proj]
    lea rdx,[r15 + DRAFT_DF2_NORM]
    mov ecx,DF2_CONV_PROJ
    mov r8d,1
    call dispatch_gemv_small

    ; Pre-FFN dyn conv (side=0) -> DRAFT_DF2_CONV_Q8
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + DRAFT_DF2_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DF2Layer.ffn_conv_base]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    lea rax,[r15 + DRAFT_DF2_CONV_Q8]
    mov [r9+0x28],rax
    mov dword [r9+0x30],0
    mov dword [r9+0x34],IK_SPEC_BLOCK
    ENQ_REG KSLOT_DF2_DYN_CONV_Q8, (IK_SPEC_BLOCK * 9 * 256), 256, 0, 1

    ; FFN GU (M=13824, K=2304) -> DRAFT_DF2_FFN_GU
    lea rdi,[r15 + DRAFT_DF2_FFN_GU]
    mov rsi,[rbp + DF2Layer.ffn_gu]
    lea rdx,[r15 + DRAFT_DF2_CONV_Q8]
    mov ecx,DF2_D_FF * 2
    mov r8d,IK_D_MODEL
    mov r10d,DF2_D_FF * 8
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm

    ; Fused SwiGLU(6912) -> DRAFT_DF2_FFN_Q8
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_FFN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DF2_FFN_GU]
    mov [r9+0x08],rax
    ENQ_REG KSLOT_DF2_SWIGLU_Q8, (IK_SPEC_BLOCK * 27 * 256), 256, 0, 1

    ; FFN Down (M=2304, K=6912) -> DRAFT_DF2_TMP
    lea rdi,[r15 + DRAFT_DF2_TMP]
    mov rsi,[rbp + DF2Layer.ffn_down]
    lea rdx,[r15 + DRAFT_DF2_FFN_Q8]
    mov ecx,IK_D_MODEL
    mov r8d,DF2_D_FF
    mov r10d,IK_D_MODEL * 4
    mov r11d,(DF2_D_FF / 32) * 40
    call dispatch_q8_mm

    ; Post-FFN dyn conv (side=1, res=DRAFT_DF2_X) -> DRAFT_DF2_X
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_X]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DF2_TMP]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DF2Layer.ffn_conv_base]
    mov [r9+0x18],rax
    lea rax,[r15 + DRAFT_DF2_X]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov dword [r9+0x34],IK_SPEC_BLOCK
    ENQ_REG KSLOT_DF2_DYN_CONV_Q8, (IK_SPEC_BLOCK * 9 * 256), 256, 0, 1

    add rbp,DF2Layer_size
    inc ebx
    jmp .df2_l_lp
.df2_l_done:

    ; 3. Final output_norm -> DRAFT_DF2_CONV_Q8 (Q8_1) & DRAFT_DF2_NORM (F32)
    lea rdi,[r15 + DRAFT_DF2_CONV_Q8]
    lea rsi,[r15 + DRAFT_DF2_NORM]
    lea rdx,[r15 + DRAFT_DF2_X]
    mov rcx,[g_df2_out_norm]
    mov r8d,IK_SPEC_BLOCK
    call dispatch_rmsnorm_q8

    ; 4. Uncapped logits for rows 1..7 via target g_output_w -> DRAFT_DF2_LOGITS
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DS_PVAL]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DS_PID]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_LOGITS]
    mov [r9+0x10],rax
    mov rax,[g_output_w]
    mov [r9+0x18],rax
    lea rax,[r15 + DRAFT_DF2_CONV_Q8 + IK_D_Q8_BYTES]
    mov [r9+0x20],rax
    mov dword [r9+0x28],IK_N_DRAFT
    mov dword [r9+0x2C],0
    ENQ_REG KSLOT_LMHEAD_Q8_FULL, (IK_LM_CHUNKS * 128), 128, 2048, 1

    ; 5. Top-16 stage 1 & stage 2 -> ARENA_DF2_UNARY / ARENA_DF2_CAND
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_TOPK_PV]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DF2_TOPK_PI]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_LOGITS]
    mov [r9+0x10],rax
    mov dword [r9+0x18],IK_VOCAB
    mov dword [r9+0x1C],IK_VOCAB_PAD128
    ENQ_REG KSLOT_DF2_TOPK16_S1, (IK_N_DRAFT * 64 * 256), 256, 6144, 1

    ALLOC_KA r9
    mov rdx,[g_arena]
    lea rax,[rdx + ARENA_DF2_UNARY]
    mov [r9+0x00],rax
    lea rax,[rdx + ARENA_DF2_CAND]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_TOPK_PV]
    mov [r9+0x10],rax
    lea rax,[r15 + DRAFT_DF2_TOPK_PI]
    mov [r9+0x18],rax
    ENQ_REG KSLOT_DF2_TOPK16_S2, (IK_N_DRAFT * 256), 256, 10240, 1

    ; 6. Selector gates (BF16 M=256, K=2304, B=7) -> ARENA_DF2_GATES
    mov dword [g_cur_B],IK_N_DRAFT
    mov rdi,[g_arena]
    add rdi,ARENA_DF2_GATES
    mov rsi,[g_df2_sel_hidden]
    lea rdx,[r15 + DRAFT_DF2_NORM + IK_D_MODEL * 4]
    mov ecx,DF2_SEL_RANK
    mov r8d,1
    call dispatch_gemv_small

    call kfd_kick
    call kfd_sync
    test rax,rax
    js .e_sync

    ; 7. CPU selector walk (greedy vs stochastic)
    mov rcx,[rsp+0]
    test rcx,rcx
    jz .df2_greedy
    movss xmm0,[rcx + SampParams.temp]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .df2_greedy
    cmp dword [rcx + SampParams.top_k],1
    je .df2_greedy

    ; Copy SampParams into draft_samp_tmp with slot's draft_rng
    mov eax,[rcx + SampParams.temp]
    mov [draft_samp_tmp + SampParams.temp],eax
    mov eax,[rcx + SampParams.top_p]
    mov [draft_samp_tmp + SampParams.top_p],eax
    mov eax,[rcx + SampParams.top_k]
    mov [draft_samp_tmp + SampParams.top_k],eax
    mov eax,[rcx + SampParams.min_p]
    mov [draft_samp_tmp + SampParams.min_p],eax
    mov r8,[rsp+8]
    mov rax,[r8]
    mov [draft_samp_tmp + SampParams.rng_state],rax

    mov rbx,[g_arena]
    mov edi,r12d
    lea rsi,[rbx + ARENA_DF2_CAND]
    lea rdx,[rbx + ARENA_DF2_UNARY]
    lea rcx,[rbx + ARENA_DF2_GATES]
    lea r8,[spec_draft_ids]
    lea r9,[df2_draft_probs]
    lea rax,[draft_samp_tmp]
    sub rsp,8
    push rax
    call df2_select_walk_sample
    add rsp,16

    mov r8,[rsp+8]
    mov rax,[draft_samp_tmp + SampParams.rng_state]
    mov [r8],rax
    jmp .df2_ret

.df2_greedy:
    mov rbx,[g_arena]
    mov edi,r12d
    lea rsi,[rbx + ARENA_DF2_CAND]
    lea rdx,[rbx + ARENA_DF2_UNARY]
    lea rcx,[rbx + ARENA_DF2_GATES]
    lea r8,[spec_draft_ids]
    call df2_select_walk

.df2_ret:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.e_sync:
    mov rdi,0xE024
    jmp fail_exit

; ----------------------------------------------------------------------------
; Unified drafter dispatch wrappers
; ----------------------------------------------------------------------------

; spec_inject_taps(edi = n_commit, esi = pos0, edx = slot_id)
spec_inject_taps:
    cmp dword [g_spec_mode],1
    je dspark_inject_taps
    cmp dword [g_spec_mode],2
    je df2_inject_taps
    ret

; spec_run_round(edi = anchor_tok, esi = pos, edx = slot_id,
;                rcx = SampParams* samp, r8 = u64* draft_rng)
;   -> eax = n_emitted (1..8) in spec_out_toks[0..eax-1]
;   Also commits conv_state via k_sconv4_commit and injects taps for n_emitted.
spec_run_round:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    mov r12d,edi                ; anchor_tok
    mov r13d,esi                ; pos
    mov r14d,edx                ; slot_id
    mov r15,rcx                 ; SampParams*
    mov rbp,r8                  ; u64* draft_rng

    ; 1. Draft 7 tokens
    cmp dword [g_spec_mode],1
    jne .sr_df2
    call dspark_draft_block
    jmp .sr_verify
.sr_df2:
    call df2_draft_block

.sr_verify:
    ; Choose verify width K* in [1..max_draft] (lossless adaptive verify-cut)
    mov eax,[cli_max_draft]
    test eax,eax
    jnz .sv_md_ok
    mov eax,IK_N_DRAFT
.sv_md_ok:
    cmp eax,IK_N_DRAFT
    jbe .sv_md_cl
    mov eax,IK_N_DRAFT
.sv_md_cl:
    mov r9d,eax                 ; r9d = max_k (1..7)
    cmp dword [g_spec_mode],2
    jne .sv_k_ready
    cmp dword [cli_no_vcut],0
    jne .sv_k_ready

    ; argmax_{k=1..max_k} (1 + sum_{j=1..k} prod_{i<j} conf[i]) / vcut_cost_f32[k-1]
    movss xmm0,[vcut_one_f32]   ; R = 1.0 (cumulative reach)
    movss xmm1,[vcut_one_f32]   ; E = 1.0 (expected tokens)
    xorps xmm2,xmm2             ; best_rate = 0.0
    mov r10d,1                  ; best_k = 1
    xor ecx,ecx                 ; idx = 0..max_k-1 (k = idx + 1)
.vc_lp:
    cmp ecx,r9d
    jae .vc_done
    mulss xmm0,[df2_chosen_conf + rcx*4]
    addss xmm1,xmm0             ; E[T(k)]
    movaps xmm3,xmm1
    divss xmm3,[vcut_cost_f32 + rcx*4]
    ucomiss xmm3,xmm2
    jbe .vc_next
    movaps xmm2,xmm3
    lea r10d,[ecx + 1]
.vc_next:
    inc ecx
    jmp .vc_lp
.vc_done:
    mov r9d,r10d
.sv_k_ready:
    mov [g_last_n_draft],r9d

    ; 2. Verify [anchor_tok, spec_draft_ids[0..K*-1]] in B = 1 + K* target pass
    mov [b_tok_ids],r12d
    xor ecx,ecx
.sv_cp:
    cmp ecx,r9d
    jae .sv_go
    mov eax,[spec_draft_ids + rcx*4]
    mov [b_tok_ids + 4 + rcx*4],eax
    inc ecx
    jmp .sv_cp
.sv_go:
    ; Determine stochastic vs greedy verify
    xor eax,eax
    test r15,r15
    jz .sv_samp_set
    movss xmm0,[r15 + SampParams.temp]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .sv_samp_set
    cmp dword [r15 + SampParams.top_k],1
    je .sv_samp_set
    mov eax,1
.sv_samp_set:
    mov [g_want_sample],eax
    mov [g_cur_samp],r15
    mov dword [g_save_taps],1
    mov dword [g_fwd_cb],0
    mov dword [g_fwd_spec],1

    mov edi,[g_last_n_draft]
    inc edi                     ; B = 1 + K* (2..8)
    mov esi,r13d
    mov edx,2                   ; all B LM rows
    mov ecx,r14d
    call inkling2_forward

    mov dword [g_fwd_spec],0
    mov dword [g_save_taps],0
    mov ebx,[g_want_sample]     ; save is_sampled
    mov dword [g_want_sample],0

    ; 3. Decide accepted tokens -> spec_out_toks[0..n_emitted-1], eax = n_emitted
    test ebx,ebx
    jnz .sv_verify_stoch

    ; Greedy: compare ARENA_OUT_IDS[k] vs spec_draft_ids[k] for k < g_last_n_draft
    mov rdx,[g_arena]
    mov r9d,[g_last_n_draft]
    xor ecx,ecx
.svg_lp:
    mov eax,[rdx + ARENA_OUT_IDS + rcx*4]
    mov [spec_out_toks + rcx*4],eax
    cmp ecx,r9d
    jae .svg_done
    cmp eax,[spec_draft_ids + rcx*4]
    jne .svg_done
    inc ecx
    jmp .svg_lp
.svg_done:
    lea ebx,[ecx + 1]           ; n_emitted = n_accept + 1 (1..K*+1)
    jmp .sv_commit

.sv_verify_stoch:
    ; Maximal-coupling rejection sampling via sample_inkling2.asm
    mov rdx,[g_arena]
    lea rax,[rdx + ARENA_SAMP_META]
    mov [spec_blk_arg + IKSpecBlock.target_meta],rax
    lea rax,[rdx + ARENA_SAMP_PROB]
    mov [spec_blk_arg + IKSpecBlock.target_probs],rax
    lea rax,[rdx + ARENA_SAMP_IDX]
    mov [spec_blk_arg + IKSpecBlock.target_ids],rax
    mov [spec_blk_arg + IKSpecBlock.params],r15
    lea rax,[spec_draft_ids]
    mov [spec_blk_arg + IKSpecBlock.draft_ids],rax
    lea rax,[spec_out_toks]
    mov [spec_blk_arg + IKSpecBlock.out_tokens],rax
    mov eax,[g_last_n_draft]
    mov [spec_blk_arg + IKSpecBlock.n_draft],eax

    cmp dword [g_spec_mode],1
    jne .sv_q_df2
    lea rax,[rdx + ARENA_DS_IDX]
    mov [spec_blk_arg + IKSpecBlock.q_ids],rax
    lea rax,[rdx + ARENA_DS_PROB]
    mov [spec_blk_arg + IKSpecBlock.q_probs],rax
    mov dword [spec_blk_arg + IKSpecBlock.q_stride],512
    jmp .sv_call_vb
.sv_q_df2:
    lea rax,[rdx + ARENA_DF2_CAND]
    mov [spec_blk_arg + IKSpecBlock.q_ids],rax
    lea rax,[df2_draft_probs]
    mov [spec_blk_arg + IKSpecBlock.q_probs],rax
    mov dword [spec_blk_arg + IKSpecBlock.q_stride],DF2_SEL_TOPK
.sv_call_vb:
    lea rdi,[spec_blk_arg]
    call ik_spec_verify_block
    mov ebx,eax                 ; n_emitted (1..K*+1)

.sv_commit:
    ; 4. Chain conv_state commit + tap injection into ONE sync (eliminates 1 kfd_sync drain/round)
    mov [g_pend_conv_n],ebx
    mov edi,ebx
    mov esi,r13d
    mov edx,r14d
    call spec_inject_taps
    mov dword [g_pend_conv_n],0

    mov eax,ebx
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.e_sync:
    mov rdi,0xE025
    jmp fail_exit

; ============================================================================
; Continuous Batching Server (-DSERVE_CB) vs CLI Mode
; ============================================================================
%ifdef SERVE_CB

; cb_spec_df2_round(edi = M active synced slots 2..16, esi = any_sampled)
; Runs 1 batched DFlash-2 speculative round across all M active slots:
;   1. Batched DFlash-2 draft (M x 8 tokens, single GPU sync)
;   2. Batched target verify (M x K_cb tokens, 1.0x KV/slot, single GPU sync)
;   3. Per-slot greedy / maximal-coupling rejection verification on CPU
;   4. Batched short-conv commit + batched DFlash-2 tap injection (single GPU sync)
;   5. Emit accepted tokens and retire completed slots
cb_spec_df2_round:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,56

    mov [rsp+0],edi             ; M
    mov [rsp+4],esi             ; any_sampled

    ; Pick K_cb (default IK_CB_SPEC_K = 4, clamped by cli_max_draft and B<=64 / R_df2<=64)
    mov eax,IK_CB_SPEC_K
    cmp eax,2
    jae .bs_k_min
    mov eax,2
.bs_k_min:
    cmp eax,IK_SPEC_BLOCK
    jbe .bs_k_max
    mov eax,IK_SPEC_BLOCK
.bs_k_max:
    mov ecx,[cli_max_draft]
    test ecx,ecx
    jz .bs_k_md_ok
    inc ecx
    cmp eax,ecx
    jbe .bs_k_md_ok
    mov eax,ecx
.bs_k_md_ok:
    mov r8d,eax                 ; candidate K
    mov eax,64
    xor edx,edx
    div dword [rsp+0]           ; floor(64 / M)
    cmp r8d,eax
    jbe .bs_k_cl
    mov r8d,eax
.bs_k_cl:
    mov [rsp+8],r8d             ; K_cb
    lea eax,[r8d - 1]
    mov [rsp+12],eax            ; d_cb = K_cb - 1
    mov ecx,[rsp+0]             ; M
    mov edx,ecx
    shl edx,3
    mov [rsp+16],edx            ; B_df2 = M * 8
    imul eax,ecx
    mov [rsp+20],eax            ; R_df2 = M * d_cb
    mov eax,r8d
    imul eax,ecx
    mov [rsp+24],eax            ; B_ver = M * K_cb

    ; --- 1. Batched DFlash-2 Draft (B_df2 = M * 8) ---
    mov r15,[g_draft_act]
    mov rax,[g_arena]
    add rax,ARENA_KA_BASE
    mov [g_ka_ptr],rax

    ; Populate DRAFT_DF2_ROWMETA[0..M*8-1] and cb_df2_embd[0..M*8-1] BEFORE dispatch #0
    lea r8,[r15 + DRAFT_DF2_ROWMETA]
    xor ebx,ebx                 ; g = 0..M-1
.bs_drm_g:
    cmp ebx,[rsp+0]
    jae .bs_drm_done
    mov r14d,[cb_spec_slots + rbx*4]
    imul rax,r14,CBSlot_size
    lea rbp,[cb_slots + rax]
    mov r13d,[rbp + CBSlot.pos]
    mov eax,[rbp + CBSlot.last_tok]
    mov r9d,ebx
    shl r9d,3                   ; g * 8
    mov [cb_df2_embd + r9*4],eax
    xor ecx,ecx
.bs_drm_k:
    cmp ecx,IK_SPEC_BLOCK
    jae .bs_drm_ng
    lea r10d,[r9d + ecx]
    test ecx,ecx
    jz .bs_drm_m_ok
    mov dword [cb_df2_embd + r10*4],IK_TOK_DF2_MASK
.bs_drm_m_ok:
    lea eax,[r13d + ecx]
    mov [r8 + r10*8 + 0],eax
    mov [r8 + r10*8 + 4],r14d
    inc ecx
    jmp .bs_drm_k
.bs_drm_ng:
    inc ebx
    jmp .bs_drm_g
.bs_drm_done:
    sfence

    ; Embed M * 8 tokens -> DRAFT_DF2_X
    lea rdi,[r15 + DRAFT_DF2_X]
    lea rsi,[cb_df2_embd]
    mov edx,[rsp+16]
    call dispatch_embed_toks

    mov eax,[rsp+16]
    mov [g_cur_B],eax

    ; Five DFlash-2 layers across all B_df2 = M * 8 rows
    xor ebx,ebx
    lea rbp,[g_df2_layers]
.bs_df2_l:
    cmp ebx,DF2_N_LAYER
    jae .bs_df2_l_done

    xor edi,edi
    lea rsi,[r15 + DRAFT_DF2_NORM]
    lea rdx,[r15 + DRAFT_DF2_X]
    mov rcx,[rbp + DF2Layer.attn_norm]
    mov r8d,[rsp+16]
    call dispatch_rmsnorm_q8

    lea rdi,[r15 + DRAFT_DF2_DYN]
    mov rsi,[rbp + DF2Layer.attn_conv_proj]
    lea rdx,[r15 + DRAFT_DF2_NORM]
    mov ecx,DF2_CONV_PROJ
    mov r8d,1
    call dispatch_gemv_small

    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + DRAFT_DF2_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DF2Layer.attn_conv_base]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    lea rax,[r15 + DRAFT_DF2_CONV_Q8]
    mov [r9+0x28],rax
    mov dword [r9+0x30],0
    mov eax,[rsp+16]
    mov [r9+0x34],eax
    imul eax,eax,9 * 256
    ENQ_REG KSLOT_DF2_DYN_CONV_Q8, eax, 256, 0, 1

    lea rdi,[r15 + DRAFT_DF2_QKV]
    mov rsi,[rbp + DF2Layer.attn_qkv]
    lea rdx,[r15 + DRAFT_DF2_CONV_Q8]
    mov ecx,6144
    mov r8d,IK_D_MODEL
    mov r10d,24576
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm

    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_QKV]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DF2_QKV + 16384]
    mov [r9+0x08],rax
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rax,[rbp + DF2Layer.attn_q_norm]
    mov [r9+0x28],rax
    mov rax,[rbp + DF2Layer.attn_k_norm]
    mov [r9+0x30],rax
    mov qword [r9+0x38],0
    lea rax,[r15 + DRAFT_DF2_ROWMETA]
    mov [r9+0x40],rax
    mov dword [r9+0x48],1
    mov dword [r9+0x4C],24576
    mov dword [r9+0x50],24576
    mov dword [r9+0x54],0
    mov eax,[rsp+16]
    shl eax,11                  ; B_df2 * 64 * 32
    ENQ_REG KSLOT_DF2_QK_ROPE_KV, eax, 32, 0, 1

    ; M concurrent non-causal SWA-2048 GQA dispatches (1st has barrier=1, rest barrier=0)
    xor r12d,r12d
.bs_gqa_lp:
    cmp r12d,[rsp+0]
    jae .bs_gqa_done
    mov r14d,[cb_spec_slots + r12*4]
    imul rax,r14,CBSlot_size
    mov r13d,[cb_slots + rax + CBSlot.pos]
    ALLOC_KA r9
    imul rax,r12,8 * 5120
    lea rcx,[r15 + DRAFT_DF2_ATTN_Q8 + rax]
    mov [r9+0x00],rcx
    imul rax,r12,8 * 24576
    lea rcx,[r15 + DRAFT_DF2_QKV + rax]
    mov [r9+0x08],rcx
    lea rdx,[rcx + 16384]
    mov [r9+0x10],rdx
    lea rdx,[rcx + 20480]
    mov [r9+0x18],rdx
    mov rax,[rbp + DF2Layer.k_cache]
    mov [r9+0x20],rax
    mov rax,[rbp + DF2Layer.v_cache]
    mov [r9+0x28],rax
    mov [r9+0x30],r13d
    mov [r9+0x34],r14d
    mov dword [r9+0x38],IK_SPEC_BLOCK
    mov dword [r9+0x3C],24576
    mov dword [r9+0x40],24576
    mov dword [r9+0x44],0
    mov r10d,1
    test r12d,r12d
    jz .bs_gqa_b
    xor r10d,r10d
.bs_gqa_b:
    ENQ_REG KSLOT_DF2_NONCAUSAL_GQA, (4 * 8 * 256), 256, 16384, r10d
    inc r12d
    jmp .bs_gqa_lp
.bs_gqa_done:

    lea rdi,[r15 + DRAFT_DF2_TMP]
    mov rsi,[rbp + DF2Layer.attn_o]
    lea rdx,[r15 + DRAFT_DF2_ATTN_Q8]
    mov ecx,IK_D_MODEL
    mov r8d,4096
    mov r10d,IK_D_MODEL * 4
    mov r11d,128 * 40
    call dispatch_q8_mm

    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_X]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DF2_TMP]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DF2Layer.attn_conv_base]
    mov [r9+0x18],rax
    lea rax,[r15 + DRAFT_DF2_X]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov eax,[rsp+16]
    mov [r9+0x34],eax
    imul eax,eax,9 * 256
    ENQ_REG KSLOT_DF2_DYN_CONV_Q8, eax, 256, 0, 1

    xor edi,edi
    lea rsi,[r15 + DRAFT_DF2_NORM]
    lea rdx,[r15 + DRAFT_DF2_X]
    mov rcx,[rbp + DF2Layer.ffn_norm]
    mov r8d,[rsp+16]
    call dispatch_rmsnorm_q8

    lea rdi,[r15 + DRAFT_DF2_DYN]
    mov rsi,[rbp + DF2Layer.ffn_conv_proj]
    lea rdx,[r15 + DRAFT_DF2_NORM]
    mov ecx,DF2_CONV_PROJ
    mov r8d,1
    call dispatch_gemv_small

    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + DRAFT_DF2_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DF2Layer.ffn_conv_base]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    lea rax,[r15 + DRAFT_DF2_CONV_Q8]
    mov [r9+0x28],rax
    mov dword [r9+0x30],0
    mov eax,[rsp+16]
    mov [r9+0x34],eax
    imul eax,eax,9 * 256
    ENQ_REG KSLOT_DF2_DYN_CONV_Q8, eax, 256, 0, 1

    lea rdi,[r15 + DRAFT_DF2_FFN_GU]
    mov rsi,[rbp + DF2Layer.ffn_gu]
    lea rdx,[r15 + DRAFT_DF2_CONV_Q8]
    mov ecx,DF2_D_FF * 2
    mov r8d,IK_D_MODEL
    mov r10d,DF2_D_FF * 8
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm

    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_FFN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DF2_FFN_GU]
    mov [r9+0x08],rax
    mov eax,[rsp+16]
    imul eax,eax,27 * 256
    ENQ_REG KSLOT_DF2_SWIGLU_Q8, eax, 256, 0, 1

    lea rdi,[r15 + DRAFT_DF2_TMP]
    mov rsi,[rbp + DF2Layer.ffn_down]
    lea rdx,[r15 + DRAFT_DF2_FFN_Q8]
    mov ecx,IK_D_MODEL
    mov r8d,DF2_D_FF
    mov r10d,IK_D_MODEL * 4
    mov r11d,(DF2_D_FF / 32) * 40
    call dispatch_q8_mm

    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_X]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DF2_TMP]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DF2Layer.ffn_conv_base]
    mov [r9+0x18],rax
    lea rax,[r15 + DRAFT_DF2_X]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov eax,[rsp+16]
    mov [r9+0x34],eax
    imul eax,eax,9 * 256
    ENQ_REG KSLOT_DF2_DYN_CONV_Q8, eax, 256, 0, 1

    add rbp,DF2Layer_size
    inc ebx
    jmp .bs_df2_l
.bs_df2_l_done:

    ; Output norm on all B_df2 rows -> DRAFT_DF2_CONV_Q8 (Q8_1) & DRAFT_DF2_NORM (F32)
    lea rdi,[r15 + DRAFT_DF2_CONV_Q8]
    lea rsi,[r15 + DRAFT_DF2_NORM]
    lea rdx,[r15 + DRAFT_DF2_X]
    mov rcx,[g_df2_out_norm]
    mov r8d,[rsp+16]
    call dispatch_rmsnorm_q8

    ; Compact R_df2 = M * d_cb draft rows (g*8 + 1 .. g*8 + d_cb) into TMP (Q8) & X (F32)
    xor r12d,r12d
.bs_cmp_lp:
    cmp r12d,[rsp+0]
    jae .bs_cmp_done
    mov r13d,[rsp+12]           ; d_cb
    mov eax,r12d
    imul eax,r13d               ; g * d_cb
    imul rdi,rax,IK_D_Q8_BYTES
    add rdi,r15
    add rdi,DRAFT_DF2_TMP
    lea eax,[r12d*8 + 1]
    imul rsi,rax,IK_D_Q8_BYTES
    add rsi,r15
    add rsi,DRAFT_DF2_CONV_Q8
    imul edx,r13d,IK_D_Q8_BYTES / 4
    test r12d,r12d
    jnz .bs_cmp_q8_nb
    call dispatch_copy_f32
    jmp .bs_cmp_norm
.bs_cmp_q8_nb:
    call dispatch_copy_f32_nb
.bs_cmp_norm:
    mov eax,r12d
    imul eax,r13d
    imul rdi,rax,IK_D_MODEL * 4
    add rdi,r15
    add rdi,DRAFT_DF2_X
    lea eax,[r12d*8 + 1]
    imul rsi,rax,IK_D_MODEL * 4
    add rsi,r15
    add rsi,DRAFT_DF2_NORM
    imul edx,r13d,IK_D_MODEL
    call dispatch_copy_f32_nb
    inc r12d
    jmp .bs_cmp_lp
.bs_cmp_done:

    ; Uncapped LM head + top-16 in slices of <= 16 rows across R_df2 draft rows
    xor r12d,r12d               ; r_off = 0
.bs_dlm_lp:
    cmp r12d,[rsp+20]
    jae .bs_dlm_done
    mov r13d,[rsp+20]
    sub r13d,r12d
    cmp r13d,16
    jbe .bs_dlm_sb
    mov r13d,16
.bs_dlm_sb:
    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DS_PVAL]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DS_PID]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_LOGITS]
    mov [r9+0x10],rax
    mov rax,[g_output_w]
    mov [r9+0x18],rax
    imul rax,r12,IK_D_Q8_BYTES
    lea rcx,[r15 + DRAFT_DF2_TMP + rax]
    mov [r9+0x20],rcx
    mov [r9+0x28],r13d
    mov dword [r9+0x2C],0
    ENQ_REG KSLOT_LMHEAD_Q8_FULL, (IK_LM_CHUNKS * 128), 128, 2048, 1

    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_TOPK_PV]
    mov [r9+0x00],rax
    lea rax,[r15 + DRAFT_DF2_TOPK_PI]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_LOGITS]
    mov [r9+0x10],rax
    mov dword [r9+0x18],IK_VOCAB
    mov dword [r9+0x1C],IK_VOCAB_PAD128
    mov eax,r13d
    shl eax,14                  ; sB * 64 * 256
    ENQ_REG KSLOT_DF2_TOPK16_S1, eax, 256, 6144, 1

    ALLOC_KA r9
    mov rdx,[g_arena]
    mov rax,r12
    shl rax,6                   ; r_off * 64
    lea rcx,[rdx + ARENA_DF2_UNARY + rax]
    mov [r9+0x00],rcx
    lea rcx,[rdx + ARENA_DF2_CAND + rax]
    mov [r9+0x08],rcx
    lea rax,[r15 + DRAFT_DF2_TOPK_PV]
    mov [r9+0x10],rax
    lea rax,[r15 + DRAFT_DF2_TOPK_PI]
    mov [r9+0x18],rax
    mov eax,r13d
    shl eax,8                   ; sB * 256
    ENQ_REG KSLOT_DF2_TOPK16_S2, eax, 256, 10240, 1

    add r12d,r13d
    jmp .bs_dlm_lp
.bs_dlm_done:

    ; Selector gates for all R_df2 draft rows -> ARENA_DF2_GATES
    mov eax,[rsp+20]
    mov [g_cur_B],eax
    mov rdi,[g_arena]
    add rdi,ARENA_DF2_GATES
    mov rsi,[g_df2_sel_hidden]
    lea rdx,[r15 + DRAFT_DF2_X]
    mov ecx,DF2_SEL_RANK
    mov r8d,1
    call dispatch_gemv_small

    call kfd_kick
    call kfd_sync
    test rax,rax
    js .bs_e_sync

    ; CPU selector walk per slot (d_cb steps each)
    mov eax,[rsp+12]
    mov [df2_walk_n_steps],eax
    xor ebx,ebx                 ; g = 0..M-1
.bs_walk_lp:
    cmp ebx,[rsp+0]
    jae .bs_walk_done
    mov r14d,[cb_spec_slots + rbx*4]
    imul rax,r14,CBSlot_size
    lea rbp,[cb_slots + rax]
    mov r12d,ebx
    imul r12d,[rsp+12]          ; r_base = g * d_cb
    mov rdx,[g_arena]

    ; Check if slot g is sampled
    movss xmm0,[rbp + CBSlot.temp]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .bs_walk_greedy
    cmp dword [rbp + CBSlot.top_k],1
    je .bs_walk_greedy

    mov eax,[rbp + CBSlot.temp]
    mov [draft_samp_tmp + SampParams.temp],eax
    mov eax,[rbp + CBSlot.top_p]
    mov [draft_samp_tmp + SampParams.top_p],eax
    mov eax,[rbp + CBSlot.top_k]
    mov [draft_samp_tmp + SampParams.top_k],eax
    mov eax,[rbp + CBSlot.min_p]
    mov [draft_samp_tmp + SampParams.min_p],eax
    mov rax,[rbp + CBSlot.draft_rng]
    mov [draft_samp_tmp + SampParams.rng_state],rax

    mov edi,[rbp + CBSlot.last_tok]
    mov rax,r12
    shl rax,6
    lea rsi,[rdx + ARENA_DF2_CAND + rax]
    lea rdx,[rdx + ARENA_DF2_UNARY + rax]
    mov rax,r12
    shl rax,10
    mov rcx,[g_arena]
    lea rcx,[rcx + ARENA_DF2_GATES + rax]
    imul rax,rbx,IK_N_DRAFT * 4
    lea r8,[cb_spec_drafts + rax]
    imul rax,rbx,IK_N_DRAFT * DF2_SEL_TOPK * 4
    lea r9,[cb_df2_probs + rax]
    lea rax,[draft_samp_tmp]
    sub rsp,8
    push rax
    call df2_select_walk_sample
    add rsp,16
    mov rax,[draft_samp_tmp + SampParams.rng_state]
    mov [rbp + CBSlot.draft_rng],rax
    jmp .bs_walk_next

.bs_walk_greedy:
    mov edi,[rbp + CBSlot.last_tok]
    mov rax,r12
    shl rax,6
    lea rsi,[rdx + ARENA_DF2_CAND + rax]
    lea rdx,[rdx + ARENA_DF2_UNARY + rax]
    mov rax,r12
    shl rax,10
    mov rcx,[g_arena]
    lea rcx,[rcx + ARENA_DF2_GATES + rax]
    imul rax,rbx,IK_N_DRAFT * 4
    lea r8,[cb_spec_drafts + rax]
    call df2_select_walk

.bs_walk_next:
    inc ebx
    jmp .bs_walk_lp
.bs_walk_done:
    mov dword [df2_walk_n_steps],0

    ; --- 2. Batched Target Verify (B_ver = M * K_cb, 1.0x KV per slot) ---
    mov r10,0x9E3779B97F4A7C15
    mov rdx,[g_arena]
    xor ebx,ebx                 ; g = 0..M-1
.bs_vpack_g:
    cmp ebx,[rsp+0]
    jae .bs_vpack_done
    mov r14d,[cb_spec_slots + rbx*4]
    imul rax,r14,CBSlot_size
    lea rbp,[cb_slots + rax]
    mov r12d,ebx
    imul r12d,[rsp+8]           ; r0 = g * K_cb
    mov eax,[rbp + CBSlot.last_tok]
    mov [b_tok_ids + r12*4],eax
    mov r13d,[rbp + CBSlot.pos]
    mov r11,[rbp + CBSlot.rng_state]
    imul r8,rbx,IK_N_DRAFT * 4
    xor ecx,ecx                 ; k = 0..K_cb-1
.bs_vpack_k:
    cmp ecx,[rsp+8]
    jae .bs_vpack_ng
    lea r9d,[r12d + ecx]
    lea eax,[r13d + ecx]
    mov [b_row_pos + r9*4],eax
    mov [b_row_slot + r9*4],r14d
    test ecx,ecx
    jz .bs_vp_tok_ok
    lea eax,[ecx - 1]
    mov eax,[cb_spec_drafts + r8 + rax*4]
    mov [b_tok_ids + r9*4],eax
.bs_vp_tok_ok:
    cmp dword [rsp+4],0
    je .bs_vp_ns
    mov rsi,0x6A09E667F3BCC908
    mov rax,r11
    xor rax,rsi
    mov [rdx + ARENA_SAMP_RNG + r9*8],rax
    add r11,r10
    xor eax,eax
    cmp ecx,[rsp+12]
    jae .bs_vp_dft
    mov eax,[cb_spec_drafts + r8 + rcx*4]
.bs_vp_dft:
    mov [rdx + ARENA_SAMP_DRAFTS + r9*4],eax
.bs_vp_ns:
    inc ecx
    jmp .bs_vpack_k
.bs_vpack_ng:
    inc ebx
    jmp .bs_vpack_g
.bs_vpack_done:
    cmp dword [rsp+4],0
    je .bs_vgo
    sfence
.bs_vgo:
    mov eax,[rsp+0]
    mov [g_cb_spec_m],eax
    mov eax,[rsp+8]
    mov [g_cb_spec_k],eax
    mov dword [g_fwd_cb],1
    mov dword [g_fwd_spec],1
    mov dword [g_save_taps],1
    mov eax,[rsp+4]
    mov [g_want_sample],eax

    mov edi,[rsp+24]            ; B_ver = M * K_cb
    xor esi,esi
    mov edx,2                   ; all B_ver LM rows
    xor ecx,ecx
    call inkling2_forward

    mov dword [g_fwd_cb],0
    mov dword [g_fwd_spec],0
    mov dword [g_save_taps],0
    mov dword [g_want_sample],0

    ; --- 3. Per-Slot Verification on CPU ---
    xor ebx,ebx
.bs_ver_lp:
    cmp ebx,[rsp+0]
    jae .bs_ver_done
    mov r14d,[cb_spec_slots + rbx*4]
    imul rax,r14,CBSlot_size
    lea rbp,[cb_slots + rax]
    mov r12d,ebx
    imul r12d,[rsp+8]           ; r0 = g * K_cb
    mov rdx,[g_arena]

    movss xmm0,[rbp + CBSlot.temp]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .bs_ver_greedy
    cmp dword [rbp + CBSlot.top_k],1
    je .bs_ver_greedy

    mov rax,r12
    shl rax,5                   ; r0 * 32
    lea rcx,[rdx + ARENA_SAMP_META + rax]
    mov [spec_blk_arg + IKSpecBlock.target_meta],rcx
    mov rax,r12
    shl rax,11                  ; r0 * 2048
    lea rcx,[rdx + ARENA_SAMP_PROB + rax]
    mov [spec_blk_arg + IKSpecBlock.target_probs],rcx
    lea rcx,[rdx + ARENA_SAMP_IDX + rax]
    mov [spec_blk_arg + IKSpecBlock.target_ids],rcx
    lea rcx,[rbp + CBSlot.temp]
    mov [spec_blk_arg + IKSpecBlock.params],rcx
    imul rax,rbx,IK_N_DRAFT * 4
    lea rcx,[cb_spec_drafts + rax]
    mov [spec_blk_arg + IKSpecBlock.draft_ids],rcx
    mov eax,ebx
    imul eax,[rsp+12]           ; g * d_cb
    shl rax,6                   ; * 64
    lea rcx,[rdx + ARENA_DF2_CAND + rax]
    mov [spec_blk_arg + IKSpecBlock.q_ids],rcx
    imul rax,rbx,IK_N_DRAFT * DF2_SEL_TOPK * 4
    lea rcx,[cb_df2_probs + rax]
    mov [spec_blk_arg + IKSpecBlock.q_probs],rcx
    mov rax,rbx
    shl rax,5                   ; g * 32 (8 * 4)
    lea rcx,[cb_spec_outs + rax]
    mov [spec_blk_arg + IKSpecBlock.out_tokens],rcx
    mov eax,[rsp+12]
    mov [spec_blk_arg + IKSpecBlock.n_draft],eax
    mov dword [spec_blk_arg + IKSpecBlock.q_stride],DF2_SEL_TOPK
    lea rdi,[spec_blk_arg]
    call ik_spec_verify_block
    mov [cb_spec_n_emit + rbx*4],eax
    jmp .bs_ver_next

.bs_ver_greedy:
    imul r8,rbx,IK_N_DRAFT * 4
    mov r9,rbx
    shl r9,5                    ; g * 32
    mov r13d,[rsp+12]           ; d_cb
    xor ecx,ecx
.bs_vg_lp:
    lea r10d,[r12d + ecx]
    cmp dword [rsp+4],0
    jne .bs_vg_from_meta
    mov eax,[rdx + ARENA_OUT_IDS + r10*4]
    jmp .bs_vg_got
.bs_vg_from_meta:
    mov rax,r10
    shl rax,5
    mov eax,[rdx + ARENA_SAMP_META + rax + SampRowMeta.sampled_tok]
.bs_vg_got:
    mov [cb_spec_outs + r9 + rcx*4],eax
    cmp ecx,r13d
    jae .bs_vg_done
    cmp eax,[cb_spec_drafts + r8 + rcx*4]
    jne .bs_vg_done
    inc ecx
    jmp .bs_vg_lp
.bs_vg_done:
    lea eax,[ecx + 1]
    mov [cb_spec_n_emit + rbx*4],eax

.bs_ver_next:
    inc ebx
    jmp .bs_ver_lp
.bs_ver_done:

    ; --- 4. Batched Conv Commit + Batched DFlash-2 Tap Injection (1 GPU sync) ---
    mov r15,[g_draft_act]
    mov rdx,[g_arena]
    lea rax,[rdx + ARENA_KA_BASE]
    mov [g_ka_ptr],rax

    ; Build ARENA_ROW_IDX[0..N_tot-1] and DRAFT_DF2_ROWMETA[0..N_tot-1] BEFORE dispatch #0
    lea r8,[rdx + ARENA_ROW_IDX]
    lea r9,[r15 + DRAFT_DF2_ROWMETA]
    xor r12d,r12d               ; N_tot
    xor ebx,ebx                 ; g = 0..M-1
.bs_inj_meta_g:
    cmp ebx,[rsp+0]
    jae .bs_inj_meta_done
    mov r14d,[cb_spec_slots + rbx*4]
    imul rax,r14,CBSlot_size
    mov r13d,[cb_slots + rax + CBSlot.pos]
    mov r10d,ebx
    imul r10d,[rsp+8]           ; r0 = g * K_cb
    mov r11d,[cb_spec_n_emit + rbx*4]
    xor ecx,ecx
.bs_inj_meta_j:
    cmp ecx,r11d
    jae .bs_inj_meta_ng
    lea eax,[r10d + ecx]
    mov [r8 + r12*4],eax
    lea eax,[r13d + ecx]
    mov [r9 + r12*8 + 0],eax
    mov [r9 + r12*8 + 4],r14d
    inc r12d
    inc ecx
    jmp .bs_inj_meta_j
.bs_inj_meta_ng:
    inc ebx
    jmp .bs_inj_meta_g
.bs_inj_meta_done:
    mov [rsp+28],r12d           ; N_tot
    sfence

    ; Commit short-conv state for all M slots in parallel
    xor ebx,ebx
.bs_cc_lp:
    cmp ebx,[rsp+0]
    jae .bs_cc_done
    mov edi,[cb_spec_slots + rbx*4]
    mov esi,[cb_spec_n_emit + rbx*4]
    mov edx,ebx
    mov ecx,1
    test ebx,ebx
    jz .bs_cc_b
    xor ecx,ecx
.bs_cc_b:
    call dispatch_sconv4_commit_grp
    inc ebx
    jmp .bs_cc_lp
.bs_cc_done:

    ; Batched tap concat + fc + enc_norm + 5x (attn_kv + qk_rope_kv) for N_tot rows
    mov r12d,[rsp+28]
    mov [g_cur_B],r12d

    ALLOC_KA r9
    lea rax,[r15 + DRAFT_DF2_FC_Q8]
    mov [r9+0x00],rax
    mov rax,[g_act]
    add rax,ACT_TAPS
    mov [r9+0x08],rax
    mov [r9+0x10],r12d
    mov dword [r9+0x14],IK_TAP_STRIDE
    mov rax,[g_arena]
    add rax,ARENA_ROW_IDX
    mov [r9+0x18],rax
    mov eax,r12d
    imul eax,eax,36 * 256
    ENQ_REG KSLOT_DF2_CONCAT_Q8, eax, 256, 0, 1

    lea rdi,[r15 + DRAFT_DF2_FC_OUT]
    mov rsi,[g_df2_fc_q8]
    lea rdx,[r15 + DRAFT_DF2_FC_Q8]
    mov ecx,IK_D_MODEL
    mov r8d,4 * IK_D_MODEL
    mov r10d,IK_D_MODEL * 4
    mov r11d,288 * 40
    call dispatch_q8_mm

    lea rdi,[r15 + DRAFT_DF2_ENC_Q8]
    xor esi,esi
    lea rdx,[r15 + DRAFT_DF2_FC_OUT]
    mov rcx,[g_df2_enc_norm]
    mov r8d,r12d
    call dispatch_rmsnorm_q8

    xor ebx,ebx
    lea rbp,[g_df2_layers]
.bs_inj_l:
    cmp ebx,DF2_N_LAYER
    jae .bs_inj_sync

    lea rdi,[r15 + DRAFT_DF2_KV_INJ]
    mov rsi,[rbp + DF2Layer.attn_kv]
    lea rdx,[r15 + DRAFT_DF2_ENC_Q8]
    mov ecx,2048
    mov r8d,IK_D_MODEL
    mov r10d,8192
    mov r11d,IK_D_Q8_BYTES
    call dispatch_q8_mm

    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + DRAFT_DF2_KV_INJ]
    mov [r9+0x08],rax
    lea rax,[r15 + DRAFT_DF2_KV_INJ + 4096]
    mov [r9+0x10],rax
    mov rax,[rbp + DF2Layer.k_cache]
    mov [r9+0x18],rax
    mov rax,[rbp + DF2Layer.v_cache]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov rax,[rbp + DF2Layer.attn_k_norm]
    mov [r9+0x30],rax
    mov qword [r9+0x38],0
    lea rax,[r15 + DRAFT_DF2_ROWMETA]
    mov [r9+0x40],rax
    mov dword [r9+0x48],0
    mov dword [r9+0x4C],0
    mov dword [r9+0x50],8192
    mov dword [r9+0x54],0
    mov eax,r12d
    shl eax,9                   ; N_tot * 16 * 32
    ENQ_REG KSLOT_DF2_QK_ROPE_KV, eax, 32, 0, 1

    add rbp,DF2Layer_size
    inc ebx
    jmp .bs_inj_l

.bs_inj_sync:
    call kfd_kick
    call kfd_sync
    test rax,rax
    js .bs_e_sync

    ; --- 5. Emit Accepted Tokens & Retire Completed Slots ---
    xor ebx,ebx                 ; g = 0..M-1
.bs_em_g:
    cmp ebx,[rsp+0]
    jae .bs_ret
    mov r14d,[cb_spec_slots + rbx*4]
    imul rax,r14,CBSlot_size
    lea rbp,[cb_slots + rax]
    inc dword [rbp + CBSlot.spec_attempts]
    mov eax,[rsp+12]
    add [rbp + CBSlot.spec_dft],eax
    mov r12d,[cb_spec_n_emit + rbx*4]
    xor r13d,r13d               ; j = 0..n_emit-1
.bs_em_j:
    cmp r13d,r12d
    jae .bs_em_done
    mov rax,rbx
    shl rax,5
    mov r10d,[cb_spec_outs + rax + r13*4]
    inc dword [rbp + CBSlot.pos]
    cmp r10d,IK_TOK_EOS
    je .bs_em_fin

    mov edi,[rbp + CBSlot.req_id]
    mov esi,r10d
    push r10
    call cb_emit_tok
    pop r10

    inc dword [rbp + CBSlot.emitted]
    mov [rbp + CBSlot.last_tok],r10d
    inc r13d
    mov eax,[rbp + CBSlot.emitted]
    cmp eax,[rbp + CBSlot.max_new]
    jae .bs_em_fin
    mov eax,[rbp + CBSlot.pos]
    cmp eax,IK_MAX_TOTAL
    jae .bs_em_fin
    jmp .bs_em_j
.bs_em_fin:
    cmp r13d,1
    jbe .bs_em_retire
    lea eax,[r13d - 1]
    add [rbp + CBSlot.spec_acc],eax
.bs_em_retire:
    mov rdi,rbp
    call cb_emit_spec
    mov edi,[rbp + CBSlot.req_id]
    mov esi,[rbp + CBSlot.emitted]
    mov dword [rbp + CBSlot.state],SLOT_FREE
    dec dword [cb_active]
    call cb_emit_done
    jmp .bs_em_ng
.bs_em_done:
    lea eax,[r12d - 1]
    add [rbp + CBSlot.spec_acc],eax
.bs_em_ng:
    inc ebx
    jmp .bs_em_g

.bs_ret:
    add rsp,56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.bs_e_sync:
    mov rdi,0xE026
    jmp fail_exit

; cb_zero_slot_conv(edi = slot_id)
cb_zero_slot_conv:
    mov eax,edi
    imul rax,rax,IK_CONV_SEQ_BYTES
    mov rdi,[g_conv_base]
    add rdi,rax
    xor eax,eax
    mov ecx,IK_CONV_SEQ_BYTES / 8
    rep stosq
    sfence
    ret

cb_emit_tok:
    push r12
    push r13
    mov r12d,edi
    mov r13d,esi
    lea rdi,[m_tok]
    call kfd_print_str
    mov edi,r12d
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r13d
    call print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    pop r13
    pop r12
    ret

cb_emit_spec:
    cmp dword [rdi + CBSlot.spec_dft],0
    je .ret_spec
    push r12
    mov r12,rdi
    lea rdi,[m_spec]
    call kfd_print_str
    mov edi,[r12 + CBSlot.req_id]
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,[r12 + CBSlot.spec_attempts]
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,[r12 + CBSlot.spec_acc]
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,[r12 + CBSlot.spec_dft]
    call print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    pop r12
.ret_spec:
    ret

cb_emit_done:
    push r12
    push r13
    mov r12d,edi
    mov r13d,esi
    lea rdi,[m_done]
    call kfd_print_str
    mov edi,r12d
    call print_hex32
    lea rdi,[m_colon]
    call kfd_print_str
    mov edi,r13d
    call print_hex32
    lea rdi,[m_nl]
    call kfd_print_str
    pop r13
    pop r12
    ret

cb_poll_stdin:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12d,edi

.poll_again:
    cmp dword [cb_eof],0
    jne .done

    mov dword [cb_pollfd+0],0
    mov word  [cb_pollfd+4],POLLIN
    mov word  [cb_pollfd+6],0
    lea rdi,[cb_pollfd]
    mov esi,1
    xor edx,edx
    test r12d,r12d
    jz .do_poll
    mov edx,-1
.do_poll:
    mov eax,SYS_poll
    syscall
    test eax,eax
    jle .done
    xor r12d,r12d

    xor edi,edi
    lea rsi,[cb_frame]
    mov edx,8
    call read_exact
    test rax,rax
    jz .got_eof
    cmp rax,8
    jne .proto_err

    mov eax,[cb_frame+0]
    mov r13d,[cb_frame+4]
    cmp eax,1
    je .cmd_add
    cmp eax,3
    je .cmd_add_sampled
    cmp eax,2
    je .cmd_cancel
    jmp .proto_err

.cmd_add:
    xor edi,edi
    lea rsi,[cb_frame+8]
    mov edx,8
    call read_exact
    cmp rax,8
    jne .proto_err
    mov dword [cb_frame+16],0
    mov dword [cb_frame+20],0x3F800000
    mov dword [cb_frame+24],0
    mov dword [cb_frame+28],0
    mov qword [cb_frame+32],0
    jmp .cmd_add_common

.cmd_add_sampled:
    xor edi,edi
    lea rsi,[cb_frame+8]
    mov edx,32
    call read_exact
    cmp rax,32
    jne .proto_err
    movss xmm0,[cb_frame+16]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    ja .temp_ok
    mov dword [cb_frame+16],0
.temp_ok:

.cmd_add_common:
    mov r14d,[cb_frame+8]       ; n_prompt
    mov ebx,[cb_frame+12]       ; max_new
    test r14d,r14d
    jz .reject_add
    cmp r14d,IK_MAX_TOTAL
    jae .reject_add
    test ebx,ebx
    jz .reject_add

    mov eax,IK_MAX_TOTAL
    sub eax,r14d
    cmp ebx,eax
    jbe .max_ok
    mov ebx,eax
.max_ok:
    xor ecx,ecx
    lea rbp,[cb_slots]
.find_free:
    cmp ecx,IK_MAX_SLOTS
    jae .reject_add
    cmp dword [rbp + CBSlot.state],SLOT_FREE
    je .got_slot
    add rbp,CBSlot_size
    inc ecx
    jmp .find_free
.got_slot:
    push rcx
    mov rsi,[rbp + CBSlot.prompt_ptr]
    xor edi,edi
    mov edx,r14d
    shl rdx,2
    push rdx
    call read_exact
    pop rdx
    pop rcx
    cmp rax,rdx
    jne .proto_err

    ; Zero slot's short-conv state arena
    push rcx
    mov edi,ecx
    call cb_zero_slot_conv
    pop rcx

    mov dword [rbp + CBSlot.state],SLOT_PREFILL
    mov [rbp + CBSlot.req_id],r13d
    mov [rbp + CBSlot.n_prompt],r14d
    mov [rbp + CBSlot.max_new],ebx
    mov dword [rbp + CBSlot.pf_pos],0
    mov dword [rbp + CBSlot.pos],0
    mov dword [rbp + CBSlot.emitted],0
    mov dword [rbp + CBSlot.last_tok],0
    mov dword [rbp + CBSlot.spec_synced],0
    mov dword [rbp + CBSlot.spec_attempts],0
    mov dword [rbp + CBSlot.spec_acc],0
    mov dword [rbp + CBSlot.spec_dft],0
    mov eax,[cb_frame+16]
    mov [rbp + CBSlot.temp],eax
    mov eax,[cb_frame+20]
    mov [rbp + CBSlot.top_p],eax
    mov eax,[cb_frame+24]
    mov [rbp + CBSlot.top_k],eax
    mov eax,[cb_frame+28]
    mov [rbp + CBSlot.min_p],eax
    mov rdi,[cb_frame+32]
    call ik_splitmix64_seed
    mov [rbp + CBSlot.rng_state],rax
    mov rdi,[cb_frame+32]
    mov rcx,0xD5AA123456789ABC
    xor rdi,rcx
    call ik_splitmix64_seed
    mov [rbp + CBSlot.draft_rng],rax
    inc dword [cb_active]
    jmp .poll_again

.reject_add:
    mov rbx,r14
    shl rbx,2
.drain_lp:
    test rbx,rbx
    jz .drain_done
    mov rdx,rbx
    cmp rdx,4096
    jbe .drain_sz
    mov rdx,4096
.drain_sz:
    xor edi,edi
    lea rsi,[cb_drain_buf]
    push rdx
    call read_exact
    pop rdx
    cmp rax,rdx
    jne .proto_err
    sub rbx,rdx
    jmp .drain_lp
.drain_done:
    mov edi,r13d
    xor esi,esi
    call cb_emit_done
    jmp .poll_again

.cmd_cancel:
    xor ecx,ecx
    lea rbp,[cb_slots]
.find_cancel:
    cmp ecx,IK_MAX_SLOTS
    jae .poll_again
    cmp dword [rbp + CBSlot.state],SLOT_FREE
    je .next_c
    cmp [rbp + CBSlot.req_id],r13d
    jne .next_c
    mov rdi,rbp
    call cb_emit_spec
    mov esi,[rbp + CBSlot.emitted]
    mov dword [rbp + CBSlot.state],SLOT_FREE
    dec dword [cb_active]
    mov edi,r13d
    call cb_emit_done
    jmp .poll_again
.next_c:
    add rbp,CBSlot_size
    inc ecx
    jmp .find_cancel

.got_eof:
    mov dword [cb_eof],1
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.proto_err:
    mov rdi,0xE031
    jmp fail_exit

run_cb_server:
    xor ecx,ecx
    lea rbp,[cb_slots]
    lea rax,[cb_prompts]
.init_sl:
    mov dword [rbp + CBSlot.state],SLOT_FREE
    mov [rbp + CBSlot.prompt_ptr],rax
    add rax,IK_MAX_SEQ * 4
    add rbp,CBSlot_size
    inc ecx
    cmp ecx,IK_MAX_SLOTS
    jb .init_sl
    mov dword [cb_active],0
    mov dword [cb_eof],0
    mov dword [cb_spec_rr],0

    ; Announce capabilities
    lea rdi,[m_ctx]
    call kfd_print_str
    mov edi,IK_MAX_TOTAL
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str

    lea rdi,[m_slots]
    call kfd_print_str
    mov edi,IK_MAX_SLOTS
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str

    lea rdi,[m_ready]
    call kfd_print_str

.sched_loop:
    xor edi,edi
    cmp dword [cb_active],0
    jne .nonblock
    cmp dword [cb_eof],0
    jne .exit_server
    mov edi,1
.nonblock:
    call cb_poll_stdin
    cmp dword [cb_active],0
    jne .pick_work
    cmp dword [cb_eof],0
    jne .exit_server
    jmp .sched_loop

.pick_work:
    ; Priority 1: Prefill-First (run one chunk <= IK_PF_CHUNK for the first SLOT_PREFILL slot)
    xor ecx,ecx
    lea rbp,[cb_slots]
.find_pf:
    cmp ecx,IK_MAX_SLOTS
    jae .no_pf
    cmp dword [rbp + CBSlot.state],SLOT_PREFILL
    je .do_pf_slot
    add rbp,CBSlot_size
    inc ecx
    jmp .find_pf

.do_pf_slot:
    mov r14d,ecx                ; slot_id
    mov r12d,[rbp + CBSlot.pf_pos]
    mov eax,[rbp + CBSlot.n_prompt]
    sub eax,r12d
    mov r13d,eax
    cmp r13d,IK_PF_CHUNK
    jbe .pf_copy
    mov r13d,IK_PF_CHUNK        ; chunk B
.pf_copy:
    mov rsi,[rbp + CBSlot.prompt_ptr]
    xor r8d,r8d
.pf_cp_lp:
    cmp r8d,r13d
    jae .pf_cp_done
    lea r9d,[r12d + r8d]
    mov eax,[rsi + r9*4]
    mov [b_tok_ids + r8*4],eax
    inc r8d
    jmp .pf_cp_lp
.pf_cp_done:
    lea edx,[r12d + r13d]
    xor ebx,ebx
    cmp edx,[rbp + CBSlot.n_prompt]
    sete bl                     ; is_final_chunk

    ; Capture taps when drafter is loaded (DFlash-2 only needs last 4096-token ring window)
    xor eax,eax
    cmp dword [g_spec_mode],1
    je .cb_taps_on
    cmp dword [g_spec_mode],2
    jne .cb_taps_set
    lea r8d,[r12d + r13d + 4096]
    cmp r8d,[rbp + CBSlot.n_prompt]
    jb .cb_taps_set
.cb_taps_on:
    mov eax,1
.cb_taps_set:
    mov [g_save_taps],eax

    ; Sampling on final chunk if temp > 0
    mov dword [g_want_sample],0
    test ebx,ebx
    jz .pf_run
    movss xmm0,[rbp + CBSlot.temp]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .pf_run
    cmp dword [rbp + CBSlot.top_k],1
    je .pf_run
    mov dword [g_want_sample],1
    lea rax,[rbp + CBSlot.temp]
    mov [g_cur_samp],rax

.pf_run:
    mov dword [g_fwd_cb],0
    mov dword [g_fwd_spec],0
    mov edi,r13d
    mov esi,r12d
    mov edx,ebx                 ; want_lm = 1 on final chunk else 0
    mov ecx,r14d
    call inkling2_forward
    mov dword [g_want_sample],0
    mov eax,[g_save_taps]
    mov dword [g_save_taps],0

    ; Inject prefill taps into drafter KV cache
    test eax,eax
    jz .pf_after_inj
    mov edi,r13d
    mov esi,r12d
    mov edx,r14d
    call spec_inject_taps
.pf_after_inj:
    add [rbp + CBSlot.pf_pos],r13d
    mov eax,[rbp + CBSlot.pf_pos]
    mov [rbp + CBSlot.pos],eax

    test ebx,ebx
    jz .sched_loop

    ; Final chunk complete: mark drafter synced and emit first token
    cmp dword [g_spec_mode],0
    je .pf_sync_ok
    mov dword [rbp + CBSlot.spec_synced],1
.pf_sync_ok:
    mov rdx,[g_arena]
    mov r10d,[rdx + ARENA_OUT_IDS]
    cmp r10d,IK_TOK_EOS
    je .cb_finish_rbp

    mov edi,[rbp + CBSlot.req_id]
    mov esi,r10d
    push r10
    call cb_emit_tok
    pop r10

    inc dword [rbp + CBSlot.emitted]
    mov [rbp + CBSlot.last_tok],r10d
    mov dword [rbp + CBSlot.state],SLOT_DECODE
    mov eax,[rbp + CBSlot.emitted]
    cmp eax,[rbp + CBSlot.max_new]
    jae .cb_finish_rbp
    mov eax,[rbp + CBSlot.pos]
    cmp eax,IK_MAX_TOTAL
    jae .cb_finish_rbp
    jmp .sched_loop

.no_pf:
    ; Priority 2: Solo speculative decode when cb_active == 1 and drafter synced
    cmp dword [g_spec_mode],0
    je .cb_parallel_dec
    cmp dword [cb_active],1
    jne .cb_parallel_dec

    xor ecx,ecx
    lea rbp,[cb_slots]
.find_solo:
    cmp ecx,IK_MAX_SLOTS
    jae .cb_parallel_dec
    cmp dword [rbp + CBSlot.state],SLOT_DECODE
    je .chk_solo
    add rbp,CBSlot_size
    inc ecx
    jmp .find_solo
.chk_solo:
    cmp dword [rbp + CBSlot.spec_synced],0
    je .cb_parallel_dec
    mov eax,[rbp + CBSlot.pos]
    add eax,IK_SPEC_BLOCK
    cmp eax,IK_MAX_TOTAL
    ja .cb_parallel_dec
    mov eax,[rbp + CBSlot.max_new]
    sub eax,[rbp + CBSlot.emitted]
    cmp eax,2
    jb .cb_parallel_dec

    mov r14d,ecx
    mov edi,[rbp + CBSlot.last_tok]
    mov esi,[rbp + CBSlot.pos]
    mov edx,r14d
    lea rcx,[rbp + CBSlot.temp]
    lea r8,[rbp + CBSlot.draft_rng]
    call spec_run_round
    mov r12d,eax                ; n_emitted (1..8)

    inc dword [rbp + CBSlot.spec_attempts]
    mov eax,[g_last_n_draft]
    add [rbp + CBSlot.spec_dft],eax

    xor r13d,r13d
.cb_se_lp:
    cmp r13d,r12d
    jae .cb_se_done
    mov r10d,[spec_out_toks + r13*4]
    inc dword [rbp + CBSlot.pos]
    cmp r10d,IK_TOK_EOS
    je .cb_se_fin

    mov edi,[rbp + CBSlot.req_id]
    mov esi,r10d
    push r10
    call cb_emit_tok
    pop r10

    inc dword [rbp + CBSlot.emitted]
    mov [rbp + CBSlot.last_tok],r10d
    inc r13d
    mov eax,[rbp + CBSlot.emitted]
    cmp eax,[rbp + CBSlot.max_new]
    jae .cb_se_fin
    mov eax,[rbp + CBSlot.pos]
    cmp eax,IK_MAX_TOTAL
    jae .cb_se_fin
    jmp .cb_se_lp
.cb_se_fin:
    ; Count only emitted accepted drafts (r13d - 1, clamped >= 0) on early EOS/max_new
    cmp r13d,1
    jbe .cb_finish_rbp
    lea eax,[r13d - 1]
    add [rbp + CBSlot.spec_acc],eax
    jmp .cb_finish_rbp
.cb_se_done:
    lea eax,[r12d - 1]
    add [rbp + CBSlot.spec_acc],eax
    jmp .sched_loop

.cb_parallel_dec:
    ; Priority 3: Parallel multi-slot decode across all SLOT_DECODE slots
    xor r12d,r12d               ; B
    xor r13d,r13d               ; any_sampled
    xor ecx,ecx
    lea rbp,[cb_slots]
.pack_dec:
    cmp ecx,IK_MAX_SLOTS
    jae .pack_done
    cmp dword [rbp + CBSlot.state],SLOT_DECODE
    jne .pack_next
    mov eax,[rbp + CBSlot.last_tok]
    mov [b_tok_ids + r12*4],eax
    mov eax,[rbp + CBSlot.pos]
    mov [b_row_pos + r12*4],eax
    mov [b_row_slot + r12*4],ecx
    movss xmm0,[rbp + CBSlot.temp]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .pack_nosamp
    cmp dword [rbp + CBSlot.top_k],1
    je .pack_nosamp
    mov r13d,1
.pack_nosamp:
    inc r12d
.pack_next:
    add rbp,CBSlot_size
    inc ecx
    jmp .pack_dec
.pack_done:
    test r12d,r12d
    jz .sched_loop

    ; Priority 3a: Batched DFlash-2 speculative decode when M >= 2 synced slots have room.
    ; If any slot is ineligible (e.g. rem == 1 at asymmetric completion), service only the
    ; ineligible subset in plain decode so surviving synced slots stay in batched DFlash-2.
    cmp dword [g_spec_mode],2
    jne .cb_plain_dec
    cmp r12d,2
    jb .cb_plain_dec
    cmp r12d,16
    ja .cb_plain_dec
    xor ecx,ecx
    xor r8d,r8d                 ; n_non_elig
    xor r9d,r9d                 ; any_sampled among non-eligible slots
.chk_bspec:
    cmp ecx,r12d
    jae .chk_bspec_done
    mov eax,[b_row_slot + rcx*4]
    mov [cb_spec_slots + rcx*4],eax
    imul rdx,rax,CBSlot_size
    lea rbp,[cb_slots + rdx]
    cmp dword [rbp + CBSlot.spec_synced],0
    je .bspec_non_elig
    mov eax,[rbp + CBSlot.pos]
    add eax,IK_SPEC_BLOCK
    cmp eax,IK_MAX_TOTAL
    ja .bspec_non_elig
    mov eax,[rbp + CBSlot.max_new]
    sub eax,[rbp + CBSlot.emitted]
    cmp eax,2
    jb .bspec_non_elig
    inc ecx
    jmp .chk_bspec
.bspec_non_elig:
    mov eax,[b_tok_ids + rcx*4]
    mov [b_tok_ids + r8*4],eax
    mov eax,[b_row_pos + rcx*4]
    mov [b_row_pos + r8*4],eax
    mov eax,[b_row_slot + rcx*4]
    mov [b_row_slot + r8*4],eax
    cmp dword [rbp + CBSlot.temp],0
    je .bspec_ne_ns
    mov r9d,1
.bspec_ne_ns:
    inc r8d
    inc ecx
    jmp .chk_bspec
.chk_bspec_done:
    test r8d,r8d
    jz .do_cb_bspec
    mov r12d,r8d
    mov r13d,r9d
    jmp .cb_plain_dec
.do_cb_bspec:
    mov edi,r12d
    mov esi,r13d
    call cb_spec_df2_round
    jmp .sched_loop

.cb_plain_dec:
    ; Multi-slot plain decode does not inject drafter taps -> mark slots unsynced
    xor ecx,ecx
.clr_sync:
    cmp ecx,r12d
    jae .clr_sync_done
    mov eax,[b_row_slot + rcx*4]
    imul rax,rax,CBSlot_size
    mov dword [cb_slots + rax + CBSlot.spec_synced],0
    inc ecx
    jmp .clr_sync
.clr_sync_done:

    mov dword [g_save_taps],0
    mov dword [g_fwd_spec],0
    mov dword [g_fwd_cb],1
    mov [g_want_sample],r13d
    mov edi,r12d
    xor esi,esi
    mov edx,2                   ; all B LM rows
    xor ecx,ecx
    call inkling2_forward
    mov dword [g_fwd_cb],0
    mov dword [g_want_sample],0

    ; Commit emitted token for each decoding slot
    xor ebx,ebx
.cdec_lp:
    cmp ebx,r12d
    jae .sched_loop
    mov ecx,[b_row_slot + rbx*4]
    imul rax,rcx,CBSlot_size
    lea rbp,[cb_slots + rax]
    mov rdx,[g_arena]
    mov r10d,[rdx + ARENA_OUT_IDS + rbx*4]
    inc dword [rbp + CBSlot.pos]
    cmp r10d,IK_TOK_EOS
    je .cdec_fin

    mov edi,[rbp + CBSlot.req_id]
    mov esi,r10d
    push rbx
    push rbp
    push r10
    call cb_emit_tok
    pop r10
    pop rbp
    pop rbx

    inc dword [rbp + CBSlot.emitted]
    mov [rbp + CBSlot.last_tok],r10d
    mov eax,[rbp + CBSlot.emitted]
    cmp eax,[rbp + CBSlot.max_new]
    jae .cdec_fin
    mov eax,[rbp + CBSlot.pos]
    cmp eax,IK_MAX_TOTAL
    jae .cdec_fin
    jmp .cdec_next

.cdec_fin:
    push rbx
    mov rdi,rbp
    call cb_emit_spec
    mov edi,[rbp + CBSlot.req_id]
    mov esi,[rbp + CBSlot.emitted]
    mov dword [rbp + CBSlot.state],SLOT_FREE
    dec dword [cb_active]
    call cb_emit_done
    pop rbx
.cdec_next:
    inc ebx
    jmp .cdec_lp

.cb_finish_rbp:
    mov rdi,rbp
    call cb_emit_spec
    mov edi,[rbp + CBSlot.req_id]
    mov esi,[rbp + CBSlot.emitted]
    mov dword [rbp + CBSlot.state],SLOT_FREE
    dec dword [cb_active]
    call cb_emit_done
    jmp .sched_loop

.exit_server:
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

%else
; ============================================================================
; CLI Mode: chunked prefill + greedy/sampled/speculative decode on slot 0
; ============================================================================
run_cli_request:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; n_prompt
    mov r13d,esi                ; max_new
    mov qword [spec_tot_acc],0
    mov qword [spec_tot_dft],0

    ; Check if CLI sampling is enabled -> ebp (0=greedy, 1=sampled)
    xor ebp,ebp
    movss xmm0,[cli_samp + SampParams.temp]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .cli_samp_ok
    cmp dword [cli_samp + SampParams.top_k],1
    je .cli_samp_ok
    mov ebp,1
.cli_samp_ok:
    lea rax,[cli_samp]
    mov [g_cur_samp],rax

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_t0]
    mov eax,SYS_clock_gettime
    syscall

    ; Optional teacher-forcing logit dump (--tf N + PLASM_KLD_DUMP=<file>)
    cmp dword [cli_tf_steps],0
    je .cli_normal_pf

    ; Clamp n_tf (r13d) to [1, n_prompt - 1]; n_prefill (r12d) = n_prompt - n_tf
    mov r13d,[cli_tf_steps]
    cmp r12d,2
    jb .cli_normal_pf
    lea eax,[r12d - 1]
    cmp r13d,eax
    jbe .tf_cnt_ok
    mov r13d,eax
.tf_cnt_ok:
    sub r12d,r13d               ; r12d = n_prefill (>= 1)

    ; Open PLASM_KLD_DUMP file if set and write 16B MSLGT001 header (magic + u32 rows + u32 vocab)
    mov rsi,[g_kld_dump_path]
    test rsi,rsi
    jz .tf_pf_start
    mov edi,AT_FDCWD
    mov edx,0x241               ; O_WRONLY | O_CREAT | O_TRUNC
    mov r10d,0x1A4              ; 0644
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .tf_pf_start
    mov [g_kld_dump_fd],eax
    sub rsp,16
    mov rax,[mslgt_magic]
    mov [rsp+0],rax
    mov [rsp+8],r13d            ; u32 rows = n_tf
    mov dword [rsp+12],IK_VOCAB ; u32 vocab = 200058
    mov edi,[g_kld_dump_fd]
    mov rsi,rsp
    mov edx,16
    mov eax,SYS_write
    syscall
    add rsp,16

.tf_pf_start:
    xor ebx,ebx                 ; pos = 0
.tf_pf_lp:
    mov eax,r12d
    sub eax,ebx
    mov ecx,eax
    cmp ecx,IK_PF_CHUNK
    jbe .tf_pf_cp
    mov ecx,IK_PF_CHUNK
.tf_pf_cp:
    xor r8d,r8d
.tf_cp_lp:
    cmp r8d,ecx
    jae .tf_cp_done
    lea r9d,[ebx + r8d]
    mov r10d,[prompt_ids + r9*4]
    mov [b_tok_ids + r8*4],r10d
    inc r8d
    jmp .tf_cp_lp
.tf_cp_done:
    lea edx,[ebx + ecx]
    xor eax,eax
    cmp edx,r12d
    sete al                     ; is_final
    mov [g_want_logits],eax
    mov dword [g_want_sample],0
    mov dword [g_save_taps],0
    mov dword [g_fwd_cb],0
    mov dword [g_fwd_spec],0
    push rcx
    push rax
    mov edi,ecx
    mov esi,ebx
    mov edx,eax
    xor ecx,ecx
    call inkling2_forward
    pop rax
    pop rcx
    mov dword [g_want_logits],0
    add ebx,ecx
    test eax,eax
    jz .tf_pf_lp

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_t1]
    mov eax,SYS_clock_gettime
    syscall

    ; Dump step 0 logits (predicting prompt_ids[n_prefill]) + teacher-force steps 1..n_tf-1
    xor r15d,r15d
.tf_step_lp:
    ; Write f32[IK_VOCAB] from ACT_LM_LOGITS if dump fd open
    mov edi,[g_kld_dump_fd]
    test edi,edi
    js .tf_no_wr
    mov r8,[g_act]
    add r8,ACT_LM_LOGITS
    mov r9,IK_VOCAB * 4
.tf_wr_lp:
    test r9,r9
    jz .tf_no_wr
    mov edi,[g_kld_dump_fd]
    mov rsi,r8
    mov rdx,r9
    mov eax,SYS_write
    syscall
    test rax,rax
    jle .tf_no_wr
    add r8,rax
    sub r9,rax
    jmp .tf_wr_lp
.tf_no_wr:
    mov rax,[g_arena]
    mov r14d,[rax + ARENA_OUT_IDS]
    lea rdi,[m_tok]
    call kfd_print_str
    mov edi,r14d
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str

    inc r15d
    cmp r15d,r13d
    jae .tf_done
    mov eax,[prompt_ids + rbx*4]
    mov [b_tok_ids],eax
    mov dword [g_want_logits],1
    mov dword [g_want_sample],0
    mov dword [g_save_taps],0
    mov dword [g_fwd_cb],0
    mov dword [g_fwd_spec],0
    mov edi,1
    mov esi,ebx
    mov edx,1
    xor ecx,ecx
    call inkling2_forward
    mov dword [g_want_logits],0
    inc ebx
    jmp .tf_step_lp

.tf_done:
    mov edi,[g_kld_dump_fd]
    test edi,edi
    js .dec_done
    mov eax,SYS_close
    syscall
    mov dword [g_kld_dump_fd],-1
    jmp .dec_done

.cli_normal_pf:
    ; Chunked prefill (chunks up to IK_PF_CHUNK = 1024)
    xor ebx,ebx                 ; pos = 0
.pf_lp:
    mov eax,r12d
    sub eax,ebx
    mov ecx,eax
    cmp ecx,IK_PF_CHUNK
    jbe .pf_copy
    mov ecx,IK_PF_CHUNK
.pf_copy:
    xor r8d,r8d
.cp_lp:
    cmp r8d,ecx
    jae .cp_done
    lea r9d,[ebx + r8d]
    mov r10d,[prompt_ids + r9*4]
    mov [b_tok_ids + r8*4],r10d
    inc r8d
    jmp .cp_lp
.cp_done:
    lea edx,[ebx + ecx]
    xor eax,eax
    cmp edx,r12d
    sete al                     ; is_final

    xor r8d,r8d
    cmp dword [g_spec_mode],1
    je .cli_taps_on
    cmp dword [g_spec_mode],2
    jne .cli_taps_set
    lea r9d,[edx + 4096]
    cmp r9d,r12d
    jb .cli_taps_set
.cli_taps_on:
    mov r8d,1
.cli_taps_set:
    mov [g_save_taps],r8d

    mov dword [g_want_sample],0
    test eax,eax
    jz .pf_fwd
    mov [g_want_sample],ebp
.pf_fwd:
    mov dword [g_fwd_cb],0
    mov dword [g_fwd_spec],0
    push rcx
    push rax
    mov edi,ecx
    mov esi,ebx
    mov edx,eax
    xor ecx,ecx
    call inkling2_forward
    pop rax
    pop rcx
    mov dword [g_want_sample],0
    mov r8d,[g_save_taps]
    mov dword [g_save_taps],0

    test r8d,r8d
    jz .pf_next
    push rcx
    push rax
    mov edi,ecx
    mov esi,ebx
    xor edx,edx
    call spec_inject_taps
    pop rax
    pop rcx
.pf_next:
    add ebx,ecx
    test eax,eax
    jz .pf_lp

    mov rax,[g_arena]
    mov r14d,[rax + ARENA_OUT_IDS]

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_t1]
    mov eax,SYS_clock_gettime
    syscall

    ; Decode loop
    xor r15d,r15d
.dec_lp:
    cmp r15d,r13d
    jae .dec_done
    cmp r14d,IK_TOK_EOS
    je .dec_done

    lea rdi,[m_tok]
    call kfd_print_str
    mov edi,r14d
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str

    inc r15d
    cmp r15d,r13d
    jae .dec_done
    cmp ebx,IK_MAX_TOTAL
    jae .dec_done

    ; Speculative decode when drafter is active & room for block
    cmp dword [g_spec_mode],0
    je .dec_b1
    lea eax,[ebx + IK_SPEC_BLOCK]
    cmp eax,IK_MAX_TOTAL
    ja .dec_b1
    mov eax,r13d
    sub eax,r15d
    cmp eax,2
    jb .dec_b1

    mov edi,r14d
    mov esi,ebx
    xor edx,edx
    lea rcx,[cli_samp]
    lea r8,[cli_draft_rng]
    call spec_run_round
    mov ecx,eax                 ; n_emitted (1..8)

    mov eax,[g_last_n_draft]
    add qword [spec_tot_dft],rax

    ; Emit spec_out_toks[0..n_emitted-2]; last token becomes next anchor r14d
    xor r8d,r8d
    lea r9d,[ecx - 1]
.cli_se_lp:
    cmp r8d,r9d
    jae .cli_se_bonus
    mov r14d,[spec_out_toks + r8*4]
    inc ebx
    cmp r14d,IK_TOK_EOS
    je .cli_se_early
    push r8
    push r9
    lea rdi,[m_tok]
    call kfd_print_str
    mov edi,r14d
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    pop r9
    pop r8
    inc r15d
    inc r8d
    cmp r15d,r13d
    jae .cli_se_early
    cmp ebx,IK_MAX_TOTAL
    jae .cli_se_early
    jmp .cli_se_lp
.cli_se_early:
    add qword [spec_tot_acc],r8
    jmp .dec_done
.cli_se_bonus:
    add qword [spec_tot_acc],r9
    mov r14d,[spec_out_toks + r9*4]
    inc ebx
    jmp .dec_lp

.dec_b1:
    mov [b_tok_ids],r14d
    mov dword [g_save_taps],0
    mov dword [g_fwd_cb],0
    mov dword [g_fwd_spec],0
    mov [g_want_sample],ebp
    mov edi,1
    mov esi,ebx
    mov edx,1
    xor ecx,ecx
    call inkling2_forward
    mov dword [g_want_sample],0
    mov rax,[g_arena]
    mov r14d,[rax + ARENA_OUT_IDS]
    inc ebx
    jmp .dec_lp

.dec_done:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_t2]
    mov eax,SYS_clock_gettime
    syscall

    lea rdi,[m_pf_ms]
    call kfd_print_str
    lea rdi,[ts_t0]
    lea rsi,[ts_t1]
    call diff_time_ms
    mov rdi,rax
    call print_dec
    lea rdi,[m_nl]
    call kfd_print_str

    lea rdi,[m_dec_tok]
    call kfd_print_str
    mov rdi,r15
    call print_dec

    lea rdi,[m_dec_ms]
    call kfd_print_str
    lea rdi,[ts_t1]
    lea rsi,[ts_t2]
    call diff_time_ms
    mov rbp,rax
    mov rdi,rax
    call print_dec

    lea rdi,[m_dec_tps]
    call kfd_print_str
    xor eax,eax
    cmp r15,2
    jb .pr_tps
    test rbp,rbp
    jz .pr_tps
    mov rax,r15
    dec rax
    imul rax,rax,100000
    xor edx,edx
    div rbp
.pr_tps:
    mov rdi,rax
    call print_dec
    lea rdi,[m_nl]
    call kfd_print_str

    cmp qword [spec_tot_dft],0
    je .cli_ret
    lea rdi,[m_ds_acc]
    cmp dword [g_spec_mode],2
    jne .pr_acc_lbl
    lea rdi,[m_df2_acc]
.pr_acc_lbl:
    call kfd_print_str
    mov rdi,[spec_tot_acc]
    call print_dec
    lea rdi,[m_slash]
    call kfd_print_str
    mov rdi,[spec_tot_dft]
    call print_dec
    lea rdi,[m_nl]
    call kfd_print_str

.cli_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endif

; ============================================================================
; Entry point: _start
; ============================================================================
_start:
    mov r12,[rsp]
    lea r13,[rsp+8]
    mov qword [cli_model_path],0
    mov qword [cli_dspark_path],0
    mov qword [cli_df2_path],0
    mov qword [cli_ids_path],0
    mov dword [cli_max_new],32
    mov dword [cli_no_screen],0
    mov dword [cli_no_spec],0
    mov dword [g_spec_mode],0
    mov dword [cli_samp + SampParams.temp],0
    mov dword [cli_samp + SampParams.top_p],0x3F800000
    mov dword [cli_samp + SampParams.top_k],0
    mov dword [cli_samp + SampParams.min_p],0
    mov qword [cli_seed_val],0
    mov dword [g_wmma_i8],0
    mov dword [g_kv8],0
    mov dword [g_want_logits],0
    mov dword [cli_tf_steps],0
    mov qword [g_kld_dump_path],0
    mov dword [g_kld_dump_fd],-1

    ; Parse PLASM_WMMA_I8=0/1/2 (explicit), PLASM_WMMA_I8_DECODE=1 (fallback),
    ; PLASM_KV8=1/0, and PLASM_KLD_DUMP=<path> from envp
    lea r14,[r13 + r12*8 + 8]
    xor r15d,r15d
.env_lp:
    mov rdi,[r14]
    test rdi,rdi
    jz .env_done
    lea rsi,[env_wmma_i8_dec]
    call mp_str_eq
    test eax,eax
    jz .env_chk_prefix
    test r15d,r15d
    jnz .env_next
    mov dword [g_wmma_i8],2
    jmp .env_next
.env_chk_prefix:
    mov rdi,[r14]
    lea rsi,[env_wmma_i8]
    xor ecx,ecx
.env_cmp:
    mov al,[rsi + rcx]
    test al,al
    jz .env_hit
    cmp al,[rdi + rcx]
    jne .env_chk_kv8
    inc ecx
    jmp .env_cmp
.env_hit:
    cmp byte [rdi + rcx + 1],0
    jne .env_next
    mov al,[rdi + rcx]
    cmp al,'1'
    jne .env_chk2
    mov dword [g_wmma_i8],1
    mov r15d,1
    jmp .env_next
.env_chk2:
    cmp al,'2'
    jne .env_chk0
    mov dword [g_wmma_i8],2
    mov r15d,1
    jmp .env_next
.env_chk0:
    cmp al,'0'
    jne .env_next
    mov dword [g_wmma_i8],0
    mov r15d,1
    jmp .env_next
.env_chk_kv8:
    lea rsi,[env_kv8]
    xor ecx,ecx
.env_kv8_cmp:
    mov al,[rsi + rcx]
    test al,al
    jz .env_kv8_hit
    cmp al,[rdi + rcx]
    jne .env_chk_kld
    inc ecx
    jmp .env_kv8_cmp
.env_kv8_hit:
    cmp byte [rdi + rcx + 1],0
    jne .env_next
    mov al,[rdi + rcx]
    cmp al,'1'
    jne .env_kv8_chk0
    mov dword [g_kv8],1
    jmp .env_next
.env_kv8_chk0:
    cmp al,'0'
    jne .env_next
    mov dword [g_kv8],0
    jmp .env_next
.env_chk_kld:
    lea rsi,[env_kld_dump]
    xor ecx,ecx
.env_kld_cmp:
    mov al,[rsi + rcx]
    test al,al
    jz .env_kld_hit
    cmp al,[rdi + rcx]
    jne .env_next
    inc ecx
    jmp .env_kld_cmp
.env_kld_hit:
    cmp byte [rdi + rcx],0
    je .env_next
    lea rax,[rdi + rcx]
    mov [g_kld_dump_path],rax
.env_next:
    add r14,8
    jmp .env_lp
.env_done:

    mov rbx,1
.arg_lp:
    cmp rbx,r12
    jae .args_done
    mov rdi,[r13 + rbx*8]
    lea rsi,[mp_s_opt_model_dir]
    call mp_str_eq
    test eax,eax
    jz .chk_model
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13 + rbx*8]
    call mp_set_model_dir
    inc rbx
    jmp .arg_lp
.chk_model:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_model]
    call mp_str_eq
    test eax,eax
    jz .chk_ids
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rax,[r13 + rbx*8]
    mov [cli_model_path],rax
    inc rbx
    jmp .arg_lp
.chk_ids:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_ids_file]
    call mp_str_eq
    test eax,eax
    jz .chk_noscr
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rax,[r13 + rbx*8]
    mov [cli_ids_path],rax
    inc rbx
    jmp .arg_lp
.chk_noscr:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_no_screen]
    call mp_str_eq
    test eax,eax
    jz .chk_nospec
    mov dword [cli_no_screen],1
    inc rbx
    jmp .arg_lp
.chk_nospec:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_no_spec]
    call mp_str_eq
    test eax,eax
    jz .chk_dspark
    mov dword [cli_no_spec],1
    inc rbx
    jmp .arg_lp
.chk_dspark:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_dspark]
    call mp_str_eq
    test eax,eax
    jz .chk_df2
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rax,[r13 + rbx*8]
    mov [cli_dspark_path],rax
    mov qword [cli_df2_path],0
    inc rbx
    jmp .arg_lp
.chk_df2:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_dflash2]
    call mp_str_eq
    test eax,eax
    jz .chk_temp
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rax,[r13 + rbx*8]
    mov [cli_df2_path],rax
    mov qword [cli_dspark_path],0
    inc rbx
    jmp .arg_lp
.chk_temp:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_temp]
    call mp_str_eq
    test eax,eax
    jz .chk_topp
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13 + rbx*8]
    call parse_f32_zstr
    mov [cli_samp + SampParams.temp],eax
    inc rbx
    jmp .arg_lp
.chk_topp:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_top_p]
    call mp_str_eq
    test eax,eax
    jz .chk_topk
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13 + rbx*8]
    call parse_f32_zstr
    mov [cli_samp + SampParams.top_p],eax
    inc rbx
    jmp .arg_lp
.chk_topk:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_top_k]
    call mp_str_eq
    test eax,eax
    jz .chk_minp
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13 + rbx*8]
    call parse_u64_zstr
    mov [cli_samp + SampParams.top_k],eax
    inc rbx
    jmp .arg_lp
.chk_minp:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_min_p]
    call mp_str_eq
    test eax,eax
    jz .chk_seed
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13 + rbx*8]
    call parse_f32_zstr
    mov [cli_samp + SampParams.min_p],eax
    inc rbx
    jmp .arg_lp
.chk_seed:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_seed]
    call mp_str_eq
    test eax,eax
    jz .chk_novcut
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13 + rbx*8]
    call parse_u64_zstr
    mov [cli_seed_val],rax
    inc rbx
    jmp .arg_lp
.chk_novcut:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_no_vcut]
    call mp_str_eq
    test eax,eax
    jz .chk_maxd
    mov dword [cli_no_vcut],1
    inc rbx
    jmp .arg_lp
.chk_maxd:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_max_draft]
    call mp_str_eq
    test eax,eax
    jz .chk_wmma_i8
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13 + rbx*8]
    call parse_u64_zstr
    mov [cli_max_draft],eax
    inc rbx
    jmp .arg_lp
.chk_wmma_i8:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_wmma_i8]
    call mp_str_eq
    test eax,eax
    jz .chk_wmma_i8_dec
    mov dword [g_wmma_i8],1
    inc rbx
    jmp .arg_lp
.chk_wmma_i8_dec:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_wmma_i8_dec]
    call mp_str_eq
    test eax,eax
    jz .chk_kv8
    mov dword [g_wmma_i8],2
    inc rbx
    jmp .arg_lp
.chk_kv8:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_kv8]
    call mp_str_eq
    test eax,eax
    jz .chk_tf
    mov dword [g_kv8],1
    inc rbx
    jmp .arg_lp
.chk_tf:
    mov rdi,[r13 + rbx*8]
    lea rsi,[opt_tf]
    call mp_str_eq
    test eax,eax
    jz .chk_num
    inc rbx
    cmp rbx,r12
    jae .e_args
    mov rdi,[r13 + rbx*8]
    call parse_u64_zstr
    mov [cli_tf_steps],eax
    inc rbx
    jmp .arg_lp
.chk_num:
    mov rdi,[r13 + rbx*8]
    call parse_u64_zstr
    test eax,eax
    jz .next_arg
    mov [cli_max_new],eax
.next_arg:
    inc rbx
    jmp .arg_lp
.args_done:

    mov rdi,[cli_seed_val]
    call ik_splitmix64_seed
    mov [cli_samp + SampParams.rng_state],rax
    mov rdi,[cli_seed_val]
    mov rcx,0xD5AA123456789ABC
    xor rdi,rcx
    call ik_splitmix64_seed
    mov [cli_draft_rng],rax

%ifndef SERVE_CB
    lea rdi,[m_banner]
    call kfd_print_str
%endif

    call kfd_init
    test rax,rax
    js .e_init

    mov rdi,KSLOT_ARENA_SIZE
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_arena],rax

    mov rdi,KSLOT_CODE_SIZE
    mov rsi,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_code_vram],rax

%macro COPY_K 3
%if (%2_SZ) > (%3)
    %fatal Kernel %2 exceeds KSLOT limit
%endif
    mov rdi,[g_code_vram]
    add rdi,(%1)
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
%endmacro

    COPY_K KSLOT_RMSNORM_Q8,        bk_rmsnorm_q8,         0x4000
    COPY_K KSLOT_ATTN_RES_MIX,      bk_attn_res_mix,       0x4000
    COPY_K KSLOT_LOOP_CTRL_DOWN,    bk_loop_ctrl_down,     0x4000
    COPY_K KSLOT_LOOP_CTRL_APPLY,   bk_loop_ctrl_apply,    0x4000
    COPY_K KSLOT_SCONV4,            bk_sconv4,             0x4000
    COPY_K KSLOT_SCONV4_COMMIT,     bk_sconv4_commit,      0x4000
    COPY_K KSLOT_QKVR_PREP,         bk_qkvr_prep,          0x4000
    COPY_K KSLOT_GEMV_Q8_FAST,      bk_gemv_q8_fast,       0x4000
    COPY_K KSLOT_GEMV_SMALL,        bk_gemv_small,         0x4000
    COPY_K KSLOT_ATTN_DEC_S1,       bk_attn_dec_s1,        0x4000
    COPY_K KSLOT_ATTN_DEC_S2,       bk_attn_dec_s2,        0x4000
    COPY_K KSLOT_ROUTER_IK,         bk_router_ik,          0x4000
    COPY_K KSLOT_ROUTER_DEDUP_IK,   bk_router_dedup_ik,    0x4000
    COPY_K KSLOT_MOE_GU_NVFP4_B8,   bk_moe_gu_nvfp4_b8,    0x4000
    COPY_K KSLOT_MOE_DN_NVFP4_B8,   bk_moe_dn_nvfp4_b8,    0x4000
    COPY_K KSLOT_MOE_GU_Q5K_B8,     bk_moe_gu_q5k_b8,      0x4000
    COPY_K KSLOT_MOE_DN_Q8_B8,      bk_moe_dn_q8_b8,       0x4000
    COPY_K KSLOT_MOE_GROUP_TOKENS,  bk_moe_group_tokens,   0x4000
    COPY_K KSLOT_MOE_GU_NVFP4_PF,   bk_moe_gu_nvfp4_pf,    0x4000
    COPY_K KSLOT_MOE_DN_NVFP4_PF,   bk_moe_dn_nvfp4_pf,    0x4000
    COPY_K KSLOT_MOE_GU_Q5K_PF,     bk_moe_gu_q5k_pf,      0x4000
    COPY_K KSLOT_MOE_DN_Q8_PF,      bk_moe_dn_q8_pf,       0x4000
    COPY_K KSLOT_MOE_REDUCE,        bk_moe_reduce,         0x4000
    COPY_K KSLOT_LMHEAD_Q8_FULL,    bk_lmhead_q8_full,     0x4000
    COPY_K KSLOT_ARGMAX_PARTIALS,   bk_argmax_partials,    0x4000
    COPY_K KSLOT_HEAD_SCREEN_2BIT,  bk_head_screen_2bit,   0x4000
    COPY_K KSLOT_HEAD_PICK_TOPH,    bk_head_pick_toph,     0x4000
    COPY_K KSLOT_HEAD_VERIFY_Q8,    bk_head_verify_q8,     0x4000
    COPY_K KSLOT_Q8_WMMA_PF_V2,     bk_q8_wmma_pf_v2,      0x4000
    COPY_K KSLOT_ATTN_WMMA_PF,      bk_attn_wmma_pf,       0x4000
    COPY_K KSLOT_LOGIT_SAMPLE,      bk_logit_sample,       0x8000
    COPY_K KSLOT_COPY_F32,          bk_copy_f32,           0x4000
    COPY_K KSLOT_ADD_F32,           bk_add_f32,            0x4000
    COPY_K KSLOT_DSPARK_CTX_MIX,    bk_dspark_ctx_mix,     0x4000
    COPY_K KSLOT_DSPARK_ROPE_KV,    bk_dspark_rope_kv,     0x4000
    COPY_K KSLOT_DSPARK_ATTN,       bk_dspark_attn,        0x4000
    COPY_K KSLOT_DSPARK_SWIGLU,     bk_dspark_swiglu,      0x4000
    COPY_K KSLOT_DSPARK_RNN_STEP,   bk_dspark_rnn_step,    0x4000
    COPY_K KSLOT_DSPARK_MARKOV_LOG, bk_dspark_markov_log,  0x4000
    COPY_K KSLOT_DF2_CONCAT_Q8,     bk_df2_concat_q8,      0x4000
    COPY_K KSLOT_DF2_DYN_CONV_Q8,   bk_df2_dyn_conv_q8,    0x4000
    COPY_K KSLOT_DF2_QK_ROPE_KV,    bk_df2_qk_rope_kv,     0x4000
    COPY_K KSLOT_DF2_NONCAUSAL_GQA, bk_df2_noncausal_gqa,  0x4000
    COPY_K KSLOT_DF2_SWIGLU_Q8,     bk_df2_swiglu_q8,      0x4000
    COPY_K KSLOT_DF2_TOPK16_S1,     bk_df2_topk16_s1,      0x4000
    COPY_K KSLOT_DF2_TOPK16_S2,     bk_df2_topk16_s2,      0x4000
    COPY_K KSLOT_EMBED_TOKS,        bk_embed_toks,         0x4000
    COPY_K KSLOT_ATTN_WMMA_PF_I8,   bk_attn_wmma_pf_i8,    0x8000
    COPY_K KSLOT_Q8_WMMA_B16_I8,    bk_q8_wmma_b16_i8,     0x4000
    COPY_K KSLOT_HEAD_SCREEN_2BIT_I8, bk_head_screen_2bit_i8, 0x4000
    COPY_K KSLOT_QKVR_PREP_KV8,     bk_qkvr_prep_kv8,      0x4000
    COPY_K KSLOT_ATTN_DEC_S1_KV8,   bk_attn_dec_s1_kv8,    0x8000
    COPY_K KSLOT_ATTN_WMMA_PF_KV8,  bk_attn_wmma_pf_kv8,   0x8000
    COPY_K KSLOT_ATTN_WMMA_PF_I8_KV8, bk_attn_wmma_pf_i8_kv8, 0x8000

    mov rdi,ACT_TOTAL_BYTES
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_act],rax

    mov rdi,DRAFT_TOTAL_BYTES
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_draft_act],rax

    mov rdi,[g_act]
    add rdi,ACT_UE4M3_LUT
    call inkling2_upload_ue4m3_lut
    sfence

    ; Load Inkling-2-Mini trunk GGUF
    mov rdi,[cli_model_path]
    test rdi,rdi
    jnz .load_model
    lea rdi,[gguf_path_buf]
    lea rsi,[rel_gguf]
    call mp_resolve_path
    lea rdi,[gguf_path_buf]
.load_model:
    call inkling2_load_model

    ; Optionally load drafter (mutually exclusive: explicit --dflash2, --dspark, or auto DSpark)
    cmp dword [cli_no_spec],0
    jne .drafter_done
    mov rdi,[cli_df2_path]
    test rdi,rdi
    jnz .load_df2
    mov rdi,[cli_dspark_path]
    test rdi,rdi
    jnz .load_dspark
    lea rdi,[draft_path_buf]
    lea rsi,[rel_dspark]
    call mp_resolve_path
    lea rdi,[draft_path_buf]
.load_dspark:
    call dspark_load_model
    cmp dword [g_ds_enabled],0
    je .drafter_done
    mov dword [g_spec_mode],1
    jmp .drafter_done
.load_df2:
    call df2_load_model
    cmp dword [g_df2_enabled],0
    je .drafter_done
    mov dword [g_spec_mode],2
.drafter_done:

%ifdef SERVE_CB
    jmp run_cb_server
%else
    mov rsi,[cli_ids_path]
    test rsi,rsi
    jz .def_tok
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e_ids
    mov r14,rax
    xor r12,r12
    mov r13,IK_MAX_TOTAL * 4
.rd_lp:
    cmp r12,r13
    jae .rd_done
    mov edi,r14d
    lea rsi,[prompt_ids + r12]
    mov rdx,r13
    sub rdx,r12
    mov eax,SYS_read
    syscall
    test rax,rax
    js .e_ids
    jz .rd_done
    add r12,rax
    jmp .rd_lp
.rd_done:
    cmp r12,4
    jb .e_ids
    shr r12,2
    mov edi,r14d
    mov eax,SYS_close
    syscall
    jmp .cli_go
.def_tok:
    mov dword [prompt_ids],1
    mov r12d,1
.cli_go:
    mov edi,r12d
    mov esi,[cli_max_new]
    call run_cli_request
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
%endif

.e_args:
    mov rdi,0xE010
    jmp fail_exit
.e_init:
    mov rdi,0xE011
    jmp fail_exit
.e_alloc:
    mov rdi,0xE012
    jmp fail_exit
.e_ids:
    mov rdi,0xE013
    jmp fail_exit
