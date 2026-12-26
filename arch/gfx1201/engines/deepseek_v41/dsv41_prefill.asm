; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/dsv41_prefill.asm
; Zero-Libc Wide-Chunk Batched FP16 WMMA Prefill Engine for DeepSeek-V4.1-Flash
; STQ (gfx1201 R9700 + gfx1151 Strix Halo).
;
; Supports 1 <= B <= 384 (fits inside DSV41_WIN_RING_CAP=512 with win=128)
; without modifying Dsv41Ctx: B <= ctx->pf_chunk reuses ctx arenas directly,
; while B > ctx->pf_chunk lazily allocates a cached wide scratch arena in .bss.
;
; Key pipeline optimizations:
;   - Per-bucket wave slicing (single-wave MoE on Halo 96 GiB, zero mid-layer sync)
;   - Safe cnt > 64 expert chunk splitting (up to 512 work items in GTT)
;   - 16-way parallel Sparse Indexer scoring + radix top-K (16x fewer barriers)
;   - Dynamic split_k reduction when wide B already saturates GPU CUs
;   - Engram L1/L14 SSD read prefetch overlapped with L0/L13 MoE GPU execution
;
; Exports (x86-64 System V ABI, zero libc):
;   dsv41_prefill_chunk(Dsv41Ctx *ctx, const u32 *tok_ids, u32 n_tok,
;                       u32 pos0, u32 want_logits) -> i32
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "dsv41_engine.inc"
%include "stq_tables.inc"

%define PF_WIDE_MAX_B           384
%define PF_MAX_WORK_ITEMS       512
%define PF_IDX_PAR              16
%define PF_KARG_SOFT_LIMIT      1600
%define PF_PROT_RW              3
%define PF_MAP_PRIV_ANON        0x22
%define PF_ALIGN_256            256
%define PF_ALIGN_4K             4096

%define LM_SUB_B                384
%define LM_WAVE_MAX_ASSIGN      4096
%define LM_SLAB_HALF_DISC       8
%define LM_SLAB_HALF_UNI        16
%define LM_SLAB_TOTAL_MAX       32
%define LM_URING_ENTRIES        128
%define STQ_MOE_FLAG_COMPACT    8

%ifdef GFX1151
%define PF_TARGET_WGS           40
%else
%define PF_TARGET_WGS           64
%endif

extern kfd_alloc
extern kfd_enqueue
extern kfd_kick
extern kfd_sync
extern dsv41_weights_prefetch_batch
extern dsv41_weights_resolve_batch
extern dsv41_weights_unpin_batch
extern engram_hash_rows
extern engram_table_read_rows
extern eng_alloc_karg
extern eng_run_final_head
extern eng_debug_dump_logits
extern dsv41_dspark_commit_main

; Active buffer pointers for the current dsv41_prefill_chunk call
struc PfBufs
    .x_hc_va:               resq 1
    .cpre_a_va:             resq 1
    .cpre_b_va:             resq 1
    .hc_post_va:            resq 1
    .hc_comb_va:            resq 1
    .h_norm_va:             resq 1
    .xh_fp16_va:            resq 1
    .qr_buf_va:             resq 1
    .q_buf_va:              resq 1
    .kv_in_va:              resq 1
    .comp_kv_in_va:         resq 1
    .comp_gate_in_va:       resq 1
    .latent_out_va:         resq 1
    .idx_q_buf_va:          resq 1
    .idx_k_in_va:           resq 1
    .idx_w_buf_va:          resq 1
    .attn_out_va:           resq 1
    .wo_mid_va:             resq 1
    .sublayer_out_va:       resq 1
    .router_logits_va:      resq 1
    .moe_mid_va:            resq 1
    .dn_slot_va:            resq 1
    .shexp_gate_va:         resq 1
    .shexp_up_va:           resq 1
    .shexp_out_va:          resq 1
    .engram_f32_va:         resq 1
    .engram_kv_va:          resq 1
    .split_buf_va:          resq 1
    .topk_idx_va:           resq 1
    .cand_blocks_va:        resq 1
    .tok_ids_va:            resq 1
    .topk_ids_va:           resq 1
    .topk_w_va:             resq 1
    .engram_raw_w_va:       resq 1
    .engram_raw_s_va:       resq 1
    .tok_list_va:           resq 1
    .slot_list_va:          resq 1
    .engram_rows:           resq 1
endstruc

; 512-entry GTT work-item table pointers for cnt > 64 expert splits
struc PfWorkGtt
    .gate_ptrs_va:          resq 1
    .up_ptrs_va:            resq 1
    .dn_ptrs_va:            resq 1
    .gate_suh_ptrs_va:      resq 1
    .gate_svh_ptrs_va:      resq 1
    .up_suh_ptrs_va:        resq 1
    .up_svh_ptrs_va:        resq 1
    .dn_suh_ptrs_va:        resq 1
    .dn_svh_ptrs_va:        resq 1
    .gate_n_va:             resq 1
    .up_n_va:               resq 1
    .dn_n_va:               resq 1
    .uniq_cnt_va:           resq 1
    .uniq_off_va:           resq 1
endstruc

section .bss

alignb 64
g_pf_cur:                   resb PfBufs_size
alignb 64
g_pf_wide:                  resb PfBufs_size
g_pf_wide_cap:              resd 1
g_pf_wide_pad:              resd 1
g_pf_wide_act_va:           resq 1
g_pf_wide_gtt_va:           resq 1
g_pf_wide_eng_sz:           resq 1

alignb 64
g_work_gtt:                 resb PfWorkGtt_size
g_work_gtt_base:            resq 1

alignb 64
g_idx_scores_va:            resq 1
g_idx_bmax_va:              resq 1
g_idx_scores_stride:        resq 1
g_idx_bmax_stride:          resq 1
g_idx_cap_seq:              resd 1
g_idx_pad:                  resd 1

alignb 64
g_pf_cand_active:           resb 512
g_pf_ds_targets_va:         resq 1          ; lazy f32[128, 15360] = 7.5 MiB for DSpark tail capture

alignb 64
g_hm_hit_u:                 resd DSV41_N_EXPERTS
g_hm_hit_rec:               resd DSV41_N_EXPERTS
g_hm_miss_u:                resd DSV41_N_EXPERTS
g_hm_miss_rec:              resd DSV41_N_EXPERTS
g_hm_hit_vas:               resq DSV41_N_EXPERTS
g_hm_miss_vas:              resq DSV41_N_EXPERTS
g_dedup_e:                  resd DSV41_N_EXPERTS
g_dedup_cnt:                resd DSV41_N_EXPERTS
g_dedup_off:                resd DSV41_N_EXPERTS

; Layer-Major Prefill lazy prompt-length arenas & constant-size wave/slab state
alignb 64
g_lm_cap:                   resd 1
g_lm_wave_ready:            resd 1
g_lm_gpu_va:                resq 1
g_lm_x_hc_va:               resq 1
g_lm_cpre_a_va:             resq 1
g_lm_cpre_b_va:             resq 1
g_lm_h_norm_va:             resq 1
g_lm_hc_post_va:            resq 1
g_lm_hc_comb_va:            resq 1
g_lm_moe_out_va:            resq 1
g_lm_topk_idx_va:           resq 1
g_lm_cand_blocks_va:        resq 1
g_lm_gtt_va:                resq 1
g_lm_tok_ids_va:            resq 1
g_lm_topk_ids_va:           resq 1
g_lm_topk_w_va:             resq 1
g_lm_host_va:               resq 1
g_lm_host_sz:               resq 1
g_lm_engram_rows:           resq 1
g_lm_flat_tok:              resq 1
g_lm_flat_w:                resq 1
g_lm_tok_cnt:               resq 1
g_lm_tok_pos:               resq 1
g_lm_cand_active:           resq 1

; Constant-size compact wave MoE scratch (116 MiB GPU + 128 KiB GTT)
alignb 64
g_lm_moe_mid_va:            resq 1
g_lm_dn_tmp_va:             resq 1
g_lm_w_gtt_va:              resq 1
g_lm_w_tok_list_va:         resq 1
g_lm_w_w_va:                resq 1
g_lm_w_tok_id_va:           resq 1
g_lm_w_tok_off_va:          resq 1
g_lm_w_src_row_va:          resq 1

; Constant-size double-buffered Transient Prefill Slab (2x8 discrete / 2x16 unified) + io_uring
alignb 64
g_lm_slab_ready:            resd 1
g_lm_ur_fd:                 resd 1
g_lm_slab_half:             resd 1
g_lm_slab_pad:              resd 1
g_lm_slab_stride:           resq 1
g_lm_slab_gpu_va:           resq 1
g_lm_slab_bounce_va:        resq 1
g_lm_slab_bounce_sz:        resq 1
g_lm_slab_half_vas:         resq LM_SLAB_TOTAL_MAX
g_lm_slab_half_bytes:       resd LM_SLAB_TOTAL_MAX
g_lm_slab_half_cnt:         resd 2
g_lm_slab_half_inflight:    resd 2
g_lm_ur_sq_entries:         resd 1
g_lm_ur_cq_entries:         resd 1
g_lm_ur_sq_mask:            resd 1
g_lm_ur_cq_mask:            resd 1
g_lm_ur_pending_sq:         resd 1
g_lm_ur_pad:                resd 1
g_lm_ur_sq_ring:            resq 1
g_lm_ur_sq_head:            resq 1
g_lm_ur_sq_tail:            resq 1
g_lm_ur_sq_array:           resq 1
g_lm_ur_sqes:               resq 1
g_lm_ur_cq_ring:            resq 1
g_lm_ur_cq_head:            resq 1
g_lm_ur_cq_tail:            resq 1
g_lm_ur_cqes:               resq 1

section .text

global dsv41_prefill_chunk
global dsv41_prefill_layer_major

; ============================================================================
; Internal: pf_ensure_karg_room(ctx [rdi], need [esi])
; Flushes GPU and resets karg_cursor if ring is near full.
; ============================================================================
pf_ensure_karg_room:
    mov eax, [rdi + Dsv41Ctx.karg_cursor]
    add eax, esi
    cmp eax, PF_KARG_SOFT_LIMIT
    jb .ok
    push rbx
    mov rbx, rdi
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0
    pop rbx
.ok:
    ret

; ============================================================================
; Internal: pf_setup_buffers(ctx [rdi], B [esi]) -> eax (0 ok, <0 err)
; Populates g_pf_cur (reusing ctx->pf_* when B <= ctx->pf_chunk, else lazy
; .bss wide arena), ensures 512-entry g_work_gtt, and ensures 16-slot parallel
; indexer scores/bmax buffers.
; ============================================================================
pf_setup_buffers:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24
    mov rbx, rdi                    ; ctx
    mov r12d, esi                   ; B

    ; 1. Lazily allocate 512-entry GTT work-item tables once (64 KiB)
    cmp qword [g_work_gtt_base], 0
    jne .work_gtt_ok
    mov rdi, 65536
    mov rsi, KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [g_work_gtt_base], rax
    add qword [rbx + Dsv41Ctx.ctx_gpu_bytes], 65536

    ; Zero 64 KiB
    mov rdi, rax
    mov rdx, rax
    xor eax, eax
    mov ecx, 65536 / 8
    rep stosq
    mov rax, rdx

    %macro SLICE_WG 2
        mov [g_work_gtt + PfWorkGtt.%1], rax
        add rax, (%2)
    %endmacro
    SLICE_WG gate_ptrs_va,      PF_MAX_WORK_ITEMS * 8
    SLICE_WG up_ptrs_va,        PF_MAX_WORK_ITEMS * 8
    SLICE_WG dn_ptrs_va,        PF_MAX_WORK_ITEMS * 8
    SLICE_WG gate_suh_ptrs_va,  PF_MAX_WORK_ITEMS * 8
    SLICE_WG gate_svh_ptrs_va,  PF_MAX_WORK_ITEMS * 8
    SLICE_WG up_suh_ptrs_va,    PF_MAX_WORK_ITEMS * 8
    SLICE_WG up_svh_ptrs_va,    PF_MAX_WORK_ITEMS * 8
    SLICE_WG dn_suh_ptrs_va,    PF_MAX_WORK_ITEMS * 8
    SLICE_WG dn_svh_ptrs_va,    PF_MAX_WORK_ITEMS * 8
    SLICE_WG gate_n_va,         PF_MAX_WORK_ITEMS * 4
    SLICE_WG up_n_va,           PF_MAX_WORK_ITEMS * 4
    SLICE_WG dn_n_va,           PF_MAX_WORK_ITEMS * 4
    SLICE_WG uniq_cnt_va,       PF_MAX_WORK_ITEMS * 4
    SLICE_WG uniq_off_va,       PF_MAX_WORK_ITEMS * 4

.work_gtt_ok:
    ; 2. Lazily allocate 16-way parallel Indexer scores + bmax arena
    mov eax, [rbx + Dsv41Ctx.max_seq]
    cmp eax, [g_idx_cap_seq]
    jbe .idx_buf_ok

    mov r13d, eax                   ; max_seq
    cmp eax, 16384
    jae .is_ok
    mov eax, 16384
.is_ok:
    shl rax, 2                      ; * 4
    add rax, PF_ALIGN_256 - 1
    and rax, -PF_ALIGN_256
    mov r14, rax                    ; scores_stride

    mov eax, r13d
    add eax, 7
    shr eax, 3
    shl eax, 2
    cmp eax, 1024
    jae .ib_ok
    mov eax, 1024
.ib_ok:
    add rax, PF_ALIGN_256 - 1
    and rax, -PF_ALIGN_256
    mov r15, rax                    ; bmax_stride

    lea rdi, [r14 + r15]
    imul rdi, rdi, PF_IDX_PAR
    add rdi, PF_ALIGN_4K - 1
    and rdi, -PF_ALIGN_4K
    mov [rsp + 0], rdi              ; total idx arena bytes
    mov esi, KFD_ALLOC_VRAM
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .idx_alloc
    mov esi, KFD_ALLOC_GTT_CACHED
.idx_alloc:
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov rdx, [rsp + 0]
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], rdx

    mov [g_idx_scores_va], rax
    mov [g_idx_scores_stride], r14
    mov rcx, r14
    imul rcx, rcx, PF_IDX_PAR
    add rax, rcx
    mov [g_idx_bmax_va], rax
    mov [g_idx_bmax_stride], r15
    mov [g_idx_cap_seq], r13d

.idx_buf_ok:
    ; 3. If B <= DSV41_MAX_PF_CHUNK (64) AND B <= ctx->pf_chunk AND ctx->pf_act_arena_va != 0,
    ;    reuse ctx->pf_* directly; any wide B > 64 uses our lazy .bss wide arena!
    cmp r12d, DSV41_MAX_PF_CHUNK
    ja .need_wide
    cmp qword [rbx + Dsv41Ctx.pf_act_arena_va], 0
    je .need_wide
    cmp r12d, [rbx + Dsv41Ctx.pf_chunk]
    ja .need_wide

    %macro COPY_CTX_PF 2
        mov rax, [rbx + Dsv41Ctx.%2]
        mov [g_pf_cur + PfBufs.%1], rax
    %endmacro
    COPY_CTX_PF x_hc_va,            pf_x_hc_va
    COPY_CTX_PF cpre_a_va,          pf_cpre_a_va
    COPY_CTX_PF cpre_b_va,          pf_cpre_b_va
    COPY_CTX_PF hc_post_va,         pf_hc_post_va
    COPY_CTX_PF hc_comb_va,         pf_hc_comb_va
    COPY_CTX_PF h_norm_va,          pf_h_norm_va
    COPY_CTX_PF xh_fp16_va,         pf_xh_fp16_va
    COPY_CTX_PF qr_buf_va,          pf_qr_buf_va
    COPY_CTX_PF q_buf_va,           pf_q_buf_va
    COPY_CTX_PF kv_in_va,           pf_kv_in_va
    COPY_CTX_PF comp_kv_in_va,      pf_comp_kv_in_va
    COPY_CTX_PF comp_gate_in_va,    pf_comp_gate_in_va
    COPY_CTX_PF latent_out_va,      pf_latent_out_va
    COPY_CTX_PF idx_q_buf_va,       pf_idx_q_buf_va
    COPY_CTX_PF idx_k_in_va,        pf_idx_k_in_va
    COPY_CTX_PF idx_w_buf_va,       pf_idx_w_buf_va
    COPY_CTX_PF attn_out_va,        pf_attn_out_va
    COPY_CTX_PF wo_mid_va,          pf_wo_mid_va
    COPY_CTX_PF sublayer_out_va,    pf_sublayer_out_va
    COPY_CTX_PF router_logits_va,   pf_router_logits_va
    COPY_CTX_PF moe_mid_va,         pf_moe_mid_va
    COPY_CTX_PF dn_slot_va,         pf_dn_slot_va
    COPY_CTX_PF shexp_gate_va,      pf_shexp_gate_va
    COPY_CTX_PF shexp_up_va,        pf_shexp_up_va
    COPY_CTX_PF shexp_out_va,       pf_shexp_out_va
    COPY_CTX_PF engram_f32_va,      pf_engram_f32_va
    COPY_CTX_PF engram_kv_va,       pf_engram_kv_va
    COPY_CTX_PF split_buf_va,       pf_split_buf_va
    COPY_CTX_PF topk_idx_va,        pf_topk_idx_va
    COPY_CTX_PF cand_blocks_va,     pf_cand_blocks_va
    COPY_CTX_PF tok_ids_va,         pf_tok_ids_va
    COPY_CTX_PF topk_ids_va,        pf_topk_ids_va
    COPY_CTX_PF topk_w_va,          pf_topk_w_va
    COPY_CTX_PF engram_raw_w_va,    pf_engram_raw_w_va
    COPY_CTX_PF engram_raw_s_va,    pf_engram_raw_s_va
    COPY_CTX_PF tok_list_va,        pf_tok_list_va
    COPY_CTX_PF slot_list_va,       pf_slot_list_va
    COPY_CTX_PF engram_rows,        pf_engram_rows
    xor eax, eax
    jmp .ret

.need_wide:
    ; Lazily allocate wide scratch arena for PF_WIDE_MAX_B (384) tokens ONCE
    cmp dword [g_pf_wide_cap], r12d
    jae .use_wide

    mov r14, PF_WIDE_MAX_B          ; cap = 384 tokens
    ; Overlay disjoint Phase A (Engram), Phase B (Attn), Phase C (MoE):
    ;   Always-live (133,232 B/tok) + GEMM temps (147,456 B/tok)
    ;   + max(Phase A=126,976, Phase B=326,144, Phase C=218,624)
    ;   = 606,832 B/tok -> reserve 655,360 B/tok (640 KiB/tok = 240 MiB @ 384)
    mov r13, r14
    imul r13, r13, 655360
    add r13, PF_ALIGN_4K - 1
    and r13, -PF_ALIGN_4K
    mov esi, KFD_ALLOC_VRAM
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .wa_alloc
    mov esi, KFD_ALLOC_GTT_CACHED
.wa_alloc:
    mov rdi, r13
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [g_pf_wide_act_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    %macro SLICE_W 2
        mov [g_pf_wide + PfBufs.%1], rax
        mov rcx, r14
        imul rcx, rcx, (%2)
        add rcx, 255
        and rcx, -256
        add rax, rcx
    %endmacro

    ; Always-live across sublayers
    SLICE_W x_hc_va,            81920
    SLICE_W cpre_a_va,          16
    SLICE_W cpre_b_va,          16
    SLICE_W hc_post_va,         16
    SLICE_W hc_comb_va,         64
    SLICE_W h_norm_va,          20480
    SLICE_W sublayer_out_va,    20480
    SLICE_W topk_idx_va,        2048
    SLICE_W cand_blocks_va,     8192
    ; Shared GEMM temps
    SLICE_W xh_fp16_va,         65536
    SLICE_W split_buf_va,       81920

    ; Overlaid phase scratch base in r15
    mov r15, rax

    ; Phase A: Engram only (disjoint from Attention & MoE)
    mov rax, r15
    SLICE_W engram_f32_va,      24576
    SLICE_W engram_kv_va,       102400

    ; Phase B: Attention only (largest phase: 326,144 B/tok)
    mov rax, r15
    SLICE_W qr_buf_va,          5120
    SLICE_W q_buf_va,           131072
    SLICE_W kv_in_va,           2048
    SLICE_W comp_kv_in_va,      2048
    SLICE_W comp_gate_in_va,    2048
    SLICE_W latent_out_va,      2048
    SLICE_W idx_q_buf_va,       16384
    SLICE_W idx_k_in_va,        512
    SLICE_W idx_w_buf_va,       128
    SLICE_W attn_out_va,        131072
    SLICE_W wo_mid_va,          32768

    ; Phase C: FFN/MoE only (218,624 B/tok)
    mov rax, r15
    SLICE_W router_logits_va,   1536
    SLICE_W moe_mid_va,         55296
    SLICE_W dn_slot_va,         122880
    SLICE_W shexp_gate_va,      9216
    SLICE_W shexp_up_va,        9216
    SLICE_W shexp_out_va,       20480

    ; Wide coherent GTT handshake (per-token tables): cap * 8192 (3 MiB @ 384)
    mov r13, r14
    shl r13, 13
    add r13, PF_ALIGN_4K - 1
    and r13, -PF_ALIGN_4K
    mov rdi, r13
    mov rsi, KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [g_pf_wide_gtt_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    mov rdi, rax
    mov rdx, rax
    mov rcx, r13
    shr rcx, 3
    xor eax, eax
    rep stosq
    mov rax, rdx

    SLICE_W tok_ids_va,         4
    SLICE_W topk_ids_va,        24
    SLICE_W topk_w_va,          24
    SLICE_W engram_raw_w_va,    6144
    SLICE_W engram_raw_s_va,    192
    SLICE_W tok_list_va,        24
    SLICE_W slot_list_va,       24

    ; Host mmap for wide Engram row IDs: cap * 288
    mov rax, r14
    imul rax, rax, 288
    add rax, PF_ALIGN_4K - 1
    and rax, -PF_ALIGN_4K
    mov [g_pf_wide_eng_sz], rax
    xor edi, edi
    mov rsi, rax
    mov edx, PF_PROT_RW
    mov r10d, PF_MAP_PRIV_ANON
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err_mmap
    mov [g_pf_wide + PfBufs.engram_rows], rax
    mov dword [g_pf_wide_cap], PF_WIDE_MAX_B

.use_wide:
    lea rsi, [g_pf_wide]
    lea rdi, [g_pf_cur]
    mov ecx, PfBufs_size / 8
    rep movsq
    xor eax, eax
    jmp .ret

.err_kfd:
    mov eax, DSV41_ENG_ERR_KFD
    jmp .ret
.err_mmap:
    mov eax, DSV41_ENG_ERR_MMAP
.ret:
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: pf_read_engram_mod(ctx [rdi], B [esi], mod_idx [edx]) -> eax
; Gathers contiguous row_ids[B * 24] for Engram module 0 (L1) or 1 (L14) and
; issues one deduplicated batched SSD/RowCache read into g_pf_cur.engram_raw_*.
; ============================================================================
pf_read_engram_mod:
    push rbx
    push r12
    push r13
    mov rbx, rdi                    ; ctx
    mov r12d, esi                   ; B
    mov r13d, edx                   ; mod_idx (0 or 1)

    ; dst row_ids_m[B * 24] at engram_rows + B * 192
    mov eax, r12d
    imul rax, rax, 192
    mov rdi, [g_pf_cur + PfBufs.engram_rows]
    lea r8, [rdi + rax]
    mov rsi, rdi
    test r13d, r13d
    jz .off_ok
    add rsi, 24 * 4
.off_ok:
    xor ecx, ecx
    mov rdx, r8
.b_lp:
    cmp ecx, r12d
    jae .do_rd
    mov r9, rcx
    imul r9, r9, 192
    lea r10, [rsi + r9]
    xor r11d, r11d
.c_lp:
    cmp r11d, DSV41_ENGRAM_COLS
    jae .b_nx
    mov eax, [r10 + r11*4]
    mov [rdx + r11*4], eax
    inc r11d
    jmp .c_lp
.b_nx:
    add rdx, DSV41_ENGRAM_COLS * 4
    inc ecx
    jmp .b_lp

.do_rd:
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab0]
    test r13d, r13d
    jz .tab_ok
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab1]
.tab_ok:
    mov rsi, r8
    mov edx, r12d
    imul edx, edx, DSV41_ENGRAM_COLS
    mov rcx, [g_pf_cur + PfBufs.engram_raw_w_va]
    mov r8,  [g_pf_cur + PfBufs.engram_raw_s_va]
    call engram_table_read_rows
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: pf_spec1_wmma(ctx [rdi], Dsv41StqLin *lin [rsi], x_va [rdx],
;                         y_va [rcx], B [r8d], flags [r9d])
;   flags[15:0]  = max_split_k (0->1; dynamically trimmed when B saturates CUs)
;   flags[23:16] = G (0->1; 8 for grouped wo_a)
;   flags[27:24] = xh_slot (0..3; disjoint slice of xh_fp16 when G==1)
;   flags[28]    = had_nobar (1 = enqueue had128 with barrier=0)
; Runs k_dsv41_had128_suh_batch -> k_stq_spec1_n{64,96}_wmma_pf -> optional
; k_dsv41_pf_glue (mode=5, sub=3 split_k_reduce).
; ============================================================================
pf_spec1_wmma:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 56
    ; [rsp+0x00]=B, [rsp+0x04]=G, [rsp+0x08]=sk, [rsp+0x0C]=K, [rsp+0x10]=N
    ; [rsp+0x14]=had_bar, [rsp+0x18]=y_va, [rsp+0x20]=x_va, [rsp+0x28]=xh_va
    mov rbx, rdi
    mov r12, rsi                    ; Dsv41StqLin*
    mov [rsp + 0x20], rdx           ; x_va
    mov [rsp + 0x18], rcx           ; y_va
    mov [rsp + 0x00], r8d           ; B

    ; Decode flags
    mov eax, r9d
    shr eax, 16
    and eax, 0xFF
    test eax, eax
    jnz .g_ok
    mov eax, 1
.g_ok:
    mov [rsp + 0x04], eax           ; G

    mov ecx, r9d
    and ecx, 0xFFFF
    test ecx, ecx
    jnz .sk_init
    mov ecx, 1
.sk_init:
    mov r14d, r9d
    shr r14d, 24
    and r14d, 0x0F                  ; xh_slot (0..3)

    mov r15d, 1
    bt r9d, 28
    jnc .hb_ok
    xor r15d, r15d                  ; had_nobar=1 -> barrier=0
.hb_ok:
    mov [rsp + 0x14], r15d

    ; Resolve per-group (K, N)
    cmp eax, 1
    ja .grp_dims
    mov edx, [r12 + Dsv41StqLin.in_dim]
    mov ebp, [r12 + Dsv41StqLin.out_dim]
    jmp .dims_ok
.grp_dims:
    mov edx, 4096                   ; wo_a: K = 4096 per group
    mov ebp, DSV41_O_LORA           ; wo_a: N = 1024 per group
    xor r14d, r14d                  ; G=8 uses full xh_fp16_va
.dims_ok:
    mov [rsp + 0x0C], edx           ; K
    mov [rsp + 0x10], ebp           ; N

    ; Dynamic split_k reduction: if halving sk still gives >= PF_TARGET_WGS WGs, halve it
    ; base_wgs = G * ceil(B/64) * (N/128)
    mov r10d, [rsp + 0x00]          ; B
    lea r11d, [r10d + 63]
    shr r11d, 6                     ; n_btiles
    mov r8d, ebp
    shr r8d, 7                      ; N / 128
    imul r11d, r8d
    imul r11d, eax                  ; base_wgs
.sk_trim:
    cmp ecx, 1
    jbe .sk_done
    mov r8d, ecx
    shr r8d, 1                      ; sk / 2
    mov r9d, r11d
    imul r9d, r8d                   ; base_wgs * (sk/2)
    cmp r9d, PF_TARGET_WGS
    jb .sk_done
    mov ecx, r8d
    jmp .sk_trim
.sk_done:
    mov [rsp + 0x08], ecx           ; effective sk

    ; Compute xh_va = g_pf_cur.xh_fp16_va + xh_slot * align256(B * K * 2)
    mov rax, [g_pf_cur + PfBufs.xh_fp16_va]
    test r14d, r14d
    jz .xh_ok
    mov ecx, [rsp + 0x00]           ; B
    imul rcx, rdx                   ; B * K
    shl rcx, 1                      ; B * K * 2
    add rcx, 255
    and rcx, -256
    imul rcx, r14                   ; * xh_slot
    add rax, rcx
.xh_ok:
    mov [rsp + 0x28], rax           ; xh_va

    ; 1. k_dsv41_had128_suh_batch -> xh_va
    mov rdi, rbx
    call eng_alloc_karg             ; rax = karg*
    mov rdx, [rsp + 0x28]
    mov [rax + 0x00], rdx
    mov rdx, [rsp + 0x20]
    mov [rax + 0x08], rdx
    mov rdx, [r12 + Dsv41StqLin.suh_va]
    mov [rax + 0x10], rdx
    mov r8d, [rsp + 0x00]           ; B
    mov r9d, [rsp + 0x0C]           ; K
    mov r10d, [rsp + 0x04]          ; G
    mov [rax + 0x18], r8d
    mov [rax + 0x1C], r9d
    mov [rax + 0x20], r10d

    ; grid_x = ((G * B * (K / 128) + 3) / 4) * 128
    mov edx, r9d
    shr edx, 7
    imul edx, r8d
    imul edx, r10d
    add edx, 3
    shr edx, 2
    shl edx, 7
    mov rdi, [rbx + Dsv41Ctx.k_pf_had128]
    mov rsi, rax
    mov ecx, 128
    xor r8d, r8d
    mov r9d, [rsp + 0x14]           ; barrier (1 or 0)
    call kfd_enqueue

    ; 2. k_stq_spec1_n{64,96}_wmma_pf
    mov rdi, rbx
    call eng_alloc_karg             ; rax = karg*
    mov r13d, [rsp + 0x08]          ; sk
    mov rdx, [rsp + 0x18]           ; y_va
    cmp r13d, 1
    jbe .w_dst_ok
    mov rdx, [g_pf_cur + PfBufs.split_buf_va]
.w_dst_ok:
    mov [rax + 0x00], rdx
    mov rdx, [r12 + Dsv41StqLin.trellis_va]
    mov [rax + 0x08], rdx
    mov rdx, [rsp + 0x28]
    mov [rax + 0x10], rdx
    mov rdx, [r12 + Dsv41StqLin.svh_va]
    mov [rax + 0x18], rdx

    mov r8d, [rsp + 0x10]           ; N
    mov r9d, [rsp + 0x0C]           ; K
    mov r10d, [rsp + 0x00]          ; B
    mov r11d, [rsp + 0x04]          ; G
    mov [rax + 0x20], r8d
    mov [rax + 0x24], r9d
    mov [rax + 0x28], r10d
    cmp r11d, 1
    jbe .w_str_ok
    mov dword [rax + 0x2C], 32768   ; y_row_stride = 8 * 1024 * 4
    mov dword [rax + 0x30], 4096    ; y_group_stride = 1024 * 4
.w_str_ok:
    mov [rax + 0x34], r11d          ; G
    mov [rax + 0x38], r13d          ; split_k
    cmp r13d, 1
    jbe .w_sos_ok
    mov edx, r10d
    imul edx, r8d
    shl edx, 2                      ; B * N * 4
    mov [rax + 0x3C], edx
.w_sos_ok:

    ; grid_x = G * split_k * ceil(B/64) * (N/128) * 256
    lea edx, [r10d + 63]
    shr edx, 6                      ; n_btiles
    mov ecx, r8d
    shr ecx, 7                      ; N / 128
    imul edx, ecx
    imul edx, r13d                  ; * split_k
    imul edx, r11d                  ; * G
    shl edx, 8                      ; * 256

    mov rdi, [rbx + Dsv41Ctx.k_pf_spec1_n64_wmma]
    cmp word [r12 + Dsv41StqLin.rate_n], 64
    je .pf_kern_ok
    mov rdi, [rbx + Dsv41Ctx.k_pf_spec1_wmma]
.pf_kern_ok:
    mov rsi, rax
    mov ecx, 256
    mov r8d, 8192
    mov r9d, 1
    call kfd_enqueue

    ; 3. Optional split_k_reduce via k_dsv41_pf_glue (mode=5, sub=3)
    mov r13d, [rsp + 0x08]
    cmp r13d, 1
    jbe .done
    mov rdi, rbx
    call eng_alloc_karg             ; rax = karg*
    mov rdx, [rsp + 0x18]           ; y_va
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.split_buf_va]
    mov [rax + 0x08], rdx
    mov r10d, [rsp + 0x00]          ; B
    mov r8d, [rsp + 0x10]           ; N
    mov [rax + 0x50], r10d          ; B
    mov [rax + 0x54], r8d           ; D = N
    mov [rax + 0x58], r13d          ; param0 = split_k
    mov dword [rax + 0x5C], 5       ; mode = 5
    mov dword [rax + 0x60], 3       ; submode = 3

    ; grid_x = (((B * N / 4) + 255) / 256) * 256
    mov edx, r10d
    imul edx, r8d
    shr edx, 2
    add edx, 255
    and edx, ~255
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

.done:
    add rsp, 56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: pf_fill_work_subwave(ctx [rdi], Dsv41Layer *layer [rsi],
;                                const u32 *u_arr [rdx], const u64 *vas [rcx],
;                                u32 n_exp [r8d], u32 w_start_L [r9d]) -> eax (w_end)
;   w_start_L: low 16b = w_start, high 16b = layer_idx L.
; Populates g_work_gtt entries [w_start .. w_end-1], splitting cnt > 64 safely.
; ============================================================================
pf_fill_work_subwave:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24
    ; [rsp+0]=u_arr, [rsp+8]=vas_arr, [rsp+16]=n_exp
    mov rbx, rdi                    ; ctx
    mov r15, rsi                    ; Dsv41Layer*
    mov [rsp + 0], rdx              ; u_arr
    mov [rsp + 8], rcx              ; vas_arr
    mov [rsp + 16], r8d             ; n_exp

    mov ebp, r9d
    and ebp, 0xFFFF                 ; w_idx = w_start
    mov eax, r9d
    shr eax, 16                     ; L
    imul eax, eax, DSV41_N_EXPERTS
    mov r13, [rbx + Dsv41Ctx.expert_grp_tbl]
    add r13, rax                    ; &expert_grp_tbl[L * 384]

    xor ecx, ecx                    ; i = 0 .. n_exp - 1
.lp:
    cmp ecx, [rsp + 16]
    jae .done
    mov rax, [rsp + 0]
    mov edx, [rax + rcx*4]          ; global unique idx u
    lea r14, [g_dedup_e]
    mov r8d, [r14 + rdx*4]          ; expert e (0..383)
    lea r14, [g_dedup_cnt]
    mov eax, [r14 + rdx*4]          ; rem_cnt
    lea r14, [g_dedup_off]
    mov edi, [r14 + rdx*4]          ; cur_off

    movzx r9d, byte [r13 + r8]      ; rate group idx
    shl r9, 8                       ; * 256
    lea r10, [r15 + Dsv41Layer.rate_groups + r9]
    movzx esi, word [r10 + Dsv41RateGroup.expert_start]
    sub r8d, esi                    ; e_loc

    mov r14, [rsp + 8]
    mov r12, [r14 + rcx*8]          ; live_va for this expert

.split:
    test eax, eax
    jz .nx
    mov esi, eax
    cmp esi, 64
    jbe .ch_ok
    mov esi, 64
.ch_ok:
    sub eax, esi                    ; rem_cnt -= chunk
    push rax
    push rdi

    mov r9, [g_work_gtt + PfWorkGtt.uniq_cnt_va]
    mov [r9 + rbp*4], esi
    mov r9, [g_work_gtt + PfWorkGtt.uniq_off_va]
    mov [r9 + rbp*4], edi

    mov r11, r12                    ; live_va
    mov rdx, [g_work_gtt + PfWorkGtt.gate_ptrs_va]
    mov [rdx + rbp*8], r11
    movzx eax, word [r10 + Dsv41RateGroup.n_gate]
    mov rdx, [g_work_gtt + PfWorkGtt.gate_n_va]
    mov [rdx + rbp*4], eax
    imul rax, rax, DSV41_TRELLIS_BYTES_PER_N
    add r11, rax

    mov rdx, [g_work_gtt + PfWorkGtt.up_ptrs_va]
    mov [rdx + rbp*8], r11
    movzx eax, word [r10 + Dsv41RateGroup.n_up]
    mov rdx, [g_work_gtt + PfWorkGtt.up_n_va]
    mov [rdx + rbp*4], eax
    imul rax, rax, DSV41_TRELLIS_BYTES_PER_N
    add r11, rax

    mov rdx, [g_work_gtt + PfWorkGtt.dn_ptrs_va]
    mov [rdx + rbp*8], r11
    movzx eax, word [r10 + Dsv41RateGroup.n_dn]
    mov rdx, [g_work_gtt + PfWorkGtt.dn_n_va]
    mov [rdx + rbp*4], eax

    imul rax, r8, DSV41_SUH_GATE_BYTES
    imul r9,  r8, DSV41_SVH_GATE_BYTES

    mov r11, [r10 + Dsv41RateGroup.gate_suh_va]
    add r11, rax
    mov rdx, [g_work_gtt + PfWorkGtt.gate_suh_ptrs_va]
    mov [rdx + rbp*8], r11
    mov r11, [r10 + Dsv41RateGroup.gate_svh_va]
    add r11, r9
    mov rdx, [g_work_gtt + PfWorkGtt.gate_svh_ptrs_va]
    mov [rdx + rbp*8], r11

    mov r11, [r10 + Dsv41RateGroup.up_suh_va]
    add r11, rax
    mov rdx, [g_work_gtt + PfWorkGtt.up_suh_ptrs_va]
    mov [rdx + rbp*8], r11
    mov r11, [r10 + Dsv41RateGroup.up_svh_va]
    add r11, r9
    mov rdx, [g_work_gtt + PfWorkGtt.up_svh_ptrs_va]
    mov [rdx + rbp*8], r11

    mov r11, [r10 + Dsv41RateGroup.dn_suh_va]
    add r11, r9
    mov rdx, [g_work_gtt + PfWorkGtt.dn_suh_ptrs_va]
    mov [rdx + rbp*8], r11
    mov r11, [r10 + Dsv41RateGroup.dn_svh_va]
    add r11, rax
    mov rdx, [g_work_gtt + PfWorkGtt.dn_svh_ptrs_va]
    mov [rdx + rbp*8], r11

    pop rdi
    pop rax
    add edi, esi
    inc ebp
    jmp .split

.nx:
    inc ecx
    jmp .lp

.done:
    mov eax, ebp
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: pf_agg_ssd_reads(ctx [rdi]) -> rax
; ============================================================================
pf_agg_ssd_reads:
    mov rax, [rdi + Dsv41Ctx.weights + Dsv41Weights.ws_buckets + 0*WsEngine_size + WsEngine.stats + WsStats.ssd_reads]
    add rax, [rdi + Dsv41Ctx.weights + Dsv41Weights.ws_buckets + 1*WsEngine_size + WsEngine.stats + WsStats.ssd_reads]
    add rax, [rdi + Dsv41Ctx.weights + Dsv41Weights.ws_buckets + 2*WsEngine_size + WsEngine.stats + WsStats.ssd_reads]
    ret

; ============================================================================
; Internal: pf_dispatch_moe_subwave(ctx [rdi], u32 w_start [esi], u32 w_cnt [edx],
;                                   u32 gu_barrier [ecx])
; Dispatches k_stq_pair1_wmma_moe_gu + k_stq_pair1_wmma_moe_dn for work items
; [w_start .. w_start + w_cnt - 1] in g_work_gtt.
; ============================================================================
pf_dispatch_moe_subwave:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    mov rbx, rdi
    mov r12d, esi                   ; w_start
    mov r13d, edx                   ; w_cnt
    mov ebp, ecx                    ; gu_barrier (1=BAR, 3=GL2_ONLY)
    test r13d, r13d
    jz .done

    sfence

    mov r14, r12
    shl r14, 3                      ; w_start * 8
    mov r15, r12
    shl r15, 2                      ; w_start * 4

    ; 1. k_stq_pair1_wmma_moe_gu
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.moe_mid_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.gate_ptrs_va]
    add rdx, r14
    mov [rax + 0x10], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.up_ptrs_va]
    add rdx, r14
    mov [rax + 0x18], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.gate_suh_ptrs_va]
    add rdx, r14
    mov [rax + 0x20], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.gate_svh_ptrs_va]
    add rdx, r14
    mov [rax + 0x28], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.up_suh_ptrs_va]
    add rdx, r14
    mov [rax + 0x30], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.up_svh_ptrs_va]
    add rdx, r14
    mov [rax + 0x38], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.gate_n_va]
    add rdx, r15
    mov [rax + 0x40], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.up_n_va]
    add rdx, r15
    mov [rax + 0x48], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.uniq_cnt_va]
    add rdx, r15
    mov [rax + 0x50], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.uniq_off_va]
    add rdx, r15
    mov [rax + 0x58], rdx
    mov rdx, [g_pf_cur + PfBufs.tok_list_va]
    mov [rax + 0x60], rdx
    mov rdx, [g_pf_cur + PfBufs.slot_list_va]
    mov [rax + 0x68], rdx
    mov rdx, [rbx + Dsv41Ctx.pair1_table_va]
    mov [rax + 0x70], rdx
    mov dword [rax + 0x78], DSV41_HIDDEN
    mov dword [rax + 0x7C], DSV41_MOE_INTER
    mov dword [rax + 0x80], DSV41_TOP_K
    mov dword [rax + 0x84], STQ_TILE_ORDER_PM
    mov dword [rax + 0x88], DSV41_SWIGLU_LIMIT_F32

    mov edx, r13d
    imul edx, edx, (DSV41_MOE_INTER / 128) * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_moe_gu]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 16384
    mov r9d, ebp                    ; 3 (GL2_ONLY) if SSD miss, else 1 (BAR)
    call kfd_enqueue

    ; 2. k_stq_pair1_wmma_moe_dn
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.dn_slot_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.moe_mid_va]
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.topk_w_va]
    mov [rax + 0x10], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.dn_ptrs_va]
    add rdx, r14
    mov [rax + 0x18], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.dn_suh_ptrs_va]
    add rdx, r14
    mov [rax + 0x20], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.dn_svh_ptrs_va]
    add rdx, r14
    mov [rax + 0x28], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.dn_n_va]
    add rdx, r15
    mov [rax + 0x30], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.uniq_cnt_va]
    add rdx, r15
    mov [rax + 0x38], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.uniq_off_va]
    add rdx, r15
    mov [rax + 0x40], rdx
    mov rdx, [g_pf_cur + PfBufs.tok_list_va]
    mov [rax + 0x48], rdx
    mov rdx, [g_pf_cur + PfBufs.slot_list_va]
    mov [rax + 0x50], rdx
    mov rdx, [rbx + Dsv41Ctx.pair1_table_va]
    mov [rax + 0x58], rdx
    mov dword [rax + 0x60], DSV41_MOE_INTER
    mov dword [rax + 0x64], DSV41_HIDDEN
    mov dword [rax + 0x68], DSV41_TOP_K
    mov dword [rax + 0x6C], STQ_TILE_ORDER_PM

    mov edx, r13d
    imul edx, edx, (DSV41_HIDDEN / 128) * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_moe_dn]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 16384
    mov r9d, 1
    call kfd_enqueue

.done:
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; i32 dsv41_prefill_chunk(Dsv41Ctx *ctx [rdi], const u32 *tok_ids [rsi],
;                         u32 n_tok [edx], u32 pos0 [ecx], u32 want_logits [r8d])
; Processes B = n_tok tokens (1 <= B <= 384) using wide-chunk batched FP16
; WMMA STQ GEMMs, overlapped Engram I/O, 16-way parallel Sparse Indexer,
; batched CSA/MLA attention, and single-wave per-bucket MoE streaming.
; ============================================================================
dsv41_prefill_chunk:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    ; Stack frame: 0x3268 B (aligned: 6 pushes = 48B + 8B ret + 0x3268 = 0x32A0 = 810*16B)
    ;   [rsp + 0x0000]: u32 B
    ;   [rsp + 0x0004]: u32 pos0
    ;   [rsp + 0x0008]: u32 want_logits
    ;   [rsp + 0x000C]: u32 cur_si (-1 or 0..3)
    ;   [rsp + 0x0010]: u32 cur_ratio (0, 1, 2)
    ;   [rsp + 0x0014]: u32 max_seen
    ;   [rsp + 0x0018]: u32 n_emit
    ;   [rsp + 0x001C]: u32 n_uniq
    ;   [rsp + 0x0020]: u32 wave_work_cnt
    ;   [rsp + 0x0024]: u32 wave_start
    ;   [rsp + 0x0028]: u32 wave_cnt
    ;   [rsp + 0x002C]: u32 idx_t_base
    ;   [rsp + 0x0030]: u64 pack_idx_ptr
    ;   [rsp + 0x0038]: u64 freqs_va
    ;   [rsp + 0x0040]: u64 tok_ids_host
    ;   [rsp + 0x0048]: u32 idx_batch_n
    ;   [rsp + 0x004C]: u32 idx_first_bar
    ;   [rsp + 0x0050]: u32 idx_j
    ;   [rsp + 0x0054]: i32 eng_pf_mod (-1 none, 0=L1, 1=L14)
    ;   [rsp + 0x0058]: i32 eng_pf_rc
    ;   [rsp + 0x005C]: u32 pad
    ;   [rsp + 0x0060..+0x065F]: u32 exp_cnt[384]   (1536 B)
    ;   [rsp + 0x0660..+0x0C5F]: u32 exp_pos[384]   (1536 B)
    ;   [rsp + 0x0C60..+0x125F]: u32 uniq_e[384]    (1536 B)
    ;   [rsp + 0x1260..+0x185F]: u32 uniq_rec[384]  (1536 B)
    ;   [rsp + 0x1860..+0x1E5F]: u32 uniq_cnt[384]  (1536 B)
    ;   [rsp + 0x1E60..+0x245F]: u32 uniq_off[384]  (1536 B)
    ;   [rsp + 0x2460..+0x305F]: u64 wave_vas[384]  (3072 B)
    ;   [rsp + 0x3060..+0x307F]: u32 b_cap[4], b_cnt[4] (32 B)
    ;   [rsp + 0x3080..+0x30BF]: u32 idx_seen[16]   (64 B)
    ;   [rsp + 0x30C0..+0x30FF]: u32 idx_nblk[16]   (64 B)
    ;   [rsp + 0x3100..+0x313F]: u32 idx_ucnd[16]   (64 B)
    ;   [rsp + 0x3140..+0x317F]: u32 idx_mode[16]   (64 B: 0=skip,1=direct,2=gather)
    sub rsp, 0x3268
    mov rbx, rdi                    ; ctx
    mov [rsp + 0x0040], rsi         ; tok_ids_host
    mov [rsp + 0x0000], edx         ; B
    mov [rsp + 0x0004], ecx         ; pos0
    mov [rsp + 0x0008], r8d         ; want_logits
    mov dword [rsp + 0x0054], -1    ; eng_pf_mod = none
    mov dword [rsp + 0x0058], 0

    test edx, edx
    jz .err_param
    cmp edx, PF_WIDE_MAX_B
    ja .err_param
    lea eax, [ecx + edx]
    cmp eax, [rbx + Dsv41Ctx.max_seq]
    ja .err_seq

    ; Setup active buffers (ctx->pf_* or lazy .bss wide arena) + 16-slot indexer + 512-entry work GTT
    mov rdi, rbx
    mov esi, edx
    call pf_setup_buffers
    test eax, eax
    js .ret

    mov rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.idx]
    mov [rsp + 0x0030], rax

    ; Clear per-token L20 cand flags (in .bss g_pf_cand_active[512])
    lea rdi, [g_pf_cand_active]
    xor eax, eax
    mov ecx, 512 / 8
    rep stosq

    ; Precompute per-bucket wave caps = max(4, bucket_pool_b_slots[b] / 2)
    xor ecx, ecx
.bc_lp:
    cmp ecx, DSV41_N_BUCKETS
    jae .bc_done
    mov eax, DSV41_N_EXPERTS
    mov edx, [rbx + Dsv41Ctx.weights + Dsv41Weights.bucket_active_mask]
    bt edx, ecx
    jnc .bc_st
    mov eax, [rbx + Dsv41Ctx.weights + Dsv41Weights.bucket_pool_b_slots + rcx*4]
    shr eax, 1
    cmp eax, 4
    jae .bc_cl
    mov eax, 4
.bc_cl:
    cmp eax, DSV41_N_EXPERTS
    jbe .bc_st
    mov eax, DSV41_N_EXPERTS
.bc_st:
    mov [rsp + 0x3060 + rcx*4], eax
    inc ecx
    jmp .bc_lp
.bc_done:
    mov dword [rsp + 0x3060 + 12], DSV41_N_EXPERTS

    ; Copy tok_ids[0..B-1] into coherent GTT tok_ids_va
    mov rdi, [g_pf_cur + PfBufs.tok_ids_va]
    mov rsi, [rsp + 0x0040]
    mov ecx, [rsp + 0x0000]
    rep movsd
    sfence

    ; 1. Compute Engram 4-gram row hashes for all B tokens (if Engram active)
    cmp dword [rbx + Dsv41Ctx.engram_active_mask], 0
    je .embed_stage

    mov r8, [rsp + 0x0040]          ; tok_ids_host
    mov r9, [rbx + Dsv41Ctx.token_map]
    mov eax, [rsp + 0x0000]         ; B
    imul rax, rax, 192              ; B * 48 * 4
    mov r10, [g_pf_cur + PfBufs.engram_rows]
    add r10, rax                    ; temp comp_ids[B]
    xor ecx, ecx
.map_comp:
    cmp ecx, [rsp + 0x0000]
    jae .do_ehash
    mov eax, [r8 + rcx*4]
    cmp eax, DSV41_VOCAB
    jb .mc_ok
    mov eax, DSV41_ENGRAM_PAD_ID
.mc_ok:
    mov eax, [r9 + rax*4]
    mov [r10 + rcx*4], eax
    inc ecx
    jmp .map_comp

.do_ehash:
    lea rdi, [rbx + Dsv41Ctx.engram_hash]
    mov rsi, [rbx + Dsv41Ctx.hist_buf]
    mov edx, [rsp + 0x0004]         ; hist_len = pos0
    mov rcx, r10                    ; comp_ids[B]
    mov r8d, [rsp + 0x0000]         ; ids_len = B
    mov r9, [g_pf_cur + PfBufs.engram_rows]
    call engram_hash_rows

    ; Append comp_ids[0..B-1] into hist_buf[pos0 .. pos0+B-1]
    mov eax, [rsp + 0x0000]
    imul rax, rax, 192
    mov rsi, [g_pf_cur + PfBufs.engram_rows]
    add rsi, rax
    mov rdi, [rbx + Dsv41Ctx.hist_buf]
    mov eax, [rsp + 0x0004]
    lea rdi, [rdi + rax*4]
    mov ecx, [rsp + 0x0000]
    rep movsd

    ; 2. Batched Embed (pf_glue mode=0) -> x_hc[B,4,5120] + cpre_a[B,4]
.embed_stage:
    mov rdi, rbx
    call eng_alloc_karg
    mov r12, [rsp + 0x0030]
    mov rdx, [g_pf_cur + PfBufs.x_hc_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.cpre_a_va]
    mov [rax + 0x08], rdx
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.embed_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.embed_scales + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.embed_biases + Dsv41DenseRef.gpu_va]
    mov [rax + 0x20], rdx
    mov rdx, [g_pf_cur + PfBufs.tok_ids_va]
    mov [rax + 0x28], rdx
    mov edx, [rsp + 0x0000]
    mov [rax + 0x50], edx           ; B
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 0       ; mode = 0

    shl edx, 8                      ; B * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1                      ; agent BAR (uncached GTT tok_ids)
    call kfd_enqueue

    ; ========================================================================
    ; 3. Main layer loop: r14d = L (0..n_layers-1), r15 = &idx->layers[L]
    ; ========================================================================
    xor r14d, r14d
.layer_lp:
    cmp r14d, [rbx + Dsv41Ctx.n_layers]
    jae .final_head

    mov rax, r14
    imul rax, rax, Dsv41Layer_size
    mov r12, [rsp + 0x0030]
    lea r15, [r12 + Dsv41PackIndex.layers + rax]

    ; Determine KV source index si (-1, 0..3), ratio, and RoPE freq table
    mov dword [rsp + 0x000C], -1
    mov dword [rsp + 0x0010], 0
    mov rax, [rbx + Dsv41Ctx.freqs_plain_va]
    mov [rsp + 0x0038], rax
    cmp r14d, 2
    jb .si_done
    mov rax, [rbx + Dsv41Ctx.freqs_yarn_va]
    mov [rsp + 0x0038], rax
    mov eax, [r15 + Dsv41Layer.compress_ratio]
    mov [rsp + 0x0010], eax
    cmp r14d, 8
    jb .si0
    cmp r14d, 14
    jb .si1
    cmp r14d, 20
    jb .si2
    mov dword [rsp + 0x000C], 3
    jmp .si_done
.si0:
    mov dword [rsp + 0x000C], 0
    jmp .si_done
.si1:
    mov dword [rsp + 0x000C], 1
    jmp .si_done
.si2:
    mov dword [rsp + 0x000C], 2
.si_done:

    ; Compute max_seen = (pos0 + B) / ratio and n_emit (for KV sources)
    mov dword [rsp + 0x0014], 0     ; max_seen
    mov dword [rsp + 0x0018], 0     ; n_emit
    mov ecx, [rsp + 0x0010]         ; ratio
    test ecx, ecx
    jz .engram_check
    mov eax, [rsp + 0x0004]         ; pos0
    add eax, [rsp + 0x0000]         ; pos0 + B
    cmp ecx, 2
    jne .ms_r1
    shr eax, 1                      ; (pos0 + B) / 2
.ms_r1:
    mov [rsp + 0x0014], eax         ; max_seen
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .engram_check
    mov edx, [rsp + 0x0004]         ; pos0
    cmp ecx, 2
    jne .ne_r1
    shr edx, 1                      ; pos0 / 2
.ne_r1:
    sub eax, edx                    ; n_emit = (pos0+B)/r - pos0/r
    mov [rsp + 0x0018], eax

    ; ------------------------------------------------------------------------
    ; 3a. Batched Engram Injection (L == 1 and L == 14)
    ;     SSD read is normally already prefetched during L0/L13 MoE execution!
    ; ------------------------------------------------------------------------
.engram_check:
    cmp r14d, DSV41_ENGRAM_LAYER_0
    je .eng_m0
    cmp r14d, DSV41_ENGRAM_LAYER_1
    je .eng_m1
    jmp .attn_hc_pre

.eng_m0:
    test dword [rbx + Dsv41Ctx.engram_active_mask], 1
    jz .attn_hc_pre
    xor r13d, r13d                  ; module 0
    jmp .eng_run
.eng_m1:
    test dword [rbx + Dsv41Ctx.engram_active_mask], 2
    jz .attn_hc_pre
    mov r13d, 1                     ; module 1

.eng_run:
    cmp [rsp + 0x0054], r13d
    jne .eng_read_now
    mov dword [rsp + 0x0054], -1
    mov eax, [rsp + 0x0058]
    test eax, eax
    js .attn_hc_pre
    jmp .eng_gpu_stage

.eng_read_now:
    call kfd_kick
    mov rdi, rbx
    mov esi, [rsp + 0x0000]
    mov edx, r13d
    call pf_read_engram_mod
    test eax, eax
    js .attn_hc_pre

.eng_gpu_stage:
    sfence

    ; Batched MXFP8 dequant (pf_glue mode=4, sub=0) -> engram_f32[B, 6144]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.engram_f32_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.engram_raw_w_va]
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.engram_raw_s_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x0000]         ; B
    mov [rax + 0x50], ecx
    mov dword [rax + 0x58], 6144    ; param0 = n_elems
    mov dword [rax + 0x5C], 4       ; mode = 4
    mov dword [rax + 0x60], 0       ; submode = 0
    mov edx, ecx
    imul edx, edx, 1536             ; 6144 / 4
    add edx, 255
    and edx, ~255
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1                      ; agent BAR (uncached GTT raw_w/s)
    call kfd_enqueue

    ; Batched WMMA engram_wkv (6144 -> 25600, sk=1) -> engram_kv[B, 25600]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.engram_wkv]
    mov rdx, [g_pf_cur + PfBufs.engram_f32_va]
    mov rcx, [g_pf_cur + PfBufs.engram_kv_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 1
    call pf_spec1_wmma

    ; Batched engram_apply (pf_glue mode=4, sub=1) in-place on x_hc[B, 4, 5120]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.engram_kv_va]
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41Layer.engram_q_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [r15 + Dsv41Layer.engram_k_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x20], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx           ; B
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 4       ; mode = 4
    mov dword [rax + 0x60], 1       ; submode = 1
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.engram_q_weight + Dsv41DenseRef.dtype], DSV41_DT_BF16
    jne .eng_fl_ok
    mov edx, 1
.eng_fl_ok:
    mov [rax + 0x64], edx           ; flags (bit0=1 -> BF16)
    mov dword [rax + 0x68], DSV41_RMS_EPS_F32
    mov edx, ecx
    shl edx, 10                     ; B * 4 * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; ------------------------------------------------------------------------
    ; 3b. DSpark Prompt-Tail Target Capture (L in {37, 38, 39}, final chunk)
    ;     + Batched mHC Pre-Attn (pf_glue mode=1: cpre_a -> cpre_b, h_norm)
    ; ------------------------------------------------------------------------
.attn_hc_pre:
    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .attn_hc_pre_go
    cmp dword [rsp + 0x0008], 0     ; want_logits == 0 -> not final chunk
    je .attn_hc_pre_go
    cmp r14d, 37
    jb .attn_hc_pre_go
    cmp r14d, 39
    ja .attn_hc_pre_go

    ; Lazily allocate 7.5 MiB g_pf_ds_targets_va once (128 * 15360 * 4)
    cmp qword [g_pf_ds_targets_va], 0
    jne .pf_ds_cap_go
    mov rdi, 128 * 15360 * 4
    mov esi, KFD_ALLOC_VRAM
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .pf_ds_alloc
    mov esi, KFD_ALLOC_GTT_CACHED
.pf_ds_alloc:
    call kfd_alloc
    test rax, rax
    jz .attn_hc_pre_go
    mov [g_pf_ds_targets_va], rax
    add qword [rbx + Dsv41Ctx.ctx_gpu_bytes], 128 * 15360 * 4

.pf_ds_cap_go:
    ; n_tail = min(B, 128), t0 = B - n_tail
    mov r12d, [rsp + 0x0000]        ; B
    mov r13d, r12d
    cmp r13d, DSV41_SLIDING_WIN     ; 128
    jbe .pf_ds_nt_ok
    mov r13d, DSV41_SLIDING_WIN
.pf_ds_nt_ok:
    sub r12d, r13d                  ; t0 = B - n_tail

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_ds_targets_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    imul rdx, rdx, 81920            ; t0 * 4 * 5120 * 4
    add rdx, [g_pf_cur + PfBufs.x_hc_va]
    mov [rax + 0x08], rdx
    mov [rax + 0x40], r13d          ; B = n_tail
    mov dword [rax + 0x44], DSV41_HIDDEN
    lea edx, [r14d - 37]
    mov [rax + 0x48], edx           ; slot = 0, 1, or 2
    mov dword [rax + 0x50], 0       ; mode = 0 (target mean)
    mov edx, r13d
    imul edx, edx, 5 * 256
    mov rdi, [rbx + Dsv41Ctx.k_dspark_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

.attn_hc_pre_go:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.cpre_b_va]
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.hc_post_va]
    mov [rax + 0x10], rdx
    mov rdx, [g_pf_cur + PfBufs.hc_comb_va]
    mov [rax + 0x18], rdx
    mov rdx, [g_pf_cur + PfBufs.x_hc_va]
    mov [rax + 0x20], rdx
    mov rdx, [g_pf_cur + PfBufs.cpre_a_va]
    mov [rax + 0x28], rdx
    mov rdx, [r15 + Dsv41Layer.hc_attn_fn + Dsv41DenseRef.gpu_va]
    mov [rax + 0x30], rdx
    mov rdx, [r15 + Dsv41Layer.hc_attn_scale + Dsv41DenseRef.gpu_va]
    mov [rax + 0x38], rdx
    mov rdx, [r15 + Dsv41Layer.hc_attn_base + Dsv41DenseRef.gpu_va]
    mov [rax + 0x40], rdx
    mov rdx, [r15 + Dsv41Layer.attn_norm + Dsv41DenseRef.gpu_va]
    mov [rax + 0x48], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx           ; B
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 1       ; mode = 1
    mov dword [rax + 0x60], 1       ; submode = 1 (4-token batched fn_w reuse!)
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.attn_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .ahc_fl
    mov edx, 1
.ahc_fl:
    mov [rax + 0x64], edx
    mov dword [rax + 0x68], DSV41_RMS_EPS_F32
    mov dword [rax + 0x6C], DSV41_HC_EPS_F32
    lea edx, [ecx + 3]
    shr edx, 2
    shl edx, 8                      ; ((B+3)/4) * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 512
    mov r9d, 1
    call kfd_enqueue

    ; ------------------------------------------------------------------------
    ; 3c. Batched WMMA Attention Projections: wq_a, wkv, [comp_wkv], [comp_wgate]
    ;     Use disjoint xh_fp16 slots (0..3) so had128 overlaps previous GEMM.
    ; ------------------------------------------------------------------------
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_a]
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov rcx, [g_pf_cur + PfBufs.qr_buf_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 4                      ; max_sk=4, G=1, slot=0, had_bar=1
    call pf_spec1_wmma

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wkv]
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov rcx, [g_pf_cur + PfBufs.kv_in_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, (1 << 28) | (1 << 24) | 4 ; slot=1, had_nobar=1, max_sk=4
    call pf_spec1_wmma

    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .q_lora_norm

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wkv]
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov rcx, [g_pf_cur + PfBufs.comp_kv_in_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, (1 << 28) | (2 << 24) | 4 ; slot=2, had_nobar=1, max_sk=4
    call pf_spec1_wmma

    cmp dword [rsp + 0x0010], 2
    jne .q_lora_norm
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wgate]
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov rcx, [g_pf_cur + PfBufs.comp_gate_in_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, (1 << 28) | (3 << 24) | 4 ; slot=3, had_nobar=1, max_sk=4
    call pf_spec1_wmma

    ; Batched q_lora RMSNorm (k_dsv41_qk_rope_kv_store Mode 2, n_tok = B)
.q_lora_norm:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.qr_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rcx, r14
    imul rcx, rcx, 5120
    add rcx, [rbx + Dsv41Ctx.q_norm_f32_va]
    mov [rax + 0x18], rcx
    mov edx, [rsp + 0x0004]
    mov [rax + 0x68], edx           ; pos0
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x6C], ecx           ; n_tok = B
    mov dword [rax + 0x78], 2       ; mode = 2
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32
    mov edx, ecx
    shl edx, 8                      ; B * 256
    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    ; Batched WMMA wq_b (1280 -> 32768, sk=1) -> q_buf
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_b]
    mov rdx, [g_pf_cur + PfBufs.qr_buf_va]
    mov rcx, [g_pf_cur + PfBufs.q_buf_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 1
    call pf_spec1_wmma

    ; Batched Q tail-RoPE + KV ring + optional compress (Mode 0, n_tok = B)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.q_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.kv_in_va]
    mov [rax + 0x10], rdx
    mov rcx, r14
    shl rcx, 11
    add rcx, [rbx + Dsv41Ctx.kv_norm_f32_va]
    mov [rax + 0x18], rcx
    mov rcx, r14
    shl rcx, 19                     ; L * 512 * 1024 (512 KiB/layer)
    add rcx, [rbx + Dsv41Ctx.win_ring_va]
    mov [rax + 0x20], rcx
    mov rdx, [rsp + 0x0038]         ; freqs_va
    mov [rax + 0x28], rdx
    mov edx, [rsp + 0x0004]
    mov [rax + 0x68], edx           ; pos0
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x6C], ecx           ; n_tok = B
    mov dword [rax + 0x70], DSV41_WIN_RING_CAP
    mov dword [rax + 0x74], 0
    mov dword [rax + 0x78], 0
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32

    ; grid_x = (65 * B + (kv_source ? 1 : 0)) * 256
    imul r12d, ecx, 65
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .m0_disp
    inc r12d
    mov ecx, [rsp + 0x0010]
    mov [rax + 0x74], ecx           ; compress_ratio
    mov rdx, [g_pf_cur + PfBufs.comp_kv_in_va]
    mov [rax + 0x30], rdx
    mov rdx, [g_pf_cur + PfBufs.latent_out_va]
    mov [rax + 0x58], rdx
    mov ecx, [rsp + 0x000C]         ; si (0..3)
    mov rdx, rcx
    shl rdx, 11
    add rdx, [rbx + Dsv41Ctx.comp_norm_f32_va]
    mov [rax + 0x40], rdx
    mov rdx, [rbx + Dsv41Ctx.comp_kv_va + rcx*8]
    mov [rax + 0x60], rdx
    cmp dword [rsp + 0x0010], 2
    jne .m0_disp
    mov rdx, [g_pf_cur + PfBufs.comp_gate_in_va]
    mov [rax + 0x38], rdx
    mov rdx, [rbx + Dsv41Ctx.pend_kv_va + rcx*8]
    mov [rax + 0x48], rdx
    mov rdx, [rbx + Dsv41Ctx.pend_gate_va + rcx*8]
    mov [rax + 0x50], rdx

.m0_disp:
    shl r12d, 8                     ; * 256
    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov edx, r12d
    mov ecx, 256
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    ; ------------------------------------------------------------------------
    ; 3d. Batched 16-Way Parallel Sparse Indexer (INDEX_SOURCE & max_seen > 0)
    ; ------------------------------------------------------------------------
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_INDEX_SOURCE
    jz .csa_attn_stage
    cmp dword [rsp + 0x0014], 0     ; max_seen == 0?
    je .csa_attn_stage

    ; If KV owner emitted n_emit > 0 compressed tokens, project latent_out -> idx_k_in
    mov r8d, [rsp + 0x0018]         ; n_emit
    test r8d, r8d
    jz .idx_q_proj
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.idx_wk]
    mov rdx, [g_pf_cur + PfBufs.latent_out_va]
    mov rcx, [g_pf_cur + PfBufs.idx_k_in_va]
    mov r9d, 4                      ; max_sk=4 (K/64 = 8)
    call pf_spec1_wmma

.idx_q_proj:
    ; Batched WMMA idx_wq_b (1280 -> 4096, max_sk=2) -> idx_q_buf
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.idx_wq_b]
    mov rdx, [g_pf_cur + PfBufs.qr_buf_va]
    mov rcx, [g_pf_cur + PfBufs.idx_q_buf_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, (1 << 24) | 2          ; slot=1, max_sk=2
    call pf_spec1_wmma

    ; Batched 8-token idx_weights_proj (pf_glue mode=3, sub=2, E=32, 8x less DRAM!) -> idx_w_buf[B, 32]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.idx_w_buf_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [r15 + Dsv41Layer.idx_weights_proj + Dsv41StqLin.trellis_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx           ; B
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x58], DSV41_INDEX_N_HEADS ; param0 = 32
    mov dword [rax + 0x5C], 3       ; mode = 3
    mov dword [rax + 0x60], 2       ; submode = 2 (8-tok batched)
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.idx_weights_proj + Dsv41StqLin.dtype], DSV41_DT_F32
    jne .iw_fl
    mov edx, 1
.iw_fl:
    mov [rax + 0x64], edx
    lea edx, [ecx + 7]
    shr edx, 3
    shl edx, 10                     ; ((B+7)/8) * 4 * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    xor r9d, r9d                    ; parallel with idx_wq_b
    call kfd_enqueue

    ; Batched k_dsv41_qk_rope_kv_store Mode 1 (idx_q RoPE + optional idx_k store)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.idx_q_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rsp + 0x0038]
    mov [rax + 0x28], rdx
    mov edx, [rsp + 0x0004]
    mov [rax + 0x68], edx           ; pos0
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x6C], ecx           ; n_tok = B
    mov edx, [rsp + 0x0010]
    mov [rax + 0x74], edx           ; compress_ratio
    mov dword [rax + 0x78], 1       ; mode = 1
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32

    ; grid_x = (32 * B + n_emit) * 64
    mov r12d, ecx
    shl r12d, 5                     ; 32 * B
    mov edx, [rsp + 0x0018]         ; n_emit
    test edx, edx
    jz .m1_disp
    add r12d, edx
    mov rdx, [g_pf_cur + PfBufs.idx_k_in_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x000C]
    mov rdx, rcx
    shl rdx, 9
    add rdx, [rbx + Dsv41Ctx.idx_k_norm_f32_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x20], rdx

.m1_disp:
    shl r12d, 6                     ; * 64
    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov edx, r12d
    mov ecx, 64
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    ; 16-way parallel causal k_dsv41_index_score_topk batches:
    ;   Sub-pass A: enqueue Mode 0/1 score for up to 16 tokens -> scores[0..15] (barrier=0 after first)
    ;   Sub-pass B: enqueue Mode 2 top-K for up to 16 tokens <- scores[0..15] (barrier=1 on first, 0 rest)
    mov dword [rsp + 0x002C], 0     ; idx_t_base = 0
.idx_batch_lp:
    mov eax, [rsp + 0x002C]
    mov ecx, [rsp + 0x0000]         ; B
    sub ecx, eax
    jbe .csa_attn_stage
    cmp ecx, PF_IDX_PAR
    jbe .ib_n_ok
    mov ecx, PF_IDX_PAR
.ib_n_ok:
    mov [rsp + 0x0048], ecx         ; idx_batch_n

    ; Ensure enough karg slots for this batch (max 16 * 3 = 48)
    mov rdi, rbx
    mov esi, 64
    call pf_ensure_karg_room

    ; --- Sub-pass A: Score scans (Mode 0 / Mode 1) ---
    mov dword [rsp + 0x004C], 1     ; idx_first_bar = 1
    mov dword [rsp + 0x0050], 0     ; idx_j = 0
.idx_pa_lp:
    mov r13d, [rsp + 0x0050]        ; j (0..idx_batch_n-1)
    cmp r13d, [rsp + 0x0048]
    jae .idx_pb_start

    mov r12d, [rsp + 0x002C]
    add r12d, r13d                  ; t = idx_t_base + j

    ; seen_t = (pos0 + t + 1) / ratio
    mov eax, [rsp + 0x0004]
    add eax, r12d
    inc eax
    cmp dword [rsp + 0x0010], 2
    jne .pa_r1
    shr eax, 1
.pa_r1:
    mov [rsp + 0x3080 + r13*4], eax ; idx_seen[j]
    mov dword [rsp + 0x30C0 + r13*4], 0 ; idx_nblk[j]
    mov dword [rsp + 0x3100 + r13*4], 0 ; idx_ucnd[j]
    mov dword [rsp + 0x3140 + r13*4], 0 ; idx_mode[j] = skip
    test eax, eax
    jz .idx_pa_nx

    test dword [r15 + Dsv41Layer.flags], DSV41_LF_CAND_SOURCE
    jnz .pa_l20
    cmp byte [g_pf_cand_active + r12], 0
    jne .pa_gather
    jmp .pa_direct

.pa_l20:
    add eax, 7
    shr eax, 3
    mov [rsp + 0x30C0 + r13*4], eax ; n_blocks
    cmp eax, DSV41_CAND_TOPK_BLOCKS
    jbe .pa_direct
    mov dword [rsp + 0x3100 + r13*4], 1 ; use_cand = 1
    mov byte [g_pf_cand_active + r12], 1

.pa_direct:
    mov dword [rsp + 0x3140 + r13*4], 1 ; mode = direct
    mov rdi, rbx
    call eng_alloc_karg

    ; scores_j = g_idx_scores_va + j * g_idx_scores_stride
    mov rdx, [g_idx_scores_stride]
    imul rdx, r13
    add rdx, [g_idx_scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 14                     ; t * 32 * 128 * 4
    add rdx, [g_pf_cur + PfBufs.idx_q_buf_va]
    mov [rax + 0x08], rdx
    mov ecx, [rsp + 0x000C]
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x10], rdx
    mov rdx, r12
    shl rdx, 7                      ; t * 32 * 4
    add rdx, [g_pf_cur + PfBufs.idx_w_buf_va]
    mov [rax + 0x18], rdx
    cmp dword [rsp + 0x3100 + r13*4], 0
    je .pa_nobm
    mov rdx, [g_idx_bmax_stride]
    imul rdx, r13
    add rdx, [g_idx_bmax_va]
    mov [rax + 0x28], rdx
.pa_nobm:
    mov edx, [rsp + 0x3080 + r13*4] ; seen_t
    mov [rax + 0x38], edx
    mov [rax + 0x3C], edx
    mov dword [rax + 0x44], 0
    mov dword [rax + 0x4C], DSV41_IDX_WSCALE_F32
    add edx, 255
    and edx, ~255
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 16384
    mov r9d, [rsp + 0x004C]         ; barrier=1 on first active, 0 on rest
    mov dword [rsp + 0x004C], 0
    call kfd_enqueue
    jmp .idx_pa_nx

.pa_gather:
    mov dword [rsp + 0x3140 + r13*4], 2 ; mode = gather
    mov rdi, rbx
    call eng_alloc_karg

    mov rdx, [g_idx_scores_stride]
    imul rdx, r13
    add rdx, [g_idx_scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 14
    add rdx, [g_pf_cur + PfBufs.idx_q_buf_va]
    mov [rax + 0x08], rdx
    mov ecx, [rsp + 0x000C]
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x10], rdx
    mov rdx, r12
    shl rdx, 7
    add rdx, [g_pf_cur + PfBufs.idx_w_buf_va]
    mov [rax + 0x18], rdx
    mov rdx, r12
    shl rdx, 13
    add rdx, [g_pf_cur + PfBufs.cand_blocks_va]
    mov [rax + 0x20], rdx
    mov edx, [rsp + 0x3080 + r13*4] ; seen_t
    mov [rax + 0x38], edx
    mov dword [rax + 0x3C], 16384
    mov dword [rax + 0x44], 1
    mov dword [rax + 0x4C], DSV41_IDX_WSCALE_F32
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 16384
    mov ecx, 256
    mov r8d, 16384
    mov r9d, [rsp + 0x004C]
    mov dword [rsp + 0x004C], 0
    call kfd_enqueue

.idx_pa_nx:
    inc dword [rsp + 0x0050]
    jmp .idx_pa_lp

    ; --- Sub-pass B: Parallel Radix Top-K (Mode 2) for all active j ---
.idx_pb_start:
    mov dword [rsp + 0x004C], 1     ; barrier=1 on first Mode 2 to wait for Sub-pass A
    mov dword [rsp + 0x0050], 0     ; idx_j = 0
.idx_pb_lp:
    mov r13d, [rsp + 0x0050]
    cmp r13d, [rsp + 0x0048]
    jae .idx_batch_nx

    mov eax, [rsp + 0x3140 + r13*4]
    test eax, eax
    jz .idx_pb_nx

    mov r12d, [rsp + 0x002C]
    add r12d, r13d                  ; t

    cmp eax, 2
    je .pb_gather

    ; Direct Mode 2 top-512 -> topk_idx[t]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_idx_scores_stride]
    imul rdx, r13
    add rdx, [g_idx_scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 11                     ; t * 512 * 4
    add rdx, [g_pf_cur + PfBufs.topk_idx_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x3080 + r13*4] ; seen_t
    mov [rax + 0x38], edx
    mov [rax + 0x3C], edx
    mov dword [rax + 0x40], DSV41_INDEX_TOPK
    mov dword [rax + 0x44], 2
    mov dword [rax + 0x48], 0
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 16384
    mov r9d, [rsp + 0x004C]
    mov dword [rsp + 0x004C], 0
    call kfd_enqueue

    ; L20 optional cand_blocks top-2048 (parallel with top-512!)
    cmp dword [rsp + 0x3100 + r13*4], 0
    je .idx_pb_nx
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_idx_bmax_stride]
    imul rdx, r13
    add rdx, [g_idx_bmax_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 13                     ; t * 2048 * 4
    add rdx, [g_pf_cur + PfBufs.cand_blocks_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x3080 + r13*4]
    mov [rax + 0x38], edx
    mov edx, [rsp + 0x30C0 + r13*4]
    mov [rax + 0x3C], edx
    mov dword [rax + 0x40], DSV41_CAND_TOPK_BLOCKS
    mov dword [rax + 0x44], 2
    mov dword [rax + 0x48], 1
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 16384
    xor r9d, r9d
    call kfd_enqueue
    jmp .idx_pb_nx

.pb_gather:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_idx_scores_stride]
    imul rdx, r13
    add rdx, [g_idx_scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 13
    add rdx, [g_pf_cur + PfBufs.cand_blocks_va]
    mov [rax + 0x20], rdx
    mov rdx, r12
    shl rdx, 11
    add rdx, [g_pf_cur + PfBufs.topk_idx_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x3080 + r13*4]
    mov [rax + 0x38], edx
    mov dword [rax + 0x3C], 16384
    mov dword [rax + 0x40], DSV41_INDEX_TOPK
    mov dword [rax + 0x44], 2
    mov dword [rax + 0x48], 3
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 16384
    mov r9d, [rsp + 0x004C]
    mov dword [rsp + 0x004C], 0
    call kfd_enqueue

.idx_pb_nx:
    inc dword [rsp + 0x0050]
    jmp .idx_pb_lp

.idx_batch_nx:
    mov eax, [rsp + 0x0048]
    add [rsp + 0x002C], eax
    jmp .idx_batch_lp

    ; ------------------------------------------------------------------------
    ; 3e. Shared-KV 8-Head CSA/MLA Attention (pf_glue mode=6, 8x less KV DRAM!)
    ;     + Grouped WMMA wo_a + WMMA wo_b + hc_post
    ; ------------------------------------------------------------------------
.csa_attn_stage:
    mov rdi, rbx
    mov esi, 32
    call pf_ensure_karg_room

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.attn_out_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.q_buf_va]
    mov [rax + 0x08], rdx
    mov rcx, r14
    shl rcx, 19                     ; L * 512 KiB
    add rcx, [rbx + Dsv41Ctx.win_ring_va]
    mov [rax + 0x10], rcx
    mov rdx, [r15 + Dsv41Layer.attn_sink + Dsv41DenseRef.gpu_va]
    mov [rax + 0x28], rdx
    mov rdx, [rsp + 0x0038]
    mov [rax + 0x30], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx           ; B = n_tok
    mov edx, [rsp + 0x0004]
    mov [rax + 0x54], edx           ; D = pos0
    mov dword [rax + 0x58], (DSV41_WIN_RING_CAP << 16) | DSV41_SLIDING_WIN
    mov dword [rax + 0x5C], 6       ; mode = 6 (Shared-KV 8-Head CSA)
    mov dword [rax + 0x60], 0       ; (ratio << 16) | topk_k
    mov dword [rax + 0x64], 1       ; (floor_pos << 1) | out_grouped=1
    mov dword [rax + 0x68], DSV41_ATTN_SCALE_F32
    mov dword [rax + 0x70], 0       ; param1 = n_comp

    mov edx, [rsp + 0x0014]         ; max_seen (n_comp)
    test edx, edx
    jz .csa_disp
    mov ecx, [rsp + 0x000C]
    mov r8, [rbx + Dsv41Ctx.comp_kv_va + rcx*8]
    mov [rax + 0x18], r8
    mov r8, [g_pf_cur + PfBufs.topk_idx_va]
    mov [rax + 0x20], r8
    mov [rax + 0x70], edx           ; n_comp
    mov edx, [rsp + 0x0010]         ; ratio
    shl edx, 16
    or edx, DSV41_INDEX_TOPK
    mov [rax + 0x60], edx

.csa_disp:
    mov edx, [rsp + 0x0000]
    shl edx, 11                     ; B * 8 * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 8256
    mov r9d, 1
    call kfd_enqueue

    ; Batched Grouped WMMA wo_a: G=8, sk=1 -> wo_mid[B, 8192]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wo_a]
    mov rdx, [g_pf_cur + PfBufs.attn_out_va]
    mov rcx, [g_pf_cur + PfBufs.wo_mid_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, (8 << 16) | 1          ; G=8, sk=1
    call pf_spec1_wmma

    ; Batched WMMA wo_b: 8192 -> 5120, max_sk=2 -> sublayer_out[B, 5120]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wo_b]
    mov rdx, [g_pf_cur + PfBufs.wo_mid_va]
    mov rcx, [g_pf_cur + PfBufs.sublayer_out_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 2                      ; max_sk=2, G=1
    call pf_spec1_wmma

    ; Batched mHC Post-Attn (pf_glue mode=2) in-place on x_hc
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.sublayer_out_va]
    mov [rax + 0x10], rdx
    mov rdx, [g_pf_cur + PfBufs.hc_post_va]
    mov [rax + 0x18], rdx
    mov rdx, [g_pf_cur + PfBufs.hc_comb_va]
    mov [rax + 0x20], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 2       ; mode = 2
    mov edx, ecx
    shl edx, 8                      ; B * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; ------------------------------------------------------------------------
    ; 3f. Batched mHC Pre-FFN + Batched Router (BEFORE Shared Expert!)
    ; ------------------------------------------------------------------------
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.cpre_a_va]
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.hc_post_va]
    mov [rax + 0x10], rdx
    mov rdx, [g_pf_cur + PfBufs.hc_comb_va]
    mov [rax + 0x18], rdx
    mov rdx, [g_pf_cur + PfBufs.x_hc_va]
    mov [rax + 0x20], rdx
    mov rdx, [g_pf_cur + PfBufs.cpre_b_va]
    mov [rax + 0x28], rdx
    mov rdx, [r15 + Dsv41Layer.hc_ffn_fn + Dsv41DenseRef.gpu_va]
    mov [rax + 0x30], rdx
    mov rdx, [r15 + Dsv41Layer.hc_ffn_scale + Dsv41DenseRef.gpu_va]
    mov [rax + 0x38], rdx
    mov rdx, [r15 + Dsv41Layer.hc_ffn_base + Dsv41DenseRef.gpu_va]
    mov [rax + 0x40], rdx
    mov rdx, [r15 + Dsv41Layer.ffn_norm + Dsv41DenseRef.gpu_va]
    mov [rax + 0x48], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 1       ; mode = 1
    mov dword [rax + 0x60], 1       ; submode = 1 (4-token batched fn_w reuse!)
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.ffn_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .fhc_fl
    mov edx, 1
.fhc_fl:
    mov [rax + 0x64], edx
    mov dword [rax + 0x68], DSV41_RMS_EPS_F32
    mov dword [rax + 0x6C], DSV41_HC_EPS_F32
    lea edx, [ecx + 3]
    shr edx, 2
    shl edx, 8                      ; ((B+3)/4) * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 512
    mov r9d, 1
    call kfd_enqueue

    ; Batched 8-token gate_logits (pf_glue mode=3, sub=2, E=384, 8x less DRAM!) -> router_logits[B, 384]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.router_logits_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [r15 + Dsv41Layer.gate_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x58], DSV41_N_EXPERTS
    mov dword [rax + 0x5C], 3
    mov dword [rax + 0x60], 2       ; submode = 2 (8-tok batched)
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.gate_weight + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .gw_fl
    mov edx, 1
.gw_fl:
    mov [rax + 0x64], edx
    lea edx, [ecx + 7]
    shr edx, 3
    imul edx, edx, 48 * 256         ; ((B+7)/8) * 48 * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Batched router_top6 (pf_glue mode=3, sub=1) -> GTT topk_ids[B,6], topk_w[B,6]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.topk_ids_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.topk_w_va]
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.router_logits_va]
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41Layer.gate_bias + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x58], DSV41_N_EXPERTS
    mov dword [rax + 0x5C], 3
    mov dword [rax + 0x60], 1
    mov dword [rax + 0x68], DSV41_ROUTED_SCALE_F32
    lea edx, [ecx + 7]
    shr edx, 3
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Sync GPU so host reads exact topk_ids[0..B*6-1] & previous layer's wave is done
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    ; Deferred unpin of previous layer's last wave
    mov edx, [rbx + Dsv41Ctx.pf_prev_pin_cnt]
    test edx, edx
    jz .host_dedup
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.pf_prev_rec_ids]
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.pf_prev_pin_cnt], 0

    ; ------------------------------------------------------------------------
    ; 3g. Host Deduplication of B * 6 Expert IDs -> Unique Worklist
    ; ------------------------------------------------------------------------
.host_dedup:
    lea rdi, [rsp + 0x0060]
    xor eax, eax
    mov ecx, DSV41_N_EXPERTS / 2
    rep stosq

    ; Pass 1: count occurrences per expert e in [0..383]
    mov r8, [g_pf_cur + PfBufs.topk_ids_va]
    mov r9d, [rsp + 0x0000]
    imul r9d, r9d, DSV41_TOP_K      ; total = B * 6
    xor ecx, ecx
.hd_p1:
    cmp ecx, r9d
    jae .hd_p2_init
    mov eax, [r8 + rcx*4]
    inc dword [rsp + 0x0060 + rax*4]
    inc ecx
    jmp .hd_p1

    ; Pass 2: build uniq_e, uniq_rec, uniq_cnt, uniq_off & prefix exp_pos[e]
.hd_p2_init:
    mov r10d, r14d
    imul r10d, r10d, DSV41_N_EXPERTS ; L * 384
    xor r11d, r11d                  ; n_uniq = 0
    xor r12d, r12d                  ; running offset = 0
    xor ecx, ecx                    ; e = 0..383
.hd_p2:
    cmp ecx, DSV41_N_EXPERTS
    jae .hd_p3_init
    mov eax, [rsp + 0x0060 + rcx*4] ; cnt
    test eax, eax
    jz .hd_p2_nx
    mov [rsp + 0x0660 + rcx*4], r12d ; exp_pos[e] = cur_off
    mov [rsp + 0x0C60 + r11*4], ecx  ; uniq_e[u] = e
    lea r9, [g_dedup_e]
    mov [r9 + r11*4], ecx
    lea edx, [r10d + ecx]
    mov [rsp + 0x1260 + r11*4], edx  ; uniq_rec[u] = L * 384 + e
    mov [rsp + 0x1860 + r11*4], eax  ; uniq_cnt[u] = cnt
    lea r9, [g_dedup_cnt]
    mov [r9 + r11*4], eax
    mov [rsp + 0x1E60 + r11*4], r12d ; uniq_off[u] = cur_off
    lea r9, [g_dedup_off]
    mov [r9 + r11*4], r12d
    add r12d, eax
    inc r11d
.hd_p2_nx:
    inc ecx
    jmp .hd_p2

.hd_p3_init:
    mov [rsp + 0x001C], r11d        ; n_uniq

    ; Pass 3: scatter (b, s) into GTT tok_list_va & slot_list_va
    mov r8, [g_pf_cur + PfBufs.topk_ids_va]
    mov r9, [g_pf_cur + PfBufs.tok_list_va]
    mov r10, [g_pf_cur + PfBufs.slot_list_va]
    xor ecx, ecx                    ; b = 0..B-1
.hd_p3_b:
    cmp ecx, [rsp + 0x0000]
    jae .waves_start
    xor edx, edx                    ; s = 0..5
.hd_p3_s:
    cmp edx, DSV41_TOP_K
    jae .hd_p3_bnx
    mov eax, ecx
    imul eax, eax, DSV41_TOP_K
    add eax, edx
    mov eax, [r8 + rax*4]           ; e
    mov r11d, [rsp + 0x0660 + rax*4] ; write index
    mov [r9 + r11*4], ecx           ; tok_list[idx] = b
    mov [r10 + r11*4], edx          ; slot_list[idx] = s
    inc r11d
    mov [rsp + 0x0660 + rax*4], r11d
    inc edx
    jmp .hd_p3_s
.hd_p3_bnx:
    inc ecx
    jmp .hd_p3_b

    ; ------------------------------------------------------------------------
    ; 3h. Per-Bucket Wave-Safe Deduplicated MoE Streaming + Shared Expert Overlap
    ; ------------------------------------------------------------------------
.waves_start:
    mov dword [rsp + 0x0024], 0     ; wave_start = 0

.wave_lp:
    mov r12d, [rsp + 0x0024]        ; wave_start
    cmp r12d, [rsp + 0x001C]        ; n_uniq
    jae .moe_reduce_post

    ; Compute maximal safe wave_cnt respecting per-bucket pin cap & 512 work-item cap
    mov qword [rsp + 0x3070], 0     ; b_cnt[0..1] = 0
    mov qword [rsp + 0x3078], 0     ; b_cnt[2..3] = 0
    xor r8d, r8d                    ; wave_cnt = 0
    xor r9d, r9d                    ; work_items = 0
    mov ecx, r12d                   ; u = wave_start
.ws_scan:
    cmp ecx, [rsp + 0x001C]
    jae .ws_done
    mov eax, [rsp + 0x1260 + rcx*4] ; rec_id
    movzx edx, byte [rbx + Dsv41Ctx.weights + Dsv41Weights.rec_bucket + rax]
    cmp edx, DSV41_N_BUCKETS
    jb .ws_bk_ok
    mov edx, 3
.ws_bk_ok:
    mov eax, [rsp + 0x3070 + rdx*4] ; cur b_cnt[b]
    inc eax
    cmp eax, [rsp + 0x3060 + rdx*4] ; <= b_cap[b]?
    ja .ws_stop_chk
    ; Work items needed for this expert = ceil(cnt / 64)
    mov r10d, [rsp + 0x1860 + rcx*4]
    add r10d, 63
    shr r10d, 6
    lea r11d, [r9d + r10d]
    cmp r11d, PF_MAX_WORK_ITEMS
    ja .ws_stop_chk
    mov [rsp + 0x3070 + rdx*4], eax
    mov r9d, r11d
    inc r8d
    inc ecx
    jmp .ws_scan
.ws_stop_chk:
    test r8d, r8d
    jnz .ws_done
    mov r8d, 1                      ; always make forward progress
.ws_done:
    mov [rsp + 0x0028], r8d         ; wave_cnt

    ; Partition this wave into resident HITS (0 ms SSD!) vs SSD MISSES so GPU
    ; executes shexp + all ~370 hit experts WHILE NVMe DMAs the ~14 misses!
    xor r9d, r9d                    ; n_hit = 0
    xor r10d, r10d                  ; n_miss = 0
    xor ecx, ecx                    ; i = 0 .. wave_cnt - 1
.hm_part:
    cmp ecx, r8d
    jae .hm_part_done
    lea esi, [r12d + ecx]           ; global unique idx u
    mov eax, [rsp + 0x1260 + rsi*4] ; rec_id
    movzx edx, byte [rbx + Dsv41Ctx.weights + Dsv41Weights.rec_bucket + rax]
    cmp edx, DSV41_N_BUCKETS
    jae .hm_add_miss
    movzx edi, word [rbx + Dsv41Ctx.weights + Dsv41Weights.rec_local_id + rax*2]
    imul rdx, rdx, WsEngine_size
    lea r11, [rbx + Dsv41Ctx.weights + Dsv41Weights.ws_buckets + rdx]
    mov rdx, [r11 + WsEngine.recs]
    shl rdi, 5                      ; local_id * 32
    ; Check Pool A (VRAM) first
    mov ebp, [rdx + rdi + WsRecState.vram_slot]
    cmp ebp, WS_NONE
    je .hm_chk_host
    mov r13, [r11 + WsEngine.pool_vram + WsPool.slots]
    shl rbp, 5
    cmp dword [r13 + rbp + WsSlot.state], WS_SLOT_READY
    je .hm_add_hit
.hm_chk_host:
    mov ebp, [rdx + rdi + WsRecState.host_slot]
    cmp ebp, WS_NONE
    je .hm_add_miss
    mov r13, [r11 + WsEngine.pool_host + WsPool.slots]
    shl rbp, 5
    cmp dword [r13 + rbp + WsSlot.state], WS_SLOT_READY
    je .hm_add_hit
.hm_add_miss:
    lea r13, [g_hm_miss_u]
    mov [r13 + r10*4], esi
    lea r13, [g_hm_miss_rec]
    mov [r13 + r10*4], eax
    inc r10d
    jmp .hm_nx
.hm_add_hit:
    lea r13, [g_hm_hit_u]
    mov [r13 + r9*4], esi
    lea r13, [g_hm_hit_rec]
    mov [r13 + r9*4], eax
    inc r9d
.hm_nx:
    inc ecx
    jmp .hm_part

.hm_part_done:
    mov [rsp + 0x0048], r9d         ; n_hit
    mov [rsp + 0x004C], r10d        ; n_miss

    ; Step 1: If n_hit > 0, immediately pin (prefetch_batch: 0 ms I/O, touches LRU & pins!)
    ;         and resolve all resident hits so prefetch_batch(misses) can NEVER evict any hit!
    test r9d, r9d
    jz .hm_pf_misses
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [g_hm_hit_rec]
    mov edx, r9d
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT | WS_FLAG_NO_PROMOTE
    call dsv41_weights_prefetch_batch
    test eax, eax
    js .err_dispatch

    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [g_hm_hit_rec]
    mov edx, [rsp + 0x0048]
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT | WS_FLAG_NO_PROMOTE
    lea r8, [g_hm_hit_vas]
    call dsv41_weights_resolve_batch
    test eax, eax
    js .err_dispatch

.hm_pf_misses:
    ; Step 2: Snapshot SSD reads & submit non-blocking io_uring / H2D prefetches for misses!
    mov qword [rsp + 0x3180], 0     ; miss_ssd_before
    mov edx, [rsp + 0x004C]         ; n_miss
    test edx, edx
    jz .hm_shexp_chk
    mov rdi, rbx
    call pf_agg_ssd_reads
    mov [rsp + 0x3180], rax
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [g_hm_miss_rec]
    mov edx, [rsp + 0x004C]
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT | WS_FLAG_NO_PROMOTE
    call dsv41_weights_prefetch_batch

.hm_shexp_chk:
    ; Step 3: On wave 0 ONLY, enqueue batched WMMA shared expert
    cmp dword [rsp + 0x0024], 0
    jne .hm_disp_hits

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w1]
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov rcx, [g_pf_cur + PfBufs.shexp_gate_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 4                      ; max_sk=4, slot=0, had_bar=1
    call pf_spec1_wmma

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w3]
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov rcx, [g_pf_cur + PfBufs.shexp_up_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, (1 << 28) | (1 << 24) | 4 ; max_sk=4, slot=1, had_nobar=1
    call pf_spec1_wmma

    ; Batched clamped SwiGLU (pf_glue mode=5, sub=0)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.shexp_gate_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.shexp_up_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_MOE_INTER
    mov dword [rax + 0x5C], 5
    mov dword [rax + 0x60], 0
    mov dword [rax + 0x68], DSV41_SWIGLU_LIMIT_F32
    mov edx, ecx
    imul edx, edx, DSV41_MOE_INTER / 4
    add edx, 255
    and edx, ~255
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Batched WMMA shexp_w2 (2304 -> 5120, max_sk=2) -> shexp_out
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w2]
    mov rdx, [g_pf_cur + PfBufs.shexp_gate_va]
    mov rcx, [g_pf_cur + PfBufs.shexp_out_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 2                      ; max_sk=2
    call pf_spec1_wmma

.hm_disp_hits:
    ; Step 4: Fill & dispatch ALL resident hit experts NOW and kick GPU so
    ;         GPU executes ~370 hit experts WHILE NVMe DMAs the missed experts!
    mov dword [rsp + 0x0020], 0     ; w_hit = 0
    mov r8d, [rsp + 0x0048]         ; n_hit
    test r8d, r8d
    jz .hm_kick_shexp
    mov rdi, rbx
    mov rsi, r15
    lea rdx, [g_hm_hit_u]
    lea rcx, [g_hm_hit_vas]
    mov r9d, r14d
    shl r9d, 16                     ; L << 16 | w_start=0
    call pf_fill_work_subwave
    mov [rsp + 0x0020], eax         ; w_hit

    mov rdi, rbx
    xor esi, esi                    ; w_start = 0
    mov edx, eax                    ; w_cnt = w_hit
    mov ecx, 1                      ; resident hits -> barrier=1 (no GL2/I$ flush)
    call pf_dispatch_moe_subwave

.hm_kick_shexp:
    cmp dword [rsp + 0x004C], 0     ; any misses to reap?
    je .hm_wave_done
    call kfd_kick                   ; overlap GPU execution with NVMe CQE wait!

    ; Step 5: Reap in-flight NVMe / H2D misses while GPU crunches hit experts
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [g_hm_miss_rec]
    mov edx, [rsp + 0x004C]
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT | WS_FLAG_NO_PROMOTE
    lea r8, [g_hm_miss_vas]
    call dsv41_weights_resolve_batch
    test eax, eax
    js .err_dispatch

    ; Step 6: Fill disjoint g_work_gtt slots [w_hit .. w_total-1] & dispatch misses
    mov rdi, rbx
    mov rsi, r15
    lea rdx, [g_hm_miss_u]
    lea rcx, [g_hm_miss_vas]
    mov r8d, [rsp + 0x004C]         ; n_miss
    mov r9d, r14d
    shl r9d, 16
    or r9d, [rsp + 0x0020]          ; L << 16 | w_hit
    call pf_fill_work_subwave
    mov r12d, eax
    sub r12d, [rsp + 0x0020]        ; w_miss = w_end - w_hit

    ; Use barrier=3 (GL2_ONLY, no I$ flush) if SSD reads occurred, else barrier=1
    mov rdi, rbx
    call pf_agg_ssd_reads
    mov ecx, 1
    cmp rax, [rsp + 0x3180]
    je .hm_miss_bar_ok
    mov ecx, 3
.hm_miss_bar_ok:
    mov rdi, rbx
    mov esi, [rsp + 0x0020]         ; w_start = w_hit
    mov edx, r12d                   ; w_miss
    call pf_dispatch_moe_subwave

.hm_wave_done:
    ; Advance wave_start; if more waves remain, sync & unpin this wave now
    mov r12d, [rsp + 0x0024]
    mov eax, [rsp + 0x0028]
    lea edx, [r12d + eax]
    cmp edx, [rsp + 0x001C]
    jae .save_last_wave

    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rsp + 0x1260 + r12*4]
    mov edx, [rsp + 0x0028]
    call dsv41_weights_unpin_batch
    mov eax, [rsp + 0x0028]
    add [rsp + 0x0024], eax
    jmp .wave_lp

.save_last_wave:
    ; Record last wave rec_ids for deferred unpin at next layer's router sync
    mov ecx, [rsp + 0x0028]
    mov [rbx + Dsv41Ctx.pf_prev_pin_cnt], ecx
    lea rsi, [rsp + 0x1260 + r12*4]
    lea rdi, [rbx + Dsv41Ctx.pf_prev_rec_ids]
    rep movsd

.moe_reduce_post:
    ; Batched moe_slot_reduce + add shared (pf_glue mode=5, sub=2)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.sublayer_out_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.dn_slot_va]
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.shexp_out_va]
    mov [rax + 0x10], rdx
    mov qword [rax + 0x18], 0       ; topk_w already applied inside wmma_moe_dn
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x58], DSV41_TOP_K
    mov dword [rax + 0x5C], 5
    mov dword [rax + 0x60], 2
    mov edx, ecx
    shl edx, 8                      ; B * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Batched mHC Post-FFN (pf_glue mode=2) in-place on x_hc
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.sublayer_out_va]
    mov [rax + 0x10], rdx
    mov rdx, [g_pf_cur + PfBufs.hc_post_va]
    mov [rax + 0x18], rdx
    mov rdx, [g_pf_cur + PfBufs.hc_comb_va]
    mov [rax + 0x20], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 2       ; mode = 2
    mov edx, ecx
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Overlap next layer's Engram SSD read behind L0 / L13 MoE GPU execution!
    lea eax, [r14d + 1]
    cmp eax, [rbx + Dsv41Ctx.n_layers]
    jae .layer_nx
    cmp eax, DSV41_ENGRAM_LAYER_0
    je .eng_pf_m0
    cmp eax, DSV41_ENGRAM_LAYER_1
    je .eng_pf_m1
    jmp .layer_nx

.eng_pf_m0:
    test dword [rbx + Dsv41Ctx.engram_active_mask], 1
    jz .layer_nx
    call kfd_kick                   ; GPU executes L0 MoE while host reads L1 Engram
    mov rdi, rbx
    mov esi, [rsp + 0x0000]
    xor edx, edx
    call pf_read_engram_mod
    mov dword [rsp + 0x0054], 0
    mov [rsp + 0x0058], eax
    jmp .layer_nx

.eng_pf_m1:
    test dword [rbx + Dsv41Ctx.engram_active_mask], 2
    jz .layer_nx
    call kfd_kick                   ; GPU executes L13 MoE while host reads L14 Engram
    mov rdi, rbx
    mov esi, [rsp + 0x0000]
    mov edx, 1
    call pf_read_engram_mod
    mov dword [rsp + 0x0054], 1
    mov [rsp + 0x0058], eax

.layer_nx:
    inc r14d
    jmp .layer_lp

    ; ========================================================================
    ; 4. DSpark Prompt-Tail Commit + Final Head on last token (idx = B - 1)
    ; ========================================================================
.final_head:
    cmp dword [rsp + 0x0008], 0
    jne .fh_ds_commit
    ; Non-final prefill chunk: advance ds_win_start past uncommitted positions
    mov eax, [rsp + 0x0004]
    add eax, [rsp + 0x0000]
    mov [rbx + Dsv41Ctx.ds_win_start], eax
    jmp .sync_and_unpin

.fh_ds_commit:
    ; Commit captured L37/38/39 prompt-tail targets into ds_win_ring[0..2]
    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .fh_head_go
    cmp qword [g_pf_ds_targets_va], 0
    je .fh_ds_fallback

    mov r12d, [rsp + 0x0000]        ; B
    mov r13d, r12d
    cmp r13d, DSV41_SLIDING_WIN     ; 128
    jbe .fh_nt_ok
    mov r13d, DSV41_SLIDING_WIN
.fh_nt_ok:
    sub r12d, r13d                  ; t0 = B - n_tail
    add r12d, [rsp + 0x0004]        ; tail_pos0 = pos0 + t0
    mov [rbx + Dsv41Ctx.ds_win_start], r12d

    xor r14d, r14d                  ; off = 0 .. n_tail - 1
.fh_cm_lp:
    cmp r14d, r13d
    jae .fh_head_go
    mov r15d, r13d
    sub r15d, r14d                  ; rem = n_tail - off
    cmp r15d, 8
    jbe .fh_st_ok
    mov r15d, 8
.fh_st_ok:
    mov rdi, rbx
    mov esi, 24
    call pf_ensure_karg_room

    mov rdi, rbx
    mov rsi, r14
    imul rsi, rsi, 15360 * 4        ; off * 3 * 5120 * 4
    add rsi, [g_pf_ds_targets_va]
    mov edx, r15d                   ; step (1..8)
    lea ecx, [r12d + r14d]          ; tail_pos0 + off
    call dsv41_dspark_commit_main

    add r14d, r15d
    jmp .fh_cm_lp

.fh_ds_fallback:
    mov eax, [rsp + 0x0004]
    add eax, [rsp + 0x0000]
    mov [rbx + Dsv41Ctx.ds_win_start], eax

.fh_head_go:
    mov rdi, rbx
    mov esi, 16
    call pf_ensure_karg_room

    mov eax, [rsp + 0x0000]
    dec eax                         ; B - 1
    mov rsi, rax
    imul rsi, rsi, 81920            ; (B - 1) * 4 * 5120 * 4
    add rsi, [g_pf_cur + PfBufs.x_hc_va]
    mov rdx, rax
    shl rdx, 4                      ; (B - 1) * 16
    add rdx, [g_pf_cur + PfBufs.cpre_a_va]
    mov rdi, rbx
    call eng_run_final_head

.sync_and_unpin:
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    mov edx, [rbx + Dsv41Ctx.pf_prev_pin_cnt]
    test edx, edx
    jz .ret_tok
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.pf_prev_rec_ids]
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.pf_prev_pin_cnt], 0

.ret_tok:
    cmp dword [rsp + 0x0008], 0
    je .ret_zero
    cmp dword [rbx + Dsv41Ctx.debug_stats], 0
    je .read_id
    mov rdi, rbx
    mov esi, [rsp + 0x0004]
    add esi, [rsp + 0x0000]
    dec esi
    call eng_debug_dump_logits
.read_id:
    mov rax, [rbx + Dsv41Ctx.argmax_id_va]
    mov eax, [rax]
    jmp .ret

.ret_zero:
    xor eax, eax
    jmp .ret
.err_param:
    mov eax, DSV41_ENG_ERR_PARAM
    jmp .ret
.err_seq:
    mov eax, DSV41_ENG_ERR_SEQ
    jmp .ret
.err_dispatch:
    mov eax, DSV41_ENG_ERR_DISPATCH
.ret:
    add rsp, 0x3268
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; LAYER-MAJOR PREFILL ENGINE (dsv41_prefill_layer_major)
;
; Processes Layer L=0..39 across ALL N tokens before advancing to L+1 so every
; routed MoE expert is read AT MOST ONCE per prompt (zero chunk re-reads!).
; Resident Pool A/B hits run directly from their live VAs with WS_FLAG_NO_PROMOTE;
; cold SSD misses stream through a constant-size double-buffered 2x8 Transient
; Prefill Slab (io_uring O_DIRECT zero-copy on unified APU, io_uring O_DIRECT
; anonymous bounce + rep movsq on discrete VM_PFNMAP) without evicting Pool A/B!
; ============================================================================

; ============================================================================
; Internal: lm_uring_init() -> eax (0 ok, -1 fallback pread64)
; Initializes a 128-entry io_uring ring for the Transient Prefill Slab.
; ============================================================================
lm_uring_init:
    push rbx
    push r12
    push r13
    sub rsp, 128                    ; struct io_uring_params (zeroed)

    mov dword [g_lm_ur_fd], -1
    mov dword [g_lm_ur_pending_sq], 0
    mov rdi, rsp
    xor eax, eax
    mov ecx, 16
    rep stosq

    mov eax, WS_SYS_io_uring_setup
    mov edi, LM_URING_ENTRIES
    mov rsi, rsp
    syscall
    test rax, rax
    js .fail
    mov r12d, eax                   ; fd
    mov [g_lm_ur_fd], r12d

    mov eax, [rsp + 0x00]           ; sq_entries
    mov [g_lm_ur_sq_entries], eax
    mov ecx, [rsp + 0x04]           ; cq_entries
    mov [g_lm_ur_cq_entries], ecx

    mov r13d, [rsp + 0x40]          ; sq_off.array
    shl eax, 2
    add r13, rax
    mov eax, [rsp + 0x64]           ; cq_off.cqes
    shl rcx, 4
    add rax, rcx
    test dword [rsp + 0x14], 1      ; IORING_FEAT_SINGLE_MMAP
    jz .dual_sz
    cmp rax, r13
    cmova r13, rax
.dual_sz:
    mov eax, WS_SYS_mmap
    xor edi, edi
    mov rsi, r13
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_SHARED | WS_MAP_POPULATE
    mov r8d, r12d
    mov r9, IORING_OFF_SQ_RING
    syscall
    cmp rax, -4095
    jae .close_fail
    mov [g_lm_ur_sq_ring], rax
    mov rcx, rax

    mov eax, [rsp + 0x28]
    lea rdx, [rcx + rax]
    mov [g_lm_ur_sq_head], rdx
    mov eax, [rsp + 0x2C]
    lea rdx, [rcx + rax]
    mov [g_lm_ur_sq_tail], rdx
    mov eax, [rsp + 0x30]
    mov edx, [rcx + rax]
    mov [g_lm_ur_sq_mask], edx
    mov eax, [rsp + 0x40]
    lea rdx, [rcx + rax]
    mov [g_lm_ur_sq_array], rdx

    test dword [rsp + 0x14], 1
    jnz .cq_shared
    mov eax, [rsp + 0x64]
    mov r8d, [rsp + 0x04]
    shl r8, 4
    add rax, r8
    mov rsi, rax
    mov eax, WS_SYS_mmap
    xor edi, edi
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_SHARED | WS_MAP_POPULATE
    mov r8d, r12d
    mov r9, IORING_OFF_CQ_RING
    syscall
    cmp rax, -4095
    jae .close_fail
    mov [g_lm_ur_cq_ring], rax
    mov rcx, rax
    jmp .cq_ptrs
.cq_shared:
    mov qword [g_lm_ur_cq_ring], 0
    mov rcx, [g_lm_ur_sq_ring]

.cq_ptrs:
    mov eax, [rsp + 0x50]
    lea rdx, [rcx + rax]
    mov [g_lm_ur_cq_head], rdx
    mov eax, [rsp + 0x54]
    lea rdx, [rcx + rax]
    mov [g_lm_ur_cq_tail], rdx
    mov eax, [rsp + 0x58]
    mov edx, [rcx + rax]
    mov [g_lm_ur_cq_mask], edx
    mov eax, [rsp + 0x64]
    lea rdx, [rcx + rax]
    mov [g_lm_ur_cqes], rdx

    mov esi, [g_lm_ur_sq_entries]
    shl rsi, 6
    mov eax, WS_SYS_mmap
    xor edi, edi
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_SHARED | WS_MAP_POPULATE
    mov r8d, r12d
    mov r9, IORING_OFF_SQES
    syscall
    cmp rax, -4095
    jae .close_fail
    mov [g_lm_ur_sqes], rax

    xor eax, eax
    add rsp, 128
    pop r13
    pop r12
    pop rbx
    ret

.close_fail:
    mov eax, WS_SYS_close
    mov edi, r12d
    syscall
.fail:
    mov dword [g_lm_ur_fd], -1
    mov eax, -1
    add rsp, 128
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: lm_setup_buffers(ctx [rdi], N [esi]) -> eax (0 ok, <0 err)
; Lazily allocates constant-size wave MoE scratch, double-buffered 2x8
; Transient Prefill Slab (+ io_uring), and prompt-length Layer-Major arenas.
; ============================================================================
lm_setup_buffers:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24
    mov rbx, rdi                    ; ctx
    mov r12d, esi                   ; N

    ; Ensure sub-chunk attention/engram arena (cap >= 256) + 512-entry work GTT + 16-slot indexer
    mov rdi, rbx
    mov esi, LM_SUB_B
    call pf_setup_buffers
    test eax, eax
    js .ret

    ; 1. Constant-size compact wave MoE scratch (116 MiB GPU + 128 KiB GTT)
    cmp dword [g_lm_wave_ready], 0
    jne .wave_ok

    ; moe_mid[4096, 2304] (37,748,736 B) + dn_tmp[4096, 5120] (83,886,080 B) = 121,634,816 B
    mov r13, LM_WAVE_MAX_ASSIGN * (DSV41_MOE_INTER + DSV41_HIDDEN) * 4
    add r13, PF_ALIGN_4K - 1
    and r13, -PF_ALIGN_4K
    mov rdi, r13
    mov esi, KFD_ALLOC_VRAM
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .wm_alloc
    mov esi, KFD_ALLOC_GTT_CACHED
.wm_alloc:
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13
    mov [g_lm_moe_mid_va], rax
    add rax, LM_WAVE_MAX_ASSIGN * DSV41_MOE_INTER * 4
    mov [g_lm_dn_tmp_va], rax

    ; Wave GTT tables (128 KiB coherent): tok_list, w, tok_id, tok_off, src_row
    mov rdi, 131072
    mov rsi, KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [g_lm_w_gtt_va], rax
    add qword [rbx + Dsv41Ctx.ctx_gpu_bytes], 131072
    mov [g_lm_w_tok_list_va], rax
    add rax, LM_WAVE_MAX_ASSIGN * 4
    mov [g_lm_w_w_va], rax
    add rax, LM_WAVE_MAX_ASSIGN * 4
    mov [g_lm_w_tok_id_va], rax
    add rax, LM_WAVE_MAX_ASSIGN * 4
    mov [g_lm_w_tok_off_va], rax
    add rax, (LM_WAVE_MAX_ASSIGN + 64) * 4
    mov [g_lm_w_src_row_va], rax
    mov dword [g_lm_wave_ready], 1

.wave_ok:
    ; 2. Constant-size double-buffered Transient Prefill Slab (2x8 discrete / 2x16 unified) + io_uring
    cmp dword [g_lm_slab_ready], 0
    jne .slab_ok

    mov eax, LM_SLAB_HALF_DISC
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .sh_ok
    mov eax, LM_SLAB_HALF_UNI
.sh_ok:
    mov [g_lm_slab_half], eax

    mov r13, [rbx + Dsv41Ctx.weights + Dsv41Weights.slot_bytes]
    test r13, r13
    jnz .st_ok
    mov r13, 10485760               ; fallback 10 MiB
.st_ok:
    add r13, PF_ALIGN_4K - 1
    and r13, -PF_ALIGN_4K
    mov [g_lm_slab_stride], r13

    mov eax, [g_lm_slab_half]
    shl eax, 1                      ; total_slots = 2 * slab_half
    mov r14, r13
    imul r14, rax
    mov rdi, r14
    mov esi, KFD_ALLOC_GTT_CACHED
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [g_lm_slab_gpu_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r14

    ; If O_DIRECT bounce mode (VM_PFNMAP discrete GPU), allocate matching MAP_ANONYMOUS slab
    mov qword [g_lm_slab_bounce_va], 0
    mov qword [g_lm_slab_bounce_sz], 0
    cmp dword [rbx + Dsv41Ctx.weights + Dsv41Weights.odirect_active], 2
    jne .slab_ur
    xor edi, edi
    mov rsi, r14
    mov edx, PF_PROT_RW
    mov r10d, PF_MAP_PRIV_ANON
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err_mmap
    mov [g_lm_slab_bounce_va], rax
    mov [g_lm_slab_bounce_sz], r14

.slab_ur:
    call lm_uring_init
    mov dword [g_lm_slab_ready], 1

.slab_ok:
    ; 3. Prompt-length arenas (reused if N <= g_lm_cap)
    cmp r12d, [g_lm_cap]
    jbe .ok

    ; cap = align256(N)
    mov r14d, r12d
    add r14d, 255
    and r14d, ~255                  ; r14 = cap

    ; Per-token GPU bytes: x_hc(81920) + cpre_a(16) + cpre_b(16) + h_norm(20480)
    ;                    + hc_post(16) + hc_comb(64) + moe_out(20480)
    ;                    + topk_idx(2048) = 125040 -> pad 125440
    ;                    + cand_blocks(8192) ONLY if cap > 16384
    mov r13, r14
    imul r13, r13, 125440
    cmp r14d, 16384
    jbe .gpu_sz_ok
    mov rax, r14
    shl rax, 13                     ; cap * 8192
    add r13, rax
.gpu_sz_ok:
    add r13, PF_ALIGN_4K - 1
    and r13, -PF_ALIGN_4K
    mov rdi, r13
    mov esi, KFD_ALLOC_VRAM
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .gpu_alloc
    mov esi, KFD_ALLOC_GTT_CACHED
.gpu_alloc:
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [g_lm_gpu_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    %macro SLICE_LM 2
        mov [%1], rax
        mov rcx, r14
        imul rcx, rcx, (%2)
        add rcx, 255
        and rcx, -256
        add rax, rcx
    %endmacro
    SLICE_LM g_lm_x_hc_va,      81920
    SLICE_LM g_lm_cpre_a_va,    16
    SLICE_LM g_lm_cpre_b_va,    16
    SLICE_LM g_lm_h_norm_va,    20480
    SLICE_LM g_lm_hc_post_va,   16
    SLICE_LM g_lm_hc_comb_va,   64
    SLICE_LM g_lm_moe_out_va,   20480
    SLICE_LM g_lm_topk_idx_va,  2048
    mov qword [g_lm_cand_blocks_va], 0
    cmp r14d, 16384
    jbe .gtt_alloc
    SLICE_LM g_lm_cand_blocks_va, 8192

.gtt_alloc:
    ; Prompt-length coherent GTT: tok_ids(4) + topk_ids(24) + topk_w(24) = 52 -> 64 B/tok
    mov r13, r14
    shl r13, 6
    add r13, PF_ALIGN_4K - 1
    and r13, -PF_ALIGN_4K
    mov rdi, r13
    mov rsi, KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [g_lm_gtt_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13
    SLICE_LM g_lm_tok_ids_va,   4
    SLICE_LM g_lm_topk_ids_va,  24
    SLICE_LM g_lm_topk_w_va,    24

    ; Prompt-length host scratch mmap: engram_rows(192) + flat_tok(24) + flat_w(24)
    ;                                + tok_cnt(4) + tok_pos(4) + cand_active(1) -> 288 B/tok
    mov r13, r14
    imul r13, r13, 288
    add r13, PF_ALIGN_4K - 1
    and r13, -PF_ALIGN_4K
    xor edi, edi
    mov rsi, r13
    mov edx, PF_PROT_RW
    mov r10d, PF_MAP_PRIV_ANON
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err_mmap
    mov [g_lm_host_va], rax
    mov [g_lm_host_sz], r13
    SLICE_LM g_lm_engram_rows,  192
    SLICE_LM g_lm_flat_tok,     24
    SLICE_LM g_lm_flat_w,       24
    SLICE_LM g_lm_tok_cnt,      4
    SLICE_LM g_lm_tok_pos,      4
    SLICE_LM g_lm_cand_active,  1

    mov [g_lm_cap], r14d

.ok:
    xor eax, eax
    jmp .ret
.err_kfd:
    mov eax, DSV41_ENG_ERR_KFD
    jmp .ret
.err_mmap:
    mov eax, DSV41_ENG_ERR_MMAP
.ret:
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: lm_slab_submit(ctx [rdi], half [esi], const u32 *rec_ids [rdx],
;                          u32 n_exp [ecx]) -> eax (0 ok, -1 err)
; Submits async io_uring (or pread64 fallback) reads for up to 8 cold experts
; into Transient Prefill Slab half (0 or 1). Zero Pool A/B eviction!
; ============================================================================
lm_slab_submit:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 56
    ; [0]=half, [4]=n_exp, [8]=rec_ids, [16]=i, [24]=desc, [32]=io_dst_base, [40]=fd, [48]=seg_idx
    mov rbx, rdi                    ; ctx
    mov [rsp + 0], esi              ; half (0 or 1)
    mov [rsp + 4], ecx              ; n_exp (1..8)
    mov [rsp + 8], rdx              ; rec_ids

    mov eax, esi
    mov [g_lm_slab_half_cnt + rax*4], ecx
    mov dword [g_lm_slab_half_inflight + rax*4], 0
    mov qword [rsp + 16], 0         ; i = 0

.exp_lp:
    mov r12, [rsp + 16]
    cmp r12d, [rsp + 4]
    jae .flush_ur

    ; slot = half * g_lm_slab_half + i
    mov r13d, [rsp + 0]
    imul r13d, [g_lm_slab_half]
    add r13d, r12d                  ; slot (0..2*slab_half-1)

    mov rax, [g_lm_slab_stride]
    imul rax, r13
    mov rcx, [g_lm_slab_gpu_va]
    add rcx, rax
    mov [g_lm_slab_half_vas + r13*8], rcx
    mov rdx, [g_lm_slab_bounce_va]
    test rdx, rdx
    jz .dst_ok
    lea rcx, [rdx + rax]            ; bounce dst
.dst_ok:
    mov [rsp + 32], rcx             ; io_dst_base

    ; Resolve rec_id -> bucket, local_id, WsRecDesc*, fd
    mov rax, [rsp + 8]
    mov r14d, [rax + r12*4]         ; global rec_id = L * 384 + e
    movzx r8d, byte [rbx + Dsv41Ctx.weights + Dsv41Weights.rec_bucket + r14]
    cmp r8d, DSV41_N_BUCKETS
    jae .err
    movzx r9d, word [rbx + Dsv41Ctx.weights + Dsv41Weights.rec_local_id + r14*2]
    imul r8, r8, WsEngine_size
    lea r10, [rbx + Dsv41Ctx.weights + Dsv41Weights.ws_buckets + r8]
    mov r11, [r10 + WsEngine.descs]
    shl r9, 6
    lea r11, [r11 + r9]             ; WsRecDesc*
    mov [rsp + 24], r11

    ; L = rec_id / 384 -> fd = layer_fds[L]
    mov eax, r14d
    xor edx, edx
    mov ecx, DSV41_N_EXPERTS
    div ecx                         ; eax = L
    mov edi, [rbx + Dsv41Ctx.weights + Dsv41Weights.layer_fds + rax*4]
    test edi, edi
    js .err
    mov [rsp + 40], edi             ; fd

    mov dword [g_lm_slab_half_bytes + r13*4], 0
    mov qword [rsp + 48], 0         ; seg = 0..2

.seg_lp:
    mov rcx, [rsp + 48]
    cmp ecx, 3
    jae .exp_nx
    mov r11, [rsp + 24]
    mov r15d, [r11 + WsRecDesc.seg_len + rcx*4]
    test r15d, r15d
    jz .seg_nx

    mov eax, [r11 + WsRecDesc.seg_dst_off + rcx*4]
    lea edx, [eax + r15d]
    cmp edx, [g_lm_slab_half_bytes + r13*4]
    jbe .mb_ok
    mov [g_lm_slab_half_bytes + r13*4], edx
.mb_ok:
    ; dst_ptr = io_dst_base + seg_dst_off
    mov r14, [rsp + 32]
    add r14, rax                    ; dst_ptr
    mov rbp, [r11 + WsRecDesc.seg_off + rcx*8] ; file_off

    ; Update aggregate SSD telemetry on bucket 0
    inc qword [rbx + Dsv41Ctx.weights + Dsv41Weights.ws_buckets + 0*WsEngine_size + WsEngine.stats + WsStats.ssd_reads]
    mov eax, r15d
    add [rbx + Dsv41Ctx.weights + Dsv41Weights.ws_buckets + 0*WsEngine_size + WsEngine.stats + WsStats.ssd_bytes], rax

    ; Queue io_uring SQE if ring active & 4 KiB-aligned (when O_DIRECT active)
    cmp dword [g_lm_ur_fd], 0
    jl .do_pread
    cmp dword [rbx + Dsv41Ctx.weights + Dsv41Weights.odirect_active], 0
    je .do_sqe
    mov rax, rbp
    or rax, r14
    mov edx, r15d
    or rax, rdx
    test rax, WS_PAGE_MASK
    jnz .do_pread

.do_sqe:
    mov r9, [g_lm_ur_sq_tail]
    mov eax, [r9]
    mov ecx, [g_lm_ur_sq_mask]
    and ecx, eax                    ; idx = tail & sq_mask
    mov r10, [g_lm_ur_sqes]
    mov edx, ecx
    shl rdx, 6
    lea r11, [r10 + rdx]

    xor r8d, r8d
    mov [r11 + 0x00], r8
    mov [r11 + 0x08], r8
    mov [r11 + 0x10], r8
    mov [r11 + 0x18], r8
    mov [r11 + 0x20], r8
    mov [r11 + 0x28], r8
    mov [r11 + 0x30], r8
    mov [r11 + 0x38], r8

    mov byte [r11 + 0x00], IORING_OP_READ
    mov edx, [rsp + 40]
    mov [r11 + 0x04], edx           ; fd
    mov [r11 + 0x08], rbp           ; file_off
    mov [r11 + 0x10], r14           ; addr
    mov [r11 + 0x18], r15d          ; len
    mov r8d, [rsp + 0]              ; user_data = half (0 or 1)
    mov [r11 + 0x20], r8

    mov r10, [g_lm_ur_sq_array]
    mov [r10 + rcx*4], ecx
    sfence
    inc eax
    mov [r9], eax
    inc dword [g_lm_ur_pending_sq]
    inc dword [g_lm_slab_half_inflight + r8*4]
    jmp .seg_nx

.do_pread:
    xor r8d, r8d                    ; done = 0
.pr_lp:
    cmp r8d, r15d
    jae .seg_nx
    mov eax, WS_SYS_pread64
    mov edi, [rsp + 40]
    lea rsi, [r14 + r8]
    mov edx, r15d
    sub edx, r8d
    lea r10, [rbp + r8]
    syscall
    cmp rax, -4
    je .pr_lp
    test rax, rax
    jle .err
    add r8, rax
    jmp .pr_lp

.seg_nx:
    inc qword [rsp + 48]
    jmp .seg_lp

.exp_nx:
    inc qword [rsp + 16]
    jmp .exp_lp

.flush_ur:
    mov esi, [g_lm_ur_pending_sq]
    test esi, esi
    jz .ok
    mov edi, [g_lm_ur_fd]
    xor edx, edx
    xor r10d, r10d
    xor r8d, r8d
    xor r9d, r9d
    mov eax, WS_SYS_io_uring_enter
    syscall
    test rax, rax
    js .err
    mov dword [g_lm_ur_pending_sq], 0

.ok:
    xor eax, eax
    jmp .ret
.err:
    mov eax, -1
.ret:
    add rsp, 56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: lm_slab_wait(ctx [rdi], half [esi]) -> eax (0 ok, -1 err)
; Reaps all io_uring CQEs for slab half and (in discrete O_DIRECT bounce mode)
; copies each loaded expert from anonymous bounce RAM into GPU GTT slab.
; ============================================================================
lm_slab_wait:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi
    mov r12d, esi                   ; half (0 or 1)
    xor r15d, r15d                  ; io_err = 0

.wait_lp:
    ; Drain available CQEs
    cmp dword [g_lm_ur_fd], 0
    jl .wait_done
    mov r8, [g_lm_ur_cq_head]
    mov r9, [g_lm_ur_cq_tail]
    mov r13d, [r8]
    mov r14d, [r9]
    lfence
.cq_lp:
    cmp r13d, r14d
    je .cq_commit
    mov eax, r13d
    and eax, [g_lm_ur_cq_mask]
    shl rax, 4
    mov r10, [g_lm_ur_cqes]
    mov ecx, [r10 + rax + 0x00]     ; user_data = half
    and ecx, 1
    mov edx, [r10 + rax + 0x08]     ; res
    test edx, edx
    jns .cq_ok
    mov r15d, -1
.cq_ok:
    dec dword [g_lm_slab_half_inflight + rcx*4]
    inc r13d
    jmp .cq_lp
.cq_commit:
    mov r8, [g_lm_ur_cq_head]
    mov [r8], r13d

    cmp dword [g_lm_slab_half_inflight + r12*4], 0
    je .wait_done

    mov edi, [g_lm_ur_fd]
    xor esi, esi
    mov edx, 1
    mov r10d, IORING_ENTER_GETEVENTS
    xor r8d, r8d
    xor r9d, r9d
    mov eax, WS_SYS_io_uring_enter
    syscall
    cmp rax, -4
    je .wait_lp
    test rax, rax
    js .err
    jmp .wait_lp

.wait_done:
    test r15d, r15d
    js .err

    ; If discrete O_DIRECT bounce mode, copy half's slots from anon bounce -> GPU GTT
    cmp qword [g_lm_slab_bounce_va], 0
    je .done_ok
    mov r13d, [g_lm_slab_half_cnt + r12*4]
    xor r14d, r14d                  ; i = 0..cnt-1
.cp_lp:
    cmp r14d, r13d
    jae .done_ok
    mov eax, r12d
    imul eax, [g_lm_slab_half]
    add eax, r14d                   ; slot
    mov ecx, [g_lm_slab_half_bytes + rax*4]
    test ecx, ecx
    jz .cp_nx
    mov rdx, [g_lm_slab_stride]
    imul rdx, rax
    mov rsi, [g_lm_slab_bounce_va]
    add rsi, rdx
    mov rdi, [g_lm_slab_gpu_va]
    add rdi, rdx
    cld
    mov r8d, ecx
    shr ecx, 3
    rep movsq
    mov ecx, r8d
    and ecx, 7
    rep movsb
.cp_nx:
    inc r14d
    jmp .cp_lp

.done_ok:
    sfence
    xor eax, eax
    jmp .ret
.err:
    mov eax, -1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: lm_pack_stream(Dsv41Layer *layer [rdi], const u8 *grp_ptr [rsi],
;                          const u32 *u_arr [rdx], const u64 *va_arr [rcx],
;                          u32 stream_cnt [r8d], u32 *state [r9]) -> eax (1 done, 0 more)
;   state[0]=cur_i, state[1]=cur_rem, state[2]=cur_off,
;   state[3]=wave_assign, state[4]=w_cnt
; Packs as many <=64-token chunks as fit into LM_WAVE_MAX_ASSIGN & PF_MAX_WORK_ITEMS.
; ============================================================================
lm_pack_stream:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40
    ; [0]=layer, [8]=grp_ptr, [16]=u_arr, [24]=va_arr, [32]=stream_cnt
    mov [rsp + 0], rdi
    mov [rsp + 8], rsi
    mov [rsp + 16], rdx
    mov [rsp + 24], rcx
    mov [rsp + 32], r8d
    mov rbx, r9                     ; state ptr

.lp:
    mov r12d, [rbx + 0]             ; cur_i
    cmp r12d, [rsp + 32]
    jae .stream_done
    mov ebp, [rbx + 16]             ; w_cnt
    cmp ebp, PF_MAX_WORK_ITEMS
    jae .more
    mov r14d, LM_WAVE_MAX_ASSIGN
    sub r14d, [rbx + 12]            ; rem_space
    jbe .more

    mov eax, [rbx + 4]              ; cur_rem
    test eax, eax
    jnz .have_rem
    inc r12d
    mov [rbx + 0], r12d
    cmp r12d, [rsp + 32]
    jae .stream_done
    mov rax, [rsp + 16]
    mov edx, [rax + r12*4]
    mov eax, [g_dedup_cnt + rdx*4]
    mov [rbx + 4], eax
    mov ecx, [g_dedup_off + rdx*4]
    mov [rbx + 8], ecx
    test eax, eax
    jz .lp

.have_rem:
    mov r15d, eax
    cmp r15d, 64
    jbe .c1
    mov r15d, 64
.c1:
    cmp r15d, r14d
    jbe .c2
    mov r15d, r14d
.c2:
    mov r8d, [rbx + 8]              ; cur_off
    mov r9d, [rbx + 12]             ; wave_assign

    mov rsi, [g_lm_flat_tok]
    lea rsi, [rsi + r8*4]
    mov rdi, [g_lm_w_tok_list_va]
    lea rdi, [rdi + r9*4]
    mov ecx, r15d
    cld
    rep movsd

    mov rsi, [g_lm_flat_w]
    lea rsi, [rsi + r8*4]
    mov rdi, [g_lm_w_w_va]
    lea rdi, [rdi + r9*4]
    mov ecx, r15d
    rep movsd

    mov rax, [rsp + 16]
    mov edx, [rax + r12*4]          ; u
    mov r8d, [g_dedup_e + rdx*4]    ; expert e (0..383)
    mov r13, [rsp + 8]
    movzx r9d, byte [r13 + r8]      ; rate group idx
    shl r9, 8
    mov r10, [rsp + 0]
    lea r10, [r10 + Dsv41Layer.rate_groups + r9]
    movzx esi, word [r10 + Dsv41RateGroup.expert_start]
    sub r8d, esi                    ; e_loc

    mov rax, [rsp + 24]
    mov r11, [rax + r12*8]          ; live_va

    mov rdx, [g_work_gtt + PfWorkGtt.uniq_cnt_va]
    mov [rdx + rbp*4], r15d
    mov rdx, [g_work_gtt + PfWorkGtt.uniq_off_va]
    mov eax, [rbx + 12]
    mov [rdx + rbp*4], eax

    mov rdx, [g_work_gtt + PfWorkGtt.gate_ptrs_va]
    mov [rdx + rbp*8], r11
    movzx eax, word [r10 + Dsv41RateGroup.n_gate]
    mov rdx, [g_work_gtt + PfWorkGtt.gate_n_va]
    mov [rdx + rbp*4], eax
    imul rax, rax, DSV41_TRELLIS_BYTES_PER_N
    add r11, rax

    mov rdx, [g_work_gtt + PfWorkGtt.up_ptrs_va]
    mov [rdx + rbp*8], r11
    movzx eax, word [r10 + Dsv41RateGroup.n_up]
    mov rdx, [g_work_gtt + PfWorkGtt.up_n_va]
    mov [rdx + rbp*4], eax
    imul rax, rax, DSV41_TRELLIS_BYTES_PER_N
    add r11, rax

    mov rdx, [g_work_gtt + PfWorkGtt.dn_ptrs_va]
    mov [rdx + rbp*8], r11
    movzx eax, word [r10 + Dsv41RateGroup.n_dn]
    mov rdx, [g_work_gtt + PfWorkGtt.dn_n_va]
    mov [rdx + rbp*4], eax

    imul rax, r8, DSV41_SUH_GATE_BYTES
    imul r9,  r8, DSV41_SVH_GATE_BYTES

    mov r11, [r10 + Dsv41RateGroup.gate_suh_va]
    add r11, rax
    mov rdx, [g_work_gtt + PfWorkGtt.gate_suh_ptrs_va]
    mov [rdx + rbp*8], r11
    mov r11, [r10 + Dsv41RateGroup.gate_svh_va]
    add r11, r9
    mov rdx, [g_work_gtt + PfWorkGtt.gate_svh_ptrs_va]
    mov [rdx + rbp*8], r11

    mov r11, [r10 + Dsv41RateGroup.up_suh_va]
    add r11, rax
    mov rdx, [g_work_gtt + PfWorkGtt.up_suh_ptrs_va]
    mov [rdx + rbp*8], r11
    mov r11, [r10 + Dsv41RateGroup.up_svh_va]
    add r11, r9
    mov rdx, [g_work_gtt + PfWorkGtt.up_svh_ptrs_va]
    mov [rdx + rbp*8], r11

    mov r11, [r10 + Dsv41RateGroup.dn_suh_va]
    add r11, r9
    mov rdx, [g_work_gtt + PfWorkGtt.dn_suh_ptrs_va]
    mov [rdx + rbp*8], r11
    mov r11, [r10 + Dsv41RateGroup.dn_svh_va]
    add r11, rax
    mov rdx, [g_work_gtt + PfWorkGtt.dn_svh_ptrs_va]
    mov [rdx + rbp*8], r11

    sub [rbx + 4], r15d
    add [rbx + 8], r15d
    add [rbx + 12], r15d
    inc dword [rbx + 16]
    jmp .lp

.more:
    ; Check if cur_rem == 0 AND cur_i + 1 >= stream_cnt (exact end on wave boundary)
    cmp dword [rbx + 4], 0
    jne .ret_zero
    mov eax, [rbx + 0]
    inc eax
    cmp eax, [rsp + 32]
    jb .ret_zero
    mov [rbx + 0], eax
.stream_done:
    mov eax, 1
    jmp .ret
.ret_zero:
    xor eax, eax
.ret:
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: lm_run_interleaved_moe(ctx [rdi], Dsv41Layer *layer [rsi],
;                                  u32 L [edx], u32 n_hit [ecx], u32 n_miss [r8d]) -> eax
; Executes all resident hits and cold SSD misses in combined 4096-assignment
; compact waves, double-buffering the Transient Prefill Slab so NVMe DMA and
; discrete bounce copies overlap 100% behind full GPU waves!
; ============================================================================
lm_run_interleaved_moe:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 136
    ; Stack layout:
    ;   [0]=layer, [8]=grp_ptr, [16]=n_hit, [20]=n_miss, [24]=miss_sub
    ;   [28]=rdy_half (-1 or 0/1), [32]=rdy_pos, [36]=rdy_cnt, [40]=rdy_done
    ;   [44]=inf_half (-1 or 0/1), [48]=inf_pos, [52]=inf_cnt, [56]=promoted
    ;   [60]=wave_bar, [64]=n_act
    ;   [72..91]=hit_state[5]  (cur_i, cur_rem, cur_off, wave_assign, w_cnt)
    ;   [96..115]=rdy_state[5] (cur_i, cur_rem, cur_off, wave_assign, w_cnt)
    mov rbx, rdi                    ; ctx
    mov [rsp + 0], rsi              ; layer
    mov [rsp + 16], ecx             ; n_hit
    mov [rsp + 20], r8d             ; n_miss
    mov dword [rsp + 24], 0         ; miss_sub = 0
    mov dword [rsp + 28], -1        ; rdy_half = -1
    mov dword [rsp + 32], 0
    mov dword [rsp + 36], 0
    mov dword [rsp + 44], -1        ; inf_half = -1
    mov dword [rsp + 48], 0
    mov dword [rsp + 52], 0

    mov eax, edx                    ; L
    imul eax, eax, DSV41_N_EXPERTS
    add rax, [rbx + Dsv41Ctx.expert_grp_tbl]
    mov [rsp + 8], rax              ; grp_ptr

    ; Init hit_state
    mov dword [rsp + 72], 0         ; hit cur_i = 0
    mov dword [rsp + 76], 0         ; hit cur_rem = 0
    mov dword [rsp + 80], 0         ; hit cur_off = 0
    test ecx, ecx
    jz .init_miss0
    mov edx, [g_hm_hit_u]
    mov eax, [g_dedup_cnt + rdx*4]
    mov [rsp + 76], eax
    mov eax, [g_dedup_off + rdx*4]
    mov [rsp + 80], eax

.init_miss0:
    mov ecx, [rsp + 20]             ; n_miss
    test ecx, ecx
    jz .main_lp
    cmp ecx, [g_lm_slab_half]
    jbe .m0_c
    mov ecx, [g_lm_slab_half]
.m0_c:
    mov [rsp + 24], ecx             ; miss_sub = cnt0
    mov dword [rsp + 44], 0         ; inf_half = 0
    mov dword [rsp + 48], 0         ; inf_pos = 0
    mov [rsp + 52], ecx             ; inf_cnt = cnt0
    mov rdi, rbx
    xor esi, esi                    ; half = 0
    lea rdx, [g_hm_miss_rec]
    call lm_slab_submit
    test eax, eax
    js .err

.main_lp:
    ; Done iff rdy_half < 0 && hit_i >= n_hit && inf_half < 0
    cmp dword [rsp + 28], 0
    jge .have_work
    mov eax, [rsp + 72]
    cmp eax, [rsp + 16]
    jb .have_work
    cmp dword [rsp + 44], 0
    jl .done_ok

    ; Only in-flight slab remains: wait & promote inf -> rdy now
    mov rdi, rbx
    mov esi, [rsp + 44]
    call lm_slab_wait
    test eax, eax
    js .err
    mov eax, [rsp + 44]
    mov [rsp + 28], eax             ; rdy_half = inf_half
    mov eax, [rsp + 48]
    mov [rsp + 32], eax             ; rdy_pos = inf_pos
    mov ecx, [rsp + 52]
    mov [rsp + 36], ecx             ; rdy_cnt = inf_cnt
    mov dword [rsp + 44], -1        ; inf_half = -1
    mov dword [rsp + 96], 0         ; rdy cur_i = 0
    mov edx, [g_hm_miss_u + rax*4]
    mov eax, [g_dedup_cnt + rdx*4]
    mov [rsp + 100], eax
    mov eax, [g_dedup_off + rdx*4]
    mov [rsp + 104], eax

.have_work:
    mov dword [rsp + 84], 0         ; shared wave_assign = 0
    mov dword [rsp + 88], 0         ; shared w_cnt = 0
    mov dword [rsp + 60], 1         ; wave_bar = 1 (BAR)
    mov dword [rsp + 40], 1         ; rdy_done = 1 if no rdy

    ; 1. Pack ready slab experts first (if rdy_half >= 0)
    mov eax, [rsp + 28]
    test eax, eax
    js .pack_hits
    mov dword [rsp + 60], 3         ; slab weights -> GL2_ONLY barrier=3
    mov dword [rsp + 108], 0        ; rdy_state.wave_assign = 0
    mov dword [rsp + 112], 0        ; rdy_state.w_cnt = 0

    mov rdi, [rsp + 0]              ; layer
    mov rsi, [rsp + 8]              ; grp_ptr
    mov edx, [rsp + 32]             ; rdy_pos
    lea rdx, [g_hm_miss_u + rdx*4]
    imul eax, [g_lm_slab_half]
    lea rcx, [g_lm_slab_half_vas + rax*8]
    mov r8d, [rsp + 36]             ; rdy_cnt
    lea r9, [rsp + 96]              ; rdy_state
    call lm_pack_stream
    mov [rsp + 40], eax             ; rdy_done (1=finished, 0=more left)
    mov eax, [rsp + 108]
    mov [rsp + 84], eax             ; carry wave_assign -> hit_state
    mov eax, [rsp + 112]
    mov [rsp + 88], eax             ; carry w_cnt -> hit_state

.pack_hits:
    ; 2. Fill remaining room in this 4096-assignment wave from resident hits!
    mov eax, [rsp + 72]
    cmp eax, [rsp + 16]
    jae .build_csr
    mov rdi, [rsp + 0]
    mov rsi, [rsp + 8]
    lea rdx, [g_hm_hit_u]
    lea rcx, [g_hm_hit_vas]
    mov r8d, [rsp + 16]
    lea r9, [rsp + 72]              ; hit_state
    call lm_pack_stream

.build_csr:
    mov r13d, [rsp + 88]            ; w_cnt
    test r13d, r13d
    jz .done_ok
    mov r14d, [rsp + 84]            ; wave_assign

    ; Active-token CSR (Pass A/B/C) in O(wave_assign)
    mov r8, [g_lm_w_tok_list_va]
    mov r9, [g_lm_tok_cnt]
    mov r10, [g_lm_w_tok_id_va]
    xor r11d, r11d
    xor ecx, ecx
.csr_a:
    cmp ecx, r14d
    jae .csr_b_init
    mov eax, [r8 + rcx*4]
    mov edx, [r9 + rax*4]
    test edx, edx
    jnz .csr_a_inc
    mov [r10 + r11*4], eax
    inc r11d
.csr_a_inc:
    inc edx
    mov [r9 + rax*4], edx
    inc ecx
    jmp .csr_a

.csr_b_init:
    mov [rsp + 64], r11d            ; n_act
    mov r12, [g_lm_w_tok_off_va]
    mov r15, [g_lm_tok_pos]
    xor edx, edx
    xor ecx, ecx
.csr_b:
    cmp ecx, r11d
    jae .csr_b_end
    mov eax, [r10 + rcx*4]
    mov [r12 + rcx*4], edx
    mov [r15 + rax*4], edx
    add edx, [r9 + rax*4]
    mov dword [r9 + rax*4], 0
    inc ecx
    jmp .csr_b
.csr_b_end:
    mov [r12 + r11*4], edx

    mov r12, [g_lm_w_src_row_va]
    xor ecx, ecx
.csr_c:
    cmp ecx, r14d
    jae .disp_gpu
    mov eax, [r8 + rcx*4]
    mov edx, [r15 + rax*4]
    mov [r12 + rdx*4], ecx
    inc edx
    mov [r15 + rax*4], edx
    inc ecx
    jmp .csr_c

.disp_gpu:
    sfence

    ; 3. Dispatch combined GPU wave (moe_gu + moe_dn + lm_scatter_add) + kfd_kick!
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_lm_moe_mid_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_lm_h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.gate_ptrs_va]
    mov [rax + 0x10], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.up_ptrs_va]
    mov [rax + 0x18], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.gate_suh_ptrs_va]
    mov [rax + 0x20], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.gate_svh_ptrs_va]
    mov [rax + 0x28], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.up_suh_ptrs_va]
    mov [rax + 0x30], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.up_svh_ptrs_va]
    mov [rax + 0x38], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.gate_n_va]
    mov [rax + 0x40], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.up_n_va]
    mov [rax + 0x48], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.uniq_cnt_va]
    mov [rax + 0x50], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.uniq_off_va]
    mov [rax + 0x58], rdx
    mov rdx, [g_lm_w_tok_list_va]
    mov [rax + 0x60], rdx
    mov qword [rax + 0x68], 0
    mov rdx, [rbx + Dsv41Ctx.pair1_table_va]
    mov [rax + 0x70], rdx
    mov dword [rax + 0x78], DSV41_HIDDEN
    mov dword [rax + 0x7C], DSV41_MOE_INTER
    mov dword [rax + 0x80], DSV41_TOP_K
    mov dword [rax + 0x84], STQ_TILE_ORDER_PM | STQ_MOE_FLAG_COMPACT
    mov dword [rax + 0x88], DSV41_SWIGLU_LIMIT_F32

    mov edx, [rsp + 88]
    imul edx, edx, (DSV41_MOE_INTER / 128) * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_moe_gu]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 16384
    mov r9d, [rsp + 60]
    call kfd_enqueue

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_lm_dn_tmp_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_lm_moe_mid_va]
    mov [rax + 0x08], rdx
    mov rdx, [g_lm_w_w_va]
    mov [rax + 0x10], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.dn_ptrs_va]
    mov [rax + 0x18], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.dn_suh_ptrs_va]
    mov [rax + 0x20], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.dn_svh_ptrs_va]
    mov [rax + 0x28], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.dn_n_va]
    mov [rax + 0x30], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.uniq_cnt_va]
    mov [rax + 0x38], rdx
    mov rdx, [g_work_gtt + PfWorkGtt.uniq_off_va]
    mov [rax + 0x40], rdx
    mov qword [rax + 0x48], 0
    mov qword [rax + 0x50], 0
    mov rdx, [rbx + Dsv41Ctx.pair1_table_va]
    mov [rax + 0x58], rdx
    mov dword [rax + 0x60], DSV41_MOE_INTER
    mov dword [rax + 0x64], DSV41_HIDDEN
    mov dword [rax + 0x68], DSV41_TOP_K
    mov dword [rax + 0x6C], STQ_TILE_ORDER_PM | STQ_MOE_FLAG_COMPACT

    mov edx, [rsp + 88]
    imul edx, edx, (DSV41_HIDDEN / 128) * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_moe_dn]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 16384
    mov r9d, 1
    call kfd_enqueue

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_lm_moe_out_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_lm_dn_tmp_va]
    mov [rax + 0x08], rdx
    mov rdx, [g_lm_w_tok_id_va]
    mov [rax + 0x10], rdx
    mov rdx, [g_lm_w_tok_off_va]
    mov [rax + 0x18], rdx
    mov rdx, [g_lm_w_src_row_va]
    mov [rax + 0x20], rdx
    mov ecx, [rsp + 64]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 5
    mov dword [rax + 0x60], 4

    mov edx, ecx
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    call kfd_kick

    ; 4. OVERLAP WHILE GPU CRUNCHES THIS WAVE:
    ;    4a. If no slab DMA in flight & more misses remain, submit into disjoint free_half!
    cmp dword [rsp + 44], 0
    jge .ov_wait_chk
    mov r12d, [rsp + 24]            ; miss_sub
    mov ecx, [rsp + 20]             ; n_miss
    sub ecx, r12d
    jbe .ov_wait_chk
    cmp ecx, [g_lm_slab_half]
    jbe .ov_c_ok
    mov ecx, [g_lm_slab_half]
.ov_c_ok:
    xor esi, esi                    ; free_half = 0
    mov eax, [rsp + 28]             ; rdy_half
    test eax, eax
    js .ov_fh_ok
    mov esi, eax
    xor esi, 1                      ; disjoint half!
.ov_fh_ok:
    mov [rsp + 44], esi             ; inf_half
    mov [rsp + 48], r12d            ; inf_pos
    mov [rsp + 52], ecx             ; inf_cnt
    add [rsp + 24], ecx             ; miss_sub += c
    mov rdi, rbx
    lea rdx, [g_hm_miss_rec + r12*4]
    call lm_slab_submit
    test eax, eax
    js .err

.ov_wait_chk:
    ; 4b. If inf_half in flight AND current rdy_half finished (or none), reap + bounce-copy NOW!
    mov dword [rsp + 56], 0         ; promoted = 0
    cmp dword [rsp + 44], 0
    jl .sync_wave
    cmp dword [rsp + 40], 0         ; rdy_done == 0 -> still need current rdy_half next wave
    je .sync_wave

    mov rdi, rbx
    mov esi, [rsp + 44]
    call lm_slab_wait
    test eax, eax
    js .err
    mov dword [rsp + 56], 1         ; promoted = 1

.sync_wave:
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    ; Commit slab promotion / release after GPU finished reading old rdy_half
    cmp dword [rsp + 56], 0
    je .chk_rdy_rel
    mov eax, [rsp + 44]
    mov [rsp + 28], eax             ; rdy_half = inf_half
    mov eax, [rsp + 48]
    mov [rsp + 32], eax             ; rdy_pos = inf_pos
    mov ecx, [rsp + 52]
    mov [rsp + 36], ecx             ; rdy_cnt = inf_cnt
    mov dword [rsp + 44], -1        ; inf_half = -1
    mov dword [rsp + 96], 0
    mov edx, [g_hm_miss_u + rax*4]
    mov eax, [g_dedup_cnt + rdx*4]
    mov [rsp + 100], eax
    mov eax, [g_dedup_off + rdx*4]
    mov [rsp + 104], eax
    jmp .main_lp

.chk_rdy_rel:
    cmp dword [rsp + 40], 0
    je .main_lp
    mov dword [rsp + 28], -1        ; rdy_half released
    mov dword [rsp + 36], 0
    jmp .main_lp

.done_ok:
    xor eax, eax
    jmp .ret
.err:
    mov eax, -1
.ret:
    add rsp, 136
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; i32 dsv41_prefill_layer_major(Dsv41Ctx *ctx [rdi], const u32 *tok_ids [rsi],
;                               u32 n_tok [edx], u32 want_logits [ecx])
; Full-prompt Layer-Major Prefill (0 .. n_tok - 1). Reads every routed MoE
; expert AT MOST ONCE per prompt; never promotes or evicts Pool A/B decode caches.
; ============================================================================
dsv41_prefill_layer_major:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    ; Stack frame: 0x1368 (6 pushes=48B + 8B ret + 0x1368 = 0x13A0, 16B aligned)
    sub rsp, 0x1368
    mov rbx, rdi                    ; ctx
    mov [rsp + 0x0040], rsi         ; tok_ids_host
    mov [rsp + 0x0000], edx         ; N
    mov [rsp + 0x0004], ecx         ; want_logits

    test edx, edx
    jz .err_param
    cmp edx, [rbx + Dsv41Ctx.max_seq]
    ja .err_seq

    mov rdi, rbx
    mov esi, edx
    call lm_setup_buffers
    test eax, eax
    js .ret

    mov rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.idx]
    mov [rsp + 0x0030], rax

    ; Clear g_lm_cand_active[0..N-1]
    mov rdi, [g_lm_cand_active]
    xor eax, eax
    mov ecx, [rsp + 0x0000]
    cld
    rep stosb

    ; Copy tok_ids[0..N-1] into coherent GTT g_lm_tok_ids_va
    mov rdi, [g_lm_tok_ids_va]
    mov rsi, [rsp + 0x0040]
    mov ecx, [rsp + 0x0000]
    rep movsd
    sfence

    ; Step 0a: Global Engram 4-gram hash across all N tokens (if Engram active)
    cmp dword [rbx + Dsv41Ctx.engram_active_mask], 0
    je .embed_stage

    mov r8, [rsp + 0x0040]          ; tok_ids_host
    mov r9, [rbx + Dsv41Ctx.token_map]
    mov r10, [rbx + Dsv41Ctx.hist_buf]
    xor ecx, ecx
.map_comp:
    cmp ecx, [rsp + 0x0000]
    jae .do_ehash
    mov eax, [r8 + rcx*4]
    cmp eax, DSV41_VOCAB
    jb .mc_ok
    mov eax, DSV41_ENGRAM_PAD_ID
.mc_ok:
    mov eax, [r9 + rax*4]
    mov [r10 + rcx*4], eax          ; write directly to hist_buf[0..N-1]!
    inc ecx
    jmp .map_comp

.do_ehash:
    lea rdi, [rbx + Dsv41Ctx.engram_hash]
    mov rsi, [rbx + Dsv41Ctx.hist_buf]
    xor edx, edx                    ; hist_len = 0 (full prompt from pos 0)
    mov rcx, [rbx + Dsv41Ctx.hist_buf]
    mov r8d, [rsp + 0x0000]
    mov r9, [g_lm_engram_rows]
    call engram_hash_rows

    ; Step 0b: Batched Embed in LM_SUB_B sub-chunks -> g_lm_x_hc_va, g_lm_cpre_a_va
.embed_stage:
    mov dword [rsp + 0x0010], 0     ; sub_t0 = 0
.emb_lp:
    mov r12d, [rsp + 0x0010]
    mov r13d, [rsp + 0x0000]
    sub r13d, r12d
    jbe .layers_start
    cmp r13d, LM_SUB_B
    jbe .emb_b_ok
    mov r13d, LM_SUB_B
.emb_b_ok:
    mov rdi, rbx
    mov esi, 16
    call pf_ensure_karg_room

    mov rdi, rbx
    call eng_alloc_karg
    mov r15, [rsp + 0x0030]
    mov rdx, r12
    imul rdx, rdx, 81920
    add rdx, [g_lm_x_hc_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 4
    add rdx, [g_lm_cpre_a_va]
    mov [rax + 0x08], rdx
    mov rdx, [r15 + Dsv41PackIndex.globals + Dsv41Globals.embed_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41PackIndex.globals + Dsv41Globals.embed_scales + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [r15 + Dsv41PackIndex.globals + Dsv41Globals.embed_biases + Dsv41DenseRef.gpu_va]
    mov [rax + 0x20], rdx
    mov rdx, r12
    shl rdx, 2
    add rdx, [g_lm_tok_ids_va]
    mov [rax + 0x28], rdx
    mov [rax + 0x50], r13d          ; B
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 0       ; mode = 0

    mov edx, r13d
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    add [rsp + 0x0010], r13d
    jmp .emb_lp

    ; ========================================================================
    ; Outer Layer Loop: r14d = L (0 .. n_layers - 1), r15 = &idx->layers[L]
    ; ========================================================================
.layers_start:
    xor r14d, r14d
.layer_lp:
    cmp r14d, [rbx + Dsv41Ctx.n_layers]
    jae .final_head

    mov rax, r14
    imul rax, rax, Dsv41Layer_size
    mov r12, [rsp + 0x0030]
    lea r15, [r12 + Dsv41PackIndex.layers + rax]

    ; Determine KV source index si (-1, 0..3), ratio, and RoPE freq table
    mov dword [rsp + 0x0008], -1
    mov dword [rsp + 0x000C], 0
    mov rax, [rbx + Dsv41Ctx.freqs_plain_va]
    mov [rsp + 0x0038], rax
    cmp r14d, 2
    jb .si_done
    mov rax, [rbx + Dsv41Ctx.freqs_yarn_va]
    mov [rsp + 0x0038], rax
    mov eax, [r15 + Dsv41Layer.compress_ratio]
    mov [rsp + 0x000C], eax
    cmp r14d, 8
    jb .si0
    cmp r14d, 14
    jb .si1
    cmp r14d, 20
    jb .si2
    mov dword [rsp + 0x0008], 3
    jmp .si_done
.si0:
    mov dword [rsp + 0x0008], 0
    jmp .si_done
.si1:
    mov dword [rsp + 0x0008], 1
    jmp .si_done
.si2:
    mov dword [rsp + 0x0008], 2
.si_done:

    ; ------------------------------------------------------------------------
    ; 3a. Engram Injection (L == 1 or L == 14) across all N tokens in 256-tok sub-chunks
    ; ------------------------------------------------------------------------
    cmp r14d, DSV41_ENGRAM_LAYER_0
    je .eng_m0
    cmp r14d, DSV41_ENGRAM_LAYER_1
    je .eng_m1
    jmp .dspark_cap

.eng_m0:
    test dword [rbx + Dsv41Ctx.engram_active_mask], 1
    jz .dspark_cap
    xor ebp, ebp                    ; mod = 0
    jmp .eng_sub_init
.eng_m1:
    test dword [rbx + Dsv41Ctx.engram_active_mask], 2
    jz .dspark_cap
    mov ebp, 1                      ; mod = 1

.eng_sub_init:
    call kfd_kick
    mov dword [rsp + 0x0010], 0     ; sub_t0 = 0
.eng_sub_lp:
    mov r12d, [rsp + 0x0010]
    mov r13d, [rsp + 0x0000]
    sub r13d, r12d
    jbe .dspark_cap
    cmp r13d, LM_SUB_B
    jbe .eng_b_ok
    mov r13d, LM_SUB_B
.eng_b_ok:
    mov [rsp + 0x0014], r13d        ; sub_B

    ; Sync before reusing g_pf_cur.engram_raw_* after first sub-chunk
    test r12d, r12d
    jz .eng_gather
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

.eng_gather:
    ; Gather row_ids[sub_B * 24] from g_lm_engram_rows[(t0+b)*48 + mod*24] -> g_pf_cur.engram_rows
    mov rdi, [g_pf_cur + PfBufs.engram_rows]
    mov rsi, r12
    imul rsi, rsi, 192              ; t0 * 48 * 4
    add rsi, [g_lm_engram_rows]
    test ebp, ebp
    jz .eg_off_ok
    add rsi, 24 * 4
.eg_off_ok:
    xor ecx, ecx
    mov rdx, rdi
.eg_b:
    cmp ecx, r13d
    jae .eg_rd
    mov r9, rcx
    imul r9, r9, 192
    lea r10, [rsi + r9]
    xor r11d, r11d
.eg_c:
    cmp r11d, DSV41_ENGRAM_COLS
    jae .eg_bnx
    mov eax, [r10 + r11*4]
    mov [rdx + r11*4], eax
    inc r11d
    jmp .eg_c
.eg_bnx:
    add rdx, DSV41_ENGRAM_COLS * 4
    inc ecx
    jmp .eg_b

.eg_rd:
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab0]
    test ebp, ebp
    jz .eg_tab_ok
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab1]
.eg_tab_ok:
    mov rsi, [g_pf_cur + PfBufs.engram_rows]
    mov edx, r13d
    imul edx, edx, DSV41_ENGRAM_COLS
    mov rcx, [g_pf_cur + PfBufs.engram_raw_w_va]
    mov r8,  [g_pf_cur + PfBufs.engram_raw_s_va]
    call engram_table_read_rows
    test eax, eax
    js .dspark_cap
    sfence

    mov rdi, rbx
    mov esi, 16
    call pf_ensure_karg_room

    ; MXFP8 dequant -> g_pf_cur.engram_f32_va
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.engram_f32_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.engram_raw_w_va]
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.engram_raw_s_va]
    mov [rax + 0x10], rdx
    mov [rax + 0x50], r13d
    mov dword [rax + 0x58], 6144
    mov dword [rax + 0x5C], 4
    mov dword [rax + 0x60], 0
    mov edx, r13d
    imul edx, edx, 1536
    add edx, 255
    and edx, ~255
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; WMMA engram_wkv -> g_pf_cur.engram_kv_va
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.engram_wkv]
    mov rdx, [g_pf_cur + PfBufs.engram_f32_va]
    mov rcx, [g_pf_cur + PfBufs.engram_kv_va]
    mov r8d, r13d
    mov r9d, 1
    call pf_spec1_wmma

    ; engram_apply in-place on g_lm_x_hc_va[t0 .. t0+B-1]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, r12
    imul rdx, rdx, 81920
    add rdx, [g_lm_x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.engram_kv_va]
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41Layer.engram_q_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [r15 + Dsv41Layer.engram_k_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x20], rdx
    mov [rax + 0x50], r13d
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 4
    mov dword [rax + 0x60], 1
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.engram_q_weight + Dsv41DenseRef.dtype], DSV41_DT_BF16
    jne .eg_fl_ok
    mov edx, 1
.eg_fl_ok:
    mov [rax + 0x64], edx
    mov dword [rax + 0x68], DSV41_RMS_EPS_F32
    mov edx, r13d
    shl edx, 10                     ; B * 4 * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    add [rsp + 0x0010], r13d
    jmp .eng_sub_lp

    ; ------------------------------------------------------------------------
    ; 3b. DSpark Prompt-Tail Target Capture (L in {37, 38, 39}, want_logits != 0)
    ; ------------------------------------------------------------------------
.dspark_cap:
    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .attn_sub_init
    cmp dword [rsp + 0x0004], 0
    je .attn_sub_init
    cmp r14d, 37
    jb .attn_sub_init
    cmp r14d, 39
    ja .attn_sub_init

    cmp qword [g_pf_ds_targets_va], 0
    jne .ds_cap_go
    mov rdi, 128 * 15360 * 4
    mov esi, KFD_ALLOC_VRAM
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .ds_al
    mov esi, KFD_ALLOC_GTT_CACHED
.ds_al:
    call kfd_alloc
    test rax, rax
    jz .attn_sub_init
    mov [g_pf_ds_targets_va], rax
    add qword [rbx + Dsv41Ctx.ctx_gpu_bytes], 128 * 15360 * 4

.ds_cap_go:
    mov rdi, rbx
    mov esi, 16
    call pf_ensure_karg_room

    mov r12d, [rsp + 0x0000]        ; N
    mov r13d, r12d
    cmp r13d, DSV41_SLIDING_WIN
    jbe .ds_nt_ok
    mov r13d, DSV41_SLIDING_WIN
.ds_nt_ok:
    sub r12d, r13d                  ; t0 = N - n_tail

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_ds_targets_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    imul rdx, rdx, 81920
    add rdx, [g_lm_x_hc_va]
    mov [rax + 0x08], rdx
    mov [rax + 0x40], r13d
    mov dword [rax + 0x44], DSV41_HIDDEN
    lea edx, [r14d - 37]
    mov [rax + 0x48], edx
    mov dword [rax + 0x50], 0
    mov edx, r13d
    imul edx, edx, 5 * 256
    mov rdi, [rbx + Dsv41Ctx.k_dspark_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; ------------------------------------------------------------------------
    ; 3c. Causal Attention Sublayer across all N tokens (in LM_SUB_B sub-chunks)
    ; ------------------------------------------------------------------------
.attn_sub_init:
    mov dword [rsp + 0x0010], 0     ; sub_t0 = 0
.attn_sub_lp:
    mov eax, [rsp + 0x0010]
    mov ecx, [rsp + 0x0000]
    sub ecx, eax
    jbe .ffn_pre_init
    cmp ecx, LM_SUB_B
    jbe .ab_ok
    mov ecx, LM_SUB_B
.ab_ok:
    mov [rsp + 0x0014], ecx         ; sub_B

    mov rdi, rbx
    mov esi, 96
    call pf_ensure_karg_room

    ; Compute sub-chunk max_seen and n_emit (pos0 = sub_t0, B = sub_B)
    mov dword [rsp + 0x0018], 0     ; max_seen
    mov dword [rsp + 0x001C], 0     ; n_emit
    mov ecx, [rsp + 0x000C]         ; ratio
    test ecx, ecx
    jz .a_hc_pre
    mov eax, [rsp + 0x0010]
    add eax, [rsp + 0x0014]         ; t0 + B
    cmp ecx, 2
    jne .ams_r1
    shr eax, 1
.ams_r1:
    mov [rsp + 0x0018], eax
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .a_hc_pre
    mov edx, [rsp + 0x0010]
    cmp ecx, 2
    jne .ane_r1
    shr edx, 1
.ane_r1:
    sub eax, edx
    mov [rsp + 0x001C], eax

.a_hc_pre:
    ; hc_pre (Attn): g_lm_x_hc[t0..], g_lm_cpre_a[t0..] -> g_pf_cur.h_norm, g_lm_cpre_b[t0..]
    mov rdi, rbx
    call eng_alloc_karg
    mov r12d, [rsp + 0x0010]        ; t0
    mov r13d, [rsp + 0x0014]        ; B
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 4
    add rdx, [g_lm_cpre_b_va]
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.hc_post_va]
    mov [rax + 0x10], rdx
    mov rdx, [g_pf_cur + PfBufs.hc_comb_va]
    mov [rax + 0x18], rdx
    mov rdx, r12
    imul rdx, rdx, 81920
    add rdx, [g_lm_x_hc_va]
    mov [rax + 0x20], rdx
    mov rdx, r12
    shl rdx, 4
    add rdx, [g_lm_cpre_a_va]
    mov [rax + 0x28], rdx
    mov rdx, [r15 + Dsv41Layer.hc_attn_fn + Dsv41DenseRef.gpu_va]
    mov [rax + 0x30], rdx
    mov rdx, [r15 + Dsv41Layer.hc_attn_scale + Dsv41DenseRef.gpu_va]
    mov [rax + 0x38], rdx
    mov rdx, [r15 + Dsv41Layer.hc_attn_base + Dsv41DenseRef.gpu_va]
    mov [rax + 0x40], rdx
    mov rdx, [r15 + Dsv41Layer.attn_norm + Dsv41DenseRef.gpu_va]
    mov [rax + 0x48], rdx
    mov [rax + 0x50], r13d
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 1
    mov dword [rax + 0x60], 1
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.attn_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    sete dl
    mov [rax + 0x64], edx
    mov dword [rax + 0x68], DSV41_RMS_EPS_F32
    mov dword [rax + 0x6C], DSV41_HC_EPS_F32
    lea edx, [r13d + 3]
    shr edx, 2
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 512
    mov r9d, 1
    call kfd_enqueue

    ; Attention projections: wq_a, wkv, [comp_wkv], [comp_wgate]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_a]
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov rcx, [g_pf_cur + PfBufs.qr_buf_va]
    mov r8d, [rsp + 0x0014]
    mov r9d, 4
    call pf_spec1_wmma

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wkv]
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov rcx, [g_pf_cur + PfBufs.kv_in_va]
    mov r8d, [rsp + 0x0014]
    mov r9d, (1 << 28) | (1 << 24) | 4
    call pf_spec1_wmma

    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .a_qlora_norm

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wkv]
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov rcx, [g_pf_cur + PfBufs.comp_kv_in_va]
    mov r8d, [rsp + 0x0014]
    mov r9d, (1 << 28) | (2 << 24) | 4
    call pf_spec1_wmma

    cmp dword [rsp + 0x000C], 2
    jne .a_qlora_norm
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wgate]
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov rcx, [g_pf_cur + PfBufs.comp_gate_in_va]
    mov r8d, [rsp + 0x0014]
    mov r9d, (1 << 28) | (3 << 24) | 4
    call pf_spec1_wmma

.a_qlora_norm:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.qr_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rcx, r14
    imul rcx, rcx, 5120
    add rcx, [rbx + Dsv41Ctx.q_norm_f32_va]
    mov [rax + 0x18], rcx
    mov edx, [rsp + 0x0010]
    mov [rax + 0x68], edx
    mov ecx, [rsp + 0x0014]
    mov [rax + 0x6C], ecx
    mov dword [rax + 0x78], 2
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32
    mov edx, ecx
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_b]
    mov rdx, [g_pf_cur + PfBufs.qr_buf_va]
    mov rcx, [g_pf_cur + PfBufs.q_buf_va]
    mov r8d, [rsp + 0x0014]
    mov r9d, 1
    call pf_spec1_wmma

    ; Q tail-RoPE + KV ring + optional compress (Mode 0)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.q_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.kv_in_va]
    mov [rax + 0x10], rdx
    mov rcx, r14
    shl rcx, 11
    add rcx, [rbx + Dsv41Ctx.kv_norm_f32_va]
    mov [rax + 0x18], rcx
    mov rcx, r14
    shl rcx, 19
    add rcx, [rbx + Dsv41Ctx.win_ring_va]
    mov [rax + 0x20], rcx
    mov rdx, [rsp + 0x0038]
    mov [rax + 0x28], rdx
    mov edx, [rsp + 0x0010]
    mov [rax + 0x68], edx
    mov ecx, [rsp + 0x0014]
    mov [rax + 0x6C], ecx
    mov dword [rax + 0x70], DSV41_WIN_RING_CAP
    mov dword [rax + 0x74], 0
    mov dword [rax + 0x78], 0
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32

    imul r12d, ecx, 65
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .a_m0_disp
    inc r12d
    mov ecx, [rsp + 0x000C]
    mov [rax + 0x74], ecx
    mov rdx, [g_pf_cur + PfBufs.comp_kv_in_va]
    mov [rax + 0x30], rdx
    mov rdx, [g_pf_cur + PfBufs.latent_out_va]
    mov [rax + 0x58], rdx
    mov ecx, [rsp + 0x0008]
    mov rdx, rcx
    shl rdx, 11
    add rdx, [rbx + Dsv41Ctx.comp_norm_f32_va]
    mov [rax + 0x40], rdx
    mov rdx, [rbx + Dsv41Ctx.comp_kv_va + rcx*8]
    mov [rax + 0x60], rdx
    cmp dword [rsp + 0x000C], 2
    jne .a_m0_disp
    mov rdx, [g_pf_cur + PfBufs.comp_gate_in_va]
    mov [rax + 0x38], rdx
    mov rdx, [rbx + Dsv41Ctx.pend_kv_va + rcx*8]
    mov [rax + 0x48], rdx
    mov rdx, [rbx + Dsv41Ctx.pend_gate_va + rcx*8]
    mov [rax + 0x50], rdx

.a_m0_disp:
    shl r12d, 8
    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov edx, r12d
    mov ecx, 256
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    ; Sparse Indexer (if INDEX_SOURCE & max_seen > 0)
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_INDEX_SOURCE
    jz .a_csa
    cmp dword [rsp + 0x0018], 0
    je .a_csa

    mov r8d, [rsp + 0x001C]         ; n_emit
    test r8d, r8d
    jz .a_idx_q
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.idx_wk]
    mov rdx, [g_pf_cur + PfBufs.latent_out_va]
    mov rcx, [g_pf_cur + PfBufs.idx_k_in_va]
    mov r9d, 4
    call pf_spec1_wmma

.a_idx_q:
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.idx_wq_b]
    mov rdx, [g_pf_cur + PfBufs.qr_buf_va]
    mov rcx, [g_pf_cur + PfBufs.idx_q_buf_va]
    mov r8d, [rsp + 0x0014]
    mov r9d, (1 << 24) | 2
    call pf_spec1_wmma

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.idx_w_buf_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [r15 + Dsv41Layer.idx_weights_proj + Dsv41StqLin.trellis_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x0014]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x58], DSV41_INDEX_N_HEADS
    mov dword [rax + 0x5C], 3
    mov dword [rax + 0x60], 2
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.idx_weights_proj + Dsv41StqLin.dtype], DSV41_DT_F32
    sete dl
    mov [rax + 0x64], edx
    lea edx, [ecx + 7]
    shr edx, 3
    shl edx, 10
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    xor r9d, r9d
    call kfd_enqueue

    ; k_qk_rope Mode 1 (idx_q RoPE + optional idx_k store)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.idx_q_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rsp + 0x0038]
    mov [rax + 0x28], rdx
    mov edx, [rsp + 0x0010]
    mov [rax + 0x68], edx
    mov ecx, [rsp + 0x0014]
    mov [rax + 0x6C], ecx
    mov edx, [rsp + 0x000C]
    mov [rax + 0x74], edx
    mov dword [rax + 0x78], 1
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32
    mov r12d, ecx
    shl r12d, 5
    mov edx, [rsp + 0x001C]
    test edx, edx
    jz .a_m1_disp
    add r12d, edx
    mov rdx, [g_pf_cur + PfBufs.idx_k_in_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x0008]
    mov rdx, rcx
    shl rdx, 9
    add rdx, [rbx + Dsv41Ctx.idx_k_norm_f32_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x20], rdx
.a_m1_disp:
    shl r12d, 6
    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov edx, r12d
    mov ecx, 64
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    ; 16-way parallel causal Indexer score + radix top-K across sub_B tokens
    mov dword [rsp + 0x002C], 0     ; idx_t_base = 0
.a_ib_lp:
    mov eax, [rsp + 0x002C]
    mov ecx, [rsp + 0x0014]
    sub ecx, eax
    jbe .a_csa
    cmp ecx, PF_IDX_PAR
    jbe .a_ib_ok
    mov ecx, PF_IDX_PAR
.a_ib_ok:
    mov [rsp + 0x0048], ecx

    mov rdi, rbx
    mov esi, 64
    call pf_ensure_karg_room

    mov dword [rsp + 0x004C], 1
    mov dword [rsp + 0x0050], 0
.a_pa_lp:
    mov r13d, [rsp + 0x0050]
    cmp r13d, [rsp + 0x0048]
    jae .a_pb_start
    mov r12d, [rsp + 0x002C]
    add r12d, r13d                  ; local t (0..sub_B-1)
    mov ebp, [rsp + 0x0010]
    add ebp, r12d                   ; global token g_t = sub_t0 + t

    lea eax, [ebp + 1]
    cmp dword [rsp + 0x000C], 2
    jne .a_pa_r1
    shr eax, 1
.a_pa_r1:
    mov [rsp + 0x1260 + r13*4], eax
    mov dword [rsp + 0x12A0 + r13*4], 0
    mov dword [rsp + 0x12E0 + r13*4], 0
    mov dword [rsp + 0x1320 + r13*4], 0
    test eax, eax
    jz .a_pa_nx

    test dword [r15 + Dsv41Layer.flags], DSV41_LF_CAND_SOURCE
    jnz .a_pa_l20
    mov r8, [g_lm_cand_active]
    cmp byte [r8 + rbp], 0
    jne .a_pa_gather
    jmp .a_pa_direct

.a_pa_l20:
    add eax, 7
    shr eax, 3
    mov [rsp + 0x12A0 + r13*4], eax
    cmp eax, DSV41_CAND_TOPK_BLOCKS
    jbe .a_pa_direct
    mov dword [rsp + 0x12E0 + r13*4], 1
    mov r8, [g_lm_cand_active]
    mov byte [r8 + rbp], 1

.a_pa_direct:
    mov dword [rsp + 0x1320 + r13*4], 1
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_idx_scores_stride]
    imul rdx, r13
    add rdx, [g_idx_scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 14
    add rdx, [g_pf_cur + PfBufs.idx_q_buf_va]
    mov [rax + 0x08], rdx
    mov ecx, [rsp + 0x0008]
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x10], rdx
    mov rdx, r12
    shl rdx, 7
    add rdx, [g_pf_cur + PfBufs.idx_w_buf_va]
    mov [rax + 0x18], rdx
    cmp dword [rsp + 0x12E0 + r13*4], 0
    je .a_pa_nobm
    mov rdx, [g_idx_bmax_stride]
    imul rdx, r13
    add rdx, [g_idx_bmax_va]
    mov [rax + 0x28], rdx
.a_pa_nobm:
    mov edx, [rsp + 0x1260 + r13*4]
    mov [rax + 0x38], edx
    mov [rax + 0x3C], edx
    mov dword [rax + 0x44], 0
    mov dword [rax + 0x4C], DSV41_IDX_WSCALE_F32
    add edx, 255
    and edx, ~255
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 16384
    mov r9d, [rsp + 0x004C]
    mov dword [rsp + 0x004C], 0
    call kfd_enqueue
    jmp .a_pa_nx

.a_pa_gather:
    mov dword [rsp + 0x1320 + r13*4], 2
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_idx_scores_stride]
    imul rdx, r13
    add rdx, [g_idx_scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 14
    add rdx, [g_pf_cur + PfBufs.idx_q_buf_va]
    mov [rax + 0x08], rdx
    mov ecx, [rsp + 0x0008]
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x10], rdx
    mov rdx, r12
    shl rdx, 7
    add rdx, [g_pf_cur + PfBufs.idx_w_buf_va]
    mov [rax + 0x18], rdx
    mov rdx, rbp
    shl rdx, 13                     ; g_t * 8192
    add rdx, [g_lm_cand_blocks_va]
    mov [rax + 0x20], rdx
    mov edx, [rsp + 0x1260 + r13*4]
    mov [rax + 0x38], edx
    mov dword [rax + 0x3C], 16384
    mov dword [rax + 0x44], 1
    mov dword [rax + 0x4C], DSV41_IDX_WSCALE_F32
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 16384
    mov ecx, 256
    mov r8d, 16384
    mov r9d, [rsp + 0x004C]
    mov dword [rsp + 0x004C], 0
    call kfd_enqueue

.a_pa_nx:
    inc dword [rsp + 0x0050]
    jmp .a_pa_lp

.a_pb_start:
    mov dword [rsp + 0x004C], 1
    mov dword [rsp + 0x0050], 0
.a_pb_lp:
    mov r13d, [rsp + 0x0050]
    cmp r13d, [rsp + 0x0048]
    jae .a_ib_nx
    mov eax, [rsp + 0x1320 + r13*4]
    test eax, eax
    jz .a_pb_nx
    mov r12d, [rsp + 0x002C]
    add r12d, r13d
    mov ebp, [rsp + 0x0010]
    add ebp, r12d
    cmp eax, 2
    je .a_pb_gather

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_idx_scores_stride]
    imul rdx, r13
    add rdx, [g_idx_scores_va]
    mov [rax + 0x00], rdx
    mov rdx, rbp
    shl rdx, 11
    add rdx, [g_lm_topk_idx_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x1260 + r13*4]
    mov [rax + 0x38], edx
    mov [rax + 0x3C], edx
    mov dword [rax + 0x40], DSV41_INDEX_TOPK
    mov dword [rax + 0x44], 2
    mov dword [rax + 0x48], 0
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 16384
    mov r9d, [rsp + 0x004C]
    mov dword [rsp + 0x004C], 0
    call kfd_enqueue

    cmp dword [rsp + 0x12E0 + r13*4], 0
    je .a_pb_nx
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_idx_bmax_stride]
    imul rdx, r13
    add rdx, [g_idx_bmax_va]
    mov [rax + 0x00], rdx
    mov rdx, rbp
    shl rdx, 13
    add rdx, [g_lm_cand_blocks_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x1260 + r13*4]
    mov [rax + 0x38], edx
    mov edx, [rsp + 0x12A0 + r13*4]
    mov [rax + 0x3C], edx
    mov dword [rax + 0x40], DSV41_CAND_TOPK_BLOCKS
    mov dword [rax + 0x44], 2
    mov dword [rax + 0x48], 1
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 16384
    xor r9d, r9d
    call kfd_enqueue
    jmp .a_pb_nx

.a_pb_gather:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_idx_scores_stride]
    imul rdx, r13
    add rdx, [g_idx_scores_va]
    mov [rax + 0x00], rdx
    mov rdx, rbp
    shl rdx, 13
    add rdx, [g_lm_cand_blocks_va]
    mov [rax + 0x20], rdx
    mov rdx, rbp
    shl rdx, 11
    add rdx, [g_lm_topk_idx_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x1260 + r13*4]
    mov [rax + 0x38], edx
    mov dword [rax + 0x3C], 16384
    mov dword [rax + 0x40], DSV41_INDEX_TOPK
    mov dword [rax + 0x44], 2
    mov dword [rax + 0x48], 3
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 16384
    mov r9d, [rsp + 0x004C]
    mov dword [rsp + 0x004C], 0
    call kfd_enqueue

.a_pb_nx:
    inc dword [rsp + 0x0050]
    jmp .a_pb_lp

.a_ib_nx:
    mov eax, [rsp + 0x0048]
    add [rsp + 0x002C], eax
    jmp .a_ib_lp

    ; CSA/MLA Attention + Grouped wo_a + wo_b + hc_post -> update g_lm_x_hc[t0..]
.a_csa:
    mov rdi, rbx
    mov esi, 32
    call pf_ensure_karg_room

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.attn_out_va]
    mov [rax + 0x00], rdx
    mov rdx, [g_pf_cur + PfBufs.q_buf_va]
    mov [rax + 0x08], rdx
    mov rcx, r14
    shl rcx, 19
    add rcx, [rbx + Dsv41Ctx.win_ring_va]
    mov [rax + 0x10], rcx
    mov rdx, [r15 + Dsv41Layer.attn_sink + Dsv41DenseRef.gpu_va]
    mov [rax + 0x28], rdx
    mov rdx, [rsp + 0x0038]
    mov [rax + 0x30], rdx
    mov ecx, [rsp + 0x0014]
    mov [rax + 0x50], ecx
    mov edx, [rsp + 0x0010]
    mov [rax + 0x54], edx
    mov dword [rax + 0x58], (DSV41_WIN_RING_CAP << 16) | DSV41_SLIDING_WIN
    mov dword [rax + 0x5C], 6
    mov dword [rax + 0x60], 0
    mov dword [rax + 0x64], 1
    mov dword [rax + 0x68], DSV41_ATTN_SCALE_F32
    mov dword [rax + 0x70], 0

    mov edx, [rsp + 0x0018]
    test edx, edx
    jz .a_csa_disp
    mov ecx, [rsp + 0x0008]
    mov r8, [rbx + Dsv41Ctx.comp_kv_va + rcx*8]
    mov [rax + 0x18], r8
    mov r8d, [rsp + 0x0010]
    shl r8, 11
    add r8, [g_lm_topk_idx_va]
    mov [rax + 0x20], r8
    mov [rax + 0x70], edx
    mov edx, [rsp + 0x000C]
    shl edx, 16
    or edx, DSV41_INDEX_TOPK
    mov [rax + 0x60], edx

.a_csa_disp:
    mov edx, [rsp + 0x0014]
    shl edx, 11
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 8256
    mov r9d, 1
    call kfd_enqueue

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wo_a]
    mov rdx, [g_pf_cur + PfBufs.attn_out_va]
    mov rcx, [g_pf_cur + PfBufs.wo_mid_va]
    mov r8d, [rsp + 0x0014]
    mov r9d, (8 << 16) | 1
    call pf_spec1_wmma

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wo_b]
    mov rdx, [g_pf_cur + PfBufs.wo_mid_va]
    mov rcx, [g_pf_cur + PfBufs.sublayer_out_va]
    mov r8d, [rsp + 0x0014]
    mov r9d, 2
    call pf_spec1_wmma

    mov rdi, rbx
    call eng_alloc_karg
    mov r12d, [rsp + 0x0010]
    mov r13d, [rsp + 0x0014]
    mov rdx, r12
    imul rdx, rdx, 81920
    add rdx, [g_lm_x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.sublayer_out_va]
    mov [rax + 0x10], rdx
    mov rdx, [g_pf_cur + PfBufs.hc_post_va]
    mov [rax + 0x18], rdx
    mov rdx, [g_pf_cur + PfBufs.hc_comb_va]
    mov [rax + 0x20], rdx
    mov [rax + 0x50], r13d
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 2
    mov edx, r13d
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    add [rsp + 0x0010], r13d
    jmp .attn_sub_lp

    ; ------------------------------------------------------------------------
    ; 3d. FFN Pre-Pass across ALL N tokens (in LM_SUB_B sub-chunks):
    ;     hc_pre (FFN) -> g_lm_h_norm, g_lm_cpre_a, g_lm_hc_post, g_lm_hc_comb
    ;     gate_logits + router_top6 -> g_lm_topk_ids, g_lm_topk_w
    ;     Shared Expert (shexp_w1/w3/swiglu/w2) -> g_lm_moe_out
    ; ------------------------------------------------------------------------
.ffn_pre_init:
    mov dword [rsp + 0x0010], 0
.ffn_pre_lp:
    mov eax, [rsp + 0x0010]
    mov ecx, [rsp + 0x0000]
    sub ecx, eax
    jbe .ffn_pre_sync
    cmp ecx, LM_SUB_B
    jbe .fpb_ok
    mov ecx, LM_SUB_B
.fpb_ok:
    mov [rsp + 0x0014], ecx

    mov rdi, rbx
    mov esi, 48
    call pf_ensure_karg_room

    mov r12d, [rsp + 0x0010]        ; t0
    mov r13d, [rsp + 0x0014]        ; B

    ; hc_pre (FFN)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, r12
    imul rdx, rdx, 20480
    add rdx, [g_lm_h_norm_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 4
    add rdx, [g_lm_cpre_a_va]
    mov [rax + 0x08], rdx
    mov rdx, r12
    shl rdx, 4
    add rdx, [g_lm_hc_post_va]
    mov [rax + 0x10], rdx
    mov rdx, r12
    shl rdx, 6
    add rdx, [g_lm_hc_comb_va]
    mov [rax + 0x18], rdx
    mov rdx, r12
    imul rdx, rdx, 81920
    add rdx, [g_lm_x_hc_va]
    mov [rax + 0x20], rdx
    mov rdx, r12
    shl rdx, 4
    add rdx, [g_lm_cpre_b_va]
    mov [rax + 0x28], rdx
    mov rdx, [r15 + Dsv41Layer.hc_ffn_fn + Dsv41DenseRef.gpu_va]
    mov [rax + 0x30], rdx
    mov rdx, [r15 + Dsv41Layer.hc_ffn_scale + Dsv41DenseRef.gpu_va]
    mov [rax + 0x38], rdx
    mov rdx, [r15 + Dsv41Layer.hc_ffn_base + Dsv41DenseRef.gpu_va]
    mov [rax + 0x40], rdx
    mov rdx, [r15 + Dsv41Layer.ffn_norm + Dsv41DenseRef.gpu_va]
    mov [rax + 0x48], rdx
    mov [rax + 0x50], r13d
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 1
    mov dword [rax + 0x60], 1
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.ffn_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    sete dl
    mov [rax + 0x64], edx
    mov dword [rax + 0x68], DSV41_RMS_EPS_F32
    mov dword [rax + 0x6C], DSV41_HC_EPS_F32
    lea edx, [r13d + 3]
    shr edx, 2
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 512
    mov r9d, 1
    call kfd_enqueue

    ; gate_logits -> g_pf_cur.router_logits_va
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.router_logits_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    imul rdx, rdx, 20480
    add rdx, [g_lm_h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [r15 + Dsv41Layer.gate_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov [rax + 0x50], r13d
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x58], DSV41_N_EXPERTS
    mov dword [rax + 0x5C], 3
    mov dword [rax + 0x60], 2
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.gate_weight + Dsv41DenseRef.dtype], DSV41_DT_F32
    sete dl
    mov [rax + 0x64], edx
    lea edx, [r13d + 7]
    shr edx, 3
    imul edx, edx, 48 * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; router_top6 -> g_lm_topk_ids_va[t0..], g_lm_topk_w_va[t0..]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, r12
    imul rdx, rdx, 24
    mov rcx, [g_lm_topk_ids_va]
    add rcx, rdx
    mov [rax + 0x00], rcx
    mov rcx, [g_lm_topk_w_va]
    add rcx, rdx
    mov [rax + 0x08], rcx
    mov rdx, [g_pf_cur + PfBufs.router_logits_va]
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41Layer.gate_bias + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov [rax + 0x50], r13d
    mov dword [rax + 0x58], DSV41_N_EXPERTS
    mov dword [rax + 0x5C], 3
    mov dword [rax + 0x60], 1
    mov dword [rax + 0x68], DSV41_ROUTED_SCALE_F32
    lea edx, [r13d + 7]
    shr edx, 3
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Shared Expert -> directly into g_lm_moe_out_va[t0 .. t0+B-1]!
    mov rdx, r12
    imul rdx, rdx, 20480
    add rdx, [g_lm_h_norm_va]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w1]
    mov rcx, [g_pf_cur + PfBufs.shexp_gate_va]
    mov r8d, r13d
    mov r9d, 4
    call pf_spec1_wmma

    mov rdx, r12
    imul rdx, rdx, 20480
    add rdx, [g_lm_h_norm_va]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w3]
    mov rcx, [g_pf_cur + PfBufs.shexp_up_va]
    mov r8d, r13d
    mov r9d, (1 << 28) | (1 << 24) | 4
    call pf_spec1_wmma

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [g_pf_cur + PfBufs.shexp_gate_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [g_pf_cur + PfBufs.shexp_up_va]
    mov [rax + 0x10], rdx
    mov [rax + 0x50], r13d
    mov dword [rax + 0x54], DSV41_MOE_INTER
    mov dword [rax + 0x5C], 5
    mov dword [rax + 0x60], 0
    mov dword [rax + 0x68], DSV41_SWIGLU_LIMIT_F32
    mov edx, r13d
    imul edx, edx, DSV41_MOE_INTER / 4
    add edx, 255
    and edx, ~255
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    mov rcx, r12
    imul rcx, rcx, 20480
    add rcx, [g_lm_moe_out_va]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w2]
    mov rdx, [g_pf_cur + PfBufs.shexp_gate_va]
    mov r8d, r13d
    mov r9d, 2
    call pf_spec1_wmma

    add [rsp + 0x0010], r13d
    jmp .ffn_pre_lp

.ffn_pre_sync:
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    ; ------------------------------------------------------------------------
    ; 3e. SINGLE-PASS LAYER-MAJOR MoE ACROSS ALL N TOKENS!
    ;     Every expert read AT MOST ONCE; Pool A/B hot caches 100% preserved!
    ; ------------------------------------------------------------------------
    ; Global CSR over all 6 * N router assignments
    lea rdi, [rsp + 0x0060]
    xor eax, eax
    mov ecx, DSV41_N_EXPERTS / 2
    rep stosq

    mov r8, [g_lm_topk_ids_va]
    mov r9d, [rsp + 0x0000]
    imul r9d, r9d, DSV41_TOP_K
    xor ecx, ecx
.g_p1:
    cmp ecx, r9d
    jae .g_p2_init
    mov eax, [r8 + rcx*4]
    inc dword [rsp + 0x0060 + rax*4]
    inc ecx
    jmp .g_p1

.g_p2_init:
    mov r10d, r14d
    imul r10d, r10d, DSV41_N_EXPERTS
    xor r11d, r11d                  ; n_uniq
    xor r12d, r12d                  ; running off
    xor ecx, ecx                    ; e = 0..383
.g_p2:
    cmp ecx, DSV41_N_EXPERTS
    jae .g_p3_init
    mov eax, [rsp + 0x0060 + rcx*4]
    test eax, eax
    jz .g_p2_nx
    mov [rsp + 0x0660 + rcx*4], r12d ; exp_pos[e]
    mov [g_dedup_e + r11*4], ecx
    mov [g_dedup_cnt + r11*4], eax
    mov [g_dedup_off + r11*4], r12d
    lea edx, [r10d + ecx]
    mov [rsp + 0x0C60 + r11*4], edx  ; uniq_rec[u]
    add r12d, eax
    inc r11d
.g_p2_nx:
    inc ecx
    jmp .g_p2

.g_p3_init:
    mov [rsp + 0x0020], r11d        ; n_uniq
    mov r8, [g_lm_topk_ids_va]
    mov r9, [g_lm_topk_w_va]
    mov r10, [g_lm_flat_tok]
    mov r11, [g_lm_flat_w]
    xor ecx, ecx                    ; b = 0..N-1
.g_p3_b:
    cmp ecx, [rsp + 0x0000]
    jae .hm_part_init
    xor edx, edx                    ; s = 0..5
.g_p3_s:
    cmp edx, DSV41_TOP_K
    jae .g_p3_bnx
    mov eax, ecx
    imul eax, eax, DSV41_TOP_K
    add eax, edx
    mov esi, [r8 + rax*4]           ; e
    mov edi, [r9 + rax*4]           ; w (f32 bits)
    mov r12d, [rsp + 0x0660 + rsi*4]
    mov [r10 + r12*4], ecx          ; flat_tok[pos] = b
    mov [r11 + r12*4], edi          ; flat_w[pos] = w
    inc r12d
    mov [rsp + 0x0660 + rsi*4], r12d
    inc edx
    jmp .g_p3_s
.g_p3_bnx:
    inc ecx
    jmp .g_p3_b

    ; Partition unique experts into Resident Hits (Pool A or Pool B READY) vs Cold Misses
.hm_part_init:
    xor r9d, r9d                    ; n_hit
    xor r10d, r10d                  ; n_miss
    xor ecx, ecx                    ; u = 0..n_uniq-1
.hm_lp:
    cmp ecx, [rsp + 0x0020]
    jae .hm_done
    mov eax, [rsp + 0x0C60 + rcx*4] ; rec_id
    movzx edx, byte [rbx + Dsv41Ctx.weights + Dsv41Weights.rec_bucket + rax]
    cmp edx, DSV41_N_BUCKETS
    jae .hm_miss
    movzx edi, word [rbx + Dsv41Ctx.weights + Dsv41Weights.rec_local_id + rax*2]
    imul rdx, rdx, WsEngine_size
    lea r11, [rbx + Dsv41Ctx.weights + Dsv41Weights.ws_buckets + rdx]
    mov rdx, [r11 + WsEngine.recs]
    shl rdi, 5
    mov ebp, [rdx + rdi + WsRecState.vram_slot]
    cmp ebp, WS_NONE
    je .hm_chk_b
    mov r13, [r11 + WsEngine.pool_vram + WsPool.slots]
    shl rbp, 5
    cmp dword [r13 + rbp + WsSlot.state], WS_SLOT_READY
    je .hm_hit
.hm_chk_b:
    mov ebp, [rdx + rdi + WsRecState.host_slot]
    cmp ebp, WS_NONE
    je .hm_miss
    mov r13, [r11 + WsEngine.pool_host + WsPool.slots]
    shl rbp, 5
    cmp dword [r13 + rbp + WsSlot.state], WS_SLOT_READY
    je .hm_hit
.hm_miss:
    mov [g_hm_miss_u + r10*4], ecx
    mov [g_hm_miss_rec + r10*4], eax
    inc r10d
    jmp .hm_nx
.hm_hit:
    mov [g_hm_hit_u + r9*4], ecx
    mov [g_hm_hit_rec + r9*4], eax
    inc r9d
.hm_nx:
    inc ecx
    jmp .hm_lp

.hm_done:
    mov [rsp + 0x0024], r9d         ; n_hit
    mov [rsp + 0x0028], r10d        ; n_miss

    ; Step 1: Pin & resolve ALL resident hits (0 ms I/O, WS_FLAG_NO_PROMOTE)
    test r9d, r9d
    jz .sub_first_miss
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [g_hm_hit_rec]
    mov edx, r9d
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT | WS_FLAG_NO_PROMOTE
    call dsv41_weights_prefetch_batch
    test eax, eax
    js .err_dispatch

    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [g_hm_hit_rec]
    mov edx, [rsp + 0x0024]
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT | WS_FLAG_NO_PROMOTE
    lea r8, [g_hm_hit_vas]
    call dsv41_weights_resolve_batch
    test eax, eax
    js .err_dispatch

.sub_first_miss:
    ; Step 2: Execute ALL hits & cold misses in combined 4096-assignment waves
    ;         with double-buffered Transient Prefill Slab DMA overlap!
    mov rdi, rbx
    mov rsi, r15
    mov edx, r14d                   ; L
    mov ecx, [rsp + 0x0024]         ; n_hit
    mov r8d, [rsp + 0x0028]         ; n_miss
    call lm_run_interleaved_moe
    test eax, eax
    js .err_dispatch

    ; Step 3: Unpin resident hits (zero Pool A/B evictions or promotions!)
    mov edx, [rsp + 0x0024]
    test edx, edx
    jz .ffn_post_init
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [g_hm_hit_rec]
    call dsv41_weights_unpin_batch

    ; ------------------------------------------------------------------------
    ; 3f. FFN Post-Pass (hc_post) across ALL N tokens in LM_SUB_B sub-chunks
    ; ------------------------------------------------------------------------
.ffn_post_init:
    mov dword [rsp + 0x0010], 0
.ffn_post_lp:
    mov r12d, [rsp + 0x0010]
    mov r13d, [rsp + 0x0000]
    sub r13d, r12d
    jbe .layer_nx
    cmp r13d, LM_SUB_B
    jbe .fpst_b_ok
    mov r13d, LM_SUB_B
.fpst_b_ok:
    mov rdi, rbx
    mov esi, 16
    call pf_ensure_karg_room

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, r12
    imul rdx, rdx, 81920
    add rdx, [g_lm_x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, r12
    imul rdx, rdx, 20480
    add rdx, [g_lm_moe_out_va]
    mov [rax + 0x10], rdx
    mov rdx, r12
    shl rdx, 4
    add rdx, [g_lm_hc_post_va]
    mov [rax + 0x18], rdx
    mov rdx, r12
    shl rdx, 6
    add rdx, [g_lm_hc_comb_va]
    mov [rax + 0x20], rdx
    mov [rax + 0x50], r13d
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 2
    mov edx, r13d
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    add [rsp + 0x0010], r13d
    jmp .ffn_post_lp

.layer_nx:
    inc r14d
    jmp .layer_lp

    ; ========================================================================
    ; Step 4: DSpark Prompt-Tail Commit + Final Norm + lm_head on Token N - 1
    ; ========================================================================
.final_head:
    cmp dword [rsp + 0x0004], 0
    jne .fh_ds_commit
    mov eax, [rsp + 0x0000]
    mov [rbx + Dsv41Ctx.ds_win_start], eax
    jmp .sync_done

.fh_ds_commit:
    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .fh_head_go
    cmp qword [g_pf_ds_targets_va], 0
    je .fh_ds_fallback

    mov r12d, [rsp + 0x0000]        ; N
    mov r13d, r12d
    cmp r13d, DSV41_SLIDING_WIN
    jbe .fh_nt_ok
    mov r13d, DSV41_SLIDING_WIN
.fh_nt_ok:
    sub r12d, r13d                  ; tail_pos0 = N - n_tail
    mov [rbx + Dsv41Ctx.ds_win_start], r12d

    xor r14d, r14d
.fh_cm_lp:
    cmp r14d, r13d
    jae .fh_head_go
    mov r15d, r13d
    sub r15d, r14d
    cmp r15d, 8
    jbe .fh_st_ok
    mov r15d, 8
.fh_st_ok:
    mov rdi, rbx
    mov esi, 24
    call pf_ensure_karg_room

    mov rdi, rbx
    mov rsi, r14
    imul rsi, rsi, 15360 * 4
    add rsi, [g_pf_ds_targets_va]
    mov edx, r15d
    lea ecx, [r12d + r14d]
    call dsv41_dspark_commit_main

    add r14d, r15d
    jmp .fh_cm_lp

.fh_ds_fallback:
    mov eax, [rsp + 0x0000]
    mov [rbx + Dsv41Ctx.ds_win_start], eax

.fh_head_go:
    mov rdi, rbx
    mov esi, 16
    call pf_ensure_karg_room

    mov eax, [rsp + 0x0000]
    dec eax                         ; N - 1
    mov rsi, rax
    imul rsi, rsi, 81920
    add rsi, [g_lm_x_hc_va]
    mov rdx, rax
    shl rdx, 4
    add rdx, [g_lm_cpre_a_va]
    mov rdi, rbx
    call eng_run_final_head

.sync_done:
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    cmp dword [rsp + 0x0004], 0
    je .ret_zero
    cmp dword [rbx + Dsv41Ctx.debug_stats], 0
    je .read_id
    mov rdi, rbx
    mov esi, [rsp + 0x0000]
    dec esi
    call eng_debug_dump_logits
.read_id:
    mov rax, [rbx + Dsv41Ctx.argmax_id_va]
    mov eax, [rax]
    jmp .ret

.ret_zero:
    xor eax, eax
    jmp .ret
.err_param:
    mov eax, DSV41_ENG_ERR_PARAM
    jmp .ret
.err_seq:
    mov eax, DSV41_ENG_ERR_SEQ
    jmp .ret
.err_dispatch:
    mov eax, DSV41_ENG_ERR_DISPATCH
.ret:
    add rsp, 0x1368
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
