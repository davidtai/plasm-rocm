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

section .text

global dsv41_prefill_chunk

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
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
    call dsv41_weights_prefetch_batch
    test eax, eax
    js .err_dispatch

    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [g_hm_hit_rec]
    mov edx, [rsp + 0x0048]
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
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
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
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
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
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

section .note.GNU-stack noalloc noexec nowrite progbits
