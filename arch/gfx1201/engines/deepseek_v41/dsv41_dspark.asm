; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/dsv41_dspark.asm
; Zero-Libc DSpark 3-Stage MTP Speculative Decoding & Batched Verify Engine
; for DeepSeek-V4.1-Flash STQ (gfx1201 R9700 + gfx1151 Strix Halo).
;
; Exports (x86-64 System V ABI, zero libc):
;   dsv41_dspark_commit_main(ctx, targets_va, n_tok, pos0)
;   dsv41_dspark_draft(ctx, t1, pos0, out_picks, out_conf) -> i32
;   dsv41_step_verify(ctx, tok_ids, n_tok, pos0, out_next_toks) -> i32
;   dsv41_dspark_finish_verify(ctx, pos0, n_tok, accepted)
;   dsv41_dspark_choose_width(ctx, conf_ptr, max_r) -> u32
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "dsv41_engine.inc"
%include "stq_tables.inc"

extern kfd_enqueue
extern kfd_kick
extern kfd_sync
extern dsv41_weights_prefetch_batch
extern dsv41_weights_resolve_batch
extern dsv41_weights_unpin_batch
extern engram_hash_rows
extern engram_table_submit_async
extern engram_table_reap_async
extern eng_alloc_karg
%ifndef GFX1151
extern eng_pp2_set_dev
extern eng_pp2_copy
%endif

section .rodata

align 64
ds_tbl_spec1_w15:
    STQ_EMIT_SPEC1_W15_TABLE

align 8
ds_f64_one:         dq 1.0
ds_f64_neg_one:     dq -1.0
ds_f64_zero:        dq 0.0
ds_f64_clamp_hi:    dq 20.0
ds_f64_clamp_lo:    dq -20.0
ds_f64_log2e:       dq 1.4426950408889634
ds_f64_ln2:         dq 0.6931471805599453
ds_f64_c2:          dq 0.2402265069591007   ; ln(2)^2 / 2
ds_f64_c3:          dq 0.05550410866482158  ; ln(2)^3 / 6
ds_f64_c4:          dq 0.009618129107628477 ; ln(2)^4 / 24
ds_f64_c5:          dq 0.001333355814642844 ; ln(2)^5 / 120

section .text

global dsv41_dspark_commit_main
global dsv41_dspark_draft
global dsv41_step_verify
global dsv41_dspark_finish_verify
global dsv41_dspark_choose_width

; ============================================================================
; Internal: ds_agg_ssd_reads(ctx [rdi]) -> rax
; ============================================================================
ds_agg_ssd_reads:
    xor eax, eax
    xor ecx, ecx
    lea rdx, [rdi + Dsv41Ctx.weights + Dsv41Weights.ws_buckets + WsEngine.stats + WsStats.ssd_reads]
.lp:
    cmp ecx, DSV41_N_BUCKETS
    jae .done
    add rax, [rdx]
    add rdx, WsEngine_size
    inc ecx
    jmp .lp
.done:
    ret

; ============================================================================
; Internal: ds_spec1_batch_s1(ctx [rdi], Dsv41StqLin *lin [rsi], x_va [rdx],
;                             y_va [rcx], B_bar [r8d], sk_off [r9d])
; Stage 1 of batched split-K SPEC1 GEMV (B in 1..8).
; B = B_bar & 0xFFFF, barrier = B_bar >> 16;
; sk = sk_off & 0xFFFF, split_buf offset = (sk_off >> 16) << 12.
; ============================================================================
ds_spec1_batch_s1:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40
    ; [rsp+0x00]=split_off, [rsp+0x08]=B, [rsp+0x0C]=barrier, [rsp+0x10]=y_va, [rsp+0x18]=rate_n
    mov rbx, rdi
    mov r12, rsi
    mov r13, rdx                    ; x_va
    mov [rsp + 0x10], rcx           ; y_va
    movzx eax, r8w
    mov [rsp + 0x08], eax           ; B
    mov eax, r8d
    shr eax, 16
    mov [rsp + 0x0C], eax           ; barrier
    mov eax, r9d
    shr eax, 16
    shl rax, 12
    mov [rsp + 0x00], rax           ; split_off
    movzx ebp, r9w                  ; sk
    test ebp, ebp
    jnz .s1_sk_ok
    mov ebp, 1
.s1_sk_ok:
    movzx eax, word [r12 + Dsv41StqLin.rate_n]
    mov [rsp + 0x18], eax
    cmp eax, 64
    je .s1_fast_ok
    cmp eax, 96
    je .s1_fast_ok
    mov ebp, 1
.s1_fast_ok:
    mov rdi, rbx
    call eng_alloc_karg             ; rax = karg*

    mov rdx, [rsp + 0x10]
    cmp ebp, 1
    jbe .s1_dst_ok
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_split_buf_va]
    add rdx, [rsp + 0x00]
.s1_dst_ok:
    mov [rax + 0x00], rdx
    mov rdx, [r12 + Dsv41StqLin.trellis_va]
    mov [rax + 0x08], rdx
    mov [rax + 0x10], r13
    mov rdx, [r12 + Dsv41StqLin.suh_va]
    mov [rax + 0x18], rdx
    mov rdx, [r12 + Dsv41StqLin.svh_va]
    mov [rax + 0x20], rdx

    mov ecx, [r12 + Dsv41StqLin.out_dim]
    mov edx, [r12 + Dsv41StqLin.in_dim]
    mov [rax + 0x28], ecx           ; N
    mov [rax + 0x2C], edx           ; K
    lea r8d, [ecx * 4]
    mov [rax + 0x30], r8d           ; y_stride_bytes = N * 4
    mov r14d, [rsp + 0x08]          ; B
    mov [rax + 0x34], r14d          ; n_tok = B

    mov r9d, [rsp + 0x18]           ; rate_n
    mov [rax + 0x38], r9d
    lea r10d, [r9d - 16]
    shr r10d, 1
    lea r11, [ds_tbl_spec1_w15]
    mov edx, [r11 + r10*8 + 0]
    mov [rax + 0x3C], edx           ; mult
    mov edx, [r11 + r10*8 + 4]
    mov [rax + 0x40], edx           ; mask
    mov dword [rax + 0x44], STQ_WIN_W15_MASK
    mov dword [rax + 0x48], STQ_TILE_ORDER_PACK
    mov [rax + 0x4C], ebp           ; split_k
    xor edx, edx
    cmp ebp, 1
    jbe .s1_sos_ok
    mov edx, r14d
    imul edx, r8d                   ; split_out_stride = B * N * 4
.s1_sos_ok:
    mov [rax + 0x50], edx
    mov dword [rax + 0x54], 1       ; n_groups = 1

    mov edx, ecx
    add edx, edx
    imul edx, ebp

    mov rdi, [rbx + Dsv41Ctx.k_spec1_n64_fast]
    cmp r9d, 64
    je .s1_kern_ok
    mov rdi, [rbx + Dsv41Ctx.k_spec1_fast]
    cmp r9d, 96
    je .s1_kern_ok
    mov rdi, [rbx + Dsv41Ctx.k_spec1]
.s1_kern_ok:
    mov rsi, rax
    mov ecx, 256
    mov r8d, 4096
    mov r9d, [rsp + 0x0C]           ; caller barrier (0 or 1)
    call kfd_enqueue

    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: ds_spec1_batch_s2(ctx [rdi], Dsv41StqLin *lin [rsi], y_va [rdx],
;                             B_bar [ecx], sk_off [r8d])
; Stage 2 split_k reduce matching ds_spec1_batch_s1.
; ============================================================================
ds_spec1_batch_s2:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24
    mov rbx, rdi
    mov r12, rsi                    ; Dsv41StqLin*
    mov r13, rdx                    ; y_va
    movzx r14d, cx                  ; B
    mov r15d, ecx
    shr r15d, 16                    ; barrier
    movzx ebp, r8w                  ; sk
    cmp ebp, 1
    jbe .s2_done
    movzx eax, word [r12 + Dsv41StqLin.rate_n]
    cmp eax, 64
    je .s2_go
    cmp eax, 96
    jne .s2_done
.s2_go:
    mov eax, r8d
    shr eax, 16
    shl rax, 12
    mov [rsp + 0], rax              ; split_off

    mov rdi, rbx
    call eng_alloc_karg
    mov [rax + 0x00], r13           ; out_f32 = y_va
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_split_buf_va]
    add rdx, [rsp + 0]
    mov [rax + 0x08], rdx           ; partial_f32
    mov ecx, [r12 + Dsv41StqLin.out_dim]
    imul ecx, r14d                  ; total_elems = B * N
    mov [rax + 0x10], ecx
    mov [rax + 0x14], ebp           ; n_splits = split_k
    lea r8d, [ecx * 4]
    mov [rax + 0x18], r8d           ; split_stride_bytes = B * N * 4
    mov dword [rax + 0x1C], 0       ; flags = 0 (overwrite)
    lea edx, [ecx + 1023]
    shr edx, 10
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_split_reduce]
    mov rsi, rax
    mov ecx, 256
    xor r8d, r8d
    mov r9d, r15d                   ; barrier
    call kfd_enqueue
.s2_done:
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: ds_spec1_batch(ctx [rdi], Dsv41StqLin *lin [rsi], x_va [rdx],
;                          y_va [rcx], B [r8d], sk [r9d])
; ============================================================================
ds_spec1_batch:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi
    mov r12, rsi
    mov r13, rcx                    ; y_va
    mov r14d, r8d                   ; B
    mov r15d, r9d                   ; sk
    or r8d, (1 << 16)               ; barrier = 1
    call ds_spec1_batch_s1
    mov rdi, rbx
    mov rsi, r12
    mov rdx, r13
    mov ecx, r14d
    or ecx, (1 << 16)               ; barrier = 1
    mov r8d, r15d
    call ds_spec1_batch_s2
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: ds_spec1_wo_a_batch(ctx [rdi], Dsv41StqLin *wo_a [rsi],
;                               attn_out_va [rdx], wo_mid_va [rcx], B [r8d])
; Single-dispatch grouped wo_a (8 x 4096 -> 1024) for B in 1..8.
; Input is group-major [8, B, 4096]; output is token-major [B, 8192].
; ============================================================================
ds_spec1_wo_a_batch:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24
    mov rbx, rdi
    mov r12, rsi
    mov r13, rdx                    ; attn_out_va [8, B, 4096]
    mov r14, rcx                    ; wo_mid_va [B, 8192]
    mov r15d, r8d                   ; B

    movzx eax, word [r12 + Dsv41StqLin.rate_n]
    mov [rsp + 0], eax

    ; sk = 2 on discrete (gfx1201), 1 on unified (gfx1151)
    mov ebp, 2
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .sk_set
    mov ebp, 1
.sk_set:
    mov rdi, rbx
    call eng_alloc_karg

    mov rdx, r14
    cmp ebp, 1
    jbe .dst_ok
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_split_buf_va]
.dst_ok:
    mov [rax + 0x00], rdx
    mov rdx, [r12 + Dsv41StqLin.trellis_va]
    mov [rax + 0x08], rdx
    mov [rax + 0x10], r13
    mov rdx, [r12 + Dsv41StqLin.suh_va]
    mov [rax + 0x18], rdx
    mov rdx, [r12 + Dsv41StqLin.svh_va]
    mov [rax + 0x20], rdx

    mov dword [rax + 0x28], DSV41_O_LORA        ; N = 1024
    mov dword [rax + 0x2C], 4096                ; K = 4096
    mov dword [rax + 0x30], 32768               ; y_stride_bytes = 8192 * 4
    mov [rax + 0x34], r15d                      ; n_tok = B
    mov r9d, [rsp + 0]
    mov [rax + 0x38], r9d
    lea r10d, [r9d - 16]
    shr r10d, 1
    lea r11, [ds_tbl_spec1_w15]
    mov edx, [r11 + r10*8 + 0]
    mov [rax + 0x3C], edx
    mov edx, [r11 + r10*8 + 4]
    mov [rax + 0x40], edx
    mov dword [rax + 0x44], STQ_WIN_W15_MASK
    mov dword [rax + 0x48], STQ_TILE_ORDER_PACK
    mov [rax + 0x4C], ebp                       ; split_k
    xor edx, edx
    cmp ebp, 1
    jbe .sos_ok
    mov edx, r15d
    shl edx, 15                                 ; B * 8192 * 4 = B * 32768
.sos_ok:
    mov [rax + 0x50], edx
    mov dword [rax + 0x54], DSV41_O_GROUPS      ; 8
    mov qword [rax + 0x58], 0                   ; auto trellis_group_stride
    mov edx, r15d
    shl edx, 14                                 ; x_group_stride = B * 4096 * 4
    mov [rax + 0x60], edx
    mov dword [rax + 0x64], 4096                ; y_group_stride = 1024 * 4
    mov dword [rax + 0x68], 16384               ; x_tok_stride = 4096 * 4

    ; grid_x = 8 * split_k * (1024/128) * 256 = split_k * 16384
    mov edx, 16384
    imul edx, ebp
    mov rdi, [rbx + Dsv41Ctx.k_spec1_n64_fast]
    cmp r9d, 64
    je .kern_ok
    mov rdi, [rbx + Dsv41Ctx.k_spec1_fast]
.kern_ok:
    mov rsi, rax
    mov ecx, 256
    mov r8d, 4096
    mov r9d, 1
    call kfd_enqueue

    cmp ebp, 1
    jbe .done
    mov rdi, rbx
    call eng_alloc_karg
    mov [rax + 0x00], r14
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_split_buf_va]
    mov [rax + 0x08], rdx
    mov ecx, r15d
    shl ecx, 13                                 ; total_elems = B * 8192
    mov [rax + 0x10], ecx
    mov [rax + 0x14], ebp
    lea r8d, [ecx * 4]
    mov [rax + 0x18], r8d
    mov dword [rax + 0x1C], 0
    lea edx, [ecx + 1023]
    shr edx, 10
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_split_reduce]
    mov rsi, rax
    mov ecx, 256
    xor r8d, r8d
    mov r9d, 1
    call kfd_enqueue

.done:
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Export: dsv41_dspark_commit_main(ctx [rdi], targets_va [rsi],
;                                  n_tok [edx], pos0 [ecx])
; Projects targets[n_tok, 15360] -> main_norm(main_proj(targets)) -> each
; stage's wkv + kv_norm + plain tail-64 RoPE -> ds_win_ring[0..2].
; Enqueues asynchronously on the active KFD command queue.
; ============================================================================
dsv41_dspark_commit_main:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24
    mov rbx, rdi                    ; ctx
    mov r12, rsi                    ; targets_va
    mov r13d, edx                   ; n_tok (1..8)
    mov r14d, ecx                   ; pos0
    mov rbp, [rbx + Dsv41Ctx.weights + Dsv41Weights.idx]

    ; 1. main_proj (15360 -> 5120, SPEC1 n=64) -> ds_vfy_h_norm_va
    mov rdi, rbx
    lea rsi, [rbp + Dsv41PackIndex.dspark + Dsv41DsparkIndex.main_proj]
    mov rdx, r12
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov r8d, r13d
    mov r9d, 4
    call ds_spec1_batch

    ; 2. main_norm (k_dsv41_dspark_glue Mode 1, single-stream F32 norm) -> ds_main_x_va
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_main_x_va]
    mov [rax + 0x00], rdx           ; out_norm
    mov qword [rax + 0x08], 0       ; out_hout = NULL
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x10], rdx           ; in_x
    mov rdx, [rbx + Dsv41Ctx.ds_main_norm_f32_va]
    mov [rax + 0x18], rdx           ; norm_w (f32)
    mov qword [rax + 0x20], 0       ; cpre = NULL
    mov [rax + 0x40], r13d          ; B
    mov dword [rax + 0x44], DSV41_HIDDEN
    mov dword [rax + 0x50], 1       ; mode = 1
    mov dword [rax + 0x54], 1       ; flags = 1 (f32 norm_w)
    mov dword [rax + 0x58], DSV41_RMS_EPS_F32
    mov edx, r13d
    shl edx, 8                      ; B * 256
    mov rdi, [rbx + Dsv41Ctx.k_dspark_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; 3. For each stage S = 0, 1, 2: wkv(main_x) -> kv_norm + plain RoPE -> ds_win_ring[S]
    xor r15d, r15d
.cm_stage_lp:
    cmp r15d, DSV41_N_MTP
    jae .cm_done
    mov rax, r15
    imul rax, rax, Dsv41Layer_size
    lea rsi, [rbp + Dsv41PackIndex.dspark + Dsv41DsparkIndex.stages + rax + Dsv41Layer.wkv]
    mov rdi, rbx
    mov rdx, [rbx + Dsv41Ctx.ds_main_x_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_kv_in_va]
    mov r8d, r13d
    mov r9d, 4
    call ds_spec1_batch

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_win_ring_va + r15*8]
    mov [rax + 0x00], rdx           ; out_bf16 = ds_win_ring[S]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_kv_in_va]
    mov [rax + 0x08], rdx           ; kv_in
    mov rdx, r15
    shl rdx, 11                     ; S * 512 * 4
    add rdx, [rbx + Dsv41Ctx.ds_kv_norm_f32_va]
    mov [rax + 0x10], rdx           ; kv_norm_f32
    mov rdx, [rbx + Dsv41Ctx.freqs_plain_va]
    mov [rax + 0x18], rdx           ; freqs_plain
    mov [rax + 0x40], r13d          ; B
    mov dword [rax + 0x44], DSV41_HEAD_DIM
    mov [rax + 0x48], r14d          ; param0 = pos0
    mov dword [rax + 0x4C], DSV41_WIN_RING_CAP ; param1 = 512
    mov dword [rax + 0x50], 2       ; mode = 2 (kv_store)
    mov dword [rax + 0x58], DSV41_RMS_EPS_F32
    mov edx, r13d
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_dspark_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    inc r15d
    jmp .cm_stage_lp

.cm_done:
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Export: i32 dsv41_dspark_draft(ctx [rdi], u32 t1 [esi], u32 pos0 [edx],
;                                u32 *out_picks [rcx], f32 *out_conf [r8])
; Drafts B=5 tokens [t1, noise, noise, noise, noise] through the 3 resident
; DSpark stages, trunk lm_head, and 5 GPU-chained Markov + confidence steps.
; Writes 5 drafted token IDs to out_picks[0..4] and 5 confidence logits to
; out_conf[0..4]. Returns 0 on success.
; ============================================================================
dsv41_dspark_draft:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 88
    ; [rsp+0x00]=t1, [rsp+0x04]=pos0, [rsp+0x08]=out_picks, [rsp+0x10]=out_conf
    ; [rsp+0x18]=pack_idx, [rsp+0x20]=n_uniq
    mov rbx, rdi
    mov [rsp + 0x00], esi
    mov [rsp + 0x04], edx
    mov [rsp + 0x08], rcx
    mov [rsp + 0x10], r8
    mov rbp, [rbx + Dsv41Ctx.weights + Dsv41Weights.idx]
    mov [rsp + 0x18], rbp

    ; 1. Populate ds_tok_ids[0..4] = {t1, noise_id x 4} and ds_prev_tok[0] = t1
    mov rax, [rbx + Dsv41Ctx.ds_tok_ids_va]
    mov [rax + 0],  esi
    mov dword [rax + 4],  DSV41_DSPARK_NOISE_ID
    mov dword [rax + 8],  DSV41_DSPARK_NOISE_ID
    mov dword [rax + 12], DSV41_DSPARK_NOISE_ID
    mov dword [rax + 16], DSV41_DSPARK_NOISE_ID
    mov rax, [rbx + Dsv41Ctx.ds_prev_tok_va]
    mov [rax], esi
    sfence

    ; 2. Embed 5 tokens -> ds_vfy_x_hc[5, 4, 5120] + ds_vfy_cpre_a[5, 4] = {1,0,0,0}
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_a_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbp + Dsv41PackIndex.globals + Dsv41Globals.embed_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbp + Dsv41PackIndex.globals + Dsv41Globals.embed_scales + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbp + Dsv41PackIndex.globals + Dsv41Globals.embed_biases + Dsv41DenseRef.gpu_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_tok_ids_va]
    mov [rax + 0x28], rdx
    mov dword [rax + 0x50], DSV41_DSPARK_BLOCK  ; B = 5
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 0                   ; mode = 0 (embed)
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov edx, DSV41_DSPARK_BLOCK * 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1                                  ; agent BAR (uncached GTT tok_ids)
    call kfd_enqueue

    ; 3. Run 3 resident DSpark stages: r14d = S (0..2), r15 = &dspark.stages[S]
    xor r14d, r14d
.dr_stage_lp:
    cmp r14d, DSV41_N_MTP
    jae .dr_head

    mov rbp, [rsp + 0x18]
    mov rax, r14
    imul rax, rax, Dsv41Layer_size
    lea r15, [rbp + Dsv41PackIndex.dspark + Dsv41DsparkIndex.stages + rax]

    ; 3a. mHC Pre-Attn (pf_glue mode=1, B=5)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_b_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_post_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_comb_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_a_va]
    mov [rax + 0x28], rdx
    mov rdx, [r15 + Dsv41Layer.hc_attn_fn + Dsv41DenseRef.gpu_va]
    mov [rax + 0x30], rdx
    mov rdx, [r15 + Dsv41Layer.hc_attn_scale + Dsv41DenseRef.gpu_va]
    mov [rax + 0x38], rdx
    mov rdx, [r15 + Dsv41Layer.hc_attn_base + Dsv41DenseRef.gpu_va]
    mov [rax + 0x40], rdx
    mov rdx, [r15 + Dsv41Layer.attn_norm + Dsv41DenseRef.gpu_va]
    mov [rax + 0x48], rdx
    mov dword [rax + 0x50], DSV41_DSPARK_BLOCK
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 1                   ; mode = 1
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.attn_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .dr_ahc_fl
    mov edx, 1
.dr_ahc_fl:
    mov [rax + 0x64], edx
    mov dword [rax + 0x68], DSV41_RMS_EPS_F32
    mov dword [rax + 0x6C], DSV41_HC_EPS_F32
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov edx, DSV41_DSPARK_BLOCK * 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; 3b. wq_a (5120->1280) + wkv (5120->512) overlapped in disjoint split_buf slices
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_a]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_qr_buf_va]
    mov r8d, (1 << 16) | DSV41_DSPARK_BLOCK
    mov r9d, (0x00 << 16) | 4
    call ds_spec1_batch_s1

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wkv]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_kv_in_va]
    mov r8d, DSV41_DSPARK_BLOCK     ; barrier=0 (concurrent with wq_a)
    mov r9d, (0x40 << 16) | 4       ; off=256 KiB
    call ds_spec1_batch_s1

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_a]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_qr_buf_va]
    mov ecx, (1 << 16) | DSV41_DSPARK_BLOCK
    mov r8d, (0x00 << 16) | 4
    call ds_spec1_batch_s2

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wkv]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_kv_in_va]
    mov ecx, DSV41_DSPARK_BLOCK     ; barrier=0
    mov r8d, (0x40 << 16) | 4
    call ds_spec1_batch_s2

    ; 3c. q_lora RMSNorm (k_qk_rope Mode 2, B=5)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_qr_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rcx, r14
    imul rcx, rcx, 5120
    add rcx, [rbx + Dsv41Ctx.ds_q_norm_f32_va]
    mov [rax + 0x18], rcx
    mov edx, [rsp + 0x04]
    mov [rax + 0x68], edx
    mov dword [rax + 0x6C], DSV41_DSPARK_BLOCK
    mov dword [rax + 0x78], 2
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32
    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov edx, DSV41_DSPARK_BLOCK * 256
    mov ecx, 256
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    ; 3d. wq_b (1280->32768, SPEC1 n=64, B=5, sk=1)
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_b]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_qr_buf_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_q_buf_va]
    mov r8d, DSV41_DSPARK_BLOCK
    mov r9d, 1
    call ds_spec1_batch

    ; 3e. Q tail-64 RoPE ONLY (k_qk_rope Mode 0, grid = 64 * 5 * 256, freqs_plain)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_q_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.freqs_plain_va]
    mov [rax + 0x28], rdx
    mov edx, [rsp + 0x04]
    mov [rax + 0x68], edx
    mov dword [rax + 0x6C], DSV41_DSPARK_BLOCK
    mov dword [rax + 0x70], DSV41_WIN_RING_CAP
    mov dword [rax + 0x74], 0
    mov dword [rax + 0x78], 0
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32
    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov edx, 64 * DSV41_DSPARK_BLOCK * 256
    mov ecx, 256
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    ; 3f. Block KV norm + plain RoPE -> flat ds_blk_kv[5, 512] (dspark_glue Mode 2, ring_cap=0)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_blk_kv_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_kv_in_va]
    mov [rax + 0x08], rdx
    mov rdx, r14
    shl rdx, 11
    add rdx, [rbx + Dsv41Ctx.ds_kv_norm_f32_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.freqs_plain_va]
    mov [rax + 0x18], rdx
    mov dword [rax + 0x40], DSV41_DSPARK_BLOCK
    mov dword [rax + 0x44], DSV41_HEAD_DIM
    mov edx, [rsp + 0x04]
    mov [rax + 0x48], edx           ; pos0
    mov dword [rax + 0x4C], 0       ; ring_cap = 0 (flat [5, 512])
    mov dword [rax + 0x50], 2       ; mode = 2
    mov dword [rax + 0x58], DSV41_RMS_EPS_F32
    mov rdi, [rbx + Dsv41Ctx.k_dspark_glue]
    mov rsi, rax
    mov edx, DSV41_DSPARK_BLOCK * 256
    mov ecx, 256
    mov r8d, 256
    xor r9d, r9d                    ; parallel with Q tail-RoPE
    call kfd_enqueue

    ; 3g. Bidirectional DSpark stage attention -> grouped ds_vfy_attn_out[8, 5, 4096]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_attn_out_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_q_buf_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_win_ring_va + r14*8]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_blk_kv_va]
    mov [rax + 0x18], rdx
    mov rdx, [r15 + Dsv41Layer.attn_sink + Dsv41DenseRef.gpu_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.freqs_plain_va]
    mov [rax + 0x28], rdx
    mov edx, [rsp + 0x04]
    mov [rax + 0x30], edx           ; pos0
    mov dword [rax + 0x34], DSV41_DSPARK_BLOCK
    mov dword [rax + 0x38], DSV41_SLIDING_WIN
    mov dword [rax + 0x3C], DSV41_WIN_RING_CAP
    mov edx, [rbx + Dsv41Ctx.ds_win_start]
    mov [rax + 0x40], edx           ; floor_pos
    mov dword [rax + 0x44], 1       ; out_grouped = 1
    mov dword [rax + 0x48], DSV41_ATTN_SCALE_F32
    mov rdi, [rbx + Dsv41Ctx.k_dspark_attn]
    mov rsi, rax
    mov edx, DSV41_DSPARK_BLOCK * 64 * 128
    mov ecx, 128
    mov r8d, 8256
    mov r9d, 1
    call kfd_enqueue

    ; 3h. Grouped wo_a -> wo_b -> mHC Post-Attn
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wo_a]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_attn_out_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_wo_mid_va]
    mov r8d, DSV41_DSPARK_BLOCK
    call ds_spec1_wo_a_batch

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wo_b]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_wo_mid_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_sublayer_out_va]
    mov r8d, DSV41_DSPARK_BLOCK
    mov r9d, 4
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .dr_wob
    mov r9d, 1
.dr_wob:
    call ds_spec1_batch

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_sublayer_out_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_post_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_comb_va]
    mov [rax + 0x20], rdx
    mov dword [rax + 0x50], DSV41_DSPARK_BLOCK
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 2       ; mode = 2 (hc_post)
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov edx, DSV41_DSPARK_BLOCK * 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; 3i. mHC Pre-FFN + Gate logits (E=128) + Router top-3 + Shared expert
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_a_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_post_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_comb_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_b_va]
    mov [rax + 0x28], rdx
    mov rdx, [r15 + Dsv41Layer.hc_ffn_fn + Dsv41DenseRef.gpu_va]
    mov [rax + 0x30], rdx
    mov rdx, [r15 + Dsv41Layer.hc_ffn_scale + Dsv41DenseRef.gpu_va]
    mov [rax + 0x38], rdx
    mov rdx, [r15 + Dsv41Layer.hc_ffn_base + Dsv41DenseRef.gpu_va]
    mov [rax + 0x40], rdx
    mov rdx, [r15 + Dsv41Layer.ffn_norm + Dsv41DenseRef.gpu_va]
    mov [rax + 0x48], rdx
    mov dword [rax + 0x50], DSV41_DSPARK_BLOCK
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 1
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.ffn_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .dr_fhc_fl
    mov edx, 1
.dr_fhc_fl:
    mov [rax + 0x64], edx
    mov dword [rax + 0x68], DSV41_RMS_EPS_F32
    mov dword [rax + 0x6C], DSV41_HC_EPS_F32
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov edx, DSV41_DSPARK_BLOCK * 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Gate logits (pf_glue mode=3, sub=0, E=128, B=5)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_router_logits_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [r15 + Dsv41Layer.gate_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov dword [rax + 0x50], DSV41_DSPARK_BLOCK
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x58], DSV41_DSPARK_EXPERTS ; 128
    mov dword [rax + 0x5C], 3
    mov dword [rax + 0x60], 0
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.gate_weight + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .dr_gw_fl
    mov edx, 1
.dr_gw_fl:
    mov [rax + 0x64], edx
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov edx, DSV41_DSPARK_BLOCK * (DSV41_DSPARK_EXPERTS / 8) * 256 ; 5 * 16 * 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Router top-3 (dspark_glue mode=3, E=128, topk=3, B=5)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_topk_ids_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_topk_w_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_router_logits_va]
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41Layer.gate_bias + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov dword [rax + 0x40], DSV41_DSPARK_BLOCK
    mov dword [rax + 0x44], DSV41_DSPARK_EXPERTS
    mov dword [rax + 0x50], 3       ; mode = 3 (router_top3)
    mov dword [rax + 0x58], DSV41_ROUTED_SCALE_F32
    mov rdi, [rbx + Dsv41Ctx.k_dspark_glue]
    mov rsi, rax
    mov edx, 256                    ; 1 WG covers up to 8 tokens
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Shared expert w1 + w3 overlapped in disjoint split_buf slices (0 KiB, 512 KiB)
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w1]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_shexp_gate_va]
    mov r8d, (1 << 16) | DSV41_DSPARK_BLOCK
    mov r9d, (0x00 << 16) | 4
    call ds_spec1_batch_s1

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w3]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_shexp_up_va]
    mov r8d, DSV41_DSPARK_BLOCK     ; barrier=0
    mov r9d, (0x80 << 16) | 4       ; off=512 KiB
    call ds_spec1_batch_s1

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w1]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_gate_va]
    mov ecx, (1 << 16) | DSV41_DSPARK_BLOCK
    mov r8d, (0x00 << 16) | 4
    call ds_spec1_batch_s2

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w3]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_up_va]
    mov ecx, DSV41_DSPARK_BLOCK     ; barrier=0
    mov r8d, (0x80 << 16) | 4
    call ds_spec1_batch_s2

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_gate_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_up_va]
    mov [rax + 0x10], rdx
    mov dword [rax + 0x50], DSV41_DSPARK_BLOCK
    mov dword [rax + 0x54], DSV41_MOE_INTER
    mov dword [rax + 0x5C], 5
    mov dword [rax + 0x60], 0       ; swiglu_clamp
    mov dword [rax + 0x68], DSV41_SWIGLU_LIMIT_F32
    mov edx, DSV41_DSPARK_BLOCK * (DSV41_MOE_INTER / 4)
    add edx, 255
    and edx, ~255
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w2]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_gate_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_shexp_out_va]
    mov r8d, DSV41_DSPARK_BLOCK
    mov r9d, 3
    call ds_spec1_batch

    ; Sync GPU to read 15 topk_ids on host and deduplicate resident MTP experts
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    ; Deduplicate ds_topk_ids[5, 3] -> uniq_ids, uniq_mask, uniq_slots (n_uniq <= 15)
    mov r8, [rbx + Dsv41Ctx.uniq_ids_va]
    mov r9, [rbx + Dsv41Ctx.uniq_mask_va]
    mov r10, [rbx + Dsv41Ctx.uniq_slots_va]
    mov r11, [rbx + Dsv41Ctx.ds_topk_ids_va]
    xor r12d, r12d                  ; n_uniq = 0
    xor ecx, ecx                    ; tok = 0..4
.dr_dd_t:
    cmp ecx, DSV41_DSPARK_BLOCK
    jae .dr_dd_done
    xor edx, edx                    ; slot = 0..2
.dr_dd_s:
    cmp edx, DSV41_DSPARK_TOP_K
    jae .dr_dd_tnx
    mov eax, ecx
    imul eax, eax, DSV41_DSPARK_TOP_K
    add eax, edx
    mov esi, [r11 + rax*4]          ; expert e (0..127)
    ; Search existing u = 0 .. n_uniq - 1
    xor edi, edi
.dr_dd_f:
    cmp edi, r12d
    jae .dr_dd_new
    cmp [r8 + rdi*4], esi
    je .dr_dd_hit
    inc edi
    jmp .dr_dd_f
.dr_dd_new:
    mov [r8 + r12*4], esi
    mov dword [r9 + r12*4], 0
    mov dword [r10 + r12*4], 0
    mov edi, r12d
    inc r12d
.dr_dd_hit:
    ; uniq_mask[u] |= (1 << tok); uniq_slots[u] |= (slot << (tok * 4))
    mov eax, 1
    shl eax, cl
    or [r9 + rdi*4], eax
    push rcx
    shl ecx, 2
    mov eax, edx
    shl eax, cl
    or [r10 + rdi*4], eax
    pop rcx
    inc edx
    jmp .dr_dd_s
.dr_dd_tnx:
    inc ecx
    jmp .dr_dd_t

.dr_dd_done:
    mov [rsp + 0x20], r12d          ; n_uniq
    ; Populate resident MTP expert pointer & rate tables for u = 0 .. n_uniq - 1
    mov rbp, [rsp + 0x18]
    lea r13, [r15 + Dsv41Layer.rate_groups] ; rg0
    movzx esi, word [r13 + Dsv41RateGroup.n_gate] ; 32
    mov rax, rsi
    imul rax, rax, DSV41_TRELLIS_BYTES_PER_N      ; per-expert trellis stride (2949120)
    mov [rsp + 0x28], rax

    xor ecx, ecx
.dr_pt_lp:
    cmp ecx, r12d
    jae .dr_pt_term
    mov r8, [rbx + Dsv41Ctx.uniq_ids_va]
    mov r8d, [r8 + rcx*4]           ; e (0..127)
    mov r9, r8
    imul r9, [rsp + 0x28]           ; e * expert_tr_stride

    mov r10, [rbp + Dsv41PackIndex.dspark + Dsv41DsparkIndex.mtp_expert_gate_tr_va + r14*8]
    add r10, r9
    mov rdx, [rbx + Dsv41Ctx.gate_ptrs_va]
    mov [rdx + rcx*8], r10

    mov r10, [rbp + Dsv41PackIndex.dspark + Dsv41DsparkIndex.mtp_expert_up_tr_va + r14*8]
    add r10, r9
    mov rdx, [rbx + Dsv41Ctx.up_ptrs_va]
    mov [rdx + rcx*8], r10

    mov r10, [rbp + Dsv41PackIndex.dspark + Dsv41DsparkIndex.mtp_expert_dn_tr_va + r14*8]
    add r10, r9
    mov rdx, [rbx + Dsv41Ctx.dn_ptrs_va]
    mov [rdx + rcx*8], r10

    movzx eax, word [r13 + Dsv41RateGroup.n_gate]
    mov rdx, [rbx + Dsv41Ctx.gate_n_va]
    mov [rdx + rcx*4], eax
    movzx eax, word [r13 + Dsv41RateGroup.n_up]
    mov rdx, [rbx + Dsv41Ctx.up_n_va]
    mov [rdx + rcx*4], eax
    movzx eax, word [r13 + Dsv41RateGroup.n_dn]
    mov rdx, [rbx + Dsv41Ctx.dn_n_va]
    mov [rdx + rcx*4], eax

    imul rax, r8, DSV41_SUH_GATE_BYTES
    imul r9,  r8, DSV41_SVH_GATE_BYTES

    mov r10, [r13 + Dsv41RateGroup.gate_suh_va]
    add r10, rax
    mov rdx, [rbx + Dsv41Ctx.gate_suh_ptrs_va]
    mov [rdx + rcx*8], r10
    mov r10, [r13 + Dsv41RateGroup.gate_svh_va]
    add r10, r9
    mov rdx, [rbx + Dsv41Ctx.gate_svh_ptrs_va]
    mov [rdx + rcx*8], r10

    mov r10, [r13 + Dsv41RateGroup.up_suh_va]
    add r10, rax
    mov rdx, [rbx + Dsv41Ctx.up_suh_ptrs_va]
    mov [rdx + rcx*8], r10
    mov r10, [r13 + Dsv41RateGroup.up_svh_va]
    add r10, r9
    mov rdx, [rbx + Dsv41Ctx.up_svh_ptrs_va]
    mov [rdx + rcx*8], r10

    mov r10, [r13 + Dsv41RateGroup.dn_suh_va]
    add r10, r9
    mov rdx, [rbx + Dsv41Ctx.dn_suh_ptrs_va]
    mov [rdx + rcx*8], r10
    mov r10, [r13 + Dsv41RateGroup.dn_svh_va]
    add r10, rax
    mov rdx, [rbx + Dsv41Ctx.dn_svh_ptrs_va]
    mov [rdx + rcx*8], r10

    inc ecx
    jmp .dr_pt_lp

.dr_pt_term:
    mov rdx, [rbx + Dsv41Ctx.gate_ptrs_va]
    mov qword [rdx + r12*8], 0
    mov rdx, [rbx + Dsv41Ctx.dn_ptrs_va]
    mov qword [rdx + r12*8], 0
    mov rdx, [rbx + Dsv41Ctx.uniq_mask_va]
    mov dword [rdx + r12*4], 0
    sfence

    ; 3j. Resident deduplicated PAIR1 MoE GU (B=5, topk=3, n_uniq)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_moe_mid_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.gate_ptrs_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.up_ptrs_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.gate_suh_ptrs_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.gate_svh_ptrs_va]
    mov [rax + 0x28], rdx
    mov rdx, [rbx + Dsv41Ctx.up_suh_ptrs_va]
    mov [rax + 0x30], rdx
    mov rdx, [rbx + Dsv41Ctx.up_svh_ptrs_va]
    mov [rax + 0x38], rdx
    mov rdx, [rbx + Dsv41Ctx.gate_n_va]
    mov [rax + 0x40], rdx
    mov rdx, [rbx + Dsv41Ctx.up_n_va]
    mov [rax + 0x48], rdx
    mov rdx, [rbx + Dsv41Ctx.uniq_mask_va]
    mov [rax + 0x50], rdx
    mov rdx, [rbx + Dsv41Ctx.uniq_slots_va]
    mov [rax + 0x58], rdx
    mov rdx, [rbx + Dsv41Ctx.pair1_table_va]
    mov [rax + 0x60], rdx
    mov dword [rax + 0x68], DSV41_HIDDEN
    mov dword [rax + 0x6C], DSV41_MOE_INTER
    mov dword [rax + 0x70], DSV41_DSPARK_TOP_K  ; topk = 3
    mov dword [rax + 0x74], STQ_TILE_ORDER_PM   ; pair_major | w16
    mov dword [rax + 0x78], DSV41_SWIGLU_LIMIT_F32
    mov edx, [rsp + 0x20]                       ; n_uniq
    imul edx, edx, 18 * 256                     ; n_uniq * (2304/128) * 256
    mov rdi, [rbx + Dsv41Ctx.k_moe_gu]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 4096
    mov r9d, 1                      ; resident MTP experts + uncached GTT ptrs
    call kfd_enqueue

    ; 3k. Resident deduplicated PAIR1 MoE DN (B=5, topk=3, split_u=4)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_split_buf_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_moe_mid_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_topk_w_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.dn_ptrs_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.dn_suh_ptrs_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.dn_svh_ptrs_va]
    mov [rax + 0x28], rdx
    mov rdx, [rbx + Dsv41Ctx.dn_n_va]
    mov [rax + 0x30], rdx
    mov rdx, [rbx + Dsv41Ctx.uniq_mask_va]
    mov [rax + 0x38], rdx
    mov rdx, [rbx + Dsv41Ctx.uniq_slots_va]
    mov [rax + 0x40], rdx
    mov rdx, [rbx + Dsv41Ctx.pair1_table_va]
    mov [rax + 0x48], rdx
    mov dword [rax + 0x50], DSV41_MOE_INTER
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x58], DSV41_DSPARK_BLOCK  ; n_tok = 5
    mov dword [rax + 0x5C], DSV41_DSPARK_TOP_K  ; topk = 3
    mov dword [rax + 0x60], 4                   ; split_u = 4
    mov dword [rax + 0x64], STQ_TILE_ORDER_PM
    mov edx, [rsp + 0x20]
    mov [rax + 0x68], edx                       ; num_uniq
    mov rdi, [rbx + Dsv41Ctx.k_moe_dn]
    mov rsi, rax
    mov edx, 4 * 40 * 256
    mov ecx, 256
    mov r8d, 4096
    mov r9d, 1
    call kfd_enqueue

    ; Reduce split_u=4 + accumulate into ds_vfy_shexp_out_va (flags=1)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_out_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_split_buf_va]
    mov [rax + 0x08], rdx
    mov dword [rax + 0x10], DSV41_DSPARK_BLOCK * DSV41_HIDDEN
    mov dword [rax + 0x14], 4
    mov dword [rax + 0x18], DSV41_DSPARK_BLOCK * DSV41_HIDDEN * 4
    mov dword [rax + 0x1C], 1                   ; accumulate
    mov edx, DSV41_DSPARK_BLOCK * DSV41_HIDDEN
    add edx, 1023
    shr edx, 10
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_split_reduce]
    mov rsi, rax
    mov ecx, 256
    xor r8d, r8d
    mov r9d, 1
    call kfd_enqueue

    ; mHC Post-FFN (pf_glue mode=2, B=5)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_out_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_post_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_comb_va]
    mov [rax + 0x20], rdx
    mov dword [rax + 0x50], DSV41_DSPARK_BLOCK
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 2
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov edx, DSV41_DSPARK_BLOCK * 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    inc r14d
    jmp .dr_stage_lp

    ; ========================================================================
    ; 4. Final collapse + ds.norm + trunk lm_head (B=5) + 5 Markov steps
    ; ========================================================================
.dr_head:
    ; 4a. Collapse -> ds_hout[5, 5120] AND ds.norm -> ds_vfy_h_norm[5, 5120]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x00], rdx           ; out_norm
    mov rdx, [rbx + Dsv41Ctx.ds_hout_va]
    mov [rax + 0x08], rdx           ; out_hout (un-normed for confidence head!)
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x10], rdx           ; in_x [5, 4, 5120]
    mov rdx, [rbx + Dsv41Ctx.ds_final_norm_f32_va]
    mov [rax + 0x18], rdx           ; norm_w (f32)
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_a_va]
    mov [rax + 0x20], rdx           ; cpre [5, 4]
    mov dword [rax + 0x40], DSV41_DSPARK_BLOCK
    mov dword [rax + 0x44], DSV41_HIDDEN
    mov dword [rax + 0x50], 1       ; mode = 1
    mov dword [rax + 0x54], 1       ; f32 norm_w
    mov dword [rax + 0x58], DSV41_RMS_EPS_F32
    mov rdi, [rbx + Dsv41Ctx.k_dspark_glue]
    mov rsi, rax
    mov edx, DSV41_DSPARK_BLOCK * 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; 4b. Trunk lm_head (SPEC1 n=96, 5120 -> 129280, B=5, sk=1) -> ds_logits[5, 129280]
    mov rbp, [rsp + 0x18]
    mov rdi, rbx
    lea rsi, [rbp + Dsv41PackIndex.globals + Dsv41Globals.lm_head]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.ds_logits_va]
    mov r8d, DSV41_DSPARK_BLOCK
    mov r9d, 1
    call ds_spec1_batch

    ; 4c. 5 GPU-chained Markov + confidence + argmax steps (ZERO host sync between steps!)
    xor r14d, r14d                  ; k = 0..4
.dr_mk_lp:
    cmp r14d, DSV41_DSPARK_BLOCK
    jae .dr_sync

    ; Mode 0: score + block argmax + WG0 confidence
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_logits_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbp + Dsv41PackIndex.dspark + Dsv41DsparkIndex.markov_head + Dsv41DenseRef.gpu_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbp + Dsv41PackIndex.dspark + Dsv41DsparkIndex.markov_embed + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_prev_tok_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_hout_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_conf_f32_va]
    mov [rax + 0x28], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_mk_pval_va]
    mov [rax + 0x30], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_mk_pidx_va]
    mov [rax + 0x38], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_picks_va]
    mov [rax + 0x40], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_conf_out_va]
    mov [rax + 0x48], rdx
    mov dword [rax + 0x50], DSV41_VOCAB
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov [rax + 0x58], r14d          ; step = k
    mov dword [rax + 0x5C], 0       ; mode = 0
    mov rdi, [rbx + Dsv41Ctx.k_dspark_markov]
    mov rsi, rax
    mov edx, ((DSV41_VOCAB + 255) / 256) * 256 ; 505 * 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Mode 1: global argmax -> picks_out[k] AND prev_tok_ptr[0]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_prev_tok_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_mk_pval_va]
    mov [rax + 0x30], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_mk_pidx_va]
    mov [rax + 0x38], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_picks_va]
    mov [rax + 0x40], rdx
    mov dword [rax + 0x50], (DSV41_VOCAB + 255) / 256 ; 505
    mov [rax + 0x58], r14d          ; step = k
    mov dword [rax + 0x5C], 1       ; mode = 1
    mov rdi, [rbx + Dsv41Ctx.k_dspark_markov]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    inc r14d
    jmp .dr_mk_lp

.dr_sync:
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    ; Copy 5 picks and 5 confidence logits back to caller
    mov rdi, [rsp + 0x08]           ; out_picks
    mov rsi, [rbx + Dsv41Ctx.ds_picks_va]
    xor ecx, ecx
.cp_pk:
    cmp ecx, DSV41_DSPARK_BLOCK
    jae .cp_cf
    mov eax, [rsi + rcx*4]
    mov [rdi + rcx*4], eax
    inc ecx
    jmp .cp_pk
.cp_cf:
    mov rdi, [rsp + 0x10]           ; out_conf
    test rdi, rdi
    jz .dr_ok
    mov rsi, [rbx + Dsv41Ctx.ds_conf_out_va]
    xor ecx, ecx
.cp_cf_lp:
    cmp ecx, DSV41_DSPARK_BLOCK
    jae .dr_ok
    mov eax, [rsi + rcx*4]
    mov [rdi + rcx*4], eax
    inc ecx
    jmp .cp_cf_lp

.dr_ok:
    xor eax, eax
    add rsp, 88
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Export: i32 dsv41_step_verify(ctx [rdi], const u32 *tok_ids [rsi],
;                               u32 n_tok [edx], u32 pos0 [ecx],
;                               u32 *out_next_toks [r8])
; Batched 40-layer verify forward for B = n_tok in 1..8.
; Reads all 40 trunk layers ONCE for all B tokens, deduplicates MoE experts
; across all B tokens (single-read PAIR1), saves ratio-2 pending inputs &
; L37/38/39 DSpark targets, and screens+verifies all B LM-head argmaxes.
; Returns 0 on success, <0 on error.
; ============================================================================
dsv41_step_verify:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 712
    ; Stack locals (712 B + 48 B pushes + 8 B ret = 768 B = 48*16 B):
    ;   [rsp + 0x000]: u32 B
    ;   [rsp + 0x004]: u32 pos0
    ;   [rsp + 0x008]: u64 out_next_toks
    ;   [rsp + 0x010]: u64 pack_idx
    ;   [rsp + 0x018]: u32 cur_si
    ;   [rsp + 0x01C]: u32 cur_ratio
    ;   [rsp + 0x020]: u32 max_seen
    ;   [rsp + 0x024]: u32 n_emit
    ;   [rsp + 0x028]: u32 n_uniq
    ;   [rsp + 0x02C]: u32 cur_t
    ;   [rsp + 0x030]: u64 freqs_va
    ;   [rsp + 0x038]: u32 seen_t
    ;   [rsp + 0x03C]: u32 n_blocks_t
    ;   [rsp + 0x040]: u32 use_cand_t
    ;   [rsp + 0x044]: u32 comp_ids[8] (32 B: +0x044..+0x063)
    ;   [rsp + 0x068]: u32 rec_ids[48] (192 B: +0x068..+0x127)
    ;   [rsp + 0x128]: u64 live_vas[48] (384 B: +0x128..+0x2A7)
    ;   [rsp + 0x2A8]: u64 ssd_reads_before
    ;   [rsp + 0x2B0]: u32 moe_gu_barrier (1 or 3)
    ;   [rsp + 0x2B4]: u32 _pad_vfy
    ;   [rsp + 0x2B8]: u64 eng_tab_tmp

    mov rbx, rdi
    mov [rsp + 0x000], edx          ; B
    mov [rsp + 0x004], ecx          ; pos0
    mov [rsp + 0x008], r8           ; out_next_toks
    test edx, edx
    jz .vfy_err_param
    cmp edx, 8
    ja .vfy_err_param
    lea eax, [ecx + edx]
    cmp eax, [rbx + Dsv41Ctx.max_seq]
    ja .vfy_err_seq

    mov rbp, [rbx + Dsv41Ctx.weights + Dsv41Weights.idx]
    mov [rsp + 0x010], rbp
    mov qword [rbx + Dsv41Ctx.ds_vfy_cand_active], 0
    mov dword [rbx + Dsv41Ctx.engram_async_mask], 0

    ; Copy tok_ids[0..B-1] into coherent GTT ds_tok_ids_va
    mov rdi, [rbx + Dsv41Ctx.ds_tok_ids_va]
    xor eax, eax
.vfy_cp_tok:
    cmp eax, edx
    jae .vfy_cp_done
    mov r9d, [rsi + rax*4]
    mov [rdi + rax*4], r9d
    inc eax
    jmp .vfy_cp_tok
.vfy_cp_done:
    sfence

    ; 1. Compute Engram 4-gram hashes for all B tokens + submit async io_uring reads
    cmp dword [rbx + Dsv41Ctx.engram_active_mask], 0
    je .vfy_embed

    mov r8, [rbx + Dsv41Ctx.token_map]
    mov r9, [rbx + Dsv41Ctx.ds_tok_ids_va]
    xor ecx, ecx
.vfy_tm_lp:
    cmp ecx, [rsp + 0x000]
    jae .vfy_eng_hash
    mov eax, [r9 + rcx*4]
    cmp eax, DSV41_VOCAB
    jb .vfy_tm_ok
    mov eax, DSV41_ENGRAM_PAD_ID
.vfy_tm_ok:
    mov eax, [r8 + rax*4]
    mov [rsp + 0x044 + rcx*4], eax
    inc ecx
    jmp .vfy_tm_lp

.vfy_eng_hash:
    lea rdi, [rbx + Dsv41Ctx.engram_hash]
    mov rsi, [rbx + Dsv41Ctx.hist_buf]
    mov edx, [rsp + 0x004]          ; hist_len = pos0
    lea rcx, [rsp + 0x044]          ; &comp_ids[0]
    mov r8d, [rsp + 0x000]          ; ids_len = B
    lea r9, [rbx + Dsv41Ctx.ds_engram_row_ids]
    call engram_hash_rows

    ; Tentatively write comp_ids[0..B-1] into hist_buf[pos0..pos0+B-1]
    mov r8, [rbx + Dsv41Ctx.hist_buf]
    mov edx, [rsp + 0x004]
    xor ecx, ecx
.vfy_hist_lp:
    cmp ecx, [rsp + 0x000]
    jae .vfy_eng_sub0
    mov eax, [rsp + 0x044 + rcx*4]
    lea r9d, [edx + ecx]
    mov [r8 + r9*4], eax
    inc ecx
    jmp .vfy_hist_lp

.vfy_eng_sub0:
    ; Pack & submit async Engram read for L1 (module 0)
    test dword [rbx + Dsv41Ctx.engram_active_mask], 1
    jz .vfy_eng_sub1
    cmp dword [rbx + Dsv41Ctx.n_layers], DSV41_ENGRAM_LAYER_0
    jbe .vfy_eng_sub1
    lea r8, [rbx + Dsv41Ctx.ds_engram_m_ids]
    lea rsi, [rbx + Dsv41Ctx.ds_engram_row_ids]
    xor ecx, ecx
    mov rdx, r8
.vfy_s0_b:
    cmp ecx, [rsp + 0x000]
    jae .vfy_s0_go
    mov r9, rcx
    imul r9, r9, 192
    lea r10, [rsi + r9]
    xor r11d, r11d
.vfy_s0_c:
    cmp r11d, DSV41_ENGRAM_COLS
    jae .vfy_s0_bnx
    mov eax, [r10 + r11*4]
    mov [rdx + r11*4], eax
    inc r11d
    jmp .vfy_s0_c
.vfy_s0_bnx:
    add rdx, DSV41_ENGRAM_COLS * 4
    inc ecx
    jmp .vfy_s0_b
.vfy_s0_go:
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab0]
    mov rsi, r8
    mov edx, [rsp + 0x000]
    imul edx, edx, DSV41_ENGRAM_COLS
    mov rcx, [rbx + Dsv41Ctx.ds_engram_raw_w_va]
    mov r8,  [rbx + Dsv41Ctx.ds_engram_raw_s_va]
    call engram_table_submit_async
    test eax, eax
    js .vfy_eng_sub1
    or dword [rbx + Dsv41Ctx.engram_async_mask], 1

.vfy_eng_sub1:
    ; Pack & submit async Engram read for L14 (module 1)
    test dword [rbx + Dsv41Ctx.engram_active_mask], 2
    jz .vfy_embed
    cmp dword [rbx + Dsv41Ctx.n_layers], DSV41_ENGRAM_LAYER_1
    jbe .vfy_embed
    lea r8, [rbx + Dsv41Ctx.ds_engram_m_ids]
    lea rsi, [rbx + Dsv41Ctx.ds_engram_row_ids + 24 * 4]
    xor ecx, ecx
    mov rdx, r8
.vfy_s1_b:
    cmp ecx, [rsp + 0x000]
    jae .vfy_s1_go
    mov r9, rcx
    imul r9, r9, 192
    lea r10, [rsi + r9]
    xor r11d, r11d
.vfy_s1_c:
    cmp r11d, DSV41_ENGRAM_COLS
    jae .vfy_s1_bnx
    mov eax, [r10 + r11*4]
    mov [rdx + r11*4], eax
    inc r11d
    jmp .vfy_s1_c
.vfy_s1_bnx:
    add rdx, DSV41_ENGRAM_COLS * 4
    inc ecx
    jmp .vfy_s1_b
.vfy_s1_go:
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab1]
    mov rsi, r8
    mov edx, [rsp + 0x000]
    imul edx, edx, DSV41_ENGRAM_COLS
    mov rcx, [rbx + Dsv41Ctx.ds_engram_raw_w1_va]
    mov r8,  [rbx + Dsv41Ctx.ds_engram_raw_s1_va]
    call engram_table_submit_async
    test eax, eax
    js .vfy_embed
    or dword [rbx + Dsv41Ctx.engram_async_mask], 2

    ; 2. Batched embed (pf_glue mode=0, B) -> ds_vfy_x_hc, ds_vfy_cpre_a
.vfy_embed:
    mov rbp, [rsp + 0x010]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_a_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbp + Dsv41PackIndex.globals + Dsv41Globals.embed_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbp + Dsv41PackIndex.globals + Dsv41Globals.embed_scales + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbp + Dsv41PackIndex.globals + Dsv41Globals.embed_biases + Dsv41DenseRef.gpu_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_tok_ids_va]
    mov [rax + 0x28], rdx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 0
    mov edx, ecx
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1                      ; agent BAR (uncached GTT tok_ids)
    call kfd_enqueue

    ; ========================================================================
    ; 3. 40-layer backbone loop (r14d = L, r15 = &idx->layers[L])
    ; ========================================================================
    xor r14d, r14d
.vfy_ly_lp:
    cmp r14d, [rbx + Dsv41Ctx.n_layers]
    jae .vfy_final_head

%ifndef GFX1151
    ; --pp2 cross-card hop at split_layer (Card 0 -> shared GTT -> Card 1)
    cmp dword [rbx + Dsv41Ctx.pp2], 0
    je .vfy_pp2_l20_done
    cmp r14d, [rbx + Dsv41Ctx.split_layer]
    jne .vfy_pp2_l20_done
    mov ecx, [rsp + 0x000]          ; B
    imul rcx, rcx, 81920
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov rdx, [rbx + Dsv41Ctx.hop_x_hc_va]
    mov r8d, 1
    call eng_pp2_copy
    mov ecx, [rsp + 0x000]
    shl rcx, 4
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.ds_vfy_cpre_a_va]
    mov rdx, [rbx + Dsv41Ctx.hop_cpre_a_va]
    xor r8d, r8d
    call eng_pp2_copy
    cmp dword [rbx + Dsv41Ctx.split_layer], DSV41_CED_SPLIT_LAYER
    jbe .vfy_pp2_sync0
    mov eax, [rsp + 0x004]          ; pos0
    shl rax, 10
    mov rsi, [rbx + Dsv41Ctx.comp_kv_va + 3*8]
    add rsi, rax
    mov ecx, [rsp + 0x000]          ; B
    shl rcx, 10
    mov rdi, rbx
    mov rdx, [rbx + Dsv41Ctx.hop_comp_kv3_va]
    xor r8d, r8d
    call eng_pp2_copy
    mov eax, [rsp + 0x004]
    shl rax, 8
    mov rsi, [rbx + Dsv41Ctx.idx_k_va + 3*8]
    add rsi, rax
    mov ecx, [rsp + 0x000]
    shl rcx, 8
    mov rdi, rbx
    mov rdx, [rbx + Dsv41Ctx.hop_idx_k3_va]
    xor r8d, r8d
    call eng_pp2_copy
.vfy_pp2_sync0:
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    mov edx, [rbx + Dsv41Ctx.ds_vfy_prev_pin_cnt]
    test edx, edx
    jz .vfy_pp2_sw_c1
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.ds_vfy_prev_pins]
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.ds_vfy_prev_pin_cnt], 0
.vfy_pp2_sw_c1:
    mov rdi, rbx
    mov esi, 1
    call eng_pp2_set_dev
    mov ecx, [rsp + 0x000]
    imul rcx, rcx, 81920
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_x_hc_va]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov r8d, 3                      ; GL2_ONLY INV so Card 1 reads fresh hop data
    call eng_pp2_copy
    mov ecx, [rsp + 0x000]
    shl rcx, 4
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_cpre_a_va]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_a_va]
    xor r8d, r8d
    call eng_pp2_copy
    cmp dword [rbx + Dsv41Ctx.split_layer], DSV41_CED_SPLIT_LAYER
    jbe .vfy_pp2_l20_done
    mov eax, [rsp + 0x004]          ; pos0
    shl rax, 10
    mov rdx, [rbx + Dsv41Ctx.comp_kv_va + 3*8]
    add rdx, rax
    mov ecx, [rsp + 0x000]          ; B
    shl rcx, 10
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_comp_kv3_va]
    xor r8d, r8d
    call eng_pp2_copy
    mov eax, [rsp + 0x004]
    shl rax, 8
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + 3*8]
    add rdx, rax
    mov ecx, [rsp + 0x000]
    shl rcx, 8
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_idx_k3_va]
    xor r8d, r8d
    call eng_pp2_copy
.vfy_pp2_l20_done:
%endif

    mov rbp, [rsp + 0x010]
    mov rax, r14
    imul rax, rax, Dsv41Layer_size
    lea r15, [rbp + Dsv41PackIndex.layers + rax]

    ; Resolve si (-1, 0..3), ratio (0, 1, 2), freqs_va
    mov dword [rsp + 0x018], -1
    mov dword [rsp + 0x01C], 0
    mov rax, [rbx + Dsv41Ctx.freqs_plain_va]
    mov [rsp + 0x030], rax
    cmp r14d, 2
    jb .vfy_si_done
    mov rax, [rbx + Dsv41Ctx.freqs_yarn_va]
    mov [rsp + 0x030], rax
    mov eax, [r15 + Dsv41Layer.compress_ratio]
    mov [rsp + 0x01C], eax
    cmp r14d, 8
    jb .vfy_si0
    cmp r14d, 14
    jb .vfy_si1
    cmp r14d, 20
    jb .vfy_si2
    mov dword [rsp + 0x018], 3
    jmp .vfy_si_done
.vfy_si0:
    mov dword [rsp + 0x018], 0
    jmp .vfy_si_done
.vfy_si1:
    mov dword [rsp + 0x018], 1
    jmp .vfy_si_done
.vfy_si2:
    mov dword [rsp + 0x018], 2
.vfy_si_done:

    ; Compute max_seen = (pos0 + B) / ratio, n_emit = max_seen - pos0 / ratio
    mov dword [rsp + 0x020], 0
    mov dword [rsp + 0x024], 0
    mov ecx, [rsp + 0x01C]
    test ecx, ecx
    jz .vfy_engram
    mov eax, [rsp + 0x004]
    add eax, [rsp + 0x000]
    cmp ecx, 2
    jne .vfy_ms_r1
    shr eax, 1
.vfy_ms_r1:
    mov [rsp + 0x020], eax
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .vfy_engram
    mov edx, [rsp + 0x004]
    cmp ecx, 2
    jne .vfy_ne_r1
    shr edx, 1
.vfy_ne_r1:
    sub eax, edx
    mov [rsp + 0x024], eax

    ; 3a. Batched Engram (L1 and L14)
.vfy_engram:
    cmp r14d, DSV41_ENGRAM_LAYER_0
    je .vfy_eng0
    cmp r14d, DSV41_ENGRAM_LAYER_1
    je .vfy_eng1
    jmp .vfy_target_cap

.vfy_eng0:
    test dword [rbx + Dsv41Ctx.engram_async_mask], 1
    jz .vfy_target_cap
    and dword [rbx + Dsv41Ctx.engram_async_mask], ~1
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab0]
    mov r12, [rbx + Dsv41Ctx.ds_engram_raw_w_va]
    mov r13, [rbx + Dsv41Ctx.ds_engram_raw_s_va]
    jmp .vfy_eng_run
.vfy_eng1:
    test dword [rbx + Dsv41Ctx.engram_async_mask], 2
    jz .vfy_target_cap
    and dword [rbx + Dsv41Ctx.engram_async_mask], ~2
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab1]
    mov r12, [rbx + Dsv41Ctx.ds_engram_raw_w1_va]
    mov r13, [rbx + Dsv41Ctx.ds_engram_raw_s1_va]

.vfy_eng_run:
    mov [rsp + 0x2B8], rdi
    call kfd_kick
    mov rdi, [rsp + 0x2B8]
    call engram_table_reap_async
    test eax, eax
    js .vfy_target_cap
    sfence

    ; Batched MXFP8 dequant (pf_glue mode=4, sub=0; uncached GTT -> barrier=1)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_engram_f32_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], r12
    mov [rax + 0x10], r13
    mov ecx, [rsp + 0x000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x58], 6144
    mov dword [rax + 0x5C], 4
    mov dword [rax + 0x60], 0
    mov edx, ecx
    imul edx, edx, 1536
    add edx, 255
    and edx, ~255
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1                      ; agent BAR (uncached GTT raw_w/s)
    call kfd_enqueue

    ; Batched engram_wkv (6144 -> 25600, SPEC1, sk=1)
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.engram_wkv]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_engram_f32_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_engram_kv_va]
    mov r8d, [rsp + 0x000]
    mov r9d, 1
    call ds_spec1_batch

    ; Batched engram_apply (pf_glue mode=4, sub=1)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_engram_kv_va]
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41Layer.engram_q_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [r15 + Dsv41Layer.engram_k_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x20], rdx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 4
    mov dword [rax + 0x60], 1
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.engram_q_weight + Dsv41DenseRef.dtype], DSV41_DT_BF16
    jne .vfy_efl
    mov edx, 1
.vfy_efl:
    mov [rax + 0x64], edx
    mov dword [rax + 0x68], DSV41_RMS_EPS_F32
    mov edx, ecx
    shl edx, 10                     ; B * 4 * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; 3b. Capture DSpark target mean(x_hc) when entering layers 37, 38, 39
.vfy_target_cap:
    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .vfy_attn_hc
    cmp r14d, 37
    jb .vfy_attn_hc
    cmp r14d, 39
    ja .vfy_attn_hc
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_targets_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x08], rdx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x40], ecx           ; B
    mov dword [rax + 0x44], DSV41_HIDDEN
    lea edx, [r14d - 37]
    mov [rax + 0x48], edx           ; slot 0..2
    mov dword [rax + 0x50], 0       ; mode = 0
    mov edx, ecx
    imul edx, edx, 5 * 256
    mov rdi, [rbx + Dsv41Ctx.k_dspark_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; 3c. mHC Pre-Attn (pf_glue mode=1)
.vfy_attn_hc:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_b_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_post_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_comb_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_a_va]
    mov [rax + 0x28], rdx
    mov rdx, [r15 + Dsv41Layer.hc_attn_fn + Dsv41DenseRef.gpu_va]
    mov [rax + 0x30], rdx
    mov rdx, [r15 + Dsv41Layer.hc_attn_scale + Dsv41DenseRef.gpu_va]
    mov [rax + 0x38], rdx
    mov rdx, [r15 + Dsv41Layer.hc_attn_base + Dsv41DenseRef.gpu_va]
    mov [rax + 0x40], rdx
    mov rdx, [r15 + Dsv41Layer.attn_norm + Dsv41DenseRef.gpu_va]
    mov [rax + 0x48], rdx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 1
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.attn_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .vfy_ahc_fl
    mov edx, 1
.vfy_ahc_fl:
    mov [rax + 0x64], edx
    mov dword [rax + 0x68], DSV41_RMS_EPS_F32
    mov dword [rax + 0x6C], DSV41_HC_EPS_F32
    mov edx, ecx
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; 3d. Attention Projections: wq_a, wkv, [comp_wkv], [comp_wgate]
    ;     Overlapped in disjoint ds_vfy_split_buf_va slices (0, 256, 320, 384 KiB)
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_a]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_qr_buf_va]
    mov r8d, [rsp + 0x000]
    or r8d, (1 << 16)
    mov r9d, (0x00 << 16) | 4
    call ds_spec1_batch_s1

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wkv]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_kv_in_va]
    mov r8d, [rsp + 0x000]          ; barrier=0
    mov r9d, (0x40 << 16) | 4       ; off=256 KiB
    call ds_spec1_batch_s1

    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .vfy_attn_red

    mov ecx, [rsp + 0x018]
    mov r12, [rbx + Dsv41Ctx.ds_vfy_comp_kv_in_va]
    cmp dword [rsp + 0x01C], 2
    jne .vfy_ckv_go
    mov r12, [rbx + Dsv41Ctx.ds_vfy_comp_kv_va + rcx*8]
.vfy_ckv_go:
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wkv]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov rcx, r12
    mov r8d, [rsp + 0x000]          ; barrier=0
    mov r9d, (0x50 << 16) | 4       ; off=320 KiB
    call ds_spec1_batch_s1

    cmp dword [rsp + 0x01C], 2
    jne .vfy_attn_red
    mov ecx, [rsp + 0x018]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wgate]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_comp_gate_va + rcx*8]
    mov r8d, [rsp + 0x000]          ; barrier=0
    mov r9d, (0x60 << 16) | 4       ; off=384 KiB
    call ds_spec1_batch_s1

.vfy_attn_red:
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_a]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_qr_buf_va]
    mov ecx, [rsp + 0x000]
    or ecx, (1 << 16)
    mov r8d, (0x00 << 16) | 4
    call ds_spec1_batch_s2

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wkv]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_kv_in_va]
    mov ecx, [rsp + 0x000]          ; barrier=0
    mov r8d, (0x40 << 16) | 4
    call ds_spec1_batch_s2

    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .vfy_q_norm

    mov eax, [rsp + 0x018]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_comp_kv_in_va]
    cmp dword [rsp + 0x01C], 2
    jne .vfy_ckv_red
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_comp_kv_va + rax*8]
.vfy_ckv_red:
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wkv]
    mov ecx, [rsp + 0x000]          ; barrier=0
    mov r8d, (0x50 << 16) | 4
    call ds_spec1_batch_s2

    cmp dword [rsp + 0x01C], 2
    jne .vfy_q_norm
    mov eax, [rsp + 0x018]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wgate]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_comp_gate_va + rax*8]
    mov ecx, [rsp + 0x000]          ; barrier=0
    mov r8d, (0x60 << 16) | 4
    call ds_spec1_batch_s2

    ; q_lora RMSNorm (Mode 2, n_tok = B)
.vfy_q_norm:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_qr_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rcx, r14
    imul rcx, rcx, 5120
    add rcx, [rbx + Dsv41Ctx.q_norm_f32_va]
    mov [rax + 0x18], rcx
    mov edx, [rsp + 0x004]
    mov [rax + 0x68], edx
    mov ecx, [rsp + 0x000]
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

    ; wq_b (1280 -> 32768, sk=1, B)
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_b]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_qr_buf_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_q_buf_va]
    mov r8d, [rsp + 0x000]
    mov r9d, 1
    call ds_spec1_batch

    ; Q tail-RoPE + KV ring + optional compress (Mode 0, n_tok = B)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_q_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_kv_in_va]
    mov [rax + 0x10], rdx
    mov rcx, r14
    shl rcx, 11
    add rcx, [rbx + Dsv41Ctx.kv_norm_f32_va]
    mov [rax + 0x18], rcx
    mov rcx, r14
    shl rcx, 19
    add rcx, [rbx + Dsv41Ctx.win_ring_va]
    mov [rax + 0x20], rcx
    mov rdx, [rsp + 0x030]
    mov [rax + 0x28], rdx
    mov edx, [rsp + 0x004]
    mov [rax + 0x68], edx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x6C], ecx
    mov dword [rax + 0x70], DSV41_WIN_RING_CAP
    mov dword [rax + 0x74], 0
    mov dword [rax + 0x78], 0
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32

    imul r12d, ecx, 65
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .vfy_m0_disp
    inc r12d
    mov ecx, [rsp + 0x01C]
    mov [rax + 0x74], ecx
    mov edx, [rsp + 0x018]          ; si (0..3)
    mov r8, [rbx + Dsv41Ctx.ds_vfy_comp_kv_in_va]
    cmp ecx, 2
    jne .vfy_m0_ckv
    mov r8, [rbx + Dsv41Ctx.ds_vfy_comp_kv_va + rdx*8]
.vfy_m0_ckv:
    mov [rax + 0x30], r8
    mov r8, [rbx + Dsv41Ctx.ds_vfy_latent_out_va]
    mov [rax + 0x58], r8
    mov r8, rdx
    shl r8, 11
    add r8, [rbx + Dsv41Ctx.comp_norm_f32_va]
    mov [rax + 0x40], r8
    mov r8, [rbx + Dsv41Ctx.comp_kv_va + rdx*8]
    mov [rax + 0x60], r8
    cmp ecx, 2
    jne .vfy_m0_disp
    mov r8, [rbx + Dsv41Ctx.ds_vfy_comp_gate_va + rdx*8]
    mov [rax + 0x38], r8
    mov r8, [rbx + Dsv41Ctx.pend_kv_va + rdx*8]
    mov [rax + 0x48], r8
    mov r8, [rbx + Dsv41Ctx.pend_gate_va + rdx*8]
    mov [rax + 0x50], r8

.vfy_m0_disp:
    shl r12d, 8
    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov edx, r12d
    mov ecx, 256
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    ; 3e. Sparse Indexer (INDEX_SOURCE && max_seen > 0)
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_INDEX_SOURCE
    jz .vfy_csa
    cmp dword [rsp + 0x020], 0
    je .vfy_csa

    mov r8d, [rsp + 0x024]          ; n_emit
    test r8d, r8d
    jz .vfy_idx_q
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.idx_wk]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_latent_out_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_idx_k_in_va]
    mov r9d, 4
    call ds_spec1_batch

.vfy_idx_q:
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.idx_wq_b]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_qr_buf_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_idx_q_buf_va]
    mov r8d, [rsp + 0x000]
    mov r9d, 2
    call ds_spec1_batch

    ; idx_weights_proj (pf_glue mode=3, sub=0, E=32)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_idx_w_buf_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [r15 + Dsv41Layer.idx_weights_proj + Dsv41StqLin.trellis_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x58], DSV41_INDEX_N_HEADS
    mov dword [rax + 0x5C], 3
    mov dword [rax + 0x60], 0
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.idx_weights_proj + Dsv41StqLin.dtype], DSV41_DT_F32
    jne .vfy_iwfl
    mov edx, 1
.vfy_iwfl:
    mov [rax + 0x64], edx
    mov edx, ecx
    shl edx, 10
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    xor r9d, r9d
    call kfd_enqueue

    ; Indexer Q RoPE + optional K store (Mode 1, n_tok = B)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_idx_q_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rsp + 0x030]
    mov [rax + 0x28], rdx
    mov edx, [rsp + 0x004]
    mov [rax + 0x68], edx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x6C], ecx
    mov edx, [rsp + 0x01C]
    mov [rax + 0x74], edx
    mov dword [rax + 0x78], 1
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32
    mov r12d, ecx
    shl r12d, 5
    mov edx, [rsp + 0x024]          ; n_emit
    test edx, edx
    jz .vfy_m1_disp
    add r12d, edx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_idx_k_in_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x018]
    mov rdx, rcx
    shl rdx, 9
    add rdx, [rbx + Dsv41Ctx.idx_k_norm_f32_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x20], rdx
.vfy_m1_disp:
    shl r12d, 6
    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov edx, r12d
    mov ecx, 64
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    ; Per-token causal k_dsv41_index_score_topk: t = 0 .. B-1
    mov dword [rsp + 0x02C], 0
.vfy_it_lp:
    mov r12d, [rsp + 0x02C]
    cmp r12d, [rsp + 0x000]
    jae .vfy_csa
    mov eax, [rsp + 0x004]
    add eax, r12d
    inc eax
    cmp dword [rsp + 0x01C], 2
    jne .vfy_st_r1
    shr eax, 1
.vfy_st_r1:
    test eax, eax
    jz .vfy_it_nx
    mov [rsp + 0x038], eax          ; seen_t
    mov dword [rsp + 0x03C], 0      ; n_blocks_t
    mov dword [rsp + 0x040], 0      ; use_cand_t

    test dword [r15 + Dsv41Layer.flags], DSV41_LF_CAND_SOURCE
    jnz .vfy_it_l20
    cmp byte [rbx + Dsv41Ctx.ds_vfy_cand_active + r12], 0
    jne .vfy_it_gather
    jmp .vfy_it_direct
.vfy_it_l20:
    add eax, 7
    shr eax, 3
    mov [rsp + 0x03C], eax
    cmp eax, DSV41_CAND_TOPK_BLOCKS
    jbe .vfy_it_direct
    mov dword [rsp + 0x040], 1
    mov byte [rbx + Dsv41Ctx.ds_vfy_cand_active + r12], 1

.vfy_it_direct:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 14
    add rdx, [rbx + Dsv41Ctx.ds_vfy_idx_q_buf_va]
    mov [rax + 0x08], rdx
    mov ecx, [rsp + 0x018]
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x10], rdx
    mov rdx, r12
    shl rdx, 7
    add rdx, [rbx + Dsv41Ctx.ds_vfy_idx_w_buf_va]
    mov [rax + 0x18], rdx
    cmp dword [rsp + 0x040], 0
    je .vfy_it0_nbm
    mov rdx, [rbx + Dsv41Ctx.bmax_va]
    mov [rax + 0x28], rdx
.vfy_it0_nbm:
    mov edx, [rsp + 0x038]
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
    mov r9d, 1
    call kfd_enqueue

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 11
    add rdx, [rbx + Dsv41Ctx.ds_vfy_topk_idx_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x038]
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
    mov r9d, 1
    call kfd_enqueue

    cmp dword [rsp + 0x040], 0
    je .vfy_it_nx
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.bmax_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 13
    add rdx, [rbx + Dsv41Ctx.ds_vfy_cand_blocks_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x038]
    mov [rax + 0x38], edx
    mov edx, [rsp + 0x03C]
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
    jmp .vfy_it_nx

.vfy_it_gather:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 14
    add rdx, [rbx + Dsv41Ctx.ds_vfy_idx_q_buf_va]
    mov [rax + 0x08], rdx
    mov ecx, [rsp + 0x018]
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x10], rdx
    mov rdx, r12
    shl rdx, 7
    add rdx, [rbx + Dsv41Ctx.ds_vfy_idx_w_buf_va]
    mov [rax + 0x18], rdx
    mov rdx, r12
    shl rdx, 13
    add rdx, [rbx + Dsv41Ctx.ds_vfy_cand_blocks_va]
    mov [rax + 0x20], rdx
    mov edx, [rsp + 0x038]
    mov [rax + 0x38], edx
    mov dword [rax + 0x3C], 16384
    mov dword [rax + 0x44], 1
    mov dword [rax + 0x4C], DSV41_IDX_WSCALE_F32
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 16384
    mov ecx, 256
    mov r8d, 16384
    mov r9d, 1
    call kfd_enqueue

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 13
    add rdx, [rbx + Dsv41Ctx.ds_vfy_cand_blocks_va]
    mov [rax + 0x20], rdx
    mov rdx, r12
    shl rdx, 11
    add rdx, [rbx + Dsv41Ctx.ds_vfy_topk_idx_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x038]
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
    mov r9d, 1
    call kfd_enqueue

.vfy_it_nx:
    inc dword [rsp + 0x02C]
    jmp .vfy_it_lp

    ; 3f. Batched BF16 WMMA CSA/MLA Attention (Split-K=2 for B<=6 using ds_vfy_split_buf_va!) + wo_a + wo_b + mHC Post-Attn
.vfy_csa:
    mov rdi, rbx
    call eng_alloc_karg
    mov ecx, [rsp + 0x000]          ; B
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_attn_out_va]
    cmp ecx, 6
    ja .vfy_csa_nosk
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_split_buf_va]
    mov [rax + 0x00], rdx
    add rdx, 1572864                ; partial_md at +1.5 MiB (< 2 MiB ds_vfy_split_buf_va!)
    mov [rax + 0x38], rdx
    mov dword [rax + 0x74], 1       ; split_k_shift = 1 (split_k = 2 -> B*4 WGs!)
    jmp .vfy_csa_fill
.vfy_csa_nosk:
    mov [rax + 0x00], rdx
.vfy_csa_fill:
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_q_buf_va]
    mov [rax + 0x08], rdx
    mov rcx, r14
    shl rcx, 19
    add rcx, [rbx + Dsv41Ctx.win_ring_va]
    mov [rax + 0x10], rcx
    mov rdx, [r15 + Dsv41Layer.attn_sink + Dsv41DenseRef.gpu_va]
    mov [rax + 0x28], rdx
    mov rdx, [rsp + 0x030]
    mov [rax + 0x30], rdx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x50], ecx           ; B = n_tok
    mov edx, [rsp + 0x004]
    mov [rax + 0x54], edx           ; D = pos0
    mov dword [rax + 0x58], (DSV41_WIN_RING_CAP << 16) | DSV41_SLIDING_WIN
    mov dword [rax + 0x5C], 6
    mov dword [rax + 0x60], 0
    mov dword [rax + 0x64], 1       ; (floor_pos=0 << 1) | out_grouped=1
    mov dword [rax + 0x68], DSV41_ATTN_SCALE_F32
    mov dword [rax + 0x70], 0

    mov edx, [rsp + 0x020]          ; max_seen
    test edx, edx
    jz .vfy_csa_disp
    mov r8d, [rsp + 0x018]
    mov r9, [rbx + Dsv41Ctx.comp_kv_va + r8*8]
    mov [rax + 0x18], r9
    mov r9, [rbx + Dsv41Ctx.ds_vfy_topk_idx_va]
    mov [rax + 0x20], r9
    mov [rax + 0x70], edx           ; n_comp
    mov edx, [rsp + 0x01C]          ; ratio
    shl edx, 16
    or edx, DSV41_INDEX_TOPK
    mov [rax + 0x60], edx
.vfy_csa_disp:
    mov edx, [rsp + 0x000]
    cmp edx, 6
    ja .vfy_csa_gx_nosk
    shl edx, 10                     ; (B * 2 * 2) * 256
    jmp .vfy_csa_enq
.vfy_csa_gx_nosk:
    shl edx, 9                      ; (B * 2) * 256
.vfy_csa_enq:
    mov rdi, [rbx + Dsv41Ctx.k_csa_attn_wmma]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 34304
    mov r9d, 1
    call kfd_enqueue

    cmp dword [rsp + 0x000], 6
    ja .vfy_csa_done
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_attn_out_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_split_buf_va]
    mov [rax + 0x08], rdx
    add rdx, 1572864
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41Layer.attn_sink + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [rsp + 0x030]
    mov [rax + 0x20], rdx
    mov edx, [rsp + 0x004]
    mov [rax + 0x28], edx           ; pos0
    mov ecx, [rsp + 0x000]
    mov [rax + 0x2C], ecx           ; n_tok = B
    mov dword [rax + 0x30], 2       ; split_k = 2
    mov dword [rax + 0x34], 1       ; out_grouped = 1
    mov edx, ecx
    shl edx, 14                     ; (B * 64) * 256
    mov rdi, [rbx + Dsv41Ctx.k_csa_split_merge]
    mov rsi, rax
    mov ecx, 256
    xor r8d, r8d
    mov r9d, 1
    call kfd_enqueue
.vfy_csa_done:

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wo_a]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_attn_out_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_wo_mid_va]
    mov r8d, [rsp + 0x000]
    call ds_spec1_wo_a_batch

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wo_b]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_wo_mid_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_sublayer_out_va]
    mov r8d, [rsp + 0x000]
    mov r9d, 4
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .vfy_wob
    mov r9d, 1
.vfy_wob:
    call ds_spec1_batch

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_sublayer_out_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_post_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_comb_va]
    mov [rax + 0x20], rdx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 2
    mov edx, ecx
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; 3g. mHC Pre-FFN + Gate logits + Router top-6 (sync early for NVMe overlap!)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_a_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_post_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_comb_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_b_va]
    mov [rax + 0x28], rdx
    mov rdx, [r15 + Dsv41Layer.hc_ffn_fn + Dsv41DenseRef.gpu_va]
    mov [rax + 0x30], rdx
    mov rdx, [r15 + Dsv41Layer.hc_ffn_scale + Dsv41DenseRef.gpu_va]
    mov [rax + 0x38], rdx
    mov rdx, [r15 + Dsv41Layer.hc_ffn_base + Dsv41DenseRef.gpu_va]
    mov [rax + 0x40], rdx
    mov rdx, [r15 + Dsv41Layer.ffn_norm + Dsv41DenseRef.gpu_va]
    mov [rax + 0x48], rdx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 1
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.ffn_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .vfy_fhc_fl
    mov edx, 1
.vfy_fhc_fl:
    mov [rax + 0x64], edx
    mov dword [rax + 0x68], DSV41_RMS_EPS_F32
    mov dword [rax + 0x6C], DSV41_HC_EPS_F32
    mov edx, ecx
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Gate logits (pf_glue mode=3, sub=0, E=384)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_router_logits_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [r15 + Dsv41Layer.gate_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x58], DSV41_N_EXPERTS
    mov dword [rax + 0x5C], 3
    mov dword [rax + 0x60], 0
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.gate_weight + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .vfy_gw_fl
    mov edx, 1
.vfy_gw_fl:
    mov [rax + 0x64], edx
    mov edx, ecx
    imul edx, edx, (DSV41_N_EXPERTS / 8) * 256 ; B * 48 * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Router top-6 (pf_glue mode=3, sub=1, E=384)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_topk_ids_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_topk_w_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_router_logits_va]
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41Layer.gate_bias + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x58], DSV41_N_EXPERTS
    mov dword [rax + 0x5C], 3
    mov dword [rax + 0x60], 1
    mov dword [rax + 0x68], DSV41_ROUTED_SCALE_F32
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Sync GPU -> IMMEDIATELY kick overlapped shared expert -> host unpin/dedup/prefetch/resolve!
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    ; 1. Enqueue & kick shared expert FIRST (w1 @ 0 KiB + w3 @ 512 KiB concurrent!)
    mov r12d, 4
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .vfy_sh_sk
    mov r12d, 2
.vfy_sh_sk:
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w1]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_shexp_gate_va]
    mov r8d, [rsp + 0x000]
    or r8d, (1 << 16)
    mov r9d, r12d                   ; off=0 KiB, sk=r12d
    call ds_spec1_batch_s1

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w3]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_shexp_up_va]
    mov r8d, [rsp + 0x000]          ; barrier=0 (concurrent with w1)
    mov r9d, r12d
    or r9d, (0x80 << 16)            ; off=512 KiB
    call ds_spec1_batch_s1

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w1]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_gate_va]
    mov ecx, [rsp + 0x000]
    or ecx, (1 << 16)
    mov r8d, r12d
    call ds_spec1_batch_s2

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w3]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_up_va]
    mov ecx, [rsp + 0x000]          ; barrier=0
    mov r8d, r12d
    or r8d, (0x80 << 16)
    call ds_spec1_batch_s2

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_gate_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_up_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x000]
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

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w2]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_gate_va]
    mov rcx, [rbx + Dsv41Ctx.ds_vfy_shexp_out_va]
    mov r8d, [rsp + 0x000]
    mov r9d, 3
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .vfy_sh2
    mov r9d, 1
.vfy_sh2:
    call ds_spec1_batch
    call kfd_kick

    ; 2. Deferred unpin of previous layer's experts (completed at router sync)
    mov edx, [rbx + Dsv41Ctx.ds_vfy_prev_pin_cnt]
    test edx, edx
    jz .vfy_dedup
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.ds_vfy_prev_pins]
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.ds_vfy_prev_pin_cnt], 0

    ; Deduplicate ds_topk_ids[B, 6] -> uniq_ids, uniq_mask, uniq_slots, rec_ids (n_uniq <= 48)
.vfy_dedup:
    mov r8, [rbx + Dsv41Ctx.uniq_ids_va]
    mov r9, [rbx + Dsv41Ctx.uniq_mask_va]
    mov r10, [rbx + Dsv41Ctx.uniq_slots_va]
    mov r11, [rbx + Dsv41Ctx.ds_topk_ids_va]
    xor r12d, r12d                  ; n_uniq = 0
    xor ecx, ecx                    ; tok = 0..B-1
.vfy_dd_t:
    cmp ecx, [rsp + 0x000]
    jae .vfy_dd_done
    xor edx, edx                    ; slot = 0..5
.vfy_dd_s:
    cmp edx, DSV41_TOP_K
    jae .vfy_dd_tnx
    mov eax, ecx
    imul eax, eax, DSV41_TOP_K
    add eax, edx
    mov esi, [r11 + rax*4]          ; expert e (0..383)
    xor edi, edi
.vfy_dd_f:
    cmp edi, r12d
    jae .vfy_dd_new
    cmp [r8 + rdi*4], esi
    je .vfy_dd_hit
    inc edi
    jmp .vfy_dd_f
.vfy_dd_new:
    mov [r8 + r12*4], esi
    mov dword [r9 + r12*4], 0
    mov dword [r10 + r12*4], 0
    mov edi, r12d
    inc r12d
.vfy_dd_hit:
    mov eax, 1
    shl eax, cl
    or [r9 + rdi*4], eax
    push rcx
    shl ecx, 2
    mov eax, edx
    shl eax, cl
    or [r10 + rdi*4], eax
    pop rcx
    inc edx
    jmp .vfy_dd_s
.vfy_dd_tnx:
    inc ecx
    jmp .vfy_dd_t

.vfy_dd_done:
    mov [rsp + 0x028], r12d         ; n_uniq
    ; Map uniq_ids[0..n_uniq-1] -> rec_ids = L*384 + e
    mov eax, r14d
    imul eax, eax, DSV41_N_EXPERTS
    mov r8, [rbx + Dsv41Ctx.uniq_ids_va]
    xor ecx, ecx
.vfy_mrec:
    cmp ecx, r12d
    jae .vfy_prefetch
    mov edx, [r8 + rcx*4]
    add edx, eax
    mov [rsp + 0x068 + rcx*4], edx
    mov [rbx + Dsv41Ctx.ds_vfy_prev_pins + rcx*4], edx
    inc ecx
    jmp .vfy_mrec

    ; 3. Snapshot SSD reads + prefetch + resolve n_uniq experts while GPU runs shexp!
.vfy_prefetch:
    mov rdi, rbx
    call ds_agg_ssd_reads
    mov [rsp + 0x2A8], rax

    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rsp + 0x068]
    mov edx, r12d
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
    call dsv41_weights_prefetch_batch

    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rsp + 0x068]
    mov edx, [rsp + 0x028]
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
    lea r8, [rsp + 0x128]           ; live_vas[48]
    call dsv41_weights_resolve_batch
    test eax, eax
    js .vfy_err_dispatch
    mov eax, [rsp + 0x028]
    mov [rbx + Dsv41Ctx.ds_vfy_prev_pin_cnt], eax

    ; Use barrier=3 (GL2_ONLY, no I$ flush) ONLY when SSD misses occurred; else barrier=1!
    mov rdi, rbx
    call ds_agg_ssd_reads
    mov edx, 1
    cmp rax, [rsp + 0x2A8]
    je .vfy_bar_ok
    mov edx, 3
.vfy_bar_ok:
    mov [rsp + 0x2B0], edx

    ; Populate per-unique-expert PAIR1 pointer & rate tables
    mov eax, r14d
    imul eax, eax, DSV41_N_EXPERTS
    mov r12, [rbx + Dsv41Ctx.expert_grp_tbl]
    add r12, rax
    mov r13, [rbx + Dsv41Ctx.uniq_ids_va]
    xor ecx, ecx
.vfy_ft_lp:
    cmp ecx, [rsp + 0x028]
    jae .vfy_ft_term
    mov r8d, [r13 + rcx*4]          ; e (0..383)
    movzx r9d, byte [r12 + r8]
    shl r9, 8
    lea r10, [r15 + Dsv41Layer.rate_groups + r9]
    movzx eax, word [r10 + Dsv41RateGroup.expert_start]
    sub r8d, eax                    ; e_loc

    mov r11, [rsp + 0x128 + rcx*8]  ; live_va
    mov rdx, [rbx + Dsv41Ctx.gate_ptrs_va]
    mov [rdx + rcx*8], r11
    movzx eax, word [r10 + Dsv41RateGroup.n_gate]
    mov rdx, [rbx + Dsv41Ctx.gate_n_va]
    mov [rdx + rcx*4], eax
    imul rax, rax, DSV41_TRELLIS_BYTES_PER_N
    add r11, rax
    mov rdx, [rbx + Dsv41Ctx.up_ptrs_va]
    mov [rdx + rcx*8], r11
    movzx eax, word [r10 + Dsv41RateGroup.n_up]
    mov rdx, [rbx + Dsv41Ctx.up_n_va]
    mov [rdx + rcx*4], eax
    imul rax, rax, DSV41_TRELLIS_BYTES_PER_N
    add r11, rax
    mov rdx, [rbx + Dsv41Ctx.dn_ptrs_va]
    mov [rdx + rcx*8], r11
    movzx eax, word [r10 + Dsv41RateGroup.n_dn]
    mov rdx, [rbx + Dsv41Ctx.dn_n_va]
    mov [rdx + rcx*4], eax

    imul rax, r8, DSV41_SUH_GATE_BYTES
    imul r9,  r8, DSV41_SVH_GATE_BYTES
    mov r11, [r10 + Dsv41RateGroup.gate_suh_va]
    add r11, rax
    mov rdx, [rbx + Dsv41Ctx.gate_suh_ptrs_va]
    mov [rdx + rcx*8], r11
    mov r11, [r10 + Dsv41RateGroup.gate_svh_va]
    add r11, r9
    mov rdx, [rbx + Dsv41Ctx.gate_svh_ptrs_va]
    mov [rdx + rcx*8], r11
    mov r11, [r10 + Dsv41RateGroup.up_suh_va]
    add r11, rax
    mov rdx, [rbx + Dsv41Ctx.up_suh_ptrs_va]
    mov [rdx + rcx*8], r11
    mov r11, [r10 + Dsv41RateGroup.up_svh_va]
    add r11, r9
    mov rdx, [rbx + Dsv41Ctx.up_svh_ptrs_va]
    mov [rdx + rcx*8], r11
    mov r11, [r10 + Dsv41RateGroup.dn_suh_va]
    add r11, r9
    mov rdx, [rbx + Dsv41Ctx.dn_suh_ptrs_va]
    mov [rdx + rcx*8], r11
    mov r11, [r10 + Dsv41RateGroup.dn_svh_va]
    add r11, rax
    mov rdx, [rbx + Dsv41Ctx.dn_svh_ptrs_va]
    mov [rdx + rcx*8], r11

    inc ecx
    jmp .vfy_ft_lp

.vfy_ft_term:
    mov eax, [rsp + 0x028]
    mov rdx, [rbx + Dsv41Ctx.gate_ptrs_va]
    mov qword [rdx + rax*8], 0
    mov rdx, [rbx + Dsv41Ctx.dn_ptrs_va]
    mov qword [rdx + rax*8], 0
    mov rdx, [rbx + Dsv41Ctx.uniq_mask_va]
    mov dword [rdx + rax*4], 0
    sfence

    ; Deduplicated single-read PAIR1 MoE GU (B, topk=6, n_uniq)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_moe_mid_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.gate_ptrs_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.up_ptrs_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.gate_suh_ptrs_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.gate_svh_ptrs_va]
    mov [rax + 0x28], rdx
    mov rdx, [rbx + Dsv41Ctx.up_suh_ptrs_va]
    mov [rax + 0x30], rdx
    mov rdx, [rbx + Dsv41Ctx.up_svh_ptrs_va]
    mov [rax + 0x38], rdx
    mov rdx, [rbx + Dsv41Ctx.gate_n_va]
    mov [rax + 0x40], rdx
    mov rdx, [rbx + Dsv41Ctx.up_n_va]
    mov [rax + 0x48], rdx
    mov rdx, [rbx + Dsv41Ctx.uniq_mask_va]
    mov [rax + 0x50], rdx
    mov rdx, [rbx + Dsv41Ctx.uniq_slots_va]
    mov [rax + 0x58], rdx
    mov rdx, [rbx + Dsv41Ctx.pair1_table_va]
    mov [rax + 0x60], rdx
    mov dword [rax + 0x68], DSV41_HIDDEN
    mov dword [rax + 0x6C], DSV41_MOE_INTER
    mov dword [rax + 0x70], DSV41_TOP_K
    mov dword [rax + 0x74], STQ_TILE_ORDER_PM
    mov dword [rax + 0x78], DSV41_SWIGLU_LIMIT_F32
    mov edx, [rsp + 0x028]
    imul edx, edx, 18 * 256
    mov rdi, [rbx + Dsv41Ctx.k_moe_gu]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 4096
    mov r9d, [rsp + 0x2B0]          ; 3 (GL2_ONLY) if SSD miss, else 1 (BAR)
    call kfd_enqueue

    ; Deduplicated single-read PAIR1 MoE DN (B, topk=6, split_u=6)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_split_buf_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_moe_mid_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_topk_w_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.dn_ptrs_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.dn_suh_ptrs_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.dn_svh_ptrs_va]
    mov [rax + 0x28], rdx
    mov rdx, [rbx + Dsv41Ctx.dn_n_va]
    mov [rax + 0x30], rdx
    mov rdx, [rbx + Dsv41Ctx.uniq_mask_va]
    mov [rax + 0x38], rdx
    mov rdx, [rbx + Dsv41Ctx.uniq_slots_va]
    mov [rax + 0x40], rdx
    mov rdx, [rbx + Dsv41Ctx.pair1_table_va]
    mov [rax + 0x48], rdx
    mov dword [rax + 0x50], DSV41_MOE_INTER
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov ecx, [rsp + 0x000]
    mov [rax + 0x58], ecx           ; n_tok = B
    mov dword [rax + 0x5C], DSV41_TOP_K
    mov dword [rax + 0x60], 6       ; split_u = 6
    mov dword [rax + 0x64], STQ_TILE_ORDER_PM
    mov edx, [rsp + 0x028]
    mov [rax + 0x68], edx           ; num_uniq
    mov rdi, [rbx + Dsv41Ctx.k_moe_dn]
    mov rsi, rax
    mov edx, 6 * 40 * 256
    mov ecx, 256
    mov r8d, 4096
    mov r9d, 1
    call kfd_enqueue

    ; Reduce split_u=6 + accumulate into ds_vfy_shexp_out_va (flags=1)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_out_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_split_buf_va]
    mov [rax + 0x08], rdx
    mov ecx, [rsp + 0x000]
    imul ecx, ecx, DSV41_HIDDEN
    mov [rax + 0x10], ecx           ; total_elems = B * 5120
    mov dword [rax + 0x14], 6
    lea r8d, [ecx * 4]
    mov [rax + 0x18], r8d
    mov dword [rax + 0x1C], 1       ; accumulate
    lea edx, [ecx + 1023]
    shr edx, 10
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_split_reduce]
    mov rsi, rax
    mov ecx, 256
    xor r8d, r8d
    mov r9d, 1
    call kfd_enqueue

    ; mHC Post-FFN (pf_glue mode=2, B)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_shexp_out_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_post_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_hc_comb_va]
    mov [rax + 0x20], rdx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x5C], 2
    mov edx, ecx
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    inc r14d
    jmp .vfy_ly_lp

    ; ========================================================================
    ; 4. Batched Final Head (all B rows in ONE 2-bit screen + verify pass!)
    ; ========================================================================
.vfy_final_head:
%ifndef GFX1151
    ; --pp2 cross-card return hop after L39 (Card 1 -> shared GTT -> Card 0)
    cmp dword [rbx + Dsv41Ctx.pp2], 0
    je .vfy_pp2_ret_done
    cmp dword [rbx + Dsv41Ctx.pp2_cur_dev], 0
    je .vfy_pp2_ret_done
    mov ecx, [rsp + 0x000]
    imul rcx, rcx, 81920
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov rdx, [rbx + Dsv41Ctx.hop_x_hc_va]
    mov r8d, 1
    call eng_pp2_copy
    mov ecx, [rsp + 0x000]
    shl rcx, 4
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.ds_vfy_cpre_a_va]
    mov rdx, [rbx + Dsv41Ctx.hop_cpre_a_va]
    xor r8d, r8d
    call eng_pp2_copy
    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .vfy_pp2_ret_sync
    mov ecx, [rsp + 0x000]
    imul rcx, rcx, 15360 * 4
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.ds_targets_va]
    mov rdx, [rbx + Dsv41Ctx.hop_ds_targets_va]
    xor r8d, r8d
    call eng_pp2_copy
.vfy_pp2_ret_sync:
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    mov edx, [rbx + Dsv41Ctx.ds_vfy_prev_pin_cnt]
    test edx, edx
    jz .vfy_pp2_sw_c0
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.ds_vfy_prev_pins]
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.ds_vfy_prev_pin_cnt], 0
.vfy_pp2_sw_c0:
    mov rdi, rbx
    xor esi, esi
    call eng_pp2_set_dev
    mov ecx, [rsp + 0x000]
    imul rcx, rcx, 81920
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_x_hc_va]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov r8d, 3                      ; GL2_ONLY INV so Card 0 reads fresh hop data
    call eng_pp2_copy
    mov ecx, [rsp + 0x000]
    shl rcx, 4
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_cpre_a_va]
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_a_va]
    xor r8d, r8d
    call eng_pp2_copy
    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .vfy_pp2_ret_done
    mov ecx, [rsp + 0x000]
    imul rcx, rcx, 15360 * 4
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_ds_targets_va]
    mov rdx, [rbx + Dsv41Ctx.ds_targets_va]
    xor r8d, r8d
    call eng_pp2_copy
.vfy_pp2_ret_done:
%endif

    cmp qword [rsp + 0x008], 0      ; out_next_toks == NULL?
    je .vfy_sync_unpin

    mov rbp, [rsp + 0x010]
    ; 4a. Collapse + final_norm (dspark_glue mode=1, B) -> ds_vfy_h_norm[B, 5120]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x00], rdx
    mov qword [rax + 0x08], 0
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbp + Dsv41PackIndex.globals + Dsv41Globals.final_norm + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_cpre_a_va]
    mov [rax + 0x20], rdx
    mov ecx, [rsp + 0x000]
    mov [rax + 0x40], ecx
    mov dword [rax + 0x44], DSV41_HIDDEN
    mov dword [rax + 0x50], 1
    xor edx, edx
    cmp byte [rbp + Dsv41PackIndex.globals + Dsv41Globals.final_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .vfy_fn_fl
    mov edx, 1
.vfy_fn_fl:
    mov [rax + 0x54], edx
    mov dword [rax + 0x58], DSV41_RMS_EPS_F32
    mov edx, ecx
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_dspark_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; 4b. 2-bit screen + exact SPEC1 n=96 verify for all B rows (if active)
    cmp dword [rbx + Dsv41Ctx.head_screen_active], 0
    je .vfy_full_head

    ; Stage 1: k_stq_head_screen_2bit(B)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_head_pval_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_head_pidx_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.head_w2bit_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x18], rdx
    mov dword [rax + 0x20], DSV41_VOCAB
    mov dword [rax + 0x24], DSV41_HIDDEN
    mov ecx, [rsp + 0x000]
    mov [rax + 0x28], ecx           ; n_tok = B
    mov rdi, [rbx + Dsv41Ctx.k_head_screen_2bit]
    mov rsi, rax
    mov edx, DSV41_HEAD_CHUNKS * 128
    mov ecx, 128
    mov r8d, 2048
    mov r9d, 1
    call kfd_enqueue

    ; Stage 2: k_stq_head_pick_toph (mode=0, B)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_head_hot_va]
    mov [rax + 0x00], rdx
    mov qword [rax + 0x08], 0
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_head_pval_va]
    mov [rax + 0x10], rdx
    mov qword [rax + 0x18], 0
    mov dword [rax + 0x20], DSV41_HEAD_CHUNKS
    mov dword [rax + 0x24], DSV41_HEAD_SCREEN_H
    mov ecx, [rsp + 0x000]
    mov [rax + 0x28], ecx
    mov dword [rax + 0x2C], 0
    mov edx, ecx
    shl edx, 5                      ; B * 32
    mov rdi, [rbx + Dsv41Ctx.k_head_pick_toph]
    mov rsi, rax
    mov ecx, 32
    mov r8d, 8192
    mov r9d, 1
    call kfd_enqueue

    ; Stage 3: k_stq_head_verify_n96 (H=64, B)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_head_vval_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_head_vidx_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_head_hot_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbp + Dsv41PackIndex.globals + Dsv41Globals.lm_head + Dsv41StqLin.trellis_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbp + Dsv41PackIndex.globals + Dsv41Globals.lm_head + Dsv41StqLin.suh_va]
    mov [rax + 0x28], rdx
    mov rdx, [rbp + Dsv41PackIndex.globals + Dsv41Globals.lm_head + Dsv41StqLin.svh_va]
    mov [rax + 0x30], rdx
    mov dword [rax + 0x38], DSV41_VOCAB
    mov dword [rax + 0x3C], DSV41_HIDDEN
    mov dword [rax + 0x40], DSV41_HEAD_SCREEN_H
    mov ecx, [rsp + 0x000]
    mov [rax + 0x44], ecx
    lea r11, [ds_tbl_spec1_w15]
    mov edx, [r11 + ((96 - 16) / 2) * 8 + 0]
    mov [rax + 0x48], edx
    mov edx, [r11 + ((96 - 16) / 2) * 8 + 4]
    mov [rax + 0x4C], edx
    mov dword [rax + 0x50], STQ_WIN_W15_MASK
    mov dword [rax + 0x54], STQ_TILE_ORDER_PACK
    mov edx, ecx
    imul edx, edx, DSV41_HEAD_SCREEN_H * 256
    mov rdi, [rbx + Dsv41Ctx.k_head_verify_n96]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 4096
    mov r9d, 1
    call kfd_enqueue

    ; Stage 4: k_stq_head_pick_toph (mode=1, B) -> ds_picks_va[0..B-1]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_picks_va]
    mov [rax + 0x00], rdx
    mov qword [rax + 0x08], 0
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_head_vval_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_head_vidx_va]
    mov [rax + 0x18], rdx
    mov dword [rax + 0x20], DSV41_HEAD_SCREEN_H
    mov dword [rax + 0x24], 1
    mov ecx, [rsp + 0x000]
    mov [rax + 0x28], ecx
    mov dword [rax + 0x2C], 1
    mov edx, ecx
    shl edx, 5
    mov rdi, [rbx + Dsv41Ctx.k_head_pick_toph]
    mov rsi, rax
    mov ecx, 32
    mov r8d, 8192
    mov r9d, 1
    call kfd_enqueue
    jmp .vfy_sync_unpin

.vfy_full_head:
    ; Fallback when --no-head-screen: per-row full lm_head + argmax
    xor r14d, r14d
.vfy_fh_lp:
    cmp r14d, [rsp + 0x000]
    jae .vfy_sync_unpin
    mov rdi, rbx
    lea rsi, [rbp + Dsv41PackIndex.globals + Dsv41Globals.lm_head]
    mov rdx, r14
    imul rdx, rdx, DSV41_HIDDEN * 4
    add rdx, [rbx + Dsv41Ctx.ds_vfy_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.logits_buf_va]
    mov r8d, 1
    mov r9d, 1
    call ds_spec1_batch

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.argmax_pval_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.argmax_pidx_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.logits_buf_va]
    mov [rax + 0x10], rdx
    mov dword [rax + 0x28], DSV41_VOCAB
    mov dword [rax + 0x2C], 1
    mov rdi, [rbx + Dsv41Ctx.k_rms_argmax]
    mov rsi, rax
    mov edx, 65536
    mov ecx, 256
    mov r8d, 2048
    mov r9d, 1
    call kfd_enqueue

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, r14
    shl rdx, 2
    add rdx, [rbx + Dsv41Ctx.ds_picks_va]
    mov [rax + 0x00], rdx
    mov qword [rax + 0x08], 0
    mov rdx, [rbx + Dsv41Ctx.argmax_pval_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.argmax_pidx_va]
    mov [rax + 0x18], rdx
    mov dword [rax + 0x28], 256
    mov dword [rax + 0x2C], 2
    mov rdi, [rbx + Dsv41Ctx.k_rms_argmax]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 2048
    mov r9d, 1
    call kfd_enqueue
    inc r14d
    jmp .vfy_fh_lp

.vfy_sync_unpin:
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    mov edx, [rbx + Dsv41Ctx.ds_vfy_prev_pin_cnt]
    test edx, edx
    jz .vfy_read_out
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.ds_vfy_prev_pins]
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.ds_vfy_prev_pin_cnt], 0

.vfy_read_out:
    mov rdi, [rsp + 0x008]
    test rdi, rdi
    jz .vfy_ok
    mov rsi, [rbx + Dsv41Ctx.ds_picks_va]
    xor ecx, ecx
.vfy_ro_lp:
    cmp ecx, [rsp + 0x000]
    jae .vfy_ok
    mov eax, [rsi + rcx*4]
    mov [rdi + rcx*4], eax
    inc ecx
    jmp .vfy_ro_lp

.vfy_ok:
    xor eax, eax
    jmp .vfy_ret
.vfy_err_param:
    mov eax, DSV41_ENG_ERR_PARAM
    jmp .vfy_ret
.vfy_err_seq:
    mov eax, DSV41_ENG_ERR_SEQ
    jmp .vfy_ret
.vfy_err_dispatch:
%ifndef GFX1151
    mov rdi, rbx
    xor esi, esi
    call eng_pp2_set_dev
%endif
    test dword [rbx + Dsv41Ctx.engram_async_mask], 1
    jz .vfy_err_reap1
    and dword [rbx + Dsv41Ctx.engram_async_mask], ~1
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab0]
    call engram_table_reap_async
.vfy_err_reap1:
    test dword [rbx + Dsv41Ctx.engram_async_mask], 2
    jz .vfy_err_dret
    and dword [rbx + Dsv41Ctx.engram_async_mask], ~2
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab1]
    call engram_table_reap_async
.vfy_err_dret:
    mov eax, DSV41_ENG_ERR_DISPATCH
.vfy_ret:
    add rsp, 712
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Export: void dsv41_dspark_finish_verify(ctx [rdi], u32 pos0 [esi],
;                                         u32 n_tok [edx], u32 accepted [ecx])
; Keeps keep = accepted + 1 rows (1..n_tok):
;   1. If keep < n_tok and ((pos0 + keep) & 1) == 1: restores ratio-2
;      pend_kv[0..2] & pend_gate[0..2] from saved row (keep - 1).
;   2. Commits the keep accepted rows' L37/38/39 targets to ds_win_ring[0..2].
; ============================================================================
dsv41_dspark_finish_verify:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi                    ; ctx
    mov r12d, esi                   ; pos0
    mov r13d, edx                   ; n_tok (R)
    lea r14d, [ecx + 1]             ; keep = accepted + 1

    ; Check if ratio-2 pending rollback is required
    cmp r14d, r13d
    jae .fv_commit
    lea eax, [r12d + r14d]          ; end = pos0 + keep
    test eax, 1
    jz .fv_commit

    ; Copy row (keep - 1) of ds_vfy_comp_{kv,gate}_va[si] -> pend_{kv,gate}_va[si]
    lea r15d, [r14d - 1]
    shl r15, 11                     ; (keep - 1) * 512 * 4 = (keep - 1) * 2048
    xor ecx, ecx                    ; si = 0, 1, 2
.fv_rb_lp:
    cmp ecx, 3
    jae .fv_commit
    push rcx

    mov rdi, rbx
    call eng_alloc_karg
    pop rcx
    push rcx
    mov rdx, [rbx + Dsv41Ctx.pend_kv_va + rcx*8]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_comp_kv_va + rcx*8]
    add rdx, r15
    mov [rax + 0x08], rdx
    mov dword [rax + 0x44], DSV41_HEAD_DIM
    mov dword [rax + 0x50], 4       ; mode = 4 (copy)
    mov rdi, [rbx + Dsv41Ctx.k_dspark_glue]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    mov rdi, rbx
    call eng_alloc_karg
    pop rcx
    push rcx
    mov rdx, [rbx + Dsv41Ctx.pend_gate_va + rcx*8]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.ds_vfy_comp_gate_va + rcx*8]
    add rdx, r15
    mov [rax + 0x08], rdx
    mov dword [rax + 0x44], DSV41_HEAD_DIM
    mov dword [rax + 0x50], 4
    mov rdi, [rbx + Dsv41Ctx.k_dspark_glue]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 256
    xor r9d, r9d
    call kfd_enqueue

    pop rcx
    inc ecx
    jmp .fv_rb_lp

.fv_commit:
    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .fv_sync
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.ds_targets_va]
    mov edx, r14d                   ; keep
    mov ecx, r12d                   ; pos0
    call dsv41_dspark_commit_main

.fv_sync:
    ; Pipeline commit_main asynchronously into the next round's draft/step!
    call kfd_kick
    xor eax, eax

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: ds_sigmoid_f64(xmm0 = x) -> xmm0 = 1 / (1 + exp(-x))
; Zero-libc SSE2 implementation via 2^k * poly(f), accurate to ~1e-6.
; ============================================================================
ds_sigmoid_f64:
    ; Compute y = -x, clamped to [-20, 20]
    xorpd xmm1, xmm1
    subsd xmm1, xmm0                ; y = -x
    minsd xmm1, [ds_f64_clamp_hi]
    maxsd xmm1, [ds_f64_clamp_lo]

    ; z = y * log2(e) = n + f, |f| <= 0.5
    mulsd xmm1, [ds_f64_log2e]
    cvtsd2si rax, xmm1              ; n = round(z)
    cvtsi2sd xmm2, rax
    subsd xmm1, xmm2                ; f = z - n

    ; 2^f ≈ 1 + f*(ln2 + f*(c2 + f*(c3 + f*(c4 + f*c5))))
    movsd xmm3, [ds_f64_c5]
    mulsd xmm3, xmm1
    addsd xmm3, [ds_f64_c4]
    mulsd xmm3, xmm1
    addsd xmm3, [ds_f64_c3]
    mulsd xmm3, xmm1
    addsd xmm3, [ds_f64_c2]
    mulsd xmm3, xmm1
    addsd xmm3, [ds_f64_ln2]
    mulsd xmm3, xmm1
    addsd xmm3, [ds_f64_one]

    ; Scale by 2^n via IEEE-754 exponent
    add rax, 1023
    shl rax, 52
    movq xmm4, rax
    mulsd xmm3, xmm4                ; exp(-x)
    addsd xmm3, [ds_f64_one]        ; 1 + exp(-x)
    movsd xmm0, [ds_f64_one]
    divsd xmm0, xmm3                ; sigmoid(x)
    ret

; ============================================================================
; Export: u32 dsv41_dspark_choose_width(ctx [rdi], const f32 *conf [rsi],
;                                       u32 max_r [edx]) -> eax (R in 1..max_r)
; Chooses R maximizing E[tokens(R)] / (plain_ms + step_ms*(R-1) + draft_ms).
; ============================================================================
dsv41_dspark_choose_width:
    push rbx
    push r12
    push r13
    sub rsp, 48
    mov rbx, rdi
    mov r12, rsi                    ; conf[0..4]
    mov r13d, edx                   ; max_r (1..6)

    cmp r13d, 1
    jbe .cw_ret1

    ; Fixed-R override if --mtp-fixed-r was specified
    mov eax, [rbx + Dsv41Ctx.ds_fixed_r]
    test eax, eax
    jz .cw_adapt
    cmp eax, r13d
    cmova eax, r13d
    jmp .cw_ret

.cw_adapt:
    ; R = 1 baseline: E = 1.0, cost = plain + draft, rate = 1.0 / cost
    movsd xmm0, [ds_f64_one]
    movsd [rsp + 0], xmm0           ; cum_p = 1.0
    movsd [rsp + 8], xmm0           ; E = 1.0
    movsd xmm1, [rbx + Dsv41Ctx.ds_ema_plain_ms]
    addsd xmm1, [rbx + Dsv41Ctx.ds_ema_draft_ms]
    divsd xmm0, xmm1
    movsd [rsp + 16], xmm0          ; best_rate
    mov dword [rsp + 24], 1         ; best_r = 1

    mov ecx, 2                      ; r = 2 .. max_r
.cw_lp:
    cmp ecx, r13d
    ja .cw_done
    mov [rsp + 28], ecx
    cvtss2sd xmm0, [r12 + rcx*4 - 8] ; conf[r - 2]
    call ds_sigmoid_f64             ; xmm0 = p_{r-2}
    mov ecx, [rsp + 28]

    mulsd xmm0, [rsp + 0]           ; cum_p *= p
    movsd [rsp + 0], xmm0
    addsd xmm0, [rsp + 8]           ; E += cum_p
    movsd [rsp + 8], xmm0

    ; cost = plain_ms + draft_ms + step_ms * (r - 1)
    lea eax, [ecx - 1]
    cvtsi2sd xmm1, eax
    mulsd xmm1, [rbx + Dsv41Ctx.ds_ema_step_ms]
    addsd xmm1, [rbx + Dsv41Ctx.ds_ema_plain_ms]
    addsd xmm1, [rbx + Dsv41Ctx.ds_ema_draft_ms]
    divsd xmm0, xmm1                ; rate(r)

    ucomisd xmm0, [rsp + 16]
    jbe .cw_nx
    movsd [rsp + 16], xmm0
    mov [rsp + 24], ecx
.cw_nx:
    inc ecx
    jmp .cw_lp

.cw_done:
    mov eax, [rsp + 24]
    jmp .cw_ret
.cw_ret1:
    mov eax, 1
.cw_ret:
    add rsp, 48
    pop r13
    pop r12
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
