; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/dsv41_prefill.asm
; Zero-Libc Batched FP16 WMMA Prefill Engine for DeepSeek-V4.1-Flash STQ
; (gfx1201 R9700 + gfx1151 Strix Halo).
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

extern kfd_enqueue
extern kfd_kick
extern kfd_sync
%ifndef GFX1151
extern kfd_hdp_flush
%endif
extern dsv41_weights_prefetch_batch
extern dsv41_weights_resolve_batch
extern dsv41_weights_unpin_batch
extern engram_hash_rows
extern engram_table_read_rows
extern eng_alloc_karg
extern eng_run_final_head
extern eng_debug_dump_logits

section .text

global dsv41_prefill_chunk

; ============================================================================
; Internal: pf_spec1_wmma(ctx [rdi], Dsv41StqLin *lin [rsi], x_va [rdx],
;                         y_va [rcx], B [r8d], sk_and_G [r9d])
;   sk_and_G: low 16b = split_k (0->1), high 16b = G (0->1; 8 for wo_a).
; Runs k_dsv41_had128_suh_batch -> k_stq_spec1_n96_wmma_pf -> optional
; k_dsv41_pf_glue (mode=5, sub=3 split_k_reduce).
; ============================================================================
pf_spec1_wmma:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40
    ; [rsp+0x00]=B, [rsp+0x04]=G, [rsp+0x08]=sk, [rsp+0x0C]=K, [rsp+0x10]=N
    ; [rsp+0x18]=y_va, [rsp+0x20]=x_va
    mov rbx, rdi
    mov r12, rsi                    ; Dsv41StqLin*
    mov [rsp + 0x20], rdx           ; x_va
    mov [rsp + 0x18], rcx           ; y_va
    mov [rsp + 0x00], r8d           ; B

    mov eax, r9d
    shr eax, 16
    test eax, eax
    jnz .g_ok
    mov eax, 1
.g_ok:
    mov [rsp + 0x04], eax           ; G
    mov ecx, r9d
    and ecx, 0xFFFF
    test ecx, ecx
    jnz .sk_ok
    mov ecx, 1
.sk_ok:
    mov [rsp + 0x08], ecx           ; sk

    ; Resolve per-group (K, N)
    cmp eax, 1
    ja .grp_dims
    mov edx, [r12 + Dsv41StqLin.in_dim]
    mov ebp, [r12 + Dsv41StqLin.out_dim]
    jmp .dims_ok
.grp_dims:
    mov edx, 4096                   ; wo_a: K = 4096 per group
    mov ebp, DSV41_O_LORA           ; wo_a: N = 1024 per group
.dims_ok:
    mov [rsp + 0x0C], edx           ; K
    mov [rsp + 0x10], ebp           ; N

    ; 1. k_dsv41_had128_suh_batch -> pf_xh_fp16_va
    mov rdi, rbx
    call eng_alloc_karg             ; rax = karg*
    mov rdx, [rbx + Dsv41Ctx.pf_xh_fp16_va]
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
    mov r9d, 1
    call kfd_enqueue

    ; 2. k_stq_spec1_n96_wmma_pf
    mov rdi, rbx
    call eng_alloc_karg             ; rax = karg*
    mov r13d, [rsp + 0x08]          ; sk
    mov rdx, [rsp + 0x18]           ; y_va
    cmp r13d, 1
    jbe .w_dst_ok
    mov rdx, [rbx + Dsv41Ctx.pf_split_buf_va]
.w_dst_ok:
    mov [rax + 0x00], rdx
    mov rdx, [r12 + Dsv41StqLin.trellis_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_xh_fp16_va]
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
    ; mult/mask/win_mask = 0 (defaults to SPEC1 n=64 or n=96 w15), tile_order = 0 (pack)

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
    mov rdx, [rbx + Dsv41Ctx.pf_split_buf_va]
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
    add rsp, 40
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
; Processes B = n_tok tokens (1 <= B <= ctx->pf_chunk <= 64) using batched
; FP16 WMMA STQ GEMMs, batched Engram, batched CSA/MLA attention, and
; wave-safe deduplicated MoE weight streaming overlapped with shared expert.
; ============================================================================
dsv41_prefill_chunk:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    ; Stack frame: 10248 B (aligned: 6 pushes = 48B + 8B ret + 10248B = 10304B = 644*16B)
    ;   [rsp + 0x0000]: u32 B
    ;   [rsp + 0x0004]: u32 pos0
    ;   [rsp + 0x0008]: u32 want_logits
    ;   [rsp + 0x000C]: u32 cur_si (-1 or 0..3)
    ;   [rsp + 0x0010]: u32 cur_ratio (0, 1, 2)
    ;   [rsp + 0x0014]: u32 max_seen
    ;   [rsp + 0x0018]: u32 n_emit
    ;   [rsp + 0x001C]: u32 n_uniq
    ;   [rsp + 0x0020]: u32 wave_cap
    ;   [rsp + 0x0024]: u32 wave_start
    ;   [rsp + 0x0028]: u32 wave_cnt
    ;   [rsp + 0x002C]: u32 cur_t (indexer loop)
    ;   [rsp + 0x0030]: u64 pack_idx_ptr
    ;   [rsp + 0x0038]: u64 freqs_va
    ;   [rsp + 0x0040]: u64 tok_ids_host
    ;   [rsp + 0x0048]: u32 n_blocks (L20)
    ;   [rsp + 0x004C]: u32 use_cand (L20)
    ;   [rsp + 0x0050]: u32 seen_t
    ;   [rsp + 0x0054]: u32 pad
    ;   [rsp + 0x0060..+0x065F]: u32 exp_cnt[384]   (1536 B)
    ;   [rsp + 0x0660..+0x0C5F]: u32 exp_pos[384]   (1536 B)
    ;   [rsp + 0x0C60..+0x125F]: u32 uniq_e[384]    (1536 B)
    ;   [rsp + 0x1260..+0x185F]: u32 uniq_rec[384]  (1536 B)
    ;   [rsp + 0x1860..+0x1E5F]: u32 uniq_cnt[384]  (1536 B)
    ;   [rsp + 0x1E60..+0x245F]: u32 uniq_off[384]  (1536 B)
    ;   [rsp + 0x2460..+0x305F]: u64 wave_vas[384]  (3072 B -> total 0x3060? Let's use 0x3068!)
    sub rsp, 0x3068
    mov rbx, rdi                    ; ctx
    mov [rsp + 0x0040], rsi         ; tok_ids_host
    mov [rsp + 0x0000], edx         ; B
    mov [rsp + 0x0004], ecx         ; pos0
    mov [rsp + 0x0008], r8d         ; want_logits

    test edx, edx
    jz .err_param
    cmp edx, [rbx + Dsv41Ctx.pf_chunk]
    ja .err_param
    lea eax, [ecx + edx]
    cmp eax, [rbx + Dsv41Ctx.max_seq]
    ja .err_seq

    mov rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.idx]
    mov [rsp + 0x0030], rax

    ; Clear per-token L20 cand flags
    lea rdi, [rbx + Dsv41Ctx.pf_cand_active]
    xor eax, eax
    mov ecx, DSV41_MAX_PF_CHUNK / 8
    rep stosq

    ; Compute wave_cap = min over active buckets of (bucket_pool_b_slots / 2), clamped [8..384]
    mov r8d, DSV41_N_EXPERTS        ; 384
    xor ecx, ecx
.wc_lp:
    cmp ecx, DSV41_N_BUCKETS
    jae .wc_done
    mov eax, [rbx + Dsv41Ctx.weights + Dsv41Weights.bucket_active_mask]
    bt eax, ecx
    jnc .wc_nx
    mov eax, [rbx + Dsv41Ctx.weights + Dsv41Weights.bucket_pool_b_slots + rcx*4]
    shr eax, 1                      ; / 2 so pin_cnt never deadlocks
    cmp eax, 8
    jae .wc_min
    mov eax, 8
.wc_min:
    cmp eax, r8d
    cmovb r8d, eax
.wc_nx:
    inc ecx
    jmp .wc_lp
.wc_done:
    mov [rsp + 0x0020], r8d         ; wave_cap

    ; Copy tok_ids[0..B-1] into coherent GTT pf_tok_ids_va
    mov rdi, [rbx + Dsv41Ctx.pf_tok_ids_va]
    mov rsi, [rsp + 0x0040]
    mov ecx, [rsp + 0x0000]
    rep movsd
    sfence

    ; 1. Compute Engram 4-gram row hashes for all B tokens (if Engram active)
    cmp dword [rbx + Dsv41Ctx.engram_active_mask], 0
    je .embed_stage

    ; Convert tok_ids[0..B-1] -> compressed IDs in hist_buf[pos0 .. pos0+B-1]
    ; First map into temp slice at pf_engram_rows + B*192, then hash, then append to hist_buf
    mov r8, [rsp + 0x0040]          ; tok_ids_host
    mov r9, [rbx + Dsv41Ctx.token_map]
    mov eax, [rsp + 0x0000]         ; B
    imul rax, rax, 192              ; B * 48 * 4
    mov r10, [rbx + Dsv41Ctx.pf_engram_rows]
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
    mov r9, [rbx + Dsv41Ctx.pf_engram_rows]
    call engram_hash_rows

    ; Append comp_ids[0..B-1] into hist_buf[pos0 .. pos0+B-1]
    mov eax, [rsp + 0x0000]
    imul rax, rax, 192
    mov rsi, [rbx + Dsv41Ctx.pf_engram_rows]
    add rsi, rax
    mov rdi, [rbx + Dsv41Ctx.hist_buf]
    mov eax, [rsp + 0x0004]
    lea rdi, [rdi + rax*4]
    mov ecx, [rsp + 0x0000]
    rep movsd

    ; 2. Batched Embed (pf_glue mode=0) -> pf_x_hc[B,4,5120] + pf_cpre_a[B,4]
.embed_stage:
    mov rdi, rbx
    call eng_alloc_karg
    mov r12, [rsp + 0x0030]
    mov rdx, [rbx + Dsv41Ctx.pf_x_hc_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_cpre_a_va]
    mov [rax + 0x08], rdx
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.embed_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.embed_scales + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.embed_biases + Dsv41DenseRef.gpu_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_tok_ids_va]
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
    mov r9d, 2                      ; SYS acquire for host-written tok_ids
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
    lea r12, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab0]
    xor r13d, r13d                  ; module 0
    jmp .eng_run
.eng_m1:
    test dword [rbx + Dsv41Ctx.engram_active_mask], 2
    jz .attn_hc_pre
    lea r12, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab1]
    mov r13d, 1                     ; module 1

.eng_run:
    ; Kick GPU work so SSD Engram reads overlap
    call kfd_kick

    ; Gather contiguous row_ids[B * 24] for module r13d into scratch at pf_engram_rows + B*192
    mov eax, [rsp + 0x0000]         ; B
    imul rax, rax, 192
    mov rdi, [rbx + Dsv41Ctx.pf_engram_rows]
    lea r8, [rdi + rax]             ; dst row_ids_m[B * 24]
    mov rsi, rdi                    ; src pf_engram_rows[B][2][24]
    test r13d, r13d
    jz .eg_off_ok
    add rsi, 24 * 4
.eg_off_ok:
    xor ecx, ecx                    ; b = 0..B-1
    mov rdx, r8                     ; cursor
.eg_b_lp:
    cmp ecx, [rsp + 0x0000]
    jae .eg_read
    mov r9, rcx
    imul r9, r9, 192
    lea r10, [rsi + r9]             ; &src[b][m][0]
    xor r11d, r11d
.eg_c_lp:
    cmp r11d, DSV41_ENGRAM_COLS
    jae .eg_b_nx
    mov eax, [r10 + r11*4]
    mov [rdx + r11*4], eax
    inc r11d
    jmp .eg_c_lp
.eg_b_nx:
    add rdx, DSV41_ENGRAM_COLS * 4
    inc ecx
    jmp .eg_b_lp

.eg_read:
    ; Single deduplicated batched SSD/RowCache read for all B * 24 rows!
    mov rdi, r12                    ; EngramTable*
    mov rsi, r8                     ; row_ids_m[B * 24]
    mov edx, [rsp + 0x0000]
    imul edx, edx, DSV41_ENGRAM_COLS
    mov rcx, [rbx + Dsv41Ctx.pf_engram_raw_w_va]
    mov r8,  [rbx + Dsv41Ctx.pf_engram_raw_s_va]
    call engram_table_read_rows
    test eax, eax
    js .attn_hc_pre
    sfence

    ; Batched MXFP8 dequant (pf_glue mode=4, sub=0) -> pf_engram_f32[B, 6144]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_engram_f32_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_engram_raw_w_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_engram_raw_s_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x0000]         ; B
    mov [rax + 0x50], ecx
    mov dword [rax + 0x58], 6144    ; param0 = n_elems
    mov dword [rax + 0x5C], 4       ; mode = 4
    mov dword [rax + 0x60], 0       ; submode = 0
    ; grid_x = ((B * 6144 / 4 + 255) / 256) * 256
    mov edx, ecx
    imul edx, edx, 1536             ; 6144 / 4
    add edx, 255
    and edx, ~255
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 2                      ; SYS acquire for host-written raw_w/s
    call kfd_enqueue

    ; Batched WMMA engram_wkv (6144 -> 25600, sk=1) -> pf_engram_kv[B, 25600]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.engram_wkv]
    mov rdx, [rbx + Dsv41Ctx.pf_engram_f32_va]
    mov rcx, [rbx + Dsv41Ctx.pf_engram_kv_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 1
    call pf_spec1_wmma

    ; Batched engram_apply (pf_glue mode=4, sub=1) in-place on pf_x_hc[B, 4, 5120]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_engram_kv_va]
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
    ; 3b. Batched mHC Pre-Attn (pf_glue mode=1: pf_cpre_a -> pf_cpre_b, pf_h_norm)
    ; ------------------------------------------------------------------------
.attn_hc_pre:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_h_norm_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_cpre_b_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_hc_post_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_hc_comb_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_x_hc_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_cpre_a_va]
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
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.attn_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .ahc_fl
    mov edx, 1
.ahc_fl:
    mov [rax + 0x64], edx
    mov dword [rax + 0x68], DSV41_RMS_EPS_F32
    mov dword [rax + 0x6C], DSV41_HC_EPS_F32
    mov edx, ecx
    shl edx, 8                      ; B * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; ------------------------------------------------------------------------
    ; 3c. Batched WMMA Attention Projections: wq_a, wkv, [comp_wkv], [comp_wgate]
    ; ------------------------------------------------------------------------
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_a]
    mov rdx, [rbx + Dsv41Ctx.pf_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.pf_qr_buf_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 4                      ; sk=4, G=1
    call pf_spec1_wmma

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wkv]
    mov rdx, [rbx + Dsv41Ctx.pf_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.pf_kv_in_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 4                      ; sk=4, G=1
    call pf_spec1_wmma

    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .q_lora_norm

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wkv]
    mov rdx, [rbx + Dsv41Ctx.pf_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.pf_comp_kv_in_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 4
    call pf_spec1_wmma

    cmp dword [rsp + 0x0010], 2
    jne .q_lora_norm
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wgate]
    mov rdx, [rbx + Dsv41Ctx.pf_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.pf_comp_gate_in_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 4
    call pf_spec1_wmma

    ; Batched q_lora RMSNorm (k_dsv41_qk_rope_kv_store Mode 2, n_tok = B)
.q_lora_norm:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_qr_buf_va]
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

    ; Batched WMMA wq_b (1280 -> 32768, sk=1) -> pf_q_buf
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_b]
    mov rdx, [rbx + Dsv41Ctx.pf_qr_buf_va]
    mov rcx, [rbx + Dsv41Ctx.pf_q_buf_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 1
    call pf_spec1_wmma

    ; Batched Q tail-RoPE + KV ring + optional compress (Mode 0, n_tok = B)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_q_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_kv_in_va]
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
    mov rdx, [rbx + Dsv41Ctx.pf_comp_kv_in_va]
    mov [rax + 0x30], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_latent_out_va]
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
    mov rdx, [rbx + Dsv41Ctx.pf_comp_gate_in_va]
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
    ; 3d. Batched Sparse Indexer (when INDEX_SOURCE and max_seen > 0)
    ; ------------------------------------------------------------------------
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_INDEX_SOURCE
    jz .csa_attn_stage
    cmp dword [rsp + 0x0014], 0     ; max_seen == 0?
    je .csa_attn_stage

    ; If KV owner emitted n_emit > 0 compressed tokens, project pf_latent_out -> pf_idx_k_in
    mov r8d, [rsp + 0x0018]         ; n_emit
    test r8d, r8d
    jz .idx_q_proj
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.idx_wk]
    mov rdx, [rbx + Dsv41Ctx.pf_latent_out_va]
    mov rcx, [rbx + Dsv41Ctx.pf_idx_k_in_va]
    mov r9d, 4                      ; sk=4 (K/64 = 8)
    call pf_spec1_wmma

.idx_q_proj:
    ; Batched WMMA idx_wq_b (1280 -> 4096, sk=2) -> pf_idx_q_buf
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.idx_wq_b]
    mov rdx, [rbx + Dsv41Ctx.pf_qr_buf_va]
    mov rcx, [rbx + Dsv41Ctx.pf_idx_q_buf_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 2
    call pf_spec1_wmma

    ; Batched idx_weights_proj (pf_glue mode=3, sub=0, E=32) -> pf_idx_w_buf[B, 32]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_idx_w_buf_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [r15 + Dsv41Layer.idx_weights_proj + Dsv41StqLin.trellis_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx           ; B
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x58], DSV41_INDEX_N_HEADS ; param0 = 32
    mov dword [rax + 0x5C], 3       ; mode = 3
    mov dword [rax + 0x60], 0       ; submode = 0
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.idx_weights_proj + Dsv41StqLin.dtype], DSV41_DT_F32
    jne .iw_fl
    mov edx, 1
.iw_fl:
    mov [rax + 0x64], edx
    ; grid_x = B * ((32 + 7) / 8) * 256 = B * 4 * 256 = B << 10
    mov edx, ecx
    shl edx, 10
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    xor r9d, r9d                    ; parallel with idx_wq_b
    call kfd_enqueue

    ; Batched k_dsv41_qk_rope_kv_store Mode 1 (idx_q RoPE + optional idx_k store)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_idx_q_buf_va]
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
    mov rdx, [rbx + Dsv41Ctx.pf_idx_k_in_va]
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

    ; Per-token causal k_dsv41_index_score_topk loop: t = 0 .. B-1 (GPU-only, 0 sync)
    mov dword [rsp + 0x002C], 0     ; cur_t = 0
.idx_t_lp:
    mov r12d, [rsp + 0x002C]
    cmp r12d, [rsp + 0x0000]
    jae .csa_attn_stage

    ; seen_t = (pos0 + t + 1) / ratio
    mov eax, [rsp + 0x0004]
    add eax, r12d
    inc eax
    cmp dword [rsp + 0x0010], 2
    jne .st_r1
    shr eax, 1
.st_r1:
    test eax, eax
    jz .idx_t_nx
    mov [rsp + 0x0050], eax         ; seen_t
    mov dword [rsp + 0x0048], 0     ; n_blocks
    mov dword [rsp + 0x004C], 0     ; use_cand

    test dword [r15 + Dsv41Layer.flags], DSV41_LF_CAND_SOURCE
    jnz .it_l20
    cmp byte [rbx + Dsv41Ctx.pf_cand_active + r12], 0
    jne .it_gather
    jmp .it_direct

.it_l20:
    add eax, 7
    shr eax, 3
    mov [rsp + 0x0048], eax
    cmp eax, DSV41_CAND_TOPK_BLOCKS
    jbe .it_direct
    mov dword [rsp + 0x004C], 1
    mov byte [rbx + Dsv41Ctx.pf_cand_active + r12], 1

.it_direct:
    ; Mode 0 direct scan
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 14                     ; t * 32 * 128 * 4
    add rdx, [rbx + Dsv41Ctx.pf_idx_q_buf_va]
    mov [rax + 0x08], rdx
    mov ecx, [rsp + 0x000C]
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x10], rdx
    mov rdx, r12
    shl rdx, 7                      ; t * 32 * 4
    add rdx, [rbx + Dsv41Ctx.pf_idx_w_buf_va]
    mov [rax + 0x18], rdx
    cmp dword [rsp + 0x004C], 0
    je .it0_nobm
    mov rdx, [rbx + Dsv41Ctx.bmax_va]
    mov [rax + 0x28], rdx
.it0_nobm:
    mov edx, [rsp + 0x0050]         ; seen_t
    mov [rax + 0x38], edx
    mov [rax + 0x3C], edx
    mov dword [rax + 0x44], 0
    mov dword [rax + 0x4C], DSV41_IDX_WSCALE_F32
    add edx, 255
    and edx, ~255
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 16512
    mov r9d, 1
    call kfd_enqueue

    ; Mode 2 top-512 -> pf_topk_idx_va + t * 2048
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 11                     ; t * 512 * 4
    add rdx, [rbx + Dsv41Ctx.pf_topk_idx_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x0050]
    mov [rax + 0x38], edx
    mov [rax + 0x3C], edx
    mov dword [rax + 0x40], DSV41_INDEX_TOPK
    mov dword [rax + 0x44], 2
    mov dword [rax + 0x48], 0
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 16512
    mov r9d, 1
    call kfd_enqueue

    cmp dword [rsp + 0x004C], 0
    je .idx_t_nx
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.bmax_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 13                     ; t * 2048 * 4
    add rdx, [rbx + Dsv41Ctx.pf_cand_blocks_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x0050]
    mov [rax + 0x38], edx
    mov edx, [rsp + 0x0048]
    mov [rax + 0x3C], edx
    mov dword [rax + 0x40], DSV41_CAND_TOPK_BLOCKS
    mov dword [rax + 0x44], 2
    mov dword [rax + 0x48], 1
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 16512
    xor r9d, r9d
    call kfd_enqueue
    jmp .idx_t_nx

.it_gather:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 14
    add rdx, [rbx + Dsv41Ctx.pf_idx_q_buf_va]
    mov [rax + 0x08], rdx
    mov ecx, [rsp + 0x000C]
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x10], rdx
    mov rdx, r12
    shl rdx, 7
    add rdx, [rbx + Dsv41Ctx.pf_idx_w_buf_va]
    mov [rax + 0x18], rdx
    mov rdx, r12
    shl rdx, 13
    add rdx, [rbx + Dsv41Ctx.pf_cand_blocks_va]
    mov [rax + 0x20], rdx
    mov edx, [rsp + 0x0050]
    mov [rax + 0x38], edx
    mov dword [rax + 0x3C], 16384
    mov dword [rax + 0x44], 1
    mov dword [rax + 0x4C], DSV41_IDX_WSCALE_F32
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 16384
    mov ecx, 256
    mov r8d, 16512
    mov r9d, 1
    call kfd_enqueue

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.scores_va]
    mov [rax + 0x00], rdx
    mov rdx, r12
    shl rdx, 13
    add rdx, [rbx + Dsv41Ctx.pf_cand_blocks_va]
    mov [rax + 0x20], rdx
    mov rdx, r12
    shl rdx, 11
    add rdx, [rbx + Dsv41Ctx.pf_topk_idx_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x0050]
    mov [rax + 0x38], edx
    mov dword [rax + 0x3C], 16384
    mov dword [rax + 0x40], DSV41_INDEX_TOPK
    mov dword [rax + 0x44], 2
    mov dword [rax + 0x48], 3
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 16512
    mov r9d, 1
    call kfd_enqueue

.idx_t_nx:
    inc dword [rsp + 0x002C]
    jmp .idx_t_lp

    ; ------------------------------------------------------------------------
    ; 3e. Batched CSA/MLA Attention + Grouped WMMA wo_a + WMMA wo_b + hc_post
    ; ------------------------------------------------------------------------
.csa_attn_stage:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_attn_out_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_q_buf_va]
    mov [rax + 0x08], rdx
    mov rcx, r14
    shl rcx, 19                     ; L * 512 KiB
    add rcx, [rbx + Dsv41Ctx.win_ring_va]
    mov [rax + 0x10], rcx
    mov rdx, [r15 + Dsv41Layer.attn_sink + Dsv41DenseRef.gpu_va]
    mov [rax + 0x28], rdx
    mov rdx, [rsp + 0x0038]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x0004]
    mov [rax + 0x38], edx           ; pos0
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x3C], ecx           ; n_tok = B
    mov dword [rax + 0x40], DSV41_SLIDING_WIN
    mov dword [rax + 0x44], DSV41_WIN_RING_CAP
    mov dword [rax + 0x54], 0
    mov dword [rax + 0x58], 1       ; out_grouped = 1 -> f32[8, B, 4096]
    mov dword [rax + 0x5C], DSV41_ATTN_SCALE_F32

    mov edx, [rsp + 0x0014]         ; max_seen (n_comp)
    test edx, edx
    jz .csa_disp
    mov ecx, [rsp + 0x000C]
    mov r8, [rbx + Dsv41Ctx.comp_kv_va + rcx*8]
    mov [rax + 0x18], r8
    mov r8, [rbx + Dsv41Ctx.pf_topk_idx_va]
    mov [rax + 0x20], r8
    mov [rax + 0x48], edx
    mov dword [rax + 0x4C], DSV41_INDEX_TOPK
    mov edx, [rsp + 0x0010]
    mov [rax + 0x50], edx

.csa_disp:
    mov edx, [rsp + 0x0000]
    shl edx, 13                     ; B * 64 * 128
    mov rdi, [rbx + Dsv41Ctx.k_csa_attn]
    mov rsi, rax
    mov ecx, 128
    mov r8d, 8256
    mov r9d, 1
    call kfd_enqueue

    ; Batched Grouped WMMA wo_a: G=8, sk=1 -> pf_wo_mid[B, 8192]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wo_a]
    mov rdx, [rbx + Dsv41Ctx.pf_attn_out_va]
    mov rcx, [rbx + Dsv41Ctx.pf_wo_mid_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, (8 << 16) | 1          ; G=8, sk=1
    call pf_spec1_wmma

    ; Batched WMMA wo_b: 8192 -> 5120, sk=2 -> pf_sublayer_out[B, 5120]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wo_b]
    mov rdx, [rbx + Dsv41Ctx.pf_wo_mid_va]
    mov rcx, [rbx + Dsv41Ctx.pf_sublayer_out_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 2                      ; sk=2, G=1
    call pf_spec1_wmma

    ; Batched mHC Post-Attn (pf_glue mode=2) in-place on pf_x_hc
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_sublayer_out_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_hc_post_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_hc_comb_va]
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
    mov rdx, [rbx + Dsv41Ctx.pf_h_norm_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_cpre_a_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_hc_post_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_hc_comb_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_x_hc_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_cpre_b_va]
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
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.ffn_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .fhc_fl
    mov edx, 1
.fhc_fl:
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

    ; Batched gate_logits (pf_glue mode=3, sub=0, E=384) -> pf_router_logits[B, 384]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_router_logits_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [r15 + Dsv41Layer.gate_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x54], DSV41_HIDDEN
    mov dword [rax + 0x58], DSV41_N_EXPERTS
    mov dword [rax + 0x5C], 3
    mov dword [rax + 0x60], 0
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.gate_weight + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .gw_fl
    mov edx, 1
.gw_fl:
    mov [rax + 0x64], edx
    ; grid_x = B * 48 * 256 = B * 12288
    imul edx, ecx, 48 * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Batched router_top6 (pf_glue mode=3, sub=1) -> GTT pf_topk_ids[B,6], pf_topk_w[B,6]
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_topk_ids_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_topk_w_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_router_logits_va]
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41Layer.gate_bias + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov ecx, [rsp + 0x0000]
    mov [rax + 0x50], ecx
    mov dword [rax + 0x58], DSV41_N_EXPERTS
    mov dword [rax + 0x5C], 3
    mov dword [rax + 0x60], 1
    mov dword [rax + 0x68], DSV41_ROUTED_SCALE_F32
    ; grid_x = ((B + 7) / 8) * 256
    lea edx, [ecx + 7]
    shr edx, 3
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_pf_glue]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    ; Sync GPU so host reads exact pf_topk_ids[0..B*6-1] & previous layer's wave is done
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
    ; Zero exp_cnt[384]
    lea rdi, [rsp + 0x0060]
    xor eax, eax
    mov ecx, DSV41_N_EXPERTS / 2
    rep stosq

    ; Pass 1: count occurrences per expert e in [0..383]
    mov r8, [rbx + Dsv41Ctx.pf_topk_ids_va]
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
    lea edx, [r10d + ecx]
    mov [rsp + 0x1260 + r11*4], edx  ; uniq_rec[u] = L * 384 + e
    mov [rsp + 0x1860 + r11*4], eax  ; uniq_cnt[u] = cnt
    mov [rsp + 0x1E60 + r11*4], r12d ; uniq_off[u] = cur_off
    add r12d, eax
    inc r11d
.hd_p2_nx:
    inc ecx
    jmp .hd_p2

.hd_p3_init:
    mov [rsp + 0x001C], r11d        ; n_uniq

    ; Pass 3: scatter (b, s) into GTT pf_tok_list_va & pf_slot_list_va
    mov r8, [rbx + Dsv41Ctx.pf_topk_ids_va]
    mov r9, [rbx + Dsv41Ctx.pf_tok_list_va]
    mov r10, [rbx + Dsv41Ctx.pf_slot_list_va]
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
    ; 3h. Wave-Safe Deduplicated MoE Streaming + Shared Expert Overlap
    ; ------------------------------------------------------------------------
.waves_start:
    mov dword [rsp + 0x0024], 0     ; wave_start = 0

.wave_lp:
    mov r12d, [rsp + 0x0024]        ; wave_start
    mov eax, [rsp + 0x001C]         ; n_uniq
    sub eax, r12d
    jz .moe_reduce_post
    mov ecx, [rsp + 0x0020]         ; wave_cap
    cmp eax, ecx
    cmova eax, ecx
    mov [rsp + 0x0028], eax         ; wave_cnt

    ; 1. IMMEDIATELY submit non-blocking io_uring / H2D prefetches for this wave!
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rsp + 0x1260 + r12*4] ; &uniq_rec[wave_start]
    mov edx, eax                    ; wave_cnt
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
    call dsv41_weights_prefetch_batch

    ; 2. On wave 0 ONLY: overlap batched WMMA shared expert while NVMe reads fly!
    cmp dword [rsp + 0x0024], 0
    jne .wave_resolve

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w1]
    mov rdx, [rbx + Dsv41Ctx.pf_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.pf_shexp_gate_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 4                      ; sk=4
    call pf_spec1_wmma

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w3]
    mov rdx, [rbx + Dsv41Ctx.pf_h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.pf_shexp_up_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 4                      ; sk=4
    call pf_spec1_wmma

    ; Batched clamped SwiGLU (pf_glue mode=5, sub=0)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_shexp_gate_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_shexp_up_va]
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

    ; Batched WMMA shexp_w2 (2304 -> 5120, sk=2) -> pf_shexp_out
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w2]
    mov rdx, [rbx + Dsv41Ctx.pf_shexp_gate_va]
    mov rcx, [rbx + Dsv41Ctx.pf_shexp_out_va]
    mov r8d, [rsp + 0x0000]
    mov r9d, 2                      ; sk=2
    call pf_spec1_wmma

    ; Kick GPU NOW so shared expert runs while NVMe reads finish!
    call kfd_kick

.wave_resolve:
    ; 3. Reap in-flight io_uring CQEs & resolve live VAs for this wave
    mov r12d, [rsp + 0x0024]
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rsp + 0x1260 + r12*4]
    mov edx, [rsp + 0x0028]
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
    lea r8, [rsp + 0x2460]          ; wave_vas[0..wave_cnt-1]
    call dsv41_weights_resolve_batch
    test eax, eax
    js .err_dispatch

    ; 4. Populate GTT per-unique-expert tables for u = 0 .. wave_cnt - 1
    mov eax, r14d
    imul eax, eax, DSV41_N_EXPERTS
    mov r13, [rbx + Dsv41Ctx.expert_grp_tbl]
    add r13, rax                    ; &expert_grp_tbl[L * 384]
    mov r12d, [rsp + 0x0024]        ; wave_start
    xor ecx, ecx                    ; u = 0 .. wave_cnt - 1
.fill_wave:
    cmp ecx, [rsp + 0x0028]
    jae .wave_disp
    lea rdx, [r12 + rcx]            ; global unique idx
    mov r8d, [rsp + 0x0C60 + rdx*4] ; expert e (0..383)
    mov eax, [rsp + 0x1860 + rdx*4] ; cnt
    mov r9, [rbx + Dsv41Ctx.pf_uniq_cnt_va]
    mov [r9 + rcx*4], eax
    mov eax, [rsp + 0x1E60 + rdx*4] ; off
    mov r9, [rbx + Dsv41Ctx.pf_uniq_off_va]
    mov [r9 + rcx*4], eax

    movzx r9d, byte [r13 + r8]      ; rate group idx
    shl r9, 8                       ; * 256
    lea r10, [r15 + Dsv41Layer.rate_groups + r9]
    movzx eax, word [r10 + Dsv41RateGroup.expert_start]
    sub r8d, eax                    ; e_loc

    mov r11, [rsp + 0x2460 + rcx*8] ; live_va
    mov rdx, [rbx + Dsv41Ctx.pf_gate_ptrs_va]
    mov [rdx + rcx*8], r11
    movzx eax, word [r10 + Dsv41RateGroup.n_gate]
    mov rdx, [rbx + Dsv41Ctx.pf_gate_n_va]
    mov [rdx + rcx*4], eax
    imul rax, rax, DSV41_TRELLIS_BYTES_PER_N
    add r11, rax

    mov rdx, [rbx + Dsv41Ctx.pf_up_ptrs_va]
    mov [rdx + rcx*8], r11
    movzx eax, word [r10 + Dsv41RateGroup.n_up]
    mov rdx, [rbx + Dsv41Ctx.pf_up_n_va]
    mov [rdx + rcx*4], eax
    imul rax, rax, DSV41_TRELLIS_BYTES_PER_N
    add r11, rax

    mov rdx, [rbx + Dsv41Ctx.pf_dn_ptrs_va]
    mov [rdx + rcx*8], r11
    movzx eax, word [r10 + Dsv41RateGroup.n_dn]
    mov rdx, [rbx + Dsv41Ctx.pf_dn_n_va]
    mov [rdx + rcx*4], eax

    imul rax, r8, DSV41_SUH_GATE_BYTES
    imul r9,  r8, DSV41_SVH_GATE_BYTES

    mov r11, [r10 + Dsv41RateGroup.gate_suh_va]
    add r11, rax
    mov rdx, [rbx + Dsv41Ctx.pf_gate_suh_ptrs_va]
    mov [rdx + rcx*8], r11
    mov r11, [r10 + Dsv41RateGroup.gate_svh_va]
    add r11, r9
    mov rdx, [rbx + Dsv41Ctx.pf_gate_svh_ptrs_va]
    mov [rdx + rcx*8], r11

    mov r11, [r10 + Dsv41RateGroup.up_suh_va]
    add r11, rax
    mov rdx, [rbx + Dsv41Ctx.pf_up_suh_ptrs_va]
    mov [rdx + rcx*8], r11
    mov r11, [r10 + Dsv41RateGroup.up_svh_va]
    add r11, r9
    mov rdx, [rbx + Dsv41Ctx.pf_up_svh_ptrs_va]
    mov [rdx + rcx*8], r11

    mov r11, [r10 + Dsv41RateGroup.dn_suh_va]
    add r11, r9
    mov rdx, [rbx + Dsv41Ctx.pf_dn_suh_ptrs_va]
    mov [rdx + rcx*8], r11
    mov r11, [r10 + Dsv41RateGroup.dn_svh_va]
    add r11, rax
    mov rdx, [rbx + Dsv41Ctx.pf_dn_svh_ptrs_va]
    mov [rdx + rcx*8], r11

    inc ecx
    jmp .fill_wave

.wave_disp:
    sfence
%ifndef GFX1151
    call kfd_hdp_flush
%endif

    ; 5. Dispatch k_stq_pair1_wmma_moe_gu (144B kernarg, flags = 1 [pair_major|w16])
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_moe_mid_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_gate_ptrs_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_up_ptrs_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_gate_suh_ptrs_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_gate_svh_ptrs_va]
    mov [rax + 0x28], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_up_suh_ptrs_va]
    mov [rax + 0x30], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_up_svh_ptrs_va]
    mov [rax + 0x38], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_gate_n_va]
    mov [rax + 0x40], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_up_n_va]
    mov [rax + 0x48], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_uniq_cnt_va]
    mov [rax + 0x50], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_uniq_off_va]
    mov [rax + 0x58], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_tok_list_va]
    mov [rax + 0x60], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_slot_list_va]
    mov [rax + 0x68], rdx
    mov rdx, [rbx + Dsv41Ctx.pair1_table_va]
    mov [rax + 0x70], rdx
    mov dword [rax + 0x78], DSV41_HIDDEN
    mov dword [rax + 0x7C], DSV41_MOE_INTER
    mov dword [rax + 0x80], DSV41_TOP_K
    mov dword [rax + 0x84], STQ_TILE_ORDER_PM   ; pair_major | w16
    mov dword [rax + 0x88], DSV41_SWIGLU_LIMIT_F32

    mov edx, [rsp + 0x0028]
    imul edx, edx, (DSV41_MOE_INTER / 128) * 256 ; wave_cnt * 18 * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_moe_gu]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 16384
    mov r9d, 2                      ; SYS acquire for host-written GTT ptrs & slots
    call kfd_enqueue

    ; 6. Dispatch k_stq_pair1_wmma_moe_dn (128B kernarg, flags = 1 [pair_major|w16])
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_dn_slot_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_moe_mid_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_topk_w_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_dn_ptrs_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_dn_suh_ptrs_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_dn_svh_ptrs_va]
    mov [rax + 0x28], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_dn_n_va]
    mov [rax + 0x30], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_uniq_cnt_va]
    mov [rax + 0x38], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_uniq_off_va]
    mov [rax + 0x40], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_tok_list_va]
    mov [rax + 0x48], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_slot_list_va]
    mov [rax + 0x50], rdx
    mov rdx, [rbx + Dsv41Ctx.pair1_table_va]
    mov [rax + 0x58], rdx
    mov dword [rax + 0x60], DSV41_MOE_INTER
    mov dword [rax + 0x64], DSV41_HIDDEN
    mov dword [rax + 0x68], DSV41_TOP_K
    mov dword [rax + 0x6C], STQ_TILE_ORDER_PM

    mov edx, [rsp + 0x0028]
    imul edx, edx, (DSV41_HIDDEN / 128) * 256 ; wave_cnt * 40 * 256
    mov rdi, [rbx + Dsv41Ctx.k_pf_moe_dn]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 16384
    mov r9d, 1
    call kfd_enqueue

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
    mov rdx, [rbx + Dsv41Ctx.pf_sublayer_out_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_dn_slot_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_shexp_out_va]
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

    ; Batched mHC Post-FFN (pf_glue mode=2) in-place on pf_x_hc
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.pf_x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_sublayer_out_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_hc_post_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.pf_hc_comb_va]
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

    inc r14d
    jmp .layer_lp

    ; ========================================================================
    ; 4. Final Head on last token (idx = B - 1) if want_logits != 0
    ; ========================================================================
.final_head:
    cmp dword [rsp + 0x0008], 0
    je .sync_and_unpin

    mov eax, [rsp + 0x0000]
    dec eax                         ; B - 1
    mov rsi, rax
    imul rsi, rsi, 81920            ; (B - 1) * 4 * 5120 * 4
    add rsi, [rbx + Dsv41Ctx.pf_x_hc_va]
    mov rdx, rax
    shl rdx, 4                      ; (B - 1) * 16
    add rdx, [rbx + Dsv41Ctx.pf_cpre_a_va]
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
    add rsp, 0x3068
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
