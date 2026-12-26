; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/dsv41_main.asm
; Zero-Libc Static ELF64 CLI for DeepSeek-V4.1-Flash STQ Streaming Engine
; (gfx1201 R9700 + gfx1151 Strix Halo).
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "ws_bridge.inc"
%include "dsv41_engine.inc"

%define MAIN_MAX_PROMPT_TOKS    32768
%define MAIN_DEFAULT_MAX_TOKS   64

extern kfd_init
%ifndef GFX1151
extern kfd_mgpu2_init
%endif
extern kfd_fini
extern ws_parse_env
extern ws_parse_arg
extern ws_resolve_opts
extern ws_print_banner
extern dsv41_weights_get_stats
extern dsv41_tok_init
extern dsv41_tok_fini
extern dsv41_tok_encode
extern dsv41_tok_decode
extern g_dsv41_tok_bos
extern g_dsv41_tok_eos
extern g_dsv41_tok_user
extern g_dsv41_tok_assistant
extern g_dsv41_tok_eot
extern g_dsv41_tok_think
extern dsv41_ctx_init
extern dsv41_ctx_fini
extern dsv41_step_token
extern dsv41_prefill_chunk
extern dsv41_prefill_layer_major
extern dsv41_prefill_warmup
extern dsv41_dspark_draft
extern dsv41_step_verify
extern dsv41_dspark_finish_verify
extern dsv41_dspark_choose_width
extern g_dsv41_prof

section .rodata

s_default_model:    db '/home/davidtai/plasm-work/models/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw',0
s_default_prompt:   db 'The capital of France is',0
s_nl_str:           db 10,0
s_proc_status:      db '/proc/self/status',0
s_vmhwm_key:        db 'VmHWM:',0

s_opt_model:        db '--model',0
s_opt_prompt:       db '--prompt',0
s_opt_prompt_file:  db '--prompt-file',0
s_opt_max_tokens:   db '--max-tokens',0
s_opt_max_seq:      db '--max-seq',0
s_opt_pf_chunk:     db '--pf-chunk',0
s_opt_layer_major:  db '--layer-major',0
s_opt_pf_lm:        db '--pf-layer-major',0
s_opt_no_lm:        db '--no-layer-major',0
s_opt_no_ced:       db '--no-ced',0
s_opt_pf_fp16:      db '--pf-fp16',0
s_opt_no_head_scr:  db '--no-head-screen',0
s_opt_smoke_layers: db '--smoke-layers',0
s_opt_no_engram:    db '--no-engram',0
s_opt_mtp:          db '--mtp',0
s_opt_no_mtp:       db '--no-mtp',0
s_opt_mtp_depth:    db '--mtp-depth',0
s_opt_mtp_fixed_r:  db '--mtp-fixed-r',0
s_opt_chat:         db '--chat',0
s_opt_debug:        db '--debug-stats',0
s_opt_profile:      db '--profile',0
s_opt_pp2:          db '--pp2',0
s_opt_pp2_split:    db '--pp2-split',0
s_opt_vram1_gb:     db '--stream-vram1-gb',0
s_opt_help:         db '--help',0
s_opt_h:            db '-h',0

s_usage:
    db 'Usage: plasm-dsv41 [--model <dir>] [--prompt <text>|--prompt-file <path>]',10
    db '                   [--max-tokens <N>] [--max-seq <N>] [--pf-chunk <N>]',10
    db '                   [--layer-major|--pf-layer-major|--no-layer-major] [--no-ced] [--pf-fp16]',10
    db '                   [--mtp|--no-mtp] [--mtp-depth <1..5>] [--mtp-fixed-r <1..6>]',10
    db '                   [--no-head-screen] [--smoke-layers <N>] [--chat] [--no-engram]',10
    db '                   [--debug-stats] [--profile] [--pp2] [--stream-vram1-gb <G>]',10
    db '                   [--stream-mode <ram|ssd|unified>] [--stream-vram-gb <G>]',10
    db '                   [--stream-ram-gb <G>] [--stream-odirect] [--stream-promote <N>]',10
    db '                   [prompt] [max_tokens]',10,0

s_err_kfd:          db 'ERROR: kfd_init failed: ',0
s_err_pp2_gpus:     db 'ERROR: --pp2 requires 2 gfx1201 GPUs, kfd_mgpu2_init returned: ',0
s_err_tok:          db 'ERROR: dsv41_tok_init failed: ',0
s_err_ctx:          db 'ERROR: dsv41_ctx_init failed: ',0
s_err_enc:          db 'ERROR: dsv41_tok_encode failed',10,0
s_err_step:         db 'ERROR: dsv41_step_token failed: ',0
s_err_pfile:        db 'ERROR: failed to read --prompt-file',10,0

s_hdr_prompt:       db '[DSV41] prompt_toks=',0
s_hdr_maxtok:       db ' max_tokens=',0
s_hdr_maxseq:       db ' max_seq=',0
s_hdr_eng:          db ' engram_mask=',0
s_hdr_pfc:          db ' pf_chunk=',0
s_hdr_lm:           db ' layer_major=',0
s_hdr_hscr:         db ' head_screen=',0
s_hdr_mtp:          db ' mtp=',0
s_hdr_pp2:          db ' pp2=',0
s_hdr_layers:       db ' layers=',0
s_hdr_out:          db '--- OUTPUT ---',10,0
s_hdr_end:          db 10,'--- BENCHMARK ---',10,0

s_m_prefill:        db 'Prefill tok/s:            ',0
s_m_decode:         db 'Decode tok/s:             ',0
s_m_ttft:           db 'TTFT (s):                 ',0
s_m_wall:           db 'Wall time (s):            ',0
s_m_spec:           db 'Spec-decode hit rate (%): -',10,0
s_m_spec_pfx:       db 'Spec-decode hit rate (%): ',0
s_m_spec_mid1:      db '% (',0
s_m_spec_sl:        db '/',0
s_m_spec_mid2:      db ', ',0
s_m_spec_mid3:      db ' tok/round, rounds=',0
s_m_spec_mid4:      db ', draft=',0
s_m_spec_mid5:      db ' ms/rnd, verify=',0
s_m_spec_end:       db ' ms/rnd)',10,0
s_m_mem:            db 'Peak memory (GiB):        ',0
s_m_mem_gpu:        db ' (GPU=',0
s_m_mem_host:       db ' GiB, Host VmHWM=',0
s_m_mem_end:        db ' GiB)',10,0
s_m_toks:           db 'Tokens:                   prompt=',0
s_m_gen:            db ' generated=',0

s_st_pool_a:        db '[STREAM] Pool A (VRAM):   hits=',0
s_st_pool_b:        db '[STREAM] Pool B (RAM):    hits=',0
s_st_miss:          db ' misses=',0
s_st_evict:         db ' evictions=',0
s_st_hitpct:        db ' hit_rate=',0
s_st_pct:           db '%',10,0
s_st_ssd:           db '[STREAM] SSD I/O:         reads=',0
s_st_gib:           db ' bytes=',0
s_st_gib_u:         db ' GiB (uring=',0
s_st_rp:            db ')',10,0
s_st_eng0:          db '[ENGRAM] L1  table:       hits=',0
s_st_eng1:          db '[ENGRAM] L14 table:       hits=',0
s_st_ssd_r:         db ' ssd_reads=',0
s_st_eng_off:       db '[ENGRAM] Disabled or shards incomplete (mask=0)',10,0
s_st_warm:          db '[WARM]   Pool B warmed:   slots=',0
s_st_warm_t:        db ' time=',0
s_st_warm_s:        db ' s',10,0

s_dot:              db '.',0
s_neg:              db '-',0
s_nl:               db 10,0

; [PROFILE] output strings
s_pr_hdr_pf:        db 10,'[PROFILE] === Prefill Layer-Major (N=',0
s_pr_l019:          db ', L0..19=',0
s_pr_l2039:         db ', L20..39=',0
s_pr_wall:          db ', wall=',0
s_pr_ms_end:        db ' ms) ===',10,0
s_pr_pfx:           db '[PROFILE] ',0
s_pr_tot:           db ' tot=',0
s_pr_ms_lp:         db ' ms (',0
s_pr_pct_end:       db '%)',10,0
s_pr_pct_sep1:      db '%) | L0..19=',0
s_pr_ms_per_l:      db ' ms/L) | L20..39=',0
s_pr_ms_per_l_end:  db ' ms/L)',10,0
s_pr_moe_st1:       db '[PROFILE] MoE L0..19:  waves=',0
s_pr_moe_st2:       db '[PROFILE] MoE L20..39: waves=',0
s_pr_wcnt:          db ' w_cnt=',0
s_pr_assign:        db ' assign=',0
s_pr_hits:          db ' hits=',0
s_pr_misses:        db ' misses=',0
s_pr_hdr_dec:       db 10,'[PROFILE] === Decode (steps=',0
s_pr_dec_tot:       db ', total=',0
s_pr_dec_mspt:      db ' ms, ',0
s_pr_dec_mspt_end:  db ' ms/tok) ===',10,0
s_pr_dec_sep:       db ' ms | ',0
s_pr_dec_mspt_lp:   db ' ms/tok (',0

; 24-char aligned phase labels
s_pl_pf_setup:      db 'pf_setup                ',0
s_pl_pf_embed:      db 'pf_embed                ',0
s_pl_pf_eng_io:     db 'pf_engram_io            ',0
s_pl_pf_eng_gpu:    db 'pf_engram_gpu           ',0
s_pl_pf_attn_hc:    db 'pf_attn_hc_proj         ',0
s_pl_pf_idx_proj:   db 'pf_indexer_proj         ',0
s_pl_pf_idx_st:     db 'pf_indexer_score_topk   ',0
s_pl_pf_csa:        db 'pf_csa_attn             ',0
s_pl_pf_attn_out:   db 'pf_attn_out             ',0
s_pl_pf_ffn_rtr:    db 'pf_ffn_hc_router        ',0
s_pl_pf_shexp:      db 'pf_shexp                ',0
s_pl_pf_moe_csr:    db 'pf_moe_host_csr         ',0
s_pl_pf_moe_io:     db 'pf_moe_io_wait          ',0
s_pl_pf_moe_bnc:    db 'pf_moe_bounce           ',0
s_pl_pf_moe_gpu:    db 'pf_moe_gpu (gu+dn+scat) ',0
s_pl_pf_moe_gu:     db '  - pf_moe_gu           ',0
s_pl_pf_moe_dn:     db '  - pf_moe_dn           ',0
s_pl_pf_moe_scat:   db '  - pf_moe_scatter      ',0
s_pl_pf_ffn_post:   db 'pf_ffn_post             ',0
s_pl_pf_head:       db 'pf_final_head           ',0
s_pl_pf_sum:        db 'SUM(prefill phases)     ',0

s_pl_dec_embed:     db 'dec_embed               ',0
s_pl_dec_eng_io:    db 'dec_engram_io           ',0
s_pl_dec_eng_gpu:   db 'dec_engram_gpu          ',0
s_pl_dec_attn_hc:   db 'dec_attn_hc_proj        ',0
s_pl_dec_idx:       db 'dec_indexer             ',0
s_pl_dec_csa:       db 'dec_csa_attn            ',0
s_pl_dec_attn_out:  db 'dec_attn_out            ',0
s_pl_dec_ffn_rtr:   db 'dec_ffn_hc_router_sync  ',0
s_pl_dec_shexp:     db 'dec_shexp               ',0
s_pl_dec_moe_io:    db 'dec_moe_resolve_io      ',0
s_pl_dec_moe_gu:    db 'dec_moe_gu              ',0
s_pl_dec_moe_dn:    db 'dec_moe_dn              ',0
s_pl_dec_ffn_post:  db 'dec_ffn_post            ',0
s_pl_dec_head:      db 'dec_final_head          ',0
s_pl_dec_sum:       db 'SUM(decode phases)      ',0

align 8
pf_phase_labels:
    dq s_pl_pf_eng_io
    dq s_pl_pf_eng_gpu
    dq s_pl_pf_attn_hc
    dq s_pl_pf_idx_proj
    dq s_pl_pf_idx_st
    dq s_pl_pf_csa
    dq s_pl_pf_attn_out
    dq s_pl_pf_ffn_rtr
    dq s_pl_pf_shexp
    dq s_pl_pf_moe_csr
    dq s_pl_pf_moe_io
    dq s_pl_pf_moe_bnc
    dq s_pl_pf_moe_gu
    dq s_pl_pf_moe_dn
    dq s_pl_pf_moe_scat
    dq s_pl_pf_ffn_post

dec_phase_labels:
    dq s_pl_dec_embed
    dq s_pl_dec_eng_io
    dq s_pl_dec_eng_gpu
    dq s_pl_dec_attn_hc
    dq s_pl_dec_idx
    dq s_pl_dec_csa
    dq s_pl_dec_attn_out
    dq s_pl_dec_ffn_rtr
    dq s_pl_dec_shexp
    dq s_pl_dec_moe_io
    dq s_pl_dec_moe_gu
    dq s_pl_dec_moe_dn
    dq s_pl_dec_ffn_post
    dq s_pl_dec_head

align 8
f64_1e9:            dq 1000000000.0
f64_1e6:            dq 1000000.0
f64_100:            dq 100.0
f64_1000:           dq 1000.0
f64_gib:            dq 1073741824.0
f64_kib_to_gib:     dq 1048576.0
f64_ema_alpha:      dq 0.2
f64_ema_beta:       dq 0.8
f64_step_min:       dq 1.0
f64_step_max:       dq 25.0
f64_one:            dq 1.0

section .bss

alignb 64
g_ctx:              resb Dsv41Ctx_size
alignb 16
g_ws_opts:          resb WsCliOpts_size
g_init_cfg:         resb Dsv41InitCfg_size
g_ws_stats:         resb WsStats_size
alignb 16
g_prompt_ids:       resd MAIN_MAX_PROMPT_TOKS
g_ds_draft_picks:   resd 8
g_ds_draft_conf:    resd 8
g_ds_vfy_toks:      resd 8
g_ds_vfy_out:       resd 8
g_dec_buf:          resb 1024
g_status_buf:       resb 4096
g_prompt_file_buf:  resb 262144

section .text

global _start

; ============================================================================
; Internal: m_now_ns() -> rax (CLOCK_MONOTONIC ns)
; ============================================================================
m_now_ns:
    sub rsp, 24
    mov edi, CLOCK_MONOTONIC
    lea rsi, [rsp]
    mov eax, SYS_clock_gettime
    syscall
    mov rax, [rsp]
    imul rax, rax, 1000000000
    add rax, [rsp + 8]
    add rsp, 24
    ret

; ============================================================================
; Internal: m_strlen(rdi = zstr) -> rax
; ============================================================================
m_strlen:
    xor eax, eax
.lp:
    cmp byte [rdi + rax], 0
    je .done
    inc rax
    jmp .lp
.done:
    ret

; ============================================================================
; Internal: m_streq(rdi = a, rsi = b) -> eax (1 eq, 0 ne)
; ============================================================================
m_streq:
.lp:
    mov al, [rdi]
    cmp al, [rsi]
    jne .ne
    test al, al
    jz .eq
    inc rdi
    inc rsi
    jmp .lp
.eq:
    mov eax, 1
    ret
.ne:
    xor eax, eax
    ret

; ============================================================================
; Internal: m_parse_u32(rdi = zstr) -> eax (and edx = 1 if >=1 digit else 0)
; ============================================================================
m_parse_u32:
    xor eax, eax
    xor edx, edx
    test rdi, rdi
    jz .done
.lp:
    movzx ecx, byte [rdi]
    sub ecx, '0'
    cmp ecx, 9
    ja .done
    mov edx, 1
    imul eax, eax, 10
    add eax, ecx
    inc rdi
    jmp .lp
.done:
    ret

; ============================================================================
; Internal: m_write_fd(edi = fd, rsi = buf, rdx = len)
; ============================================================================
m_write_fd:
    push rbx
    push r12
    push r13
    mov ebx, edi
    mov r12, rsi
    mov r13, rdx
.lp:
    test r13, r13
    jz .done
    mov eax, SYS_write
    mov edi, ebx
    mov rsi, r12
    mov rdx, r13
    syscall
    cmp rax, -4                     ; EINTR
    je .lp
    test rax, rax
    jle .done
    add r12, rax
    sub r13, rax
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_eprint(rdi = zstr) -> writes to stderr
; ============================================================================
m_eprint:
    push rbx
    mov rbx, rdi
    call m_strlen
    mov rdx, rax
    mov edi, 2
    mov rsi, rbx
    call m_write_fd
    pop rbx
    ret

; ============================================================================
; Internal: m_eprint_u64(rdi = val)
; ============================================================================
m_eprint_u64:
    sub rsp, 40
    lea rsi, [rsp + 32]
    mov byte [rsi], 0
    mov rax, rdi
    mov r8d, 10
    test rax, rax
    jnz .lp
    dec rsi
    mov byte [rsi], '0'
    jmp .wr
.lp:
    test rax, rax
    jz .wr
    xor edx, edx
    div r8
    add dl, '0'
    dec rsi
    mov [rsi], dl
    jmp .lp
.wr:
    lea rdx, [rsp + 32]
    sub rdx, rsi
    mov edi, 2
    call m_write_fd
    add rsp, 40
    ret

; ============================================================================
; Internal: m_eprint_i64(rdi = signed val)
; ============================================================================
m_eprint_i64:
    push rbx
    mov rbx, rdi
    test rbx, rbx
    jns .pos
    lea rdi, [s_neg]
    call m_eprint
    neg rbx
.pos:
    mov rdi, rbx
    call m_eprint_u64
    pop rbx
    ret

; ============================================================================
; Internal: m_eprint_f64_2(xmm0 = val) - prints non-negative f64 with 2 decimals
; ============================================================================
m_eprint_f64_2:
    sub rsp, 24
    mulsd xmm0, [f64_100]
    cvtsd2si rax, xmm0
    test rax, rax
    jns .ok
    xor eax, eax
.ok:
    xor edx, edx
    mov rcx, 100
    div rcx
    mov [rsp + 8], rdx              ; frac 0..99
    mov rdi, rax
    call m_eprint_u64
    lea rdi, [s_dot]
    call m_eprint
    mov rax, [rsp + 8]
    xor edx, edx
    mov ecx, 10
    div ecx
    add al, '0'
    mov [rsp], al
    add dl, '0'
    mov [rsp + 1], dl
    mov edi, 2
    lea rsi, [rsp]
    mov edx, 2
    call m_write_fd
    add rsp, 24
    ret

; ============================================================================
; Internal: m_eprint_f64_3(xmm0 = val) - prints non-negative f64 with 3 decimals
; ============================================================================
m_eprint_f64_3:
    sub rsp, 24
    mulsd xmm0, [f64_1000]
    cvtsd2si rax, xmm0
    test rax, rax
    jns .ok
    xor eax, eax
.ok:
    xor edx, edx
    mov rcx, 1000
    div rcx
    mov [rsp + 8], rdx              ; frac 0..999
    mov rdi, rax
    call m_eprint_u64
    lea rdi, [s_dot]
    call m_eprint
    mov rax, [rsp + 8]
    xor edx, edx
    mov ecx, 100
    div ecx
    add al, '0'
    mov [rsp], al
    mov eax, edx
    xor edx, edx
    mov ecx, 10
    div ecx
    add al, '0'
    mov [rsp + 1], al
    add dl, '0'
    mov [rsp + 2], dl
    mov edi, 2
    lea rsi, [rsp]
    mov edx, 3
    call m_write_fd
    add rsp, 24
    ret

; ============================================================================
; Internal: m_read_vmhwm_kib() -> rax (peak host RSS KiB from /proc/self/status)
; ============================================================================
m_read_vmhwm_kib:
    push rbx
    push r12
    sub rsp, 8

    mov eax, SYS_openat
    mov edi, AT_FDCWD
    lea rsi, [s_proc_status]
    mov edx, O_RDONLY
    xor r10d, r10d
    syscall
    test rax, rax
    js .zero
    mov ebx, eax

    mov eax, SYS_read
    mov edi, ebx
    lea rsi, [g_status_buf]
    mov edx, 4095
    syscall
    mov r12, rax
    mov eax, SYS_close
    mov edi, ebx
    syscall
    test r12, r12
    jle .zero
    mov byte [g_status_buf + r12], 0

    ; Search for "VmHWM:"
    lea r8, [g_status_buf]
    lea r9, [g_status_buf + r12]
.scan:
    lea rax, [r8 + 6]
    cmp rax, r9
    ja .zero
    cmp byte [r8 + 0], 'V'
    jne .nx
    cmp byte [r8 + 1], 'm'
    jne .nx
    cmp byte [r8 + 2], 'H'
    jne .nx
    cmp byte [r8 + 3], 'W'
    jne .nx
    cmp byte [r8 + 4], 'M'
    jne .nx
    cmp byte [r8 + 5], ':'
    jne .nx
    add r8, 6
.ws:
    movzx eax, byte [r8]
    cmp al, ' '
    je .ws_inc
    cmp al, 9
    je .ws_inc
    jmp .parse
.ws_inc:
    inc r8
    jmp .ws
.parse:
    xor rax, rax
.dig:
    movzx ecx, byte [r8]
    sub ecx, '0'
    cmp ecx, 9
    ja .ret
    imul rax, rax, 10
    add rax, rcx
    inc r8
    jmp .dig
.nx:
    inc r8
    jmp .scan
.zero:
    xor eax, eax
.ret:
    add rsp, 8
    pop r12
    pop rbx
    ret

; ============================================================================
; Entry Point: _start
; ============================================================================
_start:
    mov r12, [rsp]                  ; argc
    lea r13, [rsp + 8]              ; argv
    and rsp, -16
    sub rsp, 224
    ; Stack locals:
    ;   [rsp + 0x00]: const char *model_dir
    ;   [rsp + 0x08]: const char *prompt_str
    ;   [rsp + 0x10]: u32 max_tokens
    ;   [rsp + 0x14]: u32 max_seq
    ;   [rsp + 0x18]: u32 no_engram
    ;   [rsp + 0x1C]: u32 chat_mode
    ;   [rsp + 0x20]: u32 debug_stats
    ;   [rsp + 0x24]: u32 pf_chunk
    ;   [rsp + 0x28]: u64 n_prompt
    ;   [rsp + 0x30]: u64 t_start
    ;   [rsp + 0x38]: u64 t_first
    ;   [rsp + 0x40]: u64 t_end
    ;   [rsp + 0x48]: u64 gen_count
    ;   [rsp + 0x50]: u32 cur_tok
    ;   [rsp + 0x54]: u32 cur_pos
    ;   [rsp + 0x58]: u32 kfd_ok
    ;   [rsp + 0x5C]: u32 tok_ok
    ;   [rsp + 0x60]: u32 ctx_ok
    ;   [rsp + 0x64]: u32 no_head_screen
    ;   [rsp + 0x80]: u32 smoke_layers
    ;   [rsp + 0x88]: const char *prompt_file
    ;   [rsp + 0x90]: u32 no_mtp
    ;   [rsp + 0x94]: u32 mtp_max_draft
    ;   [rsp + 0x98]: u32 mtp_fixed_r
    ;   [rsp + 0xA0]: u64 ds_t0
    ;   [rsp + 0xA8]: u32 ds_R
    ;   [rsp + 0xAC]: u32 ds_accepted

    lea rax, [s_default_model]
    mov [rsp + 0x00], rax
    mov qword [rsp + 0x08], 0
    mov dword [rsp + 0x10], MAIN_DEFAULT_MAX_TOKS
    mov dword [rsp + 0x14], DSV41_DEFAULT_MAX_SEQ
    mov dword [rsp + 0x18], 0
    mov dword [rsp + 0x1C], 0
    mov dword [rsp + 0x20], 0
    mov dword [rsp + 0x24], DSV41_DEFAULT_PF_CHUNK
    mov dword [rsp + 0x58], 0
    mov dword [rsp + 0x5C], 0
    mov dword [rsp + 0x60], 0
    mov dword [rsp + 0x64], 0
    mov dword [rsp + 0x80], 0
    mov qword [rsp + 0x88], 0
    mov dword [rsp + 0x90], 0
    mov dword [rsp + 0x94], 0
    mov dword [rsp + 0x98], 0
    mov dword [rsp + 0xB0], 0       ; layer_major_opt (0=auto >=512, 1=on, -1=off)
    mov dword [rsp + 0xB4], 0       ; use_layer_major resolved (0 or 1)
    mov dword [rsp + 0xB8], 0       ; no_ced (0=CED on at L20, 1=disabled)
    mov dword [rsp + 0xBC], 0       ; pf_fp16 (0=INT8 prefill on >=192, 1=FP16)
    mov dword [rsp + 0xC0], 0       ; pp2 (0=1-GPU, 1=2-GPU pipeline split)
    mov dword [rsp + 0xC4], 0       ; stream_vram1_gb (0=default 27 when --pp2)
    mov dword [rsp + 0xC8], 0       ; pp2_split (0=default DSV41_PP2_SPLIT_LAYER)

    ; Initialize streaming options from env
    lea rdi, [g_ws_opts]
%ifdef GFX1151
    mov esi, 1
%else
    xor esi, esi
%endif
    call ws_parse_env

    ; Parse CLI arguments (i = 1 .. argc-1)
    mov r14d, 1
.arg_lp:
    cmp r14, r12
    jae .args_done
    mov r15, [r13 + r14*8]          ; arg = argv[i]
    xor rbx, rbx
    lea rax, [r14 + 1]
    cmp rax, r12
    jae .no_next
    mov rbx, [r13 + rax*8]          ; next_arg = argv[i+1]
.no_next:
    ; Try ws_parse_arg first
    lea rdi, [g_ws_opts]
    mov rsi, r15
    mov rdx, rbx
    call ws_parse_arg
    test eax, eax
    jz .chk_model
    add r14, rax
    jmp .arg_lp

.chk_model:
    mov rdi, r15
    lea rsi, [s_opt_model]
    call m_streq
    test eax, eax
    jz .chk_prompt
    test rbx, rbx
    jz .arg_inc1
    mov [rsp + 0x00], rbx
    add r14, 2
    jmp .arg_lp

.chk_prompt:
    mov rdi, r15
    lea rsi, [s_opt_prompt]
    call m_streq
    test eax, eax
    jz .chk_pfile
    test rbx, rbx
    jz .arg_inc1
    mov [rsp + 0x08], rbx
    add r14, 2
    jmp .arg_lp

.chk_pfile:
    mov rdi, r15
    lea rsi, [s_opt_prompt_file]
    call m_streq
    test eax, eax
    jz .chk_max_tok
    test rbx, rbx
    jz .arg_inc1
    mov [rsp + 0x88], rbx
    add r14, 2
    jmp .arg_lp

.chk_max_tok:
    mov rdi, r15
    lea rsi, [s_opt_max_tokens]
    call m_streq
    test eax, eax
    jz .chk_max_seq
    test rbx, rbx
    jz .arg_inc1
    mov rdi, rbx
    call m_parse_u32
    test eax, eax
    jz .mt_skip
    mov [rsp + 0x10], eax
.mt_skip:
    add r14, 2
    jmp .arg_lp

.chk_max_seq:
    mov rdi, r15
    lea rsi, [s_opt_max_seq]
    call m_streq
    test eax, eax
    jz .chk_pf_chunk
    test rbx, rbx
    jz .arg_inc1
    mov rdi, rbx
    call m_parse_u32
    test eax, eax
    jz .ms_skip
    mov [rsp + 0x14], eax
.ms_skip:
    add r14, 2
    jmp .arg_lp

.chk_pf_chunk:
    mov rdi, r15
    lea rsi, [s_opt_pf_chunk]
    call m_streq
    test eax, eax
    jz .chk_layer_major
    test rbx, rbx
    jz .arg_inc1
    mov rdi, rbx
    call m_parse_u32
    test eax, eax
    jz .pfc_skip
    mov [rsp + 0x24], eax
.pfc_skip:
    add r14, 2
    jmp .arg_lp

.chk_layer_major:
    mov rdi, r15
    lea rsi, [s_opt_layer_major]
    call m_streq
    test eax, eax
    jnz .set_lm_on
    mov rdi, r15
    lea rsi, [s_opt_pf_lm]
    call m_streq
    test eax, eax
    jz .chk_no_lm
.set_lm_on:
    mov dword [rsp + 0xB0], 1
    jmp .arg_inc1

.chk_no_lm:
    mov rdi, r15
    lea rsi, [s_opt_no_lm]
    call m_streq
    test eax, eax
    jz .chk_no_ced
    mov dword [rsp + 0xB0], -1
    jmp .arg_inc1

.chk_no_ced:
    mov rdi, r15
    lea rsi, [s_opt_no_ced]
    call m_streq
    test eax, eax
    jz .chk_pf_fp16
    mov dword [rsp + 0xB8], 1
    jmp .arg_inc1

.chk_pf_fp16:
    mov rdi, r15
    lea rsi, [s_opt_pf_fp16]
    call m_streq
    test eax, eax
    jz .chk_no_hscr
    mov dword [rsp + 0xBC], 1
    jmp .arg_inc1

.chk_no_hscr:
    mov rdi, r15
    lea rsi, [s_opt_no_head_scr]
    call m_streq
    test eax, eax
    jz .chk_smoke_l
    mov dword [rsp + 0x64], 1
    jmp .arg_inc1

.chk_smoke_l:
    mov rdi, r15
    lea rsi, [s_opt_smoke_layers]
    call m_streq
    test eax, eax
    jz .chk_no_eng
    test rbx, rbx
    jz .arg_inc1
    mov rdi, rbx
    call m_parse_u32
    mov [rsp + 0x80], eax
    add r14, 2
    jmp .arg_lp

.chk_no_eng:
    mov rdi, r15
    lea rsi, [s_opt_no_engram]
    call m_streq
    test eax, eax
    jz .chk_mtp
    mov dword [rsp + 0x18], 1
    jmp .arg_inc1

.chk_mtp:
    mov rdi, r15
    lea rsi, [s_opt_mtp]
    call m_streq
    test eax, eax
    jz .chk_no_mtp
    mov dword [rsp + 0x90], 0
    jmp .arg_inc1

.chk_no_mtp:
    mov rdi, r15
    lea rsi, [s_opt_no_mtp]
    call m_streq
    test eax, eax
    jz .chk_mtp_depth
    mov dword [rsp + 0x90], 1
    jmp .arg_inc1

.chk_mtp_depth:
    mov rdi, r15
    lea rsi, [s_opt_mtp_depth]
    call m_streq
    test eax, eax
    jz .chk_mtp_fixed_r
    test rbx, rbx
    jz .arg_inc1
    mov rdi, rbx
    call m_parse_u32
    mov [rsp + 0x94], eax
    add r14, 2
    jmp .arg_lp

.chk_mtp_fixed_r:
    mov rdi, r15
    lea rsi, [s_opt_mtp_fixed_r]
    call m_streq
    test eax, eax
    jz .chk_chat
    test rbx, rbx
    jz .arg_inc1
    mov rdi, rbx
    call m_parse_u32
    mov [rsp + 0x98], eax
    add r14, 2
    jmp .arg_lp

.chk_chat:
    mov rdi, r15
    lea rsi, [s_opt_chat]
    call m_streq
    test eax, eax
    jz .chk_dbg
    mov dword [rsp + 0x1C], 1
    jmp .arg_inc1

.chk_dbg:
    mov rdi, r15
    lea rsi, [s_opt_debug]
    call m_streq
    test eax, eax
    jz .chk_prof
    mov dword [rsp + 0x20], 1
    jmp .arg_inc1

.chk_prof:
    mov rdi, r15
    lea rsi, [s_opt_profile]
    call m_streq
    test eax, eax
    jz .chk_pp2
    mov dword [g_dsv41_prof + Dsv41Prof.enabled], 1
    jmp .arg_inc1

.chk_pp2:
    mov rdi, r15
    lea rsi, [s_opt_pp2]
    call m_streq
    test eax, eax
    jz .chk_pp2_split
    mov dword [rsp + 0xC0], 1
    jmp .arg_inc1

.chk_pp2_split:
    mov rdi, r15
    lea rsi, [s_opt_pp2_split]
    call m_streq
    test eax, eax
    jz .chk_vram1
    test rbx, rbx
    jz .arg_inc1
    mov rdi, rbx
    call m_parse_u32
    cmp eax, 20
    jb .pp2s_skip
    cmp eax, 37
    ja .pp2s_skip
    mov [rsp + 0xC8], eax
.pp2s_skip:
    add r14, 2
    jmp .arg_lp

.chk_vram1:
    mov rdi, r15
    lea rsi, [s_opt_vram1_gb]
    call m_streq
    test eax, eax
    jz .chk_help
    test rbx, rbx
    jz .arg_inc1
    mov rdi, rbx
    call m_parse_u32
    test eax, eax
    jz .v1_skip
    mov [rsp + 0xC4], eax
.v1_skip:
    add r14, 2
    jmp .arg_lp

.chk_help:
    mov rdi, r15
    lea rsi, [s_opt_help]
    call m_streq
    test eax, eax
    jnz .show_help
    mov rdi, r15
    lea rsi, [s_opt_h]
    call m_streq
    test eax, eax
    jnz .show_help

    ; Positional arguments: [prompt] [max_tokens]
    cmp byte [r15], '-'
    je .arg_inc1
    cmp qword [rsp + 0x08], 0
    jne .pos_tok
    mov [rsp + 0x08], r15
    jmp .arg_inc1
.pos_tok:
    mov rdi, r15
    call m_parse_u32
    test edx, edx
    jz .arg_inc1
    test eax, eax
    jz .arg_inc1
    mov [rsp + 0x10], eax

.arg_inc1:
    inc r14
    jmp .arg_lp

.show_help:
    lea rdi, [s_usage]
    call m_eprint
    xor edi, edi
    mov eax, SYS_exit
    syscall

.args_done:
    ; If --prompt-file was supplied, read it into g_prompt_file_buf
    mov rsi, [rsp + 0x88]
    test rsi, rsi
    jz .chk_def_prompt
    mov eax, SYS_openat
    mov edi, AT_FDCWD
    mov edx, O_RDONLY
    xor r10d, r10d
    syscall
    test rax, rax
    js .fail_pfile
    mov ebx, eax
    xor r14d, r14d                  ; total bytes read
.pf_rd_lp:
    mov edx, 262143
    sub edx, r14d
    jle .pf_rd_done
    mov eax, SYS_read
    mov edi, ebx
    lea rsi, [g_prompt_file_buf + r14]
    syscall
    cmp rax, -4
    je .pf_rd_lp
    test rax, rax
    jle .pf_rd_done
    add r14, rax
    jmp .pf_rd_lp
.pf_rd_done:
    mov eax, SYS_close
    mov edi, ebx
    syscall
    mov byte [g_prompt_file_buf + r14], 0
    lea rax, [g_prompt_file_buf]
    mov [rsp + 0x08], rax

.chk_def_prompt:
    cmp qword [rsp + 0x08], 0
    jne .prompt_ok
    lea rax, [s_default_prompt]
    mov [rsp + 0x08], rax
.prompt_ok:

    ; Apply engine default streaming mode if none specified
    cmp dword [g_ws_opts + WsCliOpts.mode], 0
    jne .ws_res
%ifdef GFX1151
    mov dword [g_ws_opts + WsCliOpts.mode], WS_MODE_SSD_TO_UNIFIED
%else
    mov dword [g_ws_opts + WsCliOpts.mode], WS_MODE_SSD_TO_RAM_TO_VRAM
%endif
.ws_res:
%ifndef GFX1151
    cmp dword [g_ws_opts + WsCliOpts.vram_gb], 0
    jne .ws_v1_def
    mov eax, 20
    cmp dword [rsp + 0xC0], 0
    je .ws_v0_set
    cmp dword [rsp + 0x90], 0       ; no_mtp != 0?
    je .ws_v0_set
    mov eax, 24
.ws_v0_set:
    mov [g_ws_opts + WsCliOpts.vram_gb], eax
.ws_v1_def:
    cmp dword [rsp + 0xC0], 0
    je .ws_res_go
    cmp dword [rsp + 0xC4], 0
    jne .ws_res_go
    mov dword [rsp + 0xC4], 29
.ws_res_go:
%endif
    lea rdi, [g_ws_opts]
    call ws_resolve_opts
    ; Default to O_DIRECT unless env explicitly set it to 0
    cmp dword [g_ws_opts + WsCliOpts.use_odirect], 0
    jne .od_ok
    mov dword [g_ws_opts + WsCliOpts.use_odirect], 1
.od_ok:

    ; 1. Initialize KFD runtime (1-GPU or 2-GPU --pp2)
%ifndef GFX1151
    cmp dword [rsp + 0xC0], 0
    je .kfd_single
    mov edi, 2
    call kfd_mgpu2_init
    cmp rax, 2
    jl .fail_pp2_gpus
    mov dword [rsp + 0x58], 1
    jmp .kfd_ok
.kfd_single:
%endif
    call kfd_init
    test rax, rax
    js .fail_kfd
    mov dword [rsp + 0x58], 1
.kfd_ok:

    ; 2. Load tokenizer from pack directory
    mov rdi, [rsp + 0x00]
    call dsv41_tok_init
    test eax, eax
    js .fail_tok
    mov dword [rsp + 0x5C], 1

    ; 3. Initialize DeepSeek-V4.1 streaming engine context
    lea rdi, [g_init_cfg]
    xor eax, eax
    mov ecx, Dsv41InitCfg_size / 8
    rep stosq

    mov rax, [rsp + 0x00]
    mov [g_init_cfg + Dsv41InitCfg.pack_dir], rax
    mov eax, [g_ws_opts + WsCliOpts.mode]
    mov [g_init_cfg + Dsv41InitCfg.ws_mode], eax
    mov eax, [g_ws_opts + WsCliOpts.is_unified]
    mov [g_init_cfg + Dsv41InitCfg.is_unified], eax
    mov rax, [g_ws_opts + WsCliOpts.vram_bytes]
    mov [g_init_cfg + Dsv41InitCfg.pool_a_bytes], rax
    mov rax, [g_ws_opts + WsCliOpts.ram_bytes]
    mov [g_init_cfg + Dsv41InitCfg.pool_b_bytes], rax
    mov eax, [g_ws_opts + WsCliOpts.promote_thresh]
    mov [g_init_cfg + Dsv41InitCfg.promote_thresh], eax
    mov eax, [g_ws_opts + WsCliOpts.use_odirect]
    mov [g_init_cfg + Dsv41InitCfg.use_odirect], eax
    mov eax, [rsp + 0x14]
    mov [g_init_cfg + Dsv41InitCfg.max_seq], eax
    mov eax, [rsp + 0x18]
    mov [g_init_cfg + Dsv41InitCfg.no_engram], eax
    mov eax, [rsp + 0x20]
    mov [g_init_cfg + Dsv41InitCfg.debug_stats], eax
    mov eax, [rsp + 0x64]
    mov [g_init_cfg + Dsv41InitCfg.no_head_screen], eax
    mov eax, [rsp + 0x24]
    mov [g_init_cfg + Dsv41InitCfg.pf_chunk], eax
    mov eax, [rsp + 0x80]
    mov [g_init_cfg + Dsv41InitCfg.smoke_layers], eax
    mov eax, [rsp + 0x90]
    mov [g_init_cfg + Dsv41InitCfg.no_mtp], eax
    mov eax, [rsp + 0x94]
    mov [g_init_cfg + Dsv41InitCfg.mtp_max_draft], eax
    mov eax, [rsp + 0x98]
    mov [g_init_cfg + Dsv41InitCfg.mtp_fixed_r], eax
    mov eax, [rsp + 0xB8]
    mov [g_init_cfg + Dsv41InitCfg.no_ced], eax
    mov eax, [rsp + 0xBC]
    mov [g_init_cfg + Dsv41InitCfg.pf_fp16], eax
%ifndef GFX1151
    mov eax, [rsp + 0xC0]
    mov [g_init_cfg + Dsv41InitCfg.pp2], eax
    mov eax, [rsp + 0xC8]
    test eax, eax
    jnz .pp2_sp_set
    mov eax, DSV41_PP2_SPLIT_LAYER
.pp2_sp_set:
    mov [g_init_cfg + Dsv41InitCfg.split_layer], eax
    mov eax, [rsp + 0xC4]
    shl rax, 30
    mov [g_init_cfg + Dsv41InitCfg.pool_a1_bytes], rax
%endif

    lea rdi, [g_ctx]
    lea rsi, [g_init_cfg]
    call dsv41_ctx_init
    test eax, eax
    js .fail_ctx
    mov dword [rsp + 0x60], 1

    lea rdi, [g_ctx + Dsv41Ctx.weights + Dsv41Weights.ws]
    call ws_print_banner

    ; 4. Tokenize prompt (prepend BOS; wrap in DeepSeek chat template if --chat)
    xor r14d, r14d                  ; n_prompt
    mov eax, [g_dsv41_tok_bos]
    mov [g_prompt_ids + r14*4], eax
    inc r14d

    cmp dword [rsp + 0x1C], 0
    je .enc_raw
    mov eax, [g_dsv41_tok_user]
    cmp eax, 0xFFFFFFFF
    je .enc_raw
    mov [g_prompt_ids + r14*4], eax
    inc r14d

.enc_raw:
    mov rdi, [rsp + 0x08]
    call m_strlen
    mov rsi, rax
    mov rdi, [rsp + 0x08]
    lea rdx, [g_prompt_ids + r14*4]
    mov ecx, MAIN_MAX_PROMPT_TOKS - 16
    sub ecx, r14d
    call dsv41_tok_encode
    test rax, rax
    js .fail_enc
    add r14, rax

    ; Avoid duplicate BOS if prompt text itself started with BOS
    cmp r14, 2
    jb .chk_chat_end
    mov eax, [g_dsv41_tok_bos]
    cmp [g_prompt_ids + 4], eax
    jne .chk_chat_end
    ; Shift left by 1
    mov rcx, 1
.sh_bos:
    cmp rcx, r14
    jae .sh_bos_done
    mov edx, [g_prompt_ids + rcx*4]
    mov [g_prompt_ids + rcx*4 - 4], edx
    inc rcx
    jmp .sh_bos
.sh_bos_done:
    dec r14

.chk_chat_end:
    cmp dword [rsp + 0x1C], 0
    je .tok_ready
    mov eax, [g_dsv41_tok_assistant]
    cmp eax, 0xFFFFFFFF
    je .tok_ready
    mov [g_prompt_ids + r14*4], eax
    inc r14
    mov eax, [g_dsv41_tok_think]
    cmp eax, 0xFFFFFFFF
    je .tok_ready
    mov [g_prompt_ids + r14*4], eax
    inc r14
    ; Append newline token after <think>
    lea rdi, [s_nl_str]
    mov esi, 1
    lea rdx, [g_prompt_ids + r14*4]
    mov ecx, 4
    call dsv41_tok_encode
    test rax, rax
    jle .tok_ready
    add r14, rax

.tok_ready:
    mov [rsp + 0x28], r14           ; n_prompt

    ; Resolve Layer-Major Prefill decision (default ON for n_prompt >= 512, or any >=2 under --pp2)
    xor eax, eax
    mov ecx, [rsp + 0xB0]
    cmp ecx, -1
    je .lm_dec_done
    cmp r14, 2
    jb .lm_dec_done
    cmp ecx, 1
    je .lm_dec_yes
%ifndef GFX1151
    cmp dword [rsp + 0xC0], 0
    jne .lm_dec_yes
%endif
    cmp r14, 512
    jb .lm_dec_done
.lm_dec_yes:
    mov eax, 1
.lm_dec_done:
    mov [rsp + 0xB4], eax

    ; Print run header
    lea rdi, [s_hdr_prompt]
    call m_eprint
    mov rdi, r14
    call m_eprint_u64
    lea rdi, [s_hdr_maxtok]
    call m_eprint
    mov edi, [rsp + 0x10]
    call m_eprint_u64
    lea rdi, [s_hdr_maxseq]
    call m_eprint
    mov edi, [g_ctx + Dsv41Ctx.max_seq]
    call m_eprint_u64
    lea rdi, [s_hdr_eng]
    call m_eprint
    mov edi, [g_ctx + Dsv41Ctx.engram_active_mask]
    call m_eprint_u64
    lea rdi, [s_hdr_pfc]
    call m_eprint
    mov edi, [g_ctx + Dsv41Ctx.pf_chunk]
    call m_eprint_u64
    lea rdi, [s_hdr_lm]
    call m_eprint
    mov edi, [rsp + 0xB4]
    call m_eprint_u64
    lea rdi, [s_hdr_hscr]
    call m_eprint
    mov edi, [g_ctx + Dsv41Ctx.head_screen_active]
    call m_eprint_u64
    lea rdi, [s_hdr_mtp]
    call m_eprint
    mov edi, [g_ctx + Dsv41Ctx.ds_active]
    call m_eprint_u64
%ifndef GFX1151
    cmp dword [g_ctx + Dsv41Ctx.pp2], 0
    je .hdr_ly
    lea rdi, [s_hdr_pp2]
    call m_eprint
    mov edi, [g_ctx + Dsv41Ctx.pp2]
    call m_eprint_u64
.hdr_ly:
%endif
    lea rdi, [s_hdr_layers]
    call m_eprint
    mov edi, [g_ctx + Dsv41Ctx.n_layers]
    call m_eprint_u64
    lea rdi, [s_nl]
    call m_eprint
    lea rdi, [s_hdr_out]
    call m_eprint

    ; Pre-allocate Layer-Major prefill arenas BEFORE stamping t_start so TTFT never
    ; pays cold KFD page-table allocation (~564-657 ms on Halo)!
    cmp dword [rsp + 0xB4], 0
    je .pf_stamp_start
    lea rdi, [g_ctx]
    mov esi, [rsp + 0x28]
    call dsv41_prefill_warmup
    test eax, eax
    js .fail_step

.pf_stamp_start:
    ; 5. Prefill prompt tokens 0 .. n_prompt - 1 (Layer-Major or batched WMMA chunks)
    call m_now_ns
    mov [rsp + 0x30], rax           ; t_start

    cmp dword [rsp + 0xB4], 0
    je .pf_chunk_start
    lea rdi, [g_ctx]
    lea rsi, [g_prompt_ids]
    mov edx, [rsp + 0x28]
    mov ecx, 1                      ; want_logits = 1
    call dsv41_prefill_layer_major
    test eax, eax
    js .fail_step
    mov [rsp + 0x50], eax           ; cur_tok
    mov r15, [rsp + 0x28]           ; cur_pos = n_prompt
    jmp .pf_done

.pf_chunk_start:
    xor r15d, r15d                  ; pos = 0
.pf_lp:
    mov r14, [rsp + 0x28]           ; n_prompt
    cmp r15, r14
    jae .pf_done
    mov rax, r14
    sub rax, r15                    ; rem = n_prompt - pos
    mov ecx, [g_ctx + Dsv41Ctx.pf_chunk]
    cmp rax, rcx
    cmova rax, rcx                  ; chunk = min(rem, pf_chunk)
    mov rbx, rax                    ; save chunk in rbx

    xor r8d, r8d                    ; want_logits = 0
    lea rdx, [r15 + rbx]
    cmp rdx, r14
    jne .pf_go
    mov r8d, 1                      ; last chunk computes first output token
.pf_go:
    cmp ebx, 1
    ja .pf_batch
    lea rdi, [g_ctx]
    mov esi, [g_prompt_ids + r15*4]
    mov edx, r15d
    mov ecx, r8d
    call dsv41_step_token
    jmp .pf_chk
.pf_batch:
    lea rdi, [g_ctx]
    lea rsi, [g_prompt_ids + r15*4]
    mov edx, ebx
    mov ecx, r15d
    call dsv41_prefill_chunk
.pf_chk:
    test eax, eax
    js .fail_step
    mov [rsp + 0x50], eax           ; cur_tok
    add r15, rbx
    jmp .pf_lp

.pf_done:
    call m_now_ns
    mov [rsp + 0x38], rax           ; t_first
    mov [rsp + 0x54], r15d          ; cur_pos = n_prompt
    mov qword [rsp + 0x48], 0       ; gen_count = 0

    ; 6. Autoregressive greedy decode loop (DSpark speculative or B=1 serial)
    cmp dword [g_ctx + Dsv41Ctx.ds_active], 0
    jne .ds_dec_lp

.dec_lp:
    mov eax, [rsp + 0x50]           ; cur_tok
    cmp eax, [g_dsv41_tok_eos]
    je .dec_done
    mov ecx, [g_dsv41_tok_eot]
    cmp ecx, 0xFFFFFFFF
    je .dec_emit
    cmp eax, ecx
    je .dec_done

.dec_emit:
    mov edi, eax
    lea rsi, [g_dec_buf]
    mov edx, 1024
    call dsv41_tok_decode
    test rax, rax
    jle .dec_cnt
    mov edi, 1                      ; stdout
    lea rsi, [g_dec_buf]
    mov rdx, rax
    call m_write_fd

.dec_cnt:
    inc qword [rsp + 0x48]          ; gen_count++
    mov rax, [rsp + 0x48]
    mov ecx, [rsp + 0x10]           ; max_tokens
    cmp rax, rcx
    jae .dec_done
    mov edx, [rsp + 0x54]           ; cur_pos
    cmp edx, [g_ctx + Dsv41Ctx.max_seq]
    jae .dec_done

    lea rdi, [g_ctx]
    mov esi, [rsp + 0x50]           ; cur_tok
    mov edx, [rsp + 0x54]           ; cur_pos
    mov ecx, 1                      ; want_logits = 1
    call dsv41_step_token
    test eax, eax
    js .fail_step
    mov [rsp + 0x50], eax
    inc dword [rsp + 0x54]
    jmp .dec_lp

    ; --- DSpark 3-stage MTP speculative decode loop (exact greedy parity) ---
.ds_dec_lp:
    mov eax, [rsp + 0x50]           ; cur_tok
    cmp eax, [g_dsv41_tok_eos]
    je .dec_done
    mov ecx, [g_dsv41_tok_eot]
    cmp ecx, 0xFFFFFFFF
    je .ds_emit_cur
    cmp eax, ecx
    je .dec_done

.ds_emit_cur:
    mov edi, eax
    lea rsi, [g_dec_buf]
    mov edx, 1024
    call dsv41_tok_decode
    test rax, rax
    jle .ds_cnt_cur
    mov edi, 1
    lea rsi, [g_dec_buf]
    mov rdx, rax
    call m_write_fd

.ds_cnt_cur:
    inc qword [rsp + 0x48]          ; gen_count++
    mov eax, [rsp + 0x10]           ; max_tokens
    sub eax, [rsp + 0x48]           ; rem_tok = max_tokens - gen_count
    jle .dec_done
    mov edx, [g_ctx + Dsv41Ctx.max_seq]
    sub edx, [rsp + 0x54]           ; rem_seq = max_seq - cur_pos
    jle .dec_done

    ; max_r = min(1 + ds_max_draft, rem_tok, rem_seq)
    mov r14d, [g_ctx + Dsv41Ctx.ds_max_draft]
    inc r14d
    cmp r14d, eax
    cmova r14d, eax
    cmp r14d, edx
    cmova r14d, edx
    cmp r14d, 1
    jbe .ds_plain_step

    ; Draft K=5 candidate tokens + confidences
    call m_now_ns
    mov [rsp + 0xA0], rax
    lea rdi, [g_ctx]
    mov esi, [rsp + 0x50]           ; cur_tok
    mov edx, [rsp + 0x54]           ; cur_pos
    lea rcx, [g_ds_draft_picks]
    lea r8,  [g_ds_draft_conf]
    call dsv41_dspark_draft
    test eax, eax
    js .fail_step
    call m_now_ns
    sub rax, [rsp + 0xA0]
    add [g_ctx + Dsv41Ctx.ds_draft_ns], rax
    cvtsi2sd xmm0, rax
    divsd xmm0, [f64_1e6]
    mulsd xmm0, [f64_ema_alpha]
    movsd xmm1, [g_ctx + Dsv41Ctx.ds_ema_draft_ms]
    mulsd xmm1, [f64_ema_beta]
    addsd xmm0, xmm1
    movsd [g_ctx + Dsv41Ctx.ds_ema_draft_ms], xmm0

    ; Truncate max_r before any EOS/EOT in draft_picks[0 .. max_r - 2]
    xor ecx, ecx
    lea edx, [r14d - 1]
    mov r8d, [g_dsv41_tok_eos]
    mov r9d, [g_dsv41_tok_eot]
.ds_trunc_lp:
    cmp ecx, edx
    jae .ds_trunc_done
    mov eax, [g_ds_draft_picks + rcx*4]
    cmp eax, r8d
    je .ds_trunc_hit
    cmp r9d, 0xFFFFFFFF
    je .ds_trunc_nx
    cmp eax, r9d
    je .ds_trunc_hit
.ds_trunc_nx:
    inc ecx
    jmp .ds_trunc_lp
.ds_trunc_hit:
    lea r14d, [ecx + 1]             ; verify up to j, bonus becomes EOS/EOT
.ds_trunc_done:

    ; Choose optimal verify width R in [1 .. max_r]
    lea rdi, [g_ctx]
    lea rsi, [g_ds_draft_conf]
    mov edx, r14d
    call dsv41_dspark_choose_width
    mov [rsp + 0xA8], eax           ; R
    cmp eax, 1
    jbe .ds_plain_step

    ; Build vfy_toks[0] = cur_tok, vfy_toks[1..R-1] = draft_picks[0..R-2]
    mov ecx, [rsp + 0x50]
    mov [g_ds_vfy_toks + 0], ecx
    mov edx, 1
.ds_cp_vfy:
    cmp edx, eax
    jae .ds_run_vfy
    mov ecx, [g_ds_draft_picks + rdx*4 - 4]
    mov [g_ds_vfy_toks + rdx*4], ecx
    inc edx
    jmp .ds_cp_vfy

.ds_run_vfy:
    call m_now_ns
    mov [rsp + 0xA0], rax
    lea rdi, [g_ctx]
    lea rsi, [g_ds_vfy_toks]
    mov edx, [rsp + 0xA8]           ; R
    mov ecx, [rsp + 0x54]           ; cur_pos
    lea r8,  [g_ds_vfy_out]
    call dsv41_step_verify
    test eax, eax
    js .fail_step
    call m_now_ns
    sub rax, [rsp + 0xA0]
    add [g_ctx + Dsv41Ctx.ds_verify_ns], rax

    ; Update ds_ema_step_ms = clamp((vfy_ms - ema_plain) / (R - 1), 1.0, 25.0)
    cvtsi2sd xmm0, rax
    divsd xmm0, [f64_1e6]
    subsd xmm0, [g_ctx + Dsv41Ctx.ds_ema_plain_ms]
    mov eax, [rsp + 0xA8]
    dec eax
    cvtsi2sd xmm1, eax
    divsd xmm0, xmm1
    maxsd xmm0, [f64_step_min]
    minsd xmm0, [f64_step_max]
    mulsd xmm0, [f64_ema_alpha]
    movsd xmm1, [g_ctx + Dsv41Ctx.ds_ema_step_ms]
    mulsd xmm1, [f64_ema_beta]
    addsd xmm0, xmm1
    movsd [g_ctx + Dsv41Ctx.ds_ema_step_ms], xmm0

    ; Exact greedy maximal-acceptance check
    xor r14d, r14d                  ; accepted = 0
    mov r15d, [rsp + 0xA8]
    dec r15d                        ; R - 1 = drafted
.ds_acc_lp:
    cmp r14d, r15d
    jae .ds_acc_done
    mov eax, [g_ds_vfy_out + r14*4]
    cmp eax, [g_ds_draft_picks + r14*4]
    jne .ds_acc_done
    inc r14d
    jmp .ds_acc_lp
.ds_acc_done:
    mov [rsp + 0xAC], r14d          ; accepted

    ; Commit kept targets to ds_win_ring & restore ratio-2 pending if needed
    lea rdi, [g_ctx]
    mov esi, [rsp + 0x54]           ; cur_pos
    mov edx, [rsp + 0xA8]           ; R
    mov ecx, r14d                   ; accepted
    call dsv41_dspark_finish_verify
    test eax, eax
    js .fail_step

    ; Update speculative counters
    inc qword [g_ctx + Dsv41Ctx.ds_rounds]
    movsxd rax, r15d
    add [g_ctx + Dsv41Ctx.ds_drafted], rax
    movsxd rax, r14d
    add [g_ctx + Dsv41Ctx.ds_accepted], rax

    ; Emit accepted draft tokens draft_picks[0 .. accepted - 1]
    xor ebx, ebx
.ds_emit_acc:
    cmp ebx, r14d
    jae .ds_emit_acc_done
    mov edi, [g_ds_draft_picks + rbx*4]
    lea rsi, [g_dec_buf]
    mov edx, 1024
    call dsv41_tok_decode
    test rax, rax
    jle .ds_emit_acc_cnt
    mov edi, 1
    lea rsi, [g_dec_buf]
    mov rdx, rax
    call m_write_fd
.ds_emit_acc_cnt:
    inc qword [rsp + 0x48]          ; gen_count++
    inc ebx
    jmp .ds_emit_acc
.ds_emit_acc_done:
    ; Bonus token = vfy_out[accepted]; cur_pos += accepted + 1
    mov eax, [g_ds_vfy_out + r14*4]
    mov [rsp + 0x50], eax
    lea eax, [r14d + 1]
    add [rsp + 0x54], eax
    jmp .ds_dec_lp

.ds_plain_step:
    call m_now_ns
    mov [rsp + 0xA0], rax
    lea rdi, [g_ctx]
    mov esi, [rsp + 0x50]
    mov edx, [rsp + 0x54]
    mov ecx, 1
    call dsv41_step_token
    test eax, eax
    js .fail_step
    mov [rsp + 0x50], eax
    inc dword [rsp + 0x54]
    call m_now_ns
    sub rax, [rsp + 0xA0]
    add [g_ctx + Dsv41Ctx.ds_verify_ns], rax
    cvtsi2sd xmm0, rax
    divsd xmm0, [f64_1e6]
    mulsd xmm0, [f64_ema_alpha]
    movsd xmm1, [g_ctx + Dsv41Ctx.ds_ema_plain_ms]
    mulsd xmm1, [f64_ema_beta]
    addsd xmm0, xmm1
    movsd [g_ctx + Dsv41Ctx.ds_ema_plain_ms], xmm0
    inc qword [g_ctx + Dsv41Ctx.ds_rounds]
    jmp .ds_dec_lp

.dec_done:
    call m_now_ns
    mov [rsp + 0x40], rax           ; t_end

    ; 7. Print 6-column benchmark summary + streaming & Engram stats
    lea rdi, [s_hdr_end]
    call m_eprint

    ; Tokens summary
    lea rdi, [s_m_toks]
    call m_eprint
    mov rdi, [rsp + 0x28]
    call m_eprint_u64
    lea rdi, [s_m_gen]
    call m_eprint
    mov rdi, [rsp + 0x48]
    call m_eprint_u64
    lea rdi, [s_nl]
    call m_eprint

    ; ttft_s = (t_first - t_start) / 1e9
    mov rax, [rsp + 0x38]
    sub rax, [rsp + 0x30]
    cmp rax, 1
    jae .tt_ok
    mov rax, 1
.tt_ok:
    cvtsi2sd xmm0, rax
    divsd xmm0, [f64_1e9]
    movsd [rsp + 0x68], xmm0        ; ttft_s

    ; Prefill tok/s = n_prompt / ttft_s
    lea rdi, [s_m_prefill]
    call m_eprint
    mov rax, [rsp + 0x28]
    cvtsi2sd xmm0, rax
    divsd xmm0, [rsp + 0x68]
    call m_eprint_f64_2
    lea rdi, [s_nl]
    call m_eprint

    ; Decode tok/s = (gen_count - 1) / decode_s
    lea rdi, [s_m_decode]
    call m_eprint
    mov rax, [rsp + 0x48]
    cmp rax, 2
    jb .dec_zero
    dec rax
    cvtsi2sd xmm0, rax
    mov rdx, [rsp + 0x40]
    sub rdx, [rsp + 0x38]
    cmp rdx, 1
    jae .ds_ok
    mov rdx, 1
.ds_ok:
    cvtsi2sd xmm1, rdx
    divsd xmm1, [f64_1e9]
    divsd xmm0, xmm1
    call m_eprint_f64_2
    jmp .dec_pr_nl
.dec_zero:
    xorpd xmm0, xmm0
    call m_eprint_f64_2
.dec_pr_nl:
    lea rdi, [s_nl]
    call m_eprint

    ; TTFT (s)
    lea rdi, [s_m_ttft]
    call m_eprint
    movsd xmm0, [rsp + 0x68]
    call m_eprint_f64_3
    lea rdi, [s_nl]
    call m_eprint

    ; Wall time (s)
    lea rdi, [s_m_wall]
    call m_eprint
    mov rax, [rsp + 0x40]
    sub rax, [rsp + 0x30]
    cvtsi2sd xmm0, rax
    divsd xmm0, [f64_1e9]
    call m_eprint_f64_3
    lea rdi, [s_nl]
    call m_eprint

    ; Spec-decode hit rate (%)
    mov rax, [g_ctx + Dsv41Ctx.ds_drafted]
    test rax, rax
    jz .spec_dash
    lea rdi, [s_m_spec_pfx]
    call m_eprint
    mov rax, [g_ctx + Dsv41Ctx.ds_accepted]
    cvtsi2sd xmm0, rax
    mulsd xmm0, [f64_100]
    mov rcx, [g_ctx + Dsv41Ctx.ds_drafted]
    cvtsi2sd xmm1, rcx
    divsd xmm0, xmm1
    call m_eprint_f64_2
    lea rdi, [s_m_spec_mid1]
    call m_eprint
    mov rdi, [g_ctx + Dsv41Ctx.ds_accepted]
    call m_eprint_u64
    lea rdi, [s_m_spec_sl]
    call m_eprint
    mov rdi, [g_ctx + Dsv41Ctx.ds_drafted]
    call m_eprint_u64
    lea rdi, [s_m_spec_mid2]
    call m_eprint
    ; tok/round = 1 + accepted / rounds
    mov rax, [g_ctx + Dsv41Ctx.ds_accepted]
    cvtsi2sd xmm0, rax
    mov rcx, [g_ctx + Dsv41Ctx.ds_rounds]
    cvtsi2sd xmm1, rcx
    divsd xmm0, xmm1
    addsd xmm0, [f64_one]
    call m_eprint_f64_2
    lea rdi, [s_m_spec_mid3]
    call m_eprint
    mov rdi, [g_ctx + Dsv41Ctx.ds_rounds]
    call m_eprint_u64
    lea rdi, [s_m_spec_mid4]
    call m_eprint
    mov rax, [g_ctx + Dsv41Ctx.ds_draft_ns]
    cvtsi2sd xmm0, rax
    divsd xmm0, [f64_1e6]
    mov rcx, [g_ctx + Dsv41Ctx.ds_rounds]
    cvtsi2sd xmm1, rcx
    divsd xmm0, xmm1
    call m_eprint_f64_2
    lea rdi, [s_m_spec_mid5]
    call m_eprint
    mov rax, [g_ctx + Dsv41Ctx.ds_verify_ns]
    cvtsi2sd xmm0, rax
    divsd xmm0, [f64_1e6]
    mov rcx, [g_ctx + Dsv41Ctx.ds_rounds]
    cvtsi2sd xmm1, rcx
    divsd xmm0, xmm1
    call m_eprint_f64_2
    lea rdi, [s_m_spec_end]
    call m_eprint
    jmp .spec_done
.spec_dash:
    lea rdi, [s_m_spec]
    call m_eprint
.spec_done:

    ; Peak memory (GiB)
    call m_read_vmhwm_kib
    cvtsi2sd xmm1, rax
    divsd xmm1, [f64_kib_to_gib]    ; host VmHWM GiB
    movsd [rsp + 0x70], xmm1
    mov rax, [g_ctx + Dsv41Ctx.ctx_gpu_bytes]
    cvtsi2sd xmm0, rax
    divsd xmm0, [f64_gib]           ; GPU GiB
    movsd [rsp + 0x78], xmm0

    ; On unified APU (gfx1151), GTT allocations are counted in GPU bytes; report max(GPU, Host)
    ; On discrete GPU, total peak is GPU VRAM + Host RSS (show GPU + details)
    lea rdi, [s_m_mem]
    call m_eprint
    movsd xmm0, [rsp + 0x78]
    cmp dword [g_ctx + Dsv41Ctx.is_unified], 0
    jne .uni_mem
    addsd xmm0, [rsp + 0x70]
    jmp .pr_mem
.uni_mem:
    maxsd xmm0, [rsp + 0x70]
.pr_mem:
    call m_eprint_f64_2
    lea rdi, [s_m_mem_gpu]
    call m_eprint
    movsd xmm0, [rsp + 0x78]
    call m_eprint_f64_2
    lea rdi, [s_m_mem_host]
    call m_eprint
    movsd xmm0, [rsp + 0x70]
    call m_eprint_f64_2
    lea rdi, [s_m_mem_end]
    call m_eprint

    ; Streaming Pool A / Pool B / SSD stats (aggregated across all 3 buckets)
    lea rdi, [g_ctx + Dsv41Ctx.weights]
    lea rsi, [g_ws_stats]
    call dsv41_weights_get_stats

    lea rdi, [s_st_pool_a]
    call m_eprint
    mov rdi, [g_ws_stats + WsStats.vram_hits]
    call m_eprint_u64
    lea rdi, [s_st_miss]
    call m_eprint
    mov rdi, [g_ws_stats + WsStats.vram_misses]
    call m_eprint_u64
    lea rdi, [s_st_evict]
    call m_eprint
    mov rdi, [g_ws_stats + WsStats.vram_evictions]
    call m_eprint_u64
    lea rdi, [s_nl]
    call m_eprint

    lea rdi, [s_st_pool_b]
    call m_eprint
    mov rdi, [g_ws_stats + WsStats.host_hits]
    call m_eprint_u64
    lea rdi, [s_st_miss]
    call m_eprint
    mov rdi, [g_ws_stats + WsStats.host_misses]
    call m_eprint_u64
    lea rdi, [s_st_evict]
    call m_eprint
    mov rdi, [g_ws_stats + WsStats.host_evictions]
    call m_eprint_u64
    lea rdi, [s_st_hitpct]
    call m_eprint
    mov rax, [g_ws_stats + WsStats.host_hits]
    mov rcx, rax
    add rcx, [g_ws_stats + WsStats.host_misses]
    test rcx, rcx
    jz .pb_z
    cvtsi2sd xmm0, rax
    mulsd xmm0, [f64_100]
    cvtsi2sd xmm1, rcx
    divsd xmm0, xmm1
    call m_eprint_f64_2
    jmp .pb_end
.pb_z:
    xorpd xmm0, xmm0
    call m_eprint_f64_2
.pb_end:
    lea rdi, [s_st_pct]
    call m_eprint

    lea rdi, [s_st_ssd]
    call m_eprint
    mov rdi, [g_ws_stats + WsStats.ssd_reads]
    call m_eprint_u64
    lea rdi, [s_st_gib]
    call m_eprint
    mov rax, [g_ws_stats + WsStats.ssd_bytes]
    cvtsi2sd xmm0, rax
    divsd xmm0, [f64_gib]
    call m_eprint_f64_3
    lea rdi, [s_st_gib_u]
    call m_eprint
    mov rdi, [g_ws_stats + WsStats.uring_active]
    call m_eprint_u64
    lea rdi, [s_st_rp]
    call m_eprint

    ; Warm cache summary (if pre-warmed from expert_usage.json)
    mov eax, [g_ctx + Dsv41Ctx.weights + Dsv41Weights.warm_slots_loaded]
    test eax, eax
    jz .eng_st_chk
    lea rdi, [s_st_warm]
    call m_eprint
    mov edi, [g_ctx + Dsv41Ctx.weights + Dsv41Weights.warm_slots_loaded]
    call m_eprint_u64
    lea rdi, [s_st_warm_t]
    call m_eprint
    mov rax, [g_ctx + Dsv41Ctx.weights + Dsv41Weights.warm_time_ns]
    cvtsi2sd xmm0, rax
    divsd xmm0, [f64_1e9]
    call m_eprint_f64_2
    lea rdi, [s_st_warm_s]
    call m_eprint

    ; Engram stats
.eng_st_chk:
    mov eax, [g_ctx + Dsv41Ctx.engram_active_mask]
    test eax, eax
    jnz .eng_st
    lea rdi, [s_st_eng_off]
    call m_eprint
    jmp .exit_ok

.eng_st:
    test dword [g_ctx + Dsv41Ctx.engram_active_mask], 1
    jz .eng_st1
    lea rdi, [s_st_eng0]
    call m_eprint
    mov rdi, [g_ctx + Dsv41Ctx.weights + Dsv41Weights.engram_cache0 + EngramRowCache.hits]
    call m_eprint_u64
    lea rdi, [s_st_miss]
    call m_eprint
    mov rdi, [g_ctx + Dsv41Ctx.weights + Dsv41Weights.engram_cache0 + EngramRowCache.misses]
    call m_eprint_u64
    lea rdi, [s_st_ssd_r]
    call m_eprint
    mov rdi, [g_ctx + Dsv41Ctx.weights + Dsv41Weights.engram_tab0 + EngramTable.ssd_reads]
    call m_eprint_u64
    lea rdi, [s_nl]
    call m_eprint
.eng_st1:
    test dword [g_ctx + Dsv41Ctx.engram_active_mask], 2
    jz .exit_ok
    lea rdi, [s_st_eng1]
    call m_eprint
    mov rdi, [g_ctx + Dsv41Ctx.weights + Dsv41Weights.engram_cache1 + EngramRowCache.hits]
    call m_eprint_u64
    lea rdi, [s_st_miss]
    call m_eprint
    mov rdi, [g_ctx + Dsv41Ctx.weights + Dsv41Weights.engram_cache1 + EngramRowCache.misses]
    call m_eprint_u64
    lea rdi, [s_st_ssd_r]
    call m_eprint
    mov rdi, [g_ctx + Dsv41Ctx.weights + Dsv41Weights.engram_tab1 + EngramTable.ssd_reads]
    call m_eprint_u64
    lea rdi, [s_nl]
    call m_eprint

.exit_ok:
    cmp dword [g_dsv41_prof + Dsv41Prof.enabled], 0
    je .exit_ok_go
    call m_print_profile
.exit_ok_go:
    xor ebx, ebx
    jmp .cleanup

.fail_kfd:
    mov rbx, rax
    lea rdi, [s_err_kfd]
    call m_eprint
    mov rdi, rbx
    call m_eprint_i64
    lea rdi, [s_nl]
    call m_eprint
    mov ebx, 1
    jmp .cleanup

%ifndef GFX1151
.fail_pp2_gpus:
    mov rbx, rax
    lea rdi, [s_err_pp2_gpus]
    call m_eprint
    mov rdi, rbx
    call m_eprint_i64
    lea rdi, [s_nl]
    call m_eprint
    mov ebx, 1
    jmp .cleanup
%endif

.fail_tok:
    movsxd rbx, eax
    lea rdi, [s_err_tok]
    call m_eprint
    mov rdi, rbx
    call m_eprint_i64
    lea rdi, [s_nl]
    call m_eprint
    mov ebx, 2
    jmp .cleanup

.fail_ctx:
    movsxd rbx, eax
    lea rdi, [s_err_ctx]
    call m_eprint
    mov rdi, rbx
    call m_eprint_i64
    lea rdi, [s_nl]
    call m_eprint
    mov ebx, 3
    jmp .cleanup

.fail_enc:
    lea rdi, [s_err_enc]
    call m_eprint
    mov ebx, 4
    jmp .cleanup

.fail_pfile:
    lea rdi, [s_err_pfile]
    call m_eprint
    mov ebx, 6
    jmp .cleanup

.fail_step:
    movsxd rbx, eax
    lea rdi, [s_err_step]
    call m_eprint
    mov rdi, rbx
    call m_eprint_i64
    lea rdi, [s_nl]
    call m_eprint
    mov ebx, 5

.cleanup:
    cmp dword [rsp + 0x60], 0
    je .cl_tok
    lea rdi, [g_ctx]
    call dsv41_ctx_fini
.cl_tok:
    cmp dword [rsp + 0x5C], 0
    je .cl_kfd
    call dsv41_tok_fini
.cl_kfd:
    cmp dword [rsp + 0x58], 0
    je .cl_exit
    call kfd_fini
.cl_exit:
    mov edi, ebx
    mov eax, SYS_exit
    syscall

; ============================================================================
; Internal: m_print_pf_glob(rdi = label, rsi = ns, xmm0 = total_ms)
; ============================================================================
m_print_pf_glob:
    push rbx
    push r12
    sub rsp, 24
    mov rbx, rdi                    ; label
    mov r12, rsi                    ; ns
    movsd [rsp + 0], xmm0           ; total_ms

    lea rdi, [s_pr_pfx]
    call m_eprint
    mov rdi, rbx
    call m_eprint
    lea rdi, [s_pr_tot]
    call m_eprint
    cvtsi2sd xmm0, r12
    divsd xmm0, [f64_1e6]
    movsd [rsp + 8], xmm0           ; ms
    call m_eprint_f64_2
    lea rdi, [s_pr_ms_lp]
    call m_eprint
    movsd xmm0, [rsp + 8]
    mulsd xmm0, [f64_100]
    divsd xmm0, [rsp + 0]
    call m_eprint_f64_2
    lea rdi, [s_pr_pct_end]
    call m_eprint

    add rsp, 24
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_print_pf_row(rdi = label, rsi = lo_ns, rdx = hi_ns, xmm0 = total_ms)
; ============================================================================
m_print_pf_row:
    push rbx
    push r12
    push r13
    sub rsp, 32
    mov rbx, rdi                    ; label
    mov r12, rsi                    ; lo_ns
    mov r13, rdx                    ; hi_ns
    movsd [rsp + 0], xmm0           ; total_ms

    lea rdi, [s_pr_pfx]
    call m_eprint
    mov rdi, rbx
    call m_eprint
    lea rdi, [s_pr_tot]
    call m_eprint

    lea rax, [r12 + r13]
    cvtsi2sd xmm0, rax
    divsd xmm0, [f64_1e6]
    movsd [rsp + 8], xmm0           ; tot_ms
    call m_eprint_f64_2

    lea rdi, [s_pr_ms_lp]
    call m_eprint
    movsd xmm0, [rsp + 8]
    mulsd xmm0, [f64_100]
    divsd xmm0, [rsp + 0]
    call m_eprint_f64_2

    lea rdi, [s_pr_pct_sep1]
    call m_eprint
    cvtsi2sd xmm0, r12
    divsd xmm0, [f64_1e6]
    movsd [rsp + 16], xmm0          ; lo_ms
    call m_eprint_f64_2

    lea rdi, [s_pr_ms_lp]
    call m_eprint
    mov eax, [g_dsv41_prof + Dsv41Prof.pf_layers_lo]
    test eax, eax
    jz .lo_z
    movsd xmm0, [rsp + 16]
    cvtsi2sd xmm1, rax
    divsd xmm0, xmm1
    jmp .lo_pr
.lo_z:
    xorpd xmm0, xmm0
.lo_pr:
    call m_eprint_f64_2

    lea rdi, [s_pr_ms_per_l]
    call m_eprint
    cvtsi2sd xmm0, r13
    divsd xmm0, [f64_1e6]
    movsd [rsp + 24], xmm0          ; hi_ms
    call m_eprint_f64_2

    lea rdi, [s_pr_ms_lp]
    call m_eprint
    mov eax, [g_dsv41_prof + Dsv41Prof.pf_layers_hi]
    test eax, eax
    jz .hi_z
    movsd xmm0, [rsp + 24]
    cvtsi2sd xmm1, rax
    divsd xmm0, xmm1
    jmp .hi_pr
.hi_z:
    xorpd xmm0, xmm0
.hi_pr:
    call m_eprint_f64_2

    lea rdi, [s_pr_ms_per_l_end]
    call m_eprint

    add rsp, 32
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_print_dec_row(rdi = label, rsi = ns, xmm0 = total_ms, xmm1 = steps_f64)
; ============================================================================
m_print_dec_row:
    push rbx
    push r12
    sub rsp, 24
    mov rbx, rdi
    mov r12, rsi
    movsd [rsp + 0], xmm0           ; total_ms
    movsd [rsp + 8], xmm1           ; steps_f64

    lea rdi, [s_pr_pfx]
    call m_eprint
    mov rdi, rbx
    call m_eprint
    lea rdi, [s_pr_tot]
    call m_eprint
    cvtsi2sd xmm0, r12
    divsd xmm0, [f64_1e6]
    movsd [rsp + 16], xmm0          ; ms
    call m_eprint_f64_2

    lea rdi, [s_pr_dec_sep]
    call m_eprint
    movsd xmm0, [rsp + 16]
    divsd xmm0, [rsp + 8]
    call m_eprint_f64_3

    lea rdi, [s_pr_dec_mspt_lp]
    call m_eprint
    movsd xmm0, [rsp + 16]
    mulsd xmm0, [f64_100]
    divsd xmm0, [rsp + 0]
    call m_eprint_f64_2
    lea rdi, [s_pr_pct_end]
    call m_eprint

    add rsp, 24
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: m_print_profile() - prints [PROFILE] prefill & decode tables
; ============================================================================
m_print_profile:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32

    ; --- 1. Prefill Layer-Major Table ---
    mov rax, [g_dsv41_prof + Dsv41Prof.pf_total_ns]
    test rax, rax
    jz .chk_dec

    cvtsi2sd xmm0, rax
    divsd xmm0, [f64_1e6]
    movsd [rsp + 0], xmm0           ; pf_total_ms

    lea rdi, [s_pr_hdr_pf]
    call m_eprint
    mov edi, [g_dsv41_prof + Dsv41Prof.pf_n_tok]
    call m_eprint_u64
    lea rdi, [s_pr_l019]
    call m_eprint
    mov edi, [g_dsv41_prof + Dsv41Prof.pf_layers_lo]
    call m_eprint_u64
    lea rdi, [s_pr_l2039]
    call m_eprint
    mov edi, [g_dsv41_prof + Dsv41Prof.pf_layers_hi]
    call m_eprint_u64
    lea rdi, [s_pr_wall]
    call m_eprint
    movsd xmm0, [rsp + 0]
    call m_eprint_f64_2
    lea rdi, [s_pr_ms_end]
    call m_eprint

    ; Global prefill setup & embed
    xor r14d, r14d                  ; sum_ns
    mov rsi, [g_dsv41_prof + Dsv41Prof.pf_setup_ns]
    add r14, rsi
    lea rdi, [s_pl_pf_setup]
    movsd xmm0, [rsp + 0]
    call m_print_pf_glob

    mov rsi, [g_dsv41_prof + Dsv41Prof.pf_embed_ns]
    add r14, rsi
    lea rdi, [s_pl_pf_embed]
    movsd xmm0, [rsp + 0]
    call m_print_pf_glob

    ; Per-layer phases 0..PROF_PF_N_LAYER_PHASES-1 (insert pf_moe_gpu total before pf_moe_gu)
    xor r12d, r12d
.pf_row_lp:
    cmp r12d, PROF_PF_N_LAYER_PHASES
    jae .pf_rows_done

    cmp r12d, PROF_PF_MOE_GU
    jne .pf_do_row
    ; Print combined pf_moe_gpu (gu + dn + scatter)
    lea rbx, [g_dsv41_prof + Dsv41Prof.pf_ns]
    mov rsi, [rbx + (PROF_PF_MOE_GU*2 + 0)*8]
    add rsi, [rbx + (PROF_PF_MOE_DN*2 + 0)*8]
    add rsi, [rbx + (PROF_PF_MOE_SCAT*2 + 0)*8]
    mov rdx, [rbx + (PROF_PF_MOE_GU*2 + 1)*8]
    add rdx, [rbx + (PROF_PF_MOE_DN*2 + 1)*8]
    add rdx, [rbx + (PROF_PF_MOE_SCAT*2 + 1)*8]
    lea rdi, [s_pl_pf_moe_gpu]
    movsd xmm0, [rsp + 0]
    call m_print_pf_row

.pf_do_row:
    lea rbx, [g_dsv41_prof + Dsv41Prof.pf_ns]
    mov rax, r12
    shl rax, 1
    mov rsi, [rbx + rax*8]          ; lo_ns
    mov rdx, [rbx + rax*8 + 8]      ; hi_ns
    add r14, rsi
    add r14, rdx
    lea r13, [pf_phase_labels]
    mov rdi, [r13 + r12*8]
    movsd xmm0, [rsp + 0]
    call m_print_pf_row

    inc r12d
    jmp .pf_row_lp

.pf_rows_done:
    mov rsi, [g_dsv41_prof + Dsv41Prof.pf_final_head_ns]
    add r14, rsi
    lea rdi, [s_pl_pf_head]
    movsd xmm0, [rsp + 0]
    call m_print_pf_glob

    lea rdi, [s_pl_pf_sum]
    mov rsi, r14
    movsd xmm0, [rsp + 0]
    call m_print_pf_glob

    ; Print MoE wave/w_cnt/assign/hits/misses summary for L0..19 and L20..39
    xor r12d, r12d                  ; half = 0, 1
.moe_st_lp:
    cmp r12d, 2
    jae .chk_dec
    lea rdi, [s_pr_moe_st1]
    test r12d, r12d
    jz .ms_lbl
    lea rdi, [s_pr_moe_st2]
.ms_lbl:
    call m_eprint
    mov rdi, [g_dsv41_prof + Dsv41Prof.pf_moe_waves + r12*8]
    call m_eprint_u64
    lea rdi, [s_pr_wcnt]
    call m_eprint
    mov rdi, [g_dsv41_prof + Dsv41Prof.pf_moe_w_cnt + r12*8]
    call m_eprint_u64
    lea rdi, [s_pr_assign]
    call m_eprint
    mov rdi, [g_dsv41_prof + Dsv41Prof.pf_moe_assign + r12*8]
    call m_eprint_u64
    lea rdi, [s_pr_hits]
    call m_eprint
    mov rdi, [g_dsv41_prof + Dsv41Prof.pf_moe_hits + r12*8]
    call m_eprint_u64
    lea rdi, [s_pr_misses]
    call m_eprint
    mov rdi, [g_dsv41_prof + Dsv41Prof.pf_moe_misses + r12*8]
    call m_eprint_u64
    lea rdi, [s_nl]
    call m_eprint
    inc r12d
    jmp .moe_st_lp

    ; --- 2. Decode Table ---
.chk_dec:
    mov rax, [g_dsv41_prof + Dsv41Prof.dec_steps]
    test rax, rax
    jz .done
    mov rdx, [g_dsv41_prof + Dsv41Prof.dec_total_ns]
    test rdx, rdx
    jz .done

    cvtsi2sd xmm1, rax
    movsd [rsp + 8], xmm1           ; steps_f64
    cvtsi2sd xmm0, rdx
    divsd xmm0, [f64_1e6]
    movsd [rsp + 0], xmm0           ; dec_total_ms

    lea rdi, [s_pr_hdr_dec]
    call m_eprint
    mov rdi, [g_dsv41_prof + Dsv41Prof.dec_steps]
    call m_eprint_u64
    lea rdi, [s_pr_dec_tot]
    call m_eprint
    movsd xmm0, [rsp + 0]
    call m_eprint_f64_2
    lea rdi, [s_pr_dec_mspt]
    call m_eprint
    movsd xmm0, [rsp + 0]
    divsd xmm0, [rsp + 8]
    call m_eprint_f64_2
    lea rdi, [s_pr_dec_mspt_end]
    call m_eprint

    xor r12d, r12d
    xor r14d, r14d                  ; sum_ns
.dec_row_lp:
    cmp r12d, PROF_DEC_N_PHASES
    jae .dec_rows_done
    lea rbx, [g_dsv41_prof + Dsv41Prof.dec_ns]
    mov rsi, [rbx + r12*8]
    add r14, rsi
    lea r13, [dec_phase_labels]
    mov rdi, [r13 + r12*8]
    movsd xmm0, [rsp + 0]
    movsd xmm1, [rsp + 8]
    call m_print_dec_row
    inc r12d
    jmp .dec_row_lp

.dec_rows_done:
    lea rdi, [s_pl_dec_sum]
    mov rsi, r14
    movsd xmm0, [rsp + 0]
    movsd xmm1, [rsp + 8]
    call m_print_dec_row

.done:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
