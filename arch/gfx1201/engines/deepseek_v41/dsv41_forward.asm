; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/dsv41_forward.asm
; Zero-Libc DeepSeek-V4.1-Flash STQ Streaming Forward Engine (gfx1201+gfx1151)
;
; Exports (x86-64 System V ABI, zero libc):
;   dsv41_ctx_init(Dsv41Ctx *ctx, const Dsv41InitCfg *cfg) -> i32 (0 ok, <0 err)
;   dsv41_ctx_fini(Dsv41Ctx *ctx)
;   dsv41_step_token(Dsv41Ctx *ctx, u32 tok_id, u32 pos, u32 want_logits) -> i32
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "dsv41_engine.inc"
%include "stq_tables.inc"

%define ENG_SYS_write           1
%define ENG_SYS_clock_gettime   228
%define ENG_CLOCK_MONOTONIC     1
%define ENG_PROT_READ           1
%define ENG_PROT_WRITE          2
%define ENG_MAP_PRIVATE         2
%define ENG_MAP_ANONYMOUS       0x20

%define ENG_ALIGN_256           256
%define ENG_ALIGN_4K            4096

extern kfd_alloc
extern kfd_enqueue
extern kfd_kick
extern kfd_sync
%ifndef GFX1151
extern kfd_alloc_shared
extern kfd_set_device
extern kfd_hdp_flush
extern ws_kfd_copy_init
extern ws_kfd_copy_submit
extern ws_kfd_copy_done
extern ws_kfd_copy_flush
extern ws_kfd_copy_fini
%endif
extern dsv41_weights_load
extern dsv41_weights_unload
extern dsv41_weights_prefetch_batch
extern dsv41_weights_resolve_batch
extern dsv41_weights_unpin_batch
extern engram_unpack_token_map
extern engram_hash_init
extern engram_hash_rows
extern engram_table_submit_async
extern engram_table_reap_async
extern dsv41_dspark_commit_main

section .rodata

align 64
tbl_pair1_gpu:
    STQ_EMIT_PAIR1_GPU_TABLE

align 64
tbl_spec1_w15:
    STQ_EMIT_SPEC1_W15_TABLE

; Exact IEEE-754 F32 RoPE inverse frequencies (verified against Sushi invFreqs)
align 64
tbl_freqs_plain:
    dd 0x3F800000, 0x3F3FF911, 0x3F0FF59A, 0x3ED7E89B
    dd 0x3EA1E89B, 0x3E72D424, 0x3E361887, 0x3E088D77
    dd 0x3DCCCCCD, 0x3D99940E, 0x3D6655C3, 0x3D2CBA15
    dd 0x3D0186E2, 0x3CC24350, 0x3C91AD39, 0x3C5A7BF1
    dd 0x3C23D70A, 0x3BF5B9B0, 0x3BB8449C, 0x3B8A2E77
    dd 0x3B4F3E37, 0x3B1B690D, 0x3AE91528, 0x3AAEC98E
    dd 0x3A83126F, 0x3A44948C, 0x3A136A16, 0x39DD1726
    dd 0x39A5CB5F, 0x3978A814, 0x393A7753, 0x390BD472

align 64
tbl_freqs_yarn:
    dd 0x3F800000, 0x3F300A3A, 0x3EF21C1F, 0x3EA67D01
    dd 0x3E64F92E, 0x3E1D7475, 0x3DD88CB5, 0x3D94E963
    dd 0x3D4CCCCD, 0x3D0CD4FB, 0x3CC1B019, 0x3C8530CE
    dd 0x3C372DBF, 0x3BFBED88, 0x3BAD3D5D, 0x3B6E4237
    dd 0x3B147AE1, 0x3AB714E0, 0x3A5EBDB6, 0x3A0530CE
    dd 0x399BB3AF, 0x39305979, 0x38BE904D, 0x383E9B5F
    dd 0x37A3D70A, 0x36B443D1, 0x3677EBA5, 0x362A7BE9
    dd 0x35EA77FE, 0x35A13BDC, 0x355DBF30, 0x35187C4C

; Embedded DeepSeek-V4.1 compressed-vocab Engram token map (136,912 B)
align 16
emb_engram_tokmap:
    incbin "dsv41_engram_token_map.bin"
emb_engram_tokmap_end:
%define EMB_ENGRAM_TOKMAP_LEN   (emb_engram_tokmap_end - emb_engram_tokmap)

; Embedded GPU kernel blobs (AMDHSA 256B descriptor + ISA)
align 256
kb_embed:
    incbin "build/k_dsv41_embed_q4g64.bin"
kb_embed_end:
align 256
kb_hc_pre:
    incbin "build/k_dsv41_hc_pre.bin"
kb_hc_pre_end:
align 256
kb_hc_pre_matvec:
    incbin "build/k_dsv41_hc_pre_matvec.bin"
kb_hc_pre_matvec_end:
align 256
kb_hc_pre_finalize:
    incbin "build/k_dsv41_hc_pre_finalize.bin"
kb_hc_pre_finalize_end:
align 256
kb_hc_post:
    incbin "build/k_dsv41_hc_post.bin"
kb_hc_post_end:
align 256
kb_gate_logits:
    incbin "build/k_dsv41_gate_logits.bin"
kb_gate_logits_end:
align 256
kb_router_top6:
    incbin "build/k_dsv41_router_top6.bin"
kb_router_top6_end:
align 256
kb_engram_deq:
    incbin "build/k_dsv41_engram_dequant_mxfp8.bin"
kb_engram_deq_end:
align 256
kb_engram_apply:
    incbin "build/k_dsv41_engram_apply.bin"
kb_engram_apply_end:
align 256
kb_swiglu_add:
    incbin "build/k_dsv41_swiglu_clamp_add.bin"
kb_swiglu_add_end:
align 256
kb_rms_argmax:
    incbin "build/k_dsv41_rmsnorm_argmax.bin"
kb_rms_argmax_end:
align 256
kb_qk_rope:
    incbin "build/k_dsv41_qk_rope_kv_store.bin"
kb_qk_rope_end:
align 256
kb_idx_score:
    incbin "build/k_dsv41_index_score_topk.bin"
kb_idx_score_end:
align 256
kb_csa_attn:
    incbin "build/k_dsv41_csa_attn.bin"
kb_csa_attn_end:
align 256
kb_spec1:
    incbin "build/k_stq_spec1_gemv.bin"
kb_spec1_end:
align 256
kb_spec1_n64_fast:
    incbin "build/k_stq_spec1_n64_fast.bin"
kb_spec1_n64_fast_end:
align 256
kb_spec1_fast:
    incbin "build/k_stq_spec1_n96_fast.bin"
kb_spec1_fast_end:
align 256
kb_split_reduce:
    incbin "build/k_stq_split_reduce.bin"
kb_split_reduce_end:
align 256
kb_moe_gu:
    incbin "build/k_stq_pair1_moe_gu.bin"
kb_moe_gu_end:
align 256
kb_moe_dn:
    incbin "build/k_stq_pair1_moe_dn.bin"
kb_moe_dn_end:
align 256
kb_stream_copy:
    incbin "build/k_stream_copy.bin"
kb_stream_copy_end:
align 256
kb_build_head_2bit:
    incbin "build/k_stq_build_head_2bit.bin"
kb_build_head_2bit_end:
align 256
kb_head_screen_2bit:
    incbin "build/k_stq_head_screen_2bit.bin"
kb_head_screen_2bit_end:
align 256
kb_head_pick_toph:
    incbin "build/k_stq_head_pick_toph.bin"
kb_head_pick_toph_end:
align 256
kb_head_verify_n96:
    incbin "build/k_stq_head_verify_n96.bin"
kb_head_verify_n96_end:
align 256
kb_pf_had128:
    incbin "build/k_dsv41_had128_suh_batch.bin"
kb_pf_had128_end:
align 256
kb_pf_spec1_n64_wmma:
    incbin "build/k_stq_spec1_n64_wmma_pf.bin"
kb_pf_spec1_n64_wmma_end:
align 256
kb_pf_spec1_wmma:
    incbin "build/k_stq_spec1_n96_wmma_pf.bin"
kb_pf_spec1_wmma_end:
align 256
kb_pf_moe_gu:
    incbin "build/k_stq_pair1_wmma_moe_gu.bin"
kb_pf_moe_gu_end:
align 256
kb_pf_moe_dn:
    incbin "build/k_stq_pair1_wmma_moe_dn.bin"
kb_pf_moe_dn_end:
align 256
kb_pf_glue:
    incbin "build/k_dsv41_pf_glue.bin"
kb_pf_glue_end:
align 256
kb_dspark_attn:
    incbin "build/k_dsv41_dspark_attn.bin"
kb_dspark_attn_end:
align 256
kb_dspark_markov:
    incbin "build/k_dsv41_dspark_markov.bin"
kb_dspark_markov_end:
align 256
kb_dspark_glue:
    incbin "build/k_dsv41_dspark_glue.bin"
kb_dspark_glue_end:
align 256
kb_csa_attn_wmma:
    incbin "build/k_dsv41_csa_attn_wmma.bin"
kb_csa_attn_wmma_end:
align 256
kb_csa_split_merge:
    incbin "build/k_dsv41_csa_split_merge.bin"
kb_csa_split_merge_end:
align 256
kb_pf_had128_q8:
    incbin "build/k_dsv41_had128_q8_batch.bin"
kb_pf_had128_q8_end:
align 256
kb_stq_dequant_i8:
    incbin "build/k_stq_dequant_i8.bin"
kb_stq_dequant_i8_end:
align 256
kb_pf_wmma_i8:
    incbin "build/k_dsv41_wmma_i8_gemm.bin"
kb_pf_wmma_i8_end:

; Kernel table: { src_ptr, byte_len, Dsv41Ctx_va_offset } (24 B per entry, 38 entries)
align 8
kblob_table:
    dq kb_embed,            kb_embed_end            - kb_embed,            Dsv41Ctx.k_embed
    dq kb_hc_pre,           kb_hc_pre_end           - kb_hc_pre,           Dsv41Ctx.k_hc_pre
    dq kb_hc_pre_matvec,    kb_hc_pre_matvec_end    - kb_hc_pre_matvec,    Dsv41Ctx.k_hc_pre_matvec
    dq kb_hc_pre_finalize,  kb_hc_pre_finalize_end  - kb_hc_pre_finalize,  Dsv41Ctx.k_hc_pre_finalize
    dq kb_hc_post,          kb_hc_post_end          - kb_hc_post,          Dsv41Ctx.k_hc_post
    dq kb_gate_logits,      kb_gate_logits_end      - kb_gate_logits,      Dsv41Ctx.k_gate_logits
    dq kb_router_top6,      kb_router_top6_end      - kb_router_top6,      Dsv41Ctx.k_router_top6
    dq kb_engram_deq,       kb_engram_deq_end       - kb_engram_deq,       Dsv41Ctx.k_engram_deq
    dq kb_engram_apply,     kb_engram_apply_end     - kb_engram_apply,     Dsv41Ctx.k_engram_apply
    dq kb_swiglu_add,       kb_swiglu_add_end       - kb_swiglu_add,       Dsv41Ctx.k_swiglu_add
    dq kb_rms_argmax,       kb_rms_argmax_end       - kb_rms_argmax,       Dsv41Ctx.k_rms_argmax
    dq kb_qk_rope,          kb_qk_rope_end          - kb_qk_rope,          Dsv41Ctx.k_qk_rope
    dq kb_idx_score,        kb_idx_score_end        - kb_idx_score,        Dsv41Ctx.k_idx_score
    dq kb_csa_attn,         kb_csa_attn_end         - kb_csa_attn,         Dsv41Ctx.k_csa_attn
    dq kb_spec1,            kb_spec1_end            - kb_spec1,            Dsv41Ctx.k_spec1
    dq kb_spec1_n64_fast,   kb_spec1_n64_fast_end   - kb_spec1_n64_fast,   Dsv41Ctx.k_spec1_n64_fast
    dq kb_spec1_fast,       kb_spec1_fast_end       - kb_spec1_fast,       Dsv41Ctx.k_spec1_fast
    dq kb_split_reduce,     kb_split_reduce_end     - kb_split_reduce,     Dsv41Ctx.k_split_reduce
    dq kb_moe_gu,           kb_moe_gu_end           - kb_moe_gu,           Dsv41Ctx.k_moe_gu
    dq kb_moe_dn,           kb_moe_dn_end           - kb_moe_dn,           Dsv41Ctx.k_moe_dn
    dq kb_stream_copy,      kb_stream_copy_end      - kb_stream_copy,      Dsv41Ctx.k_stream_copy
    dq kb_build_head_2bit,  kb_build_head_2bit_end  - kb_build_head_2bit,  Dsv41Ctx.k_build_head_2bit
    dq kb_head_screen_2bit, kb_head_screen_2bit_end - kb_head_screen_2bit, Dsv41Ctx.k_head_screen_2bit
    dq kb_head_pick_toph,   kb_head_pick_toph_end   - kb_head_pick_toph,   Dsv41Ctx.k_head_pick_toph
    dq kb_head_verify_n96,  kb_head_verify_n96_end  - kb_head_verify_n96,  Dsv41Ctx.k_head_verify_n96
    dq kb_pf_had128,        kb_pf_had128_end        - kb_pf_had128,        Dsv41Ctx.k_pf_had128
    dq kb_pf_spec1_n64_wmma,kb_pf_spec1_n64_wmma_end- kb_pf_spec1_n64_wmma,Dsv41Ctx.k_pf_spec1_n64_wmma
    dq kb_pf_spec1_wmma,    kb_pf_spec1_wmma_end    - kb_pf_spec1_wmma,    Dsv41Ctx.k_pf_spec1_wmma
    dq kb_pf_moe_gu,        kb_pf_moe_gu_end        - kb_pf_moe_gu,        Dsv41Ctx.k_pf_moe_gu
    dq kb_pf_moe_dn,        kb_pf_moe_dn_end        - kb_pf_moe_dn,        Dsv41Ctx.k_pf_moe_dn
    dq kb_pf_glue,          kb_pf_glue_end          - kb_pf_glue,          Dsv41Ctx.k_pf_glue
    dq kb_dspark_attn,      kb_dspark_attn_end      - kb_dspark_attn,      Dsv41Ctx.k_dspark_attn
    dq kb_dspark_markov,    kb_dspark_markov_end    - kb_dspark_markov,    Dsv41Ctx.k_dspark_markov
    dq kb_dspark_glue,      kb_dspark_glue_end      - kb_dspark_glue,      Dsv41Ctx.k_dspark_glue
    dq kb_csa_attn_wmma,    kb_csa_attn_wmma_end    - kb_csa_attn_wmma,    Dsv41Ctx.k_csa_attn_wmma
    dq kb_csa_split_merge,  kb_csa_split_merge_end  - kb_csa_split_merge,  Dsv41Ctx.k_csa_split_merge
    dq kb_pf_had128_q8,     kb_pf_had128_q8_end     - kb_pf_had128_q8,     Dsv41Ctx.k_pf_had128_q8
    dq kb_stq_dequant_i8,   kb_stq_dequant_i8_end   - kb_stq_dequant_i8,   Dsv41Ctx.k_stq_dequant_i8
    dq kb_pf_wmma_i8,       kb_pf_wmma_i8_end       - kb_pf_wmma_i8,       Dsv41Ctx.k_pf_wmma_i8
%define KBLOB_COUNT 39

kv_src_layers:
    dd 2, 8, 14, 20

s_dbg_ly:       db '[DBG] pos=',0
s_dbg_l:        db ' L=',0
s_dbg_rms:      db ' x_hc_rms=',0
s_dbg_max:      db ' max_abs=',0
s_dbg_nan:      db ' nan_inf=',0
s_dbg_top:      db '[DBG] pos=',0
s_dbg_logits:   db ' logits nan_inf=',0
s_dbg_top5:     db ' top5:',0
s_dbg_sp:       db ' ',0
s_dbg_col:      db ':',0
s_dbg_nl:       db 10,0
s_dbg_dot:      db '.',0
s_dbg_neg:      db '-',0
s_head_built:   db '[DSV41-HEAD] 2-bit shadow built: 167.7 MiB in ',0
s_head_ms_end:  db ' ms (H=64, 1010 chunks)',10,0

align 4
f32_abs_mask:   dd 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
f32_thousand:   dd 1000.0
f32_one:        dd 1.0

section .bss

alignb 64
global g_dsv41_prof
g_dsv41_prof:   resb Dsv41Prof_size

section .text

global dsv41_ctx_init
global dsv41_ctx_fini
global dsv41_step_token
global eng_alloc_karg
global eng_alloc_shared
global eng_pp2_set_dev
global eng_pp2_copy
global eng_run_final_head
global eng_debug_dump_logits
global dsv41_prof_t0
global dsv41_prof_begin_fn
global dsv41_prof_end_pf
global dsv41_prof_end_dec
global dsv41_prof_acc_pf_sync
global dsv41_prof_acc_pf_nosync
global dsv41_prof_acc_dec_sync
global dsv41_prof_acc_dec_nosync
global dsv41_prof_acc_abs_sync
global dsv41_prof_acc_abs_nosync

%macro DEC_PROF_ACC_SYNC 1
    cmp dword [g_dsv41_prof + Dsv41Prof.enabled], 0
    je %%skip
    push rdi
    mov edi, (%1)
    call dsv41_prof_acc_dec_sync
    pop rdi
%%skip:
%endmacro

%macro DEC_PROF_ACC_NOSYNC 1
    cmp dword [g_dsv41_prof + Dsv41Prof.enabled], 0
    je %%skip
    push rdi
    mov edi, (%1)
    call dsv41_prof_acc_dec_nosync
    pop rdi
%%skip:
%endmacro

; ============================================================================
; Internal: eng_now_ns() -> rax (CLOCK_MONOTONIC ns)
; ============================================================================
eng_now_ns:
    sub rsp, 24
    mov edi, ENG_CLOCK_MONOTONIC
    lea rsi, [rsp]
    mov eax, ENG_SYS_clock_gettime
    syscall
    mov rax, [rsp]
    imul rax, rax, 1000000000
    add rax, [rsp + 8]
    add rsp, 24
    ret

; ============================================================================
; Zero-clobber profiler helpers (only called when g_dsv41_prof.enabled != 0)
; Preserve ALL GPRs and align stack to 16 bytes.
; ============================================================================
dsv41_prof_t0:
    push rbp
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov rbp, rsp
    and rsp, -16
    call eng_now_ns
    mov [g_dsv41_prof + Dsv41Prof.cur_t0], rax
    mov rsp, rbp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    pop rbp
    ret

dsv41_prof_begin_fn:
    push rbp
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov rbp, rsp
    and rsp, -16
    call eng_now_ns
    mov [g_dsv41_prof + Dsv41Prof.fn_t0], rax
    mov [g_dsv41_prof + Dsv41Prof.cur_t0], rax
    mov rsp, rbp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    pop rbp
    ret

dsv41_prof_end_pf:
    push rbp
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov rbp, rsp
    and rsp, -16
    call eng_now_ns
    sub rax, [g_dsv41_prof + Dsv41Prof.fn_t0]
    add [g_dsv41_prof + Dsv41Prof.pf_total_ns], rax
    mov rsp, rbp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    pop rbp
    ret

dsv41_prof_end_dec:
    push rbp
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov rbp, rsp
    and rsp, -16
    call eng_now_ns
    sub rax, [g_dsv41_prof + Dsv41Prof.fn_t0]
    add [g_dsv41_prof + Dsv41Prof.dec_total_ns], rax
    mov rsp, rbp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    pop rbp
    ret

dsv41_prof_acc_ptr:
    push rbp
    push rbx
    push r12
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov rbp, rsp
    and rsp, -16
    mov rbx, rdi
    mov r12d, esi
    test r12d, r12d
    jz .no_sync
    call kfd_kick
    call kfd_sync
.no_sync:
    call eng_now_ns
    mov rdx, rax
    sub rdx, [g_dsv41_prof + Dsv41Prof.cur_t0]
    add [rbx], rdx
    mov [g_dsv41_prof + Dsv41Prof.cur_t0], rax
    mov rsp, rbp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    pop r12
    pop rbx
    pop rbp
    ret

dsv41_prof_acc_pf_sync:
    push rdi
    push rsi
    mov edi, edi
    shl rdi, 1
    mov esi, [g_dsv41_prof + Dsv41Prof.cur_half]
    add rdi, rsi
    lea rsi, [g_dsv41_prof + Dsv41Prof.pf_ns]
    lea rdi, [rsi + rdi*8]
    mov esi, 1
    call dsv41_prof_acc_ptr
    pop rsi
    pop rdi
    ret

dsv41_prof_acc_pf_nosync:
    push rdi
    push rsi
    mov edi, edi
    shl rdi, 1
    mov esi, [g_dsv41_prof + Dsv41Prof.cur_half]
    add rdi, rsi
    lea rsi, [g_dsv41_prof + Dsv41Prof.pf_ns]
    lea rdi, [rsi + rdi*8]
    xor esi, esi
    call dsv41_prof_acc_ptr
    pop rsi
    pop rdi
    ret

dsv41_prof_acc_dec_sync:
    push rdi
    push rsi
    mov edi, edi
    lea rsi, [g_dsv41_prof + Dsv41Prof.dec_ns]
    lea rdi, [rsi + rdi*8]
    mov esi, 1
    call dsv41_prof_acc_ptr
    pop rsi
    pop rdi
    ret

dsv41_prof_acc_dec_nosync:
    push rdi
    push rsi
    mov edi, edi
    lea rsi, [g_dsv41_prof + Dsv41Prof.dec_ns]
    lea rdi, [rsi + rdi*8]
    xor esi, esi
    call dsv41_prof_acc_ptr
    pop rsi
    pop rdi
    ret

dsv41_prof_acc_abs_sync:
    push rsi
    mov esi, 1
    call dsv41_prof_acc_ptr
    pop rsi
    ret

dsv41_prof_acc_abs_nosync:
    push rsi
    xor esi, esi
    call dsv41_prof_acc_ptr
    pop rsi
    ret

; ============================================================================
; Internal: eng_write_str(rdi = zstr)
; ============================================================================
eng_write_str:
    push rbx
    mov rbx, rdi
    xor edx, edx
.len_lp:
    cmp byte [rbx + rdx], 0
    je .do_wr
    inc rdx
    jmp .len_lp
.do_wr:
    test rdx, rdx
    jz .done
    mov eax, ENG_SYS_write
    mov edi, 2                      ; stderr
    mov rsi, rbx
    syscall
.done:
    pop rbx
    ret

; ============================================================================
; Internal: eng_write_u64(rdi = val)
; ============================================================================
eng_write_u64:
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
    mov eax, ENG_SYS_write
    mov edi, 2
    syscall
    add rsp, 40
    ret

; ============================================================================
; Internal: eng_write_f32_3(xmm0 = val) - prints signed float with 3 decimals
; ============================================================================
eng_write_f32_3:
    sub rsp, 24
    movd eax, xmm0
    test eax, eax
    jns .pos
    and eax, 0x7FFFFFFF
    movd xmm0, eax
    movss [rsp], xmm0
    lea rdi, [s_dbg_neg]
    call eng_write_str
    movss xmm0, [rsp]
.pos:
    mulss xmm0, [f32_thousand]
    cvtss2si rax, xmm0              ; scaled milli-units
    test rax, rax
    jns .ok_s
    xor eax, eax
.ok_s:
    mov [rsp + 8], rax
    xor edx, edx
    mov rcx, 1000
    div rcx
    mov [rsp + 16], rdx             ; frac 0..999
    mov rdi, rax
    call eng_write_u64
    lea rdi, [s_dbg_dot]
    call eng_write_str
    mov rax, [rsp + 16]
    ; Write 3 zero-padded digits
    mov ecx, 100
    xor edx, edx
    div ecx
    add al, '0'
    mov [rsp], al
    mov eax, edx
    mov ecx, 10
    xor edx, edx
    div ecx
    add al, '0'
    mov [rsp + 1], al
    add dl, '0'
    mov [rsp + 2], dl
    mov eax, ENG_SYS_write
    mov edi, 2
    lea rsi, [rsp]
    mov edx, 3
    syscall
    add rsp, 24
    ret

; ============================================================================
; Internal: eng_debug_dump_xhc(ctx [rdi], pos [esi], layer [edx])
; Syncs GPU and prints RMS, max_abs, and nan/inf count of x_hc[4, 5120].
; ============================================================================
eng_debug_dump_xhc:
    push rbx
    push r12
    push r13
    push r14
    sub rsp, 24
    mov rbx, rdi
    mov r12d, esi
    mov r13d, edx

    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    mov rsi, [rbx + Dsv41Ctx.x_hc_va]
    mov ecx, DSV41_HC_DIM
    xorps xmm0, xmm0                ; sum_sq (f64)
    xorps xmm1, xmm1                ; max_abs (f32)
    xor r14d, r14d                  ; nan/inf count
    movd xmm3, [f32_abs_mask]
.lp:
    mov eax, [rsi]
    mov edx, eax
    and edx, 0x7F800000
    cmp edx, 0x7F800000
    jne .finite
    inc r14d
    jmp .nx
.finite:
    movd xmm2, eax
    andps xmm2, xmm3
    maxss xmm1, xmm2
    cvtss2sd xmm4, xmm2
    mulsd xmm4, xmm4
    addsd xmm0, xmm4
.nx:
    add rsi, 4
    dec ecx
    jnz .lp

    mov eax, DSV41_HC_DIM
    cvtsi2sd xmm4, eax
    divsd xmm0, xmm4
    sqrtsd xmm0, xmm0
    cvtsd2ss xmm0, xmm0
    movss [rsp], xmm0               ; rms
    movss [rsp + 4], xmm1           ; max_abs

    lea rdi, [s_dbg_ly]
    call eng_write_str
    mov edi, r12d
    call eng_write_u64
    lea rdi, [s_dbg_l]
    call eng_write_str
    mov edi, r13d
    call eng_write_u64
    lea rdi, [s_dbg_rms]
    call eng_write_str
    movss xmm0, [rsp]
    call eng_write_f32_3
    lea rdi, [s_dbg_max]
    call eng_write_str
    movss xmm0, [rsp + 4]
    call eng_write_f32_3
    lea rdi, [s_dbg_nan]
    call eng_write_str
    mov edi, r14d
    call eng_write_u64
    lea rdi, [s_dbg_nl]
    call eng_write_str

    add rsp, 24
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: eng_debug_dump_logits(ctx [rdi], pos [esi])
; Assumes GPU already synced. Scans logits_buf[129280] for NaN/Inf and top-5.
; ============================================================================
eng_debug_dump_logits:
    push rbx
    push r12
    push r13
    push r14
    sub rsp, 72                     ; top5 vals [0..19], top5 ids [20..39]
    mov rbx, rdi
    mov r12d, esi

    ; Init top-5 with -1e30 and id 0
    mov ecx, 0
.init_lp:
    cmp ecx, 5
    jae .scan_go
    mov dword [rsp + rcx*4], 0xF1000000 ; large negative f32
    mov dword [rsp + 20 + rcx*4], 0
    inc ecx
    jmp .init_lp

.scan_go:
    mov rsi, [rbx + Dsv41Ctx.logits_buf_va]
    xor ecx, ecx
    xor r14d, r14d                  ; nan/inf count
.scan_lp:
    cmp ecx, DSV41_VOCAB
    jae .print_go
    mov eax, [rsi + rcx*4]
    mov edx, eax
    and edx, 0x7F800000
    cmp edx, 0x7F800000
    jne .s_fin
    inc r14d
    jmp .s_nx
.s_fin:
    movd xmm0, eax
    ucomiss xmm0, [rsp + 16]        ; compare against 5th best
    jbe .s_nx
    ; Insert into sorted top-5 (descending)
    mov r8d, 4
.ins_lp:
    test r8d, r8d
    jz .ins_put
    movss xmm1, [rsp + r8*4 - 4]
    ucomiss xmm0, xmm1
    jbe .ins_put
    movss [rsp + r8*4], xmm1
    mov r9d, [rsp + 20 + r8*4 - 4]
    mov [rsp + 20 + r8*4], r9d
    dec r8d
    jmp .ins_lp
.ins_put:
    movss [rsp + r8*4], xmm0
    mov [rsp + 20 + r8*4], ecx
.s_nx:
    inc ecx
    jmp .scan_lp

.print_go:
    lea rdi, [s_dbg_top]
    call eng_write_str
    mov edi, r12d
    call eng_write_u64
    lea rdi, [s_dbg_logits]
    call eng_write_str
    mov edi, r14d
    call eng_write_u64
    lea rdi, [s_dbg_top5]
    call eng_write_str
    xor r13d, r13d
.pr_lp:
    cmp r13d, 5
    jae .pr_done
    lea rdi, [s_dbg_sp]
    call eng_write_str
    mov edi, [rsp + 20 + r13*4]
    call eng_write_u64
    lea rdi, [s_dbg_col]
    call eng_write_str
    movss xmm0, [rsp + r13*4]
    call eng_write_f32_3
    inc r13d
    jmp .pr_lp
.pr_done:
    lea rdi, [s_dbg_nl]
    call eng_write_str

    add rsp, 72
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Export: eng_alloc_karg(ctx [rdi]) -> rax (256B zeroed slot in gtt_hs)
; ============================================================================
eng_alloc_karg:
    mov eax, [rdi + Dsv41Ctx.karg_cursor]
    cmp eax, DSV41_KARG_SLOTS
    jb .ok
    xor eax, eax
.ok:
    lea ecx, [eax + 1]
    mov [rdi + Dsv41Ctx.karg_cursor], ecx
    shl rax, 8                      ; * 256 (DSV41_KARG_STRIDE)
    add rax, [rdi + Dsv41Ctx.karg_ring_va]
    ; Zero 256 B (32 qwords)
    mov rdx, rax
    push rdi
    mov rdi, rax
    xor eax, eax
    mov ecx, 32
    rep stosq
    pop rdi
    mov rax, rdx
    ret

; ============================================================================
; Export: eng_alloc_shared(ctx [rdi], size [rsi], flags [edx]) -> rax
; Calls kfd_alloc_shared when --pp2 is active (gfx1201), else kfd_alloc.
; ============================================================================
eng_alloc_shared:
%ifndef GFX1151
    cmp dword [rdi + Dsv41Ctx.pp2], 0
    je .priv
    mov rdi, rsi
    mov esi, edx
    jmp kfd_alloc_shared
.priv:
%endif
    mov rdi, rsi
    mov esi, edx
    jmp kfd_alloc

; ============================================================================
; Export: eng_pp2_copy(ctx [rdi], src_va [rsi], dst_va [rdx],
;                      bytes [rcx], barrier [r8d])
; Enqueues a single-job k_stream_copy on the active GPU using a 16-slot
; WsCopyJob ring inside shared coherent gtt_hs_va.
; ============================================================================
eng_pp2_copy:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi
    mov r12, rsi                    ; src_va
    mov r13, rdx                    ; dst_va
    mov r14, rcx                    ; bytes
    mov r15d, r8d                   ; barrier

    test r14, r14
    jz .done

    ; Grab next WsCopyJob slot in shared coherent GTT
    mov eax, [rbx + Dsv41Ctx.pp2_job_cursor]
    mov ecx, eax
    inc ecx
    and ecx, 15
    mov [rbx + Dsv41Ctx.pp2_job_cursor], ecx
    shl rax, 5                      ; * 32 B
    add rax, [rbx + Dsv41Ctx.pp2_copy_jobs_va]
    mov [rax + 0x00], r12           ; src_va
    mov [rax + 0x08], r13           ; dst_va
    lea rdx, [r14 + 15]
    shr rdx, 4                      ; n_vec4
    mov [rax + 0x10], edx
    mov dword [rax + 0x14], 0
    mov qword [rax + 0x18], 0
    sfence
    mov r12, rax                    ; jobs_ptr

    ; Pick wgs_shift based on transfer size (0 -> 1 WG, 3 -> 8 WGs, 5 -> 32 WGs)
    xor r13d, r13d                  ; wgs_shift = 0
    cmp r14, 4096
    jbe .wgs_ok
    mov r13d, 3
    cmp r14, 524288
    jbe .wgs_ok
    mov r13d, 5
.wgs_ok:
    mov rdi, rbx
    call eng_alloc_karg
    mov [rax + 0x00], r12           ; jobs_ptr
    mov dword [rax + 0x08], 1       ; n_jobs = 1
    mov [rax + 0x0C], r13d          ; wgs_shift

    mov edx, 256
    mov ecx, r13d
    shl edx, cl                     ; grid_x = (1 << wgs_shift) * 256
    mov rdi, [rbx + Dsv41Ctx.k_stream_copy]
    mov rsi, rax
    mov ecx, 256
    xor r8d, r8d
    mov r9d, r15d                   ; barrier
    call kfd_enqueue

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Export: eng_pp2_set_dev(ctx [rdi], dev [esi])
; Idempotently switches active KFD device (0 or 1) and swaps ctx's per-card
; KV, decode activation, and DSpark verify pointer sets.
; ============================================================================
eng_pp2_set_dev:
%ifdef GFX1151
    ret
%else
    cmp dword [rdi + Dsv41Ctx.pp2], 0
    je .noop
    cmp esi, [rdi + Dsv41Ctx.pp2_cur_dev]
    je .noop
    push rbx
    push r12
    sub rsp, 8
    mov rbx, rdi
    mov r12d, esi

    mov edi, r12d
    call kfd_set_device
    mov [rbx + Dsv41Ctx.pp2_cur_dev], r12d

    ; Shift all decode activation pointers by +/- (act_arena_c1_va - act_arena_va)
    mov rdx, [rbx + Dsv41Ctx.act_arena_c1_va]
    sub rdx, [rbx + Dsv41Ctx.act_arena_va]
    test r12d, r12d
    jnz .act_delta_ok
    neg rdx
.act_delta_ok:
    lea rax, [rbx + Dsv41Ctx.x_hc_va]
    mov ecx, ((Dsv41Ctx.head_vfy_idx_va - Dsv41Ctx.x_hc_va) / 8) + 1
.act_lp:
    add [rax], rdx
    add rax, 8
    dec ecx
    jnz .act_lp
    add [rbx + Dsv41Ctx.hc_partials_va], rdx
    add [rbx + Dsv41Ctx.csa_split_o_va], rdx
    add [rbx + Dsv41Ctx.csa_split_md_va], rdx

    ; Shift DSpark target & verify activation pointers when DSpark is active
    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .swap_kv
    mov rdx, [rbx + Dsv41Ctx.ds_arena_c1_va]
    test rdx, rdx
    jz .swap_kv
    sub rdx, [rbx + Dsv41Ctx.ds_arena_va]
    test r12d, r12d
    jnz .ds_delta_ok
    neg rdx
.ds_delta_ok:
    add [rbx + Dsv41Ctx.ds_targets_va], rdx
    lea rax, [rbx + Dsv41Ctx.ds_vfy_x_hc_va]
    mov ecx, ((Dsv41Ctx.ds_vfy_head_vidx_va - Dsv41Ctx.ds_vfy_x_hc_va) / 8) + 1
.ds_lp:
    add [rax], rdx
    add rax, 8
    dec ecx
    jnz .ds_lp

.swap_kv:
    test r12d, r12d
    jnz .kv_c1
    mov rax, [rbx + Dsv41Ctx.c0_win_ring_va]
    mov [rbx + Dsv41Ctx.win_ring_va], rax
    mov rax, [rbx + Dsv41Ctx.c0_comp_kv3_va]
    mov [rbx + Dsv41Ctx.comp_kv_va + 24], rax
    mov rax, [rbx + Dsv41Ctx.c0_idx_k3_va]
    mov [rbx + Dsv41Ctx.idx_k_va + 24], rax
    mov rax, [rbx + Dsv41Ctx.c0_scores_va]
    mov [rbx + Dsv41Ctx.scores_va], rax
    mov rax, [rbx + Dsv41Ctx.c0_bmax_va]
    mov [rbx + Dsv41Ctx.bmax_va], rax
    mov rax, [rbx + Dsv41Ctx.c0_cand_blocks_va]
    mov [rbx + Dsv41Ctx.cand_blocks_va], rax
    mov rax, [rbx + Dsv41Ctx.c0_topk_idx_va]
    mov [rbx + Dsv41Ctx.topk_idx_va], rax
    jmp .sd_done

.kv_c1:
    mov rax, [rbx + Dsv41Ctx.c1_win_ring_va]
    mov [rbx + Dsv41Ctx.win_ring_va], rax
    mov rax, [rbx + Dsv41Ctx.c1_comp_kv3_va]
    mov [rbx + Dsv41Ctx.comp_kv_va + 24], rax
    mov rax, [rbx + Dsv41Ctx.c1_idx_k3_va]
    mov [rbx + Dsv41Ctx.idx_k_va + 24], rax
    mov rax, [rbx + Dsv41Ctx.c1_scores_va]
    mov [rbx + Dsv41Ctx.scores_va], rax
    mov rax, [rbx + Dsv41Ctx.c1_bmax_va]
    mov [rbx + Dsv41Ctx.bmax_va], rax
    mov rax, [rbx + Dsv41Ctx.c1_cand_blocks_va]
    mov [rbx + Dsv41Ctx.cand_blocks_va], rax
    mov rax, [rbx + Dsv41Ctx.c1_topk_idx_va]
    mov [rbx + Dsv41Ctx.topk_idx_va], rax

.sd_done:
    add rsp, 8
    pop r12
    pop rbx
.noop:
    ret
%endif

; ============================================================================
; Internal: eng_widen_dense_f32(dst [rdi], Dsv41DenseRef *ref [rsi], count [edx])
; Converts BF16 or copies F32 resident norm weights into F32 GPU buffer.
; ============================================================================
eng_widen_dense_f32:
    mov rax, [rsi + Dsv41DenseRef.gpu_va]
    test rax, rax
    jz .fill_one
    cmp byte [rsi + Dsv41DenseRef.dtype], DSV41_DT_F32
    je .copy_f32
    ; BF16 -> F32
    xor ecx, ecx
.bf_lp:
    cmp ecx, edx
    jae .done
    movzx r8d, word [rax + rcx*2]
    shl r8d, 16
    mov [rdi + rcx*4], r8d
    inc ecx
    jmp .bf_lp
.copy_f32:
    xor ecx, ecx
.f32_lp:
    cmp ecx, edx
    jae .done
    mov r8d, [rax + rcx*4]
    mov [rdi + rcx*4], r8d
    inc ecx
    jmp .f32_lp
.fill_one:
    xor ecx, ecx
    mov r8d, 0x3F800000
.one_lp:
    cmp ecx, edx
    jae .done
    mov [rdi + rcx*4], r8d
    inc ecx
    jmp .one_lp
.done:
    ret

; ============================================================================
; Internal: eng_agg_ssd_reads(ctx [rdi]) -> rax
; Returns total aggregate Pool B SSD reads across all 3 size buckets.
; ============================================================================
eng_agg_ssd_reads:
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
; Internal: eng_hc_pre_parallel(ctx [rdi], Dsv41Layer *ly [rsi], u32 is_ffn [edx])
; Dispatches split parallel HC-pre: k_dsv41_hc_pre_matvec (sk=2 unified / 4 discrete)
; followed by k_dsv41_hc_pre_finalize (1 WG).
; ============================================================================
eng_hc_pre_parallel:
    push rbx
    push r12
    push r13
    push r14
    sub rsp, 8
    mov rbx, rdi                    ; ctx
    mov r12, rsi                    ; Dsv41Layer*
    mov r13d, edx                   ; is_ffn (0=attn, 1=ffn)
    mov r14d, 4                     ; split_k = 4 on discrete (96 WGs)
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .hcp_sk_ok
    mov r14d, 2                     ; split_k = 2 on unified (48 WGs)
.hcp_sk_ok:
    ; Stage 1: k_dsv41_hc_pre_matvec
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.hc_partials_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.x_hc_va]
    mov [rax + 0x08], rdx
    mov rdx, [r12 + Dsv41Layer.hc_attn_fn + Dsv41DenseRef.gpu_va]
    test r13d, r13d
    jz .hcp_fn_ok
    mov rdx, [r12 + Dsv41Layer.hc_ffn_fn + Dsv41DenseRef.gpu_va]
.hcp_fn_ok:
    mov [rax + 0x10], rdx
    mov dword [rax + 0x18], DSV41_HIDDEN
    mov [rax + 0x1C], r14d

    mov edx, r14d
    imul edx, edx, 24 * 256         ; 24 * split_k * 256
    mov rdi, [rbx + Dsv41Ctx.k_hc_pre_matvec]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    ; Stage 2: k_dsv41_hc_pre_finalize
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.hc_post_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.hc_comb_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.x_hc_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.hc_partials_va]
    mov [rax + 0x30], rdx
    mov dword [rax + 0x50], DSV41_HIDDEN
    mov dword [rax + 0x58], DSV41_RMS_EPS_F32
    mov dword [rax + 0x5C], DSV41_HC_EPS_F32
    mov [rax + 0x60], r14d          ; split_k

    test r13d, r13d
    jnz .hcp_ffn
    mov rdx, [rbx + Dsv41Ctx.cpre_b_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.cpre_a_va]
    mov [rax + 0x28], rdx
    mov rdx, [r12 + Dsv41Layer.hc_attn_scale + Dsv41DenseRef.gpu_va]
    mov [rax + 0x38], rdx
    mov rdx, [r12 + Dsv41Layer.hc_attn_base + Dsv41DenseRef.gpu_va]
    mov [rax + 0x40], rdx
    mov rdx, [r12 + Dsv41Layer.attn_norm + Dsv41DenseRef.gpu_va]
    mov [rax + 0x48], rdx
    xor edx, edx
    cmp byte [r12 + Dsv41Layer.attn_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    sete dl
    mov [rax + 0x54], edx
    jmp .hcp_fin_disp

.hcp_ffn:
    mov rdx, [rbx + Dsv41Ctx.cpre_a_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.cpre_b_va]
    mov [rax + 0x28], rdx
    mov rdx, [r12 + Dsv41Layer.hc_ffn_scale + Dsv41DenseRef.gpu_va]
    mov [rax + 0x38], rdx
    mov rdx, [r12 + Dsv41Layer.hc_ffn_base + Dsv41DenseRef.gpu_va]
    mov [rax + 0x40], rdx
    mov rdx, [r12 + Dsv41Layer.ffn_norm + Dsv41DenseRef.gpu_va]
    mov [rax + 0x48], rdx
    xor edx, edx
    cmp byte [r12 + Dsv41Layer.ffn_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    sete dl
    mov [rax + 0x54], edx

.hcp_fin_disp:
    mov rdi, [rbx + Dsv41Ctx.k_hc_pre_finalize]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

    add rsp, 8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: eng_spec1_gemv_s1(ctx [rdi], Dsv41StqLin *lin [rsi], x_va [rdx],
;                             y_va [rcx], barrier [r8d], sk_off [r9d])
; Stage 1 of split-K SPEC1 GEMV. sk = sk_off & 0xFFFF; split_buf offset =
; (sk_off >> 16) << 12. Honors caller's barrier flag (0 allows overlap across
; disjoint split_buf slices).
; ============================================================================
eng_spec1_gemv_s1:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24                     ; [rsp+0]=split_off_bytes
    mov rbx, rdi
    mov r12, rsi                    ; Dsv41StqLin*
    mov r13, rdx                    ; x_va
    mov r14, rcx                    ; y_va
    mov r15d, r8d                   ; barrier
    mov eax, r9d
    shr eax, 16
    shl rax, 12
    mov [rsp + 0], rax              ; split_off_bytes
    movzx ebp, r9w                  ; split_k
    test ebp, ebp
    jnz .s1_sk_ok
    mov ebp, 1
.s1_sk_ok:
    movzx eax, word [r12 + Dsv41StqLin.rate_n]
    cmp eax, 64
    je .s1_fast
    cmp eax, 96
    je .s1_fast
    mov ebp, 1                      ; fallback k_spec1 uses sk=1

.s1_fast:
    mov rdi, rbx
    call eng_alloc_karg             ; rax = karg*

    mov rdx, r14                    ; dst = y_va if sk==1 else split_buf_va + off
    cmp ebp, 1
    jbe .s1_dst_ok
    mov rdx, [rbx + Dsv41Ctx.split_buf_va]
    add rdx, [rsp + 0]
.s1_dst_ok:
    mov [rax + 0x00], rdx           ; y_f32
    mov rdx, [r12 + Dsv41StqLin.trellis_va]
    mov [rax + 0x08], rdx           ; trellis
    mov [rax + 0x10], r13           ; x_f32
    mov rdx, [r12 + Dsv41StqLin.suh_va]
    mov [rax + 0x18], rdx           ; suh_fp16
    mov rdx, [r12 + Dsv41StqLin.svh_va]
    mov [rax + 0x20], rdx           ; svh_fp16

    mov ecx, [r12 + Dsv41StqLin.out_dim]
    mov edx, [r12 + Dsv41StqLin.in_dim]
    mov [rax + 0x28], ecx           ; N
    mov [rax + 0x2C], edx           ; K
    lea r8d, [ecx * 4]
    mov [rax + 0x30], r8d           ; y_stride_bytes = N * 4
    mov dword [rax + 0x34], 1       ; n_tok = 1

    movzx r9d, word [r12 + Dsv41StqLin.rate_n]
    mov [rax + 0x38], r9d           ; n
    lea r10d, [r9d - 16]
    shr r10d, 1                     ; table row index (0..56)
    lea r11, [tbl_spec1_w15]
    mov edx, [r11 + r10*8 + 0]      ; mult
    mov [rax + 0x3C], edx
    mov edx, [r11 + r10*8 + 4]      ; mask
    mov [rax + 0x40], edx
    mov dword [rax + 0x44], STQ_WIN_W15_MASK
    mov dword [rax + 0x48], STQ_TILE_ORDER_PACK
    mov [rax + 0x4C], ebp           ; split_k
    xor edx, edx
    cmp ebp, 1
    jbe .s1_sos_ok
    mov edx, r8d                    ; split_out_stride = N * 4
.s1_sos_ok:
    mov [rax + 0x50], edx
    mov dword [rax + 0x54], 1       ; n_groups = 1

    ; grid_x = split_k * (N / 128) * 256 = split_k * N * 2
    mov edx, ecx
    add edx, edx
    imul edx, ebp

    movzx r10d, word [r12 + Dsv41StqLin.rate_n]
    mov rdi, [rbx + Dsv41Ctx.k_spec1_n64_fast]
    cmp r10d, 64
    je .s1_kern_ok
    mov rdi, [rbx + Dsv41Ctx.k_spec1_fast]
    cmp r10d, 96
    je .s1_kern_ok
    mov rdi, [rbx + Dsv41Ctx.k_spec1]
.s1_kern_ok:
    mov rsi, rax
    mov ecx, 256
    mov r8d, 4096
    mov r9d, r15d
    call kfd_enqueue

    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: eng_spec1_reduce_s2(ctx [rdi], Dsv41StqLin *lin [rsi], y_va [rdx],
;                               barrier [ecx], sk_off [r8d])
; Stage 2 split_k reduce matching eng_spec1_gemv_s1. No-op if sk <= 1 or
; rate_n not in {64, 96}.
; ============================================================================
eng_spec1_reduce_s2:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov rbx, rdi
    mov r12, rsi                    ; Dsv41StqLin*
    mov r13, rdx                    ; y_va
    mov r14d, ecx                   ; barrier
    movzx ebp, r8w                  ; split_k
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
    push rax                        ; [rsp] = split_off_bytes (stack aligned: 5+1=6 pushes)

    mov rdi, rbx
    call eng_alloc_karg
    mov [rax + 0x00], r13           ; out_f32 = y_va
    mov rdx, [rbx + Dsv41Ctx.split_buf_va]
    add rdx, [rsp]
    mov [rax + 0x08], rdx           ; partial_f32
    mov ecx, [r12 + Dsv41StqLin.out_dim] ; N
    mov [rax + 0x10], ecx           ; total_elems
    mov [rax + 0x14], ebp           ; n_splits = split_k
    lea r8d, [ecx * 4]
    mov [rax + 0x18], r8d           ; split_stride_bytes = N * 4
    mov dword [rax + 0x1C], 0       ; flags = 0 (overwrite)

    lea edx, [ecx + 1023]
    shr edx, 10
    shl edx, 8
    mov rdi, [rbx + Dsv41Ctx.k_split_reduce]
    mov rsi, rax
    mov ecx, 256
    xor r8d, r8d
    mov r9d, r14d
    call kfd_enqueue
    pop rax
.s2_done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: eng_spec1_gemv_sk(ctx [rdi], Dsv41StqLin *lin [rsi], x_va [rdx],
;                             y_va [rcx], barrier [r8d], split_k [r9d])
; Dispatches k_stq_spec1_n96_fast (+ k_stq_split_reduce when split_k > 1)
; for rate_n == 96/64, or k_stq_spec1_gemv fallback otherwise.
; ============================================================================
eng_spec1_gemv_sk:
    push rbx
    push r12
    push r13
    push r14
    sub rsp, 8
    mov rbx, rdi
    mov r12, rsi
    mov r13, rcx                    ; y_va
    mov r14d, r9d                   ; split_k (offset 0)
    call eng_spec1_gemv_s1
    mov rdi, rbx
    mov rsi, r12
    mov rdx, r13
    mov ecx, 1
    mov r8d, r14d
    call eng_spec1_reduce_s2
    add rsp, 8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: eng_spec1_wo_a(ctx [rdi], Dsv41StqLin *wo_a [rsi],
;                          attn_out_va [rdx], wo_mid_va [rcx])
; Single-dispatch grouped STQ spec1-n96 fast GEMV (8 x 4096 -> 1024 each)
; into wo_mid[8192]: sk=4 on gfx1201 (+ split_reduce), sk=1 on gfx1151.
; ============================================================================
eng_spec1_wo_a:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov rbx, rdi
    mov r12, rsi                    ; wo_a Dsv41StqLin*
    mov r13, rdx                    ; attn_out_va
    mov r14, rcx                    ; wo_mid_va

    movzx eax, word [r12 + Dsv41StqLin.rate_n]
    cmp eax, 64
    je .woa_fast
    cmp eax, 96
    jne .fallback_8disp

.woa_fast:
    mov [rsp + 16], eax             ; rate_n (64 or 96)
    ; sk = 4 on discrete (gfx1201), 1 on unified (gfx1151)
    mov ebp, 4
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .sk_set
    mov ebp, 1
.sk_set:
    mov rdi, rbx
    call eng_alloc_karg             ; rax = karg*

    mov rdx, r14
    cmp ebp, 1
    jbe .woa_dst_ok
    mov rdx, [rbx + Dsv41Ctx.split_buf_va]
.woa_dst_ok:
    mov [rax + 0x00], rdx           ; y_f32
    mov rdx, [r12 + Dsv41StqLin.trellis_va]
    mov [rax + 0x08], rdx           ; trellis (contiguous 8 groups)
    mov rdx, r13
    mov [rax + 0x10], rdx           ; x_f32 = attn_out_va
    mov rdx, [r12 + Dsv41StqLin.suh_va]
    mov [rax + 0x18], rdx           ; suh_fp16
    mov rdx, [r12 + Dsv41StqLin.svh_va]
    mov [rax + 0x20], rdx           ; svh_fp16

    mov dword [rax + 0x28], DSV41_O_LORA        ; N = 1024
    mov dword [rax + 0x2C], 4096                ; K = 4096
    mov dword [rax + 0x30], 32768               ; y_stride_bytes = 8192 * 4
    mov dword [rax + 0x34], 1                   ; n_tok = 1
    mov r9d, [rsp + 16]                         ; rate_n
    mov [rax + 0x38], r9d
    lea r10d, [r9d - 16]
    shr r10d, 1
    lea r11, [tbl_spec1_w15]
    mov edx, [r11 + r10*8 + 0]
    mov [rax + 0x3C], edx                       ; mult
    mov edx, [r11 + r10*8 + 4]
    mov [rax + 0x40], edx                       ; mask
    mov dword [rax + 0x44], STQ_WIN_W15_MASK    ; 0x7FFF
    mov dword [rax + 0x48], STQ_TILE_ORDER_PACK ; flags = 0 (pack, contiguous)
    mov [rax + 0x4C], ebp                       ; split_k (4 or 1)
    xor edx, edx
    cmp ebp, 1
    jbe .woa_sos_ok
    mov edx, 32768                              ; split_out_stride = 8192 * 4
.woa_sos_ok:
    mov [rax + 0x50], edx
    mov dword [rax + 0x54], DSV41_O_GROUPS      ; n_groups = 8
    mov qword [rax + 0x58], 0                   ; auto trellis_group_stride
    mov dword [rax + 0x60], 16384               ; x_group_stride = 4096 * 4
    mov dword [rax + 0x64], 4096                ; y_group_stride = 1024 * 4
    mov dword [rax + 0x68], 131072              ; x_tok_stride = 8 * 4096 * 4

    ; grid_x = 8 * split_k * (1024/128) * 256 = split_k * 16384
    mov edx, 16384
    imul edx, ebp
    mov rdi, [rbx + Dsv41Ctx.k_spec1_n64_fast]
    cmp dword [rsp + 16], 64
    je .woa_kern_ok
    mov rdi, [rbx + Dsv41Ctx.k_spec1_fast]
.woa_kern_ok:
    mov rsi, rax
    mov ecx, 256
    mov r8d, 4096
    mov r9d, 1
    call kfd_enqueue

    cmp ebp, 1
    jbe .done
    mov rdi, rbx
    call eng_alloc_karg
    mov [rax + 0x00], r14           ; out_f32 = wo_mid_va
    mov rdx, [rbx + Dsv41Ctx.split_buf_va]
    mov [rax + 0x08], rdx           ; partial_f32
    mov dword [rax + 0x10], 8192    ; total_elems = 8 * 1024
    mov [rax + 0x14], ebp           ; n_splits = 4
    mov dword [rax + 0x18], 32768   ; split_stride_bytes = 8192 * 4
    mov dword [rax + 0x1C], 0       ; flags = 0
    mov rdi, [rbx + Dsv41Ctx.k_split_reduce]
    mov rsi, rax
    mov edx, 2048                   ; (8192 / 1024) * 256
    mov ecx, 256
    xor r8d, r8d
    mov r9d, 1
    call kfd_enqueue
    jmp .done

.fallback_8disp:
    mov [rsp + 16], eax
    mov rdx, rax
    shl rdx, 15
    mov [rsp + 0], rdx
    sub eax, 16
    shr eax, 1
    lea r11, [tbl_spec1_w15]
    mov edx, [r11 + rax*8 + 0]
    mov [rsp + 8], edx
    mov edx, [r11 + rax*8 + 4]
    mov [rsp + 12], edx

    xor r15d, r15d
.grp_lp:
    cmp r15d, DSV41_O_GROUPS
    jae .done
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, r15
    shl rdx, 12
    add rdx, r14
    mov [rax + 0x00], rdx
    mov rdx, r15
    imul rdx, [rsp + 0]
    add rdx, [r12 + Dsv41StqLin.trellis_va]
    mov [rax + 0x08], rdx
    mov rdx, r15
    shl rdx, 14
    add rdx, r13
    mov [rax + 0x10], rdx
    mov rdx, r15
    shl rdx, 13
    add rdx, [r12 + Dsv41StqLin.suh_va]
    mov [rax + 0x18], rdx
    mov rdx, r15
    shl rdx, 11
    add rdx, [r12 + Dsv41StqLin.svh_va]
    mov [rax + 0x20], rdx
    mov dword [rax + 0x28], DSV41_O_LORA
    mov dword [rax + 0x2C], 4096
    mov dword [rax + 0x30], 32768
    mov dword [rax + 0x34], 1
    mov edx, [rsp + 16]
    mov [rax + 0x38], edx
    mov edx, [rsp + 8]
    mov [rax + 0x3C], edx
    mov edx, [rsp + 12]
    mov [rax + 0x40], edx
    mov dword [rax + 0x44], STQ_WIN_W15_MASK
    mov dword [rax + 0x48], STQ_TILE_ORDER_PACK
    mov dword [rax + 0x4C], 1
    mov dword [rax + 0x50], 0
    mov rdi, [rbx + Dsv41Ctx.k_spec1]
    mov rsi, rax
    mov edx, 2048
    mov ecx, 256
    mov r8d, 4096
    xor r9d, r9d
    test r15d, r15d
    jnz .fb_bar_ok
    mov r9d, 1
.fb_bar_ok:
    call kfd_enqueue
    inc r15d
    jmp .grp_lp
.done:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Export: eng_run_final_head(ctx [rdi], x_hc_va [rsi], cpre_va [rdx])
; Enqueues 4-stream collapse + final_norm + lm_head (2-bit screen + verify,
; or full SPEC1 GEMV when --no-head-screen / --debug-stats) + argmax.
; ============================================================================
eng_run_final_head:
    push rbx
    push r12
    push r13
    push r14
    sub rsp, 8
    mov rbx, rdi                    ; ctx
    mov r13, rsi                    ; x_hc_va (single token [4, 5120])
    mov r14, rdx                    ; cpre_va (single token [4])
    mov r12, [rbx + Dsv41Ctx.weights + Dsv41Weights.idx]

    ; 1. k_dsv41_rmsnorm_argmax Mode 0: collapse(x_hc, cpre) -> final_norm -> h_norm
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x10], r13
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.final_norm + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov [rax + 0x20], r14
    mov dword [rax + 0x28], DSV41_HIDDEN
    mov dword [rax + 0x2C], 0       ; mode = 0
    xor edx, edx
    cmp byte [r12 + Dsv41PackIndex.globals + Dsv41Globals.final_norm + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .fn_fl
    mov edx, 1
.fn_fl:
    mov [rax + 0x30], edx
    mov dword [rax + 0x34], DSV41_RMS_EPS_F32
    mov rdi, [rbx + Dsv41Ctx.k_rms_argmax]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 2048
    mov r9d, 1
    call kfd_enqueue

    ; 2. 2-bit lm_head screen + exact SPEC1 n=96 verify (unless disabled or debug_stats)
    cmp dword [rbx + Dsv41Ctx.head_screen_active], 0
    je .full_lm_head
    cmp dword [rbx + Dsv41Ctx.debug_stats], 0
    jne .full_lm_head

    ; Stage 1: k_stq_head_screen_2bit (N=129280, K=5120, B=1 -> 1010 chunks)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.head_part_val_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.head_part_idx_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.head_w2bit_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov [rax + 0x18], rdx
    mov dword [rax + 0x20], DSV41_VOCAB
    mov dword [rax + 0x24], DSV41_HIDDEN
    mov dword [rax + 0x28], 1
    mov rdi, [rbx + Dsv41Ctx.k_head_screen_2bit]
    mov rsi, rax
    mov edx, DSV41_HEAD_CHUNKS * 128 ; 1010 * 128 = 129280
    mov ecx, 128
    mov r8d, 2048
    mov r9d, 1
    call kfd_enqueue

    ; Stage 2: k_stq_head_pick_toph (mode=0, in_len=1010, out_k=64)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.head_hot_chunks_va]
    mov [rax + 0x00], rdx
    mov qword [rax + 0x08], 0
    mov rdx, [rbx + Dsv41Ctx.head_part_val_va]
    mov [rax + 0x10], rdx
    mov qword [rax + 0x18], 0
    mov dword [rax + 0x20], DSV41_HEAD_CHUNKS
    mov dword [rax + 0x24], DSV41_HEAD_SCREEN_H
    mov dword [rax + 0x28], 1
    mov dword [rax + 0x2C], 0       ; mode = 0
    mov rdi, [rbx + Dsv41Ctx.k_head_pick_toph]
    mov rsi, rax
    mov edx, 32
    mov ecx, 32
    mov r8d, 8192
    mov r9d, 1
    call kfd_enqueue

    ; Stage 3: k_stq_head_verify_n96 (H=64 exact SPEC1 n=96 verification)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.head_vfy_val_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.head_vfy_idx_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.head_hot_chunks_va]
    mov [rax + 0x10], rdx
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.lm_head + Dsv41StqLin.trellis_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov [rax + 0x20], rdx
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.lm_head + Dsv41StqLin.suh_va]
    mov [rax + 0x28], rdx
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.lm_head + Dsv41StqLin.svh_va]
    mov [rax + 0x30], rdx
    mov dword [rax + 0x38], DSV41_VOCAB
    mov dword [rax + 0x3C], DSV41_HIDDEN
    mov dword [rax + 0x40], DSV41_HEAD_SCREEN_H
    mov dword [rax + 0x44], 1
    lea r11, [tbl_spec1_w15]
    mov edx, [r11 + ((96 - 16) / 2) * 8 + 0]
    mov [rax + 0x48], edx
    mov edx, [r11 + ((96 - 16) / 2) * 8 + 4]
    mov [rax + 0x4C], edx
    mov dword [rax + 0x50], STQ_WIN_W15_MASK
    mov dword [rax + 0x54], STQ_TILE_ORDER_PACK
    mov rdi, [rbx + Dsv41Ctx.k_head_verify_n96]
    mov rsi, rax
    mov edx, DSV41_HEAD_SCREEN_H * 256
    mov ecx, 256
    mov r8d, 4096
    mov r9d, 1
    call kfd_enqueue

    ; Stage 4: k_stq_head_pick_toph (mode=1, in_len=64 -> argmax_id_va, argmax_val_va)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.argmax_id_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.argmax_val_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.head_vfy_val_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.head_vfy_idx_va]
    mov [rax + 0x18], rdx
    mov dword [rax + 0x20], DSV41_HEAD_SCREEN_H
    mov dword [rax + 0x24], 1
    mov dword [rax + 0x28], 1
    mov dword [rax + 0x2C], 1       ; mode = 1
    mov rdi, [rbx + Dsv41Ctx.k_head_pick_toph]
    mov rsi, rax
    mov edx, 32
    mov ecx, 32
    mov r8d, 8192
    mov r9d, 1
    call kfd_enqueue
    jmp .fh_done

.full_lm_head:
    ; Full exact SPEC1 (5120 -> 129280) -> logits_buf + 2-stage argmax
    mov rdi, rbx
    lea rsi, [r12 + Dsv41PackIndex.globals + Dsv41Globals.lm_head]
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.logits_buf_va]
    mov r8d, 1
    mov r9d, 1
    call eng_spec1_gemv_sk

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
    mov rdx, [rbx + Dsv41Ctx.argmax_id_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.argmax_val_va]
    mov [rax + 0x08], rdx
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

.fh_done:
    add rsp, 8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; i32 dsv41_ctx_init(Dsv41Ctx *ctx [rdi], const Dsv41InitCfg *cfg [rsi])
; ============================================================================
dsv41_ctx_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 184                    ; Dsv41LoadCfg(128 B at [rsp+0]) + locals at [rsp+128..176]
    mov rbx, rdi
    mov r12, rsi
    test rbx, rbx
    jz .err_param
    test r12, r12
    jz .err_param

    ; Zero Dsv41Ctx
    mov rdi, rbx
    xor eax, eax
    mov ecx, Dsv41Ctx_size / 8
    rep stosq
    mov ecx, Dsv41Ctx_size & 7
    rep stosb

    mov eax, [r12 + Dsv41InitCfg.is_unified]
    mov [rbx + Dsv41Ctx.is_unified], eax
    mov eax, [r12 + Dsv41InitCfg.debug_stats]
    mov [rbx + Dsv41Ctx.debug_stats], eax
    mov eax, [r12 + Dsv41InitCfg.no_ced]
    mov [rbx + Dsv41Ctx.no_ced], eax
    mov eax, [r12 + Dsv41InitCfg.pf_fp16]
    mov [rbx + Dsv41Ctx.pf_fp16], eax
%ifndef GFX1151
    mov eax, [r12 + Dsv41InitCfg.pp2]
    mov [rbx + Dsv41Ctx.pp2], eax
    mov ecx, [r12 + Dsv41InitCfg.split_layer]
    test ecx, ecx
    jnz .ci_sp_ok
    mov ecx, DSV41_PP2_SPLIT_LAYER
.ci_sp_ok:
    mov [rbx + Dsv41Ctx.split_layer], ecx
%endif

    ; Resolve n_layers (default 40, or smoke_layers in 1..40)
    mov eax, [r12 + Dsv41InitCfg.smoke_layers]
    test eax, eax
    jnz .nl_chk
    mov eax, DSV41_N_LAYERS
.nl_chk:
    cmp eax, DSV41_N_LAYERS
    jbe .nl_ok
    mov eax, DSV41_N_LAYERS
.nl_ok:
    mov [rbx + Dsv41Ctx.n_layers], eax

    ; Resolve pf_chunk (0 -> 256, clamp to <= DSV41_WIDE_PF_CHUNK = 384)
    mov eax, [r12 + Dsv41InitCfg.pf_chunk]
    test eax, eax
    jnz .pfc_chk
    mov eax, DSV41_DEFAULT_PF_CHUNK
.pfc_chk:
    cmp eax, DSV41_WIDE_PF_CHUNK
    jbe .pfc_ok
    mov eax, DSV41_WIDE_PF_CHUNK
.pfc_ok:
    mov [rbx + Dsv41Ctx.pf_chunk], eax

    ; Resolve max_seq (default 4096, round up to multiple of 64, min 128)
    mov eax, [r12 + Dsv41InitCfg.max_seq]
    test eax, eax
    jnz .ms_chk
    mov eax, DSV41_DEFAULT_MAX_SEQ
.ms_chk:
    cmp eax, 128
    jae .ms_al
    mov eax, 128
.ms_al:
    add eax, 63
    and eax, ~63
    mov [rbx + Dsv41Ctx.max_seq], eax
    lea edx, [eax + 1]
    shr edx, 1
    mov [rbx + Dsv41Ctx.max_comp2], edx

    ; 1. Measure & upload all 27 GPU kernel blobs into executable GTT with
    ;    a full 4 KiB zero-filled SQC I-cache guard page after EVERY blob!
    xor r13d, r13d                  ; total code bytes
    xor r14d, r14d                  ; idx 0..26
    lea r15, [kblob_table]
.m_kb:
    cmp r14d, KBLOB_COUNT
    jae .a_kb
    mov rax, r14
    imul rax, rax, 24
    mov rdx, [r15 + rax + 8]        ; byte_len
    add rdx, 4096 + ENG_ALIGN_4K - 1
    and rdx, -ENG_ALIGN_4K          ; ((sz + 4096 + 4095) & ~4095)
    add r13, rdx
    inc r14d
    jmp .m_kb
.a_kb:
    mov rdi, rbx
    mov rsi, r13
    mov edx, KFD_ALLOC_GTT_EXEC
    call eng_alloc_shared
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Ctx.code_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    ; Zero-fill entire executable GTT region so all SQC guard pages are zero
    mov rdi, rax
    mov rcx, r13
    shr rcx, 3
    xor eax, eax
    rep stosq

    mov r13, [rbx + Dsv41Ctx.code_va] ; write cursor
    xor r14d, r14d
.u_kb:
    cmp r14d, KBLOB_COUNT
    jae .init_copy
    mov rax, r14
    imul rax, rax, 24
    mov rsi, [r15 + rax + 0]        ; src
    mov rcx, [r15 + rax + 8]        ; len
    mov rdx, [r15 + rax + 16]       ; ctx field offset
    mov [rbx + rdx], r13
    mov rdi, r13
    rep movsb
    mov rdx, [r15 + rax + 8]
    add rdx, 4096 + ENG_ALIGN_4K - 1
    and rdx, -ENG_ALIGN_4K          ; advance past blob + 4 KiB zero guard page
    add r13, rdx
    inc r14d
    jmp .u_kb

    ; 2. Initialize dedicated async copy queue(s) on discrete GPUs (Modes 1 & 2)
.init_copy:
%ifndef GFX1151
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    jne .load_weights
    mov eax, [r12 + Dsv41InitCfg.ws_mode]
    cmp eax, WS_MODE_SSD_TO_UNIFIED
    je .load_weights
    lea rdi, [rbx + Dsv41Ctx.kfd_copy]
    mov rsi, [rbx + Dsv41Ctx.k_stream_copy]
    mov edx, 3                      ; 8 WGs per copy job
    call ws_kfd_copy_init
    test eax, eax
    js .err_copy
    mov dword [rbx + Dsv41Ctx.kfd_copy_active], 1

    ; In --pp2 mode, initialize Card 1's independent async copy queue
    cmp dword [rbx + Dsv41Ctx.pp2], 0
    je .load_weights
    mov edi, 1
    call kfd_set_device
    lea rdi, [rbx + Dsv41Ctx.kfd_copy_c1]
    mov rsi, [rbx + Dsv41Ctx.k_stream_copy]
    mov edx, 3
    call ws_kfd_copy_init
    mov r14d, eax
    xor edi, edi
    call kfd_set_device
    test r14d, r14d
    js .err_copy
    mov dword [rbx + Dsv41Ctx.kfd_copy_c1_active], 1
%endif

    ; 3. Load weights (globals + 40 trunks + scales + 2-pool WsEngine + Engram)
.load_weights:
    lea rdi, [rsp]
    xor eax, eax
    mov ecx, Dsv41LoadCfg_size / 8
    rep stosq

    mov rax, [r12 + Dsv41InitCfg.pack_dir]
    mov [rsp + Dsv41LoadCfg.pack_dir], rax
    mov eax, [r12 + Dsv41InitCfg.ws_mode]
    mov [rsp + Dsv41LoadCfg.ws_mode], eax
    mov eax, [r12 + Dsv41InitCfg.is_unified]
    mov [rsp + Dsv41LoadCfg.is_unified], eax
    mov rax, [r12 + Dsv41InitCfg.pool_a_bytes]
    mov [rsp + Dsv41LoadCfg.pool_a_bytes], rax
    mov rax, [r12 + Dsv41InitCfg.pool_b_bytes]
    mov [rsp + Dsv41LoadCfg.pool_b_bytes], rax
    mov eax, [r12 + Dsv41InitCfg.promote_thresh]
    mov [rsp + Dsv41LoadCfg.promote_thresh], eax
    mov dword [rsp + Dsv41LoadCfg.use_uring], 1
    mov eax, [r12 + Dsv41InitCfg.use_odirect]
    mov [rsp + Dsv41LoadCfg.use_odirect], eax
    mov eax, [r12 + Dsv41InitCfg.engram_cache_rows]
    mov [rsp + Dsv41LoadCfg.engram_cache_rows], eax
    cmp dword [r12 + Dsv41InitCfg.smoke_layers], 0
    je .wl_chk_mtp
    or dword [rsp + Dsv41LoadCfg.flags], DSV41_LOAD_ALLOW_PARTIAL
.wl_chk_mtp:
    cmp dword [r12 + Dsv41InitCfg.no_mtp], 0
    je .wl_fl_ok
    or dword [rsp + Dsv41LoadCfg.flags], DSV41_LOAD_NO_MTP
.wl_fl_ok:

%ifndef GFX1151
    mov eax, [rbx + Dsv41Ctx.pp2]
    mov [rsp + Dsv41LoadCfg.pp2], eax
    mov eax, [rbx + Dsv41Ctx.split_layer]
    mov [rsp + Dsv41LoadCfg.split_layer], eax
    mov rax, [r12 + Dsv41InitCfg.pool_a1_bytes]
    mov [rsp + Dsv41LoadCfg.pool_a1_bytes], rax
    cmp dword [rbx + Dsv41Ctx.kfd_copy_active], 0
    je .do_wload
    lea rax, [rbx + Dsv41Ctx.kfd_copy]
    mov [rsp + Dsv41LoadCfg.copy_ctx], rax
    lea rax, [ws_kfd_copy_submit]
    mov [rsp + Dsv41LoadCfg.copy_submit], rax
    lea rax, [ws_kfd_copy_done]
    mov [rsp + Dsv41LoadCfg.copy_done], rax
    lea rax, [ws_kfd_copy_flush]
    mov [rsp + Dsv41LoadCfg.copy_flush], rax
    cmp dword [rbx + Dsv41Ctx.kfd_copy_c1_active], 0
    je .do_wload
    lea rax, [rbx + Dsv41Ctx.kfd_copy_c1]
    mov [rsp + Dsv41LoadCfg.copy_ctx_c1], rax
%endif

.do_wload:
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rsp]
    call dsv41_weights_load
    test eax, eax
    js .err_weights
%ifndef GFX1151
    ; Flush BAR2 HDP write-combining buffer once after uploading resident VRAM weights
    sfence
    call kfd_hdp_flush
%endif

    ; Accumulate resident + streaming GPU bytes
    mov rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.resident_globals_bytes]
    add rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.resident_trunk_bytes]
    add rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.resident_trunk_c1_bytes]
    add rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.resident_pp2_l20_bytes]
    add rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.resident_scales_bytes]
    add rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.resident_scales_c1_bytes]
    add rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.resident_mtp_trunk_bytes]
    add rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.resident_mtp_experts_bytes]
    add rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.pool_a_bytes]
    add rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.pool_b_bytes]
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], rax

    ; 4. Engram host hash + token map setup (when open & not disabled)
    xor eax, eax
    cmp dword [r12 + Dsv41InitCfg.no_engram], 0
    jne .set_eng_mask
    mov eax, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_open_mask]
.set_eng_mask:
    mov [rbx + Dsv41Ctx.engram_active_mask], eax
    test eax, eax
    jz .build_egrp

    ; mmap token_map (129280 * 4 = 517120 -> 520192 B)
    mov rax, DSV41_VOCAB * 4
    add rax, ENG_ALIGN_4K - 1
    and rax, -ENG_ALIGN_4K
    mov [rbx + Dsv41Ctx.token_map_sz], rax
    xor edi, edi
    mov rsi, rax
    mov edx, ENG_PROT_READ | ENG_PROT_WRITE
    mov r10d, ENG_MAP_PRIVATE | ENG_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err_mmap
    mov [rbx + Dsv41Ctx.token_map], rax

    mov rdi, rax
    lea rsi, [emb_engram_tokmap]
    mov rdx, EMB_ENGRAM_TOKMAP_LEN
    mov ecx, DSV41_VOCAB
    call engram_unpack_token_map
    test eax, eax
    js .err_engram

    ; mmap hist_buf (max_seq * 4)
    mov eax, [rbx + Dsv41Ctx.max_seq]
    shl rax, 2
    add rax, ENG_ALIGN_4K - 1
    and rax, -ENG_ALIGN_4K
    mov [rbx + Dsv41Ctx.hist_buf_sz], rax
    xor edi, edi
    mov rsi, rax
    mov edx, ENG_PROT_READ | ENG_PROT_WRITE
    mov r10d, ENG_MAP_PRIVATE | ENG_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err_mmap
    mov [rbx + Dsv41Ctx.hist_buf], rax

    ; engram_hash_init(&ctx->engram_hash, 2, 99092, 16000000, ROWS_0, ROWS_1)
    lea rdi, [rbx + Dsv41Ctx.engram_hash]
    mov esi, DSV41_ENGRAM_PAD_ID
    mov edx, DSV41_ENGRAM_COMP_VOCAB
    mov ecx, DSV41_ENGRAM_VOCAB_SIZE
    mov r8, DSV41_ENGRAM_ROWS_0
    mov r9, DSV41_ENGRAM_ROWS_1
    call engram_hash_init
    test eax, eax
    js .err_engram

    ; 5. Build expert -> rate_group lookup table u8[40 * 384]
.build_egrp:
    mov rax, 16384
    mov [rbx + Dsv41Ctx.expert_grp_sz], rax
    xor edi, edi
    mov rsi, rax
    mov edx, ENG_PROT_READ | ENG_PROT_WRITE
    mov r10d, ENG_MAP_PRIVATE | ENG_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err_mmap
    mov [rbx + Dsv41Ctx.expert_grp_tbl], rax
    mov r13, rax

    mov r14, [rbx + Dsv41Ctx.weights + Dsv41Weights.idx]
    xor ecx, ecx                    ; L = 0..39
.eg_l:
    cmp ecx, DSV41_N_LAYERS
    jae .alloc_norms
    mov rax, rcx
    imul rax, rax, Dsv41Layer_size
    lea r8, [r14 + Dsv41PackIndex.layers + rax]
    mov eax, ecx
    imul eax, eax, DSV41_N_EXPERTS
    lea r9, [r13 + rax]             ; &tbl[L * 384]
    xor edx, edx                    ; g = 0..n_rate_groups-1
.eg_g:
    cmp edx, [r8 + Dsv41Layer.n_rate_groups]
    jae .eg_lnx
    mov rax, rdx
    shl rax, 8                      ; * 256 (Dsv41RateGroup_size)
    lea r10, [r8 + Dsv41Layer.rate_groups + rax]
    movzx r11d, word [r10 + Dsv41RateGroup.expert_start]
    movzx esi, word [r10 + Dsv41RateGroup.expert_count]
    xor edi, edi
.eg_e:
    cmp edi, esi
    jae .eg_gnx
    lea eax, [r11d + edi]
    cmp eax, DSV41_N_EXPERTS
    jae .eg_gnx
    mov [r9 + rax], dl
    inc edi
    jmp .eg_e
.eg_gnx:
    inc edx
    jmp .eg_g
.eg_lnx:
    inc ecx
    jmp .eg_l

    ; 6. Allocate & populate norms_f32_va (PAIR1 table + RoPE freqs + widened F32 norms)
.alloc_norms:
    ; Layout (all 256B aligned):
    ;   +0x00000: pair1_table (512 B)
    ;   +0x00200: freqs_plain (256 B)
    ;   +0x00300: freqs_yarn  (256 B)
    ;   +0x00400: q_norm_f32  (40 * 5120 = 204800 B = 0x32000)
    ;   +0x32400: kv_norm_f32 (40 * 2048 = 81920 B  = 0x14000)
    ;   +0x46400: comp_norm_f32 (4 * 2048 = 8192 B  = 0x02000)
    ;   +0x48400: idx_k_norm_f32 (4 * 512 = 2048 B  = 0x00800)
    ;   Total = 0x48C00 -> round to 0x49000 (299008 B)
    mov rdi, rbx
    mov rsi, 0x49000
    mov edx, KFD_ALLOC_GTT_CACHED
    call eng_alloc_shared
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Ctx.norms_f32_va], rax
    add qword [rbx + Dsv41Ctx.ctx_gpu_bytes], 0x49000

    mov [rbx + Dsv41Ctx.pair1_table_va], rax
    lea rcx, [rax + 0x200]
    mov [rbx + Dsv41Ctx.freqs_plain_va], rcx
    lea rcx, [rax + 0x300]
    mov [rbx + Dsv41Ctx.freqs_yarn_va], rcx
    lea rcx, [rax + 0x400]
    mov [rbx + Dsv41Ctx.q_norm_f32_va], rcx
    lea rcx, [rax + 0x32400]
    mov [rbx + Dsv41Ctx.kv_norm_f32_va], rcx
    lea rcx, [rax + 0x46400]
    mov [rbx + Dsv41Ctx.comp_norm_f32_va], rcx
    lea rcx, [rax + 0x48400]
    mov [rbx + Dsv41Ctx.idx_k_norm_f32_va], rcx

    ; Copy PAIR1 GPU table + RoPE freq tables
    mov rdi, [rbx + Dsv41Ctx.pair1_table_va]
    lea rsi, [tbl_pair1_gpu]
    mov ecx, STQ_PAIR1_GPU_BYTES
    rep movsb
    mov rdi, [rbx + Dsv41Ctx.freqs_plain_va]
    lea rsi, [tbl_freqs_plain]
    mov ecx, 128
    rep movsb
    mov rdi, [rbx + Dsv41Ctx.freqs_yarn_va]
    lea rsi, [tbl_freqs_yarn]
    mov ecx, 128
    rep movsb

    ; Widen q_norm (40 x 1280) and kv_norm (40 x 512)
    mov r14, [rbx + Dsv41Ctx.weights + Dsv41Weights.idx]
    xor r15d, r15d
.wn_lp:
    cmp r15d, DSV41_N_LAYERS
    jae .wn_src
    mov rax, r15
    imul rax, rax, Dsv41Layer_size
    lea r13, [r14 + Dsv41PackIndex.layers + rax]

    mov rax, r15
    imul rax, rax, 5120
    add rax, [rbx + Dsv41Ctx.q_norm_f32_va]
    mov rdi, rax
    lea rsi, [r13 + Dsv41Layer.q_norm]
    mov edx, DSV41_Q_LORA
    call eng_widen_dense_f32

    mov rax, r15
    shl rax, 11                     ; * 2048
    add rax, [rbx + Dsv41Ctx.kv_norm_f32_va]
    mov rdi, rax
    lea rsi, [r13 + Dsv41Layer.kv_norm]
    mov edx, DSV41_HEAD_DIM
    call eng_widen_dense_f32

    inc r15d
    jmp .wn_lp

    ; Widen comp_norm (4 x 512) and idx_k_norm (4 x 128) for L = 2, 8, 14, 20
.wn_src:
    xor r15d, r15d
.wns_lp:
    cmp r15d, 4
    jae .alloc_kv
    lea rax, [kv_src_layers]
    mov eax, [rax + r15*4]
    imul rax, rax, Dsv41Layer_size
    lea r13, [r14 + Dsv41PackIndex.layers + rax]

    mov rax, r15
    shl rax, 11                     ; * 2048
    add rax, [rbx + Dsv41Ctx.comp_norm_f32_va]
    mov rdi, rax
    lea rsi, [r13 + Dsv41Layer.comp_norm]
    mov edx, DSV41_HEAD_DIM
    call eng_widen_dense_f32

    mov rax, r15
    shl rax, 9                      ; * 512
    add rax, [rbx + Dsv41Ctx.idx_k_norm_f32_va]
    mov rdi, rax
    lea rsi, [r13 + Dsv41Layer.idx_k_norm]
    mov edx, DSV41_INDEX_HEAD_DIM
    call eng_widen_dense_f32

    inc r15d
    jmp .wns_lp

    ; 7. Allocate KV + Indexer cache arena (VRAM on discrete, GTT_CACHED on unified)
.alloc_kv:
    ; Compute exact arena size into r13
    mov r13, 40 * DSV41_WIN_RING_CAP * 1024 ; win_ring: 40 * 512 * 1024 = 20 MiB
    mov eax, [rbx + Dsv41Ctx.max_comp2]
    shl rax, 10                     ; max_comp2 * 1024 (bf16[512])
    mov [rsp + 128], rax            ; comp2_kv_bytes
    imul rdx, rax, 3
    add r13, rdx
    mov eax, [rbx + Dsv41Ctx.max_seq]
    shl rax, 10                     ; max_seq * 1024
    mov [rsp + 136], rax            ; comp1_kv_bytes
    add r13, rax

    mov eax, [rbx + Dsv41Ctx.max_comp2]
    shl rax, 8                      ; max_comp2 * 256 (bf16[128])
    mov [rsp + 144], rax            ; idx2_k_bytes
    imul rdx, rax, 3
    add r13, rdx
    mov eax, [rbx + Dsv41Ctx.max_seq]
    shl rax, 8                      ; max_seq * 256
    mov [rsp + 152], rax            ; idx1_k_bytes
    add r13, rax

    add r13, 6 * 2048               ; 3 pend_kv + 3 pend_gate

    ; scores_va: max(max_seq, 16384) * 4
    mov eax, [rbx + Dsv41Ctx.max_seq]
    cmp eax, 16384
    jae .sc_ok
    mov eax, 16384
.sc_ok:
    shl rax, 2
    add rax, ENG_ALIGN_256 - 1
    and rax, -ENG_ALIGN_256
    mov [rsp + 160], rax            ; scores_bytes
    add r13, rax

    ; bmax_va: max(1024, ((max_seq+7)>>3)*4)
    mov eax, [rbx + Dsv41Ctx.max_seq]
    add eax, 7
    shr eax, 3
    shl eax, 2
    cmp eax, 1024
    jae .bm_ok
    mov eax, 1024
.bm_ok:
    add rax, ENG_ALIGN_256 - 1
    and rax, -ENG_ALIGN_256
    mov [rsp + 168], rax            ; bmax_bytes
    add r13, rax

    add r13, 8192 + 2048            ; cand_blocks (8K) + topk_idx (2K)
    add r13, ENG_ALIGN_4K - 1
    and r13, -ENG_ALIGN_4K

    mov esi, KFD_ALLOC_VRAM
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .kv_do_alloc
    mov esi, KFD_ALLOC_GTT_CACHED
.kv_do_alloc:
    mov rdi, r13
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Ctx.kv_arena_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    ; Slice KV arena pointers
    mov [rbx + Dsv41Ctx.win_ring_va], rax
    add rax, 40 * DSV41_WIN_RING_CAP * 1024
    mov rdx, [rsp + 128]
    mov [rbx + Dsv41Ctx.comp_kv_va + 0], rax
    add rax, rdx
    mov [rbx + Dsv41Ctx.comp_kv_va + 8], rax
    add rax, rdx
    mov [rbx + Dsv41Ctx.comp_kv_va + 16], rax
    add rax, rdx
    mov [rbx + Dsv41Ctx.comp_kv_va + 24], rax
    add rax, [rsp + 136]

    mov rdx, [rsp + 144]
    mov [rbx + Dsv41Ctx.idx_k_va + 0], rax
    add rax, rdx
    mov [rbx + Dsv41Ctx.idx_k_va + 8], rax
    add rax, rdx
    mov [rbx + Dsv41Ctx.idx_k_va + 16], rax
    add rax, rdx
    mov [rbx + Dsv41Ctx.idx_k_va + 24], rax
    add rax, [rsp + 152]

    mov [rbx + Dsv41Ctx.pend_kv_va + 0], rax
    add rax, 2048
    mov [rbx + Dsv41Ctx.pend_kv_va + 8], rax
    add rax, 2048
    mov [rbx + Dsv41Ctx.pend_kv_va + 16], rax
    add rax, 2048
    mov [rbx + Dsv41Ctx.pend_gate_va + 0], rax
    add rax, 2048
    mov [rbx + Dsv41Ctx.pend_gate_va + 8], rax
    add rax, 2048
    mov [rbx + Dsv41Ctx.pend_gate_va + 16], rax
    add rax, 2048

    mov [rbx + Dsv41Ctx.scores_va], rax
    add rax, [rsp + 160]
    mov [rbx + Dsv41Ctx.bmax_va], rax
    add rax, [rsp + 168]
    mov [rbx + Dsv41Ctx.cand_blocks_va], rax
    add rax, 8192
    mov [rbx + Dsv41Ctx.topk_idx_va], rax

%ifndef GFX1151
    ; In --pp2 mode: save Card 0 KV ptrs + allocate Card 1 KV arena & shared hop arena
    cmp dword [rbx + Dsv41Ctx.pp2], 0
    je .alloc_act
    mov rax, [rbx + Dsv41Ctx.win_ring_va]
    mov [rbx + Dsv41Ctx.c0_win_ring_va], rax
    mov rax, [rbx + Dsv41Ctx.comp_kv_va + 24]
    mov [rbx + Dsv41Ctx.c0_comp_kv3_va], rax
    mov rax, [rbx + Dsv41Ctx.idx_k_va + 24]
    mov [rbx + Dsv41Ctx.c0_idx_k3_va], rax
    mov rax, [rbx + Dsv41Ctx.scores_va]
    mov [rbx + Dsv41Ctx.c0_scores_va], rax
    mov rax, [rbx + Dsv41Ctx.bmax_va]
    mov [rbx + Dsv41Ctx.c0_bmax_va], rax
    mov rax, [rbx + Dsv41Ctx.cand_blocks_va]
    mov [rbx + Dsv41Ctx.c0_cand_blocks_va], rax
    mov rax, [rbx + Dsv41Ctx.topk_idx_va]
    mov [rbx + Dsv41Ctx.c0_topk_idx_va], rax

    ; Card 1 KV arena: win_ring(20 MiB) + comp_kv3 + idx_k3 + scores + bmax + 10 KiB
    mov r13, 40 * DSV41_WIN_RING_CAP * 1024
    add r13, [rsp + 136]
    add r13, [rsp + 152]
    add r13, [rsp + 160]
    add r13, [rsp + 168]
    add r13, 8192 + 2048 + ENG_ALIGN_4K - 1
    and r13, -ENG_ALIGN_4K
    mov edi, 1
    call kfd_set_device
    mov rdi, r13
    mov esi, KFD_ALLOC_VRAM
    call kfd_alloc
    mov r14, rax
    xor edi, edi
    call kfd_set_device
    test r14, r14
    jz .err_kfd
    mov [rbx + Dsv41Ctx.kv_arena_c1_va], r14
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    mov rax, r14
    mov [rbx + Dsv41Ctx.c1_win_ring_va], rax
    add rax, 40 * DSV41_WIN_RING_CAP * 1024
    mov [rbx + Dsv41Ctx.c1_comp_kv3_va], rax
    add rax, [rsp + 136]
    mov [rbx + Dsv41Ctx.c1_idx_k3_va], rax
    add rax, [rsp + 152]
    mov [rbx + Dsv41Ctx.c1_scores_va], rax
    add rax, [rsp + 160]
    mov [rbx + Dsv41Ctx.c1_bmax_va], rax
    add rax, [rsp + 168]
    mov [rbx + Dsv41Ctx.c1_cand_blocks_va], rax
    add rax, 8192
    mov [rbx + Dsv41Ctx.c1_topk_idx_va], rax

    ; Shared cross-card hop arena (MTYPE_NC cached GTT for full PCIe burst speed!)
    ; Layout: hop_x_hc (10 MiB) + hop_cpre_a (4 KiB) + hop_ds_targets (7.5 MiB)
    ;         + hop_comp_kv3 (max_seq*1024) + hop_idx_k3 (max_seq*256)
    mov r13, (128 * 81920) + 4096 + (128 * 15360 * 4)
    add r13, [rsp + 136]
    add r13, [rsp + 152]
    add r13, ENG_ALIGN_4K - 1
    and r13, -ENG_ALIGN_4K
    mov rdi, r13
    mov esi, (KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC)
    call kfd_alloc_shared
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Ctx.pp2_hop_va], rax
    mov [rbx + Dsv41Ctx.pp2_hop_bytes], r13
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    mov [rbx + Dsv41Ctx.hop_x_hc_va], rax
    add rax, 128 * 81920
    mov [rbx + Dsv41Ctx.hop_cpre_a_va], rax
    add rax, 4096
    mov [rbx + Dsv41Ctx.hop_ds_targets_va], rax
    add rax, 128 * 15360 * 4
    mov [rbx + Dsv41Ctx.hop_comp_kv3_va], rax
    add rax, [rsp + 136]
    mov [rbx + Dsv41Ctx.hop_idx_k3_va], rax
.alloc_act:
%endif

    ; 8. Allocate activation scratch arena (4 MiB, CPU-accessible for debug stats)
    mov r13, 4 * 1024 * 1024
    mov esi, KFD_ALLOC_VRAM_PUBLIC
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .act_do_alloc
    mov esi, KFD_ALLOC_GTT_CACHED
.act_do_alloc:
    mov rdi, r13
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Ctx.act_arena_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    %macro SLICE_ACT 2
        mov [rbx + Dsv41Ctx.%1], rax
        add rax, ((%2) + 255) & ~255
    %endmacro

    SLICE_ACT x_hc_va,          81920   ; f32[4, 5120]
    SLICE_ACT cpre_a_va,        256
    SLICE_ACT cpre_b_va,        256
    SLICE_ACT hc_post_va,       256
    SLICE_ACT hc_comb_va,       256
    SLICE_ACT h_norm_va,        20480   ; f32[5120]
    SLICE_ACT qr_buf_va,        5120    ; f32[1280]
    SLICE_ACT q_buf_va,         131072  ; f32[64, 512]
    SLICE_ACT kv_in_va,         2048    ; f32[512]
    SLICE_ACT comp_kv_in_va,    2048
    SLICE_ACT comp_gate_in_va,  2048
    SLICE_ACT latent_out_va,    2048
    SLICE_ACT idx_q_buf_va,     16384   ; f32[32, 128]
    SLICE_ACT idx_k_in_va,      512     ; f32[128]
    SLICE_ACT idx_w_buf_va,     256     ; f32[32]
    SLICE_ACT attn_out_va,      131072  ; f32[64, 512]
    SLICE_ACT wo_mid_va,        32768   ; f32[8192]
    SLICE_ACT sublayer_out_va,  20480   ; f32[5120]
    SLICE_ACT router_logits_va, 1536    ; f32[384]
    SLICE_ACT moe_mid_va,       55296   ; f32[6, 2304]
    SLICE_ACT shexp_gate_va,    9216    ; f32[2304]
    SLICE_ACT shexp_up_va,      9216    ; f32[2304]
    SLICE_ACT shexp_out_va,     20480   ; f32[5120]
    SLICE_ACT engram_f32_va,    24576   ; f32[6144]
    SLICE_ACT engram_kv_va,     102400  ; f32[25600]
    SLICE_ACT logits_buf_va,    517120  ; f32[129280]
    SLICE_ACT argmax_pval_va,   1024    ; f32[256]
    SLICE_ACT argmax_pidx_va,   1024    ; u32[256]
    SLICE_ACT split_buf_va,     262144  ; f32[8, 5120] + headroom
    SLICE_ACT head_part_val_va, 4096    ; f32[1010]
    SLICE_ACT head_part_idx_va, 4096    ; u32[1010]
    SLICE_ACT head_hot_chunks_va, 256   ; u32[64]
    SLICE_ACT head_vfy_val_va,  256     ; f32[64]
    SLICE_ACT head_vfy_idx_va,  256     ; u32[64]
    SLICE_ACT hc_partials_va,   512     ; f32[25 * 4] parallel hc_pre scratch
    SLICE_ACT csa_split_o_va,   1048576 ; f32[8, 64, 512] Split-K decode CSA partials (1 MiB)
    SLICE_ACT csa_split_md_va,  4096    ; f32[8, 64, 2] Split-K decode CSA (mx, den) (4 KiB)

%ifndef GFX1151
    ; In --pp2 mode, allocate matching 4 MiB decode activation arena on Card 1
    cmp dword [rbx + Dsv41Ctx.pp2], 0
    je .alloc_gtt_hs
    mov edi, 1
    call kfd_set_device
    mov rdi, 4 * 1024 * 1024
    mov esi, KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    mov r14, rax
    xor edi, edi
    call kfd_set_device
    test r14, r14
    jz .err_kfd
    mov [rbx + Dsv41Ctx.act_arena_c1_va], r14
    add qword [rbx + Dsv41Ctx.ctx_gpu_bytes], 4 * 1024 * 1024
.alloc_gtt_hs:
%endif

    ; 9. Allocate coherent GTT handshake arena (564 KiB: 512 KiB karg ring + tables + Engram + pp2 jobs)
    mov r13, 564 * 1024
    mov rdi, rbx
    mov rsi, r13
    mov edx, KFD_ALLOC_GTT_COHERENT
    call eng_alloc_shared
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Ctx.gtt_hs_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    ; Zero handshake arena
    mov rdi, rax
    mov rdx, rax
    xor eax, eax
    mov ecx, (564 * 1024) / 8
    rep stosq
    mov rax, rdx

    SLICE_ACT karg_ring_va,     524288  ; 2048 x 256 B
    SLICE_ACT gate_ptrs_va,     512
    SLICE_ACT up_ptrs_va,       512
    SLICE_ACT dn_ptrs_va,       512
    SLICE_ACT gate_suh_ptrs_va, 512
    SLICE_ACT gate_svh_ptrs_va, 512
    SLICE_ACT up_suh_ptrs_va,   512
    SLICE_ACT up_svh_ptrs_va,   512
    SLICE_ACT dn_suh_ptrs_va,   512
    SLICE_ACT dn_svh_ptrs_va,   512
    SLICE_ACT gate_n_va,        256
    SLICE_ACT up_n_va,          256
    SLICE_ACT dn_n_va,          256
    SLICE_ACT topk_ids_va,      256
    SLICE_ACT topk_w_va,        256
    SLICE_ACT uniq_ids_va,      256
    SLICE_ACT uniq_mask_va,     256
    SLICE_ACT uniq_slots_va,    256
    SLICE_ACT argmax_id_va,     256
    SLICE_ACT argmax_val_va,    256
    SLICE_ACT engram_raw_w_va,  6144
    SLICE_ACT engram_raw_s_va,  256
    SLICE_ACT engram_raw_w1_va, 6144
    SLICE_ACT engram_raw_s1_va, 256
    SLICE_ACT pp2_copy_jobs_va, 512     ; 16 x 32 B WsCopyJob ring for --pp2 hops

    ; 10. Allocate base batched prefill arenas for min(pf_chunk, 64); B > 64 uses lazy wide arena
    mov r14d, [rbx + Dsv41Ctx.pf_chunk]
    cmp r14d, 1
    jbe .build_head_2bit
    cmp r14d, DSV41_MAX_PF_CHUNK
    jbe .pf_base_ok
    mov r14d, DSV41_MAX_PF_CHUNK
.pf_base_ok:

    ; Compute total pf_act_arena_va size = B_cap * 1048576 (1 MiB/tok covers ~945 KiB + align)
    mov r13, r14
    shl r13, 20                     ; B_cap * 1 MiB
    mov esi, KFD_ALLOC_VRAM
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .pf_act_alloc
    mov esi, KFD_ALLOC_GTT_CACHED
.pf_act_alloc:
    mov rdi, r13
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Ctx.pf_act_arena_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    %macro SLICE_PF 2
        mov [rbx + Dsv41Ctx.%1], rax
        mov rcx, r14
        imul rcx, rcx, (%2)
        add rcx, 255
        and rcx, -256
        add rax, rcx
    %endmacro

    SLICE_PF pf_x_hc_va,          81920
    SLICE_PF pf_cpre_a_va,        16
    SLICE_PF pf_cpre_b_va,        16
    SLICE_PF pf_hc_post_va,       16
    SLICE_PF pf_hc_comb_va,       64
    SLICE_PF pf_h_norm_va,        20480
    SLICE_PF pf_xh_fp16_va,       65536
    SLICE_PF pf_qr_buf_va,        5120
    SLICE_PF pf_q_buf_va,         131072
    SLICE_PF pf_kv_in_va,         2048
    SLICE_PF pf_comp_kv_in_va,    2048
    SLICE_PF pf_comp_gate_in_va,  2048
    SLICE_PF pf_latent_out_va,    2048
    SLICE_PF pf_idx_q_buf_va,     16384
    SLICE_PF pf_idx_k_in_va,      512
    SLICE_PF pf_idx_w_buf_va,     128
    SLICE_PF pf_attn_out_va,      131072
    SLICE_PF pf_wo_mid_va,        32768
    SLICE_PF pf_sublayer_out_va,  20480
    SLICE_PF pf_router_logits_va, 1536
    SLICE_PF pf_moe_mid_va,       55296
    SLICE_PF pf_dn_slot_va,       122880
    SLICE_PF pf_shexp_gate_va,    9216
    SLICE_PF pf_shexp_up_va,      9216
    SLICE_PF pf_shexp_out_va,     20480
    SLICE_PF pf_engram_f32_va,    24576
    SLICE_PF pf_engram_kv_va,     102400
    SLICE_PF pf_split_buf_va,     81920
    SLICE_PF pf_topk_idx_va,      2048
    SLICE_PF pf_cand_blocks_va,   8192

    ; Prefill coherent GTT handshake arena: B_cap * 8192 + 65536 (4K aligned, shared if --pp2)
    mov r13, r14
    shl r13, 13                     ; B_cap * 8 KiB
    add r13, 65536
    mov rdi, rbx
    mov rsi, r13
    mov edx, KFD_ALLOC_GTT_COHERENT
    call eng_alloc_shared
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Ctx.pf_gtt_hs_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    mov rdi, rax
    mov rdx, rax
    mov rcx, r13
    shr rcx, 3
    xor eax, eax
    rep stosq
    mov rax, rdx

    SLICE_PF  pf_tok_ids_va,      4
    SLICE_PF  pf_topk_ids_va,     24
    SLICE_PF  pf_topk_w_va,       24
    SLICE_PF  pf_engram_raw_w_va, 6144
    SLICE_PF  pf_engram_raw_s_va, 192
    SLICE_PF  pf_tok_list_va,     24
    SLICE_PF  pf_slot_list_va,    24
    SLICE_ACT pf_gate_ptrs_va,    3072    ; 384 * 8
    SLICE_ACT pf_up_ptrs_va,      3072
    SLICE_ACT pf_dn_ptrs_va,      3072
    SLICE_ACT pf_gate_suh_ptrs_va,3072
    SLICE_ACT pf_gate_svh_ptrs_va,3072
    SLICE_ACT pf_up_suh_ptrs_va,  3072
    SLICE_ACT pf_up_svh_ptrs_va,  3072
    SLICE_ACT pf_dn_suh_ptrs_va,  3072
    SLICE_ACT pf_dn_svh_ptrs_va,  3072
    SLICE_ACT pf_gate_n_va,       1536    ; 384 * 4
    SLICE_ACT pf_up_n_va,         1536
    SLICE_ACT pf_dn_n_va,         1536
    SLICE_ACT pf_uniq_cnt_va,     1536
    SLICE_ACT pf_uniq_off_va,     1536

    ; Host mmap for prefill Engram row IDs: B_cap * (48 + 24) * 4 = B_cap * 288
    mov rax, r14
    imul rax, rax, 288
    add rax, ENG_ALIGN_4K - 1
    and rax, -ENG_ALIGN_4K
    mov [rbx + Dsv41Ctx.pf_engram_rows_sz], rax
    xor edi, edi
    mov rsi, rax
    mov edx, ENG_PROT_READ | ENG_PROT_WRITE
    mov r10d, ENG_MAP_PRIVATE | ENG_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err_mmap
    mov [rbx + Dsv41Ctx.pf_engram_rows], rax

    ; 11. Build 167.7 MiB 2-bit lm_head shadow once at init (unless --no-head-screen)
.build_head_2bit:
    cmp dword [r12 + Dsv41InitCfg.no_head_screen], 0
    jne .init_ok
    mov r14, [rbx + Dsv41Ctx.weights + Dsv41Weights.idx]
    cmp word [r14 + Dsv41PackIndex.globals + Dsv41Globals.lm_head + Dsv41StqLin.rate_n], 96
    jne .init_ok
    cmp qword [r14 + Dsv41PackIndex.globals + Dsv41Globals.lm_head + Dsv41StqLin.trellis_va], 0
    je .init_ok

    mov r13, DSV41_HEAD_W2BIT_BYTES
    mov esi, KFD_ALLOC_VRAM
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .hw2_alloc
    mov esi, KFD_ALLOC_GTT_CACHED
.hw2_alloc:
    mov rdi, r13
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Ctx.head_w2bit_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    call eng_now_ns
    mov r15, rax                    ; t0

    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.head_w2bit_va]
    mov [rax + 0x00], rdx
    mov rdx, [r14 + Dsv41PackIndex.globals + Dsv41Globals.lm_head + Dsv41StqLin.trellis_va]
    mov [rax + 0x08], rdx
    mov rdx, [r14 + Dsv41PackIndex.globals + Dsv41Globals.lm_head + Dsv41StqLin.suh_va]
    mov [rax + 0x10], rdx
    mov rdx, [r14 + Dsv41PackIndex.globals + Dsv41Globals.lm_head + Dsv41StqLin.svh_va]
    mov [rax + 0x18], rdx
    mov dword [rax + 0x20], DSV41_VOCAB
    mov dword [rax + 0x24], DSV41_HIDDEN
    lea r11, [tbl_spec1_w15]
    mov edx, [r11 + ((96 - 16) / 2) * 8 + 0]
    mov [rax + 0x28], edx           ; mult
    mov edx, [r11 + ((96 - 16) / 2) * 8 + 4]
    mov [rax + 0x2C], edx           ; mask
    mov dword [rax + 0x30], STQ_WIN_W15_MASK
    mov dword [rax + 0x34], STQ_TILE_ORDER_PACK

    mov rdi, [rbx + Dsv41Ctx.k_build_head_2bit]
    mov rsi, rax
    mov edx, DSV41_HEAD_CHUNKS * (DSV41_HIDDEN / 128) * 256 ; 1010 * 40 * 256
    mov ecx, 256
    mov r8d, 32768
    mov r9d, 2
    call kfd_enqueue
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    call eng_now_ns
    sub rax, r15
    mov [rbx + Dsv41Ctx.head_build_ns], rax
    mov dword [rbx + Dsv41Ctx.head_screen_active], 1

    ; Print [DSV41-HEAD] 2-bit shadow built: 167.7 MiB in XX.X ms (H=64, 1010 chunks)
    mov r14, rax                    ; ns
    lea rdi, [s_head_built]
    call eng_write_str
    mov rax, r14
    xor edx, edx
    mov rcx, 100000                 ; 0.1 ms units
    div rcx
    xor edx, edx
    mov rcx, 10
    div rcx                         ; rax = whole ms, rdx = tenths
    mov r15, rdx
    mov rdi, rax
    call eng_write_u64
    lea rdi, [s_dbg_dot]
    call eng_write_str
    mov rdi, r15
    call eng_write_u64
    lea rdi, [s_head_ms_end]
    call eng_write_str

    ; 12. Allocate & initialize DSpark 3-stage MTP runtime arena (when resident MTP loaded)
.init_ok:
    cmp dword [r12 + Dsv41InitCfg.no_mtp], 0
    jne .init_ret_ok
    cmp dword [rbx + Dsv41Ctx.weights + Dsv41Weights.mtp_loaded], 0
    je .init_ret_ok
    cmp dword [rbx + Dsv41Ctx.n_layers], DSV41_N_LAYERS
    jne .init_ret_ok

    mov eax, [r12 + Dsv41InitCfg.mtp_max_draft]
    test eax, eax
    jnz .ds_md_chk
    mov eax, DSV41_DSPARK_BLOCK
.ds_md_chk:
    cmp eax, DSV41_DSPARK_BLOCK
    jbe .ds_md_ok
    mov eax, DSV41_DSPARK_BLOCK
.ds_md_ok:
    mov [rbx + Dsv41Ctx.ds_max_draft], eax
    mov eax, [r12 + Dsv41InitCfg.mtp_fixed_r]
    mov [rbx + Dsv41Ctx.ds_fixed_r], eax

    ; Initialize EMA cost priors (ms): Halo unified (52/18/8 ms), R9700 discrete (25/5/3 ms)
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .ds_pri_r97
    mov rax, 0x404A000000000000     ; 52.0
    mov [rbx + Dsv41Ctx.ds_ema_plain_ms], rax
    mov rax, 0x4032000000000000     ; 18.0
    mov [rbx + Dsv41Ctx.ds_ema_step_ms], rax
    mov rax, 0x4020000000000000     ; 8.0
    mov [rbx + Dsv41Ctx.ds_ema_draft_ms], rax
    jmp .ds_alloc_arena
.ds_pri_r97:
    mov rax, 0x4039000000000000     ; 25.0
    mov [rbx + Dsv41Ctx.ds_ema_plain_ms], rax
    mov rax, 0x4014000000000000     ; 5.0
    mov [rbx + Dsv41Ctx.ds_ema_step_ms], rax
    mov rax, 0x4008000000000000     ; 3.0
    mov [rbx + Dsv41Ctx.ds_ema_draft_ms], rax

.ds_alloc_arena:
    ; Allocate 16 MiB DSpark device/cached arena (rings + norms + draft/verify scratch)
    mov r13, 16 * 1024 * 1024
    mov esi, KFD_ALLOC_VRAM_PUBLIC
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .ds_a_go
    mov esi, KFD_ALLOC_GTT_CACHED
.ds_a_go:
    mov rdi, r13
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Ctx.ds_arena_va], rax
    mov [rbx + Dsv41Ctx.ds_arena_bytes], r13
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    ; Slice DSpark arena (256B aligned)
    mov [rbx + Dsv41Ctx.ds_win_ring_va + 0], rax
    add rax, DSV41_WIN_RING_CAP * 1024
    mov [rbx + Dsv41Ctx.ds_win_ring_va + 8], rax
    add rax, DSV41_WIN_RING_CAP * 1024
    mov [rbx + Dsv41Ctx.ds_win_ring_va + 16], rax
    add rax, DSV41_WIN_RING_CAP * 1024

    SLICE_ACT ds_q_norm_f32_va,         3 * 5120
    SLICE_ACT ds_kv_norm_f32_va,        3 * 2048
    SLICE_ACT ds_main_norm_f32_va,      20480
    SLICE_ACT ds_final_norm_f32_va,     20480
    SLICE_ACT ds_conf_f32_va,           5376 * 4

    SLICE_ACT ds_targets_va,            8 * 15360 * 4
    SLICE_ACT ds_main_x_va,             8 * 5120 * 4
    SLICE_ACT ds_blk_kv_va,             8 * 1024
    SLICE_ACT ds_hout_va,               8 * 5120 * 4
    SLICE_ACT ds_logits_va,             5 * DSV41_VOCAB * 4
    SLICE_ACT ds_mk_pval_va,            4096
    SLICE_ACT ds_mk_pidx_va,            4096

    mov [rbx + Dsv41Ctx.ds_vfy_comp_kv_va + 0], rax
    add rax, 8 * 2048
    mov [rbx + Dsv41Ctx.ds_vfy_comp_kv_va + 8], rax
    add rax, 8 * 2048
    mov [rbx + Dsv41Ctx.ds_vfy_comp_kv_va + 16], rax
    add rax, 8 * 2048
    mov [rbx + Dsv41Ctx.ds_vfy_comp_gate_va + 0], rax
    add rax, 8 * 2048
    mov [rbx + Dsv41Ctx.ds_vfy_comp_gate_va + 8], rax
    add rax, 8 * 2048
    mov [rbx + Dsv41Ctx.ds_vfy_comp_gate_va + 16], rax
    add rax, 8 * 2048

    SLICE_ACT ds_vfy_x_hc_va,           8 * 81920
    SLICE_ACT ds_vfy_cpre_a_va,         8 * 16
    SLICE_ACT ds_vfy_cpre_b_va,         8 * 16
    SLICE_ACT ds_vfy_hc_post_va,        8 * 16
    SLICE_ACT ds_vfy_hc_comb_va,        8 * 64
    SLICE_ACT ds_vfy_h_norm_va,         8 * 20480
    SLICE_ACT ds_vfy_qr_buf_va,         8 * 5120
    SLICE_ACT ds_vfy_q_buf_va,          8 * 131072
    SLICE_ACT ds_vfy_kv_in_va,          8 * 2048
    SLICE_ACT ds_vfy_comp_kv_in_va,     8 * 2048
    SLICE_ACT ds_vfy_comp_gate_in_va,   8 * 2048
    SLICE_ACT ds_vfy_latent_out_va,     8 * 2048
    SLICE_ACT ds_vfy_idx_q_buf_va,      8 * 16384
    SLICE_ACT ds_vfy_idx_k_in_va,       8 * 512
    SLICE_ACT ds_vfy_idx_w_buf_va,      8 * 128
    SLICE_ACT ds_vfy_attn_out_va,       8 * 131072
    SLICE_ACT ds_vfy_wo_mid_va,         8 * 32768
    SLICE_ACT ds_vfy_sublayer_out_va,   8 * 20480
    SLICE_ACT ds_vfy_router_logits_va,  8 * 1536
    SLICE_ACT ds_vfy_moe_mid_va,        8 * 55296
    SLICE_ACT ds_vfy_shexp_gate_va,     8 * 9216
    SLICE_ACT ds_vfy_shexp_up_va,       8 * 9216
    SLICE_ACT ds_vfy_shexp_out_va,      8 * 20480
    SLICE_ACT ds_vfy_engram_f32_va,     8 * 24576
    SLICE_ACT ds_vfy_engram_kv_va,      8 * 102400
    SLICE_ACT ds_vfy_split_buf_va,      8 * 8 * 32768
    SLICE_ACT ds_vfy_topk_idx_va,       8 * 2048
    SLICE_ACT ds_vfy_cand_blocks_va,    8 * 8192
    SLICE_ACT ds_vfy_head_pval_va,      8 * 1010 * 4
    SLICE_ACT ds_vfy_head_pidx_va,      8 * 1010 * 4
    SLICE_ACT ds_vfy_head_hot_va,       8 * 64 * 4
    SLICE_ACT ds_vfy_head_vval_va,      8 * 64 * 4
    SLICE_ACT ds_vfy_head_vidx_va,      8 * 64 * 4

%ifndef GFX1151
    ; In --pp2 mode, allocate matching 16 MiB DSpark verify arena on Card 1
    cmp dword [rbx + Dsv41Ctx.pp2], 0
    je .ds_alloc_gtt
    mov edi, 1
    call kfd_set_device
    mov rdi, 16 * 1024 * 1024
    mov esi, KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    mov r14, rax
    xor edi, edi
    call kfd_set_device
    test r14, r14
    jz .err_kfd
    mov [rbx + Dsv41Ctx.ds_arena_c1_va], r14
    add qword [rbx + Dsv41Ctx.ctx_gpu_bytes], 16 * 1024 * 1024
.ds_alloc_gtt:
%endif

    ; Allocate 128 KiB coherent GTT handshake for DSpark draft/verify (shared if --pp2)
    mov r13, 128 * 1024
    mov rdi, rbx
    mov rsi, r13
    mov edx, KFD_ALLOC_GTT_COHERENT
    call eng_alloc_shared
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Ctx.ds_gtt_hs_va], rax
    add [rbx + Dsv41Ctx.ctx_gpu_bytes], r13

    mov rdi, rax
    mov rdx, rax
    xor eax, eax
    mov ecx, (128 * 1024) / 8
    rep stosq
    mov rax, rdx

    SLICE_ACT ds_tok_ids_va,            256
    SLICE_ACT ds_prev_tok_va,           256
    SLICE_ACT ds_picks_va,              256
    SLICE_ACT ds_conf_out_va,           256
    SLICE_ACT ds_topk_ids_va,           256
    SLICE_ACT ds_topk_w_va,             256
    SLICE_ACT ds_engram_raw_w_va,       8 * 6144
    SLICE_ACT ds_engram_raw_s_va,       8 * 192
    SLICE_ACT ds_engram_raw_w1_va,      8 * 6144
    SLICE_ACT ds_engram_raw_s1_va,      8 * 192

    ; Widen DSpark F32 norms & confidence head weights
    mov r14, [rbx + Dsv41Ctx.weights + Dsv41Weights.idx]
    xor r15d, r15d
.ds_wn_lp:
    cmp r15d, DSV41_N_MTP
    jae .ds_wn_head
    mov rax, r15
    imul rax, rax, Dsv41Layer_size
    lea r13, [r14 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.stages + rax]

    mov rax, r15
    imul rax, rax, 5120
    add rax, [rbx + Dsv41Ctx.ds_q_norm_f32_va]
    mov rdi, rax
    lea rsi, [r13 + Dsv41Layer.q_norm]
    mov edx, DSV41_Q_LORA
    call eng_widen_dense_f32

    mov rax, r15
    shl rax, 11
    add rax, [rbx + Dsv41Ctx.ds_kv_norm_f32_va]
    mov rdi, rax
    lea rsi, [r13 + Dsv41Layer.kv_norm]
    mov edx, DSV41_HEAD_DIM
    call eng_widen_dense_f32

    inc r15d
    jmp .ds_wn_lp

.ds_wn_head:
    mov rdi, [rbx + Dsv41Ctx.ds_main_norm_f32_va]
    lea rsi, [r14 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.main_norm]
    mov edx, DSV41_HIDDEN
    call eng_widen_dense_f32

    mov rdi, [rbx + Dsv41Ctx.ds_final_norm_f32_va]
    lea rsi, [r14 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.final_norm]
    mov edx, DSV41_HIDDEN
    call eng_widen_dense_f32

    mov rdi, [rbx + Dsv41Ctx.ds_conf_f32_va]
    lea rsi, [r14 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.conf_proj]
    mov edx, DSV41_HIDDEN + DSV41_DSPARK_MARKOV_RANK
    call eng_widen_dense_f32

    mov dword [rbx + Dsv41Ctx.ds_active], 1

.init_ret_ok:
    xor eax, eax
    jmp .ret

.err_param:
    mov eax, DSV41_ENG_ERR_PARAM
    jmp .ret
.err_kfd:
    mov r15d, DSV41_ENG_ERR_KFD
    jmp .fail_clean
.err_copy:
    mov r15d, DSV41_ENG_ERR_COPY
    jmp .fail_clean
.err_weights:
    mov r15d, DSV41_ENG_ERR_WEIGHTS
    jmp .fail_clean
.err_mmap:
    mov r15d, DSV41_ENG_ERR_MMAP
    jmp .fail_clean
.err_engram:
    mov r15d, DSV41_ENG_ERR_ENGRAM
.fail_clean:
    mov [rbx + Dsv41Ctx.last_err], r15d
    mov rdi, rbx
    call dsv41_ctx_fini
    mov eax, r15d
.ret:
    add rsp, 184
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; void dsv41_ctx_fini(Dsv41Ctx *ctx [rdi])
; ============================================================================
dsv41_ctx_fini:
    push rbx
    mov rbx, rdi
    test rbx, rbx
    jz .done

    ; Release any leftover pinned experts
    cmp dword [rbx + Dsv41Ctx.has_prev_pins], 0
    je .un_pf_pins
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.prev_rec_ids]
    mov edx, DSV41_TOP_K
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.has_prev_pins], 0

.un_pf_pins:
    mov edx, [rbx + Dsv41Ctx.pf_prev_pin_cnt]
    test edx, edx
    jz .un_ds_pins
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.pf_prev_rec_ids]
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.pf_prev_pin_cnt], 0

.un_ds_pins:
    mov edx, [rbx + Dsv41Ctx.ds_vfy_prev_pin_cnt]
    test edx, edx
    jz .un_w
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.ds_vfy_prev_pins]
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.ds_vfy_prev_pin_cnt], 0

.un_w:
    lea rdi, [rbx + Dsv41Ctx.weights]
    call dsv41_weights_unload

%ifndef GFX1151
    mov rdi, rbx
    xor esi, esi
    call eng_pp2_set_dev
    cmp dword [rbx + Dsv41Ctx.kfd_copy_c1_active], 0
    je .un_c0_copy
    lea rdi, [rbx + Dsv41Ctx.kfd_copy_c1]
    call ws_kfd_copy_fini
    mov dword [rbx + Dsv41Ctx.kfd_copy_c1_active], 0
.un_c0_copy:
    cmp dword [rbx + Dsv41Ctx.kfd_copy_active], 0
    je .un_maps
    lea rdi, [rbx + Dsv41Ctx.kfd_copy]
    call ws_kfd_copy_fini
    mov dword [rbx + Dsv41Ctx.kfd_copy_active], 0
%endif

.un_maps:
    mov rdi, [rbx + Dsv41Ctx.token_map]
    test rdi, rdi
    jz .un_hist
    mov rsi, [rbx + Dsv41Ctx.token_map_sz]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + Dsv41Ctx.token_map], 0
.un_hist:
    mov rdi, [rbx + Dsv41Ctx.hist_buf]
    test rdi, rdi
    jz .un_eg
    mov rsi, [rbx + Dsv41Ctx.hist_buf_sz]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + Dsv41Ctx.hist_buf], 0
.un_eg:
    mov rdi, [rbx + Dsv41Ctx.expert_grp_tbl]
    test rdi, rdi
    jz .un_pfer
    mov rsi, [rbx + Dsv41Ctx.expert_grp_sz]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + Dsv41Ctx.expert_grp_tbl], 0
.un_pfer:
    mov rdi, [rbx + Dsv41Ctx.pf_engram_rows]
    test rdi, rdi
    jz .done
    mov rsi, [rbx + Dsv41Ctx.pf_engram_rows_sz]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + Dsv41Ctx.pf_engram_rows], 0
.done:
    pop rbx
    ret

; ============================================================================
; i32 dsv41_step_token(Dsv41Ctx *ctx [rdi], u32 tok_id [esi],
;                      u32 pos [edx], u32 want_logits [ecx])
; Executes one full 40-layer DeepSeek-V4.1-Flash token step.
; Returns next greedy token ID (>= 0) when want_logits != 0, 0 when
; want_logits == 0, or negative error code on failure.
; ============================================================================
dsv41_step_token:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 168
    ; Stack locals (168 B, aligned: 6 pushes = 48B + 8B ret + 168B = 224B = 14*16B):
    ;   [rsp + 0x00]: u32 tok_id
    ;   [rsp + 0x04]: u32 pos
    ;   [rsp + 0x08]: u32 want_logits
    ;   [rsp + 0x0C]: u32 comp_tok_id (for Engram hash)
    ;   [rsp + 0x10]: u32 cur_si (0..3 or -1)
    ;   [rsp + 0x14]: u32 seen (compressed count)
    ;   [rsp + 0x18]: u32 n_emit (0 or 1)
    ;   [rsp + 0x1C]: u32 cur_ratio (0, 1, 2)
    ;   [rsp + 0x20]: u64 live_vas[6] (48 B: +0x20..+0x4F)
    ;   [rsp + 0x50]: u32 rec_ids[6]  (24 B: +0x50..+0x67)
    ;   [rsp + 0x68]: u64 freqs_va
    ;   [rsp + 0x70]: u64 pack_idx_ptr
    ;   [rsp + 0x78]: u32 n_blocks (L20)
    ;   [rsp + 0x7C]: u32 use_cand (L20)
    ;   [rsp + 0x80]: u64 ssd_reads_before
    ;   [rsp + 0x88]: u32 moe_gu_barrier (1 or 3)
    ;   [rsp + 0x8C]: u32 _pad_st

    mov rbx, rdi                    ; ctx
    mov [rsp + 0x00], esi           ; tok_id
    mov [rsp + 0x04], edx           ; pos
    mov [rsp + 0x08], ecx           ; want_logits

    cmp edx, [rbx + Dsv41Ctx.max_seq]
    jae .err_seq

    cmp dword [g_dsv41_prof + Dsv41Prof.enabled], 0
    je .prof_dec_init_skip
    inc qword [g_dsv41_prof + Dsv41Prof.dec_steps]
    call dsv41_prof_begin_fn
.prof_dec_init_skip:

    mov rax, [rbx + Dsv41Ctx.weights + Dsv41Weights.idx]
    mov [rsp + 0x70], rax
    mov dword [rbx + Dsv41Ctx.cand_active], 0
    mov dword [rbx + Dsv41Ctx.engram_async_mask], 0

    ; 1. Compute Engram 4-gram row hashes on host + submit async io_uring reads
    ;    for BOTH L1 and L14 before L0 so SSD latency hides behind L0..L13!
    cmp dword [rbx + Dsv41Ctx.engram_active_mask], 0
    je .embed_stage

    mov eax, [rsp + 0x00]           ; tok_id
    mov rdx, [rbx + Dsv41Ctx.token_map]
    cmp eax, DSV41_VOCAB
    jb .tm_ok
    mov eax, DSV41_ENGRAM_PAD_ID
.tm_ok:
    mov eax, [rdx + rax*4]
    mov [rsp + 0x0C], eax           ; comp_tok_id

    lea rdi, [rbx + Dsv41Ctx.engram_hash]
    mov rsi, [rbx + Dsv41Ctx.hist_buf]
    mov edx, [rsp + 0x04]           ; hist_len = pos
    lea rcx, [rsp + 0x0C]           ; &comp_tok_id
    mov r8d, 1                      ; ids_len = 1
    lea r9, [rbx + Dsv41Ctx.engram_row_ids]
    call engram_hash_rows

    ; Append comp_tok_id to hist_buf[pos]
    mov rdx, [rbx + Dsv41Ctx.hist_buf]
    mov eax, [rsp + 0x04]
    mov ecx, [rsp + 0x0C]
    mov [rdx + rax*4], ecx

    ; Submit non-blocking async io_uring read for L1 (module 0)
    test dword [rbx + Dsv41Ctx.engram_active_mask], 1
    jz .eng_sub_m1
    cmp dword [rbx + Dsv41Ctx.n_layers], DSV41_ENGRAM_LAYER_0
    jbe .eng_sub_m1
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab0]
    lea rsi, [rbx + Dsv41Ctx.engram_row_ids]
    mov edx, DSV41_ENGRAM_COLS
    mov rcx, [rbx + Dsv41Ctx.engram_raw_w_va]
    mov r8,  [rbx + Dsv41Ctx.engram_raw_s_va]
    call engram_table_submit_async
    test eax, eax
    js .eng_sub_m1
    or dword [rbx + Dsv41Ctx.engram_async_mask], 1

.eng_sub_m1:
    ; Submit non-blocking async io_uring read for L14 (module 1)
    test dword [rbx + Dsv41Ctx.engram_active_mask], 2
    jz .embed_stage
    cmp dword [rbx + Dsv41Ctx.n_layers], DSV41_ENGRAM_LAYER_1
    jbe .embed_stage
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab1]
    lea rsi, [rbx + Dsv41Ctx.engram_row_ids + 24 * 4]
    mov edx, DSV41_ENGRAM_COLS
    mov rcx, [rbx + Dsv41Ctx.engram_raw_w1_va]
    mov r8,  [rbx + Dsv41Ctx.engram_raw_s1_va]
    call engram_table_submit_async
    test eax, eax
    js .embed_stage
    or dword [rbx + Dsv41Ctx.engram_async_mask], 2

    ; 2. Embed token -> x_hc[4, 5120] + cpre_a = {1, 0, 0, 0}
.embed_stage:
    DEC_PROF_ACC_NOSYNC PROF_DEC_ENGRAM_IO
    mov rdi, rbx
    call eng_alloc_karg             ; rax = karg*
    mov r12, [rsp + 0x70]           ; Dsv41PackIndex*

    mov rdx, [rbx + Dsv41Ctx.x_hc_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.cpre_a_va]
    mov [rax + 0x08], rdx
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.embed_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.embed_scales + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [r12 + Dsv41PackIndex.globals + Dsv41Globals.embed_biases + Dsv41DenseRef.gpu_va]
    mov [rax + 0x20], rdx
    mov qword [rax + 0x28], 0       ; use immediate tok_id
    mov edx, [rsp + 0x00]
    mov [rax + 0x30], edx
    mov dword [rax + 0x34], DSV41_HIDDEN

    mov rdi, [rbx + Dsv41Ctx.k_embed]
    mov rsi, rax
    mov edx, 640                    ; ((5120/8 + 63)/64)*64
    mov ecx, 64
    xor r8d, r8d
    mov r9d, 1                      ; agent BAR (startup flush_next=1 handles initial SYS)
    call kfd_enqueue
    DEC_PROF_ACC_SYNC PROF_DEC_EMBED

    ; ========================================================================
    ; 3. Main layer loop: r14d = L (0..n_layers-1), r15 = &idx->layers[L]
    ; ========================================================================
    xor r14d, r14d
.layer_lp:
    cmp r14d, [rbx + Dsv41Ctx.n_layers]
    jae .final_head

%ifndef GFX1151
    ; --pp2 cross-card hop at split_layer (Card 0 -> shared GTT -> Card 1)
    cmp dword [rbx + Dsv41Ctx.pp2], 0
    je .pp2_l20_done
    cmp r14d, [rbx + Dsv41Ctx.split_layer]
    jne .pp2_l20_done
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.x_hc_va]
    mov rdx, [rbx + Dsv41Ctx.hop_x_hc_va]
    mov rcx, 81920
    mov r8d, 1
    call eng_pp2_copy
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.cpre_a_va]
    mov rdx, [rbx + Dsv41Ctx.hop_cpre_a_va]
    mov rcx, 16
    xor r8d, r8d
    call eng_pp2_copy
    ; When split_layer > 20, L20 ran on Card 0 and wrote comp_kv[3][pos] & idx_k[3][pos];
    ; mirror this 1 row (1024 B + 256 B) to Card 1 so L[split..39] see the latest token!
    cmp dword [rbx + Dsv41Ctx.split_layer], DSV41_CED_SPLIT_LAYER
    jbe .pp2_tok_sync0
    mov eax, [rsp + 0x04]           ; pos
    shl rax, 10
    mov rsi, [rbx + Dsv41Ctx.comp_kv_va + 3*8]
    add rsi, rax
    mov rdi, rbx
    mov rdx, [rbx + Dsv41Ctx.hop_comp_kv3_va]
    mov rcx, 1024
    xor r8d, r8d
    call eng_pp2_copy
    mov eax, [rsp + 0x04]
    shl rax, 8
    mov rsi, [rbx + Dsv41Ctx.idx_k_va + 3*8]
    add rsi, rax
    mov rdi, rbx
    mov rdx, [rbx + Dsv41Ctx.hop_idx_k3_va]
    mov rcx, 256
    xor r8d, r8d
    call eng_pp2_copy
.pp2_tok_sync0:
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    cmp dword [rbx + Dsv41Ctx.has_prev_pins], 0
    je .pp2_sw_c1
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.prev_rec_ids]
    mov edx, DSV41_TOP_K
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.has_prev_pins], 0
.pp2_sw_c1:
    mov rdi, rbx
    mov esi, 1
    call eng_pp2_set_dev
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_x_hc_va]
    mov rdx, [rbx + Dsv41Ctx.x_hc_va]
    mov rcx, 81920
    mov r8d, 3                      ; GL2_ONLY INV so Card 1 reads fresh hop data
    call eng_pp2_copy
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_cpre_a_va]
    mov rdx, [rbx + Dsv41Ctx.cpre_a_va]
    mov rcx, 16
    xor r8d, r8d
    call eng_pp2_copy
    cmp dword [rbx + Dsv41Ctx.split_layer], DSV41_CED_SPLIT_LAYER
    jbe .pp2_l20_done
    mov eax, [rsp + 0x04]           ; pos
    shl rax, 10
    mov rdx, [rbx + Dsv41Ctx.comp_kv_va + 3*8]
    add rdx, rax
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_comp_kv3_va]
    mov rcx, 1024
    xor r8d, r8d
    call eng_pp2_copy
    mov eax, [rsp + 0x04]
    shl rax, 8
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + 3*8]
    add rdx, rax
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_idx_k3_va]
    mov rcx, 256
    xor r8d, r8d
    call eng_pp2_copy
.pp2_l20_done:
%endif

    mov rax, r14
    imul rax, rax, Dsv41Layer_size
    mov r12, [rsp + 0x70]
    lea r15, [r12 + Dsv41PackIndex.layers + rax]

    ; Determine latest KV source index si (-1, 0, 1, 2, 3) and RoPE freq table
    mov dword [rsp + 0x10], -1
    mov dword [rsp + 0x1C], 0
    mov rax, [rbx + Dsv41Ctx.freqs_plain_va]
    mov [rsp + 0x68], rax
    cmp r14d, 2
    jb .si_done
    mov rax, [rbx + Dsv41Ctx.freqs_yarn_va]
    mov [rsp + 0x68], rax
    mov eax, [r15 + Dsv41Layer.compress_ratio]
    mov [rsp + 0x1C], eax
    cmp r14d, 8
    jb .si0
    cmp r14d, 14
    jb .si1
    cmp r14d, 20
    jb .si2
    mov dword [rsp + 0x10], 3
    jmp .si_done
.si0:
    mov dword [rsp + 0x10], 0
    jmp .si_done
.si1:
    mov dword [rsp + 0x10], 1
    jmp .si_done
.si2:
    mov dword [rsp + 0x10], 2
.si_done:

    ; Compute seen = (pos + 1) / ratio and n_emit (for KV sources)
    mov dword [rsp + 0x14], 0       ; seen
    mov dword [rsp + 0x18], 0       ; n_emit
    mov ecx, [rsp + 0x1C]
    test ecx, ecx
    jz .engram_check
    mov eax, [rsp + 0x04]           ; pos
    inc eax                         ; pos + 1
    cmp ecx, 2
    jne .seen_r1
    shr eax, 1                      ; (pos + 1) / 2
.seen_r1:
    mov [rsp + 0x14], eax
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .engram_check
    mov edx, [rsp + 0x04]           ; pos
    cmp ecx, 2
    jne .emit_r1
    shr edx, 1                      ; pos / 2
.emit_r1:
    sub eax, edx                    ; (pos+1)/r - pos/r (0 or 1)
    mov [rsp + 0x18], eax

    ; ------------------------------------------------------------------------
    ; 3a. Engram Injection (runs BEFORE hc_pre on L == 1 and L == 14)
    ; ------------------------------------------------------------------------
.engram_check:
    cmp r14d, DSV41_ENGRAM_LAYER_0
    je .eng_m0
    cmp r14d, DSV41_ENGRAM_LAYER_1
    je .eng_m1
    jmp .attn_hc_pre

.eng_m0:
    test dword [rbx + Dsv41Ctx.engram_async_mask], 1
    jz .attn_hc_pre
    and dword [rbx + Dsv41Ctx.engram_async_mask], ~1
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab0]
    mov r12, [rbx + Dsv41Ctx.engram_raw_w_va]
    mov r13, [rbx + Dsv41Ctx.engram_raw_s_va]
    jmp .eng_run
.eng_m1:
    test dword [rbx + Dsv41Ctx.engram_async_mask], 2
    jz .attn_hc_pre
    and dword [rbx + Dsv41Ctx.engram_async_mask], ~2
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab1]
    mov r12, [rbx + Dsv41Ctx.engram_raw_w1_va]
    mov r13, [rbx + Dsv41Ctx.engram_raw_s1_va]

.eng_run:
    ; Reap already-in-flight async io_uring Engram read (submitted before L0!)
    mov [rsp + 0x90], rdi
    call kfd_kick
    mov rdi, [rsp + 0x90]
    call engram_table_reap_async
    test eax, eax
    js .attn_hc_pre                 ; fail-open on read error
    sfence
    DEC_PROF_ACC_NOSYNC PROF_DEC_ENGRAM_IO

    ; k_dsv41_engram_dequant_mxfp8(6144 elems)
    ; engram_raw_w/s live in KFD_ALLOC_GTT_COHERENT (uncached in GL2) -> barrier=1!
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.engram_f32_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], r12
    mov [rax + 0x10], r13
    mov dword [rax + 0x18], 6144
    mov rdi, [rbx + Dsv41Ctx.k_engram_deq]
    mov rsi, rax
    mov edx, 1536                   ; ((6144/4 + 255)/256)*256
    mov ecx, 256
    xor r8d, r8d
    mov r9d, 1                      ; agent BAR (GLV/GLK/GL1 inv; uncached GTT)
    call kfd_enqueue

    ; engram_wkv: SPEC1 (6144 -> 25600, sk=1)
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.engram_wkv]
    mov rdx, [rbx + Dsv41Ctx.engram_f32_va]
    mov rcx, [rbx + Dsv41Ctx.engram_kv_va]
    mov r8d, 1
    mov r9d, 1
    call eng_spec1_gemv_sk

    ; k_dsv41_engram_apply (in-place on x_hc[4, 5120])
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.engram_kv_va]
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41Layer.engram_q_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [r15 + Dsv41Layer.engram_k_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x20], rdx
    mov dword [rax + 0x28], DSV41_HIDDEN
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.engram_q_weight + Dsv41DenseRef.dtype], DSV41_DT_BF16
    jne .eng_fl_ok
    mov edx, 1                      ; engram_apply: bit0=1 means BF16
.eng_fl_ok:
    mov [rax + 0x2C], edx
    mov dword [rax + 0x30], DSV41_RMS_EPS_F32
    mov rdi, [rbx + Dsv41Ctx.k_engram_apply]
    mov rsi, rax
    mov edx, 1024                   ; 4 * 256
    mov ecx, 256
    mov r8d, 128
    mov r9d, 1
    call kfd_enqueue
    DEC_PROF_ACC_SYNC PROF_DEC_ENGRAM_GPU

    ; ------------------------------------------------------------------------
    ; 3b. DSpark target capture (L in {37, 38, 39}) + mHC Pre-Attn
    ; ------------------------------------------------------------------------
.attn_hc_pre:
    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .attn_hc_pre_go
    cmp r14d, 37
    jb .attn_hc_pre_go
    cmp r14d, 39
    ja .attn_hc_pre_go
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.ds_targets_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.x_hc_va]
    mov [rax + 0x08], rdx
    mov dword [rax + 0x40], 1               ; B = 1
    mov dword [rax + 0x44], DSV41_HIDDEN    ; D = 5120
    lea edx, [r14d - 37]
    mov [rax + 0x48], edx                   ; slot = 0, 1, or 2
    mov dword [rax + 0x50], 0               ; mode = 0 (target mean)
    mov rdi, [rbx + Dsv41Ctx.k_dspark_glue]
    mov rsi, rax
    mov edx, 5 * 256
    mov ecx, 256
    mov r8d, 256
    mov r9d, 1
    call kfd_enqueue

.attn_hc_pre_go:
    mov rdi, rbx
    mov rsi, r15
    xor edx, edx                    ; is_ffn = 0 (Pre-Attn)
    call eng_hc_pre_parallel

    ; ------------------------------------------------------------------------
    ; 3c. Attention Projections: wq_a, wkv, [comp_wkv], [comp_wgate]
    ;     Overlapped in disjoint split_buf_va slices (0x00000, 0x10000, 0x14000, 0x18000)
    ; ------------------------------------------------------------------------
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_a]
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.qr_buf_va]
    mov r8d, 1
    mov r9d, (0x00 << 16) | 8       ; off=0 KiB, sk=8
    call eng_spec1_gemv_s1

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wkv]
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.kv_in_va]
    xor r8d, r8d                    ; barrier=0 (concurrent with wq_a)
    mov r9d, (0x10 << 16) | 8       ; off=64 KiB, sk=8
    call eng_spec1_gemv_s1

    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .attn_proj_red

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wkv]
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.comp_kv_in_va]
    xor r8d, r8d                    ; barrier=0
    mov r9d, (0x14 << 16) | 8       ; off=80 KiB, sk=8
    call eng_spec1_gemv_s1

    cmp dword [rsp + 0x1C], 2
    jne .attn_proj_red
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wgate]
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.comp_gate_in_va]
    xor r8d, r8d                    ; barrier=0
    mov r9d, (0x18 << 16) | 8       ; off=96 KiB, sk=8
    call eng_spec1_gemv_s1

.attn_proj_red:
    ; Stage 2 reduces: single barrier=1 on first, barrier=0 on rest
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_a]
    mov rdx, [rbx + Dsv41Ctx.qr_buf_va]
    mov ecx, 1
    mov r8d, (0x00 << 16) | 8
    call eng_spec1_reduce_s2

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wkv]
    mov rdx, [rbx + Dsv41Ctx.kv_in_va]
    xor ecx, ecx
    mov r8d, (0x10 << 16) | 8
    call eng_spec1_reduce_s2

    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .q_lora_norm

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wkv]
    mov rdx, [rbx + Dsv41Ctx.comp_kv_in_va]
    xor ecx, ecx
    mov r8d, (0x14 << 16) | 8
    call eng_spec1_reduce_s2

    cmp dword [rsp + 0x1C], 2
    jne .q_lora_norm
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.comp_wgate]
    mov rdx, [rbx + Dsv41Ctx.comp_gate_in_va]
    xor ecx, ecx
    mov r8d, (0x18 << 16) | 8
    call eng_spec1_reduce_s2

    ; q_lora RMSNorm (k_dsv41_qk_rope_kv_store Mode 2, in-place on qr_buf)
.q_lora_norm:
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.qr_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rcx, r14
    imul rcx, rcx, 5120             ; L * 1280 * 4
    add rcx, [rbx + Dsv41Ctx.q_norm_f32_va]
    mov [rax + 0x18], rcx
    mov edx, [rsp + 0x04]
    mov [rax + 0x68], edx           ; pos0
    mov dword [rax + 0x6C], 1       ; n_tok
    mov dword [rax + 0x78], 2       ; mode = 2
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32

    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    ; wq_b: SPEC1 (1280 -> 32768, sk=1 -> 256 WGs)
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wq_b]
    mov rdx, [rbx + Dsv41Ctx.qr_buf_va]
    mov rcx, [rbx + Dsv41Ctx.q_buf_va]
    mov r8d, 1
    mov r9d, 1
    call eng_spec1_gemv_sk

    ; k_dsv41_qk_rope_kv_store Mode 0: Q tail-RoPE + KV ring + optional compress
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.q_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.kv_in_va]
    mov [rax + 0x10], rdx
    mov rcx, r14
    shl rcx, 11                     ; L * 512 * 4
    add rcx, [rbx + Dsv41Ctx.kv_norm_f32_va]
    mov [rax + 0x18], rcx
    mov rcx, r14
    shl rcx, 19                     ; L * 512 * 1024 (512 KiB per layer)
    add rcx, [rbx + Dsv41Ctx.win_ring_va]
    mov [rax + 0x20], rcx
    mov rdx, [rsp + 0x68]           ; freqs_va
    mov [rax + 0x28], rdx

    mov edx, [rsp + 0x04]
    mov [rax + 0x68], edx           ; pos0
    mov dword [rax + 0x6C], 1       ; n_tok
    mov dword [rax + 0x70], DSV41_WIN_RING_CAP
    mov dword [rax + 0x74], 0       ; default compress_ratio = 0
    mov dword [rax + 0x78], 0       ; mode = 0
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32

    mov r12d, 65 * 256              ; default grid_x (non-KV-source)
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_KV_SOURCE
    jz .m0_disp

    ; Populate KV-source compressor kernarg fields
    mov r12d, 66 * 256
    mov ecx, [rsp + 0x1C]
    mov [rax + 0x74], ecx           ; compress_ratio (1 or 2)
    mov rdx, [rbx + Dsv41Ctx.comp_kv_in_va]
    mov [rax + 0x30], rdx
    mov rdx, [rbx + Dsv41Ctx.latent_out_va]
    mov [rax + 0x58], rdx
    mov ecx, [rsp + 0x10]           ; si (0..3)
    mov rdx, rcx
    shl rdx, 11                     ; si * 2048
    add rdx, [rbx + Dsv41Ctx.comp_norm_f32_va]
    mov [rax + 0x40], rdx
    mov rdx, [rbx + Dsv41Ctx.comp_kv_va + rcx*8]
    mov [rax + 0x60], rdx
    cmp dword [rsp + 0x1C], 2
    jne .m0_disp
    mov rdx, [rbx + Dsv41Ctx.comp_gate_in_va]
    mov [rax + 0x38], rdx
    mov rdx, [rbx + Dsv41Ctx.pend_kv_va + rcx*8]
    mov [rax + 0x48], rdx
    mov rdx, [rbx + Dsv41Ctx.pend_gate_va + rcx*8]
    mov [rax + 0x50], rdx

.m0_disp:
    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov edx, r12d
    mov ecx, 256
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue
    DEC_PROF_ACC_SYNC PROF_DEC_ATTN_HC_PROJ

    ; ------------------------------------------------------------------------
    ; 3d. Sparse Indexer (L in {2, 8, 14, 20, 24, 28, 32, 36}, when seen > 0)
    ; ------------------------------------------------------------------------
    test dword [r15 + Dsv41Layer.flags], DSV41_LF_INDEX_SOURCE
    jz .csa_attn_stage
    cmp dword [rsp + 0x14], 0       ; seen == 0? (e.g. pos == 0 on ratio=2)
    je .csa_attn_stage

    ; If KV owner emitted a compressed token, project latent_out -> idx_k_in
    ; Overlapped with idx_wq_b and idx_weights_proj in disjoint split_buf_va slices!
    mov r12d, 1                     ; barrier for idx_wq_b (1 if idx_wk skipped, 0 if overlapped)
    cmp dword [rsp + 0x18], 0
    je .idx_q_proj
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.idx_wk]
    mov rdx, [rbx + Dsv41Ctx.latent_out_va]
    mov rcx, [rbx + Dsv41Ctx.idx_k_in_va]
    mov r8d, 1
    mov r9d, (0x00 << 16) | 4       ; off=0 KiB, sk=4
    call eng_spec1_gemv_s1
    xor r12d, r12d                  ; idx_wq_b can launch with barrier=0

.idx_q_proj:
    ; idx_wq_b: SPEC1 (1280 -> 4096, sk=2, off=64 KiB) on qr_buf -> idx_q_buf
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.idx_wq_b]
    mov rdx, [rbx + Dsv41Ctx.qr_buf_va]
    mov rcx, [rbx + Dsv41Ctx.idx_q_buf_va]
    mov r8d, r12d
    mov r9d, (0x10 << 16) | 2       ; off=64 KiB, sk=2
    call eng_spec1_gemv_s1

    ; idx_weights_proj: Dense BF16 [32, 5120] via k_dsv41_gate_logits (parallel!)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.idx_w_buf_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [r15 + Dsv41Layer.idx_weights_proj + Dsv41StqLin.trellis_va]
    mov [rax + 0x10], rdx
    mov dword [rax + 0x18], DSV41_INDEX_N_HEADS ; 32
    mov dword [rax + 0x1C], DSV41_HIDDEN        ; 5120
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.idx_weights_proj + Dsv41StqLin.dtype], DSV41_DT_F32
    jne .iw_fl
    mov edx, 1
.iw_fl:
    mov [rax + 0x20], edx
    mov rdi, [rbx + Dsv41Ctx.k_gate_logits]
    mov rsi, rax
    mov edx, 32 * 128
    mov ecx, 128
    mov r8d, 32
    xor r9d, r9d                    ; parallel with idx_wk + idx_wq_b
    call kfd_enqueue

    ; Reduce idx_wk & idx_wq_b partials (single barrier=1 on first)
    mov r12d, 1
    cmp dword [rsp + 0x18], 0
    je .idx_q_red
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.idx_wk]
    mov rdx, [rbx + Dsv41Ctx.idx_k_in_va]
    mov ecx, 1
    mov r8d, (0x00 << 16) | 4
    call eng_spec1_reduce_s2
    xor r12d, r12d
.idx_q_red:
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.idx_wq_b]
    mov rdx, [rbx + Dsv41Ctx.idx_q_buf_va]
    mov ecx, r12d
    mov r8d, (0x10 << 16) | 2
    call eng_spec1_reduce_s2

    ; k_dsv41_qk_rope_kv_store Mode 1: Indexer Q tail-RoPE + optional K store
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.idx_q_buf_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rsp + 0x68]
    mov [rax + 0x28], rdx           ; freqs_yarn
    mov edx, [rsp + 0x04]
    mov [rax + 0x68], edx           ; pos0
    mov dword [rax + 0x6C], 1       ; n_tok
    mov edx, [rsp + 0x1C]
    mov [rax + 0x74], edx           ; compress_ratio
    mov dword [rax + 0x78], 1       ; mode = 1
    mov dword [rax + 0x7C], DSV41_RMS_EPS_F32

    mov r12d, 32 * 64
    cmp dword [rsp + 0x18], 0
    je .m1_disp
    mov r12d, 33 * 64
    mov rdx, [rbx + Dsv41Ctx.idx_k_in_va]
    mov [rax + 0x10], rdx
    mov ecx, [rsp + 0x10]           ; si (0..3)
    mov rdx, rcx
    shl rdx, 9                      ; si * 512
    add rdx, [rbx + Dsv41Ctx.idx_k_norm_f32_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x20], rdx

.m1_disp:
    mov rdi, [rbx + Dsv41Ctx.k_qk_rope]
    mov rsi, rax
    mov edx, r12d
    mov ecx, 64
    mov r8d, 64
    mov r9d, 1
    call kfd_enqueue

    ; k_dsv41_index_score_topk: direct vs L20 cand_source vs L24..36 gather
    mov dword [rsp + 0x78], 0       ; n_blocks
    mov dword [rsp + 0x7C], 0       ; use_cand

    test dword [r15 + Dsv41Layer.flags], DSV41_LF_CAND_SOURCE
    jnz .idx_l20
    cmp dword [rbx + Dsv41Ctx.cand_active], 0
    jne .idx_gather
    jmp .idx_direct

.idx_l20:
    mov eax, [rsp + 0x14]           ; seen
    add eax, 7
    shr eax, 3                      ; n_blocks = ceil(seen / 8)
    mov [rsp + 0x78], eax
    cmp eax, DSV41_CAND_TOPK_BLOCKS
    jbe .idx_direct
    mov dword [rsp + 0x7C], 1
    mov dword [rbx + Dsv41Ctx.cand_active], 1

.idx_direct:
    ; Mode 0: direct scan over [0, seen)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.scores_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.idx_q_buf_va]
    mov [rax + 0x08], rdx
    mov ecx, [rsp + 0x10]
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.idx_w_buf_va]
    mov [rax + 0x18], rdx
    cmp dword [rsp + 0x7C], 0
    je .id0_nobm
    mov rdx, [rbx + Dsv41Ctx.bmax_va]
    mov [rax + 0x28], rdx
.id0_nobm:
    mov edx, [rsp + 0x14]           ; seen
    mov [rax + 0x38], edx
    mov [rax + 0x3C], edx           ; n_items = seen
    mov dword [rax + 0x44], 0       ; mode = 0
    mov dword [rax + 0x4C], DSV41_IDX_WSCALE_F32

    ; grid_x = ((seen + 255) & ~255)
    add edx, 255
    and edx, ~255
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov ecx, 256
    mov r8d, 16384
    mov r9d, 1
    call kfd_enqueue

    ; Mode 2: top-512 direct keys -> topk_idx_va
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.scores_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.topk_idx_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x14]           ; seen
    mov [rax + 0x38], edx
    mov [rax + 0x3C], edx
    mov dword [rax + 0x40], DSV41_INDEX_TOPK ; 512
    mov dword [rax + 0x44], 2       ; mode = 2
    mov dword [rax + 0x48], 0       ; flags = 0 (direct)
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 16384
    mov r9d, 1
    call kfd_enqueue

    ; If L20 candidate selection active, also pick top-2048 candidate blocks
    cmp dword [rsp + 0x7C], 0
    je .idx_prof_done
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.bmax_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.cand_blocks_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x14]
    mov [rax + 0x38], edx
    mov edx, [rsp + 0x78]           ; n_blocks
    mov [rax + 0x3C], edx
    mov dword [rax + 0x40], DSV41_CAND_TOPK_BLOCKS ; 2048
    mov dword [rax + 0x44], 2
    mov dword [rax + 0x48], 1       ; flags = 1 (-INF -> -1)
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 16384
    xor r9d, r9d                    ; parallel with top-512
    call kfd_enqueue
    jmp .idx_prof_done

.idx_gather:
    ; Mode 1: gather scan over 2048 * 8 = 16384 slots
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.scores_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.idx_q_buf_va]
    mov [rax + 0x08], rdx
    mov ecx, [rsp + 0x10]
    mov rdx, [rbx + Dsv41Ctx.idx_k_va + rcx*8]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.idx_w_buf_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.cand_blocks_va]
    mov [rax + 0x20], rdx
    mov edx, [rsp + 0x14]
    mov [rax + 0x38], edx
    mov dword [rax + 0x3C], 16384
    mov dword [rax + 0x44], 1       ; mode = 1
    mov dword [rax + 0x4C], DSV41_IDX_WSCALE_F32
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 16384
    mov ecx, 256
    mov r8d, 16384
    mov r9d, 1
    call kfd_enqueue

    ; Mode 2: top-512 with gather remap (flags = 3)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.scores_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.cand_blocks_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.topk_idx_va]
    mov [rax + 0x30], rdx
    mov edx, [rsp + 0x14]
    mov [rax + 0x38], edx
    mov dword [rax + 0x3C], 16384
    mov dword [rax + 0x40], DSV41_INDEX_TOPK
    mov dword [rax + 0x44], 2
    mov dword [rax + 0x48], 3       ; flags = 3 (remap + -INF->-1)
    mov rdi, [rbx + Dsv41Ctx.k_idx_score]
    mov rsi, rax
    mov edx, 256
    mov ecx, 256
    mov r8d, 16384
    mov r9d, 1
    call kfd_enqueue

.idx_prof_done:
    DEC_PROF_ACC_SYNC PROF_DEC_INDEXER

    ; ------------------------------------------------------------------------
    ; 3e. CSA/MLA Attention + Grouped wo_a + wo_b + mHC Post-Attn
    ; ------------------------------------------------------------------------
.csa_attn_stage:
    ; Split-K=8 BF16 WMMA Decode CSA (16 WGs across 16 WGPs + 64-WG L2/MALL merge!)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.csa_split_o_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.q_buf_va]
    mov [rax + 0x08], rdx
    mov rcx, r14
    shl rcx, 19                     ; L * 512 KiB
    add rcx, [rbx + Dsv41Ctx.win_ring_va]
    mov [rax + 0x10], rcx
    mov rdx, [r15 + Dsv41Layer.attn_sink + Dsv41DenseRef.gpu_va]
    mov [rax + 0x28], rdx
    mov rdx, [rsp + 0x68]           ; freqs_va
    mov [rax + 0x30], rdx
    mov rdx, [rbx + Dsv41Ctx.csa_split_md_va]
    mov [rax + 0x38], rdx           ; partial_md
    mov dword [rax + 0x50], 1       ; n_tok = 1
    mov edx, [rsp + 0x04]
    mov [rax + 0x54], edx           ; pos0
    mov dword [rax + 0x58], (DSV41_WIN_RING_CAP << 16) | DSV41_SLIDING_WIN
    mov dword [rax + 0x5C], 6
    mov dword [rax + 0x64], 1       ; (floor_pos=0 << 1) | out_grouped=1
    mov dword [rax + 0x68], DSV41_ATTN_SCALE_F32
    mov dword [rax + 0x74], 3       ; split_k_shift = 3 (split_k = 8)

    mov edx, [rsp + 0x14]           ; seen (n_comp)
    test edx, edx
    jz .csa_disp
    mov ecx, [rsp + 0x10]           ; si (0..3)
    mov r8, [rbx + Dsv41Ctx.comp_kv_va + rcx*8]
    mov [rax + 0x18], r8
    mov r8, [rbx + Dsv41Ctx.topk_idx_va]
    mov [rax + 0x20], r8
    mov [rax + 0x70], edx           ; n_comp
    mov edx, [rsp + 0x1C]           ; compress_ratio
    shl edx, 16
    or edx, DSV41_INDEX_TOPK        ; (ratio << 16) | 512
    mov [rax + 0x60], edx

.csa_disp:
    mov rdi, [rbx + Dsv41Ctx.k_csa_attn_wmma]
    mov rsi, rax
    mov edx, 16 * 256               ; (n_tok=1 * 2 * split_k=8) * 256
    mov ecx, 256
    mov r8d, 34304
    mov r9d, 1
    call kfd_enqueue

    ; Stage 2: Merge 8 splits + per-head sink + Wave-7 inverse tail-64 RoPE
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.attn_out_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.csa_split_o_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.csa_split_md_va]
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41Layer.attn_sink + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [rsp + 0x68]           ; freqs_va
    mov [rax + 0x20], rdx
    mov edx, [rsp + 0x04]
    mov [rax + 0x28], edx           ; pos0
    mov dword [rax + 0x2C], 1       ; n_tok = 1
    mov dword [rax + 0x30], 8       ; split_k = 8
    mov dword [rax + 0x34], 1       ; out_grouped = 1
    mov rdi, [rbx + Dsv41Ctx.k_csa_split_merge]
    mov rsi, rax
    mov edx, 64 * 256
    mov ecx, 256
    xor r8d, r8d
    mov r9d, 1
    call kfd_enqueue
    DEC_PROF_ACC_SYNC PROF_DEC_CSA_ATTN

    ; wo_a: 8 groups (4096 -> 1024 each) -> wo_mid[8192]
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wo_a]
    mov rdx, [rbx + Dsv41Ctx.attn_out_va]
    mov rcx, [rbx + Dsv41Ctx.wo_mid_va]
    call eng_spec1_wo_a

    ; wo_b: SPEC1 (8192 -> 5120, sk=8 gfx1201 / sk=4 gfx1151) -> sublayer_out
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.wo_b]
    mov rdx, [rbx + Dsv41Ctx.wo_mid_va]
    mov rcx, [rbx + Dsv41Ctx.sublayer_out_va]
    mov r8d, 1
    mov r9d, 8
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .wob_go
    mov r9d, 4
.wob_go:
    call eng_spec1_gemv_sk

    ; mHC Post-Attn (in-place on x_hc)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.sublayer_out_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.hc_post_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.hc_comb_va]
    mov [rax + 0x20], rdx
    mov dword [rax + 0x28], DSV41_HIDDEN
    mov rdi, [rbx + Dsv41Ctx.k_hc_post]
    mov rsi, rax
    mov edx, 1280                   ; ((5120/4 + 255)/256)*256
    mov ecx, 256
    xor r8d, r8d
    mov r9d, 1
    call kfd_enqueue
    DEC_PROF_ACC_SYNC PROF_DEC_ATTN_OUT

    ; ------------------------------------------------------------------------
    ; 3f. mHC Pre-FFN (parallel split-K) + Router + Shared
    ; ------------------------------------------------------------------------
    mov rdi, rbx
    mov rsi, r15
    mov edx, 1                      ; is_ffn = 1 (Pre-FFN)
    call eng_hc_pre_parallel

    ; Gate logits: BF16 [384, 5120] @ h_norm -> router_logits (RUN FIRST!)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.router_logits_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov [rax + 0x08], rdx
    mov rdx, [r15 + Dsv41Layer.gate_weight + Dsv41DenseRef.gpu_va]
    mov [rax + 0x10], rdx
    mov dword [rax + 0x18], DSV41_N_EXPERTS
    mov dword [rax + 0x1C], DSV41_HIDDEN
    xor edx, edx
    cmp byte [r15 + Dsv41Layer.gate_weight + Dsv41DenseRef.dtype], DSV41_DT_F32
    jne .gw_fl
    mov edx, 1
.gw_fl:
    mov [rax + 0x20], edx
    mov rdi, [rbx + Dsv41Ctx.k_gate_logits]
    mov rsi, rax
    mov edx, DSV41_N_EXPERTS * 128
    mov ecx, 128
    mov r8d, 32
    mov r9d, 1
    call kfd_enqueue

    ; Router top-6 IMMEDIATELY after gate_logits (before shared expert!)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.topk_ids_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.topk_w_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.router_logits_va]
    mov [rax + 0x10], rdx
    mov rdx, [r15 + Dsv41Layer.gate_bias + Dsv41DenseRef.gpu_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.uniq_ids_va]
    mov [rax + 0x20], rdx
    mov rdx, [rbx + Dsv41Ctx.uniq_mask_va]
    mov [rax + 0x28], rdx
    mov rdx, [rbx + Dsv41Ctx.uniq_slots_va]
    mov [rax + 0x30], rdx
    mov dword [rax + 0x38], DSV41_ROUTED_SCALE_F32
    mov dword [rax + 0x3C], DSV41_N_EXPERTS
    mov rdi, [rbx + Dsv41Ctx.k_router_top6]
    mov rsi, rax
    mov edx, 32
    mov ecx, 32
    xor r8d, r8d
    mov r9d, 1
    call kfd_enqueue

    ; Sync GPU (~15 us for router) so host gets topk_ids & previous layer is done!
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0
    DEC_PROF_ACC_NOSYNC PROF_DEC_FFN_HC_ROUTER_SYNC

    ; ------------------------------------------------------------------------
    ; 3g. Overlap Shared Expert IMMEDIATELY on GPU while host prepares MoE!
    ; ------------------------------------------------------------------------
    ; 1. Enqueue & kick shared expert FIRST (zero host-prep bubble!)
    ;    shexp_w1 (off=0 KiB) + shexp_w3 (off=128 KiB) run concurrently!
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w1]
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.shexp_gate_va]
    mov r8d, 1
    mov r9d, (0x00 << 16) | 8       ; off=0 KiB, sk=8
    call eng_spec1_gemv_s1

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w3]
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
    mov rcx, [rbx + Dsv41Ctx.shexp_up_va]
    xor r8d, r8d                    ; barrier=0 (concurrent with shexp_w1!)
    mov r9d, (0x20 << 16) | 8       ; off=128 KiB, sk=8
    call eng_spec1_gemv_s1

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w1]
    mov rdx, [rbx + Dsv41Ctx.shexp_gate_va]
    mov ecx, 1
    mov r8d, (0x00 << 16) | 8
    call eng_spec1_reduce_s2

    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w3]
    mov rdx, [rbx + Dsv41Ctx.shexp_up_va]
    xor ecx, ecx                    ; barrier=0 (concurrent with w1 reduce!)
    mov r8d, (0x20 << 16) | 8
    call eng_spec1_reduce_s2

    ; Shared expert clamped SwiGLU (limit = 10.0f)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.shexp_gate_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.shexp_up_va]
    mov [rax + 0x10], rdx
    mov dword [rax + 0x18], DSV41_MOE_INTER     ; 2304
    mov dword [rax + 0x1C], 0                   ; mode = 0 (SwiGLU)
    mov dword [rax + 0x20], DSV41_SWIGLU_LIMIT_F32
    mov rdi, [rbx + Dsv41Ctx.k_swiglu_add]
    mov rsi, rax
    mov edx, 768                    ; ((2304/4 + 255)/256)*256
    mov ecx, 256
    xor r8d, r8d
    mov r9d, 1
    call kfd_enqueue

    ; Shared expert w2 (2304 -> 5120, sk=6 gfx1201 / sk=3 gfx1151) -> shexp_out
    mov rdi, rbx
    lea rsi, [r15 + Dsv41Layer.shexp_w2]
    mov rdx, [rbx + Dsv41Ctx.shexp_gate_va]
    mov rcx, [rbx + Dsv41Ctx.shexp_out_va]
    mov r8d, 1
    mov r9d, 6
    cmp dword [rbx + Dsv41Ctx.is_unified], 0
    je .sw2_go
    mov r9d, 3
.sw2_go:
    call eng_spec1_gemv_sk

    ; Kick GPU NOW so shared expert runs while host unpins + prefetches + resolves!
    call kfd_kick
    DEC_PROF_ACC_SYNC PROF_DEC_SHEXP

    ; 2. Deferred unpin of previous layer's 6 experts (guaranteed complete at router sync)
    cmp dword [rbx + Dsv41Ctx.has_prev_pins], 0
    je .resolve_experts
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.prev_rec_ids]
    mov edx, DSV41_TOP_K
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.has_prev_pins], 0

.resolve_experts:
    mov eax, r14d
    imul eax, eax, DSV41_N_EXPERTS  ; L * 384
    mov rdx, [rbx + Dsv41Ctx.topk_ids_va]
    xor ecx, ecx
.map_rec:
    cmp ecx, DSV41_TOP_K
    jae .do_stream
    mov r8d, [rdx + rcx*4]          ; expert e (0..383)
    add r8d, eax                    ; rec_id = L * 384 + e
    mov [rsp + 0x50 + rcx*4], r8d
    mov [rbx + Dsv41Ctx.prev_rec_ids + rcx*4], r8d
    inc ecx
    jmp .map_rec

.do_stream:
    ; Snapshot aggregate Pool B SSD reads BEFORE prefetch+resolve
    mov rdi, rbx
    call eng_agg_ssd_reads
    mov [rsp + 0x80], rax

    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rsp + 0x50]
    mov edx, DSV41_TOP_K
    xor ecx, ecx                    ; wait for H2D promotion on discrete GPU (2.1x faster moe_gu+dn!)
    call dsv41_weights_prefetch_batch

    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rsp + 0x50]
    mov edx, DSV41_TOP_K
    xor ecx, ecx
    lea r8, [rsp + 0x20]            ; live_vas[6]
    call dsv41_weights_resolve_batch
    test eax, eax
    js .err_dispatch
    mov dword [rbx + Dsv41Ctx.has_prev_pins], 1

    ; If any Pool B SSD read occurred, use barrier=3 (GL2_ONLY, no I$ flush); else barrier=1!
    mov rdi, rbx
    call eng_agg_ssd_reads
    mov edx, 1
    cmp rax, [rsp + 0x80]
    je .gu_bar_ok
    mov edx, 3
.gu_bar_ok:
    mov [rsp + 0x88], edx

    ; Populate STQ PAIR1 per-expert pointer & rate tables in coherent GTT
    mov eax, r14d
    imul eax, eax, DSV41_N_EXPERTS
    mov r12, [rbx + Dsv41Ctx.expert_grp_tbl]
    add r12, rax                    ; &expert_grp_tbl[L * 384]
    mov r13, [rbx + Dsv41Ctx.topk_ids_va]

    xor ecx, ecx                    ; u = 0..5
.fill_moe_tbl:
    cmp ecx, DSV41_TOP_K
    jae .term_moe_tbl
    mov r8d, [r13 + rcx*4]          ; e (0..383)
    movzx r9d, byte [r12 + r8]      ; rate group index g_idx
    shl r9, 8                       ; * 256 (Dsv41RateGroup_size)
    lea r10, [r15 + Dsv41Layer.rate_groups + r9]

    ; e_loc = e - rg.expert_start
    movzx eax, word [r10 + Dsv41RateGroup.expert_start]
    sub r8d, eax                    ; r8 = e_loc

    ; Live trellis pointers: gate = base, up = base + n_g*92160, dn = up + n_u*92160
    mov r11, [rsp + 0x20 + rcx*8]   ; live_va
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

    ; Resident suh/svh scale pointers:
    ;   5120-dim -> e_loc * 10240 (DSV41_SUH_GATE_BYTES)
    ;   2304-dim -> e_loc * 4608  (DSV41_SVH_GATE_BYTES)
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
    jmp .fill_moe_tbl

.term_moe_tbl:
    mov rdx, [rbx + Dsv41Ctx.gate_ptrs_va]
    mov qword [rdx + DSV41_TOP_K * 8], 0
    mov rdx, [rbx + Dsv41Ctx.dn_ptrs_va]
    mov qword [rdx + DSV41_TOP_K * 8], 0
    sfence
    DEC_PROF_ACC_NOSYNC PROF_DEC_MOE_RESOLVE_IO

    ; k_stq_pair1_moe_gu (K=5120, N=2304, topk=6, pair_major|w16, swiglu_limit=10.0f)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.moe_mid_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.h_norm_va]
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
    mov dword [rax + 0x68], DSV41_HIDDEN        ; K = 5120
    mov dword [rax + 0x6C], DSV41_MOE_INTER     ; N = 2304
    mov dword [rax + 0x70], DSV41_TOP_K         ; topk = 6
    mov dword [rax + 0x74], STQ_TILE_ORDER_PM   ; flags = 1 (pair_major | w16)
    mov dword [rax + 0x78], DSV41_SWIGLU_LIMIT_F32

    mov rdi, [rbx + Dsv41Ctx.k_moe_gu]
    mov rsi, rax
    mov edx, 6 * 18 * 256           ; 6 * (2304/128) * 256 = 27648
    mov ecx, 256
    mov r8d, 4096
    mov r9d, [rsp + 0x88]           ; 3 (GL2_ONLY) if SSD miss, else 1 (BAR)
    call kfd_enqueue
    DEC_PROF_ACC_SYNC PROF_DEC_MOE_GU

    ; k_stq_pair1_moe_dn (K=2304, N=5120, n_tok=1, topk=6, split_u=6 -> split_buf_va)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.split_buf_va]
    mov [rax + 0x00], rdx
    mov rdx, [rbx + Dsv41Ctx.moe_mid_va]
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.topk_w_va]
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
    mov dword [rax + 0x50], DSV41_MOE_INTER     ; K = 2304
    mov dword [rax + 0x54], DSV41_HIDDEN        ; N = 5120
    mov dword [rax + 0x58], 1                   ; n_tok = 1
    mov dword [rax + 0x5C], DSV41_TOP_K         ; topk = 6
    mov dword [rax + 0x60], 6                   ; split_u = 6
    mov dword [rax + 0x64], STQ_TILE_ORDER_PM   ; flags = 1
    mov dword [rax + 0x68], DSV41_TOP_K         ; num_uniq = 6

    mov rdi, [rbx + Dsv41Ctx.k_moe_dn]
    mov rsi, rax
    mov edx, 6 * 40 * 256           ; split_u * (5120/128) * 256 = 61440
    mov ecx, 256
    mov r8d, 4096
    mov r9d, 1
    call kfd_enqueue

    ; Fused split_u=6 reduce + residual add directly into shexp_out_va (flags=1)!
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.shexp_out_va]
    mov [rax + 0x00], rdx           ; out_f32 (accumulated in-place!)
    mov rdx, [rbx + Dsv41Ctx.split_buf_va]
    mov [rax + 0x08], rdx           ; partial_f32
    mov dword [rax + 0x10], DSV41_HIDDEN        ; total_elems = 5120
    mov dword [rax + 0x14], 6                   ; n_splits = 6
    mov dword [rax + 0x18], DSV41_HIDDEN * 4    ; split_stride_bytes = 20480
    mov dword [rax + 0x1C], 1                   ; flags = 1 (accumulate with shexp_out)
    mov rdi, [rbx + Dsv41Ctx.k_split_reduce]
    mov rsi, rax
    mov edx, 5 * 256                ; ((5120 + 1023) / 1024) * 256
    mov ecx, 256
    xor r8d, r8d
    mov r9d, 1
    call kfd_enqueue
    DEC_PROF_ACC_SYNC PROF_DEC_MOE_DN

    ; mHC Post-FFN (in-place on x_hc, reading shexp_out_va as sublayer_out)
    mov rdi, rbx
    call eng_alloc_karg
    mov rdx, [rbx + Dsv41Ctx.x_hc_va]
    mov [rax + 0x00], rdx
    mov [rax + 0x08], rdx
    mov rdx, [rbx + Dsv41Ctx.shexp_out_va]
    mov [rax + 0x10], rdx
    mov rdx, [rbx + Dsv41Ctx.hc_post_va]
    mov [rax + 0x18], rdx
    mov rdx, [rbx + Dsv41Ctx.hc_comb_va]
    mov [rax + 0x20], rdx
    mov dword [rax + 0x28], DSV41_HIDDEN
    mov rdi, [rbx + Dsv41Ctx.k_hc_post]
    mov rsi, rax
    mov edx, 1280
    mov ecx, 256
    xor r8d, r8d
    mov r9d, 1
    call kfd_enqueue
    DEC_PROF_ACC_SYNC PROF_DEC_FFN_POST

    ; Optional debug probe on key layers (0, 1, 2, 14, 20, 39)
    cmp dword [rbx + Dsv41Ctx.debug_stats], 0
    je .layer_nx
    cmp dword [rsp + 0x04], 2       ; only first 2 tokens unless want_logits
    jb .dbg_chk_l
    cmp dword [rsp + 0x08], 0
    je .layer_nx
.dbg_chk_l:
    cmp r14d, 0
    je .dbg_do_l
    cmp r14d, 1
    je .dbg_do_l
    cmp r14d, 2
    je .dbg_do_l
    cmp r14d, 14
    je .dbg_do_l
    cmp r14d, 20
    je .dbg_do_l
    cmp r14d, 39
    jne .layer_nx
.dbg_do_l:
    mov rdi, rbx
    mov esi, [rsp + 0x04]
    mov edx, r14d
    call eng_debug_dump_xhc

.layer_nx:
    inc r14d
    jmp .layer_lp

    ; ========================================================================
    ; 4. DSpark commitMain (when active) + Final Head
    ; ========================================================================
.final_head:
%ifndef GFX1151
    ; --pp2 cross-card return hop after L39 (Card 1 -> shared GTT -> Card 0)
    cmp dword [rbx + Dsv41Ctx.pp2], 0
    je .pp2_ret_done
    cmp dword [rbx + Dsv41Ctx.pp2_cur_dev], 0
    je .pp2_ret_done
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.x_hc_va]
    mov rdx, [rbx + Dsv41Ctx.hop_x_hc_va]
    mov rcx, 81920
    mov r8d, 1
    call eng_pp2_copy
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.cpre_a_va]
    mov rdx, [rbx + Dsv41Ctx.hop_cpre_a_va]
    mov rcx, 16
    xor r8d, r8d
    call eng_pp2_copy
    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .pp2_ret_sync
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.ds_targets_va]
    mov rdx, [rbx + Dsv41Ctx.hop_ds_targets_va]
    mov rcx, 15360 * 4
    xor r8d, r8d
    call eng_pp2_copy
.pp2_ret_sync:
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    cmp dword [rbx + Dsv41Ctx.has_prev_pins], 0
    je .pp2_sw_c0
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.prev_rec_ids]
    mov edx, DSV41_TOP_K
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.has_prev_pins], 0
.pp2_sw_c0:
    mov rdi, rbx
    xor esi, esi
    call eng_pp2_set_dev
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_x_hc_va]
    mov rdx, [rbx + Dsv41Ctx.x_hc_va]
    mov rcx, 81920
    mov r8d, 3                      ; GL2_ONLY INV so Card 0 reads fresh hop data
    call eng_pp2_copy
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_cpre_a_va]
    mov rdx, [rbx + Dsv41Ctx.cpre_a_va]
    mov rcx, 16
    xor r8d, r8d
    call eng_pp2_copy
    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .pp2_ret_done
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.hop_ds_targets_va]
    mov rdx, [rbx + Dsv41Ctx.ds_targets_va]
    mov rcx, 15360 * 4
    xor r8d, r8d
    call eng_pp2_copy
.pp2_ret_done:
%endif

    cmp dword [rbx + Dsv41Ctx.ds_active], 0
    je .fh_check_logits
    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.ds_targets_va]
    mov edx, 1
    mov ecx, [rsp + 0x04]                   ; pos
    call dsv41_dspark_commit_main

.fh_check_logits:
    cmp dword [rsp + 0x08], 0       ; want_logits == 0?
    je .sync_and_unpin

    mov rdi, rbx
    mov rsi, [rbx + Dsv41Ctx.x_hc_va]
    mov rdx, [rbx + Dsv41Ctx.cpre_a_va]
    call eng_run_final_head

.sync_and_unpin:
    call kfd_kick
    call kfd_sync
    mov dword [rbx + Dsv41Ctx.karg_cursor], 0

    ; Unpin L39's 6 experts
    cmp dword [rbx + Dsv41Ctx.has_prev_pins], 0
    je .ret_tok
    lea rdi, [rbx + Dsv41Ctx.weights]
    lea rsi, [rbx + Dsv41Ctx.prev_rec_ids]
    mov edx, DSV41_TOP_K
    call dsv41_weights_unpin_batch
    mov dword [rbx + Dsv41Ctx.has_prev_pins], 0

.ret_tok:
    DEC_PROF_ACC_NOSYNC PROF_DEC_FINAL_HEAD
    cmp dword [g_dsv41_prof + Dsv41Prof.enabled], 0
    je .prof_dec_end_skip
    call dsv41_prof_end_dec
.prof_dec_end_skip:
    cmp dword [rsp + 0x08], 0
    je .ret_zero
    cmp dword [rbx + Dsv41Ctx.debug_stats], 0
    je .read_id
    mov rdi, rbx
    mov esi, [rsp + 0x04]
    call eng_debug_dump_logits
.read_id:
    mov rax, [rbx + Dsv41Ctx.argmax_id_va]
    mov eax, [rax]
    jmp .ret

.ret_zero:
    xor eax, eax
    jmp .ret
.err_seq:
    mov eax, DSV41_ENG_ERR_SEQ
    jmp .ret
.err_dispatch:
%ifndef GFX1151
    mov rdi, rbx
    xor esi, esi
    call eng_pp2_set_dev
%endif
    ; Drain any unreaped async Engram io_uring reads before returning error
    test dword [rbx + Dsv41Ctx.engram_async_mask], 1
    jz .err_reap_m1
    and dword [rbx + Dsv41Ctx.engram_async_mask], ~1
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab0]
    call engram_table_reap_async
.err_reap_m1:
    test dword [rbx + Dsv41Ctx.engram_async_mask], 2
    jz .err_disp_ret
    and dword [rbx + Dsv41Ctx.engram_async_mask], ~2
    lea rdi, [rbx + Dsv41Ctx.weights + Dsv41Weights.engram_tab1]
    call engram_table_reap_async
.err_disp_ret:
    mov eax, DSV41_ENG_ERR_DISPATCH
.ret:
    add rsp, 168
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
