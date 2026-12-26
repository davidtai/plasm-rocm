; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/gguf_dflash2.asm
; Zero-libc GGUF v3 loader, BF16->Q8_0 repacker, and CPU selector walk
; for the Inkling-2-Mini DFlash-2 drafter.
;
; Loads Inkling-2-Mini-DFlash2-Draft-BF16.gguf (81 tensors):
;   - Repacks fc.weight and all 5 layers' attn_q/k/v/output and ffn_gate/up/down
;     from BF16 to Q8_0 at load time into contiguous VRAM_PUBLIC.
;   - Concatenates [Q(4096), K(1024), V(1024)] as attn_qkv (attn_kv at +4096)
;     and [Gate(6912), Up(6912)] as ffn_gu per layer.
;   - Keeps attn_conv_proj, ffn_conv_proj, and selector_hidden as BF16 in VRAM.
;   - Keeps selector_predecessor and selector_successor in host mmap.
;   - Allocates 5-layer SWA-2048 F16 KV cache (4096-entry ring, 8 MiB/slot).
;   - Exports:
;       df2_load_model(rdi = path) -> eax (1 loaded, 0 missing)
;       df2_select_walk(edi = anchor_tok, rsi = cand_u32[7,16],
;                       rdx = unary_f32[7,16], rcx = gates_f32[7,256],
;                       r8  = out_draft_u32[7])
;       df2_select_walk_sample(edi = anchor_tok, rsi = cand_u32[7,16],
;                              rdx = unary_f32[7,16], rcx = gates_f32[7,256],
;                              r8  = out_draft_u32[7], r9 = out_probs_f32[7,16],
;                              [rsp+8] = SampParams* params)
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "inkling2_consts.inc"

extern kfd_alloc
extern kfd_print_str
extern kfd_print_hex64

%define DF2_MAX_TENSORS     128
%define DF2_N_DRAFT         (IK_SPEC_BLOCK - 1)     ; 7 draft positions
%define DF2_Q_DIM           (DF2_N_HEAD * IK_HEAD_DIM)      ; 4096
%define DF2_KV_DIM          (DF2_N_KV_HEAD * IK_HEAD_DIM)   ; 1024
%define DF2_KV_RING         4096
%define DF2_KV_POS_BYTES    2048                    ; 8 * 128 * 2 B (F16)
%define DF2_KV_SLOT_BYTES   (DF2_KV_RING * DF2_KV_POS_BYTES); 8 MiB per slot
%define DF2_VRAM_BYTES      0x1C000000              ; 448 MiB VRAM_PUBLIC

struc DF2GGTensor
    .name:      resq 1
    .k:         resd 1
    .n:         resd 1
    .type:      resd 1
    ._pad:      resd 1
    .offset:    resq 1
endstruc

; DF2Layer struct layout (128 B x 5)
struc DF2Layer
    .attn_norm:         resq 1      ; +0x00: F32 [2304]
    .attn_conv_base:    resq 1      ; +0x08: F32 [2304, 2, 2]
    .attn_conv_proj:    resq 1      ; +0x10: BF16 [576, 2304]
    .attn_qkv:          resq 1      ; +0x18: Q8_0 [6144, 2304] (Q+K+V)
    .attn_kv:           resq 1      ; +0x20: Q8_0 [2048, 2304] (K+V view)
    .attn_q_norm:       resq 1      ; +0x28: F32 [128]
    .attn_k_norm:       resq 1      ; +0x30: F32 [128]
    .attn_o:            resq 1      ; +0x38: Q8_0 [2304, 4096]
    .ffn_norm:          resq 1      ; +0x40: F32 [2304]
    .ffn_conv_base:     resq 1      ; +0x48: F32 [2304, 2, 2]
    .ffn_conv_proj:     resq 1      ; +0x50: BF16 [576, 2304]
    .ffn_gu:            resq 1      ; +0x58: Q8_0 [13824, 2304] (Gate+Up)
    .ffn_down:          resq 1      ; +0x60: Q8_0 [2304, 6912]
    .k_cache:           resq 1      ; +0x68: F16 [IK_MAX_SLOTS, 4096, 8, 128]
    .v_cache:           resq 1      ; +0x70: F16 [IK_MAX_SLOTS, 4096, 8, 128]
    ._pad:              resq 1      ; +0x78: reserved
endstruc

section .rodata
df2_meta_width:     db 1,1,2,2,4,4,4,1,0,0,8,8,8
df2_k_align:        db 'general.alignment',0

df2_t_sel_hid:      db 'selector_hidden.weight',0
df2_t_sel_prev:     db 'selector_predecessor.weight',0
df2_t_sel_next:     db 'selector_successor.weight',0
df2_t_fc:           db 'fc.weight',0
df2_t_enc_norm:     db 'enc.output_norm.weight',0
df2_t_out_norm:     db 'output_norm.weight',0

df2_s_attn_norm:    db '.attn_norm.weight',0
df2_s_attn_cbase:   db '.attn_conv_base',0
df2_s_attn_cproj:   db '.attn_conv_proj.weight',0
df2_s_attn_q:       db '.attn_q.weight',0
df2_s_attn_k:       db '.attn_k.weight',0
df2_s_attn_v:       db '.attn_v.weight',0
df2_s_attn_qn:      db '.attn_q_norm.weight',0
df2_s_attn_kn:      db '.attn_k_norm.weight',0
df2_s_attn_o:       db '.attn_output.weight',0
df2_s_ffn_norm:     db '.ffn_norm.weight',0
df2_s_ffn_cbase:    db '.ffn_conv_base',0
df2_s_ffn_cproj:    db '.ffn_conv_proj.weight',0
df2_s_ffn_gate:     db '.ffn_gate.weight',0
df2_s_ffn_up:       db '.ffn_up.weight',0
df2_s_ffn_down:     db '.ffn_down.weight',0

df2_m_loading:      db 'IK2-KFD: loading DFlash-2 drafter (BF16->Q8_0 repack)...',10,0
df2_m_ready:        db 'IK2-KFD: DFlash-2 drafter ready.',10,0
df2_m_err:          db 'IK2-KFD FATAL: DFlash-2 GGUF error code=0x',0
df2_m_nl:           db 10,0

align 32
df2_abs_mask_v:     times 8 dd 0x7FFFFFFF
df2_f127_v:         times 8 dd 0x42FE0000
df2_fn127_v:        times 8 dd 0xC2FE0000

align 8
df2_inv_127:        dd 0x3C010204               ; 1.0f / 127.0f
df2_one_f32:        dd 0x3F800000               ; 1.0f
df2_neg_inf_f32:    dd 0xF1000000               ; -1e30f
df2_zero_f32:       dd 0x00000000

align 8
df2_zero_f64:       dq 0x0000000000000000       ; 0.0
df2_one_f64:        dq 0x3FF0000000000000       ; 1.0
df2_neg2_f64:       dq 0xC000000000000000       ; -2.0
df2_cap30_f64:      dq 0x403E000000000000       ; 30.0
df2_inv30_f64:      dq 0x3FA1111111111111       ; 1.0 / 30.0
df2_abs_f64:        dq 0x7FFFFFFFFFFFFFFF
df2_sign_f64:       dq 0x8000000000000000
df2_inv_ln2:        dq 0x3FF71547652B82FE       ; 1.0 / ln(2)
df2_ln2:            dq 0x3FE62E42FEFA39EF       ; ln(2)
df2_neg88:          dq 0xC056000000000000       ; -88.0
df2_c2:             dq 0x3FE0000000000000       ; 1/2
df2_c3:             dq 0x3FC5555555555555       ; 1/6
df2_c4:             dq 0x3FA5555555555555       ; 1/24
df2_c5:             dq 0x3F81111111111111       ; 1/120
df2_c6:             dq 0x3F56C16C16C16C17       ; 1/720
df2_c7:             dq 0x3F2A01A01A01A01A       ; 1/5040
df2_inv_2p53:       dq 0x3CA0000000000000       ; 2^-53

section .bss
align 16
global g_df2_enabled
global g_df2_layers
global g_df2_fc_q8
global g_df2_enc_norm
global g_df2_out_norm
global g_df2_sel_hidden
global g_df2_sel_prev_host
global g_df2_sel_next_host

g_df2_enabled:      resd 1
_df2_pad0:          resd 1
g_df2_layers:       resb DF2_N_LAYER * DF2Layer_size
g_df2_fc_q8:        resq 1
g_df2_enc_norm:     resq 1
g_df2_out_norm:     resq 1
g_df2_sel_hidden:   resq 1
g_df2_sel_prev_host:resq 1
g_df2_sel_next_host:resq 1

df2_file_base:      resq 1
df2_file_end:       resq 1
df2_data_base:      resq 1
df2_vram_base:      resq 1
df2_vram_cur:       resq 1
df2_vram_end:       resq 1
df2_tcount:         resq 1
df2_tensors:        resb DF2_MAX_TENSORS * DF2GGTensor_size
df2_name_buf:       resb 128
df2_stat_buf:       resb 144

alignb 32
df2_row_q8_buf:     resb 16384                  ; >= 288 * 34 = 9792 B (fc row)
df2_cond_vec:       resd DF2_SEL_RANK           ; F32[256]
df2_scores_f32:     resd DF2_SEL_TOPK           ; F32[16] softcapped scores
df2_sort_vals:      resd DF2_SEL_TOPK
df2_sort_kidx:      resd DF2_SEL_TOPK           ; original k in 0..15
df2_sort_cids:      resd DF2_SEL_TOPK           ; token id for tie-break
df2_sort_probs:     resq DF2_SEL_TOPK           ; FP64 weights
df2_chosen_conf:    resd DF2_N_DRAFT            ; F32[7] chosen token softmax prob
df2_walk_n_steps:   resd 1                      ; 0 -> default DF2_N_DRAFT (7), else 1..7

section .text
global df2_load_model
global df2_select_walk
global df2_select_walk_sample
global df2_chosen_conf
global df2_walk_n_steps

df2_fatal:
    push rdi
    lea rdi,[df2_m_err]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[df2_m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

df2_skip_val:
    xor ecx,ecx
df2_skip_val_d:
    cmp ecx,16
    ja .bad
    cmp eax,8
    je .str
    cmp eax,9
    je .arr
    cmp eax,12
    ja .bad
    lea rdx,[df2_meta_width]
    movzx eax,byte [rdx+rax]
    add rsi,rax
    cmp rsi,[df2_file_end]
    ja .bad
    ret
.str:
    lea rax,[rsi+8]
    cmp rax,[df2_file_end]
    ja .bad
    lodsq
    mov rdx,[df2_file_end]
    sub rdx,rsi
    cmp rax,rdx
    ja .bad
    add rsi,rax
    ret
.arr:
    push rbx
    push r12
    push r13
    lea rax,[rsi+12]
    cmp rax,[df2_file_end]
    ja .bad
    mov ebx,[rsi]
    mov r12,[rsi+4]
    lea r13d,[ecx+1]
    add rsi,12
    cmp ebx,8
    je .arr_loop
    cmp ebx,9
    je .arr_loop
    cmp ebx,12
    ja .bad
    lea rdx,[df2_meta_width]
    movzx eax,byte [rdx+rbx]
    mov rdx,[df2_file_end]
    sub rdx,rsi
    test eax,eax
    jz .arr_done
    push rax
    mov rax,rdx
    xor edx,edx
    div qword [rsp]
    pop rdx
    cmp r12,rax
    ja .bad
    imul rdx,r12
    add rsi,rdx
    pop r13
    pop r12
    pop rbx
    ret
.arr_loop:
    test r12,r12
    jz .arr_done
    mov eax,ebx
    mov ecx,r13d
    call df2_skip_val_d
    dec r12
    jmp .arr_loop
.arr_done:
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov rdi,0xDF01
    jmp df2_fatal

df2_equal:
    mov rcx,[rsi]
    add rsi,8
    xor edx,edx
.lp:
    cmp rdx,rcx
    je .end
    mov al,[rdi+rdx]
    test al,al
    jz .ne
    cmp al,[rsi+rdx]
    jne .ne
    inc rdx
    jmp .lp
.end:
    cmp byte [rdi+rdx],0
    ret
.ne:
    or eax,1
    ret

df2_find_req:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,[df2_tcount]
    lea rbx,[df2_tensors]
.lp:
    test r13,r13
    jz .miss
    mov rdi,r12
    mov rsi,[rbx+DF2GGTensor.name]
    call df2_equal
    je .hit
    add rbx,DF2GGTensor_size
    dec r13
    jmp .lp
.hit:
    mov rax,rbx
    pop r13
    pop r12
    pop rbx
    ret
.miss:
    mov rdi,r12
    call kfd_print_str
    mov rdi,0xDF02
    jmp df2_fatal

df2_make_blk_name:
    lea rax,[df2_name_buf]
    mov dword [rax],'blk.'
    add rax,4
    add edi,'0'
    mov [rax],dil
    inc rax
.cp:
    mov dl,[rsi]
    mov [rax],dl
    inc rax
    inc rsi
    test dl,dl
    jnz .cp
    lea rax,[df2_name_buf]
    ret

; df2_vram_bump(rdi = bytes) -> rax (64-byte aligned VRAM pointer)
df2_vram_bump:
    mov rax,[df2_vram_cur]
    add rax,63
    and rax,-64
    lea rdx,[rax + rdi]
    cmp rdx,[df2_vram_end]
    ja .oom
    mov [df2_vram_cur],rdx
    ret
.oom:
    mov rdi,0xDF14
    jmp df2_fatal

; df2_copy_raw_to_vram(rdi = name_zstr, rsi = byte_count) -> rax = vram_ptr
df2_copy_raw_to_vram:
    push rbx
    push r12
    mov r12,rsi
    call df2_find_req
    mov rbx,[rax+DF2GGTensor.offset]
    add rbx,[df2_data_base]
    jc .bad_bounds
    cmp rbx,[df2_file_end]
    ja .bad_bounds
    mov rdx,[df2_file_end]
    sub rdx,rbx
    cmp r12,rdx
    ja .bad_bounds
    mov rdi,r12
    call df2_vram_bump
    mov rdi,rax
    mov rsi,rbx
    mov rcx,r12
    shr rcx,3
    rep movsq
    mov rcx,r12
    and rcx,7
    rep movsb
    pop r12
    pop rbx
    ret
.bad_bounds:
    mov rdi,0xDF15
    jmp df2_fatal

; df2_repack_bf16_to_q8_0(rdi = dst_vram, rsi = src_bf16, edx = M_rows, ecx = K_cols)
; Repacks M rows x K cols (K % 32 == 0) from BF16 to GGML Q8_0 (34 B per 32 elems).
; Writes each row into L1-resident df2_row_q8_buf before copying to VRAM.
df2_repack_bf16_to_q8_0:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                 ; dst_vram
    mov r13,rsi                 ; src_bf16
    mov r14d,edx                ; M_rows
    mov r15d,ecx                ; K_cols
    shr r15d,5                  ; n_blks = K / 32
    imul ebp,r15d,34            ; row_q8_bytes = n_blks * 34

    vmovdqa ymm12,[df2_abs_mask_v]
    vmovaps ymm13,[df2_f127_v]
    vmovaps ymm14,[df2_fn127_v]
    vmovss xmm15,[df2_inv_127]

.row_lp:
    test r14d,r14d
    jz .done
    lea rdi,[df2_row_q8_buf]
    mov ebx,r15d                ; blk counter

.blk_lp:
    vpmovzxwd ymm0,[r13 + 0]
    vpslld ymm0,ymm0,16
    vpmovzxwd ymm1,[r13 + 16]
    vpslld ymm1,ymm1,16
    vpmovzxwd ymm2,[r13 + 32]
    vpslld ymm2,ymm2,16
    vpmovzxwd ymm3,[r13 + 48]
    vpslld ymm3,ymm3,16

    ; amax = max_{i=0..31} |x_i|
    vpand ymm4,ymm0,ymm12
    vpand ymm5,ymm1,ymm12
    vmaxps ymm4,ymm4,ymm5
    vpand ymm5,ymm2,ymm12
    vmaxps ymm4,ymm4,ymm5
    vpand ymm5,ymm3,ymm12
    vmaxps ymm4,ymm4,ymm5
    vextractf128 xmm5,ymm4,1
    vmaxps xmm4,xmm4,xmm5
    vpermilps xmm5,xmm4,0x4E
    vmaxps xmm4,xmm4,xmm5
    vpermilps xmm5,xmm4,0xB1
    vmaxps xmm4,xmm4,xmm5

    ; d = amax / 127.0f -> F16 at [rdi], quantize against stored F16 scale
    vmulss xmm5,xmm4,xmm15
    vcvtps2ph xmm6,xmm5,0
    vmovd eax,xmm6
    mov [rdi],ax
    vcvtph2ps xmm5,xmm6
    vxorps xmm7,xmm7,xmm7
    vucomiss xmm5,xmm7
    jbe .zero_scale
    vmovss xmm7,[df2_one_f32]
    vdivss xmm7,xmm7,xmm5
.zero_scale:
    vbroadcastss ymm5,xmm7

    vmulps ymm0,ymm0,ymm5
    vminps ymm0,ymm0,ymm13
    vmaxps ymm0,ymm0,ymm14
    vcvtps2dq ymm0,ymm0

    vmulps ymm1,ymm1,ymm5
    vminps ymm1,ymm1,ymm13
    vmaxps ymm1,ymm1,ymm14
    vcvtps2dq ymm1,ymm1

    vmulps ymm2,ymm2,ymm5
    vminps ymm2,ymm2,ymm13
    vmaxps ymm2,ymm2,ymm14
    vcvtps2dq ymm2,ymm2

    vmulps ymm3,ymm3,ymm5
    vminps ymm3,ymm3,ymm13
    vmaxps ymm3,ymm3,ymm14
    vcvtps2dq ymm3,ymm3

    vpackssdw ymm0,ymm0,ymm1
    vpermq ymm0,ymm0,0xD8
    vpackssdw ymm2,ymm2,ymm3
    vpermq ymm2,ymm2,0xD8
    vpacksswb ymm0,ymm0,ymm2
    vpermq ymm0,ymm0,0xD8
    vmovdqu [rdi + 2],ymm0

    add r13,64
    add rdi,34
    dec ebx
    jnz .blk_lp

    ; Copy repacked Q8_0 row into VRAM
    mov rdi,r12
    lea rsi,[df2_row_q8_buf]
    mov ecx,ebp
    shr ecx,3
    rep movsq
    mov ecx,ebp
    and ecx,7
    rep movsb
    add r12,rbp

    dec r14d
    jmp .row_lp

.done:
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; df2_repack_tensor_at(rdi = name_zstr, rsi = dst_vram, edx = M, ecx = K) -> rax = end_vram
df2_repack_tensor_at:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rsi
    mov r13d,edx
    mov r14d,ecx
    call df2_find_req
    cmp dword [rax+DF2GGTensor.type],GGML_TYPE_BF16
    jne .bad_type
    mov rsi,[rax+DF2GGTensor.offset]
    add rsi,[df2_data_base]
    mov rdi,r12
    mov edx,r13d
    mov ecx,r14d
    call df2_repack_bf16_to_q8_0
    ; Return dst + M * (K/32) * 34
    mov eax,r14d
    shr eax,5
    imul eax,eax,34
    imul rax,r13
    add rax,r12
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.bad_type:
    mov rdi,0xDF15
    jmp df2_fatal

; ============================================================================
; df2_load_model(rdi = path_zstr) -> eax = 1 if loaded, 0 if missing
; ============================================================================
df2_load_model:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    mov dword [g_df2_enabled],0

    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .not_found
    mov r12,rax

    mov edi,r12d
    lea rsi,[df2_stat_buf]
    mov eax,SYS_fstat
    syscall
    test rax,rax
    js .close_miss
    mov r13,[df2_stat_buf+48]
    cmp r13,24
    jb .close_miss

    xor edi,edi
    mov rsi,r13
    mov edx,PROT_READ
    mov r10d,MAP_PRIVATE
    mov r8d,r12d
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    cmp rax,-4095
    jae .close_miss
    mov [df2_file_base],rax
    add rax,r13
    mov [df2_file_end],rax
    mov edi,r12d
    mov eax,SYS_close
    syscall

    mov rsi,[df2_file_base]
    cmp dword [rsi],0x46554747
    jne .bad_hdr
    cmp dword [rsi+4],3
    jne .bad_hdr
    mov r12,[rsi+8]
    mov r13,[rsi+16]
    add rsi,24
    cmp r12,DF2_MAX_TENSORS
    ja .bad_hdr
    mov [df2_tcount],r12

    mov r14d,32
.kv_lp:
    test r13,r13
    jz .kv_done
    mov rbx,rsi
    lodsq
    add rsi,rax
    mov eax,[rsi]
    add rsi,4
    push rax
    push rsi
    lea rdi,[df2_k_align]
    mov rsi,rbx
    call df2_equal
    pop rsi
    pop rax
    jne .kv_skip
    cmp eax,4
    jne .kv_skip
    mov r14d,[rsi]
.kv_skip:
    call df2_skip_val
    dec r13
    jmp .kv_lp
.kv_done:

    lea rbx,[df2_tensors]
    mov rcx,r12
.t_lp:
    test rcx,rcx
    jz .t_done
    mov [rbx+DF2GGTensor.name],rsi
    lodsq
    add rsi,rax
    mov eax,[rsi]
    add rsi,4
    mov dword [rbx+DF2GGTensor.k],1
    mov dword [rbx+DF2GGTensor.n],1
    cmp eax,1
    jb .bad_hdr
    cmp eax,4
    ja .bad_hdr
    mov rdx,[rsi]
    mov [rbx+DF2GGTensor.k],edx
    add rsi,8
    cmp eax,1
    je .dims_done
    mov rdx,[rsi]
    mov [rbx+DF2GGTensor.n],edx
    add rsi,8
    sub eax,2
    shl eax,3
    add rsi,rax
.dims_done:
    mov eax,[rsi]
    mov [rbx+DF2GGTensor.type],eax
    mov rdx,[rsi+4]
    mov [rbx+DF2GGTensor.offset],rdx
    add rsi,12
    add rbx,DF2GGTensor_size
    dec rcx
    jmp .t_lp
.t_done:

    test r14,r14
    jz .bad_hdr
    lea rcx,[r14-1]
    test r14,rcx
    jnz .bad_hdr
    mov rax,rsi
    sub rax,[df2_file_base]
    add rax,rcx
    not rcx
    and rax,rcx
    add rax,[df2_file_base]
    cmp rax,[df2_file_end]
    ja .bad_hdr
    mov [df2_data_base],rax

    lea rdi,[df2_m_loading]
    call kfd_print_str

    ; Host mmap pointers for selector_predecessor and selector_successor
    lea rdi,[df2_t_sel_prev]
    call df2_find_req
    mov rdx,[rax+DF2GGTensor.offset]
    add rdx,[df2_data_base]
    mov [g_df2_sel_prev_host],rdx

    lea rdi,[df2_t_sel_next]
    call df2_find_req
    mov rdx,[rax+DF2GGTensor.offset]
    add rdx,[df2_data_base]
    mov [g_df2_sel_next_host],rdx

    ; Allocate single contiguous VRAM_PUBLIC weight arena (448 MiB)
    mov rdi,DF2_VRAM_BYTES
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad_alloc
    mov [df2_vram_base],rax
    mov [df2_vram_cur],rax
    add rax,DF2_VRAM_BYTES
    mov [df2_vram_end],rax

    ; Upload small top-level tensors (BF16 selector_hidden, F32 norms)
    lea rdi,[df2_t_sel_hid]
    mov rsi,IK_D_MODEL * DF2_SEL_RANK * 2
    call df2_copy_raw_to_vram
    mov [g_df2_sel_hidden],rax

    lea rdi,[df2_t_enc_norm]
    mov rsi,IK_D_MODEL * 4
    call df2_copy_raw_to_vram
    mov [g_df2_enc_norm],rax

    lea rdi,[df2_t_out_norm]
    mov rsi,IK_D_MODEL * 4
    call df2_copy_raw_to_vram
    mov [g_df2_out_norm],rax

    ; Repack fc.weight [9216, 2304] BF16 -> Q8_0 (2304 rows x 288*34 B)
    mov rdi,IK_D_MODEL * (4 * IK_D_Q8_0_BYTES)
    call df2_vram_bump
    mov [g_df2_fc_q8],rax
    lea rdi,[df2_t_fc]
    mov rsi,rax
    mov edx,IK_D_MODEL
    mov ecx,4 * IK_D_MODEL
    call df2_repack_tensor_at

    ; Repack and upload all 5 layers + allocate SWA-2048 F16 KV cache (4096-entry ring)
    xor r12d,r12d
    lea r13,[g_df2_layers]
.ly_lp:
    cmp r12d,DF2_N_LAYER
    jae .ly_done

%macro DF2_COPY_RAW 3
    mov edi,r12d
    lea rsi,[%1]
    call df2_make_blk_name
    mov rdi,rax
    mov rsi,%2
    call df2_copy_raw_to_vram
    mov [r13 + %3],rax
%endmacro

    DF2_COPY_RAW df2_s_attn_norm,  IK_D_MODEL * 4,                  DF2Layer.attn_norm
    DF2_COPY_RAW df2_s_attn_cbase, IK_D_MODEL * DF2_CONV_K * 2 * 4, DF2Layer.attn_conv_base
    DF2_COPY_RAW df2_s_attn_cproj, IK_D_MODEL * DF2_CONV_PROJ * 2,  DF2Layer.attn_conv_proj
    DF2_COPY_RAW df2_s_attn_qn,    IK_HEAD_DIM * 4,                 DF2Layer.attn_q_norm
    DF2_COPY_RAW df2_s_attn_kn,    IK_HEAD_DIM * 4,                 DF2Layer.attn_k_norm
    DF2_COPY_RAW df2_s_ffn_norm,   IK_D_MODEL * 4,                  DF2Layer.ffn_norm
    DF2_COPY_RAW df2_s_ffn_cbase,  IK_D_MODEL * DF2_CONV_K * 2 * 4, DF2Layer.ffn_conv_base
    DF2_COPY_RAW df2_s_ffn_cproj,  IK_D_MODEL * DF2_CONV_PROJ * 2,  DF2Layer.ffn_conv_proj

    ; Concatenated Q+K+V (6144 rows x 2448 B) with attn_kv view at +4096 rows
    mov rdi,(DF2_Q_DIM + 2 * DF2_KV_DIM) * IK_D_Q8_0_BYTES
    call df2_vram_bump
    mov [r13 + DF2Layer.attn_qkv],rax
    mov r14,rax

    mov edi,r12d
    lea rsi,[df2_s_attn_q]
    call df2_make_blk_name
    mov rdi,rax
    mov rsi,r14
    mov edx,DF2_Q_DIM
    mov ecx,IK_D_MODEL
    call df2_repack_tensor_at
    mov [r13 + DF2Layer.attn_kv],rax
    mov r14,rax

    mov edi,r12d
    lea rsi,[df2_s_attn_k]
    call df2_make_blk_name
    mov rdi,rax
    mov rsi,r14
    mov edx,DF2_KV_DIM
    mov ecx,IK_D_MODEL
    call df2_repack_tensor_at
    mov r14,rax

    mov edi,r12d
    lea rsi,[df2_s_attn_v]
    call df2_make_blk_name
    mov rdi,rax
    mov rsi,r14
    mov edx,DF2_KV_DIM
    mov ecx,IK_D_MODEL
    call df2_repack_tensor_at

    ; attn_output (2304 rows x 4096 cols -> 128*34 = 4352 B/row)
    mov rdi,IK_D_MODEL * ((DF2_Q_DIM / 32) * 34)
    call df2_vram_bump
    mov [r13 + DF2Layer.attn_o],rax
    mov r14,rax
    mov edi,r12d
    lea rsi,[df2_s_attn_o]
    call df2_make_blk_name
    mov rdi,rax
    mov rsi,r14
    mov edx,IK_D_MODEL
    mov ecx,DF2_Q_DIM
    call df2_repack_tensor_at

    ; Concatenated Gate+Up (13824 rows x 2448 B)
    mov rdi,(2 * DF2_D_FF) * IK_D_Q8_0_BYTES
    call df2_vram_bump
    mov [r13 + DF2Layer.ffn_gu],rax
    mov r14,rax

    mov edi,r12d
    lea rsi,[df2_s_ffn_gate]
    call df2_make_blk_name
    mov rdi,rax
    mov rsi,r14
    mov edx,DF2_D_FF
    mov ecx,IK_D_MODEL
    call df2_repack_tensor_at
    mov r14,rax

    mov edi,r12d
    lea rsi,[df2_s_ffn_up]
    call df2_make_blk_name
    mov rdi,rax
    mov rsi,r14
    mov edx,DF2_D_FF
    mov ecx,IK_D_MODEL
    call df2_repack_tensor_at

    ; ffn_down (2304 rows x 6912 cols -> 216*34 = 7344 B/row)
    mov rdi,IK_D_MODEL * ((DF2_D_FF / 32) * 34)
    call df2_vram_bump
    mov [r13 + DF2Layer.ffn_down],rax
    mov r14,rax
    mov edi,r12d
    lea rsi,[df2_s_ffn_down]
    call df2_make_blk_name
    mov rdi,rax
    mov rsi,r14
    mov edx,IK_D_MODEL
    mov ecx,DF2_D_FF
    call df2_repack_tensor_at

    ; Allocate K_cache + V_cache for IK_MAX_SLOTS (2 * IK_MAX_SLOTS * 8 MiB)
    mov rdi,IK_MAX_SLOTS * DF2_KV_SLOT_BYTES * 2
    mov rsi,KFD_ALLOC_VRAM
    call kfd_alloc
    test rax,rax
    jz .bad_alloc
    mov [r13 + DF2Layer.k_cache],rax
    add rax,IK_MAX_SLOTS * DF2_KV_SLOT_BYTES
    mov [r13 + DF2Layer.v_cache],rax
    mov qword [r13 + DF2Layer._pad],0

    add r13,DF2Layer_size
    inc r12d
    jmp .ly_lp

.ly_done:
    ; Copy selector_predecessor and selector_successor (~195 MiB) to anon mmap and munmap 1.2 GiB GGUF
    xor edi,edi
    mov rsi,(2 * IK_VOCAB * DF2_SEL_RANK * 2)
    mov edx,(PROT_READ | PROT_WRITE)
    mov r10d,(MAP_PRIVATE | MAP_ANONYMOUS)
    mov r8,-1
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    cmp rax,-4095
    jae .df2_keep_mmap
    mov r12,rax
    mov rdi,r12
    mov rsi,[g_df2_sel_prev_host]
    mov rcx,(IK_VOCAB * DF2_SEL_RANK * 2) / 8
    rep movsq
    mov [g_df2_sel_prev_host],r12
    lea r13,[r12 + IK_VOCAB * DF2_SEL_RANK * 2]
    mov rdi,r13
    mov rsi,[g_df2_sel_next_host]
    mov rcx,(IK_VOCAB * DF2_SEL_RANK * 2) / 8
    rep movsq
    mov [g_df2_sel_next_host],r13
    mov rdi,[df2_file_base]
    mov rsi,[df2_file_end]
    sub rsi,rdi
    mov eax,SYS_munmap
    syscall
    mov qword [df2_file_base],0
.df2_keep_mmap:
    mov dword [g_df2_enabled],1
    lea rdi,[df2_m_ready]
    call kfd_print_str
    mov eax,1
    jmp .ret

.close_miss:
    mov edi,r12d
    mov eax,SYS_close
    syscall
.not_found:
    xor eax,eax
.ret:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.bad_hdr:
    mov rdi,0xDF10
    jmp df2_fatal
.bad_alloc:
    mov rdi,0xDF11
    jmp df2_fatal

; ============================================================================
; Math helpers for CPU selector walk (FP64 exp, softcap30, SplitMix64)
; ============================================================================
df2_exp_f64_le0:
    vucomisd xmm0,xmm0
    jp .ez
    vminsd xmm0,xmm0,[df2_zero_f64]
    vucomisd xmm0,[df2_neg88]
    jb .ez
    vmulsd xmm1,xmm0,[df2_inv_ln2]
    vcvtsd2si eax,xmm1
    vcvtsi2sd xmm2,xmm2,eax
    vmulsd xmm2,xmm2,[df2_ln2]
    vsubsd xmm0,xmm0,xmm2
    vmovsd xmm1,[df2_c7]
    vmulsd xmm1,xmm1,xmm0
    vaddsd xmm1,xmm1,[df2_c6]
    vmulsd xmm1,xmm1,xmm0
    vaddsd xmm1,xmm1,[df2_c5]
    vmulsd xmm1,xmm1,xmm0
    vaddsd xmm1,xmm1,[df2_c4]
    vmulsd xmm1,xmm1,xmm0
    vaddsd xmm1,xmm1,[df2_c3]
    vmulsd xmm1,xmm1,xmm0
    vaddsd xmm1,xmm1,[df2_c2]
    vmulsd xmm1,xmm1,xmm0
    vaddsd xmm1,xmm1,[df2_one_f64]
    vmulsd xmm1,xmm1,xmm0
    vaddsd xmm1,xmm1,[df2_one_f64]
    add eax,1023
    movsxd rax,eax
    shl rax,52
    vmovq xmm2,rax
    vmulsd xmm0,xmm1,xmm2
    ret
.ez:
    vxorpd xmm0,xmm0,xmm0
    ret

; df2_softcap30_f32(xmm0 = raw_f32) -> xmm0 = 30.0f * tanh(raw / 30.0f)
df2_softcap30_f32:
    vucomiss xmm0,xmm0
    jp .sc_nan
    vcvtss2sd xmm0,xmm0,xmm0
    vmulsd xmm0,xmm0,[df2_inv30_f64]
    vmovq rax,xmm0
    mov rdx,rax
    and rdx,[df2_sign_f64]          ; sign bit
    and rax,[df2_abs_f64]           ; |x|
    vmovq xmm0,rax
    vmulsd xmm0,xmm0,[df2_neg2_f64] ; -2 * |x|
    push rdx
    call df2_exp_f64_le0            ; e = exp(-2|x|)
    pop rdx
    vmovsd xmm1,[df2_one_f64]
    vsubsd xmm2,xmm1,xmm0           ; 1 - e
    vaddsd xmm1,xmm1,xmm0           ; 1 + e
    vdivsd xmm0,xmm2,xmm1           ; |tanh(x)|
    vmovq rax,xmm0
    or rax,rdx                      ; copysign
    vmovq xmm0,rax
    vmulsd xmm0,xmm0,[df2_cap30_f64]
    vcvtsd2ss xmm0,xmm0,xmm0
    ret
.sc_nan:
    mov eax,0xFF800000
    vmovd xmm0,eax
    ret

df2_splitmix64_u01:
    mov rax,[rdi]
    mov rcx,0x9E3779B97F4A7C15
    add rax,rcx
    mov [rdi],rax
    mov rdx,rax
    shr rdx,30
    xor rax,rdx
    mov rcx,0xBF58476D1CE4E5B9
    imul rax,rcx
    mov rdx,rax
    shr rdx,27
    xor rax,rdx
    mov rcx,0x94D049BB133111EB
    imul rax,rcx
    mov rdx,rax
    shr rdx,31
    xor rax,rdx
    shr rax,11
    vcvtsi2sd xmm0,xmm0,rax
    vmulsd xmm0,xmm0,[df2_inv_2p53]
    ret

; Compute 16 post-softcapped selector scores for position p into df2_scores_f32[0..15]
; Inputs: edi = prev_id, rsi = &cand[p,0], rdx = &unary[p,0], rcx = &gates[p,0]
df2_score_pos:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rsi                 ; cand_p
    mov r13,rdx                 ; unary_p

    ; Build cond[0..255] = bf16(sel_prev[prev_id, r]) * gates[p, r]
    mov eax,edi
    cmp eax,IK_VOCAB
    jb .pid_ok
    xor eax,eax
.pid_ok:
    shl rax,9                   ; prev_id * 512 B (256 * BF16)
    add rax,[g_df2_sel_prev_host]
    lea rdi,[df2_cond_vec]
    xor r8d,r8d
.cond_lp:
    vpmovzxwd ymm0,[rax + r8*2]
    vpslld ymm0,ymm0,16
    vmulps ymm0,ymm0,[rcx + r8*4]
    vmovaps [rdi + r8*4],ymm0
    add r8d,8
    cmp r8d,DF2_SEL_RANK
    jb .cond_lp

    ; Evaluate 16 candidates
    mov r14,[g_df2_sel_next_host]
    xor r15d,r15d               ; k = 0..15
.cand_lp:
    mov eax,[r12 + r15*4]
    cmp eax,IK_VOCAB
    jb .cid_ok
    xor eax,eax
.cid_ok:
    shl rax,9                   ; cid * 512 B
    add rax,r14
    vxorps ymm1,ymm1,ymm1
    xor r8d,r8d
.dot_lp:
    vpmovzxwd ymm0,[rax + r8*2]
    vpslld ymm0,ymm0,16
    vfmadd231ps ymm1,ymm0,[rdi + r8*4]
    add r8d,8
    cmp r8d,DF2_SEL_RANK
    jb .dot_lp

    ; Horizontal sum ymm1 -> xmm0
    vextractf128 xmm2,ymm1,1
    vaddps xmm1,xmm1,xmm2
    vhaddps xmm1,xmm1,xmm1
    vhaddps xmm0,xmm1,xmm1

    ; raw_score = unary[p, k] + dot, then softcap30
    vaddss xmm0,xmm0,[r13 + r15*4]
    call df2_softcap30_f32
    lea rbx,[df2_scores_f32]
    vmovss [rbx + r15*4],xmm0

    inc r15d
    cmp r15d,DF2_SEL_TOPK
    jb .cand_lp

    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; df2_select_walk(edi = anchor_tok, rsi = u32* cand[7,16],
;                 rdx = f32* unary[7,16], rcx = f32* gates[7,256],
;                 r8  = u32* out_draft[7])
; Greedy 7-step selector walk with post-correction 30*tanh(s/30) softcap.
; ============================================================================
df2_select_walk:
    xor r9d,r9d                 ; out_probs = NULL
    sub rsp,8
    mov qword [rsp],0           ; params = NULL (greedy)
    call df2_select_walk_sample
    add rsp,8
    ret

; ============================================================================
; df2_select_walk_sample(edi = anchor_tok, rsi = u32* cand[7,16],
;                        rdx = f32* unary[7,16], rcx = f32* gates[7,256],
;                        r8  = u32* out_draft[7], r9 = f32* out_probs[7,16],
;                        [rsp+8] = SampParams* params)
; Walks 7 positions; applies card sampling when params != NULL && temp > 0 &&
; top_k != 1, otherwise greedy argmax. Writes normalized top-16 draft probs
; aligned to cand[p, 0..15] when out_probs != NULL.
; ============================================================================
df2_select_walk_sample:
    mov rax,[rsp + 8]           ; params* (7th arg)
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov [rsp + 0],r8            ; out_draft
    mov [rsp + 8],r9            ; out_probs
    mov [rsp + 16],rax          ; params
    mov [rsp + 24],rcx          ; gates_base

    mov r12d,edi                ; prev_id
    mov r13,rsi                 ; cand_base
    mov r14,rdx                 ; unary_base
    xor ebp,ebp                 ; p = 0..6

.pos_lp:
    mov eax,[df2_walk_n_steps]
    test eax,eax
    jnz .pos_lim_chk
    mov eax,DF2_N_DRAFT
    jmp .pos_lim_ok
.pos_lim_chk:
    cmp eax,DF2_N_DRAFT
    jbe .pos_lim_ok
    mov eax,DF2_N_DRAFT
.pos_lim_ok:
    cmp ebp,eax
    jae .walk_done

    mov r9,rbp
    shl r9,6                    ; p * 64 B (16 * 4 B)
    lea rsi,[r13 + r9]
    lea rdx,[r14 + r9]
    mov rcx,rbp
    shl rcx,10                  ; p * 1024 B (256 * 4 B)
    add rcx,[rsp + 24]
    mov edi,r12d
    call df2_score_pos

    ; Check greedy vs stochastic sampling
    mov rbx,[rsp + 16]          ; params
    test rbx,rbx
    jz .do_greedy
    vmovss xmm0,[rbx + 0]       ; temp
    vxorps xmm1,xmm1,xmm1
    vucomiss xmm0,xmm1
    jbe .do_greedy
    cmp dword [rbx + 8],1       ; top_k == 1
    je .do_greedy

    ; Copy 16 (score, k_idx, cid) into sort buffers (sanitizing NaN -> -Inf)
    mov r9,rbp
    shl r9,6
    lea rsi,[r13 + r9]          ; &cand[p, 0]
    xor ecx,ecx
    mov r8d,0xFF800000
.cp_s:
    vmovss xmm0,[df2_scores_f32 + rcx*4]
    vucomiss xmm0,xmm0
    mov eax,[df2_scores_f32 + rcx*4]
    jp .cp_s_nan
    jmp .cp_s_st
.cp_s_nan:
    mov eax,r8d
.cp_s_st:
    mov [df2_sort_vals + rcx*4],eax
    mov [df2_sort_kidx + rcx*4],ecx
    mov eax,[rsi + rcx*4]
    mov [df2_sort_cids + rcx*4],eax
    inc ecx
    cmp ecx,DF2_SEL_TOPK
    jb .cp_s

    ; Insertion sort 16 elements descending by score, tie-break ascending by cid
    mov ecx,1
.ins_i:
    cmp ecx,DF2_SEL_TOPK
    jae .ins_done
    vmovss xmm1,[df2_sort_vals + rcx*4]
    mov r8d,[df2_sort_kidx + rcx*4]
    mov r9d,[df2_sort_cids + rcx*4]
    mov edx,ecx
.ins_j:
    test edx,edx
    jz .ins_put
    lea eax,[edx - 1]
    vmovss xmm0,[df2_sort_vals + rax*4]
    mov r10d,[df2_sort_cids + rax*4]
    vucomiss xmm1,xmm0
    ja .ins_sh
    jb .ins_put
    jp .ins_put
    cmp r10d,r9d
    jbe .ins_put
.ins_sh:
    vmovss [df2_sort_vals + rdx*4],xmm0
    mov r11d,[df2_sort_kidx + rax*4]
    mov [df2_sort_kidx + rdx*4],r11d
    mov [df2_sort_cids + rdx*4],r10d
    mov edx,eax
    jmp .ins_j
.ins_put:
    vmovss [df2_sort_vals + rdx*4],xmm1
    mov [df2_sort_kidx + rdx*4],r8d
    mov [df2_sort_cids + rdx*4],r9d
    inc ecx
    jmp .ins_i
.ins_done:

    ; Apply top_k (count in r15d <= 16)
    mov r15d,DF2_SEL_TOPK
    mov eax,[rbx + 8]
    test eax,eax
    jz .tk_ok
    cmp eax,r15d
    jae .tk_ok
    mov r15d,eax
.tk_ok:

    ; FP64 softmax weights w[i] = exp((v[i] - v[0]) / temp)
    vcvtss2sd xmm6,xmm6,[df2_sort_vals]
    vcvtss2sd xmm7,xmm7,[rbx + 0]
    vmovsd xmm0,[df2_one_f64]
    vdivsd xmm7,xmm0,xmm7       ; 1.0 / temp
    vxorpd xmm8,xmm8,xmm8       ; Z = 0.0
    xor r11d,r11d
.sm_lp:
    cmp r11d,r15d
    jae .sm_done
    vcvtss2sd xmm0,xmm0,[df2_sort_vals + r11*4]
    vsubsd xmm0,xmm0,xmm6
    vmulsd xmm0,xmm0,xmm7
    call df2_exp_f64_le0
    vmovsd [df2_sort_probs + r11*8],xmm0
    vaddsd xmm8,xmm8,xmm0
    inc r11d
    jmp .sm_lp
.sm_done:

    ; min_p truncation
    vcvtss2sd xmm3,xmm3,[rbx + 12]
    vucomisd xmm3,[df2_zero_f64]
    jbe .mp_done
    vmovsd xmm8,[df2_sort_probs]
    mov r11d,1
.mp_lp:
    cmp r11d,r15d
    jae .mp_cut
    vmovsd xmm0,[df2_sort_probs + r11*8]
    vucomisd xmm0,xmm3
    jb .mp_cut
    vaddsd xmm8,xmm8,xmm0
    inc r11d
    jmp .mp_lp
.mp_cut:
    mov r15d,r11d
.mp_done:

    ; top_p truncation
    vcvtss2sd xmm3,xmm3,[rbx + 4]
    vucomisd xmm3,[df2_zero_f64]
    jbe .tp_done
    vucomisd xmm3,[df2_one_f64]
    jae .tp_done
    vmulsd xmm4,xmm3,xmm8
    vxorpd xmm5,xmm5,xmm5
    xor r11d,r11d
.tp_lp:
    cmp r11d,r15d
    jae .tp_cut
    vaddsd xmm5,xmm5,[df2_sort_probs + r11*8]
    inc r11d
    vucomisd xmm5,xmm4
    jae .tp_cut
    jmp .tp_lp
.tp_cut:
    mov r15d,r11d
    vmovsd xmm8,xmm5,xmm5
.tp_done:

    ; Write normalized probabilities aligned to cand[p, 0..15] if out_probs != 0
    mov rdi,[rsp + 8]
    test rdi,rdi
    jz .probs_done
    mov r9,rbp
    shl r9,6
    add rdi,r9
    xor eax,eax
    mov ecx,DF2_SEL_TOPK
    rep stosd
    mov rdi,[rsp + 8]
    add rdi,r9
    vmovsd xmm0,[df2_one_f64]
    vdivsd xmm9,xmm0,xmm8       ; inv_Z
    xor r11d,r11d
.wp_lp:
    cmp r11d,r15d
    jae .probs_done
    vmovsd xmm0,[df2_sort_probs + r11*8]
    vmulsd xmm0,xmm0,xmm9
    vcvtsd2ss xmm0,xmm0,xmm0
    mov eax,[df2_sort_kidx + r11*4]
    vmovss [rdi + rax*4],xmm0
    inc r11d
    jmp .wp_lp
.probs_done:

    ; Inverse-CDF draw from params->rng_state
    lea rdi,[rbx + 16]
    call df2_splitmix64_u01
    vmulsd xmm0,xmm0,xmm8
    vxorpd xmm5,xmm5,xmm5
    xor r11d,r11d
.cdf_lp:
    cmp r11d,r15d
    jae .cdf_last
    vaddsd xmm5,xmm5,[df2_sort_probs + r11*8]
    vucomisd xmm5,xmm0
    ja .cdf_pick
    inc r11d
    jmp .cdf_lp
.cdf_last:
    lea r11d,[r15d - 1]
.cdf_pick:
    vmovsd xmm0,[df2_sort_probs + r11*8]
    vdivsd xmm0,xmm0,xmm8
    vcvtsd2ss xmm0,xmm0,xmm0
    vmovss [df2_chosen_conf + rbp*4],xmm0
    mov r12d,[df2_sort_cids + r11*4]
    mov rax,[rsp + 0]
    mov [rax + rbp*4],r12d
    jmp .next_pos

.do_greedy:
    mov r9,rbp
    shl r9,6
    lea rsi,[r13 + r9]
    vmovss xmm7,[df2_neg_inf_f32]
    xor r11d,r11d               ; best_k
    mov r10d,0xFFFFFFFF         ; best_cid (lowest cid breaks equal ties, matching sort)
    xor ecx,ecx
.gd_lp:
    vmovss xmm0,[df2_scores_f32 + rcx*4]
    mov eax,[rsi + rcx*4]
    vucomiss xmm0,xmm7
    ja .gd_take
    jb .gd_nb
    jp .gd_nb
    cmp eax,r10d
    jae .gd_nb
.gd_take:
    vmovss xmm7,xmm0,xmm0
    mov r11d,ecx
    mov r10d,eax
.gd_nb:
    inc ecx
    cmp ecx,DF2_SEL_TOPK
    jb .gd_lp

    ; Softmax confidence of greedy pick over top-16 candidates: p = 1 / sum(exp(s[k] - max))
    vcvtss2sd xmm6,xmm6,xmm7
    vxorpd xmm8,xmm8,xmm8
    xor ecx,ecx
.gd_sm_lp:
    cmp ecx,DF2_SEL_TOPK
    jae .gd_sm_done
    vcvtss2sd xmm0,xmm0,[df2_scores_f32 + rcx*4]
    vsubsd xmm0,xmm0,xmm6
    push rcx
    sub rsp,8
    call df2_exp_f64_le0
    add rsp,8
    pop rcx
    vaddsd xmm8,xmm8,xmm0
    inc ecx
    jmp .gd_sm_lp
.gd_sm_done:
    vmovsd xmm0,[df2_one_f64]
    vdivsd xmm0,xmm0,xmm8
    vcvtsd2ss xmm0,xmm0,xmm0
    vmovss [df2_chosen_conf + rbp*4],xmm0

    mov r9,rbp
    shl r9,6
    lea rsi,[r13 + r9]
    mov r12d,[rsi + r11*4]
    mov rax,[rsp + 0]
    mov [rax + rbp*4],r12d

    ; If out_probs != 0, write one-hot distribution at best_k
    mov rdi,[rsp + 8]
    test rdi,rdi
    jz .next_pos
    add rdi,r9
    xor eax,eax
    mov ecx,DF2_SEL_TOPK
    rep stosd
    mov rdi,[rsp + 8]
    add rdi,r9
    mov eax,[df2_one_f32]
    mov [rdi + r11*4],eax

.next_pos:
    inc ebp
    jmp .pos_lp

.walk_done:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
