; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/gguf_inkling2.asm
; Zero-libc GGUF v3 loader, VRAM uploader, host Q8_0 embedder, and UE4M3 LUT.
;
; Loads Inkling-2-Mini-UD-Q4_K_M.gguf (744 tensors):
;   - Keeps token_embd.weight (Q8_0) in host mmap; uploads output.weight
;     cropped to IK_VOCAB (200058) rows and packs all trunk + loop weights.
;   - Concatenates attn_q, attn_rel, attn_gate, attn_k, attn_v into contiguous
;     layer.attn_qrgkv (8576 x 2448 B) in VRAM for each of the 24 layers.
;   - Allocates F16 KV cache for 48 cache slots x IK_MAX_SLOTS and zeroed
;     conv state arena (IK_MAX_SLOTS x IK_CONV_SEQ_BYTES).
;   - Exports inkling2_load_model, inkling2_embed_tokens,
;     inkling2_embed_tokens_raw, inkling2_upload_ue4m3_lut.
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "inkling2_consts.inc"

extern kfd_alloc
extern kfd_print_str
extern kfd_print_hex64

%define MAX_TENSORS         1024
%define WEIGHT_VRAM_BYTES   (15 * 0x40000000 + 0x01000000)

struc GGTensor
    .name:      resq 1          ; ptr to {u64 len, bytes}
    .k:         resd 1
    .n:         resd 1
    .type:      resd 1
    ._pad:      resd 1
    .offset:    resq 1
endstruc

section .rodata
meta_width:     db 1,1,2,2,4,4,4,1,0,0,8,8,8
k_align:        db 'general.alignment',0

t_tok_embd:     db 'token_embd.weight',0
t_tok_norm:     db 'token_embd_norm.weight',0
t_output:       db 'output.weight',0
t_output_norm:  db 'output_norm.weight',0
t_output_resq:  db 'output_res_query.weight',0

s_attn_q:       db '.attn_q.weight',0
s_attn_rel:     db '.attn_rel.weight',0
s_attn_gate:    db '.attn_gate.weight',0
s_attn_k:       db '.attn_k.weight',0
s_attn_v:       db '.attn_v.weight',0
s_attn_o:       db '.attn_output.weight',0
s_attn_resq:    db '.attn_res_query.weight',0
s_attn_norm:    db '.attn_norm.weight',0
s_attn_q_norm:  db '.attn_q_inp_norm.weight',0
s_attn_k_norm:  db '.attn_k_inp_norm.weight',0
s_attn_v_norm:  db '.attn_v_inp_norm.weight',0
s_attn_k_conv:  db '.attn_k_conv.weight',0
s_attn_v_conv:  db '.attn_v_conv.weight',0
s_attn_pconv:   db '.attn_post_conv.weight',0
s_attn_kcproj:  db '.attn_k_conv_proj.weight',0
s_attn_vcproj:  db '.attn_v_conv_proj.weight',0
s_attn_qclip:   db '.attn_q_clip.weight',0
s_attn_rclip:   db '.attn_rel_clip.weight',0
s_attn_rbias:   db '.attn_rel_bias.weight',0
s_attn_sink:    db '.attn_sink_proj.weight',0
s_ffn_resq:     db '.ffn_res_query.weight',0
s_ffn_norm:     db '.ffn_norm.weight',0
s_ffn_ginp:     db '.ffn_gate_inp.weight',0
s_exp_bias:     db '.exp_probs_b.bias',0
s_ffn_gu:       db '.ffn_gate_up_exps.weight',0
s_ffn_gu_sc:    db '.ffn_gate_up_exps.scale',0
s_ffn_dn:       db '.ffn_down_exps.weight',0
s_ffn_dn_sc:    db '.ffn_down_exps.scale',0
s_ffn_pconv:    db '.ffn_post_conv.weight',0

s_loop_msgq:    db '.loop_msg_query.weight',0
s_lq_dn:        db '.loop_q_ctrl_down.weight',0
s_lq_gn:        db '.loop_q_ctrl_gain.weight',0
s_lq_fg:        db '.loop_q_ctrl_forget.weight',0
s_lk_dn:        db '.loop_k_ctrl_down.weight',0
s_lk_gn:        db '.loop_k_ctrl_gain.weight',0
s_lk_fg:        db '.loop_k_ctrl_forget.weight',0
s_lv_dn:        db '.loop_v_ctrl_down.weight',0
s_lv_gn:        db '.loop_v_ctrl_gain.weight',0
s_lv_fg:        db '.loop_v_ctrl_forget.weight',0
s_lf_dn:        db '.loop_ffn_ctrl_down.weight',0
s_lf_gn:        db '.loop_ffn_ctrl_gain.weight',0
s_lf_fg:        db '.loop_ffn_ctrl_forget.weight',0

m_uploading:    db 'IK2-KFD: uploading Inkling-2-Mini weights to GPU...',10,0
m_uploaded:     db 'IK2-KFD: weights, KV cache, and conv state ready.',10,0
m_err_gguf:     db 'IK2-KFD FATAL: GGUF load error code=0x',0
m_nl:           db 10,0

align 4
f_inv_2304:     dd F32_INV_2304
f_eps_1e6:      dd F32_EPS_1E6
f_one:          dd F32_ONE
f_inv_1024:     dd 0x3A800000   ; 2^-10 = 1.0f / 1024.0f

section .bss
align 16
global g_phys_layers
global g_loop_layers
global g_cache_slots
global g_output_w
global g_output_norm
global g_output_res_query
global g_tok_embd_host
global g_tok_embd_gpu
global g_tok_embd_norm_host
global g_tok_embd_norm_gpu
global g_kv_base
global g_conv_base
global g_lmh_w2bit

g_phys_layers:          resb IK_N_PHYS * IKPhysLayer_size
g_loop_layers:          resb IK_LOOP_LEN * IKLoopLayer_size
g_cache_slots:          resb IK_N_CACHE_SLOTS * IKCacheSlot_size
g_output_w:             resq 1
g_output_norm:          resq 1
g_output_res_query:     resq 1
g_tok_embd_host:        resq 1
g_tok_embd_gpu:         resq 1
g_tok_embd_norm_host:   resq 1
g_tok_embd_norm_gpu:    resq 1
g_kv_base:              resq 1
g_conv_base:            resq 1
g_lmh_w2bit:            resq 1

file_base:              resq 1
file_end:               resq 1
data_base:              resq 1
vram_base:              resq 1
vram_cursor:            resq 1
vram_end:               resq 1
tensor_count:           resq 1
tensors:                resb MAX_TENSORS * GGTensor_size

name_buf:               resb 128
stat_buf:               resb 144
alignb 16
embd_tmp_f32:           resd IK_D_MODEL

section .text
global inkling2_load_model
global inkling2_embed_tokens
global inkling2_embed_tokens_raw
global inkling2_upload_ue4m3_lut

gg_fatal:
    push rdi
    lea rdi,[m_err_gguf]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

; mmap_ro_file(rdi = path) -> rax = base, rdx = size
mmap_ro_file:
    push r12
    push r13
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .err
    mov r12,rax

    mov edi,r12d
    lea rsi,[stat_buf]
    mov eax,SYS_fstat
    syscall
    test rax,rax
    js .err
    mov r13,[stat_buf+48]       ; st_size

    xor edi,edi
    mov rsi,r13
    mov edx,PROT_READ
    mov r10d,MAP_PRIVATE
    mov r8d,r12d
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    cmp rax,-4095
    jae .err
    push rax
    mov edi,r12d
    mov eax,SYS_close
    syscall
    pop rax
    mov rdx,r13
    pop r13
    pop r12
    ret
.err:
    mov rdi,rax
    jmp gg_fatal

; alloc_vram_contig(rdi = total_bytes) -> rax = base_va
alloc_vram_contig:
    push rbx
    push r12
    push r13
    mov r12,rdi                 ; remaining bytes
    xor r13d,r13d               ; first chunk VA
.lp:
    test r12,r12
    jz .done
    mov rbx,0x40000000          ; 1 GiB max chunk
    cmp r12,rbx
    jae .do_alloc
    mov rbx,r12
    add rbx,0xFFFF
    and rbx,-0x10000            ; 64 KiB aligned tail keeps VA contiguous
.do_alloc:
    mov rdi,rbx
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .fail
    test r13,r13
    jnz .have_base
    mov r13,rax
.have_base:
    cmp r12,rbx
    jbe .done
    sub r12,rbx
    jmp .lp
.done:
    mov rax,r13
    pop r13
    pop r12
    pop rbx
    ret
.fail:
    mov rdi,0xDEAD0003
    jmp gg_fatal

; gg_skip_val(rsi = ptr, eax = type) -> rsi advanced
gg_skip_val:
    xor ecx,ecx
gg_skip_val_d:
    cmp ecx,16
    ja .bad
    cmp eax,8                   ; string
    je .str
    cmp eax,9                   ; array
    je .arr
    cmp eax,12
    ja .bad
    lea rdx,[meta_width]
    movzx eax,byte [rdx+rax]
    add rsi,rax
    cmp rsi,[file_end]
    ja .bad
    ret
.str:
    lea rax,[rsi+8]
    cmp rax,[file_end]
    ja .bad
    lodsq
    mov rdx,[file_end]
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
    cmp rax,[file_end]
    ja .bad
    mov ebx,[rsi]               ; elem_type
    mov r12,[rsi+4]             ; count
    lea r13d,[ecx+1]            ; depth + 1
    add rsi,12
    cmp ebx,8
    je .arr_loop
    cmp ebx,9
    je .arr_loop
    cmp ebx,12
    ja .bad
    lea rdx,[meta_width]
    movzx eax,byte [rdx+rbx]
    mov rdx,[file_end]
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
    call gg_skip_val_d
    dec r12
    jmp .arr_loop
.arr_done:
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov rdi,0xBAD00001
    jmp gg_fatal

; gg_equal(rdi = cstr, rsi = gg_str {u64 len, bytes}) -> ZF=1 if equal
gg_equal:
    xor ecx,ecx
.lp:
    cmp rcx,[rsi]
    je .end
    mov al,[rdi+rcx]
    test al,al
    jz .ne
    cmp al,[rsi+8+rcx]
    jne .ne
    inc rcx
    jmp .lp
.end:
    cmp byte [rdi+rcx],0
    ret
.ne:
    or eax,1
    ret

; gg_find_tensor_req(rdi = name_cstr) -> rax = ptr to GGTensor
gg_find_tensor_req:
    push rbx
    push rsi
    push rdi
    mov rcx,[tensor_count]
    lea rbx,[tensors]
.lp:
    test rcx,rcx
    jz .miss
    mov rsi,[rbx+GGTensor.name]
    push rcx
    call gg_equal
    pop rcx
    je .found
    add rbx,GGTensor_size
    dec rcx
    jmp .lp
.found:
    mov rax,rbx
    pop rdi
    pop rsi
    pop rbx
    ret
.miss:
    pop rdi
    call kfd_print_str
    lea rdi,[m_nl]
    call kfd_print_str
    mov rdi,0xDEAD0001
    jmp gg_fatal

; build_blk_name(edi = layer_idx, rsi = suffix_cstr) -> rdi = name_buf
build_blk_name:
    mov eax,edi
    lea rdi,[name_buf]
    mov dword [rdi],'blk.'
    add rdi,4
    cmp eax,10
    jb .one
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.one:
    add al,'0'
    stosb
.cp:
    lodsb
    stosb
    test al,al
    jnz .cp
    lea rdi,[name_buf]
    ret

; vram_align256() -> aligns [vram_cursor] up to 256 bytes, returns cursor in rax
vram_align256:
    mov rax,[vram_cursor]
    add rax,255
    and rax,-256
    mov [vram_cursor],rax
    ret

; vram_append_tensor(rdi = name_cstr, rsi = n_bytes) -> rax = dst_gpu_va
; Copies n_bytes from tensor data in mmap directly at [vram_cursor] without padding.
vram_append_tensor:
    push rbx
    push r12
    mov r12,rsi
    call gg_find_tensor_req
    mov rsi,[rax+GGTensor.offset]
    add rsi,[data_base]
    jc .oom
    cmp rsi,[file_end]
    ja .oom
    mov rdx,[file_end]
    sub rdx,rsi
    cmp r12,rdx
    ja .oom

    mov rdi,[vram_cursor]
    lea rbx,[rdi+r12]
    cmp rbx,[vram_end]
    ja .oom
    mov [vram_cursor],rbx

    mov rax,rdi                 ; return dst_gpu_va
    mov rcx,r12
    shr rcx,3
    rep movsq
    mov rcx,r12
    and rcx,7
    rep movsb

    pop r12
    pop rbx
    ret
.oom:
    mov rdi,0xDEAD0006
    jmp gg_fatal

; upload_tensor(rdi = name_cstr, rsi = n_bytes) -> rax = aligned dst_gpu_va
upload_tensor:
    push rdi
    push rsi
    call vram_align256
    pop rsi
    pop rdi
    jmp vram_append_tensor

; upload_blk_tensor(edi = il, rsi = suffix_cstr, rdx = n_bytes) -> rax = dst_gpu_va
upload_blk_tensor:
    push rdx
    call build_blk_name
    pop rsi
    jmp upload_tensor

; ============================================================================
; inkling2_load_model(rdi = gguf_path_cstr) -> rax = 0
; ============================================================================
inkling2_load_model:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    call mmap_ro_file
    cmp rdx,24
    jb .bad_hdr
    mov [file_base],rax
    lea rcx,[rax+rdx]
    mov [file_end],rcx
    mov rsi,rax

    ; Check magic "GGUF" and version == 3
    cmp dword [rsi],'GGUF'
    jne .bad_hdr
    cmp dword [rsi+4],3
    jne .bad_hdr
    mov r12,[rsi+8]             ; n_tensors
    mov r13,[rsi+16]            ; n_kv
    add rsi,24
    cmp r12,MAX_TENSORS
    ja .bad_hdr
    mov [tensor_count],r12

    mov r14d,32                 ; default alignment

.kv_lp:
    test r13,r13
    jz .kv_done
    mov rbx,rsi                 ; key gg_str ptr
    lodsq
    add rsi,rax
    mov eax,[rsi]               ; value type
    add rsi,4
    push rax
    push rsi
    lea rdi,[k_align]
    mov rsi,rbx
    call gg_equal
    pop rsi
    pop rax
    jne .kv_skip
    cmp eax,4
    jne .kv_skip
    mov r14d,[rsi]
.kv_skip:
    call gg_skip_val
    dec r13
    jmp .kv_lp
.kv_done:

    ; Parse tensor table
    lea rbx,[tensors]
    mov rcx,r12
.t_lp:
    test rcx,rcx
    jz .t_done
    mov [rbx+GGTensor.name],rsi
    lodsq
    add rsi,rax
    mov eax,[rsi]               ; n_dims
    add rsi,4
    mov dword [rbx+GGTensor.k],1
    mov dword [rbx+GGTensor.n],1
    cmp eax,1
    jb .bad_hdr
    cmp eax,4
    ja .bad_hdr
    mov rdx,[rsi]
    mov [rbx+GGTensor.k],edx
    add rsi,8
    cmp eax,1
    je .dims_done
    mov rdx,[rsi]
    mov [rbx+GGTensor.n],edx
    add rsi,8
    sub eax,2
    shl eax,3
    add rsi,rax
.dims_done:
    mov eax,[rsi]               ; ggml_type
    mov [rbx+GGTensor.type],eax
    mov rdx,[rsi+4]             ; offset
    mov [rbx+GGTensor.offset],rdx
    add rsi,12
    add rbx,GGTensor_size
    dec rcx
    jmp .t_lp
.t_done:

    ; Validate alignment is a non-zero power of two
    test r14,r14
    jz .bad_hdr
    lea rcx,[r14-1]
    test r14,rcx
    jnz .bad_hdr
    ; data_base = align_up(rsi - file_base, align) + file_base
    mov rax,rsi
    sub rax,[file_base]
    add rax,rcx
    not rcx
    and rax,rcx
    add rax,[file_base]
    cmp rax,[file_end]
    ja .bad_hdr
    mov [data_base],rax

    ; Keep token_embd.weight and token_embd_norm.weight host pointers
    lea rdi,[t_tok_embd]
    call gg_find_tensor_req
    mov rax,[rax+GGTensor.offset]
    add rax,[data_base]
    mov [g_tok_embd_host],rax

    lea rdi,[t_tok_norm]
    call gg_find_tensor_req
    mov rax,[rax+GGTensor.offset]
    add rax,[data_base]
    mov [g_tok_embd_norm_host],rax

    lea rdi,[m_uploading]
    call kfd_print_str

    ; Allocate contiguous VRAM arena for packed model weights
    mov rdi,WEIGHT_VRAM_BYTES
    call alloc_vram_contig
    mov [vram_base],rax
    mov [vram_cursor],rax
    mov rcx,WEIGHT_VRAM_BYTES
    add rax,rcx
    mov [vram_end],rax

    ; Upload global tensors (output.weight cropped to IK_VOCAB = 200058 rows)
    lea rdi,[t_output]
    mov rsi,IK_VOCAB * IK_D_Q8_0_BYTES
    call upload_tensor
    mov [g_output_w],rax

    ; Build 2-bit Lloyd-Max LM-head screen shadow from host mmap output.weight
    mov rdi,IK_LM_2BIT_BYTES
    call alloc_vram_contig
    mov [g_lmh_w2bit],rax
    push rax
    lea rdi,[t_output]
    call gg_find_tensor_req
    mov rsi,[rax+GGTensor.offset]
    add rsi,[data_base]
    pop rdi
    mov edx,IK_VOCAB
    call build_lmh_screen_q8

    lea rdi,[t_output_norm]
    mov rsi,IK_D_MODEL * 4
    call upload_tensor
    mov [g_output_norm],rax

    lea rdi,[t_output_resq]
    mov rsi,IK_D_MODEL * 4
    call upload_tensor
    mov [g_output_res_query],rax

    lea rdi,[t_tok_norm]
    mov rsi,IK_D_MODEL * 4
    call upload_tensor
    mov [g_tok_embd_norm_gpu],rax

    ; Upload token_embd.weight (201024 * 2448 B = 469.3 MiB) to VRAM_PUBLIC for GPU k_embed_toks
    mov rdi,IK_VOCAB_PADDED * IK_D_Q8_0_BYTES
    call alloc_vram_contig
    mov [g_tok_embd_gpu],rax
    mov rdi,rax
    mov rsi,[g_tok_embd_host]
    mov rcx,(IK_VOCAB_PADDED * IK_D_Q8_0_BYTES) / 8
    rep movsq

    ; Upload per-physical-layer weights (il = 0..23)
    xor ebx,ebx
    lea rbp,[g_phys_layers]
.layer_lp:
    cmp ebx,IK_N_PHYS
    jae .layers_done

    ; Compute is_swa = (il % 6 != 5), is_nvfp4 = (il <= 19)
    mov eax,ebx
    xor edx,edx
    mov ecx,6
    div ecx                     ; edx = il % 6
    xor r12d,r12d
    cmp edx,5
    setne r12b                  ; r12d = is_swa
    mov [rbp+IKPhysLayer.is_swa],r12d

    xor r13d,r13d
    cmp ebx,IK_NVFP4_LAST_BLK
    setbe r13b                  ; r13d = is_nvfp4
    mov [rbp+IKPhysLayer.is_nvfp4],r13d

    ; Concatenate Q(3072), R(384), Gate(3072), K(1024), V(1024) contiguously
    call vram_align256
    mov [rbp+IKPhysLayer.attn_qrgkv],rax

    mov edi,ebx
    lea rsi,[s_attn_q]
    call build_blk_name
    mov rsi,IK_Q_DIM * IK_D_Q8_0_BYTES
    call vram_append_tensor

    mov edi,ebx
    lea rsi,[s_attn_rel]
    call build_blk_name
    mov rsi,IK_REL_DIM * IK_D_Q8_0_BYTES
    call vram_append_tensor

    mov edi,ebx
    lea rsi,[s_attn_gate]
    call build_blk_name
    mov rsi,IK_Q_DIM * IK_D_Q8_0_BYTES
    call vram_append_tensor

    mov edi,ebx
    lea rsi,[s_attn_k]
    call build_blk_name
    mov rsi,IK_KV_DIM * IK_D_Q8_0_BYTES
    call vram_append_tensor

    mov edi,ebx
    lea rsi,[s_attn_v]
    call build_blk_name
    mov rsi,IK_KV_DIM * IK_D_Q8_0_BYTES
    call vram_append_tensor

    ; attn_output.weight
    mov edi,ebx
    lea rsi,[s_attn_o]
    mov rdx,IK_D_MODEL * IK_Q_Q8_0_BYTES
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_o],rax

    ; attn_res_query.weight (absent on blk.0; [2304] on SWA, [3, 2304] on Full)
    test ebx,ebx
    jz .no_resq
    mov rdx,IK_D_MODEL * 4
    test r12d,r12d
    jnz .resq_swa
    mov rdx,IK_D_MODEL * 3 * 4
.resq_swa:
    mov edi,ebx
    lea rsi,[s_attn_resq]
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_res_query],rax
.no_resq:

    ; Attention input norms and optional dynamic conv projections
    test r12d,r12d
    jz .full_attn_norms
    mov edi,ebx
    lea rsi,[s_attn_norm]
    mov rdx,IK_D_MODEL * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_norm_q],rax
    mov [rbp+IKPhysLayer.attn_norm_k],rax
    mov [rbp+IKPhysLayer.attn_norm_v],rax
    jmp .attn_common

.full_attn_norms:
    mov edi,ebx
    lea rsi,[s_attn_q_norm]
    mov rdx,IK_D_MODEL * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_norm_q],rax

    mov edi,ebx
    lea rsi,[s_attn_k_norm]
    mov rdx,IK_D_MODEL * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_norm_k],rax

    mov edi,ebx
    lea rsi,[s_attn_v_norm]
    mov rdx,IK_D_MODEL * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_norm_v],rax

    mov edi,ebx
    lea rsi,[s_attn_kcproj]
    mov rdx,32 * IK_D_MODEL * 2
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_k_conv_proj],rax

    mov edi,ebx
    lea rsi,[s_attn_vcproj]
    mov rdx,32 * IK_D_MODEL * 2
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_v_conv_proj],rax

.attn_common:
    mov edi,ebx
    lea rsi,[s_attn_k_conv]
    mov rdx,IK_KV_DIM * 4 * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_k_conv],rax

    mov edi,ebx
    lea rsi,[s_attn_v_conv]
    mov rdx,IK_KV_DIM * 4 * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_v_conv],rax

    mov edi,ebx
    lea rsi,[s_attn_pconv]
    mov rdx,IK_D_MODEL * 4 * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_post_conv],rax

    mov edi,ebx
    lea rsi,[s_attn_qclip]
    mov rdx,IK_Q_DIM * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_q_clip],rax

    mov edi,ebx
    lea rsi,[s_attn_rclip]
    mov rdx,IK_REL_DIM * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_rel_clip],rax

    mov edi,ebx
    lea rsi,[s_attn_rbias]
    mov rdx,IK_REL_EXTENT * IK_D_REL * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_rel_bias],rax

    mov edi,ebx
    lea rsi,[s_attn_sink]
    mov rdx,IK_N_HEAD * IK_D_MODEL * 2
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.attn_sink_proj],rax

    ; MoE common weights
    mov edi,ebx
    lea rsi,[s_ffn_resq]
    mov rdx,IK_D_MODEL * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.ffn_res_query],rax

    mov edi,ebx
    lea rsi,[s_ffn_norm]
    mov rdx,IK_D_MODEL * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.ffn_norm],rax

    mov edi,ebx
    lea rsi,[s_ffn_ginp]
    mov rdx,IK_N_EXP * IK_D_MODEL * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.ffn_gate_inp],rax

    mov edi,ebx
    lea rsi,[s_exp_bias]
    mov rdx,IK_N_EXP * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.exp_probs_b],rax

    mov edi,ebx
    lea rsi,[s_ffn_pconv]
    mov rdx,IK_D_MODEL * 4 * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.ffn_post_conv],rax

    ; MoE experts: NVFP4 + scales for blk.0..19; Q5_K/Q8_0 for blk.20..23
    test r13d,r13d
    jz .moe_q5k_q8

    mov edi,ebx
    lea rsi,[s_ffn_gu]
    mov rdx,IK_N_EXP * IK_D_GU * IK_D_NVFP4_BYTES
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.ffn_gu_exps],rax

    mov edi,ebx
    lea rsi,[s_ffn_gu_sc]
    mov rdx,IK_N_EXP * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.ffn_gu_scale],rax

    mov edi,ebx
    lea rsi,[s_ffn_dn]
    mov rdx,IK_N_EXP * IK_D_MODEL * IK_FF_NVFP4_BYTES
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.ffn_dn_exps],rax

    mov edi,ebx
    lea rsi,[s_ffn_dn_sc]
    mov rdx,IK_N_EXP * 4
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.ffn_dn_scale],rax
    jmp .check_loop

.moe_q5k_q8:
    mov edi,ebx
    lea rsi,[s_ffn_gu]
    mov rdx,IK_N_EXP * IK_D_GU * IK_D_Q5K_BYTES
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.ffn_gu_exps],rax

    mov edi,ebx
    lea rsi,[s_ffn_dn]
    mov rdx,IK_N_EXP * IK_D_MODEL * IK_FF_Q8_0_BYTES
    call upload_blk_tensor
    mov [rbp+IKPhysLayer.ffn_dn_exps],rax

.check_loop:
    ; Loop controllers for blk.6..17 (li = il - 6)
    cmp ebx,IK_LOOP_START
    jb .next_layer
    cmp ebx,IK_LOOP_END
    jae .next_layer

    mov eax,ebx
    sub eax,IK_LOOP_START
    imul rax,rax,IKLoopLayer_size
    lea r14,[g_loop_layers + rax]

    mov edi,ebx
    lea rsi,[s_loop_msgq]
    mov rdx,4 * IK_D_MODEL * 4
    call upload_blk_tensor
    mov [r14+IKLoopLayer.msg_query],rax

%macro UPLOAD_LOOP_CTRL 4       ; idx (0..3), dn_sym, gn_sym, fg_sym
    mov edi,ebx
    lea rsi,[%2]
    mov rdx,IK_LOOP_RANK * (2 * IK_D_MODEL) * 4
    call upload_blk_tensor
    mov [r14+IKLoopLayer.ctrl_down + (%1)*8],rax

    mov edi,ebx
    lea rsi,[%3]
    mov rdx,IK_D_MODEL * IK_LOOP_RANK * 4
    call upload_blk_tensor
    mov [r14+IKLoopLayer.ctrl_gain + (%1)*8],rax

    mov edi,ebx
    lea rsi,[%4]
    mov rdx,IK_D_MODEL * IK_LOOP_RANK * 4
    call upload_blk_tensor
    mov [r14+IKLoopLayer.ctrl_forget + (%1)*8],rax
%endmacro

    UPLOAD_LOOP_CTRL 0, s_lq_dn, s_lq_gn, s_lq_fg
    UPLOAD_LOOP_CTRL 1, s_lk_dn, s_lk_gn, s_lk_fg
    UPLOAD_LOOP_CTRL 2, s_lv_dn, s_lv_gn, s_lv_fg
    UPLOAD_LOOP_CTRL 3, s_lf_dn, s_lf_gn, s_lf_fg

.next_layer:
    add rbp,IKPhysLayer_size
    inc ebx
    jmp .layer_lp

.layers_done:
    ; Allocate F16 KV cache: 40 SWA + 8 Full slots x IK_MAX_SLOTS x (K + V)
    mov rax,IK_N_SWA_SLOTS * IK_MAX_SLOTS * IK_SWA_SLOT_BYTES * 2
    mov rdx,IK_N_FULL_SLOTS * IK_MAX_SLOTS * IK_FULL_SLOT_BYTES * 2
    add rax,rdx
    mov rdi,rax
    call alloc_vram_contig
    mov [g_kv_base],rax

    ; Allocate and zero conv state arena: IK_MAX_SLOTS * IK_CONV_SEQ_BYTES
    mov r12,IK_MAX_SLOTS * IK_CONV_SEQ_BYTES
    mov rdi,r12
    call alloc_vram_contig
    mov [g_conv_base],rax

    mov rdi,rax
    xor eax,eax
    mov rcx,r12
    shr rcx,3
    rep stosq
    mov rcx,r12
    and rcx,7
    rep stosb

    ; Populate g_cache_slots[0..47]
    xor ebx,ebx                 ; cs = 0..47
    lea rbp,[g_cache_slots]
    mov r14,[g_kv_base]         ; running KV cursor
    mov r15,[g_conv_base]       ; running conv cursor (seq 0)
.cs_lp:
    cmp ebx,IK_N_CACHE_SLOTS
    jae .cs_done

    ; Map cs -> (phys_layer, pass_idx)
    cmp ebx,24
    jae .cs_pass12
    mov eax,ebx                 ; phys = cs
    xor ecx,ecx                 ; pass = 0
    jmp .cs_mapped
.cs_pass12:
    cmp ebx,36
    jae .cs_pass2
    lea eax,[ebx - 18]          ; phys = cs - 24 + 6
    mov ecx,1                   ; pass = 1
    jmp .cs_mapped
.cs_pass2:
    lea eax,[ebx - 30]          ; phys = cs - 36 + 6
    mov ecx,2                   ; pass = 2
.cs_mapped:
    mov [rbp+IKCacheSlot.phys_layer],eax
    mov [rbp+IKCacheSlot.pass_idx],ecx

    ; is_swa = (phys % 6 != 5)
    xor edx,edx
    mov r8d,6
    div r8d                     ; edx = phys % 6
    cmp edx,5
    je .cs_full

    mov dword [rbp+IKCacheSlot.is_swa],1
    mov dword [rbp+IKCacheSlot.kv_cap],IK_SWA_RING
    mov rax,IK_SWA_SLOT_BYTES
    mov [rbp+IKCacheSlot.kv_seq_stride],rax
    mov [rbp+IKCacheSlot.k_cache],r14
    mov rcx,IK_MAX_SLOTS * IK_SWA_SLOT_BYTES
    add r14,rcx
    mov [rbp+IKCacheSlot.v_cache],r14
    add r14,rcx
    jmp .cs_conv

.cs_full:
    mov dword [rbp+IKCacheSlot.is_swa],0
    mov dword [rbp+IKCacheSlot.kv_cap],IK_MAX_SEQ
    mov rax,IK_FULL_SLOT_BYTES
    mov [rbp+IKCacheSlot.kv_seq_stride],rax
    mov [rbp+IKCacheSlot.k_cache],r14
    mov rcx,IK_MAX_SLOTS * IK_FULL_SLOT_BYTES
    add r14,rcx
    mov [rbp+IKCacheSlot.v_cache],r14
    add r14,rcx

.cs_conv:
    mov [rbp+IKCacheSlot.conv_state],r15
    add r15,IK_CONV_SLOT_BYTES

    add rbp,IKCacheSlot_size
    inc ebx
    jmp .cs_lp

.cs_done:
    ; Repoint host pointers to VRAM_PUBLIC copies and munmap the 16.6 GiB GGUF to free host RSS
    mov rax,[g_tok_embd_gpu]
    mov [g_tok_embd_host],rax
    mov rax,[g_tok_embd_norm_gpu]
    mov [g_tok_embd_norm_host],rax
    mov rdi,[file_base]
    mov rsi,[file_end]
    sub rsi,rdi
    mov eax,SYS_munmap
    syscall

    lea rdi,[m_uploaded]
    call kfd_print_str

    xor eax,eax
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.bad_hdr:
    mov rdi,0xDEAD0002
    jmp gg_fatal

; ============================================================================
; inkling2_embed_tokens(rdi = u32* ids, esi = B, rdx = dst_gpu_f32)
; inkling2_embed_tokens_raw(rdi = u32* ids, esi = B, rdx = dst_gpu_f32)
;
; Dequantizes Q8_0 rows (72 blocks x 34 B = 2448 B) from token_embd.weight.
; inkling2_embed_tokens also applies RMSNorm(x, token_embd_norm, eps=1e-6).
; ============================================================================
inkling2_embed_tokens_raw:
    xor ecx,ecx
    jmp embed_common
inkling2_embed_tokens:
    mov ecx,1
embed_common:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rcx                    ; [rsp] = do_norm flag

    mov r12,rdi                 ; tok_ids
    mov r13d,esi                ; B
    mov r14,rdx                 ; dst_gpu
    xor r15d,r15d               ; b = 0

.tok_lp:
    cmp r15d,r13d
    jae .done

    mov eax,[r12 + r15*4]
    cmp eax,IK_VOCAB_PADDED
    jb .id_ok
    xor eax,eax
.id_ok:
    imul rax,rax,IK_D_Q8_0_BYTES
    add rax,[g_tok_embd_host]
    mov rbx,rax                 ; Q8_0 row ptr

    lea rdi,[embd_tmp_f32]
    vxorps xmm7,xmm7,xmm7       ; sum of squares
    xor ebp,ebp                 ; blk = 0..71

.blk_lp:
    movzx eax,word [rbx]        ; fp16 d
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0

    xor ecx,ecx                 ; j = 0..31
.elem_lp:
    movsx eax,byte [rbx + 2 + rcx]
    vcvtsi2ss xmm1,xmm1,eax
    vmulss xmm1,xmm1,xmm0
    vmovss [rdi + rcx*4],xmm1
    vmulss xmm1,xmm1,xmm1
    vaddss xmm7,xmm7,xmm1
    inc ecx
    cmp ecx,32
    jb .elem_lp

    add rbx,34
    add rdi,128
    inc ebp
    cmp ebp,IK_D_Q8_BLKS
    jb .blk_lp

    ; Destination row = dst_gpu + b * (2304 * 4)
    imul rax,r15,IK_D_MODEL * 4
    lea rdi,[r14 + rax]
    lea rsi,[embd_tmp_f32]

    cmp qword [rsp],0
    je .copy_raw

    ; rstd = 1.0f / sqrt(ss / 2304.0f + 1e-6f)
    vmulss xmm7,xmm7,[f_inv_2304]
    vaddss xmm7,xmm7,[f_eps_1e6]
    vsqrtss xmm7,xmm7,xmm7
    vmovss xmm2,[f_one]
    vdivss xmm2,xmm2,xmm7

    mov rdx,[g_tok_embd_norm_host]
    xor ecx,ecx
.norm_st:
    vmovss xmm1,[rsi + rcx*4]
    vmulss xmm1,xmm1,xmm2
    vmulss xmm1,xmm1,[rdx + rcx*4]
    vmovss [rdi + rcx*4],xmm1
    inc ecx
    cmp ecx,IK_D_MODEL
    jb .norm_st
    jmp .next_tok

.copy_raw:
    mov ecx,IK_D_MODEL / 2
    rep movsq

.next_tok:
    inc r15d
    jmp .tok_lp

.done:
    pop rcx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; inkling2_upload_ue4m3_lut(rdi = dst_gpu_f32)
; Populates 256 ggml_ue4m3_to_fp32(i) entries at dst_gpu_f32[0..255].
; ============================================================================
inkling2_upload_ue4m3_lut:
    xor ecx,ecx
.lp:
    cmp ecx,256
    jae .done
    xor eax,eax
    test ecx,ecx
    jz .store
    cmp ecx,0x7F
    je .store
    mov edx,ecx
    shr edx,3
    and edx,0x0F                ; exp = (i >> 3) & 0xF
    mov r8d,ecx
    and r8d,7                   ; man = i & 7
    test edx,edx
    jnz .normal
    ; Subnormal: man * 2^-10
    vcvtsi2ss xmm0,xmm0,r8d
    vmulss xmm0,xmm0,[f_inv_1024]
    vmovd eax,xmm0
    jmp .store
.normal:
    ; Normal: (1 + man / 8) * 2^(exp - 8) -> IEEE-754 exp = exp + 119
    lea eax,[edx + 119]
    shl eax,23
    shl r8d,20
    or eax,r8d
.store:
    mov [rdi + rcx*4],eax
    inc ecx
    jmp .lp
.done:
    ret

%include "lmh_screen_q8.inc"
