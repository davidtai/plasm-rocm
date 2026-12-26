; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/gguf_dspark.asm
; Zero-libc GGUF v3 loader and block embedder for dspark-Inkling-2-Mini-Q8_0.
;
; Loads 58 tensors into VRAM (512 MiB arena) + DSpark KV cache (SWA-2048 ring
; on layers 0 & 2, Full IK_MAX_SEQ on layer 1), concatenating per layer:
;   - attn_qkv    : Q(3072) + K(1024) + V(1024) = 5120 Q8_0 rows
;   - attn_kv_ctx : K_ctx(1024) + V_ctx(1024)   = 2048 Q8_0 rows
;   - ffn_gu      : Gate(9216) + Up(9216)       = 18432 Q8_0 rows
; Repacks markov_w2.weight from BF16 [256, 200058] to Q8_0 (272 B/row).
; Exports: dspark_load_model, dspark_build_block_embd, g_ds_enabled,
;   g_ds_layers, g_ds_out_norm, g_ds_tok_norm, g_ds_mask_embd,
;   g_ds_markov_ctx_mix, g_ds_markov_ctx_norm, g_ds_joint_proj,
;   g_ds_joint_proj_b, g_ds_markov_w1, g_ds_markov_w2_q8, g_ds_markov_w2_b,
;   g_ds_rope_freq.
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "inkling2_consts.inc"

extern kfd_alloc
extern kfd_print_str
extern g_tok_embd_host

%define DS_MAX_TENSORS      128
%define DS_WEIGHT_VRAM      0x20000000      ; 512 MiB
%define DS_FF_Q8_0_BYTES    (288 * 34)      ; 9216 / 32 * 34 = 9792 B/row
%define DS_W2_Q8_0_BYTES    (8 * 34)        ; 256 / 32 * 34 = 272 B/row

struc DSGGTensor
    .name:      resq 1
    .k:         resd 1
    .n:         resd 1
    .type:      resd 1
    ._pad:      resd 1
    .offset:    resq 1
endstruc

; DSparkLayer struct layout (128 B x 3)
struc DSparkLayer
    .attn_norm:         resq 1              ; +0x00 F32 [2304]
    .attn_qkv:          resq 1              ; +0x08 Q8_0 [5120, 2304]
    .attn_q_norm:       resq 1              ; +0x10 F32 [128]
    .attn_k_norm:       resq 1              ; +0x18 F32 [128]
    .attn_o:            resq 1              ; +0x20 Q8_0 [2304, 3072]
    .ctx_mix:           resq 1              ; +0x28 F32 [4]
    .ctx_norm:          resq 1              ; +0x30 F32 [2304]
    .attn_kv_ctx:       resq 1              ; +0x38 Q8_0 [2048, 2304]
    .attn_k_ctx_norm:   resq 1              ; +0x40 F32 [128]
    .ffn_norm:          resq 1              ; +0x48 F32 [2304]
    .ffn_gu:            resq 1              ; +0x50 Q8_0 [18432, 2304]
    .ffn_dn:            resq 1              ; +0x58 Q8_0 [2304, 9216]
    .k_cache:           resq 1              ; +0x60 F16 [MAX_SLOTS, kv_cap, 8, 128]
    .v_cache:           resq 1              ; +0x68 F16 [MAX_SLOTS, kv_cap, 8, 128]
    .kv_seq_stride:     resq 1              ; +0x70 bytes per sequence slot
    .is_swa:            resd 1              ; +0x78 1 for il=0,2; 0 for il=1
    .kv_cap:            resd 1              ; +0x7C 2048 or IK_MAX_SEQ
endstruc

section .rodata
ds_meta_width:      db 1,1,2,2,4,4,4,1,0,0,8,8,8
ds_k_align:         db 'general.alignment',0

ds_t_out_norm:      db 'output_norm.weight',0
ds_t_tok_norm:      db 'token_embd_norm.weight',0
ds_t_mask_embd:     db 'mask_embd.weight',0
ds_t_mctx_mix:      db 'markov_ctx_mix.weight',0
ds_t_mctx_norm:     db 'markov_ctx_norm.weight',0
ds_t_jproj:         db 'joint_proj.weight',0
ds_t_jproj_b:       db 'joint_proj.bias',0
ds_t_mw1:           db 'markov_w1.weight',0
ds_t_mw2:           db 'markov_w2.weight',0
ds_t_mw2_b:         db 'markov_w2.bias',0

ds_s_attn_norm:     db '.attn_norm.weight',0
ds_s_attn_q:        db '.attn_q.weight',0
ds_s_attn_k:        db '.attn_k.weight',0
ds_s_attn_v:        db '.attn_v.weight',0
ds_s_attn_q_norm:   db '.attn_q_norm.weight',0
ds_s_attn_k_norm:   db '.attn_k_norm.weight',0
ds_s_attn_o:        db '.attn_output.weight',0
ds_s_ctx_mix:       db '.ctx_mix.weight',0
ds_s_ctx_norm:      db '.ctx_norm.weight',0
ds_s_attn_k_ctx:    db '.attn_k_ctx.weight',0
ds_s_attn_v_ctx:    db '.attn_v_ctx.weight',0
ds_s_attn_k_cnorm:  db '.attn_k_ctx_norm.weight',0
ds_s_ffn_norm:      db '.ffn_norm.weight',0
ds_s_ffn_gate:      db '.ffn_gate.weight',0
ds_s_ffn_up:        db '.ffn_up.weight',0
ds_s_ffn_dn:        db '.ffn_down.weight',0

ds_m_loaded:        db 'IK2-KFD: DSpark drafter weights and KV cache ready.',10,0

align 4
ds_f_inv_2304:      dd F32_INV_2304
ds_f_eps_1e6:       dd F32_EPS_1E6
ds_f_one:           dd F32_ONE
ds_f_127:           dd 0x42FE0000           ; 127.0f
ds_f_inv_127:       dd 0x3C010204           ; 1.0f / 127.0f
ds_i_abs_mask:      dd 0x7FFFFFFF
ds_i_127:           dd 127
ds_i_neg127:        dd -127

; NeoX RoPE turn frequencies: (1e6 ^ (-i / 64)) / (2 * pi) for i = 0..63
align 16
ds_rope_freq_tbl:
    dd 0x3E22F983, 0x3E0354F5, 0x3DD3AA5E, 0x3DAA91A9, 0x3D8973A2, 0x3D5D875C, 0x3D328468, 0x3D0FDB50
    dd 0x3CE7DA02, 0x3CBAD5F6, 0x3C968F67, 0x3C72A7CC, 0x3C438AC1, 0x3C1D9375, 0x3BFDF679, 0x3BCCA767
    dd 0x3BA4EB34, 0x3B84E604, 0x3B5630C0, 0x3B2C9A8B, 0x3B0B1761, 0x3AE02BDC, 0x3AB4A58F, 0x3A91929F
    dd 0x3A6A9E08, 0x3A3D1085, 0x3A185B2E, 0x39F58CD1, 0x39C5DFE6, 0x399F74A9, 0x39807F02, 0x394F185F
    dd 0x3926E2D4, 0x39067BDC, 0x38D8BED7, 0x38AEA9A3, 0x388CC023, 0x3862D86E, 0x3836CD37, 0x38134F2B
    dd 0x37ED6A81, 0x37BF51E2, 0x379A2C71, 0x37787AAC, 0x37483C2A, 0x37215B9A, 0x37020769, 0x36D190CC
    dd 0x36A8E077, 0x3688168B, 0x365B54BC, 0x3630BF05, 0x360E6DF5, 0x35E58D2B, 0x35B8FB74, 0x35951105
    dd 0x35703F85, 0x35419A22, 0x351C0342, 0x34FB717A, 0x34CA9FA4, 0x34A3485B, 0x3483947D, 0x345410C4

section .bss
align 16
global g_ds_enabled
global g_ds_layers
global g_ds_out_norm
global g_ds_tok_norm
global g_ds_mask_embd
global g_ds_markov_ctx_mix
global g_ds_markov_ctx_norm
global g_ds_joint_proj
global g_ds_joint_proj_b
global g_ds_markov_w1
global g_ds_markov_w2_q8
global g_ds_markov_w2_b
global g_ds_rope_freq

g_ds_enabled:           resd 1
_ds_pad0:               resd 1
g_ds_layers:            resb DSPARK_N_LAYER * DSparkLayer_size
g_ds_out_norm:          resq 1
g_ds_tok_norm:          resq 1
g_ds_mask_embd:         resq 1
g_ds_markov_ctx_mix:    resq 1
g_ds_markov_ctx_norm:   resq 1
g_ds_joint_proj:        resq 1
g_ds_joint_proj_b:      resq 1
g_ds_markov_w1:         resq 1
g_ds_markov_w2_q8:      resq 1
g_ds_markov_w2_b:       resq 1
g_ds_rope_freq:         resq 1

ds_tok_norm_host:       resq 1
ds_mask_embd_host:      resq 1
ds_file_base:           resq 1
ds_file_size:           resq 1
ds_data_base:           resq 1
ds_vram_cursor:         resq 1
ds_vram_end:            resq 1
ds_kv_base:             resq 1
ds_tensor_count:        resq 1
ds_tensors:             resb DS_MAX_TENSORS * DSGGTensor_size

ds_name_buf:            resb 128
ds_stat_buf:            resb 144
alignb 16
ds_embd_tmp:            resd IK_D_MODEL

section .text
global dspark_load_model
global dspark_build_block_embd

; ds_mmap_ro(rdi = path) -> rax = base (0 on fail), rdx = size
ds_mmap_ro:
    push r12
    push r13
    mov rsi, rdi
    mov edi, AT_FDCWD
    mov edx, O_RDONLY
    xor r10d, r10d
    mov eax, SYS_openat
    syscall
    test rax, rax
    js .fail
    mov r12, rax

    mov edi, r12d
    lea rsi, [ds_stat_buf]
    mov eax, SYS_fstat
    syscall
    test rax, rax
    js .close_fail
    mov r13, [ds_stat_buf + 48]
    cmp r13, 24
    jb .close_fail

    xor edi, edi
    mov rsi, r13
    mov edx, PROT_READ
    mov r10d, MAP_PRIVATE
    mov r8d, r12d
    xor r9d, r9d
    mov eax, SYS_mmap
    syscall
    push rax
    mov edi, r12d
    mov eax, SYS_close
    syscall
    pop rax
    cmp rax, -4095
    jae .fail
    mov rdx, r13
    pop r13
    pop r12
    ret
.close_fail:
    mov edi, r12d
    mov eax, SYS_close
    syscall
.fail:
    xor eax, eax
    xor edx, edx
    pop r13
    pop r12
    ret

; ds_alloc_vram_contig(rdi = total_bytes) -> rax = base_va (0 on fail)
ds_alloc_vram_contig:
    push rbx
    push r12
    push r13
    mov r12, rdi
    xor r13d, r13d
.lp:
    test r12, r12
    jz .done
    mov rbx, 0x40000000
    cmp r12, rbx
    jae .do_alloc
    mov rbx, r12
    add rbx, 0xFFFF
    and rbx, -0x10000
.do_alloc:
    mov rdi, rbx
    mov rsi, KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax, rax
    jz .fail
    test r13, r13
    jnz .have_base
    mov r13, rax
.have_base:
    cmp r12, rbx
    jbe .done
    sub r12, rbx
    jmp .lp
.done:
    mov rax, r13
    pop r13
    pop r12
    pop rbx
    ret
.fail:
    xor eax, eax
    pop r13
    pop r12
    pop rbx
    ret

; ds_skip_val(rsi = ptr, eax = type) -> rax = 0 on ok, -1 on bad type/bounds
ds_skip_val:
    xor ecx, ecx
ds_skip_val_d:
    cmp ecx, 16
    ja .bad
    mov r8, [ds_file_base]
    add r8, [ds_file_size]
    cmp eax, 8
    je .str
    cmp eax, 9
    je .arr
    cmp eax, 12
    ja .bad
    lea rdx, [ds_meta_width]
    movzx eax, byte [rdx + rax]
    add rsi, rax
    cmp rsi, r8
    ja .bad
    xor eax, eax
    ret
.str:
    lea rax, [rsi + 8]
    cmp rax, r8
    ja .bad
    lodsq
    mov rdx, r8
    sub rdx, rsi
    cmp rax, rdx
    ja .bad
    add rsi, rax
    xor eax, eax
    ret
.arr:
    push rbx
    push r12
    push r13
    lea rax, [rsi + 12]
    cmp rax, r8
    ja .arr_bad
    mov ebx, [rsi]
    mov r12, [rsi + 4]
    lea r13d, [ecx + 1]
    add rsi, 12
    cmp ebx, 8
    je .arr_lp
    cmp ebx, 9
    je .arr_lp
    cmp ebx, 12
    ja .arr_bad
    lea rdx, [ds_meta_width]
    movzx eax, byte [rdx + rbx]
    mov rdx, r8
    sub rdx, rsi
    test eax, eax
    jz .arr_ok
    push rax
    mov rax, rdx
    xor edx, edx
    div qword [rsp]
    pop rdx
    cmp r12, rax
    ja .arr_bad
    imul rdx, r12
    add rsi, rdx
    xor eax, eax
    pop r13
    pop r12
    pop rbx
    ret
.arr_lp:
    test r12, r12
    jz .arr_ok
    mov eax, ebx
    mov ecx, r13d
    call ds_skip_val_d
    test eax, eax
    jnz .arr_bad
    dec r12
    jmp .arr_lp
.arr_ok:
    xor eax, eax
    pop r13
    pop r12
    pop rbx
    ret
.arr_bad:
    pop r13
    pop r12
    pop rbx
.bad:
    mov eax, -1
    ret

; ds_str_eq(rdi = cstr, rsi = gg_str {u64 len, bytes}) -> ZF=1 if equal
ds_str_eq:
    xor ecx, ecx
.lp:
    cmp rcx, [rsi]
    je .end
    mov al, [rdi + rcx]
    test al, al
    jz .ne
    cmp al, [rsi + 8 + rcx]
    jne .ne
    inc rcx
    jmp .lp
.end:
    cmp byte [rdi + rcx], 0
    ret
.ne:
    or eax, 1
    ret

; ds_find_tensor(rdi = name_cstr) -> rax = DSGGTensor* (0 if missing)
ds_find_tensor:
    push rbx
    push rsi
    push rdi
    mov rcx, [ds_tensor_count]
    lea rbx, [ds_tensors]
.lp:
    test rcx, rcx
    jz .miss
    mov rsi, [rbx + DSGGTensor.name]
    push rcx
    call ds_str_eq
    pop rcx
    je .found
    add rbx, DSGGTensor_size
    dec rcx
    jmp .lp
.found:
    mov rax, rbx
    pop rdi
    pop rsi
    pop rbx
    ret
.miss:
    xor eax, eax
    pop rdi
    pop rsi
    pop rbx
    ret

; ds_build_blk_name(edi = il, rsi = suffix) -> rdi = ds_name_buf
ds_build_blk_name:
    mov eax, edi
    lea rdi, [ds_name_buf]
    mov dword [rdi], 'blk.'
    add rdi, 4
    add al, '0'
    stosb
.cp:
    lodsb
    stosb
    test al, al
    jnz .cp
    lea rdi, [ds_name_buf]
    ret

ds_vram_align256:
    mov rax, [ds_vram_cursor]
    add rax, 255
    and rax, -256
    mov [ds_vram_cursor], rax
    ret

; ds_append_tensor(rdi = name_cstr, rsi = n_bytes) -> rax = dst_gpu_va (0 on fail)
ds_append_tensor:
    push rbx
    push r12
    mov r12, rsi
    call ds_find_tensor
    test rax, rax
    jz .fail
    mov rsi, [rax + DSGGTensor.offset]
    add rsi, [ds_data_base]
    jc .fail
    mov rdx, [ds_file_base]
    add rdx, [ds_file_size]
    cmp rsi, rdx
    ja .fail
    sub rdx, rsi
    cmp r12, rdx
    ja .fail

    mov rdi, [ds_vram_cursor]
    lea rbx, [rdi + r12]
    cmp rbx, [ds_vram_end]
    ja .fail
    mov [ds_vram_cursor], rbx

    mov rax, rdi
    mov rcx, r12
    shr rcx, 3
    rep movsq
    mov rcx, r12
    and rcx, 7
    rep movsb
    pop r12
    pop rbx
    ret
.fail:
    xor eax, eax
    pop r12
    pop rbx
    ret

ds_upload_tensor:
    push rdi
    push rsi
    call ds_vram_align256
    pop rsi
    pop rdi
    jmp ds_append_tensor

ds_upload_blk_tensor:
    push rdx
    call ds_build_blk_name
    pop rsi
    jmp ds_upload_tensor

; ds_repack_bf16_to_q8_0(rdi = dst_q8, rsi = src_bf16, rdx = n_blocks)
ds_repack_bf16_to_q8_0:
    vbroadcastss ymm8, [ds_i_abs_mask]
    vbroadcastss ymm9, [ds_i_127]
    vbroadcastss ymm10, [ds_i_neg127]
    vxorps xmm11, xmm11, xmm11

.blk_lp:
    test rdx, rdx
    jz .done

    vpmovzxwd ymm0, oword [rsi + 0]
    vpslld ymm0, ymm0, 16
    vpmovzxwd ymm1, oword [rsi + 16]
    vpslld ymm1, ymm1, 16
    vpmovzxwd ymm2, oword [rsi + 32]
    vpslld ymm2, ymm2, 16
    vpmovzxwd ymm3, oword [rsi + 48]
    vpslld ymm3, ymm3, 16

    vpand ymm4, ymm0, ymm8
    vpand ymm5, ymm1, ymm8
    vmaxps ymm4, ymm4, ymm5
    vpand ymm5, ymm2, ymm8
    vmaxps ymm4, ymm4, ymm5
    vpand ymm5, ymm3, ymm8
    vmaxps ymm4, ymm4, ymm5

    vextractf128 xmm5, ymm4, 1
    vmaxps xmm4, xmm4, xmm5
    vpermilps xmm5, xmm4, 0x4E
    vmaxps xmm4, xmm4, xmm5
    vpermilps xmm5, xmm4, 0xB1
    vmaxps xmm4, xmm4, xmm5                 ; xmm4[0] = amax

    vmulss xmm5, xmm4, [ds_f_inv_127]       ; d = amax / 127.0f
    vcvtps2ph xmm6, xmm5, 0
    vmovd eax, xmm6
    mov [rdi], ax

    vxorps xmm5, xmm5, xmm5
    vucomiss xmm4, xmm11
    jbe .have_invd
    vmovss xmm5, [ds_f_127]
    vdivss xmm5, xmm5, xmm4
.have_invd:
    vbroadcastss ymm5, xmm5

%macro PACK_BF16_8 2                        ; ymm_in, dst_off
    vmulps ymm6, %1, ymm5
    vcvtps2dq ymm6, ymm6
    vpminsd ymm6, ymm6, ymm9
    vpmaxsd ymm6, ymm6, ymm10
    vextracti128 xmm7, ymm6, 1
    vpackssdw xmm6, xmm6, xmm7
    vpacksswb xmm6, xmm6, xmm6
    vmovq [rdi + %2], xmm6
%endmacro

    PACK_BF16_8 ymm0, 2
    PACK_BF16_8 ymm1, 10
    PACK_BF16_8 ymm2, 18
    PACK_BF16_8 ymm3, 26

    add rsi, 64
    add rdi, 34
    dec rdx
    jmp .blk_lp

.done:
    vzeroupper
    ret

; ============================================================================
; dspark_load_model(rdi = gguf_path) -> eax (1 on success, 0 on failure)
; ============================================================================
dspark_load_model:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8

    mov dword [g_ds_enabled], 0
    mov qword [ds_file_base], 0
    mov qword [ds_file_size], 0
    call ds_mmap_ro
    test rax, rax
    jz .fail
    mov [ds_file_base], rax
    mov [ds_file_size], rdx
    mov rsi, rax

    cmp dword [rsi], 'GGUF'
    jne .fail
    cmp dword [rsi + 4], 3
    jne .fail

    mov r12, [rsi + 8]                      ; n_tensors
    mov r13, [rsi + 16]                     ; n_kv
    add rsi, 24
    cmp r12, DS_MAX_TENSORS
    ja .fail
    mov [ds_tensor_count], r12

    mov r14d, 32                            ; default alignment
.kv_lp:
    test r13, r13
    jz .kv_done
    mov rbx, rsi
    lodsq
    add rsi, rax
    mov eax, [rsi]
    add rsi, 4
    push rax
    push rsi
    lea rdi, [ds_k_align]
    mov rsi, rbx
    call ds_str_eq
    pop rsi
    pop rax
    jne .kv_skip
    cmp eax, 4
    jne .kv_skip
    mov r14d, [rsi]
.kv_skip:
    call ds_skip_val
    test eax, eax
    jnz .fail
    dec r13
    jmp .kv_lp
.kv_done:

    lea rbx, [ds_tensors]
    mov rcx, r12
.t_lp:
    test rcx, rcx
    jz .t_done
    mov [rbx + DSGGTensor.name], rsi
    lodsq
    add rsi, rax
    mov eax, [rsi]
    add rsi, 4
    mov dword [rbx + DSGGTensor.k], 1
    mov dword [rbx + DSGGTensor.n], 1
    cmp eax, 1
    jb .fail
    cmp eax, 4
    ja .fail
    mov rdx, [rsi]
    mov [rbx + DSGGTensor.k], edx
    add rsi, 8
    cmp eax, 1
    je .dims_done
    mov rdx, [rsi]
    mov [rbx + DSGGTensor.n], edx
    add rsi, 8
    sub eax, 2
    shl eax, 3
    add rsi, rax
.dims_done:
    mov eax, [rsi]
    mov [rbx + DSGGTensor.type], eax
    mov rdx, [rsi + 4]
    mov [rbx + DSGGTensor.offset], rdx
    add rsi, 12
    add rbx, DSGGTensor_size
    dec rcx
    jmp .t_lp
.t_done:

    test r14, r14
    jz .fail
    lea rcx, [r14 - 1]
    test r14, rcx
    jnz .fail
    mov rax, rsi
    sub rax, [ds_file_base]
    add rax, rcx
    not rcx
    and rax, rcx
    cmp rax, [ds_file_size]
    ja .fail
    add rax, [ds_file_base]
    mov [ds_data_base], rax

    ; Save host pointers for token_embd_norm and mask_embd
    lea rdi, [ds_t_tok_norm]
    call ds_find_tensor
    test rax, rax
    jz .fail
    mov rax, [rax + DSGGTensor.offset]
    add rax, [ds_data_base]
    mov [ds_tok_norm_host], rax

    lea rdi, [ds_t_mask_embd]
    call ds_find_tensor
    test rax, rax
    jz .fail
    mov rax, [rax + DSGGTensor.offset]
    add rax, [ds_data_base]
    mov [ds_mask_embd_host], rax

    ; Allocate VRAM arena for DSpark weights
    mov rdi, DS_WEIGHT_VRAM
    call ds_alloc_vram_contig
    test rax, rax
    jz .fail
    mov [ds_vram_cursor], rax
    add rax, DS_WEIGHT_VRAM
    mov [ds_vram_end], rax

    ; Upload RoPE frequency table (256 B)
    call ds_vram_align256
    mov [g_ds_rope_freq], rax
    mov rdi, rax
    lea rsi, [ds_rope_freq_tbl]
    mov ecx, 32
    rep movsq
    add qword [ds_vram_cursor], 256

    ; Upload global DSpark tensors
    lea rdi, [ds_t_out_norm]
    mov rsi, IK_D_MODEL * 4
    call ds_upload_tensor
    test rax, rax
    jz .fail
    mov [g_ds_out_norm], rax

    lea rdi, [ds_t_tok_norm]
    mov rsi, IK_D_MODEL * 4
    call ds_upload_tensor
    test rax, rax
    jz .fail
    mov [g_ds_tok_norm], rax

    lea rdi, [ds_t_mask_embd]
    mov rsi, 7 * IK_D_MODEL * 4
    call ds_upload_tensor
    test rax, rax
    jz .fail
    mov [g_ds_mask_embd], rax

    lea rdi, [ds_t_mctx_mix]
    mov rsi, 4 * 4
    call ds_upload_tensor
    test rax, rax
    jz .fail
    mov [g_ds_markov_ctx_mix], rax

    lea rdi, [ds_t_mctx_norm]
    mov rsi, IK_D_MODEL * 4
    call ds_upload_tensor
    test rax, rax
    jz .fail
    mov [g_ds_markov_ctx_norm], rax

    lea rdi, [ds_t_jproj]
    mov rsi, DSPARK_JOINT_OUT * DSPARK_JOINT_IN * 2
    call ds_upload_tensor
    test rax, rax
    jz .fail
    mov [g_ds_joint_proj], rax

    lea rdi, [ds_t_jproj_b]
    mov rsi, DSPARK_JOINT_OUT * 4
    call ds_upload_tensor
    test rax, rax
    jz .fail
    mov [g_ds_joint_proj_b], rax

    lea rdi, [ds_t_mw1]
    mov rsi, IK_VOCAB * DSPARK_RANK * 2
    call ds_upload_tensor
    test rax, rax
    jz .fail
    mov [g_ds_markov_w1], rax

    lea rdi, [ds_t_mw2_b]
    mov rsi, IK_VOCAB * 4
    call ds_upload_tensor
    test rax, rax
    jz .fail
    mov [g_ds_markov_w2_b], rax

    ; Repack markov_w2.weight BF16 [256, 200058] -> Q8_0 (272 B/row)
    lea rdi, [ds_t_mw2]
    call ds_find_tensor
    test rax, rax
    jz .fail
    mov r12, [rax + DSGGTensor.offset]
    add r12, [ds_data_base]

    call ds_vram_align256
    mov rdi, rax
    mov rcx, IK_VOCAB * DS_W2_Q8_0_BYTES
    lea rbx, [rdi + rcx]
    cmp rbx, [ds_vram_end]
    ja .fail
    mov [ds_vram_cursor], rbx
    mov [g_ds_markov_w2_q8], rdi

    mov rsi, r12
    mov rdx, IK_VOCAB * 8
    call ds_repack_bf16_to_q8_0

    ; Upload 3 dense DSpark layers (il = 0..2)
    xor ebx, ebx
    lea rbp, [g_ds_layers]
.layer_lp:
    cmp ebx, DSPARK_N_LAYER
    jae .layers_done

    mov edi, ebx
    lea rsi, [ds_s_attn_norm]
    mov rdx, IK_D_MODEL * 4
    call ds_upload_blk_tensor
    test rax, rax
    jz .fail
    mov [rbp + DSparkLayer.attn_norm], rax

    ; Concatenate Q(3072) + K(1024) + V(1024) -> attn_qkv (5120 rows)
    call ds_vram_align256
    mov [rbp + DSparkLayer.attn_qkv], rax

    mov edi, ebx
    lea rsi, [ds_s_attn_q]
    call ds_build_blk_name
    mov rsi, IK_Q_DIM * IK_D_Q8_0_BYTES
    call ds_append_tensor
    test rax, rax
    jz .fail

    mov edi, ebx
    lea rsi, [ds_s_attn_k]
    call ds_build_blk_name
    mov rsi, IK_KV_DIM * IK_D_Q8_0_BYTES
    call ds_append_tensor
    test rax, rax
    jz .fail

    mov edi, ebx
    lea rsi, [ds_s_attn_v]
    call ds_build_blk_name
    mov rsi, IK_KV_DIM * IK_D_Q8_0_BYTES
    call ds_append_tensor
    test rax, rax
    jz .fail

    mov edi, ebx
    lea rsi, [ds_s_attn_q_norm]
    mov rdx, IK_HEAD_DIM * 4
    call ds_upload_blk_tensor
    test rax, rax
    jz .fail
    mov [rbp + DSparkLayer.attn_q_norm], rax

    mov edi, ebx
    lea rsi, [ds_s_attn_k_norm]
    mov rdx, IK_HEAD_DIM * 4
    call ds_upload_blk_tensor
    test rax, rax
    jz .fail
    mov [rbp + DSparkLayer.attn_k_norm], rax

    mov edi, ebx
    lea rsi, [ds_s_attn_o]
    mov rdx, IK_D_MODEL * IK_Q_Q8_0_BYTES
    call ds_upload_blk_tensor
    test rax, rax
    jz .fail
    mov [rbp + DSparkLayer.attn_o], rax

    mov edi, ebx
    lea rsi, [ds_s_ctx_mix]
    mov rdx, 4 * 4
    call ds_upload_blk_tensor
    test rax, rax
    jz .fail
    mov [rbp + DSparkLayer.ctx_mix], rax

    mov edi, ebx
    lea rsi, [ds_s_ctx_norm]
    mov rdx, IK_D_MODEL * 4
    call ds_upload_blk_tensor
    test rax, rax
    jz .fail
    mov [rbp + DSparkLayer.ctx_norm], rax

    ; Concatenate K_ctx(1024) + V_ctx(1024) -> attn_kv_ctx (2048 rows)
    call ds_vram_align256
    mov [rbp + DSparkLayer.attn_kv_ctx], rax

    mov edi, ebx
    lea rsi, [ds_s_attn_k_ctx]
    call ds_build_blk_name
    mov rsi, IK_KV_DIM * IK_D_Q8_0_BYTES
    call ds_append_tensor
    test rax, rax
    jz .fail

    mov edi, ebx
    lea rsi, [ds_s_attn_v_ctx]
    call ds_build_blk_name
    mov rsi, IK_KV_DIM * IK_D_Q8_0_BYTES
    call ds_append_tensor
    test rax, rax
    jz .fail

    mov edi, ebx
    lea rsi, [ds_s_attn_k_cnorm]
    mov rdx, IK_HEAD_DIM * 4
    call ds_upload_blk_tensor
    test rax, rax
    jz .fail
    mov [rbp + DSparkLayer.attn_k_ctx_norm], rax

    mov edi, ebx
    lea rsi, [ds_s_ffn_norm]
    mov rdx, IK_D_MODEL * 4
    call ds_upload_blk_tensor
    test rax, rax
    jz .fail
    mov [rbp + DSparkLayer.ffn_norm], rax

    ; Concatenate Gate(9216) + Up(9216) -> ffn_gu (18432 rows)
    call ds_vram_align256
    mov [rbp + DSparkLayer.ffn_gu], rax

    mov edi, ebx
    lea rsi, [ds_s_ffn_gate]
    call ds_build_blk_name
    mov rsi, DSPARK_D_FF * IK_D_Q8_0_BYTES
    call ds_append_tensor
    test rax, rax
    jz .fail

    mov edi, ebx
    lea rsi, [ds_s_ffn_up]
    call ds_build_blk_name
    mov rsi, DSPARK_D_FF * IK_D_Q8_0_BYTES
    call ds_append_tensor
    test rax, rax
    jz .fail

    mov edi, ebx
    lea rsi, [ds_s_ffn_dn]
    mov rdx, IK_D_MODEL * DS_FF_Q8_0_BYTES
    call ds_upload_blk_tensor
    test rax, rax
    jz .fail
    mov [rbp + DSparkLayer.ffn_dn], rax

    add rbp, DSparkLayer_size
    inc ebx
    jmp .layer_lp

.layers_done:
    ; Allocate DSpark F16 KV cache: 2 SWA layers (0, 2) + 1 Full layer (1)
    mov rax, 2 * IK_MAX_SLOTS * IK_SWA_SLOT_BYTES * 2
    mov rdx, 1 * IK_MAX_SLOTS * IK_FULL_SLOT_BYTES * 2
    add rax, rdx
    mov rdi, rax
    call ds_alloc_vram_contig
    test rax, rax
    jz .fail
    mov [ds_kv_base], rax
    mov r14, rax

    xor ebx, ebx
    lea rbp, [g_ds_layers]
.kv_init:
    cmp ebx, DSPARK_N_LAYER
    jae .kv_ready
    cmp ebx, 1
    je .kv_full

    mov dword [rbp + DSparkLayer.is_swa], 1
    mov dword [rbp + DSparkLayer.kv_cap], IK_SWA_RING
    mov rax, IK_SWA_SLOT_BYTES
    mov [rbp + DSparkLayer.kv_seq_stride], rax
    mov [rbp + DSparkLayer.k_cache], r14
    mov rcx, IK_MAX_SLOTS * IK_SWA_SLOT_BYTES
    add r14, rcx
    mov [rbp + DSparkLayer.v_cache], r14
    add r14, rcx
    jmp .kv_next

.kv_full:
    mov dword [rbp + DSparkLayer.is_swa], 0
    mov dword [rbp + DSparkLayer.kv_cap], IK_MAX_SEQ
    mov rax, IK_FULL_SLOT_BYTES
    mov [rbp + DSparkLayer.kv_seq_stride], rax
    mov [rbp + DSparkLayer.k_cache], r14
    mov rcx, IK_MAX_SLOTS * IK_FULL_SLOT_BYTES
    add r14, rcx
    mov [rbp + DSparkLayer.v_cache], r14
    add r14, rcx

.kv_next:
    add rbp, DSparkLayer_size
    inc ebx
    jmp .kv_init

.kv_ready:
    ; Repoint host pointers to VRAM_PUBLIC copies and munmap the DSpark GGUF
    mov rax, [g_ds_tok_norm]
    mov [ds_tok_norm_host], rax
    mov rax, [g_ds_mask_embd]
    mov [ds_mask_embd_host], rax
    mov rdi, [ds_file_base]
    mov rsi, [ds_file_size]
    test rdi, rdi
    jz .ds_unmap_done
    mov eax, SYS_munmap
    syscall
    mov qword [ds_file_base], 0
.ds_unmap_done:
    mov dword [g_ds_enabled], 1
    lea rdi, [ds_m_loaded]
    call kfd_print_str

    mov eax, 1
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.fail:
    mov rdi, [ds_file_base]
    mov rsi, [ds_file_size]
    test rdi, rdi
    jz .fail_ret
    mov eax, SYS_munmap
    syscall
    mov qword [ds_file_base], 0
.fail_ret:
    mov dword [g_ds_enabled], 0
    xor eax, eax
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; dspark_build_block_embd(edi = anchor_tok, rsi = dst_gpu_f32)
;   Row 0    : RMSNorm(target_embed(anchor_tok), dspark.token_embd_norm, 1e-6)
;   Rows 1..7: mask_embd.weight[0..6] (F32 [2304, 7])
; ============================================================================
dspark_build_block_embd:
    push rbx
    push rbp
    push r12

    mov eax, edi
    mov r12, rsi
    cmp eax, IK_VOCAB_PADDED
    jb .id_ok
    xor eax, eax
.id_ok:
    imul rax, rax, IK_D_Q8_0_BYTES
    add rax, [g_tok_embd_host]
    mov rbx, rax

    lea rdi, [ds_embd_tmp]
    vxorps xmm7, xmm7, xmm7
    xor ebp, ebp
.blk_lp:
    movzx eax, word [rbx]
    vmovd xmm0, eax
    vcvtph2ps xmm0, xmm0

    xor ecx, ecx
.elem_lp:
    movsx eax, byte [rbx + 2 + rcx]
    vcvtsi2ss xmm1, xmm1, eax
    vmulss xmm1, xmm1, xmm0
    vmovss [rdi + rcx*4], xmm1
    vmulss xmm1, xmm1, xmm1
    vaddss xmm7, xmm7, xmm1
    inc ecx
    cmp ecx, 32
    jb .elem_lp

    add rbx, 34
    add rdi, 128
    inc ebp
    cmp ebp, IK_D_Q8_BLKS
    jb .blk_lp

    ; rstd = 1.0f / sqrt(ss / 2304.0f + 1e-6f)
    vmulss xmm7, xmm7, [ds_f_inv_2304]
    vaddss xmm7, xmm7, [ds_f_eps_1e6]
    vsqrtss xmm7, xmm7, xmm7
    vmovss xmm2, [ds_f_one]
    vdivss xmm2, xmm2, xmm7

    mov rdx, [ds_tok_norm_host]
    lea rsi, [ds_embd_tmp]
    mov rdi, r12
    xor ecx, ecx
.norm_st:
    vmovss xmm1, [rsi + rcx*4]
    vmulss xmm1, xmm1, xmm2
    vmulss xmm1, xmm1, [rdx + rcx*4]
    vmovss [rdi + rcx*4], xmm1
    inc ecx
    cmp ecx, IK_D_MODEL
    jb .norm_st

    ; Rows 1..7: copy mask_embd.weight[0..6] (7 * 2304 * 4 = 64512 B)
    lea rdi, [r12 + IK_D_MODEL * 4]
    mov rsi, [ds_mask_embd_host]
    mov ecx, (7 * IK_D_MODEL) / 2
    rep movsq

    pop r12
    pop rbp
    pop rbx
    ret
