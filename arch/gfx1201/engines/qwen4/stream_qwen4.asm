; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/qwen4/stream_qwen4.asm
; Qwen4-35B-A3B 2-Pool Weight Streaming Bridge (gfx1201 + gfx1151).
;
; Connects serving/weight_stream.asm, serving/ws_kfd_copy.asm, and
; serving/ws_bridge.asm to Qwen4's decode and prefill MoE paths via active
; expert staging into contiguous (stage_gate, stage_up, stage_dn) buffers.
;
; Exports (x86-64 System V ABI, zero libc):
;   g_ws_opts, g_ws, g_ws_copy_ctx
;   q4_stream_setup(s1_path, s1_base, s1_data, g_offs, u_offs, d_offs) -> i32
;   q4_stream_prepare_decode_b1(layer_idx, layer_ptr, state_va)
;   q4_stream_prepare_decode_uniq(layer_idx, layer_ptr, state_va)
;   q4_stream_prepare_prefill_layer(layer_idx, layer_ptr)
;   q4_stream_unpin_pending()
;   q4_stream_fini()
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "qwen4_consts.inc"
%include "ws_bridge.inc"

%define Q4_WS_N_RECORDS         (Q4_N_LAYER * Q4_N_EXPERT)
%define Q4_WS_O_DIRECT          0x4000
%define Q4_WS_STAGE_JOBS_SZ     0x10000     ; 64 KiB (2x 24 KiB job rings + kernargs)
%define Q4_WS_STAGE_SLOT_STRIDE 0x6000      ; 768 jobs * 32 B
%define Q4_WS_STAGE_KA_OFF      0xC000      ; two 64-byte kernarg slots

extern kfd_alloc
extern kfd_enqueue
extern kfd_sync
extern kfd_print_str
extern kfd_print_hex64
extern g_layers
extern g_code_vram

extern ws_meta_size
extern ws_init
extern ws_destroy
extern ws_set_rec
extern ws_preload_host
extern ws_prefetch_batch
extern ws_wait_batch
extern ws_unpin_batch
extern ws_alloc_contig
extern ws_print_banner
extern ws_print_stats
extern ws_kfd_copy_init
extern ws_kfd_copy_submit
extern ws_kfd_copy_flush
extern ws_kfd_copy_done
extern ws_kfd_copy_fini

section .rodata
m_ws_err:       db 'QWEN4-STREAM FATAL code=0x',0
m_ws_nl:        db 10,0

section .bss
align 16
global g_ws_opts
global g_ws
global g_ws_copy_ctx

g_ws_opts:              resb WsCliOpts_size
g_ws:                   resb WsEngine_size
g_ws_copy_ctx:          resb 128            ; WsKfdCopy_size

g_ws_slot_bytes:        resq 1
g_ws_stage_gate:        resq 1
g_ws_stage_up:          resq 1
g_ws_stage_dn:          resq 1
g_ws_stage_jobs:        resq 1
g_ws_off_u:             resd Q4_N_LAYER
g_ws_off_d:             resd Q4_N_LAYER

g_ws_ssd_fd:            resd 1
g_ws_copy_inited:       resd 1
g_ws_can_overlap:       resd 1
g_ws_stage_slot:        resd 1
g_ws_pinned_cnt:        resd 1
g_ws_prefetched_layer:  resd 1
alignb 16
g_ws_pinned_recs:       resd Q4_N_EXPERT
g_ws_lookahead_recs:    resd Q4_N_EXPERT
g_ws_active_vas:        resq Q4_N_EXPERT

section .text
global q4_stream_setup
global q4_stream_prepare_decode_b1
global q4_stream_prepare_decode_uniq
global q4_stream_prepare_prefill_layer
global q4_stream_unpin_pending
global q4_stream_fini

ws_fatal:
    push rdi
    lea rdi, [m_ws_err]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi, [m_ws_nl]
    call kfd_print_str
    mov edi, 1
    mov eax, SYS_exit
    syscall

; Internal: pread_full(edi = fd, rsi = dst, rdx = len, r10 = off) -> eax (0 ok, -1 err)
ws_pread_full:
    push rbx
    push r12
    push r13
    push r14
    mov ebx, edi
    mov r12, rsi
    mov r13, rdx
    mov r14, r10
.lp:
    test r13, r13
    jz .ok
    mov edi, ebx
    mov rsi, r12
    mov rdx, r13
    mov r10, r14
    mov eax, WS_SYS_pread64
    syscall
    cmp rax, -4
    je .lp
    test rax, rax
    jle .err
    add r12, rax
    add r14, rax
    sub r13, rax
    jmp .lp
.ok:
    xor eax, eax
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.err:
    mov eax, -1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; i32 q4_stream_setup(rdi = s1_path, rsi = s1_base, rdx = s1_data,
;                     rcx = g_offs[40], r8 = u_offs[40], r9 = d_offs[40])
; Allocates Pool B, Pool A, staging buffers, and job ring; initializes
; WsEngine and Queue #2 (discrete GPU); registers all 10,240 experts.
; ============================================================================
q4_stream_setup:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 264
    mov [rsp + 0xC0], rdi           ; s1_path
    mov [rsp + 0xC8], rsi           ; s1_base
    mov [rsp + 0xD0], rdx           ; s1_data
    mov [rsp + 0xD8], rcx           ; g_offs
    mov [rsp + 0xE0], r8            ; u_offs
    mov [rsp + 0xE8], r9            ; d_offs
    sub rdx, rsi
    mov [rsp + 0xF0], rdx           ; file_data_start

    mov dword [g_ws_ssd_fd], -1
    mov dword [g_ws_copy_inited], 0
    mov dword [g_ws_can_overlap], 0
    mov dword [g_ws_stage_slot], 0
    mov dword [g_ws_pinned_cnt], 0
    mov dword [g_ws_prefetched_layer], -1

    ; 1. Compute per-layer intra-slot offsets and max strides across layers 0..39
    xor r12d, r12d                  ; max_span
    xor r13d, r13d                  ; max_g
    xor r14d, r14d                  ; max_u
    xor r15d, r15d                  ; max_d
    xor ecx, ecx
    lea rbx, [g_layers]
.scan_l:
    mov eax, [rbx + Q4Layer.stride_gate_exp]
    mov edx, [rbx + Q4Layer.stride_up_exp]
    mov esi, [rbx + Q4Layer.stride_down_exp]
    cmp eax, r13d
    cmova r13d, eax
    cmp edx, r14d
    cmova r14d, edx
    cmp esi, r15d
    cmova r15d, esi

    add eax, 63
    and eax, -64                    ; off_u = align64(g_stride)
    lea r8, [g_ws_off_u]
    mov [r8 + rcx*4], eax
    add eax, edx
    add eax, 63
    and eax, -64                    ; off_d = align64(off_u + u_stride)
    lea r8, [g_ws_off_d]
    mov [r8 + rcx*4], eax
    add eax, esi                    ; span = off_d + d_stride
    cmp eax, r12d
    cmova r12d, eax

    add rbx, Q4Layer_size
    inc ecx
    cmp ecx, Q4_N_LAYER
    jb .scan_l

    add r12, 4095
    and r12, -4096                  ; slot_bytes (4 KiB aligned)
    mov [g_ws_slot_bytes], r12

    ; 2. Allocate contiguous active staging arena (256 * max_{g,u,d})
    shl r13, 8                      ; 256 * max_g
    add r13, 0xFFFF
    and r13, -0x10000
    shl r14, 8                      ; 256 * max_u
    add r14, 0xFFFF
    and r14, -0x10000
    shl r15, 8                      ; 256 * max_d
    add r15, 0xFFFF
    and r15, -0x10000

    lea rdi, [r13 + r14]
    add rdi, r15
    mov esi, KFD_ALLOC_VRAM
    cmp dword [g_ws_opts + WsCliOpts.mode], WS_MODE_SSD_TO_UNIFIED
    jne .stg_alloc
    mov esi, KFD_ALLOC_GTT_CACHED
.stg_alloc:
    call ws_alloc_contig
    test rax, rax
    jz .e_stage
    mov [g_ws_stage_gate], rax
    add rax, r13
    mov [g_ws_stage_up], rax
    add rax, r14
    mov [g_ws_stage_dn], rax

    ; Coherent 64 KiB buffer for ping-pong k_stream_copy job rings and kernargs
    mov rdi, Q4_WS_STAGE_JOBS_SZ
    mov rsi, KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax, rax
    jz .e_stage
    mov [g_ws_stage_jobs], rax

    ; 3. Open bank_path (O_DIRECT with O_RDONLY fallback) or shard1_path
    mov rsi, [g_ws_opts + WsCliOpts.bank_path]
    test rsi, rsi
    jz .open_gguf
    mov edi, AT_FDCWD
    mov edx, (O_RDONLY | Q4_WS_O_DIRECT)
    xor r10d, r10d
    mov eax, SYS_openat
    syscall
    test rax, rax
    jns .fd_ok
    mov rsi, [g_ws_opts + WsCliOpts.bank_path]
    mov edi, AT_FDCWD
    mov edx, O_RDONLY
    xor r10d, r10d
    mov eax, SYS_openat
    syscall
    test rax, rax
    js .e_open
    jmp .fd_ok

.open_gguf:
    cmp dword [g_ws_opts + WsCliOpts.mode], WS_MODE_RAM_TO_VRAM
    je .fd_done
    mov rsi, [rsp + 0xC0]           ; shard1_path
    mov edi, AT_FDCWD
    mov edx, O_RDONLY
    xor r10d, r10d
    mov eax, SYS_openat
    syscall
    test rax, rax
    js .e_open
.fd_ok:
    mov [g_ws_ssd_fd], eax
.fd_done:

    ; 4. Compute Pool B (n_host_slots in r13d) and Pool A (n_vram_slots in r14d)
    mov r12, [g_ws_slot_bytes]
    mov eax, [g_ws_opts + WsCliOpts.mode]
    cmp eax, WS_MODE_RAM_TO_VRAM
    je .sz_m1
    cmp eax, WS_MODE_SSD_TO_UNIFIED
    je .sz_m3

    ; Mode 2: SSD -> Pool B -> Pool A
    mov rax, [g_ws_opts + WsCliOpts.ram_bytes]
    xor edx, edx
    div r12
    mov r13d, eax
    cmp r13d, Q4_N_EXPERT
    jae .m2_hmin
    mov r13d, Q4_N_EXPERT
.m2_hmin:
    cmp r13d, Q4_WS_N_RECORDS
    jbe .m2_hmax
    mov r13d, Q4_WS_N_RECORDS
.m2_hmax:
    mov rax, [g_ws_opts + WsCliOpts.vram_bytes]
    xor edx, edx
    div r12
    mov r14d, eax
    cmp r14d, Q4_N_EXPERT
    jae .m2_vmin
    mov r14d, Q4_N_EXPERT
.m2_vmin:
    cmp r14d, Q4_WS_N_RECORDS
    jbe .sz_done
    mov r14d, Q4_WS_N_RECORDS
    jmp .sz_done

.sz_m1:
    ; Mode 1: all 10,240 experts resident in Pool B -> Pool A VRAM
    mov r13d, Q4_WS_N_RECORDS
    mov rax, [g_ws_opts + WsCliOpts.vram_bytes]
    xor edx, edx
    div r12
    mov r14d, eax
    cmp r14d, 64
    jae .m1_vmin
    mov r14d, 64
.m1_vmin:
    cmp r14d, Q4_WS_N_RECORDS
    jbe .sz_done
    mov r14d, Q4_WS_N_RECORDS
    jmp .sz_done

.sz_m3:
    ; Mode 3: SSD -> Unified Pool B (Pool A disabled)
    mov rax, [g_ws_opts + WsCliOpts.ram_bytes]
    xor edx, edx
    div r12
    mov r13d, eax
    cmp r13d, Q4_N_EXPERT
    jae .m3_hmin
    mov r13d, Q4_N_EXPERT
.m3_hmin:
    cmp r13d, Q4_WS_N_RECORDS
    jbe .m3_hmax
    mov r13d, Q4_WS_N_RECORDS
.m3_hmax:
    xor r14d, r14d

.sz_done:
    ; Overlap prefill layer L+1 iff both enabled pools can hold >= 2 full layers (512 slots)
    cmp r13d, (2 * Q4_N_EXPERT)
    jb .no_ovl
    test r14d, r14d
    jz .yes_ovl
    cmp r14d, (2 * Q4_N_EXPERT)
    jb .no_ovl
.yes_ovl:
    mov dword [g_ws_can_overlap], 1
.no_ovl:

    ; Allocate Pool B (cached GTT / unified RAM)
    mov rdi, r13
    imul rdi, r12
    mov esi, KFD_ALLOC_GTT_CACHED
    call ws_alloc_contig
    test rax, rax
    jz .e_pool_b
    mov [rsp + 0xF8], rax           ; host_va

    ; Allocate Pool A (VRAM) and init Queue #2 when n_vram_slots > 0
    mov qword [rsp + 0x100], 0
    test r14d, r14d
    jz .no_pool_a
    mov rdi, r14
    imul rdi, r12
    mov esi, KFD_ALLOC_VRAM
    call ws_alloc_contig
    test rax, rax
    jz .e_pool_a
    mov [rsp + 0x100], rax          ; vram_va

    lea rdi, [g_ws_copy_ctx]
    mov rsi, [g_code_vram]
    add rsi, KSLOT_STREAM_COPY
    mov edx, 3
    call ws_kfd_copy_init
    test eax, eax
    js .e_copy_q
    mov dword [g_ws_copy_inited], 1
.no_pool_a:

    ; 5. Allocate anonymous zeroed metadata arena and initialize WsEngine
    mov edi, Q4_WS_N_RECORDS
    mov esi, r13d
    mov edx, r14d
    call ws_meta_size
    mov r15, rax                    ; meta_bytes
    xor edi, edi
    mov rsi, r15
    mov edx, (PROT_READ | PROT_WRITE)
    mov r10d, (MAP_PRIVATE | MAP_ANONYMOUS)
    mov r8, -1
    xor r9d, r9d
    mov eax, SYS_mmap
    syscall
    cmp rax, -4095
    jae .e_meta
    mov rbx, rax                    ; meta_mem

    ; Zero WsConfig on stack [rsp + 0x00 .. 0x7F]
    mov rdi, rsp
    xor eax, eax
    mov ecx, WsConfig_size / 8
    rep stosq

    mov eax, [g_ws_opts + WsCliOpts.mode]
    mov [rsp + WsConfig.mode], eax
    mov dword [rsp + WsConfig.n_records], Q4_WS_N_RECORDS
    mov ecx, [g_ws_opts + WsCliOpts.promote_thresh]
    mov [rsp + WsConfig.promote_thresh], ecx
    mov ecx, -1
    cmp eax, WS_MODE_RAM_TO_VRAM
    je .cfg_fd
    mov ecx, [g_ws_ssd_fd]
.cfg_fd:
    mov [rsp + WsConfig.ssd_fd], ecx
    mov [rsp + WsConfig.slot_bytes], r12
    mov rcx, [rsp + 0xF8]
    mov [rsp + WsConfig.host_arena_cpu], rcx
    mov [rsp + WsConfig.host_arena_gpu], rcx
    mov [rsp + WsConfig.n_host_slots], r13d
    mov [rsp + WsConfig.n_vram_slots], r14d
    mov rcx, [rsp + 0x100]
    mov [rsp + WsConfig.vram_arena_gpu], rcx
    mov [rsp + WsConfig.meta_mem], rbx
    mov [rsp + WsConfig.meta_bytes], r15
    test r14d, r14d
    jz .cfg_nocopy
    lea rcx, [g_ws_copy_ctx]
    mov [rsp + WsConfig.copy_ctx], rcx
    lea rcx, [ws_kfd_copy_submit]
    mov [rsp + WsConfig.copy_submit], rcx
    lea rcx, [ws_kfd_copy_done]
    mov [rsp + WsConfig.copy_done], rcx
    lea rcx, [ws_kfd_copy_flush]
    mov [rsp + WsConfig.copy_flush], rcx
.cfg_nocopy:
    xor ecx, ecx
    cmp dword [g_ws_opts + WsCliOpts.mode], WS_MODE_RAM_TO_VRAM
    setne cl
    mov [rsp + WsConfig.use_uring], ecx

    lea rdi, [g_ws]
    mov rsi, rsp
    call ws_init
    test eax, eax
    js .e_init

    ; 6. Register all 40 * 256 = 10,240 expert records (and preload Pool B in Mode 1)
    xor r13d, r13d                  ; layer = 0..39
.reg_l:
    mov rax, r13
    imul rax, rax, Q4Layer_size
    lea rbp, [g_layers]
    add rbp, rax                    ; rbp = &g_layers[layer]

    ; Point layer's expert bases at staging buffers by default
    mov rax, [g_ws_stage_gate]
    mov [rbp + Q4Layer.ffn_gate_exps], rax
    mov rax, [g_ws_stage_up]
    mov [rbp + Q4Layer.ffn_up_exps], rax
    mov rax, [g_ws_stage_dn]
    mov [rbp + Q4Layer.ffn_down_exps], rax

    xor r14d, r14d                  ; expert e = 0..255
.reg_e:
    mov r15d, r13d
    shl r15d, 8
    add r15d, r14d                  ; rec_id = layer * 256 + e

    ; Zero WsRecDesc at [rsp + 0x80]
    lea rdi, [rsp + 0x80]
    xor eax, eax
    mov ecx, WsRecDesc_size / 8
    rep stosq

    cmp qword [g_ws_opts + WsCliOpts.bank_path], 0
    je .desc_gguf

    ; 1-segment aligned .experts.bin descriptor
    mov rax, r15
    imul rax, r12
    mov [rsp + 0x80 + WsRecDesc.seg_off + 0], rax
    mov [rsp + 0x80 + WsRecDesc.seg_len + 0], r12d
    mov dword [rsp + 0x80 + WsRecDesc.seg_dst_off + 0], 0
    jmp .desc_set

.desc_gguf:
    ; 3-segment zero-repack GGUF descriptor (gate, up, down)
    mov rbx, [rsp + 0xF0]           ; file_data_start

    mov r8, [rsp + 0xD8]            ; g_offs
    mov rax, [r8 + r13*8]
    add rax, rbx
    mov rcx, [rbp + Q4Layer.stride_gate_exp]
    mov rdx, r14
    imul rdx, rcx
    add rax, rdx
    mov [rsp + 0x80 + WsRecDesc.seg_off + 0], rax
    mov [rsp + 0x80 + WsRecDesc.seg_len + 0], ecx
    mov dword [rsp + 0x80 + WsRecDesc.seg_dst_off + 0], 0

    mov r8, [rsp + 0xE0]            ; u_offs
    mov rax, [r8 + r13*8]
    add rax, rbx
    mov rcx, [rbp + Q4Layer.stride_up_exp]
    mov rdx, r14
    imul rdx, rcx
    add rax, rdx
    mov [rsp + 0x80 + WsRecDesc.seg_off + 8], rax
    mov [rsp + 0x80 + WsRecDesc.seg_len + 4], ecx
    lea r9, [g_ws_off_u]
    mov edx, [r9 + r13*4]
    mov [rsp + 0x80 + WsRecDesc.seg_dst_off + 4], edx

    mov r8, [rsp + 0xE8]            ; d_offs
    mov rax, [r8 + r13*8]
    add rax, rbx
    mov rcx, [rbp + Q4Layer.stride_down_exp]
    mov rdx, r14
    imul rdx, rcx
    add rax, rdx
    mov [rsp + 0x80 + WsRecDesc.seg_off + 16], rax
    mov [rsp + 0x80 + WsRecDesc.seg_len + 8], ecx
    lea r9, [g_ws_off_d]
    mov edx, [r9 + r13*4]
    mov [rsp + 0x80 + WsRecDesc.seg_dst_off + 8], edx

.desc_set:
    lea rdi, [g_ws]
    mov esi, r15d
    lea rdx, [rsp + 0x80]
    call ws_set_rec
    test eax, eax
    js .e_init

    ; Mode 1: copy bytes into Pool B slot rec_id and mark permanent READY
    cmp dword [g_ws_opts + WsCliOpts.mode], WS_MODE_RAM_TO_VRAM
    jne .reg_next

    mov rbx, r15
    imul rbx, r12
    add rbx, [rsp + 0xF8]           ; dst_slot_cpu

    cmp qword [g_ws_opts + WsCliOpts.bank_path], 0
    je .pl_gguf
    mov edi, [g_ws_ssd_fd]
    mov rsi, rbx
    mov rdx, r12
    mov r10, r15
    imul r10, r12
    call ws_pread_full
    test eax, eax
    js .e_open
    jmp .pl_mark

.pl_gguf:
    ; Copy gate, up, down from host mmap s1_data into dst_slot_cpu
    mov r8, [rsp + 0xD8]
    mov rsi, [r8 + r13*8]
    add rsi, [rsp + 0xD0]
    mov rcx, [rbp + Q4Layer.stride_gate_exp]
    mov rax, r14
    imul rax, rcx
    add rsi, rax
    mov rdi, rbx
    shr rcx, 3
    rep movsq

    mov r8, [rsp + 0xE0]
    mov rsi, [r8 + r13*8]
    add rsi, [rsp + 0xD0]
    mov rcx, [rbp + Q4Layer.stride_up_exp]
    mov rax, r14
    imul rax, rcx
    add rsi, rax
    lea r9, [g_ws_off_u]
    mov eax, [r9 + r13*4]
    lea rdi, [rbx + rax]
    shr rcx, 3
    rep movsq

    mov r8, [rsp + 0xE8]
    mov rsi, [r8 + r13*8]
    add rsi, [rsp + 0xD0]
    mov rcx, [rbp + Q4Layer.stride_down_exp]
    mov rax, r14
    imul rax, rcx
    add rsi, rax
    lea r9, [g_ws_off_d]
    mov eax, [r9 + r13*4]
    lea rdi, [rbx + rax]
    shr rcx, 3
    rep movsq

.pl_mark:
    lea rdi, [g_ws]
    mov esi, r15d
    mov edx, r15d
    call ws_preload_host
    test eax, eax
    js .e_init

.reg_next:
    inc r14d
    cmp r14d, Q4_N_EXPERT
    jb .reg_e
    inc r13d
    cmp r13d, Q4_N_LAYER
    jb .reg_l

    ; Close bank fd in Mode 1 after preload completes
    cmp dword [g_ws_opts + WsCliOpts.mode], WS_MODE_RAM_TO_VRAM
    jne .banner
    mov edi, [g_ws_ssd_fd]
    test edi, edi
    js .banner
    mov eax, SYS_close
    syscall
    mov dword [g_ws_ssd_fd], -1

.banner:
    lea rdi, [g_ws]
    call ws_print_banner

    xor eax, eax
    add rsp, 264
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.e_stage:
    mov rdi, 0xE200
    jmp ws_fatal
.e_open:
    mov rdi, 0xE201
    jmp ws_fatal
.e_pool_b:
    mov rdi, 0xE202
    jmp ws_fatal
.e_pool_a:
    mov rdi, 0xE203
    jmp ws_fatal
.e_copy_q:
    mov rdi, 0xE204
    jmp ws_fatal
.e_meta:
    mov rdi, 0xE205
    jmp ws_fatal
.e_init:
    mov rdi, 0xE206
    jmp ws_fatal

; ============================================================================
; void q4_stream_unpin_pending()
; Releases any active layer pins and any prefetched lookahead layer pins.
; Caller ensures the GPU queue is idle (after kfd_sync).
; ============================================================================
q4_stream_unpin_pending:
    cmp dword [g_ws_opts + WsCliOpts.mode], 0
    je .ret
    push rbx
    mov edx, [g_ws_pinned_cnt]
    test edx, edx
    jz .chk_la
    mov dword [g_ws_pinned_cnt], 0
    lea rdi, [g_ws]
    lea rsi, [g_ws_pinned_recs]
    call ws_unpin_batch
.chk_la:
    cmp dword [g_ws_prefetched_layer], -1
    je .done
    mov dword [g_ws_prefetched_layer], -1
    lea rdi, [g_ws]
    lea rsi, [g_ws_lookahead_recs]
    mov edx, Q4_N_EXPERT
    call ws_unpin_batch
.done:
    pop rbx
.ret:
    ret

; ============================================================================
; Internal: q4_stream_dispatch_stage(edi = layer_idx, rsi = layer_ptr, edx = count)
; Emits one k_stream_copy dispatch on the main compute queue copying count
; experts' (gate, up, down) from g_ws_active_vas[0..count-1] into stage_*.
; ============================================================================
q4_stream_dispatch_stage:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40
    mov r12d, edi                   ; layer_idx
    mov r13, rsi                    ; layer_ptr
    mov r14d, edx                   ; count

    ; Select ping-pong job ring and kernarg slot
    mov eax, [g_ws_stage_slot]
    xor eax, 1
    mov [g_ws_stage_slot], eax
    mov rbx, [g_ws_stage_jobs]
    mov ecx, eax
    imul ecx, ecx, Q4_WS_STAGE_SLOT_STRIDE
    lea r15, [rbx + rcx]            ; r15 = jobs_va
    shl eax, 6
    lea rbp, [rbx + Q4_WS_STAGE_KA_OFF + rax] ; rbp = ka_va

    ; Load per-layer strides and intra-slot offsets
    mov rax, [r13 + Q4Layer.stride_gate_exp]
    mov [rsp + 0], rax              ; g_stride
    mov rax, [r13 + Q4Layer.stride_up_exp]
    mov [rsp + 8], rax              ; u_stride
    mov rax, [r13 + Q4Layer.stride_down_exp]
    mov [rsp + 16], rax             ; d_stride
    lea r8, [g_ws_off_u]
    mov eax, [r8 + r12*4]
    mov [rsp + 24], eax             ; off_u
    lea r8, [g_ws_off_d]
    mov eax, [r8 + r12*4]
    mov [rsp + 28], eax             ; off_d

    mov r8, [g_ws_stage_gate]       ; cur_dst_g
    mov r9, [g_ws_stage_up]         ; cur_dst_u
    mov r10, [g_ws_stage_dn]        ; cur_dst_d
    mov r11, r15                    ; job cursor
    lea rsi, [g_ws_active_vas]
    xor ecx, ecx
.job_lp:
    cmp ecx, r14d
    jae .jobs_done
    mov rax, [rsi + rcx*8]          ; src_base

    ; Job 0: gate
    mov rdx, [rsp + 0]
    mov [r11 + 0x00], rax
    mov [r11 + 0x08], r8
    mov edi, edx
    shr edi, 4
    mov [r11 + 0x10], edi
    mov dword [r11 + 0x14], 0
    mov qword [r11 + 0x18], 0
    add r8, rdx
    add r11, 32

    ; Job 1: up
    mov edi, [rsp + 24]
    lea rbx, [rax + rdi]
    mov rdx, [rsp + 8]
    mov [r11 + 0x00], rbx
    mov [r11 + 0x08], r9
    mov edi, edx
    shr edi, 4
    mov [r11 + 0x10], edi
    mov dword [r11 + 0x14], 0
    mov qword [r11 + 0x18], 0
    add r9, rdx
    add r11, 32

    ; Job 2: down
    mov edi, [rsp + 28]
    lea rbx, [rax + rdi]
    mov rdx, [rsp + 16]
    mov [r11 + 0x00], rbx
    mov [r11 + 0x08], r10
    mov edi, edx
    shr edi, 4
    mov [r11 + 0x10], edi
    mov dword [r11 + 0x14], 0
    mov qword [r11 + 0x18], 0
    add r10, rdx
    add r11, 32

    inc ecx
    jmp .job_lp

.jobs_done:
    lea eax, [r14d + r14d*2]        ; n_jobs = 3 * count
    mov ecx, 3                      ; wgs_shift = 3 (8 WGs/job) for decode
    cmp r14d, 64
    jbe .wgs_ok
    mov ecx, 2                      ; wgs_shift = 2 (4 WGs/job) for 256-expert prefill
.wgs_ok:
    mov [rbp + 0x00], r15           ; jobs_ptr
    mov [rbp + 0x08], eax           ; n_jobs
    mov [rbp + 0x0C], ecx           ; wgs_shift
    sfence

    mov edx, eax
    shl edx, cl
    shl edx, 8                      ; grid_x = (n_jobs << wgs_shift) * 256
    mov rdi, [g_code_vram]
    add rdi, KSLOT_STREAM_COPY
    mov rsi, rbp
    mov ecx, 256
    xor r8d, r8d
    mov r9d, 1
    call kfd_enqueue

    ; Ensure layer expert base pointers target the active staging arena
    mov rax, [g_ws_stage_gate]
    mov [r13 + Q4Layer.ffn_gate_exps], rax
    mov rax, [g_ws_stage_up]
    mov [r13 + Q4Layer.ffn_up_exps], rax
    mov rax, [g_ws_stage_dn]
    mov [r13 + Q4Layer.ffn_down_exps], rax

    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; void q4_stream_prepare_decode_b1(edi = layer_idx, rsi = layer_ptr, rdx = state_va)
; Syncs router output ACT_TOPK_IDS[0..7], fetches the 8 experts, remaps IDs
; to 0..7, and enqueues k_stream_copy into stage_{gate,up,dn}.
; ============================================================================
q4_stream_prepare_decode_b1:
    cmp dword [g_ws_opts + WsCliOpts.mode], 0
    je .ret
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d, edi
    mov r13, rsi
    mov r14, rdx

    call kfd_sync
    test rax, rax
    js .e_sync
    call q4_stream_unpin_pending

    ; Read 8 active expert IDs from ACT_TOPK_IDS
    mov r15d, r12d
    shl r15d, 8                     ; layer_idx * 256
    lea rbx, [r14 + ACT_TOPK_IDS]
    lea rsi, [g_ws_pinned_recs]
    xor ecx, ecx
.rd_b1:
    mov eax, [rbx + rcx*4]
    add eax, r15d
    mov [rsi + rcx*4], eax
    inc ecx
    cmp ecx, Q4_N_EXPERT_USED
    jb .rd_b1
    mov dword [g_ws_pinned_cnt], Q4_N_EXPERT_USED

    lea rdi, [g_ws]
    lea rsi, [g_ws_pinned_recs]
    mov edx, Q4_N_EXPERT_USED
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
    call ws_prefetch_batch
    test eax, eax
    js .e_batch

    lea rdi, [g_ws]
    lea rsi, [g_ws_pinned_recs]
    mov edx, Q4_N_EXPERT_USED
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
    lea r8, [g_ws_active_vas]
    call ws_wait_batch
    test eax, eax
    js .e_batch

    ; Remap ACT_TOPK_IDS[0..7] -> 0..7
    xor ecx, ecx
.rm_b1:
    mov [rbx + rcx*4], ecx
    inc ecx
    cmp ecx, Q4_N_EXPERT_USED
    jb .rm_b1

    mov edi, r12d
    mov rsi, r13
    mov edx, Q4_N_EXPERT_USED
    call q4_stream_dispatch_stage

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
.ret:
    ret
.e_sync:
    mov rdi, 0xE207
    jmp ws_fatal
.e_batch:
    mov rdi, 0xE208
    jmp ws_fatal

; ============================================================================
; void q4_stream_prepare_decode_uniq(edi = layer_idx, rsi = layer_ptr, rdx = state_va)
; Syncs router output ACT_UNIQ_IDS[0..63], fetches the K active experts,
; remaps uniq_ids[0..K-1] to 0..K-1, and enqueues k_stream_copy into stage_*.
; ============================================================================
q4_stream_prepare_decode_uniq:
    cmp dword [g_ws_opts + WsCliOpts.mode], 0
    je .ret
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d, edi
    mov r13, rsi
    mov r14, rdx

    call kfd_sync
    test rax, rax
    js .e_sync
    call q4_stream_unpin_pending

    ; Scan ACT_UNIQ_IDS[0..63] until sentinel >= Q4_N_EXPERT
    mov eax, r12d
    shl eax, 8                      ; layer_idx * 256
    lea rbx, [r14 + ACT_UNIQ_IDS]
    lea rsi, [g_ws_pinned_recs]
    xor r15d, r15d
.rd_u:
    cmp r15d, 64
    jae .rd_u_done
    mov edx, [rbx + r15*4]
    cmp edx, Q4_N_EXPERT
    jae .rd_u_done
    add edx, eax
    mov [rsi + r15*4], edx
    inc r15d
    jmp .rd_u
.rd_u_done:
    test r15d, r15d
    jz .done
    mov [g_ws_pinned_cnt], r15d

    lea rdi, [g_ws]
    lea rsi, [g_ws_pinned_recs]
    mov edx, r15d
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
    call ws_prefetch_batch
    test eax, eax
    js .e_batch

    lea rdi, [g_ws]
    lea rsi, [g_ws_pinned_recs]
    mov edx, r15d
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
    lea r8, [g_ws_active_vas]
    call ws_wait_batch
    test eax, eax
    js .e_batch

    ; Remap ACT_UNIQ_IDS[0..K-1] -> 0..K-1
    xor ecx, ecx
.rm_u:
    mov [rbx + rcx*4], ecx
    inc ecx
    cmp ecx, r15d
    jb .rm_u

    mov edi, r12d
    mov rsi, r13
    mov edx, r15d
    call q4_stream_dispatch_stage

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
.ret:
    ret
.e_sync:
    mov rdi, 0xE207
    jmp ws_fatal
.e_batch:
    mov rdi, 0xE208
    jmp ws_fatal

; ============================================================================
; void q4_stream_prepare_prefill_layer(edi = layer_idx, rsi = layer_ptr)
; Caller has synced Queue #1 (pf_sync). Unpins previous layer, stages all 256
; experts of layer_idx into stage_{gate,up,dn}, and prefetches layer_idx + 1
; asynchronously when pools have >= 512 slots.
; ============================================================================
q4_stream_prepare_prefill_layer:
    cmp dword [g_ws_opts + WsCliOpts.mode], 0
    je .ret
    push rbx
    push r12
    push r13
    mov r12d, edi
    mov r13, rsi

    ; Release previous active layer pins (preserve matching lookahead if any)
    mov edx, [g_ws_pinned_cnt]
    test edx, edx
    jz .no_prev
    mov dword [g_ws_pinned_cnt], 0
    lea rdi, [g_ws]
    lea rsi, [g_ws_pinned_recs]
    call ws_unpin_batch
.no_prev:

    ; Populate rec_ids for layer_idx * 256 + [0..255]
    mov eax, r12d
    shl eax, 8
    lea rsi, [g_ws_pinned_recs]
    xor ecx, ecx
.fill_l:
    lea edx, [eax + ecx]
    mov [rsi + rcx*4], edx
    inc ecx
    cmp ecx, Q4_N_EXPERT
    jb .fill_l
    mov dword [g_ws_pinned_cnt], Q4_N_EXPERT

    ; Reuse lookahead pins if layer_idx was already prefetched
    cmp [g_ws_prefetched_layer], r12d
    jne .need_pf
    mov dword [g_ws_prefetched_layer], -1
    jmp .do_wait

.need_pf:
    cmp dword [g_ws_prefetched_layer], -1
    je .issue_pf
    mov dword [g_ws_prefetched_layer], -1
    lea rdi, [g_ws]
    lea rsi, [g_ws_lookahead_recs]
    mov edx, Q4_N_EXPERT
    call ws_unpin_batch
.issue_pf:
    lea rdi, [g_ws]
    lea rsi, [g_ws_pinned_recs]
    mov edx, Q4_N_EXPERT
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
    call ws_prefetch_batch
    test eax, eax
    js .e_batch

.do_wait:
    lea rdi, [g_ws]
    lea rsi, [g_ws_pinned_recs]
    mov edx, Q4_N_EXPERT
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
    lea r8, [g_ws_active_vas]
    call ws_wait_batch
    test eax, eax
    js .e_batch

    mov edi, r12d
    mov rsi, r13
    mov edx, Q4_N_EXPERT
    call q4_stream_dispatch_stage

    ; Lookahead prefetch layer_idx + 1 on SSD io_uring / Queue #2 when pools allow overlap
    cmp dword [g_ws_can_overlap], 0
    je .done
    lea ebx, [r12d + 1]
    cmp ebx, Q4_N_LAYER
    jae .done
    mov eax, ebx
    shl eax, 8
    lea rsi, [g_ws_lookahead_recs]
    xor ecx, ecx
.fill_la:
    lea edx, [eax + ecx]
    mov [rsi + rcx*4], edx
    inc ecx
    cmp ecx, Q4_N_EXPERT
    jb .fill_la

    lea rdi, [g_ws]
    lea rsi, [g_ws_lookahead_recs]
    mov edx, Q4_N_EXPERT
    mov ecx, WS_FLAG_ALLOW_DIRECT_GTT
    call ws_prefetch_batch
    test eax, eax
    js .done
    mov [g_ws_prefetched_layer], ebx

.done:
    pop r13
    pop r12
    pop rbx
.ret:
    ret
.e_batch:
    mov rdi, 0xE208
    jmp ws_fatal

; ============================================================================
; void q4_stream_fini()
; Prints streaming telemetry, tears down io_uring and Queue #2, closes ssd_fd.
; ============================================================================
q4_stream_fini:
    cmp dword [g_ws_opts + WsCliOpts.mode], 0
    je .ret
    push rbx
    call q4_stream_unpin_pending
    lea rdi, [g_ws]
    call ws_print_stats
    lea rdi, [g_ws]
    call ws_destroy
    cmp dword [g_ws_copy_inited], 0
    je .no_cq
    mov dword [g_ws_copy_inited], 0
    lea rdi, [g_ws_copy_ctx]
    call ws_kfd_copy_fini
.no_cq:
    mov edi, [g_ws_ssd_fd]
    test edi, edi
    js .done
    mov dword [g_ws_ssd_fd], -1
    mov eax, SYS_close
    syscall
.done:
    pop rbx
.ret:
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
