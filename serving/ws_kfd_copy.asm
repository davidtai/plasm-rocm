; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; serving/ws_kfd_copy.asm
; Zero-Libc Dedicated Async KFD Copy Queue (Queue #2) for Weight Streaming.
;
; Implements the WsConfig copy backend callbacks (System V ABI):
;   ws_kfd_copy_init(ctx, k_stream_copy_desc_va, wgs_shift) -> i32
;   ws_kfd_copy_submit(ctx, src_va, dst_va, bytes) -> u64 ticket
;   ws_kfd_copy_flush(ctx)
;   ws_kfd_copy_done(ctx) -> u64 completed_ticket
;   ws_kfd_copy_fini(ctx)
;
; Runs k_stream_copy on its own independent KFD compute queue so Pool B (GTT)
; -> Pool A (VRAM) transfers overlap asynchronously with the main inference
; compute queue.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

%define WS_COPY_RING_SIZE       65536           ; 16384 dwords
%define WS_COPY_RING_DW         16384
%define WS_COPY_MAX_JOBS        2048            ; 64 KiB job ring (32 B/job)
%define WS_COPY_MAX_BATCHES     256             ; 256 kernarg slots (16 B/slot)
%define WS_COPY_CWSR_ALLOC_SZ   0x1d57000       ; matches gfx1201 kfd.asm
%define WS_COPY_CWSR_SIZE       0x1d47000
%define WS_COPY_CTL_STACK_SZ    0x7000

struc WsKfdCopy
    .fd_kfd:            resd 1      ; +0x00
    .gpu_id:            resd 1      ; +0x04
    .queue_id:          resd 1      ; +0x08
    .wgs_shift:         resd 1      ; +0x0C
    .va_ring:           resq 1      ; +0x10
    .va_ptrs:           resq 1      ; +0x18
    .va_eop:            resq 1      ; +0x20
    .va_cwsr:           resq 1      ; +0x28
    .va_sig:            resq 1      ; +0x30 coherent GTT u64 completion ticket
    .doorbell_ptr:      resq 1      ; +0x38 BAR2 doorbell mapping
    .va_jobs:           resq 1      ; +0x40 WsCopyJob[WS_COPY_MAX_JOBS]
    .va_kargs:          resq 1      ; +0x48 kernarg[WS_COPY_MAX_BATCHES] (16 B each)
    .wptr_val:          resq 1      ; +0x50 monotonic dword write pointer
    .next_ticket:       resq 1      ; +0x58 monotonic copy ticket counter
    .job_cursor:        resd 1      ; +0x60 current job index in va_jobs ring
    .open_start:        resd 1      ; +0x64 start index of open batch
    .open_count:        resd 1      ; +0x68 jobs in open batch
    .karg_cursor:       resd 1      ; +0x6C kernarg slot cursor (0..255)
    .open_last_ticket:  resq 1      ; +0x70 ticket of last job in open batch
    .doorbell_mmap:     resq 1      ; +0x78 page-aligned base for munmap
endstruc                            ; 128 bytes

extern kfd_alloc
extern kfd_get_device_info

section .text

global ws_kfd_copy_init
global ws_kfd_copy_submit
global ws_kfd_copy_flush
global ws_kfd_copy_done
global ws_kfd_copy_fini

; ============================================================================
; i32 ws_kfd_copy_init(WsKfdCopy *ctx [rdi], u64 desc_va [rsi], u32 wgs_shift [edx])
; ============================================================================
ws_kfd_copy_init:
    push rbx
    push r12
    push r13
    sub rsp, 128                    ; ioctl buffer (96 B) + locals
    mov rbx, rdi
    mov r12, rsi                    ; k_stream_copy AMDHSA descriptor VA
    mov r13d, edx                   ; wgs_shift (default 3 = 8 WGs/job)
    test r13d, r13d
    jnz .ws_ok
    mov r13d, 3
.ws_ok:
    ; Zero ctx (128 B)
    mov rdi, rbx
    xor eax, eax
    mov ecx, WsKfdCopy_size / 8
    rep stosq
    mov [rbx + WsKfdCopy.wgs_shift], r13d

    lea rdi, [rbx + WsKfdCopy.fd_kfd]
    lea rsi, [rbx + WsKfdCopy.gpu_id]
    call kfd_get_device_info

    ; Allocate PM4 ring, ptrs, EOP, CWSR, sig, jobs, kargs
    mov rdi, WS_COPY_RING_SIZE
    mov rsi, KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax, rax
    jz .fail
    mov [rbx + WsKfdCopy.va_ring], rax

    mov rdi, 4096
    mov rsi, KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax, rax
    jz .fail
    mov [rbx + WsKfdCopy.va_ptrs], rax

    mov rdi, 4096
    mov rsi, KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax, rax
    jz .fail
    mov [rbx + WsKfdCopy.va_eop], rax

    mov rdi, WS_COPY_CWSR_ALLOC_SZ
    mov rsi, KFD_ALLOC_GTT_CACHED
    call kfd_alloc
    test rax, rax
    jz .fail
    mov [rbx + WsKfdCopy.va_cwsr], rax

    mov rdi, 4096
    mov rsi, KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax, rax
    jz .fail
    mov [rbx + WsKfdCopy.va_sig], rax

    mov rdi, WS_COPY_MAX_JOBS * 32
    mov rsi, KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax, rax
    jz .fail
    mov [rbx + WsKfdCopy.va_jobs], rax

    mov rdi, WS_COPY_MAX_BATCHES * 16
    mov rsi, KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax, rax
    jz .fail
    mov [rbx + WsKfdCopy.va_kargs], rax

    ; Zero ring, ptrs, sig
    mov rdi, [rbx + WsKfdCopy.va_ring]
    xor eax, eax
    mov ecx, WS_COPY_RING_SIZE / 8
    rep stosq
    mov rdi, [rbx + WsKfdCopy.va_ptrs]
    mov ecx, 4096 / 8
    rep stosq
    mov rdi, [rbx + WsKfdCopy.va_sig]
    mov ecx, 4096 / 8
    rep stosq

    ; Create Queue #2 (KFD_QUEUE_TYPE_COMPUTE = 0)
    mov rdi, rsp
    xor eax, eax
    mov ecx, 16
    rep stosq

    mov rax, [rbx + WsKfdCopy.va_ring]
    mov [rsp + 0], rax
    mov rax, [rbx + WsKfdCopy.va_ptrs]
    mov [rsp + 8], rax
    add rax, 0x40
    mov [rsp + 16], rax
    mov dword [rsp + 32], WS_COPY_RING_SIZE
    mov eax, [rbx + WsKfdCopy.gpu_id]
    mov [rsp + 36], eax
    mov dword [rsp + 40], KFD_QUEUE_TYPE_COMPUTE
    mov dword [rsp + 44], 100
    mov dword [rsp + 48], 7
    mov rax, [rbx + WsKfdCopy.va_eop]
    mov [rsp + 56], rax
    mov qword [rsp + 64], 4096
    mov rax, [rbx + WsKfdCopy.va_cwsr]
    mov [rsp + 72], rax
    mov dword [rsp + 80], WS_COPY_CWSR_SIZE
    mov dword [rsp + 84], WS_COPY_CTL_STACK_SZ

    mov edi, [rbx + WsKfdCopy.fd_kfd]
    mov esi, AMDKFD_IOC_CREATE_QUEUE
    mov rdx, rsp
    mov eax, SYS_ioctl
    syscall
    test rax, rax
    js .fail

    mov eax, [rsp + 52]
    mov [rbx + WsKfdCopy.queue_id], eax

    ; Map BAR2 doorbell page
    mov r8, [rsp + 24]              ; doorbell_offset
    mov r9, r8
    and r9, -4096
    and r8, 4095
    push r8
    xor edi, edi
    mov rsi, 8192
    mov edx, PROT_READ | PROT_WRITE
    mov r10d, MAP_SHARED
    mov r8d, [rbx + WsKfdCopy.fd_kfd]
    mov eax, SYS_mmap
    syscall
    pop r8
    cmp rax, -4095
    jae .fail
    mov [rbx + WsKfdCopy.doorbell_mmap], rax
    add rax, r8
    mov [rbx + WsKfdCopy.doorbell_ptr], rax

    ; Emit invariant GFX12 SH compute registers + k_stream_copy PGM ONCE
    mov rcx, [rbx + WsKfdCopy.va_ring]
    mov dword [rcx +  0*4], 0xC0017602
    mov dword [rcx +  1*4], SH_COMPUTE_PGM_RSRC3
    mov eax, [r12 + 0x2C]           ; rsrc3 from AMDHSA descriptor (or 0x10)
    test eax, eax
    jnz .r3_ok
    mov eax, 0x10
.r3_ok:
    mov dword [rcx +  2*4], eax

    mov dword [rcx +  3*4], 0xC0017602
    mov dword [rcx +  4*4], SH_COMPUTE_TMPRING_SIZE
    mov dword [rcx +  5*4], 0

    mov dword [rcx +  6*4], 0xC0037602
    mov dword [rcx +  7*4], SH_COMPUTE_RESTART_X
    mov dword [rcx +  8*4], 0
    mov dword [rcx +  9*4], 0
    mov dword [rcx + 10*4], 0

    mov dword [rcx + 11*4], 0xC0017602
    mov dword [rcx + 12*4], SH_COMPUTE_RESOURCE_LIMITS
    mov dword [rcx + 13*4], 0

    mov dword [rcx + 14*4], 0xC0087602
    mov dword [rcx + 15*4], SH_COMPUTE_START_X
    mov dword [rcx + 16*4], 0
    mov dword [rcx + 17*4], 0
    mov dword [rcx + 18*4], 0
    mov dword [rcx + 19*4], 256     ; NUM_THREAD_X = 256
    mov dword [rcx + 20*4], 1
    mov dword [rcx + 21*4], 1
    mov dword [rcx + 22*4], 0
    mov dword [rcx + 23*4], 0

    ; PGM_LO / PGM_HI = (desc_va + 256) >> 8
    lea rax, [r12 + 256]
    shr rax, 8
    mov dword [rcx + 24*4], 0xC0027602
    mov dword [rcx + 25*4], SH_COMPUTE_PGM_LO
    mov dword [rcx + 26*4], eax
    shr rax, 32
    mov dword [rcx + 27*4], eax

    ; PGM_RSRC1 / PGM_RSRC2 from descriptor (+0x30, +0x34)
    mov dword [rcx + 28*4], 0xC0027602
    mov dword [rcx + 29*4], SH_COMPUTE_PGM_RSRC1
    mov eax, [r12 + 0x30]
    mov dword [rcx + 30*4], eax
    mov eax, [r12 + 0x34]
    mov dword [rcx + 31*4], eax

    mov qword [rbx + WsKfdCopy.wptr_val], 32
    sfence
    mov rax, [rbx + WsKfdCopy.va_ptrs]
    mov qword [rax], 32
    sfence
    mov rax, [rbx + WsKfdCopy.doorbell_ptr]
    mov qword [rax], 32
    sfence

    xor eax, eax
    add rsp, 128
    pop r13
    pop r12
    pop rbx
    ret

.fail:
    mov eax, -1
    add rsp, 128
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; u64 ws_kfd_copy_submit(WsKfdCopy *ctx [rdi], u64 src_va [rsi],
;                        u64 dst_va [rdx], u64 bytes [rcx])
; Appends a 32-byte WsCopyJob into the open batch. Auto-flushes if the batch
; hits the end of the job ring so every batch stays contiguous in va_jobs.
; ============================================================================
ws_kfd_copy_submit:
    push rbx
    push r12
    push r13
    push r14
    mov rbx, rdi
    mov r12, rsi                    ; src_va
    mov r13, rdx                    ; dst_va
    mov r14, rcx                    ; bytes

    ; Keep open batch contiguous inside va_jobs[0..WS_COPY_MAX_JOBS-1]
    mov eax, [rbx + WsKfdCopy.job_cursor]
    cmp eax, WS_COPY_MAX_JOBS
    jb .sub_room
    cmp dword [rbx + WsKfdCopy.open_count], 0
    je .sub_wrap
    mov rdi, rbx
    call ws_kfd_copy_flush
.sub_wrap:
    mov dword [rbx + WsKfdCopy.job_cursor], 0
    mov dword [rbx + WsKfdCopy.open_start], 0
    xor eax, eax

.sub_room:
    cmp dword [rbx + WsKfdCopy.open_count], 0
    jne .sub_append
    mov [rbx + WsKfdCopy.open_start], eax
.sub_append:
    mov r8, [rbx + WsKfdCopy.va_jobs]
    mov ecx, eax
    shl rcx, 5                      ; idx * 32
    lea r9, [r8 + rcx]
    mov [r9 + 0x00], r12            ; src_va
    mov [r9 + 0x08], r13            ; dst_va
    lea r10, [r14 + 15]
    shr r10, 4                      ; n_vec4
    mov [r9 + 0x10], r10d
    mov dword [r9 + 0x14], 0
    mov qword [r9 + 0x18], 0

    inc eax
    mov [rbx + WsKfdCopy.job_cursor], eax
    inc dword [rbx + WsKfdCopy.open_count]

    mov rax, [rbx + WsKfdCopy.next_ticket]
    inc rax
    mov [rbx + WsKfdCopy.next_ticket], rax
    mov [rbx + WsKfdCopy.open_last_ticket], rax

    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; void ws_kfd_copy_flush(WsKfdCopy *ctx [rdi])
; Emits ACQUIRE_MEM + USER_DATA_0..1 + DISPATCH_DIRECT(k_stream_copy) +
; CS_PARTIAL_FLUSH + RELEASE_MEM(ticket -> va_sig) on Queue #2 and rings
; Queue #2's doorbell without blocking.
; ============================================================================
ws_kfd_copy_flush:
    push rbx
    push r12
    mov rbx, rdi
    mov r12d, [rbx + WsKfdCopy.open_count]
    test r12d, r12d
    jz .fl_done

    ; Populate kernarg slot: { jobs_ptr, n_jobs, wgs_shift }
    mov eax, [rbx + WsKfdCopy.karg_cursor]
    mov ecx, eax
    inc ecx
    and ecx, WS_COPY_MAX_BATCHES - 1
    mov [rbx + WsKfdCopy.karg_cursor], ecx
    shl rax, 4                      ; * 16 B
    mov r8, [rbx + WsKfdCopy.va_kargs]
    add r8, rax                     ; r8 = karg_va

    mov edx, [rbx + WsKfdCopy.open_start]
    shl rdx, 5                      ; * 32 B
    add rdx, [rbx + WsKfdCopy.va_jobs]
    mov [r8 + 0x00], rdx            ; jobs_ptr
    mov [r8 + 0x08], r12d           ; n_jobs
    mov eax, [rbx + WsKfdCopy.wgs_shift]
    mov [r8 + 0x0C], eax            ; wgs_shift

    ; Reserve 32 dwords on Queue #2 ring (wrap with NOPs if < 32 dw before end)
    mov r10, [rbx + WsKfdCopy.wptr_val]
    mov rax, r10
    and eax, WS_COPY_RING_DW - 1
    mov r9, [rbx + WsKfdCopy.va_ring]
    cmp eax, WS_COPY_RING_DW - 32
    jbe .fl_emit
    ; Pad remainder of ring with NOPs
    mov ecx, WS_COPY_RING_DW
    sub ecx, eax
    add r10, rcx
.fl_nop:
    mov dword [r9 + rax*4], PM4_NOP_1DW
    inc eax
    dec ecx
    jnz .fl_nop
    xor eax, eax

.fl_emit:
    lea rdx, [r9 + rax*4]           ; ring write cursor

    ; 1. ACQUIRE_MEM (8 dw): invalidate GL2/L1 so GPU sees CPU/SSD GTT writes
    mov dword [rdx +  0*4], PM4_ACQUIRE_MEM_HDR
    mov dword [rdx +  1*4], 0
    mov dword [rdx +  2*4], 0xFFFFFFFF
    mov dword [rdx +  3*4], 0x00FFFFFF
    mov dword [rdx +  4*4], 0
    mov dword [rdx +  5*4], 0
    mov dword [rdx +  6*4], 10
    mov dword [rdx +  7*4], PM4_GCR_SYS_GFX12

    ; 2. SET_SH_REG USER_DATA_0..1 = karg_va (4 dw)
    mov dword [rdx +  8*4], 0xC0027602
    mov dword [rdx +  9*4], SH_COMPUTE_USER_DATA_0
    mov dword [rdx + 10*4], r8d
    mov rax, r8
    shr rax, 32
    mov dword [rdx + 11*4], eax

    ; 3. DISPATCH_DIRECT(num_wg = n_jobs << wgs_shift, 1, 1) (5 dw)
    mov ecx, [rbx + WsKfdCopy.wgs_shift]
    mov eax, r12d
    shl eax, cl
    mov dword [rdx + 12*4], PM4_DISPATCH_DIRECT_SC
    mov dword [rdx + 13*4], eax
    mov dword [rdx + 14*4], 1
    mov dword [rdx + 15*4], 1
    mov dword [rdx + 16*4], PM4_DISPATCH_INIT_WAVE32

    ; 4. CS_PARTIAL_FLUSH (2 dw)
    mov dword [rdx + 17*4], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rdx + 18*4], PM4_CS_PARTIAL_FLUSH_OFFLD

    ; 5. RELEASE_MEM(open_last_ticket -> va_sig) (8 dw)
    mov dword [rdx + 19*4], PM4_RELEASE_MEM_HDR
    mov dword [rdx + 20*4], PM4_RELEASE_MEM_DW1
    mov dword [rdx + 21*4], PM4_RELEASE_MEM_DW2
    mov rax, [rbx + WsKfdCopy.va_sig]
    mov dword [rdx + 22*4], eax
    shr rax, 32
    mov dword [rdx + 23*4], eax
    mov rax, [rbx + WsKfdCopy.open_last_ticket]
    mov dword [rdx + 24*4], eax
    shr rax, 32
    mov dword [rdx + 25*4], eax
    mov dword [rdx + 26*4], 0

    add r10, 27
    mov [rbx + WsKfdCopy.wptr_val], r10
    mov dword [rbx + WsKfdCopy.open_count], 0

    ; Publish wptr and ring Queue #2 BAR2 doorbell
    sfence
    mov rax, [rbx + WsKfdCopy.va_ptrs]
    mov [rax], r10
    sfence
    mov rax, [rbx + WsKfdCopy.doorbell_ptr]
    mov [rax], r10
    sfence

.fl_done:
    pop r12
    pop rbx
    ret

; ============================================================================
; u64 ws_kfd_copy_done(WsKfdCopy *ctx [rdi])
; ============================================================================
ws_kfd_copy_done:
    mov rax, [rdi + WsKfdCopy.va_sig]
    mov rax, [rax]
    ret

; ============================================================================
; void ws_kfd_copy_fini(WsKfdCopy *ctx [rdi])
; ============================================================================
ws_kfd_copy_fini:
    sub rsp, 16
    mov eax, [rdi + WsKfdCopy.queue_id]
    mov [rsp + 0], eax
    mov dword [rsp + 4], 0
    mov edi, [rdi + WsKfdCopy.fd_kfd]
    mov esi, AMDKFD_IOC_DESTROY_QUEUE
    mov rdx, rsp
    mov eax, SYS_ioctl
    syscall
    add rsp, 16
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
