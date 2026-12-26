; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; arch/gfx1201/runtime/kfd_mgpu2.asm - Pure x86-64 NASM Zero-Libc Dual-GPU
; /dev/kfd Direct PM4 Runtime for AMD RDNA4 (gfx1201 / Navi 48)
;
; Drop-in ABI superset of arch/gfx1201/runtime/kfd.asm supporting 1 or 2
; gfx1201 GPUs in one process (one shared /dev/kfd fd, per-device DRM render
; fd, per-device PM4 queue, disjoint per-device private VRAM VA ranges, and a
; unified shared GTT/USERPTR VA range mapped identically into BOTH GPUs).
;
; VA Space Layout (64-bit unified CPU/GPU virtual addresses):
;   [0x0000_0010_0000_0000, 0x0000_0020_0000_0000) : Dev 0 internal + private VRAM/GTT (64 GiB)
;   [0x0000_0020_0000_0000, 0x0000_0030_0000_0000) : Dev 1 internal + private VRAM/GTT (64 GiB)
;   [0x0000_0030_0000_0000, 0x0000_0080_0000_0000) : Shared GTT / USERPTR mapped to ALL GPUs (320 GiB)
;
; Device Discovery & Ordering:
;   - PLASM_KFD_NODES=2,1 : explicit comma-separated KFD topology node IDs
;   - PLASM_KFD_NODE=N    : single-node override (when want_gpus == 1)
;   - Default             : scan /sys/class/kfd/kfd/topology/nodes/* for
;                           gfx_target_version == 120001 and sort descending by
;                           location_id (so on tea-rack-wg: Node 2 / 0b:00.0
;                           Gen4 x8 = dev 0, Node 1 / 06:00.0 Gen3 x4 = dev 1)
;
; Exports (100% ABI compatible with kfd.asm + multi-GPU extensions):
;   kfd_init() -> rax (0 ok, <0 err; calls kfd_mgpu2_init(1))
;   kfd_mgpu2_init(edi = want_gpus) -> eax (n_devs: 1 or 2, or <0 err)
;   kfd_set_device(edi = dev_idx) -> eax (prev dev_idx, or -1 if invalid)
;   kfd_get_device() -> eax (cur_dev_idx)
;   kfd_get_num_devices() -> eax (n_devs)
;   kfd_get_node_info(edi = dev_idx, rsi = *node, rdx = *gpu_id, rcx = *minor, r8 = *loc_id) -> eax (0 / -1)
;   kfd_alloc(rdi = size, rsi = flags) -> rax = va (0 fail), rdx = handle (on active dev)
;   kfd_alloc_shared(rdi = size, rsi = flags) -> rax = va (0 fail), rdx = handle (mapped to ALL devs)
;   kfd_enqueue(rdi = desc_va, rsi = kernarg_va, edx = grid_x, ecx = block_x, r8d = lds_bytes, r9d = barrier) -> rax
;   kfd_enqueue_pgm(rdi = KFD_PGM_*, rsi .. r9d) -> rax
;   kfd_kick() -> void
;   kfd_sync() -> rax (0 ok, -1 timeout/batch_err)
;   kfd_dispatch(rdi = desc_va, rsi = kernarg_va, edx = grid_x, ecx = block_x, r8d = lds_bytes) -> rax
;   kfd_hdp_flush() -> void (preserves all registers)
;   kfd_pgm_cache_reset() -> void (preserves all registers)
;   kfd_cache_flush() -> rax
;   kfd_cache_flush_next() -> rax (0)
;   kfd_drain() -> rax
;   kfd_batch_reset() -> rax
;   kfd_get_device_info(rdi = *fd_kfd, rsi = *gpu_id) -> void
;   kfd_fini() -> void (tears down ALL initialized GPUs)
;   kfd_print_str(rdi = zstr) -> void
;   kfd_print_hex64(rdi = val) -> void
;   kfd_hdp_ptr (qword), kfd_large_bar (dword) (mirrored for active dev)
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

%ifndef KFD_RING_SIZE
%define KFD_RING_SIZE       0x80000             ; 512 KiB = 131,072 dwords
%endif
%define KFD_RING_DWORDS     (KFD_RING_SIZE / 4)
%define KFD_RING_MASK_DW    (KFD_RING_DWORDS - 1)
%define KFD_RING_CHUNK      64
%define KFD_RING_RESERVE    (2 * KFD_RING_CHUNK)
%define KFD_CWSR_SIZE       0x1d47000
%define KFD_CTL_STACK_SZ    0x7000
%define KFD_CWSR_DEBUG_PAD  0x10000
%define KFD_HDP_VA_OFF      0x02200000
%define KFD_USER_VA_OFF     0x02400000

%define KFD_MAX_DEVS        2
%define KFD_MAX_CANDS       16
%define KFD_MAX_BUFS        8192
%define KFD_DEV0_BASE       0x0000001000000000
%define KFD_DEV_STRIDE      0x0000001000000000  ; 64 GiB per device private VA aperture
%define KFD_SHARED_BASE     0x0000003000000000  ; gpuvm_base + 128 GiB
%define KFD_SHARED_LIMIT    0x0000008000000000  ; 320 GiB shared aperture

%define KFD_MEM_USERPTR     0x00000004          ; KFD_IOC_ALLOC_MEM_FLAGS_USERPTR (1 << 2)
%define MAP_PRIVATE         0x02
%define MAP_ANONYMOUS       0x20

; DRM render node ioctls for kfd_fence_render_vm
%define DRM_IOCTL_GEM_CLOSE         0x40086409
%define DRM_IOCTL_SYNCOBJ_CREATE    0xc00864bf
%define DRM_IOCTL_SYNCOBJ_DESTROY   0xc00864c0
%define DRM_IOCTL_SYNCOBJ_WAIT      0xc02864c3
%define DRM_IOCTL_AMDGPU_GEM_CREATE 0xc0206440
%define DRM_IOCTL_AMDGPU_GEM_VA     0x40406448
%define AMDGPU_GEM_DOMAIN_GTT       0x2
%define AMDGPU_VA_OP_MAP            1
%define AMDGPU_VA_OP_UNMAP          2
%define AMDGPU_VM_PAGE_READABLE     0x2
%define EINTR                       4
%define EINVAL                      22
%define KFD_VM_FENCE_TIMEOUT_S      15

; ----------------------------------------------------------------------------
; Per-device state struct (exact 256 bytes = 1 << 8)
; ----------------------------------------------------------------------------
absolute 0
KfdDev:
    .fd_drm:         resd 1     ; +0x00
    .gpu_id:         resd 1     ; +0x04
    .kfd_node_id:    resd 1     ; +0x08
    .drm_minor:      resd 1     ; +0x0C
    .queue_id:       resd 1     ; +0x10
    .queue_created:  resd 1     ; +0x14
    .kfd_large_bar:  resd 1     ; +0x18
    .ring_stalled:   resd 1     ; +0x1C
    .batch_err:      resd 1     ; +0x20
    .flush_next:     resd 1     ; +0x24
    .queued_disps:   resd 1     ; +0x28
    .last_lds_bytes: resd 1     ; +0x2C
    .last_block_x:   resd 1     ; +0x30
    .location_id:    resd 1     ; +0x34
    .cwsr_size:      resd 1     ; +0x38
    .ctl_stack_size: resd 1     ; +0x3C

    .gpuvm_base:     resq 1     ; +0x40
    .va_cursor:      resq 1     ; +0x48
    .va_ring:        resq 1     ; +0x50
    .va_eop:         resq 1     ; +0x58
    .va_ptrs:        resq 1     ; +0x60
    .va_sig:         resq 1     ; +0x68
    .va_cwsr:        resq 1     ; +0x70
    .doorbell_ptr:   resq 1     ; +0x78
    .doorbell_map:   resq 1     ; +0x80
    .wptr_val:       resq 1     ; +0x88
    .ring_floor:     resq 1     ; +0x90
    .fence_wptr:     resq 1     ; +0x98
    .fence_seq:      resq 1     ; +0xA0
    .last_desc_va:   resq 1     ; +0xA8
    .kfd_hdp_ptr:    resq 1     ; +0xB0
    .va_hdp:         resq 1     ; +0xB8

    .h_ring:         resq 1     ; +0xC0
    .h_eop:          resq 1     ; +0xC8
    .h_ptrs:         resq 1     ; +0xD0
    .h_sig:          resq 1     ; +0xD8
    .h_cwsr:         resq 1     ; +0xE0
    .h_hdp:          resq 1     ; +0xE8
    .vram_size:      resq 1     ; +0xF0
    .va_limit:       resq 1     ; +0xF8
KfdDev_size equ $ - KfdDev

%if KfdDev_size != 256
%error "kfd_mgpu2.asm: KfdDev_size must be 256 bytes"
%endif

; Candidate topology record (24 bytes)
absolute 0
CandRec:
    .node_id:        resd 1     ; +0x00
    .gpu_id:         resd 1     ; +0x04
    .drm_minor:      resd 1     ; +0x08
    .location_id:    resd 1     ; +0x0C
    .cwsr_size:      resd 1     ; +0x10
    .ctl_stack_size: resd 1     ; +0x14
CandRec_size equ $ - CandRec

; Tracked allocation record for clean kfd_fini() teardown (48 bytes)
; First 24 bytes match struct kfd_ioctl_map_memory_to_gpu_args / unmap_memory_from_gpu_args!
absolute 0
BufRec:
    .handle:         resq 1     ; +0x00
    .ids_ptr:        resq 1     ; +0x08
    .n_devs:         resd 1     ; +0x10
    .n_success:      resd 1     ; +0x14
    .cpu_va:         resq 1     ; +0x18
    .size:           resq 1     ; +0x20
    .flags:          resd 1     ; +0x28
    ._pad:           resd 1     ; +0x2C
BufRec_size equ $ - BufRec

section .rodata
p_kfd:              db '/dev/kfd',0
p_environ:          db '/proc/self/environ',0
p_kfd_nodes_pfx:    db '/sys/class/kfd/kfd/topology/nodes/',0
p_suf_props:        db '/properties',0
p_suf_gpu_id:       db '/gpu_id',0
p_suf_membank:      db '/mem_banks/0/properties',0
p_render_pfx:       db '/dev/dri/renderD',0
k_env_kfd_nodes:    db 'PLASM_KFD_NODES=',0
k_env_kfd_node:     db 'PLASM_KFD_NODE=',0
k_env_render_node:  db 'PLASM_RENDER_NODE=',0
k_prop_gfx_ver:     db 'gfx_target_version ',0
k_prop_drm_minor:   db 'drm_render_minor ',0
k_prop_loc_id:      db 'location_id ',0
k_prop_cwsr:        db 'cwsr_size ',0
k_prop_ctl:         db 'ctl_stack_size ',0
k_prop_heap_type:   db 'heap_type ',0
k_prop_vram_sz:     db 'size_in_bytes ',0

section .data
align 16
fd_kfd:             dd -1
; KFD binds the process VM to the DRM file struct until process exit
; (kfd_chardev.c: kfd_ioctl_acquire_vm). Retain close-on-exec render fds
; indexed by gpu_id so kfd_fini() + kfd_init()/kfd_mgpu2_init() re-init works.
cached_drm_gid:     dd 0, 0
cached_drm_fd:      dd -1, -1

section .bss
align 64
devs:               resb KFD_MAX_DEVS * KfdDev_size
gpu_ids:            resd KFD_MAX_DEVS
n_devs:             resd 1
cur_dev_idx:        resd 1
cur_dev_ptr:        resq 1
shared_va_cursor:   resq 1
kfd_hdp_ptr:        resq 1
kfd_large_bar:      resd 1
buf_count:          resd 1

align 16
cands:              resb KFD_MAX_CANDS * CandRec_size
bufs:               resb KFD_MAX_BUFS * BufRec_size
sysfs_buf:          resb 64
ioc_buf:            resb 128
hex_buf:            resb 32
path_buf:           resb 128
render_path_buf:    resb 128
props_buf:          resb 4096
env_buf:            resb 16384

section .text
global kfd_init
global kfd_mgpu2_init
global kfd_set_device
global kfd_get_device
global kfd_get_num_devices
global kfd_get_node_info
global kfd_alloc
global kfd_alloc_shared
global kfd_dispatch
global kfd_enqueue
global kfd_enqueue_pgm
global kfd_kick
global kfd_sync
global kfd_fini
global kfd_get_device_info
global kfd_print_str
global kfd_print_hex64
global kfd_hdp_flush
global kfd_pgm_cache_reset
global kfd_cache_flush
global kfd_cache_flush_next
global kfd_drain
global kfd_batch_reset
global kfd_hdp_ptr
global kfd_large_bar

; ----------------------------------------------------------------------------
; Minimal zero-libc print & string helpers
; ----------------------------------------------------------------------------
kfd_print_str:
    push rdi
    xor edx,edx
.len:
    cmp byte [rdi+rdx],0
    je .go
    inc edx
    jmp .len
.go:
    mov rsi,rdi
    mov edi,1
    mov eax,SYS_write
    syscall
    pop rdi
    ret

kfd_print_hex64:
    lea rsi,[hex_buf]
    mov ecx,16
.lp:
    rol rdi,4
    mov eax,edi
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .st
    add al,('a' - '0' - 10)
.st:
    mov [rsi],al
    inc rsi
    dec ecx
    jnz .lp
    mov byte [rsi],0
    lea rdi,[hex_buf]
    jmp kfd_print_str

; parse_u64(rdi = ascii) -> rax (value), rdi updated past digits
parse_u64:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul rax,rax,10
    add rax,rcx
    inc rdi
    jmp .lp
.done:
    ret

; parse_u32(rdi = ascii) -> eax, rdi updated past digits
parse_u32:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul eax,eax,10
    add eax,ecx
    inc rdi
    jmp .lp
.done:
    ret

; kfd_read_file(rdi = path, rsi = dst, edx = max_len) -> rax (bytes read, <0 on open err)
kfd_read_file:
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi
    mov r14d,edx
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .err
    mov r12,rax
    xor r15d,r15d
.rd_lp:
    mov edx,r14d
    sub edx,r15d
    jle .rd_done
    mov rdi,r12
    lea rsi,[r13 + r15]
    mov eax,SYS_read
    syscall
    cmp rax,-EINTR
    je .rd_lp
    test rax,rax
    jle .rd_done
    add r15,rax
    jmp .rd_lp
.rd_done:
    mov byte [r13 + r15],0
    mov rdi,r12
    mov eax,SYS_close
    syscall
    mov rax,r15
    jmp .out
.err:
    mov rax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; kfd_copy_str(rdi = dst, rsi = src) -> rax (ptr to NUL terminator in dst)
kfd_copy_str:
.lp:
    mov al,[rsi]
    mov [rdi],al
    test al,al
    jz .done
    inc rdi
    inc rsi
    jmp .lp
.done:
    mov rax,rdi
    ret

; kfd_fmt_u32(rdi = dst, esi = val) -> rax (ptr to NUL terminator in dst)
kfd_fmt_u32:
    mov eax,esi
    xor ecx,ecx
    mov r8d,10
.dig:
    xor edx,edx
    div r8d
    add dl,'0'
    push rdx
    inc ecx
    test eax,eax
    jnz .dig
.out:
    pop rdx
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .out
    mov byte [rdi],0
    mov rax,rdi
    ret

; kfd_find_env(rdi = buf, rsi = buf_len, rdx = key_with_eq) -> rax (ptr to val or 0)
kfd_find_env:
    lea r8,[rdi + rsi]
.entry:
    cmp rdi,r8
    jae .not_found
    cmp byte [rdi],0
    je .skip_nul
    mov r9,rdi
    mov r10,rdx
.cmp:
    mov al,[r10]
    test al,al
    jz .matched
    cmp r9,r8
    jae .not_found
    cmp [r9],al
    jne .next_entry
    inc r9
    inc r10
    jmp .cmp
.matched:
    cmp r9,r8
    jae .not_found
    cmp byte [r9],0
    je .not_found
    mov rax,r9
    ret
.next_entry:
    cmp rdi,r8
    jae .not_found
    cmp byte [rdi],0
    je .skip_nul
    inc rdi
    jmp .next_entry
.skip_nul:
    inc rdi
    jmp .entry
.not_found:
    xor eax,eax
    ret

; kfd_parse_prop_u64(rdi = props_buf, rsi = key_with_space) -> rax (u64 value or -1)
kfd_parse_prop_u64:
.line:
    cmp byte [rdi],0
    je .not_found
    mov r9,rdi
    mov r10,rsi
.cmp:
    mov al,[r10]
    test al,al
    jz .matched
    cmp [r9],al
    jne .next_line
    inc r9
    inc r10
    jmp .cmp
.matched:
    mov rdi,r9
    call parse_u64
    ret
.next_line:
    mov al,[rdi]
    test al,al
    jz .not_found
    inc rdi
    cmp al,10
    jne .next_line
    jmp .line
.not_found:
    mov rax,-1
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_probe_node(edi = node_id, rsi = CandRec* out) -> eax (1 ok, 0 skip)
; Checks that node has gpu_id > 0, drm_render_minor >= 128, gfx_target_version == 120001.
; ----------------------------------------------------------------------------
kfd_probe_node:
    push rbx
    push r12
    push r13
    mov r12d,edi                ; node_id
    mov r13,rsi                 ; CandRec*

    ; Read .../nodes/<N>/gpu_id
    lea rdi,[path_buf]
    lea rsi,[p_kfd_nodes_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,r12d
    call kfd_fmt_u32
    mov rdi,rax
    lea rsi,[p_suf_gpu_id]
    call kfd_copy_str

    lea rdi,[path_buf]
    lea rsi,[sysfs_buf]
    mov edx,63
    call kfd_read_file
    test rax,rax
    jle .skip
    lea rdi,[sysfs_buf]
    call parse_u32
    test eax,eax
    jz .skip
    mov ebx,eax                 ; gpu_id

    ; Read .../nodes/<N>/properties
    lea rdi,[path_buf]
    lea rsi,[p_kfd_nodes_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,r12d
    call kfd_fmt_u32
    mov rdi,rax
    lea rsi,[p_suf_props]
    call kfd_copy_str

    lea rdi,[path_buf]
    lea rsi,[props_buf]
    mov edx,4095
    call kfd_read_file
    test rax,rax
    jle .skip

    ; Require gfx_target_version == 120001
    lea rdi,[props_buf]
    lea rsi,[k_prop_gfx_ver]
    call kfd_parse_prop_u64
    cmp rax,120001
    jne .skip

    ; Require drm_render_minor >= 128
    lea rdi,[props_buf]
    lea rsi,[k_prop_drm_minor]
    call kfd_parse_prop_u64
    cmp rax,128
    jl .skip
    mov [r13 + CandRec.drm_minor],eax

    mov [r13 + CandRec.node_id],r12d
    mov [r13 + CandRec.gpu_id],ebx

    ; Optional location_id (default 0)
    lea rdi,[props_buf]
    lea rsi,[k_prop_loc_id]
    call kfd_parse_prop_u64
    test rax,rax
    jns .loc_ok
    xor eax,eax
.loc_ok:
    mov [r13 + CandRec.location_id],eax

    ; Optional cwsr_size (default KFD_CWSR_SIZE)
    lea rdi,[props_buf]
    lea rsi,[k_prop_cwsr]
    call kfd_parse_prop_u64
    cmp rax,0
    jg .cwsr_ok
    mov eax,KFD_CWSR_SIZE
.cwsr_ok:
    mov [r13 + CandRec.cwsr_size],eax

    ; Optional ctl_stack_size (default KFD_CTL_STACK_SZ)
    lea rdi,[props_buf]
    lea rsi,[k_prop_ctl]
    call kfd_parse_prop_u64
    cmp rax,0
    jg .ctl_ok
    mov eax,KFD_CTL_STACK_SZ
.ctl_ok:
    mov [r13 + CandRec.ctl_stack_size],eax

    mov eax,1
    jmp .done
.skip:
    xor eax,eax
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_probe_bar_dev(rbp = KfdDev*) -> sets kfd_large_bar and vram_size
; ----------------------------------------------------------------------------
kfd_probe_bar_dev:
    mov dword [rbp + KfdDev.kfd_large_bar],0
    mov qword [rbp + KfdDev.vram_size],0
    lea rdi,[path_buf]
    lea rsi,[p_kfd_nodes_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,[rbp + KfdDev.kfd_node_id]
    call kfd_fmt_u32
    mov rdi,rax
    lea rsi,[p_suf_membank]
    call kfd_copy_str
    lea rdi,[path_buf]
    lea rsi,[props_buf]
    mov edx,4095
    call kfd_read_file
    test rax,rax
    jle .r
    lea rdi,[props_buf]
    lea rsi,[k_prop_vram_sz]
    call kfd_parse_prop_u64
    test rax,rax
    js .chk_heap
    mov [rbp + KfdDev.vram_size],rax
.chk_heap:
    lea rdi,[props_buf]
    lea rsi,[k_prop_heap_type]
    call kfd_parse_prop_u64
    cmp rax,KFD_HEAP_FB_PUBLIC
    jne .r
    mov dword [rbp + KfdDev.kfd_large_bar],1
.r:
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_drm_ioctl_dev(rbp = KfdDev*, esi = request, rdx = arg) -> rax
; ----------------------------------------------------------------------------
kfd_drm_ioctl_dev:
    mov edi,[rbp + KfdDev.fd_drm]
.again:
    mov eax,SYS_ioctl
    syscall
    cmp rax,-EINTR
    je .again
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_fence_render_vm_dev(rbp = KfdDev*) -> rax (0 ok, <0 errno)
; Wait for SDMA page-table clears queued by opening fd_drm before ACQUIRE_VM
; (critical on Linux 6.16..7.3 large-BAR amdgpu).
; ----------------------------------------------------------------------------
kfd_fence_render_vm_dev:
    push rbx
    push r12
    sub rsp,24                  ; [rsp+0] = ts_now (16B)

    lea rbx,[ioc_buf]
    mov rdi,rbx
    xor eax,eax
    mov ecx,16
    rep stosq

    mov edi,CLOCK_MONOTONIC
    lea rsi,[rsp]
    mov eax,SYS_clock_gettime
    syscall
    mov r12,rax
    test rax,rax
    js .out
    mov rax,[rsp]
    add rax,KFD_VM_FENCE_TIMEOUT_S
    imul rax,rax,1000000000
    add rax,[rsp+8]
    mov [rbx+72],rax            ; syncobj_wait.timeout_nsec

    mov esi,DRM_IOCTL_SYNCOBJ_CREATE
    lea rdx,[rbx+48]
    call kfd_drm_ioctl_dev
    mov r12,rax
    test rax,rax
    js .out

    mov qword [rbx+0],4096      ; gem_create.in.bo_size
    mov qword [rbx+8],4096      ; gem_create.in.alignment
    mov qword [rbx+16],AMDGPU_GEM_DOMAIN_GTT
    mov esi,DRM_IOCTL_AMDGPU_GEM_CREATE
    mov rdx,rbx
    call kfd_drm_ioctl_dev
    mov r12,rax
    test rax,rax
    js .destroy_syncobj

    mov dword [rbx+8],AMDGPU_VA_OP_MAP
    mov dword [rbx+12],AMDGPU_VM_PAGE_READABLE
    mov rax,[rbp + KfdDev.gpuvm_base]
    mov [rbx+16],rax            ; gem_va.va_address (free until KFD maps ring)
    mov qword [rbx+24],0
    mov qword [rbx+32],4096
    lea rax,[rbx+48]
    mov [rbx+64],rax
    mov dword [rbx+80],1
.update:
    mov esi,DRM_IOCTL_AMDGPU_GEM_VA
    mov rdx,rbx
    call kfd_drm_ioctl_dev
    mov r12,rax
    test rax,rax
    js .close_bo
    mov esi,DRM_IOCTL_SYNCOBJ_WAIT
    lea rdx,[rbx+64]
    call kfd_drm_ioctl_dev
    mov r12,rax
    cmp rax,-EINVAL
    je .updated
    test rax,rax
    js .close_bo
.updated:
    xor r12d,r12d
    inc dword [rbx+8]
    cmp dword [rbx+8],AMDGPU_VA_OP_UNMAP
    jbe .update

.close_bo:
    mov esi,DRM_IOCTL_GEM_CLOSE
    mov rdx,rbx
    call kfd_drm_ioctl_dev
    test r12,r12
    cmovns r12,rax
.destroy_syncobj:
    mov esi,DRM_IOCTL_SYNCOBJ_DESTROY
    lea rdx,[rbx+48]
    call kfd_drm_ioctl_dev
    test r12,r12
    cmovns r12,rax
.out:
    mov rax,r12
    add rsp,24
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_alloc_at_dev(rbp = owner KfdDev*, rdi = va, rsi = size,
;                            edx = flags, rcx = &handle, r8d = do_mmap,
;                            r9d = n_map_devs [1 = owner only, >1 = gpu_ids[0..r9d-1]])
; Supports normal VRAM/GTT AND KFD_MEM_USERPTR on both single-GPU and shared!
; Records successful allocations in bufs[] for clean kfd_fini() teardown.
; Returns rax = 0 on success, <0 on error.
; ----------------------------------------------------------------------------
kfd_alloc_at_dev:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,24                  ; [rsp+0] = n_map_devs, [rsp+8] = cpu_va_mapped (0 or va)

    mov r12,rdi                 ; va
    mov r13,rsi                 ; size
    mov r14d,edx                ; flags
    mov r15,rcx                 ; &handle
    mov ebx,r8d                 ; do_mmap_cpu
    mov [rsp+0],r9d             ; n_map_devs
    mov qword [rsp+8],0         ; cpu_va_mapped = 0

    ; Zero ioc_buf
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq

    ; USERPTR path: back VA with anonymous RAM, register with KFD, map to 1 or N GPUs
    test r14d,KFD_MEM_USERPTR
    jz .alloc_normal

    mov rdi,r12
    mov rsi,r13
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED
    mov r8,-1
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    cmp rax,r12
    jne .mmap_err
    mov [rsp+8],r12             ; cpu_va_mapped = va

    lea rdx,[ioc_buf]
    mov [rdx+0],r12             ; va_addr
    mov [rdx+8],r13             ; size
    mov [rdx+24],r12            ; mmap_offset = cpu_va for USERPTR
    mov eax,[rbp + KfdDev.gpu_id]
    mov [rdx+32],eax            ; gpu_id
    mov [rdx+36],r14d           ; flags

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    jns .userptr_allocated

    ; Roll back anonymous mapping on KFD alloc failure
    push rax
    mov rdi,r12
    mov rsi,r13
    mov eax,SYS_munmap
    syscall
    pop rax
    jmp .err

.userptr_allocated:
    lea rdx,[ioc_buf]
    mov rax,[rdx+16]
    mov [r15],rax               ; *out_handle = handle
    jmp .map_gpu

.alloc_normal:
    lea rdx,[ioc_buf]
    mov [rdx+0],r12             ; va_addr
    mov [rdx+8],r13             ; size
    mov eax,[rbp + KfdDev.gpu_id]
    mov [rdx+32],eax            ; gpu_id
    mov [rdx+36],r14d           ; flags

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .err

    lea rdx,[ioc_buf]
    mov rax,[rdx+16]
    mov [r15],rax               ; *out_handle = handle
    mov r9,[rdx+24]             ; mmap_offset

    test ebx,ebx
    jz .map_gpu
    mov rdi,r12
    mov rsi,r13
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED | MAP_FIXED
    mov r8d,[rbp + KfdDev.fd_drm]
    mov eax,SYS_mmap
    syscall
    cmp rax,r12
    jne .rollback_free_normal
    mov [rsp+8],r12             ; cpu_va_mapped = va

.map_gpu:
    lea rdx,[ioc_buf]
    mov rax,[r15]
    mov [rdx+0],rax             ; handle
    mov ecx,[rsp+0]             ; n_map_devs
    lea rax,[rbp + KfdDev.gpu_id]
    lea r8,[gpu_ids]
    cmp ecx,1
    cmova rax,r8                ; >1 -> map to gpu_ids[0..n_map_devs-1]
    mov [rdx+8],rax             ; device_ids_array_ptr
    mov [rdx+16],ecx            ; n_devices
    mov dword [rdx+20],0        ; n_success
.map_retry:
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_MAP_MEMORY_TO_GPU
    lea rdx,[ioc_buf]
    mov eax,SYS_ioctl
    syscall
    cmp rax,-EINTR
    je .map_retry
    test rax,rax
    js .rollback_map
    mov ecx,[rsp+0]
    cmp [ioc_buf+20],ecx
    jne .rollback_map_partial

    ; Record in bufs[] for clean kfd_fini() teardown (if room)
    mov eax,[buf_count]
    cmp eax,KFD_MAX_BUFS
    jae .ok
    inc dword [buf_count]
    imul eax,eax,BufRec_size
    lea rdi,[bufs]
    add rdi,rax
    mov rax,[r15]
    mov [rdi + BufRec.handle],rax
    mov rax,[ioc_buf+8]
    mov [rdi + BufRec.ids_ptr],rax
    mov ecx,[rsp+0]
    mov [rdi + BufRec.n_devs],ecx
    mov dword [rdi + BufRec.n_success],0
    mov rax,[rsp+8]
    mov [rdi + BufRec.cpu_va],rax
    mov [rdi + BufRec.size],r13
    mov [rdi + BufRec.flags],r14d

.ok:
    xor eax,eax
    jmp .done

.rollback_map_partial:
    mov rax,-5                  ; EIO / partial map
.rollback_map:
    push rax
    mov ecx,[ioc_buf+20]        ; n_success mapped so far
    test ecx,ecx
    jz .rb_unmap_done
    mov [ioc_buf+16],ecx
    mov dword [ioc_buf+20],0
.rb_unmap_retry:
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU
    lea rdx,[ioc_buf]
    mov eax,SYS_ioctl
    syscall
    cmp rax,-EINTR
    je .rb_unmap_retry
.rb_unmap_done:
    test r14d,KFD_MEM_USERPTR
    jnz .rb_userptr_free
    mov rdi,[rsp+16]            ; cpu_va_mapped (shifted +8 by push rax)
    test rdi,rdi
    jz .rb_kfd_free
    mov rsi,r13
    mov eax,SYS_munmap
    syscall
.rb_kfd_free:
    lea rdx,[ioc_buf]
    mov rax,[r15]
    mov [rdx+0],rax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_FREE_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    pop rax
    jmp .err

.rb_userptr_free:
    lea rdx,[ioc_buf]
    mov rax,[r15]
    mov [rdx+0],rax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_FREE_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    mov rdi,[rsp+16]            ; cpu_va_mapped
    test rdi,rdi
    jz .rb_up_done
    mov rsi,r13
    mov eax,SYS_munmap
    syscall
.rb_up_done:
    pop rax
    jmp .err

.rollback_free_normal:
    lea rdx,[ioc_buf]
    mov rax,[r15]
    mov [rdx+0],rax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_FREE_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
.mmap_err:
    mov rax,-12
.err:
.done:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_map_hdp_dev(rbp = KfdDev*) -> maps MMIO remap page for HDP flush
; ----------------------------------------------------------------------------
kfd_map_hdp_dev:
    mov qword [rbp + KfdDev.kfd_hdp_ptr],0
    mov qword [rbp + KfdDev.h_hdp],0
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq
    lea rdx,[ioc_buf]
    mov rax,[rbp + KfdDev.va_hdp]
    mov [rdx+0],rax
    mov qword [rdx+8],4096
    mov eax,[rbp + KfdDev.gpu_id]
    mov [rdx+32],eax
    mov dword [rdx+36],KFD_MEM_MMIO_REMAP | KFD_MEM_WRITABLE | KFD_MEM_COHERENT
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .none
    mov rax,[ioc_buf+16]
    mov [rbp + KfdDev.h_hdp],rax
    mov r9,[ioc_buf+24]
    xor edi,edi
    mov esi,4096
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED
    mov r8d,[fd_kfd]
    mov eax,SYS_mmap
    syscall
    cmp rax,-4096
    ja .none
    mov [rbp + KfdDev.kfd_hdp_ptr],rax
.none:
    ret

; ----------------------------------------------------------------------------
; kfd_init() -> rax (0 on success, <0 negative stage code on error)
; Single-GPU ABI-compatible entry point: initializes 1 GPU via kfd_mgpu2_init(1).
; ----------------------------------------------------------------------------
kfd_init:
    sub rsp,8
    mov edi,1
    call kfd_mgpu2_init
    add rsp,8
    test rax,rax
    js .err
    xor eax,eax
.err:
    ret

; ----------------------------------------------------------------------------
; kfd_mgpu2_init(edi = want_gpus [1 or 2]) -> eax (n_devs initialized, or <0 err)
; Initializes 1 or 2 gfx1201 GPUs, sets active device to 0, returns n_devs.
; ----------------------------------------------------------------------------
kfd_mgpu2_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    ; Stack locals:
    ;   [rsp+0]  qword env_len
    ;   [rsp+8]  dword want_gpus
    ;   [rsp+12] dword cand_count
    ;   [rsp+16] dword actual_n
    ;   [rsp+20] dword dev_idx

    ; Validate want_gpus in [1..KFD_MAX_DEVS] and not already initialized
    cmp dword [n_devs],0
    jne .e1
    cmp edi,1
    jb .e1
    cmp edi,KFD_MAX_DEVS
    ja .e1
    mov [rsp+8],edi
    mov dword [rsp+12],0

    ; Zero devs[] and set fd_drm = -1 so rollback in kfd_fini is always safe
    lea rdi,[devs]
    xor eax,eax
    mov ecx,(KFD_MAX_DEVS * KfdDev_size) / 8
    rep stosq
    mov dword [devs + KfdDev.fd_drm],-1
    mov dword [devs + KfdDev_size + KfdDev.fd_drm],-1
    mov dword [buf_count],0

    ; 1. Read /proc/self/environ
    lea rdi,[p_environ]
    lea rsi,[env_buf]
    mov edx,16383
    call kfd_read_file
    test rax,rax
    jns .env_ok
    xor eax,eax
.env_ok:
    mov [rsp+0],rax

    ; 1a. Check PLASM_KFD_NODES=a,b override
    lea rdi,[env_buf]
    mov rsi,[rsp+0]
    lea rdx,[k_env_kfd_nodes]
    call kfd_find_env
    test rax,rax
    jz .chk_single_node_env

    mov r12,rax                 ; cursor in PLASM_KFD_NODES string
    xor r13d,r13d               ; cand_count
.parse_nodes_lp:
    cmp r13d,[rsp+8]            ; reached want_gpus?
    jae .cands_ready
    movzx eax,byte [r12]
    sub eax,'0'
    cmp eax,9
    ja .e1                      ; malformed list
    mov rdi,r12
    call parse_u32
    mov r12,rdi                 ; advanced past digits
    mov edi,eax                 ; node_id
    imul eax,r13d,CandRec_size
    lea rsi,[cands]
    add rsi,rax
    call kfd_probe_node
    test eax,eax
    jz .e1                      ; specified node not valid gfx1201
    ; Check duplicate gpu_id
    test r13d,r13d
    jz .node_added
    mov eax,[cands + CandRec.gpu_id]
    cmp eax,[cands + CandRec_size + CandRec.gpu_id]
    je .e1
.node_added:
    inc r13d
    mov al,[r12]
    test al,al
    jz .cands_ready
    cmp al,','
    jne .e1
    inc r12
    jmp .parse_nodes_lp

.chk_single_node_env:
    ; 1b. Check PLASM_KFD_NODE=N override (when want_gpus == 1)
    cmp dword [rsp+8],1
    jne .auto_scan
    lea rdi,[env_buf]
    mov rsi,[rsp+0]
    lea rdx,[k_env_kfd_node]
    call kfd_find_env
    test rax,rax
    jz .auto_scan
    mov rdi,rax
    call parse_u32
    mov edi,eax
    lea rsi,[cands]
    call kfd_probe_node
    test eax,eax
    jz .e1
    mov r13d,1
    jmp .cands_ready

.auto_scan:
    ; 1c. Scan /sys/class/kfd/kfd/topology/nodes/0..31 for gfx1201 nodes
    xor r12d,r12d               ; node = 0
    xor r13d,r13d               ; cand_count = 0
.scan_lp:
    cmp r12d,32
    jae .sort_cands
    cmp r13d,KFD_MAX_CANDS
    jae .sort_cands
    mov edi,r12d
    imul eax,r13d,CandRec_size
    lea rsi,[cands]
    add rsi,rax
    call kfd_probe_node
    add r13d,eax
    inc r12d
    jmp .scan_lp

.sort_cands:
    ; Sort cands[0..r13d-1] DESCENDING by location_id (tie-break: descending node_id)
    ; On tea-rack-wg: Node 2 (location_id 2816 = 0b:00.0 Gen4 x8) -> dev 0
    ;                 Node 1 (location_id 1536 = 06:00.0 Gen3 x4) -> dev 1
    cmp r13d,2
    jb .cands_ready
    xor ebx,ebx                 ; i = 0
.sort_i:
    lea eax,[ebx+1]
    cmp eax,r13d
    jae .cands_ready
    mov r14d,eax                ; j = i + 1
.sort_j:
    cmp r14d,r13d
    jae .sort_i_next
    imul eax,ebx,CandRec_size
    lea rsi,[cands]
    add rsi,rax                 ; &cands[i]
    imul eax,r14d,CandRec_size
    lea rdi,[cands]
    add rdi,rax                 ; &cands[j]
    mov ecx,[rdi + CandRec.location_id]
    cmp ecx,[rsi + CandRec.location_id]
    jb .no_swap
    ja .do_swap
    mov ecx,[rdi + CandRec.node_id]
    cmp ecx,[rsi + CandRec.node_id]
    jbe .no_swap
.do_swap:
    ; Swap 24-byte CandRec (3 qwords)
    mov rax,[rsi+0]
    xchg rax,[rdi+0]
    mov [rsi+0],rax
    mov rax,[rsi+8]
    xchg rax,[rdi+8]
    mov [rsi+8],rax
    mov rax,[rsi+16]
    xchg rax,[rdi+16]
    mov [rsi+16],rax
.no_swap:
    inc r14d
    jmp .sort_j
.sort_i_next:
    inc ebx
    jmp .sort_i

.cands_ready:
    test r13d,r13d
    jz .e1
    mov eax,[rsp+8]             ; want_gpus
    cmp r13d,eax
    cmovb eax,r13d              ; actual_n = min(want_gpus, cand_count)
    mov [rsp+16],eax

    ; Populate devs[0..actual_n-1] topology metadata & gpu_ids[]
    xor ecx,ecx
.pop_lp:
    cmp ecx,[rsp+16]
    jae .open_kfd
    imul eax,ecx,CandRec_size
    lea rsi,[cands]
    add rsi,rax
    mov edx,ecx
    shl rdx,8
    lea rdi,[devs]
    add rdi,rdx
    mov eax,[rsi + CandRec.node_id]
    mov [rdi + KfdDev.kfd_node_id],eax
    mov eax,[rsi + CandRec.gpu_id]
    mov [rdi + KfdDev.gpu_id],eax
    lea r8,[gpu_ids]
    mov [r8 + rcx*4],eax
    mov eax,[rsi + CandRec.drm_minor]
    mov [rdi + KfdDev.drm_minor],eax
    mov eax,[rsi + CandRec.location_id]
    mov [rdi + KfdDev.location_id],eax
    mov eax,[rsi + CandRec.cwsr_size]
    mov [rdi + KfdDev.cwsr_size],eax
    mov eax,[rsi + CandRec.ctl_stack_size]
    mov [rdi + KfdDev.ctl_stack_size],eax
    inc ecx
    jmp .pop_lp

.open_kfd:
    ; 2. Open ONE /dev/kfd fd shared by all GPUs in this process
    mov edi,AT_FDCWD
    lea rsi,[p_kfd]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e2
    mov [fd_kfd],eax

    ; Initialize shared GTT/USERPTR VA cursor
    mov rax,KFD_SHARED_BASE
    mov [shared_va_cursor],rax

    ; 3. Bring up each GPU d = 0 .. actual_n-1
    mov dword [rsp+20],0
.dev_init_lp:
    mov r12d,[rsp+20]
    cmp r12d,[rsp+16]
    jae .init_all_ok

    mov rax,r12
    shl rax,8
    lea rbp,[devs]
    add rbp,rax                 ; rbp = &devs[d]

    ; Probe BAR & VRAM size
    call kfd_probe_bar_dev

    ; Compute disjoint per-device GPUVM base BEFORE fence_render_vm
    mov rax,r12
    mov rdx,KFD_DEV_STRIDE
    imul rax,rdx
    mov rdx,KFD_DEV0_BASE
    add rax,rdx
    mov [rbp + KfdDev.gpuvm_base],rax
    mov [rbp + KfdDev.va_ring],rax
    lea rdx,[rax + 0x00100000]
    mov [rbp + KfdDev.va_eop],rdx
    lea rdx,[rax + 0x00200000]
    mov [rbp + KfdDev.va_ptrs],rdx
    lea rdx,[rax + 0x00300000]
    mov [rbp + KfdDev.va_sig],rdx
    lea rdx,[rax + 0x00400000]
    mov [rbp + KfdDev.va_cwsr],rdx
    lea rdx,[rax + KFD_HDP_VA_OFF]
    mov [rbp + KfdDev.va_hdp],rdx
    lea rdx,[rax + KFD_USER_VA_OFF]
    mov [rbp + KfdDev.va_cursor],rdx
    mov rdx,KFD_DEV_STRIDE
    add rdx,rax
    mov [rbp + KfdDev.va_limit],rdx

    ; 3a. Reuse cached render fd if this gpu_id was already acquired in this process
    mov eax,[rbp + KfdDev.gpu_id]
    lea rdx,[cached_drm_gid]
    lea r8,[cached_drm_fd]
    cmp eax,[rdx+0]
    jne .chk_cache1
    mov ecx,[r8+0]
    test ecx,ecx
    js .chk_cache1
    mov [rbp + KfdDev.fd_drm],ecx
    jmp .do_acquire_vm
.chk_cache1:
    cmp eax,[rdx+4]
    jne .need_open_render
    mov ecx,[r8+4]
    test ecx,ecx
    js .need_open_render
    mov [rbp + KfdDev.fd_drm],ecx
    jmp .do_acquire_vm

.need_open_render:
    ; Open /dev/dri/renderD<minor> (honor PLASM_RENDER_NODE when single-GPU)
    cmp dword [rsp+16],1
    jne .fmt_render
    lea rdi,[env_buf]
    mov rsi,[rsp+0]
    lea rdx,[k_env_render_node]
    call kfd_find_env
    test rax,rax
    jnz .open_render
.fmt_render:
    lea rdi,[render_path_buf]
    lea rsi,[p_render_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,[rbp + KfdDev.drm_minor]
    call kfd_fmt_u32
    lea rax,[render_path_buf]
.open_render:
    mov edi,AT_FDCWD
    mov rsi,rax
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .rb_e3
    mov [rbp + KfdDev.fd_drm],eax

    ; 3b. Fence SDMA page-table clears before ACQUIRE_VM
    call kfd_fence_render_vm_dev
    test rax,rax
    js .rb_e5

.do_acquire_vm:
    ; 4. AMDKFD_IOC_ACQUIRE_VM
    lea rdx,[ioc_buf]
    mov eax,[rbp + KfdDev.fd_drm]
    mov [rdx+0],eax
    mov eax,[rbp + KfdDev.gpu_id]
    mov [rdx+4],eax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ACQUIRE_VM
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .rb_e4

    ; Cache (gpu_id, fd_drm) on first successful ACQUIRE_VM for safe re-init
    mov eax,[rbp + KfdDev.gpu_id]
    mov ecx,[rbp + KfdDev.fd_drm]
    lea rdx,[cached_drm_gid]
    lea r8,[cached_drm_fd]
    cmp eax,[rdx+0]
    je .cached_ok
    cmp eax,[rdx+4]
    je .cached_ok
    cmp dword [rdx+0],0
    jne .cache_slot1
    mov [rdx+0],eax
    mov [r8+0],ecx
    jmp .cached_ok
.cache_slot1:
    cmp dword [rdx+4],0
    jne .cached_ok
    mov [rdx+4],eax
    mov [r8+4],ecx
.cached_ok:

    ; 5. Allocate per-device internal BOs (mapped to this device only: r9d = 1)
    ; 5a. PM4 ring (512 KiB, executable coherent GTT)
    mov rdi,[rbp + KfdDev.va_ring]
    mov rsi,KFD_RING_SIZE
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[rbp + KfdDev.h_ring]
    mov r8d,1
    mov r9d,1
    call kfd_alloc_at_dev
    test rax,rax
    js .rb_e6

    ; 5b. 4 KiB EOP buffer in VRAM
    mov rdi,[rbp + KfdDev.va_eop]
    mov rsi,4096
    mov edx,KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_NO_SUBSTITUTE
    lea rcx,[rbp + KfdDev.h_eop]
    xor r8d,r8d
    mov r9d,1
    call kfd_alloc_at_dev
    test rax,rax
    js .rb_e7

    ; 5c. 4 KiB wptr/rptr page
    mov rdi,[rbp + KfdDev.va_ptrs]
    mov rsi,4096
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[rbp + KfdDev.h_ptrs]
    mov r8d,1
    mov r9d,1
    call kfd_alloc_at_dev
    test rax,rax
    js .rb_e8

    ; 5d. 4 KiB completion signal page
    mov rdi,[rbp + KfdDev.va_sig]
    mov rsi,4096
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[rbp + KfdDev.h_sig]
    mov r8d,1
    mov r9d,1
    call kfd_alloc_at_dev
    test rax,rax
    js .rb_e8

    ; 5e. CWSR buffer
    mov eax,[rbp + KfdDev.cwsr_size]
    add eax,KFD_CWSR_DEBUG_PAD + 4095
    and eax,-4096
    mov rdi,[rbp + KfdDev.va_cwsr]
    mov esi,eax
    mov edx,KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT
    lea rcx,[rbp + KfdDev.h_cwsr]
    xor r8d,r8d
    mov r9d,1
    call kfd_alloc_at_dev
    test rax,rax
    js .rb_e9

    ; Zero ring, ptrs, sig pages; initialize queue state
    mov rdi,[rbp + KfdDev.va_ring]
    xor eax,eax
    mov ecx,KFD_RING_SIZE / 8
    rep stosq
    mov rdi,[rbp + KfdDev.va_ptrs]
    mov ecx,4096 / 8
    rep stosq
    mov rdi,[rbp + KfdDev.va_sig]
    mov ecx,4096 / 8
    rep stosq

    mov qword [rbp + KfdDev.wptr_val],0
    mov qword [rbp + KfdDev.ring_floor],0
    mov qword [rbp + KfdDev.fence_wptr],0
    mov qword [rbp + KfdDev.fence_seq],0
    mov dword [rbp + KfdDev.ring_stalled],0
    mov dword [rbp + KfdDev.batch_err],0
    mov dword [rbp + KfdDev.flush_next],1
    mov qword [rbp + KfdDev.last_desc_va],0
    mov dword [rbp + KfdDev.last_lds_bytes],0xFFFFFFFF
    mov dword [rbp + KfdDev.last_block_x],0
    mov dword [rbp + KfdDev.queued_disps],0

    ; 6. Create Direct PM4 compute queue
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq

    lea rdx,[ioc_buf]
    mov rax,[rbp + KfdDev.va_ring]
    mov [rdx+0],rax             ; ring_base_address
    mov rax,[rbp + KfdDev.va_ptrs]
    mov [rdx+8],rax             ; write_pointer_address
    add rax,0x40
    mov [rdx+16],rax            ; read_pointer_address
    mov dword [rdx+32],KFD_RING_SIZE
    mov eax,[rbp + KfdDev.gpu_id]
    mov [rdx+36],eax
    mov dword [rdx+40],KFD_QUEUE_TYPE_COMPUTE
    mov dword [rdx+44],100
    mov dword [rdx+48],7
    mov rax,[rbp + KfdDev.va_eop]
    mov [rdx+56],rax
    mov qword [rdx+64],4096
    mov rax,[rbp + KfdDev.va_cwsr]
    mov [rdx+72],rax
    mov eax,[rbp + KfdDev.cwsr_size]
    mov [rdx+80],eax
    mov eax,[rbp + KfdDev.ctl_stack_size]
    mov [rdx+84],eax

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_CREATE_QUEUE
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .rb_e10

    mov eax,[ioc_buf+52]
    mov [rbp + KfdDev.queue_id],eax
    mov dword [rbp + KfdDev.queue_created],1

    ; 7. Map BAR2 hardware doorbell page
    mov r13,[ioc_buf+24]
    mov r9,r13
    and r9,-4096
    and r13,4095

    xor edi,edi
    mov rsi,8192
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED
    mov r8d,[fd_kfd]
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .rb_e11
    mov [rbp + KfdDev.doorbell_map],rax
    add rax,r13
    mov [rbp + KfdDev.doorbell_ptr],rax

    ; 7b. Map HDP flush page
    call kfd_map_hdp_dev

    ; 8. Emit invariant GFX12 SH compute registers + initial SYS ACQUIRE_MEM
    mov rbx,[rbp + KfdDev.va_ring]
    mov dword [rbx+ 0*4], 0xC0017602
    mov dword [rbx+ 1*4], SH_COMPUTE_PGM_RSRC3
    mov dword [rbx+ 2*4], 0x00000010

    mov dword [rbx+ 3*4], 0xC0017602
    mov dword [rbx+ 4*4], SH_COMPUTE_TMPRING_SIZE
    mov dword [rbx+ 5*4], 0

    mov dword [rbx+ 6*4], 0xC0037602
    mov dword [rbx+ 7*4], SH_COMPUTE_RESTART_X
    mov dword [rbx+ 8*4], 0
    mov dword [rbx+ 9*4], 0
    mov dword [rbx+10*4], 0

    mov dword [rbx+11*4], 0xC0017602
    mov dword [rbx+12*4], SH_COMPUTE_RESOURCE_LIMITS
    mov dword [rbx+13*4], 0

    mov dword [rbx+14*4], 0xC0087602
    mov dword [rbx+15*4], SH_COMPUTE_START_X
    mov dword [rbx+16*4], 0
    mov dword [rbx+17*4], 0
    mov dword [rbx+18*4], 0
    mov dword [rbx+19*4], 0
    mov dword [rbx+20*4], 1
    mov dword [rbx+21*4], 1
    mov dword [rbx+22*4], 0
    mov dword [rbx+23*4], 0

    mov dword [rbx+24*4], PM4_ACQUIRE_MEM_HDR
    mov dword [rbx+25*4], 0
    mov dword [rbx+26*4], 0xFFFFFFFF
    mov dword [rbx+27*4], 0x00FFFFFF
    mov dword [rbx+28*4], 0
    mov dword [rbx+29*4], 0
    mov dword [rbx+30*4], 10
    mov dword [rbx+31*4], PM4_GCR_SYS_GFX12

    mov qword [rbp + KfdDev.wptr_val],32
    sfence

    inc dword [rsp+20]
    jmp .dev_init_lp

.init_all_ok:
    mov eax,[rsp+16]
    mov [n_devs],eax
    ; Select device 0 as active
    mov dword [cur_dev_idx],0
    lea rdx,[devs]
    mov [cur_dev_ptr],rdx
    mov rcx,[rdx + KfdDev.kfd_hdp_ptr]
    mov [kfd_hdp_ptr],rcx
    mov ecx,[rdx + KfdDev.kfd_large_bar]
    mov [kfd_large_bar],ecx
    ; eax already holds n_devs (1 or 2)
    jmp .ret

.rb_e3:  mov r12,-3
         jmp .rollback
.rb_e4:  mov r12,-4
         jmp .rollback
.rb_e5:  mov r12,-5
         jmp .rollback
.rb_e6:  mov r12,-6
         jmp .rollback
.rb_e7:  mov r12,-7
         jmp .rollback
.rb_e8:  mov r12,-8
         jmp .rollback
.rb_e9:  mov r12,-9
         jmp .rollback
.rb_e10: mov r12,-10
         jmp .rollback
.rb_e11: mov r12,-11
.rollback:
    call kfd_fini
    mov rax,r12
    jmp .ret

.e1:  mov rax,-1
      jmp .ret
.e2:  mov rax,-2
.ret:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Multi-GPU Device Switching & Query API
; ----------------------------------------------------------------------------
; kfd_set_device(edi = dev_idx) -> eax (previous dev_idx, or -1 if invalid)
kfd_set_device:
    cmp edi,[n_devs]
    jae .bad
    mov eax,[cur_dev_idx]
    mov [cur_dev_idx],edi
    mov edx,edi
    shl rdx,8
    lea rcx,[devs]
    add rcx,rdx
    mov [cur_dev_ptr],rcx
    mov rdx,[rcx + KfdDev.kfd_hdp_ptr]
    mov [kfd_hdp_ptr],rdx
    mov edx,[rcx + KfdDev.kfd_large_bar]
    mov [kfd_large_bar],edx
    ret
.bad:
    mov rax,-1
    ret

; kfd_get_device() -> eax (cur_dev_idx)
kfd_get_device:
    mov eax,[cur_dev_idx]
    ret

; kfd_get_num_devices() -> eax (n_devs)
kfd_get_num_devices:
    mov eax,[n_devs]
    ret

; kfd_get_node_info(edi = dev_idx, rsi = *node, rdx = *gpu_id, rcx = *minor, r8 = *loc_id) -> eax (0 / -1)
kfd_get_node_info:
    cmp edi,[n_devs]
    jae .bad
    mov eax,edi
    shl rax,8
    lea r9,[devs]
    add r9,rax
    test rsi,rsi
    jz .g_id
    mov eax,[r9 + KfdDev.kfd_node_id]
    mov [rsi],eax
.g_id:
    test rdx,rdx
    jz .g_min
    mov eax,[r9 + KfdDev.gpu_id]
    mov [rdx],eax
.g_min:
    test rcx,rcx
    jz .g_loc
    mov eax,[r9 + KfdDev.drm_minor]
    mov [rcx],eax
.g_loc:
    test r8,r8
    jz .ok
    mov eax,[r9 + KfdDev.location_id]
    mov [r8],eax
.ok:
    xor eax,eax
    ret
.bad:
    mov rax,-1
    ret

; ----------------------------------------------------------------------------
; kfd_alloc(rdi = size, rsi = flags) -> rax = va (0 fail), rdx = handle
; Allocates private memory on active cur_dev (VRAM, GTT, or USERPTR).
; ----------------------------------------------------------------------------
kfd_alloc:
    cmp dword [n_devs],0
    je .fail_early
    test rdi,rdi
    jz .fail_early
    push rbx
    push rbp
    push r12
    push r13
    push r14
    sub rsp,16                  ; [rsp+0] = handle out

    add rdi,4095
    jc .fail
    and rdi,-4096
    mov r12,rdi                 ; aligned_size
    mov r13d,esi                ; flags

    mov rbp,[cur_dev_ptr]
    mov rbx,[rbp + KfdDev.va_cursor]
    mov r14,rbx
    add r14,r12
    jc .fail
    add r14,0xFFFF
    jc .fail
    and r14,-0x10000            ; next_va (64 KiB aligned)
    cmp r14,[rbp + KfdDev.va_limit]
    ja .fail

    xor r8d,r8d
    test r13d,KFD_MEM_PUBLIC
    jz .no_cpu
    mov r8d,1
.no_cpu:
    mov rdi,rbx                 ; va
    mov rsi,r12                 ; size
    mov edx,r13d                ; flags
    lea rcx,[rsp]               ; &handle
    mov r9d,1                   ; map to active device only
    call kfd_alloc_at_dev
    test rax,rax
    js .fail

    mov [rbp + KfdDev.va_cursor],r14
    mov rax,rbx
    mov rdx,[rsp]
    jmp .out
.fail:
    xor eax,eax
    xor edx,edx
.out:
    add rsp,16
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.fail_early:
    xor eax,eax
    xor edx,edx
    ret

; ----------------------------------------------------------------------------
; kfd_alloc_shared(rdi = size, rsi = flags) -> rax = va (0 fail), rdx = handle
; Allocates ONE GTT or USERPTR buffer at shared_va_cursor (owned by dev 0) and
; maps it into ALL initialized GPUs at the EXACT SAME 64-bit VA!
; ----------------------------------------------------------------------------
kfd_alloc_shared:
    cmp dword [n_devs],0
    je .fail_early
    test rdi,rdi
    jz .fail_early
    push rbx
    push rbp
    push r12
    push r13
    push r14
    sub rsp,16                  ; [rsp+0] = handle out

    add rdi,4095
    jc .fail
    and rdi,-4096
    mov r12,rdi                 ; aligned_size
    mov r13d,esi                ; flags

    mov rbx,[shared_va_cursor]
    mov r14,rbx
    add r14,r12
    jc .fail
    add r14,0xFFFF
    jc .fail
    and r14,-0x10000
    mov rax,KFD_SHARED_LIMIT
    cmp r14,rax
    ja .fail

    lea rbp,[devs]              ; owner = dev 0
    xor r8d,r8d
    test r13d,KFD_MEM_PUBLIC
    jz .no_cpu
    mov r8d,1
.no_cpu:
    mov rdi,rbx                 ; va
    mov rsi,r12                 ; size
    mov edx,r13d                ; flags
    lea rcx,[rsp]               ; &handle
    mov r9d,[n_devs]            ; map to ALL initialized GPUs!
    call kfd_alloc_at_dev
    test rax,rax
    js .fail

    mov [shared_va_cursor],r14
    mov rax,rbx
    mov rdx,[rsp]
    jmp .out
.fail:
    xor eax,eax
    xor edx,edx
.out:
    add rsp,16
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.fail_early:
    xor eax,eax
    xor edx,edx
    ret

; ----------------------------------------------------------------------------
; kfd_dispatch(rdi = kernel_desc_va, rsi = kernarg_va,
;              edx = grid_x, ecx = block_x, r8d = lds_bytes) -> rax (0 ok, -1 err)
; ----------------------------------------------------------------------------
kfd_dispatch:
    sub rsp,8
    mov r9d,2
    call kfd_enqueue
    add rsp,8
    test rax,rax
    js .not_queued
    jmp kfd_sync
.not_queued:
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_ring_take(r15 = KfdDev*, edx = dwords reserve) -> rax (0 ok, -1 full)
;   Returns rbx = write ptr, r10 = monotonic wptr_val at start of group.
;   Preserves rdi, rsi, rcx, r8, r9, rbp, r12..r15. Clobbers rdx, r11.
; ----------------------------------------------------------------------------
kfd_ring_take:
    mov r10,[r15 + KfdDev.wptr_val]
    mov eax,r10d
    and eax,KFD_RING_MASK_DW
    xor r11d,r11d
    cmp eax,(KFD_RING_DWORDS - KFD_RING_CHUNK)
    jbe .sized
    mov r11d,KFD_RING_DWORDS
    sub r11d,eax
.sized:
    mov edx,edx
    lea rdx,[rdx + r11 + KFD_RING_CHUNK]
    add rdx,r10
    sub rdx,[r15 + KfdDev.ring_floor]
    cmp rdx,KFD_RING_DWORDS - 1
    ja .full
    mov rbx,[r15 + KfdDev.va_ring]
    test r11d,r11d
    jz .place
    lea rdx,[rbx + rax*4]
    add r10,r11
.pad:
    mov dword [rdx],PM4_NOP_1DW
    add rdx,4
    dec r11d
    jnz .pad
    xor eax,eax
.place:
    lea rbx,[rbx + rax*4]
    xor eax,eax
    ret
.full:
    mov rax,-1
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_ring_reclaim(r15 = KfdDev*) -> rax (0 room, -1 stalled)
; Preserves rdi, rsi, rcx, r8, r9, rbp, r12..r15.
; ----------------------------------------------------------------------------
kfd_ring_reclaim:
    push rdi
    push rsi
    push rcx
    push r8
    push r9
    cmp dword [r15 + KfdDev.ring_stalled],0
    je .fence
    mov rax,[r15 + KfdDev.va_sig]
    mov rax,[rax]
    cmp rax,[r15 + KfdDev.fence_seq]
    jb .lost
    mov rax,[r15 + KfdDev.fence_wptr]
    mov [r15 + KfdDev.ring_floor],rax
    mov dword [r15 + KfdDev.ring_stalled],0
    xor eax,eax
    jmp .out
.fence:
    call kfd_sync
    test rax,rax
    jz .out
.lost:
    mov dword [r15 + KfdDev.batch_err],1
    mov rax,-1
.out:
    pop r9
    pop r8
    pop rcx
    pop rsi
    pop rdi
    ret

; ----------------------------------------------------------------------------
; kfd_enqueue / kfd_enqueue_pgm (on active cur_dev)
; ----------------------------------------------------------------------------
%macro KFD_EMIT_PGM 5
    mov dword [rbx + rbp*4 +  0], 0xC0027602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_PGM_LO
    mov dword [rbx + rbp*4 +  8], eax
    shr rax,32
    mov dword [rbx + rbp*4 + 12], eax
    add ebp,4

    mov eax,[%1 + %2]           ; static LDS bytes
    cmp r8d,eax
    cmova eax,r8d
    add eax,511
    shr eax,9
    and eax,0x1FF
    shl eax,15
    mov r11d,[%1 + %4]          ; compute_pgm_rsrc2
    and r11d,~(0x1FF << 15)
    or r11d,eax
    mov eax,[%1 + %3]           ; compute_pgm_rsrc1
    mov dword [rbx + rbp*4 +  0], 0xC0027602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_PGM_RSRC1
    mov dword [rbx + rbp*4 +  8], eax
    mov dword [rbx + rbp*4 + 12], r11d
    add ebp,4

    mov eax,[%1 + %5]           ; compute_pgm_rsrc3
    mov dword [rbx + rbp*4 +  0], 0xC0017602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_PGM_RSRC3
    mov dword [rbx + rbp*4 +  8], eax
    add ebp,3
%endmacro

kfd_enqueue_pgm:
    mov rax,[cur_dev_ptr]
    cmp dword [rax + KfdDev.batch_err],0
    jne kfd_refused
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r15,rax
    mov r13,rdi
    mov rdi,[rdi + KFD_PGM_CODE_VA]
    or rdi,1
    jmp kfd_enqueue.keyed

kfd_enqueue:
    mov rax,[cur_dev_ptr]
    cmp dword [rax + KfdDev.batch_err],0
    jne kfd_refused
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r15,rax
    xor r13d,r13d
.keyed:
    mov r12d,edx                ; save grid_x

.take:
    mov edx,KFD_RING_RESERVE
    call kfd_ring_take
    test rax,rax
    jz .ring_ok
    call kfd_ring_reclaim
    test rax,rax
    jz .take
    jmp .out                    ; rax = -1
.ring_ok:
    xor ebp,ebp

    ; Barrier / Acquire logic
    cmp dword [r15 + KfdDev.flush_next],0
    jne .emit_sys_chk_cs
    test r9d,r9d
    jz .no_bar
    cmp r9d,2
    je .emit_sys_chk_cs
    cmp r9d,3
    je .emit_gl2_chk_cs

    ; barrier_flag == 1: agent-scope BAR
    cmp dword [r15 + KfdDev.queued_disps],0
    je .emit_bar_acq
    mov dword [rbx + rbp*4 + 0], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + rbp*4 + 4], PM4_CS_PARTIAL_FLUSH_OFFLD
    add ebp,2
.emit_bar_acq:
    mov eax,PM4_GCR_BAR_GFX12
    jmp .emit_acq_common

.emit_gl2_chk_cs:
    ; barrier_flag == 3: GL2+L1+GLV+GLK data acquire (no I$ inv)
    cmp dword [r15 + KfdDev.queued_disps],0
    je .emit_gl2_acq
    mov dword [rbx + rbp*4 + 0], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + rbp*4 + 4], PM4_CS_PARTIAL_FLUSH_OFFLD
    add ebp,2
.emit_gl2_acq:
    mov eax,PM4_GCR_GL2_ONLY
    jmp .emit_acq_common

.emit_sys_chk_cs:
    ; barrier_flag == 2 or flush_next != 0: full SYS acquire (with I$ inv)
    cmp dword [r15 + KfdDev.queued_disps],0
    je .emit_sys_acq
    mov dword [rbx + rbp*4 + 0], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + rbp*4 + 4], PM4_CS_PARTIAL_FLUSH_OFFLD
    add ebp,2
.emit_sys_acq:
    mov eax,PM4_GCR_SYS_GFX12
    mov dword [r15 + KfdDev.flush_next],0
.emit_acq_common:
    mov dword [rbx + rbp*4 +  0], PM4_ACQUIRE_MEM_HDR
    mov dword [rbx + rbp*4 +  4], 0
    mov dword [rbx + rbp*4 +  8], 0xFFFFFFFF
    mov dword [rbx + rbp*4 + 12], 0x00FFFFFF
    mov dword [rbx + rbp*4 + 16], 0
    mov dword [rbx + rbp*4 + 20], 0
    mov dword [rbx + rbp*4 + 24], 10
    mov dword [rbx + rbp*4 + 28], eax
    add ebp,8

.no_bar:
    ; Per-device SH register cache: COMPUTE_PGM_LO/HI + RSRC1/2/3
    cmp rdi,[r15 + KfdDev.last_desc_va]
    jne .emit_pgm
    cmp r8d,[r15 + KfdDev.last_lds_bytes]
    je .same_pgm
.emit_pgm:
    mov [r15 + KfdDev.last_desc_va],rdi
    mov [r15 + KfdDev.last_lds_bytes],r8d
    test r13,r13
    jnz .pgm_record

    mov rax,[rdi + 0x10]
    add rax,rdi
    shr rax,8
    KFD_EMIT_PGM rdi, 0x00, 0x30, 0x34, 0x2C
    jmp .same_pgm
.pgm_record:
    mov rax,[r13 + KFD_PGM_CODE_VA]
    shr rax,8
    KFD_EMIT_PGM r13, KFD_PGM_LDS, KFD_PGM_RSRC1, KFD_PGM_RSRC2, KFD_PGM_RSRC3

.same_pgm:
    ; COMPUTE_USER_DATA_0/1 = kernarg_va (rsi)
    mov dword [rbx + rbp*4 +  0], 0xC0027602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_USER_DATA_0
    mov dword [rbx + rbp*4 +  8], esi
    mov rax,rsi
    shr rax,32
    mov dword [rbx + rbp*4 + 12], eax
    add ebp,4

    ; Per-device SH register cache: COMPUTE_NUM_THREAD_X = block_x (ecx)
    cmp ecx,[r15 + KfdDev.last_block_x]
    je .same_bx
    mov [r15 + KfdDev.last_block_x],ecx
    mov dword [rbx + rbp*4 + 0], 0xC0017602
    mov dword [rbx + rbp*4 + 4], SH_COMPUTE_NUM_THREAD_X
    mov dword [rbx + rbp*4 + 8], ecx
    add ebp,3

.same_bx:
    ; DISPATCH_DIRECT(num_wg = grid_x / block_x, 1, 1, Wave32)
    mov eax,r12d
    xor edx,edx
    div ecx
    mov dword [rbx + rbp*4 +  0], PM4_DISPATCH_DIRECT_SC
    mov dword [rbx + rbp*4 +  4], eax
    mov dword [rbx + rbp*4 +  8], 1
    mov dword [rbx + rbp*4 + 12], 1
    mov dword [rbx + rbp*4 + 16], PM4_DISPATCH_INIT_WAVE32
    add ebp,5

    add r10,rbp
    mov [r15 + KfdDev.wptr_val],r10
    mov eax,[r15 + KfdDev.queued_disps]
    inc eax
    mov [r15 + KfdDev.queued_disps],eax
    test eax,63
    jz .auto_kick
    cmp eax,16
    jne .no_kick
.auto_kick:
    sfence
    mov rax,[r15 + KfdDev.va_ptrs]
    mov [rax],r10
    sfence
    mov rax,[r15 + KfdDev.doorbell_ptr]
    mov [rax],r10
    sfence
.no_kick:
    xor eax,eax
.out:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

kfd_refused:
    mov rax,-1
    ret

; ----------------------------------------------------------------------------
; kfd_kick() -> void (on active cur_dev)
; ----------------------------------------------------------------------------
kfd_kick:
    mov rdx,[cur_dev_ptr]
    mov r10,[rdx + KfdDev.wptr_val]
    sfence
    mov rax,[rdx + KfdDev.va_ptrs]
    mov [rax],r10
    sfence
    mov rax,[rdx + KfdDev.doorbell_ptr]
    mov [rax],r10
    sfence
    ret

; ----------------------------------------------------------------------------
; kfd_sync() -> rax (0 ok, -1 timeout or batch_err; on active cur_dev)
; ----------------------------------------------------------------------------
kfd_sync:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,48                  ; [rsp+0] = ts_start (16B), [rsp+16] = ts_now (16B)

    mov r15,[cur_dev_ptr]

    xor edx,edx
    call kfd_ring_take
    test rax,rax
    jnz .no_room

    mov r12,[r15 + KfdDev.fence_seq]
    inc r12
    mov [r15 + KfdDev.fence_seq],r12

    mov dword [rbx + 0*4], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + 1*4], PM4_CS_PARTIAL_FLUSH_OFFLD

    mov dword [rbx + 2*4], PM4_RELEASE_MEM_HDR
    mov dword [rbx + 3*4], PM4_RELEASE_MEM_DW1
    mov dword [rbx + 4*4], PM4_RELEASE_MEM_DW2
    mov rax,[r15 + KfdDev.va_sig]
    mov dword [rbx + 5*4], eax
    shr rax,32
    mov dword [rbx + 6*4], eax
    mov dword [rbx + 7*4], r12d
    mov rax,r12
    shr rax,32
    mov dword [rbx + 8*4], eax
    mov dword [rbx + 9*4], 0

    add r10,10
    mov [r15 + KfdDev.wptr_val],r10
    mov [r15 + KfdDev.fence_wptr],r10
    jmp .publish
.no_room:
    mov r12,[r15 + KfdDev.fence_seq]
    mov r10,[r15 + KfdDev.wptr_val]
.publish:
    sfence
    mov rax,[r15 + KfdDev.va_ptrs]
    mov [rax],r10
    sfence
    mov rax,[r15 + KfdDev.doorbell_ptr]
    mov [rax],r10
    sfence

    mov rbx,[r15 + KfdDev.va_sig]
    mov r13,r10
    ; Fast-path poll before taking first timestamp to avoid syscall overhead on fast hops
    xor r14d,r14d
.fast_wait:
    cmp qword [rbx],r12
    jae .done
    inc r14d
    cmp r14d,1024
    jae .slow_start
    pause
    jmp .fast_wait

.slow_start:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[rsp]
    mov eax,SYS_clock_gettime
    syscall
    xor r14d,r14d
.wait:
    cmp qword [rbx],r12
    jae .done
    inc r14d
    test r14d,0xFFFF
    jnz .spin_pause
    mov edi,CLOCK_MONOTONIC
    lea rsi,[rsp+16]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[rsp+16]
    sub rax,[rsp]
    cmp rax,15
    jge .timeout
    test r14d,0xFFFFF
    jnz .spin_pause
    mov rax,[r15 + KfdDev.doorbell_ptr]
    mov [rax],r13
    sfence
.spin_pause:
    pause
    jmp .wait

.timeout:
    mov rax,[r15 + KfdDev.va_ptrs]
    mov rdi,[rax+0x40]
    call kfd_print_hex64
    mov rdi,[r15 + KfdDev.wptr_val]
    call kfd_print_hex64
    mov rdi,[rbx]
    call kfd_print_hex64
    mov rdi,r12
    call kfd_print_hex64
    call kfd_pgm_cache_reset
    mov dword [r15 + KfdDev.ring_stalled],1
    mov rax,-1
    jmp .ret

.done:
    lfence
    mov [r15 + KfdDev.ring_floor],r13
    mov dword [r15 + KfdDev.ring_stalled],0
    mov dword [r15 + KfdDev.queued_disps],0
    call kfd_pgm_cache_reset
    xor eax,eax
    cmp dword [r15 + KfdDev.batch_err],0
    je .ret
    mov rax,-1
.ret:
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_pgm_cache_reset() -> void (preserves all GPRs)
; ----------------------------------------------------------------------------
kfd_pgm_cache_reset:
    push rax
    mov rax,[cur_dev_ptr]
    mov qword [rax + KfdDev.last_desc_va],0
    mov dword [rax + KfdDev.last_lds_bytes],0xFFFFFFFF
    mov dword [rax + KfdDev.last_block_x],0
    pop rax
    ret

; ----------------------------------------------------------------------------
; kfd_cache_flush() -> rax (0 ok, -1 err; on active cur_dev)
; ----------------------------------------------------------------------------
kfd_cache_flush:
    mov rax,[cur_dev_ptr]
    cmp dword [rax + KfdDev.batch_err],0
    jne kfd_refused
    push rbx
    push r15
    sub rsp,8
    mov r15,rax
.take:
    mov edx,KFD_RING_RESERVE
    call kfd_ring_take
    test rax,rax
    jz .ring_ok
    call kfd_ring_reclaim
    test rax,rax
    jz .take
    add rsp,8
    pop r15
    pop rbx
    ret
.ring_ok:
    xor ecx,ecx
    cmp dword [r15 + KfdDev.queued_disps],0
    je .acquire
    mov dword [rbx + 0], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + 4], PM4_CS_PARTIAL_FLUSH_OFFLD
    mov ecx,2
.acquire:
    mov dword [rbx + rcx*4 +  0], PM4_ACQUIRE_MEM_HDR
    mov dword [rbx + rcx*4 +  4], 0
    mov dword [rbx + rcx*4 +  8], 0xFFFFFFFF
    mov dword [rbx + rcx*4 + 12], 0x00FFFFFF
    mov dword [rbx + rcx*4 + 16], 0
    mov dword [rbx + rcx*4 + 20], 0
    mov dword [rbx + rcx*4 + 24], 10
    mov dword [rbx + rcx*4 + 28], PM4_GCR_SYS_GFX12
    add ecx,8
    add r10,rcx
    mov [r15 + KfdDev.wptr_val],r10
    mov dword [r15 + KfdDev.flush_next],0
    add rsp,8
    pop r15
    pop rbx
    jmp kfd_sync

; ----------------------------------------------------------------------------
; kfd_cache_flush_next() -> rax (0; on active cur_dev)
; ----------------------------------------------------------------------------
kfd_cache_flush_next:
    mov rax,[cur_dev_ptr]
    mov dword [rax + KfdDev.flush_next],1
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; kfd_drain() -> rax (0 ok, -1 err; on active cur_dev)
; ----------------------------------------------------------------------------
kfd_drain:
    mov rdx,[cur_dev_ptr]
    mov rax,[rdx + KfdDev.wptr_val]
    cmp rax,[rdx + KfdDev.ring_floor]
    jne kfd_sync
    mov eax,[rdx + KfdDev.queued_disps]
    or eax,[rdx + KfdDev.ring_stalled]
    or eax,[rdx + KfdDev.batch_err]
    jnz kfd_sync
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; kfd_batch_reset() -> rax (0 ok, -1 not drained; on active cur_dev)
; ----------------------------------------------------------------------------
kfd_batch_reset:
    mov rdx,[cur_dev_ptr]
    mov rax,[rdx + KfdDev.wptr_val]
    cmp rax,[rdx + KfdDev.ring_floor]
    jne .unread
    mov dword [rdx + KfdDev.batch_err],0
    xor eax,eax
    ret
.unread:
    mov rax,-1
    ret

; ----------------------------------------------------------------------------
; kfd_hdp_flush() -> void (flushes active cur_dev's HDP; preserves all GPRs)
; ----------------------------------------------------------------------------
kfd_hdp_flush:
    push rax
    sfence
    mov rax,[kfd_hdp_ptr]
    test rax,rax
    jz .r
    mov dword [rax],1
    mfence
.r:
    pop rax
    ret

; ----------------------------------------------------------------------------
; kfd_get_device_info(rdi = u32 *out_fd_kfd, rsi = u32 *out_gpu_id)
; Returns shared fd_kfd and active cur_dev's gpu_id.
; ----------------------------------------------------------------------------
kfd_get_device_info:
    test rdi,rdi
    jz .gdi_gpu
    mov eax,[fd_kfd]
    mov [rdi],eax
.gdi_gpu:
    test rsi,rsi
    jz .gdi_done
    mov rdx,[cur_dev_ptr]
    test rdx,rdx
    jz .gdi_zero
    mov eax,[rdx + KfdDev.gpu_id]
    mov [rsi],eax
    ret
.gdi_zero:
    mov dword [rsi],0
.gdi_done:
    ret

; ----------------------------------------------------------------------------
; kfd_fini() -> void
; Tears down ALL initialized GPUs cleanly: destroys queues, unmaps doorbells
; and HDP pages, unmaps & frees all tracked BOs, closes all DRM fds & fd_kfd.
; ----------------------------------------------------------------------------
kfd_fini:
    push rbx
    push r12
    push r13

    ; 1. Destroy queues, unmap doorbells & HDP pages for all slots
    xor r12d,r12d
.dev_q_lp:
    cmp r12d,KFD_MAX_DEVS
    jae .free_bufs
    mov rax,r12
    shl rax,8
    lea rbx,[devs]
    add rbx,rax

    cmp dword [rbx + KfdDev.queue_created],0
    je .chk_db
    cmp dword [fd_kfd],0
    jl .chk_db
    lea rdx,[ioc_buf]
    mov eax,[rbx + KfdDev.queue_id]
    mov [rdx+0],eax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_DESTROY_QUEUE
    mov eax,SYS_ioctl
    syscall
    mov dword [rbx + KfdDev.queue_created],0

.chk_db:
    mov rdi,[rbx + KfdDev.doorbell_map]
    test rdi,rdi
    jz .chk_hdp
    mov rsi,8192
    mov eax,SYS_munmap
    syscall
    mov qword [rbx + KfdDev.doorbell_map],0
    mov qword [rbx + KfdDev.doorbell_ptr],0

.chk_hdp:
    mov rdi,[rbx + KfdDev.kfd_hdp_ptr]
    test rdi,rdi
    jz .chk_hdp_handle
    mov rsi,4096
    mov eax,SYS_munmap
    syscall
    mov qword [rbx + KfdDev.kfd_hdp_ptr],0

.chk_hdp_handle:
    mov rax,[rbx + KfdDev.h_hdp]
    test rax,rax
    jz .dev_q_next
    cmp dword [fd_kfd],0
    jl .dev_q_next
    lea rdx,[ioc_buf]
    mov [rdx+0],rax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_FREE_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    mov qword [rbx + KfdDev.h_hdp],0

.dev_q_next:
    inc r12d
    jmp .dev_q_lp

.free_bufs:
    ; 2. Unmap and free all tracked BOs in reverse allocation order
    mov r12d,[buf_count]
.buf_lp:
    test r12d,r12d
    jz .close_drms
    dec r12d
    imul eax,r12d,BufRec_size
    lea rbx,[bufs]
    add rbx,rax

    cmp dword [fd_kfd],0
    jl .buf_unmap_cpu_only

    ; UNMAP_MEMORY_FROM_GPU (BufRec starts with handle, ids_ptr, n_devs, n_success)
    cmp dword [rbx + BufRec.n_devs],0
    je .buf_after_unmap
    mov dword [rbx + BufRec.n_success],0
.unmap_retry:
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU
    mov rdx,rbx
    mov eax,SYS_ioctl
    syscall
    cmp rax,-EINTR
    je .unmap_retry

.buf_after_unmap:
    ; For USERPTR: FREE_MEMORY_OF_GPU before munmap; for normal BO: munmap then FREE
    test dword [rbx + BufRec.flags],KFD_MEM_USERPTR
    jnz .buf_free_userptr

    mov rdi,[rbx + BufRec.cpu_va]
    test rdi,rdi
    jz .buf_kfd_free
    mov rsi,[rbx + BufRec.size]
    mov eax,SYS_munmap
    syscall
.buf_kfd_free:
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_FREE_MEMORY_OF_GPU
    mov rdx,rbx                 ; [rbx+0] = handle
    mov eax,SYS_ioctl
    syscall
    jmp .buf_lp

.buf_free_userptr:
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_FREE_MEMORY_OF_GPU
    mov rdx,rbx
    mov eax,SYS_ioctl
    syscall
.buf_unmap_cpu_only:
    mov rdi,[rbx + BufRec.cpu_va]
    test rdi,rdi
    jz .buf_lp
    mov rsi,[rbx + BufRec.size]
    mov eax,SYS_munmap
    syscall
    jmp .buf_lp

.close_drms:
    mov dword [buf_count],0
    ; 3. Close any uncached DRM render fds (cached ones stay open with O_CLOEXEC
    ;    because KFD binds the process VM to the DRM file struct until process exit)
    xor r12d,r12d
.drm_lp:
    cmp r12d,KFD_MAX_DEVS
    jae .close_kfd
    mov rax,r12
    shl rax,8
    lea rbx,[devs]
    add rbx,rax
    mov edi,[rbx + KfdDev.fd_drm]
    test edi,edi
    js .drm_next
    lea rdx,[cached_drm_fd]
    cmp edi,[rdx+0]
    je .drm_skip_close
    cmp edi,[rdx+4]
    je .drm_skip_close
    mov eax,SYS_close
    syscall
.drm_skip_close:
    mov dword [rbx + KfdDev.fd_drm],-1
.drm_next:
    inc r12d
    jmp .drm_lp

.close_kfd:
    mov edi,[fd_kfd]
    test edi,edi
    js .reset_globals
    mov eax,SYS_close
    syscall
    mov dword [fd_kfd],-1

.reset_globals:
    mov dword [n_devs],0
    mov dword [cur_dev_idx],0
    mov qword [cur_dev_ptr],0
    mov qword [kfd_hdp_ptr],0
    mov dword [kfd_large_bar],0
    pop r13
    pop r12
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
