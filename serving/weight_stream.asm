; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; serving/weight_stream.asm
; Zero-Libc 2-Pool Weight Streaming Engine for Plasm (gfx1201 + gfx1151).
;
; Pools:
;   Pool B (Host / Unified RAM): pinned GTT or unified memory, fed by SSD
;       via Linux io_uring (IORING_OP_READ, batched SQEs) or pread64 fallback,
;       or preloaded at startup for RAM -> VRAM streaming.
;   Pool A (GPU VRAM, discrete GPUs): hot slot cache promoted from Pool B via
;       the caller's async GPU copy backend (copy_submit / copy_done / copy_flush).
;       Bypassed automatically in WS_MODE_SSD_TO_UNIFIED.
;
; Exports (x86-64 System V ABI, zero libc):
;   ws_meta_size(n_records, n_host_slots, n_vram_slots) -> u64
;   ws_init(ws, cfg) -> i32
;   ws_destroy(ws)
;   ws_set_rec(ws, rec_id, desc) -> i32
;   ws_set_rec_file(ws, rec_id, file_idx) -> i32
;   ws_preload_host(ws, rec_id, host_slot) -> i32
;   ws_poll(ws) -> u32
;   ws_prefetch_batch(ws, rec_ids, count, flags) -> i32
;   ws_wait_batch(ws, rec_ids, count, flags, out_vas) -> i32
;   ws_unpin_batch(ws, rec_ids, count)
;   ws_get_stats(ws, out_stats)
; ============================================================================

bits 64
default rel

%include "weight_stream_consts.inc"

; Internal WsRecState.flags bit: active batch compute pin is held on Pool B
; (used when WS_FLAG_ALLOW_DIRECT_GTT serves Pool B GTT VA while Pool A H2D is in flight).
%define WS_REC_PIN_HOST_BIT         0x00000004

section .text

global ws_meta_size
global ws_init
global ws_destroy
global ws_set_rec
global ws_set_rec_file
global ws_preload_host
global ws_poll
global ws_prefetch_batch
global ws_wait_batch
global ws_unpin_batch
global ws_get_stats

; ============================================================================
; u64 ws_meta_size(u32 n_records, u32 n_host_slots, u32 n_vram_slots)
;   rdi = n_records, rsi = n_host_slots, rdx = n_vram_slots
; Layout inside meta_mem:
;   WsRecDesc[n_records]    (n_records * 64)
;   WsRecState[n_records]   (n_records * 32)
;   WsSlot[n_host_slots]    (n_host_slots * 32)
;   WsSlot[n_vram_slots]    (n_vram_slots * 32)
; ============================================================================
ws_meta_size:
    mov eax, edi
    mov ecx, esi
    mov r8d, edx
    imul rax, rax, 96               ; n_records * (64 + 32)
    shl rcx, 5                      ; n_host_slots * 32
    shl r8, 5                       ; n_vram_slots * 32
    add rax, rcx
    add rax, r8
    ret

; ============================================================================
; Internal: ws_lru_remove(WsPool *pool [rdi], u32 slot_idx [esi])
; Unlinks a READY slot from pool's intrusive doubly-linked LRU list.
; ============================================================================
ws_lru_remove:
    mov r8, [rdi + WsPool.slots]
    mov eax, esi
    shl rax, 5
    lea r9, [r8 + rax]              ; r9 = &slots[slot_idx]
    mov ecx, [r9 + WsSlot.lru_prev]
    mov edx, [r9 + WsSlot.lru_next]
    cmp ecx, WS_NONE
    je .rm_is_head
    mov eax, ecx
    shl rax, 5
    mov [r8 + rax + WsSlot.lru_next], edx
    jmp .rm_check_tail
.rm_is_head:
    cmp [rdi + WsPool.lru_head], esi
    jne .rm_done
    mov [rdi + WsPool.lru_head], edx
.rm_check_tail:
    cmp edx, WS_NONE
    je .rm_is_tail
    mov eax, edx
    shl rax, 5
    mov [r8 + rax + WsSlot.lru_prev], ecx
    jmp .rm_clear
.rm_is_tail:
    mov [rdi + WsPool.lru_tail], ecx
.rm_clear:
    mov dword [r9 + WsSlot.lru_prev], WS_NONE
    mov dword [r9 + WsSlot.lru_next], WS_NONE
.rm_done:
    ret

; ============================================================================
; Internal: ws_lru_push_head(WsPool *pool [rdi], u32 slot_idx [esi])
; Inserts slot_idx at MRU head of pool's LRU list.
; ============================================================================
ws_lru_push_head:
    mov r8, [rdi + WsPool.slots]
    mov eax, esi
    shl rax, 5
    lea r9, [r8 + rax]
    mov ecx, [rdi + WsPool.lru_head]
    mov dword [r9 + WsSlot.lru_prev], WS_NONE
    mov [r9 + WsSlot.lru_next], ecx
    cmp ecx, WS_NONE
    je .ph_empty
    mov eax, ecx
    shl rax, 5
    mov [r8 + rax + WsSlot.lru_prev], esi
    mov [rdi + WsPool.lru_head], esi
    ret
.ph_empty:
    mov [rdi + WsPool.lru_head], esi
    mov [rdi + WsPool.lru_tail], esi
    ret

; ============================================================================
; Internal: ws_lru_touch(WsPool *pool [rdi], u32 slot_idx [esi])
; Moves an already-linked READY slot to MRU head.
; ============================================================================
ws_lru_touch:
    cmp [rdi + WsPool.lru_head], esi
    je .touch_done
    call ws_lru_remove
    call ws_lru_push_head
.touch_done:
    ret

; ============================================================================
; Internal: ws_update_live_va(WsEngine *ws [rdi], u32 rec_id [esi])
; Single owner of rec.live_va and ptr_table[rec_id].
; Precedence: Pool A READY > Pool B READY > 0.
; ============================================================================
ws_update_live_va:
    mov r8, [rdi + WsEngine.recs]
    mov eax, esi
    shl rax, 5
    lea r9, [r8 + rax]              ; r9 = &recs[rec_id]
    xor r10d, r10d                  ; live_va = 0

    ; Check Pool A (VRAM) first
    mov ecx, [r9 + WsRecState.vram_slot]
    cmp ecx, WS_NONE
    je .chk_host
    mov r11, [rdi + WsEngine.pool_vram + WsPool.slots]
    mov eax, ecx
    shl rax, 5
    cmp dword [r11 + rax + WsSlot.state], WS_SLOT_READY
    jne .chk_host
    mov rax, [rdi + WsEngine.pool_vram + WsPool.slot_bytes]
    imul rax, rcx
    add rax, [rdi + WsEngine.pool_vram + WsPool.arena_gpu]
    mov r10, rax
    jmp .store_va

.chk_host:
    mov ecx, [r9 + WsRecState.host_slot]
    cmp ecx, WS_NONE
    je .store_va
    mov r11, [rdi + WsEngine.pool_host + WsPool.slots]
    mov eax, ecx
    shl rax, 5
    cmp dword [r11 + rax + WsSlot.state], WS_SLOT_READY
    jne .store_va
    mov rax, [rdi + WsEngine.pool_host + WsPool.slot_bytes]
    imul rax, rcx
    add rax, [rdi + WsEngine.pool_host + WsPool.arena_gpu]
    mov r10, rax

.store_va:
    mov [r9 + WsRecState.live_va], r10
    mov r11, [rdi + WsEngine.ptr_table]
    test r11, r11
    jz .uva_done
    mov eax, esi
    mov [r11 + rax*8], r10
.uva_done:
    ret

; ============================================================================
; Internal: ws_pool_alloc_slot(WsEngine *ws [rdi], WsPool *pool [rsi], u32 is_vram [edx]) -> i32
; Allocates an EMPTY slot or evicts the oldest READY slot with pin_cnt == 0.
; Returns slot index >= 0, or -1 if all slots are pinned/loading.
; ============================================================================
ws_pool_alloc_slot:
    push rbx
    push r12
    push r13
    push r14
    mov rbx, rdi                    ; ws
    mov r12, rsi                    ; pool
    mov r13d, edx                   ; is_vram

    ; Fast bump allocation for never-used slots
    mov eax, [r12 + WsPool.free_next]
    cmp eax, [r12 + WsPool.num_slots]
    jae .chk_reuse_empty
    lea ecx, [eax + 1]
    mov [r12 + WsPool.free_next], ecx
    jmp .alloc_ok

.chk_reuse_empty:
    ; Exclusive promotion release may leave EMPTY slots below free_next: reuse before evicting!
    mov ecx, [r12 + WsPool.ready_cnt]
    add ecx, [r12 + WsPool.loading_cnt]
    cmp ecx, eax
    jae .try_evict
    mov r8, [r12 + WsPool.slots]
    xor ecx, ecx
.reuse_lp:
    cmp ecx, eax
    jae .try_evict
    mov edx, ecx
    shl rdx, 5
    cmp dword [r8 + rdx + WsSlot.state], WS_SLOT_EMPTY
    je .alloc_empty_found
    inc ecx
    jmp .reuse_lp

.try_evict:
    ; Walk from LRU tail towards head for first unpinned READY slot
    mov r8, [r12 + WsPool.slots]
    mov ecx, [r12 + WsPool.lru_tail]
.ev_loop:
    cmp ecx, WS_NONE
    je .ev_scan_empty
    mov eax, ecx
    shl rax, 5
    lea r9, [r8 + rax]
    cmp dword [r9 + WsSlot.state], WS_SLOT_READY
    jne .ev_prev
    cmp dword [r9 + WsSlot.pin_cnt], 0
    jne .ev_prev
    ; If Pool B, skip permanent host records
    test r13d, r13d
    jnz .ev_found
    mov r10d, [r9 + WsSlot.rec_id]
    cmp r10d, WS_NONE
    je .ev_found
    mov r11, [rbx + WsEngine.recs]
    mov eax, r10d
    shl rax, 5
    test dword [r11 + rax + WsRecState.flags], WS_REC_HOST_PERMANENT
    jnz .ev_prev
    jmp .ev_found
.ev_prev:
    mov ecx, [r9 + WsSlot.lru_prev]
    jmp .ev_loop

.ev_scan_empty:
    ; Fallback: scan for any aborted WS_SLOT_EMPTY slot
    xor ecx, ecx
    mov r10d, [r12 + WsPool.num_slots]
.empty_loop:
    cmp ecx, r10d
    jae .alloc_fail
    mov eax, ecx
    shl rax, 5
    cmp dword [r8 + rax + WsSlot.state], WS_SLOT_EMPTY
    je .alloc_empty_found
    inc ecx
    jmp .empty_loop
.alloc_empty_found:
    mov eax, ecx
    jmp .alloc_ok

.ev_found:
    ; Unlink slot ecx from LRU, detach owning record, transition READY -> EMPTY
    mov r14d, ecx                   ; victim slot
    mov rdi, r12
    mov esi, r14d
    call ws_lru_remove

    mov r8, [r12 + WsPool.slots]
    mov eax, r14d
    shl rax, 5
    lea r9, [r8 + rax]
    mov esi, [r9 + WsSlot.rec_id]   ; old rec_id
    mov dword [r9 + WsSlot.rec_id], WS_NONE
    mov dword [r9 + WsSlot.state], WS_SLOT_EMPTY
    mov dword [r9 + WsSlot.io_pending], 0
    mov qword [r9 + WsSlot.ticket], 0
    dec dword [r12 + WsPool.ready_cnt]
    inc qword [r12 + WsPool.evictions]

    test r13d, r13d
    jz .ev_stat_host
    inc qword [rbx + WsEngine.stats + WsStats.vram_evictions]
    jmp .ev_detach
.ev_stat_host:
    inc qword [rbx + WsEngine.stats + WsStats.host_evictions]

.ev_detach:
    cmp esi, WS_NONE
    je .ev_ret
    mov r10, [rbx + WsEngine.recs]
    mov eax, esi
    shl rax, 5
    test r13d, r13d
    jz .detach_host
    mov dword [r10 + rax + WsRecState.vram_slot], WS_NONE
    jmp .detach_upd
.detach_host:
    mov dword [r10 + rax + WsRecState.host_slot], WS_NONE
.detach_upd:
    mov rdi, rbx
    call ws_update_live_va
.ev_ret:
    mov eax, r14d
    jmp .alloc_ok

.alloc_fail:
    mov eax, -1
.alloc_ok:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: ws_uring_init(WsEngine *ws [rdi]) -> i32 (0 ok, -1 fallback pread)
; Sets up a 256-entry Linux io_uring ring via raw syscalls.
; ============================================================================
ws_uring_init:
    push rbx
    push r12
    push r13
    sub rsp, 128                    ; struct io_uring_params (120 bytes, zeroed)
    mov rbx, rdi

    ; Zero io_uring_params on stack
    mov rdi, rsp
    xor eax, eax
    mov ecx, 16
    rep stosq

    ; fd = io_uring_setup(WS_URING_ENTRIES, &params)
    mov eax, WS_SYS_io_uring_setup
    mov edi, WS_URING_ENTRIES
    mov rsi, rsp
    syscall
    test rax, rax
    js .ur_fail
    mov r12d, eax                   ; uring_fd
    mov [rbx + WsEngine.uring_fd], r12d

    mov eax, [rsp + 0x00]           ; sq_entries
    mov [rbx + WsEngine.uring_sq_entries], eax
    mov ecx, [rsp + 0x04]           ; cq_entries
    mov [rbx + WsEngine.uring_cq_entries], ecx

    ; sring_sz = sq_off.array + sq_entries * 4
    mov r13d, [rsp + 0x40]          ; sq_off.array
    shl eax, 2
    add r13, rax
    ; cring_sz = cq_off.cqes + cq_entries * 16
    mov eax, [rsp + 0x64]           ; cq_off.cqes
    shl rcx, 4
    add rax, rcx
    ; If IORING_FEAT_SINGLE_MMAP (bit 0 of features @ +0x14), map max(sring, cring) once
    test dword [rsp + 0x14], 1
    jz .ur_dual_sz
    cmp rax, r13
    cmova r13, rax
.ur_dual_sz:
    mov [rbx + WsEngine.uring_sq_ring_sz], r13

    ; mmap SQ ring
    mov eax, WS_SYS_mmap
    xor edi, edi
    mov rsi, r13
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_SHARED | WS_MAP_POPULATE
    mov r8d, r12d
    mov r9, IORING_OFF_SQ_RING
    syscall
    cmp rax, -4095
    jae .ur_close_fail
    mov [rbx + WsEngine.uring_sq_ring], rax
    mov rcx, rax

    ; Populate SQ ring pointers
    mov eax, [rsp + 0x28]           ; sq_off.head
    lea rdx, [rcx + rax]
    mov [rbx + WsEngine.uring_sq_head], rdx
    mov eax, [rsp + 0x2C]           ; sq_off.tail
    lea rdx, [rcx + rax]
    mov [rbx + WsEngine.uring_sq_tail], rdx
    mov eax, [rsp + 0x30]           ; sq_off.ring_mask
    mov edx, [rcx + rax]
    mov [rbx + WsEngine.uring_sq_mask], edx
    mov eax, [rsp + 0x40]           ; sq_off.array
    lea rdx, [rcx + rax]
    mov [rbx + WsEngine.uring_sq_array], rdx

    ; CQ ring: reuse sq_ring if IORING_FEAT_SINGLE_MMAP, else separate mmap
    test dword [rsp + 0x14], 1
    jnz .ur_cq_shared
    mov eax, [rsp + 0x64]
    mov r8d, [rsp + 0x04]
    shl r8, 4
    add rax, r8
    mov [rbx + WsEngine.uring_cq_ring_sz], rax
    mov rsi, rax
    mov eax, WS_SYS_mmap
    xor edi, edi
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_SHARED | WS_MAP_POPULATE
    mov r8d, r12d
    mov r9, IORING_OFF_CQ_RING
    syscall
    cmp rax, -4095
    jae .ur_close_fail
    mov [rbx + WsEngine.uring_cq_ring], rax
    mov rcx, rax
    jmp .ur_cq_ptrs
.ur_cq_shared:
    mov qword [rbx + WsEngine.uring_cq_ring], 0
    mov qword [rbx + WsEngine.uring_cq_ring_sz], 0
    mov rcx, [rbx + WsEngine.uring_sq_ring]

.ur_cq_ptrs:
    mov eax, [rsp + 0x50]           ; cq_off.head
    lea rdx, [rcx + rax]
    mov [rbx + WsEngine.uring_cq_head], rdx
    mov eax, [rsp + 0x54]           ; cq_off.tail
    lea rdx, [rcx + rax]
    mov [rbx + WsEngine.uring_cq_tail], rdx
    mov eax, [rsp + 0x58]           ; cq_off.ring_mask
    mov edx, [rcx + rax]
    mov [rbx + WsEngine.uring_cq_mask], edx
    mov eax, [rsp + 0x64]           ; cq_off.cqes
    lea rdx, [rcx + rax]
    mov [rbx + WsEngine.uring_cqes], rdx

    ; mmap SQEs (sq_entries * 64)
    mov esi, [rbx + WsEngine.uring_sq_entries]
    shl rsi, 6
    mov [rbx + WsEngine.uring_sqes_sz], rsi
    mov eax, WS_SYS_mmap
    xor edi, edi
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_SHARED | WS_MAP_POPULATE
    mov r8d, r12d
    mov r9, IORING_OFF_SQES
    syscall
    cmp rax, -4095
    jae .ur_close_fail
    mov [rbx + WsEngine.uring_sqes], rax

    mov qword [rbx + WsEngine.stats + WsStats.uring_active], 1
    xor eax, eax
    add rsp, 128
    pop r13
    pop r12
    pop rbx
    ret

.ur_close_fail:
    mov rdi, rbx
    call ws_destroy
.ur_fail:
    mov dword [rbx + WsEngine.uring_fd], -1
    mov qword [rbx + WsEngine.stats + WsStats.uring_active], 0
    mov eax, -1
    add rsp, 128
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; i32 ws_init(WsEngine *ws [rdi], const WsConfig *cfg [rsi])
; Validates config, slices meta_mem, initializes Pool B & Pool A, and sets up
; io_uring when ssd_fd >= 0 and use_uring != 0.
; ============================================================================
ws_init:
    push rbx
    push r12
    push r13
    mov rbx, rdi
    mov r12, rsi

    ; Validate mode (1..3) and non-zero records / slot_bytes
    mov eax, [r12 + WsConfig.mode]
    cmp eax, WS_MODE_RAM_TO_VRAM
    jb .init_bad
    cmp eax, WS_MODE_SSD_TO_UNIFIED
    ja .init_bad
    cmp dword [r12 + WsConfig.n_records], 0
    je .init_bad
    cmp qword [r12 + WsConfig.slot_bytes], 0
    je .init_bad
    cmp dword [r12 + WsConfig.n_host_slots], 0
    je .init_bad
    cmp qword [r12 + WsConfig.meta_mem], 0
    je .init_bad

    ; Check meta_bytes >= ws_meta_size(...)
    mov edi, [r12 + WsConfig.n_records]
    mov esi, [r12 + WsConfig.n_host_slots]
    mov edx, [r12 + WsConfig.n_vram_slots]
    cmp dword [r12 + WsConfig.mode], WS_MODE_SSD_TO_UNIFIED
    jne .sz_ok
    xor edx, edx                    ; unified mode bypasses Pool A
.sz_ok:
    call ws_meta_size
    cmp [r12 + WsConfig.meta_bytes], rax
    jb .init_bad

    ; Zero WsEngine struct
    mov rdi, rbx
    xor eax, eax
    mov ecx, WsEngine_size / 8
    rep stosq

    ; Copy core config fields
    mov eax, [r12 + WsConfig.mode]
    mov [rbx + WsEngine.mode], eax
    mov eax, [r12 + WsConfig.n_records]
    mov [rbx + WsEngine.n_records], eax
    mov eax, [r12 + WsConfig.promote_thresh]
    test eax, eax
    jnz .pt_ok
    mov eax, 2                      ; default LFU-2 admission threshold
.pt_ok:
    mov [rbx + WsEngine.promote_thresh], eax
    mov eax, [r12 + WsConfig.ssd_fd]
    mov [rbx + WsEngine.ssd_fd], eax
    mov rax, [r12 + WsConfig.slot_bytes]
    mov [rbx + WsEngine.slot_bytes], rax
    mov rax, [r12 + WsConfig.ptr_table_gpu]
    mov [rbx + WsEngine.ptr_table], rax
    mov rax, [r12 + WsConfig.copy_ctx]
    mov [rbx + WsEngine.copy_ctx], rax
    mov rax, [r12 + WsConfig.copy_submit]
    mov [rbx + WsEngine.copy_submit], rax
    mov rax, [r12 + WsConfig.copy_done]
    mov [rbx + WsEngine.copy_done], rax
    mov rax, [r12 + WsConfig.copy_flush]
    mov [rbx + WsEngine.copy_flush], rax
    mov eax, [r12 + WsConfig.num_files]
    mov [rbx + WsEngine.num_files], eax
    mov rax, [r12 + WsConfig.file_fds]
    mov [rbx + WsEngine.file_fds], rax
    mov eax, [r12 + WsConfig.cfg_flags]
    mov [rbx + WsEngine.cfg_flags], eax
    mov dword [rbx + WsEngine.uring_fd], -1

    ; Partition meta_mem (descs: n*64, recs: n*32, host_slots: h*32, vram_slots: v*32)
    mov r13, [r12 + WsConfig.meta_mem]
    mov [rbx + WsEngine.descs], r13
    mov eax, [r12 + WsConfig.n_records]
    shl rax, 6                      ; n_records * 64
    add r13, rax
    mov [rbx + WsEngine.recs], r13
    mov eax, [r12 + WsConfig.n_records]
    shl rax, 5                      ; n_records * 32
    add r13, rax

    ; Pool B (Host / Unified RAM)
    mov [rbx + WsEngine.pool_host + WsPool.slots], r13
    mov rax, [r12 + WsConfig.host_arena_cpu]
    mov [rbx + WsEngine.pool_host + WsPool.arena_cpu], rax
    mov rax, [r12 + WsConfig.host_arena_gpu]
    mov [rbx + WsEngine.pool_host + WsPool.arena_gpu], rax
    mov rax, [r12 + WsConfig.slot_bytes]
    mov [rbx + WsEngine.pool_host + WsPool.slot_bytes], rax
    mov eax, [r12 + WsConfig.n_host_slots]
    mov [rbx + WsEngine.pool_host + WsPool.num_slots], eax
    mov dword [rbx + WsEngine.pool_host + WsPool.lru_head], WS_NONE
    mov dword [rbx + WsEngine.pool_host + WsPool.lru_tail], WS_NONE
    shl rax, 5
    add r13, rax

    ; Pool A (GPU VRAM, disabled when mode == SSD_TO_UNIFIED or n_vram_slots == 0)
    mov dword [rbx + WsEngine.pool_vram + WsPool.lru_head], WS_NONE
    mov dword [rbx + WsEngine.pool_vram + WsPool.lru_tail], WS_NONE
    cmp dword [r12 + WsConfig.mode], WS_MODE_SSD_TO_UNIFIED
    je .init_arrays
    mov eax, [r12 + WsConfig.n_vram_slots]
    test eax, eax
    jz .init_arrays
    mov [rbx + WsEngine.pool_vram + WsPool.slots], r13
    mov rax, [r12 + WsConfig.vram_arena_gpu]
    mov [rbx + WsEngine.pool_vram + WsPool.arena_gpu], rax
    mov rax, [r12 + WsConfig.slot_bytes]
    mov [rbx + WsEngine.pool_vram + WsPool.slot_bytes], rax
    mov eax, [r12 + WsConfig.n_vram_slots]
    mov [rbx + WsEngine.pool_vram + WsPool.num_slots], eax

.init_arrays:
    ; Initialize WsRecState[n_records]: host_slot = vram_slot = WS_NONE
    mov r8, [rbx + WsEngine.recs]
    mov ecx, [rbx + WsEngine.n_records]
.rec_init:
    mov qword [r8 + WsRecState.live_va], 0
    mov dword [r8 + WsRecState.host_slot], WS_NONE
    mov dword [r8 + WsRecState.vram_slot], WS_NONE
    mov dword [r8 + WsRecState.hits], 0
    mov dword [r8 + WsRecState.batch_pins], 0
    mov dword [r8 + WsRecState.flags], 0
    mov dword [r8 + WsRecState.total_bytes], 0
    add r8, WsRecState_size
    dec ecx
    jnz .rec_init

    ; Initialize Pool B slots
    mov r8, [rbx + WsEngine.pool_host + WsPool.slots]
    mov ecx, [rbx + WsEngine.pool_host + WsPool.num_slots]
.hs_init:
    mov dword [r8 + WsSlot.rec_id], WS_NONE
    mov dword [r8 + WsSlot.state], WS_SLOT_EMPTY
    mov dword [r8 + WsSlot.pin_cnt], 0
    mov dword [r8 + WsSlot.lru_prev], WS_NONE
    mov dword [r8 + WsSlot.lru_next], WS_NONE
    mov dword [r8 + WsSlot.io_pending], 0
    mov qword [r8 + WsSlot.ticket], 0
    add r8, WsSlot_size
    dec ecx
    jnz .hs_init

    ; Initialize Pool A slots if enabled
    mov ecx, [rbx + WsEngine.pool_vram + WsPool.num_slots]
    test ecx, ecx
    jz .try_uring
    mov r8, [rbx + WsEngine.pool_vram + WsPool.slots]
.vs_init:
    mov dword [r8 + WsSlot.rec_id], WS_NONE
    mov dword [r8 + WsSlot.state], WS_SLOT_EMPTY
    mov dword [r8 + WsSlot.pin_cnt], 0
    mov dword [r8 + WsSlot.lru_prev], WS_NONE
    mov dword [r8 + WsSlot.lru_next], WS_NONE
    mov dword [r8 + WsSlot.io_pending], 0
    mov qword [r8 + WsSlot.ticket], 0
    add r8, WsSlot_size
    dec ecx
    jnz .vs_init

.try_uring:
    ; Enable O_DIRECT alignment handling if WS_CFG_ODIRECT set or any fd has O_DIRECT
    test dword [rbx + WsEngine.cfg_flags], WS_CFG_ODIRECT
    jnz .odirect_on
    mov edi, [rbx + WsEngine.ssd_fd]
    test edi, edi
    js .chk_shard_odirect
    mov eax, WS_SYS_fcntl
    mov esi, WS_F_GETFL
    xor edx, edx
    syscall
    test rax, rax
    js .chk_shard_odirect
    test eax, WS_O_DIRECT
    jnz .odirect_on
.chk_shard_odirect:
    mov r8, [rbx + WsEngine.file_fds]
    test r8, r8
    jz .odirect_done
    mov r9d, [rbx + WsEngine.num_files]
    xor r10d, r10d
.od_shard_lp:
    cmp r10d, r9d
    jae .odirect_done
    mov edi, [r8 + r10*4]
    test edi, edi
    js .od_shard_next
    mov eax, WS_SYS_fcntl
    mov esi, WS_F_GETFL
    xor edx, edx
    syscall
    test rax, rax
    js .od_shard_next
    test eax, WS_O_DIRECT
    jnz .odirect_on
.od_shard_next:
    inc r10d
    jmp .od_shard_lp
.odirect_on:
    mov dword [rbx + WsEngine.odirect], 1
.odirect_done:

    cmp dword [r12 + WsConfig.use_uring], 0
    je .init_ok
    cmp dword [rbx + WsEngine.ssd_fd], 0
    jge .do_uring
    cmp qword [rbx + WsEngine.file_fds], 0
    je .init_ok
    cmp dword [rbx + WsEngine.num_files], 0
    je .init_ok
.do_uring:
    mov rdi, rbx
    call ws_uring_init              ; fallback to pread64 silently on failure

.init_ok:
    xor eax, eax
    pop r13
    pop r12
    pop rbx
    ret

.init_bad:
    mov eax, -1
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; void ws_destroy(WsEngine *ws [rdi])
; Unmaps io_uring rings and closes uring_fd. Caller owns arenas and ssd_fd.
; ============================================================================
ws_destroy:
    push rbx
    mov rbx, rdi

    mov rdi, [rbx + WsEngine.uring_sqes]
    test rdi, rdi
    jz .d_cq
    mov rsi, [rbx + WsEngine.uring_sqes_sz]
    mov eax, WS_SYS_munmap
    syscall
    mov qword [rbx + WsEngine.uring_sqes], 0

.d_cq:
    mov rdi, [rbx + WsEngine.uring_cq_ring]
    test rdi, rdi
    jz .d_sq
    mov rsi, [rbx + WsEngine.uring_cq_ring_sz]
    mov eax, WS_SYS_munmap
    syscall
    mov qword [rbx + WsEngine.uring_cq_ring], 0

.d_sq:
    mov rdi, [rbx + WsEngine.uring_sq_ring]
    test rdi, rdi
    jz .d_fd
    mov rsi, [rbx + WsEngine.uring_sq_ring_sz]
    mov eax, WS_SYS_munmap
    syscall
    mov qword [rbx + WsEngine.uring_sq_ring], 0

.d_fd:
    mov edi, [rbx + WsEngine.uring_fd]
    test edi, edi
    js .d_bounce
    mov eax, WS_SYS_close
    syscall
    mov dword [rbx + WsEngine.uring_fd], -1
.d_bounce:
    mov rdi, [rbx + WsEngine.bounce_buf]
    test rdi, rdi
    jz .d_done
    mov rsi, [rbx + WsEngine.bounce_sz]
    mov eax, WS_SYS_munmap
    syscall
    mov qword [rbx + WsEngine.bounce_buf], 0
    mov qword [rbx + WsEngine.bounce_sz], 0
.d_done:
    pop rbx
    ret

; ============================================================================
; i32 ws_set_rec(WsEngine *ws [rdi], u32 rec_id [esi], const WsRecDesc *desc [rdx])
; Copies 64-byte 4-segment descriptor and computes recs[rec_id].total_bytes =
; max(seg_dst_off[i] + seg_len[i]) across non-empty segments.
; ============================================================================
ws_set_rec:
    cmp esi, [rdi + WsEngine.n_records]
    jae .sr_bad
    mov r8, [rdi + WsEngine.descs]
    mov eax, esi
    shl rax, 6                      ; rec_id * 64
    lea r9, [r8 + rax]
    xor ecx, ecx
.sr_cp:
    mov rax, [rdx + rcx*8]
    mov [r9 + rcx*8], rax
    inc ecx
    cmp ecx, 8
    jb .sr_cp

    ; Compute max(seg_dst_off[i] + seg_len[i]) over 4 segments
    xor r10d, r10d                  ; max_end = 0
    xor ecx, ecx
.sr_span:
    mov eax, [rdx + WsRecDesc.seg_len + rcx*4]
    test eax, eax
    jz .sr_sn
    add eax, [rdx + WsRecDesc.seg_dst_off + rcx*4]
    cmp eax, r10d
    cmova r10d, eax
.sr_sn:
    inc ecx
    cmp ecx, 4
    jb .sr_span

    mov r8, [rdi + WsEngine.recs]
    mov eax, esi
    shl rax, 5
    mov [r8 + rax + WsRecState.total_bytes], r10d
    xor eax, eax
    ret
.sr_bad:
    mov eax, -1
    ret

; ============================================================================
; i32 ws_set_rec_file(WsEngine *ws [rdi], u32 rec_id [esi], u32 file_idx [edx])
; Stores per-record u16 shard index in the upper 16 bits of recs[rec_id].flags.
; ============================================================================
ws_set_rec_file:
    cmp esi, [rdi + WsEngine.n_records]
    jae .srf_bad
    cmp edx, 0xFFFF
    ja .srf_bad
    mov r8, [rdi + WsEngine.recs]
    mov eax, esi
    shl rax, 5
    mov ecx, [r8 + rax + WsRecState.flags]
    and ecx, 0xFFFF
    shl edx, WS_REC_FILE_IDX_SHIFT
    or ecx, edx
    mov [r8 + rax + WsRecState.flags], ecx
    xor eax, eax
    ret
.srf_bad:
    mov eax, -1
    ret

; ============================================================================
; Internal: ws_resolve_rec_fd(WsEngine *ws [rdi], u32 rec_id [esi]) -> i32
; Resolves file_fds[file_idx] when file_fds != NULL && file_idx < num_files,
; otherwise returns ws->ssd_fd.
; ============================================================================
ws_resolve_rec_fd:
    mov r8, [rdi + WsEngine.file_fds]
    test r8, r8
    jz .rfd_default
    mov r9, [rdi + WsEngine.recs]
    mov eax, esi
    shl rax, 5
    mov eax, [r9 + rax + WsRecState.flags]
    shr eax, WS_REC_FILE_IDX_SHIFT
    cmp eax, [rdi + WsEngine.num_files]
    jae .rfd_default
    mov eax, [r8 + rax*4]
    ret
.rfd_default:
    mov eax, [rdi + WsEngine.ssd_fd]
    ret

; ============================================================================
; Internal: ws_ensure_bounce(WsEngine *ws [rdi]) -> void* (0 on mmap failure)
; Lazily allocates a 4 KiB-aligned anonymous bounce buffer:
;   - Normal / unaligned fallback: slot_bytes + 8192
;   - WS_CFG_ODIRECT_BOUNCE + io_uring: 4096-byte header (u32 used_mask @ +0)
;     + 32 * slot_bytes for parallel batched async io_uring O_DIRECT reads!
; ============================================================================
%define WS_ASYNC_BOUNCE_SLOTS   32

ws_ensure_bounce:
    mov rax, [rdi + WsEngine.bounce_buf]
    test rax, rax
    jnz .eb_ok
    push rbx
    mov rbx, rdi
    mov rsi, [rbx + WsEngine.slot_bytes]
    test dword [rbx + WsEngine.cfg_flags], WS_CFG_ODIRECT_BOUNCE
    jz .eb_single
    cmp dword [rbx + WsEngine.uring_fd], 0
    jl .eb_single
    imul rsi, rsi, WS_ASYNC_BOUNCE_SLOTS
    add rsi, WS_PAGE_SIZE           ; +4096 header page (u32 used_mask at +0)
    jmp .eb_do_mmap
.eb_single:
    add rsi, WS_BOUNCE_PAD
.eb_do_mmap:
    mov [rbx + WsEngine.bounce_sz], rsi
    xor edi, edi
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_PRIVATE | WS_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, WS_SYS_mmap
    syscall
    cmp rax, -4095
    jae .eb_fail
    mov [rbx + WsEngine.bounce_buf], rax
    mov qword [rax], 0              ; clear used_mask
    pop rbx
    ret
.eb_fail:
    mov qword [rbx + WsEngine.bounce_sz], 0
    xor eax, eax
    pop rbx
.eb_ok:
    ret

; ============================================================================
; i32 ws_preload_host(WsEngine *ws [rdi], u32 rec_id [esi], u32 host_slot [edx])
; Mode 1 helper: registers an already-loaded Pool B GTT slot as READY and
; permanent (WS_REC_HOST_PERMANENT), advancing pool_host.free_next if needed.
; ============================================================================
ws_preload_host:
    push rbx
    push r12
    mov rbx, rdi
    mov r12d, esi

    cmp esi, [rbx + WsEngine.n_records]
    jae .pl_bad
    cmp edx, [rbx + WsEngine.pool_host + WsPool.num_slots]
    jae .pl_bad

    ; Mark record permanent in Pool B
    mov r8, [rbx + WsEngine.recs]
    mov eax, esi
    shl rax, 5
    or dword [r8 + rax + WsRecState.flags], WS_REC_HOST_PERMANENT

    ; Bind slot edx -> rec_id, state = READY
    mov r8, [rbx + WsEngine.pool_host + WsPool.slots]
    mov eax, edx
    shl rax, 5
    lea r9, [r8 + rax]
    mov [r9 + WsSlot.rec_id], esi
    mov dword [r9 + WsSlot.state], WS_SLOT_READY
    mov dword [r9 + WsSlot.pin_cnt], 0
    mov dword [r9 + WsSlot.io_pending], 0

    ; Advance free_next past edx so dynamic allocation does not collide
    lea eax, [edx + 1]
    cmp eax, [rbx + WsEngine.pool_host + WsPool.free_next]
    jbe .pl_fn_ok
    mov [rbx + WsEngine.pool_host + WsPool.free_next], eax
.pl_fn_ok:
    inc dword [rbx + WsEngine.pool_host + WsPool.ready_cnt]

    ; Bind record -> host_slot
    mov r8, [rbx + WsEngine.recs]
    mov eax, r12d
    shl rax, 5
    mov [r8 + rax + WsRecState.host_slot], edx

    ; Link into LRU (permanent flag prevents eviction)
    lea rdi, [rbx + WsEngine.pool_host]
    mov esi, edx
    call ws_lru_push_head

    ; Update live_va and ptr_table
    mov rdi, rbx
    mov esi, r12d
    call ws_update_live_va

    xor eax, eax
    pop r12
    pop rbx
    ret
.pl_bad:
    mov eax, -1
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: ws_ssd_queue_seg(WsEngine *ws [rdi], u32 host_slot [esi],
;                            u64 file_off [rdx], void *dst_cpu [rcx],
;                            u32 len [r8d], i32 fd [r9d]) -> i32
; Queues one SSD read via io_uring (preferred) or synchronous pread64 fallback.
; When O_DIRECT is active:
;   - 4 KiB-aligned (file_off, len, dst_cpu) takes zero-copy direct io_uring/pread64
;   - Unaligned segment uses outward 4 KiB-aligned pread64 into per-engine bounce
;     buffer (slot_bytes + 8192) and rep movsb into dst_cpu.
; Returns 0 if async io_uring SQE queued, 1 if completed synchronously, -1 on error.
; ============================================================================
ws_ssd_queue_seg:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40                     ; [0]=bounce, [8]=lead, [16]=min_need, [24]=al_off, [32]=al_len
    mov rbx, rdi
    mov ebp, r9d                    ; resolved fd
    mov r12d, esi                   ; host_slot
    mov r13, rdx                    ; file_off
    mov r14, rcx                    ; dst_cpu
    mov r15d, r8d                   ; len

    inc qword [rbx + WsEngine.stats + WsStats.ssd_reads]
    mov eax, r15d
    add [rbx + WsEngine.stats + WsStats.ssd_bytes], rax

    cmp dword [rbx + WsEngine.odirect], 0
    je .direct_io
    test dword [rbx + WsEngine.cfg_flags], WS_CFG_ODIRECT_BOUNCE
    jz .chk_4k_align
    ; If host_slot has an assigned async anonymous bounce slot (ticket != 0),
    ; dst_cpu is ALREADY in anonymous RAM -> allow zero-copy async io_uring!
    mov r8, [rbx + WsEngine.pool_host + WsPool.slots]
    mov eax, r12d
    shl rax, 5
    cmp qword [r8 + rax + WsSlot.ticket], 0
    je .odirect_bounce
.chk_4k_align:
    ; Zero-copy iff (file_off & 4095) == 0 && (len & 4095) == 0 && (dst_cpu & 4095) == 0
    mov rax, r13
    or rax, r14
    mov ecx, r15d
    or rax, rcx
    test rax, WS_PAGE_MASK
    jnz .odirect_bounce

.direct_io:
    cmp dword [rbx + WsEngine.uring_fd], 0
    jl .use_pread

    ; Check SQ ring space: if full, flush pending SQEs first
    mov r9, [rbx + WsEngine.uring_sq_tail]
    mov eax, [r9]
    mov r10, [rbx + WsEngine.uring_sq_head]
    mov ecx, [r10]
    sub eax, ecx
    cmp eax, [rbx + WsEngine.uring_sq_entries]
    jb .sq_has_room
    ; Flush SQ and wait for at least 1 event
    mov edi, [rbx + WsEngine.uring_fd]
    mov esi, [rbx + WsEngine.uring_pending_sq]
    mov edx, 1
    mov r10d, IORING_ENTER_GETEVENTS
    xor r8d, r8d
    xor r9d, r9d
    mov eax, WS_SYS_io_uring_enter
    syscall
    mov dword [rbx + WsEngine.uring_pending_sq], 0
    mov rdi, rbx
    call ws_poll

.sq_has_room:
    mov r9, [rbx + WsEngine.uring_sq_tail]
    mov eax, [r9]                   ; tail
    mov ecx, [rbx + WsEngine.uring_sq_mask]
    and ecx, eax                    ; idx = tail & sq_mask
    mov r10, [rbx + WsEngine.uring_sqes]
    mov edx, ecx
    shl rdx, 6                      ; idx * 64
    lea r11, [r10 + rdx]            ; sqe ptr

    ; Zero SQE (8 qwords)
    xor r8d, r8d
    mov [r11 + 0x00], r8
    mov [r11 + 0x08], r8
    mov [r11 + 0x10], r8
    mov [r11 + 0x18], r8
    mov [r11 + 0x20], r8
    mov [r11 + 0x28], r8
    mov [r11 + 0x30], r8
    mov [r11 + 0x38], r8

    ; Populate IORING_OP_READ SQE
    mov byte [r11 + 0x00], IORING_OP_READ
    mov [r11 + 0x04], ebp           ; resolved fd
    mov [r11 + 0x08], r13           ; off
    mov [r11 + 0x10], r14           ; addr
    mov [r11 + 0x18], r15d          ; len
    mov r8d, r12d
    mov [r11 + 0x20], r8            ; user_data = host_slot

    ; Write sq_array[idx] = idx and advance sq_tail with release semantics
    mov r10, [rbx + WsEngine.uring_sq_array]
    mov [r10 + rcx*4], ecx
    sfence
    inc eax
    mov [r9], eax
    inc dword [rbx + WsEngine.uring_pending_sq]
    inc dword [rbx + WsEngine.uring_inflight]

    xor eax, eax                    ; 0 = async queued
    jmp .seg_ret

.use_pread:
    ; Loop pread64 until all r15d bytes read
    xor r9d, r9d                    ; done = 0
.pr_loop:
    cmp r9d, r15d
    jae .pr_ok
    mov eax, WS_SYS_pread64
    mov edi, ebp                    ; resolved fd
    lea rsi, [r14 + r9]
    mov edx, r15d
    sub edx, r9d
    lea r10, [r13 + r9]
    syscall
    cmp rax, -4                     ; EINTR
    je .pr_loop
    test rax, rax
    jle .pr_err
    add r9, rax
    jmp .pr_loop
.pr_ok:
    mov eax, 1                      ; 1 = synchronous complete
    jmp .seg_ret

.odirect_bounce:
    ; Unaligned O_DIRECT segment: outward 4 KiB-aligned read into bounce_buf, then rep movsb
    mov rdi, rbx
    call ws_ensure_bounce
    test rax, rax
    jz .pr_err
    ; Skip 4 KiB header page if bounce_buf is multi-slot async bounce pool
    mov rcx, [rbx + WsEngine.slot_bytes]
    add rcx, WS_BOUNCE_PAD
    cmp [rbx + WsEngine.bounce_sz], rcx
    jbe .ob_base_ok
    add rax, WS_PAGE_SIZE
.ob_base_ok:
    mov [rsp + 0], rax              ; bounce_buf

    mov r10, r13
    and r10, -WS_PAGE_SIZE          ; aligned_off
    mov [rsp + 24], r10
    mov r11, r13
    and r11, WS_PAGE_MASK           ; lead
    mov [rsp + 8], r11
    mov ecx, r15d                   ; seg_len (zero-extended)
    lea rdx, [r11 + rcx]            ; min_needed = lead + seg_len
    mov [rsp + 16], rdx
    lea rax, [rdx + WS_PAGE_MASK]
    and rax, -WS_PAGE_SIZE          ; aligned_len = align4k(lead + seg_len)
    cmp rax, [rbx + WsEngine.bounce_sz]
    ja .pr_err
    mov [rsp + 32], rax

    xor r9d, r9d                    ; done = 0
.ob_loop:
    cmp r9, [rsp + 16]              ; done >= lead + seg_len?
    jae .ob_copy
    mov rdx, [rsp + 32]
    sub rdx, r9                     ; rem = aligned_len - done
    mov rsi, [rsp + 0]
    add rsi, r9                     ; buf = bounce_buf + done
    mov r10, [rsp + 24]
    add r10, r9                     ; off = aligned_off + done
    mov edi, ebp                    ; resolved fd
    mov eax, WS_SYS_pread64
    syscall
    cmp rax, -4                     ; EINTR
    je .ob_loop
    test rax, rax
    jle .pr_err
    add r9, rax
    jmp .ob_loop

.ob_copy:
    mov rdi, r14                    ; dst_cpu
    mov rsi, [rsp + 0]
    add rsi, [rsp + 8]              ; bounce_buf + lead
    mov ecx, r15d                   ; seg_len
    cld
    mov edx, ecx
    shr ecx, 3
    rep movsq
    mov ecx, edx
    and ecx, 7
    rep movsb
    mov eax, 1                      ; 1 = synchronous complete
    jmp .seg_ret

.pr_err:
    mov eax, -1
.seg_ret:
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: ws_host_slot_complete(WsEngine *ws [rdi], u32 host_slot [esi])
; Decrements io_pending on a LOADING Pool B slot; when 0, transitions
; LOADING -> READY, drops the SSD I/O pin, links MRU, and updates live_va.
; ============================================================================
ws_host_slot_complete:
    push rbx
    push r12
    mov rbx, rdi
    mov r12d, esi

    mov r8, [rbx + WsEngine.pool_host + WsPool.slots]
    mov eax, esi
    shl rax, 5
    lea r9, [r8 + rax]
    cmp dword [r9 + WsSlot.state], WS_SLOT_LOADING
    jne .hsc_done
    dec dword [r9 + WsSlot.io_pending]
    jnz .hsc_done

    ; Transition LOADING -> READY
    ; If async O_DIRECT bounce slot was used (ticket = b_idx + 1), copy to Pool B GTT and free it!
    mov rax, [r9 + WsSlot.ticket]
    test rax, rax
    jz .hsc_no_bounce
    dec eax                         ; b_idx (0..31)
    mov qword [r9 + WsSlot.ticket], 0
    push rcx
    push rsi
    push rdi
    push r9
    mov r10, [rbx + WsEngine.bounce_buf]
    mov ecx, eax
    mov edx, 1
    shl edx, cl
    not edx
    and [r10], edx                  ; free bit b_idx in used_mask

    mov rdx, [rbx + WsEngine.pool_host + WsPool.slot_bytes]
    mov esi, eax
    imul rsi, rdx
    lea rsi, [r10 + WS_PAGE_SIZE + rsi] ; src = bounce_buf + 4096 + b_idx * slot_bytes

    mov edi, r12d
    imul rdi, rdx
    add rdi, [rbx + WsEngine.pool_host + WsPool.arena_cpu] ; dst = Pool B GTT slot

    mov eax, [r9 + WsSlot.rec_id]
    mov r11, [rbx + WsEngine.recs]
    shl rax, 5
    mov ecx, [r11 + rax + WsRecState.total_bytes]
    test ecx, ecx
    jnz .hsc_cp_go
    mov rcx, rdx
.hsc_cp_go:
    cld
    mov eax, ecx
    shr ecx, 3
    rep movsq
    mov ecx, eax
    and ecx, 7
    rep movsb
    sfence
    pop r9
    pop rdi
    pop rsi
    pop rcx

.hsc_no_bounce:
    mov dword [r9 + WsSlot.state], WS_SLOT_READY
    dec dword [rbx + WsEngine.pool_host + WsPool.loading_cnt]
    inc dword [rbx + WsEngine.pool_host + WsPool.ready_cnt]
    ; Release the SSD I/O pin
    dec dword [r9 + WsSlot.pin_cnt]

    lea rdi, [rbx + WsEngine.pool_host]
    mov esi, r12d
    call ws_lru_push_head

    mov r8, [rbx + WsEngine.pool_host + WsPool.slots]
    mov eax, r12d
    shl rax, 5
    mov esi, [r8 + rax + WsSlot.rec_id]
    cmp esi, WS_NONE
    je .hsc_done
    mov rdi, rbx
    call ws_update_live_va

.hsc_done:
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: ws_release_host_slot(WsEngine *ws [rdi], u32 rec_id [esi])
; Exclusive Pool A / Pool B hierarchy (Mode 2 SSD->RAM->VRAM only):
; Once rec_id is READY in Pool A VRAM and its Pool B slot has pin_cnt == 0
; (and is not permanent), immediately free the Pool B slot back to EMPTY so
; Pool B never wastes RAM holding duplicates of VRAM-resident experts.
; ============================================================================
ws_release_host_slot:
    cmp dword [rdi + WsEngine.mode], WS_MODE_SSD_TO_RAM_TO_VRAM
    jne .rhs_done
    mov r8, [rdi + WsEngine.recs]
    mov eax, esi
    shl rax, 5
    lea r9, [r8 + rax]
    test dword [r9 + WsRecState.flags], WS_REC_HOST_PERMANENT
    jnz .rhs_done
    mov ecx, [r9 + WsRecState.vram_slot]
    cmp ecx, WS_NONE
    je .rhs_done
    mov r10, [rdi + WsEngine.pool_vram + WsPool.slots]
    mov eax, ecx
    shl rax, 5
    cmp dword [r10 + rax + WsSlot.state], WS_SLOT_READY
    jne .rhs_done
    mov edx, [r9 + WsRecState.host_slot]
    cmp edx, WS_NONE
    je .rhs_done
    mov r11, [rdi + WsEngine.pool_host + WsPool.slots]
    mov eax, edx
    shl rax, 5
    lea r10, [r11 + rax]
    cmp dword [r10 + WsSlot.state], WS_SLOT_READY
    jne .rhs_done
    cmp dword [r10 + WsSlot.pin_cnt], 0
    jne .rhs_done

    push rbx
    push r12
    push r13
    mov rbx, rdi                    ; ws
    mov r12d, edx                   ; host_slot
    mov r13, r9                     ; &recs[rec_id]

    lea rdi, [rbx + WsEngine.pool_host]
    mov esi, r12d
    call ws_lru_remove

    mov r11, [rbx + WsEngine.pool_host + WsPool.slots]
    mov eax, r12d
    shl rax, 5
    lea r10, [r11 + rax]
    mov dword [r10 + WsSlot.rec_id], WS_NONE
    mov dword [r10 + WsSlot.state], WS_SLOT_EMPTY
    mov dword [r10 + WsSlot.io_pending], 0
    mov qword [r10 + WsSlot.ticket], 0
    dec dword [rbx + WsEngine.pool_host + WsPool.ready_cnt]
    mov dword [r13 + WsRecState.host_slot], WS_NONE

    pop r13
    pop r12
    pop rbx
.rhs_done:
    ret

; ============================================================================
; u32 ws_poll(WsEngine *ws [rdi])
; Non-blocking retirement of completed io_uring CQEs (Pool B) and completed
; GPU H2D copy tickets (Pool A). Returns total completions retired.
; ============================================================================
ws_poll:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi
    xor r12d, r12d                  ; retired count

    ; 1. Drain io_uring CQ ring
    cmp dword [rbx + WsEngine.uring_fd], 0
    jl .poll_vram
    mov r8, [rbx + WsEngine.uring_cq_head]
    mov r9, [rbx + WsEngine.uring_cq_tail]
    mov r13d, [r8]                  ; cq_head
    mov r14d, [r9]                  ; cq_tail
    lfence
.cq_loop:
    cmp r13d, r14d
    je .cq_commit
    mov eax, r13d
    and eax, [rbx + WsEngine.uring_cq_mask]
    shl rax, 4                      ; cqe * 16
    mov r10, [rbx + WsEngine.uring_cqes]
    mov esi, [r10 + rax + 0x00]     ; user_data = host_slot
    dec dword [rbx + WsEngine.uring_inflight]
    mov rdi, rbx
    call ws_host_slot_complete
    inc r12d
    inc r13d
    jmp .cq_loop
.cq_commit:
    mov r8, [rbx + WsEngine.uring_cq_head]
    mov [r8], r13d

.poll_vram:
    ; 2. Retire completed Pool A (VRAM) H2D copies in O(inflight) via intrusive loading list
    ;    (pool_vram.arena_cpu: lo32 = head+1, hi32 = tail+1, 0 = empty; WsSlot.io_pending = next).
    cmp dword [rbx + WsEngine.pool_vram + WsPool.loading_cnt], 0
    je .poll_done
    mov rax, [rbx + WsEngine.copy_done]
    test rax, rax
    jz .poll_done
    mov rdi, [rbx + WsEngine.copy_ctx]
    call rax
    mov r13, rax                    ; done_ticket

    mov r14d, [rbx + WsEngine.pool_vram + WsPool.arena_cpu]
    test r14d, r14d
    jz .poll_done
    dec r14d                        ; cur slot idx
    mov r15d, WS_NONE               ; prev slot idx
.vr_loop:
    cmp r14d, WS_NONE
    je .poll_done
    mov r8, [rbx + WsEngine.pool_vram + WsPool.slots]
    mov eax, r14d
    shl rax, 5
    lea r9, [r8 + rax]
    mov ebp, [r9 + WsSlot.io_pending] ; next slot idx in loading list
    cmp dword [r9 + WsSlot.state], WS_SLOT_LOADING
    jne .vr_advance
    mov rcx, [r9 + WsSlot.ticket]
    cmp rcx, r13
    ja .vr_advance

    ; Unlink r14d from Pool A loading list
    cmp r15d, WS_NONE
    jne .vr_unlink_mid
    cmp ebp, WS_NONE
    jne .vr_new_head
    mov qword [rbx + WsEngine.pool_vram + WsPool.arena_cpu], 0
    jmp .vr_unlinked
.vr_new_head:
    lea eax, [ebp + 1]
    mov [rbx + WsEngine.pool_vram + WsPool.arena_cpu], eax
    jmp .vr_unlinked
.vr_unlink_mid:
    mov eax, r15d
    shl rax, 5
    mov [r8 + rax + WsSlot.io_pending], ebp
    cmp ebp, WS_NONE
    jne .vr_unlinked
    lea eax, [r15d + 1]
    mov [rbx + WsEngine.pool_vram + WsPool.arena_cpu + 4], eax
.vr_unlinked:
    mov dword [r9 + WsSlot.io_pending], 0

    ; Transition Pool A slot LOADING -> READY
    mov dword [r9 + WsSlot.state], WS_SLOT_READY
    dec dword [rbx + WsEngine.pool_vram + WsPool.loading_cnt]
    inc dword [rbx + WsEngine.pool_vram + WsPool.ready_cnt]
    ; Drop H2D destination pin on Pool A slot
    dec dword [r9 + WsSlot.pin_cnt]

    ; Link into Pool A LRU
    lea rdi, [rbx + WsEngine.pool_vram]
    mov esi, r14d
    call ws_lru_push_head

    ; Drop H2D source pin on owning record's Pool B slot and update live_va
    mov r8, [rbx + WsEngine.pool_vram + WsPool.slots]
    mov eax, r14d
    shl rax, 5
    mov esi, [r8 + rax + WsSlot.rec_id]
    cmp esi, WS_NONE
    je .vr_inc
    mov r10, [rbx + WsEngine.recs]
    mov eax, esi
    shl rax, 5
    mov ecx, [r10 + rax + WsRecState.host_slot]
    cmp ecx, WS_NONE
    je .vr_upd
    mov r11, [rbx + WsEngine.pool_host + WsPool.slots]
    mov edx, ecx
    shl rdx, 5
    dec dword [r11 + rdx + WsSlot.pin_cnt]
.vr_upd:
    push rsi
    mov rdi, rbx
    call ws_update_live_va
    pop rsi
    mov rdi, rbx
    call ws_release_host_slot
.vr_inc:
    inc r12d
    mov r14d, ebp                   ; cur = next (prev unchanged)
    jmp .vr_loop

.vr_advance:
    mov r15d, r14d                  ; prev = cur
    mov r14d, ebp                   ; cur = next
    jmp .vr_loop

.poll_done:
    mov eax, r12d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: ws_try_promote_vram(WsEngine *ws [rdi], u32 rec_id [esi]) -> i32
; Promotes a Pool B READY record into Pool A VRAM via copy_submit.
; Returns 1 if promotion submitted, 0 if skipped/backpressure/already in Pool A.
; ============================================================================
ws_try_promote_vram:
    push rbx
    push r12
    push r13
    push r14
    mov rbx, rdi
    mov r12d, esi

    cmp dword [rbx + WsEngine.pool_vram + WsPool.num_slots], 0
    je .pr_skip
    cmp qword [rbx + WsEngine.copy_submit], 0
    je .pr_skip

    mov r8, [rbx + WsEngine.recs]
    mov eax, r12d
    shl rax, 5
    lea r9, [r8 + rax]
    cmp dword [r9 + WsRecState.vram_slot], WS_NONE
    jne .pr_skip                    ; already resident or promoting
    mov r13d, [r9 + WsRecState.host_slot]
    cmp r13d, WS_NONE
    je .pr_skip
    mov r10, [rbx + WsEngine.pool_host + WsPool.slots]
    mov eax, r13d
    shl rax, 5
    cmp dword [r10 + rax + WsSlot.state], WS_SLOT_READY
    jne .pr_skip

    ; Allocate a Pool A VRAM slot
    mov rdi, rbx
    lea rsi, [rbx + WsEngine.pool_vram]
    mov edx, 1
    call ws_pool_alloc_slot
    test eax, eax
    js .pr_skip
    mov r14d, eax                   ; vram_slot

    ; Copy length = min(align16(recs[rec_id].total_bytes), slot_bytes)
    mov r8, [rbx + WsEngine.recs]
    mov eax, r12d
    shl rax, 5
    mov ecx, [r8 + rax + WsRecState.total_bytes]
    test ecx, ecx
    jnz .pr_round16
    mov rcx, [rbx + WsEngine.slot_bytes]
    jmp .pr_len_ok
.pr_round16:
    add rcx, 15
    and rcx, -16
    mov rax, [rbx + WsEngine.slot_bytes]
    cmp rcx, rax
    cmova rcx, rax
.pr_len_ok:
    mov r8, rcx                     ; copy bytes

    ; Compute src_gpu_va (Pool B) and dst_gpu_va (Pool A)
    mov rax, [rbx + WsEngine.pool_host + WsPool.slot_bytes]
    mov esi, r13d
    imul rsi, rax
    add rsi, [rbx + WsEngine.pool_host + WsPool.arena_gpu]

    mov edx, r14d
    imul rdx, rax
    add rdx, [rbx + WsEngine.pool_vram + WsPool.arena_gpu]

    ; Call copy_submit(copy_ctx, src_va, dst_va, bytes)
    mov rdi, [rbx + WsEngine.copy_ctx]
    mov rcx, r8                     ; arg4 = bytes
    push r8                         ; save bytes
    mov rax, [rbx + WsEngine.copy_submit]
    call rax
    pop r8
    test rax, rax
    jz .pr_skip                     ; backpressure (slot still EMPTY)

    ; Commit Pool A slot state: EMPTY -> LOADING (pin = 1 for H2D dst)
    mov r10, [rbx + WsEngine.pool_vram + WsPool.slots]
    mov ecx, r14d
    shl rcx, 5
    lea r11, [r10 + rcx]
    mov [r11 + WsSlot.rec_id], r12d
    mov dword [r11 + WsSlot.state], WS_SLOT_LOADING
    mov dword [r11 + WsSlot.pin_cnt], 1
    mov dword [r11 + WsSlot.io_pending], WS_NONE
    mov [r11 + WsSlot.ticket], rax
    inc dword [rbx + WsEngine.pool_vram + WsPool.loading_cnt]

    ; Append r14d to Pool A O(inflight) intrusive loading list
    mov rdx, [rbx + WsEngine.pool_vram + WsPool.arena_cpu]
    test rdx, rdx
    jnz .pr_list_append
    lea ecx, [r14d + 1]
    mov rdx, rcx
    shl rdx, 32
    or rcx, rdx
    mov [rbx + WsEngine.pool_vram + WsPool.arena_cpu], rcx
    jmp .pr_list_done
.pr_list_append:
    shr rdx, 32
    dec edx                         ; old tail slot idx
    shl rdx, 5
    mov [r10 + rdx + WsSlot.io_pending], r14d
    lea ecx, [r14d + 1]
    mov [rbx + WsEngine.pool_vram + WsPool.arena_cpu + 4], ecx
.pr_list_done:

    ; Pin Pool B source slot until H2D copy completes
    mov r10, [rbx + WsEngine.pool_host + WsPool.slots]
    mov ecx, r13d
    shl rcx, 5
    inc dword [r10 + rcx + WsSlot.pin_cnt]

    ; Bind record -> vram_slot
    mov r10, [rbx + WsEngine.recs]
    mov ecx, r12d
    shl rcx, 5
    mov [r10 + rcx + WsRecState.vram_slot], r14d

    inc qword [rbx + WsEngine.stats + WsStats.h2d_copies]
    add [rbx + WsEngine.stats + WsStats.h2d_bytes], r8

    mov eax, 1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.pr_skip:
    xor eax, eax
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; i32 ws_prefetch_batch(WsEngine *ws [rdi], const u32 *rec_ids [rsi],
;                       u32 count [edx], u32 flags [ecx])
; Pins every record in rec_ids, queues SSD reads (Pool B misses) and/or H2D
; promotions (Pool A misses), then flushes io_uring + copy queue once.
; Returns 0 on success, -1 if a pool is completely full of pinned slots.
; ============================================================================
ws_prefetch_batch:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32                     ; [0]=idx, [8]=h2d_queued, [16]=flags, [24]=rec_fd
    mov rbx, rdi
    mov r12, rsi                    ; rec_ids
    mov r13d, edx                   ; count
    mov [rsp + 16], rcx             ; flags
    mov dword [rsp + 0], 0
    mov dword [rsp + 8], 0

    ; Retire any completed work first
    mov rdi, rbx
    call ws_poll

.pb_loop:
    mov eax, [rsp + 0]
    cmp eax, r13d
    jae .pb_flush
    mov r14d, [r12 + rax*4]         ; rec_id
    cmp r14d, [rbx + WsEngine.n_records]
    jae .pb_err

    mov r8, [rbx + WsEngine.recs]
    mov eax, r14d
    shl rax, 5
    lea r15, [r8 + rax]             ; r15 = &recs[rec_id]

    ; Deduplicate within active pinned batch: if already pinned, just bump batch_pins
    cmp dword [r15 + WsRecState.batch_pins], 0
    je .pb_first_pin
    inc dword [r15 + WsRecState.batch_pins]
    jmp .pb_next

.pb_first_pin:
    inc dword [r15 + WsRecState.hits]
    mov dword [r15 + WsRecState.batch_pins], 1

    ; Case 1: Pool A (VRAM) enabled & present?
    cmp dword [rbx + WsEngine.pool_vram + WsPool.num_slots], 0
    je .pb_check_host
    mov ecx, [r15 + WsRecState.vram_slot]
    cmp ecx, WS_NONE
    je .pb_vram_miss
    mov r8, [rbx + WsEngine.pool_vram + WsPool.slots]
    mov eax, ecx
    shl rax, 5
    lea r9, [r8 + rax]
    cmp dword [r9 + WsSlot.state], WS_SLOT_READY
    je .pb_vram_ready
    ; Pool A slot is still LOADING: if ALLOW_DIRECT_GTT && !FORCE_VRAM and Pool B is READY,
    ; serve Pool B GTT VA immediately and pin Pool B instead of blocking on H2D.
    mov eax, [rsp + 16]
    test eax, WS_FLAG_FORCE_VRAM
    jnz .pb_pin_vram_loading
    test eax, WS_FLAG_ALLOW_DIRECT_GTT
    jz .pb_pin_vram_loading
    mov edx, [r15 + WsRecState.host_slot]
    cmp edx, WS_NONE
    je .pb_pin_vram_loading
    mov r10, [rbx + WsEngine.pool_host + WsPool.slots]
    mov eax, edx
    shl rax, 5
    cmp dword [r10 + rax + WsSlot.state], WS_SLOT_READY
    jne .pb_pin_vram_loading
    inc dword [r10 + rax + WsSlot.pin_cnt]
    or dword [r15 + WsRecState.flags], WS_REC_PIN_HOST_BIT
    inc qword [rbx + WsEngine.stats + WsStats.direct_gtt_reads]
    jmp .pb_next
.pb_pin_vram_loading:
    inc dword [r9 + WsSlot.pin_cnt] ; active compute pin on Pool A slot
    and dword [r15 + WsRecState.flags], ~WS_REC_PIN_HOST_BIT
    jmp .pb_next
.pb_vram_ready:
    inc dword [r9 + WsSlot.pin_cnt] ; active compute pin on Pool A slot
    and dword [r15 + WsRecState.flags], ~WS_REC_PIN_HOST_BIT
    inc qword [rbx + WsEngine.stats + WsStats.vram_hits]
    lea rdi, [rbx + WsEngine.pool_vram]
    mov esi, ecx
    call ws_lru_touch
    jmp .pb_next

.pb_vram_miss:
    inc qword [rbx + WsEngine.stats + WsStats.vram_misses]

.pb_check_host:
    ; Case 2: Pool B (Host / Unified RAM)
    mov ecx, [r15 + WsRecState.host_slot]
    cmp ecx, WS_NONE
    je .pb_host_miss
    mov r8, [rbx + WsEngine.pool_host + WsPool.slots]
    mov eax, ecx
    shl rax, 5
    lea r9, [r8 + rax]
    inc dword [r9 + WsSlot.pin_cnt] ; active compute pin on Pool B slot
    cmp dword [r9 + WsSlot.state], WS_SLOT_READY
    jne .pb_next                    ; SSD read already in flight

    inc qword [rbx + WsEngine.stats + WsStats.host_hits]
    lea rdi, [rbx + WsEngine.pool_host]
    mov esi, ecx
    call ws_lru_touch

    ; Decide whether to promote Pool B -> Pool A
    cmp dword [rbx + WsEngine.pool_vram + WsPool.num_slots], 0
    je .pb_next
    mov eax, [rsp + 16]             ; flags
    test eax, WS_FLAG_NO_PROMOTE
    jnz .pb_direct_gtt
    test eax, WS_FLAG_FORCE_VRAM
    jnz .pb_do_promote
    mov ecx, [r15 + WsRecState.hits]
    cmp ecx, [rbx + WsEngine.promote_thresh]
    jae .pb_do_promote
.pb_direct_gtt:
    inc qword [rbx + WsEngine.stats + WsStats.direct_gtt_reads]
    jmp .pb_next

.pb_do_promote:
    mov rdi, rbx
    mov esi, r14d
    call ws_try_promote_vram
    test eax, eax
    jz .pb_direct_gtt
    ; When ALLOW_DIRECT_GTT && !FORCE_VRAM, keep compute pin on Pool B so ws_wait_batch can
    ; return Pool B GTT VA immediately without spinning on the async H2D promotion ticket.
    mov eax, [rsp + 16]
    test eax, WS_FLAG_FORCE_VRAM
    jnz .pb_pin_vram_new
    test eax, WS_FLAG_ALLOW_DIRECT_GTT
    jz .pb_pin_vram_new
    or dword [r15 + WsRecState.flags], WS_REC_PIN_HOST_BIT
    inc qword [rbx + WsEngine.stats + WsStats.direct_gtt_reads]
    inc dword [rsp + 8]             ; h2d_queued++
    jmp .pb_next
.pb_pin_vram_new:
    ; Move compute pin from Pool B slot onto new Pool A slot
    and dword [r15 + WsRecState.flags], ~WS_REC_PIN_HOST_BIT
    mov ecx, [r15 + WsRecState.vram_slot]
    mov r8, [rbx + WsEngine.pool_vram + WsPool.slots]
    mov eax, ecx
    shl rax, 5
    inc dword [r8 + rax + WsSlot.pin_cnt]
    mov ecx, [r15 + WsRecState.host_slot]
    mov r8, [rbx + WsEngine.pool_host + WsPool.slots]
    mov eax, ecx
    shl rax, 5
    dec dword [r8 + rax + WsSlot.pin_cnt]
    inc dword [rsp + 8]             ; h2d_queued++
    jmp .pb_next

.pb_host_miss:
    ; Pool B miss: resolve per-record fd (shard table or single ssd_fd)
    mov rdi, rbx
    mov esi, r14d
    call ws_resolve_rec_fd
    test eax, eax
    js .pb_err
    mov [rsp + 24], eax             ; resolved fd
    inc qword [rbx + WsEngine.stats + WsStats.host_misses]

    mov rdi, rbx
    lea rsi, [rbx + WsEngine.pool_host]
    xor edx, edx
    call ws_pool_alloc_slot
    test eax, eax
    js .pb_err
    mov ecx, eax                    ; new host_slot

    ; Transition Pool B slot: EMPTY -> LOADING (pin = 2: 1 SSD I/O + 1 compute)
    mov r8, [rbx + WsEngine.pool_host + WsPool.slots]
    mov eax, ecx
    shl rax, 5
    lea r9, [r8 + rax]
    mov [r9 + WsSlot.rec_id], r14d
    mov dword [r9 + WsSlot.state], WS_SLOT_LOADING
    mov dword [r9 + WsSlot.pin_cnt], 2
    mov [r15 + WsRecState.host_slot], ecx
    inc dword [rbx + WsEngine.pool_host + WsPool.loading_cnt]

    ; Count non-empty segments (1..4) in 64-byte WsRecDesc
    mov r10, [rbx + WsEngine.descs]
    mov eax, r14d
    shl rax, 6                      ; rec_id * 64
    lea r11, [r10 + rax]
    xor edx, edx                    ; n_segs = 0
    xor eax, eax
.pb_cnt_seg:
    cmp dword [r11 + WsRecDesc.seg_len + rax*4], 0
    je .pb_cnt_next
    inc edx
.pb_cnt_next:
    inc eax
    cmp eax, 4
    jb .pb_cnt_seg
    test edx, edx
    jz .pb_err
    mov [r9 + WsSlot.io_pending], edx

    ; Compute slot CPU base = host_arena_cpu + host_slot * slot_bytes
    ; In WS_CFG_ODIRECT_BOUNCE + io_uring mode, allocate an async anonymous bounce
    ; slot (0..31) so all segments of this batch read in parallel via io_uring!
    mov qword [r9 + WsSlot.ticket], 0
    mov rax, [rbx + WsEngine.pool_host + WsPool.slot_bytes]
    mov edx, ecx
    imul rdx, rax
    add rdx, [rbx + WsEngine.pool_host + WsPool.arena_cpu]

    test dword [rbx + WsEngine.cfg_flags], WS_CFG_ODIRECT_BOUNCE
    jz .pb_dst_ready
    cmp dword [rbx + WsEngine.uring_fd], 0
    jl .pb_dst_ready
    push rcx
    push rdx
    push r9
    push r11
    mov rdi, rbx
    call ws_ensure_bounce
    pop r11
    pop r9
    pop rdx
    pop rcx
    test rax, rax
    jz .pb_dst_ready
    mov edi, [rax]                  ; used_mask
    not edi                         ; free_mask
    test edi, edi
    jz .pb_dst_ready                ; all 32 slots busy -> sync fallback
    bsf edi, edi                    ; b_idx (0..31)
    mov esi, 1
    push rcx
    mov ecx, edi
    shl esi, cl
    pop rcx
    or [rax], esi                   ; mark b_idx used
    lea esi, [edi + 1]
    mov [r9 + WsSlot.ticket], rsi   ; store b_idx + 1 on Pool B slot
    mov rdx, [rbx + WsEngine.pool_host + WsPool.slot_bytes]
    imul rdx, rdi
    lea rdx, [rax + WS_PAGE_SIZE + rdx] ; io_dst = bounce_buf + 4096 + b_idx * slot_bytes

.pb_dst_ready:
    mov eax, [rsp + 24]             ; resolved fd
    sub rsp, 48                     ; [0]=desc, [8]=host_slot, [16]=slot_cpu, [24]=seg_idx, [32]=fd
    mov [rsp + 0], r11
    mov [rsp + 8], rcx
    mov [rsp + 16], rdx
    mov qword [rsp + 24], 0
    mov [rsp + 32], eax

.pb_seg_loop:
    mov rax, [rsp + 24]
    cmp eax, 4
    jae .pb_io_done
    mov r11, [rsp + 0]
    mov r8d, [r11 + WsRecDesc.seg_len + rax*4]
    test r8d, r8d
    jz .pb_seg_next
    mov rdi, rbx
    mov rsi, [rsp + 8]              ; host_slot
    mov rdx, [r11 + WsRecDesc.seg_off + rax*8]
    mov rcx, [rsp + 16]             ; slot_cpu_base
    mov eax, [r11 + WsRecDesc.seg_dst_off + rax*4]
    add rcx, rax
    mov r9d, [rsp + 32]             ; resolved fd
    call ws_ssd_queue_seg
    test eax, eax
    js .pb_io_err
    jz .pb_seg_next
    ; Synchronous read completed segment (pread64 or O_DIRECT bounce)
    mov rdi, rbx
    mov rsi, [rsp + 8]
    call ws_host_slot_complete
.pb_seg_next:
    inc qword [rsp + 24]
    jmp .pb_seg_loop

.pb_io_done:
    add rsp, 48
    jmp .pb_next

.pb_io_err:
    add rsp, 48
    jmp .pb_err

.pb_next:
    inc dword [rsp + 0]
    jmp .pb_loop

.pb_flush:
    ; Submit all queued io_uring SQEs in one syscall
    mov esi, [rbx + WsEngine.uring_pending_sq]
    test esi, esi
    jz .pb_flush_copy
    mov edi, [rbx + WsEngine.uring_fd]
    xor edx, edx
    xor r10d, r10d
    xor r8d, r8d
    xor r9d, r9d
    mov eax, WS_SYS_io_uring_enter
    syscall
    mov dword [rbx + WsEngine.uring_pending_sq], 0

.pb_flush_copy:
    cmp dword [rsp + 8], 0
    je .pb_ok
    mov rax, [rbx + WsEngine.copy_flush]
    test rax, rax
    jz .pb_ok
    mov rdi, [rbx + WsEngine.copy_ctx]
    call rax

.pb_ok:
    xor eax, eax
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.pb_err:
    mov eax, -1
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; i32 ws_wait_batch(WsEngine *ws [rdi], const u32 *rec_ids [rsi],
;                   u32 count [edx], u32 flags [ecx], u64 *out_vas [r8])
; Waits until every record in rec_ids is READY (performing Pool B -> Pool A
; promotion for newly-landed SSD records when requested) and writes live VAs.
; ============================================================================
ws_wait_batch:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24                     ; [rsp+0]=out_vas, [rsp+8]=flags, [rsp+16]=h2d_new
    mov rbx, rdi
    mov r12, rsi                    ; rec_ids
    mov r13d, edx                   ; count
    mov [rsp + 8], rcx              ; flags
    mov [rsp + 0], r8               ; out_vas

    ; Phase 1: wait for all Pool B SSD reads needed by this batch
.wb_wait_ssd:
    mov rdi, rbx
    call ws_poll
    xor r14d, r14d
    xor r15d, r15d                  ; any_ssd_pending
.wb_chk_ssd:
    cmp r14d, r13d
    jae .wb_ssd_loop_end
    mov eax, [r12 + r14*4]
    shl rax, 5
    mov r8, [rbx + WsEngine.recs]
    mov ecx, [r8 + rax + WsRecState.host_slot]
    cmp ecx, WS_NONE
    je .wb_cs_next
    mov r9, [rbx + WsEngine.pool_host + WsPool.slots]
    mov edx, ecx
    shl rdx, 5
    cmp dword [r9 + rdx + WsSlot.state], WS_SLOT_LOADING
    jne .wb_cs_next
    mov r15d, 1
.wb_cs_next:
    inc r14d
    jmp .wb_chk_ssd
.wb_ssd_loop_end:
    test r15d, r15d
    jz .wb_promote_new
    ; Block in io_uring_enter for at least 1 CQE
    cmp dword [rbx + WsEngine.uring_fd], 0
    jl .wb_wait_ssd
    mov edi, [rbx + WsEngine.uring_fd]
    mov esi, [rbx + WsEngine.uring_pending_sq]
    mov edx, 1
    mov r10d, IORING_ENTER_GETEVENTS
    xor r8d, r8d
    xor r9d, r9d
    mov eax, WS_SYS_io_uring_enter
    syscall
    mov dword [rbx + WsEngine.uring_pending_sq], 0
    jmp .wb_wait_ssd

.wb_promote_new:
    ; Phase 2: if Pool A is enabled and flags demand VRAM promotion for newly-landed Pool B slots
    mov dword [rsp + 16], 0
    cmp dword [rbx + WsEngine.pool_vram + WsPool.num_slots], 0
    je .wb_wait_vram
    mov rax, [rsp + 8]
    test eax, WS_FLAG_NO_PROMOTE
    jnz .wb_wait_vram

    xor r14d, r14d
.wb_pr_loop:
    cmp r14d, r13d
    jae .wb_pr_flush
    mov esi, [r12 + r14*4]
    mov r8, [rbx + WsEngine.recs]
    mov eax, esi
    shl rax, 5
    lea r15, [r8 + rax]
    cmp dword [r15 + WsRecState.vram_slot], WS_NONE
    jne .wb_pr_next
    mov rax, [rsp + 8]
    test eax, WS_FLAG_FORCE_VRAM
    jnz .wb_pr_go
    mov ecx, [r15 + WsRecState.hits]
    cmp ecx, [rbx + WsEngine.promote_thresh]
    jb .wb_pr_next
.wb_pr_go:
    mov rdi, rbx
    call ws_try_promote_vram
    test eax, eax
    jz .wb_pr_next
    ; If ALLOW_DIRECT_GTT && !FORCE_VRAM, keep compute pin on Pool B while H2D runs async
    mov rax, [rsp + 8]
    test eax, WS_FLAG_FORCE_VRAM
    jnz .wb_pr_pin_vram
    test eax, WS_FLAG_ALLOW_DIRECT_GTT
    jz .wb_pr_pin_vram
    or dword [r15 + WsRecState.flags], WS_REC_PIN_HOST_BIT
    inc dword [rsp + 16]
    jmp .wb_pr_next
.wb_pr_pin_vram:
    ; Transfer compute pin from Pool B slot to new Pool A slot
    and dword [r15 + WsRecState.flags], ~WS_REC_PIN_HOST_BIT
    mov ecx, [r15 + WsRecState.vram_slot]
    mov r8, [rbx + WsEngine.pool_vram + WsPool.slots]
    mov eax, ecx
    shl rax, 5
    inc dword [r8 + rax + WsSlot.pin_cnt]
    mov ecx, [r15 + WsRecState.host_slot]
    mov r8, [rbx + WsEngine.pool_host + WsPool.slots]
    mov eax, ecx
    shl rax, 5
    dec dword [r8 + rax + WsSlot.pin_cnt]
    inc dword [rsp + 16]
.wb_pr_next:
    inc r14d
    jmp .wb_pr_loop

.wb_pr_flush:
    cmp dword [rsp + 16], 0
    je .wb_wait_vram
    mov rax, [rbx + WsEngine.copy_flush]
    test rax, rax
    jz .wb_wait_vram
    mov rdi, [rbx + WsEngine.copy_ctx]
    call rax

.wb_wait_vram:
    ; Phase 3: wait for Pool A H2D copies needed by this batch.
    ; When WS_FLAG_ALLOW_DIRECT_GTT && !WS_FLAG_FORCE_VRAM and Pool B is already READY,
    ; never spin on an in-flight H2D promotion ticket: return the valid Pool B GTT VA now.
    cmp dword [rbx + WsEngine.pool_vram + WsPool.num_slots], 0
    je .wb_emit
.wb_vr_spin:
    mov rdi, rbx
    call ws_poll
    xor r14d, r14d
    xor r15d, r15d
.wb_chk_vr:
    cmp r14d, r13d
    jae .wb_vr_end
    mov eax, [r12 + r14*4]
    shl rax, 5
    mov r8, [rbx + WsEngine.recs]
    lea r10, [r8 + rax]
    mov ecx, [r10 + WsRecState.vram_slot]
    cmp ecx, WS_NONE
    je .wb_cv_next
    mov r9, [rbx + WsEngine.pool_vram + WsPool.slots]
    mov edx, ecx
    shl rdx, 5
    cmp dword [r9 + rdx + WsSlot.state], WS_SLOT_LOADING
    jne .wb_cv_next
    ; In-flight H2D copy: bypass spin if ALLOW_DIRECT_GTT && !FORCE_VRAM && Pool B READY
    mov rax, [rsp + 8]
    test eax, WS_FLAG_FORCE_VRAM
    jnz .wb_cv_must_wait
    test eax, WS_FLAG_ALLOW_DIRECT_GTT
    jz .wb_cv_must_wait
    mov ecx, [r10 + WsRecState.host_slot]
    cmp ecx, WS_NONE
    je .wb_cv_must_wait
    mov r11, [rbx + WsEngine.pool_host + WsPool.slots]
    mov edx, ecx
    shl rdx, 5
    cmp dword [r11 + rdx + WsSlot.state], WS_SLOT_READY
    je .wb_cv_next
.wb_cv_must_wait:
    mov r15d, 1
.wb_cv_next:
    inc r14d
    jmp .wb_chk_vr
.wb_vr_end:
    test r15d, r15d
    jz .wb_emit
    pause
    jmp .wb_vr_spin

.wb_emit:
    ; If an async H2D already finished before ws_wait_batch returned, live_va now points to
    ; Pool A VRAM: move the compute pin from Pool B onto Pool A so Pool B is not over-pinned.
    cmp dword [rbx + WsEngine.pool_vram + WsPool.num_slots], 0
    je .wb_emit_vas
    mov r8, [rbx + WsEngine.recs]
    xor r14d, r14d
.wb_pin_sync:
    cmp r14d, r13d
    jae .wb_emit_vas
    mov eax, [r12 + r14*4]
    shl rax, 5
    lea r10, [r8 + rax]
    test dword [r10 + WsRecState.flags], WS_REC_PIN_HOST_BIT
    jz .wb_ps_next
    mov ecx, [r10 + WsRecState.vram_slot]
    cmp ecx, WS_NONE
    je .wb_ps_next
    mov r9, [rbx + WsEngine.pool_vram + WsPool.slots]
    mov edx, ecx
    shl rdx, 5
    cmp dword [r9 + rdx + WsSlot.state], WS_SLOT_READY
    jne .wb_ps_next
    inc dword [r9 + rdx + WsSlot.pin_cnt]
    mov ecx, [r10 + WsRecState.host_slot]
    cmp ecx, WS_NONE
    je .wb_ps_clr
    mov r11, [rbx + WsEngine.pool_host + WsPool.slots]
    mov edx, ecx
    shl rdx, 5
    cmp dword [r11 + rdx + WsSlot.pin_cnt], 0
    je .wb_ps_clr
    dec dword [r11 + rdx + WsSlot.pin_cnt]
.wb_ps_clr:
    and dword [r10 + WsRecState.flags], ~WS_REC_PIN_HOST_BIT
    mov esi, [r12 + r14*4]
    mov rdi, rbx
    call ws_release_host_slot
    mov r8, [rbx + WsEngine.recs]
.wb_ps_next:
    inc r14d
    jmp .wb_pin_sync

.wb_emit_vas:
    ; Populate out_vas[i] if requested
    mov r9, [rsp + 0]
    test r9, r9
    jz .wb_ok
    mov r8, [rbx + WsEngine.recs]
    xor r14d, r14d
.wb_em_loop:
    cmp r14d, r13d
    jae .wb_ok
    mov eax, [r12 + r14*4]
    shl rax, 5
    mov rcx, [r8 + rax + WsRecState.live_va]
    mov [r9 + r14*8], rcx
    inc r14d
    jmp .wb_em_loop

.wb_ok:
    xor eax, eax
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; void ws_unpin_batch(WsEngine *ws [rdi], const u32 *rec_ids [rsi], u32 count [edx])
; Drops active compute pins held by a batch after GPU layer execution finishes.
; ============================================================================
ws_unpin_batch:
    mov r8, [rdi + WsEngine.recs]
    xor ecx, ecx
.up_loop:
    cmp ecx, edx
    jae .up_done
    mov eax, [rsi + rcx*4]
    cmp eax, [rdi + WsEngine.n_records]
    jae .up_next
    shl rax, 5
    lea r9, [r8 + rax]
    cmp dword [r9 + WsRecState.batch_pins], 0
    je .up_next
    dec dword [r9 + WsRecState.batch_pins]
    jnz .up_next                    ; still pinned by duplicate ref in batch

    ; Last batch pin dropped: release slot compute pin (Pool B if WS_REC_PIN_HOST_BIT,
    ; else Pool A if bound, else Pool B).
    test dword [r9 + WsRecState.flags], WS_REC_PIN_HOST_BIT
    jnz .up_host_clear
    mov r10d, [r9 + WsRecState.vram_slot]
    cmp r10d, WS_NONE
    je .up_host
    mov r11, [rdi + WsEngine.pool_vram + WsPool.slots]
    mov eax, r10d
    shl rax, 5
    cmp dword [r11 + rax + WsSlot.pin_cnt], 0
    je .up_next
    dec dword [r11 + rax + WsSlot.pin_cnt]
    jmp .up_next

.up_host_clear:
    and dword [r9 + WsRecState.flags], ~WS_REC_PIN_HOST_BIT
.up_host:
    mov r10d, [r9 + WsRecState.host_slot]
    cmp r10d, WS_NONE
    je .up_next
    mov r11, [rdi + WsEngine.pool_host + WsPool.slots]
    mov eax, r10d
    shl rax, 5
    cmp dword [r11 + rax + WsSlot.pin_cnt], 0
    je .up_next
    dec dword [r11 + rax + WsSlot.pin_cnt]
    jnz .up_next
    ; If promoted to Pool A VRAM while direct-GTT pinned, release duplicate Pool B slot now
    push rcx
    push rdx
    push rsi
    push rdi
    mov esi, [rsi + rcx*4]
    call ws_release_host_slot
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    mov r8, [rdi + WsEngine.recs]

.up_next:
    inc ecx
    jmp .up_loop
.up_done:
    ret

; ============================================================================
; void ws_get_stats(const WsEngine *ws [rdi], WsStats *out [rsi])
; ============================================================================
ws_get_stats:
    lea r8, [rdi + WsEngine.stats]
    mov ecx, WsStats_size / 8
.gs_loop:
    mov rax, [r8]
    mov [rsi], rax
    add r8, 8
    add rsi, 8
    dec ecx
    jnz .gs_loop
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
