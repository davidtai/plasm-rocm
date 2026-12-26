; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/dsv41_weights_load.asm
; Zero-Libc DeepSeek-V4.1 STQ Pack -> KFD GPU + 2-Pool WsEngine + Engram Loader.
;
; Scans a DeepSeek-V4.1 STQ pack directory via dsv41_scan_pack_dir, uploads
; resident globals (text-only embed/lm_head/norm), 40 trunk layers, and all
; 40 layers' routed suh/svh scale vectors into KFD GPU memory, opens
; model-layer-00..39.safetensors with O_DIRECT into a 2-pool WsEngine for
; zero-copy trellis_pm streaming, and opens Engram shards via engram_io.asm.
;
; Exports (x86-64 System V ABI, zero libc):
;   dsv41_weights_load(w, cfg) -> i32 (0 ok, <0 err)
;   dsv41_weights_unload(w)
;   dsv41_weights_print_summary(w)
;   dsv41_weights_prefetch_batch(w, rec_ids, count, flags) -> i32
;   dsv41_weights_resolve_batch(w, rec_ids, count, flags, out_vas) -> i32
;   dsv41_weights_unpin_batch(w, rec_ids, count)
; ============================================================================

bits 64
default rel

%include "dsv41_consts.inc"

; --- Linux x86-64 syscall numbers & constants ---
%define WL_SYS_write            1
%define WL_SYS_clock_gettime    228
%define WL_CLOCK_MONOTONIC      1
%define WL_PROT_READ            1
%define WL_PROT_WRITE           2
%define WL_MAP_PRIVATE          2
%define WL_MAP_ANONYMOUS        0x20

; --- KFD allocation flag presets (shared across gfx1201 & gfx1151) ---
%define WL_KFD_MEM_VRAM         0x00000001
%define WL_KFD_MEM_GTT          0x00000002
%define WL_KFD_MEM_COHERENT     0x04000000
%define WL_KFD_MEM_NO_SUBST     0x10000000
%define WL_KFD_MEM_PUBLIC       0x20000000
%define WL_KFD_MEM_WRITABLE     0x80000000

%define WL_KFD_VRAM             (WL_KFD_MEM_VRAM | WL_KFD_MEM_WRITABLE | WL_KFD_MEM_NO_SUBST)
%define WL_KFD_VRAM_PUBLIC      (WL_KFD_MEM_VRAM | WL_KFD_MEM_WRITABLE | WL_KFD_MEM_PUBLIC | WL_KFD_MEM_NO_SUBST)
%define WL_KFD_GTT_CACHED       (WL_KFD_MEM_GTT | WL_KFD_MEM_WRITABLE | WL_KFD_MEM_PUBLIC | WL_KFD_MEM_COHERENT)
%ifdef GFX1151
%define WL_KFD_GTT_POOL_B       WL_KFD_GTT_CACHED
%else
; On discrete RDNA4 (gfx1201), KFD_MEM_COHERENT forces MTYPE_UC (uncached ~2 GB/s PCIe!).
; Pool B is read-only for GPU kernels after CPU/SSD fill + GL2_INV (barrier=3), so drop
; COHERENT to get MTYPE_NC (full L2/MALL caching + coalesced PCIe Gen5 bursts!).
%define WL_KFD_GTT_POOL_B       (WL_KFD_MEM_GTT | WL_KFD_MEM_WRITABLE | WL_KFD_MEM_PUBLIC)
%endif

; --- Loader constants ---
%define WL_IDX_MMAP_BYTES       ((Dsv41PackIndex_size + 4095) & ~4095)
%define WL_STAGE_BYTES          (1024 * 1024)
%define WL_ALIGN_TENSOR         256
%define WL_DEFAULT_POOL_A       (20 * 1024 * 1024 * 1024)
%define WL_DEFAULT_POOL_B       (8 * 1024 * 1024 * 1024)
%define WL_DEFAULT_ENGRAM_ROWS  262144
%define WL_GIB_CHUNK            0x40000000
%define WL_BATCH_CHUNK          64

; --- Loader error codes ---
%define WL_ERR_PARAM            -101
%define WL_ERR_MMAP             -102
%define WL_ERR_SCAN             -103
%define WL_ERR_INCOMPLETE       -104
%define WL_ERR_KFD_ALLOC        -105
%define WL_ERR_OPEN             -106
%define WL_ERR_READ             -107
%define WL_ERR_WS_INIT          -108
%define WL_ERR_ENGRAM           -109

; --- External Plasm zero-libc dependencies ---
extern kfd_alloc
%ifndef GFX1151
extern kfd_alloc_shared
extern kfd_set_device
extern kfd_hdp_flush
%endif
extern dsv41_scan_pack_dir
extern dsv41_index_shard
extern engram_cache_meta_size
extern engram_cache_init
extern engram_table_open
extern engram_table_close
extern ws_meta_size
extern ws_init
extern ws_destroy
extern ws_set_rec
extern ws_set_rec_file
extern ws_preload_host
extern ws_prefetch_batch
extern ws_wait_batch
extern ws_unpin_batch
extern dsv41_warm_from_usage

section .text

global dsv41_weights_load
global dsv41_weights_unload
global dsv41_weights_print_summary
global dsv41_weights_prefetch_batch
global dsv41_weights_resolve_batch
global dsv41_weights_unpin_batch
global dsv41_weights_get_stats

; ============================================================================
; Internal: wl_now_ns() -> rax (CLOCK_MONOTONIC nanoseconds)
; ============================================================================
wl_now_ns:
    sub rsp, 24
    mov edi, WL_CLOCK_MONOTONIC
    lea rsi, [rsp]
    mov eax, WL_SYS_clock_gettime
    syscall
    mov rax, [rsp]
    imul rax, rax, 1000000000
    add rax, [rsp + 8]
    add rsp, 24
    ret

; ============================================================================
; Internal: wl_write_all(buf [rdi], len [rsi])
; ============================================================================
wl_write_all:
    push rbx
    push r12
    mov rbx, rdi
    mov r12, rsi
.lp:
    test r12, r12
    jz .done
    mov edi, 1
    mov rsi, rbx
    mov rdx, r12
    mov eax, WL_SYS_write
    syscall
    cmp rax, -DSV41_EINTR
    je .lp
    test rax, rax
    jle .done
    add rbx, rax
    sub r12, rax
    jmp .lp
.done:
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: wl_print_str(zstr [rdi])
; ============================================================================
wl_print_str:
    xor ecx, ecx
.len:
    cmp byte [rdi + rcx], 0
    je .go
    inc rcx
    jmp .len
.go:
    mov rsi, rcx
    jmp wl_write_all

; ============================================================================
; Internal: wl_print_u64(val [rdi])
; ============================================================================
wl_print_u64:
    sub rsp, 40
    lea rcx, [rsp + 32]
    mov rax, rdi
    mov r8d, 10
    test rax, rax
    jnz .lp
    dec rcx
    mov byte [rcx], '0'
    jmp .emit
.lp:
    test rax, rax
    jz .emit
    xor edx, edx
    div r8
    add dl, '0'
    dec rcx
    mov [rcx], dl
    jmp .lp
.emit:
    mov rdi, rcx
    lea rsi, [rsp + 32]
    sub rsi, rcx
    call wl_write_all
    add rsp, 40
    ret

; ============================================================================
; Internal: wl_print_fixed2(val_x100 [rdi]) - prints integer.dd (2 decimals)
; ============================================================================
wl_print_fixed2:
    push rbx
    sub rsp, 16
    mov rax, rdi
    xor edx, edx
    mov r8d, 100
    div r8
    mov rbx, rdx                    ; remainder 0..99
    mov rdi, rax
    call wl_print_u64
    mov byte [rsp + 0], '.'
    mov rax, rbx
    xor edx, edx
    mov r8d, 10
    div r8
    add al, '0'
    add dl, '0'
    mov [rsp + 1], al
    mov [rsp + 2], dl
    lea rdi, [rsp]
    mov esi, 3
    call wl_write_all
    add rsp, 16
    pop rbx
    ret

; ============================================================================
; Internal: wl_join_path(dst [rdi], dir [rsi], suffix [rdx])
; ============================================================================
wl_join_path:
    xor ecx, ecx
.d:
    mov al, [rsi + rcx]
    test al, al
    jz .sl
    cmp ecx, 400
    jae .sl
    mov [rdi + rcx], al
    inc ecx
    jmp .d
.sl:
    test ecx, ecx
    jz .sf
    cmp byte [rdi + rcx - 1], '/'
    je .sf
    mov byte [rdi + rcx], '/'
    inc ecx
.sf:
    xor r8d, r8d
.sfl:
    mov al, [rdx + r8]
    mov [rdi + rcx], al
    test al, al
    jz .done
    inc ecx
    inc r8d
    cmp ecx, 511
    jb .sfl
    mov byte [rdi + 511], 0
.done:
    ret

; ============================================================================
; Internal: wl_join_layer_path(dst [rdi], dir [rsi], pfx [rdx], L [ecx])
; ============================================================================
wl_join_layer_path:
    push rbx
    push r12
    mov rbx, rdi
    mov r12d, ecx
    call wl_join_path
    mov rdi, rbx
    xor ecx, ecx
.end:
    cmp byte [rdi + rcx], 0
    je .dig
    inc ecx
    jmp .end
.dig:
    mov eax, r12d
    xor edx, edx
    mov r8d, 10
    div r8d
    add al, '0'
    add dl, '0'
    mov [rdi + rcx + 0], al
    mov [rdi + rcx + 1], dl
    add rcx, 2
    lea rsi, [s_wl_dot_st]
    xor r8d, r8d
.ext:
    mov al, [rsi + r8]
    mov [rdi + rcx], al
    test al, al
    jz .done
    inc ecx
    inc r8
    jmp .ext
.done:
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: wl_join_1digit_path(dst [rdi], dir [rsi], pfx [rdx], idx [ecx])
; ============================================================================
wl_join_1digit_path:
    push rbx
    push r12
    mov rbx, rdi
    mov r12d, ecx
    call wl_join_path
    mov rdi, rbx
    xor ecx, ecx
.w1_end:
    cmp byte [rdi + rcx], 0
    je .w1_dig
    inc ecx
    jmp .w1_end
.w1_dig:
    mov al, r12b
    add al, '0'
    mov [rdi + rcx], al
    inc ecx
    lea rsi, [s_wl_dot_st]
    xor r8d, r8d
.w1_ext:
    mov al, [rsi + r8]
    mov [rdi + rcx], al
    test al, al
    jz .w1_done
    inc ecx
    inc r8d
    jmp .w1_ext
.w1_done:
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: wl_alloc_contig(total_bytes [rdi], kfd_flags [esi]) -> rax (0 fail)
; Allocates total_bytes in contiguous 1 GiB KFD chunks (64 KiB aligned tail).
; ============================================================================
wl_alloc_contig:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    add r12, 0xFFFF
    and r12, -0x10000
    test r12, r12
    jz .fail
    mov r13d, esi                   ; kfd_flags
    xor r14d, r14d                  ; base_va
    xor r15d, r15d                  ; expected next_va
.lp:
    mov rdi, WL_GIB_CHUNK
    cmp r12, rdi
    cmovb rdi, r12
    mov rbx, rdi                    ; chunk size
    mov esi, r13d
    call kfd_alloc
    test rax, rax
    jz .fail
    test r14, r14
    jnz .chk
    mov r14, rax
    mov r15, rax
    jmp .nx
.chk:
    cmp rax, r15
    jne .fail
.nx:
    add r15, rbx
    sub r12, rbx
    jnz .lp
    mov rax, r14
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.fail:
    xor eax, eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: wl_alloc_contig_shared(total_bytes [rdi], kfd_flags [esi]) -> rax
; Allocates total_bytes in contiguous 1 GiB shared KFD chunks (mapped to ALL GPUs).
; ============================================================================
wl_alloc_contig_shared:
%ifdef GFX1151
    jmp wl_alloc_contig
%else
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    add r12, 0xFFFF
    and r12, -0x10000
    test r12, r12
    jz .sfail
    mov r13d, esi                   ; kfd_flags
    xor r14d, r14d                  ; base_va
    xor r15d, r15d                  ; expected next_va
.slp:
    mov rdi, WL_GIB_CHUNK
    cmp r12, rdi
    cmovb rdi, r12
    mov rbx, rdi                    ; chunk size
    mov esi, r13d
    call kfd_alloc_shared
    test rax, rax
    jz .sfail
    test r14, r14
    jnz .schk
    mov r14, rax
    mov r15, rax
    jmp .snx
.schk:
    cmp rax, r15
    jne .sfail
.snx:
    add r15, rbx
    sub r12, rbx
    jnz .slp
    mov rax, r14
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.sfail:
    xor eax, eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif

; ============================================================================
; Internal: wl_pread_exact(fd [edi], buf [rsi], len [rdx], off [rcx]) -> eax
; Returns 0 on success, WL_ERR_READ on EOF/error.
; ============================================================================
wl_pread_exact:
    push rbx
    push r12
    push r13
    push r14
    mov ebx, edi
    mov r12, rsi
    mov r13, rdx
    mov r14, rcx
.lp:
    test r13, r13
    jz .ok
    mov edi, ebx
    mov rsi, r12
    mov rdx, r13
    mov r10, r14
    mov eax, DSV41_SYS_pread64
    syscall
    cmp rax, -DSV41_EINTR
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
    mov eax, WL_ERR_READ
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: wl_upload_span(fd [edi], file_off [rsi], byte_len [rdx],
;                          dst_va [rcx], stage_buf [r8]) -> eax (0 ok, <0 err)
; Copies byte_len bytes from fd@file_off into GPU-mapped dst_va via stage_buf.
; ============================================================================
wl_upload_span:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    mov ebx, edi                    ; fd
    mov r12, rsi                    ; file_off
    mov r13, rdx                    ; rem
    mov r14, rcx                    ; dst_va
    mov r15, r8                     ; stage_buf
.lp:
    test r13, r13
    jz .ok
    mov rbp, WL_STAGE_BYTES
    cmp r13, rbp
    cmovb rbp, r13                  ; chunk

    mov edi, ebx
    mov rsi, r15
    mov rdx, rbp
    mov rcx, r12
    call wl_pread_exact
    test eax, eax
    js .ret

    ; Copy chunk from stage_buf to dst_va (qwords then tail bytes)
    mov rdi, r14
    mov rsi, r15
    mov rcx, rbp
    shr rcx, 3
    rep movsq
    mov rcx, rbp
    and rcx, 7
    rep movsb

    add r12, rbp
    add r14, rbp
    sub r13, rbp
    jmp .lp
.ok:
    xor eax, eax
.ret:
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: wl_add_aligned(acc [rdi], byte_len [rsi]) -> rax
; ============================================================================
wl_add_aligned:
    mov rax, rdi
    test rsi, rsi
    jz .done
    lea rcx, [rsi + WL_ALIGN_TENSOR - 1]
    and rcx, -WL_ALIGN_TENSOR
    add rax, rcx
.done:
    ret

; ============================================================================
; Internal: wl_measure_lin(lin [rdi]) -> rax (aligned GPU bytes for 1 linear)
; ============================================================================
wl_measure_lin:
    xor eax, eax
    cmp byte [rdi + Dsv41StqLin.fmt], DSV41_LIN_ABSENT
    je .done
    mov rcx, [rdi + Dsv41StqLin.trellis_bytes]
    test rcx, rcx
    jz .suh
    add rcx, WL_ALIGN_TENSOR - 1
    and rcx, -WL_ALIGN_TENSOR
    add rax, rcx
.suh:
    mov ecx, [rdi + Dsv41StqLin.suh_bytes]
    test ecx, ecx
    jz .svh
    add rcx, WL_ALIGN_TENSOR - 1
    and rcx, -WL_ALIGN_TENSOR
    add rax, rcx
.svh:
    mov ecx, [rdi + Dsv41StqLin.svh_bytes]
    test ecx, ecx
    jz .done
    add rcx, WL_ALIGN_TENSOR - 1
    and rcx, -WL_ALIGN_TENSOR
    add rax, rcx
.done:
    ret

; ============================================================================
; Internal: wl_upload_dense(dense [rdi], fd [esi], cursor_ptr [rdx], stage [rcx]) -> eax
; ============================================================================
wl_upload_dense:
    push rbx
    push r12
    push r13
    mov rbx, rdi                    ; Dsv41DenseRef*
    mov r12, rdx                    ; u64* cursor
    test byte [rbx + Dsv41DenseRef.flags], ST_TF_PRESENT
    jz .ok
    mov rdx, [rbx + Dsv41DenseRef.byte_len]
    test rdx, rdx
    jz .ok
    mov r13, [r12]                  ; dst_va
    mov edi, esi                    ; fd
    mov rsi, [rbx + Dsv41DenseRef.file_off]
    mov r8, rcx                     ; stage
    mov rcx, r13                    ; dst_va
    call wl_upload_span
    test eax, eax
    js .ret
    mov [rbx + Dsv41DenseRef.gpu_va], r13
    mov rax, [rbx + Dsv41DenseRef.byte_len]
    add rax, WL_ALIGN_TENSOR - 1
    and rax, -WL_ALIGN_TENSOR
    add [r12], rax
.ok:
    xor eax, eax
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: wl_upload_lin(lin [rdi], fd [esi], cursor_ptr [rdx], stage [rcx]) -> eax
; ============================================================================
wl_upload_lin:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi                    ; Dsv41StqLin*
    mov r12d, esi                   ; fd
    mov r13, rdx                    ; u64* cursor
    mov r14, rcx                    ; stage

    cmp byte [rbx + Dsv41StqLin.fmt], DSV41_LIN_ABSENT
    je .ok

    ; 1. trellis / weight
    mov rdx, [rbx + Dsv41StqLin.trellis_bytes]
    test rdx, rdx
    jz .suh
    mov r15, [r13]
    mov edi, r12d
    mov rsi, [rbx + Dsv41StqLin.trellis_off]
    mov rcx, r15
    mov r8, r14
    call wl_upload_span
    test eax, eax
    js .ret
    mov [rbx + Dsv41StqLin.trellis_va], r15
    mov rax, [rbx + Dsv41StqLin.trellis_bytes]
    add rax, WL_ALIGN_TENSOR - 1
    and rax, -WL_ALIGN_TENSOR
    add [r13], rax

.suh:
    mov edx, [rbx + Dsv41StqLin.suh_bytes]
    test edx, edx
    jz .svh
    mov r15, [r13]
    mov edi, r12d
    mov rsi, [rbx + Dsv41StqLin.suh_off]
    mov rcx, r15
    mov r8, r14
    call wl_upload_span
    test eax, eax
    js .ret
    mov [rbx + Dsv41StqLin.suh_va], r15
    mov eax, [rbx + Dsv41StqLin.suh_bytes]
    add rax, WL_ALIGN_TENSOR - 1
    and rax, -WL_ALIGN_TENSOR
    add [r13], rax

.svh:
    mov edx, [rbx + Dsv41StqLin.svh_bytes]
    test edx, edx
    jz .ok
    mov r15, [r13]
    mov edi, r12d
    mov rsi, [rbx + Dsv41StqLin.svh_off]
    mov rcx, r15
    mov r8, r14
    call wl_upload_span
    test eax, eax
    js .ret
    mov [rbx + Dsv41StqLin.svh_va], r15
    mov eax, [rbx + Dsv41StqLin.svh_bytes]
    add rax, WL_ALIGN_TENSOR - 1
    and rax, -WL_ALIGN_TENSOR
    add [r13], rax

.ok:
    xor eax, eax
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: wl_layer_file_complete(layer [rdi], file_size [rsi]) -> eax (1/0)
; Checks that all rate-group trellis/scale spans fit inside file_size.
; ============================================================================
wl_layer_file_complete:
    xor ecx, ecx
    mov r8d, [rdi + Dsv41Layer.n_rate_groups]
.lp:
    cmp ecx, r8d
    jae .yes
    mov rax, rcx
    shl rax, 8
    lea r9, [rdi + Dsv41Layer.rate_groups + rax]
    mov rax, [r9 + Dsv41RateGroup.gate_tr_off]
    add rax, [r9 + Dsv41RateGroup.gate_tr_len]
    cmp rax, rsi
    ja .no
    mov rax, [r9 + Dsv41RateGroup.up_tr_off]
    add rax, [r9 + Dsv41RateGroup.up_tr_len]
    cmp rax, rsi
    ja .no
    mov rax, [r9 + Dsv41RateGroup.dn_tr_off]
    add rax, [r9 + Dsv41RateGroup.dn_tr_len]
    cmp rax, rsi
    ja .no
    mov rax, [r9 + Dsv41RateGroup.gate_suh_off]
    mov edx, [r9 + Dsv41RateGroup.gate_suh_len]
    add rax, rdx
    cmp rax, rsi
    ja .no
    mov rax, [r9 + Dsv41RateGroup.gate_svh_off]
    mov edx, [r9 + Dsv41RateGroup.gate_svh_len]
    add rax, rdx
    cmp rax, rsi
    ja .no
    mov rax, [r9 + Dsv41RateGroup.up_suh_off]
    mov edx, [r9 + Dsv41RateGroup.up_suh_len]
    add rax, rdx
    cmp rax, rsi
    ja .no
    mov rax, [r9 + Dsv41RateGroup.up_svh_off]
    mov edx, [r9 + Dsv41RateGroup.up_svh_len]
    add rax, rdx
    cmp rax, rsi
    ja .no
    mov rax, [r9 + Dsv41RateGroup.dn_suh_off]
    mov edx, [r9 + Dsv41RateGroup.dn_suh_len]
    add rax, rdx
    cmp rax, rsi
    ja .no
    mov rax, [r9 + Dsv41RateGroup.dn_svh_off]
    mov edx, [r9 + Dsv41RateGroup.dn_svh_len]
    add rax, rdx
    cmp rax, rsi
    ja .no
    inc ecx
    jmp .lp
.yes:
    mov eax, 1
    ret
.no:
    xor eax, eax
    ret

; ============================================================================
; Internal: wl_open_engram_slot(tab [rdi], cache [rsi], mem_out [rdx],
;                               sz_out [rcx], path [r8], w_ref [r9],
;                               s_ref [rsp+8], cache_rows [rsp+16],
;                               use_uring [rsp+24], use_odirect [rsp+32]) -> eax
; ============================================================================
wl_open_engram_slot:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, EngramTableCfg_size + 24
    ; [rsp+0..63] = EngramTableCfg
    ; [rsp+64]    = mem_out*
    ; [rsp+72]    = sz_out*
    ; [rsp+80]    = path
    mov rbx, rdi                    ; EngramTable*
    mov r12, rsi                    ; EngramRowCache*
    mov [rsp + 64], rdx
    mov [rsp + 72], rcx
    mov [rsp + 80], r8
    mov r13, r9                     ; w_ref
    mov r14, [rbp + 16]             ; s_ref
    mov r15d, [rbp + 24]            ; cache_rows

    ; Allocate and initialize RowCache
    mov edi, r15d
    mov esi, DSV41_ENGRAM_HEAD_DIM
    mov edx, DSV41_ENGRAM_SDIM
    call engram_cache_meta_size
    test rax, rax
    jz .err
    add rax, 4095
    and rax, -4096
    mov rcx, [rsp + 72]
    mov [rcx], rax                  ; *sz_out = aligned cache bytes

    xor edi, edi
    mov rsi, rax
    mov edx, WL_PROT_READ | WL_PROT_WRITE
    mov r10d, WL_MAP_PRIVATE | WL_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err
    mov rdx, [rsp + 64]
    mov [rdx], rax

    mov rcx, [rsp + 72]
    mov rdi, r12
    mov rsi, rax
    mov rdx, [rcx]
    mov ecx, r15d
    mov r8d, DSV41_ENGRAM_HEAD_DIM
    mov r9d, DSV41_ENGRAM_SDIM
    call engram_cache_init
    test eax, eax
    js .err

    ; Populate EngramTableCfg on stack
    mov rdi, rsp
    xor eax, eax
    mov ecx, EngramTableCfg_size / 8
    rep stosq
    mov rax, [rsp + 80]
    mov [rsp + EngramTableCfg.path], rax
    mov eax, [r13 + Dsv41DenseRef.dim0]
    mov [rsp + EngramTableCfg.rows], rax
    mov rax, [r13 + Dsv41DenseRef.file_off]
    mov [rsp + EngramTableCfg.w_off], rax
    mov rax, [r14 + Dsv41DenseRef.file_off]
    mov [rsp + EngramTableCfg.s_off], rax
    mov [rsp + EngramTableCfg.cache], r12
    mov dword [rsp + EngramTableCfg.w_row], DSV41_ENGRAM_HEAD_DIM
    mov dword [rsp + EngramTableCfg.sdim], DSV41_ENGRAM_SDIM
    mov eax, [rbp + 32]
    mov [rsp + EngramTableCfg.use_uring], eax
    mov eax, [rbp + 40]
    mov [rsp + EngramTableCfg.use_odirect], eax

    mov rdi, rbx
    mov rsi, rsp
    call engram_table_open
    jmp .ret
.err:
    mov eax, WL_ERR_ENGRAM
.ret:
    add rsp, EngramTableCfg_size + 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; Internal: wl_env_no_warm(buf [rdi]) -> eax (1 if PLASM_DSV41_NO_WARM=1, else 0)
; ============================================================================
wl_env_no_warm:
    push rbx
    push r12
    mov r12, rdi                    ; scratch buffer (>= 65536 B)

    mov eax, DSV41_SYS_open
    lea rdi, [s_wl_proc_env]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .no
    mov ebx, eax

    xor r8d, r8d                    ; total read
.rd_lp:
    cmp r8, 65535
    jae .rd_done
    mov eax, DSV41_SYS_read
    mov edi, ebx
    lea rsi, [r12 + r8]
    mov rdx, 65535
    sub rdx, r8
    syscall
    cmp rax, -DSV41_EINTR
    je .rd_lp
    test rax, rax
    jle .rd_done
    add r8, rax
    jmp .rd_lp

.rd_done:
    push r8
    mov eax, DSV41_SYS_close
    mov edi, ebx
    syscall
    pop r8
    test r8, r8
    jle .no
    mov byte [r12 + r8], 0

    ; Scan NUL-separated entries for "PLASM_DSV41_NO_WARM="
    mov r9, r12
    lea r10, [r12 + r8]
.scan:
    cmp r9, r10
    jae .no
    lea r11, [s_wl_env_nowarm]
    mov rcx, r9
.cmp_lp:
    mov al, [r11]
    test al, al
    jz .matched
    cmp rcx, r10
    jae .no
    cmp al, [rcx]
    jne .skip
    inc r11
    inc rcx
    jmp .cmp_lp
.matched:
    cmp rcx, r10
    jae .no
    mov al, [rcx]
    test al, al
    jz .no
    cmp al, '0'
    je .no
    mov eax, 1
    pop r12
    pop rbx
    ret
.skip:
    cmp r9, r10
    jae .no
    cmp byte [r9], 0
    inc r9
    jne .skip
    jmp .scan
.no:
    xor eax, eax
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: wl_sync_agg_stats(Dsv41Weights *w [rdi])
; Aggregates WsStats across active ws_buckets[0..2] into w->ws.stats.
; ============================================================================
wl_sync_agg_stats:
    lea rsi, [rdi + Dsv41Weights.ws + WsEngine.stats]
    jmp dsv41_weights_get_stats

; ============================================================================
; Internal: wl_split_budget(w [rdi], budget [rsi], out_slots [rdx],
;                           out_bytes [rcx], full_flag [r8d], range [r9d])
; range = (b_end << 16) | b_start (supports up to 16 buckets).
; Splits budget across active size buckets in [b_start .. b_end) proportionally
; to total expert bytes, enforcing min_slots = min(16, bucket_n_recs[b]).
; Returns rax = sum(out_bytes), edx = sum(out_slots).
; ============================================================================
wl_split_budget:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 344
    ; Stack: [0..63]=slots[16], [64..127]=min_s[16], [128..255]=full_b[16],
    ;        [256]=out_bytes, [264]=b_start, [268]=b_end, [272..335]=cap_recs[16]
    mov rbx, rdi                    ; Dsv41Weights*
    mov r12, rsi                    ; budget
    mov r13, rdx                    ; u32* out_slots
    mov [rsp + 256], rcx            ; u64* out_bytes
    mov r14d, r8d                   ; mode: 0=normal, 1=full, 2=Pool B excl Pool A
    movzx eax, r9w
    mov [rsp + 264], eax            ; b_start
    mov eax, r9d
    shr eax, 16
    mov [rsp + 268], eax            ; b_end

    ; Compute cap_recs[b] and full_b[b] = cap_recs[b] * bucket_slot_bytes[b]
    xor r15d, r15d                  ; total_full_bytes
    mov ecx, [rsp + 264]
.fb_lp:
    cmp ecx, [rsp + 268]
    jae .fb_done
    mov dword [rsp + rcx*4], 0
    mov dword [rsp + 64 + rcx*4], 0
    mov qword [rsp + 128 + rcx*8], 0
    mov dword [rsp + 272 + rcx*4], 0
    mov eax, [rbx + Dsv41Weights.bucket_n_recs + rcx*4]
    test eax, eax
    jz .fb_nx
    cmp r14d, 2
    jne .fb_cap_ok
    ; Pool B exclusive of Pool A: remaining uncached experts, floor min(8, n_recs) for warm staging
    mov r9d, 8
    cmp eax, r9d
    cmovb r9d, eax                  ; staging floor
    mov edx, [rbx + Dsv41Weights.bucket_pool_a_slots + rcx*4]
    sub eax, edx
    ja .fb_rem_pos
    xor eax, eax
.fb_rem_pos:
    cmp eax, r9d
    cmovb eax, r9d
.fb_cap_ok:
    mov [rsp + 272 + rcx*4], eax
    mov rdx, [rbx + Dsv41Weights.bucket_slot_bytes + rcx*8]
    imul rdx, rax
    mov [rsp + 128 + rcx*8], rdx
    add r15, rdx
    mov r9d, DSV41_BUCKET_MIN_SLOTS
    cmp eax, r9d
    cmovb r9d, eax
    mov [rsp + 64 + rcx*4], r9d
.fb_nx:
    inc ecx
    jmp .fb_lp

.fb_done:
    test r15, r15
    jz .emit_zero

    ; Full allocation if Mode 1 Pool B (r14d == 1) or budget >= total_full_bytes
    cmp r14d, 1
    je .all_full
    cmp r12, r15
    jae .all_full

    ; Initial proportional split with 128-bit mul/div
    xor ebp, ebp                    ; used bytes
    mov ecx, [rsp + 264]
.prop_lp:
    cmp ecx, [rsp + 268]
    jae .chk_over
    mov r8d, [rsp + 272 + rcx*4]
    test r8d, r8d
    jz .prop_nx
    mov rax, r12
    mul qword [rsp + 128 + rcx*8]   ; rdx:rax = budget * full_b
    div r15                         ; rax = share_bytes (<= budget)
    xor edx, edx
    div qword [rbx + Dsv41Weights.bucket_slot_bytes + rcx*8] ; rax = slots
    mov r9d, [rsp + 64 + rcx*4]     ; min_s
    cmp rax, r9
    cmovb rax, r9
    cmp rax, r8
    cmova rax, r8
    mov [rsp + rcx*4], eax
    imul rax, [rbx + Dsv41Weights.bucket_slot_bytes + rcx*8]
    add rbp, rax
.prop_nx:
    inc ecx
    jmp .prop_lp

.chk_over:
    ; If min_slots pushed used > budget, trim excess from buckets above min_s
    cmp rbp, r12
    jbe .fill_rem
.trim_lp:
    cmp rbp, r12
    jbe .fill_rem
    mov r8d, -1                     ; best bucket to trim
    xor r9d, r9d                    ; best slack = slots - min_s
    mov ecx, [rsp + 264]
.trim_find:
    cmp ecx, [rsp + 268]
    jae .trim_apply
    mov eax, [rsp + rcx*4]
    mov edx, [rsp + 64 + rcx*4]
    cmp eax, edx
    jbe .tf_nx
    sub eax, edx
    cmp eax, r9d
    jbe .tf_nx
    mov r9d, eax
    mov r8d, ecx
.tf_nx:
    inc ecx
    jmp .trim_find
.trim_apply:
    test r8d, r8d
    js .emit                        ; all buckets at min_s
    dec dword [rsp + r8*4]
    sub rbp, [rbx + Dsv41Weights.bucket_slot_bytes + r8*8]
    jmp .trim_lp

.fill_rem:
    ; Greedily assign remaining budget bytes to uncapped buckets
.fill_pass:
    xor r8d, r8d                    ; progress flag
    mov ecx, [rsp + 264]
.fill_lp:
    cmp ecx, [rsp + 268]
    jae .fill_chk
    mov eax, [rsp + rcx*4]
    cmp eax, [rsp + 272 + rcx*4]
    jae .fill_nx
    mov rdx, [rbx + Dsv41Weights.bucket_slot_bytes + rcx*8]
    test rdx, rdx
    jz .fill_nx
    lea r9, [rbp + rdx]
    cmp r9, r12
    ja .fill_nx
    inc dword [rsp + rcx*4]
    mov rbp, r9
    mov r8d, 1
.fill_nx:
    inc ecx
    jmp .fill_lp
.fill_chk:
    test r8d, r8d
    jnz .fill_pass
    jmp .emit

.all_full:
    mov ecx, [rsp + 264]
.af_lp:
    cmp ecx, [rsp + 268]
    jae .emit
    mov eax, [rsp + 272 + rcx*4]
    mov [rsp + rcx*4], eax
    inc ecx
    jmp .af_lp

.emit_zero:
    mov ecx, [rsp + 264]
.ez_lp:
    cmp ecx, [rsp + 268]
    jae .emit
    mov dword [rsp + rcx*4], 0
    inc ecx
    jmp .ez_lp

.emit:
    mov r8, [rsp + 256]             ; out_bytes*
    xor eax, eax                    ; total_bytes
    xor edx, edx                    ; total_slots
    mov ecx, [rsp + 264]
.em_lp:
    cmp ecx, [rsp + 268]
    jae .done
    mov r9d, [rsp + rcx*4]
    mov [r13 + rcx*4], r9d
    add edx, r9d
    mov r10, [rbx + Dsv41Weights.bucket_slot_bytes + rcx*8]
    imul r10, r9
    mov [r8 + rcx*8], r10
    add rax, r10
    inc ecx
    jmp .em_lp

.done:
    add rsp, 344
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; i32 dsv41_weights_load(Dsv41Weights *w [rdi], const Dsv41LoadCfg *cfg [rsi])
; ============================================================================
dsv41_weights_load:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 1280
    ; Stack layout: [0..511]=path_buf, [512..655]=stat, [656..799]=WsConfig,
    ; [800]=start_ns, [808]=stage_buf, [816]=scan_tmp, [824]=scan_tmp_sz,
    ; [832]=res_kfd_flags, [840]=cursor, [848]=complete_expert_mask,
    ; [856]=cur_layer, [864]=cur_fd, [872]=cur_idx, [880]=cfg_flags,
    ; [888]=cur_bucket, [896]=loop_tmp, [904..1031]=preload_slot[16],
    ; [1032..1159]=meta_sz[16], [1160]=meta_cursor, [1168]=b_idx,
    ; [1176]=c1_bytes_tmp, [1184]=cursor_c1
    mov rbx, rdi                    ; Dsv41Weights*
    mov r12, rsi                    ; const Dsv41LoadCfg*
    test rbx, rbx
    jz .err_param
    test r12, r12
    jz .err_param
    cmp qword [r12 + Dsv41LoadCfg.pack_dir], 0
    je .err_param

    ; Zero Dsv41Weights and initialize layer_fds, Engram fds, and rec_bucket sentinels
    mov rdi, rbx
    xor eax, eax
    mov ecx, Dsv41Weights_size / 8
    rep stosq
    mov ecx, Dsv41Weights_size & 7
    rep stosb
    lea rdi, [rbx + Dsv41Weights.layer_fds]
    mov eax, -1
    mov ecx, DSV41_N_LAYERS
    rep stosd
    lea rdi, [rbx + Dsv41Weights.rec_bucket]
    mov eax, DSV41_BUCKET_NONE
    mov ecx, DSV41_TOTAL_RECS
    rep stosb
    mov dword [rbx + Dsv41Weights.engram_tab0 + EngramTable.fd], -1
    mov dword [rbx + Dsv41Weights.engram_tab1 + EngramTable.fd], -1

    mov qword [rsp + 808], 0
    mov qword [rsp + 816], 0
    mov eax, [r12 + Dsv41LoadCfg.flags]
    mov [rsp + 880], rax
    mov [rbx + Dsv41Weights.load_flags], eax
%ifndef GFX1151
    mov eax, [r12 + Dsv41LoadCfg.pp2]
    mov [rbx + Dsv41Weights.pp2], eax
    mov ecx, [r12 + Dsv41LoadCfg.split_layer]
    test ecx, ecx
    jnz .sp_ok
    mov ecx, DSV41_PP2_SPLIT_LAYER
.sp_ok:
    mov [rbx + Dsv41Weights.split_layer], ecx
%endif

    call wl_now_ns
    mov [rsp + 800], rax

    ; Resolve mode and KFD allocation flags for resident buffers
    mov eax, [r12 + Dsv41LoadCfg.is_unified]
    mov [rbx + Dsv41Weights.is_unified], eax
    mov ecx, WL_KFD_VRAM_PUBLIC
    mov edx, WL_KFD_GTT_CACHED
    test eax, eax
    cmovnz ecx, edx
    mov [rsp + 832], rcx

    mov eax, [r12 + Dsv41LoadCfg.ws_mode]
    test eax, eax
    jnz .mode_set
    mov eax, WS_MODE_SSD_TO_RAM_TO_VRAM
    cmp dword [rbx + Dsv41Weights.is_unified], 0
    je .mode_set
    mov eax, WS_MODE_SSD_TO_UNIFIED
.mode_set:
    mov [rbx + Dsv41Weights.ws_mode], eax
    mov [rbx + Dsv41Weights.ws + WsEngine.mode], eax

    ; 1. Allocate Dsv41PackIndex + temporary scan arrays + 1 MiB staging buffer
    xor edi, edi
    mov rsi, WL_IDX_MMAP_BYTES
    mov edx, WL_PROT_READ | WL_PROT_WRITE
    mov r10d, WL_MAP_PRIVATE | WL_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err_mmap
    mov [rbx + Dsv41Weights.idx], rax
    mov r13, rax                    ; Dsv41PackIndex*

    ; Temporary scan buffer: 15360*64 (descs) + 15360*2 (fidx) + 15360*4 (flags) = 1,075,200 B -> 1081344 B
    mov rsi, ((DSV41_TOTAL_RECS * 70 + 4095) & ~4095)
    mov [rsp + 824], rsi
    xor edi, edi
    mov edx, WL_PROT_READ | WL_PROT_WRITE
    mov r10d, WL_MAP_PRIVATE | WL_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err_mmap
    mov [rsp + 816], rax

    xor edi, edi
    mov rsi, WL_STAGE_BYTES
    mov edx, WL_PROT_READ | WL_PROT_WRITE
    mov r10d, WL_MAP_PRIVATE | WL_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err_mmap
    mov [rsp + 808], rax

    ; 2. Scan pack directory via stq_safetensors.asm
    mov rdi, r13
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    mov rdx, [rsp + 816]                                    ; descs[15360]
    lea rcx, [rdx + DSV41_TOTAL_RECS * WsRecDesc_size]      ; fidx[15360]
    lea r8, [rcx + DSV41_TOTAL_RECS * 2]                    ; rflags[15360]
    call dsv41_scan_pack_dir
    test eax, eax
    js .err_scan

    ; Re-apply STQ trunk metadata for Engram layers (1, 14) if Engram shards
    ; overlapped layers.{1,14}.engram.{wkv,q_weight,k_weight} with FP8 copies.
    test dword [r13 + Dsv41PackIndex.globals + Dsv41Globals.engram_loaded_mask], 1
    jz .fix_eng14
    mov rax, [r13 + Dsv41PackIndex.loaded_trunk_mask]
    bt rax, DSV41_ENGRAM_LAYER_0
    jnc .fix_eng14
    lea r14, [r13 + Dsv41PackIndex.layers + DSV41_ENGRAM_LAYER_0 * Dsv41Layer_size]
    mov r15, [r14 + Dsv41Layer.trunk_bytes]
    mov eax, [r14 + Dsv41Layer.n_trunk_tensors]
    mov [rsp + 896], rax
    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_pfx_trunk]
    mov ecx, DSV41_ENGRAM_LAYER_0
    call wl_join_layer_path
    mov rdi, r13
    lea rsi, [rsp]
    mov edx, 40 + DSV41_ENGRAM_LAYER_0
    mov ecx, DSV41_SHARD_TRUNK
    call dsv41_index_shard
    mov [r14 + Dsv41Layer.trunk_bytes], r15
    mov eax, [rsp + 896]
    mov [r14 + Dsv41Layer.n_trunk_tensors], eax

.fix_eng14:
    test dword [r13 + Dsv41PackIndex.globals + Dsv41Globals.engram_loaded_mask], 2
    jz .fix_eng_done
    mov rax, [r13 + Dsv41PackIndex.loaded_trunk_mask]
    bt rax, DSV41_ENGRAM_LAYER_1
    jnc .fix_eng_done
    lea r14, [r13 + Dsv41PackIndex.layers + DSV41_ENGRAM_LAYER_1 * Dsv41Layer_size]
    mov r15, [r14 + Dsv41Layer.trunk_bytes]
    mov eax, [r14 + Dsv41Layer.n_trunk_tensors]
    mov [rsp + 896], rax
    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_pfx_trunk]
    mov ecx, DSV41_ENGRAM_LAYER_1
    call wl_join_layer_path
    mov rdi, r13
    lea rsi, [rsp]
    mov edx, 40 + DSV41_ENGRAM_LAYER_1
    mov ecx, DSV41_SHARD_TRUNK
    call dsv41_index_shard
    mov [r14 + Dsv41Layer.trunk_bytes], r15
    mov eax, [rsp + 896]
    mov [r14 + Dsv41Layer.n_trunk_tensors], eax
.fix_eng_done:

    ; Count loaded trunk & expert layers; verify completeness unless ALLOW_PARTIAL
    xor r14d, r14d                  ; n_trunk
    xor r15d, r15d                  ; n_expert
    xor ecx, ecx
.cnt_lp:
    cmp ecx, DSV41_N_LAYERS
    jae .cnt_done
    mov rax, [r13 + Dsv41PackIndex.loaded_trunk_mask]
    bt rax, rcx
    jnc .cnt_e
    inc r14d
.cnt_e:
    mov rax, [r13 + Dsv41PackIndex.loaded_expert_mask]
    bt rax, rcx
    jnc .cnt_nx
    inc r15d
.cnt_nx:
    inc ecx
    jmp .cnt_lp
.cnt_done:
    mov [rbx + Dsv41Weights.n_trunk_loaded], r14d
    mov eax, [r13 + Dsv41PackIndex.globals + Dsv41Globals.globals_loaded]
    mov [rbx + Dsv41Weights.globals_loaded], eax

    test qword [rsp + 880], DSV41_LOAD_ALLOW_PARTIAL
    jnz .after_req_chk
    test eax, eax
    jz .err_incomplete
    cmp r14d, DSV41_N_LAYERS
    jne .err_incomplete
    cmp r15d, DSV41_N_LAYERS
    jne .err_incomplete
.after_req_chk:

    ; 3. Upload resident model-globals.safetensors (embed, final_norm, lm_head; skips vision)
    cmp dword [rbx + Dsv41Weights.globals_loaded], 0
    je .step_trunks

    xor r14d, r14d                  ; total globals bytes (256B aligned per tensor)
    mov rdi, r14
    mov rsi, [r13 + Dsv41PackIndex.globals + Dsv41Globals.embed_weight + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov rdi, rax
    mov rsi, [r13 + Dsv41PackIndex.globals + Dsv41Globals.embed_scales + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov rdi, rax
    mov rsi, [r13 + Dsv41PackIndex.globals + Dsv41Globals.embed_biases + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov rdi, rax
    mov rsi, [r13 + Dsv41PackIndex.globals + Dsv41Globals.final_norm + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov r14, rax
    lea rdi, [r13 + Dsv41PackIndex.globals + Dsv41Globals.lm_head]
    call wl_measure_lin
    add r14, rax
    test r14, r14
    jz .step_trunks

    mov rdi, r14
    mov esi, [rsp + 832]
    call wl_alloc_contig
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Weights.resident_globals_va], rax
    mov [rbx + Dsv41Weights.resident_globals_bytes], r14
    mov [rsp + 840], rax            ; cursor

    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_globals]
    call wl_join_path
    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err_open
    mov r15d, eax                   ; globals fd

    lea rdi, [r13 + Dsv41PackIndex.globals + Dsv41Globals.embed_weight]
    mov esi, r15d
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_g_err

    lea rdi, [r13 + Dsv41PackIndex.globals + Dsv41Globals.embed_scales]
    mov esi, r15d
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_g_err

    lea rdi, [r13 + Dsv41PackIndex.globals + Dsv41Globals.embed_biases]
    mov esi, r15d
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_g_err

    lea rdi, [r13 + Dsv41PackIndex.globals + Dsv41Globals.final_norm]
    mov esi, r15d
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_g_err

    lea rdi, [r13 + Dsv41PackIndex.globals + Dsv41Globals.lm_head]
    mov esi, r15d
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_lin
    push rax
    mov eax, DSV41_SYS_close
    mov edi, r15d
    syscall
    pop rax
    test eax, eax
    js .err_read
    jmp .step_trunks

.close_g_err:
    mov eax, DSV41_SYS_close
    mov edi, r15d
    syscall
    jmp .err_read

    ; 4. Measure & upload resident model-trunk-00..39.safetensors
    ;    In --pp2 mode: L0..split-1 on Card 0, Lsplit..39 on Card 1, plus tiny
    ;    ~2.5 MiB Layer 20 CED compressor replica on Card 0 (w->pp2_l20).
.step_trunks:
    xor r14d, r14d                  ; total trunk bytes (Card 0)
    mov qword [rsp + 1176], 0       ; total trunk bytes (Card 1, --pp2 only)
    xor r15d, r15d                  ; L = 0..39
.mt_lp:
    cmp r15d, DSV41_N_LAYERS
    jae .mt_alloc
    mov rax, [r13 + Dsv41PackIndex.loaded_trunk_mask]
    bt rax, r15
    jnc .mt_nx
    mov rax, r15
    imul rax, rax, Dsv41Layer_size
    lea r8, [r13 + Dsv41PackIndex.layers + rax]
    mov [rsp + 856], r8
    xor r10d, r10d                  ; layer_bytes (held in [rsp + 1184])
    mov qword [rsp + 1184], 0

    ; 14 Dsv41StqLin structs starting at Dsv41Layer.wq_a
    mov qword [rsp + 896], 0
.mt_lin:
    mov rcx, [rsp + 896]
    cmp ecx, 14
    jae .mt_den
    mov r8, [rsp + 856]
    mov rax, rcx
    imul rax, rax, Dsv41StqLin_size
    lea rdi, [r8 + Dsv41Layer.wq_a + rax]
    call wl_measure_lin
    add [rsp + 1184], rax
    inc qword [rsp + 896]
    jmp .mt_lin

    ; 18 Dsv41DenseRef structs starting at Dsv41Layer.attn_norm
.mt_den:
    xor ecx, ecx
.mt_dlp:
    cmp ecx, 18
    jae .mt_acc
    mov r8, [rsp + 856]
    mov rax, rcx
    imul rax, rax, Dsv41DenseRef_size
    lea r9, [r8 + Dsv41Layer.attn_norm + rax]
    test byte [r9 + Dsv41DenseRef.flags], ST_TF_PRESENT
    jz .mt_dnx
    mov rax, [r9 + Dsv41DenseRef.byte_len]
    test rax, rax
    jz .mt_dnx
    add rax, WL_ALIGN_TENSOR - 1
    and rax, -WL_ALIGN_TENSOR
    add [rsp + 1184], rax
.mt_dnx:
    inc ecx
    jmp .mt_dlp
.mt_acc:
    mov rax, [rsp + 1184]
%ifndef GFX1151
    cmp dword [rbx + Dsv41Weights.pp2], 0
    je .mt_acc_c0
    cmp r15d, [rbx + Dsv41Weights.split_layer]
    jb .mt_acc_c0
    add [rsp + 1176], rax
    jmp .mt_nx
.mt_acc_c0:
%endif
    add r14, rax
.mt_nx:
    inc r15d
    jmp .mt_lp

.mt_alloc:
    mov rax, r14
    or rax, [rsp + 1176]
    jz .step_scales
    test r14, r14
    jz .mt_alloc_c1
    mov rdi, r14
    mov esi, [rsp + 832]
    call wl_alloc_contig
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Weights.resident_trunk_va], rax
    mov [rbx + Dsv41Weights.resident_trunk_bytes], r14
    mov [rsp + 840], rax            ; Card 0 cursor
.mt_alloc_c1:
%ifndef GFX1151
    mov rdi, [rsp + 1176]
    test rdi, rdi
    jz .ut_start
    mov edi, 1
    call kfd_set_device
    mov rdi, [rsp + 1176]
    mov esi, [rsp + 832]
    call wl_alloc_contig
    mov r14, rax
    xor edi, edi
    call kfd_set_device
    test r14, r14
    jz .err_kfd
    mov [rbx + Dsv41Weights.resident_trunk_c1_va], r14
    mov rax, [rsp + 1176]
    mov [rbx + Dsv41Weights.resident_trunk_c1_bytes], rax
    mov [rsp + 1184], r14           ; Card 1 cursor
.ut_start:
%endif

    xor r15d, r15d                  ; L = 0..39
.ut_lp:
    cmp r15d, DSV41_N_LAYERS
    jae .ut_all_done
    mov rax, [r13 + Dsv41PackIndex.loaded_trunk_mask]
    bt rax, r15
    jnc .ut_nx

    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_pfx_trunk]
    mov ecx, r15d
    call wl_join_layer_path
    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err_open
    mov [rsp + 864], rax            ; trunk fd

    mov rax, r15
    imul rax, rax, Dsv41Layer_size
    lea r8, [r13 + Dsv41PackIndex.layers + rax]
    mov [rsp + 856], r8

    ; Select Card 0 cursor ([rsp+840]) or Card 1 cursor ([rsp+1184])
    lea r9, [rsp + 840]
%ifndef GFX1151
    cmp dword [rbx + Dsv41Weights.pp2], 0
    je .ut_cur_ok
    cmp r15d, [rbx + Dsv41Weights.split_layer]
    jb .ut_cur_ok
    lea r9, [rsp + 1184]
.ut_cur_ok:
%endif
    mov [rsp + 888], r9             ; active cursor ptr

    ; Upload 14 linears
    xor r14d, r14d
.ut_lin:
    cmp r14d, 14
    jae .ut_den
    mov r8, [rsp + 856]
    mov rax, r14
    imul rax, rax, Dsv41StqLin_size
    lea rdi, [r8 + Dsv41Layer.wq_a + rax]
    mov esi, [rsp + 864]
    mov rdx, [rsp + 888]
    mov rcx, [rsp + 808]
    call wl_upload_lin
    test eax, eax
    js .close_t_err
    inc r14d
    jmp .ut_lin

    ; Upload 18 dense/norm tensors
.ut_den:
    xor r14d, r14d
.ut_dlp:
    cmp r14d, 18
    jae .ut_close
    mov r8, [rsp + 856]
    mov rax, r14
    imul rax, rax, Dsv41DenseRef_size
    lea rdi, [r8 + Dsv41Layer.attn_norm + rax]
    mov esi, [rsp + 864]
    mov rdx, [rsp + 888]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_t_err
    inc r14d
    jmp .ut_dlp

.ut_close:
    mov eax, DSV41_SYS_close
    mov edi, [rsp + 864]
    syscall
.ut_nx:
    inc r15d
    jmp .ut_lp

.ut_all_done:
%ifndef GFX1151
    ; Flush Card 1 HDP after uploading L20..39 trunks + build Card 0 L20 CED replica
    cmp dword [rbx + Dsv41Weights.pp2], 0
    je .step_scales
    cmp qword [rbx + Dsv41Weights.resident_trunk_c1_bytes], 0
    je .ut_pp2_l20
    mov edi, 1
    call kfd_set_device
    sfence
    call kfd_hdp_flush
    xor edi, edi
    call kfd_set_device

.ut_pp2_l20:
    ; Only needed when split_layer == 20 (otherwise L20 is already on Card 0!)
    mov r15d, [rbx + Dsv41Weights.split_layer]
    cmp r15d, DSV41_CED_SPLIT_LAYER
    jne .step_scales
    mov rax, [r13 + Dsv41PackIndex.loaded_trunk_mask]
    bt rax, r15
    jnc .step_scales

    ; Copy L20 CED compressor descriptors from idx->layers[split] into w->pp2_l20
    mov rax, r15
    imul rax, rax, Dsv41Layer_size
    lea r8, [r13 + Dsv41PackIndex.layers + rax]
    mov [rsp + 856], r8

    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.comp_wkv]
    lea rsi, [r8 + Dsv41Layer.comp_wkv]
    mov ecx, Dsv41StqLin_size / 8
    rep movsq
    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.idx_wk]
    lea rsi, [r8 + Dsv41Layer.idx_wk]
    mov ecx, Dsv41StqLin_size / 8
    rep movsq
    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.attn_norm]
    lea rsi, [r8 + Dsv41Layer.attn_norm]
    mov ecx, Dsv41DenseRef_size / 8
    rep movsq
    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.hc_attn_fn]
    lea rsi, [r8 + Dsv41Layer.hc_attn_fn]
    mov ecx, Dsv41DenseRef_size / 8
    rep movsq
    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.hc_attn_scale]
    lea rsi, [r8 + Dsv41Layer.hc_attn_scale]
    mov ecx, Dsv41DenseRef_size / 8
    rep movsq
    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.hc_attn_base]
    lea rsi, [r8 + Dsv41Layer.hc_attn_base]
    mov ecx, Dsv41DenseRef_size / 8
    rep movsq

    ; Measure total bytes for Card 0 L20 CED replica (~2.5 MiB)
    xor r14d, r14d
    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.comp_wkv]
    call wl_measure_lin
    add r14, rax
    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.idx_wk]
    call wl_measure_lin
    add r14, rax
    mov rdi, r14
    mov rsi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.attn_norm + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov rdi, rax
    mov rsi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.hc_attn_fn + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov rdi, rax
    mov rsi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.hc_attn_scale + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov rdi, rax
    mov rsi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.hc_attn_base + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov r14, rax
    test r14, r14
    jz .step_scales

    mov rdi, r14
    mov esi, [rsp + 832]
    call wl_alloc_contig
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Weights.resident_pp2_l20_va], rax
    mov [rbx + Dsv41Weights.resident_pp2_l20_bytes], r14
    mov [rsp + 840], rax

    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_pfx_trunk]
    mov ecx, r15d
    call wl_join_layer_path
    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err_open
    mov [rsp + 864], rax

    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.comp_wkv]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_lin
    test eax, eax
    js .close_t_err
    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.idx_wk]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_lin
    test eax, eax
    js .close_t_err
    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.attn_norm]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_t_err
    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.hc_attn_fn]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_t_err
    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.hc_attn_scale]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_t_err
    lea rdi, [rbx + Dsv41Weights.pp2_l20 + Dsv41Pp2L20.hc_attn_base]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_t_err
    mov eax, DSV41_SYS_close
    mov edi, [rsp + 864]
    syscall
%endif
    jmp .step_scales

.close_t_err:
    mov eax, DSV41_SYS_close
    mov edi, [rsp + 864]
    syscall
    jmp .err_read

    ; 5. Validate expert shard completeness, measure & upload routed suh/svh scales
    ;    In --pp2 mode: L0..split-1 scales on Card 0, Lsplit..39 scales on Card 1.
.step_scales:
    mov qword [rsp + 848], 0        ; complete_expert_mask
    xor r14d, r14d                  ; total scale bytes (Card 0)
    mov qword [rsp + 1176], 0       ; total scale bytes (Card 1)
    xor r15d, r15d                  ; L = 0..39
.ms_lp:
    cmp r15d, DSV41_N_LAYERS
    jae .ms_alloc
    mov rax, [r13 + Dsv41PackIndex.loaded_expert_mask]
    bt rax, r15
    jnc .ms_nx

    ; Stat layer shard to verify file isn't truncated mid-download
    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_pfx_layer]
    mov ecx, r15d
    call wl_join_layer_path
    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err_open
    mov [rsp + 864], rax
    mov eax, DSV41_SYS_fstat
    mov edi, [rsp + 864]
    lea rsi, [rsp + 512]
    syscall
    mov [rsp + 896], rax
    mov eax, DSV41_SYS_close
    mov edi, [rsp + 864]
    syscall
    cmp qword [rsp + 896], 0
    js .err_read

    mov rax, r15
    imul rax, rax, Dsv41Layer_size
    lea r8, [r13 + Dsv41PackIndex.layers + rax]
    mov [rsp + 856], r8
    mov rdi, r8
    mov rsi, [rsp + 512 + DSV41_STAT_SIZE_OFF]
    call wl_layer_file_complete
    test eax, eax
    jnz .ms_complete
    test qword [rsp + 880], DSV41_LOAD_ALLOW_PARTIAL
    jz .err_incomplete
    jmp .ms_nx

.ms_complete:
    mov rax, 1
    mov ecx, r15d
    shl rax, cl
    or [rsp + 848], rax
    inc dword [rbx + Dsv41Weights.n_expert_loaded]

    mov r8, [rsp + 856]
    xor r10d, r10d                  ; layer scale bytes
    xor ecx, ecx
.ms_grp:
    cmp ecx, [r8 + Dsv41Layer.n_rate_groups]
    jae .ms_grp_done
    mov rax, rcx
    shl rax, 8
    lea r9, [r8 + Dsv41Layer.rate_groups + rax]
    ; Sum 6 scale tensors (aligned 256B each)
    mov eax, [r9 + Dsv41RateGroup.gate_suh_len]
    add rax, WL_ALIGN_TENSOR - 1
    and rax, -WL_ALIGN_TENSOR
    add r10, rax
    mov eax, [r9 + Dsv41RateGroup.gate_svh_len]
    add rax, WL_ALIGN_TENSOR - 1
    and rax, -WL_ALIGN_TENSOR
    add r10, rax
    mov eax, [r9 + Dsv41RateGroup.up_suh_len]
    add rax, WL_ALIGN_TENSOR - 1
    and rax, -WL_ALIGN_TENSOR
    add r10, rax
    mov eax, [r9 + Dsv41RateGroup.up_svh_len]
    add rax, WL_ALIGN_TENSOR - 1
    and rax, -WL_ALIGN_TENSOR
    add r10, rax
    mov eax, [r9 + Dsv41RateGroup.dn_suh_len]
    add rax, WL_ALIGN_TENSOR - 1
    and rax, -WL_ALIGN_TENSOR
    add r10, rax
    mov eax, [r9 + Dsv41RateGroup.dn_svh_len]
    add rax, WL_ALIGN_TENSOR - 1
    and rax, -WL_ALIGN_TENSOR
    add r10, rax
    inc ecx
    jmp .ms_grp
.ms_grp_done:
%ifndef GFX1151
    cmp dword [rbx + Dsv41Weights.pp2], 0
    je .ms_acc_c0
    cmp r15d, [rbx + Dsv41Weights.split_layer]
    jb .ms_acc_c0
    add [rsp + 1176], r10
    jmp .ms_nx
.ms_acc_c0:
%endif
    add r14, r10
.ms_nx:
    inc r15d
    jmp .ms_lp

.ms_alloc:
    mov rax, r14
    or rax, [rsp + 1176]
    jz .step_mtp
    test r14, r14
    jz .ms_alloc_c1
    mov rdi, r14
    mov esi, [rsp + 832]
    call wl_alloc_contig
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Weights.resident_scales_va], rax
    mov [rbx + Dsv41Weights.resident_scales_bytes], r14
    mov [rsp + 840], rax            ; Card 0 scale cursor
.ms_alloc_c1:
%ifndef GFX1151
    mov rdi, [rsp + 1176]
    test rdi, rdi
    jz .us_start
    mov edi, 1
    call kfd_set_device
    mov rdi, [rsp + 1176]
    mov esi, [rsp + 832]
    call wl_alloc_contig
    mov r14, rax
    xor edi, edi
    call kfd_set_device
    test r14, r14
    jz .err_kfd
    mov [rbx + Dsv41Weights.resident_scales_c1_va], r14
    mov rax, [rsp + 1176]
    mov [rbx + Dsv41Weights.resident_scales_c1_bytes], rax
    mov [rsp + 1184], r14           ; Card 1 scale cursor
.us_start:
%endif

    ; Upload suh/svh scales for each complete layer
    xor r15d, r15d                  ; L = 0..39
.us_lp:
    cmp r15d, DSV41_N_LAYERS
    jae .us_all_done
    mov rax, [rsp + 848]
    bt rax, r15
    jnc .us_nx

    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_pfx_layer]
    mov ecx, r15d
    call wl_join_layer_path
    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err_open
    mov [rsp + 864], rax            ; buffered layer fd

    ; Select Card 0 cursor ([rsp+840]) or Card 1 cursor ([rsp+1184])
    lea r9, [rsp + 840]
%ifndef GFX1151
    cmp dword [rbx + Dsv41Weights.pp2], 0
    je .us_cur_ok
    cmp r15d, [rbx + Dsv41Weights.split_layer]
    jb .us_cur_ok
    lea r9, [rsp + 1184]
.us_cur_ok:
%endif
    mov [rsp + 888], r9             ; active cursor ptr

    mov rax, r15
    imul rax, rax, Dsv41Layer_size
    lea r8, [r13 + Dsv41PackIndex.layers + rax]
    mov [rsp + 856], r8
    mov qword [rsp + 872], 0        ; g = 0

.us_grp:
    mov r8, [rsp + 856]
    mov rax, [rsp + 872]
    cmp eax, [r8 + Dsv41Layer.n_rate_groups]
    jae .us_close
    shl rax, 8
    lea r14, [r8 + Dsv41Layer.rate_groups + rax] ; Dsv41RateGroup*

    ; Macro-like inline sequence for the 6 scale vectors of group r14 (uses [rsp+888] cursor ptr)
    %macro UPLOAD_SCALE 3           ; off_field, len_field, va_field
        mov edx, [r14 + Dsv41RateGroup.%2]
        test edx, edx
        jz %%skip
        mov r9, [rsp + 888]
        mov rcx, [r9]
        mov [r14 + Dsv41RateGroup.%3], rcx
        mov edi, [rsp + 864]
        mov rsi, [r14 + Dsv41RateGroup.%1]
        mov r8, [rsp + 808]
        call wl_upload_span
        test eax, eax
        js .close_s_err
        mov eax, [r14 + Dsv41RateGroup.%2]
        add rax, WL_ALIGN_TENSOR - 1
        and rax, -WL_ALIGN_TENSOR
        mov r9, [rsp + 888]
        add [r9], rax
    %%skip:
    %endmacro

    UPLOAD_SCALE gate_suh_off, gate_suh_len, gate_suh_va
    UPLOAD_SCALE gate_svh_off, gate_svh_len, gate_svh_va
    UPLOAD_SCALE up_suh_off,   up_suh_len,   up_suh_va
    UPLOAD_SCALE up_svh_off,   up_svh_len,   up_svh_va
    UPLOAD_SCALE dn_suh_off,   dn_suh_len,   dn_suh_va
    UPLOAD_SCALE dn_svh_off,   dn_svh_len,   dn_svh_va

    inc qword [rsp + 872]
    jmp .us_grp

.us_close:
    mov eax, DSV41_SYS_close
    mov edi, [rsp + 864]
    syscall
.us_nx:
    inc r15d
    jmp .us_lp

.us_all_done:
%ifndef GFX1151
    cmp dword [rbx + Dsv41Weights.pp2], 0
    je .step_mtp
    cmp qword [rbx + Dsv41Weights.resident_scales_c1_bytes], 0
    je .step_mtp
    mov edi, 1
    call kfd_set_device
    sfence
    call kfd_hdp_flush
    xor edi, edi
    call kfd_set_device
%endif
    jmp .step_mtp

.close_s_err:
    mov eax, DSV41_SYS_close
    mov edi, [rsp + 864]
    syscall
    jmp .err_read

    ; 5b. Upload resident DSpark MTP stages (model-mtp-trunk-0..2 + model-mtp-0..2)
    ;     Skipped when DSV41_LOAD_NO_MTP is set or MTP shards are absent.
.step_mtp:
    test qword [rsp + 880], DSV41_LOAD_NO_MTP
    jnz .step_ws
    cmp dword [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.loaded_mtp_trunk_mask], 7
    jne .step_ws
    cmp dword [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.loaded_mtp_expert_mask], 7
    jne .step_ws

    ; Measure total MTP trunk + head/markov/conf bytes
    xor r14d, r14d
    lea rdi, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.main_proj]
    call wl_measure_lin
    add r14, rax
    mov rdi, r14
    mov rsi, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.main_norm + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov rdi, rax
    mov rsi, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.final_norm + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov rdi, rax
    mov rsi, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.markov_embed + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov rdi, rax
    mov rsi, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.markov_head + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov rdi, rax
    mov rsi, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.conf_proj + Dsv41DenseRef.byte_len]
    call wl_add_aligned
    mov r14, rax

    xor r15d, r15d                  ; S = 0..2
.mmt_lp:
    cmp r15d, DSV41_N_MTP
    jae .mmt_alloc
    mov rax, r15
    imul rax, rax, Dsv41Layer_size
    lea r8, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.stages + rax]
    mov [rsp + 856], r8
    mov qword [rsp + 896], 0
.mmt_lin:
    mov rcx, [rsp + 896]
    cmp ecx, 14
    jae .mmt_den
    mov r8, [rsp + 856]
    mov rax, rcx
    imul rax, rax, Dsv41StqLin_size
    lea rdi, [r8 + Dsv41Layer.wq_a + rax]
    call wl_measure_lin
    add r14, rax
    inc qword [rsp + 896]
    jmp .mmt_lin
.mmt_den:
    xor ecx, ecx
.mmt_dlp:
    cmp ecx, 18
    jae .mmt_nx
    mov r8, [rsp + 856]
    mov rax, rcx
    imul rax, rax, Dsv41DenseRef_size
    lea r9, [r8 + Dsv41Layer.attn_norm + rax]
    test byte [r9 + Dsv41DenseRef.flags], ST_TF_PRESENT
    jz .mmt_dnx
    mov rax, [r9 + Dsv41DenseRef.byte_len]
    test rax, rax
    jz .mmt_dnx
    add rax, WL_ALIGN_TENSOR - 1
    and rax, -WL_ALIGN_TENSOR
    add r14, rax
.mmt_dnx:
    inc ecx
    jmp .mmt_dlp
.mmt_nx:
    inc r15d
    jmp .mmt_lp

.mmt_alloc:
    test r14, r14
    jz .step_ws
    mov rdi, r14
    mov esi, [rsp + 832]
    call wl_alloc_contig
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Weights.resident_mtp_trunk_va], rax
    mov [rbx + Dsv41Weights.resident_mtp_trunk_bytes], r14
    mov [rsp + 840], rax            ; cursor

    ; Upload model-mtp-trunk-0..2.safetensors
    xor r15d, r15d                  ; S = 0..2
.umt_lp:
    cmp r15d, DSV41_N_MTP
    jae .mme_measure
    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_pfx_mtp_trunk]
    mov ecx, r15d
    call wl_join_1digit_path
    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err_open
    mov [rsp + 864], rax            ; mtp trunk fd

    mov rax, r15
    imul rax, rax, Dsv41Layer_size
    lea r8, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.stages + rax]
    mov [rsp + 856], r8

    ; Stage 0 special tensors: main_proj, main_norm
    test r15d, r15d
    jnz .umt_chk_s2
    lea rdi, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.main_proj]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_lin
    test eax, eax
    js .close_t_err
    lea rdi, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.main_norm]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_t_err
    jmp .umt_lin_go

.umt_chk_s2:
    cmp r15d, 2
    jne .umt_lin_go
    lea rdi, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.final_norm]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_t_err
    lea rdi, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.markov_embed]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_t_err
    lea rdi, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.markov_head]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_t_err
    lea rdi, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.conf_proj]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_t_err

.umt_lin_go:
    xor r14d, r14d
.umt_lin:
    cmp r14d, 14
    jae .umt_den
    mov r8, [rsp + 856]
    mov rax, r14
    imul rax, rax, Dsv41StqLin_size
    lea rdi, [r8 + Dsv41Layer.wq_a + rax]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_lin
    test eax, eax
    js .close_t_err
    inc r14d
    jmp .umt_lin
.umt_den:
    xor r14d, r14d
.umt_dlp:
    cmp r14d, 18
    jae .umt_close
    mov r8, [rsp + 856]
    mov rax, r14
    imul rax, rax, Dsv41DenseRef_size
    lea rdi, [r8 + Dsv41Layer.attn_norm + rax]
    mov esi, [rsp + 864]
    lea rdx, [rsp + 840]
    mov rcx, [rsp + 808]
    call wl_upload_dense
    test eax, eax
    js .close_t_err
    inc r14d
    jmp .umt_dlp
.umt_close:
    mov eax, DSV41_SYS_close
    mov edi, [rsp + 864]
    syscall
    inc r15d
    jmp .umt_lp

    ; Measure & upload resident MTP routed experts (model-mtp-0..2.safetensors).
    ; Allocate one small buffer for all 18 scale vectors (~17 MiB) and one
    ; independent kfd_alloc (~360 MiB) per trellis projection so we never need
    ; a 3.2 GiB multi-chunk contiguous VA span.
.mme_measure:
    xor r14d, r14d                  ; total scale bytes across 3 stages
    xor r15d, r15d
.mme_mlp:
    cmp r15d, DSV41_N_MTP
    jae .mme_alloc
    mov rax, r15
    imul rax, rax, Dsv41Layer_size
    lea r9, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.stages + rax + Dsv41Layer.rate_groups]
    mov rdi, r14
    mov esi, [r9 + Dsv41RateGroup.gate_suh_len]
    call wl_add_aligned
    mov rdi, rax
    mov esi, [r9 + Dsv41RateGroup.gate_svh_len]
    call wl_add_aligned
    mov rdi, rax
    mov esi, [r9 + Dsv41RateGroup.up_suh_len]
    call wl_add_aligned
    mov rdi, rax
    mov esi, [r9 + Dsv41RateGroup.up_svh_len]
    call wl_add_aligned
    mov rdi, rax
    mov esi, [r9 + Dsv41RateGroup.dn_suh_len]
    call wl_add_aligned
    mov rdi, rax
    mov esi, [r9 + Dsv41RateGroup.dn_svh_len]
    call wl_add_aligned
    mov r14, rax
    inc r15d
    jmp .mme_mlp

.mme_alloc:
    test r14, r14
    jz .step_ws
    mov rdi, r14
    add rdi, 0xFFFF
    and rdi, -0x10000
    mov r14, rdi
    mov esi, [rsp + 832]
    call kfd_alloc
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Weights.resident_mtp_experts_va], rax
    mov [rbx + Dsv41Weights.resident_mtp_experts_bytes], r14
    mov [rsp + 840], rax            ; scale cursor
    lea r9, [rsp + 840]
    mov [rsp + 888], r9             ; UPLOAD_SCALE cursor ptr -> Card 0 scale cursor

    xor r15d, r15d                  ; S = 0..2
.ume_lp:
    cmp r15d, DSV41_N_MTP
    jae .mtp_done
    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_pfx_mtp_exp]
    mov ecx, r15d
    call wl_join_1digit_path
    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err_open
    mov [rsp + 864], rax            ; mtp expert fd

    mov rax, r15
    imul rax, rax, Dsv41Layer_size
    lea r14, [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.stages + rax + Dsv41Layer.rate_groups]

    ; Allocate & upload each gate/up/dn trellis_pm independently (~360 MiB each)
    %macro UPLOAD_MTP_TR 3          ; off_field, len_field, idx_va_arr
        mov rdi, [r14 + Dsv41RateGroup.%2]
        test rdi, rdi
        jz %%skip_tr
        add rdi, 0xFFFF
        and rdi, -0x10000
        mov [rsp + 896], rdi
        mov esi, [rsp + 832]
        call kfd_alloc
        test rax, rax
        jz .close_s_err
        mov [r13 + Dsv41PackIndex.dspark + Dsv41DsparkIndex.%3 + r15*8], rax
        mov rcx, [rsp + 896]
        add [rbx + Dsv41Weights.resident_mtp_experts_bytes], rcx
        mov rcx, rax
        mov edi, [rsp + 864]
        mov rsi, [r14 + Dsv41RateGroup.%1]
        mov rdx, [r14 + Dsv41RateGroup.%2]
        mov r8, [rsp + 808]
        call wl_upload_span
        test eax, eax
        js .close_s_err
    %%skip_tr:
    %endmacro

    UPLOAD_MTP_TR gate_tr_off, gate_tr_len, mtp_expert_gate_tr_va
    UPLOAD_MTP_TR up_tr_off,   up_tr_len,   mtp_expert_up_tr_va
    UPLOAD_MTP_TR dn_tr_off,   dn_tr_len,   mtp_expert_dn_tr_va

    ; Upload 6 scale vectors (reusing UPLOAD_SCALE macro)
    UPLOAD_SCALE gate_suh_off, gate_suh_len, gate_suh_va
    UPLOAD_SCALE gate_svh_off, gate_svh_len, gate_svh_va
    UPLOAD_SCALE up_suh_off,   up_suh_len,   up_suh_va
    UPLOAD_SCALE up_svh_off,   up_svh_len,   up_svh_va
    UPLOAD_SCALE dn_suh_off,   dn_suh_len,   dn_suh_va
    UPLOAD_SCALE dn_svh_off,   dn_svh_len,   dn_svh_va

    mov eax, DSV41_SYS_close
    mov edi, [rsp + 864]
    syscall
    inc r15d
    jmp .ume_lp

.mtp_done:
    mov dword [rbx + Dsv41Weights.mtp_loaded], 1

    ; 6. Open model-layer-00..39.safetensors with O_RDONLY | O_DIRECT and init WsEngine
.step_ws:
    cmp dword [rbx + Dsv41Weights.n_expert_loaded], 0
    je .step_engram

    xor r15d, r15d                  ; L = 0..39
.open_ly:
    cmp r15d, DSV41_N_LAYERS
    jae .ws_setup
    mov rax, [rsp + 848]
    bt rax, r15
    jnc .open_ly_nx

    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_pfx_layer]
    mov ecx, r15d
    call wl_join_layer_path

    mov esi, DSV41_O_RDONLY
    cmp dword [r12 + Dsv41LoadCfg.use_odirect], 0
    je .do_open_ly
    or esi, DSV41_O_DIRECT
.do_open_ly:
    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    xor edx, edx
    syscall
    test rax, rax
    jns .ly_opened_od

    ; Fallback to buffered O_RDONLY if filesystem rejects O_DIRECT
    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err_open
    mov [rbx + Dsv41Weights.layer_fds + r15*4], eax
    jmp .open_ly_nx

.ly_opened_od:
    mov [rbx + Dsv41Weights.layer_fds + r15*4], eax
    cmp dword [r12 + Dsv41LoadCfg.use_odirect], 0
    je .open_ly_nx
    mov dword [rbx + Dsv41Weights.odirect_active], 1
.open_ly_nx:
    inc r15d
    jmp .open_ly

.ws_setup:
    ; Classify loaded experts into 3 size buckets and record exact 4 KiB-aligned bucket strides
    xor r14d, r14d                  ; max_slot_bytes across buckets
    xor r15d, r15d                  ; L = 0..39
.cls_l:
    cmp r15d, DSV41_N_LAYERS
    jae .cls_done
    mov rax, [rsp + 848]
    bt rax, r15
    jnc .cls_lnx

    xor ecx, ecx                    ; e = 0..383
.cls_e:
    cmp ecx, DSV41_N_EXPERTS
    jae .cls_lnx
    mov eax, r15d
    imul eax, eax, DSV41_N_EXPERTS
    add eax, ecx                    ; rec_id
    mov r8, rax
    shl r8, 6
    add r8, [rsp + 816]             ; WsRecDesc*

    ; rec_bytes = max(seg_dst_off[s] + seg_len[s]) over s = 0..3
    xor edx, edx                    ; rec_bytes
    xor r9d, r9d
.cls_seg:
    cmp r9d, 4
    jae .cls_assign
    mov r10d, [r8 + WsRecDesc.seg_len + r9*4]
    test r10d, r10d
    jz .cls_segnx
    add r10d, [r8 + WsRecDesc.seg_dst_off + r9*4]
    cmp r10d, edx
    cmova edx, r10d
.cls_segnx:
    inc r9d
    jmp .cls_seg

.cls_assign:
    test edx, edx
    jz .cls_enx
    xor r9d, r9d                    ; b = 0
    cmp edx, DSV41_BUCKET_CEIL_0
    jbe .cls_bset
    mov r9d, 1                      ; b = 1
    cmp edx, DSV41_BUCKET_CEIL_1
    jbe .cls_bset
    mov r9d, 2                      ; b = 2
    cmp edx, DSV41_BUCKET_CEIL_2
    jbe .cls_bset
    mov r9d, 3                      ; b = 3
    cmp edx, DSV41_BUCKET_CEIL_3
    jbe .cls_bset
    mov r9d, 4                      ; b = 4
    cmp edx, DSV41_BUCKET_CEIL_4
    jbe .cls_bset
    mov r9d, 5                      ; b = 5
    cmp edx, DSV41_BUCKET_CEIL_5
    jbe .cls_bset
    mov r9d, 6                      ; b = 6
    cmp edx, DSV41_BUCKET_CEIL_6
    jbe .cls_bset
    mov r9d, 7                      ; b = 7
.cls_bset:
%ifndef GFX1151
    cmp dword [rbx + Dsv41Weights.pp2], 0
    je .cls_bset_ok
    cmp r15d, [rbx + Dsv41Weights.split_layer]
    jb .cls_bset_ok
    add r9d, DSV41_N_SIZE_CLASSES   ; L20..39 -> buckets 8..15 (Card 1)
.cls_bset_ok:
%endif
    mov r10d, [rbx + Dsv41Weights.bucket_n_recs + r9*4]
    mov [rbx + Dsv41Weights.rec_bucket + rax], r9b
    mov [rbx + Dsv41Weights.rec_local_id + rax*2], r10w
    inc r10d
    mov [rbx + Dsv41Weights.bucket_n_recs + r9*4], r10d

    mov r10d, 1
    push rcx
    mov ecx, r9d
    shl r10d, cl
    pop rcx
    or [rbx + Dsv41Weights.bucket_active_mask], r10d

    mov eax, edx
    add rax, DSV41_PAGE_MASK
    and rax, ~DSV41_PAGE_MASK
    cmp rax, [rbx + Dsv41Weights.bucket_slot_bytes + r9*8]
    jbe .cls_chkmax
    mov [rbx + Dsv41Weights.bucket_slot_bytes + r9*8], rax
.cls_chkmax:
    cmp rax, r14
    cmova r14, rax
.cls_enx:
    inc ecx
    jmp .cls_e
.cls_lnx:
    inc r15d
    jmp .cls_l

.cls_done:
    test r14, r14
    jz .step_engram
    mov [rbx + Dsv41Weights.slot_bytes], r14

    ; Split Pool A VRAM budget FIRST when not in Unified mode, so Pool B
    ; allocates proportionally to ACTUAL remaining uncached experts!
    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_SSD_TO_UNIFIED
    je .split_pb
    mov rsi, [r12 + Dsv41LoadCfg.pool_a_bytes]
    test rsi, rsi
    jnz .have_pa
    mov rsi, WL_DEFAULT_POOL_A
.have_pa:
    mov rdi, rbx
    lea rdx, [rbx + Dsv41Weights.bucket_pool_a_slots]
    lea rcx, [rbx + Dsv41Weights.bucket_pool_a_bytes]
    xor r8d, r8d
    mov r9d, (DSV41_N_SIZE_CLASSES << 16) | 0
    call wl_split_budget
    mov [rbx + Dsv41Weights.pool_a_bytes], rax
    mov [rbx + Dsv41Weights.pool_a_slots], edx

%ifndef GFX1151
    ; In --pp2 mode, split Card 1 Pool A VRAM budget across buckets 8..15
    cmp dword [rbx + Dsv41Weights.pp2], 0
    je .split_pb
    mov rsi, [r12 + Dsv41LoadCfg.pool_a1_bytes]
    test rsi, rsi
    jnz .have_pa1
    mov rsi, 29 * 1024 * 1024 * 1024
.have_pa1:
    mov rdi, rbx
    lea rdx, [rbx + Dsv41Weights.bucket_pool_a_slots]
    lea rcx, [rbx + Dsv41Weights.bucket_pool_a_bytes]
    xor r8d, r8d
    mov r9d, (DSV41_N_BUCKETS << 16) | DSV41_N_SIZE_CLASSES
    call wl_split_budget
    mov [rbx + Dsv41Weights.pool_a1_bytes], rax
    mov [rbx + Dsv41Weights.pool_a1_slots], edx
%endif

.split_pb:
    ; Split Pool B budget across active buckets (0..15):
    ;   Mode 1 (RAM_TO_VRAM): full (r8d=1)
    ;   Mode 2 (SSD_TO_RAM_TO_VRAM): exclusive of Pool A (r8d=2)
    ;   Mode 3 (SSD_TO_UNIFIED): proportional to n_recs (r8d=0)
    mov rsi, [r12 + Dsv41LoadCfg.pool_b_bytes]
    test rsi, rsi
    jnz .have_pb
    mov rsi, WL_DEFAULT_POOL_B
.have_pb:
    xor r8d, r8d
    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_RAM_TO_VRAM
    je .pb_m1
    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_SSD_TO_RAM_TO_VRAM
    jne .pb_m_go
    mov r8d, 2
    jmp .pb_m_go
.pb_m1:
    mov r8d, 1
.pb_m_go:
    mov rdi, rbx
    lea rdx, [rbx + Dsv41Weights.bucket_pool_b_slots]
    lea rcx, [rbx + Dsv41Weights.bucket_pool_b_bytes]
    mov r9d, (DSV41_N_BUCKETS << 16) | 0
    call wl_split_budget
    mov [rbx + Dsv41Weights.pool_b_bytes], rax
    mov [rbx + Dsv41Weights.pool_b_slots], edx

.alloc_pools:
    ; Allocate one contiguous Pool B arena (shared across BOTH GPUs when --pp2!)
    mov rdi, [rbx + Dsv41Weights.pool_b_bytes]
    test rdi, rdi
    jz .err_kfd
    mov esi, WL_KFD_GTT_POOL_B
%ifndef GFX1151
    cmp dword [rbx + Dsv41Weights.pp2], 0
    je .alloc_pb_priv
    call wl_alloc_contig_shared
    jmp .alloc_pb_chk
.alloc_pb_priv:
%endif
    call wl_alloc_contig
.alloc_pb_chk:
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Weights.pool_b_va], rax
    mov rcx, rax
    xor r8d, r8d
.slice_pb:
    cmp r8d, DSV41_N_BUCKETS
    jae .od_probe
    mov rdx, [rbx + Dsv41Weights.bucket_pool_b_bytes + r8*8]
    test rdx, rdx
    jz .spb_nx
    mov [rbx + Dsv41Weights.bucket_pool_b_va + r8*8], rcx
    add rcx, rdx
.spb_nx:
    inc r8d
    jmp .slice_pb

.od_probe:
    ; Probe whether O_DIRECT can DMA directly into KFD Pool B VMA.
    ; On discrete GPUs / kernels where KFD GTT is VM_PFNMAP, direct DMA fails
    ; with -EFAULT. Probe an anonymous 4 KiB page next: if O_DIRECT works on
    ; regular RAM, keep O_DIRECT FDs open and enable WS_CFG_ODIRECT_BOUNCE
    ; (full NVMe bandwidth, zero Linux page-cache bloat). Only reopen buffered
    ; if the filesystem itself rejects O_DIRECT.
    cmp dword [rbx + Dsv41Weights.odirect_active], 0
    je .alloc_pa
    xor ecx, ecx
.od_find_fd:
    cmp ecx, DSV41_N_LAYERS
    jae .alloc_pa
    mov edi, [rbx + Dsv41Weights.layer_fds + rcx*4]
    test edi, edi
    jns .od_probe_go
    inc ecx
    jmp .od_find_fd
.od_probe_go:
    mov r14d, edi                   ; save probe fd
    mov eax, DSV41_SYS_pread64
    mov rsi, [rbx + Dsv41Weights.pool_b_va]
    mov edx, 4096
    xor r10d, r10d
    syscall
    cmp rax, 4096
    je .alloc_pa

    ; Direct DMA into Pool B rejected (VM_PFNMAP): test O_DIRECT into anonymous RAM
    xor edi, edi
    mov esi, 4096
    mov edx, WL_PROT_READ | WL_PROT_WRITE
    mov r10d, WL_MAP_PRIVATE | WL_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .od_reopen_buf
    mov r15, rax                    ; temp 4 KiB page
    mov eax, DSV41_SYS_pread64
    mov edi, r14d
    mov rsi, r15
    mov edx, 4096
    xor r10d, r10d
    syscall
    mov r14, rax                    ; save pread result
    mov eax, DSV41_SYS_munmap
    mov rdi, r15
    mov esi, 4096
    syscall
    cmp r14, 4096
    jne .od_reopen_buf
    mov dword [rbx + Dsv41Weights.odirect_active], 2 ; bounce mode
    jmp .alloc_pa

.od_reopen_buf:
    ; Filesystem rejects O_DIRECT: reopen all open layer FDs without O_DIRECT
    mov dword [rbx + Dsv41Weights.odirect_active], 0
    xor r15d, r15d
.od_reopen_lp:
    cmp r15d, DSV41_N_LAYERS
    jae .alloc_pa
    mov edi, [rbx + Dsv41Weights.layer_fds + r15*4]
    test edi, edi
    js .od_reopen_nx
    mov eax, DSV41_SYS_close
    syscall
    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_pfx_layer]
    mov ecx, r15d
    call wl_join_layer_path
    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err_open
    mov [rbx + Dsv41Weights.layer_fds + r15*4], eax
.od_reopen_nx:
    inc r15d
    jmp .od_reopen_lp

.alloc_pa:
    cmp qword [rbx + Dsv41Weights.pool_a_bytes], 0
    je .alloc_pa1
    mov rdi, [rbx + Dsv41Weights.pool_a_bytes]
    mov esi, WL_KFD_VRAM
    call wl_alloc_contig
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Weights.pool_a_va], rax
    mov rcx, rax
    xor r8d, r8d
.slice_pa:
    cmp r8d, DSV41_N_SIZE_CLASSES
    jae .alloc_pa1
    mov rdx, [rbx + Dsv41Weights.bucket_pool_a_bytes + r8*8]
    test rdx, rdx
    jz .spa_nx
    mov [rbx + Dsv41Weights.bucket_pool_a_va + r8*8], rcx
    add rcx, rdx
.spa_nx:
    inc r8d
    jmp .slice_pa

.alloc_pa1:
%ifndef GFX1151
    cmp dword [rbx + Dsv41Weights.pp2], 0
    je .alloc_ptrtbl
    cmp qword [rbx + Dsv41Weights.pool_a1_bytes], 0
    je .alloc_ptrtbl
    mov edi, 1
    call kfd_set_device
    mov rdi, [rbx + Dsv41Weights.pool_a1_bytes]
    mov esi, WL_KFD_VRAM
    call wl_alloc_contig
    mov r14, rax
    xor edi, edi
    call kfd_set_device
    test r14, r14
    jz .err_kfd
    mov [rbx + Dsv41Weights.pool_a1_va], r14
    mov rcx, r14
    mov r8d, DSV41_N_SIZE_CLASSES
.slice_pa1:
    cmp r8d, DSV41_N_BUCKETS
    jae .pa1_sum
    mov rdx, [rbx + Dsv41Weights.bucket_pool_a_bytes + r8*8]
    test rdx, rdx
    jz .spa1_nx
    mov [rbx + Dsv41Weights.bucket_pool_a_va + r8*8], rcx
    add rcx, rdx
.spa1_nx:
    inc r8d
    jmp .slice_pa1
.pa1_sum:
    mov rax, [rbx + Dsv41Weights.pool_a1_bytes]
    add [rbx + Dsv41Weights.pool_a_bytes], rax
    mov eax, [rbx + Dsv41Weights.pool_a1_slots]
    add [rbx + Dsv41Weights.pool_a_slots], eax
%endif

.alloc_ptrtbl:
    ; Allocate GPU-visible u64[15360] live VA pointer table (120 KiB, shared if --pp2)
    mov rdi, DSV41_TOTAL_RECS * 8
    mov esi, WL_KFD_GTT_CACHED
%ifndef GFX1151
    cmp dword [rbx + Dsv41Weights.pp2], 0
    je .pt_priv
    call kfd_alloc_shared
    jmp .pt_chk
.pt_priv:
%endif
    call kfd_alloc
.pt_chk:
    test rax, rax
    jz .err_kfd
    mov [rbx + Dsv41Weights.ptr_table_gpu], rax

    ; Compute combined WsEngine metadata arena across active buckets
    xor r14d, r14d                  ; total_meta_bytes
    xor r15d, r15d                  ; b = 0..DSV41_N_BUCKETS-1
.meta_lp:
    cmp r15d, DSV41_N_BUCKETS
    jae .meta_alloc
    mov qword [rsp + 1032 + r15*8], 0
    mov edi, [rbx + Dsv41Weights.bucket_n_recs + r15*4]
    test edi, edi
    jz .meta_nx
    mov esi, [rbx + Dsv41Weights.bucket_pool_b_slots + r15*4]
    mov edx, [rbx + Dsv41Weights.bucket_pool_a_slots + r15*4]
    call ws_meta_size
    add rax, 4095
    and rax, -4096
    mov [rsp + 1032 + r15*8], rax
    add r14, rax
.meta_nx:
    inc r15d
    jmp .meta_lp

.meta_alloc:
    mov [rbx + Dsv41Weights.ws_meta_bytes], r14
    xor edi, edi
    mov rsi, r14
    mov edx, WL_PROT_READ | WL_PROT_WRITE
    mov r10d, WL_MAP_PRIVATE | WL_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, DSV41_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err_mmap
    mov [rbx + Dsv41Weights.ws_meta_mem], rax
    mov [rsp + 1160], rax           ; meta_cursor

    ; Initialize one WsEngine per active size bucket
    mov qword [rsp + 1168], 0       ; b = 0..DSV41_N_BUCKETS-1
.ws_init_lp:
    mov r15, [rsp + 1168]
    cmp r15d, DSV41_N_BUCKETS
    jae .ws_init_done
    mov eax, [rbx + Dsv41Weights.bucket_n_recs + r15*4]
    test eax, eax
    jz .ws_init_nx

    lea rdi, [rsp + 656]
    xor eax, eax
    mov ecx, WsConfig_size / 8
    rep stosq

    mov eax, [rbx + Dsv41Weights.ws_mode]
    mov [rsp + 656 + WsConfig.mode], eax
    mov eax, [rbx + Dsv41Weights.bucket_n_recs + r15*4]
    mov [rsp + 656 + WsConfig.n_records], eax
    mov eax, [r12 + Dsv41LoadCfg.promote_thresh]
    test eax, eax
    jnz .pt_ok
    mov eax, 2
.pt_ok:
    mov [rsp + 656 + WsConfig.promote_thresh], eax
    mov dword [rsp + 656 + WsConfig.ssd_fd], -1
    mov rax, [rbx + Dsv41Weights.bucket_slot_bytes + r15*8]
    mov [rsp + 656 + WsConfig.slot_bytes], rax
    mov rax, [rbx + Dsv41Weights.bucket_pool_b_va + r15*8]
    mov [rsp + 656 + WsConfig.host_arena_cpu], rax
    mov [rsp + 656 + WsConfig.host_arena_gpu], rax
    mov eax, [rbx + Dsv41Weights.bucket_pool_b_slots + r15*4]
    mov [rsp + 656 + WsConfig.n_host_slots], eax
    mov eax, [rbx + Dsv41Weights.bucket_pool_a_slots + r15*4]
    mov [rsp + 656 + WsConfig.n_vram_slots], eax
    mov rax, [rbx + Dsv41Weights.bucket_pool_a_va + r15*8]
    mov [rsp + 656 + WsConfig.vram_arena_gpu], rax
    mov rax, [rsp + 1160]
    mov [rsp + 656 + WsConfig.meta_mem], rax
    mov rcx, [rsp + 1032 + r15*8]
    mov [rsp + 656 + WsConfig.meta_bytes], rcx
    add rax, rcx
    mov [rsp + 1160], rax
    mov qword [rsp + 656 + WsConfig.ptr_table_gpu], 0
    mov rax, [r12 + Dsv41LoadCfg.copy_ctx]
%ifndef GFX1151
    cmp dword [rbx + Dsv41Weights.pp2], 0
    je .ws_cc_ok
    cmp r15d, DSV41_N_SIZE_CLASSES
    jb .ws_cc_ok
    mov rax, [r12 + Dsv41LoadCfg.copy_ctx_c1]
.ws_cc_ok:
%endif
    mov [rsp + 656 + WsConfig.copy_ctx], rax
    mov rax, [r12 + Dsv41LoadCfg.copy_submit]
    mov [rsp + 656 + WsConfig.copy_submit], rax
    mov rax, [r12 + Dsv41LoadCfg.copy_done]
    mov [rsp + 656 + WsConfig.copy_done], rax
    mov rax, [r12 + Dsv41LoadCfg.copy_flush]
    mov [rsp + 656 + WsConfig.copy_flush], rax
    mov eax, [r12 + Dsv41LoadCfg.use_uring]
    mov [rsp + 656 + WsConfig.use_uring], eax
    mov dword [rsp + 656 + WsConfig.num_files], DSV41_N_LAYERS
    lea rax, [rbx + Dsv41Weights.layer_fds]
    mov [rsp + 656 + WsConfig.file_fds], rax
    mov eax, [rbx + Dsv41Weights.odirect_active]
    test eax, eax
    jz .ws_go_b
    mov ecx, WS_CFG_ODIRECT
    cmp eax, 2
    jne .ws_od_set
    or ecx, WS_CFG_ODIRECT_BOUNCE
.ws_od_set:
    mov [rsp + 656 + WsConfig.cfg_flags], ecx

.ws_go_b:
    mov rax, r15
    imul rax, rax, WsEngine_size
    lea rdi, [rbx + Dsv41Weights.ws_buckets + rax]
    lea rsi, [rsp + 656]
    call ws_init
    test eax, eax
    js .err_ws

.ws_init_nx:
    inc qword [rsp + 1168]
    jmp .ws_init_lp

.ws_init_done:
    mov dword [rbx + Dsv41Weights.ws_active], 1

    ; Register every loaded expert into its assigned size bucket (and preload in Mode 1)
    lea rdi, [rsp + 904]
    xor eax, eax
    mov ecx, DSV41_N_BUCKETS
    rep stosq
    xor r15d, r15d                  ; L = 0..39
.reg_l:
    cmp r15d, DSV41_N_LAYERS
    jae .step_engram
    mov rax, [rsp + 848]
    bt rax, r15
    jnc .reg_l_nx

    ; In Mode 1, open buffered fd for sequential preload of layer L into Pool B
    mov dword [rsp + 864], -1
    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_RAM_TO_VRAM
    jne .reg_e_init
    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_pfx_layer]
    mov ecx, r15d
    call wl_join_layer_path
    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err_open
    mov [rsp + 864], eax

.reg_e_init:
    xor r14d, r14d                  ; e = 0..383
.reg_e:
    cmp r14d, DSV41_N_EXPERTS
    jae .reg_l_close
    mov eax, r15d
    imul eax, eax, DSV41_N_EXPERTS
    add eax, r14d                   ; global rec_id
    mov [rsp + 872], rax

    movzx ecx, byte [rbx + Dsv41Weights.rec_bucket + rax]
    cmp ecx, DSV41_N_BUCKETS
    jae .reg_e_nx
    mov [rsp + 888], rcx            ; cur_bucket

    ; ws_set_rec(&w->ws_buckets[b], local_id, &descs[rec_id])
    mov rdx, rax
    shl rdx, 6
    add rdx, [rsp + 816]
    movzx esi, word [rbx + Dsv41Weights.rec_local_id + rax*2]
    mov rax, rcx
    imul rax, rax, WsEngine_size
    lea rdi, [rbx + Dsv41Weights.ws_buckets + rax]
    call ws_set_rec
    test eax, eax
    js .err_ws

    ; ws_set_rec_file(&w->ws_buckets[b], local_id, L)
    mov rax, [rsp + 872]
    movzx esi, word [rbx + Dsv41Weights.rec_local_id + rax*2]
    mov rax, [rsp + 888]
    imul rax, rax, WsEngine_size
    lea rdi, [rbx + Dsv41Weights.ws_buckets + rax]
    mov edx, r15d
    call ws_set_rec_file
    test eax, eax
    js .err_ws

    inc dword [rbx + Dsv41Weights.n_records_loaded]

    ; Mode 1: read 3 segments directly into bucket Pool B slot and call ws_preload_host
    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_RAM_TO_VRAM
    jne .reg_e_nx

    mov rcx, [rsp + 888]            ; b
    mov rax, [rsp + 904 + rcx*8]    ; preload_slot[b]
    imul rax, [rbx + Dsv41Weights.bucket_slot_bytes + rcx*8]
    add rax, [rbx + Dsv41Weights.bucket_pool_b_va + rcx*8]
    mov [rsp + 840], rax            ; slot_va

    mov rax, [rsp + 872]
    shl rax, 6
    add rax, [rsp + 816]
    mov [rsp + 856], rax            ; WsRecDesc*

    ; Copy segments 0..2 into slot_va + seg_dst_off[s]
    mov qword [rsp + 896], 0
.pl_seg:
    mov rcx, [rsp + 896]
    cmp ecx, 3
    jae .pl_reg
    mov r9, [rsp + 856]
    mov edx, [r9 + WsRecDesc.seg_len + rcx*4]
    test edx, edx
    jz .pl_seg_nx
    mov eax, [r9 + WsRecDesc.seg_dst_off + rcx*4]
    add rax, [rsp + 840]            ; dst_va
    mov edi, [rsp + 864]            ; fd
    mov rsi, [r9 + WsRecDesc.seg_off + rcx*8]
    mov rcx, rax
    mov r8, [rsp + 808]
    call wl_upload_span
    test eax, eax
    js .pl_err
.pl_seg_nx:
    inc qword [rsp + 896]
    jmp .pl_seg

.pl_err:
    mov eax, DSV41_SYS_close
    mov edi, [rsp + 864]
    syscall
    jmp .err_read

.pl_reg:
    mov rcx, [rsp + 888]            ; b
    mov rdx, [rsp + 904 + rcx*8]    ; preload_slot[b]
    mov rax, [rsp + 872]            ; global rec_id
    movzx esi, word [rbx + Dsv41Weights.rec_local_id + rax*2]
    mov rax, rcx
    imul rax, rax, WsEngine_size
    lea rdi, [rbx + Dsv41Weights.ws_buckets + rax]
    call ws_preload_host
    test eax, eax
    js .err_ws

    mov r8, [rbx + Dsv41Weights.ptr_table_gpu]
    test r8, r8
    jz .pl_inc
    mov rax, [rsp + 872]
    mov rdx, [rsp + 840]
    mov [r8 + rax*8], rdx
.pl_inc:
    mov rcx, [rsp + 888]
    inc qword [rsp + 904 + rcx*8]

.reg_e_nx:
    inc r14d
    jmp .reg_e

.reg_l_close:
    mov edi, [rsp + 864]
    test edi, edi
    js .reg_l_nx
    mov eax, DSV41_SYS_close
    syscall
.reg_l_nx:
    inc r15d
    jmp .reg_l

    ; 7. Open Engram shards if present on disk (missing shards skipped cleanly)
.step_engram:
    mov r14d, [r12 + Dsv41LoadCfg.engram_cache_rows]
    test r14d, r14d
    jnz .eng_chk0
    mov r14d, WL_DEFAULT_ENGRAM_ROWS

.eng_chk0:
    test dword [r13 + Dsv41PackIndex.globals + Dsv41Globals.engram_loaded_mask], 1
    jz .eng_chk1
    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_engram0]
    call wl_join_path

    ; Verify Engram shard file is fully downloaded before opening
    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .eng_chk1
    mov [rsp + 864], rax
    mov eax, DSV41_SYS_fstat
    mov edi, [rsp + 864]
    lea rsi, [rsp + 512]
    syscall
    mov [rsp + 896], rax
    mov eax, DSV41_SYS_close
    mov edi, [rsp + 864]
    syscall
    cmp qword [rsp + 896], 0
    js .eng_chk1
    mov rax, [r13 + Dsv41PackIndex.globals + Dsv41Globals.engram_s0 + Dsv41DenseRef.file_off]
    add rax, [r13 + Dsv41PackIndex.globals + Dsv41Globals.engram_s0 + Dsv41DenseRef.byte_len]
    cmp rax, [rsp + 512 + DSV41_STAT_SIZE_OFF]
    ja .eng_chk1

    ; Stack args for wl_open_engram_slot (keep 16B alignment: 4 qwords = 32 B)
    sub rsp, 32
    lea rax, [r13 + Dsv41PackIndex.globals + Dsv41Globals.engram_s0]
    mov [rsp + 0], rax
    mov [rsp + 8], r14
    mov eax, [r12 + Dsv41LoadCfg.use_uring]
    mov [rsp + 16], rax
    mov eax, [r12 + Dsv41LoadCfg.use_odirect]
    mov [rsp + 24], rax
    lea rdi, [rbx + Dsv41Weights.engram_tab0]
    lea rsi, [rbx + Dsv41Weights.engram_cache0]
    lea rdx, [rbx + Dsv41Weights.engram_cache_mem0]
    lea rcx, [rbx + Dsv41Weights.engram_cache_sz0]
    lea r8, [rsp + 32]
    lea r9, [r13 + Dsv41PackIndex.globals + Dsv41Globals.engram_w0]
    call wl_open_engram_slot
    add rsp, 32
    test eax, eax
    js .eng_chk1
    or dword [rbx + Dsv41Weights.engram_open_mask], 1

.eng_chk1:
    test dword [r13 + Dsv41PackIndex.globals + Dsv41Globals.engram_loaded_mask], 2
    jz .finish
    lea rdi, [rsp]
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    lea rdx, [s_wl_engram1]
    call wl_join_path

    mov eax, DSV41_SYS_open
    lea rdi, [rsp]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .finish
    mov [rsp + 864], rax
    mov eax, DSV41_SYS_fstat
    mov edi, [rsp + 864]
    lea rsi, [rsp + 512]
    syscall
    mov [rsp + 896], rax
    mov eax, DSV41_SYS_close
    mov edi, [rsp + 864]
    syscall
    cmp qword [rsp + 896], 0
    js .finish
    mov rax, [r13 + Dsv41PackIndex.globals + Dsv41Globals.engram_s1 + Dsv41DenseRef.file_off]
    add rax, [r13 + Dsv41PackIndex.globals + Dsv41Globals.engram_s1 + Dsv41DenseRef.byte_len]
    cmp rax, [rsp + 512 + DSV41_STAT_SIZE_OFF]
    ja .finish

    sub rsp, 32
    lea rax, [r13 + Dsv41PackIndex.globals + Dsv41Globals.engram_s1]
    mov [rsp + 0], rax
    mov [rsp + 8], r14
    mov eax, [r12 + Dsv41LoadCfg.use_uring]
    mov [rsp + 16], rax
    mov eax, [r12 + Dsv41LoadCfg.use_odirect]
    mov [rsp + 24], rax
    lea rdi, [rbx + Dsv41Weights.engram_tab1]
    lea rsi, [rbx + Dsv41Weights.engram_cache1]
    lea rdx, [rbx + Dsv41Weights.engram_cache_mem1]
    lea rcx, [rbx + Dsv41Weights.engram_cache_sz1]
    lea r8, [rsp + 32]
    lea r9, [r13 + Dsv41PackIndex.globals + Dsv41Globals.engram_w1]
    call wl_open_engram_slot
    add rsp, 32
    test eax, eax
    js .finish
    or dword [rbx + Dsv41Weights.engram_open_mask], 2

.finish:
    ; Step 8: Hot-expert pre-warm from expert_usage.json unless disabled
    cmp dword [rbx + Dsv41Weights.ws_active], 0
    je .sync_done
    mov eax, [rbx + Dsv41Weights.pool_b_slots]
    or eax, [rbx + Dsv41Weights.pool_a_slots]
    jz .sync_done
    mov eax, [r12 + Dsv41LoadCfg.warm_cache]
    test eax, eax
    js .sync_done                   ; warm_cache < 0 disables pre-warm
    jnz .do_warm                    ; warm_cache > 0 forces pre-warm
    ; warm_cache == 0 (default): skip if PLASM_DSV41_NO_WARM=1
    mov rdi, [rsp + 808]
    call wl_env_no_warm
    test eax, eax
    jnz .sync_done
.do_warm:
    mov rdi, rbx
    mov rsi, [r12 + Dsv41LoadCfg.pack_dir]
    mov edx, [r12 + Dsv41LoadCfg.warm_pct]
    call dsv41_warm_from_usage

.sync_done:
    mov rdi, rbx
    call wl_sync_agg_stats

    ; Release temporary scan & staging buffers
    mov rdi, [rsp + 808]
    test rdi, rdi
    jz .unmap_scan
    mov rsi, WL_STAGE_BYTES
    mov eax, DSV41_SYS_munmap
    syscall
.unmap_scan:
    mov rdi, [rsp + 816]
    test rdi, rdi
    jz .record_time
    mov rsi, [rsp + 824]
    mov eax, DSV41_SYS_munmap
    syscall

.record_time:
    call wl_now_ns
    sub rax, [rsp + 800]
    mov [rbx + Dsv41Weights.load_time_ns], rax

    test qword [rsp + 880], DSV41_LOAD_QUIET
    jnz .ok_ret
    mov rdi, rbx
    call dsv41_weights_print_summary
.ok_ret:
    xor eax, eax
    jmp .ret

.err_param:
    mov eax, WL_ERR_PARAM
    jmp .ret
.err_mmap:
    mov r15d, WL_ERR_MMAP
    jmp .cleanup_err
.err_scan:
    mov r15d, WL_ERR_SCAN
    jmp .cleanup_err
.err_incomplete:
    mov r15d, WL_ERR_INCOMPLETE
    jmp .cleanup_err
.err_kfd:
    mov r15d, WL_ERR_KFD_ALLOC
    jmp .cleanup_err
.err_open:
    mov r15d, WL_ERR_OPEN
    jmp .cleanup_err
.err_read:
    mov r15d, WL_ERR_READ
    jmp .cleanup_err
.err_ws:
    mov r15d, WL_ERR_WS_INIT
.cleanup_err:
    mov [rbx + Dsv41Weights.last_err], r15d
    mov rdi, [rsp + 808]
    test rdi, rdi
    jz .ce_scan
    mov rsi, WL_STAGE_BYTES
    mov eax, DSV41_SYS_munmap
    syscall
.ce_scan:
    mov rdi, [rsp + 816]
    test rdi, rdi
    jz .ce_unload
    mov rsi, [rsp + 824]
    mov eax, DSV41_SYS_munmap
    syscall
.ce_unload:
    mov rdi, rbx
    call dsv41_weights_unload
    mov [rbx + Dsv41Weights.last_err], r15d
    mov eax, r15d
.ret:
    add rsp, 1280
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; void dsv41_weights_unload(Dsv41Weights *w [rdi])
; Closes Engram tables, destroys WsEngine, closes layer fds, unmaps host mem.
; ============================================================================
dsv41_weights_unload:
    push rbx
    push r12
    sub rsp, 8
    mov rbx, rdi
    test rbx, rbx
    jz .done

    ; Close Engram tables and unmap RowCache arenas
    test dword [rbx + Dsv41Weights.engram_open_mask], 1
    jz .u_eng1
    lea rdi, [rbx + Dsv41Weights.engram_tab0]
    call engram_table_close
.u_eng1:
    test dword [rbx + Dsv41Weights.engram_open_mask], 2
    jz .u_ec0
    lea rdi, [rbx + Dsv41Weights.engram_tab1]
    call engram_table_close
.u_ec0:
    mov dword [rbx + Dsv41Weights.engram_open_mask], 0

    mov rdi, [rbx + Dsv41Weights.engram_cache_mem0]
    test rdi, rdi
    jz .u_ec1
    mov rsi, [rbx + Dsv41Weights.engram_cache_sz0]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + Dsv41Weights.engram_cache_mem0], 0
.u_ec1:
    mov rdi, [rbx + Dsv41Weights.engram_cache_mem1]
    test rdi, rdi
    jz .u_ws
    mov rsi, [rbx + Dsv41Weights.engram_cache_sz1]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + Dsv41Weights.engram_cache_mem1], 0

.u_ws:
    cmp dword [rbx + Dsv41Weights.ws_active], 0
    je .u_fds
    xor r12d, r12d
.u_ws_lp:
    cmp r12d, DSV41_N_BUCKETS
    jae .u_ws_done
    mov eax, [rbx + Dsv41Weights.bucket_active_mask]
    bt eax, r12d
    jnc .u_ws_nx
    mov rax, r12
    imul rax, rax, WsEngine_size
    lea rdi, [rbx + Dsv41Weights.ws_buckets + rax]
    call ws_destroy
.u_ws_nx:
    inc r12d
    jmp .u_ws_lp
.u_ws_done:
    mov dword [rbx + Dsv41Weights.bucket_active_mask], 0
    mov dword [rbx + Dsv41Weights.ws_active], 0

.u_fds:
    xor r12d, r12d
.fd_lp:
    cmp r12d, DSV41_N_LAYERS
    jae .u_meta
    mov edi, [rbx + Dsv41Weights.layer_fds + r12*4]
    test edi, edi
    js .fd_nx
    mov eax, DSV41_SYS_close
    syscall
    mov dword [rbx + Dsv41Weights.layer_fds + r12*4], -1
.fd_nx:
    inc r12d
    jmp .fd_lp

.u_meta:
    mov rdi, [rbx + Dsv41Weights.ws_meta_mem]
    test rdi, rdi
    jz .u_idx
    mov rsi, [rbx + Dsv41Weights.ws_meta_bytes]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + Dsv41Weights.ws_meta_mem], 0

.u_idx:
    mov rdi, [rbx + Dsv41Weights.idx]
    test rdi, rdi
    jz .done
    mov rsi, WL_IDX_MMAP_BYTES
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + Dsv41Weights.idx], 0

.done:
    add rsp, 8
    pop r12
    pop rbx
    ret

; ============================================================================
; void dsv41_weights_print_summary(const Dsv41Weights *w [rdi])
; Prints resident GiB, Pool A/B GiB, Engram status, and load time to stdout.
; ============================================================================
dsv41_weights_print_summary:
    push rbx
    push r12
    sub rsp, 8
    mov rbx, rdi

    ; Line 1: mode, target, io_uring, odirect
    lea rdi, [s_sum_hdr]
    call wl_print_str
    mov eax, [rbx + Dsv41Weights.ws_mode]
    cmp eax, WS_MODE_RAM_TO_VRAM
    je .m1
    cmp eax, WS_MODE_SSD_TO_RAM_TO_VRAM
    je .m2
    lea rdi, [s_sum_m3]
    jmp .m_pr
.m1:
    lea rdi, [s_sum_m1]
    jmp .m_pr
.m2:
    lea rdi, [s_sum_m2]
.m_pr:
    call wl_print_str
    lea rdi, [s_sum_gfx12]
    cmp dword [rbx + Dsv41Weights.is_unified], 0
    je .t_pr
    lea rdi, [s_sum_gfx11]
.t_pr:
    call wl_print_str
    lea rdi, [s_sum_uring]
    call wl_print_str
    mov rdi, [rbx + Dsv41Weights.ws + WsEngine.stats + WsStats.uring_active]
    call wl_print_u64
    lea rdi, [s_sum_odir]
    call wl_print_str
    mov edi, [rbx + Dsv41Weights.odirect_active]
    call wl_print_u64
    lea rdi, [s_sum_nl]
    call wl_print_str

    ; Line 2: resident GiB (globals + trunks + suh/svh scales across cards)
    lea rdi, [s_sum_res]
    call wl_print_str
    mov rax, [rbx + Dsv41Weights.resident_globals_bytes]
    add rax, [rbx + Dsv41Weights.resident_trunk_bytes]
    add rax, [rbx + Dsv41Weights.resident_trunk_c1_bytes]
    add rax, [rbx + Dsv41Weights.resident_pp2_l20_bytes]
    add rax, [rbx + Dsv41Weights.resident_scales_bytes]
    add rax, [rbx + Dsv41Weights.resident_scales_c1_bytes]
    imul rax, rax, 100
    add rax, (1 << 29)
    shr rax, 30
    mov rdi, rax
    call wl_print_fixed2

    lea rdi, [s_sum_res_g]
    call wl_print_str
    mov rax, [rbx + Dsv41Weights.resident_globals_bytes]
    imul rax, rax, 100
    add rax, (1 << 29)
    shr rax, 30
    mov rdi, rax
    call wl_print_fixed2

    lea rdi, [s_sum_res_t]
    call wl_print_str
    mov rax, [rbx + Dsv41Weights.resident_trunk_bytes]
    add rax, [rbx + Dsv41Weights.resident_trunk_c1_bytes]
    add rax, [rbx + Dsv41Weights.resident_pp2_l20_bytes]
    imul rax, rax, 100
    add rax, (1 << 29)
    shr rax, 30
    mov rdi, rax
    call wl_print_fixed2
    lea rdi, [s_sum_lbr]
    call wl_print_str
    mov edi, [rbx + Dsv41Weights.n_trunk_loaded]
    call wl_print_u64
    lea rdi, [s_sum_of40]
    call wl_print_str

    lea rdi, [s_sum_res_s]
    call wl_print_str
    mov rax, [rbx + Dsv41Weights.resident_scales_bytes]
    add rax, [rbx + Dsv41Weights.resident_scales_c1_bytes]
    imul rax, rax, 100
    add rax, (1 << 19)
    shr rax, 20
    mov rdi, rax
    call wl_print_fixed2
    lea rdi, [s_sum_mib_l]
    call wl_print_str
    mov edi, [rbx + Dsv41Weights.n_expert_loaded]
    call wl_print_u64
    lea rdi, [s_sum_of40_end]
    call wl_print_str

    ; Line 3: Pool A VRAM, Pool B RAM/Unified, records
    lea rdi, [s_sum_pa]
    call wl_print_str
    mov rax, [rbx + Dsv41Weights.pool_a_bytes]
    imul rax, rax, 100
    add rax, (1 << 29)
    shr rax, 30
    mov rdi, rax
    call wl_print_fixed2
    lea rdi, [s_sum_gib_p]
    call wl_print_str
    mov edi, [rbx + Dsv41Weights.pool_a_slots]
    call wl_print_u64

    lea rdi, [s_sum_pb]
    call wl_print_str
    mov rax, [rbx + Dsv41Weights.pool_b_bytes]
    imul rax, rax, 100
    add rax, (1 << 29)
    shr rax, 30
    mov rdi, rax
    call wl_print_fixed2
    lea rdi, [s_sum_gib_p]
    call wl_print_str
    mov edi, [rbx + Dsv41Weights.pool_b_slots]
    call wl_print_u64
    lea rdi, [s_sum_recs]
    call wl_print_str
    mov edi, [rbx + Dsv41Weights.n_records_loaded]
    call wl_print_u64
    lea rdi, [s_sum_of15k]
    call wl_print_str

    ; Line 3b: per-bucket slot breakdown
    cmp dword [rbx + Dsv41Weights.bucket_active_mask], 0
    je .sum_eng_line
    lea rdi, [s_sum_bkts]
    call wl_print_str
    xor r12d, r12d
.sum_b_lp:
    cmp r12d, DSV41_N_BUCKETS
    jae .sum_b_nl
    mov eax, [rbx + Dsv41Weights.bucket_active_mask]
    bt eax, r12d
    jnc .sum_b_nx
    lea rdi, [s_sum_b_pfx]
    call wl_print_str
    mov edi, r12d
    call wl_print_u64
    lea rdi, [s_sum_b_eq]
    call wl_print_str
    mov rax, [rbx + Dsv41Weights.bucket_slot_bytes + r12*8]
    imul rax, rax, 100
    add rax, (1 << 19)
    shr rax, 20
    mov rdi, rax
    call wl_print_fixed2
    lea rdi, [s_sum_b_mib]
    call wl_print_str
    mov edi, [rbx + Dsv41Weights.bucket_pool_b_slots + r12*4]
    call wl_print_u64
    lea rdi, [s_sum_b_sl]
    call wl_print_str
    mov edi, [rbx + Dsv41Weights.bucket_n_recs + r12*4]
    call wl_print_u64
    cmp dword [rbx + Dsv41Weights.pool_a_slots], 0
    je .sum_b_cl
    lea rdi, [s_sum_b_va]
    call wl_print_str
    mov edi, [rbx + Dsv41Weights.bucket_pool_a_slots + r12*4]
    call wl_print_u64
.sum_b_cl:
    lea rdi, [s_sum_b_rp]
    call wl_print_str
.sum_b_nx:
    inc r12d
    jmp .sum_b_lp
.sum_b_nl:
    lea rdi, [s_sum_nl]
    call wl_print_str

    ; Line 4: Engram status + load time
.sum_eng_line:
    cmp dword [rbx + Dsv41Weights.mtp_loaded], 0
    je .sum_eng_go
    lea rdi, [s_sum_mtp]
    call wl_print_str
    mov rax, [rbx + Dsv41Weights.resident_mtp_trunk_bytes]
    add rax, [rbx + Dsv41Weights.resident_mtp_experts_bytes]
    imul rax, rax, 100
    add rax, (1 << 29)
    shr rax, 30
    mov rdi, rax
    call wl_print_fixed2
    lea rdi, [s_sum_mtp_end]
    call wl_print_str
.sum_eng_go:
    lea rdi, [s_sum_eng]
    call wl_print_str
    mov eax, [rbx + Dsv41Weights.engram_open_mask]
    cmp eax, 3
    je .eng_both
    cmp eax, 1
    je .eng_l1
    cmp eax, 2
    je .eng_l14
    lea rdi, [s_sum_eng_none]
    jmp .eng_pr
.eng_both:
    lea rdi, [s_sum_eng_both]
    jmp .eng_pr
.eng_l1:
    lea rdi, [s_sum_eng_l1]
    jmp .eng_pr
.eng_l14:
    lea rdi, [s_sum_eng_l14]
.eng_pr:
    call wl_print_str

    lea rdi, [s_sum_time]
    call wl_print_str
    mov rax, [rbx + Dsv41Weights.load_time_ns]
    xor edx, edx
    mov rcx, 10000000               ; centisecond divisor (1e7 ns)
    div rcx
    mov rdi, rax
    call wl_print_fixed2
    lea rdi, [s_sum_sec]
    call wl_print_str

    add rsp, 8
    pop r12
    pop rbx
    ret

; ============================================================================
; void dsv41_weights_get_stats(const Dsv41Weights *w [rdi], WsStats *out [rsi])
; Aggregates WsStats across all active size buckets into out.
; ============================================================================
dsv41_weights_get_stats:
    test rdi, rdi
    jz .gs_ret
    test rsi, rsi
    jz .gs_ret
    ; Zero out
    xor eax, eax
    mov ecx, WsStats_size / 8
    mov r8, rsi
.gs_z:
    mov [r8], rax
    add r8, 8
    dec ecx
    jnz .gs_z

    xor ecx, ecx
.gs_b:
    cmp ecx, DSV41_N_BUCKETS
    jae .gs_ret
    mov eax, [rdi + Dsv41Weights.bucket_active_mask]
    bt eax, ecx
    jnc .gs_nx
    mov rax, rcx
    imul rax, rax, WsEngine_size
    lea r8, [rdi + Dsv41Weights.ws_buckets + rax + WsEngine.stats]
    mov r9, [r8 + WsStats.vram_hits]
    add [rsi + WsStats.vram_hits], r9
    mov r9, [r8 + WsStats.vram_misses]
    add [rsi + WsStats.vram_misses], r9
    mov r9, [r8 + WsStats.host_hits]
    add [rsi + WsStats.host_hits], r9
    mov r9, [r8 + WsStats.host_misses]
    add [rsi + WsStats.host_misses], r9
    mov r9, [r8 + WsStats.direct_gtt_reads]
    add [rsi + WsStats.direct_gtt_reads], r9
    mov r9, [r8 + WsStats.h2d_copies]
    add [rsi + WsStats.h2d_copies], r9
    mov r9, [r8 + WsStats.h2d_bytes]
    add [rsi + WsStats.h2d_bytes], r9
    mov r9, [r8 + WsStats.ssd_reads]
    add [rsi + WsStats.ssd_reads], r9
    mov r9, [r8 + WsStats.ssd_bytes]
    add [rsi + WsStats.ssd_bytes], r9
    mov r9, [r8 + WsStats.vram_evictions]
    add [rsi + WsStats.vram_evictions], r9
    mov r9, [r8 + WsStats.host_evictions]
    add [rsi + WsStats.host_evictions], r9
    mov r9, [r8 + WsStats.uring_active]
    or [rsi + WsStats.uring_active], r9
.gs_nx:
    inc ecx
    jmp .gs_b
.gs_ret:
    ret

; ============================================================================
; i32 dsv41_weights_prefetch_batch(Dsv41Weights *w [rdi], const u32 *rec_ids [rsi],
;                                  u32 count [edx], u32 flags [ecx])
; Partitions rec_ids across size buckets and submits concurrent prefetches.
; ============================================================================
dsv41_weights_prefetch_batch:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 4200
    ; Stack: [0..4095]=b_ids[16][64], [4096..4159]=b_cnt[16], [4160]=flags, [4168]=rem, [4176]=cur_ids
    mov rbx, rdi
    mov [rsp + 4176], rsi
    mov [rsp + 4168], rdx
    mov [rsp + 4160], rcx
    test rbx, rbx
    jz .pf_err
    cmp dword [rbx + Dsv41Weights.ws_active], 0
    je .pf_err

.pf_chunk:
    mov r12, [rsp + 4168]
    test r12d, r12d
    jz .pf_ok
    mov r13d, WL_BATCH_CHUNK
    cmp r12d, r13d
    cmovb r13d, r12d                ; chunk_cnt

    xor eax, eax
    mov [rsp + 4096], rax
    mov [rsp + 4104], rax
    mov [rsp + 4112], rax
    mov [rsp + 4120], rax
    mov [rsp + 4128], rax
    mov [rsp + 4136], rax
    mov [rsp + 4144], rax
    mov [rsp + 4152], rax

    mov r14, [rsp + 4176]           ; chunk rec_ids
    xor ecx, ecx
.pf_part:
    cmp ecx, r13d
    jae .pf_disp
    mov eax, [r14 + rcx*4]
    cmp eax, DSV41_TOTAL_RECS
    jae .pf_err
    movzx r8d, byte [rbx + Dsv41Weights.rec_bucket + rax]
    cmp r8d, DSV41_N_BUCKETS
    jae .pf_err
    movzx r9d, word [rbx + Dsv41Weights.rec_local_id + rax*2]
    mov r10d, [rsp + 4096 + r8*4]
    mov r11, r8
    shl r11, 8                      ; b * 256 (64 * 4)
    add r11, rsp
    mov [r11 + r10*4], r9d
    inc r10d
    mov [rsp + 4096 + r8*4], r10d
    inc ecx
    jmp .pf_part

.pf_disp:
    xor r15d, r15d                  ; b = 0..DSV41_N_BUCKETS-1
.pf_b_lp:
    cmp r15d, DSV41_N_BUCKETS
    jae .pf_chunk_nx
    mov edx, [rsp + 4096 + r15*4]
    test edx, edx
    jz .pf_b_nx
    mov rax, r15
    imul rax, rax, WsEngine_size
    lea rdi, [rbx + Dsv41Weights.ws_buckets + rax]
    mov rsi, r15
    shl rsi, 8
    add rsi, rsp
    mov ecx, [rsp + 4160]
    call ws_prefetch_batch
    test eax, eax
    js .pf_err
.pf_b_nx:
    inc r15d
    jmp .pf_b_lp

.pf_chunk_nx:
    mov eax, r13d
    sub [rsp + 4168], rax
    shl rax, 2
    add [rsp + 4176], rax
    jmp .pf_chunk

.pf_ok:
    xor eax, eax
    jmp .pf_ret
.pf_err:
    mov eax, -1
.pf_ret:
    add rsp, 4200
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; i32 dsv41_weights_resolve_batch(Dsv41Weights *w [rdi], const u32 *rec_ids [rsi],
;                                 u32 count [edx], u32 flags [ecx], u64 *out_vas [r8])
; Waits on per-bucket WsEngines, scatters VAs to out_vas & ptr_table_gpu, and
; syncs aggregate stats into w->ws.stats.
; ============================================================================
dsv41_weights_resolve_batch:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8808
    ; Stack: [0..4095]=b_ids[16][64], [4096..8191]=b_pos[16][64], [8192..8703]=tmp_vas[64],
    ;        [8704..8767]=b_cnt[16], [8768]=flags, [8776]=rem, [8784]=cur_ids
    ;        r12=cur_out_vas
    mov rbx, rdi
    mov [rsp + 8784], rsi
    mov [rsp + 8776], rdx
    mov [rsp + 8768], rcx
    mov r12, r8                     ; out_vas (may be NULL)
    test rbx, rbx
    jz .rs_err
    cmp dword [rbx + Dsv41Weights.ws_active], 0
    je .rs_err

.rs_chunk:
    mov rax, [rsp + 8776]
    test eax, eax
    jz .rs_sync
    mov r13d, WL_BATCH_CHUNK
    cmp eax, r13d
    cmovb r13d, eax                 ; chunk_cnt

    xor eax, eax
    mov [rsp + 8704], rax
    mov [rsp + 8712], rax
    mov [rsp + 8720], rax
    mov [rsp + 8728], rax
    mov [rsp + 8736], rax
    mov [rsp + 8744], rax
    mov [rsp + 8752], rax
    mov [rsp + 8760], rax

    mov r14, [rsp + 8784]           ; chunk rec_ids
    xor ecx, ecx
.rs_part:
    cmp ecx, r13d
    jae .rs_disp
    mov eax, [r14 + rcx*4]
    cmp eax, DSV41_TOTAL_RECS
    jae .rs_err
    movzx r8d, byte [rbx + Dsv41Weights.rec_bucket + rax]
    cmp r8d, DSV41_N_BUCKETS
    jae .rs_err
    movzx r9d, word [rbx + Dsv41Weights.rec_local_id + rax*2]
    mov r10d, [rsp + 8704 + r8*4]
    mov r11, r8
    shl r11, 8
    add r11, rsp
    mov [r11 + r10*4], r9d
    mov [r11 + 4096 + r10*4], ecx
    inc r10d
    mov [rsp + 8704 + r8*4], r10d
    inc ecx
    jmp .rs_part

.rs_disp:
    xor r15d, r15d                  ; b = 0..DSV41_N_BUCKETS-1
.rs_b_lp:
    cmp r15d, DSV41_N_BUCKETS
    jae .rs_chunk_nx
    mov edx, [rsp + 8704 + r15*4]
    test edx, edx
    jz .rs_b_nx
    mov rax, r15
    imul rax, rax, WsEngine_size
    lea rdi, [rbx + Dsv41Weights.ws_buckets + rax]
    mov rsi, r15
    shl rsi, 8
    add rsi, rsp
    mov ecx, [rsp + 8768]
    lea r8, [rsp + 8192]            ; tmp_vas[64]
    call ws_wait_batch
    test eax, eax
    js .rs_err

    ; Scatter resolved VAs to out_vas[orig_i] and ptr_table_gpu[global_rec_id]
    mov r8d, [rsp + 8704 + r15*4]   ; n_b
    mov r9, r15
    shl r9, 8
    lea r9, [rsp + 4096 + r9]       ; &b_pos[b][0]
    mov r10, [rbx + Dsv41Weights.ptr_table_gpu]
    mov r14, [rsp + 8784]           ; chunk rec_ids
    xor ecx, ecx
.rs_scat:
    cmp ecx, r8d
    jae .rs_b_nx
    mov eax, [r9 + rcx*4]           ; orig_i
    mov rdx, [rsp + 8192 + rcx*8]   ; va
    test r12, r12
    jz .rs_pt
    mov [r12 + rax*8], rdx
.rs_pt:
    test r10, r10
    jz .rs_snx
    mov r11d, [r14 + rax*4]         ; global rec_id
    mov [r10 + r11*8], rdx
.rs_snx:
    inc ecx
    jmp .rs_scat

.rs_b_nx:
    inc r15d
    jmp .rs_b_lp

.rs_chunk_nx:
    mov eax, r13d
    sub [rsp + 8776], rax
    mov rcx, rax
    shl rcx, 2
    add [rsp + 8784], rcx
    test r12, r12
    jz .rs_chunk
    shl rax, 3
    add r12, rax
    jmp .rs_chunk

.rs_sync:
    mov rdi, rbx
    call wl_sync_agg_stats
    xor eax, eax
    jmp .rs_ret

.rs_err:
    mov eax, -1
.rs_ret:
    add rsp, 8808
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; void dsv41_weights_unpin_batch(Dsv41Weights *w [rdi], const u32 *rec_ids [rsi],
;                                u32 count [edx])
; Routes unpin calls to each record's size bucket.
; ============================================================================
dsv41_weights_unpin_batch:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 4200
    ; Stack: [0..4095]=b_ids[16][64], [4096..4159]=b_cnt[16], [4168]=rem, [4176]=cur_ids
    mov rbx, rdi
    mov [rsp + 4176], rsi
    mov [rsp + 4168], rdx
    test rbx, rbx
    jz .up_done
    cmp dword [rbx + Dsv41Weights.ws_active], 0
    je .up_done

.up_chunk:
    mov r12, [rsp + 4168]
    test r12d, r12d
    jz .up_done
    mov r13d, WL_BATCH_CHUNK
    cmp r12d, r13d
    cmovb r13d, r12d

    xor eax, eax
    mov [rsp + 4096], rax
    mov [rsp + 4104], rax
    mov [rsp + 4112], rax
    mov [rsp + 4120], rax
    mov [rsp + 4128], rax
    mov [rsp + 4136], rax
    mov [rsp + 4144], rax
    mov [rsp + 4152], rax

    mov r14, [rsp + 4176]
    xor ecx, ecx
.up_part:
    cmp ecx, r13d
    jae .up_disp
    mov eax, [r14 + rcx*4]
    cmp eax, DSV41_TOTAL_RECS
    jae .up_pnx
    movzx r8d, byte [rbx + Dsv41Weights.rec_bucket + rax]
    cmp r8d, DSV41_N_BUCKETS
    jae .up_pnx
    movzx r9d, word [rbx + Dsv41Weights.rec_local_id + rax*2]
    mov r10d, [rsp + 4096 + r8*4]
    mov r11, r8
    shl r11, 8
    add r11, rsp
    mov [r11 + r10*4], r9d
    inc r10d
    mov [rsp + 4096 + r8*4], r10d
.up_pnx:
    inc ecx
    jmp .up_part

.up_disp:
    xor r15d, r15d
.up_b_lp:
    cmp r15d, DSV41_N_BUCKETS
    jae .up_chunk_nx
    mov edx, [rsp + 4096 + r15*4]
    test edx, edx
    jz .up_b_nx
    mov rax, r15
    imul rax, rax, WsEngine_size
    lea rdi, [rbx + Dsv41Weights.ws_buckets + rax]
    mov rsi, r15
    shl rsi, 8
    add rsi, rsp
    call ws_unpin_batch
.up_b_nx:
    inc r15d
    jmp .up_b_lp

.up_chunk_nx:
    mov eax, r13d
    sub [rsp + 4168], rax
    shl rax, 2
    add [rsp + 4176], rax
    jmp .up_chunk

.up_done:
    add rsp, 4200
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Read-only strings
; ============================================================================
section .rodata

s_wl_proc_env:      db "/proc/self/environ", 0
s_wl_env_nowarm:    db "PLASM_DSV41_NO_WARM=", 0
s_wl_globals:       db "model-globals.safetensors", 0
s_wl_pfx_trunk:     db "model-trunk-", 0
s_wl_pfx_layer:     db "model-layer-", 0
s_wl_dot_st:        db ".safetensors", 0
s_wl_engram0:       db "engram-model-00047-of-00048.safetensors", 0
s_wl_engram1:       db "engram-model-00048-of-00048.safetensors", 0
s_wl_pfx_mtp_trunk: db "model-mtp-trunk-", 0
s_wl_pfx_mtp_exp:   db "model-mtp-", 0
s_sum_mtp:          db "[DSV41-LOAD] dspark=resident (", 0
s_sum_mtp_end:      db " GiB, 3 stages)", 10, 0

s_sum_hdr:          db "[DSV41-LOAD] mode=", 0
s_sum_m1:           db "RAM->VRAM", 0
s_sum_m2:           db "SSD->RAM->VRAM", 0
s_sum_m3:           db "SSD->Unified", 0
s_sum_gfx12:        db " (gfx1201)", 0
s_sum_gfx11:        db " (gfx1151)", 0
s_sum_uring:        db " io_uring=", 0
s_sum_odir:         db " odirect=", 0
s_sum_nl:           db 10, 0

s_sum_res:          db "[DSV41-LOAD] resident=", 0
s_sum_res_g:        db " GiB (globals=", 0
s_sum_res_t:        db " GiB, trunks=", 0
s_sum_lbr:          db " GiB [", 0
s_sum_of40:         db "/40], suh/svh=", 0
s_sum_res_s:        db "", 0
s_sum_mib_l:        db " MiB [", 0
s_sum_of40_end:     db "/40])", 10, 0

s_sum_pa:           db "[DSV41-LOAD] pool_a=", 0
s_sum_gib_p:        db " GiB (", 0
s_sum_pb:           db " slots) | pool_b=", 0
s_sum_recs:         db " slots) | records=", 0
s_sum_of15k:        db "/15360", 10, 0

s_sum_bkts:         db "[DSV41-LOAD] buckets:", 0
s_sum_b_pfx:        db " B", 0
s_sum_b_eq:         db "=", 0
s_sum_b_mib:        db "MiB(", 0
s_sum_b_sl:         db "/", 0
s_sum_b_va:         db " a=", 0
s_sum_b_rp:         db ")", 0

s_sum_eng:          db "[DSV41-LOAD] engram=", 0
s_sum_eng_both:     db "open [L1, L14]", 0
s_sum_eng_l1:       db "partial [L1]", 0
s_sum_eng_l14:      db "partial [L14]", 0
s_sum_eng_none:     db "not present (partial pack)", 0
s_sum_time:         db " | load_time=", 0
s_sum_sec:          db " s", 10, 0

section .note.GNU-stack noalloc noexec nowrite progbits
