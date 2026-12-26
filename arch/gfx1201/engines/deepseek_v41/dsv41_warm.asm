; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/dsv41_warm.asm
; Zero-Libc Hot-Expert Pre-Warm for DeepSeek-V4.1-Flash 3-Bucket WsEngine.
;
; Reads <pack_dir>/expert_usage.json (per-layer routed expert visit counts)
; or falls back to layer-interleaved round-robin when absent, sorts experts
; per size bucket by usage, and preloads top Pool B (and Pool A VRAM on
; Mode 1/2) slots in io_uring waves ordered coolest-to-hottest so the
; hottest experts sit at the MRU head of each pool's LRU list.
;
; Exports (x86-64 System V ABI, zero libc):
;   dsv41_warm_from_usage(w, pack_dir, max_warm_pct) -> i32
; ============================================================================

bits 64
default rel

%include "dsv41_consts.inc"

%define WM_SYS_read             0
%define WM_SYS_write            1
%define WM_SYS_open             2
%define WM_SYS_close            3
%define WM_SYS_fstat            5
%define WM_SYS_mmap             9
%define WM_SYS_munmap           11
%define WM_SYS_clock_gettime    228
%define WM_CLOCK_MONOTONIC      1
%define WM_PROT_READ            1
%define WM_PROT_WRITE           2
%define WM_MAP_PRIVATE          2
%define WM_MAP_ANONYMOUS        0x20

%define WM_USAGE_BYTES          (DSV41_TOTAL_RECS * 4)
%define WM_KEYS_BYTES           (DSV41_TOTAL_RECS * 8)
%define WM_SCRATCH_BYTES        ((WM_USAGE_BYTES + WM_KEYS_BYTES + 4095) & ~4095)
%define WM_MAX_JSON_BYTES       (4 * 1024 * 1024)
%define WM_WAVE_MAX             32

extern ws_prefetch_batch
extern ws_wait_batch
extern ws_unpin_batch

section .text

global dsv41_warm_from_usage

; ============================================================================
; Internal: wm_now_ns() -> rax (CLOCK_MONOTONIC nanoseconds)
; ============================================================================
wm_now_ns:
    sub rsp, 24
    mov edi, WM_CLOCK_MONOTONIC
    lea rsi, [rsp]
    mov eax, WM_SYS_clock_gettime
    syscall
    mov rax, [rsp]
    imul rax, rax, 1000000000
    add rax, [rsp + 8]
    add rsp, 24
    ret

; ============================================================================
; Internal: wm_write_all(buf [rdi], len [rsi])
; ============================================================================
wm_write_all:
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
    mov eax, WM_SYS_write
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
; Internal: wm_print_str(zstr [rdi])
; ============================================================================
wm_print_str:
    xor ecx, ecx
.len:
    cmp byte [rdi + rcx], 0
    je .go
    inc rcx
    jmp .len
.go:
    mov rsi, rcx
    jmp wm_write_all

; ============================================================================
; Internal: wm_print_u64(val [rdi])
; ============================================================================
wm_print_u64:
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
    call wm_write_all
    add rsp, 40
    ret

; ============================================================================
; Internal: wm_print_fixed2(val_x100 [rdi])
; ============================================================================
wm_print_fixed2:
    push rbx
    sub rsp, 16
    mov rax, rdi
    xor edx, edx
    mov r8d, 100
    div r8
    mov rbx, rdx
    mov rdi, rax
    call wm_print_u64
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
    call wm_write_all
    add rsp, 16
    pop rbx
    ret

; ============================================================================
; Internal: wm_join_path(dst [rdi], dir [rsi], suffix [rdx])
; ============================================================================
wm_join_path:
    xor ecx, ecx
.d:
    mov al, [rsi + rcx]
    test al, al
    jz .sl
    cmp ecx, 440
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
; Internal: wm_parse_usage_json(path [rdi], out_usage [rsi]) -> eax (1 ok, 0 fail)
; Parses {"layers": [[u32 x 384] x 40]} from expert_usage.json into out_usage.
; ============================================================================
wm_parse_usage_json:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 168                    ; [0..143]=stat, [144]=buf, [152]=map_sz, [160]=file_sz

    mov r12, rsi                    ; u32 out_usage[15360]
    mov qword [rsp + 144], 0
    mov qword [rsp + 152], 0

    mov eax, WM_SYS_open
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .fail
    mov ebx, eax                    ; fd

    mov eax, WM_SYS_fstat
    mov edi, ebx
    lea rsi, [rsp]
    syscall
    test rax, rax
    js .close_fail

    mov r13, [rsp + DSV41_STAT_SIZE_OFF]
    test r13, r13
    jz .close_fail
    cmp r13, WM_MAX_JSON_BYTES
    ja .close_fail
    mov [rsp + 160], r13

    lea rsi, [r13 + 4096]
    and rsi, -4096
    mov [rsp + 152], rsi
    xor edi, edi
    mov edx, WM_PROT_READ | WM_PROT_WRITE
    mov r10d, WM_MAP_PRIVATE | WM_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, WM_SYS_mmap
    syscall
    cmp rax, -4095
    jae .close_fail
    mov [rsp + 144], rax
    mov r14, rax                    ; buf

    ; Read full file into buf
    xor r15d, r15d                  ; done
.rd_lp:
    cmp r15, r13
    jae .rd_done
    mov eax, WM_SYS_read
    mov edi, ebx
    lea rsi, [r14 + r15]
    mov rdx, r13
    sub rdx, r15
    syscall
    cmp rax, -DSV41_EINTR
    je .rd_lp
    test rax, rax
    jle .close_fail
    add r15, rax
    jmp .rd_lp

.rd_done:
    mov eax, WM_SYS_close
    mov edi, ebx
    syscall
    mov ebx, -1
    mov byte [r14 + r13], 0

    ; Locate `"layers"` followed by optional whitespace, `:`, optional whitespace, `[`
    mov r8, r14                     ; cur
    lea r9, [r14 + r13]             ; end
.find_key:
    lea rax, [r8 + 8]
    cmp rax, r9
    jae .unmap_fail
    cmp byte [r8 + 0], '"'
    jne .fk_nx
    cmp byte [r8 + 1], 'l'
    jne .fk_nx
    cmp byte [r8 + 2], 'a'
    jne .fk_nx
    cmp byte [r8 + 3], 'y'
    jne .fk_nx
    cmp byte [r8 + 4], 'e'
    jne .fk_nx
    cmp byte [r8 + 5], 'r'
    jne .fk_nx
    cmp byte [r8 + 6], 's'
    jne .fk_nx
    cmp byte [r8 + 7], '"'
    jne .fk_nx
    add r8, 8
.fk_ws1:
    cmp r8, r9
    jae .unmap_fail
    mov al, [r8]
    cmp al, ' '
    je .fk_ws1_i
    cmp al, 9
    je .fk_ws1_i
    cmp al, 10
    je .fk_ws1_i
    cmp al, 13
    je .fk_ws1_i
    jmp .fk_colon
.fk_ws1_i:
    inc r8
    jmp .fk_ws1
.fk_colon:
    cmp byte [r8], ':'
    jne .fk_nx
    inc r8
.fk_ws2:
    cmp r8, r9
    jae .unmap_fail
    mov al, [r8]
    cmp al, ' '
    je .fk_ws2_i
    cmp al, 9
    je .fk_ws2_i
    cmp al, 10
    je .fk_ws2_i
    cmp al, 13
    je .fk_ws2_i
    jmp .fk_ob
.fk_ws2_i:
    inc r8
    jmp .fk_ws2
.fk_ob:
    cmp byte [r8], '['
    jne .fk_nx
    inc r8
    jmp .parse_layers
.fk_nx:
    inc r8
    jmp .find_key

.parse_layers:
    xor ebp, ebp                    ; out_idx = 0..15359
    xor r10d, r10d                  ; L = 0..39
.lay_lp:
    cmp r10d, DSV41_N_LAYERS
    jae .parse_ok
    ; Find '[' opening layer array
.find_arr:
    cmp r8, r9
    jae .unmap_fail
    mov al, [r8]
    inc r8
    cmp al, '['
    je .in_arr
    cmp al, ']'
    je .unmap_fail
    jmp .find_arr

.in_arr:
    xor r11d, r11d                  ; e = 0..383
.exp_lp:
    cmp r11d, DSV41_N_EXPERTS
    jae .end_arr
.skip_sep:
    cmp r8, r9
    jae .unmap_fail
    mov al, [r8]
    cmp al, ' '
    je .ss_i
    cmp al, 9
    je .ss_i
    cmp al, 10
    je .ss_i
    cmp al, 13
    je .ss_i
    cmp al, ','
    je .ss_i
    jmp .rd_num
.ss_i:
    inc r8
    jmp .skip_sep

.rd_num:
    xor ecx, ecx                    ; val
    xor edx, edx                    ; got_digit
.num_lp:
    cmp r8, r9
    jae .num_done
    movzx eax, byte [r8]
    sub eax, '0'
    cmp eax, 9
    ja .num_done
    mov edx, 1
    imul ecx, ecx, 10
    add ecx, eax
    inc r8
    jmp .num_lp
.num_done:
    test edx, edx
    jz .unmap_fail
    mov [r12 + rbp*4], ecx
    inc ebp
    inc r11d
    jmp .exp_lp

.end_arr:
    cmp r8, r9
    jae .unmap_fail
    mov al, [r8]
    inc r8
    cmp al, ']'
    jne .end_arr
    inc r10d
    jmp .lay_lp

.parse_ok:
    mov eax, WM_SYS_munmap
    mov rdi, [rsp + 144]
    mov rsi, [rsp + 152]
    syscall
    mov eax, 1
    jmp .ret

.close_fail:
    mov eax, WM_SYS_close
    mov edi, ebx
    syscall
.unmap_fail:
    mov rdi, [rsp + 144]
    test rdi, rdi
    jz .fail
    mov rsi, [rsp + 152]
    mov eax, WM_SYS_munmap
    syscall
.fail:
    xor eax, eax
.ret:
    add rsp, 168
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: wm_sift_down(arr [rdi], root [rsi], end [rdx])
; Max-heap sift-down for ascending heapsort on u64 array.
; ============================================================================
wm_sift_down:
.lp:
    lea r8, [rsi + rsi + 1]         ; left = 2*root + 1
    cmp r8, rdx
    jae .done
    mov r9, rsi                     ; swap_idx = root
    mov r10, [rdi + r9*8]           ; arr[swap_idx]
    mov r11, [rdi + r8*8]           ; arr[left]
    cmp r11, r10
    jbe .chk_r
    mov r9, r8
    mov r10, r11
.chk_r:
    lea rcx, [r8 + 1]               ; right = left + 1
    cmp rcx, rdx
    jae .do_swap
    mov r11, [rdi + rcx*8]
    cmp r11, r10
    jbe .do_swap
    mov r9, rcx
.do_swap:
    cmp r9, rsi
    je .done
    mov rax, [rdi + rsi*8]
    mov rcx, [rdi + r9*8]
    mov [rdi + rsi*8], rcx
    mov [rdi + r9*8], rax
    mov rsi, r9
    jmp .lp
.done:
    ret

; ============================================================================
; Internal: wm_heapsort_u64(arr [rdi], n [rsi])
; In-place ascending heapsort of n u64 elements.
; ============================================================================
wm_heapsort_u64:
    cmp rsi, 2
    jb .ret_fast
    push rbx
    push r12
    push r13
    mov rbx, rdi                    ; arr
    mov r12, rsi                    ; n

    ; Build max-heap
    mov r13, r12
    shr r13, 1
.build:
    test r13, r13
    jz .extract_init
    dec r13
    mov rdi, rbx
    mov rsi, r13
    mov rdx, r12
    call wm_sift_down
    jmp .build

.extract_init:
    mov r13, r12
.extract:
    dec r13
    jz .done
    mov rax, [rbx]
    mov rcx, [rbx + r13*8]
    mov [rbx], rcx
    mov [rbx + r13*8], rax
    mov rdi, rbx
    xor esi, esi
    mov rdx, r13
    call wm_sift_down
    jmp .extract

.done:
    pop r13
    pop r12
    pop rbx
.ret_fast:
    ret

; ============================================================================
; Internal: wm_run_range(w [rdi], ws_b [rsi], keys [rdx], start_idx [rcx],
;                        end_idx [r8], wave_cap [r9d], flags [rsp+8]) -> eax
; Bulk-loads keys[start_idx..end_idx-1] in io_uring waves and unpins each wave.
; Returns number of experts loaded (>=0) or -1 on error.
; ============================================================================
wm_run_range:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 552
    ; Stack: [0..127]=lids[32], [128..255]=gids[32], [256..511]=vas[32],
    ;        [512]=w, [520]=end_idx, [528]=wave_cap, [536]=loaded_cnt, [544]=cur_wcnt
    mov [rsp + 512], rdi            ; Dsv41Weights*
    mov rbx, rsi                    ; WsEngine* ws_b
    mov r12, rdx                    ; u64* keys
    mov r13, rcx                    ; idx = start_idx
    mov [rsp + 520], r8             ; end_idx
    mov eax, r9d
    cmp eax, WM_WAVE_MAX
    jbe .cap_ok
    mov eax, WM_WAVE_MAX
.cap_ok:
    cmp eax, 1
    jae .cap_min
    mov eax, 1
.cap_min:
    mov [rsp + 528], rax            ; wave_cap
    mov r14d, [rbp + 16]            ; ws flags
    mov qword [rsp + 536], 0        ; loaded_cnt

.wave_lp:
    mov rax, [rsp + 520]
    cmp r13, rax
    jae .ok
    sub rax, r13                    ; rem
    mov rcx, [rsp + 528]
    cmp rax, rcx
    cmova rax, rcx
    mov r15d, eax                   ; wave_cnt
    mov [rsp + 544], rax

    ; Extract local_ids and global_rec_ids from packed keys
    xor ecx, ecx
.ext_lp:
    cmp ecx, r15d
    jae .do_io
    lea rdx, [r13 + rcx]
    mov rax, [r12 + rdx*8]
    mov r8d, eax
    and r8d, 0xFFFF                 ; local_id
    mov [rsp + rcx*4], r8d
    shr rax, 16
    and eax, 0xFFFF                 ; global_rec_id
    mov [rsp + 128 + rcx*4], eax
    inc ecx
    jmp .ext_lp

.do_io:
    mov rdi, rbx
    lea rsi, [rsp]
    mov edx, r15d
    mov ecx, r14d
    call ws_prefetch_batch
    test eax, eax
    js .err

    mov rdi, rbx
    lea rsi, [rsp]
    mov edx, r15d
    mov ecx, r14d
    lea r8, [rsp + 256]
    call ws_wait_batch
    test eax, eax
    js .err

    ; Update ptr_table_gpu[global_rec_id] = va
    mov r8, [rsp + 512]
    mov r9, [r8 + Dsv41Weights.ptr_table_gpu]
    test r9, r9
    jz .unpin
    xor ecx, ecx
.pt_lp:
    cmp ecx, r15d
    jae .unpin
    mov eax, [rsp + 128 + rcx*4]
    mov rdx, [rsp + 256 + rcx*8]
    mov [r9 + rax*8], rdx
    inc ecx
    jmp .pt_lp

.unpin:
    mov rdi, rbx
    lea rsi, [rsp]
    mov edx, r15d
    call ws_unpin_batch

    mov rax, [rsp + 544]
    add r13, rax
    add [rsp + 536], rax
    jmp .wave_lp

.ok:
    mov eax, [rsp + 536]
    jmp .ret
.err:
    mov eax, -1
.ret:
    add rsp, 552
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; i32 dsv41_warm_from_usage(Dsv41Weights *w [rdi], const char *pack_dir [rsi],
;                           u32 max_warm_pct [edx])
; Returns number of slots warmed (>=0), or <0 on error.
; ============================================================================
dsv41_warm_from_usage:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 632
    ; Stack: [0..511]=path_buf, [512]=t0, [520]=scratch, [528]=max_pct,
    ;        [536]=pack_dir, [544]=total_b, [552]=total_a, [560]=bucket_idx,
    ;        [568]=b_cnt, [576]=warm_b_tgt, [584]=warm_a_tgt, [592]=ws_b_ptr,
    ;        [600]=total_bytes, [608]=bytes_before

    mov rbx, rdi                    ; Dsv41Weights*
    mov [rsp + 536], rsi            ; pack_dir
    test rbx, rbx
    jz .ret_zero
    cmp dword [rbx + Dsv41Weights.ws_active], 0
    je .ret_zero

    mov eax, edx
    test eax, eax
    jnz .pct_nz
    mov eax, DSV41_DEFAULT_WARM_PCT
.pct_nz:
    cmp eax, 100
    jbe .pct_ok
    mov eax, 100
.pct_ok:
    mov [rsp + 528], rax

    call wm_now_ns
    mov [rsp + 512], rax

    ; Allocate scratch buffer: usage[15360] (u32) + keys[15360] (u64)
    xor edi, edi
    mov rsi, WM_SCRATCH_BYTES
    mov edx, WM_PROT_READ | WM_PROT_WRITE
    mov r10d, WM_MAP_PRIVATE | WM_MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    mov eax, WM_SYS_mmap
    syscall
    cmp rax, -4095
    jae .ret_err
    mov [rsp + 520], rax
    mov r12, rax                    ; usage[15360]
    lea r13, [r12 + WM_USAGE_BYTES] ; keys[15360]

    ; Try parsing <pack_dir>/expert_usage.json
    mov rsi, [rsp + 536]
    test rsi, rsi
    jz .fallback_usage
    lea rdi, [rsp]
    lea rdx, [s_wm_usage_json]
    call wm_join_path
    lea rdi, [rsp]
    mov rsi, r12
    call wm_parse_usage_json
    test eax, eax
    jnz .warm_buckets

.fallback_usage:
    ; Round-robin priority across layers when expert_usage.json is absent
    xor ecx, ecx                    ; L = 0..39
.fb_l:
    cmp ecx, DSV41_N_LAYERS
    jae .warm_buckets
    mov eax, ecx
    imul eax, eax, DSV41_N_EXPERTS
    mov r8d, DSV41_N_LAYERS
    sub r8d, ecx                    ; 40 - L
    xor edx, edx                    ; e = 0..383
.fb_e:
    cmp edx, DSV41_N_EXPERTS
    jae .fb_lnx
    mov r9d, DSV41_N_EXPERTS
    sub r9d, edx                    ; 384 - e
    shl r9d, 6
    or r9d, r8d
    lea r10d, [eax + edx]
    mov [r12 + r10*4], r9d
    inc edx
    jmp .fb_e
.fb_lnx:
    inc ecx
    jmp .fb_l

.warm_buckets:
    ; Snapshot pre-warm bytes across active buckets so warm_bytes_loaded is exact
    xor r14d, r14d
    xor ecx, ecx
.pre_st_lp:
    cmp ecx, DSV41_N_BUCKETS
    jae .pre_st_done
    mov eax, [rbx + Dsv41Weights.bucket_active_mask]
    bt eax, ecx
    jnc .pre_st_nx
    mov rax, rcx
    imul rax, rax, WsEngine_size
    lea r8, [rbx + Dsv41Weights.ws_buckets + rax]
    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_RAM_TO_VRAM
    je .pre_st_h2d
    add r14, [r8 + WsEngine.stats + WsStats.ssd_bytes]
    jmp .pre_st_nx
.pre_st_h2d:
    add r14, [r8 + WsEngine.stats + WsStats.h2d_bytes]
.pre_st_nx:
    inc ecx
    jmp .pre_st_lp
.pre_st_done:
    mov [rsp + 608], r14            ; bytes_before

    mov qword [rsp + 544], 0        ; total_b
    mov qword [rsp + 552], 0        ; total_a
    mov qword [rsp + 560], 0        ; b = 0..2

.b_lp:
    mov r14, [rsp + 560]
    cmp r14d, DSV41_N_BUCKETS
    jae .after_buckets
    mov eax, [rbx + Dsv41Weights.bucket_active_mask]
    bt eax, r14d
    jnc .b_nx

    mov r15d, [rbx + Dsv41Weights.bucket_n_recs + r14*4]
    test r15d, r15d
    jz .b_nx

    ; Compute ws_buckets[b] pointer
    mov rax, r14
    imul rax, rax, WsEngine_size
    lea rax, [rbx + Dsv41Weights.ws_buckets + rax]
    mov [rsp + 592], rax

    ; Compute warm_b_tgt and warm_a_tgt for bucket b
    mov ecx, [rbx + Dsv41Weights.bucket_pool_b_slots + r14*4]
    mov edx, [rbx + Dsv41Weights.bucket_pool_a_slots + r14*4]
    mov r8, [rsp + 528]             ; max_pct

    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_RAM_TO_VRAM
    jne .tgt_ssd

    ; Mode 1: Pool B is already resident; only warm Pool A VRAM if enabled
    test edx, edx
    jz .b_nx
    mov eax, edx
    imul rax, r8
    xor edx, edx
    mov r9d, 100
    div r9
    test eax, eax
    jnz .m1_nz
    mov eax, 1
.m1_nz:
    cmp eax, r15d
    cmova eax, r15d
    mov [rsp + 576], rax            ; warm_b_tgt = warm_a_tgt
    mov [rsp + 584], rax            ; warm_a_tgt
    jmp .collect_keys

.tgt_ssd:
    ; Exclusive Pool A + Pool B warm targets:
    ;   warm_a_tgt = hottest experts that fit in Pool A VRAM (0 in Unified mode)
    ;   warm_b_tgt = NEXT hottest experts that fit in Pool B RAM (zero overlap with Pool A!)
    xor eax, eax
    mov ecx, [rbx + Dsv41Weights.bucket_pool_a_slots + r14*4]
    test ecx, ecx
    jz .sa_set
    ; If Pool A has enough slots for ALL experts in this bucket, warm 100%!
    cmp ecx, r15d
    jb .sa_pct
    mov eax, r15d
    jmp .sa_set
.sa_pct:
    mov eax, ecx
    imul rax, r8
    xor edx, edx
    mov r9d, 100
    div r9
    test eax, eax
    jnz .sa_nz
    mov eax, 1
.sa_nz:
    cmp eax, r15d
    cmova eax, r15d
.sa_set:
    mov [rsp + 584], rax            ; warm_a_tgt

    xor eax, eax
    mov ecx, [rbx + Dsv41Weights.bucket_pool_b_slots + r14*4]
    test ecx, ecx
    jz .sb_set
    mov r10d, r15d
    sub r10d, [rsp + 584]           ; remaining experts not in Pool A
    jbe .sb_set
    ; If Pool B has enough slots for ALL remaining experts in this bucket, warm 100%!
    cmp ecx, r10d
    jb .sb_pct
    mov eax, r10d
    jmp .sb_set
.sb_pct:
    mov eax, ecx
    imul rax, r8
    xor edx, edx
    mov r9d, 100
    div r9
    test eax, eax
    jnz .sb_nz
    mov eax, 1
.sb_nz:
    cmp eax, r10d
    cmova eax, r10d
.sb_set:
    mov [rsp + 576], rax            ; warm_b_tgt (exclusive of Pool A)
    or rax, [rsp + 584]
    jz .b_nx

.collect_keys:
    ; Gather all loaded global_rec_ids belonging to bucket r14d
    xor ecx, ecx                    ; cnt
    xor edx, edx                    ; rec_id = 0..15359
.ck_lp:
    cmp edx, DSV41_TOTAL_RECS
    jae .ck_done
    movzx eax, byte [rbx + Dsv41Weights.rec_bucket + rdx]
    cmp eax, r14d
    jne .ck_nx
    mov eax, [r12 + rdx*4]          ; usage[rec_id]
    shl rax, 32
    mov r8d, edx
    shl r8, 16
    or rax, r8
    movzx r9d, word [rbx + Dsv41Weights.rec_local_id + rdx*2]
    or rax, r9
    mov [r13 + rcx*8], rax
    inc ecx
.ck_nx:
    inc edx
    jmp .ck_lp

.ck_done:
    test ecx, ecx
    jz .b_nx
    mov [rsp + 568], rcx            ; b_cnt
    cmp [rsp + 576], rcx
    jbe .tgt_clamped
    mov [rsp + 576], rcx
.tgt_clamped:
    cmp [rsp + 584], rcx
    jbe .tga_clamped
    mov [rsp + 584], rcx
.tga_clamped:

    ; Sort bucket keys ascending so [cnt - warm_a_tgt .. cnt - 1] is coolest -> hottest for Pool A,
    ; and [cnt - warm_a_tgt - warm_b_tgt .. cnt - warm_a_tgt) is coolest -> hottest for Pool B.
    mov rdi, r13
    mov rsi, rcx
    call wm_heapsort_u64

    ; Phase A (VRAM FIRST): load hottest [cnt - warm_a_tgt .. cnt) directly into Pool A.
    ; In Mode 2, ws_release_host_slot frees each wave's Pool B staging slots immediately
    ; after H2D completes so 100% of Pool B remains free for Phase B!
    mov rax, [rsp + 584]
    test rax, rax
    jz .phase_b_ram
    mov rcx, [rsp + 568]
    sub rcx, rax                    ; start_idx = cnt - warm_a_tgt
    mov r8, [rsp + 568]             ; end_idx = cnt

    mov r9d, [rbx + Dsv41Weights.bucket_pool_a_slots + r14*4]
    mov eax, [rbx + Dsv41Weights.bucket_pool_b_slots + r14*4]
    cmp r9d, eax
    cmova r9d, eax
    sub rsp, 16
    mov qword [rsp + 0], WS_FLAG_FORCE_VRAM
    mov rdi, rbx
    mov rsi, [rsp + 592 + 16]
    mov rdx, r13
    call wm_run_range
    add rsp, 16
    test eax, eax
    js .b_nx
    add [rsp + 552], rax

.phase_b_ram:
    ; Phase B (RAM EXCLUSIVE): load NEXT hottest [cnt - warm_a_tgt - warm_b_tgt .. cnt - warm_a_tgt)
    ; into Pool B ONLY (zero duplicates of Pool A!).
    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_RAM_TO_VRAM
    je .b_nx
    mov rax, [rsp + 576]
    test rax, rax
    jz .b_nx
    mov r8, [rsp + 568]
    sub r8, [rsp + 584]             ; end_idx = cnt - warm_a_tgt
    mov rcx, r8
    sub rcx, rax                    ; start_idx = end_idx - warm_b_tgt
    cmp rcx, r8
    jae .b_nx

    mov r9d, [rbx + Dsv41Weights.bucket_pool_b_slots + r14*4]
    sub rsp, 16
    mov qword [rsp + 0], WS_FLAG_NO_PROMOTE
    mov rdi, rbx
    mov rsi, [rsp + 592 + 16]
    mov rdx, r13
    call wm_run_range
    add rsp, 16
    test eax, eax
    js .b_nx
    add [rsp + 544], rax

.b_nx:
    inc qword [rsp + 560]
    jmp .b_lp

.after_buckets:
    ; Accumulate bytes read during warm-up and reset runtime stats counters
    xor r14d, r14d                  ; total_bytes
    xor r15d, r15d                  ; uring_any
    xor ecx, ecx
.st_lp:
    cmp ecx, DSV41_N_BUCKETS
    jae .st_done
    mov eax, [rbx + Dsv41Weights.bucket_active_mask]
    bt eax, ecx
    jnc .st_nx
    mov rax, rcx
    imul rax, rax, WsEngine_size
    lea r8, [rbx + Dsv41Weights.ws_buckets + rax]
    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_RAM_TO_VRAM
    je .st_h2d
    add r14, [r8 + WsEngine.stats + WsStats.ssd_bytes]
    jmp .st_clr
.st_h2d:
    add r14, [r8 + WsEngine.stats + WsStats.h2d_bytes]
.st_clr:
    or r15, [r8 + WsEngine.stats + WsStats.uring_active]
    ; Zero the 11 runtime counters (preserving uring_active at +0x58)
    xor eax, eax
    mov [r8 + WsEngine.stats + WsStats.vram_hits], rax
    mov [r8 + WsEngine.stats + WsStats.vram_misses], rax
    mov [r8 + WsEngine.stats + WsStats.host_hits], rax
    mov [r8 + WsEngine.stats + WsStats.host_misses], rax
    mov [r8 + WsEngine.stats + WsStats.direct_gtt_reads], rax
    mov [r8 + WsEngine.stats + WsStats.h2d_copies], rax
    mov [r8 + WsEngine.stats + WsStats.h2d_bytes], rax
    mov [r8 + WsEngine.stats + WsStats.ssd_reads], rax
    mov [r8 + WsEngine.stats + WsStats.ssd_bytes], rax
    mov [r8 + WsEngine.stats + WsStats.vram_evictions], rax
    mov [r8 + WsEngine.stats + WsStats.host_evictions], rax
.st_nx:
    inc ecx
    jmp .st_lp

.st_done:
    ; Subtract pre-warm bytes_before so standalone mid-session warm calls report exact bytes
    mov rax, [rsp + 608]
    cmp r14, rax
    jae .sub_ok
    xor r14d, r14d
    jmp .sub_done
.sub_ok:
    sub r14, rax
.sub_done:
    ; Zero aggregate mirror stats and keep uring_active
    lea rdi, [rbx + Dsv41Weights.ws + WsEngine.stats]
    xor eax, eax
    mov ecx, WsStats_size / 8
    rep stosq
    mov [rbx + Dsv41Weights.ws + WsEngine.stats + WsStats.uring_active], r15

    call wm_now_ns
    sub rax, [rsp + 512]
    cmp rax, 1
    jae .el_ok
    mov rax, 1
.el_ok:
    mov r15, rax                    ; elapsed_ns

    mov [rsp + 600], r14
    mov eax, [rsp + 544]
    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_SSD_TO_RAM_TO_VRAM
    jne .chk_m1_cnt
    add eax, [rsp + 552]            ; Mode 2 exclusive: total unique resident = Pool B + Pool A
    jmp .save_cnts
.chk_m1_cnt:
    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_RAM_TO_VRAM
    jne .save_cnts
    mov eax, [rsp + 552]
.save_cnts:
    mov [rbx + Dsv41Weights.warm_slots_loaded], eax
    mov ecx, [rsp + 552]
    mov [rbx + Dsv41Weights.warm_vram_loaded], ecx
    mov [rbx + Dsv41Weights.warm_bytes_loaded], r14
    mov [rbx + Dsv41Weights.warm_time_ns], r15

    ; Unmap scratch buffer
    mov eax, WM_SYS_munmap
    mov rdi, [rsp + 520]
    mov rsi, WM_SCRATCH_BYTES
    syscall

    ; Print summary unless DSV41_LOAD_QUIET
    test dword [rbx + Dsv41Weights.load_flags], DSV41_LOAD_QUIET
    jnz .done_ret

    lea rdi, [s_wm_pfx]
    call wm_print_str
    mov edi, [rbx + Dsv41Weights.warm_slots_loaded]
    call wm_print_u64
    lea rdi, [s_wm_slash]
    call wm_print_str
    mov edi, [rbx + Dsv41Weights.pool_b_slots]
    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_SSD_TO_RAM_TO_VRAM
    jne .chk_m1_tot
    add edi, [rbx + Dsv41Weights.pool_a_slots]
    jmp .pr_tot
.chk_m1_tot:
    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_RAM_TO_VRAM
    jne .pr_tot
    mov edi, [rbx + Dsv41Weights.pool_a_slots]
.pr_tot:
    call wm_print_u64
    lea rdi, [s_wm_slots]
    call wm_print_str

    ; GiB * 100
    mov rax, [rsp + 600]
    imul rax, rax, 100
    add rax, (1 << 29)
    shr rax, 30
    mov rdi, rax
    call wm_print_fixed2
    lea rdi, [s_wm_gib_in]
    call wm_print_str

    ; sec * 100
    mov rax, r15
    xor edx, edx
    mov rcx, 10000000
    div rcx
    mov rdi, rax
    call wm_print_fixed2
    lea rdi, [s_wm_s_bw]
    call wm_print_str

    ; GB/s * 100 = (bytes * 100) / elapsed_ns
    mov rax, [rsp + 600]
    imul rax, rax, 100
    xor edx, edx
    div r15
    mov rdi, rax
    call wm_print_fixed2
    lea rdi, [s_wm_gbs]
    call wm_print_str

    cmp dword [rbx + Dsv41Weights.ws_mode], WS_MODE_SSD_TO_RAM_TO_VRAM
    jne .pr_nl
    cmp dword [rbx + Dsv41Weights.warm_vram_loaded], 0
    je .pr_nl
    lea rdi, [s_wm_vram]
    call wm_print_str
    mov edi, [rbx + Dsv41Weights.warm_vram_loaded]
    call wm_print_u64
    lea rdi, [s_wm_ram]
    call wm_print_str
    mov edi, [rsp + 544]
    call wm_print_u64
    lea rdi, [s_wm_vram_end]
    call wm_print_str
.pr_nl:
    lea rdi, [s_wm_nl]
    call wm_print_str

.done_ret:
    mov eax, [rbx + Dsv41Weights.warm_slots_loaded]
    jmp .ret

.ret_zero:
    xor eax, eax
    jmp .ret
.ret_err:
    mov eax, -1
.ret:
    add rsp, 632
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

section .rodata

s_wm_usage_json:    db "expert_usage.json", 0
s_wm_pfx:           db "[DSV41-WARM] preloaded ", 0
s_wm_slash:         db "/", 0
s_wm_slots:         db " slots (", 0
s_wm_gib_in:        db " GiB) in ", 0
s_wm_s_bw:          db " s (", 0
s_wm_gbs:           db " GB/s)", 0
s_wm_vram:          db " [vram=", 0
s_wm_ram:           db ", ram=", 0
s_wm_vram_end:      db "]", 0
s_wm_nl:            db 10, 0

section .note.GNU-stack noalloc noexec nowrite progbits
