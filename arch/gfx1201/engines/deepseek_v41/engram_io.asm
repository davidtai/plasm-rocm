; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/engram_io.asm
; Zero-Libc DeepSeek-V4.1 SSD Engram Reader: 4-Gram Hash, 8-Way RowCache,
; and Direct O_DIRECT + io_uring / pread64 Shard Reader.
;
; Mirrors Sushi's src/engram.zig, src/engram_store.zig, and
; src/dsv41/dsv41_engram.zig (NumPy PCG64 SeedSequence multipliers, prime
; bucket offsets, compressed vocab unpacker, 8-way LFU-LRU + dual-generation
; doorkeeper RowCache, and deduplicated batched O_DIRECT reads).
;
; Exports (x86-64 System V ABI, zero libc):
;   engram_unpack_token_map(out_map, packed, packed_len, vocab) -> i32
;   engram_hash_init(h, pad_comp, comp_vocab, vocab_sz, rows0, rows1) -> i32
;   engram_hash_rows(h, hist, hist_len, ids, ids_len, out)
;   engram_cache_meta_size(cap_rows, wl, sl) -> u64
;   engram_cache_init(rc, mem, mem_bytes, cap_rows, wl, sl) -> i32
;   engram_cache_lookup(rc, ids, count, out_w, out_s, out_missed) -> u32
;   engram_cache_insert(rc, ids, miss_idx, n_miss, in_w, in_s)
;   engram_table_open(tab, cfg) -> i32
;   engram_table_close(tab)
;   engram_table_read_rows(tab, row_ids, count, out_w, out_s) -> i32
;   engram_table_submit_async(tab, row_ids, n_rows, dst_w, dst_s) -> i32
;   engram_table_reap_async(tab) -> i32
; ============================================================================

bits 64
default rel

%include "dsv41_consts.inc"

%define PCG_MULT_HI     0x2360ED051FC65DA4
%define PCG_MULT_LO     0x4385DF649FCCF645
%define SS_INIT_A       0x43B0D7E5
%define SS_MULT_A       0x931E8875
%define SS_INIT_B       0x8B51F9DD
%define SS_MULT_B       0x58F38DED
%define SS_MIX_A        0xCA01F9DD
%define SS_MIX_B        0x4973F715
%define ENGRAM_BOUNCE_STRIDE 16384              ; 8K weights + 8K scales per unique row
%define ENGRAM_BOUNCE_BYTES  (DSV41_ENGRAM_BATCH_MAX * ENGRAM_BOUNCE_STRIDE)

; Async submit/reap state stored inside EngramTable._pad (+0xD0..+0xFF, 48 B)
%define ET_ASYNC_CTX         0xD0
%define ET_ASYNC_PEND        0xD8
%define ET_ASYNC_FLAGS       0xDC               ; bit 0 = active, bit 1 = uring_submitted
%define ET_ASYNC_DST_W       0xE0
%define ET_ASYNC_DST_S       0xE8
%define ET_ASYNC_NROWS       0xF0
%define ET_ASYNC_NMISS       0xF4
%define ET_ASYNC_NUNIQ       0xF8
%define ET_ASYNC_NSQES       0xFC

%define ENGRAM_ASYNC_CTX_SZ   65536
%define ENGRAM_ASYNC_MAX_ROWS 7680
%define AC_UNIQ_IDS           0x0000            ; u32[64]  (256 B)
%define AC_W_PADS             0x0100            ; u32[64]  (256 B)
%define AC_S_PADS             0x0200            ; u32[64]  (256 B)
%define AC_MIN_OK             0x0300            ; u64[128] (1024 B)
%define AC_WAVE_END           0x0700            ; u32
%define AC_SQES_REM_SUB       0x0704            ; u32
%define AC_MISSED             0x0800            ; u32[7680] (30720 B)
%define AC_ROW_IDS            0x8000            ; u32[7680] (30720 B)

; Copy rcx bytes from rsi -> rdi using rep movsq (256B = 32 qwords, 8B = 1 qword)
; with a byte tail only if len is not a multiple of 8. Clobbers rax, rcx, rsi, rdi.
%macro ENGRAM_COPY_QWORDS 0
    mov rax, rcx
    shr rcx, 3
    rep movsq
    mov ecx, eax
    and ecx, 7
    jz %%done
    rep movsb
%%done:
%endmacro

section .text

global engram_unpack_token_map
global engram_hash_init
global engram_hash_rows
global engram_cache_meta_size
global engram_cache_init
global engram_cache_lookup
global engram_cache_insert
global engram_table_open
global engram_table_close
global engram_table_read_rows
global engram_table_submit_async
global engram_table_reap_async

; ============================================================================
; i32 engram_unpack_token_map(u32 *out_map [rdi], const u8 *packed [rsi],
;                             u64 packed_len [rdx], u32 vocab [ecx])
; Unpacks Sushi's bitmask + u32-array format. Returns compressed vocab size
; on success, or negative error on length mismatch.
; ============================================================================
engram_unpack_token_map:
    push rbx
    push r12
    mov r8d, ecx                    ; vocab
    lea r9, [r8 + 7]
    shr r9, 3                       ; bits_len = (vocab + 7) / 8
    cmp rdx, r9
    jb .utm_err

    xor r10d, r10d                  ; next = 0
    mov r11, r9                     ; at = bits_len
    xor ebx, ebx                    ; t = 0
.utm_lp:
    cmp ebx, r8d
    jae .utm_end
    mov eax, ebx
    shr eax, 3
    movzx r12d, byte [rsi + rax]
    mov ecx, ebx
    and ecx, 7
    shr r12d, cl
    test r12d, 1
    jz .utm_ref
    mov [rdi + rbx*4], r10d
    inc r10d
    inc ebx
    jmp .utm_lp
.utm_ref:
    lea rax, [r11 + 4]
    cmp rax, rdx
    ja .utm_err
    mov eax, [rsi + r11]
    mov [rdi + rbx*4], eax
    add r11, 4
    inc ebx
    jmp .utm_lp
.utm_end:
    cmp r11, rdx
    jne .utm_err
    mov eax, r10d
    pop r12
    pop rbx
    ret
.utm_err:
    mov eax, DSV41_ERR_PARAM
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: numpy_rng_init(u64 *rng [rdi], u32 seed [esi])
; rng[0]=state_lo, rng[1]=state_hi, rng[2]=inc_lo, rng[3]=inc_hi.
; Exact match to NumPy default_rng(seed) SeedSequence -> PCG64.
; ============================================================================
numpy_rng_init:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 64
    ; [rsp+0..15]  = pool[4] (u32)
    ; [rsp+16..47] = words[8] (u32)
    mov rbx, rdi                    ; rng ptr
    mov r12d, esi                   ; seed
    mov r13d, SS_INIT_A             ; hc = INIT_A

    ; pool[0..3] = hashmix(i==0 ? seed : 0, &hc)
    xor ecx, ecx
.nri_p0:
    cmp ecx, 4
    jae .nri_mix_outer
    xor eax, eax
    test ecx, ecx
    cmovz eax, r12d
    xor eax, r13d
    imul r13d, r13d, SS_MULT_A
    imul eax, r13d
    mov edx, eax
    shr edx, 16
    xor eax, edx
    mov [rsp + rcx*4], eax
    inc ecx
    jmp .nri_p0

.nri_mix_outer:
    xor r14d, r14d                  ; src = 0..3
.nri_src:
    cmp r14d, 4
    jae .nri_words
    xor r15d, r15d                  ; dst = 0..3
.nri_dst:
    cmp r15d, 4
    jae .nri_src_next
    cmp r14d, r15d
    je .nri_dst_next
    ; y = hashmix(pool[src], &hc)
    mov eax, [rsp + r14*4]
    xor eax, r13d
    imul r13d, r13d, SS_MULT_A
    imul eax, r13d
    mov edx, eax
    shr edx, 16
    xor eax, edx                    ; y
    ; pool[dst] = mix(pool[dst], y)
    mov ecx, [rsp + r15*4]
    imul ecx, ecx, SS_MIX_A
    imul eax, eax, SS_MIX_B
    sub ecx, eax
    mov edx, ecx
    shr edx, 16
    xor ecx, edx
    mov [rsp + r15*4], ecx
.nri_dst_next:
    inc r15d
    jmp .nri_dst
.nri_src_next:
    inc r14d
    jmp .nri_src

.nri_words:
    mov r13d, SS_INIT_B             ; hb = INIT_B
    xor ecx, ecx
.nri_wlp:
    cmp ecx, 8
    jae .nri_pack
    mov eax, ecx
    and eax, 3
    mov eax, [rsp + rax*4]
    xor eax, r13d
    imul r13d, r13d, SS_MULT_B
    imul eax, r13d
    mov edx, eax
    shr edx, 16
    xor eax, edx
    mov [rsp + 16 + rcx*4], eax
    inc ecx
    jmp .nri_wlp

.nri_pack:
    ; u[0]=words[0]|(words[1]<<32), u[1]=words[2..3], u[2]=words[4..5], u[3]=words[6..7]
    ; inc = (((u[2]<<64) | u[3]) << 1) | 1
    mov r8, [rsp + 16 + 24]         ; u[3] (low 64 bits of inc before shift)
    mov r9, [rsp + 16 + 16]         ; u[2] (high 64 bits of inc before shift)
    shld r9, r8, 1
    shl r8, 1
    or r8, 1
    mov [rbx + 16], r8              ; inc_lo
    mov [rbx + 24], r9              ; inc_hi

    ; state = 0; step() => state = inc
    ; state += (u[0]<<64) | u[1]
    mov r10, [rsp + 16 + 8]         ; u[1] (init_state_lo)
    mov r11, [rsp + 16 + 0]         ; u[0] (init_state_hi)
    add r8, r10
    adc r9, r11                     ; r9:r8 = state after first step + init_state

    ; Second step: state = state * MULT + inc
    mov rax, r8
    mov r10, PCG_MULT_LO
    mul r10                         ; rdx:rax = r8 * M_LO
    mov r11, PCG_MULT_HI
    imul r8, r11                    ; r8 * M_HI
    add rdx, r8
    imul r9, r10                    ; r9 * M_LO
    add rdx, r9
    add rax, [rbx + 16]             ; + inc_lo
    adc rdx, [rbx + 24]             ; + inc_hi
    mov [rbx + 0], rax              ; state_lo
    mov [rbx + 8], rdx              ; state_hi

    add rsp, 64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: numpy_rng_next64(u64 *rng [rdi]) -> rax
; ============================================================================
numpy_rng_next64:
    mov r8, [rdi + 0]               ; state_lo
    mov r9, [rdi + 8]               ; state_hi
    mov rax, r8
    mov r10, PCG_MULT_LO
    mul r10                         ; rdx:rax = state_lo * M_LO
    mov r11, PCG_MULT_HI
    imul r8, r11
    add rdx, r8
    imul r9, r10
    add rdx, r9
    add rax, [rdi + 16]
    adc rdx, [rdi + 24]
    mov [rdi + 0], rax
    mov [rdi + 8], rdx
    ; XSL-RR output: rotr64(state_hi ^ state_lo, state_hi >> 58)
    mov r8, rdx
    xor rax, rdx
    shr r8, 58
    mov ecx, r8d
    ror rax, cl
    ret

; ============================================================================
; Internal: numpy_rng_below(u64 *rng [rdi], u64 n [rsi]) -> rax
; NumPy's 64-bit Lemire rejection draw in [0, n), for n > 2^32.
; ============================================================================
numpy_rng_below:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi                    ; rng
    mov r12, rsi                    ; n

    mov rdi, rbx
    call numpy_rng_next64
    mul r12                         ; rdx:rax = next64() * n
    mov r13, rax                    ; leftover
    mov r14, rdx                    ; result = m >> 64
    cmp r13, r12
    jae .nrbc_done

    ; threshold = (0xFFFFFFFFFFFFFFFF - (n - 1)) % n = (0 - n) % n
    mov rax, r12
    neg rax
    xor edx, edx
    div r12
    mov r15, rdx                    ; threshold

.nrbc_rej:
    cmp r13, r15
    jae .nrbc_done
    mov rdi, rbx
    call numpy_rng_next64
    mul r12
    mov r13, rax
    mov r14, rdx
    jmp .nrbc_rej

.nrbc_done:
    mov rax, r14
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: engram_is_prime(u64 n [rdi]) -> eax (1 prime, 0 composite)
; ============================================================================
engram_is_prime:
    cmp rdi, 2
    jb .ip_no
    je .ip_yes
    test rdi, 1
    jz .ip_no
    mov rcx, 3
.ip_lp:
    mov rax, rcx
    imul rax, rcx
    cmp rax, rdi
    ja .ip_yes
    mov rax, rdi
    xor edx, edx
    div rcx
    test rdx, rdx
    jz .ip_no
    add rcx, 2
    jmp .ip_lp
.ip_yes:
    mov eax, 1
    ret
.ip_no:
    xor eax, eax
    ret

; ============================================================================
; Internal: engram_compute_recip(u64 d [rdi]) -> rax=m, dl=s
; For prime d > 2: s = floor(log2(d)), m = floor((1 << (64 + s)) / d).
; ============================================================================
engram_compute_recip:
    ; Compute s = floor(log2(d)) using portable shift loop (no bsr/lzcnt)
    xor ecx, ecx
    mov r8, rdi
.cr_log:
    shr r8, 1
    test r8, r8
    jz .cr_div
    inc ecx
    jmp .cr_log
.cr_div:
    ; rdx:rax = 1 << (64 + s) => rdx = 1 << s, rax = 0. Since d > 2 is prime, 1<<s < d.
    mov edx, 1
    shl rdx, cl
    xor eax, eax
    div rdi                         ; rax = m
    mov edx, ecx                    ; dl = s
    ret

; ============================================================================
; i32 engram_hash_init(EngramHash *h [rdi], u32 pad_comp [esi],
;                      u32 comp_vocab [edx], u64 vocab_sz [rcx],
;                      u64 rows0 [r8], u64 rows1 [r9])
; Pass 0 for optional params to use DeepSeek-V4.1 defaults.
; ============================================================================
engram_hash_init:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 104
    ; [rbp-0x58..-0x39] = rng[4] (32 B)
    ; [rbp-0x60] = bound
    ; [rbp-0x68] = rows[0]
    ; [rbp-0x70] = rows[1]
    ; [rbp-0x78] = saved idx
    mov rbx, rdi                    ; h
    mov r12d, esi                   ; pad_comp
    test edx, edx
    jnz .ehi_cv
    mov edx, DSV41_ENGRAM_COMP_VOCAB
.ehi_cv:
    mov r13d, edx                   ; comp_vocab
    test rcx, rcx
    jnz .ehi_vs
    mov rcx, DSV41_ENGRAM_VOCAB_SIZE
.ehi_vs:
    mov r14, rcx                    ; vocab_sz
    test r8, r8
    jnz .ehi_r0
    mov r8, DSV41_ENGRAM_ROWS_0
.ehi_r0:
    mov [rbp - 0x68], r8
    test r9, r9
    jnz .ehi_r1
    mov r9, DSV41_ENGRAM_ROWS_1
.ehi_r1:
    mov [rbp - 0x70], r9

    ; Zero EngramHash (1280 B = 160 qwords)
    mov rdi, rbx
    xor eax, eax
    mov ecx, EngramHash_size / 8
    rep stosq

    mov dword [rbx + EngramHash.n_layers], DSV41_ENGRAM_N_MODULES
    mov dword [rbx + EngramHash.max_ngram], DSV41_ENGRAM_MAX_NGRAM
    mov dword [rbx + EngramHash.heads], DSV41_ENGRAM_N_HEADS
    mov [rbx + EngramHash.pad], r12d

    ; bound = (INT64_MAX / comp_vocab) / 2
    mov rax, 0x7FFFFFFFFFFFFFFF
    xor edx, edx
    mov ecx, r13d
    div rcx
    shr rax, 1
    mov [rbp - 0x60], rax

    ; p = vocab_sz - 1 (persists in r14 across modules)
    dec r14

    xor r15d, r15d                  ; l = 0, 1
.ehi_mod_lp:
    cmp r15d, DSV41_ENGRAM_N_MODULES
    jae .ehi_ok

    ; seed = 10007 * hash_ids[l] (hash_ids = [1, 14])
    mov esi, DSV41_ENGRAM_LAYER_0
    mov eax, DSV41_ENGRAM_LAYER_1
    test r15d, r15d
    cmovnz esi, eax
    imul esi, esi, 10007
    lea rdi, [rbp - 0x58]
    call numpy_rng_init

    ; 4 odd multipliers for module l
    xor r12d, r12d                  ; k = 0..3
.ehi_mlt_lp:
    cmp r12d, DSV41_ENGRAM_MAX_NGRAM
    jae .ehi_primes
    lea rdi, [rbp - 0x58]
    mov rsi, [rbp - 0x60]           ; bound
    call numpy_rng_below
    shl rax, 1
    or rax, 1
    mov ecx, r15d
    shl ecx, 2
    add ecx, r12d
    mov [rbx + EngramHash.mult + rcx*8], rax
    inc r12d
    jmp .ehi_mlt_lp

.ehi_primes:
    xor r12d, r12d                  ; c = 0..23
    xor r13d, r13d                  ; off = 0
.ehi_prm_lp:
    cmp r12d, DSV41_ENGRAM_COLS
    jae .ehi_chk_rows
.ehi_next_p:
    inc r14
    mov rdi, r14
    call engram_is_prime
    test eax, eax
    jz .ehi_next_p

    ; idx = l * 24 + c
    mov eax, r15d
    imul eax, eax, DSV41_ENGRAM_COLS
    add eax, r12d
    mov [rbx + EngramHash.primes + rax*8], r14
    mov [rbx + EngramHash.offsets + rax*8], r13
    mov [rbp - 0x78], rax

    mov rdi, r14
    call engram_compute_recip
    mov rcx, [rbp - 0x78]
    mov [rbx + EngramHash.recip + rcx*8], rax
    mov [rbx + EngramHash.rshift + rcx], dl

    add r13, r14
    inc r12d
    jmp .ehi_prm_lp

.ehi_chk_rows:
    mov rax, [rbp - 0x68]
    test r15d, r15d
    jz .ehi_cmp_r
    mov rax, [rbp - 0x70]
.ehi_cmp_r:
    cmp r13, rax
    jne .ehi_err_rows
    inc r15d
    jmp .ehi_mod_lp

.ehi_ok:
    xor eax, eax
    jmp .ehi_ret
.ehi_err_rows:
    mov eax, DSV41_ERR_ROWS
.ehi_ret:
    add rsp, 104
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; void engram_hash_rows(const EngramHash *h [rdi], const u32 *hist [rsi],
;                       u64 hist_len [rdx], const u32 *ids [rcx],
;                       u64 ids_len [r8], u32 *out [r9])
; Computes out[ids_len][2][24] row indices with division-free fastRem.
; ============================================================================
engram_hash_rows:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 88
    ; [rbp-0x38] = hist
    ; [rbp-0x40] = hist_len
    ; [rbp-0x48] = ids
    ; [rbp-0x50] = ids_len
    ; [rbp-0x58] = out
    ; [rbp-0x78..-0x59] = toks[4] (u64)
    mov rbx, rdi                    ; h
    mov [rbp - 0x38], rsi
    mov [rbp - 0x40], rdx
    mov [rbp - 0x48], rcx
    mov [rbp - 0x50], r8
    mov [rbp - 0x58], r9

    xor r12d, r12d                  ; i = 0 .. ids_len - 1
.ehr_tok_lp:
    cmp r12, [rbp - 0x50]
    jae .ehr_done

    ; Build toks[0..3] lookback window with DEAD-token blocking
    mov r13, [rbp - 0x40]           ; hist_len
    add r13, r12                    ; pos = hist_len + i
    xor r14d, r14d                  ; blocked = 0
    xor ecx, ecx                    ; s = 0..3
    mov r15d, [rbx + EngramHash.pad]
.ehr_win_lp:
    cmp ecx, DSV41_ENGRAM_MAX_NGRAM
    jae .ehr_hash
    test r14d, r14d
    jnz .ehr_use_pad
    cmp r13, rcx
    jb .ehr_use_pad
    mov rax, r13
    sub rax, rcx                    ; pos - s
    mov rdx, [rbp - 0x40]           ; hist_len
    cmp rax, rdx
    jae .ehr_from_ids
    mov rsi, [rbp - 0x38]           ; hist
    mov eax, [rsi + rax*4]
    jmp .ehr_chk_dead
.ehr_from_ids:
    sub rax, rdx
    mov rsi, [rbp - 0x48]           ; ids
    mov eax, [rsi + rax*4]
.ehr_chk_dead:
    cmp eax, DSV41_ENGRAM_DEAD_ID
    jne .ehr_store_t
    mov r14d, 1
.ehr_use_pad:
    mov eax, r15d
.ehr_store_t:
    mov [rbp - 0x78 + rcx*8], rax
    inc ecx
    jmp .ehr_win_lp

.ehr_hash:
    ; out_row = out + i * 48 (u32) = out + i * 192 bytes
    mov rax, r12
    imul rax, rax, DSV41_ENGRAM_N_MODULES * DSV41_ENGRAM_COLS * 4
    mov r15, [rbp - 0x58]
    add r15, rax                    ; dst base for token i

    xor r13d, r13d                  ; l = 0, 1
.ehr_l_lp:
    cmp r13d, DSV41_ENGRAM_N_MODULES
    jae .ehr_next_tok

    ; rolling = toks[0] * mult[l][0]
    mov eax, r13d
    shl eax, 2
    mov r8, [rbp - 0x78]            ; toks[0]
    imul r8, [rbx + EngramHash.mult + rax*8] ; r8 = rolling

    mov r14d, 1                     ; k = 1..3
.ehr_k_lp:
    cmp r14d, DSV41_ENGRAM_MAX_NGRAM
    jae .ehr_l_next

    mov eax, r13d
    shl eax, 2
    add eax, r14d
    mov r9, [rbp - 0x78 + r14*8]    ; toks[k]
    imul r9, [rbx + EngramHash.mult + rax*8]
    xor r8, r9                      ; rolling ^= toks[k] * mult[l][k]

    ; Compute 8 heads for n-gram size (k + 1)
    lea r10d, [r14d - 1]
    shl r10d, 3                     ; c_base = (k - 1) * 8
    mov eax, r13d
    imul eax, eax, DSV41_ENGRAM_COLS
    add r10d, eax                   ; table index = l * 24 + c_base
    xor r11d, r11d                  ; hd = 0..7
.ehr_hd_lp:
    cmp r11d, DSV41_ENGRAM_N_HEADS
    jae .ehr_k_next
    lea esi, [r10d + r11d]          ; table idx
    ; fastRem(rolling=r8, d=primes[esi], m=recip[esi], s=rshift[esi])
    mov rax, r8
    mul qword [rbx + EngramHash.recip + rsi*8] ; rdx = (r8 * m) >> 64
    movzx ecx, byte [rbx + EngramHash.rshift + rsi]
    shr rdx, cl                     ; q = hi >> s
    mov r9, [rbx + EngramHash.primes + rsi*8] ; d
    imul rdx, r9                    ; q * d
    mov rax, r8
    sub rax, rdx                    ; r = n - q * d
    mov rdx, rax
    sub rdx, r9                     ; r - d
    cmp rax, r9
    cmovae rax, rdx
    add rax, [rbx + EngramHash.offsets + rsi*8]
    mov [r15 + rsi*4], eax
    inc r11d
    jmp .ehr_hd_lp

.ehr_k_next:
    inc r14d
    jmp .ehr_k_lp
.ehr_l_next:
    inc r13d
    jmp .ehr_l_lp

.ehr_next_tok:
    inc r12
    jmp .ehr_tok_lp

.ehr_done:
    add rsp, 88
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; Internal: engram_round_pow2_down(u64 x [rdi]) -> rax (largest pow2 <= x)
; ============================================================================
engram_round_pow2_down:
    mov rax, 1
    cmp rdi, 1
    jbe .rp2d_done
.rp2d_lp:
    mov rcx, rax
    shl rcx, 1
    cmp rcx, rdi
    ja .rp2d_done
    mov rax, rcx
    jmp .rp2d_lp
.rp2d_done:
    ret

; ============================================================================
; Internal: engram_doorkeeper_bits(u64 cap_rows [rdi]) -> rax (pow2 bits)
; ============================================================================
engram_doorkeeper_bits:
    shl rdi, 2                      ; n * 4
    cmp rdi, 1024
    jae .dkb_hi
    mov eax, 1024
    ret
.dkb_hi:
    mov rax, 0x4000000              ; 64M bits
    cmp rdi, rax
    jae .dkb_done
    mov rcx, 1024
.dkb_lp:
    cmp rcx, rdi
    jae .dkb_ret_c
    shl rcx, 1
    jmp .dkb_lp
.dkb_ret_c:
    mov rax, rcx
.dkb_done:
    ret

; ============================================================================
; u64 engram_cache_meta_size(u64 cap_rows [rdi], u32 wl [esi], u32 sl [edx])
; Returns total arena bytes needed by engram_cache_init (64B-aligned parts).
; ============================================================================
engram_cache_meta_size:
    push rbx
    push r12
    push r13
    mov r12d, esi                   ; wl
    mov r13d, edx                   ; sl

    shr rdi, 3                      ; cap_rows / 8
    test rdi, rdi
    jz .cms_zero
    call engram_round_pow2_down
    shl rax, 3                      ; n = nsets * 8
    mov rbx, rax

    ; keys: align64(n * 4), ages: align64(n * 4)
    lea r8, [rbx*4 + 63]
    and r8, ~63
    shl r8, 1                       ; keys + ages

    ; filter: align64(doorkeeper_bits(n) / 8)
    mov rdi, rbx
    call engram_doorkeeper_bits
    shr rax, 3
    add rax, 63
    and rax, ~63
    add r8, rax

    ; w: align64(n * wl)
    mov rax, rbx
    imul rax, r12
    add rax, 63
    and rax, ~63
    add r8, rax

    ; s: align64(n * sl)
    mov rax, rbx
    imul rax, r13
    add rax, 63
    and rax, ~63
    add rax, r8
    pop r13
    pop r12
    pop rbx
    ret
.cms_zero:
    xor eax, eax
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; i32 engram_cache_init(EngramRowCache *rc [rdi], void *mem [rsi],
;                       u64 mem_bytes [rdx], u64 cap_rows [rcx],
;                       u32 wl [r8d], u32 sl [r9d])
; ============================================================================
engram_cache_init:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov rbx, rdi                    ; rc
    mov r12, rsi                    ; mem
    mov r13, rdx                    ; mem_bytes
    mov r14d, r8d                   ; wl
    mov r15d, r9d                   ; sl
    mov [rsp + 0], rcx              ; cap_rows

    ; Check required size
    mov rdi, rcx
    mov esi, r14d
    mov edx, r15d
    call engram_cache_meta_size
    test rax, rax
    jz .eci_err
    cmp r13, rax
    jb .eci_err

    ; Zero EngramRowCache (128 B)
    mov rdi, rbx
    xor eax, eax
    mov ecx, EngramRowCache_size / 8
    rep stosq

    mov rdi, [rsp + 0]
    shr rdi, 3
    call engram_round_pow2_down
    mov [rbx + EngramRowCache.nsets], eax
    dec eax
    mov [rbx + EngramRowCache.nsets_mask], eax
    inc eax
    shl rax, 3                      ; n = nsets * 8
    mov [rbx + EngramRowCache.cap_rows], rax
    mov [rbx + EngramRowCache.wl], r14d
    mov [rbx + EngramRowCache.sl], r15d
    mov [rsp + 8], rax              ; n

    ; Partition arena: keys, ages, filter, w, s (all 64B-aligned)
    mov [rbx + EngramRowCache.keys], r12
    ; Fill keys with EMPTY (0xFFFFFFFF)
    mov rdi, r12
    mov eax, DSV41_ENGRAM_CACHE_EMPTY
    mov rcx, [rsp + 8]
    rep stosd

    mov rax, [rsp + 8]
    lea rax, [rax*4 + 63]
    and rax, ~63
    add r12, rax

    mov [rbx + EngramRowCache.ages], r12
    mov rdi, r12
    xor eax, eax
    mov rcx, [rsp + 8]
    rep stosd

    mov rax, [rsp + 8]
    lea rax, [rax*4 + 63]
    and rax, ~63
    add r12, rax

    ; Filter
    mov [rbx + EngramRowCache.filter], r12
    mov rdi, [rsp + 8]
    call engram_doorkeeper_bits     ; total filter bits (2 generations)
    mov rcx, rax
    shr rcx, 1                      ; gen_bits
    dec rcx
    mov [rbx + EngramRowCache.filter_mask], rcx
    mov rcx, rax
    shr rcx, 7                      ; gen_words = total_bits / 128
    mov [rbx + EngramRowCache.filter_gen_words], rcx

    ; Zero filter
    mov rdi, r12
    mov rcx, rax
    shr rcx, 6                      ; total u64 words
    xor eax, eax
    rep stosq

    mov rdi, [rsp + 8]
    call engram_doorkeeper_bits
    shr rax, 3
    add rax, 63
    and rax, ~63
    add r12, rax

    ; w payload
    mov [rbx + EngramRowCache.w], r12
    mov rax, [rsp + 8]
    imul rax, r14
    add rax, 63
    and rax, ~63
    add r12, rax

    ; s payload
    mov [rbx + EngramRowCache.s], r12

    xor eax, eax
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.eci_err:
    mov eax, DSV41_ERR_PARAM
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: engram_doorkeeper_test_set(EngramRowCache *rc [rdi], u32 id [esi])
;   -> eax (1 = admitted, 0 = first sighting)
; Dual-generation decaying Bloom doorkeeper (mirrors engram_store.zig).
; ============================================================================
engram_doorkeeper_test_set:
    push rbx
    push r12
    mov rbx, rdi
    mov r12, [rbx + EngramRowCache.filter_gen_words]
    test r12, r12
    jz .dk_admit

    ; Mix id -> b0, b1 (splitmix64)
    mov eax, esi
    mov rcx, 0x9E3779B97F4A7C15
    add rax, rcx
    mov rdx, rax
    shr rdx, 30
    xor rax, rdx
    mov rcx, 0xBF58476D1CE4E5B9
    imul rax, rcx
    mov rdx, rax
    shr rdx, 27
    xor rax, rdx
    mov rcx, 0x94D049BB133111EB
    imul rax, rcx
    mov rdx, rax
    shr rdx, 31
    xor rax, rdx                    ; h = b0

    mov r8, rax                     ; b0
    mov r9, rax
    shr r9, 32
    mov rcx, 0x517CC1B727220A95
    imul rax, rcx
    xor r9, rax                     ; b1

    mov rcx, [rbx + EngramRowCache.filter_mask]
    and r8, rcx                     ; bit0
    and r9, rcx                     ; bit1

    mov r10, r8
    shr r10, 6                      ; wi0
    mov r11, r9
    shr r11, 6                      ; wi1

    mov ecx, r8d
    and ecx, 63
    mov r8d, 1
    shl r8, cl                      ; m0
    mov ecx, r9d
    and ecx, 63
    mov r9d, 1
    shl r9, cl                      ; m1

    ; cur = filter + active_gen * gen_words * 8
    mov esi, [rbx + EngramRowCache.active_gen]
    mov rax, r12
    shl rax, 3                      ; gen_bytes
    mov rdi, [rbx + EngramRowCache.filter]
    mov rdx, rdi
    test esi, esi
    jz .dk_gen0
    add rdi, rax                    ; cur = gen1, prev = gen0
    jmp .dk_chk_cur
.dk_gen0:
    add rdx, rax                    ; cur = gen0, prev = gen1

.dk_chk_cur:
    test [rdi + r10*8], r8
    jz .dk_chk_prev
    test [rdi + r11*8], r9
    jnz .dk_admit

.dk_chk_prev:
    xor eax, eax                    ; in_prev = 0
    test [rdx + r10*8], r8
    jz .dk_set_cur
    test [rdx + r11*8], r9
    jz .dk_set_cur
    mov eax, 1

.dk_set_cur:
    ; Set bit0 & bit1 in cur
    test [rdi + r10*8], r8
    jnz .dk_sb1
    or [rdi + r10*8], r8
    inc qword [rbx + EngramRowCache.filter_bits_set]
.dk_sb1:
    test [rdi + r11*8], r9
    jnz .dk_chk_rot
    or [rdi + r11*8], r9
    inc qword [rbx + EngramRowCache.filter_bits_set]

.dk_chk_rot:
    ; Rotate generation if filter_bits_set * 3 >= gen_words * 64
    mov rcx, [rbx + EngramRowCache.filter_bits_set]
    lea rcx, [rcx + rcx*2]
    mov rsi, r12
    shl rsi, 6                      ; gen_bits
    cmp rcx, rsi
    jb .dk_ret

    ; Flip active_gen, zero new cur, re-set bit0 & bit1
    xor dword [rbx + EngramRowCache.active_gen], 1
    mov rdi, rdx                    ; old prev becomes new cur
    push rax                        ; save in_prev
    mov rcx, r12
    xor eax, eax
    rep stosq
    pop rax
    ; Reload new cur pointer (rdx still holds old prev)
    or [rdx + r10*8], r8
    mov qword [rbx + EngramRowCache.filter_bits_set], 1
    test [rdx + r11*8], r9
    jnz .dk_ret
    or [rdx + r11*8], r9
    inc qword [rbx + EngramRowCache.filter_bits_set]
.dk_ret:
    pop r12
    pop rbx
    ret
.dk_admit:
    mov eax, 1
    pop r12
    pop rbx
    ret

; ============================================================================
; u32 engram_cache_lookup(EngramRowCache *rc [rdi], const u32 *ids [rsi],
;                         u32 count [edx], u8 *out_w [rcx], u8 *out_s [r8],
;                         u32 *out_missed [r9])
; Copies hits into out_w/out_s, writes missed indices to out_missed, returns
; miss count.
; ============================================================================
engram_cache_lookup:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40
    mov rbx, rdi                    ; rc
    mov r12, rsi                    ; ids
    mov r13d, edx                   ; count
    mov [rbp - 0x38], rcx           ; out_w
    mov [rbp - 0x40], r8            ; out_s
    mov [rbp - 0x48], r9            ; out_missed

    xor r14d, r14d                  ; i = 0
    xor r15d, r15d                  ; n_miss = 0
.ecl_lp:
    cmp r14d, r13d
    jae .ecl_done
    mov eax, [r12 + r14*4]          ; id
    cmp eax, DSV41_ENGRAM_CACHE_EMPTY
    je .ecl_miss

    ; set_base = (((id * 0x9E3779B1) ^ (>>16)) & nsets_mask) * 8
    mov ecx, eax
    imul ecx, ecx, 0x9E3779B1
    mov edx, ecx
    shr edx, 16
    xor ecx, edx
    and ecx, [rbx + EngramRowCache.nsets_mask]
    shl rcx, 3                      ; base slot index

    ; Scan 8 ways
    mov r8, [rbx + EngramRowCache.keys]
    xor edx, edx
.ecl_way:
    cmp edx, DSV41_ENGRAM_CACHE_WAYS
    jae .ecl_miss
    lea r9, [rcx + rdx]
    cmp [r8 + r9*4], eax
    je .ecl_hit
    inc edx
    jmp .ecl_way

.ecl_hit:
    ; Bump tick (24-bit) & saturating 8-bit freq
    mov eax, [rbx + EngramRowCache.tick]
    inc eax
    and eax, DSV41_ENGRAM_AGE_TICK_MASK
    mov [rbx + EngramRowCache.tick], eax
    mov r8, [rbx + EngramRowCache.ages]
    mov edx, [r8 + r9*4]
    shr edx, 24
    cmp edx, 255
    je .ecl_fmax
    inc edx
.ecl_fmax:
    shl edx, 24
    or edx, eax
    mov [r8 + r9*4], edx

    ; Copy wl bytes from rc->w[slot*wl] to out_w[i*wl]
    mov ecx, [rbx + EngramRowCache.wl]
    test ecx, ecx
    jz .ecl_cp_s
    mov rdi, [rbp - 0x38]
    test rdi, rdi
    jz .ecl_cp_s
    mov rax, r14
    imul rax, rcx
    add rdi, rax
    mov rsi, [rbx + EngramRowCache.w]
    mov rax, r9
    imul rax, rcx
    add rsi, rax
    ENGRAM_COPY_QWORDS

.ecl_cp_s:
    mov ecx, [rbx + EngramRowCache.sl]
    test ecx, ecx
    jz .ecl_next
    mov rdi, [rbp - 0x40]
    test rdi, rdi
    jz .ecl_next
    mov rax, r14
    imul rax, rcx
    add rdi, rax
    mov rsi, [rbx + EngramRowCache.s]
    mov rax, r9
    imul rax, rcx
    add rsi, rax
    ENGRAM_COPY_QWORDS
    jmp .ecl_next

.ecl_miss:
    mov r8, [rbp - 0x48]
    mov [r8 + r15*4], r14d
    inc r15d

.ecl_next:
    inc r14d
    jmp .ecl_lp

.ecl_done:
    mov eax, r13d
    sub eax, r15d
    add [rbx + EngramRowCache.hits], rax
    mov eax, r15d
    add [rbx + EngramRowCache.misses], rax

    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; void engram_cache_insert(EngramRowCache *rc [rdi], const u32 *ids [rsi],
;                          const u32 *miss_idx [rdx], u32 n_miss [ecx],
;                          const u8 *in_w [r8], const u8 *in_s [r9])
; ============================================================================
engram_cache_insert:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 72
    mov rbx, rdi                    ; rc
    mov r12, rsi                    ; ids
    mov r13, rdx                    ; miss_idx
    mov r14d, ecx                   ; n_miss
    mov [rbp - 0x38], r8            ; in_w
    mov [rbp - 0x40], r9            ; in_s

    xor r15d, r15d                  ; j = 0 .. n_miss - 1
.eci_lp:
    cmp r15d, r14d
    jae .eci_done
    mov eax, [r13 + r15*4]          ; pos = miss_idx[j]
    mov [rbp - 0x48], eax           ; save pos
    mov esi, [r12 + rax*4]          ; id = ids[pos]
    cmp esi, DSV41_ENGRAM_CACHE_EMPTY
    je .eci_next
    mov [rbp - 0x4C], esi           ; save id

    ; set_base
    mov ecx, esi
    imul ecx, ecx, 0x9E3779B1
    mov edx, ecx
    shr edx, 16
    xor ecx, edx
    and ecx, [rbx + EngramRowCache.nsets_mask]
    shl rcx, 3
    mov [rbp - 0x58], rcx           ; save base slot

    ; Probe 8 ways: check present or first EMPTY
    mov r8, [rbx + EngramRowCache.keys]
    mov r9, -1                      ; first_empty = -1
    xor edx, edx
.eci_probe:
    cmp edx, DSV41_ENGRAM_CACHE_WAYS
    jae .eci_probe_done
    lea rax, [rcx + rdx]
    mov edi, [r8 + rax*4]
    cmp edi, esi
    je .eci_next                    ; already cached
    cmp edi, DSV41_ENGRAM_CACHE_EMPTY
    jne .eci_pnext
    cmp r9, -1
    jne .eci_pnext
    mov r9, rax
.eci_pnext:
    inc edx
    jmp .eci_probe

.eci_probe_done:
    cmp r9, -1
    jne .eci_install                ; cold EMPTY slot: admit immediately

    ; Set full: query doorkeeper
    mov rdi, rbx
    mov esi, [rbp - 0x4C]
    call engram_doorkeeper_test_set
    test eax, eax
    jnz .eci_evict
    inc qword [rbx + EngramRowCache.admit_rejects]
    jmp .eci_next

.eci_evict:
    ; Pick victim with highest ((now - age_tick) & 0xFFFFFF) * victim_rcp[freq] >> 32
    mov rcx, [rbp - 0x58]           ; base slot
    mov r8, [rbx + EngramRowCache.ages]
    mov r10d, [rbx + EngramRowCache.tick]
    and r10d, DSV41_ENGRAM_AGE_TICK_MASK ; now
    lea r11, [tbl_victim_rcp]
    mov r9, rcx                     ; best_slot = base + 0
    xor esi, esi                    ; best_score = 0
    xor edx, edx                    ; lane = 0..7
.eci_vic_lp:
    cmp edx, DSV41_ENGRAM_CACHE_WAYS
    jae .eci_vic_done
    lea rax, [rcx + rdx]
    mov edi, [r8 + rax*4]           ; packed age
    mov [rbp - 0x60], rax           ; save slot (non-overlapping 8-byte slot)
    mov eax, r10d
    sub eax, edi
    and eax, DSV41_ENGRAM_AGE_TICK_MASK ; dist (zero-extended in rax)
    shr edi, 24                     ; freq
    imul rax, [r11 + rdi*8]
    shr rax, 32                     ; score
    test edx, edx
    jz .eci_vic_set
    cmp rax, rsi
    jbe .eci_vic_nxt
.eci_vic_set:
    mov rsi, rax
    mov r9, [rbp - 0x60]
.eci_vic_nxt:
    inc edx
    jmp .eci_vic_lp

.eci_vic_done:
    inc qword [rbx + EngramRowCache.evictions]

.eci_install:
    ; Install id at slot r9
    mov esi, [rbp - 0x4C]           ; id
    mov r8, [rbx + EngramRowCache.keys]
    mov [r8 + r9*4], esi

    mov eax, [rbx + EngramRowCache.tick]
    inc eax
    and eax, DSV41_ENGRAM_AGE_TICK_MASK
    mov [rbx + EngramRowCache.tick], eax
    or eax, 0x01000000              ; freq = 1
    mov r8, [rbx + EngramRowCache.ages]
    mov [r8 + r9*4], eax

    ; Copy in_w[pos*wl] -> rc->w[slot*wl]
    mov ecx, [rbx + EngramRowCache.wl]
    test ecx, ecx
    jz .eci_ins_s
    mov rsi, [rbp - 0x38]
    test rsi, rsi
    jz .eci_ins_s
    mov eax, [rbp - 0x48]           ; pos
    imul rax, rcx
    add rsi, rax
    mov rdi, [rbx + EngramRowCache.w]
    mov rax, r9
    imul rax, rcx
    add rdi, rax
    ENGRAM_COPY_QWORDS

.eci_ins_s:
    mov ecx, [rbx + EngramRowCache.sl]
    test ecx, ecx
    jz .eci_next
    mov rsi, [rbp - 0x40]
    test rsi, rsi
    jz .eci_next
    mov eax, [rbp - 0x48]           ; pos
    imul rax, rcx
    add rsi, rax
    mov rdi, [rbx + EngramRowCache.s]
    mov rax, r9
    imul rax, rcx
    add rdi, rax
    ENGRAM_COPY_QWORDS

.eci_next:
    inc r15d
    jmp .eci_lp

.eci_done:
    add rsp, 72
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; Internal: engram_uring_init(EngramTable *tab [rdi]) -> i32 (0 ok, -1 fail)
; ============================================================================
engram_uring_init:
    push rbx
    push r12
    push r13
    sub rsp, 128
    mov rbx, rdi

    mov rdi, rsp
    xor eax, eax
    mov ecx, 16
    rep stosq

    mov eax, DSV41_SYS_io_uring_setup
    mov edi, DSV41_ENGRAM_URING_ENTRIES
    mov rsi, rsp
    syscall
    test rax, rax
    js .eui_fail
    mov r12d, eax
    mov [rbx + EngramTable.uring_fd], r12d

    mov eax, [rsp + 0x00]
    mov [rbx + EngramTable.uring_sq_entries], eax
    mov ecx, [rsp + 0x04]
    mov [rbx + EngramTable.uring_cq_entries], ecx

    mov r13d, [rsp + 0x40]          ; sq_off.array
    shl eax, 2
    add r13, rax
    mov eax, [rsp + 0x64]           ; cq_off.cqes
    shl rcx, 4
    add rax, rcx
    test dword [rsp + 0x14], 1      ; IORING_FEAT_SINGLE_MMAP
    jz .eui_dual
    cmp rax, r13
    cmova r13, rax
.eui_dual:
    mov [rbx + EngramTable.uring_sq_ring_sz], r13

    mov eax, DSV41_SYS_mmap
    xor edi, edi
    mov rsi, r13
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_SHARED | WS_MAP_POPULATE
    mov r8d, r12d
    mov r9, IORING_OFF_SQ_RING
    syscall
    cmp rax, -4095
    jae .eui_close_fail
    mov [rbx + EngramTable.uring_sq_ring], rax
    mov rcx, rax

    mov eax, [rsp + 0x28]
    lea rdx, [rcx + rax]
    mov [rbx + EngramTable.uring_sq_head], rdx
    mov eax, [rsp + 0x2C]
    lea rdx, [rcx + rax]
    mov [rbx + EngramTable.uring_sq_tail], rdx
    mov eax, [rsp + 0x30]
    mov edx, [rcx + rax]
    mov [rbx + EngramTable.uring_sq_mask], edx
    mov eax, [rsp + 0x40]
    lea rdx, [rcx + rax]
    mov [rbx + EngramTable.uring_sq_array], rdx

    test dword [rsp + 0x14], 1
    jnz .eui_cq_shared
    mov eax, [rsp + 0x64]
    mov r8d, [rsp + 0x04]
    shl r8, 4
    add rax, r8
    mov [rbx + EngramTable.uring_cq_ring_sz], rax
    mov rsi, rax
    mov eax, DSV41_SYS_mmap
    xor edi, edi
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_SHARED | WS_MAP_POPULATE
    mov r8d, r12d
    mov r9, IORING_OFF_CQ_RING
    syscall
    cmp rax, -4095
    jae .eui_close_fail
    mov [rbx + EngramTable.uring_cq_ring], rax
    mov rcx, rax
    jmp .eui_cq_ptrs
.eui_cq_shared:
    mov qword [rbx + EngramTable.uring_cq_ring], 0
    mov qword [rbx + EngramTable.uring_cq_ring_sz], 0
    mov rcx, [rbx + EngramTable.uring_sq_ring]

.eui_cq_ptrs:
    mov eax, [rsp + 0x50]
    lea rdx, [rcx + rax]
    mov [rbx + EngramTable.uring_cq_head], rdx
    mov eax, [rsp + 0x54]
    lea rdx, [rcx + rax]
    mov [rbx + EngramTable.uring_cq_tail], rdx
    mov eax, [rsp + 0x58]
    mov edx, [rcx + rax]
    mov [rbx + EngramTable.uring_cq_mask], edx
    mov eax, [rsp + 0x64]
    lea rdx, [rcx + rax]
    mov [rbx + EngramTable.uring_cqes], rdx

    mov esi, [rbx + EngramTable.uring_sq_entries]
    shl rsi, 6
    mov [rbx + EngramTable.uring_sqes_sz], rsi
    mov eax, DSV41_SYS_mmap
    xor edi, edi
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_SHARED | WS_MAP_POPULATE
    mov r8d, r12d
    mov r9, IORING_OFF_SQES
    syscall
    cmp rax, -4095
    jae .eui_close_fail
    mov [rbx + EngramTable.uring_sqes], rax

    mov dword [rbx + EngramTable.uring_active], 1
    xor eax, eax
    add rsp, 128
    pop r13
    pop r12
    pop rbx
    ret

.eui_close_fail:
    mov rdi, [rbx + EngramTable.uring_sq_ring]
    test rdi, rdi
    jz .eui_cf2
    mov rsi, [rbx + EngramTable.uring_sq_ring_sz]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + EngramTable.uring_sq_ring], 0
.eui_cf2:
    mov rdi, [rbx + EngramTable.uring_cq_ring]
    test rdi, rdi
    jz .eui_cf3
    mov rsi, [rbx + EngramTable.uring_cq_ring_sz]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + EngramTable.uring_cq_ring], 0
.eui_cf3:
    mov eax, DSV41_SYS_close
    mov edi, r12d
    syscall
    mov dword [rbx + EngramTable.uring_fd], -1
.eui_fail:
    mov eax, -1
    add rsp, 128
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; i32 engram_table_open(EngramTable *tab [rdi], const EngramTableCfg *cfg [rsi])
; Opens the shard, allocates the 4 KiB-aligned bounce buffer, and sets up rings.
; ============================================================================
engram_table_open:
    push rbx
    push r12
    sub rsp, 152                    ; struct stat (144) + align
    mov rbx, rdi
    mov r12, rsi

    ; Zero EngramTable (256 B)
    mov rdi, rbx
    xor eax, eax
    mov ecx, EngramTable_size / 8
    rep stosq
    mov dword [rbx + EngramTable.fd], -1
    mov dword [rbx + EngramTable.uring_fd], -1

    ; Copy config
    mov rax, [r12 + EngramTableCfg.rows]
    mov [rbx + EngramTable.rows], rax
    mov rax, [r12 + EngramTableCfg.w_off]
    mov [rbx + EngramTable.w_off], rax
    mov rax, [r12 + EngramTableCfg.s_off]
    mov [rbx + EngramTable.s_off], rax
    mov rax, [r12 + EngramTableCfg.cache]
    mov [rbx + EngramTable.cache], rax
    mov eax, [r12 + EngramTableCfg.w_row]
    mov [rbx + EngramTable.w_row], eax
    mov eax, [r12 + EngramTableCfg.sdim]
    mov [rbx + EngramTable.sdim], eax

    ; Try O_RDONLY | O_DIRECT if requested
    cmp dword [r12 + EngramTableCfg.use_odirect], 0
    je .eto_open_buf
    mov eax, DSV41_SYS_open
    mov rdi, [r12 + EngramTableCfg.path]
    mov esi, DSV41_O_RDONLY | DSV41_O_DIRECT
    xor edx, edx
    syscall
    test rax, rax
    js .eto_open_buf
    mov [rbx + EngramTable.fd], eax
    mov dword [rbx + EngramTable.odirect], 1
    jmp .eto_fstat

.eto_open_buf:
    mov eax, DSV41_SYS_open
    mov rdi, [r12 + EngramTableCfg.path]
    mov esi, DSV41_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .eto_err_open
    mov [rbx + EngramTable.fd], eax
    mov dword [rbx + EngramTable.odirect], 0

.eto_fstat:
    mov eax, DSV41_SYS_fstat
    mov edi, [rbx + EngramTable.fd]
    mov rsi, rsp
    syscall
    test rax, rax
    js .eto_fail_close
    mov rax, [rsp + DSV41_STAT_SIZE_OFF]
    mov [rbx + EngramTable.file_size], rax

    ; Allocate 4 KiB-aligned bounce buffer (ENGRAM_BOUNCE_BYTES = 1 MiB)
    mov eax, DSV41_SYS_mmap
    xor edi, edi
    mov rsi, ENGRAM_BOUNCE_BYTES
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_PRIVATE | WS_MAP_ANONYMOUS
    mov r8d, -1
    xor r9d, r9d
    syscall
    cmp rax, -4095
    jae .eto_fail_mmap
    mov [rbx + EngramTable.bounce_buf], rax
    mov qword [rbx + EngramTable.bounce_sz], ENGRAM_BOUNCE_BYTES

    ; Optional io_uring setup (fallback to pread64 on failure)
    cmp dword [r12 + EngramTableCfg.use_uring], 0
    je .eto_ok
    mov rdi, rbx
    call engram_uring_init

.eto_ok:
    xor eax, eax
    add rsp, 152
    pop r12
    pop rbx
    ret
.eto_fail_mmap:
    mov eax, DSV41_SYS_close
    mov edi, [rbx + EngramTable.fd]
    syscall
    mov dword [rbx + EngramTable.fd], -1
    mov eax, DSV41_ERR_MMAP
    jmp .eto_ret
.eto_fail_close:
    mov eax, DSV41_SYS_close
    mov edi, [rbx + EngramTable.fd]
    syscall
    mov dword [rbx + EngramTable.fd], -1
    mov eax, DSV41_ERR_READ
    jmp .eto_ret
.eto_err_open:
    mov eax, DSV41_ERR_OPEN
.eto_ret:
    add rsp, 152
    pop r12
    pop rbx
    ret

; ============================================================================
; void engram_table_close(EngramTable *tab [rdi])
; ============================================================================
engram_table_close:
    push rbx
    mov rbx, rdi

    mov rdi, [rbx + ET_ASYNC_CTX]
    test rdi, rdi
    jz .etc_bounce
    mov rsi, ENGRAM_ASYNC_CTX_SZ
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + ET_ASYNC_CTX], 0
    mov dword [rbx + ET_ASYNC_FLAGS], 0
    mov dword [rbx + ET_ASYNC_PEND], 0

.etc_bounce:
    mov rdi, [rbx + EngramTable.bounce_buf]
    test rdi, rdi
    jz .etc_ur1
    mov rsi, [rbx + EngramTable.bounce_sz]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + EngramTable.bounce_buf], 0

.etc_ur1:
    mov rdi, [rbx + EngramTable.uring_sqes]
    test rdi, rdi
    jz .etc_ur2
    mov rsi, [rbx + EngramTable.uring_sqes_sz]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + EngramTable.uring_sqes], 0

.etc_ur2:
    mov rdi, [rbx + EngramTable.uring_cq_ring]
    test rdi, rdi
    jz .etc_ur3
    mov rsi, [rbx + EngramTable.uring_cq_ring_sz]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + EngramTable.uring_cq_ring], 0

.etc_ur3:
    mov rdi, [rbx + EngramTable.uring_sq_ring]
    test rdi, rdi
    jz .etc_ur4
    mov rsi, [rbx + EngramTable.uring_sq_ring_sz]
    mov eax, DSV41_SYS_munmap
    syscall
    mov qword [rbx + EngramTable.uring_sq_ring], 0

.etc_ur4:
    mov edi, [rbx + EngramTable.uring_fd]
    cmp edi, 0
    jl .etc_fd
    mov eax, DSV41_SYS_close
    syscall
    mov dword [rbx + EngramTable.uring_fd], -1
    mov dword [rbx + EngramTable.uring_active], 0

.etc_fd:
    mov edi, [rbx + EngramTable.fd]
    cmp edi, 0
    jl .etc_done
    mov eax, DSV41_SYS_close
    syscall
    mov dword [rbx + EngramTable.fd], -1
.etc_done:
    pop rbx
    ret

; ============================================================================
; Internal: engram_pread_aligned(fd [edi], buf [rsi], len [rdx], off [rcx],
;                                min_ok [r8]) -> i32 (0 ok, <0 err)
; Issues pread64 retrying on EINTR; requires bytes read >= min_ok.
; ============================================================================
engram_pread_aligned:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov ebx, edi
    mov r12, rsi
    mov r13, rdx
    mov r14, rcx
    mov r15, r8
.epa_lp:
    mov eax, DSV41_SYS_pread64
    mov edi, ebx
    mov rsi, r12
    mov rdx, r13
    mov r10, r14
    syscall
    cmp rax, 0
    jge .epa_chk
    cmp rax, -DSV41_EINTR
    je .epa_lp
    mov eax, DSV41_ERR_READ
    jmp .epa_ret
.epa_chk:
    cmp rax, r15
    jb .epa_short
    xor eax, eax
    jmp .epa_ret
.epa_short:
    mov eax, DSV41_ERR_READ
.epa_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: engram_read_wave(EngramTable *tab [rdi], const u32 *uniq_ids [rsi],
;                            u32 n_uniq [edx], u32 *w_head_pads [rcx],
;                            u32 *s_head_pads [r8]) -> i32
; Reads n_uniq (<= 64) weight and scale rows into tab->bounce_buf.
; ============================================================================
engram_read_wave:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    ; Stack locals:
    ;   -0x38: uniq_ids
    ;   -0x40: w_head_pads
    ;   -0x48: s_head_pads
    ;   -0x50: n_uniq
    ;   -0x58: n_sqes
    ;   -0x458..-0x59: min_ok[128] (u64, 1024 B)
    sub rsp, 0x468
    mov rbx, rdi                    ; tab
    mov [rbp - 0x38], rsi
    mov [rbp - 0x50], edx
    mov [rbp - 0x40], rcx
    mov [rbp - 0x48], r8

    cmp dword [rbx + EngramTable.uring_active], 0
    je .erw_pread_path

    ; --- io_uring batched read path ---
    mov r12, [rbx + EngramTable.uring_sq_tail]
    mov r13d, [r12]                 ; local sq_tail
    xor r14d, r14d                  ; n_sqes = 0
    xor r15d, r15d                  ; u = 0 .. n_uniq - 1

.erw_ur_lp:
    cmp r15d, [rbp - 0x50]
    jae .erw_ur_submit
    mov rsi, [rbp - 0x38]
    mov eax, [rsi + r15*4]          ; row_id
    cmp rax, [rbx + EngramTable.rows]
    jae .erw_err_param

    ; Weight segment: off = w_off + row_id * w_row
    mov ecx, [rbx + EngramTable.w_row]
    imul rax, rcx
    add rax, [rbx + EngramTable.w_off]
    mov r8, rax
    and r8, DSV41_PAGE_MASK         ; head_pad
    mov rdx, [rbp - 0x40]
    mov [rdx + r15*4], r8d
    mov r9, rax
    and r9, ~DSV41_PAGE_MASK        ; aligned_off
    lea r10, [r8 + rcx]             ; min_ok = head_pad + w_row
    mov [rbp - 0x458 + r14*8], r10
    lea r11, [r10 + DSV41_PAGE_MASK]
    and r11, ~DSV41_PAGE_MASK       ; aligned_len (4096 or 8192)

    ; Fill SQE for weight read
    mov eax, r13d
    and eax, [rbx + EngramTable.uring_sq_mask]
    mov rdx, [rbx + EngramTable.uring_sq_array]
    mov [rdx + rax*4], eax
    shl rax, 6
    add rax, [rbx + EngramTable.uring_sqes]
    ; Zero 64B SQE
    mov qword [rax + 0], 0
    mov qword [rax + 8], 0
    mov qword [rax + 16], 0
    mov qword [rax + 24], 0
    mov qword [rax + 32], 0
    mov qword [rax + 40], 0
    mov qword [rax + 48], 0
    mov qword [rax + 56], 0
    mov byte [rax + 0], IORING_OP_READ
    mov edx, [rbx + EngramTable.fd]
    mov [rax + 4], edx
    mov [rax + 8], r9               ; off
    mov rdx, r15
    shl rdx, 14                     ; u * 16384
    add rdx, [rbx + EngramTable.bounce_buf]
    mov [rax + 16], rdx             ; addr
    mov [rax + 24], r11d            ; len
    mov [rax + 32], r14             ; user_data = sqe ordinal
    inc r13d
    inc r14d
    inc qword [rbx + EngramTable.ssd_reads]
    add [rbx + EngramTable.ssd_bytes], r11

    ; Scale segment (if sdim > 0)
    mov ecx, [rbx + EngramTable.sdim]
    test ecx, ecx
    jz .erw_ur_nxt
    mov rsi, [rbp - 0x38]
    mov eax, [rsi + r15*4]          ; row_id
    imul rax, rcx
    add rax, [rbx + EngramTable.s_off]
    mov r8, rax
    and r8, DSV41_PAGE_MASK
    mov rdx, [rbp - 0x48]
    mov [rdx + r15*4], r8d
    mov r9, rax
    and r9, ~DSV41_PAGE_MASK
    lea r10, [r8 + rcx]
    mov [rbp - 0x458 + r14*8], r10
    lea r11, [r10 + DSV41_PAGE_MASK]
    and r11, ~DSV41_PAGE_MASK

    mov eax, r13d
    and eax, [rbx + EngramTable.uring_sq_mask]
    mov rdx, [rbx + EngramTable.uring_sq_array]
    mov [rdx + rax*4], eax
    shl rax, 6
    add rax, [rbx + EngramTable.uring_sqes]
    mov qword [rax + 0], 0
    mov qword [rax + 8], 0
    mov qword [rax + 16], 0
    mov qword [rax + 24], 0
    mov qword [rax + 32], 0
    mov qword [rax + 40], 0
    mov qword [rax + 48], 0
    mov qword [rax + 56], 0
    mov byte [rax + 0], IORING_OP_READ
    mov edx, [rbx + EngramTable.fd]
    mov [rax + 4], edx
    mov [rax + 8], r9
    mov rdx, r15
    shl rdx, 14
    add rdx, 8192                   ; second 8 KiB half of bounce slot
    add rdx, [rbx + EngramTable.bounce_buf]
    mov [rax + 16], rdx
    mov [rax + 24], r11d
    mov [rax + 32], r14
    inc r13d
    inc r14d
    inc qword [rbx + EngramTable.ssd_reads]
    add [rbx + EngramTable.ssd_bytes], r11

.erw_ur_nxt:
    inc r15d
    jmp .erw_ur_lp

.erw_ur_submit:
    sfence
    mov [r12], r13d                 ; publish sq_tail
    mov [rbp - 0x58], r14d          ; n_sqes

    ; Submit all n_sqes and wait for all n_sqes CQEs in one syscall
    mov r15d, r14d                  ; remaining to submit
    mov r13d, r14d                  ; remaining to reap
.erw_ur_enter:
    mov eax, DSV41_SYS_io_uring_enter
    mov edi, [rbx + EngramTable.uring_fd]
    mov esi, r15d                   ; to_submit
    mov edx, r13d                   ; min_complete
    mov r10d, IORING_ENTER_GETEVENTS
    xor r8d, r8d
    xor r9d, r9d
    syscall
    cmp rax, -DSV41_EINTR
    je .erw_ur_enter
    test rax, rax
    js .erw_err_read
    sub r15d, eax
    cmp r15d, 0
    jge .erw_ur_reap
    xor r15d, r15d

.erw_ur_reap:
    mov r8, [rbx + EngramTable.uring_cq_head]
    mov r9, [rbx + EngramTable.uring_cq_tail]
    mov ecx, [r8]                   ; head
    mov edx, [r9]                   ; tail
    lfence
    xor r12d, r12d                  ; err flag
.erw_cqe_lp:
    cmp ecx, edx
    je .erw_cqe_upd
    mov eax, ecx
    and eax, [rbx + EngramTable.uring_cq_mask]
    shl rax, 4                      ; * 16 (CQE size)
    add rax, [rbx + EngramTable.uring_cqes]
    mov rsi, [rax + 0]              ; user_data (sqe ordinal)
    mov edi, [rax + 8]              ; res (i32)
    cmp edi, 0
    jl .erw_cqe_bad
    movsxd rdi, edi
    cmp rdi, [rbp - 0x458 + rsi*8]
    jae .erw_cqe_ok
.erw_cqe_bad:
    mov r12d, 1
.erw_cqe_ok:
    inc ecx
    dec r13d
    jmp .erw_cqe_lp
.erw_cqe_upd:
    sfence
    mov [r8], ecx
    test r12d, r12d
    jnz .erw_err_read
    cmp r13d, 0
    jg .erw_ur_enter
    xor eax, eax
    jmp .erw_ret

    ; --- pread64 fallback path ---
.erw_pread_path:
    xor r15d, r15d                  ; u = 0 .. n_uniq - 1
.erw_pr_lp:
    cmp r15d, [rbp - 0x50]
    jae .erw_ok
    mov rsi, [rbp - 0x38]
    mov eax, [rsi + r15*4]
    cmp rax, [rbx + EngramTable.rows]
    jae .erw_err_param

    ; Weight pread
    mov ecx, [rbx + EngramTable.w_row]
    imul rax, rcx
    add rax, [rbx + EngramTable.w_off]
    mov r8, rax
    and r8, DSV41_PAGE_MASK
    mov rdx, [rbp - 0x40]
    mov [rdx + r15*4], r8d
    mov r9, rax
    and r9, ~DSV41_PAGE_MASK        ; aligned_off
    lea r10, [r8 + rcx]             ; min_ok
    lea r11, [r10 + DSV41_PAGE_MASK]
    and r11, ~DSV41_PAGE_MASK       ; aligned_len

    mov edi, [rbx + EngramTable.fd]
    mov rsi, r15
    shl rsi, 14
    add rsi, [rbx + EngramTable.bounce_buf]
    mov rdx, r11
    mov rcx, r9
    mov r8, r10
    mov [rbp - 0x58], r11
    call engram_pread_aligned
    test eax, eax
    js .erw_ret
    inc qword [rbx + EngramTable.ssd_reads]
    mov r11, [rbp - 0x58]
    add [rbx + EngramTable.ssd_bytes], r11

    ; Scale pread
    mov ecx, [rbx + EngramTable.sdim]
    test ecx, ecx
    jz .erw_pr_nxt
    mov rsi, [rbp - 0x38]
    mov eax, [rsi + r15*4]
    imul rax, rcx
    add rax, [rbx + EngramTable.s_off]
    mov r8, rax
    and r8, DSV41_PAGE_MASK
    mov rdx, [rbp - 0x48]
    mov [rdx + r15*4], r8d
    mov r9, rax
    and r9, ~DSV41_PAGE_MASK
    lea r10, [r8 + rcx]
    lea r11, [r10 + DSV41_PAGE_MASK]
    and r11, ~DSV41_PAGE_MASK

    mov edi, [rbx + EngramTable.fd]
    mov rsi, r15
    shl rsi, 14
    add rsi, 8192
    add rsi, [rbx + EngramTable.bounce_buf]
    mov rdx, r11
    mov rcx, r9
    mov r8, r10
    mov [rbp - 0x58], r11
    call engram_pread_aligned
    test eax, eax
    js .erw_ret
    inc qword [rbx + EngramTable.ssd_reads]
    mov r11, [rbp - 0x58]
    add [rbx + EngramTable.ssd_bytes], r11

.erw_pr_nxt:
    inc r15d
    jmp .erw_pr_lp

.erw_ok:
    xor eax, eax
    jmp .erw_ret
.erw_err_param:
    mov eax, DSV41_ERR_PARAM
    jmp .erw_ret
.erw_err_read:
    mov eax, DSV41_ERR_READ
.erw_ret:
    add rsp, 0x468
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; i32 engram_table_read_rows(EngramTable *tab [rdi], const u32 *row_ids [rsi],
;                            u32 count [edx], u8 *out_w [rcx], u8 *out_s [r8])
; Probes RowCache, deduplicates misses in 64-row waves, reads, and inserts.
; ============================================================================
engram_table_read_rows:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    ; Stack locals:
    ;   -0x38: row_ids, -0x40: out_w, -0x48: out_s, -0x50: count, -0x4C: n_miss
    ;   -0x58: missed_buf, -0x60: missed_mmap_sz
    ;   -0x160: uniq_ids[64], -0x260: w_pads[64], -0x360: s_pads[64]
    ;   -0x760: stack_missed[256]
    sub rsp, 0x778
    mov rbx, rdi                    ; tab
    mov [rbp - 0x38], rsi
    mov [rbp - 0x50], edx
    mov [rbp - 0x40], rcx
    mov [rbp - 0x48], r8
    mov qword [rbp - 0x60], 0

    test edx, edx
    jz .etr_ok_fast

    ; Choose stack or mmap buffer for missed indices
    cmp edx, 256
    ja .etr_mmap_miss
    lea rax, [rbp - 0x760]
    mov [rbp - 0x58], rax
    jmp .etr_lookup
.etr_mmap_miss:
    mov esi, edx
    shl rsi, 2
    add rsi, 4095
    and rsi, ~4095
    mov [rbp - 0x60], rsi
    mov eax, DSV41_SYS_mmap
    xor edi, edi
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_PRIVATE | WS_MAP_ANONYMOUS
    mov r8d, -1
    xor r9d, r9d
    syscall
    cmp rax, -4095
    jae .etr_err_mmap
    mov [rbp - 0x58], rax

.etr_lookup:
    mov rdi, [rbx + EngramTable.cache]
    test rdi, rdi
    jz .etr_all_miss
    mov rsi, [rbp - 0x38]
    mov edx, [rbp - 0x50]
    mov rcx, [rbp - 0x40]
    mov r8, [rbp - 0x48]
    mov r9, [rbp - 0x58]
    call engram_cache_lookup
    mov [rbp - 0x4C], eax
    test eax, eax
    jz .etr_ok
    jmp .etr_waves

.etr_all_miss:
    mov ecx, [rbp - 0x50]
    mov [rbp - 0x4C], ecx
    mov rdi, [rbp - 0x58]
    xor eax, eax
.etr_am_lp:
    cmp eax, ecx
    jae .etr_waves
    mov [rdi + rax*4], eax
    inc eax
    jmp .etr_am_lp

.etr_waves:
    ; Process missed[0..n_miss-1] in waves of up to 64 distinct row IDs
    xor r12d, r12d                  ; wave_start = 0
.etr_w_lp:
    cmp r12d, [rbp - 0x4C]
    jae .etr_insert
    xor r13d, r13d                  ; n_uniq = 0
    mov r14d, r12d                  ; wave_end = wave_start

    ; Collect up to 64 distinct row IDs starting at wave_start
.etr_collect:
    cmp r14d, [rbp - 0x4C]
    jae .etr_do_read
    mov rax, [rbp - 0x58]
    mov eax, [rax + r14*4]          ; pos = missed[wave_end]
    mov rcx, [rbp - 0x38]
    mov esi, [rcx + rax*4]          ; id = row_ids[pos]

    ; Check if id already in uniq_ids[0..n_uniq-1]
    xor edx, edx
.etr_dedup:
    cmp edx, r13d
    jae .etr_new_u
    cmp [rbp - 0x160 + rdx*4], esi
    je .etr_col_nxt                 ; duplicate in wave
    inc edx
    jmp .etr_dedup
.etr_new_u:
    cmp r13d, DSV41_ENGRAM_BATCH_MAX
    jae .etr_do_read                ; wave full
    mov [rbp - 0x160 + r13*4], esi
    inc r13d
.etr_col_nxt:
    inc r14d
    jmp .etr_collect

.etr_do_read:
    ; Read n_uniq distinct rows via io_uring / pread64
    mov rdi, rbx
    lea rsi, [rbp - 0x160]
    mov edx, r13d
    lea rcx, [rbp - 0x260]
    lea r8, [rbp - 0x360]
    call engram_read_wave
    test eax, eax
    js .etr_cleanup_err

    ; Scatter each position in [wave_start, wave_end) from its bounce slot
    mov r15d, r12d                  ; m = wave_start
.etr_scat_lp:
    cmp r15d, r14d
    jae .etr_w_next
    mov rax, [rbp - 0x58]
    mov eax, [rax + r15*4]          ; pos = missed[m]
    mov rcx, [rbp - 0x38]
    mov esi, [rcx + rax*4]          ; id

    ; Find u in uniq_ids[0..n_uniq-1]
    xor edx, edx
.etr_find_u:
    cmp [rbp - 0x160 + rdx*4], esi
    je .etr_got_u
    inc edx
    jmp .etr_find_u

.etr_got_u:
    ; Save pos in r8, u in r9
    mov r8d, eax
    mov r9d, edx
    ; Copy weight row
    mov ecx, [rbx + EngramTable.w_row]
    test ecx, ecx
    jz .etr_sc_s
    mov rdi, [rbp - 0x40]
    test rdi, rdi
    jz .etr_sc_s
    mov rax, r8
    imul rax, rcx
    add rdi, rax
    mov rsi, r9
    shl rsi, 14
    add rsi, [rbx + EngramTable.bounce_buf]
    mov eax, [rbp - 0x260 + r9*4]   ; head_pad
    add rsi, rax
    ENGRAM_COPY_QWORDS

.etr_sc_s:
    mov ecx, [rbx + EngramTable.sdim]
    test ecx, ecx
    jz .etr_sc_nxt
    mov rdi, [rbp - 0x48]
    test rdi, rdi
    jz .etr_sc_nxt
    mov rax, r8
    imul rax, rcx
    add rdi, rax
    mov rsi, r9
    shl rsi, 14
    add rsi, 8192
    add rsi, [rbx + EngramTable.bounce_buf]
    mov eax, [rbp - 0x360 + r9*4]   ; head_pad_s
    add rsi, rax
    ENGRAM_COPY_QWORDS

.etr_sc_nxt:
    inc r15d
    jmp .etr_scat_lp

.etr_w_next:
    mov r12d, r14d
    jmp .etr_w_lp

.etr_insert:
    mov rdi, [rbx + EngramTable.cache]
    test rdi, rdi
    jz .etr_ok
    mov rsi, [rbp - 0x38]
    mov rdx, [rbp - 0x58]
    mov ecx, [rbp - 0x4C]
    mov r8, [rbp - 0x40]
    mov r9, [rbp - 0x48]
    call engram_cache_insert

.etr_ok:
    xor ebx, ebx
    jmp .etr_cleanup
.etr_err_mmap:
    mov ebx, DSV41_ERR_MMAP
    jmp .etr_ret
.etr_cleanup_err:
    mov ebx, eax
.etr_cleanup:
    mov rsi, [rbp - 0x60]
    test rsi, rsi
    jz .etr_ret
    mov rdi, [rbp - 0x58]
    mov eax, DSV41_SYS_munmap
    syscall
.etr_ret:
    mov eax, ebx
    add rsp, 0x778
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
.etr_ok_fast:
    xor eax, eax
    add rsp, 0x778
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; i32 engram_table_submit_async(EngramTable *tab [rdi], const u32 *row_ids [rsi],
;                               u32 n_rows [edx], void *dst_w [rcx], void *dst_s [r8])
; Non-blocking Engram prefetch:
;   - Probes 8-way RowCache (copies hits immediately via rep movsq)
;   - Deduplicates wave 0 misses (up to 64 unique rows)
;   - When io_uring is active, queues IORING_OP_READ SQEs and submits with
;     io_uring_enter(to_submit, min_complete=0, flags=0) (non-blocking)
;   - Returns >= 0 pending count (0 if 100% cache hit), or < 0 error code.
; ============================================================================
engram_table_submit_async:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40
    mov rbx, rdi                    ; tab
    mov [rbp - 0x38], rsi           ; row_ids
    mov [rbp - 0x40], edx           ; n_rows
    mov [rbp - 0x48], rcx           ; dst_w
    mov [rbp - 0x50], r8            ; dst_s

    mov dword [rbx + ET_ASYNC_FLAGS], 0
    mov dword [rbx + ET_ASYNC_PEND], 0
    test edx, edx
    jz .esa_zero
    cmp edx, ENGRAM_ASYNC_MAX_ROWS
    ja .esa_err_param

    ; Lazily mmap 64 KiB async scratch block
    mov r12, [rbx + ET_ASYNC_CTX]
    test r12, r12
    jnz .esa_ctx_ok
    mov eax, DSV41_SYS_mmap
    xor edi, edi
    mov rsi, ENGRAM_ASYNC_CTX_SZ
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_PRIVATE | WS_MAP_ANONYMOUS
    mov r8d, -1
    xor r9d, r9d
    syscall
    cmp rax, -4095
    jae .esa_err_mmap
    mov [rbx + ET_ASYNC_CTX], rax
    mov r12, rax

.esa_ctx_ok:
    mov rax, [rbp - 0x48]
    mov [rbx + ET_ASYNC_DST_W], rax
    mov rax, [rbp - 0x50]
    mov [rbx + ET_ASYNC_DST_S], rax
    mov ecx, [rbp - 0x40]
    mov [rbx + ET_ASYNC_NROWS], ecx

    ; Copy row_ids into async_ctx + AC_ROW_IDS
    lea rdi, [r12 + AC_ROW_IDS]
    mov rsi, [rbp - 0x38]
    rep movsd

    ; Probe RowCache (copies cache hits via rep movsq)
    mov rdi, [rbx + EngramTable.cache]
    test rdi, rdi
    jz .esa_all_miss
    lea rsi, [r12 + AC_ROW_IDS]
    mov edx, [rbx + ET_ASYNC_NROWS]
    mov rcx, [rbx + ET_ASYNC_DST_W]
    mov r8, [rbx + ET_ASYNC_DST_S]
    lea r9, [r12 + AC_MISSED]
    call engram_cache_lookup
    mov [rbx + ET_ASYNC_NMISS], eax
    test eax, eax
    jz .esa_zero
    jmp .esa_dedup_w0

.esa_all_miss:
    mov ecx, [rbx + ET_ASYNC_NROWS]
    mov [rbx + ET_ASYNC_NMISS], ecx
    lea rdi, [r12 + AC_MISSED]
    xor eax, eax
.esa_am_lp:
    cmp eax, ecx
    jae .esa_dedup_w0
    mov [rdi + rax*4], eax
    inc eax
    jmp .esa_am_lp

.esa_dedup_w0:
    ; Collect up to 64 distinct row IDs for wave 0
    xor r13d, r13d                  ; n_uniq = 0
    xor r14d, r14d                  ; wave_end = 0
    mov r15d, [rbx + ET_ASYNC_NMISS]
.esa_col:
    cmp r14d, r15d
    jae .esa_col_done
    mov eax, [r12 + AC_MISSED + r14*4]
    mov esi, [r12 + AC_ROW_IDS + rax*4]
    xor edx, edx
.esa_dd:
    cmp edx, r13d
    jae .esa_new_u
    cmp [r12 + AC_UNIQ_IDS + rdx*4], esi
    je .esa_col_nxt
    inc edx
    jmp .esa_dd
.esa_new_u:
    cmp r13d, DSV41_ENGRAM_BATCH_MAX
    jae .esa_col_done
    mov eax, esi
    cmp rax, [rbx + EngramTable.rows]
    jae .esa_err_param
    mov [r12 + AC_UNIQ_IDS + r13*4], esi
    inc r13d
.esa_col_nxt:
    inc r14d
    jmp .esa_col

.esa_col_done:
    mov [r12 + AC_WAVE_END], r14d
    mov [rbx + ET_ASYNC_NUNIQ], r13d

    cmp dword [rbx + EngramTable.uring_active], 0
    jne .esa_uring
    ; pread64 fallback: defer synchronous reads to engram_table_reap_async
    mov dword [rbx + ET_ASYNC_FLAGS], 1
    mov dword [rbx + ET_ASYNC_NSQES], 0
    mov eax, [rbx + ET_ASYNC_NMISS]
    mov [rbx + ET_ASYNC_PEND], eax
    jmp .esa_ret

.esa_uring:
    mov rax, [rbx + EngramTable.uring_sq_tail]
    mov r13d, [rax]                 ; local sq_tail
    xor r14d, r14d                  ; n_sqes = 0
    xor r15d, r15d                  ; u = 0 .. n_uniq - 1

.esa_ur_lp:
    cmp r15d, [rbx + ET_ASYNC_NUNIQ]
    jae .esa_ur_submit
    mov eax, [r12 + AC_UNIQ_IDS + r15*4]

    ; Weight segment SQE
    mov ecx, [rbx + EngramTable.w_row]
    imul rax, rcx
    add rax, [rbx + EngramTable.w_off]
    mov r8, rax
    and r8, DSV41_PAGE_MASK
    mov [r12 + AC_W_PADS + r15*4], r8d
    mov r9, rax
    and r9, ~DSV41_PAGE_MASK
    lea r10, [r8 + rcx]             ; min_ok
    mov [r12 + AC_MIN_OK + r14*8], r10
    lea r11, [r10 + DSV41_PAGE_MASK]
    and r11, ~DSV41_PAGE_MASK       ; aligned_len

    mov eax, r13d
    and eax, [rbx + EngramTable.uring_sq_mask]
    mov rdx, [rbx + EngramTable.uring_sq_array]
    mov [rdx + rax*4], eax
    shl rax, 6
    add rax, [rbx + EngramTable.uring_sqes]
    mov qword [rax + 0], 0
    mov qword [rax + 8], 0
    mov qword [rax + 16], 0
    mov qword [rax + 24], 0
    mov qword [rax + 32], 0
    mov qword [rax + 40], 0
    mov qword [rax + 48], 0
    mov qword [rax + 56], 0
    mov byte [rax + 0], IORING_OP_READ
    mov edx, [rbx + EngramTable.fd]
    mov [rax + 4], edx
    mov [rax + 8], r9
    mov rdx, r15
    shl rdx, 14
    add rdx, [rbx + EngramTable.bounce_buf]
    mov [rax + 16], rdx
    mov [rax + 24], r11d
    mov [rax + 32], r14
    inc r13d
    inc r14d
    inc qword [rbx + EngramTable.ssd_reads]
    add [rbx + EngramTable.ssd_bytes], r11

    ; Scale segment SQE (if sdim > 0)
    mov ecx, [rbx + EngramTable.sdim]
    test ecx, ecx
    jz .esa_ur_nxt
    mov eax, [r12 + AC_UNIQ_IDS + r15*4]
    imul rax, rcx
    add rax, [rbx + EngramTable.s_off]
    mov r8, rax
    and r8, DSV41_PAGE_MASK
    mov [r12 + AC_S_PADS + r15*4], r8d
    mov r9, rax
    and r9, ~DSV41_PAGE_MASK
    lea r10, [r8 + rcx]
    mov [r12 + AC_MIN_OK + r14*8], r10
    lea r11, [r10 + DSV41_PAGE_MASK]
    and r11, ~DSV41_PAGE_MASK

    mov eax, r13d
    and eax, [rbx + EngramTable.uring_sq_mask]
    mov rdx, [rbx + EngramTable.uring_sq_array]
    mov [rdx + rax*4], eax
    shl rax, 6
    add rax, [rbx + EngramTable.uring_sqes]
    mov qword [rax + 0], 0
    mov qword [rax + 8], 0
    mov qword [rax + 16], 0
    mov qword [rax + 24], 0
    mov qword [rax + 32], 0
    mov qword [rax + 40], 0
    mov qword [rax + 48], 0
    mov qword [rax + 56], 0
    mov byte [rax + 0], IORING_OP_READ
    mov edx, [rbx + EngramTable.fd]
    mov [rax + 4], edx
    mov [rax + 8], r9
    mov rdx, r15
    shl rdx, 14
    add rdx, 8192
    add rdx, [rbx + EngramTable.bounce_buf]
    mov [rax + 16], rdx
    mov [rax + 24], r11d
    mov [rax + 32], r14
    inc r13d
    inc r14d
    inc qword [rbx + EngramTable.ssd_reads]
    add [rbx + EngramTable.ssd_bytes], r11

.esa_ur_nxt:
    inc r15d
    jmp .esa_ur_lp

.esa_ur_submit:
    sfence
    mov rdx, [rbx + EngramTable.uring_sq_tail]
    mov [rdx], r13d
    mov [rbx + ET_ASYNC_NSQES], r14d

    ; Non-blocking submit: io_uring_enter(to_submit=n_sqes, min_complete=0, flags=0)
.esa_enter:
    mov eax, DSV41_SYS_io_uring_enter
    mov edi, [rbx + EngramTable.uring_fd]
    mov esi, r14d                   ; to_submit
    xor edx, edx                    ; min_complete = 0 (non-blocking)
    xor r10d, r10d                  ; flags = 0
    xor r8d, r8d
    xor r9d, r9d
    syscall
    cmp rax, -DSV41_EINTR
    je .esa_enter
    test rax, rax
    js .esa_err_read

    mov ecx, r14d
    sub ecx, eax
    cmp ecx, 0
    jge .esa_rem_ok
    xor ecx, ecx
.esa_rem_ok:
    mov [r12 + AC_SQES_REM_SUB], ecx
    mov dword [rbx + ET_ASYNC_FLAGS], 3 ; active | uring_submitted
    mov [rbx + ET_ASYNC_PEND], r14d
    mov eax, r14d                   ; return pending SQE count (>= 0)
    jmp .esa_ret

.esa_zero:
    xor eax, eax
    jmp .esa_ret
.esa_err_param:
    mov eax, DSV41_ERR_PARAM
    jmp .esa_ret
.esa_err_mmap:
    mov eax, DSV41_ERR_MMAP
    jmp .esa_ret
.esa_err_read:
    mov eax, DSV41_ERR_READ
.esa_ret:
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; i32 engram_table_reap_async(EngramTable *tab [rdi])
; Reaps CQEs submitted by engram_table_submit_async, scatters rows to
; dst_w/dst_s via rep movsq, completes any remaining waves or pread64
; fallback, and inserts fetched rows into RowCache. Returns 0 on success.
; ============================================================================
engram_table_reap_async:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24
    mov rbx, rdi                    ; tab

    mov eax, [rbx + ET_ASYNC_FLAGS]
    test eax, 1
    jz .era_ok                      ; nothing pending
    mov [rbp - 0x38], eax           ; save flags
    mov dword [rbx + ET_ASYNC_FLAGS], 0
    mov dword [rbx + ET_ASYNC_PEND], 0

    mov r12, [rbx + ET_ASYNC_CTX]
    test r12, r12
    jz .era_err_param

    test dword [rbp - 0x38], 2      ; uring_submitted?
    jz .era_fallback_waves

    ; --- Reap wave 0 io_uring CQEs ---
    mov r15d, [r12 + AC_SQES_REM_SUB] ; remaining to submit
    mov r13d, [rbx + ET_ASYNC_NSQES]  ; remaining to reap
.era_ur_enter:
    mov eax, DSV41_SYS_io_uring_enter
    mov edi, [rbx + EngramTable.uring_fd]
    mov esi, r15d
    mov edx, r13d
    mov r10d, IORING_ENTER_GETEVENTS
    xor r8d, r8d
    xor r9d, r9d
    syscall
    cmp rax, -DSV41_EINTR
    je .era_ur_enter
    test rax, rax
    js .era_err_read
    sub r15d, eax
    cmp r15d, 0
    jge .era_ur_reap
    xor r15d, r15d

.era_ur_reap:
    mov r8, [rbx + EngramTable.uring_cq_head]
    mov r9, [rbx + EngramTable.uring_cq_tail]
    mov ecx, [r8]
    mov edx, [r9]
    lfence
    xor r14d, r14d                  ; err flag
.era_cqe_lp:
    cmp ecx, edx
    je .era_cqe_upd
    mov eax, ecx
    and eax, [rbx + EngramTable.uring_cq_mask]
    shl rax, 4
    add rax, [rbx + EngramTable.uring_cqes]
    mov rsi, [rax + 0]              ; user_data (sqe ordinal)
    mov edi, [rax + 8]              ; res (i32)
    cmp edi, 0
    jl .era_cqe_bad
    movsxd rdi, edi
    cmp rdi, [r12 + AC_MIN_OK + rsi*8]
    jae .era_cqe_ok
.era_cqe_bad:
    mov r14d, 1
.era_cqe_ok:
    inc ecx
    dec r13d
    jmp .era_cqe_lp
.era_cqe_upd:
    sfence
    mov [r8], ecx
    test r14d, r14d
    jnz .era_err_read
    cmp r13d, 0
    jg .era_ur_enter

    ; Scatter wave 0 [0, wave_end) from bounce_buf -> dst_w / dst_s via rep movsq
    xor r15d, r15d                  ; m = 0
    mov r14d, [r12 + AC_WAVE_END]
.era_sc0_lp:
    cmp r15d, r14d
    jae .era_after_w0
    mov eax, [r12 + AC_MISSED + r15*4]
    mov esi, [r12 + AC_ROW_IDS + rax*4]
    xor edx, edx
.era_find0:
    cmp [r12 + AC_UNIQ_IDS + rdx*4], esi
    je .era_got0
    inc edx
    jmp .era_find0
.era_got0:
    mov r8d, eax                    ; pos
    mov r9d, edx                    ; u
    mov ecx, [rbx + EngramTable.w_row]
    test ecx, ecx
    jz .era_sc0_s
    mov rdi, [rbx + ET_ASYNC_DST_W]
    test rdi, rdi
    jz .era_sc0_s
    mov rax, r8
    imul rax, rcx
    add rdi, rax
    mov rsi, r9
    shl rsi, 14
    add rsi, [rbx + EngramTable.bounce_buf]
    mov eax, [r12 + AC_W_PADS + r9*4]
    add rsi, rax
    ENGRAM_COPY_QWORDS
.era_sc0_s:
    mov ecx, [rbx + EngramTable.sdim]
    test ecx, ecx
    jz .era_sc0_nxt
    mov rdi, [rbx + ET_ASYNC_DST_S]
    test rdi, rdi
    jz .era_sc0_nxt
    mov rax, r8
    imul rax, rcx
    add rdi, rax
    mov rsi, r9
    shl rsi, 14
    add rsi, 8192
    add rsi, [rbx + EngramTable.bounce_buf]
    mov eax, [r12 + AC_S_PADS + r9*4]
    add rsi, rax
    ENGRAM_COPY_QWORDS
.era_sc0_nxt:
    inc r15d
    jmp .era_sc0_lp

.era_after_w0:
    mov r13d, r14d                  ; wave_start = wave_end
    jmp .era_rem_waves

.era_fallback_waves:
    xor r13d, r13d                  ; wave_start = 0 (pread64 fallback processes all waves)

.era_rem_waves:
    ; Process any remaining misses in 64-unique-row waves (handles pread64 & >64 misses)
    cmp r13d, [rbx + ET_ASYNC_NMISS]
    jae .era_insert
    xor r14d, r14d                  ; n_uniq = 0
    mov r15d, r13d                  ; wave_end = wave_start
.era_col:
    cmp r15d, [rbx + ET_ASYNC_NMISS]
    jae .era_do_rd
    mov eax, [r12 + AC_MISSED + r15*4]
    mov esi, [r12 + AC_ROW_IDS + rax*4]
    xor edx, edx
.era_dd:
    cmp edx, r14d
    jae .era_nu
    cmp [r12 + AC_UNIQ_IDS + rdx*4], esi
    je .era_cnxt
    inc edx
    jmp .era_dd
.era_nu:
    cmp r14d, DSV41_ENGRAM_BATCH_MAX
    jae .era_do_rd
    mov [r12 + AC_UNIQ_IDS + r14*4], esi
    inc r14d
.era_cnxt:
    inc r15d
    jmp .era_col

.era_do_rd:
    mov rdi, rbx
    lea rsi, [r12 + AC_UNIQ_IDS]
    mov edx, r14d
    lea rcx, [r12 + AC_W_PADS]
    lea r8, [r12 + AC_S_PADS]
    call engram_read_wave
    test eax, eax
    js .era_ret

    ; Scatter [r13d, r15d)
    mov [rbp - 0x40], r15d          ; save wave_end
.era_scn_lp:
    cmp r13d, [rbp - 0x40]
    jae .era_rem_waves
    mov eax, [r12 + AC_MISSED + r13*4]
    mov esi, [r12 + AC_ROW_IDS + rax*4]
    xor edx, edx
.era_findn:
    cmp [r12 + AC_UNIQ_IDS + rdx*4], esi
    je .era_gotn
    inc edx
    jmp .era_findn
.era_gotn:
    mov r8d, eax
    mov r9d, edx
    mov ecx, [rbx + EngramTable.w_row]
    test ecx, ecx
    jz .era_scn_s
    mov rdi, [rbx + ET_ASYNC_DST_W]
    test rdi, rdi
    jz .era_scn_s
    mov rax, r8
    imul rax, rcx
    add rdi, rax
    mov rsi, r9
    shl rsi, 14
    add rsi, [rbx + EngramTable.bounce_buf]
    mov eax, [r12 + AC_W_PADS + r9*4]
    add rsi, rax
    ENGRAM_COPY_QWORDS
.era_scn_s:
    mov ecx, [rbx + EngramTable.sdim]
    test ecx, ecx
    jz .era_scn_nxt
    mov rdi, [rbx + ET_ASYNC_DST_S]
    test rdi, rdi
    jz .era_scn_nxt
    mov rax, r8
    imul rax, rcx
    add rdi, rax
    mov rsi, r9
    shl rsi, 14
    add rsi, 8192
    add rsi, [rbx + EngramTable.bounce_buf]
    mov eax, [r12 + AC_S_PADS + r9*4]
    add rsi, rax
    ENGRAM_COPY_QWORDS
.era_scn_nxt:
    inc r13d
    jmp .era_scn_lp

.era_insert:
    mov rdi, [rbx + EngramTable.cache]
    test rdi, rdi
    jz .era_ok
    lea rsi, [r12 + AC_ROW_IDS]
    lea rdx, [r12 + AC_MISSED]
    mov ecx, [rbx + ET_ASYNC_NMISS]
    mov r8, [rbx + ET_ASYNC_DST_W]
    mov r9, [rbx + ET_ASYNC_DST_S]
    call engram_cache_insert

.era_ok:
    xor eax, eax
    jmp .era_ret
.era_err_param:
    mov eax, DSV41_ERR_PARAM
    jmp .era_ret
.era_err_read:
    mov eax, DSV41_ERR_READ
.era_ret:
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; Read-only LFU victim reciprocal table: ceil(2^40 / (freq + 1)) for 0..255
; ============================================================================
section .rodata
align 8
tbl_victim_rcp:
%assign _f 0
%rep 256
    dq ((1 << 40) + _f) / (_f + 1)
%assign _f _f + 1
%endrep

section .note.GNU-stack noalloc noexec nowrite progbits
