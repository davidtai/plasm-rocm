; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/dsv41_tokenizer.asm
; Zero-Libc DeepSeek-V4.1 Byte-Level BPE Tokenizer (tokenizer.json).
;
; Loads HuggingFace tokenizer.json directly from a file path or pack directory
; (129,280 vocab, 127,741 merges, 1,283 added tokens). Implements the exact
; DeepSeek-V4.1 pre-tokenizer pipeline:
;   1. Leftmost-longest added-token partition via byte trie
;   2. Split(Isolated) \p{N}{1,3}
;   3. Split(Isolated) [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+
;   4. Split(Isolated) ASCII-punct+letters | non-punct-lead+letters | punct | ws
;   5. Byte-level BPE min-heap merge (lowest rank, then leftmost)
;
; Exports (x86-64 System V ABI, zero libc):
;   dsv41_tok_init(path) -> i32 (0 ok, <0 err)
;   dsv41_tok_fini()
;   dsv41_tok_vocab_size() -> u32
;   dsv41_tok_encode(text, len, out_ids, max_ids) -> i64 (count or <0 err)
;   dsv41_tok_decode(id, out_buf, max_len) -> i64 (byte len or <0 err)
; ============================================================================

bits 64
default rel

; --- Linux x86-64 syscalls & flags ---
%define TOK_SYS_open            2
%define TOK_SYS_close           3
%define TOK_SYS_fstat           5
%define TOK_SYS_mmap            9
%define TOK_SYS_munmap          11

%define TOK_O_RDONLY            0
%define TOK_PROT_READ           1
%define TOK_PROT_WRITE          2
%define TOK_MAP_PRIVATE         2
%define TOK_MAP_ANONYMOUS       0x20
%define TOK_MAP_NORESERVE       0x4000
%define TOK_STAT_MODE_OFF       24
%define TOK_STAT_SIZE_OFF       48
%define TOK_S_IFMT              0xF000
%define TOK_S_IFDIR             0x4000

; --- Table capacities ---
%define TOK_VOCAB_CAP           262144
%define TOK_HT_SIZE             524288
%define TOK_HT_MASK             524287
%define TOK_FIB_MULT_64         0x9E3779B97F4A7C15
%define TOK_TRIE_MAX_NODES      32768
%define TOK_TRIE_HT_SIZE        65536
%define TOK_TRIE_HT_MASK        65535
%define TOK_STR_POOL_BYTES      (8 * 1024 * 1024)
%define TOK_TMP_CAP             4096

; Arena layout offsets (all 4 KiB-aligned)
%define ARENA_VSTR_PTR_OFF      0
%define ARENA_VSTR_LEN_OFF      (TOK_VOCAB_CAP * 8)
%define ARENA_IS_ADDED_OFF      (ARENA_VSTR_LEN_OFF + TOK_VOCAB_CAP * 4)
%define ARENA_VTABLE_OFF        (ARENA_IS_ADDED_OFF + TOK_VOCAB_CAP)
%define ARENA_MTABLE_OFF        (ARENA_VTABLE_OFF + TOK_HT_SIZE * 4)
%define ARENA_TRIE_EDGES_OFF    (ARENA_MTABLE_OFF + TOK_HT_SIZE * 16)
%define ARENA_TRIE_TOK_OFF      (ARENA_TRIE_EDGES_OFF + TOK_TRIE_HT_SIZE * 8)
%define ARENA_STR_POOL_OFF      (ARENA_TRIE_TOK_OFF + TOK_TRIE_MAX_NODES * 4)
%define ARENA_TOTAL_BYTES       (ARENA_STR_POOL_OFF + TOK_STR_POOL_BYTES)

; --- Error codes ---
%define TOK_ERR_OPEN            -1
%define TOK_ERR_OVERFLOW        -2
%define TOK_ERR_MMAP            -3
%define TOK_ERR_JSON            -4
%define TOK_ERR_VOCAB           -5
%define TOK_ERR_PARAM           -6

; --- Unicode codepoint class bitmask ---
%define UC_L                    1
%define UC_M                    2
%define UC_N                    4
%define UC_P                    8
%define UC_S                    16
%define UC_W                    32
%define UC_LM                   (UC_L | UC_M)
%define UC_PS                   (UC_P | UC_S)
%define UC_LPS                  (UC_L | UC_P | UC_S)
%define CP_OOR                  0xFFFFFFFF
%define DS_UCLS_N               2301

; --- Per-call encoder stack context (128 bytes) ---
struc EncCtx
    .out_ids:           resq 1      ; +0x00 caller u32* output buffer
    .max_ids:           resq 1      ; +0x08 caller capacity
    .out_cnt:           resq 1      ; +0x10 written token count
    .err:               resq 1      ; +0x18 0 or negative error
    .w_map:             resq 1      ; +0x20 work mmap base
    .w_map_len:         resq 1      ; +0x28 work mmap byte length
    .w_cp:              resq 1      ; +0x30 u32[N+1] codepoints
    .w_cls:             resq 1      ; +0x38 u8[N+1] classes
    .w_wb:              resq 1      ; +0x40 u8[WB] UTF-8 word bytes
    .w_sid:             resq 1      ; +0x48 u32[WB] BPE symbol ids
    .w_sn:              resq 1      ; +0x50 u32[WB] BPE symbol byte lengths
    .w_sprev:           resq 1      ; +0x58 i32[WB] BPE prev links
    .w_snext:           resq 1      ; +0x60 i32[WB] BPE next links
    .w_heap:            resq 1      ; +0x68 heap entries (16 B each)
    .w_heap_cap:        resq 1      ; +0x70 heap capacity (entries)
    ._pad:              resq 1      ; +0x78
endstruc

section .bss
align 16
tok_inited:             resd 1
tok_vocab_sz:           resd 1
tok_arena:              resq 1
tok_str_cur:            resq 1
tok_str_end:            resq 1
tok_trie_nodes:         resd 1
tok_pad0:               resd 1

byte_ids:               resd 256
rev_bytes:              resb 512
added_first:            resb 256
tmp_buf:                resb TOK_TMP_CAP

global g_dsv41_tok_bos
global g_dsv41_tok_eos
global g_dsv41_tok_pad
global g_dsv41_tok_system
global g_dsv41_tok_user
global g_dsv41_tok_assistant
global g_dsv41_tok_eot
global g_dsv41_tok_think
global g_dsv41_tok_think_end

g_dsv41_tok_bos:        resd 1
g_dsv41_tok_eos:        resd 1
g_dsv41_tok_pad:        resd 1
g_dsv41_tok_system:     resd 1
g_dsv41_tok_user:       resd 1
g_dsv41_tok_assistant:  resd 1
g_dsv41_tok_eot:        resd 1
g_dsv41_tok_think:      resd 1
g_dsv41_tok_think_end:  resd 1

section .text

global dsv41_tok_init
global dsv41_tok_fini
global dsv41_tok_vocab_size
global dsv41_tok_encode
global dsv41_tok_decode

; ============================================================================
; Internal: tok_streq(s1 [rdi], len1 [rsi], s2 [rdx], len2 [rcx]) -> eax (1/0)
; ============================================================================
tok_streq:
    xor eax, eax
    cmp rsi, rcx
    jne .neq
    test rsi, rsi
    jz .eq
    xor r8d, r8d
.lp:
    mov r9b, [rdi + r8]
    cmp r9b, [rdx + r8]
    jne .neq
    inc r8
    cmp r8, rsi
    jb .lp
.eq:
    mov eax, 1
.neq:
    ret

; ============================================================================
; Internal: tok_json_ws(p [rdi], end [rsi]) -> rax
; ============================================================================
tok_json_ws:
    mov rax, rdi
.lp:
    cmp rax, rsi
    jae .done
    movzx ecx, byte [rax]
    cmp cl, ' '
    je .nx
    cmp cl, 9
    je .nx
    cmp cl, 10
    je .nx
    cmp cl, 13
    je .nx
    ret
.nx:
    inc rax
    jmp .lp
.done:
    ret

; ============================================================================
; Internal: tok_hex4(p [rdi], end [rsi]) -> eax (0..0xFFFF or -1 on error)
; ============================================================================
tok_hex4:
    lea rax, [rdi + 4]
    cmp rax, rsi
    ja .bad
    xor eax, eax
    xor ecx, ecx
.lp:
    movzx edx, byte [rdi + rcx]
    cmp dl, '0'
    jb .bad
    cmp dl, '9'
    jbe .dig
    cmp dl, 'A'
    jb .bad
    cmp dl, 'F'
    jbe .up
    cmp dl, 'a'
    jb .bad
    cmp dl, 'f'
    ja .bad
    sub edx, ('a' - 10)
    jmp .acc
.up:
    sub edx, ('A' - 10)
    jmp .acc
.dig:
    sub edx, '0'
.acc:
    shl eax, 4
    or eax, edx
    inc ecx
    cmp ecx, 4
    jb .lp
    ret
.bad:
    mov eax, -1
    ret

; ============================================================================
; Internal: tok_emit_utf8(cp [edi], dst [rsi], cur [rdx], cap [rcx]) -> rax
; Encodes one Unicode scalar value into UTF-8. Returns new cur, or -1 if full.
; ============================================================================
tok_emit_utf8:
    cmp edi, 0x80
    jae .u2
    lea rax, [rdx + 1]
    cmp rax, rcx
    ja .full
    mov [rsi + rdx], dil
    ret
.u2:
    cmp edi, 0x800
    jae .u3
    lea rax, [rdx + 2]
    cmp rax, rcx
    ja .full
    mov r8d, edi
    shr r8d, 6
    or r8d, 0xC0
    mov [rsi + rdx], r8b
    mov r8d, edi
    and r8d, 0x3F
    or r8d, 0x80
    mov [rsi + rdx + 1], r8b
    ret
.u3:
    cmp edi, 0x10000
    jae .u4
    lea rax, [rdx + 3]
    cmp rax, rcx
    ja .full
    mov r8d, edi
    shr r8d, 12
    or r8d, 0xE0
    mov [rsi + rdx], r8b
    mov r8d, edi
    shr r8d, 6
    and r8d, 0x3F
    or r8d, 0x80
    mov [rsi + rdx + 1], r8b
    mov r8d, edi
    and r8d, 0x3F
    or r8d, 0x80
    mov [rsi + rdx + 2], r8b
    ret
.u4:
    lea rax, [rdx + 4]
    cmp rax, rcx
    ja .full
    mov r8d, edi
    shr r8d, 18
    or r8d, 0xF0
    mov [rsi + rdx], r8b
    mov r8d, edi
    shr r8d, 12
    and r8d, 0x3F
    or r8d, 0x80
    mov [rsi + rdx + 1], r8b
    mov r8d, edi
    shr r8d, 6
    and r8d, 0x3F
    or r8d, 0x80
    mov [rsi + rdx + 2], r8b
    mov r8d, edi
    and r8d, 0x3F
    or r8d, 0x80
    mov [rsi + rdx + 3], r8b
    ret
.full:
    mov rax, -1
    ret

; ============================================================================
; Internal: tok_json_unescape(p [rdi], end [rsi], dst [rdx], cap [rcx],
;                             out_len [r8]) -> rax (ptr past '"', or 0 err)
; ============================================================================
tok_json_unescape:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi                    ; p
    mov r13, rsi                    ; end
    mov r14, rdx                    ; dst
    mov r15, rcx                    ; cap
    mov rbx, r8                     ; out_len*
    xor r9d, r9d                    ; out_idx

    cmp r12, r13
    jae .err
    cmp byte [r12], '"'
    jne .err
    inc r12

.lp:
    cmp r12, r13
    jae .err
    movzx eax, byte [r12]
    cmp al, '"'
    je .done
    cmp al, '\'
    je .esc
    cmp r9, r15
    jae .err
    mov [r14 + r9], al
    inc r9
    inc r12
    jmp .lp

.esc:
    inc r12
    cmp r12, r13
    jae .err
    movzx eax, byte [r12]
    inc r12
    cmp al, '"'
    je .emit1
    cmp al, '\'
    je .emit1
    cmp al, '/'
    je .emit1
    cmp al, 'b'
    je .eb
    cmp al, 'f'
    je .ef
    cmp al, 'n'
    je .en
    cmp al, 'r'
    je .er
    cmp al, 't'
    je .et
    cmp al, 'u'
    je .eu
    jmp .err
.eb:
    mov al, 8
    jmp .emit1
.ef:
    mov al, 12
    jmp .emit1
.en:
    mov al, 10
    jmp .emit1
.er:
    mov al, 13
    jmp .emit1
.et:
    mov al, 9
.emit1:
    cmp r9, r15
    jae .err
    mov [r14 + r9], al
    inc r9
    jmp .lp

.eu:
    push r9
    mov rdi, r12
    mov rsi, r13
    call tok_hex4
    pop r9
    test eax, eax
    js .err
    add r12, 4
    ; Combine UTF-16 surrogate pair if high surrogate followed by \uXXXX
    cmp eax, 0xD800
    jb .eu_emit
    cmp eax, 0xDBFF
    ja .eu_emit
    lea rcx, [r12 + 6]
    cmp rcx, r13
    ja .eu_emit
    cmp byte [r12], '\'
    jne .eu_emit
    cmp byte [r12 + 1], 'u'
    jne .eu_emit
    push rax
    push r9
    lea rdi, [r12 + 2]
    mov rsi, r13
    call tok_hex4
    pop r9
    pop rcx                         ; hi
    cmp eax, 0xDC00
    jb .eu_restore_hi
    cmp eax, 0xDFFF
    ja .eu_restore_hi
    add r12, 6
    sub ecx, 0xD800
    shl ecx, 10
    sub eax, 0xDC00
    add eax, ecx
    add eax, 0x10000
    jmp .eu_emit
.eu_restore_hi:
    mov eax, ecx
.eu_emit:
    mov edi, eax
    mov rsi, r14
    mov rdx, r9
    mov rcx, r15
    call tok_emit_utf8
    test rax, rax
    js .err
    mov r9, rax
    jmp .lp

.done:
    mov [rbx], r9
    lea rax, [r12 + 1]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.err:
    xor eax, eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: tok_json_u64(p [rdi], end [rsi], out [rdx]) -> rax (0 on error)
; ============================================================================
tok_json_u64:
    cmp rdi, rsi
    jae .err
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 9
    ja .err
    xor r8d, r8d
.lp:
    cmp rdi, rsi
    jae .ok
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 9
    ja .ok
    imul r8, r8, 10
    add r8, rax
    inc rdi
    jmp .lp
.ok:
    mov [rdx], r8
    mov rax, rdi
    ret
.err:
    xor eax, eax
    ret

; ============================================================================
; Internal: tok_json_skip(p [rdi], end [rsi]) -> rax (ptr past value, 0 err)
; ============================================================================
tok_json_skip:
    cmp rdi, rsi
    jae .err
    movzx eax, byte [rdi]
    cmp al, '"'
    je .str
    cmp al, '{'
    je .nest
    cmp al, '['
    je .nest
.prim:
    cmp rdi, rsi
    jae .ok
    movzx eax, byte [rdi]
    cmp al, ','
    je .ok
    cmp al, '}'
    je .ok
    cmp al, ']'
    je .ok
    cmp al, ' '
    je .ok
    cmp al, 9
    je .ok
    cmp al, 10
    je .ok
    cmp al, 13
    je .ok
    inc rdi
    jmp .prim
.str:
    inc rdi
.str_lp:
    cmp rdi, rsi
    jae .err
    movzx eax, byte [rdi]
    cmp al, '"'
    je .str_end
    cmp al, '\'
    jne .str_nx
    add rdi, 2
    cmp rdi, rsi
    ja .err
    jmp .str_lp
.str_nx:
    inc rdi
    jmp .str_lp
.str_end:
    inc rdi
.ok:
    mov rax, rdi
    ret
.nest:
    xor ecx, ecx
.nest_lp:
    cmp rdi, rsi
    jae .err
    movzx eax, byte [rdi]
    cmp al, '"'
    je .nstr
    cmp al, '{'
    je .inc
    cmp al, '['
    je .inc
    cmp al, '}'
    je .dec
    cmp al, ']'
    je .dec
    inc rdi
    jmp .nest_lp
.inc:
    inc ecx
    inc rdi
    jmp .nest_lp
.dec:
    dec ecx
    inc rdi
    test ecx, ecx
    jnz .nest_lp
    mov rax, rdi
    ret
.nstr:
    inc rdi
.nstr_lp:
    cmp rdi, rsi
    jae .err
    movzx eax, byte [rdi]
    cmp al, '"'
    je .nstr_end
    cmp al, '\'
    jne .nstr_nx
    add rdi, 2
    cmp rdi, rsi
    ja .err
    jmp .nstr_lp
.nstr_nx:
    inc rdi
    jmp .nstr_lp
.nstr_end:
    inc rdi
    jmp .nest_lp
.err:
    xor eax, eax
    ret

; ============================================================================
; Internal: tok_vslot(bytes [rdi], len [rsi]) -> eax = slot, edx = id+1 (0 empty)
; FNV-1a 32-bit hash lookup into open-addressed vtable.
; ============================================================================
tok_vslot:
    push rbx
    push r12
    push r13
    mov rbx, rdi                    ; bytes
    mov r12, rsi                    ; len
    mov r13, [tok_arena]

    mov eax, 2166136261
    xor ecx, ecx
.h:
    cmp rcx, r12
    jae .probe
    movzx edx, byte [rbx + rcx]
    xor eax, edx
    imul eax, eax, 16777619
    inc rcx
    jmp .h

.probe:
    and eax, TOK_HT_MASK
    mov r8d, [r13 + ARENA_VTABLE_OFF + rax*4]
    test r8d, r8d
    jz .done
    lea r9d, [r8d - 1]
    mov ecx, [r13 + ARENA_VSTR_LEN_OFF + r9*4]
    cmp rcx, r12
    jne .next
    mov rdi, [r13 + ARENA_VSTR_PTR_OFF + r9*8]
    mov rsi, rbx
    mov rcx, r12
    repe cmpsb
    je .done
.next:
    inc eax
    jmp .probe
.done:
    mov edx, r8d
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: tok_trie_step(node [edi], byte_val [esi]) -> eax (child or -1)
; ============================================================================
tok_trie_step:
    mov r8, [tok_arena]
    mov r9d, edi
    shl r9d, 8
    and esi, 0xFF
    or r9d, esi                     ; key = (node << 8) | byte
    mov eax, r9d
    imul eax, eax, 0x9E3779B1
    shr eax, 16                     ; 16-bit slot (0..65535)
.lp:
    and eax, TOK_TRIE_HT_MASK
    mov edx, [r8 + ARENA_TRIE_EDGES_OFF + rax*8]
    cmp edx, 0xFFFFFFFF
    je .miss
    cmp edx, r9d
    je .hit
    inc eax
    jmp .lp
.hit:
    mov eax, [r8 + ARENA_TRIE_EDGES_OFF + rax*8 + 4]
    ret
.miss:
    mov eax, -1
    ret

; ============================================================================
; Internal: tok_trie_insert(bytes [rdi], len [rsi], tok_id [edx]) -> eax (0 ok)
; ============================================================================
tok_trie_insert:
    push rbx
    push r12
    push r13
    push r14
    mov rbx, rdi                    ; bytes
    mov r12, rsi                    ; len
    mov r13d, edx                   ; tok_id
    test r12, r12
    jz .ok

    movzx eax, byte [rbx]
    lea r9, [added_first]
    mov byte [r9 + rax], 1

    mov r14, [tok_arena]
    xor ecx, ecx                    ; cur node = 0
    xor r8d, r8d                    ; byte index
.lp:
    cmp r8, r12
    jae .mark
    movzx esi, byte [rbx + r8]
    mov r9d, ecx
    shl r9d, 8
    or r9d, esi                     ; key
    mov eax, r9d
    imul eax, eax, 0x9E3779B1
    shr eax, 16
.probe:
    and eax, TOK_TRIE_HT_MASK
    mov edx, [r14 + ARENA_TRIE_EDGES_OFF + rax*8]
    cmp edx, r9d
    je .found
    cmp edx, 0xFFFFFFFF
    je .create
    inc eax
    jmp .probe
.found:
    mov ecx, [r14 + ARENA_TRIE_EDGES_OFF + rax*8 + 4]
    inc r8
    jmp .lp
.create:
    mov ecx, [tok_trie_nodes]
    cmp ecx, TOK_TRIE_MAX_NODES
    jae .err
    mov [r14 + ARENA_TRIE_EDGES_OFF + rax*8], r9d
    mov [r14 + ARENA_TRIE_EDGES_OFF + rax*8 + 4], ecx
    inc dword [tok_trie_nodes]
    inc r8
    jmp .lp
.mark:
    mov [r14 + ARENA_TRIE_TOK_OFF + rcx*4], r13d
.ok:
    xor eax, eax
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.err:
    mov eax, TOK_ERR_VOCAB
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: tok_trie_lookup_exact(bytes [rdi], len [rsi]) -> eax (id or -1)
; ============================================================================
tok_trie_lookup_exact:
    push rbx
    push r12
    push r13
    push r14
    mov rbx, rdi
    mov r12, rsi
    xor r13d, r13d                  ; cur node = 0
    xor r14d, r14d                  ; i
.lp:
    cmp r14, r12
    jae .done
    mov edi, r13d
    movzx esi, byte [rbx + r14]
    call tok_trie_step
    test eax, eax
    js .miss
    mov r13d, eax
    inc r14
    jmp .lp
.done:
    mov rax, [tok_arena]
    mov eax, [rax + ARENA_TRIE_TOK_OFF + r13*4]
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.miss:
    mov eax, -1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: tok_parse_added_tokens(p [rdi], end [rsi]) -> rax (ptr past ']', 0 err)
; ============================================================================
tok_parse_added_tokens:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 56
    ; [rbp-0x38] = cur_id (u64)
    ; [rbp-0x40] = content_ptr
    ; [rbp-0x48] = content_len
    ; [rbp-0x50] = has_flags (bit0=id, bit1=content)
    ; [rbp-0x58] = key_len
    mov r12, rdi
    mov r13, rsi

    cmp r12, r13
    jae .err
    cmp byte [r12], '['
    jne .err
    inc r12

.arr_lp:
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .err
    cmp byte [r12], ']'
    je .arr_done
    cmp byte [r12], '{'
    jne .err
    inc r12

    mov qword [rbp - 0x50], 0
.obj_lp:
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .err
    cmp byte [r12], '}'
    je .obj_done

    mov rdi, r12
    mov rsi, r13
    lea rdx, [tmp_buf]
    mov ecx, TOK_TMP_CAP
    lea r8, [rbp - 0x58]
    call tok_json_unescape
    test rax, rax
    jz .err
    mov r12, rax

    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .err
    cmp byte [r12], ':'
    jne .err
    inc r12

    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax

    ; Check "id"
    lea rdi, [tmp_buf]
    mov rsi, [rbp - 0x58]
    lea rdx, [s_k_id]
    mov ecx, 2
    call tok_streq
    test eax, eax
    jnz .f_id

    ; Check "content"
    lea rdi, [tmp_buf]
    mov rsi, [rbp - 0x58]
    lea rdx, [s_k_content]
    mov ecx, 7
    call tok_streq
    test eax, eax
    jnz .f_content

    mov rdi, r12
    mov rsi, r13
    call tok_json_skip
    test rax, rax
    jz .err
    mov r12, rax
    jmp .obj_sep

.f_id:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [rbp - 0x38]
    call tok_json_u64
    test rax, rax
    jz .err
    mov r12, rax
    or qword [rbp - 0x50], 1
    jmp .obj_sep

.f_content:
    mov rdx, [tok_str_cur]
    mov rcx, [tok_str_end]
    sub rcx, rdx
    mov rdi, r12
    mov rsi, r13
    lea r8, [rbp - 0x48]
    mov [rbp - 0x40], rdx
    call tok_json_unescape
    test rax, rax
    jz .err
    mov r12, rax
    mov rax, [rbp - 0x48]
    add [tok_str_cur], rax
    or qword [rbp - 0x50], 2

.obj_sep:
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .err
    cmp byte [r12], ','
    je .obj_comma
    cmp byte [r12], '}'
    je .obj_done
    jmp .err
.obj_comma:
    inc r12
    jmp .obj_lp

.obj_done:
    inc r12                         ; skip '}'
    cmp qword [rbp - 0x50], 3
    jne .arr_sep
    mov rbx, [rbp - 0x38]
    cmp rbx, TOK_VOCAB_CAP
    jae .err
    mov r14, [tok_arena]
    mov rax, [rbp - 0x40]
    mov rcx, [rbp - 0x48]
    mov [r14 + ARENA_VSTR_PTR_OFF + rbx*8], rax
    mov [r14 + ARENA_VSTR_LEN_OFF + rbx*4], ecx
    mov byte [r14 + ARENA_IS_ADDED_OFF + rbx], 1
    lea eax, [ebx + 1]
    cmp eax, [tok_vocab_sz]
    jbe .ins_trie
    mov [tok_vocab_sz], eax
.ins_trie:
    mov rdi, [rbp - 0x40]
    mov rsi, [rbp - 0x48]
    mov edx, ebx
    call tok_trie_insert
    test eax, eax
    js .err

.arr_sep:
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .err
    cmp byte [r12], ','
    je .arr_comma
    cmp byte [r12], ']'
    je .arr_done
    jmp .err
.arr_comma:
    inc r12
    jmp .arr_lp

.arr_done:
    lea rax, [r12 + 1]
    jmp .ret
.err:
    xor eax, eax
.ret:
    add rsp, 56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; Internal: tok_parse_vocab(p [rdi], end [rsi]) -> i32 (0 ok, <0 err)
; Parses "vocab": { "<token>": <id>, ... } into vstr + vtable.
; ============================================================================
tok_parse_vocab:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40
    ; [rbp-0x38] = str_ptr
    ; [rbp-0x40] = str_len
    ; [rbp-0x48] = id_val
    mov r12, rdi
    mov r13, rsi
    mov r14, [tok_arena]

    cmp r12, r13
    jae .err
    cmp byte [r12], '{'
    jne .err
    inc r12

.lp:
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .err
    cmp byte [r12], '}'
    je .ok

    mov rdx, [tok_str_cur]
    mov rcx, [tok_str_end]
    sub rcx, rdx
    mov [rbp - 0x38], rdx
    mov rdi, r12
    mov rsi, r13
    lea r8, [rbp - 0x40]
    call tok_json_unescape
    test rax, rax
    jz .err
    mov r12, rax
    mov rax, [rbp - 0x40]
    add [tok_str_cur], rax

    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .err
    cmp byte [r12], ':'
    jne .err
    inc r12

    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax

    mov rdi, r12
    mov rsi, r13
    lea rdx, [rbp - 0x48]
    call tok_json_u64
    test rax, rax
    jz .err
    mov r12, rax

    mov rbx, [rbp - 0x48]
    cmp rbx, TOK_VOCAB_CAP
    jae .err
    ; Record string for decode (preserve added_tokens entry on overlap)
    cmp byte [r14 + ARENA_IS_ADDED_OFF + rbx], 0
    jne .ins_vt
    mov rax, [rbp - 0x38]
    mov rcx, [rbp - 0x40]
    mov [r14 + ARENA_VSTR_PTR_OFF + rbx*8], rax
    mov [r14 + ARENA_VSTR_LEN_OFF + rbx*4], ecx
.ins_vt:
    lea eax, [ebx + 1]
    cmp eax, [tok_vocab_sz]
    jbe .do_vt
    mov [tok_vocab_sz], eax
.do_vt:
    mov rdi, [rbp - 0x38]
    mov rsi, [rbp - 0x40]
    call tok_vslot
    test edx, edx
    jnz .sep
    lea ecx, [ebx + 1]
    mov [r14 + ARENA_VTABLE_OFF + rax*4], ecx

.sep:
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .err
    cmp byte [r12], ','
    je .comma
    cmp byte [r12], '}'
    je .ok
    jmp .err
.comma:
    inc r12
    jmp .lp

.ok:
    xor eax, eax
    jmp .ret
.err:
    mov eax, TOK_ERR_JSON
.ret:
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; Internal: tok_parse_merges(p [rdi], end [rsi]) -> i32 (0 ok, <0 err)
; Parses "merges": [ "A B", ... ] or [ ["A","B"], ... ] into mtable.
; ============================================================================
tok_parse_merges:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40
    ; [rbp-0x38] = len_a
    ; [rbp-0x40] = len_b
    ; [rbp-0x48] = key (id_a<<32 | id_b)
    mov r12, rdi
    mov r13, rsi
    mov r14, [tok_arena]
    xor ebx, ebx                    ; rank = 0

    cmp r12, r13
    jae .err
    cmp byte [r12], '['
    jne .err
    inc r12

.lp:
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .err
    cmp byte [r12], ']'
    je .ok

    cmp byte [r12], '['
    je .pair_arr

    ; Form 1: "A B" string
    mov rdi, r12
    mov rsi, r13
    lea rdx, [tmp_buf]
    mov ecx, TOK_TMP_CAP
    lea r8, [rbp - 0x38]
    call tok_json_unescape
    test rax, rax
    jz .err
    mov r12, rax

    ; Find space at index >= 1
    mov rcx, [rbp - 0x38]           ; total_len
    cmp rcx, 3
    jb .err
    lea r11, [tmp_buf]
    mov r8d, 1
.find_sp:
    cmp r8, rcx
    jae .err
    cmp byte [r11 + r8], ' '
    je .got_sp
    inc r8
    jmp .find_sp
.got_sp:
    mov r9, rcx
    sub r9, r8
    dec r9                          ; len_b
    test r9, r9
    jz .err
    mov [rbp - 0x38], r8            ; len_a
    mov [rbp - 0x40], r9            ; len_b

    ; Lookup id_a
    lea rdi, [tmp_buf]
    mov rsi, r8
    call tok_vslot
    test edx, edx
    jz .err
    lea eax, [edx - 1]
    shl rax, 32
    mov [rbp - 0x48], rax

    ; Lookup id_b
    mov r8, [rbp - 0x38]
    lea rdi, [tmp_buf]
    lea rdi, [rdi + r8 + 1]
    mov rsi, [rbp - 0x40]
    call tok_vslot
    test edx, edx
    jz .err
    lea eax, [edx - 1]
    or [rbp - 0x48], rax

    ; Shift B left by 1 byte to form A+B in tmp_buf
    mov r8, [rbp - 0x38]
    mov rcx, [rbp - 0x40]
    lea rdi, [tmp_buf]
    add rdi, r8
    lea rsi, [rdi + 1]
    rep movsb
    jmp .lookup_ab

.pair_arr:
    ; Form 2: ["A", "B"] two-element array
    inc r12
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    mov rdi, r12
    mov rsi, r13
    lea rdx, [tmp_buf]
    mov ecx, TOK_TMP_CAP
    lea r8, [rbp - 0x38]
    call tok_json_unescape
    test rax, rax
    jz .err
    mov r12, rax
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .err
    cmp byte [r12], ','
    jne .err
    inc r12
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    mov r8, [rbp - 0x38]
    lea rdx, [tmp_buf]
    add rdx, r8
    mov ecx, TOK_TMP_CAP
    sub rcx, r8
    mov rdi, r12
    mov rsi, r13
    lea r8, [rbp - 0x40]
    call tok_json_unescape
    test rax, rax
    jz .err
    mov r12, rax
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .err
    cmp byte [r12], ']'
    jne .err
    inc r12

    lea rdi, [tmp_buf]
    mov rsi, [rbp - 0x38]
    call tok_vslot
    test edx, edx
    jz .err
    lea eax, [edx - 1]
    shl rax, 32
    mov [rbp - 0x48], rax

    mov r8, [rbp - 0x38]
    lea rdi, [tmp_buf]
    add rdi, r8
    mov rsi, [rbp - 0x40]
    call tok_vslot
    test edx, edx
    jz .err
    lea eax, [edx - 1]
    or [rbp - 0x48], rax

.lookup_ab:
    lea rdi, [tmp_buf]
    mov rsi, [rbp - 0x38]
    add rsi, [rbp - 0x40]
    call tok_vslot
    test edx, edx
    jz .err
    lea r15d, [edx - 1]             ; merged_id

    ; Insert (key, rank, merged_id) into mtable
    mov r10, [rbp - 0x48]
    mov rdx, TOK_FIB_MULT_64
    imul rdx, r10
    shr rdx, 45                     ; top 19 bits -> 0..524287
.m_pr:
    mov rcx, rdx
    shl rcx, 4
    cmp dword [r14 + ARENA_MTABLE_OFF + rcx + 8], -1
    je .m_ins
    cmp [r14 + ARENA_MTABLE_OFF + rcx + 0], r10
    je .m_next                      ; keep earliest rank on duplicate pair
    inc edx
    and edx, TOK_HT_MASK
    jmp .m_pr
.m_ins:
    mov [r14 + ARENA_MTABLE_OFF + rcx + 0], r10
    mov [r14 + ARENA_MTABLE_OFF + rcx + 8], ebx
    mov [r14 + ARENA_MTABLE_OFF + rcx + 12], r15d
.m_next:
    inc ebx

    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .err
    cmp byte [r12], ','
    je .comma
    cmp byte [r12], ']'
    je .ok
    jmp .err
.comma:
    inc r12
    jmp .lp

.ok:
    xor eax, eax
    jmp .ret
.err:
    mov eax, TOK_ERR_JSON
.ret:
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; void dsv41_tok_fini(void)
; Unmaps the tokenizer table arena and resets state.
; ============================================================================
dsv41_tok_fini:
    mov rdi, [tok_arena]
    test rdi, rdi
    jz .done
    mov rsi, ARENA_TOTAL_BYTES
    mov eax, TOK_SYS_munmap
    syscall
    mov qword [tok_arena], 0
.done:
    mov dword [tok_inited], 0
    mov dword [tok_vocab_sz], 0
    ret

; ============================================================================
; u32 dsv41_tok_vocab_size(void)
; ============================================================================
dsv41_tok_vocab_size:
    mov eax, [tok_vocab_sz]
    ret

; ============================================================================
; i32 dsv41_tok_init(const char *path [rdi])
; Accepts either a tokenizer.json file path or a pack directory containing
; tokenizer.json. Returns 0 on success or negative TOK_ERR_*.
; ============================================================================
dsv41_tok_init:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 728
    ; [rsp+0..143]    = struct stat (144 B)
    ; [rsp+144..655]  = path_buf (512 B)
    ; [rsp+656]       = file_map
    ; [rsp+664]       = file_size
    ; [rsp+672]       = vocab_start
    ; [rsp+680]       = vocab_end
    ; [rsp+688]       = merges_start
    ; [rsp+696]       = merges_end
    ; [rsp+704]       = key_len
    ; [rsp+712]       = orig path
    mov [rsp + 712], rdi
    test rdi, rdi
    jz .err_param

    call dsv41_tok_fini

    ; Open path
    mov eax, TOK_SYS_open
    mov rdi, [rsp + 712]
    mov esi, TOK_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err_open
    mov ebx, eax                    ; fd

    mov eax, TOK_SYS_fstat
    mov edi, ebx
    lea rsi, [rsp]
    syscall
    test rax, rax
    js .close_err_open

    ; If directory, close and open "<path>/tokenizer.json"
    mov eax, [rsp + TOK_STAT_MODE_OFF]
    and eax, TOK_S_IFMT
    cmp eax, TOK_S_IFDIR
    jne .have_file

    mov eax, TOK_SYS_close
    mov edi, ebx
    syscall

    ; Build "<path>/tokenizer.json" in [rsp+144]
    lea rdi, [rsp + 144]
    mov rsi, [rsp + 712]
    xor ecx, ecx
.cp_dir:
    mov al, [rsi + rcx]
    test al, al
    jz .cp_sl
    cmp ecx, 480
    jae .err_open
    mov [rdi + rcx], al
    inc ecx
    jmp .cp_dir
.cp_sl:
    test ecx, ecx
    jz .cp_fn
    cmp byte [rdi + rcx - 1], '/'
    je .cp_fn
    mov byte [rdi + rcx], '/'
    inc ecx
.cp_fn:
    lea rsi, [s_fn_tok]
    xor edx, edx
.cp_fn_lp:
    mov al, [rsi + rdx]
    mov [rdi + rcx], al
    test al, al
    jz .open_joined
    inc ecx
    inc edx
    jmp .cp_fn_lp

.open_joined:
    mov eax, TOK_SYS_open
    lea rdi, [rsp + 144]
    mov esi, TOK_O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err_open
    mov ebx, eax

    mov eax, TOK_SYS_fstat
    mov edi, ebx
    lea rsi, [rsp]
    syscall
    test rax, rax
    js .close_err_open

.have_file:
    mov r12, [rsp + TOK_STAT_SIZE_OFF]
    test r12, r12
    jle .close_err_open
    mov [rsp + 664], r12

    ; mmap tokenizer.json read-only
    xor edi, edi
    mov rsi, r12
    mov edx, TOK_PROT_READ
    mov r10d, TOK_MAP_PRIVATE
    mov r8d, ebx
    xor r9d, r9d
    mov eax, TOK_SYS_mmap
    syscall
    push rax
    mov eax, TOK_SYS_close
    mov edi, ebx
    syscall
    pop rax
    cmp rax, -4095
    jae .err_mmap
    mov [rsp + 656], rax

    ; Allocate anonymous arena for vocab, merges, trie, string pool
    xor edi, edi
    mov rsi, ARENA_TOTAL_BYTES
    mov edx, TOK_PROT_READ | TOK_PROT_WRITE
    mov r10d, TOK_MAP_PRIVATE | TOK_MAP_ANONYMOUS | TOK_MAP_NORESERVE
    mov r8, -1
    xor r9d, r9d
    mov eax, TOK_SYS_mmap
    syscall
    cmp rax, -4095
    jae .unmap_file_err_mmap
    mov [tok_arena], rax
    mov r14, rax

    ; Initialize arena sentinels
    lea rdi, [r14 + ARENA_MTABLE_OFF]
    mov rcx, TOK_HT_SIZE * 2
    mov rax, -1
    rep stosq

    lea rdi, [r14 + ARENA_TRIE_EDGES_OFF]
    mov rcx, TOK_TRIE_HT_SIZE
    mov rax, -1
    rep stosq

    lea rdi, [r14 + ARENA_TRIE_TOK_OFF]
    mov rcx, TOK_TRIE_MAX_NODES
    mov eax, -1
    rep stosd

    lea rdi, [added_first]
    xor eax, eax
    mov ecx, 256 / 8
    rep stosq

    lea rax, [r14 + ARENA_STR_POOL_OFF]
    mov [tok_str_cur], rax
    add rax, TOK_STR_POOL_BYTES
    mov [tok_str_end], rax
    mov dword [tok_trie_nodes], 1
    mov dword [tok_vocab_sz], 0
    mov qword [rsp + 672], 0
    mov qword [rsp + 680], 0
    mov qword [rsp + 688], 0
    mov qword [rsp + 696], 0

    ; Parse top-level JSON object
    mov r12, [rsp + 656]
    mov r13, r12
    add r13, [rsp + 664]

    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .parse_fail
    cmp byte [r12], '{'
    jne .parse_fail
    inc r12

.top_lp:
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .parse_fail
    cmp byte [r12], '}'
    je .top_done

    mov rdi, r12
    mov rsi, r13
    lea rdx, [tmp_buf]
    mov ecx, TOK_TMP_CAP
    lea r8, [rsp + 704]
    call tok_json_unescape
    test rax, rax
    jz .parse_fail
    mov r12, rax

    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .parse_fail
    cmp byte [r12], ':'
    jne .parse_fail
    inc r12

    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax

    ; Match "added_tokens"
    lea rdi, [tmp_buf]
    mov rsi, [rsp + 704]
    lea rdx, [s_k_added_tokens]
    mov ecx, 12
    call tok_streq
    test eax, eax
    jnz .do_added

    ; Match "model"
    lea rdi, [tmp_buf]
    mov rsi, [rsp + 704]
    lea rdx, [s_k_model]
    mov ecx, 5
    call tok_streq
    test eax, eax
    jnz .do_model

    mov rdi, r12
    mov rsi, r13
    call tok_json_skip
    test rax, rax
    jz .parse_fail
    mov r12, rax
    jmp .top_sep

.do_added:
    mov rdi, r12
    mov rsi, r13
    call tok_parse_added_tokens
    test rax, rax
    jz .parse_fail
    mov r12, rax
    jmp .top_sep

.do_model:
    ; Scan model object to record vocab and merges spans (order-independent)
    cmp r12, r13
    jae .parse_fail
    cmp byte [r12], '{'
    jne .parse_fail
    inc r12
.mod_lp:
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .parse_fail
    cmp byte [r12], '}'
    je .mod_done

    mov rdi, r12
    mov rsi, r13
    lea rdx, [tmp_buf]
    mov ecx, TOK_TMP_CAP
    lea r8, [rsp + 704]
    call tok_json_unescape
    test rax, rax
    jz .parse_fail
    mov r12, rax

    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .parse_fail
    cmp byte [r12], ':'
    jne .parse_fail
    inc r12

    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax

    mov r15, r12                    ; value start
    mov rdi, r12
    mov rsi, r13
    call tok_json_skip
    test rax, rax
    jz .parse_fail
    mov r12, rax                    ; value end

    lea rdi, [tmp_buf]
    mov rsi, [rsp + 704]
    lea rdx, [s_k_vocab]
    mov ecx, 5
    call tok_streq
    test eax, eax
    jz .chk_merges
    mov [rsp + 672], r15
    mov [rsp + 680], r12
    jmp .mod_sep
.chk_merges:
    lea rdi, [tmp_buf]
    mov rsi, [rsp + 704]
    lea rdx, [s_k_merges]
    mov ecx, 6
    call tok_streq
    test eax, eax
    jz .mod_sep
    mov [rsp + 688], r15
    mov [rsp + 696], r12
.mod_sep:
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .parse_fail
    cmp byte [r12], ','
    je .mod_comma
    cmp byte [r12], '}'
    je .mod_done
    jmp .parse_fail
.mod_comma:
    inc r12
    jmp .mod_lp
.mod_done:
    inc r12                         ; skip '}'

.top_sep:
    mov rdi, r12
    mov rsi, r13
    call tok_json_ws
    mov r12, rax
    cmp r12, r13
    jae .parse_fail
    cmp byte [r12], ','
    je .top_comma
    cmp byte [r12], '}'
    je .top_done
    jmp .parse_fail
.top_comma:
    inc r12
    jmp .top_lp

.top_done:
    ; Parse vocab first, then merges
    mov rdi, [rsp + 672]
    mov rsi, [rsp + 680]
    test rdi, rdi
    jz .parse_fail
    call tok_parse_vocab
    test eax, eax
    js .parse_fail

    mov rdi, [rsp + 688]
    mov rsi, [rsp + 696]
    test rdi, rdi
    jz .after_merges
    call tok_parse_merges
    test eax, eax
    js .parse_fail

.after_merges:
    ; Unmap tokenizer.json file
    mov rdi, [rsp + 656]
    mov rsi, [rsp + 664]
    mov eax, TOK_SYS_munmap
    syscall

    ; Build GPT-2 byte <-> unicode tables and byte_ids[256]
    xor ebx, ebx
    mov r12d, 256
.b_lp:
    mov eax, ebx
    cmp eax, 33
    jb .b_remap
    cmp eax, 126
    jbe .b_ok
    cmp eax, 161
    jb .b_remap
    cmp eax, 172
    jbe .b_ok
    cmp eax, 174
    jae .b_ok
.b_remap:
    mov eax, r12d
    inc r12d
.b_ok:
    lea r9, [rev_bytes]
    mov [r9 + rax], bl
    lea rdi, [tmp_buf]
    mov esi, 1
    cmp eax, 128
    jb .b_asc
    mov ecx, eax
    shr ecx, 6
    or ecx, 0xC0
    mov [rdi], cl
    and eax, 63
    or eax, 0x80
    mov esi, 2
.b_asc:
    mov [rdi + rsi - 1], al
    call tok_vslot
    test edx, edx
    jz .vocab_fail
    lea eax, [edx - 1]
    lea r9, [byte_ids]
    mov [r9 + rbx*4], eax
    inc ebx
    cmp ebx, 256
    jb .b_lp

    ; Populate standard DeepSeek-V4.1 special token IDs
    lea rdi, [s_sp_bos]
    mov esi, s_sp_bos_len
    call tok_trie_lookup_exact
    mov [g_dsv41_tok_bos], eax

    lea rdi, [s_sp_eos]
    mov esi, s_sp_eos_len
    call tok_trie_lookup_exact
    mov [g_dsv41_tok_eos], eax

    lea rdi, [s_sp_pad]
    mov esi, s_sp_pad_len
    call tok_trie_lookup_exact
    mov [g_dsv41_tok_pad], eax

    lea rdi, [s_sp_system]
    mov esi, s_sp_system_len
    call tok_trie_lookup_exact
    mov [g_dsv41_tok_system], eax

    lea rdi, [s_sp_user]
    mov esi, s_sp_user_len
    call tok_trie_lookup_exact
    mov [g_dsv41_tok_user], eax

    lea rdi, [s_sp_asst]
    mov esi, s_sp_asst_len
    call tok_trie_lookup_exact
    mov [g_dsv41_tok_assistant], eax

    lea rdi, [s_sp_eot]
    mov esi, s_sp_eot_len
    call tok_trie_lookup_exact
    mov [g_dsv41_tok_eot], eax

    lea rdi, [s_sp_think]
    mov esi, s_sp_think_len
    call tok_trie_lookup_exact
    mov [g_dsv41_tok_think], eax

    lea rdi, [s_sp_think_end]
    mov esi, s_sp_think_end_len
    call tok_trie_lookup_exact
    mov [g_dsv41_tok_think_end], eax

    mov dword [tok_inited], 1
    xor eax, eax
    jmp .ret

.vocab_fail:
    call dsv41_tok_fini
    mov eax, TOK_ERR_VOCAB
    jmp .ret
.parse_fail:
    mov rdi, [rsp + 656]
    mov rsi, [rsp + 664]
    mov eax, TOK_SYS_munmap
    syscall
    call dsv41_tok_fini
    mov eax, TOK_ERR_JSON
    jmp .ret
.unmap_file_err_mmap:
    mov rdi, [rsp + 656]
    mov rsi, [rsp + 664]
    mov eax, TOK_SYS_munmap
    syscall
.err_mmap:
    mov eax, TOK_ERR_MMAP
    jmp .ret
.close_err_open:
    mov eax, TOK_SYS_close
    mov edi, ebx
    syscall
.err_open:
    mov eax, TOK_ERR_OPEN
    jmp .ret
.err_param:
    mov eax, TOK_ERR_PARAM
.ret:
    add rsp, 728
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; Internal: ds_ucls_of(cp [eax]) -> eax (UC_* class bitmask)
; ============================================================================
ds_ucls_of:
    cmp eax, 128
    jae .hi
    lea r9, [ds_ucls_ascii]
    movzx eax, byte [r9 + rax]
    ret
.hi:
    lea r9, [ds_ucls_start]
    xor ecx, ecx
    mov edx, DS_UCLS_N - 1
.bs:
    cmp ecx, edx
    jae .found
    lea r8d, [rcx + rdx + 1]
    shr r8d, 1
    cmp [r9 + r8*4], eax
    ja .lo
    mov ecx, r8d
    jmp .bs
.lo:
    lea edx, [r8 - 1]
    jmp .bs
.found:
    lea r9, [ds_ucls_cls]
    movzx eax, byte [r9 + rcx]
    ret

; ============================================================================
; Internal: ds_lookup_merge(id_a [edi], id_b [esi]) -> eax=rank (-1 none), edx=merged
; ============================================================================
ds_lookup_merge:
    mov r9, [tok_arena]
    mov eax, edi
    shl rax, 32
    mov ecx, esi
    or rax, rcx
    mov r8, rax
    mov rdx, TOK_FIB_MULT_64
    imul rdx, rax
    shr rdx, 45
.lp:
    mov rcx, rdx
    shl rcx, 4
    mov eax, [r9 + ARENA_MTABLE_OFF + rcx + 8]
    cmp eax, -1
    je .none
    cmp [r9 + ARENA_MTABLE_OFF + rcx + 0], r8
    je .hit
    inc edx
    and edx, TOK_HT_MASK
    jmp .lp
.hit:
    mov edx, [r9 + ARENA_MTABLE_OFF + rcx + 12]
    ret
.none:
    mov eax, -1
    ret

; ============================================================================
; Internal: ds_emit(ctx [rdi], tok_id [esi]) -> void (sets ctx->err on overflow)
; ============================================================================
ds_emit:
    cmp qword [rdi + EncCtx.err], 0
    jne .done
    mov rax, [rdi + EncCtx.out_cnt]
    cmp rax, [rdi + EncCtx.max_ids]
    jae .ovf
    mov rcx, [rdi + EncCtx.out_ids]
    mov [rcx + rax*4], esi
    inc rax
    mov [rdi + EncCtx.out_cnt], rax
.done:
    ret
.ovf:
    mov qword [rdi + EncCtx.err], TOK_ERR_OVERFLOW
    ret

; ============================================================================
; Internal: ds_heap_push(ctx [rdi], heap_cnt_ptr [rsi], key [rdx], right [ecx], sz [r8d])
; Min-heap on u64 key = (rank << 32) | left.
; ============================================================================
ds_heap_push:
    mov rax, [rsi]
    cmp rax, [rdi + EncCtx.w_heap_cap]
    jae .ovf
    mov r10, [rdi + EncCtx.w_heap]
    mov r9, rax                     ; idx
    shl r8, 32
    mov ecx, ecx
    or r8, rcx                      ; val = (size << 32) | right
.up:
    test r9, r9
    jz .put
    lea r11, [r9 - 1]
    shr r11, 1                      ; parent
    shl r11, 4
    cmp [r10 + r11], rdx
    jbe .put
    mov rax, [r10 + r11]
    mov rcx, [r10 + r11 + 8]
    shl r9, 4
    mov [r10 + r9], rax
    mov [r10 + r9 + 8], rcx
    shr r11, 4
    mov r9, r11
    jmp .up
.put:
    shl r9, 4
    mov [r10 + r9], rdx
    mov [r10 + r9 + 8], r8
    inc qword [rsi]
    ret
.ovf:
    mov qword [rdi + EncCtx.err], TOK_ERR_OVERFLOW
    ret

; ============================================================================
; Internal: ds_heap_pop(ctx [rdi], heap_cnt_ptr [rsi]) -> rax=key, rdx=val(sz<<32|right)
; ============================================================================
ds_heap_pop:
    push rbx
    push r12
    mov r10, [rdi + EncCtx.w_heap]
    mov rbx, [r10]                  ; top key
    mov r12, [r10 + 8]              ; top val
    mov r8, [rsi]
    dec r8
    mov [rsi], r8
    mov rax, r8
    shl rax, 4
    mov rdx, [r10 + rax]            ; last key
    mov rcx, [r10 + rax + 8]        ; last val
    xor r9d, r9d                    ; idx
.down:
    lea r11, [r9*2 + 1]             ; left child
    cmp r11, r8
    jae .put
    lea rax, [r11 + 1]              ; right child
    cmp rax, r8
    jae .cmp
    shl rax, 4
    mov rdi, r11
    shl rdi, 4
    mov rax, [r10 + rax]
    cmp rax, [r10 + rdi]
    jae .cmp
    inc r11
.cmp:
    mov rdi, r11
    shl rdi, 4
    cmp [r10 + rdi], rdx
    jae .put
    mov rax, [r10 + rdi]
    mov rsi, [r10 + rdi + 8]
    shl r9, 4
    mov [r10 + r9], rax
    mov [r10 + r9 + 8], rsi
    mov r9, r11
    jmp .down
.put:
    shl r9, 4
    mov [r10 + r9], rdx
    mov [r10 + r9 + 8], rcx
    mov rax, rbx
    mov rdx, r12
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: ds_bpe_add(ctx [rdi], heap_cnt_ptr [rsi], left [edx], right [ecx])
; ============================================================================
ds_bpe_add:
    cmp edx, -1
    je .ret
    cmp ecx, -1
    je .ret
    push rbx
    push r12
    push r13
    push r14
    mov rbx, rdi
    mov r12, rsi
    mov r13d, edx                   ; left
    mov r14d, ecx                   ; right

    mov r8, [rbx + EncCtx.w_sid]
    mov edi, [r8 + r13*4]
    mov esi, [r8 + r14*4]
    call ds_lookup_merge
    cmp eax, -1
    je .done

    mov edx, eax
    shl rdx, 32
    or rdx, r13                     ; key = (rank << 32) | left
    mov r9, [rbx + EncCtx.w_sn]
    mov r8d, [r9 + r13*4]
    add r8d, [r9 + r14*4]           ; combined size
    mov rdi, rbx
    mov rsi, r12
    mov ecx, r14d
    call ds_heap_push
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
.ret:
    ret

; ============================================================================
; Internal: ds_bpe_word(ctx [rdi], m [rsi])
; Runs byte-level BPE over m bytes in ctx->w_wb and emits merged token IDs.
; ============================================================================
ds_bpe_word:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24
    ; [rsp+0] = heap_cnt
    ; [rsp+8] = m
    mov rbx, rdi                    ; ctx
    mov [rsp + 8], rsi
    test rsi, rsi
    jz .done

    mov r12, [rbx + EncCtx.w_sid]
    mov r13, [rbx + EncCtx.w_sn]
    mov r14, [rbx + EncCtx.w_sprev]
    mov r15, [rbx + EncCtx.w_snext]
    mov r8, [rbx + EncCtx.w_wb]
    lea r9, [byte_ids]
    xor ecx, ecx
.init:
    movzx eax, byte [r8 + rcx]
    mov eax, [r9 + rax*4]
    mov [r12 + rcx*4], eax
    mov dword [r13 + rcx*4], 1
    lea eax, [ecx - 1]
    mov [r14 + rcx*4], eax
    lea eax, [ecx + 1]
    cmp rax, rsi
    jb .nx
    mov eax, -1
.nx:
    mov [r15 + rcx*4], eax
    inc rcx
    cmp rcx, rsi
    jb .init

    ; Fast path: single-byte word needs no merges
    cmp rsi, 1
    je .emit

    mov qword [rsp + 0], 0
    mov r14, 1                      ; i = 1 .. m-1
.seed:
    cmp r14, [rsp + 8]
    jae .run
    mov rdi, rbx
    lea rsi, [rsp + 0]
    lea edx, [r14d - 1]
    mov ecx, r14d
    call ds_bpe_add
    inc r14
    jmp .seed

.run:
    cmp qword [rsp + 0], 0
    je .emit
    cmp qword [rbx + EncCtx.err], 0
    jne .done
    mov rdi, rbx
    lea rsi, [rsp + 0]
    call ds_heap_pop                ; rax=key, rdx=(sz<<32|right)
    mov r14d, eax                   ; left
    mov r15d, edx                   ; right
    shr rdx, 32                     ; saved size

    mov eax, [r13 + r14*4]
    test eax, eax
    jz .run
    mov ecx, [r13 + r15*4]
    test ecx, ecx
    jz .run
    add eax, ecx
    cmp eax, edx
    jne .run

    ; Merge right into left
    mov [r13 + r14*4], eax
    mov dword [r13 + r15*4], 0
    mov edi, [r12 + r14*4]
    mov esi, [r12 + r15*4]
    call ds_lookup_merge            ; edx = merged_id
    mov [r12 + r14*4], edx

    mov r8, [rbx + EncCtx.w_sprev]
    mov r9, [rbx + EncCtx.w_snext]
    mov eax, [r9 + r15*4]           ; right.next
    mov [r9 + r14*4], eax
    cmp eax, -1
    je .no_nn
    mov [r8 + rax*4], r14d
.no_nn:
    mov rdi, rbx
    lea rsi, [rsp + 0]
    mov edx, [r8 + r14*4]           ; left.prev
    mov ecx, r14d
    call ds_bpe_add

    mov r9, [rbx + EncCtx.w_snext]
    mov rdi, rbx
    lea rsi, [rsp + 0]
    mov edx, r14d
    mov ecx, [r9 + r14*4]           ; left.next
    call ds_bpe_add
    jmp .run

.emit:
    mov r15, [rbx + EncCtx.w_snext]
    xor r14d, r14d
.em:
    mov rdi, rbx
    mov esi, [r12 + r14*4]
    call ds_emit
    mov r14d, [r15 + r14*4]
    cmp r14d, -1
    jne .em

.done:
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; Internal: ds_word_out(ctx [rdi], start_cp [rsi], end_cp [rdx])
; Encodes codepoints [start_cp..end_cp) to UTF-8 in w_wb and runs BPE.
; ============================================================================
ds_word_out:
    cmp rsi, rdx
    jae .ret
    push rbx
    mov rbx, rdi
    mov r8, [rbx + EncCtx.w_cp]
    mov r10, [rbx + EncCtx.w_wb]
    xor r9d, r9d                    ; m
.enc:
    cmp rsi, rdx
    jae .enc_done
    mov eax, [r8 + rsi*4]
    inc rsi
    cmp eax, 0x80
    jae .e2
    mov [r10 + r9], al
    inc r9
    jmp .enc
.e2:
    cmp eax, 0x800
    jae .e3
    mov ecx, eax
    shr ecx, 6
    or ecx, 0xC0
    mov [r10 + r9], cl
    and eax, 0x3F
    or eax, 0x80
    mov [r10 + r9 + 1], al
    add r9, 2
    jmp .enc
.e3:
    cmp eax, 0x10000
    jae .e4
    mov ecx, eax
    shr ecx, 12
    or ecx, 0xE0
    mov [r10 + r9], cl
    mov ecx, eax
    shr ecx, 6
    and ecx, 0x3F
    or ecx, 0x80
    mov [r10 + r9 + 1], cl
    and eax, 0x3F
    or eax, 0x80
    mov [r10 + r9 + 2], al
    add r9, 3
    jmp .enc
.e4:
    mov ecx, eax
    shr ecx, 18
    or ecx, 0xF0
    mov [r10 + r9], cl
    mov ecx, eax
    shr ecx, 12
    and ecx, 0x3F
    or ecx, 0x80
    mov [r10 + r9 + 1], cl
    mov ecx, eax
    shr ecx, 6
    and ecx, 0x3F
    or ecx, 0x80
    mov [r10 + r9 + 2], cl
    and eax, 0x3F
    or eax, 0x80
    mov [r10 + r9 + 3], al
    add r9, 4
    jmp .enc
.enc_done:
    mov rdi, rbx
    mov rsi, r9
    call ds_bpe_word
    pop rbx
.ret:
    ret

; ============================================================================
; Internal: ds_is_ascii_ps(cp [eax]) -> edx (1 if ASCII punct/sym, else 0)
; Matches [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]
; ============================================================================
ds_is_ascii_ps:
    xor edx, edx
    cmp eax, 0x21
    jb .no
    cmp eax, 0x2F
    jbe .yes
    cmp eax, 0x3A
    jb .no
    cmp eax, 0x40
    jbe .yes
    cmp eax, 0x5B
    jb .no
    cmp eax, 0x60
    jbe .yes
    cmp eax, 0x7B
    jb .no
    cmp eax, 0x7E
    ja .no
.yes:
    mov edx, 1
.no:
    ret

; ============================================================================
; Internal: ds_is_ascii_alpha(cp [eax]) -> edx (1 if [A-Za-z], else 0)
; ============================================================================
ds_is_ascii_alpha:
    xor edx, edx
    lea ecx, [eax - 'A']
    cmp ecx, 25
    jbe .yes
    lea ecx, [eax - 'a']
    cmp ecx, 25
    ja .no
.yes:
    mov edx, 1
.no:
    ret

; ============================================================================
; Internal: ds_is_cjk_kana(cp [eax]) -> edx (1 if U+4E00..9FA5|3040..30FF)
; ============================================================================
ds_is_cjk_kana:
    xor edx, edx
    lea ecx, [eax - 0x4E00]
    cmp ecx, (0x9FA5 - 0x4E00)
    jbe .yes
    lea ecx, [eax - 0x3040]
    cmp ecx, (0x30FF - 0x3040)
    ja .no
.yes:
    mov edx, 1
.no:
    ret

; ============================================================================
; Internal: ds_split_step3(ctx [rdi], start [rsi], end [rdx])
; DeepSeek-V4.1 Regex 3 Isolated split:
;   [ascii_ps][A-Za-z]+
;   | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
;   |  ?[\p{P}\p{S}]+[\r\n]*
;   | \s*[\r\n]+ | \s+(?!\S) | \s+
; ============================================================================
ds_split_step3:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    mov rbx, rdi                    ; ctx
    mov r12, rsi                    ; pos
    mov r13, rdx                    ; end
    mov r14, [rbx + EncCtx.w_cp]
    mov r15, [rbx + EncCtx.w_cls]
    mov rbp, -1                     ; gap_start (-1 = none)

.lp:
    cmp r12, r13
    jae .tail
    mov eax, [r14 + r12*4]          ; cp
    movzx r8d, byte [r15 + r12]     ; cl

    ; Alt 1: [ascii_ps][A-Za-z]+
    call ds_is_ascii_ps
    test edx, edx
    jz .alt2
    lea r9, [r12 + 1]
    cmp r9, r13
    jae .alt2
    mov eax, [r14 + r9*4]
    call ds_is_ascii_alpha
    test edx, edx
    jz .alt2
    inc r9
.a1_lp:
    cmp r9, r13
    jae .matched
    mov eax, [r14 + r9*4]
    call ds_is_ascii_alpha
    test edx, edx
    jz .matched
    inc r9
    jmp .a1_lp

.alt2:
    ; Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    mov eax, [r14 + r12*4]
    test r8b, UC_LM
    jnz .a2_go1
    cmp eax, 10
    je .alt3
    cmp eax, 13
    je .alt3
    test r8b, UC_LPS
    jnz .alt3
    lea r9, [r12 + 1]
    cmp r9, r13
    jae .alt3
    test byte [r15 + r9], UC_LM
    jz .alt3
    inc r9
    jmp .a2_lp
.a2_go1:
    lea r9, [r12 + 1]
.a2_lp:
    cmp r9, r13
    jae .matched
    test byte [r15 + r9], UC_LM
    jz .matched
    inc r9
    jmp .a2_lp

.alt3:
    ; Alt 3:  ?[\p{P}\p{S}]+[\r\n]*
    test r8b, UC_PS
    jnz .a3_go1
    cmp eax, 0x20
    jne .alt4
    lea r9, [r12 + 1]
    cmp r9, r13
    jae .alt4
    test byte [r15 + r9], UC_PS
    jz .alt4
    inc r9
    jmp .a3_ps
.a3_go1:
    lea r9, [r12 + 1]
.a3_ps:
    cmp r9, r13
    jae .a3_rn
    test byte [r15 + r9], UC_PS
    jz .a3_rn
    inc r9
    jmp .a3_ps
.a3_rn:
    cmp r9, r13
    jae .matched
    mov ecx, [r14 + r9*4]
    cmp ecx, 10
    je .a3_rni
    cmp ecx, 13
    jne .matched
.a3_rni:
    inc r9
    jmp .a3_rn

.alt4:
    ; Alt 4/5/6: \s*[\r\n]+ | \s+(?!\S) | \s+
    test r8b, UC_W
    jz .unmatched
    mov r9, r12
    mov r10, -1                     ; last_rn
.a4_lp:
    cmp r9, r13
    jae .a4_done
    test byte [r15 + r9], UC_W
    jz .a4_done
    mov ecx, [r14 + r9*4]
    cmp ecx, 10
    je .a4_set_rn
    cmp ecx, 13
    jne .a4_nx
.a4_set_rn:
    lea r10, [r9 + 1]
.a4_nx:
    inc r9
    jmp .a4_lp
.a4_done:
    cmp r10, -1
    je .a5
    mov r9, r10
    jmp .matched
.a5:
    cmp r9, r13
    je .matched                     ; trailing whitespace run
    lea rcx, [r12 + 1]
    cmp r9, rcx
    jbe .matched                    ; single whitespace char -> Alt 6
    dec r9                          ; multi-whitespace before \S -> Alt 5 leaves last ws
    jmp .matched

.unmatched:
    cmp rbp, -1
    jne .u_nx
    mov rbp, r12
.u_nx:
    inc r12
    jmp .lp

.matched:
    mov [rsp], r9
    ; Flush any preceding unmatched gap
    cmp rbp, -1
    je .emit_m
    mov rdi, rbx
    mov rsi, rbp
    mov rdx, r12
    call ds_word_out
    mov rbp, -1
.emit_m:
    mov rdi, rbx
    mov rsi, r12
    mov rdx, [rsp]
    call ds_word_out
    mov r12, [rsp]
    jmp .lp

.tail:
    cmp rbp, -1
    je .done
    mov rdi, rbx
    mov rsi, rbp
    mov rdx, r13
    call ds_word_out

.done:
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: ds_split_step2(ctx [rdi], start [rsi], end [rdx])
; Split(Isolated) [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+, feeding Step 3.
; ============================================================================
ds_split_step2:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    sub rsp, 16
    mov rbx, rdi                    ; ctx
    mov r12, rsi                    ; pos
    mov r13, rdx                    ; end
    mov r14, [rbx + EncCtx.w_cp]
    mov rbp, -1                     ; gap_start

.lp:
    cmp r12, r13
    jae .tail
    mov eax, [r14 + r12*4]
    call ds_is_cjk_kana
    test edx, edx
    jz .non_cjk

    ; Flush non-CJK gap through Step 3
    cmp rbp, -1
    je .cjk_run
    mov rdi, rbx
    mov rsi, rbp
    mov rdx, r12
    call ds_split_step3
    mov rbp, -1

.cjk_run:
    lea r8, [r12 + 1]
.cjk_lp:
    cmp r8, r13
    jae .cjk_emit
    mov eax, [r14 + r8*4]
    call ds_is_cjk_kana
    test edx, edx
    jz .cjk_emit
    inc r8
    jmp .cjk_lp
.cjk_emit:
    mov [rsp], r8
    mov rdi, rbx
    mov rsi, r12
    mov rdx, r8
    call ds_split_step3
    mov r12, [rsp]
    jmp .lp

.non_cjk:
    cmp rbp, -1
    jne .nx
    mov rbp, r12
.nx:
    inc r12
    jmp .lp

.tail:
    cmp rbp, -1
    je .done
    mov rdi, rbx
    mov rsi, rbp
    mov rdx, r13
    call ds_split_step3
.done:
    add rsp, 16
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: ds_encode_frag(ctx [rdi], bytes [rsi], len [rdx])
; Decodes UTF-8 into ctx->w_cp / w_cls, runs Step 1 (\p{N}{1,3}) -> Step 2 -> 3.
; ============================================================================
ds_encode_frag:
    test rdx, rdx
    jz .ret_empty
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    mov rbx, rdi                    ; ctx
    mov r12, rsi                    ; bytes
    mov r13, rdx                    ; len
    xor r14d, r14d                  ; byte offset
    xor r15d, r15d                  ; cp count

.d_lp:
    cmp r14, r13
    jae .d_end
    movzx eax, byte [r12 + r14]
    cmp eax, 0x80
    jb .d1
    test al, 0x40
    jz .d_bad
    test al, 0x20
    jz .d2
    test al, 0x10
    jz .d3
    test al, 0x08
    jz .d4
    jmp .d_bad
.d1:
    inc r14
    jmp .d_st
.d2:
    lea rcx, [r14 + 1]
    cmp rcx, r13
    jae .d_bad
    movzx ecx, byte [r12 + r14 + 1]
    mov edx, ecx
    and edx, 0xC0
    cmp edx, 0x80
    jne .d_bad
    and eax, 0x1F
    shl eax, 6
    and ecx, 0x3F
    or eax, ecx
    cmp eax, 0x80
    jb .d_bad
    add r14, 2
    jmp .d_st
.d3:
    lea rcx, [r14 + 2]
    cmp rcx, r13
    jae .d_bad
    movzx ecx, byte [r12 + r14 + 1]
    movzx edx, byte [r12 + r14 + 2]
    mov r8d, ecx
    and r8d, 0xC0
    cmp r8d, 0x80
    jne .d_bad
    mov r8d, edx
    and r8d, 0xC0
    cmp r8d, 0x80
    jne .d_bad
    and eax, 0x0F
    shl eax, 12
    and ecx, 0x3F
    shl ecx, 6
    or eax, ecx
    and edx, 0x3F
    or eax, edx
    cmp eax, 0x800
    jb .d_bad
    add r14, 3
    jmp .d_st
.d4:
    lea rcx, [r14 + 3]
    cmp rcx, r13
    jae .d_bad
    movzx ecx, byte [r12 + r14 + 1]
    mov r8d, ecx
    and r8d, 0xC0
    cmp r8d, 0x80
    jne .d_bad
    movzx edx, byte [r12 + r14 + 2]
    mov r8d, edx
    and r8d, 0xC0
    cmp r8d, 0x80
    jne .d_bad
    movzx r9d, byte [r12 + r14 + 3]
    mov r8d, r9d
    and r8d, 0xC0
    cmp r8d, 0x80
    jne .d_bad
    and eax, 0x07
    shl eax, 18
    and ecx, 0x3F
    shl ecx, 12
    or eax, ecx
    and edx, 0x3F
    shl edx, 6
    or eax, edx
    and r9d, 0x3F
    or eax, r9d
    cmp eax, 0x10000
    jb .d_bad
    cmp eax, 0x10FFFF
    ja .d_bad
    add r14, 4
    jmp .d_st
.d_bad:
    mov eax, 0xFFFD
    inc r14
.d_st:
    mov r8, [rbx + EncCtx.w_cp]
    mov [r8 + r15*4], eax
    call ds_ucls_of
    mov r9, [rbx + EncCtx.w_cls]
    mov [r9 + r15], al
    inc r15
    jmp .d_lp

.d_end:
    mov r8, [rbx + EncCtx.w_cp]
    mov r9, [rbx + EncCtx.w_cls]
    mov dword [r8 + r15*4], CP_OOR
    mov byte [r9 + r15], 0

    ; Step 1: Split(Isolated) \p{N}{1,3}
    xor r12d, r12d                  ; pos = 0
    mov rbp, -1                     ; gap_start = -1
.s1_lp:
    cmp r12, r15
    jae .s1_tail
    mov r9, [rbx + EncCtx.w_cls]
    test byte [r9 + r12], UC_N
    jz .s1_non_n

    ; Flush non-number gap through Step 2
    cmp rbp, -1
    je .s1_num
    mov rdi, rbx
    mov rsi, rbp
    mov rdx, r12
    call ds_split_step2
    mov rbp, -1

.s1_num:
    mov r9, [rbx + EncCtx.w_cls]
    lea r14, [r12 + 1]
    lea rcx, [r12 + 3]
    cmp rcx, r15
    jbe .s1_nlp
    mov rcx, r15
.s1_nlp:
    cmp r14, rcx
    jae .s1_nemit
    test byte [r9 + r14], UC_N
    jz .s1_nemit
    inc r14
    jmp .s1_nlp
.s1_nemit:
    mov rdi, rbx
    mov rsi, r12
    mov rdx, r14
    call ds_word_out
    mov r12, r14
    jmp .s1_lp

.s1_non_n:
    cmp rbp, -1
    jne .s1_nx
    mov rbp, r12
.s1_nx:
    inc r12
    jmp .s1_lp

.s1_tail:
    cmp rbp, -1
    je .done
    mov rdi, rbx
    mov rsi, rbp
    mov rdx, r15
    call ds_split_step2

.done:
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.ret_empty:
    ret

; ============================================================================
; i64 dsv41_tok_encode(const char *text [rdi], u64 len [rsi],
;                      u32 *out_ids [rdx], u64 max_ids [rcx])
; Encodes len bytes of UTF-8 text into out_ids[0..max_ids-1].
; Returns token count (>= 0) on success, or negative TOK_ERR_*.
; ============================================================================
dsv41_tok_encode:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, EncCtx_size + 40
    ; [rsp+0..127] = EncCtx
    ; [rsp+128]    = best_id
    ; [rsp+136]    = best_len
    ; [rsp+144]    = trie scan j
    ; [rsp+152]    = trie cur node
    cmp dword [tok_inited], 0
    je .err_param
    test rsi, rsi
    jz .ret_zero
    test rdi, rdi
    jz .err_param
    test rdx, rdx
    jz .err_param

    mov r12, rdi                    ; text
    mov r13, rsi                    ; len
    mov rbx, rsp                    ; EncCtx*
    mov [rbx + EncCtx.out_ids], rdx
    mov [rbx + EncCtx.max_ids], rcx
    mov qword [rbx + EncCtx.out_cnt], 0
    mov qword [rbx + EncCtx.err], 0

    ; Size work mmap from len: WB = 3*len + 16
    lea r15, [r13*2 + r13 + 16]
    xor eax, eax                    ; running offset
    mov [rbx + EncCtx.w_cp], rax
    lea rcx, [r13*4 + 4 + 15]
    and rcx, -16
    add rax, rcx

    mov [rbx + EncCtx.w_cls], rax
    lea rcx, [r13 + 1 + 15]
    and rcx, -16
    add rax, rcx

    mov [rbx + EncCtx.w_wb], rax
    lea rcx, [r15 + 15]
    and rcx, -16
    add rax, rcx

    mov [rbx + EncCtx.w_sid], rax
    lea rcx, [r15*4 + 15]
    and rcx, -16
    add rax, rcx

    mov [rbx + EncCtx.w_sn], rax
    add rax, rcx

    mov [rbx + EncCtx.w_sprev], rax
    add rax, rcx

    mov [rbx + EncCtx.w_snext], rax
    add rax, rcx

    mov [rbx + EncCtx.w_heap], rax
    imul rcx, r15, 48
    add rcx, 15
    and rcx, -16
    add rax, rcx

    lea rcx, [r15*2 + r15]
    mov [rbx + EncCtx.w_heap_cap], rcx

    add rax, 4095
    and rax, -4096
    mov [rbx + EncCtx.w_map_len], rax

    xor edi, edi
    mov rsi, rax
    mov edx, TOK_PROT_READ | TOK_PROT_WRITE
    mov r10d, TOK_MAP_PRIVATE | TOK_MAP_ANONYMOUS | TOK_MAP_NORESERVE
    mov r8, -1
    xor r9d, r9d
    mov eax, TOK_SYS_mmap
    syscall
    cmp rax, -4095
    jae .err_mmap

    mov [rbx + EncCtx.w_map], rax
    add [rbx + EncCtx.w_cp], rax
    add [rbx + EncCtx.w_cls], rax
    add [rbx + EncCtx.w_wb], rax
    add [rbx + EncCtx.w_sid], rax
    add [rbx + EncCtx.w_sn], rax
    add [rbx + EncCtx.w_sprev], rax
    add [rbx + EncCtx.w_snext], rax
    add [rbx + EncCtx.w_heap], rax

    ; Leftmost-longest added-token partition
    xor r14d, r14d                  ; i
    xor r15d, r15d                  ; frag_start
.scan:
    cmp r14, r13
    jae .tail
    movzx eax, byte [r12 + r14]
    lea r9, [added_first]
    cmp byte [r9 + rax], 0
    je .adv

    ; Walk trie from root starting at text[r14]
    mov qword [rsp + 128], -1       ; best_id
    mov qword [rsp + 136], 0        ; best_len
    mov qword [rsp + 144], r14      ; j = i
    mov dword [rsp + 152], 0        ; cur node = 0
.trie_lp:
    mov r9, [rsp + 144]
    cmp r9, r13
    jae .trie_done
    mov edi, [rsp + 152]
    movzx esi, byte [r12 + r9]
    call tok_trie_step
    test eax, eax
    js .trie_done
    mov [rsp + 152], eax
    mov r9, [rsp + 144]
    inc r9
    mov [rsp + 144], r9
    mov r10, [tok_arena]
    mov r8d, eax
    mov eax, [r10 + ARENA_TRIE_TOK_OFF + r8*4]
    cmp eax, -1
    je .trie_lp
    mov [rsp + 128], rax
    mov rax, r9
    sub rax, r14
    mov [rsp + 136], rax
    jmp .trie_lp

.trie_done:
    mov rax, [rsp + 136]
    test rax, rax
    jz .adv

    ; Emit preceding raw fragment [r15..r14)
    mov rdx, r14
    sub rdx, r15
    jz .emit_sp
    mov rdi, rbx
    lea rsi, [r12 + r15]
    call ds_encode_frag
.emit_sp:
    mov rdi, rbx
    mov esi, [rsp + 128]
    call ds_emit
    add r14, [rsp + 136]
    mov r15, r14
    jmp .scan

.adv:
    inc r14
    jmp .scan

.tail:
    mov rdx, r13
    sub rdx, r15
    jz .finish
    mov rdi, rbx
    lea rsi, [r12 + r15]
    call ds_encode_frag

.finish:
    mov r14, [rbx + EncCtx.out_cnt]
    mov r15, [rbx + EncCtx.err]
    mov rdi, [rbx + EncCtx.w_map]
    mov rsi, [rbx + EncCtx.w_map_len]
    mov eax, TOK_SYS_munmap
    syscall
    mov rax, r14
    test r15, r15
    cmovnz rax, r15
    jmp .ret

.ret_zero:
    xor eax, eax
    jmp .ret
.err_mmap:
    mov rax, TOK_ERR_MMAP
    jmp .ret
.err_param:
    mov rax, TOK_ERR_PARAM
.ret:
    add rsp, EncCtx_size + 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; i64 dsv41_tok_decode(u32 id [edi], char *out_buf [rsi], u64 max_len [rdx])
; Decodes token id to raw UTF-8 bytes. Added tokens emit verbatim UTF-8;
; regular BPE tokens unmap GPT-2 ByteLevel Unicode back to raw bytes.
; If out_buf == NULL, returns required byte length. If len < max_len, writes
; a trailing NUL byte (not included in returned count). Returns -2 if
; max_len < decoded length, or -1 if id is invalid.
; ============================================================================
dsv41_tok_decode:
    push rbx
    push r12
    push r13
    push r14
    sub rsp, 520                    ; 512 B decode scratch + alignment
    cmp dword [tok_inited], 0
    je .bad
    mov edi, edi
    cmp edi, [tok_vocab_sz]
    jae .bad

    mov rbx, [tok_arena]
    mov r12, [rbx + ARENA_VSTR_PTR_OFF + rdi*8]
    test r12, r12
    jz .bad
    mov r13d, [rbx + ARENA_VSTR_LEN_OFF + rdi*4]
    mov r14, rsi                    ; out_buf
    mov r8, rdx                     ; max_len

    ; Added tokens decode verbatim without GPT-2 byte unmapping
    cmp byte [rbx + ARENA_IS_ADDED_OFF + rdi], 0
    je .dec_bpe

    mov rax, r13
    test r14, r14
    jz .ret
    cmp r13, r8
    ja .trunc_added
    mov rdi, r14
    mov rsi, r12
    mov rcx, r13
    rep movsb
    cmp r13, r8
    jae .ret_added
    mov byte [r14 + r13], 0
.ret_added:
    mov rax, r13
    jmp .ret
.trunc_added:
    mov rdi, r14
    mov rsi, r12
    mov rcx, r8
    rep movsb
    mov rax, TOK_ERR_OVERFLOW
    jmp .ret

.dec_bpe:
    lea r9, [r12 + r13]             ; src end
    mov rsi, r12                    ; src cur
    lea rdi, [rsp]                  ; scratch dst
    lea r10, [rsp + 512]            ; scratch end
.blp:
    cmp rsi, r9
    jae .bpe_copy
    cmp rdi, r10
    jae .bad
    movzx eax, byte [rsi]
    inc rsi
    cmp eax, 0x80
    jb .got_cp
    cmp eax, 0xC0
    jb .raw_b
    cmp eax, 0xE0
    jae .raw_b
    cmp rsi, r9
    jae .raw_b
    movzx edx, byte [rsi]
    inc rsi
    and eax, 0x1F
    shl eax, 6
    and edx, 0x3F
    or eax, edx
.got_cp:
    cmp eax, 512
    jae .blp
    lea r11, [rev_bytes]
    mov al, [r11 + rax]
    stosb
    jmp .blp
.raw_b:
    stosb
    jmp .blp

.bpe_copy:
    lea rsi, [rsp]
    mov r13, rdi
    sub r13, rsi                    ; decoded byte len
    mov rax, r13
    test r14, r14
    jz .ret
    cmp r13, r8
    ja .trunc_bpe
    mov rdi, r14
    mov rcx, r13
    rep movsb
    cmp r13, r8
    jae .ret_bpe
    mov byte [r14 + r13], 0
.ret_bpe:
    mov rax, r13
    jmp .ret
.trunc_bpe:
    mov rdi, r14
    mov rcx, r8
    rep movsb
    mov rax, TOK_ERR_OVERFLOW
    jmp .ret

.bad:
    mov rax, TOK_ERR_OPEN
.ret:
    add rsp, 520
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Read-only strings & Unicode class RLE table (L=1, M=2, N=4, P=8, S=16, W=32)
; ============================================================================
section .rodata

s_fn_tok:           db "tokenizer.json", 0
s_k_added_tokens:   db "added_tokens"
s_k_model:          db "model"
s_k_vocab:          db "vocab"
s_k_merges:         db "merges"
s_k_id:             db "id"
s_k_content:        db "content"

s_sp_bos:           db "<", 0xEF, 0xBD, 0x9C, "begin", 0xE2, 0x96, 0x81, "of", 0xE2, 0x96, 0x81, "sentence", 0xEF, 0xBD, 0x9C, ">"
s_sp_bos_len        equ $ - s_sp_bos
s_sp_eos:           db "<", 0xEF, 0xBD, 0x9C, "end", 0xE2, 0x96, 0x81, "of", 0xE2, 0x96, 0x81, "sentence", 0xEF, 0xBD, 0x9C, ">"
s_sp_eos_len        equ $ - s_sp_eos
s_sp_pad:           db "<", 0xEF, 0xBD, 0x9C, 0xE2, 0x96, 0x81, "pad", 0xE2, 0x96, 0x81, 0xEF, 0xBD, 0x9C, ">"
s_sp_pad_len        equ $ - s_sp_pad
s_sp_system:        db "<", 0xEF, 0xBD, 0x9C, "System", 0xEF, 0xBD, 0x9C, ">"
s_sp_system_len     equ $ - s_sp_system
s_sp_user:          db "<", 0xEF, 0xBD, 0x9C, "User", 0xEF, 0xBD, 0x9C, ">"
s_sp_user_len       equ $ - s_sp_user
s_sp_asst:          db "<", 0xEF, 0xBD, 0x9C, "Assistant", 0xEF, 0xBD, 0x9C, ">"
s_sp_asst_len       equ $ - s_sp_asst
s_sp_eot:           db "<|EOT|>"
s_sp_eot_len        equ $ - s_sp_eot
s_sp_think:         db "<think>"
s_sp_think_len      equ $ - s_sp_think
s_sp_think_end:     db "</think>"
s_sp_think_end_len  equ $ - s_sp_think_end

align 4
ds_ucls_ascii:
    db 0,0,0,0,0,0,0,0,0,32,32,32,32,32,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
    db 32,8,8,8,16,8,8,8,8,8,8,16,8,8,8,8,4,4,4,4,4,4,4,4,4,4,8,8,16,16,16,8
    db 8,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,8,8,8,16,8
    db 16,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,8,16,8,16,0
align 4
ds_ucls_start:
    dd 0x80,0x85,0x86,0xA0,0xA1,0xA2,0xA7,0xA8,0xAA,0xAB,0xAC,0xAD
    dd 0xAE,0xB2,0xB4,0xB5,0xB6,0xB8,0xB9,0xBA,0xBB,0xBC,0xBF,0xC0
    dd 0xD7,0xD8,0xF7,0xF8,0x2C2,0x2C6,0x2D2,0x2E0,0x2E5,0x2EC,0x2ED,0x2EE
    dd 0x2EF,0x300,0x370,0x375,0x376,0x378,0x37A,0x37E,0x37F,0x380,0x384,0x386
    dd 0x387,0x388,0x38B,0x38C,0x38D,0x38E,0x3A2,0x3A3,0x3F6,0x3F7,0x482,0x483
    dd 0x48A,0x530,0x531,0x557,0x559,0x55A,0x560,0x589,0x58B,0x58D,0x590,0x591
    dd 0x5BE,0x5BF,0x5C0,0x5C1,0x5C3,0x5C4,0x5C6,0x5C7,0x5C8,0x5D0,0x5EB,0x5EF
    dd 0x5F3,0x5F5,0x606,0x609,0x60B,0x60C,0x60E,0x610,0x61B,0x61C,0x61D,0x620
    dd 0x64B,0x660,0x66A,0x66E,0x670,0x671,0x6D4,0x6D5,0x6D6,0x6DD,0x6DE,0x6DF
    dd 0x6E5,0x6E7,0x6E9,0x6EA,0x6EE,0x6F0,0x6FA,0x6FD,0x6FF,0x700,0x70E,0x710
    dd 0x711,0x712,0x730,0x74B,0x74D,0x7A6,0x7B1,0x7B2,0x7C0,0x7CA,0x7EB,0x7F4
    dd 0x7F6,0x7F7,0x7FA,0x7FB,0x7FD,0x7FE,0x800,0x816,0x81A,0x81B,0x824,0x825
    dd 0x828,0x829,0x82E,0x830,0x83F,0x840,0x859,0x85C,0x85E,0x85F,0x860,0x86B
    dd 0x870,0x888,0x889,0x88F,0x897,0x8A0,0x8CA,0x8E2,0x8E3,0x904,0x93A,0x93D
    dd 0x93E,0x950,0x951,0x958,0x962,0x964,0x966,0x970,0x971,0x981,0x984,0x985
    dd 0x98D,0x98F,0x991,0x993,0x9A9,0x9AA,0x9B1,0x9B2,0x9B3,0x9B6,0x9BA,0x9BC
    dd 0x9BD,0x9BE,0x9C5,0x9C7,0x9C9,0x9CB,0x9CE,0x9CF,0x9D7,0x9D8,0x9DC,0x9DE
    dd 0x9DF,0x9E2,0x9E4,0x9E6,0x9F0,0x9F2,0x9F4,0x9FA,0x9FC,0x9FD,0x9FE,0x9FF
    dd 0xA01,0xA04,0xA05,0xA0B,0xA0F,0xA11,0xA13,0xA29,0xA2A,0xA31,0xA32,0xA34
    dd 0xA35,0xA37,0xA38,0xA3A,0xA3C,0xA3D,0xA3E,0xA43,0xA47,0xA49,0xA4B,0xA4E
    dd 0xA51,0xA52,0xA59,0xA5D,0xA5E,0xA5F,0xA66,0xA70,0xA72,0xA75,0xA76,0xA77
    dd 0xA81,0xA84,0xA85,0xA8E,0xA8F,0xA92,0xA93,0xAA9,0xAAA,0xAB1,0xAB2,0xAB4
    dd 0xAB5,0xABA,0xABC,0xABD,0xABE,0xAC6,0xAC7,0xACA,0xACB,0xACE,0xAD0,0xAD1
    dd 0xAE0,0xAE2,0xAE4,0xAE6,0xAF0,0xAF1,0xAF2,0xAF9,0xAFA,0xB00,0xB01,0xB04
    dd 0xB05,0xB0D,0xB0F,0xB11,0xB13,0xB29,0xB2A,0xB31,0xB32,0xB34,0xB35,0xB3A
    dd 0xB3C,0xB3D,0xB3E,0xB45,0xB47,0xB49,0xB4B,0xB4E,0xB55,0xB58,0xB5C,0xB5E
    dd 0xB5F,0xB62,0xB64,0xB66,0xB70,0xB71,0xB72,0xB78,0xB82,0xB83,0xB84,0xB85
    dd 0xB8B,0xB8E,0xB91,0xB92,0xB96,0xB99,0xB9B,0xB9C,0xB9D,0xB9E,0xBA0,0xBA3
    dd 0xBA5,0xBA8,0xBAB,0xBAE,0xBBA,0xBBE,0xBC3,0xBC6,0xBC9,0xBCA,0xBCE,0xBD0
    dd 0xBD1,0xBD7,0xBD8,0xBE6,0xBF3,0xBFB,0xC00,0xC05,0xC0D,0xC0E,0xC11,0xC12
    dd 0xC29,0xC2A,0xC3A,0xC3C,0xC3D,0xC3E,0xC45,0xC46,0xC49,0xC4A,0xC4E,0xC55
    dd 0xC57,0xC58,0xC5B,0xC5D,0xC5E,0xC60,0xC62,0xC64,0xC66,0xC70,0xC77,0xC78
    dd 0xC7F,0xC80,0xC81,0xC84,0xC85,0xC8D,0xC8E,0xC91,0xC92,0xCA9,0xCAA,0xCB4
    dd 0xCB5,0xCBA,0xCBC,0xCBD,0xCBE,0xCC5,0xCC6,0xCC9,0xCCA,0xCCE,0xCD5,0xCD7
    dd 0xCDD,0xCDF,0xCE0,0xCE2,0xCE4,0xCE6,0xCF0,0xCF1,0xCF3,0xCF4,0xD00,0xD04
    dd 0xD0D,0xD0E,0xD11,0xD12,0xD3B,0xD3D,0xD3E,0xD45,0xD46,0xD49,0xD4A,0xD4E
    dd 0xD4F,0xD50,0xD54,0xD57,0xD58,0xD5F,0xD62,0xD64,0xD66,0xD79,0xD7A,0xD80
    dd 0xD81,0xD84,0xD85,0xD97,0xD9A,0xDB2,0xDB3,0xDBC,0xDBD,0xDBE,0xDC0,0xDC7
    dd 0xDCA,0xDCB,0xDCF,0xDD5,0xDD6,0xDD7,0xDD8,0xDE0,0xDE6,0xDF0,0xDF2,0xDF4
    dd 0xDF5,0xE01,0xE31,0xE32,0xE34,0xE3B,0xE3F,0xE40,0xE47,0xE4F,0xE50,0xE5A
    dd 0xE5C,0xE81,0xE83,0xE84,0xE85,0xE86,0xE8B,0xE8C,0xEA4,0xEA5,0xEA6,0xEA7
    dd 0xEB1,0xEB2,0xEB4,0xEBD,0xEBE,0xEC0,0xEC5,0xEC6,0xEC7,0xEC8,0xECF,0xED0
    dd 0xEDA,0xEDC,0xEE0,0xF00,0xF01,0xF04,0xF13,0xF14,0xF15,0xF18,0xF1A,0xF20
    dd 0xF34,0xF35,0xF36,0xF37,0xF38,0xF39,0xF3A,0xF3E,0xF40,0xF48,0xF49,0xF6D
    dd 0xF71,0xF85,0xF86,0xF88,0xF8D,0xF98,0xF99,0xFBD,0xFBE,0xFC6,0xFC7,0xFCD
    dd 0xFCE,0xFD0,0xFD5,0xFD9,0xFDB,0x1000,0x102B,0x103F,0x1040,0x104A,0x1050,0x1056
    dd 0x105A,0x105E,0x1061,0x1062,0x1065,0x1067,0x106E,0x1071,0x1075,0x1082,0x108E,0x108F
    dd 0x1090,0x109A,0x109E,0x10A0,0x10C6,0x10C7,0x10C8,0x10CD,0x10CE,0x10D0,0x10FB,0x10FC
    dd 0x1249,0x124A,0x124E,0x1250,0x1257,0x1258,0x1259,0x125A,0x125E,0x1260,0x1289,0x128A
    dd 0x128E,0x1290,0x12B1,0x12B2,0x12B6,0x12B8,0x12BF,0x12C0,0x12C1,0x12C2,0x12C6,0x12C8
    dd 0x12D7,0x12D8,0x1311,0x1312,0x1316,0x1318,0x135B,0x135D,0x1360,0x1369,0x137D,0x1380
    dd 0x1390,0x139A,0x13A0,0x13F6,0x13F8,0x13FE,0x1400,0x1401,0x166D,0x166E,0x166F,0x1680
    dd 0x1681,0x169B,0x169D,0x16A0,0x16EB,0x16EE,0x16F1,0x16F9,0x1700,0x1712,0x1716,0x171F
    dd 0x1732,0x1735,0x1737,0x1740,0x1752,0x1754,0x1760,0x176D,0x176E,0x1771,0x1772,0x1774
    dd 0x1780,0x17B4,0x17D4,0x17D7,0x17D8,0x17DB,0x17DC,0x17DD,0x17DE,0x17E0,0x17EA,0x17F0
    dd 0x17FA,0x1800,0x180B,0x180E,0x180F,0x1810,0x181A,0x1820,0x1879,0x1880,0x1885,0x1887
    dd 0x18A9,0x18AA,0x18AB,0x18B0,0x18F6,0x1900,0x191F,0x1920,0x192C,0x1930,0x193C,0x1940
    dd 0x1941,0x1944,0x1946,0x1950,0x196E,0x1970,0x1975,0x1980,0x19AC,0x19B0,0x19CA,0x19D0
    dd 0x19DB,0x19DE,0x1A00,0x1A17,0x1A1C,0x1A1E,0x1A20,0x1A55,0x1A5F,0x1A60,0x1A7D,0x1A7F
    dd 0x1A80,0x1A8A,0x1A90,0x1A9A,0x1AA0,0x1AA7,0x1AA8,0x1AAE,0x1AB0,0x1ACF,0x1B00,0x1B05
    dd 0x1B34,0x1B45,0x1B4D,0x1B4E,0x1B50,0x1B5A,0x1B61,0x1B6B,0x1B74,0x1B7D,0x1B80,0x1B83
    dd 0x1BA1,0x1BAE,0x1BB0,0x1BBA,0x1BE6,0x1BF4,0x1BFC,0x1C00,0x1C24,0x1C38,0x1C3B,0x1C40
    dd 0x1C4A,0x1C4D,0x1C50,0x1C5A,0x1C7E,0x1C80,0x1C8B,0x1C90,0x1CBB,0x1CBD,0x1CC0,0x1CC8
    dd 0x1CD0,0x1CD3,0x1CD4,0x1CE9,0x1CED,0x1CEE,0x1CF4,0x1CF5,0x1CF7,0x1CFA,0x1CFB,0x1D00
    dd 0x1DC0,0x1E00,0x1F16,0x1F18,0x1F1E,0x1F20,0x1F46,0x1F48,0x1F4E,0x1F50,0x1F58,0x1F59
    dd 0x1F5A,0x1F5B,0x1F5C,0x1F5D,0x1F5E,0x1F5F,0x1F7E,0x1F80,0x1FB5,0x1FB6,0x1FBD,0x1FBE
    dd 0x1FBF,0x1FC2,0x1FC5,0x1FC6,0x1FCD,0x1FD0,0x1FD4,0x1FD6,0x1FDC,0x1FDD,0x1FE0,0x1FED
    dd 0x1FF0,0x1FF2,0x1FF5,0x1FF6,0x1FFD,0x1FFF,0x2000,0x200B,0x2010,0x2028,0x202A,0x202F
    dd 0x2030,0x2044,0x2045,0x2052,0x2053,0x205F,0x2060,0x2070,0x2071,0x2072,0x2074,0x207A
    dd 0x207D,0x207F,0x2080,0x208A,0x208D,0x208F,0x2090,0x209D,0x20A0,0x20C1,0x20D0,0x20F1
    dd 0x2100,0x2102,0x2103,0x2107,0x2108,0x210A,0x2114,0x2115,0x2116,0x2119,0x211E,0x2124
    dd 0x2125,0x2126,0x2127,0x2128,0x2129,0x212A,0x212E,0x212F,0x213A,0x213C,0x2140,0x2145
    dd 0x214A,0x214E,0x214F,0x2150,0x2183,0x2185,0x218A,0x218C,0x2190,0x2308,0x230C,0x2329
    dd 0x232B,0x242A,0x2440,0x244B,0x2460,0x249C,0x24EA,0x2500,0x2768,0x2776,0x2794,0x27C5
    dd 0x27C7,0x27E6,0x27F0,0x2983,0x2999,0x29D8,0x29DC,0x29FC,0x29FE,0x2B74,0x2B76,0x2B96
    dd 0x2B97,0x2C00,0x2CE5,0x2CEB,0x2CEF,0x2CF2,0x2CF4,0x2CF9,0x2CFD,0x2CFE,0x2D00,0x2D26
    dd 0x2D27,0x2D28,0x2D2D,0x2D2E,0x2D30,0x2D68,0x2D6F,0x2D70,0x2D71,0x2D7F,0x2D80,0x2D97
    dd 0x2DA0,0x2DA7,0x2DA8,0x2DAF,0x2DB0,0x2DB7,0x2DB8,0x2DBF,0x2DC0,0x2DC7,0x2DC8,0x2DCF
    dd 0x2DD0,0x2DD7,0x2DD8,0x2DDF,0x2DE0,0x2E00,0x2E2F,0x2E30,0x2E50,0x2E52,0x2E5E,0x2E80
    dd 0x2E9A,0x2E9B,0x2EF4,0x2F00,0x2FD6,0x2FF0,0x3000,0x3001,0x3004,0x3005,0x3007,0x3008
    dd 0x3012,0x3014,0x3020,0x3021,0x302A,0x3030,0x3031,0x3036,0x3038,0x303B,0x303D,0x303E
    dd 0x3040,0x3041,0x3097,0x3099,0x309B,0x309D,0x30A0,0x30A1,0x30FB,0x30FC,0x3100,0x3105
    dd 0x3130,0x3131,0x318F,0x3190,0x3192,0x3196,0x31A0,0x31C0,0x31E6,0x31EF,0x31F0,0x3200
    dd 0x321F,0x3220,0x322A,0x3248,0x3250,0x3251,0x3260,0x3280,0x328A,0x32B1,0x32C0,0x3400
    dd 0x4DC0,0x4E00,0xA48D,0xA490,0xA4C7,0xA4D0,0xA4FE,0xA500,0xA60D,0xA610,0xA620,0xA62A
    dd 0xA62C,0xA640,0xA66F,0xA673,0xA674,0xA67E,0xA67F,0xA69E,0xA6A0,0xA6E6,0xA6F0,0xA6F2
    dd 0xA6F8,0xA700,0xA717,0xA720,0xA722,0xA789,0xA78B,0xA7CE,0xA7D0,0xA7D2,0xA7D3,0xA7D4
    dd 0xA7D5,0xA7DD,0xA7F2,0xA802,0xA803,0xA806,0xA807,0xA80B,0xA80C,0xA823,0xA828,0xA82C
    dd 0xA82D,0xA830,0xA836,0xA83A,0xA840,0xA874,0xA878,0xA880,0xA882,0xA8B4,0xA8C6,0xA8CE
    dd 0xA8D0,0xA8DA,0xA8E0,0xA8F2,0xA8F8,0xA8FB,0xA8FC,0xA8FD,0xA8FF,0xA900,0xA90A,0xA926
    dd 0xA92E,0xA930,0xA947,0xA954,0xA95F,0xA960,0xA97D,0xA980,0xA984,0xA9B3,0xA9C1,0xA9CE
    dd 0xA9CF,0xA9D0,0xA9DA,0xA9DE,0xA9E0,0xA9E5,0xA9E6,0xA9F0,0xA9FA,0xA9FF,0xAA00,0xAA29
    dd 0xAA37,0xAA40,0xAA43,0xAA44,0xAA4C,0xAA4E,0xAA50,0xAA5A,0xAA5C,0xAA60,0xAA77,0xAA7A
    dd 0xAA7B,0xAA7E,0xAAB0,0xAAB1,0xAAB2,0xAAB5,0xAAB7,0xAAB9,0xAABE,0xAAC0,0xAAC1,0xAAC2
    dd 0xAAC3,0xAADB,0xAADE,0xAAE0,0xAAEB,0xAAF0,0xAAF2,0xAAF5,0xAAF7,0xAB01,0xAB07,0xAB09
    dd 0xAB0F,0xAB11,0xAB17,0xAB20,0xAB27,0xAB28,0xAB2F,0xAB30,0xAB5B,0xAB5C,0xAB6A,0xAB6C
    dd 0xAB70,0xABE3,0xABEB,0xABEC,0xABEE,0xABF0,0xABFA,0xAC00,0xD7A4,0xD7B0,0xD7C7,0xD7CB
    dd 0xD7FC,0xF900,0xFA6E,0xFA70,0xFADA,0xFB00,0xFB07,0xFB13,0xFB18,0xFB1D,0xFB1E,0xFB1F
    dd 0xFB29,0xFB2A,0xFB37,0xFB38,0xFB3D,0xFB3E,0xFB3F,0xFB40,0xFB42,0xFB43,0xFB45,0xFB46
    dd 0xFBB2,0xFBC3,0xFBD3,0xFD3E,0xFD40,0xFD50,0xFD90,0xFD92,0xFDC8,0xFDCF,0xFDD0,0xFDF0
    dd 0xFDFC,0xFE00,0xFE10,0xFE1A,0xFE20,0xFE30,0xFE53,0xFE54,0xFE62,0xFE63,0xFE64,0xFE67
    dd 0xFE68,0xFE69,0xFE6A,0xFE6C,0xFE70,0xFE75,0xFE76,0xFEFD,0xFF01,0xFF04,0xFF05,0xFF0B
    dd 0xFF0C,0xFF10,0xFF1A,0xFF1C,0xFF1F,0xFF21,0xFF3B,0xFF3E,0xFF3F,0xFF40,0xFF41,0xFF5B
    dd 0xFF5C,0xFF5D,0xFF5E,0xFF5F,0xFF66,0xFFBF,0xFFC2,0xFFC8,0xFFCA,0xFFD0,0xFFD2,0xFFD8
    dd 0xFFDA,0xFFDD,0xFFE0,0xFFE7,0xFFE8,0xFFEF,0xFFFC,0xFFFE,0x10000,0x1000C,0x1000D,0x10027
    dd 0x10028,0x1003B,0x1003C,0x1003E,0x1003F,0x1004E,0x10050,0x1005E,0x10080,0x100FB,0x10100,0x10103
    dd 0x10107,0x10134,0x10137,0x10140,0x10179,0x1018A,0x1018C,0x1018F,0x10190,0x1019D,0x101A0,0x101A1
    dd 0x101D0,0x101FD,0x101FE,0x10280,0x1029D,0x102A0,0x102D1,0x102E0,0x102E1,0x102FC,0x10300,0x10320
    dd 0x10324,0x1032D,0x10341,0x10342,0x1034A,0x1034B,0x10350,0x10376,0x1037B,0x10380,0x1039E,0x1039F
    dd 0x103A0,0x103C4,0x103C8,0x103D0,0x103D1,0x103D6,0x10400,0x1049E,0x104A0,0x104AA,0x104B0,0x104D4
    dd 0x104D8,0x104FC,0x10500,0x10528,0x10530,0x10564,0x1056F,0x10570,0x1057B,0x1057C,0x1058B,0x1058C
    dd 0x10593,0x10594,0x10596,0x10597,0x105A2,0x105A3,0x105B2,0x105B3,0x105BA,0x105BB,0x105BD,0x105C0
    dd 0x105F4,0x10600,0x10737,0x10740,0x10756,0x10760,0x10768,0x10780,0x10786,0x10787,0x107B1,0x107B2
    dd 0x107BB,0x10800,0x10806,0x10808,0x10809,0x1080A,0x10836,0x10837,0x10839,0x1083C,0x1083D,0x1083F
    dd 0x10856,0x10857,0x10858,0x10860,0x10877,0x10879,0x10880,0x1089F,0x108A7,0x108B0,0x108E0,0x108F3
    dd 0x108F4,0x108F6,0x108FB,0x10900,0x10916,0x1091C,0x1091F,0x10920,0x1093A,0x1093F,0x10940,0x10980
    dd 0x109B8,0x109BC,0x109BE,0x109C0,0x109D0,0x109D2,0x10A00,0x10A01,0x10A04,0x10A05,0x10A07,0x10A0C
    dd 0x10A10,0x10A14,0x10A15,0x10A18,0x10A19,0x10A36,0x10A38,0x10A3B,0x10A3F,0x10A40,0x10A49,0x10A50
    dd 0x10A59,0x10A60,0x10A7D,0x10A7F,0x10A80,0x10A9D,0x10AA0,0x10AC0,0x10AC8,0x10AC9,0x10AE5,0x10AE7
    dd 0x10AEB,0x10AF0,0x10AF7,0x10B00,0x10B36,0x10B39,0x10B40,0x10B56,0x10B58,0x10B60,0x10B73,0x10B78
    dd 0x10B80,0x10B92,0x10B99,0x10B9D,0x10BA9,0x10BB0,0x10C00,0x10C49,0x10C80,0x10CB3,0x10CC0,0x10CF3
    dd 0x10CFA,0x10D00,0x10D24,0x10D28,0x10D30,0x10D3A,0x10D40,0x10D4A,0x10D66,0x10D69,0x10D6E,0x10D6F
    dd 0x10D86,0x10D8E,0x10D90,0x10E60,0x10E7F,0x10E80,0x10EAA,0x10EAB,0x10EAD,0x10EAE,0x10EB0,0x10EB2
    dd 0x10EC2,0x10EC5,0x10EFC,0x10F00,0x10F1D,0x10F27,0x10F28,0x10F30,0x10F46,0x10F51,0x10F55,0x10F5A
    dd 0x10F70,0x10F82,0x10F86,0x10F8A,0x10FB0,0x10FC5,0x10FCC,0x10FE0,0x10FF7,0x11000,0x11003,0x11038
    dd 0x11047,0x1104E,0x11052,0x11070,0x11071,0x11073,0x11075,0x11076,0x1107F,0x11083,0x110B0,0x110BB
    dd 0x110BD,0x110BE,0x110C2,0x110C3,0x110D0,0x110E9,0x110F0,0x110FA,0x11100,0x11103,0x11127,0x11135
    dd 0x11136,0x11140,0x11144,0x11145,0x11147,0x11148,0x11150,0x11173,0x11174,0x11176,0x11177,0x11180
    dd 0x11183,0x111B3,0x111C1,0x111C5,0x111C9,0x111CD,0x111CE,0x111D0,0x111DA,0x111DB,0x111DC,0x111DD
    dd 0x111E0,0x111E1,0x111F5,0x11200,0x11212,0x11213,0x1122C,0x11238,0x1123E,0x1123F,0x11241,0x11242
    dd 0x11280,0x11287,0x11288,0x11289,0x1128A,0x1128E,0x1128F,0x1129E,0x1129F,0x112A9,0x112AA,0x112B0
    dd 0x112DF,0x112EB,0x112F0,0x112FA,0x11300,0x11304,0x11305,0x1130D,0x1130F,0x11311,0x11313,0x11329
    dd 0x1132A,0x11331,0x11332,0x11334,0x11335,0x1133A,0x1133B,0x1133D,0x1133E,0x11345,0x11347,0x11349
    dd 0x1134B,0x1134E,0x11350,0x11351,0x11357,0x11358,0x1135D,0x11362,0x11364,0x11366,0x1136D,0x11370
    dd 0x11375,0x11380,0x1138A,0x1138B,0x1138C,0x1138E,0x1138F,0x11390,0x113B6,0x113B7,0x113B8,0x113C1
    dd 0x113C2,0x113C3,0x113C5,0x113C6,0x113C7,0x113CB,0x113CC,0x113D1,0x113D2,0x113D3,0x113D4,0x113D6
    dd 0x113D7,0x113D9,0x113E1,0x113E3,0x11400,0x11435,0x11447,0x1144B,0x11450,0x1145A,0x1145C,0x1145D
    dd 0x1145E,0x1145F,0x11462,0x11480,0x114B0,0x114C4,0x114C6,0x114C7,0x114C8,0x114D0,0x114DA,0x11580
    dd 0x115AF,0x115B6,0x115B8,0x115C1,0x115D8,0x115DC,0x115DE,0x11600,0x11630,0x11641,0x11644,0x11645
    dd 0x11650,0x1165A,0x11660,0x1166D,0x11680,0x116AB,0x116B8,0x116B9,0x116BA,0x116C0,0x116CA,0x116D0
    dd 0x116E4,0x11700,0x1171B,0x1171D,0x1172C,0x11730,0x1173C,0x1173F,0x11740,0x11747,0x11800,0x1182C
    dd 0x1183B,0x1183C,0x118A0,0x118E0,0x118F3,0x118FF,0x11907,0x11909,0x1190A,0x1190C,0x11914,0x11915
    dd 0x11917,0x11918,0x11930,0x11936,0x11937,0x11939,0x1193B,0x1193F,0x11940,0x11941,0x11942,0x11944
    dd 0x11947,0x11950,0x1195A,0x119A0,0x119A8,0x119AA,0x119D1,0x119D8,0x119DA,0x119E1,0x119E2,0x119E3
    dd 0x119E4,0x119E5,0x11A00,0x11A01,0x11A0B,0x11A33,0x11A3A,0x11A3B,0x11A3F,0x11A47,0x11A48,0x11A50
    dd 0x11A51,0x11A5C,0x11A8A,0x11A9A,0x11A9D,0x11A9E,0x11AA3,0x11AB0,0x11AF9,0x11B00,0x11B0A,0x11BC0
    dd 0x11BE1,0x11BE2,0x11BF0,0x11BFA,0x11C00,0x11C09,0x11C0A,0x11C2F,0x11C37,0x11C38,0x11C40,0x11C41
    dd 0x11C46,0x11C50,0x11C6D,0x11C70,0x11C72,0x11C90,0x11C92,0x11CA8,0x11CA9,0x11CB7,0x11D00,0x11D07
    dd 0x11D08,0x11D0A,0x11D0B,0x11D31,0x11D37,0x11D3A,0x11D3B,0x11D3C,0x11D3E,0x11D3F,0x11D46,0x11D47
    dd 0x11D48,0x11D50,0x11D5A,0x11D60,0x11D66,0x11D67,0x11D69,0x11D6A,0x11D8A,0x11D8F,0x11D90,0x11D92
    dd 0x11D93,0x11D98,0x11D99,0x11DA0,0x11DAA,0x11EE0,0x11EF3,0x11EF7,0x11EF9,0x11F00,0x11F02,0x11F03
    dd 0x11F04,0x11F11,0x11F12,0x11F34,0x11F3B,0x11F3E,0x11F43,0x11F50,0x11F5A,0x11F5B,0x11FB0,0x11FB1
    dd 0x11FC0,0x11FD5,0x11FF2,0x11FFF,0x12000,0x1239A,0x12400,0x1246F,0x12470,0x12475,0x12480,0x12544
    dd 0x12F90,0x12FF1,0x12FF3,0x13000,0x13430,0x13440,0x13441,0x13447,0x13456,0x13460,0x143FB,0x14400
    dd 0x14647,0x16100,0x1611E,0x16130,0x1613A,0x16800,0x16A39,0x16A40,0x16A5F,0x16A60,0x16A6A,0x16A6E
    dd 0x16A70,0x16ABF,0x16AC0,0x16ACA,0x16AD0,0x16AEE,0x16AF0,0x16AF5,0x16AF6,0x16B00,0x16B30,0x16B37
    dd 0x16B3C,0x16B40,0x16B44,0x16B45,0x16B46,0x16B50,0x16B5A,0x16B5B,0x16B62,0x16B63,0x16B78,0x16B7D
    dd 0x16B90,0x16D40,0x16D6D,0x16D70,0x16D7A,0x16E40,0x16E80,0x16E97,0x16E9B,0x16F00,0x16F4B,0x16F4F
    dd 0x16F50,0x16F51,0x16F88,0x16F8F,0x16F93,0x16FA0,0x16FE0,0x16FE2,0x16FE3,0x16FE4,0x16FE5,0x16FF0
    dd 0x16FF2,0x17000,0x187F8,0x18800,0x18CD6,0x18CFF,0x18D09,0x1AFF0,0x1AFF4,0x1AFF5,0x1AFFC,0x1AFFD
    dd 0x1AFFF,0x1B000,0x1B123,0x1B132,0x1B133,0x1B150,0x1B153,0x1B155,0x1B156,0x1B164,0x1B168,0x1B170
    dd 0x1B2FC,0x1BC00,0x1BC6B,0x1BC70,0x1BC7D,0x1BC80,0x1BC89,0x1BC90,0x1BC9A,0x1BC9C,0x1BC9D,0x1BC9F
    dd 0x1BCA0,0x1CC00,0x1CCF0,0x1CCFA,0x1CD00,0x1CEB4,0x1CF00,0x1CF2E,0x1CF30,0x1CF47,0x1CF50,0x1CFC4
    dd 0x1D000,0x1D0F6,0x1D100,0x1D127,0x1D129,0x1D165,0x1D16A,0x1D16D,0x1D173,0x1D17B,0x1D183,0x1D185
    dd 0x1D18C,0x1D1AA,0x1D1AE,0x1D1EB,0x1D200,0x1D242,0x1D245,0x1D246,0x1D2C0,0x1D2D4,0x1D2E0,0x1D2F4
    dd 0x1D300,0x1D357,0x1D360,0x1D379,0x1D400,0x1D455,0x1D456,0x1D49D,0x1D49E,0x1D4A0,0x1D4A2,0x1D4A3
    dd 0x1D4A5,0x1D4A7,0x1D4A9,0x1D4AD,0x1D4AE,0x1D4BA,0x1D4BB,0x1D4BC,0x1D4BD,0x1D4C4,0x1D4C5,0x1D506
    dd 0x1D507,0x1D50B,0x1D50D,0x1D515,0x1D516,0x1D51D,0x1D51E,0x1D53A,0x1D53B,0x1D53F,0x1D540,0x1D545
    dd 0x1D546,0x1D547,0x1D54A,0x1D551,0x1D552,0x1D6A6,0x1D6A8,0x1D6C1,0x1D6C2,0x1D6DB,0x1D6DC,0x1D6FB
    dd 0x1D6FC,0x1D715,0x1D716,0x1D735,0x1D736,0x1D74F,0x1D750,0x1D76F,0x1D770,0x1D789,0x1D78A,0x1D7A9
    dd 0x1D7AA,0x1D7C3,0x1D7C4,0x1D7CC,0x1D7CE,0x1D800,0x1DA00,0x1DA37,0x1DA3B,0x1DA6D,0x1DA75,0x1DA76
    dd 0x1DA84,0x1DA85,0x1DA87,0x1DA8C,0x1DA9B,0x1DAA0,0x1DAA1,0x1DAB0,0x1DF00,0x1DF1F,0x1DF25,0x1DF2B
    dd 0x1E000,0x1E007,0x1E008,0x1E019,0x1E01B,0x1E022,0x1E023,0x1E025,0x1E026,0x1E02B,0x1E030,0x1E06E
    dd 0x1E08F,0x1E090,0x1E100,0x1E12D,0x1E130,0x1E137,0x1E13E,0x1E140,0x1E14A,0x1E14E,0x1E14F,0x1E150
    dd 0x1E290,0x1E2AE,0x1E2AF,0x1E2C0,0x1E2EC,0x1E2F0,0x1E2FA,0x1E2FF,0x1E300,0x1E4D0,0x1E4EC,0x1E4F0
    dd 0x1E4FA,0x1E5D0,0x1E5EE,0x1E5F0,0x1E5F1,0x1E5FB,0x1E5FF,0x1E600,0x1E7E0,0x1E7E7,0x1E7E8,0x1E7EC
    dd 0x1E7ED,0x1E7EF,0x1E7F0,0x1E7FF,0x1E800,0x1E8C5,0x1E8C7,0x1E8D0,0x1E8D7,0x1E900,0x1E944,0x1E94B
    dd 0x1E94C,0x1E950,0x1E95A,0x1E95E,0x1E960,0x1EC71,0x1ECAC,0x1ECAD,0x1ECB0,0x1ECB1,0x1ECB5,0x1ED01
    dd 0x1ED2E,0x1ED2F,0x1ED3E,0x1EE00,0x1EE04,0x1EE05,0x1EE20,0x1EE21,0x1EE23,0x1EE24,0x1EE25,0x1EE27
    dd 0x1EE28,0x1EE29,0x1EE33,0x1EE34,0x1EE38,0x1EE39,0x1EE3A,0x1EE3B,0x1EE3C,0x1EE42,0x1EE43,0x1EE47
    dd 0x1EE48,0x1EE49,0x1EE4A,0x1EE4B,0x1EE4C,0x1EE4D,0x1EE50,0x1EE51,0x1EE53,0x1EE54,0x1EE55,0x1EE57
    dd 0x1EE58,0x1EE59,0x1EE5A,0x1EE5B,0x1EE5C,0x1EE5D,0x1EE5E,0x1EE5F,0x1EE60,0x1EE61,0x1EE63,0x1EE64
    dd 0x1EE65,0x1EE67,0x1EE6B,0x1EE6C,0x1EE73,0x1EE74,0x1EE78,0x1EE79,0x1EE7D,0x1EE7E,0x1EE7F,0x1EE80
    dd 0x1EE8A,0x1EE8B,0x1EE9C,0x1EEA1,0x1EEA4,0x1EEA5,0x1EEAA,0x1EEAB,0x1EEBC,0x1EEF0,0x1EEF2,0x1F000
    dd 0x1F02C,0x1F030,0x1F094,0x1F0A0,0x1F0AF,0x1F0B1,0x1F0C0,0x1F0C1,0x1F0D0,0x1F0D1,0x1F0F6,0x1F100
    dd 0x1F10D,0x1F1AE,0x1F1E6,0x1F203,0x1F210,0x1F23C,0x1F240,0x1F249,0x1F250,0x1F252,0x1F260,0x1F266
    dd 0x1F300,0x1F6D8,0x1F6DC,0x1F6ED,0x1F6F0,0x1F6FD,0x1F700,0x1F777,0x1F77B,0x1F7DA,0x1F7E0,0x1F7EC
    dd 0x1F7F0,0x1F7F1,0x1F800,0x1F80C,0x1F810,0x1F848,0x1F850,0x1F85A,0x1F860,0x1F888,0x1F890,0x1F8AE
    dd 0x1F8B0,0x1F8BC,0x1F8C0,0x1F8C2,0x1F900,0x1FA54,0x1FA60,0x1FA6E,0x1FA70,0x1FA7D,0x1FA80,0x1FA8A
    dd 0x1FA8F,0x1FAC7,0x1FACE,0x1FADD,0x1FADF,0x1FAEA,0x1FAF0,0x1FAF9,0x1FB00,0x1FB93,0x1FB94,0x1FBF0
    dd 0x1FBFA,0x20000,0x2A6E0,0x2A700,0x2B73A,0x2B740,0x2B81E,0x2B820,0x2CEA2,0x2CEB0,0x2EBE1,0x2EBF0
    dd 0x2EE5E,0x2F800,0x2FA1E,0x30000,0x3134B,0x31350,0x323B0,0xE0100,0xE01F0
ds_ucls_cls:
    db 0,32,0,32,8,16,8,16,1,8,16,0,16,4,16,1,8,16,4,1,8,4,8,1,16,1,16,1,16,1,16,1,16,1,16,1,16,2,1,16,1,0,1,8,1,0,16,1
    db 8,1,0,1,0,1,0,1,16,1,16,2,1,0,1,0,1,8,1,8,0,16,0,2,8,2,8,2,8,2,8,2,0,1,0,1,8,0,16,8,16,8,16,2,8,0,8,1
    db 2,4,8,1,2,1,8,1,2,0,16,2,1,2,16,2,1,4,1,16,1,8,0,1,2,1,2,0,1,2,1,0,4,1,2,1,16,8,1,0,2,16,1,2,1,2,1,2
    db 1,2,0,8,0,1,2,0,8,0,1,0,1,16,1,0,2,1,2,0,2,1,2,1,2,1,2,1,2,8,4,8,1,2,0,1,0,1,0,1,0,1,0,1,0,1,0,2
    db 1,2,0,2,0,2,1,0,2,0,1,0,1,2,0,4,1,16,4,16,1,8,2,0,2,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,2,0,2,0,2,0,2,0
    db 2,0,1,0,1,0,4,2,1,2,8,0,2,0,1,0,1,0,1,0,1,0,1,0,1,0,2,1,2,0,2,0,2,0,1,0,1,2,0,4,8,16,0,1,2,0,2,0
    db 1,0,1,0,1,0,1,0,1,0,1,0,2,1,2,0,2,0,2,0,2,0,1,0,1,2,0,4,16,1,4,0,2,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1
    db 0,1,0,1,0,2,0,2,0,2,0,1,0,2,0,4,16,0,2,1,0,1,0,1,0,1,0,2,1,2,0,2,0,2,0,2,0,1,0,1,0,1,2,0,4,0,8,4
    db 16,1,2,8,1,0,1,0,1,0,1,0,1,0,2,1,2,0,2,0,2,0,2,0,1,0,1,2,0,4,0,1,2,0,2,1,0,1,0,1,2,1,2,0,2,0,2,1
    db 16,0,1,2,4,1,2,0,4,16,1,0,2,0,1,0,1,0,1,0,1,0,1,0,2,0,2,0,2,0,2,0,4,0,2,8,0,1,2,1,2,0,16,1,2,8,4,8
    db 0,1,0,1,0,1,0,1,0,1,0,1,2,1,2,1,0,1,0,1,0,2,0,4,0,1,0,1,16,8,16,8,16,2,16,4,16,2,16,2,16,2,8,2,1,0,1,0
    db 2,8,2,1,2,0,2,0,16,2,16,0,16,8,16,8,0,1,2,1,4,8,1,2,1,2,1,2,1,2,1,2,1,2,1,2,4,2,16,1,0,1,0,1,0,1,8,1
    db 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,2,8,4,0,1,16,0,1,0,1,0,8,1,16,8,1,32
    db 1,8,0,1,8,4,1,0,1,2,0,1,2,8,0,1,2,0,1,0,1,0,2,0,1,2,8,1,8,16,1,2,0,4,0,4,0,8,2,0,2,4,0,1,0,1,2,1
    db 2,1,0,1,0,1,0,2,0,2,0,16,0,8,4,1,0,1,0,1,0,1,0,4,0,16,1,2,0,8,1,2,0,2,0,2,4,0,4,0,8,1,8,0,2,0,2,1
    db 2,1,0,8,4,8,16,2,16,8,2,1,2,1,4,1,2,0,8,1,2,0,8,4,0,1,4,1,8,1,0,1,0,1,8,0,2,8,2,1,2,1,2,1,2,1,0,1
    db 2,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,16,1,16,1,0,1,16,1,0,1,0,16,1,16,0,1,0,1,16,0,32,0,8,32,0,32
    db 8,16,8,16,8,32,0,4,1,0,4,16,8,1,4,16,8,0,1,0,16,0,2,0,16,1,16,1,16,1,16,1,16,1,16,1,16,1,16,1,16,1,16,1,16,1,16,1
    db 16,1,16,4,1,4,16,0,16,8,16,8,16,0,16,0,4,16,4,16,8,4,16,8,16,8,16,8,16,8,16,8,16,0,16,0,16,1,16,1,2,1,0,8,4,8,1,0
    db 1,0,1,0,1,0,1,8,0,2,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,2,8,1,8,16,8,0,16,0,16,0,16,0,16,32,8,16,1,4,8
    db 16,8,16,4,2,8,1,16,4,1,8,16,0,1,0,2,16,1,8,1,8,1,0,1,0,1,0,16,4,16,1,16,0,16,1,16,0,4,16,4,16,4,16,4,16,4,16,1
    db 16,1,0,16,0,1,8,1,8,1,4,1,0,1,2,8,2,8,1,2,1,4,2,8,0,16,1,16,1,16,1,0,1,0,1,0,1,0,1,2,1,2,1,2,1,2,16,2
    db 0,4,16,0,1,8,0,2,1,2,0,8,4,0,2,1,8,1,8,1,2,4,1,2,8,1,2,0,8,1,0,2,1,2,8,0,1,4,0,8,1,2,1,4,1,0,1,2
    db 0,1,2,1,2,0,4,0,8,1,16,1,2,1,2,1,2,1,2,1,2,1,2,1,0,1,8,1,2,8,1,2,0,1,0,1,0,1,0,1,0,1,0,1,16,1,16,0
    db 1,2,8,2,0,4,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,2,1,16,1,0,1,0,1,0,1,0,1,0,1,16,0,1,8,16,1,0,1,0,16,0,1
    db 16,2,8,0,2,8,0,8,16,8,16,0,8,16,8,0,1,0,1,0,8,16,8,16,8,4,8,16,8,1,8,16,8,16,1,8,16,8,16,8,1,0,1,0,1,0,1,0
    db 1,0,16,0,16,0,16,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,8,0,4,0,16,4,16,4,16,0,16,0,16,0,16,2,0,1,0,1,0,2,4,0,1,4
    db 0,1,4,1,4,0,1,2,0,1,0,8,1,0,1,8,4,0,1,0,4,0,1,0,1,0,1,0,1,0,8,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1
    db 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,8,4,1,16,4,1,0,4,0,1,0,1,0,4,1,4,0,8,1,0,8,0,1
    db 0,4,1,4,0,4,1,2,0,2,0,2,1,0,1,0,1,0,2,0,2,4,0,8,0,1,4,8,1,4,0,1,16,1,2,0,4,8,0,1,0,8,1,0,4,1,0,4
    db 1,0,8,0,4,0,1,0,1,0,1,0,4,1,2,0,4,0,4,1,0,2,8,1,0,16,0,4,0,1,0,2,8,0,1,0,1,0,2,1,4,1,0,1,2,4,8,0
    db 1,2,8,0,1,4,0,1,0,2,1,2,8,0,4,2,1,2,1,0,2,1,2,8,0,8,2,0,1,0,4,0,2,1,2,0,4,8,1,2,1,0,1,2,8,1,0,2
    db 1,2,1,8,2,8,2,4,1,8,1,8,0,4,0,1,0,1,2,8,2,1,2,0,1,0,1,0,1,0,1,0,1,8,0,1,2,0,4,0,2,0,1,0,1,0,1,0
    db 1,0,1,0,1,0,2,1,2,0,2,0,2,0,1,0,2,0,1,2,0,2,0,2,0,1,0,1,0,1,0,1,0,1,2,0,2,0,2,0,2,0,2,1,2,1,8,0
    db 8,0,2,0,1,2,1,8,4,8,0,8,2,1,0,1,2,1,8,1,0,4,0,1,2,0,2,8,1,2,0,1,2,8,1,0,4,0,8,0,1,2,1,8,0,4,0,4
    db 0,1,0,2,0,4,8,16,1,0,1,2,8,0,1,4,0,1,0,1,0,1,0,1,0,1,2,0,2,0,2,1,2,1,2,8,0,4,0,1,0,1,2,0,2,1,8,1
    db 2,0,1,2,1,2,1,2,8,2,0,1,2,1,2,8,1,8,0,1,0,8,0,1,8,0,4,0,1,0,1,2,0,2,1,8,0,4,0,8,1,0,2,0,2,0,1,0
    db 1,0,1,2,0,2,0,2,0,2,1,2,0,4,0,1,0,1,0,1,2,0,2,0,2,1,0,4,0,1,2,8,0,2,1,2,1,0,1,2,0,2,8,4,2,0,1,0
    db 4,16,0,8,1,0,4,0,8,0,1,0,1,8,0,1,0,2,1,2,0,1,0,1,0,1,2,4,0,1,0,1,0,4,0,8,1,0,4,0,1,0,2,8,0,1,2,8
    db 16,1,8,16,0,4,0,4,0,1,0,1,0,1,8,4,0,1,4,8,0,1,0,2,1,2,0,2,1,0,1,8,1,2,0,2,0,1,0,1,0,1,0,1,0,1,0,1
    db 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,16,2,8,0,16,4,0,16,0,2,0,2,0,16,0,16,0,16,0,16,2,16,2,0,2,16,2
    db 16,2,16,0,16,2,16,0,4,0,4,0,16,0,4,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0
    db 1,0,1,0,1,0,1,16,1,16,1,16,1,16,1,16,1,16,1,16,1,16,1,16,1,16,1,0,4,16,2,16,2,16,2,16,2,16,8,0,2,0,2,0,1,0,1,0
    db 2,0,2,0,2,0,2,0,2,0,1,0,2,0,1,0,2,1,0,4,0,1,16,0,1,2,0,1,2,4,0,16,0,1,2,4,0,1,2,1,4,0,8,0,1,0,1,0
    db 1,0,1,0,1,0,4,2,0,1,2,1,0,4,0,8,0,4,16,4,16,4,0,4,16,4,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1
    db 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,16,0,16
    db 0,16,0,16,0,16,0,16,0,16,0,4,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0
    db 16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,0,16,4,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,2,0

section .note.GNU-stack noalloc noexec nowrite progbits
