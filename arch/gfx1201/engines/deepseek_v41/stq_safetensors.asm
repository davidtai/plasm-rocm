; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/deepseek_v41/stq_safetensors.asm
; Zero-Libc Safetensors Header Parser & Multi-Shard DeepSeek-V4.1 STQ Indexer.
;
; Scans model-globals, model-trunk-00..39, model-layer-00..39, and engram
; shards directly from disk with zero repacking, skips __pad__.* keys,
; validates pair_major trellis_pm shapes/alignment, catalogs resident trunk and
; suh/svh scales, and builds the 15,360-record WsRecDesc table.
;
; Exports (x86-64 System V ABI, zero libc):
;   st_parse_shard_header(path, file_idx, cb, cb_ctx, out_info) -> i32
;   dsv41_pack_init(idx)
;   dsv41_index_shard(idx, path, file_idx, shard_kind) -> i32
;   dsv41_finalize_pack(idx, out_descs, out_file_idx, out_rec_flags) -> i32
;   dsv41_scan_pack_dir(idx, dir_path, out_descs, out_file_idx, out_rec_flags) -> i32
; ============================================================================

bits 64
default rel

%include "dsv41_consts.inc"

section .text

global st_parse_shard_header
global dsv41_pack_init
global dsv41_index_shard
global dsv41_finalize_pack
global dsv41_scan_pack_dir

; ============================================================================
; Internal: st_read_exact(fd [edi], buf [rsi], len [rdx]) -> i32 (0 ok, <0 err)
; Loops over SYS_read until len bytes are read, retrying on EINTR.
; ============================================================================
st_read_exact:
    push rbx
    push r12
    push r13
    mov ebx, edi
    mov r12, rsi
    mov r13, rdx
.rd_loop:
    test r13, r13
    jz .rd_ok
    mov eax, DSV41_SYS_read
    mov edi, ebx
    mov rsi, r12
    mov rdx, r13
    syscall
    cmp rax, 0
    jg .rd_adv
    je .rd_eof
    cmp rax, -DSV41_EINTR
    je .rd_loop
.rd_eof:
    mov eax, DSV41_ERR_READ
    pop r13
    pop r12
    pop rbx
    ret
.rd_adv:
    add r12, rax
    sub r13, rax
    jmp .rd_loop
.rd_ok:
    xor eax, eax
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: st_streq(s1 [rdi], len1 [rsi], s2 [rdx], len2 [rcx]) -> eax (1/0)
; ============================================================================
st_streq:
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
; Internal: st_startswith(s [rdi], len [rsi], pfx [rdx], pfx_len [rcx]) -> eax
; ============================================================================
st_startswith:
    xor eax, eax
    cmp rsi, rcx
    jb .sw_no
    xor r8d, r8d
.sw_lp:
    cmp r8, rcx
    jae .sw_yes
    mov r9b, [rdi + r8]
    cmp r9b, [rdx + r8]
    jne .sw_no
    inc r8
    jmp .sw_lp
.sw_yes:
    mov eax, 1
.sw_no:
    ret

; ============================================================================
; Internal: json_skip_ws(p [rdi], end [rsi]) -> rax
; ============================================================================
json_skip_ws:
    mov rax, rdi
.ws_lp:
    cmp rax, rsi
    jae .ws_done
    movzx ecx, byte [rax]
    cmp cl, ' '
    je .ws_next
    cmp cl, 9
    je .ws_next
    cmp cl, 10
    je .ws_next
    cmp cl, 13
    je .ws_next
    ret
.ws_next:
    inc rax
    jmp .ws_lp
.ws_done:
    ret

; ============================================================================
; Internal: json_parse_str(p [rdi], end [rsi], out_ptr [rdx], out_len [rcx])
;   -> rax = ptr past closing quote, or 0 on error.
; ============================================================================
json_parse_str:
    cmp rdi, rsi
    jae .jps_err
    cmp byte [rdi], '"'
    jne .jps_err
    inc rdi
    mov [rdx], rdi
    mov r8, rdi
.jps_lp:
    cmp r8, rsi
    jae .jps_err
    movzx eax, byte [r8]
    cmp al, '"'
    je .jps_ok
    cmp al, '\'
    jne .jps_adv
    add r8, 2
    cmp r8, rsi
    ja .jps_err
    jmp .jps_lp
.jps_adv:
    inc r8
    jmp .jps_lp
.jps_ok:
    mov rax, r8
    sub rax, rdi
    mov [rcx], rax
    lea rax, [r8 + 1]
    ret
.jps_err:
    xor eax, eax
    ret

; ============================================================================
; Internal: json_parse_u64(p [rdi], end [rsi], out_val [rdx]) -> rax (0 err)
; ============================================================================
json_parse_u64:
    cmp rdi, rsi
    jae .jpu_err
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 9
    ja .jpu_err
    xor r8d, r8d
.jpu_lp:
    cmp rdi, rsi
    jae .jpu_done
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 9
    ja .jpu_done
    imul r8, r8, 10
    add r8, rax
    inc rdi
    jmp .jpu_lp
.jpu_done:
    mov [rdx], r8
    mov rax, rdi
    ret
.jpu_err:
    xor eax, eax
    ret

; ============================================================================
; Internal: json_skip_value(p [rdi], end [rsi]) -> rax (ptr after value, 0 err)
; Handles strings, nested objects/arrays, numbers, booleans, and null.
; ============================================================================
json_skip_value:
    cmp rdi, rsi
    jae .jsv_err
    movzx eax, byte [rdi]
    cmp al, '"'
    je .jsv_str
    cmp al, '{'
    je .jsv_nest
    cmp al, '['
    je .jsv_nest
    ; Primitive token: scan until delimiter or whitespace
.jsv_prim:
    cmp rdi, rsi
    jae .jsv_ok
    movzx eax, byte [rdi]
    cmp al, ','
    je .jsv_ok
    cmp al, '}'
    je .jsv_ok
    cmp al, ']'
    je .jsv_ok
    cmp al, ' '
    je .jsv_ok
    cmp al, 9
    je .jsv_ok
    cmp al, 10
    je .jsv_ok
    cmp al, 13
    je .jsv_ok
    inc rdi
    jmp .jsv_prim

.jsv_str:
    inc rdi
.jsv_str_lp:
    cmp rdi, rsi
    jae .jsv_err
    movzx eax, byte [rdi]
    cmp al, '"'
    je .jsv_str_end
    cmp al, '\'
    jne .jsv_str_next
    add rdi, 2
    cmp rdi, rsi
    ja .jsv_err
    jmp .jsv_str_lp
.jsv_str_next:
    inc rdi
    jmp .jsv_str_lp
.jsv_str_end:
    inc rdi
.jsv_ok:
    mov rax, rdi
    ret

.jsv_nest:
    xor ecx, ecx                    ; depth = 0
.jsv_nest_lp:
    cmp rdi, rsi
    jae .jsv_err
    movzx eax, byte [rdi]
    cmp al, '"'
    je .jsv_nest_str
    cmp al, '{'
    je .jsv_inc
    cmp al, '['
    je .jsv_inc
    cmp al, '}'
    je .jsv_dec
    cmp al, ']'
    je .jsv_dec
    inc rdi
    jmp .jsv_nest_lp
.jsv_inc:
    inc ecx
    inc rdi
    jmp .jsv_nest_lp
.jsv_dec:
    dec ecx
    inc rdi
    test ecx, ecx
    jnz .jsv_nest_lp
    mov rax, rdi
    ret
.jsv_nest_str:
    inc rdi
.jsv_ns_lp:
    cmp rdi, rsi
    jae .jsv_err
    movzx eax, byte [rdi]
    cmp al, '"'
    je .jsv_ns_done
    cmp al, '\'
    jne .jsv_ns_adv
    add rdi, 2
    cmp rdi, rsi
    ja .jsv_err
    jmp .jsv_ns_lp
.jsv_ns_adv:
    inc rdi
    jmp .jsv_ns_lp
.jsv_ns_done:
    inc rdi
    jmp .jsv_nest_lp
.jsv_err:
    xor eax, eax
    ret

; ============================================================================
; Internal: st_parse_dtype(s [rdi], len [rsi]) -> eax (DSV41_DT_*)
; ============================================================================
st_parse_dtype:
    cmp rsi, 2
    je .dt_len2
    cmp rsi, 3
    je .dt_len3
    cmp rsi, 4
    je .dt_len4
    cmp rsi, 7
    je .dt_len7
    xor eax, eax
    ret
.dt_len2:
    movzx ecx, word [rdi]
    cmp cx, 0x3855                  ; "U8"
    je .ret_u8
    cmp cx, 0x3849                  ; "I8"
    je .ret_i8
    xor eax, eax
    ret
.dt_len3:
    movzx ecx, word [rdi]
    movzx edx, byte [rdi + 2]
    cmp cx, 0x3155                  ; "U1" + '6'
    jne .dt3_u32
    cmp dl, '6'
    je .ret_u16
.dt3_u32:
    cmp cx, 0x3355                  ; "U3" + '2'
    jne .dt3_f16
    cmp dl, '2'
    je .ret_u32
.dt3_f16:
    cmp cx, 0x3146                  ; "F1" + '6'
    jne .dt3_f32
    cmp dl, '6'
    je .ret_f16
.dt3_f32:
    cmp cx, 0x3346                  ; "F3" + '2'
    jne .ret_unk
    cmp dl, '2'
    je .ret_f32
    jmp .ret_unk
.dt_len4:
    cmp dword [rdi], 0x36314642     ; "BF16"
    je .ret_bf16
    jmp .ret_unk
.dt_len7:
    cmp dword [rdi], 0x455F3846     ; "F8_E"
    jne .ret_unk
    movzx ecx, word [rdi + 4]
    movzx edx, byte [rdi + 6]
    cmp cx, 0x4D34                  ; "4M" + '3'
    jne .dt7_e8m0
    cmp dl, '3'
    je .ret_e4m3
.dt7_e8m0:
    cmp cx, 0x4D38                  ; "8M" + '0'
    jne .ret_unk
    cmp dl, '0'
    je .ret_e8m0
.ret_unk:
    xor eax, eax
    ret
.ret_u8:
    mov eax, DSV41_DT_U8
    ret
.ret_i8:
    mov eax, DSV41_DT_I8
    ret
.ret_u16:
    mov eax, DSV41_DT_U16
    ret
.ret_u32:
    mov eax, DSV41_DT_U32
    ret
.ret_f16:
    mov eax, DSV41_DT_F16
    ret
.ret_bf16:
    mov eax, DSV41_DT_BF16
    ret
.ret_f32:
    mov eax, DSV41_DT_F32
    ret
.ret_e4m3:
    mov eax, DSV41_DT_F8_E4M3
    ret
.ret_e8m0:
    mov eax, DSV41_DT_F8_E8M0
    ret

; ============================================================================
; Internal: st_parse_k_x100(s [rdi], len [rsi]) -> eax (k * 100)
; Parses e.g. "3" -> 300, "2.25" -> 225, "1.75" -> 175.
; ============================================================================
st_parse_k_x100:
    xor eax, eax
    xor r8d, r8d                    ; index
    xor ecx, ecx                    ; integer part
.pk_int:
    cmp r8, rsi
    jae .pk_scale
    movzx edx, byte [rdi + r8]
    cmp dl, '.'
    je .pk_frac
    sub edx, '0'
    cmp edx, 9
    ja .pk_done
    imul ecx, ecx, 10
    add ecx, edx
    inc r8
    jmp .pk_int
.pk_scale:
    imul eax, ecx, 100
    ret
.pk_frac:
    imul eax, ecx, 100
    inc r8
    mov r9d, 10
.pk_flp:
    cmp r8, rsi
    jae .pk_done
    test r9d, r9d
    jz .pk_done
    movzx edx, byte [rdi + r8]
    sub edx, '0'
    cmp edx, 9
    ja .pk_done
    imul edx, r9d
    add eax, edx
    cmp r9d, 10
    je .pk_f1
    xor r9d, r9d
    jmp .pk_fnxt
.pk_f1:
    mov r9d, 1
.pk_fnxt:
    inc r8
    jmp .pk_flp
.pk_done:
    ret

; ============================================================================
; Internal: st_parse_metadata(p [rdi], end [rsi], info [rdx]) -> rax
; Parses __metadata__ object. Returns ptr past '}', 0 on JSON error,
; or 1 on invalid tile_order.
; ============================================================================
st_parse_metadata:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx                    ; StShardInfo*

    or dword [r14 + StShardInfo.meta_flags], ST_MF_HAS_META
    cmp r12, r13
    jae .md_err
    cmp byte [r12], '{'
    jne .md_err
    inc r12

.md_lp:
    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .md_err
    cmp byte [r12], '}'
    je .md_done

    ; Parse metadata key
    mov rdi, r12
    mov rsi, r13
    lea rdx, [rsp + 0]              ; mk_ptr
    lea rcx, [rsp + 8]              ; mk_len
    call json_parse_str
    test rax, rax
    jz .md_err
    mov r12, rax

    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .md_err
    cmp byte [r12], ':'
    jne .md_err
    inc r12

    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .md_err

    ; Metadata values are strings (skip non-string cleanly if any)
    cmp byte [r12], '"'
    jne .md_skip_val
    mov rdi, r12
    mov rsi, r13
    lea rdx, [rsp + 16]             ; mv_ptr
    lea rcx, [rsp + 24]             ; mv_len
    call json_parse_str
    test rax, rax
    jz .md_err
    mov r12, rax

    ; Check "tile_order"
    mov rdi, [rsp + 0]
    mov rsi, [rsp + 8]
    lea rdx, [str_tile_order]
    mov ecx, 10
    call st_streq
    test eax, eax
    jnz .md_tile_order

    ; Check "format"
    mov rdi, [rsp + 0]
    mov rsi, [rsp + 8]
    lea rdx, [str_format]
    mov ecx, 6
    call st_streq
    test eax, eax
    jnz .md_format

    ; Check "codebook"
    mov rdi, [rsp + 0]
    mov rsi, [rsp + 8]
    lea rdx, [str_codebook]
    mov ecx, 8
    call st_streq
    test eax, eax
    jnz .md_codebook

    ; Check "k"
    mov rdi, [rsp + 0]
    mov rsi, [rsp + 8]
    lea rdx, [str_k]
    mov ecx, 1
    call st_streq
    test eax, eax
    jnz .md_k

    ; Check "window"
    mov rdi, [rsp + 0]
    mov rsi, [rsp + 8]
    lea rdx, [str_window]
    mov ecx, 6
    call st_streq
    test eax, eax
    jnz .md_window
    jmp .md_sep

.md_tile_order:
    mov rdi, [rsp + 16]
    mov rsi, [rsp + 24]
    lea rdx, [str_pair_major]
    mov ecx, 10
    call st_streq
    test eax, eax
    jz .md_bad_order
    mov dword [r14 + StShardInfo.tile_order], DSV41_TILE_PAIR_MAJOR
    or dword [r14 + StShardInfo.meta_flags], ST_MF_TILE_PAIR_MAJOR
    jmp .md_sep
.md_bad_order:
    mov eax, 1
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.md_format:
    mov rdi, [rsp + 16]
    mov rsi, [rsp + 24]
    lea rdx, [str_stq]
    mov ecx, 3
    call st_streq
    test eax, eax
    jz .md_sep
    or dword [r14 + StShardInfo.meta_flags], ST_MF_FORMAT_STQ
    jmp .md_sep

.md_codebook:
    mov rdi, [rsp + 16]
    mov rsi, [rsp + 24]
    lea rdx, [str_pair1]
    mov ecx, 5
    call st_streq
    test eax, eax
    jz .md_cb_spec
    or dword [r14 + StShardInfo.meta_flags], ST_MF_CB_PAIR1
    jmp .md_sep
.md_cb_spec:
    mov rdi, [rsp + 16]
    mov rsi, [rsp + 24]
    lea rdx, [str_spec1]
    mov ecx, 5
    call st_streq
    test eax, eax
    jz .md_sep
    or dword [r14 + StShardInfo.meta_flags], ST_MF_CB_SPEC1
    jmp .md_sep

.md_k:
    mov rdi, [rsp + 16]
    mov rsi, [rsp + 24]
    call st_parse_k_x100
    mov [r14 + StShardInfo.meta_k_x100], eax
    jmp .md_sep

.md_window:
    mov rdi, [rsp + 16]
    mov rsi, [rsp + 24]
    add rsi, rdi
    lea rdx, [rsp + 32]
    call json_parse_u64
    test rax, rax
    jz .md_sep
    mov eax, [rsp + 32]
    mov [r14 + StShardInfo.meta_window], eax
    jmp .md_sep

.md_skip_val:
    mov rdi, r12
    mov rsi, r13
    call json_skip_value
    test rax, rax
    jz .md_err
    mov r12, rax

.md_sep:
    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .md_err
    cmp byte [r12], ','
    je .md_comma
    cmp byte [r12], '}'
    je .md_done
    jmp .md_err
.md_comma:
    inc r12
    jmp .md_lp

.md_done:
    lea rax, [r12 + 1]
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.md_err:
    xor eax, eax
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: st_parse_tensor_obj(p [rdi], end [rsi], data_start [rdx],
;                               file_idx [ecx], out_ref [r8]) -> rax (0 err)
; ============================================================================
st_parse_tensor_obj:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 64
    mov r12, rdi                    ; p
    mov r13, rsi                    ; end
    mov r14, r8                     ; StTensorRef*
    mov [rsp + 32], rdx             ; data_start
    mov [rsp + 40], ecx             ; file_idx
    xor ebx, ebx                    ; seen mask: bit0=dtype, bit1=shape, bit2=offsets

    ; Zero StTensorRef (64 bytes)
    mov rdi, r14
    xor eax, eax
    mov ecx, 8
    rep stosq
    mov eax, [rsp + 40]
    mov [r14 + StTensorRef.file_idx], ax
    mov word [r14 + StTensorRef.flags], ST_TF_PRESENT

    cmp r12, r13
    jae .to_err
    cmp byte [r12], '{'
    jne .to_err
    inc r12

.to_lp:
    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .to_err
    cmp byte [r12], '}'
    je .to_done

    mov rdi, r12
    mov rsi, r13
    lea rdx, [rsp + 0]              ; fk_ptr
    lea rcx, [rsp + 8]              ; fk_len
    call json_parse_str
    test rax, rax
    jz .to_err
    mov r12, rax

    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .to_err
    cmp byte [r12], ':'
    jne .to_err
    inc r12

    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax

    ; Match "dtype"
    mov rdi, [rsp + 0]
    mov rsi, [rsp + 8]
    lea rdx, [str_dtype]
    mov ecx, 5
    call st_streq
    test eax, eax
    jnz .to_dtype

    ; Match "shape"
    mov rdi, [rsp + 0]
    mov rsi, [rsp + 8]
    lea rdx, [str_shape]
    mov ecx, 5
    call st_streq
    test eax, eax
    jnz .to_shape

    ; Match "data_offsets"
    mov rdi, [rsp + 0]
    mov rsi, [rsp + 8]
    lea rdx, [str_data_offsets]
    mov ecx, 12
    call st_streq
    test eax, eax
    jnz .to_offsets

    ; Skip unknown field
    mov rdi, r12
    mov rsi, r13
    call json_skip_value
    test rax, rax
    jz .to_err
    mov r12, rax
    jmp .to_sep

.to_dtype:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [rsp + 16]
    lea rcx, [rsp + 24]
    call json_parse_str
    test rax, rax
    jz .to_err
    mov r12, rax
    mov rdi, [rsp + 16]
    mov rsi, [rsp + 24]
    call st_parse_dtype
    mov [r14 + StTensorRef.dtype], al
    or ebx, 1
    jmp .to_sep

.to_shape:
    cmp r12, r13
    jae .to_err
    cmp byte [r12], '['
    jne .to_err
    inc r12
    xor r15d, r15d                  ; ndim = 0
.sh_lp:
    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .to_err
    cmp byte [r12], ']'
    je .sh_end
    mov rdi, r12
    mov rsi, r13
    lea rdx, [rsp + 16]
    call json_parse_u64
    test rax, rax
    jz .to_err
    mov r12, rax
    cmp r15d, 5
    jae .sh_over
    mov rax, [rsp + 16]
    mov [r14 + StTensorRef.shape + r15*8], rax
    inc r15d
.sh_over:
    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .to_err
    cmp byte [r12], ','
    je .sh_comma
    cmp byte [r12], ']'
    je .sh_end
    jmp .to_err
.sh_comma:
    inc r12
    jmp .sh_lp
.sh_end:
    inc r12
    mov [r14 + StTensorRef.ndim], r15b
    or ebx, 2
    jmp .to_sep

.to_offsets:
    cmp r12, r13
    jae .to_err
    cmp byte [r12], '['
    jne .to_err
    inc r12
    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov rdi, rax
    mov rsi, r13
    lea rdx, [rsp + 16]             ; start
    call json_parse_u64
    test rax, rax
    jz .to_err
    mov rdi, rax
    mov rsi, r13
    call json_skip_ws
    cmp rax, r13
    jae .to_err
    cmp byte [rax], ','
    jne .to_err
    inc rax
    mov rdi, rax
    mov rsi, r13
    call json_skip_ws
    mov rdi, rax
    mov rsi, r13
    lea rdx, [rsp + 24]             ; end
    call json_parse_u64
    test rax, rax
    jz .to_err
    mov rdi, rax
    mov rsi, r13
    call json_skip_ws
    cmp rax, r13
    jae .to_err
    cmp byte [rax], ']'
    jne .to_err
    lea r12, [rax + 1]

    mov rcx, [rsp + 16]             ; start
    mov rdx, [rsp + 24]             ; end
    cmp rdx, rcx
    jb .to_err
    sub rdx, rcx                    ; byte_len
    add rcx, [rsp + 32]             ; abs_off = data_start + start
    mov [r14 + StTensorRef.file_off], rcx
    mov [r14 + StTensorRef.byte_len], rdx
    test rcx, DSV41_PAGE_MASK
    jnz .to_off_done
    or word [r14 + StTensorRef.flags], ST_TF_ALIGN_4K
    test rcx, DSV41_ST_MASK_16K
    jnz .to_off_done
    or word [r14 + StTensorRef.flags], ST_TF_ALIGN_16K
.to_off_done:
    or ebx, 4

.to_sep:
    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .to_err
    cmp byte [r12], ','
    je .to_comma
    cmp byte [r12], '}'
    je .to_done
    jmp .to_err
.to_comma:
    inc r12
    jmp .to_lp

.to_done:
    cmp ebx, 7
    jne .to_err
    ; Populate rate_n for U16 trellis/trellis_pm tensors (ndim >= 3)
    cmp byte [r14 + StTensorRef.dtype], DSV41_DT_U16
    jne .to_ret_ok
    movzx eax, byte [r14 + StTensorRef.ndim]
    cmp eax, 3
    jb .to_ret_ok
    dec eax
    mov rcx, [r14 + StTensorRef.shape + rax*8]
    mov [r14 + StTensorRef.rate_n], cx
.to_ret_ok:
    lea rax, [r12 + 1]
    add rsp, 64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.to_err:
    xor eax, eax
    add rsp, 64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; i32 st_parse_shard_header(const char *path [rdi], u16 file_idx [esi],
;                           StShardCallback cb [rdx], void *cb_ctx [rcx],
;                           StShardInfo *out_info [r8])
; Callback: i32 cb(void *ctx [rdi], const char *key [rsi], u64 key_len [rdx],
;                  const StTensorRef *ref [rcx], const StShardInfo *info [r8])
; ============================================================================
st_parse_shard_header:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    ; Stack locals (saved rbx..r15 occupy rbp-0x28..rbp-0x08):
    ;   -0xB8..-0x29: stat (144B), -0xF8..-0xB9: StTensorRef (64B)
    ;   -0x138..-0xF9: local StShardInfo (64B), -0x140: hdr_len, -0x148: hdr_buf
    ;   -0x150: map_sz, -0x158: cb, -0x160: cb_ctx, -0x168: info_ptr
    ;   -0x170: key_ptr, -0x178: key_len, -0x180: file_idx, -0x188: fd
    sub rsp, 0x198

    mov [rbp - 0x158], rdx          ; cb
    mov [rbp - 0x160], rcx          ; cb_ctx
    mov [rbp - 0x180], rsi          ; file_idx
    mov qword [rbp - 0x148], 0      ; hdr_buf = NULL
    mov qword [rbp - 0x150], 0      ; map_sz = 0
    mov dword [rbp - 0x188], -1     ; fd = -1

    test r8, r8
    jnz .psh_have_info
    lea r8, [rbp - 0x138]
.psh_have_info:
    mov [rbp - 0x168], r8
    ; Zero StShardInfo (64 B)
    mov r14, r8
    mov r9, rdi                     ; save path
    mov rdi, r14
    xor eax, eax
    mov ecx, 8
    rep stosq
    mov eax, [rbp - 0x180]
    mov [r14 + StShardInfo.file_idx], ax

    ; open(path, O_RDONLY, 0)
    mov eax, DSV41_SYS_open
    mov rdi, r9
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js .psh_err_open
    mov [rbp - 0x188], eax
    mov ebx, eax

    ; fstat(fd, &stat_buf)
    mov eax, DSV41_SYS_fstat
    mov edi, ebx
    lea rsi, [rbp - 0xB8]
    syscall
    test rax, rax
    js .psh_err_read
    mov rax, [rbp - 0xB8 + DSV41_STAT_SIZE_OFF]
    mov [r14 + StShardInfo.file_size], rax

    ; Read 8-byte header_len
    mov edi, ebx
    lea rsi, [rbp - 0x140]
    mov edx, 8
    call st_read_exact
    test eax, eax
    js .psh_fail_close

    mov rax, [rbp - 0x140]
    cmp rax, 2
    jb .psh_err_hdr
    cmp rax, 0x4000000              ; 64 MiB cap
    ja .psh_err_hdr
    lea rcx, [rax + 8]
    cmp rcx, [r14 + StShardInfo.file_size]
    ja .psh_err_hdr
    mov [r14 + StShardInfo.header_len], rax
    mov [r14 + StShardInfo.data_start], rcx

    ; mmap temporary header buffer: align_up(header_len + 16, 4096)
    lea rsi, [rax + 4096 + 16]
    and rsi, ~4095
    mov [rbp - 0x150], rsi
    mov eax, DSV41_SYS_mmap
    xor edi, edi
    mov edx, WS_PROT_READ | WS_PROT_WRITE
    mov r10d, WS_MAP_PRIVATE | WS_MAP_ANONYMOUS
    mov r8d, -1
    xor r9d, r9d
    syscall
    cmp rax, -4095
    jae .psh_err_mmap
    mov [rbp - 0x148], rax

    ; Read JSON header
    mov edi, [rbp - 0x188]
    mov rsi, rax
    mov rdx, [rbp - 0x140]
    call st_read_exact
    test eax, eax
    js .psh_fail_close

    ; Close fd right after reading header
    mov eax, DSV41_SYS_close
    mov edi, [rbp - 0x188]
    syscall
    mov dword [rbp - 0x188], -1

    ; NUL-terminate header buffer
    mov r12, [rbp - 0x148]
    mov r13, [rbp - 0x140]
    add r13, r12
    mov byte [r13], 0

    ; Parse top-level JSON object
    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .psh_err_json
    cmp byte [r12], '{'
    jne .psh_err_json
    inc r12

.psh_lp:
    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .psh_err_json
    cmp byte [r12], '}'
    je .psh_ok

    ; Parse top-level key
    mov rdi, r12
    mov rsi, r13
    lea rdx, [rbp - 0x170]          ; key_ptr
    lea rcx, [rbp - 0x178]          ; key_len
    call json_parse_str
    test rax, rax
    jz .psh_err_json
    mov r12, rax

    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .psh_err_json
    cmp byte [r12], ':'
    jne .psh_err_json
    inc r12

    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax

    ; Check "__metadata__"
    mov rdi, [rbp - 0x170]
    mov rsi, [rbp - 0x178]
    lea rdx, [str_metadata]
    mov ecx, 12
    call st_streq
    test eax, eax
    jnz .psh_meta

    ; Check "__pad__." prefix (8-byte direct compare)
    mov rsi, [rbp - 0x178]
    cmp rsi, 8
    jb .psh_tensor
    mov rdi, [rbp - 0x170]
    mov rax, 0x2E5F5F6461705F5F     ; "__pad__." little-endian
    cmp [rdi], rax
    jne .psh_tensor
    ; Skip pad entry
    mov rdi, r12
    mov rsi, r13
    call json_skip_value
    test rax, rax
    jz .psh_err_json
    mov r12, rax
    mov r14, [rbp - 0x168]
    inc dword [r14 + StShardInfo.n_pads]
    jmp .psh_sep

.psh_meta:
    mov rdi, r12
    mov rsi, r13
    mov rdx, [rbp - 0x168]
    call st_parse_metadata
    test rax, rax
    jz .psh_err_json
    cmp rax, 1
    je .psh_err_order
    mov r12, rax
    jmp .psh_sep

.psh_tensor:
    mov r14, [rbp - 0x168]
    mov rdi, r12
    mov rsi, r13
    mov rdx, [r14 + StShardInfo.data_start]
    mov ecx, [rbp - 0x180]
    lea r8, [rbp - 0xF8]
    call st_parse_tensor_obj
    test rax, rax
    jz .psh_err_json
    mov r12, rax

    mov r14, [rbp - 0x168]
    inc dword [r14 + StShardInfo.n_tensors]

    mov rax, [rbp - 0x158]          ; cb
    test rax, rax
    jz .psh_sep
    mov rdi, [rbp - 0x160]          ; cb_ctx
    mov rsi, [rbp - 0x170]          ; key_ptr
    mov rdx, [rbp - 0x178]          ; key_len
    lea rcx, [rbp - 0xF8]           ; &ref
    mov r8, [rbp - 0x168]           ; info
    call rax
    test eax, eax
    js .psh_fail_code

.psh_sep:
    mov rdi, r12
    mov rsi, r13
    call json_skip_ws
    mov r12, rax
    cmp r12, r13
    jae .psh_err_json
    cmp byte [r12], ','
    je .psh_comma
    cmp byte [r12], '}'
    je .psh_ok
    jmp .psh_err_json
.psh_comma:
    inc r12
    jmp .psh_lp

.psh_ok:
    xor ebx, ebx
    jmp .psh_cleanup
.psh_err_open:
    mov ebx, DSV41_ERR_OPEN
    jmp .psh_cleanup
.psh_err_read:
    mov ebx, DSV41_ERR_READ
    jmp .psh_cleanup
.psh_err_hdr:
    mov ebx, DSV41_ERR_HEADER
    jmp .psh_cleanup
.psh_err_mmap:
    mov ebx, DSV41_ERR_MMAP
    jmp .psh_cleanup
.psh_err_json:
    mov ebx, DSV41_ERR_JSON
    jmp .psh_cleanup
.psh_err_order:
    mov ebx, DSV41_ERR_TILE_ORDER
    jmp .psh_cleanup
.psh_fail_close:
.psh_fail_code:
    mov ebx, eax

.psh_cleanup:
    mov eax, [rbp - 0x188]
    cmp eax, 0
    jl .psh_unmap
    mov edi, eax
    mov eax, DSV41_SYS_close
    syscall
.psh_unmap:
    mov rdi, [rbp - 0x148]
    test rdi, rdi
    jz .psh_ret
    mov rsi, [rbp - 0x150]
    mov eax, DSV41_SYS_munmap
    syscall
.psh_ret:
    mov eax, ebx
    add rsp, 0x198
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; Internal: st_parse_dec_until(s [rdi], len [rsi], delim [dl], out_val [rcx])
;   -> rax = bytes consumed INCLUDING delim (0 on error).
; ============================================================================
st_parse_dec_until:
    xor r8d, r8d                    ; pos
    xor r9d, r9d                    ; val
.pdu_lp:
    cmp r8, rsi
    jae .pdu_err
    movzx eax, byte [rdi + r8]
    cmp al, dl
    je .pdu_end
    sub eax, '0'
    cmp eax, 9
    ja .pdu_err
    imul r9, r9, 10
    add r9, rax
    inc r8
    cmp r8, 12
    ja .pdu_err
    jmp .pdu_lp
.pdu_end:
    test r8, r8
    jz .pdu_err
    mov [rcx], r9
    lea rax, [r8 + 1]
    ret
.pdu_err:
    xor eax, eax
    ret

; ============================================================================
; Internal: dsv41_fill_dense(Dsv41DenseRef *dst [rdi], StTensorRef *ref [rsi])
; ============================================================================
dsv41_fill_dense:
    mov rax, [rsi + StTensorRef.file_off]
    mov [rdi + Dsv41DenseRef.file_off], rax
    mov rax, [rsi + StTensorRef.byte_len]
    mov [rdi + Dsv41DenseRef.byte_len], rax
    mov eax, [rsi + StTensorRef.shape]
    mov [rdi + Dsv41DenseRef.dim0], eax
    xor ecx, ecx
    cmp byte [rsi + StTensorRef.ndim], 2
    jb .fd_d1
    mov ecx, [rsi + StTensorRef.shape + 8]
.fd_d1:
    mov [rdi + Dsv41DenseRef.dim1], ecx
    mov ax, [rsi + StTensorRef.file_idx]
    mov [rdi + Dsv41DenseRef.file_idx], ax
    mov al, [rsi + StTensorRef.dtype]
    mov [rdi + Dsv41DenseRef.dtype], al
    mov ax, [rsi + StTensorRef.flags]
    mov [rdi + Dsv41DenseRef.flags], al
    ret

; ============================================================================
; Internal: dsv41_fill_lin(Dsv41StqLin *lin [rdi], const char *leaf [rsi],
;                          u64 leaf_len [rdx], StTensorRef *ref [rcx]) -> i32
; Handles .trellis, .suh, .svh, .weight, .scale for resident trunk linears.
; ============================================================================
dsv41_fill_lin:
    push rbx
    push r12
    push r13
    push r14
    mov rbx, rdi                    ; lin
    mov r12, rsi                    ; leaf
    mov r13, rdx                    ; leaf_len
    mov r14, rcx                    ; ref

    ; Check "trellis" (7)
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_trellis]
    mov ecx, 7
    call st_streq
    test eax, eax
    jnz .fl_trellis

    ; Check "suh" (3)
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_suh]
    mov ecx, 3
    call st_streq
    test eax, eax
    jnz .fl_suh

    ; Check "svh" (3)
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_svh]
    mov ecx, 3
    call st_streq
    test eax, eax
    jnz .fl_svh

    ; Check "weight" (6)
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_weight]
    mov ecx, 6
    call st_streq
    test eax, eax
    jnz .fl_weight

    ; Check "scale" (5)
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_scale]
    mov ecx, 5
    call st_streq
    test eax, eax
    jnz .fl_scale

    xor eax, eax
    jmp .fl_done

.fl_trellis:
    mov rax, [r14 + StTensorRef.file_off]
    mov [rbx + Dsv41StqLin.trellis_off], rax
    mov rax, [r14 + StTensorRef.byte_len]
    mov [rbx + Dsv41StqLin.trellis_bytes], rax
    mov ax, [r14 + StTensorRef.rate_n]
    mov [rbx + Dsv41StqLin.rate_n], ax
    mov ax, [r14 + StTensorRef.file_idx]
    mov [rbx + Dsv41StqLin.file_idx], ax
    mov byte [rbx + Dsv41StqLin.fmt], DSV41_LIN_STQ
    mov al, [r14 + StTensorRef.dtype]
    mov [rbx + Dsv41StqLin.dtype], al
    cmp byte [r14 + StTensorRef.ndim], 4
    je .fl_tr_4d
    mov word [rbx + Dsv41StqLin.groups], 1
    mov eax, [r14 + StTensorRef.shape + 0]
    shl eax, 4
    mov [rbx + Dsv41StqLin.in_dim], eax
    mov eax, [r14 + StTensorRef.shape + 8]
    shl eax, 4
    mov [rbx + Dsv41StqLin.out_dim], eax
    xor eax, eax
    jmp .fl_done
.fl_tr_4d:
    mov eax, [r14 + StTensorRef.shape + 0]
    mov [rbx + Dsv41StqLin.groups], ax
    mov eax, [r14 + StTensorRef.shape + 8]
    shl eax, 4
    mov [rbx + Dsv41StqLin.in_dim], eax
    mov eax, [r14 + StTensorRef.shape + 16]
    shl eax, 4
    mov [rbx + Dsv41StqLin.out_dim], eax
    xor eax, eax
    jmp .fl_done

.fl_suh:
    mov rax, [r14 + StTensorRef.file_off]
    mov [rbx + Dsv41StqLin.suh_off], rax
    mov eax, [r14 + StTensorRef.byte_len]
    mov [rbx + Dsv41StqLin.suh_bytes], eax
    xor eax, eax
    jmp .fl_done

.fl_svh:
    mov rax, [r14 + StTensorRef.file_off]
    mov [rbx + Dsv41StqLin.svh_off], rax
    mov eax, [r14 + StTensorRef.byte_len]
    mov [rbx + Dsv41StqLin.svh_bytes], eax
    xor eax, eax
    jmp .fl_done

.fl_weight:
    mov rax, [r14 + StTensorRef.file_off]
    mov [rbx + Dsv41StqLin.trellis_off], rax
    mov rax, [r14 + StTensorRef.byte_len]
    mov [rbx + Dsv41StqLin.trellis_bytes], rax
    mov ax, [r14 + StTensorRef.file_idx]
    mov [rbx + Dsv41StqLin.file_idx], ax
    mov word [rbx + Dsv41StqLin.groups], 1
    mov eax, [r14 + StTensorRef.shape + 0]
    mov [rbx + Dsv41StqLin.out_dim], eax
    mov eax, [r14 + StTensorRef.shape + 8]
    mov [rbx + Dsv41StqLin.in_dim], eax
    mov al, [r14 + StTensorRef.dtype]
    mov [rbx + Dsv41StqLin.dtype], al
    cmp al, DSV41_DT_F8_E4M3
    je .fl_fp8
    mov byte [rbx + Dsv41StqLin.fmt], DSV41_LIN_DENSE
    xor eax, eax
    jmp .fl_done
.fl_fp8:
    mov byte [rbx + Dsv41StqLin.fmt], DSV41_LIN_FP8_BLOCK
    xor eax, eax
    jmp .fl_done

.fl_scale:
    mov rax, [r14 + StTensorRef.file_off]
    mov [rbx + Dsv41StqLin.suh_off], rax
    mov eax, [r14 + StTensorRef.byte_len]
    mov [rbx + Dsv41StqLin.suh_bytes], eax
    mov byte [rbx + Dsv41StqLin.fmt], DSV41_LIN_FP8_BLOCK
    xor eax, eax

.fl_done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: dsv41_handle_expert_key(idx [rdi], key [rsi], key_len [rdx],
;                                   ref [rcx], info [r8]) -> i32
; Parses model.layers.<L>.mlp.switch_mlp.<gate|up|down>_proj.g<G>.<leaf>
; ============================================================================
dsv41_handle_expert_key:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov rbx, rdi                    ; idx
    mov r12, rsi                    ; cur key ptr
    mov r13, rdx                    ; rem len
    mov r14, rcx                    ; ref
    mov [rsp + 24], r8              ; info

    ; Advance past "model.layers." (13)
    add r12, 13
    sub r13, 13

    ; Parse layer index L until '.'
    mov rdi, r12
    mov rsi, r13
    mov dl, '.'
    lea rcx, [rsp + 0]
    call st_parse_dec_until
    test rax, rax
    jz .ek_ok                       ; unrecognized key
    add r12, rax
    sub r13, rax
    mov rax, [rsp + 0]
    cmp rax, DSV41_N_LAYERS
    jae .ek_err_geo
    mov [rsp + 32], eax             ; L

    ; Match "mlp.switch_mlp." (15)
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_mlp_switch]
    mov ecx, 15
    call st_startswith
    test eax, eax
    jz .ek_ok
    add r12, 15
    sub r13, 15

    ; Match projection: gate_proj. (0), up_proj. (1), down_proj. (2)
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_gate_proj_dot]
    mov ecx, 10
    call st_startswith
    test eax, eax
    jnz .ek_p0
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_up_proj_dot]
    mov ecx, 8
    call st_startswith
    test eax, eax
    jnz .ek_p1
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_down_proj_dot]
    mov ecx, 10
    call st_startswith
    test eax, eax
    jz .ek_ok
    mov dword [rsp + 36], 2
    add r12, 10
    sub r13, 10
    jmp .ek_grp
.ek_p0:
    mov dword [rsp + 36], 0
    add r12, 10
    sub r13, 10
    jmp .ek_grp
.ek_p1:
    mov dword [rsp + 36], 1
    add r12, 8
    sub r13, 8

.ek_grp:
    ; Expect 'g' followed by group number G and '.'
    cmp r13, 3
    jb .ek_err_grp
    cmp byte [r12], 'g'
    jne .ek_err_grp
    inc r12
    dec r13
    mov rdi, r12
    mov rsi, r13
    mov dl, '.'
    lea rcx, [rsp + 8]
    call st_parse_dec_until
    test rax, rax
    jz .ek_err_grp
    add r12, rax
    sub r13, rax
    mov rax, [rsp + 8]
    cmp rax, DSV41_MAX_RATE_GROUPS
    jae .ek_err_grp
    mov [rsp + 40], eax             ; G

    ; Compute layer ptr (r15) and rate group ptr (stored at [rsp + 16])
    mov eax, [rsp + 32]
    imul rax, rax, Dsv41Layer_size
    lea r15, [rbx + Dsv41PackIndex.layers + rax]
    mov ecx, [rsp + 40]
    shl rcx, 8                      ; G * 256 (Dsv41RateGroup_size)
    lea rdx, [r15 + Dsv41Layer.rate_groups + rcx]
    mov [rsp + 16], rdx

    ; Update layer metadata
    mov eax, [rsp + 40]
    inc eax
    cmp eax, [r15 + Dsv41Layer.n_rate_groups]
    jbe .ek_ng_ok
    mov [r15 + Dsv41Layer.n_rate_groups], eax
.ek_ng_ok:
    movzx eax, word [r14 + StTensorRef.file_idx]
    mov [r15 + Dsv41Layer.expert_file_idx], eax
    mov rdx, [rsp + 16]
    mov [rdx + Dsv41RateGroup.file_idx], ax
    or dword [r15 + Dsv41Layer.flags], DSV41_LF_EXPERTS_LOADED
    mov ecx, [rsp + 32]
    mov eax, 1
    shl rax, cl
    or [rbx + Dsv41PackIndex.loaded_expert_mask], rax

    ; Dispatch leaf: "trellis_pm" (10), "trellis" (7 -> reject), "suh" (3), "svh" (3)
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_trellis_pm]
    mov ecx, 10
    call st_streq
    test eax, eax
    jnz .ek_trellis_pm

    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_trellis]
    mov ecx, 7
    call st_streq
    test eax, eax
    jnz .ek_err_order

    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_suh]
    mov ecx, 3
    call st_streq
    test eax, eax
    jnz .ek_suh

    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_svh]
    mov ecx, 3
    call st_streq
    test eax, eax
    jnz .ek_svh
    jmp .ek_ok

.ek_trellis_pm:
    ; Validate shard stamped tile_order == pair_major
    mov rax, [rsp + 24]
    cmp dword [rax + StShardInfo.tile_order], DSV41_TILE_PAIR_MAJOR
    jne .ek_err_order
    mov dword [rbx + Dsv41PackIndex.globals + Dsv41Globals.tile_order], DSV41_TILE_PAIR_MAJOR

    ; Validate U16, ndim == 5, shape[3] == 2
    cmp byte [r14 + StTensorRef.dtype], DSV41_DT_U16
    jne .ek_err_geo
    cmp byte [r14 + StTensorRef.ndim], 5
    jne .ek_err_geo
    cmp qword [r14 + StTensorRef.shape + 24], 2
    jne .ek_err_geo

    ; Validate (OT/2, IT) grid
    mov eax, [rsp + 36]             ; proj
    cmp eax, 2
    je .ek_chk_dn
    cmp qword [r14 + StTensorRef.shape + 8], DSV41_GATE_OT_HALF
    jne .ek_err_geo
    cmp qword [r14 + StTensorRef.shape + 16], DSV41_GATE_IT
    jne .ek_err_geo
    jmp .ek_chk_rate
.ek_chk_dn:
    cmp qword [r14 + StTensorRef.shape + 8], DSV41_DOWN_OT_HALF
    jne .ek_err_geo
    cmp qword [r14 + StTensorRef.shape + 16], DSV41_DOWN_IT
    jne .ek_err_geo

.ek_chk_rate:
    ; Validate rate_n even in [16, 128]
    mov rcx, [r14 + StTensorRef.shape + 32]
    test rcx, 1
    jnz .ek_err_geo
    cmp rcx, 16
    jb .ek_err_geo
    cmp rcx, 128
    ja .ek_err_geo

    ; Validate byte_len == E_g * 92160 * n
    mov r8, [r14 + StTensorRef.shape + 0]   ; E_g
    test r8, r8
    jz .ek_err_geo
    cmp r8, DSV41_N_EXPERTS
    ja .ek_err_geo
    mov rax, r8
    imul rax, rax, DSV41_TRELLIS_BYTES_PER_N
    imul rax, rcx
    cmp rax, [r14 + StTensorRef.byte_len]
    jne .ek_err_geo

    ; Check/set expert_count on rate group
    mov rdx, [rsp + 16]
    movzx r9d, word [rdx + Dsv41RateGroup.expert_count]
    test r9d, r9d
    jz .ek_set_ec
    cmp r9d, r8d
    jne .ek_err_geo
    jmp .ek_store_tr
.ek_set_ec:
    mov [rdx + Dsv41RateGroup.expert_count], r8w

.ek_store_tr:
    ; Update group-level alignment stats
    inc qword [rbx + Dsv41PackIndex.group_trellis_total]
    test word [r14 + StTensorRef.flags], ST_TF_ALIGN_4K
    jz .ek_al_done
    inc qword [rbx + Dsv41PackIndex.group_trellis_4k]
    test word [r14 + StTensorRef.flags], ST_TF_ALIGN_16K
    jz .ek_al_done
    inc qword [rbx + Dsv41PackIndex.group_trellis_16k]
.ek_al_done:
    mov rax, [r14 + StTensorRef.file_off]
    mov r8, [r14 + StTensorRef.byte_len]
    add [r15 + Dsv41Layer.trellis_bytes], r8
    mov r9d, [rsp + 36]             ; proj
    cmp r9d, 0
    je .ek_tr_g
    cmp r9d, 1
    je .ek_tr_u
    mov [rdx + Dsv41RateGroup.dn_tr_off], rax
    mov [rdx + Dsv41RateGroup.dn_tr_len], r8
    mov [rdx + Dsv41RateGroup.n_dn], cx
    or word [rdx + Dsv41RateGroup.flags], RG_F_DN_TR
    jmp .ek_ok
.ek_tr_g:
    mov [rdx + Dsv41RateGroup.gate_tr_off], rax
    mov [rdx + Dsv41RateGroup.gate_tr_len], r8
    mov [rdx + Dsv41RateGroup.n_gate], cx
    or word [rdx + Dsv41RateGroup.flags], RG_F_GATE_TR
    jmp .ek_ok
.ek_tr_u:
    mov [rdx + Dsv41RateGroup.up_tr_off], rax
    mov [rdx + Dsv41RateGroup.up_tr_len], r8
    mov [rdx + Dsv41RateGroup.n_up], cx
    or word [rdx + Dsv41RateGroup.flags], RG_F_UP_TR
    jmp .ek_ok

.ek_suh:
    cmp byte [r14 + StTensorRef.dtype], DSV41_DT_F16
    jne .ek_err_geo
    cmp byte [r14 + StTensorRef.ndim], 2
    jne .ek_err_geo
    mov r8, [r14 + StTensorRef.shape + 0]
    mov rdx, [rsp + 16]
    movzx r9d, word [rdx + Dsv41RateGroup.expert_count]
    test r9d, r9d
    jz .ek_suh_set
    cmp r9d, r8d
    jne .ek_err_geo
    jmp .ek_suh_chk
.ek_suh_set:
    mov [rdx + Dsv41RateGroup.expert_count], r8w
.ek_suh_chk:
    mov r9d, [rsp + 36]
    mov rax, [r14 + StTensorRef.file_off]
    mov r8, [r14 + StTensorRef.byte_len]
    add [r15 + Dsv41Layer.scale_bytes], r8
    cmp r9d, 0
    je .ek_suh_g
    cmp r9d, 1
    je .ek_suh_u
    cmp qword [r14 + StTensorRef.shape + 8], DSV41_MOE_INTER
    jne .ek_err_geo
    mov [rdx + Dsv41RateGroup.dn_suh_off], rax
    mov [rdx + Dsv41RateGroup.dn_suh_len], r8d
    or word [rdx + Dsv41RateGroup.flags], RG_F_DN_SUH
    jmp .ek_ok
.ek_suh_g:
    cmp qword [r14 + StTensorRef.shape + 8], DSV41_HIDDEN
    jne .ek_err_geo
    mov [rdx + Dsv41RateGroup.gate_suh_off], rax
    mov [rdx + Dsv41RateGroup.gate_suh_len], r8d
    or word [rdx + Dsv41RateGroup.flags], RG_F_GATE_SUH
    jmp .ek_ok
.ek_suh_u:
    cmp qword [r14 + StTensorRef.shape + 8], DSV41_HIDDEN
    jne .ek_err_geo
    mov [rdx + Dsv41RateGroup.up_suh_off], rax
    mov [rdx + Dsv41RateGroup.up_suh_len], r8d
    or word [rdx + Dsv41RateGroup.flags], RG_F_UP_SUH
    jmp .ek_ok

.ek_svh:
    cmp byte [r14 + StTensorRef.dtype], DSV41_DT_F16
    jne .ek_err_geo
    cmp byte [r14 + StTensorRef.ndim], 2
    jne .ek_err_geo
    mov r8, [r14 + StTensorRef.shape + 0]
    mov rdx, [rsp + 16]
    movzx r9d, word [rdx + Dsv41RateGroup.expert_count]
    test r9d, r9d
    jz .ek_svh_set
    cmp r9d, r8d
    jne .ek_err_geo
    jmp .ek_svh_chk
.ek_svh_set:
    mov [rdx + Dsv41RateGroup.expert_count], r8w
.ek_svh_chk:
    mov r9d, [rsp + 36]
    mov rax, [r14 + StTensorRef.file_off]
    mov r8, [r14 + StTensorRef.byte_len]
    add [r15 + Dsv41Layer.scale_bytes], r8
    cmp r9d, 0
    je .ek_svh_g
    cmp r9d, 1
    je .ek_svh_u
    cmp qword [r14 + StTensorRef.shape + 8], DSV41_HIDDEN
    jne .ek_err_geo
    mov [rdx + Dsv41RateGroup.dn_svh_off], rax
    mov [rdx + Dsv41RateGroup.dn_svh_len], r8d
    or word [rdx + Dsv41RateGroup.flags], RG_F_DN_SVH
    jmp .ek_ok
.ek_svh_g:
    cmp qword [r14 + StTensorRef.shape + 8], DSV41_MOE_INTER
    jne .ek_err_geo
    mov [rdx + Dsv41RateGroup.gate_svh_off], rax
    mov [rdx + Dsv41RateGroup.gate_svh_len], r8d
    or word [rdx + Dsv41RateGroup.flags], RG_F_GATE_SVH
    jmp .ek_ok
.ek_svh_u:
    cmp qword [r14 + StTensorRef.shape + 8], DSV41_MOE_INTER
    jne .ek_err_geo
    mov [rdx + Dsv41RateGroup.up_svh_off], rax
    mov [rdx + Dsv41RateGroup.up_svh_len], r8d
    or word [rdx + Dsv41RateGroup.flags], RG_F_UP_SVH

.ek_ok:
    xor eax, eax
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.ek_err_order:
    mov eax, DSV41_ERR_TILE_ORDER
    jmp .ek_ret
.ek_err_geo:
    mov eax, DSV41_ERR_GEOMETRY
    jmp .ek_ret
.ek_err_grp:
    mov eax, DSV41_ERR_GROUP
.ek_ret:
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: dsv41_handle_layer_key(idx [rdi], key [rsi], key_len [rdx],
;                                  ref [rcx], shard_kind [r8d]) -> i32
; Parses layers.<L>.<suffix> for resident trunk and Engram embed tables.
; When shard_kind == DSV41_SHARD_ENGRAM, non-engram.embed.* keys are skipped
; so FP8 copies in Engram shards never overwrite STQ trunk entries.
; ============================================================================
dsv41_handle_layer_key:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov rbx, rdi                    ; idx
    mov r12, rsi
    mov r13, rdx
    mov r14, rcx                    ; ref
    mov [rsp + 24], r8d             ; shard_kind

    ; Skip "layers." (7)
    add r12, 7
    sub r13, 7
    mov rdi, r12
    mov rsi, r13
    mov dl, '.'
    lea rcx, [rsp + 0]
    call st_parse_dec_until
    test rax, rax
    jz .lk_ok
    add r12, rax
    sub r13, rax
    mov rax, [rsp + 0]
    cmp rax, DSV41_N_LAYERS
    jae .lk_err_geo
    mov [rsp + 8], eax              ; L

    ; Check Engram on-disk table keys first (not resident trunk)
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_engram_embed_w]
    mov ecx, 19
    call st_streq
    test eax, eax
    jnz .lk_engram_w

    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_engram_embed_s]
    mov ecx, 18
    call st_streq
    test eax, eax
    jnz .lk_engram_s

    ; Engram shards carry unquantized copies of engram.{wkv,q_weight,k_weight};
    ; ignore everything except engram.embed.{weight,scale} when indexing them.
    cmp dword [rsp + 24], DSV41_SHARD_ENGRAM
    je .lk_ok

    ; Resident trunk tensor on layer L
    mov eax, [rsp + 8]
    imul rax, rax, Dsv41Layer_size
    lea r15, [rbx + Dsv41PackIndex.layers + rax]
    mov rax, [r14 + StTensorRef.byte_len]
    add [r15 + Dsv41Layer.trunk_bytes], rax
    inc dword [r15 + Dsv41Layer.n_trunk_tensors]
    movzx eax, word [r14 + StTensorRef.file_idx]
    mov [r15 + Dsv41Layer.trunk_file_idx], eax
    or dword [r15 + Dsv41Layer.flags], DSV41_LF_TRUNK_LOADED
    mov ecx, [rsp + 8]
    mov eax, 1
    shl rax, cl
    or [rbx + Dsv41PackIndex.loaded_trunk_mask], rax

    ; Table-driven dispatch for 18 dense suffixes (PIE-clean relative offsets)
    lea r8, [tbl_dense_suffixes]
    mov [rsp + 16], r8
.lk_dense_lp:
    mov r8, [rsp + 16]
    movsxd rdx, dword [r8 + 0]      ; rel offset to suffix string (0 = end)
    test rdx, rdx
    jz .lk_try_lin
    lea rax, [tbl_dense_suffixes]
    add rdx, rax
    mov ecx, [r8 + 4]               ; suffix len
    mov rdi, r12
    mov rsi, r13
    call st_streq
    test eax, eax
    jnz .lk_match_dense
    add qword [rsp + 16], 16
    jmp .lk_dense_lp
.lk_match_dense:
    mov r8, [rsp + 16]
    mov eax, [r8 + 8]               ; offset in Dsv41Layer
    lea rdi, [r15 + rax]
    mov rsi, r14
    call dsv41_fill_dense
    jmp .lk_ok

.lk_try_lin:
    ; Table-driven dispatch for 14 linear prefixes (<base>.)
    lea r8, [tbl_lin_prefixes]
    mov [rsp + 16], r8
.lk_lin_lp:
    mov r8, [rsp + 16]
    movsxd rdx, dword [r8 + 0]
    test rdx, rdx
    jz .lk_ok
    lea rax, [tbl_lin_prefixes]
    add rdx, rax
    mov ecx, [r8 + 4]
    mov rdi, r12
    mov rsi, r13
    call st_startswith
    test eax, eax
    jnz .lk_match_lin
    add qword [rsp + 16], 16
    jmp .lk_lin_lp
.lk_match_lin:
    mov r8, [rsp + 16]
    mov ecx, [r8 + 4]               ; prefix len
    mov eax, [r8 + 8]               ; offset in Dsv41Layer
    lea rdi, [r15 + rax]
    lea rsi, [r12 + rcx]            ; leaf ptr
    mov rdx, r13
    sub rdx, rcx                    ; leaf len
    mov rcx, r14
    call dsv41_fill_lin
    jmp .lk_ok

.lk_engram_w:
    mov eax, [rsp + 8]
    cmp eax, DSV41_ENGRAM_LAYER_0
    je .lk_ew0
    cmp eax, DSV41_ENGRAM_LAYER_1
    jne .lk_ok
    lea rdi, [rbx + Dsv41PackIndex.globals + Dsv41Globals.engram_w1]
    mov rsi, r14
    call dsv41_fill_dense
    or dword [rbx + Dsv41PackIndex.globals + Dsv41Globals.engram_loaded_mask], 2
    mov ax, [r14 + StTensorRef.file_idx]
    mov [rbx + Dsv41PackIndex.globals + Dsv41Globals.engram_file_idx1], ax
    jmp .lk_ok
.lk_ew0:
    lea rdi, [rbx + Dsv41PackIndex.globals + Dsv41Globals.engram_w0]
    mov rsi, r14
    call dsv41_fill_dense
    or dword [rbx + Dsv41PackIndex.globals + Dsv41Globals.engram_loaded_mask], 1
    mov ax, [r14 + StTensorRef.file_idx]
    mov [rbx + Dsv41PackIndex.globals + Dsv41Globals.engram_file_idx0], ax
    jmp .lk_ok

.lk_engram_s:
    mov eax, [rsp + 8]
    cmp eax, DSV41_ENGRAM_LAYER_0
    je .lk_es0
    cmp eax, DSV41_ENGRAM_LAYER_1
    jne .lk_ok
    lea rdi, [rbx + Dsv41PackIndex.globals + Dsv41Globals.engram_s1]
    mov rsi, r14
    call dsv41_fill_dense
    jmp .lk_ok
.lk_es0:
    lea rdi, [rbx + Dsv41PackIndex.globals + Dsv41Globals.engram_s0]
    mov rsi, r14
    call dsv41_fill_dense

.lk_ok:
    xor eax, eax
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.lk_err_geo:
    mov eax, DSV41_ERR_GEOMETRY
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: dsv41_index_cb(ctx={idx,shard_kind} [rdi], key [rsi], key_len [rdx],
;                          ref [rcx], info [r8]) -> i32
; ============================================================================
dsv41_index_cb:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    mov rbx, [rdi + 0]              ; idx
    mov eax, [rdi + 8]              ; shard_kind
    mov [rsp], eax
    mov r12, rsi                    ; key
    mov r13, rdx                    ; key_len
    mov r14, rcx                    ; ref
    mov r15, r8                     ; info

    ; For Engram shards, only process "layers." keys (filtered to engram.embed.*)
    cmp dword [rsp], DSV41_SHARD_ENGRAM
    je .cb_chk_layers

    ; 1. Routed expert keys: "model.layers."
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_model_layers]
    mov ecx, 13
    call st_startswith
    test eax, eax
    jz .cb_chk_layers
    mov rdi, rbx
    mov rsi, r12
    mov rdx, r13
    mov rcx, r14
    mov r8, r15
    call dsv41_handle_expert_key
    jmp .cb_ret

.cb_chk_layers:
    ; 2. Trunk & Engram layer keys: "layers."
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_layers_dot]
    mov ecx, 7
    call st_startswith
    test eax, eax
    jz .cb_not_layers
    mov rdi, rbx
    mov rsi, r12
    mov rdx, r13
    mov rcx, r14
    mov r8d, [rsp]                  ; shard_kind
    call dsv41_handle_layer_key
    jmp .cb_ret

.cb_not_layers:
    cmp dword [rsp], DSV41_SHARD_ENGRAM
    je .cb_ok

.cb_chk_mtp:
    ; 3. MTP / DSpark keys: "mtp."
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_mtp_dot]
    mov ecx, 4
    call st_startswith
    test eax, eax
    jz .cb_chk_vision
    cmp dword [rsp], DSV41_SHARD_MTP_TRUNK
    je .cb_mtp_parse
    cmp dword [rsp], DSV41_SHARD_MTP_EXPERT
    je .cb_mtp_parse
    cmp dword [rsp], DSV41_SHARD_AUTO
    je .cb_mtp_parse
    inc dword [rbx + Dsv41PackIndex.globals + Dsv41Globals.mtp_skipped_count]
    mov rax, [r14 + StTensorRef.byte_len]
    add [rbx + Dsv41PackIndex.globals + Dsv41Globals.mtp_skipped_bytes], rax
    xor eax, eax
    jmp .cb_ret
.cb_mtp_parse:
    mov rdi, rbx
    mov rsi, r12
    mov rdx, r13
    mov rcx, r14
    mov r8, r15
    call dsv41_handle_mtp_key
    jmp .cb_ret

.cb_chk_vision:
    ; 4. Vision / aligner / image_ keys (skipped for text trunk)
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_vision_dot]
    mov ecx, 7
    call st_startswith
    test eax, eax
    jnz .cb_skip_vis
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_aligner_dot]
    mov ecx, 8
    call st_startswith
    test eax, eax
    jnz .cb_skip_vis
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_image_us]
    mov ecx, 6
    call st_startswith
    test eax, eax
    jz .cb_chk_globals
.cb_skip_vis:
    inc dword [rbx + Dsv41PackIndex.globals + Dsv41Globals.vision_skipped_count]
    mov rax, [r14 + StTensorRef.byte_len]
    add [rbx + Dsv41PackIndex.globals + Dsv41Globals.vision_skipped_bytes], rax
    xor eax, eax
    jmp .cb_ret

.cb_chk_globals:
    ; 5. Global keys: embed.*, norm.weight, head.*
    mov dword [rbx + Dsv41PackIndex.globals + Dsv41Globals.globals_loaded], 1
    mov rax, [r14 + StTensorRef.byte_len]
    add [rbx + Dsv41PackIndex.globals + Dsv41Globals.globals_bytes], rax

    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_head_dot]
    mov ecx, 5
    call st_startswith
    test eax, eax
    jz .cb_g_emb_w
    lea rdi, [rbx + Dsv41PackIndex.globals + Dsv41Globals.lm_head]
    lea rsi, [r12 + 5]
    lea rdx, [r13 - 5]
    mov rcx, r14
    call dsv41_fill_lin
    jmp .cb_ret

.cb_g_emb_w:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_embed_weight]
    mov ecx, 12
    call st_streq
    test eax, eax
    jz .cb_g_emb_s
    lea rdi, [rbx + Dsv41PackIndex.globals + Dsv41Globals.embed_weight]
    mov rsi, r14
    call dsv41_fill_dense
    xor eax, eax
    jmp .cb_ret

.cb_g_emb_s:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_embed_scales]
    mov ecx, 12
    call st_streq
    test eax, eax
    jz .cb_g_emb_b
    lea rdi, [rbx + Dsv41PackIndex.globals + Dsv41Globals.embed_scales]
    mov rsi, r14
    call dsv41_fill_dense
    xor eax, eax
    jmp .cb_ret

.cb_g_emb_b:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_embed_biases]
    mov ecx, 12
    call st_streq
    test eax, eax
    jz .cb_g_norm
    lea rdi, [rbx + Dsv41PackIndex.globals + Dsv41Globals.embed_biases]
    mov rsi, r14
    call dsv41_fill_dense
    xor eax, eax
    jmp .cb_ret

.cb_g_norm:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_norm_weight]
    mov ecx, 11
    call st_streq
    test eax, eax
    jz .cb_ok
    lea rdi, [rbx + Dsv41PackIndex.globals + Dsv41Globals.final_norm]
    mov rsi, r14
    call dsv41_fill_dense
.cb_ok:
    xor eax, eax
.cb_ret:
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; void dsv41_pack_init(Dsv41PackIndex *idx [rdi])
; Zeroes idx and sets per-layer architecture topology flags and rec_base_id.
; ============================================================================
dsv41_pack_init:
    push rbx
    mov rbx, rdi
    ; Zero entire Dsv41PackIndex (0x64300 bytes = 51296 qwords)
    xor eax, eax
    mov rcx, Dsv41PackIndex_size / 8
    rep stosq

    mov dword [rbx + Dsv41PackIndex.min_rec_bytes], 0xFFFFFFFF

    xor ecx, ecx                    ; L = 0..39
.pi_lp:
    cmp ecx, DSV41_N_LAYERS
    jae .pi_done
    mov rax, rcx
    imul rax, rax, Dsv41Layer_size
    lea r8, [rbx + Dsv41PackIndex.layers + rax]
    mov [r8 + Dsv41Layer.layer_idx], ecx
    mov eax, ecx
    imul eax, eax, DSV41_N_EXPERTS
    mov [r8 + Dsv41Layer.rec_base_id], eax

    ; compress_ratio: 0 (L<2), 2 (2<=L<20), 1 (L>=20)
    xor edx, edx
    cmp ecx, 2
    jb .pi_set_r
    mov edx, 2
    cmp ecx, 20
    jb .pi_set_r
    mov edx, 1
.pi_set_r:
    mov [r8 + Dsv41Layer.compress_ratio], edx

    ; Static layer role flags from bitmasks
    xor edx, edx
    mov r9, 1
    shl r9, cl
    mov rax, DSV41_KV_SOURCE_MASK
    test rax, r9
    jz .pi_f_idx
    or edx, DSV41_LF_KV_SOURCE
.pi_f_idx:
    mov rax, DSV41_INDEX_SOURCE_MASK
    test rax, r9
    jz .pi_f_eng
    or edx, DSV41_LF_INDEX_SOURCE
.pi_f_eng:
    mov rax, DSV41_ENGRAM_MASK
    test rax, r9
    jz .pi_f_cand
    or edx, DSV41_LF_ENGRAM
.pi_f_cand:
    cmp ecx, DSV41_CAND_SOURCE_LAYER
    jne .pi_f_store
    or edx, DSV41_LF_CAND_SOURCE
.pi_f_store:
    mov [r8 + Dsv41Layer.flags], edx
    inc ecx
    jmp .pi_lp
.pi_done:
    pop rbx
    ret

; ============================================================================
; i32 dsv41_index_shard(Dsv41PackIndex *idx [rdi], const char *path [rsi],
;                       u16 file_idx [edx], u32 shard_kind [ecx])
; ============================================================================
dsv41_index_shard:
    push rbx
    sub rsp, 80                     ; [0..63]=StShardInfo, [64..79]={idx, shard_kind}
    mov rbx, rdi
    mov [rsp + 64], rdi             ; cb_ctx.idx
    mov [rsp + 72], ecx             ; cb_ctx.shard_kind
    mov dword [rsp + 76], 0
    mov rdi, rsi                    ; path
    mov esi, edx                    ; file_idx
    lea rdx, [dsv41_index_cb]
    lea rcx, [rsp + 64]             ; &cb_ctx
    mov r8, rsp                     ; &info
    call st_parse_shard_header
    test eax, eax
    js .is_err
    mov ecx, [rsp + StShardInfo.n_pads]
    add [rbx + Dsv41PackIndex.n_pads_skipped], ecx
    xor eax, eax
    jmp .is_ret
.is_err:
    mov [rbx + Dsv41PackIndex.last_err], eax
.is_ret:
    add rsp, 80
    pop rbx
    ret

; ============================================================================
; i32 dsv41_finalize_pack(Dsv41PackIndex *idx [rdi], WsRecDesc *descs [rsi],
;                         u16 *out_file_idx [rdx], u32 *out_rec_flags [rcx])
; Validates loaded rate groups, aggregates memory totals, and populates
; WsRecDesc[L*384 + e] (3 segments: gate, up, down trellis_pm).
; ============================================================================
dsv41_finalize_pack:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 72
    mov rbx, rdi                    ; idx
    mov [rbp - 0x38], rsi           ; out_descs
    mov [rbp - 0x40], rdx           ; out_file_idx
    mov [rbp - 0x48], rcx           ; out_rec_flags

    ; Solve affine embedding bits and group_size from shapes if loaded
    mov eax, [rbx + Dsv41PackIndex.globals + Dsv41Globals.embed_weight + Dsv41DenseRef.dim1]
    test eax, eax
    jz .fp_reset_totals
    shl eax, 5                      ; dim1 * 32
    xor edx, edx
    mov ecx, DSV41_HIDDEN
    div ecx
    mov [rbx + Dsv41PackIndex.globals + Dsv41Globals.embed_bits], eax
    mov ecx, [rbx + Dsv41PackIndex.globals + Dsv41Globals.embed_scales + Dsv41DenseRef.dim1]
    test ecx, ecx
    jz .fp_reset_totals
    mov eax, DSV41_HIDDEN
    xor edx, edx
    div ecx
    mov [rbx + Dsv41PackIndex.globals + Dsv41Globals.embed_group_size], eax

.fp_reset_totals:
    mov rax, [rbx + Dsv41PackIndex.globals + Dsv41Globals.globals_bytes]
    mov [rbx + Dsv41PackIndex.total_trunk_bytes], rax
    mov qword [rbx + Dsv41PackIndex.total_scale_bytes], 0
    mov qword [rbx + Dsv41PackIndex.total_trellis_bytes], 0
    mov qword [rbx + Dsv41PackIndex.trellis_spans_total], 0
    mov qword [rbx + Dsv41PackIndex.trellis_spans_4k], 0
    mov qword [rbx + Dsv41PackIndex.trellis_spans_16k], 0
    mov dword [rbx + Dsv41PackIndex.min_rec_bytes], 0xFFFFFFFF
    mov dword [rbx + Dsv41PackIndex.max_rec_bytes], 0
    mov dword [rbx + Dsv41PackIndex.n_records_built], 0

    xor r12d, r12d                  ; L = 0..39
.fp_layer_lp:
    cmp r12d, DSV41_N_LAYERS
    jae .fp_ok
    mov rax, r12
    imul rax, rax, Dsv41Layer_size
    lea r13, [rbx + Dsv41PackIndex.layers + rax]

    mov rax, [r13 + Dsv41Layer.trunk_bytes]
    add [rbx + Dsv41PackIndex.total_trunk_bytes], rax
    mov rax, [r13 + Dsv41Layer.scale_bytes]
    add [rbx + Dsv41PackIndex.total_scale_bytes], rax
    mov rax, [r13 + Dsv41Layer.trellis_bytes]
    add [rbx + Dsv41PackIndex.total_trellis_bytes], rax

    test dword [r13 + Dsv41Layer.flags], DSV41_LF_EXPERTS_LOADED
    jz .fp_next_layer

    ; Walk rate groups 0 .. n_rate_groups - 1
    xor r14d, r14d                  ; g = 0
    xor r15d, r15d                  ; cur_e = 0
.fp_grp_lp:
    cmp r14d, [r13 + Dsv41Layer.n_rate_groups]
    jae .fp_grp_done
    mov rax, r14
    shl rax, 8
    lea r8, [r13 + Dsv41Layer.rate_groups + rax]

    ; Verify group has all 9 tensors (trellis_pm, suh, svh x gate/up/down)
    movzx eax, word [r8 + Dsv41RateGroup.flags]
    and eax, RG_F_ALL_COMPLETE
    cmp eax, RG_F_ALL_COMPLETE
    jne .fp_err_grp

    mov [r8 + Dsv41RateGroup.expert_start], r15w
    mov eax, [r13 + Dsv41Layer.rec_base_id]
    add eax, r15d
    mov [r8 + Dsv41RateGroup.rec_base_id], eax

    ; Per-expert segment lengths
    movzx eax, word [r8 + Dsv41RateGroup.n_gate]
    imul eax, eax, DSV41_TRELLIS_BYTES_PER_N
    mov [rbp - 0x50], eax           ; gate_len
    movzx eax, word [r8 + Dsv41RateGroup.n_up]
    imul eax, eax, DSV41_TRELLIS_BYTES_PER_N
    mov [rbp - 0x54], eax           ; up_len
    movzx eax, word [r8 + Dsv41RateGroup.n_dn]
    imul eax, eax, DSV41_TRELLIS_BYTES_PER_N
    mov [rbp - 0x58], eax           ; dn_len

    mov eax, [rbp - 0x50]
    add eax, [rbp - 0x54]
    add eax, [rbp - 0x58]           ; total record bytes
    cmp eax, [rbx + Dsv41PackIndex.min_rec_bytes]
    jae .fp_chk_max
    mov [rbx + Dsv41PackIndex.min_rec_bytes], eax
.fp_chk_max:
    cmp eax, [rbx + Dsv41PackIndex.max_rec_bytes]
    jbe .fp_exp_init
    mov [rbx + Dsv41PackIndex.max_rec_bytes], eax

.fp_exp_init:
    movzx ecx, word [r8 + Dsv41RateGroup.expert_count]
    xor edx, edx                    ; e_loc = 0
    mov r9, [r8 + Dsv41RateGroup.gate_tr_off]
    mov r10, [r8 + Dsv41RateGroup.up_tr_off]
    mov r11, [r8 + Dsv41RateGroup.dn_tr_off]
    or word [r8 + Dsv41RateGroup.flags], RG_F_ALL_4K | RG_F_ALL_16K

.fp_exp_lp:
    cmp edx, ecx
    jae .fp_exp_done
    ; rec_id = L*384 + cur_e + e_loc
    mov eax, [r8 + Dsv41RateGroup.rec_base_id]
    add eax, edx
    mov [rbp - 0x5C], eax           ; rec_id

    ; Check 4K and 16K alignment of all 3 spans (gate=r9, up=r10, dn=r11)
    add qword [rbx + Dsv41PackIndex.trellis_spans_total], 3
    mov edi, WS_REC_ODIRECT_ALIGNED

    ; Segment 0 (gate)
    test r9, DSV41_PAGE_MASK
    jnz .al0_no4k
    inc qword [rbx + Dsv41PackIndex.trellis_spans_4k]
    test r9, DSV41_ST_MASK_16K
    jnz .al0_no16k
    inc qword [rbx + Dsv41PackIndex.trellis_spans_16k]
    jmp .al1
.al0_no4k:
    xor edi, edi
    and word [r8 + Dsv41RateGroup.flags], ~RG_F_ALL_4K
.al0_no16k:
    and word [r8 + Dsv41RateGroup.flags], ~RG_F_ALL_16K

.al1:
    ; Segment 1 (up)
    test r10, DSV41_PAGE_MASK
    jnz .al1_no4k
    inc qword [rbx + Dsv41PackIndex.trellis_spans_4k]
    test r10, DSV41_ST_MASK_16K
    jnz .al1_no16k
    inc qword [rbx + Dsv41PackIndex.trellis_spans_16k]
    jmp .al2
.al1_no4k:
    xor edi, edi
    and word [r8 + Dsv41RateGroup.flags], ~RG_F_ALL_4K
.al1_no16k:
    and word [r8 + Dsv41RateGroup.flags], ~RG_F_ALL_16K

.al2:
    ; Segment 2 (down)
    test r11, DSV41_PAGE_MASK
    jnz .al2_no4k
    inc qword [rbx + Dsv41PackIndex.trellis_spans_4k]
    test r11, DSV41_ST_MASK_16K
    jnz .al2_no16k
    inc qword [rbx + Dsv41PackIndex.trellis_spans_16k]
    jmp .al_done
.al2_no4k:
    xor edi, edi
    and word [r8 + Dsv41RateGroup.flags], ~RG_F_ALL_4K
.al2_no16k:
    and word [r8 + Dsv41RateGroup.flags], ~RG_F_ALL_16K

.al_done:
    ; Write WsRecDesc if out_descs != NULL
    mov rsi, [rbp - 0x38]
    test rsi, rsi
    jz .fp_opt_fidx
    mov eax, [rbp - 0x5C]
    shl rax, 6                      ; rec_id * 64 (WsRecDesc_size)
    add rsi, rax
    mov [rsi + WsRecDesc.seg_off + 0], r9
    mov [rsi + WsRecDesc.seg_off + 8], r10
    mov [rsi + WsRecDesc.seg_off + 16], r11
    mov qword [rsi + WsRecDesc.seg_off + 24], 0
    mov eax, [rbp - 0x50]
    mov [rsi + WsRecDesc.seg_len + 0], eax
    mov dword [rsi + WsRecDesc.seg_dst_off + 0], 0
    mov [rsi + WsRecDesc.seg_dst_off + 4], eax
    mov edi, [rbp - 0x54]
    mov [rsi + WsRecDesc.seg_len + 4], edi
    add eax, edi
    mov [rsi + WsRecDesc.seg_dst_off + 8], eax
    mov eax, [rbp - 0x58]
    mov [rsi + WsRecDesc.seg_len + 8], eax
    mov dword [rsi + WsRecDesc.seg_len + 12], 0
    mov dword [rsi + WsRecDesc.seg_dst_off + 12], 0

.fp_opt_fidx:
    mov rsi, [rbp - 0x40]
    test rsi, rsi
    jz .fp_opt_flags
    mov eax, [rbp - 0x5C]
    movzx edi, word [r8 + Dsv41RateGroup.file_idx]
    mov [rsi + rax*2], di

.fp_opt_flags:
    mov rsi, [rbp - 0x48]
    test rsi, rsi
    jz .fp_exp_next
    mov eax, WS_REC_ODIRECT_ALIGNED
    mov rdi, r9
    or rdi, r10
    or rdi, r11
    test rdi, DSV41_PAGE_MASK
    jz .fp_fl_store
    xor eax, eax
.fp_fl_store:
    mov edi, [rbp - 0x5C]
    mov [rsi + rdi*4], eax

.fp_exp_next:
    inc dword [rbx + Dsv41PackIndex.n_records_built]
    mov eax, [rbp - 0x50]
    add r9, rax
    mov eax, [rbp - 0x54]
    add r10, rax
    mov eax, [rbp - 0x58]
    add r11, rax
    inc edx
    jmp .fp_exp_lp

.fp_exp_done:
    add r15d, ecx
    inc r14d
    jmp .fp_grp_lp

.fp_grp_done:
    mov [r13 + Dsv41Layer.total_experts], r15d
    cmp r15d, DSV41_N_EXPERTS
    jne .fp_err_geo

.fp_next_layer:
    inc r12d
    jmp .fp_layer_lp

.fp_ok:
    xor eax, eax
    jmp .fp_ret
.fp_err_grp:
    mov eax, DSV41_ERR_GROUP
    mov [rbx + Dsv41PackIndex.last_err], eax
    jmp .fp_ret
.fp_err_geo:
    mov eax, DSV41_ERR_GEOMETRY
    mov [rbx + Dsv41PackIndex.last_err], eax
.fp_ret:
    add rsp, 72
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; Internal: st_join_path(dst [rdi], dir [rsi], suffix [rdx]) -> void
; Copies dir + "/" + suffix + NUL into dst (max 511 chars).
; ============================================================================
st_join_path:
    xor ecx, ecx
.jp_d:
    mov al, [rsi + rcx]
    test al, al
    jz .jp_slash
    cmp ecx, 400
    jae .jp_slash
    mov [rdi + rcx], al
    inc ecx
    jmp .jp_d
.jp_slash:
    test ecx, ecx
    jz .jp_s
    cmp byte [rdi + rcx - 1], '/'
    je .jp_s
    mov byte [rdi + rcx], '/'
    inc ecx
.jp_s:
    xor r8d, r8d
.jp_slp:
    mov al, [rdx + r8]
    mov [rdi + rcx], al
    test al, al
    jz .jp_done
    inc ecx
    inc r8d
    cmp ecx, 511
    jb .jp_slp
    mov byte [rdi + 511], 0
.jp_done:
    ret

; ============================================================================
; Internal: st_join_layer_path(dst [rdi], dir [rsi], pfx [rdx], L [ecx])
; Builds "<dir>/<pfx><DD>.safetensors".
; ============================================================================
st_join_layer_path:
    push rbx
    push r12
    mov rbx, rdi
    mov r12d, ecx
    call st_join_path
    ; Find end of dst
    mov rdi, rbx
    xor ecx, ecx
.jlp_end:
    cmp byte [rdi + rcx], 0
    je .jlp_digits
    inc ecx
    jmp .jlp_end
.jlp_digits:
    ; Two decimal digits for L (00..39)
    mov eax, r12d
    xor edx, edx
    mov r8d, 10
    div r8d
    add al, '0'
    add dl, '0'
    mov [rdi + rcx + 0], al
    mov [rdi + rcx + 1], dl
    add rcx, 2
    ; Append ".safetensors"
    lea rsi, [str_dot_st]
    xor r8d, r8d
.jlp_ext:
    mov al, [rsi + r8]
    mov [rdi + rcx], al
    test al, al
    jz .jlp_done
    inc rcx
    inc r8
    jmp .jlp_ext
.jlp_done:
    pop r12
    pop rbx
    ret

; ============================================================================
; i32 dsv41_scan_pack_dir(Dsv41PackIndex *idx [rdi], const char *dir [rsi],
;                         WsRecDesc *out_descs [rdx], u16 *out_file_idx [rcx],
;                         u32 *out_rec_flags [r8])
; Scans all present shards in dir and finalizes the pack index.
; Missing shards (ENOENT/open error) are skipped; malformed shards fail.
; ============================================================================
dsv41_scan_pack_dir:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 568                    ; 512 B path buf + saved args (16B-aligned)
    mov rbx, rdi                    ; idx
    mov r12, rsi                    ; dir
    mov [rbp - 0x38], rdx           ; out_descs
    mov [rbp - 0x40], rcx           ; out_file_idx
    mov [rbp - 0x48], r8            ; out_rec_flags

    mov rdi, rbx
    call dsv41_pack_init

    ; 1. model-globals.safetensors (file_idx = 80)
    lea rdi, [rsp]
    mov rsi, r12
    lea rdx, [str_fn_globals]
    call st_join_path
    mov rdi, rbx
    lea rsi, [rsp]
    mov edx, 80
    mov ecx, DSV41_SHARD_GLOBALS
    call dsv41_index_shard
    test eax, eax
    jns .spd_trunks
    cmp eax, DSV41_ERR_OPEN
    jne .spd_ret

.spd_trunks:
    ; 2. model-trunk-00..39.safetensors (file_idx = 40 + L)
    xor r13d, r13d
.spd_tr_lp:
    cmp r13d, DSV41_N_LAYERS
    jae .spd_layers
    lea rdi, [rsp]
    mov rsi, r12
    lea rdx, [str_pfx_trunk]
    mov ecx, r13d
    call st_join_layer_path
    mov rdi, rbx
    lea rsi, [rsp]
    lea edx, [r13d + 40]
    mov ecx, DSV41_SHARD_TRUNK
    call dsv41_index_shard
    test eax, eax
    jns .spd_tr_nxt
    cmp eax, DSV41_ERR_OPEN
    jne .spd_ret
.spd_tr_nxt:
    inc r13d
    jmp .spd_tr_lp

.spd_layers:
    ; 3. model-layer-00..39.safetensors (file_idx = L)
    xor r13d, r13d
.spd_ly_lp:
    cmp r13d, DSV41_N_LAYERS
    jae .spd_engram
    lea rdi, [rsp]
    mov rsi, r12
    lea rdx, [str_pfx_layer]
    mov ecx, r13d
    call st_join_layer_path
    mov rdi, rbx
    lea rsi, [rsp]
    mov edx, r13d
    mov ecx, DSV41_SHARD_EXPERT
    call dsv41_index_shard
    test eax, eax
    jns .spd_ly_nxt
    cmp eax, DSV41_ERR_OPEN
    jne .spd_ret
.spd_ly_nxt:
    inc r13d
    jmp .spd_ly_lp

.spd_engram:
    ; 4. engram-model-00047-of-00048.safetensors (file_idx = 81)
    lea rdi, [rsp]
    mov rsi, r12
    lea rdx, [str_fn_engram0]
    call st_join_path
    mov rdi, rbx
    lea rsi, [rsp]
    mov edx, 81
    mov ecx, DSV41_SHARD_ENGRAM
    call dsv41_index_shard
    test eax, eax
    jns .spd_eng1
    cmp eax, DSV41_ERR_OPEN
    jne .spd_ret

.spd_eng1:
    ; 5. engram-model-00048-of-00048.safetensors (file_idx = 82)
    lea rdi, [rsp]
    mov rsi, r12
    lea rdx, [str_fn_engram1]
    call st_join_path
    mov rdi, rbx
    lea rsi, [rsp]
    mov edx, 82
    mov ecx, DSV41_SHARD_ENGRAM
    call dsv41_index_shard
    test eax, eax
    jns .spd_mtp_trunks
    cmp eax, DSV41_ERR_OPEN
    jne .spd_ret

.spd_mtp_trunks:
    ; 6. model-mtp-trunk-0..2.safetensors (file_idx = 83 + S)
    xor r13d, r13d
.spd_mt_lp:
    cmp r13d, DSV41_N_MTP
    jae .spd_mtp_experts
    lea rdi, [rsp]
    mov rsi, r12
    lea rdx, [str_pfx_mtp_trunk]
    mov ecx, r13d
    call st_join_1digit_path
    mov rdi, rbx
    lea rsi, [rsp]
    lea edx, [r13d + 83]
    mov ecx, DSV41_SHARD_MTP_TRUNK
    call dsv41_index_shard
    test eax, eax
    jns .spd_mt_nxt
    cmp eax, DSV41_ERR_OPEN
    jne .spd_ret
.spd_mt_nxt:
    inc r13d
    jmp .spd_mt_lp

.spd_mtp_experts:
    ; 7. model-mtp-0..2.safetensors (file_idx = 86 + S)
    xor r13d, r13d
.spd_me_lp:
    cmp r13d, DSV41_N_MTP
    jae .spd_fin
    lea rdi, [rsp]
    mov rsi, r12
    lea rdx, [str_pfx_mtp_exp]
    mov ecx, r13d
    call st_join_1digit_path
    mov rdi, rbx
    lea rsi, [rsp]
    lea edx, [r13d + 86]
    mov ecx, DSV41_SHARD_MTP_EXPERT
    call dsv41_index_shard
    test eax, eax
    jns .spd_me_nxt
    cmp eax, DSV41_ERR_OPEN
    jne .spd_ret
.spd_me_nxt:
    inc r13d
    jmp .spd_me_lp

.spd_fin:
    mov rdi, rbx
    mov rsi, [rbp - 0x38]
    mov rdx, [rbp - 0x40]
    mov rcx, [rbp - 0x48]
    call dsv41_finalize_pack

.spd_ret:
    add rsp, 568
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ============================================================================
; Internal: st_join_1digit_path(dst [rdi], dir [rsi], pfx [rdx], idx [ecx])
; Builds "<dir>/<pfx><0..9>.safetensors"
; ============================================================================
st_join_1digit_path:
    push rbx
    push r12
    mov rbx, rdi
    mov r12d, ecx
    call st_join_path
    mov rdi, rbx
    xor ecx, ecx
.s1_end:
    cmp byte [rdi + rcx], 0
    je .s1_dig
    inc ecx
    jmp .s1_end
.s1_dig:
    mov al, r12b
    add al, '0'
    mov [rdi + rcx], al
    inc ecx
    lea rsi, [str_dot_st]
    xor r8d, r8d
.s1_ext:
    mov al, [rsi + r8]
    mov [rdi + rcx], al
    test al, al
    jz .s1_done
    inc ecx
    inc r8d
    jmp .s1_ext
.s1_done:
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: dsv41_handle_mtp_key(idx [rdi], key [rsi], key_len [rdx],
;                                ref [rcx], info [r8]) -> i32
; Parses mtp.<S>.<suffix> for DSpark trunk, head/markov/conf, and 128-expert
; PAIR1 switch_mlp shards into idx->dspark.
; ============================================================================
dsv41_handle_mtp_key:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov rbx, rdi                    ; idx
    mov r12, rsi                    ; key
    mov r13, rdx                    ; key_len
    mov r14, rcx                    ; ref
    mov [rsp + 24], r8              ; info

    ; Skip "mtp." (4)
    add r12, 4
    sub r13, 4
    mov rdi, r12
    mov rsi, r13
    mov dl, '.'
    lea rcx, [rsp + 0]
    call st_parse_dec_until
    test rax, rax
    jz .mk_ok
    add r12, rax
    sub r13, rax
    mov rax, [rsp + 0]
    cmp rax, DSV41_N_MTP
    jae .mk_err_geo
    mov [rsp + 8], eax              ; S (0..2)

    ; r15 = &idx->dspark.stages[S]
    imul rax, rax, Dsv41Layer_size
    lea r15, [rbx + Dsv41PackIndex.dspark + Dsv41DsparkIndex.stages + rax]

    ; Check if routed expert key: "mlp.switch_mlp." (15)
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_mlp_switch]
    mov ecx, 15
    call st_startswith
    test eax, eax
    jnz .mk_expert

    ; Trunk / head / markov / confidence key
    mov ecx, [rsp + 8]
    mov eax, 1
    shl eax, cl
    or [rbx + Dsv41PackIndex.dspark + Dsv41DsparkIndex.loaded_mtp_trunk_mask], eax
    mov rax, [r14 + StTensorRef.byte_len]
    add [rbx + Dsv41PackIndex.dspark + Dsv41DsparkIndex.total_mtp_trunk_bytes], rax

    ; Special DSpark keys on stage 0 / stage 2
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_mtp_main_proj]
    mov ecx, 10
    call st_startswith
    test eax, eax
    jz .mk_chk_mnorm
    lea rdi, [rbx + Dsv41PackIndex.dspark + Dsv41DsparkIndex.main_proj]
    lea rsi, [r12 + 10]
    lea rdx, [r13 - 10]
    mov rcx, r14
    call dsv41_fill_lin
    jmp .mk_ret

.mk_chk_mnorm:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_mtp_main_norm]
    mov ecx, 16
    call st_streq
    test eax, eax
    jz .mk_chk_fnorm
    lea rdi, [rbx + Dsv41PackIndex.dspark + Dsv41DsparkIndex.main_norm]
    mov rsi, r14
    call dsv41_fill_dense
    jmp .mk_ok

.mk_chk_fnorm:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_norm_weight]
    mov ecx, 11
    call st_streq
    test eax, eax
    jz .mk_chk_m_emb
    lea rdi, [rbx + Dsv41PackIndex.dspark + Dsv41DsparkIndex.final_norm]
    mov rsi, r14
    call dsv41_fill_dense
    jmp .mk_ok

.mk_chk_m_emb:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_mtp_mk_emb]
    mov ecx, 24
    call st_streq
    test eax, eax
    jz .mk_chk_m_head
    lea rdi, [rbx + Dsv41PackIndex.dspark + Dsv41DsparkIndex.markov_embed]
    mov rsi, r14
    call dsv41_fill_dense
    jmp .mk_ok

.mk_chk_m_head:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_mtp_mk_head]
    mov ecx, 23
    call st_streq
    test eax, eax
    jz .mk_chk_conf
    lea rdi, [rbx + Dsv41PackIndex.dspark + Dsv41DsparkIndex.markov_head]
    mov rsi, r14
    call dsv41_fill_dense
    jmp .mk_ok

.mk_chk_conf:
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_mtp_conf]
    mov ecx, 27
    call st_streq
    test eax, eax
    jz .mk_stage_dense
    lea rdi, [rbx + Dsv41PackIndex.dspark + Dsv41DsparkIndex.conf_proj]
    mov rsi, r14
    call dsv41_fill_dense
    jmp .mk_ok

.mk_stage_dense:
    ; Reuse tbl_dense_suffixes into r15 (Dsv41Layer)
    lea r8, [tbl_dense_suffixes]
    mov [rsp + 16], r8
.mk_dlp:
    mov r8, [rsp + 16]
    movsxd rdx, dword [r8 + 0]
    test rdx, rdx
    jz .mk_stage_lin
    lea rax, [tbl_dense_suffixes]
    add rdx, rax
    mov ecx, [r8 + 4]
    mov rdi, r12
    mov rsi, r13
    call st_streq
    test eax, eax
    jnz .mk_match_d
    add qword [rsp + 16], 16
    jmp .mk_dlp
.mk_match_d:
    mov r8, [rsp + 16]
    mov eax, [r8 + 8]
    lea rdi, [r15 + rax]
    mov rsi, r14
    call dsv41_fill_dense
    jmp .mk_ok

.mk_stage_lin:
    lea r8, [tbl_lin_prefixes]
    mov [rsp + 16], r8
.mk_llp:
    mov r8, [rsp + 16]
    movsxd rdx, dword [r8 + 0]
    test rdx, rdx
    jz .mk_ok
    lea rax, [tbl_lin_prefixes]
    add rdx, rax
    mov ecx, [r8 + 4]
    mov rdi, r12
    mov rsi, r13
    call st_startswith
    test eax, eax
    jnz .mk_match_l
    add qword [rsp + 16], 16
    jmp .mk_llp
.mk_match_l:
    mov r8, [rsp + 16]
    mov ecx, [r8 + 4]
    mov eax, [r8 + 8]
    lea rdi, [r15 + rax]
    lea rsi, [r12 + rcx]
    mov rdx, r13
    sub rdx, rcx
    mov rcx, r14
    call dsv41_fill_lin
    jmp .mk_ret

.mk_expert:
    ; Parse mlp.switch_mlp.<gate|up|down>_proj.g0.<trellis_pm|suh|svh>
    add r12, 15
    sub r13, 15
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_gate_proj_dot]
    mov ecx, 10
    call st_startswith
    test eax, eax
    jnz .mke_p0
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_up_proj_dot]
    mov ecx, 8
    call st_startswith
    test eax, eax
    jnz .mke_p1
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_down_proj_dot]
    mov ecx, 10
    call st_startswith
    test eax, eax
    jz .mk_ok
    mov dword [rsp + 40], 2
    add r12, 10
    sub r13, 10
    jmp .mke_grp
.mke_p0:
    mov dword [rsp + 40], 0
    add r12, 10
    sub r13, 10
    jmp .mke_grp
.mke_p1:
    mov dword [rsp + 40], 1
    add r12, 8
    sub r13, 8

.mke_grp:
    ; Expect "g<G>." (currently g0)
    cmp r13, 3
    jb .mk_err_geo
    cmp byte [r12], 'g'
    jne .mk_err_geo
    inc r12
    dec r13
    mov rdi, r12
    mov rsi, r13
    mov dl, '.'
    lea rcx, [rsp + 32]
    call st_parse_dec_until
    test rax, rax
    jz .mk_err_geo
    add r12, rax
    sub r13, rax
    cmp qword [rsp + 32], 0
    jne .mk_err_geo

    mov ecx, [rsp + 8]
    mov eax, 1
    shl eax, cl
    or [rbx + Dsv41PackIndex.dspark + Dsv41DsparkIndex.loaded_mtp_expert_mask], eax
    mov rax, [r14 + StTensorRef.byte_len]
    add [rbx + Dsv41PackIndex.dspark + Dsv41DsparkIndex.total_mtp_expert_bytes], rax

    mov dword [r15 + Dsv41Layer.n_rate_groups], 1
    mov dword [r15 + Dsv41Layer.total_experts], DSV41_DSPARK_EXPERTS
    lea rdx, [r15 + Dsv41Layer.rate_groups]
    mov [rsp + 16], rdx             ; rg0*
    mov word [rdx + Dsv41RateGroup.expert_start], 0
    mov word [rdx + Dsv41RateGroup.expert_count], DSV41_DSPARK_EXPERTS

    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_trellis_pm]
    mov ecx, 10
    call st_streq
    test eax, eax
    jnz .mke_tr
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_suh]
    mov ecx, 3
    call st_streq
    test eax, eax
    jnz .mke_suh
    mov rdi, r12
    mov rsi, r13
    lea rdx, [str_svh]
    mov ecx, 3
    call st_streq
    test eax, eax
    jnz .mke_svh
    jmp .mk_ok

.mke_tr:
    mov rdx, [rsp + 16]
    mov rcx, [r14 + StTensorRef.shape + 32] ; rate_n (32)
    mov rax, [r14 + StTensorRef.file_off]
    mov r8,  [r14 + StTensorRef.byte_len]
    mov r9d, [rsp + 40]
    cmp r9d, 0
    je .mke_tg
    cmp r9d, 1
    je .mke_tu
    mov [rdx + Dsv41RateGroup.dn_tr_off], rax
    mov [rdx + Dsv41RateGroup.dn_tr_len], r8
    mov [rdx + Dsv41RateGroup.n_dn], cx
    or word [rdx + Dsv41RateGroup.flags], RG_F_DN_TR
    jmp .mk_ok
.mke_tg:
    mov [rdx + Dsv41RateGroup.gate_tr_off], rax
    mov [rdx + Dsv41RateGroup.gate_tr_len], r8
    mov [rdx + Dsv41RateGroup.n_gate], cx
    or word [rdx + Dsv41RateGroup.flags], RG_F_GATE_TR
    jmp .mk_ok
.mke_tu:
    mov [rdx + Dsv41RateGroup.up_tr_off], rax
    mov [rdx + Dsv41RateGroup.up_tr_len], r8
    mov [rdx + Dsv41RateGroup.n_up], cx
    or word [rdx + Dsv41RateGroup.flags], RG_F_UP_TR
    jmp .mk_ok

.mke_suh:
    mov rdx, [rsp + 16]
    mov rax, [r14 + StTensorRef.file_off]
    mov r8,  [r14 + StTensorRef.byte_len]
    mov r9d, [rsp + 40]
    cmp r9d, 0
    je .mke_sg
    cmp r9d, 1
    je .mke_su
    mov [rdx + Dsv41RateGroup.dn_suh_off], rax
    mov [rdx + Dsv41RateGroup.dn_suh_len], r8d
    or word [rdx + Dsv41RateGroup.flags], RG_F_DN_SUH
    jmp .mk_ok
.mke_sg:
    mov [rdx + Dsv41RateGroup.gate_suh_off], rax
    mov [rdx + Dsv41RateGroup.gate_suh_len], r8d
    or word [rdx + Dsv41RateGroup.flags], RG_F_GATE_SUH
    jmp .mk_ok
.mke_su:
    mov [rdx + Dsv41RateGroup.up_suh_off], rax
    mov [rdx + Dsv41RateGroup.up_suh_len], r8d
    or word [rdx + Dsv41RateGroup.flags], RG_F_UP_SUH
    jmp .mk_ok

.mke_svh:
    mov rdx, [rsp + 16]
    mov rax, [r14 + StTensorRef.file_off]
    mov r8,  [r14 + StTensorRef.byte_len]
    mov r9d, [rsp + 40]
    cmp r9d, 0
    je .mke_vg
    cmp r9d, 1
    je .mke_vu
    mov [rdx + Dsv41RateGroup.dn_svh_off], rax
    mov [rdx + Dsv41RateGroup.dn_svh_len], r8d
    or word [rdx + Dsv41RateGroup.flags], RG_F_DN_SVH
    jmp .mk_ok
.mke_vg:
    mov [rdx + Dsv41RateGroup.gate_svh_off], rax
    mov [rdx + Dsv41RateGroup.gate_svh_len], r8d
    or word [rdx + Dsv41RateGroup.flags], RG_F_GATE_SVH
    jmp .mk_ok
.mke_vu:
    mov [rdx + Dsv41RateGroup.up_svh_off], rax
    mov [rdx + Dsv41RateGroup.up_svh_len], r8d
    or word [rdx + Dsv41RateGroup.flags], RG_F_UP_SVH

.mk_ok:
    xor eax, eax
    jmp .mk_ret
.mk_err_geo:
    mov eax, DSV41_ERR_GEOMETRY
.mk_ret:
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Read-only string literals and dispatch tables
; ============================================================================
section .rodata

str_metadata:       db "__metadata__"
str_tile_order:     db "tile_order"
str_pair_major:     db "pair_major"
str_format:         db "format"
str_stq:            db "stq"
str_codebook:       db "codebook"
str_pair1:          db "pair1"
str_spec1:          db "spec1"
str_k:              db "k"
str_window:         db "window"
str_dtype:          db "dtype"
str_shape:          db "shape"
str_data_offsets:   db "data_offsets"

str_trellis_pm:     db "trellis_pm"
str_trellis:        db "trellis"
str_suh:            db "suh"
str_svh:            db "svh"
str_weight:         db "weight"
str_scale:          db "scale"

str_model_layers:   db "model.layers."
str_mlp_switch:     db "mlp.switch_mlp."
str_gate_proj_dot:  db "gate_proj."
str_up_proj_dot:    db "up_proj."
str_down_proj_dot:  db "down_proj."
str_layers_dot:     db "layers."
str_mtp_dot:        db "mtp."
str_vision_dot:     db "vision."
str_aligner_dot:    db "aligner."
str_image_us:       db "image_"
str_head_dot:       db "head."
str_embed_weight:   db "embed.weight"
str_embed_scales:   db "embed.scales"
str_embed_biases:   db "embed.biases"
str_norm_weight:    db "norm.weight"
str_engram_embed_w: db "engram.embed.weight"
str_engram_embed_s: db "engram.embed.scale"

str_fn_globals:     db "model-globals.safetensors", 0
str_pfx_trunk:      db "model-trunk-", 0
str_pfx_layer:      db "model-layer-", 0
str_dot_st:         db ".safetensors", 0
str_fn_engram0:     db "engram-model-00047-of-00048.safetensors", 0
str_fn_engram1:     db "engram-model-00048-of-00048.safetensors", 0
str_pfx_mtp_trunk:  db "model-mtp-trunk-", 0
str_pfx_mtp_exp:    db "model-mtp-", 0
str_mtp_main_proj:  db "main_proj."
str_mtp_main_norm:  db "main_norm.weight"
str_mtp_mk_emb:     db "markov_head.embed.weight"
str_mtp_mk_head:    db "markov_head.head.weight"
str_mtp_conf:       db "confidence_head.proj.weight"

; Dense suffix strings
s_attn_norm:        db "attn_norm.weight"
s_ffn_norm:         db "ffn_norm.weight"
s_q_norm:           db "attn.q_norm.weight"
s_kv_norm:          db "attn.kv_norm.weight"
s_attn_sink:        db "attn.attn_sink"
s_hc_attn_fn:       db "hc_attn_fn"
s_hc_attn_scale:    db "hc_attn_scale"
s_hc_attn_base:     db "hc_attn_base"
s_hc_ffn_fn:        db "hc_ffn_fn"
s_hc_ffn_scale:     db "hc_ffn_scale"
s_hc_ffn_base:      db "hc_ffn_base"
s_gate_weight:      db "ffn.gate.weight"
s_gate_bias:        db "ffn.gate.bias"
s_gate_bias_vl:     db "ffn.gate.bias_vl"
s_comp_norm:        db "attn.compressor.norm.weight"
s_idx_k_norm:       db "attn.indexer.k_norm.weight"
s_engram_q_w:       db "engram.q_weight"
s_engram_k_w:       db "engram.k_weight"

; Linear prefix strings (with trailing dot)
p_wq_a:             db "attn.wq_a."
p_wq_b:             db "attn.wq_b."
p_wkv:              db "attn.wkv."
p_wo_a:             db "attn.wo_a."
p_wo_b:             db "attn.wo_b."
p_shexp_w1:         db "ffn.shared_experts.w1."
p_shexp_w3:         db "ffn.shared_experts.w3."
p_shexp_w2:         db "ffn.shared_experts.w2."
p_comp_wkv:         db "attn.compressor.wkv."
p_comp_wgate:       db "attn.compressor.wgate."
p_idx_wq_b:         db "attn.indexer.wq_b."
p_idx_wk:           db "attn.indexer.wk."
p_idx_wproj:        db "attn.indexer.weights_proj."
p_engram_wkv:       db "engram.wkv."

align 8
tbl_dense_suffixes:
    dd s_attn_norm     - tbl_dense_suffixes, 16, Dsv41Layer.attn_norm,     0
    dd s_ffn_norm      - tbl_dense_suffixes, 15, Dsv41Layer.ffn_norm,      0
    dd s_q_norm        - tbl_dense_suffixes, 18, Dsv41Layer.q_norm,        0
    dd s_kv_norm       - tbl_dense_suffixes, 19, Dsv41Layer.kv_norm,       0
    dd s_attn_sink     - tbl_dense_suffixes, 14, Dsv41Layer.attn_sink,     0
    dd s_hc_attn_fn    - tbl_dense_suffixes, 10, Dsv41Layer.hc_attn_fn,    0
    dd s_hc_attn_scale - tbl_dense_suffixes, 13, Dsv41Layer.hc_attn_scale, 0
    dd s_hc_attn_base  - tbl_dense_suffixes, 12, Dsv41Layer.hc_attn_base,  0
    dd s_hc_ffn_fn     - tbl_dense_suffixes,  9, Dsv41Layer.hc_ffn_fn,     0
    dd s_hc_ffn_scale  - tbl_dense_suffixes, 12, Dsv41Layer.hc_ffn_scale,  0
    dd s_hc_ffn_base   - tbl_dense_suffixes, 11, Dsv41Layer.hc_ffn_base,   0
    dd s_gate_weight   - tbl_dense_suffixes, 15, Dsv41Layer.gate_weight,   0
    dd s_gate_bias     - tbl_dense_suffixes, 13, Dsv41Layer.gate_bias,     0
    dd s_gate_bias_vl  - tbl_dense_suffixes, 16, Dsv41Layer.gate_bias_vl,  0
    dd s_comp_norm     - tbl_dense_suffixes, 27, Dsv41Layer.comp_norm,     0
    dd s_idx_k_norm    - tbl_dense_suffixes, 26, Dsv41Layer.idx_k_norm,    0
    dd s_engram_q_w    - tbl_dense_suffixes, 15, Dsv41Layer.engram_q_weight, 0
    dd s_engram_k_w    - tbl_dense_suffixes, 15, Dsv41Layer.engram_k_weight, 0
    dd 0, 0, 0, 0

align 8
tbl_lin_prefixes:
    dd p_wq_a       - tbl_lin_prefixes, 10, Dsv41Layer.wq_a,             0
    dd p_wq_b       - tbl_lin_prefixes, 10, Dsv41Layer.wq_b,             0
    dd p_wkv        - tbl_lin_prefixes,  9, Dsv41Layer.wkv,              0
    dd p_wo_a       - tbl_lin_prefixes, 10, Dsv41Layer.wo_a,             0
    dd p_wo_b       - tbl_lin_prefixes, 10, Dsv41Layer.wo_b,             0
    dd p_shexp_w1   - tbl_lin_prefixes, 22, Dsv41Layer.shexp_w1,         0
    dd p_shexp_w3   - tbl_lin_prefixes, 22, Dsv41Layer.shexp_w3,         0
    dd p_shexp_w2   - tbl_lin_prefixes, 22, Dsv41Layer.shexp_w2,         0
    dd p_comp_wkv   - tbl_lin_prefixes, 20, Dsv41Layer.comp_wkv,         0
    dd p_comp_wgate - tbl_lin_prefixes, 22, Dsv41Layer.comp_wgate,       0
    dd p_idx_wq_b   - tbl_lin_prefixes, 18, Dsv41Layer.idx_wq_b,         0
    dd p_idx_wk     - tbl_lin_prefixes, 16, Dsv41Layer.idx_wk,           0
    dd p_idx_wproj  - tbl_lin_prefixes, 26, Dsv41Layer.idx_weights_proj, 0
    dd p_engram_wkv - tbl_lin_prefixes, 11, Dsv41Layer.engram_wkv,       0
    dd 0, 0, 0, 0

section .note.GNU-stack noalloc noexec nowrite progbits
