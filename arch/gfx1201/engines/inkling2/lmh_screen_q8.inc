; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/lmh_screen_q8.inc
; Load-time 2-bit Lloyd-Max LM-head screen builder from Q8_0 weights.
;
; build_lmh_screen_q8(rdi = dst_w2bit, rsi = src_q8_0, edx = n_rows)
;   System V ABI (preserves rbx, rbp, r12-r15).
;   Reads Q8_0 rows (72 blocks x 34 B = 2448 B/row, K = 2304) and packs
;   1563 chunks x 18 groups of 128 elements (4352 B/group, 78336 B/chunk):
;     +0..+255     : f16 scales[128]
;     +256..+2303  : codes_lo[128] (u32x4 per row, elements 0..63)
;     +2304..+4351 : codes_hi[128] (u32x4 per row, elements 64..127)
;   Rows >= n_rows up to 200064 are zero-padded.
;   Bit packing per 16-element word: element 4*q + b at bit 8*b + 2*q.
; ============================================================================

section .rodata
align 16
lmh_q8_shifts:      dd 0, 2, 4, 6
align 4
lmh_q8_inv128:      dd 0x3C000000           ; 1.0f / 128.0f
lmh_q8_lloyd:       dd 0x3F7EE632           ; 0.9957f
lmh_q8_one_half:    dd 0x3FC00000           ; 1.5f
lmh_q8_sign_bit:    dd 0x80000000

section .text
global build_lmh_screen_q8
build_lmh_screen_q8:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 552                            ; 512 B aligned float w[128] + pad

    mov r12, rdi                            ; dst chunk base
    mov r13, rsi                            ; src Q8_0 cursor
    mov r14d, edx                           ; n_rows (200058)
    xor r15d, r15d                          ; chunk c = 0..1562

.chunk_lp:
    cmp r15d, 1563
    jae .all_done

    xor ebx, ebx                            ; r = 0..127 within chunk
.row_lp:
    mov eax, r15d
    shl eax, 7
    add eax, ebx                            ; global_row = c*128 + r
    cmp eax, r14d
    jae .zero_row

    xor ebp, ebp                            ; g = 0..17
.grp_lp:
    ; grp_base = dst_chunk + g * 4352
    imul rax, rbp, 4352
    lea r8, [r12 + rax]

    ; Dequantize 4 Q8_0 blocks (128 floats) into [rsp] and sum squares in ymm7
    vxorps ymm7, ymm7, ymm7
    xor ecx, ecx                            ; j = 0..3
.dq_blk:
    movzx eax, word [r13]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vbroadcastss ymm6, xmm6

    mov r9d, ecx
    shl r9d, 5                              ; j * 32 float offset in w_buf
    xor edx, edx                            ; k = 0..3 (8 elems each)
.dq_sub:
    vpmovsxbd ymm0, qword [r13 + 2 + rdx*8]
    vcvtdq2ps ymm0, ymm0
    vmulps ymm0, ymm0, ymm6
    lea r10d, [r9d + edx*8]
    vmovups [rsp + r10*4], ymm0
    vmulps ymm1, ymm0, ymm0
    vaddps ymm7, ymm7, ymm1
    inc edx
    cmp edx, 4
    jb .dq_sub

    add r13, 34
    inc ecx
    cmp ecx, 4
    jb .dq_blk

    ; Horizontal sum ymm7 -> xmm7 (ss)
    vextractf128 xmm0, ymm7, 1
    vaddps xmm7, xmm7, xmm0
    vhaddps xmm7, xmm7, xmm7
    vhaddps xmm7, xmm7, xmm7

    ; Initial scale = sqrt(ss / 128.0f) * 0.9957f
    vmulss xmm7, xmm7, [rel lmh_q8_inv128]
    vsqrtss xmm7, xmm7, xmm7
    vmulss xmm7, xmm7, [rel lmh_q8_lloyd]

    vxorps xmm0, xmm0, xmm0
    vucomiss xmm7, xmm0
    jbe .zero_grp

    ; One Lloyd-Max least-squares refinement step for uniform 4-level grid
    vbroadcastss ymm5, xmm7                 ; +scale
    vbroadcastss ymm0, [rel lmh_q8_sign_bit]
    vxorps ymm4, ymm5, ymm0                 ; -scale
    vxorps ymm3, ymm3, ymm3                 ; 0.0f
    vbroadcastss ymm6, [rel lmh_q8_one_half] ; 1.5f
    vxorps ymm9, ymm9, ymm9                 ; num
    vxorps ymm10, ymm10, ymm10              ; den

    xor ecx, ecx
.ref_lp:
    vmovups ymm0, [rsp + rcx]
    vcmpgeps ymm1, ymm0, ymm4               ; w >= -scale
    vcmpgeps ymm2, ymm0, ymm3               ; w >= 0
    vcmpgeps ymm11, ymm0, ymm5              ; w >= +scale
    vpxor ymm12, ymm12, ymm12
    vpsubd ymm12, ymm12, ymm1
    vpsubd ymm12, ymm12, ymm2
    vpsubd ymm12, ymm12, ymm11              ; q in {0,1,2,3}
    vcvtdq2ps ymm12, ymm12
    vsubps ymm12, ymm12, ymm6               ; q - 1.5f
    vmulps ymm1, ymm0, ymm12
    vaddps ymm9, ymm9, ymm1
    vmulps ymm2, ymm12, ymm12
    vaddps ymm10, ymm10, ymm2
    add ecx, 32
    cmp ecx, 512
    jb .ref_lp

    vextractf128 xmm0, ymm9, 1
    vaddps xmm9, xmm9, xmm0
    vhaddps xmm9, xmm9, xmm9
    vhaddps xmm9, xmm9, xmm9

    vextractf128 xmm0, ymm10, 1
    vaddps xmm10, xmm10, xmm0
    vhaddps xmm10, xmm10, xmm10
    vhaddps xmm10, xmm10, xmm10

    vxorps xmm0, xmm0, xmm0
    vucomiss xmm10, xmm0
    jbe .keep_scale
    vdivss xmm7, xmm9, xmm10
.keep_scale:
    ; Quantize scale to f16, store, and use the stored f16 scale as threshold
    vcvtps2ph xmm0, xmm7, 0
    vmovd eax, xmm0
    mov [r8 + rbx*2], ax
    vcvtph2ps xmm7, xmm0

    vbroadcastss ymm5, xmm7                 ; +scale
    vbroadcastss ymm0, [rel lmh_q8_sign_bit]
    vxorps ymm4, ymm5, ymm0                 ; -scale
    vxorps ymm3, ymm3, ymm3                 ; 0.0f
    vmovdqa xmm8, [rel lmh_q8_shifts]

    ; Pack 8 words (4 in codes_lo at +256, 4 in codes_hi at +2304)
    mov r9, rbx
    shl r9, 4                               ; r * 16
    lea r10, [r8 + r9 + 256]                ; codes_lo[r]
    lea r11, [r8 + r9 + 2304]               ; codes_hi[r]

    xor ecx, ecx                            ; word idx s = 0..7
.pack_lp:
    mov edx, ecx
    shl edx, 6                              ; s * 16 * 4 = s * 64 bytes

    vmovups ymm0, [rsp + rdx]
    vcmpgeps ymm1, ymm0, ymm4
    vcmpgeps ymm2, ymm0, ymm3
    vcmpgeps ymm6, ymm0, ymm5
    vpxor ymm12, ymm12, ymm12
    vpsubd ymm12, ymm12, ymm1
    vpsubd ymm12, ymm12, ymm2
    vpsubd ymm12, ymm12, ymm6               ; elems 0..7 in {0..3}

    vmovups ymm0, [rsp + rdx + 32]
    vcmpgeps ymm1, ymm0, ymm4
    vcmpgeps ymm2, ymm0, ymm3
    vcmpgeps ymm6, ymm0, ymm5
    vpxor ymm13, ymm13, ymm13
    vpsubd ymm13, ymm13, ymm1
    vpsubd ymm13, ymm13, ymm2
    vpsubd ymm13, ymm13, ymm6               ; elems 8..15 in {0..3}

    vextracti128 xmm14, ymm12, 1
    vpackusdw xmm12, xmm12, xmm14
    vextracti128 xmm14, ymm13, 1
    vpackusdw xmm13, xmm13, xmm14
    vpackuswb xmm1, xmm12, xmm13            ; 16 code bytes

    vpsllvd xmm1, xmm1, xmm8
    vpshufd xmm0, xmm1, 0x4E
    vpor xmm1, xmm1, xmm0
    vpshufd xmm0, xmm1, 0xB1
    vpor xmm1, xmm1, xmm0

    cmp ecx, 4
    jae .st_hi
    vmovd [r10 + rcx*4], xmm1
    jmp .pack_next
.st_hi:
    vmovd [r11 + rcx*4 - 16], xmm1
.pack_next:
    inc ecx
    cmp ecx, 8
    jb .pack_lp

.grp_next:
    inc ebp
    cmp ebp, 18
    jb .grp_lp
    jmp .row_next

.zero_grp:
    mov word [r8 + rbx*2], 0
    mov r9, rbx
    shl r9, 4
    vpxor xmm0, xmm0, xmm0
    vmovdqu [r8 + r9 + 256], xmm0
    vmovdqu [r8 + r9 + 2304], xmm0
    jmp .grp_next

.zero_row:
    xor ebp, ebp
    vpxor xmm0, xmm0, xmm0
    mov r9, rbx
    shl r9, 4
.zrow_grp:
    imul rax, rbp, 4352
    lea r8, [r12 + rax]
    mov word [r8 + rbx*2], 0
    vmovdqu [r8 + r9 + 256], xmm0
    vmovdqu [r8 + r9 + 2304], xmm0
    inc ebp
    cmp ebp, 18
    jb .zrow_grp

.row_next:
    inc ebx
    cmp ebx, 128
    jb .row_lp

    add r12, 78336                          ; 18 * 4352 B per chunk
    inc r15d
    jmp .chunk_lp

.all_done:
    vzeroupper
    add rsp, 552
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
