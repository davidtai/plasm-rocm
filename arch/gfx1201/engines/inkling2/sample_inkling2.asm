; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/inkling2/sample_inkling2.asm
; Host PRNG, card candidate sampler, and maximal-coupling speculative
; accept/reject helpers for Inkling-2-Mini (DSpark and DFlash-2).
;
; Structs:
;   SampParams (24 B):
;     +0x00 f32 temp, +0x04 f32 top_p, +0x08 u32 top_k, +0x0C f32 min_p,
;     +0x10 u64 rng_state
;   SampRowMeta (32 B, matches k_logit_sample.asm):
;     +0x00 u32 sampled_tok, +0x04 f32 sampled_prob, +0x08 f32 draft_prob,
;     +0x0C f32 row_max, +0x10 u32 argmax_id, +0x14 u32 cand_count,
;     +0x18 u32 kept_total, +0x1C f32 z_final
;   IKSpecPos (64 B):
;     +0x00 u64 target_meta, +0x08 u64 target_probs, +0x10 u64 target_ids,
;     +0x18 u64 params, +0x20 u64 q_ids, +0x28 u64 q_probs,
;     +0x30 u32 draft_tok, +0x34 f32 q_draft, +0x38 u32 n_q, +0x3C u32 pad
;   IKSpecBlock (72 B):
;     +0x00 u64 target_meta, +0x08 u64 target_probs, +0x10 u64 target_ids,
;     +0x18 u64 params, +0x20 u64 draft_ids, +0x28 u64 q_ids,
;     +0x30 u64 q_probs, +0x38 u64 out_tokens, +0x40 u32 n_draft,
;     +0x44 u32 q_stride
;
; Exports:
;   ik_splitmix64_mix(rdi = u64 x) -> rax
;   ik_splitmix64_seed(rdi = u64 seed) -> rax
;   ik_splitmix64_u01(rdi = u64* rng_state) -> xmm0 (f64 in [0, 1))
;   ik_sample_cand(rdi = f32* vals, rsi = u32* ids, edx = count,
;                  rcx = SampParams*, r8d = argmax_id, r9 = f32* out_probs)
;                  -> eax (tok_id), xmm0 (f32 chosen_prob)
;   ik_spec_accept_one(rdi = IKSpecPos*) -> eax (tok_id), edx (1=acc, 0=rej)
;   ik_spec_verify_block(rdi = IKSpecBlock*) -> eax (n_emitted in 1..n_draft+1)
; ============================================================================
bits 64
default rel

%define IK_SAMP_MAX_CAND    512

struc SampParams
    .temp:          resd 1
    .top_p:         resd 1
    .top_k:         resd 1
    .min_p:         resd 1
    .rng_state:     resq 1
endstruc

struc SampRowMeta
    .sampled_tok:   resd 1
    .sampled_prob:  resd 1
    .draft_prob:    resd 1
    .row_max:       resd 1
    .argmax_id:     resd 1
    .cand_count:    resd 1
    .kept_total:    resd 1
    .z_final:       resd 1
endstruc

struc IKSpecPos
    .target_meta:   resq 1
    .target_probs:  resq 1
    .target_ids:    resq 1
    .params:        resq 1
    .q_ids:         resq 1
    .q_probs:       resq 1
    .draft_tok:     resd 1
    .q_draft:       resd 1
    .n_q:           resd 1
    ._pad:          resd 1
endstruc

struc IKSpecBlock
    .target_meta:   resq 1
    .target_probs:  resq 1
    .target_ids:    resq 1
    .params:        resq 1
    .draft_ids:     resq 1
    .q_ids:         resq 1
    .q_probs:       resq 1
    .out_tokens:    resq 1
    .n_draft:       resd 1
    .q_stride:      resd 1
endstruc

section .rodata
align 8
ik_zero_f64:    dq 0x0000000000000000       ; 0.0
ik_one_f64:     dq 0x3FF0000000000000       ; 1.0
ik_eps_f64:     dq 0x3D719799812DEA11       ; 1e-12
ik_inv_ln2:     dq 0x3FF71547652B82FE       ; 1.0 / ln(2)
ik_ln2:         dq 0x3FE62E42FEFA39EF       ; ln(2)
ik_neg88:       dq 0xC056000000000000       ; -88.0
ik_c2:          dq 0x3FE0000000000000       ; 1/2
ik_c3:          dq 0x3FC5555555555555       ; 1/6
ik_c4:          dq 0x3FA5555555555555       ; 1/24
ik_c5:          dq 0x3F81111111111111       ; 1/120
ik_c6:          dq 0x3F56C16C16C16C17       ; 1/720
ik_c7:          dq 0x3F2A01A01A01A01A       ; 1/5040
ik_inv_2p53:    dq 0x3CA0000000000000       ; 2^-53
ik_one_f32:     dd 0x3F800000               ; 1.0f
ik_zero_f32:    dd 0x00000000               ; 0.0f

section .bss
alignb 16
ik_sv_vals:     resd IK_SAMP_MAX_CAND
ik_sv_ids:      resd IK_SAMP_MAX_CAND
ik_sv_orig:     resd IK_SAMP_MAX_CAND
ik_sv_probs:    resq IK_SAMP_MAX_CAND
ik_res_w:       resq IK_SAMP_MAX_CAND
ik_pos_tmp:     resb IKSpecPos_size

section .text
global ik_splitmix64_mix
global ik_splitmix64_seed
global ik_splitmix64_u01
global ik_sample_cand
global ik_spec_accept_one
global ik_spec_verify_block

; ============================================================================
; SplitMix64 PRNG
; ============================================================================
ik_splitmix64_mix:
    mov rax,rdi
    mov rdx,rax
    shr rdx,30
    xor rax,rdx
    mov rcx,0xBF58476D1CE4E5B9
    imul rax,rcx
    mov rdx,rax
    shr rdx,27
    xor rax,rdx
    mov rcx,0x94D049BB133111EB
    imul rax,rcx
    mov rdx,rax
    shr rdx,31
    xor rax,rdx
    ret

ik_splitmix64_seed:
    mov rax,0x9E3779B97F4A7C15
    xor rdi,rax
    jmp ik_splitmix64_mix

ik_splitmix64_u01:
    sub rsp,8
    mov rax,[rdi]
    mov rcx,0x9E3779B97F4A7C15
    add rax,rcx
    mov [rdi],rax
    mov rdi,rax
    call ik_splitmix64_mix
    shr rax,11
    cvtsi2sd xmm0,rax
    mulsd xmm0,[ik_inv_2p53]
    add rsp,8
    ret

ik_exp_f64_le0:
    ucomisd xmm0,xmm0
    jp .ez
    minsd xmm0,[ik_zero_f64]
    ucomisd xmm0,[ik_neg88]
    jb .ez
    movsd xmm1,xmm0
    mulsd xmm1,[ik_inv_ln2]
    cvtsd2si eax,xmm1
    cvtsi2sd xmm2,eax
    mulsd xmm2,[ik_ln2]
    subsd xmm0,xmm2
    movsd xmm1,[ik_c7]
    mulsd xmm1,xmm0
    addsd xmm1,[ik_c6]
    mulsd xmm1,xmm0
    addsd xmm1,[ik_c5]
    mulsd xmm1,xmm0
    addsd xmm1,[ik_c4]
    mulsd xmm1,xmm0
    addsd xmm1,[ik_c3]
    mulsd xmm1,xmm0
    addsd xmm1,[ik_c2]
    mulsd xmm1,xmm0
    addsd xmm1,[ik_one_f64]
    mulsd xmm1,xmm0
    addsd xmm1,[ik_one_f64]
    add eax,1023
    movsxd rax,eax
    shl rax,52
    movq xmm2,rax
    mulsd xmm1,xmm2
    movsd xmm0,xmm1
    ret
.ez:
    xorpd xmm0,xmm0
    ret

; ============================================================================
; ik_sample_cand(rdi = f32* vals, rsi = u32* ids, edx = count,
;                rcx = SampParams*, r8d = argmax_id, r9 = f32* out_probs)
;   -> eax = chosen token id, xmm0 = f32 chosen probability
; ============================================================================
ik_sample_cand:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    mov [rsp + 0],r9            ; out_probs
    mov [rsp + 8],rdx           ; orig_count

    mov r12,rcx                 ; params
    mov ebp,r8d                 ; argmax_id
    mov r15d,edx                ; count
    cmp r15d,IK_SAMP_MAX_CAND
    jbe .cnt_ok
    mov r15d,IK_SAMP_MAX_CAND
.cnt_ok:
    mov [rsp + 8],r15

    ; Greedy check: params == NULL || temp <= 0 || count == 0 || top_k == 1
    test r12,r12
    jz .ret_greedy
    movss xmm0,[r12 + SampParams.temp]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .ret_greedy
    test r15d,r15d
    jz .ret_greedy_rng
    cmp dword [r12 + SampParams.top_k],1
    je .ret_greedy_rng

    ; Copy vals (sanitizing NaN -> -Inf so sort stays strictly ordered), ids, and orig indices
    xor ecx,ecx
    mov r8d,0xFF800000
.cp_lp:
    movss xmm0,[rdi + rcx*4]
    ucomiss xmm0,xmm0
    mov eax,[rdi + rcx*4]
    jp .cp_nan
    jmp .cp_st
.cp_nan:
    mov eax,r8d
.cp_st:
    mov [ik_sv_vals + rcx*4],eax
    mov eax,[rsi + rcx*4]
    mov [ik_sv_ids + rcx*4],eax
    mov [ik_sv_orig + rcx*4],ecx
    inc ecx
    cmp ecx,r15d
    jb .cp_lp

    ; Shell sort descending by val, tie-break ascending by id
    mov ebx,IK_SAMP_MAX_CAND / 2
.sh_gap:
    cmp ebx,r15d
    jae .sh_ngap
    mov ecx,ebx
.sh_i:
    cmp ecx,r15d
    jae .sh_ngap
    movss xmm1,[ik_sv_vals + rcx*4]
    mov r9d,[ik_sv_ids + rcx*4]
    mov r11d,[ik_sv_orig + rcx*4]
    mov edx,ecx
.sh_j:
    cmp edx,ebx
    jb .sh_ins
    mov r8d,edx
    sub r8d,ebx
    movss xmm0,[ik_sv_vals + r8*4]
    mov r10d,[ik_sv_ids + r8*4]
    ucomiss xmm1,xmm0
    ja .sh_shift
    jb .sh_ins
    jp .sh_ins
    cmp r10d,r9d
    jbe .sh_ins
.sh_shift:
    movss [ik_sv_vals + rdx*4],xmm0
    mov [ik_sv_ids + rdx*4],r10d
    mov eax,[ik_sv_orig + r8*4]
    mov [ik_sv_orig + rdx*4],eax
    mov edx,r8d
    jmp .sh_j
.sh_ins:
    movss [ik_sv_vals + rdx*4],xmm1
    mov [ik_sv_ids + rdx*4],r9d
    mov [ik_sv_orig + rdx*4],r11d
    inc ecx
    jmp .sh_i
.sh_ngap:
    shr ebx,1
    jnz .sh_gap

    ; 1. top_k truncation
    mov eax,[r12 + SampParams.top_k]
    test eax,eax
    jz .tk_done
    cmp eax,r15d
    jae .tk_done
    mov r15d,eax
.tk_done:

    ; 2. FP64 softmax weights
    cvtss2sd xmm6,[ik_sv_vals]
    cvtss2sd xmm7,[r12 + SampParams.temp]
    movsd xmm0,[ik_one_f64]
    divsd xmm0,xmm7
    movsd xmm7,xmm0
    xorpd xmm8,xmm8
    xor ebx,ebx
.sm_lp:
    cmp ebx,r15d
    jae .sm_done
    cvtss2sd xmm0,[ik_sv_vals + rbx*4]
    subsd xmm0,xmm6
    mulsd xmm0,xmm7
    call ik_exp_f64_le0
    movsd [ik_sv_probs + rbx*8],xmm0
    addsd xmm8,xmm0
    inc ebx
    jmp .sm_lp
.sm_done:

    ; 3. min_p truncation
    cvtss2sd xmm3,[r12 + SampParams.min_p]
    ucomisd xmm3,[ik_zero_f64]
    jbe .mp_done
    movsd xmm8,[ik_sv_probs]
    mov ebx,1
.mp_lp:
    cmp ebx,r15d
    jae .mp_cut
    movsd xmm0,[ik_sv_probs + rbx*8]
    ucomisd xmm0,xmm3
    jb .mp_cut
    addsd xmm8,xmm0
    inc ebx
    jmp .mp_lp
.mp_cut:
    mov r15d,ebx
.mp_done:

    ; 4. top_p truncation
    cvtss2sd xmm3,[r12 + SampParams.top_p]
    ucomisd xmm3,[ik_zero_f64]
    jbe .tp_done
    ucomisd xmm3,[ik_one_f64]
    jae .tp_done
    movsd xmm4,xmm3
    mulsd xmm4,xmm8
    xorpd xmm5,xmm5
    xor ebx,ebx
.tp_lp:
    cmp ebx,r15d
    jae .tp_cut
    addsd xmm5,[ik_sv_probs + rbx*8]
    inc ebx
    ucomisd xmm5,xmm4
    jae .tp_cut
    jmp .tp_lp
.tp_cut:
    mov r15d,ebx
    movsd xmm8,xmm5
.tp_done:

    ; Write normalized probs in original input order if out_probs != NULL
    mov r13,[rsp + 0]
    test r13,r13
    jz .outp_done
    mov rdi,r13
    xor eax,eax
    mov rcx,[rsp + 8]
    rep stosd
    movsd xmm9,[ik_one_f64]
    divsd xmm9,xmm8
    xor ebx,ebx
.wp_lp:
    cmp ebx,r15d
    jae .outp_done
    movsd xmm0,[ik_sv_probs + rbx*8]
    mulsd xmm0,xmm9
    cvtsd2ss xmm0,xmm0
    mov eax,[ik_sv_orig + rbx*4]
    movss [r13 + rax*4],xmm0
    inc ebx
    jmp .wp_lp
.outp_done:

    ; 5. Inverse-CDF draw
    lea rdi,[r12 + SampParams.rng_state]
    call ik_splitmix64_u01
    mulsd xmm0,xmm8
    xorpd xmm5,xmm5
    xor ebx,ebx
.cdf_lp:
    cmp ebx,r15d
    jae .cdf_last
    addsd xmm5,[ik_sv_probs + rbx*8]
    ucomisd xmm5,xmm0
    ja .cdf_pick
    inc ebx
    jmp .cdf_lp
.cdf_last:
    lea ebx,[r15d - 1]
.cdf_pick:
    mov eax,[ik_sv_ids + rbx*4]
    movsd xmm0,[ik_sv_probs + rbx*8]
    divsd xmm0,xmm8
    cvtsd2ss xmm0,xmm0
    jmp .ret

.ret_greedy_rng:
    lea rdi,[r12 + SampParams.rng_state]
    call ik_splitmix64_u01
.ret_greedy:
    ; Zero out_probs and mark argmax entry 1.0f if present
    mov r13,[rsp + 0]
    test r13,r13
    jz .gd_ret
    mov rcx,[rsp + 8]
    test rcx,rcx
    jz .gd_ret
    push rdi
    mov rdi,r13
    xor eax,eax
    rep stosd
    pop rdi
    xor ecx,ecx
    mov r8,[rsp + 8]
.gd_mark:
    cmp ecx,r8d
    jae .gd_ret
    cmp [rsi + rcx*4],ebp
    jne .gd_mnxt
    mov eax,[ik_one_f32]
    mov [r13 + rcx*4],eax
    jmp .gd_ret
.gd_mnxt:
    inc ecx
    jmp .gd_mark
.gd_ret:
    mov eax,ebp
    movss xmm0,[ik_one_f32]
.ret:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Helper: lookup q(tok_id = edi) in (rsi = q_ids, rdx = q_probs, ecx = n_q) -> xmm0 (f64)
ik_lookup_q:
    xorpd xmm0,xmm0
    test rsi,rsi
    jz .done
    test rdx,rdx
    jz .done
    xor r8d,r8d
.lp:
    cmp r8d,ecx
    jae .done
    cmp [rsi + r8*4],edi
    je .hit
    inc r8d
    jmp .lp
.hit:
    cvtss2sd xmm0,[rdx + r8*4]
.done:
    ret

; ============================================================================
; ik_spec_accept_one(rdi = IKSpecPos*) -> eax (token), edx (1=acc, 0=rej)
; Maximal-coupling speculative accept/reject for one position:
;   - Greedy: accept iff draft_tok == argmax_id, else return argmax_id.
;   - Stochastic: accept with probability min(1, p(draft) / q(draft)).
;     On reject, sample from residual r(x) = norm(max(0, p(x) - q(x))).
; ============================================================================
ik_spec_accept_one:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    mov r12,rdi                 ; IKSpecPos*
    mov r13,[r12 + IKSpecPos.target_meta]
    mov r14,[r12 + IKSpecPos.params]
    mov ebp,[r12 + IKSpecPos.draft_tok]

    ; Greedy mode check
    test r14,r14
    jz .greedy
    movss xmm0,[r14 + SampParams.temp]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .greedy
    cmp dword [r14 + SampParams.top_k],1
    je .greedy

    ; Resolve q_draft (use field if > 0, else look up in q_ids/q_probs, else 1.0)
    cvtss2sd xmm6,[r12 + IKSpecPos.q_draft]
    ucomisd xmm6,[ik_zero_f64]
    ja .qd_ready
    mov edi,ebp
    mov rsi,[r12 + IKSpecPos.q_ids]
    mov rdx,[r12 + IKSpecPos.q_probs]
    mov ecx,[r12 + IKSpecPos.n_q]
    test rsi,rsi
    jz .qd_one
    test rdx,rdx
    jz .qd_one
    call ik_lookup_q
    movsd xmm6,xmm0
    jmp .qd_ready
.qd_one:
    movsd xmm6,[ik_one_f64]
.qd_ready:

    ; p_draft = target_meta->draft_prob
    cvtss2sd xmm7,[r13 + SampRowMeta.draft_prob]

    ; Draw u ~ Uniform[0, 1) from target params->rng_state
    lea rdi,[r14 + SampParams.rng_state]
    call ik_splitmix64_u01

    ; Accept iff q_draft > 0 && u * q_draft < p_draft (NaN always rejects via jp)
    ucomisd xmm6,[ik_zero_f64]
    jbe .reject
    mulsd xmm0,xmm6             ; u * q_draft
    ucomisd xmm0,xmm7
    jp .reject
    jae .reject

    mov eax,ebp
    mov edx,1
    jmp .done

.reject:
    ; Residual distribution r(x) = max(0, p(x) - q(x)) over target candidates
    mov r15d,[r13 + SampRowMeta.cand_count]
    cmp r15d,IK_SAMP_MAX_CAND
    jbe .rc_ok
    mov r15d,IK_SAMP_MAX_CAND
.rc_ok:
    mov r8,[r12 + IKSpecPos.target_probs]
    mov r9,[r12 + IKSpecPos.target_ids]
    test r15d,r15d
    jz .rej_fallback
    test r8,r8
    jz .rej_fallback
    test r9,r9
    jz .rej_fallback

    xorpd xmm8,xmm8             ; Z_head_res = 0.0
    xorpd xmm9,xmm9             ; S_head = 0.0
    xor ebx,ebx                 ; i = 0..cand_count-1
.res_lp:
    cmp ebx,r15d
    jae .res_done
    cvtss2sd xmm1,[r8 + rbx*4]  ; p_i
    addsd xmm9,xmm1             ; S_head += p_i
    mov edi,[r9 + rbx*4]        ; tok_i
    mov rsi,[r12 + IKSpecPos.q_ids]
    mov rdx,[r12 + IKSpecPos.q_probs]
    mov ecx,[r12 + IKSpecPos.n_q]
    ; Preserve r8 and r9 across ik_lookup_q (clobbers r8)
    push r8
    push r9
    call ik_lookup_q            ; xmm0 = q(tok_i)
    pop r9
    pop r8
    subsd xmm1,xmm0             ; p_i - q_i
    maxsd xmm1,[ik_zero_f64]    ; max(0, p_i - q_i)
    movsd [ik_res_w + rbx*8],xmm1
    addsd xmm8,xmm1
    inc ebx
    jmp .res_lp
.res_done:

    ; When kept_total > 512, include un-dumped tail mass P_tail = max(0, 1 - S_head)
    movsd xmm10,xmm8            ; Z_tot = Z_head_res
    cmp dword [r13 + SampRowMeta.kept_total],IK_SAMP_MAX_CAND
    jbe .res_ztot_ok
    movsd xmm0,[ik_one_f64]
    subsd xmm0,xmm9
    maxsd xmm0,[ik_zero_f64]    ; P_tail
    addsd xmm10,xmm0            ; Z_tot = Z_head_res + P_tail
.res_ztot_ok:
    ucomisd xmm10,[ik_eps_f64]
    jbe .rej_fallback

    ; Inverse-CDF draw: head residual vs exact GPU full-vocab tail fallback
    lea rdi,[r14 + SampParams.rng_state]
    push r9
    sub rsp,8
    call ik_splitmix64_u01
    add rsp,8
    pop r9
    mulsd xmm0,xmm10            ; target = u2 * Z_tot
    ucomisd xmm0,xmm8           ; target >= Z_head_res or NaN -> tail branch
    jp .rej_fallback
    jae .rej_fallback
    xorpd xmm5,xmm5
    xor ebx,ebx
.rcdf_lp:
    cmp ebx,r15d
    jae .rcdf_last
    addsd xmm5,[ik_res_w + rbx*8]
    ucomisd xmm5,xmm0
    ja .rcdf_pick
    inc ebx
    jmp .rcdf_lp
.rcdf_last:
    lea ebx,[r15d - 1]
.rcdf_pick:
    mov eax,[r9 + rbx*4]
    xor edx,edx
    jmp .done

.rej_fallback:
    mov eax,[r13 + SampRowMeta.sampled_tok]
    xor edx,edx
    jmp .done

.greedy:
    mov eax,[r13 + SampRowMeta.argmax_id]
    xor edx,edx
    cmp eax,ebp
    jne .done
    mov edx,1

.done:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; ik_spec_verify_block(rdi = IKSpecBlock*) -> eax (n_emitted in 1..n_draft+1)
; Verifies n_draft tokens sequentially via maximal coupling; on first reject
; emits the residual correction token and stops; if all accepted, emits the
; bonus token from row n_draft.
; ============================================================================
ik_spec_verify_block:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    mov r12,rdi                 ; IKSpecBlock*
    mov r13d,[r12 + IKSpecBlock.n_draft]
    mov r14,[r12 + IKSpecBlock.out_tokens]
    xor ebx,ebx                 ; p = 0..n_draft-1

.pos_lp:
    cmp ebx,r13d
    jae .all_accepted

    ; Populate ik_pos_tmp for position p
    lea rdi,[ik_pos_tmp]
    mov eax,ebx
    shl eax,5                   ; p * 32 (SampRowMeta_size)
    add rax,[r12 + IKSpecBlock.target_meta]
    mov [rdi + IKSpecPos.target_meta],rax

    mov rax,[r12 + IKSpecBlock.target_probs]
    test rax,rax
    jz .tp_z
    mov ecx,ebx
    shl ecx,11                  ; p * 2048 (512 * 4)
    add rax,rcx
.tp_z:
    mov [rdi + IKSpecPos.target_probs],rax

    mov rax,[r12 + IKSpecBlock.target_ids]
    test rax,rax
    jz .ti_z
    mov ecx,ebx
    shl ecx,11
    add rax,rcx
.ti_z:
    mov [rdi + IKSpecPos.target_ids],rax

    mov rax,[r12 + IKSpecBlock.params]
    mov [rdi + IKSpecPos.params],rax

    mov ecx,[r12 + IKSpecBlock.q_stride]
    mov [rdi + IKSpecPos.n_q],ecx
    imul ecx,ebx
    shl rcx,2                   ; p * q_stride * 4

    mov rax,[r12 + IKSpecBlock.q_ids]
    test rax,rax
    jz .qi_z
    add rax,rcx
.qi_z:
    mov [rdi + IKSpecPos.q_ids],rax

    mov rax,[r12 + IKSpecBlock.q_probs]
    test rax,rax
    jz .qp_z
    add rax,rcx
.qp_z:
    mov [rdi + IKSpecPos.q_probs],rax

    mov rax,[r12 + IKSpecBlock.draft_ids]
    mov eax,[rax + rbx*4]
    mov [rdi + IKSpecPos.draft_tok],eax
    mov dword [rdi + IKSpecPos.q_draft],0

    call ik_spec_accept_one
    mov [r14 + rbx*4],eax
    test edx,edx
    jz .rejected

    inc ebx
    jmp .pos_lp

.rejected:
    lea eax,[ebx + 1]
    jmp .done

.all_accepted:
    ; Bonus token from target row n_draft
    mov eax,r13d
    shl eax,5                   ; n_draft * 32
    add rax,[r12 + IKSpecBlock.target_meta]
    mov r15,rax                 ; SampRowMeta* bonus_meta
    mov rbp,[r12 + IKSpecBlock.params]

    ; Greedy bonus
    test rbp,rbp
    jz .bonus_greedy
    movss xmm0,[rbp + SampParams.temp]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .bonus_greedy
    cmp dword [rbp + SampParams.top_k],1
    je .bonus_greedy

    ; If full filtered support fits in <= 512 candidates, sample with host rng_state
    mov ecx,[r15 + SampRowMeta.cand_count]
    test ecx,ecx
    jz .bonus_gpu
    cmp ecx,IK_SAMP_MAX_CAND
    jbe .bc_ok
    mov ecx,IK_SAMP_MAX_CAND
.bc_ok:
    cmp dword [r15 + SampRowMeta.kept_total],IK_SAMP_MAX_CAND
    ja .bonus_gpu
    mov r8,[r12 + IKSpecBlock.target_probs]
    mov r9,[r12 + IKSpecBlock.target_ids]
    test r8,r8
    jz .bonus_gpu
    test r9,r9
    jz .bonus_gpu

    mov eax,r13d
    shl eax,11                  ; n_draft * 2048
    add r8,rax
    add r9,rax

    ; Sum target_probs[0..cand_count-1] and inverse-CDF draw
    xorpd xmm8,xmm8
    xor edx,edx
.bs_lp:
    cmp edx,ecx
    jae .bs_done
    cvtss2sd xmm0,[r8 + rdx*4]
    addsd xmm8,xmm0
    inc edx
    jmp .bs_lp
.bs_done:
    ucomisd xmm8,[ik_eps_f64]
    jbe .bonus_gpu

    lea rdi,[rbp + SampParams.rng_state]
    push rcx
    push r8
    push r9
    sub rsp,8
    call ik_splitmix64_u01
    add rsp,8
    pop r9
    pop r8
    pop rcx
    mulsd xmm0,xmm8
    xorpd xmm5,xmm5
    xor edx,edx
.bcdf_lp:
    cmp edx,ecx
    jae .bcdf_last
    cvtss2sd xmm1,[r8 + rdx*4]
    addsd xmm5,xmm1
    ucomisd xmm5,xmm0
    ja .bcdf_pick
    inc edx
    jmp .bcdf_lp
.bcdf_last:
    lea edx,[ecx - 1]
.bcdf_pick:
    mov eax,[r9 + rdx*4]
    jmp .store_bonus

.bonus_gpu:
    mov rax,0x9E3779B97F4A7C15
    add [rbp + SampParams.rng_state],rax
    mov eax,[r15 + SampRowMeta.sampled_tok]
    jmp .store_bonus

.bonus_greedy:
    mov eax,[r15 + SampRowMeta.argmax_id]

.store_bonus:
    mov [r14 + r13*4],eax
    lea eax,[r13d + 1]

.done:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
