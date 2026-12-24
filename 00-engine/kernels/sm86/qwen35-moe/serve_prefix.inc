; Two endpoints on one compressed radix path, sharing IDs and live KV.
; A shorter restore drops the descendant before decode can overwrite it.
section .bss
alignb 8
prefix_vram:    resq 1
prefix_count:   resq 1
prefix_prev:    resq 1
prefix_head:    resq 1
parent_vram:    resq 1
parent_count:   resq 1
parent_prev:    resq 1
parent_head:    resq 1
prefix_ids:     resd 65536             ; graph_init caps max_seq

section .text
prefix_init:
    cmp byte [is_qwen4],0
    je .done
    call prefix_allocate
    mov [prefix_vram],rax
.done:
    ret

prefix_allocate:
    mov rdi,[conv_bytes]
    add rdi,[ssm_bytes]
    imul rdi,[nlinear]
    imul rax,[hc_dim],40               ; nine PLE rows and final HC residual
    add rdi,rax
    xor esi,esi
    jmp gpu_alloc

prefix_prefill:
    mov dword [abi_ready_pay+4],0
    cmp qword [prefix_vram],0
    je .cold
    ; Try the longer endpoint first. Only the leaf can be unaligned.
    mov rcx,[prefix_count]
    test rcx,rcx
    jz .parent
    cmp rcx,[abi_prompt_toks]
    ja .parent
    je .match
    ; Never change the original prefill chunking (different reduction order).
    mov rax,rcx
    xor edx,edx
    div qword [prefill_limit]
    test rdx,rdx
    jnz .parent
.match:
    mov esi,prefix_ids
    mov edi,text_ids
    repe cmpsd
    jne .parent
    mov rax,[prefix_count]
    mov rdx,[prefix_prev]
    mov rcx,[prefix_head]
    mov r15,[prefix_vram]
    jmp .hit
.parent:
    mov rcx,[parent_count]
    test rcx,rcx
    jz .cold
    cmp rcx,[abi_prompt_toks]
    ja .cold
    mov esi,prefix_ids
    mov edi,text_ids
    repe cmpsd
    jne .cold
    mov qword [prefix_count],0
    mov rax,[parent_count]
    mov rdx,[parent_prev]
    mov rcx,[parent_head]
    mov r15,[parent_vram]
.hit:
    mov [abi_ready_pay+4],eax
    mov [position],rax
    mov [ple_prev],rdx
    mov [head_in],rcx
    cmp byte [mtp_ready],0
    je .restore
    ; mtp_after_forward keeps the last residual in s_mtp_R_last (head_in)
    ; and has committed exactly N-1 KV pairs. Discard speculative lookahead.
    dec rax
    mov [mtp_pos],rax
    mov byte [mtp_has_R],1
    mov byte [mtp_verify_snap],0
    mov dword [mtp_q_head],0
    mov dword [mtp_q_tail],0
    mov qword [mtp_draft_rounds],0
    mov qword [mtp_draft_acc],0
.restore:
    mov ebx,1
    call prefix_transfer
    mov eax,[abi_ready_pay+4]
    cmp rax,[abi_prompt_toks]
    je .done
    cmp qword [prefix_count],0
    je .suffix
    ; An aligned leaf just became the new branch point. Rotate storage,
    ; not the recurrent state. Allocate the extra endpoint only on demand.
    mov rax,[parent_vram]
    test rax,rax
    jnz .promote
    call prefix_allocate
    test rax,rax
    jz .one
.promote:
    mov rdx,[prefix_vram]
    mov [prefix_vram],rax
    mov [parent_vram],rdx
    mov rdx,[prefix_count]
    mov [parent_count],rdx
    mov rdx,[prefix_prev]
    mov [parent_prev],rdx
    mov rdx,[prefix_head]
    mov [parent_head],rdx
.one:
    mov eax,[abi_ready_pay+4]
    jmp .suffix
.cold:
    mov qword [parent_count],0
    call clear_state
    xor eax,eax
.suffix:
    lea rsi,[text_ids+rax*4]
    mov rdx,[abi_prompt_toks]
    sub rdx,rax
    call prefill_ids
    cmp qword [prefix_vram],0
    je .done
    mov rcx,[abi_prompt_toks]
    mov [prefix_count],rcx
    mov esi,text_ids
    mov edi,prefix_ids
    rep movsd
    mov rax,[ple_prev]
    mov [prefix_prev],rax
    mov rax,[head_in]
    mov [prefix_head],rax
    mov r15,[prefix_vram]
    xor ebx,ebx
    jmp prefix_transfer
.done:
    ret

; EBX = 0 save, 1 restore. Batch all bitwise copies in one graph.
prefix_transfer:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    xor r12d,r12d
%include "kv_checkpoint.inc"
