; R15 = checkpoint VA, R12 = 0, EBX = 0 save, 1 restore.
; Copy the selected history and last residual before reusing scratch.
%ifdef Q4_RADIX
kv_checkpoint:
%endif
    mov r13,layers
    mov r14,state_ptrs
.layer:
    cmp qword [r13+QKV],0
    je .next
    mov rsi,[r14]
    mov rdx,[conv_bytes]
    call .copy
    mov rsi,[r14+8]
    mov rdx,[ssm_bytes]
    call .copy
.next:
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .layer
    mov rsi,[s_ple_hist]
    imul rdx,[hc_dim],36
    call .copy
    mov rsi,[head_in]
    imul rdx,[hc_dim],4
    call .copy
    jmp flush_graph
.copy:
    mov rdi,r15
    add r15,rdx
    shr rdx,2
    test ebx,ebx
    jz emit_vram_copy
    xchg rdi,rsi
    jmp emit_vram_copy
