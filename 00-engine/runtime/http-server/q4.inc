; One command at a time. An ACK commits the new live mask; until then
; even a disconnected owner's slot cannot be reassigned.
%define Q4_BEGIN 1
%define Q4_STEP 2
%define Q4_CANCEL 3
%define Q4_INITIAL_FILL -1
%define Q4_REFILL_STEPS 4
struc Q4Slot
 .client: resq 1
 .limit: resd 1
 .prompt: resd 1
 .count: resq 1
 .length: resq 1
 .raw: resq 1
 .wire: resq 1
 .capacity: resq 1
endstruc

section .data
q4_slot_count: dq 2

section .bss
alignb 8
q4_slots: resb Q4_MAX_SLOTS * Q4Slot_size
q4_count_arg: resq 1
q4_live: resq 1
q4_peak_live: resq 1
q4_paired: resq 1
q4_cancels: resq 1
q4_ready: resq 1
q4_overtakes: resq 1
q4_max_overtakes: resd 1
q4_target: resd 1
q4_seen: resd 1
q4_starts: resd 1
q4_refill_wait: resd 1

section .rodata
q4_keys: dq k_prompt, k_max, k_model, k_stream, k_temperature
q4_keys_end:

section .text
; ecx = checked slot index, rdi = its storage.
q4_slot:
    imul edi, ecx, Q4Slot_size
    add edi, q4_slots
    ret

; Count only known scalar fields. Surplus nodes mean a duplicate key,
; unsupported parameter or nested value.
q4_validate:
    cmp dword [chat], 0
    jne .bad
    mov r12d, q4_keys
    mov r13d, nodes+J_SIZE
.key:
    mov edi, nodes
    mov rsi, [r12]
    call field
    test rax, rax
    jz .next
    add r13, 2*J_SIZE
    cmp qword [r12], k_stream
    jne .temperature
    cmp byte [rax+J_TYPE], 'f'
    jne .bad
.temperature:
    cmp qword [r12], k_temperature
    jne .next
    cmp byte [rax+J_TYPE], '#'
    jne .bad
    mov rsi, [rax+J_DATA]
    mov rcx, [rax+J_LEN]
.zero:
    lodsb
    or al, 32
    cmp al, 'e'
    je .next
    cmp al, '1'
    jae .bad
    loop .zero
.next:
    add r12, 8
    cmp r12, q4_keys_end
    jb .key
    cmp r13, [nodes+J_NEXT]
    jne .bad
    xor eax, eax
    ret
.bad:
    mov eax, 400
    ret

; JSON unescapes in place. Use the prompt scratch (BEGIN already owns a
; copy in ipc_tx) so dispatch can validate the original body as usual.
q4_queue_budget:
    mov dword [rbx+Client.bypasses], 0
    mov dword [rbx+Client.budget], MAX_GEN+1
    mov rsi, [rbx+Client.header]
    lea rsi, [rbx+Client.input+rsi]
    mov rcx, [rbx+Client.body]
    mov edi, prompt
    rep movsb
    mov edi, prompt
    mov rsi, [rbx+Client.body]
    call json_parse
    test rax, rax
    jz .ret
    cmp byte [rax+J_TYPE], '{'
    jne .ret
    call token_budget
    mov [rbx+Client.budget], eax
.ret:
    ret

; The oldest capped ticket is a barrier. No younger job can pass it,
; even if several other long jobs ahead of it also reached the cap.
; rbx starts at the FIFO head, whose deadline is the earliest.
q4_select:
    mov r8d, [q4_max_overtakes]
    mov rdx, -1
    mov edi, clients
.barrier:
    cmp dword [rdi+Client.state], QUEUED
    jne .next
    cmp [rdi+Client.bypasses], r8d
    jb .next
    cmp [rdi+Client.ticket], rdx
    cmovb rdx, [rdi+Client.ticket]
.next:
    add rdi, Client_size
    cmp rdi, clients_end
    jb .barrier

    mov edi, clients
.shortest:
    cmp dword [rdi+Client.state], QUEUED
    jne .skip
    mov rcx, [rdi+Client.ticket]
    cmp rcx, rdx
    ja .skip
    mov eax, [rdi+Client.budget]
    cmp eax, [rbx+Client.budget]
    jb .take
    ja .skip
    cmp rcx, [rbx+Client.ticket]
    jae .skip
.take:
    mov rbx, rdi
.skip:
    add rdi, Client_size
    cmp rdi, clients_end
    jb .shortest

    mov rcx, [rbx+Client.ticket]
    mov edi, clients
.charge:
    cmp dword [rdi+Client.state], QUEUED
    jne .advance
    cmp [rdi+Client.ticket], rcx
    jae .advance
    inc dword [rdi+Client.bypasses]
    inc qword [q4_overtakes]
.advance:
    add rdi, Client_size
    cmp rdi, clients_end
    jb .charge
    ret

q4_detach:
    mov edi, q4_slots
    mov ecx, [q4_slot_count]
.scan:
    cmp [rdi+Q4Slot.client], rbx
    je .clear
    add rdi, Q4Slot_size
    loop .scan
    ret
.clear:
    mov qword [rdi+Q4Slot.client], 0
    mov rsi, [rdi+Q4Slot.capacity]
    mov rdi, [rdi+Q4Slot.raw]
    mov eax, 11                        ; munmap
    syscall
    test eax, eax
    js fatal
    cmp dword [rbx+Client.state], INFERRING
    jne .ret
    inc qword [aborted]
.ret:
    ret

; Prioritize cancellation, then admission, then one mixed scheduling round.
; CF clear: q4_target can accept a queued request.
q4_available:
    mov ecx, [q4_slot_count]
    dec ecx
    mov edx, -1
.scan:
    call q4_slot
    cmp qword [rdi+Q4Slot.client], 0
    jne .next
    bt [q4_live], ecx
    jc .cancel
    mov edx, ecx
.next:
    dec ecx
    jns .scan
    test edx, edx
    js .full
    mov eax, [q4_live]
    test eax, eax
    jnz .running
    mov dword [q4_starts], 0
    mov dword [q4_refill_wait], Q4_INITIAL_FILL
    jmp .admit
.running:
    lea ecx, [rax-1]
    test eax, ecx
    jz .budget
    cmp dword [q4_refill_wait], 0
    jle .budget
    ; After waiting, admit up to one quarter of the configured width
    ; together, amortizing the round trip without draining the queue.
    mov eax, [q4_starts]
    test eax, eax
    jz .full
    shl eax, 2
    cmp eax, [q4_slot_count]
    jae .full
.budget:
    mov eax, [q4_starts]
    cmp eax, [q4_slot_count]
    jae .full
.admit:
    mov [q4_target], edx
    clc
    ret
.cancel:
    mov eax, Q4_CANCEL
    call q4_command
    stc
    ret
.full:
    call q4_step
    stc
    ret

q4_step:
    cmp dword [q4_live], 0
    je .ret
    mov dword [q4_starts], 0
    mov eax, Q4_STEP
    xor ecx, ecx
    jmp q4_command
.ret:
    ret

begin_inference:
    mov rcx, [prompt_len]
    test rcx, rcx
    jz .bad
    mov edi, prompt
    xor eax, eax
    repne scasb
    je .bad
    ; Reserve one raw byte plus up to six JSON bytes per piece byte.
    mov eax, 9                         ; mmap
    xor edi, edi
    imul esi, [max_tokens], 7 * ABI_MAX_PIECE
    add esi, 8192
    mov edx, 3                         ; PROT_READ | PROT_WRITE
    mov r10d, 0x22                     ; MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    syscall
    test rax, rax
    js .busy
    mov ecx, [q4_target]
    call q4_slot
    mov [rdi+Q4Slot.raw], rax
    mov [rdi+Q4Slot.capacity], rsi
    inc dword [q4_starts]              ; rejected BEGINs also cost a turn
    mov [rdi+Q4Slot.client], rbx
    mov eax, [max_tokens]
    mov [rdi+Q4Slot.limit], eax
    mov qword [rdi+Q4Slot.count], 0
    mov qword [rdi+Q4Slot.length], 0
    mov eax, Q4_BEGIN
    jmp q4_command
.busy:
    mov dword [rbx+Client.keep], 0
    mov esi, busy_response
    mov edi, busy_response+busy_len
    mov eax, SEND_FINAL
    call queue_bytes
    jmp schedule_request
.bad:
    call bad_request
    jmp schedule_request

; eax opcode, ecx slot. BEGIN adds the token limit and prompt bytes.
q4_command:
    mov [outstanding], eax
    mov [ipc_tx], eax
    mov [ipc_tx+4], ecx
    mov dword [ipc_tx+8], 0
    mov edx, 12
    cmp eax, Q4_BEGIN
    jne engine_send
    mov ecx, [prompt_len]
    mov [ipc_tx+8], ecx
    mov eax, [max_tokens]
    mov [ipc_tx+12], eax
    lea edx, [rcx+16]
    mov edi, ipc_tx+16
    mov esi, prompt
    rep movsb
    jmp engine_send

q4_reply:
    mov rcx, [ipc_rx+8]
    mov edx, [ipc_rx+4]
    mov eax, [outstanding]
    cmp dword [ipc_rx], ABI_ACK
    je q4_ack
    cmp dword [ipc_rx], ABI_TOKEN
    jne fatal
    cmp eax, Q4_STEP
    jne fatal
    cmp rcx, [q4_slot_count]
    jae fatal
    bt [q4_live], ecx
    jnc fatal
    bts [q4_seen], ecx
    jc fatal
    call q4_slot
    mov eax, [rdi+Q4Slot.count]
    cmp eax, [rdi+Q4Slot.limit]
    jae fatal
    inc qword [rdi+Q4Slot.count]
    inc qword [generated]
    ; A reset can unmap the output while STEP is in flight.
    cmp qword [rdi+Q4Slot.client], 0
    je .ret
    mov rax, [rdi+Q4Slot.length]
    add [rdi+Q4Slot.length], rdx
    add rax, [rdi+Q4Slot.raw]
    mov rdi, rax
    mov ecx, edx
    mov esi, ipc_rx+ABI_HEADER
    rep movsb
.ret:
    ret

q4_ack:
    mov dword [outstanding], 0
    mov esi, [q4_live]
    cmp eax, Q4_BEGIN
    je .begin
    test edx, edx
    jnz fatal
    cmp eax, Q4_STEP
    je .step
    cmp eax, Q4_CANCEL
    je .cancel
    cmp eax, Q4_BOOT
    jne fatal
    test rcx, rcx
    jnz fatal
    mov qword [q4_ready], 1
    ret
.cancel:
    mov edi, [ipc_tx+4]
    btr esi, edi
    inc qword [q4_cancels]
    jmp .check
.begin:
    cmp edx, 4
    jne fatal
    mov edi, [q4_target]
    imul eax, edi, Q4Slot_size
    mov edx, [ipc_rx+ABI_HEADER]
    mov [q4_slots+rax+Q4Slot.prompt], edx
    test edx, edx
    jz .rejected
    bts esi, edi
    mov edx, esi
    xor eax, eax
.count:
    inc eax
    lea edi, [rdx-1]
    and edx, edi
    jnz .count
    cmp eax, [q4_peak_live]
    jbe .refill
    mov [q4_peak_live], eax
.refill:
    cmp dword [q4_refill_wait], 0
    jl .check
    mov dword [q4_refill_wait], Q4_REFILL_STEPS
.check:
    cmp rsi, rcx
    jne fatal
    mov [q4_live], ecx
    ret
.rejected:
    cmp rsi, rcx
    jne fatal
    mov rbx, [q4_slots+rax+Q4Slot.client]
    test rbx, rbx
    jz .gone
    mov eax, Q4_CONTEXT_ERROR
    jmp http_error
.gone:
    ret
.step:
    mov rax, rcx
    or rax, rsi
    cmp rax, rsi
    jne fatal
    cmp dword [q4_refill_wait], 0
    jle .retired
    dec dword [q4_refill_wait]
    jmp .commit
.retired:
    cmp esi, ecx
    je .commit
    mov dword [q4_refill_wait], Q4_REFILL_STEPS
.commit:
    mov [q4_live], ecx
    xor eax, eax
    xchg eax, [q4_seen]
    lea edx, [rax-1]
    test edx, eax
    jz .clients
    inc qword [q4_paired]
.clients:
    ; Visit the pre-STEP mask, including every slot retired by this ACK.
    bsf ecx, esi
    btr esi, ecx
    call q4_slot
    mov r15, rdi
    push rsi
    call q4_progress
    pop rsi
    test esi, esi
    jnz .clients
    ret

; r15 owns both the accumulated bytes and the HTTP response until the
; last socket write drains, including when several slots finish together.
q4_progress:
    mov rbx, [r15+Q4Slot.client]
    test rbx, rbx
    jz .ret
    mov rax, [now]
    mov [rbx+Client.touched], rax
    mov eax, [r15+Q4Slot.count]
    cmp eax, [r15+Q4Slot.limit]
    je .length
    bt [q4_live], ecx
    jc .ret
    mov dword [finished], 1
    jmp .render
.length:
    bt [q4_live], ecx
    jc fatal
    mov dword [finished], 2
.render:
    mov [completion_tokens], rax
    mov eax, [r15+Q4Slot.prompt]
    mov [prompt_tokens], rax
    mov rax, [r15+Q4Slot.length]
    mov [raw_len], rax
    add rax, [r15+Q4Slot.raw]
    mov [r15+Q4Slot.wire], rax
    mov eax, 201
    xor edi, edi
    syscall
    mov [created], rax
    mov dword [chat], 0
    jmp finish_response
.ret:
    ret
