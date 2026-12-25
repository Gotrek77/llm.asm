; The slot scheduler is the sole writer. The free stack and kv_owned hold
; kpage pointers in slot mode. Only GPU addresses reach the layer tables.
%ifndef Q4_RADIX_NODES
%define Q4_RADIX_NODES 4
%endif
%if Q4_RADIX_NODES < 1 || Q4_RADIX_NODES > 256
%error "invalid Q4_RADIX_NODES"
%endif

struc kpage
    .va:       resq 1
    .refs:     resd 1               ; slot + cache
    .live:     resd 1               ; slot only
    .full:     resq 1
endstruc

; Each edge is one actual scheduler chunk, including its reduction shape.
; A chunk starting in a partial block owns the new version of that block.
struc kedge
    .state:    resq 1
    .prev:     resq 1
    .parent:   resq 1
    .touched:  resq 1
    .children: resd 1
    .count:    resd 1               ; zero means vacant
    .npage:    resq 1
    .pages:    resq (CHUNK+510)/256
    .ids:      resd CHUNK
endstruc

section .bss
alignb 8
radix_pages:  resb KV_OWNERS*KV_NBLOCKS*kpage_size
radix_edges:  resb Q4_RADIX_NODES*kedge_size
radix_end:    resq 1
radix_clock:  resq 1
%ifdef Q4_RADIX_HOT
radix_window: resq 1
%endif
radix_credit: resq 1
radix_limit:  resq KV_OWNERS
radix_path:   resq KV_OWNERS        ; root = 0, evicted = -1
%ifdef Q4_RADIX_CREDIT
radix_pending: resq KV_OWNERS       ; last prebound edge awaiting STEP
%endif

section .text
%ifndef SERVE_PREFIX
%include "kv_checkpoint.inc"
%endif

; Reserve snapshots only after the mandatory pool. If VRAM runs out we
; still have a working demand-mapped server with fewer (possibly no) edges.
radix_init:
    mov rcx,[kv_nfree]
    mov [radix_credit],rcx
    mov edx,radix_pages
.pages:
    dec rcx
    mov rax,[kv_free+rcx*8]
    mov [rdx+kpage.va],rax
    mov [kv_free+rcx*8],rdx
    add rdx,kpage_size
    test rcx,rcx
    jnz .pages
    push r12
    mov r12d,radix_edges
.allocate:
    mov rdi,[conv_bytes]
    add rdi,[ssm_bytes]
    imul rdi,[nlinear]
    imul rax,[hc_dim],40
    add rdi,rax
    xor esi,esi
    call gpu_alloc
    test rax,rax
    jz .done
    mov [r12+kedge.state],rax
    add r12,kedge_size
    cmp r12,radix_edges+Q4_RADIX_NODES*kedge_size
    jb .allocate
.done:
    mov [radix_end],r12
%ifdef Q4_RADIX_HOT
    mov rax,r12
    sub rax,radix_edges
    xor edx,edx
    mov ecx,kedge_size
    div rcx
    mov [radix_window],rax
%endif
    pop r12
    ret

; Charge the worst case before publishing the request.
radix_admit:
    KV_CHECK_INDEXED .reject
    cmp rdi,KV_NBLOCKS*256
    ja .reject
    add rdi,255
    shr rdi,8
    cmp qword [radix_credit],rdi
%ifdef Q4_RADIX_CREDIT
    jb .share
%else
    jb .reject
%endif
    mov eax,[slot_current]
    sub [radix_credit],rdi
%ifdef Q4_RADIX_CREDIT
.admit:
%endif
    mov [radix_limit+rax*8],rdi
    mov qword [radix_path+rax*8],0
    clc
    ret
.reject:
    stc
    ret

%ifdef Q4_RADIX_CREDIT
; RSI = candidate IDs, EDX = prompt length. Prove the entire saving before
; taking any references. A partial chunk could pin an extra old tail.
.share:
    mov r15,rdi
    mov r10d,edx
    xor r8d,r8d
    xor r14d,r14d
.chunk:
    mov edx,[prefill_limit]
    cmp edx,r10d
    cmova edx,r10d
    test edx,edx
    jz .reject
    test dl,dl
    jnz .reject
    call radix_prefill.find
    jnc .reject
    mov rcx,[r12+kedge.npage]
    add r14,rcx
.live:
    mov rax,[r12+kedge.pages+rcx*8-8]
    cmp dword [rax+kpage.live],0
    je .reject
    loop .live
    mov r8,r12
    sub r10d,edx
    mov rbx,r15
    sub rbx,r14
    cmp rbx,[radix_credit]
    ja .chunk

    mov r13d,[slot_current]
    mov [radix_pending+r13*8],r12
    inc dword [r12+kedge.children]   ; keep the whole path off the leaf LRU
    mov [kv_used+r13*8],r14
    sub [radix_credit],rbx
.edge:
    mov rbx,[r12+kedge.npage]
.bind:
    dec r14
    dec rbx
    mov rax,[r12+kedge.pages+rbx*8]
    mov qword [rax+kpage.full],1
    call radix_bind
    test ebx,ebx
    jnz .bind
    mov r12,[r12+kedge.parent]
    test r12,r12
    jnz .edge
    call radix_trace_credit
    mov eax,r13d
    mov rdi,r15
    jmp .admit

radix_unpin:
    mov rax,[radix_pending+rdi*8]
    test rax,rax
    jz .done
    dec dword [rax+kedge.children]
    mov qword [radix_pending+rdi*8],0
.done:
    ret
%endif

; EDI = slot. Return unused credits too (including cancel before STEP).
radix_release:
%ifdef Q4_RADIX_CREDIT
    call radix_unpin
%endif
    mov rax,[radix_limit+rdi*8]
    mov qword [radix_limit+rdi*8],0
    mov rcx,[kv_used+rdi*8]
    mov qword [kv_used+rdi*8],0
    shl edi,8
    lea rdi,[kv_owned+rdi*8]
.loop:
    test rcx,rcx
    jz .done
    dec rcx
    mov rdx,[rdi+rcx*8]
    dec dword [rdx+kpage.live]
    jz .drop
    sub rax,[rdx+kpage.full]        ; a peer retains the full block's credit
.drop:
    call radix_drop
    jmp .loop
.done:
    add [radix_credit],rax
    ret

; RDX = page. The last reference returns it to the free stack.
radix_drop:
    dec dword [rdx+kpage.refs]
    jnz .held
    mov r8,[kv_nfree]
    mov [kv_free+r8*8],rdx
    inc qword [kv_nfree]
.held:
    ret

; RAX = page, R13 = slot, R14 = logical block. The slot owns one reference.
radix_bind:
    inc dword [rax+kpage.refs]
    inc dword [rax+kpage.live]
    mov ecx,r13d
    shl ecx,8
    add ecx,r14d
    mov [kv_owned+rcx*8],rax
    mov rax,[rax+kpage.va]
    jmp kv_try_cover.map

; RDI = exclusive end position. Before any write, split the shared
; partial page (including all K/V planes) or trim its last cache pin.
radix_cover:
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea r12,[rdi+255]
    shr r12,8
    mov r13d,[slot_current]
    cmp r12,[radix_limit+r13*8]
    ja fail_gpu
    mov r14,[kv_used+r13*8]
    test byte [position],255
    jz .grow
    dec r14
    mov eax,r13d
    shl eax,8
    add eax,r14d
    mov rbx,[kv_owned+rax*8]
.tail:
    cmp dword [rbx+kpage.refs],1
    je .private
    cmp qword [kv_nfree],0
    jne .copy
    call radix_trim
    jmp .tail
.copy:
    call radix_pop
    mov r15,rax
    mov rdi,[rax+kpage.va]
    mov rsi,[rbx+kpage.va]
    mov rdx,[kv_bytes_block]
    shr rdx,2
    mov rax,[qmd_pool]
    mov [target_pool],rax
    call emit_vram_copy
    call flush_graph
    mov rdx,rbx
    dec dword [rdx+kpage.live]
    call radix_drop
    mov rax,r15
    call radix_bind
    call radix_trace_cow
.private:
    inc r14
.grow:
    cmp r14,r12
    jae .done
    call radix_pop
    call radix_bind
    call radix_trace_map
    inc r14
    jmp .grow
.done:
    mov [kv_used+r13*8],r14
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

radix_pop:
    cmp qword [kv_nfree],0
    jne .have
    call radix_trim
    jmp radix_pop
.have:
    mov rax,[kv_nfree]
    dec rax
    mov [kv_nfree],rax
    mov rax,[kv_free+rax*8]
    mov qword [rax+kpage.full],0
    ret

; Find an empty entry or evict the least recently used leaf. Never evict
; the parent we're extending. Pressure (-1) needs an occupied victim.
radix_trim:
    mov rdi,-1
    call radix_victim
    test rax,rax
    jz fail_gpu
    ret

radix_victim:
    ; Node pressure only needs a free edge. Page pressure first looks
    ; for a leaf whose removal returns a physical page immediately.
    xor r10d,r10d
    cmp rdi,-1
    sete r10b
.retry:
    mov edx,radix_edges
    xor eax,eax
    mov r9,-1
.scan:
    cmp rdx,[radix_end]
    jae .found
    cmp dword [rdx+kedge.count],0
    jne .occupied
    cmp rdi,-1
    je .next
    mov rax,rdx
    ret
.occupied:
    cmp rdx,rdi
    je .next
    cmp dword [rdx+kedge.children],0
    jne .next
    cmp r9,[rdx+kedge.touched]
    jbe .next
    test r10d,r10d
    jz .choose
    mov rcx,[rdx+kedge.npage]
.check:
    dec rcx
    mov r8,[rdx+kedge.pages+rcx*8]
    cmp dword [r8+kpage.refs],1
    je .choose
    test rcx,rcx
    jnz .check
    jmp .next
.choose:
    mov rax,rdx
    mov r9,[rdx+kedge.touched]
.next:
    add rdx,kedge_size
    jmp .scan
.found:
    test rax,rax
    jnz .evict
    ; Every leaf is pinned. Ordinary LRU can still make a shared tail
    ; writable in place or expose a reclaimable parent.
    test r10d,r10d
    jz .done
    xor r10d,r10d
    jmp .retry
.evict:
    mov rdx,[rax+kedge.parent]
    test rdx,rdx
    jz .unlink
    dec dword [rdx+kedge.children]
.unlink:
    ; Slot references survive independently. Invalidate every cursor that
    ; would otherwise mistake this entry's next occupant for its parent.
    mov ecx,KV_OWNERS
.slots:
    cmp [radix_path+rcx*8-8],rax
    jne .keep
    mov qword [radix_path+rcx*8-8],-1
.keep:
    loop .slots
    mov rcx,[rax+kedge.npage]
.pages:
    dec rcx
    mov rdx,[rax+kedge.pages+rcx*8]
    call radix_drop
    test ecx,ecx
    jnz .pages
    mov dword [rax+kedge.count],0
    push rax
    call radix_trace_evict
    pop rax
.done:
    ret

; RSI = immutable chunk IDs, EDX = exact work count. Match only a whole
; edge: a shorter final chunk can use a different projection or attention
; kernel. sb_complete still commits the same work row and token history.
radix_prefill:
    mov r13d,[slot_current]
    mov r8,[radix_path+r13*8]
    cmp r8,-1
    je forward
%ifdef Q4_RADIX_CREDIT
    call .find
    jc .hit
    jmp .miss

; R8 = parent, RSI = candidate IDs, EDX = count. CF returns a matching
; edge in R12 and advances RSI to the start of the next chunk.
.found:
    stc
.return:
    ret
.find:
    mov r9,rsi
%endif
    mov r12d,radix_edges
.lookup:
    cmp r12,[radix_end]
%ifdef Q4_RADIX_CREDIT
    jae .return
%else
    jae .miss
%endif
    cmp [r12+kedge.count],edx
    jne .next
    cmp [r12+kedge.parent],r8
    jne .next
    mov ecx,edx
    lea rdi,[r12+kedge.ids]
%ifdef Q4_RADIX_CREDIT
    mov rsi,r9
    repe cmpsd
    je .found
%else
    mov rsi,[slot_idptr]
    repe cmpsd
    je .hit
%endif
.next:
    add r12,kedge_size
    jmp .lookup
.miss:
    mov rsi,[slot_idptr]
    call forward
    ; Filling this chunk may have reclaimed the parent.
    mov r13d,[slot_current]
    mov rdi,[radix_path+r13*8]
    cmp rdi,-1
    je .done
    call radix_victim
    test rax,rax
    jnz .save
    mov qword [radix_path+r13*8],-1
.done:
    ret
.save:
    mov r12,rax
    mov rax,[radix_path+r13*8]
    mov [r12+kedge.parent],rax
    test rax,rax
    jz .root
    inc dword [rax+kedge.children]
.root:
    mov rax,[slot_cursor]
    mov ecx,[rax+work.count]
    mov [r12+kedge.count],ecx
    mov rsi,[slot_idptr]
    lea rdi,[r12+kedge.ids]
    rep movsd
    mov edi,[rax+work.pos]
    shr edi,8
    mov rcx,[kv_used+r13*8]
    sub rcx,rdi
    mov [r12+kedge.npage],rcx
    mov eax,r13d
    shl eax,8
    add eax,edi
    lea rsi,[kv_owned+rax*8]
.retain:
    dec rcx
    mov rax,[rsi+rcx*8]
    inc dword [rax+kpage.refs]
    mov [r12+kedge.pages+rcx*8],rax
    test ecx,ecx
    jnz .retain
    mov rax,[ple_prev]
    mov [r12+kedge.prev],rax
    xor ebx,ebx
    jmp .checkpoint

.hit:
    mov r14,[position]
    lea r15,[r14+rdx]
    mov [position],r15
%ifdef Q4_RADIX_CREDIT
    mov rax,[radix_pending+r13*8]
    test rax,rax
    jz .unbound
    cmp rax,r12
    jne .restore
    mov edi,r13d
    call radix_unpin
    jmp .restore
.unbound:
%endif
    shr r15,8                       ; complete blocks after this chunk
    shr r14,8
    cmp r14,[kv_used+r13*8]
    je .attach
    ; The edge includes a private version of its parent's partial tail.
    mov eax,r13d
    shl eax,8
    add eax,r14d
    mov rdx,[kv_owned+rax*8]
    dec dword [rdx+kpage.live]
    call radix_drop
.attach:
    xor ebx,ebx
.bind:
    mov rax,[r12+kedge.pages+rbx*8]
    cmp r14,r15
    jae .map
    mov qword [rax+kpage.full],1
    cmp dword [rax+kpage.live],0
    je .map
    inc qword [radix_credit]
.map:
    call radix_bind
    inc r14
    inc rbx
    cmp rbx,[r12+kedge.npage]
    jb .bind
    mov [kv_used+r13*8],r14
%ifdef Q4_RADIX_CREDIT
.restore:
%endif
    mov rax,[r12+kedge.prev]
    mov [ple_prev],rax
    mov rax,[sR]                    ; consumed by greedy_head in this same STEP
    mov [head_in],rax
    call radix_trace_hit
    mov ebx,1
.checkpoint:
    mov [radix_path+r13*8],r12
    inc qword [radix_clock]
    mov rax,[radix_clock]
%ifdef Q4_RADIX_HOT
    ; Save starts cold (including reused nodes). A hit buys one real
    ; cache turnover. Repeated hits refresh the window, never stack it.
    test ebx,ebx
    jz .ranked
    add rax,[radix_window]
.ranked:
%endif
    mov [r12+kedge.touched],rax
    mov r15,[r12+kedge.state]
    mov rax,[qmd_pool]
    mov [target_pool],rax
    xor r12d,r12d
    jmp kv_checkpoint

%macro RADIX_TRACE 1
section .rodata
%%msg: db 'Q4_RADIX ',%str(%1),10
%%len equ $-%%msg
section .text
radix_trace_%1:
    cmp byte [slot_trace],0
    je %%done
    mov edi,2
    mov esi,%%msg
    mov edx,%%len
    jmp sys_write_all
%%done:
    ret
%endmacro
RADIX_TRACE hit
RADIX_TRACE map
RADIX_TRACE cow
RADIX_TRACE evict
%ifdef Q4_RADIX_CREDIT
RADIX_TRACE credit
%endif
