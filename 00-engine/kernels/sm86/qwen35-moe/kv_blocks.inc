; Physical blocks are exclusive unless shared by Q4_RADIX. Each spans
; 256 consecutive token rows in every attention layer, K followed by V.
; [state_ptrs] points at the slot's stable VRAM pointer table, not the data.
%define KV_NBLOCKS 256               ; 65536 positions per slot
%ifdef Q4_MIXED
%include "slot_limit.inc"
%define KV_OWNERS SLOT_MAX
%else
%define KV_OWNERS 1
%endif
section .bss
alignb 8
kv_table: resq KV_OWNERS
kv_used: resq KV_OWNERS
kv_owned: resq KV_OWNERS*KV_NBLOCKS
kv_free: resq KV_OWNERS*KV_NBLOCKS
kv_nfree: resq 1
kv_plane: resq 1
kv_bytes_block: resq 1
section .text
kv_slot:
%ifdef Q4_MIXED
    mov eax,[slot_current]
%else
    xor eax,eax
%endif
    ret

kv_setup:
    cmp byte [mtp_ready],0
    jne usage_error
    mov rax,[kvwidth]
    shl rax,10
    mov cl,[kv_half]
    shr rax,cl
    mov [kv_plane],rax
    mov qword [kv_bytes_block],0
    xor ecx,ecx
    mov edx,layers
.layer:
    cmp qword [rdx+QKV],0
    jne .next
    add [kv_bytes_block],rax
    add [kv_bytes_block],rax
.next:
    add rdx,320
    inc ecx
    cmp rcx,[nlayer]
    jb .layer
    mov rdi,[nlayer]
    shl rdi,12
    mov esi,2|16
    call alloc_checked
    mov rdx,rax
    call kv_slot
    mov [kv_table+rax*8],rdx
    ret

%ifdef Q4_MIXED
; EDI = full slot capacity in blocks. Cap this for oversubscribed serving.
; If the driver cannot map a block, fail startup before accepting a peer.
kv_reserve_pool:
    cmp edi,KV_OWNERS*KV_NBLOCKS
    ja fail_gpu
%ifdef Q4_POOL_BLOCKS
%if Q4_POOL_BLOCKS < 1 || Q4_POOL_BLOCKS > KV_OWNERS*KV_NBLOCKS
%error "invalid Q4_POOL_BLOCKS"
%endif
    mov eax,Q4_POOL_BLOCKS
    cmp edi,eax
    cmova edi,eax
%endif
    push r12
    mov r12d,edi
.next:
    mov rdi,[kv_bytes_block]
    xor esi,esi
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    mov rcx,[kv_nfree]
    mov [kv_free+rcx*8],rax
    inc rcx
    mov [kv_nfree],rcx
    cmp rcx,r12
    jb .next
    pop r12
%ifdef Q4_RADIX
    jmp radix_init
%else
    ret
%endif
%endif

; EDI = owner. Called only after the final graph fence. Revoke the
; logical range; a future admit replaces entries before they are read.
kv_release:
%ifdef Q4_RADIX
    cmp byte [slots_on],0
    jne radix_release
%endif
    mov rcx,[kv_used+rdi*8]
    mov qword [kv_used+rdi*8],0
    shl edi,8
    mov rax,[kv_nfree]
.next:
    test rcx,rcx
    jz .done
    dec rcx
    lea rdx,[rdi+rcx]
    mov rdx,[kv_owned+rdx*8]
    mov [kv_free+rax*8],rdx
    inc rax
    jmp .next
.done:
    mov [kv_nfree],rax
    ret

; RDI = required sequence length. Host writes each new table entry before
; the submission fence. Every plane has 256 u64 block addresses.
kv_blocks_cover:
%ifdef Q4_MIXED
    cmp byte [slots_on],0
%ifdef Q4_RADIX
    jne radix_cover
%else
    jne .ready
%endif
%endif
    call kv_try_cover
    jc fail_gpu                    ; standalone inference
.ready:
    ret

%macro KV_CHECK_INDEXED 1
    ; Indexed attention becomes sparse at 2052 rows. Neither sparse
    ; kernel follows block tables. Reject before mutating any lease.
    cmp byte [q4_has_indexer],0
    je %%dense
    cmp rdi,2052
    jae %1
%%dense:
%endmacro

; CF on failure. A resident request cannot grow the pool during admission.
kv_try_cover:
    push r12
    push r13
    push r14
    KV_CHECK_INDEXED .reject
    lea r12,[rdi+255]
    shr r12,8
    cmp r12,KV_NBLOCKS
    ja fail_gpu
    call kv_slot
    mov r13d,eax
    mov r14,[kv_used+r13*8]
%ifdef Q4_MIXED
    ; Single scheduler thread: the free count is stable until .grow.
    ; Reject before changing any plane pointer or taking a block.
    cmp byte [slots_on],0
    je .grow
    mov rax,[kv_nfree]
    add rax,r14
    cmp rax,r12
    jb .reject
%endif
.grow:
    cmp r14,r12
    jae .done
    mov rax,[kv_nfree]
    test rax,rax
    jz .allocate
    dec rax
    mov [kv_nfree],rax
    mov rax,[kv_free+rax*8]
    jmp .insert
.allocate:
    mov rdi,[kv_bytes_block]
    xor esi,esi
    call gpu_alloc
    test rax,rax
    jz .oom
.insert:
    mov ecx,r13d
    shl ecx,8
    add ecx,r14d
    mov [kv_owned+rcx*8],rax
%ifdef Q4_RADIX
    call .map
    inc r14
    jmp .grow
; R13 = slot, R14 = logical block, RAX = physical VA.
.map:
%endif
    mov rdi,[kv_table+r13*8]
    lea rdi,[rdi+r14*8]
    mov rsi,[kv_plane]
    mov edx,layers
    xor ecx,ecx
.layer:
    cmp qword [rdx+QKV],0
    jne .skip
    mov [rdi],rax
    add rax,rsi
    mov [rdi+2048],rax
    add rax,rsi
.skip:
    add rdi,4096
    add rdx,320
    inc ecx
    cmp rcx,[nlayer]
    jb .layer
%ifdef Q4_RADIX
    ret
%else
    inc r14
    jmp .grow
%endif
.done:
    mov [kv_used+r13*8],r14
    clc
    jmp .return
.oom:
    mov [kv_used+r13*8],r14
    mov edi,r13d
    call kv_release
.reject:
    stc
.return:
    pop r14
    pop r13
    pop r12
    ret

%ifdef Q4_RADIX
%include "kv_radix.inc"
%endif
