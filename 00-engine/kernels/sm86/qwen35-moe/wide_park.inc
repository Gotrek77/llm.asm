; A second graph is useful when two sets of ready requests alternate.
; Only the active graph can be in flight, and submit waits for its fence.
; Keep distinct BAR mappings: QMD links and inline tables are absolute.
section .bss
alignb 8
park_pool:     resq 1
park_tail:     resq 1
park_bound:    resd SLOT_MAX
park_live:     resd 1
park_mask:     resd 1
park_index:    resd 1
park_tables:   resq 1

section .text
; Keep the regular one-entry cache if the second pool cannot be mapped.
wide_park_init:
    mov edi,[wide_limit]
    shl edi,10
    add edi,ATTN_TABLE_BYTES
    mov esi,2|8|16
    call gpu_alloc
    mov [park_pool],rax
    test rax,rax
    jz .done
    mov rdx,[wide_limit]
    shl rdx,10
    add rax,rdx
    mov [park_tables],rax
.done:
    ret

; EAX = rebuilt slot. A stale parked graph must not be revived even
; when the active plan is unrelated or was invalidated first.
wide_park_invalidate:
    cmp qword [park_tail],0
    je .done
    bt [park_mask],eax
    jnc .done
    mov qword [park_tail],0
.done:
    ret

; Only invoked on an active miss. Preserve ECX = incoming row count.
; CF=1: submit the parked plan. CF=0: bake into the free or LRU bank.
wide_park_probe:
    cmp qword [park_pool],0
    je .bake
    cmp qword [park_tail],0
    je .miss
    cmp ecx,[park_live]
    jne .miss
    ; Identical queue order is common when alternating two fixed sets.
    ; Preserve ECX even when the first differing row selects the mask path.
    mov r8d,ecx
    mov esi,wide_ids
    mov edi,park_bound
    repe cmpsd
    mov ecx,r8d
    je .reuse
    mov edx,[park_mask]
.match:
    mov eax,[wide_ids+r8*4-4]
    btr edx,eax
    jnc .miss
    dec r8d
    jnz .match
.reuse:
    call wide_park_swap
    stc
    ret
.miss:
    cmp qword [batch_head_tail],0
    je .bake
    call wide_park_swap
    mov qword [batch_head_tail],0
.bake:
    clc
    ret

; All moves below are between cached host variables. Do not exchange
; through BAR or use a locked memory XCHG. Input queues belong to the
; next submit, not to a plan, and must stay in the new scheduler order.
%macro PARK_MOVE 2-4 rax,rdx
    mov %3,[%1]
    mov %4,[%2]
    mov [%1],%4
    mov [%2],%3
%endmacro
%macro PARK_ROWS 3
    mov esi,%1
    mov edi,%2
    mov eax,%3
    call .rows
%endmacro

wide_park_swap:
    PARK_MOVE wide_pool,park_pool
    PARK_MOVE batch_head_tail,park_tail
    PARK_MOVE wide_live,park_live,eax,edx
    PARK_MOVE wide_mask,park_mask,eax,edx
    PARK_MOVE wide_index,park_index,eax,edx
    PARK_ROWS wide_bound,park_bound,SLOT_MAX*4
    PARK_MOVE wide_tables,park_tables
    ret
.rows:
    test eax,8
    jz .loop
    sub eax,8
    mov r8,[rsi+rax]
    mov r9,[rdi+rax]
    mov [rsi+rax],r9
    mov [rdi+rax],r8
.loop:
    sub eax,16
    movdqu xmm0,[rsi+rax]
    movdqu xmm1,[rdi+rax]
    movdqu [rsi+rax],xmm1
    movdqu [rdi+rax],xmm0
    jnz .loop
    ret

%unmacro PARK_MOVE 2-4
%unmacro PARK_ROWS 3
