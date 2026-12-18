section .data
temperature:    dd 0.0
sample_p:       dd 1.0
sample_k:       dd 40
repeat_penalty: dd 1.0
; Optional veto over what may be sampled (0 = none): eax = token id -> eax = 0 to rule
; the token out. Asked in order of likelihood, so it sees few tokens when most pass.
; It must preserve every register but rax.
sample_gate:    dq 0
section .rodata
uniform_scale:  dq 0x3ca0000000000000  ; 2^-53
exp_floor:      dq -708.0
section .bss
alignb 8
rng_state:      resq 1
sample_row:     resq 1                  ; GPU address of the logits row being sampled
sample_heap:    resq 262144
sample_mass:    resq 262144
sample_ids:     resd 262144
sample_history: resd 65536
sample_seen:    resd 8192
%ifndef BAREMETAL_BRIDGE
sample_logit_sys: resq 1                ; cached sysmem logits: 0 = not tried yet, -1 = allocation failed
%endif
alignb 64
sample_logit_buf: resd 262144           ; host-RAM copy of the logits (see sample_logits)
section .text

%ifndef BAREMETAL_BRIDGE
; gpu_alloc flags (dense/nvrm.asm): sysmem | CPU mapping at the GPU VA | low VA | cached.
SAMPLE_SYS_FLAGS equ 1|2|8|32
%endif

sampling_decimal:
    call next_option
    mov rsi,rdi
    cmp byte [rsi],'.'
    jne .first
    inc rsi
.first:
    movzx eax,byte [rsi]
    sub eax,'0'
    cmp eax,9
    ja usage_error
    call parse_f32
    cmp byte [rdi],0
    jne usage_error
    movd eax,xmm0
    cmp eax,0x7f800000
    jae usage_error
    ret

init_sampling:
    cmp dword [temperature],0
    je .done
    cmp qword [rng_state],0
    jne .done
    mov eax,318                     ; getrandom
    mov edi,rng_state
    mov esi,8
    xor edx,edx
    syscall
    cmp eax,-4
    je init_sampling
    cmp eax,8
    jne usage_error
    cmp qword [rng_state],0
    je init_sampling
.done:
    ret

sample_numbers:
    mov r15,[gen_count]
.loop:
    test r15,r15
    jz success
    mov edi,[first_id]
    mov rcx,[position]
    cmp rcx,[max_seq]
    jae decode_step_and_head.capacity
    mov [sample_history+rcx*4],edi
    call decode_and_sample
    mov [first_id],eax
    mov edi,eax
    call sys_print_u64
    mov edi,newline
    call sys_write_str
    dec r15
    jmp .loop

; A max heap orders finite FP32 logits and breaks ties by ascending token ID.
; EAX is the hole, RDX the entry to insert, R8D the current heap size.
sample_sift:
    lea ecx,[rax*2+1]
    cmp ecx,r8d
    jae .store
    mov rsi,[sample_heap+rcx*8]
    lea edi,[rcx+1]
    cmp edi,r8d
    jae .child
    cmp rsi,[sample_heap+rdi*8]
    cmovb ecx,edi
    mov rsi,[sample_heap+rcx*8]
.child:
    cmp rdx,rsi
    jae .store
    mov [sample_heap+rax*8],rsi
    mov eax,ecx
    jmp sample_sift
.store:
    mov [sample_heap+rax*8],rdx
    ret

%ifdef RESIDENT_TOP2
extern k_top2_pairs,k_top2_draw
section .bss
alignb 8
resident_pairs: resq 1
%ifdef RESIDENT_TRACE
resident_seen: resb 1
%endif
section .text

; The CLI distribution is immutable. The serving ABI changes it per request.
init_resident_top2:
    cmp byte [serve_abi_mode],0
    jne .done
    cmp byte [bench_mode],0
    jne .done
    cmp dword [sample_k],2
    jne .done
    cmp dword [sample_p],0x3f800000
    jne .done
    cmp dword [repeat_penalty],0x3f800000
    jne .done
    cmp qword [vocab],2
    jb .done
    cmp dword [temperature],0x39800000  ; [2^-12, 2^12]
    jb .done
    cmp dword [temperature],0x45800000
    ja .done
    mov edi,8192                     ; 256 sorted pairs, then private RNG state
    mov esi,2|16
    call gpu_alloc
    test rax,rax
    jz .done
    mov [resident_pairs],rax
    mov rdx,[rng_state]
    mov [rax+4096],rdx
    sfence
.done:
    ret

; Replace both argmax passes inside the persistent graph, or append to prefill.
emit_resident_top2:
    mov dword [grid_y],1
    mov dword [grid_z],1
    ARG64_AT 0,[logits]
    ARG64_AT 8,[resident_pairs]
    ARG32_AT 16,[vocab]
    OP_EX k_top2_pairs,256,128,32,1024
    ARG64_AT 0,[resident_pairs]
    mov rax,[ctrl]
    add rax,0x300c
    mov [args+8],rax
    movss xmm0,[one]
    divss xmm0,[temperature]
    movss [args+16],xmm0
    OP_EX k_top2_draw,1,256,32,1024
    ret

resident_result:
    mov rdx,[ctrl]
    mov eax,[rdx+0x300c]
    cmp eax,-1
    je .uncertain
%ifdef RESIDENT_TRACE
    cmp byte [resident_seen],0
    jne .done
    mov byte [resident_seen],1
    push rax
    lea rsi,[.msg]
    mov edx,.done-.msg
    mov edi,2
    mov eax,1
    syscall
    pop rax
    ret
.msg: db 'resident top2 draw',10
.done:
%endif
    ret
.uncertain:
    ; The kernel deliberately left its state unadvanced. Replay exactly once.
    mov rdx,[resident_pairs]
    mov rax,[rdx+4096]
    mov [rng_state],rax
    call sample_logits.cpu
    mov rdx,[resident_pairs]
    mov rcx,[rng_state]
    mov [rdx+4096],rcx
    sfence
    ret
%endif

%ifdef GPU_SAMPLE
extern k_sample_bounds,k_sample_gather
; 262144 FP32 scores plus 4096 tile bounds (reused for the selected IDs).
%define TILE_IDS (262144*4)
section .bss
sample_host: resq 1
section .text

; R12 = mapped host scores, R14D = number of tiles to retain.
; Keep the K strongest unpenalized tiles and every tile touched by the
; last 64 tokens. Each discarded tile loses to at least K distinct IDs,
; even when the repeat penalty changes the order within a selected tile.
sample_tiles:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov dword [grid_y],1
    mov dword [grid_z],1
    ARG64_AT 0,[sample_row]
    lea rax,[r12+TILE_IDS]
    mov [args+8],rax
    mov esi,[vocab]
    shr esi,6
    OP_EX k_sample_bounds,rsi,32,16,1024
    call flush_graph

    mov r13d,[vocab]
    shr r13d,6
    xor ecx,ecx
.bounds:
    mov eax,[r12+TILE_IDS+rcx*4]
    shl rax,32
    or rax,rcx
    not rax                         ; larger score, then lower tile ID
    mov [sample_heap+rcx*8],rax
    inc ecx
    cmp ecx,r13d
    jb .bounds
    cmp dword [repeat_penalty],0x3f800000
    je .rank
    mov rcx,[position]
    sub rcx,64
    jnc .force
    xor ecx,ecx
.force:
    cmp rcx,[position]
    jae .rank
    mov eax,[sample_history+rcx*4]
    shr eax,6
    mov dword [sample_heap+rax*8+4],-1
    inc rcx
    jmp .force
.rank:
    call sample_logits.make_heap
    xor r15d,r15d
.select:
    mov eax,[sample_heap]
    not eax
    mov [r12+TILE_IDS+r15*4],eax
    inc r15d
    cmp r15d,r14d
    je .gather
    dec r8d
    mov rdx,[sample_heap+r8*8]
    xor eax,eax
    call sample_sift
    jmp .select
.gather:
    ARG64_AT 0,[sample_row]
    lea rax,[r12+TILE_IDS]
    mov [args+8],rax
    mov [args+16],r12
    OP_EX k_sample_gather,r14,32,16,1024
    jmp flush_graph
%endif

sample_logits:
%ifdef RESIDENT_TOP2
    cmp qword [resident_pairs],0
    jne resident_result
.cpu:
%endif
    mov rsi,[logits]
; sample_logits.from: RSI = GPU address of the logits to sample (one vocab row).
.from:
    mov [sample_row],rsi
    push r12
    push r13
    push r14
    push r15
%ifdef GPU_SAMPLE
    xor r14d,r14d
    cmp qword [sample_gate],0       ; vetoes may exhaust the shortlist
    jne .dense
    mov eax,[sample_k]
    test eax,eax
    jz .dense
    test byte [vocab],63
    jnz .dense
    cmp dword [repeat_penalty],0x3f800000
    je .size
    add eax,64
    jc .dense
.size:
    mov ecx,[vocab]
    shr ecx,6
    cmp eax,ecx
    jae .dense
    mov r12,[sample_host]
    cmp r12,-1                     ; allocation failed on a previous draw
    je .dense
    mov r14d,eax
    test r12,r12
    jnz .tiles_ready
    mov edi,TILE_IDS+4096*4
    mov esi,1|2|8|32                ; cached CPU/GPU shared system memory
    call gpu_alloc
    test rax,rax
    jz .failed
    mov [sample_host],rax
    mov r12,rax
.tiles_ready:
    call sample_tiles
    jmp .scores
.failed:
    mov qword [sample_host],-1
    xor r14d,r14d
.dense:
%endif
%ifndef BAREMETAL_BRIDGE
    ; The copy engine writes the logits straight into cached system memory, so the
    ; CPU reads them from RAM. Reading them back through the PCIe BAR ([stage]) cost
    ; ~7 ms per token on Qwen4 (248320 logits), more than the decode step itself.
    ; If the buffer cannot be allocated, fall back to [stage] below (tried once).
    mov rdi,[sample_logit_sys]
    cmp rdi,-1
    je .stage
    test rdi,rdi
    jnz .dma
    mov rdi,[vocab]
    shl rdi,2
    mov esi,SAMPLE_SYS_FLAGS
    call gpu_alloc
    test rax,rax
    jnz .allocated
    mov qword [sample_logit_sys],-1
    jmp .stage
.allocated:
    mov [sample_logit_sys],rax
    mov rdi,rax
.dma:
    mov rsi,[sample_row]
    mov rdx,[vocab]
    shl rdx,2
    call gpu_dma_copy
    mov r12,[sample_logit_sys]
    jmp .loaded
.stage:
%endif
    mov rdi,[stage]
    mov rsi,[sample_row]
    mov rdx,[vocab]
    shl rdx,2
    call gpu_dma_copy
    ; [stage] is GPU memory seen through the PCIe BAR: every CPU load is a slow,
    ; uncached bus read (dword loads made sampling ~10x slower than decoding).
    ; Copy it once to RAM with 64-byte streaming loads, then work on the copy.
    mov rsi,[stage]
    lea rdi,[sample_logit_buf]
    mov rcx,[vocab]
    add rcx,15
    shr rcx,4                           ; 64-byte blocks (vocab <= 262144)
    jz .copy_done
.copy:
    movntdqa xmm0,[rsi]
    movntdqa xmm1,[rsi+16]
    movntdqa xmm2,[rsi+32]
    movntdqa xmm3,[rsi+48]
    movdqa [rdi],xmm0
    movdqa [rdi+16],xmm1
    movdqa [rdi+32],xmm2
    movdqa [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .copy
.copy_done:
    lea r12,[sample_logit_buf]
.loaded:
%ifdef GPU_SAMPLE
.scores:
%endif
    mov r13d,[vocab]
    cmp dword [repeat_penalty],0x3f800000
    je .heap
    mov r9,[position]
    mov ecx,64
    cmp r9,rcx
    cmovb ecx,r9d
    sub r9,rcx
    mov r10,r9
    movss xmm1,[repeat_penalty]
.penalty:
    cmp r9,[position]
    jae .clear
    mov eax,[sample_history+r9*4]
    inc r9
    bts [sample_seen],eax
    jc .penalty
    movss xmm0,[r12+rax*4]
    test dword [r12+rax*4],0x80000000
    jnz .negative
    divss xmm0,xmm1
    jmp .save
.negative:
    mulss xmm0,xmm1
.save:
    movss [r12+rax*4],xmm0
    jmp .penalty
.clear:
    cmp r10,[position]
    jae .heap
    mov eax,[sample_history+r10*4]
    btr [sample_seen],eax
    inc r10
    jmp .clear
.heap:
    xor ecx,ecx
%ifdef GPU_SAMPLE
    xor edi,edi
    xor r15d,r15d
    test r14d,r14d
    jz .key
.tile:
    mov ecx,[r12+TILE_IDS+r15*4]
    shl ecx,6
%endif
.key:
    mov eax,[r12+rcx*4]
    cdq
    or edx,0x80000000
    xor eax,edx
    shl rax,32
    mov edx,ecx
    not edx
    or rax,rdx
%ifdef GPU_SAMPLE
    mov [sample_heap+rdi*8],rax
    inc ecx
    inc edi
    test ecx,63
    jnz .in_tile
    test r14d,r14d
    jz .in_tile
    inc r15d
    cmp r15d,r14d
    jb .tile
    mov r13d,edi
    jmp .build
.in_tile:
    cmp ecx,r13d
    jb .key
.build:
    call .make_heap
    jmp .ready
.make_heap:
%else
    mov [sample_heap+rcx*8],rax
    inc ecx
    cmp ecx,r13d
    jb .key
%endif
    mov r8d,r13d
    mov r9d,r13d
    shr r9d,1
.heapify:
    test r9d,r9d
%ifdef GPU_SAMPLE
    jz .built
%else
    jz .ready
%endif
    dec r9d
    mov eax,r9d
    mov rdx,[sample_heap+rax*8]
    call sample_sift
    jmp .heapify
%ifdef GPU_SAMPLE
.built:
    ret
%endif
.ready:
    mov r14d,[sample_k]
    test r14d,r14d
    cmovz r14d,r13d
    cmp r14d,r13d
    cmova r14d,r13d
    cvtss2sd xmm9,[temperature]
    xorpd xmm10,xmm10
    xor r15d,r15d
.pop:
    mov eax,[sample_heap]
    not eax
    cmp qword [sample_gate],0
    je .take
    call [sample_gate]
    test eax,eax
    mov eax,[sample_heap]
    not eax
    jz .drop
.take:
    test r15d,r15d
    jnz .scaled
    cvtss2sd xmm8,[r12+rax*4]       ; maximum before temperature scaling
.scaled:
    mov [sample_ids+r15*4],eax
    cvtss2sd xmm0,[r12+rax*4]
    subsd xmm0,xmm8
    divsd xmm0,xmm9
    maxsd xmm0,[exp_floor]
    call exp_f64
    addsd xmm10,xmm0
    movsd [sample_mass+r15*8],xmm10
    inc r15d
    cmp r15d,r14d
    jae .nucleus
.drop:
    dec r8d
    jz .spent
    mov rdx,[sample_heap+r8*8]
    xor eax,eax
    call sample_sift
    jmp .pop
.spent:                             ; the gate passed fewer than k tokens
    test r15d,r15d
    jnz .nucleus
    jmp .ret                        ; it passed none: eax = the last one it refused
.nucleus:
    cvtss2sd xmm0,[sample_p]
    mulsd xmm0,xmm10
    xor ecx,ecx
.cut:
    movsd xmm1,[sample_mass+rcx*8]
    inc ecx
    ucomisd xmm1,xmm0
    jb .cut
    lea r9d,[rcx-1]
    mov rax,[rng_state]
    mov rdx,rax
    shr rdx,12
    xor rax,rdx
    mov rdx,rax
    shl rdx,25
    xor rax,rdx
    mov rdx,rax
    shr rdx,27
    xor rax,rdx
    mov [rng_state],rax
    mov rdx,0x2545f4914f6cdd1d
    imul rax,rdx
    shr rax,11
    cvtsi2sd xmm0,rax
    mulsd xmm0,[uniform_scale]
    mulsd xmm0,xmm1
    xor ecx,ecx
.pick:
    cmp ecx,r9d
    je .found
    ucomisd xmm0,[sample_mass+rcx*8]
    jb .found
    inc ecx
    jmp .pick
.found:
    mov eax,[sample_ids+rcx*4]
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    ret
