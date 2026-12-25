; The real scheduler, controller and page tables with a CPU memory backend.
; Use two attention layers around one recurrent layer. A synthetic token
; depends on both K/V pairs, conv, SSM, PLE, both previous IDs and the head.
%define TEST_RADIX
%define Q4_BLOCKS
%define SERVE_REPLAY
%define QKV 24
%ifndef Q4_POOL_BLOCKS
%define Q4_POOL_BLOCKS 6
%endif
%include "tests/slot_http.asm"
%include "kv_blocks.inc"

section .data
nlayer: dq 3
nlinear: dq 1
conv_bytes: dq 16
ssm_bytes: dq 32
kvwidth: dq 4
kv_half: db 0
mtp_ready: db 0
q4_has_indexer: db 1
sR: dq residual
section .bss
layers: resb 3*320
tables: resb SLOT_MAX*3*4096
gdn: resb SLOT_MAX*48
history: resb SLOT_MAX*144
residual: resb 16
head_in: resq 1
qmd_pool: resq 1
target_pool: resq 1
allocated: resd 1
blocks: resb Q4_POOL_BLOCKS*16384
%ifdef Q4_RADIX
snapshots: resb Q4_RADIX_NODES*208
%endif

section .text
gpu_alloc:
    mov eax,[allocated]
    cmp eax,Q4_POOL_BLOCKS
    jae .snapshot
    cmp rdi,16384
    jne fail_gpu
    shl eax,14
    add eax,blocks
    inc dword [allocated]
    ret
.snapshot:
%ifdef Q4_RADIX
    cmp rdi,208
    jne fail_gpu
%ifdef NO_SNAPSHOT
    xor eax,eax
%else
    sub eax,Q4_POOL_BLOCKS
    cmp eax,Q4_RADIX_NODES
    jae fail_gpu
    imul eax,208
    add eax,snapshots
    inc dword [allocated]
%endif
    ret
%else
    jmp fail_gpu
%endif

emit_vram_copy:
    test edx,3
    jnz fail_gpu
    mov ecx,edx
    rep movsd
    ret

flush_graph:
%ifdef Q4_SLOT_ASYNC
    ; A synchronous copy publishes its own completion on the same
    ; semaphore, even when earlier decode rows are still being staged.
    inc qword [sequence]
    mov rax,[sequence]
    mov [peer+0x2000],rax
%endif
    ret

test_table:
    imul eax,[slot_current],3*4096
    add eax,tables
    ret
test_hist:
    imul eax,[slot_current],144
    add eax,history
    ret
test_slot_zero:
%ifdef FULL_CHUNK
    mov qword [prefill_limit],256
%else
    mov qword [prefill_limit],192
%endif
    mov qword [hc_dim],4
    mov qword [layers+320+QKV],1
    call test_hist
    mov [s_ple_hist],rax
allocate_history:
    call kv_setup
    call test_table
    mov [state_ptrs],rax
    add rax,2048
    mov [state_ptrs+8],rax
    add rax,6144
    mov [state_ptrs+32],rax
    add rax,2048
    mov [state_ptrs+40],rax
    imul eax,[slot_current],48
    add eax,gdn
    mov [state_ptrs+16],rax
    add eax,16
    mov [state_ptrs+24],rax
    ret

clear_state:
    mov qword [position],0
    mov edi,[slot_current]
    call kv_release
    mov qword [ple_prev],-1
    mov rax,[state_ptrs+16]
    mov dword [rax],0
    mov rax,[state_ptrs+24]
    mov dword [rax+28],0
    mov rax,[s_ple_hist]
    mov dword [rax+140],0
    mov dword [residual],-1
    ret

%macro ROW 1
    mov rax,[state_ptrs+%1]
    mov rax,[rax+rcx*8]
    add rax,rdx
%endmacro

%macro READ_ROW 1
    ROW %1
    rol r11d,5
    xor r11d,[rax+12]
%endmacro

%macro WRITE_ROW 1
    ROW %1
    imul r11d,43
    mov [rax+12],r11d
%endmacro

build_turn:
    mov ecx,[slot_req+8]
    mov [processed],rcx
.encode:
    movzx eax,byte [input_line+rcx-1]
    mov [text_ids+rcx*4-4],eax
    loop .encode
    ret

greedy_head:
    mov rax,[head_in]
    mov eax,[rax]
    ret

decode_step_and_head:
    push rdi
    mov rsi,rsp
    mov edx,1
    call forward
    pop rdi
    mov edi,[residual]
    jmp test_submit

forward:
    mov r12,rsi
    mov r13,rdx
    mov rdi,[position]
    add rdi,rdx
    call kv_blocks_cover
    mov r8,[state_ptrs+16]
    mov r9,[state_ptrs+24]
    mov r10,[s_ple_hist]
.token:
    mov r11d,[r12]
    imul r11d,31
    add r11d,[r8]
    imul r11d,37
    add r11d,[r9+28]
    imul r11d,41
    add r11d,[r10+140]
    xor r11d,[ple_prev]
    rol r11d,7
    add r11d,[ple_prev+4]
    mov eax,[ple_prev]
    mov [ple_prev+4],eax
    mov eax,[r12]
    mov [ple_prev],eax
    mov ecx,[position]
    test ecx,ecx
    jz .write
    dec ecx
    movzx edx,cl
    shl edx,4
    shr ecx,8
    READ_ROW 0
    READ_ROW 8
    READ_ROW 32
    READ_ROW 40
.write:
    mov ecx,[position]
    movzx edx,cl
    shl edx,4
    shr ecx,8
    WRITE_ROW 0
    WRITE_ROW 8
    WRITE_ROW 32
    WRITE_ROW 40
    mov [r8],r11d
    rol r11d,3
    mov [r9+28],r11d
    add r11d,[r12]
    mov [r10+140],r11d
    inc qword [position]
    add r12,4
    dec r13
    jnz .token
    and r11d,0x7fffffff
    mov [residual],r11d
    mov qword [head_in],residual
    ret
