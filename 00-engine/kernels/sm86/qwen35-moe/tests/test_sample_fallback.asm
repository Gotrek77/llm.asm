; Reject shortlist and sysmem allocations once each and change the winning logit between draws.
bits 64
default rel
global _start
extern exp_f64
%macro OP_EX 5
    jmp failed
%endmacro
%macro ARG64_AT 2
%endmacro
%include "host_sampling.asm"

_start:
    mov dword [temperature],__?float32?__(1.0)
    mov dword [sample_k],1
    mov qword [rng_state],42
    mov dword [scores+64*4],__?float32?__(2.0)
    call sample_logits
    cmp eax,64
    jne failed
    mov dword [scores+3*4],__?float32?__(3.0)
    call sample_logits
    cmp eax,3
    jne failed
    cmp dword [attempts],2
    jne failed
    xor edi,edi
    jmp exit
gpu_alloc:
    inc dword [attempts]
    xor eax,eax
    ret
gpu_dma_copy:
    mov rcx,rdx
    rep movsb
    ret
next_option:
parse_f32:
usage_error:
sys_print_u64:
sys_write_str:
success:
flush_graph:
decode_and_sample:
decode_step_and_head:
.capacity:
failed:
    mov edi,1
exit:
    mov eax,60
    syscall

section .data
stage: dq buffer
logits: dq scores
vocab: dq 128
newline: db 10,0
section .bss
alignb 64
buffer: resd 128
scores: resd 128
position: resq 1
max_seq: resq 1
gen_count: resq 1
first_id: resd 1
attempts: resd 1
qmd_pool: resq 1
target_pool: resq 1
grid_y: resd 1
grid_z: resd 1
args: resq 3
