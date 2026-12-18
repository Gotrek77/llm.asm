; CPU fixture for the real slot loop, scheduler and pipe framing. The
; stand-in model repeats the first input byte, one byte per token.
bits 64
default rel
%define Q4_MIXED
%define Q4_HTTP
%define TEXT_CAP 262144
%define CHUNK 512
extern sys_write_all, str_eq, parse_u64
%include "../dense/nvrm_consts.inc"
%include "engine_abi.inc"
%include "engine_abi_io.inc"
%include "host_slots.inc"

section .data
wide_opt: db '--wide-context',0
%ifdef Q4_SLOT_SAMPLE
sample_opt: db '--sample',0
%endif
is_qwen4: db 1
max_seq: dq 4096
gen_count: dq 16
prefill_limit: dq CHUNK
tok_end: dd -1
ctrl: dq peer
state_va: dq local_state
dec_pool: dq pools
delay: dq 0,2000000
section .bss
local_state: resb 16
peer: resb 0x5010
state_ptrs: resb 1024
position: resq 1
rope_va: resq 1
s_ple_emb: resq 1
s_ple_hist: resq 1
ple_prev: resq 1
dec_inv_all: resb 1
alignb 256
pools: resb SLOT_MAX*256
dec_long: resb 3
dec_fwd_cnt: resq 2
%ifndef Q4_SLOT_SAMPLE
temperature: resd 1
%endif
ids_file: resq 1
hc_dim: resq 1
prompt_text: resq 1
processed: resq 1
text_ids: resd TEXT_CAP
input_line: resb TEXT_CAP+1
piece: resb 1
%ifdef Q4_SLOT_ASYNC
alignb 8
sequence: resq 1
active_qmd: resq 1
%endif
section .text
global _start
_start:
    mov rax,[rsp+16]
    cmp dword [rax+7],'http'
    sete al
    inc al
    mov [slots_on],al
    lea rbx,[rsp+24]
.option:
    mov rdi,[rbx]
    test rdi,rdi
    jz .start
%ifdef Q4_SLOT_SAMPLE
    mov esi,sample_opt
    call str_eq
    test eax,eax
    jz .wide
    mov dword [temperature],__?float32?__(1.0)
    mov dword [sample_k],2
    mov dword [repeat_penalty],__?float32?__(2.0)
    mov qword [rng_state],43
    jmp .next
.wide:
    mov rdi,[rbx]
%endif
    mov esi,wide_opt
    call str_eq
    test eax,eax
    jz .trace
    ; Exercise the ID copy bound independently of graph_init's max_seq cap.
    mov qword [max_seq],131072
    jmp .next
.trace:
    mov rdi,[rbx]
    mov esi,slot_trace_opt
    call str_eq
    test eax,eax
    jz .count
    mov byte [slot_trace],1
.next:
    add rbx,8
    jmp .option
.count:
    mov rdi,[rbx]
    mov esi,slot_count_opt
    call str_eq
    test eax,eax
    jz .next
    add rbx,8
    mov rdi,[rbx]
    test rdi,rdi
    jz usage_error
    call parse_u64
    call slot_set_count
    jmp .next
.start:
    call slot_check_options
%ifdef TEST_RADIX
    call test_slot_zero
%endif
    call build_decode_graph
    jmp slot_loop

alloc_checked:
%ifdef TEST_RADIX
    cmp edi,3*4096
    je test_table
    cmp edi,36*4
    je test_hist
%endif
    mov eax,[slot_current]
    shl eax,8
    add eax,pools
    ret
prefill_ids:
    ret
build_decode_graph:
    mov rdi,[dec_pool]
    mov rax,[state_va]
    mov [rdi],rax
    mov dword [rdi+100],QMD_REL0_FLAGS_64B
    ret
%ifndef TEST_RADIX
allocate_history:
    ret
clear_state:
    mov qword [position],0
    ret
build_turn:
%ifdef TRACE_TURNS
    ; One byte per uncached turn, for the CPU slot replay test.
    mov eax,1
    mov edi,2
    mov esi,input_line
    mov edx,1
    syscall
%endif
    mov eax,[slot_req+8]
    mov [processed],rax
    mov ecx,eax
    mov esi,input_line
    mov edi,text_ids
.byte:
    movzx eax,byte [rsi]
    stosd
    inc rsi
    loop .byte
    ret
forward:
%ifdef TRACE_CHUNKS
    push rsi
    push rdx
    mov eax,1
    mov edi,2
    mov rsi,rsp
    mov edx,4
    syscall
    pop rdx
    pop rsi
%endif
    cmp qword [position],0
    jne .advance
    mov eax,[rsi]
    mov [ple_prev],eax
.advance:
    add [position],rdx
    mov eax,[ple_prev]
    mov rdi,[state_va]
    mov [rdi+12],eax
    ret
decode_step_and_head:
    inc qword [position]
%endif
test_submit:
    mov rax,[state_va]
    mov [rax],edi
    mov dword [rax+12],-1
    mov rdi,[dec_pool]
%ifdef Q4_SLOT_ASYNC
    inc qword [sequence]
    mov rcx,[sequence]
    mov [rdi+104],rcx
%endif
    cmp dword [rdi+100],QMD_REL0_FLAGS_64B
    jne fail_gpu
    test dword [rdi+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
    jnz fail_gpu
    cmp byte [pair_hold],0
    jne slot_queue_decode
    cmp dword [slot_queued],0
    je .solo
    call slot_queue_decode
    jmp read_winner
.solo:
    call submit_decode_and_wait
%ifndef TEST_RADIX
greedy_head:
%ifdef Q4_SLOT_SAMPLE
    mov dword [scores+'A'*4],__?float32?__(4.0)
    mov dword [scores+'B'*4],__?float32?__(4.0)
    mov dword [scores+'C'*4],__?float32?__(3.0)
%endif
%endif
read_winner:
    mov eax,35
    mov edi,delay
    xor esi,esi
    syscall
    mov rax,[state_va]
    mov eax,[rax+12]
    ret

%ifdef Q4_SLOT_ASYNC
submit_decode_and_wait:
    call submit_decode
    mov rdi,peer+0x2000
    mov rsi,[sequence]
    jmp gpu_wait_u64

submit_decode:
    cmp qword [active_qmd],0
    jne fail_gpu
    mov [active_qmd],rdi
    ret

; Advance the device only as far as the requested fence. Merge stderr
; with stdout to observe each release relative to actual pipe writes.
gpu_wait_u64:
    cmp rdi,peer+0x2000
    jne fail_gpu
    mov rax,[rdi]
    cmp rax,rsi
    jae .done
    mov rdx,[active_qmd]
    test rdx,rdx
    jz fail_gpu
    cmp dword [rdx+100],QMD_REL0_FLAGS_64B
    jne fail_gpu
%ifdef TEST_RADIX
    ; Staging a row may leave a gap before the first submitted fence.
    mov rax,[rdx+104]
    cmp rax,[rdi]
    jbe fail_gpu
%else
    inc rax
    cmp [rdx+104],rax
    jne fail_gpu
%endif
    mov [rdi],rax
    mov rax,[rdx]
    mov ecx,[rax]
    test ecx,ecx
    jnz .winner
    mov ecx,[tok_end]
.winner:
    mov [rax+12],ecx
    xor eax,eax
    test dword [rdx+QMD_DEP0_CTRL_OFF],1
    jz .advance
    mov eax,[rdx+QMD_DEP0_PTR_OFF]
    shl rax,8
.advance:
    mov [active_qmd],rax
    cmp byte [slot_trace],0
    jne gpu_wait_u64
    push rdi
    push rsi
    mov eax,1
    mov edi,2
    mov esi,release_byte
    mov edx,1
    syscall
    pop rsi
    pop rdi
    jmp gpu_wait_u64
.done:
    ret
release_byte: db '!'
%else
; One QMD per slot. Only a reachable node writes its winner.
submit_decode_and_wait:
    mov ecx,SLOT_MAX
.node:
    mov rax,[rdi]
    mov edx,[rax]
    mov [rax+12],edx
    cmp dword [rdi+100],0
    jne .fence
    mov eax,[rdi+QMD_DEP0_CTRL_OFF]
    and eax,QMD_DEP0_MASK
    cmp eax,QMD_DEP0_LINK
    jne fail_gpu
    mov edi,[rdi+QMD_DEP0_PTR_OFF]
    shl rdi,8
    loop .node
    jmp fail_gpu
.fence:
    cmp rdi,[dec_pool]
    jne fail_gpu
    ret
%endif
decode_token_piece:
    mov [piece],dil
    mov esi,piece
    mov edx,1
    ret
usage_error:
%ifdef Q4_SLOT_ASYNC
    call slot_drain
%endif
fail_gpu:
    mov edi,1
    jmp exit
success:
    xor edi,edi
exit:
    mov eax,60
    syscall

%ifdef Q4_SLOT_SAMPLE
extern exp_f64, parse_f32
%include "host_sampling.asm"
section .data
vocab: dq 256
logits: dq scores
stage: dq 0
newline: db 10,0
section .bss
first_id: resd 1
scores: resd 256
section .text
decode_step_and_head.capacity equ fail_gpu
decode_and_sample equ fail_gpu
next_option equ fail_gpu
sys_print_u64 equ fail_gpu
sys_write_str equ fail_gpu
gpu_alloc:
    mov eax,sample_logit_buf
    ret
gpu_dma_copy:
    mov rcx,rdx
    rep movsb
    ret
%endif
