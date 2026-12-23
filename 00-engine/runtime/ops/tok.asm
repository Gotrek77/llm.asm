; ============================================================================
; runtime/ops/tok.asm - the tokenizers a graph program can name (its
; "tokenizer" line), behind one interface for the op runtime:
;   tok_init(edi = kind) -> rax 0 | -1      the GGUF's vocabulary and merges
;   tok_encode(rdi = text, rsi = bytes, rdx = ids out, rcx = room) -> rax ids
;   tok_piece(edi = id) -> rax = bytes, rdx = length
;   tok_special(rdi = NUL-terminated) -> eax = its id (0: none)
; and, for a host with asm-llm-gpu's command line (main.asm):
;   ops_encode_prompt(rdi = NUL-terminated text, rsi = ids out, rdx = room,
;       rcx = 1 raw | 0 chat template, r8 = think, r9 = 1 BOS) -> rax ids | -1
;   ops_is_eos(edi = id) -> eax 1 when it ends a turn
;   ops_bench_ids(rdi = ids out, rsi = count): --bench-pp's prompt
; or with qwen35's:
;   ops_q35_prompt(rdi = NUL-terminated text, rsi = ids out, edx = 1 raw,
;       ecx = 1 no think) -> rax ids | -1: the first turn's ids, as
;       qwen35's build_turn makes them
;   ops_q35_end() -> eax: the token that ends a turn (<|im_end|>)
; Kind 1, dense: kernels/sm86/dense's tokenizer (gguf_loader's gg_parse,
; tokenizer_gguf's gg_encode_prompt), as asm-llm-gpu runs it. Kind 2,
; qwen35: kernels/sm86/qwen35-moe's host_tokenizer.asm, included here
; unmodified, as qwen35 runs it. Each program gets the ids its engine gets.
; (host_tokenizer.asm's g_ctx is the shared tokenizer's context, which the
; dense tokenizer uses too: one kind at a time.)
; ============================================================================
bits 64
default rel

%include "constants.inc"
%include "gguf_consts.inc"

%define TEXT_CAP_DENSE  65536

extern gg_parse, gg_encode_prompt, gg_arch, gg_im_end, g_env, kv_find, sys_write_all
extern vocab
global tok_init, tok_encode, tok_piece, tok_special
global ops_encode_prompt, ops_is_eos, ops_bench_ids, ops_q35_prompt, ops_q35_end

; Kind 2's entries keep rbx, rbp and r12 - r15 for the caller (and carry
; nothing in them across host_tokenizer.asm's code, which uses them); an
; error there (fatal) returns -1 from the entry that set saved_rsp
%macro Q35_ENTRY 0
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [rel saved_rsp],rsp
%endmacro

section .text
; tok_init(edi = kind) -> rax 0 | -1
tok_init:
    mov [rel kind],edi
    cmp edi,2
    je .q35
    cmp edi,1
    jne .bad
    mov rax,[rel g_env]
    mov rdi,[rax]                       ; bm_env +0: the GGUF
    mov rsi,[rax+8]                     ; +8: its bytes
    call gg_parse
    test eax,eax
    jnz .bad
    xor eax,eax
    ret
.bad:
    mov rax,-1
    ret
.q35:
    Q35_ENTRY
    call tokenizer_init
    xor eax,eax
    jmp unwind

; fatal(rdi = message): host_tokenizer.asm's error exit: -1 from the entry
fatal:
    mov rsp,[rel saved_rsp]
    mov rax,-1
unwind:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; gg_meta(rdi = key) -> rax = the value's type field, or 0 (what
; host_tokenizer.asm reads the vocabulary through)
gg_meta:
    call kv_find
    test rax,rax
    jz .r
    sub rax,4
.r: ret

; tok_encode(rdi = text, rsi = bytes, rdx = ids out, rcx = room) -> rax = ids
tok_encode:
    xor eax,eax
    test rsi,rsi
    jz .z
    test rcx,rcx
    jz .z
    cmp dword [rel kind],2
    je .q35
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r12,rdx
    mov r13,rcx
    mov ecx,TEXT_CAP_DENSE - 1
    cmp rsi,rcx
    cmova rsi,rcx
    mov rcx,rsi
    mov rsi,rdi
    lea rdi,[rel text_buf]
    rep movsb
    mov byte [rdi],0
    lea rdi,[rel text_buf]
    mov rsi,r12
    mov rdx,r13
    mov ecx,1                           ; the text alone, no template
    xor r8d,r8d
    xor r9d,r9d                         ; no BOS
    call gg_encode_prompt
    test rax,rax
    jns unwind
    xor eax,eax
    jmp unwind
.z: ret
.q35:
    ; at most min(bytes, room, 65536) bytes (BPE emits at most one id per
    ; byte)
    Q35_ENTRY
    cmp rsi,rcx
    cmova rsi,rcx
    mov eax,TEXT_CAP_DENSE
    cmp rsi,rax
    cmova rsi,rax
    mov [rel q_ids],rdx
    mov rax,rdi
    mov rdi,rdx
    mov rdx,rsi
    mov rsi,rax
    call encode_text
    mov rax,rdi
    sub rax,[rel q_ids]
    shr rax,2
    jmp unwind

; ops_q35_prompt(rdi = NUL-terminated text, rsi = ids out, edx = 1 raw,
; ecx = 1 no think) -> rax = ids, or -1: qwen35's build_turn for the first
; turn (raw: the text, its markers as their ids; else the chat template:
; <|im_start|>user, the text, <|im_end|>, <|im_start|>assistant, <think>
; and, with no think, an empty thought). The text is at most 262112 bytes;
; ids has room for one id per byte and 32 more.
ops_q35_prompt:
    Q35_ENTRY
    mov [rel q_text],rdi
    mov [rel q_ids],rsi
    mov [rel q_raw],edx
    mov [rel q_nothink],ecx
    xor eax,eax
.len:
    cmp byte [rdi+rax],0
    je .lend
    inc rax
    jmp .len
.lend:
    cmp rax,262144 - 32                 ; (host_tokenizer.asm's TEXT_CAP - 32)
    ja fatal
    mov rdx,rax
    mov rsi,[rel q_text]
    mov rdi,[rel q_ids]
    cmp dword [rel q_raw],0
    je .chat
    call encode_raw
    jmp .done
.chat:
    mov [rel q_len],rdx
    mov eax,[rel tok_start]
    stosd
    lea rsi,[rel q_user]
    mov edx,5
    call encode_text
    mov rsi,[rel q_text]
    mov rdx,[rel q_len]
    call encode_text
    mov eax,[rel tok_end]
    stosd
    lea rsi,[rel q_lf]
    mov edx,1
    call encode_text
    mov eax,[rel tok_start]
    stosd
    lea rsi,[rel q_assistant]
    mov edx,10
    call encode_text
    mov eax,[rel tok_think]
    stosd
    cmp dword [rel q_nothink],0
    je .think
    lea rsi,[rel q_lf2]
    mov edx,2
    call encode_text
    mov eax,[rel tok_think_end]
    stosd
    lea rsi,[rel q_lf2]
    mov edx,2
    call encode_text
    jmp .done
.think:
    lea rsi,[rel q_lf]
    mov edx,1
    call encode_text
.done:
    mov rax,rdi
    sub rax,[rel q_ids]
    shr rax,2
    jmp unwind

; ops_q35_end() -> eax = <|im_end|>'s id
ops_q35_end:
    mov eax,[rel tok_end]
    ret

; ops_encode_prompt: gg_encode_prompt's arguments and result
ops_encode_prompt:
    jmp gg_encode_prompt

; ops_is_eos(edi = id) -> eax 1: asm-llm-gpu's end of a turn (the chat
; template's end token, or the GGUF's end-of-sequence ids)
ops_is_eos:
    mov eax,1
    cmp qword [rel gg_arch],0
    je .model
    cmp edi,[rel gg_im_end]
    je .r
.model:
    mov ecx,edi
    lea rdx,[rel g_ctx]
    cmp rcx,[rdx+CTX_EOS_1]
    je .r
    cmp rcx,[rdx+CTX_EOS_2]
    je .r
    xor eax,eax
.r: ret

; ops_bench_ids(rdi = ids out, rsi = count): asm-llm-gpu --bench-pp's
; prompt, (i + 100) & 0x3fff for id i, modulo the vocabulary
ops_bench_ids:
    lea rcx,[rel g_ctx]
    mov r8,[rcx+CTX_VOCAB_SIZE]
    xor ecx,ecx
.l: cmp rcx,rsi
    jae .r
    lea eax,[rcx+100]
    and eax,0x3fff
    cmp rax,r8
    jb .id
    xor edx,edx
    div r8
    mov eax,edx
.id:
    mov [rdi+rcx*4],eax
    inc rcx
    jmp .l
.r: ret

; tok_piece(edi = id) -> rax = bytes, rdx = length
tok_piece:
    cmp dword [rel kind],2
    je .q35
    lea rcx,[rel g_ctx]
    xor edx,edx
    lea rax,[rel empty]
    cmp rdi,[rcx+CTX_VOCAB_SIZE]
    jae .r
    mov r8,[rcx+CTX_TOK_OFFS_PTR]
    mov eax,[r8+rdi*4]
    mov edx,[r8+rdi*4+4]
    sub edx,eax
    add rax,[rcx+CTX_TOK_BYTES_PTR]
.r: ret
.q35:
    Q35_ENTRY
    xor edx,edx
    lea rax,[rel empty]
    mov edi,edi
    cmp rdi,[rel vsize]
    jae unwind
    call decode_token_piece             ; -> rsi bytes, rdx length
    mov rax,rsi
    jmp unwind

; tok_special(rdi = NUL-terminated) -> eax = its id (0: none)
tok_special:
    cmp dword [rel kind],2
    je .q35
    push rbx
    sub rsp,16
    lea rsi,[rsp]
    mov edx,4
    mov ecx,1
    xor r8d,r8d
    xor r9d,r9d
    call gg_encode_prompt
    cmp rax,1
    jne .no
    mov eax,[rsp]
    jmp .r
.no:
    xor eax,eax
.r: add rsp,16
    pop rbx
    ret
.q35:
    mov rsi,rdi
    xor edx,edx
.len:
    cmp byte [rsi+rdx],0
    je .lk
    inc rdx
    jmp .len
.lk:
    call vslot
    xor eax,eax
    test edx,edx
    jz .q_r
    lea eax,[rdx-1]
.q_r:
    ret

section .rodata
empty:          db 0
q_user:         db "user", 10
q_assistant:    db "assistant", 10
q_lf:           db 10
q_lf2:          db 10, 10

section .bss
alignb 8
saved_rsp:      resq 1
q_text:         resq 1
q_ids:          resq 1
q_len:          resq 1
q_raw:          resd 1
q_nothink:      resd 1
kind:           resd 1
alignb 16
text_buf:       resb TEXT_CAP_DENSE

; ---------------------------------------------------------------------------
; qwen35's tokenizer (kernels/sm86/qwen35-moe/host_tokenizer.asm), unmodified
; ---------------------------------------------------------------------------
section .text
%include "host_tokenizer.asm"
