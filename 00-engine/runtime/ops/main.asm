; ============================================================================
; runtime/ops/main.asm - asm-llm-ops: the op runtime on Linux (NVRM, the
; dense engine's nvrm.o), with the command line of the engine the file's
; program stands in for. asm-llm-gpu's:
;
;   asm-llm-ops -m MODEL.gguf [-p TEXT | -f FILE] [-n N] [--gpu N]
;               [--max-seq N] [--raw] [--think] [--tokens] --kv-fp16
;               [--bench-pp N] [--bench-tg N]
;
; and, for a Qwen3.5 file (general.architecture qwen35) that the op runtime
; serves, qwen35's:
;
;   asm-llm-ops -m MODEL.gguf --gpu N [-p TEXT] [-n N] [--max-seq N] [--raw]
;               [--no-think] [--tokens] [--kv-fp16] [--temp 0]
;               [--prefill-imma] [--dump-logits | --bench]
;
; The probe first (ops_probe, no GPU): a graph program serves the file when
; it names the file's architecture and has every tensor it reads, of a type
; the program and the sm86 pack serve. Then the op runtime runs the prompt
; and the decode steps through hal/llm_ops.inc's table, as asm-llm-gpu
; --kv-fp16 or qwen35 does: the same prompt ids, the same launches, the
; same output. Otherwise (no program serves the file, the file is not a GGUF
; the probe reads, an asm-llm-gpu run without --kv-fp16 (the op runtime's KV
; cache is FP16; asm-llm-gpu's default is FP32; qwen35's is FP16, so a
; Qwen3.5 run needs no --kv-fp16), or an option above is not given as
; listed: --chat, --serve-abi, sampling, -n 0, ...) the file's engine runs
; instead, with the same arguments: asm-llm-gpu (qwen2, qwen3, llama,
; anything else), qwen35 (qwen35, qwen35moe) or multi-arch (qwen3moe), by
; the file's general.architecture (the probe reads it whatever the options,
; before or after -m: the command line is read to its end).
; Each is looked for in $LLM_OPS_DENSE / $LLM_OPS_HYBRID / $LLM_OPS_MULTI,
; beside this program, then in its build directory.
; ============================================================================
bits 64
default rel

%include "constants.inc"

; bm_env (baremetal/qwen35/bm_qwen35_main.asm ENV_*)
%define QE_SIZE         256
%define QE_GGUF_BASE    0
%define QE_GGUF_SIZE    8
%define QE_GPU_ALLOC    16
%define QE_GPU_DMA      24
%define QE_GPU_SUBMIT   32
%define QE_GPU_WAIT     40
%define QE_GPU_QMD      48
%define QE_EMIT         56
%define QE_VRAM_FREE    152
%define QE_NET_POLL     160
%define QE_LLM_OPS      208
%define QE_MAX_SEQ      240
; hal/llm_ops.inc
%define LO_RESET        0
%define LO_PIECE        16
%define LO_PREFILL      24
%define LO_HEAD         32
%define LO_STEP         40
%define LO_COMMIT       48
%define LO_INFO         56
%define LI_SIZE         128

%define SYS_execve      59
%define SYS_readlink    89
%define SYS_access      21
%define PATH_BYTES      4096

extern gpu_init, gpu_alloc, gpu_dma_copy, gpu_submit_compute, gpu_wait_u64
extern gpu_fill_qmd_base
extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_mmap_anon, sys_munmap, sys_close
extern sys_clock_ns, sys_exit_group
extern write_cstr, write_u64, write_f64_2dp, parse_u64, sys_write_all, str_eq
extern ops_entry, ops_probe, ops_gguf_arch, ops_encode_prompt, ops_is_eos
extern ops_bench_ids, ops_gpu_hung, ops_q35_prompt, ops_q35_end, logits_va, vocab

global _start

%macro PUTS 1                           ; a string to stderr
    mov edi,2
    lea rsi,[rel %1]
    call write_cstr
%endmacro

section .rodata
; options: string, kind (0 flag, 1 number, 2 string, 3 file, 4 --bench-tg),
; the setting it writes
%macro OPT 3
    dq %1
    dd %2, 0
    dq %3
%endmacro
align 8
opt_table:
    OPT o_m,        2, cfg_model
    OPT o_model,    2, cfg_model
    OPT o_p,        2, cfg_prompt
    OPT o_f,        3, cfg_prompt
    OPT o_n,        1, cfg_max_gen
    OPT o_gpu,      1, cfg_gpu
    OPT o_maxseq,   1, cfg_max_seq
    OPT o_raw,      0, cfg_raw
    OPT o_think,    0, cfg_think
    OPT o_tokens,   0, cfg_tokens
    OPT o_kv16,     0, cfg_kv16
    OPT o_bench_pp, 1, cfg_bench_pp
    OPT o_bench_tg, 4, cfg_bench_tg
    dq 0
o_m:            db "-m", 0
o_model:        db "--model", 0
o_p:            db "-p", 0
o_f:            db "-f", 0
o_n:            db "-n", 0
o_gpu:          db "--gpu", 0
o_maxseq:       db "--max-seq", 0
o_raw:          db "--raw", 0
o_think:        db "--think", 0
o_tokens:       db "--tokens", 0
o_kv16:         db "--kv-fp16", 0
o_bench_pp:     db "--bench-pp", 0
o_bench_tg:     db "--bench-tg", 0

; the engines' options (asm-llm-gpu, qwen35, multi-arch) not in opt_table
; that take a value: the scan for -m skips it
align 8
val_opts:
    dq v_temp, v_top_k, v_top_p, v_seed, v_repeat, v_input_ids, v_token
    dq v_chunk, v_ple, 0
v_temp:         db "--temp", 0
v_top_k:        db "--top-k", 0
v_top_p:        db "--top-p", 0
v_seed:         db "--seed", 0
v_repeat:       db "--repeat-penalty", 0
v_input_ids:    db "--input-ids", 0
v_token:        db "--token", 0
v_chunk:        db "--prefill-chunk", 0
v_ple:          db "--ple-gguf", 0

; the engines a file falls back to: environment variable, program name,
; its build directory from runtime/ops/build
e_dense:        db "LLM_OPS_DENSE=", 0
e_hybrid:       db "LLM_OPS_HYBRID=", 0
e_multi:        db "LLM_OPS_MULTI=", 0
b_dense:        db "asm-llm-gpu", 0
b_hybrid:       db "qwen35", 0
b_multi:        db "multi-arch", 0
t_dense:        db "/../../../kernels/sm86/dense/build/", 0
t_hybrid:       db "/../../../kernels/sm86/qwen35-moe/build/", 0
t_multi:        db "/../../../kernels/sm86/multi-arch/build/", 0
a_qwen35:       db "qwen35", 0
a_qwen35moe:    db "qwen35moe", 0
a_qwen4exp:     db "qwen4exp", 0
a_qwen3moe:     db "qwen3moe", 0
proc_exe:       db "/proc/self/exe", 0

def_prompt:     db "Explain in 2 short sentences what x86-64 assembly is.", 0
s_me:           db "asm-llm-ops: ", 0
s_why_opt:      db "an option the op runtime does not take", 0
s_why_file:     db "no graph program serves this file", 0
s_why_kv:       db "the op runtime keeps the KV cache in FP16 (--kv-fp16)", 0
s_running:      db "; running ", 0
s_no_exec:      db "asm-llm-ops: cannot run ", 0
s_no_gpu:       db "asm-llm-ops: gpu_init failed", 10, 0
s_load_fail:    db "asm-llm-ops: the op runtime did not start", 10, 0
s_load_ok:      db "[OK] Loaded the model on the op runtime (", 0
s_ms_end:       db " ms)", 10, 0
s_full:         db "Context limit reached. Use /clear or increase --max-seq.", 10, 0
s_input_ids:    db "Prompt token IDs: ", 0
s_prompt_tok:   db "[..] Prompt tokens: ", 0
s_sep:          db 10, "--- Output ---", 10, 0
s_tok_hdr:      db "Gen token IDs: ", 0
s_stats1:       db 10, "--- Perf (op runtime, sm86 pack) ---", 10, "Prefill: ", 0
s_stats2:       db " tok in ", 0
s_stats3:       db " ms (", 0
s_stats4:       db " tok/s)", 10, "Decode:  ", 0
s_stats5:       db " tok/s)", 10, 0
s_sp:           db " ", 0
s_nl:           db 10, 0
s_slash:        db "/", 0
align 8
d_1e6:          dq 1000000.0
d_1e9:          dq 1000000000.0

section .bss
alignb 16
env:            resb QE_SIZE
ops:            resq 16
statbuf:        resb 144
pathbuf:        resb PATH_BYTES + 256
alignb 8
argc:           resq 1
argv:           resq 1
envp:           resq 1
ids:            resq 1                  ; the prompt's ids (max_seq of them)
gen:            resq 1                  ; the generated ids
cfg_model:      resq 1
cfg_prompt:     resq 1
cfg_max_gen:    resq 1
cfg_gpu:        resq 1
cfg_max_seq:    resq 1
cfg_raw:        resq 1
cfg_think:      resq 1
cfg_tokens:     resq 1
cfg_kv16:       resq 1
cfg_bench_pp:   resq 1
cfg_bench_tg:   resq 1
ebyte:          resq 1
fallback:       resb 1

section .text
_start:
    mov r12,[rsp]                       ; argc
    lea r13,[rsp+8]                     ; argv
    lea rax,[r13+r12*8+8]
    mov [rel envp],rax
    mov [rel argc],r12
    mov [rel argv],r13
    and rsp,-16
    ; a Qwen3.5 file a program serves: qwen35's command line (q35_main)
    call q35_probe
    test eax,eax
    jnz q35_main
    lea rax,[rel def_prompt]            ; asm-llm-gpu's defaults
    mov [rel cfg_prompt],rax
    mov qword [rel cfg_max_gen],64
    mov qword [rel cfg_max_seq],2048

    ; the command line: any option not in opt_table goes to the engine
    mov ebx,1
.arg:
    cmp rbx,r12
    jae .args_done
    mov r14,[r13+rbx*8]
    lea r15,[rel opt_table]
.opt:
    mov rsi,[r15]
    test rsi,rsi
    jz .other
    mov rdi,r14
    call str_eq
    test eax,eax
    jnz .match
    add r15,24
    jmp .opt
.match:
    mov rbp,[r15+16]                    ; the setting
    mov eax,[r15+8]
    test eax,eax
    jnz .value
    mov qword [rbp],1
    jmp .next
.value:
    inc rbx
    cmp rbx,r12
    jae .bad_value                      ; (the engine says what is missing)
    mov rdi,[r13+rbx*8]
    cmp eax,2
    je .string
    cmp eax,3
    je .file
    mov r14d,eax
    call parse_u64
    mov [rbp],rax
    cmp r14d,4
    jne .next
    inc rax                             ; --bench-tg N: N + 1 tokens, as
    mov [rel cfg_max_gen],rax           ; asm-llm-gpu counts them
    jmp .next
.string:
    mov [rbp],rdi
    jmp .next
.file:
    call load_text_file
    test rax,rax
    jz .bad_value
    mov [rbp],rax
.next:
    inc rbx
    jmp .arg
.other:
    ; an option the op runtime does not take: the file's engine runs. The
    ; scan goes on, so -m is found wherever it is (the engine is picked by
    ; the file); an engine's option that takes a value skips it.
    mov byte [rel fallback],1
    lea r15,[rel val_opts]
.vo:
    mov rsi,[r15]
    test rsi,rsi
    jz .next
    mov rdi,r14
    call str_eq
    add r15,8
    test eax,eax
    jz .vo
    inc rbx
    jmp .next
.bad_value:                             ; a value missing or a file unread
    mov byte [rel fallback],1
    jmp .next
.args_done:
    cmp qword [rel cfg_model],0
    jne .model
    mov byte [rel fallback],1
.model:
    cmp qword [rel cfg_max_gen],0       ; -n 0: a prompt without the LM head
    jne .opts_ok
    mov byte [rel fallback],1
.opts_ok:
    ; rbx: why the file's engine runs (0: the op runtime may)
    lea rbx,[rel s_why_opt]
    cmp byte [rel fallback],0
    jne .probe
    lea rbx,[rel s_why_kv]
    cmp qword [rel cfg_kv16],0
    je .probe
    xor ebx,ebx
.probe:
    ; the model, mapped; the probe (no GPU). It runs whatever the options:
    ; run_engine picks the engine by the general.architecture it reads.
    mov rdi,[rel cfg_model]
    test rdi,rdi
    jz .no_probe
    call sys_openat_ro
    test rax,rax
    js .no_probe
    mov r12,rax
    mov rdi,r12
    lea rsi,[rel statbuf]
    call sys_fstat
    test rax,rax
    js .no_probe
    mov r13,[rel statbuf+STAT_ST_SIZE]
    test r13,r13
    jz .no_probe
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js .no_probe
    mov [rel env+QE_GGUF_BASE],rax
    mov [rel env+QE_GGUF_SIZE],r13
    lea rdi,[rel env]
    call ops_probe
    test rbx,rbx
    jnz run_engine
    test rax,rax
    jz .serve
.no_probe:
    test rbx,rbx
    jnz run_engine
    lea rbx,[rel s_why_file]
    jmp run_engine
.serve:
    call start_runtime
    mov r12,[rel cfg_bench_pp]
    test r12,r12
    jz .encode
    cmp r12,[rel ctx_max]
    jbe .bp
    mov r12,[rel ctx_max]
.bp:
    mov rdi,[rel ids]
    mov rsi,r12
    call ops_bench_ids
    jmp .tokens
.encode:
    mov rdi,[rel cfg_prompt]
    mov rsi,[rel ids]
    mov rdx,[rel ctx_max]
    mov rcx,[rel cfg_raw]
    mov r8,[rel cfg_think]
    mov r9d,1                           ; the first turn: BOS when the GGUF asks
    call ops_encode_prompt
    test rax,rax
    js context_full
    mov r12,rax
.tokens:
    test r12,r12
    jz exit_ok
    cmp r12,[rel ctx_max]
    ja context_full
    cmp qword [rel cfg_tokens],0
    je .input_done
    PUTS s_input_ids
    xor ebp,ebp
.input:
    mov rax,[rel ids]
    mov esi,[rax+rbp*4]
    mov edi,2
    call write_u64
    PUTS s_sp
    inc rbp
    cmp rbp,r12
    jb .input
    PUTS s_nl
.input_done:
    PUTS s_prompt_tok
    mov edi,2
    mov rsi,r12
    call write_u64
    PUTS s_sep

    ; the prompt: its chunks, the LM head of its last row
    call sys_clock_ns
    mov r14,rax
    mov rdi,[rel ids]
    mov rsi,r12
    call [rel ops+LO_PREFILL]
    call [rel ops+LO_HEAD]
    mov r15d,eax                        ; the first generated token
    call sys_clock_ns
    sub rax,r14
    mov [rel t_pf],rax
    ; (a GPU timeout ends the run: the runtime said so; a benchmark does not
    ; stop at the turn's end it reports, so the loop checks)
    xor ebp,ebp
    call sys_clock_ns
    mov r14,rax
    cmp dword [rel ops_gpu_hung],0
    jne .dec_done

    ; decode, as asm-llm-gpu's loop: stop at the turn's end (not when
    ; benchmarking), at -n tokens, at the context's end, or after a GPU timeout
    mov r13,r12                         ; position
    xor ebp,ebp                         ; generated
.dec:
    cmp rbp,[rel cfg_max_gen]
    jae .dec_done
    cmp r13,[rel ctx_max]
    jae .dec_done
    cmp qword [rel cfg_bench_tg],0
    jne .record
    mov edi,r15d
    call ops_is_eos
    test eax,eax
    jnz .dec_done
.record:
    mov rax,[rel gen]
    mov [rax+rbp*4],r15d
    inc rbp
    cmp qword [rel cfg_bench_tg],0
    jne .written
    mov edi,r15d
    call [rel ops+LO_PIECE]
    test rdx,rdx
    jz .written
    mov rsi,rax
    mov edi,1
    call sys_write_all
.written:
    cmp rbp,[rel cfg_max_gen]
    jae .dec_done
    cmp r13,[rel ctx_max]
    jae .dec_done
    mov edi,r15d
    call [rel ops+LO_STEP]
    mov r15d,eax
    inc r13
    cmp dword [rel ops_gpu_hung],0
    je .dec
.dec_done:
    call sys_clock_ns
    sub rax,r14
    mov [rel t_dec],rax
    cmp qword [rel cfg_tokens],0
    je .stats
    PUTS s_nl
    PUTS s_tok_hdr
    xor ebx,ebx
.gen:
    cmp rbx,rbp
    jae .gen_done
    mov rax,[rel gen]
    mov esi,[rax+rbx*4]
    mov edi,2
    call write_u64
    PUTS s_sp
    inc rbx
    jmp .gen
.gen_done:
    PUTS s_nl
.stats:
    ; asm-llm-gpu's lines: prompt tokens and time; decode steps (the
    ; generated tokens but the first, which the prompt's head chose)
    PUTS s_stats1
    mov rsi,r12
    mov rdi,[rel t_pf]
    call rate
    PUTS s_stats4
    mov rsi,rbp
    cmp rsi,1
    jbe .one
    dec rsi
    jmp .rd
.one:
    xor esi,esi
.rd:
    mov rdi,[rel t_dec]
    call rate
    PUTS s_stats5
    mov edi,1                           ; a GPU timeout: exit 1
    cmp dword [rel ops_gpu_hung],0
    jne exit_rc
exit_ok:
    xor edi,edi
exit_rc:
    call sys_exit_group

context_full:
    PUTS s_full
    mov edi,1
    call sys_exit_group
no_gpu:
    PUTS s_no_gpu
    mov edi,1
    call sys_exit_group
load_fail:
    PUTS s_load_fail
    mov edi,1
    call sys_exit_group

; rate(rdi = ns, rsi = tokens): "N tok in T ms (R" on stderr
rate:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rdi
    mov r12,rsi
    mov edi,2
    call write_u64
    PUTS s_stats2
    cvtsi2sd xmm0,rbx
    divsd xmm0,[rel d_1e6]
    mov edi,2
    call write_f64_2dp
    PUTS s_stats3
    xorpd xmm0,xmm0
    test rbx,rbx
    jz .z
    cvtsi2sd xmm0,r12
    mulsd xmm0,[rel d_1e9]
    cvtsi2sd xmm1,rbx
    divsd xmm0,xmm1
.z: mov edi,2
    call write_f64_2dp
    add rsp,8
    pop r12
    pop rbx
    ret

; start_runtime: the GPU, the op runtime on the mapped file (env), the
; context it sized (ctx_max), the ids buffers (ids, gen); exits on failure
start_runtime:
    push r14
    mov rdi,[rel cfg_gpu]
    call gpu_init
    test rax,rax
    js no_gpu
    call sys_clock_ns
    mov r14,rax
    lea rax,[rel gpu_alloc]
    mov [rel env+QE_GPU_ALLOC],rax
    lea rax,[rel gpu_dma_copy]
    mov [rel env+QE_GPU_DMA],rax
    lea rax,[rel gpu_submit_compute]
    mov [rel env+QE_GPU_SUBMIT],rax
    lea rax,[rel wait_timed]
    mov [rel env+QE_GPU_WAIT],rax
    lea rax,[rel gpu_fill_qmd_base]
    mov [rel env+QE_GPU_QMD],rax
    lea rax,[rel emit]
    mov [rel env+QE_EMIT],rax
    mov qword [rel env+QE_VRAM_FREE],0  ; (the context is the host's: QE_MAX_SEQ)
    mov qword [rel env+QE_NET_POLL],0
    lea rax,[rel ops]
    mov [rel env+QE_LLM_OPS],rax
    mov rax,[rel cfg_max_seq]
    test rax,rax
    jnz .seq
    mov eax,2048
.seq:
    mov [rel env+QE_MAX_SEQ],rax
    lea rdi,[rel env]
    call ops_entry
    test rax,rax
    jnz load_fail
    call sys_clock_ns
    sub rax,r14
    cvtsi2sd xmm0,rax
    divsd xmm0,[rel d_1e6]
    movsd [rel t_tmp],xmm0
    PUTS s_load_ok
    mov edi,2
    movsd xmm0,[rel t_tmp]
    call write_f64_2dp
    PUTS s_ms_end

    ; the context the runtime sized (llm_info), the prompt's ids
    lea rdi,[rel info]
    call [rel ops+LO_INFO]
    mov rax,[rel info+24]               ; LLM_INFO_CTX_MAX
    mov [rel ctx_max],rax
    lea rdi,[rax*4+4096]
    mov ecx,262144 * 4 + 4096           ; at least ops_q35_prompt's most ids
    cmp rdi,rcx                         ; (262112 bytes' and 32), however
    cmovb rdi,rcx                       ; small the context
    call sys_mmap_anon
    test rax,rax
    js load_fail
    mov [rel ids],rax
    mov rdi,[rel cfg_max_gen]           ; at most ctx_max + 1 are generated
    mov rax,[rel ctx_max]
    inc rax
    cmp rdi,rax
    cmova rdi,rax
    lea rdi,[rdi*4+4096]
    call sys_mmap_anon
    test rax,rax
    js load_fail
    mov [rel gen],rax
    pop r14
    ret

; ---------------------------------------------------------------------------
; run_engine(rbx = why): the file's engine with this program's arguments
; (execve; it does not return)
; ---------------------------------------------------------------------------
run_engine:
    ; which engine: by general.architecture (when the probe read it)
    lea r12,[rel e_dense]
    lea r13,[rel b_dense]
    lea r14,[rel t_dense]
    call ops_gguf_arch
    test rax,rax
    jz .pick
    mov r15,rax
    mov rdi,r15
    lea rsi,[rel a_qwen35]
    call str_eq
    test eax,eax
    jnz .hybrid
    mov rdi,r15
    lea rsi,[rel a_qwen35moe]
    call str_eq
    test eax,eax
    jnz .hybrid
    mov rdi,r15
    lea rsi,[rel a_qwen4exp]
    call str_eq
    test eax,eax
    jnz .hybrid
    mov rdi,r15
    lea rsi,[rel a_qwen3moe]
    call str_eq
    test eax,eax
    jz .pick
    lea r12,[rel e_multi]
    lea r13,[rel b_multi]
    lea r14,[rel t_multi]
    jmp .pick
.hybrid:
    lea r12,[rel e_hybrid]
    lea r13,[rel b_hybrid]
    lea r14,[rel t_hybrid]
.pick:
    ; $LLM_OPS_*, if set
    mov rdi,r12
    call getenv
    mov r15,rax
    test rax,rax
    jz .sibling
    cmp byte [rax],0
    jne .run
.sibling:
    ; beside this program, then in the engine's build directory
    mov eax,SYS_readlink
    lea rdi,[rel proc_exe]
    lea rsi,[rel pathbuf]
    mov edx,PATH_BYTES
    syscall
    test rax,rax
    jle .bad_path
    lea rdi,[rel pathbuf]
    add rdi,rax
.slash:
    lea rcx,[rel pathbuf]
    cmp rdi,rcx
    jbe .bad_path
    dec rdi
    cmp byte [rdi],'/'
    jne .slash
    mov [rel dir_end],rdi               ; the directory, without its '/'
    mov byte [rdi],'/'
    inc rdi
    mov rsi,r13
    call strcpy
    lea r15,[rel pathbuf]
    mov eax,SYS_access
    mov rdi,r15
    mov esi,1                           ; X_OK
    syscall
    test rax,rax
    jz .run
    mov rdi,[rel dir_end]
    mov rsi,r14
    call strcpy
    mov rsi,r13
    call strcpy
.run:
    mov edi,2
    lea rsi,[rel s_me]
    call write_cstr
    mov edi,2
    mov rsi,rbx
    call write_cstr
    PUTS s_running
    mov edi,2
    mov rsi,r15
    call write_cstr
    PUTS s_nl
    mov rsi,[rel argv]
    mov [rsi],r15                       ; argv[0]: the engine
    mov eax,SYS_execve
    mov rdi,r15
    mov rdx,[rel envp]
    syscall
    PUTS s_no_exec
    mov edi,2
    mov rsi,r15
    call write_cstr
    PUTS s_nl
    mov edi,126
    call sys_exit_group
.bad_path:
    mov r15,r13
    jmp .run

; strcpy(rdi = destination, rsi = NUL-terminated) -> rdi at the NUL written
strcpy:
    mov al,[rsi]
    mov [rdi],al
    test al,al
    jz .r
    inc rsi
    inc rdi
    jmp strcpy
.r: ret

; getenv(rdi = "NAME=") -> rax = its value, or 0
getenv:
    mov r8,[rel envp]
.l: mov rsi,[r8]
    test rsi,rsi
    jz .no
    add r8,8
    xor ecx,ecx
.c: mov al,[rdi+rcx]
    test al,al
    jz .yes
    cmp al,[rsi+rcx]
    jne .l
    inc ecx
    jmp .c
.yes:
    lea rax,[rsi+rcx]
    ret
.no:
    xor eax,eax
    ret

; wait_timed(rdi = u64 pointer, rsi = target) -> eax 1, or 0 after 30 s
; (nvrm's gpu_wait_u64 spins without end; a faulted launch would hang)
wait_timed:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    xor r13d,r13d                       ; the clock read only once a wait is long
.l: mov ecx,4096                        ; (a syscall costs a decode step ~1 us)
.s: mov rax,[rbx]
    cmp rax,r12
    jae .ok
    pause
    dec ecx
    jnz .s
    call sys_clock_ns
    test r13,r13
    jnz .t
    mov r13,rax
.t: sub rax,r13
    mov rcx,30000000000
    cmp rax,rcx
    jb .l
    xor eax,eax
    jmp .r
.ok:
    lfence
    mov eax,1
.r: pop r13
    pop r12
    pop rbx
    ret

; emit(al): one byte of the runtime's messages to stderr; keeps every register
emit:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    mov [rel ebyte],al
    mov eax,1
    mov edi,2
    lea rsi,[rel ebyte]
    mov edx,1
    syscall
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

; ---------------------------------------------------------------------------
; qwen35's command line, for a Qwen3.5 file a program serves
; ---------------------------------------------------------------------------
; q35_probe() -> eax 1: the last -m / --model (as q35_main reads the
; command line: other options' values skipped) names a GGUF a program serves
; whose general.architecture is qwen35 (env holds it, mapped); keeps r12 - r15
q35_probe:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,[rel argc]
    mov r13,[rel argv]
    xor r14d,r14d                       ; the last -m / --model's value
    mov ebx,1
.scan:
    cmp rbx,r12
    jae .last
    lea r15,[rel q35_opts]
.opt:
    mov rsi,[r15]
    test rsi,rsi
    jz .next                            ; (not an option q35_main reads)
    mov rdi,[r13+rbx*8]
    call str_eq
    test eax,eax
    jnz .match
    add r15,24
    jmp .opt
.match:
    mov eax,[r15+8]
    cmp eax,1                           ; a flag (0) or ignored (6): no value
    je .value
    cmp eax,2
    je .value
    cmp eax,5
    jne .next
.value:
    inc rbx
    cmp rbx,r12
    jae .last
    lea rax,[rel cfg_model]
    cmp [r15+16],rax
    jne .next
    mov r14,[r13+rbx*8]
.next:
    inc rbx
    jmp .scan
.last:
    test r14,r14
    jz .no
.found:
    mov rdi,r14
    call sys_openat_ro
    test rax,rax
    js .no
    mov r12,rax
    mov rdi,r12
    lea rsi,[rel statbuf]
    call sys_fstat
    test rax,rax
    js .no
    mov r13,[rel statbuf+STAT_ST_SIZE]
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js .no
    mov [rel env+QE_GGUF_BASE],rax
    mov [rel env+QE_GGUF_SIZE],r13
    lea rdi,[rel env]
    call ops_probe
    test rax,rax
    jnz .no
    call ops_gguf_arch
    test rax,rax
    jz .no
    mov rdi,rax
    lea rsi,[rel a_qwen35]
    call str_eq
    jmp .r
.no:
    xor eax,eax
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

section .rodata
; options (OPT): 0 flag, 1 number, 2 string, 5 --temp (0 only), 6 accepted
; and ignored (qwen35's defaults: --kv-fp16, --prefill-imma)
align 8
q35_opts:
    OPT o_m,        2, cfg_model
    OPT o_model,    2, cfg_model
    OPT o_p,        2, cfg_prompt
    OPT o_n,        1, cfg_max_gen
    OPT o_gpu,      1, cfg_gpu
    OPT o_maxseq,   1, cfg_max_seq
    OPT o_raw,      0, cfg_raw
    OPT o_nothink,  0, cfg_nothink
    OPT o_tokens,   0, cfg_tokens
    OPT o_kv16,     6, cfg_kv16
    OPT o_imma,     6, cfg_kv16
    OPT o_dump,     0, cfg_dump
    OPT o_bench,    0, cfg_bench
    OPT o_temp,     5, cfg_kv16
    dq 0
o_nothink:      db "--no-think", 0
o_imma:         db "--prefill-imma", 0
o_dump:         db "--dump-logits", 0
o_bench:        db "--bench", 0
o_temp:         db "--temp", 0
s_zero:         db "0", 0
s_zero1:        db "0.0", 0
q35_prompt:     db "Name the capital of France.", 0
s_q35_full:     db "Context capacity reached", 10, 0
s_q35_prompt:   db "asm-llm-ops: the prompt could not be tokenized", 10, 0
s_pp128:        db "pp128 ", 0
s_pp512:        db "pp512 ", 0
s_tg64:         db "tg64 ", 0
s_tg128:        db "tg128 ", 0
s_ns:           db " ns, ", 0
s_toks:         db " tok/s", 10, 0

section .bss
alignb 8
cfg_nothink:    resq 1
cfg_dump:       resq 1
cfg_bench:      resq 1

section .text

; q35_main: qwen35's run_turn (greedy), --dump-logits or --bench on the op
; runtime; any other option, or none of --gpu, runs qwen35 itself
q35_main:
    lea rax,[rel q35_prompt]            ; qwen35's defaults
    mov [rel cfg_prompt],rax
    mov qword [rel cfg_max_gen],32
    mov qword [rel cfg_max_seq],4096
    mov qword [rel cfg_gpu],-1
    mov ebx,1
.arg:
    cmp rbx,r12
    jae .args_done
    mov r14,[r13+rbx*8]
    lea r15,[rel q35_opts]
.opt:
    mov rsi,[r15]
    test rsi,rsi
    jz .other
    mov rdi,r14
    call str_eq
    test eax,eax
    jnz .match
    add r15,24
    jmp .opt
.match:
    mov rbp,[r15+16]
    mov eax,[r15+8]
    cmp eax,6
    je .next
    test eax,eax
    jnz .value
    mov qword [rbp],1
    jmp .next
.value:
    inc rbx
    cmp rbx,r12
    jae .other
    mov rdi,[r13+rbx*8]
    cmp eax,2
    je .string
    cmp eax,5
    je .temp
    call parse_u64
    mov [rbp],rax
    jmp .next
.string:
    mov [rbp],rdi
    jmp .next
.temp:
    lea rsi,[rel s_zero]
    call str_eq
    test eax,eax
    jnz .next
    mov rdi,[r13+rbx*8]
    lea rsi,[rel s_zero1]
    call str_eq
    test eax,eax
    jz .other
.next:
    inc rbx
    jmp .arg
.other:
    lea rbx,[rel s_why_opt]
    jmp run_engine
.args_done:
    lea rbx,[rel s_why_opt]
    cmp qword [rel cfg_gpu],63
    ja run_engine                       ; (no --gpu: qwen35 says how to run it)
    mov rax,[rel cfg_dump]
    and rax,[rel cfg_bench]
    jnz run_engine
    cmp qword [rel cfg_max_gen],0
    je run_engine
    cmp qword [rel cfg_max_seq],0
    je run_engine
    call start_runtime
    cmp qword [rel cfg_bench],0
    jne q35_bench
    ; the turn's ids, as qwen35's build_turn
    mov rdi,[rel cfg_prompt]
    mov rsi,[rel ids]
    mov edx,[rel cfg_raw]
    mov ecx,[rel cfg_nothink]
    call ops_q35_prompt
    test rax,rax
    js q35_bad_prompt
    mov r12,rax
    cmp qword [rel cfg_dump],0
    jne q35_dump
    cmp r12,[rel ctx_max]
    ja .full
    test r12,r12
    jz .end
    mov rdi,[rel ids]
    mov rsi,r12
    call [rel ops+LO_PREFILL]
    mov rbx,[rel cfg_max_gen]           ; tokens left
    mov r13,r12                         ; position
    cmp r13,[rel ctx_max]
    jae .full
    call [rel ops+LO_HEAD]
.got:
    mov r15d,eax
    call ops_q35_end
    cmp r15d,eax
    je .end
    cmp qword [rel cfg_tokens],0
    jne .id
    mov edi,r15d
    call [rel ops+LO_PIECE]
    test rdx,rdx
    jz .commit
    mov rsi,rax
    mov edi,1
    call sys_write_all
    jmp .commit
.id:
    mov edi,1
    mov esi,r15d
    call write_u64
    mov edi,1
    lea rsi,[rel s_nl]
    call write_cstr
.commit:
    dec rbx
    jz .last
    lea rax,[r13+1]
    cmp rax,[rel ctx_max]
    jae .cfull
    mov edi,r15d
    call [rel ops+LO_STEP]
    inc r13
    jmp .got
.last:
    mov edi,r15d                        ; into the context, no head
    call [rel ops+LO_COMMIT]
    jmp .end
.cfull:
    mov edi,r15d
    call [rel ops+LO_COMMIT]
.full:
    mov edi,1
    lea rsi,[rel s_q35_full]
    call write_cstr
.end:
    mov edi,1
    lea rsi,[rel s_nl]
    call write_cstr
q35_exit:
    mov edi,1                           ; a GPU timeout (the runtime ended
    cmp dword [rel ops_gpu_hung],0      ; the turn): exit 1
    jne exit_rc
    jmp exit_ok

q35_bad_prompt:
    PUTS s_q35_prompt
    mov edi,1
    call sys_exit_group

; --dump-logits: the prompt's last row's logits, little-endian f32, to stdout
q35_dump:
    test r12,r12
    jz q35_bad_prompt
    cmp r12,[rel ctx_max]
    ja context_full                     ; (stderr, exit 1: no logits)
    mov rdi,[rel ids]
    mov rsi,r12
    call [rel ops+LO_PREFILL]
    cmp dword [rel ops_gpu_hung],0      ; a GPU timeout: no logits, exit 1
    jne q35_exit
    mov rbx,[rel vocab]
    shl rbx,2
    lea rdi,[rbx+4095]
    and rdi,-4096
    mov esi,1 | 2 | 8                   ; system memory the host reads
    call gpu_alloc
    test rax,rax
    jz load_fail
    mov r12,rax
    mov rdi,r12
    mov rsi,[rel logits_va]
    mov rdx,rbx
    call gpu_dma_copy
    mov edi,1
    mov rsi,r12
    mov rdx,rbx
    call sys_write_all
    jmp q35_exit

; --bench: qwen35's benchmark: 512 ids drawn over the vocabulary, a warm-up
; token, then pp128 and pp512 (prompt and head), tg64 and tg128 (decode
; steps from an empty context), each from a cleared state
q35_bench:
    mov rdi,[rel ids]
    mov r8d,1
    mov ecx,512
.draw:
    imul r8d,r8d,1664525
    add r8d,1013904223
    mov eax,r8d
    mul dword [rel vocab]
    mov [rdi],edx
    add rdi,4
    dec ecx
    jnz .draw
    mov rdi,[rel ids]
    mov esi,1
    call [rel ops+LO_PREFILL]
    cmp dword [rel ops_gpu_hung],0      ; a GPU timeout: no benchmark, exit 1
    jne q35_exit
    mov r12d,128
    lea r13,[rel s_pp128]
    call .pp
    mov r12d,512
    lea r13,[rel s_pp512]
    call .pp
    mov r12d,64
    lea r13,[rel s_tg64]
    call .tg
    mov r12d,128
    lea r13,[rel s_tg128]
    call .tg
    jmp q35_exit
.pp:
    call [rel ops+LO_RESET]
    call sys_clock_ns
    mov r14,rax
    mov rdi,[rel ids]
    mov rsi,r12
    call [rel ops+LO_PREFILL]
    cmp dword [rel ops_gpu_hung],0
    jne q35_exit
    jmp .elapsed
.tg:
    call [rel ops+LO_RESET]
    call sys_clock_ns
    mov r14,rax
    xor ebx,ebx
.step:
    mov rax,[rel ids]
    mov edi,[rax+rbx*4]
    call [rel ops+LO_STEP]
    cmp dword [rel ops_gpu_hung],0      ; (a benchmark does not stop at the
    jne q35_exit                        ; turn's end a timeout reports)
    inc ebx
    cmp ebx,r12d
    jb .step
.elapsed:
    call sys_clock_ns
    sub rax,r14
    mov r15,rax
    mov edi,1
    mov rsi,r13
    call write_cstr
    mov edi,1
    mov rsi,r15
    call write_u64
    mov edi,1
    lea rsi,[rel s_ns]
    call write_cstr
    cvtsi2sd xmm0,r12
    mulsd xmm0,[rel d_1e9]
    cvtsi2sd xmm1,r15
    divsd xmm0,xmm1
    mov edi,1
    call write_f64_2dp
    mov edi,1
    lea rsi,[rel s_toks]
    call write_cstr
    ret

%include "prompt_file.inc"

section .bss
alignb 8
info:           resb LI_SIZE
ctx_max:        resq 1
dir_end:        resq 1
t_pf:           resq 1
t_dec:          resq 1
t_tmp:          resq 1
