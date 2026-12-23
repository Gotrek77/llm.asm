; ============================================================================
; runtime/ops/prog.asm - the op runtime's program runner (README.md): one
; model engine for every family written as a graph program.
;
;   ops_entry(rdi = bm_env) reads the GGUF in memory, picks the program whose
;   arch list names its general.architecture, computes the program's scalars
;   from the metadata, uploads the tensors it reads (in the pack's layouts,
;   or the file's bytes in place), sizes the context, allocates its
;   activations, per-layer state and RoPE tables, records the decode graphs
;   and fills hal/llm_ops.inc's table (reset, encode, piece, prefill, head,
;   step, commit, info).
;   ops_probe(rdi = bm_env) answers, without the GPU, whether a program
;   serves the GGUF; a host runs another engine when none does.
;
; Graphs: "forward" runs the B rows of a chunk (B = 1: a decode step) and
; "head" turns the last row into logits and a token. A decode step is
; forward(1) + head, recorded once per pack regime (the pack's choices may
; change with the position: pack_regime) as a persistent graph; a prefill
; chunk is forward(B) (+ head when it is the last chunk), recorded at each
; run (its kernels and grids depend on B and the position).
;
; Nothing here is NVIDIA's or a family's: the encoder and the pack own the
; GPU side, the programs (families/*.asm) own the model.
; ============================================================================
bits 64
default rel

%include "ops.inc"

; bm_env (baremetal/qwen35/bm_qwen35_main.asm ENV_*)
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
%define QE_MAX_SEQ      240             ; u64: a context the host asks for (0: sized here)
; hal/llm_ops.inc
%define LO_RESET        0
%define LO_ENCODE       8
%define LO_PIECE        16
%define LO_PREFILL      24
%define LO_HEAD         32
%define LO_STEP         40
%define LO_COMMIT       48
%define LO_INFO         56
%define LI_NAME         0
%define LI_ARCH         8
%define LI_CTX_POS      16
%define LI_CTX_MAX      24
%define LI_N_LAYERS     32
%define LI_N_EXPERTS    40
%define LI_IM_START     48
%define LI_IM_END       52
%define LI_THINK_S      56
%define LI_THINK_E      60
%define LI_FAMILY       64
%define LI_FLAGS        68
%define LI_SHORT        72
%define LI_WTS_MB       80
%define LI_KV_MB        88

; program header (opg.inc)
%define PH_FID          12
%define PH_TOK          16
%define PH_LAY          20
%define PH_NSTR         24
%define PH_STRTAB       28
%define PH_STRDAT       32
%define PH_NEXPR        36
%define PH_EXTAB        40
%define PH_EXDAT        44
%define PH_NSC          48
%define PH_SC           52
%define PH_NTE          56
%define PH_TE           60
%define PH_NTR          64
%define PH_TR           68
%define PH_NACT         72
%define PH_AC           76
%define PH_NST          80
%define PH_ST           84
%define PH_NRO          88
%define PH_RO           92
%define PH_NARCH        96
%define PH_ARCH         100
%define PH_GF           104
%define PH_GFLEN        108
%define PH_GH           112
%define PH_GHLEN        116
%define PH_CAP          120
%define PH_PERPOS       124
%define PH_RESERVE      128
%define PH_FLAGS        132
%define PH_SHORT        136
%define PH_SCRATCH      140
%define PH_TMASK        144             ; u32 per tensor decl: GGUF types served (0: any)

; field kinds
%define K_U32           1
%define K_F32           2
%define K_W0            3
%define K_W1            4
%define K_W2            5
%define K_TVA           6
%define K_ACT           7
%define K_STATE         8
%define K_ROPE          9

%define MAX_KV          1024
%define MAX_T           4096
%define MAX_SC          128
%define MAX_ACT         64
%define MAX_ST          8
%define MAX_RO          4
%define MAX_LAYERS      128
%define MAX_TDECL       64              ; tensor declarations tensor_rec remembers
%define HASH_BITS       13
%define ALLOC_SYS       (1 | 2 | 8)
%define ALLOC_BARVRAM   (2 | 8 | 16)
%define STAGE_BYTES     (16 << 20)
%define ROPE_CACHE_N    1024
%define TEXT_CAP        65536


extern ops_init, ops_upload_code, ops_act, ops_act_va, ops_begin, ops_record
extern ops_end, ops_run, ops_flush, ops_ctx, ops_err, ops_reset_acts, ops_reset
extern ops_act_set, ops_acts_keep, ops_settle, ops_share_q81
extern pack_layouts, pack_layouts_end, pack_name, pack_regime, pack_state
extern pack_out_tok, pack_forms, pack_derive, pack_tail_batch, pack_aside
extern ops_many
extern prog_table, prog_table_end
extern tok_init, tok_encode, tok_piece, tok_special
extern init_rope_freqs, compute_rope_cs

global ops_entry, ops_probe, ops_gguf_arch, ops_gpu_hung
global fam_alloc, fam_dma, fam_submit, fam_wait, fam_qmd
extern gpu_sm_count
global logits_va, vocab, g_env, kv_find

section .text.entry
; ---------------------------------------------------------------------------
; ops_entry(rdi = bm_env) -> rax 0 (llm_ops filled) | negative (also after
; a GPU timeout in the relayout run or the first flush: ops_gpu_hung set)
; ---------------------------------------------------------------------------
ops_entry:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [rel g_env],rdi
    call gguf_index
    test rax,rax
    jnz .bad_gguf
    call pick_program
    test rax,rax
    jz .bad_arch
    mov [rel g_prog],rax
    lea rdi,[rel s_hello]
    call say
    mov rdi,[rel g_arch]
    call say
    lea rdi,[rel s_pack]
    call say
    lea rdi,[rel pack_name]
    call say
    lea rdi,[rel s_nl]
    call say
    mov rax,[rel g_prog]
    mov eax,[rax+PH_FID]
    mov [rel ops_ctx+OC_FAM],eax
    mov eax,[rel gpu_sm_count]
    mov [rel ops_ctx+OC_SMS],eax
    ; the tokenizer
    mov rax,[rel g_prog]
    mov edi,[rax+PH_TOK]
    call tok_init
    test rax,rax
    jnz .bad_tok
    ; scalars, tensors, weights
    call eval_scalars
    test rax,rax
    jnz .bad_meta
    call plan_tensors
    test rax,rax
    jnz .bad_tensor
    call size_context
    call alloc_runtime
    test rax,rax
    jnz .oom
    call upload_weights
    test rax,rax
    jnz .oom
    call alloc_buffers
    test rax,rax
    jnz .oom
    call derive_weights
    cmp rax,-2
    je .timeout
    test rax,rax
    jnz .bad_graph
    call special_ids
    ; the decode graphs
    xor edi,edi
    call record_decode
    test rax,rax
    jnz .bad_graph
    call ops_flush
    test eax,eax
    jz .timeout
    call lo_reset
    ; llm_ops
    mov rax,[rel g_env]
    mov rbx,[rax+QE_LLM_OPS]
    test rbx,rbx
    jz .done
    lea rcx,[rel lo_reset]
    mov [rbx+LO_RESET],rcx
    lea rcx,[rel lo_encode]
    mov [rbx+LO_ENCODE],rcx
    lea rcx,[rel lo_piece]
    mov [rbx+LO_PIECE],rcx
    lea rcx,[rel lo_prefill]
    mov [rbx+LO_PREFILL],rcx
    lea rcx,[rel lo_head]
    mov [rbx+LO_HEAD],rcx
    lea rcx,[rel lo_step]
    mov [rbx+LO_STEP],rcx
    lea rcx,[rel lo_commit]
    mov [rbx+LO_COMMIT],rcx
    lea rcx,[rel lo_info]
    mov [rbx+LO_INFO],rcx
.done:
    lea rdi,[rel s_ready]
    call say
    xor eax,eax
    jmp .ret
.bad_gguf:
    lea rdi,[rel s_bad_gguf]
    jmp .fail
.bad_arch:
    lea rdi,[rel s_bad_arch]
    jmp .fail
.bad_tok:
    lea rdi,[rel s_bad_tok]
    jmp .fail
.bad_meta:
    lea rdi,[rel s_bad_meta]
    jmp .fail
.bad_tensor:
    lea rdi,[rel s_bad_tensor]
    call say
    mov rdi,[rel g_miss]
    test rdi,rdi
    jz .bt_nl
    call say
.bt_nl:
    lea rdi,[rel s_nl]
    jmp .fail
.oom:
    lea rdi,[rel s_oom]
    jmp .fail
.bad_graph:
    lea rdi,[rel s_bad_graph]
    call say
    mov eax,[rel ops_err]
    call say_hex
    lea rdi,[rel s_bad_end]
    jmp .fail
.timeout:                               ; (the relayout run or the flush)
    mov dword [rel ops_gpu_hung],1
    lea rdi,[rel s_timeout]
.fail:
    call say
    mov rax,-1
.ret:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; ops_probe(rdi = bm_env) -> rax 0: a program serves the GGUF (its
; architecture, every tensor it reads present, of a type it serves and the
; pack has a layout for); 1: none does; -1: not a GGUF this reads. Touches
; no GPU memory and says nothing: a host asks before it commits to the op
; runtime (main.asm: asm-llm-ops runs the file's engine when none does).
; Reads only bm_env's GGUF base and size.
; ---------------------------------------------------------------------------
ops_probe:
    push rbx
    mov [rel g_env],rdi
    call gguf_index
    test rax,rax
    jnz .bad
    call pick_program
    test rax,rax
    jz .no
    mov [rel g_prog],rax
    mov qword [rel g_miss],0
    call plan_tensors
    test rax,rax
    jnz .no
    call q35_schedule
    test eax,eax
    jnz .no
    xor eax,eax
    jmp .r
.no:
    mov eax,1
    jmp .r
.bad:
    mov rax,-1
.r: pop rbx
    ret

; q35_schedule() -> eax 0: not a qwen35 file, or one the qwen35 program
; runs: its RoPE dimensions even, 2 - 256 and at most the head's (qwen35's
; graph_init's range; the host's RoPE tables hold 256 a row), and its layers
; the periodic schedule (attention where (L + 1) % interval is 0); 1: not
; (a qwen35.attention.recurrent_layers of another schedule, say): qwen35
; itself runs, or refuses, those files
q35_schedule:
    push rbx
    push r12
    push r13
    push r14
    mov rsi,[rel g_arch]
    lea rdi,[rel a_q35]
    mov ecx,7
    repe cmpsb
    jne .ok
    lea rdi,[rel k_rope]
    call meta_value
    jc .no
    cmp eax,2
    jb .no
    cmp eax,256
    ja .no
    test eax,1
    jnz .no
    mov ebx,eax
    lea rdi,[rel k_hdim]
    call meta_value
    jc .no
    cmp ebx,eax
    ja .no
    lea rdi,[rel k_recurrent]
    call kv_find
    test rax,rax
    jz .ok
    cmp edx,9                           ; an array
    jne .no
    cmp dword [rax],7                   ; of booleans
    jne .no
    mov r12,rax
    lea rdi,[rel k_nlayer]
    call meta_value
    jc .no
    mov r13d,eax
    cmp [r12+4],r13                     ; one a layer at least
    jb .no
    lea rdi,[rel k_interval]
    call meta_value
    mov r14d,4                          ; (qwen35's default)
    jc .iv
    mov r14d,eax
.iv:
    test r14d,r14d
    jz .no
    xor ebx,ebx
.l: cmp ebx,r13d
    jae .ok
    lea eax,[rbx+1]
    xor edx,edx
    div r14d
    xor ecx,ecx
    test edx,edx
    setnz cl                            ; recurrent where not attention
    movzx eax,byte [r12+12+rbx]
    test eax,eax
    setnz al
    cmp al,cl
    jne .no
    inc ebx
    jmp .l
.ok:
    xor eax,eax
    jmp .r
.no:
    mov eax,1
.r: pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ops_gguf_arch() -> rax = the GGUF's general.architecture (NUL-terminated;
; after ops_probe or ops_entry read it), or 0
ops_gguf_arch:
    mov rax,[rel g_arch]
    ret

section .text
; ---------------------------------------------------------------------------
; The family's data path, through bm_env (fill_qmd also takes r10 = the
; constant bank's CPU pointer)
; ---------------------------------------------------------------------------
fam_alloc:
    mov rax,[rel g_env]
    jmp [rax+QE_GPU_ALLOC]
fam_dma:
    mov rax,[rel g_env]
    jmp [rax+QE_GPU_DMA]
fam_submit:
    mov rax,[rel g_env]
    jmp [rax+QE_GPU_SUBMIT]
fam_wait:
    mov rax,[rel g_env]
    jmp [rax+QE_GPU_WAIT]
fam_qmd:
    mov rax,[rel g_env]
    jmp [rax+QE_GPU_QMD]

say:                                    ; (rdi = NUL-terminated)
    push rbx
    mov rbx,rdi
.l: movzx eax,byte [rbx]
    test al,al
    jz .d
    mov rcx,[rel g_env]
    call [rcx+QE_EMIT]
    inc rbx
    jmp .l
.d: pop rbx
    ret
say_hex:                                ; (eax)
    push rbx
    sub rsp,24
    mov ebx,eax
    lea rdi,[rsp]
    mov ecx,8
.h: rol ebx,4
    mov eax,ebx
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .e
    add al,7
.e: mov [rdi],al
    inc rdi
    dec ecx
    jnz .h
    mov byte [rdi],0
    lea rdi,[rsp]
    call say
    add rsp,24
    pop rbx
    ret

; ===========================================================================
; GGUF
; ===========================================================================
; gguf_index() -> rax 0 | -1: keys, tensors (with a name hash), data base.
; Every length and count is checked against the mapped bytes before it is
; used (ROOM), and every tensor's data must lie inside the data region: a
; truncated or malformed file is -1, not a fault.
%define MAX_TNAME       256             ; a tensor name's bytes at most
; ROOM n: at least n bytes from the cursor (r13) to the end (r15), else .bad
%macro ROOM 1
    mov r8,r15
    sub r8,r13
    cmp r8,%1
    jb .bad
%endmacro
gguf_index:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rax,[rel g_env]
    mov r12,[rax+QE_GGUF_BASE]
    mov r15,[rax+QE_GGUF_SIZE]
    cmp r15,24                          ; magic, version, counts
    jb .bad
    add r15,r12                         ; end
    cmp dword [r12],'GGUF'
    jne .bad
    mov eax,[r12+4]
    cmp eax,3
    jne .bad
    mov rax,[r12+8]
    cmp rax,MAX_T
    ja .bad
    mov [rel g_nt],rax
    mov rax,[r12+16]
    cmp rax,MAX_KV
    ja .bad
    mov [rel g_nkv],rax
    mov qword [rel g_align],32
    lea r13,[r12+24]                    ; cursor
    xor ebx,ebx
.kv:
    cmp rbx,[rel g_nkv]
    jae .kv_done
    lea rax,[rel kv_key]
    mov [rax+rbx*8],r13
    ROOM 8                              ; the key: length, bytes
    mov rcx,[r13]
    add r13,8
    ROOM rcx
    add r13,rcx
    ROOM 4                              ; the value's type
    mov eax,[r13]
    lea rcx,[rel kv_type]
    mov [rcx+rbx*4],eax
    add r13,4
    lea rcx,[rel kv_val]
    mov [rcx+rbx*8],r13
    mov edi,eax
    call skip_value
    test rax,rax
    jnz .bad
    ; general.alignment: a UINT32, a power of two
    lea rdx,[rel kv_key]
    mov rcx,[rdx+rbx*8]
    cmp qword [rcx],17
    jne .next
    mov rdx,'general.'
    cmp [rcx+8],rdx
    jne .next
    mov rdx,'alignmen'
    cmp [rcx+16],rdx
    jne .next
    cmp byte [rcx+24],'t'
    jne .next
    lea rdx,[rel kv_type]
    cmp dword [rdx+rbx*4],4
    jne .bad
    lea rdx,[rel kv_val]
    mov rdx,[rdx+rbx*8]
    mov eax,[rdx]
    test eax,eax
    jz .bad
    lea ecx,[rax-1]
    test eax,ecx
    jnz .bad
    mov [rel g_align],rax
.next:
    inc rbx
    jmp .kv
.kv_done:
    ; tensors
    lea rdi,[rel t_hash]
    xor eax,eax
    mov ecx,1 << HASH_BITS
    rep stosd
    lea rdi,[rel g_tcache]              ; tensor_rec's memory
    mov ecx,MAX_TDECL * MAX_LAYERS
    rep stosq
    xor ebx,ebx
.t: cmp rbx,[rel g_nt]
    jae .t_done
    imul r14,rbx,TR_SIZE
    lea rax,[rel t_rec]
    add r14,rax
    ROOM 8                              ; the name: length, bytes
    mov rcx,[r13]
    add r13,8
    cmp rcx,MAX_TNAME
    ja .bad
    ROOM rcx
    mov [r14+TR_NAME],r13
    mov [r14+TR_NLEN],ecx
    add r13,rcx
    ROOM 4                              ; dims: 1 to 4
    mov ecx,[r13]
    add r13,4
    test ecx,ecx
    jz .bad
    cmp ecx,4
    ja .bad
    lea rax,[rcx*8+12]                  ; the dims, the type, the offset
    ROOM rax
    mov rax,[r13]
    mov [r14+TR_NE0],rax
    mov eax,1                           ; rows: the other dims' product
    mov r9d,1
.dn:
    cmp r9d,ecx
    jae .d1
    mul qword [r13+r9*8]
    jc .bad
    inc r9d
    jmp .dn
.d1:
    mov [r14+TR_NE1],rax
    lea r13,[r13+rcx*8]
    mov eax,[r13]
    mov [r14+TR_TYPE],eax
    mov rax,[r13+4]
    mov [r14+TR_OFF],rax
    add r13,12
    mov qword [r14+TR_VA],0
    mov qword [r14+TR_VA0],0
    mov dword [r14+TR_STRIDE],0         ; placed by plan_tensors (a probe may have run)
    mov dword [r14+TR_LAY],0
    ; file row stride (0: a type this does not know)
    mov edi,[r14+TR_TYPE]
    mov rsi,[r14+TR_NE0]
    call row_bytes
    mov rcx,rax
    shr rcx,32
    jnz .bad
    mov [r14+TR_SRCSTR],eax
    ; hash in
    mov rdi,[r14+TR_NAME]
    mov esi,[r14+TR_NLEN]
    call name_hash
    lea rcx,[rel t_hash]
    mov edx,[rcx+rax*4]
    mov [r14+TR_NEXT],edx
    lea edx,[rbx+1]
    mov [rcx+rax*4],edx
    inc rbx
    jmp .t
.t_done:
    mov rax,r13
    sub rax,r12
    mov rcx,[rel g_align]
    dec rcx
    add rax,rcx
    not rcx
    and rax,rcx
    add rax,r12
    cmp rax,r15
    ja .bad
    mov [rel g_data],rax
    mov rcx,r15
    sub rcx,rax
    mov [rel g_data_bytes],rcx
    ; each tensor of a known type inside the data region
    xor ebx,ebx
.tb:
    cmp rbx,[rel g_nt]
    jae .tb_done
    imul r14,rbx,TR_SIZE
    lea rax,[rel t_rec]
    add r14,rax
    inc rbx
    mov eax,[r14+TR_SRCSTR]
    test eax,eax
    jz .tb
    mul qword [r14+TR_NE1]
    jc .bad
    add rax,[r14+TR_OFF]
    jc .bad
    cmp rax,[rel g_data_bytes]
    ja .bad
    jmp .tb
.tb_done:
    ; general.architecture
    lea rdi,[rel k_arch]
    call kv_find
    test rax,rax
    jz .bad
    cmp edx,8
    jne .bad
    mov rcx,[rax]
    cmp rcx,63
    ja .bad
    lea rsi,[rax+8]
    lea rdi,[rel g_arch_buf]
    rep movsb
    mov byte [rdi],0
    lea rax,[rel g_arch_buf]
    mov [rel g_arch],rax
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; skip_value(edi = type, r13 = cursor, r15 = end) -> rax 0, r13 past the
; value; or rax -1: the value runs past the end, or its type is not one
; GGUF v3 has (arrays of arrays are not read either)
skip_value:
    cmp edi,8
    jne .arr
    ROOM 8                              ; a string: length, bytes
    mov rcx,[r13]
    add r13,8
    ROOM rcx
    add r13,rcx
    jmp .ok
.arr:
    cmp edi,9
    jne .fixed
    ROOM 12                             ; an array: type, count, values
    mov edi,[r13]
    mov rcx,[r13+4]
    add r13,12
    cmp edi,8
    je .strs
    cmp edi,12
    ja .bad
    lea rax,[rel gguf_widths]
    movzx eax,byte [rax+rdi]
    test eax,eax
    jz .bad
    mul rcx
    jc .bad
    ROOM rax
    add r13,rax
    jmp .ok
.strs:
    test rcx,rcx
    jz .ok
    ROOM 8
    mov rax,[r13]
    add r13,8
    ROOM rax
    add r13,rax
    dec rcx
    jmp .strs
.fixed:
    cmp edi,12
    ja .bad
    lea rax,[rel gguf_widths]
    movzx eax,byte [rax+rdi]
    ROOM rax
    add r13,rax
.ok:
    xor eax,eax
    ret
.bad:
    mov rax,-1
    ret

; row_bytes(edi = type, rsi = cols) -> rax = bytes per row in the file (0: unknown)
row_bytes:
    lea r8,[rel type_blocks]
.l: mov eax,[r8]
    cmp eax,-1
    je .no
    cmp eax,edi
    je .f
    add r8,12
    jmp .l
.f: mov rax,rsi
    xor edx,edx
    mov ecx,[r8+4]
    div rcx
    test rdx,rdx
    jnz .no
    mov ecx,[r8+8]
    mul rcx
    jc .no                              ; (past 64 bits: not a row)
    ret
.no:
    xor eax,eax
    ret

; name_hash(rdi = bytes, esi = length) -> eax bucket
name_hash:
    mov eax,2166136261
    xor ecx,ecx
.l: cmp ecx,esi
    jae .d
    movzx edx,byte [rdi+rcx]
    xor eax,edx
    imul eax,eax,16777619
    inc ecx
    jmp .l
.d: and eax,(1 << HASH_BITS) - 1
    ret

; t_find(rdi = bytes, esi = length) -> rax = tensor record or 0
t_find:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,esi
    call name_hash
    lea rcx,[rel t_hash]
    mov ebx,[rcx+rax*4]
.l: test ebx,ebx
    jz .no
    dec ebx
    imul rax,rbx,TR_SIZE
    lea rcx,[rel t_rec]
    add rax,rcx
    cmp [rax+TR_NLEN],r13d
    jne .n
    mov rsi,[rax+TR_NAME]
    mov rdi,r12
    mov ecx,r13d
    push rax
    repe cmpsb
    pop rax
    je .r
.n: mov ebx,[rax+TR_NEXT]
    jmp .l
.no:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

; kv_find(rdi = NUL-terminated key; '@' = "<arch>.") -> rax = value, edx =
; type; rax 0 when absent
kv_find:
    push rbx
    push r12
    push r13
    ; the full key in g_key_buf
    lea r12,[rel g_key_buf]
    mov rsi,rdi
    mov rdi,r12
    cmp byte [rsi],'@'
    jne .cp
    inc rsi
    mov r8,[rel g_arch]
.ca:
    mov al,[r8]
    test al,al
    jz .cd
    mov [rdi],al
    inc rdi
    inc r8
    jmp .ca
.cd:
    mov byte [rdi],'.'
    inc rdi
.cp:
    mov al,[rsi]
    mov [rdi],al
    test al,al
    jz .cp_d
    inc rdi
    inc rsi
    jmp .cp
.cp_d:
    sub rdi,r12
    mov r13,rdi                         ; length
    xor ebx,ebx
.l: cmp rbx,[rel g_nkv]
    jae .no
    lea rax,[rel kv_key]
    mov rax,[rax+rbx*8]
    cmp [rax],r13
    jne .n
    lea rsi,[rax+8]
    mov rdi,r12
    mov rcx,r13
    repe cmpsb
    jne .n
    lea rax,[rel kv_val]
    mov rax,[rax+rbx*8]
    lea rdx,[rel kv_type]
    mov edx,[rdx+rbx*4]
    jmp .r
.n: inc rbx
    jmp .l
.no:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

; meta_value(rdi = key) -> rax = u32 or f32 bits, CF = 0; CF = 1 absent
meta_value:
    call kv_find
    test rax,rax
    jz .no
    cmp edx,6
    je .f32
    cmp edx,12
    je .f64
    cmp edx,7
    je .b
    cmp edx,0
    je .b
    cmp edx,1
    je .b
    cmp edx,2
    je .w
    cmp edx,3
    je .w
    cmp edx,10
    je .q
    cmp edx,11
    je .q
    cmp edx,4
    je .d
    cmp edx,5
    je .d
    jmp .no
.d: mov eax,[rax]
    clc
    ret
.q: mov rax,[rax]
    clc
    ret
.w: movzx eax,word [rax]
    clc
    ret
.b: movzx eax,byte [rax]
    clc
    ret
.f32:
    mov eax,[rax]
    clc
    ret
.f64:
    cvtsd2ss xmm0,[rax]
    movd eax,xmm0
    clc
    ret
.no:
    stc
    ret

; pick_program() -> rax = program header whose arch list names the GGUF's
pick_program:
    push rbx
    push r12
    push r13
    lea rbx,[rel prog_table]
.p: lea rax,[rel prog_table_end]
    cmp rbx,rax
    jae .no
    mov r12,[rbx]                       ; program
    xor r13d,r13d
.a: cmp r13d,[r12+PH_NARCH]
    jae .np
    mov eax,[r12+PH_ARCH]
    add rax,r12
    mov eax,[rax+r13*4]
    mov rdi,r12
    call prog_str
    mov rsi,[rel g_arch]
.cmp:
    mov al,[rdi]
    cmp al,[rsi]
    jne .na
    test al,al
    jz .yes
    inc rdi
    inc rsi
    jmp .cmp
.na:
    inc r13d
    jmp .a
.np:
    add rbx,8
    jmp .p
.yes:
    mov rax,r12
    jmp .r
.no:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

; prog_str(rdi = program, eax = string id) -> rdi = NUL-terminated
prog_str:
    mov ecx,[rdi+PH_STRTAB]
    add rcx,rdi
    mov ecx,[rcx+rax*4]
    mov edx,[rdi+PH_STRDAT]
    add rdx,rcx
    add rdi,rdx
    ret

; ===========================================================================
; Expressions (opg.inc's byte codes) -> rax
; ===========================================================================
%define E_END    0
%define E_U32    1
%define E_F32    2
%define E_META   3
%define E_META_OR 4
%define E_SCALAR 5
%define E_LAYER  6
%define E_ROWS   7
%define E_COLS   8
%define E_HAS    9
%define E_BROWS  10
%define E_WTS    11
%define E_MAXSEQ 12
%define E_CHUNK  14

; eval(edi = expression id) -> rax; ops_err 9 on an absent key
eval:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,8*34
    mov r12,[rel g_prog]
    mov eax,[r12+PH_EXTAB]
    add rax,r12
    mov eax,[rax+rdi*4]
    mov ecx,[r12+PH_EXDAT]
    add rax,rcx
    lea rbx,[r12+rax]                   ; code
    xor r13d,r13d                       ; depth
%macro PUSHV 1
    mov [rsp+r13*8],%1
    inc r13d
%endmacro
%macro POP2 0                           ; rcx = a (below), rdx = b (top)
    dec r13d
    mov rdx,[rsp+r13*8]
    dec r13d
    mov rcx,[rsp+r13*8]
%endmacro
.l: movzx eax,byte [rbx]
    inc rbx
    cmp eax,E_END
    je .done
    cmp eax,E_U32
    je .imm
    cmp eax,E_F32
    je .imm
    cmp eax,E_META
    je .meta
    cmp eax,E_META_OR
    je .meta_or
    cmp eax,E_SCALAR
    je .scalar
    cmp eax,E_LAYER
    je .layer
    cmp eax,E_ROWS
    je .trows
    cmp eax,E_COLS
    je .tcols
    cmp eax,E_HAS
    je .thas
    cmp eax,E_BROWS
    je .brows
    cmp eax,E_WTS
    je .wts
    cmp eax,E_MAXSEQ
    je .maxseq
    cmp eax,E_CHUNK
    je .chunk
    cmp eax,0x1d
    je .not
    cmp eax,0x1e
    je .sel
    cmp eax,0x34
    je .u2f
    cmp eax,0x35
    je .f2u
    cmp eax,0x36
    je .fsqrt
    ; binary
    mov r14d,eax
    POP2
    cmp r14d,0x30
    jae .fbin
    mov rax,rcx
    cmp r14d,0x10
    jne .b1
    add rax,rdx
    jmp .bpush
.b1: cmp r14d,0x11
    jne .b2
    sub rax,rdx
    jmp .bpush
.b2: cmp r14d,0x12
    jne .b3
    imul rax,rdx
    jmp .bpush
.b3: cmp r14d,0x13
    jne .b4
    mov r8,rdx
    test r8,r8
    jz .divz
    xor edx,edx
    div r8
    jmp .bpush
.b4: cmp r14d,0x14
    jne .b5
    mov r8,rdx
    test r8,r8
    jz .divz
    xor edx,edx
    div r8
    mov rax,rdx
    jmp .bpush
.b5: xor r8d,r8d
    cmp r14d,0x15
    jne .b6
    cmp rcx,rdx
    sete r8b
    jmp .bset
.b6: cmp r14d,0x16
    jne .b7
    cmp rcx,rdx
    setne r8b
    jmp .bset
.b7: cmp r14d,0x17
    jne .b8
    cmp rcx,rdx
    setb r8b
    jmp .bset
.b8: cmp r14d,0x18
    jne .b9
    cmp rcx,rdx
    setbe r8b
    jmp .bset
.b9: cmp r14d,0x19
    jne .ba
    cmp rcx,rdx
    seta r8b
    jmp .bset
.ba: cmp r14d,0x1a
    jne .bb
    cmp rcx,rdx
    setae r8b
    jmp .bset
.bb: cmp r14d,0x1b
    jne .bc
    test rcx,rcx
    setnz r8b
    test rdx,rdx
    setnz r9b
    and r8b,r9b
    jmp .bset
.bc: cmp r14d,0x1c
    jne .bd
    or rcx,rdx
    setnz r8b
    jmp .bset
.bd: cmp r14d,0x1f
    jne .be
    cmp rcx,rdx
    cmova rcx,rdx
    mov rax,rcx
    jmp .bpush
.be: cmp r14d,0x20
    jne .bf
    cmp rcx,rdx
    cmovb rcx,rdx
    mov rax,rcx
    jmp .bpush
.bf: cmp r14d,0x21
    jne .bg
    mov rax,rcx
    mov ecx,edx
    shl rax,cl
    jmp .bpush
.bg: cmp r14d,0x22
    jne .bad
    mov rax,rcx
    mov ecx,edx
    shr rax,cl
    jmp .bpush
.bset:
    movzx eax,r8b
.bpush:
    PUSHV rax
    jmp .l
.fbin:
    movd xmm0,ecx
    movd xmm1,edx
    cmp r14d,0x30
    jne .f1
    addss xmm0,xmm1
    jmp .fpush
.f1: cmp r14d,0x31
    jne .f2
    subss xmm0,xmm1
    jmp .fpush
.f2: cmp r14d,0x32
    jne .f3
    mulss xmm0,xmm1
    jmp .fpush
.f3: cmp r14d,0x33
    jne .f4
    divss xmm0,xmm1
    jmp .fpush
.f4: xor eax,eax
    comiss xmm0,xmm1
    cmp r14d,0x37
    jne .f5
    setb al
    PUSHV rax
    jmp .l
.f5: seta al
    PUSHV rax
    jmp .l
.fpush:
    movd eax,xmm0
    PUSHV rax
    jmp .l
.imm:
    mov eax,[rbx]
    add rbx,4
    PUSHV rax
    jmp .l
.meta:
    mov eax,[rbx]
    add rbx,4
    mov rdi,r12
    call prog_str
    call meta_value
    jc .absent
    PUSHV rax
    jmp .l
.meta_or:
    ; the default was pushed first: the key's value replaces it when present
    mov eax,[rbx]
    add rbx,4
    mov rdi,r12
    call prog_str
    call meta_value
    jc .l
    mov [rsp+r13*8-8],rax
    jmp .l
.scalar:
    mov eax,[rbx]
    add rbx,4
    lea rcx,[rel g_sc]
    mov rax,[rcx+rax*8]
    PUSHV rax
    jmp .l
.layer:
    mov eax,[rel g_L]
    PUSHV rax
    jmp .l
.brows:
    mov eax,[rel g_rows]
    PUSHV rax
    jmp .l
.wts:
    mov rax,[rel g_wts_bytes]
    PUSHV rax
    jmp .l
.maxseq:
    mov rax,[rel g_max_seq]
    PUSHV rax
    jmp .l
.chunk:                                 ; 1 while a prompt chunk's graph is recorded
    mov eax,[rel g_chunk]
    PUSHV rax
    jmp .l
.trows:
    mov edi,[rbx]
    add rbx,4
    call tref_rec
    test rax,rax
    jz .absent
    mov rax,[rax+TR_NE1]
    PUSHV rax
    jmp .l
.tcols:
    mov edi,[rbx]
    add rbx,4
    call tref_rec
    test rax,rax
    jz .absent
    mov rax,[rax+TR_NE0]
    PUSHV rax
    jmp .l
.thas:
    mov edi,[rbx]
    add rbx,4
    call tref_rec
    test rax,rax
    setnz al
    movzx eax,al
    PUSHV rax
    jmp .l
.not:
    dec r13d
    mov rax,[rsp+r13*8]
    test rax,rax
    sete al
    movzx eax,al
    PUSHV rax
    jmp .l
.sel:                                   ; c ? a : b -> stack c, a, b
    dec r13d
    mov rdx,[rsp+r13*8]
    dec r13d
    mov rcx,[rsp+r13*8]
    dec r13d
    mov rax,[rsp+r13*8]
    test rax,rax
    cmovz rcx,rdx
    PUSHV rcx
    jmp .l
.u2f:
    dec r13d
    mov rax,[rsp+r13*8]
    cvtsi2ss xmm0,rax
    movd eax,xmm0
    PUSHV rax
    jmp .l
.f2u:
    dec r13d
    mov eax,[rsp+r13*8]
    movd xmm0,eax
    cvttss2si rax,xmm0
    PUSHV rax
    jmp .l
.fsqrt:
    dec r13d
    mov eax,[rsp+r13*8]
    movd xmm0,eax
    sqrtss xmm0,xmm0
    movd eax,xmm0
    PUSHV rax
    jmp .l
.divz:
    xor eax,eax
    jmp .bpush
.absent:
    mov dword [rel ops_err],9
    xor eax,eax
    PUSHV rax
    jmp .l
.bad:
    mov dword [rel ops_err],10
.done:
    xor eax,eax
    test r13d,r13d
    jz .r
    dec r13d
    mov rax,[rsp+r13*8]
.r: add rsp,8*34
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; eval_scalars() -> rax 0 | -1
eval_scalars:
    push rbx
    push r12
    mov dword [rel ops_err],0
    mov r12,[rel g_prog]
    xor ebx,ebx
.l: cmp ebx,[r12+PH_NSC]
    jae .d
    cmp ebx,MAX_SC
    jae .bad
    mov eax,[r12+PH_SC]
    add rax,r12
    mov edi,[rax+rbx*8]
    call eval
    lea rcx,[rel g_sc]
    mov [rcx+rbx*8],rax
    cmp dword [rel ops_err],0
    jne .bad
    inc ebx
    jmp .l
.d: xor eax,eax
    pop r12
    pop rbx
    ret
.bad:
    mov rax,-1
    pop r12
    pop rbx
    ret

; tref_rec(edi = tensor ref id) -> rax = the tensor record at g_L, or its
; fallback's, or 0
tref_rec:
    push rbx
    mov rax,[rel g_prog]
    mov ecx,[rax+PH_TR]
    lea rbx,[rax+rcx]
    lea rbx,[rbx+rdi*8]
    mov edi,[rbx]
    call tensor_rec
    test rax,rax
    jnz .r
    mov edi,[rbx+4]
    cmp edi,-1
    je .r
    call tensor_rec
.r: pop rbx
    ret

; tensor_rec(edi = tensor id) -> rax = the GGUF record of that tensor at g_L
; (its name with %d replaced by the layer), or 0; remembered per (id, layer)
tensor_rec:
    cmp edi,MAX_TDECL
    jae tensor_find
    mov eax,[rel g_L]
    cmp eax,MAX_LAYERS
    jae tensor_find
    imul ecx,edi,MAX_LAYERS
    add ecx,eax
    lea rdx,[rel g_tcache]
    mov rax,[rdx+rcx*8]
    test rax,rax
    jz .fill
    cmp rax,1                           ; 1: known absent
    jne .r
    xor eax,eax
.r: ret
.fill:
    push rcx
    push rdx
    call tensor_find
    pop rdx
    pop rcx
    mov r8,rax
    test r8,r8
    jnz .st
    mov r8d,1
.st:
    mov [rdx+rcx*8],r8
    ret

tensor_find:
    push rbx
    push r12
    mov r12,[rel g_prog]
    mov eax,[r12+PH_TE]
    imul ecx,edi,12
    add rax,rcx
    lea rbx,[r12+rax]
    mov eax,[rbx]
    mov rdi,r12
    call prog_str                       ; rdi = template
    lea rsi,[rel g_name_buf]
.c: mov al,[rdi]
    test al,al
    jz .cd
    cmp al,'%'
    jne .ch
    cmp byte [rdi+1],'d'
    jne .ch
    add rdi,2
    ; the layer in decimal
    mov eax,[rel g_L]
    sub rsp,16
    lea r8,[rsp+15]
    mov ecx,10
.dg:
    xor edx,edx
    div ecx
    add dl,'0'
    mov [r8],dl
    dec r8
    test eax,eax
    jnz .dg
    inc r8
.dc:
    lea r9,[rsp+16]
    cmp r8,r9
    jae .dd
    mov al,[r8]
    mov [rsi],al
    inc rsi
    inc r8
    jmp .dc
.dd:
    add rsp,16
    jmp .c
.ch:
    mov [rsi],al
    inc rsi
    inc rdi
    jmp .c
.cd:
    lea rdi,[rel g_name_buf]
    sub rsi,rdi
    call t_find
    pop r12
    pop rbx
    ret

; ===========================================================================
; Tensors and weights
; ===========================================================================
; plan_tensors() -> rax 0 | -1: each tensor the program reads gets its
; layout, device row stride and device offset (pack layouts: program
; order, a declared group of per-layer tensors layer by layer; the file's
; layout: its offset in the data region, uploaded whole)
plan_tensors:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,[rel g_prog]
    mov eax,[r12+PH_LAY]
    mov [rel g_lay],eax
    mov qword [rel g_wts_bytes],0
    cmp eax,LAY_GGUF
    jne .pack
    mov rax,[rel g_data_bytes]
    mov [rel g_wts_bytes],rax
.pack:
    xor ebx,ebx                         ; tensor decl
.d: cmp ebx,[r12+PH_NTE]
    jae .ok
    mov eax,[r12+PH_TE]
    imul ecx,ebx,12
    add rax,rcx
    cmp dword [r12+rax+4],0             ; per layer?
    jne .grp
    mov dword [rel g_L],0
    mov edi,ebx
    call tensor_rec
    test rax,rax
    jnz .g1
    mov eax,[r12+PH_TE]
    imul ecx,ebx,12
    add rax,rcx
    cmp dword [r12+rax+8],0             ; optional
    jne .gn
    jmp .miss
.g1:
    mov rdi,rax
    mov esi,ebx
    call type_ok
    test eax,eax
    jz .bad
    call place
    test rax,rax
    jnz .bad
.gn:
    inc ebx
    jmp .d
.grp:
    ; the group: decls ebx .. r13-1 are per layer
    mov r13d,ebx
.ge:
    inc r13d
    cmp r13d,[r12+PH_NTE]
    jae .gl
    mov eax,[r12+PH_TE]
    imul ecx,r13d,12
    add rax,rcx
    cmp dword [r12+rax+4],0
    jne .ge
.gl:
    xor r14d,r14d                       ; layer
.lay:
    mov [rel g_L],r14d
    mov edi,ebx                         ; the group's first: its absence ends it
    call tensor_rec
    test rax,rax
    jz .gend
    mov r15d,ebx
.gt:
    cmp r15d,r13d
    jae .gnext
    mov edi,r15d
    call tensor_rec
    test rax,rax
    jnz .gp
    mov eax,[r12+PH_TE]
    imul ecx,r15d,12
    add rax,rcx
    cmp dword [r12+rax+8],0
    jne .gs
    jmp .miss
.gp:
    mov rdi,rax
    mov esi,r15d
    call type_ok
    test eax,eax
    jz .bad
    call place
    test rax,rax
    jnz .bad
.gs:
    inc r15d
    jmp .gt
.gnext:
    inc r14d
    cmp r14d,MAX_LAYERS
    jb .lay
.gend:
    mov [rel g_nlayers],r14d
    mov ebx,r13d
    jmp .d
.ok:
    xor eax,eax
    jmp .ret
.miss:
    mov eax,[r12+PH_TE]
    imul ecx,ebx,12
    add rax,rcx
    mov eax,[r12+rax]
    mov rdi,r12
    call prog_str
    mov [rel g_miss],rdi
.bad:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; type_ok(rdi = tensor record, esi = its decl) -> eax 1 when the program
; serves its GGUF type (rdi kept); else g_miss = its name, g_bad_type = 1
type_ok:
    mov r8,[rel g_prog]
    mov eax,[r8+PH_TMASK]
    add rax,r8
    mov eax,[rax+rsi*4]
    test eax,eax
    jz .ok
    mov ecx,[rdi+TR_TYPE]
    cmp ecx,31
    ja .no
    bt eax,ecx
    jnc .no
.ok:
    mov eax,1
    ret
.no:
    push rdi
    push rsi
    mov rsi,[rdi+TR_NAME]
    mov ecx,[rdi+TR_NLEN]
    cmp ecx,120
    jbe .cp
    mov ecx,120
.cp:
    lea rdi,[rel g_miss_buf]
    mov [rel g_miss],rdi
    rep movsb
    mov dword [rdi],' (ty'
    mov dword [rdi+4],'pe) '
    mov byte [rdi+8],0
    pop rsi
    pop rdi
    mov byte [rel g_bad_type],1
    xor eax,eax
    ret

; place(rdi = tensor record) -> rax 0 | -1: layout, stride, offset
place:
    push rbx
    mov rbx,rdi
    cmp dword [rbx+TR_STRIDE],0
    jne .ok                             ; placed already (a tensor read twice)
    mov eax,[rel g_lay]
    mov [rbx+TR_LAY],eax
    cmp eax,LAY_GGUF
    jne .pk
    mov eax,[rbx+TR_SRCSTR]
    test eax,eax
    jz .bad
    mov [rbx+TR_STRIDE],eax
    mov rax,[rbx+TR_OFF]
    mov [rbx+TR_VA],rax                 ; an offset until the upload
    jmp .ok
.pk:
    mov edi,[rbx+TR_TYPE]
    call layout_of
    test rax,rax
    jz .bad
    mov r8,rax
    mov rax,[rbx+TR_NE0]
    xor edx,edx
    mov ecx,[r8+PL_BLK_ELEMS]
    div rcx
    test rdx,rdx
    jnz .bad
    mov ecx,[r8+PL_DST_BYTES]
    imul rax,rcx
    mov ecx,[r8+PL_ROW_ALIGN]
    dec rcx
    add rax,rcx
    not rcx
    and rax,rcx
    mov [rbx+TR_STRIDE],eax
    imul rax,[rbx+TR_NE1]
    mov rcx,[rel g_wts_bytes]
    add rcx,255
    and rcx,-256
    mov [rbx+TR_VA],rcx                 ; an offset until the upload
    add rcx,rax
    mov [rel g_wts_bytes],rcx
.ok:
    xor eax,eax
    pop rbx
    ret
.bad:
    mov rax,-1
    pop rbx
    ret

; layout_of(edi = type) -> rax = pack layout row or 0
layout_of:
    lea rax,[rel pack_layouts]
.l: lea rcx,[rel pack_layouts_end]
    cmp rax,rcx
    jae .no
    cmp [rax+PL_WT],edi
    je .r
    add rax,PL_SIZE
    jmp .l
.no:
    xor eax,eax
.r: ret

; size_context: positions for the KV cache. A host's context (bm_env
; QE_MAX_SEQ: asm-llm-ops --max-seq) bounded by the program's cap, as asked;
; else the program's cap rounded down to a power of two, halved until
; per_pos x positions fits the device memory left after its reserve (floor
; 2048)
size_context:
    push rbx
    push r12
    mov r12,[rel g_prog]
    mov edi,[r12+PH_CAP]
    call eval
    mov rcx,[rel g_env]
    mov rdx,[rcx+QE_MAX_SEQ]
    test rdx,rdx
    jz .c0
    cmp rax,rdx
    cmova rax,rdx
    mov rbx,rax                         ; the host's, as asked
    jmp .pick
.c0:
    cmp rax,16
    jae .c1
    mov eax,16
.c1:
    bsr rcx,rax
    mov eax,1
    shl rax,cl
    mov rbx,rax                         ; cap
    mov edi,[r12+PH_RESERVE]
    call eval
    mov rcx,[rel g_env]
    mov r8,[rcx+QE_VRAM_FREE]
    sub r8,rax
    jc .floor
    push r8
    mov edi,[r12+PH_PERPOS]
    call eval
    pop r8
.try:
    mov rdx,rax
    imul rdx,rbx
    cmp rdx,r8
    jbe .pick
    shr rbx,1
    cmp rbx,2048
    jae .try
.floor:
    mov ebx,2048
.pick:
    mov [rel g_max_seq],rbx
    pop r12
    pop rbx
    ret

; alloc_runtime() -> rax 0 | -1: staging, the op runtime and its code
alloc_runtime:
    mov edi,STAGE_BYTES
    mov esi,ALLOC_SYS
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel g_stage],rax
    mov rsi,rax
    call ops_init
    test rax,rax
    jnz .oom
    call ops_upload_code
    test rax,rax
    jnz .oom
    xor eax,eax
    ret
.oom:
    mov rax,-1
    ret

; upload_weights() -> rax 0 | -1
upload_weights:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rdi,[rel g_wts_bytes]
    test rdi,rdi
    jz .ok
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel g_wts_va],rax
    ; every placed tensor's offset becomes its VA
    xor ebx,ebx
.va:
    cmp rbx,[rel g_nt]
    jae .va_d
    imul rcx,rbx,TR_SIZE
    lea rdx,[rel t_rec]
    add rcx,rdx
    cmp dword [rcx+TR_STRIDE],0
    je .va_n
    mov rax,[rel g_wts_va]
    add [rcx+TR_VA],rax
.va_n:
    inc rbx
    jmp .va
.va_d:
    cmp dword [rel g_lay],LAY_GGUF
    jne .pack
    ; the file's layout: every tensor at its offset (derived copies may read any)
    xor ebx,ebx
.ga:
    cmp rbx,[rel g_nt]
    jae .gd
    imul rcx,rbx,TR_SIZE
    lea rdx,[rel t_rec]
    add rcx,rdx
    cmp dword [rcx+TR_STRIDE],0
    jne .gn
    mov eax,[rcx+TR_SRCSTR]
    mov [rcx+TR_STRIDE],eax
    mov dword [rcx+TR_LAY],LAY_GGUF
    mov rax,[rcx+TR_OFF]
    add rax,[rel g_wts_va]
    mov [rcx+TR_VA],rax
.gn:
    inc rbx
    jmp .ga
.gd:
    ; the data region, whole, in staging-sized pieces
    mov r12,[rel g_data]
    mov r13,[rel g_wts_va]
    mov r14,[rel g_data_bytes]
.g: test r14,r14
    jz .ok
    mov r15d,STAGE_BYTES
    cmp r14,r15
    cmovb r15,r14
    mov rdi,[rel g_stage]
    mov rsi,r12
    mov rdx,r15
    call stream
    mov rdi,r13
    mov rsi,[rel g_stage]
    mov rdx,r15
    call fam_dma
    add r12,r15
    add r13,r15
    sub r14,r15
    jmp .g
.pack:
    ; tensors in device order (their VAs ascending): each converted on the
    ; CPU, whole rows per staging chunk
    mov qword [rel g_cur_va],0
.next:
    ; the placed tensor with the lowest VA above g_cur_va
    xor ebp,ebp
    mov r8,-1
    xor ebx,ebx
.sc:
    cmp rbx,[rel g_nt]
    jae .sc_d
    imul rcx,rbx,TR_SIZE
    lea rdx,[rel t_rec]
    add rcx,rdx
    cmp dword [rcx+TR_STRIDE],0
    je .sc_n
    mov rax,[rcx+TR_VA]
    cmp rax,[rel g_cur_va]
    jb .sc_n
    cmp rax,r8
    jae .sc_n
    mov r8,rax
    mov rbp,rcx
.sc_n:
    inc rbx
    jmp .sc
.sc_d:
    test rbp,rbp
    jz .ok
    mov rax,[rbp+TR_VA]
    inc rax
    mov [rel g_cur_va],rax
    mov rbx,rbp
    call up_one
    test rax,rax
    jnz .oom
    jmp .next
.ok:
    xor eax,eax
    jmp .ret
.oom:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; up_one(rbx = tensor record) -> rax 0: converted rows through staging
up_one:
    push r12
    push r13
    push r14
    push r15
    mov edi,[rbx+TR_TYPE]
    call layout_of
    mov r15,rax
    mov r12,[rbx+TR_OFF]
    add r12,[rel g_data]                ; source row
    mov r13,[rbx+TR_VA]                 ; device row
    mov r14,[rbx+TR_NE1]
.chunk:
    test r14,r14
    jz .done
    mov eax,STAGE_BYTES
    xor edx,edx
    mov ecx,[rbx+TR_STRIDE]
    div rcx
    cmp rax,r14
    cmova rax,r14
    push rax
    push rax
    mov rcx,rax
    mov rdi,[rel g_stage]
.row:
    push rcx
    push rdi
    mov rsi,r12
    mov rdx,[rbx+TR_NE0]
    call [r15+PL_CONVERT]
    pop rdi
    pop rcx
    mov eax,[rbx+TR_STRIDE]
    add rdi,rax
    mov eax,[rbx+TR_SRCSTR]
    add r12,rax
    dec rcx
    jnz .row
    sfence
    mov rdx,[rsp]
    mov eax,[rbx+TR_STRIDE]
    imul rdx,rax
    push rdx
    mov rdi,r13
    mov rsi,[rel g_stage]
    call fam_dma
    pop rdx
    add r13,rdx
    pop rax
    pop rax
    sub r14,rax
    jmp .chunk
.done:
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; stream(rdi = dst, rsi = src, rdx = bytes): non-temporal copy
stream:
    mov rcx,rdx
    shr rcx,6
    jz .t
.l: movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rsi+32]
    movdqu xmm3,[rsi+48]
    movntdq [rdi],xmm0
    movntdq [rdi+16],xmm1
    movntdq [rdi+32],xmm2
    movntdq [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .l
.t: mov rcx,rdx
    and ecx,63
    rep movsb
    sfence
    ret

; derive_weights() -> rax 0 | -1 | -2 (a GPU timeout): copies of tensors in
; a layout the pack makes on the GPU (pack_derive: layout, bytes, and an
; OP_QUANT-free relayout row run once), in file order, in one allocation
derive_weights:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor r13d,r13d                       ; bytes
    xor ebx,ebx
.sz:
    cmp rbx,[rel g_nt]
    jae .sz_d
    imul r12,rbx,TR_SIZE
    lea rax,[rel t_rec]
    add r12,rax
    mov rdi,r12
    mov esi,[rel ops_ctx+OC_FAM]
    call pack_derive                    ; -> eax layout (0: none), rdx bytes
    test eax,eax
    jz .sz_a
    mov [r12+TR_LAY],eax
    mov [rel g_dtmp],rdx
    ; offset + 1 in the derived table
    lea rcx,[rel t_dofs]
    lea rax,[r13+1]
    mov [rcx+rbx*8],rax
    add r13,[rel g_dtmp]
.sz_a:
    inc rbx
    jmp .sz
.sz_d:
    test r13,r13
    jz .ok
    mov rdi,r13
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .bad
    mov r14,rax
    ; one graph of relayout launches, run once before the decode graphs
    ; take the pool (recorded as persistent: one submit, as qwen35's
    ; prepare_imma_weights)
    mov dword [rel ops_ctx+OC_B],1
    mov dword [rel g_rows],1
    lea rdi,[rel g_prep]
    mov esi,GK_DECODE
    xor edx,edx
    call ops_begin
    xor ebx,ebx
.pk:
    cmp rbx,[rel g_nt]
    jae .pk_d
    imul r12,rbx,TR_SIZE
    lea rcx,[rel t_rec]
    add r12,rcx
    lea rcx,[rel t_dofs]
    mov rax,[rcx+rbx*8]
    test rax,rax
    jz .pk_n
    lea r15,[r14+rax-1]                 ; the copy
    ; the relayout call: OP_QUANT on a weight (W0 the copy, W1 the file's)
    lea rdi,[rel g_opa]
    call opa_clear
    mov dword [rel g_opa+OPA_OP],OP_QUANT
    mov eax,[r12+TR_TYPE]
    mov [rel g_opa+OPA_WT],eax
    mov eax,[r12+TR_LAY]
    mov [rel g_opa+OPA_WLAY],eax
    mov [rel g_opa+OPA_W],r15
    mov rax,[r12+TR_VA]
    mov [rel g_opa+OPA_W1],rax
    mov eax,[r12+TR_SRCSTR]
    mov [rel g_opa+OPA_WSTRIDE],eax
    mov rax,[r12+TR_NE1]
    mov [rel g_opa+OPA_M],eax
    mov rax,[r12+TR_NE0]
    mov [rel g_opa+OPA_K],eax
    mov dword [rel g_opa+OPA_ROWS],1
    lea rdi,[rel g_opa]
    call ops_record
    test rax,rax
    jnz .bad
    mov rax,[r12+TR_VA]
    mov [r12+TR_VA0],rax                ; (the rows as uploaded: OPA_W0F)
    mov [r12+TR_VA],r15
.pk_n:
    inc rbx
    jmp .pk
.pk_d:
    call ops_end
    test rax,rax
    jnz .bad
    lea rdi,[rel g_prep]
    call ops_run
    test eax,eax
    jz .hung
.ok:
    xor eax,eax
    jmp .ret
.hung:
    mov rax,-2
    jmp .ret
.bad:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; opa_clear(rdi = OPA): zero, no activations, rows 1
opa_clear:
    push rdi
    xor eax,eax
    mov ecx,OPA_SIZE
    rep stosb
    pop rdi
    mov dword [rdi+OPA_IN],NO_ACT
    mov dword [rdi+OPA_IN2],NO_ACT
    mov dword [rdi+OPA_OUT],NO_ACT
    mov dword [rdi+OPA_A3],NO_ACT
    mov dword [rdi+OPA_A3+4],NO_ACT
    mov dword [rdi+OPA_A3+8],NO_ACT
    mov dword [rdi+OPA_A3+12],NO_ACT
    mov dword [rdi+OPA_A3+16],NO_ACT
    mov dword [rdi+OPA_WT],WT_NONE
    ret

; ===========================================================================
; Activations, state, RoPE tables, scratch forms
; ===========================================================================
; alloc_buffers() -> rax 0 | -1
alloc_buffers:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,[rel g_prog]
    call ops_reset_acts
    mov dword [rel g_nviews],0
    mov qword [rel g_maxk],0
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_forms
    and eax,PF_ONE_ACTS
    mov [rel g_one_acts],eax
    ; activations (handles = their indices). One with rows has two buffers:
    ; MAX_CHUNK rows for a prompt chunk's forward graph, one row for a
    ; decode step's and for every head (acts_mode); or the first alone
    ; (PF_ONE_ACTS)
    xor ebx,ebx
.a: cmp ebx,[r12+PH_NACT]
    jae .a_d
    mov eax,[r12+PH_AC]
    imul ecx,ebx,12
    add rax,rcx
    lea r13,[r12+rax]
    mov edi,[r13]
    call eval
    cmp dword [r13+4],2
    je .view
    cmp rax,[rel g_maxk]
    jbe .mk
    mov [rel g_maxk],rax
.mk:
    shl rax,2
    mov r14,rax                         ; a row's bytes
    cmp dword [r13+4],1
    jne .one
    cmp dword [rel g_one_acts],0
    je .two
    imul rax,rax,MAX_CHUNK
    jmp .one
.two:
    lea rdi,[r14+255]
    and rdi,-256
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    lea rcx,[rel g_act_one]
    mov [rcx+rbx*8],rax
    mov rax,r14
    imul rax,rax,MAX_CHUNK
.one:
    add rax,255
    and rax,-256
    mov rdi,rax
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    lea rcx,[rel g_act_va]
    mov [rcx+rbx*8],rax
    cmp dword [r13+4],1
    jne .single
    cmp dword [rel g_one_acts],0
    je .reg
.single:
    lea rcx,[rel g_act_one]             ; without rows (or PF_ONE_ACTS): the one buffer
    mov [rcx+rbx*8],rax
    jmp .reg
.view:
    shl rax,2
    mov ecx,[r13+8]                     ; the activation it views
    lea rdx,[rel g_act_va]
    mov r8,[rdx+rcx*8]
    add r8,rax
    mov [rdx+rbx*8],r8
    lea rdx,[rel g_act_one]
    mov r8,[rdx+rcx*8]
    add r8,rax
    mov [rdx+rbx*8],r8
.reg:
    lea rcx,[rel g_act_va]
    mov rdi,[rcx+rbx*8]
    call ops_act
    inc ebx
    jmp .a
.a_d:
    ; a second handle on each activation's chunk buffer, whatever the mode:
    ; a head's last_row reads its forward's rows
    xor ebx,ebx
.rh:
    cmp ebx,[r12+PH_NACT]
    jae .rh_d
    lea rcx,[rel g_act_va]
    mov rdi,[rcx+rbx*8]
    call ops_act
    lea rcx,[rel g_act_rh]
    mov [rcx+rbx*4],eax
    inc ebx
    jmp .rh
.rh_d:
    mov eax,[r12+PH_NACT]
    add eax,eax
    mov [rel g_nacts_base],eax
    mov dword [rel g_mode],0            ; the handles hold the chunk buffers
    ; per-layer state: one allocation per state, a slot per layer it is on
    xor ebx,ebx
.s: cmp ebx,[r12+PH_NST]
    jae .s_d
    mov eax,[r12+PH_ST]
    lea r13,[r12+rax]
    imul eax,ebx,12
    add r13,rax
    mov edi,[r13]
    call eval
    add rax,255
    and rax,-256
    lea rcx,[rel g_st_stride]
    mov [rcx+rbx*8],rax
    ; slots
    xor r14d,r14d                       ; layer
    xor r15d,r15d                       ; slots
.sl:
    cmp r14d,[rel g_nlayers]
    jae .sl_d
    mov [rel g_L],r14d
    mov eax,1
    cmp dword [r13+4],-1
    je .on
    mov edi,[r13+4]
    call eval
.on:
    imul ecx,ebx,MAX_LAYERS
    add ecx,r14d
    lea rdx,[rel g_st_slot]
    test rax,rax
    jz .off
    mov [rdx+rcx*4],r15d
    inc r15d
    jmp .sn
.off:
    mov dword [rdx+rcx*4],-1
.sn:
    inc r14d
    jmp .sl
.sl_d:
    lea rcx,[rel g_st_stride]
    mov rdi,[rcx+rbx*8]
    imul rdi,r15
    lea rcx,[rel g_st_bytes]
    mov [rcx+rbx*8],rdi
    test rdi,rdi
    jz .s_n
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    lea rcx,[rel g_st_va]
    mov [rcx+rbx*8],rax
.s_n:
    inc ebx
    jmp .s
.s_d:
    call alloc_ropes
    test rax,rax
    jnz .oom
    call alloc_forms
    test rax,rax
    jnz .oom
    ; the logits: the head's argmax input (an activation named by the program)
    xor eax,eax
    jmp .ret
.oom:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; alloc_forms() -> rax 0 | -1: the scratch forms the pack's rows for this
; family read (pack_forms), the state block and the prompt ids
alloc_forms:
    push rbx
    push r12
    mov rax,[rel g_prog]
    mov edi,[rax+PH_SCRATCH]
    cmp edi,-1
    je .mk
    call eval
    mov [rel g_maxk],rax
.mk:
    mov r12,[rel g_maxk]
    lea rbx,[rel ops_ctx]
    ; the state block and ids: coherent system memory; the block 256 bytes
    ; in (the qwen35 kernels' GEMMs read the state from 8 bytes before it)
    mov edi,16384
    mov esi,ALLOC_SYS
    call fam_alloc
    test rax,rax
    jz .oom
    lea rcx,[rax+0x100]
    mov [rbx+OC_STATE],rcx
    lea rcx,[rax+0x1000]
    mov [rbx+OC_IDS],rcx
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_forms                     ; -> eax FMT_* set (and PF_SHARE_Q81)
    mov r12d,eax
    test r12d,FMT_Q8_1
    jz .f16
    test r12d,PF_SHARE_Q81
    jnz .f16
    mov rdi,[rel g_maxk]
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q81],rax
    mov rdi,[rel g_maxk]
    shr rdi,2
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q81_DS],rax
.f16:
    test r12d,FMT_F16P
    jz .q8
    mov rdi,[rel g_maxk]
    imul rdi,rdi,MAX_CHUNK * 2
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_F16P],rax
.q8:
    test r12d,FMT_Q8
    jz .fx
    mov rdi,[rel g_maxk]
    imul rdi,rdi,MAX_CHUNK
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8B],rax
    mov rdi,[rel g_maxk]
    imul rdi,rdi,MAX_CHUNK / 8
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8B_SC],rax
    mov rdi,[rel g_maxk]                ; the IMMA GEMMs' activation scales and
    imul rdi,rdi,MAX_CHUNK / 4          ; block sums, 16 bytes per 64 (PX_SS)
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8B_SS],rax
    mov edi,KQ_FX_BYTES                 ; stream-K partial tiles of its GEMMs
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_FX],rax
    test r12d,PF_SHARE_Q81              ; the Q8_1 row in the Q8 rows' storage
    jz .fx
    mov rax,[rbx+OC_Q8B]
    mov [rbx+OC_Q81],rax
    mov rax,[rbx+OC_Q8B_SC]
    mov [rbx+OC_Q81_DS],rax
    mov dword [rel ops_share_q81],1
.fx:
    ; argmax scratch, 4 KiB of device memory
    mov edi,4096
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_SCRATCH],rax
    xor eax,eax
    pop r12
    pop rbx
    ret
.oom:
    mov rax,-1
    pop r12
    pop rbx
    ret


; alloc_ropes() -> rax 0 | -1: each RoPE table of the program. static:
; cos and sin [max_seq][dims/2], shared/math.asm's FP64 math rounded to FP32;
; angles: a per-run table of [MAX_CHUNK] rows the host writes (OC_ROPE)
alloc_ropes:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,[rel g_prog]
    xor ebx,ebx
.r: cmp ebx,[r12+PH_NRO]
    jae .ok
    mov eax,[r12+PH_RO]
    imul ecx,ebx,12
    add rax,rcx
    lea r13,[r12+rax]
    mov edi,[r13+4]
    call eval
    mov [rel g_rope_theta],eax
    mov edi,[r13+8]
    call eval
    cmp rax,256                         ; the host's tables hold 256 a row
    ja .bad
    mov [rel g_rope_dims],rax
    cmp dword [r13],1
    jne .angles
    call rope_static
    test rax,rax
    jnz .bad
    lea rcx,[rel g_ro_cos]
    mov rax,[rel g_tmp_cos]
    mov [rcx+rbx*8],rax
    lea rcx,[rel g_ro_sin]
    mov rax,[rel g_tmp_sin]
    mov [rcx+rbx*8],rax
    jmp .n
.angles:
    call rope_angles_init
    test rax,rax
    jnz .bad
    lea rcx,[rel g_ro_cos]
    mov rax,[rel g_angles_va]
    mov [rcx+rbx*8],rax
    lea rcx,[rel g_ro_sin]
    mov [rcx+rbx*8],rax
.n: inc ebx
    jmp .r
.ok:
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rope_static() -> rax 0 | -1: g_tmp_cos / g_tmp_sin (the dense engine's tables)
rope_static:
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rdi,[rel inv_freq]
    mov rsi,[rel g_rope_dims]
    movd xmm0,[rel g_rope_theta]
    call init_rope_freqs
    mov r12,[rel g_rope_dims]
    shl r12,1                           ; bytes per position (dims/2 x 4)
    mov r13,r12
    imul r13,[rel g_max_seq]
    lea rdi,[r13*2]
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel g_tmp_cos],rax
    add rax,r13
    mov [rel g_tmp_sin],rax
    mov rax,STAGE_BYTES / 2
    xor edx,edx
    div r12
    mov r14,rax                         ; positions per piece
    xor r15d,r15d
.piece:
    cmp r15,[rel g_max_seq]
    jae .done
    mov rax,[rel g_max_seq]
    sub rax,r15
    cmp rax,r14
    cmova rax,r14
    push rax
    push rax
    xor ecx,ecx
.pos:
    cmp rcx,[rsp]
    jae .copy
    push rcx
    mov rax,rcx
    imul rax,r12
    mov rdi,[rel g_stage]
    add rdi,rax
    lea rsi,[rdi+STAGE_BYTES/2]
    lea rdx,[rel inv_freq]
    lea r8,[r15+rcx]
    mov rcx,[rel g_rope_dims]
    shr rcx,1
    call compute_rope_cs
    pop rcx
    inc rcx
    jmp .pos
.copy:
    sfence
    mov rdx,[rsp]
    imul rdx,r12
    mov rdi,r15
    imul rdi,r12
    add rdi,[rel g_tmp_cos]
    mov rsi,[rel g_stage]
    call fam_dma
    mov rdx,[rsp]
    imul rdx,r12
    mov rdi,r15
    imul rdi,r12
    add rdi,[rel g_tmp_sin]
    mov rsi,[rel g_stage]
    add rsi,STAGE_BYTES/2
    call fam_dma
    pop rax
    pop rax
    add r15,rax
    jmp .piece
.done:
    xor eax,eax
    jmp .ret
.oom:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rope_angles_init() -> rax 0 | -1: the per-run table (BAR VRAM, the CPU
; writes it), its frequencies and the cache of the first ROPE_CACHE_N
; positions (the qwen35 engine's x87 arithmetic: the same bytes)
rope_angles_init:
    push rbx
    mov edi,MAX_CHUNK * 1024
    mov esi,ALLOC_BARVRAM & ~8
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel g_angles_va],rax
    mov [rel ops_ctx+OC_ROPE],rax
    ; frequencies: theta ^ (-2i / dims)
    xor ecx,ecx
.f: cvtsi2ss xmm0,ecx
    addss xmm0,xmm0
    cvtsi2ss xmm1,qword [rel g_rope_dims]
    divss xmm0,xmm1
    movss [rel g_ftmp],xmm0
    fld dword [rel g_ftmp]
    fchs
    fld dword [rel g_rope_theta]
    fyl2x
    fld st0
    frndint
    fxch st1
    fsub st0,st1
    f2xm1
    fld1
    faddp
    fscale
    fstp st1
    lea rax,[rel rope_freq]
    fstp dword [rax+rcx*4]
    inc ecx
    lea eax,[rcx*2]
    cmp rax,[rel g_rope_dims]
    jb .f
    mov eax,__float32__(1.0)            ; one pair: a step of 1
    cmp ecx,2
    jb .step
    mov eax,[rel rope_freq+4]
.step:
    mov [rel ops_ctx+OC_ROPE_STEP],eax
    ; the cache
    xor ebx,ebx
    lea rdi,[rel rope_cache]
    lea r8,[rel rope_freq]
    mov rdx,[rel g_rope_dims]
    shr rdx,1
.ct:
    cvtsi2ss xmm0,rbx
    xor ecx,ecx
.cp:
    movss xmm1,[r8+rcx*4]
    mulss xmm1,xmm0
    movss [rel g_ftmp],xmm1
    fld dword [rel g_ftmp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r9,[rdi+rdx*4]
    fstp dword [r9+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .cp
    lea rdi,[rdi+rdx*8]
    inc rbx
    cmp rbx,ROPE_CACHE_N
    jb .ct
    xor eax,eax
    pop rbx
    ret
.oom:
    mov rax,-1
    pop rbx
    ret

; rope_angles(edi = start, esi = rows): the rows' angles into the table
rope_angles:
    cmp qword [rel g_angles_va],0
    je .r
    push rbx
    push r12
    push r13
    mov r12d,edi
    mov r13d,esi
    lea eax,[r12+r13]
    cmp eax,ROPE_CACHE_N
    ja .live
    mov rdx,[rel g_rope_dims]
    shl rdx,2
    mov eax,r12d
    imul rax,rdx
    lea rsi,[rel rope_cache]
    add rsi,rax
    mov eax,r13d
    imul rdx,rax
    mov rdi,[rel g_angles_va]
    call stream
    jmp .d
.live:
    xor ebx,ebx
    lea rdi,[rel rope_host]
    lea r9,[rel rope_freq]
.at:
    lea eax,[r12+rbx]
    cvtsi2ss xmm0,rax
    xor ecx,ecx
    mov rdx,[rel g_rope_dims]
    shr rdx,1
.ap:
    movss xmm1,[r9+rcx*4]
    mulss xmm1,xmm0
    movss [rel g_ftmp],xmm1
    fld dword [rel g_ftmp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r8,[rdi+rdx*4]
    fstp dword [r8+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .ap
    lea rdi,[rdi+rdx*8]
    inc ebx
    cmp ebx,r13d
    jb .at
    mov rdx,rdi
    lea rsi,[rel rope_host]
    sub rdx,rsi
    mov rdi,[rel g_angles_va]
    call stream
.d: pop r13
    pop r12
    pop rbx
.r: ret

; ===========================================================================
; The interpreter: a graph's code into op calls
; ===========================================================================
; run_code(rdi = code, esi = bytes) -> rax 0 | -1
run_code:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12d,esi
    add r12,rdi                         ; end
.l: cmp rbx,r12
    jae .ok
    movzx eax,byte [rbx]
    cmp eax,1
    je .op
    cmp eax,2
    je .for
    cmp eax,3
    je .if
    jmp .bad
.op:
    mov rdi,rbx
    call do_op
    test rax,rax
    jnz .bad
    movzx eax,word [rbx+2]
    lea rbx,[rbx+rax*8+4]
    jmp .l
.for:
    mov edi,[rbx+4]
    call eval
    mov r13d,eax                        ; count
    mov r14d,[rbx+8]                    ; body bytes
    lea r15,[rbx+12]                    ; body
    push qword [rel g_L]
    xor ecx,ecx
.fl:
    cmp ecx,r13d
    jae .fd
    mov [rel g_L],ecx
    push rcx
    push rcx
    mov rdi,r15
    mov esi,r14d
    call run_code
    pop rcx
    pop rcx
    test rax,rax
    jnz .bad_pop
    inc ecx
    jmp .fl
.fd:
    pop qword [rel g_L]
    lea rbx,[r15+r14]
    jmp .l
.bad_pop:
    pop qword [rel g_L]
    jmp .bad
.if:
    mov edi,[rbx+4]
    call eval
    mov r13d,[rbx+8]                    ; then bytes
    mov r14d,[rbx+12]                   ; else bytes
    lea r15,[rbx+16]
    test rax,rax
    jz .else
    mov rdi,r15
    mov esi,r13d
    call run_code
    jmp .ifd
.else:
    lea rdi,[r15+r13]
    mov esi,r14d
    call run_code
.ifd:
    test rax,rax
    jnz .bad
    lea rbx,[r15+r13]
    add rbx,r14
    jmp .l
.ok:
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; wsel(rdi = tensor record, esi = the call's rows) -> rax VA, edx type, ecx
; stride, r8d layout: the form of the weight this call reads
wsel:
    mov rax,[rdi+TR_VA]
    mov edx,[rdi+TR_TYPE]
    mov ecx,[rdi+TR_STRIDE]
    mov r8d,[rdi+TR_LAY]
    ret

; do_op(rdi = OP instruction) -> rax 0 | -1
do_op:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    lea r12,[rel g_opa]
    mov rdi,r12
    call opa_clear
    movzx eax,byte [rbx+1]
    mov [r12+OPA_OP],eax
    mov eax,[rel g_lay]
    mov [r12+OPA_WLAY],eax
    mov eax,[rel g_rows]
    cmp dword [rel g_head_mode],0
    je .rows
    mov eax,1
.rows:
    mov [r12+OPA_ROWS],eax
    mov dword [rel g_stk_n],0
    movzx r13d,word [rbx+2]             ; fields
    lea r14,[rbx+4]
.f: test r13d,r13d
    jz .fd
    movzx r15d,word [r14]               ; offset
    movzx eax,byte [r14+2]              ; kind
    mov edi,[r14+4]                     ; value
    cmp eax,K_U32
    je .u32
    cmp eax,K_F32
    je .u32
    cmp eax,K_W0
    je .w0
    cmp eax,K_W1
    je .w1
    cmp eax,K_W2
    je .w2
    cmp eax,K_TVA
    je .tva
    cmp eax,K_ACT
    je .act
    cmp eax,K_STATE
    je .state
    cmp eax,K_ROPE
    je .rope
    jmp .bad
.u32:
    call eval
    mov [r12+r15],eax
    jmp .fn
.w0:
    call tref_rec
    test rax,rax
    jz .bad
    push rax
    mov rdi,rax
    mov esi,[r12+OPA_ROWS]
    call wsel
    mov [r12+OPA_W],rax
    mov [r12+OPA_WT],edx
    mov [r12+OPA_WSTRIDE],ecx
    mov [r12+OPA_WLAY],r8d
    pop rcx
    push rcx
    mov rcx,[rcx+TR_VA0]                ; the rows as uploaded, too
    test rcx,rcx
    cmovz rcx,rax
    mov [r12+OPA_W0F],rcx
    pop rax
    mov rcx,[rax+TR_NE1]
    mov [r12+OPA_M],ecx
    mov rcx,[rax+TR_NE0]
    mov [r12+OPA_K],ecx
    mov [rel g_stk],rax
    mov dword [rel g_stk_n],1
    jmp .fn
.w1:
.w2:
    push rax
    call tref_rec
    pop rcx
    test rax,rax
    jz .bad
    push rcx
    push rax
    mov rdi,rax
    mov esi,[r12+OPA_ROWS]
    call wsel
    mov r9,rax
    pop rax
    pop rcx
    cmp ecx,K_W2
    je .w2s
    mov [r12+OPA_W1],r9
    mov [r12+OPA_WT1],edx
    mov rdx,[rax+TR_VA0]
    test rdx,rdx
    cmovz rdx,r9
    mov [r12+OPA_W1F],rdx
    mov rdx,[rax+TR_NE1]
    mov [r12+OPA_M1],edx
    mov [rel g_stk+8],rax
    mov dword [rel g_stk_n],2
    jmp .fn
.w2s:
    mov [r12+OPA_W2],r9
    mov [r12+OPA_WT2],edx
    mov [rel g_stk+16],rax
    mov dword [rel g_stk_n],3
    jmp .fn
.tva:
    call tref_rec
    test rax,rax
    jz .bad
    mov rcx,[rax+TR_VA]
    mov [r12+r15],rcx
    jmp .fn
.act:
    mov [r12+r15],edi
    jmp .fn
.state:
    imul ecx,edi,MAX_LAYERS
    add ecx,[rel g_L]
    lea rdx,[rel g_st_slot]
    mov ecx,[rdx+rcx*4]
    cmp ecx,-1
    je .bad
    lea rdx,[rel g_st_stride]
    mov rax,[rdx+rdi*8]
    imul rax,rcx
    lea rdx,[rel g_st_va]
    add rax,[rdx+rdi*8]
    mov [r12+r15],rax
    jmp .fn
.rope:
    mov ecx,edi
    and ecx,0x7fffffff
    lea rdx,[rel g_ro_cos]
    test edi,edi
    jns .rc
    lea rdx,[rel g_ro_sin]
.rc:
    mov rax,[rdx+rcx*8]
    mov [r12+r15],rax
.fn:
    add r14,8
    dec r13d
    jmp .f
.fd:
    cmp dword [r12+OPA_OP],OP_LAST_ROW  ; it reads the forward's rows (in a head:
    jne .nlr                            ; the chunk buffer)
    mov eax,[r12+OPA_IN]
    cmp eax,MAX_ACT
    jae .nlr
    lea rcx,[rel g_act_rh]
    mov eax,[rcx+rax*4]
    mov [r12+OPA_IN],eax
.nlr:
    cmp dword [r12+OPA_OP],OP_MATMUL
    jne .rec
    cmp dword [rel g_stk_n],2
    jae .stacked
.rec:
    cmp dword [r12+OPA_OP],OP_ARGMAX
    jne .rec2
    mov edi,[r12+OPA_IN]
    call ops_act_va
    mov [rel logits_va],rax
    mov eax,[r12+OPA_M]
    mov [rel vocab],rax
.rec2:
    mov rdi,r12
    call ops_record
    jmp .ret
.stacked:
    call record_stacked
    jmp .ret
.bad:
    mov dword [rel ops_err],11
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; record_stacked() -> rax 0 | -1: a MATMUL over 2 or 3 stacked matrices
; (g_opa, g_stk): runs of matrices adjacent in device memory with one type
; and stride become one call; the output of each run starts at its first
; row's column, rows LDY apart (the given LDY, or the total M)
record_stacked:
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea r12,[rel g_opa]
    ; total M
    xor r13d,r13d
    xor ebx,ebx
.t: cmp ebx,[rel g_stk_n]
    jae .td
    lea rax,[rel g_stk]
    mov rax,[rax+rbx*8]
    add r13,[rax+TR_NE1]
    inc ebx
    jmp .t
.td:
    cmp dword [r12+OPA_LDY],0
    jne .ld
    ; one run? then LDY stays 0 (M); else the total
    mov dword [rel g_ldy_auto],1
.ld:
    mov r14d,[r12+OPA_OUT]              ; the output's handle
    xor ebx,ebx                         ; first matrix of the run
    xor r15d,r15d                       ; its column
.run:
    cmp ebx,[rel g_stk_n]
    jae .ok
    lea rax,[rel g_stk]
    mov rsi,[rax+rbx*8]
    mov rdx,[rsi+TR_NE1]                ; run rows
    lea ecx,[rbx+1]
.ext:
    cmp ecx,[rel g_stk_n]
    jae .emit
    lea rax,[rel g_stk]
    mov rdi,[rax+rcx*8]
    lea rax,[rel g_stk]
    mov r8,[rax+rcx*8-8]                ; the previous
    ; the two matrices' forms for this call (wsel): one type and stride, and
    ; the second right after the first
    push rcx
    push rdx
    push rdi
    mov rdi,r8
    mov esi,[r12+OPA_ROWS]
    push r8
    call wsel
    pop r8
    mov r10,[r8+TR_NE1]
    imul r10,rcx
    add r10,rax                         ; the first's end
    mov r11d,edx                        ; its type
    mov [rel g_wsel_str],ecx
    mov rdi,[rsp]
    mov esi,[r12+OPA_ROWS]
    call wsel
    pop rdi
    cmp edx,r11d
    jne .ext_no
    cmp ecx,[rel g_wsel_str]
    jne .ext_no
    cmp rax,r10
    jne .ext_no
    pop rdx
    pop rcx
    jmp .ext_yes
.ext_no:
    pop rdx
    pop rcx
    jmp .emit
.ext_yes:
    add rdx,[rdi+TR_NE1]
    inc ecx
    jmp .ext
.emit:
    push rcx
    push rdx
    ; the run's call
    lea rdi,[rel g_opa2]
    mov rsi,r12
    push rcx
    mov ecx,OPA_SIZE
    rep movsb
    pop rcx
    lea rax,[rel g_stk]
    mov rdi,[rax+rbx*8]
    mov r9,[rdi+TR_VA0]
    mov esi,[r12+OPA_ROWS]
    call wsel
    lea rdi,[rel g_opa2]
    mov [rdi+OPA_W],rax
    mov [rdi+OPA_WT],edx
    mov [rdi+OPA_WSTRIDE],ecx
    mov [rdi+OPA_WLAY],r8d
    test r9,r9
    cmovz r9,rax
    mov [rdi+OPA_W0F],r9
    mov qword [rdi+OPA_W1F],0
    mov rax,[rsp]
    mov [rdi+OPA_M],eax
    mov qword [rdi+OPA_W1],0
    mov dword [rdi+OPA_WT1],0
    mov dword [rdi+OPA_M1],0
    mov qword [rdi+OPA_W2],0
    mov dword [rdi+OPA_WT2],0
    ; one run of all: the given LDY; several: LDY = total when not given
    cmp ebx,0
    jne .several
    mov rax,[rsp]
    cmp rax,r13
    je .out
.several:
    cmp dword [rel g_ldy_auto],0
    je .out
    mov [rdi+OPA_LDY],r13d
.out:
    test r15d,r15d
    jz .rec
    mov edi,r14d
    mov esi,r15d
    call view_of
    lea rdi,[rel g_opa2]
    mov [rdi+OPA_OUT],eax
.rec:
    lea rdi,[rel g_opa2]
    call ops_record
    pop rdx
    pop rcx
    test rax,rax
    jnz .bad
    add r15d,edx
    mov ebx,ecx
    jmp .run
.ok:
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    mov dword [rel g_ldy_auto],0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; view_of(edi = handle, esi = column) -> eax = a handle at that column (cached)
view_of:
    push rbx
    xor ebx,ebx
.l: cmp ebx,[rel g_nviews]
    jae .new
    lea rax,[rel g_views]
    cmp [rax+rbx*8],edi
    jne .n
    cmp [rax+rbx*8+4],esi
    jne .n
    lea rax,[rel g_view_h]
    mov eax,[rax+rbx*4]
    pop rbx
    ret
.n: inc ebx
    jmp .l
.new:
    cmp ebx,64
    jae .full
    lea rax,[rel g_views]
    mov [rax+rbx*8],edi
    mov [rax+rbx*8+4],esi
    push rsi
    call ops_act_va
    pop rsi
    lea rdi,[rax+rsi*4]
    call ops_act
    lea rcx,[rel g_view_h]
    mov [rcx+rbx*4],eax
    inc dword [rel g_nviews]
    pop rbx
    ret
.full:
    mov eax,NO_ACT
    pop rbx
    ret

; acts_mode(edi = 0 chunk | 1 one row) -> rax 0 | -1: the activations'
; buffers for the graph code recorded next (a prompt chunk's forward: the
; chunk buffers; a decode step's forward and every head: the one-row
; buffers). The views made by record_stacked go with the old ones. With
; one buffer per activation (PF_ONE_ACTS) nothing changes.
acts_mode:
    cmp dword [rel g_one_acts],0
    jne .same
    cmp edi,[rel g_mode]
    je .same
    push rbx
    push r12
    push r13
    mov r13d,edi
    call ops_settle                     ; nothing held across the change
    test rax,rax
    jnz .r
    mov [rel g_mode],r13d
    mov r12,[rel g_prog]
    xor ebx,ebx
.l: cmp ebx,[r12+PH_NACT]
    jae .d
    lea rcx,[rel g_act_va]
    mov rsi,[rcx+rbx*8]
    test r13d,r13d
    jz .s
    lea rcx,[rel g_act_one]
    mov rsi,[rcx+rbx*8]
.s: mov edi,ebx
    call ops_act_set
    inc ebx
    jmp .l
.d: mov edi,[rel g_nacts_base]
    call ops_acts_keep
    mov dword [rel g_nviews],0
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret
.same:
    xor eax,eax
    ret

; ===========================================================================
; Graphs and runs
; ===========================================================================
; record_forward(edi = rows) -> rax 0 | -1: the forward code into the open graph
record_forward:
    mov [rel g_rows],edi
    mov [rel ops_ctx+OC_B],edi
    mov [rel ops_ctx+OC_CHUNK],edi
    mov rax,[rel g_prog]
    mov edi,[rax+PH_GF]
    mov esi,[rax+PH_GFLEN]
    add rdi,rax
    jmp run_code

; record_head() -> rax 0 | -1: the head code (rows 1; B the forward's)
record_head:
    mov eax,[rel g_rows]
    mov [rel g_head_b],eax
    mov rax,[rel g_prog]
    mov edi,[rax+PH_GH]
    mov esi,[rax+PH_GHLEN]
    add rdi,rax
    ; B in expressions stays the chunk's; ops record 1 row
    mov dword [rel g_head_mode],1
    call run_code
    mov dword [rel g_head_mode],0
    ret

; record_decode(edi = position) -> rax 0 | -1: the persistent decode graphs
; for the pack's regime at that position
record_decode:
    push rbx
    mov ebx,edi
    mov [rel ops_ctx+OC_START],ebx
    mov edi,ebx
    call pack_regime
    mov [rel g_regime],eax
    call ops_reset
    mov dword [rel g_chunk],0
    mov edi,1
    call acts_mode
    test rax,rax
    jnz .r
    ; forward alone, first (a graph the family's reference engine does not
    ; record: it runs the first part of its decode graph; pack_aside)
    mov edi,1
    call pack_aside
    mov dword [rel ops_ctx+OC_B],1
    lea rdi,[rel g_fwd]
    mov esi,GK_DECODE
    xor edx,edx
    call ops_begin
    mov edi,1
    call record_forward
    test rax,rax
    jnz .r
    call ops_end
    test rax,rax
    jnz .r
    xor edi,edi
    call pack_aside
    ; forward + head
    mov dword [rel ops_ctx+OC_B],1
    lea rdi,[rel g_dec]
    mov esi,GK_DECODE
    xor edx,edx
    call ops_begin
    mov edi,1
    call record_forward
    test rax,rax
    jnz .r
    call record_head
    test rax,rax
    jnz .r
    call ops_end
.r: push rax
    xor edi,edi
    call pack_aside
    pop rax
    pop rbx
    ret

; set_state(edi = token, esi = start, edx = rows): the pack's state block
; and the RoPE angles of the rows
set_state:
    push rbx
    push r12
    push r13
    mov ebx,edi
    mov r12d,esi
    mov r13d,edx
    mov rdi,[rel ops_ctx+OC_STATE]
    mov esi,ebx
    mov edx,r12d
    mov ecx,r13d
    mov r8d,[rel ops_ctx+OC_FAM]
    call pack_state
    mov edi,r12d
    mov esi,r13d
    call rope_angles
    sfence
    pop r13
    pop r12
    pop rbx
    ret

; run_decode(edi = token, esi = 1 head | 0 forward alone) -> eax = token
; (after a GPU timeout: the turn's end, nothing submitted)
run_decode:
    cmp dword [rel ops_gpu_hung],0
    jne .hung
    push rbx
    push r12
    mov ebx,edi
    mov r12d,esi
    mov edi,[rel g_pos]
    call pack_regime
    cmp eax,[rel g_regime]
    je .ok
    mov edi,[rel g_pos]
    call record_decode
    test rax,rax                        ; a rebuild that did not fit: the graph
    jz .ok                              ; is half written, so nothing more runs
    mov dword [rel ops_gpu_hung],1
    lea rdi,[rel s_regraph]
    call say
    mov edi,[rel ops_ctx+OC_FAM]        ; the turn's end where out_token reads
    call pack_out_tok                   ; it, as gpu_timeout does: a prompt's
    mov rcx,[rel ops_ctx+OC_STATE]      ; head (run_head skips) reads it too
    mov edx,[rel tok_im_end]
    mov [rcx+rax],edx
    pop r12
    pop rbx
    mov eax,[rel tok_im_end]
    ret
.ok:
    mov edi,ebx
    mov esi,[rel g_pos]
    mov edx,1
    call set_state
    lea rdi,[rel g_dec]
    test r12d,r12d
    jnz .run
    lea rdi,[rel g_fwd]
.run:
    call ops_run
    test eax,eax
    jnz .done
    call gpu_timeout
.done:
    inc dword [rel g_pos]
    call out_token
    pop r12
    pop rbx
    ret
.hung:
    mov eax,[rel tok_im_end]
    ret

; out_token() -> eax: the token the last head chose
out_token:
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok                   ; -> eax offset in the state block
    mov rcx,[rel ops_ctx+OC_STATE]
    mov eax,[rcx+rax]
    ret

gpu_timeout:
    push rbx
    mov dword [rel ops_gpu_hung],1      ; (a host's loop that does not stop
    lea rdi,[rel s_timeout]             ; at the turn's end reads it)
    call say
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok
    mov rcx,[rel ops_ctx+OC_STATE]
    mov edx,[rel tok_im_end]
    mov [rcx+rax],edx                   ; end the turn
    pop rbx
    ret

; ===========================================================================
; llm_ops (System V; every one keeps rbx, rbp, r12-r15)
; ===========================================================================
lo_reset:
    cmp dword [rel ops_gpu_hung],0      ; after a GPU timeout nothing more is
    jne .hung                           ; written or submitted
    push rbx
    push r12
    mov dword [rel g_pos],0
    ; per-layer state back to zeros (the recurrent ones; KV is overwritten)
    mov r12,[rel g_prog]
    xor ebx,ebx
.s: cmp ebx,[r12+PH_NST]
    jae .d
    lea rcx,[rel g_st_bytes]
    mov rdx,[rcx+rbx*8]
    test rdx,rdx
    jz .n
    mov eax,[r12+PH_ST]
    add rax,r12
    imul ecx,ebx,12
    cmp dword [rax+rcx+8],0             ; zeroed at reset?
    je .n
    lea rcx,[rel g_st_va]
    mov rdi,[rcx+rbx*8]
    call zero_dev
.n: inc ebx
    jmp .s
.d: pop r12
    pop rbx
.hung:
    ret

; zero_dev(rdi = VA, rdx = bytes): device memory to zeros through staging
zero_dev:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rdx
    cmp byte [rel g_stage_zero],0
    jne .z
    mov rdi,[rel g_stage]
    xor eax,eax
    mov ecx,STAGE_BYTES / 8
    rep stosq
    sfence
    mov byte [rel g_stage_zero],1
.z: test r13,r13
    jz .d
    mov ebx,STAGE_BYTES
    cmp r13,rbx
    cmovb rbx,r13
    mov rdi,r12
    mov rsi,[rel g_stage]
    mov rdx,rbx
    call fam_dma
    add r12,rbx
    sub r13,rbx
    jmp .z
.d: pop r13
    pop r12
    pop rbx
    ret

; (rdi = text, rsi = bytes, rdx = ids out, rcx = room) -> rax = ids
lo_encode:
    jmp tok_encode

; (edi = id) -> rax = bytes, rdx = length
lo_piece:
    jmp tok_piece

; (rdi = ids, rsi = count): KV and state for them, logits and token of the last
lo_prefill:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov byte [rel g_stage_zero],0
    mov r12,rdi
    mov r13,rsi
    mov [rel g_pf_n],rsi                ; the call's tokens
.chunk:
    cmp dword [rel ops_gpu_hung],0      ; after a GPU timeout nothing more is
    jne .done                           ; written or submitted
    test r13,r13
    jz .done
    mov r14,r13
    cmp r14,[rel g_chunk_max]
    jbe .sz
    mov r14,[rel g_chunk_max]
.sz:
    mov eax,[rel g_pos]
    add rax,r14
    cmp rax,[rel g_max_seq]
    ja .done                            ; (the engine keeps prompts in the context)
    xor r15d,r15d
    cmp r14,r13
    sete r15b                           ; the last chunk: with the head
    cmp r14,1
    jne .batch
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_tail_batch                ; a one-token call or tail: the pack says
    cmp eax,2
    je .fwd
    cmp qword [rel g_pf_n],1            ; a one-token call: a decode step
    je .dec
    test eax,eax
    jnz .batch
.dec:
    mov edi,[r12]
    mov esi,r15d
    call run_decode
    jmp .next
.fwd:
    ; the decode graph's forward, then the head as a graph of its own
    mov edi,[r12]
    xor esi,esi
    call run_decode
    test r15d,r15d
    jz .next
    call run_head
    jmp .next
.batch:
    mov rdi,[rel ops_ctx+OC_IDS]
    mov rsi,r12
    mov rcx,r14
    rep movsd
    ; the state block and RoPE rows first: the encoder may start the
    ; graph's first segment while it records the rest (enc_maybe_split)
    xor edi,edi
    mov esi,[rel g_pos]
    mov edx,r14d
    call set_state
    ; this chunk's graph
    mov dword [rel g_chunk],1
    xor edi,edi
    call acts_mode
    test rax,rax
    jnz .fail
    mov eax,[rel g_pos]
    mov [rel ops_ctx+OC_START],eax
    mov [rel ops_ctx+OC_B],r14d
    lea rdi,[rel g_pf]
    mov esi,GK_BATCH
    mov edx,1
    call ops_begin
    cmp r14,1
    sete al
    movzx eax,al
    mov [rel ops_many],eax              ; B = 1: the chunk's rows all the same
    mov edi,r14d
    call record_forward
    mov dword [rel ops_many],0
    test rax,rax
    jnz .fail
    test r15d,r15d
    jz .end
    mov edi,1
    call acts_mode
    test rax,rax
    jnz .fail
    call record_head
    test rax,rax
    jnz .fail
.end:
    call ops_end
    test rax,rax
    jnz .fail
    lea rdi,[rel g_pf]
    call ops_run
    test eax,eax
    jnz .ok
    call gpu_timeout                    ; (the turn's end; the host stops)
    jmp .done
.ok:
    add [rel g_pos],r14d
.next:
    lea r12,[r12+r14*4]
    sub r13,r14
    mov rax,[rel g_env]
    mov rax,[rax+QE_NET_POLL]
    test rax,rax
    jz .chunk
    call rax
    jmp .chunk
.fail:
    lea rdi,[rel s_bad_graph]
    call say
    mov eax,[rel ops_err]
    call say_hex
    lea rdi,[rel s_bad_end]
    call say
    call gpu_timeout
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; run_head(): the head on the last token's row, recorded and run as a graph
; of its own (pack_tail_batch 2)
run_head:
    cmp dword [rel ops_gpu_hung],0      ; after a GPU timeout: nothing
    jne .r                              ; submitted (the turn has ended)
    mov dword [rel g_rows],1
    mov dword [rel ops_ctx+OC_CHUNK],1
    mov dword [rel ops_ctx+OC_B],1
    mov eax,[rel g_pos]
    mov [rel ops_ctx+OC_START],eax
    lea rdi,[rel g_pf]
    mov esi,GK_BATCH
    mov edx,1
    call ops_begin
    call record_head
    test rax,rax
    jnz .fail
    call ops_end
    test rax,rax
    jnz .fail
    lea rdi,[rel g_pf]
    call ops_run
    test eax,eax
    jnz .r
    jmp gpu_timeout
.fail:
    lea rdi,[rel s_bad_graph]
    call say
    mov eax,[rel ops_err]
    call say_hex
    lea rdi,[rel s_bad_end]
    call say
    jmp gpu_timeout
.r: ret

lo_head:
    jmp out_token

; (edi = token) -> eax = the next
lo_step:
    mov eax,[rel g_pos]
    cmp rax,[rel g_max_seq]
    jae .full
    mov esi,1
    jmp run_decode
.full:
    mov eax,[rel tok_im_end]
    ret

lo_commit:
    mov eax,[rel g_pos]
    cmp rax,[rel g_max_seq]
    jae .r
    xor esi,esi
    jmp run_decode
.r: ret

lo_info:
    push rbx
    mov rbx,rdi
    lea rdi,[rel k_name]
    call kv_find
    lea rcx,[rel s_noname]
    test rax,rax
    jz .nm
    cmp edx,8
    jne .nm
    mov rcx,[rax]
    cmp rcx,63
    jbe .cp
    mov ecx,63
.cp:
    lea rsi,[rax+8]
    lea rdi,[rel g_name]
    rep movsb
    mov byte [rdi],0
    lea rcx,[rel g_name]
.nm:
    mov [rbx+LI_NAME],rcx
    mov rax,[rel g_arch]
    mov [rbx+LI_ARCH],rax
    mov eax,[rel g_pos]
    mov [rbx+LI_CTX_POS],rax
    mov rax,[rel g_max_seq]
    mov [rbx+LI_CTX_MAX],rax
    mov eax,[rel g_nlayers]
    mov [rbx+LI_N_LAYERS],rax
    mov qword [rbx+LI_N_EXPERTS],0
    mov eax,[rel tok_im_start]
    mov [rbx+LI_IM_START],eax
    mov eax,[rel tok_im_end]
    mov [rbx+LI_IM_END],eax
    mov eax,[rel tok_think]
    mov [rbx+LI_THINK_S],eax
    mov eax,[rel tok_think_end]
    mov [rbx+LI_THINK_E],eax
    mov dword [rbx+LI_FAMILY],0
    mov rax,[rel g_prog]
    mov ecx,[rax+PH_FLAGS]
    mov [rbx+LI_FLAGS],ecx
    mov rdi,rax
    mov eax,[rdi+PH_SHORT]
    call prog_str
    mov [rbx+LI_SHORT],rdi
    mov rax,[rel g_wts_bytes]
    shr rax,20
    mov [rbx+LI_WTS_MB],rax
    xor eax,eax
    mov r8,[rel g_prog]
    xor ecx,ecx
.kv:
    cmp ecx,[r8+PH_NST]
    jae .kvd
    lea rdx,[rel g_st_bytes]
    add rax,[rdx+rcx*8]
    inc ecx
    jmp .kv
.kvd:
    shr rax,20
    mov [rbx+LI_KV_MB],rax
    pop rbx
    ret

; special_ids: the chat template's tokens through the tokenizer
special_ids:
    lea rdi,[rel k_im_start]
    call tok_special
    mov [rel tok_im_start],eax
    lea rdi,[rel k_im_end]
    call tok_special
    mov [rel tok_im_end],eax
    lea rdi,[rel k_think]
    call tok_special
    mov [rel tok_think],eax
    lea rdi,[rel k_think_end]
    call tok_special
    mov [rel tok_think_end],eax
    ret

section .rodata
s_hello:        db "ops: ", 0
s_pack:         db " on the op runtime, kernel pack ", 0
s_ready:        db "ops: ready", 10, 0
s_nl:           db 10, 0
s_bad_gguf:     db "ops: the GGUF could not be read", 10, 0
s_bad_arch:     db "ops: no graph program for this model's architecture", 10, 0
s_bad_tok:      db "ops: the tokenizer could not be read", 10, 0
s_bad_meta:     db "ops: the GGUF lacks a key the program reads", 10, 0
s_bad_tensor:   db "ops: a tensor is missing or of a type the pack has no layout for: ", 0
s_oom:          db "ops: out of device memory", 10, 0
s_bad_graph:    db "ops: no kernel for an op (ops_err 0x", 0
s_bad_end:      db ": OP_* << 8 | cause; 2: no pack row for the call)", 10, 0
s_timeout:      db "ops: GPU timeout", 10, 0
s_regraph:      db "ops: the decode graph for this position did not fit; stopping", 10, 0
s_noname:       db "model", 0
k_arch:         db "general.architecture", 0
a_q35:          db "qwen35", 0
k_recurrent:    db "@attention.recurrent_layers", 0
k_rope:         db "@rope.dimension_count", 0
k_hdim:         db "@attention.key_length", 0
k_nlayer:       db "@block_count", 0
k_interval:     db "@full_attention_interval", 0
k_name:         db "general.name", 0
k_im_start:     db "<|im_start|>", 0
k_im_end:       db "<|im_end|>", 0
k_think:        db "<think>", 0
k_think_end:    db "</think>", 0
gguf_widths:    db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
align 4
; type, elements per block, bytes per block
type_blocks:    dd 0, 1, 4,  1, 1, 2,  8, 32, 34,  12, 256, 144,  13, 256, 176
                dd 14, 256, 210,  30, 1, 2,  -1, 0, 0

section .data
align 8
g_chunk_max:    dq MAX_CHUNK            ; a prompt chunk's tokens at most

section .bss
alignb 64
t_rec:          resb MAX_T * TR_SIZE
t_hash:         resd 1 << HASH_BITS
t_dofs:         resq MAX_T
kv_key:         resq MAX_KV
kv_val:         resq MAX_KV
kv_type:        resd MAX_KV
alignb 16
g_opa:          resb OPA_SIZE
g_opa2:         resb OPA_SIZE
g_dec:          resb 64
g_fwd:          resb 64
g_pf:           resb 64
g_prep:         resb 64
g_sc:           resq MAX_SC
g_act_va:       resq MAX_ACT            ; each activation's chunk buffer
g_act_one:      resq MAX_ACT            ; its one-row buffer
g_act_rh:       resd MAX_ACT            ; the handle on its chunk buffer
g_st_va:        resq MAX_ST
g_st_stride:    resq MAX_ST
g_st_bytes:     resq MAX_ST
g_st_slot:      resd MAX_ST * MAX_LAYERS
g_ro_cos:       resq MAX_RO
g_ro_sin:       resq MAX_RO
g_stk:          resq 3
g_views:        resq 64
g_view_h:       resd 64
inv_freq:       resb 1024
rope_freq:      resd 256
rope_cache:     resd ROPE_CACHE_N * 256
rope_host:      resd MAX_CHUNK * 256
g_name_buf:     resb 256
g_key_buf:      resb 256
g_arch_buf:     resb 64
g_name:         resb 64
alignb 8
g_env:          resq 1
g_prog:         resq 1
g_arch:         resq 1
g_miss:         resq 1
g_tcache:       resq MAX_TDECL * MAX_LAYERS
g_pf_n:         resq 1                  ; lo_prefill's tokens this call
g_miss_buf:     resb 136
g_bad_type:     resb 1
g_nt:           resq 1
g_nkv:          resq 1
g_align:        resq 1
g_data:         resq 1
g_data_bytes:   resq 1
g_wts_bytes:    resq 1
g_wts_va:       resq 1
g_stage:        resq 1
g_max_seq:      resq 1
g_maxk:         resq 1
g_cur_va:       resq 1
g_dtmp:         resq 1
g_rope_dims:    resq 1
g_tmp_cos:      resq 1
g_tmp_sin:      resq 1
g_angles_va:    resq 1
logits_va:      resq 1
vocab:          resq 1
g_lay:          resd 1
g_L:            resd 1
g_rows:         resd 1
g_head_b:       resd 1
g_head_mode:    resd 1
g_wsel_str:     resd 1
g_nlayers:      resd 1
g_pos:          resd 1
ops_gpu_hung:   resd 1                  ; 1 after a GPU timeout
g_regime:       resd 1
g_stk_n:        resd 1
g_ldy_auto:     resd 1
g_nviews:       resd 1
g_nacts_base:   resd 1                  ; the program's handles and their rh's
g_mode:         resd 1                  ; acts_mode's
g_one_acts:     resd 1                  ; PF_ONE_ACTS: one buffer per activation
g_chunk:        resd 1                  ; CHUNK
g_rope_theta:   resd 1
g_ftmp:         resd 1
g_stage_zero:   resb 1
alignb 4
tok_im_start:   resd 1
tok_im_end:     resd 1
tok_think:      resd 1
tok_think_end:  resd 1
