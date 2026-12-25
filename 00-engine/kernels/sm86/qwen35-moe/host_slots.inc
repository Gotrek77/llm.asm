%include "../../../runtime/scheduler/scheduler_abi.inc"
%include "slot_limit.inc"

section .rodata
slots_opt: db '--slot-stream',0
slot_count_opt: db '--slots',0
slot_trace_opt: db '--slot-trace',0
%ifdef Q4_SLOT_ASYNC
slot_ignore_pipe: dq 1,0,0,0
%endif
%ifdef Q4_HTTP
%include "host_slot_http.inc"
%endif
section .bss
slots_on: resb 1
slot_trace: resb 1
alignb 8
%ifdef Q4_BUDGET
slot_owed: resd 1                 ; deferred slot + 1, zero if none
%endif
slot_count: resd 1
slot_current: resd 1
slot_live: resd 1
slot_req: resd 3
slot_out: resd 2
slot_arena: resq 1
slot_rows: resb SLOT_MAX*work_size
%ifdef Q4_DECODE_FIRST
slot_prompts: resb SLOT_MAX*work_size
%endif
slot_cursor: resq 1
slot_end: resq 1
slot_idptr: resq 1
%ifdef Q4_SLOT_SAMPLE
slot_default_seed: resq 1
slot_begin_seed: resd 1
alignb 8
%endif
slot_left: resq SLOT_MAX
slot_token: resd SLOT_MAX
slot_prompt: resd SLOT_MAX
slot_quota: resq 1
slot_policy: resd 2
slot_stops: resd SLOT_MAX*8
slot_nstop: resd SLOT_MAX
%define SLOT_IDS 65536
slot_ids: resd SLOT_MAX*SLOT_IDS
%ifdef SERVE_REPLAY
slot_bytes: resb SLOT_MAX*TEXT_CAP
slot_bytes_len: resd SLOT_MAX
%endif
section .text
slot_set_count:
    cmp eax,2
    jb usage_error
    cmp rax,SLOT_MAX
    ja usage_error
    lea ecx,[rax-1]
    test ecx,eax
    jnz usage_error
    mov [slot_count],eax
    ret

slot_check_options:
    cmp byte [slots_on],0
    jne .default
    cmp byte [slot_trace],0
    jne usage_error
    cmp dword [slot_count],0
    jne usage_error
.default:
%ifdef Q4_SLOT_SAMPLE
    cmp byte [slots_on],0
    je .width
    cmp dword [temperature],0
    je .width
    cmp byte [slots_on],1
    jne usage_error
    cmp dword [sample_k],2
    jne usage_error
    cmp dword [sample_p],0x3f800000
    jne usage_error
    mov rax,[rng_state]
    mov [slot_default_seed],rax
.width:
%endif
    cmp dword [slot_count],0
    jne .done
    mov dword [slot_count],2
.done:
    ret

; The graph uses globals for its active context. Spill the old slot and
; load the new one from the same field list. Sequence and fences are global.
%assign slot_offset 0
%macro SLOT_FIELD 2
%if %2 = 8
    mov rax,[%1]
    mov rdx,[slot_contexts+r9+slot_offset]
    mov [slot_contexts+r8+slot_offset],rax
    mov [%1],rdx
%else
    mov esi,%1
    lea rdi,[slot_contexts+r8+slot_offset]
    mov ecx,%2
    rep movsb
    lea rsi,[slot_contexts+r9+slot_offset]
    mov edi,%1
    mov ecx,%2
    rep movsb
%endif
%assign slot_offset slot_offset+%2
%endmacro

slot_select:
    cmp edi,[slot_current]
    je .done
    imul r8d,[slot_current],slot_stride
    imul r9d,edi,slot_stride
    mov [slot_current],edi
%ifndef SASS_SM120
    SLOT_FIELD state_va,8
    SLOT_FIELD rope_va,8
    SLOT_FIELD s_ple_emb,8
%endif
%ifdef Q4_BATCH_WIDE
slot_state_base equ slot_offset
%endif
    SLOT_FIELD state_ptrs,1024
%ifdef PAGED_KV
    SLOT_FIELD kv_backed,8
%endif
    SLOT_FIELD position,8
%ifdef Q4_SLOT_SAMPLE
    SLOT_FIELD rng_state,8
%endif
    SLOT_FIELD s_ple_hist,8
    SLOT_FIELD ple_prev,8
    SLOT_FIELD dec_pool,8
    SLOT_FIELD dec_fwd_cnt,16
%ifdef SASS_SM120
    SLOT_FIELD dec_last_fwd_v3,256
    SLOT_FIELD dec_last_tot_v3,256
%endif
    SLOT_FIELD dec_long,3
.done:
    ret

slot_stride equ (slot_offset+63) & ~63
section .bss
alignb 64
slot_contexts: resb SLOT_MAX*slot_stride
section .text

slot_loop:
    cmp byte [is_qwen4],1
    jne usage_error
%ifndef Q4_SLOT_SAMPLE
    cmp dword [temperature],0
    jne usage_error
%endif
    cmp qword [ids_file],0
    jne usage_error
    cmp qword [gen_count],0
    je usage_error
%ifdef Q4_SLOT_ASYNC
    ; A closed pipe must return EPIPE so we can fence before teardown.
    mov eax,13
    mov edi,13
    mov esi,slot_ignore_pipe
    xor edx,edx
    mov r10d,8
    syscall
    test eax,eax
    js usage_error
%endif
.allocate:
    mov edi,[slot_current]
    inc edi
    cmp edi,[slot_count]
    jae .scheduler
    call slot_select
%ifndef SASS_SM120
    ; ctrl+0x3100 holds the shared prefill IDs. Profiling starts at +0x10000.
    mov eax,[slot_current]
    shl eax,8
    add rax,[ctrl]
    add rax,0x4000
    mov [state_va],rax
    mov edi,CHUNK*1024
    mov esi,2|16
    call alloc_checked
    mov [rope_va],rax
    mov edi,CHUNK*8192
    mov esi,2|16
    call alloc_checked
    mov [s_ple_emb],rax
%endif
    call allocate_history
    mov rdi,[hc_dim]
    imul rdi,36
    xor esi,esi
    call alloc_checked
    mov [s_ple_hist],rax
    mov edi,2<<20
    mov esi,2|8|16
    call alloc_checked
    mov [dec_pool],rax
%ifdef SASS_SM120
    mov rdi,rax
    mov esi,2<<20
    call qmd5_shadow_alloc
%endif
    call build_decode_graph
    jmp .allocate
.scheduler:
%ifdef Q4_BLOCKS
    ; Allocate before publishing readiness. BEGIN never calls the driver.
    mov edi,[max_seq]
    add edi,255
    shr edi,8
    imul edi,[slot_count]
    call kv_reserve_pool
%endif
    ; Set up the scheduler only after every slot owns its required GPU resources.
%ifdef Q4_BATCH_WIDE
    call wide_init
%endif
    mov edx,[max_seq]
    lea edi,[rdx+15]
    shr edi,4
    mov esi,[slot_count]
    imul edi,esi
    mov ecx,1                   ; history only; KV stays on device
    xor r8d,r8d
    call sb_create
    test rax,rax
    jz fail_gpu
    mov [slot_arena],rax
    jmp slot_done

slot_read:
    mov edi,slot_req
    mov esi,12
    call abi_read_exact
    test eax,eax
    jz success
    js usage_error
%ifdef Q4_SLOT_SAMPLE
    cmp dword [slot_req],4
    je slot_seeded_begin
%endif
    cmp dword [slot_req],1
    je slot_begin
    cmp dword [slot_req],5
    je slot_ready
    cmp dword [slot_req],6
    je slot_policy_begin
    cmp dword [slot_req+8],0
    jne slot_discard
    mov edi,[slot_req+4]
    cmp edi,[slot_count]
    jae slot_reject
    cmp dword [slot_req],2
    je slot_step
    cmp dword [slot_req],3
    jne slot_reject
    call slot_release
    jmp slot_done

; Consume the declared payload even for a busy or nonexistent slot. A
; truncated frame is fatal because the next command cannot be located.
slot_discard:
    mov ebx,[slot_req+8]
.drain:
    test ebx,ebx
    jz slot_reject
    mov esi,TEXT_CAP
    cmp ebx,esi
    cmovb esi,ebx
    sub ebx,esi
    mov edi,input_line
    call abi_read_exact
    cmp eax,1
    jne usage_error
    jmp .drain

slot_reject:
%ifdef Q4_HTTP
    cmp byte [slots_on],2
    je slot_http_reject
%endif
    mov dword [slot_out],-2
    mov eax,[slot_req+4]
    mov [slot_out+4],eax
    mov edi,slot_out
    mov esi,8
    call abi_write_exact
    test eax,eax
    js usage_error
    jmp slot_done

; ID stream only. Consume the fixed prefix first so a bad stop count
; drains just this frame. Never overwrite a busy slot's policy.
slot_policy_begin:
    cmp byte [slots_on],1
    jne slot_discard
    cmp dword [slot_req+8],8
    jbe slot_discard
    mov edi,slot_policy
    mov esi,8
    call abi_read_exact
    cmp eax,1
    jne usage_error
    sub dword [slot_req+8],8
    mov eax,[slot_policy]
    test eax,eax
    jz slot_discard
    cmp eax,SLOT_IDS
    ja slot_discard
    mov [slot_quota],rax
    cmp dword [slot_policy+4],8
    ja slot_discard
    jmp slot_begin.check

%ifdef Q4_SLOT_SAMPLE
slot_seeded_begin:
    cmp dword [temperature],0
    je slot_discard
    cmp dword [slot_req+8],4
    jbe slot_discard
    sub dword [slot_req+8],4
    mov edi,slot_begin_seed
    mov esi,4
    call abi_read_exact
    cmp eax,1
    jne usage_error
%endif
slot_begin:
%ifdef Q4_HTTP
    cmp byte [slots_on],2
    jne .length
    call slot_http_limit
    dec eax
    cmp eax,2048
    jae slot_discard
.length:
%endif
    mov rax,[gen_count]
    mov [slot_quota],rax
    mov dword [slot_policy+4],0
.check:
    mov edi,[slot_req+4]
    cmp edi,[slot_count]
    jae slot_discard
    bt [slot_live],edi
    jc slot_discard
    mov esi,[slot_policy+4]
    mov [slot_nstop+rdi*4],esi
    test esi,esi
    jz .prompt
    shl esi,2
    cmp esi,[slot_req+8]
    jae slot_discard
    sub [slot_req+8],esi
    shl edi,5
    add edi,slot_stops
    call abi_read_exact
    cmp eax,1
    jne usage_error
.prompt:
    mov esi,[slot_req+8]
    test esi,esi
    jz slot_reject
    cmp esi,TEXT_CAP-32
    ja slot_discard
    mov byte [input_line+rsi],0
    mov edi,input_line
    call abi_read_exact
    cmp eax,1
    jne usage_error
    mov edi,[slot_req+4]
    call slot_select
    call clear_state
    mov qword [prompt_text],input_line
%ifdef SERVE_REPLAY
    ; Each slot keeps its own immutable prompt IDs across steps and cancel.
    mov eax,[slot_current]
    mov ecx,[slot_req+8]
    cmp ecx,[slot_bytes_len+rax*4]
    jne .encode
    imul edi,eax,TEXT_CAP
    add edi,slot_bytes
    mov esi,input_line
    repe cmpsb
    jne .encode
    mov edx,[slot_prompt+rax*4]
    mov [processed],rdx
    mov r8d,1
    jmp .bounds
.encode:
%endif
    call build_turn
    mov rdx,[processed]
%ifdef SERVE_REPLAY
    xor r8d,r8d
.bounds:
%endif
    test rdx,rdx
    jz slot_reject
    cmp rdx,SLOT_IDS
    ja slot_reject
    mov rax,[slot_quota]
    mov rcx,rdx
    add rcx,rax
    jc slot_reject
    cmp rcx,[max_seq]
    ja slot_reject
%ifdef Q4_BLOCKS
    ; The last emitted token is never fed back. Reserve before publishing
    ; the live bit or replacing a replay entry, outside any queued chain.
    lea rdi,[rcx-1]
    push r8
%ifdef Q4_RADIX
%ifdef Q4_RADIX_CREDIT
    mov esi,text_ids
%ifdef SERVE_REPLAY
    test r8d,r8d
    jz .reserve
    imul esi,[slot_current],SLOT_IDS*4
    add esi,slot_ids
.reserve:
%endif
%endif
    call radix_admit
%else
    call kv_try_cover
%endif
    pop r8
    jc slot_reject
    mov rdx,[processed]
    mov rax,[slot_quota]
%endif
%ifdef Q4_BATCH_WIDE
    ; The dense plan has no per-slot sparse index. The final output
    ; is never fed back, so at most rcx-1 KV rows will be read.
    cmp byte [q4_has_indexer],0
    je .dense_ready
    cmp rcx,2052
    ja slot_reject
.dense_ready:
%endif
    mov edi,[slot_current]
    mov [slot_left+rdi*8],rax
    bts [slot_live],edi
%ifdef SERVE_REPLAY
    test r8d,r8d
    jnz .admit
    ; A rejected BEGIN must not evict the previous admitted prompt.
    mov ecx,[slot_req+8]
    mov [slot_bytes_len+rdi*4],ecx
    imul edi,edi,TEXT_CAP
    add edi,slot_bytes
    mov esi,input_line
    rep movsb
    mov edi,[slot_current]
%endif
    mov [slot_prompt+rdi*4],edx
    imul edi,SLOT_IDS*4
    add edi,slot_ids
    mov esi,text_ids
    mov ecx,edx
    rep movsd
%ifdef SERVE_REPLAY
.admit:
%endif
    mov rdi,[slot_arena]
    mov esi,[slot_current]
    mov edx,[processed]
    mov ecx,[slot_quota]
    dec ecx
    call sb_admit
    test rax,rax
    jnz usage_error
%ifdef Q4_SLOT_SAMPLE
    mov rax,[slot_default_seed]
    cmp dword [slot_req],4
    jne .seed
    mov eax,[slot_begin_seed]
    inc rax                         ; same u32 seed mapping as --seed
.seed:
    mov [rng_state],rax
    call init_sampling
%endif
    jmp slot_done

section .bss
slot_prefills: resd 1
slot_budget: resd 1
slot_decodes: resd 1
slot_largest: resd 1
%ifndef SASS_SM120
pair_hold: resb 1
alignb 8
slot_queued: resd 1
%ifdef Q4_SLOT_ASYNC
slot_inflight: resd 1
%endif
slot_roots: resq SLOT_MAX
slot_tails: resq SLOT_MAX
%endif
section .text
; A one-round grant leaves parked requests admitted, including their KV.
slot_ready:
    cmp dword [slot_req+4],0
    jne slot_discard
    cmp dword [slot_req+8],4
    jne slot_discard
    mov edi,slot_req+8
    mov esi,4
    call abi_read_exact
    cmp eax,1
    jne usage_error
    mov eax,[slot_req+8]
    mov ecx,[slot_count]
    shr eax,cl
    jnz slot_reject
    cmp dword [slot_req+8],0
    je slot_done
slot_step:
    mov dword [slot_prefills],0
    mov dword [slot_decodes],0
    mov dword [slot_largest],0
    mov rdi,[slot_arena]
%ifdef Q4_BUDGET
    ; Other ready prompts can move the cursor while this one is parked.
    mov ecx,[slot_owed]
    test ecx,ecx
    jz .plan
    dec ecx
    cmp dword [slot_req],5
    jne .restore_turn
    bt [slot_req+8],ecx
    jnc .plan
.restore_turn:
    mov [rdi+arena.cursor],ecx
.plan:
%endif
    mov esi,slot_rows
    mov edx,[slot_count]
    mov r8d,[prefill_limit]
    ; Plan every decode. Enforce a separate, shared prefill budget below
    ; so even decoders behind a long prompt run on every STEP.
    mov eax,r8d
    cmp edx,2
    jne .budget
    add eax,r8d
.budget:
    mov [slot_budget],eax
    mov ecx,-1
    call sb_plan
    cmp rax,SLOT_MAX
    ja usage_error
    cmp dword [slot_req],5
    jne .all
    ; Compact before budgeting or inspecting the next row for a link.
    mov r8d,[slot_req+8]
    mov esi,slot_rows
    mov edi,esi
    mov edx,eax
    xor eax,eax
.filter:
    test edx,edx
    jz .all
    dec edx
    mov ecx,[rsi+work.slot]
    bt r8d,ecx
    jnc .park
    mov ecx,work_size/8
    rep movsq
    inc eax
    jmp .filter
.park:
    add esi,work_size
    jmp .filter
.all:
%ifdef Q4_ADAPTIVE
    ; Scale the shared prefill budget by the fraction of slots not
    ; decoding. Always admit the first whole chunk, even at saturation.
    cmp eax,2
    jb .planned
    mov ecx,eax
    mov esi,slot_rows
    xor edi,edi
    mov r8d,[slot_count]
.count:
    cmp dword [rsi+work.kind],SB_DECODE
    jne .prompt
    dec r8d
    jmp .advance
.prompt:
    test edi,edi
    cmovz edi,[rsi+work.count]
.advance:
    add esi,work_size
    dec ecx
    jnz .count
    test edi,edi
    jz .planned
    cmp r8d,[slot_count]
    je .planned
    mov ecx,eax
    mov eax,[prefill_limit]
    imul eax,r8d
    xor edx,edx
    div dword [slot_count]
    cmp eax,edi
    cmovb eax,edi
    mov [slot_budget],eax
    mov eax,ecx
.planned:
%endif
%ifdef Q4_BUDGET
    ; Zero budget lets all decodes run and parks the cursor on the
    ; first prefill. Keep its turn until it runs or is cancelled.
    cmp dword [slot_owed],0
    jne .normal
    cmp eax,2
    jb .normal
    mov ecx,eax
    mov esi,slot_rows
    xor edi,edi
    xor edx,edx
.scan:
    cmp dword [rsi+work.kind],SB_DECODE
    je .decoder
    test edi,edi
    cmovz edi,esi
    jmp .next_row
.decoder:
    mov edx,1
.next_row:
    add esi,work_size
    dec ecx
    jnz .scan
    test edx,edx
    jz .normal
    test edi,edi
    jz .normal
    mov edx,[rdi+work.slot]
    mov ecx,[rdi+work.pos]
    add ecx,[rdi+work.count]
    cmp ecx,[slot_prompt+rdx*4]
    jae .normal
    inc edx
    mov [slot_owed],edx
    mov dword [slot_budget],0
.normal:
%endif
%ifdef Q4_DECODE_FIRST
    ; Leave leading prompts and the first decode run in place. Only
    ; prompts between decodes can split a chain.
    mov r8d,eax
    mov esi,slot_rows
.leading:
    cmp r8d,3
    jb .ordered
    cmp dword [rsi+work.kind],SB_DECODE
    je .chain
    add esi,work_size
    dec r8d
    jmp .leading
.chain:
    add esi,work_size
    dec r8d
    cmp r8d,2
    jb .ordered
    cmp dword [rsi+work.kind],SB_DECODE
    je .chain
    ; Compact remaining decodes. Keep prompt order for budget rotation.
    mov edi,esi
    mov edx,slot_prompts
.partition:
    mov ecx,work_size
    cmp dword [rsi+work.kind],SB_DECODE
    je .ready
    xchg edi,edx
    rep movsb
    xchg edi,edx
    jmp .partition_next
.ready:
    rep movsb
.partition_next:
    dec r8d
    jnz .partition
    mov esi,slot_prompts
    mov ecx,edx
    sub ecx,esi
    rep movsb
.ordered:
%endif
    imul rax,work_size
    add rax,slot_rows
    mov [slot_end],rax
    mov qword [slot_cursor],slot_rows
.row:
    mov rax,[slot_cursor]
    cmp rax,[slot_end]
    jae slot_step_done
    mov edi,[rax+work.slot]
    cmp dword [rax+work.kind],SB_PREFILL
    jne .select
    ; Keep whole chunks for parity with solo prefill. Resume at the first
    ; deferred slot next time, even when short prompts keep arriving.
    mov ecx,[slot_budget]
    test ecx,ecx
    js .next
    sub ecx,[rax+work.count]
    mov [slot_budget],ecx
    jnc .select
    mov rdx,[slot_arena]
    mov [rdx+arena.cursor],edi
    jmp .next
.select:
    call slot_select
    mov edi,[slot_current]
    mov rax,[slot_cursor]
    cmp dword [rax+work.kind],SB_PREFILL
    je .prefill
%ifndef SASS_SM120
    mov byte [pair_hold],0
%ifdef Q4_SLOT_SAMPLE
    ; A linked peer would overwrite the shared logits before the host draw.
    cmp dword [temperature],0
    jne .decode
%endif
    lea rcx,[rax+work_size]
    cmp rcx,[slot_end]
    jae .decode
    cmp dword [rcx+work.kind],SB_DECODE
    jne .decode
%ifdef Q4_BATCH_HEAD
    cmp qword [batch_cut],0
    je .hold
    cmp qword [batch_head_pool],0
    jne .hold
    call bake_batch_head
.hold:
%endif
    mov byte [pair_hold],1
.decode:
%endif
    mov edi,[slot_current]
    mov edi,[slot_token+rdi*4]
    call decode_step_and_head
%ifndef SASS_SM120
    cmp byte [pair_hold],0
    jne .next
    push qword [slot_cursor]
.record:
%endif
    mov edi,[slot_current]
    lea rdx,[slot_token+rdi*4]
    mov [slot_idptr],rdx
    push rax
    call slot_complete
    inc dword [slot_decodes]
    pop rax
    call slot_emit
%ifndef SASS_SM120
    cmp dword [slot_queued],0
    je .recorded
    dec dword [slot_queued]
    sub qword [slot_cursor],work_size
    mov rax,[slot_cursor]
    mov edi,[rax+work.slot]
    call slot_select
%ifdef Q4_SLOT_ASYNC
    call slot_wait_row
%endif
    mov rax,[state_va]
    mov eax,[rax+12]
    jmp .record
.recorded:
    pop qword [slot_cursor]
%endif
.next:
    add qword [slot_cursor],work_size
    jmp .row
.prefill:
    mov esi,edi
    imul esi,SLOT_IDS*4
    mov ecx,[rax+work.pos]
    lea rsi,[rsi+rcx*4+slot_ids]
    mov [slot_idptr],rsi
    mov edx,[rax+work.count]
%ifdef Q4_RADIX
    call radix_prefill
%else
    call forward
%endif
    call slot_complete
    inc dword [slot_prefills]
    mov edi,[slot_current]
%ifdef Q4_BUDGET
    lea ecx,[rdi+1]
    cmp [slot_owed],ecx
    jne .not_owed
    mov dword [slot_owed],0
.not_owed:
%endif
    mov rax,[position]
    cmp eax,[slot_prompt+rdi*4]
    jb .next
    call greedy_head
    call slot_emit
    jmp .next

slot_complete:
    mov rdi,[slot_arena]
    mov rsi,[slot_cursor]
    mov rdx,[slot_idptr]
    xor ecx,ecx
    call sb_complete
    test rax,rax
    jnz usage_error
    ret

%ifdef Q4_SLOT_SAMPLE
slot_sample:
    cmp dword [repeat_penalty],0x3f800000
    je sample_logits
    ; sb_complete committed this row, including the last input to decode.
    push rbx
    mov ebx,[position]
    sub ebx,64
    jnc .history
    xor ebx,ebx
.history:
    mov rdi,[slot_arena]
    mov esi,[slot_current]
    mov edx,ebx
    call sb_token
    test rax,rax
    js usage_error
    mov [sample_history+rbx*4],eax
    inc ebx
    cmp ebx,[position]
    jb .history
    pop rbx
    jmp sample_logits
%endif

slot_emit:
%ifdef Q4_SLOT_SAMPLE
    cmp dword [temperature],0
    je .ready
    call slot_sample
.ready:
%endif
    mov edi,[slot_current]
    cmp eax,[tok_end]
    je .retire
    mov ecx,[slot_nstop+rdi*4]
    test ecx,ecx
    jz .send
    mov edx,edi
    shl edx,5
    add edx,slot_stops
.stop:
    dec ecx
    cmp eax,[rdx+rcx*4]
    je .retire
    test ecx,ecx
    jnz .stop
.send:
    mov [slot_token+rdi*4],eax
%ifdef Q4_HTTP
    cmp byte [slots_on],2
    jne .id
    call slot_http_token
    jmp .sent
.id:
%endif
    mov [slot_out],edi
    mov [slot_out+4],eax
    mov edi,slot_out
    mov esi,8
    call abi_write_exact
    test eax,eax
    js usage_error
%ifdef Q4_HTTP
.sent:
%endif
    mov edi,[slot_current]
    dec qword [slot_left+rdi*8]
    jz .retire
    ret
.retire:
slot_release:
%ifdef Q4_BUDGET
    lea eax,[rdi+1]
    cmp [slot_owed],eax
    jne .release
    mov dword [slot_owed],0
.release:
%endif
%ifdef Q4_BLOCKS
    push rdi
    call kv_release
    pop rdi
%endif
    btr [slot_live],edi
    mov esi,edi
    mov rdi,[slot_arena]
    call sb_release
    test rax,rax
    jnz usage_error
    ret

slot_done:
    mov dword [slot_out],-1
    mov eax,[slot_live]
%ifdef Q4_HTTP
    cmp byte [slots_on],2
    je slot_http_done
%endif
    mov [slot_out+4],eax
    mov edi,slot_out
    mov esi,8
    call abi_write_exact
    test eax,eax
    js usage_error
    jmp slot_read

%ifndef SASS_SM120
%ifdef Q4_BATCH_HEAD
%include "host_batch_head.inc"
%endif
; RDI = tail of the current private graph.
slot_queue_decode:
    mov ecx,[slot_queued]
    mov rax,[dec_pool]
    mov [slot_roots+rcx*8],rax
    mov [slot_tails+rcx*8],rdi
%ifdef Q4_BATCH_WIDE
    mov eax,[slot_current]
    mov [wide_ids+rcx*4],eax
    mov rax,[state_va]
    mov [wide_states+rcx*8],rax
%endif
    cmp byte [pair_hold],0
    je .submit
    inc dword [slot_queued]
    ret
.submit:
%ifdef Q4_SLOT_ASYNC
    ; The wire order is last row first. Keep each argmax's SYSMEMBAR
    ; release enabled, with increasing payloads on the shared semaphore.
    mov rdi,[slot_roots+rcx*8]
    mov rsi,[sequence]
%ifdef Q4_RADIX
    ; Tail copies can complete on this semaphore between staged rows.
    ; Only the last reservation is newer than every copy. Use it for
    ; the first release and reserve the rest of the chain after it.
    add [sequence],rcx
%else
    sub rsi,rcx
%endif
.link:
    mov rdx,[slot_tails+rcx*8]
    mov rax,[slot_roots+rcx*8-8]
    shr rax,8
    mov [rdx+104],rsi
    mov [rdx+QMD_DEP0_PTR_OFF],eax
    or dword [rdx+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
    inc rsi
    dec ecx
    jnz .link
    mov rdx,[slot_tails]
    mov [rdx+104],rsi
    sfence
    mov byte [dec_inv_all],1
    call submit_decode
    mov ecx,[slot_queued]
    mov [slot_inflight],ecx
    call slot_wait_row
%else
%ifdef Q4_BATCH_WIDE
    cmp ecx,2                      ; queued peers, excluding this last row
    jb .chain
    cmp byte [body_enabled],0
    je .chain
    call submit_wide
    jnc .completed
    mov ecx,[slot_queued]
.chain:
%endif
    mov rdi,[slot_roots]
%ifdef Q4_BATCH_HEAD
    cmp qword [batch_head_pool],0
    je .link
    call submit_batch_head
    jmp .completed
%endif
.link:
    mov rdx,[slot_tails+rcx*8-8]
    mov rax,[slot_roots+rcx*8]
    shr rax,8
    mov dword [rdx+100],0
    mov [rdx+QMD_DEP0_PTR_OFF],eax
    or dword [rdx+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
    dec ecx
    jnz .link
    sfence
    mov byte [dec_inv_all],1
    call submit_decode_and_wait
    mov rax,[ctrl]
    add rax,0x2000
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov ecx,[slot_queued]
.restore:
    mov rdx,[slot_tails+rcx*8-8]
    and dword [rdx+QMD_DEP0_CTRL_OFF],~QMD_DEP0_LINK
    mov [rdx+100],eax
    dec ecx
    jnz .restore
.completed:
    mov byte [dec_inv_all],1
    sfence
%endif
    mov eax,[slot_queued]
    inc eax
    cmp eax,[slot_largest]
    jbe .done
    mov [slot_largest],eax
.done:
    ret
%ifdef Q4_SLOT_ASYNC
slot_wait_row:
    mov ecx,[slot_queued]
    test ecx,ecx
    jz slot_drain
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    sub rsi,rcx
    jmp gpu_wait_u64

slot_drain:
    cmp dword [slot_inflight],0
    je .done
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call gpu_wait_u64
    mov ecx,[slot_inflight]
.restore:
    mov rdx,[slot_tails+rcx*8]
    and dword [rdx+QMD_DEP0_CTRL_OFF],~QMD_DEP0_LINK
    dec ecx
    jnz .restore
    sfence
    mov byte [dec_inv_all],1
    mov dword [slot_inflight],0
.done:
    ret
%endif
%endif

section .data
slot_message: db 'Q4_SLOTS completed slots='
.trace_count: db '00 prefill='
.trace_prefill: db '00 decode='
.trace_decode: db '00 chain='
.trace_chain: db '00',10
.length equ $-slot_message
section .text
slot_step_done:
    cmp byte [slot_trace],0
    je slot_done
%macro SLOT_DIGITS 2
    mov eax,[%1]
    mov cl,10
    div cl
    add ax,0x3030
    mov [slot_message.%2],ax
%endmacro
    SLOT_DIGITS slot_count,trace_count
    SLOT_DIGITS slot_prefills,trace_prefill
    SLOT_DIGITS slot_decodes,trace_decode
    SLOT_DIGITS slot_largest,trace_chain
    mov edi,2
    mov esi,slot_message
    mov edx,slot_message.length
    call sys_write_all
    jmp slot_done
