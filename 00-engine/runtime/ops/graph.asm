; ============================================================================
; runtime/ops/graph.asm - the op runtime's recorder (ops.inc): op calls in,
; launches out, through the kernel pack's table and the backend's encoder.
;
; Each op call becomes the launch(es) of one pack row: the first row of the
; op whose weight type, weight layout, mode, B class, family, condition and
; predicate match. Activation formats are settled here, not in the program:
; a producer of an op the pack lists in pack_hold_ops (a norm that can also
; write Q8_1, a batched SwiGLU that can write the GEMM's int8 form, ...) is
; held until its consumer is recorded and then emitted in the row that
; writes the form the consumer's row reads; when no row writes it, a
; conversion row (OP_QUANT) is inserted. Shared scratch forms belong to one
; activation at a time. An op that a pack row fuses with the next op
; (PE_FUSE) is held until the next call, and the calls after it while a
; row could still take them (up to four more of one op: the qwen35
; engine's Q8_0 projections of one input in one launch): the longest
; run a fused row matches runs as one launch, the first call alone when
; none does, and the calls left over are recorded again.
;
; Nothing here is NVIDIA's: launch slots, launch descriptors, chains and
; submits are the encoder's (encoders/qmd3.asm: enc_*).
; ============================================================================
bits 64
default rel

%include "ops.inc"

%define MAX_ACTS        96
%define CBUF_BYTES      768
%define MAX_FOL         4               ; followers a fused row takes at most (PE_FUSE)

; act record
%define AC_VA           0
%define AC_F32          8               ; u32 1: f32 values valid
%define AC_PEND         12              ; u32 1: a held producer (AC_OPA)
%define AC_OPA          16
%define AC_SIZE         (16 + OPA_SIZE)

extern pack_table, pack_table_end, pack_hold_ops
extern enc_maybe_split, enc_init, enc_upload_code, enc_begin, enc_slot, enc_end, enc_run, enc_flush
extern enc_reset, ops_qmd, enc_row_cfg, enc_row_pf

global ops_init, ops_upload_code, ops_act, ops_act_va, ops_begin, ops_record, ops_end
global ops_run, ops_flush, ops_ctx, ops_mode, ops_many, ops_err, ops_reset_acts, ops_reset
global ops_act_set, ops_acts_keep, ops_settle, ops_share_q81

section .text

; ops_init(rsi = staging VA) -> rax 0 | -1
ops_init:
    mov dword [rel g_nacts],0
    mov dword [rel ops_ctx+OC_MAX_CHUNK],MAX_CHUNK
    jmp enc_init

ops_upload_code:
    jmp enc_upload_code

; ops_reset(): the persistent graphs are recorded again
ops_reset:
    jmp enc_reset

; ops_reset_acts(): no activation handles (a program's are made again)
ops_reset_acts:
    mov dword [rel g_nacts],0
    ret

; ops_act(rdi = f32 VA) -> eax = handle (f32 valid)
ops_act:
    mov eax,[rel g_nacts]
    cmp eax,MAX_ACTS
    jae .full
    inc dword [rel g_nacts]
    imul rcx,rax,AC_SIZE
    lea rdx,[rel g_acts]
    add rdx,rcx
    mov [rdx+AC_VA],rdi
    mov dword [rdx+AC_F32],1
    mov dword [rdx+AC_PEND],0
    ret
.full:
    mov dword [rel ops_err],1
    xor eax,eax
    ret

; ops_act_set(edi = handle, rsi = f32 VA): the handle's buffer from now on
ops_act_set:
    cmp edi,[rel g_nacts]
    jae .r
    mov eax,edi
    imul rax,rax,AC_SIZE
    lea rcx,[rel g_acts]
    mov [rcx+rax+AC_VA],rsi
.r: ret

; ops_acts_keep(edi = count): the handles from count on are gone
ops_acts_keep:
    cmp edi,[rel g_nacts]
    jae .r
    mov [rel g_nacts],edi
.r: ret

; ops_act_va(edi = handle) -> rax = f32 VA (NO_ACT: 0)
ops_act_va:
    xor eax,eax
    cmp edi,[rel g_nacts]
    jae .r
    mov eax,edi
    imul rax,rax,AC_SIZE
    lea rcx,[rel g_acts]
    mov rax,[rcx+rax+AC_VA]
.r: ret

; ops_begin(rdi = graph record, esi = GK_*, edx = 1 dynamic | 0 persistent)
; with OC_B / OC_START already set for the graph
ops_begin:
    mov dword [rel g_pending],0
    mov dword [rel g_own_q81],-1
    mov dword [rel g_own_f16p],-1
    mov dword [rel g_own_q8b],-1
    mov dword [rel g_own_q8s],-1
    ; nothing held, every activation's f32 form valid
    xor ecx,ecx
.l: cmp ecx,[rel g_nacts]
    jae .e
    imul rax,rcx,AC_SIZE
    lea r8,[rel g_acts]
    mov dword [r8+rax+AC_PEND],0
    mov dword [r8+rax+AC_F32],1
    inc ecx
    jmp .l
.e: jmp enc_begin

; ---------------------------------------------------------------------------
; ops_record(rdi = OPA) -> rax 0 | -1 (no pack row, or out of slots: ops_err)
; ---------------------------------------------------------------------------
ops_record:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov eax,[r12+OPA_ROWS]
    mov [rel ops_ctx+OC_B],eax
    ; a held producer that reads what this op writes goes out first
    mov rdi,r12
    call flush_readers
    test rax,rax
    jnz .fail
    ; calls held for fusion: this one joins them while a row could take it
    ; (and the run is out once no row could take more), or they go first
.pend:
    cmp dword [rel g_pending],0
    je .nopend
    mov rdi,r12
    mov esi,[rel g_pending]             ; it would be follower g_pending
    call chain_fits
    test eax,eax
    jz .resolve
    mov eax,[rel g_pending]
    imul eax,eax,OPA_SIZE
    lea rdi,[rel g_fopa]
    add rdi,rax
    mov rsi,r12
    mov ecx,OPA_SIZE
    rep movsb
    inc dword [rel g_pending]
    mov rdi,r12
    mov esi,[rel g_pending]             ; a further follower?
    call chain_fits
    test eax,eax
    jnz .held
    call chain_resolve
    jmp .ret
.held:
    xor eax,eax
    jmp .ret
.resolve:
    call chain_resolve
    test rax,rax
    jnz .fail
    mov eax,[r12+OPA_ROWS]
    mov [rel ops_ctx+OC_B],eax
    jmp .pend                           ; the run's leftovers may hold again
.nopend:
    ; an op the pack may fuse with the next: held
    mov rdi,r12
    call fusable
    test eax,eax
    jz .one
    lea rdi,[rel g_fopa]
    mov rsi,r12
    mov ecx,OPA_SIZE
    rep movsb
    mov dword [rel g_pending],1
    xor eax,eax
    jmp .ret
.one:
    mov rdi,r12
    call record_one
    jmp .ret
.fail:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; record_one(rdi = OPA) -> rax 0 | -1: held (a producer the pack may write
; in several forms) or emitted in its row with its inputs ready
record_one:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov eax,[r12+OPA_OP]
    mov ecx,eax
    mov eax,1
    shl eax,cl
    test [rel pack_hold_ops],eax
    jnz .hold
    mov rdi,r12
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call select
    test rax,rax
    jz .nosel
    mov r13,rax
    mov rdi,r12
    mov rsi,r13
    call ready_inputs
    test rax,rax
    jnz .fail
    mov rdi,r13
    mov rsi,r12
    xor edx,edx
    call emit
    jmp .ret
.hold:
    mov rdi,r12
    call ready_side_inputs              ; its own inputs as they are now
    test rax,rax
    jnz .fail
    mov edi,[r12+OPA_OUT]
    call act_ptr
    test rax,rax
    jz .nosel
    mov rbx,rax
    cmp dword [rbx+AC_PEND],0
    je .h_ok
    mov edi,[r12+OPA_OUT]               ; a held producer nobody read
    call flush_pending
    test rax,rax
    jnz .fail
.h_ok:
    ; its IN in the form its default row reads, now (not when emitted)
    mov rdi,r12
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call select
    test rax,rax
    jz .nosel
    mov rdi,r12
    mov rsi,rax
    call ready_inputs
    test rax,rax
    jnz .fail
    lea rdi,[rbx+AC_OPA]
    mov rsi,r12
    mov ecx,OPA_SIZE
    rep movsb
    mov dword [rbx+AC_PEND],1
    mov dword [rbx+AC_F32],0
    mov edi,[r12+OPA_OUT]
    call disown
    xor eax,eax
    jmp .ret
.nosel:
    mov eax,[r12+OPA_OP]
    shl eax,8
    or eax,2
    mov [rel ops_err],eax
.fail:
    mov rax,-1
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; chain_fits(rdi = a call, esi = n) -> eax 1 when a fused row of the first
; held call's op takes the call's op as its followers, n of them at least
chain_fits:
    push rbx
    push r12
    push r13
    push qword [rel ops_ctx+OC_B]
    mov r12,rdi
    mov r13d,esi
    mov eax,[rel g_fopa+OPA_ROWS]       ; the first call's rows pick its rows
    mov [rel ops_ctx+OC_B],eax
    lea rbx,[rel pack_table]
.l: lea rax,[rel pack_table_end]
    cmp rbx,rax
    jae .no
    mov eax,[rel g_fopa+OPA_OP]
    cmp [rbx+PE_OP],eax
    jne .n
    mov eax,[rbx+PE_FUSE]
    test eax,eax
    jz .n
    movzx ecx,al
    cmp ecx,[r12+OPA_OP]
    jne .n
    shr eax,8
    and eax,3
    inc eax                             ; followers the row takes
    cmp eax,r13d
    jb .n
    lea rdi,[rel g_fopa]
    mov rsi,rbx
    call row_base_match
    test eax,eax
    jnz .r
.n: add rbx,PE_SIZE
    jmp .l
.no:
    xor eax,eax
.r: pop qword [rel ops_ctx+OC_B]
    pop r13
    pop r12
    pop rbx
    ret

; chain_resolve() -> rax 0 | -1: the held calls out: the first with the
; longest run of its followers a fused row matches, or alone; the calls
; after that run recorded again (they may start a run of their own)
chain_resolve:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,MAX_FOL * OPA_SIZE + 8
    mov r12d,[rel g_pending]
    dec r12d                            ; followers
    mov dword [rel g_pending],0
    mov eax,[rel g_fopa+OPA_ROWS]
    mov [rel ops_ctx+OC_B],eax
    mov r13d,r12d                       ; the run tried: k followers
.try:
    test r13d,r13d
    jz .alone
    lea rdi,[rel g_fopa]
    xor esi,esi
    mov edx,[rel g_fopa+OPA_SIZE+OPA_OP]
    lea eax,[r13-1]
    shl eax,8
    or edx,eax
    lea rcx,[rel g_fopa+OPA_SIZE]
    call select
    test rax,rax
    jnz .fused
    dec r13d
    jmp .try
.fused:
    mov rbx,rax
    lea rdi,[rel g_fopa]
    mov rsi,rbx
    call ready_inputs
    test rax,rax
    jnz .r
    mov [rel g_nfol],r13d
    mov rdi,rbx
    lea rsi,[rel g_fopa]
    lea rdx,[rel g_fopa+OPA_SIZE]
    call emit
    test rax,rax
    jnz .r
    jmp .rest
.alone:
    lea rdi,[rel g_fopa]
    call record_one
    test rax,rax
    jnz .r
.rest:
    ; followers k+1 .. n, recorded again from a copy
    sub r12d,r13d
    jz .ok
    mov r14d,r12d
    lea esi,[r13+1]
    imul esi,esi,OPA_SIZE
    lea rax,[rel g_fopa]
    add rsi,rax
    mov rdi,rsp
    imul ecx,r12d,OPA_SIZE
    rep movsb
    xor ebx,ebx
.again:
    cmp ebx,r14d
    jae .ok
    imul edi,ebx,OPA_SIZE
    add rdi,rsp
    call ops_record
    test rax,rax
    jnz .r
    inc ebx
    jmp .again
.ok:
    xor eax,eax
.r: add rsp,MAX_FOL * OPA_SIZE + 8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; fusable(rdi = OPA) -> eax 1 when a row of its op fuses with a next op
fusable:
    push rbx
    push r12
    mov r12,rdi
    lea rbx,[rel pack_table]
.l: lea rax,[rel pack_table_end]
    cmp rbx,rax
    jae .no
    mov eax,[r12+OPA_OP]
    cmp [rbx+PE_OP],eax
    jne .n
    cmp dword [rbx+PE_FUSE],0
    je .n
    mov rdi,r12
    mov rsi,rbx
    call row_base_match
    test eax,eax
    jnz .r
.n: add rbx,PE_SIZE
    jmp .l
.no:
    xor eax,eax
.r: pop r12
    pop rbx
    ret

; flush_readers(rdi = OPA): held producers that read an activation this op
; writes are emitted first (in their default form)
flush_readers:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    xor r13d,r13d
.l: cmp r13d,[rel g_nacts]
    jae .ok
    imul rbx,r13,AC_SIZE
    lea rax,[rel g_acts]
    add rbx,rax
    cmp dword [rbx+AC_PEND],0
    je .n
    ; does the held producer read any output of this op?
    xor r14d,r14d
.s: cmp r14d,OPA_NACT
    jae .n
    mov rdi,r12
    mov esi,r14d
    call slot_is_out
    test eax,eax
    jz .s_n
    mov rdi,r12
    mov esi,r14d
    call act_slot
    cmp eax,NO_ACT
    je .s_n
    mov ecx,eax
    lea rdi,[rbx+AC_OPA]
    call opa_reads
    test eax,eax
    jz .s_n
    mov edi,r13d
    call flush_pending
    test rax,rax
    jnz .r
    jmp .n
.s_n:
    inc r14d
    jmp .s
.n: inc r13d
    jmp .l
.ok:
    xor eax,eax
.r: pop r14
    pop r13
    pop r12
    pop rbx
    ret

; act_slot(rdi = OPA, esi = slot 0..7) -> eax = handle
act_slot:
    cmp esi,3
    jae .x
    mov eax,[rdi+OPA_IN+rsi*4]
    ret
.x: mov eax,[rdi+OPA_A3+rsi*4-12]
    ret

; slot_is_out(rdi = OPA, esi = slot) -> eax 1 when the op writes it
slot_is_out:
    mov eax,[rdi+OPA_OP]
    cmp eax,OP_COUNT
    jae .no
    lea rcx,[rel out_slots]
    movzx eax,byte [rcx+rax]
    bt eax,esi
    setc al
    movzx eax,al
    ret
.no:
    xor eax,eax
    ret

; opa_reads(rdi = OPA, ecx = handle) -> eax 1 when a non-output slot holds it
opa_reads:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,ecx
    xor ebx,ebx
.l: cmp ebx,OPA_NACT
    jae .no
    mov rdi,r12
    mov esi,ebx
    call slot_is_out
    test eax,eax
    jnz .n
    mov rdi,r12
    mov esi,ebx
    call act_slot
    cmp eax,r13d
    je .yes
.n: inc ebx
    jmp .l
.yes:
    mov eax,1
    jmp .r
.no:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

; ready_inputs(rdi = OPA, rsi = row) -> rax 0 | -1: IN in the form the row
; reads; every other input slot f32 (held producers emitted)
ready_inputs:
    push rbx
    push r12
    mov r12,rdi
    mov rbx,rsi
    call ready_side_inputs
    test rax,rax
    jnz .r
    mov edx,[rbx+PE_IN_FMT]
    test edx,edx
    jz .ok
    mov edi,[r12+OPA_IN]
    cmp edi,NO_ACT
    je .ok
    mov [rel g_rd_opa],r12              ; (a conversion's writer sees its reader)
    mov [rel g_rd_row],rbx
    mov esi,edx
    mov edx,[r12+OPA_K]
    call ensure_fmt
    jmp .r
.ok:
    xor eax,eax
.r: pop r12
    pop rbx
    ret

; ready_side_inputs(rdi = OPA) -> rax 0 | -1: input slots other than IN
; f32 (a held producer there is emitted in its default form)
ready_side_inputs:
    push rbx
    push r12
    mov r12,rdi
    mov ebx,1
.l: cmp ebx,OPA_NACT
    jae .ok
    mov rdi,r12
    mov esi,ebx
    call slot_is_out
    test eax,eax
    jnz .n
    mov rdi,r12
    mov esi,ebx
    call act_slot
    cmp eax,NO_ACT
    je .n
    mov edi,eax
    call flush_pending
    test rax,rax
    jnz .r
.n: inc ebx
    jmp .l
.ok:
    xor eax,eax
.r: pop r12
    pop rbx
    ret

; act_ptr(edi = handle) -> rax = record or 0
act_ptr:
    xor eax,eax
    cmp edi,[rel g_nacts]
    jae .r
    mov eax,edi
    imul rax,rax,AC_SIZE
    lea rcx,[rel g_acts]
    add rax,rcx
.r: ret

; disown(edi = handle): its scratch forms are stale
disown:
    cmp [rel g_own_q81],edi
    jne .a
    mov dword [rel g_own_q81],-1
.a: cmp [rel g_own_f16p],edi
    jne .b
    mov dword [rel g_own_f16p],-1
.b: cmp [rel g_own_q8b],edi
    jne .c
    mov dword [rel g_own_q8b],-1
.c: cmp [rel g_own_q8s],edi
    jne .d
    mov dword [rel g_own_q8s],-1
.d: ret

; has_fmt(edi = handle, esi = FMT_*) -> eax 1 | 0
has_fmt:
    cmp esi,FMT_F32
    jne .q81
    call act_ptr
    test rax,rax
    jz .r
    mov eax,[rax+AC_F32]
.r: ret
.q81:
    xor eax,eax
    cmp esi,FMT_Q8_1
    jne .f16
    cmp [rel g_own_q81],edi
    sete al
    ret
.f16:
    cmp esi,FMT_F16P
    jne .q8
    cmp [rel g_own_f16p],edi
    sete al
    ret
.q8:
    cmp esi,FMT_Q8
    jne .q8s
    cmp [rel g_own_q8b],edi
    sete al
    ret
.q8s:
    cmp esi,FMT_Q8S
    jne .no
    cmp [rel g_own_q8s],edi
    jne .no
    cmp [rel g_own_q8b],edi
    sete al
.no:
    ret

; ---------------------------------------------------------------------------
; ensure_fmt(edi = handle, esi = FMT_*, edx = row length) -> rax 0 | -1
; A held producer is emitted in the row that writes the form (or the form a
; conversion reads); otherwise a conversion row is inserted.
; ---------------------------------------------------------------------------
ensure_fmt:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,OPA_SIZE
    mov r12d,edi
    mov r13d,esi
    mov r15d,edx
    mov edi,r12d
    call act_ptr
    test rax,rax
    jz .err
    mov rbx,rax
    cmp dword [rbx+AC_PEND],0
    je .have
    ; held producer: a row of it that writes the form?
    lea rdi,[rbx+AC_OPA]
    mov esi,r13d
    xor edx,edx
    xor ecx,ecx
    call select
    test rax,rax
    jz .via_conv
    mov dword [rbx+AC_PEND],0
    mov rdi,rax
    lea rsi,[rbx+AC_OPA]
    xor edx,edx
    call emit
    jmp .ret
.via_conv:
    call conv_row                       ; rax = OP_QUANT row writing r13d
    test rax,rax
    jz .err
    mov r14,rax
    mov edi,r12d
    mov esi,[r14+PE_IN_FMT]
    mov edx,r15d
    call ensure_fmt
    test rax,rax
    jnz .ret
    jmp .conv
.have:
    mov edi,r12d
    mov esi,r13d
    call has_fmt
    test eax,eax
    jnz .ok
    call conv_row
    test rax,rax
    jz .err
    mov r14,rax
    mov edi,r12d
    mov esi,[r14+PE_IN_FMT]
    mov edx,r15d
    call ensure_fmt
    test rax,rax
    jnz .ret
.conv:
    mov rdi,rsp                         ; the conversion's call
    xor eax,eax
    mov ecx,OPA_SIZE
    rep stosb
    mov dword [rsp+OPA_OP],OP_QUANT
    mov dword [rsp+OPA_WT],WT_NONE
    mov [rsp+OPA_IN],r12d
    mov [rsp+OPA_OUT],r12d
    mov dword [rsp+OPA_IN2],NO_ACT
    mov dword [rsp+OPA_A3],NO_ACT
    mov dword [rsp+OPA_A3+4],NO_ACT
    mov dword [rsp+OPA_A3+8],NO_ACT
    mov dword [rsp+OPA_A3+12],NO_ACT
    mov dword [rsp+OPA_A3+16],NO_ACT
    mov [rsp+OPA_M],r15d
    mov [rsp+OPA_K],r15d
    mov eax,[rel ops_ctx+OC_B]
    mov [rsp+OPA_ROWS],eax
    mov rax,[rel g_rd_opa]
    mov [rsp+QTA_READER],rax
    mov rax,[rel g_rd_row]
    mov [rsp+QTA_READER+8],rax
    mov rdi,r14
    mov rsi,rsp
    xor edx,edx
    call emit
    jmp .ret
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov eax,r13d
    shl eax,8
    or eax,3
    mov [rel ops_err],eax
    mov rax,-1
.ret:
    add rsp,OPA_SIZE
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; conv_row(r13d = form wanted) -> rax = the first OP_QUANT row writing it
; for this graph's B and family
conv_row:
    push rbx
    lea rbx,[rel pack_table]
.l: lea rcx,[rel pack_table_end]
    cmp rbx,rcx
    jae .none
    cmp dword [rbx+PE_OP],OP_QUANT
    jne .n
    test [rbx+PE_OUT_FMT],r13d
    jz .n
    mov ecx,[rel ops_mode]
    test [rbx+PE_MODE],ecx
    jz .n
    call bclass_fam_ok
    test eax,eax
    jz .n
    mov rax,rbx
    pop rbx
    ret
.n: add rbx,PE_SIZE
    jmp .l
.none:
    xor eax,eax
    pop rbx
    ret

; bclass_fam_ok(rbx = row) -> eax 1 when its B class and family fit
bclass_fam_ok:
    mov ecx,PB_MANY
    cmp dword [rel ops_many],0          ; a one-row chunk recorded as a batch
    jne .b
    cmp dword [rel ops_ctx+OC_B],1
    ja .b
    mov ecx,PB_ONE
.b: test [rbx+PE_BCLASS],ecx
    jz .no
    mov ecx,[rbx+PE_FAM]
    test ecx,ecx
    jz .yes
    cmp ecx,[rel ops_ctx+OC_FAM]
    jne .no
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; flush_pending(edi = handle) -> rax 0 | -1: a held producer in the first
; row of its op (its default form)
flush_pending:
    push rbx
    call act_ptr
    test rax,rax
    jz .z
    mov rbx,rax
    cmp dword [rbx+AC_PEND],0
    je .z
    mov dword [rbx+AC_PEND],0
    lea rdi,[rbx+AC_OPA]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call select
    test rax,rax
    jz .bad
    mov rdi,rax
    lea rsi,[rbx+AC_OPA]
    xor edx,edx
    call emit
    pop rbx
    ret
.z: xor eax,eax
    pop rbx
    ret
.bad:
    mov dword [rel ops_err],4
    mov rax,-1
    pop rbx
    ret

; ---------------------------------------------------------------------------
; select(rdi = OPA, esi = form the row must write or 0, edx = op the row
; must fuse with or 0, rcx = that op's call or 0) -> rax = row or 0
; ---------------------------------------------------------------------------
select:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push qword [rel ops_ctx+OC_B]       ; B classes go by this call's rows
    mov r12,rdi
    mov eax,[r12+OPA_ROWS]
    mov [rel ops_ctx+OC_B],eax
    mov r13d,esi
    mov r14d,edx
    mov r15,rcx
    lea rbx,[rel pack_table]
.l: lea rax,[rel pack_table_end]
    cmp rbx,rax
    jae .none
    mov eax,[r12+OPA_OP]
    cmp [rbx+PE_OP],eax
    jne .n
    cmp [rbx+PE_FUSE],r14d
    jne .n
    test r13d,r13d
    jz .fmt_ok
    test [rbx+PE_OUT_FMT],r13d
    jz .n
.fmt_ok:
    mov rdi,r12
    mov rsi,rbx
    call row_base_match
    test eax,eax
    jz .n
    mov rax,[rbx+PE_PRED]
    test rax,rax
    jz .r
    mov rdi,r12
    lea rsi,[rel ops_ctx]
    mov rdx,r15
    call rax
    test eax,eax
    jnz .r
.n: add rbx,PE_SIZE
    jmp .l
.none:
    xor ebx,ebx
.r: mov rax,rbx
    pop qword [rel ops_ctx+OC_B]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; row_base_match(rdi = OPA, rsi = row) -> eax 1 when mode, weight type,
; layout, B class, family and condition fit (not the op, form or predicate)
row_base_match:
    push rbx
    mov rbx,rsi
    mov ecx,[rel ops_mode]
    test [rbx+PE_MODE],ecx
    jz .no
    mov ecx,[rbx+PE_WT]
    cmp ecx,WT_ANY
    je .wt_ok
    cmp ecx,[rdi+OPA_WT]
    jne .no
.wt_ok:
    mov ecx,[rbx+PE_LAYOUT]
    cmp ecx,LAY_ANY
    je .lay_ok
    cmp dword [rdi+OPA_WT],WT_NONE
    je .lay_ok
    cmp ecx,[rdi+OPA_WLAY]
    jne .no
.lay_ok:
    call bclass_fam_ok
    test eax,eax
    jz .no
    mov r10d,[rdi+OPA_K]
    mov ecx,[rbx+PE_COND]
    cmp ecx,PC_ANY
    je .yes
    cmp ecx,PC_K_GE_4096
    jne .c2
    cmp r10d,4096
    jae .yes
    jmp .no
.c2:
    cmp ecx,PC_K_LT_4096
    jne .c3
    cmp r10d,4096
    jb .yes
    jmp .no
.c3:
    mov edx,r10d
    shr edx,8
    and edx,1
    cmp ecx,PC_KSB_EVEN
    jne .c4
    test edx,edx
    jz .yes
    jmp .no
.c4:
    cmp ecx,PC_KSB_ODD
    jne .no
    test edx,edx
    jnz .yes
.no:
    xor eax,eax
    pop rbx
    ret
.yes:
    mov eax,1
    pop rbx
    ret

; ---------------------------------------------------------------------------
; emit(rdi = row, rsi = OPA, rdx = the calls a fused row takes after it, in
; a row (g_nfol of them), or 0) -> rax 0 | -1: the row's launch(es) into the
; current graph, its forms noted
; ---------------------------------------------------------------------------
emit:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov rbx,rdi
    mov r14,rdx
    push qword [rel ops_ctx+OC_B]
    mov eax,[rsi+OPA_ROWS]
    mov [rel ops_ctx+OC_B],eax
    ; the record's copy, with its activations' VAs
    lea rdi,[rel e_opa]
    mov ecx,OPA_SIZE
    rep movsb
    lea r12,[rel e_opa]
    mov rdi,r12
    call resolve_vas
    mov eax,[rbx+PE_OUT_FMT]
    mov [r12+OPA_FMT],eax
    test r14,r14
    jz .slots
    mov ebp,[rel g_nfol]
    lea rdi,[rel e_opa2]
    mov rsi,r14
    imul ecx,ebp,OPA_SIZE
    rep movsb
    lea r14,[rel e_opa2]
    mov r13,r14
.rv:
    mov rdi,r13
    call resolve_vas
    add r13,OPA_SIZE
    dec ebp
    jnz .rv
.slots:
    mov edi,[rbx+PE_SLOTS]
    test edi,edi
    jnz .s1
    mov edi,1
.s1:
    mov r13d,edi
    call enc_slot
    test rax,rax
    jz .full
    mov r15,rax                         ; its first QMD
    ; constant banks zeroed: no argument of an earlier launch survives
    mov rdi,r15
    mov ebp,r13d
.z: lea rdi,[rdi+256]
    xor eax,eax
    mov ecx,CBUF_BYTES / 8
    rep stosq
    dec ebp
    jnz .z
    mov eax,[rbx+PE_CFG]
    mov [rel enc_row_cfg],eax
    mov eax,[rbx+PE_PF]
    mov [rel enc_row_pf],eax
    mov rdi,r15
    mov rsi,[rbx+PE_KERNEL]
    mov edx,[rbx+PE_REGS]
    mov ecx,[rbx+PE_SMEM]
    mov r8d,[rbx+PE_BLOCK]
    call ops_qmd
    test rax,rax
    jnz .bad
    ; the row's constant bank and grid
    lea rdi,[r15+256]
    mov rsi,r12
    lea rdx,[rel ops_ctx]
    mov rcx,r15
    mov r8,r14
    call [rbx+PE_ARGS]
    mov rax,[rbx+PE_SHAPE]
    test rax,rax
    jz .noted
    mov rdi,r15
    mov rsi,r12
    mov edx,[rel ops_ctx+OC_B]
    lea rcx,[rel ops_ctx]
    call rax
.noted:
    mov dword [rel enc_row_cfg],0
    mov dword [rel enc_row_pf],0
    ; forms: what the row wrote to OUT (and a fused pair's second OUT)
    mov rdi,r12
    mov esi,[rbx+PE_OUT_FMT]
    mov edx,[rbx+PE_OP]
    call note_forms
    test r14,r14
    jz .done
    mov ebp,[rel g_nfol]
.nf:
    mov rdi,r14
    mov esi,FMT_F32
    mov edx,[r14+OPA_OP]
    call note_forms
    add r14,OPA_SIZE
    dec ebp
    jnz .nf
.done:
    call enc_maybe_split                ; the GPU may start on what is recorded
    xor eax,eax
    jmp .ret
.full:
    mov dword [rel ops_err],5
    jmp .fail
.bad:
    mov dword [rel ops_err],6
.fail:
    mov rax,-1
.ret:
    pop qword [rel ops_ctx+OC_B]
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; resolve_vas(rdi = OPA): the VAs of its activation slots
resolve_vas:
    push rbx
    push r12
    mov r12,rdi
    mov edi,[r12+OPA_IN]
    call ops_act_va
    mov [r12+OPA_IN_VA],rax
    mov edi,[r12+OPA_IN2]
    call ops_act_va
    mov [r12+OPA_IN2_VA],rax
    mov edi,[r12+OPA_OUT]
    call ops_act_va
    mov [r12+OPA_OUT_VA],rax
    xor ebx,ebx
.l: mov edi,[r12+OPA_A3+rbx*4]
    call ops_act_va
    mov [r12+OPA_A3_VA+rbx*8],rax
    inc ebx
    cmp ebx,5
    jb .l
    pop r12
    pop rbx
    ret

; note_forms(rdi = OPA, esi = FMT_* written to OUT, edx = op): every output
; slot's f32 form valid (OUT: as the row says), scratch owners updated
note_forms:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13d,esi
    mov r14d,edx
    cmp r14d,OP_ARGMAX
    je .ret
    cmp r14d,OP_QUANT
    je .forms
    ; the other output slots (CONV_L2's k and v): f32, scratch stale
    mov ebx,3
.o: cmp ebx,OPA_NACT
    jae .out
    mov rdi,r12
    mov esi,ebx
    call slot_is_out
    test eax,eax
    jz .on
    mov rdi,r12
    mov esi,ebx
    call act_slot
    cmp eax,NO_ACT
    je .on
    mov edi,eax
    push rdi
    call disown
    pop rdi
    call act_ptr
    test rax,rax
    jz .on
    mov dword [rax+AC_F32],1
.on:
    inc ebx
    jmp .o
.out:
    cmp r14d,OP_CONV_L2
    jne .o2
    mov edi,[r12+OPA_IN2]               ; CONV_L2 writes k to A1
    cmp edi,NO_ACT
    je .o2
    push rdi
    call disown
    pop rdi
    call act_ptr
    test rax,rax
    jz .o2
    mov dword [rax+AC_F32],1
.o2:
    mov edi,[r12+OPA_OUT]
    cmp edi,NO_ACT
    je .ret
    call disown
    mov edi,[r12+OPA_OUT]
    call act_ptr
    test rax,rax
    jz .ret
    xor ecx,ecx
    test r13d,FMT_F32
    setnz cl
    mov [rax+AC_F32],ecx
.forms:
    mov edi,[r12+OPA_OUT]
    test r13d,FMT_Q8_1
    jz .f1
    mov [rel g_own_q81],edi
    cmp dword [rel ops_share_q81],0     ; (the Q8 rows' storage: theirs is gone)
    je .f1
    mov dword [rel g_own_q8b],-1
    mov dword [rel g_own_q8s],-1
.f1:
    test r13d,FMT_F16P
    jz .f2
    mov [rel g_own_f16p],edi
.f2:
    test r13d,FMT_Q8
    jz .f3
    mov [rel g_own_q8b],edi
    mov dword [rel g_own_q8s],-1
    cmp dword [rel ops_share_q81],0
    je .f3
    mov dword [rel g_own_q81],-1
.f3:
    test r13d,FMT_Q8S
    jz .ret
    mov [rel g_own_q8s],edi
.ret:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; ops_settle() -> rax 0 | -1: the call held for fusion and the held producers
; out, every activation's f32 form valid and no scratch form owned: the
; activations' buffers may change now (ops_act_set)
; ---------------------------------------------------------------------------
ops_settle:
    push rbx
    push r12
    sub rsp,8
.pend:
    cmp dword [rel g_pending],0         ; (the run's leftovers may hold again)
    je .fl0
    call chain_resolve
    test rax,rax
    jnz .ret
    jmp .pend
.fl0:
    xor r12d,r12d
.fl:
    cmp r12d,[rel g_nacts]
    jae .flushed
    mov edi,r12d
    call flush_pending
    test rax,rax
    jnz .ret
    inc r12d
    jmp .fl
.flushed:
    mov dword [rel g_own_q81],-1
    mov dword [rel g_own_f16p],-1
    mov dword [rel g_own_q8b],-1
    mov dword [rel g_own_q8s],-1
    xor eax,eax
.ret:
    add rsp,8
    pop r12
    pop rbx
    ret

; ops_end() -> rax 0 | -1: ops_settle, then the encoder's graph end
ops_end:
    sub rsp,8
    call ops_settle
    test rax,rax
    jnz .ret
    call enc_end
.ret:
    add rsp,8
    ret

; ops_run(rdi = graph) -> eax 1 done | 0 timeout
ops_run:
    jmp enc_run

ops_flush:
    jmp enc_flush

section .rodata
; the activation slots each op writes (bit n: slot n; 0 IN, 1 IN2, 2 OUT,
; 3.. A3..)
out_slots:
    db 0                ; -
    db 1 << 2           ; EMBED
    db 1 << 2           ; NORM
    db 1 << 2           ; MATMUL
    db 1 << 2           ; ROPE_KV
    db 1 << 2           ; ATTENTION
    db 1 << 2           ; SWIGLU
    db 0                ; ARGMAX
    db 1 << 2           ; LAST_ROW
    db 0                ; QUANT
    db (1 << 2) | (1 << 1) | (1 << 3)   ; CONV_L2: q, k, v
    db 1 << 2           ; DELTA
    db 1 << 2           ; GATED_NORM
    db (1 << 2) | (1 << 3)  ; FFN_GLU: out, scratch

section .data
align 4
ops_mode:       dd PM_FAST
ops_many:       dd 0                    ; 1: B = 1 takes the B > 1 rows (pack_tail_batch)
ops_share_q81:  dd 0                    ; 1: FMT_Q8_1 is kept in FMT_Q8's storage (pack_forms)

section .bss
alignb 64
ops_ctx:        resb OC_SIZE
g_acts:         resb MAX_ACTS * AC_SIZE
alignb 16
e_opa:          resb OPA_SIZE
e_opa2:         resb MAX_FOL * OPA_SIZE
g_fopa:         resb (1 + MAX_FOL) * OPA_SIZE   ; calls held for fusion
alignb 8
g_nacts:        resd 1
g_pending:      resd 1                          ; how many
g_nfol:         resd 1                          ; emit's followers
alignb 8
g_rd_opa:       resq 1                          ; ready_inputs' call and row
g_rd_row:       resq 1
g_own_q81:      resd 1
g_own_f16p:     resd 1
g_own_q8b:      resd 1
g_own_q8s:      resd 1
ops_err:        resd 1
