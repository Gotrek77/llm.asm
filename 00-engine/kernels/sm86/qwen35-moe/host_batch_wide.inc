extern k_conv4_l2_wide,k_delta128_wide
section .text
; R14 selects the current layer in state_ptrs. EDI selects the first or
; second 8-byte field. Slot zero in packed order is selected throughout
; the wide layer. Other slots have their live pointers in slot_contexts.
; Return the VA of the table in this QMD, not its host staging address.
wide_gdn_table:
    mov rax,[r14+rdi]
    mov [args+0x60],rax
    lea rdx,[r14+rdi+slot_contexts-state_ptrs+slot_state_base]
    mov ecx,1
.entry:
    mov eax,[wide_offsets+rcx*4]
    mov rax,[rdx+rax]
    mov [args+0x60+rcx*8],rax
    inc ecx
    cmp ecx,[wide_live]
    jb .entry
    mov [grid_y],ecx
    mov rax,[pending]
    shl rax,10
    add rax,[target_pool]
    add rax,0x260+0x60
    ret

%include "host_wide_attn.inc"

; Table order is the dispatch index for 4, 8 and 16 active-row tiles.
section .rodata
%macro WIDE_KERNELS 1
    extern k_gemm_%1_wide_b4, k_gemm_%1_wide_b8, k_gemm_%1_wide_b16
wide_%1: dd k_gemm_%1_wide_b4, k_gemm_%1_wide_b8, k_gemm_%1_wide_b16
%endmacro
WIDE_KERNELS q5
WIDE_KERNELS q5f
WIDE_KERNELS q8
WIDE_KERNELS q6
WIDE_KERNELS q5z
WIDE_KERNELS q8kv
%unmacro WIDE_KERNELS 1

section .text
%include "host_wide_qkv.inc"

; Row zero was emitted by emit_forward_layers. Leave that context
; selected for the first shared layer; restore the original sx base.
body_embed_peer:
    push rbx
    push qword [sx]
    mov ebx,1
.row:
    mov edi,[wide_ids+rbx*4]
    call slot_select
    add qword [sx],2048*4
    mov rdi,[state_va]
    call emit_embed
    inc ebx
    cmp ebx,[wide_live]
    jb .row
    mov [batch],rbx
    pop qword [sx]
    pop rbx
    mov edi,[wide_ids]
    jmp slot_select

; Plain Y = X W^T. Keep unpacked Q8 HC, alpha and beta on their
; original row grids. Q5 follows kq_mv_gguf's solo eligibility.
emit_body_projection:
    cmp dword [rdi+tensor.type],8
    jne .check_q5
    cmp qword [rdi+tensor.imma],0
    je emit_fast_gemv.normal
    jmp .quant
.check_q5:
    cmp dword [rdi+tensor.type],13
    jne .quant
    mov rax,[rdi+tensor.offset]
    add rax,[weights]
    test eax,15
    jnz .fp32
    cmp byte [kq_gemm_off],0
    jne .fp32
.quant:
    push rdi
    push rdx
    mov ecx,[rdi+tensor.k]
    imul ecx,[wide_live]
    mov rdi,rsi
    call emit_decode_quant
    pop rdx
    pop rdi
    ARG64_AT 0x10,[imma_q]
    cmp dword [rdi+tensor.type],13
    je .gguf
    ARG64_AT 0x28,[imma_sc]
    cmp dword [rdi+tensor.type],14
    je .q6
    ARG64_AT 0x08,[rdi+tensor.imma]
    mov r8d,wide_q8
    inc dword [body_q8]
    jmp .standard
.q6:
    WEIGHT_VA 0x08,rdi
    mov r8d,wide_q6
    inc dword [body_q6]
.standard:
    ARG32_AT 0x18,[rdi+tensor.n]
    ARG32_AT 0x1c,[rdi+tensor.k]
    ARG32_AT 0x20,[rdi+tensor.row]
    ARG32_AT 0x24,[wide_live]
    mov r9d,72
    jmp .launch
.fp32:
    WEIGHT_VA 0x08,rdi
    mov [args+0x10],rsi
    mov r8d,wide_q5f
    inc dword [body_q5]
    jmp .standard
.gguf:
    WEIGHT_VA 0x08,rdi
    ARG64_AT 0x18,[imma_sc]
    ARG32_AT 0x20,[rdi+tensor.n]
    mov dword [args+0x24],2048/256
    ARG32_AT 0x28,[rdi+tensor.row]
    ARG32_AT 0x2c,[wide_live]
    mov r8d,wide_q5
    mov r9d,96
    inc dword [body_q5]
.launch:
    mov [args],rdx
    mov eax,[wide_index]
    mov r8d,[r8+rax*4]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,[rdi+tensor.n]
    add esi,3
    shr esi,2
    OP_EX r8d,rsi,128,r9d,1024
    ret

; Ordered, dense rows come from the decode queue. IDs can have holes.
; Only a completed graph can be reused. Rebuilding any bound slot
; clears batch_head_tail, including at an attention geometry change.
section .bss
alignb 8
wide_pool: resq 1
wide_limit: resq 1
batch_head_tail: resq 1
wide_states: resq SLOT_MAX
wide_offsets: resd SLOT_MAX
wide_ids: resd SLOT_MAX
wide_bound: resd SLOT_MAX
wide_mask: resd 1
wide_live: resd 1
wide_index: resd 1
wide_row: resd 1

%include "wide_park.inc"
section .text
wide_init:
    cmp dword [slot_count],4
    jb .done
    call body_supported
    test eax,eax
    jz .done
    mov edi,[slot_count]
    imul edi,WIDE_ROW_QMDS
    add edi,WIDE_FIXED_QMDS
    mov [wide_limit],rdi
    shl edi,10
    add edi,ATTN_TABLE_BYTES
    mov esi,2|8|16
    call gpu_alloc
    test rax,rax
    jz .done
    mov [wide_pool],rax
    mov rdx,[wide_limit]
    shl rdx,10
    add rdx,rax
    mov [wide_tables],rdx
    call wide_park_init
    mov byte [body_enabled],1
.done:
    ret

; ECX = number queued before the last slot. CF requests the ordinary
; chain, which still has all of its private graph pointers and releases.
submit_wide:
%ifdef Q4_BATCH_TRACE
    mov byte [wide_msg.source],'A'    ; active plan unless replaced below
%endif
    inc ecx
    cmp qword [batch_head_tail],0
    je .build
    cmp ecx,[wide_live]
    jne .build
    mov esi,wide_ids
    mov edi,wide_bound
    repe cmpsd
    je .submit
    ; Reordering the scheduler queue does not move device storage.
    ; A plan has private input/state/winner addresses for each member.
    ; Keep the baked row order, including the PLE source table. Consume
    ; each cached slot bit once so a new member cannot alias an old row.
    mov ecx,[wide_live]
    mov edx,ecx
    mov r8d,[wide_mask]
    mov edx,ecx
.member:
    mov eax,[wide_ids+rdx*4-4]
    btr r8d,eax
    jnc .build
    dec edx
    jnz .member
    jmp .submit
.build:
    call wide_park_probe
%ifdef Q4_BATCH_TRACE
    mov byte [wide_msg.source],'P'    ; MOV preserves the hit flag
%endif
    jc .submit
    ; Membership is immutable for a baked plan, even on reordered hits.
    ; Consume its bits once per probe to reject duplicate incoming IDs.
    xor edx,edx
    mov r8d,ecx
.cache_mask:
    mov eax,[wide_ids+r8*4-4]
    bts edx,eax
    dec r8d
    jnz .cache_mask
    mov [wide_mask],edx
    mov [wide_live],ecx
    lea eax,[rcx-1]
    bsr eax,eax
    dec eax                         ; 3..4 -> 0, 5..8 -> 1, 9..16 -> 2
    mov [wide_index],eax
    mov esi,wide_ids
    mov edi,wide_bound
    rep movsd
%ifdef Q4_BATCH_TRACE
    mov byte [wide_msg.source],'B'
%endif
    call bake_wide
    jc .done
.submit:
    mov rax,[batch_head_tail]
    mov rsi,[sequence]
    mov [rax+104],rsi
    sfence
    mov byte [dec_inv_all],1
    mov rdi,[wide_pool]
    call submit_decode_and_wait
%ifdef Q4_BATCH_TRACE
    call wide_trace
%endif
    clc
.done:
    ret

bake_wide:
    ; Recurrent and attention tables share the same dense
    ; order. Cache byte offsets only while baking; slot zero is live.
    mov ecx,[wide_live]
.offset:
    dec ecx
    imul eax,[wide_ids+rcx*4],slot_stride
    mov [wide_offsets+rcx*4],eax
    test ecx,ecx
    jnz .offset
    push rbx
    mov eax,[slot_current]
    push rax
    mov edi,[wide_ids]
    call slot_select
    mov rax,[wide_pool]
    mov [target_pool],rax
    mov qword [pending],0
    mov dword [body_q5],0
    mov dword [body_q8],0
    mov dword [body_q6],0
    mov byte [body_baking],1
    mov qword [batch],1
    mov rdi,[state_va]
    call emit_forward_layers
    mov rdi,[sR]
    mov rsi,[out_hc_norm]
    mov rdx,[out_hc_down]
    mov rcx,[out_hc_up]
    xor r8d,r8d
    mov r9,[snorm]
    call emit_hc_read
    ; sR_norm is dead after the mixer: 512*8192 floats fit 16*262144
    ; logits. Per-row argmax shares scratch in consecutive QMDs.
    mov rdi,[lm_head]
    mov rsi,[snorm]
    mov rdx,[sR_norm]
    call emit_body_projection
    xor ebx,ebx
.winner:
    mov rdi,[wide_states+rbx*8]
    add rdi,12
    imul rsi,rbx,4
    imul rsi,[vocab]
    add rsi,[sR_norm]
    call emit_argmax_from
    inc ebx
    cmp ebx,[wide_live]
    jb .winner
.head_done:
    mov byte [body_baking],0
    mov qword [batch],1
    mov qword [decode_q_input],0
    mov rax,[qmd_pool]
    mov [target_pool],rax
    pop rdi
    call slot_select
    pop rbx
    mov rax,[pending]
    cmp rax,[wide_limit]
    ja .fallback
    ; Linear layers project QKV and Z in Q5 and output in Q8. Full
    ; attention uses four Q8 projections. Each layer has two Q6 HC
    ; projections, with one more for the shared output head.
    mov edx,[nlinear]
    lea eax,[rdx+rdx]
    cmp [body_q5],eax
    jne .fallback
    mov ecx,[nlayer]
    sub ecx,edx
    jb .fallback
    lea eax,[rdx+rcx*4]
    cmp [body_q8],eax
    jne .fallback
    mov ecx,[nlayer]
    lea eax,[rcx+rcx+1]
    cmp [body_q6],eax
    jne .fallback
    mov rdi,[wide_pool]
    call bake_static_pool
    dec rax
    shl rax,10
    add rax,[wide_pool]
    mov [batch_head_tail],rax
    clc
    ret
.fallback:
    mov qword [pending],0
    mov qword [batch_head_tail],0
    stc
    ret

%ifdef Q4_BATCH_TRACE
section .data
wide_msg: db 'Q4_BATCH_WIDE completed live='
.live: db '00 width='
.width: db '00 plan='
.source: db 'B',10
.length equ $-wide_msg
section .text
wide_trace:
    mov eax,[wide_live]
    mov dl,10
    div dl
    add ax,0x3030
    mov [wide_msg.live],ax
    mov ecx,[wide_index]
    mov eax,4
    shl eax,cl
    div dl
    add ax,0x3030
    mov [wide_msg.width],ax
    mov edi,2
    mov esi,wide_msg
    mov edx,wide_msg.length
    jmp sys_write_all
%endif
