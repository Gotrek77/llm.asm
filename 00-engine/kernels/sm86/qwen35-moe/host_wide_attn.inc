extern k_qk_rope_wide,k_attn_vector_wide,k_attn_stripes_wide,k_attn_merge_wide
section .bss
alignb 8
wide_tables: resq 1
wide_layer_table: resq 1
wide_short: resd 1
section .text

; Each layer owns 16 descriptors after the QMD pool. Pack vector rows
; from the front and striped rows from the back. A descriptor stores the
; original dense index, so the partition never permutes activations.
; Rebuilds follow the same slot-order and geometry rules as the other
; wide projections. The submission fence publishes the table and QMDs.
wide_attn_plan:
    push rsi
    mov eax,r12d
    shl eax,10
    add rax,[wide_tables]
    mov [wide_layer_table],rax
    mov [args+0x48],rax
    xor esi,esi
    mov r11d,[wide_live]
    xor ecx,ecx
.row:
    mov r8d,[wide_ids+rcx*4]
    cmp byte [body_stripes+r8],0
    jne .long
    mov edi,esi
    inc esi
    jmp .place
.long:
    dec r11d
    mov edi,r11d
.place:
    shl edi,6
    add rdi,[wide_layer_table]
    mov rax,[wide_states+rcx*8]
    mov [rdi],rax
    mov rdx,r14
    test ecx,ecx
    jz .selected
    mov r8d,[wide_offsets+rcx*4]
    lea rdx,[r14+r8+slot_contexts-state_ptrs+slot_state_base]
.selected:
    mov rax,[rdx]
    mov [rdi+16],rax
    mov rax,[rdx+8]
    mov [rdi+24],rax
    mov [rdi+32],ecx
    inc ecx
    cmp ecx,[wide_live]
    jb .row
    mov [wide_short],esi
    pop rsi
    ret


; A long stream retains the solo 32-way split and reduction order.
; The temporary [row, head, stripe] tuples cannot overlap a live value.
wide_attn_emit:
    mov dword [grid_z],1
    mov eax,[wide_short]
    test eax,eax
    jz .striped
    mov [grid_y],eax
    ARG64_AT 0x28,[wide_layer_table]
    OP_EX k_attn_vector_wide,16,128,66,0x1400
.striped:
    mov eax,[wide_live]
    sub eax,[wide_short]
    jz .done
    mov [grid_y],eax
    mov dword [grid_z],8
    mov eax,[wide_short]
    shl eax,6
    add rax,[wide_layer_table]
    mov [args+0x28],rax
    ARG64_AT 0x40,[s_moe_out]
    OP_EX k_attn_stripes_wide,16,128,66,1024
    mov dword [grid_z],1
    OP_EX k_attn_merge_wide,16,256,40,1024
.done:
    ret
