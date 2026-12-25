; Qwen4 attention input groups. The first 48 bytes have the existing
; wide GEMM layout. Subsequent words are Y1, Y2, W1, W2; GDN uses Y1
; only. Check the full group before emitting a quantization or a launch.
; CF set = all sibling projections emitted. No changes on fallback.
%macro QKV_MATRIX 5
    mov rdx,[r13+%1]
    cmp dword [rdx+tensor.type],%2
    jne .no
    cmp dword [rdx+tensor.k],2048
    jne .no
    cmp dword [rdx+tensor.n],%3
    jne .no
    cmp qword [rdx+tensor.row],%4
    jne .no
%if %5
    cmp qword [rdx+tensor.imma],0
    je .no
    test byte [rdx+tensor.imma],15
    jnz .no
%endif
%endmacro

wide_qkv_input:
    mov rdi,[sx_norm]
    mov ecx,[wide_live]
    shl ecx,11
    call emit_decode_quant
    ARG64_AT 0x00,[sqkv]
    ARG64_AT 0x10,[imma_q]
    mov dword [grid_y],1
    mov dword [grid_z],1
    ret

wide_gdn_input:
    cmp byte [body_baking],0
    je .no
    cmp byte [kq_gemm_off],0
    jne .no
    QKV_MATRIX QKV,13,8192,1408,0
    mov rax,[rdx+tensor.offset]
    mov rcx,rax
    add rcx,[weights]
    test ecx,15
    jnz .no
    ; The stock Q5_K reader already walks these two views in order.
    add rax,8192*1408
    jc .no
    QKV_MATRIX Z,13,4096,1408,0
    cmp rax,[rdx+tensor.offset]
    jne .no
    call wide_qkv_input
    WEIGHT_VA 0x08,[r13+QKV]
    ARG64_AT 0x18,[imma_sc]
    mov dword [args+0x20],12288
    mov dword [args+0x24],2048/256
    mov dword [args+0x28],1408
    ARG32_AT 0x2c,[wide_live]
    ARG64_AT 0x30,[sz]
    add dword [body_q5],2
    mov eax,[wide_index]
    OP_EX [wide_q5z+rax*4],3072,128,96,1024
    stc
    ret
.no:
    clc
    ret

wide_attn_input:
    cmp byte [body_baking],0
    je .no
    QKV_MATRIX WQ,8,8192,2176,1
    QKV_MATRIX WK,8,512,2176,1
    QKV_MATRIX WV,8,512,2176,1
    call wide_qkv_input
    mov rdx,[r13+WQ]
    ARG64_AT 0x08,[rdx+tensor.imma]
    mov dword [args+0x18],9216
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    ARG32_AT 0x24,[wide_live]
    ARG64_AT 0x28,[imma_sc]
    ARG64_AT 0x30,[sk]
    ARG64_AT 0x38,[sv]
    mov rdx,[r13+WK]
    ARG64_AT 0x40,[rdx+tensor.imma]
    mov rdx,[r13+WV]
    ARG64_AT 0x48,[rdx+tensor.imma]
    add dword [body_q8],3
    mov eax,[wide_index]
    OP_EX [wide_q8kv+rax*4],2304,128,72,1024
    stc
    ret
.no:
    clc
    ret

%unmacro QKV_MATRIX 5
