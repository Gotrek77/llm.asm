; ============================================================================
; kernels/sm86/dense_args.inc - argument writers and predicates of the dense
; family's bias rows (dense_rows.inc)
; ============================================================================
extern k_fused_qk_rope_gqa_bias_f16, k_qk_norm_rope_kv_batch_bias_f16

%define ATF_NOT_PLAIN   (ATF_BIAS | ATF_QGATE | ATF_GATE)

; the fused decode attention with the biases: a_attn's bank, then the q, k,
; v bias VAs where the dense engine puts them (gpu_model.asm BIAS_POINTERS
; 0x1d8)
a_attn_fused_bias:
    call a_attn_fused
    mov rax,[rsi+ATA_BIAS]
    mov [rdi+0x1d8],rax
    mov rax,[rsi+ATA_BIAS+8]
    mov [rdi+0x1e0],rax
    mov rax,[rsi+ATA_BIAS+16]
    mov [rdi+0x1e8],rax
    ret

; a chunk's RoPE with the biases: a_rope_b's bank, then the bias VAs
; (BIAS_POINTERS 0x1c0)
a_rope_b_bias:
    call a_rope_b
    mov rax,[rsi+ATA_BIAS]
    mov [rdi+0x1c0],rax
    mov rax,[rsi+ATA_BIAS+8]
    mov [rdi+0x1c8],rax
    mov rax,[rsi+ATA_BIAS+16]
    mov [rdi+0x1d0],rax
    ret

; the decode attention pair, with the biases and nothing else
p_attn_pair_bias:
    mov ecx,[rdi+ATA_FLAGS]
    and ecx,ATF_NOT_PLAIN
    cmp ecx,ATF_BIAS
    jne p_dense_no
    jmp p_attn_pair_any

; a chunk's RoPE with the biases and nothing else
p_rope_bias:
    mov ecx,[rdi+ATA_FLAGS]
    and ecx,ATF_NOT_PLAIN
    xor eax,eax
    cmp ecx,ATF_BIAS
    sete al
    ret

; the plain dense rows' RoPE (ops_pack.asm): none of these flags
p_rope_plain:
    xor eax,eax
    test dword [rdi+ATA_FLAGS],ATF_NOT_PLAIN
    setz al
    ret

p_dense_no:
    xor eax,eax
    ret
