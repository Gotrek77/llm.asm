; ============================================================================
; kernels/sm86/ops_pack.asm - the sm86 kernel pack of the op runtime
; (runtime/ops; GA10x, and AD10x runs the same SASS): one table, op x weight
; type (x condition) -> kernel + launch shape (runtime/ops/ops.inc PE_*), and
; the device layout of each weight type (PL_*).
;
; Its kernels are the dense image's (kernels/sm86/dense, kernels_sm86.o, as
; the Makefile builds it: -DQ4K_VEC -DQ4K_COMPACT): embeddings, norms, the
; Q8_1 / Q8 quantizers, the decode GEMVs (k_mv_q4k_c4 / _v4, k_mv_q6k_w4,
; k_matvec_q6_k_q8_1_4w), the fused decode attention, the batched prefill
; kernels, the int8 IMMA K-quant GEMMs on the repacked rows
; (pack_prefill_gemm_tab) with their block sums and stream-K fixup, the FP16
; HMMA GEMMs, argmax. The rows are the dense engine's choices (gpu_model.asm,
; asm-llm-gpu --kv-fp16): a Qwen3 file records the launches that engine
; makes, with the same arguments.
;
; The Qwen3.5 family's rows (ops_qwen35_rows.inc, their writers
; ops_qwen35.inc) run the qwen35 engine's kernels (kernels/sm86/qwen35-moe,
; its kernels.asm assembled with the symbols prefixed q35_: both images
; have kernels of one name) with that engine's launches.
;
; Device layouts (the dense engine's, gguf_loader.asm pack_q4k_row with
; Q4K_COMPACT, pack_q6k_row):
;   Q4_K row: 128 nb nibble bytes | 32 nb group bytes (per 64 weights: f16 d,
;             f16 dmin, sc_lo, sc_hi, m_lo, m_hi) | 16 nb GGUF headers
;   Q6_K row: 192 nb ql|qh | 16 nb int8 scales | 2 nb f16 d, padded to 32
; ============================================================================
bits 64
default rel

%include "ops.inc"

%define F32_ZERO                0x00000000
%define F32_MAGIC_B0            0x4b000000
%define F32_NEG_MAGIC_B0        0xcb000000
%define F32_MAGIC_B1            0x47000000
%define F32_NEG_MAGIC_B1        0xc7000000

extern k_embed_q4_k, k_embed_q6_k, k_embed_batch_q4_k, k_embed_batch_q6_k
extern k_rmsnorm, k_rmsnorm_q8_1, k_quant_q8_1_vec
extern k_mv_q4k_c4, k_mv_q4k_v4, k_mv_q6k_w4, k_matvec_q6_k_q8_1_4w
extern k_fused_qk_rope_gqa_f16, k_swiglu_vec, k_argmax_p1, k_argmax_p2
extern k_rmsnorm_batch_outf16, k_rmsnorm_quant_q8_batch, k_quant_q8_batch
extern k_gemm_q4_k_hmma_sm86, k_gemm_q6_k_hmma_sm86
extern k_gemm_q4_k_hmma_64x128, k_gemm_q6_k_hmma_64x128
extern k_qk_norm_rope_kv_batch_f16
extern k_causal_gqa_batch_f16, k_causal_gqa_hmma_batch_f16
extern k_causal_gqa_batch_f16_outf16, k_causal_gqa_hmma_batch_f16_outf16
extern k_gemm_kq4_imma_64x128, k_gemm_kq6_imma_64x128, k_q8_sums_batch
extern k_swiglu_quant_q8_batch, pack_prefill_gemm_tab, pack_prefill_gemm_n
extern k_swiglu_batch_outf16, k_copy_last_x
extern sass_kernels_start, sass_kernels_end, q35_sass_begin, q35_sass_end
extern ops_qmd, ops_qmd_x, enc_kernel_va, enc_slot, ops_ctx

global pack_table, pack_table_end, pack_layouts, pack_layouts_end
global pack_images, pack_images_end, pack_name, pack_bpad
global pack_hold_ops, pack_regime, pack_state, pack_out_tok, pack_forms, pack_derive
global pack_tail_batch, pack_aside

%define QMD_DW11_SYSMEMBAR 0x44010000

; ---------------------------------------------------------------------------
; The table: ROW op, wt, layout, B class, family, in_fmt, out_fmt, cond,
; predicate, fused op, kernel, regs, smem, block, slots, args, shape, carveout,
; prefetch. Order matters: the first match wins. Rows of family 0 serve
; every family; a family's own rows (its numerics: the kernels its reference
; engine runs) come before them.
; ---------------------------------------------------------------------------
%macro ROW 19
    dd %1, %2, %6, %7, PM_FAST, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endmacro
%define ONE PB_ONE
%define MANY PB_MANY
%define ANY PB_ANY
%define LP LAY_PACK
%define LA LAY_ANY

section .data
align 8
pack_table:
; ---- Qwen3.5 (the qwen35 engine's kernels) ----
%include "ops_qwen35_rows.inc"
; ---- dense (the Qwen3 engine's kernels): decode, B = 1 ----
ROW OP_EMBED,  WT_Q4_K, LP, ONE, FAM_QWEN3, 0, FMT_F32, PC_ANY, 0, 0, k_embed_q4_k, 32, 0x400, 256, 1, a_embed, 0, 0, 0
; the Q6_K embeddings use R30: 40 registers (Qwen3-4B's token_embd is Q6_K)
ROW OP_EMBED,  WT_Q6_K, LP, ONE, FAM_QWEN3, 0, FMT_F32, PC_ANY, 0, 0, k_embed_q6_k, 40, 0x400, 256, 1, a_embed, 0, 0, 0
ROW OP_NORM,   WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_rmsnorm, 40, 0x400, 256, 1, a_norm, 0, 0, 0
ROW OP_NORM,   WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8_1, PC_ANY, 0, 0, k_rmsnorm_q8_1, 40, 0x400, 1024, 1, a_norm_q81, 0, 0, 0
ROW OP_QUANT,  WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_Q8_1, PC_ANY, 0, 0, k_quant_q8_1_vec, 32, 0x400, 256, 1, a_quant_q81, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_K_GE_4096, 0, 0, k_mv_q4k_c4, 88, 0x400, 128, 1, a_mv_kq, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, 0, 0, k_mv_q4k_v4, 80, 0x400, 128, 1, a_mv_kq, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_KSB_EVEN, 0, 0, k_mv_q6k_w4, 72, 0x400, 128, 1, a_mv_kq, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, 0, 0, k_matvec_q6_k_q8_1_4w, 48, 0x400, 128, 1, a_mv_kq, 0, 0, 0
; q/k norm + RoPE + KV store and the attention of one token: one kernel
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_attn_pair, OP_ATTENTION, k_fused_qk_rope_gqa_f16, 48, 0x2800, 512, 1, a_attn_fused, 0, 0, 0
ROW OP_SWIGLU, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_in_place, 0, k_swiglu_vec, 24, 0x400, 256, 1, a_swiglu, 0, 0, 0
ROW OP_ARGMAX, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, 0, PC_ANY, 0, 0, k_argmax_p1, 32, 0x400, 256, 2, a_argmax, 0, 0, 0
; ---- dense: a prefill chunk, B > 1 ----
ROW OP_EMBED,  WT_Q4_K, LP, MANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, 0, 0, k_embed_batch_q4_k, 32, 0x400, 256, 1, a_embed_b, s_gy_b, 0, 0
ROW OP_EMBED,  WT_Q6_K, LP, MANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, 0, 0, k_embed_batch_q6_k, 40, 0x400, 256, 1, a_embed_b, s_gy_b, 0, 0
ROW OP_NORM,   WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, 0, 0, k_rmsnorm_batch_outf16, 64, 0x400, 256, 1, a_norm_f16p, s_gx_b, 0, 0
ROW OP_NORM,   WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, 0, 0, k_rmsnorm_quant_q8_batch, 40, 0x400, 256, 1, a_norm_q8b, s_gx_bpad, 0, 0
ROW OP_QUANT,  WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, 0, 0, k_quant_q8_batch, 32, 0x400, 256, 1, a_quant_q8b, s_gx_bpad, 0, 0
; the projections as int8 IMMA GEMMs on the repacked rows (the dense
; engine's pack_prefill_gemm_tab: gpu_prefill_batch .pack), on
; FMT_Q8S rows (the Q8 rows' block sums first); the FP16 HMMA GEMMs below
; for a shape they do not take
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kqd, 0, k_gemm_kq4_imma_64x128, 128, 0x7C00, 256, 1, q_kq, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kqd, 0, k_gemm_kq6_imma_64x128, 128, 0x7C00, 256, 1, q_kq, 0, 0, 0
ROW OP_QUANT,  WT_NONE, LA, MANY, FAM_QWEN3, FMT_Q8, FMT_Q8S, PC_ANY, 0, 0, k_q8_sums_batch, 64, 0x400, 256, 1, a_q8_sums, s_gx_bpad, 0, 0
ROW OP_SWIGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_glu_rows, 0, k_swiglu_quant_q8_batch, 32, 0x400, 256, 1, a_swiglu_q8b, s_gx_bpad, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_F16P, FMT_F32, PC_ANY, 0, 0, k_gemm_q4_k_hmma_sm86, 128, 0x4000, 128, 1, a_gemm_hmma, s_gemm_q4k, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_F16P, FMT_F32, PC_ANY, 0, 0, k_gemm_q6_k_hmma_sm86, 128, 0x4000, 128, 1, a_gemm_hmma, s_gemm_q6k, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_rope_plain, 0, k_qk_norm_rope_kv_batch_f16, 40, 0x400, 32, 1, a_rope_b, s_gy_b, 0, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, 0, 0, k_causal_gqa_batch_f16_outf16, 64, 0x4000, 256, 1, a_attn_b_f16p, s_attn_f16p, 0, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, 0, 0, k_causal_gqa_batch_f16, 64, 0x4000, 256, 1, a_attn_b_q8, s_attn_q8, 0, 0
ROW OP_SWIGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, 0, 0, k_swiglu_batch_outf16, 32, 0x400, 256, 1, a_swiglu_b, s_gy_b, 0, 0
; the last row of a chunk (the head reads one row)
ROW OP_LAST_ROW, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_copy_last_x, 24, 0x400, 256, 1, a_last_row, 0, 0, 0
%include "dense_rows.inc"
pack_table_end:

; ---------------------------------------------------------------------------
; Device layouts: wt, block elements, GGUF bytes, device bytes, row align,
; converter
; ---------------------------------------------------------------------------
align 8
pack_layouts:
    dd WT_Q4_K, 256, 144, 176, 16, 0
    dq cv_q4k
    dd WT_Q6_K, 256, 210, 210, 32, 0
    dq cv_q6k
    dd WT_F32, 1, 4, 4, 16, 0
    dq cv_copy
pack_layouts_end:

; the code images the encoder uploads (start, end): the dense kernels, the
; qwen35 engine's
pack_images:
    dq sass_kernels_start, sass_kernels_end
    dq q35_sass_begin, q35_sass_end
pack_images_end:

pack_name:      db "sm86", 0
align 4
; the ops whose producer the runtime holds until its consumer says which
; form it reads (a norm that can also write Q8_1, a chunk's attention or
; SwiGLU that can write the GEMM's input form)
pack_hold_ops:  dd (1 << OP_NORM) | (1 << OP_ATTENTION) | (1 << OP_SWIGLU) | (1 << OP_FFN_GLU)

section .text

; ---------------------------------------------------------------------------
; Argument writers: (rdi = cbuf0, rsi = OPA, rdx = OPS context, rcx = QMD)
; ---------------------------------------------------------------------------
%macro GRID 3                           ; x, y, z (registers or immediates)
    mov dword [rcx+12*4],%1
    mov word [rcx+13*4],%2
    mov word [rcx+14*4],%3
%endmacro

; ---------------------------------------------------------------------------
; Values the dense kernels take that follow from the op's shape: the GQA
; group, its pair factor and reciprocal, 1/dim, 1/head_dim (rsi = OPA,
; rdx = context; the qwen3 engine computed them once per model)
; ---------------------------------------------------------------------------
ctx_attn:
    push rax
    push rcx
    push rdx
    push r8
    mov r8,rdx
    mov eax,[rsi+ATA_NH]
    xor edx,edx
    div dword [rsi+ATA_NKV]
    mov [r8+OC_GQA_GROUP],eax
    mov ecx,2
    test eax,1
    jz .pair
    mov ecx,1
.pair:
    mov [r8+OC_GQA_PAIR],ecx
    mov ecx,eax
    lea eax,[rcx+65535]
    xor edx,edx
    div ecx
    mov [r8+OC_GQA_RECIP],eax
    mov eax,__float32__(1.0)
    movd xmm1,eax
    mov eax,[rsi+ATA_HDIM]
    cvtsi2ss xmm0,rax
    divss xmm1,xmm0
    movd [r8+OC_INV_HDIM],xmm1
    pop r8
    pop rdx
    pop rcx
    pop rax
    ret
ctx_norm:
    push rax
    mov eax,__float32__(1.0)
    movd xmm1,eax
    mov eax,[rsi+OPA_K]
    cvtsi2ss xmm0,rax
    divss xmm1,xmm0
    movd [rdx+OC_INV_DIM],xmm1
    pop rax
    ret

a_embed:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_K]
    shr eax,8
    GRID eax,1,1
    ret

a_embed_b:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_IDS]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_K]
    shr eax,8
    GRID eax,1,1
    ret

; k_rmsnorm: one CTA
a_norm:
    call ctx_norm
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+NRA_W]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x17c],eax
    mov eax,[rdx+OC_INV_DIM]
    mov [rdi+0x180],eax
    ret

a_norm_q81:
    call a_norm
    mov rax,[rdx+OC_Q81]
    mov [rdi+0x188],rax
    mov rax,[rdx+OC_Q81_DS]
    mov [rdi+0x190],rax
    mov eax,[rsi+OPA_K]
    add eax,1023
    shr eax,10
    GRID eax,1,1
    ret

a_quant_q81:
    mov rax,[rdx+OC_Q81]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q81_DS]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    ret

; Q4_K / Q6_K x Q8_1 GEMVs (k_mv_* and k_matvec_* share the constant bank)
a_mv_kq:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q81]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x180],eax
    mov eax,[rsi+OPA_ADD]
    mov [rdi+0x184],eax
    mov rax,[rdx+OC_Q81_DS]
    mov [rdi+0x188],rax
    mov eax,[rsi+OPA_M]
    GRID eax,1,1
    ret

; fused q/k norm + RoPE + KV store + GQA (FP16 KV)
a_attn:
    push rbx
    call ctx_attn
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax                 ; q
    mov ebx,[rsi+ATA_NH]
    imul ebx,[rsi+ATA_HDIM]
    lea rax,[rax+rbx*4]
    mov [rdi+0x170],rax                 ; k
    mov ebx,[rsi+ATA_NKV]
    imul ebx,[rsi+ATA_HDIM]
    lea rax,[rax+rbx*4]
    mov [rdi+0x178],rax                 ; v
    mov rax,[rsi+ATA_QNORM]
    mov [rdi+0x180],rax
    mov rax,[rsi+ATA_KNORM]
    mov [rdi+0x188],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x190],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x198],rax
    mov rax,[rsi+ATA_COS]
    mov [rdi+0x1a0],rax
    mov rax,[rsi+ATA_SIN]
    mov [rdi+0x1a8],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x1b0],rax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+0x1b8],eax
    mov eax,[rdx+OC_GQA_RECIP]
    mov [rdi+0x1bc],eax
    mov eax,[rsi+ATA_SCALE]
    mov [rdi+0x1c0],eax
    mov eax,[rsi+ATA_EPS]
    mov [rdi+0x1c4],eax
    mov eax,[rdx+OC_INV_HDIM]
    mov [rdi+0x1c8],eax
    mov eax,[rdx+OC_GQA_GROUP]
    mov [rdi+0x1cc],eax
    mov eax,[rsi+ATA_FLAGS]
    and eax,ATF_QKNORM
    mov [rdi+0x1d0],eax
    mov eax,[rsi+ATA_NH]
    GRID eax,1,1
    pop rbx
    ret

a_swiglu:
    mov rax,[rsi+OPA_IN_VA]             ; gate, in place
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x170],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    ret

; two launches: per-CTA maxima, then one warp -> state.out_tok
a_argmax:
    push rbx
    push r12
    push r13
    mov rbx,rdx
    mov r12,rcx
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OC_SCRATCH]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x170],eax
    GRID 64,1,1
    lea r13,[r12+1024]                  ; the second slot
    mov rdi,r13
    lea rsi,[rel k_argmax_p2]
    mov edx,24
    mov ecx,0x400
    mov r8d,32
    call ops_qmd
    mov dword [r13+11*4],QMD_DW11_SYSMEMBAR
    mov rax,[rbx+OC_SCRATCH]
    mov [r13+256+0x160],rax
    mov rax,[rbx+OC_STATE]
    mov [r13+256+0x168],rax
    pop r13
    pop r12
    pop rbx
    ret

a_norm_f16p:
    call ctx_norm
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+NRA_W]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x180],eax
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x184],eax
    mov eax,[rdx+OC_INV_DIM]
    mov [rdi+0x188],eax
    ret

a_norm_q8b:
    call ctx_norm
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rsi+NRA_W]
    mov [rdi+0x178],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x180],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x188],eax
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x18c],eax
    mov eax,[rdx+OC_INV_DIM]
    mov [rdi+0x190],eax
    ret

; the block sums of the Q8 rows (the IMMA GEMMs' FMT_Q8S): one CTA per row
a_q8_sums:
    mov rax,[rdx+OC_Q8B_SS]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    shr eax,5
    mov [rdi+0x178],eax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x180],rax
    ret

; SwiGLU of gate|up rows (IN, LDY = 2 M) quantized for the down projection
a_swiglu_q8b:
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x180],eax
    ret

a_quant_q8b:
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x180],eax
    ret

; FP16 HMMA K-quant GEMM: X in packed FP16, grid by s_gemm_*
a_gemm_hmma:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x180],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x184],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x188],eax
    mov eax,[rsi+OPA_ADD]
    mov [rdi+0x18c],eax
    mov eax,[rsi+OPA_LDY]
    mov [rdi+0x190],eax
    mov dword [rdi+0x194],1
    mov eax,[rsi+OPA_M]
    shr eax,6
    GRID 1,ax,1
    ret

a_rope_b:
    push rbx
    call ctx_attn
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+ATA_QNORM]
    mov [rdi+0x168],rax
    mov rax,[rsi+ATA_KNORM]
    mov [rdi+0x170],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x178],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x180],rax
    mov rax,[rsi+ATA_COS]
    mov [rdi+0x188],rax
    mov rax,[rsi+ATA_SIN]
    mov [rdi+0x190],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x198],rax
    mov eax,[rsi+ATA_NH]
    add eax,[rsi+ATA_NKV]
    add eax,[rsi+ATA_NKV]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x1a0],eax                 ; q|k|v row
    mov eax,[rsi+ATA_NH]
    mov [rdi+0x1a4],eax
    mov eax,[rsi+ATA_NKV]
    mov [rdi+0x1a8],eax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+0x1ac],eax
    mov eax,[rsi+ATA_EPS]
    mov [rdi+0x1b0],eax
    mov eax,[rdx+OC_INV_HDIM]
    mov [rdi+0x1b4],eax
    mov eax,[rsi+ATA_FLAGS]
    and eax,ATF_QKNORM
    mov [rdi+0x1b8],eax
    mov eax,[rsi+ATA_NH]
    add eax,[rsi+ATA_NKV]
    GRID eax,1,1
    pop rbx
    ret

a_attn_b_common:
    call ctx_attn
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x178],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x180],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x188],rax
    mov eax,[rsi+ATA_NH]
    add eax,[rsi+ATA_NKV]
    add eax,[rsi+ATA_NKV]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x190],eax
    mov eax,[rsi+ATA_NH]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x194],eax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+0x198],eax
    mov eax,[rdx+OC_GQA_RECIP]
    mov [rdi+0x19c],eax
    mov eax,[rsi+ATA_SCALE]
    mov [rdi+0x1a0],eax
    mov eax,[rdx+OC_GQA_PAIR]
    mov [rdi+0x1a4],eax
    ret
a_attn_b_f16p:
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x160],rax
    mov qword [rdi+0x168],0
    jmp a_attn_b_common
a_attn_b_q8:
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x168],rax
    jmp a_attn_b_common

; SwiGLU of a chunk into packed FP16 (the down projection's input):
; IN = gate rows, IN2 = up rows, both LDY floats apart
a_swiglu_b:
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_M]
    add eax,1023
    shr eax,10
    GRID eax,1,1
    ret

a_last_row:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    shr eax,8
    GRID eax,1,1
    ret

; ---------------------------------------------------------------------------
; Shapes: (rdi = QMD in the chain, rsi = OPA, edx = B, rcx = OPS context),
; at each run of a batched graph
; ---------------------------------------------------------------------------
; pack_bpad(edi = B) -> eax: the padded token count the batched quantizers
; and IMMA tiles use (state +24)
pack_bpad:
    lea eax,[rdi+127]
    and eax,-128
    cmp edi,64
    ja .r
    mov eax,64
    cmp edi,32
    ja .r
    lea eax,[rdi+15]
    and eax,-16
.r: ret

s_gy_b:
    mov [rdi+13*4],dx
    ret
s_gx_b:
    mov [rdi+12*4],edx
    ret
s_gx_bpad:
    push rdi
    mov edi,edx
    call pack_bpad
    pop rdi
    mov [rdi+12*4],eax
    ret

; patch_kernel(rdi = QMD, rsi = kernel CPU address, edx = gx, ecx = gy,
; r8d = dw17, r9d = dw18, r10d = dw20): the dense gpu_model.asm's
; patch_qmd_kernel (program, prefetch address, grid, shared, block, regs);
; the prefetch size and SASS version bytes of dw51 are kept
patch_kernel:
    push rbx
    push r12
    mov rbx,rdi
    mov r12d,edx
    push rcx
    push r8
    push r9
    push r10
    mov rdi,rsi
    call enc_kernel_va
    pop r10
    pop r9
    pop r8
    pop rcx
    mov [rbx+48*4],eax
    mov rdx,rax
    shr rdx,32
    and edx,0x1ffff
    mov [rbx+49*4],edx
    mov rdx,rax
    shr rdx,8
    mov [rbx+8*4],edx
    shr rdx,32
    and edx,0x1ff
    mov eax,[rbx+51*4]
    and eax,~0x1ff
    or eax,edx
    mov [rbx+51*4],eax
    mov [rbx+12*4],r12d
    mov [rbx+13*4],ecx
    mov [rbx+17*4],r8d
    mov [rbx+18*4],r9d
    mov [rbx+20*4],r10d
    pop r12
    pop rbx
    ret

; HMMA K-quant GEMM tile per chunk (dense gpu_prefill_batch .p_gemm_kq):
; 64x64 tiles, or 64x128 when B > 64 and the 64x64 grid would hold at least
; 160 x 128 rows of tiles; grid y = M / 64
s_gemm_q4k:
    lea rax,[rel k_gemm_q4_k_hmma_sm86]
    lea r11,[rel k_gemm_q4_k_hmma_64x128]
    jmp s_gemm_hmma
s_gemm_q6k:
    lea rax,[rel k_gemm_q6_k_hmma_sm86]
    lea r11,[rel k_gemm_q6_k_hmma_64x128]
s_gemm_hmma:
    push rbx
    mov ebx,[rsi+OPA_M]
    lea ecx,[rdx+63]
    shr ecx,6                           ; bn
    mov r8d,0x34444000
    mov r9d,0x00800030
    cmp edx,64
    jbe .tile
    mov r10d,ebx
    imul r10d,ecx
    cmp r10d,160 * 128
    jb .tile
    mov rax,r11
    inc ecx
    shr ecx,1
    mov r8d,0x34448000
    mov r9d,0x01000030
.tile:
    mov rsi,rax
    mov edx,ecx                         ; gx
    mov ecx,ebx
    shr ecx,6                           ; gy
    mov r10d,0x00228001
    call patch_kernel
    pop rbx
    ret

; batched attention: the FP32 kernel up to 32 tokens, the HMMA one above
s_attn_f16p:
    lea rax,[rel k_causal_gqa_batch_f16_outf16]
    lea r11,[rel k_causal_gqa_hmma_batch_f16_outf16]
    jmp s_attn
s_attn_q8:
    lea rax,[rel k_causal_gqa_batch_f16]
    lea r11,[rel k_causal_gqa_hmma_batch_f16]
s_attn:
    push rbx
    mov ebx,[rsi+ATA_NH]
    push rax
    push rdx
    mov eax,ebx
    xor edx,edx
    div dword [rcx+OC_GQA_PAIR]
    mov ebx,eax                         ; gx = heads / pair
    pop rdx
    pop rax
    cmp edx,32
    ja .hmma
    mov rsi,rax
    lea ecx,[rdx+3]
    shr ecx,2
    mov edx,ebx
    mov r8d,0x34444000
    mov r9d,0x01000030
    mov r10d,0x00224001
    call patch_kernel
    pop rbx
    ret
.hmma:
    mov rsi,r11
    lea ecx,[rdx+15]
    shr ecx,4
    mov edx,ebx
    mov r8d,0x34444000
    mov r9d,0x00400030
    mov r10d,0x00228001
    call patch_kernel
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Layout converters: (rdi = device row, rsi = GGUF row, rdx = columns)
; ---------------------------------------------------------------------------
cv_copy:
    lea rcx,[rdx*4]
    rep movsb
    ret

; Q4_K: nibbles, then the four 8-byte groups of each super-block, then its
; 16-byte header (G3's plane for k_mv_q4k_c4)
cv_q4k:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdx
    shr r12,8                           ; nb
    mov r13,r12
    shl r13,7
    add r13,rdi                         ; groups plane
    imul r14,r12,160
    add r14,rdi                         ; header plane
    xor r15d,r15d
.blk:
    cmp r15,r12
    jae .done
    ; nibbles: block bytes 16..143
    mov r8,rdi
    mov r9,r15
    shl r9,7
    add r8,r9
    lea r9,[rsi+16]
    mov ecx,8
.nb:
    movdqu xmm0,[r9]
    movdqu [r8],xmm0
    add r9,16
    add r8,16
    dec ecx
    jnz .nb
    ; header copy
    movdqu xmm0,[rsi]
    movdqu [r14],xmm0
    add r14,16
    ; groups: get_scale_min_k4 of the 12 packed bytes at +4
    mov ebx,[rsi]                       ; f16 d | f16 dmin
    xor ecx,ecx                         ; j = 0..7
.sc:
    cmp ecx,4
    jae .hi
    movzx eax,byte [rsi+4+rcx]
    and eax,63                          ; sc
    movzx edx,byte [rsi+8+rcx]
    and edx,63                          ; m
    jmp .put
.hi:
    movzx eax,byte [rsi+8+rcx]          ; q[j+4]
    mov edx,eax
    and eax,0x0f
    shr edx,4
    movzx r8d,byte [rsi+4+rcx-4]        ; q[j-4]
    shr r8d,6
    shl r8d,4
    or eax,r8d
    movzx r8d,byte [rsi+4+rcx]          ; q[j]
    shr r8d,6
    shl r8d,4
    or edx,r8d
.put:
    ; group c = j / 2: {d|dmin, sc[2c], sc[2c+1], m[2c], m[2c+1]}
    mov r8d,ecx
    shr r8d,1
    lea r9,[r13+r8*8]
    mov [r9],ebx
    mov r10d,ecx
    and r10d,1
    mov [r9+4+r10],al
    mov [r9+6+r10],dl
    inc ecx
    cmp ecx,8
    jb .sc
    add r13,32
    add rsi,144
    inc r15
    jmp .blk
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Q6_K: ql|qh, then the scale plane, then the d plane, zero-padded to 32
cv_q6k:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdx
    shr r12,8                           ; nb
    imul r15,r12,210
    neg r15
    and r15d,31                         ; padding
    imul r13,r12,192
    add r13,rdi                         ; scales
    mov r14,r12
    shl r14,4
    add r14,r13                         ; d
.blk:
    test r12,r12
    jz .pad
    mov ecx,12
.cp:
    movdqu xmm0,[rsi]
    movdqu [rdi],xmm0
    add rsi,16
    add rdi,16
    dec ecx
    jnz .cp
    movdqu xmm0,[rsi]
    movdqu [r13],xmm0
    add r13,16
    movzx eax,word [rsi+16]
    mov [r14],ax
    add r14,2
    add rsi,18
    dec r12
    jmp .blk
.pad:
    mov rdi,r14
    mov ecx,r15d
    xor eax,eax
    rep stosb
    pop r15
    pop r14
    pop r13
    pop r12
    ret


; ---------------------------------------------------------------------------
; Predicates (rdi = OPA, rsi = OPS context, rdx = the next call of a fused
; row) -> eax 1 match
; ---------------------------------------------------------------------------
; the decode attention reads the q|k|v the RoPE row wrote, into its own output
; (no biases or gates: dense_rows.inc's rows take those)
p_attn_pair:
    xor eax,eax
    test dword [rdi+ATA_FLAGS],ATF_BIAS | ATF_QGATE | ATF_GATE
    jnz p_attn_pair_any.r
p_attn_pair_any:
    xor eax,eax
    test rdx,rdx
    jz .r
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    mov eax,1
.r: ret

; the dense IMMA GEMMs (gpu_model.asm pf_retarget: every projection whose
; class has a pack GEMM): 64-row tiles, 256-deep blocks, any chunk
p_kqd:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],63
    jnz .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,32768
    ja .r
    mov edx,[rdi+OPA_WT]
    call kq_entry
    test r11,r11
    jz .r
    mov rcx,[rdi+OPA_W]
    test ecx,[r11+68]
    jnz .r
    mov eax,1
.r: ret

; k_swiglu_quant_q8_batch: gate and up in one row of 2 M (LDY), up after gate
p_glu_rows:
    xor eax,eax
    mov ecx,[rdi+OPA_M]
    add ecx,ecx
    cmp ecx,[rdi+OPA_LDY]
    sete al
    ret

; k_swiglu_vec writes its gate in place
p_in_place:
    xor eax,eax
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdi+OPA_IN]
    sete al
    ret

; the fused decode attention: the first call's q|k|v and auxiliaries, the
; second's output
a_attn_fused:
    mov rax,[r8+OPA_OUT_VA]
    mov [rsi+OPA_OUT_VA],rax
    jmp a_attn

; ---------------------------------------------------------------------------
; The IMMA K-quant GEMMs (the dense engine's gpu_prefill_batch pack GEMMs):
; the table entry of pack_prefill_gemm_tab for the weight type, the
; constant bank, stream-K, and the fixup launch the dense engine's graph
; always has (a grid of one CTA that does nothing without stream-K)
; ---------------------------------------------------------------------------
%define QA(o) (0x160 + (o))
%macro A64 2                            ; args offset, source (64-bit); r11
    mov r11,%2
    mov [rdi+QA(%1)],r11
%endmacro
%macro A32 2                            ; args offset, source (32-bit); r11
    mov r11d,%2
    mov [rdi+QA(%1)],r11d
%endmacro
%define KQ_CFG          0               ; the fixup's carveout (the graph's)
%define KQ_PF           0               ; its prefetch (the graph's)
%define KQ_KSH          6               ; no empty CTAs: one per 64 of K at most

; kq_entry(edx = weight type) -> r11 = its pack_prefill_gemm_tab entry
; (72 bytes: +0 class 1 Q4_K / 2 Q6_K, +4 layout 0 (repacked rows), +28 and
; +32 the tile's M and B shifts, +56 the fixup kernel, +64 stream-K CTAs per
; SM, +68 the weight alignment mask), or 0 (clobbers r8 - r10)
kq_entry:
    mov r9d,1
    cmp edx,WT_Q4_K
    je .c
    mov r9d,2
    cmp edx,WT_Q6_K
    jne .no
.c: lea r11,[rel pack_prefill_gemm_tab]
    mov r10d,[rel pack_prefill_gemm_n]
    xor r8d,r8d                         ; the repacked rows (layout 0)
.f: test r10d,r10d
    jz .no
    cmp [r11],r9d
    jne .n
    cmp [r11+4],r8d
    je .r
.n: add r11,72
    dec r10d
    jmp .f
.no:
    xor r11d,r11d
.r: ret

; q_new(rsi = kernel, edx = regs, ecx = shared, r8d = block, r9d = carveout,
; r10d = prefetch) -> rax = a further launch of the row (QMD; its constant
; bank at +256, zeroed); 0 when out of slots
q_new:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov r12,rsi
    mov r13d,edx
    mov r14d,ecx
    mov r15d,r8d
    mov ebx,r9d
    mov ebp,r10d
    mov edi,1
    call enc_slot
    test rax,rax
    jz .r
    mov [rsp],rax
    lea rdi,[rax+256]
    xor eax,eax
    mov ecx,768 / 8
    rep stosq
    mov rdi,[rsp]
    mov rsi,r12
    mov edx,r13d
    mov ecx,r14d
    mov r8d,r15d
    mov r9d,ebx
    mov r10d,ebp
    call ops_qmd_x
    mov rax,[rsp]
.r: add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; q_kq: the GEMM (rdi = cbuf, rsi = OPA, rdx = context, rcx = QMD) on the
; FMT_Q8S rows, then its fixup
q_kq:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov edx,[rbx+OPA_WT]
    call kq_entry
    mov r15,r11                         ; the table entry
    mov ebp,[rbx+OPA_LDY]               ; ldy (0: M)
    test ebp,ebp
    jnz .ld
    mov ebp,[rbx+OPA_M]
.ld:
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [rbx+OPA_W]
    A64 0x10, [r12+OC_Q8B]
    A64 0x18, [r12+OC_Q8B_SC]
    A64 0x20, [r12+OC_STATE]
    mov [rdi+QA(0x28)],ebp
    A32 0x2c, [rbx+OPA_K]
    A32 0x30, [rbx+OPA_WSTRIDE]
    mov eax,[rbx+OPA_ADD]
    and eax,1
    mov [rdi+QA(0x34)],eax
    A64 0x38, [r12+OC_Q8B_SS]
    mov eax,[rbx+OPA_M]
    mov ecx,[r15+28]
    shr eax,cl
    mov [rdi+QA(0x44)],eax
    mov rcx,[r12+OC_FX]
    mov [rdi+QA(0x48)],rcx
    mov r8d,eax                         ; tiles in M
    mov ecx,[r15+32]
    mov edx,1
    shl edx,cl
    dec edx
    add edx,[rbx+OPA_ROWS]
    shr edx,cl                          ; tiles in B
    mov esi,r8d
    imul esi,edx                        ; tiles
    ; stream-K CTAs (0: tiles)
    xor r14d,r14d
    mov ecx,[r15+64]
    mov eax,[r12+OC_SMS]
    test eax,eax
    jnz .sms
    mov eax,80
.sms:
    imul ecx,eax
    cmp ecx,256
    jbe .ctas
    mov ecx,256
.ctas:
    test ecx,ecx
    jz .grid
    lea eax,[rcx+rcx]
    cmp esi,eax
    jae .grid
    lea eax,[rsi+rcx-1]
    push rdx
    xor edx,edx
    div ecx
    imul eax,ecx
    mov r14d,eax
    imul eax,esi,100
    xor edx,edx
    div r14d
    pop rdx
    xor r14d,r14d
    cmp eax,90
    jae .grid
    mov r14d,ecx
    mov eax,[rbx+OPA_K]
    shr eax,KQ_KSH
    imul eax,esi
    cmp r14d,eax
    cmova r14d,eax
    test r14d,r14d
    jnz .grid
    inc r14d
.grid:
    mov [rdi+QA(0x40)],r14d
    test r14d,r14d
    jz .tiles
    mov dword [r13+12*4],r14d
    mov dword [r13+13*4],1
    mov dword [r13+14*4],1
    jmp .launched
.tiles:
    mov [r13+12*4],edx
    mov [r13+13*4],r8d
    mov dword [r13+14*4],1
.launched:
    cmp qword [r15+56],0
    je .ret
    ; the fixup of the stream-K partial tiles
    mov rsi,[r15+56]
    mov edx,56
    mov ecx,0x400
    mov r8d,256
    mov r9d,KQ_CFG
    mov r10d,KQ_PF
    call q_new
    test rax,rax
    jz .ret
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [r12+OC_FX]
    A64 0x10, [r12+OC_STATE]
    mov [rdi+QA(0x18)],ebp
    mov ecx,[rbx+OPA_K]
    shr ecx,6
    mov [rdi+QA(0x1c)],ecx
    mov ecx,[rbx+OPA_M]
    shr ecx,6
    mov [rdi+QA(0x20)],ecx
    mov [rdi+QA(0x24)],r14d
    mov ecx,r14d
    test ecx,ecx
    jnz .fxg
    inc ecx                             ; no stream-K: one CTA that does nothing
.fxg:
    mov dword [rax+12*4],ecx
    mov dword [rax+13*4],1
    mov dword [rax+14*4],1
.ret:
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Host-side contracts of the pack's kernels (the Qwen3.5 family's:
; ops_qwen35.inc q35_*)
; ---------------------------------------------------------------------------
; pack_regime(edi = position) -> eax: decode choices that change with the
; position (the dense family: none)
pack_regime:
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    je q35_regime
    xor eax,eax
    ret

; pack_state(rdi = state block, esi = token, edx = start, ecx = B, r8d =
; family): the block in the layout the family's kernels read; the dense
; kernels': +0 token, +4 position, +8 out token, +16 B, +20 start, +24
; padded B
pack_state:
    cmp r8d,FAM_QWEN35
    je q35_state
    mov [rdi],esi
    mov [rdi+4],edx
    mov [rdi+16],ecx
    mov [rdi+20],edx
    push rdi
    mov edi,ecx
    call pack_bpad
    pop rdi
    mov [rdi+24],eax
    ret

; pack_out_tok(edi = family) -> eax: where the argmax writes the token
pack_out_tok:
    mov eax,8
    cmp edi,FAM_QWEN35
    jne .r
    mov eax,12
.r: ret

; pack_tail_batch(edi = family) -> eax: a one-token chunk after others runs
; 1: the chunk graph at B = 1, as the dense engine's gpu_prefill_batch does
; (a one-token prompt: a decode step); 2: the decode graph's forward, then
; the head as a graph of its own, as qwen35 runs any one-token chunk
pack_tail_batch:
    mov eax,1
    cmp edi,FAM_QWEN35
    jne .r
    mov eax,2
.r: ret

; pack_forms(edi = family) -> eax: the scratch forms its rows read; the
; one-row Q8_1 form in the prompt rows' storage, as the dense engine keeps it
pack_forms:
    cmp edi,FAM_QWEN35
    je q35_forms
    mov eax,FMT_Q8_1 | FMT_F16P | FMT_Q8 | PF_SHARE_Q81
    ret

; pack_derive(rdi = tensor record, esi = family) -> eax = a layout the pack
; makes on the GPU for it (0: none), rdx = its bytes (the dense family: none)
pack_derive:
    cmp esi,FAM_QWEN35
    je q35_derive
    xor eax,eax
    ret

; pack_aside(edi = 1 | 0): the runtime records a graph its family's
; reference engine does not (1) until it is done (0); a pack whose launches
; carry state from one to the next keeps it out of it (the dense family:
; nothing)
pack_aside:
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    je q35_aside
    ret

%include "ops_qwen35.inc"
%include "dense_args.inc"
