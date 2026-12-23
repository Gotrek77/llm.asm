; ============================================================================
; kernels/sm86/ops_qwen35.inc - argument writers and predicates of the
; Qwen3.5 rows (ops_qwen35_rows.inc), and the family's host-side contracts.
;
; qwen35's host graph fills one argument buffer (its args: the constant
; bank from 0x160, 32 qwords) and its grid_y / grid_z, launch after launch,
; writing only what each kernel reads; a launch's bank is the buffer as it
; stands. The writers here keep the same buffer (q35_args, q35_gy, q35_gz),
; write what qwen35 writes for the call, and copy it into the launch
; (q35_put), so each bank holds qwen35's bytes, the ones its kernels do not
; read included. A graph qwen35 never records (the forward-only decode
; graph: qwen35 runs a prefix of its decode graph) keeps the buffer as it
; was (pack_aside). Offsets are qwen35's args offsets.
;
; Writers: (rdi = cbuf, rsi = OPA, rdx = context, rcx = QMD, r8 = the calls
; a fused row takes). Predicates: (rdi = OPA, rsi = context, rdx = those).
; ============================================================================

extern q35_k_q8_planar, q35_k_quant_q8_1_vec, q35_k_quant_q8_batch, q35_k_quant_q8_xs_batch
extern q35_k_embed_q8_fast, q35_k_embed_q6k, q35_k_embed_q4k, q35_k_embed_q5k
extern q35_k_norm_quant256, q35_k_rmsnorm_256
extern q35_k_gemv_q8_dp4a, q35_k_gemv_q8_planar, q35_k_gemv_q8_1w, q35_k_mv_q4kg, q35_k_mv_q5kg
extern q35_k_matvec_q6_k_q8_1
extern q35_k_gemm_kq4g_imma_64x128, q35_k_gemm_kq5g_imma_64x128, q35_k_gemm_kq6g_imma_64x128
extern q35_k_kq_fixup, q35_pack_prefill_gemm_tab, q35_pack_prefill_gemm_n
extern q35_k_gemm_imma_64x128_q8_0, q35_k_gemm_imma_q8_0, q35_k_gemm_imma_16x16_sk4_q8_0
extern q35_k_gemm_q8_0_hmma_sm86
extern q35_k_gemv_q4k_1w, q35_k_gemv_q5k_1w, q35_k_gemv_q5k_b2, q35_k_gemv_q5k_b4
extern q35_k_gemv_q6k_1w, q35_k_gemv_q6k_b2, q35_k_gemv_q6k_b4
extern q35_k_gemv_q8_swiglu_1w, q35_k_swiglu_q8_1_vec, q35_k_swiglu_quant_q8_xs_batch, q35_k_swiglu
extern q35_k_conv4_l2_fused, q35_k_delta_gates_precompute, q35_k_delta128_prefill
extern q35_k_delta128_fast, q35_k_rmsnorm_swiglu_heads
extern q35_k_qk_norm_rope_kv_half, q35_k_flash256_half, q35_k_attn_gate_256_prefill_half
extern q35_k_flash256_qsa, q35_k_flash256_qsa_gqa8
extern q35_k_attn_gate_256_stripes, q35_k_attn_merge_stripes
extern q35_k_attn_gate_256_half, q35_k_attn_gate_128_half
extern q35_k_argmax_fast_p1, q35_k_argmax_fast_p2

%define Q35_KQ_KSH      9               ; stream-K CTAs: at most one per 512 of K a tile
%define Q35_IMMA_K      32768           ; qwen35's MAX_WIDTH

%macro QA64 2                           ; args offset, source (64-bit); r11
    mov r11,%2
    mov [rel q35_args+%1],r11
%endmacro
%macro QA32 2                           ; args offset, source (32-bit); r11
    mov r11d,%2
    mov [rel q35_args+%1],r11d
%endmacro
%macro QGY 1
    mov r11d,%1
    mov [rel q35_gy],r11d
%endmacro
%macro QGZ 1
    mov r11d,%1
    mov [rel q35_gz],r11d
%endmacro

section .text

; q35_put(rcx = QMD, eax = grid x): the launch's grid (x, q35_gy, q35_gz) and
; its constant bank from q35_args; keeps every register but rax
q35_put:
    push rcx
    push rsi
    push rdi
    mov [rcx+12*4],eax
    mov eax,[rel q35_gy]
    mov [rcx+13*4],eax
    mov eax,[rel q35_gz]
    mov [rcx+14*4],eax
    lea rdi,[rcx+256+0x160]
    lea rsi,[rel q35_args]
    mov ecx,32
    rep movsq
    pop rdi
    pop rsi
    pop rcx
    ret

; q35_new(rsi = kernel, edx = regs, ecx = shared, r8d = block, r9d =
; carveout, r10d = prefetch) -> rax = a further launch of the row (its QMD;
; 0: out of slots)
q35_new:
    jmp q_new

; q35_retarget(rcx = QMD, rsi = kernel, edx = regs, r11d = shared, r8d =
; block, r9d = carveout, r10d = prefetch): the row's launch with another
; kernel; keeps rcx, rsi, rdi
q35_retarget:
    push rdi
    push rsi
    push rcx
    mov rdi,rcx
    mov ecx,r11d
    call ops_qmd_x
    pop rcx
    pop rsi
    pop rdi
    ret

; ---------------------------------------------------------------------------
; predicates
; ---------------------------------------------------------------------------
p_dim128:                               ; emit_rmsnorm: k_norm_quant256's dims
    mov eax,[rdi+OPA_K]
    cmp eax,2048
    je .y
    cmp eax,1024
    je .y
    test eax,127
    jnz .n
.y: mov eax,1
    ret
.n: xor eax,eax
    ret

p_k256:                                 ; K % 256 == 0, one matrix
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

p_k1024:                                ; the dp4a GEMV: K % 1024 == 0
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],1023
    setz al
.r: ret

p_mvg:                                  ; kq_mv_gguf
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,Q35_IMMA_K
    ja .r
    test dword [rdi+OPA_W],15
    jnz .r
    mov eax,1
.r: ret

; mp_ok(rdi = first call, rdx = the next calls, ecx = how many) -> eax 1:
; one input, Q8_0 planar copies, K % 256 == 0, no accumulation (qwen35's
; multi-projection GEMV: every matrix Q8_0, dim % 256 == 0)
mp_ok:
    xor eax,eax
    test dword [rdi+OPA_K],255
    jnz .r
    cmp dword [rdi+OPA_ADD],0
    jne .r
    cmp dword [rdi+OPA_M1],0
    jne .r
    mov r9,rdx
.l: test ecx,ecx
    jz .y
    cmp dword [r9+OPA_WT],WT_Q8_0
    jne .r
    cmp dword [r9+OPA_WLAY],LAY_Q8PLANAR
    jne .r
    mov r10d,[rdi+OPA_IN]
    cmp r10d,[r9+OPA_IN]
    jne .r
    mov r10d,[rdi+OPA_K]
    cmp r10d,[r9+OPA_K]
    jne .r
    cmp dword [r9+OPA_ADD],0
    jne .r
    cmp dword [r9+OPA_M1],0
    jne .r
    add r9,OPA_SIZE
    dec ecx
    jmp .l
.y: mov eax,1
.r: ret

; qkv | z | alpha | beta (alpha and beta of one size), and q | k | v (k and
; v of one size), on the Q8_1 row (K % 1024 == 0) or f32
p_mp4_dp:
    test dword [rdi+OPA_K],1023
    jnz p_no
    jmp p_mp4
p_mp4_pl:
    test dword [rdi+OPA_K],1023
    jz p_no
p_mp4:
    mov eax,[rdx+OPA_SIZE+OPA_M]
    cmp eax,[rdx+2*OPA_SIZE+OPA_M]
    jne p_no
    mov ecx,3
    jmp mp_ok
p_mp3_dp:
    test dword [rdi+OPA_K],1023
    jnz p_no
    jmp p_mp3
p_mp3_pl:
    test dword [rdi+OPA_K],1023
    jz p_no
p_mp3:
    mov eax,[rdx+OPA_M]
    cmp eax,[rdx+OPA_SIZE+OPA_M]
    jne p_no
    mov ecx,2
    jmp mp_ok
p_no:
    xor eax,eax
    ret

; ab_multi_mv: alpha and beta of one token (Q8_0 planar copies, one size,
; K % 1024 not 0) in one launch
p_ab_pair:
    xor eax,eax
    test rdx,rdx
    jz .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    test ecx,1023
    jz .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,[rdx+OPA_M]
    jne .r
    mov ecx,[rdi+OPA_WSTRIDE]
    cmp ecx,[rdx+OPA_WSTRIDE]
    jne .r
    mov ecx,1
    jmp mp_ok
.r: ret

; kq_entry35(edx = weight type) -> r11 = its GGUF-block prefill GEMM entry of
; q35_pack_prefill_gemm_tab, or 0 (clobbers r8 - r10)
kq_entry35:
    mov r9d,1
    cmp edx,WT_Q4_K
    je .c
    mov r9d,2
    cmp edx,WT_Q6_K
    je .c
    mov r9d,3
    cmp edx,WT_Q5_K
    jne .no
.c: lea r11,[rel q35_pack_prefill_gemm_tab]
    mov r10d,[rel q35_pack_prefill_gemm_n]
.f: test r10d,r10d
    jz .no
    cmp [r11],r9d
    jne .n
    cmp dword [r11+4],1                 ; GGUF blocks
    je .r
.n: add r11,72
    dec r10d
    jmp .f
.no:
    xor r11d,r11d
.r: ret

; p_kq_shape(rdi = OPA, edx = type, ecx = M) -> eax 1: kq_pack_gemm takes it
p_kq_shape:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    test ecx,63
    jnz .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,Q35_IMMA_K
    ja .r
    call kq_entry35
    test r11,r11
    jz .r
    mov rcx,[rdi+OPA_W]
    test ecx,[r11+68]
    jnz .r
    mov eax,1
.r: ret

p_kq:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    mov edx,[rdi+OPA_WT]
    mov ecx,[rdi+OPA_M]
    call p_kq_shape
.r: ret

; p_ab_kq(rdi = OPA, rdx = the next call): DeltaNet's alpha and beta of a
; chunk as one GEMM over both (ab_pack_gemm): a matmul of the same input and
; type whose rows follow this one's, M a power of two up to 128 each, the
; pair a GEMM shape, and a scratch (a3) for the interleaved rows, which the
; chunk's DELTA reads (ab_src)
p_ab_kq:
    xor eax,eax
    test rdx,rdx
    jz .r
    cmp dword [rdi+OPA_A3],NO_ACT
    je .r
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdx+OPA_M1],0
    jne .r
    mov ecx,[rdi+OPA_WT]
    cmp ecx,[rdx+OPA_WT]
    jne .r
    mov ecx,[rdi+OPA_IN]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    mov ecx,[rdi+OPA_K]
    cmp ecx,[rdx+OPA_K]
    jne .r
    mov ecx,[rdi+OPA_WSTRIDE]
    cmp ecx,[rdx+OPA_WSTRIDE]
    jne .r
    mov ecx,[rdi+OPA_ADD]
    or ecx,[rdx+OPA_ADD]
    jnz .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,[rdx+OPA_M]
    jne .r
    cmp ecx,128
    ja .r
    lea r8d,[rcx-1]
    test ecx,r8d
    jnz .r
    mov eax,[rdi+OPA_WSTRIDE]
    imul rax,rcx
    add rax,[rdi+OPA_W]
    cmp rax,[rdx+OPA_W]
    mov eax,0
    jne .r
    mov edx,[rdi+OPA_WT]
    shl ecx,1
    jmp p_kq_shape
.r: ret

; the Q8_0 GEMMs of a chunk (emit_fast_gemv .try_q8): 16 rows or more, M %
; 64 == 0, K % 128 == 0, the file's rows 8-aligned: the HMMA GEMM; 64 rows
; or more with the planar copy, K % 256 == 0, K <= 32768: the IMMA GEMMs
p_q8hmma:
    cmp dword [rdi+OPA_M1],0
    jne p_no
q8hmma_shape:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    test dword [rdi+OPA_M],63
    jnz .r
    test dword [rdi+OPA_K],127
    jnz .r
    test dword [rdi+OPA_W0F],7
    jnz .r
    mov eax,1
.r: ret
p_q8imma:
    cmp dword [rdi+OPA_M1],0
    jne p_no
q8imma_shape:
    call q8hmma_shape
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],64
    jb .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,Q35_IMMA_K
    ja .r
    mov eax,1
.r: ret

; q_glu_small's two Q4_K GEMVs: up Q4_K too, as many rows as gate
p_glu_q4pair:
    xor eax,eax
    cmp dword [rdi+OPA_WT1],WT_Q4_K
    jne .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,[rdi+OPA_M1]
    sete al
.r: ret

; gate and up: one matrix in the file (same type, K, rows = M)
glu_adjacent:
    xor eax,eax
    mov ecx,[rdi+OPA_WT]
    cmp ecx,[rdi+OPA_WT1]
    jne .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,[rdi+OPA_M1]
    jne .r
    mov eax,[rdi+OPA_WSTRIDE]
    imul rax,rcx
    add rax,[rdi+OPA_W]
    cmp rax,[rdi+OPA_W1]
    sete al
    movzx eax,al
.r: ret

; the Q8_0 FFN of up to 15 rows: k_gemv_q8_swiglu_1w (gate and up Q8_0,
; K % 256 == 0)
p_glu_q8sw:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    jae .r
    cmp dword [rdi+OPA_WT1],WT_Q8_0
    jne .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret
; ... of 16 rows or more: gate and up each as p_q8hmma / p_q8imma
p_glu_q8hmma:
    cmp dword [rdi+OPA_WT1],WT_Q8_0
    jne p_no
    test dword [rdi+OPA_W1F],7
    jnz p_no
    jmp q8hmma_shape
p_glu_q8imma:
    cmp dword [rdi+OPA_WT1],WT_Q8_0
    jne p_no
    test dword [rdi+OPA_W1F],7
    jnz p_no
    jmp q8imma_shape

p_glu1:                                 ; kq_ffn_mv (and the Q8_1 SwiGLU: ff % 256)
    call glu_adjacent
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+OPA_M],255
    jnz .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,Q35_IMMA_K
    ja .r
    test dword [rdi+OPA_W],15
    jnz .r
    mov eax,1
.r: ret

p_glu1_apart:                           ; kq_mv_gguf twice: gate and up Q4_K
    xor eax,eax                         ; apart in the file, one token
    cmp dword [rdi+OPA_WT1],WT_Q4_K
    jne .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,[rdi+OPA_M1]
    jne .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,Q35_IMMA_K
    ja .r
    test dword [rdi+OPA_W],15
    jnz .r
    test dword [rdi+OPA_W1],15
    jnz .r
    call glu_adjacent                   ; adjacent: q_glu1's one GEMV
    xor eax,1
.r: ret

p_glu_kq:                               ; kq_ffn_pack
    call glu_adjacent
    test eax,eax
    jz .apart
    test dword [rdi+OPA_M],255
    jnz p_no
    mov edx,[rdi+OPA_WT]
    mov ecx,[rdi+OPA_M]
    shl ecx,1
    jmp p_kq_shape
.apart:                                 ; gate and up apart in the file: two
    mov ecx,[rdi+OPA_WT]                ; GEMMs of the same type and shape,
    cmp ecx,[rdi+OPA_WT1]               ; each 256-row aligned (kq_ffn_pack's
    jne p_no                            ; .two)
    mov ecx,[rdi+OPA_M]
    cmp ecx,[rdi+OPA_M1]
    jne p_no
    test ecx,255
    jnz p_no
    mov edx,[rdi+OPA_WT]
    call p_kq_shape                     ; gate's shape and alignment; r11 = entry
    test eax,eax
    jz .r
    mov rcx,[rdi+OPA_W1]                ; up's alignment
    test ecx,[r11+68]
    jnz p_no
.r: ret

p_delta_pf:                             ; k_delta128_prefill: B >= 16, hv a power of 2
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    mov ecx,[rdi+DTA_NV]
    lea edx,[rcx-1]
    test ecx,edx
    jnz .r
    mov eax,1
.r: ret

p_hd256:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],256
    sete al
    ret
p_hd128:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],128
    sete al
    ret

; k_flash256_qsa: B >= 9, head 256, the cache up to 4096 positions
p_qsa:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],256
    jne .r
    mov ecx,[rdi+OPA_ROWS]
    cmp ecx,9
    jb .r
    add ecx,[rsi+OC_START]
    cmp ecx,4096
    setbe al
.r: ret
; ... its form for 8 heads a KV head, unless B <= 80 and the cache ends by 128
p_qsa8:
    call p_qsa
    test eax,eax
    jz .r
    mov ecx,[rdi+ATA_NKV]
    shl ecx,3
    cmp ecx,[rdi+ATA_NH]
    jne p_no
    mov ecx,[rdi+OPA_ROWS]
    cmp ecx,80
    ja .r
    add ecx,[rsi+OC_START]
    cmp ecx,128
    jbe p_no
.r: ret
; past 4096 positions, k_flash256_half: B >= 16, head 256, position and B
; multiples of 16
p_flash:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],256
    jne .r
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    mov ecx,[rsi+OC_START]
    or ecx,[rdi+OPA_ROWS]
    test ecx,15
    jnz .r
    mov eax,1
.r: ret
p_attn_pf:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],256
    jne .r
    cmp dword [rdi+OPA_ROWS],16
    setae al
.r: ret
; the striped decode attention: at most 4 rows, from position 512 on (at
; the time the graph is recorded, as qwen35's)
p_stripes:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],256
    jne .r
    cmp dword [rdi+OPA_ROWS],4
    ja .r
    cmp dword [rsi+OC_START],512
    setae al
.r: ret

; ---------------------------------------------------------------------------
; writers: weights and activation forms
; ---------------------------------------------------------------------------
; prepare_imma_weights: k_q8_planar (W = the copy, W1 = the file's rows)
q_planar:
    QA64 0x00, [rsi+OPA_W]
    QA64 0x08, [rsi+OPA_W1]
    QA32 0x10, [rsi+OPA_K]
    QA32 0x14, [rsi+OPA_WSTRIDE]
    QGY [rsi+OPA_M]
    QGZ 1
    mov eax,[rsi+OPA_K]
    shr eax,8
    jmp q35_put

; emit_decode_quant: one row to Q8_1. When the reader is a one-matrix dp4a
; GEMV, qwen35 has written that GEMV's arguments first (emit_fast_gemv
; .try_q8_gemv), and this launch's bank holds them past its own
q_quant1:
    mov r9,[rsi+QTA_READER]
    test r9,r9
    jz .own
    mov r10,[rsi+QTA_READER+8]          ; its row
    lea rax,[rel q35_k_gemv_q8_dp4a]
    cmp [r10+PE_KERNEL],rax
    jne .own
    cmp dword [r10+PE_FUSE],0
    jne .own
    QA32 0x1c, [r9+OPA_K]
    QA32 0x20, [r9+OPA_WSTRIDE]
    QA32 0x24, [r9+OPA_ADD]
    mov qword [rel q35_args+0x28],0
.own:
    QA64 0x00, [rdx+OC_Q81]
    QA64 0x08, [rdx+OC_Q81_DS]
    QA64 0x10, [rsi+OPA_IN_VA]
    QA32 0x18, [rsi+OPA_K]
    QGY 1
    QGZ 1
    mov eax,[rsi+OPA_K]
    shr eax,8
    jmp q35_put

; emit_fast_gemv .imma_prep: a chunk's Q8 rows (k_quant_q8_batch)
q_quant8:
    QA64 0x00, [rdx+OC_Q8B]
    QA64 0x08, [rdx+OC_Q8B_SC]
    QA64 0x10, [rsi+OPA_IN_VA]
    mov rax,[rdx+OC_STATE]
    sub rax,8
    mov [rel q35_args+0x18],rax
    QA32 0x20, [rsi+OPA_K]
    QGY 1
    QGZ 1
    mov eax,[rsi+OPA_ROWS]
    add eax,127
    and eax,-128
    jmp q35_put

; kq_pack_gemm's quantizer: the Q8 rows, their scales and the XS sums
q_quantxs:
    QA64 0x00, [rdx+OC_Q8B]
    QA64 0x08, [rdx+OC_Q8B_SC]
    QA64 0x10, [rsi+OPA_IN_VA]
    mov rax,[rdx+OC_STATE]
    sub rax,8
    mov [rel q35_args+0x18],rax
    QA32 0x20, [rsi+OPA_K]
    QA64 0x28, [rdx+OC_Q8B_SS]
    QGY 1
    QGZ 1
    mov eax,[rsi+OPA_ROWS]
    add eax,127
    and eax,-128
    jmp q35_put

; ---------------------------------------------------------------------------
; embeddings, norms
; ---------------------------------------------------------------------------
; the token ids: a decode step's from the state block, a chunk's own
q35_ids:
    mov rax,[rdx+OC_STATE]
    cmp dword [rsi+OPA_ROWS],1
    je .r
    mov rax,[rdx+OC_IDS]
.r: ret

q_embed8:
    QA64 0x00, [rsi+OPA_W]
    QA64 0x08, [rsi+OPA_OUT_VA]
    call q35_ids
    mov [rel q35_args+0x10],rax
    QA32 0x18, [rsi+OPA_K]
    QA32 0x1c, [rsi+OPA_WSTRIDE]
    QGY [rsi+OPA_ROWS]
    QGZ 1
    mov eax,[rsi+OPA_K]
    shr eax,8
    jmp q35_put

; the legacy launch (one CTA a row)
q_embed:
    QA64 0x00, [rsi+OPA_W]
    QA64 0x10, [rsi+OPA_OUT_VA]
    call q35_ids
    mov [rel q35_args+0x18],rax
    mov eax,[rsi+OPA_K]
    mov [rel q35_args+0x20],rax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rel q35_args+0x28],rax
    QGY [rsi+OPA_ROWS]
    QGZ 1
    mov eax,1
    jmp q35_put

; emit_rmsnorm: x (NRF_LAST: the chunk's last row), w, y, dim, eps, 1/dim
q_norm_common:
    mov rax,[rsi+OPA_IN_VA]
    test dword [rsi+NRA_FLAGS],NRF_LAST
    jz .in
    mov r9d,[rdx+OC_CHUNK]
    dec r9d
    imul r9d,[rsi+OPA_K]
    lea rax,[rax+r9*4]
.in:
    mov [rel q35_args+0x00],rax
    QA64 0x08, [rsi+NRA_W]
    QA64 0x10, [rsi+OPA_OUT_VA]
    QA32 0x18, [rsi+OPA_K]
    QA32 0x1c, [rsi+NRA_EPS]
    mov eax,__float32__(1.0)
    movd xmm0,eax
    mov eax,[rsi+OPA_K]
    cvtsi2ss xmm1,rax
    divss xmm0,xmm1
    movd [rel q35_args+0x20],xmm0
    QGY 1
    QGZ 1
    ret
; one row, with its Q8_1 form (k_norm_quant256)
q_norm1:
    call q_norm_common
    QA64 0x28, [rdx+OC_Q81]
    QA64 0x30, [rdx+OC_Q81_DS]
    mov eax,1
    jmp q35_put
; B rows (k_rmsnorm_256), then grid_y = B
q_normb:
    call q_norm_common
    mov eax,[rsi+OPA_ROWS]
    call q35_put
    QGY [rsi+OPA_ROWS]
    ret

; ---------------------------------------------------------------------------
; projections
; ---------------------------------------------------------------------------
; the multi-projection GEMV (flags 4): this call's matrix and those of the
; 3 (qkv | z | alpha | beta) or 2 (q | k | v) calls after it, one input;
; the dp4a kernel reads the Q8_1 row (quant_multi_input: 0x70, 0x78)
q_mp4d:
    mov r9d,3
    mov r10d,1
    jmp q_mp
q_mp4p:
    mov r9d,3
    xor r10d,r10d
    jmp q_mp
q_mp3d:
    mov r9d,2
    mov r10d,1
    jmp q_mp
q_mp3p:
    mov r9d,2
    xor r10d,r10d
q_mp:
    test r10d,r10d
    jz .w
    QA64 0x70, [rdx+OC_Q81]
    QA64 0x78, [rdx+OC_Q81_DS]
.w: QA64 0x00, [rsi+OPA_W]
    QA64 0x08, [rsi+OPA_IN_VA]
    QA64 0x10, [rsi+OPA_OUT_VA]
    mov eax,[rsi+OPA_M]
    mov [rel q35_args+0x18],eax
    QA32 0x1c, [rsi+OPA_K]
    QA32 0x20, [rsi+OPA_WSTRIDE]
    mov dword [rel q35_args+0x24],4
    mov qword [rel q35_args+0x28],0
    QA64 0x30, [r8+OPA_W]
    QA64 0x38, [r8+OPA_OUT_VA]
    add eax,[r8+OPA_M]
    mov [rel q35_args+0x40],eax
    QA64 0x48, [r8+OPA_SIZE+OPA_W]
    QA64 0x50, [r8+OPA_SIZE+OPA_OUT_VA]
    add eax,[r8+OPA_SIZE+OPA_M]
    mov [rel q35_args+0x58],eax
    cmp r9d,3
    jne .t
    QA64 0x60, [r8+2*OPA_SIZE+OPA_W]
    QA64 0x68, [r8+2*OPA_SIZE+OPA_OUT_VA]
    add eax,[r8+2*OPA_SIZE+OPA_M]
.t: mov [rel q35_args+0x44],eax
    QGY 1
    QGZ 1
    add eax,3
    shr eax,2
    jmp q35_put

; ab_multi_mv: alpha (this call) and beta (the next) in one launch
q_ab_pair:
    QA64 0x00, [rsi+OPA_W]
    QA64 0x08, [rsi+OPA_IN_VA]
    QA64 0x10, [rsi+OPA_OUT_VA]
    mov eax,[rsi+OPA_M]
    mov [rel q35_args+0x18],eax
    QA32 0x1c, [rsi+OPA_K]
    QA32 0x20, [rsi+OPA_WSTRIDE]
    mov dword [rel q35_args+0x24],4
    mov qword [rel q35_args+0x28],0
    QA64 0x30, [r8+OPA_W]
    QA64 0x48, [r8+OPA_W]
    QA64 0x60, [r8+OPA_W]
    QA64 0x38, [r8+OPA_OUT_VA]
    QA64 0x50, [r8+OPA_OUT_VA]
    QA64 0x68, [r8+OPA_OUT_VA]
    add eax,[r8+OPA_M]
    mov [rel q35_args+0x40],eax
    mov [rel q35_args+0x58],eax
    mov [rel q35_args+0x44],eax
    QGY 1
    QGZ 1
    add eax,3
    shr eax,2
    jmp q35_put

; the one-matrix GEMVs' arguments (emit_fast_gemv): W, x, y, rows, K, row
; bytes, flags
q_gemv_args:
    QA64 0x00, [rsi+OPA_W]
    QA64 0x08, [rsi+OPA_IN_VA]
    QA64 0x10, [rsi+OPA_OUT_VA]
    QA32 0x18, [rsi+OPA_M]
    QA32 0x1c, [rsi+OPA_K]
    QA32 0x20, [rsi+OPA_WSTRIDE]
    QA32 0x24, [rsi+OPA_ADD]
    ret

; Q8_0, one token, on the Q8_1 row (.q8_has_imma: k_gemv_q8_dp4a)
q_q8dp:
    call q_gemv_args
    mov qword [rel q35_args+0x28],0
    QA64 0x70, [rdx+OC_Q81]
    QA64 0x78, [rdx+OC_Q81_DS]
    QGY 1
    QGZ 1
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    jmp q35_put

; Q8_0 on f32 rows (the planar copies, or the file's blocks): grid (rows/4, B)
q_gemv_q8:
    call q_gemv_args
    mov qword [rel q35_args+0x28],0
    QGY [rsi+OPA_ROWS]
    QGZ 1
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    jmp q35_put

; Q4_K, 2 rows or more: k_gemv_q4k_1w
q_gemv_q4k:
    call q_gemv_args
    QGY [rsi+OPA_ROWS]
    QGZ 1
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    jmp q35_put

; Q5_K / Q6_K, 2 rows or more: B = 4 or 2 with 256 rows or more take the
; batched kernels (grid y 1, 64 registers), the rest the row's
q_gemv_q5k:
    lea r10,[rel q35_k_gemv_q5k_b4]
    lea r11,[rel q35_k_gemv_q5k_b2]
    jmp q_gemv_bn
q_gemv_q6k:
    lea r10,[rel q35_k_gemv_q6k_b4]
    lea r11,[rel q35_k_gemv_q6k_b2]
q_gemv_bn:
    push rbx
    push r12
    mov rbx,r10
    mov r12,r11
    call q_gemv_args
    QGZ 1
    cmp dword [rsi+OPA_M],256
    jb .w1
    cmp dword [rsi+OPA_ROWS],4
    je .b4
    cmp dword [rsi+OPA_ROWS],2
    jne .w1
    mov rbx,r12
.b4:
    push rsi
    push r8
    mov rsi,rbx
    mov edx,64
    mov r11d,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call q35_retarget
    pop r8
    pop rsi
    QGY 1
    jmp .go
.w1:
    QGY [rsi+OPA_ROWS]
.go:
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    pop r12
    pop rbx
    jmp q35_put

; kq_mv_gguf: Q4_K / Q5_K GGUF blocks on the Q8_1 row (then grid_y = 1)
q_mvg:
    QA64 0x00, [rsi+OPA_OUT_VA]
    QA64 0x08, [rsi+OPA_W]
    QA64 0x10, [rdx+OC_Q81]
    QA64 0x18, [rdx+OC_Q81_DS]
    QA32 0x20, [rsi+OPA_M]
    mov eax,[rsi+OPA_K]
    shr eax,8
    mov [rel q35_args+0x24],eax
    QA32 0x28, [rsi+OPA_WSTRIDE]
    mov eax,[rsi+OPA_ADD]
    and eax,1
    mov [rel q35_args+0x2c],eax
    QGY 1
    QGZ 1
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    jmp q35_put

; .try_q6k_dec: Q6_K on the Q8_1 row (the grid as it stands)
q_q6mv:
    QA64 0x00, [rsi+OPA_OUT_VA]
    QA64 0x08, [rsi+OPA_W]
    QA64 0x10, [rdx+OC_Q81]
    QA32 0x18, [rsi+OPA_M]
    QA32 0x1c, [rsi+OPA_K]
    QA32 0x20, [rsi+OPA_WSTRIDE]
    QA32 0x24, [rsi+OPA_ADD]
    QA64 0x28, [rdx+OC_Q81_DS]
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    jmp q35_put

; kq_pack_gemm .gemm (rsi = OPA: M its rows, LDY, OUT_VA; rdx = context, rcx
; = the GEMM's QMD): the GGUF-block IMMA GEMM over the Q8 rows and their
; sums, stream-K when whole tiles would fill under 90% of the CTAs and the
; grid is under two waves (then its fixup), else tiles; grid_y = B after
q_kq35:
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
    QGZ 1
    mov edx,[rbx+OPA_WT]
    call kq_entry35
    mov r15,r11                         ; the table entry
    mov ebp,[rbx+OPA_LDY]               ; ldy (0: M)
    test ebp,ebp
    jnz .ld
    mov ebp,[rbx+OPA_M]
.ld:
    QA64 0x00, [rbx+OPA_OUT_VA]
    QA64 0x08, [rbx+OPA_W]
    QA64 0x10, [r12+OC_Q8B]
    QA64 0x18, [r12+OC_Q8B_SC]
    mov rax,[r12+OC_STATE]
    sub rax,8
    mov [rel q35_args+0x20],rax
    mov [rel q35_args+0x28],ebp
    QA32 0x2c, [rbx+OPA_K]
    QA32 0x30, [rbx+OPA_WSTRIDE]
    mov eax,[rbx+OPA_ADD]
    and eax,1
    mov [rel q35_args+0x34],eax
    QA64 0x38, [r12+OC_Q8B_SS]
    mov eax,[rbx+OPA_M]
    mov ecx,[r15+28]
    shr eax,cl
    mov [rel q35_args+0x44],eax
    mov r8d,eax                         ; tiles in M
    QA64 0x48, [r12+OC_FX]
    mov ecx,[r15+32]
    mov edx,1
    shl edx,cl
    dec edx
    add edx,[rbx+OPA_ROWS]
    shr edx,cl                          ; tiles in B
    mov esi,r8d
    imul esi,edx                        ; tiles
    xor r14d,r14d                       ; stream-K CTAs (0: tiles)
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
    shr eax,Q35_KQ_KSH
    imul eax,esi
    cmp r14d,eax
    cmova r14d,eax
    test r14d,r14d
    jnz .grid
    inc r14d
.grid:
    mov [rel q35_args+0x40],r14d
    QGY r8d
    mov eax,edx                         ; grid (tiles in B, tiles in M)
    test r14d,r14d
    jz .launch
    mov eax,r14d                        ; stream-K: grid (CTAs, 1)
    QGY 1
.launch:
    mov rcx,r13
    call q35_put
    test r14d,r14d
    jz .done
    cmp qword [r15+56],0
    je .done
    ; the fixup: the CTA that finished a tile adds the partials
    mov rsi,[r15+56]
    mov edx,56
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    call q35_new
    test rax,rax
    jz .done
    mov r13,rax
    QA64 0x00, [rbx+OPA_OUT_VA]
    QA64 0x08, [r12+OC_FX]
    mov rax,[r12+OC_STATE]
    sub rax,8
    mov [rel q35_args+0x10],rax
    mov [rel q35_args+0x18],ebp
    mov eax,[rbx+OPA_K]
    shr eax,6
    mov [rel q35_args+0x1c],eax
    mov eax,[rbx+OPA_M]
    shr eax,6
    mov [rel q35_args+0x20],eax
    mov [rel q35_args+0x24],r14d
    QGY 1
    mov eax,r14d
    mov rcx,r13
    call q35_put
.done:
    QGY [rbx+OPA_ROWS]
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

q35_kq:
    jmp q_kq35

; ab_pack_gemm: alpha | beta as one GEMM of 2 M rows into the scratch (a3),
; which the chunk's DELTA reads (q_delta_pf: ab_src)
q_ab_kq:
    push rdi
    push rsi
    push rcx
    lea rdi,[rel q35_opa]
    mov ecx,OPA_SIZE
    rep movsb
    pop rcx
    pop rsi
    pop rdi
    lea rsi,[rel q35_opa]
    mov eax,[rsi+OPA_M]
    shl eax,1
    mov [rsi+OPA_M],eax
    mov [rsi+OPA_LDY],eax
    mov rax,[rsi+OPA_A3_VA]
    mov [rsi+OPA_OUT_VA],rax
    mov [rel ab_src],rax
    jmp q_kq35

; The Q8_0 GEMMs of a chunk (emit_fast_gemv .try_q8), (rsi = OPA: W the
; planar copy, W0F the file's blocks, IN_VA, OUT_VA, M, K, WSTRIDE, ADD,
; ROWS; rdx = context; rcx = the launch's QMD, retargeted here).
; q8_imma: the 64x128 tiles when they make 40 or more, else the 64x64 tiles
; above 192 rows or 1024 matrix rows, else the 16x16 split-K tiles
q8_imma:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r13,rcx
    QA64 0x00, [rbx+OPA_OUT_VA]
    QA64 0x08, [rbx+OPA_W]
    QA64 0x10, [rdx+OC_Q8B]
    QA64 0x18, [rdx+OC_Q8B_SC]
    mov rax,[rdx+OC_STATE]
    sub rax,8
    mov [rel q35_args+0x20],rax
    mov eax,[rbx+OPA_M]
    mov [rel q35_args+0x28],eax
    shr eax,6
    mov [rel q35_gy],eax                ; M / 64
    QA32 0x2c, [rbx+OPA_K]
    QA32 0x30, [rbx+OPA_WSTRIDE]
    QA32 0x34, [rbx+OPA_ADD]
    mov r12d,[rbx+OPA_ROWS]
    add r12d,127
    shr r12d,7                          ; 128-row tiles of B
    imul eax,r12d
    cmp eax,40
    jae .t128
    cmp dword [rbx+OPA_ROWS],192
    ja .t64
    cmp dword [rbx+OPA_M],1024
    ja .t64
    lea rsi,[rel q35_k_gemm_imma_16x16_sk4_q8_0]
    mov edx,64
    mov r11d,0x2400
    mov r8d,128
    mov r12d,[rbx+OPA_M]
    shr r12d,4
    mov eax,[rbx+OPA_ROWS]
    add eax,15
    shr eax,4
    mov [rel q35_gy],eax
    jmp .go
.t64:
    lea rsi,[rel q35_k_gemm_imma_q8_0]
    mov edx,80
    mov r11d,0x4800
    mov r8d,256
    mov r12d,[rbx+OPA_ROWS]
    add r12d,63
    shr r12d,6
    jmp .go
.t128:
    lea rsi,[rel q35_k_gemm_imma_64x128_q8_0]
    mov edx,128
    mov r11d,0x7800
    mov r8d,256
.go:
    mov rcx,r13
    mov r9d,17
    mov r10d,8192
    call q35_retarget
    mov eax,r12d
    mov rcx,r13
    call q35_put
    mov rsi,rbx
    pop r13
    pop r12
    pop rbx
    ret

; q8_hmma: the FP16 HMMA GEMM on the file's blocks, f32 rows
q8_hmma:
    push rbx
    mov rbx,rsi
    QA64 0x00, [rbx+OPA_OUT_VA]
    QA64 0x08, [rbx+OPA_W0F]
    QA64 0x10, [rbx+OPA_IN_VA]
    mov qword [rel q35_args+0x18],0
    QA32 0x20, [rbx+OPA_M]
    QA32 0x24, [rbx+OPA_K]
    QA32 0x28, [rbx+OPA_WSTRIDE]
    QA32 0x2c, [rbx+OPA_ADD]
    QA32 0x30, [rbx+OPA_ROWS]
    mov eax,[rbx+OPA_ROWS]
    add eax,63
    shr eax,6
    mov [rel q35_gy],eax
    QGZ 1
    push rcx
    lea rsi,[rel q35_k_gemm_q8_0_hmma_sm86]
    mov edx,128
    mov r11d,0x4000
    mov r8d,128
    mov r9d,17
    mov r10d,4096
    call q35_retarget
    pop rcx
    mov eax,[rbx+OPA_M]
    shr eax,6
    call q35_put
    mov rsi,rbx
    pop rbx
    ret

q_q8imma:
    jmp q8_imma
q_q8hmma:
    jmp q8_hmma

; ---------------------------------------------------------------------------
; gate | up and SwiGLU
; ---------------------------------------------------------------------------
; the Q8_0 FFN of up to 15 rows: gate and up rows as the file has them
q_glu_q8sw:
    QA64 0x00, [rsi+OPA_W0F]
    QA64 0x08, [rsi+OPA_IN_VA]
    QA64 0x10, [rsi+OPA_OUT_VA]
    QA32 0x18, [rsi+OPA_M]
    QA32 0x1c, [rsi+OPA_K]
    QA32 0x20, [rsi+OPA_WSTRIDE]
    QA64 0x28, [rsi+OPA_W1F]
    QGY [rsi+OPA_ROWS]
    QGZ 1
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    jmp q35_put

; the Q8_0 FFN of a chunk: gate into the scratch (a3), up into the output,
; each the GEMM its row picks (the IMMA GEMMs, or HMMA), then the legacy
; SwiGLU in place (up * silu(gate))
q_glu_q8mm:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov rdi,rbx
    call p_glu_q8imma                   ; the IMMA row's choice: its predicate
    cmp dword [rbx+OPA_WLAY],LAY_Q8PLANAR ; and the planar rows it reads
    je .lay
    xor eax,eax
.lay:
    mov r14d,eax
    lea rdi,[rel q35_opa]
    mov rsi,rbx
    mov ecx,OPA_SIZE
    rep movsb
    lea rsi,[rel q35_opa]
    mov rax,[rbx+OPA_A3_VA]
    mov [rsi+OPA_OUT_VA],rax
    mov dword [rsi+OPA_ADD],0
    mov rdx,r12
    mov rcx,r13
    call .gemm
    ; up
    lea rsi,[rel q35_k_gemm_q8_0_hmma_sm86]
    mov edx,128
    mov ecx,0x4000
    mov r8d,128
    mov r9d,17
    mov r10d,4096
    call q35_new
    test rax,rax
    jz .r
    lea rsi,[rel q35_opa]
    mov rcx,[rbx+OPA_W1]
    mov [rsi+OPA_W],rcx
    mov rcx,[rbx+OPA_W1F]
    mov [rsi+OPA_W0F],rcx
    mov rcx,[rbx+OPA_OUT_VA]
    mov [rsi+OPA_OUT_VA],rcx
    mov rdx,r12
    mov rcx,rax
    call .gemm
    ; SwiGLU (32 threads, 64 registers)
    lea rsi,[rel q35_k_swiglu]
    mov edx,64
    mov ecx,0x400
    mov r8d,32
    mov r9d,9
    mov r10d,4096
    call q35_new
    test rax,rax
    jz .r
    mov rcx,rax
    QA64 0x00, [rbx+OPA_OUT_VA]
    QA64 0x08, [rbx+OPA_A3_VA]
    QA64 0x10, [rbx+OPA_OUT_VA]
    mov eax,[rbx+OPA_M]
    mov [rel q35_args+0x18],rax
    mov [rel q35_args+0x20],rax
    QGY [rbx+OPA_ROWS]
    add eax,31
    shr eax,5
    call q35_put
.r: pop r14
    pop r13
    pop r12
    pop rbx
    ret
.gemm:
    test r14d,r14d
    jnz q8_imma
    jmp q8_hmma

; kq_ffn_mv: gate | up as one GEMV into the scratch (a3), then the SwiGLU
; that also writes the down projection's Q8_1 row
q_glu1:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    QA64 0x00, [rbx+OPA_A3_VA]
    QA64 0x08, [rbx+OPA_W]
    QA64 0x10, [r12+OC_Q81]
    QA64 0x18, [r12+OC_Q81_DS]
    mov eax,[rbx+OPA_M]
    add eax,eax
    mov [rel q35_args+0x20],eax
    mov ecx,[rbx+OPA_K]
    shr ecx,8
    mov [rel q35_args+0x24],ecx
    QA32 0x28, [rbx+OPA_WSTRIDE]
    mov dword [rel q35_args+0x2c],0
    QGY 1
    QGZ 1
    add eax,3
    shr eax,2
    mov rcx,r13
    call q35_put
    lea rdi,[r13+1024]
    lea rsi,[rel q35_k_swiglu_q8_1_vec]
    mov edx,32
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    call ops_qmd_x
    QA64 0x00, [r12+OC_Q81]
    QA64 0x08, [r12+OC_Q81_DS]
    mov rax,[rbx+OPA_A3_VA]
    mov ecx,[rbx+OPA_M]
    lea rdx,[rax+rcx*4]
    mov [rel q35_args+0x10],rdx         ; up
    mov [rel q35_args+0x18],rcx         ; H
    mov [rel q35_args+0x20],rax         ; gate
    QA64 0x28, [rbx+OPA_OUT_VA]
    shr ecx,8
    mov eax,ecx
    lea rcx,[r13+1024]
    call q35_put
    pop r13
    pop r12
    pop rbx
    ret

; gate and up apart in the file, one token (kq_mv_gguf twice): gate into
; the scratch, up into the output, both on the Q8_1 x, then the SwiGLU in
; place (the down projection quantizes its own x)
q_glu1_apart:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    QA64 0x00, [rbx+OPA_A3_VA]
    QA64 0x08, [rbx+OPA_W]
    QA64 0x10, [r12+OC_Q81]
    QA64 0x18, [r12+OC_Q81_DS]
    mov eax,[rbx+OPA_M]
    mov [rel q35_args+0x20],eax
    mov ecx,[rbx+OPA_K]
    shr ecx,8
    mov [rel q35_args+0x24],ecx
    QA32 0x28, [rbx+OPA_WSTRIDE]
    mov dword [rel q35_args+0x2c],0
    QGY 1
    QGZ 1
    add eax,3
    shr eax,2
    mov rcx,r13
    call q35_put
    lea rsi,[rel q35_k_mv_q4kg]
    mov edx,96
    mov ecx,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call q35_new
    test rax,rax
    jz .r
    mov rcx,rax
    QA64 0x00, [rbx+OPA_OUT_VA]
    QA64 0x08, [rbx+OPA_W1]
    QGY 1
    QGZ 1
    mov eax,[rbx+OPA_M]
    add eax,3
    shr eax,2
    call q35_put
    lea rsi,[rel q35_k_swiglu]
    mov edx,64
    mov ecx,0x400
    mov r8d,32
    mov r9d,9
    mov r10d,4096
    call q35_new
    test rax,rax
    jz .r
    mov rcx,rax
    QA64 0x00, [rbx+OPA_OUT_VA]
    QA64 0x08, [rbx+OPA_A3_VA]
    QA64 0x10, [rbx+OPA_OUT_VA]
    mov eax,[rbx+OPA_M]
    mov [rel q35_args+0x18],rax
    mov [rel q35_args+0x20],rax
    QGY 1
    add eax,31
    shr eax,5
    call q35_put
.r: pop r13
    pop r12
    pop rbx
    ret

; kq_ffn_pack: gate | up as one GEMM (M = 2 H, rows 2 H apart) into the
; scratch, then the SwiGLU that writes the down projection's Q8 rows and sums
q_glu_kq:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    push rdi
    push rcx
    lea rdi,[rel q35_opa]
    mov ecx,OPA_SIZE
    rep movsb
    mov rdi,rbx
    call glu_adjacent
    mov r14d,eax                        ; 1: Gate | Up as one M = 2H GEMM
    pop rcx
    pop rdi
    lea rsi,[rel q35_opa]
    mov eax,[rbx+OPA_M]
    add eax,eax
    mov [rsi+OPA_LDY],eax               ; [B, 2H] rows either way
    test r14d,r14d
    jz .gate
    mov [rsi+OPA_M],eax
.gate:
    mov rax,[rbx+OPA_A3_VA]
    mov [rsi+OPA_OUT_VA],rax
    mov dword [rsi+OPA_ADD],0
    mov rdx,r12
    call q_kq35
    test r14d,r14d
    jnz .swiglu
    ; apart in the file: up's GEMM into the rows' second half
    lea rsi,[rel q35_opa]
    mov rax,[rbx+OPA_W1]
    mov [rsi+OPA_W],rax
    mov eax,[rbx+OPA_M]
    shl rax,2
    add [rsi+OPA_OUT_VA],rax
    mov edx,[rbx+OPA_WT]
    call kq_entry35
    test r11,r11
    jz .r
    mov rsi,[r11+8]                     ; the entry's GEMM
    mov edx,128
    mov ecx,0x7C00
    mov r8d,256
    mov r9d,17
    mov r10d,8192
    call q35_new
    test rax,rax
    jz .r
    mov rcx,rax
    lea rsi,[rel q35_opa]
    mov rdx,r12
    call q_kq35
.swiglu:
    lea rsi,[rel q35_k_swiglu_quant_q8_xs_batch]
    mov edx,48
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    call q35_new
    test rax,rax
    jz .r
    mov rcx,rax
    QA64 0x00, [r12+OC_Q8B]
    QA64 0x08, [r12+OC_Q8B_SC]
    QA64 0x10, [rbx+OPA_A3_VA]
    mov rax,[r12+OC_STATE]
    sub rax,8
    mov [rel q35_args+0x18],rax
    QA32 0x20, [rbx+OPA_M]
    QA64 0x28, [r12+OC_Q8B_SS]
    QGY 1
    QGZ 1
    mov eax,[rbx+OPA_ROWS]
    add eax,127
    and eax,-128
    call q35_put
    QGY [rbx+OPA_ROWS]
.r: add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; the Q4_K FFN of 2 to 15 rows: gate GEMV into the scratch, up GEMV into the
; output, the legacy SwiGLU in place
q_glu_small:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    QA64 0x00, [rbx+OPA_W]
    QA64 0x08, [rbx+OPA_IN_VA]
    QA64 0x10, [rbx+OPA_A3_VA]
    QA32 0x18, [rbx+OPA_M]
    QA32 0x1c, [rbx+OPA_K]
    QA32 0x20, [rbx+OPA_WSTRIDE]
    mov dword [rel q35_args+0x24],0
    QGY [rbx+OPA_ROWS]
    QGZ 1
    mov eax,[rbx+OPA_M]
    add eax,3
    shr eax,2
    mov rcx,r13
    call q35_put
    lea rsi,[rel q35_k_gemv_q4k_1w]
    mov edx,48
    mov ecx,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call q35_new
    test rax,rax
    jz .r
    mov rcx,rax
    QA64 0x00, [rbx+OPA_W1]
    QA64 0x10, [rbx+OPA_OUT_VA]
    QGY [rbx+OPA_ROWS]
    QGZ 1
    mov eax,[rbx+OPA_M]
    add eax,3
    shr eax,2
    call q35_put
    lea rsi,[rel q35_k_swiglu]
    mov edx,64
    mov ecx,0x400
    mov r8d,32
    mov r9d,9
    mov r10d,4096
    call q35_new
    test rax,rax
    jz .r
    mov rcx,rax
    QA64 0x00, [rbx+OPA_OUT_VA]
    QA64 0x08, [rbx+OPA_A3_VA]
    QA64 0x10, [rbx+OPA_OUT_VA]
    mov eax,[rbx+OPA_M]
    mov [rel q35_args+0x18],rax
    mov [rel q35_args+0x20],rax
    QGY [rbx+OPA_ROWS]
    add eax,31
    shr eax,5
    call q35_put
.r: pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Gated DeltaNet
; ---------------------------------------------------------------------------
; the causal conv4 of q|k|v, SiLU, q/k L2 norm
q_conv:
    QA64 0x00, [rsi+OPA_IN_VA]
    QA64 0x08, [rsi+OPA_W]
    QA64 0x10, [rsi+CVA_STATE]
    QA64 0x18, [rsi+OPA_OUT_VA]          ; q
    QA64 0x20, [rsi+OPA_IN2_VA]          ; k
    QA64 0x28, [rsi+OPA_A3_VA]           ; v
    QA32 0x30, [rsi+OPA_M]               ; conv width
    mov eax,[rsi+CVA_NQK]
    shl eax,7
    mov [rel q35_args+0x34],eax          ; key width
    mov eax,[rsi+CVA_NV]
    shl eax,7
    mov [rel q35_args+0x38],eax          ; value width
    QA32 0x3c, [rsi+CVA_NQK]
    QA32 0x40, [rsi+OPA_ROWS]
    QA32 0x44, [rsi+CVA_EPS]
    mov eax,[rsi+OPA_ROWS]
    add eax,15
    shr eax,4
    mov [rel q35_gy],eax
    QGZ 1
    mov eax,[rsi+OPA_M]
    shr eax,7
    jmp q35_put

; the gated delta rule, a token at a time
q_delta:
    mov qword [rel ab_src],0
    QA64 0x00, [rsi+OPA_IN_VA]           ; q
    QA64 0x08, [rsi+OPA_IN2_VA]          ; k
    QA64 0x10, [rsi+OPA_A3_VA]           ; v
    QA64 0x18, [rsi+OPA_A3_VA+8]         ; alpha
    QA64 0x20, [rsi+OPA_A3_VA+16]        ; beta
    QA64 0x28, [rsi+OPA_W]               ; A
    QA64 0x30, [rsi+OPA_W2]              ; dt bias
    QA64 0x38, [rsi+DTA_STATE]
    QA64 0x40, [rsi+OPA_OUT_VA]
    QA32 0x48, [rsi+DTA_NQK]
    QA32 0x4c, [rsi+DTA_NV]
    mov eax,[rsi+DTA_NV]
    shl eax,7
    mov [rel q35_args+0x50],eax
    QA32 0x54, [rsi+OPA_ROWS]
    QGY 1
    QGZ 1
    shr eax,2
    jmp q35_put

; a chunk's gates (alpha | beta rows of one GEMM when q_ab_kq made them),
; then the chunked rule
q_delta_pf:
    push rbx
    push r13
    sub rsp,8
    mov rbx,rsi
    mov r13,rcx
    QA64 0x00, [rbx+OPA_A3_VA+8]         ; alpha
    QA64 0x08, [rbx+OPA_A3_VA+16]        ; beta
    QA64 0x10, [rbx+OPA_W]
    QA64 0x18, [rbx+OPA_W2]
    mov eax,[rbx+OPA_ROWS]
    imul eax,[rbx+DTA_NV]
    mov [rel q35_args+0x20],eax
    mov ecx,[rbx+DTA_NV]
    dec ecx
    mov [rel q35_args+0x24],ecx
    mov rcx,[rel ab_src]
    mov [rel q35_args+0x28],rcx
    mov qword [rel ab_src],0
    QGY 1
    QGZ 1
    add eax,127
    shr eax,7
    mov rcx,r13
    call q35_put
    lea rdi,[r13+1024]
    lea rsi,[rel q35_k_delta128_prefill]
    mov edx,128
    mov ecx,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call ops_qmd_x
    QA64 0x00, [rbx+OPA_IN_VA]
    QA64 0x08, [rbx+OPA_IN2_VA]
    QA64 0x10, [rbx+OPA_A3_VA]
    QA64 0x18, [rbx+OPA_A3_VA+8]
    QA64 0x20, [rbx+OPA_A3_VA+16]
    QA64 0x28, [rbx+DTA_STATE]
    QA64 0x30, [rbx+OPA_OUT_VA]
    QA32 0x38, [rbx+DTA_NQK]
    QA32 0x3c, [rbx+DTA_NV]
    mov eax,[rbx+DTA_NV]
    shl eax,7
    mov [rel q35_args+0x40],eax
    QA32 0x44, [rbx+OPA_ROWS]
    QGY 1
    QGZ 1
    shr eax,5                           ; value width / 32
    lea rcx,[r13+1024]
    call q35_put
    add rsp,8
    pop r13
    pop rbx
    ret

; per head: rmsnorm(o) * w * silu(z)
q_gnorm:
    QA64 0x00, [rsi+OPA_IN_VA]
    QA64 0x08, [rsi+OPA_W]
    QA64 0x10, [rsi+OPA_IN2_VA]
    QA64 0x18, [rsi+OPA_OUT_VA]
    QA32 0x20, [rsi+OPA_M]
    QA32 0x24, [rsi+GNA_EPS]
    QGY [rsi+OPA_ROWS]
    QGZ 1
    mov eax,[rsi+OPA_M]
    xor edx,edx
    div dword [rsi+GNA_HDIM]
    jmp q35_put

; ---------------------------------------------------------------------------
; gated attention
; ---------------------------------------------------------------------------
; q/k norm, partial NeoX RoPE from the per-run angles, K/V (FP16) stored;
; q (de-interleaved from its gate) to OUT
q_rope:
    QA64 0x00, [rsi+OPA_IN_VA]           ; q|gate
    QA64 0x08, [rsi+OPA_IN2_VA]          ; k
    QA64 0x10, [rsi+OPA_A3_VA]           ; v
    QA64 0x18, [rsi+OPA_OUT_VA]          ; q
    QA64 0x20, [rsi+ATA_KCACHE]
    QA64 0x28, [rsi+ATA_VCACHE]
    QA64 0x30, [rsi+ATA_QNORM]
    QA64 0x38, [rsi+ATA_KNORM]
    QA64 0x40, [rsi+ATA_COS]
    QA64 0x48, [rdx+OC_STATE]
    QA32 0x50, [rsi+ATA_NH]
    QA32 0x54, [rsi+ATA_NKV]
    QA32 0x58, [rsi+ATA_HDIM]
    QA32 0x5c, [rsi+ATA_ROT]
    QA32 0x60, [rsi+ATA_EPS]
    mov eax,__float32__(1.0)
    movd xmm0,eax
    mov eax,[rsi+ATA_HDIM]
    cvtsi2ss xmm1,rax
    divss xmm0,xmm1
    movd [rel q35_args+0x64],xmm0
    QA32 0x68, [rdx+OC_ROPE_STEP]
    QA32 0x6c, [rsi+OPA_ROWS]
    QGY [rsi+OPA_ROWS]
    QGZ 1
    mov eax,[rsi+ATA_NKV]
    add eax,eax
    add eax,[rsi+ATA_NH]
    jmp q35_put

; the attention launches' arguments: q, K, V, the q|gate rows, out, state,
; heads, the GQA shift, 1/sqrt(head_dim)
q_attn_common:
    QA64 0x00, [rsi+OPA_IN_VA]
    QA64 0x08, [rsi+ATA_KCACHE]
    QA64 0x10, [rsi+ATA_VCACHE]
    QA64 0x18, [rsi+OPA_IN2_VA]
    QA64 0x20, [rsi+OPA_OUT_VA]
    QA64 0x28, [rdx+OC_STATE]
    QA32 0x30, [rsi+ATA_NH]
    QA32 0x34, [rsi+ATA_NKV]
    push rdx
    mov eax,[rsi+ATA_NH]
    xor edx,edx
    div dword [rsi+ATA_NKV]
    pop rdx
    bsf eax,eax
    mov [rel q35_args+0x38],eax
    mov eax,[rsi+ATA_HDIM]
    cvtsi2ss xmm0,rax
    sqrtss xmm0,xmm0
    mov eax,__float32__(1.0)
    movd xmm1,eax
    divss xmm1,xmm0
    movd [rel q35_args+0x3c],xmm1
    ret
q_attn_vec:
    call q_attn_common
    QGY [rsi+OPA_ROWS]
    QGZ 1
    mov eax,[rsi+ATA_NH]
    jmp q35_put
q_attn_pf:
    call q_attn_common
    QA32 0x40, [rsi+OPA_ROWS]
    mov eax,[rsi+OPA_ROWS]
    add eax,15
    shr eax,4
    mov [rel q35_gy],eax
    QGZ 1
    mov eax,[rsi+ATA_NH]
    jmp q35_put
q_flash:
    call q_flash_args
    mov eax,[rsi+OPA_ROWS]
    add eax,15
    shr eax,4
    mov [rel q35_gy],eax
    QGZ 4
    mov eax,[rsi+ATA_NH]
    jmp q35_put
; B, the q and k / v row widths, the first position
q_flash_args:
    call q_attn_common
    QA32 0x40, [rsi+OPA_ROWS]
    mov eax,[rsi+ATA_NH]
    imul eax,[rsi+ATA_HDIM]
    mov [rel q35_args+0x44],eax
    mov eax,[rsi+ATA_NKV]
    imul eax,[rsi+ATA_HDIM]
    mov [rel q35_args+0x48],eax
    QA32 0x4c, [rdx+OC_START]
    ret
; ... 8 rows a tile, and no plan (0x50): a launch per head, or per KV head
q_qsa:
    call q_qsa_args
    QGZ 4
    mov eax,[rsi+ATA_NH]
    jmp q35_put
q_qsa8:
    call q_qsa_args
    QGZ 1
    mov eax,[rsi+ATA_NKV]
    jmp q35_put
q_qsa_args:
    call q_flash_args
    mov qword [rel q35_args+0x50],0
    mov eax,[rsi+OPA_ROWS]
    add eax,7
    shr eax,3
    mov [rel q35_gy],eax
    ret
; the striped decode attention (8 stripes, the v rows as their scratch),
; then the merge on the same arguments
q_stripes:
    push rbx
    push r13
    sub rsp,8
    mov rbx,rsi
    mov r13,rcx
    call q_attn_common
    QA64 0x40, [rbx+OPA_A3_VA]
    QGY [rbx+OPA_ROWS]
    QGZ 8
    mov eax,[rbx+ATA_NH]
    mov rcx,r13
    call q35_put
    lea rdi,[r13+1024]
    lea rsi,[rel q35_k_attn_merge_stripes]
    mov edx,40
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    call ops_qmd_x
    QGY [rbx+OPA_ROWS]
    QGZ 1
    mov eax,[rbx+ATA_NH]
    lea rcx,[r13+1024]
    call q35_put
    add rsp,8
    pop r13
    pop rbx
    ret

; emit_argmax: per-CTA maxima into the scratch (a3), then the token at state + 12
q_argmax:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    QA64 0x00, [rbx+OPA_IN_VA]
    QA64 0x08, [rbx+OPA_A3_VA]
    QA32 0x10, [rbx+OPA_M]
    QGY 1
    QGZ 1
    mov eax,128
    mov rcx,r13
    call q35_put
    lea rdi,[r13+1024]
    lea rsi,[rel q35_k_argmax_fast_p2]
    mov edx,32
    mov ecx,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call ops_qmd_x
    QA64 0x00, [rbx+OPA_A3_VA]
    mov rax,[r12+OC_STATE]
    add rax,12
    mov [rel q35_args+0x08],rax
    mov dword [rel q35_args+0x10],128
    mov eax,1
    lea rcx,[r13+1024]
    call q35_put
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; The family's host-side contracts (ops_pack.asm's pack_* for FAM_QWEN35)
; ---------------------------------------------------------------------------
; decode graphs: qwen35 records its decode graph again for long contexts
; (DECODE_LONG_POSITION: 1024 on SM86)
q35_regime:
    xor eax,eax
    cmp edi,1024
    setae al
    ret

; the state block: +0 token, +4 position, +8 B, +12 the token out
q35_state:
    mov [rdi],esi
    mov [rdi+4],edx
    mov [rdi+8],ecx
    ret

; the activation forms (in one buffer: PF_SHARE_Q81) and one buffer per
; activation (PF_ONE_ACTS), as qwen35 keeps them
q35_forms:
    mov eax,FMT_Q8_1 | FMT_Q8 | PF_SHARE_Q81 | PF_ONE_ACTS
    ret

; q35_derive(rdi = tensor record) -> eax = LAY_Q8PLANAR, rdx = bytes: a layer
; matrix in Q8_0 with K <= 4096 and K % 256 == 0 (prepare_imma_weights)
q35_derive:
    xor eax,eax
    cmp dword [rdi+TR_TYPE],WT_Q8_0
    jne .r
    mov rcx,[rdi+TR_NE0]
    cmp rcx,4096
    ja .r
    test ecx,255
    jnz .r
    cmp dword [rdi+TR_NLEN],4
    jb .r
    mov rcx,[rdi+TR_NAME]
    cmp dword [rcx],'blk.'
    jne .r
    mov eax,[rdi+TR_SRCSTR]
    mov rdx,[rdi+TR_NE1]
    imul rdx,rax
    mov eax,LAY_Q8PLANAR
.r: ret

; q35_aside(edi = 1 | 0): the argument buffer kept aside while the runtime
; records a graph qwen35 does not, and put back after
q35_aside:
    push rsi
    push rdi
    push rcx
    test edi,edi
    jz .back
    lea rsi,[rel q35_args]
    lea rdi,[rel q35_kept]
    mov ecx,(256 + 8) / 8
    rep movsq
    mov dword [rel q35_set_aside],1
    jmp .r
.back:
    cmp dword [rel q35_set_aside],0
    je .r
    lea rsi,[rel q35_kept]
    lea rdi,[rel q35_args]
    mov ecx,(256 + 8) / 8
    rep movsq
    mov dword [rel q35_set_aside],0
.r: pop rcx
    pop rdi
    pop rsi
    ret

section .bss
alignb 16
q35_args:       resb 256                ; qwen35's args
q35_gy:         resd 1                  ; its grid_y
q35_gz:         resd 1                  ; its grid_z (right after: q35_aside copies them)
alignb 16
q35_kept:       resb 256 + 8
q35_opa:        resb OPA_SIZE
alignb 8
ab_src:         resq 1                  ; q_ab_kq's rows for the next DELTA, or 0
q35_set_aside:  resd 1
section .text
