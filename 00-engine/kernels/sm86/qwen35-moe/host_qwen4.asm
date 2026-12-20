; ============================================================================
; host_qwen4.asm - Qwen4-35B-A3B (qwen4exp) Host Orchestration:
;   - GGUF metadata & tensor setup (HC, PLE, split QKV/Gate, Beta/Alpha, MTP)
;   - CPU 64-bit XOR N-gram hash + IQ4_NL 16-head gather from 11 GiB RAM shard
;   - 4-stream Hyper-Connection read/write graph emitters
;   - Layer-1 PLE / Engram GPU block emitter
; ============================================================================

section .rodata
align 16
iq4nl_lut_f32:
    dd -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0
    dd    1.0,   13.0,  25.0,  38.0,  53.0,  69.0,  89.0, 113.0
q4_inv_hc:      dd 0.25
q4_out_hc_norm: db 'output_hc_norm.weight',0
q4_out_hc_down: db 'output_hc_down.weight',0
q4_out_hc_up:   db 'output_hc_up.weight',0
q4_ple_key_nm:  db 'blk.1.ple_key.weight',0
q4_ple_val_nm:  db 'blk.1.ple_value.weight',0
q4_ple_nk_nm:   db 'blk.1.ple_norm_key.weight',0
q4_ple_nq_nm:   db 'blk.1.ple_norm_query.weight',0
q4_ple_nc_nm:   db 'blk.1.ple_norm_conv.weight',0
q4_ple_cv_nm:   db 'blk.1.ple_conv1d.weight',0
q4_k_nextn:     db 'nextn_predict_layers',0
q4_k_hcc:       db 'hyper_connection.count',0
q4_k_hclr:      db 'hyper_connection.low_rank',0
q4_k_ple_eos:   db 'ple.eos_token_id',0
q4_k_ple_mult:  db 'ple.layer_multipliers',0
q4_k_ple_off:   db 'ple.head_offsets',0
q4_k_ple_voc:   db 'ple.head_vocab_sizes',0
q4_suf_qkvg:    db 'attn_qkv_gate.weight',0
q4_suf_ba:      db 'ssm_beta_alpha.weight',0
q4_suf_hcan:    db 'hc_attn_norm.weight',0
q4_suf_hcadi:   db 'hc_attn_down_inject.weight',0
q4_suf_hcau:    db 'hc_attn_up.weight',0
q4_suf_hcfn:    db 'hc_ffn_norm.weight',0
q4_suf_hcfdi:   db 'hc_ffn_down_inject.weight',0
q4_suf_hcfu:    db 'hc_ffn_up.weight',0
q4_suf_idx_q:   db 'indexer.q_proj.weight',0
q4_suf_idx_k:   db 'indexer.k_proj.weight',0
q4_suf_idx_qn:  db 'indexer.q_norm.weight',0
q4_suf_idx_kn:  db 'indexer.k_norm.weight',0
q4_k_idx_topk:  db 'attention.indexer.top_k',0
q4_k_idx_heads: db 'attention.indexer.head_count',0
q4_k_idx_klen:  db 'attention.indexer.key_length',0
q4_idx_union_err: db 'error: sparse group union shared memory exceeds 48 KiB limit',10,0
q4_idx_sparse_err: db 'error: sparse QSA attention at n_kv >= 2052 requires --kv-fp16 (hdim=256, gqa=8)',10,0
q4_mtp_enorm:   db 'blk.40.nextn.enorm.weight',0
q4_mtp_hnorm:   db 'blk.40.nextn.hnorm.weight',0
q4_mtp_eh:      db 'blk.40.nextn.eh_proj.weight',0
q4_mtp_hcn:     db 'blk.40.nextn.hc_head_norm.weight',0
q4_mtp_hcd:     db 'blk.40.nextn.hc_head_down.weight',0
q4_mtp_hcu:     db 'blk.40.nextn.hc_head_up.weight',0

%ifdef PAGED_MTP
%ifndef PAGED_KV
    %error PAGED_MTP requires PAGED_KV
%endif
%endif
%ifndef MTP_K
%define MTP_K 1
%endif
%if MTP_K < 1 || MTP_K > 3
%error "MTP supports 1..3 proposals (four verify/restore slots)"
%endif
; SM120 runs the block-40 bridge in 512-token chunks on flash prefill (measured);
; SM86 keeps 64, not measured there.
%ifdef SASS_SM120
%define MTP_CHUNK 512
; The placeholder pair in mtp_after_forward assumes one prefill chunk fits one bridge batch.
%if CHUNK > MTP_CHUNK
%error "SM120 MTP bridge needs CHUNK <= MTP_CHUNK"
%endif
%else
%define MTP_CHUNK 64
%endif
; Hyper-connection reads are 8192 wide with few rows, so on SM120 four warps share
; a row. Not measured on SM86, which keeps one warp per row.
%ifdef SASS_SM120
%define HC_PREFER_4W 1
%else
%define HC_PREFER_4W 0
%endif
%ifdef GSQ_MMQ
%define MTP_VERIFY_QMDS 8192        ; per-row MMVQ, bounded by qmd_host
%define MTP_DRAFT_QMDS 128
%else
%define MTP_VERIFY_QMDS 4096
%define MTP_DRAFT_QMDS 64
%endif

section .bss
alignb 8
mtp_disabled:   resb 1
%ifdef GSQ_MMQ
gsq_mtp:        resb 1             ; explicit opt-in, including in test adapters
%endif
mtp_ready:      resb 1
mtp_verify_snap: resb 1
mtp_has_R:      resb 1
cur_gdn_idx:    resd 1
mtp_n_layers:   resq 1
mtp_enorm_t:    resq 1
mtp_hnorm_t:    resq 1
mtp_eh_t:       resq 1
mtp_hcn_t:      resq 1
mtp_hcd_t:      resq 1
mtp_hcu_t:      resq 1
mtp_pos:        resq 1
mtp_fwd_ids:    resq 1
mtp_fwd_n:      resd 1
mtp_q_head:     resd 1
mtp_q_tail:     resd 1
mtp_q_in:       resd 8
mtp_q_out:      resd 8
mtp_vtoks:      resd 4
ple_prev_snap:  resd 8
mtp_draft_rounds: resq 1
mtp_draft_acc:  resq 1
mtp_samp:       resd 4                  ; tokens drawn from the verified rows
mtp_rng:        resq 4                  ; rng_state after drawing each of them
mtp_q_sampled:  resb 1                  ; the queue holds drawn tokens (mtp_rng is valid)
mtp_sampling:   resb 1                  ; set by decode_and_sample: verify by sampling, not argmax
s_mtp_eh:       resq 1
s_mtp_R_last:   resq 1
s_mtp_R_next:   resq 1
s_mtp_R_save:   resq 1
s_mtp_R_snap:   resq 1
s_ple_snap:     resq 1
s_conv_snap:    resq 1
s_ssm_snap:     resq 1
mtp_verify_pool: resq 1
mtp_draft_pool0: resq 1
mtp_draft_pool1: resq 1
mtp_rst_pools:  resq 4
mtp_verify_cnt: resq 1
mtp_draft_cnt0: resq 1
mtp_draft_cnt1: resq 1
mtp_rst_cnts:   resq 4
mtp_graphs_ready: resb 1
mtp_pad_last:   resb 1          ; the last block-40 pair is a placeholder
mtp_draft_long: resb 1
mtp_verify_long: resb 1
mtp_draft_sparse: resb 1
mtp_verify_sparse: resb 1
alignb 8
hc_count:       resq 1
hc_lr:          resq 1
hc_dim:         resq 1
out_hc_norm:    resq 1
out_hc_down:    resq 1
out_hc_up:      resq 1
ple_key_t:      resq 1
ple_val_t:      resq 1
ple_nk_t:       resq 1
ple_nq_t:       resq 1
ple_nc_t:       resq 1
ple_conv_t:     resq 1
ple_eos_id:     resq 1
ple_mult:       resq 3
ple_offset:     resq 16
ple_vocab:      resq 16
ple_prev:       resd 2              ; [oldest (t-2), newest (t-1)], init -1
q4_inv_sqrt_dim: resd 1
alignb 8
; GPU buffers for Qwen4 (allocated in qwen4_alloc)
sR:             resq 1              ; [CHUNK, 4*dim] f32
sR_norm:        resq 1              ; [CHUNK, 4*dim] f32
s_hc_lo:        resq 1              ; [CHUNK, hc_lr] f32
s_hc_inj:       resq 1              ; [CHUNK, 4] f32
s_hc_gate:      resq 1              ; [CHUNK, 4*dim] f32
s_ple_emb:      resq 1              ; [CHUNK, dim] f32 (WC BAR-mapped!)
s_ple_key:      resq 1              ; [CHUNK, 4*dim] f32
s_ple_qry:      resq 1              ; [CHUNK, 4*dim] f32
s_ple_val:      resq 1              ; [CHUNK, dim] f32
s_ple_gated:    resq 1              ; [CHUNK, 4*dim] f32
s_ple_norm:     resq 1              ; [CHUNK, 4*dim] f32
s_ple_hist:     resq 1              ; [4*dim * 9] f32 (288 KiB)
; QSA Sparse Lightning Indexer state & scratch (SM86)
q4_has_indexer: resb 1
q4_step_sparse: resb 1
alignb 8
q4_idx_topk:    resq 1
q4_idx_max_pools: resq 1
q4_idx_state_bytes: resq 1
idx_raw_va:     resq 64             ; per-layer [max_seq, 128] f16
idx_pool_va:    resq 64             ; per-layer [idx_max_pools, 128] f16
s_idx_k:        resq 1              ; [CHUNK, 128] f32
s_idx_q:        resq 1              ; [CHUNK, 512] f32
s_idx_scores:   resq 1              ; [CHUNK, idx_max_pools] f32
s_idx_topk:     resq 1              ; [CHUNK, 512] i32
s_idx_grp_pools: resq 1             ; [CHUNK/8, 4096] i32
s_idx_grp_rmask: resq 1             ; [CHUNK/8, 4096] u32
s_idx_grp_n:    resq 1              ; [CHUNK/8] u32
alignb 64
ple_host_buf:   resd CHUNK * 2048   ; 4 MiB host staging for PLE gather

section .text
; Read a GGUF numeric array (U32/I32/U64/I64) into QWORD array.
; RDI = arch-suffix key, RSI = dst qword*, EDX = expected count
qwen4_read_u64_arr:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13d,edx
    call parameter_address
    test rax,rax
    jz bad_shape
    cmp dword [rax],9               ; GGUF_TYPE_ARRAY
    jne bad_shape
    mov ebx,[rax+4]                 ; element type
    mov rcx,[rax+8]                 ; length
    cmp rcx,r13
    jb bad_shape
    lea rsi,[rax+16]
    xor ecx,ecx
.lp:
    cmp ebx,10                      ; U64
    je .q64
    cmp ebx,11                      ; I64
    je .q64
    cmp ebx,4                       ; U32
    je .u32
    cmp ebx,5                       ; I32
    jne bad_shape
    movsxd rax,dword [rsi+rcx*4]
    jmp .st
.u32:
    mov eax,dword [rsi+rcx*4]
    jmp .st
.q64:
    mov rax,qword [rsi+rcx*8]
.st:
    mov [r12+rcx*8],rax
    inc ecx
    cmp ecx,r13d
    jb .lp
    pop r13
    pop r12
    pop rbx
    ret

; Called from graph_init when is_qwen4 == 1 (after nlayer, dim, etc. are read).
qwen4_init_meta:
    push rbx
%ifdef QWEN4_GSQ
    cmp byte [gsq_iq],0
    je .standard
%ifdef GSQ_MMQ
    cmp byte [gsq_mtp],0
    jne .standard
%endif
    ; Keep the compact, trunk-only IQ upload unless explicitly requested.
    mov byte [mtp_disabled],1
%ifndef GSQ_PACKED_K
%ifndef GSQ_MMQ
    mov byte [kq_gemm_off],1
%endif
%endif
.standard:
%endif
    ; Subtract in-file MTP blocks (nextn_predict_layers) from trunk nlayer
    lea rdi,[q4_k_nextn]
    call parameter
    mov [mtp_n_layers],rax
    cmp rax,[nlayer]
    jae bad_shape
    sub [nlayer],rax

    lea rdi,[q4_k_hcc]
    call parameter
    cmp rax,4
    jne bad_shape
    mov [hc_count],rax

    lea rdi,[q4_k_hclr]
    call parameter
    cmp rax,32
    jb bad_shape
    mov [hc_lr],rax

    mov rax,[dim]
    shl rax,2
    mov [hc_dim],rax

    ; Precompute 1.0 / sqrt(dim)
    cvtsi2ss xmm0,qword [dim]
    sqrtss xmm0,xmm0
    movss xmm1,[one]
    divss xmm1,xmm0
    movss [q4_inv_sqrt_dim],xmm1

    ; Read PLE metadata
    lea rdi,[q4_k_ple_eos]
    call parameter
    mov [ple_eos_id],rax

    lea rdi,[q4_k_ple_mult]
    lea rsi,[ple_mult]
    mov edx,3
    call qwen4_read_u64_arr

    lea rdi,[q4_k_ple_off]
    lea rsi,[ple_offset]
    mov edx,16
    call qwen4_read_u64_arr

    lea rdi,[q4_k_ple_voc]
    lea rsi,[ple_vocab]
    mov edx,16
    call qwen4_read_u64_arr
    xor ecx,ecx
.check_heads:
    mov rax,[ple_vocab+rcx*8]
    test rax,rax
    jz bad_shape
    add rax,[ple_offset+rcx*8]
    jc bad_shape
    cmp qword [ple_table_base],0
    je .next_range
    cmp rax,[ple_table_rows]
    ja bad_shape
.next_range:
    inc ecx
    cmp ecx,16
    jb .check_heads

    ; Output HC mixer tensors
    lea rdi,[q4_out_hc_norm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [out_hc_norm],rax
    lea rdi,[q4_out_hc_down]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [out_hc_down],rax
    lea rdi,[q4_out_hc_up]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [out_hc_up],rax

    ; Layer-1 PLE tensors
    lea rdi,[q4_ple_key_nm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [ple_key_t],rax
    lea rdi,[q4_ple_val_nm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [ple_val_t],rax
    lea rdi,[q4_ple_nk_nm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [ple_nk_t],rax
    lea rdi,[q4_ple_nq_nm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [ple_nq_t],rax
    lea rdi,[q4_ple_nc_nm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [ple_nc_t],rax
    lea rdi,[q4_ple_cv_nm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [ple_conv_t],rax
    cmp dword [rax+tensor.k],4
    jne bad_shape
    mov ecx,[hc_dim]
    cmp [rax+tensor.n],ecx
    jne bad_shape
    cmp dword [rax+tensor.type],1
    je .conv_ok
    cmp dword [rax+tensor.type],30
    jne bad_shape
.conv_ok:

    ; Optional QSA Sparse Lightning Indexer metadata (attention.indexer.top_k == 2048)
    mov byte [q4_has_indexer],0
    mov qword [q4_idx_topk],0
    lea rdi,[q4_k_idx_topk]
    call parameter_address
    test rax,rax
    jz .no_idx_meta
    mov ecx,[rax]
    cmp ecx,4                       ; GGUF_TYPE_UINT32
    je .idx_u32
    cmp ecx,5                       ; GGUF_TYPE_INT32
    jne bad_shape
.idx_u32:
    mov eax,[rax+4]
    mov [q4_idx_topk],rax
%ifndef SASS_SM120
    test rax,rax
    jz .no_idx_meta
    cmp rax,2048
    jne bad_shape
    lea rdi,[q4_k_idx_heads]
    call parameter_address
    test rax,rax
    jz .idx_heads_ok
    cmp dword [rax],4
    je .idx_heads_v
    cmp dword [rax],5
    jne bad_shape
.idx_heads_v:
    cmp dword [rax+4],4
    jne bad_shape
.idx_heads_ok:
    lea rdi,[q4_k_idx_klen]
    call parameter_address
    test rax,rax
    jz .no_idx_meta
    cmp dword [rax],4
    je .idx_klen_v
    cmp dword [rax],5
    jne bad_shape
.idx_klen_v:
    cmp dword [rax+4],128
    jne bad_shape
%endif
.no_idx_meta:
    ; Optional in-file MTP layer (blk.40.nextn.*)
    mov byte [mtp_ready],0
    cmp byte [mtp_disabled],0
    jne .no_mtp
%ifndef SASS_SM120
%ifdef GSQ_MMQ
    cmp byte [gsq_mtp],0
    je .legacy_indexer
    cmp qword [mtp_n_layers],1
    jne bad_shape
    cmp qword [q4_idx_topk],2048
    jne bad_shape
    cmp qword [ple_table_base],0
    je bad_shape
    cmp qword [dim],2048
    jne bad_shape
    cmp qword [hc_lr],256
    jne bad_shape
    cmp qword [hdim],256
    jne bad_shape
    cmp qword [gqa_shift],3
    jne bad_shape
    cmp byte [kv_half],1
    jne bad_shape
    cmp dword [temperature],0
    jne bad_shape
    jmp .check_nextn
.legacy_indexer:
%endif
    cmp qword [q4_idx_topk],0
    jne .no_mtp
.check_nextn:
%endif
    cmp qword [mtp_n_layers],1
    jb .no_mtp
    cmp qword [nlayer],40
    jne .no_mtp
    lea rdi,[q4_mtp_enorm]
    call gg_tensor
    test rax,rax
    jz .no_mtp
    mov [mtp_enorm_t],rax
    lea rdi,[q4_mtp_hnorm]
    call gg_tensor
    test rax,rax
    jz .no_mtp
    mov [mtp_hnorm_t],rax
    lea rdi,[q4_mtp_eh]
    call gg_tensor
    test rax,rax
    jz .no_mtp
    mov [mtp_eh_t],rax
    lea rdi,[q4_mtp_hcn]
    call gg_tensor
    test rax,rax
    jz .no_mtp
    mov [mtp_hcn_t],rax
    lea rdi,[q4_mtp_hcd]
    call gg_tensor
    test rax,rax
    jz .no_mtp
    mov [mtp_hcd_t],rax
    lea rdi,[q4_mtp_hcu]
    call gg_tensor
    test rax,rax
    jz .no_mtp
    mov [mtp_hcu_t],rax
    mov byte [mtp_ready],1
.no_mtp:
    pop rbx
    ret

; Load per-layer Qwen4 tensors (HC + split attn_qkv_gate + split ssm_beta_alpha)
; R13 = layers[l], R14 = ptr past "blk.<l>." in keybuf
qwen4_init_layer:
    push rbx
    ; 1. HC attn: norm, down_inject -> (HC_AD, HC_AI), up
    mov rdi,r14
    lea rsi,[q4_suf_hcan]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [r13+HC_AN],rax

    mov rdi,r14
    lea rsi,[q4_suf_hcadi]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov rbx,rax
    mov rdi,rbx
    xor esi,esi
    mov edx,[hc_lr]
    call gg_make_slice
    mov [r13+HC_AD],rax
    mov rdi,rbx
    mov esi,[hc_lr]
    mov edx,4
    call gg_make_slice
    mov [r13+HC_AI],rax

    mov rdi,r14
    lea rsi,[q4_suf_hcau]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [r13+HC_AU],rax

    ; 2. HC ffn: norm, down_inject -> (HC_FD, HC_FI), up
    mov rdi,r14
    lea rsi,[q4_suf_hcfn]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [r13+HC_FN],rax

    mov rdi,r14
    lea rsi,[q4_suf_hcfdi]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov rbx,rax
    mov rdi,rbx
    xor esi,esi
    mov edx,[hc_lr]
    call gg_make_slice
    mov [r13+HC_FD],rax
    mov rdi,rbx
    mov esi,[hc_lr]
    mov edx,4
    call gg_make_slice
    mov [r13+HC_FI],rax

    mov rdi,r14
    lea rsi,[q4_suf_hcfu]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [r13+HC_FU],rax

    ; 3. If GDN layer has merged attn_qkv_gate & ssm_beta_alpha, split into QKV/Z and BETA/ALPHA!
    mov rdi,r14
    lea rsi,[q4_suf_qkvg]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz .not_gdn
    mov rbx,rax
    mov rdi,rbx
    xor esi,esi
    mov edx,[convwidth]
    call gg_make_slice
    mov [r13+QKV],rax
    mov rdi,rbx
    mov esi,[convwidth]
    mov edx,[valuewidth]
    call gg_make_slice
    mov [r13+Z],rax

    mov rdi,r14
    lea rsi,[q4_suf_ba]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov rbx,rax
    ; IMPORTANT: in qwen4exp GGUF, ssm_beta_alpha = [BETA (0..hv-1) | ALPHA (hv..2*hv-1)]!
    mov rdi,rbx
    xor esi,esi
    mov edx,[hvalue]
    call gg_make_slice
    mov [r13+BETA],rax
    mov rdi,rbx
    mov esi,[hvalue]
    mov edx,[hvalue]
    call gg_make_slice
    mov [r13+ALPHA],rax
.not_gdn:
    ; 4. Optional QSA Sparse Lightning Indexer tensors on full-attention layers
    mov qword [r13+IDX_KQ],0
    mov qword [r13+IDX_KK],0
    mov qword [r13+IDX_QN],0
    mov qword [r13+IDX_KN],0
    cmp qword [q4_idx_topk],2048
    jne .no_idx_layer
    cmp qword [r13+QKV],0
    jne .no_idx_layer
    mov rdi,r14
    lea rsi,[q4_suf_idx_k]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov edx,[dim]
    cmp [rax+tensor.k],edx
    jne bad_shape
    cmp dword [rax+tensor.n],128
    jne bad_shape
    cmp dword [rax+tensor.experts],1
    jne bad_shape
    mov ecx,[rax+tensor.type]
    cmp qword [gemv_types+rcx*8],0
    je bad_shape
    mov [r13+IDX_KK],rax

    mov rdi,r14
    lea rsi,[q4_suf_idx_q]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov edx,[dim]
    cmp [rax+tensor.k],edx
    jne bad_shape
    cmp dword [rax+tensor.n],512
    jne bad_shape
    cmp dword [rax+tensor.experts],1
    jne bad_shape
    mov ecx,[rax+tensor.type]
    cmp qword [gemv_types+rcx*8],0
    je bad_shape
    mov [r13+IDX_KQ],rax

    mov rdi,r14
    lea rsi,[q4_suf_idx_qn]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    cmp dword [rax+tensor.k],128
    jne bad_shape
    cmp dword [rax+tensor.n],1
    jne bad_shape
    cmp dword [rax+tensor.experts],1
    jne bad_shape
    cmp dword [rax+tensor.type],0
    jne bad_shape
    mov [r13+IDX_QN],rax

    mov rdi,r14
    lea rsi,[q4_suf_idx_kn]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    cmp dword [rax+tensor.k],128
    jne bad_shape
    cmp dword [rax+tensor.n],1
    jne bad_shape
    cmp dword [rax+tensor.experts],1
    jne bad_shape
    cmp dword [rax+tensor.type],0
    jne bad_shape
    mov [r13+IDX_KN],rax
    mov byte [q4_has_indexer],1
.no_idx_layer:
    pop rbx
    ret

; Allocate Qwen4 GPU activation buffers + WC s_ple_emb + s_ple_hist.
qwen4_alloc:
    push r12
    xor r12d,r12d
    %macro Q4_SLOT 2
        mov rax,%2
        imul rax,CHUNK*4
        add rax,255
        and rax,~255
        mov [%1],r12
        add r12,rax
    %endmacro
    Q4_SLOT sR,          [hc_dim]
    Q4_SLOT sR_norm,     [hc_dim]
    Q4_SLOT s_hc_lo,     [hc_lr]
    Q4_SLOT s_hc_inj,    4
    Q4_SLOT s_hc_gate,   [hc_dim]
    Q4_SLOT s_ple_key,   [hc_dim]
    Q4_SLOT s_ple_qry,   [hc_dim]
    Q4_SLOT s_ple_val,   [dim]
    Q4_SLOT s_ple_gated, [hc_dim]
    Q4_SLOT s_ple_norm,  [hc_dim]
    ; s_ple_hist = hc_dim * 9 * 4 bytes (288 KiB)
    mov [s_ple_hist],r12
    mov rax,[hc_dim]
    imul rax,36
    add rax,255
    and rax,~255
    add r12,rax

    mov rdi,r12
    xor esi,esi
    call alloc_checked
    add [sR],rax
    add [sR_norm],rax
    add [s_hc_lo],rax
    add [s_hc_inj],rax
    add [s_hc_gate],rax
    add [s_ple_key],rax
    add [s_ple_qry],rax
    add [s_ple_val],rax
    add [s_ple_gated],rax
    add [s_ple_norm],rax
    add [s_ple_hist],rax

    ; WC BAR-mapped s_ple_emb for direct CPU -> VRAM burst writes
    mov rdi,[dim]
    imul rdi,CHUNK*4
    mov esi,2|16
    call alloc_checked
    mov [s_ple_emb],rax
%ifdef QWEN4_GSQ
    cmp qword [gsq_emb_host],0
    je .no_host_embed
    mov edi,CHUNK*2048*4
    mov esi,2|16
    call alloc_checked
    mov [gsq_emb_wc],rax
.no_host_embed:
%endif

    ; MTP (blk.40) scratch + exact zero-replay rollback snapshots
    cmp byte [mtp_ready],0
    je .no_mtp_alloc
    xor r12d,r12d
    ; s_mtp_eh: [MTP_CHUNK * 4, 2 * dim] f32
    mov [s_mtp_eh],r12
    mov rax,[dim]
    shl rax,5                       ; 2 * dim * 4 * 4 = 32 * dim
    imul rax,MTP_CHUNK
    add rax,255
    and rax,~255
    add r12,rax
    ; s_mtp_R_last, s_mtp_R_next, s_mtp_R_save: 3 * [hc_dim] f32
    mov rcx,[hc_dim]
    shl rcx,2
    add rcx,255
    and rcx,~255
    mov [s_mtp_R_last],r12
    add r12,rcx
    mov [s_mtp_R_next],r12
    add r12,rcx
    mov [s_mtp_R_save],r12
    add r12,rcx
    ; s_mtp_R_snap: MTP_K * [hc_dim] f32
    mov [s_mtp_R_snap],r12
    mov rax,rcx
    imul rax,MTP_K
    add r12,rax
    ; s_ple_snap: MTP_K * hc_dim * 9 * 4 bytes
    mov [s_ple_snap],r12
    mov rax,[hc_dim]
    imul rax,36*MTP_K
    add rax,255
    and rax,~255
    add r12,rax
    ; s_conv_snap: MTP_K * nlinear * conv_bytes
    mov [s_conv_snap],r12
    mov rax,[conv_bytes]
    imul rax,[nlinear]
    imul rax,MTP_K
    add rax,255
    and rax,~255
    add r12,rax
    ; s_ssm_snap: MTP_K * nlinear * ssm_bytes
    mov [s_ssm_snap],r12
    mov rax,[ssm_bytes]
    imul rax,[nlinear]
    imul rax,MTP_K
    add rax,255
    and rax,~255
    add r12,rax

    mov rdi,r12
    xor esi,esi
    call alloc_checked
    add [s_mtp_eh],rax
    add [s_mtp_R_last],rax
    add [s_mtp_R_next],rax
    add [s_mtp_R_save],rax
    add [s_mtp_R_snap],rax
    add [s_ple_snap],rax
    add [s_conv_snap],rax
    add [s_ssm_snap],rax

    ; Verify, two drafts, three rollback graphs and a one-copy commit.
    mov edi,(MTP_VERIFY_QMDS+2*MTP_DRAFT_QMDS+448)*1024
    mov esi,2|8|16
    call alloc_checked
    mov [mtp_verify_pool],rax
%ifdef SASS_SM120
    push rax
    mov rdi,rax
    mov esi,(MTP_VERIFY_QMDS+2*MTP_DRAFT_QMDS+448)*1024
    call qmd5_shadow_alloc
    pop rax
%endif
    add rax,MTP_VERIFY_QMDS*1024     ; 1 KiB per QMD
    mov [mtp_draft_pool0],rax
    add rax,MTP_DRAFT_QMDS*1024
    mov [mtp_draft_pool1],rax
    add rax,MTP_DRAFT_QMDS*1024
    mov [mtp_rst_pools+0],rax
    add rax,128*1024
    mov [mtp_rst_pools+8],rax
    add rax,128*1024
    mov [mtp_rst_pools+16],rax
    add rax,128*1024
    mov [mtp_rst_pools+24],rax
    mov byte [mtp_graphs_ready],0
.no_mtp_alloc:
%ifndef SASS_SM120
    ; Allocate QSA Sparse Lightning Indexer caches & shared scratch when present
    mov qword [q4_idx_state_bytes],0
    cmp byte [q4_has_indexer],0
    je .no_idx_alloc
    mov rax,[max_seq]
    shr rax,2
    add rax,64
    and rax,~63
    mov [q4_idx_max_pools],rax      ; >= max_seq/4, multiple of 64

    xor r12d,r12d
    ; Shared scratch buffers
    Q4_SLOT s_idx_k, 128
    Q4_SLOT s_idx_q, 512
    mov [s_idx_scores],r12
    mov rax,[q4_idx_max_pools]
    imul rax,CHUNK*4
    add rax,255
    and rax,~255
    add r12,rax
    Q4_SLOT s_idx_topk, 512
    ; Grouped union buffers: [CHUNK/8, 4096] i32/u32 + [CHUNK/8] u32
    mov [s_idx_grp_pools],r12
    add r12,(CHUNK/8)*4096*4
    mov [s_idx_grp_rmask],r12
    add r12,(CHUNK/8)*4096*4
    mov [s_idx_grp_n],r12
    add r12,((CHUNK/8)*4 + 255) & ~255

    ; Per-layer persistent FP16 caches: idx_k_raw[max_seq, 128] + idx_k_pool[max_pools, 128]
    ; Include optional MTP layer (nlayer + mtp_ready) so blk.40 indexer never gets a null VA.
    mov r8,[nlayer]
    movzx eax,byte [mtp_ready]
    add r8,rax
    cmp r8,64
    ja bad_shape
    xor ecx,ecx
.idx_off_lp:
    cmp rcx,r8
    jae .idx_off_done
    imul rdx,rcx,320
    cmp qword [layers+rdx+IDX_KK],0
    je .idx_off_next
    mov [idx_raw_va+rcx*8],r12
    mov rax,[max_seq]
    shl rax,8                       ; max_seq * 128 * 2 bytes
    add rax,255
    and rax,~255
    add [q4_idx_state_bytes],rax
    add r12,rax
    mov [idx_pool_va+rcx*8],r12
    mov rax,[q4_idx_max_pools]
    shl rax,8                       ; idx_max_pools * 128 * 2 bytes
    add rax,255
    and rax,~255
    add [q4_idx_state_bytes],rax
    add r12,rax
.idx_off_next:
    inc rcx
    jmp .idx_off_lp
.idx_off_done:
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    add [s_idx_k],rax
    add [s_idx_q],rax
    add [s_idx_scores],rax
    add [s_idx_topk],rax
    add [s_idx_grp_pools],rax
    add [s_idx_grp_rmask],rax
    add [s_idx_grp_n],rax
    mov r8,[nlayer]
    movzx edx,byte [mtp_ready]
    add r8,rdx
    xor ecx,ecx
.idx_fix_lp:
    cmp rcx,r8
    jae .no_idx_alloc
    imul rdx,rcx,320
    cmp qword [layers+rdx+IDX_KK],0
    je .idx_fix_next
    add [idx_raw_va+rcx*8],rax
    add [idx_pool_va+rcx*8],rax
.idx_fix_next:
    inc rcx
    jmp .idx_fix_lp
.no_idx_alloc:
%endif
    pop r12
    ret

%ifndef SASS_SM120
; Emit QSA indexer K projection + FP16 raw store + 4-token pool/norm/RoPE.
; Runs on every full-attention layer with IDX_KK != 0 (all n_kv).
; Expects R12 = layer idx, R13 = layers[r12], [sx_norm] = post-HC attention input.
qwen4_emit_idx_k:
    mov rdi,[r13+IDX_KK]
    mov rsi,[sx_norm]
    mov rdx,[s_idx_k]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

%ifdef GSQ_MMQ
    cmp byte [mtp_verify_snap],0
    jne .idx_k_rows
%endif
    cmp qword [batch],1
    jne .idx_k_batch
.idx_k_rows:
    ; B == 1: fused raw store + conditional pool/norm/RoPE when (pos & 3) == 3
    ARG64_AT 0x00,[s_idx_k]
    mov rax,[idx_raw_va+r12*8]
    mov [args+0x08],rax
    mov rax,[idx_pool_va+r12*8]
    mov [args+0x10],rax
    WEIGHT_VA 0x18,[r13+IDX_KN]
    ARG64_AT 0x20,[state_va]
    ARG32_AT 0x28,[epsilon]
    ARG32_AT 0x2c,[rope_freq+4]
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_idx_store_and_pool_b1,1,32,48,512
%ifdef GSQ_MMQ
    ; The first completed pool is position-dependent, even before sparse
    ; attention. Use one ordered B=1 store per row and dynamic positions in
    ; the unused state_va[0x40..0x4f] (token_ids_va starts at +0x100).
    cmp byte [mtp_verify_snap],0
    je .idx_k_ret
    mov rax,[state_va]
    add rax,0x40
    mov [args+0x20],rax
%rep MTP_K
    add qword [args],128*4
    OP_EX k_idx_store_and_pool_b1,1,32,48,512
    add qword [args+0x20],4
%endrep
.idx_k_ret:
%endif
    ret

.idx_k_batch:
    ; B > 1: store raw FP16 for all B tokens, then pool newly completed 4-token blocks
    ARG64_AT 0x00,[s_idx_k]
    mov rax,[idx_raw_va+r12*8]
    mov [args+0x08],rax
    ARG64_AT 0x10,[state_va]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    OP_EX k_idx_store_raw_f16,1,64,32,1024

    mov eax,[position]
    mov ecx,eax
    add ecx,[batch]
    shr eax,2                       ; p_first = start_pos >> 2
    shr ecx,2                       ; p_end   = (start_pos + B) >> 2
    sub ecx,eax                     ; n_new   = p_end - p_first
    jle .idx_k_done
    mov [args+0x18],eax             ; p_first (save before WEIGHT_VA clobbers rax)
    mov rdx,[idx_raw_va+r12*8]
    mov [args+0x00],rdx
    mov rdx,[idx_pool_va+r12*8]
    mov [args+0x08],rdx
    WEIGHT_VA 0x10,[r13+IDX_KN]
    ARG32_AT 0x1c,[epsilon]
    ARG32_AT 0x20,[rope_freq+4]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,ecx
    OP_EX k_idx_pool_norm_rope,rsi,32,48,512
.idx_k_done:
    ret

; Emit QSA sparse selection: q_proj -> norm+RoPE -> lightning_indexer -> topk_512 -> (group_union).
; Called ONLY when position + batch >= 2052 (n_pool_real >= 513 > 512).
; Expects R12 = layer idx, R13 = layers[r12], [sx_norm] = post-HC attention input.
qwen4_emit_idx_sel:
    mov rdi,[r13+IDX_KQ]
    mov rsi,[sx_norm]
    mov rdx,[s_idx_q]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

    ; In-place fused rms_norm_mul_rope<64> on s_idx_q [B, 4, 128]
    ARG64_AT 0x00,[s_idx_q]
    WEIGHT_VA 0x08,[r13+IDX_QN]
    ARG64_AT 0x10,[state_va]
    ARG32_AT 0x18,[epsilon]
    ARG32_AT 0x1c,[rope_freq+4]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    OP_EX k_idx_q_norm_rope,4,64,48,512

    ; Lightning indexer scores: vec (B < 8) or tile (B >= 8)
    cmp qword [batch],8
    jae .idx_sel_tile
    ARG64_AT 0x00,[s_idx_q]
    mov rax,[idx_pool_va+r12*8]
    mov [args+0x08],rax
    ARG64_AT 0x10,[s_idx_scores]
    ARG64_AT 0x18,[state_va]
    ARG32_AT 0x20,[q4_idx_max_pools]
    mov rax,[target_pool]
    cmp rax,[qmd_pool]
    je .idx_vec_dyn
    mov esi,128                     ; static pool: 128 CTAs (1024 pools/wave, grid-stride)
    jmp .idx_vec_go
.idx_vec_dyn:
    mov eax,[position]
    add eax,[batch]
    shr eax,2                       ; n_pool_real
    add eax,7
    shr eax,3                       ; ceil(n_pool_real / 8)
    mov esi,eax
.idx_vec_go:
    mov eax,esi
    shl eax,3                       ; grid_stride_pools = grid_x * 8
    mov [args+0x24],eax
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    OP_EX k_idx_score_vec,rsi,256,48,1024
    jmp .idx_sel_topk

.idx_sel_tile:
    mov ecx,[position]
    add ecx,[batch]
    shr ecx,2                       ; n_pool_real
    ARG64_AT 0x00,[s_idx_q]
    mov rax,[idx_pool_va+r12*8]
    mov [args+0x08],rax
    ARG64_AT 0x10,[s_idx_scores]
    ARG32_AT 0x18,[position]
    ARG32_AT 0x1c,[batch]
    mov [args+0x20],ecx             ; n_pool_real
    ARG32_AT 0x24,[q4_idx_max_pools]
    lea esi,[ecx+63]
    shr esi,6                       ; ceil(n_pool_real / 64)
    mov eax,[batch]
    add eax,7
    shr eax,3
    mov [grid_y],eax                ; ceil(B / 8)
    mov dword [grid_z],1
    mov dword [k_block_x],256
    mov dword [k_regs],64
    mov dword [k_shmem],25600
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov edi,k_idx_score_tile
    call launch_ex

.idx_sel_topk:
    ; Exact top-512 matching llama.cpp-glimmer15 ggml_cuda_op_top_k (top-k.cu:340-377):
    ; bitonic_few_rows iff (batch >= 2 && batch <= nsm && ncols <= 1024),
    ; where ncols = kpool_pad(n_pool_real) = (n_pool_real + 64) & ~63.
    ; Otherwise (batch == 1, batch > nsm, or ncols > 1024): stable radix / CUB
    ; descending sort (lowest column index wins on ties).
    ARG64_AT 0x00,[s_idx_scores]
    ARG64_AT 0x08,[s_idx_topk]
    ARG64_AT 0x10,[state_va]
    ARG32_AT 0x18,[q4_idx_max_pools]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov dword [k_block_x],256
    mov dword [k_regs],48
    mov dword [k_prefetch],4096

%ifdef GSQ_MMQ
    cmp byte [mtp_verify_snap],0
    jne .idx_topk_radix
%endif
    cmp qword [batch],2
    jb .idx_topk_radix
    mov eax,[gpu_sm_count]
    test eax,eax
    jnz .idx_nsm_ok
    mov eax,82                      ; RTX 3090 SM86 default
.idx_nsm_ok:
    cmp [batch],rax
    ja .idx_topk_radix
    mov ecx,[position]
    add ecx,[batch]
    shr ecx,2                       ; n_pool_real
    add ecx,64
    and ecx,~63                     ; ncols = kpool_pad(n_pool_real)
    cmp ecx,1024
    ja .idx_topk_radix
    mov [args+0x1c],ecx             ; c0[0x17c] = ncols
    mov dword [k_shmem],8448
    mov dword [k_smem_cfg],9
    mov esi,[batch]
    mov edi,k_idx_topk_512_bitonic
    call launch_ex
    jmp .idx_topk_done

.idx_topk_radix:
    mov eax,[batch]
%ifdef GSQ_MMQ
    ; Preserve the decode CUB signed-zero rule for each independent row.
    cmp byte [mtp_verify_snap],0
    je .radix_mode
    mov eax,1
.radix_mode:
%endif
    mov [args+0x1c],eax             ; c0[0x17c] = batch (dynamic CUB vs radix -0.0 parity)
    mov dword [k_shmem],16896
    mov dword [k_smem_cfg],17
    mov esi,[batch]
    mov edi,k_idx_topk_512
    call launch_ex

.idx_topk_done:
    ; For B >= 9 (n_group = 8): build per-group ascending pool union + 8-bit visibility mask
    cmp qword [batch],9
    jb .idx_sel_done
    mov ecx,[position]
    add ecx,[batch]
    shr ecx,2                       ; n_pool_real
    ARG64_AT 0x00,[s_idx_topk]
    ARG64_AT 0x08,[s_idx_grp_pools]
    ARG64_AT 0x10,[s_idx_grp_rmask]
    ARG64_AT 0x18,[s_idx_grp_n]
    ARG32_AT 0x20,[batch]
    mov [args+0x24],ecx
    ; dynamic shmem = PAD(64 + 2*n_pool_real, 256), max 49152 (smem_cfg=17 64 KiB carveout;
    ; covers n_pool_real <= 24544 -> max_seq = 65536 requires only 33024 bytes).
    lea eax,[ecx*2+64+255]
    and eax,~255
    cmp eax,49152
    ja .idx_union_oom
    mov [k_shmem],eax
    mov dword [k_smem_cfg],17
    mov dword [k_block_x],256
    mov dword [k_regs],48
    mov dword [k_prefetch],4096
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,[batch]
    add esi,7
    shr esi,3                       ; ceil(B / 8)
    mov edi,k_idx_group_union
    call launch_ex
.idx_sel_done:
    ret
.idx_union_oom:
    lea rdi,[q4_idx_union_err]
    jmp fatal
%endif

; Reset PLE history, prev tokens & MTP state (called from clear_state when is_qwen4 == 1)
qwen4_clear_state:
    mov dword [ple_prev],-1
    mov dword [ple_prev+4],-1
    mov qword [mtp_pos],0
    mov byte [mtp_has_R],0
    mov byte [mtp_verify_snap],0
    mov dword [mtp_q_head],0
    mov dword [mtp_q_tail],0
    mov qword [mtp_draft_rounds],0
    mov qword [mtp_draft_acc],0
    mov rax,[hc_dim]
    imul rax,36
    mov rdi,[stage]
    mov rcx,rax
    shr rcx,3
    xor eax,eax
    rep stosq
    sfence
    mov rdi,[s_ple_hist]
    mov rsi,[stage]
    mov rdx,[hc_dim]
    imul rdx,36
    jmp gpu_dma_copy

; Convert IEEE-754 binary16 in EAX (low 16 bits) to binary32 in XMM0.
; Pure scalar x86-64 (zero AVX/F16C dependency; Ring-0 bare-metal safe!).
; Clobbers EAX, ECX, EDX.
f16_to_f32_scalar:
    mov ecx,eax
    and ecx,0x8000
    shl ecx,16                      ; sign bit in bit 31
    mov edx,eax
    shr edx,10
    and edx,0x1f                    ; exp (5 bits)
    and eax,0x03ff                  ; mant (10 bits)
    test edx,edx
    jz .sub_or_zero
    cmp edx,31
    je .inf_or_nan
    add edx,112                     ; exp - 15 + 127
    shl edx,23
    shl eax,13
    or eax,edx
    or eax,ecx
    movd xmm0,eax
    ret
.sub_or_zero:
    test eax,eax
    jnz .subnorm
    movd xmm0,ecx
    ret
.subnorm:
    ; Normalize subnormal: shift mant left until bit 10 is set
    mov edx,113                     ; 127 - 14
.sn_lp:
    dec edx
    shl eax,1
    test eax,0x0400
    jz .sn_lp
    and eax,0x03ff
    shl edx,23
    shl eax,13
    or eax,edx
    or eax,ecx
    movd xmm0,eax
    ret
.inf_or_nan:
    shl eax,13
    or eax,0x7f800000
    or eax,ecx
    movd xmm0,eax
    ret

; Dequantize one IQ4_NL row (128 elems = 4 blocks of 18 bytes) from RSI -> RDI (float[128]).
; Preserves RBX, RBP, R12..R15.
iq4nl_dequant_128:
    push rbx
    push r12
    lea r12,[iq4nl_lut_f32]
    mov ebx,4                       ; 4 blocks of 32 elems
.blk:
    movzx eax,word [rsi]            ; fp16 d
    call f16_to_f32_scalar          ; xmm0 = d
    add rsi,2
    xor ecx,ecx                     ; j = 0..15
.elem:
    movzx eax,byte [rsi+rcx]
    mov edx,eax
    and eax,15
    shr edx,4
    movss xmm1,[r12+rax*4]
    mulss xmm1,xmm0
    movss [rdi+rcx*4],xmm1          ; out[j]
    movss xmm2,[r12+rdx*4]
    mulss xmm2,xmm0
    movss [rdi+rcx*4+64],xmm2       ; out[j + 16]
    inc ecx
    cmp ecx,16
    jb .elem
    add rsi,16
    add rdi,128                     ; 32 floats
    dec ebx
    jnz .blk
    pop r12
    pop rbx
    ret

; Compute PLE N-gram hashes & gather IQ4_NL or BF16 rows for a batch of tokens.
; RSI = host u32 token_ids[], EDX = batch (1..CHUNK).
; Updates ple_prev[0..1] and burst-streams [batch, 2048] f32 to [s_ple_emb]!
qwen4_ple_stage:
    cmp qword [ple_table_base],0
    je .done
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi                     ; token_ids ptr
    mov r13d,edx                    ; batch
    xor r14d,r14d                   ; i = 0..batch-1
    lea r15,[ple_host_buf]
.tok:
    movsxd r8,dword [r12+r14*4]     ; ctx[0] = tok_i (signed 64-bit)
%ifdef QWEN4_GSQ
    ; Gather the input embedding alongside the 16 PLE lookups. Expansion
    ; is the same zero-fill of the low half as k_embed_bf16. The final
    ; stream_to_gpu fence publishes both BAR windows before graph launch.
    cmp qword [gsq_emb_host],0
    je .no_embed
    cmp r8,[vocab]
    jae bad_vocab
    mov rsi,r8
    shl rsi,12
    add rsi,[gsq_emb_host]
    mov rdi,r14
    shl rdi,13
    add rdi,[gsq_emb_wc]
    xor ecx,ecx
.expand_embed:
    vpmovzxwd ymm0,[rsi+rcx*2]
    vpslld ymm0,ymm0,16
    vmovntdq [rdi+rcx*4],ymm0
    add ecx,8
    cmp ecx,2048
    jb .expand_embed
    vzeroupper
.no_embed:
%endif
    mov rbp,[ple_eos_id]
    ; ctx[1]: newest predecessor = ple_prev[1]
    movsxd r9,dword [ple_prev+4]
    xor ebx,ebx                     ; cut = 0
    test r9,r9
    js .cut1
    cmp r9,rbp
    jne .ok1
.cut1:
    mov ebx,1
    mov r9,rbp
.ok1:
    ; ctx[2]: oldest predecessor = ple_prev[0]
    movsxd r10,dword [ple_prev]
    test ebx,ebx
    jnz .cut2
    test r10,r10
    js .cut2
    cmp r10,rbp
    jne .ok2
.cut2:
    mov r10,rbp
.ok2:
    ; Advance sliding window: prev[0] = prev[1], prev[1] = tok_i
    mov eax,[ple_prev+4]
    mov [ple_prev],eax
    mov eax,[r12+r14*4]
    mov [ple_prev+4],eax

    ; mixed_2 = ctx[0]*mult[0] ^ ctx[1]*mult[1]
    mov rax,r8
    imul rax,[ple_mult]
    mov rdx,r9
    imul rdx,[ple_mult+8]
    xor rax,rdx
    mov r8,rax                      ; r8 = mixed_2
    ; mixed_3 = mixed_2 ^ (ctx[2]*mult[2])
    mov rdx,r10
    imul rdx,[ple_mult+16]
    xor rax,rdx
    mov r9,rax                      ; r9 = mixed_3

    ; Gather 16 heads (h=0..7 use mixed_2, h=8..15 use mixed_3)
    xor ebx,ebx                     ; h = 0..15
.head:
    mov rax,r8
    cmp ebx,8
    cmovae rax,r9
    xor edx,edx
    div qword [ple_vocab+rbx*8]     ; rdx = mixed % vocab[h]
    add rdx,[ple_offset+rbx*8]      ; rdx = row_idx
    cmp rdx,[ple_table_rows]
    jae bad_shape
    imul rdx,[ple_row_bytes]
    mov rsi,[ple_table_base]
    add rsi,rdx
    mov rdi,r15
    cmp qword [ple_row_bytes],256
    je .bf16
    push r8
    push r9
    call iq4nl_dequant_128
    pop r9
    pop r8
    jmp .next_head
.bf16:
    xor ecx,ecx
.expand:
    vpmovzxwd ymm0,[rsi+rcx*2]
    vpslld ymm0,ymm0,16
    vmovdqu [rdi+rcx*4],ymm0
    add ecx,8
    cmp ecx,128
    jb .expand
    vzeroupper
.next_head:
    add r15,512                     ; 128 floats = 512 bytes
    inc ebx
    cmp ebx,16
    jb .head

    inc r14d
    cmp r14d,r13d
    jb .tok

    ; Stream [batch * 2048 * 4] bytes to WC VRAM [s_ple_emb]
    mov rdi,[s_ple_emb]
    lea rsi,[ple_host_buf]
    mov edx,r13d
    shl rdx,13                      ; * 8192 bytes (2048 floats)
    call stream_to_gpu

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.done:
    ret

; ============================================================================
; Emit k_hc_norm4: per-stream RMSNorm [batch, 4, dim] -> [batch, 4, dim]
; RDI = x_va, RSI = w_tensor*, RDX = y_va
; ============================================================================
emit_hc_norm4:
    mov qword [imma_input],0
    mov [args+0x00],rdi
    mov rax,[rsi+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    mov [args+0x10],rdx
    mov eax,[dim]
    mov [args+0x18],eax
    mov eax,[epsilon]
    mov [args+0x1c],eax
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [dim]
    divss xmm0,xmm1
    movss [args+0x20],xmm0
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
%ifdef GSQ_MMQ
    extern k_gsq_norm512
    cmp qword [dim],2048
    jne .normal
    OP_EX k_gsq_norm512,4,512,32,1024
    ret
.normal:
%endif
    OP_EX k_hc_norm4,4,256,48,1024
    ret

; ============================================================================
; Emit Hyper-Connection read:
;   RDI = R_va, RSI = norm_t*, RDX = down_t*, RCX = up_t*,
;   R8  = inj_t* (or 0 for output_hc), R9 = mixed_out_va
; Leaves inject[batch, 4] in [s_hc_inj] when R8 != 0.
; ============================================================================
emit_hc_read:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdx                     ; down_t
    mov r13,rcx                     ; up_t
    mov r14,r8                      ; inj_t (or 0)
    mov r15,r9                      ; mixed_out_va

    ; 1. sR_norm = hc_norm4(R_va, norm_t)
    mov rdx,[sR_norm]
    call emit_hc_norm4

    ; 2. s_hc_lo = sR_norm @ down_t.T  ([batch, 8192] -> [batch, 256])
%ifdef GSQ_MMQ
    mov [gsq_hc_view],r14
%endif
    mov qword [imma_input],0
    mov qword [decode_q_input],0
    mov rdi,r12
    mov rsi,[sR_norm]
    mov rdx,[s_hc_lo]
    xor ecx,ecx
    xor r8d,r8d
    mov r9d,HC_PREFER_4W
    call emit_fast_gemv

    ; 3. Optional s_hc_inj = sR_norm @ inj_t.T  ([batch, 8192] -> [batch, 4])
    test r14,r14
    jz .no_inj
    mov rdi,r14
    mov rsi,[sR_norm]
    mov rdx,[s_hc_inj]
    xor ecx,ecx
    xor r8d,r8d
    mov r9d,HC_PREFER_4W
    call emit_fast_gemv
.no_inj:
%ifdef GSQ_MMQ
    mov qword [gsq_hc_view],0
    mov qword [gsq_hc_ready],0
%endif

    ; 4. s_hc_lo = silu(s_hc_lo * 0.25)
    ARG64_AT 0x00,[s_hc_lo]
    mov rax,[batch]
    imul rax,[hc_lr]
    mov [args+0x08],eax
    mov edx,[q4_inv_hc]
    mov [args+0x0c],edx
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea rsi,[rax+255]
    shr rsi,8
    OP_EX k_hc_down_silu,rsi,256,32,1024

    ; 5. s_hc_gate = s_hc_lo @ up_t.T  ([batch, 256] -> [batch, 8192])
    mov qword [imma_input],0
    mov qword [decode_q_input],0
    mov rdi,r13
    mov rsi,[s_hc_lo]
    mov rdx,[s_hc_gate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

    ; 6. mixed_out = 0.25 * sum_c (sR_norm[c] * sigmoid(s_hc_gate[c]))
    ARG64_AT 0x00,[sR_norm]
    ARG64_AT 0x08,[s_hc_gate]
    mov [args+0x10],r15
    ARG32_AT 0x18,[dim]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,255
    shr rsi,8
    extern k_hc_gate_mean_unfused
    mov edi,k_hc_gate_mean
    test r14,r14
    jnz .hcr_mix
    mov edi,k_hc_gate_mean_unfused
.hcr_mix:
    OP_EX edi,rsi,256,32,1024

    ; Reset quantized activation cache (mixed_out is fresh FP32!)
    mov qword [imma_input],0
    mov qword [decode_q_input],0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Emit Hyper-Connection residual write: sR += blk_out * 2*sigmoid(s_hc_inj/4)
; RDI = R_va, RSI = blk_out_va, RDX = inj_va
emit_hc_write:
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],rdx
    ARG32_AT 0x18,[dim]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,255
    shr rsi,8
    OP_EX k_hc_write,rsi,256,32,1024
    ret

; ============================================================================
; Emit Layer-1 PLE / Engram GPU block (modifies sR in-place, advances s_ple_hist)
; ============================================================================
emit_ple_block:
    cmp qword [ple_table_base],0
    je .skip
%ifdef Q4_WIDE_PLE
    ; MTP verification uses the scalar decode reduction order. Ordinary
    ; prefill can choose different GEMV/GEMM paths even for short chunks.
    cmp byte [mtp_verify_snap],0
    je .scalar
    cmp qword [dim],2048
    jne .scalar
    cmp qword [hc_dim],8192
    jne .scalar
    cmp qword [batch],2
    jne .scalar
%macro PLE_MATRIX 2
    mov rdx,[%1]
    cmp dword [rdx+tensor.type],30
    jne .scalar
    cmp dword [rdx+tensor.k],2048
    jne .scalar
    cmp dword [rdx+tensor.n],%2
    jne .scalar
    cmp qword [rdx+tensor.row],4096
    jne .scalar
%endmacro
    PLE_MATRIX ple_key_t,8192
    PLE_MATRIX ple_val_t,2048
%unmacro PLE_MATRIX 2

    extern k_q4_ple_bf16, k_q4_ple_gate
    WEIGHT_VA 0x00,[ple_key_t]
    WEIGHT_VA 0x08,[ple_val_t]
    ARG64_AT 0x10,[s_ple_key]
    ARG64_AT 0x18,[s_ple_val]
    ARG64_AT 0x20,[s_ple_emb]
    ARG32_AT 0x28,[batch]
    mov ecx,[batch]
    add ecx,3
    shr ecx,2
    mov [grid_y],ecx
    mov dword [grid_z],1
    OP_EX k_q4_ple_bf16,2560,128,34,1024

    ARG64_AT 0x00,[s_ple_key]
    ARG64_AT 0x08,[sR]
    ARG64_AT 0x10,[s_ple_val]
    WEIGHT_VA 0x18,[ple_nk_t]
    WEIGHT_VA 0x20,[ple_nq_t]
    WEIGHT_VA 0x28,[ple_nc_t]
    ARG64_AT 0x30,[s_ple_gated]
    ARG64_AT 0x38,[s_ple_norm]
    ARG32_AT 0x40,[epsilon]
    ARG32_AT 0x44,[q4_inv_sqrt_dim]
    mov eax,[batch]
    mov [grid_y],eax
    OP_EX k_q4_ple_gate,4,256,50,1024
    jmp .conv
.scalar:
%endif
    ; 1. s_ple_key = ple_key @ s_ple_emb (BF16, 2048 -> 8192)
    mov rdi,[ple_key_t]
    mov rsi,[s_ple_emb]
    mov rdx,[s_ple_key]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

    ; 2. s_ple_val = ple_value @ s_ple_emb (BF16, 2048 -> 2048)
    mov rdi,[ple_val_t]
    mov rsi,[s_ple_emb]
    mov rdx,[s_ple_val]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

    ; 3. s_ple_norm = gnorm4(s_ple_key, ple_norm_key)  [distinct dst, zero alias]
    mov rdi,[s_ple_key]
    mov rsi,[ple_nk_t]
    mov rdx,[s_ple_norm]
    call emit_hc_norm4

    ; 4. s_ple_qry = gnorm4(sR, ple_norm_query)
    mov rdi,[sR]
    mov rsi,[ple_nq_t]
    mov rdx,[s_ple_qry]
    call emit_hc_norm4

    ; 5. s_ple_gated = gate(s_ple_norm, s_ple_qry) * s_ple_val
    ARG64_AT 0x00,[s_ple_norm]
    ARG64_AT 0x08,[s_ple_qry]
    ARG64_AT 0x10,[s_ple_val]
    ARG64_AT 0x18,[s_ple_gated]
    ARG32_AT 0x20,[dim]
    ARG32_AT 0x24,[q4_inv_sqrt_dim]
%ifdef GSQ_MMQ
    ARG32_AT 0x28,[batch]
%endif
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    OP_EX k_ple_gate_bcast,4,256,48,1024

    ; 6. s_ple_norm = gnorm4(s_ple_gated, ple_norm_conv)
    mov rdi,[s_ple_gated]
    mov rsi,[ple_nc_t]
    mov rdx,[s_ple_norm]
    call emit_hc_norm4

%ifdef Q4_WIDE_PLE
.conv:
%endif
    ; 7. sR += s_ple_gated + silu(dilated_conv(s_ple_hist, s_ple_norm, ple_conv1d)) & shift hist
    cmp byte [mtp_verify_snap],0
    jne .ple_snap_loop
    ARG64_AT 0x00,[sR]
    ARG64_AT 0x08,[s_ple_gated]
    ARG64_AT 0x10,[s_ple_norm]
    ARG64_AT 0x18,[s_ple_hist]
    WEIGHT_VA 0x20,[ple_conv_t]
    ARG32_AT 0x28,[hc_dim]
    ARG32_AT 0x2c,[batch]
    mov rdx,[ple_conv_t]
    ARG32_AT 0x30,[rdx+tensor.type]
%ifdef GSQ_MMQ
    ; im2col TN (1,B,4), stride=4*B, 8192 channels. cuBLAS 12.8 has
    ; two reduction trees, selected by width/stride alignment. See
    ; tests for the independent synthetic full-width calibration.
    mov ecx,[batch]
    xor eax,eax
    cmp ecx,9
    jb .conv_mode
    cmp ecx,10
    jbe .conv_even_odd
    cmp ecx,39
    jb .conv_mode
    cmp ecx,48
    jb .conv_odd
    cmp ecx,56
    jbe .conv_even_odd
    cmp ecx,92
    jb .conv_even
    cmp ecx,110
    jbe .conv_even_odd
    cmp ecx,118
    ja .conv_mode
.conv_even:
    test ecx,1
    jnz .conv_mode
    jmp .conv_even_odd
.conv_odd:
    test ecx,1
    jz .conv_mode
.conv_even_odd:
    inc eax
.conv_mode:
    mov [args+0x34],eax
%endif
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[hc_dim]
    add rsi,255
    shr rsi,8
    OP_EX k_ple_conv_add,rsi,256,48,1024
.skip:
    ret

.ple_snap_loop:
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d
    mov r14,[hc_dim]
    shl r14,2                       ; row_bytes = hc_dim * 4
    mov r15,[hc_dim]
    imul r15,36                     ; hist_bytes = hc_dim * 9 * 4
.ple_b:
    mov r13,r12
    imul r13,r14
    mov rax,[sR]
    add rax,r13
    mov [args+0x00],rax
    mov rax,[s_ple_gated]
    add rax,r13
    mov [args+0x08],rax
    mov rax,[s_ple_norm]
    add rax,r13
    mov [args+0x10],rax
    ARG64_AT 0x18,[s_ple_hist]
    WEIGHT_VA 0x20,[ple_conv_t]
    ARG32_AT 0x28,[hc_dim]
    mov dword [args+0x2c],1
    mov rdx,[ple_conv_t]
    ARG32_AT 0x30,[rdx+tensor.type]
%ifdef GSQ_MMQ
    mov dword [args+0x34],0
%endif
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[hc_dim]
    add rsi,255
    shr rsi,8
    OP_EX k_ple_conv_add,rsi,256,48,1024
    lea rax,[r12+1]
    cmp rax,[batch]
    jae .ple_b_next
    mov rdi,r12
    imul rdi,r15
    add rdi,[s_ple_snap]
    mov rsi,[s_ple_hist]
    mov rdx,[hc_dim]
    imul rdx,9
    call emit_vram_copy
.ple_b_next:
    inc r12
    cmp r12,[batch]
    jb .ple_b
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; ============================================================================
; High-bandwidth 128-bit GPU->GPU copy: RDI=dst, RSI=src, EDX=n_f32 (mult of 4)
; ============================================================================
emit_vram_copy:
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],edx
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,edx
    add esi,1023
    shr esi,10
    OP_EX k_vram_copy_128,rsi,256,32,1024
    ret

; ============================================================================
; Step-by-step GDN conv4 + delta128 with intermediate state snapshots for MTP verify.
; R13 = &layers[l], R14 = &state_ptrs[l*2].
; ============================================================================
qwen4_emit_gdn_snap:
    push rbx
    push r12
    push r15
    xor r12d,r12d
.gdn_b:
    ; 1. k_conv4_l2_fused for single token b = r12
    mov rax,[convwidth]
    imul rax,r12
    shl rax,2
    add rax,[sqkv]
    mov [args+0x00],rax
    WEIGHT_VA 0x08,[r13+CONV]
    ARG64_AT 0x10,[r14]             ; conv_state
    mov rax,[keywidth]
    imul rax,r12
    shl rax,2
    mov rbx,rax
    add rax,[sq]
    mov [args+0x18],rax
    mov rax,[sk]
    add rax,rbx
    mov [args+0x20],rax
    mov rax,[valuewidth]
    imul rax,r12
    shl rax,2
    mov r15,rax
    add rax,[sv]
    mov [args+0x28],rax
    ARG32_AT 0x30,[convwidth]
    ARG32_AT 0x34,[keywidth]
    ARG32_AT 0x38,[valuewidth]
    ARG32_AT 0x3c,[hkey]
    mov dword [args+0x40],1
    ARG32_AT 0x44,[epsilon]
    mov dword [grid_y],1
    mov dword [grid_z],1
%ifdef SASS_SM120
%ifndef NO_D2_CONV4
    ; Same kernel as single-token decode (D2 Cut 6b in emit_one_layer), so MTP
    ; verify keeps the token --no-mtp picks: its L2 sums run in another order.
    mov rax,[hkey]
    shl rax,7
    cmp rax,[keywidth]
    jne .gdn_conv_fused
    test dword [valuewidth],31
    jnz .gdn_conv_fused
    mov rsi,[hkey]
    add rsi,rsi
    mov rax,[valuewidth]
    shr rax,5
    add rsi,rax                     ; 2*hkey + valuewidth/32
    OP_EX k_conv4_l2_dec,rsi,32,54,1024
    jmp .gdn_conv_done
.gdn_conv_fused:
%endif
%endif
    mov rsi,[convwidth]
    shr rsi,7
    OP_EX k_conv4_l2_fused,rsi,128,48,1024
.gdn_conv_done:

    ; 2. k_delta128_fast for single token b = r12
    mov rax,[sq]
    add rax,rbx
    mov [args+0x00],rax
    mov rax,[sk]
    add rax,rbx
    mov [args+0x08],rax
    mov rax,[sv]
    add rax,r15
    mov [args+0x10],rax
    mov rax,[hvalue]
    imul rax,r12
    shl rax,2
    mov rcx,rax
    add rax,[sa]
    mov [args+0x18],rax
    mov rax,[sb]
    add rax,rcx
    mov [args+0x20],rax
%ifdef GSQ_MMQ
    cmp byte [gsq_mtp],0
    je .legacy_delta
    ARG64_AT 0x28,[r14+8]
    mov rax,[sout]
    add rax,r15
    mov [args+0x30],rax
    ARG32_AT 0x38,[hkey]
    ARG32_AT 0x3c,[hvalue]
    ARG32_AT 0x40,[valuewidth]
    mov dword [args+0x44],1
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[valuewidth]
    shr rsi,4
    OP_EX k_gsq_delta8,rsi,128,88,1024
    jmp .save_state
.legacy_delta:
%endif
    WEIGHT_VA 0x28,[r13+ACOEF]
    WEIGHT_VA 0x30,[r13+DT]
    ARG64_AT 0x38,[r14+8]           ; ssm_state
    mov rax,[sout]
    add rax,r15
    mov [args+0x40],rax
    ARG32_AT 0x48,[hkey]
    ARG32_AT 0x4c,[hvalue]
    ARG32_AT 0x50,[valuewidth]
    mov dword [args+0x54],1
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[valuewidth]
    shr rsi,2
    OP_EX k_delta128_fast,rsi,128,48,1024

.save_state:
    ; 3. Snapshot conv_state & ssm_state for b < batch - 1
    lea rax,[r12+1]
    cmp rax,[batch]
    jae .gdn_b_next
    mov rbx,r12
    imul rbx,[nlinear]
    mov eax,[cur_gdn_idx]
    add rbx,rax
    mov rdi,rbx
    imul rdi,[conv_bytes]
    add rdi,[s_conv_snap]
    mov rsi,[r14]
    mov rdx,[conv_bytes]
    shr rdx,2
    call emit_vram_copy
    mov rdi,rbx
    imul rdi,[ssm_bytes]
    add rdi,[s_ssm_snap]
    mov rsi,[r14+8]
    mov rdx,[ssm_bytes]
    shr rdx,2
    call emit_vram_copy
.gdn_b_next:
    inc r12
    cmp r12,[batch]
    jb .gdn_b
    inc dword [cur_gdn_idx]
    pop r15
    pop r12
    pop rbx
    ret

; ============================================================================
; Restore PLE + all GDN conv/ssm + s_mtp_R_last from snapshot slot EDI (0..MTP_K-1).
; It also runs once when build_mtp_graphs bakes the static restore graphs, so it must
; not touch host state: mtp_sync_before_forward restores ple_prev (ported from #292,
; where it was SM120-only; the bake used to overwrite ple_prev with the zeroed
; snapshot and skew the first prompt's PLE n-gram context on every target).
; Emits copy QMDs into current [target_pool]; caller calls flush_graph.
; ============================================================================
mtp_emit_restore_snap:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov ebx,edi                     ; slot (0..MTP_K-1)
    ; Restore s_ple_hist (if PLE loaded)
    cmp qword [ple_table_base],0
    je .rst_no_ple
    mov rax,[hc_dim]
    imul rax,36
    imul rax,rbx
    mov rsi,[s_ple_snap]
    add rsi,rax
    mov rdi,[s_ple_hist]
    mov rdx,[hc_dim]
    imul rdx,9
    call emit_vram_copy
.rst_no_ple:
    ; Restore s_mtp_R_last from s_mtp_R_snap[slot]
    mov rax,[hc_dim]
    shl rax,2
    imul rax,rbx
    mov rsi,[s_mtp_R_snap]
    add rsi,rax
    mov rdi,[s_mtp_R_last]
    mov edx,[hc_dim]
    call emit_vram_copy
    ; Restore all GDN conv_state & ssm_state
    xor r12d,r12d                   ; layer idx
    xor r15d,r15d                   ; gdn idx
    lea r13,[layers]
    lea r14,[state_ptrs]
.rst_layer:
    cmp qword [r13+QKV],0
    je .rst_next
    mov rax,rbx
    imul rax,[nlinear]
    add rax,r15
    push rax
    mov rsi,rax
    imul rsi,[conv_bytes]
    add rsi,[s_conv_snap]
    mov rdi,[r14]
    mov rdx,[conv_bytes]
    shr rdx,2
    call emit_vram_copy
    pop rax
    mov rsi,rax
    imul rsi,[ssm_bytes]
    add rsi,[s_ssm_snap]
    mov rdi,[r14+8]
    mov rdx,[ssm_bytes]
    shr rdx,2
    call emit_vram_copy
    inc r15
.rst_next:
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .rst_layer
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Run MTP blk.40 on (R_in_va, tok_ids_host[0..n-1]) at KV position kv_pos.
%ifdef SASS_SM120
%ifdef PP_Q4_MTP
extern k_mtp_eh_q5k
; Only a single token shares one embedding across the four HC rows.
; Keep the pack + generic dispatcher for other GGUFs and multi-token sync.
%macro MTP_DIRECT_EH 1
    cmp qword [batch],1
    jne %%fallback
    cmp qword [dim],2048
    jne %%fallback
    mov rdx,[mtp_eh_t]
    cmp dword [rdx+tensor.type],13
    jne %%fallback
    cmp dword [rdx+tensor.k],4096
    jne %%fallback
    cmp dword [rdx+tensor.n],2048
    jne %%fallback
    WEIGHT_VA 0x00,rdx
    ARG64_AT 0x08,[sx_norm]
    ARG64_AT 0x10,[sR]
    mov dword [args+0x18],2048
    mov dword [args+0x1c],4096
    mov eax,[rdx+tensor.row]
    mov [args+0x20],eax
    mov dword [args+0x24],0
    ARG64_AT 0x28,[sR_norm]
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_mtp_eh_q5k,512,128,64,1024
    jmp %1
%%fallback:
%endmacro
%endif
%endif

; RDI=R_in_va, RSI=tok_ids_host, EDX=n (1..MTP_CHUNK), RCX=kv_pos, R8D=want_draft (0/1).
; Output: sR holds updated [n, 4*dim]; if want_draft!=0, returns EAX = drafted token ID.
; ============================================================================
mtp_run_block40:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                     ; R_in_va
    mov r13,rsi                     ; tok_ids_host
    mov r14d,edx                    ; n
    mov r15,rcx                     ; kv_pos
    mov ebx,r8d                     ; want_draft
    push qword [position]
    push qword [batch]

    ; Stage token IDs & RoPE for kv_pos .. kv_pos + n - 1
    mov rdi,[token_ids_va]
    mov rsi,r13
    mov ecx,r14d
%ifdef SASS_SM120
    movzx eax,byte [mtp_pad_last]
    sub ecx,eax
    rep movsd
    test eax,eax
    jz .tokens_staged
    mov eax,[rsi-4]                 ; any valid token: repeat the previous one
    stosd
.tokens_staged:
%else
    rep movsd
%endif
    mov [position],r15
    mov [batch],r14
    mov rdx,[state_va]
    mov [rdx+4],r15d                ; start_pos = kv_pos
    mov [rdx+8],r14d                ; batch = n
    call compute_rope_angles
    sfence

    mov rax,[qmd_pool]
    mov [target_pool],rax

    ; 1. Embedding lookup -> sx [n, dim]
    mov rdi,[token_ids_va]
    call emit_embed

    ; 2. enorm(sx) -> sx_norm [n, dim]
    mov rdi,[sx]
    mov rsi,[mtp_enorm_t]
    mov rdx,[sx_norm]
    mov rcx,r14
    call emit_rmsnorm

    ; 3. hnorm(R_in) -> sR_norm [n, 4*dim] (per-stream RMSNorm)
    mov rdi,r12
    mov rsi,[mtp_hnorm_t]
    mov rdx,[sR_norm]
    call emit_hc_norm4

    ; 4. Pack [sx_norm | sR_norm[c]] -> s_mtp_eh [n*4, 2*dim]
%ifmacro MTP_DIRECT_EH 1
    MTP_DIRECT_EH .eh_ready
%endif
    ARG64_AT 0x00,[sx_norm]
    ARG64_AT 0x08,[sR_norm]
    ARG64_AT 0x10,[s_mtp_eh]
    ARG32_AT 0x18,[dim]
    mov dword [grid_y],4
    mov [grid_z],r14d
    mov rsi,[dim]
    add rsi,255
    shr rsi,8
    OP_EX k_mtp_pack_eh,rsi,256,32,1024
    mov dword [grid_z],1

    ; 5. sR = s_mtp_eh @ eh_proj.T ([n*4, 4096] -> [n*4, 2048] == [n, 8192])
    mov rax,r14
    shl rax,2
    mov [batch],rax
    mov rdi,[mtp_eh_t]
    mov rsi,[s_mtp_eh]
    mov rdx,[sR]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov [batch],r14

%ifmacro MTP_DIRECT_EH 1
.eh_ready:
%endif
    ; 6. Run blk.40 (QSA + MoE + HC) via emit_one_layer!
    mov r12,[nlayer]                ; 40
    mov rax,r12
    imul rax,320
    lea r13,[layers+rax]
    mov rax,r12
    shl rax,4
    lea r14,[state_ptrs+rax]
    call emit_one_layer

    ; 7. Optional draft head + argmax -> [state_va + 0x20]
    test ebx,ebx
    jz .mtp_b40_flush
    mov qword [batch],1
    mov rdi,[sR]
    mov rsi,[mtp_hcn_t]
    mov rdx,[mtp_hcd_t]
    mov rcx,[mtp_hcu_t]
    xor r8d,r8d
    mov r9,[snorm]
    call emit_hc_read
    mov rdi,[lm_head]
    mov rsi,[snorm]
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[state_va]
    add rdi,0x20
    call emit_argmax_at
.mtp_b40_flush:
    call flush_graph
    pop qword [batch]
    pop qword [position]
    xor eax,eax
    test ebx,ebx
    jz .mtp_b40_ret
    mov rdx,[state_va]
    mov eax,[rdx+0x20]
.mtp_b40_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Sync/rollback any unconsumed speculative queue before forward() or mismatched decode.
; ============================================================================
mtp_sync_before_forward:
    mov eax,[mtp_q_head]
    cmp eax,[mtp_q_tail]
    jae .sync_done
    mov rdx,[qmd_pool]
    mov [target_pool],rdx
    mov ecx,[ple_prev_snap+rax*8]   ; host ple_prev for the accepted prefix
    mov [ple_prev],ecx
    mov ecx,[ple_prev_snap+rax*8+4]
    mov [ple_prev+4],ecx
    cmp byte [mtp_q_sampled],0
    je .sync_rng_kept
    ; Drawn tokens past the emitted ones are dropped: rewind the RNG to the last
    ; emitted draw, so the next turn sees the same RNG as without MTP.
    mov rcx,[mtp_rng+rax*8]
    mov [rng_state],rcx
.sync_rng_kept:
    mov edi,eax
    call mtp_emit_restore_snap
    call flush_graph
    mov dword [mtp_q_head],0
    mov dword [mtp_q_tail],0
    mov rax,[position]
    dec rax
    mov [mtp_pos],rax
    mov byte [mtp_has_R],1
.sync_done:
    ret

; ============================================================================
; Advance MTP (blk.40) KV cache after trunk forward() completes.
; Reads [mtp_fwd_ids], [mtp_fwd_n], [head_in] (= sR[L-1]).
; ============================================================================
mtp_after_forward:
    push rbx
    push r12
    push r13
    push r14
    mov r12,[mtp_fwd_ids]
    mov r13d,[mtp_fwd_n]            ; L >= 1

    ; 1. Save sR[L-1] -> s_mtp_R_next (and sR[0] -> s_mtp_R_save if L>1 && has_R)
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[s_mtp_R_next]
    mov rsi,[head_in]
    mov edx,[hc_dim]
    call emit_vram_copy
    cmp r13d,1
    jbe .af_no_save0
    cmp byte [mtp_has_R],0
    je .af_no_save0
    mov rdi,[s_mtp_R_save]
    mov rsi,[sR]
    mov edx,[hc_dim]
    call emit_vram_copy
.af_no_save0:
    call flush_graph

    ; 2. Bridge pair (s_mtp_R_last, tok[0]) if mtp_has_R != 0
    cmp byte [mtp_has_R],0
    je .af_pairs
    mov rdi,[s_mtp_R_last]
    mov rsi,r12
    mov edx,1
    mov rcx,[mtp_pos]
    xor r8d,r8d
    call mtp_run_block40
    inc qword [mtp_pos]
    cmp r13d,1
    jbe .af_fin
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[sR]
    mov rsi,[s_mtp_R_save]
    mov edx,[hc_dim]
    call emit_vram_copy
    call flush_graph

.af_pairs:
    ; 3. Intra-chunk pairs (sR[idx], tok[idx+1]) for idx = 0 .. L-2 in MTP_CHUNK batches
    cmp r13d,1
    jbe .af_fin
    xor ebx,ebx                     ; idx = 0
    lea r14d,[r13d-1]               ; total_pairs = L - 1
%ifdef SASS_SM120
    ; Flash prefill needs the position and the batch to be multiples of 16, and a full
    ; chunk has 511 pairs. Round up with a placeholder pair: attention is causal, so it
    ; changes no other pair, and the next bridge or draft rewrites its KV position.
    mov eax,r13d
    or eax,[mtp_pos]
    test eax,15
    jnz .af_lp
    mov r14d,r13d
    mov byte [mtp_pad_last],1
%endif
.af_lp:
    cmp ebx,r14d
    jae .af_fin
    mov edx,r14d
    sub edx,ebx
    cmp edx,MTP_CHUNK
    jbe .af_n_ok
    mov edx,MTP_CHUNK
.af_n_ok:
%ifdef SASS_SM120
    test dword [mtp_pos],15
    jnz .af_n_set
    cmp edx,16
    jb .af_n_set
    and edx,~15                     ; keep the batch on flash prefill, leave the rest
.af_n_set:
%endif
    push rdx
    mov rdi,[hc_dim]
    shl rdi,2
    imul rdi,rbx
    add rdi,[sR]
    lea rsi,[r12+rbx*4+4]
    mov rcx,[mtp_pos]
    xor r8d,r8d
    call mtp_run_block40
    pop rdx
    add [mtp_pos],rdx
    add ebx,edx
%ifdef SASS_SM120
    cmp byte [mtp_pad_last],0
    je .af_lp
    dec qword [mtp_pos]             ; the placeholder pair does not count
    mov byte [mtp_pad_last],0
%endif
    jmp .af_lp

.af_fin:
    ; 4. s_mtp_R_last = s_mtp_R_next, head_in = s_mtp_R_last, mtp_has_R = 1
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[s_mtp_R_last]
    mov rsi,[s_mtp_R_next]
    mov edx,[hc_dim]
    call emit_vram_copy
    call flush_graph
    mov rax,[s_mtp_R_last]
    mov [head_in],rax
    mov byte [mtp_has_R],1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Pre-bake all static MTP QMD graphs (verify, draft0, draft1, restore0..3) into VRAM!
; ============================================================================
build_mtp_draft_graphs:
    push rbx
    push r12
    push r13
    push r14
    push qword [batch]
    cmp qword [mtp_pos],DECODE_LONG_POSITION
    setae byte [mtp_draft_long]
%ifndef SASS_SM120
    mov byte [mtp_draft_sparse],0
    cmp byte [q4_has_indexer],0
    je .bmd_sp_set
    cmp qword [mtp_pos],2051
    setae byte [mtp_draft_sparse]
.bmd_sp_set:
%endif

    ; Helper inline: bake draft0 (R_in = s_mtp_R_last) then draft1 (R_in = sR)
    xor ebx,ebx
.bmd_lp:
    mov rax,[mtp_draft_pool0]
    mov rdx,[s_mtp_R_last]
    test ebx,ebx
    jz .bmd_sel
    mov rax,[mtp_draft_pool1]
    mov rdx,[sR]
.bmd_sel:
    push rax
    push rdx
    mov [target_pool],rax
    mov qword [pending],0
    mov qword [batch],1
    mov rdi,[token_ids_va]
    call emit_embed
    mov rdi,[sx]
    mov rsi,[mtp_enorm_t]
    mov rdx,[sx_norm]
    mov ecx,1
    call emit_rmsnorm
    pop rdi                         ; R_in
    mov rsi,[mtp_hnorm_t]
    mov rdx,[sR_norm]
    call emit_hc_norm4
%ifmacro MTP_DIRECT_EH 1
    MTP_DIRECT_EH .draft_eh_ready
%endif
    ARG64_AT 0x00,[sx_norm]
    ARG64_AT 0x08,[sR_norm]
    ARG64_AT 0x10,[s_mtp_eh]
    ARG32_AT 0x18,[dim]
    mov dword [grid_y],4
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,255
    shr rsi,8
    OP_EX k_mtp_pack_eh,rsi,256,32,1024
    mov qword [batch],4
    mov rdi,[mtp_eh_t]
    mov rsi,[s_mtp_eh]
    mov rdx,[sR]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov qword [batch],1
%ifmacro MTP_DIRECT_EH 1
.draft_eh_ready:
%endif
    mov r12,[nlayer]
    mov rax,r12
    imul rax,320
    lea r13,[layers+rax]
    mov rax,r12
    shl rax,4
    lea r14,[state_ptrs+rax]
    push qword [position]
    mov rax,[mtp_pos]
    mov [position],rax
    call emit_one_layer
    pop qword [position]
    mov qword [batch],1
    mov rdi,[sR]
    mov rsi,[mtp_hcn_t]
    mov rdx,[mtp_hcd_t]
    mov rcx,[mtp_hcu_t]
    xor r8d,r8d
    mov r9,[snorm]
    call emit_hc_read
    mov rdi,[lm_head]
    mov rsi,[snorm]
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[state_va]
    add rdi,0x20
    call emit_argmax_at
    pop rdi                         ; pool VA
    cmp qword [pending],MTP_DRAFT_QMDS
    ja bad_shape
    call bake_static_pool
    test ebx,ebx
    jnz .bmd_st1
    mov [mtp_draft_cnt0],rax
    jmp .bmd_nxt
.bmd_st1:
    mov [mtp_draft_cnt1],rax
.bmd_nxt:
    inc ebx
    cmp ebx,2
    jb .bmd_lp

    mov rax,[qmd_pool]
    mov [target_pool],rax
    pop qword [batch]
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

build_mtp_verify_graph:
    push rbx
    push qword [batch]
    cmp qword [position],DECODE_LONG_POSITION
    setae byte [mtp_verify_long]
%ifndef SASS_SM120
    mov byte [mtp_verify_sparse],0
    cmp byte [q4_has_indexer],0
    je .bmv_sp_set
    mov rax,[position]
    add rax,MTP_K+1
    cmp rax,2052
    setae byte [mtp_verify_sparse]
.bmv_sp_set:
%endif
    mov rax,[mtp_verify_pool]
    mov [target_pool],rax
    mov qword [pending],0
    mov qword [batch],MTP_K+1
    mov byte [mtp_verify_snap],1
    mov rdi,[token_ids_va]
    call emit_forward_layers
    mov rdi,[s_mtp_R_snap]
    mov rsi,[sR]
    mov edx,[hc_dim]
    imul edx,MTP_K
    call emit_vram_copy
    mov qword [batch],MTP_K+1
    mov rdi,[sR]
    mov rsi,[out_hc_norm]
    mov rdx,[out_hc_down]
    mov rcx,[out_hc_up]
    xor r8d,r8d
    mov r9,[snorm]
    call emit_hc_read
    mov rdi,[lm_head]
    mov rsi,[snorm]
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov byte [mtp_verify_snap],0    ; the output head must use decode arithmetic too
    xor ebx,ebx
.bmg_am:
    mov rsi,[vocab]
    shl rsi,2
    imul rsi,rbx
    add rsi,[logits]
    mov rdi,[state_va]
    lea rdi,[rdi+0x20+rbx*4]
    call emit_argmax_from
    inc ebx
    cmp ebx,MTP_K+1
    jb .bmg_am
    mov rdi,[mtp_verify_pool]
    cmp qword [pending],MTP_VERIFY_QMDS
    ja bad_shape
    call bake_static_pool
    mov [mtp_verify_cnt],rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
    pop qword [batch]
    pop rbx
    ret

build_mtp_graphs:
    cmp byte [mtp_graphs_ready],0
    jne .bmg_done
    push rbx
    push qword [batch]

    ; 1. Bake mtp_verify_pool (K + 1 tokens, snapshots, batched head and argmaxes)
    call build_mtp_verify_graph

    ; 2. Bake mtp_rst_pools[0..2] (restore snap[slot]) and mtp_rst_pools[3] (sR[3] -> s_mtp_R_last)
    xor ebx,ebx
.bmg_rst:
    mov rax,[mtp_rst_pools+rbx*8]
    mov [target_pool],rax
    mov qword [pending],0
    cmp ebx,MTP_K
    jae .bmg_rst_all
    mov edi,ebx
    call mtp_emit_restore_snap
    jmp .bmg_rst_bake
.bmg_rst_all:
    mov rsi,[hc_dim]
    shl rsi,2
    imul rsi,MTP_K
    add rsi,[sR]
    mov rdi,[s_mtp_R_last]
    mov edx,[hc_dim]
    call emit_vram_copy
.bmg_rst_bake:
    mov rdi,[mtp_rst_pools+rbx*8]
    call bake_static_pool
    mov [mtp_rst_cnts+rbx*8],rax
    inc ebx
    cmp ebx,MTP_K+1
    jb .bmg_rst

    ; 3. Bake mtp_draft_pool0 & mtp_draft_pool1
    call build_mtp_draft_graphs

    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov byte [mtp_graphs_ready],1
    pop qword [batch]
    pop rbx
.bmg_done:
    ret

; Fast static-pool single draft step: EDI = tok_id, RSI = kv_pos, EDX = pool_idx (0 or 1) -> EAX = draft_tok
mtp_run_static_draft:
    push rbx
    push r12
    push qword [position]
    push qword [batch]
    mov ebx,edx
    mov r12,rsi
    ; Rebake draft pools when kv_pos crosses the decode boundary.
    cmp r12,DECODE_LONG_POSITION
    setae al
    cmp al,[mtp_draft_long]
    jne .msd_rebake
%ifndef SASS_SM120
    xor eax,eax
    cmp byte [q4_has_indexer],0
    je .msd_chk_sp
    cmp r12,2051
    setae al
.msd_chk_sp:
    cmp al,[mtp_draft_sparse]
    je .msd_ready
%else
    jmp .msd_ready
%endif
.msd_rebake:
    push rdi
    push qword [mtp_pos]
    mov [mtp_pos],r12
    call build_mtp_draft_graphs
    pop qword [mtp_pos]
    pop rdi
.msd_ready:
    mov rdx,[token_ids_va]
    mov [rdx],edi
    mov [position],r12
    mov qword [batch],1
    mov rdx,[state_va]
    mov [rdx+4],r12d
    mov dword [rdx+8],1
    call compute_rope_angles
    mov rdi,[mtp_draft_pool0]
    mov rsi,[mtp_draft_cnt0]
    test ebx,ebx
    jz .msd_go
    mov rdi,[mtp_draft_pool1]
    mov rsi,[mtp_draft_cnt1]
.msd_go:
    call run_static_pool
    pop qword [batch]
    pop qword [position]
    mov rdx,[state_va]
    mov eax,[rdx+0x20]
    pop r12
    pop rbx
    ret

; decode_and_sample: EDI = input token ID -> EAX = sampled next token ID.
; Same result as decode_step_and_head followed by sample_logits. At T > 0 Qwen4's
; MTP draft is checked by sampling the verified rows in order with the same RNG draws,
; so the tokens match single-token decode for the same seed.
; SM120 only: the SM86 verify head is not shown to be bit-identical to single-token
; decode (build_mtp_verify_graph clears mtp_verify_snap before it), so SM86 stays
; single-token at T > 0.
decode_and_sample:
%ifdef SASS_SM120
    cmp byte [mtp_ready],0
    je .plain
    cmp dword [temperature],0
    je .plain
    cmp qword [sample_gate],0       ; a gate's state advances with each emitted token
    jne .plain
%ifdef RESIDENT_TOP2
    cmp qword [resident_pairs],0
    jne .plain
%endif
    mov eax,edi
    cmp rax,[vocab]
    jae bad_vocab
    mov byte [mtp_sampling],1
    call mtp_decode_step_and_head
    mov byte [mtp_sampling],0
    ret
.plain:
%endif
    ; No mtp_sync_before_forward here: the mode never changes within a turn, so the
    ; single-token path finds no queued drafts (greedy MTP manages its own queue).
    call decode_step_and_head
    jmp sample_logits

; ============================================================================
; MTP Speculative Decode: EDI = input token ID -> EAX = next greedy token ID.
; ============================================================================
mtp_decode_step_and_head:
    ; 1. Fast queue check (zero GPU launches on accepted drafts!)
    mov eax,[mtp_q_head]
    cmp eax,[mtp_q_tail]
    jae .mtp_need_round
    cmp edi,[mtp_q_in+rax*4]
    jne .mtp_q_mismatch
    mov ecx,[mtp_q_out+rax*4]
    inc eax
    mov [mtp_q_head],eax
    inc qword [position]
    mov eax,ecx
    ret
.mtp_q_mismatch:
    push rdi
    call mtp_sync_before_forward
    pop rdi

.mtp_need_round:
    ; Fallback to single-token decode if mtp_has_R == 0 or near max_seq
    cmp byte [mtp_has_R],0
    je .mtp_single_fb
    mov rax,[position]
    add rax,MTP_K+2
    cmp rax,[max_seq]
    ja .mtp_single_fb
    ; One verify batch cannot mix the two attention kernels.
    mov rax,[position]
    cmp rax,DECODE_LONG_POSITION
    jae .mtp_round
    add rax,MTP_K
    cmp rax,DECODE_LONG_POSITION
    jae .mtp_single_fb
.mtp_round:

%ifdef PAGED_MTP
    call kv_cover_verify
%endif
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov [mtp_vtoks],edi             ; vtoks[0] = tok_0

    ; 2. Draft MTP_K tokens via pre-baked blk.40 pools (zero QMD rebuild!)
    mov edi,[mtp_vtoks+0]
    mov rsi,[mtp_pos]
    xor edx,edx
    call mtp_run_static_draft
    mov [mtp_vtoks+4],eax           ; d1
%if MTP_K >= 2
    mov edi,eax
    mov rsi,[mtp_pos]
    inc rsi
    mov edx,1
    call mtp_run_static_draft
    mov [mtp_vtoks+8],eax           ; d2
%endif
%if MTP_K >= 3
    mov edi,eax
    mov rsi,[mtp_pos]
    add rsi,2
    mov edx,1
    call mtp_run_static_draft
    mov [mtp_vtoks+12],eax          ; d3
%endif

    ; 3. Record ple_prev snapshots before staging PLE for [tok_0, d1..dK]
    mov eax,[ple_prev+4]
    mov [ple_prev_snap+0],eax
    mov eax,[mtp_vtoks+0]
    mov [ple_prev_snap+4],eax       ; snap[0] = [old_prev1, tok_0]
%if MTP_K >= 2
    mov [ple_prev_snap+8],eax
    mov eax,[mtp_vtoks+4]
    mov [ple_prev_snap+12],eax      ; snap[1] = [tok_0, d1]
%endif
%if MTP_K >= 3
    mov [ple_prev_snap+16],eax
    mov eax,[mtp_vtoks+8]
    mov [ple_prev_snap+20],eax      ; snap[2] = [d1, d2]
%endif

    lea rsi,[mtp_vtoks]
    mov edx,MTP_K+1
    call qwen4_ple_stage

    ; 4. Trunk verify batch = K + 1 via the pre-baked mtp_verify_pool.
    ; Match the persistent decode graph when it switches to striped attention.
    cmp qword [position],DECODE_LONG_POSITION
    setae al
    cmp al,[mtp_verify_long]
    jne .mtp_ver_rebake
%ifndef SASS_SM120
    xor eax,eax
    cmp byte [q4_has_indexer],0
    je .mtp_ver_chk_sp
    mov rdx,[position]
    add rdx,MTP_K+1
    cmp rdx,2052
    setae al
.mtp_ver_chk_sp:
    cmp al,[mtp_verify_sparse]
    je .mtp_ver_ready
%else
    jmp .mtp_ver_ready
%endif
.mtp_ver_rebake:
    call build_mtp_verify_graph
.mtp_ver_ready:
    mov rdi,[token_ids_va]
    lea rsi,[mtp_vtoks]
    mov ecx,MTP_K+1
    rep movsd
    mov qword [batch],MTP_K+1
    mov rdx,[state_va]
    mov eax,[position]
    mov [rdx+4],eax
    mov dword [rdx+8],MTP_K+1
%ifdef GSQ_MMQ
%assign row 1
%rep MTP_K
    inc eax
    mov [rdx+0x40+row*4],eax
%assign row row+1
%endrep
%endif
    call compute_rope_angles
    mov rdi,[mtp_verify_pool]
    mov rsi,[mtp_verify_cnt]
    call run_static_pool

    ; 5. Compare verified predictions p[0..K] against drafts d[1..K]
    mov rdx,[state_va]
    mov r12d,[rdx+0x20]             ; p0
    mov r13d,[rdx+0x24]             ; p1
    mov r14d,[rdx+0x28]             ; p2
    mov r15d,[rdx+0x2c]             ; p3
    xor ebx,ebx                     ; n_acc = 0
    cmp byte [mtp_sampling],0
    je .mtp_cmp
    ; T > 0: sample row i as single-token decode would after token i of the batch
    ; (position = pos + 1 + i, draft d_i in the history), and accept draft d_(i+1) only
    ; if it is the token drawn. Rows are drawn in order and only while the drafts hold,
    ; so the RNG advances once per emitted token, as without MTP.
    mov rbp,[position]
.mtp_row:
    test ebx,ebx
    jz .mtp_draw
    mov eax,[mtp_vtoks+rbx*4]       ; d_i, accepted
    lea rcx,[rbp+rbx]
    mov [sample_history+rcx*4],eax
.mtp_draw:
    lea rax,[rbp+rbx+1]
    mov [position],rax
    mov rsi,[vocab]
    shl rsi,2
    imul rsi,rbx
    add rsi,[logits]
    call sample_logits.from
    mov [mtp_samp+rbx*4],eax
    mov rcx,[rng_state]
    mov [mtp_rng+rbx*8],rcx
    cmp ebx,MTP_K
    jae .mtp_drawn
    cmp eax,[tok_end]               ; generation stops there: draw no further row
    je .mtp_drawn
    cmp eax,[mtp_vtoks+4+rbx*4]
    jne .mtp_drawn
    inc ebx
    jmp .mtp_row
.mtp_drawn:
    mov [position],rbp
    mov r12d,[mtp_samp+0]           ; s0..s3 take the place of p0..p3
    mov r13d,[mtp_samp+4]
    mov r14d,[mtp_samp+8]
    mov r15d,[mtp_samp+12]
    mov byte [mtp_q_sampled],1
    jmp .mtp_acc_done
.mtp_cmp:
    mov byte [mtp_q_sampled],0
    cmp r12d,[mtp_vtoks+4]
    jne .mtp_acc_done
    mov ebx,1
%if MTP_K >= 2
    cmp r13d,[mtp_vtoks+8]
    jne .mtp_acc_done
    mov ebx,2
%endif
%if MTP_K >= 3
    cmp r14d,[mtp_vtoks+12]
    jne .mtp_acc_done
    mov ebx,3
%endif
.mtp_acc_done:
    inc qword [mtp_draft_rounds]
    add [mtp_draft_acc],rbx

    ; 6. Finalize GPU state at slot n_acc (0..K) via pre-baked mtp_rst_pools[n_acc]!
    cmp ebx,MTP_K
    jae .mtp_rst_go
    mov eax,[ple_prev_snap+rbx*8]
    mov [ple_prev],eax
    mov eax,[ple_prev_snap+rbx*8+4]
    mov [ple_prev+4],eax
.mtp_rst_go:
    mov rdi,[mtp_rst_pools+rbx*8]
    mov rsi,[mtp_rst_cnts+rbx*8]
    call run_static_pool
%ifdef GSQ_MMQ
    ; On a full accept the final proposed input was never fed to block 40.
    ; Complete its KV row with the verified predecessor before advancing.
    cmp ebx,MTP_K
    jne .draft_caught_up
    imul rdi,[hc_dim],4*(MTP_K-1)
    add rdi,[s_mtp_R_snap]
    lea rsi,[mtp_vtoks+4*MTP_K]
    mov edx,1
    mov rcx,[mtp_pos]
    add rcx,MTP_K
    xor r8d,r8d
    call mtp_run_block40
.draft_caught_up:
%endif

    ; 7. Advance mtp_pos by 1 + n_acc and populate verified lookahead queue!
    lea rax,[rbx+1]
    add [mtp_pos],rax
    mov dword [mtp_q_head],0
    mov [mtp_q_tail],ebx
    mov [mtp_q_in+0],r12d
    mov [mtp_q_out+0],r13d
    mov [mtp_q_in+4],r13d
    mov [mtp_q_out+4],r14d
    mov [mtp_q_in+8],r14d
    mov [mtp_q_out+8],r15d

    inc qword [position]
    mov rax,[s_mtp_R_last]
    mov [head_in],rax
    mov eax,r12d                    ; return p0!
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.mtp_single_fb:
    ; Single-token decode fallback (keeps MTP KV & s_mtp_R_last aligned!)
    push rbx
    push r12
    mov ebx,edi                     ; save tok_0
    call decode_step_and_head.single
    mov r12d,eax                    ; save next_tok
    cmp byte [mtp_sampling],0
    je .fb_greedy
    call sample_logits              ; before blk.40 runs: [logits] holds the trunk row
    mov r12d,eax
.fb_greedy:
    mov [mtp_vtoks],ebx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    cmp byte [mtp_has_R],0
    je .fb_first
    mov rdi,[s_mtp_R_next]
    mov rsi,[sR]
    mov edx,[hc_dim]
    call emit_vram_copy
    call flush_graph
    mov rdi,[s_mtp_R_last]
    lea rsi,[mtp_vtoks]
    mov edx,1
    mov rcx,[mtp_pos]
    xor r8d,r8d
    call mtp_run_block40
    inc qword [mtp_pos]
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[s_mtp_R_last]
    mov rsi,[s_mtp_R_next]
    mov edx,[hc_dim]
    call emit_vram_copy
    call flush_graph
    jmp .fb_done
.fb_first:
    mov rdi,[s_mtp_R_last]
    mov rsi,[sR]
    mov edx,[hc_dim]
    call emit_vram_copy
    call flush_graph
    mov rax,[position]
    dec rax
    mov [mtp_pos],rax
    mov byte [mtp_has_R],1
.fb_done:
    mov rax,[s_mtp_R_last]
    mov [head_in],rax
    mov eax,r12d
    pop r12
    pop rbx
    ret
