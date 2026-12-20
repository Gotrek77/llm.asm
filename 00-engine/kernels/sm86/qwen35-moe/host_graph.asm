%ifndef NO_P21_ROUTER_SK4
%ifndef P21_ROUTER_SK4
%define P21_ROUTER_SK4
%endif
%endif
; [GHI] Default-off P20 cuts that regressed on RTX 5090 silicon (opt-in via -DP20_*)
%ifndef P20_MOE_UNROLL
%define NO_P20_MOE_UNROLL
%endif
%ifndef P20_IMMA_64X64
%define NO_P20_IMMA_64X64
%endif
%define MAX_WIDTH 32768
%ifdef SASS_SM120
%ifndef NO_HC_DOWN_IMMA
%define HC_DOWN_IMMA
%define HC_DOWN_K 8192
%define HC_DOWN_M 256
%endif
%endif
%ifndef SASS_SM120
extern k_flash256_qsa, k_flash256_qsa_sparse
%ifndef SASS_SM120
extern k_flash256_qsa_gqa8, k_flash256_qsa_sparse_gqa8
%endif
extern k_flash256_dec_gqa8, k_flash256_dec_gqa8_sparse
; Pack prefill GEMM table entries (kernels.asm, pack_prefill_gemm_tab)
%define PFE_LAYOUT  4
%define PFE_KERNEL  8
%define PFE_DW17    16
%define PFE_TM_SH   28
%define PFE_TN_SH   32
%define PFE_BLOCK   36
%define PFE_REGS    40
%define PFE_SMEM    44
%define PFE_PREP    48
%define PFE_POST    56
%define PFE_SK      64
%define PFE_WALIGN  68
%define PFE_SIZE    72
%define PFL_GGUF    1
%define KQ_MIN_BATCH 16
%define KQ_FX_BYTES (256 * 128 * 64 * 4) ; stream-K partial tiles (<= 256 CTAs)
%ifdef Q4_DOWN_PAIR
extern k_q4_down_pair
%endif
extern pack_prefill_gemm_tab, pack_prefill_gemm_n
extern k_swiglu_quant_q8_batch
extern k_mv_q4kg, k_mv_q5kg, k_swiglu_q8_1_vec, k_quant_q8_xs_batch, k_swiglu_quant_q8_xs_batch
%ifndef GPU_SM_COUNT_LOCAL
extern gpu_sm_count                   ; enabled SMs (0: unknown -> 80)
%endif
%endif
%define DWY_REC_BYTES 34832           ; kernels_sm120.asm DWY_REC
%ifdef SASS_SM120
; D3: the D2 fused router (k_router_(norm_)gemv2048_rank, 257 CTAs + one-CTA rank) ran
; slower than k_router_gemv2048 + k_router_rank256 on the RTX 5090, so it is now
; opt-in with -DD2_ROUTER. -DNO_D2_ROUTER is still accepted.
%ifndef D2_ROUTER
%ifndef NO_D2_ROUTER
%define NO_D2_ROUTER
%endif
%endif
; D4: four D3 cuts measured slower on the RTX 5090 bisect of 9fe510f (X staged in SMEM
; behind BAR.SYNC, or more than 64 registers): k_gemv_q8_dp4a_k2048 (+97 us),
; k_moe_gu_shared_dp4a_smem (+88 us), k_moe_down_q5k_shared_pf (+18 us) and
; k_gemv_q8_dp4a_k4096_2w (+8 us). Each is now opt-in: -DD3_Q8_K2048, -DD3_MOE_GU_SMEM,
; -DD3_MOE_DOWN_PF, -DD3_Q8_K4096_2W. The -DNO_D3_* names are still accepted.
%ifndef D3_Q8_K2048
%ifndef NO_D3_Q8_K2048
%define NO_D3_Q8_K2048
%endif
%endif
%ifndef D3_MOE_GU_SMEM
%ifndef NO_D3_MOE_GU_SMEM
%define NO_D3_MOE_GU_SMEM
%endif
%endif
%ifndef D3_MOE_DOWN_PF
%ifndef NO_D3_MOE_DOWN_4W
%define NO_D3_MOE_DOWN_4W
%endif
%endif
%ifndef D3_Q8_K4096_2W
%ifndef NO_D3_Q8_K4096_4W
%define NO_D3_Q8_K4096_4W
%endif
%endif
; D6: four D5 cuts regressed tg128 on the RTX 5090 and the D6 baseline (434.5 tok/s)
; runs without them: k_moe_down_q5k_shared_4w, k_matvec_q6_k_q8_1_argmax46,
; k_router_norm_bf16_rank_pf and k_gemv_q8_dp4a_k4096_l1w2. Each is now opt-in:
; -DD5_MOE_DOWN_4W, -DD5_LMHEAD_46R, -DD5_ROUTER_FAST, -DD5_K4096_4W. The -DNO_D5_*
; names are still accepted.
%ifndef D5_MOE_DOWN_4W
%ifndef NO_D5_MOE_DOWN_4W
%define NO_D5_MOE_DOWN_4W
%endif
%endif
%ifndef D5_LMHEAD_46R
%ifndef NO_D5_LMHEAD_46R
%define NO_D5_LMHEAD_46R
%endif
%endif
%ifndef D5_ROUTER_FAST
%ifndef NO_D5_ROUTER_FAST
%define NO_D5_ROUTER_FAST
%endif
%endif
%ifndef D5_K4096_4W
%ifndef NO_D5_K4096_4W
%define NO_D5_K4096_4W
%endif
%endif
%endif
section .rodata
recurrent_key: db 'attention.recurrent_layers',0
one: dd 1.0
state_err: db 'Unsupported model geometry or tensor',10,0
seq_err: db 'Maximum sequence length exceeded',10,0
emb_name: db 'token_embd.weight',0
lm_name: db 'output.weight',0
final_norm_name: db 'output_norm.weight',0
%macro TABLE 1-2 0
    dq %1 %+ _f32,%1 %+ _f16,0,0,0,0,0,0,%1 %+ _q8,0,0,0
    dq %1 %+ _q4k,%1 %+ _q5k,%1 %+ _q6k
%if %2
    dq 0,%1 %+ _iq2xxs,%1 %+ _iq2xs,%1 %+ _iq3xxs,0,0,%1 %+ _iq3s,%1 %+ _iq2s
    dq %1 %+ _iq4xs,0,0,0,0,0,%1 %+ _iq1m,%1 %+ _bf16
%else
    dq 0,0,0,0,0,0,0,0,%1 %+ _iq4xs,0,0,0,0,0,0,%1 %+ _bf16
%endif
%endmacro
gemv_types: TABLE k_gemv
embed_types: TABLE k_embed
%ifdef QWEN4_GSQ
expert_gate_up_types: TABLE k_moe_expert_gate_up_swiglu,1
expert_down_types: TABLE k_moe_expert_down_accum,1
%else
expert_gate_up_types: TABLE k_moe_expert_gate_up_swiglu
expert_down_types: TABLE k_moe_expert_down_accum
%endif
section .bss
nlayer: resq 1
nlinear: resq 1
interval: resq 1
recurrent_flags: resq 1
dim: resq 1
nhead: resq 1
nkv: resq 1
gqa_shift: resq 1
hdim: resq 1
rope_dim: resq 1
theta: resq 1
epsilon: resq 1
hkey: resq 1
hvalue: resq 1
experts: resq 1
topk: resq 1
qwidth: resq 1
kvwidth: resq 1
keywidth: resq 1
valuewidth: resq 1
convwidth: resq 1
vocab: resq 1
ffwidth: resq 1
sharedwidth: resq 1
expert_scale: resq 1
embed: resq 1
lm_head: resq 1
final_norm: resq 1
max_seq: resq 1
position: resq 1
batch: resq 1
keybuf: resb 128
layers: resq 64*40
state_ptrs: resq 64*2
ssm_bytes: resq 1
conv_bytes: resq 1
kv_bytes: resq 1
temp: resq 1
; 20 activation buffers (CHUNK * MAX_WIDTH * 4 each)
sx: resq 1
sx_norm: resq 1
sqkv: resq 1
sz: resq 1
sa: resq 1
sb: resq 1
sconv: resq 1
sq: resq 1
sk: resq 1
sv: resq 1
sout: resq 1
snorm: resq 1
sgate: resq 1
sup: resq 1
sdn: resq 1
sroute: resq 1
ssroute: resq 1
sids: resq 1
sprob: resq 1
srouted: resq 1
s_exp_cnt: resq 1
s_exp_off: resq 1
s_sorted_tok: resq 1
s_sorted_slot: resq 1
s_sorted_prob: resq 1
s_moe_out: resq 1
route_deferred: resd 1
alignb 8
decode_q_input: resq 1
decode_q_len: resd 1             ; elements quantized from decode_q_input
alignb 8
imma_input: resq 1
imma_q: resq 1
imma_sc: resq 1
logits: resq 1
state_va: resq 1
token_ids_va: resq 1
kq_ss: resq 1                       ; Q4_K block sums of the Q8 rows (pack prefill GEMMs)
kq_ss_input: resq 1                 ; x whose sums kq_ss holds (0: none)
kq_fx: resq 1                       ; stream-K partial tiles of the pack prefill GEMMs
kq_gemm_off: resb 1                 ; 1 (--no-kq-gemm): none of the pack GEMMs and GEMVs,
                                    ; the alpha | beta GEMV or the general-width norm's Q8_1
kq_probe: resb 1                    ; 1: kq_pack_gemm only answers whether it would run
alignb 8
kq_m: resd 1                        ; GEMM rows for kq_pack_gemm (0: the tensor's n)
kq_ldy: resd 1                      ; Y row stride for kq_pack_gemm (0: the rows)
kq_cur_m: resd 1
kq_cur_ldy: resd 1
ab_src: resq 1                      ; alpha | beta GEMM rows for k_delta_gates_precompute
delta_ws: resq 1
%ifdef SASS_SM120
sk_part: resq 1
sk_ctr: resq 1
bk_hist: resq 1                     ; P22: router block histogram [32, 256] u32
bk_fused: resd 1                    ; P22: this layer's router built bk_hist
sab: resq 1                         ; P20: [CHUNK, 2 Hv] f32 alpha | beta GEMM output
pair_tensor: resb tensor_size       ; P20: stacked two-tensor view for emit_fast_gemv
p20_force: resb 1                   ; P20: 1 = IMMA 16x16 split-K tile, 2 = IMMA, any tile
p20_ab_fused: resb 1                ; P20: this layer's alpha | beta came from sab
%ifndef NO_P21_IMMA_MULTI
alignb 8
p21_seg: resq 6                     ; P21: up to three (tensor, Y_va) GEMM segments
p21_tile: resd 3                    ; P21: first 64-row tile of each segment
p21_nseg: resd 1
%endif
%ifdef P21_XF16
alignb 8
sx_norm_f16: resq 1                 ; P21: [CHUNK, dim] FP16 copy of the post-attention norm
rms_f16_va: resq 1                  ; P21: emit_rmsnorm's FP16 copy target (0 = none)
x_f16_ok: resb 1                    ; P21: sx_norm_f16 holds this layer's sx_norm
%endif
d2_shared_gu_done: resb 1
d2_norm_folded: resb 1
d4_norm_folded: resb 1
d4_conv_folded: resb 1
d7_gu_ranks: resb 1
d7_q8_sup: resb 1
d8_qk_fused: resb 1
alignb 8
router_bf16_base: resq 1            ; D3/D4: contiguous [nlayer * (1048576+4096)] BF16 decode router slab (separate from prefill tensor.imma!)
%endif
rope_va: resq 1
head_in: resq 1
kv_at: resq 1
rope_freq: resd 256
alignb 64
rope_host: resd CHUNK*256
%define ROPE_CACHE_N 1024
rope_cache: resd ROPE_CACHE_N*256
section .text
bad_shape:
    lea rdi,[state_err]
    jmp fatal
; Append a null-terminated string. Leave RDI on the terminating byte.
append_str:
    lodsb
    stosb
    test al,al
    jnz append_str
    dec rdi
    ret
; Read architecture-specific U32 or F32 scalar metadata, default zero.
parameter_address:
    push rdi
    lea rdi,[key_arch]
    call gg_meta
    mov rcx,[rax+4]
    lea rsi,[rax+12]
    lea rdi,[keybuf]
    rep movsb
    mov al,'.'
    stosb
    pop rsi
    call append_str
    lea rdi,[keybuf]
    jmp gg_meta
parameter:
    call parameter_address
    test rax,rax
    jz .done
    mov ecx,[rax]
    cmp ecx,4
    je .load
    cmp ecx,6
    jne bad_shape
.load:
    mov eax,[rax+4]
.done:
    ret
%macro PARAM 2
section .rodata
%%key: db %2,0
section .text
    lea rdi,[%%key]
    call parameter
    mov [%1],rax
%endmacro
%macro RANGE 3
    cmp qword [%1],%2
    jb bad_shape
    cmp qword [%1],%3
    ja bad_shape
%endmacro
%macro REQUIRED 2
    lea rdi,[%2]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [%1],rax
%endmacro
graph_init:
    PARAM nlayer,'block_count'
    PARAM interval,'full_attention_interval'
    cmp qword [interval],0
    jne .interval
    mov qword [interval],4
.interval:
    lea rdi,[recurrent_key]
    call parameter_address
    mov [recurrent_flags],rax
    test rax,rax
    jz .schedule
    cmp dword [rax],9
    jne bad_shape
    cmp dword [rax+4],7
    jne bad_shape
    mov rcx,[rax+8]
    cmp rcx,[nlayer]
    jb bad_shape
.schedule:
    PARAM dim,'embedding_length'
    PARAM nhead,'attention.head_count'
    PARAM nkv,'attention.head_count_kv'
    PARAM hdim,'attention.key_length'
    PARAM rope_dim,'rope.dimension_count'
    PARAM theta,'rope.freq_base'
    PARAM epsilon,'attention.layer_norm_rms_epsilon'
    PARAM hkey,'ssm.group_count'
    PARAM hvalue,'ssm.time_step_rank'
    PARAM experts,'expert_count'
    PARAM topk,'expert_used_count'
    PARAM expert_scale,'expert_weights_scale'
    cmp dword [expert_scale],0
    jne .scale
    mov dword [expert_scale],0x3f800000
.scale:
    cmp qword [experts],0
    jne .expert_width
    PARAM ffwidth,'feed_forward_length'
    jmp .ff_size
.expert_width:
    PARAM ffwidth,'expert_feed_forward_length'
    PARAM sharedwidth,'expert_shared_feed_forward_length'
    RANGE sharedwidth,32,MAX_WIDTH
    test byte [sharedwidth],31
    jnz bad_shape
.ff_size:
    RANGE ffwidth,32,MAX_WIDTH
    test byte [ffwidth],31
    jnz bad_shape
    PARAM temp,'ssm.state_size'
    RANGE temp,128,128
    PARAM temp,'ssm.conv_kernel'
    RANGE temp,4,4
    RANGE nlayer,1,64
    RANGE dim,32,4096
    RANGE nhead,1,64
    RANGE nkv,1,64
    RANGE hkey,1,32
    RANGE hvalue,1,64
    RANGE rope_dim,2,256
    RANGE max_seq,1,65536
    test byte [dim],31
    jnz bad_shape
    test byte [rope_dim],1
    jnz bad_shape
    RANGE experts,0,512
    RANGE topk,0,16
    mov rax,[experts]
    cmp rax,[topk]
    jb bad_shape
    test rax,rax
    jnz .has_experts
    cmp qword [topk],0
    jne bad_shape
    jmp .dense
.has_experts:
    mov rax,[topk]
    imul rax,[dim]
    cmp rax,MAX_WIDTH
    ja bad_shape
    mov rax,[topk]
    imul rax,[ffwidth]
    cmp rax,MAX_WIDTH
    ja bad_shape
    cmp qword [topk],0
    je bad_shape
.dense:
    cmp qword [hdim],128
    je .hdim
    cmp qword [hdim],256
    jne bad_shape
.hdim:
    mov rax,[hdim]
    cmp rax,[rope_dim]
    jb bad_shape
    imul rax,[nhead]
    cmp rax,MAX_WIDTH/2
    ja bad_shape
    mov [qwidth],rax
    mov rax,[hdim]
    imul rax,[nkv]
    mov [kvwidth],rax
    imul rax,[max_seq]
    shl rax,2
    mov cl,[kv_half]
    shr rax,cl
    mov [kv_bytes],rax
    mov rax,[hkey]
    lea rcx,[rax-1]
    test rax,rcx
    jnz bad_shape
    shl rax,7
    mov [keywidth],rax
    mov rcx,[hvalue]
    shl rcx,7
    mov [valuewidth],rcx
    lea rax,[rcx+rax*2]
    mov [convwidth],rax
    imul rax,12
    mov [conv_bytes],rax
    shl rcx,9
    mov [ssm_bytes],rcx
    mov rax,[nhead]
    xor edx,edx
    div qword [nkv]
    test rdx,rdx
    jnz bad_shape
    lea rcx,[rax-1]
    test rax,rcx
    jnz bad_shape
    bsf rax,rax
    mov [gqa_shift],rax
    REQUIRED embed,emb_name
    mov ecx,[rax+tensor.n]
    mov [vocab],rcx
    cmp ecx,262144
    ja bad_shape
    lea rdi,[lm_name]
    call gg_tensor
    test rax,rax
    cmovz rax,[embed]
    mov [lm_head],rax
    cmp byte [is_qwen4],0
    jne .q4_meta
    REQUIRED final_norm,final_norm_name
    jmp .meta_done
.q4_meta:
    call qwen4_init_meta
.meta_done:
%macro SHAPE 4-6 0,gemv_types
    mov rdi,%1
    test rdi,rdi
    jz bad_shape
    mov rax,%2
    cmp [rdi+tensor.k],eax
    jne bad_shape
    mov rax,%3
    cmp [rdi+tensor.n],eax
    jne bad_shape
    mov rax,%4
    cmp [rdi+tensor.experts],eax
    jne bad_shape
    mov eax,[rdi+tensor.type]
    %if %5
        test eax,eax
        jnz bad_shape
    %else
        cmp qword [%6+rax*8],0
        je bad_shape
    %endif
%endmacro
    SHAPE [embed],[dim],[vocab],1
    SHAPE [lm_head],[dim],[vocab],1
%ifdef GSQ_MMQ
    cmp byte [gsq_mtp],0
    je .mtp_checked
    cmp byte [mtp_ready],1
    jne bad_shape
    SHAPE [mtp_enorm_t],[dim],1,1,1
    SHAPE [mtp_hnorm_t],[hc_dim],1,1,1
    SHAPE [mtp_eh_t],4096,[dim],1
    SHAPE [mtp_hcn_t],[hc_dim],1,1,1
    SHAPE [mtp_hcd_t],[hc_dim],[hc_lr],1
    SHAPE [mtp_hcu_t],[hc_lr],[hc_dim],1
.mtp_checked:
%endif
    cmp byte [is_qwen4],0
    jne .skip_fnorm_shape
    SHAPE [final_norm],[dim],1,1,1
.skip_fnorm_shape:
    xor r12d,r12d
    lea r13,[layers]
.layer:
    lea rdi,[keybuf]
    mov dword [rdi],'blk.'
    add rdi,4
    mov eax,r12d
    cmp eax,10
    jb .digit
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.digit:
    add al,'0'
    stosb
    mov al,'.'
    stosb
    mov r14,rdi
    %assign field 0
%macro FIELD 2
    %xdefine %1 (8*field)
    %assign field field+1
section .rodata
%%name: db %2,0
section .text
    mov rdi,r14
    lea rsi,[%%name]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    mov [r13+%1],rax
%endmacro
    FIELD AN,'attn_norm.weight'
    FIELD PN,'post_attention_norm.weight'
    FIELD QKV,'attn_qkv.weight'
    FIELD Z,'attn_gate.weight'
    FIELD ALPHA,'ssm_alpha.weight'
    FIELD BETA,'ssm_beta.weight'
    FIELD CONV,'ssm_conv1d.weight'
    FIELD ACOEF,'ssm_a'
    FIELD DT,'ssm_dt.bias'
    FIELD SN,'ssm_norm.weight'
    FIELD SO,'ssm_out.weight'
    FIELD WQ,'attn_q.weight'
    FIELD WK,'attn_k.weight'
    FIELD WV,'attn_v.weight'
    FIELD WO,'attn_output.weight'
    FIELD QN,'attn_q_norm.weight'
    FIELD KN,'attn_k_norm.weight'
    FIELD DG,'ffn_gate.weight'
    FIELD DU,'ffn_up.weight'
    FIELD DDW,'ffn_down.weight'
    FIELD ROUTER,'ffn_gate_inp.weight'
    FIELD EG,'ffn_gate_exps.weight'
    FIELD EU,'ffn_up_exps.weight'
    FIELD ED,'ffn_down_exps.weight'
    FIELD SG,'ffn_gate_shexp.weight'
    FIELD SU,'ffn_up_shexp.weight'
    FIELD SD,'ffn_down_shexp.weight'
    FIELD SROUTER,'ffn_gate_inp_shexp.weight'
    %xdefine HC_AN (8*28)
    %xdefine HC_AD (8*29)
    %xdefine HC_AI (8*30)
    %xdefine HC_AU (8*31)
    %xdefine HC_FN (8*32)
    %xdefine HC_FD (8*33)
    %xdefine HC_FI (8*34)
    %xdefine HC_FU (8*35)
    %xdefine IDX_KQ (8*36)
    %xdefine IDX_KK (8*37)
    %xdefine IDX_QN (8*38)
    %xdefine IDX_KN (8*39)
    cmp byte [is_qwen4],0
    je .no_q4_layer
    call qwen4_init_layer
.no_q4_layer:
    cmp r12,[nlayer]
    jae .mtp_layer_flag
    mov rcx,[recurrent_flags]
    test rcx,rcx
    jz .interval_flag
    movzx edx,byte [rcx+r12+16]
    jmp .validate_flag
.interval_flag:
    lea rax,[r12+1]
    xor edx,edx
    div qword [interval]
.validate_flag:
    test edx,edx
    setnz al
    cmp qword [r13+QKV],0
    setne cl
    cmp al,cl
    jne bad_shape
    movzx eax,al
    add [nlinear],rax
    jmp .layer_flag_ok
.mtp_layer_flag:
    cmp qword [r13+QKV],0
    jne bad_shape
.layer_flag_ok:
    cmp byte [is_qwen4],0
    jne .skip_an_pn_shape
    SHAPE [r13+AN],[dim],1,1,1
    SHAPE [r13+PN],[dim],1,1,1
.skip_an_pn_shape:
    cmp qword [r13+QKV],0
    je .full_shapes
    SHAPE [r13+QKV],[dim],[convwidth],1
    SHAPE [r13+Z],[dim],[valuewidth],1
    SHAPE [r13+ALPHA],[dim],[hvalue],1
    SHAPE [r13+BETA],[dim],[hvalue],1
    SHAPE [r13+CONV],4,[convwidth],1,1
    SHAPE [r13+ACOEF],[hvalue],1,1,1
    SHAPE [r13+DT],[hvalue],1,1,1
    SHAPE [r13+SN],128,1,1,1
    SHAPE [r13+SO],[valuewidth],[dim],1
    jmp .ff_shapes
.full_shapes:
    mov rcx,[qwidth]
    add rcx,rcx
    SHAPE [r13+WQ],[dim],rcx,1
    SHAPE [r13+WK],[dim],[kvwidth],1
    SHAPE [r13+WV],[dim],[kvwidth],1
    SHAPE [r13+WO],[qwidth],[dim],1
    SHAPE [r13+QN],[hdim],1,1,1
    SHAPE [r13+KN],[hdim],1,1,1
.ff_shapes:
    cmp qword [experts],0
    je .ff_dense
    SHAPE [r13+ROUTER],[dim],[experts],1
    SHAPE [r13+EG],[dim],[ffwidth],[experts],0,expert_gate_up_types
    SHAPE [r13+EU],[dim],[ffwidth],[experts],0,expert_gate_up_types
    SHAPE [r13+ED],[ffwidth],[dim],[experts],0,expert_down_types
%ifdef QWEN4_GSQ
    ; Mixed layouts use two plain GEMVs. Never dispatch those on IQ experts.
    mov rdi,[r13+EG]
    mov rsi,[r13+EU]
    mov eax,[rdi+tensor.type]
    mov ecx,[rsi+tensor.type]
    cmp eax,ecx
    je .same_format
    cmp qword [gemv_types+rax*8],0
    je bad_shape
    cmp qword [gemv_types+rcx*8],0
    je bad_shape
.same_format:
%endif
    SHAPE [r13+SG],[dim],[sharedwidth],1
    SHAPE [r13+SU],[dim],[sharedwidth],1
    SHAPE [r13+SD],[sharedwidth],[dim],1
    SHAPE [r13+SROUTER],[dim],1,1
    jmp .checked
.ff_dense:
    SHAPE [r13+DG],[dim],[ffwidth],1
    SHAPE [r13+DU],[dim],[ffwidth],1
    SHAPE [r13+DDW],[ffwidth],[dim],1
.checked:
    add r13,320
    inc r12
    mov rax,[nlayer]
    movzx ecx,byte [mtp_ready]
    add rax,rcx
    cmp r12,rax
    jb .layer
    ret

; Allocate compact exact-sized token-major activation buffers for CHUNK=512
; (~141 MiB on 35B, ~72 MiB on 0.8B -> keeps peak VRAM < 22.2 GiB at 32K!)
; and exact per-layer persistent hybrid state.
%macro ACT_SLOT_BYTES 2
    ; Computes 256B-aligned bytes = ((CHUNK * (%2) * 4) + 255) & ~255, adds to R12
    mov rax,%2
    imul rax,CHUNK*4
    add rax,255
    and rax,~255
    mov [%1],r12
    add r12,rax
%xdefine ACT_SLOT_PREV %1
%xdefine ACT_SLOT_PREV_N %2
%endmacro

; ACT_SLOT_NEXT slot, prev, n: ACT_SLOT_BYTES for a buffer that a kernel may
; run into from the slot before it; the build fails unless that slot is prev,
; of the same size.
%macro ACT_SLOT_NEXT 3
%ifnidn ACT_SLOT_PREV,%2
%error activation slot %1 must come right after %2
%endif
%ifnidn ACT_SLOT_PREV_N,%3
%error activation slot %1 must be as large as %2
%endif
    ACT_SLOT_BYTES %1,%3
%endmacro

; alloc_state(rdi = bytes) -> rax = VRAM VA. Allocates one per-layer state buffer (attention
; KV or DeltaNet conv/SSM state) in graph_alloc's .layer loop, which runs last and keeps the
; layer index in r12. On failure the host build reports the largest --max-seq that fits.
alloc_state:
    xor esi,esi
    call gpu_alloc
    test rax,rax
%ifdef BAREMETAL_BRIDGE
    jz fail_gpu                     ; bare metal has no --max-seq and must not leak probe allocations
%else
%ifdef PAGED_KV
    jne .ok
%ifdef PAGED_MTP
    ; The eager fit estimate counts every base plane as resident.
    jmp fail_gpu
%else
    cmp byte [mtp_ready],0
    je fail_gpu
    jmp fail_state
%endif
.ok:
%else
    jz fail_state
%endif
%endif
    ret

%ifndef BAREMETAL_BRIDGE
STATE_PROBE_BYTES equ 2<<20         ; granule used to measure the VRAM still free
STATE_PROBE_MAX equ 65536           ; probe at most 128 GiB
STATE_MARGIN equ 64<<20             ; page rounding of the 2 MiB-paged state buffers
STATE_SEQ_ALIGN equ 256             ; suggested --max-seq is a multiple of this

; Per-layer state did not fit. Every other buffer is already allocated, so measure the free
; VRAM and solve for the attention cache length that fits:
;   free + KV already allocated - DeltaNet state still to allocate - margin
;   >= 2 * attention layers * bytes per position * max_seq
; The process exits through fatal, which releases the probe allocations.
fail_state:
    xor ebx,ebx                     ; attention layers in total
    xor r13d,r13d                   ; attention layers already allocated (index < r12)
    xor r15d,r15d                   ; DeltaNet state bytes still needed (index >= r12)
    mov r10,[nlayer]
    movzx eax,byte [mtp_ready]
    add r10,rax
    xor ecx,ecx
    lea rdx,[layers]
.walk:
    cmp qword [rdx+QKV],0
    jne .deltanet
    inc rbx
    cmp rcx,r12
    jae .walk_next
    inc r13
    jmp .walk_next
.deltanet:
    cmp rcx,r12
    jb .walk_next
    add r15,[conv_bytes]
    add r15,[ssm_bytes]
.walk_next:
    add rdx,320
    inc rcx
    cmp rcx,r10
    jb .walk
    xor r14d,r14d                   ; free VRAM found by the probe
.probe:
    mov rax,STATE_PROBE_MAX*STATE_PROBE_BYTES
    cmp r14,rax
    jae .probed
    mov edi,STATE_PROBE_BYTES
    xor esi,esi
    call gpu_alloc
    test rax,rax
    jz .probed
    add r14,STATE_PROBE_BYTES
    jmp .probe
.probed:
    test rbx,rbx
    jz .no_fit
    mov rax,[kv_bytes]
    imul rax,r13
    shl rax,1                       ; K and V of the attention layers already allocated
    add rax,r14
    sub rax,r15
    sub rax,STATE_MARGIN
    jle .no_fit
    mov r8,rax                      ; budget for the whole attention cache
    mov rax,[kv_bytes]
    xor edx,edx
    div qword [max_seq]             ; exact: kv_bytes = max_seq * bytes per position
    imul rax,rbx
    shl rax,1                       ; cache bytes per position over all attention layers
    mov rcx,rax
    mov rax,r8
    xor edx,edx
    div rcx
    and rax,~(STATE_SEQ_ALIGN-1)
    cmp rax,STATE_SEQ_ALIGN
    jb .no_fit
    cmp rax,[max_seq]
    jae .no_fit                     ; the shortfall is not the cache: keep the generic message
    mov r12,rax
    lea rdi,[bad_seq_head]
    call sys_write_str
    mov rdi,[max_seq]
    call sys_print_u64
    lea rdi,[bad_seq_mid]
    call sys_write_str
    mov rdi,r12
    call sys_print_u64
    lea rdi,[bad_seq_tail]
    jmp fatal
.no_fit:
    lea rdi,[bad_gpu]
    jmp fatal
%endif

graph_alloc:
    push r12
    push r13
    push r14
    push r15
    ; Compute exact per-token max widths across DeltaNet, Full-Attn, and MoE
    mov r8,[convwidth]
    mov rax,[qwidth]
    add rax,rax
    cmp r8,rax
    cmovb r8,rax                    ; r8 = w_qkv = max(convwidth, 2*qwidth)
    test r8,r8
    jnz .w_qkv_ok
    mov r8d,1
.w_qkv_ok:
    mov r9,[valuewidth]
    cmp r9,[qwidth]
    cmovb r9,[qwidth]
    cmp r9,[keywidth]
    cmovb r9,[keywidth]
    cmp r9,[kvwidth]
    cmovb r9,[kvwidth]              ; r9 = w_val = max(valuewidth, qwidth, keywidth, kvwidth)
    test r9,r9
    jnz .w_val_ok
    mov r9d,1
.w_val_ok:
    mov r10,[keywidth]
    cmp r10,[kvwidth]
    cmovb r10,[kvwidth]             ; r10 = w_key = max(keywidth, kvwidth)
    test r10,r10
    jnz .w_key_ok
    mov r10d,1
.w_key_ok:
    mov r11,[topk]
    test r11,r11
    jnz .w_tk_ok
    mov r11d,1                      ; r11 = w_tk = max(topk, 1)
.w_tk_ok:
    mov rcx,[ffwidth]
    imul rcx,r11
    cmp rcx,[sharedwidth]
    cmovb rcx,[sharedwidth]
    cmp rcx,256
    jae .w_ff_ok
    mov ecx,256                     ; >= 1024B for argmax scratch in sgate
.w_ff_ok:                           ; rcx = w_ff
    mov rdx,[experts]
    cmp rdx,256
    jae .w_exp_ok
    mov edx,256                     ; rdx = w_exp = max(experts, 256)
.w_exp_ok:
    mov rsi,[hvalue]
    test rsi,rsi
    jnz .w_hv_ok
    mov esi,1                       ; rsi = w_hv = max(hvalue, 1)
.w_hv_ok:
    ; Pass 1: compute offsets relative to 0 in R12 (stored temporarily in slot vars)
    xor r12d,r12d
    ACT_SLOT_BYTES sx,[dim]
    ACT_SLOT_BYTES sx_norm,[dim]
    ACT_SLOT_BYTES sdn,[dim]
    ACT_SLOT_BYTES srouted,[dim]
    ACT_SLOT_BYTES sqkv,r8
    ACT_SLOT_BYTES sconv,r8
    ACT_SLOT_BYTES sz,r9
    ACT_SLOT_BYTES sout,r9
    ACT_SLOT_BYTES snorm,r9
    ACT_SLOT_BYTES sq,r9
    ACT_SLOT_BYTES sv,r9
    ACT_SLOT_BYTES sk,r10
    ACT_SLOT_BYTES sa,rsi
    ACT_SLOT_BYTES sb,rsi
    ACT_SLOT_BYTES sgate,rcx
    ; kq_ffn_pack writes Gate | Up as [B, 2 H] rows (H <= w_ff) from sgate on
    ; into sup.
    ACT_SLOT_NEXT sup,sgate,rcx
    ACT_SLOT_BYTES sroute,rdx
    ACT_SLOT_BYTES ssroute,1
    ACT_SLOT_BYTES sids,r11
    ACT_SLOT_BYTES sprob,r11
    ACT_SLOT_BYTES s_sorted_tok,r11
    ACT_SLOT_BYTES s_sorted_slot,r11
    ACT_SLOT_BYTES s_sorted_prob,r11
    ; Small fixed-size bucketing arrays (s_exp_cnt, s_exp_off: 4096 B each)
    mov [s_exp_cnt],r12
    add r12,4096
    mov [s_exp_off],r12
    add r12,10240                   ; offsets plus up to 512 four-word tile descriptors
    ; Deterministic routed MoE prefill output buffer: [CHUNK * topk * dim] f32 (only if MoE!)
    mov [s_moe_out],r12
    cmp qword [experts],0
    je .act_alloc_now
    mov rax,[dim]
    imul rax,r11
    imul rax,CHUNK*4
    add rax,255
    and rax,~255
    add r12,rax
.act_alloc_now:
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    ; Rebase all 26 activation/MoE pointers by base VA in RAX
    lea rdi,[sx]
    mov ecx,26
.rebase_act:
    add [rdi],rax
    add rdi,8
    loop .rebase_act
    pop r15
    pop r14
    pop r13
    pop r12

    cmp byte [is_qwen4],0
    je .no_q4_alloc
    call qwen4_alloc
.no_q4_alloc:
    cmp byte [use_imma],0
    je .have_imma
%ifndef SASS_SM120
    ; + the pack GEMMs' activation scales and block sums (XS: K/64 steps x
    ; CHUNK tokens x 16 bytes) right after the Q8 scales
    mov rdi,MAX_WIDTH*CHUNK*11/8
%else
    mov rdi,MAX_WIDTH*CHUNK*9/8
%endif
    xor esi,esi
    call alloc_checked
    mov [imma_q],rax
    add rax,MAX_WIDTH*CHUNK
    mov [imma_sc],rax
%ifndef SASS_SM120
    add rax,MAX_WIDTH*CHUNK/8
    mov [kq_ss],rax
    cmp dword [pack_prefill_gemm_n],0
    je .no_kq_fx
    mov edi,KQ_FX_BYTES
    xor esi,esi
    call alloc_checked
    mov [kq_fx],rax
.no_kq_fx:
%endif
    call prepare_imma_weights
%ifdef HC_DOWN_IMMA
    call prepare_hc_down_imma
%endif
.have_imma:
%ifdef SASS_SM120
%ifndef NO_D3_ROUTER_FP16
    call d3_prepare_router_bf16
%endif
%endif
    mov edi,4<<20
    xor esi,esi
    call alloc_checked
    mov [logits],rax
%ifdef SASS_SM120
    ; Place GPU-read state_va & token_ids_va in BAR-mapped WC VRAM (+0x100 so state_va-8 stays in page)
    mov edi,16384
    mov esi,2|16
    call alloc_checked
    add rax,0x100
    mov [state_va],rax
    add rax,0x100
    mov [token_ids_va],rax
    ; Split-K partial tiles (8 MiB = 512 x 64x64 f32 tiles) + 16 KiB zeroed arrival counters
%ifdef P22_SSM_SK4
    mov edi,16<<20                  ; P22: four splits at M = 2048
%else
    mov edi,8<<20
%endif
    xor esi,esi
    call alloc_checked
    mov [sk_part],rax
    mov edi,16384
    xor esi,esi
    call alloc_checked
    mov [sk_ctr],rax
%ifndef NO_P22_BUCKET_FUSE
    mov edi,32768
    xor esi,esi
    call alloc_checked
    mov [bk_hist],rax
%endif
%ifndef NO_P20_AB_FUSE
    imul rdi,[hvalue],CHUNK*8
    test rdi,rdi
    jz .no_sab
    xor esi,esi
    call alloc_checked
    mov [sab],rax
.no_sab:
%endif
%ifdef P21_XF16
    cmp qword [experts],0
    je .no_xf16
    imul rdi,[dim],CHUNK*2
    xor esi,esi
    call alloc_checked
    mov [sx_norm_f16],rax
.no_xf16:
%endif
    ; Zero 16 KiB sk_ctr in VRAM once via stage + gpu_dma_copy (ATOMG.INC auto-wraps to 0)
    mov rdi,[stage]
    xor eax,eax
    mov ecx,16384/8
    rep stosq
    sfence
    mov rdi,[sk_ctr]
    mov rsi,[stage]
    mov edx,16384
    call gpu_dma_copy
%ifndef NO_P22_BUCKET_FUSE
    ; P22: bk_hist starts zero; k_moe_bucket_fast_p2z zeroes it behind each use.
    mov rdi,[bk_hist]
    mov rsi,[stage]
    mov edx,16384
    call gpu_dma_copy
    mov rdi,[bk_hist]
    add rdi,16384
    mov rsi,[stage]
    mov edx,16384
    call gpu_dma_copy
%endif
%ifndef NO_P20_ROUTER_F16
    cmp qword [experts],0
    je .no_router_f16
    call router_f16_weights
.no_router_f16:
%endif
%else
    mov rax,[ctrl]
    add rax,0x3000
    mov [state_va],rax
    add rax,0x100
    mov [token_ids_va],rax
%endif
%ifndef NO_DELTA_WY
    ; Chunkwise WY DeltaNet workspace: log2 g [CHUNK x Hv] f32, then Hv x CHUNK/32
    ; chunk records (17.9 MB at Hv = 32). A failed allocation leaves delta_ws = 0
    ; and the layers on k_delta128_prefill(_c2).
    ; On non-SM120 builds, default-enable on Ada (SM89: 0xC9C0 / GPU_TARGET_AD10X)
    ; until verified on real Ampere (SM86) hardware (-DDELTA_WY_SM86 opts in).
%ifndef SASS_SM120
%ifndef DELTA_WY_SM86
%ifdef BAREMETAL_BRIDGE
%ifndef GPU_TARGET_AD10X
    jmp .no_delta_ws
%endif
%else
    cmp dword [g_gpu+GPU_COMPUTE_CLASS],ADA_COMPUTE_A
    jne .no_delta_ws
%endif
%endif
%endif
    cmp qword [nlayer],0
    je .no_delta_ws
    imul rdi,[hvalue],CHUNK*4+(CHUNK/32)*DWY_REC_BYTES
    xor esi,esi
    call gpu_alloc
    mov [delta_ws],rax
.no_delta_ws:
%endif
    mov edi,CHUNK*1024
    mov esi,2|16                    ; BAR-mapped WC VRAM for fast GPU RoPE reads + NT burst writes
    call alloc_checked
    mov [rope_va],rax
%ifdef Q4_MIXED
    call allocate_history
    jmp graph_alloc_frequencies
allocate_history:
%endif
%ifdef Q4_BLOCKS
%ifdef SASS_SM120
    %error Q4_BLOCKS requires SM86/89
%endif
%ifdef PAGED_KV
    %error Choose one KV allocator
%endif
    call kv_setup
%endif
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
%ifdef PAGED_KV
%ifdef PAGED_MTP
    ; The independent draft cursor can run ahead. Back its layer eagerly.
    cmp r12,[nlayer]
    jae .eager
%else
    cmp byte [mtp_ready],0
    jne .eager
%endif
    cmp qword [r13+QKV],0
    jne .eager
    mov rdi,[kv_bytes]
    add rdi,4095
    and rdi,-4096
    mov [kv_span],rdi
    call gpu_reserve_kv
    mov [r14],rax
    mov rdi,[kv_span]
    call gpu_reserve_kv
    mov [r14+8],rax
    jmp .allocated
.eager:
%elifdef Q4_BLOCKS
    cmp qword [r13+QKV],0
    jne .recurrent
    call kv_slot
    mov rdx,[kv_table+rax*8]
    mov rax,r12
    shl rax,12
    add rax,rdx
    mov [r14],rax
    add rax,2048
    mov [r14+8],rax
    jmp .allocated
.recurrent:
%endif
    mov rdi,[kv_bytes]
    mov r15,rdi
    cmp qword [r13+QKV],0
    je .alloc
    mov rdi,[conv_bytes]
    mov r15,[ssm_bytes]
.alloc:
    call alloc_state
    mov [r14],rax
    mov rdi,r15
    call alloc_state
    mov [r14+8],rax
%ifdef PAGED_KV
.allocated:
%elifdef Q4_BLOCKS
.allocated:
%endif
    inc r12
    add r13,320
    add r14,16
    mov rax,[nlayer]
    movzx ecx,byte [mtp_ready]
    add rax,rcx
    cmp r12,rax
    jb .layer
%ifdef Q4_MIXED
    ret
graph_alloc_frequencies:
%endif
    ; Cache inverse frequencies for partial RoPE.
    ; The minimum rope_dim=2 has only pair 0. Its exponent is zero:
    ; use a positive unit step instead of leaving freq[1] unset for LG2.
    mov dword [rope_freq+4],0x3f800000
    xor ecx,ecx
.freq:
    cvtsi2ss xmm0,ecx
    addss xmm0,xmm0
    cvtsi2ss xmm1,qword [rope_dim]
    divss xmm0,xmm1
    movss [temp],xmm0
    fld dword [temp]
    fchs
    fld dword [theta]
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
    fstp dword [rope_freq+rcx*4]
    inc ecx
    lea eax,[rcx*2]
    cmp rax,[rope_dim]
    jb .freq
    call precompute_rope_cache
%ifdef GSQ_MMQ
    call gsq_stream_init
%endif
    call clear_state
    ; Build the persistent graph for the initial context length.
    jmp build_decode_graph

clear_state:
%ifdef Q4_BLOCKS
    call kv_slot
    mov edi,eax
    call kv_release
%endif
    mov qword [position],0
    mov rdi,[stage]
    xor eax,eax
    mov rcx,[ssm_bytes]
    cmp rcx,[conv_bytes]
    cmovb rcx,[conv_bytes]
    shr rcx,3
    rep stosq
    sfence
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.zero:
    cmp qword [r13+QKV],0
    je .skip
    mov rdi,[r14]
    mov rsi,[stage]
    mov rdx,[conv_bytes]
    call gpu_dma_copy
    mov rdi,[r14+8]
    mov rsi,[stage]
    mov rdx,[ssm_bytes]
    call gpu_dma_copy
.skip:
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .zero
    cmp byte [is_qwen4],0
    je .clear_done
    call qwen4_clear_state
.clear_done:
    ret

%macro Q8_DECODE_WEIGHT 2
    mov %1,[%2+tensor.offset]
    add %1,[weights]
    cmp qword [%2+tensor.imma],0
    cmovne %1,[%2+tensor.imma]
%endmacro

; --- Graph Construction Helpers ---
%macro ARG 2
    mov rax,%2
    mov [args+8*%1],rax
%endmacro
%macro ARG32_AT 2
    mov eax,%2
    mov [args+%1],eax
%endmacro
%macro ARG64_AT 2
    mov rax,%2
    mov [args+%1],rax
%endmacro
%macro WEIGHT_VA 2
    mov rax,%2
    mov rax,[rax+tensor.offset]
    add rax,[weights]
    mov [args+%1],rax
%endmacro
%macro WEIGHT 2
    mov rax,%2
    test rax,rax
    jz bad_shape
    cmp dword [rax+tensor.type],0
    jne bad_shape
    mov rax,[rax+tensor.offset]
    add rax,[weights]
    mov [args+8*%1],rax
%endmacro
%macro OP 2
    mov edi,%1
    mov rsi,%2
    call launch
%endmacro
%macro OP_EX 5
    ; %1=sym, %2=grid_x, %3=block_x, %4=regs, %5=shmem
    mov dword [k_block_x],%3
    mov dword [k_regs],%4
    mov dword [k_shmem],%5
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,%1
    mov rsi,%2
    call launch_ex
%endmacro
%macro OP_EX_PF 6
    ; %1=sym, %2=grid_x, %3=block_x, %4=regs, %5=shmem, %6=prefetch_bytes
    mov dword [k_block_x],%3
    mov dword [k_regs],%4
    mov dword [k_shmem],%5
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],%6
    mov edi,%1
    mov rsi,%2
    call launch_ex
%endmacro

; D8 Cut 1 (-DNO_D8_ROUTER_FAST): the rank-free BF16 router with the post-attention norm
; runs as k_router_norm_bf16_c130 (CTA 129 publishes sx_norm). RSI = 129 on entry.
%macro D8_ROUTER_NORM 0
%ifdef SASS_SM120
%ifndef NO_D8_ROUTER_FAST
    mov esi,130
    OP_EX k_router_norm_bf16_c130,rsi,256,58,1024
%else
    OP_EX k_router_norm_bf16,rsi,256,58,1024
%endif
%else
    OP_EX k_router_norm_bf16,rsi,256,58,1024
%endif
%endmacro

; Legacy fallback GEMV macro (used for cold synthetic formats like F16 MoE)
%macro GEMV 3-7 1,1,0,gemv_types
    mov rdx,%1
    test rdx,rdx
    jz bad_shape
    ARG 0,[rdx+tensor.offset]
    mov rax,[weights]
    add [args],rax
    ARG 1,%2
    ARG 2,%3
    ARG 3,[sids]
    mov eax,[rdx+tensor.k]
    mov [args+32],rax
    mov rcx,[rdx+tensor.row]
    mov [args+40],rcx
    mov esi,[rdx+tensor.n]
    mov [args+48],rsi
    ARG 7,%4
    %ifnidn %7,expert_down_types
        mov [grid_z],eax
    %endif
    ARG 8,%5
    ARG 9,%6
%ifdef QWEN4_GSQ
    ARG 11,[iq_va]
    mov eax,[batch]
%ifdef GSQ_MMQ
    ; Arg 12 selects the reduction tree, not the launch geometry.
    ; Decode rounds FMUL before FADD; batched prompt MMVQ uses FFMA.
    cmp byte [mtp_verify_snap],0
    je %%ordinary_batch
    mov eax,1
    jmp %%arg12_ok
%%ordinary_batch:
    cmp byte [gsq_force_mmq],0
    je %%arg12_ok
    mov eax,7
%%arg12_ok:
%endif
    mov [args+96],rax
%endif
    mov ecx,[rdx+tensor.type]
    mov edi,[%7+rcx*8]
    test edi,edi
    jz bad_shape
%ifdef QWEN4_GSQ
    %ifidni %7,expert_gate_up_types
        %define GSQ_INDEXED 1
    %elifidni %7,expert_down_types
        %define GSQ_INDEXED 1
    %endif
    %ifdef GSQ_INDEXED
%ifdef GSQ_MMQ
        mov eax,(1<<16)|(1<<17)|(1<<18)|(1<<21)|(1<<22)
        bt eax,ecx
        jnc %%ordinary
        mov rax,[args+8]
        cmp rax,[s_moe_out]
        jne %%ordinary
        %ifidni %7,expert_gate_up_types
            mov edi,[gsq_dp_gu_table+rcx*4-16*4]
        %else
            mov edi,[gsq_dp_down_table+rcx*4-16*4]
        %endif
%%ordinary:
%endif
        ; The six native IQ kernels assign four independent rows to a CTA.
        mov eax,(1<<16)|(1<<17)|(1<<18)|(1<<21)|(1<<22)|(1<<29)
        bt eax,ecx
        jnc %%legacy
        add esi,3
        shr esi,2
        mov eax,1024
        mov edx,(1<<16)|(1<<17)|(1<<18)|(1<<21)|(1<<22)
        bt edx,ecx
        jnc %%iq_smem
        mov eax,3072
%%iq_smem:
        OP_EX edi,rsi,128,64,eax
        jmp %%launched
%%legacy:
        %undef GSQ_INDEXED
    %endif
%endif
    call launch
%%launched:
    mov dword [grid_z],1
%endmacro

%macro VECTOR 6
    ARG 0,%2
    ARG 1,%3
    ARG 2,%4
    ARG 3,%5
    ARG 4,%6
    mov rsi,[args+24]
    add rsi,31
    shr rsi,5
    OP %1,rsi
%endmacro

; Vectorized RMSNorm using k_rmsnorm_256 (works for any dim % 4 == 0, any batch!)
; RDI=x_va, RSI=w_tensor, RDX=y_va, RCX=batch
emit_rmsnorm:
    mov qword [imma_input],0
    mov qword [kq_ss_input],0
    mov qword [decode_q_input],0
%ifdef SASS_SM120
%ifdef P21_XF16
    mov byte [x_f16_ok],0
%endif
%endif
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
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp ecx,1
    jne .float
    cmp byte [use_imma],0
    je .float
    cmp dword [dim],2048
    je .packed
    cmp dword [dim],1024
%ifndef SASS_SM120
    je .packed
    cmp byte [kq_gemm_off],0
    jne .float
    test dword [dim],127            ; k_norm_quant256's generic loop packs too
    jnz .float
%else
    jne .float
%endif
.packed:
    ; The decode quantizer and normalized FP32 view share the same reduction.
    mov [decode_q_input],rdx
    mov eax,[dim]
    mov [decode_q_len],eax
    ARG64_AT 0x28,[imma_q]
    ARG64_AT 0x30,[imma_sc]
%ifdef SASS_SM120
%ifndef NO_D7_NORM_L2EL
    ; D7 Cut 3b: dim == 2048: sx read, sx_norm and its Q8_1 copy written L2::evict_last.
    cmp dword [dim],2048
    jne .packed_plain
    OP_EX k_norm_quant256_l2el,1,256,46,1024
    ret
.packed_plain:
%endif
%endif
    OP_EX k_norm_quant256,1,256,56,1024
    ret
.float:
%ifdef SASS_SM120
%ifndef NO_P20_RMS_QUANT
    ; Prefill at dim 2048: the norm also writes the Q8_0 IMMA input, so the GEMMs
    ; that read y find imma_input == y and skip k_quant_q8_batch.
    cmp ecx,16
    jb .float_plain
    cmp byte [use_imma],0
    je .float_plain
    cmp dword [dim],2048
    jne .float_plain
    mov [imma_input],rdx
    mov qword [kq_ss_input],0
    ARG64_AT 0x28,[imma_q]
    ARG64_AT 0x30,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x38],rax
    lea rsi,[rcx+127]
    and rsi,-128
%ifdef P21_XF16
    ; P21: the norm also writes the FP16 copy when the caller asked for one.
    mov rax,[rms_f16_va]
    mov [args+0x40],rax
    test rax,rax
    setnz byte [x_f16_ok]
    OP_EX k_rmsnorm_quant_q8_batch,rsi,256,58,1024
%else
    OP_EX k_rmsnorm_quant_q8_batch,rsi,256,52,1024
%endif
    mov eax,[batch]
    mov [grid_y],eax
    ret
.float_plain:
%endif
%endif
    OP_EX k_rmsnorm_256,rcx,256,48,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

; Vectorized residual add: dst = a + b for total_elems floats (multiple of 4)
; RDI=a_va, RSI=b_va, RDX=dst_va, RCX=total_elems
emit_vec_add:
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],rdx
    mov [args+0x18],ecx
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea rsi,[rcx+511]
    shr rsi,9
    OP_EX k_vec_add_128,rsi,128,24,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

%ifdef SASS_SM120
%ifndef NO_P22_BUCKET_FUSE
; p22_bk_fused_ok: EAX = 1 when layer R13's MoE at [batch] tokens takes the grouped
; HMMA path and the fast bucketing with at most 32 blocks (the 32 KiB bk_hist):
; the conditions .moe_gu and the SM120 bucketing test, in the same order.
p22_bk_fused_ok:
    push rbx
    push rcx
    push rdx
    xor eax,eax
    cmp qword [batch],16
    jb .no
    cmp qword [experts],256
    ja .no
    cmp qword [topk],1
    jb .no
    cmp qword [topk],32
    ja .no
    test dword [ffwidth],255
    jnz .no
    test dword [dim],255
    jnz .no
    mov rbx,[r13+EG]
    mov rcx,[r13+EU]
    mov edx,[rbx+tensor.type]
    cmp edx,[rcx+tensor.type]
    jne .no
    cmp edx,12
    je .gu_ok
    cmp edx,13
    je .gu_ok
    cmp edx,23
    jne .no
.gu_ok:
    mov rcx,[r13+ED]
    cmp dword [rcx+tensor.type],13
    je .dn_ok
    cmp dword [rcx+tensor.type],12
    jne .no
.dn_ok:
    mov rdx,[batch]
    imul rdx,[topk]
    cmp rdx,32*128
    ja .no
    mov eax,1
.no:
    pop rdx
    pop rcx
    pop rbx
    ret
%endif
%ifndef NO_IMMA_SK
; EAX = 1 when tensor RBX's Q8_0 IMMA GEMM at [batch] tokens may split K in two on
; k_gemm_imma_64x128_sk_q8_0: M % 64 == 0, M <= 2048 (P = 2 x 512 x M f32 fills
; the 8 MiB sk_part at most), K % 256 == 0 and the doubled 64x128 grid fits one
; wave (two 256-thread CTAs per SM on 170 SMs). Every other register is kept.
imma_sk_ok:
    push rcx
    push rdx
    xor eax,eax
    cmp qword [sk_part],0
    je .no
    mov ecx,[rbx+tensor.n]
    test ecx,63
    jnz .no
    cmp ecx,2048
    ja .no
    test dword [rbx+tensor.k],255
    jnz .no
    shr ecx,6
    mov edx,[batch]
    add edx,127
    shr edx,7
    imul ecx,edx
    cmp ecx,170
    ja .no
    mov eax,1
.no:
    pop rdx
    pop rcx
    ret
%endif
%endif

%ifdef SASS_SM120
%define AB_IMMA  (8*36)             ; P20 stacked ssm_alpha | ssm_beta planar Q8 view
%define SGU_IMMA (8*37)             ; P20 stacked ffn_gate_shexp | ffn_up_shexp view

; P20_PAIR_OK: R13 layer, [rsp+16] first field, [rsp+8] second field -> RAX, RBX
; the two tensors; ZF set when they cannot share a stacked planar view.
%macro P20_PAIR_OK 0
    mov rcx,[rsp+16]
    mov rax,[r13+rcx]
    mov rcx,[rsp+8]
    mov rbx,[r13+rcx]
    test rax,rax
    jz %%no
    test rbx,rbx
    jz %%no
    cmp qword [rax+tensor.imma],0
    je %%no
    cmp qword [rbx+tensor.imma],0
    je %%no
    mov ecx,[rax+tensor.k]
    cmp ecx,[rbx+tensor.k]
    jne %%no
    mov rcx,[rax+tensor.row]
    cmp rcx,[rbx+tensor.row]
    jne %%no
    or ecx,1
    jmp %%end
%%no:
    xor ecx,ecx
%%end:
%endmacro

; pair_imma_weights: ESI, EDX = layer fields of two Q8_0 tensors with planar views,
; ECX = layer slot. For every layer where both have the same K and row, builds one
; planar view of the first's rows followed by the second's and stores it in the slot.
pair_imma_weights:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rsi
    push rdx
    push rcx
    xor r15d,r15d
    xor r12d,r12d
    lea r13,[layers]
.sz:
    cmp r12,[nlayer]
    jae .alloc
    P20_PAIR_OK
    jz .sz_next
    add r15,[rax+tensor.bytes]
    add r15,[rbx+tensor.bytes]
.sz_next:
    add r13,320
    inc r12
    jmp .sz
.alloc:
    test r15,r15
    jz .done
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov r14,rax
    xor r12d,r12d
    lea r13,[layers]
.pk:
    cmp r12,[nlayer]
    jae .done
    P20_PAIR_OK
    jz .pk_next
    mov rcx,[rsp]
    mov [r13+rcx],r14
    mov r15,rbx
    mov rbx,rax
    call .planar
    mov rbx,r15
    call .planar
.pk_next:
    add r13,320
    inc r12
    jmp .pk
.done:
    pop rcx
    pop rdx
    pop rsi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.planar:                            ; tensor RBX -> planar rows at R14, R14 advances
    mov [args+0x00],r14
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    ARG32_AT 0x10,[rbx+tensor.k]
    ARG32_AT 0x14,[rbx+tensor.row]
    mov eax,[rbx+tensor.n]
    mov [grid_y],eax
    mov dword [grid_z],1
    add r14,[rbx+tensor.bytes]
    mov esi,[rbx+tensor.k]
    shr esi,8
    OP_EX k_q8_planar,rsi,256,32,1024
    ret

%ifndef NO_P20_ROUTER_F16
; P20_F16W: an F32 tensor with an FP16 copy (tensor.imma, router_f16_weights) runs
; the split-K HMMA on the copy: same Y, half the weight bytes.
%macro P20_F16W 0
    mov rdx,[rbx+tensor.imma]
    test rdx,rdx
    jz %%keep
    mov [args+0x08],rdx             ; W_va: FP16 rows
    mov edx,[rbx+tensor.k]
    add edx,edx
    mov [args+0x28],edx             ; W_row_stride = 2 K
    mov edi,k_gemm_f16w_hmma_sk
%ifndef NO_P21_ROUTER_F16X
    ; P21: X = sx_norm with its FP16 copy current -> read the copy.
    cmp byte [x_f16_ok],0
    je %%keep
    cmp r12,[sx_norm]
    jne %%keep
    mov rdx,[sx_norm_f16]
    mov [args+0x10],rdx
    mov edi,k_gemm_f16wx_hmma_sk
%endif
%%keep:
%endmacro

; router_f16_weights: an FP16 copy (round to nearest even, as the HMMA kernels'
; F2FP) of each layer's F32 ffn_gate_inp.weight with M % 64 == 0, K % 256 == 0 and
; dense rows, in tensor.imma, which F32 tensors do not otherwise use.
router_f16_weights:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor r15d,r15d
    xor r12d,r12d
    lea r13,[layers]
.sz:
    cmp r12,[nlayer]
    jae .alloc
    call .ok
    jz .sz_next
    mov eax,[rbx+tensor.n]
    imul eax,[rbx+tensor.k]
    lea r15,[r15+rax*2]
.sz_next:
    add r13,320
    inc r12
    jmp .sz
.alloc:
    test r15,r15
    jz .done
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov r14,rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
    xor r12d,r12d
    lea r13,[layers]
.cv:
    cmp r12,[nlayer]
    jae .flush
    call .ok
    jz .cv_next
    mov [rbx+tensor.imma],r14
    mov [args+0x00],r14
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    mov eax,[rbx+tensor.n]
    imul eax,[rbx+tensor.k]
    mov [args+0x10],eax
    lea r14,[r14+rax*2]
    lea esi,[eax+2047]
    shr esi,11
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_f32_to_f16,rsi,256,32,1024
.cv_next:
    add r13,320
    inc r12
    jmp .cv
.flush:
    call flush_graph
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.ok:                                ; RBX = layer R13's router; ZF set when not converted
    mov rbx,[r13+ROUTER]
    test rbx,rbx
    jz .ok_no
    cmp dword [rbx+tensor.type],0
    jne .ok_no
    cmp qword [rbx+tensor.imma],0
    jne .ok_no
    test dword [rbx+tensor.n],63
    jnz .ok_no
    mov eax,[rbx+tensor.k]
    test eax,255
    jnz .ok_no
    shl eax,2
    cmp [rbx+tensor.row],rax
    jne .ok_no
    or eax,1
    ret
.ok_no:
    xor eax,eax
    ret
%endif

; p20_pair_gemm: RSI = first tensor of a stacked pair whose view is RAX, ECX = M,
; RDX = Y. One Q8_0 IMMA GEMM of sx_norm on the 16x16 split-K tile (M = 2 Hv).
; p20_pair_gemm_force: the same with [p20_force] already set by the caller.
p20_pair_gemm:
    mov byte [p20_force],1
p20_pair_gemm_force:
    push rdx
    push rcx
    push rax
    lea rdi,[pair_tensor]
    mov ecx,tensor_size
    rep movsb
    pop rax
    pop rcx
    mov [pair_tensor+tensor.imma],rax
    mov [pair_tensor+tensor.n],ecx
    pop rdx
    lea rdi,[pair_tensor]
    mov rsi,[sx_norm]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov byte [p20_force],0
    ret

%ifndef NO_P21_IMMA_MULTI
; p21_imma_multi: ECX = segment count (2 or 3) in p21_seg as (tensor, Y_va) pairs.
; One k_gemm_imma_64x128_multi_q8_0 launch of their Q8_0 GEMMs on sx_norm when each
; would take the 64x128 IMMA tile on its own path: planar Q8_0 copy, M % 64 == 0,
; one K (= dim, % 256 == 0, <= MAX_WIDTH) and row stride, batch > 192. EAX = 1 when
; it launched (p21_nseg = ECX), else 0 with nothing emitted. RBX, R12..R15 kept.
p21_imma_multi:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [p21_nseg],ecx
    cmp byte [use_imma],0
    je .fail
    cmp qword [batch],192
    jbe .fail
    mov r15d,ecx
    mov rbx,[p21_seg]
    mov r12d,[rbx+tensor.k]
    cmp r12d,[dim]
    jne .fail
    test r12d,255
    jnz .fail
    cmp r12d,MAX_WIDTH
    ja .fail
    mov r13,[rbx+tensor.row]
    xor r14d,r14d                   ; tiles before this segment
    lea rdx,[p21_seg]
    xor ecx,ecx
.chk:
    mov rbx,[rdx]
    cmp dword [rbx+tensor.type],8
    jne .fail
    cmp qword [rbx+tensor.imma],0
    je .fail
    cmp [rbx+tensor.k],r12d
    jne .fail
    cmp [rbx+tensor.row],r13
    jne .fail
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .fail
    mov [p21_tile+rcx*4],r14d
    shr eax,6
    add r14d,eax
    add rdx,16
    inc ecx
    cmp ecx,r15d
    jb .chk
    ; X: the packed Q8_0 sx_norm (the fused norm usually wrote it already)
    mov rax,[sx_norm]
    cmp rax,[imma_input]
    je .quantized
    mov [imma_input],rax
    mov qword [kq_ss_input],0
    mov [args+0x10],rax             ; before ARG64_AT, which overwrites RAX
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x18],rax
    mov [args+0x20],r12d
    mov esi,[batch]
    add esi,127
    and esi,-128
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_quant_q8_batch,rsi,256,32,1024
.quantized:
    mov rbx,[p21_seg]
    mov rax,[p21_seg+0x08]
    mov [args+0x00],rax             ; Y0
    mov rax,[rbx+tensor.imma]
    mov [args+0x08],rax             ; W0
    ARG64_AT 0x10,[imma_q]
    ARG64_AT 0x18,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x20],rax
    mov eax,[rbx+tensor.n]
    mov [args+0x28],eax             ; M0
    mov [args+0x2c],r12d            ; K
    mov [args+0x30],r13d            ; W row stride
    mov dword [args+0x34],0         ; no residual add
    mov eax,[p21_tile+4]
    mov [args+0x38],eax             ; t1
    mov eax,r14d
    cmp r15d,3
    jb .t2
    mov eax,[p21_tile+8]
.t2:
    mov [args+0x3c],eax             ; t2 (the tile count with two segments)
    mov rbx,[p21_seg+0x10]
    mov rax,[p21_seg+0x18]
    mov [args+0x40],rax             ; Y1
    mov rax,[rbx+tensor.imma]
    mov [args+0x48],rax             ; W1
    mov eax,[rbx+tensor.n]
    mov [args+0x50],eax             ; M1
    cmp r15d,3
    jb .launch
    mov rbx,[p21_seg+0x20]
    mov rax,[p21_seg+0x28]
    mov [args+0x58],rax             ; Y2
    mov rax,[rbx+tensor.imma]
    mov [args+0x60],rax             ; W2
    mov eax,[rbx+tensor.n]
    mov [args+0x68],eax             ; M2
.launch:
    mov [grid_y],r14d
    mov dword [grid_z],1
    mov dword [k_block_x],256
    mov dword [k_regs],126          ; max R125 -> 126+2=128 (2 CTAs/SM)
    mov dword [k_shmem],0x7800
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],8192
    mov esi,[batch]
    add esi,127
    shr esi,7
    mov edi,k_gemm_imma_64x128_multi_q8_0
    call launch_ex
    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif

; p20_ab_fuse_ok: RAX = layer R13's stacked alpha | beta view when this chunk takes
; the WY DeltaNet path (the gates kernel that reads sab), else 0.
p20_ab_fuse_ok:
    xor eax,eax
%ifndef NO_DELTA_WY
    cmp byte [is_qwen4],0
    jne .no
    cmp byte [mtp_verify_snap],0
    jne .no
    cmp byte [use_imma],0
    je .no
    cmp qword [sab],0
    je .no
    cmp qword [delta_ws],0
    je .no
    cmp qword [batch],64
    jb .no
%ifndef WY_MASK_TAIL
    test dword [batch],31
    jnz .no
%endif
    test dword [valuewidth],31
    jnz .no
    mov rcx,[hvalue]
    lea rdx,[rcx-1]
    test rcx,rdx
    jnz .no
    test ecx,7                      ; 2 Hv % 16 == 0
    jnz .no
    cmp ecx,256                     ; 2 Hv <= 512 (16x16 tile)
    ja .no
    mov rdx,[r13+ALPHA]
    cmp [rdx+tensor.n],ecx
    jne .no
    mov rdx,[r13+BETA]
    cmp [rdx+tensor.n],ecx
    jne .no
    mov rax,[r13+AB_IMMA]
%endif
.no:
    ret

; p20_sgu_ok: RAX = layer R13's stacked shared Gate | Up view when the shared down
; projection (flags 3) will take the split-K IMMA GEMM, which reads only the packed
; Q8_0 input, else 0. Mirrors emit_fast_gemv's .try_q8 conditions for it.
p20_sgu_ok:
    xor eax,eax
%ifndef NO_IMMA_SK
    push rbx
    cmp byte [use_imma],0
    je .no
    cmp qword [batch],64
    jb .no
    mov rcx,[sharedwidth]
    test ecx,255
    jnz .no
    add rcx,rcx
    mov rdx,[ffwidth]
    imul rdx,[topk]
    cmp rcx,rdx                     ; [B, Gate | Up] fits sup
    ja .no
    mov rbx,[r13+SD]
    test rbx,rbx
    jz .no
    cmp dword [rbx+tensor.type],8
    jne .no
    cmp qword [rbx+tensor.imma],0
    je .no
    test dword [rbx+tensor.n],63
    jnz .no
    mov ecx,[rbx+tensor.k]
    test ecx,255
    jnz .no
    cmp ecx,MAX_WIDTH
    ja .no
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,7
    jnz .no
    call imma_sk_ok
    test eax,eax
    mov eax,0
    jz .no
    mov rax,[r13+SGU_IMMA]
.no:
    pop rbx
%endif
    ret
%ifdef SASS_SM120
; Two-token verify matvec that reads the weights once, bit-identical to single-token decode.
; Takes emit_fast_gemv's registers. CF=1 if launched; CF=0 leaves RAX and RCX untouched.
try_pair_gemv:
    push rax
    push rcx
    cmp qword [batch],2
    jne .no
    test r14d,r14d
    jnz .no
    cmp eax,13
    je .q5k
    cmp byte [use_imma],0
    je .no
    cmp eax,14
    je .q6k
    cmp eax,8
    jne .no
    cmp qword [rbx+tensor.imma],0
    je .no
    test ecx,1023
    jnz .no
    call .quantize
    ARG64_AT 0x00,[rbx+tensor.imma]
    mov edi,k_gemv_q8_dp4a_pair
    jmp .int8
.q6k:
    test ecx,255
    jnz .no
    call .quantize
    WEIGHT_VA 0x00,rbx
    mov edi,k_matvec_q6_k_pair
.int8:
    ARG64_AT 0x10,[imma_q]
    ARG64_AT 0x28,[imma_sc]
    jmp .launch
.q5k:
    test ecx,255
    jnz .no
    WEIGHT_VA 0x00,rbx
    mov [args+0x10],r12
    mov edi,k_gemv_q5k_pair
.launch:
    mov [args+0x08],r13
    ARG32_AT 0x18,[rbx+tensor.n]
    ARG32_AT 0x1c,[rbx+tensor.k]
    ARG32_AT 0x20,[rbx+tensor.row]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX edi,rsi,128,64,1024
    pop rcx
    pop rax
    stc
    ret
.no:
    pop rcx
    pop rax
    clc
    ret
.quantize:
    mov rdi,r12
    add ecx,ecx
    jmp emit_decode_quant
%endif
%endif

%ifndef SASS_SM120
; ----------------------------------------------------------------------------
; Batched prompt GEMMs from the kernel pack's prefill table (kernels.asm,
; pack_prefill_gemm_tab): an entry for the weight class with layout 1 (raw GGUF
; blocks, as this engine keeps them) runs the projection as one int8 tensor-core
; GEMM over the whole chunk instead of a GEMV per token. No weight copies.
; ----------------------------------------------------------------------------

; kq_pack_gemm: RBX = tensor, R12 = x_va, R13 = y_va, R14D = flags (bit 0 add_res,
; bit 1 mul_sigmoid). When the pack has a GEMM for the tensor's class in GGUF
; layout and the shape fits (batch >= KQ_MIN_BATCH, M % 64 == 0, K % 256 == 0,
; W aligned as the entry asks, no mul_sigmoid), emits k_quant_q8_batch (unless
; imma_input already holds x), the entry's prep (Q4_K block sums, once per x),
; the GEMM and, when the chunk takes stream-K, the fixup; EAX = 1. Else EAX = 0
; and nothing is emitted. Keeps every register but RAX. grid_y = batch after.
kq_pack_gemm:
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r15
    xor eax,eax
    cmp byte [kq_gemm_off],0
    jne .no
    cmp qword [kq_fx],0
    je .no
    cmp byte [use_imma],0
    je .no
    cmp qword [batch],KQ_MIN_BATCH
    jb .no
    test r14d,2
    jnz .no
    mov eax,[kq_m]                  ; the GEMM's rows (kq_m, else the tensor's)
    test eax,eax
    jnz .m_chk
    mov eax,[rbx+tensor.n]
.m_chk:
    test eax,63
    mov eax,0
    jnz .no
    mov ecx,[rbx+tensor.k]
    test ecx,255
    jnz .no
    cmp ecx,MAX_WIDTH
    ja .no
    mov edx,[rbx+tensor.type]
    mov edi,1                       ; class 1: Q4_K
    cmp edx,12
    je .class
    mov edi,2                       ; class 2: Q6_K
    cmp edx,14
    je .class
    mov edi,3                       ; class 3: Q5_K
    cmp edx,13
    jne .no
.class:
    lea r15,[pack_prefill_gemm_tab]
    mov ecx,[pack_prefill_gemm_n]
.find:
    test ecx,ecx
    jz .no
    cmp [r15],edi
    jne .next
    cmp dword [r15+PFE_LAYOUT],PFL_GGUF
    je .found
.next:
    add r15,PFE_SIZE
    dec ecx
    jmp .find
.found:
    mov r8,[rbx+tensor.offset]
    add r8,[weights]                ; W
    test r8d,[r15+PFE_WALIGN]
    jnz .no
    mov eax,1
    cmp byte [kq_probe],0
    jne .no                         ; probe: it would run
    mov eax,[kq_m]                  ; rows (Gate | Up as one GEMM: 2 n) and Y stride
    test eax,eax
    jnz .m_set
    mov eax,[rbx+tensor.n]
.m_set:
    mov [kq_cur_m],eax
%ifdef GSQ_MMQ
    ; Only full, contiguous B16 tiles, no epilogue, no stacked views.
    cmp byte [gsq_iq],0
    je .wide_kq
    cmp qword [batch],16
    jne .wide_kq
    test r14d,r14d
    jnz .wide_kq
    cmp dword [kq_m],0
    jne .wide_kq
    cmp dword [kq_ldy],0
    jne .wide_kq
    cmp dword [rbx+tensor.k],2048
    je .few_kq
    cmp dword [rbx+tensor.k],4096
    jne .wide_kq
.few_kq:
    extern k_gsq_ds4,k_gsq_q4_2048,k_gsq_q4_4096,k_gsq_q5_2048,k_gsq_q5_4096,k_gsq_q6_2048,k_gsq_q6_4096
    ; Do not expose packed half2 DS4 as a cached FP32 scale view.
    mov qword [imma_input],0
    mov qword [kq_ss_input],0
    mov [args],r12
    ARG64_AT 8,[imma_q]
    ARG64_AT 16,[imma_sc]
    mov esi,[rbx+tensor.k]
    shr esi,4
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov edi,k_gsq_ds4
    mov eax,k_gsq_dense
    cmp dword [rbx+tensor.type],14
    cmove edi,eax
    OP_EX edi,rsi,32,32,1024
    mov [args],r13
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+8],rax
    ARG64_AT 16,[imma_q]
    ARG64_AT 24,[imma_sc]
    ARG32_AT 32,[kq_cur_m]
    mov esi,[kq_cur_m]
    shr esi,4
    mov edi,k_gsq_q4_2048
    mov eax,k_gsq_q4_4096
    cmp dword [rbx+tensor.type],12
    je .pick_width
    mov edi,k_gsq_q5_2048
    mov eax,k_gsq_q5_4096
    cmp dword [rbx+tensor.type],13
    je .pick_width
    mov edi,k_gsq_q6_2048
    mov eax,k_gsq_q6_4096
.pick_width:
    cmp dword [rbx+tensor.k],4096
    cmove edi,eax
    OP_EX edi,rsi,128,128,4096
    jmp .done
.wide_kq:
%endif
    mov edx,[kq_ldy]
    test edx,edx
    cmovz edx,eax
    mov [kq_cur_ldy],edx
    mov dword [grid_z],1
    ; Q8 activations over ceil(B / 128) * 128 rows, as the Q8_0 IMMA path
    cmp r12,[imma_input]
    je .quantized
    mov [imma_input],r12
    mov qword [kq_ss_input],0
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    mov [args+0x10],r12
    mov rax,[state_va]
    sub rax,8
    mov [args+0x18],rax
    ARG32_AT 0x20,[rbx+tensor.k]
    ARG64_AT 0x28,[kq_ss]           ; and the GEMMs' XS in the same pass
    mov [kq_ss_input],r12
    mov esi,[batch]
    add esi,127
    and esi,-128
    mov dword [grid_y],1
    OP_EX k_quant_q8_xs_batch,rsi,256,48,1024
.quantized:
    ; the entry's prep over the Q8 rows (XS: activation scales and block
    ; sums, step-major), once per x, when the quantizer above did not write it
    cmp qword [r15+PFE_PREP],0
    je .gemm
    cmp r12,[kq_ss_input]
    je .gemm
    mov [kq_ss_input],r12
    ARG64_AT 0x00,[kq_ss]
    ARG64_AT 0x08,[imma_q]
    ARG64_AT 0x10,[imma_sc]
    mov eax,[rbx+tensor.k]
    shr eax,5
    mov [args+0x18],eax
    mov rax,[state_va]
    sub rax,8
    mov [args+0x20],rax             ; state (batch at +16)
    mov esi,[batch]
    add esi,127
    and esi,-128
    mov dword [grid_y],1
    mov edi,[r15+PFE_PREP]
    OP_EX edi,rsi,256,64,1024
.gemm:
    mov [args+0x00],r13             ; Y
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax             ; W (launch_ex clobbered R8)
    ARG64_AT 0x10,[imma_q]
    ARG64_AT 0x18,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x20],rax             ; state (batch at +16)
    mov eax,[kq_cur_ldy]
    mov [args+0x28],eax             ; Y row stride
    ARG32_AT 0x2c,[rbx+tensor.k]
    mov rax,[rbx+tensor.row]
    mov [args+0x30],eax             ; GGUF row bytes
    mov eax,r14d
    and eax,1
    mov [args+0x34],eax             ; add_res
    ARG64_AT 0x38,[kq_ss]
    mov eax,[kq_cur_m]
    mov ecx,[r15+PFE_TM_SH]
    shr eax,cl
    mov [args+0x44],eax             ; M / 64
    mov r8d,eax                     ; tiles_m
    ARG64_AT 0x48,[kq_fx]
    mov ecx,[r15+PFE_TN_SH]
    mov edx,1
    shl edx,cl
    dec edx
    add edx,[batch]
    shr edx,cl                      ; tiles_n
    mov esi,r8d
    imul esi,edx                    ; tiles
    ; Stream-K over the pack's CTA count when whole-tile waves would fill under
    ; 90% of it and the grid is under two waves (llama.cpp's rule; gpuG4).
    xor edi,edi
    mov ecx,[r15+PFE_SK]            ; CTAs per SM x the GPU's SMs, at most 256
    mov eax,[gpu_sm_count]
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
    jae .grid                       ; two or more waves: whole tiles
    lea eax,[rsi+rcx-1]
    push rdx
    xor edx,edx
    div ecx                         ; waves
    imul eax,ecx                    ; CTA slots of whole tiles
    mov edi,eax
    imul eax,esi,100
    xor edx,edx
    div edi                         ; fill %
    pop rdx
    xor edi,edi
    cmp eax,90
    jae .grid
    mov eax,[rbx+tensor.k]
    shr eax,6                       ; K / 64 (64-deep steps per tile)
    imul eax,esi                    ; total 64-deep steps
    shr eax,3                       ; at least eight 64-deep steps a CTA
    cmp eax,esi
    jbe .grid                       ; K <= 512: whole tiles launch >= as many CTAs with no fixup
    mov edi,ecx
    cmp edi,eax
    cmova edi,eax
.grid:
    mov [args+0x40],edi             ; stream-K CTAs (0: one tile per CTA)
    mov [grid_y],r8d
    mov esi,edx                     ; grid (tiles_n, tiles_m)
    test edi,edi
    jz .launch
    mov esi,edi                     ; stream-K: grid (CTAs, 1)
    mov dword [grid_y],1
.launch:
    push rdi
    mov eax,[r15+PFE_BLOCK]
    mov [k_block_x],eax
    mov eax,[r15+PFE_REGS]
    mov [k_regs],eax
    mov eax,[r15+PFE_SMEM]
    mov [k_shmem],eax
    mov eax,[r15+PFE_DW17]
    shr eax,18
    and eax,63
    mov [k_smem_cfg],eax
    mov dword [k_prefetch],8192
    mov edi,[r15+PFE_KERNEL]
    call launch_ex
    pop rdi
    test edi,edi
    jz .done
    cmp qword [r15+PFE_POST],0
    je .done
    ; fixup: the CTA that finished a tile adds the earlier CTAs' partials
    mov [args+0x00],r13
    ARG64_AT 0x08,[kq_fx]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x10],rax
    mov eax,[kq_cur_ldy]
    mov [args+0x18],eax             ; ldY
    mov eax,[rbx+tensor.k]
    shr eax,6
    mov [args+0x1c],eax             ; K / 64
    mov eax,[kq_cur_m]
    shr eax,6
    mov [args+0x20],eax             ; M / 64
    mov [args+0x24],edi             ; CTAs
    mov dword [grid_y],1
    mov esi,edi
    mov edi,[r15+PFE_POST]
    OP_EX edi,rsi,256,56,1024
.done:
    mov eax,[batch]
    mov [grid_y],eax
    mov eax,1
.no:
    pop r15
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret
%endif

%ifndef SASS_SM120
; kq_pack_ok: RBX = tensor; EAX = 1 when kq_pack_gemm would run it at this
; batch (nothing emitted). Keeps every register but RAX.
kq_pack_ok:
    mov byte [kq_probe],1
    call kq_pack_gemm
    mov byte [kq_probe],0
    ret

; kq_ffn_pack: R13 = layer. The dense FFN of a prompt chunk on the pack's GEMMs:
; Gate | Up into sgate as [B, 2H] (one M = 2H GEMM when the two tensors are
; adjacent in the file, as GGUF writers lay them out; else two GEMMs with row
; stride 2H; the [B, 2H] rows span the sgate and sup slots, which graph_alloc
; lays out back to back (ACT_SLOT_NEXT)), then k_swiglu_quant_q8_xs_batch packs
; silu(gate) * up straight into the Q8 input of the down projection and its XS
; (imma_input = kq_ss_input = sup, which stays unwritten). Only when the down
; projection takes the pack's GEMM too. EAX = 1 when emitted, else 0 and nothing
; is emitted. Keeps every register but RAX.
kq_ffn_pack:
    push rbx
    push rcx
    push rdx
    push rsi
    push r12
    push r13
    push r14
    push r15
    mov r15,r13
    xor r14d,r14d                   ; flags of the probes and GEMMs below: none
    xor eax,eax                     ; (the down GEMM adds the residual, no mul_sigmoid)
    mov rbx,[r15+DDW]
    call kq_pack_ok
    test eax,eax
    jz .no
    mov rbx,[r15+DG]
    mov rcx,[r15+DU]
    xor eax,eax
    mov edx,[rbx+tensor.type]
    cmp edx,[rcx+tensor.type]
    jne .no
    mov edx,[rbx+tensor.k]
    cmp edx,[rcx+tensor.k]
    jne .no
    mov edx,[rbx+tensor.n]
    cmp edx,[rcx+tensor.n]
    jne .no
    cmp edx,[ffwidth]
    jne .no
    test edx,255
    jnz .no
    call kq_pack_ok
    test eax,eax
    jz .no
    mov rbx,rcx
    call kq_pack_ok
    test eax,eax
    jz .no
    mov rbx,[r15+DG]
    mov eax,[rbx+tensor.n]
    add eax,eax
    mov [kq_ldy],eax
    mov r12,[sx_norm]
    mov r13,[sgate]
    mov eax,[rbx+tensor.n]
    imul rax,[rbx+tensor.row]
    add rax,[rbx+tensor.offset]
    mov rcx,[r15+DU]
    cmp rax,[rcx+tensor.offset]
    jne .two
    mov eax,[kq_ldy]
    mov [kq_m],eax                  ; adjacent: one GEMM over Gate | Up
    call kq_pack_gemm
    jmp .swiglu
.two:
    call kq_pack_gemm
    mov rbx,[r15+DU]
    mov eax,[rbx+tensor.n]
    lea r13,[r13+rax*4]
    call kq_pack_gemm
.swiglu:
    mov dword [kq_m],0
    mov dword [kq_ldy],0
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    ARG64_AT 0x10,[sgate]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x18],rax             ; state (batch at +16)
    mov eax,[ffwidth]
    mov [args+0x20],eax             ; H
    ARG64_AT 0x28,[kq_ss]           ; and the down GEMM's XS
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,[batch]
    add esi,127
    and esi,-128
    OP_EX k_swiglu_quant_q8_xs_batch,rsi,256,48,1024
    mov eax,[batch]
    mov [grid_y],eax
    mov rax,[sup]
    mov [imma_input],rax            ; the down GEMM's x: packed above, sup stays unwritten
    mov [kq_ss_input],rax
    mov eax,1
.no:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret
%endif

%ifndef SASS_SM120
; kq_mv_gguf: RBX = tensor, R12 = x_va, R13 = y_va, R14D = flags. Decode or
; two-token verify, Q4_K / Q5_K GGUF blocks, no mul_sigmoid, K % 256 == 0, W 16-byte
; aligned: x to Q8_1 (k_quant_q8_1_vec, once per x), then k_mv_q4kg / k_mv_q5kg
; (one warp per row, Y (+)= W x); EAX = 1. Else EAX = 0, nothing emitted.
; Keeps every register but RAX.
kq_mv_gguf:
    extern k_mv_q4kg_pair, k_mv_q5kg_pair
    push rcx
    push rdx
    push rsi
    push rdi
    xor eax,eax
    cmp byte [kq_gemm_off],0
    jne .no
    cmp byte [use_imma],0
    je .no
    cmp qword [batch],1
    je .shape
    cmp byte [mtp_verify_snap],0
    je .no
    cmp qword [batch],2
    jne .no
.shape:
    test r14d,2
    jnz .no
    mov ecx,[rbx+tensor.k]
    test ecx,255
    jnz .no
    cmp ecx,MAX_WIDTH
    ja .no
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,15
    jnz .no
%ifdef GSQ_MMQ
%ifndef SASS_SM120
    mov edi,k_mv_q4k_mmvq
    cmp dword [rbx+tensor.type],12
    je .go
    mov edi,k_mv_q5k_mmvq
    cmp dword [rbx+tensor.type],13
    jne .no
%else
    mov edi,k_mv_q4kg
    cmp dword [rbx+tensor.type],12
    je .go
    mov edi,k_mv_q5kg
    cmp dword [rbx+tensor.type],13
    jne .no
%endif
%else
    mov edi,k_mv_q4kg
    cmp dword [rbx+tensor.type],12
    je .go
    mov edi,k_mv_q5kg
    cmp dword [rbx+tensor.type],13
    jne .no
%endif
.go:
    cmp qword [batch],2
    jne .quant
    add ecx,ecx
    mov edi,k_mv_q4kg_pair
    cmp dword [rbx+tensor.type],12
    je .quant
    mov edi,k_mv_q5kg_pair
.quant:
    push rdi
    mov rdi,r12
    call emit_decode_quant          ; ECX = batch * K
    pop rdi
    mov [args+0x00],r13             ; Y
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax             ; W
    ARG64_AT 0x10,[imma_q]
    ARG64_AT 0x18,[imma_sc]
    mov eax,[kq_m]                  ; rows (Gate | Up as one GEMV: 2 n)
    test eax,eax
    jnz .m_set
    mov eax,[rbx+tensor.n]
.m_set:
    mov [args+0x20],eax             ; M
    mov esi,eax
    mov eax,[rbx+tensor.k]
    shr eax,8
    mov [args+0x24],eax             ; K / 256
    mov rax,[rbx+tensor.row]
    mov [args+0x28],eax             ; row bytes
    mov eax,r14d
    and eax,1
    mov [args+0x2c],eax             ; add_res
    mov dword [grid_y],1
    mov dword [grid_z],1
%ifdef GSQ_MMQ
%ifndef SASS_SM120
    OP_EX edi,rsi,128,48,1024
%else
    add esi,3
    shr esi,2
    OP_EX edi,rsi,128,96,1024
%endif
%else
    add esi,3
    shr esi,2
    OP_EX edi,rsi,128,96,1024
%endif
    mov eax,[batch]
    mov [grid_y],eax
    mov eax,1
.no:
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret
%endif

%ifndef SASS_SM120
; kq_ffn_mv: R13 = layer. One token's dense FFN Gate | Up as one pack GEMV
; (k_mv_q4kg / k_mv_q5kg over 2H rows into sgate) when the two tensors are
; adjacent in the file, then SwiGLU into sup. EAX = 1 when emitted, else 0
; and nothing is emitted. Keeps every register but RAX.
kq_ffn_mv:
    push rbx
    push rcx
    push rdx
    push rsi
    push r12
    push r13
    push r14
    push r15
    mov r15,r13
    xor eax,eax
    cmp qword [batch],1
    jne .no
    mov rbx,[r15+DG]
    mov rcx,[r15+DU]
    mov edx,[rbx+tensor.type]
    cmp edx,[rcx+tensor.type]
    jne .no
    mov edx,[rbx+tensor.k]
    cmp edx,[rcx+tensor.k]
    jne .no
    mov edx,[rbx+tensor.n]
    cmp edx,[rcx+tensor.n]
    jne .no
    cmp edx,[ffwidth]
    jne .no
    mov eax,[rbx+tensor.n]
    imul rax,[rbx+tensor.row]
    add rax,[rbx+tensor.offset]
    cmp rax,[rcx+tensor.offset]
    mov eax,0
    jne .no
    mov eax,[rbx+tensor.n]
    add eax,eax
    mov [kq_m],eax
    mov r12,[sx_norm]
    mov r13,[sgate]
    xor r14d,r14d
    call kq_mv_gguf
    mov dword [kq_m],0
    test eax,eax
    jz .no
    ; SwiGLU: sup = up * silu(gate), up = sgate + H, gate = sgate
    mov rax,[sgate]
    mov ecx,[ffwidth]
    lea rdx,[rax+rcx*4]
    mov [args+0x00],rdx
    mov [args+0x08],rax
    mov rdx,[sup]
    mov [args+0x10],rdx
    mov [args+0x18],rcx
    mov [args+0x20],rcx
    mov rsi,rcx
    add rsi,31
    shr rsi,5
    ; a down projection that reads Q8_1 (Q4_K/Q5_K/Q6_K, K % 256 == 0): the
    ; SwiGLU writes its Q8_1 copy too (k_swiglu_q8_1_vec), no quantize launch
    mov rdx,[r15+DDW]
    mov eax,[rdx+tensor.type]
    cmp eax,12
    jb .plain_sg
    cmp eax,14
    ja .plain_sg
    test ecx,255
    jnz .plain_sg
    mov rax,[sup]
    mov [args+0x10],rdx             ; (placeholder, rewritten below)
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    mov rax,[sgate]
    lea rdx,[rax+rcx*4]
    mov [args+0x10],rdx             ; up
    mov [args+0x18],ecx             ; K
    mov [args+0x20],rax             ; gate
    ARG64_AT 0x28,[sup]             ; out (f32)
    mov esi,ecx
    shr esi,8
    OP_EX k_swiglu_q8_1_vec,rsi,256,32,1024
    mov rax,[sup]
    mov [decode_q_input],rax
    mov eax,1
    jmp .no
.plain_sg:
    OP k_swiglu,rsi
    mov eax,1
.no:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret
%endif

%ifndef SASS_SM120
; ab_multi_mv: R13 = layer. One token's DeltaNet alpha and beta (Q8_0, M = Hv
; each) as one launch of the multi-projection Q8_0 GEMV (flags 4, the path
; QKV | Z | alpha | beta takes when all four are Q8_0) with two segments.
; EAX = 1 when emitted, else 0. Keeps every register but RAX.
ab_multi_mv:
    push rcx
    push rdx
    push rsi
    push rdi
    push r9
    push r10
    xor eax,eax
    cmp byte [kq_gemm_off],0
    jne .no
    cmp qword [batch],1
    jne .no
    cmp byte [use_imma],0
    je .no
    test dword [dim],255
    jnz .no
    test dword [dim],1023            ; k_gemv_q8_planar: f32 x
    jz .no
    mov rcx,[r13+ALPHA]
    cmp dword [rcx+tensor.type],8
    jne .no
    mov rdx,[r13+BETA]
    cmp dword [rdx+tensor.type],8
    jne .no
    cmp qword [rcx+tensor.imma],0   ; planar copies (k_gemv_q8_planar's layout)
    je .no
    cmp qword [rdx+tensor.imma],0
    je .no
    mov eax,[rcx+tensor.row]
    cmp eax,[rdx+tensor.row]
    mov eax,0
    jne .no
    Q8_DECODE_WEIGHT r9,rcx
    mov [args+0x00],r9              ; w0 = alpha
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sa]
    mov [args+0x10],r9              ; y0
    mov r9d,[hvalue]
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rcx+tensor.row]
    mov [args+0x20],r10d            ; row stride
    mov dword [args+0x24],4         ; multi-projection
    mov qword [args+0x28],0
    Q8_DECODE_WEIGHT r10,rdx
    mov [args+0x30],r10             ; w1 = beta
    mov [args+0x48],r10             ; (segments 2, 3: empty)
    mov [args+0x60],r10
    mov r10,[sb]
    mov [args+0x38],r10             ; y1
    mov [args+0x50],r10
    mov [args+0x68],r10
    add r9d,[hvalue]
    mov [args+0x40],r9d             ; M01
    mov [args+0x58],r9d             ; M012
    mov [args+0x44],r9d             ; total M
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea esi,[r9d+3]
    shr esi,2
    OP_EX k_gemv_q8_planar,rsi,128,64,1024
    mov eax,1
.no:
    pop r10
    pop r9
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret
%endif

%ifndef SASS_SM120
; ab_pack_gemm: R13 = layer. A prompt chunk's DeltaNet alpha and beta (M = Hv
; each, under the GEMM's 64-row tile) as one pack GEMM over 2 Hv rows when the
; two tensors are adjacent in the file: [B, 2 Hv] rows into sgate (free during
; the DeltaNet), which k_delta_gates_precompute reads (ab_src) and writes to
; sa, sb as before. EAX = 1 when emitted. Keeps every register but RAX.
ab_pack_gemm:
    push rbx
    push rcx
    push rdx
    push r12
    push r13
    push r14
    push r15
    mov r15,r13
    xor eax,eax
    mov rbx,[r15+ALPHA]
    mov rcx,[r15+BETA]
    mov edx,[rbx+tensor.type]
    cmp edx,[rcx+tensor.type]
    jne .no
    mov edx,[rbx+tensor.n]
    cmp edx,[rcx+tensor.n]
    jne .no
    cmp edx,[hvalue]
    jne .no
    cmp edx,128                     ; [B, 2 Hv] rows within sgate (w_ff >= 256)
    ja .no
    lea eax,[rdx-1]
    test eax,edx                    ; Hv a power of two (the precompute's mask)
    mov eax,0
    jnz .no
    mov eax,[rbx+tensor.n]
    imul rax,[rbx+tensor.row]
    add rax,[rbx+tensor.offset]
    cmp rax,[rcx+tensor.offset]
    mov eax,0
    jne .no
    mov eax,[hvalue]
    add eax,eax
    mov [kq_m],eax
    mov [kq_ldy],eax
    mov r12,[sx_norm]
    mov r13,[sgate]
    xor r14d,r14d
    call kq_pack_gemm
    mov dword [kq_m],0
    mov dword [kq_ldy],0
    test eax,eax
    jz .no
    mov rax,[sgate]
    mov [ab_src],rax
    mov eax,1
.no:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdx
    pop rcx
    pop rbx
    ret
%endif

%ifdef GSQ_MMQ
%include "host_gsq_stream.inc"
extern k_gsq_qact, k_gsq_bf16
extern k_gsq_pack
extern k_moe_expert_gate_up_swiglu_iq2xxs_dp,k_moe_expert_down_accum_iq2xxs_dp
extern k_moe_expert_gate_up_swiglu_iq2xs_dp,k_moe_expert_down_accum_iq2xs_dp
extern k_moe_expert_gate_up_swiglu_iq3xxs_dp,k_moe_expert_down_accum_iq3xxs_dp
extern k_moe_expert_gate_up_swiglu_iq3s_dp,k_moe_expert_down_accum_iq3s_dp
extern k_moe_expert_gate_up_swiglu_iq2s_dp,k_moe_expert_down_accum_iq2s_dp
extern k_gsq_bucket16,k_gsq_gu16,k_gsq_down16,k_gsq_down16_iq3xxs,k_gsq_down16_iq2s,k_gsq_sum8
extern k_gsq_bucket128,k_gsq_gu_wide_iq3s,k_gsq_down_wide_iq3s
%ifndef SASS_SM120
extern k_gsq_moe_mmq_gu_iq3s,k_gsq_moe_mmq_down_iq3s
extern k_gsq_moe_mmq_gu_iq3xxs,k_gsq_moe_mmq_down_iq3xxs
extern k_gsq_moe_mmq_gu_iq2xxs,k_gsq_moe_mmq_gu_iq2xs
extern k_gsq_moe_mmq_gu_iq2s,k_gsq_moe_mmq_down_iq2s
%endif
extern k_gsq_gu16_iq3xxs,k_gsq_gu16_iq2xxs,k_gsq_gu16_iq2xs,k_gsq_gu16_iq2s,k_gsq_gu16_iq1m,k_gsq_gu16_iq1m_hmma,k_gsq_srouter2048,k_gsq_srouter2048_cublas
extern k_gsq_hc_joint,k_gsq_hc_join
extern k_gemv_q8_mmvq,k_gemv_q8_mmvq_small,k_gemv_iq4xs_mmvq,k_mv_q4k_mmvq,k_mv_q5k_mmvq,k_mv_q6k_mmvq
section .bss
alignb 8
gsq_hc_view: resq 1
gsq_hc_ready: resq 1
gsq_mmvq_nw2: resb 1
gsq_force_mmq: resb 1
section .rodata
extern k_gsq_verify_iq2xxs_gu,k_gsq_verify_iq2xs_gu,k_gsq_verify_iq3xxs_gu,k_gsq_verify_iq3s_gu,k_gsq_verify_iq2s_gu
extern k_gsq_verify_iq3xxs_down,k_gsq_verify_iq3s_down,k_gsq_verify_iq2s_down
gsq_verify_gu: dd k_gsq_verify_iq2xxs_gu,k_gsq_verify_iq2xs_gu,k_gsq_verify_iq3xxs_gu,0,0,k_gsq_verify_iq3s_gu,k_gsq_verify_iq2s_gu
gsq_verify_down: dd 0,0,k_gsq_verify_iq3xxs_down,0,0,k_gsq_verify_iq3s_down,k_gsq_verify_iq2s_down
gsq_gu_table: dd k_gsq_gu16_iq2xxs,k_gsq_gu16_iq2xs,k_gsq_gu16_iq3xxs,0,0,k_gsq_gu16,k_gsq_gu16_iq2s
gsq_down_table: dd 0,0,k_gsq_down16_iq3xxs,0,0,k_gsq_down16,k_gsq_down16_iq2s
%ifndef SASS_SM120
gsq_moe_mmq_gu_table: dd k_gsq_moe_mmq_gu_iq2xxs,k_gsq_moe_mmq_gu_iq2xs,k_gsq_moe_mmq_gu_iq3xxs,0,0,k_gsq_moe_mmq_gu_iq3s,k_gsq_moe_mmq_gu_iq2s
gsq_moe_mmq_down_table: dd 0,0,k_gsq_moe_mmq_down_iq3xxs,0,0,k_gsq_moe_mmq_down_iq3s,k_gsq_moe_mmq_down_iq2s
%endif
gsq_dp_gu_table: dd k_moe_expert_gate_up_swiglu_iq2xxs_dp,k_moe_expert_gate_up_swiglu_iq2xs_dp,k_moe_expert_gate_up_swiglu_iq3xxs_dp,0,0,k_moe_expert_gate_up_swiglu_iq3s_dp,k_moe_expert_gate_up_swiglu_iq2s_dp
gsq_dp_down_table: dd k_moe_expert_down_accum_iq2xxs_dp,k_moe_expert_down_accum_iq2xs_dp,k_moe_expert_down_accum_iq3xxs_dp,0,0,k_moe_expert_down_accum_iq3s_dp,k_moe_expert_down_accum_iq2s_dp
section .text

; Only the fixed top-8 shape has the row pitches used by GSQ_GROUP.
; For each projection keep the existing indexed path as the fallback.
gsq_can_group:
    xor eax,eax
%ifndef GSQ_INDEX_ONLY
    cmp byte [gsq_iq],0
    je .no
    cmp qword [batch],2
    jb .no
    cmp qword [batch],512
    ja .no
    cmp qword [batch],16
    jbe .group_shape
    cmp byte [gsq_wide],0
    je .no
.group_shape:
    cmp qword [experts],256
    jne .no
    cmp qword [topk],8
    jne .no
    cmp qword [dim],2048
    jne .no
    cmp qword [ffwidth],512
    jne .no
    inc eax
.no:
%endif
    ret

gsq_bucket:
    ARG 0,[sids]
    ARG 1,[s_sorted_tok]
    ARG 2,[s_sorted_slot]
    imul eax,[batch],8
    mov [args+24],eax
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp qword [batch],16
    jbe .short
    ; Slot list (<=512 KiB) lives in sconv (idle during MoE), leaving all 32 MiB of s_moe_out free.
    mov rax,[sconv]
    mov [args+16],rax
    mov eax,512
    mov r8d,2048
    cmp qword [batch],128
    cmova eax,r8d
    mov [args+32],eax
    OP_EX k_gsq_bucket128,256,32,32,1024
    ret
.short:
    OP_EX k_gsq_bucket16,64,128,32,1024
    ret

gsq_slot_args:
    ARG 3,[s_sorted_tok]
    ARG 4,[s_sorted_slot]
    mov dword [args+72],64
    imul eax,[batch],8
    cmp qword [batch],16
    jbe .set
    mov rax,[sconv]
    mov [args+32],rax
    mov eax,512
    mov r8d,2048
    cmp qword [batch],128
    cmova eax,r8d
    mov [args+72],eax
    mov eax,256
.set:
    mov [grid_y],eax
    ret

; RDX = expert matrix; RSI = activation; ECX = elements/token.
gsq_group_args:
    mov r10d,k_gsq_pack
    cmp byte [mtp_verify_snap],0
    je .prompt
    mov r11d,1                      ; MMVQ rounds the activation scale to FP16
    call gsq_qact.with_mode
    jmp .ready
.prompt:
    call gsq_qact.with_kernel
.ready:
    WEIGHT_VA 0,rdx
    mov [args+8],rsi
    call gsq_slot_args
    ARG 5,[iq_va]
    mov dword [grid_z],1
    ret

gsq_group_gu:
    mov rdx,[r13+EG]
%ifndef SASS_SM120
    mov eax,[rdx+tensor.type]
    mov rcx,[r13+EU]
    cmp eax,[rcx+tensor.type]
    jne .not_mmq_gu
    sub eax,16
    cmp eax,6
    ja .not_mmq_gu
    mov edi,[gsq_moe_mmq_gu_table+rax*4]
    test edi,edi
    jz .not_mmq_gu
    cmp qword [batch],32
    jb .not_mmq_gu
    cmp qword [imma_q],0
    je .not_mmq_gu
    cmp qword [dim],2048
    jne .not_mmq_gu
    cmp qword [ffwidth],512
    jne .not_mmq_gu
    push rdi
    mov qword [imma_input],0
    mov qword [kq_ss_input],0
    mov qword [decode_q_input],0
    ARG 0,[sx_norm]
    ARG64_AT 8,[imma_q]
    ARG64_AT 16,[imma_sc]
    mov esi,[batch]
    shl esi,3
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_gsq_dense,rsi,32,32,1024
    WEIGHT_VA 0,[r13+EG]
    ARG64_AT 8,[imma_q]
    ARG 2,[sgate]
    call gsq_slot_args
    ARG 5,[iq_va]
    WEIGHT_VA 48,[r13+EU]
    ARG 7,[sup]
    ARG64_AT 64,[imma_sc]
    mov dword [grid_z],2
    mov dword [k_block_x],256
    mov dword [k_regs],128
    mov dword [k_shmem],0x6700
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    pop rdi
    mov esi,8
    call launch_ex
    mov dword [k_smem_cfg],9
    jmp .gu_done
.not_mmq_gu:
%endif
    mov rsi,[sx_norm]
    mov ecx,2048
    call gsq_group_args
    ARG 2,[sgate]
    WEIGHT_VA 48,[r13+EU]
    ARG 7,[sup]
    mov dword [grid_z],2
    mov eax,[rdx+tensor.type]
    mov edi,[gsq_gu_table+rax*4-16*4]
    cmp byte [mtp_verify_snap],0
    je .prompt_gu
    mov edi,[gsq_verify_gu+rax*4-16*4]
    jmp .launch
.prompt_gu:
    cmp eax,21
    jne .launch
    cmp qword [batch],24
    jbe .launch
    mov edi,k_gsq_gu_wide_iq3s
.launch:
    OP_EX_PF edi,128,128,96,3072,8192
.gu_done:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    VECTOR k_swiglu,[sup],[sgate],[sup],4096,4096
    ret

gsq_group_iq1m:
    ARG 0,[sx_norm]
    ARG 1,[s_moe_out]
    mov dword [args+16],1
    mov esi,[batch]
    shl esi,3
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_gsq_pack,rsi,32,32,1024
    WEIGHT_VA 0,[r13+EG]
    ARG 1,[s_moe_out]
    ARG 2,[sgate]
    call gsq_slot_args
    ARG 5,[iq_va]
    WEIGHT_VA 48,[r13+EU]
    ARG 7,[sup]
    ARG 8,[sx_norm]
    ; Arg 10: 1 iff B in [2..8] (mul_mat_vec_q_moe 1-warp FFMA); 0 for B=1 and B>=9 (mul_mat_vec_q SMEM FADD).
    xor eax,eax
    cmp byte [mtp_verify_snap],0
    jne .iq1m_ffma_set
    cmp qword [batch],2
    jb .iq1m_ffma_set
    cmp qword [batch],8
    ja .iq1m_ffma_set
    mov eax,1
.iq1m_ffma_set:
    mov [args+80],eax
    mov dword [grid_z],2
    OP_EX_PF k_gsq_gu16_iq1m,128,128,96,1024,12288
    cmp qword [batch],8
    jbe .iq1m_no_hmma
    mov eax,[batch]
    add eax,15
    shr eax,4
    add eax,eax
    mov [grid_z],eax
    OP_EX_PF k_gsq_gu16_iq1m_hmma,8,128,64,1024,8192
.iq1m_no_hmma:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    VECTOR k_swiglu,[sup],[sgate],[sup],4096,4096
    ret

gsq_group_down:
%ifndef SASS_SM120
    ; Full-batch IMMA MMQ down (B = 32..512): reuses existing sconv slot list (no re-bucket)
    ; and writes all [B, 8, 2048] f32 directly into the 32 MiB s_moe_out (no 4x B=128 slicing!).
    mov rdx,[r13+ED]
    mov eax,[rdx+tensor.type]
    sub eax,16
    cmp eax,6
    ja .legacy_down_check
    mov edi,[gsq_moe_mmq_down_table+rax*4]
    test edi,edi
    jz .legacy_down_check
    cmp qword [batch],32
    jb .legacy_down_check
    cmp qword [imma_q],0
    je .legacy_down_check
    cmp qword [dim],2048
    jne .legacy_down_check
    cmp qword [ffwidth],512
    jne .legacy_down_check
    push rdi
    mov qword [imma_input],0
    mov qword [kq_ss_input],0
    mov qword [decode_q_input],0
    ARG 0,[sup]
    ARG64_AT 8,[imma_q]
    ARG64_AT 16,[imma_sc]
    mov esi,[batch]
    shl esi,4
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_gsq_dense,rsi,32,32,1024
    WEIGHT_VA 0,[r13+ED]
    ARG64_AT 8,[imma_q]
    mov rax,[s_moe_out]
    push rax
    mov [args+16],rax
    call gsq_slot_args
    ARG 5,[iq_va]
    ARG64_AT 64,[imma_sc]
    mov dword [grid_z],1
    mov dword [k_block_x],256
    mov dword [k_regs],128
    mov dword [k_shmem],0x6700
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    pop rax                         ; s_moe_out
    pop rdi                         ; kernel symbol
    push rax                        ; keep s_moe_out for .down_sum
    mov esi,32
    call launch_ex
    mov dword [k_smem_cfg],9
    jmp .down_sum
.legacy_down_check:
%endif
    cmp qword [batch],128
    jbe .one
    ; For B > 128 non-MMQ fallback, run exact token-independent down+sum8 in <=128-token slices.
    push rbx
    push r12
    push r14
    push r15
    push qword [batch]
    push qword [sids]
    push qword [sup]
    push qword [sprob]
    push qword [sx]
    mov r12,[batch]                 ; remaining tokens
.slice:
    mov r14,r12
    cmp r14,128
    jbe .cur_ok
    mov r14,128
    cmp r12,152
    ja .cur_ok
    mov r14,r12
    shr r14,1                       ; keep both slices in [64, 76] (>24 wide IQ3_S)
.cur_ok:
    mov [batch],r14
    call gsq_bucket
    call .one
    mov rax,r14
    shl rax,5                       ; cur * 8 * 4 (sids, sprob)
    add [sids],rax
    add [sprob],rax
    mov rax,r14
    shl rax,14                      ; cur * 4096 * 4 (sup)
    add [sup],rax
    mov rax,r14
    shl rax,13                      ; cur * 2048 * 4 (sx)
    add [sx],rax
    sub r12,r14
    jnz .slice
    pop qword [sx]
    pop qword [sprob]
    pop qword [sup]
    pop qword [sids]
    pop qword [batch]
    mov eax,[batch]
    mov [grid_y],eax
    pop r15
    pop r14
    pop r12
    pop rbx
    ret
.one:
    mov rdx,[r13+ED]
    mov rsi,[sup]
    mov ecx,4096
    call gsq_group_args
    ; Keep the short layout for the standalone probes. In the wide path
    ; reserve a full MiB for the 128 x 4096 packed activations.
    mov rax,[s_moe_out]
    add rax,131072
    cmp qword [batch],16
    jbe .dst
    add rax,(1<<20)-131072
.dst:
    push rax
    mov [args+16],rax
    mov eax,[rdx+tensor.type]
    mov edi,[gsq_down_table+rax*4-16*4]
    cmp byte [mtp_verify_snap],0
    je .prompt_down
    mov edi,[gsq_verify_down+rax*4-16*4]
    jmp .launch
.prompt_down:
    cmp eax,21
    jne .launch
    cmp qword [batch],24
    jbe .launch
    mov edi,k_gsq_down_wide_iq3s
.launch:
    OP_EX_PF edi,128,128,96,3072,8192
.down_sum:
    pop rax
    mov [args],rax
    ARG 1,[sprob]
    ARG 2,[sx]
    mov eax,[batch]
    mov [grid_y],eax
    OP_EX k_gsq_sum8,8,256,32,1024
    ret

gsq_expert_input:
    mov eax,[rdx+tensor.type]
    cmp eax,31
    ja .mmvq_qact
    mov r10d,(1<<16)|(1<<17)|(1<<18)|(1<<21)|(1<<22)
    bt r10d,eax
    jnc .mmvq_qact
    mov r10d,k_gsq_pack
    cmp byte [gsq_force_mmq],0
    jne gsq_qact.with_kernel
    ; Match llama.cpp SM86 MMVQ->MMQ threshold: FP16 d (mode=1) for B<=thr, FP32 d above.
    mov r11d,8
    cmp eax,21
    je .thr_6
    cmp eax,18
    je .thr_7
    cmp eax,22
    jne .chk_thr
.thr_7:
    mov r11d,7
    jmp .chk_thr
.thr_6:
    mov r11d,6
.chk_thr:
    cmp [batch],r11
    ja gsq_qact.with_kernel
    mov r11d,1
    jmp gsq_qact.with_mode
.mmvq_qact:
    mov r10d,k_gsq_qact
    mov r11d,1
    jmp gsq_qact.with_mode
; RSI = FP32 input, ECX = elements/token. Return an independent rounded
; view in RSI, never mutate a shared norm or residual. The lazy MoE path
; is mutually exclusive with grouped scatter, so its output is scratch.
gsq_qact:
    mov r10d,k_gsq_qact
.with_kernel:
    mov r11d,[batch]
.with_mode:
    cmp byte [gsq_iq],0
    je .done
    test ecx,255
    jnz .done
    mov eax,[dim]
    imul eax,[topk]
    cmp ecx,eax
    ja .done
    push rdi
    push rdx
    push rcx
    push r8
    push r9
    mov [args],rsi
    ARG64_AT 0x08,[s_moe_out]
    mov [args+0x10],r11d
    mov esi,ecx
    imul esi,[batch]
    shr esi,8
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp r10d,k_gsq_pack
    jne .float
    OP_EX r10d,rsi,32,32,1024
    jmp .rounded
.float:
    OP_EX r10d,rsi,256,32,1024
.rounded:
    mov rsi,[s_moe_out]
    mov qword [imma_input],0
    mov qword [decode_q_input],0
    mov eax,[batch]
    mov [grid_y],eax
    pop r9
    pop r8
    pop rcx
    pop rdx
    pop rdi
.done:
    ret
%endif
; Fast single-matrix GEMV dispatcher:
;   RDI = tensor ptr, RSI = x_va, RDX = y_va, ECX = flags (bit0=add_res, bit1=mul_sig),
;   R8  = scale_va (for bit1), R9D = prefer_4w (1 = use 4w when K>=1024 & Q8_0)
; Uses turbo 128-thread Zero-I2FP kernels for Q8_0, Q4_K, Q6_K, F32; fallback otherwise.
emit_fast_gemv:
%ifdef Q4_BATCH_WIDE
    cmp byte [body_baking],0
    je .normal
    cmp qword [batch],1
    ja emit_body_projection
.normal:
%endif
%ifdef GSQ_MMQ
%ifndef SASS_SM120
    ; For 9..15 columns CUDA selects the same two groups of eight as
    ; B=16. Only round a row-independent projection, never the sequence,
    ; the router histogram, the recurrence or the cache update. Activation
    ; slots have CHUNK rows; no padded column contributes to a live one.
    cmp byte [gsq_wide],0
    je .dispatch_real
    cmp qword [batch],2
    jb .dispatch_real
    cmp qword [batch],8
    ja .not_b2_8
    ; Verify against decode, not the prompt-batch MMF/MMQ thresholds.
    cmp byte [mtp_verify_snap],0
    je .prompt_batch
    cmp qword [batch],4
    ja .b2_8_per_tok
    cmp byte [use_imma],0
    je .b2_8_per_tok
    cmp byte [gsq_iq],0
    je .b2_8_per_tok
    mov eax,[rdi+tensor.k]
    test eax,255
    jnz .b2_8_per_tok
    cmp eax,MAX_WIDTH
    ja .b2_8_per_tok
    cmp dword [rdi+tensor.type],8
    je .verify_q8_shape
    test ecx,ecx
    jnz .b2_8_per_tok
    cmp dword [rdi+tensor.type],30
    je .verify_bf16_shape
    cmp dword [rdi+tensor.type],14
    je .verify_batch
    cmp dword [rdi+tensor.type],23
    je .verify_batch
    cmp byte [kq_gemm_off],0
    jne .b2_8_per_tok
    mov eax,[rdi+tensor.type]
    sub eax,12
    cmp eax,1
    ja .b2_8_per_tok
    mov rax,[rdi+tensor.offset]
    add rax,[weights]
    test eax,15
    jnz .b2_8_per_tok
    jmp .verify_batch
.verify_q8_shape:
    cmp qword [rdi+tensor.imma],0
    je .b2_8_per_tok
    test ecx,ecx
    jnz .verify_shared
    cmp eax,256
    je .verify_batch
    test eax,1023
    jnz .b2_8_per_tok
    jmp .verify_batch
.verify_shared:
    cmp ecx,3
    jne .b2_8_per_tok
    cmp eax,512
    jne .b2_8_per_tok
    ; Scaled shared down first rounds its FP32 input just as B=1 does.
    mov ecx,512
    mov r10d,k_gsq_qact
    mov r11d,1
    call gsq_qact.with_mode
    jmp .verify_batch

; symbol, threads, shared bytes, register limits for B=2,3,4.
; Each limit includes the two registers reserved by the native SM86 QMD.
%macro VERIFY_OP 6
    extern %1 %+ _b2,%1 %+ _b3,%1 %+ _b4
    mov edi,%1 %+ _b2
    mov ecx,%4
    mov eax,%1 %+ _b3
    cmp qword [batch],3
    cmove edi,eax
    mov eax,%5
    cmove ecx,eax
    mov eax,%1 %+ _b4
    cmova edi,eax
    mov eax,%6
    cmova ecx,eax
    OP_EX edi,rsi,%2,ecx,%3
    jmp .verify_done
%endmacro
.verify_bf16_shape:
    cmp eax,2048
    jne .b2_8_per_tok
    cmp dword [rdi+tensor.row],4096
    jne .b2_8_per_tok
    push rbx
    mov rbx,rdi
    WEIGHT_VA 0,rbx
    mov [args+8],rsi
    mov [args+16],rdx
    mov esi,[rbx+tensor.n]
    mov [args+24],esi
    mov dword [grid_y],1
    mov dword [grid_z],1
    VERIFY_OP k_gsq_verify_bf16,256,1024,56,64,72
.verify_batch:
    ; All B rows are contiguous. A hit skips the quantizer, so the launch
    ; must explicitly reset both grid dimensions. Invalidate at producers,
    ; not between consumers of the same norm (Q/K/V, shared GU).
    push rbx
    push rdx
    push r8
    mov rbx,rdi
    mov rdi,rsi
    mov ecx,[rbx+tensor.k]
    imul ecx,[batch]
    call emit_decode_quant
    pop r8
    pop rdx
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    cmp dword [rbx+tensor.type],8
    jne .verify_k
    ARG64_AT 0,[rbx+tensor.imma]
    mov [args+0x10],rdx
    mov [args+0x18],esi
    ARG32_AT 0x1c,[rbx+tensor.k]
    ARG32_AT 0x20,[rbx+tensor.row]
    mov [args+0x28],r8
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    cmp dword [rbx+tensor.k],512
    jbe .verify_short
    VERIFY_OP k_gsq_verify_q8,128,2048,64,64,72
.verify_short:
    add esi,3
    shr esi,2
    cmp dword [rbx+tensor.k],256
    jne .verify_sd
    VERIFY_OP k_gsq_verify_hc,128,1024,48,56,64
.verify_sd:
    VERIFY_OP k_gsq_verify_sd,128,1024,56,64,72
.verify_k:
    cmp dword [rbx+tensor.type],23
    jne .verify_k_block
    WEIGHT_VA 0,rbx
    ARG64_AT 8,[imma_q]
    ARG64_AT 0x10,[imma_sc]
    mov [args+0x18],rdx
    ARG64_AT 0x20,[iq_va]
    mov [args+0x28],esi
    ARG32_AT 0x2c,[rbx+tensor.k]
    ARG32_AT 0x30,[rbx+tensor.row]
    mov dword [args+0x34],0
    VERIFY_OP k_gsq_verify_xs,128,2048,96,96,96
.verify_k_block:
    mov [args],rdx
    WEIGHT_VA 8,rbx
    ARG64_AT 0x10,[imma_q]
    ARG64_AT 0x18,[imma_sc]
    mov [args+0x20],esi
    mov eax,[rbx+tensor.k]
    shr eax,8
    mov [args+0x24],eax
    ARG32_AT 0x28,[rbx+tensor.row]
    mov dword [args+0x2c],0
    cmp dword [rbx+tensor.type],14
    jne .verify_k45
    VERIFY_OP k_gsq_verify_q6,128,2048,72,80,80
.verify_k45:
    cmp dword [rbx+tensor.type],13
    jne .verify_k4
    VERIFY_OP k_gsq_verify_q5k,128,2048,88,88,96
.verify_k4:
    VERIFY_OP k_gsq_verify_q4k,128,2048,88,88,96
.verify_done:
    pop rbx
    mov eax,[batch]
    mov [grid_y],eax
    ret
.prompt_batch:
    ; B = 2..8: match llama.cpp MMF (F32 M=256 from B=4; BF16 M>=512 from B=2,
    ; M=32/64 alpha/beta from B=6), mmq_few (Q5K>=3, Q4K/Q6K>=4, Q8>=5, IQ4XS>=6),
    ; and per-token MMVQ/MMVF for the rest.
    cmp dword [rdi+tensor.type],0
    jne .b2_8_not_f32
    test ecx,ecx
    jnz .b2_8_per_tok
    cmp qword [batch],4
    jb .b2_8_per_tok
    cmp dword [rdi+tensor.k],2048
    jne .b2_8_per_tok
    cmp dword [rdi+tensor.n],256
    je .round_b16
    cmp dword [rdi+tensor.n],1
    jne .b2_8_per_tok
    cmp dword [rdi+tensor.row],8192
    jne .b2_8_per_tok
    mov rax,[rdi+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],rsi
    mov [args+0x10],rdx
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov eax,[batch]
    OP_EX k_gsq_srouter2048_cublas,rax,256,32,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret
.b2_8_not_f32:
    cmp dword [rdi+tensor.type],30
    jne .b2_8_not_bf16
    test ecx,ecx
    jnz .b2_8_per_tok
    cmp dword [rdi+tensor.k],2048
    jne .b2_8_per_tok
    cmp dword [rdi+tensor.row],4096
    jne .b2_8_per_tok
    cmp dword [rdi+tensor.n],512
    jae .round_b16
    cmp qword [batch],6
    jb .b2_8_per_tok
    cmp dword [rdi+tensor.n],32
    jae .round_b16
    jmp .b2_8_per_tok
.b2_8_not_bf16:
    cmp byte [use_imma],0
    je .b2_8_per_tok
    cmp byte [kq_gemm_off],0
    jne .b2_8_per_tok
    test dword [rdi+tensor.k],255
    jnz .b2_8_per_tok
    mov eax,[rdi+tensor.type]
    cmp eax,13                      ; Q5_K: mmq_few from B=3 (K>=2048)
    jne .b2_8_not_q5k
    test ecx,ecx
    jnz .b2_8_per_tok
    cmp qword [batch],3
    jb .b2_8_per_tok
    cmp dword [rdi+tensor.k],2048
    jae gsq_stream_q8
    jmp .b2_8_per_tok
.b2_8_not_q5k:
    cmp eax,12                      ; Q4_K: mmq_few from B=4 (K>=2048)
    jne .b2_8_not_q4k
    test ecx,ecx
    jnz .b2_8_per_tok
    cmp qword [batch],4
    jb .b2_8_per_tok
    cmp dword [rdi+tensor.k],2048
    jae gsq_stream_q8
    jmp .b2_8_per_tok
.b2_8_not_q4k:
    cmp eax,14                      ; Q6_K: mmq_few from B=4 (K>=2048)
    jne .b2_8_not_q6k
    test ecx,ecx
    jnz .b2_8_per_tok
    cmp qword [batch],4
    jb .b2_8_per_tok
    cmp dword [rdi+tensor.k],2048
    jae gsq_stream_q8
    jmp .b2_8_per_tok
.b2_8_not_q6k:
    cmp eax,8                       ; Q8_0: mmq_few from B=5 (K>=2048, planar)
    jne .b2_8_not_q8
    cmp qword [rdi+tensor.imma],0
    je .b2_8_per_tok
    cmp qword [batch],5
    jb .b2_8_per_tok
    cmp dword [rdi+tensor.k],2048
    jb .b2_8_per_tok
    cmp ecx,3
    je gsq_stream_q8
    test ecx,ecx
    jz gsq_stream_q8
    jmp .b2_8_per_tok
.b2_8_not_q8:
    cmp eax,23                      ; IQ4_XS: mmq_few from B=6 (K>=2048)
    jne .b2_8_per_tok
    test ecx,ecx
    jnz .b2_8_per_tok
    cmp qword [batch],6
    jb .b2_8_per_tok
    cmp dword [rdi+tensor.k],2048
    jb .b2_8_per_tok
    jmp .xs_check_shape
.b2_8_per_tok:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    mov r14d,ecx
    mov r15,r8
    push qword [batch]
    cmp qword [batch],5
    setae byte [gsq_mmvq_nw2]
    xor ebp,ebp
    mov qword [batch],1
.b2_8_tok_lp:
    mov rdi,rbx
    mov rsi,r12
    mov rdx,r13
    mov ecx,r14d
    mov r8,r15
    xor r9d,r9d
    call emit_fast_gemv
    mov eax,[rbx+tensor.k]
    lea r12,[r12+rax*4]
    mov eax,[rbx+tensor.n]
    lea r13,[r13+rax*4]
    test r15,r15
    jz .b2_8_no_sc
    add r15,4
.b2_8_no_sc:
    inc rbp
    cmp rbp,[rsp]
    jb .b2_8_tok_lp
    mov byte [gsq_mmvq_nw2],0
    pop qword [batch]
    mov qword [decode_q_input],0
    mov qword [imma_input],0
    mov eax,[batch]
    mov [grid_y],eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.not_b2_8:
    cmp qword [batch],16
    jae .dispatch_real
.round_b16:
    push qword [batch]
    mov qword [batch],16
    call .dispatch_real
    pop qword [batch]
    mov eax,[batch]
    mov [grid_y],eax
    ret
.dispatch_real:
%endif
    ; The joint HC projection has already written this exact view.
    cmp rdi,[gsq_hc_ready]
    jne .not_ready
    mov qword [gsq_hc_ready],0
    ret
.not_ready:
    ; The expanded projection must fit the scatter workspace and the
    ; complete tiles must not consume padding from the next activation.
    cmp dword [rdi+tensor.type],23
    jne .not_xs
    cmp byte [gsq_iq],0
    je .not_xs
    cmp byte [use_imma],0
    je .not_xs
    test ecx,ecx
    jnz .not_xs
    cmp byte [gsq_wide],0
    je .xs_check_tile
    cmp qword [batch],16
    jbe .xs_check_tile
    cmp qword [batch],512
    jbe .xs_check_shape
.xs_check_tile:
    test dword [batch],15
    jnz .not_xs
.xs_check_shape:
    test dword [rdi+tensor.k],1023
    jnz .not_xs
    test dword [rdi+tensor.n],15
    jnz .not_xs
    mov eax,[rdi+tensor.k]
    cmp eax,MAX_WIDTH
    ja .not_xs
    shr eax,3
    imul eax,9
    mov r10d,[rdi+tensor.n]
    imul r10,rax
    mov r11,[dim]
    imul r11,[topk]
    imul r11,CHUNK*4
    cmp r10,r11
    ja .not_xs
    jmp gsq_xs_tile
.not_xs:
    cmp dword [rdi+tensor.type],23
    jne .not_xs_q
%ifndef SASS_SM120
    cmp qword [batch],1
    jne .round_x
    cmp byte [gsq_iq],0
    je .round_x
    cmp ecx,1
    ja .round_x
    test dword [rdi+tensor.k],255
    jz .unmodified
%endif
    jmp .round_x
.not_xs_q:
    cmp byte [gsq_wide],0
    je .not_wide_k
    test ecx,ecx
    jnz .not_wide_k
    cmp qword [batch],16
    jbe .not_wide_k
    cmp qword [batch],512
    ja .not_wide_k
    cmp byte [use_imma],0
    je .not_wide_k
    cmp byte [kq_gemm_off],0
    jne .not_wide_k
    mov eax,[rdi+tensor.type]
    sub eax,12
    cmp eax,2
    ja .not_wide_k
    cmp dword [rdi+tensor.k],2048
    je gsq_stream_q8
    cmp dword [rdi+tensor.k],4096
    je gsq_stream_q8
.not_wide_k:
    cmp dword [rdi+tensor.type],8
    jne .unmodified
    cmp qword [rdi+tensor.imma],0
    je .round_x
    cmp qword [batch],16
    jbe .q8_normal
    cmp qword [batch],512
    ja .q8_normal
    cmp byte [gsq_wide],0
    je .q8_normal
    test dword [rdi+tensor.k],255
    jnz .q8_normal
    cmp byte [use_imma],0
    je .q8_normal
    cmp ecx,3
    je gsq_stream_q8
    test ecx,ecx
    jz gsq_stream_q8
.q8_normal:
    ; Short Q8 shared down consumes the same planar Q8 input as GU.
    cmp ecx,3
    jne .not_shared512
    cmp qword [batch],16
    jne .round_x
    cmp dword [rdi+tensor.k],512
    jne .round_x
    cmp dword [rdi+tensor.n],2048
    jne .round_x
    cmp byte [use_imma],0
    jne .unmodified
.not_shared512:
%ifdef GSQ_MMQ
    cmp qword [batch],1
    jne .not_short_decode
    cmp dword [rdi+tensor.k],512
    jbe .unmodified
.not_short_decode:
%endif
    test ecx,2
    jnz .round_x
    cmp qword [batch],16
    jb .small
    test dword [rdi+tensor.n],63
    jz .unmodified
    jmp .round_x
.small:
    test dword [rdi+tensor.k],1023
    jz .unmodified
.round_x:
    push rcx
    mov ecx,[rdi+tensor.k]
    call gsq_qact
    pop rcx
.unmodified:
%endif
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi                     ; tensor
    mov r12,rsi                     ; x_va
    mov r13,rdx                     ; y_va
    mov r14d,ecx                    ; flags
    mov r15,r8                      ; scale_va
    mov eax,[rbx+tensor.type]
    mov ecx,[rbx+tensor.k]
    ; Verify must use decode arithmetic even when both tokens share a launch.
    cmp byte [mtp_verify_snap],0
    je .dispatch
    cmp qword [batch],1
    je .dispatch
%ifdef SASS_SM120
    call try_pair_gemv
    jc .done
    cmp eax,14
    jne .verify_q8
    cmp byte [use_imma],0
    je .dispatch
    test ecx,255
    jz .per_token
    jmp .dispatch
.verify_q8:
    cmp eax,8
    jne .dispatch
    cmp qword [rbx+tensor.imma],0
    je .dispatch
    test ecx,1023
    jnz .dispatch
%else
    extern k_gemv_q8_dp4a_pair, k_matvec_q6_k_pair
    cmp eax,12
    je .verify_gguf
    cmp eax,13
    je .verify_gguf
    cmp eax,14
    je .verify_q6
    cmp eax,8
    jne .dispatch
    test r9d,r9d                    ; preserve the caller's four-warp selection
    jnz .dispatch
    cmp qword [rbx+tensor.imma],0
    je .dispatch
    test ecx,1023
    jnz .dispatch
    jmp .verify_pair
.verify_gguf:
    cmp qword [batch],2
    je .dispatch                    ; kq_mv_gguf checks the decode layout
    jmp .per_token
.verify_q6:
    cmp byte [use_imma],0
    je .dispatch
    test ecx,255
    jnz .dispatch
.verify_pair:
    cmp qword [batch],2
    jne .per_token
    test r14d,r14d
    jnz .per_token
    mov rdi,r12
    add ecx,ecx
    call emit_decode_quant
    mov edi,k_matvec_q6_k_pair
    WEIGHT_VA 0x00,rbx
    cmp dword [rbx+tensor.type],14
    je .pair_args
    mov edi,k_gemv_q8_dp4a_pair
    ARG64_AT 0x00,[rbx+tensor.imma]
.pair_args:
    mov [args+0x08],r13
    ARG64_AT 0x10,[imma_q]
    ARG32_AT 0x18,[rbx+tensor.n]
    ARG32_AT 0x1c,[rbx+tensor.k]
    ARG32_AT 0x20,[rbx+tensor.row]
    ARG64_AT 0x28,[imma_sc]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX edi,rsi,128,64,1024
    jmp .done
%endif
.per_token:
    push qword [batch]
    push rbp
    xor ebp,ebp
    mov qword [batch],1
%ifndef SASS_SM120
    ; A cached Q8_1 input skips the quantizer that normally sets the Q6_K grid.
    mov dword [grid_y],1
    mov dword [grid_z],1
%endif
.per_token_next:
    mov rdi,rbx
    mov rsi,r12
    mov rdx,r13
    mov ecx,r14d
    mov r8,r15
    xor r9d,r9d
    call emit_fast_gemv
    mov eax,[rbx+tensor.k]
    lea r12,[r12+rax*4]
    mov eax,[rbx+tensor.n]
    lea r13,[r13+rax*4]
    test r15,r15
    jz .per_token_unscaled
    add r15,4
.per_token_unscaled:
    inc rbp
    cmp rbp,[rsp+8]
    jb .per_token_next
    pop rbp
    pop qword [batch]
    jmp .done
.dispatch:
    cmp eax,8
    je .try_q8
    cmp eax,12
    je .try_q4k
    cmp eax,13
    je .try_q5k
    cmp eax,14
    je .try_q6k
%ifdef GSQ_MMQ
%ifndef SASS_SM120
    cmp eax,23
    je .try_iq4xs
%endif
%endif
    test r14d,r14d
    jnz .fallback                   ; F32/F16/Q5K with add_res -> fallback
    cmp eax,0
    je .try_f32
    cmp eax,30
    je .try_bf16
    jmp .fallback

%ifdef GSQ_MMQ
%ifndef SASS_SM120
.try_iq4xs:
    cmp qword [batch],1
    jne .fallback
    cmp byte [gsq_iq],0
    je .fallback
    cmp r14d,1
    ja .fallback
    test ecx,255
    jnz .fallback
    mov rdi,r12
    mov ecx,[rbx+tensor.k]
    call emit_decode_quant
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax             ; w_va
    ARG64_AT 0x08,[imma_q]
    ARG64_AT 0x10,[imma_sc]
    mov [args+0x18],r13             ; y_va
    ARG64_AT 0x20,[iq_va]
    ARG32_AT 0x28,[rbx+tensor.n]
    ARG32_AT 0x2c,[rbx+tensor.k]
    ARG32_AT 0x30,[rbx+tensor.row]
    mov eax,r14d
    cmp byte [gsq_mmvq_nw2],0
    je .iq4xs_f_ok
    or eax,4                        ; bit2: nwarps=2 (mmvq.cu ncols=5..8)
.iq4xs_f_ok:
    mov [args+0x34],eax             ; flags (bit0=add_res, bit2=nwarps2)
    mov esi,[rbx+tensor.n]
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_gemv_iq4xs_mmvq,rsi,128,48,1024
    jmp .done
%endif
%endif

.try_q8:
%ifdef Q4_BATCH_WIDE
    ; Raw HC/gate slices must keep solo arithmetic even at B=16.
    cmp byte [body_baking],0
    jne .try_q8_gemv
%endif
%ifdef GSQ_MMQ
    cmp byte [gsq_iq],0
    je .normal_q8
    cmp r14d,3
    jne .check_scaled
    cmp qword [batch],16
    jne .try_q8_gemv
    cmp ecx,512
    jne .try_q8_gemv
    cmp dword [rbx+tensor.n],2048
    jne .try_q8_gemv
    cmp qword [rbx+tensor.imma],0
    je .try_q8_gemv
    cmp byte [use_imma],0
    jne .imma_prep
.check_scaled:
    test r14d,2
    jnz .try_q8_gemv
.normal_q8:
%endif
    ; Use 4-step 8B-aligned LDG.E.64 HMMA.16816.F32.F16 when batch >= 16, M % 64 == 0, K % 128 == 0, W_va % 8 == 0!
    cmp qword [batch],16
    jb .try_q8_gemv
    mov eax,[rbx+tensor.n]
%ifdef SASS_SM120
    ; P20 stacked views (pair_tensor) exist only as planar IMMA weights.
    cmp byte [p20_force],0
    jne .imma_prep
    ; Route M % 16 == 0 (e.g. ssm_alpha/beta M=32) directly to IMMA 16x16_sk4!
    ; Only that tile covers rows past the last multiple of 64, so M > 512 stays on the GEMV.
    test eax,63
    jz .try_q8_m64
    test eax,15
    jnz .try_q8_gemv
    cmp eax,512
    ja .try_q8_gemv
    cmp byte [use_imma],0
    je .try_q8_gemv
    cmp qword [rbx+tensor.imma],0
    je .try_q8_gemv
    test r14d,2
    jnz .try_q8_gemv
    test ecx,255
    jnz .try_q8_gemv
    cmp ecx,MAX_WIDTH
    ja .try_q8_gemv
    jmp .imma_prep
.try_q8_m64:
%else
    test eax,63
    jnz .try_q8_gemv
%endif
    test ecx,127
    jnz .try_q8_gemv
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,7
    jnz .try_q8_gemv
%ifdef GSQ_MMQ
    cmp byte [gsq_iq],0
    jne .check_imma
%endif
    cmp qword [batch],64
    jb .hmma
.check_imma:
    cmp byte [use_imma],0
    je .hmma
    cmp qword [rbx+tensor.imma],0
    je .hmma
    test r14d,2                     ; scaled residual uses the HMMA epilogue
%ifdef SASS_SM120
%ifndef NO_IMMA_SK
    jz .q8_imma_flags_ok
    call imma_sk_ok                 ; or the split-K IMMA reduce (shared_down)
    test eax,eax
    jz .hmma
.q8_imma_flags_ok:
%else
    jnz .hmma
%endif
%else
    jnz .hmma
%endif
    test ecx,255
    jnz .hmma
    cmp ecx,MAX_WIDTH
    ja .hmma
.imma_prep:
    cmp r12,[imma_input]
    je .quantized
    mov [imma_input],r12
    mov qword [kq_ss_input],0
%ifdef GSQ_MMQ
    cmp byte [gsq_iq],0
    je .full_quant
    test dword [batch],15
    jnz .full_quant
    cmp qword [batch],64
    jae .full_quant
    mov [args],r12
    ARG64_AT 0x08,[imma_q]
    ARG64_AT 0x10,[imma_sc]
    mov esi,[batch]
    imul esi,ecx
    shr esi,8
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_gsq_dense,rsi,32,32,1024
    jmp .quantized
.full_quant:
%endif
    ; The shared quantizer and GEMMs read B at state + 16.
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    mov [args+0x10],r12
    mov rax,[state_va]
    sub rax,8
    mov [args+0x18],rax
    mov [args+0x20],ecx
    mov esi,[batch]
    add esi,127
    and esi,-128
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_quant_q8_batch,rsi,256,32,1024
.quantized:
    mov [args+0x00],r13
    mov rax,[rbx+tensor.imma]
    mov [args+0x08],rax
    ARG64_AT 0x10,[imma_q]
    ARG64_AT 0x18,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x20],rax
    mov eax,[rbx+tensor.n]
    mov [args+0x28],eax
    shr eax,6
    mov [grid_y],eax
    ARG32_AT 0x2c,[rbx+tensor.k]
    ARG32_AT 0x30,[rbx+tensor.row]
    mov [args+0x34],r14d
    mov esi,[batch]
    add esi,127
    shr esi,7
    mov eax,[grid_y]
    imul eax,esi
    mov edi,k_gemm_imma_64x128_q8_0
    mov dword [k_block_x],256
%ifdef SASS_SM120
    mov dword [k_regs],120          ; max R117 -> 120+2=122 <= 128 (2 CTAs/SM)
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x7800
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],8192
%ifdef GSQ_MMQ
    cmp byte [gsq_iq],0
    je .wide
    cmp qword [batch],64
    jae .wide
    mov eax,[rbx+tensor.n]
    cmp r14d,3
    jne .not_shared
    extern k_gsq_shared512,k_gsq_shared_add
    ARG 0,[s_moe_out]
    mov dword [grid_y],2
    OP_EX k_gsq_shared512,128,32,104,1024
    mov dword [grid_y],1
    ARG 0,[s_moe_out]
    mov [args+8],r13
    mov [args+16],r15
    OP_EX k_gsq_shared_add,256,128,32,1024
    jmp .done
.not_shared:
    cmp eax,8192
    jne .hc_down
    cmp dword [rbx+tensor.k],256
    jne .imma_sk4
    cmp qword [batch],16
    jne .imma_sk4
    test r14d,r14d
    jnz .imma_sk4
    extern k_gsq_hc_up
    mov dword [grid_y],1
    OP_EX k_gsq_hc_up,512,32,104,1024
    jmp .done
.hc_down:
    ; A 16x256 output has only sixteen CTAs for 82 SMs without
    ; inter-CTA partitioning. Scratch is idle until the next projection.
    cmp eax,256
    jne .imma_sk4
    cmp qword [batch],16
    jne .imma_sk4
    cmp dword [rbx+tensor.k],8192
    jne .imma_sk4
    test r14d,r14d
    jnz .imma_sk4
    extern k_gsq_hc_partial,k_gsq_hc_reduce
    cmp r13,[s_hc_lo]
    jne .hc_split
    mov rdx,[gsq_hc_view]
    test rdx,rdx
    jz .hc_split
    cmp dword [rdx+tensor.type],8
    jne .hc_split
    cmp dword [rdx+tensor.n],4
    jne .hc_split
    cmp dword [rdx+tensor.k],8192
    jne .hc_split
    mov rcx,[rbx+tensor.imma]
    add rcx,256*8704
    cmp rcx,[rdx+tensor.imma]
    jne .hc_split
    mov [gsq_hc_ready],rdx
    ARG 0,[s_moe_out]
    mov dword [grid_y],4
    OP_EX k_gsq_hc_joint,17,32,104,1024
    mov dword [grid_y],1
    ARG 0,[s_moe_out]
    mov [args+8],r13
    ARG 2,[s_hc_inj]
    OP_EX k_gsq_hc_join,33,128,48,1024
    jmp .done
.hc_split:
    ARG 0,[s_moe_out]
    mov dword [grid_y],1
    mov dword [grid_z],16
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],0x2400
    mov edi,k_gsq_hc_partial
    mov esi,16
    call launch_ex
    mov dword [grid_z],1
    ARG 0,[s_moe_out]
    mov [args+8],r13
    OP_EX k_gsq_hc_reduce,32,128,32,1024
    jmp .done
.wide:
%endif
%ifdef SASS_SM120
    ; M % 64 != 0 (M <= 512: ssm_alpha/beta) needs the 16x16 tile. Small batches
    ; (B <= 192, M <= 1024) keep the 16x16 in-CTA split-K tile. Larger GEMMs split K
    ; in two on the 64x128 tile when the doubled grid fits one wave (shared_gate/up
    ; and K/V at M = 512, ssm_out and O at M = 2048, shared_down), else take the
    ; 64x128 tile at >= 40 tiles or the 64x64 tile. The 16x16 tile's atomics made
    ; M = 512 at B = 512 its slowest shape. -DNO_SMALL_IMMA restores M <= 512 -> 16x16,
    ; -DNO_IMMA_SK drops the split.
    mov edx,eax                     ; 64x128 tiles
    mov eax,[rbx+tensor.n]
    cmp byte [p20_force],1
    je .imma_sk4
    test eax,63
    jnz .imma_sk4
%ifndef NO_IMMA_SK
    test r14d,2
    jnz .imma_sk2                   ; mul_sigmoid: only the split-K reduce applies it
%endif
%ifdef NO_SMALL_IMMA
    cmp eax,512
    jbe .imma_sk4
%endif
    cmp qword [batch],192
    ja .imma_large
    cmp eax,1024
    jbe .imma_sk4
.imma_large:
%ifndef NO_IMMA_SK
    call imma_sk_ok
    test eax,eax
%ifndef NO_P20_IMMA_64X64
    ; P20: where K would split in two (M <= 2048), the 64x64 tile launches as many
    ; CTAs over the whole K, with no sk_part round trip or arrival atomics. Only
    ; mul_sigmoid (shared down, above) still needs the split-K reduce.
    jnz .imma64
%else
    jnz .imma_sk2
%endif
%endif
    cmp edx,40
    jae .imma_launch
    jmp .imma64
%else
    cmp eax,40
    jae .imma_launch
    cmp qword [batch],192
    ja .imma64
    mov eax,[rbx+tensor.n]
    cmp eax,1024
    ja .imma64
%endif
.imma_sk4:
    mov edi,k_gemm_imma_16x16_sk4_q8_0
    mov esi,eax
    shr esi,4
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],0x2400
    jmp .imma_launch
.imma64:
    mov edi,k_gemm_imma_q8_0
    mov esi,[batch]
    add esi,63
    shr esi,6
    mov dword [k_regs],80
    mov dword [k_shmem],0x4800
%ifdef SASS_SM120
%ifndef NO_IMMA_SK
    jmp .imma_launch
.imma_sk2:
    ; k_gemm_imma_64x128_sk_q8_0: grid depth 2, each z takes half of K. The
    ; 64x128 launch fields above (256 threads, 120 regs, 0x7800 shared) apply.
    mov edi,k_gemm_imma_64x128_sk_q8_0
    mov esi,[batch]
    add esi,127
    shr esi,7
    mov eax,[rbx+tensor.k]
    shr eax,7
    mov [args+0x38],eax             ; BK=64 steps per split
    mov dword [args+0x3c],1         ; splits - 1
    ARG64_AT 0x40,[sk_part]
    ARG64_AT 0x48,[sk_ctr]
    mov [args+0x50],r15             ; scale_va (flags bit 1)
    mov dword [grid_z],2
%ifndef NO_P22_SHARED_NOSK
    ; P22: mul_sigmoid (shared down) on one CTA per tile, epilogue applies the scale.
    test r14d,2
    jz .imma_sk_n
    mov edi,k_gemm_imma_64x128_sig_q8_0
    shl dword [args+0x38],1         ; every BK=64 step in the one split
    mov dword [args+0x3c],0
    mov dword [grid_z],1
    jmp .imma_sk_go
.imma_sk_n:
%ifdef P22_SHARED_GU_SK4
    cmp byte [p20_force],2          ; the stacked shared Gate | Up (M = 2 S <= 1024)
    jne .imma_sk_gu_no
    cmp dword [rbx+tensor.n],1024
    ja .imma_sk_gu_no
    test dword [rbx+tensor.k],511
    jnz .imma_sk_gu_no
    jmp .imma_sk_four
.imma_sk_gu_no:
%endif
%ifdef P22_SSM_SK4
    cmp dword [rbx+tensor.n],2048   ; ssm_out, attn_output (P = 4 x 512 x 2048 f32)
    jne .imma_sk_go
    test dword [rbx+tensor.k],511
    jnz .imma_sk_go
    jmp .imma_sk_four
%endif
    jmp .imma_sk_go
.imma_sk_four:
    shr dword [args+0x38],1         ; BK=64 steps per split
    mov dword [args+0x3c],3
    mov dword [grid_z],4
.imma_sk_go:
%endif
    call launch_ex
    mov dword [grid_z],1
    jmp .done
%endif
%endif
.imma_launch:
    call launch_ex
    jmp .done
.hmma:
    mov eax,[rbx+tensor.n]
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags (bit0=add_res, bit1=mul_sigmoid)
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d                ; ceil(B / 64)
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],126          ; +2=128 -> 4 CTAs/SM
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17       ; 64 KB SMEM -> 4 CTAs/SM!
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6                       ; M / 64
    mov edi,k_gemm_q8_0_hmma_sm86
    call launch_ex
    jmp .done

.try_q8_gemv:
    test ecx,255
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax             ; M
    mov [args+0x1c],ecx             ; K
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax             ; row_stride
    mov [args+0x24],r14d            ; flags
    mov [args+0x28],r15             ; scale_va
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    test r9d,r9d
    jz .q8_1w
    cmp ecx,1024
    jb .q8_1w
    mov esi,[rbx+tensor.n]
    OP_EX k_gemv_q8_4w,rsi,128,48,1024
    jmp .done
.q8_1w:
    cmp qword [rbx+tensor.imma],0
    jne .q8_has_imma
    mov edi,k_gemv_q8_1w
    jmp .q8_layout
.q8_has_imma:
    ARG64_AT 0x00,[rbx+tensor.imma]
    mov edi,k_gemv_q8_planar
    cmp qword [batch],1
    jne .q8_layout
%ifdef GSQ_MMQ
    cmp ecx,512
    jbe .q8_quant
%endif
    test ecx,1023
    jnz .q8_layout
.q8_quant:
    ; Preserve the matrix arguments while the quantizer uses the common cbuf.
    mov rsi,args
    sub rsp,48
    mov rdi,rsp
    mov ecx,6
    rep movsq
    mov rdi,r12
    mov ecx,[rbx+tensor.k]
    call emit_decode_quant
    mov rsi,rsp
    mov rdi,args
    mov ecx,6
    rep movsq
    add rsp,48
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
%ifdef GSQ_MMQ
%ifndef SASS_SM120
    cmp dword [rbx+tensor.k],512
    ja .q8_mmvq_4w
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q8_mmvq_small,rsi,128,32,1024
    jmp .done
.q8_mmvq_4w:
    mov esi,[rbx+tensor.n]
    OP_EX k_gemv_q8_mmvq,rsi,128,32,1024
    jmp .done
%endif
%endif
    mov edi,k_gemv_q8_dp4a
%ifdef SASS_SM120
%ifndef NO_D4_Q8_L1_P2
    ; D4 Cut 4: K == 2048: both trips' W in one burst, X a plain per-lane LDG (L1).
    ; K == 4096: two rows per 64-thread CTA, two-stage W, y prefetched.
    cmp dword [rbx+tensor.k],2048
    jne .q8_not_k2048_l1
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q8_dp4a_k2048_l1,rsi,128,56,1024
    jmp .done
.q8_not_k2048_l1:
    cmp dword [rbx+tensor.k],4096
    jne .q8_not_k4096_l1
    mov esi,[rbx+tensor.n]
%ifndef NO_D7_K4096_OCC
    ; D7 Cut 3a: l1w2 (two warps per row, 24 warps per SM) with D6's 256-bit W loads and
    ; L2 policies (M even).
    test esi,1
    jnz .q8_k4096_l1_1w
    shr esi,1
    OP_EX k_gemv_q8_dp4a_k4096_2w_l2,rsi,128,46,1024
    jmp .done
%endif
%ifndef NO_D5_K4096_4W
    ; D5 Cut 6a: two warps per row (trips 0-1 / 2-3), 2 rows per 128-thread CTA (M even).
    test esi,1
    jnz .q8_k4096_l1_1w
    shr esi,1
    OP_EX k_gemv_q8_dp4a_k4096_l1w2,rsi,128,46,1024
    jmp .done
%endif
.q8_k4096_l1_1w:
    add esi,1
    shr esi,1
    OP_EX k_gemv_q8_dp4a_k4096_l1,rsi,64,56,1024
    jmp .done
.q8_not_k4096_l1:
%endif
%ifndef NO_D3_Q8_K2048
    ; D3 Cut 2: K == 2048: both trips' W in one burst, X staged once per CTA in SMEM.
    cmp dword [rbx+tensor.k],2048
    jne .q8_not_k2048
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q8_dp4a_k2048,rsi,128,56,0xc00
    jmp .done
.q8_not_k2048:
%endif
%ifndef NO_D3_Q8_K4096_4W
    ; D3 Cut 3: K == 4096: one row per CTA, the four trips split over 2 (or 4) warps.
    cmp dword [rbx+tensor.k],4096
    jne .q8_layout
    mov esi,[rbx+tensor.n]
%ifdef D3_K4096_4W
    OP_EX k_gemv_q8_dp4a_k4096_4w,rsi,128,52,1024
%else
    OP_EX k_gemv_q8_dp4a_k4096_2w,rsi,64,68,1024
%endif
    jmp .done
%endif
%ifndef NO_D2_Q8_PF
    ; D2 Cut 1: K == 4096 (ssm_out, attn_output): all four trips' loads in one burst.
    cmp dword [rbx+tensor.k],4096
    jne .q8_layout
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q8_dp4a_k4096,rsi,128,118,1024
    jmp .done
%endif
%endif
.q8_layout:
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
%ifdef SASS_SM120
    OP_EX edi,rsi,128,50,1024
%else
    OP_EX edi,rsi,128,64,1024
%endif
    jmp .done

.try_q4k:
%ifndef SASS_SM120
    call kq_pack_gemm               ; the pack's batched GEMM on the GGUF blocks
    test eax,eax
    jnz .done
    call kq_mv_gguf                 ; decode or two-token verify on the GGUF blocks
    test eax,eax
    jnz .done
%endif
    cmp qword [batch],16
    jb .try_q4k_gemv
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_q4k_gemv
    test ecx,255
    jnz .try_q4k_gemv
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,15
    jnz .try_q4k_gemv
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],122          ; max R119 -> 122+2=124 <= 128 (4 CTAs/SM)
%else
    mov dword [k_regs],128          ; max R119 -> 128 regs/thread (4 CTAs/SM on SM86/SM89)
%endif
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_q4k_hmma_sm86
%ifdef SASS_SM120
    cmp qword [batch],512
    ja .q4k_hmma_go
    cmp eax,2048
    ja .q4k_hmma_go
    test ecx,511
    jnz .q4k_hmma_go
    mov edx,ecx
    shr edx,1
    mov [args+0x38],edx
    mov dword [args+0x3c],1
    ARG64_AT 0x40,[sk_part]
    ARG64_AT 0x48,[sk_ctr]
    mov dword [grid_z],2
    mov edi,k_gemm_q4k_hmma_sk
.q4k_hmma_go:
%endif
    call launch_ex
    jmp .done
.try_q4k_gemv:
    test r14d,2
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov [args+0x24],r14d
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q4k_1w,rsi,128,48,1024
    jmp .done

.try_q5k:
%ifndef SASS_SM120
    call kq_pack_gemm               ; the pack's batched GEMM on the GGUF blocks
    test eax,eax
    jnz .done
    call kq_mv_gguf
    test eax,eax
    jnz .done
%endif
    cmp qword [batch],16
    jb .try_q5k_gemv
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_q5k_gemv
    test ecx,255
    jnz .try_q5k_gemv
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,15
    jnz .try_q5k_gemv
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],126
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_q5k_hmma_sm86
%ifdef SASS_SM120
    cmp qword [batch],512
    ja .q5k_hmma_go
    cmp eax,2048
    ja .q5k_hmma_go
    test ecx,511
    jnz .q5k_hmma_go
    mov edx,ecx
    shr edx,1
    mov [args+0x38],edx
    mov dword [args+0x3c],1
    ARG64_AT 0x40,[sk_part]
    ARG64_AT 0x48,[sk_ctr]
    mov dword [grid_z],2
    mov edi,k_gemm_q5k_hmma_sk
.q5k_hmma_go:
%endif
    call launch_ex
    jmp .done
.try_q5k_gemv:
    test r14d,2
    jnz .fallback
    test ecx,255
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov [args+0x24],r14d
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    mov dword [grid_z],1
    cmp dword [rbx+tensor.n],256
    jb .q5_1w
    cmp byte [mtp_verify_snap],0    ; same kernel as single-token decode
    jne .q5_1w
    mov edi,k_gemv_q5k_b4
    cmp qword [batch],4
    je .q5_bn_go
    mov edi,k_gemv_q5k_b2
    cmp qword [batch],2
    jne .q5_1w
.q5_bn_go:
    mov dword [grid_y],1
    OP_EX edi,rsi,128,64,1024
    jmp .done
.q5_1w:
    mov eax,[batch]
    mov [grid_y],eax
    OP_EX k_gemv_q5k_1w,rsi,128,64,1024
    jmp .done

.try_q6k:
%ifndef SASS_SM120
    call kq_pack_gemm
    test eax,eax
    jnz .done
%endif
    cmp qword [batch],16
    jb .try_q6k_dec
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_q6k_dec
    test ecx,255
    jnz .try_q6k_dec
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,1
    jnz .try_q6k_dec
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],126
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_q6k_hmma_sm86
%ifdef SASS_SM120
    cmp qword [batch],512
    ja .q6k_hmma_go
    cmp eax,2048
    ja .q6k_hmma_go
    test ecx,511
    jnz .q6k_hmma_go
    mov edx,ecx
    shr edx,1
    mov [args+0x38],edx
    mov dword [args+0x3c],1
    ARG64_AT 0x40,[sk_part]
    ARG64_AT 0x48,[sk_ctr]
    mov dword [grid_z],2
    mov edi,k_gemm_q6k_hmma_sk
.q6k_hmma_go:
%endif
    call launch_ex
    jmp .done
.try_q6k_dec:
    cmp byte [use_imma],0
    je .q6_f32
    cmp qword [batch],1
    jne .q6_f32
    test ecx,255
    jnz .q6_f32
    test r14d,2
    jnz .fallback
    mov rdi,r12
    call emit_decode_quant
%ifdef GSQ_MMQ
%ifndef SASS_SM120
    mov [args+0x00],r13
    WEIGHT_VA 0x08,rbx
    ARG64_AT 0x10,[imma_q]
    ARG64_AT 0x18,[imma_sc]
    mov esi,[rbx+tensor.n]
    mov [args+0x20],esi
    mov eax,[rbx+tensor.k]
    shr eax,8
    mov [args+0x24],eax
    ARG32_AT 0x28,[rbx+tensor.row]
    mov eax,r14d
    and eax,1
    mov [args+0x2c],eax
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_mv_q6k_mmvq,rsi,128,48,1024
    mov eax,[batch]
    mov [grid_y],eax
    jmp .done
%endif
%endif
    mov [args],r13
    WEIGHT_VA 0x08,rbx
    ARG64_AT 0x10,[imma_q]
    ARG32_AT 0x18,[rbx+tensor.n]
    ARG32_AT 0x1c,[rbx+tensor.k]
    ARG32_AT 0x20,[rbx+tensor.row]
    mov [args+0x24],r14d
    ARG64_AT 0x28,[imma_sc]
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_matvec_q6_k_q8_1,rsi,128,48,1024
    jmp .done
.q6_f32:
    test r14d,2
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov [args+0x24],r14d
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    mov dword [grid_z],1
    cmp dword [rbx+tensor.n],256
    jb .q6_1w
    cmp byte [mtp_verify_snap],0    ; same kernel as single-token decode
    jne .q6_1w
    mov edi,k_gemv_q6k_b4
    cmp qword [batch],4
    je .q6_bn_go
    mov edi,k_gemv_q6k_b2
    cmp qword [batch],2
    jne .q6_1w
.q6_bn_go:
    mov dword [grid_y],1
    OP_EX edi,rsi,128,64,1024
    jmp .done
.q6_1w:
    mov eax,[batch]
    mov [grid_y],eax
    OP_EX k_gemv_q6k_1w,rsi,128,48,1024
    jmp .done

.try_f32:
%ifdef GSQ_MMQ
    cmp byte [gsq_iq],0
    je .normal_f32
    cmp ecx,2048
    jne .try_f32_gemv
    cmp dword [rbx+tensor.row],8192
    jne .try_f32_gemv
    test r14d,r14d
    jnz .try_f32_gemv
    cmp dword [rbx+tensor.n],1
    je .try_f32_mmvf
    cmp dword [rbx+tensor.n],256
    jne .try_f32_srouter_skip
    cmp qword [batch],8
    ja .try_f32_srouter_skip
.try_f32_mmvf:
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov esi,[rbx+tensor.n]
    mov [args+0x18],esi
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    OP_EX k_gsq_srouter2048,rsi,256,32,1024
    jmp .done
.try_f32_srouter_skip:
    cmp dword [rbx+tensor.n],256
    jne .try_f32_gemv
    cmp byte [gsq_wide],0
    je .short_tf32
    cmp qword [batch],512
    ja .try_f32_gemv
    cmp qword [batch],16
    ja .stream_float
.short_tf32:
    cmp qword [batch],16
    jne .try_f32_gemv
    extern k_gsq_tf32_tile
    mov edi,k_gsq_tf32_tile
    jmp .gsq_mmf
.normal_f32:
%endif
    ; Use Tensor Core HMMA.16816.F32.F16 when batch >= 16, M % 64 == 0, K % 32 == 0!
    cmp qword [batch],16
    jb .try_f32_gemv
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_f32_gemv
    test ecx,31
    jnz .try_f32_gemv
    mov [args+0x00],r13             ; Y_va
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],126
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_f32_hmma_sm86
%ifdef SASS_SM120
    cmp qword [batch],512
    ja .f32_hmma_go
    cmp eax,512
    ja .f32_sk2
    test ecx,255
    jnz .f32_sk2
    mov edx,ecx
    shr edx,3
    mov [args+0x38],edx
    mov dword [args+0x3c],7
    ARG64_AT 0x40,[sk_part]
    ARG64_AT 0x48,[sk_ctr]
    mov dword [grid_z],8
    mov edi,k_gemm_f32_hmma_sk
%ifndef NO_P20_ROUTER_F16
    P20_F16W
%ifndef NO_P21_ROUTER_F16X
%ifdef P21_ROUTER_SK4
    ; opt-in: split K in 4 for the FP16X router (128 CTAs at M = 256, B = 512)
    cmp edi,k_gemm_f16wx_hmma_sk
    jne .f32_hmma_go
    shl dword [args+0x38],1
    mov dword [args+0x3c],3
    mov dword [grid_z],4
%endif
%endif
%endif
    jmp .f32_hmma_go
.f32_sk2:
    cmp eax,2048
    ja .f32_hmma_go
    test ecx,63
    jnz .f32_hmma_go
    mov edx,ecx
    shr edx,1
    mov [args+0x38],edx
    mov dword [args+0x3c],1
    ARG64_AT 0x40,[sk_part]
    ARG64_AT 0x48,[sk_ctr]
    mov dword [grid_z],2
    mov edi,k_gemm_f32_hmma_sk
%ifndef NO_P20_ROUTER_F16
    P20_F16W
%endif
.f32_hmma_go:
%endif
    call launch_ex
    jmp .done

.try_f32_gemv:
    test ecx,31
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    OP_EX k_gemv_f32_4w,rsi,128,48,1024
    jmp .done

.try_bf16:
%ifdef GSQ_MMQ
    cmp byte [gsq_iq],0
    je .bf16_orig
    ; Single-column CUDA MMVF consumes float2 activations. Only the
    ; batched BF16 GEMM first rounds its RHS to BF16.
    cmp qword [batch],1
    jne .bf16_batch
    test r14d,r14d
    jnz .fallback
    mov eax,[rbx+tensor.k]
    lea edx,[eax+eax]
    cmp edx,[rbx+tensor.row]
    jne .fallback
    cmp eax,2048
    jne .bf16_mmvf_gen
    extern k_mv_bf16_mmvf
    WEIGHT_VA 0x00,rbx
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    OP_EX k_mv_bf16_mmvf,rsi,256,40,1024
    jmp .done
.bf16_mmvf_gen:
    cmp eax,128
    jb .fallback
    cmp eax,512
    ja .bf16_mmvf_wide
    test eax,63
    jnz .fallback
    mov ecx,1                       ; niter = 1
    mov r8d,eax
    shr r8d,6                       ; nwarps = K / 64 (2..8)
    jmp .bf16_mmvf_go
.bf16_mmvf_wide:
    test eax,511
    jnz .fallback
    mov ecx,eax
    shr ecx,9                       ; niter = K / 512
    mov r8d,8                       ; nwarps = 8
.bf16_mmvf_go:
    extern k_mv_bf16_mmvf_k
    WEIGHT_VA 0x00,rbx
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov [args+0x18],edx             ; row_bytes = K * 2
    mov [args+0x1c],ecx             ; niter
    mov [args+0x20],r8d             ; nwarps
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    shl r8d,5                       ; block_x = nwarps * 32
    mov [k_block_x],r8d
    mov dword [k_regs],40
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_mv_bf16_mmvf_k
    call launch_ex
    jmp .done
.bf16_batch:
    mov rsi,r12
    mov r10d,k_gsq_bf16
    call gsq_qact.with_kernel
    mov r12,rsi
    cmp byte [gsq_wide],0
    je .small_bf16
    cmp qword [batch],16
    jbe .small_bf16
    cmp qword [batch],512
    ja .fallback
    cmp dword [rbx+tensor.k],2048
    jne .fallback
    test dword [rbx+tensor.n],15
    jnz .fallback
.stream_float:
    call gsq_stream_float
    jmp .done
.small_bf16:
    cmp qword [batch],16
    jne .fallback
    cmp dword [rbx+tensor.k],2048
    jne .fallback
    cmp dword [rbx+tensor.row],4096
    jne .fallback
    test dword [rbx+tensor.n],15
    jnz .fallback
    extern k_gsq_bf16_tile
    mov edi,k_gsq_bf16_tile
.gsq_mmf:
    WEIGHT_VA 0,rbx
    mov [args+8],r12
    mov [args+16],r13
    ARG32_AT 24,[rbx+tensor.n]
    mov esi,[rbx+tensor.n]
    shr esi,4
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov dword [k_block_x],256
    mov dword [k_regs],96
    mov dword [k_shmem],8192
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    call launch_ex
    jmp .done
.bf16_orig:
%endif
    cmp qword [batch],2
    jb .fallback
    cmp byte [mtp_verify_snap],0    ; same kernel as single-token decode
    jne .fallback
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .fallback
    test ecx,31
    jnz .fallback
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,15
    jnz .fallback
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_bf16_hmma_sm86
    call launch_ex
    jmp .done

.fallback:
    ; Legacy 32-thread fallback (handles F16/F32 with flags cleanly)
    mov r10,r13
    test r14d,r14d
    jz .fb_run
    mov r10,[sdn]                   ; temp output before scale/add
.fb_run:
    push r10
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    GEMV rbx,r12,r10
    pop r10
    test r14d,2
    jz .fb_add
    mov eax,[rbx+tensor.n]
    mov [temp],rax
    push r10
    VECTOR k_shared_gate,r10,r15,r10,[temp],1
    pop r10
.fb_add:
    test r14d,1
    jz .done
    mov ecx,[rbx+tensor.n]
    imul rcx,[batch]
    mov rdi,r13
    mov rsi,r10
    mov rdx,r13
    call emit_vec_add
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%ifdef GSQ_MMQ
extern k_gsq_xs_planar,k_gemm_iq4xs_16x16
gsq_xs_tile:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    mov r14d,eax
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args],rax
    ARG64_AT 8,[s_moe_out]
    ARG64_AT 16,[iq_va]
    ARG32_AT 24,[rbx+tensor.row]
    mov [args+32],r14d
    ARG32_AT 40,[rbx+tensor.k]
    mov esi,eax
    shr esi,10
    mov eax,[rbx+tensor.n]
    mov [grid_y],eax
    mov dword [grid_z],1
    OP_EX k_gsq_xs_planar,rsi,128,48,1024
    cmp byte [gsq_wide],0
    je .xs_short
    cmp qword [batch],16
    je .xs_short
    cmp qword [batch],512
    ja .xs_short
    mov rdi,rbx
    mov rsi,r12
    mov rdx,r13
    xor ecx,ecx
    mov r9d,r14d
    pop r14
    pop r13
    pop r12
    pop rbx
    jmp gsq_stream_xs
.xs_short:
    mov qword [imma_input],0
    mov qword [kq_ss_input],0
    mov [args],r12
    ARG64_AT 8,[imma_q]
    ARG64_AT 16,[imma_sc]
    mov esi,[batch]
    imul esi,[rbx+tensor.k]
    shr esi,8
    mov dword [grid_y],1
    OP_EX k_gsq_dense,rsi,32,32,1024
    mov [args],r13
    ARG64_AT 8,[s_moe_out]
    ARG64_AT 16,[imma_q]
    ARG64_AT 24,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+32],rax
    ARG32_AT 40,[rbx+tensor.n]
    ARG32_AT 44,[rbx+tensor.k]
    mov [args+48],r14d
    mov dword [args+52],0
    ; Two row tiles per CTA in the large reference projection: distribute
    ; K in units of 256, otherwise use pairs of units where possible.
    mov eax,8
    cmp dword [rbx+tensor.n],4096
    jae .stage
    test dword [rbx+tensor.k],2047
    jnz .stage
    mov eax,16
.stage:
    mov [args+56],eax
    mov esi,[rbx+tensor.n]
    shr esi,4
    mov eax,[batch]
    shr eax,4
    mov [grid_y],eax
    mov dword [k_block_x],128
    mov dword [k_regs],80
    mov dword [k_shmem],0x2400
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov edi,k_gemm_iq4xs_16x16
    call launch_ex
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif
; Compute RoPE cos/sin table in cached host RAM, then burst-stream to WC VRAM [rope_va].
precompute_rope_cache:
    push rbx
    push r12
    xor ebx,ebx
    lea rdi,[rope_cache]
    lea r12,[rope_freq]
    mov rdx,[rope_dim]
    shr rdx,1
.pc_tok:
    cvtsi2ss xmm0,rbx
    xor ecx,ecx
.pc_pair:
    movss xmm1,[r12+rcx*4]
    mulss xmm1,xmm0
    movss [temp],xmm1
    fld dword [temp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r8,[rdi+rdx*4]
    fstp dword [r8+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .pc_pair
    lea rdi,[rdi+rdx*8]
    inc rbx
    cmp rbx,ROPE_CACHE_N
    jb .pc_tok
    pop r12
    pop rbx
    ret

compute_rope_angles:
    push rbx
    mov rax,[position]
    mov rcx,[batch]
    lea rdx,[rax+rcx]
    cmp rdx,ROPE_CACHE_N
    ja .live_rope
    mov rdx,[rope_dim]
    shl rdx,2                       ; bytes per token = rope_dim * 4
    imul rax,rdx                    ; start byte offset = position * rope_dim * 4
    lea rsi,[rope_cache]
    add rsi,rax
    imul rdx,rcx                    ; total bytes = batch * rope_dim * 4
    mov rdi,[rope_va]
    call stream_to_gpu
    pop rbx
    ret
.live_rope:
    xor ebx,ebx
    lea rdi,[rope_host]
    lea r9,[rope_freq]
.angle_token:
    mov rax,[position]
    add rax,rbx
    cvtsi2ss xmm0,rax
    xor ecx,ecx
    mov rdx,[rope_dim]
    shr rdx,1
.angle_pair:
    movss xmm1,[r9+rcx*4]
    mulss xmm1,xmm0
    movss [temp],xmm1
    fld dword [temp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r8,[rdi+rdx*4]
    fstp dword [r8+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .angle_pair
    lea rdi,[rdi+rdx*8]
    inc rbx
    cmp rbx,[batch]
    jb .angle_token
    mov rdx,rdi
    lea rsi,[rope_host]
    sub rdx,rsi
    mov rdi,[rope_va]
    call stream_to_gpu
    pop rbx
    ret

; Emit token embedding lookup (RDI = ids_va, uses [batch], writes [sx]).
emit_embed:
    push r15
    mov r15,rdi
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rdx,[embed]
    cmp dword [rdx+tensor.type],8
    jne .emb_legacy
    test dword [dim],255
    jnz .emb_legacy
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov rax,[sx]
    mov [args+0x08],rax
    mov [args+0x10],r15
    mov eax,[dim]
    mov [args+0x18],eax
    mov rax,[rdx+tensor.row]
    mov [args+0x1c],eax
    mov rsi,[dim]
    shr rsi,8
    OP_EX k_embed_q8_fast,rsi,256,32,1024
    pop r15
    ret
.emb_legacy:
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args],rax
    ARG 2,[sx]
    ARG 3,r15
    ARG 4,[dim]
    ARG 5,[rdx+tensor.row]
    mov eax,[rdx+tensor.type]
    mov edi,[embed_types+rax*8]
    test edi,edi
    jz bad_shape
    mov esi,1
    call launch
    pop r15
    ret

%ifdef SASS_SM120
; D2: EAX = 1 when this layer's decode router runs as k_router_(norm_)gemv2048_rank
; (R13 = layer tensor table). Clobbers RAX only.
d2_router_rank_ok:
%ifdef NO_D2_ROUTER
    xor eax,eax
    ret
%else
    cmp qword [batch],1
    jne .no
    cmp byte [is_qwen4],0
    jne .no
    cmp byte [use_imma],0
    je .no
    cmp qword [dim],2048
    jne .no
    cmp qword [experts],256
    jne .no
    cmp qword [topk],8
    jne .no
    mov rax,[r13+ROUTER]
    cmp dword [rax+tensor.type],0
    jne .no
    mov rax,[r13+SROUTER]
    cmp dword [rax+tensor.type],0
    jne .no
    mov rax,[r13+EG]
    cmp dword [rax+tensor.type],12
    jne .no
    mov rax,[r13+EU]
    cmp dword [rax+tensor.type],12
    jne .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret
%endif
%endif

%ifdef SASS_SM120
%ifndef NO_D4_ROUTER_NORM_BF16
; D4 Cut 1: eax = 1 when the layer's router runs as one 129-CTA BF16 QMD with the rank
; (and, unless -DD4_ROUTER_NO_NORM, the post-attention norm) folded in.
d4_router_ok:
    cmp qword [batch],1
    jne .no
    cmp byte [is_qwen4],0
    jne .no
    cmp byte [use_imma],0
    je .no
    cmp qword [dim],2048
    jne .no
    cmp qword [experts],256
    jne .no
    cmp qword [topk],8
    jne .no
    cmp qword [router_bf16_base],0
    je .no
    mov rax,[r13+EG]
    cmp dword [rax+tensor.type],12
    jne .no
    mov rax,[r13+EU]
    cmp dword [rax+tensor.type],12
    jne .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret
%endif
%endif

%ifdef SASS_SM120
%ifndef NO_D7_MOE_Q5K_DP4A
%define D7_SUP_DS_OFF 0x8000
; D7 Cut 2: eax = 1 when the layer's MoE down will run as k_moe_down_q5k_q8_shared_2w
; (called on the way to k_moe_gu_shared_dp4a_bal, where batch == 1, topk == 8 and
; dim == 2048 hold): every other condition the down site checks before it. Clobbers RAX, RCX.
d7_q8_down_ok:
%ifdef NO_D2_MOE_DOWN_SH
    xor eax,eax
    ret
%elifdef NO_D4_MOE_DOWN_2W
    xor eax,eax
    ret
%elifndef NO_D5_MOE_DOWN_4W
    xor eax,eax
    ret
%else
    cmp byte [is_qwen4],0
    jne .no
    cmp qword [ffwidth],512
    jne .no
    mov rax,[r13+ED]
    cmp dword [rax+tensor.type],13
    jne .no
    cmp dword [rax+tensor.row],352
    jne .no
    mov rcx,[r13+SD]
    test rcx,rcx
    jz .no
    cmp dword [rcx+tensor.type],8
    jne .no
    cmp dword [rcx+tensor.k],512
    jne .no
    mov eax,[rcx+tensor.n]
    cmp eax,[dim]
    jne .no
    cmp qword [rcx+tensor.imma],0
    je .no
    cmp dword [rcx+tensor.row],544
    jne .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret
%endif
%endif

%ifndef NO_D7_ROUTER_IN_MOE_GU
; D7 Cut 1: eax = 1 when the layer's MoE gate/up will run as k_moe_gu_shared_dp4a_bal_rank
; (called where d4_router_ok already holds): every condition .moe_decode_gu checks on
; the way to k_moe_gu_shared_dp4a_bal. Clobbers RAX, RCX.
d7_gu_rank_ok:
%ifdef NO_D2_MOE_GU_SH
    xor eax,eax
    ret
%elifdef NO_D5_MOE_GU_BALANCED
    xor eax,eax
    ret
%else
    mov rax,[ffwidth]
    test eax,3
    jnz .no
    cmp rax,[sharedwidth]
    jne .no
    mov rax,[r13+SG]
    test rax,rax
    jz .no
    cmp dword [rax+tensor.type],8
    jne .no
    cmp qword [rax+tensor.imma],0
    je .no
    mov rcx,[r13+SU]
    test rcx,rcx
    jz .no
    cmp dword [rcx+tensor.type],8
    jne .no
    cmp qword [rcx+tensor.imma],0
    je .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret
%endif
%endif
%endif

%ifdef Q4_BATCH_WIDE
%include "host_batch_body.inc"
%endif
; ============================================================================
; Emit the complete trunk forward pass QMDs for current [batch] and
; RDI = ids_va (state_va for persistent decode, token_ids_va for dynamic).
; ============================================================================
emit_forward_layers:
    push rbx
    push r12
    push r13
    push r14
    push r15
%ifdef SASS_SM120
    mov byte [d2_shared_gu_done],0
%endif
%ifdef QWEN4_GSQ
    mov rax,[gsq_emb_wc]
    test rax,rax
    jnz .broadcast
%endif
    call emit_embed
%ifdef Q4_BATCH_WIDE
    cmp byte [body_baking],0
    je .one_embed
    call body_embed_peer
.one_embed:
%endif
    cmp byte [is_qwen4],0
    je .emb_q35
    mov rax,[sx]
.broadcast:
    mov [args],rax
    ARG64_AT 0x08,[sR]
    ARG32_AT 0x10,[dim]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,255
    shr rsi,8
    OP_EX k_hc_broadcast,rsi,256,32,1024
.emb_q35:

    ; 2. Layer loop
    mov dword [cur_gdn_idx],0
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
    call emit_one_layer
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .layer

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Emit one transformer/GDN layer (R12=layer_idx, R13=&layers[l], R14=&state_ptrs[l*2]).
emit_one_layer:
    push rbx
    push r12
    push r13
    push r14
    push r15
%ifdef GSQ_MMQ
    push qword [batch]
    push qword [sR]
%endif
    cmp byte [is_qwen4],0
    je .q35_attn_norm
    cmp r12,1
    jne .q4_no_ple
%ifdef Q4_BATCH_WIDE
    BODY_SPLIT ple
.ple_slot:
%endif
    call emit_ple_block
%ifdef Q4_BATCH_WIDE
    BODY_JOIN ple,.ple_slot
%endif
.q4_no_ple:
    mov rdi,[sR]
    mov rsi,[r13+HC_AN]
    mov rdx,[r13+HC_AD]
    mov rcx,[r13+HC_AU]
    mov r8,[r13+HC_AI]
    mov r9,[sx_norm]
    call emit_hc_read
    jmp .attn_norm_done
.q35_attn_norm:
    ; Attention RMSNorm: sx -> sx_norm
    mov rdi,[sx]
    mov rsi,[r13+AN]
    mov rdx,[sx_norm]
    mov rcx,[batch]
    call emit_rmsnorm
.attn_norm_done:

    cmp qword [r13+QKV],0
    je .attention

    ; --- Gated DeltaNet Layer ---
    ; Try 4-projection fused Q8_0 multi-GEMV when batch == 1!
    cmp qword [batch],1
    jne .dn_sep_proj
    test dword [dim],255
    jnz .dn_sep_proj
    mov rax,[r13+QKV]
    cmp dword [rax+tensor.type],8
    jne .dn_sep_proj
    mov rbx,[r13+Z]
    cmp dword [rbx+tensor.type],8
    jne .dn_sep_proj
    mov rcx,[r13+ALPHA]
    cmp dword [rcx+tensor.type],8
    jne .dn_sep_proj
    mov rdx,[r13+BETA]
    cmp dword [rdx+tensor.type],8
    jne .dn_sep_proj

    call quant_multi_input
    ; Fused QKV + Z + ALPHA + BETA in ONE QMD!
    Q8_DECODE_WEIGHT r9,rax
    mov [args+0x00],r9              ; w0 = QKV
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sqkv]
    mov [args+0x10],r9              ; y0 = sqkv
    mov r9d,[convwidth]
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov dword [args+0x24],4         ; flags = multi_proj!
    mov qword [args+0x28],0
    Q8_DECODE_WEIGHT r10,rbx
    mov [args+0x30],r10             ; w1 = Z
    mov r10,[sz]
    mov [args+0x38],r10             ; y1 = sz
    add r9d,[valuewidth]
    mov [args+0x40],r9d             ; M01
    Q8_DECODE_WEIGHT r10,rcx
    mov [args+0x48],r10             ; w2 = ALPHA
    mov r10,[sa]
    mov [args+0x50],r10             ; y2 = sa
    add r9d,[hvalue]
    mov [args+0x58],r9d             ; M012
    Q8_DECODE_WEIGHT r10,rdx
    mov [args+0x60],r10             ; w3 = BETA
    mov r10,[sb]
    mov [args+0x68],r10             ; y3 = sb
    add r9d,[hvalue]
    mov [args+0x44],r9d             ; total_M
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea esi,[r9d+3]
    shr esi,2
    mov edi,k_gemv_q8_1w
    mov eax,k_gemv_q8_planar
    mov edx,k_gemv_q8_dp4a
    test dword [dim],1023
    cmovz eax,edx
    cmp byte [use_imma],0
    cmovne edi,eax
%ifdef SASS_SM120
%ifndef NO_D4_Q8_L1_P2
    ; D4 Cut 4: multi_proj K == 2048, both trips' W in one burst, X from L1.
    cmp edi,k_gemv_q8_dp4a
    jne .dn_mp_std_d4
    cmp dword [dim],2048
    jne .dn_mp_std_d4
    OP_EX k_gemv_q8_dp4a_k2048_l1,rsi,128,56,1024
    jmp .dn_conv
.dn_mp_std_d4:
%endif
%ifndef NO_D3_Q8_K2048
    cmp edi,k_gemv_q8_dp4a
    jne .dn_mp_std
    cmp dword [dim],2048
    jne .dn_mp_std
    OP_EX k_gemv_q8_dp4a_k2048,rsi,128,56,0xc00
    jmp .dn_conv
.dn_mp_std:
%endif
    OP_EX edi,rsi,128,50,1024
%else
    OP_EX edi,rsi,128,64,1024
%endif
    jmp .dn_conv

.dn_sep_proj:
%ifdef Q4_BATCH_WIDE
    call wide_gdn_input
    jc .dn_after_z
%endif
%ifdef SASS_SM120
%ifndef NO_P21_IMMA_MULTI
    ; P21: attn_qkv | attn_gate (| the stacked alpha | beta into sab) as one launch.
    mov rax,[r13+QKV]
    mov [p21_seg+0x00],rax
    mov rax,[sqkv]
    mov [p21_seg+0x08],rax
    mov rax,[r13+Z]
    mov [p21_seg+0x10],rax
    mov rax,[sz]
    mov [p21_seg+0x18],rax
    mov ecx,2
%ifndef NO_P20_AB_FUSE
    call p20_ab_fuse_ok
    test rax,rax
    jz .dn_multi_two
    mov ecx,[hvalue]
    test ecx,31                     ; 2 Hv % 64 == 0
    jnz .dn_multi_two
    push rax
    mov rsi,[r13+ALPHA]
    lea rdi,[pair_tensor]
    mov ecx,tensor_size
    rep movsb
    pop rax
    mov [pair_tensor+tensor.imma],rax
    mov eax,[hvalue]
    add eax,eax
    mov [pair_tensor+tensor.n],eax
    lea rax,[pair_tensor]
    mov [p21_seg+0x20],rax
    mov rax,[sab]
    mov [p21_seg+0x28],rax
    mov ecx,3
    jmp .dn_multi_go
.dn_multi_two:
    mov ecx,2
.dn_multi_go:
%endif
    call p21_imma_multi
    test eax,eax
    jz .dn_multi_no
%ifndef NO_P20_AB_FUSE
    mov byte [p20_ab_fused],0
    cmp dword [p21_nseg],3
    jne .dn_after_z
    mov byte [p20_ab_fused],1
    jmp .dn_conv
%else
    jmp .dn_after_z
%endif
.dn_multi_no:
%endif
%endif
    mov rdi,[r13+QKV]
    mov rsi,[sx_norm]
    mov rdx,[sqkv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+Z]
    mov rsi,[sx_norm]
    mov rdx,[sz]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
.dn_after_z:
%ifdef SASS_SM120
%ifndef NO_P20_AB_FUSE
    ; P20: alpha and beta as one M = 2 Hv GEMM into sab; the WY gates kernel reads
    ; both from there.
    mov byte [p20_ab_fused],0
    call p20_ab_fuse_ok
    test rax,rax
    jz .dn_ab_sep
    mov byte [p20_ab_fused],1
    mov rsi,[r13+ALPHA]
    mov ecx,[hvalue]
    add ecx,ecx
    mov rdx,[sab]
    call p20_pair_gemm
    jmp .dn_conv
.dn_ab_sep:
%endif
%endif
%ifndef SASS_SM120
    call ab_multi_mv                ; one token: alpha | beta in one multi-projection GEMV
    test eax,eax
    jnz .dn_conv
%ifdef Q4_BATCH_WIDE
    cmp byte [body_baking],0
    jne .dn_ab_raw
%endif
    call ab_pack_gemm               ; a prompt: alpha | beta as one pack GEMM
    test eax,eax
    jnz .dn_conv
%ifdef Q4_BATCH_WIDE
.dn_ab_raw:
%endif
%endif
    mov rdi,[r13+ALPHA]
    mov rsi,[sx_norm]
    mov rdx,[sa]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+BETA]
    mov rsi,[sx_norm]
    mov rdx,[sb]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

.dn_conv:
%ifdef Q4_BATCH_WIDE
    cmp byte [body_baking],0
    je .dn_private
    mov qword [batch],1               ; one temporal step per independent state
    jmp .dn_conv_normal
.dn_private:
%endif
    cmp byte [mtp_verify_snap],0
    je .dn_conv_normal
%ifdef GSQ_MMQ
    cmp byte [gsq_mtp],0
    jne .dn_gates                  ; precompute gates with R16's rounding
%endif
    call qwen4_emit_gdn_snap
    jmp .dn_after_delta
.dn_conv_normal:
%ifdef SASS_SM120
%ifndef NO_D4_DELTA_CONV4
%ifndef NO_D2_INLINE_Q8
    ; D4 Cut 2: conv4 + SiLU + L2 run inside k_delta128_conv4_dec (no conv QMD); the
    ; q/k conv history shift rides k_rmsnorm_swiglu_heads_q8_1_cs. 35B shape only.
    mov byte [d4_conv_folded],0
    cmp qword [batch],1
    jne .dn_conv_d4_no
    cmp byte [is_qwen4],0
    jne .dn_conv_d4_no
    cmp byte [use_imma],0
    je .dn_conv_d4_no
    cmp qword [hkey],16
    jne .dn_conv_d4_no
    cmp qword [hvalue],32
    jne .dn_conv_d4_no
    cmp qword [keywidth],2048
    jne .dn_conv_d4_no
    cmp qword [valuewidth],4096
    jne .dn_conv_d4_no
    cmp qword [convwidth],8192
    jne .dn_conv_d4_no
    mov byte [d4_conv_folded],1
    jmp .dn_conv_done
.dn_conv_d4_no:
%endif
%endif
%endif
    ; Fused Conv4 + SiLU + Q/K head L2-norm -> sq, sk, sv!
    ARG64_AT 0x00,[sqkv]
    WEIGHT_VA 0x08,[r13+CONV]
    ARG64_AT 0x10,[r14]             ; conv_state
    ARG64_AT 0x18,[sq]
    ARG64_AT 0x20,[sk]
    ARG64_AT 0x28,[sv]
    ARG32_AT 0x30,[convwidth]
    ARG32_AT 0x34,[keywidth]
    ARG32_AT 0x38,[valuewidth]
    ARG32_AT 0x3c,[hkey]
    ARG32_AT 0x40,[batch]
    ARG32_AT 0x44,[epsilon]
%ifdef SASS_SM120
%ifndef NO_D2_CONV4
    ; D2 Cut 6b: single-token conv4 + SiLU + L2, one warp per CTA.
    cmp qword [batch],1
    jne .dn_conv_fused
    mov rax,[hkey]
    shl rax,7
    cmp rax,[keywidth]
    jne .dn_conv_fused
    test dword [valuewidth],31
    jnz .dn_conv_fused
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[hkey]
    add rsi,rsi
    mov rax,[valuewidth]
    shr rax,5
    add rsi,rax                     ; 2*hkey + valuewidth/32
    OP_EX k_conv4_l2_dec,rsi,32,54,1024
    jmp .dn_conv_done
.dn_conv_fused:
%endif
%endif
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[convwidth]
    shr rsi,7
%ifdef Q4_BATCH_WIDE
    cmp byte [body_baking],0
    je .dn_serial_conv
    xor edi,edi
    call wide_gdn_table
    mov [args+0x10],rax
    OP_EX k_conv4_l2_wide,rsi,128,48,1024
    jmp .dn_delta_fast
.dn_serial_conv:
%endif
    OP_EX k_conv4_l2_fused,rsi,128,48,1024
%ifdef SASS_SM120
.dn_conv_done:
%endif

    ; Turbo DeltaNet recurrence:
    ; For prefill (batch >= 16, valuewidth % 16 == 0, hvalue pow2) and GSQ decode:
    ;   precompute the gates once and update state columns with exact llama.cpp FMA/dot order.
%ifdef GSQ_MMQ
    cmp byte [gsq_iq],0
    jne .dn_gsq_ok
%endif
    cmp qword [batch],16
    jb .dn_delta_fast
.dn_gsq_ok:
    test dword [valuewidth],31
    jnz .dn_delta_fast
    mov rax,[hvalue]
    lea rcx,[rax-1]
    test rax,rcx
    jnz .dn_delta_fast

%ifndef NO_DELTA_WY
%ifdef WY_MASK_TAIL
    %define DWY_RESUME_C2 1
%endif
    ; WY_MASK_TAIL lets the last record cover fewer than 32 tokens.
    ; CHUNK is a multiple of 32, so the rounded count fits delta_ws.
    cmp qword [delta_ws],0
    je .dn_c2
    cmp qword [batch],64
    jb .dn_c2
%ifndef WY_MASK_TAIL
    test dword [batch],31
    jnz .dn_c2
%endif
    ARG64_AT 0x00,[sa]
    ARG64_AT 0x08,[sb]
    WEIGHT_VA 0x10,[r13+ACOEF]
    WEIGHT_VA 0x18,[r13+DT]
    mov rax,[batch]
    imul rax,[hvalue]
    mov [args+0x20],eax             ; total_elems = batch * hvalue
    lea rsi,[rax+127]
    shr rsi,7
    mov rcx,[hvalue]
    dec rcx
    mov [args+0x24],ecx             ; hv_mask = hvalue - 1
    ARG64_AT 0x28,[delta_ws]        ; log2 g (clobbers rax!)
%ifdef SASS_SM120
%ifndef NO_P20_AB_FUSE
    xor eax,eax
    cmp byte [p20_ab_fused],0
    cmovne rax,[sab]
    mov [args+0x30],rax             ; alpha | beta rows (0: sa and sb)
%endif
%else
    mov rax,[ab_src]
    mov [args+0x30],rax             ; alpha | beta rows of one GEMM, or 0
    mov qword [ab_src],0
%endif
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_delta_gates_log_precompute,rsi,128,32,1024

    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[delta_ws]        ; log2 g
    ARG64_AT 0x20,[sb]              ; beta_sig
    mov rax,[hvalue]
    shl rax,11                      ; CHUNK * 4 bytes of log2 g per head
    add rax,[delta_ws]
    mov [args+0x28],rax             ; chunk records
    ARG32_AT 0x30,[hkey]
    ARG32_AT 0x34,[hvalue]
    ARG32_AT 0x38,[valuewidth]      ; v_stride
    mov eax,[batch]
%ifdef WY_MASK_TAIL
    mov [args+0x40],eax             ; T
    ; RTX 5060 Ti: a short C2 suffix beats another WY record below
    ; 7 rows at T=64+r and 10 at T=128+r. At 256+r, always mask.
    mov ecx,32-7
    cmp eax,128
    jb .dn_round
    mov ecx,32-10
    cmp eax,256
    jb .dn_round
    mov ecx,32-1
.dn_round:
    add eax,ecx
%endif
    shr eax,5
    mov [args+0x3c],eax             ; nC
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],96
%else
    mov dword [k_regs],104          ; max R95 + SM89 hw reserve
%endif
    mov dword [k_shmem],0xab00
    mov dword [k_smem_cfg],26       ; 100 KB carveout: two 43.75 KB CTAs per SM
    mov dword [k_prefetch],4096
    mov edi,k_delta_chunk_prep
    mov rsi,[hvalue]
    call launch_ex

    mov rax,[args+0x28]
    mov [args+0x00],rax             ; chunk records
    ARG64_AT 0x08,[r14+8]           ; ssm_state
    ARG64_AT 0x10,[sout]
    ARG32_AT 0x18,[valuewidth]
%ifdef WY_MASK_TAIL
    ARG32_AT 0x20,[batch]           ; T
    mov eax,[args+0x3c]
%else
    mov eax,[batch]
    shr eax,5
%endif
    mov [args+0x1c],eax             ; nC
    mov dword [grid_y],8            ; 16 value columns per CTA
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],120
%else
    mov dword [k_regs],128          ; max R119 + SM89 hw reserve
%endif
    mov dword [k_shmem],0x8000
    mov dword [k_smem_cfg],26       ; 32 KB + the 1 KB reserve: three CTAs per SM
    mov dword [k_prefetch],4096
    mov edi,k_delta_chunk_state
    mov rsi,[hvalue]
    call launch_ex
%ifdef WY_MASK_TAIL
    ; Both gate arrays already cover the entire batch. Resume directly
    ; from the state written by the complete WY records.
    mov r10d,[args+0x1c]
    shl r10d,5
    cmp r10d,[batch]
    jb .dn_c2_args
%endif
    jmp .dn_after_delta
.dn_c2:
%endif
.dn_gates:
    ARG64_AT 0x00,[sa]
    ARG64_AT 0x08,[sb]
    WEIGHT_VA 0x10,[r13+ACOEF]
    WEIGHT_VA 0x18,[r13+DT]
    mov rax,[batch]
    imul rax,[hvalue]
    mov [args+0x20],eax             ; total_elems = batch * hvalue
    mov rcx,[hvalue]
    dec rcx
    mov [args+0x24],ecx             ; hv_mask = hvalue - 1
    mov rcx,[ab_src]
    mov [args+0x28],rcx             ; alpha | beta rows of one GEMM, or 0
    mov qword [ab_src],0
%ifdef GSQ_MMQ
    mov dword [args+0x30],0
    cmp byte [gsq_wide],0
    je .gates_ready
    cmp qword [batch],64
    jb .gates_ready
    cmp qword [batch],512
    ja .gates_ready
    mov dword [args+0x30],1          ; WY takes log decay, not exp(log decay)
.gates_ready:
    mov ecx,[args+0x30]
    mov [args+0x58],ecx
%endif
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea rsi,[rax+127]
    shr rsi,7
    OP_EX k_delta_gates_precompute,rsi,128,32,1024
%ifdef GSQ_MMQ
    cmp byte [mtp_verify_snap],0
    je .dn_plain_gates
    call qwen4_emit_gdn_snap
    jmp .dn_after_delta
.dn_plain_gates:
%endif
%ifdef DWY_RESUME_C2
    xor r10d,r10d
.dn_c2_args:
%endif
    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sa]
    ARG64_AT 0x20,[sb]
    ARG64_AT 0x28,[r14+8]           ; ssm_state
    ARG64_AT 0x30,[sout]
    ARG32_AT 0x38,[hkey]
    ARG32_AT 0x3c,[hvalue]
    ARG32_AT 0x40,[valuewidth]
    ARG32_AT 0x44,[batch]
%ifdef DWY_RESUME_C2
    ; Offset the C2 views only. Later projections still see all T rows.
    test r10d,r10d
    jz .dn_launch_c2
    sub [args+0x44],r10d
    shl r10,2
    mov rax,[keywidth]
    imul rax,r10
    add [args+0x00],rax
    add [args+0x08],rax
    mov rax,[valuewidth]
    imul rax,r10
    add [args+0x10],rax
    add [args+0x30],rax
    imul r10,[hvalue]
    add [args+0x18],r10
    add [args+0x20],r10
.dn_launch_c2:
    %undef DWY_RESUME_C2
%endif
    mov dword [grid_y],1
    mov dword [grid_z],1
%ifdef SASS_SM120
    mov rsi,[valuewidth]
    shr rsi,3
    OP_EX k_delta128_prefill_c2,rsi,128,116,1024
%else
%ifdef GSQ_MMQ
    cmp byte [gsq_iq],0
    je .default_delta
    cmp dword [args+0x58],0
    je .gsq_serial
    call gsq_wy
    jmp .dn_after_delta
.gsq_serial:
    extern k_gsq_delta8
    mov rsi,[valuewidth]
    shr rsi,4
    OP_EX k_gsq_delta8,rsi,128,88,1024
    jmp .dn_after_delta
.default_delta:
%endif
    mov rsi,[valuewidth]
    shr rsi,5
    OP_EX k_delta128_prefill,rsi,128,128,1024
%endif
    jmp .dn_after_delta

.dn_delta_fast:
    ; Turbo 4-warp/CTA LDG.E.128 DeltaNet recurrence (decode & fallback!)
    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sa]
    ARG64_AT 0x20,[sb]
    WEIGHT_VA 0x28,[r13+ACOEF]
    WEIGHT_VA 0x30,[r13+DT]
    ARG64_AT 0x38,[r14+8]           ; ssm_state
    ARG64_AT 0x40,[sout]
    ARG32_AT 0x48,[hkey]
    ARG32_AT 0x4c,[hvalue]
    ARG32_AT 0x50,[valuewidth]      ; contiguous sv stride!
    ARG32_AT 0x54,[batch]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[valuewidth]
    shr rsi,2
%ifdef SASS_SM120
%ifndef NO_D4_DELTA_CONV4
%ifndef NO_D2_INLINE_Q8
    cmp byte [d4_conv_folded],0
    je .dn_delta_d4_no
    ARG64_AT 0x00,[sqkv]
    WEIGHT_VA 0x08,[r13+CONV]
    ARG64_AT 0x10,[r14]             ; conv_state
    ARG64_AT 0x18,[sa]
    ARG64_AT 0x20,[sb]
    WEIGHT_VA 0x28,[r13+ACOEF]
    WEIGHT_VA 0x30,[r13+DT]
    ARG64_AT 0x38,[r14+8]           ; ssm_state
    ARG64_AT 0x40,[sout]
    ARG32_AT 0x48,[hkey]
    ARG32_AT 0x4c,[epsilon]
%ifndef NO_D5_DELTA_SMEM
%ifndef NO_D8_DELTA_HEADNORM
    ; D8 Cut 2: the last CTA of each value head runs the head norm + SiLU(z) + Q8_1 and
    ; the second head of each key head shifts its q/k history: no head-norm QMD.
    WEIGHT_VA 0x50,[r13+SN]         ; 0x1b0 snw_va
    ARG64_AT 0x58,[sz]              ; 0x1b8
    ARG64_AT 0x60,[snorm]           ; 0x1c0
    ARG64_AT 0x68,[imma_q]          ; 0x1c8
    ARG64_AT 0x70,[imma_sc]         ; 0x1d0
    mov rax,[sk_ctr]
    add rax,0x3f00
    mov [args+0x78],rax             ; 0x1d8 head counters (+0x80: key-head counters)
    OP_EX k_delta128_conv4_smem_norm,rsi,128,44,0x800
    mov byte [d4_conv_folded],0
    mov rax,[snorm]
    mov [decode_q_input],rax
    mov dword [decode_q_len],0      ; length unknown: batch>1 quantizes again
    jmp .dn_sn_done
%endif
    ; D5 Cut 4: each warp convolves one q/k channel pair, shared through SMEM; 44 registers.
    OP_EX k_delta128_conv4_smem,rsi,128,44,1024
%else
    OP_EX k_delta128_conv4_dec,rsi,128,64,1024
%endif
    jmp .dn_after_delta
.dn_delta_d4_no:
%endif
%endif
%ifndef NO_D2_DELTA_DEC
    ; D2 Cut 6a: single-token recurrence, one load burst per warp.
    cmp qword [batch],1
    jne .dn_delta_loop
    OP_EX k_delta128_dec,rsi,128,48,1024
    jmp .dn_after_delta
.dn_delta_loop:
%endif
%endif
%ifdef Q4_BATCH_WIDE
    cmp byte [body_baking],0
    je .dn_serial_delta
    mov edi,8
    call wide_gdn_table
    mov [args+0x38],rax
    OP_EX k_delta128_wide,rsi,128,48,1024
    mov eax,[wide_live]
    mov [batch],rax                   ; sigmoid gate already accepts dense rows
    jmp .dn_after_delta
.dn_serial_delta:
%endif
    OP_EX k_delta128_fast,rsi,128,48,1024

.dn_after_delta:

    ; Fused ssm_norm + SiLU(sz) gate -> snorm
    ARG64_AT 0x00,[sout]
    WEIGHT_VA 0x08,[r13+SN]
    ARG64_AT 0x10,[sz]
    ARG64_AT 0x18,[snorm]
    ARG32_AT 0x20,[valuewidth]
    ARG32_AT 0x24,[epsilon]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
%ifdef SASS_SM120
%ifndef NO_P23_RMS_SWIGLU_Q8
    ; P23: at batch % 128 == 0 the head norm also packs ssm_out's Q8_0 input, so
    ; the IMMA GEMM finds imma_input == snorm and skips k_quant_q8_batch.
    cmp byte [is_qwen4],0
    jne .dn_norm_plain
    cmp byte [use_imma],0
    je .dn_norm_plain
    test dword [batch],127
    jnz .dn_norm_plain
    test dword [valuewidth],255
    jnz .dn_norm_plain
    ARG64_AT 0x28,[imma_q]
    ARG64_AT 0x30,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x38],rax
    OP_EX k_rmsnorm_swiglu_heads_q8_batch,[hvalue],128,36,1024
    mov rax,[snorm]
    mov [imma_input],rax
    mov qword [kq_ss_input],0
    jmp .dn_norm_done
.dn_norm_plain:
%endif
%ifndef NO_D2_INLINE_Q8
    ; D2 Cut 5a: head norm writes snorm and its Q8_1 copy (no k_quant_q8_1_vec QMD).
    cmp qword [batch],1
    jne .dn_sn_std
    cmp byte [is_qwen4],0
    jne .dn_sn_std
    cmp byte [use_imma],0
    je .dn_sn_std
    ARG64_AT 0x28,[imma_q]
    ARG64_AT 0x30,[imma_sc]
    mov rax,[snorm]
    mov [decode_q_input],rax
    mov dword [decode_q_len],0      ; length unknown: batch>1 quantizes again
%ifndef NO_D4_DELTA_CONV4
    cmp byte [d4_conv_folded],0
    je .dn_sn_q8_plain
    mov byte [d4_conv_folded],0
    ARG64_AT 0x38,[sqkv]
    ARG64_AT 0x40,[r14]             ; conv_state
    OP_EX k_rmsnorm_swiglu_heads_q8_1_cs,[hvalue],128,42,1024
    jmp .dn_sn_done
.dn_sn_q8_plain:
%endif
    OP_EX k_rmsnorm_swiglu_heads_q8_1,[hvalue],128,34,1024
    jmp .dn_sn_done
.dn_sn_std:
%endif
%endif
    mov edi,k_rmsnorm_swiglu_heads
    mov eax,k_rmsnorm_sigmoid_heads
    cmp byte [is_qwen4],0
    cmovne edi,eax
    OP_EX edi,[hvalue],128,32,1024
.dn_norm_done:
.dn_sn_done:

    ; ssm_out + fused residual add directly into sx (or HC write for Qwen4)!
    mov rdi,[r13+SO]
    mov rsi,[snorm]
    mov rdx,[sx]
    mov ecx,1                       ; flags = add_res
    cmp byte [is_qwen4],0
    je .dn_so_go
    xor ecx,ecx                     ; Qwen4: write clean block_out to sx
.dn_so_go:
    xor r8d,r8d
    xor r9d,r9d                     ; 1-warp/row (zero BAR.SYNC, 512 CTAs)
    call emit_fast_gemv
    cmp byte [is_qwen4],0
    je .ffn
    mov rdi,[sR]
    mov rsi,[sx]
    mov rdx,[s_hc_inj]
    call emit_hc_write
    jmp .ffn

.attention:
    ; --- Full Gated Attention Layer ---
    ; Try 3-projection fused Q8_0 multi-GEMV when batch == 1!
    cmp qword [batch],1
    jne .fa_sep_proj
    test dword [dim],255
    jnz .fa_sep_proj
    mov rax,[r13+WQ]
    cmp dword [rax+tensor.type],8
    jne .fa_sep_proj
    mov rbx,[r13+WK]
    cmp dword [rbx+tensor.type],8
    jne .fa_sep_proj
    mov rcx,[r13+WV]
    cmp dword [rcx+tensor.type],8
    jne .fa_sep_proj

    call quant_multi_input
    Q8_DECODE_WEIGHT r9,rax
    mov [args+0x00],r9              ; w0 = WQ
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sqkv]
    mov [args+0x10],r9              ; y0 = sqkv
    mov r9d,[qwidth]
    add r9d,r9d                     ; 2 * qwidth
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov dword [args+0x24],4         ; flags = multi_proj!
    mov qword [args+0x28],0
    Q8_DECODE_WEIGHT r10,rbx
    mov [args+0x30],r10             ; w1 = WK
    mov r10,[sk]
    mov [args+0x38],r10             ; y1 = sk
    add r9d,[kvwidth]
    mov [args+0x40],r9d             ; M01
    Q8_DECODE_WEIGHT r10,rcx
    mov [args+0x48],r10             ; w2 = WV
    mov r10,[sv]
    mov [args+0x50],r10             ; y2 = sv
    add r9d,[kvwidth]
    mov [args+0x58],r9d             ; M012
    mov [args+0x44],r9d             ; total_M == M012 (3 matrices!)
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea esi,[r9d+3]
    shr esi,2
    mov edi,k_gemv_q8_1w
    mov eax,k_gemv_q8_planar
    mov edx,k_gemv_q8_dp4a
    test dword [dim],1023
    cmovz eax,edx
    cmp byte [use_imma],0
    cmovne edi,eax
%ifdef SASS_SM120
%ifndef NO_D4_Q8_L1_P2
    ; D4 Cut 4: multi_proj K == 2048, both trips' W in one burst, X from L1.
    cmp edi,k_gemv_q8_dp4a
    jne .fa_mp_std_d4
    cmp dword [dim],2048
    jne .fa_mp_std_d4
    OP_EX k_gemv_q8_dp4a_k2048_l1,rsi,128,56,1024
    jmp .fa_qk_rope
.fa_mp_std_d4:
%endif
%ifndef NO_D3_Q8_K2048
    cmp edi,k_gemv_q8_dp4a
    jne .fa_mp_std
    cmp dword [dim],2048
    jne .fa_mp_std
    OP_EX k_gemv_q8_dp4a_k2048,rsi,128,56,0xc00
    jmp .fa_qk_rope
.fa_mp_std:
%endif
    OP_EX edi,rsi,128,50,1024
%else
    OP_EX edi,rsi,128,64,1024
%endif
    jmp .fa_qk_rope

.fa_sep_proj:
%ifdef Q4_BATCH_WIDE
    call wide_attn_input
    jc .fa_qk_rope
%endif
%ifdef SASS_SM120
%ifndef NO_P21_IMMA_MULTI
    ; P21: q | k | v as one launch.
    mov rax,[r13+WQ]
    mov [p21_seg+0x00],rax
    mov rax,[sqkv]
    mov [p21_seg+0x08],rax
    mov rax,[r13+WK]
    mov [p21_seg+0x10],rax
    mov rax,[sk]
    mov [p21_seg+0x18],rax
    mov rax,[r13+WV]
    mov [p21_seg+0x20],rax
    mov rax,[sv]
    mov [p21_seg+0x28],rax
    mov ecx,3
    call p21_imma_multi
    test eax,eax
    jnz .fa_qk_rope
%endif
%endif
    mov rdi,[r13+WQ]
    mov rsi,[sx_norm]
    mov rdx,[sqkv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+WK]
    mov rsi,[sx_norm]
    mov rdx,[sk]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+WV]
    mov rsi,[sx_norm]
    mov rdx,[sv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

.fa_qk_rope:
%ifdef SASS_SM120
%ifndef NO_D8_QKNORM_IN_ATTN
%ifndef NO_D2_INLINE_Q8
    ; D8 Cut 3: decode attention below runs k_attn_gate_256_half_q8_1 (batch 1, hdim 256,
    ; FP16 KV, position < 512 at bake): its _qk form norms, ropes and caches Q/K/V itself.
    mov byte [d8_qk_fused],0
    cmp qword [batch],1
    jne .fa_qk_std
    cmp byte [is_qwen4],0
    jne .fa_qk_std
    cmp byte [use_imma],0
    je .fa_qk_std
    cmp byte [kv_half],0
    je .fa_qk_std
    cmp qword [hdim],256
    jne .fa_qk_std
    cmp qword [position],512
    jae .fa_qk_std
    mov rax,[rope_dim]
    test eax,1
    jnz .fa_qk_std
    cmp rax,256
    ja .fa_qk_std
    mov byte [d8_qk_fused],1
    jmp .fa_qk_done
.fa_qk_std:
%endif
%endif
%endif
    ; Fused Q-norm + K-norm + Partial RoPE + V-cache store (reads start_pos from state_va+4!)
    ARG64_AT 0x00,[sqkv]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sq]
    ARG64_AT 0x20,[r14]             ; k_cache
    ARG64_AT 0x28,[r14+8]           ; v_cache
    WEIGHT_VA 0x30,[r13+QN]
    WEIGHT_VA 0x38,[r13+KN]
    ARG64_AT 0x40,[rope_va]
    ARG64_AT 0x48,[state_va]
    ARG32_AT 0x50,[nhead]
    ARG32_AT 0x54,[nkv]
    ARG32_AT 0x58,[hdim]
    ARG32_AT 0x5c,[rope_dim]
    ARG32_AT 0x60,[epsilon]
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [hdim]
    divss xmm0,xmm1
    movss [args+0x64],xmm0
    ; Both QK kernels read the step and batch, regardless of weight format.
    ARG32_AT 0x68,[rope_freq+4]
    ARG32_AT 0x6c,[batch]
    ; c0[0x1cc] selects only the RMS reduction (8 warps vs 2).
    ; Keep the full Y grid, but normalize each row as in B=1 decode.
    cmp byte [mtp_verify_snap],0
    je .qk_order_ok
    mov dword [args+0x6c],1
.qk_order_ok:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[nkv]
    add rsi,rsi
    add rsi,[nhead]
%ifdef Q4_BATCH_WIDE
    cmp byte [body_baking],0
    je .fa_serial_qk
    mov dword [args+0x6c],1          ; independent decode rows use the B=1 RMS order
    call wide_attn_plan
    OP_EX k_qk_rope_wide,rsi,128,50,1024
    jmp .fa_native
.fa_serial_qk:
%endif
    mov edi,k_qk_norm_rope_kv
    mov eax,k_qk_norm_rope_kv_half
    cmp byte [kv_half],0
    cmovne edi,eax
    OP_EX edi,rsi,128,48,1024
%ifdef SASS_SM120
.fa_qk_done:
%endif
%ifndef SASS_SM120
    ; QSA Sparse Lightning Indexer (SM86): always update raw/pooled K caches;
    ; run sparse top-512 selection only when pos0 + B >= 2052 (n_pool_real > 512).
    mov byte [q4_step_sparse],0
    cmp byte [q4_has_indexer],0
    je .fa_no_idx
    cmp qword [r13+IDX_KK],0
    je .fa_no_idx
    call qwen4_emit_idx_k
    mov eax,[position]
    add eax,[batch]
    cmp eax,2052
    jb .fa_no_idx
    ; Sparse QSA attention kernels require FP16 KV, hdim == 256, and (for B <= 8) gqa == 8.
    ; Fail loudly instead of silently diverting to dense attention.
    cmp byte [kv_half],0
    je .fa_sparse_unsupported
    cmp qword [hdim],256
    jne .fa_sparse_unsupported
    cmp qword [batch],8
    ja .fa_sparse_geom_ok
    cmp qword [gqa_shift],3
    jne .fa_sparse_unsupported
.fa_sparse_geom_ok:
    mov byte [q4_step_sparse],1
    call qwen4_emit_idx_sel
    jmp .fa_no_idx
.fa_sparse_unsupported:
    lea rdi,[q4_idx_sparse_err]
    jmp fatal
.fa_no_idx:
%endif

    ; 4-Warp FlashDecoding (decode) OR 4-Query Shared-KV Prefill (batch >= 16, hdim == 256)
%ifdef Q4_BATCH_WIDE
.fa_native:
%endif
    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[r14]             ; k_cache
    ARG64_AT 0x10,[r14+8]           ; v_cache
    ARG64_AT 0x18,[sqkv]            ; interleaved gate
    ARG64_AT 0x20,[snorm]
    ARG64_AT 0x28,[state_va]
    ARG32_AT 0x30,[nhead]
    ARG32_AT 0x34,[nkv]
    ARG32_AT 0x38,[gqa_shift]
    cvtsi2ss xmm0,qword [hdim]
    sqrtss xmm0,xmm0
    movss xmm1,[one]
    divss xmm1,xmm0
    movss [args+0x3c],xmm1
%ifdef Q4_BATCH_WIDE
    cmp byte [body_baking],0
    je .fa_serial_attention
    call wide_attn_emit
    jmp .fa_wo
.fa_serial_attention:
%endif
    cmp qword [hdim],256
    jne .fa_attn_dec
%ifndef SASS_SM120
    cmp byte [kv_half],0
    je .fa_prefill_legacy
    cmp qword [batch],9
    jb .fa_attn_dec
    cmp byte [q4_step_sparse],0
    jne .fa_qsa_sparse
    mov eax,[position]
    add eax,[batch]
    cmp eax,4096
    ja .fa_prefill_legacy
    ARG32_AT 0x40,[batch]
    ARG32_AT 0x44,[qwidth]
    ARG32_AT 0x48,[kvwidth]
    ARG32_AT 0x4c,[position]
%ifdef GSQ_MMQ
    call gsq_fa_plan
%else
    xor eax,eax
%endif
    mov [args+0x50],rax
%ifndef SASS_SM120
    test rax,rax
    jnz .fa_qsa_1w
    cmp dword [gqa_shift],3
    jne .fa_qsa_1w
    ; Keep 1-warp dense QSA for small B <= 80 with short KV (n_kv <= 128)
    cmp dword [batch],80
    ja .fa_qsa_gqa8_go
    mov edx,[position]
    add edx,[batch]
    cmp edx,128
    jbe .fa_qsa_1w
.fa_qsa_gqa8_go:
    mov eax,[batch]
    add eax,7
    shr eax,3
    mov [grid_y],eax                ; ceil(B / 8)
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],232
    mov dword [k_shmem],8704
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    mov rsi,[nkv]
    mov edi,k_flash256_qsa_gqa8
    call launch_ex
    mov dword [k_smem_cfg],9
    jmp .fa_wo
.fa_qsa_1w:
%endif
    mov edx,2048
    mov ecx,4608
    test rax,rax
    cmovnz edx,ecx
    mov [k_shmem],edx
    mov eax,[batch]
    add eax,7
    shr eax,3
    mov [grid_y],eax                ; ceil(B / 8)
    mov dword [grid_z],4
    mov dword [k_block_x],32
    mov dword [k_regs],224
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],12288
    mov rsi,[nhead]
    mov edi,k_flash256_qsa
    call launch_ex
    jmp .fa_wo
.fa_qsa_sparse:
    ARG32_AT 0x40,[batch]
    ARG32_AT 0x44,[qwidth]
    ARG32_AT 0x48,[kvwidth]
    ARG32_AT 0x4c,[position]
    ARG64_AT 0x58,[s_idx_grp_pools]
    ARG64_AT 0x60,[s_idx_grp_rmask]
    ARG64_AT 0x68,[s_idx_grp_n]
%ifdef GSQ_MMQ
    call gsq_fa_plan_sparse
%else
    xor eax,eax
%endif
    mov [args+0x50],rax
%ifndef SASS_SM120
    test rax,rax
    jnz .fa_qsa_sparse_1w
    cmp dword [gqa_shift],3
    jne .fa_qsa_sparse_1w
    mov eax,[batch]
    add eax,7
    shr eax,3
    mov [grid_y],eax                ; ceil(B / 8)
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],232
    mov dword [k_shmem],8704
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    mov rsi,[nkv]
    mov edi,k_flash256_qsa_sparse_gqa8
    call launch_ex
    mov dword [k_smem_cfg],9
    jmp .fa_wo
.fa_qsa_sparse_1w:
%endif
    mov edx,2048
    mov ecx,4608
    test rax,rax
    cmovnz edx,ecx
    mov [k_shmem],edx
    mov eax,[batch]
    add eax,7
    shr eax,3
    mov [grid_y],eax                ; ceil(B / 8)
    mov dword [grid_z],4
    mov dword [k_block_x],32
    mov dword [k_regs],232
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],12288
    mov rsi,[nhead]
    mov edi,k_flash256_qsa_sparse
    call launch_ex
    jmp .fa_wo
.fa_prefill_legacy:
%endif
    cmp qword [batch],16
    jb .fa_attn_dec
    ARG32_AT 0x40,[batch]
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax                ; ceil(B / 16)
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],12288
    mov rsi,[nhead]
    cmp byte [kv_half],0
    je .fa_simt
    mov eax,[position]
    or eax,[batch]
    test eax,15
    jnz .fa_simt
    ARG32_AT 0x44,[qwidth]
    ARG32_AT 0x48,[kvwidth]
    ARG32_AT 0x4c,[position]
    mov dword [grid_z],4
    mov dword [k_block_x],32
    mov dword [k_regs],224
    mov dword [k_shmem],2048
    mov edi,k_flash256_half
%ifdef SASS_SM120
%ifndef NO_P22_FLASH_PF
    mov edi,k_flash256_half_pf      ; P22: next K/V tile loaded during this one
%endif
%ifndef NO_P23_FLASH_4W
    ; P23: four query tiles per CTA share each K/V tile through shared memory
    mov edi,k_flash256_half_4w
    mov eax,[batch]
    add eax,63
    shr eax,6
    mov [grid_y],eax                ; ceil(B / 64)
    mov dword [k_block_x],128
    mov dword [k_shmem],0x6800
    mov dword [k_smem_cfg],17
%endif
%endif
    call launch_ex
    jmp .fa_wo
.fa_simt:
    mov edi,k_attn_gate_256_prefill
    mov eax,k_attn_gate_256_prefill_half
    cmp byte [kv_half],0
    cmovne edi,eax
    call launch_ex
    jmp .fa_wo

.fa_attn_dec:
%ifndef SASS_SM120
%ifndef Q4_BLOCKS
%ifndef GSQ_MMQ
    cmp byte [q4_step_sparse],0
    je .fa_not_gqa8
%endif
    cmp qword [batch],8
    ja .fa_not_gqa8
    cmp qword [hdim],256
    jne .fa_not_gqa8
    cmp byte [kv_half],0
    je .fa_not_gqa8
    cmp qword [gqa_shift],3
    jne .fa_not_gqa8
    mov qword [args+0x40],0
%ifdef GSQ_MMQ
    cmp qword [batch],1
    jbe .fa_dec_plan_done
    cmp byte [q4_has_indexer],0
    je .fa_dec_plan_done
    ; R16 B=1 order: the fast plan derives each row's causal extent,
    ; selected pools and tail at runtime. Never capture a prefill plan VA.
    cmp byte [mtp_verify_snap],0
    jne .fa_dec_plan_done
    call gsq_fa_dec_plan
    mov [args+0x40],rax
.fa_dec_plan_done:
%endif
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],4
    mov dword [k_block_x],128
    mov dword [k_regs],224
    mov dword [k_shmem],8192
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],12288
    mov edi,k_flash256_dec_gqa8
    cmp byte [q4_step_sparse],0
    je .fa_dec_go
    ARG64_AT 0x48,[s_idx_topk]
    mov edi,k_flash256_dec_gqa8_sparse
.fa_dec_go:
    mov rsi,[nkv]
    call launch_ex
    jmp .fa_wo
.fa_not_gqa8:
%endif
%endif
    cmp qword [batch],4
    ja .fa_vector
%ifndef SASS_SM120
%ifdef Q4_BATCH_WIDE
    cmp byte [body_baking],0
    je .fa_position
    mov eax,[slot_current]
    cmp byte [body_stripes+rax],1
    jmp .fa_check_stripes
.fa_position:
%endif
    ; Qwen4 verify and decode must switch reductions on the same token.
    cmp byte [is_qwen4],0
    je .fa_stripe_threshold
    cmp qword [position],DECODE_LONG_POSITION
    jmp .fa_check_stripes
.fa_stripe_threshold:
%endif
    cmp qword [position],STRIPE_POSITION
.fa_check_stripes:
    jb .fa_vector
    cmp qword [hdim],256
    jne .fa_vector
    cmp byte [kv_half],0
    je .fa_vector
    ; The V projection is already cached. Reuse its CHUNK-row arena for stripes.
    ; For batch=1..4: 4 * 16 * 32 * 1056 = 2.16 MiB <= sv (8 MiB at CHUNK=512).
    ARG64_AT 0x40,[sv]
%ifdef SASS_SM120
    cmp qword [gqa_shift],3
    jne .fa_stripes
    ; The eight heads of a KV group share their cache reads.
    ARG32_AT 0x48,[batch]
    mov eax,[batch]
    inc eax
    shr eax,1
    mov [grid_y],eax
    mov dword [grid_z],32
    mov dword [k_block_x],128
    mov dword [k_regs],252
    mov dword [k_shmem],0x3000
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],12288
    mov edi,k_flash256_decode
    mov rsi,[nkv]
    call launch_ex
    jmp .fa_merge
%endif
.fa_stripes:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],8
    OP_EX k_attn_gate_256_stripes,[nhead],128,56,1024
.fa_merge:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
%ifdef SASS_SM120
%ifndef NO_D2_INLINE_Q8
    cmp qword [batch],1
    jne .fa_merge_std
    cmp byte [use_imma],0
    je .fa_merge_std
    ARG64_AT 0x48,[imma_q]
    ARG64_AT 0x50,[imma_sc]
    mov rax,[snorm]
    mov [decode_q_input],rax
    mov dword [decode_q_len],0      ; length unknown: batch>1 quantizes again
    OP_EX k_attn_merge_stripes_q8_1,[nhead],256,34,1024
    jmp .fa_wo
.fa_merge_std:
%endif
%endif
    OP_EX k_attn_merge_stripes,[nhead],256,40,1024
    jmp .fa_wo
.fa_vector:
%ifdef SASS_SM120
%ifndef NO_D2_INLINE_Q8
    cmp qword [batch],1
    jne .fa_vec_std
    cmp qword [hdim],256
    jne .fa_vec_std
    cmp byte [kv_half],0
    je .fa_vec_std
    cmp byte [use_imma],0
    je .fa_vec_std
    ARG64_AT 0x40,[imma_q]
    ARG64_AT 0x48,[imma_sc]
    mov rax,[snorm]
    mov [decode_q_input],rax
    mov dword [decode_q_len],0      ; length unknown: batch>1 quantizes again
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],50
    mov dword [k_shmem],0x1400
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_attn_gate_256_half_q8_1
%ifndef NO_D8_QKNORM_IN_ATTN
    cmp byte [d8_qk_fused],0
    je .fa_vec_d8_no
    mov byte [d8_qk_fused],0
    ARG64_AT 0x50,[sk]              ; 0x1b0
    ARG64_AT 0x58,[sv]              ; 0x1b8
    WEIGHT_VA 0x60,[r13+QN]         ; 0x1c0
    WEIGHT_VA 0x68,[r13+KN]         ; 0x1c8
    ARG64_AT 0x70,[rope_va]         ; 0x1d0
    ARG32_AT 0x78,[epsilon]         ; 0x1d8
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [hdim]
    divss xmm0,xmm1
    movss [args+0x7c],xmm0          ; 0x1dc 1 / hdim
    mov rax,[rope_dim]
    shr eax,1
    mov [args+0x80],eax             ; 0x1e0 rope_dim / 2
    mov ecx,[gqa_shift]
    mov eax,1
    shl eax,cl
    dec eax
    mov [args+0x84],eax             ; 0x1e4 gqa mask
    mov dword [k_regs],64
    mov dword [k_shmem],0x2000
    mov edi,k_attn_gate_256_half_q8_1_qk
.fa_vec_d8_no:
%endif
    mov rsi,[nhead]
    call launch_ex
    jmp .fa_wo
.fa_vec_std:
%endif
%endif
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov edi,k_attn_gate_128
    mov eax,k_attn_gate_128_half
    cmp qword [hdim],128
    je .fa_launch_attn
    mov edi,k_attn_gate_256
    mov eax,k_attn_gate_256_half
.fa_launch_attn:
    cmp byte [kv_half],0
    cmovne edi,eax
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],0x1400
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov rsi,[nhead]
    call launch_ex

.fa_wo:

    ; WO + fused residual add directly into sx (or HC write for Qwen4)!
    mov rdi,[r13+WO]
    mov rsi,[snorm]
    mov rdx,[sx]
    mov ecx,1                       ; flags = add_res
    cmp byte [is_qwen4],0
    je .fa_wo_go
    xor ecx,ecx
.fa_wo_go:
    xor r8d,r8d
    xor r9d,r9d                     ; 1-warp/row (zero BAR.SYNC)
    call emit_fast_gemv
    cmp byte [is_qwen4],0
    je .ffn
    mov rdi,[sR]
    mov rsi,[sx]
    mov rdx,[s_hc_inj]
    call emit_hc_write

.ffn:
    cmp byte [is_qwen4],0
    je .q35_ffn_norm
%ifdef GSQ_MMQ
    ; Match crop_before_nextn: attention has already updated KV/state
    ; for every row. A trunk-only forward consumes just the final HC row
    ; after this point, and its last FFN is therefore an MMVQ operation.
    cmp byte [gsq_iq],0
    je .full_ffn
    lea rax,[r12+1]
    cmp rax,[nlayer]
    jne .full_ffn
    cmp byte [mtp_disabled],0
    jne .crop_ffn
    cmp byte [gsq_mtp],0
    je .full_ffn
    cmp byte [mtp_verify_snap],0
    jne .full_ffn
    cmp qword [batch],1
    jbe .full_ffn
    ; Block 40 consumes all rows. Preserve the last FFN input so that
    ; the actual prompt head can still use the trunk-only B=1 path.
    mov rsi,[batch]
    dec rsi
    imul rsi,[hc_dim]
    shl rsi,2
    add rsi,[sR]
    mov rdi,[s_mtp_R_save]
    mov edx,[hc_dim]
    call emit_vram_copy
    jmp .full_ffn
.crop_ffn:
    mov rax,[batch]
    dec rax
    imul rax,[hc_dim]
    shl rax,2
    add [sR],rax
    mov qword [batch],1
.full_ffn:
%endif
    mov rdi,[sR]
    mov rsi,[r13+HC_FN]
    mov rdx,[r13+HC_FD]
    mov rcx,[r13+HC_FU]
    mov r8,[r13+HC_FI]
    mov r9,[sx_norm]
    call emit_hc_read
    jmp .ffn_norm_done
.q35_ffn_norm:
%ifdef SASS_SM120
%ifndef NO_D4_ROUTER_NORM_BF16
%ifndef D4_ROUTER_NO_NORM
    ; D4 Cut 1: the BF16 router QMD normalizes sx itself; no k_norm_quant256 QMD here.
    mov byte [d4_norm_folded],0
    call d4_router_ok
    test eax,eax
    jz .q35_ffn_norm_d4_no
    mov rax,[r13+PN]
    cmp dword [rax+tensor.type],0
    jne .q35_ffn_norm_d4_no
    mov byte [d4_norm_folded],1
    mov qword [imma_input],0
    mov qword [kq_ss_input],0
    mov rax,[sx_norm]
    mov [decode_q_input],rax
    mov dword [decode_q_len],0      ; length unknown: batch>1 quantizes again
    jmp .ffn_norm_done
.q35_ffn_norm_d4_no:
%endif
%endif
%ifndef NO_D2_NORMFOLD
    ; D2 Cut 5b: the router QMD normalizes sx itself; no k_norm_quant256 QMD here.
    mov byte [d2_norm_folded],0
    call d2_router_rank_ok
    test eax,eax
    jz .q35_ffn_norm_run
    mov rax,[r13+PN]
    cmp dword [rax+tensor.type],0
    jne .q35_ffn_norm_run
    mov byte [d2_norm_folded],1
    mov qword [imma_input],0
    mov qword [kq_ss_input],0
    mov rax,[sx_norm]
    mov [decode_q_input],rax
    mov dword [decode_q_len],0      ; length unknown: batch>1 quantizes again
    jmp .ffn_norm_done
.q35_ffn_norm_run:
%endif
%endif
    ; Post-attention RMSNorm: sx -> sx_norm
    mov rdi,[sx]
    mov rsi,[r13+PN]
    mov rdx,[sx_norm]
    mov rcx,[batch]
%ifdef SASS_SM120
%ifdef P21_XF16
    ; P21: and its FP16 copy for the MoE GEMMs and the router (sx_norm_f16 != 0 only
    ; on MoE models)
    mov rax,[sx_norm_f16]
    mov [rms_f16_va],rax
    call emit_rmsnorm
    mov qword [rms_f16_va],0
%else
    call emit_rmsnorm
%endif
%else
    call emit_rmsnorm
%endif
.ffn_norm_done:
%ifdef Q4_BATCH_WIDE
%ifdef Q4_WIDE_MOE
    cmp byte [body_baking],0
    je .ffn_scalar
    call body_moe_supported
    test eax,eax
    jz .ffn_scalar
    mov byte [body_group],1
%ifdef Q4_BATCH_TRACE
    mov byte [wide_msg.moe],'1'
%endif
    jmp .moe_router
.ffn_scalar:
%endif
    BODY_SPLIT ffn
%endif

    cmp qword [experts],0
    jne .moe

    ; --- Dense FFN (e.g. Qwen3.5-0.8B-Q8_0) ---
    cmp qword [batch],16
    jae .dense_sep                  ; Use HMMA Tensor Core GEMM for prefill!
    mov rax,[r13+DG]
    mov rbx,[r13+DU]
    cmp dword [rax+tensor.type],8
    jne .dense_sep
    cmp dword [rbx+tensor.type],8
    jne .dense_sep
    test dword [dim],255
    jnz .dense_sep
    ; Fused Q8_0 Gate+Up+SwiGLU reading sx_norm ONCE!
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_gate
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sup]
    mov [args+0x10],r9              ; y
    mov r9d,[ffwidth]
    mov [args+0x18],r9d             ; M
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov r10,[rbx+tensor.offset]
    add r10,r8
    mov [args+0x28],r10             ; w_up
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[ffwidth]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q8_swiglu_1w,rsi,128,64,1024
    jmp .dense_down

.dense_sep:
%ifndef SASS_SM120
    call kq_ffn_pack                ; Gate | Up GEMM + SwiGLU packed to Q8 for the down GEMM
    test eax,eax
    jnz .dense_down
    call kq_ffn_mv                  ; one token: Gate | Up as one GEMV, then SwiGLU
    test eax,eax
    jnz .dense_down
%endif
    mov rdi,[r13+DG]
    mov rsi,[sx_norm]
    mov rdx,[sgate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+DU]
    mov rsi,[sx_norm]
    mov rdx,[sup]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rax,[ffwidth]
    mov [temp],rax
    mov eax,[batch]
    mov [grid_y],eax
%ifdef SASS_SM120
    test dword [temp],3
    jnz .dense_swiglu_slow
    ARG64_AT 0x00,[sup]
    ARG64_AT 0x08,[sgate]
    ARG64_AT 0x10,[sup]
    ARG32_AT 0x18,[temp]
    mov rsi,[temp]
    add rsi,1023
    shr rsi,10
    mov dword [grid_z],1
    OP_EX k_swiglu_batch_f32,rsi,256,32,1024
    jmp .dense_down
.dense_swiglu_slow:
%endif
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]

.dense_down:
    ; Down + fused residual add directly into sx!
    mov rdi,[r13+DDW]
    mov rsi,[sup]
    mov rdx,[sx]
    mov ecx,1                       ; flags = add_res
    xor r8d,r8d
    xor r9d,r9d                     ; 1-warp/row (zero BAR.SYNC)
    call emit_fast_gemv
    jmp .next_layer

.moe:
    ; --- Sparse MoE FFN (e.g. Qwen3.5-35B-A3B & test_model.py) ---
    ; 1. Fused Router (256 rows) + Shared-Expert Gate (1 row) in ONE QMD for decode;
    ;    for prefill (batch >= 16), dispatch HMMA F32 GEMM for ROUTER!
%ifdef GSQ_MMQ
    cmp byte [gsq_wide],0
    je .router_default
    cmp qword [batch],4
    jae .moe_sep_router
.router_default:
%endif
    cmp qword [batch],16
    jae .moe_sep_router
%ifdef Q4_WIDE_MOE
.moe_router:
%endif
    mov rax,[r13+ROUTER]
    mov rbx,[r13+SROUTER]
    cmp dword [rax+tensor.type],0
    jne .moe_sep_router
    cmp dword [rbx+tensor.type],0
    jne .moe_sep_router
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w0 = ROUTER
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sroute]
    mov [args+0x10],r9              ; y0 = sroute
    mov r9d,[experts]
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov r10,[rbx+tensor.offset]
    add r10,r8
    mov [args+0x28],r10             ; w1 = SROUTER
    mov r10,[ssroute]
    mov [args+0x30],r10             ; y1 = ssroute
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[experts]
    inc rsi
    cmp qword [dim],2048
    jne .router_gemv
    cmp qword [batch],1
    je .router_b1
%ifdef GSQ_MMQ
    cmp byte [gsq_wide],0
    jne .router_single              ; short GSQ rows use the decode reduction
%endif
%ifdef Q4_WIDE_MOE
    cmp byte [body_group],0
    jne .router_single
%endif
    cmp byte [mtp_verify_snap],0
    je .router_gemv
    jmp .router_single              ; MTP verify: the per-token router below
.router_b1:
%ifdef SASS_SM120
%ifndef NO_D4_ROUTER_NORM_BF16
    ; D4 Cut 1: BF16 router, two rows per CTA (129 CTAs), with the top-8 rank folded in
    ; (-DD4_ROUTER_NO_RANK keeps k_router_rank256) and the post-attention norm folded in
    ; when the norm site above skipped k_norm_quant256 (-DD4_ROUTER_NO_NORM keeps it).
    call d4_router_ok
    test eax,eax
    jz .router_d4_skip
    imul rax,r12,1048576+4096
    add rax,[router_bf16_base]
    mov [args+0x00],rax             ; w0 = ROUTER (BF16)
    lea rcx,[rax+1048576]
    mov [args+0x28],rcx             ; w1 = SROUTER (BF16)
    mov esi,129
%ifndef D4_ROUTER_NO_RANK
%ifndef NO_D7_ROUTER_IN_MOE_GU
    ; D7 Cut 1: the router runs rank-free; MoE gate/up ranks in every routed CTA.
    mov byte [d7_gu_ranks],0
    call d7_gu_rank_ok
    test eax,eax
    jz .router_d4_rank_args
    mov byte [d7_gu_ranks],1
    mov dword [route_deferred],1
    jmp .router_d4_args_done
.router_d4_rank_args:
%endif
    ARG64_AT 0x38,[sids]
    ARG64_AT 0x40,[sprob]
    mov rax,[sk_ctr]
    add rax,0x3fc0
    mov [args+0x48],rax             ; self-resetting CTA counter (limit 128)
    mov dword [route_deferred],1
.router_d4_args_done:
%endif
    cmp byte [d4_norm_folded],0
    je .router_d4_plain
    mov byte [d4_norm_folded],0
    ARG64_AT 0x50,[sx]              ; 0x1b0 sx_va
    WEIGHT_VA 0x58,[r13+PN]         ; 0x1b8 norm_w_va
    ARG32_AT 0x60,[epsilon]         ; 0x1c0 eps
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [dim]
    divss xmm0,xmm1
    movss [args+0x64],xmm0          ; 0x1c4 inv_dim
    ARG64_AT 0x68,[imma_q]          ; 0x1c8
    ARG64_AT 0x70,[imma_sc]         ; 0x1d0
%ifdef D4_ROUTER_NO_RANK
    D8_ROUTER_NORM
    jmp .moe_topk
%else
%ifndef NO_D7_ROUTER_IN_MOE_GU
    cmp byte [d7_gu_ranks],0
    je .router_d4_norm_rank
    D8_ROUTER_NORM
    jmp .moe_gu
.router_d4_norm_rank:
%endif
%ifndef NO_D5_ROUTER_FAST
    ; D5 Cut 3: c0 lines 0x180 and 0x1c0 fetched at entry, not one after another.
    OP_EX k_router_norm_bf16_rank_pf,rsi,256,60,0x800
%else
    OP_EX k_router_norm_bf16_rank,rsi,256,58,0x800
%endif
    jmp .moe_gu
%endif
.router_d4_plain:
%ifdef D4_ROUTER_NO_RANK
    OP_EX k_router_bf16_gemv2048,rsi,256,50,1024
    jmp .moe_topk
%else
%ifndef NO_D7_ROUTER_IN_MOE_GU
    cmp byte [d7_gu_ranks],0
    je .router_d4_plain_rank
    OP_EX k_router_bf16_gemv2048,rsi,256,50,1024
    jmp .moe_gu
.router_d4_plain_rank:
%endif
    OP_EX k_router_bf16_rank,rsi,256,58,0x800
    jmp .moe_gu
%endif
.router_d4_skip:
%endif
%ifndef NO_D2_ROUTER
    ; D2 Cut 4: router GEMV + top-8 rank in one QMD (the rank256 route's gates).
    call d2_router_rank_ok
    test eax,eax
    jz .router_2048_plain
    ARG64_AT 0x38,[sids]
    ARG64_AT 0x40,[sprob]
    mov rax,[sk_ctr]
    add rax,0x3fc0
    mov [args+0x48],rax             ; self-resetting CTA counter
    mov dword [route_deferred],1
%ifndef NO_D2_NORMFOLD
    cmp byte [d2_norm_folded],0
    je .router_rank_plain
    mov byte [d2_norm_folded],0
    ARG64_AT 0x50,[sx]              ; 0x1b0 sx_va
    WEIGHT_VA 0x58,[r13+PN]         ; 0x1b8 norm_w_va
    ARG32_AT 0x60,[epsilon]         ; 0x1c0 eps
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [dim]
    divss xmm0,xmm1
    movss [args+0x64],xmm0          ; 0x1c4 inv_dim
    ARG64_AT 0x68,[imma_q]          ; 0x1c8
    ARG64_AT 0x70,[imma_sc]         ; 0x1d0
    OP_EX k_router_norm_gemv2048_rank,rsi,256,58,1024
    jmp .moe_gu
.router_rank_plain:
%endif
    OP_EX k_router_gemv2048_rank,rsi,256,48,1024
    jmp .moe_gu
.router_2048_plain:
%endif
%endif
%ifdef SASS_SM120
%ifndef NO_D3_ROUTER_FP16
    ; D3 Cut 1: the exact BF16 router copies (d3_prepare_router_bf16), two rows per CTA.
    mov rax,[router_bf16_base]
    test rax,rax
    jz .router_d3_f32
    imul rcx,r12,1048576+4096
    add rax,rcx
    lea rcx,[rax+1048576]
    cmp qword [experts],256
    jne .router_d3_f32
    mov [args+0x00],rax             ; w0 = ROUTER (BF16)
    mov [args+0x28],rcx             ; w1 = SROUTER (BF16)
    mov esi,129
    OP_EX k_router_bf16_gemv2048,rsi,256,50,1024
    jmp .moe_topk
.router_d3_f32:
%endif
%endif
.router_single:
    ; MTP verify repeats the decode kernel, which handles one token.
    mov rbx,[batch]
.router_next:
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[experts]
    inc rsi
    OP_EX k_router_gemv2048,rsi,256,40,1024
    mov eax,[dim]
    shl rax,2
    add [args+0x08],rax
    mov eax,[experts]
    shl rax,2
    add [args+0x10],rax
    add qword [args+0x30],4
    dec rbx
    jnz .router_next
    jmp .moe_topk
.router_gemv:
    OP_EX k_gemv_f32_4w,rsi,128,48,1024
    jmp .moe_topk

.moe_sep_router:
%ifdef SASS_SM120
%ifndef NO_P23_ROUTER_NOSK
    ; P23: router (FP16 copy x sx_norm_f16) and shared-expert gate row in one
    ; launch, no split-K: same sroute / ssroute bits as the two launches below.
    cmp byte [x_f16_ok],0
    je .moe_router_two
    test dword [batch],31
    jnz .moe_router_two
    cmp qword [dim],2048
    jne .moe_router_two
    mov rax,[r13+ROUTER]
    mov rbx,[r13+SROUTER]
    cmp dword [rax+tensor.type],0
    jne .moe_router_two
    cmp dword [rbx+tensor.type],0
    jne .moe_router_two
    cmp qword [rax+tensor.imma],0
    je .moe_router_two
    cmp dword [rax+tensor.n],256
    jne .moe_router_two
    cmp dword [rax+tensor.k],2048
    jne .moe_router_two
    cmp dword [rbx+tensor.n],1
    jne .moe_router_two
    cmp dword [rbx+tensor.k],2048
    jne .moe_router_two
    mov rdx,[rax+tensor.imma]
    ARG64_AT 0x00,[sroute]
    mov [args+0x08],rdx             ; W: FP16 rows
    ARG64_AT 0x10,[sx_norm_f16]
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    mov [args+0x18],rdx             ; w1 = SROUTER
    ARG64_AT 0x20,[sx_norm]
    ARG64_AT 0x28,[ssroute]
%ifdef P21_ROUTER_SK4
    mov dword [args+0x30],512       ; k_slice of the split-K launch it replaces
%else
    mov dword [args+0x30],256
%endif
    mov eax,[batch]
    shr eax,5
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x10000
    mov dword [k_smem_cfg],26
    mov dword [k_prefetch],4096
    mov edi,k_gemm_f16wx_hmma_router
    mov esi,9
    call launch_ex
    jmp .moe_topk
.moe_router_two:
%endif
%endif
    mov rdi,[r13+ROUTER]
    mov rsi,[sx_norm]
    mov rdx,[sroute]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+SROUTER]
    mov rsi,[sx_norm]
    mov rdx,[ssroute]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

.moe_topk:
    mov dword [route_deferred],0
%ifdef SASS_SM120
%ifndef NO_P22_BUCKET_FUSE
    mov dword [bk_fused],0
%endif
%endif
    cmp qword [experts],256
    ja .moe_topk_legacy
    cmp qword [topk],32
    ja .moe_topk_legacy
    ARG64_AT 0x00,[sroute]
    ARG64_AT 0x08,[sids]
    ARG64_AT 0x10,[sprob]
    ARG32_AT 0x18,[experts]
    ARG32_AT 0x1c,[topk]
    ARG32_AT 0x20,[expert_scale]
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp qword [batch],1
    jne .router_general
    cmp qword [experts],256
    jne .router_general
    cmp qword [topk],8
    jne .router_general
    cmp byte [use_imma],0
    je .router_general
    cmp dword [dim],1024
    jb .router_general
    test dword [dim],255
    jnz .router_general
    mov rax,[r13+EG]
    cmp dword [rax+tensor.type],12
    jne .router_general
    mov rax,[r13+EU]
    cmp dword [rax+tensor.type],12
    jne .router_general
    mov dword [route_deferred],1
    OP_EX k_router_rank256,32,256,40,1024
    jmp .moe_gu
.router_general:
%ifdef SASS_SM120
%ifndef NO_P22_BUCKET_FUSE
    ; P22: the router also builds the bucketing's block histogram when this layer
    ; takes the fast bucketing below (p22_bk_fused_ok mirrors its conditions).
    call p22_bk_fused_ok
    mov [bk_fused],eax
    test eax,eax
    jz .router_plain
    ARG64_AT 0x28,[bk_hist]
    OP_EX k_moe_router_topk_bkt,[batch],256,32,1024
    jmp .moe_gu
.router_plain:
%endif
%endif
%ifndef SASS_SM120
    ; One aligned row per warp. Other expert counts and layouts use the CTA.
    extern k_q4_moe_warp
%ifdef GSQ_MMQ
    cmp byte [gsq_wide],0
    jne .router_cta                 ; GSQ normalizes and scales in a different order
%endif
    cmp byte [is_qwen4],0
    je .router_cta
    cmp qword [experts],256
    jne .router_cta
    cmp qword [topk],8
    jne .router_cta
    test byte [args],15
    jnz .router_cta
    OP_EX k_q4_moe_warp,[batch],32,32,1024
    jmp .moe_gu
.router_cta:
%endif
    OP_EX k_moe_router_topk_256,[batch],256,32,1024
    jmp .moe_gu
.moe_topk_legacy:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    ARG 0,[sroute]
    ARG 1,[sids]
    ARG 2,[sprob]
    ARG 3,[experts]
    ARG 4,[topk]
    ARG 5,[expert_scale]
    OP k_moe_router_topk_sm86,1
.moe_gu:
%ifdef SASS_SM120
    mov byte [d2_shared_gu_done],0
%endif
    ; Check if Grouped MoE Tensor Core HMMA Prefill applies!
    ; Conditions: batch >= 16, experts <= 256, topk in [1..32],
    ;             EG & EU are Q4_K (12) or IQ4_XS (23), ED is Q5_K (13) or Q4_K (12),
    ;             ffwidth % 256 == 0, dim % 256 == 0.
%ifdef Q4_WIDE_MOE
    cmp byte [body_group],0
    jne .iq4_ready
%endif
    cmp qword [batch],16
    jb .moe_decode_gu
    cmp qword [experts],256
    ja .moe_decode_gu
    cmp qword [topk],1
    jb .moe_decode_gu
    cmp qword [topk],32
    ja .moe_decode_gu
    test dword [ffwidth],255
    jnz .moe_decode_gu
    test dword [dim],255
    jnz .moe_decode_gu
    mov rax,[r13+EG]
    mov rbx,[r13+EU]
    mov rcx,[r13+ED]
    mov edx,[rax+tensor.type]
    cmp edx,[rbx+tensor.type]
    jne .moe_decode_gu
    cmp edx,12
    je .moe_hmma_gu_ok
    cmp edx,13
    je .moe_hmma_gu_ok
    cmp edx,23
    jne .moe_decode_gu
.moe_hmma_gu_ok:
    cmp dword [rcx+tensor.type],13
    je .moe_hmma_down_ok
    cmp dword [rcx+tensor.type],12
    jne .moe_decode_gu
.moe_hmma_down_ok:

    ; === MILESTONE B2: Parallel Bucketing + Grouped MoE HMMA Prefill ===
    mov rbx,[batch]
    imul rbx,[topk]                 ; rbx = total_slots (preserved across OP_EX!)
%ifdef SASS_SM120
    cmp qword [experts],256
    ja .bk_legacy
    cmp rbx,16384
    ja .bk_legacy
    ; Zero-atomic deterministic 128-slot-block histogram -> scan -> 1-pass scatter
    lea rsi,[rbx+127]
    shr rsi,7                       ; nblk = ceil(total_slots / 128) (32 for 4096 slots!)
    push rsi                        ; save nblk
    mov dword [grid_y],1
    mov dword [grid_z],1
%ifndef NO_P22_BUCKET_FUSE
    cmp dword [bk_fused],0
    je .bk_p1
    ; P22: the router counted the blocks into bk_hist; p2z reads and zeroes it.
    ARG64_AT 0x00,[bk_hist]
    ARG64_AT 0x08,[s_exp_cnt]
    ARG64_AT 0x10,[s_exp_off]
    ARG32_AT 0x18,[experts]
    mov rax,[rsp]
    mov [args+0x1c],eax             ; nblk
    ARG64_AT 0x20,[sk_part]
    OP_EX k_moe_bucket_fast_p2z,1,256,32,2048
    jmp .bk_p3
.bk_p1:
%endif
    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[sk_part]
    mov [args+0x10],ebx
    OP_EX k_moe_bucket_fast_p1,rsi,128,32,1024

    ARG64_AT 0x00,[sk_part]
    ARG64_AT 0x08,[s_exp_cnt]
    ARG64_AT 0x10,[s_exp_off]
    ARG32_AT 0x18,[experts]
    mov rax,[rsp]
    mov [args+0x1c],eax             ; nblk
    OP_EX k_moe_bucket_fast_p2,1,256,32,2048
.bk_p3:

    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[sprob]
    ARG64_AT 0x10,[sk_part]
    ARG64_AT 0x18,[s_exp_off]
    ARG64_AT 0x20,[s_sorted_tok]
    ARG64_AT 0x28,[s_sorted_slot]
    ARG64_AT 0x30,[s_sorted_prob]
    mov [args+0x38],ebx             ; total_slots
    ARG32_AT 0x3c,[topk]
    mov rcx,[topk]
    xor eax,eax
    cmp rcx,2
    jb .bkf_magic_ok
    mov rax,0x100000000
    lea rax,[rax+rcx-1]
    xor edx,edx
    div rcx
.bkf_magic_ok:
    mov [args+0x40],eax             ; topk_magic
    pop rsi                         ; nblk
    OP_EX k_moe_bucket_fast_p3,rsi,128,40,1024
    jmp .bk_done
.bk_legacy:
%endif
    ; 2a-1. Parallel 1-warp/expert histogram -> s_exp_cnt
    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[s_exp_cnt]
    mov [args+0x10],ebx             ; total_slots
    ARG32_AT 0x14,[experts]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[experts]
    add rsi,3
    shr rsi,2                       ; ceil(experts / 4) CTAs (64 on 35B!)
    OP_EX k_moe_bucket_p1_cnt,rsi,128,32,1024

    ; 2a-2. 256-thread ping-pong Kogge-Stone exclusive prefix sum -> s_exp_off
    ARG64_AT 0x00,[s_exp_cnt]
    ARG64_AT 0x08,[s_exp_off]
    ARG32_AT 0x10,[experts]
    OP_EX k_moe_bucket_p2_scan,1,256,32,2048

    ; 2a-3. Parallel 1-warp/expert deterministic VOTE+POPC scatter
    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[sprob]
    ARG64_AT 0x10,[s_exp_cnt]
    ARG64_AT 0x18,[s_exp_off]
    ARG64_AT 0x20,[s_sorted_tok]
    ARG64_AT 0x28,[s_sorted_slot]
    ARG64_AT 0x30,[s_sorted_prob]
    mov [args+0x38],ebx             ; total_slots
    ARG32_AT 0x3c,[experts]
    ARG32_AT 0x40,[topk]
    mov rcx,[topk]
    xor eax,eax
    cmp rcx,2
    jb .bk_magic_ok
    mov rax,0x100000000
    lea rax,[rax+rcx-1]
    xor edx,edx
    div rcx
.bk_magic_ok:
    mov [args+0x44],eax             ; topk_magic
    mov rsi,[experts]
    add rsi,3
    shr rsi,2
    OP_EX k_moe_bucket_p3_scatter,rsi,128,48,1024
.bk_done:

    ; Grouped Gate and Up share one CTA and a 16 KiB FP32 gate tile.
    mov r8,[weights]
    mov rbx,[r13+EG]
    ARG64_AT 0x00,[sup]
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9
    ARG64_AT 0x10,[sx_norm]
    WEIGHT_VA 0x18,[r13+EU]
    ARG64_AT 0x20,[s_exp_cnt]
    ARG64_AT 0x28,[s_exp_off]
    ARG64_AT 0x30,[s_sorted_tok]
    ARG32_AT 0x38,[ffwidth]
    ARG32_AT 0x3c,[dim]
    mov r9,[rbx+tensor.row]
    mov [args+0x40],r9d
    mov eax,[batch]
    imul eax,[topk]
    shr eax,6
    add eax,[experts]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],256
%ifdef SASS_SM120
    mov dword [k_regs],126          ; max R125 -> 126+2=128 -> 2 CTAs/SM (+100% occ!)
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x8000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    mov rsi,[ffwidth]
    shr rsi,6
    mov edi,k_moe_grouped_q4k_hmma
    mov eax,k_moe_grouped_q5k_gu_hmma
    cmp dword [rbx+tensor.type],13
    cmove edi,eax
    mov eax,k_moe_grouped_iq4xs_hmma
    cmp dword [rbx+tensor.type],23
    cmove edi,eax
%ifdef SASS_SM120
%ifndef NO_MOE_Q4K_128
    ; Q4_K: 32-token passes, 32 rows of Gate and Up per CTA, 5 CTAs/SM.
    cmp dword [rbx+tensor.type],12
    jne .moe_gu_hmma_go
    mov dword [k_block_x],128
    mov dword [k_regs],92
    mov dword [k_shmem],0x3000
    mov rsi,[ffwidth]
    shr rsi,5
    mov edi,k_moe_grouped_q4k_hmma_sm120
%ifndef NO_P21_MOE_FP16X
    ; P21: FP16 sx_norm in, FP16 sup out, 6 CTAs/SM in the 100 KiB carveout.
    cmp byte [x_f16_ok],0
    je .moe_gu_hmma_go
    mov rax,[sx_norm_f16]
    mov [args+0x10],rax
    mov dword [k_regs],78
    mov dword [k_shmem],0x3800
    mov dword [k_smem_cfg],17
%ifndef NO_P22_MOE_SMEM5
    mov dword [k_shmem],0x2880      ; P22: one B tile + CTA record -> 5 CTAs/SM at 64 KiB
%endif
%ifdef P22_MOE_CFG21
    mov dword [k_smem_cfg],21
%endif
    mov edi,k_moe_grouped_q4k_hmma_sm120_f16
%endif
%endif
%endif
.moe_gu_hmma_go:
    call launch_ex

    ; 2d. Grouped Down Q5_K HMMA + Prob + Scatter -> s_moe_out
    mov r8,[weights]
    mov rcx,[r13+ED]
    ARG64_AT 0x00,[s_moe_out]
    mov r9,[rcx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9
    ARG64_AT 0x10,[sup]
    ARG64_AT 0x18,[s_sorted_slot]
    ARG64_AT 0x20,[s_exp_cnt]
    ARG64_AT 0x28,[s_exp_off]
    ARG64_AT 0x30,[s_sorted_prob]
    ARG32_AT 0x38,[dim]
    ARG32_AT 0x3c,[ffwidth]
    mov r9,[rcx+tensor.row]
    mov [args+0x40],r9d
    mov eax,[batch]
    imul eax,[topk]
    shr eax,6
    add eax,[experts]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],126          ; max R125 -> 126+2=128 -> 4 CTAs/SM (+33% occ!)
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    mov rsi,[dim]
    shr rsi,6
    mov edi,k_moe_grouped_q5k_hmma
    mov eax,k_moe_grouped_q4k_down_hmma
%ifdef SASS_SM120
%ifndef NO_MOE_Q5K_128
    ; 32-token passes, 5 CTAs/SM.
    mov dword [k_regs],92
    mov dword [k_shmem],0x3000
    mov edi,k_moe_grouped_q5k_hmma_sm120
    mov eax,k_moe_grouped_q4k_down_hmma_sm120
%ifndef NO_P21_MOE_FP16X
    ; P21: the Gate/Up kernel above wrote sup in FP16 when it ran on sx_norm_f16
    ; (Q4_K Gate/Up only).
    cmp byte [x_f16_ok],0
    je .moe_dn_f32
    mov rdx,[r13+EG]
    cmp dword [rdx+tensor.type],12
    jne .moe_dn_f32
    mov dword [k_regs],78
    mov dword [k_shmem],0x3800
    mov dword [k_smem_cfg],26
%ifndef NO_P22_MOE_SMEM5
    mov dword [k_shmem],0x2880      ; P22: 5 CTAs/SM with 64 KiB of L1, as Gate/Up
%ifndef P22_MOE_DN_CFG26
    mov dword [k_smem_cfg],17
%endif
%endif
%ifdef P22_MOE_CFG21
    mov dword [k_smem_cfg],21
%endif
    mov edi,k_moe_grouped_q5k_hmma_sm120_f16
    mov eax,k_moe_grouped_q4k_down_hmma_sm120_f16
.moe_dn_f32:
%endif
%endif
%endif
    cmp dword [rcx+tensor.type],12
    cmove edi,eax
    call launch_ex

    ; 2e. Deterministic 128-bit Vectorized Scatter-Add: sx += (or = for Qwen4) sum_r s_moe_out[b*topk+r]
    ARG64_AT 0x00,[sx]
    ARG64_AT 0x08,[s_moe_out]
    ARG32_AT 0x10,[dim]
    ARG32_AT 0x14,[topk]
    movzx eax,byte [is_qwen4]
    mov [args+0x18],eax
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,511
    shr rsi,9
%ifdef SASS_SM120
%ifndef NO_P20_BUCKET_DELTA
    cmp qword [topk],8
    jne .scatter_any
    OP_EX k_moe_scatter_add_t8,rsi,128,64,0x400
    jmp .moe_shared
.scatter_any:
%endif
%endif
    OP_EX k_moe_scatter_add,rsi,128,32,0x400
    jmp .moe_shared

.moe_decode_gu:
%ifdef GSQ_MMQ
    call gsq_can_group
    test eax,eax
    jnz .can_group_gu
    ; Batch == 1 IQ1_M Gate+Up: use exact DP4A k_gsq_gu16_iq1m (matches vec_dot_iq1_m_q8_1)
    cmp byte [gsq_iq],0
    je .indexed_gu
    cmp qword [batch],1
    jne .indexed_gu
    cmp qword [experts],256
    jne .indexed_gu
    cmp qword [topk],8
    jne .indexed_gu
    cmp qword [dim],2048
    jne .indexed_gu
    cmp qword [ffwidth],512
    jne .indexed_gu
    mov rdx,[r13+EG]
    mov rcx,[r13+EU]
    cmp dword [rdx+tensor.type],29
    jne .indexed_gu
    cmp dword [rcx+tensor.type],29
    jne .indexed_gu
    call gsq_bucket
    call gsq_group_iq1m
    jmp .moe_down
.can_group_gu:
    mov rdx,[r13+EG]
    mov rcx,[r13+EU]
    mov eax,[rdx+tensor.type]
    cmp eax,[rcx+tensor.type]
    jne .check_group_down
    cmp eax,29
    jne .try_group_iq
    call gsq_bucket
    call gsq_group_iq1m
    jmp .moe_down
.try_group_iq:
    cmp byte [mtp_verify_snap],0
    jne .gu_shape
    ; Match llama.cpp get_mmvq_mmid_max_batch_turing_plus on SM86:
    ; IQ3_S (21): grouped >= 7; IQ3_XXS (18), IQ2_S (22): >= 8; IQ2_XXS/XS: >= 9.
    mov ecx,9
    mov r8d,7
    cmp eax,21
    cmove ecx,r8d
    mov r8d,8
    cmp eax,18
    cmove ecx,r8d
    cmp eax,22
    cmove ecx,r8d
    cmp [batch],rcx
    jb .check_group_down
.gu_shape:
    sub eax,16
    cmp eax,6
    ja .check_group_down
    cmp dword [gsq_gu_table+rax*4],0
    je .check_group_down
    call gsq_bucket
    call gsq_group_gu
    jmp .moe_down
.check_group_down:
    mov rdx,[r13+ED]
    mov eax,[rdx+tensor.type]
    cmp byte [mtp_verify_snap],0
    jne .bucket_down_shape
    mov ecx,9
    mov r8d,7
    cmp eax,21
    cmove ecx,r8d
    mov r8d,8
    cmp eax,18
    cmove ecx,r8d
    cmp eax,22
    cmove ecx,r8d
    cmp [batch],rcx
    jb .indexed_gu
.bucket_down_shape:
    sub eax,16
    cmp eax,6
    ja .indexed_gu
    cmp dword [gsq_down_table+rax*4],0
    je .indexed_gu
    call gsq_bucket
.indexed_gu:
%endif
    ; 2. Routed Experts Gate + Up + SwiGLU (parallel grid_y = topk!)
    mov rax,[r13+EG]
    mov rbx,[r13+EU]
    cmp dword [rax+tensor.type],23
    jne .moe_chk_q4k
    cmp dword [rbx+tensor.type],23
    jne .moe_chk_q4k
%ifdef Q4_MOE_WALK
    ; One 8-byte descriptor per route in the idle 4 KiB histogram.
    ; Four routes per CTA. Recover the token index with a logical shift.
    mov rcx,[batch]
    sub rcx,3                      ; leave two-row MTP verification on the scalar path
    cmp rcx,12
    ja .iq4_scalar
    mov rcx,[topk]
    cmp rcx,4
    jb .iq4_scalar
    cmp rcx,16
    ja .iq4_scalar
    lea rdx,[rcx-1]
    test rcx,rdx
    jnz .iq4_scalar
    cmp rcx,[experts]
    ja .iq4_scalar
    cmp qword [experts],256
    ja .iq4_scalar
    mov r8,[dim]
    test r8,r8
    jz .iq4_scalar
    test r8d,255
    jnz .iq4_scalar
    mov r9,[ffwidth]
    test r9,r9
    jz .iq4_scalar
    mov r10,[experts]
    mov r11,r8
    shr r11,8
    imul r11,136
%macro IQ4_SHAPE 1
    cmp [%1+tensor.k],r8d
    jne .iq4_scalar
    cmp [%1+tensor.n],r9d
    jne .iq4_scalar
    cmp [%1+tensor.experts],r10d
    jne .iq4_scalar
    cmp [%1+tensor.row],r11
    jne .iq4_scalar
%endmacro
    IQ4_SHAPE rax
    IQ4_SHAPE rbx
%unmacro IQ4_SHAPE 1

%ifdef Q4_WIDE_MOE
.iq4_ready:
%endif
    extern k_q4_moe_group, k_q4_moe_iq4xs_walk
    mov rbx,[batch]
    imul ebx,[topk]
    mov dword [grid_y],1
    mov dword [grid_z],1
    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[s_exp_cnt]
    mov [args+0x10],ebx
    mov esi,ebx
    shr esi,2
%ifdef Q4_MOE_X4
    ; One extra CTA per 512 floats, rounded up to a whole grid row.
    ; The prefill scatter buffer is idle until the walk completes.
    mov [args+0x14],esi
    mov rax,[batch]
    imul rax,[dim]
    shr rax,2
    mov [args+0x18],eax
    dec rax
    shr rax,7
    xor edx,edx
    div esi
    add eax,2
    mov [grid_y],eax
    ARG64_AT 0x20,[sx_norm]
    ARG64_AT 0x28,[s_moe_out]
%endif
    OP_EX k_q4_moe_group,rsi,128,32,1024
    ARG64_AT 0x00,[s_exp_cnt]
    mov [args+0x08],ebx
    ARG32_AT 0x0c,[ffwidth]
    WEIGHT_VA 0x10,[r13+EG]
    WEIGHT_VA 0x18,[r13+EU]
%ifdef Q4_MOE_X4
    ARG64_AT 0x20,[s_moe_out]
%else
    ARG64_AT 0x20,[sx_norm]
%endif
    ARG64_AT 0x28,[sup]
    shr ebx,2
    mov [grid_y],ebx
    bsf eax,[topk]
    mov [args+0x30],eax
    ARG32_AT 0x34,[dim]
    mov rax,[r13+EG]
    mov eax,[rax+tensor.row]
    mov [args+0x38],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
    OP_EX k_q4_moe_iq4xs_walk,rsi,128,96,1024
    mov eax,[batch]
    mov [grid_y],eax
    jmp .moe_down
.iq4_scalar:
%endif
    ; Fast 4-warp/CTA IQ4_XS Gate+Up+SwiGLU (reads sx_norm ONCE!)
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_gate
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9              ; w_up
    mov r9,[rax+tensor.row]
    mov [args+0x30],r9d
    ARG64_AT 0x10,[sx_norm]
    ARG64_AT 0x18,[sup]
    ARG64_AT 0x20,[sids]
    ARG32_AT 0x28,[ffwidth]
    ARG32_AT 0x2c,[dim]
    ARG32_AT 0x34,[topk]
    mov eax,[topk]
    mov [grid_y],eax
    mov eax,[batch]
    mov [grid_z],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
%ifdef SASS_SM120
    OP_EX k_moe_gate_up_swiglu_iq4xs_pairs,rsi,128,64,0x900
%else
    OP_EX k_moe_gate_up_swiglu_iq4xs,rsi,128,64,1024
%endif
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    jmp .moe_down
.moe_chk_q4k:
    cmp dword [rax+tensor.type],12
    jne .moe_legacy_gu
    cmp dword [rbx+tensor.type],12
    jne .moe_legacy_gu
    cmp byte [use_imma],0
    je .gu_float
    cmp qword [batch],1
    jne .gu_float
    cmp dword [dim],1024
    jb .gu_float
    test dword [dim],255
    jnz .gu_float
    mov rdi,[sx_norm]
    mov ecx,[dim]
    call emit_decode_quant
    ARG64_AT 0x00,[sup]
    WEIGHT_VA 0x08,[r13+EG]
    ARG64_AT 0x10,[imma_q]
    ARG32_AT 0x18,[ffwidth]
    ARG32_AT 0x1c,[dim]
    mov rax,[r13+EG]
    ARG32_AT 0x20,[rax+tensor.row]
    WEIGHT_VA 0x28,[r13+EU]
    ARG64_AT 0x30,[imma_sc]
    ARG64_AT 0x38,[sids]
    mov eax,[topk]
    mov [grid_y],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
    mov edi,k_moe_gate_up_dp4a
    cmp dword [route_deferred],0
    je .emit_quant_gu
    ARG64_AT 0x40,[sprob]
    ARG32_AT 0x48,[expert_scale]
    mov edi,k_moe_gate_up_dp4a_softmax
%ifdef SASS_SM120
%ifndef NO_D2_MOE_GU_SH
    ; D2 Cut 3: shared Q8_0 gate+up+SwiGLU runs as grid_y row 8 of the routed GU QMD.
    cmp qword [topk],8
    jne .emit_quant_gu
    cmp qword [dim],2048
    jne .emit_quant_gu
    mov rax,[ffwidth]
    cmp rax,[sharedwidth]
    jne .emit_quant_gu
    mov rax,[r13+SG]
    test rax,rax
    jz .emit_quant_gu
    cmp dword [rax+tensor.type],8
    jne .emit_quant_gu
    mov rcx,[rax+tensor.imma]
    test rcx,rcx
    jz .emit_quant_gu
    mov rbx,[r13+SU]
    test rbx,rbx
    jz .emit_quant_gu
    cmp dword [rbx+tensor.type],8
    jne .emit_quant_gu
    mov rdx,[rbx+tensor.imma]
    test rdx,rdx
    jz .emit_quant_gu
    mov eax,[rax+tensor.row]
    mov [args+0x68],eax             ; 0x1c8 sg_row_stride
    ARG64_AT 0x50,[sgate]           ; 0x1b0 sgate_va
    mov [args+0x58],rcx             ; 0x1b8 w_sg_va
    mov [args+0x60],rdx             ; 0x1c0 w_su_va
    mov dword [grid_y],9
    mov edi,k_moe_gu_shared_dp4a_softmax
    mov byte [d2_shared_gu_done],1
%ifndef NO_D5_MOE_GU_BALANCED
    ; D5 Cut 1: shared expert first (ctaid_y 0, 1; K split over a warp pair), routed y 2..9.
    test qword [ffwidth],3
    jnz .gu_no_bal
    mov dword [grid_y],10
%ifndef NO_D7_MOE_Q5K_DP4A
    ; D7 Cut 2: 32 rows per 1024-thread CTA; sup leaves as Q8_1 (int8 at [sup], (d, sum/4)
    ; per 32-row block at [sup] + D7_SUP_DS_OFF) for the DP4A Q5_K MoE down.
    mov byte [d7_q8_sup],0
    call d7_q8_down_ok
    test eax,eax
    jz .gu_q8_no
    mov byte [d7_q8_sup],1
    mov rax,[sup]
    mov [args+0x78],rax             ; 0x1d8 sup_q8_va
    add rax,D7_SUP_DS_OFF
    mov [args+0x80],rax             ; 0x1e0 sup_ds_va
    mov rsi,[ffwidth]
    shr rsi,5                       ; M / 32 CTAs (M % 32 == 0: d7_q8_down_ok)
%ifndef NO_D7_ROUTER_IN_MOE_GU
    cmp byte [d7_gu_ranks],0
    je .gu_q8_plain
    mov byte [d7_gu_ranks],0
    ARG64_AT 0x70,[sroute]          ; 0x1d0 sroute_va: the routed CTAs rank it
    OP_EX k_moe_gu_q8out_rank,rsi,1024,60,0x2000
    mov dword [grid_y],1
    jmp .moe_down
.gu_q8_plain:
%endif
    OP_EX k_moe_gu_q8out,rsi,1024,60,0x2000
    mov dword [grid_y],1
    jmp .moe_down
.gu_q8_no:
%endif
%ifndef NO_D7_ROUTER_IN_MOE_GU
    cmp byte [d7_gu_ranks],0
    je .gu_bal_plain
    mov byte [d7_gu_ranks],0
    ARG64_AT 0x70,[sroute]          ; 0x1d0 sroute_va: the routed CTAs rank it
    OP_EX k_moe_gu_shared_dp4a_bal_rank,rsi,128,60,0x800
    mov dword [grid_y],1
    jmp .moe_down
.gu_bal_plain:
%endif
    OP_EX k_moe_gu_shared_dp4a_bal,rsi,128,60,1024
    mov dword [grid_y],1
    jmp .moe_down
.gu_no_bal:
%endif
%ifndef NO_D4_MOE_GU_L1P2
    ; D4 Cut 5: routed rows in two register slots (Gate, Up, X), X a plain per-lane LDG.
    OP_EX k_moe_gu_shared_dp4a_l1p2,rsi,128,60,1024
    mov dword [grid_y],1
    jmp .moe_down
%endif
%ifndef NO_D3_MOE_GU_SMEM
    ; D3 Cut 5: routed rows take X from SMEM, Gate and Up two superblocks ahead (dim == 2048).
    OP_EX k_moe_gu_shared_dp4a_smem,rsi,128,70,0xc00
    mov dword [grid_y],1
    jmp .moe_down
%endif
%endif
%endif
.emit_quant_gu:
%ifdef SASS_SM120
    OP_EX edi,rsi,128,52,1024
%else
    OP_EX edi,rsi,128,56,1024
%endif
    mov dword [grid_y],1
    jmp .moe_down
.gu_float:
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_gate
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9              ; w_up
    mov r9,[rax+tensor.row]
    mov [args+0x30],r9d
    ARG64_AT 0x10,[sx_norm]
    ARG64_AT 0x18,[sup]
    ARG64_AT 0x20,[sids]
    ARG32_AT 0x28,[ffwidth]
    ARG32_AT 0x2c,[dim]
    ARG32_AT 0x34,[topk]
    mov eax,[topk]
    mov [grid_y],eax
    mov eax,[batch]
    mov [grid_z],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
    OP_EX k_moe_gate_up_swiglu_q4k,rsi,128,64,1024
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    jmp .moe_down

.moe_legacy_gu:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rdx,[r13+EU]
    mov rcx,[r13+EG]
    mov eax,[rdx+tensor.type]
    cmp eax,[rcx+tensor.type]
    jne .mixed_gate_up
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args+80],rax
%ifdef GSQ_MMQ
    mov rsi,[sx_norm]
    mov ecx,[dim]
    mov rdx,[r13+EG]
    call gsq_expert_input
    mov r10,rsi
    GEMV [r13+EG],r10,[sup],[topk],1,1,expert_gate_up_types
%else
    GEMV [r13+EG],[sx_norm],[sup],[topk],1,1,expert_gate_up_types
%endif
    jmp .moe_down
.mixed_gate_up:
    GEMV [r13+EG],[sx_norm],[sgate],[topk],1,1
    GEMV [r13+EU],[sx_norm],[sup],[topk],1,1
    mov rax,[ffwidth]
    imul rax,[topk]
    mov [temp],rax
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]

.moe_down:
    ; 3. Routed Experts Down + Weighted Accumulate directly into sx!
    mov rax,[r13+ED]
    cmp dword [rax+tensor.type],13
    je .moe_down_fast
    cmp dword [rax+tensor.type],12
    jne .moe_legacy_down
.moe_down_fast:
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_down (Q5_K or Q4_K)
    mov r9,[rax+tensor.row]
    mov [args+0x30],r9d
    ARG64_AT 0x08,[sup]
    ARG64_AT 0x10,[sx]              ; add_res=1 directly into sx!
    ARG64_AT 0x18,[sids]
    ARG64_AT 0x20,[sprob]
    ARG32_AT 0x28,[dim]
    ARG32_AT 0x2c,[ffwidth]
    ARG32_AT 0x34,[topk]
    mov dword [args+0x38],1         ; add_res = 1!
    cmp byte [is_qwen4],0
    je .moe_down_res_ok
    mov dword [args+0x38],0         ; Qwen4: write routed output cleanly to sx
%ifdef Q4_DOWN_WINDOWS
    ; At B13 the second window has only one token on its second pass.
    mov rax,[batch]
    sub rax,9
    cmp rax,6
    ja .down_no_window
    cmp eax,13-9
    je .down_no_window
    cmp qword [dim],2048
    jne .down_no_window
    cmp qword [ffwidth],512
    jne .down_no_window
    cmp qword [experts],256
    jne .down_no_window
    cmp qword [topk],8
    jne .down_no_window
    mov rcx,[r13+ED]
    cmp dword [rcx+tensor.type],12
    jne .down_no_window
    cmp dword [rcx+tensor.k],512
    jne .down_no_window
    cmp dword [rcx+tensor.n],2048
    jne .down_no_window
    cmp dword [rcx+tensor.experts],256
    jne .down_no_window
    cmp qword [rcx+tensor.row],288
    jne .down_no_window
    test byte [args],15
    jnz .down_no_window
    test byte [args+8],15
    jnz .down_no_window
    test byte [args+16],7
    jnz .down_no_window
    extern k_q4_down_window
    ARG32_AT 0x3c,[batch]
    mov dword [grid_y],2
    mov dword [grid_z],1
    OP_EX k_q4_down_window,512,256,64,1024
    mov eax,[batch]
    mov [grid_y],eax
    jmp .moe_shared
.down_no_window:
%endif
.moe_down_res_ok:
%ifdef SASS_SM120
%ifndef NO_D2_MOE_DOWN_SH
    ; D2 Cut 2: shared-expert down rides the routed down QMD (sgate is ready: Cut 3).
    cmp byte [d2_shared_gu_done],0
    je .moe_down_plain
    cmp qword [batch],1
    jne .moe_down_plain
    cmp byte [is_qwen4],0
    jne .moe_down_plain
    mov rcx,[r13+ED]
    cmp dword [rcx+tensor.type],13
    jne .moe_down_plain
    cmp qword [ffwidth],512
    jne .moe_down_plain
    cmp qword [topk],32
    ja .moe_down_plain
    mov rcx,[r13+SD]
    test rcx,rcx
    jz .moe_down_plain
    cmp dword [rcx+tensor.type],8
    jne .moe_down_plain
    cmp dword [rcx+tensor.k],512
    jne .moe_down_plain
    mov eax,[rcx+tensor.n]
    cmp eax,[dim]
    jne .moe_down_plain
    mov rdx,[rcx+tensor.imma]
    test rdx,rdx
    jz .moe_down_plain
    mov eax,[rcx+tensor.row]
    cmp eax,544
    jne .moe_down_plain
    mov [args+0x58],eax             ; 0x1b8 sd_row_stride
    mov [args+0x48],rdx             ; 0x1a8 w_sd_va (planar)
    ARG64_AT 0x40,[sgate]           ; 0x1a0
    ARG64_AT 0x50,[ssroute]         ; 0x1b0
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,3
    shr rsi,2
%ifndef NO_D4_MOE_DOWN_2W
    ; D4 Cut 3: topk == 8, N == 2048: two warps per row (ranks 0..3 / 4..7), 1024 CTAs.
    cmp qword [topk],8
    jne .moe_down_sh_no2w
    cmp qword [dim],2048
    jne .moe_down_sh_no2w
%ifndef NO_D7_MOE_Q5K_DP4A
    ; D7 Cut 2: sup arrived as Q8_1 (k_moe_gu_q8out): Q5_K x Q8_1 DP4A down.
    cmp byte [d7_q8_sup],0
    je .moe_down_f32
    mov byte [d7_q8_sup],0
    mov rax,[sup]
    add rax,D7_SUP_DS_OFF
    mov [args+0x60],rax             ; 0x1c0 xd_va (sup_ds); 0x168 x_va = sup_q8
    mov esi,1024
%ifndef NO_D8_ROUTER_FAST
    ; D8 Cut 1: shared expert's row loads after the routed experts', Q5_K loads .EF.
    OP_EX k_moe_down_q5k_q8_shared_2w_ef,rsi,128,62,0x800
%else
    OP_EX k_moe_down_q5k_q8_shared_2w,rsi,128,62,0x800
%endif
    jmp .moe_down_sh_end
.moe_down_f32:
%endif
%ifndef NO_D5_MOE_DOWN_4W
    ; D5 Cut 2: four warps per row (two ranks each, warps 2/3 the shared halves), 2048 CTAs.
    mov esi,2048
    OP_EX k_moe_down_q5k_shared_4w,rsi,128,46,0x800
    jmp .moe_down_sh_end
%endif
    mov esi,1024
    OP_EX k_moe_down_q5k_shared_2w,rsi,128,62,0x800
    jmp .moe_down_sh_end
.moe_down_sh_no2w:
%endif
%ifndef NO_D3_MOE_DOWN_4W
    ; D3 Cut 4: topk == 8: ranks unrolled, three experts' rows in flight per warp.
    cmp qword [topk],8
    jne .moe_down_sh_d2
    OP_EX k_moe_down_q5k_shared_pf,rsi,128,124,1024
    jmp .moe_down_sh_done
.moe_down_sh_d2:
%endif
    OP_EX k_moe_down_q5k_shared_accum,rsi,128,90,1024
%ifndef NO_D3_MOE_DOWN_4W
.moe_down_sh_done:
%endif
%ifndef NO_D4_MOE_DOWN_2W
.moe_down_sh_end:
%endif
    mov byte [d2_shared_gu_done],0
    jmp .next_layer
.moe_down_plain:
%endif
%endif
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,3
    shr rsi,2
    mov rcx,[r13+ED]
    mov edi,k_moe_down_q5k_accum
    mov eax,k_moe_down_q4k_accum
    cmp dword [rcx+tensor.type],12
    cmove edi,eax
%ifdef SASS_SM120
    OP_EX edi,rsi,128,62,1024
%else
%ifdef Q4_DOWN_PAIR
    jne .down_selected              ; cmove preserves the Q4_K type check
    cmp byte [is_qwen4],0
    je .down_selected               ; only Qwen4 writes sx without a residual
    mov rax,[batch]
    sub rax,2
    cmp rax,6                       ; unsigned: only batches 2..8
    ja .down_selected
    cmp qword [experts],256
    jne .down_selected
    cmp dword [rcx+tensor.experts],256
    jne .down_selected
    cmp qword [topk],8
    jne .down_selected
    cmp qword [dim],2048
    jne .down_selected
    cmp qword [ffwidth],512
    jne .down_selected
    cmp dword [rcx+tensor.n],2048
    jne .down_selected
    cmp dword [rcx+tensor.k],512
    jne .down_selected
    cmp qword [rcx+tensor.row],288
    jne .down_selected
    test byte [args+0x00],15        ; effective ED address, including tensor offset
    jnz .down_selected
    mov edi,k_q4_down_pair
    shr rsi,1                       ; four warps, eight rows per CTA
.down_selected:
%endif
    OP_EX edi,rsi,128,64,1024
%endif
    jmp .moe_shared

.moe_legacy_down:
%ifdef GSQ_MMQ
    mov rdx,[r13+ED]
    mov eax,[rdx+tensor.type]
    cmp byte [mtp_verify_snap],0
    jne .down_shape
    mov ecx,9
    mov r8d,7
    cmp eax,21
    cmove ecx,r8d
    mov r8d,8
    cmp eax,18
    cmove ecx,r8d
    cmp eax,22
    cmove ecx,r8d
    cmp [batch],rcx
    jb .indexed_down
.down_shape:
    sub eax,16
    cmp eax,6
    ja .indexed_down
    cmp dword [gsq_down_table+rax*4],0
    je .indexed_down
    call gsq_can_group
    test eax,eax
    jz .indexed_down
    call gsq_group_down
    jmp .moe_shared
.indexed_down:
%endif
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    ARG 10,[sprob]
    cmp byte [is_qwen4],0
    je .moe_leg_add
%ifdef GSQ_MMQ
    mov rsi,[sup]
    mov ecx,[ffwidth]
    imul ecx,[topk]
    mov rdx,[r13+ED]
    call gsq_expert_input
    mov r10,rsi
    GEMV [r13+ED],r10,[sx],[topk],[topk],1,expert_down_types
%else
    GEMV [r13+ED],[sup],[sx],[topk],[topk],1,expert_down_types
%endif
    jmp .moe_shared
.moe_leg_add:
    GEMV [r13+ED],[sup],[srouted],[topk],[topk],1,expert_down_types
    mov rcx,[dim]
    imul rcx,[batch]
    mov rdi,[sx]
    mov rsi,[srouted]
    mov rdx,[sx]
    call emit_vec_add

.moe_shared:
%ifdef Q4_WIDE_MOE
    cmp byte [body_group],0
    je .shared_start
    BODY_SPLIT shared
.moe_one_shared:
    mov qword [decode_q_input],0
.shared_start:
%endif
%ifdef PROFILE_QMD
    mov dword [profile_group],0x80000000
%endif
%ifdef SASS_SM120
    cmp byte [d2_shared_gu_done],0
    je .sh_run_gu
    mov byte [d2_shared_gu_done],0
    jmp .sh_down
.sh_run_gu:
%endif
    ; 4. Shared Expert Gate + Up + SwiGLU -> sgate
%ifdef GSQ_MMQ
    cmp byte [gsq_iq],0
    jne .sh_legacy_gu
%endif
    cmp qword [batch],16
    jae .sh_legacy_gu               ; Use HMMA Tensor Core GEMM for prefill!
    mov rax,[r13+SG]
    mov rbx,[r13+SU]
    cmp dword [rax+tensor.type],8
    jne .sh_legacy_gu
    cmp dword [rbx+tensor.type],8
    jne .sh_legacy_gu
    test dword [dim],255
    jnz .sh_legacy_gu
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9
    mov r9,[rax+tensor.row]
    mov [args+0x20],r9d
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x28],r9
    ARG64_AT 0x08,[sx_norm]
    ARG64_AT 0x10,[sgate]
    ARG32_AT 0x18,[sharedwidth]
    ARG32_AT 0x1c,[dim]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    cmp qword [batch],1
    jne .sh_float
    cmp dword [dim],2048
    jne .sh_float
    mov rax,[sx_norm]
    cmp rax,[decode_q_input]
    jne .sh_float
    mov rax,[r13+SG]
    mov rax,[rax+tensor.imma]
    test rax,rax
    jz .sh_float
    mov [args+0x00],rax
    ARG64_AT 0x28,[rbx+tensor.imma]
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    OP_EX k_shared_gu_q8_dp4a,[sharedwidth],128,48,1024
    jmp .sh_down
.sh_float:
    ; 4-warp/row for sharedwidth=512 (2048 warps = 25 warps/SM) when dim>=1024!
    cmp qword [dim],1024
    jb .sh_gu_1w
    OP_EX k_gemv_q8_swiglu_4w,[sharedwidth],128,64,1024
    jmp .sh_down
.sh_gu_1w:
    mov rsi,[sharedwidth]
    add rsi,3
    shr rsi,2
    OP_EX k_gemv_q8_swiglu_1w,rsi,128,64,1024
    jmp .sh_down

.sh_legacy_gu:
%ifdef SASS_SM120
%ifndef NO_P20_SHARED_GU
    ; P20: Gate and Up as one M = 2 S GEMM into sup ([B, Gate | Up]), then SwiGLU
    ; packed straight to the down projection's Q8_0 input.
    call p20_sgu_ok
    test rax,rax
    jz .sh_gu_sep
    mov rsi,[r13+SG]
    mov ecx,[sharedwidth]
    add ecx,ecx
    mov rdx,[sup]
    mov byte [p20_force],2
    call p20_pair_gemm_force
    mov rax,[sgate]
    mov [imma_input],rax            ; the down GEMM's x: packed below, sgate stays unwritten
    mov qword [kq_ss_input],0
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    ARG64_AT 0x10,[sup]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x18],rax
    ARG32_AT 0x20,[sharedwidth]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,[batch]
    add esi,127
    and esi,-128
    OP_EX k_swiglu_quant_q8_batch,rsi,256,32,1024
    mov eax,[batch]
    mov [grid_y],eax
    jmp .sh_down
.sh_gu_sep:
%endif
%endif
%ifdef GSQ_MMQ
%ifndef SASS_SM120
    cmp byte [gsq_iq],0
    je .sh_gu_plain
    cmp qword [batch],16
    je .sh_gu_tile
    cmp byte [gsq_wide],0
    je .sh_gu_plain
    cmp qword [batch],9
    jb .sh_gu_plain
    cmp qword [batch],16
    ja .sh_gu_plain
.sh_gu_tile:
    cmp qword [dim],2048
    jne .sh_gu_plain
    cmp qword [sharedwidth],512
    jne .sh_gu_plain
    mov rax,[r13+SG]
    mov rcx,[r13+SU]
    cmp dword [rax+tensor.type],8
    jne .sh_gu_plain
    cmp dword [rcx+tensor.type],8
    jne .sh_gu_plain
    cmp qword [rax+tensor.imma],0
    je .sh_gu_plain
    cmp qword [rcx+tensor.imma],0
    je .sh_gu_plain
    cmp dword [rax+tensor.row],2176
    jne .sh_gu_plain
    cmp dword [rcx+tensor.row],2176
    jne .sh_gu_plain
    mov rdx,[sx_norm]
    cmp rdx,[imma_input]
    je .sh_gu_qready
    mov [imma_input],rdx
    mov qword [decode_q_input],0
    mov [args+0x00],rdx
    ARG64_AT 0x08,[imma_q]
    ARG64_AT 0x10,[imma_sc]
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_gsq_dense,128,32,32,1024
.sh_gu_qready:
    extern k_gsq_shared_gu2048,k_gsq_shared_gu_swiglu
    ARG 0,[s_moe_out]
    mov rax,[r13+SG]
    mov rax,[rax+tensor.imma]
    mov [args+0x08],rax
    ARG 2,[imma_q]
    ARG 3,[imma_sc]
    mov rax,[r13+SU]
    mov rax,[rax+tensor.imma]
    mov [args+0x20],rax
    mov dword [grid_y],4
    mov dword [grid_z],2
    OP_EX k_gsq_shared_gu2048,32,32,104,1024
    ARG 0,[s_moe_out]
    ARG 1,[sgate]
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_gsq_shared_gu_swiglu,64,128,32,1024
    mov eax,[batch]
    mov [grid_y],eax
    jmp .sh_down
.sh_gu_plain:
%endif
%endif
    mov rdi,[r13+SG]
    mov rsi,[sx_norm]
    mov rdx,[sgate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+SU]
    mov rsi,[sx_norm]
    mov rdx,[sup]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rax,[sharedwidth]
    mov [temp],rax
    mov eax,[batch]
    mov [grid_y],eax
%ifdef SASS_SM120
    test dword [temp],3
    jnz .sh_swiglu_slow
    ARG64_AT 0x00,[sgate]
    ARG64_AT 0x08,[sgate]
    ARG64_AT 0x10,[sup]
    ARG32_AT 0x18,[temp]
    mov rsi,[temp]
    add rsi,1023
    shr rsi,10
    mov dword [grid_z],1
    OP_EX k_swiglu_batch_f32,rsi,256,32,1024
    jmp .sh_down
.sh_swiglu_slow:
%endif
    VECTOR k_swiglu,[sup],[sgate],[sgate],[temp],[temp]

.sh_down:
    ; 5. Shared Expert Down * sigmoid(ssroute) + fused residual add directly into sx!
    mov rdi,[r13+SD]
    mov rsi,[sgate]
    mov rdx,[sx]
    mov ecx,3                       ; flags = add_res | mul_sigmoid(ssroute)!
    mov r8,[ssroute]
    xor r9d,r9d                     ; K=512 -> 1-warp/row 2-stage pipelined!
    call emit_fast_gemv
    cmp byte [is_qwen4],0
    je .next_layer
    mov rdi,[sR]
    mov rsi,[sx]
    mov rdx,[s_hc_inj]
    call emit_hc_write

.next_layer:
%ifdef GSQ_MMQ
    cmp byte [gsq_mtp],0
    je .ffn_done
    cmp byte [mtp_verify_snap],0
    jne .ffn_done
    cmp qword [batch],1
    jbe .ffn_done
    lea rax,[r12+1]
    cmp rax,[nlayer]
    jne .ffn_done
    mov rdi,[batch]
    dec rdi
    imul rdi,[hc_dim]
    shl rdi,2
    add rdi,[sR]
    mov rsi,[s_mtp_R_save]
    mov edx,[hc_dim]
    call emit_vram_copy
    jmp .crop_ffn
.ffn_done:
    pop qword [sR]
    pop qword [batch]
%endif
%ifdef Q4_BATCH_WIDE
%ifdef Q4_WIDE_MOE
    cmp byte [body_group],0
    je .one_ffn
    BODY_JOIN shared,.moe_one_shared
    mov byte [body_group],0
    jmp .wide_ffn_done
.one_ffn:
%endif
    BODY_JOIN ffn,.moe
%ifdef Q4_WIDE_MOE
.wide_ffn_done:
%endif
%endif
%ifdef PROFILE_QMD
    mov dword [profile_group],0
%endif
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Emit final RMSNorm + LM head + fast 2-stage Argmax (reads RDI = head_in VA).
emit_project_head:
    mov qword [batch],1
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp byte [is_qwen4],0
    je .ph_q35
    mov rsi,[out_hc_norm]
    mov rdx,[out_hc_down]
    mov rcx,[out_hc_up]
    xor r8d,r8d
    mov r9,[snorm]
%ifdef Q4_BATCH_HEAD
    cmp byte [slots_on],0
    je .normal
    cmp byte [use_imma],0
    je .normal
    mov rax,[lm_head]
    cmp dword [rax+tensor.type],14
    jne .normal
    test dword [rax+tensor.k],255
    jnz .normal
    mov rax,[target_pool]
    cmp rax,[dec_pool]
    jne .normal
    call emit_slot_head_input
    mov rdi,[lm_head]
    jmp .project
.normal:
%endif
    call emit_hc_read
    jmp .ph_lm
.ph_q35:
    mov rsi,[final_norm]
    mov rdx,[snorm]
    mov ecx,1
    call emit_rmsnorm
.ph_lm:
    mov rdi,[lm_head]
    mov rsi,[snorm]
%ifdef Q4_BATCH_HEAD
.project:
%endif
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    jmp emit_fast_gemv

%ifdef SASS_SM120
; Greedy head: final norm + LM head + argmax (RDI = head input, as emit_project_head).
; D4 Cut 6 (-DNO_D4_LMHEAD_ARGMAX): a Q6_K LM head runs as one persistent QMD that
; keeps the argmax in registers (k_matvec_q6_k_q8_1_argmax): no logits write, no
; k_argmax_fast_p1/p2. Sampling and --dump-logits use emit_project_head unchanged.
emit_head_argmax:
%ifndef NO_D4_LMHEAD_ARGMAX
    mov eax,[temperature]
    test eax,0x7fffffff             ; sampling requires full vocabulary logits in [logits]
    jnz .plain
    cmp byte [is_qwen4],0
    jne .plain
    cmp byte [use_imma],0
    je .plain
    mov rax,[lm_head]
    cmp dword [rax+tensor.type],14
    jne .plain
    test dword [rax+tensor.k],255
    jnz .plain
    mov qword [batch],1
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[final_norm]
    mov rdx,[snorm]
    mov ecx,1
    call emit_rmsnorm
    mov rdi,[snorm]
    mov rax,[lm_head]
    mov ecx,[rax+tensor.k]
    call emit_decode_quant
    mov dword [grid_y],1
    mov dword [grid_z],1
    ARG64_AT 0x00,[logits]
    WEIGHT_VA 0x08,[lm_head]
    ARG64_AT 0x10,[imma_q]
    mov rax,[lm_head]
    mov ecx,[rax+tensor.n]
    mov [args+0x18],ecx             ; M (vocab)
    mov ecx,[rax+tensor.k]
    mov [args+0x1c],ecx             ; K
    mov ecx,[rax+tensor.row]
    mov [args+0x20],ecx             ; row_stride
    mov dword [args+0x24],0
    ARG64_AT 0x28,[imma_sc]
    ARG64_AT 0x30,[logits]          ; scratch for the per-CTA winners
    mov rax,[ctrl]
    add rax,0x300c
    mov [args+0x38],rax             ; out token id (emit_argmax's slot)
    mov rax,[sk_ctr]
    add rax,0x3fc8
    mov [args+0x40],rax             ; self-resetting CTA counter
%ifndef NO_D5_LMHEAD_46R
    ; D5 Cut 5: 46 registers, G = 10 CTAs per SM x 170 SMs.
    mov dword [args+0x48],1700
    OP_EX k_matvec_q6_k_q8_1_argmax46,1700,128,46,1024
%else
    mov dword [args+0x48],1360      ; G: 8 CTAs per SM x 170 SMs (56 registers)
    OP_EX k_matvec_q6_k_q8_1_argmax,1360,128,56,1024
%endif
    ret
.plain:
%endif
    call emit_project_head
    jmp emit_argmax
%endif

emit_argmax:
%ifdef RESIDENT_TOP2
    cmp qword [resident_pairs],0
    jne emit_resident_top2
emit_greedy_argmax:
%endif
%ifdef SASS_SM120
    mov rdi,[ctrl]
    add rdi,0x300c
%else
    mov rdi,[state_va]
    add rdi,12
%endif
emit_argmax_at:
    mov rsi,[logits]
emit_argmax_from:
    push rdi
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov [args+0x00],rsi
    ARG64_AT 0x08,[sgate]
    ARG32_AT 0x10,[vocab]
    OP_EX k_argmax_fast_p1,128,256,32,1024
    ARG64_AT 0x00,[sgate]
    pop rax
    mov [args+0x08],rax
    mov dword [args+0x10],128
    OP_EX k_argmax_fast_p2,1,128,32,1024
    ret

; Build a reusable single-submit graph for the current attention geometry.
build_decode_graph:
%ifdef Q4_BATCH_WIDE
    ; Match each slot's baked attention path, including after a reset.
    mov eax,[slot_current]
    cmp qword [position],DECODE_LONG_POSITION
    setae byte [body_stripes+rax]
    cmp byte [body_enabled],0
    je .solo
    ; A private graph update only affects plans referencing this
    ; slot. EAX is its ID, not the row number in the packed graph.
    call wide_park_invalidate
    cmp qword [batch_head_tail],0
    je .solo
    mov edi,wide_bound
    mov ecx,[wide_live]
    repne scasd
    jne .solo
    mov qword [batch_head_tail],0
.solo:
%endif
    cmp qword [position],DECODE_LONG_POSITION
    setae byte [dec_long]
%ifndef SASS_SM120
    mov byte [dec_sparse],0
    cmp byte [q4_has_indexer],0
    je .bdg_sparse_set
    cmp qword [position],2051
    setae byte [dec_sparse]
.bdg_sparse_set:
%endif
    mov rax,[dec_pool]
    mov [target_pool],rax
    mov qword [pending],0
    mov qword [batch],1
    mov rdi,[state_va]              ; token_id lives at [state_va + 0]!
    call emit_forward_layers
    mov rax,[pending]
    mov [dec_fwd_cnt],rax
    mov rdi,[sx]                    ; single-token hidden state at [sx]
    cmp byte [is_qwen4],0
    je .bdg_hi
    mov rdi,[sR]                    ; Qwen4: 4-stream residual at [sR]
.bdg_hi:
%ifdef SASS_SM120
    call emit_head_argmax
%else
    call emit_project_head
    call emit_argmax
%endif
    call bake_decode_pool
    cmp byte [mtp_ready],0
    je .bdg_done
    call build_mtp_graphs
.bdg_done:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    ret

; Fast single-token decode + argmax in ONE BAR0 doorbell ring!
; EDI = input token ID. Synchronous calls return the next greedy ID in EAX.
; With abi_inflight set, NEXT reads the ID after the completion fence.
decode_step_and_head:
    mov eax,edi
    cmp rax,[vocab]
    jae bad_vocab
    cmp byte [mtp_ready],0
    je .single
    cmp dword [temperature],0
    jne .single
    jmp mtp_decode_step_and_head
.single:
    mov eax,edi
    mov rcx,[position]
    inc rcx
    cmp rcx,[max_seq]
    ja .capacity
%ifdef PAGED_KV
    push rax
    mov rdi,rcx
    call kv_cover
    pop rax
%elifdef Q4_BLOCKS
    push rax
    mov rdi,rcx
    call kv_blocks_cover
    pop rax
%endif
    mov rdx,[state_va]
    mov [rdx],eax                   ; state[0] = token_id
    mov ecx,[position]
    mov [rdx+4],ecx                 ; state[4] = start_pos
    mov dword [rdx+8],1             ; state[8] = batch = 1
    mov qword [batch],1
    cmp byte [is_qwen4],0
    je .dec_no_ple
    sub rsp,16
    mov [rsp],eax
    mov rsi,rsp
    mov edx,1
    call qwen4_ple_stage
    add rsp,16
.dec_no_ple:
    call compute_rope_angles
    sfence
    mov edi,1                       ; run full forward + head + argmax!
    call run_decode_pool
    inc qword [position]
%ifdef Q4_MIXED
%ifndef SASS_SM120
    cmp byte [pair_hold],0
    jne .pair_deferred
%endif
%endif
    mov rax,[sx]
    cmp byte [is_qwen4],0
    je .dec_hi
    mov rax,[sR]
.dec_hi:
    mov [head_in],rax
%ifdef ABI_AHEAD
    cmp byte [abi_inflight],0
    jne .await_next
%endif
%ifdef SASS_SM120
    mov rdx,[ctrl]
    mov eax,[rdx+0x300c]            ; winning token ID from GPU (sysmem, zero BAR read!)
%else
    mov rdx,[state_va]
    mov eax,[rdx+12]                ; winning token ID from GPU!
%endif
%ifdef ABI_AHEAD
.await_next:
%endif
%ifdef Q4_MIXED
.pair_deferred:
%endif
    ret
.capacity:
    lea rdi,[seq_err]
    jmp fatal

; Process a chunk at the current absolute position. RSI = host token IDs,
; EDX = token count. Uses persistent dec_pool when EDX == 1!
forward:
    test edx,edx
    jz bad_shape
    cmp edx,CHUNK
    ja bad_shape
    xor ecx,ecx
.ids:
    mov eax,[rsi+rcx*4]
    cmp rax,[vocab]
    jae bad_vocab
    inc ecx
    cmp ecx,edx
    jb .ids
    mov [batch],rdx
    mov [mtp_fwd_ids],rsi
    mov [mtp_fwd_n],edx
    cmp byte [mtp_ready],0
    je .fwd_no_mtp_sync
    push rsi
    push rdx
    call mtp_sync_before_forward
    pop rdx
    pop rsi
    mov [batch],rdx
.fwd_no_mtp_sync:
    mov rax,[position]
    add rax,rdx
    cmp rax,[max_seq]
    ja .capacity
%ifdef PAGED_KV
    push rsi
    push rdx
    mov rdi,rax
    call kv_cover
    pop rdx
    pop rsi
%elifdef Q4_BLOCKS
    push rsi
    push rdx
    mov rdi,rax
    call kv_blocks_cover
    pop rdx
    pop rsi
%endif

    cmp byte [is_qwen4],0
    je .fwd_no_ple
    push rsi
    push rdx
    call qwen4_ple_stage
    pop rdx
    pop rsi
.fwd_no_ple:
%ifdef PROFILE_SINGLE
    jmp .dynamic_batch              ; include one-token layer times in the trace
%else
    cmp edx,1
    jne .dynamic_batch
%endif
    ; Fast path: single-token forward via pre-baked persistent dec_pool!
    mov eax,[rsi]
    mov rdx,[state_va]
    mov [rdx],eax                   ; state[0] = token_id
    mov ecx,[position]
    mov [rdx+4],ecx                 ; state[4] = start_pos
    mov dword [rdx+8],1
    call compute_rope_angles
    sfence
    xor edi,edi                     ; forward only (head_in = sx)
    call run_decode_pool
    inc qword [position]
    mov rax,[sx]
    cmp byte [is_qwen4],0
    je .fwd1_hi
    mov rax,[sR]
.fwd1_hi:
    mov [head_in],rax
    cmp byte [mtp_ready],0
    je .fwd1_ret
    jmp mtp_after_forward
.fwd1_ret:
    ret

.dynamic_batch:
    mov rdi,[token_ids_va]
    mov rcx,rdx
    rep movsd
    mov rdx,[state_va]
    mov ecx,[position]
    mov [rdx+4],ecx                 ; state[4] = start_pos
    mov eax,[batch]
    mov [rdx+8],eax                 ; state[8] = batch
    call compute_rope_angles
    sfence
    mov rax,[qmd_pool]
    mov [target_pool],rax
%ifdef PROFILE_QMD
    mov edi,k_profile_marker
    mov esi,1
    call launch
%endif
    mov rdi,[token_ids_va]
    call emit_forward_layers
    mov rax,[batch]
    add [position],rax
    dec rax
    cmp byte [is_qwen4],0
    je .fwdb_q35
    imul rax,[hc_dim]
    shl rax,2
    add rax,[sR]
    jmp .fwdb_hi
.fwdb_q35:
    imul rax,[dim]
    shl rax,2
    add rax,[sx]
.fwdb_hi:
    mov [head_in],rax
    call flush_graph
    cmp byte [mtp_ready],0
    je .fwdb_ret
    jmp mtp_after_forward
.fwdb_ret:
    ret
.capacity:
    lea rdi,[seq_err]
    jmp fatal

project_head:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[head_in]
    jmp emit_project_head

greedy_head:
%ifdef SASS_SM120
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[head_in]
    call emit_head_argmax
%else
    call project_head
%ifdef RESIDENT_TOP2
    ; This caller reads state_va+12, not the sampled ID.
    call emit_greedy_argmax
%else
    call emit_argmax
%endif
%endif
    call flush_graph
%ifdef SASS_SM120
    mov rdx,[ctrl]
    mov eax,[rdx+0x300c]
%else
    mov rdx,[state_va]
    mov eax,[rdx+12]
%endif
    ret

; Preserve the tensor pointers across the quantizer for multi-projection decode.
quant_multi_input:
    cmp byte [use_imma],0
    je .done
    test dword [dim],1023
    jnz .done
    push rax
    push rcx
    push rdx
    mov rdi,[sx_norm]
    mov ecx,[dim]
    call emit_decode_quant
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    pop rdx
    pop rcx
    pop rax
.done:
    ret

emit_decode_quant:
    ; RDI is the FP32 input and ECX is the number of elements.
    cmp rdi,[decode_q_input]
    jne .quantize
    ; The length matters for multi-row MTP verify. The
    ; inline-Q8 writers (D2, D4, D8) set decode_q_input with length 0. D2's run at
    ; batch 1 only; at batch>1 a zero length re-quantizes the same FP32 rows.
    cmp qword [batch],1
    jbe .done
    cmp ecx,[decode_q_len]
    jbe .done
.quantize:
    mov [decode_q_input],rdi
    mov [decode_q_len],ecx
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    mov [args+0x10],rdi
    mov [args+0x18],ecx
    mov esi,ecx
    shr esi,8
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_quant_q8_1_vec,rsi,256,32,1024
.done:
    ret

%ifdef HC_DOWN_IMMA
; Planar Q8 copies of the Qwen4 HC down slices (M = 256, K = 8192) for the batched
; prefill GEMM. They stay out of tensor.imma: decode and the MTP verify must keep
; running the same four-warp GEMV. emit_hc_read swaps them in at batch >= 64.
prepare_hc_down_imma:
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d
    xor r15d,r15d
    mov r13,extra_tensors
.size:
    cmp r12,[extra_tensor_count]
    jae .sized
    cmp dword [r13+tensor.type],8
    jne .size_next
    cmp dword [r13+tensor.k],HC_DOWN_K
    jne .size_next
    cmp dword [r13+tensor.n],HC_DOWN_M
    jne .size_next
    inc r15
    mov [r13+tensor.hc_imma],r15    ; offset plus one distinguishes the first copy
    dec r15
    add r15,[r13+tensor.bytes]      ; HC_DOWN_M rows keep it 32-byte aligned
.size_next:
    add r13,tensor_size
    inc r12
    jmp .size
.sized:
    test r15,r15
    jz .done
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov r14,rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
    xor r12d,r12d
    mov r13,extra_tensors
.pack:
    mov rax,[r13+tensor.hc_imma]
    test rax,rax
    jz .pack_next
    lea rax,[r14+rax-1]
    mov [r13+tensor.hc_imma],rax
    mov [args+0x00],rax
    mov rax,[r13+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    ARG32_AT 0x10,[r13+tensor.k]
    ARG32_AT 0x14,[r13+tensor.row]
    mov dword [grid_y],HC_DOWN_M
    mov dword [grid_z],1
    OP_EX k_q8_planar,HC_DOWN_K/256,256,32,1024
.pack_next:
    add r13,tensor_size
    inc r12
    cmp r12,[extra_tensor_count]
    jb .pack
    call flush_graph
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    ret
%endif

; Each IMMA row holds K signed bytes followed by K/32 FP16 scales.
prepare_imma_weights:
    xor r12d,r12d
    xor r15d,r15d
    mov r13,tensor_index
.size:
    cmp dword [r13+tensor.type],8
    jne .next
    cmp dword [r13+tensor.experts],1
    jne .next
%ifdef GSQ_MMQ
    cmp byte [gsq_iq],0
    je .short
    cmp dword [r13+tensor.k],8192
    je .check
.short:
%endif
    cmp dword [r13+tensor.k],4096
    ja .next
.check:
    test dword [r13+tensor.k],255
    jnz .next
    mov rax,[r13+tensor.name]
    cmp qword [rax],4
    jb .next
    cmp dword [rax+8],'blk.'
    jne .next
    inc r15
    mov [r13+tensor.imma],r15       ; offset plus one distinguishes first tensor
    dec r15
    add r15,[r13+tensor.bytes]
%ifdef SASS_SM120
    ; D6 Cut 1b reads planar rows with 32-byte loads: keep every copy 32-byte aligned.
    add r15,31
    and r15,~31
%endif
.next:
    add r13,tensor_size
    inc r12
    cmp r12,[tensor_count]
    jb .size
    test r15,r15
    jz .done
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov r14,rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
    xor r12d,r12d
    mov r13,tensor_index
.pack:
    mov rax,[r13+tensor.imma]
    test rax,rax
    jz .advance
    lea rax,[r14+rax-1]
    mov [r13+tensor.imma],rax
    mov [args+0x00],rax
%ifdef GSQ_MMQ
    ; HC down and inject are two contiguous row views of the same Q8_0
    ; parent. Their planar offsets are identical to the GGUF row offsets.
    cmp byte [gsq_iq],0
    je .packed
    mov rcx,[extra_tensor_count]
    lea rdx,[extra_tensors]
.views:
    test rcx,rcx
    jz .packed
    mov r8,[r13+tensor.name]
    cmp r8,[rdx+tensor.name]
    jne .next_view
    mov r8,[rdx+tensor.offset]
    sub r8,[r13+tensor.offset]
    add r8,rax
    mov [rdx+tensor.imma],r8
.next_view:
    add rdx,tensor_size
    dec rcx
    jmp .views
.packed:
%endif
    mov rax,[r13+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    ARG32_AT 0x10,[r13+tensor.k]
    ARG32_AT 0x14,[r13+tensor.row]
    mov eax,[r13+tensor.n]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[r13+tensor.k]
    shr esi,8
    OP_EX k_q8_planar,rsi,256,32,1024
.advance:
    add r13,tensor_size
    inc r12
    cmp r12,[tensor_count]
    jb .pack
%ifdef SASS_SM120
%ifndef NO_P20_AB_FUSE
    mov esi,ALPHA
    mov edx,BETA
    mov ecx,AB_IMMA
    call pair_imma_weights
%endif
%ifndef NO_P20_SHARED_GU
    mov esi,SG
    mov edx,SU
    mov ecx,SGU_IMMA
    call pair_imma_weights
%endif
%endif
    call flush_graph
.done:
    ret
%ifdef SASS_SM120
%ifndef NO_D3_ROUTER_FP16
; D3 Cut 1: an exact BF16 copy of every layer's ROUTER and SROUTER (F32, K = 2048), its VA
; in tensor.imma (no F32 path reads imma). Taken only when every weight's low 16 bits are
; zero, as in the BF16-origin Qwen3.5-35B-A3B checkpoints, so BF16 -> F32 is exact and the
; decode logits do not change. Any other model keeps tensor.imma = 0 and the F32 router.
d3_prepare_router_bf16:
    push r12
    push r13
    push r14
    push r15
    cmp qword [experts],256
    jne .done
    cmp qword [dim],2048
    jne .done
    cmp byte [is_qwen4],0
    jne .done
    mov r14,0x0000ffff0000ffff
    xor r12d,r12d
    lea r13,[layers]
.scan:
    mov rdx,[r13+ROUTER]
    mov ecx,256
    call d3_router_exact
    jc .done
    mov rdx,[r13+SROUTER]
    mov ecx,1
    call d3_router_exact
    jc .done
    add r13,320
    inc r12
    cmp r12,[nlayer]
    jb .scan
    mov rdi,[nlayer]
    imul rdi,rdi,1048576+4096
    xor esi,esi
    call alloc_checked
    mov [router_bf16_base],rax
    mov r15,rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
    xor r12d,r12d
    lea r13,[layers]
.pack:
    mov r14,[r13+ROUTER]
    mov esi,256                     ; 256 x 2048 floats, 2048 per CTA
    call d3_router_emit
    add r15,1048576
    mov r14,[r13+SROUTER]
    mov esi,1
    call d3_router_emit
    add r15,4096
    add r13,320
    inc r12
    cmp r12,[nlayer]
    jb .pack
    call flush_graph
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; RDX = tensor, ECX = rows, R14 = low-half-word mask. CF = 0 for an F32 [rows x 2048]
; tensor whose every element has zero low 16 bits.
d3_router_exact:
    test rdx,rdx
    jz .bad
    cmp dword [rdx+tensor.type],0
    jne .bad
    cmp dword [rdx+tensor.k],2048
    jne .bad
    cmp [rdx+tensor.n],ecx
    jne .bad
    shl ecx,13                      ; rows * 2048 * 4
    cmp [rdx+tensor.bytes],rcx
    jne .bad
    shr ecx,3
    mov rsi,[data_base]
    add rsi,[rdx+tensor.offset]
.lp:
    test [rsi],r14
    jnz .bad
    add rsi,8
    dec ecx
    jnz .lp
    clc
    ret
.bad:
    stc
    ret

; R14 = tensor, ESI = grid, R15 = BF16 destination; sets tensor.imma.
d3_router_emit:
    mov [args+0x00],r15
    mov rax,[r14+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_f32_to_bf16,rsi,256,20,1024
    ret
%endif
%endif
%include "host_qwen4.asm"

%ifdef PAGED_KV
extern gpu_reserve_kv, gpu_commit_kv, gpu_free_kv
section .bss
kv_span: resq 1
kv_backed: resq 1
section .text
%include "kv_cover.inc"
%elifdef Q4_BLOCKS
%include "kv_blocks.inc"
%endif
