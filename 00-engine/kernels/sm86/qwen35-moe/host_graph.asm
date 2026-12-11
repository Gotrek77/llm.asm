%define MAX_WIDTH 32768
section .rodata
recurrent_key: db 'attention.recurrent_layers',0
one: dd 1.0
state_err: db 'Unsupported model geometry or tensor',10,0
seq_err: db 'Maximum sequence length exceeded',10,0
emb_name: db 'token_embd.weight',0
lm_name: db 'output.weight',0
final_norm_name: db 'output_norm.weight',0
%macro TABLE 1
    dq %1 %+ _f32,%1 %+ _f16,0,0,0,0,0,0,%1 %+ _q8,0,0,0
    dq %1 %+ _q4k,%1 %+ _q5k,%1 %+ _q6k
    dq 0,0,0,0,0,0,0,0,%1 %+ _iq4xs,0,0,0,0,0,0,%1 %+ _bf16
%endmacro
gemv_types: TABLE k_gemv
embed_types: TABLE k_embed
expert_gate_up_types: TABLE k_moe_expert_gate_up_swiglu
expert_down_types: TABLE k_moe_expert_down_accum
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
rope_va: resq 1
head_in: resq 1
kv_at: resq 1
rope_freq: resd 256
alignb 64
rope_host: resd CHUNK*256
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
%macro SHAPE 4-5 0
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
        cmp qword [gemv_types+rax*8],0
        je bad_shape
    %endif
%endmacro
    SHAPE [embed],[dim],[vocab],1
    SHAPE [lm_head],[dim],[vocab],1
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
    SHAPE [r13+EG],[dim],[ffwidth],[experts]
    SHAPE [r13+EU],[dim],[ffwidth],[experts]
    SHAPE [r13+ED],[ffwidth],[dim],[experts]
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
%endmacro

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
    ACT_SLOT_BYTES sup,rcx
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
    mov rdi,MAX_WIDTH*CHUNK*9/8
    xor esi,esi
    call alloc_checked
    mov [imma_q],rax
    add rax,MAX_WIDTH*CHUNK
    mov [imma_sc],rax
    call prepare_imma_weights
.have_imma:
    mov edi,4<<20
    xor esi,esi
    call alloc_checked
    mov [logits],rax
    mov rax,[ctrl]
    add rax,0x3000
    mov [state_va],rax
    add rax,0x100
    mov [token_ids_va],rax
    mov edi,CHUNK*1024
    mov esi,2|16                    ; BAR-mapped WC VRAM for fast GPU RoPE reads + NT burst writes
    call alloc_checked
    mov [rope_va],rax
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
    mov rdi,[kv_bytes]
    mov r15,rdi
    cmp qword [r13+QKV],0
    je .alloc
    mov rdi,[conv_bytes]
    mov r15,[ssm_bytes]
.alloc:
    xor esi,esi
    call alloc_checked
    mov [r14],rax
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov [r14+8],rax
    inc r12
    add r13,320
    add r14,16
    mov rax,[nlayer]
    movzx ecx,byte [mtp_ready]
    add rax,rcx
    cmp r12,rax
    jb .layer
    ; Cache inverse frequencies for partial RoPE.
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
    call clear_state
    ; Build the persistent graph for the initial context length.
    jmp build_decode_graph

clear_state:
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
    mov ecx,[rdx+tensor.type]
    mov edi,[%7+rcx*8]
    test edi,edi
    jz bad_shape
    call launch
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
    mov qword [decode_q_input],0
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
    jne .float
.packed:
    ; The decode quantizer and normalized FP32 view share the same reduction.
    mov [decode_q_input],rdx
    mov eax,[dim]
    mov [decode_q_len],eax
    ARG64_AT 0x28,[imma_q]
    ARG64_AT 0x30,[imma_sc]
    OP_EX k_norm_quant256,1,256,56,1024
    ret
.float:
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

; Fast single-matrix GEMV dispatcher:
;   RDI = tensor ptr, RSI = x_va, RDX = y_va, ECX = flags (bit0=add_res, bit1=mul_sig),
;   R8  = scale_va (for bit1), R9D = prefer_4w (1 = use 4w when K>=1024 & Q8_0)
; Uses turbo 128-thread Zero-I2FP kernels for Q8_0, Q4_K, Q6_K, F32; fallback otherwise.
emit_fast_gemv:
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
    ; MTP verify must pick the token that single-token decode picks, so it runs
    ; the int8-activation kernels too. They read one shared quantized vector
    ; (imma_q), so emit them once per token.
    cmp byte [mtp_verify_snap],0
    je .dispatch
    cmp qword [batch],1
    je .dispatch
%ifdef SASS_SM120
    call try_pair_gemv
    jc .done
%endif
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
.per_token:
    push qword [batch]
    push rbp
    xor ebp,ebp
    mov qword [batch],1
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
    test r14d,r14d
    jnz .fallback                   ; F32/F16/Q5K with add_res -> fallback
    cmp eax,0
    je .try_f32
    cmp eax,30
    je .try_bf16
    jmp .fallback

.try_q8:
    ; Use 4-step 8B-aligned LDG.E.64 HMMA.16816.F32.F16 when batch >= 16, M % 64 == 0, K % 128 == 0, W_va % 8 == 0!
    cmp qword [batch],16
    jb .try_q8_gemv
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_q8_gemv
    test ecx,127
    jnz .try_q8_gemv
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,7
    jnz .try_q8_gemv
    cmp qword [batch],64
    jb .hmma
    cmp byte [use_imma],0
    je .hmma
    cmp qword [rbx+tensor.imma],0
    je .hmma
    test r14d,2                     ; scaled residual uses the HMMA epilogue
    jnz .hmma
    test ecx,255
    jnz .hmma
    cmp ecx,MAX_WIDTH
    ja .hmma
    cmp r12,[imma_input]
    je .quantized
    mov [imma_input],r12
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
    mov dword [k_regs],128
    mov dword [k_shmem],0x7800
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],8192
    cmp eax,40
    jae .imma_launch
    cmp qword [batch],192
    ja .imma64
    mov eax,[rbx+tensor.n]
    cmp eax,1024
    ja .imma64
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
    mov dword [k_regs],128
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
    test ecx,1023
    jnz .q8_layout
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
    mov edi,k_gemv_q8_dp4a
.q8_layout:
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX edi,rsi,128,64,1024
    jmp .done

.try_q4k:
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
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_q5k_hmma_sm86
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
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_q6k_hmma_sm86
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
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_f32_hmma_sm86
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

; Compute RoPE cos/sin table in cached host RAM, then burst-stream to WC VRAM [rope_va].
compute_rope_angles:
    push rbx
    xor ebx,ebx
    mov rdi,rope_host
.angle_token:
    mov rax,[position]
    add rax,rbx
    cvtsi2ss xmm0,rax
    xor ecx,ecx
    mov rdx,[rope_dim]
    shr rdx,1
.angle_pair:
    movss xmm1,[rope_freq+rcx*4]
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
    mov rsi,rope_host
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
    call emit_embed
    cmp byte [is_qwen4],0
    je .emb_q35
    ARG64_AT 0x00,[sx]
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
    cmp byte [is_qwen4],0
    je .q35_attn_norm
    cmp r12,1
    jne .q4_no_ple
    call emit_ple_block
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
    OP_EX edi,rsi,128,64,1024
    jmp .dn_conv

.dn_sep_proj:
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
    cmp byte [mtp_verify_snap],0
    je .dn_conv_normal
    call qwen4_emit_gdn_snap
    jmp .dn_after_delta
.dn_conv_normal:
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
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[convwidth]
    shr rsi,7
    OP_EX k_conv4_l2_fused,rsi,128,48,1024

    ; Turbo DeltaNet recurrence:
    ; For prefill (batch >= 16, valuewidth % 16 == 0, hvalue pow2):
    ;   precompute the gates once and update eight state columns per warp.
    cmp qword [batch],16
    jb .dn_delta_fast
    test dword [valuewidth],31
    jnz .dn_delta_fast
    mov rax,[hvalue]
    lea rcx,[rax-1]
    test rax,rcx
    jnz .dn_delta_fast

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
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea rsi,[rax+127]
    shr rsi,7
    OP_EX k_delta_gates_precompute,rsi,128,32,1024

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
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[valuewidth]
    shr rsi,5
    OP_EX k_delta128_prefill,rsi,128,128,1024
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
    mov edi,k_rmsnorm_swiglu_heads
    mov eax,k_rmsnorm_sigmoid_heads
    cmp byte [is_qwen4],0
    cmovne edi,eax
    OP_EX edi,[hvalue],128,32,1024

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
    OP_EX edi,rsi,128,64,1024
    jmp .fa_qk_rope

.fa_sep_proj:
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
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[nkv]
    add rsi,rsi
    add rsi,[nhead]
    mov edi,k_qk_norm_rope_kv
    mov eax,k_qk_norm_rope_kv_half
    cmp byte [kv_half],0
    cmovne edi,eax
    OP_EX edi,rsi,128,40,1024

    ; 4-Warp FlashDecoding (decode) OR 4-Query Shared-KV Prefill (batch >= 16, hdim == 256)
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
    cmp qword [hdim],256
    jne .fa_attn_dec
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
%ifdef SASS_SM120
    mov dword [k_regs],252
    mov dword [k_shmem],0x3000
    mov edi,k_flash256_half_4w
%else
    ; The four-warp kernel is not measured on SM86.
    mov dword [grid_z],4
    mov dword [k_block_x],32
    mov dword [k_regs],224
    mov dword [k_shmem],2048
    mov edi,k_flash256_half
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
    cmp qword [batch],4
    ja .fa_vector
    cmp qword [position],STRIPE_POSITION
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
    OP_EX k_attn_merge_stripes,[nhead],256,40,1024
    jmp .fa_wo
.fa_vector:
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
    mov rdi,[sR]
    mov rsi,[r13+HC_FN]
    mov rdx,[r13+HC_FD]
    mov rcx,[r13+HC_FU]
    mov r8,[r13+HC_FI]
    mov r9,[sx_norm]
    call emit_hc_read
    jmp .ffn_norm_done
.q35_ffn_norm:
    ; Post-attention RMSNorm: sx -> sx_norm
    mov rdi,[sx]
    mov rsi,[r13+PN]
    mov rdx,[sx_norm]
    mov rcx,[batch]
    call emit_rmsnorm
.ffn_norm_done:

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
    cmp qword [batch],16
    jae .moe_sep_router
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
    je .router_single
    cmp byte [mtp_verify_snap],0
    je .router_gemv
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
    ; Check if Grouped MoE Tensor Core HMMA Prefill applies!
    ; Conditions: batch >= 16, experts <= 256, topk in [1..32],
    ;             EG & EU are Q4_K (12) or IQ4_XS (23), ED is Q5_K (13) or Q4_K (12),
    ;             ffwidth % 256 == 0, dim % 256 == 0.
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

    ; === MILESTONE B2: Parallel 64-CTA VOTE+POPC Bucketing + Grouped MoE HMMA Prefill ===
    ; 2a-1. Parallel 1-warp/expert histogram -> s_exp_cnt
    mov rbx,[batch]
    imul rbx,[topk]                 ; rbx = total_slots (preserved across OP_EX!)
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
    mov dword [k_regs],128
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
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    mov rsi,[dim]
    shr rsi,6
    mov edi,k_moe_grouped_q5k_hmma
    mov eax,k_moe_grouped_q4k_down_hmma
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
    OP_EX k_moe_scatter_add,rsi,128,32,0x400
    jmp .moe_shared

.moe_decode_gu:
    ; 2. Routed Experts Gate + Up + SwiGLU (parallel grid_y = topk!)
    mov rax,[r13+EG]
    mov rbx,[r13+EU]
    cmp dword [rax+tensor.type],23
    jne .moe_chk_q4k
    cmp dword [rbx+tensor.type],23
    jne .moe_chk_q4k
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
.emit_quant_gu:
    OP_EX edi,rsi,128,56,1024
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
    GEMV [r13+EG],[sx_norm],[sup],[topk],1,1,expert_gate_up_types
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
.moe_down_res_ok:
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
    OP_EX edi,rsi,128,64,1024
    jmp .moe_shared

.moe_legacy_down:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    ARG 10,[sprob]
    cmp byte [is_qwen4],0
    je .moe_leg_add
    GEMV [r13+ED],[sup],[sx],[topk],[topk],1,expert_down_types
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
%ifdef PROFILE_QMD
    mov dword [profile_group],0x80000000
%endif
    ; 4. Shared Expert Gate + Up + SwiGLU -> sgate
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
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    jmp emit_fast_gemv

emit_argmax:
    mov rdi,[state_va]
    add rdi,12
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
    cmp qword [position],STRIPE_POSITION
    setae byte [dec_long]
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
    call emit_project_head
    call emit_argmax
    call bake_decode_pool
    cmp byte [mtp_ready],0
    je .bdg_done
    call build_mtp_graphs
.bdg_done:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    ret

; Fast single-token decode + argmax in ONE BAR0 doorbell ring!
; EDI = input token ID -> returns EAX = next greedy token ID.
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
    mov rax,[sx]
    cmp byte [is_qwen4],0
    je .dec_hi
    mov rax,[sR]
.dec_hi:
    mov [head_in],rax
    mov rdx,[state_va]
    mov eax,[rdx+12]                ; winning token ID from GPU!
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
    call project_head
    call emit_argmax
    call flush_graph
    mov rdx,[state_va]
    mov eax,[rdx+12]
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
    cmp dword [r13+tensor.k],4096
    ja .next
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
    call flush_graph
.done:
    ret
%include "host_qwen4.asm"
