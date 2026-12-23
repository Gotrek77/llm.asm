; ============================================================================
; runtime/ops/families/qwen35.asm - Qwen3.5 dense as a graph program: the
; hybrid of Gated DeltaNet linear attention (three layers of four) and gated
; full attention (the fourth), SwiGLU, a tied or untied LM head. The macros
; of runtime/ops/opg.inc write it as the op runtime's program bytes
; (runtime/ops/README.md). Its launches are the qwen35 engine's
; (kernels/sm86/qwen35-moe) on the sm86 pack. Mixture-of-experts files
; (qwen35moe) and types the "types" lists do not name run that engine.
; ============================================================================
%include "opg.inc"

family qwen35 2
arch qwen35
tokenizer qwen35
weights gguf
flags 1
shortname "Qwen3.5"

u32 dim      = meta(@embedding_length)
u32 nlayer   = meta(@block_count)
u32 interval = meta_or(@full_attention_interval, 4)
u32 nh       = meta(@attention.head_count)
u32 nkv      = meta(@attention.head_count_kv)
u32 hd       = meta(@attention.key_length)
u32 rot      = meta(@rope.dimension_count)
f32 theta    = metaf(@rope.freq_base)
f32 eps      = metaf(@attention.layer_norm_rms_epsilon)
u32 hk       = meta(@ssm.group_count)
u32 hv       = meta(@ssm.time_step_rank)
u32 ff       = meta(@feed_forward_length)
u32 kd       = hk * 128
u32 vd       = hv * 128
u32 convd    = 2 * kd + vd
u32 qd       = nh * hd
u32 kvd      = nkv * hd
u32 nfull    = nlayer / interval
scratch max(max(dim, ff), max(vd, qd))

; 2048 .. 65536 positions of FP16 KV, as many as fit beside the weights and
; about 610 MiB of activations, DeltaNet state and planar copies (a host's
; context, as asm-llm-ops --max-seq, replaces it: size_context)
context cap=65536 per_pos=nfull*4*kvd reserve=WTS+639631360

; types: the GGUF types the sm86 pack's Qwen3.5 rows serve (another type:
; the file is not served here, and the host runs the qwen35 engine)
tensor  emb       "token_embd.weight"  types q8_0 q4_k q5_k q6_k
tensor  out_norm  "output_norm.weight"  types f32
tensor  head      "output.weight" optional  types q8_0 q4_k q5_k q6_k
ltensor attn_norm "blk.%d.attn_norm.weight"  types f32
ltensor post_norm "blk.%d.post_attention_norm.weight"  types f32
ltensor wqkv      "blk.%d.attn_qkv.weight" optional  types q8_0 q4_k q5_k q6_k
ltensor wz        "blk.%d.attn_gate.weight" optional  types q8_0 q4_k q5_k q6_k
ltensor walpha    "blk.%d.ssm_alpha.weight" optional  types q8_0 q4_k q5_k q6_k
ltensor wbeta     "blk.%d.ssm_beta.weight" optional  types q8_0 q4_k q5_k q6_k
ltensor conv      "blk.%d.ssm_conv1d.weight" optional  types f32
ltensor ssm_a     "blk.%d.ssm_a" optional  types f32
ltensor dt_bias   "blk.%d.ssm_dt.bias" optional  types f32
ltensor ssm_norm  "blk.%d.ssm_norm.weight" optional  types f32
ltensor ssm_out   "blk.%d.ssm_out.weight" optional  types q8_0 q4_k q5_k q6_k
ltensor wq        "blk.%d.attn_q.weight" optional  types q8_0 q4_k q5_k q6_k
ltensor wk        "blk.%d.attn_k.weight" optional  types q8_0 q4_k q5_k q6_k
ltensor wv        "blk.%d.attn_v.weight" optional  types q8_0 q4_k q5_k q6_k
ltensor q_norm    "blk.%d.attn_q_norm.weight" optional  types f32
ltensor k_norm    "blk.%d.attn_k_norm.weight" optional  types f32
ltensor wo        "blk.%d.attn_output.weight" optional  types q8_0 q4_k q5_k q6_k
ltensor wgate     "blk.%d.ffn_gate.weight"  types q8_0 q4_k
ltensor wup       "blk.%d.ffn_up.weight"  types q8_0 q4_k
ltensor wdown     "blk.%d.ffn_down.weight"  types q8_0 q4_k q5_k q6_k

u32 vocab    = rows(emb)

; one buffer each (the pack's PF_ONE_ACTS): a decode step and the head use
; the first rows
act x      dim rows
act xn     dim rows
act qkv    max(convd, 2 * qd) rows ; q|k|v (DeltaNet), q|gate per head (attention)
act z      vd rows
act a      hv rows
act b      hv rows
act q      max(kd, qd) rows
act k      max(kd, kvd) rows
act v      max(vd, kvd) rows
act o      vd rows
act og     max(vd, qd) rows       ; gated norm, attention output; the head's norm
act gu     2 * ff rows            ; gate | up
act sw     ff rows                ; silu(gate) * up
act logits vocab

state cs   convd * 12 when (L + 1) % interval != 0 zero
state ss   vd * 512 when (L + 1) % interval != 0 zero
state kc   kvd * MAXSEQ * 2 when (L + 1) % interval == 0
state vc   kvd * MAXSEQ * 2 when (L + 1) % interval == 0
rope  ra   angles theta=theta dims=rot

graph forward
  embed w=emb out=x k=dim
  for L in nlayer
    norm in=x out=xn weight=attn_norm[L] eps=eps k=dim
    if (L + 1) % interval != 0
      matmul w=wqkv[L] in=xn out=qkv
      matmul w=wz[L] in=xn out=z
      matmul w=walpha[L] in=xn out=a a3=gu    ; gu: where alpha | beta of a
                                              ; chunk may go as one GEMM
      matmul w=wbeta[L] in=xn out=b
      conv_l2 in=qkv out=q in2=k a3=v w=conv[L] state=cs nqk=hk nv=hv dk=128 dv=128 eps=eps m=convd
      delta in=q in2=k a3=v a4=a a5=b out=o w=ssm_a[L] w2=dt_bias[L] state=ss nqk=hk nv=hv dk=128 dv=128 m=vd
      gated_norm in=o in2=z out=og w=ssm_norm[L] eps=eps hdim=128 m=vd
      matmul w=ssm_out[L] in=og out=x add=1
    else
      matmul w=wq[L] in=xn out=qkv
      matmul w=wk[L] in=xn out=k
      matmul w=wv[L] in=xn out=v
      rope_kv in=qkv in2=k a3=v out=q qnorm=q_norm[L] knorm=k_norm[L] kcache=kc vcache=vc cos=ra sin=ra nh=nh nkv=nkv hdim=hd rot=rot eps=eps flags=27
      attention in=q in2=qkv a3=v out=og kcache=kc vcache=vc nh=nh nkv=nkv hdim=hd flags=26
      matmul w=wo[L] in=og out=x add=1
    end
    norm in=x out=xn weight=post_norm[L] eps=eps k=dim
    ffn_glu w=wgate[L] w1=wup[L] in=xn out=sw a3=gu m=ff k=dim
    matmul w=wdown[L] in=sw out=x add=1
  end
end

; the head reads the forward's last row (flags=1: NRF_LAST)
graph head
  norm in=x out=og weight=out_norm eps=eps k=dim flags=1
  matmul w=head|emb in=og out=logits
  argmax in=logits a3=gu m=vocab k=vocab
end

endfamily
