; ============================================================================
; runtime/ops/families/qwen2.asm - Qwen2 / Qwen2.5 dense (general.architecture
; qwen2: Qwen2.5, Qwen2.5-Coder, DeepSeek-R1-Distill-Qwen) as a graph
; program: Qwen3's layers without the q / k norm, with q, k and v biases
; (each added to its projection before RoPE, as llama.cpp's qwen2
; graph does), NeoX RoPE, an untied or tied LM head. The macros of
; runtime/ops/opg.inc write it as the op runtime's program bytes
; (runtime/ops/README.md). Its kernels are the dense family's (family id 1: the
; dense engine's numerics), with the bias rows.
; ============================================================================
%include "opg.inc"

family qwen2 1
arch qwen2
tokenizer dense
weights pack
flags 0
shortname "Qwen2"

u32 dim    = meta(@embedding_length)
u32 nlayer = meta(@block_count)
u32 nh     = meta(@attention.head_count)
u32 nkv    = meta_or(@attention.head_count_kv, nh)
u32 hd     = meta_or(@attention.key_length, dim / nh)
u32 ff     = meta(@feed_forward_length)
f32 eps    = metaf(@attention.layer_norm_rms_epsilon)
f32 theta  = metaf_or(@rope.freq_base, 10000.0)
u32 qd     = nh * hd
u32 kvd    = nkv * hd
u32 qkvd   = qd + 2 * kvd
f32 scale  = 1.0 / sqrt(hd)
scratch max(max(dim, qd), ff)

; the KV cache: FP16
u32 kvb    = 2

context cap=min(meta_or(@context_length,2048),32768) per_pos=nlayer*kvd*2*kvb+1024 reserve=WTS+(7*ff+dim+qd+2*kvd)*2048+402653184

; device order: the dense engine's, the biases after a layer's matrices and
; one after the other (a chunk's kernel reads all three from the q bias on)
tensor  emb      "token_embd.weight"  types q4_k q6_k q8_0
ltensor in_norm  "blk.%d.attn_norm.weight"  types f32
ltensor ffn_norm "blk.%d.ffn_norm.weight"  types f32
ltensor wq       "blk.%d.attn_q.weight"  types q4_k q6_k q8_0
ltensor wk       "blk.%d.attn_k.weight"  types q4_k q6_k q8_0
ltensor wv       "blk.%d.attn_v.weight"  types q4_k q6_k q8_0
ltensor wo       "blk.%d.attn_output.weight"  types q4_k q6_k q8_0
ltensor wgate    "blk.%d.ffn_gate.weight"  types q4_k q6_k q8_0
ltensor wup      "blk.%d.ffn_up.weight"  types q4_k q6_k q8_0
ltensor wdown    "blk.%d.ffn_down.weight"  types q4_k q6_k q8_0
ltensor bq       "blk.%d.attn_q.bias"  types f32
ltensor bk       "blk.%d.attn_k.bias"  types f32
ltensor bv       "blk.%d.attn_v.bias"  types f32
tensor  out_norm "output_norm.weight"  types f32
tensor  head     "output.weight" optional  types q4_k q6_k q8_0

u32 vocab  = rows(emb)

act x      dim rows
act xn     dim rows
act qkv    qkvd rows
act att    qd rows
act gu     2 * ff rows
view up    = gu + ff
act logits vocab

state kc   nkv * MAXSEQ * hd * kvb
state vc   nkv * MAXSEQ * hd * kvb
rope  rp   static theta=theta dims=hd

; qnorm / knorm: no q / k norm (flags), but a kernel may read 128 floats
; there all the same (the dense engine reserves a head of them): any f32
; vector of the layer
graph forward
  embed w=emb out=x k=dim
  for L in nlayer
    norm in=x out=xn weight=in_norm[L] eps=eps k=dim m=dim
    matmul w=wq[L] w1=wk[L] w2=wv[L] in=xn out=qkv k=dim ldy=qkvd
    ; flags: FP16 KV (fast), the biases
    rope_kv in=qkv out=qkv qnorm=in_norm[L] knorm=in_norm[L] bq=bq[L] bk=bk[L] bv=bv[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=6
    attention in=qkv out=att qnorm=in_norm[L] knorm=in_norm[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=2 k=qd
    matmul w=wo[L] in=att out=x add=1 m=dim k=qd
    norm in=x out=xn weight=ffn_norm[L] eps=eps k=dim m=dim
    ; gate|up: one product in a prompt chunk, two in a decode step (the
    ; dense engine's launches)
    if CHUNK
      matmul w=wgate[L] w1=wup[L] in=xn out=gu k=dim
    else
      matmul w=wgate[L] in=xn out=gu k=dim
      matmul w=wup[L] in=xn out=up k=dim
    end
    swiglu in=gu in2=up out=gu m=ff k=ff ldy=2*ff
    matmul w=wdown[L] in=gu out=x add=1 m=dim k=ff
  end
end

graph head
  if CHUNK
    last_row in=x out=x k=dim
  end
  norm in=x out=xn weight=out_norm eps=eps k=dim
  matmul w=head|emb in=xn out=logits m=vocab k=dim
  argmax in=logits m=vocab k=vocab
end

endfamily
