#!/usr/bin/env python3
"""Write a synthetic GGUF with a real model's header: the same metadata,
tensor names, shapes and quant types, and a byte-level tokenizer with the
model's special tokens at their real IDs. The tensor data is zero (a sparse
file), so the file costs no disk space and a model never has to be
downloaded. A GPU engine linked against trace_nvrm.asm launches the same
kernels with the same shapes for it as for the real file.

usage: synth_gguf.py MODEL OUT.gguf [--layers N]
  MODEL  qwen3-4b      Qwen3-4B Q4_K_M (llama-quantize's type mix)
         qwen3-0.6b    Qwen3-0.6B Q8_0
         qwen2.5-3b    Qwen2.5-3B Q4_K_M (q, k and v biases, no q / k norm)
         qwen35-0.8b   Qwen3.5-0.8B Q8_0 (hybrid: 3 DeltaNet + 1 attention layer)
         qwen35-4b     Qwen3.5-4B Q4_K_M (Unsloth's type mix); layer 1 has a norm
                       between ffn_gate and ffn_up, so gate and up are apart
  --layers N  keep the first N layers (the default is the model's count)
"""
import argparse
import struct

F32, Q8_0, Q4_K, Q5_K, Q6_K = 0, 8, 12, 13, 14
BLOCK = {F32: (1, 4), Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176), Q6_K: (256, 210)}
ALIGN = 32


def byte_alphabet():
    """GPT-2's byte-level alphabet, in the order its vocabulary starts with."""
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]


QWEN_SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>",
                "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
                "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
                "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
                "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
                "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
                "<think>", "</think>"]
QWEN35_SPECIAL = ["<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>",
                  "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>"]
USER_DEFINED = {"<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"}


# Qwen's first merges, whose results are tokens 256.. in its vocabulary
MERGES = ["Ġ Ġ", "ĠĠ ĠĠ", "i n", "Ġ t", "ĠĠĠĠ ĠĠĠĠ", "e r", "ĠĠ Ġ", "o n", "Ġ a", "r e"]


def vocab(n, first_special, special):
    tokens = byte_alphabet() + [m.replace(" ", "") for m in MERGES]
    tokens += ["[UNUSED%d]" % i for i in range(len(tokens), first_special)]
    types = [1] * len(tokens)
    for t in special:
        tokens.append(t)
        types.append(4 if t in USER_DEFINED else 3)
    while len(tokens) < n:
        tokens.append("[PAD%d]" % len(tokens))
        types.append(5)
    return tokens, types


def more_bits(i, n):
    # llama-quantize's use_more_bits(): the layers Q4_K_M gives Q6_K attn_v and ffn_down
    return i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2


def qwen3(c, layers, mix):
    d, ff, hq, hkv, hd = c["dim"], c["ff"], c["heads"], c["kv_heads"], 128
    t = [("output_norm.weight", (d,), F32),
         ("token_embd.weight", (d, c["vocab"]), mix("embd", 0))]
    for i in range(layers):
        p = "blk.%d." % i
        t += [(p + "attn_k.weight", (d, hkv * hd), mix("k", i)),
              (p + "attn_k_norm.weight", (hd,), F32),
              (p + "attn_norm.weight", (d,), F32),
              (p + "attn_output.weight", (hq * hd, d), mix("o", i)),
              (p + "attn_q.weight", (d, hq * hd), mix("q", i)),
              (p + "attn_q_norm.weight", (hd,), F32),
              (p + "attn_v.weight", (d, hkv * hd), mix("v", i)),
              (p + "ffn_down.weight", (ff, d), mix("down", i)),
              (p + "ffn_gate.weight", (d, ff), mix("gate", i)),
              (p + "ffn_norm.weight", (d,), F32),
              (p + "ffn_up.weight", (d, ff), mix("up", i))]
    meta = {"general.architecture": "qwen3", "general.name": c["name"] + " (synthetic)",
            "qwen3.block_count": layers, "qwen3.context_length": 40960,
            "qwen3.embedding_length": d, "qwen3.feed_forward_length": ff,
            "qwen3.attention.head_count": hq, "qwen3.attention.head_count_kv": hkv,
            "qwen3.rope.freq_base": 1000000.0, "qwen3.attention.layer_norm_rms_epsilon": 1e-6,
            "qwen3.attention.key_length": hd, "qwen3.attention.value_length": hd}
    tok = {"tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.eos_token_id": 151645,
           "tokenizer.ggml.padding_token_id": 151643, "tokenizer.ggml.bos_token_id": 151643,
           "tokenizer.ggml.add_bos_token": False}
    return meta, t, 151643, QWEN_SPECIAL, tok


def qwen2(c, layers, mix):
    d, ff, hq, hkv, hd = c["dim"], c["ff"], c["heads"], c["kv_heads"], c["dim"] // c["heads"]
    t = [("output_norm.weight", (d,), F32),
         ("token_embd.weight", (d, c["vocab"]), mix("embd", 0))]
    for i in range(layers):
        p = "blk.%d." % i
        t += [(p + "attn_k.bias", (hkv * hd,), F32),
              (p + "attn_k.weight", (d, hkv * hd), mix("k", i)),
              (p + "attn_norm.weight", (d,), F32),
              (p + "attn_output.weight", (hq * hd, d), mix("o", i)),
              (p + "attn_q.bias", (hq * hd,), F32),
              (p + "attn_q.weight", (d, hq * hd), mix("q", i)),
              (p + "attn_v.bias", (hkv * hd,), F32),
              (p + "attn_v.weight", (d, hkv * hd), mix("v", i)),
              (p + "ffn_down.weight", (ff, d), mix("down", i)),
              (p + "ffn_gate.weight", (d, ff), mix("gate", i)),
              (p + "ffn_norm.weight", (d,), F32),
              (p + "ffn_up.weight", (d, ff), mix("up", i))]
    meta = {"general.architecture": "qwen2", "general.name": c["name"] + " (synthetic)",
            "qwen2.block_count": layers, "qwen2.context_length": 32768,
            "qwen2.embedding_length": d, "qwen2.feed_forward_length": ff,
            "qwen2.attention.head_count": hq, "qwen2.attention.head_count_kv": hkv,
            "qwen2.rope.freq_base": 1000000.0, "qwen2.attention.layer_norm_rms_epsilon": 1e-6}
    tok = {"tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.eos_token_id": 151645,
           "tokenizer.ggml.padding_token_id": 151643, "tokenizer.ggml.bos_token_id": 151643,
           "tokenizer.ggml.add_bos_token": False}
    return meta, t, 151643, QWEN_SPECIAL[:22], tok


def qwen35(c, layers, mix):
    d, ff, hq, hkv, hd = c["dim"], c["ff"], c["heads"], c["kv_heads"], 256
    inner, groups, rank, state = c.get("inner", 2048), 16, c.get("rank", 16), 128
    conv = inner + 2 * groups * state
    mix = mix or (lambda role, i: Q8_0)
    t = [("output_norm.weight", (d,), F32), ("token_embd.weight", (d, c["vocab"]), mix("embd", 0))]
    for i in range(layers):
        p = "blk.%d." % i
        if i % 4 != 3:
            t += [(p + "attn_gate.weight", (d, inner), mix("attn_gate", i)),
                  (p + "attn_norm.weight", (d,), F32),
                  (p + "attn_qkv.weight", (d, conv), mix("qkv", i))]
        else:
            t += [(p + "attn_k.weight", (d, hkv * hd), mix("k", i)),
                  (p + "attn_k_norm.weight", (hd,), F32),
                  (p + "attn_norm.weight", (d,), F32),
                  (p + "attn_output.weight", (hq * hd, d), mix("o", i)),
                  (p + "attn_q.weight", (d, 2 * hq * hd), mix("q", i)),
                  (p + "attn_q_norm.weight", (hd,), F32),
                  (p + "attn_v.weight", (d, hkv * hd), mix("v", i))]
        ffn = [(p + "ffn_down.weight", (ff, d), mix("down", i)),
               (p + "ffn_gate.weight", (d, ff), mix("gate", i)),
               (p + "ffn_up.weight", (d, ff), mix("up", i)),
               (p + "post_attention_norm.weight", (d,), F32)]
        if i in c.get("apart", ()):
            ffn[2], ffn[3] = ffn[3], ffn[2]     # a tensor between ffn_gate and ffn_up
        t += ffn
        if i % 4 != 3:
            t += [(p + "ssm_a", (rank,), F32),
                  (p + "ssm_alpha.weight", (d, rank), mix("alpha", i)),
                  (p + "ssm_beta.weight", (d, rank), mix("beta", i)),
                  (p + "ssm_conv1d.weight", (4, conv), F32),
                  (p + "ssm_dt.bias", (rank,), F32),
                  (p + "ssm_norm.weight", (state,), F32),
                  (p + "ssm_out.weight", (inner, d), mix("ssm_out", i))]
    a = "qwen35."
    meta = {"general.architecture": "qwen35", "general.name": c["name"] + " (synthetic)",
            a + "block_count": layers, a + "context_length": 262144,
            a + "embedding_length": d, a + "feed_forward_length": ff,
            a + "attention.head_count": hq, a + "attention.head_count_kv": hkv,
            a + "rope.dimension_sections": [11, 11, 10, 0], a + "rope.freq_base": 10000000.0,
            a + "attention.layer_norm_rms_epsilon": 1e-6, a + "attention.key_length": hd,
            a + "attention.value_length": hd, a + "ssm.conv_kernel": 4, a + "ssm.state_size": state,
            a + "ssm.group_count": groups, a + "ssm.time_step_rank": rank,
            a + "ssm.inner_size": inner, a + "full_attention_interval": 4,
            a + "rope.dimension_count": 64}
    tok = {"tokenizer.ggml.pre": "qwen35", "tokenizer.ggml.eos_token_id": 248046,
           "tokenizer.ggml.padding_token_id": 248055}
    return meta, t, 248044, QWEN_SPECIAL + QWEN35_SPECIAL, tok


def q4_k_m(n):
    def mix(role, i):
        if role == "embd":
            return Q6_K
        if role in ("v", "down"):
            return Q6_K if more_bits(i, n) else Q4_K
        return Q4_K
    return mix


def qwen35_q4_k_m(n):
    # Unsloth's Qwen3.5-4B-Q4_K_M: the types of its 32 layers
    q6_down = {0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30, 31}
    q6_v = {3, 7, 11, 15, 27}
    def mix(role, i):
        if role == "embd":
            return Q6_K
        if role in ("qkv", "ssm_out"):
            return Q5_K
        if role in ("alpha", "beta"):
            return Q8_0
        if role == "down":
            return Q6_K if i in q6_down else Q4_K
        if role == "v":
            return Q6_K if i in q6_v else Q4_K
        return Q4_K
    return mix


MODELS = {
    "qwen3-4b": (qwen3, dict(name="Qwen3-4B", dim=2560, ff=9728, heads=32, kv_heads=8,
                             vocab=151936, layers=36), q4_k_m),
    "qwen3-0.6b": (qwen3, dict(name="Qwen3-0.6B", dim=1024, ff=3072, heads=16, kv_heads=8,
                               vocab=151936, layers=28), lambda n: lambda role, i: Q8_0),
    "qwen2.5-3b": (qwen2, dict(name="Qwen2.5-3B-Instruct", dim=2048, ff=11008, heads=16, kv_heads=2,
                               vocab=151936, layers=36), q4_k_m),
    "qwen35-0.8b": (qwen35, dict(name="Qwen3.5-0.8B", dim=1024, ff=3584, heads=8, kv_heads=2,
                                 vocab=248320, layers=24), None),
    "qwen35-4b": (qwen35, dict(name="Qwen3.5-4B", dim=2560, ff=9216, heads=16, kv_heads=4,
                               vocab=248320, layers=32, inner=4096, rank=32, apart=(1,)),
                  qwen35_q4_k_m),
}


def gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv(key, v):
    out = gstr(key)
    if isinstance(v, str):
        return out + struct.pack("<I", 8) + gstr(v)
    if isinstance(v, float):
        return out + struct.pack("<If", 6, v)
    if isinstance(v, bool):
        return out + struct.pack("<IB", 7, v)
    if isinstance(v, int):
        return out + struct.pack("<II", 4, v)
    if isinstance(v[0], str):
        return out + struct.pack("<IIQ", 9, 8, len(v)) + b"".join(gstr(s) for s in v)
    return out + struct.pack("<IIQ", 9, 5, len(v)) + struct.pack("<%di" % len(v), *v)


def tensor_bytes(shape, ty):
    per, size = BLOCK[ty]
    assert shape[0] % per == 0, (shape, ty)
    n = shape[0] // per * size
    for x in shape[1:]:
        n *= x
    return n


def build(model, layers=None):
    arch, c, mixf = MODELS[model]
    n = layers or c["layers"]
    meta, tensors, first_special, special, tok = arch(c, n, mixf(c["layers"]) if mixf else None)
    tokens, types = vocab(c["vocab"], first_special, special)
    meta.update({"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens,
                 "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": MERGES})
    meta.update(tok)
    meta["general.alignment"] = ALIGN
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)))
    for k, v in meta.items():
        head += kv(k, v)
    off = 0
    for name, shape, ty in tensors:
        head += gstr(name) + struct.pack("<I", len(shape)) + struct.pack("<%dQ" % len(shape), *shape)
        head += struct.pack("<IQ", ty, off)
        off += -(-tensor_bytes(shape, ty) // ALIGN) * ALIGN
    head += bytes(-len(head) % ALIGN)
    return bytes(head), off, len(tensors)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("out")
    ap.add_argument("--layers", type=int)
    a = ap.parse_args()
    head, data, nt = build(a.model, a.layers)
    with open(a.out, "wb") as f:
        f.write(head)
        f.truncate(len(head) + data)
    print("%s: %s, %d tensors, %d header bytes, %d data bytes (zero, sparse)"
          % (a.out, a.model, nt, len(head), data))


if __name__ == "__main__":
    main()
