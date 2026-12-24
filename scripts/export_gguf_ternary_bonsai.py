#!/usr/bin/env python3
"""Copy Prism's Q2_0 Hadamard-folded Qwen3.5 text model into .asmbin v3."""

import argparse
import os
import struct
import sys

import numpy as np

from export_gguf_qwen3 import (
    GGUFReader, MatrixLayout, TensorSpec, gguf_bpe_blob, positive_float32,
    read_weights, validate_tensors, write_tensor,
)
from export_weights import (
    DESC_STRIDE, FLAG2_ATTN_OUT_GATE, FLAG2_NORMS_1PW_BAKED, FLAG_FP16_SCALES,
    FLAG_QK_NORM, HEADER_SIZE_V3, HT_MASK, LAYER_TYPE_FULL_ATTN, LAYER_TYPE_LINEAR_ATTN,
    MAGIC, MAX_K, N_DESC_SLOTS, VERSION_V3, ExportError, atomic_output, pad64,
)

Q2_0 = MatrixLayout("Q2_0", 42, 64, 18)
HADAMARD_BLOCK = 1024
FLAG2_TERNARY = 8  # HDR_FLAG2_TERNARY in shared/constants.inc
EOS = (248046, 248044)
TOKEN_IDS = {248044: "<|endoftext|>", 248045: "<|im_start|>", 248046: "<|im_end|>",
             248068: "<think>", 248069: "</think>", 846: "user", 74455: "assistant",
             198: "Ċ", 271: "ĊĊ"}
HDR = struct.Struct("<4s9I2f4I7Q8xQQ8I10IQ32x")


def model_config(gguf, cap):
    f = gguf.field
    if f("general.architecture", str) != "qwen35" or f("general.type", str, "model") != "model":
        raise ExportError("expected a dense Qwen3.5 text model")
    if f("split.count", int, 1) != 1 or f("split.no", int, 0) != 0:
        raise ExportError("split GGUF files are unsupported")
    if (any(k.startswith("qwen35.rope.scaling.") for k in gguf.metadata)
            or f("qwen35.rope.scale_linear", float, 1.0) != 1.0):
        raise ExportError("only unscaled text RoPE is supported")
    dim = f("qwen35.embedding_length", int)
    hidden = f("qwen35.feed_forward_length", int)
    layers = f("qwen35.block_count", int)
    heads = f("qwen35.attention.head_count", int)
    kv = f("qwen35.attention.head_count_kv", int)
    hd = f("qwen35.attention.key_length", int)
    rot = f("qwen35.rope.dimension_count", int)
    hk = f("qwen35.ssm.group_count", int)
    hv = f("qwen35.ssm.time_step_rank", int)
    state = f("qwen35.ssm.state_size", int)
    conv = f("qwen35.ssm.conv_kernel", int)
    interval = f("qwen35.full_attention_interval", int)
    context = f("qwen35.context_length", int)
    qdim = heads * hd
    val = hv * state
    if (not 0 < dim <= MAX_K or not 0 < qdim <= MAX_K or not 0 < hidden <= 17408
            or any(k % HADAMARD_BLOCK for k in (dim, qdim, hidden))
            or not 2 <= layers <= 64 or not 2 <= interval <= layers
            or not 1 <= kv <= heads or heads % kv
            or not 32 <= hd <= 256 or hd % 32 or f("qwen35.attention.value_length", int) != hd
            or not 0 < rot <= hd or rot % 16
            or not 1 <= hk <= hv <= 48 or hv % hk or state != 128 or conv != 4
            or val != qdim or f("qwen35.ssm.inner_size", int) != val):
        raise ExportError("unsupported Hadamard Qwen3.5 attention or DeltaNet geometry")
    seq = min(context, 4096) if cap is None else cap
    if not 0 < seq <= min(context, 0xFFFFFFFF):
        raise ExportError("--max-seq-len must fit the GGUF context")
    eps = f("qwen35.attention.layer_norm_rms_epsilon", float)
    theta = f("qwen35.rope.freq_base", float)
    eps = positive_float32(eps, "RMS epsilon")
    theta = positive_float32(theta, "RoPE base")
    vocab = len(f("tokenizer.ggml.tokens", list))
    if not max(TOKEN_IDS) < vocab <= 0xFFFFFFFF:
        raise ExportError("missing Qwen3.5 vocabulary entries")
    return dict(dim=dim, hidden=hidden, layers=layers, heads=heads, kv=kv, hd=hd, rot=rot, hk=hk, hv=hv,
                state=state, conv=conv, qdim=qdim, val=val, channels=2 * hk * state + val, ctx=seq, vocab=vocab,
                eps=eps, theta=theta, linear=tuple((i + 1) % interval != 0 for i in range(layers)))


def tokenizer(gguf):
    f = gguf.field
    t = "tokenizer.ggml."
    if (f(t + "model", str) != "gpt2" or f(t + "pre", str) != "qwen35"
            or f(t + "eos_token_id", int) != EOS[0] or f(t + "add_bos_token", bool, False)
            or f(t + "add_eos_token", bool, False)):
        raise ExportError("expected the Qwen3.5 BPE tokenizer without automatic BOS/EOS")
    kinds = f(t + "token_type", list)
    first_pad = kinds.index(5) if 5 in kinds else len(kinds)
    if first_pad <= max(TOKEN_IDS) or any(x != 5 for x in kinds[first_pad:]):
        raise ExportError("unused vocabulary IDs must only form a trailing range")
    return gguf_bpe_blob(gguf, TOKEN_IDS, EOS[1]), first_pad


class BonsaiPlan:
    def __init__(self, c):
        self.c = c
        dim, hidden, qdim = c["dim"], c["hidden"], c["qdim"]
        kvdim, channels, val, hv = c["kv"] * c["hd"], c["channels"], c["val"], c["hv"]
        self.specs = {}

        def add(name, dims, matrix=None):
            spec = TensorSpec(name, dims, matrix)
            self.specs[name] = spec
            return spec

        self.embed = add("token_embd.weight", (dim, c["vocab"]), Q2_0)
        self.head = add("output.weight", (dim, c["vocab"]), Q2_0)
        self.norm = add("output_norm.weight", (dim,))
        self.layers = []
        for i, linear in enumerate(c["linear"]):
            prefix = f"blk.{i}."

            def f32(name, *dims):
                return add(prefix + name, dims)

            def q2(name, cols, rows):
                return add(prefix + name + ".weight", (cols, rows), Q2_0)

            slots = {
                0: (f32("attn_norm.weight", dim),),
                1: (f32("post_attention_norm.weight", dim),),
                4: (q2("ffn_gate", dim, hidden), q2("ffn_up", dim, hidden)),
                5: (q2("ffn_down", hidden, dim),),
            }
            if linear:
                slots.update({
                    2: (q2("attn_qkv", dim, channels), q2("attn_gate", dim, val)),
                    3: (q2("ssm_out", val, dim),),
                    6: (f32("ssm_conv1d.weight", c["conv"], channels),),
                    7: (f32("ssm_a", hv),),
                    8: (f32("ssm_dt.bias", hv),),
                    9: (f32("ssm_norm.weight", c["state"]),),
                    10: (f32("ssm_beta.weight", dim, hv),),
                    11: (f32("ssm_alpha.weight", dim, hv),),
                })
            else:
                slots.update({
                    2: (q2("attn_q", dim, 2 * qdim), q2("attn_k", dim, kvdim), q2("attn_v", dim, kvdim)),
                    3: (q2("attn_output", qdim, dim),),
                    6: (f32("attn_q_norm.weight", c["hd"]),),
                    7: (f32("attn_k_norm.weight", c["hd"]),),
                })
            self.layers.append(slots)

    def tensors(self):
        return self.specs.values()


def hadamard_signs(gguf, plan):
    p = "prism.hadamard."
    f = gguf.field
    contract = {"version": 1, "block_size": HADAMARD_BLOCK, "transform": "normalized-sylvester-walsh-hadamard",
                "axis": "input-last-dimension", "sign_mode": "explicit", "gdn_v_grouped": True,
                "inverse_weight_names": [plan.embed.name]}
    for key, value in contract.items():
        if f(p + key, type(value)) != value:
            raise ExportError(f"unsupported {p + key}")
    names = f(p + "weight_names", list)
    expected = {t.name for t in plan.tensors() if t.matrix is Q2_0} - {plan.embed.name}
    if not all(type(n) is str for n in names) or len(names) != len(expected) or set(names) != expected:
        raise ExportError("Hadamard weight list does not match the projected tensors")
    sizes = (plan.c["dim"], plan.c["qdim"], plan.c["hidden"])
    widths, values = f(p + "sign_widths", list), f(p + "sign_values", list)
    if (not all(type(n) is int and n > 0 for n in widths) or set(widths) != set(sizes)
            or len(widths) != len(set(widths)) or sum(widths) != len(values)
            or not all(type(s) is int and s in (-1, 1) for s in values)):
        raise ExportError("invalid Hadamard sign table")
    by_width, offset = {}, 0
    for width in widths:
        by_width[width] = bytes(s & 255 for s in values[offset:offset + width])
        offset += width
    return b"".join(by_width[n] for n in sizes)


def read_tensor(gguf, spec, size, start=0):
    gguf.file.seek(gguf.data_start + gguf.tensors[spec.name].offset + start)
    return read_weights(gguf, spec, size)


def write_slot(out, gguf, c, specs, *, conv=False, qgate=False):
    if conv:
        spec, = specs
        taps, channels = spec.dims
        data = read_tensor(gguf, spec, 4 * taps * channels)
        out.write(np.frombuffer(data, dtype="<f4").reshape(channels, taps).T.tobytes())
    elif qgate:
        # Input Q is [q_h | gate_h] per head. Emit all Q, then K/V, then all gates.
        q, k, v = specs
        head_bytes = c["hd"] * Q2_0.row_bytes(c["dim"])
        for h in range(c["heads"]):
            out.write(read_tensor(gguf, q, head_bytes, 2 * h * head_bytes))
        for spec in (k, v):
            write_tensor(out, gguf, spec)
        for h in range(c["heads"]):
            out.write(read_tensor(gguf, q, head_bytes, (2 * h + 1) * head_bytes))
    else:
        for spec in specs:
            write_tensor(out, gguf, spec)


def write_asmbin(out, gguf, plan, tok, limit, signs):
    c = plan.c
    out.write(bytes(HEADER_SIZE_V3))
    table = out.tell()
    out.write(bytes(DESC_STRIDE * c["layers"]))
    tok_start = pad64(out)
    out.write(tok)
    signs_start = pad64(out)
    out.write(signs)
    embed = pad64(out)
    write_tensor(out, gguf, plan.embed)
    layers = pad64(out)
    descs, mask = [], 0
    for i, slots in enumerate(plan.layers):
        linear = c["linear"][i]
        offs = [0] * N_DESC_SLOTS
        for slot, specs in sorted(slots.items()):
            offs[slot] = pad64(out)
            write_slot(out, gguf, c, specs, conv=linear and slot == 6, qgate=not linear and slot == 2)
        typ = LAYER_TYPE_LINEAR_ATTN if linear else LAYER_TYPE_FULL_ATTN
        mask |= int(linear) << i
        descs.append(struct.pack("<II16Q", typ, 0, *offs))
    norm = pad64(out)
    write_tensor(out, gguf, plan.norm)
    head = pad64(out)
    write_tensor(out, gguf, plan.head)
    size = pad64(out)
    out.seek(table)
    out.write(b"".join(descs))
    out.seek(0)
    out.write(HDR.pack(
        MAGIC, VERSION_V3, c["dim"], c["hidden"], c["layers"], c["heads"], c["kv"], c["hd"],
        c["vocab"], c["ctx"], c["eps"], c["theta"], *EOS, HT_MASK, FLAG_QK_NORM | FLAG_FP16_SCALES,
        tok_start, embed, layers, 0, norm, size, head, table, mask, c["hk"], c["hv"], c["state"], c["state"],
        c["conv"], c["rot"], FLAG2_ATTN_OUT_GATE | FLAG2_NORMS_1PW_BAKED | FLAG2_TERNARY, 0,
        *TOKEN_IDS, limit, signs_start,
    ))
    return size


def import_model(source, dest, max_seq_len=None):
    if os.path.exists(dest) and os.path.samefile(source, dest):
        raise ExportError("input GGUF and output .asmbin must be different files")
    with open(source, "rb") as src:
        gguf = GGUFReader(src)
        c = model_config(gguf, max_seq_len)
        plan = BonsaiPlan(c)
        validate_tensors(gguf, plan)
        signs = hadamard_signs(gguf, plan)
        tok, limit = tokenizer(gguf)
        os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
        with atomic_output(dest) as out:
            size = write_asmbin(out, gguf, plan, tok, limit, signs)
    print(f"Wrote {dest}: .asmbin v3 Q2_0 Hadamard, {size:,} bytes, "
          f"{c['layers']} layers, {c['vocab']} tokens, context {c['ctx']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gguf", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-seq-len", type=int, help="text context limit (default: min(4096, GGUF context))")
    args = p.parse_args()
    try:
        import_model(args.gguf, args.out, args.max_seq_len)
    except (ExportError, OSError, UnicodeError, OverflowError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
