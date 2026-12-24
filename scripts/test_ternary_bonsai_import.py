#!/usr/bin/env python3
"""Check rejection of unsupported layouts and preservation of packed rows."""

from io import BytesIO
from types import SimpleNamespace
import math
import struct
import unittest

from export_gguf_qwen3 import GGUFReader, TensorInfo, TensorSpec, validate_tensors
from export_gguf_ternary_bonsai import BonsaiPlan, Q2_0, hadamard_signs, model_config, write_asmbin, write_slot
from export_weights import ExportError


class Index(GGUFReader):
    def __init__(self, metadata, tensors=None, data=b""):
        self.metadata = metadata
        self.tensors = {} if tensors is None else tensors
        self.file = BytesIO(data)
        self.data_start, self.size = 0, len(data)


def fixture_index():
    prefix = "qwen35."
    dims = {"embedding_length": 1024, "feed_forward_length": 3072, "block_count": 2,
            "attention.head_count": 8, "attention.head_count_kv": 2, "attention.key_length": 256,
            "attention.value_length": 256, "rope.dimension_count": 64, "ssm.group_count": 4,
            "ssm.time_step_rank": 16, "ssm.state_size": 128, "ssm.conv_kernel": 4,
            "full_attention_interval": 2, "context_length": 4096, "ssm.inner_size": 2048,
            "rope.freq_base": 1e7, "attention.layer_norm_rms_epsilon": 1e-6}
    g = Index({"general.architecture": "qwen35", "tokenizer.ggml.tokens": [None] * 248078,
               **{prefix + k: v for k, v in dims.items()}})
    c = model_config(g, 32)
    p = "prism.hadamard."
    plan = BonsaiPlan(c)
    projected = {x.name for x in plan.tensors() if x.matrix is not None} - {plan.embed.name}
    g.metadata.update({p + "version": 1, p + "block_size": 1024,
                       p + "transform": "normalized-sylvester-walsh-hadamard", p + "axis": "input-last-dimension",
                       p + "sign_mode": "explicit", p + "gdn_v_grouped": True,
                       p + "inverse_weight_names": ["token_embd.weight"], p + "weight_names": sorted(projected),
                       p + "sign_widths": [3072, 1024, 2048], p + "sign_values": [-1] * 3072 + [1] * 1024 + [1, -1] * 1024})
    return g, plan


class BonsaiImport(unittest.TestCase):
    def test_moves_sign_vectors_to_wire_order(self):
        g, plan = fixture_index()
        self.assertEqual(hadamard_signs(g, plan), b"\x01" * 1024 + b"\x01\xff" * 1024 + b"\xff" * 3072)
        for suffix, value in (("sign_widths", [3072, 3072, 2048]), ("inverse_weight_names", []),
                              ("sign_values", [0] * 6144), ("weight_names", []), ("block_size", 512)):
            with self.subTest(suffix=suffix):
                altered = Index({**g.metadata, "prism.hadamard." + suffix: value})
                with self.assertRaisesRegex(ExportError, "[Hh]adamard"):
                    hadamard_signs(altered, plan)

    def test_v3_header_and_descriptor_offsets(self):
        g, full = fixture_index()
        # Two token rows suffice to distinguish the embedding and output.
        plan = BonsaiPlan(dict(full.c, vocab=2))
        data = BytesIO()
        for t in plan.tensors():
            n = t.matrix.row_bytes(t.dims[0]) * t.dims[1] if t.matrix else 4 * math.prod(t.dims)
            g.tensors[t.name] = TensorInfo(t.dims, 42 if t.matrix else 0, data.tell())
            data.write((b"\x11" if t is plan.head else b"\0") * n)
        g.file, g.size = data, data.tell()
        validate_tensors(g, plan)
        out = BytesIO()
        signs = hadamard_signs(g, plan)
        write_asmbin(out, g, plan, b"tok", 2, signs)
        buf = out.getvalue()
        size, head, reserved, table = struct.unpack_from("<4Q", buf, 104)
        self.assertEqual((size, reserved, table), (len(buf), 0, 256))
        self.assertEqual(buf[head:head+576], b"\x11" * 576)
        self.assertEqual(struct.unpack_from("<I", buf, 168), (11,))
        off, = struct.unpack_from("<Q", buf, 216)
        self.assertEqual(buf[off:off+len(signs)], signs)
        self.assertEqual(buf[224:256], bytes(32))
        self.assertEqual(struct.unpack_from("<II", buf, table), (1, 0))
        self.assertEqual(struct.unpack_from("<II", buf, table+136), (0, 0))

    def test_refuses_missing_group_geometry_and_other_rope(self):
        g, _ = fixture_index()
        for key, value in (("qwen35.ssm.group_count", 3), ("qwen35.rope.dimension_count", 8),
                           ("qwen35.rope.scaling.type", "yarn"), ("qwen35.rope.scale_linear", 2.0),
                           ("qwen35.rope.freq_base", 1e50), ("qwen35.attention.layer_norm_rms_epsilon", 1e-50)):
            with self.subTest(key=key), self.assertRaises(ExportError):
                model_config(Index({**g.metadata, key: value}), 32)

    def test_copies_head_fragments_and_transposes_fp32_conv(self):
        q, k, v = (TensorSpec(name, (64, n), Q2_0) for name, n in (("q", 4), ("k", 1), ("v", 1)))
        marks = [bytes([n]) * 18 for n in range(6)]
        tensors = {"q": TensorInfo(q.dims, 42, 0), "k": TensorInfo(k.dims, 42, 72), "v": TensorInfo(v.dims, 42, 90)}
        g = Index({}, tensors, b"".join(marks))
        out = BytesIO()
        write_slot(out, g, dict(dim=64, heads=2, hd=1), (q, k, v), qgate=True)
        self.assertEqual(out.getvalue(), b"".join(marks[i] for i in (0, 2, 4, 5, 1, 3)))

        g.file.seek(18)
        g.file.write(struct.pack("<e", float("inf")))
        with self.assertRaisesRegex(ExportError, "non-finite Q2_0"):
            write_slot(BytesIO(), g, dict(dim=64, heads=2, hd=1), (q, k, v), qgate=True)

        conv = TensorSpec("conv", (4, 3))
        src = struct.pack("<12i", *range(12))  # compare the bytes, including subnormal FP32 bit patterns
        g = Index({}, {"conv": TensorInfo(conv.dims, 0, 0)}, src)
        out = BytesIO()
        write_slot(out, g, {}, (conv,), conv=True)
        expected = (0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11)
        self.assertEqual(out.getvalue(), struct.pack("<12i", *expected))
        g.file.seek(len(src) - 4)
        g.file.write(struct.pack("<f", float("nan")))
        with self.assertRaisesRegex(ExportError, "non-finite F32"):
            write_slot(BytesIO(), g, {}, (conv,), conv=True)
        with self.assertRaisesRegex(ExportError, "past end"):
            validate_tensors(Index({}, g.tensors, src[:-1]), SimpleNamespace(tensors=lambda: (conv,)))


if __name__ == "__main__":
    unittest.main()
