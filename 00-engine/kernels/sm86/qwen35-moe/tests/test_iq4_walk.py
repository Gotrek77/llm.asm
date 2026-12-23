"""Run grouped IQ4_XS and account for each routed activation and weight load."""
from collections import Counter
from pathlib import Path
import struct
import sys

import numpy as np

from sass_emu import Kernels, Memory


class CheckedMemory(Memory):
    def __init__(self):
        super().__init__()
        self.regions = []

    def alloc(self, nbytes, align=256):
        va = super().alloc(nbytes, align)
        self.regions.append((va, va + nbytes))
        return va

    def check(self, va, n):
        if not any(lo <= va and va + n <= hi for lo, hi in self.regions):
            raise MemoryError(f"outside allocation: {va:#x} + {n}")

    def read(self, va, n):
        self.check(va, n)
        return super().read(va, n)

    def write(self, va, data):
        self.check(va, len(data))
        super().write(va, data)

    def buf(self, a):
        va = self.alloc(a.nbytes)
        self.put(va, a)
        return va


class Trace(CheckedMemory):
    tracing = False

    def read(self, va, n):
        if self.tracing:
            for tensor in self.weights:
                if tensor <= va < tensor + self.experts * self.stride:
                    self.reads[tensor, (va - tensor) // self.stride] += n
            if self.act <= va < self.end:
                self.tokens[(va - self.act) // self.vector] += n
        return super().read(va, n)

    def write(self, va, data):
        if self.tracing:
            assert len(data) == 4 and va in self.outputs, hex(va)
            self.outputs.remove(va)
        return super().write(va, data)


def schedule(k, mem, ids, src, values):
    jobs = mem.alloc(ids.size * 8)
    params = struct.pack('<QQI', src, jobs, ids.size)
    gx, gy = ids.size//4, 1
    original = activation = mem.buf(values)
    if packed:
        activation = mem.alloc(values.nbytes)
        gy += (values.size + gx*512 - 1)//(gx*512)
        params += struct.pack('<II4xQQ', gx, values.size//4, original, activation)
    k.launch('k_q4_moe_group', (gx, gy), 128, params, mem, regs=27, shmem=1024)
    if packed:
        expect = values.reshape(-1, 4, 32).transpose(0, 2, 1)
        assert mem.read(activation, values.nbytes) == expect.tobytes()
    seen = Counter()
    ref = []
    for slot in np.argsort(ids.ravel(), kind='stable'):
        expert = int(ids.ravel()[slot])
        ref.append((4*expert + seen[expert] % 4, slot))
        seen[expert] += 1
    assert mem.read(jobs, ids.size*8) == np.array(ref, '<u4').tobytes()
    return jobs, original, activation


def check(k, ids, tile, width=2048, hidden=512, experts=256):
    n, topk = ids.shape
    blocks = width // 256
    stride = blocks * 136
    tiles = (hidden + 3) // 4
    m = Trace()
    m.experts, m.stride, m.vector = experts, hidden * stride, width * 4
    rng = np.random.default_rng(528*n + tile)
    src = m.buf(ids)
    values = rng.standard_normal((n, width)).astype('<f4')
    jobs, original, m.act = schedule(k, m, ids, src, values)
    m.weights = [m.alloc(m.experts * m.stride) for _ in range(2)]
    m.end = m.act + n * m.vector
    sup, ref = (m.buf(np.full((ids.size, hidden), np.nan, '<f4')) for _ in range(2))
    slots = np.flatnonzero(ids.ravel() < experts)
    counts = Counter(map(int, ids.ravel()[slots]))
    rows = range(tile * 4, min(hidden, tile * 4 + 4))
    for expert in sorted(counts):
        for w in m.weights:
            data = rng.integers(256, size=(len(rows), blocks, 136), dtype='u1')
            d = rng.uniform(-.00002, .00002, (len(rows), blocks, 1)).astype('<f2')
            data[:, :, :2] = d.view('u1')
            # Each pair of blocks covers all low/high nibble combinations.
            data[:, :, 8:] = np.arange(blocks * 128, dtype='u1').reshape(blocks, 128)
            # A permutation of all 64 six-bit scales. Scatter bits
            # 4:5 into the halfword, 0:3 into the packed nibbles.
            scales = (np.arange(8 * blocks, dtype='<u4') * 17).reshape(blocks, 8) % 64
            shifts = np.arange(8, dtype='<u4')
            hi = ((scales >> 4) << (shifts * 2)).sum(axis=1).astype('<u2')
            lo = ((scales & 15) << (shifts * 4)).sum(axis=1).astype('<u4')
            data[:, :, 2:4] = hi.view('u1').reshape(blocks, 2)
            data[:, :, 4:8] = lo.view('u1').reshape(blocks, 4)
            m.put(w + (expert * hidden + tile * 4) * stride, data)
    m.tokens, m.reads = Counter(), Counter()
    m.outputs = {sup + 4 * (s * hidden + r) for s in slots for r in rows}
    args = struct.pack('<QII4QIII', jobs, ids.size, hidden, *m.weights, m.act, sup,
                       topk.bit_length()-1, width, stride)
    height = ids.size//4
    ctas = [(tile, j, 0) for j in range(height + 1)] + [(tiles, 0, 0)]
    rng.shuffle(ctas)
    m.tracing = True
    # Warp accepts the highest register index. Keep the SM86 QMD margin
    # (dense/README.md, REGISTER_COUNT_V) in the 96-register launch.
    k.launch('k_q4_moe_iq4xs_walk', (tiles + 1, height + 1), 128, args, m,
             regs=91, shmem=1024, ctas=ctas)
    m.tracing = False
    assert not m.outputs
    # Per lane per 136-byte block: two U16 headers, one U32 and eight U8.
    reads = {(w, e): ((c + 3)//4) * len(rows) * 32 * blocks * 16
             for e, c in counts.items() for w in m.weights}
    assert m.reads == reads, (m.reads, reads)
    assert m.tokens == {i: c * len(rows) * m.vector for i, c in Counter(slots//topk).items()}
    solo = struct.pack('<5Q4I', *m.weights, original, ref, src, hidden, width, stride, topk)
    if len(slots):
        k.launch('k_moe_gate_up_swiglu_iq4xs', (tiles, topk, n), 128, solo, m, regs=64,
                 shmem=1024, ctas=[(tile, int(s % topk), int(s // topk)) for s in slots])
    got = m.get(sup, '<u4', ids.size * hidden)
    np.testing.assert_array_equal(got, m.get(ref, '<u4', got.size))
    assert np.isfinite(got.view('<f4')).sum() == len(slots) * len(rows)
    print(f'n={n} routes={len(slots)} experts={len(counts)} '
          f'weight_lane_bytes={sum(reads.values())} solo exact', flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[2:] not in ([], ['--x4']):
        raise SystemExit('usage: test_iq4_walk.py KERNELS.O [--x4]')
    packed = sys.argv[2:] == ['--x4']
    kernels = Kernels.from_object(Path(sys.argv[1]))
    # The first group of expert 255 starts at lane 3 of a four-job slice.
    check(kernels, np.array([1]*3 + [255]*13, '<u4').reshape(2, 8), 0)
    mixed = np.array([e for e in range(1, 8) for _ in range(e)] + [255]*4, '<u4')
    np.random.default_rng(378).shuffle(mixed)
    check(kernels, mixed.reshape(4, 8), 127)
    check(kernels, np.arange(16, dtype='<u4').reshape(2, 8), 1)
    # Two full ballot rounds, with groups of 1, 2, 3 and 4 on top-8 rows.
    pp8 = np.arange(64, dtype='<u4').reshape(8, 8)
    pp8[:, 0] = 255
    pp8[:3, 1] = 0
    pp8[3:5, 1] = 1
    check(kernels, pp8, 127)
    # Five matches starting at sorted slot 31: the first leader must
    # reach across both a CTA slice and a ballot boundary, then leave
    # the final slot to the second leader.
    tail = np.arange(36, dtype='<u4').reshape(9, 4)
    tail[-5:, -1] = 255
    check(kernels, tail, 0, width=256, hidden=3)
    # Cross multiple ballot rounds at the largest short-prefill width.
    many = np.tile(np.arange(8, dtype='<u4'), (15, 1))
    many[::2, 7] = 255
    check(kernels, many, 63)

    # Unequal hidden and input widths, odd block count and a partial CTA.
    check(kernels, np.tile(np.arange(4, dtype='<u4'), (3, 1)), 16, 768, 66, 32)
    check(kernels, np.tile(np.arange(16, dtype='<u4'), (2, 1)), 31, 1024, 128, 64)
    # Largest dispatch the host accepts: 15 rows, 16 routes per row.
    full = np.tile(np.arange(16, dtype='<u4'), (15, 1))
    full[:, -1] = 255
    check(kernels, full, 7, 256, 32)

    # Stress the scheduler alone beyond the loader's top-16 limit.
    mem = Trace()
    ids = np.tile(np.arange(32, dtype='<u4'), (15, 1))
    schedule(kernels, mem, ids, mem.buf(ids), np.arange(15*256, dtype='<f4'))
    if packed:
        print('FP32x4 transpose and packed walk: OK')
