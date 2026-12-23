"""Compare the same attention with packed and shuffled physical pages."""
import struct
from pathlib import Path
import sys
import numpy as np
from sass_emu import Memory, Kernels


def check(base, new, pos, striped):
    m = Memory()
    def put(a):
        va = m.alloc(a.nbytes)
        m.put(va, a)
        return va
    rng = np.random.default_rng(pos)
    def floats(n):
        return put(rng.normal(size=n).astype('<f4'))
    table = m.alloc(4096)
    flat = []
    for offset in (0, 2048):
        plane = rng.normal(size=(3, 256, 256)).astype('<f2')
        flat.append(put(plane))
        for i in (2, 0, 1):
            m.write(table+offset+8*i, struct.pack('<Q', put(plane[i])))
    q, gate = floats(256), floats(512)
    state = put(np.array([42, pos, 1], '<u4'))
    def launch(prog, k, v):
        out, tiles = floats(256), m.alloc(32*1056)
        args = struct.pack('<6Q3IfQ', q,k,v,gate,out,state,1,1,0,0.0625,tiles)
        name = 'k_attn_gate_256_' + ('stripes' if striped else 'half')
        # The emulator takes the highest usable index, including the SM86 launch margin.
        limit = (56 if striped else 64) - 4
        prog.launch(name, (1, 1, 8 if striped else 1), 128, args, m, regs=limit)
        return m.read(tiles,32*1056) if striped else m.read(out,1024)
    expected = launch(base, *flat)
    actual = launch(new, table, table+2048)
    assert expected == actual, (pos,striped)
    print(pos, 'stripe' if striped else 'vector', 'bit exact')


def prefill(base, new, pos, batch, kind, dtype):
    """Compare real multi-page prefill, including a ragged final query."""
    m = Memory()
    rng = np.random.default_rng(pos)

    def put(a):
        addr = m.alloc(a.nbytes)
        m.put(addr, a)
        return addr

    def floats(shape, dt='<f4'):
        return rng.normal(size=shape).astype(dt)

    table = m.alloc(4096)
    planes = []
    for offset in (0, 2048):
        data = floats((2, 256, 256), dtype)
        planes.append(put(data))
        for i in (1, 0):
            m.write(table + offset + 8*i, struct.pack('<Q', put(data[i])))
    heads = 8 if kind == 'gqa8' else 1
    width = 256 * heads
    q, gate = put(floats((batch, width))), put(floats((batch, width * 2)))
    state = put(np.array([0, pos, batch], '<u4'))

    def run(prog, k, v):
        out = put(np.full((batch, width), np.nan, '<f4'))
        args = struct.pack('<6Q3If4I', q, k, v, gate, out, state, heads, 1, 3 if heads == 8 else 0,
                           0.0625, batch, width, 256, pos)
        tiles = (batch + 15) // 16
        if kind in ('qsa', 'gqa8'):
            args += bytes(8)  # no Stream-K plan
            if heads == 8:
                prog.launch('k_flash256_qsa_gqa8', (1, (batch+7)//8, 1), 128, args, m, regs=232 - 4)
            else:
                prog.launch('k_flash256_qsa', (1, (batch+7)//8, 4), 32, args, m, regs=224 - 4)
        elif kind == 'vector':
            prog.launch('k_attn_gate_256_half', (1, batch, 1), 128, args, m, regs=64 - 4)
        elif kind == 'flash':
            prog.launch('k_flash256_half', (1, tiles, 4), 32, args, m, regs=224 - 4)
        else:
            name = 'k_attn_gate_256_prefill' + ('_half' if dtype == '<f2' else '')
            prog.launch(name, (1, tiles, 1), 128, args, m, regs=128 - 4)
        assert np.isfinite(m.get(out, np.float32, batch * width)).all()
        return m.read(out, batch * width * 4)

    assert run(base, *planes) == run(new, table, table + 2048)
    print(pos, batch, kind, dtype, 'bit exact')


if __name__ == '__main__':
    b, p = [Kernels.from_object(Path(x) / 'kernels.o') for x in sys.argv[1:]]
    for pos in [255, 256, 513]:
        check(b,p,pos,pos>=512)

    prefill(b, p, 253, 7, 'vector', '<f2')
    prefill(b, p, 251, 9, 'qsa', '<f2')
    prefill(b, p, 249, 15, 'gqa8', '<f2')
    prefill(b, p, 240, 16, 'flash', '<f2')
    prefill(b, p, 256, 16, 'flash', '<f2')
    prefill(b, p, 249, 17, 'simt', '<f2')
    prefill(b, p, 249, 17, 'simt', '<f4')
