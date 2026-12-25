"""Inspect the QMD chains sent by the real slot scheduler (mock driver)."""
from collections import Counter
from pathlib import Path
import struct
import subprocess
import sys


def u32(data, off):
    return struct.unpack_from('<I', data, off)[0]


def ptr(data, off):
    return struct.unpack_from('<Q', data, off)[0]


def graph(data, ordered, tick, width, mode, tables, steps=None):
    n = len(ordered)
    counts = Counter()
    states = [symbols['test_states'] + i * 256 for i in ordered]
    embeds, winners, logits = [], [], []
    gdn, attn, ple, stripes = [], [], [], []
    wide, writes = [], []
    quant = None
    short = [i for i, slot in enumerate(ordered) if not slot % 2 and (slot != 0 or not tick)]
    long = [i for i in reversed(range(n)) if i not in short]

    for pc, gx, gy, gz, block, regs, pos, a in struct.iter_unpack(record, data):
        name = kernels[pc]
        counts[name] += 1
        if name == 'k_embed_q8_fast':
            slot = ordered[len(embeds)]
            start = 1023 if slot == 0 else 10 + slot + (slot % 2) * 1024
            assert pos == start + (steps[slot] if steps else tick)
            embeds.append(ptr(a, 16))
        elif name == 'k_argmax_fast_p2':
            winners.append(ptr(a, 8) - 12)
        elif name == 'k_argmax_fast_p1':
            assert u32(a, 16) == 248320
            logits.append(ptr(a, 0))
        elif name == 'k_conv4_l2_wide':
            assert width and (gx, gy, gz, block, regs) == (64, n, 1, 128, 48)
            assert struct.unpack_from('<5I', a, 48) == (8192, 2048, 4096, 16, 1)
            conv = a
            for r in reversed(range(n)):
                gdn.append((ptr(a, 96 + 8*r), ptr(a, 0) + r*8192*4))
        elif name == 'k_delta128_wide':
            assert width and (gx, gy, gz, block, regs) == (1024, n, 1, 128, 48)
            assert struct.unpack_from('<4I', a, 72) == (16, 32, 4096, 1)
            assert a[:24] == conv[24:48]
            for r in range(n):
                assert ptr(a, 96 + 8*r) == gdn[-1-r][0] + (1 << 23)
            result = ptr(a, 64)
        elif name == 'k_rmsnorm_sigmoid_heads' and width:
            assert (gx, gy, gz, block) == (32, n, 1, 128)
            assert ptr(a, 0) == result and u32(a, 32) == 4096
        elif name == 'k_conv4_l2_fused':
            assert u32(a, 64) == 1
            gdn.append((ptr(a, 16), ptr(a, 0)))
        elif name == 'k_delta128_fast':
            assert u32(a, 84) == 1
            assert ptr(a, 56) == gdn[-1][0] + (1 << 23)
        elif name == 'k_qk_rope_wide':
            assert width and (gx, gy, gz, block, regs) == (20, n, 1, 128, 50)
            assert u32(a, 108) == 1  # a wide row follows decode RMS order
            table = ptr(a, 72)
            layer = 4*counts[name]-1
            assert table == ptr(tables, 0) + layer*1024
            projected = a
            dense = [None]*n
            for j, r in enumerate(short + long):
                fields = struct.unpack_from('<4QI', tables, 8 + layer*1024 + 64*j)
                assert fields[4] == r
                dense[r] = (*fields[:4], ptr(a, 0) + r*32768,
                            ptr(a, 8) + r*2048, ptr(a, 16) + r*2048)
            attn.extend(reversed(dense))
        elif name in ('k_attn_vector_wide', 'k_attn_stripes_wide', 'k_attn_merge_wide'):
            assert width and gx == 16
            assert (ptr(a, 0), ptr(a, 24)) == (ptr(projected, 24), ptr(projected, 0))
            if name == 'k_attn_vector_wide':
                assert short and (gy, gz, block, regs) == (len(short), 1, 128, 66)
                assert ptr(a, 40) == table
            else:
                assert long and gy == len(long)
                assert ptr(a, 40) == table + 64*len(short)
                index = (symbols['s_moe_out'] - symbols['sx']) // 8
                assert 0 <= index < 26 and ptr(a, 64) == 0x100000000 + (index << 26)
                if name == 'k_attn_stripes_wide':
                    assert (gz, block, regs) == (8, 128, 66)
                    stripes.extend(dense[r][0] for r in long)
                else:
                    assert (gz, block, regs) == (1, 256, 40)
        elif name == 'k_qk_norm_rope_kv_half':
            assert gy == 1
            attn.append((ptr(a, 72), ptr(a, 64), ptr(a, 32), ptr(a, 40),
                         ptr(a, 0), ptr(a, 8), ptr(a, 16)))
        elif name in ('k_attn_gate_256_half', 'k_attn_gate_256_stripes'):
            assert (ptr(a, 40), ptr(a, 8), ptr(a, 16)) == (attn[-1][0], *attn[-1][2:4])
            if name.endswith('stripes'):
                stripes.append(ptr(a, 40))
        elif name == 'k_ple_conv_add':
            assert u32(a, 44) == 1
            ple.append(ptr(a, 24))
        elif name == 'k_hc_write':
            writes.append((gy, ptr(a, 0), ptr(a, 16)))
        elif name == 'k_quant_q8_1_vec':
            quant = (ptr(a, 0), ptr(a, 8), u32(a, 24))
            assert gx * block == quant[2]
        elif '_wide_b' in name:
            wide.append(name)
            assert name.endswith(f'_b{width}'), name
            assert (gy, gz, block) == (1, 1, 128)
            gguf = name.startswith(('k_gemm_q5_', 'k_gemm_q5z_'))
            m = u32(a, 32 if gguf else 24)
            assert gx == (m + 3) // 4
            k = u32(a, 36) * 256 if gguf else u32(a, 28)
            if not name.startswith('k_gemm_q5f_'):
                assert quant == (ptr(a, 16), ptr(a, 24 if gguf else 40), n * k)
            if name.startswith('k_gemm_q5z_'):
                assert (m, k, u32(a, 40)) == (12288, 2048, 1408)
                assert ptr(a, 48) and ptr(a, 48) != ptr(a, 0)
            elif name.startswith('k_gemm_q8kv_'):
                assert (m, k, u32(a, 32)) == (9216, 2048, 2176)
                assert struct.unpack_from('<2Q', a, 64) == (0x430000000, 0x440000000)
                assert ptr(a, 8) == 0x420000000
                assert len({ptr(a, p) for p in (0, 48, 56)}) == 3
            elif name.startswith('k_gemm_q8_'):
                pad = 16 if mode == 14 and ptr(a, 8) == 0x460000000 else 0
                assert k in (2048, 4096) and u32(a, 32) == k * 34 // 32 + pad
            elif name.startswith('k_gemm_q5'):
                assert k == 2048 and u32(a, 40 if gguf else 32) == 1408
            assert u32(a, 44 if gguf else 36) == n
            assert regs >= (88 if gguf else 65)
            if name.startswith('k_gemm_q6_') and m == 248320:
                assert (u32(a, 28), u32(a, 32)) == (2048, 1680)
                head = ptr(a, 0)

    assert embeds == winners == states, (embeds, winners, states)
    assert len(logits) == n
    if not width:
        q6 = {2: 0, 5: 80}.get(mode, 81)
        assert not wide and counts['k_matvec_q6_k_q8_1'] == n * q6
        return

    packed_z = mode not in (1, 13)
    packed_kv = mode != 14
    q5 = 'q5z' if packed_z else ('q5f' if mode == 1 else 'q5')
    expect = {f'k_gemm_{q5}_wide_b{width}': 30 if packed_z else 60,
              f'k_gemm_q8_wide_b{width}': 40 if packed_kv else 70,
              f'k_gemm_q6_wide_b{width}': 81}
    if packed_kv:
        expect[f'k_gemm_q8kv_wide_b{width}'] = 10
    assert Counter(wide) == expect, (Counter(wide), expect)
    assert logits == [head + r * 248320 * 4 for r in range(n)]
    assert len(gdn) == 30 * n
    for name in ('k_conv4_l2_wide', 'k_delta128_wide', 'k_rmsnorm_sigmoid_heads'):
        assert counts[name] == 30
    assert not counts['k_delta128_fast'] and not counts['k_conv4_l2_fused']
    assert len(attn) == 10 * n
    assert counts['k_qk_rope_wide'] == 10
    assert counts['k_attn_vector_wide'] == (10 if short else 0)
    assert counts['k_attn_merge_wide'] == counts['k_attn_stripes_wide'] == (10 if long else 0)
    assert counts['k_gemv_q8_1w'] == 222
    assert counts['k_hc_write'] == 40 * (n + 1)
    assert Counter(stripes) == {state: 10 for state, slot in zip(states, ordered)
                                if slot % 2 or (slot == 0 and tick > 0)}

    def history(slot, layer):
        return 0x1000000000 + (slot << 30) + (layer << 24)

    assert ple == [history(slot, 40) for slot in reversed(ordered)]
    for layer in range(40):
        i = layer * (n + 1)
        gy, residual, inject = writes[i]
        assert gy == n
        expected = [(1, residual + row * 8192 * 4, inject + row * 16)
                    for row in reversed(range(n))]
        assert writes[i + 1:i + 1 + n] == expected
        if layer % 4 != 3:
            i = (layer - layer // 4) * n
            group = gdn[i:i + n][::-1]
            for row, slot in enumerate(ordered):
                assert group[row] == (history(slot, layer), group[0][1] + row * 8192 * 4)
        else:
            i = layer // 4 * n
            group = attn[i:i + n][::-1]
            for row, slot in enumerate(ordered):
                cache = history(slot, layer)
                assert group[row][0] == states[row]
                assert group[row][2:4] == (cache, cache + (1 << 23))
                for idx, stride in enumerate((8192, 512, 512), 4):
                    assert group[row][idx] == group[0][idx] + row * stride * 4


def run(mask, commands, mode=0, limit=0, fallback=(), slots=16):
    cursor = min(5, slots - 1)
    start = struct.pack('<4I', mask, cursor | (slots << 8), mode, limit)
    # None is STEP; integers cancel the corresponding slot.
    request = b''.join(struct.pack('<3I', 2 if x is None else 3, x or 0, 0) for x in commands)
    result = subprocess.run([binary], input=start + request, capture_output=True, timeout=20)
    assert result.returncode == 0, (result.returncode, result.stderr[-200:])
    replies = iter(struct.iter_unpack('<iI', result.stdout))
    assert next(replies) == (-1, mask)
    plans = memoryview(result.stderr)
    seq = tick = 0
    packed = None
    sizes = []
    for cancel in commands:
        if cancel is not None:
            mask &= ~(1 << cancel)
        elif mask:
            order = [(i + cursor) % slots for i in range(slots)]
            order = [i for i in order if mask & (1 << i)]
            cursor = 0 if mode == 4 else (order[-1] + 1) % slots
            seq += len(order)
            count, live, signal = struct.unpack_from('<IIQ', plans)
            assert (live, signal) == (mask, seq)
            width = 0 if tick in fallback or len(order) < 3 else 1 << (len(order) - 1).bit_length()
            size = 16 + count * struct.calcsize(record)
            end = size + 8 + 64*1024
            # A rotated queue may reuse the first device order. Replies
            # must still follow the scheduler, including after fallback.
            if mode == 4 and width and packed is None:
                packed = order
            bound = packed if width and packed else order
            graph(plans[16:size], bound, tick, width, mode, plans[size:end])
            plans = plans[end:]
            sizes.append(count)
            tick += 1
            for slot in reversed(order):
                assert next(replies) == (slot, slot + 100 + tick)
        assert next(replies) == (-1, mask)
    assert next(replies, None) is None and not plans
    return sizes


def read_symbols(path):
    found = {}
    for line in subprocess.check_output(['nm', path], text=True).splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1].upper() != 'U':
            found[fields[2]] = int(fields[0], 16)
    return found


def check_park(commands, mode=23, fallback=()):
    # Each step controls backpressure immediately before sb_plan.
    # Bit 2 clamps the QMD cap to 1; bit 3 rotates the scheduler.
    masks = (0x8092, 0xaaaa, 0x4114, 0xffff)
    start = struct.pack('<4I', 0xffff, 5 | (16 << 8), mode, 0)
    trace = b''.join(struct.pack('<3I', 2, x, 0) for x in commands)
    child = subprocess.run([binary], input=start+trace, timeout=30, capture_output=True)
    assert not child.returncode, (commands, mode, child.returncode)
    plans = memoryview(child.stderr)
    replies = iter(struct.iter_unpack('<iI', child.stdout))
    assert next(replies) == (-1, 0xffff)
    cursor = 5
    steps = [0]*16
    seq = 0
    baked = {}
    sizes = []
    for tick, cmd in enumerate(commands):
        mask = masks[cmd & 3]
        if cmd & 8:
            cursor = 0
        order = [(cursor+i)%16 for i in range(16)]
        order = [i for i in order if mask & (1 << i)]
        cursor = (order[-1]+1)%16
        seq += len(order)
        count, live, signal = struct.unpack_from('<IIQ', plans)
        assert (live, signal) == (0xffff, seq), (cmd, signal, seq)
        width = 0 if tick in fallback else len(order)
        size = 16 + count * struct.calcsize(record)
        end = size + 8 + 64*1024
        # Slot zero crosses the attention threshold at its second step.
        if 0 in order and steps[0] == 1:
            baked.pop(mask, None)
        bound = baked.setdefault(mask, order) if width else order
        graph(plans[16:size], bound, steps[0], width, mode, plans[size:end], steps)
        plans = plans[end:]
        sizes.append(count)
        for slot in reversed(order):
            steps[slot] += 1
            assert next(replies) == (slot, slot+100+steps[slot])
        assert next(replies) == (-1, 0xffff)
    assert next(replies, None) is None and not plans
    print("wide cache", commands, mode, sizes)


def park_suite():
    check_park([0, 1, 12, 13, 4, 5])
    check_park([0, 2, 12, 14, 4, 6])  # same width, different slots
    check_park([3, 3, 1, 15, 13, 7, 5])
    check_park([0, 2, 4, 6], mode=24, fallback=(2, 3))  # allocation failure
    check_park([0, 2, 4, 6], mode=25, fallback=(2,))   # slot 15 only in parked
    check_park([0, 1, 4, 5], mode=25, fallback=(2, 3)) # slot 15 in both
    check_park([0, 1, 0, 2, 4, 5], fallback=(5,))     # third set evicts LRU


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: test_slot_wide.py SLOT-WIDE')
    binary = Path(sys.argv[1]).resolve()
    symbols = read_symbols(binary)
    oversize = subprocess.run([binary], input=struct.pack('<IIiI', 0, 0, -1, 0),
                              capture_output=True)
    assert oversize.returncode == 1 and b'Unsupported model geometry' in oversize.stdout
    for count in (8192, 8193):
        normal = subprocess.run([binary], input=struct.pack('<IIiI', 0, 0, -2, count),
                                capture_output=True, timeout=10)
        if count == 8192:
            assert normal.returncode == 0, normal.stdout
        else:
            assert normal.returncode == 1 and b'Unsupported model geometry' in normal.stdout
    kernels = {pc: name for name, pc in symbols.items() if name.startswith('k_') and '.' not in name}

    record = '<Q6I256s'
    park_suite()
    # Non-contiguous 4 and 8, full 16, mixed attention lengths,
    # geometry refresh, cached replay, and cancellation down to idle.
    for mask in (0x8092, 0xaaaa, 0xffff):
        sizes = run(mask, [None, None, None])
        print(f'{mask:#06x} ordered private state, wide projections, winner addresses: {sizes}')
    run(0x5554, [None, None])  # only short
    run(0x5555, [None, None])  # slot zero switches to stripes
    for slots in (2, 4, 8):
        run((1 << slots) - 1, [None], slots=slots)
    run(0x8113, [None, 8, None, 4, None, 15, None, 1, None, 0, None], mode=1)
    for mask in (0x8092, 0xaaaa, 0xbffe):
        # Slot 14 retires before the first STEP. Rebuilding it must
        # preserve the plan, but rebuilding member 15 invalidates it.
        run(mask | (1 << 14), [14, None, None, None], mode=16)
        run(mask | (1 << 14), [14, None, None], mode=17, fallback=(1,))
    run(0x8092, [None], mode=2, fallback=(0,))  # no IMMA
    run(0x8092, [None], mode=3, fallback=(0,))  # pool allocation failure
    for mask in (0x8092, 0xaaaa, 0xfffe):
        run(mask, [None, None, None, 15, None], mode=4, fallback=(3,))
    run(0x8092, [None], mode=6)  # Q4_K gate with a Q5_K expert down
    run(0x8092, [None], mode=5, fallback=(0,))  # Q8_0 head
    run(0x8092, [None], mode=13)  # gap before Z
    run(0x8092, [None], mode=14)  # padded V
    total, = run(0x8092, [None])
    assert run(0x8092, [None], limit=total) == [total]
    run(0x8092, [None, None, 4, None], limit=total - 1, fallback=(0, 1))
    print('FP32, cancel, reorder, layout/IMMA fallback, OOM, exact pool, overflow and recovery: OK')
