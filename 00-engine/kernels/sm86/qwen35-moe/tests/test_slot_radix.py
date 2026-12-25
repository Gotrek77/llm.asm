"""Compare whole slot streams against Q4_BLOCKS without prefix reuse."""
import struct
import subprocess
import sys


def begin(slot, prompt):
    return struct.pack('<III', 1, slot, len(prompt)) + prompt


def cancel(slot):
    return struct.pack('<III', 3, slot, 0)


step = struct.pack('<III', 2, 0, 0)


def exchange(engine, tx, args):
    p = subprocess.run([engine, '--slot-stream', '--slot-trace', '-n', '16', *args],
                       input=tx, capture_output=True, check=True, timeout=180)
    return p.stdout, p.stderr


def parse(data):
    result, tokens = [], {}
    for slot, token in struct.iter_unpack('<II', data):
        if slot == 0xffffffff:
            result.append((tokens, token))
            tokens = {}
        else:
            assert slot not in tokens
            tokens[slot] = token
    assert not tokens and result[0] == ({}, 0)
    return result


def events(trace):
    return [s.split()[1] for s in trace.splitlines() if s.startswith(b'Q4_RADIX ')]


def compare(reference, paged, args, gpu=False, fallback=None):
    # The first two requests may hit a sibling's newly published edge
    # even though both BEGINs preceded the first scheduler pass.
    common = b' red green' * 136 if gpu else bytes(range(256)) + b'x' * 11
    tx = begin(0, common) + begin(1, common) + step * 8 + cancel(0) + cancel(1)
    for prompt in (common, common + b' blue', common + b' gold',
                   b'other', b'next', b'more', common):
        tx += begin(1, prompt) + step * 6 + cancel(1)
    cold, _ = exchange(reference, tx, args)
    warm, trace = exchange(paged, tx, args)
    rows = parse(warm)
    assert warm == cold and rows[-1] == ({}, 0)
    assert all(0xfffffffe not in ids for ids, _ in rows)
    assert any(set(ids) == {0, 1} for ids, _ in rows)
    seen = events(trace)
    assert {b'hit', b'cow', b'evict'} <= set(seen), seen
    if fallback:
        plain, trace = exchange(fallback, tx, args)
        assert plain == cold and set(events(trace)) == {b'map'}
    print('Cold and paged IDs and masks agree:', len(rows), 'frames,',
          seen.count(b'hit'), 'hits,', seen.count(b'cow'), 'copies,',
          seen.count(b'evict'), 'evictions')


def async_copies(reference, engine, args):
    # Four requests share a partial page. Split all four tails, retire
    # two nonadjacent slots and reuse one while its peers keep decoding.
    prompt = b'shared' * 11
    tx = b''.join(begin(i, prompt) for i in range(4)) + step * 3
    tx += cancel(1) + cancel(3) + step + begin(3, prompt) + step * 4
    cold, _ = exchange(reference, tx, args)
    data, trace = exchange(engine, tx, args)
    assert data == cold
    assert events(trace).count(b'cow') == 5, events(trace)
    assert set(parse(data)[-1][0]) == {0, 2, 3}
    print('Async fences: four tail splits, cancellation and sparse refill passed')


def pressure(engine, args):
    # Six pages. Cancel a six-page promise before its first STEP.
    six = begin(0, b'x' * 1521)
    tx = six + begin(1, b'b') + cancel(0) + six + step + cancel(0)
    data, trace = exchange(engine, tx, args)
    rejected = 0xfffffffe
    assert parse(data) == [({}, 0), ({}, 1), ({rejected: 1}, 1), ({}, 0),
                           ({}, 1), ({}, 1), ({}, 0)]
    assert events(trace) == [b'map']  # 192 rows touched, not all 1521

    # Two slots each need three pages. Only after both attach the same
    # two full blocks can a third claim two credits. Both tails must split.
    prompt = b'p' * 520
    tx = begin(0, prompt) + begin(1, prompt) + begin(2, b'q') + step * 6
    tx += begin(2, b'r' * 480) + begin(3, b's') + step * 4
    tx += cancel(0) + begin(3, b't' * 242) + cancel(1) + begin(3, b'u' * 1000)
    tx += step * 6 + cancel(2) + cancel(3) + six + step * 23
    data, trace = exchange(engine, tx, args)
    rows = parse(data)
    assert rows[3] == ({rejected: 2}, 3)
    assert rows[10:12] == [({}, 7), ({rejected: 3}, 7)]
    assert all(set(ids) >= {0, 1} and mask == 7 for ids, mask in rows[12:16])
    assert rows[16:20] == [({}, 6), ({rejected: 3}, 6), ({}, 4), ({}, 12)]
    assert rows[26:29] == [({}, 8), ({}, 0), ({}, 1)]
    assert len(rows) == 52 and rows[-1][1] == 0
    assert sum(0 in ids for ids, _ in rows[29:]) == 16
    assert b'evict' in events(trace)
    print('Demand growth, shared credits, pressure, cancel and exact-fit retry passed')


def eviction(engine, args):
    tx = b''.join(begin(0, bytes([x])) + step + cancel(0) for x in b'abcdaeab')
    data, trace = exchange(engine, tx, args)
    tokens = [ids[0] for ids, _ in parse(data) if 0 in ids]
    assert len(tokens) == 8 and tokens[0] == tokens[4] == tokens[6]
    assert tokens[1] == tokens[-1] and len(set(tokens)) == 5
    assert [x for x in events(trace) if x != b'map'] == [
        b'hit', b'evict', b'hit', b'evict']
    print('LRU evicted b and retained the recently hit a')


def pinned(engine, args):
    # Three blocks: A holds a full prefix and a live tail. B is newer but
    # unpinned. Only evicting B can make space for C. Replay A afterwards.
    a = begin(0, b'a' * 256)
    tx = a + step + begin(1, b'b') + step + cancel(1)
    tx += begin(1, b'c') + step + cancel(1) + cancel(0) + a + step
    data, trace = exchange(engine, tx, args)
    rows = parse(data)
    assert rows[2] == rows[-1] and 0 in rows[-1][0], rows
    seen = events(trace)
    assert seen.count(b'evict') == 1 and seen.count(b'hit') == 1, seen
    print('Page pressure evicted only the reclaimable leaf; live A replayed')


def credit(reference, tight, indexed, args):
    rejected = 0xfffffffe
    root = b'a' * 256
    first = begin(0, root + b'left')
    second = begin(1, root + b'right')
    other = begin(2, b'x')
    tx = first + second + step + begin(1, root[:-1] + b'Xright')
    tx += begin(1, root + b'z' * 256) + second + other + cancel(1)
    tx += other + cancel(2) + second + cancel(0) + first + other
    tx += step * 2 + other + step * 16 + begin(2, b'x' * 753) + step * 18
    data, trace = exchange(tight, tx, args)
    rows = parse(data)
    assert rows[2] == rows[4] == rows[5] == ({rejected: 1}, 1)
    assert rows[6:11] == [({}, 3), ({rejected: 2}, 3), ({}, 1), ({}, 5), ({}, 1)]
    assert rows[11:15] == [({}, 3), ({}, 2), ({}, 3), ({rejected: 2}, 3)]
    assert rows[17] == ({rejected: 2}, 3)
    cold, _ = exchange(reference, first + second + step * 18, args)
    assert rows[15:17] + rows[18:34] == parse(cold)[3:]
    assert rows[34] == ({}, 4) and rows[-1][1] == 0
    assert sum(2 in ids for ids, _ in rows[35:]) == 16
    assert events(trace).count(b'credit') == 3

    tx = first + step + cancel(0) + begin(0, b'd' * 300) + second
    data, trace = exchange(tight, tx, args)
    assert parse(data)[-1] == ({rejected: 1}, 1) and b'credit' not in events(trace)

    # Four checkpoints, nine pages. The donor holds eight credits. After
    # cancellation a new slot runs before the borrower, with no spare node.
    prefix = bytes(range(256)) * 4
    donor = begin(0, prefix + b'd' * 970)
    borrower = begin(2, prefix + b'suffix')
    pressure = begin(1, b'p' * 1000)
    tx = donor + step * 4 + borrower + cancel(0) + pressure + step
    tx += begin(3, b'q') + step * 24 + donor
    data, trace = exchange(indexed, tx, args)
    rows = parse(data)
    assert rows[6:11] == [({}, 5), ({}, 4), ({}, 6), ({}, 6), ({rejected: 3}, 6)]
    cold, _ = exchange(reference, borrower + step * 21, args)
    tokens = [ids[2] for ids, _ in rows if 2 in ids]
    assert len(tokens) == 16 and tokens == [ids[2] for ids, _ in parse(cold) if 2 in ids]
    assert rows[-2:] == [({}, 0), ({}, 1)]
    assert events(trace).count(b'hit') == 4
    print('Live prefix admission, replay, cancellation, pinned path and cold parity passed')


def http(reference, paged):
    # A one-token limit fits in the last page. A longer limit on the
    # same input must be rechecked, even on a tokenizer replay hit.
    def request(slot, n, limit):
        return struct.pack('<IIII', 1, slot, n, limit) + b'a' * n

    tx = request(0, 1280, 1) + request(1, 256, 1) + step + step
    tx += cancel(1) + request(1, 256, 2) + cancel(0) + request(1, 256, 2) + step * 3
    results = []
    for engine in (reference, paged):
        p = subprocess.run([engine, '--slot-http'], input=tx, check=True,
                           capture_output=True, timeout=10)
        results.append(p.stdout)
    assert results[0] == results[1]
    data = results[1]
    counts = []
    while data:
        kind, size, mask = struct.unpack_from('<IIQ', data)
        if kind == 0x1104 and size:
            counts.append((mask, struct.unpack_from('<I', data, 16)[0]))
        data = data[16+size:]
    assert counts == [(1, 1280), (3, 256), (1, 0), (2, 256)]
    print('HTTP limit rejection, peer cancellation and replay passed')


if __name__ == '__main__':
    if sys.argv[1] == 'credit':
        credit(sys.argv[2], sys.argv[3], sys.argv[4], ['--slots', '4'])
    elif sys.argv[1] == 'gpu':
        compare(sys.argv[2], sys.argv[3], [*sys.argv[4:], '--slots', '2',
                '--prefill-chunk', '192', '--max-seq', '1536'], gpu=True)
    elif sys.argv[1] == 'async':
        args = ['--slots', '4']
        compare(sys.argv[2], sys.argv[3], args)
        async_copies(sys.argv[2], sys.argv[3], args)
        http(sys.argv[2], sys.argv[3])
    else:
        args = ['--slots', '4']
        compare(sys.argv[1], sys.argv[2], args, fallback=sys.argv[3])
        pressure(sys.argv[2], args)
        eviction(sys.argv[2], args)
        http(sys.argv[1], sys.argv[2])
        pinned(sys.argv[4], args)

        # 16 outputs consume only 15 KV rows. The rejected BEGIN must
        # leave all nine credits available for an exact-limit retry.
        tx = begin(0, b'a' * 2037) + begin(1, b'b' * 2036) + cancel(1)
        data, _ = exchange(sys.argv[5], tx, args)
        assert parse(data) == [({}, 0), ({0xfffffffe: 0}, 0), ({}, 2), ({}, 0)]
