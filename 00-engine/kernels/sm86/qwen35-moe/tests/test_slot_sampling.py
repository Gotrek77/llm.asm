"""Drive the slot scheduler and host sampler with known FP32 logits."""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from test_model import fixture


def reference(prompt, seed):
    history = bytearray(prompt)
    x = seed + 1
    mask = (1 << 64) - 1
    for _ in range(16):
        x ^= x >> 12
        x ^= (x << 25) & mask
        x ^= x >> 27
        draw = ((x * 0x2545f4914f6cdd1d & mask) >> 11) / 2**53
        scores = {t: v / 2 if t in history[-64:] else v
                  for t, v in zip(b'ABC', (4, 4, 3))}
        a, b = sorted(scores, key=scores.get, reverse=True)[:2]
        history.append(a if draw < 1 / (1 + math.exp(scores[b] - scores[a])) else b)
    return history[-16:]


def frame(op, slot=0, data=b''):
    return struct.pack('<III', op, slot, len(data)) + data


def replies(data, expected):
    frames = iter(struct.iter_unpack('<II', data))
    for i, want in enumerate(expected):
        tokens = {}
        for slot, value in frames:
            if slot == 0xffffffff:
                assert (tokens, value) == want, (i, tokens, value, want)
                break
            assert slot not in tokens
            tokens[slot] = value
        else:
            raise AssertionError(f'missing reply {i}')
    assert not list(frames)


def exercise(exe):
    args = [exe, '--slot-stream', '--slots', '16', '--slot-trace']
    tx = bytearray()
    expected = [({}, 0)]
    live = {}

    def send(op, slot=0, data=b'', tokens=None):
        tx.extend(frame(op, slot, data))
        expected.append((tokens or {}, sum(1 << i for i in live)))

    def begin(slot, prompt, seed=None):
        live[slot] = reference(prompt, 42 if seed is None else seed)
        if seed is None:
            send(1, slot, prompt)
        else:
            send(4, slot, struct.pack('<I', seed) + prompt)

    def steps(count):
        for _ in range(count):
            tokens = {s: ids.pop(0) for s, ids in live.items()}
            for s in tokens:
                if not live[s]:
                    del live[s]
            send(2, tokens=tokens)

    begin(15, b'A' * 513, 0xffffffff)
    send(2)  # no draw until the final chunk
    begin(0, b'B')
    steps(3)
    for slot, data in [(0, b'busy!'), (2, b'123'), (2, b'1234'), (16, b'outofrange')]:
        send(4, slot, data, {0xfffffffe: slot})
    del live[15]
    send(3, 15)
    begin(15, b'A' * 513, 0)  # replay the prompt with a fresh seed
    send(2, tokens={0: live[0].pop(0)})
    steps(16)
    begin(0, b'A' + b'x' * 64, 0)
    begin(15, b'A' + b'x' * 63, 0)
    steps(16)
    begin(15, b'B')
    steps(16)

    begin(0, b'X', 0)
    steps(16)
    live[0] = reference(b'X', 42)[:4]
    send(6, 0, struct.pack('<II', 4, 0) + b'X')
    begin(15, b'X')
    steps(16)
    result = subprocess.run(args + ['--sample'], input=tx, capture_output=True,
                            timeout=10, check=True)
    replies(result.stdout, expected)
    assert b'decode=02 chain=00' in result.stderr
    print('Opcode 6 used the default seed and its own limit after BEGIN_SEEDED')

    greedy = frame(4, 0, b'0000A') + frame(1, 0, b'X') + frame(1, 1, b'Y') + frame(2) * 2
    result = subprocess.run(args, input=greedy, capture_output=True, timeout=10, check=True)
    assert b'decode=02 chain=02' in result.stderr
    replies(result.stdout, [({}, 0), ({0xfffffffe: 0}, 0), ({}, 1), ({}, 3),
                            ({0: 88, 1: 89}, 3), ({0: 88, 1: 89}, 3)])
    for data in (b'0', b'0000'):
        truncated = struct.pack('<III', 4, 0, 5) + data
        result = subprocess.run(args + ['--sample'], input=truncated, capture_output=True, timeout=10)
        assert result.returncode == 1
    print('Slot sampling matched top-2 draws, penalty window, cancel, replay and greedy replies')


def options(exe):
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / 'fixture.gguf'
        fixture(model, (12, 12, 13))
        args = [exe, '-m', model, '--inspect', '--slot-stream', '--temp', '1', '--top-k', '2']
        assert subprocess.check_output(args + ['--seed', '0'], timeout=10).startswith(b'tensor count')
        for bad in (['--top-k', '3'], ['--top-p', '.9'], ['--slot-http'], ['--seed', '4294967296']):
            result = subprocess.run(args + bad, capture_output=True, timeout=10)
            assert result.returncode == 1 and b'Slot sampling:' in result.stdout, bad
    print('Slot sampling CLI accepted top-2 and rejected unsupported options')


if __name__ == '__main__':
    exercise(sys.argv[1])
    options(sys.argv[2])
