from contextlib import contextmanager
import struct
import subprocess as sp
import sys
import tempfile


@contextmanager
def stream(args, limit, stderr=None, capped=False, *, slots=None):
    replies = []
    cmd = args + ['--slot-stream', '-n', str(limit)]
    if slots is not None:
        cmd += ['--slots', str(slots)]
    with sp.Popen(cmd, stdin=sp.PIPE,
                  stdout=sp.PIPE, stderr=stderr) as p:
        def command(op=0, slot=0, prompt=b''):
            if op:
                p.stdin.write(struct.pack('<III', op, slot, len(prompt)) + prompt)
                p.stdin.flush()
            tokens = {}
            while True:
                s, token = struct.unpack('<II', p.stdout.read(8))
                if s == 0xffffffff:
                    replies.append((tokens, token))
                    return tokens, token
                if capped and s == 0xfffffffe:
                    assert token == 1 and not tokens
                else:
                    assert s < (slots or 2) and s not in tokens
                tokens[s] = token

        ready = command()
        assert ready == ({}, 0), ready
        yield command, replies
        p.stdin.close()
        assert p.wait(timeout=10) == 0


def run(args, stderr=None, capped=False):
    with stream(args, 16, stderr, capped) as (command, replies):
        assert command(1, 0, b'Count from 1 to 1000.')[1] == 1
        if capped:
            # A two-block pool has one block left. The peer needs two;
            # it fits max-seq, but must not steal the live request's KV.
            assert command(1, 1, b'red blue green ' * 124) == ({0xfffffffe: 1}, 1)
            assert set(command(2)[0]) == {0}
        assert command(1, 1, b'List the months of the year.')[1] == 3
        seen = set()
        for i in range(6):
            ids, live = command(2, i % 2)
            seen.update(ids)
        assert seen == {0, 1}
        assert command(3, 1) == ({}, 1)
        assert set(command(2)[0]) == {0}
        assert command(1, 1, b'Count backwards from 100.')[1] == 3
        assert command(3, 0) == ({}, 2)
        assert command(3, 1) == ({}, 0)
        assert command(2) == ({}, 0)
    return replies


def prefill_ids(args, slots, cases):
    results = []
    with stream(args, 32) as (command, _):
        for prompts in cases:
            ids = {s: [] for s in slots}
            live = 0
            for s in slots:
                live |= 1 << s
                reply = command(1, s, prompts[s])
                assert reply == ({}, live), reply
            while live:
                tokens, live = command(2)
                for s, token in tokens.items():
                    ids[s].append(token)
            assert all(ids.values())
            results.append(ids)
    return results


def compare_prefill(args):
    short = (b'Count from 1 to 1000.', b'List the months of the year.')
    long = (b'Blue ' * 530 + short[0], b'Green ' * 604 + short[1])
    for cases in ((short, long), (long, short)):
        both = prefill_ids(args, (0, 1), cases)
        for s in (0, 1):
            solo = prefill_ids(args, (s,), cases)
            for i in range(len(cases)):
                assert both[i][s] == solo[i][s], (s, i, both[i][s], solo[i][s])
    print('Fresh and reused slots match solo IDs on short and long prompts')


def compare_heads(base, pair, args):
    reference = run([base, *args])
    with tempfile.TemporaryFile() as trace:
        actual = run([pair, *args], trace)
        trace.seek(0)
        assert trace.read().count(b'Q4_BATCH_HEAD k_gemm_q6_k_q8_1_b2 completed batch=2') == 1
    assert any(len(ids) == 2 and ids[0] != ids[1] for ids, _ in reference)
    assert actual == reference, (actual, reference)
    print('Paired decode and solo continuation match the mixed baseline')


if __name__ == '__main__':
    if sys.argv[1] == 'compare-prefill':
        compare_prefill(sys.argv[2:])
    elif sys.argv[1] == 'check-pool':
        run(sys.argv[2:], capped=True)
        print('Pool pressure: peer progress, smaller admission and reuse passed')
    elif sys.argv[1] == 'compare-heads':
        compare_heads(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        run(sys.argv[1:])
