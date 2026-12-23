"""Check the real scheduler's prefill allowance with live and retired peers."""
import struct
import sys
import tempfile

from test_slot_stream import stream


for width in (4, 8, 16):
    with tempfile.TemporaryFile() as log:
        with stream(sys.argv[1:], 16, log, slots=width) as (cmd, _):
            live = {i: 65+i for i in range(width // 2)}
            for i, token in live.items():
                cmd(1, i, bytes([token]))
            assert cmd(2)[0] == live
            a, b = width-2, width-1
            cmd(1, a, b"X"*160)
            cmd(1, b, b"Y"*160)
            # Only one prompt fits the 256-token budget.
            tokens = cmd(2)[0]
            assert tokens in ({**live, a: 88}, {**live, b: 89}), tokens
            assert cmd(2)[0] == {**live, a: 88, b: 89}
            cmd(3, a)
            cmd(3, b)
            for i in live:
                cmd(3, i)
            # Reusing the slots after cancellation restores the full budget.
            cmd(1, a, b"P"*160)
            cmd(1, b, b"Q"*160)
            assert cmd(2)[0] == {a: 80, b: 81}
            cmd(1, 0, b"Z"*513)
            assert cmd(2)[0] == {a: 80, b: 81}
            assert cmd(2)[0] == {0: 90, a: 80, b: 81}
        log.seek(0)
        counts = [n for n, in struct.iter_unpack("<I", log.read())]
        assert counts == [1]*(width//2) + [160]*4 + [512, 1], counts
print("Adaptive prefill: busy, idle, deferred and oversized rows passed")
