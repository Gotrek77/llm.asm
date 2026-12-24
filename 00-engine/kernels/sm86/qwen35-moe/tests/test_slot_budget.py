"""Run the real slot planner with the CPU fixture and record GPU call widths."""
import struct
import sys
import tempfile

from test_slot_stream import stream


for peer in (0, 1):
    with tempfile.TemporaryFile() as log:
        with stream(sys.argv[1:], 16, log) as (cmd, _):
            live = 1 - peer
            cmd(1, live, b"A")
            assert cmd(2)[0] == {live: 65}
            cmd(1, peer, b"B" * 1025)
            for _ in range(4):
                assert cmd(2)[0] == {live: 65}
            assert set(cmd(2)[0]) == {live, peer}
            cmd(3, peer)
            cmd(1, peer, b"C" * 513)
            assert cmd(2)[0] == {live: 65}
            cmd(3, peer)
            cmd(1, peer, b"D" * 512)
            assert cmd(2)[0] == {live: 65, peer: 68}
        log.seek(0)
        assert log.read() == struct.pack("<5I", 1, 512, 512, 1, 512)
# A peer cancellation cannot reset the debt and starve a long prompt.
for n in (4, 8, 16):
    for peer in (0, n // 2, n - 1):
        with tempfile.TemporaryFile() as log:
            with stream(sys.argv[1:], 16, log, slots=n) as (cmd, _):
                live = {i: 65+i for i in range(n) if i != peer}
                for i, token in live.items():
                    cmd(1, i, bytes([token]))
                assert cmd(2)[0] == live
                cmd(1, peer, b"P" * 513)
                assert cmd(2)[0] == live
                cmd(3, live.popitem()[0])
                assert cmd(2)[0] == live
                assert cmd(2)[0] == {**live, peer: 80}
            log.seek(0)
            widths = [w for w, in struct.iter_unpack("<I", log.read())]
            assert widths == [1] * (n - 1) + [512, 1], widths
# Two long prompts rotate without splitting chunks or skipping both turns.
with tempfile.TemporaryFile() as log:
    with stream(sys.argv[1:], 16, log, slots=4) as (cmd, _):
        cmd(1, 2, b"A")
        cmd(1, 3, b"B")
        active = {2: 65, 3: 66}
        assert cmd(2)[0] == active
        cmd(1, 0, b"X" * 513)
        cmd(1, 1, b"Y" * 513)
        for _ in range(4):
            assert cmd(2)[0] == active
        assert cmd(2)[0] == {0: 88, 1: 89, **active}
    log.seek(0)
    assert log.read() == struct.pack("<6I", 1, 1, 512, 512, 1, 1)
# A grant for the decoder alone must not spend a parked prompt's turn.
for peer in (0, 1):
    live = 1 - peer
    with tempfile.TemporaryFile() as log:
        with stream(sys.argv[1:], 16, log) as (cmd, _):
            cmd(1, live, b"A")
            assert cmd(2)[0] == {live: 65}
            cmd(1, peer, b"B" * 513)
            for mask in (3, 1 << live, 3, 1 << live):
                assert cmd(5, 0, struct.pack("<I", mask)) == ({live: 65}, 3)
            assert cmd(5, 0, struct.pack("<I", 3))[0] == {live: 65, peer: 66}
        log.seek(0)
        assert log.read() == struct.pack("<3I", 1, 512, 1)

# Another prompt may advance the cursor, but cannot take the owed turn.
with tempfile.TemporaryFile() as log:
    with stream(sys.argv[1:], 16, log, slots=4) as (cmd, _):
        cmd(1, 2, b"A")
        assert cmd(2)[0] == {2: 65}
        cmd(1, 0, b"B" * 513)
        cmd(1, 1, b"C" * 513)
        for mask in (7, 6, 7):
            assert cmd(5, 0, struct.pack("<I", mask)) == ({2: 65}, 7)
        assert cmd(2)[0] == {0: 66, 1: 67, 2: 65}
    log.seek(0)
    assert log.read() == struct.pack("<5I", 1, 512, 512, 1, 1)
print("All decodes advance, one deferral per chunk, cancellation and reuse passed")
