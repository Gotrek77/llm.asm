#!/usr/bin/env python3
"""Test-only slot peer: one input byte per prompt token, repeat the first."""
import struct
import sys
import time

assert sys.argv[1:3] == ["--slot-http", "--no-think"]
args = sys.argv[3:]
trace = None
if args[:1] == ["--trace-grants"]:
    trace = open(args[1], "wb", buffering=0)
    args = args[2:]
slots = 2
if args:
    assert len(args) == 2 and args[0] == "--slots"
    slots = int(args[1])
    assert slots in (2, 4, 8, 16)
reader = sys.stdin.buffer
writer = sys.stdout.buffer
live = {}
pieces = {}
starts = 0
refill_steps = None


def frame(kind, slot, data=b""):
    writer.write(struct.pack("<IIQ", kind, len(data), slot) + data)


ack = b""
while True:
    live_mask = sum(1 << s for s in live)
    frame(0x1104, live_mask, ack)
    writer.flush()
    header = reader.read(12)
    if not header:
        break
    op, slot, size = struct.unpack("<III", header)
    ack = b""
    assert slot < slots
    if not live or op in (2, 5):
        starts = 0
    if op == 1:
        starts += 1
        assert starts <= slots, "admission starved active decoders"
        limit, = struct.unpack("<I", reader.read(4))
        prompt = reader.read(size)
        assert slot not in live and len(prompt) == size and size > 0
        accepted = size + limit <= 4096
        ack = struct.pack("<I", size if accepted else 0)
        if accepted:
            if trace is None and refill_steps is not None and len(live) >= 2:
                if refill_steps == 0 and starts > 1:
                    assert starts <= max(1, slots // 4), ("oversized refill group", starts)
                else:
                    assert refill_steps >= 4, ("refill interrupted decoders", refill_steps)
            if refill_steps is not None:
                refill_steps = 0
            pieces.pop(slot, None)
            if prompt == b"split":
                pieces[slot] = iter([b'A"\xf0', b'\x9f', b'\x98\x80ST', b'OP!', b'tail'])
            if prompt == b"partial":
                pieces[slot] = iter([b'X\xe2', b'\x82'])
            if prompt == b"pressure":
                pieces[slot] = (f"{n:04d}".encode() + bytes(4092) for n in range(limit, 0, -1))
            live[slot] = (prompt[:1], limit)
    elif op in (2, 5):
        if trace is None:
            assert (op, slot, size) == (2, 0, 0)
            grant = live_mask
        else:
            assert (op, slot, size) == (5, 0, 4)
            grant, = struct.unpack("<I", reader.read(4))
            assert grant and not grant & ~live_mask, (live_mask, grant)
            trace.write(struct.pack("<II", live_mask, grant))
        time.sleep(.002)
        if refill_steps is not None:
            refill_steps += 1
        for s, (piece, left) in reversed(list(live.items())):
            if not grant & (1 << s):
                continue
            data = next(pieces[s], None) if s in pieces else piece
            if data is not None:
                frame(0x1102, s, data)
            if left == 1 or data is None:
                del live[s]
                if refill_steps is None or refill_steps >= 4:
                    refill_steps = 0
            else:
                live[s] = (piece, left - 1)
    else:
        assert op == 3 and size == 0
        del live[slot]
    if not live:
        refill_steps = None
