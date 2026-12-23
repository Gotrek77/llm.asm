"""One ! per simulated device release, interleaved with real pipe writes."""
import struct
import subprocess as sp
import sys
from select import select

exe = sys.argv[1]
step = struct.pack("<III", 2, 0, 0)
cancel = struct.pack("<III", 3, 1, 0)


def begin(slot, prompt, limit=4):
    return struct.pack("<IIII", 1, slot, len(prompt), limit) + prompt


def ack(live, count=None):
    payload = b"" if count is None else struct.pack("<I", count)
    return struct.pack("<IIQ", 0x1104, len(payload), live) + payload


def token(slot, piece):
    return struct.pack("<IIQ", 0x1102, len(piece), slot) + piece


def check(mode, commands, expected, status=0):
    p = sp.run([exe, mode], input=commands, stdout=sp.PIPE, stderr=sp.STDOUT,
               timeout=5)
    assert p.returncode == status, (p.returncode, p.stdout)
    assert p.stdout == expected, (p.stdout, expected)


start = begin(0, b"A") + begin(1, b"B") + step
ready = ack(0) + ack(1, 1) + ack(3, 1) + token(0, b"A") + token(1, b"B") + ack(3)
paired = b"!" + token(1, b"B") + b"!" + token(0, b"A") + ack(3)
check("--slot-http", start + step, ready + paired)
check("--slot-http", start + step + cancel + begin(1, b"C", 2) + step * 3,
      ready + paired + ack(1) + ack(3, 1)
      + b"!" + token(0, b"A") + token(1, b"C") + ack(3)
      + b"!" + token(1, b"C") + b"!" + token(0, b"A") + ack(0) + ack(0))
check("--slot-http", start + step + cancel[:-1], ready + paired, 1)
check("--slot-http", begin(0, b"A") + begin(1, bytes(1)) + step * 2,
      ack(0) + ack(1, 1) + ack(3, 1) + token(0, b"A") + token(1, bytes(1))
      + ack(3) + b"!!" + token(0, b"A") + ack(1))


def pair(slot, value):
    return struct.pack("<II", slot, value)


mask = pair(0xffffffff, 3)
check("--slot-stream", struct.pack("<III", 1, 0, 1) + b"A"
      + struct.pack("<III", 1, 1, 1) + b"B" + step * 2 + cancel,
      pair(0xffffffff, 0) + pair(0xffffffff, 1) + mask
      + pair(0, 65) + pair(1, 66) + mask
      + b"!" + pair(1, 66) + b"!" + pair(0, 65) + mask + pair(0xffffffff, 1))

with sp.Popen([exe, "--slot-http"], stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.PIPE,
              bufsize=0) as p:
    p.stdin.write(start)
    received = bytearray()
    while len(received) < len(ready):
        assert select([p.stdout], [], [], 5)[0]
        data = p.stdout.read(len(ready) - len(received))
        assert data
        received.extend(data)
    assert received == ready
    p.stdout.close()
    p.stdin.write(step)
    p.stdin.close()
    assert p.wait(timeout=5) == 1
    assert p.stderr.read() == b"!!"
print("Slot pieces and IDs arrived between fences; ACK, EOF, cancel, reuse and EPIPE passed")
