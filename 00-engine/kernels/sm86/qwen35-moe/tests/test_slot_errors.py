"""Run the real stream loop with one ID per byte and a relaxed context cap."""
import struct
import subprocess
import sys


def cmd(op, slot, data=b''):
    return struct.pack('<III', op, slot, len(data)) + data


def pair(slot, value):
    return struct.pack('<II', slot, value)


def done(mask):
    return pair(0xffffffff, mask)


def check(tx, expected, width=16):
    result = subprocess.run([sys.argv[1], '--slot-stream', '--wide-context', '--slots', str(width)], input=tx,
                            capture_output=True, timeout=10)
    assert result.returncode == 0, (result.returncode, result.stderr)
    assert result.stdout == done(0) + expected, result.stdout


for slot in (0, 15):
    peer = slot ^ 15
    live = 1 << peer
    tx = cmd(1, peer, b'P')
    rx = done(live)
    for op, index, payload in [(1, slot, b'x' * 65537), (1, peer, b'busy'),
                               (1, 16, b'index'), (1, slot, b''),
                               (1, slot, b'x' * 262145), (3, 16, b''),
                               (2, 0, b'bad'), (99, 1, b'unknown')]:
        tx += cmd(op, index, payload)
        rx += pair(0xfffffffe, index) + done(live)
    tx += cmd(2, 0) + cmd(3, peer) + cmd(1, slot, b'z' * 65536)
    rx += pair(peer, ord('P')) + done(live) + done(0) + done(1 << slot)
    check(tx, rx)
print('slot ID bounds, error framing, peer token and reuse matched')


def policy(slot, limit, stops, prompt):
    return cmd(6, slot, struct.pack('<II', limit, len(stops))
               + b''.join(struct.pack('<I', t) for t in stops) + prompt)


tx = policy(15, 2, [65], b'B') + policy(0, 1, [67, 65], b'A') + cmd(2, 0)
rx = done(32768) + done(32769) + pair(15, 66) + done(32768)
for bad in (policy(15, 1, [66], b'B'), policy(1, 0, [], b'C'),
            policy(1, 9, range(9), b'C'), cmd(6, 1, b'bad'),
            cmd(6, 1, struct.pack('<II', 1, 3) + b'Z')):
    tx += bad
    rx += pair(0xfffffffe, struct.unpack_from('<I', bad, 4)[0]) + done(32768)
tx += cmd(2, 0) + policy(0, 1, [], b'A') + cmd(2, 0)
rx += pair(15, 66) + done(0) + done(1) + pair(0, 65) + done(0)
tx += cmd(1, 15, b'A') + cmd(2, 0)
rx += done(32768) + pair(15, 65) + done(32768)
check(tx, rx)
print('Per-request limits, suppressed stop IDs, rejection and legacy reuse passed')

# A full first chunk must not peel a single token off the other prompt.
for size in (2, 512):
    tx = cmd(1, 0, b'A' * 512) + cmd(1, 1, b'B' * size) + cmd(2, 0)
    check(tx, done(1) + done(3) + pair(0, ord('A')) + pair(1, ord('B')) + done(3), width=2)
print('both one-chunk prompts complete in one step')

# A backpressured consumer need not cancel its request. Neither the
# prompt nor the first output of the parked row may be consumed.
def ready(mask):
    return cmd(5, 0, struct.pack('<I', mask))


tx = cmd(1, 0, b'A' * 513) + cmd(1, 15, b'B')
rx = done(1) + done(0x8001)
for bad in (cmd(5, 0, b'abc'), ready(1 << 16)):
    tx += bad
    rx += pair(0xfffffffe, 0) + done(0x8001)
tx += ready(0) + ready(0x8000) + ready(1) + ready(1)
rx += done(0x8001) + pair(15, 66) + done(0x8001) + done(0x8001) + pair(0, 65) + done(0x8001)
tx += ready(0x8001) + cmd(3, 15) + cmd(1, 15, b'C') + cmd(2, 0)
rx += pair(15, 66) + pair(0, 65) + done(0x8001) + done(1) + done(0x8001)
rx += pair(0, 65) + pair(15, 67) + done(0x8001)
check(tx, rx)
print('Readiness mask: pause, resume, disjoint rows, cancel and reuse passed')
