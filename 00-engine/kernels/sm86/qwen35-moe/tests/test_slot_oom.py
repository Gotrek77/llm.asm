"""A rejected BEGIN must leave the unclaimed KV blocks available."""
import struct
import subprocess
import sys


def begin(slot, data):
    return struct.pack('<III', 1, slot, len(data)) + data


def pair(slot, token):
    return struct.pack('<II', slot, token)


def mask(bits):
    return pair(0xffffffff, bits)


step = struct.pack('<III', 2, 0, 0)
cancel = struct.pack('<III', 3, 1, 0)
# Slot 0 needs one block. Slot 1 needs two including the 15 decode
# positions. Its retry must use the remaining block with no VRAM left.
tx = begin(0, b'A') + step + begin(1, b'B' * 242) + step
tx += begin(1, b'C' * 241) + step + cancel + begin(1, b'C' * 241) + step
p = subprocess.run([sys.argv[1], '--slot-stream'], input=tx, capture_output=True,
                   timeout=5, check=True)
a, c = pair(0, 65), pair(1, 67)
before = mask(0) + mask(1) + a + mask(1)
rejected = pair(0xfffffffe, 1) + mask(1) + a + mask(1)
assert p.stdout.startswith(before + rejected), p.stdout
frames = p.stdout[len(before + rejected):]
for prefix in (mask(3), mask(1) + mask(3)):
    assert frames.startswith(prefix)
    frames = frames[len(prefix):]
    assert frames[:16] in (a + c, c + a) and frames[16:24] == mask(3)
    frames = frames[24:]
assert not frames
print('KV admission rejected; peer, exact-fit retry and reuse passed')
