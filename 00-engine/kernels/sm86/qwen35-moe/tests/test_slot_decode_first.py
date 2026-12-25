"""Compare slot IDs, masks and the actual chain length on an interleaved step."""
import sys

from test_slot_radix import begin, cancel, exchange, parse, step


def compare(base, grouped, args):
    # Requests joining a contiguous chain must retain their TTFT priority.
    join = begin(0, b'A') + begin(1, b'B') + step
    join += begin(2, b'C') + begin(3, b'D') + step * 2
    assert exchange(base, join, args)[0] == exchange(grouped, join, args)[0]
    tx = begin(0, b'A') + begin(2, b'C') + step
    tx += begin(1, b'B') + begin(3, b'D') + step
    tx += cancel(2) + begin(2, b'E') + step * 3
    cold, before = exchange(base, tx, args)
    warm, after = exchange(grouped, tx, args)
    rows = parse(warm)
    assert rows == parse(cold)
    # Rotation starts after slot 2. Keep prompts in scheduler order.
    assert list(rows[6][0]) == [3, 2, 0, 1], rows[6]
    assert rows[6][1] == 15 and rows[7][1] == 11
    # A singleton runs outside the chain (chain=00).
    assert b'prefill=02 decode=02 chain=00' in before, before
    assert b'prefill=02 decode=02 chain=02' in after, after
    print('Leading prompts preserved; chain 0 -> 2; IDs and masks match through cancel and refill')


if __name__ == '__main__':
    compare(*sys.argv[1:3], ['--slots', '4', *sys.argv[3:]])
