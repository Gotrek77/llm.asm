"""Four checkpoint slots: resist a short scan, then age out a stale key."""
import sys

from test_slot_radix import begin, cancel, events, exchange, parse, step


def check(base, hot, args):
    for order, hits in [(b'aabcdea', 2), (b'aabcdefghija', 1)]:
        tx = b''.join(begin(0, bytes([key])) + step + cancel(0) for key in order)
        cold, old = exchange(base, tx, args)
        warm, new = exchange(hot, tx, args)
        assert warm == cold
        frames = parse(warm)
        assert all(0 in ids for ids, _ in frames[2::3])
        assert events(old).count(b'hit') == 1, events(old)
        assert events(new).count(b'hit') == hits, events(new)
        print(order.decode(), 'LRU hits 1, protected hits', hits, 'IDs and masks match')


if __name__ == '__main__':
    check(*sys.argv[1:3], ['--slots', '2', *sys.argv[3:]])
