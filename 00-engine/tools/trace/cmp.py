#!/usr/bin/env python3
"""Compare two launch traces (trace_nvrm.asm) launch by launch, or list one.

  cmp.py OLD_BIN OLD_TRACE NEW_BIN NEW_TRACE [--all] [--max N] [--n N]
         [--skip-old K] [--skip-new K] [--wshift] [--worder] [--hashes]
  cmp.py --list BIN TRACE [--all]
  cmp.py --digest NAME BIN TRACE

Each launch is compared on its kernel (the symbol at its program address in
each binary), grid, block, registers, shared memory, carveout, prefetch size
and the 64 parameter dwords at constant bank 0 + 0x160. Pointers need not be
equal: they must map one to one between the traces, learned in launch order
(weights: the same offset from each trace's weight allocation, the one most
DMA bytes went to). Equal values are pointers too: a pointer that matches
in value but not in the mapping (a buffer swapped for another one) is a
difference. The first submit is skipped unless --all: it is the load-time
one.

--digest prints a stream's launch count, a digest of its launches (kernel,
shape and parameters, pointers as allocation + offset) and its launches per
kernel: the lines of baseline.txt.

  --all          include the first submit
  --max N        differences printed (30)
  --n N          compare the first N launches only
  --skip-old K / --skip-new K   drop the first K launches of a stream
  --wshift       the weights may sit at another, constant offset
  --worder       the weights (here the largest allocation: asm-llm-gpu maps
                 them and copies nothing by DMA) may sit at other offsets, in
                 the same order and a launch's own at the same distances (it
                 leaves room in a layer for q / k norms the file has not)
  --hashes       also compare the bytes the host wrote: each DMA copy (D) and,
                 at each submit, each CPU-visible allocation's hash (H); the
                 kernel images and the allocations that hold the QMDs and
                 their constant banks are left out (the launches cover them)

Exits 0 when the streams have the same launches with the same arguments
(and, with --hashes, the same host-written bytes).
"""
import argparse
import bisect
import collections
import hashlib
import struct
import subprocess
import sys

# Symbols that bracket a kernel image an engine uploads.
IMAGES = {"sass_kernels_start": "sass_kernels_end",   # dense/kernels_sm86.asm
          "sass_begin": "sass_end",                   # qwen35-moe/kernels.asm
          "q35_sass_begin": "q35_sass_end"}           # its copy in asm-llm-ops
PREFIX = "q35_"                                        # (that copy's symbols)
# A float (1/dim) at an even dword, below a dword its kernel does not read: with
# an address's high half left there, the pair can look like a pointer.
FLOAT_AT = {"k_rmsnorm_256": 0x20, "k_norm_quant256": 0x20}
# The dense attention kernels' q and k norm pointers and the flag that says
# there are such norms: with a flag of 0 the kernel does not use the pointers.
NORM_AT = {"k_fused_qk_rope_gqa_f16": (0x20, 0x28, 0x70),
           "k_fused_qk_rope_gqa_bias_f16": (0x20, 0x28, 0x70),
           "k_qk_norm_rope_kv_batch_f16": (0x8, 0x10, 0x58),
           "k_qk_norm_rope_kv_batch_bias_f16": (0x8, 0x10, 0x58)}


def symbols(binary):
    """(address, name) sorted, plus every name's address. Where labels share
    an address (a kernel and the end marker of the block before it), the
    kernel's k_ name wins."""
    out = subprocess.run(["nm", binary], capture_output=True, text=True, check=True).stdout
    best, names = {}, {}
    for line in out.splitlines():
        p = line.split()
        if len(p) == 3:
            a, n = int(p[0], 16), p[2]
            names[n] = a
            if a not in best or (n.startswith("k_") and not best[a].startswith("k_")):
                best[a] = n
    return sorted(best.items()), names


def load(binary, trace, all_submits):
    syms, symd = symbols(binary)
    if not syms:
        sys.exit("cmp.py: %s has no symbols (link it without -s)" % binary)
    addrs = [a for a, _ in syms]
    b = open(trace, "rb").read()
    p = 0
    allocs, dmas, subs, hs, held = [], [], [], [], set()
    while p < len(b):
        t = chr(b[p])
        if t in "ADSWH":
            x, y, z = struct.unpack_from("<QQQ", b, p + 8)
            p += 32
            if t == "A":
                allocs.append((x, y))
            elif t == "D":
                dmas.append((x, y, z))
            elif t == "S":
                subs.append([])
                hs.append([])
                p += 4 * x                       # the pushbuffer follows
            elif t == "H":
                hs[-1].append((x, y, z))
        elif t == "L":
            q = b[p + 16:p + 272]
            held.add(struct.unpack_from("<Q", b, p + 8)[0])
            d = struct.unpack_from("<64I", q)
            held.add(d[32] | ((d[33] & 0x1ffff) << 32))
            subs[-1].append((q, b[p + 272:p + 1040]))
            p += 1040
        else:
            sys.exit("cmp.py: %s: bad record %r at %d" % (trace, t, p))
    starts = [a for a, _ in allocs]

    def alloc_of(v):
        i = bisect.bisect_right(starts, v) - 1
        if i >= 0 and v < allocs[i][0] + allocs[i][1]:
            return i
        return None

    dma_bytes = collections.Counter()
    for d, n, _ in dmas:
        i = alloc_of(d)
        if i is not None:
            dma_bytes[i] += n
    weights = max(dma_bytes, key=lambda i: dma_bytes[i]) if dma_bytes else None

    def program(q):
        d = struct.unpack_from("<64I", q)
        return d[48] | ((d[49] & 0x1ffff) << 32)

    # The allocation each kernel image was uploaded to, matched by size.
    image_of = {}
    for i in {alloc_of(program(q)) for s in subs for q, _ in s}:
        best = None
        for st, en in IMAGES.items():
            if st in symd and en in symd and i is not None:
                size = symd[en] - symd[st]
                if 0 <= allocs[i][1] - size < 0x100000 and (best is None or size > best[1]):
                    best = (st, size)
        image_of[i] = best and best[0]

    def kernel(q):
        pa = program(q)
        i = alloc_of(pa)
        if not image_of.get(i):
            return "?%x" % pa
        a = symd[image_of[i]] + pa - allocs[i][0]
        j = bisect.bisect_right(addrs, a) - 1
        name, off = syms[j][1], a - syms[j][0]
        if name.startswith(PREFIX):
            name = name[len(PREFIX):]
        return name if off == 0 else "%s+%x" % (name, off)

    flat = []
    for s in (subs if all_submits else subs[1:]):
        for q, c in s:
            d = struct.unpack_from("<64I", q)
            shape = "g(%d,%d,%d) b%d r%d s%d c%d pf%x" % (
                d[12], d[13] & 0xffff, d[14] & 0xffff, (d[18] >> 16) & 0xffff,
                (d[20] >> 8) & 0x1ff, d[17] & 0x3ffff, (d[17] >> 18) & 0x3f, (d[51] >> 9) & 0x7fff)
            params = struct.unpack_from("<64I", c[0x160:0x260].ljust(256, b"\0"))
            flat.append((kernel(q), shape, params))
    # What the host wrote, for --hashes: DMA copies and the H hashes, less
    # the kernel images and the allocations holding QMDs and constant banks.
    skip = {i for i in image_of if i is not None} | {alloc_of(v) for v in held}
    host = {"dma": [(alloc_of(d), n, h) for d, n, h in dmas if alloc_of(d) not in skip],
            "h": [[(alloc_of(v), n, h) for v, n, h in x if alloc_of(v) not in skip] for x in hs]}
    return flat, alloc_of, allocs, weights, len(subs), host


def canonical(params, alloc_of, allocs):
    """A launch's parameter dwords with each pointer written as allocation +
    offset (the pairing compare() uses: a pointer starts at an even dword)."""
    out, i = [], 0
    while i < 64:
        if i % 2 == 0:
            v = params[i] | (params[i + 1] << 32)
            a = alloc_of(v) if v > 0x100000 else None
            if a is not None:
                out.append("a%d+%x" % (a, v - allocs[a][0]))
                i += 2
                continue
        out.append("%x" % params[i])
        i += 1
    return out


def compare_host(A, B, mx):
    """Differences between two traces' host-written bytes (--hashes)."""
    bad = []
    da, db = A["dma"], B["dma"]
    if len(da) != len(db):
        bad.append("DMA copies: old %d, new %d" % (len(da), len(db)))
    for k, (x, y) in enumerate(zip(da, db)):
        if x[1:] != y[1:]:
            bad.append("DMA %d (allocation %s/%s): %d bytes %016x vs %d bytes %016x"
                       % (k, x[0], y[0], x[1], x[2], y[1], y[2]))
    ha, hb = A["h"], B["h"]
    if len(ha) != len(hb):
        bad.append("submits: old %d, new %d" % (len(ha), len(hb)))
    for k, (x, y) in enumerate(zip(ha, hb)):
        if [n for _, n, _ in x] != [n for _, n, _ in y]:
            bad.append("submit %d: CPU-visible allocations differ (old %d, new %d)" % (k, len(x), len(y)))
            continue
        for (ia, n, h1), (ib, _, h2) in zip(x, y):
            if h1 != h2:
                bad.append("submit %d: allocation %d/%d (%d bytes) hash %016x vs %016x" % (k, ia, ib, n, h1, h2))
    for line in bad[:mx]:
        print(line)
    print("host-written differences: %d (DMA copies %d, hashed allocations %d)"
          % (len(bad), len(da), sum(len(x) for x in ha)))
    return len(bad)


def main():
    ap = argparse.ArgumentParser(usage=__doc__.split("\n\n")[1])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max", type=int, default=30)
    ap.add_argument("--n", type=int)
    ap.add_argument("--skip-old", type=int, default=0)
    ap.add_argument("--skip-new", type=int, default=0)
    ap.add_argument("--wshift", action="store_true")
    ap.add_argument("--worder", action="store_true")
    ap.add_argument("--hashes", action="store_true")
    ap.add_argument("--digest", action="store_true")
    a = ap.parse_args()

    if a.digest:
        if len(a.files) != 3:
            ap.error("--digest takes NAME BIN TRACE")
        name = a.files[0]
        flat, aof, allocs, _, nsub, _ = load(a.files[1], a.files[2], a.all)
        h = hashlib.sha256()
        for k, shape, params in flat:
            h.update(("%s %s %s\n" % (k, shape, " ".join(canonical(params, aof, allocs)))).encode())
        print("%s launches %d submits %d digest %s" % (name, len(flat), nsub - (0 if a.all else 1), h.hexdigest()[:16]))
        for k, c in sorted(collections.Counter(k for k, _, _ in flat).items()):
            print("%s %6d %s" % (name, c, k))
        return 0

    if a.list:
        if len(a.files) != 2:
            ap.error("--list takes BIN TRACE")
        flat, _, allocs, _, nsub, _ = load(a.files[0], a.files[1], a.all)
        for i, (k, shape, _) in enumerate(flat):
            print("%6d %-40s %s" % (i, k, shape))
        kinds = collections.Counter(k for k, _, _ in flat)
        print("launches: %d in %d submits, %d kernels, %d allocations"
              % (len(flat), nsub - (0 if a.all else 1), len(kinds), len(allocs)))
        return 0

    if len(a.files) != 4:
        ap.error("comparing takes OLD_BIN OLD_TRACE NEW_BIN NEW_TRACE")
    A, aof, aal, aw, _, ah = load(a.files[0], a.files[1], a.all)
    B, bof, bal, bw, _, bh = load(a.files[2], a.files[3], a.all)
    A, B = A[a.skip_old:], B[a.skip_new:]
    print("launches: old %d, new %d" % (len(A), len(B)))
    if a.worder:
        aw, bw = (max(range(len(x)), key=lambda i: x[i][1]) for x in (aal, bal))
    wshift = [None if a.wshift else 0]
    o2n, n2o = {}, {}
    order = []                                     # --worder: (old, new) weight offsets, sorted
    lshift = [None]                                # and the launch's shift

    def in_order(wo, wn):
        if lshift[0] is None:
            lshift[0] = wo - wn
        if wo - wn != lshift[0]:
            return False
        i = bisect.bisect_left(order, (wo, wn))
        if i < len(order) and order[i] == (wo, wn):
            return True
        if (i and (order[i - 1][0] == wo or order[i - 1][1] >= wn)) or \
           (i < len(order) and (order[i][0] == wo or order[i][1] <= wn)):
            return False
        order.insert(i, (wo, wn))
        return True

    def ptr_ok(vo, vn):
        io = aof(vo) if vo > 0x100000 else None
        inn = bof(vn) if vn > 0x100000 else None
        if io is None or inn is None:
            return None
        if io == aw and inn == bw and a.worder:
            return in_order(vo - aal[aw][0], vn - bal[bw][0])
        if io == aw and inn == bw:
            d = (vo - aal[aw][0]) - (vn - bal[bw][0])
            if wshift[0] is None:
                wshift[0] = d
            return d == wshift[0]
        if vo in o2n:
            return o2n[vo] == vn
        if vn in n2o:
            return False
        o2n[vo], n2o[vn] = vn, vo
        return True

    nd = 0
    n = min(len(A), len(B)) if a.n is None else min(len(A), len(B), a.n)
    for li in range(n):
        ka, sa, pa = A[li]
        kb, sb, pb = B[li]
        bad = []
        if ka != kb:
            bad.append("kernel %s vs %s" % (ka, kb))
        if sa != sb:
            bad.append("shape %s vs %s" % (sa, sb))
        lshift[0] = None
        qn, kn, flag = NORM_AT.get(ka, (0, 0, 0))
        unused = (qn // 4, kn // 4) if flag and not pa[flag // 4] and not pb[flag // 4] else ()
        i = 0
        while i < 64:
            if i in unused:
                i += 2
                continue
            if i % 2 == 0 and FLOAT_AT.get(ka) != i * 4:
                vo = pa[i] | (pa[i + 1] << 32)
                vn = pb[i] | (pb[i + 1] << 32)
                # Equal values go through the mapping too: a buffer swapped
                # for another one the traces share is a difference.
                r = ptr_ok(vo, vn)
                if r is True:
                    i += 2
                    continue
                if r is False:
                    bad.append("p@%x ptr %x vs %x" % (i * 4, vo, vn))
                    i += 2
                    continue
            if pa[i] != pb[i]:
                bad.append("d@%x %x vs %x" % (i * 4, pa[i], pb[i]))
            i += 1
        if bad:
            nd += 1
            if nd <= a.max:
                print("launch %d %s: %s" % (li, ka, "; ".join(bad)))
    print("launch differences: %d" % nd)
    same_count = len(A) == len(B) or a.n is not None and min(len(A), len(B)) >= a.n
    hd = compare_host(ah, bh, a.max) if a.hashes else 0
    return 0 if nd == 0 and hd == 0 and same_count else 1


if __name__ == "__main__":
    sys.exit(main())
