"""Check an SM120 re-encoding of a kernel pack for errors nvdisasm accepts silently.

encodings: every SM120 instruction must disassemble like its SM86 original, except for
           the deltas in PORTING_SM120.md section 2, and must not weaken its control word.
latency:   fixed-latency results and predicates must not be read too early
           (PORTING_SM120.md 3.2 and 3.9). audit_sass.py covers 3.1 and 3.8.

usage: check_sm120.py encodings SM86.o SM120.o
       check_sm120.py latency SM120.o
"""
import argparse
from collections import Counter
from pathlib import Path
import re
import sys
import tempfile

from audit_sass import destinations_and_sources, kernel_entries, output, registers, split_operands

ISSUE = 16                  # bytes per instruction
GUARD_CYCLES = 13           # ISETP/FSETP -> guarded instruction
TENSOR_CYCLES = 7           # coupled result -> HMMA/IMMA operand
MIXED_CYCLES = 5            # any pair that touches the ALU pipe or a decoupled reader
FMA_CYCLES = 4              # FMA pipe -> FMA pipe
# Producer and consumer run under predicates that are never both true (P2: tid < 64,
# P3: 128 <= tid < 192), which the disassembly alone does not show.
EXCLUSIVE_P2_P3 = {"k_gemm_imma_q8_0", "k_gemm_imma_64x128_q8_0", "k_gemm_imma_16x16_sk4_q8_0"}
FMA = re.compile(r"(FFMA|FMUL|FADD|IMAD|HFMA2|HADD2|HMUL2)\b")
TENSOR = re.compile(r"(HMMA|IMMA)\b")
ALU = re.compile(r"(IADD3|LOP3|SHF|ISETP|FSETP|PSETP|PLOP3|FMNMX|VIMNMX|IMNMX|F2FP|LEA|SEL|FSEL|"
                 r"PRMT|MOV|VOTE|BMSK|SGXT|IDP|IABS|I2FP|LEPC)\b")
SETS_PREDICATE = re.compile(r"(ISETP|FSETP|PSETP|PLOP3|VOTE)\b")


class Pack:
    def __init__(self, obj, arch):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rodata.bin"
            output("objcopy", "-O", "binary", "-j", ".rodata", obj, path)
            self.raw = path.read_bytes()
            text = output("nvdisasm", "-b", arch, path)
        self.ins = {int(pc, 16): re.sub(r"\s+", " ", op.strip()) for pc, op in
                    re.findall(r"/\*([0-9a-f]+)\*/\s*([^;\n]+);", text)}
        entries = kernel_entries(obj)
        if set(self.ins) != set(range(0, len(self.raw), ISSUE)) or not entries or entries[0][0]:
            raise ValueError(f"{obj}: incomplete disassembly or kernel symbol table")
        ends = [pc for pc, _ in entries[1:]] + [len(self.raw)]
        self.kernels = {name: (start, end) for (start, name), end in zip(entries, ends)}

    def control(self, pc):
        """(stall, no-yield, write barrier, read barrier, wait mask)"""
        high = int.from_bytes(self.raw[pc + 8:pc + 16], "little")
        return ((high >> 41) & 15, (high >> 45) & 1, (high >> 46) & 7,
                (high >> 49) & 7, (high >> 52) & 63)

    def code(self, name):
        """Instruction addresses of a kernel, without its trailing self-branch and padding."""
        start, end = self.kernels[name]
        last = max(pc for pc in range(start, end, ISSUE) if self.ins[pc] == f"BRA {pc:#x}")
        return range(start, last + ISSUE, ISSUE)


def split_guard(text):
    match = re.match(r"@(!?)(U?P[0-9T]) (.*)$", text)
    return (match[2], bool(match[1]), match[3]) if match else (None, False, text)


# ---- encodings ------------------------------------------------------------------

def same_text(old, new):
    # Spelling that nvdisasm changed between the two architectures. URZ, not any other
    # uniform register: a global address must not pick up a uniform base.
    new = new.replace("desc[URZ][", "[").replace("BAR.SYNC.DEFER_BLOCKING", "BAR.SYNC")
    new = new.replace("F2FP.F16.F32.PACK_AB", "F2FP.PACK_AB")
    new = re.sub(r"^(IADD3 R\w+), PT, PT,", r"\1,", new)
    if old == new:
        return True
    # IMNMX -> VIMNMX: the same operands; SM86 prints signed minimum without a type.
    old_op, _, old_args = old.partition(" ")
    new_op, _, new_args = new.partition(" ")
    if old_op.startswith("IMNMX"):
        kind = ".U32" if ".U32" in old_op else ".S32"
        return new_op == "VIMNMX" + kind and new_args == old_args
    return False


def weaker(old, new):
    """What an SM120 control word lost against its SM86 original."""
    lost = []
    if new[0] < old[0]:
        lost.append(f"stall {old[0]}->{new[0]}")
    for i, label in ((2, "write"), (3, "read")):
        if old[i] != 7 and new[i] != old[i]:
            lost.append(f"{label} barrier {old[i]}->{new[i]}")
    if old[4] & ~new[4]:
        lost.append(f"wait {old[4]:#x}->{new[4]:#x}")
    return lost


def check_encodings(old, new):
    problems = []
    if list(old.kernels) != list(new.kernels):
        return [f"kernel lists differ: {set(old.kernels) ^ set(new.kernels)}"]
    for name in old.kernels:
        a, b = list(old.code(name)), list(new.code(name))
        where, branches, j = {}, [], 0
        for pc in a:
            while j < len(b) and new.ins[b[j]] == "CCTL.IVALL" != old.ins[pc]:
                where.setdefault(pc, b[j])      # 3.6: invalidate inserted on SM120 only
                j += 1
            while j < len(b) and new.ins[b[j]] == "NOP" != old.ins[pc] and b[j] % 256:     # entry padding
                j += 1
            if j >= len(b):
                problems.append(f"{name}: SM120 code ends before SM86 {pc:#x}")
                break
            q = b[j]
            where.setdefault(pc, q)
            x, y = old.ins[pc], new.ins[q]
            (gx, nx, bx), (gy, ny, by) = split_guard(x), split_guard(y)
            cbuf = re.match(r"(?:IMAD\.MOV\.U32 (R\d+), RZ, RZ,|MOV (R\d+),) (c\[.*\])$", bx)
            ctl_x, ctl_y = old.control(pc), new.control(q)
            if cbuf:
                want = f"LDC {cbuf[1] or cbuf[2]}, {cbuf[3]}"
                ok = (gx, nx) == (gy, ny) and by == want and j + 1 < len(b) \
                    and new.ins[b[j + 1]] == "NOP"
                if not ok:
                    problems.append(f"{name} {pc:#x}/{q:#x}: {x} | {y}")
                    break
                wait = new.control(b[j + 1])
                if not wait[4] >> ctl_y[2] & 1 or wait[0] < ctl_x[0] or ctl_x[4] & ~ctl_y[4]:
                    problems.append(f"{name} {pc:#x}/{q:#x}: LDC wait: {ctl_x} | {ctl_y} {wait}")
                j += 2
                continue
            if bx.startswith("BRA ") and by.startswith("BRA ") and (gx, nx) == (gy, ny):
                branches.append((pc, q, int(bx.split()[1], 16), int(by.split()[1], 16)))
            elif (gx, nx) != (gy, ny) or not same_text(bx, by):
                problems.append(f"{name} {pc:#x}/{q:#x}: {x} | {y}")
            lost = weaker(ctl_x, ctl_y)
            if lost:
                problems.append(f"{name} {pc:#x}/{q:#x}: {y}: {', '.join(lost)}")
            j += 1
        else:
            if j != len(b):
                problems.append(f"{name}: {len(b) - j} extra SM120 instructions")
            for pc, q, target, got in branches:
                if where.get(target) != got:
                    problems.append(f"{name} {pc:#x}/{q:#x}: BRA to {target:#x} became {got:#x}")
    return problems


# ---- latency --------------------------------------------------------------------

def pipe(body):
    if TENSOR.match(body):
        return "TENSOR"
    if FMA.match(body):
        return "FMA"
    if ALU.match(body):
        return "ALU"
    return "OTHER"                  # decoupled, control flow


def predicates(body):
    """(written, read as operands)"""
    if not SETS_PREDICATE.match(body):
        return set(), set(re.findall(r"\bP[0-6]\b", body))
    ops = split_operands(body.split(" ", 1)[1])
    first = 1 if re.match(r"R", ops[0]) else 0
    width = 1 if body.startswith("VOTE") else 2
    written, read = " ".join(ops[first:first + width]), " ".join(ops[first + width:])
    return set(re.findall(r"\bP[0-6]\b", written)), set(re.findall(r"\bP[0-6]\b", read))


def required(producer, consumer):
    if consumer == "TENSOR":
        return TENSOR_CYCLES
    # FMA -> decoupled reader: ptxas sm_120 schedules it at 4 (FMUL -> MUFU), and so does
    # the dense pack (FADD -> STG). Only an IMAD.WIDE address needs 5, see follow().
    return FMA_CYCLES if producer == "FMA" and consumer != "ALU" else MIXED_CYCLES


def check_latency(pack):
    problems = []
    for name, (start, end) in pack.kernels.items():
        decoded = {}
        for pc in range(start, end, ISSUE):
            guard, negated, body = split_guard(pack.ins[pc])
            _, dests, sources = destinations_and_sources(body)
            decoded[pc] = (guard, negated, body, pipe(body), set(dests), set(sources),
                           *predicates(body))
        for pc in range(start, end, ISSUE):
            guard, negated, body, kind, dests, _, preds, _ = decoded[pc]
            if kind not in ("FMA", "ALU"):
                continue                        # scoreboard- or tensor-tracked result
            problems += follow(pack, name, decoded, pc, kind, dests, preds, (guard, negated))
    return problems


def follow(pack, name, decoded, origin, kind, dests, preds, origin_guard):
    """Walk every path out of a producer for up to GUARD_CYCLES issue cycles."""
    found, best = {}, {}
    work = [(target, pack.control(origin)[0], frozenset(dests), frozenset(preds), 0)
            for target in successors(decoded, origin)]
    while work:
        pc, cycles, regs, live, waits = work.pop()
        if pc not in decoded or cycles >= GUARD_CYCLES or not (regs or live):
            continue
        key = (pc, regs, live, waits)
        if best.get(key, GUARD_CYCLES + 1) <= cycles:
            continue
        best[key] = cycles
        guard, negated, body, consumer, out, sources, set_preds, read_preds = decoded[pc]
        _, _, wr, rd, wait = pack.control(pc)
        # Waiting on a barrier that was set after the producer costs far more than
        # MIXED_CYCLES, so register reads behind it are safe. Guards get no such credit.
        if wait & waits:
            regs = frozenset()
        exclusive = guard and origin_guard[0] == guard and origin_guard[1] != negated \
            or name in EXCLUSIVE_P2_P3 and {guard, origin_guard[0]} == {"P2", "P3"}
        need = required(kind, consumer)
        if consumer == "OTHER" and decoded[origin][2].startswith("IMAD.WIDE"):
            need = MIXED_CYCLES
        if regs & sources and cycles < need and not exclusive:
            found[pc, "register"] = min(cycles, found.get((pc, "register"), (99,))[0]), need, \
                f"R{min(regs & sources)}"
        if guard in live and cycles < GUARD_CYCLES:
            found[pc, "guard"] = min(cycles, found.get((pc, "guard"), (99,))[0]), \
                GUARD_CYCLES, guard
        if live & read_preds and cycles < MIXED_CYCLES:
            found[pc, "predicate"] = cycles, MIXED_CYCLES, min(live & read_preds)
        if guard is None:
            regs, live = regs - out, live - set_preds
        for barrier in (wr, rd):
            if barrier < 6:
                waits |= 1 << barrier
        for target in successors(decoded, pc):
            work.append((target, cycles + pack.control(pc)[0], regs, live, waits))
    return [f"{name} {origin:#x} -> {pc:#x}: {what} {reg}: {cycles} cycles, needs {need}: "
            f"{pack.ins[origin]} -> {pack.ins[pc]}"
            for (pc, what), (cycles, need, reg) in sorted(found.items())]


def successors(decoded, pc):
    guard, _, body = decoded[pc][:3]
    branch = re.match(r"BRA (0x[\da-f]+)", body)
    out = [int(branch[1], 16)] if branch else []
    if guard or (not branch and not body.startswith("EXIT")):
        out.append(pc + ISSUE)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    enc = modes.add_parser("encodings")
    enc.add_argument("sm86", type=Path)
    enc.add_argument("sm120", type=Path)
    lat = modes.add_parser("latency")
    lat.add_argument("sm120", type=Path)
    args = parser.parse_args()
    if args.mode == "encodings":
        new = Pack(args.sm120, "SM120")
        problems = check_encodings(Pack(args.sm86, "SM86"), new)
    else:
        new = Pack(args.sm120, "SM120")
        problems = check_latency(new)
    for line in problems:
        print(line)
    print(f"{args.mode}: {len(new.kernels)} kernels, {len(new.ins)} slots, "
          f"{len(problems)} problem(s)")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
