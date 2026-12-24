#!/usr/bin/env python3
"""Check the NASM Q2_0 and Hadamard kernels against the public GGML layout.

From the repository root on Linux x86-64 with AVX2/FMA/F16C:
    d=$(mktemp -d)
    nasm -f elf64 shared/ternary.asm -o "$d/ternary.o"
    nasm -f elf64 tests/ternary_kernel_harness.asm -o "$d/harness.o"
    ld -o "$d/ternary-test" "$d/harness.o" "$d/ternary.o"
    python3 scripts/ternary_kernel_test.py "$d/ternary-test"

For QEMU user mode, pass qemu-x86_64 -cpu Haswell "$d/ternary-test" as the
command and use an x86-64 ELF linker (e.g. x86_64-linux-gnu-ld).
"""

import argparse
import math
import random
import struct
import subprocess


H_WIDTH = 1024
Q_WIDTH = 64
Q_BYTES = 18
H_SIGN = tuple((-1) ** (bin(i).count("1") & 1) for i in range(H_WIDTH))


def f32_bytes(values):
    return struct.pack(f"<{len(values)}f", *values)


def run(command, name, mode, width, flags_or_rows, payload, result_floats):
    stdin = struct.pack("<QQQ", mode, width, flags_or_rows) + payload
    result = subprocess.run(command, input=stdin, stdout=subprocess.PIPE, check=True, timeout=30).stdout
    if len(result) != 4 * result_floats:
        raise AssertionError(f"{name}: expected {4 * result_floats} bytes, got {len(result)}")
    return result


def hadamard_ref(x, signs, inverse):
    # Dense Sylvester matrix formula from llama-model.cpp; no butterfly code.
    out = []
    for start in range(0, len(x), H_WIDTH):
        terms = [(j, x[start + j] if inverse else x[start + j] * signs[start + j])
                 for j in range(H_WIDTH) if x[start + j] != 0]
        for i in range(H_WIDTH):
            v = math.fsum(a * H_SIGN[i & j] for j, a in terms) / 32
            out.append(v * signs[start + i] if inverse else v)
    return out


def fwht(command, x, signs, inverse=False, in_place=False):
    flags = int(inverse) | (int(in_place) << 1) | (4 if signs is None else 0)
    signs_bytes = b"" if signs is None else struct.pack(f"<{len(signs)}b", *signs)
    result = run(command, "FWHT", 0, len(x), flags, f32_bytes(x) + signs_bytes, len(x))
    return struct.unpack(f"<{len(x)}f", result)


def check_fwht(name, actual, expected, atol):
    for i, (got, want) in enumerate(zip(actual, expected)):
        if not math.isclose(got, want, abs_tol=atol, rel_tol=0):
            raise AssertionError(f"{name}: element {i}: got {got}, expected {want}")
    return max((abs(a - b) for a, b in zip(actual, expected)), default=0.0)


def test_fwht(command, rng):
    # Impulses straddling a group boundary also distinguish Sylvester order.
    basis = [0.0] * (3 * H_WIDTH)
    basis[7], basis[1023], basis[1024], basis[2067] = -1.5, 2.0, 3.0, -4.5
    basis_signs = [rng.choice((-1, 1)) for _ in basis]
    basis_signs[0], basis_signs[1023], basis_signs[1024] = 1, -1, -1
    dense = random_f32(2 * H_WIDTH, rng)
    dense_signs = [rng.choice((-1, 1)) for _ in dense]
    max_error = 0.0
    for name, x, signs, atol in (("basis", basis, basis_signs, 0.0),
                                 ("dense", dense, dense_signs, 2e-6),
                                 ("unsigned", basis[:H_WIDTH], None, 0.0)):
        for inverse in (False, True):
            expected = hadamard_ref(x, signs if signs is not None else [1] * len(x), inverse)
            result = fwht(command, x, signs, inverse)
            alias_result = fwht(command, x, signs, inverse, in_place=True)
            label = f"{name} FWHT inverse={inverse}"
            max_error = max(max_error, check_fwht(label, result, expected, atol))
            check_fwht(f"{label} in-place", alias_result, result, 0.0)
            if name == "dense" and not inverse:
                rotated, rotated_ref = result, expected

    restored = fwht(command, rotated, dense_signs, inverse=True, in_place=True)
    max_error = max(max_error, check_fwht("FWHT round trip", restored, dense, 2e-6))
    fwht(command, [], None, in_place=True)
    print(f"FWHT: forward/inverse, 1–3 groups, in-place, no signs, round trip; max error {max_error:.3e}")
    return rotated, rotated_ref


def random_f32(n, rng):
    return struct.unpack(f"<{n}f", f32_bytes([rng.uniform(-2.0, 2.0) for _ in range(n)]))


def unpack_ref(row):
    # dequantize_row_q2_0 in ggml-quants.c. Read scale from the actual bytes.
    for off in range(0, len(row), Q_BYTES):
        (scale,) = struct.unpack_from("<e", row, off)
        for j in range(Q_WIDTH):
            code = (row[off + 2 + j // 4] >> (2 * (j % 4))) & 3
            yield (code - 1) * scale


def packed_rows(m, k):
    # In a 1024-wide row the 16 blocks cover every possible packed byte.
    scales = (0.5, 2.0 ** -24, 0.333251953125, -0.375, 0.0625, 1.375, 0.75)
    return [b"".join(struct.pack("<e", scales[(b + 3 * r) % len(scales)])
                     + bytes((16 * b + 13 * j + 47 * r) & 255 for j in range(16))
                     for b in range(k // Q_WIDTH)) for r in range(m)]


def check_q2(command, x, rows, name, x_ref=None):
    m, k = len(rows), len(x)
    raw = run(command, name, 1, k, m, f32_bytes(x) + b"".join(rows), m * (k + 1))
    result = struct.unpack_from(f"<{m}f", raw)
    max_error = 0.0
    for i, row in enumerate(rows):
        weights = tuple(unpack_ref(row))
        off = 4 * (m + i * k)
        expected = f32_bytes(weights)
        actual = raw[off:off + 4 * k]
        if actual != expected:
            idx = next(j // 4 for j, (a, b) in enumerate(zip(actual, expected)) if a != b)
            (got,) = struct.unpack_from("<f", actual, 4 * idx)
            raise AssertionError(f"{name}: unpack row {i} col {idx}: got {got!r}, expected {weights[idx]!r}")
        terms = [a * b for a, b in zip(weights, x if x_ref is None else x_ref)]
        ref = math.fsum(terms)
        atol = 1e-6 + 2.5e-7 * math.fsum(map(abs, terms))
        if not math.isclose(result[i], ref, abs_tol=atol, rel_tol=0):
            raise AssertionError(f"{name}: matmul row {i}: got {result[i]}, expected {ref} (atol {atol:.3e})")
        max_error = max(max_error, abs(result[i] - ref))
    return max_error


def test_q2(command, rng, rotated, rotated_ref):
    # Scale 0.5; 0xe4 has codes 0,1,2,3 and 0x1b reverses their order.
    golden = bytes.fromhex("00 38 e4 1b 70 cf 92 04 55 aa ff 00 1f c6 83 49 bd 76")
    if tuple(unpack_ref(golden))[:8] != (-0.5, 0.0, 0.5, 1.0, 1.0, 0.5, 0.0, -0.5):
        raise AssertionError("golden fixture does not match public Q2_0 byte order")
    x = [0.0] * Q_WIDTH
    x[3] = 0.75
    max_error = check_q2(command, x, [golden, b"\0\0" + golden[2:]], "Q2_0 code 3 and zero scale")
    for m, k in ((0, 64), (3, 0), (3, 192), (5, 1024), (3, 32768)):
        max_error = max(max_error, check_q2(command, random_f32(k, rng), packed_rows(m, k), f"Q2_0 {m}x{k}"))
    k = len(rotated)
    pipeline_error = check_q2(command, rotated, packed_rows(5, k), "FWHT -> Q2_0 matmul", x_ref=rotated_ref)
    print(f"Q2_0: bit-exact unpack, all codes, packed rows and f32 dot products; max dot error {max_error:.3e}")
    print(f"FWHT -> Q2_0 matmul: max dot error {pipeline_error:.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs=argparse.REMAINDER, help="harness executable, optionally prefixed by QEMU")
    args = parser.parse_args()
    if not args.command:
        parser.error("provide the harness command (see the module docstring for assembly and link commands)")
    rng = random.Random(42)
    rotated, rotated_ref = test_fwht(args.command, rng)
    test_q2(args.command, rng, rotated, rotated_ref)
    print("ALL PASS")


if __name__ == "__main__":
    main()
