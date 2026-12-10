#!/usr/bin/env python3
"""Boot Zero-App OS without a model and exercise its serial console."""

import argparse
import os
import select
import subprocess
import time

PROMPT = b"zero-app> "


def read_until(stream, pending, marker):
    deadline = time.monotonic() + 20
    while marker not in pending:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
            raise RuntimeError(f"timed out waiting for {marker!r}: {bytes(pending[-2000:])!r}")
        chunk = os.read(stream.fileno(), 4096)
        if not chunk:
            raise RuntimeError(f"QEMU closed before {marker!r}: {bytes(pending[-2000:])!r}")
        pending.extend(chunk)
    end = pending.index(marker)
    output = bytes(pending[:end])
    del pending[:end + len(marker)]
    return output


def smoke(kernel):
    cmd = [
        "qemu-system-x86_64", "-machine", "pc", "-accel", "tcg", "-cpu", "max",
        "-m", "256M", "-smp", "1", "-vga", "std", "-display", "none",
        "-monitor", "none", "-serial", "stdio", "-nic", "none", "-no-reboot",
        "-kernel", kernel,
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as vm:
        pending = bytearray()
        try:
            boot = read_until(vm.stdout, pending, PROMPT)
            if b"ZERO-APP EPHEMERAL OS" not in boot or b"running in lightweight sandbox mode" not in boot:
                raise RuntimeError(f"expected a model-free Zero-App OS boot: {boot!r}")
            print("PASS model-free boot to zero-app>", flush=True)

            for command, expected in (
                (b"help", b"Commands:"),
                (b"run160 snake 2", b"[run160] OK frames=2"),
            ):
                vm.stdin.write(command + b"\n")
                output = read_until(vm.stdout, pending, PROMPT)
                if expected not in output.splitlines():
                    raise RuntimeError(f"{command!r}: expected {expected!r}, got {output!r}")
                print(f"PASS {command.decode()}: {expected.decode()}", flush=True)

            vm.stdin.write(b"halt\n")
            read_until(vm.stdout, pending, b"[boot] ACPI poweroff...\n")
            status = vm.wait(timeout=5)
            if status:
                raise RuntimeError(f"QEMU exited with status {status} after halt")
            print("PASS halt: QEMU exited with status 0")
        finally:
            if vm.poll() is None:
                vm.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="build/zero-app-os.elf")
    args = parser.parse_args()
    try:
        smoke(args.kernel)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"QEMU smoke test failed: {exc}\n")


if __name__ == "__main__":
    main()
