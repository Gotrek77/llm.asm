"""Launch one resident Qwen4 engine and exercise its loopback HTTP server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection, HTTPException
from math import ceil
import json
import re
import select
import socket
import struct
import subprocess
import sys
from threading import Barrier, Thread
import time

TEXT = "/v1/completions"
HOST = "127.0.0.1"


def request(port, path, body=None, status=200):
    conn = HTTPConnection(HOST, port, timeout=120)
    try:
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        conn.request("GET" if body is None else "POST", path, body,
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if status is None:
            return response.status, json.loads(data) if response.status == 200 else None
        assert response.status == status, (path, response.status, data[:500])
        if path == "/metrics":
            return {k: int(v) for k, v in (line.split() for line in data.decode().splitlines())}
        return json.loads(data)
    finally:
        conn.close()


def wait_metric(port, key, timeout=10, minimum=1):
    deadline = time.monotonic() + timeout
    while True:
        stats = request(port, "/metrics")
        if stats[key] >= minimum:
            return stats
        if time.monotonic() >= deadline:
            raise TimeoutError((key, stats))
        time.sleep(.005)


@contextmanager
def launch(cmd):
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE)
    try:
        if not select.select([proc.stderr], [], [], 10)[0]:
            raise TimeoutError("listen")
        line = proc.stderr.readline()
        match = re.fullmatch(rb"Listening on port (\d+)\n", line)
        assert match, line
        port = int(match[1])

        def diagnostics():
            for line in proc.stderr:
                sys.stderr.buffer.write(line)

        Thread(target=diagnostics, daemon=True).start()
        wait_metric(port, "q4_ready", 300)
        yield port
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        assert proc.returncode == 0, proc.returncode


def completion(prompt, count):
    return dict(model="qwen4", prompt=prompt, temperature=0, max_tokens=count)


def measure(port, jobs, clients, deadline_ms):
    """Closed-loop completions. Include HTTP waits and failed attempts in wall time."""
    def run(job):
        start = time.monotonic()
        try:
            status, result = request(port, TEXT, job, status=None)
            if status != 200:
                return status, 0, None
            choice = result["choices"][0]
            count = result["usage"]["completion_tokens"]
            if (choice["finish_reason"] not in ("length", "stop")
                    or type(count) is not int or not 0 < count <= job["max_tokens"]
                    or not choice["text"]):
                return "invalid", 0, None
            return status, count, (time.monotonic() - start) * 1000
        except (OSError, HTTPException, ValueError, TypeError, KeyError, IndexError):
            return "invalid", 0, None

    with ThreadPoolExecutor(clients) as pool:
        start = time.monotonic()
        rows = list(pool.map(run, jobs))
        elapsed = time.monotonic() - start
    times = sorted(ms for _, _, ms in rows if ms is not None)
    met = sum(ms <= deadline_ms for ms in times)
    return dict(attempted=len(rows), completed=len(times), within_slo=met,
                failed=len(rows) - len(times), unavailable=sum(s == 503 for s, _, _ in rows),
                slo_ms=deadline_ms, clients=clients, seconds=elapsed,
                p95_e2e_ms=times[ceil(.95 * len(times)) - 1] if times else None,
                output_tokens_s=sum(count for _, count, _ in rows) / elapsed,
                goodput_rps=met / elapsed)


def smoke(port):
    invalid = request(port, TEXT, completion("invalid", 0), 400)
    assert "error" in invalid
    jobs = [completion("Count from 1 to 1000.", 16),
            completion("List the first 100 even numbers, one per line.", 24)]
    barrier = Barrier(2, timeout=10)

    def run(job):
        barrier.wait()
        start = time.monotonic()
        result = request(port, TEXT, job)
        elapsed = time.monotonic() - start
        choice = result["choices"][0]
        usage = result["usage"]
        assert usage["prompt_tokens"] > 0 and choice["text"], result
        assert usage["completion_tokens"] == job["max_tokens"], result
        assert choice["finish_reason"] == "length", result
        return dict(request=job, seconds=elapsed, response=result,
                    sha256=hashlib.sha256(choice["text"].encode()).hexdigest())

    before = request(port, "/metrics")
    start = time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, jobs))
    elapsed = time.monotonic() - start
    stats = request(port, "/metrics")
    paired = stats["q4_paired_steps_total"] - before["q4_paired_steps_total"]
    assert paired > 0 and stats["q4_live_mask"] == 0, stats
    assert results[0]["response"]["id"] != results[1]["response"]["id"]
    print(json.dumps(dict(pair=results, paired_steps=paired, seconds=elapsed,
                          tokens_per_second=sum(j["max_tokens"] for j in jobs) / elapsed)),
          flush=True)

    conn = HTTPConnection(HOST, port, timeout=10)
    try:
        conn.request("POST", TEXT, json.dumps(completion("Count from 1 to 1000.", 512)),
                     {"Content-Type": "application/json"})
        wait_metric(port, "q4_live_mask")
        conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    finally:
        conn.close()
    after = wait_metric(port, "q4_cancels_total")
    assert after["q4_cancels_total"] == stats["q4_cancels_total"] + 1, after
    reused = request(port, TEXT, jobs[0])
    assert reused["choices"] == results[0]["response"]["choices"], reused
    print(json.dumps(dict(invalid=invalid, after_cancel=after, reused=reused)), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("server", "engine", "model", "ple-gguf"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--gpu", type=int, required=True, choices=range(64), metavar="N")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--goodput-ms", type=int, metavar="SLO")
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--slots", type=int, choices=(2, 4, 8, 16))
    args = parser.parse_args()
    if args.goodput_ms is not None and args.goodput_ms <= 0:
        parser.error("goodput deadline must be positive")
    if not 1 <= args.clients <= 128 or not 1 <= args.requests <= 100000:
        parser.error("use 1..128 clients and 1..100000 requests")
    command = [args.server, "--engine", args.engine, "--model", "qwen4", "--port", "0"]
    if args.slots:
        command.extend(["--q4-slots", str(args.slots)])
    for arg in ("-m", args.model, "--ple-gguf", args.ple_gguf, "--gpu", str(args.gpu)):
        command.extend(["--engine-arg", arg])
    print(json.dumps(dict(command=command)), flush=True)
    if not args.dry_run:
        with launch(command) as listening:
            if args.goodput_ms is None:
                smoke(listening)
            else:
                jobs = [completion(f"Count from {i + 1} to 200000.", 32)
                        for i in range(args.requests)]
                result = measure(listening, jobs, args.clients, args.goodput_ms)
                print(json.dumps(result), flush=True)
                if not result["completed"]:
                    raise SystemExit("no successful completions")
