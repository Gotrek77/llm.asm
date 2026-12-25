"""Loopback checks with the slot protocol peer; no GPU or model required."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import HTTPConnection
from pathlib import Path
import json
import select
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from q4_smoke import HOST, TEXT, completion, launch, measure, request, smoke, wait_metric

cmd = [sys.argv[1], "--engine", sys.argv[2], "--model", "qwen4", "--port", "0"]


def bad_cli(*args):
    bad = subprocess.run([*cmd, *args], capture_output=True, timeout=3)
    assert bad.returncode == 1 and b"Usage" in bad.stderr, args


bad_cli("--host", "0.0.0.0")
bad_cli("--q4-slots")
bad_cli("--q4-flow-control", "--q4-flow-control")
bad_cli("--q4-max-overtakes")
bad_cli("--q4-max-overtakes", "1", "--q4-max-overtakes", "2")
for value in ("", "0", "-1", "48", "2x", "4294967297"):
    bad_cli("--q4-max-overtakes", value)
bad_cli("--q4-slots", "4", "--q4-slots", "8")
bad_cli("--engine-arg", "--slots")
bad_cli("--engine-arg", "--slot-stream")
for value in ("", "0", "1", "-2", "3", "15", "17", "32", "4x", "4294967300"):
    bad_cli("--q4-slots", value)

with launch(cmd) as port:
    pair = smoke(port)
    for entry in pair:
        job = entry["request"]
        result = entry["response"]
        assert result["choices"][0]["text"] == job["prompt"][0] * job["max_tokens"]
        assert result["usage"]["prompt_tokens"] == len(job["prompt"])
    overflow = request(port, TEXT, completion("x" * 4096, 1), 400)
    assert overflow["error"]["code"] == 400
    assert "context" in overflow["error"]["message"]
    for fields in (dict(prompt=""), dict(prompt="a\0b"), dict(stream="true"),
                   dict(stream=True, stop=[]), dict(stream=True, stop=[""]),
                   dict(stream=True, stop=["s"] * 5), dict(stream=True, stop="x" * 257),
                   dict(stream=True, stream_options={"unknown": True}),
                   dict(temperature=0.1), dict(stop=["Z"]), dict(top_p=1),
                   dict(max_tokens=2049), dict(prompt="x" * 60000)):
        assert "error" in request(port, TEXT, {"prompt": "a", **fields}, 400)
    request(port, TEXT, b'{"prompt":"a","prompt":"b"}', 400)
    request(port, "/v1/chat/completions", {"messages": []}, 400)
    request(port, TEXT, dict(prompt="x", model="wrong"), 404)
    assert request(port, TEXT, completion('"', 1))["choices"][0]["text"] == '"'

    # Cancel one owner mid-round and refill its slot while the peer runs.
    with ThreadPoolExecutor(1) as pool:
        peer = pool.submit(request, port, TEXT, completion("peer", 256))
        conn = HTTPConnection(HOST, port, timeout=5)
        try:
            conn.request("POST", TEXT, json.dumps(completion("abort", 512)))
            wait_metric(port, "q4_live_mask", minimum=3)
            conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        finally:
            conn.close()
        wait_metric(port, "q4_cancels_total", minimum=2)
        replacement = request(port, TEXT, completion("new", 3))
        assert replacement["choices"][0]["text"] == "nnn"
        assert not peer.done()
        assert peer.result()["choices"][0]["text"] == "p" * 256
    print("Qwen4 slot HTTP checks passed")


def stream(stack, port, prompt, limit, **fields):
    client = HTTPConnection(HOST, port, timeout=15)
    stack.callback(client.close)
    body = dict(completion(prompt, limit), stream=True, **fields)
    client.request("POST", TEXT, json.dumps(body))
    response = client.getresponse()
    stack.callback(response.close)
    assert response.status == 200 and response.getheader("Content-Type") == "text/event-stream"
    return client, response


def event(response):
    line = response.readline()
    assert line.startswith(b"data: ") and response.readline() == b"\n", line
    return json.loads(line[6:].decode("utf-8"))


def finish(response, reason, usage=None):
    text = []
    ids = set()
    while True:
        data = event(response)
        ids.add((data["id"], data["created"]))
        choice, = data["choices"]
        if choice["finish_reason"] is not None:
            assert choice["finish_reason"] == reason and not choice["text"]
            break
        assert choice["text"]
        text.append(choice["text"])
    assert len(ids) == 1
    if usage is not None:
        data = event(response)
        assert data["choices"] == [] and data["usage"]["completion_tokens"] == usage
    assert response.read() == b"data: [DONE]\n\n"
    return "".join(text)


with launch(cmd) as port, ExitStack() as stack:
    assert "error" in request(port, TEXT, dict(completion("x" * 4096, 1), stream=True), 400)
    client, response = stream(stack, port, "abort", 1024)
    assert event(response)["choices"][0]["text"] == "a"
    assert request(port, "/metrics")["q4_live_mask"] == 1
    _, stopped = stream(stack, port, "stop", 512, stop=["sss", "z"])
    assert finish(stopped, "stop") == ""
    wait_metric(port, "q4_cancels_total")
    client.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    response.close()
    client.close()
    wait_metric(port, "q4_cancels_total", minimum=2)
    conn, result = stream(stack, port, "retry", 5, stop="rrrrrr")
    assert finish(result, "length") == "rrrrr"
    sock = conn.sock
    conn.request("POST", TEXT, json.dumps(completion("buffered", 2)))
    assert json.loads(conn.getresponse().read())["choices"][0]["text"] == "bb"
    assert sock is conn.sock and sock is not None
    print("Incremental SSE, stop, reset and same-connection buffered reuse passed")


# The byte fixtures need a peer that can emit more than one repeated byte.
byte_peer = Path(__file__).resolve().with_name("test_q4_peer.py")
with launch([*cmd[:2], str(byte_peer), *cmd[3:]]) as port, ExitStack() as stack:
    _, split = stream(stack, port, "split", 10, stop=["STOP", "END"],
                      stream_options={"include_usage": True})
    _, partial = stream(stack, port, "partial", 10)
    assert finish(split, "stop", 4) == 'A"😀'
    assert finish(partial, "stop") == "X�"
    wait_metric(port, "q4_cancels_total")
    slow = HTTPConnection(HOST, port, timeout=15)
    stack.callback(slow.close)
    slow.connect()
    slow.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
    slow.request("POST", TEXT, json.dumps(dict(completion("pressure", 2048), stream=True)))
    wait_metric(port, "q4_live_mask")
    assert request(port, TEXT, completion("fast", 4))["choices"][0]["text"] == "ffff"
    stats = wait_metric(port, "q4_cancels_total", minimum=2)
    assert stats["client_aborts_total"] == 1 and stats["q4_live_mask"] == 0, stats
    assert request(port, TEXT, completion("reuse", 1))["choices"][0]["text"] == "r"
    print("SSE split UTF-8, stop across pieces, EOS and slow reader isolation passed")


def submit(stack, port, prompt, limit):
    client = HTTPConnection(HOST, port, timeout=30)
    stack.callback(client.close)
    client.request("POST", TEXT, json.dumps(completion(prompt, limit)))
    return client


def check(client, prompt, limit):
    response = client.getresponse()
    result = json.loads(response.read())
    assert response.status == 200, result
    choice = result["choices"][0]
    assert choice["text"] == prompt[0] * limit and choice["finish_reason"] == "length"
    usage = result["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (len(prompt), limit)
    return result["id"]


def fill(stack, port, count):
    jobs = [(chr(65 + i) * (i + 1), 256 + i) for i in range(count)]
    return [(submit(stack, port, *job), *job) for job in jobs]


def queue_deadline(command, width):
    timeout_ms = 200
    full = (1 << width) - 1
    with launch(command + ["--queue-timeout-ms", str(timeout_ms)]) as port, ExitStack() as stack:
        peers = fill(stack, port, width)
        before = wait_metric(port, "q4_live_mask", minimum=full)
        assert before["q4_live_mask"] == full
        assert before["q4_peak_live"] == width, before

        start = time.monotonic()
        queued = submit(stack, port, "queued", 1)
        response = queued.getresponse()
        elapsed = time.monotonic() - start
        assert elapsed >= timeout_ms / 1000, elapsed
        assert response.status == 503, response.status
        assert response.getheader("Retry-After") == "1"
        assert response.getheader("Connection") == "close"
        assert json.loads(response.read())["error"]["code"] == 503
        after = request(port, "/metrics")
        assert after["queue_timeouts_total"] == before["queue_timeouts_total"] + 1, after
        assert after["q4_live_mask"] == full and after["q4_cancels_total"] == 0, after
        assert after["q4_paired_steps_total"] > before["q4_paired_steps_total"], after

        ids = {check(*peer) for peer in peers}
        assert len(ids) == width
        done = request(port, "/metrics")
        assert done["q4_live_mask"] == 0, done
        assert done["q4_peak_live"] == width, done
        assert done["completion_tokens_total"] == sum(limit for _, _, limit in peers), done
        assert request(port, TEXT, completion("queued", 1))["choices"][0]["text"] == "q"
        print(f"{width} slots: queue deadline {elapsed:.3f}s, 503 + Retry-After, peers and retry passed")


def reset(client):
    client.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    client.close()


def flow_control():
    limit = 512
    with ExitStack() as stack:
        log = Path(stack.enter_context(TemporaryDirectory())) / "grants"
        command = [*cmd[:2], str(byte_peer), *cmd[3:], "--q4-slots", "4",
                   "--engine-arg", "--trace-grants", "--engine-arg", str(log),
                   "--q4-flow-control"]
        port = stack.enter_context(launch(command))

        def stall(mask):
            client = HTTPConnection(HOST, port, timeout=30)
            stack.callback(client.close)
            client.connect()
            client.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
            body = dict(completion("pressure", limit), stream=True,
                        stream_options={"include_usage": True})
            client.request("POST", TEXT, json.dumps(body))
            stats = wait_metric(port, "q4_parked_mask", timeout=30, minimum=mask)
            assert stats["q4_live_mask"] == stats["q4_parked_mask"] == mask, stats
            return client, stats["completion_tokens_total"]

        def grants():
            return list(struct.iter_unpack("<II", log.read_bytes()))

        slow, first = stall(1)
        victim, both = stall(3)
        assert 0 < first < limit and 0 < both - first < limit, (first, both)
        expected = [(1, 1)] * first + [(3, 2)] * (both - first)
        time.sleep(.1)
        assert request(port, "/health")["status"] == "ok"
        assert grants() == expected, "parked streams must not step"

        # The first retirement starts the refill delay. No runnable slot
        # remains to count it down, so the next request must still start.
        for prompt in ("fast", "next"):
            check(submit(stack, port, prompt, 4), prompt, 4)
            expected += [(7, 4)] * 4
        assert grants() == expected
        reset(victim)
        stats = wait_metric(port, "q4_cancels_total")
        assert stats["q4_live_mask"] == stats["q4_parked_mask"] == 1, stats
        check(submit(stack, port, "reuse", 3), "reuse", 3)
        expected += [(3, 2)] * 3
        assert grants() == expected

        response = slow.getresponse()
        assert response.status == 200 and response.chunked
        text = finish(response, "length", limit)
        assert text == "".join(f"{n:04d}" + "\0" * 4092 for n in range(limit, 0, -1))
        assert grants() == expected + [(1, 1)] * (limit - first)
        stats = request(port, "/metrics")
        assert stats["q4_live_mask"] == stats["q4_parked_mask"] == 0, stats
        assert stats["client_aborts_total"] == stats["q4_cancels_total"] == 1, stats
        print(f"Flow control: parked after {first} and {both-first} pieces, "
              f"peer grants, reset, reuse and all {limit} SSE pieces passed", flush=True)


def bounded_dispatch():
    with launch(cmd + ["--q4-max-overtakes", "2"]) as port, ExitStack() as stack:
        blockers = [submit(stack, port, name, 2048) for name in ("left", "right")]
        stats = wait_metric(port, "q4_live_mask", minimum=3)

        def enqueue(body):
            nonlocal stats
            client = HTTPConnection(HOST, port, timeout=15)
            stack.callback(client.close)
            client.request("POST", TEXT, body)
            before = stats["http_requests_total"]
            for probe in range(1, 21):
                stats = request(port, "/metrics")
                if stats["http_requests_total"] == before + probe + 1:
                    return client
            raise AssertionError("request did not reach the queue")

        first = enqueue(json.dumps(completion("first", 128)))
        default = enqueue(rb'{"prompt":"B\u0022"}')
        dropped = enqueue(json.dumps(completion("drop", 1)))
        short = enqueue(rb'{"prompt":"C","max_\u0074okens":12}')
        tied = enqueue(json.dumps(completion("D", 12)))
        tail = enqueue(json.dumps(completion("E", 13)))
        reset(dropped)
        assert request(port, "/health")["status"] == "ok"
        reset(blockers[1])

        # One vacancy: both shorter jobs pass both older tickets, then
        # both older tickets are protected, even after the first leaves.
        jobs = [(short, "C", 12), (tied, "D", 12), (first, "first", 128),
                (default, 'B"', 64), (tail, "E", 13)]
        for i, job in enumerate(jobs):
            ready = select.select([c.sock for c, _, _ in jobs[i:]], [], [], 15)[0]
            assert ready == [job[0].sock], (i, ready)
            check(*job)
        stats = request(port, "/metrics")
        assert stats["q4_overtakes_total"] == 4 and stats["q4_cancels_total"] == 1, stats
        reset(blockers[0])
        wait_metric(port, "q4_cancels_total", minimum=2)
        check(submit(stack, port, "retry", 1), "retry", 1)
        print("Bounded shortest first: stable ties, two protected waiters and reset passed")


def pressure(port, width):
    with ExitStack() as stack:
        full = (1 << width) - 1
        peers = fill(stack, port, width - 1)
        wait_metric(port, "q4_live_mask", minimum=full >> 1)
        victim = submit(stack, port, "victim", 2048)
        stats = wait_metric(port, "q4_live_mask", minimum=full)
        assert stats["q4_live_mask"] == full

        # Only the highest slot will be free. Queue more failed admissions
        # than fit in one round, then a long job ahead of a short one.
        dropped = submit(stack, port, "queued", 2048)
        rejected = [submit(stack, port, "x" * 4096, 1) for _ in range(width + 1)]
        head = submit(stack, port, "head", 2048)
        # Count the queued clients before resetting one and submitting the tail.
        expected = stats["http_requests_total"] + len(rejected) + 2
        for probe in range(1, 21):
            if request(port, "/metrics")["http_requests_total"] - probe == expected:
                break
        else:
            raise AssertionError("backlog did not reach server")
        tail = submit(stack, port, "tail", 3)
        tail.sock.shutdown(socket.SHUT_WR)
        reset(dropped)
        assert request(port, "/health")["status"] == "ok"
        assert not select.select([head.sock, tail.sock], [], [], 0)[0]
        reset(victim)
        for client in rejected:
            response = client.getresponse()
            assert response.status == 400
            assert "context" in json.loads(response.read())["error"]["message"]
        wait_metric(port, "q4_cancels_total")
        stats = wait_metric(port, "q4_live_mask", minimum=full)
        wait_metric(port, "q4_paired_steps_total", minimum=stats["q4_paired_steps_total"] + 3)
        assert not select.select([tail.sock], [], [], 0)[0], "skipped the oldest queued request"
        reset(head)
        ids = {check(tail, "tail", 3)}
        assert request(port, "/metrics")["q4_live_mask"] == full >> 1
        ids.update(check(*peer) for peer in peers)
        assert len(ids) == width
        stats = request(port, "/metrics")
        assert stats["q4_live_mask"] == 0, stats
        assert stats["client_aborts_total"] == stats["q4_cancels_total"] == 2, stats
        print(f"{width} slots: FIFO refill, cancellation and isolation passed", flush=True)


def refill_during_decode(port, width, vacancies):
    with ExitStack() as stack:
        survivors = width - vacancies
        peers = fill(stack, port, survivors)
        mask = (1 << survivors) - 1
        wait_metric(port, "q4_live_mask", minimum=mask)
        shorts = [submit(stack, port, "short", 64) for _ in range(vacancies)]
        wait_metric(port, "q4_live_mask", minimum=(1 << width) - 1)
        # Leave more queued clients than can fit in a single refill group.
        queued = [(submit(stack, port, name, 1), name, 1)
                  for name in "abcdef"[:vacancies + 1]]
        for client in shorts:
            check(client, "short", 64)
        for job in queued:
            check(*job)
        assert request(port, "/metrics")["q4_live_mask"] == mask
        for peer in peers:
            check(*peer)
        print(f"{width} slots: paced refill while decoders remain live passed")


flow_control()
bounded_dispatch()
queue_deadline(cmd + ["--q4-max-overtakes", "1"], 2)

for width, vacancies in ((4, 1), (8, 3)):
    with launch(cmd + ["--q4-slots", str(width)]) as port:
        refill_during_decode(port, width, vacancies)


for width in (2, 4, 8, 16):
    command = cmd + ["--q4-slots", str(width)]
    queue_deadline(command, width)
    with launch(command) as port:
        pressure(port, width)


with launch(cmd) as port:
    jobs = [completion("a", 4), completion("b", 6), completion("bad", 0)]
    result = measure(port, jobs, 2, 120000)
    assert (result["attempted"], result["completed"], result["failed"]) == (3, 2, 1), result
    assert result["within_slo"] == 2 and result["goodput_rps"] == 2 / result["seconds"]
    assert result["output_tokens_s"] == 10 / result["seconds"] and result["p95_e2e_ms"] > 0
    late = measure(port, [completion("slow", 8)], 1, 1)
    assert late["completed"] == 1 and late["goodput_rps"] == 0, late
    failed = measure(port, [completion("bad", 0)], 1, 100)
    assert failed["p95_e2e_ms"] is None and failed["goodput_rps"] == 0, failed
    print("HTTP goodput: on time, late, rejected and all failed passed")
