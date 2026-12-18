"""MTP decode must produce the same token IDs as --no-mtp, greedy and sampled.

Sampled MTP draws the verified rows in order with the same RNG, so a fixed seed
gives the single-token sequence exactly."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

# (prompt, token count). The long cases cross positions 512 and 1024, where attention
# switches to split-K stripes on SM120 and SM86 respectively.
FILLER = "The river runs past the old mill, and the miller counts every sack of grain. "
CASES = [
    ("Name the capital of France.", 128),
    ("Explain how a CPU pipeline works, step by step.", 700),
    ("Write a short story about a lighthouse keeper.", 128),
    ("Scrivi una ricetta per la carbonara.", 128),
    ("Write a Python function that reverses a linked list.", 128),
    ("Implement a complete chess game in Python with all rules, undo and unit tests.", 1536),
    (FILLER * 25 + "Continue the story.", 250),
    (FILLER * 60 + "Continue the story.", 250),
]
SAMPLED = ("--temp", "0.7", "--seed", "5", "--top-p", "0.9", "--repeat-penalty", "1.1")


def generate(cfg, prompt, count, *options):
    command = [cfg.executable, "-m", cfg.model, "--ple-gguf", cfg.ple, "--gpu", str(cfg.gpu),
               "--max-seq", "8192" if cfg.gsq else "4096", "--temp", "0",
               "--tokens", "-n", str(count)]
    command.extend(["--input-ids", str(prompt)] if isinstance(prompt, Path) else ["-p", prompt])
    command.extend(options)
    return list(map(int, subprocess.check_output(command, timeout=120).split()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable")
    p.add_argument("model")
    p.add_argument("ple")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--gsq", action="store_true", help="SM86 GSQ_MMQ: explicit --mtp, FP16 KV")
    p.add_argument("--long-ids", type=Path, help="4096 little-endian input IDs for the sparse verify regression")
    cfg = p.parse_args()
    failures = 0
    cases = CASES
    mtp_options = ("--mtp",) if cfg.gsq else ()
    # SM86 decodes one token at a time at T > 0, so GSQ has no sampled verify to check.
    runs = [("--kv-fp16", ())] if cfg.gsq else [("--kv-fp16", ()), ("--kv-fp32", ()), ("--kv-fp16", SAMPLED)]
    if cfg.gsq:
        cases = CASES[:1] + [CASES[4], (FILLER * 120 + "Continue this story for 500 words.", 128)]
    for kv, sampling in runs:
        for prompt, count in cases:
            single = generate(cfg, prompt, count, "--no-mtp", kv, *sampling)
            mtp = generate(cfg, prompt, count, kv, *mtp_options, *sampling)
            split = next((i for i, (a, b) in enumerate(zip(single, mtp)) if a != b),
                         min(len(single), len(mtp)) if len(single) != len(mtp) else None)
            ok = single == mtp and len(single) >= 2
            failures += not ok
            mode = "sampled" if sampling else "greedy"
            print(f"{'ok  ' if ok else 'FAIL'} {kv} {mode} {prompt[:32]!r}: {len(single)}/{len(mtp)} IDs, "
                  f"first difference {split}", flush=True)
            if not ok:
                # A changing baseline cannot establish a verify-path regression.
                # Keep the original failure even if a retry happens to match.
                repeat_single = generate(cfg, prompt, count, "--no-mtp", kv, *sampling)
                repeat_mtp = generate(cfg, prompt, count, kv, *mtp_options, *sampling)
                print(f"     repeat matches: --no-mtp={single == repeat_single}, "
                      f"MTP={mtp == repeat_mtp}", flush=True)
    if cfg.gsq:
        # Exercise k_idx_score_vec at n_kv > 2051 for every compiled MTP_K, including 2/3.
        with tempfile.TemporaryDirectory() as tmp:
            path = cfg.long_ids or Path(tmp) / "long.u32"
            if not cfg.long_ids:
                ids = subprocess.check_output([cfg.executable, "-m", cfg.model, "--gpu", str(cfg.gpu),
                                               "--tokenize", "-p", FILLER * 300 + "Continue the story."]).split()
                assert len(ids) >= 4096
                path.write_bytes(struct.pack("<4096I", *map(int, ids[:3] + ids[-4093:])))
            assert path.stat().st_size == 4096 * 4
            single = generate(cfg, path, 128, "--no-mtp", "--kv-fp16")
            mtp = generate(cfg, path, 128, "--mtp", "--kv-fp16")
            assert len(single) >= 2 and single == mtp, "sparse verify IDs differ"
            print(f"ok   --kv-fp16 long.u32 4096+{len(single)} IDs", flush=True)
    assert not failures, f"{failures} cases differ"


if __name__ == "__main__":
    main()
