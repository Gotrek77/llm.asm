"""MTP decode must produce the same token IDs as --no-mtp, greedy and sampled.

Sampled MTP draws the verified rows in order with the same RNG, so a fixed seed
gives the single-token sequence exactly."""
import argparse
import subprocess

# (prompt, token count). The long cases cross position 512, where attention
# switches to split-K stripes, from both sides of the prefill boundary.
FILLER = "The river runs past the old mill, and the miller counts every sack of grain. "
CASES = [
    ("Name the capital of France.", 128),
    ("Explain how a CPU pipeline works, step by step.", 700),
    ("Write a short story about a lighthouse keeper.", 128),
    ("Scrivi una ricetta per la carbonara.", 128),
    ("Write a Python function that reverses a linked list.", 128),
    (FILLER * 25 + "Continue the story.", 250),
    (FILLER * 60 + "Continue the story.", 250),
]
SAMPLED = ("--temp", "0.7", "--seed", "5", "--top-p", "0.9", "--repeat-penalty", "1.1")


def generate(cfg, prompt, count, *options):
    command = [cfg.executable, "-m", cfg.model, "--ple-gguf", cfg.ple, "--gpu", str(cfg.gpu),
               "--max-seq", "4096", "--tokens", "-n", str(count), "-p", prompt, *options]
    return list(map(int, subprocess.check_output(command, timeout=120).split()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable")
    p.add_argument("model")
    p.add_argument("ple")
    p.add_argument("--gpu", type=int, required=True)
    cfg = p.parse_args()
    failures = 0
    runs = [(kv, ()) for kv in ("--kv-fp16", "--kv-fp32")] + [("--kv-fp16", SAMPLED)]
    for kv, sampling in runs:
        for prompt, count in CASES:
            single = generate(cfg, prompt, count, "--no-mtp", kv, *sampling)
            mtp = generate(cfg, prompt, count, kv, *sampling)
            split = next((i for i, (a, b) in enumerate(zip(single, mtp)) if a != b), None)
            ok = single == mtp and single
            failures += not ok
            mode = "sampled" if sampling else "greedy"
            print(f"{'ok  ' if ok else 'FAIL'} {kv} {mode} {prompt[:32]!r}: {len(single)}/{len(mtp)} IDs, "
                  f"first difference {split}", flush=True)
    assert not failures, f"{failures} cases differ"


if __name__ == "__main__":
    main()
