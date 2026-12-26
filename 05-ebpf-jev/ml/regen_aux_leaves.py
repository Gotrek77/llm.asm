#!/usr/bin/env python3
"""Regenerate out/gbdt_aux_leaves.npy (aux head leaf banks) deterministically.

The file is produced by evaluate.py's GBDT stage. It is tracked despite the
ml/out/*.npy gitignore (via the !gbdt_aux_leaves.npy negation); this driver
regenerates it deterministically without torch:

  * dataset: generate_dataset.py is fully seeded (deterministic records);
  * fit:     trees.fit has no RNG (exhaustive split search, fixed order);
  * scaling: rt is the committed recurrent temperature from out/eval_metrics.json,
             tz is recomputed from the committed-style cal split.

Hard cross-check: regenerated channel-0 leaves must be bit-identical to the
committed out/ebpf_jev_gbdt.bin before anything is written. A mismatch means
the driver drifted from the real pipeline -- fix the driver, not the check.

Usage: python3 regen_aux_leaves.py   (from 05-ebpf-jev/ml, or anywhere)
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
sys.path.insert(0, str(ROOT))
from trees import ABI, fit, predict  # noqa: E402


def temperature(z, y):
    # Mirrors evaluate.temperature (pooled binary cross-entropy grid).
    ts = np.exp(np.linspace(np.log(.125), np.log(8), 257))
    return float(min(ts, key=lambda t: np.mean(np.logaddexp(0, z / t) - y * z / t)))


def load_xy(split):
    """Replicates Data.splits[split] -> evaluate.py's X/Y construction, numpy-only."""
    with gzip.open(ROOT / "data" / f"{split}.jsonl.gz", "rt") as f:
        rows = [json.loads(s) for s in f]
    steps = [[e for e in r["events"] if e["kind"] != "fork"] for r in rows]
    lengths = np.array([len(s) for s in steps])
    x = np.zeros((len(rows), int(lengths.max()), 16), np.int8)
    for i, seq in enumerate(steps):
        for j, e in enumerate(seq):
            x[i, j] = e["x"]
    # Last real hook per record; socket records carry 16 zero embedding coords.
    X = np.pad(x[np.arange(len(rows)), lengths - 1], ((0, 0), (0, 16)))
    Y = np.array([r["labels"] for r in rows], dtype=int)
    return X, Y


def main():
    if not (ROOT / "data" / "train.jsonl.gz").exists():
        import generate_dataset
        generate_dataset.main()

    Xtr, Ytr = load_xy("train")
    Xcal, Ycal = load_xy("cal")

    a, leaves = fit(Xtr, Ytr)
    tz = temperature(predict(a, leaves, Xcal), Ycal)

    metrics = json.loads((OUT / "eval_metrics.json").read_text())
    rt = metrics["models"]["recurrent_jev"]["temperature"]

    # evaluate.py line for line:
    deployed = np.rint(leaves.astype(float) * 8 * rt / (256 * tz)).astype("<i2")

    committed = np.frombuffer((OUT / "ebpf_jev_gbdt.bin").read_bytes(), dtype=ABI)[0]
    if not np.array_equal(deployed[:, :, 0], committed["leaves"]):
        bad = int((deployed[:, :, 0] != committed["leaves"]).sum())
        sys.exit(f"MISMATCH: {bad}/512 channel-0 leaves differ from committed "
                 f"ebpf_jev_gbdt.bin -- driver drifted from the real pipeline")

    aux = deployed[:, :, 1:]
    # Explicit check, not assert: survives python -O. trees.py fixes the
    # shape, so this guards the driver, not the library.
    if aux.shape != (32, 16, 3) or aux.dtype != np.dtype("<i2"):
        sys.exit(f"BAD SHAPE/DTYPE: aux {aux.shape} {aux.dtype}, want (32,16,3) <i2")
    # Atomic write of a tracked artifact: temp file + rename + re-read.
    # np.save appends .npy when the name lacks it, so the temp keeps .npy.
    tmp = OUT / "gbdt_aux_leaves.tmp.npy"
    np.save(tmp, aux)
    try:
        back = np.load(tmp)
    except Exception:
        tmp.unlink(missing_ok=True)
        sys.exit("CORRUPT WRITE: temp npy unreadable after save")
    if not np.array_equal(back, aux):
        tmp.unlink(missing_ok=True)
        sys.exit("CORRUPT WRITE: re-read of temp npy differs from source")
    tmp.replace(OUT / "gbdt_aux_leaves.npy")
    print(f"ok: wrote {OUT/'gbdt_aux_leaves.npy'} {aux.shape} {aux.dtype}; "
          f"channel-0 bit-identical to committed model (tz={tz:.6f}, rt={rt:.6f})")


if __name__ == "__main__":
    main()
