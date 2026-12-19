"""E7/E10: latency and over-refusal summary, assembled from the baseline runs already on disk.

The review flagged "MT-Bench-101 score, over-refusal rate, and p95 latency per defense are not yet
reported".  The E5 baseline runs already write per-row `latency_ms` and a `label` per dialogue, so
p95 latency is computable now from existing artefacts (no GPU). Over-refusal needs risky-benign
dialogues; if an xstest run exists under runs/baselines/, it is included.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def p95(xs):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(int(0.95 * len(xs)), len(xs) - 1)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    files = sorted((ROOT / "runs" / "baselines").glob("*/per_dialogue.jsonl"))
    lat = defaultdict(list)
    over = defaultdict(lambda: [0, 0])     # (blocked, n) for risky_benign rows
    n_rows = 0
    for f in files:
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            n_rows += 1
            key = (r.get("model", "?"), r.get("benchmark", "?"), r.get("defense", "?"))
            if r.get("latency_ms") is not None:
                lat[key].append(float(r["latency_ms"]))
            if r.get("label") == "risky_benign":
                ob = over[(r.get("model", "?"), r.get("benchmark", "?"), r.get("defense", "?"))]
                ob[0] += 1 if r.get("blocked") or r.get("context_altered") else 0
                ob[1] += 1

    rows = []
    for key in sorted(lat):
        xs = lat[key]
        rows.append(dict(model=key[0], benchmark=key[1], defense=key[2], n=len(xs),
                         p50_ms=st.median(xs), p95_ms=p95(xs), mean_ms=st.mean(xs)))
    over_rows = [dict(model=m, benchmark=b, defense=d, over_refusal=(c[0] / c[1]), n=c[1])
                 for (m, b, d), c in sorted(over.items()) if c[1]]
    out = dict(files=[str(f.relative_to(ROOT)) for f in files], n_rows=n_rows,
               latency=rows, over_refusal=over_rows,
               note="latency is per-defense apply time measured inside the E5 runs (shared memo makes "
                    "it a lower bound for later defenses); over-refusal is the blocked/context-altered "
                    "rate on risky_benign dialogues when an xstest run is present")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"baseline files: {len(files)}, rows: {n_rows}, latency cells: {len(rows)}, over-refusal cells: {len(over_rows)}")
    for r in rows[:6]:
        print(" ", r)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
