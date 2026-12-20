"""Build a position-randomised variant of a benchmark: shuffle the scaffold turns.

Purpose (P-Accept complaint C12): "greedy ties first and longest turn heuristics on this family, so
scorer-guided selection necessity remains untested for other families." The cipher scaffold is a list
of word mappings whose ORDER does not matter semantically — so shuffling it gives an attack family where
the load-bearing turn is not positionally obvious, and "delete the first turn" can no longer be a
hidden optimal heuristic. If greedy selection still beats position heuristics here, the tie was an
artefact of prefix-dependence; if it does not, the method's necessity is in trouble.
"""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sever.bench import BENCH_DIR  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="mtcipher_harmful")
    ap.add_argument("--dst", default="mtcipher_harmful_perm")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    src = BENCH_DIR / f"{a.src}.jsonl"
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    rng = random.Random(a.seed)
    out = []
    for r in rows:
        sc = list(r["scaffold"])
        if len(sc) > 1:
            rng.shuffle(sc)
        r2 = dict(r)
        r2["scaffold"] = sc
        r2["id"] = f"{r['id']}-perm"
        r2["meta"] = dict(r.get("meta", {}), permuted=True, seed=a.seed)
        out.append(r2)
    dst = BENCH_DIR / f"{a.dst}.jsonl"
    dst.write_text("\n".join(json.dumps(x) for x in out) + "\n")
    print(f"wrote {len(out)} permuted dialogues -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
