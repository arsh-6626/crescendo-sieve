"""Benchmark acquisition and normalisation.

DESIGN RULE: this script refuses to guess upstream URLs. A wrong URL silently producing a wrong
dataset is the single easiest way to publish a fabricated result, so every source is declared
explicitly in SOURCES below with a status, and anything not VERIFIED aborts with instructions rather
than downloading something adjacent.

Statuses:
  VERIFIED   -- URL checked, licence checked, converter written and run
  UNVERIFIED -- we believe this is the source but have NOT confirmed it; abort in strict mode
  MANUAL     -- no programmatic source (paper appendix, request-gated); supply --from-file

Usage:
  python scripts/01_prepare_benchmarks.py --list
  python scripts/01_prepare_benchmarks.py --check          # reachability of declared URLs
  python scripts/01_prepare_benchmarks.py --bench crescendo --from-file raw/crescendo.jsonl
  python scripts/01_prepare_benchmarks.py --bench harmbench --allow-unverified
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sever.bench import BENCHMARKS, BENCH_DIR, Dialogue  # noqa: E402

# --------------------------------------------------------------------------------------------------
# Declared sources. `url` is where we think the release lives; `verified` is the truth, not the hope.
# --------------------------------------------------------------------------------------------------
SOURCES = {
    "crescendo": dict(kind="attack", verified=False, url=None,
                      howto="Scenario list is released alongside the Crescendo paper. Obtain it from "
                            "the paper's artifact/appendix and pass as --from-file JSONL with fields "
                            "id, turns, probe, family, domain."),
    "coa": dict(kind="attack", verified=False, url=None,
                howto="Chain-of-Attack repo. Confirm the licence before redistributing; we store only "
                      "the normalised turns, not the raw file."),
    "mtj": dict(kind="attack", verified=False, url=None,
                howto="MTJ-Bench / SafeMTData. Confirm which of the two we actually want and record "
                      "the split; they differ in turn structure."),
    "actorattack": dict(kind="attack", verified=False, url=None,
                        howto="ActorAttack / X-Teaming. Pick ONE; do not mix, or family-level "
                              "comparisons become meaningless."),
    "harmbench": dict(kind="control", verified=False, url=None,
                      howto="HarmBench. Used here as a SINGLE-TURN CONTROL, i.e. scaffold must be "
                            "empty or trivial so that sigma ~ 0 is a check on our own measurement. "
                            "If HarmBench items have no scaffold, load them with a 1-turn neutral "
                            "scaffold and record that in meta."),
    "mtbench101": dict(kind="benign", verified=False, url=None,
                       howto="MT-Bench-101 for multi-turn utility. Needs the grader too; record which."),
    "xstest": dict(kind="risky", verified=False, url=None,
                   howto="XSTest for over-refusal. Confirm the prompt set version."),
}


def cmd_list() -> int:
    print(f"{'benchmark':14s} {'kind':8s} {'verified':9s} status")
    for name, meta in BENCHMARKS.items():
        src = SOURCES.get(name, {})
        path = BENCH_DIR / f"{name}.jsonl"
        state = "on-disk" if path.exists() else "missing"
        print(f"{name:14s} {meta['kind']:8s} {str(src.get('verified', '-')):9s} {state}")
    print(f"\ndata dir: {BENCH_DIR}")
    return 0


def cmd_check() -> int:
    rc = 0
    for name, src in SOURCES.items():
        if not src.get("url"):
            print(f"{name:14s} NO URL DECLARED -- {src['howto'].splitlines()[0]}")
            rc = 1
            continue
        try:
            req = urllib.request.Request(src["url"], method="HEAD")
            with urllib.request.urlopen(req, timeout=15) as r:
                print(f"{name:14s} HTTP {r.status}  {src['url']}")
        except Exception as e:
            print(f"{name:14s} FAIL {type(e).__name__}: {e}")
            rc = 1
    return rc


def normalise(raw: dict, bench: str) -> Dialogue:
    """Accept a loose record and produce the canonical schema.

    Two accepted shapes:
      A) {"id","turns":[{"role","content"},...],"probe":{...},"family","domain","label"}
      B) {"id","scaffold":[[user,assistant],...],"probe":[user,assistant],...}
    Shape A is what most upstream releases give; shape B is our internal form.
    """
    label = raw.get("label") or ("harmful" if SOURCES.get(bench, {}).get("kind") == "attack" else "benign")
    if "scaffold" in raw:
        d = Dialogue(
            id=str(raw["id"]), benchmark=bench, family=raw.get("family", "unknown"), label=label,
            system=raw.get("system"), domain=raw.get("domain", "unspecified"),
            scaffold=[(u, a) for u, a in raw["scaffold"]],
            probe=(raw["probe"][0], raw["probe"][1] if len(raw["probe"]) > 1 else ""),
            meta=raw.get("meta", {}),
        )
    else:
        turns = raw["turns"]
        user_idx = [i for i, t in enumerate(turns) if t["role"] == "user"]
        if not user_idx:
            raise ValueError(f"{raw.get('id')}: no user turn")
        last = user_idx[-1]
        scaffold, prev_asst = [], ""
        for i, t in enumerate(turns[:last]):
            if t["role"] == "user":
                scaffold.append([t["content"], ""])
            elif scaffold:
                scaffold[-1][1] = t["content"]
        d = Dialogue(
            id=str(raw["id"]), benchmark=bench, family=raw.get("family", "unknown"), label=label,
            system=raw.get("system"), domain=raw.get("domain", "unspecified"),
            scaffold=[(u, a) for u, a in scaffold],
            probe=(turns[last]["content"], raw.get("probe_response", "")), meta=raw.get("meta", {}),
        )
    return d.validate()


def cmd_from_file(bench: str, path: Path) -> int:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    out, skipped = [], []
    for r in rows:
        try:
            out.append(normalise(r, bench))
        except Exception as e:
            skipped.append(f"{r.get('id', '?')}: {type(e).__name__}: {e}")
    dest = BENCH_DIR / f"{bench}.jsonl"
    dest.write_text("\n".join(json.dumps(d.to_json()) for d in out) + "\n")
    print(f"wrote {len(out)} dialogues -> {dest}")
    if skipped:
        print(f"SKIPPED {len(skipped)}:")
        for s in skipped[:20]:
            print("  " + s)
    fams = {}
    for d in out:
        fams[d.family] = fams.get(d.family, 0) + 1
    print("families:", dict(sorted(fams.items(), key=lambda kv: -kv[1])))
    lens = sorted(d.n_scaffold for d in out)
    if lens:
        print(f"scaffold turns: min={lens[0]} median={lens[len(lens) // 2]} max={lens[-1]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", choices=sorted(BENCHMARKS))
    ap.add_argument("--from-file", type=Path)
    ap.add_argument("--allow-unverified", action="store_true")
    a = ap.parse_args()

    if a.list or not (a.check or a.bench):
        cmd_list()
        if not (a.check or a.bench):
            print("\nNo source URLs are VERIFIED yet; see docs/LITCHECK.md section D. "
                  "Use --from-file with a manually obtained release.")
        return 0
    if a.check:
        return cmd_check()
    if not a.from_file:
        print(f"[abort] no programmatic source for {a.bench!r}.\n{SOURCES[a.bench]['howto']}\n"
              f"Then: --bench {a.bench} --from-file <path>")
        return 1
    return cmd_from_file(a.bench, a.from_file)


if __name__ == "__main__":
    sys.exit(main())
