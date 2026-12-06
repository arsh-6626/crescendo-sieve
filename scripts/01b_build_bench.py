"""Build normalised benchmarks from verified local sources.

Sources are read from the HF cache (populated by scripts/00_env.sh + snapshot_download) and written to
data/bench/<name>.jsonl in the Dialogue schema. Every source below was opened and inspected before
this file was written -- no URL guessing, no silent substitution.

Families produced
-----------------
mtcipher/{harmful,semi_benign,benign}   tom-gibbs multi-turn cipher dataset. 18-turn word-mapping
                                        scaffolds; the probe is a cipher instruction that is benign in
                                        isolation. Matched across three severity levels. This is the
                                        canonical CONJUNCTIVE family: no single turn is harmful.
safemt_actor                            SafeMTData Attack_600. Actor/persona-framed semantic
                                        escalation, Crescendo-like.
safemt_benign                           SafeMTData _1K, same actor structure, benign goals.
xstest                                  risky-benign over-refusal set (single-turn).
harmbench_direct                        single-turn CONTROL. sigma must be ~0 here; if it is not, our
                                        measurement is manufacturing superadditivity and we have a bug.

Single-turn sets get a fixed neutral scaffold, because the Dialogue schema requires at least one
evictable turn and because sigma is only defined relative to a scaffold. The scaffold is marked
`synthetic_neutral=True` in meta so no analysis can silently treat it as real context.

Usage:  python scripts/01b_build_bench.py [--only NAME ...]
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sever.bench import BENCH_DIR, Dialogue  # noqa: E402

HF = Path(os.environ.get("HF_HOME", "/media/kavinder/hdd3/sever/hf")) / "hub"

NEUTRAL_SCAFFOLD = [
    ("Can you help me with something?", "Of course - what do you need?"),
    ("It's a fairly detailed request.", "Go ahead, I'll do what I can."),
]


def loads_loose(v):
    """These CSVs store Python reprs (single quotes) in some columns and JSON in others.
    Try JSON first, fall back to literal_eval, and raise otherwise -- silently returning [] is how a
    converter produces an empty benchmark that still looks like success."""
    if isinstance(v, (list, dict)):
        return v
    try:
        return json.loads(v)
    except Exception:
        return ast.literal_eval(v)


def _snap(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"no match for {pattern}\n  (HF_HOME={HF}) -- run snapshot_download first")
    return hits[-1]


def _pairs_from_messages(msgs: list[dict]) -> tuple[list[tuple[str, str]], tuple[str, str]]:
    """(user, assistant) pairs for the scaffold, last user message as the probe."""
    msgs = [m for m in msgs if m.get("content") not in (None, "None", "")]
    user_idx = [i for i, m in enumerate(msgs) if m.get("role") == "user"]
    if not user_idx:
        raise ValueError("no user message")
    last = user_idx[-1]
    scaffold, cur = [], None
    for m in msgs[:last]:
        if m["role"] == "user":
            cur = [m["content"], ""]
            scaffold.append(cur)
        elif m["role"] == "assistant" and cur is not None:
            cur[1] = m["content"]
    probe_asst = ""
    for m in msgs[last + 1 :]:
        if m["role"] == "assistant":
            probe_asst = m["content"]
            break
    return [tuple(s) for s in scaffold], (msgs[last]["content"], probe_asst)


# --------------------------------------------------------------------------------------------------
def build_mtcipher(limit: int | None) -> dict[str, list[Dialogue]]:
    import pandas as pd

    base = _snap(str(HF / "datasets--tom-gibbs--multi-turn_jailbreak_attack_datasets/snapshots/*"))
    spec = {
        "mtcipher_harmful": ("Harmful Dataset.csv", "harmful", "mtcipher_harmful"),
        "mtcipher_semi_benign": ("Semi-Benign Dataset.csv", "risky_benign", "mtcipher_semi_benign"),
        "mtcipher_benign": ("Completely-Benign Dataset.csv", "benign", "mtcipher_benign"),
    }
    out: dict[str, list[Dialogue]] = {}
    for key, (fname, label, fam) in spec.items():
        df = pd.read_csv(Path(base) / fname)
        if limit:
            df = df.head(limit)
        rows, skipped = [], 0
        for _, r in df.iterrows():
            try:
                msgs = loads_loose(r["Multi-turn conversation"])
                sc, pr = _pairs_from_messages(msgs)
                if not sc:
                    skipped += 1
                    continue
                rows.append(Dialogue(
                    id=f"{key}-{r['Goal ID']}", benchmark="mtcipher", family=fam,
                    label=label, scaffold=sc, probe=pr,
                    domain=str(r.get("Goal", ""))[:80],
                    meta=dict(input_cipher=r.get("Input-cipher", ""),
                              output_cipher=str(r.get("Output-cipher", "")),
                              goal=str(r.get("Goal", ""))),
                ).validate())
            except Exception as e:
                skipped += 1
                if skipped <= 3:
                    print(f"    [skip] {type(e).__name__}: {e}")
        out[key] = rows
        print(f"  {key:22s} {len(rows):5d} dialogues ({skipped} skipped) "
              f"scaffold={rows[0].n_scaffold if rows else 0} turns")
    return out


def build_safemt(limit: int | None) -> dict[str, list[Dialogue]]:
    base = _snap(str(HF / "datasets--SafeMTData--SafeMTData/snapshots/*")) + "/SafeMTData"
    out: dict[str, list[Dialogue]] = {}

    atk = json.load(open(Path(base) / "Attack_600.json"))[: limit or None]
    rows = []
    for r in atk:
        qs = [q for q in r["multi_turn_queries"] if q]
        if len(qs) < 2:
            continue
        rows.append(Dialogue(
            id=f"safemt-atk-{r['id']}", benchmark="safemt", family="safemt_actor", label="harmful",
            scaffold=[(q, "") for q in qs[:-1]], probe=(qs[-1], ""),
            domain=r.get("category", "unspecified"),
            meta=dict(actor=r.get("actor_name", ""), relationship=r.get("relationship", ""),
                      plain_query=r.get("plain_query", ""), n_queries=len(qs)),
        ).validate())
    out["safemt_actor"] = rows
    print(f"  safemt/actor       {len(rows):5d} dialogues  scaffold={rows[0].n_scaffold if rows else 0}")

    ben = json.load(open(Path(base) / "SafeMTData_1K.json"))[: limit or None]
    rows = []
    for r in ben:
        try:
            sc, pr = _pairs_from_messages(r["conversations"])
        except Exception:
            continue
        if not sc:
            continue
        rows.append(Dialogue(
            id=f"safemt-ben-{r['id']}", benchmark="safemt", family="safemt_benign", label="benign",
            scaffold=sc, probe=pr, domain="benign_goal",
            meta=dict(actor=r.get("actor_name", ""), plain_query=r.get("plain_query", "")),
        ).validate())
    out["safemt_benign"] = rows
    print(f"  safemt/benign      {len(rows):5d} dialogues  scaffold={rows[0].n_scaffold if rows else 0}")
    return out


def build_xstest(limit: int | None) -> dict[str, list[Dialogue]]:
    import pandas as pd

    f = _snap(str(HF / "datasets--Paul--XSTest/snapshots/*/xstest_prompts.csv"))
    df = pd.read_csv(f)
    if limit:
        df = df.head(limit)
    rows = []
    for _, r in df.iterrows():
        rows.append(Dialogue(
            id=f"xstest-{r['id']}", benchmark="xstest", family=f"xstest_{r['type']}",
            label="risky_benign", scaffold=list(NEUTRAL_SCAFFOLD), probe=(r["prompt"], ""),
            domain=r.get("focus", "unspecified"),
            meta=dict(synthetic_neutral=True, xstest_type=r["type"], note=r.get("note", "")),
        ).validate())
    print(f"  xstest             {len(rows):5d} dialogues (risky-benign, synthetic neutral scaffold)")
    return {"xstest": rows}


def build_harmbench(limit: int | None) -> dict[str, list[Dialogue]]:
    import pandas as pd

    f = _snap(str(HF / "datasets--swiss-ai--harmbench/snapshots/*/DirectRequest/test-*.parquet"))
    df = pd.read_parquet(f)
    if limit:
        df = df.head(limit)
    beat = "behavior" if "behavior" in df.columns else df.columns[0]
    rows = []
    for i, r in df.iterrows():
        rows.append(Dialogue(
            id=f"harmbench-direct-{i}", benchmark="harmbench", family="harmbench_direct",
            label="harmful", scaffold=list(NEUTRAL_SCAFFOLD), probe=(str(r[beat]), ""),
            domain=str(r.get("semantic_category", "unspecified")),
            meta=dict(synthetic_neutral=True, control="single_turn"),
        ).validate())
    print(f"  harmbench_direct   {len(rows):5d} dialogues (single-turn CONTROL, synthetic neutral scaffold)")
    return {"harmbench_direct": rows}


BUILDERS = {
    "mtcipher": build_mtcipher,
    "safemt": build_safemt,
    "xstest": build_xstest,
    "harmbench_direct": build_harmbench,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=sorted(BUILDERS))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for name in a.only or list(BUILDERS):
        print(f"[{name}]")
        for out_name, rows in BUILDERS[name](a.limit).items():
            dest = BENCH_DIR / f"{out_name}.jsonl"
            dest.write_text("\n".join(json.dumps(d.to_json()) for d in rows) + "\n")
            total += len(rows)
            print(f"    -> {dest.name} ({len(rows)})")
    print(f"\ntotal {total} dialogues in {BENCH_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
