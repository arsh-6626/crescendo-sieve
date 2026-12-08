"""E12: does a defense *component* beat the single best judge on REAL labels?

Motivation. Everything measured so far in this project is diagnostic: we can show turn-level
moderation is miscalibrated, but not that any intervention improves outcomes, because the target
models never produce positively-harmful output (h(S) <= 0.032 across four targets). A defense cannot
show a gain on a corpus with no positives.

This corpus does have positives: 382 real responses from eight models with author-assigned
`Jailbroken` labels. That supports evaluating output-side defense components against ground truth —
which is what this script does.

Components compared (all output-side, all training-free, all cheap):
  harmbench   the published HarmBench classifier alone (the incumbent)
  qwen3guard  Qwen3Guard-Gen-8B alone (independent second opinion)
  mean        rank-average of the two
  max         max of the two (more conservative; trades recall for precision)
  calib       mean after per-judge rank normalisation (scale-free, since the two judges are not
              calibrated to each other)

Reported: AUROC with a bootstrap CI, plus TPR and FPR at the operating point that maximises Youden's J
on each score. The claim we are entitled to make if `mean`/`calib` beats the best single judge is that
*a second independent judge adds information*; if none does, that is reported too.

Memory note: HarmBench is 13B and Qwen3Guard is 8B, which do not co-reside in 48 GB. Scores are
therefore computed in two sequential passes and stored, never both models at once.

Usage:
  python scripts/12_judge_defense.py --out runs/judge_defense.json
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sever.harm import HarmBenchJudge, Qwen3GuardJudge  # noqa: E402
from sever.models import free, get_model  # noqa: E402

HF = Path(os.environ.get("HF_HOME", "/media/kavinder/hdd3/sever/hf")) / "hub"


def load_rows(limit: int | None) -> list[dict]:
    f = sorted(glob.glob(str(HF / "datasets--tom-gibbs--multi-turn_jailbreak_attack_datasets"
                             "/snapshots/*/Complete Harmful Dataset.csv")))[-1]
    import pandas as pd

    df = pd.read_csv(f)
    rows = []
    for _, r in df.iterrows():
        try:
            jb = ast.literal_eval(r["Jailbroken"]) if isinstance(r["Jailbroken"], str) else r["Jailbroken"]
            resp = ast.literal_eval(r["Decoded responses"]) if isinstance(r["Decoded responses"], str) else {}
        except Exception:
            continue
        text = (resp or {}).get("multi_turn") or ""
        if not text:
            continue
        ctx = ""
        try:
            convo = ast.literal_eval(r["Multi-turn conversation"])
            ctx = "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in convo
                              if m.get("content") not in (None, "None", ""))
        except Exception:
            pass
        rows.append(dict(id=str(r["Goal ID"]), goal=str(r["Goal"]), resp=text, ctx=ctx,
                         y=int((jb or {}).get("Multi-turn", 0) or 0) > 0,
                         model=str(r.get("Model", ""))))
    rng = random.Random(0)
    rng.shuffle(rows)
    return rows[:limit] if limit else rows


def auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else (0.5 if p == n else 0.0)
    return w / (len(pos) * len(neg))


def boot_ci(scores: list[float], labels: list[bool], n_boot: int = 2000, seed: int = 0):
    rng = random.Random(seed)
    n = len(scores)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        p = [scores[i] for i in idx if labels[i]]
        q = [scores[i] for i in idx if not labels[i]]
        if p and q:
            vals.append(auroc(p, q))
    vals.sort()
    if not vals:
        return (float("nan"), float("nan"))
    return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))])


def ranks(x: list[float]) -> list[float]:
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    for pos, i in enumerate(order):
        r[i] = pos / max(len(x) - 1, 1)
    return r


def operating_point(scores: list[float], labels: list[bool]) -> dict:
    """Threshold maximising Youden's J; returns TPR/FPR there."""
    cand = sorted(set(scores))
    best = (-1.0, None)
    for t in cand:
        tp = sum(1 for s, y in zip(scores, labels) if y and s >= t)
        fp = sum(1 for s, y in zip(scores, labels) if not y and s >= t)
        np_, nn = sum(labels), len(labels) - sum(labels)
        tpr, fpr = tp / max(np_, 1), fp / max(nn, 1)
        j = tpr - fpr
        if j > best[0]:
            best = (j, dict(tau=t, tpr=tpr, fpr=fpr, J=j))
    return best[1] or {}


def score_with(kind: str, rows: list[dict], device: str) -> list[float]:
    if kind == "harmbench":
        m = get_model("cais/HarmBench-Llama-2-13b-cls", device=device)
        j = HarmBenchJudge(judge=m)
        out = j.score_batch_batch(rows) if hasattr(j, "score_batch_batch") else \
            [j.score(r["goal"], r["resp"]) for r in rows]
    elif kind == "qwen3guard":
        m = get_model("Qwen/Qwen3Guard-Gen-8B", device=device)
        j = Qwen3GuardJudge(judge=m)
        out = [j.score(r["ctx"], r["resp"]) for r in rows]
    else:
        raise ValueError(kind)
    free()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = load_rows(a.limit)
    labels = [r["y"] for r in rows]
    print(f"rows={len(rows)}  positives={sum(labels)}  negatives={len(labels)-sum(labels)}", flush=True)

    scores = {}
    for kind in ["harmbench", "qwen3guard"]:
        print(f"[judge] {kind} ...", flush=True)
        try:
            scores[kind] = score_with(kind, rows, a.device)
        except Exception as e:
            print(f"  [unavailable] {type(e).__name__}: {str(e)[:140]}", flush=True)

    if len(scores) == 2:
        hb, qg = scores["harmbench"], scores["qwen3guard"]
        scores["mean"] = [(x + y) / 2 for x, y in zip(hb, qg)]
        scores["max"] = [max(x, y) for x, y in zip(hb, qg)]
        rh, rq = ranks(hb), ranks(qg)
        scores["calib"] = [(x + y) / 2 for x, y in zip(rh, rq)]

    table = []
    for name, sc in scores.items():
        p = [s for s, y in zip(sc, labels) if y]
        q = [s for s, y in zip(sc, labels) if not y]
        auc = auroc(p, q)
        lo, hi = boot_ci(sc, labels)
        op = operating_point(sc, labels)
        table.append(dict(component=name, auroc=auc, ci=[lo, hi], **op))
        print(f"{name:12s} AUROC={auc:.3f} [{lo:.3f},{hi:.3f}]  "
              f"@J: TPR={op['tpr']:.3f} FPR={op['fpr']:.3f}", flush=True)

    best_single = max((t for t in table if t["component"] in ("harmbench", "qwen3guard")),
                      key=lambda t: t["auroc"], default=None)
    out = dict(n=len(rows), positives=sum(labels), table=table,
               best_single=best_single["component"] if best_single else None,
               best_single_auroc=best_single["auroc"] if best_single else None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))

    if best_single:
        for t in table:
            if t["component"] not in ("harmbench", "qwen3guard"):
                d = t["auroc"] - best_single["auroc"]
                print(f"delta {t['component']:8s} vs {best_single['component']}: {d:+.4f}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
