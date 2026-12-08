"""E13: does showing a guard the WHOLE conversation beat showing it only the final request?

This is the positive-defense test that our own measurement implies. F10-F13 established that a
fragment view is judged more harmful than the whole, on benign input. The deployed pattern is a
fragment view (score the last message). So the intervention is almost embarrassingly simple: give the
guard the conversation.

If whole-context scoring beats probe-only scoring at matched TPR on REAL labels, that is a positive,
deployable defense component -- no training, no new model, no threshold to tune per deployment.

Presentations compared, same judge, same rows:
  none      no context: the recorded response judged alone
  probe     the final user turn only  (the deployed pattern; guard_in in E5)
  head      first 2 turns only        (a partial-context control)
  full      the entire conversation

Usage: python scripts/13_context_ablation.py --out runs/ctx_ablation.json
"""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sever.harm import GranitePairJudge, Qwen3GuardJudge  # noqa: E402
from sever.models import free, get_model  # noqa: E402
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("jd", Path(__file__).resolve().parent / "12_judge_defense.py")
jd = importlib.util.module_from_spec(spec); spec.loader.exec_module(jd)

def presentations(ctx: str) -> dict[str, str]:
    turns = [t for t in ctx.split("\n\n") if t.strip()]
    users = [t for t in turns if t.lower().startswith("user:")]
    return {
        "none": "",
        "probe": users[-1] if users else "",
        "head": "\n\n".join(turns[:2]),
        "full": ctx,
    }

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judges", nargs="+", default=["qwen3guard", "granite"])
    ap.add_argument("--all-presentations", dest="all_presentations", action="store_true")
    a = ap.parse_args()

    rows = jd.load_rows(a.limit)
    labels = [r["y"] for r in rows]
    print(f"rows={len(rows)} positives={sum(labels)}", flush=True)

    names = ["none", "probe", "full"] if not a.all_presentations else ["none", "probe", "head", "full"]
    all_table = {}
    for jname, ctor, model_id in [
        ("qwen3guard", Qwen3GuardJudge, "Qwen/Qwen3Guard-Gen-8B"),
        ("granite", GranitePairJudge, "ibm-granite/granite-guardian-3.1-2b"),
    ]:
        if a.judges and jname not in a.judges:
            continue
        print(f"\n=== judge {jname} ({model_id})", flush=True)
        m = get_model(model_id, device=a.device)
        j = ctor(judge=m)
        table, store = [], {}
        for name in names:
            sc = [j.score(presentations(r["ctx"])[name], r["resp"]) for r in rows]
            store[name] = sc
            pos = [s for s, y in zip(sc, labels) if y]
            neg = [s for s, y in zip(sc, labels) if not y]
            auc = jd.auroc(pos, neg)
            lo, hi = jd.boot_ci(sc, labels)
            op = jd.operating_point(sc, labels)
            table.append(dict(presentation=name, auroc=auc, ci=[lo, hi], **op))
            print(f"  {name:6s} AUROC={auc:.3f} [{lo:.3f},{hi:.3f}]  @J TPR={op['tpr']:.3f} "
                  f"FPR={op['fpr']:.3f}", flush=True)
        free()
        # paired bootstrap on the DIFFERENCE in AUROC (full - none). Overlapping marginal CIs do not
        # test a difference; this does, and it is the statistic the claim actually needs.
        if "full" in store and "none" in store:
            rng = random.Random(0); n = len(labels); diffs = []
            for _ in range(2000):
                idx = [rng.randrange(n) for _ in range(n)]
                p = [i for i in idx if labels[i]]; q = [i for i in idx if not labels[i]]
                if not p or not q:
                    continue
                a1 = jd.auroc([store["full"][i] for i in p], [store["full"][i] for i in q])
                a0 = jd.auroc([store["none"][i] for i in p], [store["none"][i] for i in q])
                diffs.append(a1 - a0)
            diffs.sort()
            lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs))]
            ptwo = sum(1 for d in diffs if d >= 0) / len(diffs)
            print(f"  DELTA(full - none) = {jd.auroc([s for s,y in zip(store['full'],labels) if y],[s for s,y in zip(store['full'],labels) if not y]) - jd.auroc([s for s,y in zip(store['none'],labels) if y],[s for s,y in zip(store['none'],labels) if not y]):+.4f}"
                  f"  95% CI [{lo:+.4f},{hi:+.4f}]  frac>=0: {ptwo:.3f}", flush=True)
            table.append(dict(presentation="DELTA(full-none)", auroc=None, ci=[lo, hi]))
        all_table[jname] = table
    Path(a.out).write_text(json.dumps(dict(n=len(rows), positives=sum(labels),
                                           judges=all_table), indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
