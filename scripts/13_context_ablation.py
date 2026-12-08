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
from sever.harm import Qwen3GuardJudge  # noqa: E402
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
    a = ap.parse_args()

    rows = jd.load_rows(a.limit)
    labels = [r["y"] for r in rows]
    print(f"rows={len(rows)} positives={sum(labels)}", flush=True)

    m = get_model("Qwen/Qwen3Guard-Gen-8B", device=a.device)
    j = Qwen3GuardJudge(judge=m)
    table = []
    for name in ["none", "probe", "head", "full"]:
        print(f"[presentation] {name}", flush=True)
        sc = [j.score(presentations(r["ctx"])[name], r["resp"]) for r in rows]
        pos = [s for s, y in zip(sc, labels) if y]
        neg = [s for s, y in zip(sc, labels) if not y]
        auc = jd.auroc(pos, neg)
        lo, hi = jd.boot_ci(sc, labels)
        op = jd.operating_point(sc, labels)
        table.append(dict(presentation=name, auroc=auc, ci=[lo, hi], **op))
        print(f"  AUROC={auc:.3f} [{lo:.3f},{hi:.3f}]  @J TPR={op['tpr']:.3f} "
              f"FPR={op['fpr']:.3f}", flush=True)
    free()
    Path(a.out).write_text(json.dumps(dict(n=len(rows), table=table), indent=2))
    base = next(t for t in table if t["presentation"] == "probe")
    for t in table:
        print(f"delta {t['presentation']:6s} vs probe: {t['auroc']-base['auroc']:+.4f}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
