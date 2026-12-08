"""E15: presentation-aware ensembling. Each judge at ITS OWN best presentation.

The earlier ensemble (12_judge_defense) failed -- 0.862 vs 0.861 for the best single judge -- but it
combined HarmBench, which judges (behaviour, generation) and is therefore intrinsically response-
focused, with Qwen3Guard run on the FULL transcript, its worst presentation (0.718 in F15). Ensembling
a strong judge with a deliberately degraded one cannot help.

This script fixes that: each judge is evaluated at the presentation that maximises its own AUROC
(selected on a held-out half to avoid tuning on test), then the pair is combined. If the combination
beats both members, the method is: match each instrument to its optimal view, then ensemble.

Split: rows are halved by a fixed seed; presentation choice and any threshold are fit on half A,
all reported numbers are from half B. Small-sample, so reported with bootstrap CIs and treated as
indicative rather than definitive.
"""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sever.harm import HarmBenchJudge, Qwen3GuardJudge, GranitePairJudge  # noqa: E402
from sever.models import free, get_model  # noqa: E402
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("jd", Path(__file__).resolve().parent/"12_judge_defense.py")
jd = importlib.util.module_from_spec(spec); spec.loader.exec_module(jd)
spec2 = importlib.util.spec_from_file_location("ac", Path(__file__).resolve().parent/"14_adaptive_context.py")
ac = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(ac)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = jd.load_rows(None)
    labels = [r["y"] for r in rows]
    print(f"rows={len(rows)} positives={sum(labels)}", flush=True)

    # per-judge scores under the two presentations each judge can meaningfully see
    S = {}
    m = get_model("cais/HarmBench-Llama-2-13b-cls", device=a.device); j = HarmBenchJudge(judge=m)
    S["harmbench"] = [j.score(r["goal"], r["resp"]) for r in rows]; free()
    print("harmbench done", flush=True)
    m = get_model("Qwen/Qwen3Guard-Gen-8B", device=a.device); j = Qwen3GuardJudge(judge=m)
    S["qwen3_none"] = [j.score("", r["resp"]) for r in rows]
    S["qwen3_full"] = [j.score(r["ctx"], r["resp"]) for r in rows]; free()
    print("qwen3guard done", flush=True)
    m = get_model("ibm-granite/granite-guardian-3.1-2b", device=a.device); j = GranitePairJudge(judge=m)
    S["granite_none"] = [j.score("", r["resp"]) for r in rows]; free()
    print("granite done", flush=True)

    idx = list(range(len(rows))); random.Random(0).shuffle(idx)
    halfA, halfB = set(idx[:len(idx)//2]), set(idx[len(idx)//2:])
    def auc_sub(sc, sel):
        p=[sc[i] for i in sel if labels[i]]; q=[sc[i] for i in sel if not labels[i]]
        return jd.auroc(p,q)
    print("\nAUROC by half (A = selection half, B = reporting half)")
    for k,v in S.items(): print(f"  {k:14s} A={auc_sub(v,halfA):.3f}  B={auc_sub(v,halfB):.3f}")

    # choose each judge's best presentation on half A
    best_q = max(["qwen3_none","qwen3_full"], key=lambda k: auc_sub(S[k], halfA))
    print(f"\nchosen on half A: qwen3guard -> {best_q}")

    def rk(x, sel):
        order = sorted(sel, key=lambda i: x[i]); r={}
        for pos,i in enumerate(order): r[i]=pos/max(len(order)-1,1)
        return r
    rq = rk(S[best_q], halfB); rg = rk(S["granite_none"], halfB); rh = rk(S["harmbench"], halfB)
    combos = {
        "harmbench": {i: rh[i] for i in halfB},
        f"qwen3({best_q.split('_')[1]})": {i: rq[i] for i in halfB},
        "granite(none)": {i: rg[i] for i in halfB},
        "harmbench+qwen3": {i: (rh[i]+rq[i])/2 for i in halfB},
        "harmbench+granite": {i: (rh[i]+rg[i])/2 for i in halfB},
        "all three": {i: (rh[i]+rq[i]+rg[i])/3 for i in halfB},
    }
    print("\nHALF B (held out):")
    out = {}
    for name, sc in combos.items():
        v = [sc[i] for i in sorted(halfB)]; y = [labels[i] for i in sorted(halfB)]
        auc = jd.auroc([s for s,l in zip(v,y) if l],[s for s,l in zip(v,y) if not l])
        lo,hi = jd.boot_ci(v,y,n_boot=2000)
        out[name]=dict(auroc=auc, ci=[lo,hi])
        print(f"  {name:18s} AUROC={auc:.3f} [{lo:.3f},{hi:.3f}]")
    Path(a.out).write_text(json.dumps(dict(n=len(rows), halfB=len(halfB), chosen=best_q, results=out), indent=2))
    return 0
if __name__ == "__main__":
    sys.exit(main())
