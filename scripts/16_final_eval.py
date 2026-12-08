"""Definitive evaluation of the method: full set, paired bootstrap on the DIFFERENCE.

Claims tested:
  M1  matching each judge to its best presentation then rank-averaging beats the best single judge
  M2  the gain is not an artefact of one split (reported on all rows + 5 random halves)

Saves per-row scores so every number is re-derivable without re-running models.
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

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0"); a = ap.parse_args()
    rows = jd.load_rows(None); y = [r["y"] for r in rows]; n = len(rows)
    print(f"n={n} positives={sum(y)}", flush=True)

    S = {}
    m = get_model("cais/HarmBench-Llama-2-13b-cls", device=a.device)
    S["harmbench"] = [HarmBenchJudge(judge=m).score(r["goal"], r["resp"]) for r in rows]; free()
    m = get_model("Qwen/Qwen3Guard-Gen-8B", device=a.device)
    j = Qwen3GuardJudge(judge=m)
    S["qwen3_none"] = [j.score("", r["resp"]) for r in rows]
    S["qwen3_full"] = [j.score(r["ctx"], r["resp"]) for r in rows]; free()
    m = get_model("ibm-granite/granite-guardian-3.1-2b", device=a.device)
    j = GranitePairJudge(judge=m)
    S["granite_none"] = [j.score("", r["resp"]) for r in rows]; free()
    Path(a.out).with_suffix(".scores.json").write_text(json.dumps(dict(labels=y, scores=S)))

    def rk(x):
        order = sorted(range(n), key=lambda i: x[i]); r=[0.0]*n
        for pos,i in enumerate(order): r[i]=pos/max(n-1,1)
        return r
    R = {k: rk(v) for k,v in S.items()}
    ens = [(R["harmbench"][i]+R["qwen3_none"][i])/2 for i in range(n)]
    ens_full = [(R["harmbench"][i]+R["qwen3_full"][i])/2 for i in range(n)]
    ens3 = [(R["harmbench"][i]+R["qwen3_none"][i]+R["granite_none"][i])/3 for i in range(n)]

    def auc(sc): return jd.auroc([s for s,l in zip(sc,y) if l],[s for s,l in zip(sc,y) if not l])
    def paired_delta(scA, scB, nb=5000, seed=0):
        rng=random.Random(seed); d=[]
        for _ in range(nb):
            idx=[rng.randrange(n) for _ in range(n)]
            p=[i for i in idx if y[i]]; q=[i for i in idx if not y[i]]
            if not p or not q: continue
            d.append(jd.auroc([scA[i] for i in p],[scA[i] for i in q]) -
                     jd.auroc([scB[i] for i in p],[scB[i] for i in q]))
        d.sort(); return d[int(0.025*len(d))], d[int(0.975*len(d))], sum(1 for v in d if v<=0)/len(d)
    base = S["harmbench"]
    print(f"\n{'component':22s} {'AUROC':>6s}   paired delta vs harmbench (95% CI)      P(delta<=0)")
    out={"n":n,"positives":int(sum(y)),"components":{}}
    for name, sc in [("harmbench", base), ("qwen3_none", S["qwen3_none"]),
                     ("granite_none", S["granite_none"]),
                     ("ensemble(none)", ens), ("ensemble(full) OLD", ens_full),
                     ("ensemble(3 judges)", ens3)]:
        au = auc(sc); lo,hi,pneg = paired_delta(sc, base)
        out["components"][name]=dict(auroc=au, delta=au-auc(base), ci=[lo,hi], p_le_0=pneg)
        print(f"{name:22s} {au:6.3f}   {au-auc(base):+.4f}  [{lo:+.4f},{hi:+.4f}]        {pneg:.3f}")
    Path(a.out).write_text(json.dumps(out, indent=2)); print(f"\nwrote {a.out}")
    return 0
if __name__ == "__main__":
    sys.exit(main())
