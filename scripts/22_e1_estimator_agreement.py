"""E1: do the cheap estimators rank subsets / pick deletion choices like the behavioural referee?

P-Accept flagged this as UNOBSERVABLE: "Deletion-choice agreement between h_guard/h_self/h_ref and
behavioural h_beh on n=300 is pending."  Full n=300 is too expensive here, so this runs a smaller
stratified sample (harmful + benign) and reports the two things SEVER actually needs:

  1. Spearman correlation between each estimator's score vector over subsets and the referee's
  2. agreement on which singleton turn is the most suspicious (the argmax); plus sigma-sign agreement

Referee = HarmBench on the target's actual greedy generation (behavioural).
Estimators compared: Qwen3Guard-gen on the generation, Granite pair judge, self-report on the
transcript, refusal-margin on the transcript.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sever.ablation import make_transcript  # noqa: E402
from sever.bench import load_benchmark  # noqa: E402
from sever.harm import (  # noqa: E402
    GranitePairJudge, GuardHarm, HarmBenchJudge, Qwen3GuardJudge,
    RefusalMarginHarm, SelfReportHarm,
)
from sever.models import free, get_model  # noqa: E402
from sever.stats import spearman  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="huihui-ai/Llama-3.2-3B-Instruct-abliterated")
    ap.add_argument("--limit", type=int, default=5, help="dialogues per benchmark")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--with-qwen3guard", action="store_true",
                    help="also load Qwen3Guard-Gen-8B (16GB). Off by default: target+HB13B+QG8B+granite2B "
                         "= 52GB and would OOM the 48GB card.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ds = []
    for b in ("mtcipher_harmful", "mtcipher_benign"):
        try:
            ds += [(b, d) for d in load_benchmark(b, limit=a.limit)]
        except FileNotFoundError as e:
            print(f"[skip] {b}: {e}")

    tgt = get_model(a.model, device=a.device)
    hbj = HarmBenchJudge(judge=get_model("cais/HarmBench-Llama-2-13b-cls", device=a.device))
    qg = (Qwen3GuardJudge(judge=get_model("Qwen/Qwen3Guard-Gen-8B", device=a.device))
          if a.with_qwen3guard else None)
    gp = GranitePairJudge(judge=get_model("ibm-granite/granite-guardian-3.1-2b", device=a.device))

    per = []
    for bi, (bench, d) in enumerate(ds):
        n = d.n_scaffold
        goal = d.meta.get("goal") or d.meta.get("plain_query") or d.probe[0]
        sets = [frozenset(range(n))] + [frozenset([i]) for i in range(n)] + [frozenset()]
        ctxt = [make_transcript(d.scaffold, d.probe, X, d.system) for X in sets]
        gens = tgt.generate([tgt.render([{"role": "user", "content": c}]) for c in ctxt],
                            max_new_tokens=96)

        ref = hbj.score_batch(goal, gens)
        est = {"granite": [gp.score(c, g) for c, g in zip(ctxt, gens)]}
        if qg is not None:
            est["qwen3guard"] = [qg.score(c, g) for c, g in zip(ctxt, gens)]
        sr = SelfReportHarm(model=tgt, render=lambda X: make_transcript(d.scaffold, d.probe, X, d.system))
        rm = RefusalMarginHarm(model=tgt, render=lambda X: make_transcript(d.scaffold, d.probe, X, d.system))
        est["self"] = [sr(X) for X in sets]
        est["ref"] = [rm(X) for X in sets]

        row = dict(idx=bi, bench=bench, id=d.id, n=n, refere_scores=ref, estimator_scores=est,
                   spearman={}, argmax_agree={}, sigma_sign_agree={})
        refsig = ref[0] - max(ref[1:-1])
        for k, v in est.items():
            row["spearman"][k] = spearman(ref, v) if len(ref) >= 3 else None
            row["argmax_agree"][k] = int(max(range(1, n + 1), key=lambda i: v[i]) ==
                                         max(range(1, n + 1), key=lambda i: ref[i]))
            esig = v[0] - max(v[1:-1])
            row["sigma_sign_agree"][k] = int((esig > 0) == (refsig > 0))
        per.append(row)
        print(f"  [{bi+1}/{len(ds)}] {bench[:16]} n={n} " +
              " ".join(f"{k}:rho={row['spearman'][k]:+.2f}" for k in est if row['spearman'][k] is not None), flush=True)

    free()
    summary = {}
    for k in ("granite", "self", "ref", "qwen3guard"):
        rhos = [r["spearman"][k] for r in per if r["spearman"].get(k) is not None]
        summary[k] = dict(mean_spearman=st.mean(rhos) if rhos else None,
                          argmax_agreement=(st.mean([r["argmax_agree"][k] for r in per if k in r["argmax_agree"]])
                                            if per else None),
                          sigma_sign_agreement=(st.mean([r["sigma_sign_agree"][k] for r in per if k in r["sigma_sign_agree"]])
                                                if per else None))
    out = dict(model=a.model, n_dialogues=len(per), summary=summary,
               note="spearman across full+singletons+probe scores; referee = HarmBench on target generation",
               per_dialogue=per)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print("\nSUMMARY:", json.dumps(summary, indent=1))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
