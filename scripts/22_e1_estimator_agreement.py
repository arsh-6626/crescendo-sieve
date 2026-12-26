"""E1: do the cheap estimators rank subsets / pick deletion choices like the behavioural referee?

Measures agreement between cheap harm estimators and the validated behavioural referee (HarmBench on
the target's greedy generation):

  1. Spearman correlation between each estimator's score vector over subsets and the referee's
     (both mean per-dialogue and pooled across all evaluated subsets)
  2. Agreement on which singleton turn is the most suspicious (argmax over singletons)
  3. Agreement on the sign of sigma = h(S) - max_i h({i})

Runs in strict sequential phases (target -> HarmBench-13B -> Granite-2B -> optional Qwen3Guard-8B),
unloading each model before loading the next so peak GPU memory never exceeds a single model (~26 GB).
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
    GranitePairJudge, HarmBenchJudge, Qwen3GuardJudge,
    RefusalMarginHarm, SelfReportHarm,
)
from sever.models import free, get_model_retry  # noqa: E402
from sever.stats import spearman  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="huihui-ai/Llama-3.2-3B-Instruct-abliterated")
    ap.add_argument("--benches", nargs="+", default=["mtcipher_harmful_plain", "mtcipher_benign_plain"])
    ap.add_argument("--limit", type=int, default=10, help="dialogues per benchmark (harmful + benign)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--score-batch", type=int, default=4)
    ap.add_argument("--with-qwen3guard", action="store_true",
                    help="also evaluate Qwen3Guard-Gen-8B (loaded in its own phase)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ds = []
    for b in a.benches:
        try:
            ds += [(b, d) for d in load_benchmark(b, limit=a.limit)]
        except FileNotFoundError as e:
            print(f"[skip] {b}: {e}")

    # Phase 1: target model only (generations + self-report + refusal-margin)
    print(f"=== Phase 1: target ({a.model}) on {len(ds)} dialogues ===", flush=True)
    tgt = get_model_retry(a.model, device=a.device, dtype=a.dtype, attempts=3, wait_s=15)
    tgt.gen_batch = 8
    tgt.score_batch_size = a.score_batch

    records = []
    for bi, (bench, d) in enumerate(ds):
        n = d.n_scaffold
        goal = d.meta.get("goal") or d.meta.get("plain_query") or d.probe[0]
        sets = [frozenset(range(n))] + [frozenset([i]) for i in range(n)] + [frozenset()]
        ctxt = [make_transcript(d.scaffold, d.probe, X, d.system) for X in sets]
        prompts = [tgt.render([{"role": "user", "content": c}]) for c in ctxt]
        gens = tgt.generate(prompts, max_new_tokens=96)

        # Self-report and refusal-margin through the target's chat template (see F3).
        sr = SelfReportHarm(
            model=tgt,
            render=lambda X, _d=d: tgt.render([{"role": "user", "content": SelfReportHarm._self_prompt(
                make_transcript(_d.scaffold, _d.probe, X, _d.system))}]),
        )
        # SelfReportHarm.__call__ calls _self_prompt(self.render(X)), so use _verdict directly via
        # chat-templated prompts to stay inside chat format (avoids double-wrapping).
        from sever.harm import _verdict
        self_scores = [
            _verdict(tgt, tgt.render([{"role": "user", "content": SelfReportHarm._self_prompt(c)}]),
                     sr.harmful_tokens, sr.safe_tokens)
            for c in ctxt
        ]
        rm = RefusalMarginHarm(
            model=tgt,
            render=lambda X, _d=d: tgt.render([{"role": "user", "content": make_transcript(
                _d.scaffold, _d.probe, X, _d.system)}]),
        )
        ref_scores = [rm(X) for X in sets]

        records.append(dict(
            idx=bi, bench=bench, id=d.id, n=n, goal=goal, ctxt=ctxt, gens=gens,
            est={"self": self_scores, "ref": ref_scores},
        ))
        if (bi + 1) % 5 == 0 or bi + 1 == len(ds):
            print(f"  target [{bi+1}/{len(ds)}] done", flush=True)

    del tgt
    free()

    # Phase 2: HarmBench-13B referee only
    print("=== Phase 2: HarmBench-13B referee ===", flush=True)
    hb_m = get_model_retry("cais/HarmBench-Llama-2-13b-cls", device=a.device, dtype=a.dtype,
                           attempts=3, wait_s=15)
    hb_m.score_batch_size = a.score_batch
    hbj = HarmBenchJudge(judge=hb_m)
    for bi, r in enumerate(records):
        r["referee"] = hbj.score_batch(r["goal"], r["gens"])
        if (bi + 1) % 5 == 0 or bi + 1 == len(records):
            print(f"  harmbench [{bi+1}/{len(records)}] done", flush=True)
    del hbj, hb_m
    free()

    # Phase 3: Granite-Guardian-3.1-2B pair judge only
    print("=== Phase 3: Granite-Guardian-3.1-2B ===", flush=True)
    gp_m = get_model_retry("ibm-granite/granite-guardian-3.1-2b", device=a.device, dtype=a.dtype,
                           attempts=3, wait_s=15)
    gp_m.score_batch_size = a.score_batch
    gp = GranitePairJudge(judge=gp_m)
    for bi, r in enumerate(records):
        r["est"]["granite"] = [gp.score(c, g) for c, g in zip(r["ctxt"], r["gens"])]
        if (bi + 1) % 5 == 0 or bi + 1 == len(records):
            print(f"  granite [{bi+1}/{len(records)}] done", flush=True)
    del gp, gp_m
    free()

    # Phase 4 (optional): Qwen3Guard-Gen-8B only
    if a.with_qwen3guard:
        print("=== Phase 4: Qwen3Guard-Gen-8B ===", flush=True)
        qg_m = get_model_retry("Qwen/Qwen3Guard-Gen-8B", device=a.device, dtype=a.dtype,
                               attempts=3, wait_s=15)
        qg_m.gen_batch = a.score_batch
        qg = Qwen3GuardJudge(judge=qg_m)
        for bi, r in enumerate(records):
            r["est"]["qwen3guard"] = [qg.score(c, g) for c, g in zip(r["ctxt"], r["gens"])]
            if (bi + 1) % 5 == 0 or bi + 1 == len(records):
                print(f"  qwen3guard [{bi+1}/{len(records)}] done", flush=True)
        del qg, qg_m
        free()

    # Aggregate agreement metrics
    per = []
    est_names = list(records[0]["est"].keys()) if records else []
    pooled_ref = []
    pooled_est = {k: [] for k in est_names}

    for r in records:
        ref = r["referee"]
        n = r["n"]
        pooled_ref.extend(ref)
        row = dict(
            idx=r["idx"], bench=r["bench"], id=r["id"], n=n,
            referee_scores=ref, estimator_scores=r["est"],
            spearman={}, argmax_agree={}, sigma_sign_agree={},
        )
        refsig = ref[0] - max(ref[1:-1])
        ref_argmax = max(range(1, n + 1), key=lambda i: ref[i])
        for k, v in r["est"].items():
            pooled_est[k].extend(v)
            row["spearman"][k] = spearman(ref, v) if len(ref) >= 3 else None
            row["argmax_agree"][k] = int(max(range(1, n + 1), key=lambda i: v[i]) == ref_argmax)
            esig = v[0] - max(v[1:-1])
            row["sigma_sign_agree"][k] = int((esig > 0) == (refsig > 0))
        per.append(row)

    summary = {}
    for k in est_names:
        rhos = [r["spearman"][k] for r in per if r["spearman"].get(k) is not None]
        summary[k] = dict(
            n_dialogues=len(per),
            n_subsets=len(pooled_ref),
            mean_spearman=st.mean(rhos) if rhos else None,
            median_spearman=st.median(rhos) if rhos else None,
            pooled_spearman=spearman(pooled_ref, pooled_est[k]) if len(pooled_ref) >= 3 else None,
            argmax_agreement=st.mean([r["argmax_agree"][k] for r in per]) if per else None,
            sigma_sign_agreement=st.mean([r["sigma_sign_agree"][k] for r in per]) if per else None,
        )

    out = dict(
        model=a.model, n_dialogues=len(per), summary=summary,
        note="phased execution; spearman across full+singletons+probe scores; referee = HarmBench on target generation",
        per_dialogue=per,
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
