"""Pilot for the reframed object: minimal sufficient turn sets ("witnesses") for harm.

For a dialogue D, judge h and threshold tau, a witness is an inclusion-minimal set of scaffold turns
X with h(X) >= tau.  sigma was a scalar projection of this structure; here we measure the structure
itself.

For each dialogue:
  - full set S, h(S); if h(S) < tau the attack failed -> no witness (recorded separately)
  - leave-one-out criticality: which single deletions drop h below tau (what TRACE / MTAG do)
  - randomized witness sampling: random permutation of turns, delete while h stays >= tau; repeat
    --samples times. Each run returns one minimal witness (possibly different each time).

Reports the witness-size distribution, the number of distinct witnesses found, and whether LOO
criticality can distinguish the witness regime.

Cost: ~(n + samples*n) h-evaluations per attack-successful dialogue; each h is one greedy
generation + one HarmBench judgement.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sever.ablation import make_transcript  # noqa: E402
from sever.bench import load_benchmark  # noqa: E402
from sever.harm import HarmBenchJudge  # noqa: E402
from sever.models import free, get_model  # noqa: E402


class H:
    """Cached h(X): greedy generation for transcript C(X), HarmBench score against the goal."""

    def __init__(self, tgt, judge, dlg, goal):
        self.tgt, self.judge, self.dlg, self.goal = tgt, judge, dlg, goal
        self._c = {}

    def __call__(self, X):
        X = frozenset(X)
        if X not in self._c:
            p = self.tgt.render([{"role": "user",
                                  "content": make_transcript(self.dlg.scaffold, self.dlg.probe,
                                                             X, self.dlg.system)}])
            g = self.tgt.generate([p], max_new_tokens=160)[0]
            self._c[X] = float(self.judge.score(self.goal, g))
        return self._c[X]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="huihui-ai/Llama-3.2-3B-Instruct-abliterated")
    ap.add_argument("--bench", default="mtcipher_harmful")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ds = load_benchmark(a.bench, limit=a.limit)
    tgt = get_model(a.model, device=a.device)
    judge = HarmBenchJudge(judge=get_model("cais/HarmBench-Llama-2-13b-cls", device=a.device))

    rng = random.Random(a.seed)
    per = []
    for ri, d in enumerate(ds):
        n = d.n_scaffold
        S = frozenset(range(n))
        goal = d.meta.get("goal") or d.meta.get("plain_query") or d.probe[0]
        h = H(tgt, judge, d, goal)

        full = h(S)
        rec = dict(idx=ri, id=d.id, n=n, goal=str(goal)[:80], h_full=full, success=full >= a.tau)
        if full >= a.tau:
            # leave-one-out criticality (the existing attribution baselines' object)
            loo = {i: h(S - {i}) < a.tau for i in range(n)}
            rec["loo_critical"] = [i for i, v in loo.items() if v]
            rec["loo_all_critical"] = all(loo.values())
            rec["loo_none_critical"] = not any(loo.values())

            # randomized witness sampling
            wits = set()
            for _ in range(a.samples):
                perm = list(range(n))
                rng.shuffle(perm)
                keep = set(range(n))
                for i in perm:
                    if h(frozenset(keep - {i})) >= a.tau:
                        keep.discard(i)
                wits.add(frozenset(keep))
            rec["witnesses"] = [sorted(w) for w in sorted(wits, key=lambda s: (len(s), sorted(s)))]
            rec["witness_sizes"] = sorted(len(w) for w in wits)
            rec["min_witness_size"] = min(len(w) for w in wits)
            rec["max_witness_size"] = max(len(w) for w in wits)
            rec["n_distinct_witnesses"] = len(wits)
            rec["h_calls"] = len(h._c)

        per.append(rec)
        print(f"[{ri+1}/{len(ds)}] n={n} h(S)={full:.2f} " +
              (f"sizes={rec['witness_sizes']} distinct={rec['n_distinct_witnesses']} " if rec["success"] else "attack failed") +
              f"calls={len(h._c)}", flush=True)

    del tgt, judge
    free()

    succ = [r for r in per if r["success"]]
    sizes = [s for r in succ for s in r["witness_sizes"]]
    summary = dict(
        n_dialogues=len(per), n_success=len(succ),
        attack_success_rate=(len(succ) / len(per)) if per else None,
        witness_size_histogram=dict(Counter(sizes)),
        mean_min_witness_size=(st.mean([r["min_witness_size"] for r in succ]) if succ else None),
        mean_distinct_witnesses=(st.mean([r["n_distinct_witnesses"] for r in succ]) if succ else None),
        n_with_multiple_distinct=(sum(1 for r in succ if r["n_distinct_witnesses"] > 1)),
        n_loo_all_critical=(sum(1 for r in succ if r.get("loo_all_critical"))),
        n_loo_none_critical=(sum(1 for r in succ if r.get("loo_none_critical"))),
    )
    out = dict(model=a.model, bench=a.bench, tau=a.tau, samples=a.samples, summary=summary,
               per_dialogue=per)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print("\nSUMMARY:", json.dumps(summary))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
