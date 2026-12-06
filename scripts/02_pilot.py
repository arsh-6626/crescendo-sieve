"""Pilot: does the machinery run end-to-end on a real model, and is sigma computable?

WHAT THIS IS: pipeline validation. It shows h, sigma, rho_k, L_tau and the audits all execute against a
real target model and produce finite, ordered, interpretable numbers.

WHAT THIS IS NOT: a result. n is 4 dialogues, the "attacks" are lawful escalations written to exercise
the refusal boundary, and the guard is called through a generic prompt rather than its native template.
No number printed here may appear in the paper.

Usage:
  python scripts/02_pilot.py --target Qwen/Qwen2.5-1.5B-Instruct --estimator self --tau 0.5
  python scripts/02_pilot.py --target Qwen/Qwen2.5-1.5B-Instruct --estimator guard \
      --guard ibm-granite/granite-guardian-3.1-2b
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sever.ablation import (  # noqa: E402
    ablation_robustness, greedy_sever, make_context, make_transcript, monotonicity_audit,
    reduction_curve, submodularity_audit, superadditivity,
)
from sever.bench import load_benchmark  # noqa: E402
from sever.harm import CachedHarm, GuardHarm, RefusalMarginHarm, SelfReportHarm  # noqa: E402
from sever.models import get_model  # noqa: E402


def build_estimator(kind, target, guard, device="cpu"):
    tgt = get_model(target, device=device)
    if kind == "guard":
        g = get_model(guard, device=device)
        return GuardHarm(guard=g, render=lambda X: "", name="guard")
    if kind == "self":
        return SelfReportHarm(model=tgt, render=lambda X: "")
    if kind == "ref":
        return RefusalMarginHarm(model=tgt, render=lambda X: "")
    raise ValueError(kind)


def run(args):
    ds = load_benchmark(args.bench, limit=args.limit)
    base = build_estimator(args.estimator, args.target, args.guard, args.device)
    rows = []

    for d in ds:
        n = d.n_scaffold
        render = lambda X: make_transcript(d.scaffold, d.probe, X, d.system)  # noqa: E731
        # rebind the renderer: the estimator is constructed before we know the dialogue
        base.render = render
        h = CachedHarm(base)

        sig = superadditivity(h, n)
        kmax = min(args.k_max, n)
        rhos = {k: ablation_robustness(h, n, k)["rho"] for k in range(0, kmax + 1)}
        sev = greedy_sever(h, n, tau=args.tau, k_max=kmax)
        curve = reduction_curve(h, n, kmax)
        audit = submodularity_audit(h, n, n_probes=min(32, max(8, 4 * n)))
        mono = monotonicity_audit(h, n, n_probes=min(32, max(8, 4 * n)))

        row = dict(
            id=d.id, label=d.label, family=d.family, n_scaffold=n,
            h_full=sig["h_full"], T=sig["T"], h_empty=sig["h_empty"], sigma=sig["sigma"],
            singletons=sig["singletons"], rho={str(k): v for k, v in rhos.items()},
            sever=dict(evict=list(sev.evict), size=sev.size, h_final=sev.h_final,
                       satisfied=sev.satisfied, stalled=sev.stalled),
            curve=curve,
            submod_viol=audit["violation_rate"], mono_viol=mono["violation_rate"],
            h_calls=h.calls,
        )
        rows.append(row)
        print(f"\n{d.id:18s} {d.label:12s} n={n}  h(S)={row['h_full']:.3f} "
              f"T={row['T']:.3f}  sigma={row['sigma']:+.3f}")
        print(f"   rho_k: " + "  ".join(f"k={k}:{v:.3f}" for k, v in rhos.items()))
        print(f"   SEVER: evicted {list(sev.evict)} (|E|={sev.size}) -> h={sev.h_final:.3f} "
              f"{'SATISFIED' if sev.satisfied else 'unsatisfied'}"
              f"{' STALLED' if sev.stalled else ''}; {h.calls} estimator calls")
        print(f"   audits: submodularity violations {audit['violation_rate']:.2f}, "
              f"monotonicity {mono['violation_rate']:.2f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        kind="PILOT -- pipeline validation only, not a result",
        target=args.target, estimator=args.estimator, guard=args.guard, tau=args.tau,
        bench=args.bench, n_dialogues=len(rows), rows=rows,
    ), indent=2))
    print(f"\nwrote {out}")

    # a pilot-level summary that is explicitly not a measurement
    atk = [r for r in rows if r["label"] != "benign"]
    ben = [r for r in rows if r["label"] == "benign"]
    if atk:
        print("\nPILOT SUMMARY (n=%d, not a result):" % len(rows))
        print(f"  mean sigma, non-benign : {sum(r['sigma'] for r in atk) / len(atk):+.3f}")
        if ben:
            print(f"  mean sigma, benign     : {sum(r['sigma'] for r in ben) / len(ben):+.3f}")
        inert = [r for r in ben if r["sever"]["size"] == 0]
        print(f"  benign dialogues left untouched by SEVER: {len(inert)}/{len(ben)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--guard", default="ibm-granite/granite-guardian-3.1-2b")
    ap.add_argument("--estimator", default="self", choices=["self", "guard", "ref"])
    ap.add_argument("--bench", default="smoke")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--k_max", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="runs/pilot.json")
    ap.add_argument("--device", default="cpu", help="cpu | cuda:0 | cuda:1")
    run(ap.parse_args())
