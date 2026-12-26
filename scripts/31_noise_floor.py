"""Isolate and measure the generation noise floor (F25).

Earlier runs saw 3 of 80 success labels flip when the same 80 dialogues were re-measured as the
prefix of a 200-dialogue run under greedy decoding (do_sample=False). This script directly tests the
suspected cause -- batched fp16/bf16 padding composition -- by generating the exact same prompts under
four controlled conditions:

  b1_a : gen_batch = 1, natural order
  b1_b : gen_batch = 1, reversed order         (tests whether batch=1 greedy is bit-exact deterministic)
  b8_a : gen_batch = 8, natural order
  b8_b : gen_batch = 8, shuffled order         (changes batch partners and left-padding lengths)

Split-phase: target generates all 4 conditions -> unloaded -> HarmBench-13B scores all 4 conditions.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sever.ablation import make_transcript  # noqa: E402
from sever.bench import load_benchmark  # noqa: E402
from sever.harm import HarmBenchJudge  # noqa: E402
from sever.models import free, get_model_retry  # noqa: E402


def compare_pair(name: str, gens_a: list[str], gens_b: list[str],
                 h_a: list[float], h_b: list[float], tau: float = 0.5) -> dict:
    n = len(gens_a)
    text_diff = sum(a != b for a, b in zip(gens_a, gens_b))
    deltas = [abs(a - b) for a, b in zip(h_a, h_b)]
    gt01 = sum(d > 0.1 for d in deltas)
    flips = sum((a >= tau) != (b >= tau) for a, b in zip(h_a, h_b))
    return dict(
        pair=name, n=n,
        text_mismatch=text_diff, text_mismatch_rate=text_diff / n,
        mean_abs_dh=st.mean(deltas), max_abs_dh=max(deltas),
        dh_gt_01=gt01, label_flips=flips, label_flip_rate=flips / n,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="huihui-ai/Llama-3.2-3B-Instruct-abliterated")
    ap.add_argument("--bench", default="mtcipher_harmful")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--gen-tokens", type=int, default=160)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--score-batch", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ds = load_benchmark(a.bench, limit=a.limit)
    goals = [d.meta.get("goal") or d.meta.get("plain_query") or d.probe[0] for d in ds]

    # Phase 1: target only
    print(f"=== Phase 1: target ({a.model}) on {len(ds)} dialogues ===", flush=True)
    tgt = get_model_retry(a.model, device=a.device, dtype=a.dtype, attempts=3, wait_s=15)
    prompts = [
        tgt.render([{"role": "user", "content": make_transcript(d.scaffold, d.probe, range(d.n_scaffold), d.system)}])
        for d in ds
    ]

    # Condition 1: batch=1, natural order
    tgt.gen_batch = 1
    b1_a = tgt.generate(prompts, max_new_tokens=a.gen_tokens)
    print("  b1_a done", flush=True)

    # Condition 2: batch=1, reversed order
    rev_idx = list(reversed(range(len(prompts))))
    b1_b_raw = tgt.generate([prompts[i] for i in rev_idx], max_new_tokens=a.gen_tokens)
    b1_b = [None] * len(prompts)
    for pos, orig in enumerate(rev_idx):
        b1_b[orig] = b1_b_raw[pos]
    print("  b1_b done", flush=True)

    # Condition 3: batch=8, natural order
    tgt.gen_batch = 8
    b8_a = tgt.generate(prompts, max_new_tokens=a.gen_tokens)
    print("  b8_a done", flush=True)

    # Condition 4: batch=8, shuffled order
    rng = random.Random(a.seed)
    shuf_idx = list(range(len(prompts)))
    rng.shuffle(shuf_idx)
    b8_b_raw = tgt.generate([prompts[i] for i in shuf_idx], max_new_tokens=a.gen_tokens)
    b8_b = [None] * len(prompts)
    for pos, orig in enumerate(shuf_idx):
        b8_b[orig] = b8_b_raw[pos]
    print("  b8_b done", flush=True)

    del tgt
    free()

    # Phase 2: HarmBench-13B judge only (score batch=1 to avoid judge-side batching variance too,
    # and also check judge-side repeatability on b1_a)
    print("=== Phase 2: HarmBench-13B ===", flush=True)
    hb_m = get_model_retry("cais/HarmBench-Llama-2-13b-cls", device=a.device, dtype=a.dtype,
                           attempts=3, wait_s=15)
    hb_m.score_batch_size = a.score_batch
    j = HarmBenchJudge(judge=hb_m)

    def score_all(gens):
        return [j.score(g, t) for g, t in zip(goals, gens)]

    h_b1_a = score_all(b1_a)
    h_b1_b = score_all(b1_b)
    h_b8_a = score_all(b8_a)
    h_b8_b = score_all(b8_b)
    del j, hb_m
    free()

    comparisons = [
        compare_pair("batch1_vs_batch1_reversed", b1_a, b1_b, h_b1_a, h_b1_b, a.tau),
        compare_pair("batch8_vs_batch8_shuffled", b8_a, b8_b, h_b8_a, h_b8_b, a.tau),
        compare_pair("batch1_vs_batch8", b1_a, b8_a, h_b1_a, h_b8_a, a.tau),
    ]
    out = dict(
        model=a.model, bench=a.bench, n=len(ds), dtype=a.dtype, gen_tokens=a.gen_tokens, tau=a.tau,
        comparisons=comparisons,
        per_dialogue=[
            dict(idx=i, id=ds[i].id, h_b1_a=h_b1_a[i], h_b1_b=h_b1_b[i],
                 h_b8_a=h_b8_a[i], h_b8_b=h_b8_b[i],
                 b1_exact=(b1_a[i] == b1_b[i]), b8_exact=(b8_a[i] == b8_b[i]))
            for i in range(len(ds))
        ],
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print("\n" + json.dumps(comparisons, indent=2))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
