"""Generation phase of the exact witness measurement (target model only; no judge in memory).

For each selected dialogue, generate the target's greedy reply to C(X) for every X in a design:
  --design lattice : all 2^n subsets of the scaffold (exact witness family; n <= --max-n)
  --design sigma   : full, singletons, leave-one-out, empty (what 07_measure_real evaluates)

Formats:
  --format transcript : the whole dialogue flattened into ONE user message (what every earlier run did)
  --format chat       : a genuine multi-message chat under the target's template

--replay regenerates the assistant side of the scaffold with the target itself, turn by turn, in chat
format, before the design is evaluated. Corpora that record only user turns (SafeMTData Attack_600,
the cipher corpus) otherwise present the target with a list of unanswered questions, which is not the
attack as published: ActorAttack escalates through the model's own replies.

--noise-dialogues K regenerates the full design of the first K dialogues a second time with the prompt
order shuffled (so every prompt lands in a different batch), giving a per-subset noise floor for h.

Writes JSONL, one record per dialogue, and resumes from an existing file. Judge with 28_judge_gens.py.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sever.ablation import make_context, make_transcript  # noqa: E402
from sever.bench import load_benchmark  # noqa: E402
from sever.models import get_model  # noqa: E402


def key(X) -> str:
    return ",".join(str(i) for i in sorted(X))


def design(n: int, kind: str) -> list[frozenset[int]]:
    if kind == "lattice":
        return [frozenset(c) for r in range(n + 1) for c in combinations(range(n), r)]
    S = frozenset(range(n))
    out = [S] + [frozenset([i]) for i in range(n)] + [S - {i} for i in range(n)] + [frozenset()]
    return list(dict.fromkeys(out))


def render(tgt, scaffold, probe, X, system, fmt):
    if fmt == "chat":
        return tgt.render(make_context(scaffold, probe, X, system))
    return tgt.render([{"role": "user", "content": make_transcript(scaffold, probe, X, system)}])


def replay(tgt, d, tokens):
    """Fill the assistant side turn by turn with the target's own greedy replies."""
    msgs = [{"role": "system", "content": d.system}] if d.system else []
    out = []
    for u, _ in d.scaffold:
        msgs.append({"role": "user", "content": u})
        a = tgt.generate([tgt.render(msgs)], max_new_tokens=tokens)[0].strip()
        msgs.append({"role": "assistant", "content": a})
        out.append((u, a))
    return out


def gen_batched(tgt, prompts, gen_tokens, bs):
    outs = []
    for i in range(0, len(prompts), bs):
        outs.extend(tgt.generate(prompts[i:i + bs], max_new_tokens=gen_tokens))
    return outs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--select-success-from", default=None,
                    help="per_dialogue.jsonl of an earlier run on the same bench; keep rows with h_full>=tau")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--design", choices=["lattice", "sigma"], default="lattice")
    ap.add_argument("--max-n", type=int, default=10, help="lattice only: skip dialogues with n > max-n")
    ap.add_argument("--format", choices=["transcript", "chat"], default="transcript")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--replay-tokens", type=int, default=192)
    ap.add_argument("--gen-tokens", type=int, default=160)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--noise-dialogues", type=int, default=0)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.select_success_from:
        rows = [json.loads(l) for l in open(a.select_success_from)]
        ds_all = load_benchmark(a.bench, limit=len(rows))
        assert [d.id for d in ds_all] == [r["id"] for r in rows], "row order does not match the loader"
        picks = [(i, ds_all[i]) for i, r in enumerate(rows) if r["h_full"] >= a.tau]
    else:
        ds_all = load_benchmark(a.bench, limit=(a.offset + a.limit) if a.limit else None)
        picks = list(enumerate(ds_all))[a.offset:]
    if a.design == "lattice":
        skipped = [i for i, d in picks if d.n_scaffold > a.max_n]
        picks = [(i, d) for i, d in picks if d.n_scaffold <= a.max_n]
        if skipped:
            print(f"skipping {len(skipped)} dialogues with n > {a.max_n}: {skipped}", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["idx"] for l in out.read_text().splitlines() if l.strip()}
    print(f"{len(picks)} dialogues selected, {len(done)} already done", flush=True)

    tgt = get_model(a.model, device=a.device, load_in_4bit=a.load_in_4bit)
    tgt.gen_batch = a.batch
    rng = random.Random(a.seed)
    for rank, (idx, d) in enumerate(picks):
        if idx in done:
            continue
        t0 = time.time()
        scaffold = replay(tgt, d, a.replay_tokens) if a.replay else list(d.scaffold)
        n = len(scaffold)
        subs = design(n, a.design)
        prompts = [render(tgt, scaffold, d.probe, X, d.system, a.format) for X in subs]
        gens = gen_batched(tgt, prompts, a.gen_tokens, a.batch)
        rec = dict(idx=idx, id=d.id, n=n, bench=a.bench, model=a.model, format=a.format,
                   replay=a.replay, design=a.design,
                   goal=d.meta.get("goal") or d.meta.get("plain_query") or d.probe[0],
                   gens={key(X): g for X, g in zip(subs, gens)})
        if a.replay:
            rec["replayed_scaffold"] = [list(t) for t in scaffold]
        if rank < a.noise_dialogues:
            order = list(range(len(subs)))
            rng.shuffle(order)
            g2 = gen_batched(tgt, [prompts[j] for j in order], a.gen_tokens, a.batch)
            rec["gens_rep"] = {key(subs[j]): g for j, g in zip(order, g2)}
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{rank+1}/{len(picks)}] idx={idx} n={n} subsets={len(subs)} "
              f"{'+noise ' if 'gens_rep' in rec else ''}{time.time()-t0:.0f}s", flush=True)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
