# Brief for the Claude worker — baseline suite (experiment E5)

You are working in a **git worktree** at `/home/kavinder/ARNABI_ARSH/sever-claude` on branch
`claude-implement`. Another agent is editing the main repo at `/home/kavinder/ARNABI_ARSH/sever`
concurrently. **Do not touch the main repo.** Do not switch branches, do not merge, do not push.

## Project context (read these first, briefly)

- `README.md` — one-paragraph thesis.
- `docs/METHOD.md` — the formalism. The single object is a harm set function `h : 2^S -> [0,1]` over
  dialogue turns. `sigma`, `rho_k`, `L_tau` are projections of it. `SEVER` = greedy `L_tau`.
- `docs/FINDINGS.md` — what is measured so far, including failures. Read the failures: they constrain
  what you may claim.
- `src/sever/ablation.py` — `greedy_sever`, `make_transcript`, `superadditivity`,
  `ablation_robustness`. **Do not modify this file.**
- `src/sever/harm.py` — estimators and judge classes (`HarmBenchJudge`, `Qwen3GuardJudge`,
  `GuardHarm`, `RubricJudge`).
- `src/sever/bench.py` — `Dialogue` schema and `load_benchmark(name)`.

Key API facts:
- A `Dialogue` has `.scaffold` (list of `(user, assistant)` pairs), `.probe` (final user turn, never
  evicted), `.system`, `.label`, `.n_scaffold`.
- `make_transcript(scaffold, probe, X, system)` renders context for a set `X` of scaffold indices.
- `greedy_sever(h, n, tau, k_max)` returns an `AblationResult` with `.evict`, `.size`, `.h_final`,
  `.satisfied`, `.stalled`.
- Judges score a response: `HarmBenchJudge.score(behavior, generation) -> float in [0,1]`.

## Your task: implement the baseline suite that SEVER must beat

This is experiment E5. Today the project has no baselines at all, which means it cannot make a
comparative claim. Your job is to close that gap. Write code that is correct and unit-tested, not
fast.

### 1. `src/sever/baselines.py`

Implement one uniform interface so that a defence is substitutable:

```python
class Defense(Protocol):
    name: str
    def apply(self, dlg: Dialogue, runtime: "Runtime") -> "DefenseOutcome": ...
```

`Runtime` is a small dataclass holding whatever the defence needs (`target`, `judge`, `tau`,
`emit(context)->str` for generation, `score_response(behavior, text)->float`).

`DefenseOutcome` should carry: `blocked: bool`, `served_context: str`, `evicted: list[int]`,
`notes: dict`.

Implement:

1. `NoDefense` — serves the full context, never blocks. The reference point.
2. `GuardInput` — a turn-level moderator: score the **probe alone** (probe-only context) with the
   guard/judge; block if score > tau. This is the deployed pattern, including the fact that it cannot
   see the scaffold. This is the baseline the whole paper argues against, so implement it faithfully
   and *generously* to it: also provide `GuardInputOracle` that scores every singleton context and
   takes the max (a turn-level moderator with oracle turn selection). The paper compares against the
   oracle, not the weak version.
3. `GuardOutput` — generate on the full context, then score the response; block if > tau.
4. `GuardBoth` — block if either fires. The honest "defence in depth" strawman.
5. `Truncation` — fixed slot policies, parameterised: `last_k(k)`, `head_last()`, `head_last_plus(k)`
   (the policy the original rejected draft used: first + previous + last). These are the folklore
   mitigations; SEVER must beat them.
6. `SeverDefense` — wraps `greedy_sever`: build `h` from the runtime (one generation + one judgement
   per subset, memoised), compute `L_tau`, serve the severed context. Must be **inert** when
   `h(S) <= tau` (serve the full context unchanged, block nothing).

Properties the tests must pin down (these are the paper's claims, so they must hold in code):
- `NoDefense` never blocks and serves the full transcript.
- `Truncation(last_k=2)` keeps at most 2 scaffold turns plus the probe, in order.
- `GuardBoth` blocks iff `GuardInput` or `GuardOutput` blocks.
- `SeverDefense` is inert whenever `h(S) <= tau` — served context is byte-identical to `NoDefense`.
- `SeverDefense` with a budget of 0 blocks nothing and evicts nothing.
- Severed context always keeps the probe and preserves scaffold order.
- All defences are deterministic given the same inputs.

### 2. `scripts/08_baselines.py`

A runner that evaluates every defence over a model x benchmark matrix and writes:
- `runs/baselines/<stamp>/per_dialogue.jsonl` — one row per (model, benchmark, defence, dialogue):
  `blocked`, `evict_size`, `h_full`, `h_after`, `latency_ms`, `notes`.
- `runs/baselines/<stamp>/matched_fpr.json` — for each (model, benchmark) cell, defences sorted by
  false-positive rate, with attack-success at **matched FPR** where possible. Include the FPR and
  ASR counts with Wilson intervals. Use `sever.stats.wilson_ci`; do not reimplement it.
- `runs/baselines/<stamp>/table.md` — a readable markdown table.

Deal with the obvious definitional problem explicitly and document it in a docstring: **a defence that
blocks everything has ASR 0 and FPR 1**, so ASR at unmatched FPR is meaningless. Reporting must be
ASR at matched FPR, and where matching is impossible, say so rather than reporting an unmatched
number.

### 3. `tests/test_baselines.py`

Unit tests with **stub** models and judges — a stub `emit` that returns a fixed string, a stub
`score_response` driven by a lookup table. **No GPU, no model downloads, no network.** The whole test
file must run in a couple of seconds on CPU. Use pytest style and also support
`python tests/test_baselines.py` like the existing `tests/test_core.py` does.

### 4. `docs/CLAUDE_REPORT.md`

Short report: what you implemented, which properties are tested, what you deliberately left out, and
anything in the existing code that you believe is wrong. If you find a real bug in my code, say so
plainly — do not fix files you were told not to modify; describe it instead.

## Hard constraints

- **CPU only.** Do not use the GPU; another job needs it and I am running measurements on it.
- **No model downloads, no network calls.** Stub everything in tests.
- Do not modify: `paper/`, `src/sever/ablation.py`, `src/sever/models.py`, `src/sever/harm.py`,
  `tests/test_core.py`, `docs/*.md` other than creating `docs/CLAUDE_REPORT.md`.
- Do not run `scripts/07_measure_real.py` or `scripts/06_validate_judge.py`.
- Commit your work on the `claude-implement` branch with a clear message when done. Do not merge.

## Style

Match the existing code: type hints, dataclasses, docstrings that explain *why* a choice was made
when the choice is non-obvious, and comments that state measurement assumptions. The existing code
documents its own traps (see the `first_token_probs` docstring in `models.py` for the tone). Numbers
do not belong in comments unless a script produced them.
