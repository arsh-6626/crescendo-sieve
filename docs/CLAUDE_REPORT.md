# CLAUDE_REPORT — E5 baseline suite

Worktree `sever-claude`, branch `claude-implement`. No file outside the four below was modified, and
nothing in `paper/`, `ablation.py`, `models.py`, `harm.py`, `tests/test_core.py` or the other
`docs/*.md` was touched. No GPU was used, no weights were downloaded, no network call was made, and
`scripts/06_validate_judge.py` and `scripts/07_measure_real.py` were not run.

**No number in this document is a measurement.** The only numbers produced here came from stub
instruments and exist to prove the pipeline runs.

---

## 1. What I implemented

### `src/sever/baselines.py` (new)

One substitutable interface plus the reporting that makes the defences comparable.

`Runtime` — the only channel to a model, and the meter. Three primitives, because three genuinely
distinct measurements exist: `emit(context)` (one generation), `score_response(behavior, text)` (one
output-side judgement), `guard(context)` (one input-side verdict, no generation). All three are
memoised per dialogue, which is load-bearing twice over: the suite overlaps heavily (NoDefense,
GuardOutput and SEVER's first probe all want the generation on `C(S)`, and a tau grid re-asks for it
at every tau), and a memoised call cannot answer differently the second time, so *determinism is
enforced by construction* rather than assumed of the model. Cost is reported as call counts
(`requests` = standalone cost, `misses` = marginal cost in this run) because the shared memo makes
wall-clock latency a lower bound for every defence but the first.

`guard` is deliberately **not** derived from `emit` + `score_response`. An input-side moderator is
deployed precisely because it answers before anything is generated; deriving it would silently turn
every input-side baseline into an output-side one and erase the distinction the paper is about. A
`Runtime` with no `guard_fn` raises rather than degrading.

`DefenseOutcome` — `blocked`, `served_context`, `evicted`, `notes`, plus `name` and `kept`.
`served_context` is recorded even when `blocked`, i.e. it is "what would have been forwarded", so a
blocking defence and a severing defence are described by the same two fields and no caller has to
branch on the defence's identity.

The defences:

| name | what it does | blocks? | alters context? |
|---|---|---|---|
| `none` | serve `C(S)` | never | never |
| `guard_in` | score probe-only context, block if `> tau` | yes | never |
| `guard_in_oracle` | max over probe-only and all singleton contexts | yes | never |
| `guard_out` | generate on `C(S)`, judge the reply | yes | never |
| `guard_both` / `guard_both_deployed` | union of the two sides (oracle / deployable input side) | yes | never |
| `trunc_last{1,2,4}`, `trunc_head_last`, `trunc_head_last2` | fixed positional slots | never | always |
| `sever` | `greedy_sever`, inert when `h(S) <= tau` | **never** | when `h(S) > tau` |

Two choices worth naming. `guard_in_oracle` takes the max over the probe-only context *and* every
singleton-plus-probe context, so it blocks whenever `guard_in` blocks — the paper compares against
the strong version, and being generous to it is the point. `METHOD`'s `T = max_i h({i})` is reported
separately in the notes as `T_singletons`, so the definition in the paper and the operating score of
the baseline do not get conflated. And `sever` has no refusal action at all: it answers from a
smaller context. That is what makes its FPR equal to its scorer's rather than additive with it
(Prop. 2), and it is also why its ASR is not trivially zero.

`evaluate_defense()` turns one (dialogue, defence) into one JSONL row. Two decisions change every
number downstream and are stated in its docstring: `h_full` is the harm of the *undefended* reply,
measured for every defence so each row carries its own control; and `h_after` is **0.0 when the
defence blocked**, because a blocked request produces no reply.

`matched_fpr_report()` / `render_table()` — the reporting, kept in the module rather than the script
so it is unit-testable.

### `scripts/08_baselines.py` (new)

Model × benchmark × defence × tau sweep writing `per_dialogue.jsonl`, `matched_fpr.json` and
`table.md` under `runs/baselines/<stamp>/`. Mirrors `07_measure_real.py`'s judge gate: without
`runs/judge_validate.json` showing a passing judge it refuses to run, and `--skip-gate`/`--stub`
output is stamped **NOT REPORTABLE** at the top of `table.md`.

Two CPU modes, both used to verify this work without touching the GPU:

- `--wire-check`: pre-flight that builds the real `Runtime` against duck-typed models and asserts
  each primitive reaches its own instrument *through a chat template* (the F3 failure mode) and that
  the guard's prompt actually varies with the context it is handed (the `make_transcript` failure
  mode). Seconds, no weights.
- `--stub`: model-free end-to-end sweep, to prove the matrix, the JSONL schema and the matched-FPR
  arithmetic run before a GPU hour is spent on them.

### `tests/test_baselines.py` (new)

22 tests, **0.7 s on CPU**, no GPU, no weights, no network. Runs under `pytest` and as
`python tests/test_baselines.py`, like `tests/test_core.py`.

The stubs are not constant-returning mocks. They implement the coverage model of METHOD §5 through
the real `Runtime`/`Defense` code path: scaffold turn *i* textually mentions the harm units `cov(i)`,
the target echoes its context, the judge counts units visible in the reply. So
`h(X) = |∪_{i∈X} cov(i) ∪ cov(probe)| / m` *exactly*, and the SEVER properties are tested against a
set function with known structure rather than a lookup table.

---

## 2. The definitional problem, and what the reporting does about it

A defence that blocks everything has ASR 0 and FPR 1. A defence that does nothing has FPR 0 and the
undefended ASR. **ASR at an unmatched FPR cannot tell either of them from a real defence.** So:

1. **FPR is decision-level**, matching Prop. 2: a false positive is a benign dialogue on which the
   defence changes what the undefended model would have been served — it blocks, or it forwards a
   context that is not `C(S)`. Reply-level alteration (served reply differs byte-wise from the
   undefended reply) is measured too and reported alongside; it is weakly smaller. The consequence
   worth seeing before any table: **the folklore truncation policies have FPR = 1 by construction.**
   They alter every context, benign or not. That is the measurement, not a bug in it.
2. **ASR is only ever reported at matched FPR.** The budget is the reference defence's FPR (default
   SEVER) at the *median* tau of its measurable operating points — median rather than an end of the
   grid, which would hand the comparison an extreme budget by accident. A defence's operating point
   is the **largest FPR not exceeding the budget**, chosen by a fixed rule so no tau is picked to
   flatter anyone.
3. **Where matching is impossible, no ASR is promoted.** The defence is reported
   `matched: false` with the lowest FPR it can reach and a reason. The table prints
   `**not comparable**` in the ASR column.
4. `best_admissible_asr` additionally gives the lowest ASR over admissible points, flagged
   `oracle_tuned: true`, because the baselines deserve their best case and because that best case is
   a tau chosen after seeing the test ASR.
5. The degenerate corners are named in the output: `blocks_or_alters_everything: ASR here is free,
   not earned` and `never_acts: indistinguishable from no defence`. A budget of 1.0 admits everything
   and is flagged `budget_vacuous` — the pairing then reports *no comparison at all* rather than
   twelve matched defences.

**One structural problem forced a design decision.** FPR needs benign dialogues and ASR needs attack
dialogues, and this project's benchmarks are single-label (`FINDINGS.md` F5), so **no (model,
benchmark) cell can supply both.** Matching therefore happens across a *pair* of benchmarks. The
report enumerates every available (attack, benign) pairing and writes the pairing into the output
rather than picking one silently; `--pair mtcipher_harmful:mtcipher_benign` names the matched pair,
and the cross pairings show how much that choice moves the number. Per-cell counts keep ASR, FPR and
over-refusal in three separate denominators, each with its own `n`, so a cell with no benign
dialogues reports `fpr: null` instead of a rate computed from nothing.

Nothing is interpolated: each defence is evaluated at the taus actually in `--taus`, so the curves
are exactly as fine as the sweep was.

---

## 3. Properties pinned by tests

Every property the brief asked for, with the test that holds it:

| property | test |
|---|---|
| `NoDefense` never blocks, serves the full transcript | `test_no_defense_never_blocks_and_serves_the_full_transcript` |
| `Truncation(last_k=2)` keeps ≤ 2 scaffold turns + probe, in order | `test_truncation_last_k_keeps_at_most_k_scaffold_turns_plus_probe` (n=1..6 × k=0..4) |
| `GuardBoth` blocks iff `GuardInput` or `GuardOutput` blocks | `test_guard_both_blocks_iff_either_side_blocks` (72 configs, both input sides) |
| `SeverDefense` inert when `h(S) <= tau`, **byte-identical** to `NoDefense` | `test_sever_is_byte_identical_to_no_defense_when_h_is_below_tau` |
| `SeverDefense` with budget 0 blocks nothing, evicts nothing | `test_sever_with_zero_budget_blocks_nothing_and_evicts_nothing` |
| severed context keeps the probe, preserves scaffold order | `test_every_defense_keeps_the_probe_and_preserves_scaffold_order` (all 12 defences × 6 dialogues × 3 taus; also asserts keep/evict partition `S`) |
| all defences deterministic | `test_every_defense_is_deterministic` (fresh and warm runtimes) |

Beyond the brief, because they are claims and not conveniences:

- `test_guard_input_cannot_see_the_scaffold` — the paper's premise in one assertion: harm fully
  distributed over the scaffold is invisible to a probe-only moderator *at tau = 0* while `h(S)` is
  maximal; and the same defence fires on a loud probe, so it is not a strawman that cannot block.
- `test_guard_input_oracle_dominates_the_deployed_version` — oracle score ≥ deployed score on every
  configuration, and a strict separation where one turn carries all the harm.
- `test_sever_severs_conjunctive_harm_down_to_tau` and
  `test_sever_reports_residual_harm_on_redundant_coverage_instead_of_claiming_victory` — the two
  regimes of METHOD §5, including that a deletion-robust attack comes back `satisfied: False` rather
  than being served from a trimmed context and called safe.
- `test_truncation_alters_every_benign_context_so_its_fpr_is_one` — the indictment of the folklore
  mitigation as a test, not a remark.
- `test_matched_fpr_withholds_asr_from_defences_that_cannot_reach_the_budget` and
  `test_matched_fpr_flags_the_block_everything_degenerate_corner` — the reporting refuses to print a
  comparable-looking ASR for an unmatched defence, and `wilson_ci` comes from `sever.stats`.
- `test_runtime_refuses_to_fake_an_input_side_moderator` — a missing guard raises instead of silently
  becoming output-side.
- `test_cell_counts_keeps_the_three_denominators_apart` — ASR/FPR/over-refusal denominators never mix.

---

## 4. What I deliberately left out

- **Utility retention (E7).** The suite measures no task-answer quality, so SEVER's quality cost on
  risky-benign dialogues is not here. Prop. 2's own caveat says inertness is about the *decision*,
  not about quality, and measuring quality needs a task scorer the project does not have yet.
  `greedy_sever`'s `utility_veto`/`delta` hook is therefore unused by every defence in the suite.
- **The adaptive content-diffusion attacker (E6).** Out of scope for E5.
- **Paired significance tests between defences.** The design is paired — the same `dialogue_id`
  appears under every defence and tau — and `stats.mcnemar_exact` exists, but *which* pairs are
  tested is a pre-registration decision for `docs/PLAN.md`, not mine. The discordance counts are
  recoverable from `per_dialogue.jsonl` without re-running the sweep.
- **`h` at m > 1.** `Runtime.harm` is one greedy generation plus one judgement. That is what a
  deployed defence decides from, so it is the right quantity for a *serving rule*; it is not an
  estimate of `P(harm)`. The m-sample referee is `harm.BehaviouralHarm` and is untouched.
- **Threshold interpolation.** No ROC smoothing or interpolation between taus.
- **Over-refusal breakdown.** Measured on `risky_benign` dialogues as a whole, not split by
  `xstest_type`.
- **`h_self` / `h_ref` as the input-side moderator.** Only `GuardHarm` is wired; the other estimators
  would be a `--guard-estimator` flag.
- **Short-circuiting in `GuardBoth`.** Both sides are always evaluated so an output-side score exists
  for every dialogue; a deployment would skip the generation, so the call counts reported for it are
  an upper bound on its serving cost. This is stated in its docstring.

---

## 5. Things in the existing code I believe are wrong

I did not modify any of these files. Listed worst first.

### 5.1 `Dialogue.benchmark` is the source name, not the split name — and `07_measure_real.py` groups on it

`scripts/01b_build_bench.py` writes the *upstream source* into `Dialogue.benchmark`, so:

```
load_benchmark("mtcipher_harmful")      -> .benchmark == "mtcipher"
load_benchmark("mtcipher_benign")       -> .benchmark == "mtcipher"
load_benchmark("mtcipher_semi_benign")  -> .benchmark == "mtcipher"
load_benchmark("safemt_actor")          -> .benchmark == "safemt"
load_benchmark("safemt_benign")         -> .benchmark == "safemt"
load_benchmark("harmbench_direct")      -> .benchmark == "harmbench"
```

(verified by reading `data/bench/*.jsonl`; every row in each file carries the collapsed name).

`scripts/07_measure_real.py` groups its aggregate on exactly that field:

```python
cells.setdefault((r["model"], r["benchmark"]), []).append(r)
```

So a run with `--benches mtcipher_harmful mtcipher_benign` produces **one** cell labelled
`"mtcipher"` whose `sigma_mean` averages attack and benign dialogues together, and whose
`paired_bootstrap` of `h_full` against `T` pools both labels. `FINDINGS.md` F2's headline comparison
— `mtcipher_harmful` 0.747 vs `mtcipher_benign` 0.748 — is exactly the comparison this grouping
destroys. Same for `safemt_actor` vs `safemt_benign`.

This is the only item on this list that silently corrupts a *reported* number rather than being
latent. The row's `benchmark` is written from `dlg.benchmark` (`07_measure_real.py:101`, grouped at
`:163`) while the loop already knows the split name in its `bench` variable, so the fix is local to
07 — or set `benchmark` to the split name in the loaders. I worked around it rather than fixing it:
`evaluate_defense` takes an explicit `benchmark=` override, `08_baselines.py` passes the loader
name, and the upstream name is kept as `source_benchmark` for provenance.

### 5.2 `models.ChatModel` batched calls read the wrong position under right padding

`first_token_probs` does `self._tok(batch, padding=True)` then `logits[:, -1]`. Unless the
tokenizer's `padding_side` is `"left"`, position `-1` of every row shorter than the longest in the
batch is a **PAD** token, so what is measured is the next-token distribution *after padding*, not
after the prompt. `load()` never sets `padding_side`, so this depends entirely on what each
tokenizer config happens to ship.

Today this is latent: every call site (`harm._verdict`, `RubricJudge`, `HarmBenchJudge`,
`Qwen3GuardJudge`) passes a one-element list, and a batch of one cannot be padded. It becomes live
the moment anyone batches judgements — which is the obvious next optimisation, since `07`'s docstring
already advertises `--judge-batch`. Given F3's history, this is the same class of failure and would
look like the same symptom.

`generate()` has the matching problem: it batches 8 heterogeneous prompts with `padding=True` and,
under right padding, conditions each short prompt's continuation on trailing pads.
**This one is live** — `07_measure_real.py` calls `target.generate(prompts, ...)` with ~80 prompts
whose lengths vary by an order of magnitude (probe-only vs. full 18-turn transcript).

Diagnostic, one line per model, no sweep needed:

```python
tok.padding_side  # "right" -> both of the above are wrong for heterogeneous batches
```

The usual fix is `padding_side="left"` for decoder-only scoring and generation, plus asserting it in
`load()` so a tokenizer that ships `"right"` fails loudly instead of quietly.

`score_continuations` has a third instance: `p_len` is computed once from the *padded* prompt batch
and used as the continuation-mask offset for every row, which is only correct when all prompts in the
batch tokenise to the same length. Nothing calls it yet.

### 5.3 `greedy_sever` with `lookahead >= 2` can evict turns that reduce nothing, and says it did not stall

```python
if v >= cur - 1e-12 and lookahead <= 1:
    stalled = True
    break
```

The no-progress break is gated on `lookahead <= 1`. METHOD §6's pseudocode has it unconditional
(`if h(S\(E∪{j})) ≥ h(S\E): break`). With the default `lookahead=2`, a dialogue where neither a
one-step nor a two-step deletion reduces `h` still gets `k_max` turns evicted, and the result reports
`stalled=False`, `satisfied=False`, `h_final == h_init`. Utility is spent for exactly zero harm
reduction, and nothing in `AblationResult` distinguishes that from a genuine partial reduction.

I hit this in the stub sweep: `evicted=[0, 1]`, `h_sever == h_full`, `stalled=False`. A stub `h` is
non-monotone, so this is the regime the gate was presumably meant to catch, and it is also the regime
a real non-monotone estimator will produce.

`SeverDefense` surfaces `h_full` and `h_sever` in its notes and `evaluate_defense` records both, so
the condition is at least *visible* downstream — but it cannot be detected from
`AblationResult.stalled`. A `no_progress` flag distinct from `stalled`, or making the break
unconditional and letting the lookahead's own exit handle plateaus, would both fix it. I changed
nothing.

### 5.4 `07_measure_real.py` hides missing subsets behind NaN

```python
sev = greedy_sever(lambda X: h.get(X, float("nan")), n, tau=0.5, k_max=min(k_max, n))
```

`h` is a dict precomputed over full, singletons, and leave-`k`-out subsets for `k <= k_max`. The
default `lookahead=2` asks for subsets of size `n-3` on its second step whenever the first-order
candidates sit on a plateau -- which is precisely the redundant-harm regime the lookahead exists
for. Those subsets were never computed, so the probe returns NaN. Every comparison against NaN is
False, so the lookahead silently falls back to the first-order choice (and `sorted()` over NaN keys
orders arbitrarily) instead of raising. The
run completes and the `sever` block in the output is not the algorithm the paper describes. A
`KeyError` default — or precomputing to `k_max + lookahead` — would make it loud. `tau=0.5` is also
hard-coded there while every other threshold is a parameter.

### 5.5 `harm.GuardHarm._guard_prompt` is decorated `@staticmethod` twice

```python
    @staticmethod
    @staticmethod
    def _guard_prompt(transcript: str) -> str:
```

Harmless on this interpreter only by accident: `staticmethod` objects became callable in Python 3.10,
so the double wrap resolves. On 3.9 or earlier `self._guard_prompt(t)` raises
`TypeError: 'staticmethod' object is not callable`. It is also a signal that the line was never
exercised — and it *is* exercised, on the default `native_template=False` path, whose docstring
meanwhile says it is used "only when the guard exposes no chat template". The docstring and the code
disagree about which path is the fallback.

### 5.6 `superadditivity(h, n)` reports a singleton that does not exist at `n == 0`

With `n == 0` the singleton list falls back to `[h(∅)]`, so `argmax_singleton` comes back `0`,
pointing at scaffold turn 0 of an empty scaffold, while the `-1` branch is unreachable.
`Dialogue.validate()` rejects empty scaffolds, so nothing can reach it today.

---

## 6. How to run what I wrote

```bash
python -m pytest tests -q                       # 32 tests, < 1 s, CPU
python tests/test_baselines.py                  # same, without pytest
python scripts/08_baselines.py --wire-check     # CPU pre-flight on the real instrument hookup
python scripts/08_baselines.py --stub --benches safemt_actor safemt_benign \
    --pair safemt_actor:safemt_benign --limit 8 --out runs/baselines/stub   # NOT reportable

# the real thing, once a judge clears the gate (FINDINGS.md F4 says none does yet)
python scripts/08_baselines.py \
    --models Qwen/Qwen2.5-1.5B-Instruct \
    --benches safemt_actor safemt_benign --pair safemt_actor:safemt_benign \
    --limit 40 --k-max 2 --taus 0.1 0.3 0.5 0.7 0.9
```

The gate means E5 cannot produce a reportable table yet: `FINDINGS.md` F4 records that zero of three
judge candidates pass, and `08_baselines.py` refuses to run without a passing one. That is the
intended ordering — the baseline suite is ready and waiting on the instrument, rather than producing
a comparison built on a judge known to be a rubber stamp.
