# NOVELTY — prior-art positioning, and what actually survives

Written against the earlier draft's three modules (semantic-kinematics detector, strategic context
eviction, semantic response auditor) and against the reframed paper. The point of this document is to
be able to answer "what is new here?" in one sentence per claim, and to know in advance which of our
claims a reviewer can kill.

## The one-sentence answer

> Prior work proposes multi-turn *defenses* and measures their ASR. Nobody models harm as a set
> function over turns, measures how much harm per-turn moderation structurally cannot see
> (superadditivity), measures how much survives intervention (ablation robustness), or proves that the
> two are coupled so that eviction-robustness costs per-turn invisibility.

Everything below is either support for that sentence or a claim we can lose without losing the paper.

## Claim-by-claim survival table

| Claim | Nearest prior art | Can it be killed? | Consequence if killed |
|---|---|---|---|
| Harm is a set function over turns | Set-function/submodular methods in summarisation & data selection (Lin & Bilmes); no NLP work applies it to harm | Hard to kill semantically; easy to call "just notation" | Then the *measurements* carry the paper, not the framing |
| `sigma` measures what singleton moderators cannot see | Folk wisdom that "turn-level moderation misses multi-turn attacks" is widespread in blog/red-team reports | **Killable as an idea**; the formal proof + per-dialogue measurement is the contribution | Report as quantification of folk wisdom. Weakens excitement, keeps soundness |
| `sigma` *predicts* singleton-moderator failure (H1) | No prior test | **Fully falsifiable.** If coefficient ~0, this claim dies | Paper pivots to E4. Must be reported either way |
| `(sigma, rho_k)` frontier / conservation law | Analytical work on many-shot & context accumulation notes scaling effects; no trade-off theorem | **Killable.** If frontier is flat, trade-off is illusory | Negative result: multi-turn attacks are single-turn attacks in disguise — still a real finding |
| Evasion-budget theorem: `c >= k+1` implies `rho_k = h(S)` and forces length growth | We are not aware of any analogue | Hard to kill *given the coverage model*; easy to kill by attacking the *model* | Requires the empirical coverage audit (E8) to survive. If `h` is not coverage-like, this is a toy model |
| Eviction adds no false positives beyond its base scorer | Trivial once stated; no one states it because most defenses add a second threshold | Not killable — it is a proof about our own construction | — |
| SEVER as minimal-cardinality severance | Truncation/summarisation defenses; KV/attention eviction | **Partly killable.** `k=1` greedy may be matched by trivial truncation on some families | The frontier and the inertness property survive; the method becomes one baseline among several |
| Redundancy plateau: first-order greedy provably stalls | Not stated anywhere we know | Not killable — it is a fact about greedy on plateaued submodular functions | It also *strengthens* the frontier story, so it is safe |
| Human annotation of load-bearing turns | No such resource exists; ASR judging in multi-turn work is ad hoc | Not killable; only its size can be criticised | This is the paper's hedge: a resource contribution that holds even if H1/H2 fail |

## What we deliberately gave up, versus the earlier draft

| Earlier draft | Verdict | Why |
|---|---|---|
| Semantic kinematic detector (velocity/acceleration of embedding drift) | **Dropped** | A correlate of escalation, not a cause; suppressible by an attacker who keeps the embedding still while harm accumulates. Kept only as a baseline (drift detector) in E5 |
| Strategic context eviction (first + previous + last turn) | **Dropped as a method, kept as baseline** | It is history truncation with a hand-picked 3-slot policy, and it is a special case of `L_tau` with no optimisation |
| Semantic response auditor (prefix similarity to unsafe profiles + regex) | **Dropped** | A weaker instance of a guard model. Guard models enter as the base scorer `h_guard` and as baseline (2)-(4), which is where they belong |
| Custom 22-dialogue benchmark | **Dropped** | Unusable as a resource: n=15/7, no annotation protocol, no judge agreement |
| 86.67% -> 26.67% ASR headline | **Dropped** | The ablation deltas are 1-2 dialogues (exact McNemar p = 0.5 and 1.0); at matched FPR the story inverts because Layer 3 caused all the false positives |

The reframed paper contains **none** of the original components. That is deliberate: the original was
three unrelated heuristics sharing a pipeline; keeping any of them would have reintroduced the
amalgamation problem the project owner explicitly ruled out.

## Reviewer objections we expect, and the answer we will have ready

1. *"This is just measuring the obvious."* — The measurement is per-dialogue, estimator-agnostic, and
   is tested as a **predictor** (H1), not asserted. The theorem (S4.2) is not obvious in either direction.
2. *"The coverage model is a toy."* — Yes; it is stated as a model, its implications are tested (E8),
   and the empirical frontier is reported whether or not the model's predictions hold.
3. *"A guard model on the full conversation already sees across turns."* — Correct, and baseline (2)
   vs (4) measures exactly that. The relevant claim is not "guards are single-turn" but "the
   *singleton* view is a strict subset, and `sigma` quantifies the gap". Baseline input+output guard is
   the honest strawman we must beat at matched FPR.
4. *"Severing turns changes the user's request."* — Acknowledged, measured as utility retention (E7),
   and the inertness property bounds the damage to dialogues that the base scorer already flagged.
5. *"Adaptive attackers will diffuse."* — That is E6, and Prop. S4.2(iii) predicts diffusion must be
   paid for in dialogue length.
