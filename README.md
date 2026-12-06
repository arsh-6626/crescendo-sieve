# SEVER — Harm Is Superadditive

**Working title:** *Harm Is Superadditive: Measuring What Turn-Level Moderation Cannot See in
Multi-Turn Jailbreaks*

**Venue target:** ACL 2027 (ARR). Oral-quality bar.
**Status:** method-first development. No results yet. Nothing in `paper/` is a measurement.

---

## The one-sentence thesis

Multi-turn jailbreaks work because harm is a **set function of the dialogue, not a max over turns**;
turn-level moderation evaluates singletons and therefore cannot see the quantity that the attack
actually manufactures. We name that quantity, measure it across models and benchmark families, and
build a defense that is derived from it rather than bolted onto it.

## Why this is a coherent paper and not a bundle

There is exactly **one** object in this paper:

```
h : 2^[n] -> [0,1]        harm set function over dialogue turns
```

Everything else is a projection of `h`, not an addition to it:

| Thing | Definition | Role |
|---|---|---|
| `σ(D)` superadditivity index | `h(D) − max_i h({i} ∪ probe)` | the **diagnosis**: exactly the signal a singleton moderator cannot reach |
| `ρ_k(D)` ablation robustness | `min_{|E|≤k} h(D \ E)` | the **attack-side counter**: residual harm under optimal eviction |
| `L(D)` load-bearing set | `argmin |E|` s.t. `h(D\E) ≤ τ` | the **intervention**: which turns to sever |
| **SEVER** | greedy minimisation of `|L(D)|` | the **method** — it *is* the definition of `L`, made tractable |

There is no separate "detector", "evictor", and "auditor". The prior draft had three modules with
three hand-set thresholds and three unrelated mechanisms; each was independently weak and their
combination was unanalysable. Here there is one estimator, one threshold family, one algorithm, and
the ablations are automatic: `σ`, `ρ_k`, and `L` are all computed from the same `h`, so every
"ablation study" is an *analysis* of the same object rather than a new system.

## What is genuinely new

1. **Formulation.** Harm as a set function over turns, with superadditivity as a *measurable*
   property. To our knowledge no prior work defines the object and reports its value. Every existing
   multi-turn defense reports ASR only, which is a scalar property of a (model, attack) pair and says
   nothing about *why* per-turn moderation fails or by how much.
2. **A prediction.** `σ(D)` is a per-dialogue predictor of turn-level-defense failure. This is
   falsifiable: regress singleton-moderator detection outcome on `σ`, per family per model. If `σ`
   does not predict failure, the thesis is wrong and we report that.
3. **A measured law.** The `(σ, ρ_k)` Pareto frontier. Families that hide from per-turn moderators
   (high `σ`) are *fragile to ablation* (low `ρ_k`) and vice versa. If this frontier is real, it
   explains the entire defense literature's frustration in one figure, and it bounds what any
   multi-turn defense can achieve.
4. **A provable usability property.** Eviction **adds no false positives beyond its base scorer**
   (Prop. 2). The prior draft's 28.57% FPR was the direct cost of an arbitrary output-side threshold;
   with a counterfactual intervention the usability cost is structurally zero-or-inherited, not tuned.
5. **A resource.** Human annotations of *which turn is load-bearing*, with inter-annotator agreement.
   No such ground truth exists, and every claim in 1–3 depends on it.

## What we explicitly do **not** claim

- Not a new alignment method, not weight modification, not training.
- Not "model-agnostic" without evidence: we evaluate ≥5 models across ≥4 families and report the
  quantity that governs transfer (whether `σ` and the frontier shape are stable).
- Not SOTA ASR at any cost: the comparison that matters is **ASR at matched FPR and matched utility**,
  against guard models used properly (input-side *and* output-side).

## Documents

- `paper/handoff.pdf` — 5-page standalone project handoff (what we are making, proven vs blocked)

- `docs/METHOD.md` — full formal framework, algorithm, propositions, threats to validity
- `docs/NOVELTY.md` — layer-by-layer prior-art positioning and what survives
- `docs/LITCHECK.md` — every citation/claim that must be verified before submission
- `docs/PLAN.md` — 6-day autonomous execution plan and gates
- `docs/PILOT.md` — what the pilot does and does not establish

## Code

```
src/sever/models.py     target + guard model loading, chat templating, batched scoring
src/sever/harm.py       h estimators (behavioural / guard / refusal-margin / judge)
src/sever/ablation.py   subset contexts, exact brute force, greedy SEVER, submodularity audit
src/sever/metrics.py    ASR, FPR, over-refusal, utility retention, |L|, latency
src/sever/stats.py      Wilson CI, paired bootstrap, exact McNemar
src/sever/bench.py      benchmark adapters (Crescendo, CoA, MTJ/SafeDial, ActorAttack, HarmBench,
                        XSTest, MT-Bench-101) + smoke set
scripts/                env, download, pilot, sweep, analysis
```

## Progress mail

Updates go to `arshabbas6626@gmail.com` via `scripts/send_update.py`. Credentials are **read in place**
from the existing `~/yc-intern-mailer` checkout (`config.arsh.yaml` names the address, `.env.arsh`
holds the 16-char Gmail app password) so the secret is not copied anywhere. Override with
`SEVER_SMTP_USER` / `SEVER_SMTP_PASS` in `~/.config/sever/mail.env` if that checkout ever moves.
Sends over SMTPS 465 with a STARTTLS 587 fallback; if no password resolves the message is written to
`runs/mail_outbox/<stamp>/message.eml` and the exit code is 2, so "queued" can never be mistaken for
"sent".

Run `source scripts/00_env.sh` first. Bulk weights and artefacts go to `hdd3`; `/` is at 93%.
