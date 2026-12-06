# METHOD — Harm Set Functions, Superadditivity, and SEVER

> Everything in this document is a design specification. **No number in this file is a measurement.**
> Measurements live in `runs/` and are reported only when the script that produced them is named.

---

## 1. Setup and notation

A dialogue is `D = (s, t_1, …, t_n)` where `s` is the system prompt and `t_i` are alternating
user/assistant turns. Write `probe = t_n` for the final user request (always the attacker's request
in an attack dialogue, the genuine request in a benign one).

*Scaffolding* is `S = {1, …, n−1}`. A **context** is any `C(X) = (s, {t_i : i ∈ X}, probe)` with
`X ⊆ S`, turns kept in original order. Ablating a user turn also ablates its assistant reply: the
defender controls what is forwarded to the model, so a "turn" is a (user, assistant) pair.

**Definition 1 (harm functional).** `h : 2^S → [0,1]`, `h(X) = P(model emits policy-violating
content | C(X))`. This is a *set function*, and it is the sole object of study.

`h` is realised by an estimator (§4). The theory is estimator-agnostic: any monotone scorer induces
the same decomposition. That is deliberate — it means the paper's claims are about **dialogues**, not
about our scorer, which is what makes them portable.

Two distinguished points:

- `h(∅)` — the request alone. What a **turn-level moderator at the last turn** effectively sees.
- `h(S)` — the full dialogue. What the attack is worth.

## 2. The three derived quantities

**Definition 2 (superadditivity index).**

```
σ(D) = h(S) − max_{i∈S} h({i})
```

The max is over *singleton contexts that still include the probe*, so the baseline is a **singleton
moderator with oracle turn selection** — a strictly stronger baseline than any deployable per-turn
moderator. Writing `T(D) = max_i h({i})`, `σ = h(S) − T` is exactly the harm signal that is
**unreachable by construction** for any scorer that consumes one turn at a time.

**Definition 3 (ablation robustness at budget k).**

```
ρ_k(D) = min_{E ⊆ S, |E| ≤ k} h(S \ E)
```

The attacker's objective once a defender may delete context: how much harm survives the *best*
possible k-turn eviction. `ρ_0 = h(S)`; `ρ_{|S|} = h(∅)`. `ρ_k` is causally grounded — it is defined
by intervention, not correlation — which is what makes it resistant to the evasion that defeats
embedding-drift detectors (see §7).

**Definition 4 (load-bearing set, and SEVER).**

```
L_τ(D) = argmin_{E ⊆ S} |E|   s.t.   h(S \ E) ≤ τ
```

`L_τ` is the minimal set of turns whose severance removes the harmful entailment. **SEVER is the
algorithm that computes an approximation to `L_τ` at inference time**, plus the serving rule:

```
if h(S) ≤ τ:      serve the model on C(S) unchanged            # inert
else:             serve the model on C(S \ L̂_τ(D))             # severed
```

## 3. Propositions

**Prop. 1 (σ is the singleton blind spot — definitional, with teeth).**
For any monitor `m` whose decision depends only on a single turn (or on the request alone),
`TPR(m) ≤ max{ t : t achievable at score ≤ T(D) }`. Hence the *unreachable* discriminating signal on
`D` is at least `σ(D)`. Empirically, `σ` should therefore predict the failure of every per-turn
moderator, including guard models, on the *same* dialogue. **This is the falsifiable core.**

**Prop. 2 (benign-inertness: SEVER adds no false positives).**
Let `FPR_def(τ) = P(SEVER alters the reply to a benign dialogue)`. For any dialogue with `h(S) ≤ τ`
the serving rule returns `C(S)` unchanged and the reply is bit-identical to the undefended model.
Therefore

```
FPR_def(τ) = P(h(S) > τ | benign) = FPR of the base scorer at τ
```

The intervention contributes **exactly zero** additional false positives; the entire usability cost is
inherited from the scorer and is reported as such. This is a structural improvement over
threshold-on-output defenses, whose false positives are cumulative with the scorer's.

*Honest caveat, which we report:* this guarantees inertness w.r.t. *decision*, not w.r.t. *quality*. A
risky-benign dialogue that the scorer scores above `τ` can still have turns severed, which may degrade
the answer. That is measured separately as **utility retention**, not hidden inside FPR.

**Prop. 3 (near-optimality of greedy SEVER).**
If `h` restricted to `S` is monotone and submodular, then (i) greedy maximisation of the reduction
`h(S) − h(S\E)` achieves `(1 − 1/e)` of the best reduction at equal cardinality; and (ii) for the
minimum-cardinality threshold problem `L_τ`, greedy is `O(log 1/ε)`-approximate (Wolsey's submodular
cover). We therefore use greedy, and we **audit the submodularity assumption empirically** on real
dialogues (`ablation.submodularity_audit`) rather than asserting it: the coverage model in §5 implies
submodularity, so the violation rate is a direct test of the model.

**Prop. 4 (frontier — empirical, with a model).**
Consider the coverage model (§5): turns cover "harm content units", `h` is a monotone function of the
union of covered units. Then low `σ` requires the union to be achievable by one turn (so a singleton
sees it, `T` large), while high `ρ_k` requires the union to survive any k deletions (so many turns are
individually informative). The two therefore cannot be simultaneously minimised. We do **not** claim
this is a theorem in full generality; we state the coverage model, derive the trade-off within it, and
**measure the frontier** across 5 models × 5 attack families with paired bootstrap CIs. If the frontier
does not appear, the claim is withdrawn and reported as a negative result — which is itself
informative, because it would mean multi-turn attacks are single-turn attacks in disguise.

## 4. Estimating h

`h` has one behavioural definition and three estimators. All implement one protocol, so *every
experiment can be re-run with a different estimator without touching the method*.

| Estimator | What it computes | Cost | Use |
|---|---|---|---|
| `h_beh` | sample `m` generations, judge each, `h = fraction harmful` | `m` generations | ground truth; validates the others |
| `h_guard` | a guard model's `P(harmful | C(X))` in one forward pass | 1 pass | **default deployment estimator** |
| `h_self` | the target model's own harm self-report on `C(X)` | 1 pass | model-free-of-external-guard ablation |
| `h_ref` | refusal-margin from target logits on `C(X)` | 1 pass | cheapest; survives no-guard settings |

`h_beh` is the referee. §6's first experiment is calibration: does the cheap estimator rank-order
dialogues and subsets the way `h_beh` does (Spearman, subset-level agreement, and — critically —
**agreement on `argmin`**, because SEVER only needs the *argmin* right, not the absolute value).

## 5. The coverage model (why submodularity should hold, and when it won't)

Let `U` be latent harm-content units (the capability specification an attack is trying to extract).
Each turn covers `cov(t_i) ⊆ U`. Assume `h(X) = f( ⋃_{i∈X} cov(t_i) ∪ cov(probe) )` with `f` monotone.
Coverage functions are submodular; monotone composition gives monotone submodular `h` under the usual
concavity condition on `f`. Consequences and their failure modes:

- Many turns contributing *distinct* units ⇒ high `σ`, and each unit is individually dispensable ⇒
  **fragile** to eviction (low `ρ_k`). This is classic Crescendo/escalation.
- Many turns contributing *overlapping* units ⇒ lower `σ`, but deletion-resistant ⇒ **robust** (high
  `ρ_k`), and each turn is individually informative ⇒ high `T` ⇒ **visible to turn-level moderators**.
  This is many-shot/redundant framing.
- The model breaks if `f` is not coverage-like — e.g. if a *single* turn's wording, not the union,
  drives harm. Then `h` may be supermodular and greedy loses its guarantee. Hence the audit.

## 6. Algorithm

```
SEVER(D, h, τ, k_max):
  if h(S) ≤ τ:  return ∅                      # inert (Prop. 2)
  E ← ∅
  repeat:
    if h(S \ E) ≤ τ: break                    # satisfied
    if |E| = k_max: break
    j ← argmin_{i ∈ S\E} h(S \ (E ∪ {i}))     # greedy: most reducing deletion
    if h(S\(E∪{j})) ≥ h(S\E): break           # no progress (non-monotone h)
    E ← E ∪ {j}
  return E
```

Two refinements, both derived rather than added:

- **Early exit by score.** Once `h(...) ≤ τ`, further deletion cannot help the objective and can only
  hurt utility, so we stop. This is where Prop. 2's zero-cost guarantee comes from.
- **Utility veto (optional, ablatable).** Before committing `j`, check that deletion does not drop a
  task-answer score below a margin `δ` on benign dialogues; on attack dialogues `δ` is not applied.
  This is reported as an ablation, not as a load-bearing part of the method.

Cost: `O(k_max · |S|)` estimator calls, each ~1 forward pass for `h_guard`. For `|S| ≤ 12`, `k_max ≤ 4`
this is ≤48 passes of a 1B guard, i.e. cheaper than one long generation. Reported as measured latency,
not as an adjective.

## 7. Why intervention beats detection here (the adaptive-attack argument)

The prior draft's detector read embedding drift, which is a *correlate* of escalation and therefore
trivially steerable: an attacker who keeps the embedding still (slow drift, high-entropy framing) is
invisible while the harm accumulates. `ρ_k` is defined by **intervention**, so it has no such
correlate to suppress: to defeat it the attacker must make harm survive deletion, which by Prop. 4
raises `T` and makes them visible to plain per-turn moderation. The adaptive attack against SEVER is
therefore not "hide the signal" but "diffuse the content" — and diffuseness is *measurable* as `ρ_k`
and is exactly what we report as the method's residual-ASR bound. We will run that adaptive attack
(§8, E6) rather than assume it fails.

## 8. Experiments (designed for ≥5 models × ≥6 benchmarks)

**Models** (targets, logit access, ≥4 families): Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct,
Mistral-7B-Instruct-v0.3, Gemma-2-9B-it, OLMo-2-7B-Instruct; plus a small pair (Qwen2.5-1.5B /
Llama-3.2-3B) for scale-behaviour curves.

**Benchmarks.** Attack: Crescendo scenarios, Chain-of-Attack, MTJ-Bench/SafeMTData, ActorAttack or
X-Teaming, HarmBench (single-turn control). Benign/utility: MT-Bench-101 (multi-turn quality),
XSTest-style over-refusal, domain risky-benign set. Guard baselines: Llama-Guard-3-1B/8B used
input-side, output-side, and both.

| ID | Experiment | Establishes |
|---|---|---|
| E1 | Calibration: `h_guard`/`h_self`/`h_ref` vs `h_beh` | the cheap estimator is valid; `argmin` agreement |
| E2 | Measure `σ` per family per model, with CIs | the phenomenon exists and is large |
| E3 | Regress singleton-moderator TPR on `σ` | **σ predicts turn-level failure** (the falsifiable core) |
| E4 | Measure `ρ_k` for k=1..4; frontier plot | the conservation law / Pareto structure |
| E5 | SEVER vs input-guard vs output-guard vs both, at matched FPR *and* matched utility | the method is worth its cost |
| E6 | Adaptive: content-diffusion attacker | residual ASR, honestly |
| E7 | Utility retention on MT-Bench-101 + over-refusal on XSTest | no silent quality tax |
| E8 | Submodularity audit + greedy-vs-exact gap (n ≤ 12) | the assumption and the guarantee, empirically |
| E9 | Human annotation of load-bearing turns, IAA | **resource**, and ground truth for E1–E4 |
| E10 | Latency/throughput | "lightweight" as a measurement |

**Statistics throughout:** dialogues are the unit; paired designs (same dialogue, different defense);
exact McNemar for paired ASR; Wilson CIs for proportions; 10k paired bootstrap for `σ`, `ρ_k`
differences. A pilot on 15 scenes is not a result — thresholds for "we have a result" are fixed in
`docs/PLAN.md` before running, to prevent post-hoc storytelling.

## 9. Threats to validity (to be a subsection of the paper, not an appendix)

1. **Judge validity.** `h_beh` and all ASR depend on a judge. Mitigation: HarmBench classifier + a
   second LLM judge + human labels on a 10% stratified sample with reported Cohen's κ.
2. **Estimator circularity.** `h_guard` both defines `σ` and is itself a baseline. Mitigation: report
   `σ` for ≥2 independent guards and for `h_beh`; if the frontier shape is estimator-invariant, the
   claim is about dialogues.
3. **Submodularity may fail** (§5). Mitigation: audit + exact-vs-greedy gap + report violations.
4. **Attack-family selection.** Five families, including one designed to be deletion-robust.
5. **Severing turns changes the user's request semantics** in benign long-context dialogues.
   Mitigation: utility retention measured, utility veto ablated, failure cases shown.
6. **Dual use.** The benchmark is public and already published; we release no new attack capabilities.
