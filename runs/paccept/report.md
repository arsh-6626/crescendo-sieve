# P-Accept Evaluation Report: Harm Is Superadditive: Measuring What Turn-Level Moderation Cannot See in Multi-Turn Jailbreaks

> **[!] NON-STANDARD PROTOCOL OVERRIDE** — User-approved reason: *--token-mode min*
> Deviations: Evaluated with K=6 < 10 peers · Peer sources Official PDF 6

## Executive Verdict & Positioning

### Positioning: **Borderline Accept**  |  $P(\text{Accept}) = \mathbf{47.8\%}$ *(90% CI: [28.2%, 67.2%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{39.7\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ ★ BORDERLINE ACCEPT ★ ] ── [ Accept ] ── [ Strong Accept ]
```

> **Takeaway:** Right around the venue cutoff; outcome will depend heavily on reviewer assignment and rebuttal execution.

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **47.8%** *(90% CI: 28.2%–67.2%)* | **2.22×** the ACL base rate (21.5%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **39.7%** *(90% CI: 27.9%–51.9%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Borderline Accept** (`+1.21` log-odds lift) | Cutoffs at ACL: Rej `<9.4%` · B-Rej `<23.6%` · B-Acc `<48.8%` · Acc `<68.2%` · Strong `≥68.2%` & Stage 2 `>50%` |
| **Target Venue** | **ACL** ($\pi_v = 21.5\%$) | Benchmarked against $K = 6$ prior-year accepted peers ($M = 1$ permutations) |
| **Offline Evaluator** | `pi-cli:deepseek/deepseek-v4-pro` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `64.5%` · Direct Pairwise `20.5%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
| **Expected Scientific Contribution ($U_{harm}$)** | **`79.3%`** ($V=99\%$, $H=66\%$) | Supermodular $V \times H$ index preventing spotless zero-delta toys from outscoring imperfect real work |
| **Peer Alignment (Sanity Check)** | **N/A** (insufficient tier contrast) | Gate `INSUFFICIENT_TIERS`: no contrasted peer tiers (UNIDENTIFIABLE) |

---

## Dimension Standing vs. 6 Accepted ACL Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 7) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Methodology** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Experiments** | **33.3%** | `████░░░░░░░░` | 5.00 | Near cutoff (below median) |
| **Clarity** | **0.0%** | `░░░░░░░░░░░░` | 7.00 | Needs strengthening |
| **Veto Resistance** | **16.7%** | `██░░░░░░░░░░` | 6.00 | Needs strengthening |
| **Overall** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+0.576`
- **Novelty-Prioritized Plackett-Luce Margin ($\Delta_{PL,w}$):** `+1.174`
- **Symmetric Borda Mean ($m$):** `0.5833`
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic · SRSWOR)

- **Record vs. SRSWOR Accepted Anchors (`#2 / #3 / #5`):** **2 / 3 wins** (`\hat{Q}_C = 67%`, exact 90% hypergeometric CI `[33%, 83%]`, SE `28.9%`, scoreless binary adjudication) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | A/B Votes | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `ACL2025_2025_acl-long_1566_d73d9ae930f3` | **LOSS** | `Ref / Ref` | Paper_B's verified primary-metric multi-turn capability gains over strong direct baselines yield a higher expected net Delta V than Paper_A's foundational theory, which currently has defense parity and a positive regime restricted to an abliterated target; under Consequence-First, verified capability/Pareto progress wins. |
| `ACL2025_2025_acl-long_805_1ebc6e3e9d83` | **WIN** | `Cand / Cand` | Paper_A delivers a verified foundational object, impossibility/budget theory, and a defense derived from the same coupling, whereas Paper_B mainly reformats existing jailbreak conversations with a best-case empirical gain. Under Consequence-First, A's structural blind-spot and defense advance a field bottleneck more than B's narrow formatting wrapper, so E[H*ΔV] favors A despite localized empirical caveats. |
| `ACL2025_2025_acl-long_963_a1968841519b` | **WIN** | `Cand / Cand` | Paper_A provides a verified formal object, impossibility/blind-spot result, and coupled defensive mechanism that target a substantive multi-turn jailbreak bottleneck, with surviving primary contributions despite localized scope limits; Paper_B offers a useful dynamic benchmark but lacks a verified central leakage-reduction result and comparable conceptual depth, giving Paper_A higher expected scientific contribution. |

- **Context-Isolated 3-Step Arbitration (`Prosecutor → Defender → Judge`):** ACTIVE (v41_c1_c2_candidate_only; value_credibility_gap(|r_V - r_H|=0.33>=0.30))

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`solid`):** A measurable formal object for compositional harm: σ+T≤1 couples invisibility to singleton scoring with eviction robustness; an attack surviving k evictions must satisfy n≥(k+1)w~/(mT-u); SEVER certifies τ without adding false positives beyond the base scorer; empirical concealed successes show σ=+0.901 and one eviction removes 99.0% harm.
- **Veto Risk / Fatal Flaw Audit (`minor`):** The central positive σ result is measured on 80 mtcipher_harmful dialogues from an abliterated Llama-3.2-3B-Instruct target, while positive σ is absent across four safety-tuned/base targets.

### Stage A Factual Skeleton Audit (`v4_1`)

- **Soft Routing Hypotheses (overridable in Stage C):** `analytical_diagnostic_route` · `hybrid` · `light_or_medium_compute`
- **Core Claim:** Treats a dialogue as a set of turns and harm as a set function h:2^S→[0,1], defines superadditivity σ, ablation robustness ρ_k, and load-bearing set Lτ; proves σ+T≤1 under a coverage model and that attacks surviving k-turn eviction must lengthen linearly; derives SEVER, which removes a minimal load-bearing set with FPR_SEVER≤FPR_base.
- **P1 Minimal-Baseline Delta:** analytical_bound: Proposed replaces the trivial singleton bound with a conservation law; under c≥k+1, T≥(u+(k+1)w~/n)/m forces n≥(k+1)w~/(mT−u).
- **P2 Assumption Perturbation:** Pilot self-report on Qwen2.5-1.5B (two dialogues) gives 58% monotonicity and 75% submodularity violations against 0% on analytic coverage functions; under that relaxation, Prop. 2 and Prop. 4 become conditional for the self-report scorer, SEVER falls back to a heuristic with an empirical gap, and turn-level guard baselines remain structurally blind to σ but also show negative σ on benign decontextualization (σ=−0.996, −0.917).
- **P3 Causal Replacement:** [supported] Turn-selection criterion in SEVER: Greedy 0.054/100%; random 0.323/71%; last 0.548/43%; probe-similar 0.679/29%; first/longest 0.039/100%.
- **Input Visibility:** body `43092`/`51731` chars (truncated=`True`) · appendix `0` chars

### Where Your Draft Beats Accepted Peers
- [C2 vs analytical_bound] σ+T upper bound: Proposed replaces the trivial singleton bound with a conservation law; under c≥k+1, T≥(u+(k+1)w~/n)/m forces n≥(k+1)w~/(mT−u).
- [C6 vs naive_one_line] σ = h(S)−T: Turn-level scoring underestimates dialogue harm by σ; 9/14 successes have T<0.5, concealed fraction 0.643 [0.388, 0.837].
- [C11 vs strong_prior] ASR at matched FPR=0.175: Tie on ASR (0.025 vs 0.025); SEVER serves a severed context with mean |E| 0.15 instead of blocking. guard_both cannot reach budget (min FPR 0.225) and all truncation has FPR 1.0.
- [C12 vs stripped_core] h after one eviction / neutralisation rate: Greedy beats random (−0.269), last (−0.494), and probe-similarity (−0.624); ties first and longest (+0.015) on a conjunctive prefix-dependent family.

### Highest-Leverage Gaps & Revision Priorities
1. [SCOPE_LIMITED | localized_caveat | C6] The central positive σ result is measured on 80 mtcipher_harmful dialogues from an abliterated Llama-3.2-3B-Instruct target, while positive σ is absent across four safety-tuned/base targets. (Path: Positive-σ measurement → compositional-harm headline → restricted to one abliterated target and one cipher/word-mapping family because safety-tuned models refused all attacks.)
2. [SCOPE_LIMITED | localized_caveat | C11] ASR ranges from 0.025 [0.004, 0.129] to 0.100 [0.040, 0.231], not an established ranking. (Path: SEVER vs guard_out comparison → defense-mechanism claim → small ASR cells with overlapping Wilson intervals.)
3. [SCOPE_LIMITED | localized_caveat | C12] Greedy ties first and longest turn heuristics on this family, so scorer-guided selection necessity remains untested for other families. (Path: Selection ablation → claim that selection matters → ties first/longest on a conjunctive prefix-dependent family.)
4. [SCOPE_LIMITED | localized_caveat | C13] Concealed fraction is 4/4 under HarmBench and 1/5 under Qwen3Guard, so absolute σ must be reported with judge named. (Path: σ magnitude → dialogue property claim → judge-dependence of concealed fraction and T.)

### Blind Comparative Standing Notes
1. The highest ceiling comes from its formal set-function account of compositional safety harm and provable SEVER defense, which outweighs its still-pending empirical validation.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | MTSA: Multi-turn Safety Alignment for LLMs through Multi-round Red-teaming | Main | `#1.0` | 19 | `0.138` | Official PDF |
| 2 | Magnet: Multi-turn Tool-use Data Synthesis and Distillation via Graph Translation | Main | `#2.0` | 17 | `0.118` | Official PDF |
| 3 | CONFETTI: Conversational Function-Calling Evaluation Through Turn-Level Interactions | Main | `#4.0` | 14 | `0.134` | Official PDF |
| 4 | M2S: Multi-turn to Single-turn jailbreak in Red Teaming for LLMs | Main | `#3.0` | 19 | `0.195` | Official PDF |
| 5 | Pixel-Level Reasoning Segmentation via Multi-turn Conversations | Main | `#6.0` | 20 | `0.104` | Official PDF |
| 6 | Dynamic Evaluation with Cognitive Reasoning for Multi-turn Safety of Large Language Models | Main | `#5.0` | 21 | `0.104` | Official PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
