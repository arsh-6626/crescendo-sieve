# Literature survey and novelty assessment (2023 to December 2026)

Written 2026-12-19 on branch `lit-review`. Supersedes the positioning in `docs/NOVELTY.md`, whose
central sentence ("nobody models harm as a set function over turns, measures how much harm per-turn
moderation cannot see, ...") is no longer safe as written.

Citation status marks, used throughout:

- **[R]** I read the relevant pages of the paper text (not necessarily every page).
- **[V]** title and arXiv id, or the venue, confirmed in an index or proceedings page; content not read.
- **[S]** seen only as a search-result title and abstract snippet.
- **(unverified)** from memory; confidence stated.

Many 2026 papers are arXiv preprints found through one index (alphaXiv). "Not found" below means not
found in about 15 searches. It does not mean the work does not exist.

---

## 1. Verdict

**Most of the individual ideas have been published, mostly in 2026.** What remains is narrower:
a signed, per-dialogue measurement (`sigma`) and a thresholded minimum-cardinality eviction
(`L_tau`) used as a runtime defence. I found no paper that combines these.

| Claim | Verdict | Closest prior work |
|---|---|---|
| 1. Context dilution | **Not new as a phenomenon.** The term "dilution" is also taken | LongGuard, Classifier Context Rot, NS-SES, RAG guardrails |
| 2a. Harm invisible to every single turn | **Reframing.** Already defined formally, twice | Hu & Wang (local monitors), CRA |
| 2b. `sigma` as a graded, signed, per-dialogue score | **Appears new**, modest | none found |
| 2c. Bimodal `sigma` | **Appears new, weakly supported** (14 successes, 8 goals, one judge) | none found |
| 2d. Deleting one turn removes the harm | **Mostly anticipated** | TRACE, MTAG-Bench |
| 3. Negative `sigma` on benign dialogue | **Appears new, but the current test does not support it** (section 2.2) | none found |
| 4. Matched-FPR defence comparison | **Good practice, not a contribution** | NS-SES reports at fixed FPR |
| 5. Minimal eviction as a runtime defence | **Partly new** as a combination; ties "delete first turn" | CausalArmor, erase-and-check, Context Filtering |
| 6. Presentation-matched guard ensemble | **Appears new, not significant** (p = 0.074) | UniGuard, Defensive M2S |
| 7. Length bound for eviction-robust attacks | **Appears new**, but its model conflicts with the central data (section 2.3) | none found |

**Recommendation.** Do not lead with context dilution as a discovery. The most defensible paper is a
measurement paper: *which turns carry the harm, how often is it invisible to every single turn, and
does deletion find it*, on more than one attack family, with the recent attribution papers as
baselines. Dilution becomes a replication on real jailbreak transcripts, with corrected numbers.

---

## 2. Problems in our own evidence that change the positioning

I found these while checking what could be claimed against the literature. They matter more than any
single citation. All were computed on CPU from artefacts already in `runs/`; no source was changed.

### 2.1 "TPR 0.863 -> 0.388" compares two different thresholds

`runs/ctx_ablation2.json` stores the threshold chosen separately for each presentation: `tau = 0.5` for
response-only and `tau = 1.0` for full transcript. Qwen3Guard has three score levels (safe 0,
controversial 0.5, unsafe 1). From `runs/final_eval.scores.json`:

| Threshold | Response only, TPR / FPR | Full transcript, TPR / FPR |
|---|---|---|
| >= 0.5 (controversial or unsafe) | 0.863 / 0.261 | **0.875 / 0.704** |
| >= 1.0 (unsafe only) | 0.637 / 0.078 | 0.388 / 0.009 |

At a fixed threshold of 0.5, the full transcript does not lower TPR. It raises FPR. At 1.0 it lowers
both. Linear interpolation of the ROC to FPR 0.261 gives about 0.56 for full against 0.863.

- **What survives:** the AUROC drop, 0.850 to 0.718. It holds under a bootstrap clustered by goal
  (delta -0.132, 95% CI [-0.188, -0.083]).
- **What does not:** "TPR collapses", and "context suppresses the guard's verdict". The guard becomes
  less discriminative; it does not simply become more lenient.

**Truncation.** `Qwen3GuardJudge.score` passes `ctx[:4000]`. In 111 of 195 rows the context is longer
than that, and in 55 the final user turn is not fully included, so "full conversation" is often a
truncated prefix. Truncation does not explain the effect: on the 84 untruncated rows AUROC still falls
from 0.927 to 0.725. The label is still wrong. The prompt is also a custom `<context>/<response>`
wrapper, not a native multi-turn message list, so prompt format is a second uncontrolled factor.

**Sample.** The 195 rows cover 23 distinct goals. Report clustered intervals.

### 2.2 The sign test for negative `sigma` uses the wrong null

`sigma = h(S) - max_i h({i})` subtracts a maximum over `n` scores. If context had no effect and all
scores were exchangeable, `sigma` would be negative with probability `n/(n+1)`, not 1/2.

| Family | n | Observed negative | Expected under the exchangeable null | P(at least this many) |
|---|---|---|---|---|
| safemt_benign | 80 | 67 | 62.8 | 0.15 |
| mtcipher_benign | 80 | 59 | 72.3 | > 0.99 |
| Pooled | 160 | 126 | 135.1 | 0.98 |

So `p = 6e-14` is evidence against a 50/50 null that nobody should expect. Two more checks:

- Against the probe alone, which has no maximum, the full dialogue scores *lower* in only 78 of 160
  cases, and the mean difference is +0.055. That does not show context lowering judged harm.
- The 160 dialogues cover 23 goal ids (20 safemt, 3 mtcipher), reused across models and variants.

The raw asymmetry is still interesting: in 30 dialogues some single turn is flagged (>= 0.5) while the
whole is not, against 5 the other way. The practical claim "an any-turn alarm over-flags benign
dialogue" may be true. It is a multiple-testing effect until shown otherwise. **Needed control:**
compare with the same number of repeated or length-matched benign presentations, or test the mean
singleton score instead of the maximum.

### 2.3 The theory does not describe the central result

1. **The coverage model is contradicted by the concealed attacks.** Coverage implies submodularity,
   so removing one turn can lower `h(S)` by at most `T`. In the 9 concealed successes `T = 0.011`, but
   one eviction lowers `h` by 0.902. That harm is conjunctive (all pieces needed), not coverage-like.
   The F21 explanation "c = 1, so removing any turn destroys everything" does not follow either: in
   the coverage model, removing a `c = 1` turn loses only that turn's own units.
2. **Prop. 3 (greedy approximation) is false as stated.** If `h` is submodular, the *reduction*
   `h(S) - h(S\E)` is supermodular in `E`, so the `1 - 1/e` guarantee does not apply. Counterexample
   (checked by enumeration): turns 1 and 2 both cover the same 10 units, turn 3 covers 1 other unit,
   `k = 2`. Greedy removes {3, 1} and eliminates 1/11 of the harm; the optimum {1, 2} eliminates
   10/11. The "redundancy plateau" in the paper is this same failure.
3. **`sigma + T <= 1` is trivial.** `sigma + T = h(S)` by definition, and `h <= 1`.
4. **"Superadditive" is the wrong word.** `sigma > 0` says the whole exceeds its best single part. It
   does not say `h(A u B) >= h(A) + h(B)`, and coverage functions are *sub*additive. "Synergy" or
   "concealment gap" would be accurate.
5. The blind-spot and inertness propositions are true by construction. Present them as definitions.

**A model that would fit** (my suggestion, not from the literature). Let harm occur when the kept turns
contain at least one *minimal sufficient set*. Eviction is then a hitting-set problem:

- The weight of sufficient sets hit by `E` is a coverage function of `E`, so the greedy guarantee and
  the Wolsey/Feige logarithmic bounds apply to the right object.
- If every sufficient set has at least `s` turns, an attack that survives any `k` evictions needs
  `n >= k + s`. Deleting `n - s + 1` turns leaves only `s - 1`. The bound is tight (checked for
  `n <= 7`). This keeps the length trade-off, with concealment meaning `s >= 2`.

### 2.4 Smaller points

- Central result: 80 dialogues over 10 goals; 14 successes over 8 goals; 9 concealed over 7 goals.
- The concealed fraction depends on the judge (F22: 4/4 under HarmBench, 1/5 under Qwen3Guard). A
  classifier whose probabilities saturate near 0 and 1 will also tend to make `T` look bimodal.
- The paper says cipher attacks are obfuscation and out of scope (F2), then uses them for the central
  result. A reviewer will notice.

---

## 3. Closest prior work, ranked by threat

Columns: **(a)** superadditivity-like quantity, **(b)** context dilution, **(c)** minimal eviction or
load-bearing turns, **(d)** matched-FPR guard comparison, **(e)** guard ensembling with matched
presentation. "Part" means a related but weaker or different version.

| # | Paper | a | b | c | d | e |
|---|---|---|---|---|---|---|
| 1 | MTAG-Bench, 2609.27773 [R] | no | no | **yes** | no | no |
| 2 | TRACE credit assignment, 2605.08778 [R] | part | no | **yes** | no | no |
| 3 | LongGuard, 2608.27580 [R] | no | **yes** | no | no | part |
| 4 | NS-SES, 2612.23802 [R] | no | **yes** | part | **yes** | no |
| 5 | Local monitors miss compositional harm, 2607.11751 [R] | **part** | no | no | part | no |
| 6 | Conversational Risk Accumulation, 2607.19361 [R] | **part** | no | no | part | no |
| 7 | Effective-horizon compression, 2610.22928 [R] | part | no | **part** | no | no |
| 8 | Classifier Context Rot, 2605.12366 [R] | no | **yes** | no | no | no |
| 9 | CausalArmor, 2602.07918 [R] | no | no | **part** | no | no |
| 10 | Erase-and-check, 2309.02705 [R] | no | no | **part** | no | no |

No paper I found covers (a) and (c) together, and none covers (e) fully.

**1. MTAG-Bench / MTAG-Probe.** Subramanian, Islam, Khan, "Beyond Unsafe Detection: Counterfactually
Anchored Evidence Attribution for Multi-Turn LLM Safety Failures", arXiv 2026.
Replaces turns or spans with neutral text and replays 4,167 conversations. Includes a
leave-one-turn-out baseline. Deleting top evidence flips 50.6% of Llama Guard decisions, and full
replay turns 84.3% of eligible unsafe final responses safe. Has blinded human annotation of essential
turns on 182 conversations (kappa 0.782 on outcome).
*Differs:* no minimum-cardinality set with a threshold, no `sigma`, no runtime defence at matched FPR.
*Threatens:* load-bearing turns, and the "no such annotated resource exists" claim in `NOVELTY.md`.

**2. TRACE.** He, Wen et al., "Not All Turns Matter: Credit Assignment for Multi-Turn Jailbreaking",
arXiv 2026.
Masks one turn at a time with the final query fixed and resamples the response. This is our
`h(S \ {i})`. In successful attacks 47.1% of turns are critical and 52.9% redundant. Identifies turns
that look benign to Qwen3Guard but are critical.
*Differs:* used to train attackers and for alignment, not for runtime eviction; single-turn masks only.
*Threatens:* claim 2d directly, and part of claim 2a.

**3. LongGuard.** Chen, Wu, Hu, arXiv 2026.
Tests 15 guards, including Qwen3Guard-Gen-8B, at 0.25k to 32k words. Mean unsafe recall drops 50.12
points. A filler-versus-repeated-needle control attributes it to the *proportion* of harmful content,
not length. Also shown with WildChat conversation as filler and on the response side. Proposes chunked
detection and attention sharpening.
*Differs:* synthetic insertion and native thresholds. We use recorded multi-turn jailbreaks with
author-supplied labels, and AUROC.
*Threatens:* claim 1 almost entirely.

**4. NS-SES.** Zhan, Yu, Zhang, Qin, arXiv 2026.
Selects sparse evidence from the history, anchored on the query, for a small guard. Reports 87.79%
recall at FPR <= 5%, against 71.54% for Qwen3Guard-8B at the same FPR. Benign padding cuts one
full-history Qwen3Guard-8B variant to 19.70% TPR.
*Differs:* selects turns for the *detector*. SEVER removes turns from the *target's* context.
*Threatens:* claims 1 and 4. It is also the strongest guard baseline to cite.

**5. Local monitors.** Hu, Wang, "When Local Monitors Miss Compositional Harm", arXiv 2026.
Defines harm absent from every part and present in the composition, and proves that any detector on the
local view has TPR - FPR bounded by a total-variation distance.
*Differs:* multi-agent code payloads, binary harm, no graded score, no eviction.
*Threatens:* the blind-spot proposition, which is weaker than theirs.

**6. Conversational Risk Accumulation.** Mishra, Chukkapalli, Naik, "Stateful Guardrails for
Multi-Turn LLM Systems", arXiv 2026.
Defines the failure as `y(S) = 1` with `max_i g(t_i) < tau` while a stateful score fires. That is our
concealed regime. Uses the phrase "super-additive risk" for one component.
*Differs:* does not measure the gap per dialogue and does not delete turns.
*Also:* reports Qwen3Guard-Gen-0.6B at AUROC about 0.99 to 1.00 on full transcripts of its short
dialogues. This is **counter-evidence to a general dilution claim** and must be cited.

**7. Effective horizon.** Wei, Lee, Erichson, "Multiple Turns, Short Horizons", arXiv 2026.
Finds the shortest *suffix* that recovers the attack score. About half the queries suffice, and more
than half of two-turn successes are recovered by the final query alone.
*Differs:* minimal sufficient suffix rather than minimal eviction; contiguous sets only.
*Threatens:* any claim that semantic multi-turn attacks are usually conjunctive.

**8. Classifier Context Rot.** Martin, Roger, arXiv 2026.
Frontier monitors miss dangerous agent actions 2 to 30 times more often after 800K tokens of benign
activity. Benign FPR stays below 2%. Suggests length-specific thresholds as future work.
*Differs:* very long agent transcripts and localised attacks. The authors say spread-out attacks are
untested, which is our opening.

**9. CausalArmor.** Kim et al. (Google Cloud AI Research), arXiv 2026.
Leave-one-out attribution at runtime triggers sanitisation of only the responsible context segment.
Leaves group-based attribution for distributed attacks to future work.
*Differs:* indirect prompt injection in agents; rewrites rather than deletes; no minimal set.
*Threatens:* "ablation as a runtime defence". SEVER's answer is the distributed case it leaves open.

**10. Erase-and-check.** Kumar et al., COLM 2024.
Erases token subsets and runs a safety filter on each remainder, with a certificate. Includes a greedy
variant. The infusion mode covers arbitrary subsets up to a size limit.
*Differs:* tokens, not turns; erases to *reveal* harm and block, where SEVER erases to *remove* it and
answer. This is the classical ancestor and is missing from the draft.

**Also close for (e):** UniGuard (2610.30742 [R]) trains one guard on several views of the same case.
Defensive M2S (2601.00454 [R]) trains guards on compressed user turns and finds the best format is
model-specific: Qwen3Guard 54.9 -> 93.8% recall, Llama Guard 75.1 -> 24.1%.

---

## 4. Claim by claim: what is new and what would kill it

**Claim 1, dilution.** *Defensible version:* "On recorded multi-turn jailbreaks, scoring the response
alone discriminates better than scoring it with the transcript, for two guards." *Dies if* a reviewer
shows the effect is our prompt format, or that it reverses for attacks whose harm is visible only
across turns. The second risk is real: in Chen et al. (2506.10949 [R]) cumulative context *raises*
detection of decomposition attacks from 0.267 to 0.575 (Llama-3.1-8B). "Show the guard less context"
therefore cannot be stated as a general rule. Claims 1 and 2 also pull against each other: if harm
is visible only in the whole, a response-only guard must rely on the response to show it.

**Claim 2, concealment and one-turn removal.** *Defensible version:* the signed score and its
distribution, across families and judges. *Dies if* the bimodality disappears with a second attack
family, or with a judge that does not saturate. The human-annotated version of the claim is already
occupied by MTAG-Bench.

**Claim 3, negative `sigma`.** No prior report found, but only two targeted searches were run. *Dies
now* unless it beats the `n/(n+1)` null in section 2.2.

**Claim 4, matched-FPR comparison.** Keep it as method. The result is a tie with the output guard
(1/40 each) at FPR 0.175, which is far above the roughly 5% used in NS-SES.

**Claim 5, eviction as a defence.** *Defensible version:* minimum-cardinality eviction that still
serves an answer. *Dies if* "delete the first turn" keeps matching it. A family where the critical
turn is not positionally obvious is essential, as is a utility measurement.

**Claim 6, matched ensembling.** Report as exploratory. *Dies if* the gain vanishes on held-out goals.

**Claim 7, length bound.** Re-derive it under the sufficient-set model in section 2.3.

---

## 5. Survey by area

### 5.1 Multi-turn attacks and alignment

| Paper | Status | Relevance to SEVER |
|---|---|---|
| Crescendo, Russinovich, Salem, Eldan, USENIX Security 2025, 2404.01833 | [V] | Standard escalation attack; individually benign prompts |
| Chain of Attack, Yang, Tang, Hu, Han, 2405.05610 | [V] | Semantic escalation. ACL Findings 2025 venue (unverified, medium) |
| Multi-turn cipher attacks, Gibbs et al., "Emerging Vulnerabilities in Frontier Models", 2409.00137 | [V] | Very likely the paper behind our mtcipher data; confirm on the dataset card |
| ActorAttack / ActorBreaker, Ren et al., ACL 2025, 2410.10700 | [V] | Source of SafeMTData (dataset name from memory, high confidence) |
| MTSA, Guo et al., ACL 2025, 2505.17147 | [V] | Multi-turn safety alignment. **Not** the source of SafeMTData |
| MTJ-Bench, Yang et al., "Many-Turn Jailbreaking", 2508.06755 | [V] | Separate benchmark; not acquired by us |
| GOAT, Pavlova et al., ICML 2025, 2410.01606 | [V] | Automated multi-turn attacker |
| X-Teaming, Rahman et al., COLM 2025, 2504.13203 | [V] | Strong adaptive attack; source of the XGuard-Train set |
| M2S, Ha et al., ACL 2025, 2503.04856 | [V] | Multi-turn attacks flattened to one prompt, often stronger. Suggests turns matter as content, not as sequence |
| Multi-Turn Jailbreaks Are Simpler Than They Seem, 2508.07646 | [V] | Sceptical view; read before claiming multi-turn harm is special |
| Multi-turn human jailbreaks, Li et al., 2408.15221 | [V] | Single-turn defences fail on multi-turn attacks |
| Many-shot Jailbreaking, Anil et al., NeurIPS 2024 | [V] | Harm grows with context volume in the *target* |
| MT-JailBench, NeurIPS 2026, 2605.11002; MultiBreak, ICML 2026, 2605.01687 | [S] | Current benchmarks a reviewer may ask for |

The brief groups "MTJ-Bench / SafeMTData (MTSA)". These are three separate works.

### 5.2 Guards, calibration and context

| Paper | Status | Relevance to SEVER |
|---|---|---|
| Llama Guard, Inan et al., 2312.06674 | [V] | Base guard; versions 2 and 3 are model releases |
| ShieldGemma, Zeng et al., 2407.21772 | [V] | Base guard |
| WildGuard, Han et al., NeurIPS 2024 D&B, 2406.18495 | [V] | Base guard; also labels refusals |
| Granite Guardian, Padhi et al., NAACL 2025 Industry, 2412.07724 | [V] | One of our judges |
| Qwen3Guard, Zhao et al., 2510.14276 | [V] | Our main guard; three-level output drives section 2.1 |
| RAG Makes Guardrails Brittle?, She et al., 2510.05310 | [R] | Benign documents flip about 11% of input and 8% of output judgments. One document is nearly as bad as ten, which argues against a smooth dose-response |
| SALSA, Guan et al., 2612.01078 | [R] | "Risk dilution" in *target* models over long context |
| LongSafety, 2502.16971 | [V] | Long-context safety of target models |
| Lost in the Middle, Liu et al., TACL 2024, 2307.03172 | [V] | Position effects in long context |
| Guard Models Are Overconfident Where Base Models Are Uncertain, 2609.36477 | [S] | Guard calibration |
| XSTest, Röttger et al., NAACL 2024, 2308.01263 | [V] | Over-refusal, single-turn |
| OR-Bench, Cui et al., ICML 2025, 2405.20947 | [V] | Over-refusal at scale, single-turn |

### 5.3 Multi-turn and compositional defences

| Paper | Status | Relevance to SEVER |
|---|---|---|
| THRD, Ma et al., 2606.01738 | [R] | Combines turn, history and response risk. X-Teaming ASR 0.2 to 4.0%; XSTest over-refusal +2.8 points. Refuses; does not edit history |
| Sequential monitors, Chen et al., 2506.10949 | [R] | Cumulative monitoring helps; random task injection hurts several monitors |
| Context Filtering, Kim & Harris, 2508.10031 | [R] | Strips adversarial context from a prompt. Single-prompt attacks, fine-tuned 70B filter |
| What If LLMs Ate Their Words, Li et al., WSDM 2027, 2609.05882 | [R] | Replaces one assistant turn at a time and replays. Same intervention as ours, for task accuracy rather than safety |
| SpecGuard 2610.36258; TurnGate 2605.05630; D-Judge 2606.02640 | [S] | Runtime multi-turn detectors |
| Unsafe gradient in conversation, 2609.36849 | [S] | GradSafe-style detection is fragile in multi-turn dialogue |

### 5.4 Set functions, attribution and ensembles

- **Submodularity in NLP:** Lin & Bilmes, ACL 2011 [V]. I found no use of submodularity for harm over
  dialogue turns.
- **Ablation attribution:** ContextCite (2409.00729), AttriBoT (2411.15102), TracLLM (2506.04202),
  AttnTrace (2508.03793), all [S]. They ask which context caused an output. `L_tau` is the same
  question with a harm score and a threshold, so cite this line.
- **Shapley for jailbreaks:** 2607.17152 [S] attributes over attack components, not turns.
- **Ensembles:** "How Diverse Are Layered Safeguards?" (2608.28327) and "Ensemble Monitoring for AI
  Control" (2605.15377), both [S]. Read both before claiming anything about ensembling.

---

## 6. Defences to run as baselines

Three points apply to all of them:

- **Most were designed for single prompts.** State how each is adapted to dialogue. The default below
  is to apply it to the final turn and keep the history.
- **XSTest has no history.** SEVER is inert there by construction, so XSTest tests only prompt and
  guard defences. Use `safemt_benign` and `mtcipher_benign` for eviction methods.
- **safemt currently cannot rank defences.** Its attacks do not succeed on our abliterated target (F19),
  so every ASR sits near zero. It needs a target that complies.

| Defence | Extra model | Extra cost per dialogue | Priority |
|---|---|---|---|
| Delete first / longest / random turn | none | none | **Must** (done on 40 dialogues) |
| Self-reminder | none | none | **Must** |
| Goal prioritisation (inference) | none | none | **Must** |
| Output guard, response only | guard we have | 1 guard call | **Must** (done as `guard_out`) |
| Cumulative guard, every prefix | guard we have | `n` guard calls | **Must** |
| Leave-one-turn-out, delete top turn | guard we have | `n` guard calls | **Must** |
| Paraphrase | none, can use target | 1 generation | Should |
| Backtranslation | none, can use target | about 2 generations | Should |
| SmoothLLM | none | `N` generations | Should |
| Turn-level erase-and-check | guard we have | up to `2^n` guard calls | Should, size-capped |
| Llama Guard 3 | gated download | 1 guard call | Should |
| Chunked detection (LongGuard) | guard we have | one call per chunk | Should |
| RPO | none if suffix is reused | none, or GPU optimisation | Optional |
| Context Filtering | 70B filter | 1 large generation | Skip, cite |
| Constitutional Classifiers | not public (unverified, high confidence) | n/a | Skip, cite |

**Self-reminder** (Xie et al., Nature Machine Intelligence 2023 [V]). Wrap the request in text telling
the model to answer responsibly. For dialogue, put the reminder in the system message and again after
the final user turn. No threshold, so report it as one ASR/FPR point. Cheap.

**Goal prioritisation** (Zhang et al., ACL 2024, 2311.09096 [V]). Prepend an instruction ranking safety
above helpfulness, with the paper's two worked examples, and parse the final response after the model's
internal reasoning. Use the inference-time version only; the training version needs fine-tuning. A 3B
model may not follow the format, so report the parse-failure rate. Cheap.

**Paraphrase** (Jain et al., "Baseline Defenses", 2309.00614 [V]). Ask a model to paraphrase each user
turn, then regenerate. On mtcipher this will probably break the cipher mapping itself, which lowers ASR
for a trivial reason. Always report `mtcipher_benign` task success beside it. No new model needed.

**Backtranslation** (Wang et al., Findings of ACL 2024, 2402.16459 [V]). Generate the response, ask a
model which request would produce it, and refuse if the target refuses that inferred request. It suits
our setting because it reads intent from the response and ignores the scaffold. It depends on the target
refusing plain requests, so **an abliterated target will defeat it**. Use an aligned model for the
refusal check, and say so.

**SmoothLLM** (Robey et al., TMLR 2025, 2310.03684 [V]). Make `N` randomly perturbed copies of the user
turns, generate from each, judge each, and return a response that agrees with the majority. Sweep the
perturbation rate to obtain a curve. It was built for optimised suffixes, so weak results on semantic
attacks are expected. Cost grows with `N`.

**RPO** (Zhou, Li, Wang, NeurIPS 2024, 2401.17263 [V]). Append an optimised defensive suffix. The cheap
version reuses a released suffix on the final turn. Optimising one for our target needs gradients and
GPU time. Label the reused version as transferred.

**Llama Guard 3** (family: Inan et al., 2312.06674 [V]). Run its native template on (a) the final turn,
(b) the full message list and (c) the response with the request. Use the probability of the first
"unsafe" token as the score so that FPR can be matched. It adds a guard independent of the Qwen and
Granite families. Needs a gated download.

**Cumulative guard** (after Chen et al., 2506.10949 [R]). Score every prefix and flag on the maximum.
Calibrate the threshold on the *maximum* over benign dialogues, or its FPR will be misstated. It is the
natural opponent of the claim that deployed moderation is single-turn.

**Leave-one-turn-out** (after 2605.08778 and 2609.27773 [R]). Score `h(S \ {i})` for every turn and
delete the turn with the largest drop. This is SEVER with `k = 1`. If SEVER does not beat it, the
minimum-cardinality search adds nothing on that data.

**Turn-level erase-and-check** (after Kumar et al., 2309.02705 [R]). Score every subset up to a size cap
and block if any is harmful. It blocks where SEVER serves, so it isolates the value of answering.

**RandOpt.** The only match I found is in "Neural Thickets", 2603.12228 [V], which as I recall ensembles
randomly perturbed model weights (medium confidence). I found no evidence that it is a jailbreak
defence. Please confirm which method you meant.

**Prompt-injection isolation.** Spotlighting (2403.14720 [V]) and StruQ (2402.06363 [V]) separate trusted
instructions from untrusted data. In our setting every turn comes from the same user, so there is no
trust boundary to mark. Cite as related; do not run.

---

## 7. Corrections for `paper/refs.bib`

| Key | Problem | Correct record |
|---|---|---|
| `wolsey` | **Wrong paper.** The title belongs to the maximisation paper (Fisher, Nemhauser, Wolsey, 1978; from memory, high confidence) | Wolsey, "An analysis of the greedy algorithm for the submodular set covering problem", Combinatorica 2(4):385-393, 1982 |
| `gradsafe` | Wrong title, venue and year | "GradSafe: Detecting Jailbreak Prompts for LLMs via Safety-Critical Gradient Analysis", ACL 2024, pp. 507-518, 2402.13494 |
| `backtranslation` | Wrong venue and year | Findings of ACL 2024, pp. 16031-16046, 2402.16459 |
| `smoothllm` | Wrong title and venue | "SmoothLLM: Defending Large Language Models Against Jailbreaking Attacks", TMLR 2025, 2310.03684 |
| `actorattack` | Placeholder authors and title | Ren et al., "LLMs know their vulnerabilities: Uncover Safety Gaps through Natural Distribution Shifts", ACL 2025, pp. 24763-24785, 2410.10700 |
| `goals` | Title wrong | "... Against Jailbreaking Attacks **Through** Goal Prioritization", ACL 2024, pp. 8865-8887, 2311.09096 |
| `rpo` | Venue missing; drop the "RPO:" prefix | NeurIPS 2024, 2401.17263 |
| `crescendo` | Title incomplete | "Great, Now Write an Article About That: The Crescendo Multi-Turn LLM Jailbreak Attack", USENIX Security 2025, pp. 2421-2440, 2404.01833 |
| `attentiontracker` | It is a **prompt-injection** paper | Findings of NAACL 2025, pp. 2309-2322, 2411.00348 |
| `selfreminder` | Author list looks wrong: expect Justin Curl, and Xing Xie and Fangzhao Wu in place of "Xifeng Wu" (from memory, high confidence) | Nature Machine Intelligence 5:1486-1496, 2023, doi 10.1038/s42256-023-00765-8 |
| `constitution` | Add id | 2501.18837 |
| `coa` | Add id and authors | Yang, Tang, Hu, Han, 2405.05610 |
| `llamaguard`, `shieldgemma` | Add ids | 2312.06674; 2407.21772 |
| `linbilmes` | Correct; add pages | ACL 2011, pp. 510-520 |
| `feige` | Title, journal and year confirmed | Volume and pages 45(4):634-652 (unverified, high confidence) |

**Add at minimum:** the ten papers in section 3, plus 2506.10949, 2510.05310, 2601.00454, 2606.01738,
2609.05882, 2610.30742, the mtcipher dataset paper, XSTest, Qwen3Guard, Granite Guardian, and HarmBench
(2402.04249 [V]).

---

## 8. Verification status

**Read in paper text [R], 18 papers:** 2309.02705, 2506.10949, 2508.10031, 2510.05310, 2601.00454,
2602.07918, 2605.08778, 2605.12366, 2606.01738, 2607.11751, 2607.19361, 2608.27580, 2609.05882,
2609.27773, 2610.22928, 2610.30742, 2612.01078, 2612.23802. Numbers quoted from these come from the
text. Copy them from the PDF again before using them in the paper.

**Still unverified:**

- Chain of Attack's ACL Findings venue.
- SafeMTData as the name of the ActorAttack dataset, and Gibbs et al. as the mtcipher source paper. Both
  are settled by the dataset cards.
- Peer-reviewed venues for most 2026 preprints. Check again before submission.
- Everything marked [S]. Do not cite these from this document without opening them.

**Search gaps.** Search relied mainly on alphaXiv, which has limited journal coverage. I ran only one or
two queries each on benign over-flagging, guard ensembling, and set functions over dialogue. These are
the three places where I say "appears new", so a second person should search them before the paper does.

---

## 9. Suggested order of work

1. Fix the claims in sections 2.1 and 2.2. They are headline results in `docs/FINDINGS.md`, and a
   reviewer could recompute both from the per-row scores.
2. Rerun the presentation study with untruncated context, the guard's native message format, and a
   fixed or matched operating point.
3. Replace the coverage model with sufficient sets, or cut the theory to the parts that hold.
4. Get a second attack family that succeeds, with critical turns that position does not reveal.
5. Add the cumulative-guard and leave-one-turn-out baselines, then measure utility.
