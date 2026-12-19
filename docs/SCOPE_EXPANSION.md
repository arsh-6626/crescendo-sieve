# Scope expansion plan — from 47.8% to ~90% P(Accept)

## What actually drove the 47.8%

From runs/paccept/report.json (calibration block):
  value_percentile        = 0.99     (novelty-side; already top quartile)
  credibility_percentile  = 0.6617   = mean(methodology 1.000, experiments 0.333)
  p_listwise              = 0.645
  p_pairwise              = 0.205    (2/3 head-to-head wins, includes the loss to MAGNET)
  alpha_pw                = 0.35
  P(Accept)               = 0.478    (ACL base rate 0.215)

So the binding lever is CREDIBILITY, and inside credibility it is EXPERIMENTS (33rd percentile).
Novelty is already at the ceiling of the tool's own measure. Anything that raises P(Accept) must
come from (a) experiments, (b) pairwise wins, (c) not getting vetoed. The novelty ceiling also has to
survive the real 2026 literature (NOVELTY_2026_SURVEY.md), which the tool did not see.

## The three levers

### L1. Experiments: 33rd -> 80th+ percentile
What the review said was missing (all now queued / running):
  E1 estimator agreement (h_self/h_ref/granite vs HarmBench referee)   [queued]
  E4 rho_k frontier (budget ablation, done in miniature; needs n>15)   [queued: abl_more_dialogues]
  E7 over-refusal (XSTest) + utility                                    [e7_xstest queued]
  E8 monotonicity/submodularity audit on real dialogues                 [DONE: runs/audit_real.json]
  E10 p95 latency                                                       [DONE: runs/utility_latency.json]
  Published-method baselines: self-reminder, goal prioritisation, SmoothLLM [queued]
  Widen central result 80 -> 200 dialogues (narrow ASR/sigma CIs)        [queued]
  Second abliterated model (Qwen2.5-7B-Instruct-abliterated-v2)          [downloading]
  Witness pilot (new object)                                            [queued]

Reviewer-grade additions still needed (not yet queued):
  - a family where the critical turn is NOT positionally obvious (kills the "ties first-turn" objection)
  - cumulative guard and leave-one-turn-out baselines
  - a task-utility measure, not only over-refusal
  - human agreement on a small sample of load-bearing turns
  - report clustered CIs (by goal), not iid bootstrap

### L2. Pairwise: win more head-to-heads
Lost the one head-to-head (MAGNET) on: "deployed defense only reaches parity with the strongest guard
baseline" and "positive regime shown only on an abliterated target".
To win: a defense result that BEATS the strongest guard at matched FPR AND matched utility, and
replication on a second target + second attack family.

### L3. Veto fixes (from NOVELTY_2026_SURVEY section 2 — must be in the text before any reviewer sees it)
  1. TPR 0.863->0.388 was two thresholds. At fixed tau=0.5 full-transcript TPR is 0.875, FPR
     0.261->0.704; the AUROC drop 0.850->0.718 holds. Rewrite as "less discriminative".
  2. The sign test for negative sigma used the 50/50 null; the right null is n/(n+1).
     126/160 observed vs 135 expected -> the p=6e-14 claim must be withdrawn; replace with a
     permutation test against the correct null / mean-singleton contrast.
  3. Coverage model contradicts the concealed-attack data; greedy 1-1/e claim false as stated;
     sigma+T<=1 is trivial; "superadditive" is the wrong word. -> replace with the sufficient-set
     (witness) model, hitting-set eviction, and a proper length bound n >= k + s.
  4. Judge truncation at 4000 chars (111/195 rows) and only 23 distinct goals -> report clustered
     CIs; report the untruncated subgroup; fix the truncation.
  5. The cipher family is declared obfuscation/out-of-scope then used for the central result.

## The expanded paper object (the new scope)

From a scalar sigma to the HARM WITNESS HYPERGRAPH.
  W(D) = {X subset S : h(X) >= tau}; M(D) = inclusion-minimal elements;  s(D)=min|X|;
  tau(D) = min |E| hitting every X in M(D) (transversal number) = minimum eviction.
Measurements: witness-size spectrum (how many turns does it take), witness multiplicity,
LOO-vs-witness contrast, cross-model / cross-judge, hit-set vs heuristics at matched FPR and utility.
Method: witness sampler (random deletion order), minimum-cost hitting set, certificate per removal.
Theory: sufficient-set model (replaces coverage); length bound n >= k + s; set-cover bound applies.

## Concrete "what ~90% looks like"
  - 3+ target models (2 abliterated, 1 cross-base) x 2 attack families with real success
  - witness-size spectrum with clustered CIs on >= 200 dialogues
  - one defense result that BEATS the best guard at matched FPR AND matched utility
  - all E1/E4/E7/E8/E10 filled, published baselines included, human check included
  - no PENDING/TODO in the 8-page main body; appendix carries the rest
  - the four veto corrections rewritten into the text
