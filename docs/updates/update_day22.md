SEVER — Day 22: queued the gaps the P-Accept review named; spawned a literature/novelty agent

1. QUEUED THE REVIEW'S "UNOBSERVABLE" EXPERIMENTS
The P-Accept review flagged 4 experiments as unobservable / pending. All are now queued in the watchdog:
  - e8_audit_real: monotonicity + submodularity audits of h on REAL dialogues, plus exact-vs-greedy
    cardinality gap (the greedy guarantee was only ever checked on analytic coverage functions).
  - e1_estimator_agreement: do h_self/h_ref/granite rank subsets and pick the worst turn like the
    behavioural HarmBench referee? (Spearman, argmax agreement, sigma-sign agreement)
  - e7_xstest: over-refusal on XSTest risky-benign dialogues + latency through the E5 runner
  - e10_utility_latency: p95 latency + over-refusal assembled from existing baseline runs (CPU)
  - abl_more_dialogues: widen the central-result sample from 80 to 200 dialogues to narrow the
    ASR/sigma intervals ("1-7 successes" was one of the review's specific objections)
  - published_baselines: compare against PUBLISHED defence methods on the same benchmarks -
    self-reminder (Xie et al. 2023), goal prioritisation (Zhang et al. 2024), SmoothLLM (Robey et al.
    2023). This addresses the review's note that "direct comparisons to published guard models are
    not visible in the supplied text".

Also fixed the watchdog crash from last run (a None sigma in the report formatter), and made the E8
script release the target model before loading the 13B judge (it OOM'd; the watchdog correctly
deferred it without spending a retry).

2. LITERATURE / NOVELTY AGENT
Spawned a separate Claude agent in its own git worktree (branch lit-review) to survey 2023-2026 work on:
multi-turn jailbreak attacks/defences; guard model calibration/position bias/context effects;
over-refusal; set-function/submodularity/counterfactual measures in NLP safety; context dilution; and
guard ensembling. Deliverable: docs/NOVELTY_2026_SURVEY.md with a claim-by-claim novelty verdict and a
list of published methods to compare against.

3. STATUS
  watchdog: running e8_audit_real (first of the 6 new jobs)
  existing new artefacts since the last update:
    - budget_ablation: rho_k curve monotone (0.142 -> 0.003 -> 0.001), satisfied 13/15 -> 15/15 at k=1
    - hermes_crossfamily (Hermes-3-8B): mtcipher_harmful n=40 sigma +0.005 (h=0.123); no positive effect
    - e5_hermes: undefended ASR 0.125 -> SEVER 0.050, guard_out 0.050, guard_in 0.075; guard_both
      cannot reach budget; truncation FPR=1.0
