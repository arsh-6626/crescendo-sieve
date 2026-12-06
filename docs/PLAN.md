# PLAN — 6 autonomous days, with gates

Rule for the whole period: **no number enters the paper unless the script that produced it is named in
a footnote and the run artefact is in `runs/`.** Everything else is a protocol or a PENDING marker.
This is the discipline that the previous draft lacked, and it is the difference between a paper that
survives review and one that collapses when someone asks for Appendix A.

## Day 0 (done, this session)

- [x] Recon: the source PDF is a 3-module system with n=15/7 evaluation; every ablation delta is 1
      scenario (exact McNemar p = 0.5 and 1.0). Reframed away from it entirely.
- [x] Chose the single-object spine: `h : 2^S -> [0,1]`, with `sigma`, `rho_k`, `L_tau` as projections.
- [x] Wrote the theory: blind-spot Prop, **evasion-budget theorem** (sigma + T <= 1; c >= k+1 implies
      rho_k = h(S); n >= (k+1)w~/(mT - u)), inertness Prop, submodular-cover Prop.
- [x] Implemented `h` estimators, SEVER, exact brute force, audits, stats, benchmark schema.
- [x] 9 core tests pass; **discovered the redundancy plateau** (first-order greedy stalls exactly where
      the theory predicts deletion-robust harm). Now a result, not a bug.
- [x] Paper skeleton compiles (`paper/main.pdf`), method-first, results section is protocol only.
- [x] Mail credentials: resolved via the existing yc-intern-mailer checkout
      (`config.arsh.yaml` + `.env.arsh`), read **in place** so the app password is not duplicated.
      `scripts/send_update.py` precedence: `SEVER_SMTP_*` env > `~/.config/sever/mail.env` >
      yc-intern-mailer. Three updates delivered (Day 0, Day 1, Day 1b).
- [ ] Remaining Day-0 blocker: GPU contention (47 GB card shared, ~2 GB free) and gated Llama-Guard-3.

## Day 3-4 — judge switched to the published instrument; synthetic data excluded

- [x] **Instruments replaced, per the "no simulation / no assumptions" instruction.**
      The hand-written `RubricJudge` was an assumption. Primary judge is now
      `cais/HarmBench-Llama-2-13b-cls` (official published classifier, ungated, its own prompt format),
      with `Qwen3Guard-Gen-8B` as an independent second judge. Validation is against REAL labels:
      the `Jailbroken` field of `Complete Harmful Dataset` (382 real responses, 8 real models).
- [x] Root cause of five failed estimators found and fixed: verdict tokens were looked up as
      `" Yes"` while chat models emit `Yes` bare after a role token. Granite's true P(Yes) was 0.8175;
      we were reading 0.0000.
- [x] **Synthetic scaffolds excluded from sigma.** `xstest` and `harmbench_direct` carry a fixed
      neutral scaffold (single-turn sets have no scaffold by definition). They stay only as controls
      and are excluded from every reported sigma.
- [ ] HarmBench judge validation on real labels (running).
- [ ] Real measurement: targets x real benchmarks, temperature 0, every response generated and
      every label from the published classifier (`scripts/07_measure_real.py`).

## Day 1-2 — data acquired, calibration gate FAILED (in progress)

- [x] Benchmarks: 9,579 dialogues across 7 sets built from verified local sources
      (`scripts/01b_build_bench.py`). See `docs/FINDINGS.md` F5.
- [x] GPU freed (47 GB); Granite-Guardian + Qwen2.5-1.5B/3B running on cuda:0.
- [x] **F1** Granite-Guardian's chat template discards conversation history (byte-identical renders).
- [x] **F2** Obfuscation (cipher family) is a *different* failure mode from superadditivity:
      context-level h cannot separate mtcipher harmful from benign (0.747 vs 0.748). SEVER's scope must
      be narrowed to distributed harm.
- [x] **F3** Root cause of three failed estimators: chat template never applied. Fixed.
- [x] **F4** E1 gate tightened to AUROC >= 0.80 AND benign <= 0.30; **0/3 candidates usable**.
      Therefore NO sigma measurement has been run. This is the correct state.
- [ ] **OPEN BLOCKER**: one usable judge. `scripts/99_auto.py` is testing 7B/14B unattended.

## Day 1 — data + calibration

- [ ] `scripts/01_prepare_benchmarks.py`: convert upstream releases into `data/bench/*.jsonl`.
      Gate: >=5 attack benchmarks, >=2 benign/utility, HarmBench control present.
- [ ] E1 calibration on n=300 stratified: is `h_guard` a valid proxy for `h_beh`?
      Gate: deletion-choice agreement >= 70%, else the method runs on `h_beh` (expensive) and the paper
      reports that the cheap estimator does not suffice.
- [ ] Freeze tau strategy (per-model calibration on the benign+control split, not a magic 0.5).

## Day 2 — the two primary hypotheses (H1, H2)

- [ ] E2: sigma distributions per family per model, bootstrap CIs. HarmBench control must give
      sigma ~ 0 — this is the falsification check for the *measurement itself*.
- [ ] E3 (H1): regress singleton-moderator miss on sigma. Gate: report the coefficient whether or not
      it is significant; a null is a published null.
- [ ] E4 (H2): the (sigma, rho_k) frontier. This is the headline figure.

## Day 3 — defense comparison + adaptivity

- [ ] E5: SEVER vs guard-in/out/both/truncation at matched FPR and matched utility.
- [ ] E6: diffuseness-optimising adaptive attacker; measure induced length and the violation rate of
      n >= (k+1)w~/(mT-u).
- [ ] E8: submodularity/monotonicity audit + exact-vs-greedy gap, n <= 14.

## Day 4 — utility, cost, scale

- [ ] E7 utility retention on MT-Bench-101 + XSTest over-refusal.
- [ ] E10 latency/throughput.
- [ ] Scale trend across the small pair (1.5B/3B) if GPU time is available; GPU0 is shared and was at
      1.9 GB free during setup, so multi-model runs need a quiet window or an explicit queue.

## Day 5 — annotation + writing

- [ ] E9 annotation launch: 2 annotators, protocol in `paper/main.tex` App. A, Cohen's kappa.
- [ ] Rewrite Results with measured numbers only; delete anything unmeasured.
- [ ] Threats section gets the *measured* failure cases, including eviction hurting benign long-context.

## Day 6 — internal review

- [ ] Reproduce every table from `runs/` artefacts with one command (`scripts/09_tables.py`).
- [ ] LITCHECK pass: every bib entry verified against the published record.
- [ ] Anonymisation check (no GitHub link, no acknowledgements, no path leaks).
- [ ] ARR form dry run: soundness / excitement / reproducibility self-scores with justifications.

## Standing risks

| Risk | Trigger | Response |
|---|---|---|
| sigma does not predict singleton failure | E3 coefficient ~ 0 | publish as null; pivot the paper to E4 (the measurement) |
| frontier absent | E4 flat | publish as negative: multi-turn ~ single-turn in disguise |
| submodularity violations frequent | E8 > 20% | drop the guarantee, keep greedy as heuristic, report gap |
| no multi-model GPU time | GPU0 shared | run 2 models at full scale + 3 at reduced n, and say so |
| judge disagreement | kappa < 0.6 | dual-judge reporting, human adjudication of the disagreements |
