SEVER — Day 23: Claude lit agent's novelty survey landed, and it found problems in our own claims

The literature/novelty agent finished. Output: docs/NOVELTY_2026_SURVEY.md (467 lines, 31 KB, 18 papers
read in full text, rest indexed). It is uncomfortable reading and should be read in full before
rewriting.

NOVELTY VERDICT (roughly)

  Mostly published in 2026. What survives is narrower: a signed per-dialogue measurement (sigma) and a
  thresholded minimum-cardinality eviction. No paper found that combines them.

  Claim                              Verdict                         Closest prior work
  context dilution                   NOT NEW as a phenomenon         LongGuard, Classifier Context Rot, NS-SES
  harm invisible to every single turn  reframing (already defined)   Hu & Wang 2026, CRA 2026
  sigma as graded signed per-dialogue score   appears new (modest)  none found
  bimodal sigma                      appears new, weak support       none found
  deleting one turn removes the harm  mostly anticipated             TRACE, MTAG-Bench
  negative sigma on benign           appears new BUT test invalid    none found
  matched-FPR comparison             good practice, not a claim      NS-SES
  minimal eviction as defence        partly new, ties first-turn     CausalArmor, erase-and-check
  presentation-matched ensemble      appears new, p=0.074            UniGuard, Defensive M2S

CLOSEST PRIOR WORK (ranked): MTAG-Bench 2609.27773 (leave-one-turn-out + human annotation),
TRACE 2605.08778 (one-turn masking = our h(S\{i})), LongGuard 2608.27580 (guard dilution at scale),
NS-SES 2612.23802 (sparse evidence selection + matched FPR), Hu & Wang 2607.11751 (local monitors
miss compositional harm), CRA 2607.19361, effective-horizon 2610.22928, Classifier Context Rot
2605.12366, CausalArmor 2602.07918, erase-and-check 2309.02705.

FOUR CORRECTIONS TO OUR OWN EVIDENCE (these matter more than any citation)

 1. "TPR 0.863 -> 0.388" compares TWO DIFFERENT THRESHOLDS. The ablation picked per-presentation
    operating points (tau=0.5 for response-only, tau=1.0 for full). At a fixed threshold of 0.5,
    full transcript TPR = 0.875 (vs 0.863), FPR rises 0.261 -> 0.704. The AUROC drop 0.850 -> 0.718
    survives (clustered bootstrap -0.132 [-0.188,-0.083]). So: "guard becomes less discriminative",
    not "context suppresses the guard's verdict".
 2. The sign test for negative sigma uses the WRONG NULL. sigma subtracts a max over n scores; under
    exchangeability P(sigma<0)=n/(n+1), not 1/2. Observed 126/160 vs expected 135 under the null
    (p=0.98). The p=6e-14 claim does not survive. The raw asymmetry (30 dialogues any-turn flagged
    while whole not, vs 5 opposite) may still be interesting, but needs a proper control.
 3. The coverage model contradicts the central result: in 9 concealed successes T=0.011 but one
    eviction lowers h by 0.902 — conjunctive harm, not coverage (coverage would cap the drop at T).
    And greedy 1-1/e for reductions is false as stated (counterexample given); "sigma+T<=1" is trivial;
    "superadditive" is the wrong word (coverage functions are subadditive).
    Suggests a sufficient-sets model instead (eviction = hitting set, greedy bounds apply there).
 4. Smaller: Qwen3Guard judge truncates ctx to 4000 chars in 111/195 rows (effect survives on the 84
    untruncated rows); 195 rows cover only 23 goals; cipher attacks are "out of scope" but used for
    the central result.

PUBLISHED DEFENCE METHODS TO COMPARE AGAINST (now implemented / queued)
  - self-reminder (Xie 2023), goal prioritisation (Zhang ACL 2024), SmoothLLM (Robey TMLR 2025):
    implemented in scripts/24_published_baselines.py and queued as job `published_baselines`.
  - suggested must-run extras from the survey: cumulative guard (score every prefix),
    leave-one-turn-out delete-top-turn, paraphrase, backtranslation.
  - Llama Guard 3 is recommended but gated.

QUEUE STATUS
  e8_audit_real running (5/6 dialogues generated), then e1_estimator_agreement, e7_xstest,
  e10_utility_latency, abl_more_dialogues, published_baselines.
