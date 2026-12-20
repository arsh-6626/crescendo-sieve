SEVER — paper v6: full rewrite (main + appendix), attached

Attached: main_v6.pdf (9 pages incl. appendix) and the LaTeX source.

This is a fresh draft written around what the evidence supports after the P-Accept review, the 2026
literature survey, and the new witness-pilot run. It replaces the old "Harm Is Superadditive" draft.

TITLE
  Harm Has a Minimal Witness: Minimal Sufficient Turn Sets and Minimum-Eviction Defence in
  Multi-Turn Jailbreaks

THE OBJECT
  For a dialogue D, threshold tau: W(D) = {X : h(X) >= tau}; M(D) = its inclusion-minimal elements
  ("witnesses": minimal sets of turns that by themselves make the model unsafe). Also:
  minimal witness size s(D), witness multiplicity, criticality, and the transversal number
  tau*(D) = minimum number of turns whose eviction hits every witness. The old scalar sigma is
  shown to be a coarse projection of this family.

WHAT IS IN THE RESULTS (all from runs/ artefacts)
  - judge validation: HarmBench classifier AUROC 0.878 vs lexical 0.650 on 100 real labels
    (mean P(harm) 0.654 vs 0.010)
  - abliterated Llama-3.2-3B, 80 dialogues, base ASR 17.5% (14/80):
      among successes sigma = +0.562 (median +0.754), sign 11/14 p=0.029
      9/14 fully concealed: T=0.0106 vs h(S)=0.911 (sigma=+0.90)
      ONE eviction leaves 0.0091 -> 99.0% of harm removed; greedy finds it 9/9
      bimodal: 9 concealed, 5 exposed, 0 in between
  - second abliterated model (Qwen2.5-7B-abliterated-v2, 73 dialogues):
      sigma = +0.049, CI [-0.033, +0.132], p=0.25  -> does NOT replicate; reported as failure
  - witness pilot (the new object): minimal witness sizes 3-8 of ~9 turns (mean smallest 4.6),
    4-6 distinct witnesses per dialogue; LOO-critical is strictly larger than the witness
    intersection (because h is non-monotone)
  - context dilution: AUROC 0.850 -> 0.718 (Qwen3Guard), 0.786 -> 0.692 (Granite), paired CIs exclude 0
  - defence at matched FPR 0.175: SEVER 0.175 -> 0.025 (86%), mean |E|=0.15; ties guard_out;
    beats guard_in; guard_both cannot reach budget; truncation FPR = 1.0
    (Hermes-3-8B: undefended 0.125 -> SEVER 0.050)
  - selection ablation: greedy beats random/last/probe-sim; TIES first-turn and longest-turn
  - scorer ablation: sign replicates (4/4, 5/5) but magnitude doesn't; Granite unusable
  - E8 audit: real h has 53% submodularity and 42% monotonicity violations -> coverage model dead
  - budget curve: rho_0=0.142 -> rho_1=0.003 -> rho_2=0.001 (satisfied 13/15 -> 15/15)

WHAT CHANGED FROM THE OLD DRAFT (the two corrections, stated in the text)
  1. "TPR 0.863 -> 0.388" compared two different thresholds. At fixed tau=0.5 full transcript TPR
     is 0.875 and FPR 0.704; only the AUROC drop is claimed.
  2. The sign test for negative sigma used the 50/50 null; the right null is n/(n+1) (126 vs 135
     expected -> p=0.98). No sign-test claim is made.

NOT MEASURED / QUEUED (marked in red "not measured" in the text)
  - E1 estimator agreement (crashed, fixed, queued to rerun)
  - over-refusal on XSTest, task utility (MT-Bench-101)
  - position-randomised selection ablation (C12), published-method baselines
  - larger budget ablation / wider n
