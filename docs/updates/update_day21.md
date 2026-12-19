SEVER — Day 21: P-Accept review of the draft for ACL 2027 (47.8% — Borderline Accept)

I ran the P-Accept evaluation tool (https://github.com/mikutyan4/P-Accept) on the current draft.
Because no OpenAI/Anthropic key is available on the box, I added a small CLI adapter so P-Accept can
drive the local `pi` CLI through the commandcode provider (model deepseek/deepseek-v4-pro). The full
PDF report is attached; JSON/markdown are in the repo under runs/paccept/.

HEADLINE

    P(Accept)                    47.8%   (90% CI 28.2% – 67.2%)
    Single-shot committee        39.7%   (90% CI 27.9% – 51.9%)
    ACL base rate                21.5%   → 2.2x lift
    Positioning tier             Borderline Accept

So: right at the venue cutoff. Outcome depends heavily on reviewer assignment and on rebuttal.

WHERE THE DRAFT IS STRONG (percentile vs 6 accepted ACL 2025 peers)

    Novelty          100th percentile   (rank 1 of 7)
    Methodology      100th percentile   (rank 1 of 7)
    Overall          100th percentile   (rank 1 of 7)
    Head-to-head     2 of 3 wins vs accepted ACL 2025 anchors

The evaluator's "champion" line: the formal set-function account (sigma, rho_k, L_tau, the evasion
budget) plus the provable SEVER defence "outweighs its still-pending empirical validation".

WHERE IT IS WEAK (this is the to-do list)

    Experiments          33.3rd percentile (rank 5 of 7)   near cutoff
    Veto Resistance      16.7th percentile (rank 6 of 7)   needs strengthening
    Clarity               0.0th percentile (rank 7 of 7)   needs strengthening

The four top "highest-leverage gaps" it identifies are exactly the scope limits we have been
reporting ourselves:
  1. the central positive-sigma result is on ONE abliterated 3B target and ONE cipher family;
  2. the ASR cells are small (0.025 [0.004,0.129] vs 0.100 [0.040,0.231], overlapping);
  3. greedy eviction ties the "delete first/longest turn" heuristics on this prefix-dependent family;
  4. the concealed fraction is instrument-dependent (4/4 HarmBench vs 1/5 Qwen3Guard).
It also flags two claims as still UNOBSERVABLE: the (sigma, rho_k) frontier (E4) and the estimator
validation (E1).

Two things it caught in our own draft that I had not fixed:
  - a leftover \TODO marker in the E1 protocol, and 13 \PENDING placeholders;
  - "the provided body is truncated in the middle" — our main body is 15 pages against ACL's 8-page
    limit, so the tool cut it at 43k chars (body 43092/51731, appendix 0 chars) and scored clarity
    against a half-read paper.

PROTOCOL CAVEATS (stated in the report itself)
  - run under --token-mode min, i.e. K=6 peer papers and M=1 permutation rather than the standard
    K>=10, M>=3; the report labels this a NON-STANDARD PROTOCOL OVERRIDE.
  - vision disabled (the pi text adapter has no image input), so no page images.
  - peer pool: 6 accepted ACL 2025 long papers from the local catalog (MTSA, MAGNET, CONFETTI, M2S,
    Pixel-Level Reasoning Segmentation, Dynamic Evaluation for Multi-turn Safety). It could not
    confirm tier discrimination ("peer alignment unavailable") because all 6 peers are accepts.

WHAT I WOULD DO NEXT, IN ORDER
  1. Restructure to ACL's 8-page main + appendix; delete the leftover \PENDING/\TODO text or move the
     protocol items into an appendix/limitations section. This is the cheapest large clarity gain.
  2. The queued Hermes cross-family run (waiting on the shared GPU) addresses weakness 1.
  3. More attack successes per cell to narrow the ASR intervals.
  4. Run E1 (estimator validation) and E4 (rho_k frontier) - both listed as unobservable.

Files: runs/paccept/report.{pdf,md,json}, paper/paccept_review_ACL2027.pdf; adapter in P-Accept
src/p_accept/evaluators/cli_adapters.py (PiCLIOfflineEvaluator), validator relaxed to tolerate an
empty descriptive field so one malformed Stage-A response cannot abort the whole cohort.
