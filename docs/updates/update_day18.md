SEVER — Day 18: ablation results, including the one that limits the method, and two that are blocked

=== PLAIN ENGLISH ===

Three ablations came out of this, and I am reporting them in order of what they do to the paper.

1. THE SELECTION ABLATION (done, and it constrains us)
Does SEVER's choice of WHICH turn to delete matter? Same 40 conversations, same one-turn budget.
Beats random (5/7), beats deleting the last turn (7/7), beats deleting the turn most similar to the
user's request (7/7). But it TIES the simplest good heuristic: "delete the first turn" and "delete the
longest turn" do equally well. Reason: in this attack family the early turns build the decoding
scaffold, so the harm is prefix-dependent and position alone is a sufficient signal. Days ago SEVER did
not beat random at all — that was a bug I caught (the dataset reuses goal IDs, so my per-conversation
records were collapsing). Fixed, and the conclusion reversed. Both facts are in the paper.

2. THE DEFENCE COMPARISON (done)
At matched false-positive rate, SEVER cuts attack success from 17.5% to 2.5% — an 86% relative
reduction — with a mean of 0.15 evicted turns. It ties the output-side guard and beats the input-side
guard. It does NOT beat the output guard; it matches it by a different mechanism (it answers from a
shortened conversation instead of refusing), and whether that is worth more is a utility question we
have not measured.

3. TWO BLOCKED ABLATIONS (reported as blocked)
The scorer ablation — recompute the effect under two more judges — is blocked. The Granite judge
SEGFAULTS on CPU: it dies before printing a single score, with no traceback and exit status 0 through a
pipe, so it looks like a silent success. It worked on GPU two weeks ago. Meanwhile the 13B HarmBench
judge needs 24 GB and the GPU has been shared by three to five concurrent jobs for the entire campaign;
free memory has sat between 11 and 20 GB. The budget ablation (how harm falls as you allow k deletions)
also never ran: it needs fresh generations per k, which is the binding cost.

So the paper now says, explicitly: the estimator-agnosticism of the central quantity is asserted by
construction but DEMONSTRATED only for the dilution result, where two independent guards agree. For the
central result there is one instrument. That is a real limitation and it is in the text, not in a
footnote.

=== WHAT THIS ADDS UP TO ===

The paper now has: a formalism, a theorem, the central measurement at near-maximal effect size, a
defence that reduces attack success 86% at matched false-positive rate with minimal intervention, a
selection ablation that partially limits the method, and a clearly-labelled list of ablations that did
not run. The one that still matters most is the scorer ablation, and it is a GPU-contention problem,
not a design problem.

=== TECHNICAL ===

[1] runs/evict_ablation2.json — undefended h=0.182, 7 successes; after one eviction:
    greedy 0.054 (100% neutralised) | first 0.039 (100%) | longest 0.039 (100%) |
    random 0.323 (71%) | last 0.548 (43%) | probe-sim 0.679 (29%)
    paired vs greedy: random -0.269 (5/7), last -0.494 (7/7), probe-sim -0.624 (7/7),
    first +0.015 (3/7), longest +0.015 (3/7)

[2] runs/baselines/e5_abl/table.md — matched FPR 0.175: none 0.175, guard_in 0.100 @FPR .05,
    guard_out 0.025, sever 0.025 (mean|E|=0.15), guard_both min FPR 0.225 (dominated),
    truncation min FPR 1.000 (unavailable)

[3] Blocked: scripts/18_scorer_ablation.py --judges granite segfaults on CPU; generations are cached
    in runs/gen_cache_scorer.json (318 responses) so resuming costs nothing once the GPU is free.

[4] Paper 13pp, HANDOFF.md updated with the ablation table and the CPU-segfault warning, repo pushed.
