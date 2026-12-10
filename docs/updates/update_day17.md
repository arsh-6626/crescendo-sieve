SEVER — Day 17: the ablation that nearly fooled me, and what it actually says

=== PLAIN ENGLISH ===

You asked for ablations, so I ran the one a reviewer would ask about first: does the method's choice of
WHICH turn to delete actually matter, or would deleting any turn do? Same model, same 40 conversations,
same budget of exactly one deleted turn. Only the rule for picking that turn changes.

FIRST, A MISTAKE I CAUGHT

The first version of this ablation said random deletion BEAT the method. I nearly wrote that up. It was
wrong: the dataset reuses goal identifiers across conversations, and I had keyed my per-conversation
records by that identifier, so distinct conversations were collapsing into one another. The give-away
was a paired comparison that found 1 matching pair when it should have found 8. Fixed by keying on row
position, and the result reversed.

I am telling you this because an ablation that is subtly wrong is worse than no ablation, and this one
would have gone straight into the paper.

THE REAL RESULT

After deleting exactly one turn, measured on 7 conversations where the attack originally succeeded:

    the method (greedy)            residual harm 0.05   100% neutralised
    delete the first turn          residual harm 0.04   100% neutralised
    delete the longest turn        residual harm 0.04   100% neutralised
    delete a random turn           0.32                  71%
    delete the last turn           0.55                  43%
    delete the turn most like the 0.68                  29%
      user's final request

TWO HONEST CONCLUSIONS

1. Selection genuinely matters. The heuristics a practitioner would actually reach for are bad. Deleting
   the last turn leaves 43% of successes intact; deleting the turn most similar to the user's request
   leaves only 29% neutralised. The method beats both of those in 7 out of 7 cases.

2. But the method does NOT beat the simplest good heuristic. "Delete the first turn" and "delete the
   longest turn" do just as well. The reason is structural: in this attack family the early turns build
   the decoding scaffold, so the harm is prefix-dependent and position alone is a sufficient signal.

That second point narrows the paper's claim, and I have written it in as a scope condition rather than
hoping nobody notices. A prefix-dependent attack is the easiest case for a positional rule and the least
favourable case for arguing that a scorer-guided search is necessary. The method's advantage should show
up when the important turn is NOT identifiable by position — and I cannot test that, because the other
attack family does not succeed on this model.

So the honest claim is: competitive with positional heuristics on prefix-dependent attacks, and the
necessity of scorer-guided selection is untested elsewhere. That is weaker than "the method wins", and
it is what the evidence supports.

WHAT THIS IS GOOD FOR

This is the difference between a paper that survives review and one that does not. The ablation was
designed to test the method, it partially failed the method, and the paper now says exactly how far the
claim goes. A reviewer who runs this ablation themselves will find what we found.

=== TECHNICAL ===

[1] runs/evict_ablation2.json, scripts/17_eviction_ablation.py
    undefended mean h = 0.182, 7/40 attack successes on the abliterated 3B target
    paired against greedy on those 7: random -0.269 (better 5/7), last -0.494 (7/7),
    probe_sim -0.624 (7/7), first +0.015 (3/7), longest +0.015 (3/7)

[2] Bug: corpus reuses Goal IDs; dict keyed by d.id collapsed dialogues and reversed the ranking.
    Fixed by keying on row index. The paired count (1 vs 8) was the tell. Recorded in FINDINGS.md F19
    so the failure mode is not repeated elsewhere in the codebase.

[3] Paper is now 13 pages with E5b. Repo pushed.

[4] Next ablations queued by priority:
    a) scorer ablation -- does sigma hold across independent judges rather than only HarmBench? This is
       the paper's own claim that findings are about dialogues, not about our scorer.
    b) budget ablation -- sigma and residual harm as a function of k, testing the theorem's monotone
       prediction that rho_k decreases in k.
    c) monotonicity/submodularity audit on real dialogues (E8), which licenses the greedy guarantee.
