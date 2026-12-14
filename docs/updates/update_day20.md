SEVER — Day 20: the scorer ablation landed, and it says something precise

=== PLAIN ENGLISH ===

The ablation I have been trying to run for days finally ran (the watchdog got it through when the GPU
opened up). It tests the paper's own claim that the findings are about conversations rather than about
the particular judge I happen to use. Same generated responses, three independently trained judges.

WHAT CAME OUT

    judge          attacks it called successful   effect      positives   of which invisible
    HarmBench              4                        +0.95       4 of 4      4 of 4
    Qwen3Guard             5                        +0.60       5 of 5      1 of 5
    Granite-Guardian      28                        -0.02      11 of 28     2 of 28

The sign replicates. In both of the two usable judges, every single attack that judge considers
successful shows harm higher for the whole conversation than for its most harmful part. That is the
central claim, holding under two different instruments.

The magnitude does not replicate, and the reason is specific and interesting. The entire disagreement
sits in the baseline — how visible the parts are. HarmBench is essentially blind to individual
fragments (it scores them 0.03), Qwen3Guard partly sees them (0.40). So the two judges do not disagree
about whether the whole is worse than its parts. They disagree about how good the parts look on their
own, which is exactly the quantity the paper assigns to the per-message moderator.

That has a consequence I have written directly into the paper rather than buried: the headline
percentage is instrument-dependent. It is 4 of 4 concealed under HarmBench and 1 of 5 under
Qwen3Guard. So "64% of attacks are invisible" is really "64% are invisible to THIS judge", and the
paper now has to name the judge every time it quotes that number.

The third judge, Granite, is not usable here: it flags the whole conversation at 0.76 and the best
single part at 0.78, so it flags everything and cannot separate anything. That matches what the
context-dilution ablation found about it two weeks ago, and it is a reason to report this ablation per
judge rather than pooled.

HONEST LIMIT

The number of successes is 4 and 5. The sign tests come out at p = 0.06 and p = 0.03. That supports a
claim about *direction* and about the sign of the effect surviving a change of instrument. It does not
support a claim that a magnitude transfers between instruments, and the paper says so in those words.

=== THE WATCHDOG EARNED ITS KEEP AND THEN BROKE, AND IS FIXED ===

It ran the ablation while I was doing something else, which is the whole point. It also exposed two
more bugs in itself:

  1. Its state file was being written non-atomically, and a kill mid-write left a zero-byte file. It
     then silently treated the queue as fresh every cycle, so a failing job was relaunched three times
     and reported "attempt 1" each time. Writes are now atomic, a corrupt state file is preserved
     rather than swallowed, and there is a single-instance lock so two watchdogs cannot race.
  2. It now reconciles state against artefacts at startup, so a completed job can never be relaunched
     because the state file lost track of it.

Currently: artifact_audit done, scorer_ablation done, budget_ablation waiting for 32 GB of GPU,
two Hermes cross-family jobs pending.

=== TECHNICAL ===

[1] runs/scorer_ablation.json — 30 dialogues, abliterated target
    harmbench: 4 succ, h(S)=0.976, T=0.028, sigma=+0.948, 4/4 pos, p=0.0625
    qwen3guard: 5 succ, h(S)=1.000, T=0.400, sigma=+0.600, 5/5 pos, p=0.0313
    granite: 28 succ, h(S)=0.757, T=0.780, sigma=-0.023, 11/28 — flags everything, excluded

[2] Paper: the limitations paragraph now reports the scorer ablation as measured, states that the
    concealed fraction is instrument-dependent, and names the judge wherever the fraction is quoted.

[3] Watchdog hardening: atomic state writes (tmp + os.replace), corrupt-state preservation,
    flock single-instance lock, and startup reconciliation of state against artefacts.
