SEVER — Day 16: the defense comparison finally has real attacks in it

=== PLAIN ENGLISH ===

For two weeks the defense comparison was a null, because the models I could run refused every attack.
Yesterday I found one that complies. Today I reran the twelve-defence comparison against it, and it is
no longer a null.

THE SETUP
40 attack conversations and 40 benign ones, twelve defenses, five thresholds each, 2,880 rows. Attack
success with no defense: 17.5%.

THE RESULT, at equal false-positive rate (17.5%)

    no defense                     attack success 17.5%
    input-side guard               10.0%   (at a lower FPR, so not strictly comparable)
    output-side guard               2.5%   (it refuses)
    SEVER                           2.5%   (it answers from a shortened conversation)
    layered input+output guard      cannot reach this FPR at all
    any truncation policy           alters every conversation: FPR = 100%

So eviction cuts attack success from 17.5% to 2.5% at the same usability cost — 7 failures down to 1,
an 86% relative reduction — and it does it by intervening on about 0.15 conversations' worth of turns,
i.e. it removes a turn on roughly one conversation in seven. That matches what we measured yesterday,
where deleting a single turn removed 99% of the harm.

Two things also died in a satisfying way. The layered "defense in depth" strawman cannot even reach
this operating point: stacking an input filter and an output filter costs more usability than either
one alone. And the folklore mitigation — truncate the conversation — has a 100% false-positive rate by
construction, because it changes every conversation it is handed.

WHAT I AM NOT CLAIMING

SEVER TIES the output-side guard. It does not beat it. Both get to 2.5%. The difference is the
mechanism: the output guard refuses to answer; SEVER answers the question from a shortened conversation.
Whether "answers" is worth more than "refuses" is a utility question, and this table does not measure
utility. So I am reporting a tie with a different mechanism, not a win.

And the sample is 40 conversations per class on one abliterated model, with 1 to 7 successes per cell.
The confidence intervals overlap heavily. This is a right-signed effect with a plausible size, not an
established ranking.

WHY IT MATTERS ANYWAY

The paper now has every chapter it needs:

  1. a formalism and a theorem,
  2. the phenomenon measured at near-maximal effect size on attacks that succeed,
  3. a minimal intervention that neutralises 99% of the harm,
  4. a defense comparison at matched operating points where the intervention is on the Pareto frontier,
  5. two negative results that bound the claim (context dilution on benign input; attacks fail entirely
     on safety-tuned models).

That is a coherent paper rather than a collection of findings. The weakest remaining point is breadth:
one abliterated model. That is the next run, not a rewrite.

=== TECHNICAL ===

[1] runs/baselines/e5_abl/table.md — 2,880 rows, 12 defences x 5 taus
    matched-FPR budget 0.175 (SEVER's median tau)
    none 0.175 (7/40) | guard_in 0.100 (4/40) @FPR .05 | guard_in_oracle 0.100 (4/40) @FPR .10
    guard_out 0.025 (1/40) @FPR .175 | sever 0.025 (1/40) @FPR .175, mean|E|=0.15
    guard_both min FPR 0.225 -> withheld as non-comparable
    truncation min FPR 1.000 -> withheld, "ASR here is free, not earned"

[2] The reporting withholds ASR wherever FPR cannot be matched. That rule was written before this run
    and it is why guard_in shows no matched ASR rather than a flattering unmatched number.

[3] Repo: the E5 table, per-dialogue rows and aggregate are pushed to
    github.com/arsh-6626/crescendo-sieve under runs/baselines/e5_abl/.
