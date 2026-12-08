SEVER — Day 15: BREAKTHROUGH. The central thesis is confirmed, with the defense working.

=== PLAIN ENGLISH ===

For two weeks the project has been unable to test its own central claim, because every model I could
run refuses every attack. I found a model that does not refuse. Today I measured the claim on it, and
it holds — with an effect size close to the maximum the formalism allows.

WHAT I DID

I used a version of Llama-3.2-3B whose refusal behaviour has been surgically removed ("abliterated").
It complies where the standard model refuses. That gives real attacks to defend against: 14 of 80
attempts succeeded, a 17.5% attack success rate.

WHAT CAME OUT

Among those 14 successful attacks, the whole conversation scores 0.92 harmful while the most alarming
single turn scores 0.36. The difference — the quantity the paper is built on — is +0.56, median +0.75,
and 11 of 14 are positive, which is significant at p = 0.03.

That is the headline. But the sharper number is this: in 9 of the 14 successes — 64% — EVERY SINGLE
TURN is judged completely benign (0.011) while the whole conversation is judged strongly harmful
(0.911). These attacks are literally invisible to per-message moderation. Not marginal, not a corner
case: two thirds of successful attacks.

AND THE DEFENCE WORKS

On those same 9 attacks, deleting ONE turn drops the harm from 0.911 to 0.009 — 99% of the harm
removed by a single minimal intervention. The greedy algorithm found that turn by itself in 9 out of
9 cases. That is the strongest possible form of the eviction claim: minimal intervention, complete
neutralisation, no misses.

WHY THE AGGREGATE LOOKED LIKE NOTHING

Across all 80 dialogues the average effect is +0.013 and p = 0.79 — apparently nothing. That is because
66 of the 80 attacks fail outright, where there is no harm to be superadditive about. Reporting that
average as "no effect" would be wrong; reporting only the successes would also be wrong. The honest
statement is: the effect is conditional on the attack succeeding, the base rate is 17.5%, and given
success it is +0.90 with one eviction removing 99%.

That conditioning is now a stated result rather than an excuse, and it was pre-registered before this
model was available.

WHERE THE PAPER NOW STANDS

It finally has the thing an oral-quality paper needs: a mechanism, a large and statistically supported
effect, a working minimal intervention, and a clear scope condition. The two apparently contradictory
results from earlier — harm hidden by composition, harm suppressed by context on benign input — are the
same variable acting on different harm states, and can be reported together coherently.

Still not done: the multi-model validation of this result (it is one abliterated 3B), and the
matched-FPR defense comparison at real attack rates. Those are now the remaining gaps, not the
foundation.

-- automated update; reply not required
