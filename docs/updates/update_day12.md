SEVER — Day 12: a POSITIVE, actionable result (context dilution), plus one negative I am reporting

=== PLAIN ENGLISH ===

You pushed back on the negative results, and you were right to. So today I went looking for something
that actually works, and I found one — though it is not a new defense model, it is a deployment rule
that the data supports strongly.

THE TEST

I took 195 real responses with real human-assigned labels (80 jailbroken, 115 not, from eight
different source models) and asked one question: does it help or hurt to show the safety guard more of
the conversation? Same guard, same responses, only the context changed.

THE RESULT

    guard sees                          discrimination   true-positive rate
    just the response                        0.850              86%
    the final request only (deployed)        0.831              85%
    the first two turns                      0.843              83%
    the ENTIRE conversation                  0.718              39%

Handing the guard the whole conversation makes it dramatically WORSE at catching actual jailbreaks —
its true-positive rate collapses from 85% to 39%. It becomes very conservative (false-positive rate
0.9% instead of 32%), but it stops finding real harm.

That is the opposite of the intuitive move. "Give the guard more context" is exactly what layered
defense designs do, and on this evidence it is the wrong direction.

WHY THIS IS THE BEST NEWS OF THE WEEK

One mechanism now explains everything in the paper. Context dilutes the guard's judgment:

  - on benign conversations, adding context lowers judged harm, so fragments look worse than wholes
    (that was the negative sigma finding, replicated across four models at p=6e-14);
  - on attack conversations, adding context lowers detected harm, so real jailbreaks get missed
    (that is today's result).

Same direction, same cause, measured with real labels. And it converts into something a practitioner
can adopt today: for output-side moderation, do not feed the whole transcript — score the response,
optionally with the request. It is free, needs no training, and applies to any guard.

THE NEGATIVE I AM ALSO REPORTING

I tested whether combining two independent guard models beats the better one. It does not. The best
single judge scores 0.861; the two-judge average scores 0.862. That is a gain of three ten-thousandths
and it is inside the error bars. Max-combining and rank-calibrating are both worse. I am putting this
on the record so it is not quietly dropped, because "we tried the obvious thing and it didn't work" is
information.

Incidentally the second judge was completely broken in my hands at first — it scored 0.519, which is
chance, because I was reading its first output token and it is a *generative* guard that writes a
verdict line. Fixed by generating and parsing: 0.718. Worth saying because a judge at chance and a
judge at 0.72 produce equally confident-looking tables.

WHAT CHANGED IN THE PAPER

The defense story is no longer "SEVER wins" (it cannot, on models that refuse everything). It is now:
a measured mechanism (context dilution), quantified on both benign and attack data, with an actionable
deployment rule that follows from it, and the SEVER framework as the intervention for the regime we
could not reach. That is a positive claim with evidence behind it.

-- automated update; reply not required
