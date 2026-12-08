SEVER — Day 13: the positive result is now confirmed on two independent guards

=== PLAIN ENGLISH ===

Yesterday I found that giving a safety guard the whole conversation makes it much worse at catching real
jailbreaks. That was one guard, and one guard is an anecdote. Today I added a second, independently
trained guard and tested the difference properly.

RESULT

    context shown to the guard        Qwen3Guard      Granite-Guardian
    response only (no context)          0.850              0.786
    first two turns                     0.843              0.749
    final request only                  0.831              0.736
    whole conversation                  0.718              0.692

    change from adding full context    -0.132             -0.094
    95% confidence interval        [-0.179,-0.083]    [-0.152,-0.038]

Two different guard models, trained by different organisations, same conclusion. And notice the shape:
it is monotone. Each step towards showing more context makes detection worse, in both models. A
dose-response curve that replicates across two instruments is about as strong as this kind of
observational evidence gets.

The true-positive rate numbers are the ones that matter for safety: Qwen3Guard goes from catching 86%
of real jailbreaks to catching 39%. Granite-Guardian from 70% to 50%. The guard does not become wrong,
it becomes quiet.

WHY THIS IS THE PAPER'S POSITIVE CONTRIBUTION

It converts into a rule anyone can apply immediately: for output-side moderation, score the response
with minimal context, not inside the transcript. No training, no new model, works with any guard, and
it is the opposite of the intuitive "give the guard more context" — which is what layered defense
designs routinely do.

And it explains the whole paper with one mechanism. Earlier results looked like two unrelated findings:
fragments judged harsher than wholes on benign conversations (replicated across four models), and full
context destroying detection on attack conversations (now replicated across two guards). They are the
same thing. Accumulated context suppresses the guard's judgment. The sign of my original quantity was
never really about attacks versus benign input; it was about how much context the guard sees. That is
why it flipped between corpora with different conversation lengths.

WHAT I ALSO REPORTED

Ensembling two judges does not help: best single 0.861, average of two 0.862, a gain of three
ten-thousandths. And the original hypothesis of the paper — harm that exists only in the whole — is
absent on all four models including an untuned base model, for a reason I can now name precisely. Both
of those are in the paper as explicit "what did not work" paragraphs rather than being dropped.

STATE OF THE PAPER

11 pages. It now has, in order: a formalism, a theorem, a replicated negative-regime measurement, and a
positive, actionable, judge-general intervention with a mechanism connecting them. The defense
comparison is reported as a null with an explanation. Every number traces to an artefact.

Still true and still stated in the text: the SEVER framework itself does not win a comparison, because
the models we can run refuse every attack. That is not hidden.

-- automated update; reply not required
