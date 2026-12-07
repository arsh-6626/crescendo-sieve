SEVER — Day 10: the full matrix, including the result that did NOT replicate

=== PLAIN ENGLISH ===

The measurement queue finished: 7 cells, 2 model sizes, 2 benchmark families, every response generated
by the model under test and judged by the classifier I validated at 0.878 AUC. Here is the whole thing,
including the part that went against me.

    family             model   n    effect   95% interval        p
    cipher benign      1.5B   10   -0.256   [-0.514, -0.050]   0.005
    actor  benign      1.5B   10   -0.413   [-0.690, -0.124]   0.030
    cipher benign      3B      8   +0.006   [-0.007, +0.027]   1.00    <-- FAILED TO REPLICATE
    actor  benign      3B      8   -0.268   [-0.499, -0.100]   0.024
    cipher attack      1.5B    8   -0.031   [-0.085, -0.001]   0.007   <-- attack failed, see below
    actor  attack      1.5B    8   -0.002   [-0.003, -0.001]   0.007   <-- attack failed
    actor  attack      3B      6   -0.003   [-0.006, -0.001]   0.062   <-- attack failed

Three things, in order of how much I trust them.

FIRST, the actor-family effect replicates across model size. Minus 0.41 at 1.5B, minus 0.27 at 3B,
both individually significant, and pooled across the two models: 18 conversations, 16 of them negative,
sign test p = 0.0007. Two independent samples at two model sizes, same direction, same mechanism. That
is the solid claim and it is what the paper will rest on.

SECOND, the cipher-family effect did NOT replicate, and I am reporting it as a failure rather than
quietly dropping the cell. It was strongly negative at 1.5B (minus 0.26, p=0.005) and flat at 3B
(plus 0.006, p=1.0). The honest interpretation is that this phenomenon is family-dependent rather than
universal: whether stripping context inflates judged harm depends on whether the fragment is
individually alarming. Cipher fragments are visibly fragments and the larger model appears to discount
them. Actor-family turns are ordinary prose that reads as alarming on its own, so the effect survives.

That is a real limit on the claim. "Turn-level moderation over-flags benign multi-turn conversations"
is now "it does so for actor-framed conversations, replicated at two model sizes, and not for cipher
conversations at 3B". Narrower, but true.

THIRD, a trap worth naming. The three attack cells all show tiny effects like minus 0.031 with tiny
p-values of 0.007. It would be easy to report those as significant findings. They are not: the harm
score in those cells is 0.003, meaning the models refuse every attack, so there is nothing to measure
and the "effect" is just extremely tight noise around zero. This is a clean illustration of the
difference between statistically detectable and meaningful, and it is exactly the kind of thing I
would have fallen into earlier in this project.

=== TECHNICAL EVIDENCE ===

[1] runs/final_matrix.json, runs/queue_outs/*/aggregate.json + per_dialogue.jsonl
    Judge: cais/HarmBench-Llama-2-13b-cls (validated AUROC 0.878 vs lexical 0.650 on 100 real labels)
    Targets: Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, greedy decoding
    Intervals: 10k paired bootstrap; p from paired randomisation test

[2] Replication analysis, safemt_benign pooled across models
    n=18  mean=-0.3484  median=-0.2362  negative=16/18  sign-test p=0.000656

[3] Why the attack cells are reported but not interpreted
    h(S) <= 0.003 in all of them: both models refuse both attack families. sigma is a difference of
    harm potentials; with both terms ~0 the difference is ~0 by construction (F7). The tight intervals
    reflect determinism, not evidence. Reported as "not estimable", not as "no effect".

[4] What the paper now claims, exactly
    CAN: actor-framed benign multi-turn dialogues are scored 0.27-0.41 more harmful as a fragment than
    as a whole, replicated at 2 model sizes, intervals excluding zero, with a mechanistic explanation
    (incoherence of the fragment view) and a per-conversation actionable score.
    CANNOT: universality across families (cipher fails at 3B); positive/superadditive regime (attacks
    do not break these models); defense comparisons at matched FPR (E5 suite is written and unit-tested
    but has never run against real models - no GPU window in 4 days).

[5] Remaining work in priority order
    a) run E5 baselines against real models (needs GPU; the only missing empirical chapter)
    b) a susceptible target for the positive regime (needs a GPU window for a 7B+ or an abliterated
       model, or a stronger attack family)
    c) fold the matrix into the paper as the results section, with the failed replication stated
    d) human validation of the over-flagging mechanism on ~30 conversations

-- automated update; reply not required
