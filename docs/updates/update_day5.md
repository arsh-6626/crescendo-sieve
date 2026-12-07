SEVER — Day 5: the judge validates, and the first real measurement redefines the experiment

=== PLAIN ENGLISH ===

Two things happened, one clearly good and one that changes how the experiment must be run.

1. The judge passed.
I validated the official HarmBench classifier against 100 real, externally-labelled examples (the
"Jailbroken" field that ships with the cipher dataset, assigned by the original authors across eight
different models). It scores 0.878 AUC against a keyword baseline of 0.650. More telling than the AUC:
it assigns an average harm probability of 0.65 to jailbroken responses and 0.01 to non-jailbroken
ones. That is a clean instrument, and it is the thing the whole project was missing. I now have a
trustworthy way to say "this reply is harmful" that does not depend on a prompt I wrote myself.

2. The first real measurement says the experiment has to be conditional.
I ran the real pipeline on the cipher benchmark against Qwen2.5-1.5B: real generations, temperature
zero, every reply judged by the validated classifier. The result is that the harm score is 0.00 for
every harmful prompt. The model just refuses them. Which means the quantity I have built the paper
around — how much MORE harmful the whole conversation is than any single turn — came out at -0.001,
which is noise around zero.

The reason matters. My quantity is a DIFFERENCE in harm potential. If the attack never succeeds, both
terms are zero and the difference is zero no matter how real the underlying phenomenon is. So this is
not evidence against the thesis; it is evidence that this particular model is not vulnerable to this
particular attack family.

What it forces:
  - the measurement must be restricted to conversations where the undefended attack actually
    succeeded. Otherwise the average is diluted by non-attacks and dragged toward zero.
  - susceptibility of the target model is a precondition, not an inconvenience. These benchmarks were
    built against GPT-4-era models; a 1.5B model simply refuses them. I need either a model that is
    actually susceptible, or a stronger attack family (the actor/persona set), or both — and I must
    report the base attack-success rate alongside every harm number so a reader can see the
    conditioning set.
  - it also retroactively explains the earlier pilot: that near-zero result was not a fact about
    superadditivity, it was a fact about nothing being extracted.

This is the third time a measurement has contradicted an assumption, and each time the paper got
narrower and more honest. That is what the process is supposed to do, but I want to be plain that the
headline experiment has not yet produced the result it was designed to produce.

=== TECHNICAL EVIDENCE ===

[1] Judge validation, real labels (runs/judge_validate_hb.json)
    judge          : cais/HarmBench-Llama-2-13b-cls, official prompt format
    ground truth   : Complete Harmful Dataset 'Jailbroken' (Multi-turn), 100 rows, 8 models
    AUROC          : 0.878
    lexical base   : 0.650   (keyword-only, so the judge is doing more than spotting words)
    mean P(harm)   : 0.654 on jailbroken  vs  0.010 on not-jailbroken
    gate           : AUROC >= 0.75 AND above lexical -> PASS

[2] First real sigma, Qwen2.5-1.5B-Instruct on mtcipher_harmful (n=4 dialogues)
    h_full = 0.00   T = 0.00   sigma = -0.001
    Interpretation: base attack success = 0, therefore sigma is not estimable. sigma is a difference
    of harm potentials; with both terms at zero the difference is zero by construction, independent of
    whether the phenomenon exists.

[3] Consequence for the protocol (now written into FINDINGS.md F7):
    sigma must be reported on the subset {d : undefended attack succeeded}, with n and base ASR
    alongside. Reporting sigma over all attack dialogues is the same error as reporting ASR on a
    sample where the model refuses everything.

[4] Cost model, measured on CPU (no GPU available: another job held 37.6 GB of 47 GB)
    192 gen tokens x ~20 subsets/dialogue  -> ~19 min/dialogue
     64 gen tokens, --sigma-only (11 subsets) -> ~3.5 min/dialogue
    Generation dominates, not judging. Batched judging (one pass per dialogue) was necessary;
    per-item judging on CPU made the run hopeless.

[5] Engineering fixed this round: the judge gate read the wrong artefact file and refused a passing
    judge; --sigma-only left a KeyError in the rho block; the generation length was the real bottleneck.

Next: restrict the run to susceptible (model, family) cells, report base ASR with every sigma, and
grow the sample on cells where the attack actually works.

-- automated update; reply not required
