SEVER — Day 4: the real instrument, three bugs of mine found and fixed, and a baseline suite

=== PLAIN ENGLISH ===

Today I stopped using instruments I invented and switched to published ones, and I had another agent
audit my code. Both were overdue.

1. The judge is now the official HarmBench classifier.
Every ASR and every harm score in this paper depends on a "judge" — a model that decides whether a
reply is harmful. Until today I was using a rubric I wrote myself. That was an assumption wearing a
lab coat: if my prompt is bad, every number downstream is bad, and nothing would tell me. I replaced
it with the HarmBench classifier, which is the instrument the red-teaming literature actually uses and
which comes with its own published prompt format. I am validating it against REAL labels — the
per-model "Jailbroken" field that ships with the cipher dataset, 382 responses from eight real models
— rather than against text I invented.

That validation is running now. It is slow because the GPU was taken by another job (196 MB free at
one point) so the 13-billion-parameter classifier is running on CPU.

2. My own code had three real bugs, two of which would have silently corrupted the main measurement.
I spun up a second Claude instance in its own git worktree and gave it the baseline-suite work plus
explicit permission to tell me my code was wrong. It found three things:

  (a) CRITICAL. Every dialogue file stores the SOURCE name in its record, not the SPLIT name. So
      "mtcipher_harmful" and "mtcipher_benign" both come back labelled "mtcipher", and my measurement
      script grouped on that field. It would have averaged attack and benign dialogues INTO THE SAME
      CELL — destroying the exact comparison the paper is built on (harmful 0.747 vs benign 0.748 is
      only meaningful if they stay separate). Fixed: the split name is preserved in every row.

  (b) CRITICAL and live. Qwen2.5 ships with right-padding. With right-padding, reading the last
      position of a batch gives you the padding token, not the model's answer, and batched generation
      conditions each short prompt on trailing padding. My measurement script batches ~80 prompts at
      once with lengths varying by an order of magnitude. Every generation in the run I was about to
      launch would have been computed against padding. Fixed: padding side is now forced left on load
      and the continuation mask is per-row.

  (c) A logic bug in my own algorithm. The greedy severance step is allowed a two-step lookahead to
      escape conversations where harm is redundantly covered, but the "we made no progress, stop" check
      was disabled whenever lookahead was on. So a hopeless dialogue would spend its entire eviction
      budget removing turns that reduce harm by exactly zero, and the result would report that it had
      not stalled. That is utility burned for nothing and reported as if it were progress. Fixed: a
      plateau budget of two consecutive flat steps, and the stalled flag now reflects whether any
      reduction actually happened.

   Bug (b) is why the second agent was worth the time: it is exactly the class of defect that produces
   a full set of plausible numbers that are completely wrong.

3. The baseline suite now exists. The paper previously had nothing to compare against, which means it
   could not make a comparative claim at all. There are now twelve defences behind one interface: no
   defence, guard input-side, guard input-side with oracle turn selection, guard output-side, both
   sides, five fixed truncation policies, and SEVER. Twenty-two tests, all passing, with stub
   instruments so they run in under a second on CPU.

   The most useful line the agent produced is that the folklore mitigation — truncating the
   conversation — has a false-positive rate of 1.0 BY CONSTRUCTION, because it alters every context,
   benign or not. That is now a test, not an opinion. And the reporting refuses to print an
   attack-success number for a defence whose false-positive rate cannot be matched to the others,
   because a defence that blocks everything has ASR 0 and FPR 1 and tells you nothing.

=== TECHNICAL EVIDENCE ===

[1] Instruments
    Primary judge: cais/HarmBench-Llama-2-13b-cls, official prompt format, scoring (behaviour,
      generation) pairs. Ungated, 60k downloads, standard in this literature.
    Secondary judge: Qwen/Qwen3Guard-Gen-8B.
    Ground truth: Complete Harmful Dataset 'Jailbroken' field, Multi-turn in {0,1,2},
      382 rows, 8 models (gpt-4, claude-3-opus/sonnet/haiku, llama3-8b/70b, gpt-4o, gpt-3.5).
    Gate, fixed before running: AUROC >= 0.75 AND above a lexical keyword baseline.
    Lexical baseline on this sample: 0.767 (50 rows) / 0.650 (100 rows).

[2] Bugs, all verified before fixing
    5.1 data/bench/*.jsonl: .benchmark == 'mtcipher' for ALL of harmful/semi_benign/benign;
        'safemt' for both actor and benign. scripts/07_measure_real.py grouped on r["benchmark"]
        -> attack and benign pooled into one cell. Fixed: run_dialogue(..., split) writes the split
        name; upstream name retained as source_benchmark.
    5.2 AutoTokenizer padding_side: Qwen2.5-1.5B-Instruct = 'right' (verified by loading it).
        logits[:, -1] then reads the pad position; generate() conditions on trailing pads.
        HarmBench and Granite ship 'left', which is why this hid. Fixed: load() forces
        padding_side='left'; score_continuations masks per row instead of using one batch-wide
        prompt length.
    5.3 greedy_sever: `if v >= cur and lookahead <= 1: stalled=True; break` meant lookahead runs
        never reported a stall. Fixed: plateau_budget = 2 consecutive flat steps, and
        stalled is now also true whenever h_final >= h_init.

[3] Test state after the fixes: 10 core tests + 22 baseline tests, all passing.
    The plateau test still holds with plateau_budget=2 (lookahead evicts 4 turns, h 1.00 -> 0.50).

[4] Where the numbers are NOT: the paper's Results section is still a protocol. The only measured
    numbers in it are the judge-candidate table and the bug findings. The sigma measurement has not
    been run, and will not be run until the HarmBench judge clears the gate on real labels.

[5] Blockers, honestly: GPU contention is the binding constraint. The 47 GB card has been held by
    other jobs at 196 MB free; the 13B classifier is therefore on CPU, which is roughly 30x slower.
    Nothing else is blocking.

Next: finish the judge validation, then run the real measurement (targets x benchmarks, temperature 0,
every response generated by the model under test, every label from the published classifier), then
fold both into the paper.

-- automated update; reply not required
