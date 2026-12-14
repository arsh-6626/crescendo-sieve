SEVER — Day 19: a sharper result from data I already had, and the watchdog is running

=== PLAIN ENGLISH ===

No new GPU was needed today. I went back through the 80 dialogues already measured and found something
cleaner than the average I had been reporting.

THE FINDING: IT IS NOT A SPREAD, IT IS A SPLIT

I had been reporting sigma = +0.56 across the 14 successful attacks. Looking at the individual values,
they are not spread out around that average at all. They fall into two groups with nothing in between:

    every single turn looks benign, whole looks harmful :  9 attacks   (sigma +0.90)
    anything in between                                 :  0 attacks
    the payload is plainly visible in one turn          :  5 attacks   (sigma -0.05)

So an attack either hides its harmful content across the conversation completely, or it does not hide
it at all. There is no partial case. That is a much stronger statement than an average: compositional
concealment is a discrete property, not a sliding scale. And it means the number worth quoting is the
fraction in the hidden group — 9 of 14, which is 64% with a 95% interval of 39% to 84% — not the mean.

I also found the explanation for something that bothered me. The selection ablation (day 17) showed the
method ties "just delete the first turn". Looking at which turn the method actually picks across those
14 attacks: 0, 0, 0, 0, 1, 1, 2, 4, 4, 6, 6, 7, 8, 10. It picks the first turn only 4 times out of 14,
so it is NOT secretly doing the trivial thing. The real explanation is that in this attack family every
turn carries a distinct piece of the puzzle, so the set of "turns that break it" is most of the
conversation. Removing any one of them works. The method finds one; "delete the first turn" happens to
be one too. The difficulty is not choosing among them, it is identifying the set when it is small and
not obvious — and that case we still cannot test.

THE WATCHDOG

It is alive and it works. It ran a reproducibility audit on the CPU, reported the result by email, saw
the GPU had freed up, and launched the judge ablation by itself. It also found two broken references in
my own write-ups, which is exactly what I built it for.

Two bugs it caught in itself, both now fixed:
  - a job that ran out of GPU memory was reported as "still running" for over an hour, because its
    process ID had been reused by an unrelated program;
  - my scripts free the GPU model cache but not always the live reference to the model, so the target
    and the judge were sitting on the card together and running out of memory.

THE PAPER

Now renders correctly. It had been laid out in ACL's two-column format with tables sized for full page
width, so tables were running off the right edge. All result tables now span both columns, and there
are no overfull warnings left. 15 pages.

=== TECHNICAL ===

[1] Bimodality, from runs/real/abl_big/per_dialogue.jsonl (no new generation):
    successes n=14; T<0.1 -> n=9, h(S)=0.911, sigma=+0.901; 0.1<=T<0.9 -> n=0; T>=0.9 -> n=5,
    h(S)=0.948, sigma=-0.047. Concealed fraction 9/14 = 0.643, Wilson 95% CI [0.388, 0.837].

[2] Eviction indices across successes: [0,0,0,0,1,1,2,4,4,6,6,7,8,10]; mean relative position 0.35;
    first-turn picks 4/14. Consistent with F19's tie because coverage multiplicity c=1 makes the
    load-bearing set nearly the whole scaffold.

[3] Watchdog (scripts/99_watchdog.py): resumable state, GPU-memory gating, per-transition email,
    artefact-based completion (exit status never trusted), pid-reuse guard via /proc cmdline.
    Queue: artifact_audit DONE; scorer_ablation waiting (needs 26 GB); budget_ablation,
    hermes_crossfamily, e5_hermes pending.

[4] Artifact audit (scripts/20_artifact_audit.py): 25 references across 24 docs, 23 present,
    2 stale — runs/auto.log (empty) and runs/real/d_real/ (never created, because the watcher's
    launch was refused by the judge gate at the time). Both are stale references, not missing results;
    no claim depends on them.

[5] Paper: all result tables promoted to table* for ACL two-column; long \texttt strings given
    \allowbreak points. 15 pages, no overfull warnings.
