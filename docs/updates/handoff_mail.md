SEVER — repository published, handoff attached

REPOSITORY
  https://github.com/arsh-6626/crescendo-sieve

Public, 160 files. Published under the arsh-6626 account as requested.

WHAT IS IN IT

  paper/main.pdf        12-page ACL draft (v0.5). The central result is now the headline.
  HANDOFF.md            the full handoff, attached here as both .md and .pdf
  docs/FINDINGS.md      F1-F17: every measured finding with the artefact that produced it
  docs/METHOD.md        full specification including threats to validity
  docs/NOVELTY.md       prior-art positioning, claim by claim, with "can a reviewer kill this"
  docs/LITCHECK.md      every citation that must be verified before submission
  src/sever/            the set-function core, judges, estimators, 12 baselines
  tests/                32 tests, ~2 seconds, CPU only
  scripts/              data build, judge validation, measurement engine, job queue, mailer
  runs/                 the evidence: aggregate + per-dialogue rows for every measured cell

WHAT IS DELIBERATELY NOT IN IT

  data/bench/*.jsonl   34 MB of derivatives of upstream datasets (tom-gibbs cipher, SafeMTData,
                       XSTest, HarmBench). Redistribution terms are unconfirmed, so the loader and
                       conversion script are published and the data is not. Rebuild with
                       scripts/01b_build_bench.py once the sources are cached.
  runs/mail_outbox/    private email content.
  model weights.

THE RESULT, IN THREE LINES

On a target that can actually be jailbroken (abliterated Llama-3.2-3B), 80 dialogues, 17.5% attack
success: 64% of successful attacks are invisible to per-turn moderation — every individual turn scores
0.011 while the whole conversation scores 0.911. One eviction removes 99.0% of that harm, and greedy
SEVER finds the turn in 9/9 cases. Among successful attacks sigma = +0.562, sign test 11/14, p = 0.029.

The aggregate across all 80 is +0.013 with p = 0.79, because 66 attacks fail. Both numbers are in the
paper with the base rate; reporting only the second would be as misleading as reporting only the first.

WHAT STILL BOUNDS THE CLAIM

It is one abliterated model and one attack family. The defense comparison (E5, twelve baselines at
matched false-positive rate) has only run where attacks fail, so it is currently a null — it has NOT
been rerun against the abliterated target. That is the highest-value remaining experiment and it is a
compute gap, not a design gap.

Every number in the paper traces to an artefact in runs/. Nothing is a placeholder: where a measurement
does not exist, the text says so in red.

-- automated handoff
