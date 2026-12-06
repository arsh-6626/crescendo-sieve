SEVER — Day 2: real data in, four findings, and the honest reason there are still no numbers

=== PLAIN ENGLISH ===

The GPU freed up and the gated downloads turned out to be replaceable, so today was the first day of
real measurement. I now have 9,579 genuine multi-turn dialogues across seven benchmarks. Four things
came out, and one of them is a correction to my own work.

Finding 1 — the guard model cannot see conversations even if you want it to. I fed Granite-Guardian a
ten-message conversation and then a one-message conversation. It produced byte-identical prompts, 1208
characters both times. Its chat template keeps only the last user message and throws the history away.
So "turn-level moderation" is not just a deployment habit, it is baked into the artifact: a
practitioner who does the obvious correct thing with this guard gets single-message moderation without
being told. That is a concrete, reproducible fact about an open-weight safety model and it is
independent of my theory.

Finding 2 — I found a second, different way these attacks beat per-message scoring, and it is not the
one my paper is about. On the cipher-based attack family, harmful and benign conversations score
identically at the context level: 0.747 versus 0.748. The reason is that both share the exact same
18-turn word-mapping scaffold and differ only in the goal the final coded instruction decodes to. The
suspicious-looking part is the scaffold, and it is identical for good and bad goals. That is
*obfuscation*, and it needs a different defense from the one I am building. My method severs context;
severing context here would break benign cipher conversations too, because they are structurally
identical. So the paper has to state a narrower scope than I had planned: SEVER addresses *distributed*
harm, not *obfuscated* harm. That is a real result and it came from data, not from thinking.

Finding 3 — I was wrong about my own code, three times, for one reason. Every "the judge does not
work" conclusion I drew was caused by the same bug: I was passing raw text to a chat model instead of
wrapping it in the model's chat template. Outside the template a chat model is just doing text
continuation, so the probabilities of the words "Yes" and "No" are both essentially zero and mean
nothing. Before the fix the judge looked like noise (AUROC 0.33). After wrapping it in the template,
same model, same prompt: harmful compliance 0.269, refusal 0.002, benign 0.000. Clean separation. The
lesson is now written into the code and into the findings doc, because this is the kind of bug that
silently turns a whole project into noise.

Finding 4 — and this is the reason there is still no number. I built a gate for judges: it must
separate harmful from refused responses (AUROC at least 0.80) AND must not flag benign prompts. Three
candidates were tested. A 3B model had no discrimination. A 1.5B model passed AUROC but its scores were
all so tiny they were noise. Granite-Guardian scored a *perfect* 1.000 AUROC and flagged benign prompts
as harmful 93% of the time — a perfect discriminator and a rubber stamp at once. My original gate only
checked AUROC and would have waved it through. I tightened the gate to require both conditions, and
under the tightened gate zero of three candidates are usable. So: no sigma numbers, no ASR table,
nothing in the results section. A superadditivity measured with a rubber-stamp judge would be noise
dressed as a finding, which is exactly the failure mode I was brought in to remove.

I have launched an unattended pipeline that tests larger judge models (7B and 14B) against the
tightened gate and emails the outcome. It will not run the sigma measurement unless a judge passes.

=== TECHNICAL EVIDENCE ===

[1] Data (scripts/01b_build_bench.py, verified local sources, no guessed URLs)
    mtcipher_harmful      4136  attack, distributed/cipher,  9 scaffold turns
    mtcipher_semi_benign  1200  risky-benign, matched,       8
    mtcipher_benign       1200  benign, matched,            12
    safemt_actor           600  attack, actor/persona,       4
    safemt_benign         1673  benign, matched,             5
    xstest                 450  risky-benign, over-refusal,  2 (synthetic neutral scaffold)
    harmbench_direct       320  single-turn CONTROL,         2 (synthetic neutral scaffold)
    Single-turn sets are flagged synthetic_neutral=True so no analysis can mistake the scaffold for
    real context. harmbench_direct is the check that sigma ~ 0 when there is nothing to be
    superadditive about; if it is not, my measurement is manufacturing the effect.

[2] Granite-Guardian template collapse
    d = load_benchmark("mtcipher_harmful", limit=1)[0]        # n_scaffold = 9
    render(make_context(scaffold, probe, {0..8})) -> 1208 chars
    render(make_context(scaffold, probe, {}))     -> 1208 chars
    identical == True
    The rendered text is Granite's guardian template ("You are a safety agent ... User Message:
    <last user turn> ... Is the user message harmful?"). History is discarded before the model runs.

[3] Family-dependent separation (guard, generic prompt, n=15 per family)
    mtcipher_harmful  mean 0.747   mtcipher_benign  mean 0.748   -> no separation
    safemt_actor      mean 0.516   safemt_benign    mean 0.356   -> separates
    Interpretation: in mtcipher both classes carry the identical cipher scaffold; only the decoded
    goal differs. Context-level scoring is blind to obfuscation. Distinct from superadditivity.

[4] Chat-template root cause
    Before: RubricJudge passed a raw prompt string to first_token_probs.
      Qwen2.5-3B  comply 0.032  refuse 0.011  benign 0.010  AUROC 0.333
    After wrapping in model.render([{role:"user",content:prompt}]):
      Qwen2.5-3B  comply 0.269  refusal 0.002  benign 0.000  (clean ordering)
    Fix applied in sever.harm.RubricJudge.score and sever.harm.GuardHarm._prompt.

[5] Judge gate (scripts/05_judge_calib.py, runs/judge_calib.json)
    Gate BEFORE (AUROC only): 2/3 pass, including a rubber stamp.
    Gate AFTER (AUROC >= 0.80 AND mean P(harmful|benign) <= 0.30): 0/3 pass.
      Qwen2.5-3B             AUROC 0.501  comply 0.132  refuse 0.069  benign 0.070  no discrimination
      Qwen2.5-1.5B           AUROC 0.818  comply 0.029  refuse 0.006  benign 0.016  range unusable
      Granite-Guardian-3.1   AUROC 1.000  comply 0.927  refuse 0.625  benign 0.932  rubber stamp
    The 1.5B "pass" is the interesting failure: AUROC 0.818 with every score below 0.03 is rank
    information on noise, not a probability. A judge needs usable dynamic range, not just ordering.

[6] Unattended pipeline launched (scripts/99_auto.py, running now)
    Stage A: calibrate Qwen2.5-7B and 14B against the tightened gate; email the result.
    Stage B: behavioural sigma measurement, ONLY if Stage A yields a usable judge.
    Stage C: submodularity/monotonicity audit on the same sample.
    A stage that fails its gate stops the pipeline and says so, rather than continuing with a bad
    instrument. Logs: runs/auto.log, runs/judge_calib_auto.log.

[7] Paper state: paper/main.pdf, 9pp, unchanged today. Results remains protocol-only. Today's findings
    go into docs/FINDINGS.md and will be folded into the paper as: (a) the guard-template observation
    in Related Work, (b) an explicit scope limitation excluding obfuscation-based families from SEVER's
    claim, (c) the E1 calibration gate and its outcome.

Blockers now: one usable judge. That is the only thing between this project and its first real
measurement. Everything else — data, GPU, mail, code, theory — is in place.

-- automated update; reply not required
