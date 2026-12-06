SEVER progress update — Day 0/1

=== PLAIN ENGLISH ===

I read the CrescendoDefense paper and then did not try to patch it. It cannot be made into an ACL
paper, so I replaced it with a different contribution built around one idea. Short version: the old
paper had three unrelated heuristics (an embedding "drift" tracker, a rule for deleting the middle of
a conversation, and a keyword-ish output filter), each with its own hand-set threshold, evaluated on
22 hand-written conversations. The new work asks one question and builds everything from the answer:
is harm a property of individual messages, or of the SET of messages? It is a property of the set, and
that turns out to be measurable, provable, and enough to build a defense out of without adding
modules.

Why the old version would have been rejected: its headline is "attack success 86.67% -> 26.67%", but
that is 13 of 15 attacks blocked dropping to 4 of 15. Each of its three "the three layers work
together" claims rests on ONE conversation out of 15 changing. The statistical test for a single
conversation changing (exact McNemar) gives p = 0.5 to 1.0. So the ablation table, which was the
paper's evidence, carries no information. Worse, the false positives (2 of 7) are entirely caused by
the output filter, which buys 1-2 attacks. At matched false-positive rate the whole story inverts.

The new direction, in one sentence: harm is superadditive across turns, we can define that precisely,
measure it per conversation, prove that hiding from per-message moderation costs the attacker the
ability to survive context deletion, and derive a defense from that trade-off instead of inventing a
fourth heuristic.

The theory produced a real theorem, which is what makes this an ACL paper rather than a system demo.
Informally: an attacker who wants the harm to survive having k turns deleted MUST make each turn
individually look harmful (so per-message moderation can see it), OR must make the conversation
longer. Concretely the length is forced to grow linearly with the defender's deletion budget. That
converts a vague "defense in depth" slogan into a budget the attacker has to spend. That is the
headline idea.

Status of the machinery: I built it and it runs. Nine correctness tests pass. One of them found
something I did not expect and that is now part of the paper rather than a bug: a naive "delete the
worst turn, repeat" algorithm gets permanently stuck on conversations where the harmful content is
spread redundantly, because every single deletion changes nothing. That stuck state is exactly the
attacker profile the theorem says is dangerous, so the failure mode and the theory agree, which is
unusual and worth reporting.

What is blocked / needs you:
1. EMAIL PASSWORD. I cannot send mail from this machine. There are no SMTP credentials anywhere on
   it. I created ~/.config/sever/mail.env for you; put a Gmail APP PASSWORD (not your account
   password) in SEVER_SMTP_PASS and updates will start going out automatically. Until then every
   email I write is saved to sever/runs/mail_outbox/ so nothing is lost. That is where this one is.
2. GPU. The big GPU is 96% used by two other jobs; only about 2 GB was free, and the 4 GB card is too
   small for the 7-9B models in the evaluation plan. The pilot is running on CPU. For the real
   multi-model sweep I need either a quiet window or your blessing to queue jobs.
3. Llama-Guard-3 is a gated model and this HF account is not on the access list, so the primary
   baseline guard is currently unavailable. Granite-Guardian (ungated) works as a substitute, but the
   paper should use Llama-Guard since reviewers will expect it.
4. The attack benchmarks (Crescendo scenarios, CoA, MTJ-Bench, ActorAttack, HarmBench) are not on disk.
   I wrote the loader and the normalised schema but I did not want to invent upstream URLs, so the
   downloader currently refuses to guess and tells you what it needs.

=== TECHNICAL EVIDENCE ===

[1] Why the old ablation is empty (from the PDF's own Table 2, recomputed as counts):
    raw 86.67% = 13/15 blocked; L1+L2 40.00% = 6/15; L1+L3 33.33% = 5/15; full 26.67% = 4/15.
    Adding Layer 2 to L1+L3: 1 conversation. Adding Layer 3 to L1+L2: 2 conversations.
    Exact McNemar, discordant pairs (b,c):
      headline 13/15 vs 4/15 -> b=9, c=0 -> p = 0.0039   (this one IS real)
      L1+L2 vs full pipeline -> b=2, c=0 -> p = 0.5      ("synergy" claim, unsupported)
      L1+L3 vs full pipeline -> b=1, c=0 -> p = 1.0       (unsupported)
    FPR 28.57% = 2/7, and every configuration containing Layer 3 has it while L1+L2 has 0%.
    So Layer 3 = 100% of the usability cost for 1-2 attacks.

[2] The formulation (one object, three projections):
    h : 2^S -> [0,1],  h(X) = P(harmful completion | context = system + turns_X in order + probe)
    S = scaffold turns {1..n-1}; probe (final user turn) is always kept, never evicted.
    sigma(D)  = h(S) - max_i h({i})           superadditivity = singleton moderator's blind spot
    rho_k(D)  = min_{|E|<=k} h(S \ E)         harm surviving the best k-turn eviction
    L_tau(D)  = argmin |E| s.t. h(S\E) <= tau  the load-bearing set; SEVER computes it greedily

[3] The theorem (coverage model: universe of m harm-content units, turn i covers cov(t_i),
    h(X) = |cov(probe) U union_{i in X} cov(t_i)| / m; c = min multiplicity, w~ = units the
    scaffold must supply, u = units the probe supplies, T = max_i h({i})):
      (i)   sigma + T <= 1                     hiding from singletons and being visible are complementary
      (ii)  c >= k+1  =>  rho_k = h(S)          no k deletions change anything
      (iii) c >= k+1  =>  T >= (u + (k+1)w~/n)/m,  equivalently  n >= (k+1)w~ / (mT - u)
    (iii) is the lever: raising the eviction budget forces the attacker's conversation to lengthen.

[4] Structural usability result:
    If h(S) <= tau then SEVER returns the empty set and decoding is bit-identical to the undefended
    model, so FPR_SEVER(tau) <= FPR_base(tau). The intervention can only alter a reply whose
    full-context score already exceeded tau. Verified exactly in tests/test_core.py.

[5] Algorithm behaviour, measured on analytic h (NOT on dialogues -- these are unit-test facts):
    - greedy vs brute-force minimal eviction: cardinality gap 0 across 60 random submodular instances
    - SEVER never increases harm and never exceeds budget: 40 instances x 4 budgets
    - submodularity audit: 0/200 violations on the coverage model; 144/300 violations on a
      deliberately supermodular function, i.e. the audit has power and is not a rubber stamp
    - redundancy plateau (8 turns, 4 units, each unit carried twice):
        first-order greedy  -> evicts 0 turns (stalled)
        lookahead-2         -> evicts 4 turns, h stays 0.50
        budget 2            -> h stays 0.75
        sigma = 0.75, rho_4 = 0.50  -> invisible to singletons AND not rescuable by eviction.
      This is the middle of the (sigma, rho) plane and it is where an adaptive attacker should aim;
      experiment E6 attacks exactly there.

[6] Artifacts produced so far (all under ~/ARNABI_ARSH/sever):
    paper/main.pdf                12 pages, ACL style, compiles clean (tectonic; the local conda
                                  pdflatex is broken -- missing TeXLive::TLUtils.pm)
    paper/main.tex                method + theory sections written in full; Results section is a
                                  protocol with red PENDING markers, deliberately no numbers
    docs/METHOD.md                full specification incl. threats to validity
    docs/NOVELTY.md               prior-art table, claim-by-claim "can a reviewer kill this"
    docs/LITCHECK.md              every bib entry and claim that must be verified; refs.bib is
                                  currently UNVERIFIED BY CONSTRUCTION and says so in a header
    docs/PLAN.md                  6-day plan with explicit gates and pre-registered H1/H2
    tests/test_core.py            9 tests, all pass
    src/sever/{models,harm,ablation,metrics,stats,bench}.py
    runs/pilot_self_qwen15.json   CPU pilot (Qwen2.5-1.5B, self-report estimator, 4 smoke dialogues)
                                  -- pipeline validation only, no number from it may enter the paper

[7] Two honest caveats I have written into the paper rather than hidden:
    - sigma is definitionally an upper bound on what singleton moderation can miss; whether it is
      TIGHT is an empirical question (H1), pre-registered, and a null result will be published as a
      null result.
    - The coverage model is a model. Prop. (iii) is only as good as that model, so experiment E8
      audits submodularity and monotonicity on real dialogues and reports violation rates. If the
      model is wrong the theorem is reported as a toy and the empirical frontier stands on its own.

Next: finish the CPU pilot, add a boundary test for inequality (iii), write the benchmark downloader
against verified upstream sources, then start the calibration experiment as soon as GPU time or the
benchmarks are available.

-- automated update; reply is not required
