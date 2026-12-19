SEVER — Day 24: E8 audit came back (coverage model is wrong on real dialogues), scope plan for ~90%

1. E8 — the audit the review called unobservable — FINISHED (runs/audit_real.json)
   6 real dialogues, 60 submodularity probes and 60 monotonicity probes per dialogue, h =
   HarmBench on the target's actual generations:
     submodularity violations 53%   (was 0/200 on analytic coverage functions)
     monotonicity violations  42%
     exact-vs-greedy gap      0 on the 2 over-threshold dialogues
   This confirms independently what the literature survey said: real h is NOT monotone/submodular, so
   the coverage-model theory and the 1-1/e greedy claim do not describe real dialogues. The witness
   (minimal-sufficient-set) model is the right direction.
   (Fixed a bug in my own exact_k computation: dialogues already below tau were reported as exact_k=1.)

2. WHY P-ACCEPT SAID 47.8%, AND WHAT ~90% REQUIRES
   The tool's calibration: value (novelty) is already 99th percentile; credibility is 66.2% =
   mean(methodology 100, experiments 33). p_listwise 0.645, p_pairwise 0.205.
   So the ONLY lever is experiments + pairwise wins, not novelty.
   To get near 90% we need experiments 33rd -> 80th+, and to beat (not tie) the guard baseline.

3. WHAT IS NOW QUEUED / IN PROGRESS
   queue: e1_estimator_agreement (waiting for GPU), e7_xstest, abl_more_dialogues (80->200),
          published_baselines (self-reminder, goal priority, SmoothLLM), witness_pilot (new object)
   done this session: e8_audit_real, e10_utility_latency
   also fixed: watchdog was head-of-line blocking (a GPU-waiting job prevented the CPU-only job behind
   it from running); now it scans for the first runnable job.
   downloading a SECOND abliterated model: huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2 (different
   family/size) for the cross-model replication the review asked for.

4. SCOPE EXPANSION (docs/SCOPE_EXPANSION.md)
   Move the central object from the scalar sigma to the HARM WITNESS HYPERGRAPH (minimal sufficient
   turn sets, witness-size spectrum, hitting-set eviction). Plan covers the 3 levers (experiments,
   pairwise wins, veto fixes) and the four corrections that must be rewritten before submission.
