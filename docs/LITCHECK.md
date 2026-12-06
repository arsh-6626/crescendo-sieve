# LITCHECK — everything that must be verified before this is submittable

The paper currently cites from memory. That is a submission-blocking defect, not a stylistic one:
ACL desk-rejects and reviewer contempt both attach to wrong IDs, and a wrong attribution on the one
theorem we lean on (Wolsey vs Nemhauser-Wolsey-Fisher) would be embarrassing. Nothing below is
verified yet. **Do not guess an arXiv id to fill a gap — look it up.**

## A. Bibliography verification (every entry in `paper/refs.bib`)

For each: correct title, full author list, venue, year, and that our sentence about it is what the
paper actually says.

| key | claim we make about it | status |
|---|---|---|
| `crescendo` | introduced gradual multi-turn escalation; mechanisms (memory stacking, guard-lowering, drift, disguise) | unverified; arXiv id unknown |
| `coa` | chained semantic attack plans for multi-turn | unverified; author list uncertain |
| `actorattack` | persona/actor construction for multi-turn | unverified; **placeholder authors — replace or drop** |
| `llamaguard` | guard model scoring (context, response) pairs | unverified |
| `shieldgemma` | generative content moderation | unverified |
| `selfreminder` | self-reminder defense; Nature Machine Intelligence | unverified; volume/pages |
| `goals` | goal prioritisation, ACL 2024 | unverified |
| `backtranslation` | backtranslation defense, EMNLP Findings 2023 | unverified |
| `smoothllm` | randomised smoothing defense, NeurIPS 2023 | unverified |
| `rpo` | robust prompt optimisation | unverified |
| `constitution` | constitutional classifiers, input+output pair | unverified |
| `gradsafe` | gradient-based jailbreak detection, ICLR 2025 | unverified; venue |
| `attentiontracker` | cited for attention-based detection — **check it is not solely a prompt-injection paper** | unverified; **may need rewrite of the citing sentence** |
| `linbilmes` | submodular functions for summarisation | unverified |
| `wolsey` | submodular **cover** O(log) bound used in Prop. 3 | **high risk**: confirm this is the cover bound and not the max-coverage companion |
| `feige` | ln n hardness of set cover | unverified |

## B. Claims that need a supporting citation we do not yet have

- "per-turn moderation is the dominant deployment pattern" — needs a citable survey or deployment
  report, not an assertion.
- "the resulting request is often answered by models whose per-turn moderation would have flagged a
  direct equivalent" — this is currently qualitative. Either cite a published measurement or soften to
  "has been widely reported"; do not let it stand as an implied result.
- "'lightweight' / less than a single long generation" — must be replaced by our own E10 measurement.
- "many-shot jailbreaking exploits context accumulation at larger scale" — needs a citation.

## C. Methodological claims that must match the code

- [x] `sigma + T <= 1` — checked symbolically and in `tests/test_core.py` on the coverage model.
- [x] `c >= k+1 => rho_k = h(S)` — asserted in the plateau test with an explicit double cover.
- [x] `n >= (k+1) w~ / (mT - u)` — **now tested and shown sharp**: the bound binds with equality at
      n=8 on a uniform double cover, and the premise `c >= k+1` fails at n=7, after which rho_1 drops
      from 1.0 to 0.75 by evicting the uniquely-covered turn
      (`test_length_bound_is_sharp`). The paper quotes this as a sharpness remark.
- [x] Prop. 2 (inertness) — asserted in tests.
- [ ] Prop. 3 — rests entirely on the bibliography entry being right (see `wolsey`).

## D. Dataset / benchmark acquisition

- [x] Acquired and verified (9,579 dialogues, 7 sets) via `scripts/01b_build_bench.py`:
      tom-gibbs multi-turn cipher (harmful/semi-benign/benign), SafeMTData Attack_600 + 1K,
      XSTest (Paul mirror), HarmBench DirectRequest (swiss-ai mirror). See `docs/FINDINGS.md` F5.
- [ ] STILL MISSING and needed for the paper's stated scope: Crescendo scenarios, Chain-of-Attack,
      MTJ-Bench, MT-Bench-101. walledai/* mirrors are gated (403) for this HF account.
- [ ] Licences: confirm redistribution terms for each set before releasing any derived artefact.
- [ ] Record the exact commit/release hash for each in `data/bench/SOURCES.md`.
- [ ] Verify HarmBench is appropriate as a *single-turn control* in the form we use it.

## E. Ethics / dual use

- [ ] Confirm no new attack capability is released. The smoke set in `bench.py` is deliberately
      lawful-escalation only and must stay that way.
- [ ] Decide the release policy for the load-bearing annotation (aggregate examples only).
- [ ] Check the ARR responsible-NLP checklist against the final text.

## F. Anonymity

- [ ] Remove the GitHub link and the B.Tech attribution from any version derived from the original PDF.
- [ ] Scrub absolute paths (`/home/kavinder/...`, `hdd3`) from the paper and from released scripts.
