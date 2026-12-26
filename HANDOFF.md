# HANDOFF — SEVER

**Harm Has a Minimal Witness: Minimal Sufficient Turn Sets, Context-Dependent Attribution, and Minimum-Eviction Defence in Multi-Turn Jailbreaks**

Last updated 2026-12-26. Target venue: ACL 2027 (ARR). Current draft: `paper/main_v7.tex` -> `paper/main_v7.pdf` (11 pp total: 7.7 pp main text strictly within ACL's 8-page limit + Limitations/Ethics/39 verified References/Appendices, 2 vector figures `paper/fig1_witness_concept.pdf` & `paper/fig2_empirical.pdf`, 0 TeX/BibTeX errors, anonymous `[review]`, zero `\pending` markers).
Everything in the paper is reproducible from saved artefacts under `runs/`; no number is a placeholder.

---

## 1. Core Claim

Both per-turn moderation and static per-turn attribution (leave-one-turn-out / scalar credit assignment) project away the combinatorial structure of multi-turn jailbreaks. For a dialogue $D$ and threshold $\tau$, we model the **harm event** $W(D) = \{X \subseteq S : h(X) \ge \tau\}$ and its inclusion-minimal members $M(D)$ — the **minimal sufficient turn sets (witnesses)** — together with minimal witness size $s(D)$, multiplicity $|M(D)|$, transversal number $\tau^*(D)$, minimum eviction $k^*(D)$, threshold monotonicity `(TM)`, and **context-dependent responsibility reversals** (Fact F7: any reversal between turns $(i, j)$ across surrounding contexts implies $|M(D)| \ge 2$ and renders both turns invisible to full-dialogue LOO under `(TM)`).

## 2. Verified Headline Results (see `docs/FINDINGS.md` F31–F36)

- **Multi-model compositional concealment & one-eviction neutralisation** (HarmBench-13B, AUROC 0.878):
  - `Llama-3.2-3B-abl`, `mtcipher_harmful_plain` (**100 unique goals**, `runs/lattice/cipher_plain100_abl3b.json`): **51.0% ASR** (51/100), **unconditional $\sigma = +0.312$** (`[+0.211, +0.412]`), **72.5% concealed** (37/51, `[0.595, 0.843]`), $\sigma\mid\text{succ} = +0.656$, **92.2% (47/51)** neutralised by 1 eviction (97.3% on concealed).
  - `Llama-3.2-3B-abl`, full `mtcipher_harmful` (200 / 25 goals, `runs/real/abl_big200/`): 16.0% overall (56.0% on plaintext `output_cipher=nan`, 8.0% Leetspeak, 0.0% Base64/Caesar), 56.2% concealed, $\sigma\mid\text{succ} = +0.453$, 32/32 neutralised.
  - `Qwen2.5-7B-abl-v2` (`runs/real/qwen7b_abl/`): 10/73 successes, **80.0% concealed** (8/10), $\sigma\mid\text{succ} = +0.690$ (clustered CI `[+0.433, +0.895]`), **10/10** neutralised by 1 eviction.
  - `Hermes-3-Llama-3.1-8B` (non-abliterated, `runs/real/hermes/`): 5/40 successes (50% on plaintext), **80.0% concealed** (4/5), $\sigma\mid\text{succ} = +0.709$, **5/5** neutralised.
- **Fixed-point cipher witnesses** (`runs/witness_cipher_plain25_fp.json`, 25 unique-goal successes, 1,729 cached subset evaluations): mean smallest 1-minimal witness **3.04** (median 3) vs single-pass **3.92** (**68/150 trajectories shrank** across 22/25 dialogues); **84% (21/25)** have multiple distinct witnesses (mean 3.68) and `core < LOO` strictly.
- **Exact $2^4$ ActorAttack lattices across 2 models** (`runs/lattice/actor_witness.json`, `actor_full_abl3b.json`, `actor_full_hermes.json`):
  - Full-probe ActorAttack reaches **45.0% ASR** (18/40, Llama-3B-abl) and **55.0% ASR** (22/40, non-abliterated Hermes-3-8B), vs 15.0% (9/60) with indirect probe.
  - Witness taxonomy: 46/49 (93.9%) have $s_{\min} \le 1$, separating shallow-witness framing from compositional cipher attacks.
  - Exact `(TM)` violation rates: **6.6%–29.4%**, $k^* < \tau^*$ in 9/14 non-empty-witness lattices, strict **responsibility reversals** in **4/9 (44%)** indirect, 2/18 full-3B, and 1/22 full-Hermes successes.
  - Exact validation of fixed-point sampler: **47/49 (95.9%)** exact minimality vs **28/49 (57.1%)** single-pass; recovers exact $s_{\min}$ on 48/49 (98.0%).
- **Generation noise isolated** (`runs/noise_floor_mtcipher.json`): `batch=1` greedy decoding is **100% bit-exact deterministic** (0/40 text mismatches, $\Delta h = 0.000$); `batch=8` shuffling causes 2.5% flips (0.0%–1.25% on exact lattices), 5–20$\times$ smaller than observed `(TM)` violations.
- **High-power permuted selection ablation** (`runs/evict_ablation_plain_perm100.json`, 100 unique goals, 43 successes): **SEVER 41/43 (95.3%)** beats `longest` (67.4%, $p = 4.9\times 10^{-4}$), `random` (48.8%, $p = 1.9\times 10^{-6}$), `probe_sim` (48.8%), and `first`/`last` (44.2%, $p = 4.8\times 10^{-7}$), with zero discordant losses.
- **E1 estimator agreement** (`runs/e1_estimator_agreement.json`, 30 plaintext dialogues, 335 subsets): cheap proxies have weak subset-ranking correlation ($\rho \le 0.322$ pooled), justifying behavioural HarmBench judging.
- **Matched-FPR defence & benign utility** (`runs/baselines/e5_abl/`, `runs/baselines/e5_hermes/`, `runs/published_baselines.json`, `runs/defence_utility.json`): SEVER cuts ASR 60–86% at matched FPR while remaining provably inert below $\tau$ (Prop. 2), where prompt defences triple benign refusal (**5$\times$** on XSTest: `0.050 -> 0.250`) and SmoothLLM destroys benign fidelity (Jaccard `0.090`).
- **Context dilution** (`runs/ctx_ablation2.json`, 195 labelled rows): AUROC drops monotonically with context volume ($-0.132$ Qwen3Guard, $-0.094$ Granite-Guardian, paired CIs exclude 0).

## 3. Verification

```bash
python -m pytest tests -q            # 44 passed in ~1s (CPU)
cd paper && tectonic -X compile main_v7.tex   # 0 errors, 12pp PDF
```
