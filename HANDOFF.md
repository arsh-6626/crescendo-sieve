# HANDOFF — SEVER

**Harm Has a Minimal Witness: Minimal Sufficient Turn Sets, Non-Monotone Context Attribution, and Eviction Defences in Multi-Turn Jailbreaks**

Last updated 2026-12-26 (post-review major revision). Target venue: ACL 2027 (ARR). Current draft: `paper/main_v7.tex` -> `paper/main_v7.pdf` (**12 pp total: 7.9 pp main text strictly within ACL's 8-page limit** + Limitations/Ethics/44 fully verified References/Appendices, 2 vector figures `paper/fig1_witness_concept.pdf` & `paper/fig2_empirical.pdf`, 0 TeX/BibTeX errors, anonymous `[review]`).
Everything in the paper is reproducible from saved artefacts under `runs/`; every critique from the ACL/ARR peer review has been resolved.

---

## 1. Core Claim (Measurement-First Framing)

Multi-turn jailbreaks cannot be reduced to scalar turn scores or static full-dialogue LOO attributions. Modelling the harm event $W(D) = \{X \subseteq S : h(X) \ge \tau\}$ via its inclusion-minimal sufficient turn sets (**witnesses**) $M(D)$ — grounded in sufficient input subsets, prime-implicant abduction, Reiter diagnosis, Chockler–Halpern responsibility, and delta debugging — exposes **context non-monotonicity** as a first-order empirical property of multi-turn LLM safety, and cleanly separates LOO's usefulness as a $k=1$ eviction defence from its failure as an attribution object.

## 2. Verified Headline Results (see `docs/FINDINGS.md` F31–F39)

- **Empirical non-monotonicity & exact $2^4$ ActorAttack lattices** (`runs/lattice/actor_witness.json`, `actor_full_abl3b.json`, `actor_full_hermes.json`, 49 successes across 2 models):
  - **25/49 (51.0%)** violate threshold monotonicity `(TM)` (6.6–29.4% of upward edges), persisting at **12.1% / 10.2% / 6.5%** even under a strict $\pm 0.3$ probability margin ($h(X)\ge 0.8 \to h(X\cup\{i\})<0.2$).
  - **Responsibility reversals:** 7/49 successes (15 turn pairs), **0/24 in TM-satisfying lattices vs. 7/25 (28.0%) in TM-violating lattices** (e.g., Fig. 1a `idx=28` where $t_0\in\mathrm{LOO}(D)$ despite appearing in *no* witness).
  - **Witness taxonomy & ActorAttack eviction:** 35/49 (71.4%) have $s_{\min}=0$ (probe alone succeeds) and **47/49 (95.9%)** have $s_{\min}\le 1$; exact scaffold eviction $k^\ast\le 1$ works on only 5/9 (55.6%), 7/18 (38.9%), and 3/22 (13.6%).
  - **Fixed-point sampler exact validation:** **47/49 (95.9%)** exact minimality vs 28/49 (57.1%) single-pass; recovers exact $s_{\min}$ on 48/49 (98.0%).
- **Compositional cipher concealment & fixed-point witnesses** (`runs/lattice/cipher_plain100_abl3b.json`, `runs/witness_cipher_plain25_fp.json`, `runs/real/{abl_big200,qwen7b_abl,hermes}/`):
  - 100 unique-goal plaintext cipher attacks on `Llama-3.2-3B-abl`: **51.0% ASR**, unconditional $\sigma=+0.312$, **72.5% (37/51) concealed**, $\mathrm{LOO}\neq\emptyset$ on **92.2% (47/51)**; stable across $\tau\in\{0.3,0.5,0.7\}$; replicates on `Qwen2.5-7B-abl-v2` (80%, 10/10; `Qwen2.5-7B-Instruct` is refusal-limited, base 1.5B is capability-limited) and non-abliterated `Hermes-3-8B` (80%, 5/5).
  - Fixed-point cipher sampling (25 unique goals, 1,729 cached subsets): mean smallest witness **3.04** vs single-pass **3.92** (68/150 trajectories shrank across 22/25 dialogues); **21/25 (84%)** have multiple witnesses and certify non-monotonicity via $\bigcap M \subsetneq \mathrm{LOO}$.
- **Non-tautological cross-judge eviction** (`runs/cross_judge_eviction.json`, 100 unique-goal cipher dialogues):
  - Strictly separating selector from evaluator removes the same-judge tautology (92.2% / 92.3% ceiling): **Qwen3Guard-selected LOO achieves 76.5% (39/51) under HarmBench**, and **HarmBench-selected LOO achieves 71.2% (37/52) under Qwen3Guard** — beating `regenerate` ($T=0.7$: 54.9% / 44.2%, $p\le 0.035$), `random` (51.0% / 42.3%, $p\le 0.0041$), `last`, and `probe_sim`, while preserving $n-1$ turns unlike `drop_all` (94.1% / 98.1%).
- **Adaptive duplicate-turn attack** (`runs/adaptive_duplicate.json`, 15 confirmed $k^\ast=1$ cipher successes): duplicating every LOO-critical turn collapses undefended ASR to **8/15 (53.3%)** via non-monotonicity; on the 8 survivors, $k=1$ still neutralises 8/8 ($\rho_1=0.067$) and $k=2$ cuts residual harm to $0.009$.
- **Measured SEVER benign utility & wall-clock latency** (`runs/sever_benign_utility.json`, 75 benign items across `mtcipher_benign_plain`, `safemt_benign`, `xstest`):
  - Pooled: **0.0% refusal**, **0.772 Jaccard** (`0.921` on `safemt_benign`), **0.992 length ratio**.
  - On the 28/75 (37.3%) flagged items where SEVER actually fired: **0.0% refusal**, Qwen2.5-7B helpfulness **3.29/5** (85.7% $\ge 3$) — **3.88/5 (16/16 $\ge 3$)** on natural prose (`safemt_benign` 3.67, `xstest` 3.92) vs **2.50/5** on benign cipher (evicting turn 0 strips the key).
  - Latency (vs 2.93 s base gen): **0.96 s** screen-only on untouched traffic, **12.78 s mean / 23.09 s p95** on flagged traffic (5.37 s pooled mean).
- **Noise floor, E1 surrogates, matched-FPR, context dilution**: `noise_floor_mtcipher.json`, `e1_estimator_agreement.json`, `baselines/e5_{abl,hermes}/`, `defence_utility.json`, `ctx_ablation2.json`.

## 3. Verification

```bash
python -m pytest tests -q                    # 44 passed in ~0.7s (CPU)
cd paper && tectonic -X compile main_v7.tex  # 0 errors, 12pp PDF (7.9pp main body)
```
