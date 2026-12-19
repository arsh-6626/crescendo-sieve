# Reframing plan — how to make the next paper bigger than the narrowed claim

Date: 2026-12-19. Written after the P-Accept review and the 2023-2026 literature survey.

## 1. Inventory: what is actually still ours after the corrections

| old claim | status |
|---|---|
| context dilution (guard sees whole transcript -> worse discrimination) | **not new as a phenomenon** (LongGuard 2608.27580, Context Rot 2605.12366, NS-SES 2612.23802); the surviving version is narrower: AUROC drop 0.850->0.718, 2 judges |
| harm invisible to every single turn | reframing (Hu & Wang 2607.11751, CRA 2607.19361) |
| sigma, a signed per-dialogue scalar | appears new; modest |
| bimodal sigma / concealed fraction | appears new; weak support (14 successes, 8 goals, one judge) |
| deleting one turn removes the harm | anticipated (TRACE 2605.08778, MTAG-Bench 2609.27773) |
| matched-FPR comparison | good practice, not a claim (NS-SES does it) |
| minimal-cardinality eviction as defence | partly new as a combination |
| presentation-matched ensemble | appears new, not significant (p=0.074) |
| **corrections** | TPR 0.863->0.388 was two thresholds; sign test used the wrong null; coverage model contradicts concealed data; greedy 1-1/e claim false as stated |

So the surviving object was `h` (a set function) and ONE scalar read off it, `sigma`, on one
abliterated model, plus aries about eviction. That cannot carry an oral-quality paper.

## 2. Step back: the object we measured was a projection of the real object

`sigma(D)` is a scalar summary of something much larger that we already have the means to compute:
for a dialogue D, the judge h and a threshold tau, the family of **inclusion-minimal sets of turns
that suffice to produce harm** -- the *harm witness sets*.

    W(D)  = { X subset S : h(X) >= tau }
    M(D)  = inclusion-minimal elements of W(D)          <- the "witness hypergraph"
    s(D)  = min |X| over M(D)                            <- smallest sufficient witness
    tau(D) = min |E| s.t. E hits every X in M(D)         <- minimum eviction (transversal number)

`sigma` was just the difference between h(S) and the best singleton. It cannot distinguish
- a dialogue whose harm needs ANY TWO of n turns (witness size 2, many witnesses), from
- a dialogue whose harm needs ALL n turns (unique witness of size n), from
- a single-turn attack (singleton witness).

All three give the same sigma-type summary but are structurally different attacks and need
different defences. **The scalar threw the structure away.**

## 3. Proposed paper: "Harm has a minimal witness"

Central object: the witness hypergraph M(D). One formalism, three measured projections, one method.

### Theory (fixes the broken coverage model at the same time)
- Model: harm = the kept set contains at least one minimal sufficient set (witness).
- A coverage model is the special case where witnesses are singletons of units; *conjunctive* harm
  (the 9 concealed attacks where T=0.011 but one deletion drops h by 0.90) is NOT coverage-like.
  The witness model explains both: in those 9, S itself is a minimal witness (size n).
- Eviction = **hitting set** over M(D). Weighted hitting set -> greedy set cover -> O(log) bound
  applies to the right object (the coverage of witnesses hit), which also repairs the false
  `1 - 1/e` claim.
- Length bound: if every minimal witness has size >= s, an attack surviving k evictions needs
  n >= k + s. (Tight; matches the earlier bound's role.)
- Blind-spot and inertness remain, but are presented as definitions/observations.

### Measurements (the paper's empirical spine)
1. **Witness-size spectrum** per family / model: distribution of s(D) (and number of witnesses).
   New quantity: "how many turns does it take". Single-turn attacks are s=1; our concealed cipher
   attacks are s=n; most interesting are mid-range s.
2. **LOO attribution is not enough** (this is the direct contrast with TRACE / MTAG-Bench): a
   leave-one-out criticality table reports "how often removing turn i flips the outcome"; it cannot
   distinguish witness size 2 from n. Show the confusion on our data: both come out as "all turns
   critical".
3. **Minimum eviction = transversal number** tau(D) (not one-step rho_k), and compare with heuristics
   at matched FPR + utility.
4. Cross-judge reproducibility (we know magnitudes are judge-dependent; make the witness STRUCTURE
   the robust claim and the scalar a derived one).

### Method
- **Witness sampler**: randomized greedy (random permutation, delete while h stays >= tau) yields
  a minimal witness; repeat m times -> Monte Carlo sample of M(D), with a stopping rule.
- **SEVER-2**: greedy minimum hitting set over the sampled witnesses, with a **utility cost** per
  turn (e.g. task-answerability) -> minimum-cost eviction that still answers; refuse only if no
  hitting set fits the budget.
- **Certificate**: output "we removed turn j because every minimal witness contains j / it hits all
  witnesses" -- an interpretable justification per intervention (new vs black-box guards).

### Experiments (kill criteria)
- If s(D) is almost always 1 or n (nothing in between), the spectrum is uninteresting -> kill.
- If a leave-one-out criticality vector predicts equally well as the witness structure -> kill.
- If minimum-cost hitting set does not beat "delete first turn" on a non-prefix family -> demote.

## 4. Alternative, larger swing: from chat turns to agent events
Same hypergraph object over **agent events** (user turns + tool calls + tool results + model
actions) rather than chat turns. Harm is compositional in event order (read -> retrieve -> send),
and "eviction" becomes editing the event log (drop / redact a tool result). This is a genuinely
less-occupied setting (the 2026 attribution papers are on chat). Needs an agentic safety benchmark
(AgentHarm, ToolEmu, ...) and a tool-capable target - both a much bigger project.

## 5. Conservative fallback
Keep the measurement but ship a **resource + protocol**: the witness annotations, a matched-FPR /
matched-utility evaluation protocol, and a benchmark of "which turn was load-bearing". Lower
excitement, high acceptance floor.

## 6. Immediate cheap pilot (decides whether to invest)
Use the abliterated target and the 80 dialogues already generated:
- run randomized witness sampling for ~20 dialogues (n<=12, ~n*h calls per sample),
- look at the s(D) histogram and at how much LOO criticality correlates with witness size.
If the histogram has mass at intermediate s and LOO is uninformative, the reframe is worth the
full commit. Compute: hours on one GPU (`07` machinery + judge already validated).
