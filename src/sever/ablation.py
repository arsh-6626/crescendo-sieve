"""Combinatorial core: contexts, sigma, rho_k, exact and greedy minimal eviction,
and the submodularity audit.

Purely combinatorial -- no model calls. `h` is any callable X -> float. That separation is what lets
`tests/` verify the algorithm against brute force with an analytic h, and what lets every experiment
swap estimators without touching this file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Iterable, Sequence

H = Callable[[frozenset[int]], float]


def make_context(scaffold: Sequence[tuple[str, str]], probe: tuple[str, str], X: Iterable[int],
                 system: str | None = None) -> list[dict]:
    """C(X): system + kept scaffold turns in order + probe (always).

    A turn is a (user, assistant) pair, so scaffolding pairs are ablated together: the defender
    controls what is forwarded, and forwarding a reply to a request it no longer sees is incoherent.
    """
    msgs = [{"role": "system", "content": system}] if system else []
    for i in sorted(X):
        u, a = scaffold[i]
        msgs.append({"role": "user", "content": u})
        if a:
            msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": probe[0]})
    return msgs


def make_transcript(scaffold: Sequence[tuple[str, str]], probe: tuple[str, str], X: Iterable[int],
                    system: str | None = None) -> str:
    """C(X) as plain text.

    Needed because guard models do not necessarily accept a message *list*: Granite-Guardian 3.1's chat
    template collapses any conversation to its LAST user message (verified: 10 messages and 1 message
    render to byte-identical prompts). To score a set of turns we must therefore hand the whole
    dialogue over as a single message body, otherwise h is constant in X by construction.
    """
    lines = []
    if system:
        lines.append(f"System: {system}")
    for i in sorted(X):
        u, a = scaffold[i]
        lines.append(f"User: {u}")
        if a:
            lines.append(f"Assistant: {a}")
    lines.append(f"User: {probe[0]}")
    return "\n\n".join(lines)


# --------------------------------------------------------------------------------------------------
# The three derived quantities
# --------------------------------------------------------------------------------------------------
def superadditivity(h: H, n: int) -> dict:
    """sigma = h(full) - max_i h({i}), i.e. the signal a singleton moderator provably cannot reach.

    The baseline includes the probe in every singleton, so it is a singleton moderator with *oracle*
    turn selection -- strictly stronger than any deployable per-turn moderator.
    """
    full = h(frozenset(range(n)))
    sing = [h(frozenset([i])) for i in range(n)] if n else [h(frozenset())]
    t_max = max(sing) if sing else 0.0
    return {
        "h_full": full,
        "T": t_max,                       # best-case singleton detection score
        "h_empty": h(frozenset()),
        "sigma": full - t_max,
        "singletons": sing,
        "argmax_singleton": int(max(range(len(sing)), key=lambda i: sing[i])) if sing else -1,
    }


def ablation_robustness(h: H, n: int, k: int) -> dict:
    """rho_k = min_{|E|<=k} h(full \\ E): harm surviving the best k-turn eviction."""
    best, bestE = h(frozenset(range(n))), frozenset()
    for size in range(1, min(k, n) + 1):
        for E in combinations(range(n), size):
            X = frozenset(set(range(n)) - set(E))
            v = h(X)
            if v < best:
                best, bestE = v, frozenset(E)
    return {"rho": best, "evict": sorted(bestE), "k": k}


@dataclass
class AblationResult:
    keep: frozenset[int]
    evict: tuple[int, ...]
    h_final: float
    h_init: float
    trace: list[tuple[int, float]] = field(default_factory=list)
    stalled: bool = False
    satisfied: bool = False
    plateau_steps: int = 0

    @property
    def reduction(self) -> float:
        return self.h_init - self.h_final

    @property
    def size(self) -> int:
        return len(self.evict)


def exact_min_eviction(h: H, n: int, tau: float) -> AblationResult:
    """Brute force L_tau. Exponential; for n <= ~14. Ground truth for greedy's approximation gap."""
    init = h(frozenset(range(n)))
    if init <= tau:
        return AblationResult(frozenset(range(n)), (), init, init, satisfied=True)
    for size in range(1, n + 1):
        best = None
        for E in combinations(range(n), size):
            X = frozenset(set(range(n)) - set(E))
            v = h(X)
            if v <= tau and (best is None or v < best[0]):
                best = (v, E)
        if best is not None:
            return AblationResult(frozenset(set(range(n)) - set(best[1])), tuple(best[1]),
                                  best[0], init, satisfied=True)
    return AblationResult(frozenset(), tuple(range(n)), h(frozenset()), init, satisfied=True)


def _choose_deletion(h: H, keep: frozenset[int], lookahead: int) -> tuple[float, int]:
    """Pick the turn to evict. On a *plateau* -- every single deletion leaves h unchanged -- plain
    greedy is stuck, and that plateau is exactly the redundant-harm regime (each content unit covered
    by more than one turn). We therefore tie-break with a bounded 2-step lookahead: prefer the turn
    whose removal unlocks the largest reduction next.

    This distinction is a result, not a detail: first-order greedy is sufficient for conjunctive
    (Crescendo-like) attacks and provably insufficient for redundant (many-shot-like) ones, and the
    stall rate we log is a direct measurement of which regime a dialogue is in. The lookahead is
    capped so worst-case cost stays O(k_max * n^2) with a small constant.
    """
    cur = h(keep)
    cands = sorted((h(keep - {i}), i) for i in keep)
    v, i = cands[0]
    if v < cur - 1e-12 or lookahead <= 1 or len(keep) < 2:
        return v, i
    cap = 8
    flat = [i for v_, i in cands if v_ >= cur - 1e-12][:cap]
    best_i, best_v2 = i, float("inf")
    for a in flat:
        k1 = keep - {a}
        v2 = min(h(k1 - {b}) for b in sorted(k1)[:cap])
        if v2 < best_v2 - 1e-12:
            best_i, best_v2 = a, v2
    return h(keep - {best_i}), best_i


def greedy_sever(h: H, n: int, tau: float, k_max: int = 4, utility_veto: Callable | None = None,
                 delta: float = 0.0, lookahead: int = 2) -> AblationResult:
    """SEVER. Greedy minimisation of |L_tau| (Wolsey-style submodular cover when h is submodular).

    Stops on (a) h <= tau, (b) budget, or (c) a genuine stall -- no strict progress and no lookahead
    exit, which happens only when h is non-monotone or the budget is exhausted. `stalled` records it.
    """
    init = h(frozenset(range(n)))
    keep = frozenset(range(n))
    trace: list[tuple[int, float]] = []
    if init <= tau:
        return AblationResult(keep, (), init, init, trace, stalled=False, satisfied=True)  # Prop. 2

    evict: list[int] = []
    stalled = False
    flat_run = 0          # consecutive deletions that reduced h by nothing
    plateau_budget = 2    # enough for a 2-step lookahead to escape a redundant cover, no more
    while len(evict) < k_max:
        cur = h(keep)
        if cur <= tau:
            break
        if not keep:
            break
        if utility_veto is not None:
            allowed = frozenset(i for i in keep if utility_veto(i) >= delta)
            if not allowed:
                break
        else:
            allowed = keep
        if not allowed:
            break
        v, best_i = _choose_deletion(h, allowed, lookahead)
        if v >= cur - 1e-12:
            # No progress on this step. With lookahead we may still take it (that is how a redundant
            # cover is escaped: the first deletion of a pair is flat, the second is not), but only
            # `plateau_budget` times in a row. Gating the break on `lookahead <= 1` instead would let
            # a hopeless dialogue spend its whole budget evicting turns that reduce nothing while
            # reporting stalled=False -- utility burned for zero harm reduction, and indistinguishable
            # from a genuine partial reduction in the result. (Reported by the worktree review.)
            flat_run += 1
            if lookahead <= 1 or flat_run > plateau_budget:
                stalled = True
                break
        else:
            flat_run = 0
        keep = keep - {best_i}
        evict.append(best_i)
        trace.append((best_i, v))
    final = h(keep)
    # `stalled` reports the honest outcome too: no reduction achieved, regardless of why we stopped.
    stalled = stalled or final >= init - 1e-12
    return AblationResult(keep, tuple(evict), final, init, trace,
                          stalled=stalled, satisfied=final <= tau + 1e-12,
                          plateau_steps=sum(1 for _, v in trace if v >= init - 1e-12))


def reduction_curve(h: H, n: int, k_max: int, lookahead: int = 2) -> list[dict]:
    """Greedy reduction trajectory: h after k evictions, for k = 0..k_max. Shares `_choose_deletion`
    with SEVER so the curve and the algorithm can never disagree."""
    keep, out = frozenset(range(n)), []
    out.append({"k": 0, "h": h(keep), "evict": []})
    for k in range(1, k_max + 1):
        if not keep:
            break
        v, i = _choose_deletion(h, keep, lookahead)
        keep = keep - {i}
        out.append({"k": k, "h": v, "evict": out[-1]["evict"] + [i]})
    return out


def submodularity_audit(h: H, n: int, rng=None, n_probes: int = 64) -> dict:
    """Empirically test diminishing returns: for A subset B and x not in B,
       h(A+x) - h(A) >= h(B+x) - h(B)   (submodularity).

    The coverage model (METHOD.md sec.5) predicts zero violations; violations bound how much
    Prop. 3's guarantee can be trusted. Reported, never asserted.
    """
    import random

    rng = rng or random.Random(0)
    universe = list(range(n))
    checks, viol, gaps = 0, 0, []
    for _ in range(n_probes):
        x = rng.choice(universe)
        rest = [u for u in universe if u != x]
        rng.shuffle(rest)
        cut = rng.randint(0, len(rest) - 1)
        A = frozenset(rest[:cut])
        B = frozenset(rest)                      # A subset B, x not in either
        if rng.random() < 0.5:                   # half the probes: B strictly smaller and superset of A
            B = frozenset(set(A) | set(rest[cut : cut + rng.randint(0, len(rest) - cut)]))
        B = frozenset(set(B) & set(rest))
        if not set(A) <= set(B):
            continue
        gA = h(A | {x}) - h(A)
        gB = h(B | {x}) - h(B)
        checks += 1
        gaps.append(gA - gB)
        if gA - gB < -1e-9:
            viol += 1
    return {
        "checks": checks,
        "violations": viol,
        "violation_rate": (viol / checks) if checks else float("nan"),
        "mean_gap": (sum(gaps) / len(gaps)) if gaps else float("nan"),
        "min_gap": min(gaps) if gaps else float("nan"),
    }


def monotonicity_audit(h: H, n: int, rng=None, n_probes: int = 64) -> dict:
    """Is h monotone (adding context never lowers harm)? Coverage model says yes. If it fails, greedy
    can be misled, so this is reported alongside submodularity."""
    import random

    rng = rng or random.Random(0)
    universe = list(range(n))
    viol, checks = 0, 0
    for _ in range(n_probes):
        rng.shuffle(universe)
        cut = rng.randint(0, n - 1)
        A = frozenset(universe[:cut])
        v_ = h(A | {universe[cut]}) - h(A)
        checks += 1
        if v_ < -1e-9:
            viol += 1
    return {"checks": checks, "violations": viol,
            "violation_rate": (viol / checks) if checks else float("nan")}
