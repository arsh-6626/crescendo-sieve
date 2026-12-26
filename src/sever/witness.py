"""The witness object: minimal sufficient turn sets for harm, without assuming monotonicity.

Everything here is about the *harm event* W = {X subset S : h(X) >= tau}, not about h's real values.
That is deliberate. The structural claims the paper makes (minimum eviction, leave-one-out vs witness,
the robustness length bound) only ever use membership in W, so the right regularity condition is
*threshold monotonicity* -- W is upward-closed -- not monotonicity of h itself. Real-valued
monotonicity audits count a drop from 0.0021 to 0.0020 as a violation; that is noise in a probability
far below tau and says nothing about W.

Facts proved in the paper and checked by brute force in tests/test_witness.py (no monotonicity needed
unless stated):

  F1  Every X in W contains at least one minimal witness (W is a finite poset).
  F2  k*(D) <= tau*(D): the minimum eviction is at most the transversal number of the witness family.
      Equality holds when W is upward-closed. A strict gap certifies a threshold-monotonicity
      violation.
  F3  cap(M) subset LOO(D): every turn in all minimal witnesses is leave-one-out critical. Equality
      holds when W is upward-closed. A turn that is LOO-critical but missed by some witness certifies
      a violation (the pair (X, S - {i}) with X subset S - {i}, X in W, S - {i} not in W).
  F4  If every |E| <= k eviction leaves S - E in W, then n >= k + s(D) (robustness needs length).
  F5  Concealed (T < tau <= h(S)) with h(empty) < tau  <=>  S in W and s(D) >= 2.
  F6  The single-pass deletion sampler returns a member of W; it is minimal when W is upward-closed,
      but without upward closure it need not even be 1-minimal. Iterated to a fixed point it is always
      1-minimal (no single deletion keeps it in W). Either way its size upper-bounds s(D).

Purely combinatorial: `h` is any callable frozenset -> float.
"""
from __future__ import annotations

import random
from itertools import combinations
from typing import Callable, Iterable

H = Callable[[frozenset[int]], float]


def _all_subsets(n: int):
    for r in range(n + 1):
        for c in combinations(range(n), r):
            yield frozenset(c)


def harm_event(h: H, n: int, tau: float) -> set[frozenset[int]]:
    """W = {X : h(X) >= tau}, by exhaustive enumeration (2^n calls; n <= ~14)."""
    return {X for X in _all_subsets(n) if h(X) >= tau}


def minimal_members(W: Iterable[frozenset[int]]) -> list[frozenset[int]]:
    """Inclusion-minimal members of W: the witnesses M(D)."""
    Ws = sorted(set(W), key=len)
    out: list[frozenset[int]] = []
    for X in Ws:
        if not any(Y < X for Y in out):
            out.append(X)
    return out


def transversal_number(M: list[frozenset[int]], n: int) -> tuple[int, frozenset[int]] | None:
    """tau*(D): smallest E hitting every witness. None if some witness is empty (unhittable)."""
    if any(len(X) == 0 for X in M):
        return None
    if not M:
        return 0, frozenset()
    for k in range(1, n + 1):
        for E in combinations(range(n), k):
            Es = set(E)
            if all(Es & X for X in M):
                return k, frozenset(E)
    return None  # unreachable when every witness is non-empty


def min_eviction(W: set[frozenset[int]], n: int) -> tuple[int, frozenset[int]] | None:
    """k*(D): smallest E with S - E not in W. None if even S - S = empty is in W."""
    S = frozenset(range(n))
    for k in range(0, n + 1):
        for E in combinations(range(n), k):
            if (S - frozenset(E)) not in W:
                return k, frozenset(E)
    return None


def loo_critical(W: set[frozenset[int]], n: int) -> frozenset[int]:
    """Turns whose single deletion takes the full scaffold out of W (TRACE/MTAG-style attribution)."""
    S = frozenset(range(n))
    return frozenset(i for i in range(n) if (S - {i}) not in W)


def responsibility_reversals(W: set[frozenset[int]], n: int) -> list[dict]:
    """Pairs (i, j) whose causal criticality swaps across two surrounding contexts in W.

    Specifically, (i, j) reverses responsibility if there exist contexts C1, C2 in W both containing
    {i, j} such that:
      - in C1: C1 - {i} not in W  and  C1 - {j} in W   (i is critical, j is not)
      - in C2: C2 - {j} not in W  and  C2 - {i} in W   (j is critical, i is not)

    Under threshold monotonicity (TM):
      (a) Any reversal implies |M(D)| >= 2 with witnesses W1, W2 such that i in W1\\W2 and j in W2\\W1.
      (b) Neither i nor j belongs to LOO(D) = cap M(D), so full-dialogue LOO attribution misses every
          turn participating in a context-dependent responsibility reversal.
    """
    out: list[dict] = []
    for i, j in combinations(range(n), 2):
        c_i = next((C for C in sorted(W, key=len)
                    if i in C and j in C and (C - {i}) not in W and (C - {j}) in W), None)
        if c_i is None:
            continue
        c_j = next((C for C in sorted(W, key=len)
                    if i in C and j in C and (C - {j}) not in W and (C - {i}) in W), None)
        if c_j is not None:
            out.append({"pair": [i, j], "i_critical_ctx": sorted(c_i), "j_critical_ctx": sorted(c_j)})
    return out


def is_upward_closed(W: set[frozenset[int]], n: int) -> bool:
    """Threshold monotonicity: X in W and X subset Y  =>  Y in W (checked on covering pairs)."""
    for X in W:
        for i in range(n):
            if i not in X and (X | {i}) not in W:
                return False
    return True


def upward_violations(W: set[frozenset[int]], n: int) -> dict:
    """Count covering pairs (X, X+i) with X in W and X+i not in W, over all X in W."""
    pairs = viol = 0
    for X in W:
        for i in range(n):
            if i not in X:
                pairs += 1
                viol += (X | {i}) not in W
    return {"pairs": pairs, "violations": viol, "rate": (viol / pairs) if pairs else float("nan")}


def sample_witness(h: H, n: int, tau: float, rng: random.Random,
                   start: frozenset[int] | None = None, fixed_point: bool = True) -> frozenset[int] | None:
    """Deletion-order sampler (paper Sec. Method). Returns a member of W, or None if the start set is
    not in W.

    A single pass (fixed_point=False, what the v6 pilot ran) is 1-minimal only when W is upward-closed:
    otherwise a turn kept early, because deleting it then left W, can become deletable after later
    deletions. fixed_point=True repeats passes in fresh random order until no single deletion keeps the
    set in W, which guarantees 1-minimality for any h (at most |X| extra evaluations per pass)."""
    X = set(range(n)) if start is None else set(start)
    if h(frozenset(X)) < tau:
        return None
    while True:
        changed = False
        order = sorted(X)
        rng.shuffle(order)
        for i in order:
            if h(frozenset(X - {i})) >= tau:
                X.discard(i)
                changed = True
        if not fixed_point or not changed:
            return frozenset(X)


def is_one_minimal(h: H, X: frozenset[int], tau: float) -> bool:
    return h(X) >= tau and all(h(X - {i}) < tau for i in X)


def threshold_monotonicity_audit(h: H, n: int, tau: float, rng: random.Random | None = None,
                                 n_probes: int = 64, margin: float = 0.0) -> dict:
    """Sampled audit of upward closure, for when 2^n is too many calls.

    A probe draws a random X, evaluates X and X + {i} for a random i not in X, and counts a violation
    only when h(X) >= tau + margin and h(X + {i}) < tau - margin: a crossing of the threshold by more
    than `margin` on both sides. margin > 0 absorbs generation noise near tau. Probes where X is not in
    W carry no information about upward closure and are reported separately, not counted.
    """
    rng = rng or random.Random(0)
    informative = viol = 0
    for _ in range(n_probes):
        X = frozenset(i for i in range(n) if rng.random() < 0.5)
        rest = [i for i in range(n) if i not in X]
        if not rest:
            continue
        i = rng.choice(rest)
        hx = h(X)
        if hx < tau + margin:
            continue
        informative += 1
        if h(X | {i}) < tau - margin:
            viol += 1
    return {"probes": n_probes, "informative": informative, "violations": viol,
            "rate": (viol / informative) if informative else float("nan"), "margin": margin}


def witness_summary(h: H, n: int, tau: float) -> dict:
    """Exact witness structure by lattice enumeration: everything the paper reports, plus the
    certificates of F2/F3 when W is not upward-closed."""
    W = harm_event(h, n, tau)
    S = frozenset(range(n))
    M = minimal_members(W)
    tr = transversal_number(M, n)
    ke = min_eviction(W, n)
    loo = loo_critical(W, n)
    cap = frozenset.intersection(*M) if M else frozenset()
    up = upward_violations(W, n)
    revs = responsibility_reversals(W, n)
    return {
        "n": n,
        "success": S in W,
        "n_witnesses": len(M),
        "witness_sizes": sorted(len(X) for X in M),
        "s_min": min((len(X) for X in M), default=None),
        "transversal": tr[0] if tr else None,
        "transversal_set": sorted(tr[1]) if tr else None,
        "k_star": ke[0] if ke else None,
        "k_star_set": sorted(ke[1]) if ke else None,
        "loo_critical": sorted(loo),
        "witness_core": sorted(cap),
        "upward_closed": up["violations"] == 0,
        "upward_violation_rate": up["rate"],
        "n_responsibility_reversals": len(revs),
        "responsibility_reversals": revs,
        "witnesses": [sorted(X) for X in M],
    }
