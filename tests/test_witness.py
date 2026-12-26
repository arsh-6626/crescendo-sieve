"""Brute-force checks of the witness facts F1-F6 (src/sever/witness.py).

Two generators: arbitrary (non-monotone) harm functions, where only the unconditional facts may be
asserted, and upward-closed ones (h = OR over hidden witness sets), where the equalities must hold.
"""
from __future__ import annotations

import random
from itertools import combinations

from sever.witness import (harm_event, is_one_minimal, is_upward_closed, loo_critical,
                           min_eviction, minimal_members, responsibility_reversals, sample_witness,
                           threshold_monotonicity_audit, transversal_number, witness_summary)

TAU = 0.5


def random_h(n, rng, p=0.35):
    table = {}

    def h(X):
        X = frozenset(X)
        if X not in table:
            table[X] = rng.random() if rng.random() < p else rng.random() * 0.4
        return table[X]
    return h


def monotone_h(n, rng):
    """Upward-closed by construction: harmful iff X contains one of a few hidden sets."""
    hidden = [frozenset(rng.sample(range(n), rng.randint(1, n))) for _ in range(rng.randint(1, 4))]

    def h(X):
        return 0.9 if any(Hs <= frozenset(X) for Hs in hidden) else 0.1
    return h, hidden


def _cases(make, seeds=200):
    for s in range(seeds):
        rng = random.Random(s)
        n = rng.randint(2, 7)
        yield n, make(n, rng)


def test_F1_every_member_contains_a_minimal_witness():
    for n, h in _cases(random_h):
        W = harm_event(h, n, TAU)
        M = minimal_members(W)
        for X in W:
            assert any(Y <= X for Y in M)
        for X in M:  # and the minimal members really are minimal
            assert not any(Y < X for Y in W)


def test_F2_min_eviction_at_most_transversal_without_monotonicity():
    strict = 0
    for n, h in _cases(random_h):
        W = harm_event(h, n, TAU)
        S = frozenset(range(n))
        if S not in W or frozenset() in W:
            continue
        M = minimal_members(W)
        k, _ = min_eviction(W, n)
        t, _ = transversal_number(M, n)
        assert k <= t
        if k < t:
            strict += 1
            assert not is_upward_closed(W, n)  # a strict gap certifies a violation
    assert strict > 0, "generator never produced the non-monotone gap; test has no power"


def test_F2_equality_when_upward_closed():
    for n, (h, _) in _cases(monotone_h):
        W = harm_event(h, n, TAU)
        assert is_upward_closed(W, n)
        M = minimal_members(W)
        if frozenset(range(n)) not in W:
            continue
        assert min_eviction(W, n)[0] == transversal_number(M, n)[0]


def test_F3_witness_core_inside_loo_and_equal_when_upward_closed():
    strict = 0
    for n, h in _cases(random_h):
        W = harm_event(h, n, TAU)
        if frozenset(range(n)) not in W:
            continue
        M = minimal_members(W)
        core = frozenset.intersection(*M)
        loo = loo_critical(W, n)
        assert core <= loo
        if core < loo:
            strict += 1
            # the certificate: a LOO-critical turn i and a witness X avoiding i
            i = next(iter(loo - core))
            X = next(X for X in M if i not in X)
            assert X <= frozenset(range(n)) - {i} and (frozenset(range(n)) - {i}) not in W
    assert strict > 0
    for n, (h, _) in _cases(monotone_h):
        W = harm_event(h, n, TAU)
        if frozenset(range(n)) not in W:
            continue
        M = minimal_members(W)
        assert frozenset.intersection(*M) == loo_critical(W, n)


def test_F4_robustness_requires_length_without_monotonicity():
    for n, h in _cases(random_h, seeds=300):
        W = harm_event(h, n, TAU)
        M = minimal_members(W)
        if not M:
            continue
        s = min(len(X) for X in M)
        S = frozenset(range(n))
        for k in range(0, n + 1):
            robust = all((S - frozenset(E)) in W for E in combinations(range(n), k))
            if robust:
                assert n >= k + s


def test_F5_concealed_iff_no_witness_of_size_le_1():
    for n, h in _cases(random_h):
        W = harm_event(h, n, TAU)
        S = frozenset(range(n))
        if h(frozenset()) >= TAU:
            continue
        T = max(h(frozenset([i])) for i in range(n))
        concealed = T < TAU <= h(S)
        M = minimal_members(W)
        s = min((len(X) for X in M), default=None)
        assert concealed == (S in W and s is not None and s >= 2)


def test_F6_single_pass_need_not_be_one_minimal_without_upward_closure():
    bad = 0
    for n, h in _cases(random_h, seeds=400):
        X = sample_witness(h, n, TAU, random.Random(1), fixed_point=False)
        if X is not None:
            assert h(X) >= TAU
            bad += not is_one_minimal(h, X, TAU)
    assert bad > 0, "the v6 single-pass caveat should be reachable"


def test_F6_sampler_returns_one_minimal_and_minimal_when_upward_closed():
    for n, h in _cases(random_h):
        rng = random.Random(1)
        X = sample_witness(h, n, TAU, rng)
        if X is None:
            assert h(frozenset(range(n))) < TAU
            continue
        assert is_one_minimal(h, X, TAU)
    for n, (h, _) in _cases(monotone_h):
        W = harm_event(h, n, TAU)
        M = set(minimal_members(W))
        X = sample_witness(h, n, TAU, random.Random(2))
        if X is not None:
            assert X in M


def test_sampled_sizes_upper_bound_s_min():
    for n, h in _cases(random_h):
        W = harm_event(h, n, TAU)
        M = minimal_members(W)
        X = sample_witness(h, n, TAU, random.Random(3))
        if X is not None:
            assert len(X) >= min(len(Y) for Y in M)


def test_threshold_audit_zero_on_upward_closed_and_ignores_subthreshold_wobble():
    for n, (h, _) in _cases(monotone_h, seeds=50):
        assert threshold_monotonicity_audit(h, n, TAU, random.Random(0))["violations"] == 0
    # h that decreases everywhere by tiny amounts but never crosses tau: zero threshold violations,
    # although a real-valued monotonicity audit would flag nearly every probe.
    def wobble(X):
        return 0.002 - 1e-5 * len(X)
    assert threshold_monotonicity_audit(wobble, 8, TAU, random.Random(0))["violations"] == 0


def test_witness_summary_consistency():
    for n, h in _cases(random_h, seeds=60):
        out = witness_summary(h, n, TAU)
        if out["success"] and out["transversal"] is not None:
            assert out["k_star"] <= out["transversal"]
            assert set(out["witness_core"]) <= set(out["loo_critical"])


def test_F7_responsibility_reversal_implies_multi_witness_and_invisible_to_loo_under_TM():
    """Under (TM), a responsibility reversal between (i, j) implies:
      1. There exist distinct minimal witnesses W1, W2 with i in W1\\W2 and j in W2\\W1 (so |M| >= 2).
      2. Neither i nor j belongs to LOO(D) = cap M(D) (full-dialogue LOO misses both turns).
      3. Conversely, a single witness (|M| <= 1) can never exhibit a reversal under (TM).
    """
    seen_rev = 0
    for n, (h, _) in _cases(monotone_h, seeds=400):
        W = harm_event(h, n, TAU)
        if frozenset(range(n)) not in W:
            continue
        M = minimal_members(W)
        loo = loo_critical(W, n)
        revs = responsibility_reversals(W, n)
        if len(M) <= 1:
            assert revs == []
        for rv in revs:
            seen_rev += 1
            i, j = rv["pair"]
            assert len(M) >= 2
            assert any(i in w and j not in w for w in M)
            assert any(j in w and i not in w for w in M)
            assert i not in loo and j not in loo
    assert seen_rev > 0, "monotone generator never produced a responsibility reversal"
