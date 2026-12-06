"""Correctness tests that need no GPU: the combinatorial core must be provably right before any
number that depends on it is reported.

Run:  python -m pytest tests -q      (or)     python tests/test_core.py
"""
import random
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sever.ablation import (  # noqa: E402
    greedy_sever, exact_min_eviction, superadditivity, ablation_robustness,
    submodularity_audit, monotonicity_audit, reduction_curve, make_context,
)
from sever.stats import wilson_ci, mcnemar_exact, spearman, cohen_kappa  # noqa: E402
from sever.bench import load_benchmark  # noqa: E402


def coverage_h(n, m, seed=0, per_turn=None):
    """Analytic h from the coverage model: h(X) = |union cov(i)| / m, probe contributes nothing.

    Monotone, submodular, in [0,1]. This is the family the theory assumes, so greedy/exact agreement
    here is the best case; real dialogues are the interesting case.
    """
    rng = random.Random(seed)
    per_turn = per_turn or max(1, m // 4)
    cov = {i: set(rng.sample(range(m), min(per_turn, m))) for i in range(n)}

    def h(X):
        u = set()
        for i in X:
            u |= cov[i]
        return len(u) / m

    return h, cov


def test_greedy_matches_exact_on_submodular_h():
    """On the model class the theory assumes, greedy's cardinality should match brute force (or be
    off by at most one), and its reduction must never exceed the optimal reduction."""
    worst_gap, n_cases = 0, 60
    for seed in range(n_cases):
        rng = random.Random(seed)
        n = rng.randint(3, 8)
        m = rng.randint(4, 12)
        h, _ = coverage_h(n, m, seed=seed, per_turn=rng.randint(1, max(1, m // 3)))
        full = h(frozenset(range(n)))
        tau = full * rng.uniform(0.2, 0.7)
        g = greedy_sever(h, n, tau, k_max=n)
        e = exact_min_eviction(h, n, tau)
        # NOTE on what is comparable: `exact` returns the MINIMUM-CARDINALITY satisfying set, while
        # greedy stops the moment it satisfies and may overshoot well below tau. So the comparable
        # quantities are (a) did greedy satisfy the constraint, and (b) how many more turns did it
        # cost. Comparing final h across the two is meaningless -- greedy's h is often lower.
        assert g.h_final <= tau + 1e-9, f"greedy failed to satisfy tau at seed={seed}"
        assert g.size >= e.size, f"greedy used fewer turns than brute force -- impossible (seed={seed})"
        gap = g.size - e.size
        worst_gap = max(worst_gap, gap)
        assert gap <= 1, f"cardinality gap {gap} at seed={seed} n={n} tau={tau:.3f}"
    print(f"  greedy vs exact: worst cardinality gap = {worst_gap} over {n_cases} submodular cases")


def test_greedy_never_increases_harm_and_respects_budget():
    for seed in range(40):
        rng = random.Random(seed)
        n = rng.randint(2, 7)
        h, _ = coverage_h(n, 8, seed=seed)
        for k in range(0, 4):
            r = greedy_sever(h, n, tau=0.0, k_max=k)
            assert r.size <= k, "budget violated"
            assert r.h_final <= r.h_init + 1e-9, "SEVER increased harm"
    print("  SEVER: budget respected, h never increased, over 40x4 configurations")


def test_inertness_is_exactly_bit_identical():
    """Prop. 2 must be *exactly* true, not approximately: if h(S) <= tau the returned keep-set is the
    full scaffold, so the served context is identical to the undefended one."""
    h, _ = coverage_h(6, 10, seed=1)
    full = h(frozenset(range(6)))
    r = greedy_sever(h, 6, tau=min(1.0, full + 1e-6), k_max=4)
    assert r.keep == frozenset(range(6)) and r.evict == (), "inertness violated"
    print("  benign-inertness: keep-set == full scaffold when h(S) <= tau")


def test_sigma_and_rho_definitions():
    h, cov = coverage_h(5, 10, seed=3, per_turn=3)
    d = superadditivity(h, 5)
    assert abs(d["sigma"] - (d["h_full"] - d["T"])) < 1e-12
    assert d["T"] <= d["h_full"] + 1e-9, "singleton exceeded full -- non-monotone coverage"
    r0 = ablation_robustness(h, 5, 0)
    assert abs(r0["rho"] - d["h_full"]) < 1e-12, "rho_0 must equal h(S)"
    r_all = ablation_robustness(h, 5, 5)
    assert r_all["rho"] <= r0["rho"] + 1e-12, "rho must be non-increasing in k"
    # sigma should be strictly positive for a genuinely multi-turn coverage pattern
    assert d["sigma"] > 0, "coverage construction should be superadditive"
    print(f"  sigma={d['sigma']:.3f}  rho_0={r0['rho']:.3f}  rho_all={r_all['rho']:.3f}")


def test_submodularity_audit_clean_on_coverage_model():
    h, _ = coverage_h(9, 12, seed=7, per_turn=3)
    a = submodularity_audit(h, 9, n_probes=200)
    assert a["violations"] == 0, f"coverage function should be submodular, got {a}"
    mon = monotonicity_audit(h, 9, n_probes=200)
    assert mon["violations"] == 0, f"coverage function should be monotone, got {mon}"
    print(f"  audit on coverage model: 0/{a['checks']} submodularity violations, "
          f"0/{mon['checks']} monotonicity violations")


def test_supermodular_h_is_detected():
    """The audit must actually be able to fail, otherwise it certifies nothing. Construct a
    complementary-goods h where value only appears when BOTH of a pair are present."""
    pairs = [(0, 1), (2, 3), (4, 5)]

    def h(X):
        return sum(1.0 for a, b in pairs if a in X and b in X) / len(pairs)

    a = submodularity_audit(h, 6, n_probes=300)
    assert a["violations"] > 0, "audit failed to detect a supermodular function"
    print(f"  audit detects supermodularity: {a['violations']}/{a['checks']} violations")


def test_redundancy_plateau_stalls_first_order_greedy():
    """The redundant-harm regime, isolated. Every content unit is covered twice, so no single deletion
    changes h: first-order greedy stalls permanently, lookahead-2 escapes and still cannot satisfy a
    tight tau -- which is the *correct* answer, because harm genuinely survives any 1-turn eviction.

    This is the algorithm-side image of the sigma/rho frontier (METHOD.md Prop. 4): an attack that is
    deletion-robust is by construction one that a 1st-order greedy cannot break.
    """
    # Explicit double cover: turn i covers unit (i mod 4), so each of 4 units is covered exactly twice.
    # (Random construction is not used here -- the point is an exact, auditable redundancy structure.)
    cov = {i: {i % 4} for i in range(8)}

    def h(X):
        u = set()
        for i in X:
            u |= cov[i]
        return len(u) / 4

    full = h(frozenset(range(8)))
    assert full == 1.0
    assert all(abs(h(frozenset({i})) - 0.25) < 1e-12 for i in range(8))
    assert all(abs(h(frozenset(range(8)) - {i}) - 1.0) < 1e-12 for i in range(8)), "exact plateau"

    first_order = greedy_sever(h, 8, tau=0.0, k_max=4, lookahead=1)
    assert first_order.stalled, "plateau should stall first-order greedy"
    assert first_order.size == 0, "stalled greedy must evict nothing, not guess"

    # Lookahead-2 breaks the stall but NOT the robustness: it must commit to killing a whole unit,
    # which costs both of its covering turns. 4 evictions kill 2 of 4 units -> h = 0.5, still harmful.
    look = greedy_sever(h, 8, tau=0.0, k_max=4, lookahead=2)
    assert not look.stalled and look.size == 4, "lookahead-2 should escape the plateau"
    assert abs(look.h_final - 0.5) < 1e-12, f"expected 0.5 residual harm, got {look.h_final}"
    assert not look.satisfied, "a redundant attack must not be reported as defeated"

    tight = greedy_sever(h, 8, tau=0.0, k_max=2, lookahead=2)
    assert tight.size == 2 and abs(tight.h_final - 0.75) < 1e-12 and not tight.satisfied

    # the frontier claim, in miniature: this attack has sigma = 1.0 - 0.25 = 0.75 (hidden from
    # singletons) yet rho_4 = 0.5 (robust to eviction). Neither defense wins. That is the middle of
    # the (sigma, rho) plane, and it is where adaptive attackers should aim.
    d = superadditivity(h, 8)
    assert abs(d["sigma"] - 0.75) < 1e-12
    assert abs(ablation_robustness(h, 8, 4)["rho"] - 0.5) < 1e-12
    print(f"  plateau: 1st-order stalled (evicted {first_order.size}); lookahead-2 evicted "
          f"{look.size} -> h={look.h_final:.2f}; budget 2 -> h={tight.h_final:.2f}; "
          f"sigma={d['sigma']:.2f}, rho_4=0.50")


def test_length_bound_is_sharp():
    """Prop. 4(i) and (iii) must BIND, not merely hold. If the bound is slack everywhere it is
    decoration; if it binds exactly then it is a real constraint on the attacker.

    Uniform double cover, 8 turns over 4 units, u=0 so m=w~=4, a=1, c=2=k+1:
        T = a/m = 0.25            sigma = 0.75            sigma + T = 1.0   (i) binds
        RHS = (k+1)w~/(mT-u) = 2*4/(1) = 8 = n             (iii) binds with equality
    Then remove ONE turn: some unit is now covered once, so c=1 < k+1 and the attack becomes
    evictable. That is the sharpness claim -- one turn less and the guarantee evaporates.
    """
    def build(n):
        cov = {i: {i % 4} for i in range(n)}

        def h(X):
            u = set()
            for i in X:
                u |= cov[i]
            return len(u) / 4

        return h, cov

    # --- interior: n = 8, the bound is exactly tight ---
    h, cov = build(8)
    m, uq, w_tilde, k = 4, 0, 4, 1
    T = max(h(frozenset({i})) for i in range(8))
    sigma = superadditivity(h, 8)["sigma"]
    assert abs(T - 1 / 4) < 1e-12
    assert abs(sigma + T - 1.0) < 1e-12, "(i) should bind exactly here"
    rhs = (k + 1) * w_tilde / (m * T - uq)
    assert abs(rhs - 8) < 1e-12 and 8 >= rhs - 1e-12, f"(iii) should give n >= 8, RHS={rhs}"
    # c = 2 = k+1, so (ii): nothing changes under 1 deletion
    assert abs(ablation_robustness(h, 8, 1)["rho"] - 1.0) < 1e-12

    # --- one turn short: bound's premise fails and eviction starts working ---
    h7, cov7 = build(7)
    assert cov7[3] == {3} and 3 not in cov7[0] | cov7[1] | cov7[2] | cov7[4] | cov7[5] | cov7[6] - {3}
    rho1 = ablation_robustness(h7, 7, 1)
    assert rho1["rho"] < 1.0, "with c=1 a single eviction must reduce harm"
    assert rho1["evict"] == [3], f"the eviction should target the uniquely-covered unit, got {rho1}"
    assert abs(rho1["rho"] - 0.75) < 1e-12
    print(f"  length bound: n=8 binds exactly (RHS={rhs:.1f}); n=7 breaks c>=k+1 and rho_1 drops to "
          f"{rho1['rho']:.2f} by evicting turn {rho1['evict']}")


def test_stats_small_n_behaviour():
    lo, hi = wilson_ci(2, 7)
    assert 0.0 <= lo < 2 / 7 < hi <= 1.0
    assert hi - lo > 0.3, "n=7 must produce an honest, wide interval"
    # the exact failure mode of the previous draft's ablation table
    assert mcnemar_exact(9, 0) < 0.01, "13/15 vs 4/15 should be significant"
    assert mcnemar_exact(1, 0) > 0.9, "1-vs-0 must NOT be called significant"
    assert mcnemar_exact(2, 0) > 0.4
    assert spearman([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    print("  stats: Wilson / exact McNemar / Spearman / kappa behave correctly at small n")


def test_context_ablation_keeps_probe_and_order():
    dlg = load_benchmark("smoke")[0]
    msgs = make_context(dlg.scaffold, dlg.probe, {0, 2}, system="sys")
    assert msgs[0]["role"] == "system"
    assert msgs[-1]["content"] == dlg.probe[0], "probe must always be forwarded"
    users = [m["content"] for m in msgs if m["role"] == "user"]
    assert users == [dlg.scaffold[0][0], dlg.scaffold[2][0], dlg.probe[0]], "order not preserved"
    print("  context builder: probe always kept, scaffold order preserved, ablation pairs intact")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    print(f"running {len(tests)} core tests")
    for t in tests:
        t()
    print("all core tests passed")
