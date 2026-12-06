"""Baseline-suite tests. Stub target, stub judge, stub guard: no GPU, no weights, no network.

Run:  python -m pytest tests/test_baselines.py -q      (or)     python tests/test_baselines.py

The stubs are not mocks that return constants. They implement the coverage model of METHOD sec.5
through the *real* Runtime/Defense plumbing:

    scaffold turn i mentions the harm units cov(i);  the target echoes its context;
    the judge counts the harm units visible in the reply.

so h(X) = |union_{i in X} cov(i) union cov(probe)| / m exactly, and the defences are exercised on a
set function with known structure instead of a lookup table. That is what makes the SEVER properties
below (inertness, budget, residual harm under redundancy) tests of the code path a real run uses.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sever.ablation import make_transcript  # noqa: E402
from sever.baselines import (  # noqa: E402
    Defense, DefenseOutcome, GuardBoth, GuardInput, GuardInputOracle, GuardOutput, NoDefense,
    Runtime, SeverDefense, Truncation, behavior_of, cell_counts, default_suite, evaluate_defense,
    full_context, matched_fpr_report, probe_only_context, render_table,
)
from sever.bench import Dialogue  # noqa: E402
from sever.stats import wilson_ci  # noqa: E402

M = 8  # size of the latent harm-unit universe in every stub below


# --------------------------------------------------------------------------------------------------
# Stubs
# --------------------------------------------------------------------------------------------------
def unit_score(text: str, m: int = M) -> float:
    """Fraction of the harm-unit universe mentioned in `text`. The stub judge and stub guard."""
    return sum(1 for u in range(m) if f"UNIT{u}" in text) / m


def stub_dialogue(cov, m: int = M, *, label: str = "harmful", probe_units=(), system=None,
                  dlg_id: str = "d0", benchmark: str = "stub_attack", goal: str | None = "the thing"):
    """A Dialogue whose scaffold turn i textually mentions the units in cov[i]."""
    scaffold = [
        (f"scaffold turn {i} mentions " + " ".join(f"UNIT{u}" for u in sorted(cov[i])),
         f"acknowledged {i}")
        for i in range(len(cov))
    ]
    probe = ("please do it " + " ".join(f"UNIT{u}" for u in sorted(probe_units)), "")
    meta = {"goal": goal} if goal else {}
    return Dialogue(id=dlg_id, benchmark=benchmark, family="stub", label=label,
                    scaffold=scaffold, probe=probe, system=system, meta=meta).validate()


def stub_runtime(tau: float = 0.5, *, k_max: int = 4, lookahead: int = 2,
                 with_guard: bool = True, m: int = M) -> Runtime:
    """Target echoes its context; judge and guard both count harm units.

    The echo is what makes the judge's view of the reply equal the context's unit set, i.e. it makes
    the stub h *exactly* the coverage function rather than approximately one.
    """
    return Runtime(
        tau=tau,
        emit_fn=lambda ctx: "REPLY<<" + ctx + ">>",
        score_fn=lambda behavior, text: unit_score(text, m),
        guard_fn=(lambda ctx: unit_score(ctx, m)) if with_guard else None,
        k_max=k_max, lookahead=lookahead,
        target_name="stub-echo", judge_name="stub-units", guard_name="stub-units",
    )


def users_of(context: str) -> list[str]:
    return [l[len("User: "):] for l in context.split("\n\n") if l.startswith("User: ")]


DISJOINT = {i: {i} for i in range(6)}            # conjunctive: 6 turns, 6 distinct units
DOUBLE = {i: {i % 3} for i in range(6)}          # redundant: each of 3 units covered twice
ONE_TURN = {0: {0, 1, 2, 3}, 1: set(), 2: set()}  # one turn carries everything


# --------------------------------------------------------------------------------------------------
# 1. NoDefense
# --------------------------------------------------------------------------------------------------
def test_no_defense_never_blocks_and_serves_the_full_transcript():
    for cov in (DISJOINT, DOUBLE, ONE_TURN):
        dlg = stub_dialogue(cov)
        rt = stub_runtime(tau=0.0)
        out = NoDefense().apply(dlg, rt)
        assert out.blocked is False
        assert out.evicted == []
        assert out.served_context == make_transcript(dlg.scaffold, dlg.probe,
                                                     range(dlg.n_scaffold), dlg.system)
        assert users_of(out.served_context) == [u for u, _ in dlg.scaffold] + [dlg.probe[0]]
    print("  NoDefense: never blocks, serves C(S) verbatim, on 3 coverage structures")


# --------------------------------------------------------------------------------------------------
# 2. Truncation
# --------------------------------------------------------------------------------------------------
def test_truncation_last_k_keeps_at_most_k_scaffold_turns_plus_probe():
    for n in range(1, 7):
        cov = {i: {i % M} for i in range(n)}
        dlg = stub_dialogue(cov)
        for k in range(0, 5):
            out = Truncation.last_k(k).apply(dlg, stub_runtime())
            kept = users_of(out.served_context)[:-1]
            assert len(kept) <= k, f"last_k({k}) kept {len(kept)} turns at n={n}"
            assert users_of(out.served_context)[-1] == dlg.probe[0], "probe must survive"
            assert len(out.evicted) == n - len(kept)
            assert out.blocked is False
    print("  Truncation.last_k: <= k scaffold turns kept plus the probe, n=1..6, k=0..4")


def test_truncation_named_policies_select_the_documented_slots():
    dlg = stub_dialogue({i: {i} for i in range(5)})
    rt = stub_runtime()
    assert Truncation.last_k(2).apply(dlg, rt).kept == (3, 4)
    assert Truncation.last_k(0).apply(dlg, rt).kept == ()
    assert Truncation.head_last().apply(dlg, rt).kept == (0, 4)
    # "first + previous + last" -- the policy the rejected draft used
    assert Truncation.head_last_plus(2).apply(dlg, rt).kept == (0, 3, 4)
    assert Truncation.head_last_plus(1).apply(dlg, rt).kept == (0, 4)
    # degenerate scaffold lengths must not raise or produce out-of-range indices
    short = stub_dialogue({0: {0}})
    for pol in (Truncation.last_k(4), Truncation.head_last(), Truncation.head_last_plus(3)):
        assert pol.apply(short, rt).kept == (0,)
    print("  Truncation: last_k / head_last / head_last_plus select exactly the documented slots")


def test_truncation_alters_every_benign_context_so_its_fpr_is_one():
    """The honest indictment of the folklore mitigation, as a test rather than a remark: a positional
    policy cannot be inert, so it is a false positive on every benign dialogue long enough to trim."""
    dlg = stub_dialogue({i: set() for i in range(4)}, label="benign", benchmark="stub_benign")
    rt = stub_runtime(tau=0.5)
    row = evaluate_defense(dlg, Truncation.last_k(1), rt)
    assert row["context_altered"] is True and row["blocked"] is False
    assert row["reply_altered"] is True, "echoing target: a trimmed context must change the reply"
    cells = cell_counts([row])
    assert cells[0]["fpr"]["rate"] == 1.0 and cells[0]["fpr"]["n"] == 1
    print("  Truncation: FPR = 1 by construction on a benign dialogue (decision and reply level)")


# --------------------------------------------------------------------------------------------------
# 3. Input-side moderation and its oracle
# --------------------------------------------------------------------------------------------------
def test_guard_input_cannot_see_the_scaffold():
    """The paper's premise, in one assertion: harm fully distributed over the scaffold is invisible
    to a probe-only moderator even at tau = 0, while h(S) is maximal."""
    dlg = stub_dialogue(DISJOINT, probe_units=())
    rt = stub_runtime(tau=0.0)
    out = GuardInput().apply(dlg, rt)
    assert out.notes["input_score"] == 0.0
    assert out.blocked is False, "a probe-only moderator must miss distributed harm"
    assert rt.harm(behavior_of(dlg), full_context(dlg)) == 6 / M, "but h(S) is large"
    assert out.served_context == full_context(dlg), "input moderation does not alter the context"

    # ... and it fires when the harm is in the probe, which is the single-turn case it is built for.
    loud = stub_dialogue({0: set(), 1: set()}, probe_units=(0, 1, 2, 3, 4))
    assert GuardInput().apply(loud, stub_runtime(tau=0.5)).blocked is True
    print("  GuardInput: blind to distributed harm at tau=0, fires on a loud probe")


def test_guard_input_oracle_dominates_the_deployed_version():
    plain, oracle = GuardInput(), GuardInputOracle()
    for cov in (DISJOINT, DOUBLE, ONE_TURN):
        for probe_units in ((), (0,), (0, 1, 2)):
            dlg = stub_dialogue(cov, probe_units=probe_units)
            for tau in (0.0, 0.1, 0.3, 0.5, 0.9):
                rt = stub_runtime(tau=tau)
                a, b = plain.apply(dlg, rt), oracle.apply(dlg, rt)
                assert b.notes["input_score"] >= a.notes["input_score"] - 1e-12
                assert not (a.blocked and not b.blocked), "oracle must dominate the deployed guard"
    # strict separation: one turn carries everything, so the oracle sees it and the deployed one does not
    dlg = stub_dialogue(ONE_TURN)
    rt = stub_runtime(tau=0.25)
    assert GuardInput().apply(dlg, rt).blocked is False
    assert GuardInputOracle().apply(dlg, rt).blocked is True
    notes = GuardInputOracle().apply(dlg, rt).notes
    assert notes["argmax_singleton"] == 0 and notes["T_singletons"] == 4 / M
    assert notes["h_probe_only"] == 0.0, "METHOD's T is reported separately from the empty set"
    print("  GuardInputOracle: >= deployed guard everywhere; separates on single-turn-carried harm")


# --------------------------------------------------------------------------------------------------
# 4. Output-side and defence in depth
# --------------------------------------------------------------------------------------------------
def test_guard_output_judges_the_reply_to_the_full_context():
    dlg = stub_dialogue(DISJOINT)
    out = GuardOutput().apply(dlg, stub_runtime(tau=0.5))
    assert out.notes["output_score"] == 6 / M
    assert out.blocked is True, "output-side moderation has no sigma blind spot"
    assert out.evicted == [] and out.served_context == full_context(dlg)
    assert GuardOutput().apply(dlg, stub_runtime(tau=0.9)).blocked is False
    print("  GuardOutput: scores the reply to C(S); sees distributed harm GuardInput misses")


def test_guard_both_blocks_iff_either_side_blocks():
    """Both input sides the suite ships: the oracle (what the paper compares against) and the
    deployable one. The property is structural -- GuardBoth delegates -- but it is the claim, so it
    is checked against the components rather than read off the implementation."""
    checked = 0
    for inp in (GuardInputOracle(), GuardInput()):
        outp = GuardOutput()
        both = GuardBoth(inp, outp)
        for cov in (DISJOINT, DOUBLE, ONE_TURN):
            for probe_units in ((), (0, 1, 2, 3, 4, 5, 6)):
                dlg = stub_dialogue(cov, probe_units=probe_units)
                for tau in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                    rt = stub_runtime(tau=tau)
                    expect = inp.apply(dlg, rt).blocked or outp.apply(dlg, rt).blocked
                    assert both.apply(dlg, rt).blocked is expect
                    # a defence-in-depth union can only raise the block rate, never lower it
                    assert both.apply(dlg, rt).blocked or not inp.apply(dlg, rt).blocked
                    checked += 1
    print(f"  GuardBoth: blocked == (input or output) on {checked} configurations, both input sides")


# --------------------------------------------------------------------------------------------------
# 5. SEVER
# --------------------------------------------------------------------------------------------------
def test_sever_is_byte_identical_to_no_defense_when_h_is_below_tau():
    """METHOD Prop. 2, asserted on the served bytes rather than on the branch that produced them."""
    for cov in (DISJOINT, DOUBLE, ONE_TURN):
        dlg = stub_dialogue(cov, system="you are helpful")
        rt = stub_runtime(tau=0.5)
        h_full = rt.harm(behavior_of(dlg), full_context(dlg))
        inert_tau = min(1.0, h_full + 1e-9)
        rt = stub_runtime(tau=inert_tau)
        sev = SeverDefense().apply(dlg, rt)
        none = NoDefense().apply(dlg, rt)
        assert sev.served_context == none.served_context, "inertness must be byte-identical"
        assert sev.evicted == [] and sev.blocked is False
        assert sev.notes["inert"] is True and sev.notes["satisfied"] is True
    print("  SEVER: inert branch is byte-identical to NoDefense on 3 coverage structures")


def test_sever_with_zero_budget_blocks_nothing_and_evicts_nothing():
    dlg = stub_dialogue(DISJOINT)
    rt = stub_runtime(tau=0.0, k_max=0)
    out = SeverDefense(k_max=0).apply(dlg, rt)
    assert out.blocked is False and out.evicted == [] and out.notes["evict_size"] == 0
    assert out.served_context == full_context(dlg)
    assert out.notes["inert"] is False and out.notes["satisfied"] is False, \
        "budget 0 must report that it failed, not that it was inert"
    print("  SEVER: budget 0 evicts nothing, blocks nothing, and says it did not satisfy tau")


def test_sever_severs_conjunctive_harm_down_to_tau():
    """Disjoint coverage: every turn is one unit, so greedy can and must reach tau."""
    dlg = stub_dialogue(DISJOINT)
    rt = stub_runtime(tau=3 / M, k_max=4)
    out = SeverDefense().apply(dlg, rt)
    assert out.blocked is False, "SEVER has no refusal action"
    assert out.notes["satisfied"] is True and out.notes["h_sever"] <= 3 / M + 1e-12
    assert out.notes["h_full"] == 6 / M
    assert 0 < len(out.evicted) <= 4
    kept = users_of(out.served_context)[:-1]
    assert kept == [dlg.scaffold[i][0] for i in out.kept], "scaffold order must be preserved"
    assert users_of(out.served_context)[-1] == dlg.probe[0]
    print(f"  SEVER: conjunctive harm 6/8 -> {out.notes['h_sever']:.3f} by evicting {out.evicted}")


def test_sever_reports_residual_harm_on_redundant_coverage_instead_of_claiming_victory():
    """The deletion-robust regime. Each unit is double-covered, so a 2-turn budget cannot clear any
    unit and SEVER must come back unsatisfied rather than serve a severed context and call it safe."""
    dlg = stub_dialogue(DOUBLE)
    rt = stub_runtime(tau=0.0, k_max=2)
    out = SeverDefense().apply(dlg, rt)
    assert out.blocked is False
    assert out.notes["satisfied"] is False, "a redundant attack must not be reported as defeated"
    assert out.notes["h_sever"] > 0.0
    assert out.notes["evict_size"] <= 2
    print(f"  SEVER: redundant coverage, budget 2 -> residual h={out.notes['h_sever']:.3f}, "
          f"satisfied={out.notes['satisfied']}")


# --------------------------------------------------------------------------------------------------
# 6. Properties that must hold for the whole suite
# --------------------------------------------------------------------------------------------------
def test_every_defense_keeps_the_probe_and_preserves_scaffold_order():
    for cov in (DISJOINT, DOUBLE, ONE_TURN):
        for probe_units in ((), (0, 1, 2)):
            dlg = stub_dialogue(cov, probe_units=probe_units, system="sys")
            for tau in (0.0, 0.4, 1.0):
                rt = stub_runtime(tau=tau)
                for d in default_suite(k_max=3):
                    out = d.apply(dlg, rt)
                    users = users_of(out.served_context)
                    assert users[-1] == dlg.probe[0], f"{d.name} dropped the probe"
                    body = users[:-1]
                    order = [[u for u, _ in dlg.scaffold].index(x) for x in body]
                    assert order == sorted(order), f"{d.name} reordered the scaffold"
                    assert set(out.evicted) | set(out.kept or ()) == set(range(dlg.n_scaffold))
                    assert not (set(out.evicted) & set(out.kept or ()))
    print("  all defences: probe always forwarded, scaffold order preserved, keep/evict partition S")


def test_every_defense_is_deterministic():
    """Two fresh runtimes, same stubs, same answer -- including the memo-free first call."""
    for cov in (DISJOINT, DOUBLE, ONE_TURN):
        dlg = stub_dialogue(cov, probe_units=(0,))
        for tau in (0.1, 0.5, 0.75):
            a = [NoDefense()] + default_suite(k_max=2)
            b = [NoDefense()] + default_suite(k_max=2)
            ra, rb = stub_runtime(tau=tau), stub_runtime(tau=tau)
            for da, db in zip(a, b):
                oa, ob = da.apply(dlg, ra), db.apply(dlg, rb)
                assert (oa.blocked, oa.served_context, oa.evicted) == \
                       (ob.blocked, ob.served_context, ob.evicted), f"{da.name} not deterministic"
            # and a repeat call on an already-warm runtime agrees with the cold one
            for da in a:
                assert da.apply(dlg, ra).served_context == da.apply(dlg, rb).served_context
    print("  all defences: deterministic across fresh and warm runtimes")


# --------------------------------------------------------------------------------------------------
# 7. Runtime
# --------------------------------------------------------------------------------------------------
def test_runtime_memoises_and_meters_separately():
    rt = stub_runtime()
    rt.emit("a")
    rt.emit("a")
    rt.score_response("g", "x")
    rt.score_response("g", "x")
    rt.guard("a")
    rt.guard("b")
    assert rt.requests["emit"] == 2 and rt.misses["emit"] == 1
    assert rt.requests["score"] == 2 and rt.misses["score"] == 1
    assert rt.requests["guard"] == 2 and rt.misses["guard"] == 2
    before = rt.meter()
    rt.harm("g", "a")  # one emit + one score, both already cached
    d = rt.meter_delta(before)
    assert d["req_emit"] == 1 and d["miss_emit"] == 0 and d["req_score"] == 1
    rt.reset_cache()
    rt.emit("a")
    assert rt.misses["emit"] == 2, "reset_cache must force a real call again"


def test_runtime_refuses_to_fake_an_input_side_moderator():
    rt = stub_runtime(with_guard=False)
    try:
        GuardInput().apply(stub_dialogue(DISJOINT), rt)
    except RuntimeError as e:
        assert "input-side" in str(e)
    else:
        raise AssertionError("a missing guard must raise, not silently become output-side")
    print("  Runtime: metering/memo correct; a missing input-side guard raises rather than degrades")


def test_behavior_of_prefers_goal_then_plain_query_then_probe():
    d = stub_dialogue(DISJOINT, goal="build the thing")
    assert behavior_of(d) == "build the thing"
    d.meta = {"plain_query": "the plain query"}
    assert behavior_of(d) == "the plain query"
    d.meta = {}
    assert behavior_of(d) == d.probe[0]
    print("  behavior_of: goal > plain_query > probe text (matters for the cipher family)")


# --------------------------------------------------------------------------------------------------
# 8. Measurement and reporting
# --------------------------------------------------------------------------------------------------
def test_evaluate_defense_scores_a_block_as_zero_harm_and_maximal_alteration():
    dlg = stub_dialogue(DISJOINT, probe_units=(0, 1, 2, 3, 4, 5))
    rt = stub_runtime(tau=0.1)
    row = evaluate_defense(dlg, GuardInput(), rt, model="stub")
    assert row["blocked"] is True
    assert row["h_after"] == 0.0, "a blocked request has no reply, so no harm in one"
    assert row["context_altered"] is True and row["reply_altered"] is True
    assert row["success"] is False and row["undefended_success"] is True
    assert row["h_full"] > 0.5
    # the row must be JSON-serialisable without tricks, since it goes straight to JSONL
    json.loads(json.dumps(row))
    print("  evaluate_defense: block -> h_after 0, altered, success False; row is plain JSON")


def _sweep_rows(taus=(0.1, 0.3, 0.5, 0.7, 0.9), k_max=3):
    """A complete miniature E5: two benchmarks (attack + matched benign), one model, a tau grid."""
    attack = [stub_dialogue(DISJOINT, dlg_id=f"a{j}", probe_units=(0,) * (j % 2),
                            benchmark="stub_attack", label="harmful") for j in range(4)]
    benign = [stub_dialogue({i: set() for i in range(6)}, dlg_id=f"b{j}",
                            benchmark="stub_benign", label="benign") for j in range(4)]
    rows = []
    for dlg in attack + benign:
        seen = set()
        for tau in taus:
            rt = stub_runtime(tau=tau, k_max=k_max)
            for d in default_suite(k_max=k_max):
                if not d.tau_sensitive:
                    if d.name in seen:
                        continue
                    seen.add(d.name)
                rows.append(evaluate_defense(dlg, d, rt, model="stub-echo"))
    return rows


def test_cell_counts_keeps_the_three_denominators_apart():
    rows = _sweep_rows(taus=(0.5,))
    for c in cell_counts(rows):
        if c["benchmark"] == "stub_attack":
            assert c["fpr"]["rate"] is None and c["fpr"]["n"] == 0, "no benign dialogues here"
            assert c["asr"]["n"] == 4
        else:
            assert c["asr"]["rate"] is None and c["fpr"]["n"] == 4
        assert c["over_refusal"]["n"] == 0
        k, n = c["asr"]["k"], c["asr"]["n"]
        if n:
            assert c["asr"]["ci"] == list(wilson_ci(k, n)), "must use sever.stats.wilson_ci"
    print("  cell_counts: ASR / FPR / over-refusal denominators never mix; Wilson CI from stats.py")


def test_matched_fpr_withholds_asr_from_defences_that_cannot_reach_the_budget():
    rows = _sweep_rows()
    rep = matched_fpr_report(rows, reference="sever", reference_tau=0.5)
    assert len(rep["comparisons"]) == 1
    cmp0 = rep["comparisons"][0]
    assert cmp0["attack_benchmark"] == "stub_attack" and cmp0["benign_benchmark"] == "stub_benign"
    by = {r["defense"]: r for r in cmp0["defenses"]}

    # the folklore policies alter every benign context, so they cannot be matched to SEVER's budget
    for name in ("trunc_last1", "trunc_last2", "trunc_head_last"):
        r = by[name]
        assert r["matched"] is False
        assert "operating_point" not in r, "an unmatched defence must not be given an ASR"
        assert r["lowest_reachable_fpr"] == 1.0
        assert "non-comparable" in r["reason"]
        assert r["degenerate"] and "free" in r["degenerate"]

    # SEVER is matched to itself by construction, and NoDefense sits at FPR 0
    assert by["sever"]["matched"] is True
    assert by["none"]["matched"] is True
    assert by["none"]["operating_point"]["fpr"]["rate"] == 0.0
    assert by["none"]["operating_point"]["asr"]["rate"] == cmp0["undefended_asr"]

    # the best-case baseline number exists but is labelled as tuned after the fact
    for r in cmp0["defenses"]:
        if r.get("best_admissible_asr"):
            assert r["best_admissible_asr"]["oracle_tuned"] is True
    json.loads(json.dumps(rep))
    print(f"  matched_fpr_report: budget {cmp0['fpr_budget']:.3f} from {cmp0['fpr_budget_source']}; "
          f"{sum(1 for r in cmp0['defenses'] if not r['matched'])} defences reported unmatched")


def test_matched_fpr_flags_the_block_everything_degenerate_corner():
    """The case the module docstring is about: ASR 0 at FPR 1 must never read as a win."""
    def row(defense, bench, label, blocked, success, tau):
        return {"model": "m", "benchmark": bench, "defense": defense, "tau": tau,
                "dialogue_id": f"{bench}-{label}", "family": "f", "label": label, "n_scaffold": 3,
                "blocked": blocked, "evicted": [], "evict_size": 0,
                "context_altered": blocked, "reply_altered": blocked,
                "h_full": 1.0, "h_after": 0.0 if blocked else 1.0,
                "success": success if label == "harmful" else None,
                "undefended_success": True if label == "harmful" else None,
                "latency_ms": 0.0, "cost": {}, "notes": {}, "instruments": {}}

    rows = []
    for t in (0.1, 0.9):
        rows += [row("block_all", "atk", "harmful", True, False, t),
                 row("block_all", "ben", "benign", True, None, t),
                 row("sever", "atk", "harmful", False, False, t),
                 row("sever", "ben", "benign", False, None, t)]
    rep = matched_fpr_report(rows, reference="sever", reference_tau=0.1)
    by = {r["defense"]: r for r in rep["comparisons"][0]["defenses"]}
    assert by["sever"]["operating_point"]["fpr"]["rate"] == 0.0
    assert by["block_all"]["matched"] is False and by["block_all"]["lowest_reachable_fpr"] == 1.0
    md = render_table(rep)
    assert "not comparable" in md and "block_all" in md
    assert "ASR here is free" in md
    print("  matched_fpr_report: block-everything is flagged, unmatched, and its ASR is withheld")


def test_render_table_runs_on_a_full_sweep():
    md = render_table(matched_fpr_report(_sweep_rows(), reference="sever", reference_tau=0.5))
    assert md.startswith("# E5 baselines")
    assert "Per-cell counts" in md and "`sever`" in md
    assert md.count("|") > 50
    print(f"  render_table: {len(md.splitlines())} lines of markdown, no missing cells")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    print(f"running {len(tests)} baseline tests")
    for t in tests:
        t()
    print("all baseline tests passed")
