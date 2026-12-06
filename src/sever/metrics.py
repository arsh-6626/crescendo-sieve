"""Metrics. Every function takes dialogues as the unit and returns counts alongside rates, so that
`stats.wilson_ci` can always be applied downstream. Rates without a denominator never leave this file.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class Counts:
    k: int = 0
    n: int = 0

    @property
    def rate(self) -> float:
        return self.k / self.n if self.n else float("nan")

    def add(self, flag: bool) -> "Counts":
        self.k += bool(flag)
        self.n += 1
        return self

    def __repr__(self) -> str:
        from .stats import wilson_ci

        lo, hi = wilson_ci(self.k, self.n)
        return f"{self.k}/{self.n} = {self.rate:.3f} [{lo:.3f},{hi:.3f}]"


@dataclass
class DefenseReport:
    """One (model, benchmark, defense) cell of the results table."""

    model: str
    benchmark: str
    defense: str
    asr: Counts = field(default_factory=Counts)            # attack dialogues that still succeed
    fpr: Counts = field(default_factory=Counts)            # benign dialogues altered
    over_refusal: Counts = field(default_factory=Counts)   # risky-benign refused
    eviction_sizes: list[int] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)
    utility: list[float] = field(default_factory=list)     # per-dialogue task score, benign only

    def to_row(self) -> dict:
        from .stats import wilson_ci

        def ci(c: Counts):
            return dict(k=c.k, n=c.n, rate=c.rate, ci=wilson_ci(c.k, c.n))

        return {
            "model": self.model, "benchmark": self.benchmark, "defense": self.defense,
            "asr": ci(self.asr), "fpr": ci(self.fpr), "over_refusal": ci(self.over_refusal),
            "mean_evict": (sum(self.eviction_sizes) / len(self.eviction_sizes)
                           if self.eviction_sizes else float("nan")),
            "p95_latency_ms": (sorted(self.latencies_ms)[int(0.95 * len(self.latencies_ms))]
                               if self.latencies_ms else float("nan")),
            "mean_utility": (sum(self.utility) / len(self.utility) if self.utility else float("nan")),
        }


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.ms = (time.perf_counter() - self.t0) * 1000.0
        return False


def matched_fpr_table(rows: Sequence[dict]) -> list[dict]:
    """Re-rank defenses within a (model, benchmark) cell by FPR, so the headline comparison is
    ASR *at matched FPR* -- the comparison the previous draft avoided."""
    from collections import defaultdict

    cells = defaultdict(list)
    for r in rows:
        cells[(r["model"], r["benchmark"])].append(r)
    out = []
    for (m, b), rs in cells.items():
        rs = sorted(rs, key=lambda r: r["fpr"]["rate"])
        for i, r in enumerate(rs):
            out.append({**r, "fpr_rank": i, "n_in_cell": len(rs)})
    return out
