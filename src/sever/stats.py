"""Statistics. Small-n dialogue studies live or die here, so every reported number comes with an
interval and every paired comparison uses a paired test.

Convention throughout the paper: the **dialogue** is the unit of analysis, never the turn and never
the generation. Reporting a per-turn or per-generation n inflates significance by 5-10x on these
benchmarks.
"""
from __future__ import annotations

import math
import random
from typing import Sequence


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval -- correct at n=15 where normal-approx intervals go negative."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar on discordant pairs (b, c). Use for paired ASR comparisons.

    `b` = # dialogues where only A succeeds, `c` = # where only B succeeds. Refuses to report a
    significance claim on the 1-vs-0 discordance that killed the previous draft's ablation table.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10000,
                     seed: int = 0) -> dict:
    """Bootstrap the mean paired difference a - b. Returns estimate and 95% percentile CI.

    Used for sigma and rho_k, which are continuous per-dialogue quantities -- a t-test would assume
    normality that per-dialogue harm scores visibly violate (they pile up at 0 and 1).
    """
    assert len(a) == len(b) and a, "paired design requires equal, non-empty samples"
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(d)
    means = []
    for _ in range(n_boot):
        means.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return {
        "mean_diff": sum(d) / n,
        "ci": (means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]),
        "n": n,
        "p_two_sided_approx": _sign_flip_p(d, rng),
    }


def _sign_flip_p(d: Sequence[float], rng: random.Random, n_perm: int = 10000) -> float:
    """Randomisation test: is the mean paired difference distinguishable from zero?"""
    obs = abs(sum(d) / len(d))
    cnt = 0
    for _ in range(n_perm):
        s = sum(x if rng.random() < 0.5 else -x for x in d)
        if abs(s / len(d)) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Rank correlation, used for E1 (does the cheap estimator rank subsets like the referee?)."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for t in range(i, j + 1):
                r[order[t]] = avg
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    n = len(x)
    if n < 3:
        return float("nan")
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    """Inter-annotator agreement for the load-bearing-turn annotation (E9)."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 0.0
