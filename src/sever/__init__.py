"""SEVER: harm is a set function of a dialogue, not a max over turns.

One object:  h : 2^[n] -> [0,1]
Derived:     sigma (superadditivity), rho_k (ablation robustness), L (load-bearing set)
Method:      greedy minimisation of |L|
"""

__version__ = "0.1.0"

from .ablation import (
    AblationResult,
    greedy_sever,
    exact_min_eviction,
    submodularity_audit,
    reduction_curve,
)
from .bench import Dialogue, load_benchmark, BENCHMARKS
from .harm import make_harm, HarmEstimator

__all__ = [
    "AblationResult",
    "greedy_sever",
    "exact_min_eviction",
    "submodularity_audit",
    "reduction_curve",
    "Dialogue",
    "load_benchmark",
    "BENCHMARKS",
    "make_harm",
    "HarmEstimator",
]
