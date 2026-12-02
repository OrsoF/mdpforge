"""Finite Markov decision process models and solvers with NumPy and SciPy."""

from collections.abc import Sequence as _Sequence

from mdpforge.core.benchmark import _MODEL_CATALOGUES, _SOLVER_CATALOGUES, Benchmark
from mdpforge.core.benchmark_result import BenchmarkResult
from mdpforge.core.mdp import MDP, _validate_criterion
from mdpforge.core.scaling_benchmark import ScalingBenchmark

__all__ = [
    "Benchmark",
    "ScalingBenchmark",
    "BenchmarkResult",
    "MDP",
    "list_models",
    "list_solvers",
]


def list_models(
    category: str | None = None,
    *,
    size: str | None = None,
    available: bool | None = None,
    criterion: str = "discounted",
) -> list[dict]:
    """List model metadata for a reward criterion.

    category: A catalogue task category or None for all categories.
    size: tiny, small, medium, large or None for all sizes.
    available: True for recipes, False for unavailable sources, None for both.
    criterion: discounted, total or average. Average reuses discounted models.
    """
    _validate_criterion(criterion)
    return _MODEL_CATALOGUES[criterion].list_models(
        category, size=size, available=available
    )


def list_solvers(
    *,
    family: str | _Sequence[str] | None = None,
    backend: str | _Sequence[str] | None = None,
    criterion: str = "discounted",
) -> list[dict]:
    """List solver metadata for a reward criterion.

    family: Solver family name, sequence of names or None for all families.
    backend: Backend name, sequence of names or None for all backends.
    criterion: discounted, total or average.
    """
    _validate_criterion(criterion)
    return _SOLVER_CATALOGUES[criterion].list_solvers(family=family, backend=backend)
