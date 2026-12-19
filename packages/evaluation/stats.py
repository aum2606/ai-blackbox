"""Small, seeded statistics for the evaluation. Intervals are over cases, not over runs."""

import random
from collections.abc import Sequence
from statistics import fmean, pstdev

RESAMPLES = 10_000
SEED = 42


def bootstrap_ci(
    groups: Sequence[Sequence[float]],
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """95% percentile interval of the mean of all values, resampling whole groups (cases)."""
    rng = random.Random(seed)  # noqa: S311 - a reproducible resample, not security
    n = len(groups)
    means = sorted(
        fmean([v for g in (groups[rng.randrange(n)] for _ in range(n)) for v in g])
        for _ in range(resamples)
    )
    low = means[int(alpha / 2 * resamples)]
    high = means[min(int((1 - alpha / 2) * resamples), resamples - 1)]
    return low, high


def jaccard(a: set[int], b: set[int]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def mean_and_pstdev(values: Sequence[float]) -> tuple[float, float]:
    """Mean and population standard deviation (the 3 wordings are the whole population)."""
    return fmean(values), pstdev(values)
