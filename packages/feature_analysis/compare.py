"""Compare the top-k features of two activations. Measurements only: no causal reading (ADR-005)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SharedFeature:
    feature_id: int
    value_a: float
    value_b: float


@dataclass(frozen=True)
class Comparison:
    jaccard: float  # |shared| / |union| of the two feature sets
    shared: tuple[SharedFeature, ...]  # largest value change first
    only_a: tuple[tuple[int, float], ...]
    only_b: tuple[tuple[int, float], ...]


def compare_features(a: list[tuple[int, float]], b: list[tuple[int, float]]) -> Comparison:
    values_a, values_b = dict(a), dict(b)
    union = values_a.keys() | values_b.keys()
    common = values_a.keys() & values_b.keys()
    return Comparison(
        jaccard=len(common) / len(union) if union else 1.0,
        shared=tuple(
            SharedFeature(f, values_a[f], values_b[f])
            for f in sorted(common, key=lambda f: (-abs(values_a[f] - values_b[f]), f))
        ),
        only_a=tuple((f, v) for f, v in a if f not in values_b),
        only_b=tuple((f, v) for f, v in b if f not in values_a),
    )
