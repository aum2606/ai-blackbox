"""Trials and the statistics derived from them (ADD §7.6). Every number is from a stored trial."""

from dataclasses import dataclass
from typing import Any

SHAM_TOLERANCE = 1e-5  # sham patch must leave the metric unchanged
RECOVERY_MIN_DENOMINATOR = 0.1  # below this, normalised recovery would exaggerate noise


@dataclass(frozen=True)
class Trial:
    condition: str  # clean | corrupt | patch | sham | random_site
    repeat: int
    target_logit: float
    alternative_logit: float
    layer: int | None = None
    clean_position: int | None = None
    corrupt_position: int | None = None

    @property
    def metric(self) -> float:
        return self.target_logit - self.alternative_logit


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarize(trials: list[Trial]) -> dict[str, Any]:
    """Raw effect first; recovery only when meaningful. Failed controls are reported, kept."""
    metrics: dict[str, dict[int, float]] = {}
    for trial in trials:
        metrics.setdefault(trial.condition, {})[trial.repeat] = trial.metric
    repeats = sorted(metrics["corrupt"])
    delta = {
        name: [metrics[name][r] - metrics["corrupt"][r] for r in repeats]
        for name in ("patch", "sham", "random_site")
    }
    clean = _mean(list(metrics["clean"].values()))
    corrupt = _mean(list(metrics["corrupt"].values()))
    gap = clean - corrupt
    recovery, reason = None, None
    if abs(gap) >= RECOVERY_MIN_DENOMINATOR:
        recovery = _mean(delta["patch"]) / gap
    else:
        reason = f"|clean - corrupt| = {abs(gap):.4f} is below {RECOVERY_MIN_DENOMINATOR}"
    sham_max = max(abs(v) for v in delta["sham"])
    failures = (
        []
        if sham_max <= SHAM_TOLERANCE
        else [f"sham patch moved the metric by {sham_max:.3g} (tolerance {SHAM_TOLERANCE:g})"]
    )
    return {
        "repeats": len(repeats),
        "m_clean": clean,
        "m_corrupt": corrupt,
        "delta_patch": _mean(delta["patch"]),
        "delta_patch_values": delta["patch"],
        "recovery": recovery,
        "recovery_reason": reason,
        "sham_delta_max_abs": sham_max,
        "random_site": {
            "mean": _mean(delta["random_site"]),
            "min": min(delta["random_site"]),
            "max": max(delta["random_site"]),
            "values": delta["random_site"],
        },
        "controls_passed": not failures,
        "control_failures": failures,
    }
