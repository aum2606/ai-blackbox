"""Candidate feature labels from the fixture tokens that activate a feature most (ADR-012).

A label is an *inference* from a small corpus. It is stored ``unverified`` with references to every
context it came from, so a reader can check it (ADD §7.5). Pure Python: no torch.
"""

from collections import Counter
from dataclasses import asdict, dataclass

LABELING_METHOD = "fixture_max_activation_v1"
TOP_CONTEXTS = 5


@dataclass(frozen=True)
class Context:
    case_id: str
    question_variant: int
    document_version: int
    position: int
    token: str
    value: float

    def sort_key(self) -> tuple[float, str, int, int, int]:
        return (
            -self.value,
            self.case_id,
            self.question_variant,
            self.document_version,
            self.position,
        )

    def as_evidence(self) -> dict[str, object]:
        return asdict(self)


class TopContexts:
    """Keeps each feature's strongest contexts; ties are broken by location, so reruns agree."""

    def __init__(self, limit: int = TOP_CONTEXTS) -> None:
        self._limit = limit
        self._by_feature: dict[int, list[Context]] = {}

    def add(self, feature_id: int, context: Context) -> None:
        kept = self._by_feature.setdefault(feature_id, [])
        kept.append(context)
        kept.sort(key=Context.sort_key)
        del kept[self._limit :]

    def items(self) -> list[tuple[int, list[Context]]]:
        return sorted(self._by_feature.items())


def label_for(contexts: list[Context]) -> str:
    """The most frequent tokens among the strongest contexts, e.g. ``tokens: " units" x3``."""
    counts = Counter(c.token for c in contexts)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:3]
    return "tokens: " + ", ".join(f'"{token}" x{n}' for token, n in ranked)
