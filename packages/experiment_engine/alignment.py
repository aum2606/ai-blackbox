"""Which token positions of the clean and stale prompts mean the same thing (ADD §5.5, ADR-013).

Clean and stale prompts tokenize to different lengths, so position N is not comparable across runs.
Only the common prefix, the first differing token and the common suffix may be patched.
"""

from dataclasses import dataclass


class ExperimentError(Exception):
    """Invalid or failed experiment; ``code`` is the structured error type reported by the API."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Alignment:
    prefix: int  # identical leading tokens
    suffix: int  # identical trailing tokens, never overlapping the prefix
    clean_length: int
    corrupt_length: int


def align(clean_ids: list[int], corrupt_ids: list[int]) -> Alignment:
    shortest = min(len(clean_ids), len(corrupt_ids))
    prefix = 0
    while prefix < shortest and clean_ids[prefix] == corrupt_ids[prefix]:
        prefix += 1
    suffix = 0
    while suffix < shortest - prefix and clean_ids[-1 - suffix] == corrupt_ids[-1 - suffix]:
        suffix += 1
    return Alignment(prefix, suffix, len(clean_ids), len(corrupt_ids))


def resolve_site(alignment: Alignment, site: str) -> tuple[int, int]:
    """Positions (clean, corrupt) for ``first_divergent``, ``prefix:i`` or ``suffix:j``."""
    kind, _, number = site.partition(":")
    if kind == "first_divergent" and not number:
        if alignment.prefix < min(alignment.clean_length, alignment.corrupt_length):
            return alignment.prefix, alignment.prefix
    elif kind == "prefix" and number.isdecimal():
        if int(number) < alignment.prefix:
            return int(number), int(number)
    elif kind == "suffix" and number.isdecimal() and 1 <= int(number) <= alignment.suffix:
        j = int(number)  # suffix:1 is the final token
        return alignment.clean_length - j, alignment.corrupt_length - j
    raise ExperimentError("ALIGNMENT_AMBIGUOUS", f"{site!r} is not an aligned position")


def control_sites(alignment: Alignment, target: tuple[int, int]) -> list[tuple[int, int]]:
    """Other suffix positions. Prefix residuals are identical in both runs, so they test nothing."""
    sites = [
        (alignment.clean_length - j, alignment.corrupt_length - j)
        for j in range(1, alignment.suffix + 1)
    ]
    others = [site for site in sites if site != target]
    if not others:
        raise ExperimentError("ALIGNMENT_AMBIGUOUS", "no aligned position left for the control")
    return others
