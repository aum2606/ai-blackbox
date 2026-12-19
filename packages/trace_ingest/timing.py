"""Time spent persisting spans and events, for the Rust gate (ADD §15). Cheap and always on."""

import time
from collections.abc import Iterator
from contextlib import contextmanager


class Stopwatch:
    def __init__(self) -> None:
        self.total = 0.0
        self.calls = 0

    @contextmanager
    def measure(self) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.total += time.perf_counter() - start
            self.calls += 1


INGEST = Stopwatch()
