"""One INFO line per timed stage, so the end-of-meeting path can be measured from daemon.log.

Format: `timing stage=<name> secs=<float> key=value ...`, which splits on spaces and "=".
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager

log = logging.getLogger("meetscribe.timing")


def log_stage(name: str, secs: float, **fields: object) -> None:
    extra = "".join(f" {k}={v:.2f}" if isinstance(v, float) else f" {k}={v}" for k, v in fields.items())
    log.info("timing stage=%s secs=%.3f%s", name, secs, extra)


@contextmanager
def timed(name: str, **fields: object) -> Iterator[dict[str, object]]:
    """Times the block and logs it, even when it raises. Add fields to the yielded dict."""
    t0 = time.monotonic()
    try:
        yield fields
    finally:
        log_stage(name, time.monotonic() - t0, **fields)
