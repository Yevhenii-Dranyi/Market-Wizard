"""
atomic_io.py — Windows-safe atomic file replace.

`os.replace(src, dst)` (and `Path.replace`) is atomic on POSIX and on
Windows alike *in principle*, but on Windows it can transiently raise
``PermissionError: [WinError 5]`` (access denied) or ``[WinError 32]``
(file in use) when something else — most commonly an antivirus scan,
a search indexer, or a backup tool briefly opening the just-written
temp file or the destination — holds a short-lived handle open. This
is a well-known Windows filesystem quirk, not a logic bug: the rename
itself is valid, it's just contended for a few milliseconds.

POSIX rename() has no such failure mode (the OS lets you rename over
an open file unconditionally), which is why this was never seen while
the bot only ran on macOS/Linux — see the addendum in
docs/trading-bot/00_DECISIONS.md about the Windows dev-machine
portability pass.

`atomic_replace` wraps `os.replace` with a short bounded retry so a
transient few-millisecond lock doesn't turn into a hard failure, while
still surfacing a real, persistent permission problem as an error
instead of masking it.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

DEFAULT_RETRIES = 5
DEFAULT_BACKOFF_S = 0.05  # 50ms, 100ms, 150ms, ... — bounded, sub-second total


def atomic_replace(
    src: str | Path,
    dst: str | Path,
    *,
    retries: int = DEFAULT_RETRIES,
    backoff_s: float = DEFAULT_BACKOFF_S,
) -> None:
    """os.replace(src, dst) with bounded retry on transient WinError 5/32.

    On POSIX this succeeds on the first attempt every time (rename() has
    no such failure mode) — the retry loop is a no-op there. On Windows,
    if a transient lock clears within the retry window we succeed
    silently; if it doesn't (a real, persistent lock), the last
    PermissionError propagates unchanged so callers see a real failure
    rather than a swallowed one.
    """
    src, dst = Path(src), Path(dst)
    last_err: PermissionError | None = None
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(backoff_s * (attempt + 1))
    assert last_err is not None
    raise last_err
