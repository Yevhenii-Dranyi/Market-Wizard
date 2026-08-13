"""
test_atomic_io.py — pin core.atomic_io.atomic_replace's retry contract.

Added 2026-08-13 alongside the Windows-portability pass: config.py,
daily_risk_accumulator.py, and data_sync.py all now route their
tmp-then-rename atomic writes through this helper instead of calling
os.replace directly, so a transient WinError-5/32 lock (antivirus,
indexer) gets a few retries instead of a hard failure.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from core.atomic_io import atomic_replace


def test_happy_path_replaces_file(tmp_path):
    src = tmp_path / "a.tmp"
    dst = tmp_path / "a.txt"
    src.write_text("new", encoding="utf-8")
    dst.write_text("old", encoding="utf-8")

    atomic_replace(src, dst)

    assert dst.read_text(encoding="utf-8") == "new"
    assert not src.exists()


def test_happy_path_dst_missing(tmp_path):
    """os.replace works fine even when dst doesn't exist yet."""
    src = tmp_path / "a.tmp"
    dst = tmp_path / "a.txt"
    src.write_text("new", encoding="utf-8")

    atomic_replace(src, dst)

    assert dst.read_text(encoding="utf-8") == "new"


def test_retries_on_transient_permission_error(tmp_path, monkeypatch):
    """First N-1 calls raise PermissionError (simulating a transient
    Windows lock); the call that finally succeeds should still result
    in the file being replaced, with no error raised to the caller."""
    src = tmp_path / "a.tmp"
    dst = tmp_path / "a.txt"
    src.write_text("new", encoding="utf-8")
    dst.write_text("old", encoding="utf-8")

    import core.atomic_io as atomic_io_mod
    real_replace = atomic_io_mod.os.replace
    calls = {"n": 0}

    def flaky_replace(s, d):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("simulated transient WinError 5")
        return real_replace(s, d)

    monkeypatch.setattr(atomic_io_mod.os, "replace", flaky_replace)

    atomic_replace(src, dst, retries=5, backoff_s=0.001)

    assert calls["n"] == 3
    assert dst.read_text(encoding="utf-8") == "new"


def test_persistent_permission_error_propagates(tmp_path, monkeypatch):
    """A lock that never clears within the retry budget must raise —
    silently swallowing it would hide a real problem."""
    src = tmp_path / "a.tmp"
    dst = tmp_path / "a.txt"
    src.write_text("new", encoding="utf-8")

    import core.atomic_io as atomic_io_mod

    def always_fails(s, d):
        raise PermissionError("simulated persistent lock")

    monkeypatch.setattr(atomic_io_mod.os, "replace", always_fails)

    with pytest.raises(PermissionError):
        atomic_replace(src, dst, retries=3, backoff_s=0.001)


def test_non_permission_error_is_not_retried(tmp_path, monkeypatch):
    """A generic OSError (e.g. disk full, simulated rename failure in
    other tests' fault-injection) must propagate immediately, not be
    mistaken for the transient-lock case."""
    src = tmp_path / "a.tmp"
    dst = tmp_path / "a.txt"
    src.write_text("new", encoding="utf-8")

    import core.atomic_io as atomic_io_mod
    calls = {"n": 0}

    def fails_with_os_error(s, d):
        calls["n"] += 1
        raise OSError("simulated non-permission failure")

    monkeypatch.setattr(atomic_io_mod.os, "replace", fails_with_os_error)

    with pytest.raises(OSError):
        atomic_replace(src, dst, retries=5, backoff_s=0.001)
    assert calls["n"] == 1  # no retry on a non-PermissionError


def test_default_retries_and_backoff_are_bounded():
    """Sanity: defaults keep total worst-case wait sub-second, not a
    silent multi-second stall in latency-sensitive paths (e.g. the
    live runner's per-tick loop, once/if this is ever used there)."""
    from core.atomic_io import DEFAULT_BACKOFF_S, DEFAULT_RETRIES
    worst_case_wait = sum(
        DEFAULT_BACKOFF_S * (i + 1) for i in range(DEFAULT_RETRIES - 1)
    )
    assert worst_case_wait < 1.0
