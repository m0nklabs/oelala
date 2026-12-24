"""Regression tests for ``_parse_mtime`` media timestamp parsing.

The backend service interpreter has no ``python-dateutil`` installed, so the
former optional import made every ISO media timestamp parse as ``0.0`` and
disabled date sorting in the My Media view.
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

from app import _parse_mtime  # noqa: E402


@pytest.fixture(autouse=True)
def _block_dateutil(monkeypatch):
    """Simulate a test interpreter without python-dateutil.

    The backend service interpreter has no dateutil installed. Blocking the
    import here keeps the regression deterministic even when the test
    interpreter happens to have dateutil as a transitive dependency: the
    pre-fix parser returns 0.0 instead of passing every case unchanged.
    """
    monkeypatch.setitem(sys.modules, "dateutil", None)
    monkeypatch.setitem(sys.modules, "dateutil.parser", None)


@pytest.mark.parametrize(
    "value",
    [
        "2026-12-24T12:00:00Z",
        "2026-12-24T12:00:00+00:00",
        "2026-12-24T14:00:00+02:00",
        "2026-12-24T12:00:00.000000+00:00",
    ],
)
def test_iso_strings_parse_to_same_nonzero_timestamp(value):
    """ISO-8601 strings with UTC designator or offsets yield the instant."""
    expected = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc).timestamp()
    parsed = _parse_mtime(value)
    assert parsed > 0.0
    assert parsed == expected


def test_iso_fractional_seconds_and_date_only_are_parsed():
    """Fractional seconds and date-only strings still produce timestamps."""
    exact = datetime(2026, 12, 24, 12, 0, 0, 123456, tzinfo=timezone.utc).timestamp()
    assert _parse_mtime("2026-12-24T12:00:00.123456Z") == pytest.approx(exact)

    # Date-only values are naive midnight in the server's local timezone.
    parsed_date = _parse_mtime("2026-12-24")
    assert parsed_date > 0.0
    assert parsed_date == pytest.approx(datetime(2026, 12, 24).timestamp())


def test_naive_iso_string_matches_naive_datetime():
    """Naive ISO strings keep the existing local-time timestamp() behavior."""
    naive = datetime(2026, 12, 24, 12, 0, 0)
    parsed = _parse_mtime("2026-12-24T12:00:00")
    assert parsed > 0.0
    assert parsed == naive.timestamp()
    assert parsed == _parse_mtime(naive)


def test_datetime_inputs_use_timestamp():
    """Aware and naive datetime objects keep their timestamp() values."""
    aware = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone(timedelta(hours=2)))
    naive = datetime(2026, 12, 24, 12, 0, 0)
    assert _parse_mtime(aware) == aware.timestamp()
    assert _parse_mtime(naive) == naive.timestamp()
    assert _parse_mtime(aware) > 0.0
    assert _parse_mtime(naive) > 0.0


def test_distinct_media_dates_sort_in_order():
    """Two distinct media dates produce different mtimes that sort correctly."""
    older = "2025-11-02T09:30:00+00:00"
    newer = "2026-12-24T16:00:00Z"
    older_mtime = _parse_mtime(older)
    newer_mtime = _parse_mtime(newer)

    assert older_mtime > 0.0
    assert newer_mtime > 0.0
    assert older_mtime < newer_mtime

    items = [
        {"name": "newer.mp4", "mtime": newer_mtime},
        {"name": "older.mp4", "mtime": older_mtime},
    ]
    ascending = sorted(items, key=lambda item: item["mtime"])
    descending = sorted(items, key=lambda item: item["mtime"], reverse=True)
    assert [item["name"] for item in ascending] == ["older.mp4", "newer.mp4"]
    assert [item["name"] for item in descending] == ["newer.mp4", "older.mp4"]


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "   ",
        "not-a-date",
        "2026-13-45T99:99:99Z",
        "2026-12-24T12:00:00+99:99",
        123,
        {},
        [],
    ],
)
def test_invalid_or_missing_values_return_zero(value):
    """Invalid, empty or missing values degrade to 0.0 instead of raising."""
    assert _parse_mtime(value) == 0.0
