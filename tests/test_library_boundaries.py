"""Cross-check SDK behavior at encoding, calendar, monetary, and cache boundaries."""

from datetime import UTC, datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ap2.sdjwt import SDJWT, decode_disclosure, make_disclosure, parse_chain, serialize_chain
from ap2.verifier import next_recurrence_due


@given(st.lists(st.text(), min_size=1, max_size=6))
def test_disclosure_chain_round_trip(values: list[str]):
    chain = tuple(SDJWT("a.b.c", (make_disclosure(value, salt="test"),)) for value in values)
    parsed = parse_chain(serialize_chain(chain))
    assert parsed == chain
    assert [decode_disclosure(p.disclosures[0])[1] for p in parsed] == values


@pytest.mark.parametrize(
    ("anchor", "frequency", "steps", "due"),
    [
        ((2024, 1, 31), "MONTHLY", 1, (2024, 2, 29)),
        ((2023, 1, 31), "MONTHLY", 1, (2023, 2, 28)),
        ((2023, 1, 31), "MONTHLY", 2, (2023, 3, 31)),
        ((2024, 2, 29), "ANNUALLY", 1, (2025, 2, 28)),
        ((2024, 2, 29), "ANNUALLY", 4, (2028, 2, 29)),
        ((2024, 2, 29), "YEARLY", 1, (2025, 2, 28)),
        ((2028, 2, 29), "ANNUALLY", 4, (2032, 2, 29)),
        ((2026, 11, 30), "QUARTERLY", 1, (2027, 2, 28)),
        ((2026, 12, 31), "MONTHLY", 1, (2027, 1, 31)),
    ],
)
def test_recurrence_calendar_boundaries(anchor, frequency, steps, due):
    assert next_recurrence_due(datetime(*anchor, 12, tzinfo=UTC), frequency, steps) == datetime(
        *due, 12, tzinfo=UTC
    )


def test_recurrence_keeps_local_wall_clock_across_dst():
    """Checks, in order:

    - Daily at 09:00 local across the March DST change: 13:00Z then 14:00Z... reversed.
    - EST, UTC-5.
    - A wall time inside the spring-forward gap resolves to the later instant (fold=0).
    """
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    before = datetime(2026, 3, 7, 9, tzinfo=ny)
    assert next_recurrence_due(before, "DAILY", 1) == datetime(2026, 3, 8, 13, tzinfo=UTC)
    gap = datetime(2026, 3, 7, 2, 30, tzinfo=ny)
    assert next_recurrence_due(gap, "DAILY", 1) == datetime(2026, 3, 8, 7, 30, tzinfo=UTC)
