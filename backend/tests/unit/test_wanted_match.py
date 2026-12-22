"""Date matching in the wanted search: monthly vs weekly, month ranges."""
from types import SimpleNamespace

from app.services.wanted_search_service import (
    ScoredCandidate,
    _candidate_matches_issue,
    _is_coarse_frequency,
    _release_months,
)


def _cand(title, year=None, month=None, day=None, number=None):
    return ScoredCandidate(
        matched_queries=[], guid="g", title=title, indexer="i", source="s",
        size=1, age=0, protocol="usenet", seeders=None, quality="", language="",
        download_url="", publish_date=None, parsed_number=number,
        parsed_year=year, parsed_month=month, parsed_day=day,
        parsed_months=_release_months(title),
    )


def _issue(year, month, day=None, number=None):
    return SimpleNamespace(year=year, month=month, day=day, number=number)


def test_release_months_names_and_ranges():
    assert _release_months("Traveller UK - January-February 2027") == (1, 2)
    assert _release_months("Traveller UK 07_08 2026") == (7, 8)
    assert _release_months("National Geographic Traveler - 1-2.2027") == (1, 2)
    assert _release_months("Traveller UK - December 2026") == (12,)
    assert _release_months("Some Pack 2026") == ()


def test_coarse_frequency():
    assert _is_coarse_frequency("monthly")
    assert _is_coarse_frequency("Monthly")
    assert not _is_coarse_frequency("weekly")
    assert not _is_coarse_frequency("daily")
    assert not _is_coarse_frequency(None)


def test_monthly_issue_with_day_matches_day_less_release():
    c = _cand("Traveller UK - December 2026", 2026, 12)
    issue = _issue(2026, 12, day=22)
    assert _candidate_matches_issue(c, issue, coarse=True)
    # unchanged strict behaviour for day-precise titles
    assert not _candidate_matches_issue(c, issue, coarse=False)


def test_bimonthly_range_matches_either_month():
    c = _cand("Traveller UK - January-February 2027", 2027, 1)
    assert _candidate_matches_issue(c, _issue(2027, 1, day=5), coarse=True)
    assert _candidate_matches_issue(c, _issue(2027, 2, day=5), coarse=True)
    assert not _candidate_matches_issue(c, _issue(2027, 3, day=5), coarse=True)


def test_wrong_year_or_month_still_rejected():
    c = _cand("Traveller UK - December 2025", 2025, 12)
    assert not _candidate_matches_issue(c, _issue(2026, 12, day=22), coarse=True)
    c = _cand("Traveller UK - November 2026", 2026, 11)
    assert not _candidate_matches_issue(c, _issue(2026, 12, day=22), coarse=True)


def test_weekly_stays_strict():
    c = _cand("People Magazine December 2026", 2026, 12)
    assert not _candidate_matches_issue(c, _issue(2026, 12, day=22), coarse=False)
    c = _cand("People Magazine 22 December 2026", 2026, 12, 22)
    assert _candidate_matches_issue(c, _issue(2026, 12, day=22), coarse=False)
