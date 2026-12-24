import asyncio
from datetime import datetime
from types import SimpleNamespace

import pytest

import app.indexers.prowlarr as prowlarr
import app.services.search_service as search_service
import app.services.wanted_search_service as wanted
from app.models.indexer_config import IndexerConfig
from app.services.activity_service import _with_offset


def _queries(config, frequency, english_only):
    magazine = SimpleNamespace(title="National Geographic", search_terms=None, frequency=frequency)
    issue = SimpleNamespace(number=None, year=2026, month=12, day=1)
    return wanted._build_queries(
        magazine, issue, config.wanted_search_query_templates, english_only,
    )


def test_a_monthly_english_magazine_is_asked_by_month_only(test_config):
    assert _queries(test_config, "monthly", True) == [
        "National Geographic december 2026",
        "National Geographic 12.2026",
        "National Geographic 2026",
    ]


def test_a_daily_keeps_the_day_queries(test_config):
    queries = _queries(test_config, "daily", True)
    assert "National Geographic 01 12 2026" in queries
    assert not any("décembre" in q for q in queries)


@pytest.mark.asyncio
async def test_queries_run_together_and_one_failure_keeps_the_rest(test_session, monkeypatch):
    test_session.add(IndexerConfig(name="Prowlarr", url="http://x", api_key="k"))
    await test_session.commit()
    running, most = 0, 0

    class Client:
        def __init__(self, **kwargs):
            pass

        async def search(self, query, **kwargs):
            nonlocal running, most
            running += 1
            most = max(most, running)
            await asyncio.sleep(0.01)
            running -= 1
            if query == "bad":
                raise RuntimeError("boom")
            return [SimpleNamespace(guid="same", title="A")]

    monkeypatch.setattr(prowlarr, "ProwlarrClient", Client)
    results, _, errors = await wanted._fetch_from_prowlarr(
        test_session, ["a", "bad", "b", "c", "d"],
    )
    assert most == wanted._PARALLEL_QUERIES
    assert [r._pressarr_matched_queries for r in results] == [["a", "b", "c", "d"]]
    assert "boom" in str(errors)


@pytest.mark.asyncio
async def test_a_second_search_of_an_issue_waits_for_the_first(monkeypatch):
    calls, release = [], asyncio.Event()

    async def run(issue_id, config, trigger):
        calls.append(issue_id)
        await release.wait()
        return SimpleNamespace(candidates=[])

    monkeypatch.setattr(search_service, "_run_issue_search", run)
    first = asyncio.create_task(search_service.search_issue(None, 7, None))
    second = asyncio.create_task(search_service.search_issue(None, 7, None))
    await asyncio.sleep(0)
    first.cancel()
    release.set()
    assert await second == []
    assert calls == [7]
    assert not search_service._issue_searches


@pytest.mark.asyncio
async def test_matches_are_listed_above_rejected_releases(monkeypatch):
    def candidate(title, final, python, dropped=None):
        return SimpleNamespace(
            indexer="i", source="s", quality="unknown", language="en", download_url="u",
            publish_date=None, seeders=None, guid=title, title=title, size=1, age=1,
            protocol="usenet",
            final_score=final, python_score=python, dropped_reason=dropped,
            is_blocklisted=False,
        )

    async def run(issue_id, config, trigger):
        return SimpleNamespace(candidates=[
            candidate("Kids", 0, 89, "different publication"), candidate("Issue", 76, 80),
        ])

    monkeypatch.setattr(search_service, "_run_issue_search", run)
    found = await search_service.search_issue(None, 8, None)
    assert [r.title for r in found] == ["Issue", "Kids"]


def test_activity_times_carry_the_server_offset():
    naive = datetime(2026, 12, 22, 18, 0)
    assert datetime.fromisoformat(_with_offset(naive)).utcoffset() is not None
    assert datetime.fromisoformat(_with_offset(naive.isoformat())).replace(tzinfo=None) == naive
    assert _with_offset(None) is None
