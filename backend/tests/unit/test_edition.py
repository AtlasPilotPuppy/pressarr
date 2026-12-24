from pathlib import Path

import pytest

from app.models.issue import Issue
from app.models.magazine import Magazine
from app.models.quality_profile import QualityProfile
from app.models.root_folder import RootFolder
from app.parser.magazine_parser import parse_magazine_filename
from app.services.edition import ENGLISH, UK, USA, edition_of, sibling_publication
from app.services.import_service import process_downloaded_file
from app.services.wanted_search_service import ScoredCandidate, _winner_key

NATGEO = "National Geographic"


@pytest.mark.parametrize("name,rank", [
    ("National Geographic USA - January 2027", USA),
    ("National.Geographic.US.01.2027", USA),
    ("National Geographic UK - 01.2027", UK),
    ("National Geographic - January 2027", ENGLISH),
    ("National Geographic Interactive - January 2027", ENGLISH),
    ("National Geographic Italia - Dicembre 2026", None),
    ("National Geographic France - 01.2027", None),
    ("National Geographic en Espanol - Enero 2027", None),
])
def test_edition(name, rank):
    assert edition_of(name, NATGEO)[0] == rank


def test_country_word_in_the_magazine_title_is_not_an_edition():
    assert edition_of("India Today - 22 December 2026", "India Today")[0] == ENGLISH


def test_sister_publications():
    assert sibling_publication("National Geographic Kids USA 01.2027", NATGEO) == "Kids"
    assert sibling_publication("National Geographic Traveler USA", NATGEO) == "Traveler"
    assert sibling_publication("National Geographic Traveler USA",
                               "National Geographic Traveller") is None


def test_a_newspapers_magazine_is_another_publication():
    wsj = "The Wall Street Journal"
    supplement = "The.Wall.Street.Journal.Magazine.December.2026"
    assert sibling_publication(supplement, wsj, "daily") == "magazine"
    assert sibling_publication("Wall Street Journal - 23 December 2026", wsj, "daily") is None
    assert sibling_publication("Wired Magazine - December 2026", "Wired", "monthly") is None


@pytest.mark.parametrize("name", [
    "National Geographic UK - 01.2027.pdf",
    "National.Geographic.UK.01.2027",
])
def test_month_year_is_read(name):
    parsed = parse_magazine_filename(name)
    assert (parsed.year, parsed.month) == (2027, 1)


def test_full_date_still_wins_over_month_year():
    parsed = parse_magazine_filename("Le Monde 20.08.2026.pdf")
    assert (parsed.year, parsed.month, parsed.day) == (2026, 8, 20)


def _cand(edition, protocol, score):
    return ScoredCandidate(
        guid=f"{edition}{protocol}{score}", title="t", indexer="i", source="s",
        size=1, age=1, protocol=protocol, seeders=None, quality="unknown",
        language="en", download_url="", publish_date=None, parsed_number=None,
        parsed_year=2027, parsed_month=1, parsed_day=None,
        edition_rank=edition, final_score=score,
    )


def test_winner_order():
    us_torrent = _cand(USA, "torrent", 80)
    us_usenet = _cand(USA, "usenet", 70)
    uk_usenet = _cand(UK, "usenet", 90)
    weak_usenet = _cand(USA, "usenet", 20)
    ordered = sorted(
        [uk_usenet, weak_usenet, us_torrent, us_usenet],
        key=lambda c: _winner_key(c, 55.0, prefer_usenet=True),
    )
    assert ordered == [us_usenet, us_torrent, weak_usenet, uk_usenet]
    by_score = sorted([us_usenet, us_torrent], key=lambda c: _winner_key(c, 55.0))
    assert by_score == [us_torrent, us_usenet]


@pytest.mark.asyncio
async def test_month_year_file_fills_the_wanted_issue(test_session, test_config, tmp_path):
    folder = RootFolder(path=str(tmp_path / "library"))
    profile = QualityProfile(name="any", cutoff="unknown")
    test_session.add_all([folder, profile])
    await test_session.flush()
    magazine = Magazine(
        title=NATGEO, title_slug="national-geographic",
        frequency="monthly", root_folder_id=folder.id,
        quality_profile_id=profile.id,
    )
    test_session.add(magazine)
    await test_session.flush()
    issue = Issue(magazine_id=magazine.id, year=2027, month=1, day=1, status="wanted")
    test_session.add(issue)
    await test_session.flush()
    wanted_id = issue.id
    src = tmp_path / "National Geographic UK - 01.2027.pdf"
    src.write_bytes(b"%PDF-1.4")
    Path(folder.path).mkdir()

    result = await process_downloaded_file(
        test_session, src, test_config, magazine_id=magazine.id,
    )

    assert result["success"], result
    assert result["issue_id"] == wanted_id
