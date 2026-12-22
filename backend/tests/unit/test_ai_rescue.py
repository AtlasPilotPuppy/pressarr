from types import SimpleNamespace

import pytest

import app.services.ai_ranker_service as ai_ranker_service
import app.services.ai_rescue_service as rescue_service
import app.services.wanted_search_service as wanted
from app.models.issue import Issue
from app.models.magazine import Magazine
from app.models.quality_profile import QualityProfile
from app.models.root_folder import RootFolder
from app.services.ai_ollama_adapter import OllamaError
from app.services.ai_openai_adapter import OpenAIAdapter, build_llm_adapter

NATGEO = "National Geographic"
DATED = "National Geographic - 12.2026"
UNDATED = "National Geographic Holiday Issue 2026 USA"
OLD = "National Geographic USA 12.2025"
OTHER_MONTH = "National Geographic USA November 2026"


class FakeModel:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.prompts = reply, error, []

    async def generate_json(self, model, prompt, **kwargs):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return self.reply


def _raw(title):
    return SimpleNamespace(
        title=title, guid=title, indexer="nzb", language=None, size=60_000_000, age=1,
        protocol="usenet", seeders=None, download_url="http://x/nzb", publish_date=None,
    )


async def _issue(session, tmp_path):
    folder = RootFolder(path=str(tmp_path / "library"))
    profile = QualityProfile(name="any", cutoff="unknown")
    session.add_all([folder, profile])
    await session.flush()
    magazine = Magazine(
        title=NATGEO, title_slug="national-geographic", frequency="monthly",
        root_folder_id=folder.id, quality_profile_id=profile.id,
    )
    session.add(magazine)
    await session.flush()
    issue = Issue(magazine_id=magazine.id, year=2026, month=12, day=1, status="wanted")
    session.add(issue)
    await session.commit()
    return issue.id


async def _search(session, config, monkeypatch, tmp_path, titles, model):
    async def fetch(db, queries):
        return [_raw(t) for t in titles], ["nzb"], []

    monkeypatch.setattr(wanted, "_fetch_from_prowlarr", fetch)
    monkeypatch.setattr(rescue_service, "build_llm_adapter", lambda cfg: model)
    config.ai_ranker_enabled = True
    issue_id = await _issue(session, tmp_path)
    return await wanted.run_wanted_search(
        session, issue_id, config, trigger="manual", enable_auto_grab=False,
    )


@pytest.mark.asyncio
async def test_model_brings_back_an_undated_release(
    test_session, test_config, monkeypatch, tmp_path,
):
    model = FakeModel({"matches": [{"index": 0, "confidence": 0.9, "reason": "holiday issue"}]})
    result = await _search(
        test_session, test_config, monkeypatch, tmp_path, [UNDATED, OLD, OTHER_MONTH], model,
    )
    winner = next(c for c in result.candidates if c.is_winner)
    assert winner.title == UNDATED
    assert winner.ai_rescued and winner.ai_reason.startswith("AI-matched")
    assert winner.dropped_reason is None
    assert not result.auto_grab_eligible
    assert OLD not in model.prompts[0] and OTHER_MONTH not in model.prompts[0]
    assert "Wanted issue: December 2026\n" in model.prompts[0]


@pytest.mark.asyncio
async def test_model_failure_leaves_the_search_unchanged(
    test_session, test_config, monkeypatch, tmp_path,
):
    model = FakeModel(error=OllamaError("boom"))
    result = await _search(
        test_session, test_config, monkeypatch, tmp_path, [DATED, UNDATED], model,
    )
    assert result.winner_title == DATED
    undated = next(c for c in result.candidates if c.title == UNDATED)
    assert not undated.ai_rescued and undated.dropped_reason


@pytest.mark.asyncio
async def test_rejecting_everything_is_not_shown_as_an_ai_pick(
    test_session, test_config, monkeypatch, tmp_path,
):
    class Rejects:
        async def generate_json(self, **kwargs):
            return {"picked_index": None, "confidence": 0.9, "reason": "no", "matches": []}

        async def list_models(self):
            return ["m"]

    monkeypatch.setattr(ai_ranker_service, "build_llm_adapter", lambda cfg: Rejects())
    monkeypatch.setattr(ai_ranker_service.AIRankerService, "_lookup_cache", _no_cache)
    test_config.ai_text_model = "m"
    test_config.ai_ranker_mode = "ai_wins"
    result = await _search(
        test_session, test_config, monkeypatch, tmp_path,
        [DATED, "National Geographic UK - December 2026"], Rejects(),
    )
    assert all(c.ai_verdict != "picked" for c in result.candidates)
    assert result.winner_title


async def _no_cache(self, pattern_id, chash):
    return None


@pytest.mark.asyncio
async def test_low_confidence_and_bad_indexes_are_ignored(test_config, monkeypatch):
    test_config.ai_ranker_confidence_threshold = 0.75
    reply = {"matches": [
        {"index": 0, "confidence": 0.4}, {"index": 9, "confidence": 1}, {"index": "1"},
    ]}
    monkeypatch.setattr(rescue_service, "build_llm_adapter", lambda cfg: FakeModel(reply))
    assert await rescue_service.match_releases(test_config, NATGEO, "x", ["a", "b"]) == {}


@pytest.mark.asyncio
async def test_missing_key_file_is_an_adapter_error(tmp_path):
    adapter = OpenAIAdapter("http://127.0.0.1:1", str(tmp_path / "none"))
    with pytest.raises(OllamaError, match="not readable"):
        await adapter.generate_json("m", "p")


@pytest.mark.asyncio
async def test_probe_url_cannot_redirect_the_key(client, test_config, tmp_path):
    test_config.ai_provider = "openai"
    test_config.ai_base_url = "http://127.0.0.1:1/v1"
    key = tmp_path / "key"
    key.write_text("sk-secret")
    test_config.ai_api_key_file = str(key)
    r = await client.get("/api/v1/ai/ollama/models", params={"url": "http://attacker.test"})
    assert r.json()["url"] == "http://127.0.0.1:1/v1"
    assert "sk-secret" not in r.text
    settings = await client.get("/api/v1/ai/settings")
    assert "sk-secret" not in settings.text
    assert build_llm_adapter(test_config).url == "http://127.0.0.1:1/v1"


def test_provider_survives_a_save(test_config):
    test_config.ai_provider = "openai"
    test_config.ai_api_key_file = "/config/fireworks.key"
    test_config.save()
    reloaded = type(test_config)()
    assert (reloaded.ai_provider, reloaded.ai_api_key_file) == (
        "openai", "/config/fireworks.key",
    )


@pytest.mark.parametrize("provider, expected", [("openai", "OpenAIAdapter"), ("ollama", "OllamaAdapter")])
def test_enrichment_service_uses_the_configured_provider(test_config, provider, expected):
    from app.services.ai_enrichment_service import AIEnrichmentService

    test_config.ai_provider = provider
    service = AIEnrichmentService(test_config, session_factory=None)
    assert type(service._ollama).__name__ == expected
