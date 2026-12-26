"""Content Scout runs in the Control Center: background run, live events, one at a time, history, restart.

The real ContentScout runs with its offline policy and patched discovery; nothing touches the network or a model.
"""

import asyncio
import threading
import time
from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.agent import content_scout
from app.agent.content_scout import ContentScout
from app.agent.topic_signals import EvidenceProbe, PastTopics
from app.config import Settings
from app.main import create_app
from app.schemas import ContentPillar, TopicCandidate, TrendSignal

TOKEN = "test-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
AI = ContentPillar.AI_TECHNOLOGY_FUTURE
WIKI = TrendSignal(keyword="Signs of AI writing", source="wikipedia_pageviews", metric="growth_pct_7d", value=317.0,
                   captured_at="2026-12-23T00:00:00+00:00", url="https://en.wikipedia.org/wiki/Signs_of_AI_writing")
CANDIDATES = [
    TopicCandidate(topic="Signs of AI writing", pillar=AI, source_kind="trend_signal", source_urls=[WIKI.url],
                   trend_signal=WIKI, research_query="AI-generated text detection", evidence_depth=86),
    TopicCandidate(topic="The hidden energy cost of AI chips", pillar=AI, source_kind="scholarly_openalex",
                   source_urls=["https://doi.org/10.1/x"], evidence_hint="Nature (2025), cited 81 times."),
]


@pytest.fixture()
def scouting(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    gate = threading.Event()
    gate.set()
    original = ContentScout.scout

    async def gated_scout(self, *, on_event=None, cancel_check=None):
        self.discovery.discover = AsyncMock(return_value=[c.model_copy() for c in CANDIDATES])
        while not gate.is_set():
            if cancel_check and cancel_check():
                from app.agent.react.engine import ExecutionCancelledError
                raise ExecutionCancelledError("cancelled")
            await asyncio.sleep(0.01)
        return await original(self, on_event=on_event, cancel_check=cancel_check)

    settings = Settings(output_dir=output, control_center_token=TOKEN, image_provider="procedural",
                        discovery_live_signals=True)
    with patch.object(ContentScout, "scout", gated_scout), \
            patch.object(content_scout, "evidence_probe", AsyncMock(return_value=EvidenceProbe(42, ["A work (2024, cited 9)"]))):
        client = TestClient(create_app(settings))
        with client:
            yield client, gate, output


def wait(client, run_id, until=("completed", "failed", "cancelled")):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        body = client.get(f"/api/v1/scouts/{run_id}", headers=AUTH).json()
        if body["status"] in until:
            return body
        time.sleep(0.02)
    raise AssertionError(f"still {body['status']}")


def events_through(client, run_id, terminal="run.completed"):
    """The run's events once its terminal event is stored.

    The service writes the final status first and publishes the terminal events right after, so the UI, which refetches
    the run when it sees ``run.completed``, always reads the final status. A reader that saw the status can therefore
    poll briefly before the last events are stored (seen under full-suite load, 23 Dec 2026).
    """
    deadline = time.monotonic() + 10
    while True:
        events = client.get(f"/api/v1/runs/{run_id}/events?limit=500", headers=AUTH).json()
        if any(e["event_type"] == terminal for e in events) or time.monotonic() > deadline:
            return events
        time.sleep(0.02)


def test_a_scout_runs_in_the_background_and_streams_its_steps(scouting):
    client, _, output = scouting
    resp = client.post("/api/v1/scouts", headers=AUTH)
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]
    assert run_id.endswith("-scout")
    body = wait(client, run_id)
    assert body["status"] == "completed" and body["pick_count"] == 2 and body["candidates_seen"] == 2
    result = body["result"]
    assert result["status"] == "awaiting_human_choice"
    assert [p["based_on"] for p in result["picks"]] == [c.topic for c in CANDIDATES]
    assert result["picks"][0]["source_urls"] == [WIKI.url] and result["picks"][0]["evidence_depth"] == 42
    assert [c["candidate_id"] for c in result["candidates"]] == ["T1", "T2"]
    events = events_through(client, run_id)
    types = [e["event_type"] for e in events]
    assert types[0] == "run.created" and types[-1] == "run.completed"
    # Status before event: when run.completed is stored, the run already reads completed.
    completed_at = client.get(f"/api/v1/runs/{run_id}", headers=AUTH).json()["completed_at"]
    assert datetime.fromisoformat(events[-1]["timestamp"]) >= datetime.fromisoformat(completed_at)
    assert "tool.execution_started" in types and types.count("scout.angle_accepted") == 2
    accepted = next(e for e in events if e["event_type"] == "scout.angle_accepted")
    assert accepted["data"]["angle"] == "Signs of AI writing" and accepted["data"]["proposal_id"] == "P1"
    assert (output / run_id / "scout.json").exists() and (output / run_id / "scout_result.json").exists()
    listed = client.get("/api/v1/scouts", headers=AUTH).json()
    assert listed["total"] == 1 and listed["items"][0]["run_id"] == run_id


def test_only_one_scout_runs_at_a_time_and_it_can_be_cancelled(scouting):
    client, gate, _ = scouting
    gate.clear()
    first = client.post("/api/v1/scouts", headers=AUTH).json()["run_id"]
    second = client.post("/api/v1/scouts", headers=AUTH)
    assert second.status_code == 409 and first in second.text
    assert client.post(f"/api/v1/scouts/{first}/cancel", headers=AUTH).status_code == 200
    assert wait(client, first)["status"] == "cancelled"
    assert client.post(f"/api/v1/scouts/{first}/cancel", headers=AUTH).status_code == 409  # Already finished.
    gate.set()
    again = client.post("/api/v1/scouts", headers=AUTH)
    assert again.status_code == 202  # The slot is free again.
    wait(client, again.json()["run_id"])


def test_a_failing_scout_is_recorded_not_swallowed(scouting):
    client, _, _ = scouting
    with patch.object(ContentScout, "scout", AsyncMock(side_effect=RuntimeError("provider down"))):
        run_id = client.post("/api/v1/scouts", headers=AUTH).json()["run_id"]
        body = wait(client, run_id)
    assert body["status"] == "failed" and "provider down" in body["error"] and body["result"] is None


def test_unknown_or_non_scout_runs_are_404(scouting):
    client, _, _ = scouting
    assert client.get("/api/v1/scouts/20261223-000000-scout", headers=AUTH).status_code == 404
    assert client.get("/api/v1/scouts", headers={}).status_code == 401


def test_scout_folders_are_reindexed_as_scouts_and_never_count_as_produced_topics(scouting, tmp_path):
    client, _, output = scouting
    run_id = client.post("/api/v1/scouts", headers=AUTH).json()["run_id"]
    wait(client, run_id)
    settings = Settings(output_dir=output, control_center_token=TOKEN, image_provider="procedural",
                        control_center_db_path=tmp_path / "fresh.db")
    with TestClient(create_app(settings)) as fresh:  # A new database, rebuilt from the files on disk.
        listed = fresh.get("/api/v1/scouts", headers=AUTH).json()
        assert [i["run_id"] for i in listed["items"]] == [run_id]
        assert listed["items"][0]["status"] == "completed" and listed["items"][0]["pick_count"] == 2
        assert fresh.get(f"/api/v1/scouts/{run_id}", headers=AUTH).json()["result"]["picks"]
    assert PastTopics(output).entries == []
