"""Research Studio: research events, evidence records, research outcome, and the investigation API.

The agent runs for real with scripted model answers and mocked sources (helpers from test_discovery); nothing touches
the network or a paid model.
"""

import asyncio
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.agent.discovery.models import DiscoveryReport
from app.agent.discovery.outcome import research_outcome
from app.agent.react.state import ReActDecision
from app.agent.research_agent import ResearchAgent
from app.config import Settings
from app.main import create_app
from tests.test_discovery import NULL_RESULT, TASK, follow_the_gaps, item, registry, returns, spec

TOKEN = "test-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def contradiction_registry():
    async def semantic_scholar(query, limit):
        return [NULL_RESULT] if "limitations" in query else []
    return registry(openalex=returns(item()), semantic_scholar=semantic_scholar, crossref=returns())


def run(tmp_path, reg, decide, objectives=None, max_iterations=8):
    """Like test_discovery.run_agent, but records events and passes objectives."""
    prompts: list[str] = []
    events: list[tuple[str, dict]] = []

    async def fake_llm(self, schema, system, user, **kwargs):
        if schema is not ReActDecision:
            raise ValueError("no judge in this test")  # Wording fallback (allowed by conftest).
        prompts.append(user)
        return ReActDecision.model_validate(decide(user, len(prompts)))

    agent = ResearchAgent(Settings(anthropic_api_key="test", output_dir=tmp_path, discovery_cache_hours=0))
    agent.discovery.registry = agent.discovery.executor.registry = agent.discovery.planner.registry = reg
    with patch("app.agent.llm.LLMClient.complete_json", new=fake_llm):
        result = asyncio.run(agent.run(TASK, max_iterations=max_iterations, objectives=objectives,
                                       on_event=lambda t, d: events.append((t, d))))
    return result, prompts, events


def premature(prompt, step):
    if step == 1:
        return {"thought": "s", "action": "discover", "arguments": {"searches": [spec("openalex").model_dump()]}}
    return {"thought": "I am done", "final": {}}


# --------------------------------------------------------------------------- agent: events and records
def test_research_emits_observable_events_and_objectives_reach_the_agent(tmp_path):
    result, prompts, events = run(tmp_path, contradiction_registry(), follow_the_gaps({"suggested_hook": "Is coffee faster?"}),
                                  objectives="Compare habitual and non-habitual users.")
    types = [t for t, _ in events]
    for expected in ("research.questions_set", "discovery.searches_started", "discovery.searches_completed",
                     "evidence.claims_extracted", "evidence.relations_updated", "research.status",
                     "research.completion_check", "agent.final_accepted"):
        assert expected in types, expected
    assert "Compare habitual and non-habitual users." in prompts[0]
    done = next(d for t, d in events if t == "discovery.searches_completed")
    assert done["results"][0]["source"] == "openalex" and done["new_sources"]
    # Events carry what happened, never the hidden model prompt.
    assert all("system" not in d for _, d in events)


def test_report_keeps_the_whole_evidence_base_with_verbatim_passages(tmp_path):
    result, _, _ = run(tmp_path, contradiction_registry(), follow_the_gaps({}))
    report = DiscoveryReport.model_validate(result.discovery)
    assert {s.reference_id for s in report.sources} >= {item().reference_id, NULL_RESULT.reference_id}
    assert all(c.passage_verbatim for c in report.claims)
    assert {c.verification for c in report.claims if 0 in c.answers} == {"contested"}
    assert any(r.relation == "contradicts" and r.counted for r in report.relations)
    extracted = [s for s in report.sources if s.read_status == "extracted"]
    assert len(extracted) == 2 and len({s.independence_group for s in extracted}) == 2


# --------------------------------------------------------------------------- outcome: completion integrity (spec Test 7)
def test_a_finish_the_model_insisted_on_is_never_complete(tmp_path):
    result, _, events = run(tmp_path, registry(openalex=returns(item())), premature)
    assert result.stop_reason == "final_answer_with_open_gaps"
    assert [t for t, _ in events].count("agent.final_rejected") == 2
    outcome = research_outcome(DiscoveryReport.model_validate(result.discovery), result.stop_reason)
    assert outcome.state != "complete"
    assert outcome.state == "partially_complete" and outcome.open_questions
    assert any("insisted" in r or "finished although" in r for r in outcome.reasons)


def test_contradicting_sources_make_the_research_contested_not_a_majority_vote(tmp_path):
    result, _, _ = run(tmp_path, contradiction_registry(), follow_the_gaps({}))
    outcome = research_outcome(DiscoveryReport.model_validate(result.discovery), result.stop_reason)
    assert outcome.state == "contested"
    assert any(q.status == "contested" for q in outcome.questions)


def test_question_status_follows_the_evidence():
    report = DiscoveryReport.model_validate({
        "questions": [{"text": "Does X help?"}, {"text": "What limits X?", "perspective": "critical"},
                      {"text": "Who uses X?", "perspective": "practical"}],
        "completion": {"status": "saturated", "criteria": {"topic_answered": True, "questions_covered": False},
                       "answered_by": {"0": ["a#1"], "1": ["a#1"]}},
        "searches": [{"round": 1, "source": "openalex", "query": "x limits", "perspective": "critical", "question": 2, "status": "ok"}],
        "sources": [{"reference_id": "a", "provider": "openalex", "kind": "peer_reviewed", "title": "A", "url": "u",
                     "assessment": {"relevance": 0.9, "quality": 0.7, "credibility": 0.75, "methodology": "review", "evidence_strength": 0.5},
                     "independence_group": 0}],
        "claims": [{"label": "a#1", "reference_id": "a", "claim": "X helps.", "passage": "X helps.", "passage_verbatim": True, "answers": [0, 1]}],
    })
    outcome = research_outcome(report, "final_answer")
    assert [q.status for q in outcome.questions] == ["partially_answered", "insufficient_evidence", "unanswered"]
    assert outcome.state == "saturated" and outcome.open_questions == [2, 3]


def test_nothing_answering_the_topic_is_insufficient_evidence():
    report = DiscoveryReport.model_validate({
        "questions": [{"text": "Does Y help?"}],
        "completion": {"status": "saturated", "criteria": {"topic_answered": False}},
    })
    assert research_outcome(report, "final_answer").state == "insufficient_evidence"


# --------------------------------------------------------------------------- API
@pytest.fixture()
def studio(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    reference, _, _ = run(tmp_path / "ref", contradiction_registry(), follow_the_gaps({"suggested_hook": "Is coffee faster?"}))
    gate = threading.Event()
    gate.set()

    async def fake_run(self, task, max_iterations=8, *, on_event=None, cancel_check=None, objectives=None):
        on_event("research.questions_set", {"agent_name": "ResearchAgent", "questions": [{"number": 1, "text": "q"}]})
        while not gate.is_set():
            if cancel_check():
                from app.agent.react.engine import ExecutionCancelledError
                raise ExecutionCancelledError("cancelled")
            await asyncio.sleep(0.01)
        return reference

    settings = Settings(output_dir=output, control_center_token=TOKEN, image_provider="procedural")
    with patch.object(ResearchAgent, "run", fake_run):
        client = TestClient(create_app(settings))
        with client:
            yield client, gate, output


def wait(client, run_id, until=("completed", "failed", "cancelled")):
    deadline = time.monotonic() + 30  # Generous: the worker thread competes with the rest of the suite for CPU.
    while time.monotonic() < deadline:
        body = client.get(f"/api/v1/investigations/{run_id}", headers=AUTH).json()
        if body["status"] in until:
            return body
        time.sleep(0.02)
    raise AssertionError(f"still {body['status']}")


def test_investigation_runs_and_exposes_questions_sources_claims_report_and_metrics(studio):
    client, _, _ = studio
    assert client.post("/api/v1/investigations", json={"subject": "x"}, headers=AUTH).status_code == 422
    resp = client.post("/api/v1/investigations", headers=AUTH,
                       json={"subject": TASK, "objectives": "Look at habitual users.", "max_react_iterations": 6})
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]
    assert "-investigation-" in run_id
    d = wait(client, run_id)
    assert d["status"] == "completed" and d["research_state"] == "contested"
    assert d["questions"] and d["sources"] and d["claims"] and d["evidence_graph"]

    events = client.get(f"/api/v1/runs/{run_id}/events", headers=AUTH).json()
    types = [e["event_type"] for e in events]
    assert types[0] == "run.created" and "research.questions_set" in types and "research.final_state" in types

    report = client.get(f"/api/v1/investigations/{run_id}/report", headers=AUTH).json()
    assert report["final_status"]["research_state"] == "contested"
    assert report["main_findings"] and all(f["passage_verbatim"] for f in report["main_findings"])
    assert report["contradictory_evidence"] and report["agent_interpretations"]["suggested_hook"] == "Is coffee faster?"

    metrics = {m["key"]: m for m in client.get(f"/api/v1/investigations/{run_id}/metrics", headers=AUTH).json()["metrics"]}
    assert metrics["token_usage"]["state"] == "not_evaluated" and metrics["token_usage"]["value"] is None
    assert metrics["confidence_calibration"]["display"] == "Not evaluated"
    assert metrics["evidence_traceability"]["value"] == 1.0

    md = client.get(f"/api/v1/investigations/{run_id}/export?format=markdown", headers=AUTH)
    assert md.status_code == 200 and "## Contradictory evidence" in md.text and "contested" in md.text
    history = client.get("/api/v1/investigations", headers=AUTH).json()
    assert history["total"] == 1 and history["items"][0]["claim_count"]
    # Investigations stay out of the pipeline research view only through their execution type, not a second store.
    assert client.get(f"/api/v1/runs/{run_id}", headers=AUTH).json()["execution_type"] == "investigation"


def test_duplicate_submission_is_refused_and_cancel_is_cooperative(studio):
    client, gate, _ = studio
    gate.clear()
    first = client.post("/api/v1/investigations", json={"subject": TASK}, headers=AUTH)
    assert first.status_code == 202
    again = client.post("/api/v1/investigations", json={"subject": TASK}, headers=AUTH)
    assert again.status_code == 409 and again.json()["error"]["code"] == "duplicate_investigation"
    run_id = first.json()["run_id"]
    wait(client, run_id, until=("running",))
    assert client.post(f"/api/v1/investigations/{run_id}/cancel", headers=AUTH).status_code == 200
    assert wait(client, run_id)["status"] == "cancelled"


def test_challenges_answer_from_the_record_or_start_a_linked_investigation(studio):
    client, _, output = studio
    run_id = client.post("/api/v1/investigations", json={"subject": TASK}, headers=AUTH).json()["run_id"]
    d = wait(client, run_id)
    claim = next(c for c in d["claims"] if 0 in c["answers"])

    trust = client.post(f"/api/v1/investigations/{run_id}/challenge", headers=AUTH,
                        json={"kind": "why_trust_source", "target": claim["label"]}).json()
    assert trust["mode"] == "answer" and trust["answer"]["reference_id"] == claim["reference_id"]
    assert any("Popularity" in x for x in trust["answer"]["explanation"])

    follow = client.post(f"/api/v1/investigations/{run_id}/challenge", headers=AUTH,
                         json={"kind": "find_counter_evidence", "target": claim["label"]}).json()
    assert follow["mode"] == "investigation"
    child_id = follow["investigation"]["run_id"]
    assert follow["investigation"]["parent_run_id"] == run_id and child_id != run_id
    child = wait(client, child_id)
    assert "AGAINST" in child["objectives"]
    # The original is untouched and lists its follow-up.
    parent = client.get(f"/api/v1/investigations/{run_id}", headers=AUTH).json()
    assert [c["run_id"] for c in parent["children"]] == [child_id] and parent["claims"] == d["claims"]

    cmp = client.get(f"/api/v1/investigations/compare?a={run_id}&b={child_id}", headers=AUTH).json()
    assert {r["change"] for r in cmp["metrics"]} <= {"same", "improved", "deteriorated", None}
    bad = client.post(f"/api/v1/investigations/{run_id}/challenge", headers=AUTH, json={"kind": "methodology", "target": "nope"})
    assert bad.status_code == 422


def test_restart_indexes_investigations_from_their_manifest(studio):
    client, _, output = studio
    run_id = client.post("/api/v1/investigations", json={"subject": TASK}, headers=AUTH).json()["run_id"]
    wait(client, run_id)
    (output / "control_center.db").unlink(missing_ok=True)
    for extra in ("control_center.db-wal", "control_center.db-shm"):
        (output / extra).unlink(missing_ok=True)
    settings = Settings(output_dir=output, control_center_token=TOKEN, image_provider="procedural")
    with tempfile.TemporaryDirectory():
        with TestClient(create_app(settings)) as fresh:
            row = fresh.get(f"/api/v1/investigations/{run_id}", headers=AUTH).json()
            assert row["status"] == "completed" and row["research_state"] == "contested"
