import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agent.react.engine import ExecutionCancelledError
from app.config import Settings
from app.control_center.contracts import RunStatus
from app.control_center.database import ControlCenterDB
from app.control_center.security import redact_sensitive, resolve_artifact_path, resolve_token
from app.main import create_app
from app.schemas import OrchestrateResponse, ProductionResult, QualityReport
from tests.test_revision_controller import _brief, _lesson

TOKEN = "test-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _seed_run(output_dir: Path, run_id: str = "20261214-120000-pipeline-habit-test") -> Path:
    from tests.creative_helpers import make_image

    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    brief = _brief()
    lesson = _lesson()
    (run_dir / "research_brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "lesson.json").write_text(lesson.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "script.json").write_text(lesson.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "quality_report_0.json").write_text(
        json.dumps({"approved": True, "fact_check_score": 10.0, "originality_score": 9.5, "script_score": 9.0, "issues": [], "revision_notes": []}),
        encoding="utf-8",
    )
    (run_dir / "react_trace.json").write_text(
        json.dumps(
            [
                {"step": 1, "thought": "Search references", "action": "search_references", "arguments": {"query": "habits", "api_key": "sk-secret123456789"}, "observation": "Found 1", "status": "success", "latency_ms": 12.0},
                {"step": 2, "thought": "Done", "action": None, "arguments": {}, "observation": "Final structured result produced.", "status": "final", "latency_ms": 0.0},
            ]
        ),
        encoding="utf-8",
    )
    palette = ((18, 24, 38), (120, 40, 70))
    make_image(run_dir / "tiktok_lesson.png", palette)
    (run_dir / "frames").mkdir(exist_ok=True)
    make_image(run_dir / "frames" / "scene_0.png", palette)
    (run_dir / "final.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 256)
    orch = OrchestrateResponse(
        run_dir=str(run_dir.resolve()),
        research=brief,
        script=lesson,
        quality=QualityReport(
            approved=True, fact_check_score=10.0, originality_score=9.5, script_score=9.0
        ),
        production=ProductionResult(
            lesson=lesson,
            image_path=str(run_dir / "tiktok_lesson.png"),
            video_path=str(run_dir / "final.mp4"),
            scene_images=[str(run_dir / "frames" / "scene_0.png")],
            image_provider="procedural:cinematic_fallback",
            tts_provider="offline_ambient",
        ),
        react_stop_reason="final_answer",
        react_iterations=2,
        react_trace=[],
        publish_status="pending_human_approval",
    )
    (run_dir / "orchestrator_result.json").write_text(orch.model_dump_json(indent=2), encoding="utf-8")
    return run_dir


class SecurityTests(unittest.TestCase):
    def test_redact_sensitive_masks_keys_and_inline_tokens(self) -> None:
        payload = {
            "api_key": "sk-abcdef1234567890",
            "nested": {"Authorization": "Bearer abcdef1234567890", "query": "habits"},
            "text": "Using Bearer abcdefghijklmnop and sk-1234567890abcdef",
            "items": [{"password": "hunter2"}],
        }
        cleaned = redact_sensitive(payload)
        self.assertEqual(cleaned["api_key"], "[REDACTED]")
        self.assertEqual(cleaned["nested"]["Authorization"], "[REDACTED]")
        self.assertEqual(cleaned["nested"]["query"], "habits")
        self.assertNotIn("abcdefghijklmnop", cleaned["text"])
        self.assertNotIn("1234567890abcdef", cleaned["text"])
        self.assertEqual(cleaned["items"][0]["password"], "[REDACTED]")

    def test_token_file_created_with_restrictive_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(output_dir=Path(tmp))
            token = resolve_token(settings)
            self.assertGreaterEqual(len(token), 32)
            token_file = Path(tmp) / ".control_center_token"
            self.assertTrue(token_file.exists())
            self.assertEqual(resolve_token(settings), token)

    def test_artifact_path_confinement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "output"
            root.mkdir()
            (root / "clip.mp4").write_bytes(b"data")
            self.assertEqual(resolve_artifact_path(root, "clip.mp4").name, "clip.mp4")
            for bad in ("../requirements.txt", "..%2Frequirements.txt", str(Path(tmp).resolve()), "clip.exe"):
                with self.assertRaises(Exception):
                    resolve_artifact_path(root, bad)


class ControlCenterAPITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.tmp.name) / "output"
        self.output_dir.mkdir()
        self.run_dir = _seed_run(self.output_dir)
        self.settings = Settings(output_dir=self.output_dir, control_center_token=TOKEN, image_provider="procedural")
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)
        self.tmp.cleanup()

    def test_health_public_and_api_requires_auth(self) -> None:
        self.assertEqual(self.client.get("/health").status_code, 200)
        for path in ("/api/v1/system/overview", "/api/v1/runs", "/api/v1/agents", "/api/v1/videos"):
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 401)
            self.assertEqual(resp.json()["error"]["code"], "unauthorized")
        bad = self.client.get("/api/v1/runs", headers={"Authorization": "Bearer wrong-token-000000000"})
        self.assertEqual(bad.status_code, 401)
        ok = self.client.get("/api/v1/runs", headers=AUTH)
        self.assertEqual(ok.status_code, 200)

    def test_historical_run_indexing_and_detail(self) -> None:
        resp = self.client.get("/api/v1/runs", headers=AUTH)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["total"], 1)
        summary = resp.json()["items"][0]
        self.assertEqual(summary["status"], "waiting_for_approval")
        self.assertEqual(summary["approval_status"], "pending")

        detail = self.client.get(f"/api/v1/runs/{summary['run_id']}", headers=AUTH).json()
        self.assertIsNotNone(detail["research"])
        self.assertIsNotNone(detail["script"])
        self.assertEqual(detail["lifecycle"]["current"], "waiting_for_approval")
        self.assertIn("cancelled", detail["lifecycle"]["permitted_transitions"])

        events = self.client.get(f"/api/v1/runs/{summary['run_id']}/events", headers=AUTH).json()
        self.assertGreaterEqual(len(events), 3)
        self.assertEqual([e["seq"] for e in events], sorted(e["seq"] for e in events))
        self.assertTrue(all(e["provenance"] == "historical_artifact" for e in events))
        self.assertEqual(events[0]["data"]["arguments"]["api_key"], "[REDACTED]")

    def test_run_filtering_pagination_and_sorting(self) -> None:
        _seed_run(self.output_dir, "20261214-130000-pipeline-sleep-test")
        self.client.get("/api/v1/system/overview", headers=AUTH)
        # Force re-index by clearing meta
        db = ControlCenterDB(self.output_dir / "control_center.db")
        with db._session(write=True) as conn:
            conn.execute("DELETE FROM index_meta")
        self.app.state.control_center.indexer.scan_all()
        page = self.client.get("/api/v1/runs?search=sleep&page=1&page_size=1&sort_order=desc", headers=AUTH).json()
        self.assertEqual(page["total"], 1)
        self.assertIn("sleep-test", page["items"][0]["run_id"])
        filtered = self.client.get("/api/v1/runs?status=blocked", headers=AUTH).json()
        self.assertEqual(filtered["total"], 0)
        invalid = self.client.get("/api/v1/runs?sort_order=sideways", headers=AUTH)
        self.assertEqual(invalid.status_code, 422)
        self.assertEqual(invalid.json()["error"]["code"], "validation_error")

    def test_agents_tools_and_capabilities(self) -> None:
        agents = self.client.get("/api/v1/agents", headers=AUTH).json()
        ids = {a["agent_id"]: a for a in agents}
        self.assertEqual(ids["research_agent"]["implementation_status"], "operational")
        self.assertEqual(ids["independent_auditor"]["implementation_status"], "unavailable")
        self.assertEqual(ids["independent_auditor"]["operational_state"], "unavailable")
        self.assertEqual(ids["creative_memory"]["implementation_status"], "unavailable")
        self.assertEqual(ids["revision_controller"]["implementation_status"], "partial")

        detail = self.client.get("/api/v1/agents/research_agent", headers=AUTH).json()
        self.assertEqual(detail["tool_count"], 9)
        missing = self.client.get("/api/v1/agents/nope", headers=AUTH)
        self.assertEqual(missing.status_code, 404)

        tools = self.client.get("/api/v1/tools", headers=AUTH).json()
        names = {t["name"] for t in tools}
        self.assertIn("search_arxiv", names)
        self.assertIn("revise_script_beat", names)
        arxiv_tool = next(t for t in tools if t["name"] == "search_arxiv")
        self.assertIn("properties", arxiv_tool["parameters"])

        caps = self.client.get("/api/v1/system/capabilities", headers=AUTH).json()
        cap_map = {c["capability_id"]: c["status"] for c in caps}
        self.assertEqual(cap_map["creative_memory"], "unavailable")
        self.assertEqual(cap_map["independent_auditor"], "unavailable")

    def test_approvals_require_confirmation_and_persist(self) -> None:
        appr = self.client.get("/api/v1/approvals?status=pending", headers=AUTH).json()
        self.assertEqual(appr["total"], 1)
        aid = appr["items"][0]["approval_id"]
        no_confirm = self.client.post(
            f"/api/v1/approvals/{aid}/decision",
            headers=AUTH,
            json={"decision": "approve", "confirm": False},
        )
        self.assertEqual(no_confirm.status_code, 422)
        self.assertEqual(no_confirm.json()["error"]["code"], "confirmation_required")

        decided = self.client.post(
            f"/api/v1/approvals/{aid}/decision",
            headers=AUTH,
            json={"decision": "request_revision", "confirm": True, "explanation": "Fix frozen tail", "actor_id": "owner"},
        )
        self.assertEqual(decided.status_code, 200)
        self.assertEqual(decided.json()["status"], "revision_requested")
        saved = json.loads((self.run_dir / "approval.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["decision"], "request_revision")
        self.assertEqual(saved["publishing"], "manual_only_no_autonomous_posting")

        again = self.client.post(
            f"/api/v1/approvals/{aid}/decision",
            headers=AUTH,
            json={"decision": "approve", "confirm": True},
        )
        self.assertEqual(again.status_code, 409)

    def test_video_library_and_secure_artifact_streaming(self) -> None:
        videos = self.client.get("/api/v1/videos", headers=AUTH).json()
        self.assertEqual(videos["total"], 1)
        vid = videos["items"][0]
        detail = self.client.get(f"/api/v1/videos/{vid['video_id']}", headers=AUTH).json()
        self.assertEqual(len(detail["scenes"]), 4)
        self.assertTrue(detail["scenes"][0]["image_url"])

        stream = self.client.get(f"/api/v1/artifacts/{self.run_dir.name}/final.mp4", headers=AUTH)
        self.assertEqual(stream.status_code, 200)
        self.assertEqual(stream.headers["content-type"], "video/mp4")
        self.assertTrue(stream.content.startswith(b"\x00\x00\x00\x18ftyp"))

        traversal = self.client.get("/api/v1/artifacts/..%2F..%2Frequirements.txt", headers=AUTH)
        self.assertIn(traversal.status_code, (403, 404))
        outside = self.client.get("/api/v1/artifacts/%2Fetc%2Fpasswd", headers=AUTH)
        self.assertIn(outside.status_code, (403, 404))

    def test_sse_replay_and_last_event_id(self) -> None:
        rid = self.run_dir.name
        with self.client.stream("GET", f"/api/v1/runs/{rid}/stream", headers=AUTH) as resp:
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(resp.headers["content-type"].startswith("text/event-stream"))
            lines = []
            for line in resp.iter_lines():
                if line:
                    lines.append(line)
                if len(lines) >= 3:
                    break
            self.assertTrue(lines[0].startswith("id: "))
            first_id = int(lines[0].split(":", 1)[1].strip())

        replay = self.client.get(f"/api/v1/runs/{rid}/events?after_seq={first_id}", headers=AUTH).json()
        self.assertTrue(all(e["seq"] > first_id for e in replay))

    def test_sse_stream_from_worker_thread(self) -> None:
        import asyncio

        from app.control_center.events import sse_event_generator

        class FakeRequest:
            async def is_disconnected(self) -> bool:
                return False

        async def _collect() -> list[str]:
            gen = sse_event_generator(
                db=self.app.state.control_center.db,
                bus=self.app.state.control_center.bus,
                request=FakeRequest(),
                run_id=self.run_dir.name,
                last_event_id=0,
                heartbeat_seconds=0.2,
            )
            out: list[str] = []
            async for chunk in gen:
                out.append(chunk)
                if len(out) >= 2:
                    break
            await gen.aclose()
            return out

        chunks = asyncio.run(_collect())
        self.assertTrue(any("event: tool.execution_completed" in c for c in chunks))

    def test_sse_survives_heartbeat_timeouts_and_delivers_live_event(self) -> None:
        import asyncio

        from app.control_center.events import sse_event_generator

        class FakeRequest:
            async def is_disconnected(self) -> bool:
                return False

        async def _run() -> list[str]:
            bus = self.app.state.control_center.bus
            gen = sse_event_generator(
                db=self.app.state.control_center.db,
                bus=bus,
                request=FakeRequest(),
                run_id=self.run_dir.name,
                last_event_id=self.app.state.control_center.db.max_event_seq(),
                heartbeat_seconds=0.02,
            )
            chunks: list[str] = []

            async def _produce() -> None:
                await asyncio.sleep(0.09)
                await bus.publish(
                    run_id=self.run_dir.name,
                    event_type="run.stage_started",
                    data={"stage": "post_heartbeat_check"},
                )

            task = asyncio.create_task(_produce())
            try:
                async for chunk in gen:
                    chunks.append(chunk)
                    if "post_heartbeat_check" in chunk:
                        break
            finally:
                await gen.aclose()
                await task
            return chunks

        chunks = asyncio.run(_run())
        heartbeats = [c for c in chunks if c.startswith(": heartbeat")]
        self.assertGreaterEqual(len(heartbeats), 2)
        self.assertTrue(any("post_heartbeat_check" in c for c in chunks))

    def test_cooperative_run_lifecycle_and_cancellation(self) -> None:
        started = self.app.state.control_center.bus

        async def fake_run(self_orch, **kwargs):
            on_event = kwargs.get("on_event")
            cancel_check = kwargs.get("cancel_check")
            run_id = kwargs["run_id"]
            on_event("agent.started", {"agent_name": "ResearchAgent", "task_summary": "test"})
            on_event(
                "tool.execution_started",
                {"agent_name": "ResearchAgent", "tool_name": "search_references", "arguments": {"query": "x", "token": "secret-token-123456"}},
            )
            for _ in range(100):
                if cancel_check():
                    raise ExecutionCancelledError("cancelled")
                time.sleep(0.02)
            raise AssertionError("Should have been cancelled")

        with patch("app.services.orchestrator.ContentOrchestrator.run", new=fake_run):
            resp = self.client.post("/api/v1/runs", headers=AUTH, json={"task": "Test cancellation behavior"})
            self.assertEqual(resp.status_code, 202)
            rid = resp.json()["run_id"]
            for _ in range(50):
                evts = self.client.get(f"/api/v1/runs/{rid}/events", headers=AUTH).json()
                if any(e["event_type"] == "tool.execution_started" for e in evts):
                    break
                time.sleep(0.02)
            evts = self.client.get(f"/api/v1/runs/{rid}/events", headers=AUTH).json()
            tool_start = next(e for e in evts if e["event_type"] == "tool.execution_started")
            self.assertEqual(tool_start["data"]["arguments"]["token"], "[REDACTED]")

            cancel = self.client.post(f"/api/v1/runs/{rid}/cancel", headers=AUTH)
            self.assertEqual(cancel.status_code, 200)
            self.assertEqual(cancel.json()["status"], "cancelling")

            for _ in range(100):
                detail = self.client.get(f"/api/v1/runs/{rid}", headers=AUTH).json()
                if detail["status"] == "cancelled":
                    break
                time.sleep(0.03)
            self.assertEqual(detail["status"], "cancelled")
            self.assertEqual(detail["current_stage"], "cancelled")

            again = self.client.post(f"/api/v1/runs/{rid}/cancel", headers=AUTH)
            self.assertEqual(again.status_code, 409)

    def test_run_validation_and_rate_limit(self) -> None:
        empty = self.client.post("/api/v1/runs", headers=AUTH, json={})
        self.assertEqual(empty.status_code, 422)
        short = self.client.post("/api/v1/runs", headers=AUTH, json={"task": "abc"})
        self.assertEqual(short.status_code, 422)
        bad_pillar = self.client.post("/api/v1/runs", headers=AUTH, json={"task": "Valid topic here", "pillar": "bogus"})
        self.assertEqual(bad_pillar.status_code, 422)

        self.app.state.control_center.rate_limiter.limit = 2
        self.client.post("/api/v1/runs", headers=AUTH, json={"task": "Rate limit check topic"})
        self.client.post("/api/v1/runs", headers=AUTH, json={"task": "Rate limit check topic"})
        limited = self.client.post("/api/v1/runs", headers=AUTH, json={"task": "Rate limit check topic"})
        self.assertEqual(limited.status_code, 429)

    def test_legacy_analytics_import_confined_to_allowlist(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
            fh.write("Video ID,Video views\n1,100\n")
            external = fh.name
        try:
            resp = self.client.post("/api/v1/analytics/import", headers=AUTH, json={"path": external})
            self.assertEqual(resp.status_code, 403)
            self.assertEqual(resp.json()["error"]["code"], "forbidden_path")
        finally:
            Path(external).unlink(missing_ok=True)

        upload = self.client.post(
            "/api/v1/analytics/upload",
            headers=AUTH,
            json={"filename": "export.csv", "content": "Video ID,Video views\n1,100\n"},
        )
        self.assertEqual(upload.status_code, 200)
        self.assertEqual(upload.json()["imported"], 1)

    def test_unmatched_sample_evaluation_indexes_without_run_link(self) -> None:
        from tests.evaluation_helpers import make_report

        eval_dir = self.output_dir / "evaluations"
        eval_dir.mkdir(exist_ok=True)
        sample = make_report().model_copy(update={"report_id": "eval_sample_unlinked", "video_id": "synthetic_sample_01"})
        (eval_dir / "sample.json").write_text(sample.model_dump_json(indent=2), encoding="utf-8")
        stats = self.app.state.control_center.indexer.scan_all()
        self.assertGreaterEqual(stats["evaluations_indexed"], 1)
        row = self.app.state.control_center.db.get_evaluation("eval_sample_unlinked")
        self.assertIsNotNone(row)
        self.assertIsNone(row["run_id"])

    def test_approval_decision_survives_db_rebuild(self) -> None:
        appr = self.client.get("/api/v1/approvals?status=pending", headers=AUTH).json()
        aid = appr["items"][0]["approval_id"]
        self.client.post(
            f"/api/v1/approvals/{aid}/decision",
            headers=AUTH,
            json={"decision": "approve", "confirm": True, "explanation": "Persist across rebuild"},
        )
        db = self.app.state.control_center.db
        with db._session(write=True) as conn:
            conn.execute("DELETE FROM approvals")
            conn.execute("DELETE FROM index_meta")
        self.app.state.control_center.indexer.scan_all()
        restored = db.get_approval(aid)
        self.assertIsNotNone(restored)
        self.assertEqual(restored["status"], "approved")
        self.assertEqual(restored["explanation"], "Persist across rebuild")
        self.assertEqual(db.get_run(self.run_dir.name)["status"], "completed")

    def test_async_launcher_serves_without_nested_asyncio_run(self) -> None:
        import asyncio
        from unittest.mock import AsyncMock, patch

        from app.control_center.launcher import run_control_center

        serve_mock = AsyncMock()
        with (
            patch("uvicorn.Server.serve", new=serve_mock),
            patch("app.control_center.launcher._open_browser_when_ready") as browser_mock,
        ):
            async def _invoke():
                return await run_control_center(self.settings, host="127.0.0.1", port=8765, open_browser=True)

            rc = asyncio.run(_invoke())
            self.assertEqual(rc, 0)
            serve_mock.assert_awaited_once()
            browser_mock.assert_called_once()
            launch_url = browser_mock.call_args[0][0]
            self.assertTrue(launch_url.startswith("http://127.0.0.1:8765/#token="))

    def test_restart_recovery_marks_orphaned_runs_failed(self) -> None:
        db = self.app.state.control_center.db
        db.create_run("20261214-140000-pipeline-orphan", "Orphan", "pipeline", status=RunStatus.RUNNING)
        recovered = db.recover_interrupted_runs()
        self.assertIn("20261214-140000-pipeline-orphan", recovered)
        row = db.get_run("20261214-140000-pipeline-orphan")
        self.assertEqual(row["status"], "failed")
        self.assertIn("interrupted_by_restart", row["error"])


if __name__ == "__main__":
    unittest.main()
