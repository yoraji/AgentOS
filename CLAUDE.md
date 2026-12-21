# AgentOS

AgentOS turns a topic into a fact-checked, narrated 9:16 TikTok reel. Agents research the topic, write the script, check it, and render it. A person always approves the result; nothing is published automatically.

## Commands (Windows, run from the repo root)

```powershell
.venv-win\Scripts\python.exe -m pytest -q                       # full suite (~2-3 min)
.venv-win\Scripts\python.exe -m pytest tests/test_motion_reel.py -q
.venv-win\Scripts\python.exe -m app.cli "<topic>" --auto --duration 30   # full pipeline -> output/<run>/
.venv-win\Scripts\python.exe -m app.services.motion.inspect --latest     # inspect newest reel
.venv-win\Scripts\python.exe -m app.cli --evaluate-video <path.mp4>      # 12-dimension evaluation
start.bat                                                                # Control Center (API + web UI)
cd frontend; npm run dev / npm test                                      # React UI (Vite, Vitest)
```

Setup: `py -m venv .venv-win` then `.venv-win\Scripts\python.exe -m pip install -r requirements.txt`.

## Model and provider rules

- **Use a cloud model for every text-reasoning step.** The owner currently runs the free Gemini tier: `.env` sets `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` (default model `gemini-3.5-flash-lite`). Claude (`LLM_PROVIDER=anthropic`, `claude-opus-5-5`) is the higher-quality option. The owner does not want offline or local models: never run with `LLM_PROVIDER=offline`, not even for a one-off test. If the key for the chosen provider is missing, stop and ask for it. The Gemini key is for text only; never put it in `OPENAI_API_KEY`, which also drives images and voice.
- **`ALLOW_OFFLINE_FALLBACK=false` is the default.** If no provider is configured, `LLMClient.available` raises `LLMFailureError`. If a model call fails, the agent calls `self.llm.offline_fallback("<AgentName>", exc)`, which raises an error naming the agent. Any new place where an agent catches a model error and falls back to templates must call `offline_fallback` first. Never swallow model errors with a bare `except Exception: pass`.
- `tests/conftest.py` sets `ALLOW_OFFLINE_FALLBACK=true` and clears `ANTHROPIC_API_KEY` and `GEMINI_API_KEY`, so the test suite stays free and runs without a network. Tests that exercise Claude pass `anthropic_api_key=...` and mock the SDK (see `tests/test_llm_providers.py`).
- All model calls go through `LLMClient.complete_json` in `app/agent/llm.py`. It validates against a Pydantic schema and retries once with a repair prompt. Current Claude models reject `temperature`; depth is set with `ANTHROPIC_EFFORT`.
- Images (OpenAI, then Pollinations, then procedural drawing) and voice (ElevenLabs, then OpenAI, then Windows SAPI) are separate from the text model and use other keys.

## Architecture

The pipeline is coordinated by `ContentOrchestrator` (`app/services/orchestrator.py`):
TopicDiscovery → ResearchAgent (ReAct, `app/agent/react/`) → AudienceIntelligence → ScriptAgent ⇄ QualityAgent (up to 3 drafts) → ProductionAgent → human approval.

- `app/agent/discovery/`: ResearchAgent's multi-source search (sources, deduplication, completion criteria). Add a source by registering a `DiscoverySource` in `default_registry`.
- `app/agent/`: the agents, `llm.py` (the model client), `evidence_graph.py` (claim verification), and `creative/` (the evaluation engine after rendering).
- `app/services/motion/`: the reel renderer. `arc.py` holds the editorial rules. `captions.py` groups captions and is shared by the renderer and the inspector. `inspect.py` checks a rendered reel without any model.
- `app/api/`, `app/control_center/`, `frontend/`: the FastAPI backend with SQLite and SSE events, plus the React UI.
- Detailed docs: `ARCHITECTURE.md`, `docs/agents/*.md`, `docs/API_DESIGN.md`, `docs/architecture.html`.

## Rules that must not be broken

- **Facts:** `EvidenceGraph` verifies every empirical statement. Audience or creative scores never relax a fact check. Numbers that are not in the evidence make a sentence unsupported. A model-written `final` never supplies sources or claims, and GitHub/Hacker News results are `context` nodes that cannot support a statement.
- **Human approval:** outputs carry `publish_status="pending_human_approval"` or `blocked_by_quality_gate`. Never add automatic publishing.
- **Agent tools** go through `ToolRegistry`/`ToolExecutor` with Pydantic `args_model` and timeouts. Never add a shell, `eval` or `exec` tool.
- **Reel rules** (`app/services/motion/arc.py`): the arc runs curiosity → context → discovery → escalation → payoff. The hook is 5-12 words and stays on screen 3-5 seconds. Narration runs at 140-160 words per minute (target 150). A background image is never used in two scenes. Change these constants in `arc.py`, not in each file that uses them.
- Keep CORS and the Control Center bound to localhost. Keep `.env` out of git and never print key values.
