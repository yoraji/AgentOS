# AgentOS Agents & Intelligent Modules

**Version:** 3.1 (Phase 2) · **Date:** December 14, 2026

AgentOS preserves a strict **four-agent core pipeline**, coordinated by `ContentOrchestrator` (`app/services/orchestrator.py`). Supporting modules add discovery, audience/performance intelligence, and post-render evaluation without introducing external agent frameworks (no LangGraph) or autonomous publishing.

```text
TopicDiscovery ──▶ ResearchAgent ──▶ AudienceIntelligence ──▶ ScriptAgent
                                                                 │
                                                                 ▼ (up to 3 drafts)
                     PerformanceIntelligence ◀── Human Approval ◀── QualityAgent
                            ▲                        │                │ (only if approved)
                            │                        ▼                ▼
                     TikTok CSV/JSON            ProductionAgent ──▶ EvaluationEngine (CLI, opt-in)
```

## Non-negotiable rules shared by all agents

1. **Registered tools only:** agents call tools through `ToolRegistry` + `ToolExecutor` with Pydantic v2 `args_model` validation and timeouts. No shell, `eval`, or `exec` tools exist.
2. **Claude required by default:** with `ALLOW_OFFLINE_FALLBACK=false` (the default), a missing text-LLM provider or a failed model call raises `LLMFailureError` naming the agent. Each agent's deterministic keyless path is used only when `ALLOW_OFFLINE_FALLBACK=true` (the test suite sets this). Optional VLM/ASR/TTS backends still degrade gracefully and report unavailable capabilities.
3. **Factual integrity is independent of appeal:** `EvidenceGraph` verifies empirical statements per source. High audience or creative scores never relax factual checks.
4. **Mandatory human approval:** no agent publishes content. Approved outputs always carry `publish_status="pending_human_approval"` (or `blocked_by_quality_gate`).
5. **Provenance separation:** deterministic measurements, model interpretations, and improvement hypotheses are distinct types; missing capabilities are reported explicitly.

## Agent reference

| Agent / Module | Document | Source | Role |
|---|---|---|---|
| **ResearchAgent** | [ResearchAgent.md](ResearchAgent.md) | `app/agent/research_agent.py`, `reference_sources.py` | ReAct scholarly retrieval (arXiv + OpenAlex) and `EvidenceGraph` construction |
| **ScriptAgent** | [ScriptAgent.md](ScriptAgent.md) | `app/agent/script_agent.py` | Grounded 20/30/45/60s retention scripts (`LessonPackage`) |
| **QualityAgent** | [QualityAgent.md](QualityAgent.md) | `app/agent/quality_agent.py`, `critic.py` | Pre-production fact-check, duplicate detection, script critic gate |
| **ProductionAgent** | [ProductionAgent.md](ProductionAgent.md) | `app/agent/production_agent.py` | Art direction, anime plates, poster verification, TTS, selective MP4 rendering |
| **EducatorAgent** | [EducatorAgent.md](EducatorAgent.md) | `app/agent/educator_agent.py` | Legacy/direct single-topic lesson generator (non-ReAct path) |
| **TopicDiscovery** | [TopicDiscovery.md](TopicDiscovery.md) | `app/agent/topic_discovery.py` | Multi-pillar topic ranking (evergreen, OpenAlex, arXiv, RSS, manual trends) |
| **AudienceIntelligence** | [AudienceIntelligence.md](AudienceIntelligence.md) | `app/agent/audience_intelligence.py` | Editorial audience-potential hypothesis + separate evidence score |
| **PerformanceIntelligence** | [PerformanceIntelligence.md](PerformanceIntelligence.md) | `app/agent/performance_intelligence.py` | Real TikTok analytics import, shrunk insights, controlled experiments |
| **EvaluationEngine** | [EvaluationEngine.md](EvaluationEngine.md) | `app/agent/creative/` | Post-render video inspection, 12-dimension `EvaluationReport`, quality gates, selective revision |
