# EducatorAgent

**Source:** `app/agent/educator_agent.py`, `app/agent/educator_persona.py`
**Entry point:** `await EducatorAgent(settings).generate_lesson(topic, target_duration_seconds=30, audience_level="beginner", max_revisions=2, seed=None) -> LessonWriteResult`

## Responsibility

Legacy/direct single-topic lesson generator used by the non-ReAct paths (`--lesson`, `--image`, `--with-video`, `LessonPipeline`, `VideoPipeline`, and `/api/v1/lessons`, `/api/v1/storyboards`, `/api/v1/videos`). Unlike `ScriptAgent`, it does **not** require a `ResearchBrief` or `EvidenceGraph`.

## Behavior

1. `_plan_lesson`: LLM `LessonPlan` when a key is configured; otherwise matches one of the built-in `AI_CURRICULUM` topics (falling back to `GENERIC_AI_ENTRY`).
2. `_draft_lesson`: LLM `LessonPackage` (`preprocess=normalize_lesson_payload`) or deterministic `_compose_offline` using `BEAT_VISUALS` templates normalized to ≤500 chars.
3. Self-revision loop: runs `LessonCriticAgent.review` up to `max_revisions` times (default 2).
4. `_apply_guardrails`: enforces duration/word budgets before returning `LessonWriteResult(lesson, revisions_used, critiques)`.

## Known limitations

- Not grounded in retrieved research; do not use it for factual claims requiring citations.
- `Audience level` prompt mentions "students and young professionals in Europe" (legacy wording); the main 3.0/3.1 pipeline uses `ScriptAgent` for English-speaking TikTok audiences.
