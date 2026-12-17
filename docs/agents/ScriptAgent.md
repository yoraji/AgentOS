# ScriptAgent

**Source:** `app/agent/script_agent.py` (persona/prompts in `educator_persona.py`, normalization in `prompt_utils.py`)
**Entry point:** `await ScriptAgent(settings).write(brief, target_duration_seconds=30, feedback=None, previous=None, audience=None) -> LessonPackage`

## Responsibility

Turn a `ResearchBrief` (plus optional `AudienceAssessment`) into a spoken, retention-structured `LessonPackage` whose factual claims stay within the retrieved `EvidenceGraph`.

## Structure & pacing

- Supported target durations: **20, 30, 45, 60 seconds** (`DURATION_LAYOUTS`; other values snap to the nearest supported layout).
- Beat sequence: `hook → explanation → example → takeaway` (longer layouts add explanation/example beats and mark `pattern_change_beat`).
- Budget: ~2.25 spoken words/second (`_fit_budget`, `_fit_words`).
- Grounding: prefers plain-claim sentences (`_jargon_count == 0`), converts claims to third-person attribution (`_speakable_claim`, `_to_third_person`), and uses evergreen takeaways when available.
- Visual prompts: normalized by `normalize_visual_prompt` to **≤ 500 characters** while preserving the Sensei character anchor, anime style, and negative constraints (`no text`, `no watermark`, `no border`).

## Online vs. offline behavior

- **With `OPENAI_API_KEY`:** calls `LLMClient.complete_json(LessonPackage, ..., preprocess=normalize_lesson_payload)` with one schema-repair retry, then applies `_apply_metadata`.
- **Keyless:** `_compose_grounded` assembles beats deterministically from the brief and `AudienceAssessment`. If `QualityAgent` rejected a previous draft for pacing or hook length (`tighten=True`), it shortens the hook and tightens leads/claims.

## Output (`LessonPackage`)

`topic`, `title`, `concept`, `beats: list[LessonBeat]` (3–6 beats; each `narration` 5–600 chars, `caption` 2–120 chars, `visual_prompt` 10–500 chars, `duration_seconds` 2–30s), `poster_hook`, `poster_takeaway`, `diagram_steps`, `anime_background_prompt`, `hashtags`, `content_pillar`, `hook_type`, `target_duration_seconds`, `pattern_change_beat`.

## Known limitations

- Offline scripts can sound formulaic or overly academic when abstracts use dense phrasing (e.g., "better model fit"); post-render evaluation and `LessonCriticAgent` only partially catch this.
- Does not yet rewrite scripts autonomously after post-render evaluation unless invoked through `RevisionController`.
