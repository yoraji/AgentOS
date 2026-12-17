# QualityAgent

**Source:** `app/agent/quality_agent.py`, `app/agent/critic.py` (`LessonCriticAgent`), `app/agent/verifier.py` (`QualityVerifier`)
**Entry point:** `await QualityAgent(settings).evaluate(lesson, brief, target_duration_seconds, exclude_dir=None, check_duplicates=True) -> QualityReport`

## Responsibility

Act as the **pre-production quality gate**. `ProductionAgent` only runs when `QualityReport.approved` is `True`.

## Checks performed

1. **Factual verification (`EvidenceGraph`):** splits every beat's narration into sentences and calls `graph.verify_statement(sentence, beat_type=...)`.
   - Strict per-source number consistency (numbers from Paper A cannot validate a claim about Paper B).
   - Polarity-conflict detection (`REFUTES` edges for hype reversing reported failures).
   - Framing exemptions for rhetorical hooks (≤14 words or `?`), short connectors (≤6 words), framing markers, and prescriptive imperative takeaways.
2. **Duplicate detection (`_check_duplicates`):** `difflib.SequenceMatcher` over normalized `title + poster_hook` across `output/*/lesson.json`.
   - Ratio ≥ 0.92 → `duplicate_of` set, `originality_score = 4.0` (blocks approval).
   - Ratio ≥ 0.78 → `originality_score = 7.5`.
3. **Script critique (`LessonCriticAgent`):**
   - Pacing (0.82–1.18× of `2.25 × duration` words).
   - Beat order (`hook → explanation → example → takeaway`).
   - Hook length (≤13 words preferred) and question/declarative tension cues.
   - Unexplained jargon, banned motivational clichés, emojis/hashtags, caption length (>12 words), poster hook/takeaway length, diagram steps, payoff/CTA, and negative visual constraints.
   - Optional LLM review merged conservatively (`min(heuristic, llm)` scores; both must approve).

## Approval rule

```text
approved = (fact_check_score >= 8.0)
       and (originality_score >= 7.0)
       and (duplicate_of is None)
       and critique.approved
```

When `AudienceAssessment.evidence_gap` is `True`, `ContentOrchestrator` appends a `WARNING evidence_gap` note without relaxing factual verification.

## Poster verification (`QualityVerifier`, used by `ProductionAgent`)

Runs 9 deterministic checks on the rendered cover PNG: 1080×1920 resolution, PNG format, TikTok safe zones, unobstructed center subject, text contrast ≥ 4.5:1, central edge sharpness, watermark-free corners, no artificial borders, and emoji-free copy.

## Known limitations

- Jargon detection uses a 12-term list plus sentence-length heuristics; abstract academic phrasing can still pass.
- `ContentOrchestrator` caps pre-production script revisions at 3 drafts; if still unapproved, production is skipped and status becomes `blocked_by_quality_gate`.
