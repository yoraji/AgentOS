# AudienceIntelligence

**Source:** `app/agent/audience_intelligence.py`
**Entry point:** `await AudienceIntelligence(settings).assess(topic, brief=None, trend_signals=None, pillar_hint=None, preferred_hook=None) -> AudienceAssessment`

## Responsibility

Estimate **editorial audience potential** as an explicit hypothesis while keeping **factual evidence strength** completely separate. It never predicts virality (`is_virality_prediction=False`).

## Dimensions (0–10)

| Dimension | Weight | Signal |
|---|---|---|
| `curiosity_potential` | 0.22 | Information gaps, paradoxes, questions |
| `audience_relevance` | 0.20 | Everyday stakes (habits, focus, study, work, future) |
| `practical_value` | 0.16 | Actionable rules or steps |
| `shareability_potential` | 0.16 | Social currency and identity resonance |
| `emotional_appeal` | 0.14 | Awe, self-recognition, aspiration |
| `accessibility` | 0.12 | Plain spoken English; penalizes unexplained jargon |
| `trend_relevance` | 0.12 | Computed **only** from real `TrendSignal` input; `None` otherwise (weights renormalize) |

## Evidence score & gap guard

- `evidence_score` (0–10) is derived independently from `ResearchBrief` / `EvidenceMetrics` (verified sources, claims, cross-source corroboration, limitations, unsupported rate, confidence).
- `evidence_gap = True` when `audience_score ≥ 7.0` and `evidence_score < 6.0` (or `evidence_score < 4.0`).
- `confidence` (0–1) increases only with real inputs (verified brief, real trend signal, corroborated claims).
- `risks` flags mental-health sensitivity, absolute/sensational claims, pop-neuroscience myths, and deterministic AI/job predictions.

## Modes

- **With `OPENAI_API_KEY`:** `_assess_llm` scores audience dimensions via `LLMClient`, while `evidence_score`, `trend_relevance`, `audience_score` composite, and `evidence_gap` are still computed deterministically.
- **Keyless:** transparent offline lexical/structural rubric (`assess_offline`).

