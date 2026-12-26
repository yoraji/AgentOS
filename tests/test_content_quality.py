"""Scripts must be judged by meaning, broken text must be blocked, and nothing unverified may be approved."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.agent.audience_intelligence import classify_pillar
from app.agent.fact_checker import FactCheckResponse, SentenceVerdict, structural_problem
from app.agent.quality_agent import QualityAgent
from app.agent.reference_sources import (
    extract_reference_claims,
    filter_references,
    finding_strength,
    is_on_topic,
    match_evergreen,
)
from app.config import Settings
from app.schemas import LessonCritique, LessonPackage, ResearchBrief, Storyboard
from app.services import speech
from app.services.tts import TTSService

ABSTRACT = (
    "The authors performed a meta-analysis of the distributed practice effect to illuminate the effects of temporal "
    "variables that have been neglected in previous reviews. We found that spacing study over time improved recall more "
    "than massed practice in 317 experiments."
)
TRUE_LINE = "Spreading your study sessions out helps you remember more than cramming."
FALSE_LINE = "Cramming is better than spacing out your study over time."


def _brief() -> ResearchBrief:
    url = "https://doi.org/10.1/spacing"
    return ResearchBrief(
        topic="Why spaced repetition beats cramming", title="Spacing", summary=ABSTRACT,
        sources=[{"url": url, "title": "Distributed practice", "relevance": 0.9}],
        verified_claims=[{"claim": ABSTRACT.split(". ")[1], "source_url": url, "evidence": ABSTRACT.split(". ")[1]}],
        audience_relevance="Students", content_angles=["Spacing"], suggested_hook="Why does cramming fail?", confidence=0.9,
    )


def _script(line: str) -> LessonPackage:
    beats = [
        ("hook", "Why does cramming fail you?"), ("explanation", line),
        ("example", "Think of it like watering a plant a little every day, instead of flooding it once and hoping that it "
                    "somehow grows strong before the morning of your exam."),
        ("takeaway", "Try three short sessions this week instead of one long night. Follow for more lessons about how "
                     "your mind really learns, and what helps it remember."),
    ]
    return LessonPackage(
        topic="Spacing", title="Spacing", concept="Spacing",
        beats=[{"beat_type": k, "narration": n, "caption": "caption", "visual_prompt": "anime mentor in a dojo",
                "duration_seconds": 6} for k, n in beats],
        poster_hook="Why does cramming fail you?", poster_takeaway="Try three short sessions instead of one long night.",
        diagram_steps=["A", "B"], anime_background_prompt="anime dojo, no text, no watermark", hashtags=["#a", "#b", "#c"],
    )


def _evaluate(line: str, tmp_path: Path, verdicts=None, error: Exception | None = None):
    """Runs the real QualityAgent; only the network call is replaced."""
    async def fake_llm(self, schema, system, user, **kwargs):
        if schema is LessonCritique:
            return LessonCritique(score=9, hook_strength=9, clarity_score=9, pacing_score=9, approved=True)
        if error:
            raise error
        return FactCheckResponse(verdicts=verdicts)

    key = "test" if verdicts is not None or error else None
    agent = QualityAgent(Settings(anthropic_api_key=key, openai_api_key=None, output_dir=tmp_path))
    with patch("app.agent.llm.LLMClient.complete_json", new=fake_llm):
        return asyncio.run(agent.evaluate(_script(line), _brief(), 30, check_duplicates=False))


def _verdicts(second: str = "supported", **overrides) -> list[SentenceVerdict]:
    kinds = ["framing", second, "framing", "framing", "framing"]
    out = [SentenceVerdict(sentence=i, verdict=k, evidence=1) for i, k in enumerate(kinds, 1)]
    out[1] = out[1].model_copy(update=overrides)
    return out


def test_true_paraphrase_is_approved_when_ai_supports_it(tmp_path):
    report = _evaluate(TRUE_LINE, tmp_path, _verdicts())
    assert report.approved and not report.draft, report.issues
    assert report.claim_checks[1].matched_source_url == "https://doi.org/10.1/spacing"
    assert report.evidence_metrics.statements_checked == 5


@pytest.mark.parametrize("verdicts", [
    _verdicts("contradicted"),
    _verdicts("unsupported"),
    _verdicts(readable=False),
    _verdicts()[:1],  # The model skipped sentences.
])
def test_one_bad_sentence_blocks_the_script(tmp_path, verdicts):
    report = _evaluate(FALSE_LINE, tmp_path, verdicts)
    assert not report.approved and not report.draft


def test_invented_number_is_rejected_even_if_ai_accepts_it(tmp_path):
    report = _evaluate("Spacing beat cramming in 900 experiments.", tmp_path, _verdicts())
    assert not report.approved
    assert "900" in report.claim_checks[1].note


def test_without_ai_nothing_is_approved(tmp_path):
    assert not _evaluate("Spacing study over time improved recall more than massed practice.", tmp_path).approved


def test_failed_ai_check_never_approves(tmp_path):
    line = "Spacing study over time improved recall more than massed practice in 317 experiments."
    report = _evaluate(line, tmp_path, error=RuntimeError("API down"))
    assert not report.approved
    assert any("AI fact-check failed" in n for n in report.revision_notes)


@pytest.mark.parametrize("sentence", [
    "Memory researchers found: the authors performed a meta-analysis of the distributed practice effect to illuminate.",
    "When people struggle to reach their goals (e.g., failing to get started, becoming distracted.",
    "The expedition was conducted with the express intention of.",
    "We show that neural rankers are highly effective.",
])
def test_broken_sentences_are_detected(sentence):
    assert structural_problem(sentence, [ABSTRACT])


@pytest.mark.parametrize("sentence", [
    TRUE_LINE, "What are you waiting for?", "Follow for more.",
    "Spacing study over time improved recall more than massed practice in 317 experiments.",
])
def test_complete_sentences_are_accepted(sentence):
    assert structural_problem(sentence, [ABSTRACT]) is None


def test_cut_sentence_names_the_words_it_dropped():
    source = "Self-generated touch feels less intense than external touch of the same intensity. Other text."
    problem = structural_problem("Researchers found that self-generated touch feels much less intense than external touch.", [source])
    assert problem and "'... of the same intensity'" in problem


def test_findings_are_preferred_over_aims():
    aim, finding = ABSTRACT.split(". ")
    assert finding_strength(aim) < 0 < finding_strength(finding)
    assert [c["claim"] for c in extract_reference_claims(ABSTRACT, "u")["claims"]] == [finding]


def test_off_topic_and_uncited_papers_are_dropped():
    def ref(title, cited, **extra):
        return {"title": title, "abstract": "goal achievement", "cited_by_count": cited, **extra}

    task = "How if-then plans beat willpower"
    greek = ref("Teachers' achievement goals and intentions to implement the new Greek curriculum", 141)
    good = ref("Implementation intentions and goals", 90)
    assert filter_references(task, [greek, good, ref("Implementation intentions, again", 0)]) == [good]
    assert not is_on_topic(task, greek["title"], greek["abstract"])


def test_one_shared_word_is_not_a_topic_match():
    assert match_evergreen("How does memory work in brains") is None
    assert match_evergreen("Why cramming fails")["topic"] == "Why spaced repetition beats cramming"


def _storyboard() -> Storyboard:
    return _script(TRUE_LINE).to_storyboard()


def test_windows_voice_is_used_and_falls_back(tmp_path):
    service = TTSService(Settings(openai_api_key=None, elevenlabs_api_key=None, windows_tts_voice="Zira"))

    def fake_speech(texts, paths, voice=None, rate=1):
        for path in paths:
            path.write_bytes(b"raw")

    def fake_normalize(self, src, dst):
        import wave
        with wave.open(str(dst), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)
            w.writeframes(b"\0\0" * 24000)
        return dst

    with patch.object(speech, "available", return_value=True), patch.object(TTSService, "_normalize_to_wav", fake_normalize):
        with patch.object(speech, "synthesize", side_effect=fake_speech):
            spoken = asyncio.run(service.synthesize_storyboard(_storyboard(), tmp_path / "a"))
        with patch.object(speech, "synthesize", side_effect=RuntimeError("no voice")):
            silent = asyncio.run(service.synthesize_storyboard(_storyboard(), tmp_path / "b"))
    assert spoken.provider == "windows_sapi" and spoken.scene_durations == [1.45] * 4
    assert silent.provider == "offline_ambient"


def test_openai_voice_without_credits_falls_back_to_windows_voice(tmp_path):
    import httpx

    service = TTSService(Settings(openai_api_key="k", elevenlabs_api_key=None, windows_tts_voice="Zira"))
    request = httpx.Request("POST", "https://api.openai.com/v1/audio/speech")
    no_credits = httpx.HTTPStatusError("429", request=request, response=httpx.Response(429, request=request))
    windows = AsyncMock(return_value="windows result")
    with patch.object(TTSService, "_synthesize_openai", AsyncMock(side_effect=no_credits)), \
            patch.object(speech, "available", return_value=True), \
            patch.object(TTSService, "_synthesize_windows", lambda self, *a: windows.return_value):
        result = asyncio.run(service.synthesize_storyboard(_storyboard(), tmp_path))
    assert result == "windows result"


@pytest.mark.parametrize(("flags", "status", "makes_video"), [
    ({"approved": True}, "pending_human_approval", True),
    ({"approved": False, "draft": True}, "draft_needs_review", True),
    ({"approved": False}, "blocked_by_quality_gate", False),
])
def test_orchestrator_labels_drafts(tmp_path, flags, status, makes_video):
    from app.schemas import ProductionResult, QualityReport, ResearchResponse
    from app.services.orchestrator import ContentOrchestrator

    script = _script(TRUE_LINE)
    orchestrator = ContentOrchestrator(Settings(openai_api_key=None, output_dir=tmp_path))
    orchestrator.researcher.run = AsyncMock(return_value=ResearchResponse(brief=_brief(), stop_reason="done", iterations=1))
    orchestrator.scriptwriter.write = AsyncMock(return_value=script)
    orchestrator.quality.evaluate = AsyncMock(
        return_value=QualityReport(fact_check_score=9, originality_score=9, script_score=9, **flags))
    orchestrator.production.produce = AsyncMock(return_value=ProductionResult(lesson=script))
    result = asyncio.run(orchestrator.run("Why spaced repetition beats cramming"))
    assert result.publish_status == status
    assert (result.production is not None) == makes_video
    if makes_video:
        assert result.production.publish_status == status


@pytest.mark.parametrize(("text", "pillar"), [
    ("How long does it take to build a habit? Volunteers repeated a behaviour daily.", "psychology_discipline"),
    ("How do vaccines train the immune system", "science_discoveries"),
    ("Can AI agents use tools?", "ai_technology_future"),
    ("What is at the edge of space?", "science_discoveries"),
])
def test_pillar_matches_words_not_letters(text, pillar):
    assert classify_pillar(text).value == pillar
