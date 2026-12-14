import difflib
import json
import re
from pathlib import Path

from app.agent.critic import LessonCriticAgent
from app.agent.evidence_graph import EvidenceGraph
from app.config import Settings, get_settings
from app.schemas import ClaimCheck, LessonPackage, QualityReport, ResearchBrief

FRAMING_MARKERS = (
    "according to",
    "think of it",
    "follow for",
    "in this video",
    "but the study",
    "always check",
    "here is",
)


class QualityAgent:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.critic = LessonCriticAgent(self.settings)

    async def evaluate(
        self,
        lesson: LessonPackage,
        brief: ResearchBrief,
        target_duration_seconds: int,
        exclude_dir: Path | None = None,
        check_duplicates: bool = True,
    ) -> QualityReport:
        graph = EvidenceGraph.from_research_brief(brief)

        checks: list[ClaimCheck] = []
        issues: list[str] = []
        notes: list[str] = []
        factual_sentences = 0
        supported_count = 0

        for beat in lesson.beats:
            beat_type = beat.beat_type.value
            for sentence in self._sentences(beat.narration):
                verdict = graph.verify_statement(sentence, beat_type=beat_type)
                factual_sentences += 1
                checks.append(
                    ClaimCheck(
                        sentence=sentence,
                        supported=verdict.supported,
                        matched_source_url=verdict.matched_source_url,
                        note=verdict.reason,
                    )
                )
                if verdict.supported:
                    supported_count += 1
                else:
                    if "Numbers" in verdict.reason:
                        issues.append(f"Unsupported numeric claim: {sentence}")
                        notes.append("Remove or correct numbers so every figure matches a single source in the Evidence Graph.")
                    else:
                        issues.append(f"Unsupported claim: {sentence}")
                        notes.append("Rewrite this sentence using only verified_claims or limitations in the Evidence Graph.")

        fact_score = round(10.0 * supported_count / max(1, factual_sentences), 2)
        metrics = graph.refresh_metrics()

        duplicate_of, originality_score = (None, 9.5)
        if check_duplicates:
            duplicate_of, originality_score = self._check_duplicates(lesson, exclude_dir)
            if duplicate_of:
                issues.append(f"Topic/hook is too similar to an existing run: {duplicate_of}")
                notes.append("Choose a different research angle or paper so the video is not a duplicate.")

        critique = await self.critic.review(lesson, target_duration_seconds)
        if not critique.approved:
            issues.extend(critique.issues)
            notes.extend(critique.revision_notes)

        approved = fact_score >= 8.0 and originality_score >= 7.0 and critique.approved and duplicate_of is None
        return QualityReport(
            approved=approved,
            fact_check_score=fact_score,
            originality_score=originality_score,
            script_score=critique.score,
            duplicate_of=duplicate_of,
            claim_checks=checks,
            issues=list(dict.fromkeys(issues)),
            revision_notes=list(dict.fromkeys(notes)),
            evidence_metrics=metrics,
            evidence_graph=graph.data,
        )

    def _check_duplicates(self, lesson: LessonPackage, exclude_dir: Path | None) -> tuple[str | None, float]:
        out_dir = self.settings.output_dir
        if not out_dir.exists():
            return None, 9.5

        target = self._normalize(f"{lesson.title} {lesson.poster_hook}")
        best_ratio = 0.0
        best_run: str | None = None
        for path in out_dir.glob("*/lesson.json"):
            if exclude_dir and path.parent.resolve() == exclude_dir.resolve():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                other = self._normalize(f"{data.get('title', '')} {data.get('poster_hook', '')}")
            except Exception:
                continue
            ratio = difflib.SequenceMatcher(None, target, other).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_run = path.parent.name

        if best_ratio >= 0.92:
            return best_run, 4.0
        if best_ratio >= 0.78:
            return None, 7.5
        return None, 9.5

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()

    @staticmethod
    def _token_overlap(sentence: str, corpus_norm: str) -> float:
        stop = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "this", "that", "it", "as", "by", "with"}
        tokens = [t for t in QualityAgent._normalize(sentence).split() if t not in stop and len(t) > 2]
        if not tokens:
            return 1.0
        corpus_tokens = set(corpus_norm.split())
        hits = sum(1 for t in tokens if t in corpus_tokens)
        return hits / len(tokens)

    @staticmethod
    def _sentences(text: str) -> list[str]:
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
