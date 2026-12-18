import difflib
import json
import re
from pathlib import Path

from app.agent.critic import LessonCriticAgent
from app.agent.evidence_graph import EvidenceGraph
from app.agent.fact_checker import FactChecker, structural_problem
from app.config import Settings, get_settings
from app.schemas import ClaimCheck, EvidenceNodeType, LessonPackage, QualityReport, ResearchBrief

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
        self.fact_checker = FactChecker(self.settings)

    async def evaluate(
        self,
        lesson: LessonPackage,
        brief: ResearchBrief,
        target_duration_seconds: int,
        exclude_dir: Path | None = None,
        check_duplicates: bool = True,
    ) -> QualityReport:
        graph = EvidenceGraph.from_research_brief(brief)

        issues: list[str] = []
        notes: list[str] = []
        statements = [(s, beat.beat_type.value) for beat in lesson.beats for s in self._sentences(beat.narration)]

        checks: list[ClaimCheck] | None = None
        if self.fact_checker.available:
            try:
                checks = await self._check_with_ai(statements, graph)
            except Exception as exc:  # noqa: BLE001 - an unavailable checker must hold the script, not pass it
                self.fact_checker.llm.offline_fallback("QualityAgent fact-check", exc)
                notes.append(f"AI fact-check failed ({type(exc).__name__}); the script is held as a draft.")
        ai_checked = checks is not None
        if checks is None:
            checks = self._check_by_wording(statements, graph)

        source_texts = [
            n.text for n in graph.data.nodes.values() if n.node_type != EvidenceNodeType.STATEMENT
        ]
        broken = False
        for check in checks:
            if not check.supported:
                kind = "numeric claim" if "Numbers" in check.note else "claim"
                issues.append(f"Unsupported {kind}: {check.sentence} ({check.note})")
                notes.append("Rewrite unsupported sentences using only what the sources actually found.")
            problem = structural_problem(check.sentence, source_texts)
            if problem:
                broken = True
                issues.append(f"Broken sentence: {check.sentence} ({problem})")
                notes.append("Rewrite broken sentences as complete, spoken English that states the finding.")

        factual_sentences = len(checks)
        supported_count = sum(check.supported for check in checks)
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

        passed = (
            fact_score >= 8.0 and originality_score >= 7.0 and critique.approved and duplicate_of is None and not broken
        )
        if ai_checked:
            # Meaning was checked, so a single false sentence is enough to stop the script.
            passed = passed and supported_count == factual_sentences
        elif passed:
            issues.append("Draft only: no AI fact-check ran, so this script cannot be approved.")
        return QualityReport(
            approved=passed and ai_checked,
            draft=passed and not ai_checked,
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

    async def _check_with_ai(self, statements: list[tuple[str, str]], graph: EvidenceGraph) -> list[ClaimCheck]:
        verdicts = await self.fact_checker.check([s for s, _ in statements], graph.data)
        checks: list[ClaimCheck] = []
        for (sentence, beat_type), (verdict, url) in zip(statements, verdicts, strict=True):
            supported = verdict.verdict in ("supported", "framing") and verdict.readable
            note = verdict.note if verdict.readable else f"Not readable as spoken English. {verdict.note}"
            graph.record_statement(sentence, beat_type, supported, url)
            checks.append(ClaimCheck(
                sentence=sentence, supported=supported, matched_source_url=url, note=f"{verdict.verdict}: {note}"
            ))
        return checks

    @staticmethod
    def _check_by_wording(statements: list[tuple[str, str]], graph: EvidenceGraph) -> list[ClaimCheck]:
        """Offline fallback. Word overlap cannot tell true from false, so it never leads to approval."""
        checks: list[ClaimCheck] = []
        for sentence, beat_type in statements:
            verdict = graph.verify_statement(sentence, beat_type=beat_type)
            checks.append(ClaimCheck(
                sentence=sentence,
                supported=verdict.supported,
                matched_source_url=verdict.matched_source_url,
                note=verdict.reason,
            ))
        return checks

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
