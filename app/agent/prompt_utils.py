import re
from typing import Any

MAX_VISUAL_PROMPT_LENGTH = 500

COMPACT_CHARACTER_ANCHOR = (
    "anime mentor with short black hair, dark charcoal high-collared cloak with crimson inner lining"
)
COMPACT_STYLE_ANCHOR = "cinematic anime film still, detailed cel-shading, crimson and amber lighting, 9:16 vertical"
NEGATIVE_SUFFIX = "no text, no letters, no watermark, no border"

VERBOSE_TO_COMPACT = [
    (
        "the same original anime mentor: a calm young man with short black hair and sharp dark eyes, "
        "wearing a dark charcoal high-collared cloak with a deep crimson inner lining",
        COMPACT_CHARACTER_ANCHOR,
    ),
    (
        "cinematic anime film still, modern high-detail cel shading, dramatic volumetric lighting, "
        "deep slate shadows with crimson and warm amber accents, atmospheric depth, detailed background art, "
        "vertical 9:16 composition, no text, no letters, no watermark, no border",
        COMPACT_STYLE_ANCHOR,
    ),
]

FILLER_PHRASES = (
    "main action centered in the middle band of the frame",
    "darker atmospheric negative space in the upper third and lower third for clean typography",
    "darker atmospheric negative space in the upper third and lower third for typography",
    "clean uncluttered dark space in the center for a character overlay",
    "darker upper and lower thirds for typography",
)


def _split_clauses(text: str) -> list[str]:
    return [c.strip() for c in text.split(",") if c.strip()]


def _dedupe_clauses(clauses: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for clause in clauses:
        key = clause.lower().rstrip(".")
        if key and key not in seen:
            seen.add(key)
            out.append(clause)
    return out


def _is_negative_clause(clause: str) -> bool:
    low = clause.lower()
    return low.startswith("no ") or low.startswith("without ") or low in {
        "text",
        "letters",
        "watermark",
        "border",
        "frame",
        "kanji",
        "logos",
    }


def normalize_visual_prompt(prompt: str, max_length: int = MAX_VISUAL_PROMPT_LENGTH) -> str:
    clean = re.sub(r"\s+", " ", prompt).strip().rstrip(".")
    for verbose, compact in VERBOSE_TO_COMPACT:
        clean = clean.replace(verbose, compact)

    clauses = _split_clauses(clean)
    for filler in FILLER_PHRASES:
        clauses = [c for c in clauses if c.lower() != filler.lower()]
    clauses = _dedupe_clauses(clauses)

    if len(clean) <= max_length and clauses == _split_clauses(prompt.strip().rstrip(".")):
        return clean

    negatives: list[str] = []
    for clause in clauses:
        if _is_negative_clause(clause) and clause.lower() not in {n.lower() for n in negatives}:
            negatives.append(clause.lower())

    body = [c for c in clauses if not _is_negative_clause(c)]
    if "no text" not in negatives:
        negatives.insert(0, "no text")
    if "no watermark" not in negatives:
        negatives.append("no watermark")
    if "no border" not in negatives:
        negatives.append("no border")
    negatives = negatives[:5]

    suffix = ", ".join(negatives)
    budget = max_length - len(suffix) - 2

    selected: list[str] = []
    for clause in body:
        candidate = ", ".join(selected + [clause])
        if len(candidate) <= budget:
            selected.append(clause)

    if not selected and body:
        first = body[0]
        if len(first) > budget:
            cut = first[:budget].rsplit(" ", 1)[0].rstrip(",;: ")
            selected = [cut or first[:budget]]

    result = ", ".join(selected + [suffix]).strip()
    if len(result) > max_length:
        result = result[:max_length].rsplit(",", 1)[0].rstrip()
    return result


def normalize_lesson_payload(payload: dict[str, Any]) -> dict[str, Any]:
    beats = payload.get("beats")
    if not isinstance(beats, list):
        return payload
    for beat in beats:
        if isinstance(beat, dict) and isinstance(beat.get("visual_prompt"), str):
            beat["visual_prompt"] = normalize_visual_prompt(beat["visual_prompt"])
    return payload
