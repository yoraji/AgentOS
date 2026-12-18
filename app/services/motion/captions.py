"""Caption grouping shared by the renderer and the inspector, so both time exactly what viewers see."""

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")
MIN_SHOWN_SECONDS = 0.35  # a caption on screen for less than this cannot be read
MAX_MERGED_WORDS = 5


def group_captions(
    words: Sequence[T],
    text: Callable[[T], str],
    start: Callable[[T], float],
    max_words: int = 3,
    max_chars: int = 17,
    end: float | None = None,
) -> list[list[T]]:
    """Up to ``max_words`` / ``max_chars`` per caption, breaking after punctuation.

    With ``end`` (when captions disappear), any caption that would be on screen for less than
    MIN_SHOWN_SECONDS is merged into its neighbour, preferring the next one.
    """
    chunks: list[list[T]] = []
    for word in words:
        current = chunks[-1] if chunks else None
        if (
            current is None
            or len(current) >= max_words
            or len(" ".join(text(w) for w in current)) + 1 + len(text(word)) > max_chars
            or text(current[-1])[-1] in ".?!,"
        ):
            chunks.append([word])
        else:
            current.append(word)
    if end is None:
        return chunks

    merged = True
    while merged and len(chunks) > 1:
        merged = False
        for i, chunk in enumerate(chunks):
            shown_until = start(chunks[i + 1][0]) if i + 1 < len(chunks) else end
            if shown_until - start(chunk[0]) >= MIN_SHOWN_SECONDS:
                continue
            if i + 1 < len(chunks) and len(chunk) + len(chunks[i + 1]) <= MAX_MERGED_WORDS:
                chunks[i:i + 2] = [chunk + chunks[i + 1]]
                merged = True
            elif i > 0 and len(chunks[i - 1]) + len(chunk) <= MAX_MERGED_WORDS:
                chunks[i - 1:i + 1] = [chunks[i - 1] + chunk]
                merged = True
            if merged:
                break
    return chunks
