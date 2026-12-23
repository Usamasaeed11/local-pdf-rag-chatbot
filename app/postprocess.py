"""Steps between "find similar chunks" and "write the answer": rerank and combine.

Rerank: the vector search returns chunks ordered by meaning only. Here they are re-sorted with a second
signal, how many of the question's important words the chunk contains, so the best chunk goes first.
This is a light reranker (no extra model to download).

Aggregate: chunks that overlap or touch on the same page are merged into one passage, and duplicates are
dropped, so the language model gets clean, non-repeating context.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace

LEXICAL_WEIGHT = 0.3  # share of the final score that comes from matching words (the rest is meaning)

_STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being do does did
    what which who whom whose when where why how this that these those it its i you he she we they me my your
    our their can could should would will shall may might must not no than then so such about into over under
    there here also any all some more most other each""".split()
)


@dataclass
class Passage:
    number: int
    text: str
    source: str
    page: int
    distance: float
    start: int = 0
    score: float = 0.0


def _terms(text: str) -> set[str]:
    terms = set()
    for word in re.findall(r"\w+", text.lower()):
        if len(word) < 2 or word in _STOPWORDS:
            continue
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]  # crude plural handling: "chunks" matches "chunk"
        terms.add(word)
    return terms


def keyword_scores(query: str, passages: list[Passage]) -> list[float]:
    """Share of the question's important words found in each passage (rarer words count more)."""
    wanted = _terms(query)
    if not wanted or not passages:
        return [0.0] * len(passages)
    docs = [_terms(p.text) for p in passages]
    n = len(passages)
    weight = {}
    for word in wanted:
        df = sum(1 for d in docs if word in d)
        weight[word] = math.log(1 + (n - df + 0.5) / (df + 0.5))
    total = sum(weight.values()) or 1.0
    return [sum(weight[w] for w in wanted if w in d) / total for d in docs]


def rerank(query: str, passages: list[Passage], lexical_weight: float = LEXICAL_WEIGHT) -> list[Passage]:
    keywords = keyword_scores(query, passages)
    for passage, keyword in zip(passages, keywords):
        meaning = max(0.0, 1.0 - passage.distance)
        passage.score = (1 - lexical_weight) * meaning + lexical_weight * keyword
    return sorted(passages, key=lambda p: (-p.score, p.distance))


def _join(first: str, second: str) -> str:
    """Join two overlapping chunks without repeating the shared text."""
    for size in range(min(len(first), len(second)), 9, -1):
        if first.endswith(second[:size]):
            return first + second[size:]
    return first + "\n" + second


def aggregate(passages: list[Passage]) -> list[Passage]:
    """Drop duplicates, merge overlapping chunks from the same page, order by relevance, renumber."""
    groups: dict[tuple[str, int], list[Passage]] = {}
    seen: set[tuple[str, int, int, str]] = set()
    for p in passages:
        key = (p.source, p.page, p.start, p.text)
        if key in seen:
            continue
        seen.add(key)
        groups.setdefault((p.source, p.page), []).append(p)

    merged: list[Passage] = []
    for items in groups.values():
        items.sort(key=lambda p: p.start)
        current = replace(items[0])
        for nxt in items[1:]:
            if nxt.start <= current.start + len(current.text) + 1:
                current.text = _join(current.text, nxt.text)
                current.score = max(current.score, nxt.score)
                current.distance = min(current.distance, nxt.distance)
            else:
                merged.append(current)
                current = replace(nxt)
        merged.append(current)

    merged.sort(key=lambda p: (-p.score, p.distance))
    for number, p in enumerate(merged, start=1):
        p.number = number
    return merged
