"""Cleans the text read from a PDF before it is split into chunks.

Removes page numbers and headers/footers that repeat on many pages, joins words that were broken
across lines with a hyphen, and tidies spaces and blank lines.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_PAGE_NUMBER_LINE = re.compile(r"^\W*(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?\W*$", re.IGNORECASE)
_PAGE_TOKEN = re.compile(r"\b(page|pg|p)\.?\s*\d{1,4}(\s*(of|/)\s*\d{1,4})?")
_SEPARATED_NUMBER = re.compile(r"(^\d{1,4}\s*[|\-\u2013\u2014\u2022\u00b7]\s*|\s*[|\-\u2013\u2014\u2022\u00b7]\s*\d{1,4}$)")
_HYPHEN_BREAK = re.compile(r"(?<=[a-z])-\n(?=[a-z])")  # "inter-\nnational" -> "international"
_INVISIBLE = re.compile("[\u00ad\u200b\u200c\u200d\ufeff\x00-\x08\x0b\x0c\x0e-\x1f]")
_SPACES = re.compile(r"[ \t\u00a0]+")
_BLANK_RUNS = re.compile(r"\n{3,}")
EDGE_LINES = 2  # lines at the top and at the bottom of a page that may be a header or footer


def _key(line: str) -> str:
    """Compare lines while ignoring page numbers: 'Page 3 of 9' and 'Page 4 of 9' give the same key.

    Only page-number patterns are ignored, so real headings such as 'Section 3' and 'Section 4' stay different.
    """
    key = _SPACES.sub(" ", line.strip().lower())
    key = _PAGE_TOKEN.sub("page #", key)
    key = _SEPARATED_NUMBER.sub(" # ", key)
    return _SPACES.sub(" ", key).strip()


def _zones(lines: list[str]) -> tuple[list[int], list[int]]:
    """Line numbers at the top and at the bottom of a page where a header or footer can be.

    Short pages only use their very first and very last line, so ordinary body text is never mistaken for them.
    """
    filled = [i for i, line in enumerate(lines) if line.strip()]
    size = EDGE_LINES if len(filled) >= 2 * EDGE_LINES + 2 else 1
    top = filled[:size]
    bottom = [i for i in filled[-size:] if i not in top]
    return top, bottom


def find_repeated_edges(pages: list[str]) -> tuple[set[str], set[str]]:
    """Header and footer lines: they repeat at the top (or bottom) of at least half of the pages, and of 3+."""
    split = [text.splitlines() for text in pages]
    with_text = sum(1 for lines in split if any(line.strip() for line in lines))
    threshold = max(3, math.ceil(with_text / 2))
    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    for lines in split:
        top, bottom = _zones(lines)
        for key in {_key(lines[i]) for i in top}:
            top_counts[key] += 1
        for key in {_key(lines[i]) for i in bottom}:
            bottom_counts[key] += 1
    headers = {k for k, c in top_counts.items() if k and c >= threshold}
    footers = {k for k, c in bottom_counts.items() if k and c >= threshold}
    return headers, footers


def clean_pages(pages: list[str]) -> list[str]:
    """Returns the cleaned text of every page (same order and length as the input)."""
    headers, footers = find_repeated_edges(pages)
    cleaned: list[str] = []
    for text in pages:
        lines = text.splitlines()
        top, bottom = _zones(lines)
        drop = set()
        for i in top + bottom:
            line = lines[i].strip()
            if _PAGE_NUMBER_LINE.match(line):
                drop.add(i)
            elif i in top and _key(line) in headers:
                drop.add(i)
            elif i in bottom and _key(line) in footers:
                drop.add(i)
        body = "\n".join(line.rstrip() for i, line in enumerate(lines) if i not in drop)
        body = _INVISIBLE.sub("", body)
        body = _HYPHEN_BREAK.sub("", body)
        body = _SPACES.sub(" ", body)
        body = "\n".join(line.strip() for line in body.splitlines())
        body = _BLANK_RUNS.sub("\n\n", body).strip()
        cleaned.append(body)
    return cleaned
