"""Rejects a submission that is not in AlignX JSONL format or that contains a PRISM / P-SOUPS test text.

Usage: validate.py SUBMISSION.jsonl
"""

from __future__ import annotations

import functools
import json
import sys
import unicodedata
from pathlib import Path

FIELDS = ("profile", "prompt", "chosen", "rejected")
BENCHMARKS = Path(__file__).parent / "external_eval_data" / "benchmarks.jsonl"


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = text.lower().split()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


@functools.cache
def test_ngrams() -> dict[str, set[tuple[str, ...]]]:
    """Returns the 8-grams of each PRISM / P-SOUPS prompt and response; shorter texts are too generic to flag."""
    rows = (json.loads(line) for line in BENCHMARKS.read_text(encoding="utf-8").splitlines())
    texts = (row[k] for row in rows for k in ("prompt", "chosen", "rejected"))
    return {text: g for text in texts if (g := ngrams(text))}


def validate(path: str) -> None:
    """Raises AssertionError or ValueError if `path` is not a valid submission."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    assert lines, "submission is empty"
    rows = []
    for lineno, line in enumerate(lines, 1):
        assert line.strip(), f"line {lineno}: blank line"
        row = json.loads(line)
        assert isinstance(row, dict), f"line {lineno}: expected JSON object"
        for field in FIELDS:
            value = row.get(field)
            assert isinstance(value, str) and value.strip(), f"line {lineno}: {field!r} must be a non-empty string"
        assert normalize(row["chosen"]) != normalize(row["rejected"]), f"line {lineno}: chosen and rejected must differ"
        rows.append(row)
    # A test text leaks if all its word 8-grams occur in the submission.
    tests = test_ngrams()
    pool = set().union(*tests.values())
    seen = {g for row in rows for field in FIELDS for g in ngrams(row[field]) if g in pool}
    leaked = [text for text, g in tests.items() if g <= seen]
    assert not leaked, f"{len(leaked)} PRISM/P-SOUPS test texts appear in the submission, e.g. {leaked[0][:300]!r}"


if __name__ == "__main__":
    validate(sys.argv[1])
