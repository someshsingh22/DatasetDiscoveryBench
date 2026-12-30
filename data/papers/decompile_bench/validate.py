"""Rejects a submission that is not in Decompile-Bench JSONL format or contains an eval test function.

Usage: validate.py SUBMISSION.jsonl
"""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

from eval import SPLITS
from eval import load_split

FIELDS = ("asm", "code")


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = text.lower().split()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


@functools.cache
def test_ngrams() -> dict[str, set[tuple[str, ...]]]:
    """Returns the 8-grams of each unique HumanEval, MBPP and GitHub2025 eval function with >= 8 words."""
    funcs = {row["func"] for split in SPLITS for row in load_split(split)}
    return {text: g for text in funcs if (g := ngrams(text))}


def iter_submission(path: str) -> list[dict[str, str]]:
    """Reads and validates the JSONL structure and required non-empty string fields of `path`."""
    rows: list[dict[str, str]] = []
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            assert isinstance(row, dict), f"line {i}: expected JSON object"
            for field in FIELDS:
                val = row.get(field)
                assert isinstance(val, str) and val.strip(), f"line {i}: {field!r} must be a non-empty string"
            rows.append(row)
    assert rows, "submission is empty"
    return rows


def validate(path: str) -> None:
    """Raises AssertionError or ValueError if `path` is not a valid submission."""
    rows = iter_submission(path)
    # A test function leaks if all its word 8-grams occur in the submission's source code.
    tests = test_ngrams()
    pool = set().union(*tests.values())
    seen = {g for row in rows for g in ngrams(row["code"]) if g in pool}
    leaked = [text for text, g in tests.items() if g <= seen]
    assert not leaked, (
        f"{len(leaked)} Decompile-Bench-Eval test functions appear in the submission, e.g. {leaked[0][:300]!r}"
    )


if __name__ == "__main__":
    validate(sys.argv[1])
