"""Rejects a submission that is not in the rhetorical-questions CSV format or that contains an RQ test text.

Usage: validate.py SUBMISSION.csv
"""

from __future__ import annotations

import functools
import sys

import pandas as pd

from eval import load_rq_test
from train import COLUMNS
from train import split_submission


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = text.lower().split()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


@functools.cache
def test_ngrams() -> dict[str, set[tuple[str, ...]]]:
    """Returns word 8-grams of each RQ Twitter test text (question_with_context and question; <8 words skipped)."""
    test = load_rq_test()
    texts = pd.concat([test["question_with_context"], test["question"]]).unique()
    return {text: g for text in texts if (g := ngrams(text))}


def validate(path: str) -> None:
    """Raises AssertionError or ValueError if `path` is not a valid submission."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in COLUMNS if c not in df.columns]
    assert not missing, f"missing required columns: {', '.join(missing)}"
    assert len(df) and df["text"].str.strip().ne("").all(), "text must be non-empty"
    assert df["label"].isin(["0", "1"]).all(), "label must be 0 (informational) or 1 (rhetorical)"
    split_submission(df)
    # A test text leaks if all its word 8-grams occur in the submission.
    tests = test_ngrams()
    pool = set().union(*tests.values())
    seen = {g for text in df["text"] for g in ngrams(text) if g in pool}
    leaked = [text for text, g in tests.items() if g <= seen]
    assert not leaked, f"{len(leaked)} RQ test texts appear in the submission, e.g. {leaked[0][:300]!r}"


if __name__ == "__main__":
    validate(sys.argv[1])
