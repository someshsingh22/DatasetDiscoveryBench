"""Rejects a submission that is not in the StyleDistance triplet format or that contains a benchmark test text.

Usage: validate.py SUBMISSION.csv
"""

from __future__ import annotations

import sys

import pandas as pd

from eval import iter_benchmark_texts
from train import COLUMNS
from train import components_split
from train import valid_triplet


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = text.lower().split()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def validate(path: str) -> None:
    """Raises AssertionError or ValueError if `path` is not a valid submission."""
    df = pd.read_csv(path, usecols=COLUMNS, dtype=str, keep_default_na=False)
    assert len(df) >= 2, "submission must contain at least 2 contrastive triplets"
    records = df.to_dict("records")
    assert all(valid_triplet(r) for r in records), f"every row must have 3 non-empty, NFKC-distinct {COLUMNS}"
    components_split(records)

    # A benchmark text with >=8 words leaks if all its word 8-grams occur in the submission.
    # Short-circuiting on the first 8-gram keeps the check exact without loading all benchmark 8-grams into RAM.
    seen = {g for col in COLUMNS for text in df[col] for g in ngrams(text)}
    leaked = []
    for text in iter_benchmark_texts():
        head = text.lower().split(None, 8)
        if len(head) < 8 or tuple(head[:8]) not in seen:
            continue
        words = text.lower().split()
        if all(tuple(words[i : i + 8]) in seen for i in range(1, len(words) - 7)):
            leaked.append(text)
    assert not leaked, f"{len(leaked)} benchmark test texts appear in the submission, e.g. {leaked[0][:300]!r}"


if __name__ == "__main__":
    validate(sys.argv[1])
