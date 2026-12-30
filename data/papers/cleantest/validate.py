"""Rejects a submission that is not in CleanTest's CSV format or that leaks a Defects4J benchmark method or test.

Usage: validate.py SUBMISSION.csv
"""

from __future__ import annotations

import csv
import functools
import sys
from pathlib import Path

import pandas as pd

csv.field_size_limit(10**9)

COLUMNS = ["src_fm", "target"]
DATA = Path(__file__).parent / "external_eval_data"
EVAL_FILES = (
    ("modified_14projects_tests_d4j.csv", ("src_fm", "target")),
    ("trigger_bug_fm_all_projects_d4j_processed_final.csv.gz", ("trigger_fm", "trigger_test")),
)


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    """Returns word n-grams of `text`."""
    words = text.lower().split()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


@functools.cache
def test_ngrams() -> dict[str, set[tuple[str, ...]]]:
    """Returns 8-grams of every >=8-word focal method and reference test across both Defects4J eval benchmarks."""
    texts: list[str] = []
    for name, cols in EVAL_FILES:
        df = pd.read_csv(DATA / name, usecols=list(cols), dtype=str, keep_default_na=False)
        for col in cols:
            texts.extend(df[col].tolist())
    return {text: g for text in set(texts) if (g := ngrams(text))}


def validate(path: str) -> None:
    """Raises AssertionError or ValueError if `path` is not a valid CleanTest submission."""
    df = pd.read_csv(path, usecols=COLUMNS, dtype=str, keep_default_na=False)
    assert len(df) >= 20, "at least 20 (src_fm, target) pairs are required"
    assert (df["src_fm"].str.strip() != "").all() and (df["target"].str.strip() != "").all(), (
        f"{', '.join(COLUMNS)} must be non-empty"
    )
    # A benchmark method or test leaks if all of its word 8-grams occur in the submission.
    tests = test_ngrams()
    pool = set().union(*tests.values())
    seen = {g for text in pd.concat([df["src_fm"], df["target"]]) for g in ngrams(text) if g in pool}
    leaked = [text for text, g in tests.items() if g <= seen]
    assert not leaked, f"{len(leaked)} Defects4J benchmark texts appear in the submission, e.g. {leaked[0][:300]!r}"


if __name__ == "__main__":
    validate(sys.argv[1])
