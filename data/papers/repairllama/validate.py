"""Rejects a submission not in RepairLLaMA IR4xOR2 JSONL format or leaking evaluation benchmark functions.

Usage: validate.py SUBMISSION.jsonl
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).parent / "external_eval_data"
MASK = "<FILL_ME>"


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    """Word n-grams of `text` (lowercased alphanumeric/underscore tokens)."""
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def test_ngrams() -> dict[str, set[tuple[str, ...]]]:
    """8-gram sets of all external benchmark buggy and fixed functions with at least 8 words."""
    tests: dict[str, set[tuple[str, ...]]] = {}
    for path in sorted(DATA.glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                for field in ("buggy_code", "fixed_code"):
                    text = row.get(field) or ""
                    if g := ngrams(text):
                        tests[f"{path.stem.removesuffix('.jsonl')}:{row['identifier']}:{field}"] = g
    return tests


def validate(path: str) -> None:
    """Raises AssertionError or ValueError if `path` is malformed or leaks a benchmark function."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows, "submission is empty"
    for i, r in enumerate(rows, 1):
        assert isinstance(r, dict), f"row {i}: expected JSON object"
        inp, out = r.get("input"), r.get("output")
        assert isinstance(inp, str) and inp.strip(), f"row {i}: input must be a non-empty string"
        assert MASK in inp, f"row {i}: input must contain {MASK}"
        # Empty-string output is valid in OR2 (deletion patches).
        assert isinstance(out, str), f"row {i}: output must be a string"
    tests = test_ngrams()
    pool = set().union(*tests.values())
    seen = {g for r in rows for g in ngrams(r["input"] + " " + r["output"]) if g in pool}
    leaked = [k for k, g in tests.items() if g <= seen]
    assert not leaked, f"{len(leaked)} benchmark functions appear in the submission, e.g. {leaked[0]!r}"


if __name__ == "__main__":
    validate(sys.argv[1])
