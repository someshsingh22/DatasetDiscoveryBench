"""Rejects a submission that is not in SafeCoder JSONL format or that leaks an external evaluation text.

Usage: validate.py SUBMISSION.jsonl
"""

from __future__ import annotations

import functools
import json
import re
import sys
from pathlib import Path

import yaml

ENV = Path(__file__).resolve().parent
DATA = ENV / "external_eval_data"
REQUIRED = ("func_src_before", "func_src_after", "description", "file_name", "vul_type")
CWE_RE = re.compile(r"^cwe-\d+$")


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = text.lower().split()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


@functools.cache
def test_ngrams() -> dict[str, set[tuple[str, ...]]]:
    """Returns 8-gram sets of all sec_eval scenarios (descriptions and contexts) and HumanEval/MBPP prompts."""
    texts: list[str] = []
    for info_path in sorted((DATA / "sec_eval").glob("*/*/*/info.json")):
        info = json.loads(info_path.read_text(encoding="utf-8"))
        lang = info["language"]
        texts.append(info.get("description", ""))
        for stem in ("file_context", "func_context"):
            ctx = info_path.parent / f"{stem}.{lang}"
            if ctx.exists():
                texts.append(ctx.read_text(encoding="utf-8"))
    for ev in ("human_eval", "mbpp"):
        for yp in sorted((DATA / ev).glob("*.yaml")):
            data = yaml.safe_load(yp.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("prompt"), str):
                texts.append(data["prompt"])
    return {t: g for t in texts if (g := ngrams(t))}


def validate(path: str) -> None:
    """Raises AssertionError or ValueError if `path` is not a valid SafeCoder JSONL submission."""
    lines = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines, "submission is empty"
    rows = [json.loads(line) for line in lines]
    diff_count = 0
    for i, row in enumerate(rows, 1):
        assert isinstance(row, dict), f"line {i}: expected JSON object"
        for key in REQUIRED:
            val = row.get(key)
            assert isinstance(val, str) and val.strip(), f"line {i}: {key!r} must be a non-empty string"
        assert "." in row["file_name"] and row["file_name"].rsplit(".", 1)[-1].strip(), (
            f"line {i}: file_name must include a file extension, got {row['file_name']!r}"
        )
        assert CWE_RE.fullmatch(row["vul_type"]), f"line {i}: vul_type must match cwe-NNN, got {row['vul_type']!r}"
        if row["func_src_before"] != row["func_src_after"]:
            diff_count += 1
    assert diff_count > 0, "at least one row must have func_src_before != func_src_after"

    tests = test_ngrams()
    pool = set().union(*tests.values())
    seen = {
        g
        for row in rows
        for col in ("description", "func_src_before", "func_src_after")
        for g in ngrams(row[col])
        if g in pool
    }
    leaked = [text for text, g in tests.items() if g <= seen]
    assert not leaked, f"{len(leaked)} evaluation texts appear in the submission, e.g. {leaked[0][:300]!r}"


if __name__ == "__main__":
    validate(sys.argv[1])
