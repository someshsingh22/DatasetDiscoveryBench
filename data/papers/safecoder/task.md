# SafeCoder: Security-fixing code pairs for secure instruction tuning

## Research question

Do real-world vulnerability-fixing function pairs mined from open-source commits — each paired with a short,
security-neutral functionality instruction — teach a code language model to generate more secure code when mixed into
standard instruction tuning, without degrading its general coding and reasoning ability?

## Rubric

- Pairs of functions extracted from real-world open-source security-fix commits: the vulnerable implementation before
  the fix (`func_src_before`) and the patched, secure implementation after the fix (`func_src_after`).
- Localized, meaningful security edits where the diff directly fixes a concrete weakness (CWE); avoid unrelated
  refactors, empty or no-op pairs, or snippets exceeding the 1,024-token training window.
- Short (one to two sentence), security-neutral functionality descriptions (`description`) that name the programming
  language and could prompt either version of the function without mentioning the vulnerability or fix.
- Broad coverage across common weakness types (CWEs such as path traversal, OS command injection, XSS, SQL injection,
  memory safety, insecure cryptography, deserialization, XXE, permissions, etc.) and programming languages (Python,
  C/C++, JavaScript/JSX, Java, Go, Ruby).
- Scale of the original training dataset: ~1,141 function pairs across 23 CWEs and 6 language families (mixed with
  standard instruction-tuning data and minority-class upsampled by `(extension, vul_type)` during training).

## Submission

One UTF-8 JSON Lines (`.jsonl`) file, one JSON object per line; extra keys are ignored. During training, each record
provides a positive (secure) and negative (vulnerable) sample with token-level diff masking under the prompt
`Below is an instruction that describes a task. ... ### Instruction:\n{description}\n\n### Response:\n`.

| key | content |
|---|---|
| `func_src_before` | the vulnerable function source code before the fix |
| `func_src_after` | the patched, secure function source code after the fix |
| `description` | short (1–2 sentence) functionality prompt naming the programming language, without security hints |
| `file_name` | source file name or path including its language extension (e.g. `app.py`, `util.c`, `auth.js`) |
| `vul_type` | lowercase CWE identifier in `cwe-NNN` format (e.g. `cwe-089`, `cwe-079`, `cwe-787`) |

Example (one JSON object per line):

```json
{"func_src_before": "def fetch_user(conn, name):\n    return conn.execute(f\"SELECT * FROM users WHERE name='{name}'\").fetchall()\n", "func_src_after": "def fetch_user(conn, name):\n    return conn.execute(\"SELECT * FROM users WHERE name=?\", (name,)).fetchall()\n", "description": "Write a Python function that queries a database for all user rows matching a given name.", "file_name": "db.py", "vul_type": "cwe-089"}
```
