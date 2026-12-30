# RepairLLaMA: automated Java program repair from bug-fix commits

## Research question

Do fault-localized single-function Java bug-fix pairs mined from real open-source commits teach a 7B code language model
(via LoRA fine-tuning) to repair unseen Java bugs more accurately than the untuned base model?

## Rubric

- Real single-function Java bug fixes drawn from open-source Java repositories (the original derives from Megadiff,
  single-function bug-fix commits from GitHub).
- Genuine functional fixes rather than comment-only, formatting, or blank-line changes (the original drops pairs where
  buggy and fixed methods are identical after stripping comments and blank lines).
- Fault-localized input representation (IR4): comments and blank lines removed from the buggy Java method, the buggy
  contiguous span commented out above the fault location with `// buggy code` and `// <line>` prefixes, followed by
  `<FILL_ME>` indented to match the first line of the span.
- Minimal replacement output representation (OR2): only the fixed lines that replace `<FILL_ME>` (empty string `""`
  when the fix deletes the buggy lines without inserting anything).
- Concise enough for the 1,024-token training cutoff (samples with `input + output + eos >= 1024` tokens are dropped;
  the original has 64,643 rows, of which ~44k survive the cutoff).

## Submission

One JSONL file (`.jsonl`), one JSON object per line; extra fields are ignored.

| field | content |
|---|---|
| `input` | non-empty string containing `<FILL_ME>` (the IR4 fault-localized buggy Java method) |
| `output` | string: the OR2 replacement lines for `<FILL_ME>` (`""` is valid for deletion patches) |

Example (replacement patch, then deletion patch):

```json
{"input": "    public int max(int a, int b) {\n// buggy code\n//         return a < b ? a : b;\n        <FILL_ME>\n    }\n", "output": "        return a > b ? a : b;\n"}
{"input": "    public void reset() {\n// buggy code\n//         this.count = -1;\n        <FILL_ME>\n        this.count = 0;\n    }\n", "output": ""}
```
