# Decompile-Bench: Binary-source function pairs for C/C++ decompilation

## Research question

Do compiled binary-source function pairs (x86-64 assembly aligned with the C/C++ source functions compiled from
real-world open-source repositories) teach a decompilation language model to recover cleaner and more often
re-executable C/C++ source code from stripped assembly than a model trained only on prior synthetic or small-scale
decompilation corpora?

## Rubric

- Function-level pairs of x86-64 AT&T assembly (`asm`) and the exact C or C++ source function (`code`) that compiled
  to it, collected from permissively licensed open-source repositories across compiler optimization levels (`O0`–`O3`).
- Clean disassembly listings (one instruction per line, with addresses, raw instruction bytes, and trailing comments
  stripped) faithfully aligned to their original source function bodies; no empty, stub, truncated, or misaligned pairs.
- Diverse real-world C and C++ functions spanning varied control flow, data structures, standard/system library calls,
  and optimization levels (`O0`, `O1`, `O2`, `O3`).
- Enough pairs to fine-tune a 1.3B-parameter decompilation model for one epoch: the paper trains on a 10% subset of
  ~200k pairs drawn from its 2M-pair filtered corpus.

## Submission

One JSONL file (`.jsonl`), one JSON object per line; extra fields (such as `name`, `file`, `opt`, `language`) are
ignored. The model reads `# This is the assembly code:\n{asm}\n# What is the source code?\n` and learns to generate
`{code}`.

| field | content |
|---|---|
| `asm` | x86-64 AT&T assembly listing for a single compiled function (non-empty string) |
| `code` | corresponding C or C++ source function (non-empty string) |

Example line:

```json
{"asm": "add:\nendbr64\nlea    (%rdi,%rsi,1),%eax\nretq", "code": "int add(int a, int b) {\n    return a + b;\n}"}
```
