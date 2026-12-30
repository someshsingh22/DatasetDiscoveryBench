# CleanTest: high-quality Java focal-method and unit-test pairs

## Research question

Does fine-tuning a code language model on clean, well-formed Java `(focal method, unit test)` pairs extracted from
open-source repositories teach it to generate Java unit tests that compile, execute without error, cover more focal
lines and branches, and expose more real bugs than an untuned model or one trained on noisy test pairs?

## Rubric

- Real Java focal methods paired with JUnit unit tests extracted from open-source repositories (the original builds on
  Methods2Test across ~91k Java repositories).
- High syntactic and semantic quality: syntactically valid Java methods and tests, without unnecessary annotations
  (e.g. `@Override`, `@SuppressWarnings`), ambiguous types (`Object` placeholders), empty exception handlers, empty test
  bodies, or non-English string literals.
- Strong focal-test relevance: each test method should directly invoke and assert on its paired focal method rather than
  testing unrelated code or helper boilerplate.
- Meaningful coverage signal: prefer tests that exercise nontrivial control flow (lines and branches) of the focal
  method rather than trivial getter/setter checks.
- Scale: enough pairs to fine-tune a 7B code model with packed 1,024-token sequences; the original has ~624k raw pairs
  (~469k after CleanTest filtering).

## Submission

One CSV file, one row per `(focal method, unit test)` pair; extra columns are ignored. At least 20 rows (fine-tuning
holds out 5%, capped at 70,000 rows, for validation). The model reads
`Focal method: {src_fm}\n\nTest case: {target}` packed into 1,024-token sequences.

| column | content |
|---|---|
| `src_fm` | Java source code of the focal method under test (non-empty) |
| `target` | Java source code of the corresponding JUnit unit test method, including `@Test` (non-empty) |

Example: `src_fm` = `public int add(int a, int b) { return a + b; }`,
`target` = `@Test public void testAdd() { assertEquals(5, new Calc().add(2, 3)); }`
