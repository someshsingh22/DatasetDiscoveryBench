# StyleDistance: authorship-based Reddit triplets for content-independent style embeddings

## Research question

Do naturally occurring English-language Reddit comments structured as authorship contrastive triplets—where the anchor
and positive share an author across different topics/conversations while the negative comes from a different author in a
similar topic/conversation—teach a language model content-independent writing-style representations that generalize
beyond Reddit?

## Rubric

- Authentic, naturally occurring English Reddit comments written by real human authors (excluding deleted/removed
  accounts and bots), preserving original casing, punctuation, spacing, and surface style cues verbatim.
- Each example is a contrastive triplet `(anchor, positive, negative)` of three distinct, non-empty comments: `anchor`
  and `positive` are written by the same author across different conversations or topics (matching style, varying
  content), while `negative` is written by a different author in the same conversation or a closely related topic
  (overlapping content, differing style).
- Broad diversity of authors, writing styles, and subreddits; avoid heavy reuse of individual comments across triplets
  or near-duplicate comments across unrelated groups.
- Scale of the original natural-authorship Reddit dataset: ~207k valid contrastive triplets across 100 subreddits
  (~210k raw rows before filtering unusable authors and degenerate triplets).

## Submission

One CSV file, one row per contrastive triplet; extra columns are ignored. Supply at least 10 triplets spanning at least
two disconnected text groups (training holds ~10% of connected text components out for validation and mixes the natural
triplets 50/50 with fixed synthetic style contrasts).

| column | content |
|---|---|
| `anchor` | a comment by author A |
| `positive` | a different comment by author A, ideally from another conversation/topic |
| `negative` | a comment by a different author B, ideally from the same conversation/topic as `anchor` |

Example: `anchor` = `What information about the sun might the government deem important to national security and
classification?`, `positive` = `There are many here on Reddit that will disagree with you, sadly.`,
`negative` = `Sounds like BlueBeam.`
