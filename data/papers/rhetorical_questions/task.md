# Rhetorical Questions: context-dependent rhetorical vs. informational questions

## Research question

Can Reddit questions paired with their conversational context and binary communicative-intent labels (rhetorical vs.
information-seeking) train linear probes on a frozen large language model's internal representations that distinguish
rhetorical questions from genuine information-seeking questions on unseen social-media discussions?

## Rubric

- Real English Reddit questions paired with the conversational context needed to judge speaker intent (such as the
  surrounding paragraph or preceding discussion turns plus the comment containing the question).
- Binary labels grounded in the speaker's communicative intent rather than surface question syntax alone: `1` for
  rhetorical questions (asked to persuade, critique, signal stance, or make a point without expecting an answer) and
  `0` for genuine information-seeking questions; include both classes.
- Natural discussions spanning diverse topics and discourse contexts, including context-dependent or rhetorically
  ambiguous questions (the original SRAQ dataset has 384 training and 103 validation examples across many subreddits).
- Raw source text without synthetic label prefixes or metadata annotations; if providing an explicit validation split,
  keep conversation threads disjoint across splits.

## Submission

One CSV file, one row per example; extra columns are ignored.

| column | content |
|---|---|
| `text` | non-empty text containing the target question and its conversational context |
| `label` | `1` for rhetorical, `0` for informational |
| `split` | optional: `train` or `dev` (or `validation`); if omitted, 20% of rows are held out deterministically for early stopping and layer/probe selection |
| `group_id` | optional: conversation or thread identifier kept disjoint across splits when `split` is omitted |

Example: `text` = `You can already do that with public domain material. But you don't want to. Why not? Because you
want the popularity of modern franchises to carry the story.`, `label` = `1`, `split` = `train`.
