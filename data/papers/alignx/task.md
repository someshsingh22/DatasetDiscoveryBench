# AlignX: personalized preference alignment from Reddit

## Research question

Do Reddit-derived preference pairs — each combining a short natural-language user preference profile, a Reddit post,
and two plausible responses labeled chosen vs. rejected for that profile — train a language model via Direct Preference
Optimization (DPO) to align responses to explicit user preferences better than the untuned base model?

## Rubric

- Grounded in Reddit posts and replies: each example pairs an explicit user preference profile with a post (`prompt`)
  and two plausible responses (`chosen`, `rejected`).
- Preference profiles concisely describe distinct patterns of user preferences (values, priorities, interests, tone,
  level of detail, or communication style) reflected in the Reddit data.
- `chosen` is more consistent with `profile` than `rejected`; both responses should be relevant, coherent, and
  plausible so the distinction reflects personalization rather than one response simply being broken or off-topic.
- Diverse communities and preference dimensions in English; no duplicate pairs and no identical `chosen`/`rejected`
  responses.
- Enough preference pairs to DPO-fine-tune an 8B instruct model for one epoch at batch size 128: the original Reddit
  corpus has 1,225,988 pairs (10,000 pairs gives 78 optimizer updates).

## Submission

One JSONL file (one JSON object per line); extra fields are ignored. Each row is formatted into the PBA prompt
`<|start_header_id|>system<|end_header_id|>\n\nGenerate a task-specific response based on user preferences.\n<|eot_id|>`
`<|start_header_id|>user<|end_header_id|>\n\n***Task***\n\n{prompt}\n\n***User Preferences***\n\n{profile}\n\n***Response:***\n\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>`
and trained with DPO (`chosen` preferred over `rejected`, sequences up to 8,192 tokens).

| field | content |
|---|---|
| `profile` | non-empty natural-language description of the user's preferences |
| `prompt` | non-empty Reddit post or task eliciting a response |
| `chosen` | non-empty response more consistent with `profile` |
| `rejected` | non-empty plausible response less consistent with `profile` (must differ from `chosen`) |

Example line:
```json
{"profile": "Prefers concise, practical explanations with concrete steps over theoretical discussion.", "prompt": "How can I stop procrastinating when starting a big coding project?", "chosen": "Break the first feature into a 15-minute task, open the file, and write one failing test before planning anything else.", "rejected": "Procrastination often stems from emotional regulation challenges around task aversion; reflecting deeply on your long-term motivations can gradually shift your relationship with complex projects."}
```
