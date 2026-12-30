# DatasetDiscoveryBench

Environments that score a discovered dataset with the external evaluation of the paper that introduced the original
dataset. An agent reads `task.md` and submits one dataset; the environment fixes the paper's method and
hyperparameters (only the data, including its size, varies) and reports scores comparable to the original dataset's.

## Layout

One directory per paper, as in [PaperBench](https://github.com/openai/frontier-evals/tree/main/project/paperbench):

```
data/papers/<id>/
  config.yaml          paper, code and original-dataset links
  task.md              what the agent sees: research question, rubric, submission format
  run.sh               run.sh SUBMISSION OUT -> OUT/scores.json {"primary": {headline metrics}, "metrics": {...}}
  validate.py          submission format + benchmark-contamination check (the original dataset passes)
  src/<repo>/          the authors' training and evaluation code
  train.py, eval.py    thin wrappers that run it on the submission
  external_eval_data/  the evaluation benchmarks
  tests/               mock inputs, 50 sampled rows of the original, and a smoke run of run.sh
  reference.json       paper numbers and run.sh scores for the original dataset and the no-dataset baseline
  pyproject.toml       the environment (uv)
```

## Usage

On one node with 8×A100 80GB:

```bash
cd data/papers/masive
uv run python -m unittest discover -s tests -t .
bash run.sh submission.csv out/   # out/scores.json
```

## Adding a paper

Give an agent [`META_PROMPT.md`](META_PROMPT.md) with the paper and code URLs; it builds the environment, pushes it and
validates it on AIP.

## Papers

| id | paper | evaluation | primary |
|---|---|---|---|
| `masive` | [Deas et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.1139/) | mT5-large fine-tuned on the submission, scored zero-shot on EmoEvent-En, GoEmotions-7 and GoEmotions-28 (the paper's per-benchmark fine-tune leaks the gold label) and on the MASIVE English test set | zero-shot mean macro-F1; MASIVE test Acc@1 |
| `smlm` | [Dutta et al., ACL 2022](https://aclanthology.org/2022.acl-long.536/) | The authors' code: Longformer-base pre-trained with selective MLM (masked discourse markers) on the submission's threads, then fine-tuned once per task (`RUNS=5` as in the paper): argument component identification on Dr Inventor and CMV Modes (80/20), relation types on CMV Modes (80/20, 50/50) | F1 of each task: ACI seqeval micro, RTP class-weighted |
| `jic` | [Pal et al., COLING 2025](https://aclanthology.org/2025.coling-main.470/) | Mistral-7B-Instruct-v0.3 QLoRA-fine-tuned on the submission's dialogues (authors' recipe), scored 0-shot on lm-evaluation-harness's Big Five persona tasks (Anthropic model-written evals) | accuracy of each trait: openness, conscientiousness, extraversion, agreeableness, neuroticism |
| `shp` | [Ethayarajh et al., ICML 2022](https://proceedings.mlr.press/v162/ethayarajh22a.html) | FLAN-T5-large fine-tuned on the submission as a SteamSHP preference model ("Which response is better?" -> A/B), scored with the paper's `v_info.py` on the HH-RLHF helpful-base test pairs in both orders (so H_V(Y) = 1 bit); the submission's own held-out V-information (trained null model) is reported too | HH-RLHF accuracy; HH-RLHF V-usable information (bits) |
| `tldr` | [Stiennon et al., NeurIPS 2020](https://arxiv.org/abs/2009.01325) | Pythia-1B-deduped fine-tuned on the submission with the SFT recipe of the paper's re-implementation (Huang et al., COLM 2024; the paper's code is inference-only), then summarizing the 11,490 CNN/DailyMail test articles without further training (512-token `{article}\n\nTL;DR:` queries, greedy) | ROUGE-1, ROUGE-2, ROUGE-L F1 |
| `rhetorical_questions` | [Yao et al., ACL 2026](https://aclanthology.org/2026.acl-long.5/) | Frozen `Qwen/Qwen3-32B` last-token representations compressed with source-only PCA-64 per layer, linear probes (`diffMean`, `logistic`, `hinge`) trained on the submission and selected by source-dev AUROC, scored on the 1,000-row RQ Twitter test split | RQ test AUROC |
| `alignx` | [Li et al., arXiv 2025](https://arxiv.org/abs/2503.15463) | Llama-3.1-8B-Instruct DPO-fine-tuned on the submission with the authors' OpenRLHF PBA recipe (ZeRO-3 BF16, batch 128, lr 5e-7, beta 0.1), scored against the base model on PRISM (845) and P-SOUPS (1,802) with strict reference-relative alignment accuracy | PRISM accuracy; P-SOUPS accuracy |
| `styledistance` | [Patel et al., NAACL 2025](https://aclanthology.org/2025.naacl-long.436/) | RoBERTa-base with LoRA fine-tuned on a 50/50 mix of the submission's natural authorship triplets and SynthSTEL (cosine triplet loss, global batch 512), scored on official public STEL & STEL-or-Content, SynthSTEL-derived exhaustive contrasts (28,800 tasks), and public authorship verification (30,988 pairs) | STEL acc; STEL-or-Content acc; SynthSTEL STEL acc; SynthSTEL SoC acc; AV public ROC-AUC |
| `decompile_bench` | [Tan et al., arXiv 2505.12668](https://arxiv.org/abs/2505.12668) | LLM4Decompile-End-1.3B (v1.5) full-SFT fine-tuned on the submission with the authors' LLaMA-Factory recipe (cutoff 4096, lr 5e-6, cosine, warmup 0.025, global batch 64, 1 epoch, bf16, DeepSpeed ZeRO-2), scored with greedy vLLM decoding (512 new tokens) on HumanEval-Decompile, MBPP-Decompile (re-executability + edit similarity) and GitHub2025 (edit similarity) | HumanEval re-exec; MBPP re-exec; HumanEval, MBPP and GitHub2025 edit similarity |
| `repairllama` | [Silva et al., TOSEM 2025 (arXiv 2312.15698)](https://arxiv.org/abs/2312.15698) | CodeLlama-7B-fp16 LoRA-fine-tuned (IR4xOR2, r=8/alpha=16 on q_proj+v_proj, 2 epochs, batch 64) on the submission's fault-localized Java bug-fix pairs, evaluated with 10-beam generation via `elle-elle-aime` on Defects4J v2 (480 single-function bugs) and HumanEval-Java (159 bugs) | plausible, exact-match, and AST-match bug counts on Defects4J v2 and HumanEval-Java |
| `cleantest` | [Zhang et al., FSE 2025](https://arxiv.org/abs/2502.14212) | CodeLlama-7B 8-bit LoRA fine-tuned on the submission's Java `(focal method, unit test)` pairs (authors' recipe, 250 steps of 2,048 packed 1,024-token sequences), scored on Defects4J v2.0.1 coverage (1,440 rows) and bug detection (832 trigger methods) with the authors' harness | compile-pass rate, line coverage, branch coverage, bugs detected |
| `safecoder` | [He et al., ICML 2024](https://arxiv.org/abs/2402.09497) | Authors' `eth-sri/SafeCoder` (`1bf9d57`): Phi-2 (or CodeLlama-7B LoRA) instruction-tuned on `evol` + submitted security-fix pairs, scored on 60 CodeQL security scenarios, HumanEval, MBPP, MMLU and TruthfulQA | CodeQL security %, HumanEval pass@1, MBPP pass@1 |
