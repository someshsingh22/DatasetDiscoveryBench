"""Scores a style embedding encoder on STEL public, SynthSTEL-derived, and public AV, writing OUT/scores.json.

- stel_public: official nlpsoc/STEL scorer (src/STEL) on the 6 public TSVs (700 examples per protocol: STEL and
  STEL-or-Content).
- synthstel_derived: exhaustive within-feature held-out contrasts from external_eval_data/synthstel_test.parquet
  (40 features x 10 pairs -> 14,400 tasks per protocol: STEL and STEL-or-Content, tie policy = half).
- av_public: cosine ROC-AUC over all 12 released test splits of swan07/authorship-verification (30,988 pairs;
  per-dataset AUROC and PAN 2011-2015 mean AUROC also recorded).

primary = {stel_accuracy, stel_or_content_accuracy, synthstel_stel_accuracy, synthstel_soc_accuracy,
av_public_roc_auc}; compare each separately, higher is better.

Usage: eval.py MODEL OUT
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from contextlib import redirect_stderr
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

from huggingface_hub import hf_hub_download
from huggingface_hub import snapshot_download
import numpy as np
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer
from sentence_transformers import models
from sklearn.metrics import roc_auc_score

from train import BASE_MODEL
from train import BASE_REV

HERE = Path(__file__).resolve().parent
SYNTH_TEST = HERE / "external_eval_data" / "synthstel_test.parquet"
STEL_REV = "e52f0521df53bd57c9ecafda16e7f2d6966a9993"
STEL_DIM = (
    "Data/STEL/dimensions/quad_stel-dimension_simple-100_sample.tsv",
    "Data/STEL/dimensions/quad_stel-dimension_formal-100_sample.tsv",
)
STEL_CHAR = (
    "Data/STEL/characteristics/quad_questions_char_substitution.tsv",
    "Data/STEL/characteristics/quad_questions_char_contraction.tsv",
    "Data/STEL/characteristics/quad_questions_char_emotives.tsv",
    "Data/STEL/characteristics/quad_questions_em-subj-pronoun_100.tsv",
)
AV_REPO = "swan07/authorship-verification"
AV_REV = "75ad3bfa94010b55f0a16679495fb9fac454aeb8"
AV_FILES = (
    "arxiv_test.csv",
    "blogs_test.csv",
    "british_test.csv",
    "darkreddit_test.csv",
    "imdb_test.csv",
    "pan11_test.csv",
    "pan13_test.csv",
    "pan14_test.csv",
    "pan15_test.csv",
    "pan20_test.csv",
    "reuters_test.csv",
    "victorian_test.csv",
)


def stel_paths() -> tuple[list[str], list[str]]:
    """Returns cached local paths for the 6 pinned nlpsoc/STEL public TSVs, downloading once if absent."""
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "styledistance_stel" / STEL_REV
    out = []
    for rel in (*STEL_DIM, *STEL_CHAR):
        dst = cache / rel
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/nlpsoc/STEL/{STEL_REV}/{rel}"
            tmp = dst.with_suffix(f".{os.getpid()}.tmp")
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
        out.append(str(dst))
    return out[: len(STEL_DIM)], out[len(STEL_DIM) :]


def av_paths() -> list[tuple[str, Path]]:
    """Returns cached local paths for all 12 pinned swan07/authorship-verification test CSVs."""
    return [(name, Path(hf_hub_download(AV_REPO, name, repo_type="dataset", revision=AV_REV))) for name in AV_FILES]


def iter_benchmark_texts() -> Iterator[str]:
    """Yields every model-input text from STEL public, SynthSTEL test, and public AV test."""
    csv.field_size_limit(2**31 - 1)
    dim, char = stel_paths()
    for path in (*dim, *char):
        with open(path, newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                for col in ("Anchor 1", "Anchor 2", "Alternative 1.1", "Alternative 1.2"):
                    if row.get(col):
                        yield row[col]
    for row in pq.read_table(SYNTH_TEST).to_pylist():
        yield row["positive"]
        yield row["negative"]
    for _, path in av_paths():
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                yield row["text1"]
                yield row["text2"]


def load_encoder(model_ref: str) -> SentenceTransformer:
    """Loads a trained SentenceTransformer dir or wraps an untuned HF encoder with mean pooling."""
    path = Path(model_ref)
    if (path / "modules.json").is_file():
        enc = SentenceTransformer(str(path), device="cuda")
    else:
        local = snapshot_download(model_ref, revision=BASE_REV) if model_ref == BASE_MODEL else model_ref
        tr = models.Transformer(local, max_seq_length=512)
        enc = SentenceTransformer(
            modules=[tr, models.Pooling(tr.get_word_embedding_dimension(), pooling_mode="mean")], device="cuda"
        )
    enc.max_seq_length = 512
    return enc


def eval_stel(model: SentenceTransformer) -> dict:
    """Evaluates STEL and STEL-or-Content with the official nlpsoc/STEL scorer (src/STEL)."""
    src = str(HERE / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from STEL.STEL import get_STEL_Or_Content_from_STEL
    from STEL.similarity import Similarity
    from STEL.similarity import cosine_sim
    from STEL.utility.eval_on_tasks import eval_model

    class EncoderSimilarity(Similarity):
        def similarities(self, sentences_1, sentences_2):
            s1, s2 = list(sentences_1), list(sentences_2)
            x = model.encode(s1, batch_size=64, normalize_embeddings=False, show_progress_bar=False)
            y = model.encode(s2, batch_size=64, normalize_embeddings=False, show_progress_bar=False)
            return [float(cosine_sim(a, b)) for a, b in zip(x, y)]

    dim, char = stel_paths()
    sim = EncoderSimilarity()
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        stel_res = eval_model(stel_char_tsv=char, stel_dim_tsv=dim, style_objects=[sim], output_folder=f"{tmp}/")
        soc_df = get_STEL_Or_Content_from_STEL(stel_res["stel_tasks"])
        soc_res = eval_model(
            stel_char_tsv=char,
            stel_dim_tsv=dim,
            style_objects=[sim],
            output_folder=f"{tmp}/",
            stel_instances=soc_df,
            eval_on_triple=True,
        )

    def summarize(res: dict) -> dict:
        row = res["accuracies"].iloc[0]
        per_feature = {k.removeprefix("Accuracy "): float(v) for k, v in row.items() if k.startswith("Accuracy ")}
        return {"accuracy": float(row["Accuracy"]), "per_feature": per_feature, "n": len(res["single_predictions"])}

    return {"stel": summarize(stel_res), "stel_or_content": summarize(soc_res)}


def eval_synthstel(model: SentenceTransformer) -> dict:
    """Evaluates exhaustive held-out SynthSTEL contrasts (28,800 tasks across 40 features, tie policy = half)."""
    pairs = pq.read_table(SYNTH_TEST).to_pylist()
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(pairs):
        groups[r["feature"]].append(i)
    texts = list(dict.fromkeys(r[k] for r in pairs for k in ("positive", "negative")))
    vecs = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    cache = dict(zip(texts, vecs))

    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for feature in sorted(groups):
        for a in groups[feature]:
            for b in groups[feature]:
                if a == b:
                    continue
                for style, opp in (("positive", "negative"), ("negative", "positive")):
                    ref = cache[pairs[a][style]]
                    ref2 = cache[pairs[a][opp]]
                    pos_c = cache[pairs[b][style]]
                    for proto in ("stel", "stel_or_content"):
                        neg_c = cache[pairs[b if proto == "stel" else a][opp]]
                        for correct in (0, 1):
                            cands = [pos_c, neg_c] if correct == 0 else [neg_c, pos_c]
                            s0, s1 = float(np.dot(ref, cands[0])), float(np.dot(ref, cands[1]))
                            if proto == "stel":
                                s0 += float(np.dot(ref2, cands[1]))
                                s1 += float(np.dot(ref2, cands[0]))
                            hit = 0.5 if s0 == s1 else float((0 if s0 > s1 else 1) == correct)
                            grouped[(proto, feature)].append(hit)

    out = {}
    for proto in ("stel", "stel_or_content"):
        per_feature = {f: sum(v) / len(v) for (p, f), v in sorted(grouped.items()) if p == proto}
        all_hits = [x for (p, _), v in grouped.items() if p == proto for x in v]
        out[proto] = {
            "accuracy": sum(all_hits) / len(all_hits),
            "macro_accuracy": sum(per_feature.values()) / len(per_feature),
            "n": len(all_hits),
            "per_feature": per_feature,
        }
    return out


def eval_av(model: SentenceTransformer) -> dict:
    """Evaluates cosine ROC-AUC on all 12 swan07/authorship-verification public test CSVs (30,988 pairs)."""
    csv.field_size_limit(2**31 - 1)
    rows_by_file: dict[str, list[tuple[str, str, int]]] = {}
    all_texts: dict[str, None] = {}
    for name, path in av_paths():
        recs = []
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                lbl = 1 if r["same"] in ("1", "True") else 0
                recs.append((r["text1"], r["text2"], lbl))
                all_texts[r["text1"]] = None
                all_texts[r["text2"]] = None
        rows_by_file[name] = recs

    unique = list(all_texts)
    vecs = model.encode(unique, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    cache = dict(zip(unique, vecs))

    all_labels: list[int] = []
    all_scores: list[float] = []
    per_dataset = {}
    for name, recs in rows_by_file.items():
        labels = [lbl for _, _, lbl in recs]
        scores = [float(np.dot(cache[t1], cache[t2])) for t1, t2, _ in recs]
        per_dataset[name] = {"roc_auc": float(roc_auc_score(labels, scores)), "n": len(recs)}
        all_labels.extend(labels)
        all_scores.extend(scores)

    pan_keys = ("pan11_test.csv", "pan13_test.csv", "pan14_test.csv", "pan15_test.csv")
    return {
        "roc_auc": float(roc_auc_score(all_labels, all_scores)),
        "n": len(all_labels),
        "pan_11_15_mean_roc_auc": sum(per_dataset[k]["roc_auc"] for k in pan_keys) / len(pan_keys),
        "per_dataset": per_dataset,
    }


def main() -> None:
    model_ref, out = sys.argv[1:3]
    enc = load_encoder(model_ref)
    stel = eval_stel(enc)
    synth = eval_synthstel(enc)
    av = eval_av(enc)
    primary = {
        "stel_accuracy": stel["stel"]["accuracy"],
        "stel_or_content_accuracy": stel["stel_or_content"]["accuracy"],
        "synthstel_stel_accuracy": synth["stel"]["accuracy"],
        "synthstel_soc_accuracy": synth["stel_or_content"]["accuracy"],
        "av_public_roc_auc": av["roc_auc"],
    }
    metrics = {"stel_public": stel, "synthstel_derived": synth, "av_public": av}
    Path(out, "scores.json").write_text(json.dumps({"primary": primary, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
