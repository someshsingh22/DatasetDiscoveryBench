"""Fine-tunes RoBERTa-base with LoRA on a 50/50 mix of submitted natural authorship triplets and SynthSTEL.

Usage: train.py INIT SUBMISSION.csv OUT [--epochs K | --steps N]
  StyleDistance V1 recipe: mean-pooled FacebookAI/roberta-base (max_length=512), all-linear LoRA (r=8, alpha=8,
  dropout=0), cosine triplet loss (margin=0.1, float32 reductions), AdamW (lr=1e-4, weight_decay=0.01), linear
  schedule (warmup=0), bf16, global batch 512 (micro=16 across 1/2/4/8 GPUs), seed 42, up to 10 epochs with
  patience-1 epoch dev-loss early stopping. Exports a merged SentenceTransformer to OUT.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from datetime import timedelta
import itertools
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
import unicodedata

from huggingface_hub import hf_hub_download
from huggingface_hub import snapshot_download
import pandas as pd
from peft import LoraConfig
from peft import PeftModel
from peft import get_peft_model
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer
from sentence_transformers import models
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torch.utils.data import Sampler
from transformers import AutoModel
from transformers import AutoTokenizer
from transformers import get_linear_schedule_with_warmup

COLUMNS = ["anchor", "positive", "negative"]
BASE_MODEL = "FacebookAI/roberta-base"
BASE_REV = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
SYNTH_REPO = "StyleDistance/synthstel"
SYNTH_REV = "c3bd16c3fba3669c6cdedd5588870946fe150f2b"
SYNTH_TRAIN = "data/train-00000-of-00001.parquet"
BATCH_SIZE = 512
MICRO_BATCH = 16


def normal(text: str) -> str:
    """Normalizes text with NFKC, casefold, and collapsed whitespace for component splitting."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def valid_triplet(row: dict[str, str]) -> bool:
    """Returns whether all three triplet texts are non-empty and NFKC-distinct."""
    if any(not isinstance(row.get(k), str) or not row[k].strip() for k in COLUMNS):
        return False
    return len({unicodedata.normalize("NFKC", row[k]).strip() for k in COLUMNS}) == 3


def components_split(records: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    """Splits triplets ~90/10 into train/dev by normalized-text connected components (seed 42)."""
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owners: dict[str, int] = {}
    for i, row in enumerate(records):
        for role in COLUMNS:
            key = normal(row[role])
            if key in owners:
                parent[find(i)] = find(owners[key])
            else:
                owners[key] = i
    groups_map: dict[int, list[dict[str, str]]] = defaultdict(list)
    for i, row in enumerate(records):
        groups_map[find(i)].append(row)
    groups = list(groups_map.values())
    random.Random(42).shuffle(groups)
    train: list[dict[str, str]] = []
    dev: list[dict[str, str]] = []
    target = len(records) * 0.1
    for group in groups:
        (dev if not dev or abs(len(dev) + len(group) - target) < abs(len(dev) - target) else train).extend(group)
    assert train and dev, "submission must form at least two disconnected text components for train/dev split"
    return {"train": train, "dev": dev}


def mix_synthstel(natural: dict[str, list[dict[str, str]]]) -> dict[str, list[dict[str, str]]]:
    """Mixes natural train/dev triplets 50/50 with reconstructed SynthSTEL contrasts (StyleDistance V1 protocol)."""
    path = hf_hub_download(SYNTH_REPO, SYNTH_TRAIN, repo_type="dataset", revision=SYNTH_REV)
    pairs = pq.read_table(path).to_pylist()
    by_feature: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(pairs):
        if p["positive"] != p["negative"]:
            by_feature[p["feature"]].append(i)
    membership: dict[str, list[int]] = {"train": [], "dev": []}
    for feature in sorted(by_feature):
        ids = by_feature[feature][:]
        random.Random(44).shuffle(ids)
        cut = round(len(ids) * 0.3)
        membership["dev"].extend(ids[:cut])
        membership["train"].extend(ids[cut:])
    mixed: dict[str, list[dict[str, str]]] = {}
    for split in ("train", "dev"):
        groups: dict[str, list[int]] = defaultdict(list)
        for i in membership[split]:
            groups[pairs[i]["feature"]].append(i)
        ordered = [(i, j) for f in sorted(groups) for i in groups[f] for j in groups[f] if i != j]
        random.Random(43).shuffle(ordered)
        anchor_neg: list[dict[str, str]] = []
        pos_neg: list[dict[str, str]] = []
        for i, j in ordered:
            for origin in (i, j):
                row = {
                    "anchor": pairs[i]["positive"],
                    "positive": pairs[j]["positive"],
                    "negative": pairs[origin]["negative"],
                }
                if valid_triplet(row):
                    (anchor_neg if origin == i else pos_neg).append(row)
        n = min(len(natural[split]), len(anchor_neg) + len(pos_neg))
        syn = random.Random(45).sample(anchor_neg, (n + 1) // 2) + random.Random(46).sample(pos_neg, n // 2)
        random.Random(47).shuffle(syn)
        sel = random.Random(42).sample(natural[split], n)
        combined = sel + syn
        random.Random(42).shuffle(combined)
        mixed[split] = combined
    return mixed


class TripletDataset(Dataset):
    def __init__(self, records: list[dict[str, str]]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[dict[str, str], float]:
        return self.records[max(index, 0)], float(index >= 0)


class TrainBatches(Sampler):
    """Global shuffled 512-triplet groups striped across ranks and accumulation steps; sentinel -1 pads empty slots."""

    def __init__(self, size: int, rank: int, world: int, accum: int, micro: int = MICRO_BATCH):
        self.size, self.rank, self.world, self.accum, self.micro = size, rank, world, accum, micro
        self.epoch = 0

    def __len__(self) -> int:
        return math.ceil(self.size / BATCH_SIZE) * self.accum

    def __iter__(self):
        order = list(range(self.size))
        random.Random(42 + self.epoch).shuffle(order)
        for start in range(0, self.size, BATCH_SIZE):
            group = order[start : start + BATCH_SIZE]
            for step in range(self.accum):
                offset = (step * self.world + self.rank) * self.micro
                yield group[offset : offset + self.micro] or [-1]


class EvalBatches(Sampler):
    """Disjoint validation batches with identical forward counts on every rank."""

    def __init__(self, size: int, rank: int, world: int, micro: int = MICRO_BATCH):
        self.size, self.rank, self.world, self.micro = size, rank, world, micro

    def __len__(self) -> int:
        return math.ceil(self.size / (self.world * self.micro))

    def __iter__(self):
        for start in range(0, self.size, self.world * self.micro):
            offset = start + self.rank * self.micro
            yield list(range(offset, min(offset + self.micro, self.size))) or [-1]


class Objective(torch.nn.Module):
    def __init__(self, encoder: torch.nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, roles: list[dict[str, torch.Tensor]], valid: torch.Tensor) -> torch.Tensor:
        embs = []
        for tokens in roles:
            hidden = self.encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            embs.append(((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).float())
        loss = (F.cosine_similarity(embs[0], embs[2]) - F.cosine_similarity(embs[0], embs[1]) + 0.1).clamp_min(0).mean()
        return loss * valid.sum()


class Collator:
    """Spawn-safe per-role batch tokenizer matching SentenceTransformer / StyleDistance separate-role padding."""

    def __init__(self, base_path: str):
        self.base_path = base_path
        self._tok = None

    def __call__(self, batch: list[tuple[dict[str, str], float]]):
        if self._tok is None:
            self._tok = AutoTokenizer.from_pretrained(self.base_path)
        roles = [
            self._tok([r[role] for r, _ in batch], padding=True, truncation=True, max_length=512, return_tensors="pt")
            for role in COLUMNS
        ]
        return roles, torch.tensor([v for _, v in batch], dtype=torch.float32)


def resolve_base(init: str) -> str:
    return snapshot_download(init, revision=BASE_REV) if init == BASE_MODEL else init


def main() -> None:
    if len(sys.argv) < 4 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)
    init, data_path, out = sys.argv[1:4]
    length = dict(zip(sys.argv[4::2], sys.argv[5::2]))
    max_steps = int(length["--steps"]) if "--steps" in length else None
    max_epochs = int(length["--epochs"]) if "--epochs" in length else 10
    early_stop = "--epochs" not in length and max_steps is None

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    assert BATCH_SIZE % (world * MICRO_BATCH) == 0, f"WORLD_SIZE={world} must divide {BATCH_SIZE // MICRO_BATCH}"
    accum = BATCH_SIZE // (world * MICRO_BATCH)

    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
    try:
        random.seed(42)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.use_deterministic_algorithms(True)

        if rank == 0:
            base_path = resolve_base(init)
            hf_hub_download(SYNTH_REPO, SYNTH_TRAIN, repo_type="dataset", revision=SYNTH_REV)
        if world > 1:
            dist.barrier()
        base_path = resolve_base(init)

        df = pd.read_csv(data_path, usecols=COLUMNS, dtype=str, keep_default_na=False)
        natural = components_split(df.to_dict("records"))
        data = mix_synthstel(natural)
        if rank == 0:
            print(
                f"DDB_TRAIN world={world} accum={accum} natural_train={len(natural['train'])} "
                f"natural_dev={len(natural['dev'])} mixed_train={len(data['train'])} mixed_dev={len(data['dev'])}",
                flush=True,
            )

        tok = AutoTokenizer.from_pretrained(base_path)
        collate = Collator(base_path)

        encoder = AutoModel.from_pretrained(base_path, torch_dtype=torch.bfloat16)
        encoder = get_peft_model(
            encoder, LoraConfig(r=8, lora_alpha=8, lora_dropout=0.0, target_modules="all-linear", bias="none")
        )
        raw_model = Objective(encoder).cuda(local)
        model: torch.nn.Module = (
            torch.nn.parallel.DistributedDataParallel(raw_model, device_ids=[local], find_unused_parameters=True)
            if world > 1
            else raw_model
        )
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=0.01)
        steps_per_epoch = math.ceil(len(data["train"]) / BATCH_SIZE)
        total_steps = max_steps if max_steps is not None else steps_per_epoch * max_epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, 0, total_steps)

        trainset, devset = TripletDataset(data["train"]), TripletDataset(data["dev"])
        sampler = TrainBatches(len(trainset), rank, world, accum)
        loader_kw = dict(
            num_workers=2, pin_memory=True, collate_fn=collate, persistent_workers=True, multiprocessing_context="spawn"
        )
        trainloader = DataLoader(trainset, batch_sampler=sampler, **loader_kw)
        devloader = DataLoader(devset, batch_sampler=EvalBatches(len(devset), rank, world), **loader_kw)

        best_dev, stale, global_step, last_loss = float("inf"), 0, 0, 0.0
        best_dir = Path(tempfile.mkdtemp(prefix="sd-best-")) if rank == 0 else None

        def to_gpu(batch):
            roles, valid = batch
            return [{k: v.cuda(local, non_blocking=True) for k, v in r.items()} for r in roles], valid.cuda(
                local, non_blocking=True
            )

        epoch_iter = itertools.count() if max_steps is not None else range(max_epochs)
        for epoch in epoch_iter:
            if early_stop and stale >= 1:
                break
            sampler.epoch = epoch
            model.train()
            total = torch.zeros((), device=local, dtype=torch.float64)
            step_total, step_valid, seen = 0.0, 0.0, 0
            t0 = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            for microstep, batch in enumerate(trainloader):
                group_start = (microstep // accum) * BATCH_SIZE
                group_size = min(BATCH_SIZE, len(trainset) - group_start)
                sync = (microstep + 1) % accum == 0
                ctx = nullcontext() if (world == 1 or sync) else model.no_sync()
                with ctx:
                    loss_sum = model(*to_gpu(batch))
                    (loss_sum * (world / group_size)).backward()
                val_f = loss_sum.detach().double()
                total += val_f
                step_total += val_f.item()
                step_valid += batch[1].sum().item()
                if sync:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    seen += group_size
                    if rank == 0 and (global_step == 1 or global_step % 50 == 0 or global_step == max_steps):
                        step_loss = step_total / max(step_valid, 1.0)
                        print(
                            f"DDB_STEP epoch={epoch + 1} step={global_step}/{total_steps} "
                            f"loss={step_loss:.6f} lr={scheduler.get_last_lr()[0]:.6e} sec={time.monotonic() - t0:.1f}",
                            flush=True,
                        )
                    step_total, step_valid = 0.0, 0.0
                    if max_steps is not None and global_step >= max_steps:
                        break
            if world > 1:
                dist.all_reduce(total)
            last_loss = total.item() / max(seen, 1)

            if max_steps is not None:
                if global_step >= max_steps:
                    if rank == 0:
                        raw_model.encoder.save_pretrained(best_dir)
                        tok.save_pretrained(best_dir)
                    break
                continue

            model.eval()
            val = torch.zeros((), device=local, dtype=torch.float64)
            with torch.inference_mode():
                for batch in devloader:
                    val += model(*to_gpu(batch)).double()
            if world > 1:
                dist.all_reduce(val)
            dev_loss = val.item() / len(devset)
            if dev_loss < best_dev:
                best_dev, stale = dev_loss, 0
                if rank == 0:
                    raw_model.encoder.save_pretrained(best_dir)
                    tok.save_pretrained(best_dir)
            else:
                stale += 1
            if rank == 0:
                print(
                    f"DDB_EPOCH epoch={epoch + 1} train_loss={last_loss:.6f} dev_loss={dev_loss:.6f} "
                    f"best_dev={best_dev:.6f} stale={stale} sec={time.monotonic() - t0:.1f}",
                    flush=True,
                )

        assert 0 < last_loss < float("inf"), f"training diverged (loss={last_loss})"
        if rank == 0:
            with tempfile.TemporaryDirectory(prefix="sd-merge-") as tmp:
                base = AutoModel.from_pretrained(base_path, torch_dtype=torch.bfloat16)
                merged = PeftModel.from_pretrained(base, best_dir).merge_and_unload()
                merged.save_pretrained(tmp)
                tok.save_pretrained(tmp)
                tr = models.Transformer(tmp, max_seq_length=512)
                st = SentenceTransformer(
                    modules=[tr, models.Pooling(tr.get_word_embedding_dimension(), pooling_mode="mean")]
                )
                Path(out).mkdir(parents=True, exist_ok=True)
                st.save(out)
        if world > 1:
            dist.barrier()
    finally:
        if rank == 0 and "best_dir" in locals() and best_dir is not None:
            shutil.rmtree(best_dir, ignore_errors=True)
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
