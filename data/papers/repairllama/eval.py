"""Evaluates a CodeLlama-7B (+ optional LoRA adapter) model on Defects4J v2 and HumanEval-Java -> OUT/scores.json.

Uses the authors' IR4 prompt builder (src/repairllama/src/build_ior/{utils,generate_input_repr_data}.py), 10-beam
generation sharded across visible GPUs, and the pinned elle-elle-aime harness (docker-free rewrite to local JDK 17 for
extractor.jar / gumtree-spoon-ast-diff.jar and JDK 8 + Maven for HumanEval-Java). GitBug-Java is excluded (87 GB Zenodo
archive blocked + requires Docker). Semantic/manual "correct" labels are not computed.

primary = {defects4j_plausible, defects4j_exact_match, defects4j_ast_match, humanevaljava_plausible,
humanevaljava_exact_match, humanevaljava_ast_match}; compare each separately, higher is better.

Usage:
  eval.py MODEL OUT [ADAPTER]
  eval.py --make-samples BENCHMARK OUT [WORKERS]
  eval.py --generate-shard K/N MODEL ADAPTER|none PROMPTS.jsonl OUT.jsonl
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from difflib import unified_diff
from pathlib import Path
from uuid import uuid4

from src.repairllama.src.build_ior.generate_input_repr_data import pure_buggy_function_with_cloze_prompt
from src.repairllama.src.build_ior.utils import extract_buggy_start_end_line
from src.repairllama.src.build_ior.utils import remove_java_comments_improved
from src.repairllama.src.build_ior.utils import remove_space_lines

HERE = Path(__file__).resolve().parent
DATA = HERE / "external_eval_data"
BENCHMARKS = ("humanevaljava", "defects4j")
MASK = "<FILL_ME>"

_DOCKER_JAR = re.compile(r"^docker run .*?openjdk:11 (java -jar .*)$", re.S)
_DOCKER_MVN = re.compile(
    r'^docker run -u \S+ --rm --volume "([^"]+)" --workdir "[^"]+" maven:\S+ (timeout \d+ mvn .*)$', re.S
)
_ORIG_RUN = subprocess.run
_BASE_LOCKS: dict[str, threading.Lock] = {}
_GLOBAL_LOCK = threading.Lock()


def harness_paths() -> tuple[Path, Path, Path, Path, Path]:
    """Return (root, framework, jdk17, jdk8, m2) from RL_ROOT / RL_JDK17."""
    root = Path(os.environ.get("RL_ROOT", "/mnt/localssd/ddb/repairllama-harness"))
    jdk17 = Path(os.environ.get("RL_JDK17", str(root / "envs" / "jdk17")))
    return root, root / "src" / "framework", jdk17, root / "envs" / "jvm", root / "m2"


def rewrite_docker(cmd: str) -> str | None:
    """Rewrite upstream elle-elle-aime docker commands to local JDK 17 / JDK 8 + Maven."""
    _, framework, jdk17, jdk8, m2 = harness_paths()
    m = _DOCKER_JAR.match(cmd.strip())
    if m:
        jar_cmd = m.group(1).replace("java -jar", f"{jdk17}/bin/java -jar", 1)
        return f"cd {shlex.quote(str(framework))} && JAVA_HOME={jdk17} PATH={jdk17}/bin:$PATH {jar_cmd}"
    m = _DOCKER_MVN.match(cmd.strip())
    if m:
        path, rest = m.group(1).split(":")[0], m.group(2)
        flag = (
            f"mvn -o -Dmaven.repo.local={m2} " if os.environ.get("RL_MVN_OFFLINE") else f"mvn -Dmaven.repo.local={m2} "
        )
        return f"cd {shlex.quote(path)} && JAVA_HOME={jdk8} PATH={jdk8}/bin:$PATH {rest.replace('mvn ', flag, 1)}"
    return None


def _patched_run(*args, **kwargs):
    if args and isinstance(args[0], str) and "xargs -0 -n 1 -P 4 dos2unix" in args[0]:
        args = (
            args[0].replace("-type f", "-type f -not -path '*/.git/*'").replace(" dos2unix", " dos2unix -q")
            + " || true",
        ) + args[1:]
    if args and isinstance(args[0], str) and args[0].lstrip().startswith("docker run"):
        new = rewrite_docker(args[0])
        if new is None:
            raise RuntimeError(f"no local equivalent for docker command: {args[0][:200]}")
        args = (new,) + args[1:]
    return _ORIG_RUN(*args, **kwargs)


def load_benchmark(name: str):
    """Install docker-free elle-elle-aime shim and return an initialized benchmark object."""
    root, framework, _, jdk8, _ = harness_paths()
    os.environ["JAVA_HOME"] = str(jdk8)
    os.environ["PERL5LIB"] = f"{root}/perl5/lib/perl5" + (
        f":{os.environ['PERL5LIB']}" if os.environ.get("PERL5LIB") else ""
    )
    os.environ["PATH"] = f"{jdk8}/bin:{root}/perl5/bin:{os.environ.get('PATH', '')}"
    if "dotenv" not in sys.modules:
        mod = types.ModuleType("dotenv")
        mod.load_dotenv = lambda *a, **k: False
        sys.modules["dotenv"] = mod
    if str(framework) not in sys.path:
        sys.path.insert(0, str(framework))
    os.chdir(framework)
    subprocess.run = _patched_run
    if name == "defects4j":
        from elleelleaime.core.benchmarks.defects4j.defects4j import Defects4J as Bench
    elif name == "humanevaljava":
        from elleelleaime.core.benchmarks.humanevaljava.humanevaljava import HumanEvalJava as Bench
    else:
        raise ValueError(f"unsupported benchmark: {name}")
    bench = Bench()
    bench.initialize()
    return bench


def ir4_prompt(buggy: str, fixed: str) -> str | None:
    """Build the authors' IR4 cloze prompt from a buggy/fixed Java function pair."""
    nb = remove_space_lines(remove_java_comments_improved(buggy))
    nf = remove_space_lines(remove_java_comments_improved(fixed))
    if nb == nf:
        return None
    diff = "".join(unified_diff(nb.splitlines(True), nf.splitlines(True), n=1_000_000)).splitlines(True)
    start, end = extract_buggy_start_end_line(diff)
    if end < 0:
        return None
    return pure_buggy_function_with_cloze_prompt(diff, start, end, include_buggy_lines=True)


def splice_ir4(prompt: str, completion: str) -> str:
    """Replace the indented `<FILL_ME>` line in an IR4 prompt with the model's OR2 completion."""
    return re.sub(r"^[ \t]*" + re.escape(MASK) + r"\n", lambda _: completion, prompt, count=1, flags=re.M)


def make_samples(benchmark: str, out_path: str, workers: int) -> None:
    """Extract single-function bugs via elle-elle-aime's extractor.jar (JDK 17); fail if 0 extracted."""
    out = Path(out_path).resolve()
    bench = load_benchmark(benchmark)
    from elleelleaime.core.utils.java.java import extract_single_function
    from unidiff import PatchSet

    def one(bug):
        try:
            if len(PatchSet(bug.get_ground_truth())) != 1:
                return None
            pair = extract_single_function(bug)
        except Exception as e:
            logging.warning("%s failed: %s", bug.get_identifier(), e)
            return None
        if pair is None or not pair[0] or not pair[1]:
            return None
        return {"identifier": bug.get_identifier(), "buggy_code": pair[0], "fixed_code": pair[1]}

    bugs = sorted(bench.get_bugs())
    with ThreadPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(one, bugs) if r]
    if not rows:
        _, _, jdk17, _, _ = harness_paths()
        raise SystemExit(f"{benchmark}: extracted 0 single-function bugs of {len(bugs)} total (check JDK17 at {jdk17})")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: r["identifier"])))
    print(f"{benchmark}: {len(rows)} single-function bugs of {len(bugs)} total -> {out}", flush=True)


def generate_shard(shard: str, model_ref: str, adapter_ref: str, prompts_path: str, out_path: str) -> None:
    """Generate 10-beam OR2 completions for shard K/N of `prompts_path` on the current GPU."""
    import torch
    from transformers import AutoModelForCausalLM
    from transformers import AutoTokenizer

    k, n = map(int, shard.split("/"))
    rows = [json.loads(line) for line in Path(prompts_path).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("prompt")][k::n]
    done = (
        {json.loads(line)["identifier"] for line in Path(out_path).read_text().splitlines() if line.strip()}
        if Path(out_path).exists()
        else set()
    )
    todo = [r for r in rows if r["identifier"] not in done]
    print(f"shard {k}/{n}: {len(todo)} to do, {len(done)} done", flush=True)
    if not todo:
        return

    num_beams = int(os.environ.get("RL_NUM_BEAMS", "10"))
    max_new = int(os.environ.get("RL_MAX_NEW_TOKENS", "256"))
    tok = AutoTokenizer.from_pretrained(model_ref)
    tok.pad_token = tok.unk_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_ref, torch_dtype=torch.float16)
    if adapter_ref != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_ref, torch_dtype=torch.float16)
    model.to("cuda").eval()
    max_in = min(3840, getattr(model.config, "max_position_embeddings", 3840) - max_new)

    with open(out_path, "a") as out:
        for i, r in enumerate(todo):
            ids = tok(r["prompt"], return_tensors="pt").input_ids.to("cuda")
            if ids.shape[1] > max_in:
                rec = {"identifier": r["identifier"], "completions": None, "skipped": f"input {ids.shape[1]} tokens"}
            else:
                with torch.no_grad():
                    gen = model.generate(
                        input_ids=ids,
                        max_new_tokens=max_new,
                        num_beams=num_beams,
                        num_return_sequences=num_beams,
                        early_stopping=True,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                comps = tok.batch_decode(
                    gen[:, ids.shape[1] :], skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                rec = {"identifier": r["identifier"], "completions": [c.split("</s>")[0] for c in comps]}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            if i % 10 == 0:
                print(f"[{k}/{n}] {i + 1}/{len(todo)} {r['identifier']}", flush=True)


def _norm_lines(src: str, strip_comments) -> list[str]:
    cleaned = strip_comments(src)
    return [] if cleaned is None else [ln.strip() for ln in cleaned.splitlines() if ln.strip()]


def ast_match(fixed_code: str, candidate_code: str) -> bool:
    """Return True if GumTree-Spoon AST diff reports 'no AST change' (run via JDK 17)."""
    _, framework, jdk17, _, _ = harness_paths()
    with tempfile.TemporaryDirectory() as d:
        fa, fb = os.path.join(d, "Fixed.java"), os.path.join(d, "Cand.java")
        Path(fa).write_text(fixed_code)
        Path(fb).write_text(candidate_code)
        run = _ORIG_RUN(
            [f"{jdk17}/bin/java", "-jar", str(framework / "gumtree-spoon-ast-diff.jar"), fa, fb],
            capture_output=True,
            cwd=framework,
            timeout=300,
        )
    return "no AST change" in run.stdout.decode("utf-8", "replace")


def _prepare_checkout(bug, path: str) -> None:
    if os.environ.get("RL_FRESH_CHECKOUT") == "1" or bug.benchmark.get_identifier() != "defects4j":
        bug.checkout(path, fixed=False)
        return
    base = path.rsplit(os.sep, 1)[0] + "_base"
    with _GLOBAL_LOCK:
        lock = _BASE_LOCKS.setdefault(base, threading.Lock())
    with lock:
        if not os.path.exists(base + "/.ready"):
            shutil.rmtree(base, ignore_errors=True)
            bug.checkout(base, fixed=False)
            bug.compile(base)
            Path(base, ".ready").touch()
    shutil.copytree(base, path, symlinks=True, copy_function=shutil.copy2)


def evaluate_candidate(bug, buggy_code: str, fixed_code: str, candidate: str, workdir: str) -> dict:
    """Compile, test, and check exact/AST match for one candidate function."""
    from elleelleaime.core.utils.java.java import remove_java_comments
    from unidiff import PatchSet

    res = {"exact_match": False, "ast_match": False, "compile": False, "test": False}
    cand = _norm_lines(candidate, remove_java_comments)
    if cand and cand == _norm_lines(fixed_code, remove_java_comments):
        return {"exact_match": True, "ast_match": True, "compile": True, "test": True}
    if not cand or cand == _norm_lines(buggy_code, remove_java_comments):
        return res
    path = os.path.join(workdir, bug.get_identifier(), uuid4().hex)
    try:
        diff = PatchSet(bug.get_ground_truth())
        _prepare_checkout(bug, path)
        rel = diff[0].target_file if bug.is_ground_truth_inverted() else diff[0].source_file
        rel = rel[2:] if rel[:2] in ("a/", "b/") else rel
        fp = os.path.join(path, rel)
        text = Path(fp).read_text(encoding="ISO-8859-1")
        if buggy_code not in text:
            res["error"] = "buggy function not found in checkout"
            return res
        Path(fp).write_text(text.replace(buggy_code, candidate), encoding="ISO-8859-1", errors="replace")
        res["compile"] = bool(bug.compile(path).is_passing())
        if res["compile"]:
            res["test"] = bool(bug.test(path).is_passing())
            if res["test"]:
                res["ast_match"] = ast_match(text.replace(buggy_code, fixed_code), text.replace(buggy_code, candidate))
    except Exception as e:
        res["error"] = repr(e)[:300]
    finally:
        shutil.rmtree(path, ignore_errors=True)
    return res


def validate_candidates(
    benchmark: str, samples: list[dict], candidates: dict[str, list[str]], workers: int, cache_path: Path
) -> list[dict]:
    """Validate all unique candidate functions in parallel with a JSONL resume cache."""
    bench = load_benchmark(benchmark)
    bugs = {b.get_identifier(): b for b in bench.get_bugs()}
    cache: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                j = json.loads(line)
                cache[j["k"]] = j["r"]
    work = os.path.join(os.environ.get("TMPDIR", tempfile.gettempdir()), "rl_validate", benchmark, str(os.getpid()))
    os.makedirs(work, exist_ok=True)

    def key(ident: str, cand: str) -> str:
        return f"{ident}:{hashlib.sha256(cand.encode()).hexdigest()}"

    jobs = {
        key(s["identifier"], c): (s, c)
        for s in samples
        for c in (candidates.get(s["identifier"]) or [])
        if c is not None and key(s["identifier"], c) not in cache
    }
    logging.info("%s: validating %d unique candidates (%d cached)", benchmark, len(jobs), len(cache))
    with open(cache_path, "a") as cf, ThreadPoolExecutor(workers) as ex:
        futs = [
            ex.submit(
                lambda item: (
                    item[0],
                    evaluate_candidate(
                        bugs[item[1][0]["identifier"]],
                        item[1][0]["buggy_code"],
                        item[1][0]["fixed_code"],
                        item[1][1],
                        work,
                    ),
                ),
                it,
            )
            for it in jobs.items()
        ]
        for n, fut in enumerate(as_completed(futs), 1):
            k, r = fut.result()
            cache[k] = r
            cf.write(json.dumps({"k": k, "r": r}) + "\n")
            cf.flush()
            if n % 50 == 0:
                logging.info("%s: validated %d/%d", benchmark, n, len(jobs))
    shutil.rmtree(work, ignore_errors=True)
    return [
        {
            "identifier": s["identifier"],
            "evaluation": [cache[key(s["identifier"], c)] for c in (candidates.get(s["identifier"]) or [])],
        }
        for s in samples
    ]


def load_samples(benchmark: str, limit: int | None) -> list[dict]:
    """Load extracted single-function benchmark samples restricted to external_eval_data/<benchmark>.jsonl.gz."""
    root, *_ = harness_paths()
    path = root / f"samples_{benchmark}.jsonl"
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"{path} missing or empty: run setup_harness.sh first")
    with gzip.open(DATA / f"{benchmark}.jsonl.gz", "rt", encoding="utf-8") as f:
        allowed = {json.loads(line)["identifier"] for line in f if line.strip()}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["identifier"] in allowed]
    return rows[:limit]


def eval_benchmark(benchmark: str, model_ref: str, adapter_ref: str, out_dir: Path) -> dict:
    """Run IR4 generation (all visible GPUs) + compile/test/AST validation for one benchmark."""
    b_out = out_dir / benchmark
    b_out.mkdir(parents=True, exist_ok=True)
    limit = int(os.environ["RL_EVAL_LIMIT"]) if os.environ.get("RL_EVAL_LIMIT") else None
    workers = int(os.environ.get("RL_WORKERS", "16"))
    samples = load_samples(benchmark, limit)
    prompts = [{"identifier": s["identifier"], "prompt": ir4_prompt(s["buggy_code"], s["fixed_code"])} for s in samples]
    prompts_path = b_out / "prompts.jsonl"
    prompts_path.write_text("".join(json.dumps(r) + "\n" for r in prompts))

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if vis:
        gpus = [g.strip() for g in vis.split(",") if g.strip()]
    else:
        import torch

        gpus = [str(i) for i in range(max(1, torch.cuda.device_count()))]

    script = str(Path(__file__).resolve())
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                script,
                "--generate-shard",
                f"{k}/{len(gpus)}",
                model_ref,
                adapter_ref,
                str(prompts_path),
                str(b_out / f"completions.shard{k}.jsonl"),
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": g, "PYTHONPATH": str(HERE)},
        )
        for k, g in enumerate(gpus)
    ]
    if any(p.wait() for p in procs):
        raise SystemExit(f"{benchmark}: generation failed")

    pm = {r["identifier"]: r["prompt"] for r in prompts}
    cands: dict[str, list[str]] = {}
    with open(b_out / "completions.jsonl", "w") as out_f:
        for k in range(len(gpus)):
            shard_file = b_out / f"completions.shard{k}.jsonl"
            if not shard_file.exists():
                continue
            for line in shard_file.read_text().splitlines():
                if not line.strip():
                    continue
                out_f.write(line + "\n")
                j = json.loads(line)
                if j["completions"]:
                    cands[j["identifier"]] = [splice_ir4(pm[j["identifier"]], c) for c in j["completions"]]
    (b_out / "candidates.jsonl").write_text(
        "".join(json.dumps({"identifier": k, "candidates": v}) + "\n" for k, v in cands.items())
    )

    evals = validate_candidates(benchmark, samples, cands, workers, b_out / "validation_cache.jsonl")
    (b_out / "evaluation.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evals))
    by = {e["identifier"]: e["evaluation"] for e in evals}
    n = len(samples)
    plausible = sum(1 for s in samples if any(r["test"] for r in by.get(s["identifier"], [])))
    exact = sum(1 for s in samples if any(r["exact_match"] for r in by.get(s["identifier"], [])))
    ast = sum(1 for s in samples if any(r["ast_match"] for r in by.get(s["identifier"], [])))
    compilable = sum(1 for s in samples if any(r["compile"] for r in by.get(s["identifier"], [])))
    all_cands = [r for s in samples for r in by.get(s["identifier"], [])]
    m = {
        "n_bugs": n,
        "n_bugs_with_candidates": len(cands),
        "plausible": plausible,
        "exact_match": exact,
        "ast_match": ast,
        "compilable_bugs": compilable,
        "plausible_rate": plausible / n if n else 0.0,
        "exact_match_rate": exact / n if n else 0.0,
        "ast_match_rate": ast / n if n else 0.0,
        "n_candidates": len(all_cands),
        "n_candidates_compile": sum(r["compile"] for r in all_cands),
        "n_candidates_plausible": sum(r["test"] for r in all_cands),
        "n_candidate_errors": sum("error" in r for r in all_cands),
    }
    (b_out / "metrics.json").write_text(json.dumps(m, indent=2))
    return m


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if sys.argv[1] == "--make-samples":
        make_samples(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 8)
    elif sys.argv[1] == "--generate-shard":
        generate_shard(*sys.argv[2:7])
    else:
        model_arg, out_arg, *rest = sys.argv[1:]
        model_ref = str(Path(model_arg).resolve()) if Path(model_arg).exists() else model_arg
        adapter_ref = (
            (str(Path(rest[0]).resolve()) if Path(rest[0]).exists() else rest[0])
            if rest and rest[0] and rest[0] != "none"
            else "none"
        )
        out_dir = Path(out_arg).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        benches = tuple(os.environ.get("RL_EVAL_BENCHMARKS", ",".join(BENCHMARKS)).split(","))
        primary, metrics = {}, {}
        for b in benches:
            m = eval_benchmark(b, model_ref, adapter_ref, out_dir)
            metrics[b] = m
            primary[f"{b}_plausible"] = m["plausible"]
            primary[f"{b}_exact_match"] = m["exact_match"]
            primary[f"{b}_ast_match"] = m["ast_match"]
        (out_dir / "scores.json").write_text(json.dumps({"primary": primary, "metrics": metrics}, indent=2))
        print(json.dumps(primary), flush=True)
