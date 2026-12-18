"""Paired three-mode experiment runs, checkpoints, annotation records, and run archives.

A run directory has one layout wherever it is produced (notebook 05's local smoke run,
notebook 07 on Colab), so msai_qa.analysis reads either:

    run_config.json            settings, model identities, prompts
    data/questions.jsonl       the exact question set
    data/selected_passages.jsonl  the retrieval corpus
    results/drafts.jsonl       one generated draft per question and decoding
    results/predictions.jsonl  standard / NLI / LLM-judge decisions on those drafts
    results/checkpoints/       resumable per-draft results
    results/annotations.jsonl  optional per-draft human labels (else evaluation/datasets/labels.json)
"""

import json
import time
import zipfile
from pathlib import Path

from . import gates, generation, retrieval, utils

MODES = ("standard", "nli", "llm_judge")
# Gates and thresholds are tuned on development questions; test questions stay held out until frozen.
SPLITS = ("development", "test")


def read_records(payload, name="records.jsonl"):
    text = payload.decode("utf-8-sig") if isinstance(payload, bytes) else payload
    rows = json.loads(text) if name.lower().endswith(".json") else [
        json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected a JSON array or JSONL file of objects")
    return rows


def validate_questions(questions):
    if not questions or len({q["question_id"] for q in questions}) != len(questions):
        raise ValueError("Provide a nonempty question set with unique question_id values")
    for question in questions:
        if (not isinstance(question.get("question_id"), str)
                or not isinstance(question.get("question"), str)
                or not question["question"].strip() or question.get("split") not in SPLITS):
            raise ValueError("Every question needs a string ID, question text, and a split: "
                             + " or ".join(SPLITS))


def validate_passages(passages):
    if not passages or len({p["passage_id"] for p in passages}) != len(passages):
        raise ValueError("Provide passages with unique passage_id values")
    for passage in passages:
        for field in ("passage_id", "source_id", "source_url", "context"):
            if not isinstance(passage.get(field), str) or not passage[field].strip():
                raise ValueError(f"Each passage needs a nonempty {field}; use the corpus passages.jsonl")


def checkpoint_path(results_dir, question, config, decoding):
    """Where run_comparison keeps one draft: keyed by the question, the settings, and the decoding."""
    identity = {"question": question, "config": config}
    if "decodings" in config:
        identity["decoding"] = decoding
    return Path(results_dir) / "checkpoints" / (utils.digest(identity) + ".json")


def add_timing(predictions, decoding_name, retrieval_seconds, generation_seconds):
    """Label a draft's predictions with its decoding and add the shared retrieval and generation time."""
    for prediction in predictions:
        prediction.update(decoding=decoding_name, retrieval_seconds=retrieval_seconds,
                          generation_seconds=generation_seconds,
                          total_seconds=retrieval_seconds + generation_seconds + prediction["gate_seconds"])
    return predictions


def run_comparison(questions, passages, vectors, embedder, qwen, nli, answer_prompt,
                   judge_prompt, config, results_dir, bm25=None, reranker=None, judge=None):
    """Retrieve once per question, then draft it once per decoding; both gates check each draft.

    `config["decodings"]` lists the decodings (e.g. greedy and sampled at three seeds, see
    generation.DECODINGS); without it, one sampled draft at seed 42 as before decodings were
    configurable, with the same checkpoint keys. Every draft of a question uses the same
    evidence, and its three modes (standard, NLI, LLM judge) consume that exact draft.
    `config["retrieval"]` (retrieval.retrieval_identity) names the retrieval method, dense when
    absent; BM25 and rerank methods need `bm25` and `reranker`. `qwen` drafts the answers (any
    session with its interface, such as generation.GeminiSession); `judge`, when given, is the
    LLM judge instead of the drafting model.
    """
    validate_questions(questions)
    decodings = config.get("decodings") or [generation.LEGACY_DECODING]
    names = [generation.decoding_name(d) for d in decodings]
    if len(set(names)) != len(names):
        raise ValueError(f"Decodings must differ: {names}")
    results_dir = Path(results_dir)
    drafts, predictions = [], []
    for number, question in enumerate(questions, 1):
        retrieved = retrieval_seconds = None
        for decoding, name in zip(decodings, names):
            checkpoint = checkpoint_path(results_dir, question, config, decoding)
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                draft, compared = saved["draft"], saved["predictions"]
                if (draft["config"] != config or draft["question"] != question["question"]
                        or generation.draft_decoding(draft) != decoding):
                    raise ValueError("Checkpoint does not match the current experiment")
            else:
                if retrieved is None:
                    start = time.perf_counter()
                    settings = config.get("retrieval") or {}
                    retrieved = retrieval.retrieve(question["question"], passages, vectors, embedder,
                                                   k=config["top_k"], method=settings.get("method", "dense"),
                                                   bm25=bm25, reranker=reranker,
                                                   candidates=settings.get("candidates", retrieval.CANDIDATES))
                    retrieval_seconds = time.perf_counter() - start
                start = time.perf_counter()
                try:
                    draft = generation.make_draft(question, retrieved, qwen, answer_prompt, config, decoding)
                except RuntimeError as exc:
                    # Keep inference failures in the paired comparison denominator.
                    draft = {"question_id": question["question_id"], "question": question["question"],
                             "split": question["split"], "config": config, "decoding": decoding,
                             "retrieved": retrieved, "evidence": [],
                             "answer": {"abstain": True, "claims": []},
                             "generation": None, "generation_error": str(exc)}
                    draft["draft_id"] = utils.digest(draft)
                draft["retrieval_seconds"] = retrieval_seconds
                draft["generation_seconds"] = time.perf_counter() - start
                compared = gates.compare_gates(draft, nli, judge or qwen, judge_prompt,
                                               config["entailment"], config["contradiction"])
                add_timing(compared, name, retrieval_seconds, draft["generation_seconds"])
                utils.write_json(checkpoint, {"draft": draft, "predictions": compared})
            if ({p["mode"] for p in compared} != set(MODES) or len(compared) != 3
                    or any(p["draft_id"] != draft["draft_id"] for p in compared)):
                raise ValueError("Checkpoint does not contain three paired modes for the same draft")
            drafts.append(draft)
            predictions.extend(compared)
            # Incremental exports make completed drafts available after an interrupted run.
            utils.write_jsonl(results_dir / "drafts.jsonl", drafts)
            utils.write_jsonl(results_dir / "predictions.jsonl", predictions)
            print(f"{number}/{len(questions)}: {question['question_id']} ({name})")
    return drafts, predictions


def annotation_template(drafts):
    return [{"draft_id": d["draft_id"], "question_id": d["question_id"],
             "decoding": generation.decoding_name(generation.draft_decoding(d)),
             "question": d["question"], "split": d["split"], "reviewed": False,
             "reviewer": "", "expected_behavior": None, "draft_correct": None,
             "evidence_sufficient": None, "gold_passage_ids": [],
             "claims": [{"claim_id": c["claim_id"], "text": c["text"],
                         "citations": c["citations"], "label": None, "notes": ""}
                        for c in d["answer"]["claims"]], "notes": ""} for d in drafts]


def create_archive(run_dir):
    """Archive this run's artifacts, excluding model caches, weights, and symlinks."""
    run_dir = Path(run_dir).resolve()
    paths = []
    for path in sorted(run_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError("Run artifacts must not contain symlinks")
        if path.is_file():
            relative = path.relative_to(run_dir)
            if (any(part in {"__pycache__", ".ipynb_checkpoints", "model_cache", ".cache"} for part in relative.parts)
                    or path.suffix.lower() in {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".pyc"}):
                continue
            paths.append(path)
    manifest = [{"path": p.relative_to(run_dir).as_posix(), "bytes": p.stat().st_size,
                 "sha256": utils.file_sha256(p)} for p in paths if p.name != "artifact_manifest.json"]
    manifest_path = run_dir / "artifact_manifest.json"
    utils.write_json(manifest_path, manifest)
    if manifest_path not in paths:
        paths.append(manifest_path)
    target = run_dir.parent / (run_dir.name + ".zip")
    if target.exists():
        target = run_dir.parent / (run_dir.name + "-export-" + str(time.time_ns()) + ".zip")
    temporary = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, arcname=run_dir.name + "/" + path.relative_to(run_dir).as_posix())
    temporary.replace(target)
    return target
