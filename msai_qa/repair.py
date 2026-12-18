"""Redo the model calls of a saved run that failed to execute, from the run's stored inputs.

A call fails to execute when its request raises, for example on a rate limit or a daily quota.
The run records such a draft as an empty refusal with no generation, and such a judge check as a
verdict with status "error" and error_type "inference_error". Only these are redone. An answer
or verdict the model did return, even one that could not be parsed, is the model's output and is
kept.

- A failed draft is drafted again from its question, the passages it retrieved (stored on the
  failed draft), and the run's answer prompt, settings and decoding (run_config.json), then
  checked by NLI and the judge as the run would have.
- A failed judge check on a draft that exists redoes only the verdicts that failed. The draft,
  its NLI check and its other verdicts are kept.

Each repaired draft replaces its checkpoint under the same key, drafts.jsonl and
predictions.jsonl are rewritten in run order, and results/repairs.json records what was redone.
The first call that fails again (the quota may not have reset) stops the repair before anything
of its draft is saved; run it again later to continue. Afterwards, the run's analysis
(results/analysis/) is refreshed with the current label dataset.

Run from the repository root:

    python -m msai_qa.repair RUN_DIR --dry-run   # list what would be redone
    python -m msai_qa.repair RUN_DIR [--archive]
"""

import argparse
import json
import time
from pathlib import Path

from . import analysis, experiment, gates, generation, labels, utils

NO_EVIDENCE = "no_evidence_fits"


def failed_draft(draft):
    """A draft whose request raised: run_comparison stores it without a generation, while
    make_draft keeps the completion of an answer it could not parse."""
    return draft.get("generation") is None and draft.get("generation_error") not in (None, NO_EVIDENCE)


def failed_verdicts(verdicts):
    return [v for v in verdicts if v["status"] != "ok" and v.get("error_type") == "inference_error"]


def plan(drafts, predictions):
    """(kind, draft) to redo, in run order: "draft" for a failed draft, "judge" for a failed judge check."""
    judge_failed = {p["draft_id"] for p in predictions
                    if p["mode"] == "llm_judge" and failed_verdicts(p["details"])}
    return [("draft", d) if failed_draft(d) else ("judge", d)
            for d in drafts if failed_draft(d) or d["draft_id"] in judge_failed]


def load(run_dir):
    run_dir = Path(run_dir)
    results = run_dir / "results"
    return {"run_dir": run_dir, "config": utils.read_json(run_dir / "run_config.json")["config"],
            "questions": {q["question_id"]: q for q in utils.read_jsonl(run_dir / "data/questions.jsonl")},
            "drafts": utils.read_jsonl(results / "drafts.jsonl"),
            "predictions": utils.read_jsonl(results / "predictions.jsonl")}


def checkpoint_of(run, draft):
    """The draft's checkpoint, checked to hold that draft (the key depends on the exact settings)."""
    path = experiment.checkpoint_path(run["run_dir"] / "results", run["questions"][draft["question_id"]],
                                      run["config"], generation.draft_decoding(draft))
    if not path.is_file() or utils.read_json(path)["draft"]["draft_id"] != draft["draft_id"]:
        raise ValueError(f"No checkpoint holds draft {draft['draft_id']} of {draft['question_id']}; "
                         "were the run's settings or questions changed?")
    return path


def check_sessions(config, session, scorer):
    """Refuse models other than the run's: the repaired drafts must come from the same setup."""
    expected = config["model"]["model"]
    if session.identity["model"] != expected:
        raise ValueError(f"The run drafted with {expected}, not {session.identity['model']}")
    if config.get("judge_model"):
        raise ValueError("This run used a separate judge model; repair supports a judge that is the drafting model")
    if scorer is not None and scorer.identity["revision"] != config["nli"]["revision"]:
        raise ValueError(f"NLI revision {scorer.identity['revision']} differs from the run's "
                         f"{config['nli']['revision']}")


def redraft(run, draft, session, scorer):
    """A new draft and its three predictions, from the failed draft's stored inputs."""
    config = run["config"]
    start = time.perf_counter()
    new = generation.make_draft(run["questions"][draft["question_id"]], draft["retrieved"], session,
                                config["answer_prompt"], config, generation.draft_decoding(draft))
    new["retrieval_seconds"] = draft.get("retrieval_seconds")
    new["generation_seconds"] = time.perf_counter() - start
    compared = gates.compare_gates(new, scorer, session, config["judge_prompt"],
                                   config["entailment"], config["contradiction"])
    judge = next(p for p in compared if p["mode"] == "llm_judge")
    if failed_verdicts(judge["details"]):
        raise RuntimeError(f"Judge request failed again: {failed_verdicts(judge['details'])[0]['error']}")
    experiment.add_timing(compared, generation.decoding_name(new["decoding"]),
                          new["retrieval_seconds"] or 0.0, new["generation_seconds"])
    return new, compared


def rejudge(run, draft, predictions, session):
    """The draft's predictions with its failed judge verdicts redone; every other verdict, and the
    standard and NLI predictions, are kept. gate_seconds becomes the time of the redone calls."""
    old = next(p for p in predictions if p["mode"] == "llm_judge")
    failed = {v["claim_id"] for v in failed_verdicts(old["details"])}
    claims = [c for c in draft["answer"]["claims"] if c["claim_id"] in failed]
    start = time.perf_counter()
    redone = gates.judge_claims({**draft, "answer": {**draft["answer"], "claims": claims}}, session,
                                run["config"]["judge_prompt"])
    seconds = time.perf_counter() - start
    if failed_verdicts(redone):
        raise RuntimeError(f"Judge request failed again: {failed_verdicts(redone)[0]['error']}")
    by_claim = {v["claim_id"]: v for v in redone}
    verdicts = [by_claim.get(v["claim_id"], v) for v in old["details"]]
    status = "error" if any(v["status"] != "ok" for v in verdicts) else "ok"
    judge = gates.gate_prediction(draft, "llm_judge", gates.judge_accept(verdicts), seconds, verdicts, status)
    experiment.add_timing([judge], old["decoding"], old["retrieval_seconds"] or 0.0, old["generation_seconds"])
    return [judge if p["mode"] == "llm_judge" else p for p in predictions]


def save(run, old, draft, compared, checkpoint, record):
    """Replace one draft and its predictions everywhere the run stores them, and log the repair."""
    results = run["run_dir"] / "results"
    utils.write_json(checkpoint, {"draft": draft, "predictions": compared})
    run["drafts"] = [draft if d["draft_id"] == old["draft_id"] else d for d in run["drafts"]]
    # A draft's three predictions are stored together; the new ones go where the old ones were.
    position = next(i for i, p in enumerate(run["predictions"]) if p["draft_id"] == old["draft_id"])
    kept = [p for p in run["predictions"] if p["draft_id"] != old["draft_id"]]
    run["predictions"] = kept[:position] + compared + kept[position:]
    utils.write_jsonl(results / "drafts.jsonl", run["drafts"])
    utils.write_jsonl(results / "predictions.jsonl", run["predictions"])
    log_path = results / "repairs.json"
    log = utils.read_json(log_path) if log_path.is_file() else {"repairs": []}
    log["repairs"].append(record)
    utils.write_json(log_path, log)


def repair(run_dir, session, scorer=None, log=print):
    """Redo every failed call of the run; returns the repair records written."""
    run = load(run_dir)
    todo = plan(run["drafts"], run["predictions"])
    check_sessions(run["config"], session, scorer if any(k == "draft" for k, _ in todo) else None)
    records = []
    for kind, draft in todo:
        checkpoint = checkpoint_of(run, draft)
        predictions = [p for p in run["predictions"] if p["draft_id"] == draft["draft_id"]]
        name = generation.decoding_name(generation.draft_decoding(draft))
        if kind == "draft":
            error = draft["generation_error"]
            new, compared = redraft(run, draft, session, scorer)
        else:
            error = failed_verdicts(next(p for p in predictions if p["mode"] == "llm_judge")["details"])[0]["error"]
            new, compared = draft, rejudge(run, draft, predictions, session)
        record = {"kind": kind, "question_id": draft["question_id"], "decoding": name,
                  "failed_draft_id": draft["draft_id"], "draft_id": new["draft_id"], "error": error,
                  "checkpoint": checkpoint.relative_to(run["run_dir"]).as_posix(),
                  "repaired_at": utils.now(), "model": session.identity,
                  "nli": scorer.identity if kind == "draft" else None,
                  "accepted": {p["mode"]: p["accepted"] for p in compared}}
        save(run, draft, new, compared, checkpoint, record)
        records.append(record)
        log(f"Repaired {kind} of {draft['question_id']} ({name}): "
            + ", ".join(f"{m} {'accepts' if a else 'refuses'}" for m, a in record["accepted"].items()))
    return records


def refresh_analysis(run_dir, labels_path=labels.DEFAULT_PATH):
    """Recompute results/analysis/ with the label dataset, as notebook 07's metrics cell does."""
    from transformers import AutoTokenizer
    from . import retrieval, run_checks
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run_dir = Path(run_dir)
    store = labels.load(labels_path)
    (run_dir / "results/labels.json").write_text(labels.dumps(store), encoding="utf-8")
    run = analysis.load_run(run_dir, labels_path=labels_path)
    result = analysis.analyze(run["drafts"], run["predictions"], run["annotations"], passages=run["passages"])
    tokenizer = AutoTokenizer.from_pretrained(retrieval.EMBED_MODEL, use_fast=True)
    for figure in analysis.save_analysis(result, run["passages"], tokenizer, run_dir / "results/analysis"):
        plt.close(figure)
    checks = run_checks.run_checks(run["drafts"], run["predictions"])
    run_checks.save_checks(checks, run_dir / "results/analysis")
    print(labels.coverage_text(labels.coverage(store, run["drafts"])))
    print("Run checks:", run_checks.overall_status(checks["checks"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="List the failed calls and stop")
    parser.add_argument("--requests-per-minute", type=float, default=10,
                        help="Spacing of Gemini requests, as in notebook 07 (default: %(default)s)")
    parser.add_argument("--labels", type=Path, default=labels.DEFAULT_PATH)
    parser.add_argument("--archive", action="store_true", help="Write a ZIP of the repaired run next to it")
    args = parser.parse_args(argv)
    run = load(args.run_dir)
    todo = plan(run["drafts"], run["predictions"])
    for kind, draft in todo:
        print(f"{kind}: {draft['question_id']} ({generation.decoding_name(generation.draft_decoding(draft))})")
    if not todo:
        print("No failed calls.")
    if args.dry_run or not todo:
        return
    model = run["config"]["model"]["model"]
    session = generation.load_llm(model, requests_per_minute=args.requests_per_minute)
    scorer = gates.load_nli() if any(kind == "draft" for kind, _ in todo) else None
    try:
        repair(args.run_dir, session, scorer)
    finally:
        refresh_analysis(args.run_dir, args.labels)
    if args.archive:
        print("Archive:", experiment.create_archive(args.run_dir))


if __name__ == "__main__":
    main()
