"""Judge check: run the LLM judge on hand-labeled claims and compare its labels.

    python -m msai_qa.judge_check [--model Qwen3-8B] [--seeds 42 7 1234] [--output check.json]

Each case in evaluation/datasets/judge_cases.jsonl is one claim, the question it answers, the
passages it cites (copied in, so rebuilding the corpus does not change the cases), and the
expected label. Every case is judged once per seed. Labels are only as good as their author's
reading; each case's note explains the borderline ones. The set is small and built from a few
passages, so it shows judge failure modes rather than measuring overall accuracy.
"""

import argparse
import json
import sys
from pathlib import Path

from . import gates, utils

LABELS = ("supported", "contradicted", "insufficient")
SEEDS = (42, 7, 1234)
CASE_FIELDS = {"case_id", "question", "claim", "citations", "expected", "note", "evidence"}
DEFAULT_CASES = Path(__file__).resolve().parents[1] / "evaluation/datasets/judge_cases.jsonl"


def parse_cases(text):
    cases = [json.loads(line) for line in text.splitlines() if line.strip()]
    ids = [case.get("case_id") for case in cases]
    if not cases or len(set(ids)) != len(ids):
        raise ValueError("Judge cases need at least one case and unique case IDs")
    for case in cases:
        if set(case) != CASE_FIELDS:
            raise ValueError(f"{case['case_id']}: fields must be {sorted(CASE_FIELDS)}")
        if case["expected"] not in LABELS:
            raise ValueError(f"{case['case_id']}: expected label must be one of {LABELS}")
        cited = {p["passage_id"] for p in case["evidence"]}
        if not case["citations"] or not set(case["citations"]) <= cited:
            raise ValueError(f"{case['case_id']}: every citation needs its passage in evidence")
    return cases


def load_cases(path=DEFAULT_CASES):
    return parse_cases(Path(path).read_text(encoding="utf-8"))


class SeededSession:
    """Pass a fixed sampling seed to every judge call."""

    def __init__(self, session, seed):
        self.session, self.seed = session, seed

    def complete(self, messages, **kwargs):
        return self.session.complete(messages, seed=self.seed, **kwargs)


def judge_case(case, session, prompt, seed):
    draft = {"question": case["question"], "evidence": case["evidence"],
             "answer": {"claims": [{"claim_id": "c1", "text": case["claim"],
                                    "citations": case["citations"]}]}}
    verdict = gates.judge_claims(draft, SeededSession(session, seed), prompt)[0]
    return {"case_id": case["case_id"], "seed": seed, "expected": case["expected"],
            "label": verdict["label"], "status": verdict["status"], "reason": verdict["reason"],
            "error_type": verdict.get("error_type")}


def summarize(rows):
    """Exact labels, plus what decides acceptance: false acceptances and false rejections.

    A judge error counts as a rejection, as it does in the gate.
    """
    accepted = lambda row: row["status"] == "ok" and row["label"] == "supported"
    unsupported = [r for r in rows if r["expected"] != "supported"]
    supported = [r for r in rows if r["expected"] == "supported"]
    return {"judgments": len(rows), "correct": sum(r["label"] == r["expected"] for r in rows),
            "errors": sum(r["status"] != "ok" for r in rows),
            "false_acceptances": sum(map(accepted, unsupported)), "unsupported_judgments": len(unsupported),
            "false_rejections": sum(not accepted(r) for r in supported), "supported_judgments": len(supported),
            "labels_by_expected": {expected: {label: sum(1 for r in rows if r["expected"] == expected
                                                         and (r["label"] or "error") == label)
                                              for label in (*LABELS, "error")}
                                   for expected in LABELS}}


def case_table(result):
    """One row per case: expected label, the label from each seed, and how many matched."""
    table = {}
    for row in result["rows"]:
        entry = table.setdefault(row["case_id"], {"case_id": row["case_id"], "expected": row["expected"],
                                                  "labels": [], "correct": 0})
        entry["labels"].append(row["label"] or f"error: {row['error_type']}")
        entry["correct"] += row["label"] == row["expected"]
    return list(table.values())


def run_check(cases, session, prompt, seeds=SEEDS, path=None, log=print):
    """Judge every case once per seed; reuse `path` when it holds a run with the same identity."""
    from .generation import EVIDENCE_LABELS
    identity = json.loads(json.dumps({"model": session.identity, "prompt_sha256": utils.digest(prompt),
                                      "cases_sha256": utils.digest(cases), "seeds": list(seeds),
                                      "evidence_labels": EVIDENCE_LABELS}))
    if path is not None and Path(path).is_file():
        saved = utils.read_json(path)
        if saved.get("identity") == identity:
            log(f"Reusing the judge check in {path}")
            return saved
    rows = []
    for number, case in enumerate(cases, 1):
        rows += [judge_case(case, session, prompt, seed) for seed in seeds]
        log(f"{number}/{len(cases)}: {case['case_id']}")
    result = {"identity": identity, "summary": summarize(rows), "rows": rows}
    if path is not None:
        utils.write_json(path, result)
    return result


def report(result, table=True):
    summary = result["summary"]
    lines = []
    if table:
        lines += [f"{'case':<30} {'expected':<13} labels"]
        lines += [f"{row['case_id']:<30} {row['expected']:<13} {', '.join(row['labels'])}"
                  for row in case_table(result)] + [""]
    lines += [f"Correct labels: {summary['correct']}/{summary['judgments']} (errors: {summary['errors']})",
              f"False acceptances: {summary['false_acceptances']}/{summary['unsupported_judgments']}",
              f"False rejections: {summary['false_rejections']}/{summary['supported_judgments']}"]
    return "\n".join(lines)


def main(argv=None):
    from . import generation
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=generation.LOCAL_MODEL, choices=sorted(generation.MODELS))
    parser.add_argument("--model-path", help="A local GGUF of --model (default: download it)")
    parser.add_argument("--cases", default=DEFAULT_CASES, type=Path)
    parser.add_argument("--prompt", default=Path(__file__).resolve().parents[1] / "prompts/judge.md", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--output", type=Path, help="Save the result here as JSON (reused when unchanged)")
    args = parser.parse_args(argv)
    cases = load_cases(args.cases)
    session = generation.load_qwen(args.model_path, model=args.model)
    result = run_check(cases, session, args.prompt.read_text(encoding="utf-8"), args.seeds,
                       args.output, log=lambda message: print(message, file=sys.stderr))
    print(report(result))
    return result


if __name__ == "__main__":
    main()
