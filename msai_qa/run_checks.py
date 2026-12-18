"""Health checks on a saved run's output, read without any model.

These checks flag what used to be found by reading a run by hand: generation and gate errors,
excerpt labels or source mentions in claim text (a prompt regression), long answers, drafts
that do not vary across seeds, and why NLI rejected each draft. With a baseline run they also
show whether retrieval returned the same evidence and which decisions changed.

    python -m msai_qa.run_checks RUN_DIR [--baseline RUN_DIR] [--save]

Each check is ok, info, warn, or fail; the command exits with status 1 when any check fails.
A warning is a signal to read the drafts, not proof of a problem: the source-mention pattern
also matches a claim that names a policy document ("as outlined in the Graduate Policies").
"""

import argparse
import json
import re
import sys
from pathlib import Path

from . import analysis, gates, generation
from .experiment import MODES

# Phrases that attribute a claim to the excerpts instead of stating it ("..., according to the
# catalog", "as stated in the excerpt"). NLI cannot entail them; run5 had them in 16 of 47 claims.
SOURCE_MENTION = re.compile(
    r"\baccording to\b|\bas (?:stated|outlined|specified|listed|described|mentioned|noted|indicated|shown)\b"
    r"|\b(?:stated|specified|outlined|listed|mentioned|noted|indicated) in the\b|\bexcerpts?\b", re.I)
MAX_ERROR_RATE = 0.20          # generation or gate errors above this share of drafts fail the run
MAX_SOURCE_MENTION_RATE = 0.10  # warn above this share of claims
MAX_CLAIMS = 8                 # warn when an answer has more claims than this
STATUS_ORDER = {"ok": 0, "info": 0, "warn": 1, "fail": 2}


def raw_claims(draft):
    """Claim texts as the model wrote them, before parsing removed labels; [] if unparseable."""
    try:
        value = json.loads((draft.get("generation") or {}).get("text") or "")
        return [c["text"] for c in value.get("claims", []) if isinstance(c, dict) and isinstance(c.get("text"), str)]
    except (ValueError, AttributeError):
        return []


def _names(drafts):
    return {d["draft_id"]: generation.decoding_name(generation.draft_decoding(d)) for d in drafts}


def _decisions(predictions):
    return {(p["draft_id"], p["mode"]): p for p in predictions}


def draft_table(drafts, predictions):
    """One row per draft: errors, claim counts, labels and source mentions, and each mode's decision."""
    import pandas as pd

    names, decided = _names(drafts), _decisions(predictions)
    rows = []
    for d in drafts:
        claims = [c["text"] for c in d["answer"]["claims"]]
        mentions = [c for c in claims if SOURCE_MENTION.search(c)]
        rows.append({"question_id": d["question_id"], "decoding": names[d["draft_id"]],
                     "draft_id": d["draft_id"], "abstain": d["answer"]["abstain"],
                     "generation_error": d.get("generation_error"), "claims": len(claims),
                     "sentences": sum(len(gates.claim_sentences(c)) for c in claims),
                     "text_labels": sum(bool(generation.TEXT_LABEL.search(c)) for c in raw_claims(d)),
                     "source_mentions": len(mentions), "source_mention_examples": mentions[:2],
                     **{mode: decided[(d["draft_id"], mode)]["accepted"] if (d["draft_id"], mode) in decided
                        else None for mode in MODES}})
    return pd.DataFrame(rows)


def nli_rejections(drafts, predictions):
    """For every completed NLI check that rejected a draft: each failing sentence, with the
    best-entailing window of each cited passage."""
    import pandas as pd

    names, decided = _names(drafts), _decisions(predictions)
    rows = []
    for d in drafts:
        p = decided.get((d["draft_id"], "nli"))
        if not p or p["accepted"] or p["gate_status"] != "ok":
            continue
        for entry in p["details"]:
            if gates.nli_accept([entry]):
                continue
            for pair in entry["pairs"]:
                rows.append({"question_id": d["question_id"], "decoding": names[d["draft_id"]],
                             "claim_id": entry["claim_id"], "sentence": entry.get("sentence", 1),
                             "hypothesis": entry.get("hypothesis") or next(
                                 (c["text"] for c in d["answer"]["claims"] if c["claim_id"] == entry["claim_id"]), None),
                             "passage_id": pair["passage_id"], "entailment": pair.get("entailment"),
                             "contradiction": pair.get("contradiction"), "window": pair.get("window")})
    return pd.DataFrame(rows, columns=["question_id", "decoding", "claim_id", "sentence", "hypothesis",
                                       "passage_id", "entailment", "contradiction", "window"])


def seed_variety(drafts):
    """Per question: how many of its drafts differ, and how many sampled drafts equal the greedy one."""
    import pandas as pd

    names, by_question = _names(drafts), {}
    for d in drafts:
        by_question.setdefault(d["question_id"], {})[names[d["draft_id"]]] = generation.render_answer(d["answer"])
    rows = []
    for qid, answers in by_question.items():
        greedy = answers.get("greedy")
        rows.append({"question_id": qid, "drafts": len(answers), "distinct_answers": len(set(answers.values())),
                     "sampled_equal_to_greedy": None if greedy is None else
                     sum(a == greedy for name, a in answers.items() if name != "greedy")})
    return pd.DataFrame(rows, columns=["question_id", "drafts", "distinct_answers", "sampled_equal_to_greedy"])


def compare_runs(drafts, predictions, baseline_drafts, baseline_predictions):
    """Per question and decoding present in either run: same evidence, same answer, and each
    mode's decision before (baseline) and after (this run)."""
    import pandas as pd

    def index(ds, ps):
        names, decided = _names(ds), _decisions(ps)
        first = {}  # a question's evidence, for a decoding the other run lacks
        for d in ds:
            first.setdefault(d["question_id"], [p["context"] for p in d["evidence"]])
        return first, {(d["question_id"], names[d["draft_id"]]): (d, {
            mode: decided[(d["draft_id"], mode)]["accepted"] for mode in MODES if (d["draft_id"], mode) in decided})
            for d in ds}
    evidence, current = index(drafts, predictions)
    old_evidence, old = index(baseline_drafts, baseline_predictions)
    rows = []
    for key in sorted(set(current) | set(old)):
        qid = key[0]
        now, before = current.get(key), old.get(key)
        now_evidence = [p["context"] for p in now[0]["evidence"]] if now else evidence.get(qid)
        old_context = [p["context"] for p in before[0]["evidence"]] if before else old_evidence.get(qid)
        same_evidence = now_evidence == old_context if now_evidence is not None and old_context is not None else None
        row = {"question_id": qid, "decoding": key[1], "in_run": now is not None, "in_baseline": before is not None,
               "same_evidence": same_evidence,
               "same_answer": (generation.render_answer(now[0]["answer"]) == generation.render_answer(before[0]["answer"])
                               if now and before else None)}
        for mode in MODES:
            row[f"{mode}_before"] = before[1].get(mode) if before else None
            row[f"{mode}_after"] = now[1].get(mode) if now else None
        rows.append(row)
    return pd.DataFrame(rows)


def _check(rows, name, status, value, detail=""):
    rows.append({"check": name, "status": status, "value": value, "detail": detail})


def run_checks(drafts, predictions, baseline=None):
    """Checks plus their supporting tables. `baseline` is an earlier run's {"drafts", "predictions"}."""
    import pandas as pd

    checks = []
    try:
        analysis.analyze(drafts, predictions, bootstrap_samples=1)
        _check(checks, "structure", "ok", "valid", "one draft per question and decoding, three paired modes each")
    except (ValueError, KeyError, TypeError) as exc:
        _check(checks, "structure", "fail", "invalid", str(exc))
    table = draft_table(drafts, predictions)
    n = len(table)
    errors = int(table["generation_error"].notna().sum())
    _check(checks, "generation_errors", "ok" if not errors else "fail" if errors > MAX_ERROR_RATE * n else "warn",
           f"{errors}/{n}", "; ".join(f"{r.question_id} {r.decoding}: {r.generation_error}"
                                     for r in table[table["generation_error"].notna()].itertuples())[:500])
    for mode in MODES[1:]:
        attempts = [p for p in predictions if p["mode"] == mode and p["gate_status"] in ("ok", "error")]
        failed = sum(p["gate_status"] == "error" for p in attempts)
        _check(checks, f"{mode}_gate_errors",
               "ok" if not failed else "fail" if failed > MAX_ERROR_RATE * max(len(attempts), 1) else "warn",
               f"{failed}/{len(attempts)}")
    answered = table[~table["abstain"]]
    _check(checks, "abstentions", "info", f"{int(table['abstain'].sum())}/{n}",
           "drafts that abstained, including generation errors")
    labels = int(table["text_labels"].sum())
    _check(checks, "excerpt_labels_in_claim_text", "warn" if labels else "ok", labels,
           "claims the model wrote with [n] in their text (removed before the gates; a prompt-drift signal)")
    claims = int(answered["claims"].sum())
    mentions = int(answered["source_mentions"].sum())
    _check(checks, "source_mentions_in_claims",
           "warn" if claims and mentions > MAX_SOURCE_MENTION_RATE * claims else "ok", f"{mentions}/{claims}",
           f"claims attributing a fact to its source; warn above {MAX_SOURCE_MENTION_RATE:.0%}")
    most = int(answered["claims"].max()) if len(answered) else 0
    _check(checks, "claims_per_answer", "warn" if most > MAX_CLAIMS else "info",
           f"median {answered['claims'].median() if len(answered) else 0:g}, max {most}",
           f"warn above {MAX_CLAIMS}")
    multi = int((answered["sentences"] > answered["claims"]).sum())
    _check(checks, "multi_sentence_claims", "info", f"{multi}/{len(answered)}",
           "answers with a claim of several sentences (NLI scores each sentence)")
    variety = seed_variety(drafts)
    several = variety[variety["drafts"] > 1]
    same = int((several["distinct_answers"] == 1).sum())
    _check(checks, "identical_drafts_across_decodings", "info", f"{same}/{len(several)}",
           "questions whose drafts are all identical")
    tables = {"checks": None, "drafts": table, "nli_rejections": nli_rejections(drafts, predictions),
              "seed_variety": variety}
    if baseline is not None:
        compared = compare_runs(drafts, predictions, baseline["drafts"], baseline["predictions"])
        both = compared[compared["same_evidence"].notna()]
        shared = list(dict.fromkeys(both["question_id"]))
        changed = list(dict.fromkeys(both[~both["same_evidence"].astype(bool)]["question_id"]))
        _check(checks, "baseline_same_evidence", "warn" if changed else "ok",
               f"{len(shared) - len(changed)}/{len(shared)}",
               ("evidence changed: " + ", ".join(changed)) if changed else "every shared question retrieved the same evidence")
        paired = compared[compared["in_run"] & compared["in_baseline"]]
        flips = [f"{r['question_id']} {r['decoding']} {mode}" for _, r in paired.iterrows() for mode in MODES
                 if r[f"{mode}_before"] is not None and r[f"{mode}_after"] is not None
                 and r[f"{mode}_before"] != r[f"{mode}_after"]]
        _check(checks, "baseline_decision_changes", "info", f"{len(flips)}/{len(paired) * len(MODES)}",
               "; ".join(flips)[:500])
        tables["baseline"] = compared
    tables["checks"] = pd.DataFrame(checks, columns=["check", "status", "value", "detail"])
    return tables


def overall_status(checks):
    """The worst status among the checks: fail, warn, or ok."""
    worst = max((STATUS_ORDER[s] for s in checks["status"]), default=0)
    return {0: "ok", 1: "warn", 2: "fail"}[worst]


def save_checks(tables, output_dir):
    """Write each table as run_checks_<name>.csv (the checks themselves as run_checks.csv)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output_dir / ("run_checks.csv" if name == "checks" else f"run_checks_{name}.csv"), index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path, help="A run folder (with run_config.json)")
    parser.add_argument("--baseline", type=Path, help="An earlier run folder to compare evidence and decisions with")
    parser.add_argument("--save", action="store_true",
                        help="Write the tables to a new results/analysis-<timestamp>/ folder of the run")
    args = parser.parse_args(argv)
    run = analysis.load_run(args.run_dir)
    baseline = analysis.load_run(args.baseline) if args.baseline else None
    tables = run_checks(run["drafts"], run["predictions"], baseline)
    for row in tables["checks"].itertuples():
        detail = row.detail if len(row.detail) <= 100 else row.detail[:97] + "..."
        print(f"{row.status:5} {row.check:34} {str(row.value):18} {detail}")
    if args.save:
        output_dir = analysis.new_analysis_dir(args.run_dir)
        save_checks(tables, output_dir)
        print(f"Saved to {output_dir}")
    status = overall_status(tables["checks"])
    print(f"Overall: {status}")
    return 1 if status == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
