"""Metrics, figures, and error review for a saved run (see msai_qa.experiment for the layout).

Quality metrics use human labels, each over the drafts that have the labels it needs; model
verdicts are never ground truth.
Each figure function returns a matplotlib Figure, so notebooks can preview them one by one;
save_analysis writes every table and figure for a run.
"""

import json
import time
from pathlib import Path

from . import gates, generation, labels, retrieval, utils
from .experiment import MODES, read_records

# Stored modes, then combined and claim-level gates decided from their stored checks.
ALL_MODES = MODES + gates.DERIVED_MODES
UNSUPPORTED = {"contradicted", "insufficient"}

FIGURE_SUFFIXES = ("png", "svg")


# --------------------------------------------------------------------------- loading runs

def find_runs(root):
    """Run directories (those with a run_config.json) under `root`, newest first."""
    runs = [p.parent for p in Path(root).glob("**/run_config.json")]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


def load_run(run_dir, annotations_path=None, labels_path=None):
    """Read a run's config, questions, passages, drafts, predictions, and human labels.

    Labels come from per-draft annotations (`annotations_path`, else the run's
    results/annotations.jsonl when it has one), else from the label dataset at `labels_path`
    (msai_qa.labels), matched to this run's drafts by content.
    """
    run_dir = Path(run_dir)
    if not (run_dir / "run_config.json").is_file():
        raise FileNotFoundError(f"No run_config.json in {run_dir}")
    run = {"run_dir": run_dir, "config": utils.read_json(run_dir / "run_config.json"),
           "questions": utils.read_jsonl(run_dir / "data/questions.jsonl"),
           "passages": utils.read_jsonl(run_dir / "data/selected_passages.jsonl"),
           "drafts": utils.read_jsonl(run_dir / "results/drafts.jsonl"),
           "predictions": utils.read_jsonl(run_dir / "results/predictions.jsonl")}
    annotations_path = Path(annotations_path or run_dir / "results/annotations.jsonl")
    if annotations_path.is_file():
        run["annotations"] = read_records(annotations_path.read_text(encoding="utf-8"), annotations_path.name)
    elif labels_path and Path(labels_path).is_file():
        store = labels.parse(Path(labels_path).read_text(encoding="utf-8"))
        run["annotations"] = labels.annotations_for_run(store, run["drafts"], run["passages"])
    else:
        run["annotations"] = []
    return run



# --------------------------------------------------------------------------- metrics

LABEL_STATUS = ("expected_behavior", "gold_passage_ids", "evidence_sufficient", "draft_correct",
                "claims_labeled", "claims", "draft_supported", "complete")


def draft_labels(draft, annotation):
    """The human labels one draft has, each None when unknown.

    An annotation counts only when it is marked reviewed, names a reviewer, and matches the
    draft's question and split; within it, each field counts on its own. `draft_supported` is
    known when every claim of an answering draft has a support label.
    """
    annotation = annotation or {}
    usable = (annotation.get("reviewed") is True and bool((annotation.get("reviewer") or "").strip())
              and annotation.get("question_id") == draft["question_id"]
              and annotation.get("split") == draft["split"])
    if not usable:
        annotation = {}
    claim_ids = [c["claim_id"] for c in draft["answer"]["claims"]]
    given = {c.get("claim_id"): c.get("label") for c in annotation.get("claims", [])
             if c.get("label") in {"supported", "contradicted", "insufficient"}}
    claim_labels = {cid: given[cid] for cid in claim_ids if cid in given}
    behavior = annotation.get("expected_behavior")
    human = {"expected_behavior": behavior if behavior in {"answer", "abstain"} else None,
             "gold_passage_ids": annotation.get("gold_passage_ids") if isinstance(annotation.get("gold_passage_ids"), list) else None,
             "evidence_sufficient": annotation.get("evidence_sufficient") if type(annotation.get("evidence_sufficient")) is bool else None,
             "draft_correct": annotation.get("draft_correct") if type(annotation.get("draft_correct")) is bool else None,
             "claims_labeled": len(claim_labels), "claims": len(claim_ids),
             "draft_supported": (all(label == "supported" for label in claim_labels.values())
                                 if claim_ids and len(claim_labels) == len(claim_ids) else None),
             "claim_labels": claim_labels}
    human["any"] = bool(claim_labels) or any(human[k] is not None for k in
                                             ("expected_behavior", "gold_passage_ids", "evidence_sufficient", "draft_correct"))
    human["complete"] = (len(claim_labels) == len(claim_ids)
                         and all(human[k] is not None for k in
                                 ("expected_behavior", "gold_passage_ids", "evidence_sufficient", "draft_correct")))
    return human


def shown_claims(prediction, draft):
    """IDs of the claims a prediction shows: a claim-level gate's passing claims, otherwise every
    claim of an accepted draft."""
    if not prediction["accepted"]:
        return []
    if prediction["mode"] in gates.CLAIM_MODES:
        return prediction["details"]["shown_claims"]
    return [c["claim_id"] for c in draft["answer"]["claims"]]


def analyze(drafts, predictions, annotations=(), bootstrap_samples=2000,
            relaxed_entailment=gates.RELAXED_ENTAILMENT, passages=None):
    """Operational metrics over every draft; quality metrics over the drafts with the human labels
    each needs (draft_labels). Metrics without any such draft are undefined (NaN).

    Besides the stored modes, every draft gets the combined and claim-level gates
    (gates.derive_predictions), with judge_relaxed_nli at `relaxed_entailment`. Answer-level
    metrics judge what each mode shows: a claim-level answer that drops claims has no correctness
    label (correctness was labeled on the whole draft), and its unsupported-answer rate counts
    only the claims it shows. Draft-level false acceptance and rejection are undefined for
    claim-level gates; the claim metrics (claim_precision, claim_retention,
    claim_false_acceptance) compare every mode on the claims it shows.

    With the run's `passages`, `refusal_source_rate` is the share of refusals of questions with
    gold passages whose listed pages (generation.refusal_sources) include a gold passage's page:
    a refusal that cannot answer can still point to where the answer is."""
    import numpy as np
    import pandas as pd

    if not drafts or len({d["draft_id"] for d in drafts}) != len(drafts):
        raise ValueError("Expected nonempty, unique drafts")
    names = {d["draft_id"]: generation.decoding_name(generation.draft_decoding(d)) for d in drafts}
    kinds = {d["draft_id"]: generation.draft_decoding(d)["name"] for d in drafts}
    if len({(d["question_id"], names[d["draft_id"]]) for d in drafts}) != len(drafts):
        raise ValueError("Expected one draft per question and decoding")
    by_id = {d["draft_id"]: d for d in drafts}
    frame = pd.DataFrame(predictions)
    if frame.empty or frame.duplicated(["draft_id", "mode"]).any():
        raise ValueError("Missing or duplicate predictions")
    if set(frame["draft_id"]) != set(by_id):
        raise ValueError("Draft and prediction sets differ")
    for draft in drafts:
        group = frame[frame["draft_id"] == draft["draft_id"]]
        if len(group) != 3 or set(group["mode"]) != set(MODES):
            raise ValueError("Every draft needs all three paired modes")
        for p in group.to_dict("records"):
            expected = ({"not_applicable"} if p["mode"] == "standard" else
                        {"not_run"} if draft["answer"]["abstain"] else {"ok", "error"})
            if (type(p["accepted"]) is not bool or p["question_id"] != draft["question_id"]
                    or p["split"] != draft["split"] or p["gate_status"] not in expected
                    or (p["accepted"] and (draft["answer"]["abstain"]
                        or p["gate_status"] in {"error", "not_run"}
                        or p["answer"] != generation.render_answer(draft["answer"])))):
                raise ValueError("Prediction does not match its shared draft or gate status")
    predictions = list(predictions)
    for draft in drafts:
        predictions.extend(gates.derive_predictions(
            draft, frame[frame["draft_id"] == draft["draft_id"]].to_dict("records"), relaxed_entailment))
    labels = {}
    for annotation in annotations:
        if annotation["draft_id"] in labels:
            raise ValueError("Duplicate human annotation for a draft")
        if annotation["draft_id"] not in by_id:
            raise ValueError("Labels refer to another run; use this run's annotation template")
        labels[annotation["draft_id"]] = annotation
    page_of = {p["passage_id"]: p.get("source_url") for p in passages or ()}
    joined, recall, label_status = [], [], []
    for draft in drafts:
        human = draft_labels(draft, labels.get(draft["draft_id"]))
        label_status.append({"question_id": draft["question_id"], "decoding": names[draft["draft_id"]],
                             "draft_id": draft["draft_id"], **{k: human[k] for k in LABEL_STATUS}})
        if human["gold_passage_ids"]:
            gold = set(human["gold_passage_ids"])
            if not gold <= set(draft["config"]["index"]["passage_ids"]):
                raise ValueError("Gold passage IDs do not belong to this corpus")
            ranked = [p["passage_id"] for p in draft["retrieved"]]
            ranking = retrieval.ranking_metrics(ranked, gold, len(ranked)) if ranked else {}
            recall.append({"question_id": draft["question_id"], "decoding": names[draft["draft_id"]],
                           "retrieved_recall": len(gold & set(ranked)) / len(gold),
                           "packed_recall": len(gold & {p["passage_id"] for p in draft["evidence"]}) / len(gold),
                           "mrr": ranking.get("reciprocal_rank", 0.0), "ndcg": ranking.get("ndcg", 0.0)})
        claim_ids = [c["claim_id"] for c in draft["answer"]["claims"]]
        claim_labels = human["claim_labels"]
        gold_pages = {page_of.get(g) for g in human["gold_passage_ids"] or ()} - {None}
        listed_pages = {s["url"] for s in generation.refusal_sources(draft)}
        for prediction in predictions:
            if prediction["draft_id"] == draft["draft_id"]:
                shown = shown_claims(prediction, draft)
                shown_labels = [claim_labels.get(cid) for cid in shown]
                partial = prediction["accepted"] and len(shown) < len(claim_ids)
                joined.append({**prediction, "decoding": names[draft["draft_id"]],
                               "decoding_kind": kinds[draft["draft_id"]],
                               "question": draft["question"], "labeled": human["any"],
                               "fully_labeled": human["complete"],
                               "draft_supported": human["draft_supported"],
                               # What this mode shows: correctness only for the whole draft.
                               "shown_supported": (all(label == "supported" for label in shown_labels)
                                                   if shown and None not in shown_labels else None),
                               "draft_correct": None if partial else human["draft_correct"],
                               "claims_shown": len(shown),
                               "supported_claims": sum(v == "supported" for v in claim_labels.values()),
                               "unsupported_claims": sum(v in UNSUPPORTED for v in claim_labels.values()),
                               "shown_supported_claims": sum(v == "supported" for v in shown_labels),
                               "shown_unsupported_claims": sum(v in UNSUPPORTED for v in shown_labels),
                               "refusal_points_to_gold": (bool(gold_pages & listed_pages)
                                                          if gold_pages and not prediction["accepted"] else None),
                               "expected_behavior": human["expected_behavior"],
                               "evidence_sufficient": human["evidence_sufficient"],
                               "generation_error": draft.get("generation_error")})
    results = pd.DataFrame(joined)
    ratio = lambda numerator, denominator: numerator / denominator if denominator else np.nan
    metrics = []
    for (kind, mode), group in results.groupby(["decoding_kind", "mode"], sort=False):
        # Each metric uses the drafts that have the labels it needs, so denominators differ.
        accepted = group[group["accepted"]]
        correct_accepted = accepted[accepted["draft_correct"].notna()]
        support_accepted = accepted[accepted["shown_supported"].notna()]
        # Draft-level acceptance errors only for gates that show a whole draft or nothing.
        draft_level = mode not in gates.CLAIM_MODES
        supported = group[group["draft_supported"].eq(True) & draft_level]
        unsupported = group[group["draft_supported"].eq(False) & draft_level]
        attempts = group[group["gate_status"].isin(["ok", "error"])]
        completed = group[group["gate_status"].eq("ok")]
        gate_supported = completed[completed["draft_supported"].eq(True) & draft_level]
        gate_unsupported = completed[completed["draft_supported"].eq(False) & draft_level]
        shown_good, shown_bad = group["shown_supported_claims"].sum(), group["shown_unsupported_claims"].sum()
        # Behavior is known when the expected behavior is, and, for an accepted answer to a
        # question that should be answered, whether that answer is correct.
        answered = group["accepted"] & group["expected_behavior"].eq("answer")
        behavior = group[group["expected_behavior"].notna() & (~answered | group["draft_correct"].notna())]
        correct_behavior = ((behavior["accepted"] & behavior["expected_behavior"].eq("answer")
                             & behavior["draft_correct"].eq(True))
                            | (~behavior["accepted"] & behavior["expected_behavior"].eq("abstain")))
        # Acceptance of each decoding of this kind (one per seed): its spread is run-to-run noise.
        per_decoding = group.groupby("decoding")["accepted"].mean()
        metrics.append({"decoding_kind": kind, "mode": mode,
                        "questions": group["question_id"].nunique(), "drafts": len(group),
                        "decodings": len(per_decoding), "labeled": int(group["labeled"].sum()),
                        "fully_labeled": int(group["fully_labeled"].sum()),
                        "correct_labeled_accepted": len(correct_accepted),
                        "support_labeled_accepted": len(support_accepted),
                        "supported_drafts": len(supported), "unsupported_drafts": len(unsupported),
                        "behavior_labeled": len(behavior),
                        "labeled_claims": int(group["supported_claims"].sum() + group["unsupported_claims"].sum()),
                        "gate_attempts": len(attempts), "gate_only_supported": len(gate_supported),
                        "gate_only_unsupported": len(gate_unsupported),
                        "acceptance_rate": group["accepted"].mean(),
                        "acceptance_min": per_decoding.min(), "acceptance_max": per_decoding.max(),
                        "acceptance_sd": per_decoding.std(ddof=1) if len(per_decoding) > 1 else np.nan,
                        "abstention_rate": (~group["accepted"]).mean(),
                        "generation_errors": group["generation_error"].notna().sum(),
                        "gate_errors": group["gate_status"].eq("error").sum(),
                        "gate_error_rate": ratio(group["gate_status"].eq("error").sum(), len(attempts)),
                        "evidence_rejections": (group["gate_status"].eq("ok") & ~group["accepted"]).sum(),
                        "selective_accuracy": ratio(correct_accepted["draft_correct"].eq(True).sum(), len(correct_accepted)),
                        "unsupported_answer_rate": ratio(support_accepted["shown_supported"].eq(False).sum(), len(support_accepted)),
                        "false_acceptance": ratio(unsupported["accepted"].sum(), len(unsupported)),
                        "false_rejection": ratio((~supported["accepted"]).sum(), len(supported)),
                        "gate_only_false_acceptance": ratio(gate_unsupported["accepted"].sum(), len(gate_unsupported)),
                        "gate_only_false_rejection": ratio((~gate_supported["accepted"]).sum(), len(gate_supported)),
                        "behavior_accuracy": ratio(correct_behavior.sum(), len(behavior)),
                        "claim_precision": ratio(shown_good, shown_good + shown_bad),
                        "claim_retention": ratio(shown_good, group["supported_claims"].sum()),
                        "claim_false_acceptance": ratio(shown_bad, group["unsupported_claims"].sum()),
                        "refusals_with_gold": int(group["refusal_points_to_gold"].notna().sum()),
                        "refusal_source_rate": ratio(group["refusal_points_to_gold"].eq(True).sum(),
                                                     group["refusal_points_to_gold"].notna().sum()),
                        "median_gate_seconds": group["gate_seconds"].median(),
                        "median_total_seconds": group["total_seconds"].median(),
                        "p95_total_seconds": group["total_seconds"].quantile(0.95)})
    rng = np.random.default_rng(42)
    comparisons, stability = [], []
    for kind, group in results.groupby("decoding_kind", sort=False):
        wide = group.pivot(index=["question_id", "decoding"], columns="mode", values="accepted").astype(int)
        for mode in ALL_MODES[1:]:
            # A question's drafts share its evidence, so resample questions, not drafts.
            delta = (wide[mode] - wide["standard"]).groupby(level="question_id").mean().to_numpy()
            boot = [rng.choice(delta, len(delta), replace=True).mean() for _ in range(bootstrap_samples)]
            comparisons.append({"decoding_kind": kind, "mode": mode, "paired_n": len(delta),
                                "drafts": len(wide), "acceptance_difference": delta.mean(),
                                "ci_low": float(np.quantile(boot, .025)),
                                "ci_high": float(np.quantile(boot, .975))})
        for mode in ALL_MODES:
            decisions = wide[mode].groupby(level="question_id")
            stability.append({"decoding_kind": kind, "mode": mode, "questions": decisions.ngroups,
                              "drafts_per_question": float(decisions.size().mean()),
                              "same_decision_every_draft": float((decisions.nunique() == 1).mean())})
    return {"results": results, "metrics": pd.DataFrame(metrics).set_index(["decoding_kind", "mode"]),
            "labels": pd.DataFrame(label_status), "paired": pd.DataFrame(comparisons),
            "stability": pd.DataFrame(stability),
            "retrieval_recall": pd.DataFrame(recall, columns=["question_id", "decoding", "retrieved_recall",
                                                              "packed_recall", "mrr", "ndcg"])}


def execution_errors(predictions):
    """One row per (question, mode, error type) for failed gate checks."""
    import pandas as pd

    rows = []
    for p in predictions:
        if p["gate_status"] != "error" or p["mode"] not in MODES[1:]:  # derived gates reuse these
            continue
        codes = ({pair["status"] for claim in p["details"] for pair in claim["pairs"]
                  if pair["status"] != "ok"} if p["mode"] == "nli" else
                 {claim["error_type"] for claim in p["details"] if claim["status"] == "error"})
        rows.extend({"question_id": p["question_id"], "decoding": p.get("decoding"), "mode": p["mode"],
                     "error_type": code} for code in sorted(codes))
    return pd.DataFrame(rows, columns=["question_id", "decoding", "mode", "error_type"])


def error_review(results):
    """Rows to review by hand: drafts whose modes disagree, failures, and wrong or unsupported answers.

    `results` is analyze()["results"]. Fill manual_cause with missing corpus coverage,
    stale/wrong-scope evidence, retrieval miss, context-packing loss, incomplete claim,
    numeric/conditional error, NLI limit, judge format error, prompt injection, or
    unnecessary abstention. Derived gates are left out: they reuse the stored checks.
    """
    results = results[results["mode"].isin(MODES)]
    acceptance = results.pivot(index="draft_id", columns="mode", values="accepted")
    disagreements = set(acceptance.index[acceptance.nunique(axis=1) > 1])
    rows = results[results["draft_id"].isin(disagreements)
                   | results["generation_error"].notna() | results["gate_status"].eq("error")
                   | (results["accepted"]
                      & (results["draft_correct"].eq(False) | results["draft_supported"].eq(False)))].copy()
    rows["manual_cause"] = ""
    rows["review_notes"] = ""
    return rows


def nli_threshold_sweep(drafts, predictions, annotations,
                        thresholds=(0.01, 0.05, 0.10, 0.20, 0.50, 0.65, 0.80, 0.90, 0.95),
                        contradiction=0.20):
    """Re-decide stored NLI scores at other entailment thresholds, against human claim labels,
    alone and together with the LLM judge (judge_* columns: the judge_relaxed_nli gate, see
    gates.RELAXED_ENTAILMENT).

    Development only: no model is rerun. Execution errors of either check are excluded (a token
    limit cannot be fixed by a threshold), as are drafts without a support label on every claim;
    other labels are not needed.
    """
    import pandas as pd

    labels = {a["draft_id"]: a for a in annotations}
    nli_rows = {p["draft_id"]: p for p in predictions if p["mode"] == "nli"}
    judge_rows = {p["draft_id"]: p for p in predictions if p["mode"] == "llm_judge"}
    rows = []
    for threshold in thresholds:
        examples, execution_errors_excluded = [], 0
        for draft in drafts:
            supported = draft_labels(draft, labels.get(draft["draft_id"]))["draft_supported"]
            if supported is None or draft["answer"]["abstain"]:
                continue
            nli_row, judge_row = nli_rows[draft["draft_id"]], judge_rows[draft["draft_id"]]
            if "error" in (nli_row["gate_status"], judge_row["gate_status"]):
                execution_errors_excluded += 1
                continue
            nli = gates.nli_accept(nli_row["details"], threshold, contradiction)
            examples.append((supported, nli, nli and judge_row["accepted"]))
        rows.append({"entailment": threshold, "contradiction": contradiction,
                     "support_labeled_drafts": len(examples),
                     "execution_errors_excluded": execution_errors_excluded,
                     "unsupported_accepted": sum(not s and a for s, a, _ in examples),
                     "supported_rejected": sum(s and not a for s, a, _ in examples),
                     "accepted": sum(a for _, a, _ in examples),
                     "judge_unsupported_accepted": sum(not s and j for s, _, j in examples),
                     "judge_supported_rejected": sum(s and not j for s, _, j in examples),
                     "judge_accepted": sum(j for _, _, j in examples)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures

def corpus_inventory(passages, tokenizer):
    import pandas as pd
    return pd.DataFrame([{"source": p["source_id"],
                          "tokens": len(tokenizer.encode(p["context"], add_special_tokens=True))}
                         for p in passages])


def plot_corpus(inventory):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    inventory.groupby("source").size().plot.barh(ax=axes[0], title="Passages per source")
    inventory["tokens"].plot.hist(ax=axes[1], bins=15, title="Context tokens per passage")
    return fig


def plot_acceptance_latency(metrics):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(max(11, 0.75 * len(metrics)), 6))  # one bar per kind and mode
    spread = metrics["acceptance_rate"].sub(metrics["acceptance_min"]), \
        metrics["acceptance_max"].sub(metrics["acceptance_rate"])
    metrics["acceptance_rate"].plot.bar(ylim=(0, 1), ax=axes[0], yerr=[spread[0], spread[1]], capsize=3,
                                        title="Answer acceptance (bars: range across seeds)")
    metrics[["median_total_seconds", "median_gate_seconds"]].plot.bar(ax=axes[1],
                                                                      title="Median latency (seconds)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return fig


def plot_gate_outcomes(results):
    import matplotlib.pyplot as plt
    import pandas as pd
    fig, ax = plt.subplots(figsize=(8, 4))
    outcomes = pd.crosstab([results["decoding_kind"], results["mode"]], results["gate_status"])
    outcomes.plot.bar(stacked=True, ax=ax, title="Execution and gate outcomes")
    return fig


def gate_agreement(results):
    """2x2 counts of NLI (rows) against LLM-judge (columns) acceptance on the same drafts."""
    import pandas as pd
    wide = results.pivot(index="draft_id", columns="mode", values="accepted")
    return pd.crosstab(wide["nli"], wide["llm_judge"]).reindex(
        index=[False, True], columns=[False, True], fill_value=0)


def plot_gate_agreement(agreement):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(agreement.to_numpy(), cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(agreement.iloc[i, j]), ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Abstain", "Accept"],
           yticklabels=["Abstain", "Accept"], xlabel="LLM judge", ylabel="NLI", title="Paired gate decisions")
    return fig


def plot_human_quality(metrics):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(max(9, 0.6 * len(metrics)), 6))
    quality = metrics[["selective_accuracy", "unsupported_answer_rate", "behavior_accuracy"]]
    if quality.notna().any().any():
        quality.plot.bar(ax=ax, ylim=(0, 1), title="Human-labeled quality (see metrics.csv for denominators)")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    else:
        ax.axis("off")
        ax.text(.5, .5, "Quality metrics unavailable\nAdd human labels (python -m msai_qa.labels --review RUN_DIR) to calculate them.",
                ha="center", va="center", transform=ax.transAxes)
    return fig


def figures(analysis, passages, tokenizer):
    """Every standard figure for a run, by file name."""
    return {"corpus": plot_corpus(corpus_inventory(passages, tokenizer)),
            "acceptance_latency": plot_acceptance_latency(analysis["metrics"]),
            "gate_outcomes": plot_gate_outcomes(analysis["results"]),
            "gate_agreement": plot_gate_agreement(gate_agreement(analysis["results"])),
            "human_quality": plot_human_quality(analysis["metrics"])}


def save_figure(figure, path_stem):
    """Write PNG and SVG copies of a figure (path_stem has no suffix)."""
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    for suffix in FIGURE_SUFFIXES:
        figure.savefig(path_stem.with_name(path_stem.name + "." + suffix), dpi=160, bbox_inches="tight")


def save_analysis(analysis, passages, tokenizer, output_dir):
    """Write analyze() tables, standard figures, the error-review file, and summary.json."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in analysis.items():
        frame.to_csv(output_dir / (name + ".csv"), index=name == "metrics")
    corpus_inventory(passages, tokenizer).to_csv(output_dir / "chunk_inventory.csv", index=False)
    gate_agreement(analysis["results"]).to_csv(output_dir / "gate_agreement.csv")
    execution_errors(analysis["results"].to_dict("records")).to_csv(
        output_dir / "execution_errors.csv", index=False)
    error_review(analysis["results"]).to_json(output_dir / "error_review.jsonl", orient="records",
                                              lines=True, force_ascii=False)
    drawn = figures(analysis, passages, tokenizer)
    for name, figure in drawn.items():
        save_figure(figure, output_dir / "plots" / name)
    metrics = analysis["metrics"]
    utils.write_json(output_dir / "summary.json", {
        "questions": int(analysis["results"]["question_id"].nunique()),
        "drafts": int(analysis["results"]["draft_id"].nunique()),
        "human_labeled_drafts": int(analysis["results"].drop_duplicates("draft_id")["labeled"].sum()),
        "fully_labeled_drafts": int(analysis["results"].drop_duplicates("draft_id")["fully_labeled"].sum()),
        "quality_metrics_require_human_labels": True,
        "metrics": json.loads(metrics.reset_index().to_json(orient="records"))})
    return list(drawn.values())


def new_analysis_dir(run_dir):
    """A fresh results/analysis-<ns> folder, so earlier exports and review notes survive."""
    path = Path(run_dir) / "results" / ("analysis-" + str(time.time_ns()))
    path.mkdir(parents=True, exist_ok=False)
    return path
