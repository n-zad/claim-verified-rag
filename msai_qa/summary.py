"""Summary tables of saved runs for the write-up, from the human label dataset.

For each run, the metrics of every mode (stored and derived) by decoding kind, and the effect of
each gate against the standard pipeline over all drafts of a question, with 95% intervals from a
bootstrap over questions (the unit the question set samples):

- correct behavior: an accepted answer the labels call correct to a question that should be
  answered, or no answer to a question that should be refused (partial claim-level answers,
  whose correctness is undefined, are left out);
- unsupported shown: the share of drafts for which the mode shows a claim the labels do not
  call supported.

Run from the repository root:

    python -m msai_qa.summary evaluation/results/RUN [RUN ...] --out evaluation/summary
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis, labels

METRICS = ("questions", "drafts", "acceptance_rate", "behavior_accuracy", "selective_accuracy",
           "unsupported_answer_rate", "false_acceptance", "false_rejection", "claim_precision",
           "claim_retention", "claim_false_acceptance", "refusal_source_rate", "median_total_seconds")
EFFECTS = (("correct_behavior", "ok"), ("unsupported_shown", "unsupported"))


def run_identity(run):
    config = run["drafts"][0]["config"]
    return {"run": run["run_dir"].name, "split": "+".join(sorted({d["split"] for d in run["drafts"]})),
            "model": config["model"]["model"],
            "judge": (config.get("judge_model") or config["model"])["model"],
            "retrieval": (config.get("retrieval") or {}).get("method", "dense")}


def draft_outcomes(results):
    """Per result row: correct behavior (NaN when undefined) and whether an unsupported claim is shown."""
    rows = results[results["expected_behavior"].notna()].copy()
    answered = rows["accepted"] & rows["expected_behavior"].eq("answer")
    rows["ok"] = ((answered & rows["draft_correct"].eq(True))
                  | (~rows["accepted"] & rows["expected_behavior"].eq("abstain"))).astype(float)
    rows.loc[answered & rows["draft_correct"].isna(), "ok"] = np.nan
    rows["unsupported"] = (rows["accepted"] & rows["shown_supported"].eq(False)).astype(float)
    rows.loc[rows["accepted"] & rows["shown_supported"].isna(), "unsupported"] = np.nan
    return rows


def gate_effects(results, samples=5000, seed=0):
    """Each mode against standard, per question then averaged; intervals over questions."""
    per_question = draft_outcomes(results).groupby(["question_id", "mode"])[["ok", "unsupported"]].mean()
    rng = np.random.default_rng(seed)
    rows = []
    for name, column in EFFECTS:
        table = per_question[column].unstack("mode")
        base = table["standard"].to_numpy()
        draws = rng.integers(0, len(table), (samples, len(table)))
        for mode in table.columns:
            if mode == "standard":
                continue
            values = table[mode].to_numpy()
            paired = ~np.isnan(values) & ~np.isnan(base)
            diff = np.where(paired, values - base, 0.0)
            counts = paired[draws].sum(axis=1)
            boot = diff[draws].sum(axis=1) / np.where(counts, counts, np.nan)
            rows.append({"metric": name, "mode": mode, "questions": int(paired.sum()),
                         "standard": base[paired].mean(), "gate": values[paired].mean(),
                         "difference": diff.sum() / paired.sum(),
                         "ci_low": np.nanpercentile(boot, 2.5), "ci_high": np.nanpercentile(boot, 97.5)})
    return pd.DataFrame(rows)


def summarize(run_dirs, labels_path=labels.DEFAULT_PATH, samples=5000):
    metrics, effects = [], []
    for run_dir in run_dirs:
        run = analysis.load_run(run_dir, labels_path=labels_path)
        result = analysis.analyze(run["drafts"], run["predictions"], run["annotations"],
                                  bootstrap_samples=10, passages=run["passages"])
        identity = run_identity(run)
        table = result["metrics"].reset_index()
        metrics.append(table[["decoding_kind", "mode", *METRICS]].assign(**identity))
        effects.append(gate_effects(result["results"], samples).assign(**identity))
    front = ["run", "split", "model", "judge", "retrieval"]
    metrics = pd.concat(metrics, ignore_index=True)
    effects = pd.concat(effects, ignore_index=True)
    return (metrics[front + [c for c in metrics.columns if c not in front]],
            effects[front + [c for c in effects.columns if c not in front]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="Run folders (with run_config.json)")
    parser.add_argument("--out", type=Path, default=Path("evaluation/summary"))
    parser.add_argument("--labels", type=Path, default=labels.DEFAULT_PATH)
    parser.add_argument("--samples", type=int, default=5000, help="Bootstrap samples (default: %(default)s)")
    args = parser.parse_args(argv)
    metrics, effects = summarize(args.runs, args.labels, args.samples)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics.round(4).to_csv(args.out / "metrics.csv", index=False)
    effects.round(4).to_csv(args.out / "gate_effects.csv", index=False)
    print(f"Wrote {args.out / 'metrics.csv'} ({len(metrics)} rows) and {args.out / 'gate_effects.csv'} ({len(effects)} rows)")


if __name__ == "__main__":
    main()
