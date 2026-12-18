"""Compare retrieval methods against the gold passages of the label dataset, without an LLM.

    python -m msai_qa.retrieval_eval [--split development|test|all] [--methods dense hybrid ...]
                                     [--out DIR]

Each question with gold passages (questions that should be refused have none and are skipped)
is retrieved by every method, and its ranking is scored with recall@k, reciprocal rank (MRR@10),
and binary nDCG@k (retrieval.ranking_metrics). Rerank methods also report the recall of the
candidate pool the reranker reorders, the ceiling of what reranking can recover. Choose a method
on development questions, then confirm it on test questions.
"""

import argparse
import sys
from pathlib import Path

from . import labels, paths, retrieval, utils

QUESTIONS_PATH = paths.PROJECT_DIR / "evaluation/datasets/questions.jsonl"
CUTOFFS = (5, 10)


def gold_by_question(store, questions, passages):
    """Each question's gold passage IDs in this corpus, by question ID; questions without gold
    passages (unlabeled, refused, or stale) are left out."""
    ids_by_hash = {}
    for p in passages:
        ids_by_hash.setdefault(labels.text_hash(p["context"]), p["passage_id"])
    stored = {(q["question_id"], q["question"]): q for q in store["questions"]}
    gold = {}
    for q in questions:
        ids = labels.gold_ids(stored.get((q["question_id"], q["question"])), ids_by_hash)
        if ids:
            gold[q["question_id"]] = ids
    return gold


def evaluate(questions, passages, gold, vectors, embedder, methods, bm25=None, reranker=None,
             candidates=retrieval.CANDIDATES):
    """One row per question and method: ranking metrics at each cutoff, and for rerank methods
    the recall of the candidate pool."""
    import pandas as pd

    rows = []
    depth = max(CUTOFFS)
    for q in questions:
        if q["question_id"] not in gold:
            continue
        for method in methods:
            ranked = [p["passage_id"] for p in retrieval.retrieve(
                q["question"], passages, vectors, embedder, k=depth, method=method, bm25=bm25,
                reranker=reranker, candidates=candidates)]
            row = {"question_id": q["question_id"], "split": q["split"], "category": q.get("category"),
                   "method": method, "gold": len(gold[q["question_id"]])}
            for k in CUTOFFS:
                metrics = retrieval.ranking_metrics(ranked, gold[q["question_id"]], k)
                row[f"recall@{k}"], row[f"ndcg@{k}"] = metrics["recall"], metrics["ndcg"]
            row[f"mrr@{depth}"] = retrieval.ranking_metrics(ranked, gold[q["question_id"]], depth)["reciprocal_rank"]
            if method.endswith("_rerank"):
                base = method.removesuffix("_rerank")
                pool = [p["passage_id"] for p in retrieval.retrieve(
                    q["question"], passages, vectors, embedder, k=candidates, method=base, bm25=bm25)]
                row["candidate_recall"] = retrieval.ranking_metrics(pool, gold[q["question_id"]], candidates)["recall"]
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(per_question):
    """Mean of each metric by split and method, with the number of questions."""
    metrics = [c for c in per_question.columns if "@" in c or c == "candidate_recall"]
    summary = per_question.groupby(["split", "method"], sort=False)[metrics].mean()
    summary.insert(0, "questions", per_question.groupby(["split", "method"], sort=False).size())
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", default="development", choices=("development", "test", "all"))
    parser.add_argument("--methods", nargs="+", default=list(retrieval.METHODS), choices=retrieval.METHODS)
    parser.add_argument("--candidates", type=int, default=retrieval.CANDIDATES,
                        help="passages the reranker reorders (default %(default)s)")
    parser.add_argument("--reranker", default=retrieval.RERANK_MODEL,
                        help="cross-encoder for the rerank methods (default %(default)s)")
    parser.add_argument("--dataset", default=paths.DEFAULT_DATASET)
    parser.add_argument("--labels", type=Path, default=labels.DEFAULT_PATH)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--out", type=Path, help="write per_question.csv and summary.csv here")
    args = parser.parse_args(argv)

    passages = utils.read_jsonl(paths.dataset_dir(args.dataset) / "passages.jsonl")
    questions = [q for q in utils.read_jsonl(args.questions) if args.split == "all" or q["split"] == args.split]
    gold = gold_by_question(labels.load(args.labels), questions, passages)
    if not gold:
        print("No questions with gold passages in this split.", file=sys.stderr)
        return 1
    embedder = retrieval.load_embedder()
    vectors, _ = retrieval.build_embeddings(passages, embedder, paths.dataset_dir(args.dataset) / "indexes")
    bm25 = retrieval.build_bm25(passages) if any(m in ("bm25", "hybrid", "hybrid_rerank") for m in args.methods) else None
    reranker = (retrieval.load_reranker(model=args.reranker)
                if any(m.endswith("_rerank") for m in args.methods) else None)
    per_question = evaluate(questions, passages, gold, vectors, embedder, args.methods, bm25, reranker,
                            args.candidates)
    summary = summarize(per_question)
    print(f"{len(gold)} questions with gold passages; {len(questions) - len(gold)} without (skipped).")
    print(summary.round(3).to_string())
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        per_question.to_csv(args.out / "per_question.csv", index=False)
        summary.to_csv(args.out / "summary.csv")
        print(f"Wrote {args.out / 'per_question.csv'} and {args.out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
