# Retrieval comparison

`python -m msai_qa.retrieval_eval --split all --methods dense hybrid hybrid_rerank --reranker BAAI/bge-reranker-v2-m3 --out evaluation/retrieval`
on the 26 questions with gold passages (8 development, 18 test), top 5 passages to the model:

| Split | Method | Recall@5 | nDCG@5 | Recall@10 | nDCG@10 | MRR@10 | Reranker pool recall@20 |
|---|---|---|---|---|---|---|---|
| development | dense | 0.719 | 0.574 | 0.875 | 0.635 | 0.542 | |
| development | hybrid | 0.802 | 0.733 | 0.938 | 0.796 | 0.766 | |
| development | hybrid_rerank | 0.760 | 0.720 | 0.896 | 0.777 | 0.762 | 1.000 |
| test | dense | 0.694 | 0.496 | 0.750 | 0.516 | 0.440 | |
| test | hybrid | 0.667 | 0.549 | 0.806 | 0.598 | 0.544 | |
| test | hybrid_rerank | 0.639 | 0.499 | 0.722 | 0.529 | 0.503 | 0.861 |

Hybrid (BGE and BM25 fused by reciprocal rank) was chosen on the development questions and
confirmed on the test questions for ranking (nDCG, MRR, recall@10); dense keeps a slightly
higher test recall@5 (0.694 against 0.667, one passage). Reranking the top 20 hybrid passages
with `bge-reranker-v2-m3` did not improve on hybrid. An earlier run with `bge-reranker-base`
was worse still (development MRR@10 0.588 with hybrid_rerank, test 0.419; before BM25 kept the
tokens "ms" and "ai"). `per_question.csv` has every question's scores.
