"""Hybrid retrieval, reranking, ranking metrics, and the retrieval comparison; no model weights."""

import math
import unittest

from fixtures import FakeTokenizer

from msai_qa import labels, retrieval, retrieval_eval

PASSAGES = [{"passage_id": f"p-{i}", "context": text} for i, text in enumerate((
    "Total units required for the MS AI degree: 33 units.",
    "Elective courses: select 3 courses (9 units) from Area A and Area B.",
    "Transfer credit: at most 30 percent of program units may be transferred.",
    "Campus parking permits and shuttle schedules.",
))]


class ScriptedEmbedder:
    """Query vector [1, 0]; each passage's vector is given, so dense scores are its first value."""
    max_seq_length = 512
    tokenizer = FakeTokenizer()

    def __init__(self, dense):
        self.dense = dense

    def encode(self, texts, **kwargs):
        import numpy as np
        return np.array([[1.0, 0.0] for _ in texts])


class ScriptedReranker:
    """Scores passages by a fixed preference, recording what it was asked to score."""
    identity = {"model": "fixture-reranker", "revision": "x", "max_tokens": 512}

    def __init__(self, preference):
        self.preference, self.calls = preference, []

    def score(self, query, texts):
        self.calls.append(texts)
        return [self.preference.get(text, 0.0) for text in texts]


def vectors(dense):
    import numpy as np
    return np.array([[score, 0.0] for score in dense])


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        # Dense prefers the parking passage, then units; BM25 matches "elective units" in p-1 and p-0.
        self.dense = [0.6, 0.5, 0.1, 0.9]
        self.embedder = ScriptedEmbedder(self.dense)
        self.vectors = vectors(self.dense)
        self.bm25 = retrieval.build_bm25(PASSAGES)

    def ids(self, method, **kwargs):
        found = retrieval.retrieve("How many elective units?", PASSAGES, self.vectors, self.embedder,
                                   k=kwargs.pop("k", 4), method=method, bm25=self.bm25, **kwargs)
        return [p["passage_id"] for p in found], found

    def test_dense_bm25_and_their_reciprocal_rank_fusion(self):
        self.assertEqual(self.ids("dense")[0], ["p-3", "p-0", "p-1", "p-2"])
        bm25, found = self.ids("bm25")
        self.assertEqual(bm25[:2], ["p-1", "p-0"])  # "elective" and "units"; "units" alone
        self.assertNotIn("dense_score", found[0]["retrieval"])
        hybrid, found = self.ids("hybrid")
        # p-0 is 2nd in both rankings, p-1 3rd and 1st, p-3 1st and last: fusion favors p-1 and p-0.
        self.assertEqual(hybrid[:2], ["p-1", "p-0"])
        top = found[0]
        self.assertEqual((top["retrieval"]["dense_rank"], top["retrieval"]["bm25_rank"]), (3, 1))
        self.assertAlmostEqual(top["score"], 1 / 63 + 1 / 61)

    def test_rerank_reorders_only_the_candidate_pool(self):
        reranker = ScriptedReranker({PASSAGES[2]["context"]: 5.0, PASSAGES[0]["context"]: 1.0})
        ids, found = self.ids("dense_rerank", k=2, reranker=reranker, candidates=3)
        self.assertEqual(reranker.calls, [[PASSAGES[i]["context"] for i in (3, 0, 1)]])  # top 3 dense
        self.assertEqual(ids, ["p-0", "p-3"])  # p-2 was outside the pool, so the reranker never saw it
        self.assertEqual(found[0]["score"], 1.0)
        ids, _ = self.ids("hybrid_rerank", k=2, reranker=reranker, candidates=4)
        self.assertEqual(ids, ["p-2", "p-0"])

    def test_methods_need_their_indexes_and_identities_record_settings(self):
        with self.assertRaisesRegex(ValueError, "Unknown retrieval method"):
            self.ids("sparse")
        with self.assertRaisesRegex(ValueError, "BM25 index"):
            retrieval.retrieve("q", PASSAGES, self.vectors, self.embedder, method="hybrid")
        with self.assertRaisesRegex(ValueError, "reranker"):
            self.ids("hybrid_rerank")
        self.assertEqual(retrieval.retrieval_identity("dense"), {"method": "dense"})
        identity = retrieval.retrieval_identity("hybrid_rerank", ScriptedReranker({}), 20)
        self.assertEqual((identity["rrf_k"], identity["candidates"], identity["reranker"]["model"]),
                         (60, 20, "fixture-reranker"))
        with self.assertRaisesRegex(ValueError, "needs a reranker"):
            retrieval.retrieval_identity("dense_rerank")

    def test_tokenizer_keeps_domain_words_that_discovery_drops(self):
        from msai_qa import discovery
        self.assertEqual(retrieval.tokenize("The MS AI program's CR/NC courses"),
                         ["ms", "ai", "program", "cr", "nc", "course"])
        self.assertEqual(discovery.tokenize("The MS AI program's CR/NC courses"), ["cr", "nc", "course"])

    def test_ranking_metrics(self):
        metrics = retrieval.ranking_metrics(["a", "b", "c"], {"b"}, 3)
        self.assertEqual((metrics["recall"], metrics["reciprocal_rank"]), (1.0, 0.5))
        self.assertAlmostEqual(metrics["ndcg"], 1 / math.log2(3))
        two = retrieval.ranking_metrics(["b", "x", "c", "y"], ["b", "c"], 2)  # c falls past k
        self.assertEqual((two["recall"], two["reciprocal_rank"]), (0.5, 1.0))
        self.assertAlmostEqual(two["ndcg"], 1 / (1 + 1 / math.log2(3)))
        self.assertEqual(retrieval.ranking_metrics(["x"], ["b"], 5)["ndcg"], 0.0)
        with self.assertRaisesRegex(ValueError, "at least one gold"):
            retrieval.ranking_metrics(["a"], [], 5)


class RetrievalEvalTests(unittest.TestCase):
    def test_questions_with_gold_are_scored_by_method_and_split(self):
        store = labels.empty()
        questions = [{"question_id": "q1", "question": "How many elective units?", "split": "development"},
                     {"question_id": "q2", "question": "Is parking guaranteed?", "split": "test"},
                     {"question_id": "q3", "question": "Unlabeled?", "split": "test"}]
        for q, gold in (("q1", ["p-1"]), ("q2", [])):
            question = next(x for x in questions if x["question_id"] == q)
            labels.merge_gold(store, {"reviewer": "R", "questions": [
                {**question, "expected_behavior": "answer" if gold else "abstain", "gold_passage_ids": gold}]},
                PASSAGES)
        gold = retrieval_eval.gold_by_question(store, questions, PASSAGES)
        self.assertEqual(gold, {"q1": ["p-1"]})  # refused and unlabeled questions have no ranking
        dense = [0.6, 0.5, 0.1, 0.9]
        per_question = retrieval_eval.evaluate(questions, PASSAGES, gold, vectors(dense), ScriptedEmbedder(dense),
                                               ["dense", "hybrid", "hybrid_rerank"],
                                               retrieval.build_bm25(PASSAGES),
                                               ScriptedReranker({PASSAGES[1]["context"]: 9.0}), candidates=2)
        rows = per_question.set_index("method")
        self.assertEqual(rows.loc["dense", "mrr@10"], 1 / 3)
        self.assertEqual(rows.loc["hybrid", "mrr@10"], 1.0)
        self.assertEqual((rows.loc["hybrid_rerank", "candidate_recall"], rows.loc["hybrid_rerank", "recall@5"]),
                         (1.0, 1.0))
        summary = retrieval_eval.summarize(per_question)
        self.assertEqual(list(summary.index), [("development", m) for m in ("dense", "hybrid", "hybrid_rerank")])
        self.assertTrue((summary["questions"] == 1).all())


if __name__ == "__main__":
    unittest.main()
