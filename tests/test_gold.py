"""Gold passages merged from a run-independent file into the label dataset."""

import contextlib
import copy
import io
import json
import unittest

from fixtures import make_run, temporary_workspace

from msai_qa import labels, utils

PASSAGES = [
    {"passage_id": "p-1", "title": "Program", "context": "Complete six units unless approved otherwise."},
    {"passage_id": "p-2", "title": "Catalog", "context": "Program Prerequisites: CMPE 126 and CMPE 138."},
    {"passage_id": "p-3", "title": "Guide", "context": "A university-wide page about candidacy."},
]


def labeled_store():
    """q1 and q2 of the fixture run with question labels from review, but no gold passages."""
    drafts, _ = make_run()
    store = labels.empty()
    template = labels.review_template(store, drafts, PASSAGES)
    template["reviewer"] = "Reviewer"
    for entry in template["questions"]:
        entry["expected_behavior"] = "answer"
    labels.merge_review(store, template, drafts, PASSAGES)
    return store, drafts


def gold_file(**gold_ids):
    return {"reviewer": "Gold reviewer",
            "questions": [{"question_id": qid, "gold_passage_ids": ids} for qid, ids in gold_ids.items()]}


def stored(store, question_id):
    return next(q for q in store["questions"] if q["question_id"] == question_id)


class GoldTests(unittest.TestCase):
    def test_gold_fills_stored_questions_and_reaches_runs_by_passage_text(self):
        store, drafts = labeled_store()
        changes = labels.merge_gold(store, gold_file(q1=["p-2", "p-2"], q2=[]), PASSAGES)
        self.assertEqual((changes["updated"], changes["conflicts"]), (2, []))
        self.assertEqual(changes["questions"], {"q1": "filled in", "q2": "filled in"})
        q1 = stored(store, "q1")
        self.assertEqual([r["passage_id"] for r in q1["gold_passages"]], ["p-2"])  # duplicates dropped
        self.assertEqual((q1["expected_behavior"], q1["reviewer"]), ("answer", "Gold reviewer, Reviewer"))
        self.assertEqual(stored(store, "q2")["gold_passages"], [])
        # A later run's corpus renames the passage; analysis still finds it by its text.
        renamed = [{**p, "passage_id": "p-new-" + p["passage_id"]} for p in PASSAGES]
        annotations = labels.annotations_for_run(store, drafts, renamed)
        self.assertEqual(annotations[0]["gold_passage_ids"], ["p-new-p-2"])
        # Naming the same passages under their new IDs changes nothing.
        again = labels.merge_gold(store, gold_file(q1=["p-new-p-2"]), renamed)
        self.assertEqual((again["questions"], again["conflicts"]), ({"q1": "unchanged"}, []))

    def test_a_different_set_is_a_conflict_until_replaced(self):
        store, _ = labeled_store()
        labels.merge_gold(store, gold_file(q1=["p-2"]), PASSAGES)
        before = labels.dumps(store)
        changes = labels.merge_gold(store, gold_file(q1=["p-1", "p-2"], q2=["p-1"]), PASSAGES)
        self.assertEqual(changes["conflicts"], ["questions: 'q1': gold_passages stored ['p-2'], filled ['p-1', 'p-2']"])
        self.assertEqual(labels.dumps(store), before)  # q2's fill-in is not merged either
        replaced = labels.merge_gold(store, gold_file(q1=["p-1", "p-2"], q2=["p-1"]), PASSAGES, replace=True)
        self.assertEqual(replaced["questions"], {"q1": "replaced", "q2": "filled in"})
        self.assertEqual(labels.merge_gold(store, gold_file(q1=["p-2", "p-1"]), PASSAGES)["questions"], {"q1": "unchanged"})
        self.assertEqual(labels.merge_gold(store, gold_file(q1=None), PASSAGES)["questions"], {"q1": "skipped"})

    def test_new_questions_need_their_text_and_text_must_match(self):
        store, _ = labeled_store()
        new = {"reviewer": "R", "questions": [{"question_id": "dev-006", "gold_passage_ids": ["p-2"],
                                                "question": "What prerequisites are listed?", "gold_notes": "Not retrieved."}]}
        self.assertEqual(labels.merge_gold(store, new, PASSAGES)["questions"], {"dev-006": "added"})
        entry = stored(store, "dev-006")
        self.assertEqual((entry["expected_behavior"], entry["gold_notes"], entry["split"]),
                         (None, "Not retrieved.", "development"))
        cases = (({"question_id": "dev-099", "gold_passage_ids": []}, "no labels exist"),
                 ({"question_id": "q1", "question": "Changed text?", "gold_passage_ids": []}, "other text"),
                 ({"question_id": "q1", "gold_passage_ids": ["p-missing"]}, "not in the corpus: q1: p-missing"),
                 ({"question_id": "q1", "gold_passage_ids": "p-1"}, "list of passage IDs"))
        for entry, message in cases:
            with self.assertRaisesRegex(ValueError, message):
                labels.merge_gold(copy.deepcopy(store), {"reviewer": "R", "questions": [entry]}, PASSAGES)
        with self.assertRaisesRegex(ValueError, "reviewer"):
            labels.merge_gold(store, {"reviewer": " ", "questions": []}, PASSAGES)
        with self.assertRaisesRegex(ValueError, "review file, not a gold file"):
            labels.merge_gold(store, {"kind": "review", "reviewer": "R", "questions": []}, PASSAGES)
        with self.assertRaisesRegex(ValueError, "listed twice"):
            labels.merge_gold(store, gold_file(q1=[]) | {"questions": gold_file(q1=[])["questions"] * 2}, PASSAGES)
        changed = {"reviewer": "R", "questions": [{"question_id": "q1", "question": "Changed text?", "gold_passage_ids": []}]}
        self.assertEqual(labels.merge_gold(store, changed, PASSAGES, new_text=True)["questions"], {"q1": "added"})
        with self.assertRaisesRegex(ValueError, "labels exist for 2 texts"):
            labels.merge_gold(store, gold_file(q1=[]), PASSAGES)

    def test_gold_files_set_expected_behavior_and_new_test_questions(self):
        store, _ = labeled_store()  # q1 and q2 expect an answer
        changes = labels.merge_gold(store, {"reviewer": "R", "questions": [
            {"question_id": "q2", "expected_behavior": "abstain"},
            {"question_id": "test-001", "question": "Is a comprehensive examination required?",
             "split": "test", "expected_behavior": "abstain", "gold_passage_ids": []},
            {"question_id": "test-002", "question": "How many elective units are required?",
             "split": "test", "expected_behavior": "answer"}]}, PASSAGES)
        self.assertEqual(changes["conflicts"], ["questions: 'q2': expected_behavior stored 'answer', filled 'abstain'"])
        replaced = labels.merge_gold(store, {"reviewer": "R", "questions": [
            {"question_id": "q2", "expected_behavior": "abstain"},
            {"question_id": "test-001", "question": "Is a comprehensive examination required?",
             "split": "test", "expected_behavior": "abstain", "gold_passage_ids": []},
            {"question_id": "test-002", "question": "How many elective units are required?",
             "split": "test", "expected_behavior": "answer"}]}, PASSAGES, replace=True)
        self.assertEqual(replaced["questions"], {"q2": "replaced", "test-001": "added", "test-002": "added"})
        self.assertEqual(stored(store, "q2")["expected_behavior"], "abstain")
        self.assertEqual(stored(store, "test-001")["split"], "test")
        self.assertIsNone(stored(store, "test-002")["gold_passages"])  # gold still to choose
        self.assertEqual(stored(store, "test-002")["expected_behavior"], "answer")
        # The template lists each question's split, including questions not yet labeled.
        template = labels.gold_template(store, PASSAGES, [
            {"question_id": "test-003", "question": "Can transfer courses count?", "split": "test"}])
        self.assertEqual({e["question_id"]: e["split"] for e in template["questions"]},
                         {"q1": "development", "q2": "development", "test-001": "test", "test-002": "test",
                          "test-003": "test"})
        for entry, message in (({"question_id": "q1", "expected_behavior": "maybe"}, "answer, abstain, or null"),
                               ({"question_id": "x-1", "question": "Q?", "split": "holdout",
                                 "gold_passage_ids": []}, "split must be")):
            with self.assertRaisesRegex(ValueError, message):
                labels.merge_gold(copy.deepcopy(store), {"reviewer": "R", "questions": [entry]}, PASSAGES)

    def test_template_lists_stored_gold_and_flags_passages_that_left_the_corpus(self):
        store, _ = labeled_store()
        labels.merge_gold(store, gold_file(q1=["p-2"]), PASSAGES)
        made = labels.gold_template(store, PASSAGES, [{"question_id": "q3", "question": "New?", "split": "development"}])
        rows = {e["question_id"]: e for e in made["questions"]}
        self.assertEqual(list(rows), ["q1", "q2", "q3"])
        self.assertEqual(rows["q1"]["gold_passage_ids"], ["p-2"])
        self.assertTrue(rows["q1"]["gold_preview"][0].startswith("p-2: Program Prerequisites"))
        self.assertEqual((rows["q2"]["gold_passage_ids"], rows["q3"]["gold_passage_ids"]), (None, None))
        rebuilt = [p for p in PASSAGES if p["passage_id"] != "p-2"]
        stale = {e["question_id"]: e for e in labels.gold_template(store, rebuilt)["questions"]}["q1"]
        self.assertEqual((stale["gold_passage_ids"], stale["stale_gold"][0]["passage_id"]), (None, "p-2"))
        # A clean file lists every question with no stored gold; left null, it changes nothing.
        clean = labels.gold_template(store, rebuilt, clean=True)
        self.assertEqual([(e["question_id"], e["gold_passage_ids"], e["gold_preview"]) for e in clean["questions"]],
                         [("q1", None, []), ("q2", None, [])])
        self.assertNotIn("stale_gold", clean["questions"][0])
        self.assertIn("--replace", clean["instructions"])
        clean["reviewer"] = "R"
        # A clean file keeps each stored expected behavior, so merging it untouched changes nothing.
        self.assertEqual(labels.merge_gold(store, clean, PASSAGES)["questions"], {"q1": "unchanged", "q2": "unchanged"})
        # The unchanged template merges as no change.
        made["reviewer"] = "R"
        made["questions"] = [rows["q1"], rows["q2"]]
        self.assertEqual(labels.merge_gold(store, made, PASSAGES)["questions"], {"q1": "unchanged", "q2": "unchanged"})

    def test_refresh_points_stored_passages_at_the_current_corpus(self):
        store, drafts = labeled_store()
        review = labels.review_template(store, drafts, PASSAGES)
        review["reviewer"] = "R"
        for entry in review["questions"]:
            entry["evidence_sufficient"] = True
            for answer in entry["answers"]:
                for claim in answer["claims"]:
                    claim["label"] = "supported"
        labels.merge_review(store, review, drafts, PASSAGES)
        labels.merge_gold(store, gold_file(q1=["p-1"]), PASSAGES)
        store["evidence"][0]["passages"].append(dict(store["evidence"][0]["passages"][0], passage_id="p-copy"))
        rebuilt = [{**p, "passage_id": "p-new-" + p["passage_id"], "title": p["title"] + " (2027)"} for p in PASSAGES]
        before = labels.coverage(store, drafts)
        updated, absent = labels.refresh_passage_ids(store, rebuilt)
        refs = [r for owner, field in labels._ref_lists(store) for r in owner[field]]
        self.assertEqual({r["passage_id"] for r in refs}, {"p-new-p-1"})
        self.assertEqual({r["title"] for r in refs}, {"Program (2027)"})
        self.assertEqual(len(store["evidence"][0]["passages"]), 1)  # the copy of the same text is dropped
        self.assertEqual((updated, absent), (len(refs) + 1, 0))
        self.assertEqual(labels.coverage(store, drafts), before)  # matching is by text, so nothing changes
        self.assertEqual(labels.refresh_passage_ids(store, rebuilt), (0, 0))
        self.assertEqual(labels.refresh_passage_ids(store, PASSAGES[1:]), (0, len(refs)))  # text left the corpus

    def test_command_writes_a_template_checks_and_merges(self):
        store, _ = labeled_store()
        with temporary_workspace() as root:
            corpus, labels_path, gold_path = root / "passages.jsonl", root / "labels.json", root / "gold.json"
            utils.write_jsonl(corpus, PASSAGES)
            labels_path.write_text(labels.dumps(store))
            common = ["--labels", str(labels_path), "--corpus", str(corpus)]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(labels.main(["--gold", str(gold_path)] + common), 0)
                self.assertEqual(labels.main(["--gold", str(gold_path)] + common), 1)  # no overwrite
                self.assertEqual(labels.main(["--gold", str(root / "clean.json"), "--clean"] + common), 0)
                self.assertIsNone(json.loads((root / "clean.json").read_text())["questions"][0]["gold_passage_ids"])
                filled = json.loads(gold_path.read_text())
                self.assertEqual(filled["kind"], "gold")
                filled["reviewer"] = "R"
                filled["questions"][0]["gold_passage_ids"] = ["p-2"]
                gold_path.write_text(json.dumps(filled))
                self.assertEqual(labels.main(["--merge", str(gold_path), "--check"] + common), 0)
                self.assertEqual(labels_path.read_text(), labels.dumps(store))
                self.assertEqual(labels.main(["--merge", str(gold_path)] + common), 0)
                renamed = [{**p, "passage_id": "p-new-" + p["passage_id"]} for p in PASSAGES]
                utils.write_jsonl(corpus, renamed)
                self.assertEqual(labels.main(["--refresh", "--check"] + common), 0)
                self.assertIn("p-2", labels_path.read_text())
                self.assertEqual(labels.main(["--refresh"] + common), 0)
                self.assertIn("p-new-p-2", labels_path.read_text())
                utils.write_jsonl(corpus, PASSAGES)
                self.assertEqual(labels.main(["--refresh"] + common), 0)
                filled["questions"][0]["gold_passage_ids"] = ["p-1"]
                gold_path.write_text(json.dumps(filled))
                self.assertEqual(labels.main(["--merge", str(gold_path)] + common), 1)
            self.assertIn("Check only", out.getvalue())
            self.assertIn("q1: filled in", out.getvalue())
            self.assertIn("Check only: Passage IDs:", out.getvalue())
            self.assertIn("Not merged", out.getvalue())
            self.assertEqual([r["passage_id"] for r in stored(labels.parse(labels_path.read_text()), "q1")["gold_passages"]],
                             ["p-2"])



class QuestionSetTests(unittest.TestCase):
    def test_question_set_is_valid_and_matches_the_label_dataset(self):
        from fixtures import PROJECT
        from msai_qa import experiment
        questions = utils.read_jsonl(PROJECT / "evaluation/datasets/questions.jsonl")
        experiment.validate_questions(questions)
        self.assertTrue(all(isinstance(q.get("category"), str) and q["category"] for q in questions))
        store = labels.load(labels.DEFAULT_PATH)
        texts = {q["question_id"]: (q["question"], q["split"]) for q in store["questions"]}
        for q in questions:  # labels are keyed by question text, so a reworded question loses them
            if q["question_id"] in texts:
                self.assertEqual(texts[q["question_id"]], (q["question"], q["split"]), q["question_id"])


if __name__ == "__main__":
    unittest.main()
