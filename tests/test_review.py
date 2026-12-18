"""The label dataset (matching by content across runs) and the review files that fill it."""

import contextlib
import copy
import io
import json
import unittest

from fixtures import CLAIM, make_run, stored_modes, temporary_workspace

from msai_qa import analysis, generation, labels, utils


def corpus(drafts):
    return list({p["passage_id"]: p for d in drafts for p in d["evidence"]}.values())


def fill(template, reviewer="Human reviewer", label="supported"):
    template = copy.deepcopy(template)
    template["reviewer"] = reviewer
    for entry in template["questions"]:
        entry.update(expected_behavior="answer", gold_passage_ids=[entry["evidence"][0]["passage_id"]],
                     evidence_sufficient=True)
        for answer in entry["answers"]:
            answer["draft_correct"] = True
            for claim in answer["claims"]:
                claim["label"] = label
    return template


def labeled_store(drafts):
    store = labels.empty()
    changes = labels.merge_review(store, fill(labels.review_template(store, drafts, corpus(drafts))), drafts, corpus(drafts))
    assert not changes["conflicts"]
    return store


def rerun(drafts, rename=None):
    """The same content as a later run: new draft IDs, optionally renamed passage IDs."""
    drafts = copy.deepcopy(drafts)
    for d in drafts:
        d["draft_id"] += "-rerun"
        if rename:
            for p in d["evidence"]:
                p["passage_id"] = rename.get(p["passage_id"], p["passage_id"])
            for c in d["answer"]["claims"]:
                c["citations"] = [rename.get(r, r) for r in c["citations"]]
    return drafts


class LabelDatasetTests(unittest.TestCase):
    def test_review_lists_each_distinct_answer_once(self):
        drafts, _ = make_run()
        drafts[5]["answer"]["claims"][0]["text"] = "Nine units are required."  # q2, sampled-42
        template = labels.review_template(labels.empty(), drafts, corpus(drafts))
        answers = [(a["answer_id"], a["decodings"]) for e in template["questions"] for a in e["answers"]]
        self.assertEqual(answers, [("q1-a1", ["greedy", "sampled-42", "sampled-7", "sampled-1234"]),
                                   ("q2-a1", ["greedy", "sampled-7", "sampled-1234"]), ("q2-a2", ["sampled-42"])])
        entry = template["questions"][0]
        self.assertEqual((entry["expected_behavior"], entry["gold_passage_ids"], entry["evidence_sufficient"]),
                         (None, None, None))
        self.assertEqual(entry["evidence"], [{"number": 1, "passage_id": "p-1", "title": "Program"}])
        self.assertEqual(entry["answers"][0]["claims"][0]["cited_excerpts"], [1])

    def test_merged_labels_label_every_matching_draft_for_analysis(self):
        drafts, predictions = make_run()
        store = labeled_store(drafts)
        self.assertEqual({k: len(v) for k, v in store.items() if k != "version"},
                         {"questions": 2, "evidence": 2, "answers": 2, "claims": 1})  # one claim, both questions
        annotations = labels.annotations_for_run(store, drafts, corpus(drafts))
        self.assertEqual(len(annotations), 8)
        self.assertEqual(annotations[0]["gold_passage_ids"], ["p-1"])
        result = analysis.analyze(drafts, predictions, annotations, bootstrap_samples=10)
        self.assertEqual(int(stored_modes(result["metrics"])["labeled"].sum()), 24)
        self.assertEqual(labels.coverage(store, drafts)["full"], 8)
        self.assertEqual(labels.parse(labels.dumps(store)), json.loads(labels.dumps(store)))

    def test_labels_carry_over_to_later_runs_with_the_same_content(self):
        drafts, _ = make_run()
        store = labeled_store(drafts)
        later = rerun(drafts, rename={"p-1": "p-renamed"})  # a rebuilt corpus renames passages
        annotations = labels.annotations_for_run(store, later, corpus(later))
        self.assertEqual(len(annotations), 8)
        self.assertEqual(annotations[0]["gold_passage_ids"], ["p-renamed"])
        self.assertEqual(labels.review_template(store, later, corpus(later))["questions"], [])

    def test_changed_content_needs_new_labels_for_only_what_changed(self):
        drafts, _ = make_run()
        store = labeled_store(drafts)
        later = rerun(drafts)
        later[0]["answer"]["claims"][0]["text"] = "Nine units are required."  # q1 greedy
        self.assertEqual(labels.coverage(store, later)["full"], 7)
        template = labels.review_template(store, later, corpus(later))
        entry = template["questions"][0]
        self.assertEqual([a["decodings"] for a in entry["answers"]], [["greedy"]])
        self.assertEqual((entry["expected_behavior"], entry["evidence_sufficient"]), ("answer", True))  # prefilled
        self.assertIsNone(entry["answers"][0]["claims"][0]["label"])
        # A changed question text, or changed text of a cited passage, also needs new labels.
        edited = rerun(drafts)
        for d in edited[:4]:
            d["question"] = "How many units does the program require?"
        self.assertEqual(labels.missing(edited[0], labels.index(store)), ["question"])
        moved = rerun(drafts)
        for d in moved[:4]:
            d["evidence"] = [{**d["evidence"][0], "context": "Complete nine units."}]
        self.assertEqual(labels.missing(moved[0], labels.index(store)), ["evidence", "answer", "c1"])
        # Gold passages whose text left the corpus are unknown for that run; other labels still apply.
        rebuilt = [{**p, "context": "Rewritten passage."} for p in corpus(drafts)]
        annotations = labels.annotations_for_run(store, rerun(drafts), rebuilt)
        self.assertEqual({a["gold_passage_ids"] for a in annotations}, {None})
        self.assertEqual({a["expected_behavior"] for a in annotations}, {"answer"})

    def test_partial_labels_are_kept_matched_and_completed_later(self):
        drafts, predictions = make_run()
        store = labels.empty()
        template = labels.review_template(store, drafts, corpus(drafts))
        template["reviewer"] = "First reviewer"
        template["questions"][0]["answers"][0]["claims"][0]["label"] = "supported"  # q1's claim only
        template["questions"][1]["expected_behavior"] = "abstain"  # q2's behavior only
        changes = labels.merge_review(store, template, drafts, corpus(drafts))
        self.assertEqual((changes["added"], changes["conflicts"]), (2, []))
        self.assertIsNone(store["questions"][0]["gold_passages"])  # not labeled, unlike []
        annotations = labels.annotations_for_run(store, drafts, corpus(drafts))
        self.assertEqual(len(annotations), 8)  # the claim is shared by both questions' answers
        q2 = next(a for a in annotations if a["question_id"] == "q2")
        self.assertEqual((q2["expected_behavior"], q2["draft_correct"], q2["gold_passage_ids"]), ("abstain", None, None))
        self.assertEqual(labels.coverage(store, drafts), {"drafts": 8, "any": 8, "full": 0, "expected_behavior": 4,
                                                          "gold_passages": 0, "evidence": 0, "answer": 0, "claims": 8})
        metrics = stored_modes(analysis.analyze(drafts, predictions, annotations, bootstrap_samples=10)["metrics"])
        self.assertTrue(metrics["false_rejection"].notna().all() and metrics["selective_accuracy"].isna().all())
        # The next review keeps what is stored and asks for the rest; filling it in is no conflict.
        later = labels.review_template(store, drafts, corpus(drafts))
        self.assertEqual(later["questions"][1]["expected_behavior"], "abstain")
        self.assertIsNone(later["questions"][1]["gold_passage_ids"])
        later["reviewer"] = "Second reviewer"
        later["questions"][1]["gold_passage_ids"] = []  # no passage answers it
        changes = labels.merge_review(store, later, drafts, corpus(drafts))
        self.assertEqual((changes["added"], changes["updated"], changes["conflicts"]), (0, 1, []))
        q2_label = next(q for q in store["questions"] if q["question_id"] == "q2")
        self.assertEqual((q2_label["gold_passages"], q2_label["reviewer"]), ([], "First reviewer, Second reviewer"))
        self.assertEqual(labels.missing(drafts[4], labels.index(store)), ["evidence", "answer"])

    def test_merge_refuses_conflicts_and_bad_input(self):
        drafts, _ = make_run()
        store = labeled_store(drafts)
        before = labels.dumps(store)
        template = fill(labels.review_template(labels.empty(), drafts, corpus(drafts)), label="contradicted")
        changes = labels.merge_review(store, template, drafts, corpus(drafts))
        self.assertEqual(len(changes["conflicts"]), 1)
        self.assertIn(CLAIM, changes["conflicts"][0])
        self.assertEqual(labels.dumps(store), before)  # nothing merged
        replaced = labels.merge_review(store, template, drafts, corpus(drafts), replace=True)
        self.assertEqual((replaced["replaced"], replaced["conflicts"]), (1, []))
        self.assertEqual(store["claims"][0]["label"], "contradicted")
        blank = fill(labels.review_template(labels.empty(), drafts, corpus(drafts)), reviewer="")
        for change, message in ((lambda t: None, "reviewer"),
                                (lambda t: t["questions"][0]["answers"][0]["draft_ids"].append("other"), "another run"),
                                (lambda t: t["questions"][0]["answers"][0]["claims"][0].update(text="Edited."), "do not match"),
                                (lambda t: t["questions"][0]["answers"][0]["claims"][0].update(label="yes"), "label must be"),
                                (lambda t: t["questions"][0].update(gold_passage_ids=["p-missing"]), "not in this run")):
            broken = copy.deepcopy(blank)
            if message != "reviewer":
                broken["reviewer"] = "Human reviewer"
            change(broken)
            with self.assertRaisesRegex(ValueError, message):
                labels.merge_review(labels.empty(), broken, drafts, corpus(drafts))

    def test_sheet_shows_evidence_answers_and_existing_labels_but_no_gate_decisions(self):
        names = [generation.decoding_name(d) for d in generation.DECODINGS]
        drafts, _ = make_run(errors={("q2", names[1])})
        sheet = labels.review_sheet(labels.review_template(labels.empty(), drafts, corpus(drafts)), drafts, corpus(drafts))
        self.assertEqual(sheet.count("### Evidence"), 2)
        self.assertIn("Complete six units unless approved otherwise.", sheet)
        self.assertIn("### Answer q1-a1 (greedy, sampled-42, sampled-7, sampled-1234)", sheet)
        self.assertIn(f"- **c1** {CLAIM} [1]", sheet)
        self.assertIn("Abstained after a generation error: Invalid answer schema.", sheet)
        for word in ("accepted", "nli", "llm_judge", "llm judge", "gate", "entailment"):
            self.assertNotIn(word, sheet.lower())
        later = rerun(drafts)
        later[0]["answer"]["claims"].append({"claim_id": "c2", "text": "A petition is possible.", "citations": ["p-1"]})
        partial = labels.review_sheet(labels.review_template(labeled_store(drafts), later, corpus(later)), later, corpus(later))
        self.assertIn(f"{CLAIM} [1] *(labeled supported)*", partial)
        self.assertIn("Expected behavior: labeled answer", partial)

    def test_command_reviews_merges_and_analysis_reads_the_dataset(self):
        drafts, predictions = make_run()
        with temporary_workspace() as root:
            run_dir, labels_path = root / "run", root / "labels.json"
            corpus_path = run_dir / "data/selected_passages.jsonl"
            utils.write_json(run_dir / "run_config.json", {"run_name": "fixture"})
            for name, records in (("data/questions.jsonl", []), ("data/selected_passages.jsonl", corpus(drafts)),
                                  ("results/drafts.jsonl", drafts), ("results/predictions.jsonl", predictions)):
                utils.write_jsonl(run_dir / name, records)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(labels.main(["--review", str(run_dir), "--labels", str(labels_path)]), 0)
                template = json.loads((run_dir / "results/review_template.json").read_text())
                self.assertEqual(template["kind"], "review")
                (root / "filled.json").write_text(json.dumps(fill(template)))
                # The template names its run, so merging needs no run folder.
                self.assertEqual(labels.main(["--merge", str(root / "filled.json"), "--labels", str(labels_path), "--corpus", str(corpus_path)]), 0)
                conflict = fill(template, label="insufficient")
                (root / "conflict.json").write_text(json.dumps(conflict))
                self.assertEqual(labels.main(["--merge", str(root / "conflict.json"), "--labels", str(labels_path), "--corpus", str(corpus_path)]), 1)
                # A template without its run (written before templates named it) needs --run.
                del conflict["run_dir"], conflict["kind"]
                (root / "old.json").write_text(json.dumps(conflict))
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    labels.main(["--merge", str(root / "old.json"), "--labels", str(labels_path)])
                self.assertEqual(labels.main(["--merge", str(root / "old.json"), "--run", str(run_dir),
                                              "--labels", str(labels_path), "--replace", "--check",
                                              "--corpus", str(corpus_path)]), 0)
                # A template someone has started filling is not overwritten by a new review.
                (run_dir / "results/review_template.json").write_text(json.dumps(fill(template)))
                self.assertEqual(labels.main(["--review", str(run_dir), "--labels", str(labels_path)]), 1)
                self.assertEqual(labels.main(["--review", str(run_dir), "--labels", str(labels_path), "--force"]), 0)
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    labels.main(["--review", str(run_dir), "--replace"])  # --replace needs --merge
            self.assertIn("2 answers in 2 questions need labels", out.getvalue())
            self.assertIn("Human labels on 0 of 8 drafts (0 fully labeled)", out.getvalue())
            self.assertIn("Merged review file into", out.getvalue())
            self.assertIn("7 labels added, 0 fields filled in, 0 replaced", out.getvalue())
            self.assertIn("Check only", out.getvalue())
            self.assertIn("Passage IDs: 0 references updated", out.getvalue())
            self.assertIn("1 replaced", out.getvalue())
            self.assertIn("has a reviewer set", out.getvalue())
            self.assertIn("Human labels on 8 of 8 drafts (8 fully labeled)", out.getvalue())
            self.assertIn("Not merged", out.getvalue())
            self.assertTrue((run_dir / "results/review.md").is_file())
            self.assertEqual(analysis.load_run(run_dir)["annotations"], [])
            self.assertEqual(len(analysis.load_run(run_dir, labels_path=labels_path)["annotations"]), 8)
            utils.write_jsonl(run_dir / "results/annotations.jsonl", [])  # per-draft labels take precedence
            self.assertEqual(analysis.load_run(run_dir, labels_path=labels_path)["annotations"], [])


if __name__ == "__main__":
    unittest.main()
