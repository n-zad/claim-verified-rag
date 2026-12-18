"""Run health checks on saved run output; no models."""

import contextlib
import copy
import io
import json
import unittest

from fixtures import CLAIM, make_run, temporary_workspace

from msai_qa import generation, run_checks, utils

def statuses(tables):
    return dict(zip(tables["checks"]["check"], tables["checks"]["status"]))


class RunCheckTests(unittest.TestCase):
    def test_a_clean_run_passes(self):
        tables = run_checks.run_checks(*make_run())
        self.assertEqual(run_checks.overall_status(tables["checks"]), "ok")
        self.assertEqual(statuses(tables)["structure"], "ok")
        self.assertEqual(len(tables["drafts"]), 8)
        self.assertTrue(tables["nli_rejections"].empty)
        variety = tables["seed_variety"].set_index("question_id")
        self.assertEqual((variety.loc["q1", "distinct_answers"], variety.loc["q1", "sampled_equal_to_greedy"]), (1, 3))
        self.assertEqual(tables["checks"].set_index("check").loc["identical_drafts_across_decodings", "value"], "2/2")

    def test_labels_and_source_mentions_in_claims_warn(self):
        drafts, predictions = make_run(claim=CLAIM[:-1] + ", according to the catalog.",
                                       raw=CLAIM[:-1] + ", according to the catalog [1].")
        tables = run_checks.run_checks(drafts, predictions)
        found = statuses(tables)
        self.assertEqual((found["excerpt_labels_in_claim_text"], found["source_mentions_in_claims"]), ("warn", "warn"))
        self.assertEqual(run_checks.overall_status(tables["checks"]), "warn")
        row = tables["drafts"].iloc[0]
        self.assertEqual((row["text_labels"], row["source_mentions"]), (1, 1))
        self.assertIn("according to the catalog", row["source_mention_examples"][0])
        # A claim that merely names a policy is matched too: the check warns, it does not fail.
        self.assertTrue(run_checks.SOURCE_MENTION.search("Complete all requirements as outlined in the policy."))
        self.assertFalse(run_checks.SOURCE_MENTION.search(CLAIM))

    def test_generation_errors_warn_then_fail(self):
        names = [generation.decoding_name(d) for d in generation.DECODINGS]
        one = run_checks.run_checks(*make_run(errors={("q1", names[0])}))
        self.assertEqual(statuses(one)["generation_errors"], "warn")
        self.assertEqual(one["checks"].set_index("check").loc["abstentions", "value"], "1/8")
        many = run_checks.run_checks(*make_run(errors={("q1", n) for n in names}))
        self.assertEqual(statuses(many)["generation_errors"], "fail")
        self.assertEqual(run_checks.overall_status(many["checks"]), "fail")

    def test_long_answers_and_multi_sentence_claims_are_reported(self):
        drafts, predictions = make_run(claim=CLAIM + " Students may petition for an exception.")
        many = copy.deepcopy(drafts[0]["answer"]["claims"][0])
        drafts[0]["answer"]["claims"] = [{**many, "claim_id": f"c{i}"} for i in range(1, 11)]
        for p in predictions[:3]:
            p.update(accepted=False, answer=generation.ABSTENTION) if p["mode"] != "standard" else \
                p.update(answer=generation.render_answer(drafts[0]["answer"]))
        tables = run_checks.run_checks(drafts, predictions)
        checks = tables["checks"].set_index("check")
        self.assertEqual(checks.loc["claims_per_answer", "status"], "warn")
        self.assertIn("max 10", checks.loc["claims_per_answer", "value"])
        self.assertEqual(checks.loc["multi_sentence_claims", "value"], "8/8")

    def test_nli_rejections_list_each_failing_sentence_and_window(self):
        drafts, predictions = make_run(decodings=[generation.GREEDY], nli_entailment=0.1)
        nli = next(p for p in predictions if p["mode"] == "nli" and p["question_id"] == "q1")
        nli["details"].append({**nli["details"][0], "sentence": 2, "hypothesis": "A passing sentence.",
                               "pairs": [{**nli["details"][0]["pairs"][0], "entailment": 0.99}]})
        rejections = run_checks.run_checks(drafts, predictions)["nli_rejections"]
        q1 = rejections[rejections["question_id"] == "q1"]
        self.assertEqual(q1[["sentence", "hypothesis", "entailment"]].values.tolist(), [[1, CLAIM, 0.1]])
        self.assertEqual(q1["window"].iloc[0], "Complete six units unless approved otherwise.")
        self.assertEqual(len(rejections), 2)  # one failing sentence per question

    def test_baseline_shows_changed_evidence_and_decisions(self):
        baseline = dict(zip(("drafts", "predictions"), make_run(decodings=[generation.LEGACY_DECODING])))
        drafts, predictions = make_run(nli_entailment=0.1)
        drafts[0]["evidence"] = [{**drafts[0]["evidence"][0], "context": "Another passage."}]
        tables = run_checks.run_checks(drafts, predictions, baseline)
        checks = tables["checks"].set_index("check")
        self.assertEqual(checks.loc["baseline_same_evidence", "status"], "warn")
        self.assertIn("q1", checks.loc["baseline_same_evidence", "detail"])
        self.assertEqual(checks.loc["baseline_decision_changes", "value"], "2/6")  # sampled-42 NLI, both questions
        compared = tables["baseline"].set_index(["question_id", "decoding"])
        self.assertEqual(len(compared), 8)
        self.assertEqual((compared.loc[("q1", "sampled-42"), "nli_before"], compared.loc[("q1", "sampled-42"), "nli_after"]),
                         (True, False))
        self.assertFalse(compared.loc[("q1", "greedy"), "in_baseline"])

    def test_invalid_structure_fails(self):
        drafts, predictions = make_run()
        tables = run_checks.run_checks(drafts, predictions[1:])  # a draft missing its standard prediction
        self.assertEqual(statuses(tables)["structure"], "fail")

    def test_command_reads_a_run_folder_and_exits_on_failure(self):
        names = [generation.decoding_name(d) for d in generation.DECODINGS]
        with temporary_workspace() as root:
            for folder, run in (("good", make_run()), ("bad", make_run(errors={("q1", n) for n in names}))):
                utils.write_json(root / folder / "run_config.json", {"run_name": folder})
                for name, records in (("data/questions.jsonl", []), ("data/selected_passages.jsonl", []),
                                      ("results/drafts.jsonl", run[0]), ("results/predictions.jsonl", run[1])):
                    utils.write_jsonl(root / folder / name, records)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(run_checks.main([str(root / "good"), "--baseline", str(root / "good"), "--save"]), 0)
                self.assertEqual(run_checks.main([str(root / "bad")]), 1)
            self.assertIn("Overall: fail", out.getvalue())
            saved = next((root / "good/results").glob("analysis-*"))
            self.assertEqual(sorted(p.name for p in saved.iterdir()),
                             ["run_checks.csv", "run_checks_baseline.csv", "run_checks_drafts.csv",
                              "run_checks_nli_rejections.csv", "run_checks_seed_variety.csv"])


if __name__ == "__main__":
    unittest.main()
