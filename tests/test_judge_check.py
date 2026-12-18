"""Judge check: the hand-labeled cases parse, every case runs once per seed, and errors reject.

Run: python -m unittest discover -s tests
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msai_qa import generation, judge_check


def case(case_id, claim, expected, context="At least six units from the same specialization."):
    return {"case_id": case_id, "question": "What are the specialization rules?", "claim": claim,
            "citations": ["p-1"], "expected": expected, "note": "",
            "evidence": [{"passage_id": "p-1", "source_id": "requirements", "title": "Requirements",
                          "scope": "regular_session", "catalog_year": None,
                          "edition_applicability": "unverified", "pages": [], "context": context}]}


CASES = [case("true", "Six units from one specialization.", "supported"),
         case("changed", "Three units from one specialization.", "contradicted"),
         case("added", "Six units, all online.", "insufficient")]


class ScriptedJudge:
    """Labels each claim from a script; 'error' returns invalid JSON."""

    identity = {"model": "fixture"}

    def __init__(self, labels):
        self.labels, self.seeds = labels, []

    def complete(self, messages, seed=None, **kwargs):
        self.seeds.append(seed)
        label = self.labels[json.loads(messages[1]["content"])["claim"]]
        text = "not JSON" if label == "error" else json.dumps({"reason": "Scripted.", "label": label})
        return {"text": text, "seconds": 0.0, "finish_reason": "stop"}


class JudgeCheckTests(unittest.TestCase):
    def test_repository_cases_are_valid(self):
        cases = judge_check.load_cases()
        self.assertEqual(len(cases), 16)
        self.assertEqual({c["expected"] for c in cases}, set(judge_check.LABELS))
        wrong_citation = next(c for c in cases if c["case_id"] == "substitution-wrong-citation")
        self.assertNotIn("Substitution", wrong_citation["evidence"][0]["context"])
        by_id = {c["case_id"]: c for c in cases}
        self.assertNotIn("CMPE", by_id["core-courses-from-outcomes"]["evidence"][0]["context"])
        core = by_id["core-courses"]
        for course in ("CMPE 252", "CMPE 257", "ISE 201"):
            self.assertIn(course, core["claim"])
            self.assertIn(course, core["evidence"][0]["context"])

    def test_invalid_cases_are_rejected(self):
        text = lambda rows: "\n".join(json.dumps(r) for r in rows)
        judge_check.parse_cases(text(CASES))
        for rows in ([CASES[0], CASES[0]], [{**CASES[0], "expected": "partly"}],
                     [{**CASES[0], "citations": ["p-missing"]}], [{**CASES[0], "extra": 1}], []):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                judge_check.parse_cases(text(rows))

    def test_each_case_runs_once_per_seed_and_errors_count_as_rejections(self):
        judge = ScriptedJudge({"Six units from one specialization.": "error",
                               "Three units from one specialization.": "contradicted",
                               "Six units, all online.": "supported"})
        result = judge_check.run_check(CASES, judge, "Judge", seeds=(1, 2), log=lambda message: None)
        self.assertEqual(judge.seeds, [1, 2] * 3)
        summary = result["summary"]
        self.assertEqual((summary["judgments"], summary["correct"], summary["errors"]), (6, 2, 2))
        self.assertEqual((summary["false_acceptances"], summary["unsupported_judgments"]), (2, 4))
        self.assertEqual((summary["false_rejections"], summary["supported_judgments"]), (2, 2))
        self.assertEqual(summary["labels_by_expected"]["insufficient"]["supported"], 2)
        table = {row["case_id"]: row for row in judge_check.case_table(result)}
        self.assertEqual(table["true"]["labels"], ["error: invalid_output"] * 2)
        self.assertEqual(table["changed"]["correct"], 2)
        self.assertIn("False acceptances: 2/4", judge_check.report(result))
        self.assertNotIn("changed", judge_check.report(result, table=False))

    def test_saved_check_is_reused_only_with_the_same_identity(self):
        labels = {c["claim"]: c["expected"] for c in CASES}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "judge_check.json"
            first = ScriptedJudge(labels)
            judge_check.run_check(CASES, first, "Judge", seeds=(1,), path=path, log=lambda message: None)
            again = ScriptedJudge(labels)
            saved = judge_check.run_check(CASES, again, "Judge", seeds=(1,), path=path, log=lambda message: None)
            self.assertEqual(again.seeds, [])
            self.assertEqual(saved["summary"]["correct"], 3)
            judge_check.run_check(CASES, again, "Changed judge", seeds=(1,), path=path, log=lambda message: None)
            self.assertEqual(len(again.seeds), 3)

    def test_cli_loads_the_named_model_and_reports(self):
        judge = ScriptedJudge({c["claim"]: c["expected"] for c in CASES})
        with tempfile.TemporaryDirectory() as root:
            cases = Path(root) / "cases.jsonl"
            cases.write_text("\n".join(json.dumps(c) for c in CASES), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with patch.object(generation, "load_qwen", return_value=judge) as load, \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                judge_check.main(["--model", "Qwen3-8B", "--cases", str(cases), "--seeds", "7",
                                  "--output", str(Path(root) / "check.json")])
            load.assert_called_once_with(None, model="Qwen3-8B")
            self.assertTrue((Path(root) / "check.json").is_file())
        self.assertIn("Correct labels: 3/3", out.getvalue())
        self.assertIn("3/3: added", err.getvalue())


if __name__ == "__main__":
    unittest.main()
