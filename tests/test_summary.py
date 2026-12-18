"""Summary tables for the write-up: gate effects over questions.

Run: python -m unittest discover -s tests
"""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from msai_qa import summary  # noqa: E402


def row(question, mode, accepted, expected, correct=None, supported=None):
    return {"question_id": question, "mode": mode, "accepted": accepted, "expected_behavior": expected,
            "draft_correct": correct, "shown_supported": supported if accepted else None}


class GateEffectTests(unittest.TestCase):
    def results(self):
        return pd.DataFrame([
            # q1 should be answered: standard shows a correct, supported answer; the gate refuses it.
            row("q1", "standard", True, "answer", True, True), row("q1", "nli", False, "answer", True),
            # q2 should be refused: standard answers with an unsupported claim; the gate refuses.
            row("q2", "standard", True, "abstain", False, False), row("q2", "nli", False, "abstain", False),
            # q3: a partial claim-level answer has undefined correctness and is left out.
            row("q3", "standard", True, "answer", True, True), row("q3", "nli", True, "answer", None, True),
            row("q9", "standard", True, None, True, True), row("q9", "nli", True, None, True, True),
        ])

    def test_outcomes(self):
        outcomes = summary.draft_outcomes(self.results())
        self.assertNotIn("q9", set(outcomes["question_id"]))  # no expected behavior
        by = outcomes.set_index(["question_id", "mode"])
        self.assertEqual(by.loc[("q1", "standard"), "ok"], 1.0)
        self.assertEqual(by.loc[("q1", "nli"), "ok"], 0.0)
        self.assertEqual(by.loc[("q2", "nli"), "ok"], 1.0)
        self.assertTrue(pd.isna(by.loc[("q3", "nli"), "ok"]))
        self.assertEqual(by.loc[("q2", "standard"), "unsupported"], 1.0)

    def test_effects_pair_questions_and_bound_the_difference(self):
        effects = summary.gate_effects(self.results(), samples=500).set_index(["metric", "mode"])
        behavior = effects.loc[("correct_behavior", "nli")]
        self.assertEqual(behavior["questions"], 2)  # q3 is unpaired
        self.assertAlmostEqual(behavior["standard"], 0.5)
        self.assertAlmostEqual(behavior["gate"], 0.5)
        self.assertAlmostEqual(behavior["difference"], 0.0)
        self.assertLessEqual(behavior["ci_low"], 0.0)
        self.assertGreaterEqual(behavior["ci_high"], 0.0)
        unsupported = effects.loc[("unsupported_shown", "nli")]
        self.assertEqual(unsupported["questions"], 3)
        self.assertAlmostEqual(unsupported["difference"], -1 / 3)


if __name__ == "__main__":
    unittest.main()
