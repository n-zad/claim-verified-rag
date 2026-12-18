import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures import FakeNLI, FakeQwen  # noqa: E402
from msai_qa import experiment, generation, repair, utils  # noqa: E402

PASSAGE = {"passage_id": "p-1", "source_id": "catalog", "source_url": "https://catalog.sjsu.edu/program",
           "title": "Program", "context": "Complete six units unless approved otherwise.",
           "scope": "regular_session", "catalog_year": None}
QUESTIONS = [{"question_id": "q1", "question": "How many units?", "split": "test"},
             {"question_id": "q2", "question": "Which grades count?", "split": "test"}]
CONFIG = {"top_k": 1, "entailment": 0.8, "contradiction": 0.2, "index": {"passage_ids": ["p-1"]},
          "decodings": list(generation.DECODINGS), "model": {"model": "fixture"}, "judge_model": None,
          "nli": {"revision": "fixture"}, "answer_prompt": "answer", "judge_prompt": "judge"}


class Session(FakeQwen):
    """FakeQwen whose calls numbered in `fail` raise, as a request over the quota does."""

    def __init__(self, fail=()):
        super().__init__()
        self.identity = {"model": "fixture"}
        self.fail = set(fail)

    def complete(self, messages, **kwargs):
        if self.calls + 1 in self.fail:
            self.calls += 1
            raise RuntimeError("Gemini request failed (429): RESOURCE_EXHAUSTED")
        return super().complete(messages, **kwargs)


class NLI(FakeNLI):
    identity = {"model": "fixture", "revision": "fixture"}


def make_run(root, session):
    run_dir = Path(root) / "run"
    utils.write_json(run_dir / "run_config.json", {"run_name": "run", "config": CONFIG})
    utils.write_jsonl(run_dir / "data/questions.jsonl", QUESTIONS)
    with patch.object(experiment.retrieval, "retrieve", return_value=[{**PASSAGE, "score": 0.9}]), \
            patch("builtins.print"):
        experiment.run_comparison(QUESTIONS, [PASSAGE], None, None, session, NLI(), "answer", "judge",
                                  CONFIG, run_dir / "results")
    return run_dir


class RepairTests(unittest.TestCase):
    def test_redoes_failed_draft_and_failed_judge_check_only(self):
        with tempfile.TemporaryDirectory() as root:
            # Calls: q1 greedy draft 1, judge 2; sampled-42 draft 3, judge 4; sampled-7 draft 5
            # (fails, so no judge call); sampled-1234 draft 6, judge 7 (fails).
            run_dir = make_run(root, Session(fail={5, 7}))
            before = repair.load(run_dir)
            todo = [(kind, d["question_id"], generation.decoding_name(d["decoding"]))
                    for kind, d in repair.plan(before["drafts"], before["predictions"])]
            self.assertEqual(todo, [("draft", "q1", "sampled-7"), ("judge", "q1", "sampled-1234")])

            session = Session()
            records = repair.repair(run_dir, session, NLI(), log=lambda *_: None)
            self.assertEqual(session.calls, 3)  # one draft and its judge check, one judge check
            after = repair.load(run_dir)
            self.assertEqual(repair.plan(after["drafts"], after["predictions"]), [])
            self.assertEqual(len(after["drafts"]), 8)
            self.assertEqual(len(after["predictions"]), 24)
            self.assertEqual([p["draft_id"] for p in after["predictions"][::3]],
                             [d["draft_id"] for d in after["drafts"]])
            self.assertTrue(all(p["accepted"] for p in after["predictions"]))

            redrafted, rejudged = records
            self.assertNotEqual(redrafted["draft_id"], redrafted["failed_draft_id"])
            self.assertEqual(rejudged["draft_id"], rejudged["failed_draft_id"])
            nli = lambda run, draft_id: next(p for p in run["predictions"]
                                            if p["draft_id"] == draft_id and p["mode"] == "nli")
            self.assertEqual(nli(after, rejudged["draft_id"]), nli(before, rejudged["draft_id"]))
            self.assertEqual(len(utils.read_json(run_dir / "results/repairs.json")["repairs"]), 2)

            # Resuming the run reads every repaired checkpoint back, without a model call.
            idle = Session(fail=range(1, 100))
            with patch.object(experiment.retrieval, "retrieve", return_value=[{**PASSAGE, "score": 0.9}]), \
                    patch("builtins.print"):
                drafts, predictions = experiment.run_comparison(
                    QUESTIONS, [PASSAGE], None, None, idle, NLI(), "answer", "judge", CONFIG,
                    run_dir / "results")
            self.assertEqual(idle.calls, 0)
            self.assertEqual(drafts, after["drafts"])
            self.assertEqual(predictions, after["predictions"])

    def test_stops_without_saving_when_a_call_fails_again(self):
        with tempfile.TemporaryDirectory() as root:
            run_dir = make_run(root, Session(fail={5}))
            saved = (run_dir / "results/drafts.jsonl").read_text()
            with self.assertRaises(RuntimeError):
                repair.repair(run_dir, Session(fail={2}), NLI(), log=lambda *_: None)  # its judge check fails
            self.assertEqual((run_dir / "results/drafts.jsonl").read_text(), saved)
            self.assertFalse((run_dir / "results/repairs.json").exists())

    def test_rejudge_redoes_only_failed_verdicts(self):
        claims = [{"claim_id": c, "text": "Six units unless approved otherwise.", "citations": ["p-1"]}
                  for c in ("c1", "c2")]
        draft = {"question_id": "q1", "draft_id": "d1", "split": "test", "question": "How many units?",
                 "answer": {"abstain": False, "claims": claims}, "evidence": [PASSAGE], "retrieved": [PASSAGE]}
        kept = {"claim_id": "c2", "status": "ok", "label": "supported", "reason": "Stored.", "completion": None}
        failed = {"claim_id": "c1", "status": "error", "label": None, "reason": None, "error": "429",
                  "error_type": "inference_error", "completion": None}
        timing = {"decoding": "greedy", "retrieval_seconds": 1.0, "generation_seconds": 2.0}
        predictions = [{"mode": "nli", "draft_id": "d1"},
                       {"mode": "llm_judge", "draft_id": "d1", "details": [failed, kept], **timing}]
        session = Session()
        new = repair.rejudge({"config": CONFIG}, draft, predictions, session)
        self.assertEqual(session.calls, 1)
        self.assertIs(new[0], predictions[0])
        self.assertEqual([v["claim_id"] for v in new[1]["details"]], ["c1", "c2"])
        self.assertEqual(new[1]["details"][0]["status"], "ok")
        self.assertIs(new[1]["details"][1], kept)
        self.assertTrue(new[1]["accepted"])

    def test_keeps_answers_the_model_returned(self):
        self.assertFalse(repair.failed_draft({"generation": {"text": "not json"}, "generation_error": "Invalid"}))
        self.assertFalse(repair.failed_draft({"generation": None, "generation_error": repair.NO_EVIDENCE}))
        self.assertTrue(repair.failed_draft({"generation": None, "generation_error": "Gemini request failed"}))
        self.assertEqual(repair.failed_verdicts([{"status": "error", "error_type": "invalid_output"}]), [])

    def test_refuses_another_model(self):
        with tempfile.TemporaryDirectory() as root:
            run_dir = make_run(root, Session(fail={5}))
            other = Session()
            other.identity = {"model": "other"}
            with self.assertRaises(ValueError):
                repair.repair(run_dir, other, NLI(), log=lambda *_: None)


if __name__ == "__main__":
    unittest.main()
