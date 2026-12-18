"""The Gemini backend (with a fake client: no network), helpful refusals, and a separate judge.

Run: python -m unittest discover -s tests
"""

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from msai_qa import analysis, experiment, gates, generation  # noqa: E402
from fixtures import FakeNLI, FakeQwen  # noqa: E402


class APIError(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


def response(text='{"abstain": true, "claims": []}', reason="STOP"):
    usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=12,
                            thoughts_token_count=None, total_token_count=112)
    return SimpleNamespace(text=text, usage_metadata=usage,
                           candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=reason))])


class FakeModels:
    """generate_content raises the queued errors in order, then returns the response."""

    def __init__(self, errors=(), reply=None):
        self.errors, self.reply, self.calls = list(errors), reply or response(), []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.errors:
            raise self.errors.pop(0)
        return self.reply


class ChatTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        return " ".join(m["content"] for m in messages)

    def encode(self, text, **kwargs):
        return text.split()


MESSAGES = [{"role": "system", "content": "Answer from the excerpts."},
            {"role": "user", "content": "QUESTION: How many units?"}]


def session(errors=(), reply=None, min_interval=0.0):
    models, sleeps = FakeModels(errors, reply), []
    gemini = generation.GeminiSession(client=SimpleNamespace(models=models), tokenizer=ChatTokenizer(),
                                      min_interval=min_interval, sleep=sleeps.append)
    return gemini, models, sleeps


class GeminiSessionTests(unittest.TestCase):
    def test_request_carries_system_instruction_json_and_minimal_thinking(self):
        gemini, models, _ = session()
        result = gemini.complete(MESSAGES, max_tokens=256, seed=7, temperature=0.7)
        call = models.calls[0]
        config = call["config"]
        self.assertEqual(call["model"], "gemini-3.5-flash-lite")
        self.assertEqual(call["contents"], "QUESTION: How many units?")
        self.assertEqual(config.system_instruction, "Answer from the excerpts.")
        self.assertEqual(config.response_mime_type, "application/json")
        self.assertEqual((config.max_output_tokens, config.seed, config.temperature), (256, 7, 0.7))
        self.assertEqual((config.top_p, config.top_k), (generation.SAMPLING["top_p"], generation.SAMPLING["top_k"]))
        self.assertEqual(str(config.thinking_config.thinking_level).split(".")[-1].upper(), "MINIMAL")
        self.assertEqual(result["text"], '{"abstain": true, "claims": []}')
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(result["usage"], {"prompt_tokens": 100, "completion_tokens": 12,
                                           "thoughts_tokens": None, "total_tokens": 112})

    def test_greedy_drops_sampling_and_seedless_requests_get_a_fixed_seed(self):
        gemini, models, _ = session()
        gemini.complete(MESSAGES, seed=None, temperature=0.0)
        config = models.calls[0]["config"]
        self.assertEqual((config.temperature, config.seed), (0.0, 42))
        self.assertIsNone(config.top_p)
        self.assertIsNone(config.top_k)

    def test_finish_reasons_map_to_the_qwen_vocabulary(self):
        for reason, expected in (("MAX_TOKENS", "length"), ("SAFETY", "safety")):
            gemini, _, _ = session(reply=response(reason=reason))
            self.assertEqual(gemini.complete(MESSAGES)["finish_reason"], expected)

    def test_rate_limits_and_server_errors_are_retried_with_backoff(self):
        gemini, models, sleeps = session(errors=[APIError(429), APIError(503)])
        self.assertEqual(gemini.complete(MESSAGES)["finish_reason"], "stop")
        self.assertEqual(len(models.calls), 3)
        self.assertEqual(sleeps, [2.0, 4.0])

    def test_client_errors_and_exhausted_retries_raise_runtime_error(self):
        gemini, models, _ = session(errors=[APIError(400)])
        with self.assertRaisesRegex(RuntimeError, r"\(400\)"):
            gemini.complete(MESSAGES)
        self.assertEqual(len(models.calls), 1)
        gemini, models, sleeps = session(errors=[APIError(429)] * generation.GEMINI_MAX_ATTEMPTS)
        with self.assertRaisesRegex(RuntimeError, r"\(429\)"):
            gemini.complete(MESSAGES)
        self.assertEqual(len(models.calls), generation.GEMINI_MAX_ATTEMPTS)
        self.assertLessEqual(max(sleeps), 60.0)

    def test_requests_are_spaced_by_the_minimum_interval(self):
        gemini, _, sleeps = session(min_interval=6.0)
        gemini.complete(MESSAGES)
        gemini.complete(MESSAGES)
        self.assertEqual(len(sleeps), 1)
        self.assertGreater(sleeps[0], 5.0)

    def test_prompt_tokens_use_the_packing_tokenizer_without_thinking(self):
        gemini, _, _ = session()
        self.assertEqual(len(gemini.prompt_tokens(MESSAGES)), 8)
        self.assertEqual(gemini.tokenizer.calls[0]["enable_thinking"], False)
        self.assertEqual(gemini.identity["packing_tokenizer"], generation.GEMINI_PACKING_TOKENIZER)

    def test_load_llm_dispatches_by_model_name(self):
        with patch.object(generation, "GeminiSession", return_value="gemini") as gemini, \
                patch.object(generation, "load_qwen", return_value="qwen") as qwen:
            self.assertEqual(generation.load_llm("gemini-3.5-flash-lite", requests_per_minute=10), "gemini")
            self.assertEqual(gemini.call_args.kwargs["min_interval"], 6.0)
            self.assertEqual(generation.load_llm(generation.COLAB_MODEL), "qwen")
            qwen.assert_called_once_with(model=generation.COLAB_MODEL)
        with self.assertRaises(ValueError):
            generation.load_gemini("gemini-unknown")

    def test_api_key_comes_from_the_environment_before_dotenv(self):
        with tempfile.TemporaryDirectory() as root:
            env_file = Path(root) / ".env"
            env_file.write_text('# comment\nGEMINI_API_KEY="from-file"\n', encoding="utf-8")
            with patch.object(generation.paths, "PROJECT_DIR", Path(root)), \
                    patch.dict("os.environ", {"GEMINI_API_KEY": "from-env"}):
                self.assertEqual(generation.gemini_api_key(), "from-env")
            with patch.object(generation.paths, "PROJECT_DIR", Path(root)), \
                    patch.dict("os.environ", {}, clear=True):
                self.assertEqual(generation.gemini_api_key(), "from-file")


def page(pid, url, title):
    return {"passage_id": pid, "source_id": pid, "source_url": url, "title": title,
            "context": f"Policy text {pid}.", "scope": "regular_session", "catalog_year": None}


def refusal_draft(abstain=True, error=None):
    retrieved = [page("p1", "https://a.edu/x", "Program"), page("p2", "https://a.edu/x", "Program"),
                 page("p3", "https://b.edu/y", "Thesis"), page("p4", "https://c.edu/z", "Units"),
                 page("p5", "https://d.edu/w", "Fees")]
    claims = [] if abstain else [{"claim_id": "c1", "text": "Six units.", "citations": ["p1"]}]
    return {"draft_id": "d1", "question_id": "q1", "question": "How many units?", "split": "development",
            "config": {"index": {"passage_ids": [p["passage_id"] for p in retrieved]}},
            "retrieved": retrieved, "evidence": retrieved[:1],
            "answer": {"abstain": abstain, "claims": claims}, "generation_error": error}


class RefusalTests(unittest.TestCase):
    def test_sources_are_distinct_pages_in_retrieval_order(self):
        self.assertEqual(generation.refusal_sources(refusal_draft()),
                         [{"title": "Program", "url": "https://a.edu/x"},
                          {"title": "Thesis", "url": "https://b.edu/y"},
                          {"title": "Units", "url": "https://c.edu/z"}])

    def test_reasons(self):
        self.assertEqual(generation.refusal_reason(refusal_draft(error="boom")), "generation_failed")
        self.assertEqual(generation.refusal_reason(refusal_draft()), "abstained")
        self.assertEqual(generation.refusal_reason(refusal_draft(abstain=False), "rejected"), "unverified")
        self.assertEqual(generation.refusal_reason(refusal_draft(abstain=False), "error"), "check_failed")

    def test_refusal_starts_with_the_abstention_and_lists_pages_and_contact(self):
        text = generation.render_refusal(refusal_draft(), "abstained")
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith(generation.ABSTENTION))
        self.assertIn(generation.REFUSAL_REASONS["abstained"], lines[0])
        self.assertIn("- Thesis: https://b.edu/y", lines)
        self.assertNotIn("https://d.edu/w", text)
        self.assertEqual(lines[-1], generation.REFUSAL_CONTACT)
        bare = refusal_draft()
        bare["retrieved"] = []
        bare["evidence"] = []
        self.assertNotIn("Official pages", generation.render_refusal(bare, "abstained"))

    def test_rejected_modes_show_the_helpful_refusal(self):
        class Contradicting:
            def score(self, premise, hypothesis):
                return {"status": "ok", "entailment": 0.01, "contradiction": 0.9}

        class Rejecting:
            def complete(self, messages, **kwargs):
                return {"text": '{"label":"contradicted","reason":"No."}', "seconds": 0.1,
                        "finish_reason": "stop"}

        draft = refusal_draft(abstain=False)
        rows = {r["mode"]: r for r in gates.compare_gates(draft, Contradicting(), Rejecting(), "judge")}
        expected = generation.render_refusal(draft, "unverified")
        self.assertEqual(rows["nli"]["answer"], expected)
        self.assertEqual(rows["llm_judge"]["answer"], expected)
        self.assertTrue(rows["standard"]["accepted"])

    def test_refusal_source_rate_counts_refusals_listing_a_gold_page(self):
        draft = refusal_draft()
        predictions = [{"draft_id": "d1", "question_id": "q1", "split": "development", "mode": mode,
                        "accepted": False, "answer": generation.render_refusal(draft, "abstained"),
                        "gate_status": "not_applicable" if mode == "standard" else "not_run",
                        "gate_seconds": 0.01, "total_seconds": 0.1, "details": []}
                       for mode in experiment.MODES]
        annotation = experiment.annotation_template([draft])[0]
        annotation.update({"reviewed": True, "reviewer": "Human reviewer", "expected_behavior": "answer",
                           "evidence_sufficient": True, "gold_passage_ids": ["p4"]})
        metrics = analysis.analyze([draft], predictions, [annotation], bootstrap_samples=10,
                                   passages=draft["retrieved"])["metrics"]
        row = metrics.xs("standard", level="mode").iloc[0]
        self.assertEqual((row["refusals_with_gold"], row["refusal_source_rate"]), (1, 1.0))
        annotation["gold_passage_ids"] = ["p5"]  # retrieved fifth: not among the listed pages
        metrics = analysis.analyze([draft], predictions, [annotation], bootstrap_samples=10,
                                   passages=draft["retrieved"])["metrics"]
        self.assertEqual(metrics.xs("standard", level="mode").iloc[0]["refusal_source_rate"], 0.0)


class SeparateJudgeTests(unittest.TestCase):
    def test_judge_session_checks_claims_and_drafting_session_writes_them(self):
        drafter, judge = FakeQwen(), FakeQwen()
        passage = page("p-fixture", "https://catalog.sjsu.edu/program", "Program")
        question = {"question_id": "q1", "question": "How many units?", "split": "development"}
        config = {"top_k": 1, "entailment": 0.8, "contradiction": 0.2,
                  "index": {"passage_ids": ["p-fixture"]}}
        with tempfile.TemporaryDirectory() as root, \
                patch.object(experiment.retrieval, "retrieve", return_value=[{**passage, "score": 0.9}]), \
                patch("builtins.print"):
            drafts, predictions = experiment.run_comparison(
                [question], [passage], None, None, drafter, FakeNLI(), "answer", "judge", config, root,
                judge=judge)
        self.assertEqual((drafter.calls, judge.calls), (1, 1))
        self.assertEqual({p["mode"] for p in predictions}, set(experiment.MODES))
        self.assertTrue(all(p["accepted"] for p in predictions))
        self.assertEqual(copy.deepcopy(drafts[0]["answer"]["claims"][0]["citations"]), ["p-fixture"])


if __name__ == "__main__":
    unittest.main()
