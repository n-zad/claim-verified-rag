"""The demo assistant (app/demo.py) with fake models; the Gradio UI is built but not launched.

Run: python -m unittest discover -s tests
"""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import PROJECT, FakeEmbedder  # noqa: E402

sys.path.insert(0, str(PROJECT / "app"))
import demo  # noqa: E402
from msai_qa import generation  # noqa: E402


def page(pid, url, title, context):
    return {"passage_id": pid, "source_id": pid, "source_url": url, "title": title, "context": context,
            "scope": "both_sessions", "catalog_year": "2026-2027", "pages": []}


PASSAGES = [page("p-units", "https://catalog.example/msai", "MS AI Catalog", "Total Units Required (33 units)"),
            page("p-core", "https://catalog.example/core", "Core Courses", "Complete CMPE 252, 255, and 257."),
            page("p-fees", "https://www.example/fees", "Fees", "Regular session pays fees per term."),
            page("p-total", "https://catalog.example/msai", "MS AI Catalog", "MS AI Catalog\nMaster's (33 units)")]


class ScriptedLLM:
    """Drafts the given claims (citing excerpt numbers); judges claims by the given labels."""

    identity = {"model": "fixture"}

    def __init__(self, claims=None, labels=None, abstain=False, fail=False):
        self.claims, self.labels, self.abstain, self.fail = claims or [], labels or {}, abstain, fail
        self.judged = []

    def prompt_tokens(self, messages):
        return [0] * 10

    def complete(self, messages, **kwargs):
        if self.fail:
            raise RuntimeError("Gemini request failed (429)")
        content = messages[1]["content"]
        if content.startswith("QUESTION:"):
            value = {"abstain": True, "claims": []} if self.abstain else {
                "abstain": False, "claims": [{"text": t, "citations": c} for t, c in self.claims]}
        else:
            claim = json.loads(content)["claim"]
            self.judged.append(claim)
            value = {"label": self.labels.get(claim, "supported"), "reason": "Checked."}
        return {"text": json.dumps(value), "seconds": 0.01, "finish_reason": "stop"}


class KeywordNLI:
    """Entails a sentence when every number in it appears in the premise."""

    def __init__(self):
        self.calls = 0

    def score(self, premise, hypothesis):
        self.calls += 1
        numbers = [w.strip(".,") for w in hypothesis.split() if w.strip(".,").isdigit()]
        ok = bool(numbers) and all(n in premise for n in numbers)
        return {"status": "ok", "entailment": 0.95 if ok else 0.1, "contradiction": 0.01, "window": premise}


def assistant(llm, nli=None):
    import numpy as np
    loader = (lambda: nli) if nli else (lambda: (_ for _ in ()).throw(AssertionError("NLI not needed")))
    return demo.Assistant(llm, "fixture", PASSAGES, np.array([[1.0, 0.0]] * len(PASSAGES)), FakeEmbedder(),
                          "answer", "judge", nli_loader=loader)


class DemoTests(unittest.TestCase):
    def draft_llm(self, **kwargs):
        # Retrieval is fixed to corpus order so excerpt numbers are predictable: [1] units, [2] core.
        return ScriptedLLM(claims=[("The degree requires 33 units.", [1]),
                                   ("The degree requires 40 units.", [2])], **kwargs)

    def ask(self, llm, gate, nli=None):
        bot = assistant(llm, nli)
        with patch.object(demo.retrieval, "retrieve", return_value=[dict(p, score=1.0) for p in PASSAGES]):
            return bot.ask("  How many   units? ", gate)

    def test_claim_gate_shows_passing_claims_and_notes_removed_ones(self):
        nli = KeywordNLI()
        result = self.ask(self.draft_llm(), "nli_claims", nli)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["question"], "How many units?")
        self.assertIn("- The degree requires 33 units. [1]", result["markdown"])
        self.assertNotIn("40 units", result["markdown"])
        self.assertIn("1 more claim from the draft could not be verified", result["markdown"])
        self.assertIn("- [1] [MS AI Catalog](https://catalog.example/msai)", result["markdown"])
        self.assertNotIn("Core Courses", result["markdown"])
        self.assertEqual([r["shown"] for r in result["checks"]], [True, False])
        self.assertEqual([r["nli_entailment"] for r in result["checks"]], [0.95, 0.1])
        self.assertEqual([r["nli_premise"] for r in result["checks"]],
                         ["[1] Total Units Required (33 units)", "[2] Complete CMPE 252, 255, and 257."])
        self.assertEqual([r["judge"] for r in result["checks"]], [None, None])

    def test_sources_keep_the_bracket_numbers_and_group_one_page(self):
        # Markdown would renumber an ordered list "1. 2." under claims citing [1] and [4].
        llm = ScriptedLLM(claims=[("The degree requires 33 units.", [1, 4]), ("Fees are per term.", [3])])
        result = self.ask(llm, "standard")
        sources = result["markdown"].split("**Sources**")[1].strip().splitlines()
        self.assertEqual(sources, ["- [1] [4] [MS AI Catalog](https://catalog.example/msai)",
                                   "- [3] [Fees](https://www.example/fees)"])

    def test_whole_answer_gate_refuses_with_links_when_one_claim_fails(self):
        result = self.ask(self.draft_llm(), "nli", KeywordNLI())
        self.assertFalse(result["accepted"])
        self.assertTrue(result["markdown"].startswith(demo.DEMO_REFUSALS["unverified"]))
        self.assertIn("- [Fees](https://www.example/fees)", result["markdown"])
        self.assertTrue(result["markdown"].endswith(demo.DEMO_CONTACT))

    def test_judge_gate_runs_no_nli_and_uses_the_judge_labels(self):
        llm = self.draft_llm(labels={"The degree requires 40 units.": "contradicted"})
        result = self.ask(llm, "llm_judge_claims")
        self.assertEqual(llm.judged, ["The degree requires 33 units.", "The degree requires 40 units."])
        self.assertEqual([(r["judge"], r["shown"]) for r in result["checks"]],
                         [("supported", True), ("contradicted", False)])

    def test_combined_gate_needs_both_checks(self):
        llm = self.draft_llm(labels={"The degree requires 33 units.": "insufficient"})
        result = self.ask(llm, "nli_and_judge_claims", KeywordNLI())
        self.assertFalse(result["accepted"])  # claim 1 fails the judge, claim 2 fails NLI

    def test_standard_shows_the_draft_without_checks(self):
        result = self.ask(self.draft_llm(), "standard")
        self.assertTrue(result["accepted"])
        self.assertEqual(result["status"], "not_applicable")
        self.assertIn("40 units", result["markdown"])

    def test_abstention_and_generation_failure_become_refusals(self):
        result = self.ask(ScriptedLLM(abstain=True), "llm_judge_claims")
        self.assertIn(demo.DEMO_REFUSALS["abstained"], result["markdown"])
        self.assertNotIn("individual student's record", result["markdown"])
        result = self.ask(ScriptedLLM(fail=True), "nli_claims")
        self.assertIn(demo.DEMO_REFUSALS["generation_failed"], result["markdown"])
        self.assertIn("MS AI Catalog", result["markdown"])  # retrieved pages are still listed

    def test_demo_refusals_cover_every_reason(self):
        self.assertEqual(set(demo.DEMO_REFUSALS), set(generation.REFUSAL_REASONS))

    def test_excluded_sources_are_dropped_with_their_vectors(self):
        import numpy as np
        passages = [dict(p, source_id=sid) for p, sid in zip(PASSAGES, ["a", "msse-new-student-welcome", "b", "c"])]
        kept, vectors = demo.without_excluded(passages, np.arange(4).reshape(4, 1))
        self.assertEqual([p["source_id"] for p in kept], ["a", "b", "c"])
        self.assertEqual(vectors.ravel().tolist(), [0, 2, 3])

    def test_input_validation(self):
        bot = assistant(ScriptedLLM())
        with self.assertRaises(ValueError):
            bot.ask("   ", "nli")
        with self.assertRaises(ValueError):
            bot.ask("x" * (demo.MAX_QUESTION_CHARS + 1), "nli")
        with self.assertRaises(ValueError):
            demo.gate_rule("unknown")

    def test_defaults_follow_the_model(self):
        self.assertEqual(demo.default_gate(demo.GEMINI), "llm_judge_claims")
        self.assertEqual(demo.default_gate("Qwen3-1.7B"), "nli_claims")
        with patch.object(generation, "gemini_api_key", side_effect=RuntimeError):
            self.assertEqual(demo.default_llm(), "Qwen3-1.7B")
        with patch.object(generation, "gemini_api_key", return_value="key"):
            self.assertEqual(demo.default_llm(), demo.GEMINI)

    def test_ui_builds_and_answers(self):
        import app as ui_module
        bot = assistant(self.draft_llm(), KeywordNLI())
        ui = ui_module.build(bot)
        self.assertIn("MS AI requirements assistant", ui.title)
        self.assertTrue(all(len(e) <= 60 for e in ui_module.EXAMPLES + ui_module.TESTS))  # Gradio cuts at 60

    def test_ui_shows_a_working_message_and_locks_ask_until_the_answer(self):
        import app as ui_module
        ui = ui_module.build(assistant(self.draft_llm(), KeywordNLI()))
        respond = next(f.fn for f in ui.fns.values() if f.api_name == "ask")
        with patch.object(demo.retrieval, "retrieve", return_value=[dict(p, score=1.0) for p in PASSAGES]):
            working, done = list(respond("  How many   units? ", "nli_claims"))
        self.assertIn("Working on your answer", working[0])
        self.assertIn("> How many units?", working[0])
        self.assertEqual([(u["value"], u["interactive"]) for u in (working[4], done[4])],
                         [("Answering…", False), ("Ask", True)])
        self.assertEqual([working[5]["interactive"], done[5]["interactive"]], [False, True])
        self.assertIn("33 units", done[0])
        self.assertEqual(len(done[1]), 2)  # one row per claim

    def test_sign_in_needs_both_credentials_from_the_environment_or_dotenv(self):
        import tempfile
        import app as ui_module
        with tempfile.TemporaryDirectory() as root:
            env_file = Path(root) / ".env"
            env_file.write_text('GEMINI_API_KEY=x\nGRADIO_AUTH_USERNAME=\nGRADIO_AUTH_PASSWORD=\n', encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                self.assertIsNone(ui_module.auth_credentials(env_file))  # empty, as in .env.example
                self.assertIsNone(ui_module.auth_credentials(Path(root) / "missing.env"))
            env_file.write_text('GRADIO_AUTH_USERNAME="demo"\nGRADIO_AUTH_PASSWORD=s3cret\n', encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                self.assertEqual(ui_module.auth_credentials(env_file), ("demo", "s3cret"))
            with patch.dict("os.environ", {"GRADIO_AUTH_PASSWORD": "from-env"}, clear=True):
                self.assertEqual(ui_module.auth_credentials(env_file), ("demo", "from-env"))
            env_file.write_text("GRADIO_AUTH_USERNAME=demo\n", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True), self.assertRaises(ValueError):
                ui_module.auth_credentials(env_file)

    def test_ui_table_explains_a_draft_without_claims(self):
        import app as ui_module
        for llm, words in [(ScriptedLLM(abstain=True), "declined to draft one"),
                           (ScriptedLLM(fail=True), "could not produce a draft")]:
            result = self.ask(llm, "nli_claims")
            rows = ui_module.check_rows(result["checks"], ui_module.no_claims_note(result["draft"]))
            self.assertEqual(len(rows), 1)
            self.assertIn(words, rows[0][0])
            self.assertEqual(len(rows[0]), len(ui_module.CHECK_HEADERS))

    def test_ui_tables_mark_checks_not_run_and_show_whole_excerpts(self):
        import app as ui_module
        result = self.ask(self.draft_llm(), "standard")
        rows = ui_module.check_rows(result["checks"])
        self.assertEqual(rows[0][1:], ["yes", "[1]", "not run", "not run", "not run", "not run"])
        long = dict(PASSAGES[0], context="MS AI Catalog\n" + "x" * 2000 + " end.")
        text = ui_module.evidence_markdown([long, PASSAGES[3]])
        self.assertIn(" end.", text)  # not cut off
        self.assertNotIn("> MS AI Catalog", text)  # the title line is in the heading only
        self.assertIn("> Master's (33 units)", text)


if __name__ == "__main__":
    unittest.main()
