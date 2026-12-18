"""Generation and gating contracts: shared drafts, cited evidence, explicit failures.

Run: python -m unittest discover -s tests
"""

import copy
import json
import sys
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msai_qa import gates, generation


def passage(pid="p-1", **overrides):
    return {"passage_id": pid, "context": "At least six units from the same specialization.",
            "source_id": "requirements", "scope": "regular_session", "role": "program",
            "review_status": "approved", "catalog_year": None, **overrides}


def draft():
    return {"question_id": "dev-1", "draft_id": "draft-1", "split": "development",
            "question": "What are the specialization requirements?", "evidence": [passage()],
            "answer": {"abstain": False, "claims": [
                {"claim_id": "c1", "text": "At least six units must be from the same specialization.",
                 "citations": ["p-1"]}]}}


class FakeScorer:
    def __init__(self):
        self.calls = []

    def score(self, premise, hypothesis):
        self.calls.append((premise, hypothesis))
        return {"status": "ok", "entailment": 0.95, "contradiction": 0.01}


class FakeJudge:
    def __init__(self, text='{"label":"supported","reason":"All qualifications retained."}'):
        self.messages = []
        self.text = text

    def complete(self, messages, **kwargs):
        self.messages.append(messages)
        return {"text": self.text, "seconds": 0.1, "finish_reason": "stop"}


class WordScorer(gates.NLIScorer):
    """The real windowing and batching, with words as tokens and a model that entails a
    hypothesis only when the premise is short and contains it."""

    def __init__(self, limit=512):
        self.limit, self.window_sentences, self.batches = limit, gates.WINDOW_SENTENCES, []
        self.tokenizer = lambda *texts, **kwargs: {"input_ids": " ".join(texts).split()}

    def classify(self, premises, hypothesis):
        self.batches.append(len(premises))
        return [{"entailment": 0.97 if hypothesis in p and len(p.split()) <= 12 else 0.01,
                 "contradiction": 0.6 if "Never" in p else 0.01, "neutral": 0.02} for p in premises]


class PipelineTests(unittest.TestCase):
    def test_schema_checks_shared_with_every_mode(self):
        value = {"abstain": False, "claims": [{"text": "Six units.", "citations": [2, "[1]", "2"]}]}
        completion = {"text": json.dumps(value), "finish_reason": "stop"}
        evidence = [passage(), passage("p-2")]
        claim = generation.parse_answer(completion, evidence)["claims"][0]
        self.assertEqual((claim["claim_id"], claim["citations"]), ("c1", ["p-2", "p-1"]))  # labels -> IDs
        for text, clean in (("Six units [1].", "Six units."), ("[2] Six units.", "Six units."),
                            ("Thesis [1, 2], or project. [2]", "Thesis, or project."),
                            ("CMPE 257 [Fall] needs 3.0 GPA.", "CMPE 257 [Fall] needs 3.0 GPA.")):
            value["claims"][0]["text"] = text  # labels in the text are not part of the claim
            parsed = generation.parse_answer({**completion, "text": json.dumps(value)}, evidence)
            self.assertEqual(parsed["claims"][0]["text"], clean)
        value["claims"][0]["text"] = " [1] "
        with self.assertRaises(ValueError):
            generation.parse_answer({**completion, "text": json.dumps(value)}, evidence)
        value["claims"][0]["text"] = "Six units."
        for invalid in (["p-1"], [3], [0], [True], ["first"], []):  # IDs are never shown to the model
            value["claims"][0]["citations"] = invalid
            with self.assertRaises(ValueError):
                generation.parse_answer({**completion, "text": json.dumps(value)}, evidence)
        with self.assertRaises(ValueError):
            generation.parse_answer({**completion, "finish_reason": "length"}, [passage()])

    def test_prompts_label_excerpts_by_position_so_rebuilt_ids_change_nothing(self):
        evidence = [passage("p-aaa", title="Catalog"), passage("p-bbb", title="Guide")]
        renamed = [passage("p-zzz", title="Catalog"), passage("p-yyy", title="Guide")]
        messages = generation.answer_messages("Units?", evidence, "Prompt")
        self.assertEqual(messages, generation.answer_messages("Units?", renamed, "Prompt"))
        self.assertIn("[1] Catalog", messages[1]["content"])
        self.assertIn("[2] Guide", messages[1]["content"])
        self.assertNotIn("p-aaa", messages[1]["content"])
        judge = FakeJudge()
        for ids in (("p-aaa", "p-bbb"), ("p-zzz", "p-yyy")):
            d = draft()
            d["evidence"] = [passage(ids[0], title="Catalog"), passage(ids[1], title="Guide")]
            d["answer"]["claims"][0]["citations"] = list(ids)
            gates.judge_claims(d, judge, "Judge")
        self.assertEqual(judge.messages[0], judge.messages[1])

    def test_drafts_decode_greedily_or_sampled_at_their_seed(self):
        class Session:
            calls = []

            def prompt_tokens(self, messages):
                return [1]

            def complete(self, messages, **kwargs):
                self.calls.append(kwargs)
                return {"text": json.dumps({"abstain": False, "claims": [{"text": "Six units.", "citations": [1]}]}),
                        "finish_reason": "stop"}

        question = {"question_id": "q1", "question": "Units?", "split": "development"}
        drafts = [generation.make_draft(question, [passage()], Session(), "Prompt", {}, decoding)
                  for decoding in generation.DECODINGS]
        self.assertEqual(Session.calls, [{"seed": None, "temperature": 0.0}]
                         + [{"seed": seed, "temperature": 0.7} for seed in generation.SAMPLED_SEEDS])
        self.assertEqual([generation.decoding_name(d["decoding"]) for d in drafts],
                         ["greedy", "sampled-42", "sampled-7", "sampled-1234"])
        self.assertEqual(len({d["draft_id"] for d in drafts}), 4)
        self.assertEqual(drafts[0]["answer"]["claims"][0]["citations"], ["p-1"])
        self.assertEqual(generation.draft_decoding({}), generation.LEGACY_DECODING)

    def test_gates_use_identical_draft_and_only_cited_evidence(self):
        d = draft()
        d["evidence"].append(passage("uncited", context="Unrelated policy"))
        original = copy.deepcopy(d)
        scorer, judge = FakeScorer(), FakeJudge()
        rows = gates.compare_gates(d, scorer, judge, "Separate judge instruction")
        self.assertEqual(d, original)
        self.assertEqual({r["mode"] for r in rows}, {"standard", "nli", "llm_judge"})
        self.assertEqual({r["draft_id"] for r in rows}, {"draft-1"})
        self.assertEqual(len({r["answer"] for r in rows}), 1)
        self.assertEqual(scorer.calls, [(passage()["context"], d["answer"]["claims"][0]["text"])])
        self.assertNotIn("Unrelated policy", judge.messages[0][1]["content"])

    def test_any_unsupported_contradicted_or_overlong_pair_rejects(self):
        good = {"status": "ok", "entailment": 0.9, "contradiction": 0.01}
        self.assertTrue(gates.nli_accept([{"pairs": [good]}]))
        for bad in ({**good, "entailment": 0.2}, {**good, "contradiction": 0.5},
                    {**good, "status": "pair_too_long"}):
            self.assertFalse(gates.nli_accept([{"pairs": [good]}, {"pairs": [bad]}]))
        self.assertFalse(gates.nli_accept([]))

    def test_premise_splits_into_lines_then_sentences(self):
        text = ("Course Revalidation\n\nCourse Revalidation\nA course expires. Master's limit: 7 years. "
                "See the catalog, e.g., the repeat policy.\n\"Quoted.\" (Aside.) **Note**: done!")
        self.assertEqual(gates.premise_units(text), [
            "Course Revalidation", "Course Revalidation", "A course expires.", "Master's limit: 7 years.",
            "See the catalog, e.g., the repeat policy.", '"Quoted."', "(Aside.)", "Note: done!"])

    def test_premise_drops_markdown_and_rejoins_broken_sentences(self):
        text = ("Advancement to Candidacy\n"
                "The \n[Petition for Advancement [pdf]](https://www.sjsu.edu/gape/docs/P.pdf) \n"
                "(Candidacy Form) is the university contract.\n"
                "- [Criteria for Candidacy](https://www.sjsu.edu/a#criteria)\n"
                "Admissions\n**SJSU Regular Session** \nmainly serves recent graduates.\n"
                "Core Courses (9 units)\n- [CMPE 252 - AI 3 unit(s)](https://catalog.sjsu.edu/p?x=(1))\n"
                "Students will be able to:\n1. Identify concepts;\n3. Lead a team.\n4.\nShare results.")
        self.assertEqual(gates.premise_units(text), [
            "Advancement to Candidacy",
            "The Petition for Advancement [pdf] (Candidacy Form) is the university contract.",
            "Criteria for Candidacy", "Admissions", "SJSU Regular Session mainly serves recent graduates.",
            "Core Courses (9 units)", "CMPE 252 - AI 3 unit(s)", "Students will be able to:",
            "Identify concepts;", "Lead a team.", "Share results."])

    def test_windows_are_single_units_then_adjacent_pairs(self):
        self.assertEqual(gates.premise_windows("One. Two.\nThree."),
                         ["One.", "Two.", "Three.", "One. Two.", "Two. Three."])
        self.assertEqual(gates.premise_windows("One. Two. Three.", size=3),
                         ["One.", "Two.", "Three.", "One. Two.", "Two. Three.", "One. Two. Three."])
        self.assertEqual(gates.premise_windows("One. Two. Three.", size=1), ["One.", "Two.", "Three."])
        self.assertEqual(gates.premise_windows("Same.\nSame."), ["Same.", "Same. Same."])
        self.assertEqual(gates.premise_windows("Only."), ["Only."])
        self.assertEqual(gates.premise_windows(""), [""])

    def test_pair_takes_the_best_window_and_its_own_contradiction(self):
        windows = ["Never mind.", "Six units count.", "Other text."]
        scores = [{"entailment": 0.1, "contradiction": 0.9, "neutral": 0.0},
                  {"entailment": 0.95, "contradiction": 0.02, "neutral": 0.03},
                  {"entailment": 0.3, "contradiction": 0.1, "neutral": 0.6}]
        self.assertEqual(gates.best_window(windows, scores),
                         {"status": "ok", **scores[1], "window": "Six units count.", "windows": 3})

    def test_long_passage_entails_a_claim_one_sentence_states(self):
        filler = " ".join(f"Filler sentence number {i}." for i in range(12))
        claim = "Lower division courses cannot count."
        scorer = WordScorer()
        score = scorer.score(f"Academic Planning\n{filler} {claim} {filler}", claim)
        self.assertEqual(score["status"], "ok")
        self.assertGreater(score["entailment"], 0.9)
        self.assertLess(score["contradiction"], 0.2)
        self.assertIn(claim, score["window"])
        self.assertTrue(gates.nli_accept([{"pairs": [score]}]))
        self.assertEqual(sum(scorer.batches), score["windows"])

    def test_claim_joining_two_sentences_is_entailed_by_their_pair(self):
        claim = "Credits expire. Masters limit: 7 years."
        score = WordScorer().score("Course Revalidation\nCredits expire. Masters limit: 7 years. Other.", claim)
        self.assertEqual(score["window"], claim)
        self.assertGreater(score["entailment"], 0.9)

    def test_every_sentence_of_a_claim_must_be_entailed(self):
        self.assertEqual(gates.claim_sentences("Students choose from three options. These are in the 2026-27 catalog."),
                         ["Students choose from three options.", "These are in the 2026-27 catalog."])
        self.assertEqual(gates.claim_sentences("Six units. See it."), ["Six units. See it."])  # too short alone
        context = "Culminating Experience\nStudents complete a thesis. Theses need an advisor.\nOther text here."
        d = {**draft(), "evidence": [passage(context=context)]}
        for text, accepted in (("Students complete a thesis. Theses need an advisor.", True),
                               ("Students complete a creative work. Theses need an advisor.", False)):
            d["answer"] = {"abstain": False, "claims": [{"claim_id": "c1", "text": text, "citations": ["p-1"]}]}
            scores = gates.nli_scores(d, WordScorer())
            self.assertEqual([(s["claim_id"], s["sentence"]) for s in scores], [("c1", 1), ("c1", 2)])
            self.assertEqual(scores[1]["hypothesis"], "Theses need an advisor.")
            self.assertGreater(scores[1]["pairs"][0]["entailment"], 0.9)  # the second sentence alone passes
            self.assertEqual(gates.nli_accept(scores), accepted)

    def test_short_passage_is_scored_whole_for_a_claim_stating_its_list(self):
        claim = "Core Courses CMPE 252 CMPE 257 ISE 201"
        listing = "Core Courses\n- CMPE 252\n- CMPE 257\n- ISE 201"
        scorer = WordScorer()
        self.assertEqual(scorer.windows(listing)[-1], claim)
        self.assertGreater(scorer.score(listing, claim)["entailment"], 0.9)
        filler = "\n" + " ".join(f"Filler sentence number {i}." for i in range(25))
        self.assertNotIn(claim + filler.replace("\n", " "), scorer.windows(listing + filler))
        self.assertLess(scorer.score(listing + filler, claim)["entailment"], 0.5)
        self.assertEqual(scorer.windows("Only."), ["Only."])  # no duplicate window

    def test_windows_are_scored_in_batches(self):
        scorer = WordScorer()
        with unittest.mock.patch.object(gates, "NLI_BATCH", 4):
            score = scorer.score("Aa. Bb. Cc. Dd. Ee.", "Bb.")
        self.assertEqual(scorer.batches, [4, 4, 2])  # 5 single units, 4 pairs, the short passage
        self.assertEqual(score["window"], "Bb.")

    def test_bad_judge_output_rejects_and_each_claim_gets_fresh_messages(self):
        d = draft()
        d["answer"]["claims"].append({**d["answer"]["claims"][0], "claim_id": "c2"})
        judge = FakeJudge("not valid JSON")
        verdicts = gates.judge_claims(d, judge, "Judge only")
        self.assertTrue(all(v["label"] is None and v["status"] == "error" for v in verdicts))
        self.assertTrue(all(v["error_type"] == "invalid_output" for v in verdicts))
        self.assertEqual([len(m) for m in judge.messages], [2, 2])
        self.assertIsNot(judge.messages[0], judge.messages[1])
        self.assertEqual(judge.messages[0][0], {"role": "system", "content": "Judge only"})

    def test_evidence_rejection_is_distinct_from_gate_execution_failure(self):
        insufficient = FakeJudge('{"label":"insufficient","reason":"Missing qualification."}')
        valid = {r["mode"]: r for r in gates.compare_gates(draft(), FakeScorer(), insufficient, "Judge")}
        self.assertFalse(valid["llm_judge"]["accepted"])
        self.assertEqual(valid["llm_judge"]["gate_status"], "ok")
        self.assertEqual(valid["llm_judge"]["details"][0]["label"], "insufficient")

        class TooLong:
            def score(self, *args):
                return {"status": "pair_too_long", "entailment": 0.0, "contradiction": 0.0}

        failed = {r["mode"]: r for r in gates.compare_gates(draft(), TooLong(), FakeJudge("bad"), "Judge")}
        for mode in ("nli", "llm_judge"):
            self.assertFalse(failed[mode]["accepted"])
            self.assertEqual(failed[mode]["gate_status"], "error")
        self.assertEqual(failed["standard"]["gate_status"], "not_applicable")
        self.assertTrue(failed["standard"]["accepted"])

    def test_context_output_and_runtime_failures_have_no_evidence_verdict(self):
        class BrokenJudge:
            def __init__(self, exc):
                self.exc = exc

            def complete(self, *args, **kwargs):
                raise self.exc

        for exc, code in ((generation.ContextLimitError("too big"), "context_limit"),
                          (RuntimeError("inference failed"), "inference_error")):
            row = gates.judge_claims(draft(), BrokenJudge(exc), "Judge")[0]
            self.assertEqual(row["error_type"], code)
            self.assertIsNone(row["label"])

        class TruncatedJudge(FakeJudge):
            def complete(self, *args, **kwargs):
                return {"text": self.text, "finish_reason": "length"}

        row = gates.judge_claims(draft(), TruncatedJudge(), "Judge")[0]
        self.assertEqual(row["error_type"], "output_limit")
        self.assertIsNone(row["label"])
        self.assertIsNotNone(row["completion"])

        class BrokenNLI:
            def score(self, *args):
                raise RuntimeError("inference failed")

        rows = gates.compare_gates(draft(), BrokenNLI(), FakeJudge(), "Judge")
        self.assertEqual(rows[1]["gate_status"], "error")
        self.assertTrue(rows[2]["accepted"])

    def test_baseline_abstention_skips_both_gates(self):
        d = draft()
        d["answer"] = {"abstain": True, "claims": []}
        scorer, judge = FakeScorer(), FakeJudge()
        rows = gates.compare_gates(d, scorer, judge, "Judge")
        self.assertFalse(any(r["accepted"] for r in rows))
        self.assertEqual([r["gate_status"] for r in rows], ["not_applicable", "not_run", "not_run"])
        self.assertEqual(scorer.calls, [])
        self.assertEqual(judge.messages, [])

    def test_actual_completion_path_disables_thinking_and_resets_context(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                assert kwargs["enable_thinking"] is False
                return "rendered prompt"

        class Runtime:
            resets = 0

            def tokenize(self, data, **kwargs):
                assert kwargs == {"add_bos": False, "special": True}
                return [1, 2, 3]

            def reset(self):
                self.resets += 1

            def create_completion(self, **kwargs):
                assert kwargs["prompt"] == [1, 2, 3]
                return {"choices": [{"text": "Answer", "finish_reason": "stop"}], "usage": {}}

        session = generation.QwenSession.__new__(generation.QwenSession)
        session.tokenizer, session.llm = Tokenizer(), Runtime()
        messages = [{"role": "user", "content": "Question"}]
        session.complete(messages)
        session.complete(messages)
        self.assertEqual(session.llm.resets, 2)
        with self.assertRaises(ValueError):
            session.complete(messages, max_tokens=4096)
        self.assertEqual(session.llm.resets, 2)

    def test_nli_overlength_never_calls_model(self):
        scorer = gates.NLIScorer.__new__(gates.NLIScorer)
        scorer.tokenizer = lambda *args, **kwargs: {"input_ids": list(range(513))}
        scorer.limit, scorer.window_sentences, scorer.model = 512, gates.WINDOW_SENTENCES, None
        self.assertEqual(scorer.score("premise", "hypothesis")["status"], "pair_too_long")


if __name__ == "__main__":
    unittest.main()
