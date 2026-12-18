"""Claim-verification gates: NLI entailment and an LLM judge check the same cited draft."""

import json
import re
import time

from . import utils
from .generation import ContextLimitError, evidence_text, refusal_reason, render_answer, render_refusal

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"


# The NLI model was trained on short premises: given a whole ~250-token passage it answers
# "neutral" even when one sentence states the claim word for word. Each passage is therefore
# scored as single sentences and pairs of adjacent sentences, and the pair takes its best window.
# On verbatim corpus sentences, whole passages entail 27% of them, single sentences 98%, and
# two-sentence windows 94%; longer windows dilute the claim (three sentences 86%, 96 tokens 48%).
# Pairs are needed for claims that join two sentences, such as a rule and its numbers.
# Adding three-sentence windows fixed three supported claims of a Colab run but accepted a
# wrong number ("Master's programs: 5 years" from a window that also gives the doctoral 5-year
# limit) and twice as many claims with one number changed (2/30 against 1/30), so pairs stay.
#
# Docling text is Markdown: link targets, bold markers, list markers, and sentences broken
# across lines around a link. Left in place, they split one sentence into fragments
# ("The" / "[Petition ...](url)" / "(Candidacy Form) is ...") and make a list number such as
# "3." a sentence of its own, so units are cleaned and rejoined first. On the same benchmark
# this keeps acceptance unchanged (99% of verbatim sentences, 1/30 changed numbers, 4% of
# unrelated passages) with 10% fewer windows.
#
# Sentence windows cannot entail a claim that states a whole list: "The core courses are
# CMPE 252, CMPE 257, and ISE 201" needs all three items and their heading at once, and the
# Colab run rejected it at 0.01. A short passage (at most 96 tokens, where whole-window
# dilution starts) is therefore also scored whole. On a benchmark of the rebuilt corpus this
# accepts 67% of full list claims against 50%, and three more labeled supported claims (the
# core courses twice, "thesis or a project, worth 6 units"), with no change on verbatim
# sentences (100%), unrelated passages (3%), or changed numbers (1/25). Every passage scored
# whole also accepted 75% of list claims, but also a changed number (2/25) and "requires a
# background in" from "best suited for students with" (a 194-token passage). Windows of a
# list with every line before it as the lead-in accepted the topic-swap judge case (0.84).
SENTENCE_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[A-Z0-9\"'(\[*])")
MARKDOWN_LINK = re.compile(r"!?\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\((?:[^()\s]|\([^()\s]*\))*\)")
EMPHASIS = re.compile(r"(\*\*|__)(.+?)\1")
LIST_MARKER = re.compile(r"^(?:[-*\u2022]+|\(?(?:\d{1,2}|[A-Za-z])[.)])\s+")
ENUMERATOR = re.compile(r"^\(?(?:\d{1,2}|[A-Za-z])[.)]$")
CLOSED = re.compile(r"[.!?:;][\"')\]]*$")
WINDOW_SENTENCES = 2
# Each sentence of a claim is its own hypothesis, and every one must be entailed. Scored whole,
# a claim with an easily entailed sentence appended passes on the strength of that sentence:
# a Colab draft's wrong "three culminating experience options: thesis, project or comprehensive
# exam, and creative work. These options are specified in the 2026-27 MS AI Catalog." reached
# 0.99 from the window "2026-27 MS AI Catalog" (its first sentence alone: 0.02). With "This is
# specified in the <title>." appended, whole-claim scoring accepted 48% of claims against
# unrelated passages and 53% with a changed number; per sentence 0% and 6% (6% without the
# sentence), with verbatim sentences unchanged at 100%. A piece shorter than
# MIN_SENTENCE_WORDS words ("U.S.") stays with the sentence after it.
MIN_SENTENCE_WORDS = 4
WHOLE_PASSAGE_TOKENS = 96
NLI_BATCH = 32


def premise_lines(text):
    """Lines without Markdown markup, rejoined where Docling broke a sentence.

    A line continues the previous one when the previous line has no closing punctuation and
    this line is no list item and starts in lower case, or started with a link or bracket
    ("The" + "[Petition ...](url)" + "(Candidacy Form) is ..."). Headings stay on their own.
    """
    lines = []
    for raw in text.splitlines():
        raw = raw.strip()
        line = EMPHASIS.sub(r"\2", MARKDOWN_LINK.sub(r"\1", raw)).strip()
        item = bool(LIST_MARKER.match(line))
        line = LIST_MARKER.sub("", line).strip()
        if not line:
            continue
        if lines and not item and not CLOSED.search(lines[-1]) and (
                line[0].islower() or raw[0] in "[("):
            lines[-1] += " " + line
        else:
            lines.append(line)
    return lines


def premise_units(text):
    """Sentences of the cleaned lines; a bare list number stays with the text after it."""
    units = []
    for line in premise_lines(text):
        for unit in SENTENCE_END.split(line):
            unit = unit.strip()
            if not unit:
                continue
            if units and ENUMERATOR.match(units[-1]):
                units[-1] = unit
            else:
                units.append(unit)
    return units


def claim_sentences(text):
    """The hypotheses of one claim: its sentences, a very short piece joined to the next."""
    sentences, carry = [], ""
    for piece in SENTENCE_END.split(text.strip()):
        piece = (carry + " " + piece).strip() if carry else piece.strip()
        if len(piece.split()) < MIN_SENTENCE_WORDS:
            carry = piece
        else:
            sentences.append(piece)
            carry = ""
    if carry:
        if sentences:
            sentences[-1] += " " + carry
        else:
            sentences.append(carry)
    return sentences or [text]


def premise_windows(text, size=WINDOW_SENTENCES):
    """Every run of 1 to `size` consecutive units, shortest first, without repeats."""
    units = premise_units(text)
    windows = [" ".join(units[start:start + n]) for n in range(1, size + 1)
               for start in range(len(units) - n + 1)]
    return list(dict.fromkeys(windows)) or [text]


def best_window(windows, scores):
    """Score a pair by its most entailing window, with that window's own contradiction.

    Taking the highest contradiction over all windows instead would reject most supported
    claims (single-sentence acceptance drops from 98% to 42%): the model reads unrelated
    sentences of the same passage as contradictions. The cost is that a qualifier in the
    next sentence counts only when the window that includes it entails the claim best.
    """
    best = max(range(len(scores)), key=lambda i: scores[i]["entailment"])
    return {"status": "ok", **scores[best], "window": windows[best], "windows": len(windows)}


class NLIScorer:
    def __init__(self, device="cpu", window_sentences=WINDOW_SENTENCES):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(device).eval()
        self.labels = {int(i): label.lower() for i, label in self.model.config.id2label.items()}
        if set(self.labels.values()) != {"contradiction", "entailment", "neutral"}:
            raise ValueError(f"Unexpected NLI label mapping: {self.labels}")
        self.limit = min(512, self.model.config.max_position_embeddings)
        self.window_sentences = window_sentences
        self.identity = {"model": NLI_MODEL, "revision": utils.hf_revision(NLI_MODEL, self.model.config),
                         "labels": self.labels, "max_pair_tokens": self.limit,
                         "hypothesis": {"method": "each_claim_sentence", "min_sentence_words": MIN_SENTENCE_WORDS},
                         "premise": {"method": "clean_sentence_windows", "window_sentences": window_sentences,
                                     "whole_passage_max_tokens": WHOLE_PASSAGE_TOKENS,
                                     "pair_score": "best_entailment_window"}}

    def classify(self, premises, hypothesis):
        batch = self.tokenizer(premises, [hypothesis] * len(premises), return_tensors="pt",
                               padding=True, truncation=False).to(self.model.device)
        with self.torch.inference_mode():
            values = self.model(**batch).logits.softmax(dim=-1).cpu().tolist()
        return [{self.labels[i]: float(p) for i, p in enumerate(row)} for row in values]

    def windows(self, premise):
        """Sentence windows, plus the whole cleaned passage when it is short (lists)."""
        windows = premise_windows(premise, self.window_sentences)
        whole = " ".join(premise_lines(premise))
        if whole and whole not in windows and \
                len(self.tokenizer(whole)["input_ids"]) <= WHOLE_PASSAGE_TOKENS:
            windows.append(whole)
        return windows

    def score(self, premise, hypothesis):
        windows = self.windows(premise)
        if any(len(self.tokenizer(w, hypothesis, truncation=False)["input_ids"]) > self.limit for w in windows):
            # Only an overlong sentence or claim gets here. Do not silently cut a qualifier.
            return {"status": "pair_too_long", "entailment": 0.0, "contradiction": 0.0}
        scores = []
        for i in range(0, len(windows), NLI_BATCH):
            scores += self.classify(windows[i:i + NLI_BATCH], hypothesis)
        return best_window(windows, scores)


def load_nli(device=None):
    return NLIScorer(device=device or utils.cuda_device())


def nli_scores(draft, scorer):
    by_id = {p["passage_id"]: p for p in draft["evidence"]}
    result = []
    for claim in draft["answer"]["claims"]:
        for number, sentence in enumerate(claim_sentences(claim["text"]), 1):
            pairs = []
            for ref in claim["citations"]:
                try:
                    score = scorer.score(by_id[ref]["context"], sentence)
                except RuntimeError as exc:
                    score = {"status": "inference_error", "error": str(exc)}
                pairs.append({"passage_id": ref, **score})
            result.append({"claim_id": claim["claim_id"], "sentence": number, "hypothesis": sentence,
                           "pairs": pairs})
    return result


def nli_accept(scores, entailment=0.8, contradiction=0.2):
    if not scores:
        return False
    return all(any(p["status"] == "ok" and p["entailment"] >= entailment for p in c["pairs"])
               and all(p["status"] == "ok" and p["contradiction"] < contradiction for p in c["pairs"])
               for c in scores)


def judge_claims(draft, session, prompt):
    by_id = {p["passage_id"]: p for p in draft["evidence"]}
    results = []
    for claim in draft["answer"]["claims"]:
        cited = [by_id[ref] for ref in claim["citations"]]
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content":
            json.dumps({"question": draft["question"], "claim": claim["text"],
                        "evidence": evidence_text(cited)}, ensure_ascii=False)}]
        completion = None
        error_type = "inference_error"
        try:
            # complete() resets KV state and renders only these two messages.
            completion = session.complete(messages, max_tokens=256)
            error_type = "output_limit" if completion["finish_reason"] == "length" else "invalid_output"
            if completion["finish_reason"] == "length":
                raise ValueError("Judge reached its output limit")
            verdict = json.loads(completion["text"])
            if not isinstance(verdict, dict) or set(verdict) != {"label", "reason"}:
                raise ValueError("Invalid judge output schema")
            if verdict["label"] not in ("supported", "contradicted", "insufficient") or not isinstance(verdict["reason"], str):
                raise ValueError("Invalid judge verdict")
            results.append({"claim_id": claim["claim_id"], "status": "ok", **verdict,
                            "completion": completion})
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            results.append({"claim_id": claim["claim_id"], "status": "error", "label": None,
                            "reason": None, "error": str(exc),
                            "error_type": "context_limit" if isinstance(exc, ContextLimitError) else error_type,
                            "completion": completion})
    return results


# --------------------------------------------------------------------------- derived gates
#
# Combined and claim-level gates reuse the NLI scores and judge verdicts that every prediction
# already stores, so they are decided after the run (msai_qa.analysis) and apply to old runs.
# Answer-level gates show a whole draft or nothing; claim-level gates show the claims that pass
# and abstain only when none does.
#
# judge_relaxed_nli asks the judge for "supported" and NLI only for a low entailment score. On
# development run 20261209T032102Z-1aea0c, NLI alone (0.8) rejected 8/20 supported drafts and
# accepted none of 20 unsupported, the judge alone accepted 15/20 unsupported; the judge with
# NLI at 0.05 rejected 2/20 supported and accepted 7/20 unsupported (claims: 8/28 and 7/28).
# On that run the judge accepted every draft NLI accepted at every threshold, so the judge added
# nothing to NLI at 0.05 (and nli_and_judge equaled nli, nli_or_judge the judge); the combined
# gates differ only where the judge rejects a draft NLI accepts. The threshold was chosen on
# development questions; confirm it on held-out ones.
RELAXED_ENTAILMENT = 0.05
COMBINED_MODES = ("nli_and_judge", "nli_or_judge", "judge_relaxed_nli")
CLAIM_MODES = ("nli_claims", "llm_judge_claims", "judge_relaxed_nli_claims")
DERIVED_MODES = COMBINED_MODES + CLAIM_MODES


def claim_passes(draft, nli_details, judge_details, entailment=0.8, contradiction=0.2,
                 relaxed=RELAXED_ENTAILMENT):
    """For each rule (nli, llm_judge, nli_and_judge, nli_or_judge, judge_relaxed_nli), whether
    each claim of `draft` passes it, by claim ID. A claim passes NLI when every one of its
    sentences does (nli_accept); a failed check never passes."""
    rules = {rule: {} for rule in ("nli", "llm_judge", "nli_and_judge", "nli_or_judge", "judge_relaxed_nli")}
    for claim in draft["answer"]["claims"]:
        cid = claim["claim_id"]
        scores = [s for s in nli_details if s["claim_id"] == cid]
        nli = nli_accept(scores, entailment, contradiction)
        judge = any(v["claim_id"] == cid and v["status"] == "ok" and v["label"] == "supported"
                    for v in judge_details)
        rules["nli"][cid] = nli
        rules["llm_judge"][cid] = judge
        rules["nli_and_judge"][cid] = nli and judge
        rules["nli_or_judge"][cid] = nli or judge
        rules["judge_relaxed_nli"][cid] = judge and nli_accept(scores, relaxed, contradiction)
    return rules


def derive_predictions(draft, predictions, relaxed=RELAXED_ENTAILMENT):
    """Combined and claim-level predictions for one draft, from its stored nli and llm_judge
    predictions, at the draft's own NLI thresholds. A derived gate has an error when either check
    it reads does, and then shows nothing, as the stored gates do."""
    by_mode = {p["mode"]: p for p in predictions}
    nli, judge = by_mode["nli"], by_mode["llm_judge"]
    config = draft["config"]
    passes = claim_passes(draft, nli["details"], judge["details"], config.get("entailment", 0.8),
                          config.get("contradiction", 0.2), relaxed)
    abstain = draft["answer"]["abstain"]
    status = ("not_run" if abstain else
              "error" if "error" in (nli["gate_status"], judge["gate_status"]) else "ok")
    claims = draft["answer"]["claims"]
    derived = []
    for mode in DERIVED_MODES:
        rule = mode.removesuffix("_claims")
        if mode in CLAIM_MODES:
            shown = [c for c in claims if passes[rule][c["claim_id"]]]
        else:
            shown = claims if claims and all(passes[rule][c["claim_id"]] for c in claims) else []
        if status != "ok":
            shown = []
        seconds = (nli["gate_seconds"] + judge["gate_seconds"] if rule.startswith(("nli_", "judge_"))
                   else by_mode[rule]["gate_seconds"])
        timing = {k: nli[k] for k in ("decoding", "retrieval_seconds", "generation_seconds") if k in nli}
        if "generation_seconds" in nli:
            timing["total_seconds"] = (nli["retrieval_seconds"] or 0) + nli["generation_seconds"] + seconds
        derived.append({"question_id": draft["question_id"], "draft_id": draft["draft_id"],
                        "split": draft["split"], "mode": mode, "accepted": bool(shown),
                        "answer": (render_answer({"abstain": False, "claims": shown}) if shown
                                   else render_refusal(draft, refusal_reason(draft, status))),
                        "gate_status": status, "gate_seconds": seconds,
                        "details": {"rule": rule, "relaxed_entailment": relaxed if "relaxed" in rule else None,
                                    "shown_claims": [c["claim_id"] for c in shown]},
                        **timing})
    return derived


def judge_accept(verdicts):
    return bool(verdicts) and all(v["status"] == "ok" and v["label"] == "supported" for v in verdicts)


def gate_prediction(draft, mode, accepted, seconds, details, status):
    """One stored mode's decision on a draft (an abstaining draft is never accepted)."""
    accepted = accepted and not draft["answer"]["abstain"]
    return {"question_id": draft["question_id"], "draft_id": draft["draft_id"],
            "split": draft["split"], "mode": mode, "accepted": accepted,
            "answer": (render_answer(draft["answer"]) if accepted
                       else render_refusal(draft, refusal_reason(draft, status))),
            "gate_status": "not_run" if mode != "standard" and draft["answer"]["abstain"] else status,
            "gate_seconds": seconds, "details": details}


def compare_gates(draft, scorer, session, judge_prompt, entailment=0.8, contradiction=0.2):
    start = time.perf_counter()
    scores = nli_scores(draft, scorer)
    nli_seconds = time.perf_counter() - start
    start = time.perf_counter()
    verdicts = judge_claims(draft, session, judge_prompt)
    judge_seconds = time.perf_counter() - start
    nli_status = "error" if any(p["status"] != "ok" for c in scores for p in c["pairs"]) else "ok"
    judge_status = "error" if any(v["status"] != "ok" for v in verdicts) else "ok"
    return [gate_prediction(draft, "standard", not draft["answer"]["abstain"], 0.0, [], "not_applicable"),
            gate_prediction(draft, "nli", nli_accept(scores, entailment, contradiction), nli_seconds,
                            scores, nli_status),
            gate_prediction(draft, "llm_judge", judge_accept(verdicts), judge_seconds, verdicts, judge_status)]
