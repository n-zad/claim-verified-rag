"""The demo assistant: one question through retrieval, a draft, and a chosen claim-verification gate.

It uses the evaluation's own pipeline (msai_qa): hybrid retrieval, the answer and judge prompts,
greedy drafting, and the NLI and LLM-judge checks, run only as far as the chosen gate needs them.
A gate shows a whole answer only when every claim passes (as in the evaluation's nli and
llm_judge modes), or, per claim, only the claims that pass (the _claims modes). A rejected
answer is replaced by a refusal that lists the retrieved pages; its wording is the demo's own
(DEMO_REFUSALS), since the evaluation's stored answers keep generation.REFUSAL_REASONS.

Unlike the evaluation, the demo leaves a few sources out of retrieval (EXCLUDED_SOURCES): pages of
another program and outdated application tutorials that a persona-based review found answering MS AI
questions.

Gradio lives in app.py; this module has no UI dependency, so tests can drive it with fakes.
"""

import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from msai_qa import gates, generation, paths, retrieval, utils  # noqa: E402

TOP_K = 5
RETRIEVAL = "hybrid"
MAX_QUESTION_CHARS = 1000
# The rule each check combination applies to a claim, and whether it gates claims or answers.
GATES = {
    "llm_judge_claims": "LLM judge, per claim",
    "nli_claims": "NLI, per claim",
    "nli_and_judge_claims": "NLI and LLM judge, per claim",
    "llm_judge": "LLM judge, whole answer",
    "nli": "NLI, whole answer",
    "nli_and_judge": "NLI and LLM judge, whole answer",
    "standard": "No gate (show the draft)",
}
DEFAULT_GATE = {"gemini": "llm_judge_claims", "qwen": "nli_claims"}
# Sources (source_id) the demo does not retrieve from: MS Software Engineering advising, whose
# electives and transfer rules are not MS AI rules, and Spring 2021 application tutorials, whose
# contacts are out of date. The evaluation retrieved from the whole corpus.
EXCLUDED_SOURCES = frozenset({
    "msse-new-student-welcome",
    "spring-2021-cal-state-apply-graduate-domestic-tutorial",
    "spring-summer-2021-cal-state-apply-graduate-international-tutorial",
})
DEMO_REFUSALS = {
    "abstained": "I could not find a clear answer to this in the official pages I have.",
    "unverified": "I drafted an answer, but could not verify it against the official pages I found, "
                  "so it is not shown.",
    "check_failed": "I could not finish checking an answer against the official pages, so it is not shown.",
    "generation_failed": "I could not produce an answer from the official pages just now.",
}
DEMO_CONTACT = ("If your question is about your own record, such as whether a course counts for you, "
                "contact the MS AI program coordinator (Computer Engineering department) or the Graduate "
                "Admissions and Program Evaluations (GAPE) office.")
GEMINI = generation.GEMINI_MODELS[0]
LOCAL = generation.LOCAL_MODEL


def default_llm():
    """Gemini when an API key is configured, else the local Qwen3-1.7B."""
    try:
        generation.gemini_api_key()
        return GEMINI
    except RuntimeError:
        return LOCAL


def default_gate(llm_name):
    # Qwen3-1.7B proved an unreliable judge, so the local model is gated by NLI alone.
    return DEFAULT_GATE["gemini" if llm_name in generation.GEMINI_MODELS else "qwen"]


def gate_rule(gate):
    """("nli" | "llm_judge" | "nli_and_judge" | None, per_claim)."""
    if gate not in GATES:
        raise ValueError(f"Unknown gate {gate!r}; choose one of {list(GATES)}")
    if gate == "standard":
        return None, False
    return gate.removesuffix("_claims"), gate.endswith("_claims")


class Assistant:
    def __init__(self, llm, llm_name, passages, vectors, embedder, answer_prompt, judge_prompt,
                 nli=None, nli_loader=gates.load_nli, k=TOP_K):
        self.llm, self.llm_name, self.passages, self.vectors = llm, llm_name, passages, vectors
        self.embedder, self.answer_prompt, self.judge_prompt = embedder, answer_prompt, judge_prompt
        self.nli, self.nli_loader, self.k = nli, nli_loader, k
        self.bm25 = retrieval.build_bm25(passages)
        self.config = {"top_k": k, "entailment": 0.8, "contradiction": 0.2,
                       "retrieval": retrieval.retrieval_identity(RETRIEVAL),
                       "model": getattr(llm, "identity", {"model": llm_name})}

    @classmethod
    def load(cls, llm_name=None, dataset=paths.DEFAULT_DATASET, nli_now=False):
        """Load the corpus, embeddings (cached under data/<dataset>/indexes/), and the LLM."""
        llm_name = llm_name or default_llm()
        passages = utils.read_jsonl(paths.dataset_dir(dataset) / "passages.jsonl")
        embedder = retrieval.load_embedder()
        # Embed the whole corpus, so the evaluation's cached embeddings are reused, then filter.
        vectors, _ = retrieval.build_embeddings(passages, embedder, paths.dataset_dir(dataset) / "indexes")
        passages, vectors = without_excluded(passages, vectors)
        # No request spacing: one person asking questions stays far below the free-tier rate.
        llm = generation.load_llm(llm_name)
        prompts = PROJECT / "prompts"
        return cls(llm, llm_name, passages, vectors, embedder,
                   (prompts / "answer.md").read_text(encoding="utf-8"),
                   (prompts / "judge.md").read_text(encoding="utf-8"),
                   nli=gates.load_nli() if nli_now else None)

    def scorer(self):
        if self.nli is None:
            self.nli = self.nli_loader()
        return self.nli

    def ask(self, question, gate):
        """Answer `question` through `gate` (a GATES key); returns what the UI shows."""
        question = clean_question(question)
        rule, per_claim = gate_rule(gate)
        seconds = {}
        start = time.perf_counter()
        retrieved = retrieval.retrieve(question, self.passages, self.vectors, self.embedder, k=self.k,
                                       method=RETRIEVAL, bm25=self.bm25)
        seconds["retrieval"] = time.perf_counter() - start
        start = time.perf_counter()
        try:
            draft = generation.make_draft({"question_id": "demo", "question": question, "split": "demo"},
                                          retrieved, self.llm, self.answer_prompt, self.config,
                                          generation.GREEDY)
        except RuntimeError as exc:  # e.g. the Gemini API failing after its retries
            draft = {"question_id": "demo", "question": question, "split": "demo", "retrieved": retrieved,
                     "evidence": [], "answer": {"abstain": True, "claims": []}, "generation_error": str(exc)}
        seconds["generation"] = time.perf_counter() - start

        claims = draft["answer"]["claims"]
        scores, verdicts = [], []
        start = time.perf_counter()
        if claims and rule in ("nli", "nli_and_judge"):
            scores = gates.nli_scores(draft, self.scorer())
        if claims and rule in ("llm_judge", "nli_and_judge"):
            verdicts = gates.judge_claims(draft, self.llm, self.judge_prompt)
        seconds["gate"] = time.perf_counter() - start
        failed = (any(p["status"] != "ok" for c in scores for p in c["pairs"])
                  or any(v["status"] != "ok" for v in verdicts))
        if rule is None:
            passes = {c["claim_id"]: True for c in claims}
        else:
            passes = gates.claim_passes(draft, scores, verdicts, self.config["entailment"],
                                        self.config["contradiction"])[rule]
        if failed:
            shown = []
        elif per_claim:
            shown = [c for c in claims if passes[c["claim_id"]]]
        else:
            shown = claims if claims and all(passes.values()) else []
        status = "not_applicable" if rule is None else "error" if failed else "ok"
        return {"question": question, "gate": gate, "llm": self.llm_name, "draft": draft,
                "accepted": bool(shown), "status": status,
                "markdown": (answer_markdown(draft, shown) if shown
                             else refusal_markdown(draft, generation.refusal_reason(draft, status))),
                "checks": claim_checks(draft, scores, verdicts, shown, rule),
                "evidence": draft["evidence"], "seconds": seconds}


def clean_question(question):
    """The question with its whitespace collapsed; ValueError if it is empty or too long."""
    question = " ".join((question or "").split())
    if not question:
        raise ValueError("Enter a question.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"Keep the question under {MAX_QUESTION_CHARS} characters.")
    return question


def without_excluded(passages, vectors, excluded=EXCLUDED_SOURCES):
    keep = [i for i, p in enumerate(passages) if p.get("source_id") not in excluded]
    return [passages[i] for i in keep], vectors[keep]


def evidence_numbers(draft):
    return {p["passage_id"]: n for n, p in enumerate(draft["evidence"], 1)}


def link(title, url):
    title = (title or url).replace("[", "(").replace("]", ")")
    return f"[{title}]({url})" if url else title


def answer_markdown(draft, shown):
    numbers = evidence_numbers(draft)
    lines = [f"- {c['text']} " + "".join(f"[{numbers[r]}]" for r in c["citations"]) for c in shown]
    removed = len(draft["answer"]["claims"]) - len(shown)
    if removed:
        lines.append(f"\n*{removed} more claim{'s' if removed > 1 else ''} from the draft could not be "
                     "verified against the cited sources and {} left out.*".format("were" if removed > 1 else "was"))
    lines.append("\n**Sources**")
    lines.extend(source_lines(draft, [r for c in shown for r in c["citations"]]))
    return "\n".join(lines)


def source_lines(draft, cited):
    """One bullet per cited page, listing the excerpt numbers the claims cite, e.g.
    "- [1] [3] Catalog". Bullets, not a numbered list, which Markdown would renumber 1, 2, ..."""
    numbers, by_id = evidence_numbers(draft), {p["passage_id"]: p for p in draft["evidence"]}
    pages = {}
    for ref in dict.fromkeys(cited):
        passage = by_id[ref]
        key = passage.get("source_url") or ref
        pages.setdefault(key, {"passage": passage, "numbers": []})["numbers"].append(numbers[ref])
    return [f"- {' '.join(f'[{n}]' for n in sorted(page['numbers']))} "
            f"{link(page['passage'].get('title'), page['passage'].get('source_url'))}"
            for page in pages.values()]


def refusal_markdown(draft, reason):
    """The refusal shown instead of an answer: the reason, the retrieved pages as links, and whom
    to contact. generation.render_refusal has the same parts in the evaluation's wording."""
    lines = [DEMO_REFUSALS[reason]]
    sources = generation.refusal_sources(draft)
    if sources:
        lines.append("\n**Official pages that may help:**")
        lines.extend(f"- {link(s['title'], s['url'])}" for s in sources)
    lines.append(f"\n{DEMO_CONTACT}")
    return "\n".join(lines)


def claim_checks(draft, scores, verdicts, shown, rule):
    """One row per drafted claim: its sources, the lowest NLI entailment over its sentences and the
    excerpt text that score came from, the judge's label and reason, and whether it is shown.

    A sentence's score is its best-entailing window over the cited excerpts (gates.best_window);
    a claim's is its weakest sentence's, so nli_premise is the exact text that decided it."""
    numbers, shown_ids = evidence_numbers(draft), {c["claim_id"] for c in shown}
    rows = []
    for claim in draft["answer"]["claims"]:
        cid = claim["claim_id"]
        best = [max((p for p in s["pairs"] if p["status"] == "ok"), key=lambda p: p["entailment"], default=None)
                for s in scores if s["claim_id"] == cid]
        weakest = min(best, key=lambda p: p["entailment"] if p else 0.0) if best else None
        entailment = None if not best else weakest["entailment"] if weakest else 0.0
        premise = (f"[{numbers[weakest['passage_id']]}] {weakest.get('window', '')}".strip()
                   if weakest else None)
        verdict = next((v for v in verdicts if v["claim_id"] == cid), None)
        rows.append({"claim": claim["text"], "sources": " ".join(f"[{numbers[r]}]" for r in claim["citations"]),
                     "nli_entailment": None if entailment is None else round(entailment, 2),
                     "nli_premise": premise,
                     "judge": None if verdict is None else verdict.get("label") or "error",
                     "judge_reason": None if verdict is None else verdict.get("reason"),
                     "shown": cid in shown_ids})
    return rows
