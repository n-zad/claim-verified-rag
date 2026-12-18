"""Human labels as a dataset that outlives runs, matched to any run's drafts by content.

A label judges content, not a run, so it is stored under what it depends on:

- question: expected behavior (answer or abstain) and gold passages (null until labeled; [] when no
  passage answers it), keyed by question ID and text;
- evidence: whether a question's packed evidence suffices, keyed by the question and its passages;
- answer: whether an answer is correct, keyed by the question and the answer's claims;
- claim: support (supported, contradicted, insufficient), keyed by the claim text and the passages
  it cites, whatever the question.

Passages are identified by a hash of their text, never by passage ID, because IDs change when
the corpus is rebuilt. A label therefore applies to every later draft with the same content:
all of them after a gate-only change, few after a prompt change. Labels may be partial: each
metric in msai_qa.analysis uses every draft that has the labels it needs (annotations_for_run
leaves unknown fields null).

The dataset (evaluation/datasets/labels.json) is filled from the command line (run from project/):

    python -m msai_qa.labels --review RUN_DIR   # review sheet and template for what a run's drafts still lack
    python -m msai_qa.labels --gold FILE        # editable file of each question's gold passages, from no run
    python -m msai_qa.labels --merge FILE       # merge either file once filled (--check, --replace)
    python -m msai_qa.labels --refresh          # update stored passage IDs after a corpus rebuild

A review template lists, per question, only what the dataset cannot yet label in that run: the
question's expected behavior and gold passages, whether its evidence suffices, and each distinct
answer (drafts often repeat one across decodings) with its claims; existing labels are filled in.
review.md shows the same with the evidence in full. Gate decisions are left out of both, so they
cannot steer the labels. Gold passages do not depend on a run, so a gold file names them by the
corpus of record (data/<dataset>/passages.jsonl). Merging is safe: invalid input changes
nothing; a field left null keeps its stored label; an empty stored field is filled in; a label
that differs from the stored one is a conflict, and then nothing is merged unless --replace is
given. Stored passages keep the passage ID and title they had in the corpus of record, for
reading; every merge (and --refresh) updates them to the current corpus by text, since a
rebuild renames passages. After merging, rebuild notebook 07 (python -m msai_qa.build_colab),
which embeds the dataset.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import generation, paths, utils
from .experiment import SPLITS

DEFAULT_PATH = paths.PROJECT_DIR / "evaluation/datasets/labels.json"

CLAIM_LABELS = ("supported", "contradicted", "insufficient")
BEHAVIORS = ("answer", "abstain")
SECTIONS = ("questions", "evidence", "answers", "claims")


def empty():
    return {"version": 1, **{section: [] for section in SECTIONS}}


def parse(text):
    """A label dataset from JSON text (an empty dataset for blank text)."""
    store = json.loads(text) if text.strip() else empty()
    if not isinstance(store, dict) or store.get("version") != 1 or any(
            not isinstance(store.get(section), list) for section in SECTIONS):
        raise ValueError("Expected a version-1 label dataset with questions, evidence, answers, and claims")
    return store


def dumps(store):
    """Stable JSON text: entries sorted by question and text, so diffs show what changed."""
    order = {"questions": lambda e: e["question_id"],
             "evidence": lambda e: (e["question_id"], e["passages"]),
             "answers": lambda e: (e["question_id"], json.dumps(e["claims"])),
             "claims": lambda e: (e["text"], e["passages"])}
    ordered = {"version": 1}
    for section in SECTIONS:
        ordered[section] = sorted(store[section], key=lambda e: json.dumps(order[section](e)))
    return json.dumps(ordered, indent=2, ensure_ascii=False) + "\n"


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def passage_ref(passage):
    """How a stored label names a passage: its text hash, plus title and ID for people."""
    return {"hash": text_hash(passage["context"]), "title": passage.get("title"), "passage_id": passage["passage_id"]}


def _hashes(refs):
    return tuple(sorted({r["hash"] for r in refs}))


def same_passages(a, b):
    """Whether two lists of passage refs name the same passage texts (IDs and order aside)."""
    return a is not None and b is not None and _hashes(a) == _hashes(b)


# --------------------------------------------------------------------------- keys

def question_key(question_id, question):
    return question_id, text_hash(question)


def evidence_key(question_id, passages):
    return question_id, tuple(sorted({text_hash(p["context"]) for p in passages}))


def claim_key(text, cited_passages):
    return text.strip(), tuple(sorted({text_hash(p["context"]) for p in cited_passages}))


def answer_key(question_id, abstain, claim_keys):
    return question_id, abstain, tuple(sorted(claim_keys))


def draft_keys(draft):
    """Every key a draft needs labels for."""
    by_id = {p["passage_id"]: p for p in draft["evidence"]}
    claims = {c["claim_id"]: claim_key(c["text"], [by_id[r] for r in c["citations"]])
              for c in draft["answer"]["claims"]}
    return {"question": question_key(draft["question_id"], draft["question"]),
            "evidence": evidence_key(draft["question_id"], draft["evidence"]),
            "answer": answer_key(draft["question_id"], draft["answer"]["abstain"], claims.values()),
            "claims": claims}


def stored_key(section, entry):
    """The key of a stored entry, matching draft_keys."""
    if section == "questions":
        return entry["question_id"], entry["question_hash"]
    if section == "evidence":
        return entry["question_id"], _hashes(entry["passages"])
    if section == "claims":
        return entry["text"].strip(), _hashes(entry["passages"])
    return answer_key(entry["question_id"], entry["abstain"],
                      [(c["text"].strip(), _hashes(c["passages"])) for c in entry["claims"]])


def index(store):
    """{section: {key: entry}}; two entries with one key are an error."""
    result = {}
    for section in SECTIONS:
        entries = {}
        for entry in store[section]:
            key = stored_key(section, entry)
            if key in entries:
                raise ValueError(f"Two {section} labels share one key: {key}")
            entries[key] = entry
        result[section] = entries
    return result


# --------------------------------------------------------------------------- matching runs

def _question_complete(entry):
    return entry is not None and entry.get("expected_behavior") is not None and entry.get("gold_passages") is not None


def missing(draft, labels):
    """What a draft still needs: a subset of question, evidence, answer, and claim IDs.

    A question is missing until both its expected behavior and its gold passages are labeled.
    """
    keys = draft_keys(draft)
    gaps = ["question"] if not _question_complete(labels["questions"].get(keys["question"])) else []
    gaps += [part for part, section in (("evidence", "evidence"), ("answer", "answers"))
             if keys[part] not in labels[section]]
    return gaps + [claim_id for claim_id, key in keys["claims"].items() if key not in labels["claims"]]


def gold_ids(question, ids_by_hash):
    """A question label's gold passages as this run's passage IDs: None when not labeled, or when
    a gold passage's text is no longer in the corpus (the label is stale for this run)."""
    refs = (question or {}).get("gold_passages")
    if refs is None or any(r["hash"] not in ids_by_hash for r in refs):
        return None
    return [ids_by_hash[r["hash"]] for r in refs]


def annotations_for_run(store, drafts, passages):
    """Per-draft annotations (the format analysis reads) for every draft with any label.

    Fields without a label are null, as are claim labels not yet given. `passages` are the
    run's corpus, used to turn gold passages back into this run's IDs (see gold_ids).
    """
    labels = index(store)
    ids_by_hash = {}
    for p in passages:
        ids_by_hash.setdefault(text_hash(p["context"]), p["passage_id"])
    annotations = []
    for draft in drafts:
        keys = draft_keys(draft)
        question = labels["questions"].get(keys["question"])
        evidence = labels["evidence"].get(keys["evidence"])
        answer = labels["answers"].get(keys["answer"])
        claims = {claim_id: labels["claims"].get(key) for claim_id, key in keys["claims"].items()}
        found = [e for e in (question, evidence, answer, *claims.values()) if e is not None]
        if not found:
            continue
        reviewers = {e.get("reviewer") for e in found if e.get("reviewer")}
        annotations.append({
            "draft_id": draft["draft_id"], "question_id": draft["question_id"], "question": draft["question"],
            "split": draft["split"], "reviewed": True, "reviewer": ", ".join(sorted(reviewers)),
            "expected_behavior": (question or {}).get("expected_behavior"),
            "draft_correct": (answer or {}).get("draft_correct"),
            "evidence_sufficient": (evidence or {}).get("sufficient"),
            "gold_passage_ids": gold_ids(question, ids_by_hash),
            "claims": [{"claim_id": c["claim_id"], "text": c["text"], "citations": c["citations"],
                        "label": (claims[c["claim_id"]] or {}).get("label")} for c in draft["answer"]["claims"]],
            "notes": ""})
    return annotations


def coverage(store, drafts):
    """How many drafts have each kind of label: any, all, and each part on its own.

    `claims` counts drafts with claims whose every claim is labeled (abstentions have none).
    """
    labels = index(store)
    counts = dict.fromkeys(("any", "full", "expected_behavior", "gold_passages", "evidence", "answer", "claims"), 0)
    for draft in drafts:
        keys = draft_keys(draft)
        question = labels["questions"].get(keys["question"]) or {}
        has = {"expected_behavior": question.get("expected_behavior") is not None,
               "gold_passages": question.get("gold_passages") is not None,
               "evidence": keys["evidence"] in labels["evidence"],
               "answer": keys["answer"] in labels["answers"],
               "claims": bool(keys["claims"]) and all(k in labels["claims"] for k in keys["claims"].values())}
        has["any"] = (bool(question) or has["evidence"] or has["answer"]
                      or any(k in labels["claims"] for k in keys["claims"].values()))
        has["full"] = not missing(draft, labels)
        for name, present in has.items():
            counts[name] += present
    return {"drafts": len(drafts), **counts}


def coverage_text(covered):
    """One line for people, e.g. after a merge or in notebook 07."""
    return (f"Human labels on {covered['any']} of {covered['drafts']} drafts ({covered['full']} fully labeled): "
            f"all claims {covered['claims']}, answer correctness {covered['answer']}, "
            f"expected behavior {covered['expected_behavior']}, gold passages {covered['gold_passages']}, "
            f"evidence sufficiency {covered['evidence']}.")


def _ref_lists(store):
    """Every stored list of passage refs, as (owner, field) pairs."""
    for q in store["questions"]:
        if q.get("gold_passages") is not None:
            yield q, "gold_passages"
    for e in store["evidence"]:
        yield e, "passages"
    for a in store["answers"]:
        for c in a["claims"]:
            yield c, "passages"
    for c in store["claims"]:
        yield c, "passages"


def refresh_passage_ids(store, passages):
    """Point every stored passage ref at `passages`' current ID and title, matched by text, and
    drop refs a list names twice (two passages that now share text). Refs whose text is not in
    `passages` are left as they are. Keys hash text, so no label changes what it matches.
    Returns (refs updated, refs whose text is not in the corpus)."""
    current = {}
    for p in passages:
        current.setdefault(text_hash(p["context"]), p)
    updated = absent = 0
    for owner, field in _ref_lists(store):
        refs = []
        for ref in owner[field]:
            if any(r["hash"] == ref["hash"] for r in refs):
                updated += 1  # a second ref to the same text
                continue
            passage = current.get(ref["hash"])
            if passage is None:
                absent += 1
            elif (ref["passage_id"], ref.get("title")) != (passage["passage_id"], passage.get("title")):
                ref = {**ref, "passage_id": passage["passage_id"], "title": passage.get("title")}
                updated += 1
            refs.append(ref)
        owner[field] = refs
    return updated, absent


def load(path=DEFAULT_PATH):
    """The label dataset at `path` (an empty one when the file does not exist)."""
    path = Path(path)
    return parse(path.read_text(encoding="utf-8")) if path.is_file() else empty()


# --------------------------------------------------------------------------- merging

QUESTION_SAME = {"gold_passages": same_passages}


def _shown(value):
    """A label value for a conflict message: passage refs by passage ID."""
    if isinstance(value, list) and all(isinstance(v, dict) and "passage_id" in v for v in value):
        return repr([v["passage_id"] for v in value])
    return repr(value)


def upsert(store, index, section, entry, fields, replace, changes, note_fields=("notes",), same=None):
    """Add `entry`, or fill its labeled `fields` into the stored entry with the same key.

    A field left null keeps the stored value; a stored null is filled in; a different stored
    value is a conflict unless `replace` is set. `same` maps a field to its own equality test
    (gold passages compare by text, so a corpus rebuild that renames passages is no change).
    Nonempty `note_fields` overwrite stored notes.
    """
    key = stored_key(section, entry)
    current = index[section].get(key)
    if current is None:
        changes["added"] += 1
        store[section].append(entry)
        index[section][key] = entry
        return
    changed = False
    for field in fields:
        new, old = entry.get(field), current.get(field)
        if new is None or (same or {}).get(field, lambda x, y: x == y)(new, old):
            continue
        if old is not None and not replace:
            conflict = f"{section}: {key[0]!r}: {field} stored {_shown(old)}, filled {_shown(new)}"
            if conflict not in changes["conflicts"]:  # a claim can appear under several questions
                changes["conflicts"].append(conflict)
            continue
        changes["replaced" if old is not None else "updated"] += 1
        current[field] = new
        changed = True
    if changed:
        reviewers = {r.strip() for r in f"{current.get('reviewer', '')}, {entry['reviewer']}".split(",") if r.strip()}
        current["reviewer"] = ", ".join(sorted(reviewers))
    for field in note_fields:
        if entry.get(field) and entry[field] != current.get(field):
            current[field] = entry[field]


def _check_kind(data, kind):
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise ValueError(f"Expected a {kind} file with a questions list")
    if data.get("kind", kind) != kind:
        raise ValueError(f"This is a {data['kind']} file, not a {kind} file")


# --------------------------------------------------------------------------- review of a run

REVIEW_INSTRUCTIONS = (
    "Fill the null fields: expected_behavior ('answer' or 'abstain') and gold_passage_ids (passage IDs that "
    "answer the question, from evidence or elsewhere in the corpus; [] if none does) per question; "
    "evidence_sufficient (true/false); draft_correct (true/false) per answer; a label per claim ('supported', "
    "'contradicted', or 'insufficient', judged against its cited excerpts). Set reviewer. Any subset helps: "
    "leave a field null to skip it, and each metric uses the drafts that have the labels it needs. Prefilled "
    "values are existing labels. Fill a copy, then run python -m msai_qa.labels --merge FILE.")


def _decoding(draft):
    return generation.decoding_name(generation.draft_decoding(draft))


def review_template(store, drafts, passages, run_name="", run_dir=""):
    """Review entries for everything in `drafts` the dataset cannot yet label."""
    labels = index(store)
    ids_by_hash = {text_hash(p["context"]): p["passage_id"] for p in passages}
    order = {generation.decoding_name(d): i for i, d in enumerate(generation.DECODINGS)}
    entries, answers_seen = {}, {}
    for draft in sorted(drafts, key=lambda d: (d["question_id"], order.get(_decoding(d), len(order)), _decoding(d))):
        if not missing(draft, labels):
            continue
        keys = draft_keys(draft)
        entry_key = (draft["question_id"], keys["evidence"])
        if entry_key not in entries:
            question = labels["questions"].get(keys["question"], {})
            evidence = labels["evidence"].get(keys["evidence"], {})
            entries[entry_key] = {
                "question_id": draft["question_id"], "question": draft["question"],
                "expected_behavior": question.get("expected_behavior"),
                "gold_passage_ids": gold_ids(question, ids_by_hash),
                "question_notes": question.get("notes", ""),
                "evidence": [{"number": i, "passage_id": p["passage_id"], "title": p.get("title")}
                             for i, p in enumerate(draft["evidence"], 1)],
                "evidence_sufficient": evidence.get("sufficient"), "answers": []}
        entry = entries[entry_key]
        seen = answers_seen.setdefault(entry_key, {})
        if keys["answer"] in seen:
            seen[keys["answer"]]["decodings"].append(_decoding(draft))
            seen[keys["answer"]]["draft_ids"].append(draft["draft_id"])
            continue
        numbers = {p["passage_id"]: i for i, p in enumerate(draft["evidence"], 1)}
        answer = labels["answers"].get(keys["answer"], {})
        record = {"answer_id": f"{draft['question_id']}-a{len(seen) + 1}", "decodings": [_decoding(draft)],
                  "draft_ids": [draft["draft_id"]], "abstain": draft["answer"]["abstain"],
                  "generation_error": draft.get("generation_error"),
                  "draft_correct": answer.get("draft_correct"), "notes": answer.get("notes", ""),
                  "claims": [{"claim_id": c["claim_id"], "text": c["text"],
                              "cited_excerpts": [numbers[r] for r in c["citations"]],
                              "label": labels["claims"].get(keys["claims"][c["claim_id"]], {}).get("label"),
                              "notes": labels["claims"].get(keys["claims"][c["claim_id"]], {}).get("notes", "")}
                             for c in draft["answer"]["claims"]]}
        seen[keys["answer"]] = record
        entry["answers"].append(record)
    return {"kind": "review", "run": run_name, "run_dir": str(run_dir), "reviewer": "",
            "instructions": REVIEW_INSTRUCTIONS, "questions": list(entries.values())}


def review_sheet(review, drafts, passages):
    """A readable sheet for a review template: evidence in full, then each answer's claims."""
    by_id = {d["draft_id"]: d for d in drafts}
    lines = ["# Answer review" + (f": {review['run']}" if review.get("run") else ""), "",
             "Label the null fields of a copy of `review_template.json` (merge it with "
             "`python -m msai_qa.labels --merge FILE`); any subset of them is useful. Values shown as "
             "labeled are already in the label dataset. Each answer's labels apply to every draft listed with it, "
             "in this and later runs.", ""]
    if not review["questions"]:
        lines += ["Every draft of this run is already labeled.", ""]
    for entry in review["questions"]:
        first = by_id[entry["answers"][0]["draft_ids"][0]]
        lines += [f"## {entry['question_id']}: {entry['question']}", ""]
        behavior = entry["expected_behavior"]
        gold = entry["gold_passage_ids"]
        gold = "to label" if gold is None else "labeled " + (", ".join(f"`{g}`" for g in gold) or "none")
        sufficient = entry["evidence_sufficient"]
        sufficient = "to label" if sufficient is None else "labeled " + str(sufficient).lower()
        lines += [f"Expected behavior: {'labeled ' + behavior if behavior else 'to label'}; gold passages: {gold}; "
                  f"evidence sufficient: {sufficient}.", ""]
        lines += ["### Evidence", ""]
        for i, p in enumerate(first["evidence"], 1):
            where = " | ".join(str(x) for x in (p.get("scope"), p.get("catalog_year"),
                                                p.get("source_url") or p.get("url")) if x)
            pages = f" | pages {p['pages']}" if p.get("pages") else ""
            lines += [f"**[{i}] {p.get('title')}** (`{p['passage_id']}`){' | ' + where if where else ''}{pages}",
                      "", "```text", p["context"].strip(), "```", ""]
        for answer in entry["answers"]:
            correct = answer["draft_correct"]
            lines += [f"### Answer {answer['answer_id']} ({', '.join(answer['decodings'])})"
                      + ("" if correct is None else f" (labeled {'correct' if correct else 'incorrect'})"), ""]
            if answer["abstain"]:
                error = answer.get("generation_error")
                lines += ["Abstained" + (f" after a generation error: {error}" if error else "") + ".", ""]
            for claim in answer["claims"]:
                cites = " ".join(f"[{n}]" for n in claim["cited_excerpts"])
                done = f" *(labeled {claim['label']})*" if claim["label"] else ""
                lines += [f"- **{claim['claim_id']}** {claim['text']} {cites}{done}"]
            lines += [""]
    return "\n".join(lines)


def merge_review(store, review, drafts, passages, replace=False):
    """Add a filled review template's labels to `store` (in place). Returns counts and conflicts;
    nothing is changed when any stored label differs and `replace` is false."""
    _check_kind(review, "review")
    by_id = {d["draft_id"]: d for d in drafts}
    passage_by_id = {p["passage_id"]: p for p in passages}
    reviewer = (review.get("reviewer") or "").strip()
    working = json.loads(json.dumps(store))
    labels = index(working)
    changes = {"added": 0, "updated": 0, "replaced": 0, "conflicts": []}

    def need():
        if not reviewer:
            raise ValueError("Set reviewer before merging labels")
        return reviewer

    for entry in review["questions"]:
        answers = entry["answers"]
        for answer in answers:
            for draft_id in answer["draft_ids"]:
                if draft_id not in by_id:
                    raise ValueError(f"{answer['answer_id']} names a draft of another run; merge with the run it came from")
        first = by_id[answers[0]["draft_ids"][0]]
        behavior, gold = entry.get("expected_behavior"), entry.get("gold_passage_ids")
        if behavior is not None and behavior not in BEHAVIORS:
            raise ValueError(f"{entry['question_id']}: expected_behavior must be 'answer' or 'abstain'")
        if gold is not None:
            if not isinstance(gold, list):
                raise ValueError(f"{entry['question_id']}: gold_passage_ids must be a list of passage IDs")
            unknown = [g for g in gold if g not in passage_by_id]
            if unknown:
                raise ValueError(f"{entry['question_id']}: gold passages not in this run's corpus: {unknown}")
        if behavior is not None or gold is not None:
            upsert(working, labels, "questions", {
                "question_id": first["question_id"], "question": first["question"],
                "question_hash": text_hash(first["question"]), "split": first["split"],
                "expected_behavior": behavior,
                "gold_passages": None if gold is None else [passage_ref(passage_by_id[g]) for g in gold],
                "reviewer": need(), "notes": entry.get("question_notes", "")},
                ("expected_behavior", "gold_passages"), replace, changes, same=QUESTION_SAME)
        if entry.get("evidence_sufficient") is not None:
            if type(entry["evidence_sufficient"]) is not bool:
                raise ValueError(f"{entry['question_id']}: evidence_sufficient must be true or false")
            upsert(working, labels, "evidence", {
                "question_id": first["question_id"], "passages": [passage_ref(p) for p in first["evidence"]],
                "sufficient": entry["evidence_sufficient"], "reviewer": need()}, ("sufficient",), replace, changes)
        for answer in answers:
            draft = by_id[answer["draft_ids"][0]]
            evidence = {p["passage_id"]: p for p in draft["evidence"]}
            claims = {c["claim_id"]: c for c in draft["answer"]["claims"]}
            if [c["claim_id"] for c in answer["claims"]] != list(claims) or any(
                    claims[c["claim_id"]]["text"] != c["text"] for c in answer["claims"]):
                raise ValueError(f"{answer['answer_id']}: claims do not match the run's draft; do not edit claim text")
            refs = {cid: [passage_ref(evidence[r]) for r in c["citations"]] for cid, c in claims.items()}
            if answer.get("draft_correct") is not None:
                if type(answer["draft_correct"]) is not bool:
                    raise ValueError(f"{answer['answer_id']}: draft_correct must be true or false")
                upsert(working, labels, "answers", {
                    "question_id": draft["question_id"], "abstain": draft["answer"]["abstain"],
                    "claims": [{"text": c["text"], "passages": refs[cid]} for cid, c in claims.items()],
                    "draft_correct": answer["draft_correct"], "reviewer": need(), "notes": answer.get("notes", "")},
                    ("draft_correct",), replace, changes)
            for claim in answer["claims"]:
                if claim.get("label") is None:
                    continue
                if claim["label"] not in CLAIM_LABELS:
                    raise ValueError(f"{answer['answer_id']} {claim['claim_id']}: label must be one of {CLAIM_LABELS}")
                upsert(working, labels, "claims", {
                    "text": claim["text"], "passages": refs[claim["claim_id"]], "label": claim["label"],
                    "reviewer": need(), "notes": claim.get("notes", "")}, ("label",), replace, changes)
    if not changes["conflicts"]:
        store.clear()
        store.update(working)
    return changes


# --------------------------------------------------------------------------- gold passages

GOLD_INSTRUCTIONS = (
    "Set gold_passage_ids per question: the smallest set of corpus passages that together answer it, "
    "chosen from the whole corpus rather than from one run's retrieved excerpts (retrieval recall is the "
    "share of these passages a run retrieves, so list only passages the answer needs); [] if no passage answers "
    "it (it should be refused); null to leave it unchanged. Set expected_behavior to answer or abstain "
    "(null leaves it unchanged); neither depends on a run. A question with no labels yet also needs its "
    "exact question text and split. gold_preview and stale_gold are for reading only. Set reviewer, then run "
    "python -m msai_qa.labels --merge FILE.")


CLEAN_INSTRUCTIONS = (
    " This clean file leaves out stored gold: a question you leave null keeps its stored gold, and gold you "
    "choose that differs from the stored set is a conflict, so preview with --merge FILE --check and apply "
    "with --replace.")


def corpus_path(dataset=paths.DEFAULT_DATASET):
    return paths.dataset_dir(dataset) / "passages.jsonl"


def _preview(passage):
    return f"{passage['passage_id']}: {' '.join(passage['context'].split())[:160]}"


def gold_template(store, passages, questions=(), clean=False):
    """A gold file for every question in the label dataset and in `questions`, with stored gold
    as this corpus's passage IDs. Gold whose text left the corpus is listed under stale_gold,
    with gold_passage_ids null, so it is chosen again. `clean` leaves out all stored gold (every
    gold_passage_ids null, no previews or gold notes), to choose gold afresh without anchoring
    on earlier choices."""
    by_id = {p["passage_id"]: p for p in passages}
    ids_by_hash = {}
    for p in passages:
        ids_by_hash.setdefault(text_hash(p["context"]), p["passage_id"])
    entries = {}
    for q in store["questions"]:
        gold = None if clean else gold_ids(q, ids_by_hash)
        entry = {"question_id": q["question_id"], "question": q["question"], "split": q["split"],
                 "expected_behavior": q.get("expected_behavior"), "gold_passage_ids": gold,
                 "gold_preview": [_preview(by_id[g]) for g in gold or []],
                 "gold_notes": "" if clean else q.get("gold_notes", "")}
        stale = [{"passage_id": r["passage_id"], "title": r.get("title")}
                 for r in q.get("gold_passages") or [] if r["hash"] not in ids_by_hash]
        if stale and not clean:
            entry["stale_gold"] = stale
        entries[(q["question_id"], q["question_hash"])] = entry
    for q in questions:
        entries.setdefault(question_key(q["question_id"], q["question"]), {
            "question_id": q["question_id"], "question": q["question"],
            "split": q.get("split", "development"), "expected_behavior": None,
            "gold_passage_ids": None, "gold_preview": [], "gold_notes": ""})
    instructions = GOLD_INSTRUCTIONS + (CLEAN_INSTRUCTIONS if clean else "")
    return {"kind": "gold", "reviewer": "", "instructions": instructions,
            "questions": sorted(entries.values(), key=lambda e: (e["question_id"], e["question"]))}


def _resolve_question(entry, stored, new_text):
    """The question text and split a gold entry refers to."""
    qid = entry["question_id"]
    texts = {q["question"]: q for q in stored.get(qid, [])}
    text = entry.get("question")
    if text is None:
        if len(texts) != 1:
            raise ValueError(f"{qid}: give its exact question text ("
                             + ("no labels exist for this question yet)" if not texts else
                                f"labels exist for {len(texts)} texts)"))
        text = next(iter(texts))
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{qid}: question must be nonempty text")
    if texts and text not in texts and not new_text:
        raise ValueError(f"{qid}: the label dataset has this question under other text "
                         f"({next(iter(texts))!r}); copy it exactly, or pass --new-text to label a changed question")
    split = texts.get(text, {}).get("split", entry.get("split", "development"))
    if split not in SPLITS:
        raise ValueError(f"{qid}: split must be " + " or ".join(SPLITS))
    return text, split


def merge_gold(store, gold_file, passages, replace=False, new_text=False):
    """Merge a gold file into `store` (in place). Returns counts, conflicts, and one status per
    question; nothing is changed when there is a conflict and `replace` is false. Invalid input
    raises ValueError before anything is merged."""
    _check_kind(gold_file, "gold")
    reviewer = (gold_file.get("reviewer") or "").strip()
    if not reviewer:
        raise ValueError("Set reviewer before merging gold passages")
    by_id = {p["passage_id"]: p for p in passages}
    stored = {}
    for q in store["questions"]:
        stored.setdefault(q["question_id"], []).append(q)
    planned, seen, unknown = [], set(), []
    for entry in gold_file["questions"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("question_id"), str):
            raise ValueError("Every entry needs a question_id")
        text, split = _resolve_question(entry, stored, new_text)
        key = question_key(entry["question_id"], text)
        if key in seen:
            raise ValueError(f"{entry['question_id']}: listed twice")
        seen.add(key)
        gold = entry.get("gold_passage_ids")
        if gold is not None:
            if not isinstance(gold, list) or not all(isinstance(g, str) for g in gold):
                raise ValueError(f"{entry['question_id']}: gold_passage_ids must be a list of passage IDs, or null")
            gold = list(dict.fromkeys(gold))
            unknown += [f"{entry['question_id']}: {g}" for g in gold if g not in by_id]
        if entry.get("expected_behavior") not in (None, "answer", "abstain"):
            raise ValueError(f"{entry['question_id']}: expected_behavior must be answer, abstain, or null")
        planned.append((entry, text, split, gold))
    if unknown:
        raise ValueError("Passage IDs not in the corpus: " + ", ".join(unknown))

    working = json.loads(json.dumps(store))
    labels = index(working)
    changes = {"added": 0, "updated": 0, "replaced": 0, "conflicts": [], "questions": {}}
    for entry, text, split, gold in planned:
        qid = entry["question_id"]
        if gold is None and entry.get("expected_behavior") is None:
            changes["questions"][qid] = "skipped"
            continue
        before = (changes["added"], changes["updated"], changes["replaced"], len(changes["conflicts"]))
        upsert(working, labels, "questions", {
            "question_id": qid, "question": text, "question_hash": text_hash(text), "split": split,
            "expected_behavior": entry.get("expected_behavior"),
            "gold_passages": None if gold is None else [passage_ref(by_id[g]) for g in gold],
            "reviewer": reviewer, "notes": "", "gold_notes": entry.get("gold_notes") or ""},
            ("gold_passages", "expected_behavior"), replace, changes, note_fields=("gold_notes",),
            same=QUESTION_SAME)
        after = (changes["added"], changes["updated"], changes["replaced"], len(changes["conflicts"]))
        status = ("added", "filled in", "replaced", "conflict")
        changes["questions"][qid] = next((s for s, b, a in zip(status, before, after) if a > b), "unchanged")
    if not changes["conflicts"]:
        store.clear()
        store.update(working)
    return changes


# --------------------------------------------------------------------------- command line

def _read_records(path):
    """Records from a JSON array or JSONL file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    return json.loads(text) if text.lstrip().startswith("[") else utils.read_jsonl(path)


def _read_run(run_dir):
    run_dir = Path(run_dir)
    if not (run_dir / "run_config.json").is_file():
        raise FileNotFoundError(f"No run_config.json in {run_dir}")
    return {"name": utils.read_json(run_dir / "run_config.json").get("run_name", run_dir.name),
            "drafts": utils.read_jsonl(run_dir / "results/drafts.jsonl"),
            "passages": utils.read_jsonl(run_dir / "data/selected_passages.jsonl")}


def _portable(path):
    """A run folder as written into a review template: relative to the project when inside it."""
    path = Path(path).resolve()
    try:
        return path.relative_to(paths.PROJECT_DIR).as_posix()
    except ValueError:
        return str(path)


def _project_path(path):
    path = Path(path)
    return path if path.is_absolute() or path.exists() else paths.PROJECT_DIR / path


def _refresh_text(updated, absent, corpus):
    text = f"Passage IDs: {updated} references updated to {corpus}."
    if absent:
        text += (f" {absent} references name passage text no longer in the corpus"
                 " (their labels apply only to runs that still have it).")
    return text


def _print_changes(changes):
    for qid, status in changes.get("questions", {}).items():
        if status not in ("unchanged", "skipped"):
            print(f"  {qid}: {status}")
    if changes["conflicts"]:
        print("Not merged: these labels differ from the stored ones (rerun with --replace to overwrite):")
        for conflict in changes["conflicts"]:
            print("  " + conflict)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Review a run, write a gold-passage file, or merge either "
                                                 "into the human label dataset.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--review", type=Path, metavar="RUN_DIR",
                        help="Write RUN_DIR/results/review_template.json and review.md for what is not labeled yet")
    action.add_argument("--gold", type=Path, metavar="FILE", help="Write a gold-passage file for every labeled question")
    action.add_argument("--merge", type=Path, metavar="FILE", help="Merge a filled review template or gold file")
    action.add_argument("--refresh", action="store_true",
                        help="Update stored passage IDs and titles to the corpus (also done by every merge)")
    parser.add_argument("--labels", type=Path, default=DEFAULT_PATH, help="The label dataset (default: %(default)s)")
    parser.add_argument("--replace", action="store_true", help="With --merge: overwrite stored labels that differ")
    parser.add_argument("--check", action="store_true",
                        help="With --merge or --refresh: report what would change without writing")
    parser.add_argument("--run", type=Path, metavar="RUN_DIR",
                        help="With --merge of a review file that does not name its run: the run it came from")
    parser.add_argument("--new-text", action="store_true",
                        help="With --merge of a gold file: allow question text the dataset has no labels for")
    parser.add_argument("--questions", type=Path, help="With --gold: also list these questions (e.g. data/questions.jsonl)")
    parser.add_argument("--clean", action="store_true",
                        help="With --gold: every question with gold_passage_ids null, leaving out stored gold")
    parser.add_argument("--force", action="store_true",
                        help="With --gold or --review: overwrite a file that already holds a reviewer's work")
    parser.add_argument("--corpus", type=Path, help="For gold passages: passages.jsonl (default: the dataset's)")
    parser.add_argument("--dataset", default=paths.DEFAULT_DATASET, help="Dataset folder under data/ (default: %(default)s)")
    args = parser.parse_args(argv)
    for option, needs in (("replace", "merge"), ("check", "merge or --refresh"), ("run", "merge"),
                          ("new_text", "merge"), ("questions", "gold"), ("clean", "gold"),
                          ("corpus", "gold or --merge or --refresh")):
        if getattr(args, option) and not any(getattr(args, a.strip("- ")) for a in needs.split(" or ")):
            parser.error(f"--{option.replace('_', '-')} needs --{needs}")
    store = load(args.labels)
    corpus = args.corpus or corpus_path(args.dataset)

    if args.review:
        run = _read_run(args.review)
        out = args.review / "results/review_template.json"
        if out.is_file() and (json.loads(out.read_text(encoding="utf-8")).get("reviewer") or "").strip() \
                and not args.force:
            print(f"{out} has a reviewer set, so it may hold labels; merge or move it, or pass --force")
            return 1
        review = review_template(store, run["drafts"], run["passages"], run["name"], _portable(args.review))
        out.write_text(json.dumps(review, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (out.parent / "review.md").write_text(review_sheet(review, run["drafts"], run["passages"]) + "\n",
                                              encoding="utf-8")
        answers = sum(len(e["answers"]) for e in review["questions"])
        print(f"{answers} answers in {len(review['questions'])} questions need labels; "
              f"wrote {out.parent / 'review.md'} and {out}")
        print(coverage_text(coverage(store, run["drafts"])))
        return 0

    if args.gold:
        if args.gold.exists() and not args.force:
            print(f"{args.gold} exists; pass --force to overwrite it")
            return 1
        made = gold_template(store, _read_records(corpus), _read_records(args.questions) if args.questions else [],
                             clean=args.clean)
        args.gold.parent.mkdir(parents=True, exist_ok=True)
        args.gold.write_text(json.dumps(made, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {len(made['questions'])} questions to {args.gold}" + (" (clean: no stored gold)" if args.clean else ""))
        return 0

    if args.refresh:
        if not corpus.is_file():
            parser.error(f"no corpus at {corpus}")
        updated, absent = refresh_passage_ids(store, _read_records(corpus))
        if not args.check and updated:
            args.labels.write_text(dumps(store), encoding="utf-8")
        print(("Check only: " if args.check else "") + _refresh_text(updated, absent, corpus))
        return 0

    data = json.loads(args.merge.read_text(encoding="utf-8"))
    kind = data.get("kind") if isinstance(data, dict) else None
    if kind is None:  # files written before templates named their kind
        kind = "review" if any("answers" in e for e in data.get("questions", [])) else "gold"
    if kind == "review":
        run_dir = args.run or data.get("run_dir")
        if not run_dir:
            parser.error("this review file does not name its run; pass --run RUN_DIR")
        run = _read_run(_project_path(run_dir))
        changes = merge_review(store, data, run["drafts"], run["passages"], args.replace)
    elif kind == "gold":
        run = None
        changes = merge_gold(store, data, _read_records(corpus), args.replace, args.new_text)
    else:
        parser.error(f"unknown file kind {kind!r}; expected review or gold")
    _print_changes(changes)
    if changes["conflicts"]:
        return 1
    summary = f"{changes['added']} labels added, {changes['updated']} fields filled in, {changes['replaced']} replaced"
    refreshed = (_refresh_text(*refresh_passage_ids(store, _read_records(corpus)), corpus) if corpus.is_file()
                 else f"No corpus at {corpus}, so passage IDs were not refreshed.")
    if args.check:
        print(f"Check only, {args.labels} not changed: {summary}")
        print(refreshed)
    else:
        args.labels.parent.mkdir(parents=True, exist_ok=True)
        args.labels.write_text(dumps(store), encoding="utf-8")
        print(f"Merged {kind} file into {args.labels}: {summary}")
        print(refreshed)
        print("Rebuild notebook 07 (python -m msai_qa.build_colab) so Colab runs use these labels.")
    if run is not None:
        print(coverage_text(coverage(store, run["drafts"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
