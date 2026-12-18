"""Shared offline fixtures: workspaces, tiny Docling datasets, notebook runner, model doubles."""

import ast
import contextlib
import json
import re
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from msai_qa import corpus, experiment, generation, utils  # noqa: E402

# Import before tests patch sys.modules, so patch.dict never drops these real modules.
import docling_core.types.doc  # noqa: E402,F401

DATASET = 'sjsu_msai_pages'


@contextlib.contextmanager
def temporary_workspace():
    # A project-local folder: Python 3.14's private temporary-directory ACLs block sandboxed
    # access on Windows.
    root = PROJECT / ('.test-workspace-' + uuid.uuid4().hex)
    root.mkdir()
    try:
        yield root
    finally:
        for path in sorted(root.rglob('*'), key=lambda p: len(p.parts), reverse=True):
            if path.is_dir() and not path.is_symlink():
                path.rmdir()
            else:
                path.unlink()
        root.rmdir()


def docling_document(heading, text, page=None):
    """A minimal DoclingDocument, optionally with page provenance like a PDF."""
    from docling_core.types.doc import BoundingBox, DocItemLabel, DoclingDocument, ProvenanceItem
    prov = (ProvenanceItem(page_no=page, bbox=BoundingBox(l=0, t=10, r=10, b=0), charspan=(0, 1))
            if page else None)
    document = DoclingDocument(name='fixture')
    document.add_heading(heading, level=1, prov=prov)
    document.add_text(label=DocItemLabel.TEXT, text=text, prov=prov)
    return document


def write_docling(path, heading, text, page=None):
    """Save a minimal DoclingDocument JSON, as msai_qa.collection would."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    docling_document(heading, text, page).save_as_json(Path(path))


SOURCES = [
    {'title': 'Catalog', 'slug': 'ms-ai-catalog-2026-27', 'desc': 'Catalog entry',
     'format': 'pdf', 'url': 'https://catalog.sjsu.edu/program?edition=23',
     'raw_path': 'raw/catalog.pdf', 'custom_note': 'Retain this source field'},
    {'title': 'Regular session', 'slug': 'ms-ai-regular-session', 'desc': 'Program page',
     'format': 'html', 'url': 'https://www.sjsu.edu/regular/', 'raw_path': 'raw/regular.html'},
    {'title': 'Special session', 'slug': 'ms-ai-special-session', 'desc': 'Program page',
     'format': 'html', 'url': 'https://www.sjsu.edu/special/', 'raw_path': 'raw/special.html'},
]


def create_dataset(root, processed=True):
    """data/<DATASET>/ with sources.json and (optionally) one Docling JSON per source."""
    dataset = root / 'data' / DATASET
    dataset.mkdir(parents=True)
    sources = json.loads(json.dumps(SOURCES))
    utils.write_json(dataset / 'sources.json', sources)
    if processed:
        for source in sources:
            write_docling(corpus.docling_path(dataset, source), 'Requirements',
                          'Complete at least six units unless approved otherwise.',
                          page=1 if source['format'] == 'pdf' else None)
    return dataset, sources


def export_passages(dataset):
    """One passage per document, shaped like msai_qa.corpus.hybrid_passages output."""
    rows = []
    for document in corpus.load_documents(dataset):
        row = {k: v for k, v in document.items() if k not in {'sha256', 'text'}}
        row.update(source_sha256=document['sha256'], text=document['text'],
                   context=document['title'] + '\n' + document['text'],
                   headings=['Requirements'], pages=[], chunk_method='docling_hybrid')
        row['passage_id'] = 'p-' + utils.digest(row)[:20]
        rows.append(row)
    utils.write_jsonl(dataset / 'passages.jsonl', rows)
    return rows


def write_prompts(root):
    (root / 'prompts').mkdir(exist_ok=True)
    (root / 'prompts/answer.md').write_text('answer', encoding='utf-8')
    (root / 'prompts/judge.md').write_text('Check whether the claim is supported.', encoding='utf-8')


def run_notebook(path, overrides=None, env=None):
    """Execute a notebook's code cells in one namespace, replacing constant assignments.

    Assignments to names in `overrides` whose value is a literal (at any depth) are replaced;
    `%` magic cells are skipped. Returns the namespace.
    """
    env = {} if env is None else env
    overrides = overrides or {}
    book = json.loads(Path(path).read_text(encoding='utf-8'))
    for cell in book['cells']:
        code = ''.join(cell['source'])
        if cell['cell_type'] != 'code' or code.lstrip().startswith('%'):
            continue
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if (isinstance(target, ast.Name) and target.id in overrides
                        and isinstance(node.value, (ast.Constant, ast.List, ast.Dict, ast.BinOp, ast.Call))):
                    value = overrides[target.id]
                    node.value = (ast.parse(repr(value), mode='eval').body
                                  if isinstance(value, (dict, list, tuple)) else ast.Constant(value))
        exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), env)
    return env


class FakeTokenizer:
    """Whitespace tokens; enough for budgets, inventories, and the embedding length check."""

    def encode(self, text, **kwargs):
        return text.split()


class FakeEmbedder:
    max_seq_length = 512
    tokenizer = FakeTokenizer()

    def __init__(self, *args, **kwargs):
        pass

    def __getitem__(self, index):
        return SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace(_commit_hash='fixture')))

    def encode(self, texts, **kwargs):
        import numpy as np
        return np.array([[1.0, 0.0] for _ in texts])

    def get_sentence_embedding_dimension(self):
        return 2


class FakeQwen:
    """Answers with one claim citing the first supplied excerpt, [1]; judges every claim supported."""

    def __init__(self):
        self.identity = {'n_gpu_layers': 0, 'model': 'fixture'}
        self.calls = 0

    def prompt_tokens(self, messages):
        return [1, 2, 3]

    def complete(self, messages, **kwargs):
        self.calls += 1
        if not messages[1]['content'].startswith('QUESTION:'):  # judge input is a JSON claim
            value = {'label': 'supported', 'reason': 'The cited passage supports the claim.'}
        else:
            assert re.search(r'^\[1\] ', messages[1]['content'], re.M)  # excerpts are labeled by position
            value = {'abstain': False, 'claims': [
                {'text': 'Six units unless approved otherwise.', 'citations': [1]}]}
        return {'text': json.dumps(value), 'seconds': 0.01, 'finish_reason': 'stop'}


class FakeNLI:
    identity = {'model': 'fixture', 'labels': {0: 'contradiction', 1: 'entailment', 2: 'neutral'}}
    model = SimpleNamespace(device=SimpleNamespace(type='cpu'))

    def score(self, *args):
        return {'status': 'ok', 'entailment': 0.95, 'contradiction': 0.01}


# --------------------------------------------------------------------------- saved runs

CLAIM = "Six units are required unless approved otherwise."


def stored_modes(metrics):
    """Metrics rows of the modes a run stores, without the gates analysis derives from them
    (fixture gate decisions need not match their details)."""
    return metrics[metrics.index.get_level_values("mode").isin(experiment.MODES)]


def make_run(questions=("q1", "q2"), decodings=generation.DECODINGS, claim=CLAIM, raw=None,
             nli_entailment=0.95, errors=(), context="Complete six units unless approved otherwise."):
    """Drafts and predictions in the saved layout. `raw` is the claim as the model wrote it;
    `errors` lists (question, decoding name) pairs whose generation failed."""
    passage = {"passage_id": "p-1", "source_id": "catalog", "title": "Program", "context": context,
               "pages": [], "scope": "regular_session", "catalog_year": "2026-2027"}
    drafts, predictions = [], []
    for question in questions:
        for decoding in decodings:
            name = generation.decoding_name(decoding)
            failed = (question, name) in errors
            answer = ({"abstain": True, "claims": []} if failed else
                      {"abstain": False, "claims": [{"claim_id": "c1", "text": claim, "citations": ["p-1"]}]})
            text = json.dumps({"abstain": False, "claims": [{"text": raw or claim, "citations": [1]}]})
            draft = {"draft_id": f"{question}-{name}", "question_id": question, "question": "How many units?",
                     "split": "development", "config": {"index": {"passage_ids": ["p-1"]}},
                     "retrieved": [{**passage, "score": 0.9}], "evidence": [passage], "decoding": decoding,
                     "answer": answer, "generation": None if failed else {"text": text, "finish_reason": "stop"},
                     "generation_error": "Invalid answer schema" if failed else None}
            nli_ok = not failed and nli_entailment >= 0.8
            details = [] if failed else [{"claim_id": "c1", "sentence": 1, "hypothesis": claim, "pairs": [
                {"passage_id": "p-1", "status": "ok", "entailment": nli_entailment, "contradiction": 0.01,
                 "window": context}]}]
            for mode in experiment.MODES:
                accepted = not failed and (mode != "nli" or nli_ok)
                predictions.append({
                    "draft_id": draft["draft_id"], "question_id": question, "split": "development", "mode": mode,
                    "decoding": name, "accepted": accepted,
                    "answer": generation.render_answer(answer) if accepted else generation.ABSTENTION,
                    "gate_status": "not_applicable" if mode == "standard" else "not_run" if failed else "ok",
                    "gate_seconds": 0.0, "total_seconds": 1.0, "details": details if mode == "nli" else []})
            drafts.append(draft)
    return drafts, predictions
