"""The Docling corpus: sources, saved DoclingDocuments, and HybridChunker passages.

    python -m msai_qa.corpus                  # chunk processed/*.json into passages.jsonl
    python -m msai_qa.corpus --max-tokens 256
    python -m msai_qa.corpus --progress       # report each source as it is chunked

Chunking loads each DoclingDocument JSON directly (only docling-core is needed), so passages
keep Docling's item references and, for PDFs, page numbers. passages.jsonl is the tracked
corpus of record; the processed JSON stays local.
"""

import argparse
import re
import time
from pathlib import Path

from . import paths, utils
from .retrieval import EMBED_MODEL

# Defaults describe the handpicked sources; optional fields in sources.json override them.
SOURCE_DEFAULTS = {
    "ms-ai-program-overview": {"scope": "both_sessions", "role": "program_overview"},
    "ms-ai-special-session": {"scope": "special_session", "role": "program"},
    "regular-vs-special-session": {"scope": "both_sessions", "role": "session_comparison"},
    "ms-ai-regular-session": {"scope": "regular_session", "role": "program"},
    "general-graduate-help": {"scope": "university_wide", "role": "policy_guidance"},
    "general-graduate-application": {"scope": "university_wide", "role": "admissions_guidance"},
    "ms-ai-catalog-2026-27": {
        "scope": "both_sessions", "role": "catalog", "catalog_year": "2026-2027",
    },
}
SESSION_SCOPES = {"regular_session", "special_session"}
# sources.json bookkeeping that is not part of a source's content: kept out of passages, so
# updating it (e.g. confirming a pre-approved discovery page) never changes passage IDs.
BOOKKEEPING_FIELDS = {"discovery_review"}


def load_sources(dataset_dir):
    return check_sources(utils.read_json(Path(dataset_dir) / "sources.json"))


def check_sources(sources):
    """Raise ValueError unless slugs and raw filename stems are unique and formats supported."""
    if not sources or len({s["slug"] for s in sources}) != len(sources):
        raise ValueError("sources.json must contain sources with unique slugs")
    for source in sources:
        if source.get("format") not in {"html", "pdf"}:
            raise ValueError(f"Unsupported format for {source['slug']}: {source.get('format')}")
    if len({Path(s["raw_path"]).stem for s in sources}) != len(sources):
        raise ValueError("Sources share a raw filename stem, so their Docling files would collide")
    return sources


def source_metadata(source):
    """Source fields plus scope/role/edition defaults; every passage carries a copy."""
    metadata = {"scope": "unspecified", "role": "program", "catalog_year": None,
                **SOURCE_DEFAULTS.get(source["slug"], {}),
                **{key: value for key, value in source.items() if key not in BOOKKEEPING_FIELDS}}
    metadata.setdefault("edition_applicability", "catalog_edition" if metadata["catalog_year"]
                        else "undated_guidance" if metadata["scope"] == "university_wide"
                        else "unverified")
    return metadata


def docling_path(dataset_dir, source):
    """processed/<raw filename stem>.json, written by msai_qa.collection."""
    return utils.safe_path(dataset_dir, "processed/" + Path(source["raw_path"]).stem + ".json")


def load_docling(path):
    """Load a saved DoclingDocument; only docling-core is needed, not the converter."""
    from docling_core.types.doc import DoclingDocument
    return DoclingDocument.load_from_json(Path(path))


def load_documents(dataset_dir):
    """Load the Docling JSON of every source in sources.json, retaining every source field.

    `text` is the document's Markdown export, for previews; chunking reloads the JSON.
    """
    dataset_dir = Path(dataset_dir)
    documents = []
    for source in load_sources(dataset_dir):
        path = docling_path(dataset_dir, source)
        if not path.is_file():
            raise FileNotFoundError(f"Run `python -m msai_qa.collection` to create {path}")
        text = load_docling(path).export_to_markdown()
        if not text.strip():
            raise ValueError(f"Empty Docling document: {path}")
        metadata = source_metadata(source)
        checksum = utils.file_sha256(path)
        documents.append({**metadata, "source_metadata": metadata,
                          "source_id": source["slug"], "source_url": source["url"],
                          "docling_path": path.relative_to(dataset_dir.resolve()).as_posix(),
                          "text": text, "sha256": checksum,
                          "document_id": source["slug"] + "-" + checksum[:12]})
    return documents


def chunk_pages(metadata):
    """One-based source pages of a chunk's items (PDF provenance; HTML has none)."""
    return sorted({prov["page_no"] for item in metadata.get("doc_items") or []
                   for prov in item.get("prov") or [] if prov.get("page_no") is not None})


HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
EMPHASIS = re.compile(r"(\*\*\*|\*\*|__)(.+?)\1", re.S)
DIGIT = re.compile(r"\d")


def row_cells(row, text):
    """Distinct cells of a table grid row, left to right, as (cell, text) pairs.

    The grid repeats a merged cell in every column it spans; it appears once here. `text`
    reads one cell (rich cells need the document); placeholders such as <!-- image --> and
    bold or italic markers go (a lone "*" footnote mark stays).
    """
    seen, cells = set(), []
    for cell in row:
        key = (cell.start_row_offset_idx, cell.start_col_offset_idx)
        if key not in seen:
            seen.add(key)
            value = HTML_COMMENT.sub(" ", text(cell))
            while EMPHASIS.search(value):
                value = EMPHASIS.sub(r"\2", value)
            cells.append((cell, " ".join(value.split())))
    return cells


def spans(cell):
    return cell.start_col_offset_idx, cell.end_col_offset_idx


def header_row(rows):
    """Index of a table's column-header row in `rows` (lists of (cell, text)), or None.

    A header row has an unmerged cell per column and distinct labels, though its first cell
    may be an empty corner above row labels (each program's "| Application Deadline |
    Document Deadline" table). Docling's flagged header row is used if it qualifies.
    Otherwise, in a table of two or more columns, the first row that is not a merged title
    row qualifies if it holds no digits and the next row starts with an unmerged label: the
    cohort schedules' "Semester | Dates | Course | Course Title | Units" under their titles.
    Rows with digits read as data ("Spring | Opens July 1 of each year"), and a one-column
    table (a list of countries) or a key-value table ("Vote: | 11-0-0") has no header.
    """
    width = max(len(r) for r in rows)

    def labels(i):
        texts = [t for _, t in rows[i]]
        named = [t for t in texts if t]
        return (len(texts) == width and all(texts[1:]) and len(named) >= 2
                and len(set(named)) == len(named))

    def data(i):
        cell = rows[i][0][0]
        return spans(cell)[1] - spans(cell)[0] == 1 and len({t for _, t in rows[i] if t}) >= 2

    for i, row in enumerate(rows):
        if any(cell.column_header for cell, _ in row) and labels(i):
            return i
    if width < 2:
        return None
    first = next((i for i, row in enumerate(rows) if len({t for _, t in row if t}) > 1), None)
    if first is not None and first + 1 < len(rows) and labels(first) and data(first + 1) \
            and not any(DIGIT.search(t) for _, t in rows[first]):
        return first
    return None


def table_lines(grid, text):
    """One line per table row, merged cells once.

    Below a header row, a row that starts with an unmerged cell is written "Label: value;
    Label: value", a merged cell under every label it spans ("Application Deadline / Document
    Deadline: Closed") and a cell under an empty corner without one. Other rows (titles,
    notes, tables without a header) are their distinct cells joined by " | ".
    """
    rows = [row_cells(row, text) for row in grid if row]
    if not rows:
        return []
    header = header_row(rows)
    columns = [t for _, t in rows[header]] if header is not None else []
    lines = []
    for i, row in enumerate(rows):
        if i == header:
            continue
        first = spans(row[0][0])
        if header is not None and i > header and first[1] - first[0] == 1:
            parts = []
            for cell, value in row:
                if value:
                    start, end = spans(cell)
                    label = " / ".join(dict.fromkeys(c for c in columns[start:end] if c))
                    parts.append(f"{label}: {value}" if label else value)
            line = "; ".join(parts)
        else:
            line = " | ".join(dict.fromkeys(t for _, t in row if t))
        if line:
            lines.append(line)
    return lines


def chunk_serializer():
    """Docling's chunking serializer, minus Markdown link targets, with one line per table row.

    `[label](url)` becomes `label`: URLs were 13% of passage characters, crowded the token
    budget, diluted BGE embeddings, and split sentences for the NLI gate. `chunk_links`
    keeps the targets as passage metadata instead.

    Docling serializes a table as one line of "row, column = value" triplets. HybridChunker
    splits a table too long for one chunk by its lines, so that line was cut at arbitrary
    tokens into "| - |" fragments (51 passages, every cohort schedule among them); without a
    flagged header the columns were numbered, and merged cells repeated once per column.
    Tables are written as `table_lines` instead, so long ones split between rows.
    """
    from docling_core.transforms.chunker.hierarchical_chunker import (
        ChunkingDocSerializer, ChunkingSerializerProvider)
    from docling_core.transforms.serializer.base import BaseTableSerializer
    from docling_core.transforms.serializer.common import create_ser_result

    class RowTableSerializer(BaseTableSerializer):
        def serialize(self, *, item, doc_serializer, doc, **kwargs):
            parts = []
            caption = doc_serializer.serialize_captions(item=item, **kwargs)
            if caption.text:
                parts.append(caption.text)
            if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
                parts += table_lines(item.data.grid, lambda cell: cell._get_text(
                    doc=doc, doc_serializer=doc_serializer, **kwargs))
            return create_ser_result(text="\n".join(parts), span_source=item)

        def get_header_and_body_lines(self, *, table_text, **kwargs):
            # The chunker concatenates these lines as given, so each keeps its line break.
            return [], [line + "\n" for line in table_text.split("\n") if line.strip()]

    class Serializer(ChunkingDocSerializer):
        params: ChunkingDocSerializer.model_fields["params"].annotation = (
            ChunkingDocSerializer.model_fields["params"].default.model_copy(
                update={"include_hyperlinks": False}))
        table_serializer: BaseTableSerializer = RowTableSerializer()

    class Provider(ChunkingSerializerProvider):
        def get_serializer(self, doc):
            return Serializer(doc=doc)

    return Provider()


def chunk_links(doc, chunk):
    """[{"text", "url"}] for every hyperlinked item in a chunk, in document order, deduplicated."""
    links = []
    for item in getattr(chunk.meta, "doc_items", None) or []:
        item = item.get_ref().resolve(doc)  # chunk metadata holds stripped copies of items
        for node, _ in doc.iterate_items(root=item, with_groups=True):
            if getattr(node, "hyperlink", None):
                link = {"text": getattr(node, "text", "").strip(), "url": str(node.hyperlink)}
                if link not in links:
                    links.append(link)
    return links


def merge_heading_chunks(chunks):
    """Fold chunks that are only headings into the next chunk of the same document.

    With `always_emit_headings`, Docling emits a heading with no body of its own (a catalog's
    "Master's Requirements (33 units)", a PDF's running header) as an empty chunk. Kept alone,
    such passages crowd retrieval with nothing to quote; dropped, facts stated only in a
    heading would be lost. Their headings (and Docling items, for pages and links) join the
    next chunk's heading path instead.

    Headings after a document's last body text have no next chunk. Joined to the previous
    chunk they would read as that section's subheadings (the catalog's closing "Total Units
    Required (33 units)" under "Plan B (Project)"), so they become one passage of their own:
    each trailing heading is a line of its text, under the first one's parent headings.
    """
    def combine(chunk, headings, items):
        chunk.meta.headings = [h for h in dict.fromkeys(headings + list(chunk.meta.headings or []))
                               if h and h.strip()]
        chunk.meta.doc_items = items + list(chunk.meta.doc_items or [])

    kept, pending = [], []
    for chunk in chunks:
        if not chunk.text.strip():
            pending.append(chunk)
            continue
        if pending:
            combine(chunk, [h for c in pending for h in c.meta.headings or []],
                    [i for c in pending for i in c.meta.doc_items or []])
            pending = []
        kept.append(chunk)
    if pending:
        leaves = [[h for h in c.meta.headings or [] if h and h.strip()] for c in pending]
        lines = list(dict.fromkeys(path[-1] for path in leaves if path))
        if lines:
            closing = pending[0]
            closing.meta.headings = leaves[0][:-1]
            closing.meta.doc_items = [i for c in pending for i in c.meta.doc_items or []]
            closing.text = "\n".join(lines)
            kept.append(closing)
    return kept


def hybrid_passages(dataset_dir, documents, tokenizer, max_tokens=320, log=None):
    """Chunk each saved DoclingDocument with HybridChunker and the BGE tokenizer.

    Each passage's `context` is the source title plus Docling's heading context and text,
    checked against BGE's 512-token input. Passages keep the Docling chunk metadata.
    Link targets are left out of `text` and `context` and kept in `links`.

    Headings with no body of their own (e.g. a catalog's "Master's Requirements (33 units)")
    join the next passage's heading path, and those closing a document become a passage of
    their own (`merge_heading_chunks`), so facts stated only in a heading stay retrievable
    without empty passages.

    `log`, if given, is called with one progress line per document.
    """
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

    if not 32 <= max_tokens <= 510:
        raise ValueError("Choose a chunk budget between 32 and 510 tokens for BGE")
    passages = []
    settings = {"tokenizer": EMBED_MODEL, "max_tokens": max_tokens, "merge_peers": True,
                "always_emit_headings": True, "link_targets": "metadata",
                "heading_only_chunks": "merged_into_next_or_closing_passage",
                "tables": "one_line_per_row"}
    for number, document in enumerate(documents, 1):
        started = time.perf_counter()
        path = utils.safe_path(dataset_dir, document["docling_path"])
        if utils.file_sha256(path) != document["sha256"]:
            raise ValueError(f"Docling JSON changed; reload documents before chunking: {path.name}")
        prefix = document["title"].strip() + "\n\n"
        budget = max_tokens - len(tokenizer.encode(prefix, add_special_tokens=True))
        if budget < 16:
            raise ValueError(f"Source title leaves too little room for chunks: {path.name}")
        chunker = HybridChunker(
            tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=budget),
            merge_peers=True,
            always_emit_headings=True,
            serializer_provider=chunk_serializer(),
        )
        count = 0
        doc = load_docling(path)
        for ordinal, chunk in enumerate(merge_heading_chunks(list(chunker.chunk(dl_doc=doc)))):
            # A closing-headings passage has no heading path, and a table split between rows
            # ends in a line break: trim both ends.
            context = prefix + chunker.contextualize(chunk=chunk).strip("\n")
            if len(tokenizer.encode(context, add_special_tokens=True)) > 512:
                raise ValueError(f"Context exceeds BGE's 512-token limit: {path.name}")
            metadata = chunk.meta.model_dump(mode="json")
            passage = {key: value for key, value in document.items() if key not in {"text", "sha256"}}
            passage.update(source_sha256=document["sha256"], text=chunk.text.strip("\n"), context=context,
                           headings=metadata.get("headings") or [], pages=chunk_pages(metadata),
                           links=chunk_links(doc, chunk),
                           chunk_method="docling_hybrid", chunk_settings=settings,
                           ordinal=ordinal, docling_metadata=metadata)
            passage["passage_id"] = "p-" + utils.digest(passage)[:20]
            passages.append(passage)
            count += 1
        if not count:
            raise ValueError(f"No passages produced for {path.name}")
        if log:
            log(f"[{number:>{len(str(len(documents)))}}/{len(documents)}] {document['source_id']}: "
                f"{count} passages ({time.perf_counter() - started:.1f}s)")
    return passages


def load_passages(dataset_dir, scope=None):
    """Read passages.jsonl, rejecting passages from changed sources.

    Source metadata is always checked against sources.json. Content hashes are checked when
    the processed Docling JSON exists locally (a fresh clone has only passages.jsonl).
    A session scope keeps that session plus shared-program and university-wide sources.
    """
    dataset_dir = Path(dataset_dir)
    passages = utils.read_jsonl(dataset_dir / "passages.jsonl")
    sources = {s["slug"]: s for s in load_sources(dataset_dir)}
    if not passages or {p["source_id"] for p in passages} != set(sources):
        raise ValueError("Chunk the corpus (`python -m msai_qa.corpus`) so passages.jsonl "
                         "covers every source in sources.json")
    checksums = {slug: utils.file_sha256(path) for slug, source in sources.items()
                 if (path := docling_path(dataset_dir, source)).is_file()}
    for passage in passages:
        slug = passage["source_id"]
        if passage.get("source_metadata") != source_metadata(sources[slug]):
            raise ValueError(f"Source metadata changed since chunking ({slug}); rechunk the corpus")
        if slug in checksums and passage.get("source_sha256") != checksums[slug]:
            raise ValueError(f"Source content changed since chunking ({slug}); rechunk the corpus")
    if scope is not None:
        if scope not in SESSION_SCOPES:
            raise ValueError("Scope must be regular_session, special_session, or None")
        passages = [p for p in passages
                    if p["scope"] in {scope, "both_sessions", "university_wide"}]
    if not passages:
        raise ValueError("No passages match the selected scope")
    return passages


# --------------------------------------------------------------------------- source review
# Manual fidelity/applicability review of sources (not yet wired into the notebooks).

def source_review_key(document):
    """Identify extracted content and applicability independently of chunk settings.

    Parser versions, download times, and raw HTML changes alone do not change fidelity.
    """
    fields = ("source_id", "source_url", "title", "text", "blocks", "headings", "tables", "pages",
              "scope", "catalog_year", "edition_applicability", "role")
    return utils.digest({key: document.get(key) for key in fields})


def source_review(document, reviews):
    """Resolve a saved manual decision; changed content needs a fresh fidelity check."""
    saved = reviews.get(document["source_id"], {})
    if saved.get("extraction_sha256") == source_review_key(document):
        return saved
    return {"source_id": document["source_id"], "decision": "pending",
            "reviewer": "", "reviewed_at": None,
            "notes": "Extraction/applicability changed; check source fidelity." if saved else ""}


def select_passages(passages, scope="regular_session", catalog_year=None, allow_unreviewed=False,
                    include_undated_guidance=True):
    """Exact editions plus explicitly reviewed, supplementary undated guidance.

    An unknown program/catalog year never qualifies as undated guidance automatically.
    Undated guidance is context, not proof of an edition-specific requirement.
    """
    selected = [p for p in passages if p.get("role") != "discovery"
                and p.get("scope") in (scope, "university_wide")
                and (p.get("review_status") == "approved"
                     or (allow_unreviewed and p.get("review_status") == "pending"))
                and (catalog_year is None or p.get("catalog_year") == catalog_year
                     or (include_undated_guidance and p.get("catalog_year") is None
                         and p.get("edition_applicability") == "undated_guidance"
                         and p.get("role") in {"policy_guidance", "supporting_document"}))]
    if not selected:
        raise ValueError("No eligible passages. Review sources first, or explicitly enable preview.")
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", default=paths.DEFAULT_DATASET, help="folder under data/")
    parser.add_argument("--max-tokens", type=int, default=320,
                        help="passage budget in BGE tokens, including the source title (default 320)")
    parser.add_argument("--progress", action="store_true",
                        help="report each source as it is chunked, with its passage count and time")
    args = parser.parse_args(argv)
    from transformers import AutoTokenizer

    log = (lambda line: print(line, flush=True)) if args.progress else None
    dataset_dir = paths.dataset_dir(args.dataset)
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL, use_fast=True)
    if log:
        log(f"Loading {len(load_sources(dataset_dir))} Docling documents...")
    documents = load_documents(dataset_dir)
    if log:
        log(f"Chunking with a {args.max_tokens}-token budget:")
    passages = hybrid_passages(dataset_dir, documents, tokenizer, args.max_tokens, log=log)
    utils.write_jsonl(dataset_dir / "passages.jsonl", passages)
    if not log:  # --progress already listed each source's count.
        for document in documents:
            count = sum(p["source_id"] == document["source_id"] for p in passages)
            print(f"{count:>5}  {document['source_id']}")
    print(f"Wrote {len(passages)} passages from {len(documents)} sources to "
          f"{(dataset_dir / 'passages.jsonl').relative_to(paths.PROJECT_DIR)}")


if __name__ == "__main__":
    main()
