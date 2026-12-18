"""Docling corpus loading, chunking, passage validation, source review, and CUDA selection.

No downloads or model inference: chunker, tokenizer, and model classes are doubles.
"""

import copy
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fixtures import (create_dataset, export_passages, temporary_workspace,
                      write_docling)

from msai_qa import corpus, gates, generation, retrieval, utils


class CorpusTests(unittest.TestCase):
    def test_manifest_controls_corpus_and_preserves_source_metadata(self):
        with temporary_workspace() as root:
            dataset, sources = create_dataset(root)
            write_docling(dataset / 'processed/unlisted.json', 'Unlisted', 'Never include this document.')
            documents = corpus.load_documents(dataset)
            self.assertEqual(len(documents), 3)
            catalog = documents[0]
            self.assertEqual(catalog['docling_path'], 'processed/catalog.json')
            self.assertIn('Complete at least six units', catalog['text'])
            self.assertEqual(catalog['source_metadata']['custom_note'], sources[0]['custom_note'])
            self.assertEqual(catalog['scope'], 'both_sessions')
            self.assertEqual(catalog['catalog_year'], '2026-2027')
            self.assertIsNone(documents[1]['catalog_year'])
            self.assertEqual(documents[2]['scope'], 'special_session')
            for document in documents:
                self.assertNotIn('review_status', document)

    def test_discovery_review_is_bookkeeping_outside_passages(self):
        source = {'slug': 'grad', 'url': 'https://www.sjsu.edu/gape/', 'format': 'html',
                  'raw_path': 'raw/grad.html', 'title': 'Graduation'}
        pre_approved = corpus.source_metadata({**source, 'discovery_review': 'pre-approved'})
        self.assertNotIn('discovery_review', pre_approved)
        self.assertEqual(pre_approved, corpus.source_metadata({**source, 'discovery_review': 'approved'}))

    def test_sources_need_known_formats_and_distinct_filenames(self):
        with temporary_workspace() as root:
            dataset, sources = create_dataset(root, processed=False)
            utils.write_json(dataset / 'sources.json', [{**sources[0], 'format': 'docx'}])
            with self.assertRaisesRegex(ValueError, 'Unsupported format'):
                corpus.load_sources(dataset)
            utils.write_json(dataset / 'sources.json', [sources[1], {**sources[2], 'raw_path': 'raw/regular.html'}])
            with self.assertRaisesRegex(ValueError, 'collide'):
                corpus.load_sources(dataset)

    def test_missing_docling_json_fails_instead_of_silently_shrinking_corpus(self):
        with temporary_workspace() as root:
            dataset, _ = create_dataset(root)
            (dataset / 'processed/special.json').unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'msai_qa.collection'):
                corpus.load_documents(dataset)

    def test_passages_reject_stale_sources_and_load_without_processed_files(self):
        with temporary_workspace() as root:
            dataset, sources = create_dataset(root)
            export_passages(dataset)
            self.assertEqual(len(corpus.load_passages(dataset)), 3)
            regular = corpus.load_passages(dataset, 'regular_session')
            self.assertEqual({p['source_id'] for p in regular},
                             {'ms-ai-catalog-2026-27', 'ms-ai-regular-session'})
            write_docling(dataset / 'processed/catalog.json', 'Changed requirements', 'Nine units.')
            with self.assertRaisesRegex(ValueError, 'content changed'):
                corpus.load_passages(dataset)
            # A fresh clone has passages.jsonl but no processed JSON: metadata is still checked.
            for path in (dataset / 'processed').iterdir():
                path.unlink()
            self.assertEqual(len(corpus.load_passages(dataset)), 3)
            sources[0]['url'] += '&revised=1'
            utils.write_json(dataset / 'sources.json', sources)
            with self.assertRaisesRegex(ValueError, 'metadata changed'):
                corpus.load_passages(dataset)
            utils.write_json(dataset / 'sources.json', sources[:2])
            with self.assertRaisesRegex(ValueError, 'covers every source'):
                corpus.load_passages(dataset)

    def test_hybrid_chunks_saved_docling_json_and_keeps_metadata_and_pdf_pages(self):
        from docling_core.types.doc import DoclingDocument
        heading_only = chunk_double('', ['Master\'s Requirements (33 units)'], [{'prov': [{'page_no': 3}]}])
        body = chunk_double('Six units unless approved otherwise.', ['Requirements'],
                            [{'prov': [{'page_no': 2}, {'page_no': 1}]}, {'prov': [{'page_no': 2}]}, {'prov': []}])
        chunker = Mock()
        chunker.chunk.side_effect = lambda dl_doc: [copy.deepcopy(heading_only), copy.deepcopy(body)]
        chunker.contextualize.side_effect = lambda chunk: '\n'.join(chunk.meta.headings) + '\n' + chunk.text
        hybrid_chunker = Mock(return_value=chunker)
        modules = {
            'docling_core.transforms.chunker.hybrid_chunker': SimpleNamespace(
                HybridChunker=hybrid_chunker),
            'docling_core.transforms.chunker.tokenizer.huggingface': SimpleNamespace(
                HuggingFaceTokenizer=Mock()),
        }
        tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split())
        # Link extraction needs real Docling items; it has its own test below.
        with temporary_workspace() as root, patch.dict(sys.modules, modules), \
                patch.object(corpus, 'chunk_links', return_value=[]):
            dataset, _ = create_dataset(root)
            documents = corpus.load_documents(dataset)
            with patch.object(corpus, 'load_docling', wraps=corpus.load_docling) as load:
                rows = corpus.hybrid_passages(dataset, documents, tokenizer)
            self.assertEqual(len(rows), 3)  # one per source: each heading-only chunk was merged
            self.assertTrue(hybrid_chunker.call_args.kwargs['always_emit_headings'])
            self.assertIn('serializer_provider', hybrid_chunker.call_args.kwargs)
            self.assertTrue(all(call.args[0].suffix == '.json' for call in load.call_args_list))
            chunked = [call.kwargs['dl_doc'] for call in chunker.chunk.call_args_list]
            self.assertTrue(all(isinstance(doc, DoclingDocument) for doc in chunked))
            self.assertEqual(rows[0]['source_metadata']['custom_note'], 'Retain this source field')
            self.assertEqual(rows[0]['source_url'], documents[0]['url'])
            self.assertEqual(rows[0]['docling_path'], 'processed/catalog.json')
            self.assertEqual(rows[0]['text'], 'Six units unless approved otherwise.')
            self.assertEqual(rows[0]['context'], "Catalog\n\nMaster's Requirements (33 units)\nRequirements\n"
                                                 "Six units unless approved otherwise.")
            self.assertEqual(rows[0]['headings'], ["Master's Requirements (33 units)", 'Requirements'])
            self.assertEqual(rows[0]['pages'], [1, 2, 3])
            self.assertEqual(rows[0]['links'], [])
            self.assertEqual(rows[0]['chunk_settings']['link_targets'], 'metadata')
            self.assertNotIn('review_status', rows[0])
            self.assertEqual(len({p['passage_id'] for p in rows}), 3)
            logged = []
            self.assertEqual(corpus.hybrid_passages(dataset, documents, tokenizer, log=logged.append), rows)
            self.assertEqual([line.split(' (')[0] for line in logged],
                             ['[1/3] ms-ai-catalog-2026-27: 1 passages', '[2/3] ms-ai-regular-session: 1 passages',
                              '[3/3] ms-ai-special-session: 1 passages'])
            (dataset / 'processed/catalog.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'Docling JSON changed'):
                corpus.hybrid_passages(dataset, documents, tokenizer)

    def test_heading_only_chunks_join_the_next_chunk_and_closing_ones_become_text(self):
        def merged(*chunks):
            return [(c.text, c.meta.headings, c.meta.doc_items) for c in corpus.merge_heading_chunks(list(chunks))]
        self.assertEqual(merged(chunk_double('', ['Catalog'], ['h1']), chunk_double('', ['Units (33)', ''], ['h2']),
                                chunk_double('Core list.', ['Catalog', 'Core'], ['t1']),
                                chunk_double('Electives.', ['Plan B'], ['t2']),
                                chunk_double('', ['Catalog', 'Total Units (33)'], ['h3']),
                                chunk_double('', ['Form 09.2016'], ['h4'])),
                         [('Core list.', ['Catalog', 'Units (33)', 'Core'], ['h1', 'h2', 't1']),
                          ('Electives.', ['Plan B'], ['t2']),
                          ('Total Units (33)\nForm 09.2016', ['Catalog'], ['h3', 'h4'])])
        self.assertEqual(merged(chunk_double('', ['Only a heading'], ['h1'])), [('Only a heading', [], ['h1'])])
        self.assertEqual(merged(chunk_double('Body.', ['A'], ['t1']), chunk_double('', [''], ['h1'])),
                         [('Body.', ['A'], ['t1'])])
        self.assertEqual(merged(), [])

    def test_link_targets_leave_chunk_text_and_stay_as_metadata(self):
        from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
        from docling_core.types.doc import DocItemLabel, DoclingDocument
        document = DoclingDocument(name='candidacy')
        document.add_heading('Advancement to Candidacy')
        paragraph = document.add_inline_group()
        document.add_text(label=DocItemLabel.TEXT, text='The ', parent=paragraph)
        document.add_text(label=DocItemLabel.TEXT, text='Petition [pdf] ', parent=paragraph,
                          hyperlink='https://www.sjsu.edu/gape/docs/Petition.pdf')
        document.add_text(label=DocItemLabel.TEXT, text='is the university contract.', parent=paragraph)
        document.add_text(label=DocItemLabel.TEXT, text='See the guide.',
                          hyperlink='https://www.sjsu.edu/gape/guide/')
        chunks = list(HierarchicalChunker(serializer_provider=corpus.chunk_serializer())
                      .chunk(dl_doc=document))
        text = '\n'.join(chunk.text for chunk in chunks)
        self.assertIn('The Petition [pdf] is the university contract.', text)
        self.assertNotIn('https://', text)
        self.assertEqual([link for chunk in chunks for link in corpus.chunk_links(document, chunk)],
                         [{'text': 'Petition [pdf]', 'url': 'https://www.sjsu.edu/gape/docs/Petition.pdf'},
                          {'text': 'See the guide.', 'url': 'https://www.sjsu.edu/gape/guide/'}])

    def test_tables_serialize_one_line_per_row_with_header_labels(self):
        from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
        from docling_core.types.doc import DoclingDocument, TableCell, TableData

        def cell(text, row, col, span=1, header=False):
            return TableCell(text=text, start_row_offset_idx=row, end_row_offset_idx=row + 1,
                             start_col_offset_idx=col, end_col_offset_idx=col + span,
                             col_span=span, column_header=header)

        document = DoclingDocument(name='cohort')
        # A merged title row, an unflagged header row, two data rows, and a two-part note row.
        document.add_table(data=TableData(num_rows=5, num_cols=3, table_cells=[
            cell('Fall 2025 Cohort #5', 0, 0, span=3),
            cell('Semester', 1, 0), cell('Course', 1, 1), cell('Units', 1, 2),
            cell('Fall 2025', 2, 0), cell('ISE 201', 2, 1), cell('3', 2, 2),
            cell('Spring 2026', 3, 0), cell('CMPE 252', 3, 1), cell('', 3, 2),
            cell('Meets on Tuesdays.', 4, 0, span=2), cell('*Ramp course', 4, 2)]))
        # No header: a row holding digits is data, not labels.
        document.add_table(data=TableData(num_rows=2, num_cols=2, table_cells=[
            cell('Spring', 0, 0), cell('Opens July 1', 0, 1),
            cell('Fall', 1, 0), cell('Opens August 1', 1, 1)]))
        # A flagged header row wins even when it holds digits.
        document.add_table(data=TableData(num_rows=2, num_cols=2, table_cells=[
            cell('Term', 0, 0, header=True), cell('Fall 2027 Deadline', 0, 1, header=True),
            cell('Artificial Intelligence', 1, 0), cell('May 1, 2027', 1, 1)]))
        # An empty corner above row labels, and a merged cell under both labels it spans.
        document.add_table(data=TableData(num_rows=3, num_cols=3, table_cells=[
            cell('', 0, 0), cell('**Application Deadline**', 0, 1), cell('Document Deadline', 0, 2),
            cell('Spring 2027', 1, 0), cell('October 1, 2026', 1, 1), cell('October 20, 2026', 1, 2),
            cell('Summer 2027', 2, 0), cell('Closed', 2, 1, span=2)]))
        # Key-value rows and a one-column list have no header.
        document.add_table(data=TableData(num_rows=2, num_cols=2, table_cells=[
            cell('Vote:', 0, 0), cell('11-0-0', 0, 1), cell('Present:', 1, 0), cell('Amante, Bruck', 1, 1)]))
        document.add_table(data=TableData(num_rows=3, num_cols=1, table_cells=[
            cell('Australia', 0, 0), cell('Bermuda', 1, 0), cell('Botswana', 2, 0)]))
        chunks = list(HierarchicalChunker(serializer_provider=corpus.chunk_serializer())
                      .chunk(dl_doc=document))
        self.assertEqual([chunk.text for chunk in chunks], [
            'Fall 2025 Cohort #5\n'
            'Semester: Fall 2025; Course: ISE 201; Units: 3\n'
            'Semester: Spring 2026; Course: CMPE 252\n'
            'Meets on Tuesdays. | *Ramp course',
            'Spring | Opens July 1\nFall | Opens August 1',
            'Term: Artificial Intelligence; Fall 2027 Deadline: May 1, 2027',
            'Spring 2027; Application Deadline: October 1, 2026; Document Deadline: October 20, 2026\n'
            'Summer 2027; Application Deadline / Document Deadline: Closed',
            'Vote: | 11-0-0\nPresent: | Amante, Bruck',
            'Australia\nBermuda\nBotswana'])
        serializer = corpus.chunk_serializer().get_serializer(document).table_serializer
        self.assertEqual(serializer.get_header_and_body_lines(table_text=chunks[1].text),
                         ([], ['Spring | Opens July 1\n', 'Fall | Opens August 1\n']))

    def test_long_table_splits_between_rows(self):
        from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
        from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
        from docling_core.types.doc import DoclingDocument, TableCell, TableData
        from transformers import AutoTokenizer

        rows = [('Semester', 'Course')] + [(f'Term {i}', f'CMPE {200 + i}') for i in range(40)]
        cells = [TableCell(text=text, start_row_offset_idx=r, end_row_offset_idx=r + 1,
                           start_col_offset_idx=c, end_col_offset_idx=c + 1)
                 for r, row in enumerate(rows) for c, text in enumerate(row)]
        document = DoclingDocument(name='schedule')
        document.add_table(data=TableData(num_rows=len(rows), num_cols=2, table_cells=cells))
        tokenizer = AutoTokenizer.from_pretrained(retrieval.EMBED_MODEL)
        chunker = HybridChunker(tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=64),
                                serializer_provider=corpus.chunk_serializer())
        texts = [chunk.text for chunk in chunker.chunk(dl_doc=document)]
        self.assertGreater(len(texts), 1)
        lines = [line for text in texts for line in text.splitlines() if line]
        self.assertEqual(lines, [f'Semester: Term {i}; Course: CMPE {200 + i}' for i in range(40)])
        self.assertFalse(any('| - |' in text for text in texts))

    def test_chunk_pages_come_from_real_docling_provenance(self):
        with temporary_workspace() as root:
            write_docling(root / 'doc.json', 'Units', 'Thirty units.', page=3)
            document = corpus.load_docling(root / 'doc.json')
            metadata = {'doc_items': [item.model_dump(mode='json') for item, _ in document.iterate_items()]}
            self.assertEqual(corpus.chunk_pages(metadata), [3])

    def test_cli_writes_passages_for_the_named_dataset(self):
        with temporary_workspace() as root:
            dataset, _ = create_dataset(root)
            fake_rows = [{'source_id': 'ms-ai-catalog-2026-27', 'passage_id': 'p-1'}]
            transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=Mock()))
            with patch.object(corpus.paths, 'PROJECT_DIR', root), \
                    patch.object(corpus.paths, 'dataset_dir', return_value=dataset) as dataset_dir, \
                    patch.object(corpus, 'hybrid_passages', return_value=fake_rows) as chunk, \
                    patch.dict(sys.modules, {'transformers': transformers}), \
                    patch('builtins.print'):
                corpus.main(['--max-tokens', '256'])
            dataset_dir.assert_called_once_with('sjsu_msai_pages')
            self.assertEqual(chunk.call_args.args[3], 256)
            self.assertEqual(utils.read_jsonl(dataset / 'passages.jsonl'), fake_rows)


class ChunkMeta(SimpleNamespace):
    def model_dump(self, mode=None):
        return {'headings': self.headings, 'doc_items': [i for i in self.doc_items if isinstance(i, dict)]}


def chunk_double(text, headings, doc_items):
    """A Docling chunk whose metadata dump follows its (possibly merged) headings and items."""
    return SimpleNamespace(text=text, meta=ChunkMeta(headings=headings, doc_items=doc_items))


def passage(pid="p-1", **overrides):
    return {"passage_id": pid, "context": "At least six units from the same specialization.",
            "source_id": "requirements", "scope": "regular_session", "role": "program",
            "review_status": "approved", "catalog_year": None, **overrides}


class SourceReviewTests(unittest.TestCase):
    def test_source_approval_survives_chunk_changes_but_not_changed_extraction(self):
        original = {"source_id": "requirements", "text": "Six units.",
                    "scope": "regular_session", "catalog_year": None}
        saved = {"source_id": "requirements", "decision": "approved", "notes": "Checked.",
                 "extraction_sha256": corpus.source_review_key(original)}
        reviews = {"requirements": saved}
        rechunked = {**original, "chunk_settings": {"max_tokens": 200, "overlap": 20},
                     "retrieved_at": "later", "parser_version": "new", "sha256": "new-html"}
        self.assertEqual(corpus.source_review(rechunked, reviews)["decision"], "approved")
        for field, value in (("text", "Different units"), ("catalog_year", "2026-2027"),
                             ("scope", "special_session"), ("tables", [{"text": "New rule"}])):
            changed = {**original, field: value}
            self.assertEqual(corpus.source_review(changed, reviews)["decision"], "pending")
        self.assertEqual(corpus.source_review(original, {})["decision"], "pending")
        self.assertEqual(saved["decision"], "approved")  # History is not overwritten.

    def test_pending_requires_explicit_preview_and_excluded_never_enters(self):
        rows = [passage("approved"), passage("pending", review_status="pending"),
                passage("excluded", review_status="excluded"),
                passage("other-offering", scope="special_session"),
                passage("discovery", role="discovery")]
        self.assertEqual([p["passage_id"] for p in corpus.select_passages(rows)], ["approved"])
        self.assertEqual([p["passage_id"] for p in corpus.select_passages(rows, allow_unreviewed=True)],
                         ["approved", "pending"])
        with self.assertRaises(ValueError):
            corpus.select_passages(rows, catalog_year="2026-2027")

    def test_exact_edition_can_include_only_explicit_supplementary_guidance(self):
        rows = [passage("catalog", catalog_year="2026-2027", role="catalog"),
                passage("old-catalog", catalog_year="2025-2026", role="catalog"),
                passage("unknown-catalog", role="catalog"), passage("unknown-program"),
                passage("unreviewed-guidance", role="policy_guidance"),
                passage("guidance", role="policy_guidance", scope="university_wide",
                        edition_applicability="undated_guidance"),
                passage("misclassified-program", edition_applicability="undated_guidance")]
        self.assertEqual([p["passage_id"] for p in corpus.select_passages(rows, catalog_year="2026-2027")],
                         ["catalog", "guidance"])
        self.assertEqual([p["passage_id"] for p in corpus.select_passages(
            rows, catalog_year="2026-2027", include_undated_guidance=False)], ["catalog"])


class DeviceTests(unittest.TestCase):
    def test_embedding_llm_and_nli_choose_cuda_when_available(self):
        for available, device, layers in [(False, 'cpu', 0), (True, 'cuda', -1)]:
            with self.subTest(device=device):
                embedding_class = Mock()
                modules = {
                    'torch': SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available)),
                    'sentence_transformers': SimpleNamespace(SentenceTransformer=embedding_class),
                    'llama_cpp': SimpleNamespace(llama_supports_gpu_offload=lambda: True),
                }
                with patch.dict(sys.modules, modules), \
                        patch.object(generation, 'QwenSession') as session, \
                        patch.object(gates, 'NLIScorer') as nli:
                    retrieval.load_embedder()
                    embedding_class.assert_called_once_with(retrieval.EMBED_MODEL, device=device)
                    generation.load_qwen('model.gguf')
                    session.assert_called_once_with('model.gguf', layers, generation.LOCAL_MODEL)
                    gates.load_nli()
                    nli.assert_called_once_with(device=device)

    def test_explicit_cpu_layers_skip_the_cuda_probe(self):
        with patch.object(utils, 'cuda_device', side_effect=AssertionError('probed')), \
                patch.object(generation, 'QwenSession') as session:
            generation.load_qwen('model.gguf', n_gpu_layers=0)
            session.assert_called_once_with('model.gguf', 0, generation.LOCAL_MODEL)

    def test_named_model_downloads_its_own_gguf(self):
        download = Mock(return_value='/cache/qwen3-8b.gguf')
        with patch.dict(sys.modules, {'huggingface_hub': SimpleNamespace(hf_hub_download=download)}), \
                patch.object(generation, 'QwenSession') as session:
            generation.load_qwen(n_gpu_layers=0, model='Qwen3-8B')
        download.assert_called_once_with(repo_id='Qwen/Qwen3-8B-GGUF', filename='Qwen3-8B-Q4_K_M.gguf')
        session.assert_called_once_with('/cache/qwen3-8b.gguf', 0, 'Qwen3-8B')
        with self.assertRaisesRegex(ValueError, 'Unknown model'):
            generation.load_qwen('model.gguf', n_gpu_layers=0, model='Qwen3-80B')

    def test_cuda_with_cpu_only_llama_build_has_actionable_error(self):
        with patch.object(utils, 'cuda_device', return_value='cuda'), patch.dict(sys.modules, {
                'llama_cpp': SimpleNamespace(llama_supports_gpu_offload=lambda: False)}), \
                patch.object(generation, 'QwenSession') as session:
            with self.assertRaisesRegex(RuntimeError, 'GGML_CUDA=on'):
                generation.load_qwen('model.gguf')
            session.assert_not_called()


if __name__ == '__main__':
    unittest.main()
