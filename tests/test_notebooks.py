"""Execute notebooks 01-06 end to end with model, converter, and tokenizer doubles.

No network: requests, Docling conversion, itables, HybridChunker, BGE, Qwen, and NLI are replaced.
"""

import ast
import contextlib
import io
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fixtures import (DATASET, PROJECT, FakeEmbedder, FakeNLI, FakeQwen, FakeTokenizer, create_dataset,
                      export_passages, run_notebook, temporary_workspace, write_prompts)
from test_collection import FakeConverter

from msai_qa import analysis, collection, discovery, gates, generation, retrieval, utils

NOTEBOOKS = PROJECT / 'notebooks'


def quiet():
    stack = contextlib.ExitStack()
    stack.enter_context(patch('IPython.display.display'))
    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
    return stack


def fake_transformers():
    return {'transformers': SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=FakeTokenizer())))}


# Every literal setting of notebooks 01 and 02, pinned so the values saved in a committed notebook
# (e.g. after a real run) never affect the tests. notebook_settings() checks that none is missing.
COLLECTION_SETTINGS = {'DATASET': DATASET, 'SOURCE_SLUG': 'ms-ai-regular-session', 'FETCH': False,
                       'SAVE_TO_DATASET': False}
REVIEW_SETTINGS = {'DATASET': DATASET, 'PAGE_SIZE': 20, 'MIN_SCORE': 0.0, 'REVIEW': None, 'PAGE': 1,
                   'CANDIDATE': 1, 'BLOCKED_PAGE': 1, 'PREAPPROVE_RANKS': 0, 'DECISIONS': {},
                   'SAVE_DECISIONS': False, 'ADD_TO_SOURCES': False}


def notebook_settings(path):
    """Names of the top-level UPPER_CASE assignments of literal values in a notebook."""
    names = set()
    for cell in json.loads(path.read_text(encoding='utf-8'))['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.parse(''.join(cell['source'])).body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id.isupper()):
                try:
                    ast.literal_eval(node.value)
                except ValueError:
                    continue
                names.add(node.targets[0].id)
    return names


def discovery_fixture(planning, catalog):
    """A small discovery_candidates.json: three fetched candidates and one blocked catalog link."""
    def candidate(url, score, title, content_type='text/html'):
        return {'url': url, 'final_url': url, 'title': title, 'labels': [title],
                'found_on': ['https://www.sjsu.edu/a/'], 'locations': ['main content'], 'depth': 1,
                'http_status': 200, 'content_type': content_type, 'words': 300, 'score': score,
                'queries_matched': 1, 'notes': [], 'review': 'pending',
                'top_queries': [{'query_id': 12, 'query': 'What GPA must be maintained?', 'lexical': score,
                                 'score': score, 'snippet': 'Maintain a 3.0 grade point average.'}]}
    return {
        'generated': '2026-12-01T10:00:00-0800',
        'settings': {'depth': 2, 'max_pages': 120, 'hosts': ['www.sjsu.edu'], 'embed': False,
                     'match_threshold': 0.35},
        'queries': ['What GPA must be maintained?'],
        'stats': {'discovery_rows': 10, 'unique_in_scope_links': 5, 'pages_scored': 3,
                  'blocked_hosts': {'catalog.sjsu.edu': 'bot challenge'}, 'network_requests': 0,
                  'skipped': {'out of scope': 2}},
        'query_coverage': [{'query_id': 12, 'query': 'What GPA must be maintained?',
                            'best_corpus': {'doc': 'regular', 'score': 0.1},
                            'best_candidate': {'url': planning, 'score': 0.9, 'snippet': 'Maintain a 3.0.'},
                            'candidate_improves': True}],
        # Deliberately out of score order: the notebook sorts.
        'candidates': [candidate('https://www.sjsu.edu/cmpe/ms-ai/old.php', 0.2, 'Old'),
                       candidate(planning, 0.9, 'Academic Planning | GAPE'),
                       candidate('https://www.sjsu.edu/gape/x.pdf', 0.4, 'Form', 'application/pdf')],
        'blocked_links': [{'url': catalog, 'labels': ['Grading'], 'found_on': ['https://www.sjsu.edu/a/'],
                           'depth': 2, 'link_score': 6.0, 'notes': [], 'reason': 'bot challenge',
                           'review': 'pending'}],
    }


class NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_01_previews_one_source_without_writing_to_the_dataset(self):
        html = (b'<html><head><title>Regular</title></head><body><nav><a href="/x">Nav</a></nav>'
                b'<main><h1>Requirements</h1><p>Thirty units.</p><a href="rules">Rules</a></main></body></html>')
        notebook = NOTEBOOKS / '01_source_collection.ipynb'
        self.assertEqual(notebook_settings(notebook) - {'PROJECT_PATH'}, set(COLLECTION_SETTINGS),
                         'Pin every notebook 01 setting in COLLECTION_SETTINGS')
        with temporary_workspace() as root, quiet(), \
                patch.object(collection, 'new_converter', return_value=FakeConverter()), \
                patch('tempfile.TemporaryDirectory', side_effect=temporary_workspace), \
                patch('requests.get') as get:
            def collect(**settings):
                return run_notebook(notebook, {**COLLECTION_SETTINGS, 'PROJECT_PATH': str(root), **settings})

            dataset, _ = create_dataset(root, processed=False)
            (dataset / 'raw').mkdir()
            (dataset / 'raw/regular.html').write_bytes(html)
            (dataset / 'raw/catalog.pdf').write_bytes(b'%PDF-1.7 fixture; conversion is mocked.')
            env = collect()
            get.assert_not_called()  # FETCH=False reuses the saved page.
            self.assertEqual([link['location'] for link in env['links']], ['navigation', 'main content'])
            self.assertIn('Thirty units.', env['cleaned_html'])
            self.assertIn('section_header', set(env['items']['label']))
            self.assertFalse((dataset / 'processed').exists())

            env = collect(SAVE_TO_DATASET=True, SOURCE_SLUG='ms-ai-catalog-2026-27')
            self.assertIsNone(env['cleaned_html'])  # PDFs are converted as supplied.
            self.assertTrue((dataset / 'processed/catalog.json').is_file())

    def test_02_reviews_candidates_and_drafts_sources_for_approved_pages(self):
        catalog = 'https://catalog.sjsu.edu/content.php?catoid=23&navoid=9'
        planning = 'https://www.sjsu.edu/gape/academic-planning/index.php'
        notebook = NOTEBOOKS / '02_discovery_review.ipynb'
        self.assertEqual(notebook_settings(notebook) - {'PROJECT_PATH'}, set(REVIEW_SETTINGS),
                         'Pin every notebook 02 setting in REVIEW_SETTINGS')
        with temporary_workspace() as root, quiet(), patch.dict(sys.modules, {'itables': None}):
            def review(**settings):
                return run_notebook(notebook, {**REVIEW_SETTINGS, 'PROJECT_PATH': str(root), **settings})

            dataset, sources = create_dataset(root, processed=False)
            path = dataset / 'discovery_candidates.json'
            utils.write_json(path, discovery_fixture(planning, catalog))
            saved = path.read_text(encoding='utf-8')

            env = review()
            self.assertEqual(list(env['candidates']['score']), [0.9, 0.4, 0.2])  # best first
            self.assertEqual(env['candidate']['url'], planning)  # rank 1
            self.assertEqual(list(env['blocked']['edition']), ['2026-27'])
            self.assertEqual((env['top_ranked'], env['drafts']), ([], []))  # PREAPPROVE_RANKS = 0
            self.assertEqual(path.read_text(encoding='utf-8'), saved)  # preview only

            sources_path = dataset / 'sources.json'
            listed = sources_path.read_text(encoding='utf-8')
            env = review(DECISIONS={planning: 'approved'}, ADD_TO_SOURCES=True)
            self.assertEqual((env['unsaved'], env['drafts']), ([planning], []))  # unsaved approvals are not drafted
            self.assertEqual(sources_path.read_text(encoding='utf-8'), listed)

            # Pre-approve ranks 1-3 (planning, x.pdf, old.php); DECISIONS overrides rank 2.
            env = review(REVIEW='pending', CANDIDATE='https://www.sjsu.edu/gape/x.pdf', PREAPPROVE_RANKS=3,
                         SAVE_DECISIONS=True, DECISIONS={catalog: ('approved', 'grading rules'),
                                                         'https://www.sjsu.edu/gape/x.pdf': 'rejected'})
            expected = {planning: 'pre-approved', 'https://www.sjsu.edu/gape/x.pdf': 'rejected',
                        'https://www.sjsu.edu/cmpe/ms-ai/old.php': 'pre-approved', catalog: 'approved'}
            reviews = {item['url']: item['review'] for item in discovery.reviewed_items(
                discovery.load_candidates(path))}
            self.assertEqual(reviews, expected)

            # Edit sources.json after setup ran, then rerun only section 7: the edit is kept.
            edited = utils.read_json(sources_path)
            edited[0]['desc'] = 'Edited by hand'
            utils.write_json(sources_path, edited)
            last = json.loads(notebook.read_text(encoding='utf-8'))['cells'][-1]
            (root / 'section7.ipynb').write_text(json.dumps({'cells': [last]}), encoding='utf-8')
            run_notebook(root / 'section7.ipynb', {'ADD_TO_SOURCES': True}, env)
            written = utils.read_json(sources_path)
            self.assertEqual(written[0]['desc'], 'Edited by hand')
            self.assertEqual([(s['slug'], s['discovery_review']) for s in written[len(sources):]],
                             [('old', 'pre-approved'), ('academic-planning', 'pre-approved'),
                              ('catalog-catoid-23-navoid-9', 'approved')])
            self.assertEqual(env['fetched'], ['old', 'academic-planning'])
            self.assertEqual(env['by_hand'], ['catalog-catoid-23-navoid-9'])

            # Rerunning the cutoff changes only pending pages: the rejected rank 2 stays rejected.
            env = review(REVIEW='rejected', PREAPPROVE_RANKS=3, SAVE_DECISIONS=True, ADD_TO_SOURCES=True)
            self.assertEqual(list(env['shown']['url']), ['https://www.sjsu.edu/gape/x.pdf'])
            self.assertEqual(env['changed'], [])
            reviews = {item['url']: item['review'] for item in discovery.reviewed_items(
                discovery.load_candidates(path))}
            self.assertEqual(reviews, expected)
            self.assertEqual(env['drafts'], [])  # approved and pre-approved pages are sources now

    def test_03_previews_chunks_and_compares_with_the_saved_export(self):
        meta = Mock()
        meta.model_dump.return_value = {'headings': ['Requirements'], 'doc_items': [
            {'self_ref': '#/texts/1', 'label': 'text', 'prov': [{'page_no': 1}]}]}
        meta.doc_items = []
        chunker = Mock()
        chunker.chunk.return_value = [SimpleNamespace(text='Six units.', meta=meta)]
        chunker.contextualize.return_value = 'Requirements\nSix units.'
        modules = {**fake_transformers(),
                   'docling_core.transforms.chunker.hybrid_chunker': SimpleNamespace(
                       HybridChunker=Mock(return_value=chunker)),
                   'docling_core.transforms.chunker.tokenizer.huggingface': SimpleNamespace(
                       HuggingFaceTokenizer=Mock())}
        with temporary_workspace() as root, quiet(), patch.dict(sys.modules, modules):
            create_dataset(root)
            env = run_notebook(NOTEBOOKS / '03_corpus_exploration.ipynb', {'PROJECT_PATH': str(root)})
            self.assertEqual({p['source_id'] for p in env['passages']},
                             {'ms-ai-regular-session', 'ms-ai-catalog-2026-27'})
            self.assertEqual(env['passage']['pages'], [1])
            self.assertFalse(env['comparison']['saved'].any())  # No passages.jsonl yet.

    def test_04_05_06_smoke_runs_feed_the_analysis_playground(self):
        qwen = FakeQwen()
        with temporary_workspace() as root, quiet(), patch.dict(sys.modules, fake_transformers()), \
                patch.object(retrieval, 'load_embedder', return_value=FakeEmbedder()), \
                patch.object(generation, 'load_qwen', return_value=qwen) as load_qwen, \
                patch.object(gates, 'load_nli', return_value=FakeNLI()):
            dataset, _ = create_dataset(root)
            export_passages(dataset)
            write_prompts(root)

            rag = run_notebook(NOTEBOOKS / '04_rag_smoke_test.ipynb', {'PROJECT_PATH': str(root)})
            load_qwen.assert_called_with(None, n_gpu_layers=0)
            self.assertIsNone(rag['draft']['generation_error'])
            self.assertEqual(len(rag['draft']['answer']['claims']), 1)
            self.assertTrue((dataset / 'indexes').is_dir())

            smoke = run_notebook(NOTEBOOKS / '05_pipeline_smoke_test.ipynb',
                                 {'PROJECT_PATH': str(root), 'RUN_NAME': 'smoke-fixture'})
            run_dir = root / 'evaluation/results/smoke/smoke-fixture'
            self.assertEqual(len(smoke['predictions']), 6)
            self.assertTrue(all(p['accepted'] for p in smoke['predictions']))
            self.assertEqual(smoke['config']['corpus_format'], 'docling_json')
            self.assertTrue((run_dir / 'results/checkpoints').is_dir())
            self.assertEqual(smoke['smoke_analysis']['metrics']['labeled'].sum(), 0)

            # RUN_DIR None picks the most recent run (notebook 05's), whatever run the notebook is set to.
            playground = run_notebook(NOTEBOOKS / '06_analysis_playground.ipynb',
                                      {'PROJECT_PATH': str(root), 'SAVE': True, 'RUN_DIR': None})
            self.assertEqual(playground['run']['run_dir'], run_dir)  # The most recent run.
            self.assertEqual(set(playground['run_analysis']['metrics'].index),  # notebook 05: one seed-42 draft each
                             {('sampled', mode) for mode in analysis.ALL_MODES})
            self.assertEqual(set(playground['figures']), {'corpus', 'acceptance_latency', 'gate_outcomes',
                                                          'gate_agreement', 'human_quality'})
            self.assertTrue((playground['output_dir'] / 'metrics.csv').is_file())
            checks = playground['checks']['checks'].set_index('check')['status']
            self.assertEqual(checks['structure'], 'ok')
            self.assertTrue((playground['output_dir'] / 'run_checks.csv').is_file())
            self.assertTrue((playground['output_dir'] / 'plots/human_quality.svg').is_file())


if __name__ == '__main__':
    unittest.main()
