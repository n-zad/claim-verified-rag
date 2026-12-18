"""Experiment runs, analysis, and notebook 07; no model weights, installs, Drive, or network."""

import copy
import contextlib
import importlib
import hashlib
import io
import json
import math
import os
import shutil
import sys
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fixtures import (PROJECT, FakeEmbedder, FakeNLI, FakeQwen, FakeTokenizer, run_notebook,
                      stored_modes, temporary_workspace)

from msai_qa import analysis, build_colab, experiment, gates, generation, labels, utils

NOTEBOOK = PROJECT / 'notebooks/07_colab_inference.ipynb'


def example_records():
    passage = {'passage_id': 'p-fixture', 'source_id': 'catalog',
               'source_url': 'https://catalog.sjsu.edu/program', 'title': 'Program',
               'context': 'Complete six units unless approved otherwise.', 'pages': [],
               'scope': 'regular_session', 'catalog_year': '2026-2027'}
    config = {'index': {'passage_ids': ['p-fixture']}}
    draft = {'draft_id': 'd1', 'question_id': 'q1', 'question': 'How many units?',
             'split': 'development', 'config': config, 'retrieved': [{**passage, 'score': 0.9}],
             'evidence': [passage],
             'answer': {'abstain': False, 'claims': [
                 {'claim_id': 'c1', 'text': 'Six units unless approved otherwise.', 'citations': ['p-fixture']}]},
             'generation_error': None}
    nli_details = [{'claim_id': 'c1', 'pairs': [
        {'passage_id': 'p-fixture', 'status': 'ok', 'entailment': 0.7, 'contradiction': 0.01}]}]
    predictions = [{'draft_id': 'd1', 'question_id': 'q1', 'split': 'development', 'mode': mode,
                    'accepted': True, 'answer': generation.render_answer(draft['answer']),
                    'gate_status': 'not_applicable' if mode == 'standard' else 'ok',
                    'gate_seconds': 0.01, 'total_seconds': 0.1,
                    'details': nli_details if mode == 'nli' else []}
                   for mode in experiment.MODES]
    return passage, draft, predictions


def labeled(draft, label='supported', **fields):
    annotation = experiment.annotation_template([draft])[0]
    annotation.update({'reviewed': True, 'reviewer': 'Human reviewer', 'expected_behavior': 'answer',
                       'draft_correct': True, 'evidence_sufficient': True, **fields})
    annotation['claims'][0]['label'] = label
    return annotation


class AnalysisTests(unittest.TestCase):
    def test_human_quality_is_undefined_without_labels(self):
        _, draft, predictions = example_records()
        unlabeled = analysis.analyze([draft], predictions, bootstrap_samples=10)
        self.assertTrue(unlabeled['metrics']['selective_accuracy'].isna().all())
        self.assertTrue((unlabeled['metrics']['labeled'] == 0).all())
        annotation = labeled(draft, gold_passage_ids=['p-fixture'])
        result = analysis.analyze([draft], predictions, [annotation], bootstrap_samples=10)
        self.assertTrue((stored_modes(result['metrics'])['selective_accuracy'] == 1).all())
        self.assertEqual(result['retrieval_recall']['packed_recall'].iloc[0], 1)
        self.assertEqual(result['retrieval_recall'][['mrr', 'ndcg']].iloc[0].tolist(), [1.0, 1.0])
        stale = {**annotation, 'draft_id': 'another-run'}
        with self.assertRaisesRegex(ValueError, 'another run'):
            analysis.analyze([draft], predictions, [stale], bootstrap_samples=10)

    def test_each_quality_metric_uses_the_drafts_with_the_labels_it_needs(self):
        _, draft, predictions = example_records()
        claims_only = labeled(draft, 'contradicted', expected_behavior=None, draft_correct=None,
                              evidence_sufficient=None)
        metrics = stored_modes(analysis.analyze([draft], predictions, [claims_only], bootstrap_samples=10)['metrics'])
        self.assertTrue((metrics['false_acceptance'] == 1).all())  # every mode accepted it
        self.assertTrue((metrics['unsupported_answer_rate'] == 1).all())
        self.assertTrue(metrics['selective_accuracy'].isna().all())
        self.assertTrue(metrics['behavior_accuracy'].isna().all())
        self.assertEqual((metrics['labeled'].sum(), metrics['fully_labeled'].sum()), (3, 0))
        correct_only = labeled(draft, None, expected_behavior=None, evidence_sufficient=None)
        metrics = stored_modes(analysis.analyze([draft], predictions, [correct_only], bootstrap_samples=10)['metrics'])
        self.assertTrue((metrics['selective_accuracy'] == 1).all())
        self.assertTrue(metrics['false_acceptance'].isna().all() and metrics['false_rejection'].isna().all())
        self.assertTrue(metrics['behavior_accuracy'].isna().all())
        # An abstention-expected question needs no correctness label to score an accepted answer.
        abstain = labeled(draft, None, expected_behavior='abstain', draft_correct=None, evidence_sufficient=None)
        metrics = stored_modes(analysis.analyze([draft], predictions, [abstain], bootstrap_samples=10)['metrics'])
        self.assertTrue((metrics['behavior_accuracy'] == 0).all())
        self.assertTrue((metrics['behavior_labeled'] == 1).all())
        unreviewed = {**labeled(draft), 'reviewed': False}
        metrics = analysis.analyze([draft], predictions, [unreviewed], bootstrap_samples=10)['metrics']
        self.assertTrue((metrics['labeled'] == 0).all())

    def test_several_drafts_per_question_are_grouped_by_decoding_and_resampled_by_question(self):
        _, base, base_predictions = example_records()
        drafts, predictions = [], []
        for question in ('q1', 'q2'):
            for decoding in generation.DECODINGS:
                name = generation.decoding_name(decoding)
                draft = {**copy.deepcopy(base), 'question_id': question, 'decoding': decoding,
                         'draft_id': f'{question}-{name}'}
                # The NLI gate accepts only sampled-42's drafts: it flips with the seed.
                for p in copy.deepcopy(base_predictions):
                    accepted = p['mode'] != 'nli' or name == 'sampled-42'
                    p.update(draft_id=draft['draft_id'], question_id=question, decoding=name, accepted=accepted,
                             answer=p['answer'] if accepted else generation.ABSTENTION)
                    predictions.append(p)
                drafts.append(draft)
        result = analysis.analyze(drafts, predictions, bootstrap_samples=10)
        metrics = result['metrics']
        self.assertEqual(list(metrics.index), [(kind, mode) for kind in ('greedy', 'sampled')
                                               for mode in analysis.ALL_MODES])
        nli = metrics.loc[('sampled', 'nli')]
        self.assertEqual((nli['questions'], nli['drafts'], nli['decodings']), (2, 6, 3))
        self.assertAlmostEqual(nli['acceptance_rate'], 1 / 3)
        self.assertEqual((nli['acceptance_min'], nli['acceptance_max']), (0.0, 1.0))
        self.assertTrue(metrics.loc[('greedy', 'nli')]['acceptance_sd'] != metrics.loc[('greedy', 'nli')]['acceptance_sd'])
        paired = result['paired'].set_index(['decoding_kind', 'mode'])
        self.assertEqual(paired.loc[('sampled', 'nli'), 'paired_n'], 2)  # questions, not the 6 drafts
        self.assertEqual(paired.loc[('sampled', 'nli'), 'drafts'], 6)
        self.assertAlmostEqual(paired.loc[('sampled', 'nli'), 'acceptance_difference'], -2 / 3)
        stability = result['stability'].set_index(['decoding_kind', 'mode'])['same_decision_every_draft']
        self.assertEqual((stability[('sampled', 'nli')], stability[('sampled', 'llm_judge')]), (0.0, 1.0))
        self.assertEqual(int(analysis.gate_agreement(result['results']).to_numpy().sum()), 8)
        self.assertEqual(len(result['labels']), 8)
        with self.assertRaisesRegex(ValueError, 'one draft per question and decoding'):
            analysis.analyze(drafts + [{**drafts[0], 'draft_id': 'again'}], predictions, bootstrap_samples=10)

    def test_execution_errors_are_separate_from_gate_only_false_rejection(self):
        _, draft, predictions = example_records()
        predictions[1].update(accepted=False, answer=generation.ABSTENTION, gate_status='error',
                              details=[{'claim_id': 'c1', 'pairs': [{'status': 'pair_too_long'}]}])
        result = analysis.analyze([draft], predictions, [labeled(draft)], bootstrap_samples=10)
        nli = result['metrics'].loc[('sampled', 'nli')]  # a draft without a decoding: one seed-42 sample
        self.assertEqual(nli['gate_errors'], 1)
        self.assertEqual(nli['false_rejection'], 1)
        self.assertEqual(nli['gate_only_supported'], 0)
        self.assertTrue(nli['gate_only_false_rejection'] != nli['gate_only_false_rejection'])
        errors = analysis.execution_errors(predictions)
        self.assertEqual(errors.to_dict('records'),
                         [{'question_id': 'q1', 'decoding': None, 'mode': 'nli', 'error_type': 'pair_too_long'}])
        review = analysis.error_review(result['results'])
        self.assertEqual(set(review['mode']), set(experiment.MODES))  # Modes disagree on q1.
        self.assertTrue((review['manual_cause'] == '').all())

    def test_combined_and_claim_level_gates_are_derived_from_stored_checks(self):
        passage, draft, _ = example_records()
        draft['answer']['claims'].append(
            {'claim_id': 'c2', 'text': 'Approval comes from the department chair.', 'citations': ['p-fixture']})
        # c1 passes both checks; c2 passes the judge and only a relaxed NLI threshold (0.1).
        nli = [{'claim_id': cid, 'sentence': 1, 'hypothesis': '', 'pairs': [
            {'passage_id': 'p-fixture', 'status': 'ok', 'entailment': e, 'contradiction': 0.01}]}
            for cid, e in (('c1', 0.9), ('c2', 0.1))]
        judge = [{'claim_id': cid, 'status': 'ok', 'label': 'supported', 'reason': ''} for cid in ('c1', 'c2')]
        rendered = generation.render_answer(draft['answer'])
        predictions = [
            {'draft_id': 'd1', 'question_id': 'q1', 'split': 'development', 'mode': mode, 'accepted': accepted,
             'answer': rendered if accepted else generation.ABSTENTION, 'gate_status': status,
             'gate_seconds': seconds, 'total_seconds': 1.0 + seconds, 'retrieval_seconds': 0.5,
             'generation_seconds': 0.5, 'details': details}
            for mode, accepted, status, seconds, details in (
                ('standard', True, 'not_applicable', 0.0, []), ('nli', False, 'ok', 0.1, nli),
                ('llm_judge', True, 'ok', 2.0, judge))]
        derived = {p['mode']: p for p in gates.derive_predictions(draft, predictions)}
        self.assertEqual({mode: p['accepted'] for mode, p in derived.items()},
                         {'nli_and_judge': False, 'nli_or_judge': True, 'judge_relaxed_nli': True,
                          'nli_claims': True, 'llm_judge_claims': True, 'judge_relaxed_nli_claims': True})
        self.assertEqual(derived['nli_claims']['details']['shown_claims'], ['c1'])
        self.assertEqual(derived['nli_claims']['answer'], 'Six units unless approved otherwise. [p-fixture]')
        self.assertEqual(derived['nli_or_judge']['answer'], rendered)
        self.assertAlmostEqual(derived['judge_relaxed_nli']['gate_seconds'], 2.1)  # both checks ran
        self.assertAlmostEqual(derived['nli_claims']['total_seconds'], 1.1)
        # At a stricter relaxed threshold c2 fails, so only c1 is shown.
        strict = {p['mode']: p for p in gates.derive_predictions(draft, predictions, relaxed=0.5)}
        self.assertFalse(strict['judge_relaxed_nli']['accepted'])
        self.assertEqual(strict['judge_relaxed_nli_claims']['details']['shown_claims'], ['c1'])

        annotation = labeled(draft, gold_passage_ids=['p-fixture'])
        annotation['claims'][1]['label'] = 'insufficient'  # the draft is unsupported as a whole
        metrics = analysis.analyze([draft], predictions, [annotation], bootstrap_samples=10)['metrics']
        partial = metrics.loc[('sampled', 'nli_claims')]
        self.assertEqual((partial['claim_precision'], partial['claim_retention'], partial['claim_false_acceptance']),
                         (1.0, 1.0, 0.0))
        self.assertEqual(partial['unsupported_answer_rate'], 0.0)  # only c1 is shown
        self.assertTrue(math.isnan(partial['selective_accuracy']))  # correctness was labeled on both claims
        self.assertTrue(math.isnan(partial['false_acceptance']) and math.isnan(partial['false_rejection']))
        relaxed = metrics.loc[('sampled', 'judge_relaxed_nli')]
        self.assertEqual((relaxed['false_acceptance'], relaxed['claim_precision'], relaxed['labeled_claims']),
                         (1.0, 0.5, 2))
        self.assertEqual(metrics.loc[('sampled', 'nli'), 'claim_retention'], 0.0)
        self.assertEqual(set(analysis.error_review(analysis.analyze(
            [draft], predictions, [annotation], bootstrap_samples=10)['results'])['mode']), set(experiment.MODES))

        # A failed check leaves every gate that reads it showing nothing; an abstention runs none.
        failed = copy.deepcopy(predictions)
        failed[1].update(gate_status='error', details=[{'claim_id': 'c1', 'pairs': [{'status': 'pair_too_long'}]}])
        self.assertTrue(all(p['gate_status'] == 'error' and not p['accepted']
                            for p in gates.derive_predictions(draft, failed)))
        self.assertTrue(analysis.execution_errors(
            failed + gates.derive_predictions(draft, failed))['mode'].eq('nli').all())
        abstained = {**draft, 'answer': {'abstain': True, 'claims': []}}
        self.assertTrue(all(p['gate_status'] == 'not_run' and not p['accepted']
                            for p in gates.derive_predictions(abstained, predictions)))

    def test_threshold_sweep_redecides_stored_scores_against_labels(self):
        _, draft, predictions = example_records()  # Stored entailment 0.7.
        sweep = analysis.nli_threshold_sweep([draft], predictions, [labeled(draft, 'contradicted')],
                                             thresholds=(0.5, 0.8))
        self.assertEqual(sweep['accepted'].tolist(), [1, 0])
        self.assertEqual(sweep['unsupported_accepted'].tolist(), [1, 0])
        self.assertEqual(sweep['support_labeled_drafts'].tolist(), [1, 1])
        claims_only = labeled(draft, 'contradicted', expected_behavior=None, draft_correct=None)
        partial = analysis.nli_threshold_sweep([draft], predictions, [claims_only], thresholds=(0.5,))
        self.assertEqual(partial['support_labeled_drafts'].tolist(), [1])
        unlabeled = analysis.nli_threshold_sweep([draft], predictions, [])
        self.assertTrue((unlabeled['support_labeled_drafts'] == 0).all())

    def test_save_analysis_writes_tables_figures_and_summary(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        passage, draft, predictions = example_records()
        result = analysis.analyze([draft], predictions, bootstrap_samples=10)
        with temporary_workspace() as root:
            figures = analysis.save_analysis(result, [passage], FakeTokenizer(), root / 'out')
            for figure in figures:
                plt.close(figure)
            names = {p.relative_to(root / 'out').as_posix() for p in (root / 'out').rglob('*') if p.is_file()}
            for name in ('metrics.csv', 'chunk_inventory.csv', 'gate_agreement.csv', 'execution_errors.csv',
                         'error_review.jsonl', 'summary.json', 'plots/gate_agreement.svg', 'plots/corpus.png'):
                self.assertIn(name, names)
            self.assertEqual(len(figures), 5)

    def test_load_run_and_find_runs_read_the_shared_layout(self):
        passage, draft, predictions = example_records()
        with temporary_workspace() as root:
            run = root / 'results/smoke/run-1'
            utils.write_json(run / 'run_config.json', {'run_name': 'run-1', 'config': {'top_k': 1}})
            utils.write_jsonl(run / 'data/selected_passages.jsonl', [passage])
            utils.write_jsonl(run / 'results/drafts.jsonl', [draft])
            utils.write_jsonl(run / 'results/predictions.jsonl', predictions)
            self.assertEqual(analysis.find_runs(root), [run])
            loaded = analysis.load_run(run)
            self.assertEqual((loaded['drafts'], loaded['annotations']), ([draft], []))
            self.assertEqual(loaded['config']['config']['top_k'], 1)
            with self.assertRaises(FileNotFoundError):
                analysis.load_run(root)


class ExperimentTests(unittest.TestCase):
    def test_archive_is_self_contained_and_excludes_weights_and_itself(self):
        with temporary_workspace() as root:
            run = root / 'run'
            run.mkdir()
            (run / 'metrics.csv').write_text('mode,acceptance\nstandard,1\n')
            (run / 'model.gguf').write_bytes(b'not an artifact')
            (root / 'model_cache').mkdir()
            (root / 'model_cache/weights.bin').write_bytes(b'outside the run')
            target = experiment.create_archive(run)
            with zipfile.ZipFile(target) as archive:
                names = archive.namelist()
                self.assertEqual(set(names), {'run/metrics.csv', 'run/artifact_manifest.json'})
                manifest = json.loads(archive.read('run/artifact_manifest.json'))
                self.assertEqual(manifest[0]['sha256'], hashlib.sha256(archive.read('run/metrics.csv')).hexdigest())
            self.assertEqual(target.parent, run.parent)


class FakePip:
    """subprocess.run for the install cell: pip, nvcc, and the torch and llama_cpp probes.

    A wheel's bytes say whether it loads: b'broken' fails the llama_cpp probe.
    """

    def __init__(self, installed=None):
        self.installed, self.commands = installed, []

    def __call__(self, command, capture_output=False, text=False, env=None, check=False):
        self.commands.append([str(part) for part in command])
        done = lambda code=0, out='': SimpleNamespace(returncode=code, stdout=out, stderr='')
        if command[0].endswith('nvcc'):
            return done(out='Cuda compilation tools, release 12.5, V12.5.82\n')
        if command[1] == '-c':
            if 'torch' in command[2]:
                return done(out='True 75\n')
            loads = self.installed not in (None, b'broken')
            return done(0 if loads else 1, '0.3.38 True\n' if loads else '')
        action = command[3]
        if action == 'wheel':
            build_dir = Path(command[command.index('-w') + 1])
            (build_dir / 'llama_cpp_python-0.3.38-cp313-cp313-linux_x86_64.whl').write_bytes(b'compiled')
            return done()
        wheel = next((part for part in command if str(part).endswith('.whl')), None)
        if wheel:
            self.installed = Path(wheel).read_bytes()
            return done()
        return done(1 if '--only-binary=llama-cpp-python' in command else 0)  # no prebuilt wheel

    def built(self):
        return any(command[3:4] == ['wheel'] for command in self.commands)


def run_install_cell(base_dir, pip):
    book = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    cell = next(c for c in book['cells'] if 'install' in c['metadata'].get('tags', []))
    env = {'subprocess': SimpleNamespace(run=pip), 'sys': sys, 'os': os, 'Path': Path, 'time': time,
           'importlib': importlib, 'BASE_DIR': base_dir, 'WHEEL_CACHE_DIR': None,
           'LLAMA_CPP_VERSION': '0.3.38', 'INSTALL_DEPENDENCIES': True,
           'shutil': SimpleNamespace(which=lambda name: '/usr/local/cuda/bin/nvcc', copyfile=shutil.copyfile)}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(compile(''.join(cell['source']), 'install', 'exec'), env)
    return output.getvalue()


class ColabNotebookTests(unittest.TestCase):
    def test_compiled_llama_wheel_is_saved_once_and_reused(self):
        with temporary_workspace() as root:
            python = f'cp{sys.version_info.major}{sys.version_info.minor}'
            wheel_dir = root / 'wheels' / f'llama-cpp-python-0.3.38-{python}-cuda12.5-sm75'
            first = FakePip()
            self.assertIn('compiled from source and saved', run_install_cell(root, first))
            self.assertTrue(first.built())
            saved = wheel_dir / 'llama_cpp_python-0.3.38-cp313-cp313-linux_x86_64.whl'
            self.assertEqual(saved.read_bytes(), b'compiled')
            self.assertEqual([p.name for p in wheel_dir.iterdir()], [saved.name])  # no .partial left
            later = FakePip()
            self.assertIn(f'saved wheel {saved}', run_install_cell(root, later))
            self.assertFalse(later.built())
            saved.write_bytes(b'broken')
            repaired = FakePip()
            log = run_install_cell(root, repaired)
            self.assertIn('did not load; compiling a new one', log)
            self.assertTrue(repaired.built())
            self.assertEqual(saved.read_bytes(), b'compiled')
            present = FakePip(installed=b'compiled')
            self.assertIn('already installed', run_install_cell(root, present))
            self.assertFalse(any('--force-reinstall' in c for c in present.commands))
    def test_committed_notebook_matches_a_fresh_build(self):
        # Cell sources only: a notebook saved from Colab with its outputs is still current.
        def sources(path):
            return [(cell['cell_type'], ''.join(cell['source']))
                    for cell in json.loads(path.read_text(encoding='utf-8'))['cells']]
        with temporary_workspace() as root, contextlib.redirect_stdout(io.StringIO()):
            build_colab.build(root / 'built.ipynb')
            self.assertEqual(sources(root / 'built.ipynb'), sources(NOTEBOOK),
                             'Notebook 07 is stale: run `python -m msai_qa.build_colab`')

    def test_runtime_modules_may_only_import_embedded_modules(self):
        with patch.object(build_colab, 'RUNTIME_MODULES', ('utils', 'experiment')):
            with self.assertRaisesRegex(ValueError, 'does not embed'):
                build_colab.runtime_sources()

    def test_drive_run_upload_inference_labels_plots_and_zip(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        qwen = FakeQwen()
        passage, _, _ = example_records()
        files = SimpleNamespace(
            upload=Mock(return_value={'passages.jsonl': (json.dumps(passage) + '\n').encode()}),
            download=Mock())
        drive = SimpleNamespace(mount=Mock())
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False),
                                     version=SimpleNamespace(cuda=None))
        modules = {'torch': fake_torch,
                   'sentence_transformers': SimpleNamespace(SentenceTransformer=FakeEmbedder),
                   'llama_cpp': SimpleNamespace(llama_supports_gpu_offload=lambda: True),
                   'google.colab': SimpleNamespace(files=files, drive=drive)}
        book = json.loads(NOTEBOOK.read_text(encoding='utf-8'))

        def cell(predicate):
            index = next(i for i, c in enumerate(book['cells']) if c['cell_type'] == 'code' and predicate(c))
            return {'cells': [book['cells'][index]]}

        with temporary_workspace() as root, patch.dict(sys.modules, modules), \
                patch.dict(os.environ), patch('IPython.display.display'), \
                contextlib.redirect_stdout(io.StringIO()):
            drive_dir = root / 'drive'
            controls = {'DRIVE_DIR': str(drive_dir), 'MODEL_CACHE_DIR': str(root / 'model_cache'),
                        'INSTALL_DEPENDENCIES': False, 'RUN_NAME': 'fixture-run', 'AUTO_DOWNLOAD': True}
            env, qwen_requests = {}, []
            try:
                for index, notebook_cell in enumerate(book['cells']):
                    single = root / 'cell.ipynb'
                    single.write_text(json.dumps({'cells': [notebook_cell]}), encoding='utf-8')
                    run_notebook(single, controls, env)
                    if 'embedded-runtime' in notebook_cell.get('metadata', {}).get('tags', []):
                        env['generation'].load_qwen = lambda *args, **kwargs: (
                            qwen_requests.append((args, kwargs)) or qwen)
                        env['gates'].load_nli = lambda *args, **kwargs: FakeNLI()
                drive.mount.assert_called_once_with('/content/drive')
                self.assertEqual(qwen_requests, [((), {'model': generation.COLAB_MODEL})])
                self.assertEqual(env['judge_result']['summary']['judgments'], 48)  # 16 cases x 3 seeds
                run_dir = drive_dir / 'runs/fixture-run'
                self.assertEqual(env['RUN_DIR'], run_dir.resolve())
                self.assertTrue((drive_dir / 'sjsu_msai_pages/passages.jsonl').is_file())  # Saved upload.
                self.assertEqual(len(env['drafts']), 40)  # 10 questions x (greedy + 3 sampling seeds)
                self.assertEqual(len(env['predictions']), 120)
                self.assertEqual({d['decoding']['seed'] for d in env['drafts']}, {None, 42, 7, 1234})
                self.assertEqual(len(env['run_analysis']['stability']), 2 * len(analysis.ALL_MODES))  # greedy, sampled
                self.assertTrue(env['run_analysis']['metrics']['selective_accuracy'].isna().all())
                self.assertEqual(env['archive_path'], (drive_dir / 'runs/fixture-run.zip').resolve())
                files.upload.assert_called_once()
                files.download.assert_called_once_with(str(env['archive_path']))
                with zipfile.ZipFile(env['archive_path']) as archive:
                    names = archive.namelist()
                    self.assertIn('fixture-run/code/inference_runtime/generation.py', names)
                    self.assertIn('fixture-run/results/analysis/plots/gate_agreement.svg', names)
                    self.assertIn('fixture-run/results/labels.json', names)
                    self.assertIn('fixture-run/code/labels.json', names)
                    self.assertIn('fixture-run/results/judge_check.json', names)
                    self.assertIn('fixture-run/code/judge_cases.jsonl', names)
                    self.assertFalse(any('.gguf' in name or 'model_cache/' in name for name in names))
                self.assertEqual(analysis.load_run(run_dir)['config']['run_name'], 'fixture-run')

                # Rerunning inference reuses checkpoints (JSON label-map keys must round-trip).
                calls = qwen.calls
                path = root / 'cell.ipynb'
                path.write_text(json.dumps(cell(lambda c: ''.join(c['source']).startswith('ANSWER_PROMPT'))))
                run_notebook(path, controls, env)
                self.assertEqual(qwen.calls, calls)

                # Label one question's answer locally (msai_qa.labels --review), then upload the dataset.
                template = labels.review_template(labels.empty(), env['drafts'], env['passages'])
                entry = template['questions'][0]
                answer = entry['answers'][0]
                entry.update(expected_behavior='answer', gold_passage_ids=[], evidence_sufficient=True, answers=[answer])
                template.update(reviewer='Human', questions=[entry])
                answer['draft_correct'] = True
                for claim in answer['claims']:
                    claim['label'] = 'supported'
                store = labels.empty()
                self.assertEqual(labels.merge_review(store, template, env['drafts'], env['passages'])['conflicts'], [])
                files.upload.return_value = {'labels.json': labels.dumps(store).encode()}
                path.write_text(json.dumps(cell(lambda c: ''.join(c['source']).startswith('UPLOAD_LABELS'))))
                run_notebook(path, {**controls, 'UPLOAD_LABELS': True}, env)
                # Labels reach every draft with the same content (here the fixture's claim recurs in every
                # question), but only the drafts listed with the answer have every label.
                covered = labels.coverage(store, env['drafts'])
                self.assertGreater(covered['any'], covered['full'])
                self.assertEqual(covered['full'], len(answer['draft_ids']))
                self.assertEqual(len(env['annotations']), covered['any'])
                path.write_text(json.dumps(cell(lambda c: ''.join(c['source']).startswith('run_analysis ='))))
                run_notebook(path, controls, env)
                metrics = env['run_analysis']['metrics']
                modes = len(analysis.ALL_MODES)  # each draft is counted once per mode
                self.assertEqual(metrics['fully_labeled'].sum(), modes * len(answer['draft_ids']))
                self.assertEqual(metrics['labeled'].sum(), modes * covered['any'])
                self.assertTrue((metrics.loc[metrics['correct_labeled_accepted'] > 0, 'selective_accuracy'] == 1).all())
                self.assertEqual(qwen.calls, calls)
                path.write_text(json.dumps(cell(lambda c: 'archive' in c.get('metadata', {}).get('tags', []))))
                run_notebook(path, controls, env)
                self.assertEqual(files.download.call_count, 2)
                with zipfile.ZipFile(env['archive_path']) as archive:
                    summary = json.loads(archive.read('fixture-run/results/analysis/summary.json'))
                    checks = archive.read('fixture-run/results/analysis/run_checks.csv').decode()
                    self.assertIn('structure,ok', checks)
                    self.assertIn('run_checks_nli_rejections.csv', ' '.join(archive.namelist()))
                    self.assertEqual(labels.parse(archive.read('fixture-run/results/labels.json').decode()), store)
                    self.assertEqual(summary['human_labeled_drafts'], covered['any'])
                    self.assertEqual(summary['fully_labeled_drafts'], len(answer['draft_ids']))
            finally:
                plt.close('all')
                for name in list(sys.modules):
                    if name == 'inference_runtime' or name.startswith('inference_runtime.'):
                        del sys.modules[name]
                sys.path[:] = [p for p in sys.path if not str(p).startswith(str(root))]


if __name__ == '__main__':
    unittest.main()
