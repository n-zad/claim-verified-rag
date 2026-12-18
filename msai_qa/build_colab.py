"""Regenerate notebook 07 (Colab evaluation) with an embedded snapshot of the runtime modules.

    python -m msai_qa.build_colab

Notebook 07 carries the inference and analysis modules inside itself, so Colab needs no
repository checkout and every run archives the exact code it
used. Rebuild after changing any module in RUNTIME_MODULES, the prompts, or the judge cases. No network or
models are needed.
"""

import ast
import json
from textwrap import dedent

from . import paths

PROJECT = paths.PROJECT_DIR
TARGET = PROJECT / "notebooks/07_colab_inference.ipynb"
# Embedded as the `inference_runtime` package; they may only import each other.
RUNTIME_MODULES = ("paths", "utils", "retrieval", "generation", "gates", "experiment", "labels", "analysis",
                   "run_checks", "judge_check")


def runtime_sources():
    sources = {"__init__.py": ""}
    for name in RUNTIME_MODULES:
        source = (PROJECT / "msai_qa" / (name + ".py")).read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and node.level:
                imported = [node.module] if node.module else [alias.name for alias in node.names]
                missing = [m for m in imported if m.split(".")[0] not in RUNTIME_MODULES]
                if missing:
                    raise ValueError(f"{name}.py imports {missing}, which notebook 07 does not embed")
        if "'''" in source:
            raise ValueError(f"{name}.py contains triple single quotes and cannot be embedded")
        sources[name + ".py"] = source
    return sources


def build(target=None):
    """Write notebook 07 to `target` (default: notebooks/07_colab_inference.ipynb)."""
    target = target or TARGET
    cells = []

    def add(kind, text, tag=None):
        item = {"cell_type": kind, "id": f"inference-{len(cells):02d}", "metadata": {},
                "source": (dedent(text).strip() + "\n").splitlines(keepends=True)}
        if kind == "code":
            item.update(execution_count=None, outputs=[])
        if tag:
            item["metadata"]["tags"] = [tag]
        cells.append(item)

    add("markdown", """
    # 07 - Colab evaluation run

    The full evaluation: build retrieval embeddings for the chunked corpus, generate baseline drafts for each question (one greedy, one per sampling seed), apply the NLI and LLM-judge gates to each of those same drafts, and export metrics, plots, and a ZIP. Notebooks 03 and 04 smoke-test the same functions locally on CPU; this notebook is the one that produces reportable runs.

    Google Drive holds the inputs and outputs: the corpus is read from `<DRIVE_DIR>/<DATASET>/passages.jsonl`, and each run writes its checkpoints and results to `<DRIVE_DIR>/runs/<RUN_NAME>/` as it goes, so an interrupted runtime loses at most the question in progress. Model downloads stay on the runtime's local disk.

    Select a GPU runtime, then run cells in order. The notebook installs its dependencies and embeds its helper code and prompts (regenerate it with `python -m msai_qa.build_colab`), so no repository checkout is needed. CPU execution works but is slow. The editable development questions below have no fabricated gold answers; human labels from the repository's label dataset enable quality metrics.
    """)
    add("markdown", """
    ## 1. Run settings and Google Drive

    Upload the repository's `data/<DATASET>/passages.jsonl` to `<DRIVE_DIR>/<DATASET>/` once; if it is missing, the next section asks for an upload and saves it there. Each run gets its own folder under `<DRIVE_DIR>/runs/`. To resume an interrupted run after the runtime restarts, set `RUN_NAME` to its printed name and rerun all cells: completed questions are read back from their checkpoints. Edit thresholds before inference; each checkpoint is tied to the exact questions, corpus, models, and prompts.

    For a run outside Colab, set `USE_DRIVE = False`; `LOCAL_DIR` then takes Drive's place.
    """)
    add("code", """
    import importlib
    import json
    import os
    import platform
    import shutil
    import subprocess
    import sys
    import time
    import uuid
    from datetime import datetime, timezone
    from pathlib import Path

    USE_DRIVE = True
    DRIVE_MOUNT = '/content/drive'
    DRIVE_DIR = '/content/drive/MyDrive/cmpe259_msai'  # Project folder on Drive.
    LOCAL_DIR = './colab_runs'  # Used instead of DRIVE_DIR when USE_DRIVE = False.
    DATASET = 'sjsu_msai_pages'
    PASSAGES_PATH = None  # None: <project folder>/<DATASET>/passages.jsonl, uploading it if missing.
    RUN_NAME = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6]
    MODEL_CACHE_DIR = None  # None: /content/model_cache with Drive, <LOCAL_DIR>/model_cache locally.
    INSTALL_DEPENDENCIES = True
    LLAMA_CPP_VERSION = '0.3.38'  # Pinned, so a saved build stays valid and runs stay comparable.
    WHEEL_CACHE_DIR = None  # None: <project folder>/wheels, where a compiled llama-cpp-python is kept.
    AUTO_DOWNLOAD = False  # The run and its ZIP are saved on Drive; True also downloads the ZIP.
    LLM = 'Qwen3-8B'  # Answers questions: 'Qwen3-8B' (5.0 GB), 'Qwen3-1.7B', or 'gemini-3.5-flash-lite' (API).
    JUDGE_LLM = None  # None: LLM also judges claims; or another of the names above, to judge with a different model.
    GEMINI_REQUESTS_PER_MINUTE = 10  # Spacing of Gemini requests (free-tier limits are shown in Google AI Studio).
    SCOPE = None  # All sources, or 'regular_session' / 'special_session'.
    TOP_K = 5
    RETRIEVAL = 'hybrid'  # 'dense', 'bm25', 'hybrid' (dense + BM25 fused), 'dense_rerank', or 'hybrid_rerank'
    RERANKER = 'BAAI/bge-reranker-v2-m3'  # Cross-encoder for the *_rerank methods.
    RERANK_CANDIDATES = 20  # Passages the reranker reorders.
    GREEDY_DRAFT = True  # One greedy draft per question (temperature 0, reproducible).
    SAMPLED_SEEDS = (42, 7, 1234)  # One sampled draft per seed (Qwen3's recommended sampling).
    ENTAILMENT_THRESHOLD = 0.80
    CONTRADICTION_THRESHOLD = 0.20

    if USE_DRIVE:
        from google.colab import drive
        drive.mount(DRIVE_MOUNT)
    BASE_DIR = Path(DRIVE_DIR if USE_DRIVE else LOCAL_DIR).expanduser().resolve()
    RUN_DIR = BASE_DIR / 'runs' / RUN_NAME
    DATA = RUN_DIR / 'data'
    RESULTS = RUN_DIR / 'results'
    CODE = RUN_DIR / 'code'
    for directory in (DATA, RESULTS, CODE):
        directory.mkdir(parents=True, exist_ok=True)
    model_cache = MODEL_CACHE_DIR or ('/content/model_cache' if USE_DRIVE else BASE_DIR / 'model_cache')
    os.environ.setdefault('HF_HOME', str(Path(model_cache).expanduser().resolve()))
    print('RUN_NAME:', RUN_NAME)
    print('Artifacts:', RUN_DIR)
    """)
    add("markdown", """
    ## 2. Install the inference dependencies

    This cell uses Colab's existing PyTorch installation and selects CUDA when available. Qwen runs on [llama-cpp-python](https://github.com/abetlen/llama-cpp-python), pinned to `LLAMA_CPP_VERSION`. Its [prebuilt CUDA wheels](https://abetlen.github.io/llama-cpp-python/whl/cu124/llama-cpp-python/) stop at version 0.3.19 and Python 3.12, so on current Colab runtimes it is compiled from source: **about 80 minutes on a T4 the first time**. The compiled wheel is then saved under `WHEEL_CACHE_DIR` (by default the `wheels` folder of the Drive project folder), keyed by the llama-cpp-python version, Python version, CUDA Toolkit version, and GPU architecture, and later runs on the same kind of runtime install it in seconds. A saved wheel that no longer loads is rebuilt. A CUDA runtime with a CPU-only llama.cpp installation stops with an actionable error instead of silently switching the LLM to CPU.
    """)
    add("code", """
    import re
    import tempfile

    def quiet(command, **kwargs):
        return subprocess.run(command, capture_output=True, text=True, **kwargs)

    def pip_install(*arguments):
        return subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *arguments]).returncode == 0

    def llama_ready(cuda):
        \"\"\"The pinned llama-cpp-python imports, with GPU offload on a CUDA runtime.\"\"\"
        offload = 'llama_cpp.llama_supports_gpu_offload()' if cuda else 'True'
        probe = quiet([sys.executable, '-c', f'import llama_cpp; print(llama_cpp.__version__, {offload})'])
        return probe.returncode == 0 and probe.stdout.split()[-2:] == [LLAMA_CPP_VERSION, 'True']

    def llama_wheel_dir(cuda, capability):
        \"\"\"Saved wheels fit one llama-cpp-python, Python, CUDA Toolkit, and GPU architecture.\"\"\"
        python = f'cp{sys.version_info.major}{sys.version_info.minor}'
        backend = 'cpu'
        if cuda:
            nvcc = shutil.which('nvcc')
            release = re.search(r'release (\\d+\\.\\d+)', quiet([nvcc, '--version']).stdout) if nvcc else None
            backend = f"cuda{release.group(1) if release else 'unknown'}-sm{capability}"
        root = Path(WHEEL_CACHE_DIR).expanduser() if WHEEL_CACHE_DIR else BASE_DIR / 'wheels'
        return root / f'llama-cpp-python-{LLAMA_CPP_VERSION}-{python}-{backend}'

    def install_llama(cuda, capability):
        \"\"\"Install the pinned llama-cpp-python; return where it came from.\"\"\"
        if llama_ready(cuda):
            return 'already installed'
        wheel_dir = llama_wheel_dir(cuda, capability)
        for wheel in sorted(wheel_dir.glob('llama_cpp_python-*.whl')):
            if pip_install('--force-reinstall', '--no-deps', str(wheel)) and llama_ready(cuda):
                return f'saved wheel {wheel}'
            print(f'Saved wheel {wheel.name} did not load; compiling a new one.')
        index = 'https://abetlen.github.io/llama-cpp-python/whl/' + ('cu124' if cuda else 'cpu')
        if (pip_install('--force-reinstall', '--no-deps', '--only-binary=llama-cpp-python',
                        '--extra-index-url', index, f'llama-cpp-python=={LLAMA_CPP_VERSION}')
                and llama_ready(cuda)):
            return 'official prebuilt wheel'
        if cuda and not shutil.which('nvcc'):
            raise RuntimeError('No saved or prebuilt CUDA wheel, and nvcc is missing. Select a Colab GPU runtime with the CUDA Toolkit.')
        print(f'Compiling llama-cpp-python {LLAMA_CPP_VERSION} (about 80 minutes on a T4); '
              f'the wheel is saved to {wheel_dir} for later runs.')
        build_env = {**os.environ, 'CMAKE_BUILD_PARALLEL_LEVEL': str(os.cpu_count() or 2),
                     'CMAKE_ARGS': '-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=native'
                     if cuda else '-DGGML_CUDA=off'}
        with tempfile.TemporaryDirectory() as build_dir:
            subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-deps', '--no-cache-dir',
                            '--no-binary=llama-cpp-python', '-w', build_dir,
                            f'llama-cpp-python=={LLAMA_CPP_VERSION}'], env=build_env, check=True)
            wheel = next(Path(build_dir).glob('llama_cpp_python-*.whl'))
            if not (pip_install('--force-reinstall', '--no-deps', str(wheel)) and llama_ready(cuda)):
                raise RuntimeError('The compiled llama-cpp-python did not load with the requested backend. Inspect the build output and restart the runtime after correcting it.')
            wheel_dir.mkdir(parents=True, exist_ok=True)
            partial = wheel_dir / (wheel.name + '.partial')  # never leave a half-copied wheel
            shutil.copyfile(wheel, partial)
            partial.replace(wheel_dir / wheel.name)
        return f'compiled from source and saved to {wheel_dir / wheel.name}'

    if INSTALL_DEPENDENCIES:
        install_start = time.perf_counter()
        packages = ['numpy', 'pandas', 'matplotlib', 'sentence-transformers',
                    'transformers>=4.51,<6', 'huggingface-hub', 'sentencepiece',
                    'protobuf', 'google-genai',
                    'diskcache', 'jinja2', 'typing-extensions']  # last three: llama-cpp-python's
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *packages], check=True)
        gpu_probe = quiet([sys.executable, '-c', 'import torch; cuda = torch.cuda.is_available(); '
                           'print(cuda, "".join(map(str, torch.cuda.get_device_capability())) if cuda else "-")'],
                          check=True)
        cuda_flag, gpu_capability = gpu_probe.stdout.split()[-2:]
        llama_source = install_llama(cuda_flag == 'True', gpu_capability)
        importlib.invalidate_caches()
        print(f'llama-cpp-python {LLAMA_CPP_VERSION}: {llama_source}. '
              f'Install took {time.perf_counter() - install_start:.0f}s.')
    """, "install")
    add("markdown", """
    ## 3. Load the embedded runtime

    The next cell contains a frozen, readable snapshot of the project's `msai_qa` modules for retrieval, generation, gating, experiments, analysis, and the judge check. It writes them into this run's `code/inference_runtime/` folder so the run (and its ZIP) records the implementation actually used. Nothing is imported from a repository checkout or fetched from GitHub.
    """)
    sources = runtime_sources()
    bundle = "RUNTIME_SOURCES = {\n" + "".join(
        f"    {name!r}: r'''{source}''',\n" for name, source in sources.items()) + "}\n"
    bundle += dedent("""
    runtime_dir = CODE / 'inference_runtime'
    runtime_dir.mkdir(parents=True, exist_ok=True)
    for filename, source_code in RUNTIME_SOURCES.items():
        (runtime_dir / filename).write_text(source_code, encoding='utf-8')
    for name in list(sys.modules):
        if name == 'inference_runtime' or name.startswith('inference_runtime.'):
            del sys.modules[name]
    sys.path.insert(0, str(CODE))
    importlib.invalidate_caches()
    from inference_runtime import utils as u
    from inference_runtime import analysis, experiment, gates, generation, judge_check, labels, retrieval, run_checks

    import numpy as np
    import pandas as pd
    import torch
    from IPython.display import display, Markdown, FileLink
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Model device:', DEVICE)
    """)
    add("code", bundle, "embedded-runtime")
    add("markdown", """
    ## 4. Load the corpus passages

    Passages come from this run's own copy when resuming, otherwise from `PASSAGES_PATH` or `<DRIVE_DIR>/<DATASET>/passages.jsonl`. If neither exists, Colab asks for an upload and saves the file to the dataset folder for later runs. The file must contain unique passage IDs, source IDs, source URLs, and nonempty `context` strings; source metadata is retained. The embedding helper checks complete contextualized passages against BGE's input limit instead of silently truncating them. The optional session filter includes shared-session and university-wide guidance alongside the selected session.
    """)
    add("code", """
    input_path = DATA / 'passages.jsonl'
    dataset_passages = BASE_DIR / DATASET / 'passages.jsonl'
    if input_path.exists():  # Resuming this run.
        payload, input_name = input_path.read_bytes(), input_path.name
    elif PASSAGES_PATH is not None or dataset_passages.exists():
        source_path = Path(PASSAGES_PATH or dataset_passages).expanduser()
        payload, input_name = source_path.read_bytes(), str(source_path)
    else:
        try:
            from google.colab import files
        except ImportError as exc:
            raise RuntimeError(f'Place passages.jsonl at {dataset_passages} or set PASSAGES_PATH.') from exc
        uploaded = files.upload()
        if len(uploaded) != 1:
            raise ValueError('Upload exactly one passages.jsonl file.')
        input_name, payload = next(iter(uploaded.items()))
        dataset_passages.parent.mkdir(parents=True, exist_ok=True)
        dataset_passages.write_bytes(payload)
    all_passages = experiment.read_records(payload, input_name)
    experiment.validate_passages(all_passages)
    u.write_jsonl(input_path, all_passages)
    passages = all_passages
    if SCOPE is not None:
        if SCOPE not in {'regular_session', 'special_session'}:
            raise ValueError('SCOPE must be None, regular_session, or special_session.')
        passages = [p for p in passages if p.get('scope') in {SCOPE, 'both_sessions', 'university_wide'}]
        if not passages:
            raise ValueError('No passages match SCOPE.')
    u.write_jsonl(DATA / 'selected_passages.jsonl', passages)
    display(pd.DataFrame([{'source_id': p['source_id'], 'title': p.get('title'),
                           'scope': p.get('scope'), 'catalog_year': p.get('catalog_year')}
                          for p in passages]).drop_duplicates())
    print(f'Using {len(passages)} passages from {len({p["source_id"] for p in passages})} sources.')
    """)
    add("markdown", """
    ## 5. Choose the questions

    The questions come from the repository's question set (`evaluation/datasets/questions.jsonl`, embedded here), each with a split and a category. `SPLITS` picks the questions to run: tune prompts, thresholds, and gates on `development` questions, and run the `test` questions only once those are frozen, so test results stay held out. `EXTRA_QUESTIONS` adds exploratory questions (each with a unique `question_id`, the `question` text, and a `split`). Expected behavior, gold passages, and answer correctness come only from the human label dataset (section 9); a changed question text needs new question labels. The exact question set is saved with the run.
    """)
    question_set = (PROJECT / "evaluation/datasets/questions.jsonl").read_text(encoding="utf-8")
    add("code", "QUESTIONS_TEXT = " + repr(question_set) + "\n" + dedent("""
    SPLITS = ['development']  # 'development' and/or 'test'
    EXTRA_QUESTIONS = []  # e.g. {'question_id': 'extra-001', 'split': 'development', 'question': '...'}
    questions = [q for q in experiment.read_records(QUESTIONS_TEXT) if q['split'] in SPLITS] + EXTRA_QUESTIONS
    experiment.validate_questions(questions)
    u.write_jsonl(DATA / 'questions.jsonl', questions)
    display(pd.DataFrame(questions))
    """))
    add("markdown", """
    ## 6. Load embeddings and verifier models

    `LLM` may also be `gemini-3.5-flash-lite`, called through the Gemini API with thinking at its lowest level; add `GEMINI_API_KEY` to Colab's Secrets first. Its evidence is packed with the Qwen3-8B tokenizer and context budget, so it sees the same excerpts as a Qwen run, and its requests are spaced by `GEMINI_REQUESTS_PER_MINUTE` and retried on rate limits. `JUDGE_LLM` names a different judge (for example Gemini judging Qwen's drafts), so the judge does not grade its own answers. Rejected answers are replaced by a refusal that says why, lists up to three official pages retrieval found, and names who decides individual cases.

    BGE embeddings, the reranker, and the DeBERTa NLI model use CUDA when available. `RETRIEVAL` picks how passages are found: BGE cosine similarity (`dense`), BM25 over the same passage text (`bm25`), the two rankings fused by reciprocal rank (`hybrid`), or either of those with its top `RERANK_CANDIDATES` passages reordered by a cross-encoder (`dense_rerank`, `hybrid_rerank`). Compare them locally on the gold passages with `python -m msai_qa.retrieval_eval`, which needs no LLM. The `LLM` setting picks the Qwen3 model (default Qwen3-8B; the local smoke tests use Qwen3-1.7B, which proved an unreliable judge). Its Q4_K_M GGUF uses a 4,096-token context and offloads all layers on a GPU runtime (a CUDA runtime with a CPU-only llama.cpp build stops with an actionable error). Unless `JUDGE_LLM` is set, the same model answers questions and judges claims, with a fresh context for every call. The embedding index is saved in the run folder; model downloads are not. Model load time and index construction are reported separately from per-question inference.
    """)
    add("code", """
    model_load_start = time.perf_counter()
    embedder = retrieval.load_embedder(DEVICE)
    vectors, index_identity = retrieval.build_embeddings(passages, embedder, DATA / 'indexes')
    embedding_seconds = time.perf_counter() - model_load_start
    def gemini_key():
        # Colab: add GEMINI_API_KEY under Secrets (the key icon); elsewhere set the environment variable.
        if os.environ.get('GEMINI_API_KEY'):
            return os.environ['GEMINI_API_KEY']
        try:
            from google.colab import userdata
            return userdata.get('GEMINI_API_KEY')
        except Exception:
            return None

    def load_llm(name):
        key = gemini_key() if name in generation.GEMINI_MODELS else None
        return generation.load_llm(name, api_key=key, requests_per_minute=GEMINI_REQUESTS_PER_MINUTE)

    qwen_start = time.perf_counter()
    qwen = load_llm(LLM)  # The drafting model (named qwen for history; any supported LLM).
    judge = load_llm(JUDGE_LLM) if JUDGE_LLM and JUDGE_LLM != LLM else qwen
    qwen_load_seconds = time.perf_counter() - qwen_start
    nli_start = time.perf_counter()
    nli = gates.load_nli(DEVICE)
    nli_load_seconds = time.perf_counter() - nli_start
    bm25 = retrieval.build_bm25(passages) if RETRIEVAL in ('bm25', 'hybrid', 'hybrid_rerank') else None
    reranker = retrieval.load_reranker(DEVICE, RERANKER) if RETRIEVAL.endswith('_rerank') else None
    retrieval_settings = retrieval.retrieval_identity(RETRIEVAL, reranker, RERANK_CANDIDATES)
    print(f'Embeddings/index: {embedding_seconds:.1f}s; Qwen load: {qwen_load_seconds:.1f}s; NLI load: {nli_load_seconds:.1f}s')
    print('Retrieval:', retrieval_settings)
    """)
    answer = (PROJECT / "prompts/answer.md").read_text(encoding="utf-8")
    judge = (PROJECT / "prompts/judge.md").read_text(encoding="utf-8")
    judge_cases = (PROJECT / "evaluation/datasets/judge_cases.jsonl").read_text(encoding="utf-8")
    label_dataset = (PROJECT / "evaluation/datasets/labels.json").read_text(encoding="utf-8")
    add("markdown", """
    ## 7. Compare standard RAG, NLI, and LLM judge

    Standard RAG returns the shared cited draft or its original abstention. NLI scores each sentence of a claim on its own and accepts only when every sentence of every claim has a sufficiently entailing cited passage and no cited pair crosses the contradiction threshold; each passage is cleaned of Markdown and scored as single sentences and pairs of adjacent sentences, and a pair takes its most entailing window. The LLM judge accepts only when every claim is supported. Gates never retrieve again, regenerate, or rewrite the answer. NLI length limits, malformed outputs, and other execution failures are counted separately from valid evidence rejections. Baseline generation failures remain in the comparison denominator.

    Each question is retrieved once and drafted once per decoding: greedily (`GREEDY_DRAFT`, temperature 0) and sampled with Qwen3's recommended settings at each of `SAMPLED_SEEDS`, four drafts by default. Every draft of a question uses the same evidence, and both gates check every draft, so the spread across seeds shows how much a gate's acceptance moves with the wording of an answer alone. Excerpts are labeled [1], [2], ... in the prompts and citations are mapped back to passage IDs, so a rebuilt corpus (new IDs, same text) leaves the prompts unchanged.

    Each completed draft is checkpointed on Drive. Rerunning this cell (or the notebook with the same `RUN_NAME`) reuses matching checkpoints. Gate decisions are model outputs, not human truth labels.
    """)
    prompt_code = ("ANSWER_PROMPT = " + repr(answer) + "\nJUDGE_PROMPT = " + repr(judge)
                   + "\nJUDGE_CASES_TEXT = " + repr(judge_cases) + "\nLABELS_TEXT = " + repr(label_dataset) + "\n")
    prompt_code += dedent("""
    (CODE / 'answer_prompt.md').write_text(ANSWER_PROMPT, encoding='utf-8')
    (CODE / 'judge_prompt.md').write_text(JUDGE_PROMPT, encoding='utf-8')
    (CODE / 'judge_cases.jsonl').write_text(JUDGE_CASES_TEXT, encoding='utf-8')
    (CODE / 'labels.json').write_text(LABELS_TEXT, encoding='utf-8')
    import importlib.metadata
    environment = {'python': sys.version, 'platform': platform.platform(), 'device': DEVICE,
                   'torch_cuda': torch.version.cuda,
                   'gpu_name': torch.cuda.get_device_name(0) if DEVICE == 'cuda' else None,
                   'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()
                                if d.metadata.get('Name')}}
    u.write_json(RUN_DIR / 'environment.json', environment)
    config = {'corpus_format': 'uploaded_passages', 'dataset': DATASET, 'exploratory': True,
              'input_sha256': u.file_sha256(input_path), 'index': index_identity,
              'top_k': TOP_K, 'retrieval': retrieval_settings, 'scope': SCOPE, 'entailment': ENTAILMENT_THRESHOLD,
              'decodings': ([generation.GREEDY] if GREEDY_DRAFT else [])
                           + [{'name': 'sampled', 'temperature': generation.SAMPLING['temperature'], 'seed': seed}
                              for seed in SAMPLED_SEEDS],
              'contradiction': CONTRADICTION_THRESHOLD,
              'model': qwen.identity, 'judge_model': None if judge is qwen else judge.identity,
              'nli': nli.identity,
              'answer_prompt': ANSWER_PROMPT, 'judge_prompt': JUDGE_PROMPT,
              'implementation': {name: u.digest(text) for name, text in RUNTIME_SOURCES.items()}}
    # JSON-normalize identities so integer label-map keys survive checkpoint round trips.
    config = json.loads(json.dumps(config))
    u.write_json(RUN_DIR / 'run_config.json', {
        'run_name': RUN_NAME, 'split': '+'.join(sorted({q['split'] for q in questions})), 'config': config,
        'embedding_index_seconds': embedding_seconds,
        'qwen_load_seconds': qwen_load_seconds, 'nli_load_seconds': nli_load_seconds})
    drafts, predictions = experiment.run_comparison(
        questions, passages, vectors, embedder, qwen, nli, ANSWER_PROMPT, JUDGE_PROMPT, config, RESULTS,
        bm25=bm25, reranker=reranker, judge=judge)
    display(pd.DataFrame(predictions).pivot(index='question_id', columns=['mode', 'decoding'], values='accepted'))
    """)
    add("code", prompt_code)
    add("markdown", """
    ## 8. Check the judge on hand-labeled claims

    The run's gate decisions have no ground truth until someone labels them. This check runs the loaded LLM judge, with the same prompt, on the repository's hand-labeled claims (`evaluation/datasets/judge_cases.jsonl`, embedded above): true claims, claims with a changed detail, claims that add something the evidence never says, and a correct claim cited to the wrong passage. Each case is judged once per seed. A false acceptance (the judge says `supported` when the evidence does not back the claim) is the costliest error. The result is saved as `results/judge_check.json` and reused on a rerun with the same model, prompt, cases, and seeds. The set is small, so treat it as a check for known failure modes rather than an accuracy estimate.
    """)
    add("code", """
    RUN_JUDGE_CHECK = True  # 16 cases x 3 seeds, about 48 short judge calls.

    if RUN_JUDGE_CHECK:
        judge_result = judge_check.run_check(judge_check.parse_cases(JUDGE_CASES_TEXT), judge, JUDGE_PROMPT,
                                             path=RESULTS / 'judge_check.json')
        display(pd.DataFrame(judge_check.case_table(judge_result)))
        print(judge_check.report(judge_result, table=False))
    """)
    add("markdown", """
    ## 9. Human labels

    Human labels live in the repository's label dataset (`evaluation/datasets/labels.json`, embedded above), not in a run. Each label is stored by content: a question's expected behavior and gold passages, whether its evidence suffices, whether an answer is correct, and each claim's support, keyed by the claim text and the text of its cited passages. A label therefore applies to every draft of any run with the same content (all drafts after a gate-only change, fewer after a prompt change). This cell matches the dataset to this run's drafts. Labels may be partial: each quality metric uses the drafts that have the labels it needs (claim support labels for false acceptance and rejection, answer correctness for selective accuracy, and so on).

    To label the rest, copy this run folder (or extract its ZIP) into `evaluation/results/` locally and run `python -m msai_qa.labels --review RUN_DIR`: it writes `review.md` (each question's evidence in full and its unlabeled answers, without gate decisions) and `review_template.json`. Merge a filled copy with `python -m msai_qa.labels --merge FILE`, then rebuild this notebook, or set `UPLOAD_LABELS = True` to upload the updated `labels.json` here. The labels used are saved as `results/labels.json`. You can rerun this cell and the analysis and export cells without reloading models or regenerating drafts.
    """)
    add("code", """
    UPLOAD_LABELS = False  # Upload a labels.json newer than the copy embedded in this notebook.
    labels_text = LABELS_TEXT
    if UPLOAD_LABELS:
        from google.colab import files
        uploaded_labels = files.upload()
        if len(uploaded_labels) != 1:
            raise ValueError('Upload exactly one labels.json file.')
        labels_text = next(iter(uploaded_labels.values())).decode('utf-8-sig')
    label_store = labels.parse(labels_text)
    (RESULTS / 'labels.json').write_text(labels.dumps(label_store), encoding='utf-8')
    annotations = labels.annotations_for_run(label_store, drafts, passages)
    label_coverage = labels.coverage(label_store, drafts)
    print(labels.coverage_text(label_coverage))
    if label_coverage['full'] < label_coverage['drafts']:
        print('Label the rest locally with python -m msai_qa.labels --review RUN_DIR (see above).')
    """)
    add("markdown", """
    ## 10. Metrics and plots

    Metrics are grouped by decoding kind (greedy, or sampled with every seed pooled) and mode; `acceptance_min`, `acceptance_max`, and `acceptance_sd` give the spread across the sampled seeds, and `stability` the share of questions whose decision is the same on every draft. Paired intervals resample questions, not drafts, because a question's drafts share its evidence. Acceptance, abstention, generation errors, gate errors, paired gate decisions, and latency use every draft. Quality metrics use the drafts that have the human labels each needs, so their denominators differ (`correct_labeled_accepted`, `support_labeled_accepted`, `supported_drafts` and `unsupported_drafts`, `behavior_labeled`; `labeled` and `fully_labeled` count drafts with any and with every label): selective accuracy needs answer correctness, the unsupported-answer rate and false acceptance/rejection a support label on every claim, behavior accuracy the expected behavior (and correctness of an accepted answer), and retrieval recall gold passages. Gate-only false acceptance/rejection uses completed gate checks, excluding execution errors. Missing labels and zero denominators produce undefined values, not zeros. Paired bootstrap intervals describe acceptance differences on this development set, not a quality guarantee.

    Besides the three stored modes, analysis derives combined and claim-level gates from the NLI scores and judge verdicts each prediction stores, so they need no model and apply to earlier runs: `nli_and_judge` and `nli_or_judge` accept a draft when both or either check accepts it, `judge_relaxed_nli` when the judge accepts it and NLI entails each claim sentence at a low threshold (`gates.RELAXED_ENTAILMENT`, 0.05, chosen on development questions), and the `_claims` gates (`nli_claims`, `llm_judge_claims`, `judge_relaxed_nli_claims`) show only the claims that pass and abstain only when none does. A claim-level answer that drops claims has no correctness label (correctness was labeled on the whole draft), its unsupported-answer rate counts only the claims it shows, and draft-level false acceptance and rejection are undefined for it; `claim_precision`, `claim_retention`, and `claim_false_acceptance` compare every mode on the labeled claims it shows (`labeled_claims`).

    Plots are saved as PNG and SVG. A human-quality plot is produced when labels are available; otherwise it explicitly states that quality metrics are unavailable. Model load and index construction are excluded from inference latency. Shared generation time is included in each mode's end-to-end latency, and gate time is added only for that mode.

    **Run checks** read the saved output without any model: generation and gate errors, excerpt labels or source mentions ("according to the catalog") in claim text, claims per answer, drafts identical across decodings, and each sentence NLI rejected with its best window. A warning means read those drafts, not that the run is wrong; a failure (invalid structure, or errors on more than 20% of drafts) means the metrics should not be used. Set `BASELINE_RUN` to an earlier `RUN_NAME` on Drive to also see whether each question retrieved the same evidence and which decisions changed. The tables are saved next to the metrics as `run_checks*.csv`.
    """)
    add("code", """
    run_analysis = analysis.analyze(drafts, predictions, annotations, passages=passages)
    figures = analysis.save_analysis(run_analysis, passages, embedder.tokenizer, RESULTS / 'analysis')
    display(run_analysis['metrics'])
    display(run_analysis['paired'])
    display(run_analysis['stability'])
    for figure in figures:
        display(figure)
    import matplotlib.pyplot as plt
    for figure in figures:
        plt.close(figure)

    BASELINE_RUN = None  # An earlier RUN_NAME under <DRIVE_DIR>/runs/, to compare evidence and decisions with.
    baseline = analysis.load_run(BASE_DIR / 'runs' / BASELINE_RUN) if BASELINE_RUN else None
    checks = run_checks.run_checks(drafts, predictions, baseline)
    run_checks.save_checks(checks, RESULTS / 'analysis')
    print('Run checks:', run_checks.overall_status(checks['checks']))
    display(checks['checks'])
    display(checks['nli_rejections'])
    if baseline is not None:
        display(checks['baseline'])
    """)
    add("markdown", """
    ## 11. Archive the run

    The ZIP includes the run's passages, questions, embedding index, cached drafts and exact evidence, predictions, the human labels used, metrics, plots, configuration, environment versions, helper code, prompts, and a SHA-256 artifact manifest. Model weights and caches are excluded. The archive is written next to the run folder (`<DRIVE_DIR>/runs/<RUN_NAME>.zip`), never inside it. Set `AUTO_DOWNLOAD = True` to also download it. Rerun this cell after adding labels to refresh the ZIP, or after interruption to save partial artifacts.
    """)
    add("code", """
    saved_drafts = u.read_jsonl(RESULTS / 'drafts.jsonl')
    saved_questions = u.read_jsonl(DATA / 'questions.jsonl')
    complete = ((RESULTS / 'analysis/summary.json').is_file() and bool(saved_questions)
                and {d['question_id'] for d in saved_drafts} == {q['question_id'] for q in saved_questions})
    u.write_json(RUN_DIR / 'export_status.json', {'complete': complete, 'run_name': RUN_NAME})
    readme = '''# Colab evaluation run

    data/passages.jsonl: input corpus; selected_passages.jsonl is the retrieval subset.
    data/questions.jsonl: the exact questions of this run, with their splits.
    data/indexes/: embedding vectors and cache identity.
    results/drafts.jsonl: one generated draft per question and decoding, with retrieved and supplied evidence.
    results/predictions.jsonl: standard, NLI, and LLM-judge decisions on the same drafts.
    results/checkpoints/: resumable per-question results keyed by experiment identity.
    results/labels.json: the human label dataset matched to these drafts (label more with python -m msai_qa.labels --review RUN_DIR).
    results/analysis/: metrics, per-question results, plots, recall, and error-review artifacts.
    run_config.json and environment.json: settings and installed package versions.
    code/: frozen inference/analysis helpers and exact prompts.
    artifact_manifest.json: relative paths, sizes, and checksums (excluding the manifest itself).

    Quality metrics use human labels, each over the drafts that have the labels it needs. Model verdicts are not ground truth.
    Empty metric cells mean undefined values. Inspect denominators in metrics.csv.
    PNG and SVG plots can be used in reports. Model weights are not included.
    Check export_status.json before treating an interrupted run as complete.
    Notebook 06 (analysis playground) reads this folder or its extracted ZIP.
    '''
    (RUN_DIR / 'README.txt').write_text(readme, encoding='utf-8')
    archive_path = experiment.create_archive(RUN_DIR)
    print(f'Archive: {archive_path} ({archive_path.stat().st_size / 1024**2:.2f} MiB)')
    if AUTO_DOWNLOAD:
        try:
            from google.colab import files
        except ImportError:
            display(FileLink(str(archive_path)))
        else:
            files.download(str(archive_path))
    """, "archive")
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"colab": {"name": TARGET.name, "provenance": []},
                             "accelerator": "GPU",
                             "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}}}
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Created {target.name}: {len(cells)} cells, {target.stat().st_size:,} bytes")


if __name__ == "__main__":
    build()
