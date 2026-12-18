# Claim-Verified RAG: Checking Each Cited Claim Before Answering

**Author:** Nickzad Bayati

## Overview

This project compares standard retrieval-augmented generation (RAG) with claim-verified RAG, in which the answer is split into cited claims and each claim is checked against its sources before it is shown. The test domain is a question-answering assistant for the degree requirements of the SJSU MS Artificial Intelligence program. It answers general policy questions from official, publicly available SJSU documents. When the evidence is insufficient, or a question depends on an individual academic record, it points users to official advising.

All configurations share the corpus, retriever and answer model, so differences in results come from the verification gate.

![The demo answering a question: the answer with its cited source, and a table showing how the LLM judge and NLI model checked the claim](docs/images/demo.png)

*The Gradio demo (`app/app.py`) with Gemini 3.5 Flash-Lite and the "NLI and LLM judge, per claim" gate. Each claim is shown only if both the judge and the NLI model find it supported by the excerpts it cites.*

Project documents:
- [Results](docs/results.md)
- [Limitations and future work](docs/limitations-and-future-work.md)
- [User testing](docs/user-testing.md)

## Summary

The answer model writes each answer as a list of short claims, each citing the retrieved excerpts it comes from. A gate checks every claim against its cited excerpts, using one of two checkers:

- **NLI (natural language inference):** `cross-encoder/nli-deberta-v3-small` must entail each sentence of the claim with probability ≥ 0.8. It is local and fast, but it reads wording closely, so it also rejects correct paraphrases.
- **LLM judge:** a second model call labels the claim "supported", "insufficient" or "contradicted", with a reason. It accepts paraphrases but needs a capable model; 4-bit Qwen3-8B judged poorly.

A gate applies to the **whole answer**, or **per claim**, in which case only the claims that pass are shown. When nothing passes, the user gets a refusal that links the official pages that retrieval found.

The final evaluation ran 10 development and 26 held-out test questions, with four drafts each, through Qwen3-8B (local) and Gemini 3.5 Flash-Lite (API). Main results:

- Every gate significantly reduced the share of Qwen3-8B's test answers that contained an unsupported claim: from 48% to between 6% and 22%. The change in correct behavior is not significant with 26 questions.
- The answer model mattered more than the gate. Ungated Gemini (0.67 correct behavior, no unsupported claims) beat Qwen with its best gate (0.56).
- Per-claim gating kept more supported claims at equal or higher precision. The per-claim LLM judge is the demo's default.
- Hybrid retrieval (BGE + BM25) beat dense retrieval; reranking did not help.

## Document Corpus

The corpus holds 536 passages (about 64k words) from 54 official SJSU pages and PDFs. They cover the MS AI program's regular and special sessions, general graduate guidance and the 2026-27 catalog.

- **7 handpicked sources** are kept unchanged in `sources.txt`.
- **47 discovered sources:** discovery ranked linked pages against the proposal's queries, and notebook 02 pre-approved the top 50. Three of those were then rejected:
  - the university-wide Fall 2026 and Spring 2027 class schedules, about 200k words each, which would have outweighed the rest of the corpus;
  - an accessible copy of the candidacy petition PDF, which has the same text as a petition PDF already kept.

The dataset lives in `data/sjsu_msai_pages/`:

| Path | Contents | Tracked |
| --- | --- | --- |
| `sources.txt` | The original handpicked URLs | yes |
| `sources.json` | Sources to collect (handpicked plus approved discovery pages) with slug, URL, format, raw path and optional scope, role and catalog year | yes |
| `discovery.json`, `discovery_candidates.json` | Links found on the sources by page region, and the ranked candidates with review decisions | yes |
| `passages.jsonl` | Chunked passages with source metadata: the corpus of record | yes |
| `raw/`, `processed/` | Fetched HTML and supplied PDFs; one [DoclingDocument](https://docling-project.github.io/docling/concepts/docling_document/) JSON per source | no |
| `cache/`, `indexes/` | Discovery page cache and cached BGE embeddings | no |

The experiments need only `passages.jsonl`. `catalog.sjsu.edu` blocks automated requests, so catalog files must be saved by hand at their `raw_path`.

## Pipeline

Run the command-line entry points from the repository root. Each accepts `--help`, and `--dataset` selects another folder under `data/`. The notebooks call the same functions to preview each stage.

```
python -m msai_qa.collection            # fetch, clean, and convert every source to Docling JSON
python -m msai_qa.discovery --depth 2   # rank discovered links against the proposal's 20 queries
python -m msai_qa.corpus                # chunk the Docling JSON into passages.jsonl
python -m msai_qa.retrieval_eval        # compare retrieval methods on the gold passages (no LLM)
python -m msai_qa.build_colab           # regenerate notebook 07 after changing runtime modules, prompts, or judge cases
python -m msai_qa.judge_check           # run the LLM judge on the hand-labeled claims
python -m msai_qa.run_checks RUN_DIR    # health checks on a saved run (--baseline RUN_DIR to compare)
python -m msai_qa.summary RUN_DIR ...   # metrics and gate effects with bootstrap intervals, to evaluation/summary/
python -m msai_qa.figures --claims RUN_DIR ...  # results figures, to figures/
python -m msai_qa.repair RUN_DIR        # redo a run's failed model calls, e.g. after a quota error (--dry-run lists them)
python -m msai_qa.labels --review RUN_DIR  # review sheet and template for a run's unlabeled drafts
python -m msai_qa.labels --gold FILE     # gold passages per question, independent of runs
python -m msai_qa.labels --merge FILE    # merge a filled review template or gold file
python -m msai_qa.labels --refresh       # update stored passage IDs after a corpus rebuild
```

## Implementation Details

- **Ingestion and chunking:** Docling converts cleaned HTML and PDFs to DoclingDocument JSON. HybridChunker then chunks it using the BGE tokenizer.
- **Embeddings:** `BAAI/bge-small-en-v1.5`. The rerank methods use the cross-encoder `BAAI/bge-reranker-v2-m3` (or `BAAI/bge-reranker-base`).
- **Local LLM:** Qwen3, quantized Q4_K_M, with 4,096 context tokens and thinking disabled. Colab evaluation uses Qwen3-8B (`Qwen/Qwen3-8B-GGUF`, 5.0 GB); local CPU smoke tests and the demo use Qwen3-1.7B (`ggml-org/Qwen3-1.7B-GGUF`). All layers are offloaded to the GPU when CUDA and a GPU build of llama-cpp-python are available.
- **Gemini backend:** `generation.GeminiSession` runs `gemini-3.5-flash-lite` as the answer model or the judge, through the same interface as Qwen.
  - It asks for JSON output with minimal thinking, spaces requests to stay under the free-tier rate (`GEMINI_REQUESTS_PER_MINUTE`), and retries rate-limit and server errors.
  - It packs evidence with the Qwen3-8B tokenizer, so it sees the same excerpts as Qwen3-8B.
  - The key is read from `GEMINI_API_KEY`, in Colab secrets or in `.env`.
- **NLI gate:** `cross-encoder/nli-deberta-v3-small`.
- **LLM judge:** the loaded model with a separate prompt, or another model set in notebook 07.
- **Refusals:** a fixed template rather than generated text. It gives the reason (the model abstained, the gate could not verify the answer, the check failed, or generation failed), lists up to three official pages from the retrieved passages, and says whom to contact about an individual record.

## Demo

`app/app.py` is a Gradio interface to the pipeline:
1. hybrid retrieval of five passages;
2. a greedy draft of cited claims;
3. a gate the user picks: NLI, the LLM judge or both, per claim or on the whole answer, or no gate.

Under an answer, it shows each claim's judge label and reason, its NLI entailment score with the exact excerpt text the score came from, and the full evidence given to the model.

```bash
python app/app.py                    # Gemini 3.5 Flash-Lite when GEMINI_API_KEY is set (environment or .env)
python app/app.py --llm Qwen3-1.7B   # local model, no API key; runs on a CPU
python app/app.py --share            # also a temporary public link
```

**Sign-in:** to require basic auth, for example on a `--share` link, set `GRADIO_AUTH_USERNAME` and `GRADIO_AUTH_PASSWORD` (see `.env.example`). With both unset the demo is open; with only one set, it does not start.

**Differences from the evaluation:**
- Demo requests to Gemini are not spaced.
- The embedding index is cached in `data/<dataset>/indexes/`.
- The demo excludes three sources from retrieval and uses its own refusal wording (see [docs/user-testing.md](docs/user-testing.md)).

## Notebooks

Notebooks 01–06 run locally to preview pipeline steps, make smoke runs and inspect output. Notebook 07 runs the full evaluation on Colab.

| Notebook | Purpose |
| --- | --- |
| [01: Source collection preview](notebooks/01_source_collection.ipynb) | Fetch and clean one source, inspect its links by page region, and view its Docling conversion. |
| [02: Discovery review](notebooks/02_discovery_review.ipynb) | Browse ranked discovery candidates and their matching passages, list blocked catalog links to save by hand, record approve/reject decisions, and draft `sources.json` entries. |
| [03: Corpus and chunking preview](notebooks/03_corpus_exploration.ipynb) | Preview the processed corpus, try HybridChunker settings, and inspect passages. |
| [04: RAG smoke test](notebooks/04_rag_smoke_test.ipynb) | Walk one question through retrieval, evidence packing and a Qwen draft, on a CPU. |
| [05: Pipeline smoke test](notebooks/05_pipeline_smoke_test.ipynb) | Run the three-mode comparison on two questions, on a CPU, using the same code path as notebook 07. Save a run to `evaluation/results/smoke/`. |
| [06: Analysis playground](notebooks/06_analysis_playground.ipynb) | Load a run and view its metrics, figures, NLI threshold sweep, run checks and error-review tables. |
| [07: Colab evaluation](notebooks/07_colab_inference.ipynb) | Run every variant on a greedy draft and three sampled drafts per question, with checkpoints on Drive. Check the judge, match the human labels, and save metrics, plots and a ZIP of the run. |

Notebook 07 embeds a snapshot of the runtime modules, prompts, judge cases and labels, and each run archives the code it used. After changing any of them, regenerate the notebook with `python -m msai_qa.build_colab`; a test fails if the committed notebook is stale.

To run notebook 07:
1. Upload `data/sjsu_msai_pages/passages.jsonl` to `MyDrive/cmpe259_msai/sjsu_msai_pages/`, or let the notebook upload it.
2. Use a GPU runtime and run all cells.

The first run compiles llama-cpp-python for CUDA, which takes about 80 minutes on a T4, and caches the wheel in `MyDrive/cmpe259_msai/wheels/`. Runs are written to `MyDrive/cmpe259_msai/runs/<RUN_NAME>/`. To resume after a disconnect, set `RUN_NAME` to the interrupted run. To analyze a run locally, extract its ZIP into `evaluation/results/` and open notebook 06.

## Local Setup (venv)

From the repository root, on Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, create the environment with `py -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Then choose the venv as the notebook kernel.

If llama-cpp-python fails to install:
1. Use Python 3.12 and install a prebuilt wheel:

   ```bash
   pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
   ```

2. If that also fails on Windows, install Visual Studio Build Tools with the C++ desktop development packages. Then, from the "x64 Native Tools Command Prompt" with the venv active, run:

   ```
   pip install --force-reinstall --no-cache-dir --no-deps llama-cpp-python
   ```

## Project Structure

```
claim-verified-rag/
├── msai_qa/            # Pipeline package; command-line modules run as python -m msai_qa.<module>
├── prompts/            # answer.md (cited-claim answer prompt), judge.md (claim-support rubric)
├── data/sjsu_msai_pages/  # Corpus (see Document Corpus)
├── evaluation/
│   ├── datasets/       # questions.jsonl (36 questions, split, category), labels.json, judge_cases.jsonl (16 hand-labeled claims)
│   ├── results/        # dev/ and test/ archives of the final runs; smoke/ runs (untracked)
│   ├── retrieval/      # Retrieval method comparison
│   └── summary/        # Metrics and gate effects of the final runs
├── figures/            # Figures of docs/results.md
├── app/                # app.py (Gradio UI), demo.py (demo pipeline, no UI code)
├── notebooks/          # 01-07 (see Notebooks)
├── tests/              # Offline tests with small doubles for models and network
└── docs/               # Results, limitations, user testing
```

## Testing

From the repository root, run `python -m unittest discover -s tests`. The tests use no network or model weights: requests, Docling conversion, chunking and models are replaced by small doubles, and notebooks 01–06 are executed end to end against a temporary dataset.

## How the Modules Work

Command-line options and behavior not described here are in each module's docstring and `--help`.

1. **Collection** (`collection`):
   - Saves each page's HTML unchanged and lists its links by page region.
   - Removes navigation, sidebar and footer, then converts the main content, or the PDF, to DoclingDocument JSON.
   - Never fetches from `catalog.sjsu.edu`.
2. **Discovery** (`discovery`):
   - Fetches in-scope links politely and scores them against the proposal's queries with BM25, optionally adding BGE similarity.
   - Scores the existing corpus too, so the gaps a candidate would fill show.
   - Down-weights other programs and undergraduate admissions, and flags corporate cohorts and older catalog editions.
   - Notebook 02 records the review decisions, and reruns keep them.
3. **Chunking** (`corpus`):
   - Runs HybridChunker with the BGE tokenizer. Each passage's context is the source title plus its heading path, within BGE's 512-token input, and passages keep Docling's item references and PDF page numbers.
   - Moves link targets out of the text into a `links` list, so URLs use no tokens.
   - A heading with no body of its own joins the next passage's heading path. Headings after a source's last body text become a passage of their own.
   - Writes tables one row per line with column labels, so a long table splits between rows rather than mid-row.
   - A transformers warning about sequences longer than 512 tokens is harmless. The run fails if a final passage would not fit.
4. **Retrieval** (`retrieval`, `retrieval_eval`):
   - Methods: dense (BGE cosine), BM25, hybrid (reciprocal-rank fusion), or either reranked by a cross-encoder.
   - BM25 keeps domain tokens such as "ms" and "ai", which separate MS AI pages from other programs' pages.
   - `retrieval_eval` scores every method against the gold passages, without an LLM.
5. **Generation** (`generation`):
   - The prompt numbers the evidence [1], [2], …, and claim citations map back to passage IDs. A corpus rebuild, which renames passages, therefore leaves prompts and drafts unchanged.
   - Excerpt labels that the model writes into claim text are removed.
6. **Gates** (`gates`):
   - NLI scores each sentence of a claim separately, so an easily entailed sentence cannot carry a false one.
   - Premises are single sentences and adjacent sentence pairs of each cited passage, with Markdown removed and lines rejoined, because the model calls a whole passage neutral even when one of its sentences states the claim.
   - A passage of at most 96 tokens is also scored whole, so that a claim stating a short list can be entailed.
7. **Experiment and analysis** (`experiment`, `analysis`, `summary`, `figures`):
   - Retrieves once per question, then makes one draft per decoding (greedy, and seeds 42, 7 and 1234), with a checkpoint per draft.
   - Analysis reports metrics per decoding kind and mode, and bootstraps gate effects over questions.
   - It derives further gates from the stored NLI scores and judge verdicts, without any model: `nli_and_judge`, `nli_or_judge`, `judge_relaxed_nli` (the judge plus NLI at 0.05), and per-claim `_claims` variants.
   - The metrics are defined in [docs/results.md](docs/results.md).
8. **Run checks and repair** (`run_checks`, `repair`): flag errors and signs of prompt drift in a saved run, without a model, and redo failed model calls from their stored inputs.
9. **Labels** (`labels`):
   - The single label dataset, `evaluation/datasets/labels.json`, is keyed by content: question, evidence text, answer claims, and claim text with its cited passages. Labels therefore carry over to every run that repeats that content, even after a corpus rebuild.
   - Labeling steps:
     1. `--review RUN_DIR` writes a review sheet and a template of what is still unlabeled.
     2. Fill in the template and `--merge` it.
     3. `--gold` sets gold passages independently of any run.
   - Choose gold passages from the whole corpus, not from one run's excerpts, or recall is 1 by construction. Use the smallest set that answers the question.
   - After merging, rebuild notebook 07, or set `UPLOAD_LABELS = True` there.

## License

The code and documentation are released under the [MIT License](LICENSE). The corpus in `data/sjsu_msai_pages/`, and the page excerpts quoted in `evaluation/` (the judge cases and the run archives), come from publicly available San José State University web pages and PDFs. That text belongs to SJSU and is not covered by the MIT License; it is included only to reproduce the experiments.
