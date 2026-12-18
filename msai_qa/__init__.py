"""SJSU MS AI degree-requirements QA: standard vs claim-verified RAG.

Pipeline stages, each a module (model and Docling imports stay lazy):
    collection  fetch sources, strip page chrome, convert to DoclingDocument JSON
    corpus      load the Docling corpus and chunk it into passages
    discovery   rank discovered links against the proposal's user queries
    retrieval   BGE embeddings and exact cosine retrieval
    generation  Qwen answers with cited claims
    gates       NLI and LLM-judge claim-verification gates
    experiment  paired three-mode runs with checkpoints, run archives
    labels      human label dataset: matching runs by content, review and gold-passage files
    analysis    metrics, figures, and error review for a saved run
    run_checks  health checks on a saved run's output
    judge_check the LLM judge on hand-labeled claims
    build_colab regenerate notebook 07's embedded runtime

Full runs are command-line entry points (`python -m msai_qa.<module> --help`);
the notebooks call the same functions to preview and smoke-test each stage.
"""
