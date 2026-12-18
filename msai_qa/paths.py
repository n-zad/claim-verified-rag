"""Project and dataset locations. A dataset lives in data/<name>/:

    sources.txt              original handpicked URLs, kept unchanged (tracked)
    sources.json             sources to collect: handpicked plus approved discovery pages (tracked)
    discovery.json           links found on the sources (tracked)
    discovery_candidates.json ranked discovered pages with review decisions (tracked)
    passages.jsonl           chunked passages, the corpus of record (tracked)
    raw/                     fetched HTML and supplied PDFs (local only)
    processed/               DoclingDocument JSON, one per source (local only)
    cache/                   discovery page cache (local only)
    indexes/                 cached BGE embeddings (local only)
"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = "sjsu_msai_pages"


def dataset_dir(name=DEFAULT_DATASET, project=PROJECT_DIR):
    return Path(project) / "data" / name
