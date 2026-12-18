"""File, hashing, and device helpers shared by every stage (no third-party imports)."""

import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()] if path.exists() else []


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                                 for row in rows), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")).hexdigest()


def file_sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def versions():
    result = {}
    for name in ("numpy", "pandas", "transformers", "sentence-transformers", "torch",
                 "docling", "docling-core", "llama-cpp-python", "huggingface-hub"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            pass
    return result


def safe_path(root, relative):
    """Resolve `relative` under `root`, refusing paths that escape it."""
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Artifact path escapes its directory")
    return path


def hf_revision(repo_id, config=None, filename="config.json"):
    """Commit hash of a Hugging Face model, for run identities.

    Older transformers record it on the config; otherwise it is read from the local cache
    snapshot the model was loaded from (no network). None when neither is available.
    """
    revision = getattr(config, "_commit_hash", None)
    if revision:
        return revision
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    path = try_to_load_from_cache(repo_id, filename)
    return Path(path).parent.name if isinstance(path, str) else None


def cuda_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
