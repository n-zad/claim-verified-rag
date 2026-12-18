"""Retrieval: BGE embeddings with a checksummed on-disk cache and exact cosine search, BM25,
their reciprocal-rank fusion, a cross-encoder reranker, and ranking metrics.

Methods (`retrieve(method=...)`):
    dense          BGE cosine similarity
    bm25           BM25 over the same passage contexts
    hybrid         reciprocal-rank fusion of the dense and BM25 rankings
    dense_rerank   the top `candidates` dense passages, reordered by the reranker
    hybrid_rerank  the top `candidates` hybrid passages, reordered by the reranker
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

from . import utils

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"  # beat bge-reranker-base on development questions; slow on a CPU
METHODS = ("dense", "bm25", "hybrid", "dense_rerank", "hybrid_rerank")
RRF_K = 60  # the usual reciprocal-rank-fusion constant: 1 / (60 + rank)
CANDIDATES = 20  # passages passed to the reranker
RERANK_MAX_TOKENS = 512
RERANK_BATCH = 16

# English function words only: domain words such as "ai", "ms", and "program" separate MS AI
# pages from other programs' pages here (discovery adds them as stopwords for its own scoring).
ENGLISH_STOPWORDS = frozenset("""
a about above after again all also am an and any are as at be been before being below between both
but by can could did do does doing during each few for from further had has have having how i if in
into is it its may might must no nor not of on once only or other our out over own same should so
some such than that the their them then there these they this those through to too under until up
very was we were what when where which while who whom why will with would you your
""".split())
KEEP_SHORT = frozenset({"cr", "nc", "ms", "ai"})  # two-letter tokens kept (others are mostly noise)


def tokenize(text, stopwords=ENGLISH_STOPWORDS):
    """Lowercase word tokens of at least two characters (digits and KEEP_SHORT excepted), with
    a light plural stemmer."""
    tokens = []
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if len(token) < 2 or (len(token) == 2 and token not in KEEP_SHORT and not token.isdigit()):
            continue
        if token in stopwords:
            continue
        if len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tokens


class BM25:
    def __init__(self, documents, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(doc) for doc in documents]
        self.lengths = [len(doc) for doc in documents]
        self.avg = sum(self.lengths) / max(1, len(self.lengths))
        frequency = Counter(term for doc in self.docs for term in doc)
        n = len(self.docs)
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}

    def score(self, terms, index):
        doc, length = self.docs[index], self.lengths[index]
        total = 0.0
        for term in terms:
            tf = doc.get(term, 0)
            if tf:
                total += self.idf[term] * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * length / self.avg))
        return total

    def ceiling(self, terms):
        # Score of a passage that matches every original query term often: normalizes to ~[0, 1].
        return sum(self.idf.get(term, 0.0) for term in terms) * (self.k1 + 1) or 1.0


def build_bm25(passages):
    """A BM25 index over the passage contexts (the same text BGE embeds)."""
    return BM25([tokenize(p["context"]) for p in passages])


class Reranker:
    """A cross-encoder that scores (query, passage) pairs; higher is more relevant."""

    def __init__(self, device=None, model=RERANK_MODEL):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or utils.cuda_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.device).eval()
        self.identity = {"model": model, "revision": utils.hf_revision(model, self.model.config),
                         "max_tokens": RERANK_MAX_TOKENS}

    def score(self, query, texts):
        scores = []
        for start in range(0, len(texts), RERANK_BATCH):
            batch = texts[start:start + RERANK_BATCH]
            # Long passages lose their end (only the passage side is truncated).
            encoded = self.tokenizer([query] * len(batch), batch, padding=True, truncation="only_second",
                                     max_length=RERANK_MAX_TOKENS, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                scores.extend(self.model(**encoded).logits.view(-1).float().cpu().tolist())
        return scores


def load_reranker(device=None, model=RERANK_MODEL):
    return Reranker(device, model)


def retrieval_identity(method, reranker=None, candidates=CANDIDATES):
    """The retrieval settings a run records (beside the embedding index identity)."""
    if method not in METHODS:
        raise ValueError(f"Unknown retrieval method {method!r}; choose one of {', '.join(METHODS)}")
    identity = {"method": method}
    if method in ("bm25", "hybrid", "hybrid_rerank"):
        identity["bm25"] = {"k1": 1.2, "b": 0.75, "tokenizer": "english_stopwords_plural_stem"}
    if method in ("hybrid", "hybrid_rerank"):
        identity["rrf_k"] = RRF_K
    if method.endswith("_rerank"):
        if reranker is None:
            raise ValueError(f"{method} needs a reranker (load_reranker)")
        identity.update(candidates=candidates, reranker=reranker.identity)
    return identity


def load_embedder(device=None):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device=device or utils.cuda_device())


def corpus_id(passages):
    # Includes review decisions and all citation metadata, excludes retrieval scores.
    return utils.digest([{k: v for k, v in p.items() if k != "score"}
                         for p in sorted(passages, key=lambda p: p["passage_id"])])


def build_embeddings(passages, embedder, index_dir):
    """Embed passage contexts once; reuse the cache only when its identity and checksum match."""
    import numpy as np
    texts = [p["context"] for p in passages]
    if any(len(embedder.tokenizer.encode(t, add_special_tokens=True)) > embedder.max_seq_length
           for t in texts):
        raise ValueError("A contextualized passage would be silently truncated by BGE")
    identity = {"corpus_id": corpus_id(passages), "model": EMBED_MODEL,
                "passage_ids": [p["passage_id"] for p in passages],
                "model_revision": utils.hf_revision(EMBED_MODEL, embedder[0].auto_model.config),
                "packages": utils.versions(), "normalized": True, "document_prefix": ""}
    path = Path(index_dir) / utils.digest(identity)
    path.mkdir(parents=True, exist_ok=True)
    vectors_path = path / "embeddings.npy"
    if vectors_path.exists():
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if meta["identity"] != identity or utils.file_sha256(vectors_path) != meta["vectors_sha256"]:
            raise ValueError("Embedding cache metadata or checksum mismatch")
        vectors = np.load(vectors_path, allow_pickle=False)
    else:
        # Passage headings are included, the retrieval instruction is deliberately absent.
        vectors = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True,
                                  convert_to_numpy=True)
        np.save(vectors_path, vectors, allow_pickle=False)
        utils.write_json(path / "metadata.json", {"identity": identity,
                         "vectors_sha256": utils.file_sha256(vectors_path),
                         "passage_ids": [p["passage_id"] for p in passages]})
    if vectors.shape != (len(passages), embedder.get_sentence_embedding_dimension()):
        raise ValueError("Embedding shape mismatch")
    return vectors, identity


def dense_scores(query, vectors, embedder):
    instructed = QUERY_PREFIX + query
    if len(embedder.tokenizer.encode(instructed)) > embedder.max_seq_length:
        raise ValueError("Query exceeds BGE context; shorten it")
    vector = embedder.encode([instructed], normalize_embeddings=True, convert_to_numpy=True)[0]
    return vectors @ vector


def _ranking(scores):
    """Passage indices from best to worst score, ties in corpus order."""
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def retrieve(query, passages, vectors, embedder, k=5, method="dense", bm25=None, reranker=None,
             candidates=CANDIDATES):
    """The top `k` passages for `query` by `method` (see the module docstring). Each carries its
    final `score` and, under `retrieval`, the scores and ranks that produced it."""
    if method not in METHODS:
        raise ValueError(f"Unknown retrieval method {method!r}; choose one of {', '.join(METHODS)}")
    details = [{} for _ in passages]
    rankings = {}
    if method != "bm25":
        dense = [float(s) for s in dense_scores(query, vectors, embedder)]
        rankings["dense"] = _ranking(dense)
        for i, score in enumerate(dense):
            details[i]["dense_score"] = score
    if method in ("bm25", "hybrid", "hybrid_rerank"):
        if bm25 is None:
            raise ValueError(f"{method} needs a BM25 index (build_bm25)")
        terms = tokenize(query)
        lexical = [bm25.score(terms, i) for i in range(len(passages))]
        rankings["bm25"] = _ranking(lexical)
        for i, score in enumerate(lexical):
            details[i]["bm25_score"] = score
    for name, order in rankings.items():
        for rank, i in enumerate(order, 1):
            details[i][f"{name}_rank"] = rank
    if method in ("hybrid", "hybrid_rerank"):
        fused = [sum(1 / (RRF_K + details[i][f"{name}_rank"]) for name in rankings) for i in range(len(passages))]
        order, final = _ranking(fused), fused
    else:
        name = "bm25" if method == "bm25" else "dense"
        order, final = rankings[name], [details[i][f"{name}_score"] for i in range(len(passages))]
    if method.endswith("_rerank"):
        if reranker is None:
            raise ValueError(f"{method} needs a reranker (load_reranker)")
        pool = order[:max(k, candidates)]
        reranked = reranker.score(query, [passages[i]["context"] for i in pool])
        for i, score in zip(pool, reranked):
            details[i]["rerank_score"] = score
        order = sorted(pool, key=lambda i: -details[i]["rerank_score"])
        final = {i: details[i]["rerank_score"] for i in pool}
    return [{**passages[i], "score": float(final[i]), "retrieval": details[i]} for i in order[:k]]


def ranking_metrics(ranked_ids, gold, k):
    """Recall@k, reciprocal rank@k, and binary nDCG@k of a ranked list of passage IDs against a
    nonempty gold set."""
    gold = set(gold)
    if not gold:
        raise ValueError("Ranking metrics need at least one gold passage")
    hits = [pid in gold for pid in ranked_ids[:k]]
    dcg = sum(1 / math.log2(rank + 2) for rank, hit in enumerate(hits) if hit)
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(gold), k)))
    return {"recall": sum(hits) / len(gold),
            "reciprocal_rank": next((1 / (rank + 1) for rank, hit in enumerate(hits) if hit), 0.0),
            "ndcg": dcg / ideal}
