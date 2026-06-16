"""
Lightweight vector store using sentence-transformers + numpy.
Persists embeddings as .npy files and metadata as JSON — no external DB required.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

STORE_PATH = Path(__file__).parent.parent / "data" / "vectors"
MODEL_NAME = "all-MiniLM-L6-v2"

_model: SentenceTransformer | None = None
_embeddings: np.ndarray | None = None   # shape (N, D)
_metadata: list[dict] | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _load() -> tuple[np.ndarray, list[dict]]:
    global _embeddings, _metadata
    if _embeddings is not None and _metadata is not None:
        return _embeddings, _metadata

    emb_path = STORE_PATH / "embeddings.npy"
    meta_path = STORE_PATH / "metadata.json"

    if emb_path.exists() and meta_path.exists():
        _embeddings = np.load(str(emb_path))
        _metadata = json.loads(meta_path.read_text())
    else:
        _embeddings = np.empty((0, 384), dtype=np.float32)
        _metadata = []

    return _embeddings, _metadata


def _save(embeddings: np.ndarray, metadata: list[dict]) -> None:
    global _embeddings, _metadata
    STORE_PATH.mkdir(parents=True, exist_ok=True)
    np.save(str(STORE_PATH / "embeddings.npy"), embeddings)
    (STORE_PATH / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    _embeddings = embeddings
    _metadata = metadata


def _cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q = query / (np.linalg.norm(query) + 1e-10)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10
    return (matrix / norms) @ q


@dataclass
class SearchResult:
    content: str
    source: str
    score: float


def add_documents(chunks: list[str], source: str) -> int:
    embs, meta = _load()
    new_embs = _get_model().encode(chunks, show_progress_bar=False, convert_to_numpy=True)
    new_meta = [{"content": c, "source": source, "chunk_index": i} for i, c in enumerate(chunks)]

    # Remove existing chunks from same source before re-adding
    if meta:
        keep = [i for i, m in enumerate(meta) if m["source"] != source]
        embs = embs[keep] if len(keep) > 0 else np.empty((0, new_embs.shape[1]), dtype=np.float32)
        meta = [meta[i] for i in keep]

    combined_embs = np.vstack([embs, new_embs]) if embs.shape[0] > 0 else new_embs
    combined_meta = meta + new_meta
    _save(combined_embs, combined_meta)
    return len(chunks)


def search(query: str, n_results: int = 5) -> list[SearchResult]:
    embs, meta = _load()
    if embs.shape[0] == 0:
        return []

    query_emb = _get_model().encode([query], show_progress_bar=False, convert_to_numpy=True)[0]
    scores = _cosine_similarity(query_emb, embs)
    top_k = min(n_results, len(scores))
    top_indices = np.argsort(scores)[::-1][:top_k]

    return [
        SearchResult(
            content=meta[i]["content"],
            source=meta[i]["source"],
            score=float(scores[i]),
        )
        for i in top_indices
    ]


def get_stats() -> dict[str, int]:
    _, meta = _load()
    sources = {m["source"] for m in meta}
    return {"total_chunks": len(meta), "total_sources": len(sources)}
