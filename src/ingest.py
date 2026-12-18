"""Corpus loading, embedding, and FAISS + BM25 index builder."""

from __future__ import annotations

import json
import pickle
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from src.config import (
    BM25_PATH,
    CORPUS_PATH,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    INDEX_DIR,
    METADATA_PATH,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Tokenize text for BM25 lexical matching (preserving model/SKU codes)."""
    return _TOKEN_RE.findall(text.lower())


@lru_cache(maxsize=2)
def get_embedder(model_name: str = EMBEDDING_MODEL) -> TextEmbedding:
    """Return cached CPU-only ONNX TextEmbedding instance."""
    return TextEmbedding(
        model_name=model_name,
        threads=4,
        providers=["CPUExecutionProvider"],
    )


def embed_texts(texts: list[str], is_query: bool = False, batch_size: int = 64) -> np.ndarray:
    """Compute L2-normalized float32 embeddings in memory-bounded batches."""
    embedder = get_embedder()
    if is_query:
        arr = np.asarray(list(embedder.query_embed(texts)), dtype=np.float32)
    else:
        chunks_out: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            part = np.asarray(list(embedder.passage_embed(batch, batch_size=batch_size)), dtype=np.float32)
            chunks_out.append(part)
        arr = np.vstack(chunks_out)
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
    return arr / norms


def load_corpus(corpus_path: Path = CORPUS_PATH) -> list[dict[str, Any]]:
    """Read sanitized product chunks from JSONL."""
    records: list[dict[str, Any]] = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_index(
    corpus_path: Path = CORPUS_PATH,
    index_dir: Path = INDEX_DIR,
    force: bool = False,
) -> tuple[faiss.Index, BM25Okapi, list[dict[str, Any]]]:
    """Build or load FAISS, BM25, and chunk metadata."""
    faiss_path = index_dir / FAISS_INDEX_PATH.name
    bm25_path = index_dir / BM25_PATH.name
    meta_path = index_dir / METADATA_PATH.name

    if not force and faiss_path.exists() and bm25_path.exists() and meta_path.exists():
        index = faiss.read_index(str(faiss_path))
        with open(bm25_path, "rb") as f:
            bm25 = pickle.load(f)
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return index, bm25, metadata

    index_dir.mkdir(parents=True, exist_ok=True)
    records = load_corpus(corpus_path)

    # Prepend product_name, vendor, and tbm_tower so embeddings & BM25 capture entity context
    enriched_texts = [
        f"[{r.get('tbm_tower', '')}] {r.get('vendor', '')} {r.get('product_name', '')}\n{r.get('text', '')}"
        for r in records
    ]

    embeddings = embed_texts(enriched_texts, is_query=False)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    tokenized = [tokenize(t) for t in enriched_texts]
    bm25 = BM25Okapi(tokenized)

    faiss.write_index(index, str(faiss_path))
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25, f)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)

    return index, bm25, records
