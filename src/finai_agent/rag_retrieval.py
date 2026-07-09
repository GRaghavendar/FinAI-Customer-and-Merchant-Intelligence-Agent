"""Retrieve grounded evidence from the local vector index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from finai_agent.config import DEFAULT_PATHS, ProjectPaths
from finai_agent.rag_ingestion import HashingEmbeddingModel, INDEX_FILE, build_vector_index, get_embedding_model
from finai_agent.utils import cosine_similarity, tokenize


def load_index(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, Any]:
    index_path = paths.vector_store / INDEX_FILE
    if not index_path.exists():
        return build_vector_index(paths)
    with index_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _embed_query(query: str, index: dict[str, Any]) -> np.ndarray:
    if index.get("embedding_model") == "sentence-transformers/all-MiniLM-L6-v2":
        model = get_embedding_model()
        vector = model.encode([query])[0]
        return np.asarray(vector, dtype=float)
    return HashingEmbeddingModel(dimensions=len(index["chunks"][0]["embedding"]) if index.get("chunks") else 384).encode([query])[0]


def retrieve(query: str, paths: ProjectPaths = DEFAULT_PATHS, top_k: int = 5) -> list[dict[str, Any]]:
    index = load_index(paths)
    chunks = index.get("chunks", [])
    if not chunks:
        return []
    matrix = np.asarray([chunk["embedding"] for chunk in chunks], dtype=float)
    query_vector = _embed_query(query, index)
    scores = cosine_similarity(matrix, query_vector)
    query_tokens = set(tokenize(query))
    rerank_bonus = []
    lowered_query = query.lower()
    for chunk in chunks:
        chunk_tokens = set(tokenize(chunk["text"]))
        overlap = len(query_tokens.intersection(chunk_tokens)) / max(len(query_tokens), 1)
        source = chunk["source"].lower()
        source_boost = 0.0
        if "model metrics" in lowered_query and "model_metrics" in source:
            source_boost += 0.2
        if "leadership" in lowered_query and "business_summary" in source:
            source_boost += 0.2
        if "limitation" in lowered_query and "model_card" in source:
            source_boost += 0.25
        if "merchant risk model" in lowered_query and "model_card" in source:
            source_boost += 0.15
        rerank_bonus.append(overlap * 0.08 + source_boost)
    final_scores = scores + np.asarray(rerank_bonus)
    order = np.argsort(final_scores)[::-1][:top_k]
    return [
        {
            "chunk_id": chunks[idx]["chunk_id"],
            "source": chunks[idx]["source"],
            "snippet": chunks[idx]["text"][:900],
            "score": float(round(final_scores[idx], 4)),
        }
        for idx in order
    ]
