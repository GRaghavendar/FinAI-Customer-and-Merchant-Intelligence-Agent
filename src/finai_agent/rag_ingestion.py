"""Build a local vector index for policy and analytics knowledge base documents."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from finai_agent.config import DEFAULT_PATHS, ProjectPaths
from finai_agent.utils import tokenize, write_json


INDEX_FILE = "finai_vector_index.json"


@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    text: str


def discover_documents(paths: ProjectPaths = DEFAULT_PATHS) -> list[Path]:
    roots = [paths.knowledge_base, paths.docs, paths.reports]
    files: list[Path] = []
    for root in roots:
        if root.exists():
            files.extend(sorted(path for path in root.rglob("*") if path.suffix.lower() in {".md", ".txt", ".json"}))
    return files


def chunk_text(text: str, source: str, max_tokens: int = 140, overlap: int = 25) -> list[DocumentChunk]:
    words = text.split()
    chunks: list[DocumentChunk] = []
    if not words:
        return chunks
    start = 0
    counter = 0
    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunk_words = words[start:end]
        chunks.append(DocumentChunk(chunk_id=f"{source}::chunk-{counter}", source=source, text=" ".join(chunk_words)))
        if end == len(words):
            break
        start = max(end - overlap, start + 1)
        counter += 1
    return chunks


def load_chunks(paths: ProjectPaths = DEFAULT_PATHS) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    root = paths.root
    for file_path in discover_documents(paths):
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        source = str(file_path.relative_to(root)).replace("\\", "/")
        searchable_text = f"Source file: {source}\nSource topic: {file_path.stem.replace('_', ' ')}\n{text}"
        chunks.extend(chunk_text(searchable_text, source))
    return chunks


class HashingEmbeddingModel:
    """Deterministic local embedding fallback with no external model download."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions
        self.name = "local_hashing_embedding_fallback"

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimensions), dtype=float)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.dimensions
                matrix[row, idx] += 1.0
            norm = np.linalg.norm(matrix[row])
            if norm > 0:
                matrix[row] /= norm
        return matrix


def get_embedding_model() -> Any:
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        model.name = "sentence-transformers/all-MiniLM-L6-v2"
        return model
    except Exception:
        return HashingEmbeddingModel()


def build_vector_index(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, Any]:
    paths.vector_store.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(paths)
    model = get_embedding_model()
    embeddings = model.encode([chunk.text for chunk in chunks]) if chunks else np.zeros((0, 384))
    if not isinstance(embeddings, np.ndarray):
        embeddings = np.asarray(embeddings)
    index = {
        "embedding_model": getattr(model, "name", model.__class__.__name__),
        "synthetic_data_only": True,
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "text": chunk.text,
                "embedding": embeddings[idx].astype(float).round(6).tolist(),
            }
            for idx, chunk in enumerate(chunks)
        ],
    }
    with (paths.vector_store / INDEX_FILE).open("w", encoding="utf-8") as file:
        json.dump(index, file)
    write_json(
        paths.reports / "rag_index_manifest.json",
        {
            "chunk_count": len(chunks),
            "embedding_model": index["embedding_model"],
            "vector_store": str(paths.vector_store / INDEX_FILE),
            "production_mapping": "Use Chroma locally or Vertex AI Vector Search on GCP.",
        },
    )
    return index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build local FinAI RAG vector index.")
    parser.add_argument("--root", type=Path, default=DEFAULT_PATHS.root)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ProjectPaths(root=args.root.resolve())
    index = build_vector_index(paths)
    print(f"Indexed {len(index['chunks'])} chunks into {paths.vector_store / INDEX_FILE}")


if __name__ == "__main__":
    main()
