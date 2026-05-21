"""Dense retrieval against the ChromaDB collection built by Indexer."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from src.config import COLLECTION_NAME, EMBEDDING_MODEL, INDEX_DIR

# Module-level cache: reuse the same PersistentClient for the same path.
_CHROMA_CLIENTS: dict[str, Any] = {}


class DenseRetriever:
    def __init__(
        self,
        persist_dir: Path = INDEX_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
    ):
        chroma_path = str(Path(persist_dir) / "chroma")
        if chroma_path not in _CHROMA_CLIENTS:
            _CHROMA_CLIENTS[chroma_path] = chromadb.PersistentClient(
                path=chroma_path,
                settings=Settings(anonymized_telemetry=False),
            )
        self.client = _CHROMA_CLIENTS[chroma_path]
        self.collection = self.client.get_collection(collection_name)
        self.model_name = embedding_model
        
        # Eagerly load model to avoid thread-safety issues in multi-hop path
        self._embedder = SentenceTransformer(self.model_name, device="cpu")

    @property
    def embedder(self) -> SentenceTransformer:
        return self._embedder

    def retrieve(self, query: str, k: int = 20) -> list[dict[str, Any]]:
        vec = self.embedder.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        res = self.collection.query(query_embeddings=[vec], n_results=k)
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        return [
            {
                "chunk_id": ids[i],
                "text": docs[i],
                "metadata": metas[i],
                "score": 1.0 - float(dists[i]),  # cosine distance -> similarity
                "retriever": "dense",
            }
            for i in range(len(ids))
        ]
