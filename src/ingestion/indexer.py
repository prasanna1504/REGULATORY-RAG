"""Builds two retrieval indices over the chunked corpus:

1. ChromaDB dense index using BGE-large-en-v1.5 embeddings
2. rank-bm25 sparse index persisted as a pickle

Both are keyed on the same ``chunk_id`` so the hybrid retriever can fuse
results by id.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Iterable

import chromadb
from chromadb.config import Settings
import torch
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.config import COLLECTION_NAME, EMBEDDING_MODEL, INDEX_DIR
from src.ingestion.chunker import Chunk


_MIN_LATIN_RATIO = 0.30


def _is_valid_chunk_text(text: str) -> bool:
    """Filter out Hindi/Devanagari bilingual pages and OCR garbage before indexing."""
    if not text:
        return False
    latin = len(re.findall(r"[a-zA-Z]", text))
    return latin / len(text) >= _MIN_LATIN_RATIO


def _tokenise(text: str) -> list[str]:
    # Matches the tokenisation used by BM25Retriever at query time.
    return re.findall(r"[a-z0-9]+", text.lower())


class Indexer:
    def __init__(self, persist_dir: Path = INDEX_DIR, embedding_model: str = EMBEDDING_MODEL):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._embedding_model_name = embedding_model
        self._embedder: SentenceTransformer | None = None
        self.chroma_client = chromadb.PersistentClient(
            path=str(self.persist_dir / "chroma"),
            settings=Settings(anonymized_telemetry=False),
        )

    @property
    def embedder(self) -> SentenceTransformer:
        # Lazy load so scripts that only need the sparse index don't pay
        # the ~1.3GB download/load cost.
        if self._embedder is None:
            device = "cpu"
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            
            print(f"Loading {self._embedding_model_name} on {device}...")
            self._embedder = SentenceTransformer(self._embedding_model_name, device=device)
            if device == "mps":
                self._embedder.half()
            
            # Optimization: limit sequence length to match our chunk size.
            # BGE-M3 default is 8192, which can cause massive memory spikes.
            self._embedder.max_seq_length = 512
        return self._embedder

    # ------------------------------------------------------------------
    # Dense
    # ------------------------------------------------------------------
    def build_dense_index(
        self,
        chunks: list[Chunk],
        collection_name: str = COLLECTION_NAME,
        batch_size: int = 512,
    ) -> None:
        try:
            self.chroma_client.delete_collection(collection_name)
        except Exception:
            pass

        collection = self.chroma_client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Buffer data to write in larger blocks to reduce disk IO overhead
        buffer_ids = []
        buffer_embeddings = []
        buffer_documents = []
        buffer_metadatas = []

        chunks = [c for c in chunks if _is_valid_chunk_text(c.text)]
        for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
            batch = chunks[i : i + batch_size]
            
            # This is the heavy lifting on GPU
            embeddings = self.embedder.encode(
                [c.text for c in batch],
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()

            buffer_ids.extend([c.chunk_id for c in batch])
            buffer_embeddings.extend(embeddings)
            buffer_documents.extend([c.text for c in batch])
            buffer_metadatas.extend([
                {
                    "doc_id": c.doc_id,
                    "page_num": c.page_num,
                    "regulator": c.metadata.get("regulator", ""),
                    "title": c.metadata.get("title", ""),
                }
                for c in batch
            ])

            # Write to Chroma every ~2000 items to keep a balance between IO and RAM
            if len(buffer_ids) >= 2048:
                collection.add(
                    ids=buffer_ids,
                    embeddings=buffer_embeddings,
                    documents=buffer_documents,
                    metadatas=buffer_metadatas,
                )
                buffer_ids, buffer_embeddings, buffer_documents, buffer_metadatas = [], [], [], []

        # Final flush
        if buffer_ids:
            collection.add(
                ids=buffer_ids,
                embeddings=buffer_embeddings,
                documents=buffer_documents,
                metadatas=buffer_metadatas,
            )

        print(f"Indexed {len(chunks)} chunks into dense store '{collection_name}'")

    # ------------------------------------------------------------------
    # Sparse
    # ------------------------------------------------------------------
    def build_sparse_index(self, chunks: list[Chunk]) -> None:
        chunks = [c for c in chunks if _is_valid_chunk_text(c.text)]
        tokenised = [_tokenise(c.text) for c in chunks]
        bm25 = BM25Okapi(tokenised)

        payload = {
            "bm25": bm25,
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "metadata": {
                        "doc_id": c.doc_id,
                        "page_num": c.page_num,
                        "regulator": c.metadata.get("regulator", ""),
                        "title": c.metadata.get("title", ""),
                    },
                }
                for c in chunks
            ],
        }
        with open(self.persist_dir / "bm25.pkl", "wb") as fh:
            pickle.dump(payload, fh)
        print(f"Indexed {len(chunks)} chunks into sparse store")

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    def build_all(self, chunks: Iterable[Chunk]) -> None:
        chunks = list(chunks)
        if not chunks:
            raise ValueError("No chunks to index -- did you parse any PDFs?")
        self.build_sparse_index(chunks)
        self.build_dense_index(chunks)
