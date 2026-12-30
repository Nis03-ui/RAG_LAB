"""Per-user FAISS vector indexes backed by a shared embedding model."""

from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class UserVectorStore:
    def __init__(self, index_path: Path, model_name: str):
        self.index_path = Path(index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = SentenceTransformer(model_name)
        self.index = faiss.read_index(str(self.index_path)) if self.index_path.exists() else None

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def add(self, texts: list[str], vector_ids: list[int]) -> None:
        if not texts:
            return
        if len(texts) != len(vector_ids):
            raise ValueError("texts and vector_ids must have the same length.")

        vectors = self._embed(texts)
        if self.index is None:
            base = faiss.IndexFlatIP(vectors.shape[1])
            self.index = faiss.IndexIDMap2(base)
        elif self.index.d != vectors.shape[1]:
            raise ValueError(
                "Embedding dimension does not match the existing index. "
                "Rebuild the user's index with the configured embedding model."
            )

        ids = np.asarray(vector_ids, dtype=np.int64)
        self.index.add_with_ids(vectors, ids)
        self.save()

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        if self.index is None or self.index.ntotal == 0:
            return []
        vector = self._embed([query])
        scores, ids = self.index.search(vector, top_k)
        return [
            (int(vector_id), float(score))
            for vector_id, score in zip(ids[0], scores[0])
            if vector_id != -1
        ]

    def remove(self, vector_ids: list[int]) -> None:
        if self.index is None or not vector_ids:
            return
        ids = np.asarray(vector_ids, dtype=np.int64)
        self.index.remove_ids(ids)
        self.save()

    def save(self) -> None:
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))
