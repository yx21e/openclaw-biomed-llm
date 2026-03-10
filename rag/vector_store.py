import json
from pathlib import Path
from typing import Any


class LocalVectorStore:
    """
    Lightweight placeholder for a real vector DB.
    Stores raw docs now; can be replaced with FAISS, Chroma, or pgvector later.
    """

    def __init__(self, storage_path: str = "data/sample_papers.json") -> None:
        self.storage_path = Path(storage_path)
        self._docs = self._load_docs()

    def _load_docs(self) -> list[dict[str, Any]]:
        if not self.storage_path.exists():
            return []
        with self.storage_path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, list):
            return [d for d in loaded if isinstance(d, dict)]
        return []

    def similarity_search(self, query: str, top_k: int = 2) -> list[dict[str, Any]]:
        query_tokens = set(query.lower().split())
        scored: list[tuple[int, dict[str, Any]]] = []
        for doc in self._docs:
            blob = f"{doc.get('title', '')} {doc.get('abstract', '')}".lower()
            overlap = sum(1 for token in query_tokens if token in blob)
            scored.append((overlap, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for score, doc in scored[:top_k] if score > 0]

