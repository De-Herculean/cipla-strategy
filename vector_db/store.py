"""
Vector store abstraction for the Knowledge Intelligence Layer.

Prefers ChromaDB with Gemini embeddings (as specified). If chromadb or a
Gemini API key isn't available -- e.g. running fully offline, or during
first-time setup before a key is entered -- it transparently falls back to
a lightweight TF-IDF cosine-similarity index so Resource Manager search and
the agents' RAG retrieval never hard-fail.

Callers only ever talk to `KnowledgeStore`; they don't need to know which
backend is active.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PERSIST_DIR = ROOT_DIR / "vector_db" / "chroma_store"


class KnowledgeStore:
    def __init__(self, persist_dir: Path = DEFAULT_PERSIST_DIR, embed_fn=None):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embed_fn = embed_fn  # callable(list[str]) -> list[list[float]], e.g. Gemini embeddings
        self._backend = None
        self._collection = None
        self._fallback_docs: List[Dict[str, Any]] = []  # {id, text, metadata}
        self._init_backend()

    # ------------------------------------------------------------------ init
    def _init_backend(self) -> None:
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = client.get_or_create_collection("cipla_knowledge")
            self._backend = "chromadb"
        except Exception:
            self._backend = "tfidf_fallback"
            self._load_fallback()

    def _fallback_path(self) -> Path:
        return self.persist_dir / "fallback_docs.json"

    def _load_fallback(self) -> None:
        import json

        p = self._fallback_path()
        if p.exists():
            self._fallback_docs = json.loads(p.read_text(encoding="utf-8"))

    def _save_fallback(self) -> None:
        import json

        self._fallback_path().write_text(json.dumps(self._fallback_docs, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ write
    def add_documents(self, ids: List[str], texts: List[str], metadatas: List[Dict[str, Any]]) -> None:
        if not texts:
            return

        if self._backend == "chromadb":
            embeddings = self.embed_fn(texts) if self.embed_fn else None
            kwargs = {"ids": ids, "documents": texts, "metadatas": metadatas}
            if embeddings:
                kwargs["embeddings"] = embeddings
            self._collection.add(**kwargs)
        else:
            for i, t, m in zip(ids, texts, metadatas):
                self._fallback_docs.append({"id": i, "text": t, "metadata": m})
            self._save_fallback()

    # ------------------------------------------------------------------- read
    def query(self, query_text: str, n_results: int = 5,
              where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        if self._backend == "chromadb":
            query_kwargs = {"query_texts": [query_text], "n_results": n_results}
            if self.embed_fn:
                query_kwargs = {"query_embeddings": self.embed_fn([query_text]), "n_results": n_results}
            if where:
                query_kwargs["where"] = where
            result = self._collection.query(**query_kwargs)
            docs = result.get("documents", [[]])[0]
            metas = result.get("metadatas", [[]])[0]
            ids = result.get("ids", [[]])[0]
            return [{"id": i, "text": d, "metadata": m} for i, d, m in zip(ids, docs, metas)]

        # --- TF-IDF fallback ---
        return self._tfidf_search(query_text, n_results, where)

    def _tfidf_search(self, query_text: str, n_results: int, where: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
        except Exception:
            # last-resort: naive substring match
            candidates = self._filtered_docs(where)
            hits = [d for d in candidates if query_text.lower() in d["text"].lower()]
            return hits[:n_results]

        candidates = self._filtered_docs(where)
        if not candidates:
            return []
        texts = [d["text"] for d in candidates]
        vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        matrix = vectorizer.fit_transform(texts + [query_text])
        sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        ranked = sorted(zip(candidates, sims), key=lambda x: x[1], reverse=True)
        return [c for c, s in ranked[:n_results]]

    def _filtered_docs(self, where: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not where:
            return self._fallback_docs
        out = []
        for d in self._fallback_docs:
            if all(d.get("metadata", {}).get(k) == v for k, v in where.items()):
                out.append(d)
        return out

    def count(self) -> int:
        if self._backend == "chromadb":
            return self._collection.count()
        return len(self._fallback_docs)

    @property
    def backend(self) -> str:
        return self._backend
