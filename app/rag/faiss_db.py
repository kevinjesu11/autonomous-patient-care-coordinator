"""FAISS-backed retrieval over the medical knowledge corpus.

Two design decisions worth explaining in a review:

1. Embeddings are precomputed by `scripts/build_embeddings.py` and committed
   as `embeddings.json`. Building the index at import time then costs zero API
   calls and a few milliseconds, which is what makes this viable inside a
   serverless function with a cold start on every request.

2. The index is a process-level singleton. The original version constructed a
   fresh `MedicalKnowledgeBase` inside two different agents, which re-embedded
   the entire corpus twice on every single pipeline run.

The cache is keyed by a hash of the corpus and the embedding model, so editing
knowledge_base.py without rebuilding fails loudly instead of silently
retrieving against stale vectors.
"""

import hashlib
import json
import os
from typing import List, Optional

import numpy as np

from app.config import EMBEDDING_CACHE_PATH, EMBEDDING_MODEL, RETRIEVAL_TOP_K
from app.rag.knowledge_base import MEDICAL_KNOWLEDGE

try:
    import faiss

    FAISS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only where the wheel fails
    FAISS_AVAILABLE = False


class NumpyFlatIP:
    """A drop-in stand-in for faiss.IndexFlatIP.

    faiss-cpu ships a large native wheel that does not build in every
    serverless environment. At this corpus size an exact brute-force dot
    product over a dozen normalised vectors is microseconds and gives
    identical results, so the deployment does not need to depend on the wheel
    landing. FAISS is used when present; this is the parachute.
    """

    def __init__(self, dimension: int):
        self.dimension = dimension
        self._vectors = np.zeros((0, dimension), dtype="float32")

    @property
    def ntotal(self) -> int:
        return self._vectors.shape[0]

    def add(self, vectors: np.ndarray) -> None:
        self._vectors = np.vstack([self._vectors, vectors]).astype("float32")

    def search(self, queries: np.ndarray, k: int):
        # Vectors are already L2-normalised, so this dot product is cosine
        # similarity — the same quantity IndexFlatIP returns.
        similarities = queries @ self._vectors.T

        k = min(k, self.ntotal)

        # argsort ascending, take the last k, reverse -> descending order.
        indices = np.argsort(similarities, axis=1)[:, -k:][:, ::-1]
        scores = np.take_along_axis(similarities, indices, axis=1)

        return scores.astype("float32"), indices.astype("int64")


def build_index(dimension: int):
    return faiss.IndexFlatIP(dimension) if FAISS_AVAILABLE else NumpyFlatIP(dimension)


def normalize(matrix: np.ndarray) -> None:
    """L2-normalise in place, matching faiss.normalize_L2 semantics."""

    if FAISS_AVAILABLE:
        faiss.normalize_L2(matrix)
        return

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    np.divide(matrix, np.where(norms == 0, 1.0, norms), out=matrix)


def corpus_fingerprint() -> str:
    """Identifies the exact corpus + model the cached vectors belong to."""

    payload = json.dumps(
        {
            "model": EMBEDDING_MODEL,
            "documents": [
                {"id": d["id"], "text": d["text"]} for d in MEDICAL_KNOWLEDGE
            ],
        },
        sort_keys=True,
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class MedicalKnowledgeBase:
    """Vector search over the curated triage corpus.

    Vectors are L2-normalised and searched with inner product, which is
    equivalent to cosine similarity — the right metric for OpenAI embeddings,
    where direction carries the meaning and magnitude does not.
    """

    def __init__(self, allow_live_embedding: bool = True):
        self.documents: List[str] = [d["text"].strip() for d in MEDICAL_KNOWLEDGE]
        self.ids: List[str] = [d["id"] for d in MEDICAL_KNOWLEDGE]
        self.specialties: List[str] = [
            d.get("specialty", "General Practice") for d in MEDICAL_KNOWLEDGE
        ]

        self.allow_live_embedding = allow_live_embedding
        self._client = None

        matrix = self._load_cached_embeddings()

        if matrix is None:
            if not allow_live_embedding:
                raise RuntimeError(
                    "No valid embedding cache found. Run:  "
                    "python -m scripts.build_embeddings"
                )

            matrix = self._embed_corpus()

        normalize(matrix)

        self.index = build_index(matrix.shape[1])
        self.index.add(matrix)

    # --- embedding ----------------------------------------------------------

    @property
    def client(self):
        if self._client is None:
            from app.agents.base_agent import get_client

            self._client = get_client()

        return self._client

    def _embed(self, texts: List[str]) -> np.ndarray:
        """One batched request instead of one request per document."""

        response = self.client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )

        vectors = [item.embedding for item in response.data]

        return np.array(vectors, dtype="float32")

    def _embed_corpus(self) -> np.ndarray:
        return self._embed(self.documents)

    # --- cache --------------------------------------------------------------

    def _load_cached_embeddings(self) -> Optional[np.ndarray]:
        if not os.path.exists(EMBEDDING_CACHE_PATH):
            return None

        try:
            with open(EMBEDDING_CACHE_PATH, "r", encoding="utf-8") as fh:
                cache = json.load(fh)
        except (json.JSONDecodeError, OSError):
            return None

        if cache.get("fingerprint") != corpus_fingerprint():
            # Corpus or model changed since the cache was written.
            return None

        return np.array(cache["embeddings"], dtype="float32")

    def write_cache(self) -> str:
        """Persist the current corpus embeddings to disk."""

        matrix = self._embed_corpus()

        os.makedirs(os.path.dirname(EMBEDDING_CACHE_PATH), exist_ok=True)

        with open(EMBEDDING_CACHE_PATH, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "fingerprint": corpus_fingerprint(),
                    "model": EMBEDDING_MODEL,
                    "ids": self.ids,
                    "embeddings": matrix.tolist(),
                },
                fh,
            )

        return EMBEDDING_CACHE_PATH

    # --- retrieval ----------------------------------------------------------

    def retrieve(self, query: str, n_results: int = RETRIEVAL_TOP_K) -> str:
        """Return the top-k documents as one prompt-ready block."""

        hits = self.retrieve_with_scores(query, n_results=n_results)

        return "\n\n".join(
            f"[{doc_id} | {specialty} | similarity {score:.3f}]\n{text}"
            for doc_id, specialty, text, score in hits
        )

    def retrieve_with_scores(self, query: str, n_results: int = RETRIEVAL_TOP_K):
        """Same retrieval, but structured — used by the API to show the UI
        which documents grounded each answer."""

        n_results = max(1, min(n_results, len(self.documents)))

        query_vector = self._embed([query])
        normalize(query_vector)

        scores, indices = self.index.search(query_vector, n_results)

        return [
            (
                self.ids[idx],
                self.specialties[idx],
                self.documents[idx],
                float(score),
            )
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0
        ]


_knowledge_base: Optional[MedicalKnowledgeBase] = None


def get_knowledge_base() -> MedicalKnowledgeBase:
    """Process-level singleton, so the index is built at most once."""

    global _knowledge_base

    if _knowledge_base is None:
        _knowledge_base = MedicalKnowledgeBase()

    return _knowledge_base
