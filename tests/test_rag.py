"""Retrieval tests. The embedding call is stubbed with deterministic vectors,
so these verify the index and cache logic without touching the network."""

import json

import numpy as np
import pytest

from app.rag import faiss_db
from app.rag.knowledge_base import MEDICAL_KNOWLEDGE


class FakeEmbeddings:
    """Deterministic vectors: each document gets a distinct one-hot direction,
    so we know exactly which document any query should retrieve."""

    dim = 16

    def __init__(self, dim=16):
        self.dim = dim
        self.calls = 0

    def __call__(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype="float32")

        for row, text in enumerate(texts):
            # Hash on a stable feature so the same text always maps the same way.
            out[row][hash_slot(text, self.dim)] = 1.0

        return out


def hash_slot(text: str, dim: int) -> int:
    return sum(ord(c) for c in text.strip()[:40]) % dim


@pytest.fixture
def stubbed_kb(monkeypatch):
    fake = FakeEmbeddings()

    monkeypatch.setattr(
        faiss_db.MedicalKnowledgeBase, "_embed", lambda self, texts: fake(texts)
    )
    # Force a live build rather than loading whatever cache is on disk.
    monkeypatch.setattr(
        faiss_db.MedicalKnowledgeBase, "_load_cached_embeddings", lambda self: None
    )

    kb = faiss_db.MedicalKnowledgeBase()
    kb.fake = fake
    return kb


def test_index_contains_every_document(stubbed_kb):
    assert stubbed_kb.index.ntotal == len(MEDICAL_KNOWLEDGE)


def test_corpus_is_embedded_in_a_single_batched_call(stubbed_kb):
    """The original implementation issued one API request per document."""

    assert stubbed_kb.fake.calls == 1


def test_retrieval_returns_the_requested_number_of_documents(stubbed_kb):
    hits = stubbed_kb.retrieve_with_scores("chest pain", n_results=3)

    assert len(hits) == 3


def test_retrieval_is_clamped_to_the_corpus_size(stubbed_kb):
    hits = stubbed_kb.retrieve_with_scores("chest pain", n_results=999)

    assert len(hits) == len(MEDICAL_KNOWLEDGE)


def test_scores_are_cosine_similarities_in_range(stubbed_kb):
    hits = stubbed_kb.retrieve_with_scores("chest pain", n_results=3)

    for _, _, _, score in hits:
        assert -1.001 <= score <= 1.001


def test_results_are_ordered_by_descending_similarity(stubbed_kb):
    hits = stubbed_kb.retrieve_with_scores("sudden facial droop", n_results=4)
    scores = [s for _, _, _, s in hits]

    assert scores == sorted(scores, reverse=True)


def test_retrieve_formats_a_prompt_ready_block(stubbed_kb):
    block = stubbed_kb.retrieve("chest pain", n_results=2)

    assert "similarity" in block
    assert block.count("[") >= 2


def test_fingerprint_changes_when_the_corpus_changes(monkeypatch):
    original = faiss_db.corpus_fingerprint()

    monkeypatch.setattr(
        faiss_db,
        "MEDICAL_KNOWLEDGE",
        MEDICAL_KNOWLEDGE + [{"id": "new", "text": "a new document"}],
    )

    assert faiss_db.corpus_fingerprint() != original


def test_stale_cache_is_rejected(monkeypatch, tmp_path):
    """A cache written for a different corpus must not be trusted."""

    cache = tmp_path / "embeddings.json"
    cache.write_text(
        json.dumps({"fingerprint": "stale", "embeddings": [[0.0] * 4]}),
        encoding="utf-8",
    )

    monkeypatch.setattr(faiss_db, "EMBEDDING_CACHE_PATH", str(cache))

    kb = faiss_db.MedicalKnowledgeBase.__new__(faiss_db.MedicalKnowledgeBase)

    assert kb._load_cached_embeddings() is None


def test_missing_cache_with_live_embedding_disabled_raises(monkeypatch):
    monkeypatch.setattr(faiss_db, "EMBEDDING_CACHE_PATH", "/nonexistent/path.json")

    with pytest.raises(RuntimeError, match="build_embeddings"):
        faiss_db.MedicalKnowledgeBase(allow_live_embedding=False)


def test_knowledge_base_is_a_singleton(monkeypatch, stubbed_kb):
    monkeypatch.setattr(faiss_db, "_knowledge_base", None)
    monkeypatch.setattr(
        faiss_db.MedicalKnowledgeBase, "_embed", lambda self, texts: FakeEmbeddings()(texts)
    )
    monkeypatch.setattr(
        faiss_db.MedicalKnowledgeBase, "_load_cached_embeddings", lambda self: None
    )

    assert faiss_db.get_knowledge_base() is faiss_db.get_knowledge_base()


def test_numpy_fallback_matches_faiss_exactly():
    """The deployment must behave identically whether or not the faiss wheel
    installed, so the fallback is checked against the real thing."""

    if not faiss_db.FAISS_AVAILABLE:
        pytest.skip("faiss is not installed, nothing to compare against")

    import faiss

    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(12, 32)).astype("float32")
    queries = rng.normal(size=(3, 32)).astype("float32")

    # Both indexes get identically normalised inputs.
    a, b = vectors.copy(), vectors.copy()
    faiss.normalize_L2(a)
    faiss_db.normalize(b)
    assert np.allclose(a, b, atol=1e-6)

    qa, qb = queries.copy(), queries.copy()
    faiss.normalize_L2(qa)
    faiss_db.normalize(qb)

    real = faiss.IndexFlatIP(32)
    real.add(a)

    fallback = faiss_db.NumpyFlatIP(32)
    fallback.add(b)

    assert real.ntotal == fallback.ntotal

    real_scores, real_idx = real.search(qa, 5)
    fb_scores, fb_idx = fallback.search(qb, 5)

    assert np.array_equal(real_idx, fb_idx), "ranking differs from faiss"
    assert np.allclose(real_scores, fb_scores, atol=1e-5)


def test_numpy_fallback_clamps_k_to_the_corpus_size():
    index = faiss_db.NumpyFlatIP(4)
    index.add(np.eye(3, 4, dtype="float32"))

    scores, indices = index.search(np.eye(1, 4, dtype="float32"), 99)

    assert indices.shape == (1, 3)
    assert scores.shape == (1, 3)


def test_every_document_declares_an_id_and_specialty():
    for doc in MEDICAL_KNOWLEDGE:
        assert doc["id"]
        assert doc["specialty"]
        assert len(doc["text"].strip()) > 80

    ids = [d["id"] for d in MEDICAL_KNOWLEDGE]
    assert len(ids) == len(set(ids)), "duplicate document ids"
