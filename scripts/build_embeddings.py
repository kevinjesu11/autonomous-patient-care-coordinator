"""Precompute and commit the corpus embeddings.

Run this once, and again any time you edit app/rag/knowledge_base.py:

    python -m scripts.build_embeddings

The resulting app/rag/embeddings.json is committed to the repo. That is what
lets the deployed serverless function build its FAISS index on a cold start
with zero API calls and no writable disk.
"""

from app.rag.faiss_db import MedicalKnowledgeBase, corpus_fingerprint
from app.rag.knowledge_base import MEDICAL_KNOWLEDGE


def main() -> int:
    print(f"Embedding {len(MEDICAL_KNOWLEDGE)} document(s)...")

    kb = MedicalKnowledgeBase()
    path = kb.write_cache()

    print(f"Wrote {path}")
    print(f"Fingerprint: {corpus_fingerprint()[:16]}...")

    # Prove the cache is usable without any network access.
    verify = MedicalKnowledgeBase(allow_live_embedding=False)
    print(f"Verified: index built from cache with {verify.index.ntotal} vectors.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
