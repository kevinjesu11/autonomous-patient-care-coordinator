"""Central configuration for the Autonomous Patient Care Coordinator.

Every tunable lives here so the pipeline behaves identically whether it is
driven from the CLI, the FastAPI service, or the test suite.
"""

import os

from dotenv import load_dotenv

load_dotenv()


# --- Models -----------------------------------------------------------------

# gpt-4o-mini keeps the public demo cheap; override with CHAT_MODEL=gpt-4o
# when you want maximum reasoning quality during an interview walkthrough.
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")


# --- Evaluation loop --------------------------------------------------------

# The CareEvaluationAgent scores each care plan out of 100. Anything below the
# threshold is sent back to the CarePlanAgent together with the evaluator's
# feedback, up to MAX_ITERATIONS times.
EVALUATION_PASS_SCORE = int(os.getenv("EVALUATION_PASS_SCORE", "80"))

MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "3"))


# --- Retrieval --------------------------------------------------------------

RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "3"))


# --- Clinical taxonomy ------------------------------------------------------

SPECIALTIES = [
    "Emergency Medicine",
    "Cardiology",
    "Pulmonology",
    "Neurology",
    "General Practice",
]

URGENCY_TIERS = [
    "EMERGENT",
    "URGENT",
    "SEMI_URGENT",
    "ROUTINE",
]


# --- Paths ------------------------------------------------------------------

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# Precomputed embeddings, committed to the repo so serverless cold starts and
# test runs never pay for re-embedding the corpus.
EMBEDDING_CACHE_PATH = os.path.join(APP_DIR, "rag", "embeddings.json")


def get_api_key() -> str:
    key = os.getenv("OPENAI_API_KEY")

    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to .env locally, or to the "
            "project's Environment Variables in the Vercel dashboard."
        )

    return key
