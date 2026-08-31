"""FastAPI service — runs locally with uvicorn and on Vercel as a Python
serverless function.

The design constraint that shapes this file: a serverless function has a
wall-clock limit, and a full five-agent run with up to three refinement
iterations can exceed it. So the API exposes the pipeline two ways:

  POST /api/step        one agent per request, state round-tripped in the body
  POST /api/coordinate  the whole pipeline in one request

The web UI drives /api/step, which keeps every invocation to a single LLM call
and lets the browser render the trace as it happens. /api/coordinate exists for
API consumers and is the honest choice when you control the timeout.

Routes are registered both at /api/* and at /*, so the app behaves identically
whether Vercel forwards the original path or a rewritten one.
"""

import os
import sys

# Vercel executes this file directly, so the repo root is not on sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Optional  # noqa: E402

from fastapi import APIRouter, FastAPI, Header, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from app.config import (  # noqa: E402
    CHAT_MODEL,
    EVALUATION_PASS_SCORE,
    MAX_ITERATIONS,
    SPECIALTIES,
    URGENCY_TIERS,
)
from app.orchestrator.patient_care_orchestrator import get_orchestrator  # noqa: E402
from app.schemas import AgentState  # noqa: E402

MAX_INPUT_CHARS = 4000

# Optional shared secret for the public deployment. Unset means open access,
# which is fine locally; set it in the Vercel dashboard if you would rather
# only people with the link plus the code can spend your API credit.
DEMO_ACCESS_CODE = os.getenv("DEMO_ACCESS_CODE")


app = FastAPI(
    title="Autonomous Patient Care Coordinator",
    description=(
        "Multi-agent clinical triage coordination with a retrieval-grounded "
        "diagnosis stage and an evaluator-gated care plan refinement loop. "
        "Clinical decision support only — not a diagnostic device."
    ),
    version="1.0.0",
    # Under vercel.json only /api/* is routed to this function, so the
    # interactive docs have to live there too or they are unreachable in
    # production.
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter()


# --- request / response models ---------------------------------------------


class CoordinateRequest(BaseModel):
    patient_id: str = Field(default="P001", max_length=64)
    raw_input: str = Field(min_length=10, max_length=MAX_INPUT_CHARS)


class StepRequest(BaseModel):
    step: str
    state: AgentState


class StepResponse(BaseModel):
    step: str
    state: AgentState
    next_step: Optional[str] = None
    done: bool = False


def _authorise(code: Optional[str]) -> None:
    if DEMO_ACCESS_CODE and code != DEMO_ACCESS_CODE:
        raise HTTPException(status_code=401, detail="Invalid or missing demo code.")


# --- routes -----------------------------------------------------------------


@router.get("/health")
def health():
    """Cheap liveness check that never calls the model."""

    return {
        "status": "ok",
        "model": CHAT_MODEL,
        "pass_score": EVALUATION_PASS_SCORE,
        "max_iterations": MAX_ITERATIONS,
        "api_key_configured": bool(os.getenv("OPENAI_API_KEY")),
        "access_code_required": bool(DEMO_ACCESS_CODE),
    }


@router.get("/config")
def config():
    return {
        "specialties": SPECIALTIES,
        "urgency_tiers": URGENCY_TIERS,
        "pass_score": EVALUATION_PASS_SCORE,
        "max_iterations": MAX_ITERATIONS,
        "model": CHAT_MODEL,
        "steps": get_orchestrator().step_names,
    }


@router.post("/start", response_model=StepResponse)
def start(request: CoordinateRequest, x_demo_code: Optional[str] = Header(default=None)):
    """Create a fresh state. Runs no agent, so it is free and instant."""

    _authorise(x_demo_code)

    state = AgentState(
        patient_id=request.patient_id,
        raw_input=request.raw_input.strip(),
    )

    return StepResponse(step="start", state=state, next_step="intake", done=False)


@router.post("/step", response_model=StepResponse)
def step(request: StepRequest, x_demo_code: Optional[str] = Header(default=None)):
    """Run exactly one agent and hand the updated state back to the client."""

    _authorise(x_demo_code)

    orchestrator = get_orchestrator()

    if request.step not in orchestrator.step_names:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown step {request.step!r}. "
                f"Expected one of {orchestrator.step_names}."
            ),
        )

    try:
        state = orchestrator.run_step(request.step, request.state)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    return StepResponse(
        step=request.step,
        state=state,
        next_step=_next_step(request.step, state),
        done=state.completed,
    )


@router.post("/coordinate")
def coordinate(
    request: CoordinateRequest,
    x_demo_code: Optional[str] = Header(default=None),
):
    """Run the whole pipeline in one request.

    Convenient for API consumers; can exceed a serverless timeout on a slow
    multi-iteration run, which is exactly why the UI uses /step instead.
    """

    _authorise(x_demo_code)

    try:
        state = get_orchestrator().run(
            patient_id=request.patient_id,
            raw_input=request.raw_input.strip(),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    return state


@router.get("/knowledge")
def knowledge(q: str, k: int = 3):
    """Expose retrieval on its own, so the RAG layer can be demonstrated
    independently of the agents."""

    from app.rag.faiss_db import get_knowledge_base

    hits = get_knowledge_base().retrieve_with_scores(q, n_results=max(1, min(k, 10)))

    return {
        "query": q,
        "results": [
            {"id": i, "specialty": s, "text": t.strip(), "similarity": round(sc, 4)}
            for i, s, t, sc in hits
        ],
    }


# --- control flow -----------------------------------------------------------


def _next_step(current: str, state: AgentState) -> Optional[str]:
    """Decide what the client should call next.

    The loop lives here rather than in the browser, so the client stays a dumb
    renderer and the control flow stays server-side and testable.
    """

    linear = {
        "intake": "diagnosis",
        "diagnosis": "routing",
        "routing": "care_plan",
        "care_plan": "evaluation",
    }

    if current in linear:
        return linear[current]

    if current == "evaluation":
        # Not done means the plan failed the gate with budget remaining.
        return None if state.completed else "care_plan"

    return None


app.include_router(router, prefix="/api")
app.include_router(router)


# Serve the UI when running locally under uvicorn. On Vercel the static files
# are served by the CDN via the routes in vercel.json and this never binds.
_PUBLIC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "public"
)

if os.path.isdir(_PUBLIC):
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=_PUBLIC, html=True), name="static")
