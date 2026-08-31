"""Shared fixtures.

The whole suite runs offline. Every test that would otherwise call OpenAI uses
a stub, so `pytest` is free, deterministic, and safe to put in CI.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set before any app module imports, so config.get_api_key() never raises.
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")

from app.schemas import (  # noqa: E402
    AgentState,
    CarePlan,
    ClinicalConsideration,
    DiagnosisSupport,
    IntakeSummary,
    RoutingDecision,
)


class StubKnowledgeBase:
    """Stands in for the FAISS index. No embeddings, no network."""

    def __init__(self, text: str = "Stub reference passage about chest pain."):
        self.text = text
        self.queries = []

    def retrieve(self, query, n_results=3):
        self.queries.append(query)
        return self.text

    def retrieve_with_scores(self, query, n_results=3):
        self.queries.append(query)
        return [("stub_1", "Cardiology", self.text, 0.9)]


@pytest.fixture
def stub_kb():
    return StubKnowledgeBase()


@pytest.fixture
def intake_summary():
    return IntakeSummary(
        chief_complaint="Central chest pressure",
        symptoms=["chest pressure", "breathlessness", "sweating"],
        duration="2 days",
        relevant_history=["smoker", "family history of MI"],
        red_flags=["chest pain radiating to jaw with diaphoresis"],
    )


@pytest.fixture
def diagnosis_support():
    return DiagnosisSupport(
        considerations=[
            ClinicalConsideration(
                condition="Acute coronary syndrome",
                supporting_evidence="Exertional chest pressure radiating to jaw.",
                confidence="moderate",
            )
        ],
        knowledge_used=True,
    )


@pytest.fixture
def routing_decision():
    return RoutingDecision(
        assigned_specialty="Emergency Medicine",
        urgency_tier="EMERGENT",
        rationale="Red flag present: chest pain with radiation and diaphoresis.",
    )


@pytest.fixture
def care_plan():
    return CarePlan(
        immediate_next_steps=["12-lead ECG within 10 minutes"],
        recommended_assessments=["Serial troponin"],
        monitoring=["Continuous cardiac monitoring"],
        referral="Emergency Medicine",
        follow_up="Per emergency pathway",
        physician_referral_required=True,
        safety_netting=["Call emergency services if pain worsens"],
    )


@pytest.fixture
def full_state(intake_summary, diagnosis_support, routing_decision, care_plan):
    state = AgentState(patient_id="P001", raw_input="chest pain for two days")
    state.intake_summary = intake_summary
    state.diagnosis_support = diagnosis_support
    state.routing_decision = routing_decision
    state.assigned_specialty = routing_decision.assigned_specialty
    state.urgency_tier = routing_decision.urgency_tier
    state.care_plan = care_plan
    return state
