"""The typed state is a runtime guarantee, not documentation. These tests
pin that down — they are the regression net for the original bug where a
duplicated field let agents write raw strings into typed slots."""

import pytest
from pydantic import ValidationError

from app.schemas import AgentState, EvaluationResult, RoutingDecision


def test_routing_rejects_unknown_specialty():
    with pytest.raises(ValidationError):
        RoutingDecision(
            assigned_specialty="Dermatology",  # not one of the five
            urgency_tier="ROUTINE",
            rationale="x",
        )


def test_routing_rejects_unknown_urgency_tier():
    with pytest.raises(ValidationError):
        RoutingDecision(
            assigned_specialty="Cardiology",
            urgency_tier="SOON",
            rationale="x",
        )


def test_state_rejects_wrong_type_on_assignment():
    """validate_assignment=True is what makes the schema real."""

    state = AgentState(patient_id="P001", raw_input="test input here")

    with pytest.raises(ValidationError):
        state.care_plan = "a free-text care plan"

    with pytest.raises(ValidationError):
        state.intake_summary = "a free-text summary"


def test_state_has_exactly_one_care_plan_field():
    """Guards against the duplicate-field definition that silently shadowed
    the typed CarePlan with a plain string."""

    assert AgentState.model_fields["care_plan"].annotation is not str


def test_evaluation_score_is_bounded():
    with pytest.raises(ValidationError):
        EvaluationResult(score=140, passed=True, feedback="")

    with pytest.raises(ValidationError):
        EvaluationResult(score=-1, passed=False, feedback="")


def test_log_appends_validated_trace_entry(full_state):
    before = len(full_state.trace)

    full_state.log("TestAgent", "did a thing", payload=full_state.routing_decision)

    assert len(full_state.trace) == before + 1
    assert full_state.trace[-1].agent == "TestAgent"
    assert full_state.trace[-1].payload["urgency_tier"] == "EMERGENT"


def test_report_renders_and_carries_the_disclaimer(full_state):
    report = full_state.as_report()

    assert "PATIENT CARE COORDINATION REPORT" in report
    assert "Emergency Medicine" in report
    assert "Not a diagnosis" in report
