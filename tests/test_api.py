"""API contract tests. The orchestrator is stubbed, so no model is called."""

import pytest
from fastapi.testclient import TestClient

from api.index import _next_step, app
from app.schemas import AgentState, EvaluationResult, RubricScore


@pytest.fixture
def client():
    return TestClient(app)


def test_health_reports_configuration(client):
    body = client.get("/api/health").json()

    assert body["status"] == "ok"
    assert body["pass_score"] == 80
    assert body["max_iterations"] == 3


def test_routes_are_served_with_and_without_the_api_prefix(client):
    """Vercel may forward the original path or a rewritten one; both work."""

    assert client.get("/api/health").status_code == 200
    assert client.get("/health").status_code == 200


def test_config_lists_the_five_specialties_and_four_tiers(client):
    body = client.get("/api/config").json()

    assert len(body["specialties"]) == 5
    assert len(body["urgency_tiers"]) == 4
    assert body["steps"][0] == "intake"
    assert body["steps"][-1] == "evaluation"


def test_start_creates_state_without_running_an_agent(client):
    r = client.post(
        "/api/start",
        json={"patient_id": "P042", "raw_input": "chest pain for two days"},
    )

    body = r.json()

    assert r.status_code == 200
    assert body["next_step"] == "intake"
    assert body["state"]["patient_id"] == "P042"
    assert body["state"]["intake_summary"] is None
    assert body["state"]["trace"] == []


def test_start_rejects_input_that_is_too_short(client):
    r = client.post("/api/start", json={"raw_input": "hi"})

    assert r.status_code == 422


def test_start_rejects_input_that_is_too_long(client):
    r = client.post("/api/start", json={"raw_input": "x" * 5000})

    assert r.status_code == 422


def test_step_rejects_an_unknown_step_name(client):
    state = AgentState(patient_id="P001", raw_input="chest pain for two days")

    r = client.post(
        "/api/step",
        json={"step": "diagnose_everything", "state": state.model_dump()},
    )

    assert r.status_code == 400
    assert "Unknown step" in r.json()["detail"]


def test_step_rejects_a_malformed_state(client):
    r = client.post("/api/step", json={"step": "intake", "state": {"foo": "bar"}})

    assert r.status_code == 422


# --- the control flow the UI depends on -------------------------------------


def base_state(**kw):
    state = AgentState(patient_id="P001", raw_input="chest pain for two days")
    for k, v in kw.items():
        setattr(state, k, v)
    return state


def evaluation(score, passed):
    return EvaluationResult(
        rubric=[RubricScore(criterion="Clinical safety", score=10, comment="c")],
        score=score,
        passed=passed,
        feedback="" if passed else "needs work",
    )


@pytest.mark.parametrize(
    "current,expected",
    [
        ("intake", "diagnosis"),
        ("diagnosis", "routing"),
        ("routing", "care_plan"),
        ("care_plan", "evaluation"),
    ],
)
def test_linear_steps_advance(current, expected):
    assert _next_step(current, base_state()) == expected


def test_failed_evaluation_loops_back_to_the_care_plan():
    state = base_state(evaluation_result=evaluation(50, False), completed=False)

    assert _next_step("evaluation", state) == "care_plan"


def test_passed_evaluation_ends_the_pipeline():
    state = base_state(evaluation_result=evaluation(90, True), completed=True)

    assert _next_step("evaluation", state) is None


def test_exhausted_budget_ends_the_pipeline_even_on_failure():
    """completed=True with a failing score means the budget ran out. The UI
    must stop rather than loop forever."""

    state = base_state(evaluation_result=evaluation(50, False), completed=True)

    assert _next_step("evaluation", state) is None
