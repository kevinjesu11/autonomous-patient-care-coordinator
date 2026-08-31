"""The refinement loop is the core claim of the architecture, so it is tested
with scripted agents rather than a live model. Every branch — pass first try,
pass after feedback, never pass — is pinned."""

import pytest

from app.orchestrator.patient_care_orchestrator import PatientCareOrchestrator
from app.schemas import AgentState, EvaluationResult, RubricScore


class ScriptedCarePlanAgent:
    """Records the feedback it was given on each call."""

    name = "CarePlanAgent"

    def __init__(self, care_plan):
        self.care_plan = care_plan
        self.feedback_seen = []

    def run(self, state):
        self.feedback_seen.append(state.feedback)
        state.care_plan = self.care_plan.model_copy(deep=True)
        state.log(self.name, "drafted")
        return state


class ScriptedEvaluationAgent:
    """Returns a predetermined sequence of scores."""

    name = "CareEvaluationAgent"

    def __init__(self, scores, pass_score=80):
        self.scores = list(scores)
        self.pass_score = pass_score
        self.calls = 0

    def run(self, state):
        score = self.scores[min(self.calls, len(self.scores) - 1)]
        self.calls += 1

        result = EvaluationResult(
            rubric=[RubricScore(criterion="Clinical safety", score=10, comment="c")],
            score=score,
            passed=score >= self.pass_score,
            feedback="" if score >= self.pass_score else f"Fix the plan (was {score}).",
        )

        state.evaluation_result = result
        state.feedback = None if result.passed else result.feedback
        state.log(self.name, f"score {score}")
        return state


@pytest.fixture
def orchestrator(monkeypatch, care_plan):
    """Build an orchestrator without constructing any real LLM agents."""

    # Construction is cheap because agents are built lazily; injecting stubs
    # means no real agent is ever created.
    orch = PatientCareOrchestrator(max_iterations=3)
    orch.care_plan_agent = ScriptedCarePlanAgent(care_plan)
    orch.evaluation_agent = ScriptedEvaluationAgent([100])
    return orch


def test_passes_on_first_iteration(orchestrator, full_state):
    orchestrator.evaluation_agent = ScriptedEvaluationAgent([92])

    state = orchestrator.refine_care_plan(full_state)

    assert state.evaluation_result.passed is True
    assert state.iteration == 1
    assert orchestrator.care_plan_agent.feedback_seen == [None]


def test_failed_plan_is_redrafted_with_the_evaluator_feedback(orchestrator, full_state):
    orchestrator.evaluation_agent = ScriptedEvaluationAgent([55, 88])

    state = orchestrator.refine_care_plan(full_state)

    assert state.iteration == 2
    assert state.evaluation_result.passed is True

    # First draft had no feedback; the second was given the critique.
    seen = orchestrator.care_plan_agent.feedback_seen
    assert seen[0] is None
    assert "was 55" in seen[1]


def test_loop_is_bounded_by_max_iterations(orchestrator, full_state):
    orchestrator.evaluation_agent = ScriptedEvaluationAgent([40])

    state = orchestrator.refine_care_plan(full_state)

    assert orchestrator.evaluation_agent.calls == 3
    assert state.iteration == 3
    assert state.evaluation_result.passed is False


def test_exhausted_budget_forces_physician_review(orchestrator, full_state):
    """A plan that never passed must not be handed over as if it had."""

    orchestrator.evaluation_agent = ScriptedEvaluationAgent([40])
    full_state.care_plan.physician_referral_required = False

    state = orchestrator.refine_care_plan(full_state)

    assert state.care_plan.physician_referral_required is True
    assert any("budget" in t.summary for t in state.trace)


def test_run_step_rejects_an_unknown_step(orchestrator, full_state):
    with pytest.raises(ValueError, match="Unknown step"):
        orchestrator.run_step("nonsense", full_state)


def test_run_step_evaluation_marks_done_on_pass(orchestrator, full_state):
    orchestrator.evaluation_agent = ScriptedEvaluationAgent([90])

    state = orchestrator.run_step("evaluation", full_state)

    assert state.completed is True
    assert state.iteration == 1


def test_run_step_evaluation_stays_open_while_budget_remains(orchestrator, full_state):
    orchestrator.evaluation_agent = ScriptedEvaluationAgent([50])

    state = orchestrator.run_step("evaluation", full_state)

    assert state.completed is False
    assert state.feedback is not None


def test_run_step_evaluation_closes_when_budget_runs_out(orchestrator, full_state):
    orchestrator.evaluation_agent = ScriptedEvaluationAgent([50])
    full_state.iteration = 2  # third and final attempt

    state = orchestrator.run_step("evaluation", full_state)

    assert state.iteration == 3
    assert state.completed is True
    assert state.care_plan.physician_referral_required is True


def test_constructing_the_orchestrator_builds_no_agents():
    """Cheap construction is what keeps a serverless cold start on /health
    from building the FAISS index."""

    assert PatientCareOrchestrator()._agents == {}


def test_step_names_match_the_architecture():
    orch = PatientCareOrchestrator()

    assert orch.step_names == [
        "intake",
        "diagnosis",
        "routing",
        "care_plan",
        "evaluation",
    ]


def test_agents_reject_missing_upstream_state(care_plan):
    """Each agent declares its precondition, so a broken pipeline fails at the
    boundary instead of sending an empty prompt to the model."""

    from app.agents.care_evaluation_agent import CareEvaluationAgent
    from app.agents.speciality_routing_agent import SpecialtyRoutingAgent

    empty = AgentState(patient_id="P001", raw_input="some presentation text")

    router = SpecialtyRoutingAgent.__new__(SpecialtyRoutingAgent)
    with pytest.raises(ValueError, match="requires intake"):
        router.run(empty)

    evaluator = CareEvaluationAgent.__new__(CareEvaluationAgent)
    with pytest.raises(ValueError, match="requires a care plan"):
        evaluator.run(empty)
