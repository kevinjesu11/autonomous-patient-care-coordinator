"""The evaluator is the quality gate, so its scoring policy must not depend on
the model getting arithmetic or thresholds right.

The regression these tests exist for: an earlier version capped any criterion
carrying a weakness at 15, which — because the judge always finds something —
put the maximum achievable total at 75, below the pass mark of 80. The gate was
mathematically unpassable. `test_a_plan_with_only_minor_weaknesses_can_pass` is
the test that would have caught it.
"""

import pytest

from app.agents.care_evaluation_agent import RUBRIC, SEVERITY_CAPS, CareEvaluationAgent
from app.schemas import EvaluationResult, RubricScore, Weakness

CRITERIA = [name for name, _ in RUBRIC]


@pytest.fixture
def agent():
    """An evaluator with no LLM client behind it — only the scoring policy."""

    a = CareEvaluationAgent.__new__(CareEvaluationAgent)
    a.pass_score = 80
    return a


def rubric(*scores):
    return [
        RubricScore(criterion=c, score=s, comment="c")
        for c, s in zip(CRITERIA, scores)
    ]


def weakness(criterion, severity="major"):
    return Weakness(criterion=criterion, issue="something is wrong", severity=severity)


# --- arithmetic and threshold ----------------------------------------------


def test_total_is_recomputed_from_the_rubric(agent):
    """The model claimed 95; the rubric sums to 60. The rubric wins."""

    result = agent._apply_scoring_policy(
        EvaluationResult(rubric=rubric(12, 12, 12, 12, 12), score=95, passed=True)
    )

    assert result.score == 60
    assert result.passed is False


def test_threshold_is_applied_in_python_not_by_the_model(agent):
    """The model said passed=False at 90. The threshold decides, not the model."""

    result = agent._apply_scoring_policy(
        EvaluationResult(rubric=rubric(18, 18, 18, 18, 18), score=0, passed=False)
    )

    assert result.score == 90
    assert result.passed is True


def test_boundary_score_passes(agent):
    result = agent._apply_scoring_policy(
        EvaluationResult(rubric=rubric(16, 16, 16, 16, 16), score=0, passed=False)
    )

    assert result.score == 80
    assert result.passed is True


def test_one_below_boundary_fails(agent):
    result = agent._apply_scoring_policy(
        EvaluationResult(rubric=rubric(16, 16, 16, 16, 15), score=0, passed=True)
    )

    assert result.score == 79
    assert result.passed is False


def test_empty_rubric_falls_back_to_the_reported_score(agent):
    result = agent._apply_scoring_policy(
        EvaluationResult(rubric=[], score=85, passed=False)
    )

    assert result.score == 85
    assert result.passed is True


# --- severity caps ----------------------------------------------------------


def test_a_major_weakness_caps_its_criterion(agent):
    result = agent._apply_scoring_policy(
        EvaluationResult(
            rubric=rubric(20, 20, 20, 20, 20),
            weaknesses=[weakness("Clinical safety", "major")],
            score=100,
            passed=True,
        )
    )

    safety = next(r for r in result.rubric if r.criterion == "Clinical safety")

    assert safety.score == SEVERITY_CAPS["major"]
    assert result.score == 80 + SEVERITY_CAPS["major"]


def test_a_minor_weakness_caps_its_criterion_more_gently(agent):
    result = agent._apply_scoring_policy(
        EvaluationResult(
            rubric=rubric(20, 20, 20, 20, 20),
            weaknesses=[weakness("Grounding", "minor")],
            score=100,
            passed=True,
        )
    )

    grounding = next(r for r in result.rubric if r.criterion == "Grounding")

    assert grounding.score == SEVERITY_CAPS["minor"]


def test_a_cap_never_raises_a_score(agent):
    """Caps are ceilings. A criterion the model scored 8 stays at 8."""

    result = agent._apply_scoring_policy(
        EvaluationResult(
            rubric=rubric(8, 20, 20, 20, 20),
            weaknesses=[weakness("Clinical safety", "minor")],
            score=0,
            passed=False,
        )
    )

    assert result.rubric[0].score == 8


def test_the_worst_severity_wins_when_a_criterion_has_several(agent):
    result = agent._apply_scoring_policy(
        EvaluationResult(
            rubric=rubric(20, 20, 20, 20, 20),
            weaknesses=[
                weakness("Actionability", "minor"),
                weakness("Actionability", "major"),
            ],
            score=100,
            passed=True,
        )
    )

    actionability = next(r for r in result.rubric if r.criterion == "Actionability")

    assert actionability.score == SEVERITY_CAPS["major"]


def test_weaknesses_only_cap_the_criterion_they_name(agent):
    result = agent._apply_scoring_policy(
        EvaluationResult(
            rubric=rubric(20, 20, 20, 20, 20),
            weaknesses=[weakness("Completeness", "major")],
            score=100,
            passed=True,
        )
    )

    untouched = [r.score for r in result.rubric if r.criterion != "Completeness"]

    assert untouched == [20, 20, 20, 20]


# --- calibration ------------------------------------------------------------


def test_a_plan_with_only_minor_weaknesses_can_pass(agent):
    """The gate must be reachable. Every criterion carrying a minor flaw still
    clears 80 — otherwise the refinement loop can never terminate in success."""

    result = agent._apply_scoring_policy(
        EvaluationResult(
            rubric=rubric(20, 20, 20, 20, 20),
            weaknesses=[weakness(c, "minor") for c in CRITERIA],
            score=100,
            passed=True,
        )
    )

    assert result.score == SEVERITY_CAPS["minor"] * 5
    assert result.passed is True, "a plan with only minor flaws must be passable"


def test_a_plan_riddled_with_major_weaknesses_cannot_pass(agent):
    result = agent._apply_scoring_policy(
        EvaluationResult(
            rubric=rubric(20, 20, 20, 20, 20),
            weaknesses=[weakness(c, "major") for c in CRITERIA],
            score=100,
            passed=True,
        )
    )

    assert result.passed is False


def test_the_maximum_reachable_score_clears_the_pass_mark():
    """Guards the calibration invariant directly: five minor flaws, the most
    common realistic outcome, must still be able to pass."""

    assert SEVERITY_CAPS["minor"] * 5 >= 80
    assert SEVERITY_CAPS["major"] * 5 < 80


# --- prompt construction ----------------------------------------------------


def test_no_revision_block_on_the_first_attempt(agent, full_state):
    full_state.iteration = 0
    full_state.feedback = None

    assert agent._revision_block(full_state) == ""


def test_revision_block_shows_prior_feedback_but_never_prior_scores(agent, full_state):
    """Showing the previous feedback is what makes the loop converge; hiding
    the previous score is what stops the judge anchoring on it."""

    full_state.iteration = 1
    full_state.feedback = "Add an escalation threshold for oxygen saturation."

    block = agent._revision_block(full_state)

    assert "escalation threshold" in block
    assert "/100" not in block
    assert "score" not in block.lower()


def test_weakness_summary_counts_by_severity(agent):
    result = EvaluationResult(
        weaknesses=[
            weakness("Grounding", "major"),
            weakness("Grounding", "minor"),
            weakness("Completeness", "minor"),
        ],
        rubric=[],
        score=0,
        passed=False,
    )

    assert agent._weakness_summary(result) == "1 major, 2 minor"


def test_rubric_criteria_match_the_schema_literal():
    """The prompt, the policy and the schema must agree on the five names."""

    from app.schemas import Criterion

    assert set(CRITERIA) == set(Criterion.__args__)
