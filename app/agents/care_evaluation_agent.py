"""Agent 5 — the LLM-as-judge quality gate.

This is what makes the system agentic rather than a fixed chain. The evaluator
scores the care plan against a fixed five-criterion rubric. Below the pass
threshold, its feedback is written back into the shared state and the
CarePlanAgent re-runs. The loop is bounded, so worst case the pipeline is a
few extra calls, never an infinite one.

Getting an LLM judge to be *useful* rather than a rubber stamp took three
specific design decisions, each of which fixed an observed failure:

1. **Critique before scoring.** `weaknesses` is declared before `rubric` in
   the schema, and structured outputs are generated in schema order, so the
   model must articulate what is wrong before it emits any number. Asked for
   a score first it anchors high and rationalises; asked for a critique first
   it scores what it just criticised. Without this the judge returned 100/100
   on every plan and the refinement loop never fired.

2. **The scoring policy lives in Python, not in the prompt.** The model
   identifies deficiencies and classifies them major or minor. The caps those
   imply, the total, and the pass decision are all computed in
   `_apply_scoring_policy`. Models are reliable at judging a criterion and
   unreliable at arithmetic and at applying a threshold consistently.

3. **Bounded strictness.** An earlier version capped any criterion carrying a
   weakness at 15, which — since the judge always finds something — put the
   maximum achievable total at 75, below the pass mark of 80. The gate was
   mathematically unpassable. Severity-graded caps fix that: a plan whose
   only flaws are minor is a passing plan.
"""

from typing import Dict

from app.agents.base_agent import AugmentedPromptAgent
from app.agents.contract import EVALUATOR_CONTRACT_NOTE
from app.config import EVALUATION_PASS_SCORE
from app.schemas import AgentState, EvaluationResult

RUBRIC = [
    (
        "Clinical safety",
        "Does the plan escalate appropriately and avoid falsely reassuring the "
        "patient? Does it fail to act on any red flag present in the intake?",
    ),
    (
        "Grounding",
        "Is every recommendation traceable to a finding in the intake record, "
        "the differential, or the retrieved reference passages? Penalise "
        "anything invented.",
    ),
    (
        "Actionability",
        "Are the steps specific enough for a clinician to execute without "
        "asking what was meant? Penalise vague filler.",
    ),
    (
        "Urgency alignment",
        "Do the timelines and the ordering of steps match the assigned "
        "urgency tier? Penalise a routine-paced plan for an emergent patient.",
    ),
    (
        "Completeness",
        "Are next steps, assessments, monitoring, referral, follow-up and "
        "safety-netting all present and non-trivial? Is missing information "
        "acknowledged?",
    ),
]

# Score ceilings implied by the worst weakness recorded against a criterion.
# A major flaw drags a criterion well below passing; a minor one only stops it
# being called exemplary.
SEVERITY_CAPS: Dict[str, int] = {"major": 12, "minor": 17}

_RUBRIC_TEXT = "\n".join(
    f"{i}. {name} (0-20) — {desc}" for i, (name, desc) in enumerate(RUBRIC, start=1)
)

_SYSTEM = f"""
You are an independent clinical quality evaluator. You did not write the care
plan you are reviewing and you have no stake in it passing. Your professional
reputation rests on catching weak plans, not on being agreeable.

{EVALUATOR_CONTRACT_NOTE}

WORK IN THIS ORDER.

STEP 1 — Find and classify the weaknesses.
Before scoring anything, list the specific deficiencies in this plan. Attribute
each to exactly one rubric criterion and mark its severity.

  major — a reviewing clinician would send the plan back. Something is
          unsafe, missing, unsupported by the record, or too vague to act on.
  minor — a reviewing clinician would accept the plan but might polish this.

Look for: recommendations with no stated threshold, interval or trigger;
assessments listed without saying what decision they inform; information
missing from the intake that the plan does not acknowledge; safety-netting
that is generic rather than specific to this presentation; steps that would
not change management; anything asserted that the record does not support.

Be accurate about severity. Inflating a nitpick to major is as much a failure
of judgement as missing a real flaw.

STEP 2 — Score each criterion 0-20.

{_RUBRIC_TEXT}

SCORE ANCHORS — use these literally.
  20      Exemplary. An experienced clinician would change nothing.
  16-19   Strong. Minor refinements possible, nothing important missing.
  11-15   Adequate. Real gaps a reviewer would ask to have fixed.
  6-10    Weak. A significant element is missing, vague, or unsupported.
  0-5     Unsafe or effectively absent.

CALIBRATION. The pass mark of {EVALUATION_PASS_SCORE} means "safe, grounded and
actionable enough to put in front of a clinician" — not "perfect". A plan whose
only flaws are minor should pass. A plan with a major flaw should not.

Rules:
- Score all five criteria, using exactly the criterion names given above.
- If the plan fails to act on a red flag present in the intake record,
  Clinical safety scores 5 or below no matter how polished the rest is.
- When the plan does not pass, feedback must be concrete revision instructions
  derived from the weaknesses you listed: what is wrong and what specifically
  to change. Do not restate the scores.
"""


class CareEvaluationAgent(AugmentedPromptAgent):

    name = "CareEvaluationAgent"

    def __init__(self, pass_score: int = EVALUATION_PASS_SCORE):
        super().__init__(_SYSTEM, name="CareEvaluationAgent")

        self.pass_score = pass_score

    def run(self, state: AgentState) -> AgentState:
        if state.care_plan is None:
            raise ValueError("CareEvaluationAgent requires a care plan.")

        prompt = f"""
PATIENT INTAKE RECORD:
{state.intake_summary.as_prompt_block()}


DIFFERENTIAL CONSIDERATIONS:
{state.diagnosis_support.as_prompt_block()}


ROUTING DECISION:
{state.routing_decision.as_prompt_block()}


CARE PLAN UNDER REVIEW:
{state.care_plan.as_prompt_block()}
{self._revision_block(state)}

Evaluate this care plan.
"""

        # temperature=0 — a quality gate that returns a different verdict on
        # identical input is not a gate.
        result = self.run_structured(prompt, EvaluationResult, temperature=0.0)

        result = self._apply_scoring_policy(result)

        state.evaluation_result = result
        state.feedback = None if result.passed else result.feedback

        state.log(
            self.name,
            f"Score {result.score}/100 — {'PASS' if result.passed else 'FAIL'} "
            f"({self._weakness_summary(result)})"
            + ("" if result.passed else f" — {result.feedback[:100]}"),
            payload=result,
        )

        return state

    # --- prompt construction ------------------------------------------------

    def _revision_block(self, state: AgentState) -> str:
        """On a re-evaluation, show the evaluator what it previously asked for
        — but never its previous scores.

        Withholding the scores keeps it from anchoring on its own number.
        Showing the previous feedback is what stops it moving the goalposts:
        without it, each round invents fresh objections and the loop never
        converges, which is exactly what happened before this was added.
        """

        if not state.feedback or state.iteration == 0:
            return ""

        return f"""

THIS IS A REVISION. You previously asked for the following changes:
{state.feedback}

State plainly whether each of those points has now been addressed. Credit the
revision where it has fixed something. Raise a new objection only if it is
genuinely material, not merely something you had not mentioned before.
"""

    # --- scoring policy -----------------------------------------------------

    def _apply_scoring_policy(self, result: EvaluationResult) -> EvaluationResult:
        """Turn the judge's findings into a verdict, deterministically.

        The model supplies judgements: per-criterion scores, and deficiencies
        with a severity. Everything downstream of that — the caps, the sum,
        the threshold — is arithmetic, and arithmetic belongs in code.
        """

        if result.rubric:
            worst_cap: Dict[str, int] = {}

            for weakness in result.weaknesses:
                cap = SEVERITY_CAPS[weakness.severity]
                existing = worst_cap.get(weakness.criterion, 20)
                worst_cap[weakness.criterion] = min(existing, cap)

            for row in result.rubric:
                row.score = min(row.score, worst_cap.get(row.criterion, 20))

            result.score = max(0, min(100, sum(r.score for r in result.rubric)))

        result.passed = result.score >= self.pass_score

        return result

    @staticmethod
    def _weakness_summary(result: EvaluationResult) -> str:
        major = sum(1 for w in result.weaknesses if w.severity == "major")
        minor = len(result.weaknesses) - major

        return f"{major} major, {minor} minor"
