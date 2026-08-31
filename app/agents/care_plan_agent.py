"""Agent 4 — drafts the care plan, and redrafts it under evaluator feedback.

This is the only agent that runs more than once. When the evaluator rejects a
plan, the orchestrator writes `state.feedback` and calls this agent again;
`_feedback_block` folds that critique into the prompt so the second attempt is
a targeted revision rather than a fresh guess.
"""

from app.agents.base_agent import KnowledgeAugmentedPromptAgent
from app.agents.contract import CARE_PLAN_CONTRACT
from app.config import RETRIEVAL_TOP_K
from app.schemas import AgentState, CarePlan

_SYSTEM = f"""
You are a patient care planning assistant producing a care plan for a
clinician to review.

{CARE_PLAN_CONTRACT}

An independent evaluator will score this plan against exactly the contract
above, so satisfy it point by point.
"""


class CarePlanAgent(KnowledgeAugmentedPromptAgent):

    name = "CarePlanAgent"

    def __init__(self, knowledge_base=None):
        super().__init__(
            _SYSTEM,
            knowledge_base=knowledge_base,
            name="CarePlanAgent",
        )

    def _feedback_block(self, state: AgentState) -> str:
        """Empty on the first attempt; the evaluator's critique thereafter."""

        if not state.feedback or state.care_plan is None:
            return ""

        return f"""

REVISION REQUIRED — this is attempt {state.iteration + 1}.

Your previous care plan was:
{state.care_plan.as_prompt_block()}

An independent clinical evaluator rejected it with this feedback:
{state.feedback}

Rewrite the plan so that every point of that feedback is addressed. Keep what
was already correct. Do not discard good content in order to look different.
"""

    def run(self, state: AgentState) -> AgentState:
        if state.routing_decision is None:
            raise ValueError("CarePlanAgent requires a routing decision.")

        # Retrieve against the routing decision so the corpus contributes
        # pathway guidance for the specialty that was actually assigned.
        context = self.retrieve(
            state.routing_decision.as_prompt_block(),
            n_results=RETRIEVAL_TOP_K,
        )

        prompt = f"""
PATIENT INTAKE RECORD:
{state.intake_summary.as_prompt_block()}


DIFFERENTIAL CONSIDERATIONS:
{state.diagnosis_support.as_prompt_block()}


ROUTING DECISION:
{state.routing_decision.as_prompt_block()}


RETRIEVED CLINICAL REFERENCE PASSAGES:
{context}
{self._feedback_block(state)}

Produce the structured care plan.
"""

        plan = self.run_structured(prompt, CarePlan, temperature=0.3)

        state.care_plan = plan

        state.log(
            self.name,
            f"Plan drafted: {len(plan.immediate_next_steps)} immediate step(s), "
            f"{len(plan.recommended_assessments)} assessment(s)"
            + (" (revision)" if state.feedback else ""),
            payload=plan,
        )

        return state
