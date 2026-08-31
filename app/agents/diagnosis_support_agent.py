"""Agent 2 — grounds differential considerations in retrieved knowledge."""

from app.agents.base_agent import KnowledgeAugmentedPromptAgent
from app.config import RETRIEVAL_TOP_K
from app.schemas import AgentState, DiagnosisSupport

_SYSTEM = """
You are a clinical decision-support assistant.

You are given a structured patient intake record and a set of retrieved
clinical reference passages. Produce differential considerations: conditions
worth actively considering and ruling out, not a diagnosis.

Rules:
- Every consideration must cite the specific patient findings that support it.
  If you cannot point to a finding, do not list the condition.
- Prefer the retrieved reference passages over your own recall. If the
  retrieved passages do not support a consideration, say so in the evidence.
- Assign confidence honestly. Most triage-stage considerations are low or
  moderate; reserve high for presentations that clearly match a documented
  pattern.
- Include dangerous-but-plausible conditions even at low confidence. Missing
  a time-critical possibility is worse than listing an unlikely one.
- Order considerations by clinical priority, not by likelihood alone.
- Set knowledge_used to true only if the retrieved passages actually shaped
  your reasoning.
"""


class DiagnosisSupportAgent(KnowledgeAugmentedPromptAgent):

    name = "DiagnosisSupportAgent"

    def __init__(self, knowledge_base=None):
        super().__init__(
            _SYSTEM,
            knowledge_base=knowledge_base,
            name="DiagnosisSupportAgent",
        )

    def run(self, state: AgentState) -> AgentState:
        if state.intake_summary is None:
            raise ValueError("DiagnosisSupportAgent requires an intake summary.")

        query = state.intake_summary.as_prompt_block()

        context = self.retrieve(query, n_results=RETRIEVAL_TOP_K)

        prompt = f"""
PATIENT INTAKE RECORD:
{query}


RETRIEVED CLINICAL REFERENCE PASSAGES:
{context}


Produce differential considerations grounded in the above.
"""

        support = self.run_structured(prompt, DiagnosisSupport)

        state.diagnosis_support = support

        top = support.considerations[0].condition if support.considerations else "none"

        state.log(
            self.name,
            f"{len(support.considerations)} consideration(s), leading: {top}",
            payload=support,
        )

        return state
