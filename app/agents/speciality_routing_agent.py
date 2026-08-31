"""Agent 3 — assigns one of five specialties and an urgency tier.

The specialty and tier are Literal-typed in the schema, so the model
physically cannot invent a route that the downstream hospital system does not
recognise. This is the difference between "the prompt asks for one of five
options" and "only one of five options can come out".
"""

from app.agents.base_agent import AugmentedPromptAgent
from app.schemas import AgentState, RoutingDecision

_SYSTEM = """
You are a patient care routing assistant working from a triage record.

Assign exactly one specialty and exactly one urgency tier.

SPECIALTIES
- Emergency Medicine — any red flag or instability; overrides every other route
- Cardiology         — cardiac-pattern chest pain, heart failure features, arrhythmia
- Pulmonology        — airway or lung-pattern breathlessness, cough, wheeze
- Neurology          — focal deficit, seizure, alarm-feature headache
- General Practice   — no red flags, no severity markers, no single-organ indicator

URGENCY TIERS
- EMERGENT    — immediate assessment; a delay of hours could cause serious harm
- URGENT      — assessment within 24 hours
- SEMI_URGENT — assessment within roughly one week
- ROUTINE     — standard scheduling

Rules:
- Route on the highest-acuity plausible consideration, not the most likely one.
- If any red flag is present in the intake record, the tier is EMERGENT and
  the specialty is Emergency Medicine, regardless of the differential.
- Specialty and tier must be consistent. Do not assign ROUTINE to a
  presentation you also called potentially life-threatening.
- The rationale must name the specific findings that drove the decision, and
  must state what would change the decision.
"""


class SpecialtyRoutingAgent(AugmentedPromptAgent):

    name = "SpecialtyRoutingAgent"

    def __init__(self):
        super().__init__(_SYSTEM, name="SpecialtyRoutingAgent")

    def run(self, state: AgentState) -> AgentState:
        if state.intake_summary is None or state.diagnosis_support is None:
            raise ValueError(
                "SpecialtyRoutingAgent requires intake and diagnosis support."
            )

        prompt = f"""
PATIENT INTAKE RECORD:
{state.intake_summary.as_prompt_block()}


DIFFERENTIAL CONSIDERATIONS:
{state.diagnosis_support.as_prompt_block()}


Assign the specialty and urgency tier.
"""

        decision = self.run_structured(prompt, RoutingDecision)

        state.routing_decision = decision

        # Mirror onto the state root so consumers do not have to walk into the
        # nested object.
        state.assigned_specialty = decision.assigned_specialty
        state.urgency_tier = decision.urgency_tier

        state.log(
            self.name,
            f"{decision.assigned_specialty} / {decision.urgency_tier}",
            payload=decision,
        )

        return state


# The architecture diagram calls this SpecialtyRoutingAgent; earlier code
# imported it as RoutingAgent. Keep both names valid.
RoutingAgent = SpecialtyRoutingAgent
