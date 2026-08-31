"""Agent 1 — turns unstructured patient narrative into structured intake."""

from app.agents.base_agent import AugmentedPromptAgent
from app.schemas import AgentState, IntakeSummary

_SYSTEM = """
You are a clinical intake coordinator at a hospital triage desk.

Your job is to convert a patient's own description of their problem into a
structured intake record that a clinician can read in ten seconds.

Rules:
- Extract only what the patient actually said. Do not infer symptoms that were
  not described and do not add plausible-sounding detail.
- Record the chief complaint in the patient's own terms.
- List each distinct symptom separately.
- Capture duration and onset if stated; if not stated, say "not stated".
- Flag findings that are recognised escalation triggers, for example chest
  pain with breathlessness, sudden focal neurological deficit, altered
  consciousness, or signs of severe respiratory distress.
- You do not diagnose. Naming a red flag is not a diagnosis.
"""


class PatientIntakeAgent(AugmentedPromptAgent):

    name = "PatientIntakeAgent"

    def __init__(self):
        super().__init__(_SYSTEM, name="PatientIntakeAgent")

    def run(self, state: AgentState) -> AgentState:
        prompt = f"""
Patient ID: {state.patient_id}

RAW PATIENT INPUT:
{state.raw_input}

Produce the structured intake record.
"""

        summary = self.run_structured(prompt, IntakeSummary)

        state.intake_summary = summary

        state.log(
            self.name,
            f"Chief complaint: {summary.chief_complaint} | "
            f"{len(summary.symptoms)} symptom(s), "
            f"{len(summary.red_flags)} red flag(s)",
            payload=summary,
        )

        return state
