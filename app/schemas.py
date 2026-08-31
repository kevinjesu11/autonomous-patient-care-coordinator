"""Typed contracts shared by every agent in the pipeline.

`AgentState` is the single object that flows through the orchestrator. Each
agent reads the fields it needs and writes exactly one field back, which is
what makes the pipeline stateful without any agent re-prompting another.

`validate_assignment=True` is deliberate: it turns the schema into a real
runtime guarantee instead of documentation. An agent that returns the wrong
shape fails loudly at the boundary rather than corrupting downstream prompts.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.config import SPECIALTIES, URGENCY_TIERS

UrgencyTier = Literal["EMERGENT", "URGENT", "SEMI_URGENT", "ROUTINE"]

Specialty = Literal[
    "Emergency Medicine",
    "Cardiology",
    "Pulmonology",
    "Neurology",
    "General Practice",
]


# --- Agent outputs ----------------------------------------------------------


class IntakeSummary(BaseModel):
    """Structured output of the PatientIntakeAgent."""

    chief_complaint: str
    symptoms: List[str] = Field(default_factory=list)
    duration: str = ""
    relevant_history: List[str] = Field(default_factory=list)
    red_flags: List[str] = Field(
        default_factory=list,
        description="Findings that may warrant immediate escalation.",
    )

    def as_prompt_block(self) -> str:
        return (
            f"Chief complaint: {self.chief_complaint}\n"
            f"Symptoms: {', '.join(self.symptoms) or 'none recorded'}\n"
            f"Duration: {self.duration or 'not stated'}\n"
            f"Relevant history: {', '.join(self.relevant_history) or 'none recorded'}\n"
            f"Red flags: {', '.join(self.red_flags) or 'none identified'}"
        )


class ClinicalConsideration(BaseModel):
    """One differential the DiagnosisSupportAgent is willing to surface."""

    condition: str
    supporting_evidence: str
    confidence: Literal["low", "moderate", "high"]


class DiagnosisSupport(BaseModel):
    considerations: List[ClinicalConsideration] = Field(default_factory=list)
    knowledge_used: bool = Field(
        default=False,
        description="True when retrieved knowledge materially informed the output.",
    )

    def as_prompt_block(self) -> str:
        if not self.considerations:
            return "No differential considerations were generated."

        return "\n".join(
            f"- {c.condition} (confidence: {c.confidence}) — {c.supporting_evidence}"
            for c in self.considerations
        )


class RoutingDecision(BaseModel):
    """Structured output of the SpecialtyRoutingAgent."""

    assigned_specialty: Specialty
    urgency_tier: UrgencyTier
    rationale: str

    def as_prompt_block(self) -> str:
        return (
            f"Assigned specialty: {self.assigned_specialty}\n"
            f"Urgency tier: {self.urgency_tier}\n"
            f"Rationale: {self.rationale}"
        )


class CarePlan(BaseModel):
    """Structured output of the CarePlanAgent."""

    immediate_next_steps: List[str] = Field(default_factory=list)
    recommended_assessments: List[str] = Field(default_factory=list)
    monitoring: List[str] = Field(default_factory=list)
    referral: str = ""
    follow_up: str = ""
    physician_referral_required: bool = False
    safety_netting: List[str] = Field(
        default_factory=list,
        description="Symptoms that should trigger the patient to seek urgent care.",
    )

    def as_prompt_block(self) -> str:
        def bullets(items: List[str]) -> str:
            return "\n".join(f"  - {i}" for i in items) or "  - (none)"

        return (
            f"IMMEDIATE NEXT STEPS:\n{bullets(self.immediate_next_steps)}\n"
            f"RECOMMENDED ASSESSMENTS:\n{bullets(self.recommended_assessments)}\n"
            f"MONITORING:\n{bullets(self.monitoring)}\n"
            f"REFERRAL: {self.referral or '(none)'}\n"
            f"FOLLOW-UP: {self.follow_up or '(none)'}\n"
            f"PHYSICIAN REFERRAL REQUIRED: {self.physician_referral_required}\n"
            f"SAFETY NETTING:\n{bullets(self.safety_netting)}"
        )


Criterion = Literal[
    "Clinical safety",
    "Grounding",
    "Actionability",
    "Urgency alignment",
    "Completeness",
]


class Weakness(BaseModel):
    """One deficiency the evaluator found, attributed to a rubric criterion.

    Severity is separated from the score because the evaluator is good at
    spotting and classifying a flaw and bad at consistently translating that
    into a number. It reports what it found; the scoring policy is applied in
    Python.
    """

    criterion: Criterion
    issue: str
    severity: Literal["major", "minor"]


class RubricScore(BaseModel):
    """One dimension of the evaluator's rubric."""

    criterion: Criterion
    score: int = Field(ge=0, le=20)
    comment: str


class EvaluationResult(BaseModel):
    """Structured output of the CareEvaluationAgent.

    Field order is load-bearing. Structured outputs are generated key by key
    in schema order, so declaring `weaknesses` first forces the evaluator to
    articulate what is wrong with the plan *before* it produces any number.
    An LLM judge asked for a score first anchors on it and rationalises
    backwards; asked for a critique first, it scores what it just criticised.
    """

    weaknesses: List[Weakness] = Field(
        default_factory=list,
        description="Deficiencies found in the plan, identified before scoring.",
    )
    rubric: List[RubricScore] = Field(default_factory=list)
    score: int = Field(ge=0, le=100)
    passed: bool
    feedback: str = Field(
        default="",
        description="Actionable revision instructions, used only when passed is False.",
    )


# --- Trace ------------------------------------------------------------------


class TraceEntry(BaseModel):
    """One agent execution, captured for the UI and for debugging."""

    agent: str
    iteration: int
    summary: str
    payload: Optional[dict] = None


# --- Shared state -----------------------------------------------------------


class AgentState(BaseModel):
    """The single shared state object passed between all five agents."""

    model_config = ConfigDict(validate_assignment=True)

    patient_id: str
    raw_input: str

    intake_summary: Optional[IntakeSummary] = None
    diagnosis_support: Optional[DiagnosisSupport] = None
    routing_decision: Optional[RoutingDecision] = None
    care_plan: Optional[CarePlan] = None
    evaluation_result: Optional[EvaluationResult] = None

    # Convenience mirrors of routing fields, so downstream consumers (API,
    # dashboards) do not have to reach into a nested object.
    assigned_specialty: Optional[Specialty] = None
    urgency_tier: Optional[UrgencyTier] = None

    iteration: int = 0
    feedback: Optional[str] = None
    completed: bool = False

    trace: List[TraceEntry] = Field(default_factory=list)

    def log(
        self,
        agent: str,
        summary: str,
        payload: Optional[BaseModel] = None,
    ) -> None:
        """Append to the trace. Mutating a list in place skips assignment
        validation, so rebind explicitly to keep the model validated."""

        entry = TraceEntry(
            agent=agent,
            iteration=self.iteration,
            summary=summary,
            payload=payload.model_dump() if payload is not None else None,
        )

        self.trace = self.trace + [entry]

    def as_report(self) -> str:
        """Human-readable final report, used by the CLI."""

        lines = [
            "=" * 70,
            f"PATIENT CARE COORDINATION REPORT — {self.patient_id}",
            "=" * 70,
        ]

        if self.intake_summary:
            lines += ["", "INTAKE", "-" * 70, self.intake_summary.as_prompt_block()]

        if self.diagnosis_support:
            lines += [
                "",
                "DIFFERENTIAL CONSIDERATIONS",
                "-" * 70,
                self.diagnosis_support.as_prompt_block(),
            ]

        if self.routing_decision:
            lines += ["", "ROUTING", "-" * 70, self.routing_decision.as_prompt_block()]

        if self.care_plan:
            lines += ["", "CARE PLAN", "-" * 70, self.care_plan.as_prompt_block()]

        if self.evaluation_result:
            lines += [
                "",
                "EVALUATION",
                "-" * 70,
                f"Score: {self.evaluation_result.score}/100 "
                f"({'PASS' if self.evaluation_result.passed else 'FAIL'}) "
                f"after {self.iteration} iteration(s)",
            ]

            for r in self.evaluation_result.rubric:
                lines.append(f"  {r.criterion}: {r.score}/20 — {r.comment}")

            if self.evaluation_result.weaknesses:
                lines.append("")
                lines.append("  Deficiencies identified:")

                for w in self.evaluation_result.weaknesses:
                    lines.append(f"    [{w.severity}] {w.criterion}: {w.issue}")

        lines += [
            "",
            "-" * 70,
            "Clinical decision support only. Not a diagnosis. Requires review",
            "by a licensed clinician before any care decision is acted upon.",
            "=" * 70,
        ]

        return "\n".join(lines)


# Guard against config.py and the Literal types drifting apart.
assert set(SPECIALTIES) == set(Specialty.__args__)
assert set(URGENCY_TIERS) == set(UrgencyTier.__args__)
