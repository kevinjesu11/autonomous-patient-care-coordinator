"""The orchestrator: one shared state, five agents, one bounded refine loop.

    intake -> diagnosis -> routing -> [ care plan -> evaluate ]* -> done
                                            ^            |
                                            +-- feedback -+

The loop is what separates this from a prompt chain. The care plan is not
accepted because an LLM produced it; it is accepted because an independent
evaluator scored it above threshold, or because the iteration budget ran out —
and in that second case the state says so explicitly instead of pretending the
plan passed.

`step_names` and `run_step` exist so the deployed UI can drive the pipeline one
agent at a time over separate HTTP requests. That keeps each serverless
invocation short (one LLM call) and lets the browser render the trace live,
while `run()` keeps the whole pipeline available as a single call.
"""

from typing import Callable, List, Optional

from app.agents.care_evaluation_agent import CareEvaluationAgent
from app.agents.care_plan_agent import CarePlanAgent
from app.agents.diagnosis_support_agent import DiagnosisSupportAgent
from app.agents.intake_agent import PatientIntakeAgent
from app.agents.speciality_routing_agent import SpecialtyRoutingAgent
from app.config import MAX_ITERATIONS
from app.schemas import AgentState


class PatientCareOrchestrator:

    def __init__(self, max_iterations: int = MAX_ITERATIONS, verbose: bool = False):
        self.max_iterations = max_iterations
        self.verbose = verbose

        self._agents = {}

    # Agents are constructed on first use rather than in __init__. Building a
    # RAG agent builds the FAISS index, and a request to /api/health or
    # /api/config has no business paying for that. Once built, an agent is
    # cached for the lifetime of the process.
    def _agent(self, key, factory):
        if key not in self._agents:
            self._agents[key] = factory()

        return self._agents[key]

    # The setters exist so tests (and anyone extending this) can inject a
    # substitute agent without touching the orchestrator's control flow.

    @property
    def intake_agent(self):
        return self._agent("intake", PatientIntakeAgent)

    @intake_agent.setter
    def intake_agent(self, agent):
        self._agents["intake"] = agent

    @property
    def diagnosis_agent(self):
        return self._agent("diagnosis", DiagnosisSupportAgent)

    @diagnosis_agent.setter
    def diagnosis_agent(self, agent):
        self._agents["diagnosis"] = agent

    @property
    def routing_agent(self):
        return self._agent("routing", SpecialtyRoutingAgent)

    @routing_agent.setter
    def routing_agent(self, agent):
        self._agents["routing"] = agent

    @property
    def care_plan_agent(self):
        return self._agent("care_plan", CarePlanAgent)

    @care_plan_agent.setter
    def care_plan_agent(self, agent):
        self._agents["care_plan"] = agent

    @property
    def evaluation_agent(self):
        return self._agent("evaluation", CareEvaluationAgent)

    @evaluation_agent.setter
    def evaluation_agent(self, agent):
        self._agents["evaluation"] = agent

    # --- whole-pipeline entry point ----------------------------------------

    def run(
        self,
        patient_id: str,
        raw_input: str,
        on_step: Optional[Callable[[AgentState], None]] = None,
    ) -> AgentState:
        """Run the full pipeline and return the final state.

        `on_step` is called after each agent, which is how the CLI streams
        progress without the orchestrator knowing anything about a terminal.
        """

        state = AgentState(patient_id=patient_id, raw_input=raw_input)

        for agent in (self.intake_agent, self.diagnosis_agent, self.routing_agent):
            state = agent.run(state)
            self._emit(state, on_step)

        state = self.refine_care_plan(state, on_step=on_step)

        state.completed = True

        return state

    # --- the refinement loop ------------------------------------------------

    def refine_care_plan(
        self,
        state: AgentState,
        on_step: Optional[Callable[[AgentState], None]] = None,
    ) -> AgentState:
        """Draft, evaluate, and redraft until the plan passes or the budget
        is exhausted."""

        for attempt in range(self.max_iterations):
            state.iteration = attempt

            state = self.care_plan_agent.run(state)
            self._emit(state, on_step)

            state = self.evaluation_agent.run(state)
            self._emit(state, on_step)

            # iteration becomes a 1-based count of completed attempts.
            state.iteration = attempt + 1

            if state.evaluation_result and state.evaluation_result.passed:
                return state

        # Budget exhausted without a passing score. The state carries the
        # failing evaluation, so the caller can see the plan did not clear the
        # bar rather than being told it did.
        state.log(
            "PatientCareOrchestrator",
            f"Iteration budget of {self.max_iterations} exhausted; "
            f"returning best-effort plan flagged for mandatory clinician review.",
        )

        if state.care_plan is not None:
            state.care_plan.physician_referral_required = True

        return state

    # --- stepwise entry points, used by the web UI --------------------------

    @property
    def step_names(self) -> List[str]:
        return ["intake", "diagnosis", "routing", "care_plan", "evaluation"]

    def run_step(self, step: str, state: AgentState) -> AgentState:
        """Execute exactly one agent against the supplied state.

        The web client holds the state between calls and decides, from the
        evaluation result, whether to request another care_plan step. That
        keeps every HTTP request to a single LLM call.
        """

        if step == "intake":
            return self.intake_agent.run(state)

        if step == "diagnosis":
            return self.diagnosis_agent.run(state)

        if step == "routing":
            return self.routing_agent.run(state)

        if step == "care_plan":
            return self.care_plan_agent.run(state)

        if step == "evaluation":
            state = self.evaluation_agent.run(state)
            state.iteration = state.iteration + 1

            budget_left = state.iteration < self.max_iterations
            passed = bool(
                state.evaluation_result and state.evaluation_result.passed
            )

            if passed or not budget_left:
                state.completed = True

                if not passed and state.care_plan is not None:
                    state.care_plan.physician_referral_required = True

            return state

        raise ValueError(f"Unknown step: {step!r}. Expected one of {self.step_names}.")

    # --- helpers ------------------------------------------------------------

    def _emit(
        self,
        state: AgentState,
        on_step: Optional[Callable[[AgentState], None]],
    ) -> None:
        if self.verbose and state.trace:
            latest = state.trace[-1]
            print(f"  [{latest.agent}] {latest.summary}")

        if on_step is not None:
            on_step(state)


_orchestrator: Optional[PatientCareOrchestrator] = None


def get_orchestrator() -> PatientCareOrchestrator:
    """Singleton, so the API does not rebuild agents on every request."""

    global _orchestrator

    if _orchestrator is None:
        _orchestrator = PatientCareOrchestrator()

    return _orchestrator
