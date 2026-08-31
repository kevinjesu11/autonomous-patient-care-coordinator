"""Agent base classes.

Three layers, matching the architecture diagram:

    BaseAgent               — the contract every agent honours: state in, state out
    AugmentedPromptAgent    — a system-prompt-specialised LLM call
    KnowledgeAugmentedAgent — the same, plus retrieval from the vector store

Every LLM call goes through `run_structured`, which uses OpenAI structured
outputs to force the model into a Pydantic schema. Nothing in this project
parses free text with regexes.
"""

from abc import ABC, abstractmethod
from typing import Optional, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel

from app.config import CHAT_MODEL, RETRIEVAL_TOP_K, get_api_key

T = TypeVar("T", bound=BaseModel)


# A single client is shared by every agent so connections are pooled and
# serverless cold starts pay the setup cost once.
_client: Optional[OpenAI] = None


def get_client() -> OpenAI:
    global _client

    if _client is None:
        _client = OpenAI(api_key=get_api_key())

    return _client


SAFETY_CLAUSE = """
You are part of a clinical decision-support system, not a diagnostic system.
Never state a definitive diagnosis, never prescribe a specific medication or
dose, and never tell a patient that a serious condition has been ruled out.
Base every statement only on the information provided to you. If information
needed for a judgement is missing, say so explicitly rather than assuming it.
"""


class BaseAgent(ABC):
    """State in, state out. That uniform signature is what lets the
    orchestrator compose agents and re-run any one of them in a loop."""

    name: str = "BaseAgent"

    @abstractmethod
    def run(self, state):
        raise NotImplementedError


class AugmentedPromptAgent(BaseAgent):
    """An LLM specialised by a system prompt."""

    def __init__(self, system_prompt: str, name: Optional[str] = None):
        self.system_prompt = system_prompt.strip() + "\n" + SAFETY_CLAUSE

        if name:
            self.name = name

        self.client = get_client()

    def run_structured(
        self,
        prompt: str,
        schema: Type[T],
        temperature: float = 0.2,
    ) -> T:
        """Call the model and get back a validated instance of `schema`.

        `chat.completions.parse` constrains generation to the JSON schema
        derived from the Pydantic model, so malformed output is impossible
        rather than merely unlikely.
        """

        completion = self.client.chat.completions.parse(
            model=CHAT_MODEL,
            temperature=temperature,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            response_format=schema,
        )

        parsed = completion.choices[0].message.parsed

        if parsed is None:
            # Happens only if the model refuses; surface it rather than
            # silently returning an empty object.
            refusal = completion.choices[0].message.refusal
            raise RuntimeError(f"{self.name} produced no structured output: {refusal}")

        return parsed

    def run(self, state):
        raise NotImplementedError


class KnowledgeAugmentedPromptAgent(AugmentedPromptAgent):
    """An AugmentedPromptAgent that grounds itself in the vector store."""

    def __init__(
        self,
        system_prompt: str,
        knowledge_base=None,
        name: Optional[str] = None,
    ):
        super().__init__(system_prompt, name=name)

        # Injected rather than constructed here, so all agents share one index
        # and the test suite can substitute a stub.
        if knowledge_base is None:
            from app.rag.faiss_db import get_knowledge_base

            knowledge_base = get_knowledge_base()

        self.knowledge_base = knowledge_base

    def retrieve(self, query: str, n_results: int = RETRIEVAL_TOP_K) -> str:
        return self.knowledge_base.retrieve(query, n_results=n_results)
