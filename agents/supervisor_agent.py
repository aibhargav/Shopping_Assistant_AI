"""Supervisor: classify user intent with a structured LLM and create a plan.

The supervisor delegates execution to specialist agents; it has no direct MCP tools.
Pass a LangChain chat model supporting `with_structured_output` to the constructor.
"""
from __future__ import annotations
from uuid import uuid4

from shopmate_schemas.supervisor import (
    UserMessage, SupervisorContext, SupervisorDecision, ExecutionPlan, PlanStep,
)
from shopmate_schemas.common import ToolError

from utils.logger import get_logger

logger = get_logger(__name__)


class SupervisorAgent:
    def __init__(self, llm):
        if llm is None or not hasattr(llm, "with_structured_output"):
            raise TypeError(
                "SupervisorAgent requires an LLM with "
                "with_structured_output()."
            )

        self.llm = llm

        try:
            self.decision_model = llm.with_structured_output(
                SupervisorDecision,
                method="function_calling"
            )
        except TypeError as exc:
            # Support lightweight fake LLMs used in unit tests.
            if "method" not in str(exc):
                raise

            self.decision_model = llm.with_structured_output(
                SupervisorDecision
            )

    async def classify(
        self, user_message: UserMessage | dict,
        context: SupervisorContext | dict | None = None,
    ) -> SupervisorDecision:
        message = UserMessage.model_validate(user_message)
        ctx = SupervisorContext.model_validate(context or {})
        prompt = (
            "You are ShopMate AI's supervisor. Classify the user's request and extract only "
            "explicitly supported product requirements/preferences. Do not invent product specs. "
            "Reuse active_search_request when the user modifies an existing search. Resolve "
            "references using the supplied shortlist and recent messages. If essential information "
            "is missing, set requires_clarification=true and ask one concise question. "
            "For NEW_SEARCH, category is mandatory. Use intents: NEW_SEARCH, MODIFY_SEARCH, "
            "COMPARE_PRODUCTS, PRODUCT_EDUCATION, EXPLAIN_RECOMMENDATION, GENERAL_QUERY.\n"
            f"Conversation ID: {message.conversation_id}\n"
            f"Recent messages: {ctx.recent_messages}\n"
            f"Active search: {ctx.active_search_request.model_dump(mode='json') if ctx.active_search_request else None}\n"
            f"Shortlist: {[item.model_dump(mode='json') for item in ctx.shortlist]}\n"
            f"User expertise: {ctx.user_expertise}\n"
            f"Current message: {message.message}"
        )
        decision = await self.decision_model.ainvoke(prompt)
        return SupervisorDecision.model_validate(decision)

    @staticmethod
    def create_plan(decision: SupervisorDecision, *, task_id: str | None = None) -> ExecutionPlan:
        task_id = task_id or str(uuid4())
        steps: list[PlanStep] = []
        if decision.requires_clarification or decision.intent == "GENERAL_QUERY":
            return ExecutionPlan(task_id=task_id, turn_id=str(uuid4()), steps=[],
                                 reason="Clarification or general response; no specialist execution required.")

        if decision.intent in {"NEW_SEARCH", "MODIFY_SEARCH"}:
            steps = [
                PlanStep(step_id="discovery", agent="discovery", reason="Find marketplace product offers."),
                PlanStep(step_id="intelligence", agent="intelligence", reason="Extract and validate product specifications."),
                PlanStep(step_id="recommendation", agent="recommendation", reason="Apply constraints and rank candidates."),
            ]
        elif decision.intent == "COMPARE_PRODUCTS":
            steps = [
                PlanStep(step_id="intelligence", agent="intelligence", reason="Ensure compared products have normalized specifications."),
                PlanStep(step_id="recommendation", agent="recommendation", reason="Compare products using consistent deterministic signals."),
            ]
        elif decision.intent == "PRODUCT_EDUCATION":
            steps = [PlanStep(step_id="education", agent="education", reason="Explain the requested product or technology topic using the configured language model.")]
        elif decision.intent == "EXPLAIN_RECOMMENDATION":
            steps = [PlanStep(step_id="education", agent="education", reason="Explain the recommendation using the available product context.")]

        return ExecutionPlan(
            task_id=task_id, turn_id=str(uuid4()), steps=steps,
            reason=f"Execution plan generated for intent {decision.intent}.",
        )

    async def run(self, user_message: UserMessage | dict,
                  context: SupervisorContext | dict | None = None):

        logger.info("Supervisor Agent started")

        logger.info("Classifying user request")

        decision = await self.classify(user_message, context)

        logger.info(
        "Supervisor classification completed | intent=%s",
        decision.intent
        )

        logger.info("Creating execution plan")


        plan = self.create_plan(decision)

        logger.info("Supervisor Agent completed")
        return decision, plan
