"""Education agent: retrieve sourced knowledge and optionally synthesize it."""
from __future__ import annotations
from ._base import MCPBackedAgent
from shopmate_schemas.education import (
    EducationAgentInput, EducationAgentOutput, KnowledgeRetrievalInput,
    KnowledgeRetrievalOutput, TechnologyComparisonInput,
    TechnologyComparisonOutput,
)
from shopmate_schemas.common import ToolError
from utils.logger import get_logger

logger = get_logger(__name__)

class EducationAgent(MCPBackedAgent):
    agent_name = "education"
    RETRIEVE_TOOL = "retrieve_product_knowledge_tool"
    COMPARE_TOOL = "compare_technologies_tool"

    def __init__(self, mcp_client=None, llm=None):
        super().__init__(mcp_client)
        self.llm = llm  # Optional LangChain chat model; not required for grounded fallback.

    @staticmethod
    def _grounded_fallback(question, items, expertise):
        if not items:
            return ("I couldn't find relevant material in the configured product-knowledge "
                    "library, so I can't provide a source-grounded explanation yet."), []
        intro = "Based on the retrieved reference material, here is the explanation."
        if expertise == "beginner":
            intro = "Here's a beginner-friendly explanation based on the retrieved references."
        points = []
        for item in items:
            points.append(f"{item.topic}: {item.summary}")
            if item.benefits:
                points.append("Documented benefits: " + "; ".join(item.benefits))
            if item.limitations:
                points.append("Documented limitations: " + "; ".join(item.limitations))
        return intro + "\n\n" + "\n".join(points), points

    async def run(self, input_data: EducationAgentInput | dict) -> EducationAgentOutput:
        logger.info("Education Agent started")
        request = EducationAgentInput.model_validate(input_data)
        errors: list[ToolError] = []
        comparison = None
        try:
            retrieval_raw = await self.call_tool(self.RETRIEVE_TOOL, KnowledgeRetrievalInput(
                query=request.question, category=request.category, top_k=5,
            ))
            retrieval = KnowledgeRetrievalOutput.model_validate(retrieval_raw)
        except Exception as exc:
            return EducationAgentOutput(
                task_id=request.task_id, status="failed",
                explanation="Knowledge retrieval failed; no unsupported answer was generated.",
                errors=[ToolError(code="UNKNOWN", message=str(exc), source=self.RETRIEVE_TOOL)],
            )

        if request.technology_pair:
            if request.category is None:
                errors.append(ToolError(
                    code="INVALID_INPUT",
                    message="A product category is required for a technology comparison.",
                    source=self.COMPARE_TOOL,
                ))
            else:
                try:
                    compare_raw = await self.call_tool(self.COMPARE_TOOL, TechnologyComparisonInput(
                        category=request.category,
                        technology_a=request.technology_pair[0],
                        technology_b=request.technology_pair[1],
                        knowledge_items=retrieval.knowledge_items,
                    ))
                    comparison = TechnologyComparisonOutput.model_validate(compare_raw)
                except Exception as exc:
                    errors.append(ToolError(code="UNKNOWN", message=str(exc), source=self.COMPARE_TOOL))

        explanation, key_points = self._grounded_fallback(
            request.question, retrieval.knowledge_items, request.user_expertise
        )
        # Optional LLM synthesis is constrained to the retrieved evidence only.
        if self.llm is not None and retrieval.knowledge_items:
            evidence = [item.model_dump(mode="json") for item in retrieval.knowledge_items]
            prompt = (
                "Answer the user's product-technology question using ONLY the evidence JSON below. "
                "If the evidence does not support a claim, say so. Do not add outside facts. "
                f"Write for a {request.user_expertise} user.\nQuestion: {request.question}\n"
                f"Evidence JSON: {evidence}"
            )
            try:
                response = await self.llm.ainvoke(prompt)
                explanation = getattr(response, "content", str(response))
            except Exception as exc:
                errors.append(ToolError(code="LLM_ERROR", message=str(exc), retryable=True,
                                        source="education_synthesis"))

        status = "success" if retrieval.status == "success" and not errors else "partial"
        if not retrieval.knowledge_items:
            status = "partial"
        if comparison is not None and comparison.status != "success":
            status = "partial"
        logger.info("Education Agent completed | status=%s | retrieved=%d | comparison=%s",
                    status, len(retrieval.knowledge_items), comparison is not None)
        return EducationAgentOutput(
            task_id=request.task_id, status=status, explanation=explanation,
            key_points=key_points, comparison=comparison,
            sources=retrieval.sources, errors=errors,
        )
