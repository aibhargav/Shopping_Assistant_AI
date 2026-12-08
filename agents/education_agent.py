"""Education agent: answer product and technology questions directly with the configured LLM."""
from __future__ import annotations

import json
from typing import Any, Callable, Awaitable

from shopmate_schemas.education import EducationAgentInput, EducationAgentOutput
from shopmate_schemas.common import ToolError
from utils.logger import get_logger

logger = get_logger(__name__)


class EducationAgent:
    """Generate explanations using the same chat model configured for the supervisor."""

    def __init__(self, llm: Any):
        if llm is None or not hasattr(llm, "ainvoke"):
            raise TypeError("EducationAgent requires a chat model with ainvoke().")
        self.llm = llm

    @staticmethod
    def _response_text(response: Any) -> str:
        content = getattr(response, "content", response)

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif isinstance(block, str):
                    parts.append(block)
            return "\n".join(part for part in parts if part).strip()

        return str(content).strip()

    async def run(
        self,
        input_data: EducationAgentInput | dict,
        on_token: Callable[[str], Awaitable[None]] | None = None,
    ) -> EducationAgentOutput:
        request = EducationAgentInput.model_validate(input_data)
        logger.info(
            "Education Agent started | expertise=%s | category=%s | product_context=%d | technology_comparison=%s",
            request.user_expertise,
            request.category,
            len(request.product_context),
            request.technology_pair is not None,
        )

        product_context = json.dumps(request.product_context, ensure_ascii=False, default=str)
        technology_context = (
            f"Compare these technologies: {request.technology_pair[0]} and "
            f"{request.technology_pair[1]}."
            if request.technology_pair
            else "No explicit technology pair was supplied."
        )

        prompt = f"""
You are the product education specialist in ShopMate AI.

Answer the user's question clearly and accurately.
- Adapt the depth and vocabulary to this expertise level: {request.user_expertise}.
- Explain technical terms when writing for a beginner.
- Use the supplied product context when it is relevant. Do not claim that a product has a specification unless the context supports it.
- You may use your general knowledge to explain established technologies and concepts.
- Do not invent current prices, newly released product specifications, live availability, or recent benchmark results.
- If a fact may have changed over time or you are uncertain, clearly qualify that uncertainty.
- If the question asks for a comparison, explain practical differences, trade-offs, and which use cases suit each option. Do not declare a universal winner when the answer depends on workload or budget.
- Do not claim to have searched or retrieved external sources.

Product category: {request.category or "Not specified"}
Technology comparison: {technology_context}
Product context JSON: {product_context}

User question:
{request.question}

Write a useful, well-structured answer. Use concise headings or bullets when they improve clarity.
""".strip()

        try:
            parts: list[str] = []
            async for chunk in self.llm.astream(prompt):
                content = getattr(chunk, "content", chunk)
                if isinstance(content, str):
                    token = content
                elif isinstance(content, list):
                    token = "".join(
                        str(block.get("text", "")) if isinstance(block, dict) and block.get("type") == "text"
                        else block if isinstance(block, str) else ""
                        for block in content
                    )
                else:
                    token = ""
                if token:
                    parts.append(token)
                    if on_token is not None:
                        await on_token(token)
            explanation = "".join(parts).strip()
            if not explanation:
                raise ValueError("The configured LLM returned an empty response.")

            logger.info("Education Agent completed | status=success")
            return EducationAgentOutput(
                task_id=request.task_id,
                status="success",
                explanation=explanation,
                key_points=[],
                comparison=None,
                sources=[],
                errors=[],
            )
        except Exception as exc:
            logger.exception("Education Agent LLM invocation failed")
            return EducationAgentOutput(
                task_id=request.task_id,
                status="failed",
                explanation="I couldn't generate the requested explanation because the language model call failed.",
                errors=[
                    ToolError(
                        code="LLM_ERROR",
                        message=f"{type(exc).__name__}: {exc}",
                        retryable=True,
                        source="education_llm",
                    )
                ],
            )
