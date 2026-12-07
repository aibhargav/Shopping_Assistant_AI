"""Recommendation agent: deterministic eligibility, preference and ranking flow."""
from __future__ import annotations
from ._base import MCPBackedAgent
from shopmate_schemas.recommendation import (
    RecommendationAgentInput, RecommendationAgentOutput,
    HardFilterInput, HardFilterOutput, PreferenceFilterInput,
    PreferenceFilterOutput, RatingAnalysisInput, RatingAnalysisOutput,
    ProductRankingInput, ProductRankingOutput,
)
from shopmate_schemas.common import ToolError
from utils.logger import get_logger

logger = get_logger(__name__)

class RecommendationAgent(MCPBackedAgent):
    agent_name = "recommendation"
    TOOL_NAMES = {
        "hard": "apply_hard_filters_tool",
        "preferences": "apply_preference_filters_tool",
        "ratings": "analyze_product_ratings_tool",
        "rank": "rank_products_tool",
    }

    async def run(self, input_data: RecommendationAgentInput | dict) -> RecommendationAgentOutput:

        logger.info("Recommendation Agent started")

        request = RecommendationAgentInput.model_validate(input_data)
        errors: list[ToolError] = []
        try:
            hard_raw = await self.call_tool(self.TOOL_NAMES["hard"], HardFilterInput(
                requirements=request.requirements, products=request.products,
                near_miss_tolerance=request.config.near_miss_tolerance,
            ))
            hard = HardFilterOutput.model_validate(hard_raw)

            candidates = hard.eligible + [item.product for item in hard.unverified]
            if not candidates:
                return RecommendationAgentOutput(
                    task_id=request.task_id, status="partial" if hard.rejected else "failed",
                    rejected_products=hard.rejected,
                )

            pref_raw = await self.call_tool(self.TOOL_NAMES["preferences"], PreferenceFilterInput(
                products=candidates, preferences=request.preferences,
            ))
            preferences = PreferenceFilterOutput.model_validate(pref_raw)

            ratings_raw = await self.call_tool(self.TOOL_NAMES["ratings"], RatingAnalysisInput(
                listings=[product.listing for product in candidates],
                prior_mean=request.config.rating_prior_mean,
                prior_weight=request.config.rating_prior_weight,
            ))
            ratings = RatingAnalysisOutput.model_validate(ratings_raw)

            unverified_map = {
                item.product.listing.listing_id: item.unverified_constraint_ids
                for item in hard.unverified
            }
            rank_raw = await self.call_tool(self.TOOL_NAMES["rank"], ProductRankingInput(
                products=candidates, unverified_constraint_ids=unverified_map,
                preference_matches=preferences.matches,
                rating_analyses=ratings.analyses, usage=request.usage,
                config=request.config,
            ))
            ranked = ProductRankingOutput.model_validate(rank_raw)
            status = "success" if not hard.unverified and not hard.rejected else "partial"

            logger.info("Recommendation Agent completed successfully")
            return RecommendationAgentOutput(
                task_id=request.task_id, status=status,
                ranked_products=ranked.ranked[:request.config.top_k],
                rejected_products=hard.rejected,
                relaxation_suggestions=[], errors=errors,
            )
        except Exception as exc:
            errors.append(ToolError(code="UNKNOWN", message=f"Recommendation failed: {type(exc).__name__}: {exc}"))
            logger.info("Recommendation Agent failed")

            return RecommendationAgentOutput(
                task_id=request.task_id, status="failed", errors=errors,
            )
