"""Discovery agent: search marketplaces and return typed product listings."""
from __future__ import annotations
from datetime import datetime, timezone
from uuid import uuid4

from ._base import MCPBackedAgent, AgentExecutionError
from shopmate_schemas.discovery import (
    DiscoveryAgentInput, DiscoveryAgentOutput, MarketplaceSearchInput,
    MarketplaceSearchOutput, SearchCoverage,
)
from shopmate_schemas.common import ToolError

from utils.logger import get_logger

logger = get_logger(__name__)


class DiscoveryAgent(MCPBackedAgent):
    logger.info("Discovery Agent started")
    agent_name = "discovery"
    TOOL_NAME = "marketplace_product_search_tool"

    async def run(self, input_data: DiscoveryAgentInput | dict) -> DiscoveryAgentOutput:
        logger.info(
            "Discovery Agent received search request | input_type=%s",
            type(input_data).__name__,
        )
        try:
            request = DiscoveryAgentInput.model_validate(input_data)
        except Exception:
            logger.exception("Discovery Agent input validation failed")
            raise

        requirements = request.search_request.requirements
        logger.info(
            "Discovery search parameters | mode=%s | category=%s | "
            "marketplaces=%s | max_candidates=%d | budget_max=%s | "
            "brands_include=%s | constraints=%s",
            request.mode,
            request.search_request.category,
            request.search_request.marketplaces,
            request.search_request.max_candidates,
            requirements.budget.max_price,
            requirements.brands_include,
            [
                {
                    "field": constraint.field,
                    "op": constraint.op,
                    "value": constraint.value,
                    "unit": constraint.unit,
                }
                for constraint in requirements.constraints
            ],
        )
        errors: list[ToolError] = []
        search_id = None
        listings = []
        queries_used: list[str] = []
        raw_count = 0
        marketplace_status = {}
        status = "success"
        stage = "search input preparation"

        try:
            tool_input = MarketplaceSearchInput(
                mode=request.mode,
                search_request=request.search_request,
                listing_ids=request.listing_ids,
                per_marketplace_limit=min(60, max(1, request.search_request.max_candidates)),
            )
            stage = "MCP tool invocation"
            logger.info(
                "Invoking MCP tool | tool=%s | mode=%s | marketplaces=%s | "
                "per_marketplace_limit=%d",
                self.TOOL_NAME,
                tool_input.mode,
                tool_input.search_request.marketplaces,
                tool_input.per_marketplace_limit,
            )
            raw = await self.call_tool(self.TOOL_NAME, tool_input)
            raw_listings = raw.get("listings") if isinstance(raw, dict) else None
            logger.info(
                "MCP tool response received | response_type=%s | keys=%s | "
                "listings=%s",
                type(raw).__name__,
                sorted(raw) if isinstance(raw, dict) else None,
                len(raw_listings) if isinstance(raw_listings, list) else "unavailable",
            )
            raw_errors = raw.get("errors") if isinstance(raw, dict) else None
            logger.info("Raw marketplace errors received from MCP | errors=%s", raw_errors)
            stage = "MCP response validation"
            result = MarketplaceSearchOutput.model_validate(raw)
            search_id = result.search_id
            listings = result.listings
            queries_used = result.queries_used
            raw_count = result.raw_result_count
            marketplace_status = result.per_marketplace_status
            errors.extend(result.errors)
            status = result.status
            marketplace_listing_counts = {
                marketplace: sum(
                    listing.marketplace == marketplace
                    for listing in listings
                )
                for marketplace in request.search_request.marketplaces
            }
            logger.info(
                "Normalized marketplace response | status=%s | listings=%d | "
                "raw_result_count=%d | queries_used=%s | marketplaces=%s | "
                "marketplace_listing_counts=%s | amazon_status=%s | "
                "flipkart_status=%s | errors=%d",
                status,
                len(listings),
                raw_count,
                queries_used,
                marketplace_status,
                marketplace_listing_counts,
                marketplace_status.get("amazon", "not_searched"),
                marketplace_status.get("flipkart", "not_searched"),
                len(result.errors),
            )
        except Exception:
            logger.exception("Discovery Agent failed during %s", stage)
            raise

        try:
            coverage = SearchCoverage(
                marketplaces_searched=list(request.search_request.marketplaces),
                queries_used=queries_used,
                price_cap_applied=request.search_request.requirements.budget.max_price,
                brand_filter_applied=request.search_request.requirements.brands_include,
                raw_result_count=raw_count,
                candidate_cap_hit=raw_count >= request.search_request.max_candidates,
            )
        except Exception:
            logger.exception("Discovery Agent coverage validation failed")
            raise
        # The current scraper adapter supports search. Detail lookup is explicitly
        # not implemented yet; do not represent search-only data as detail-fetched.
        if request.mode == "lookup" and status != "failed":
            status = "partial"
            errors.append(ToolError(
                code="UNKNOWN",
                message="Marketplace detail lookup is not implemented in the current scraper adapter.",
                retryable=False, source="marketplace_product_search_tool",
            ))
        logger.info(
            "Discovery Agent completed | status=%s | search_id=%s | "
            "listings=%d | marketplaces=%s | errors=%d | coverage=%s",
            status,
            search_id,
            len(listings),
            marketplace_status,
            len(errors),
            coverage.model_dump(mode="json"),
        )
        return DiscoveryAgentOutput(
            task_id=request.task_id, status=status, search_id=search_id,
            products=listings, total_found=len(listings), screened_out=[],
            coverage=coverage, errors=errors,
            retrieved_at=datetime.now(timezone.utc),
        )
