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


class DiscoveryAgent(MCPBackedAgent):
    agent_name = "discovery"
    TOOL_NAME = "marketplace_product_search_tool"

    async def run(self, input_data: DiscoveryAgentInput | dict) -> DiscoveryAgentOutput:
        request = DiscoveryAgentInput.model_validate(input_data)
        errors: list[ToolError] = []
        search_id = None
        listings = []
        queries_used: list[str] = []
        raw_count = 0
        marketplace_status = {}
        status = "success"

        try:
            tool_input = MarketplaceSearchInput(
                mode=request.mode,
                search_request=request.search_request,
                listing_ids=request.listing_ids,
                per_marketplace_limit=min(60, max(1, request.search_request.max_candidates)),
            )
            raw = await self.call_tool(self.TOOL_NAME, tool_input)
            result = MarketplaceSearchOutput.model_validate(raw)
            search_id = result.search_id
            listings = result.listings
            queries_used = result.queries_used
            raw_count = result.raw_result_count
            marketplace_status = result.per_marketplace_status
            errors.extend(result.errors)
            status = result.status
        except Exception as exc:
            status = "failed"
            errors.append(ToolError(
                code="UNKNOWN", message=f"Discovery failed: {type(exc).__name__}: {exc}",
                retryable=False, source="marketplace_product_search_tool",
            ))

        coverage = SearchCoverage(
            marketplaces_searched=list(request.search_request.marketplaces),
            queries_used=queries_used,
            price_cap_applied=request.search_request.requirements.budget.max_price,
            brand_filter_applied=request.search_request.requirements.brands_include,
            raw_result_count=raw_count,
            candidate_cap_hit=raw_count >= request.search_request.max_candidates,
        )
        # The current scraper adapter supports search. Detail lookup is explicitly
        # not implemented yet; do not represent search-only data as detail-fetched.
        if request.mode == "lookup" and status != "failed":
            status = "partial"
            errors.append(ToolError(
                code="UNKNOWN",
                message="Marketplace detail lookup is not implemented in the current scraper adapter.",
                retryable=False, source="marketplace_product_search_tool",
            ))

        return DiscoveryAgentOutput(
            task_id=request.task_id, status=status, search_id=search_id,
            products=listings, total_found=len(listings), screened_out=[],
            coverage=coverage, errors=errors,
            retrieved_at=datetime.now(timezone.utc),
        )
