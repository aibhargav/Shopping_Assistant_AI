"""Product Discovery agent and marketplace search tool contracts."""
from datetime import datetime
from typing import Literal
from pydantic import Field, model_validator
from .common import SchemaModel, Status, Marketplace, ToolError, Money
from .requirements import SearchRequest
from .listings import ProductListing

class DiscoveryAgentInput(SchemaModel):
    task_id: str = Field(min_length=1)
    mode: Literal["search", "lookup"] = "search"
    search_request: SearchRequest
    listing_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def lookup_ids_required(self):
        if self.mode == "lookup" and not self.listing_ids:
            raise ValueError("listing_ids are required in lookup mode")
        if self.mode == "search" and self.listing_ids:
            raise ValueError("listing_ids must be empty in search mode")
        return self

class ScreenedOut(SchemaModel):
    listing_id: str
    title: str
    price: Money | None = None
    reason: Literal["over_budget", "under_budget", "brand_excluded", "out_of_stock", "wrong_condition", "over_cap"]
    detail: str | None = None

class SearchCoverage(SchemaModel):
    marketplaces_searched: list[Marketplace]
    queries_used: list[str]
    price_cap_applied: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    brand_filter_applied: list[str] = Field(default_factory=list)
    raw_result_count: int = Field(ge=0)
    candidate_cap_hit: bool

class DiscoveryAgentOutput(SchemaModel):
    task_id: str
    status: Status
    search_id: str | None = None
    products: list[ProductListing] = Field(default_factory=list)
    total_found: int = Field(default=0, ge=0)
    screened_out: list[ScreenedOut] = Field(default_factory=list)
    coverage: SearchCoverage
    errors: list[ToolError] = Field(default_factory=list)
    retrieved_at: datetime

class MarketplaceSearchInput(SchemaModel):
    mode: Literal["search", "lookup"]
    search_request: SearchRequest
    listing_ids: list[str] = Field(default_factory=list)
    per_marketplace_limit: int = Field(default=30, ge=1, le=60)
    timeout_s: float = Field(default=30.0, gt=0, le=180, allow_inf_nan=False)

    @model_validator(mode="after")
    def mode_ids(self):
        if self.mode == "lookup" and not self.listing_ids:
            raise ValueError("listing_ids are required for lookup")
        if self.mode == "search" and self.listing_ids:
            raise ValueError("listing_ids are only valid for lookup")
        return self

class MarketplaceSearchOutput(SchemaModel):
    search_id: str
    status: Status
    listings: list[ProductListing]
    raw_result_count: int = Field(ge=0)
    queries_used: list[str]
    per_marketplace_status: dict[Marketplace, Status]
    errors: list[ToolError] = Field(default_factory=list)
