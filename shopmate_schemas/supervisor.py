"""Supervisor API, classification, planning and response contracts."""
from typing import Literal
from pydantic import Field, model_validator
from .common import SchemaModel, Category, Intent, AgentName, ToolError
from .requirements import SearchRequest, ProductRequirements, ProductPreferences
from .listings import ProcessedProduct
from .discovery import DiscoveryAgentOutput
from .intelligence import IntelligenceAgentOutput
from .education import EducationAgentOutput
from .recommendation import RecommendationAgentOutput

class UserMessage(SchemaModel):
    message: str = Field(min_length=1)
    conversation_id: str = Field(min_length=1)

class ProductReference(SchemaModel):
    kind: Literal["shortlist_index", "listing_id", "text"]
    value: str = Field(min_length=1)

class ShortlistItem(SchemaModel):
    index: int = Field(ge=1)
    listing_id: str = Field(min_length=1)
    canonical_key: str | None = None
    title: str = Field(min_length=1)
    alternate_offer_ids: list[str] = Field(default_factory=list)

class SupervisorContext(SchemaModel):
    recent_messages: list[str] = Field(default_factory=list)
    active_search_request: SearchRequest | None = None
    shortlist: list[ShortlistItem] = Field(default_factory=list)
    user_expertise: Literal["beginner", "intermediate", "advanced"] = "beginner"

class SupervisorDecision(SchemaModel):
    intent: Intent
    category: Category | None = None
    requirements: ProductRequirements | None = None
    preferences: ProductPreferences | None = None
    usage: list[str] = Field(default_factory=list)
    product_refs: list[ProductReference] = Field(default_factory=list)
    education_question: str | None = None
    technology_pair: list[str] | None = None
    unmapped_requirements: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    requires_clarification: bool = False
    clarification_question: str | None = None

    @model_validator(mode="after")
    def clarification_consistency(self):
        if self.requires_clarification and not self.clarification_question:
            raise ValueError("clarification_question is required when requires_clarification is true")
        if self.intent == "NEW_SEARCH" and self.category is None:
            raise ValueError("NEW_SEARCH requires category")
        return self

class PlanStep(SchemaModel):
    step_id: str = Field(min_length=1)
    agent: AgentName
    reason: str = Field(min_length=1)

class ExecutionPlan(SchemaModel):
    task_id: str = Field(min_length=1)
    turn_id: str = Field(min_length=1)
    steps: list[PlanStep]
    reuse: list[Literal["discovery", "intelligence", "recommendation"]] = Field(default_factory=list)
    reason: str

class ProductHighlight(SchemaModel):
    listing_id: str
    rank: int = Field(ge=1)
    headline: str
    reasons: list[str]
    caveats: list[str]
    marketplace: str | None = None
    product_url: str | None = None
    image_url: str | None = None
    price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    currency: str | None = None
    rating: float | None = Field(default=None, ge=0, le=5, allow_inf_nan=False)
    rating_count: int | None = Field(default=None, ge=0)

class SupervisorResponse(SchemaModel):
    message: str
    recommended_listing_ids: list[str] = Field(default_factory=list)
    highlights: list[ProductHighlight] = Field(default_factory=list)
    other_products: list[ProductHighlight] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    data_notes: list[str] = Field(default_factory=list)
    follow_up_question: str | None = None

AgentResult = DiscoveryAgentOutput | IntelligenceAgentOutput | EducationAgentOutput | RecommendationAgentOutput

class ResponseContext(SchemaModel):
    decision: SupervisorDecision
    discovery: DiscoveryAgentOutput | None = None
    intelligence: IntelligenceAgentOutput | None = None
    education: EducationAgentOutput | None = None
    recommendation: RecommendationAgentOutput | None = None
    errors: list[ToolError] = Field(default_factory=list)
    stale_notes: list[str] = Field(default_factory=list)
