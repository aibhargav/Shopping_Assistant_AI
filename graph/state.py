"""Persistent conversation state for the ShopMate AI LangGraph workflow."""
from __future__ import annotations

from typing import Any, TypedDict

from shopmate_schemas.supervisor import (
    SupervisorDecision, ExecutionPlan, SupervisorResponse, SupervisorContext,
    ShortlistItem,
)
from shopmate_schemas.discovery import DiscoveryAgentOutput
from shopmate_schemas.intelligence import IntelligenceAgentOutput
from shopmate_schemas.education import EducationAgentOutput
from shopmate_schemas.recommendation import RecommendationAgentOutput
from shopmate_schemas.listings import ProductListing, ProcessedProduct
from shopmate_schemas.requirements import SearchRequest


class ChatMessage(TypedDict):
    role: str
    content: str


class ShopMateGraphState(TypedDict, total=False):
    # Per-turn input
    user_message: str
    conversation_id: str
    user_expertise: str
    task_id: str

    # Persistent conversation context
    conversation_history: list[ChatMessage]
    supervisor_context: SupervisorContext
    active_search_request: SearchRequest | None
    shortlist: list[ShortlistItem]

    # Active search artifacts (replaced by a new search)
    search_request: SearchRequest
    source_products: list[ProductListing]
    processed_products: list[ProcessedProduct]

    # Retained artifacts from previous searches in this conversation
    product_history: list[ProductListing]
    processed_product_history: list[ProcessedProduct]

    # Per-turn supervisor and agent results
    decision: SupervisorDecision
    execution_plan: ExecutionPlan
    discovery: DiscoveryAgentOutput | None
    intelligence: IntelligenceAgentOutput | None
    education: EducationAgentOutput | None
    recommendation: RecommendationAgentOutput | None

    # Per-turn output and diagnostics
    final_response: SupervisorResponse
    errors: list[str]
    workflow_status: str
    active_agent: str | None
