"""LangGraph state and artifact-store contracts from System Design V2."""
from datetime import datetime
from typing import Annotated, Any, Literal, Optional, Protocol, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import Field
from .common import SchemaModel, Status, AgentName
from .requirements import SearchRequest
from .listings import ProcessedProduct
from .discovery import SearchCoverage
from .supervisor import (SupervisorDecision, ExecutionPlan, SupervisorResponse, ShortlistItem)
from .intelligence import IntelligenceAgentOutput
from .education import EducationAgentOutput
from .recommendation import RecommendationAgentOutput

class ArtifactRef(SchemaModel):
    key: str
    kind: Literal["discovery", "intelligence", "recommendation"]
    stored_at: datetime
    ttl_s: int = Field(gt=0)

class AgentExecutionStatus(TypedDict, total=False):
    status: Literal["pending", "running", "success", "partial", "failed"]
    started_at: str
    completed_at: str
    attempts: int
    error: str

class ExecutionEvent(TypedDict):
    event_id: str
    turn_id: str
    agent: str
    action: str
    timestamp: str
    status: str
    details: Optional[str]

class ErrorRecord(TypedDict):
    error_id: str
    turn_id: str
    agent: str
    code: str
    message: str
    retryable: bool

class DiscoverySummary(TypedDict):
    status: Status
    search_id: Optional[str]
    listing_ids: list[str]
    total_found: int
    screened_out_count: int
    coverage: SearchCoverage
    ref: ArtifactRef

class IntelligenceSummary(TypedDict):
    status: Status
    processed_listing_ids: list[str]
    failed_listing_ids: list[str]
    ref: ArtifactRef

class RankedBrief(TypedDict):
    listing_id: str
    rank: int
    score: float
    eligibility: str

class RecommendationSummary(TypedDict):
    status: Status
    ranked: list[RankedBrief]
    rejected_count: int
    suggestion_count: int
    ref: ArtifactRef

class SearchSnapshot(SchemaModel):
    version: int = Field(ge=1)
    search_request: SearchRequest
    coverage: SearchCoverage | None = None
    discovery_ref: ArtifactRef | None = None
    intelligence_ref: ArtifactRef | None = None
    recommendation_ref: ArtifactRef | None = None
    listing_ids: list[str] = Field(default_factory=list)
    retrieved_at: datetime | None = None

class ShopMateState(TypedDict, total=False):
    # Thread-scoped
    messages: Annotated[list[AnyMessage], add_messages]
    user_expertise: Literal["beginner", "intermediate", "advanced"]
    active_search: Optional[SearchSnapshot]
    search_history: list[SearchSnapshot]
    shortlist: list[ShortlistItem]
    schema_version: str
    # Turn-scoped
    turn_id: str
    task_id: str
    turn_started_at: str
    current_user_message: str
    supervisor_decision: Optional[SupervisorDecision]
    execution_plan: Optional[ExecutionPlan]
    step_index: int
    supervisor_steps: int
    clarification_rounds: int
    workflow_status: Literal["initialized", "planning", "waiting_for_clarification",
                              "in_progress", "completed", "failed"]
    active_agent: Optional[AgentName]
    agent_status: dict[AgentName, AgentExecutionStatus]
    retry_counts: dict[str, int]
    stale_listing_ids: list[str]
    discovery_result: Optional[DiscoverySummary]
    intelligence_result: Optional[IntelligenceSummary]
    education_result: Optional[EducationAgentOutput]
    recommendation_result: Optional[RecommendationSummary]
    execution_events: list[ExecutionEvent]
    errors: list[ErrorRecord]
    final_response: Optional[SupervisorResponse]
    next_action: Optional[str]

class ArtifactStore(Protocol):
    async def put(self, kind: str, obj: Any, ttl_s: int) -> ArtifactRef: ...
    async def get(self, ref: ArtifactRef, model: type) -> Any: ...
    async def get_processed(self, listing_id: str, retrieved_at: datetime,
                            usage: list[str]) -> ProcessedProduct | None: ...
