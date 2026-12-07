"""Product Education agent and knowledge/technology comparison contracts."""
from datetime import date
from typing import Literal
from pydantic import Field
from .common import SchemaModel, Category, Status, SourceRef, ToolError

class KnowledgeItem(SchemaModel):
    item_id: str
    topic: str
    summary: str
    benefits: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    use_cases: list[str] = Field(default_factory=list)
    source_id: str
    published: date | None = None
    relevance: float = Field(ge=0, le=1, allow_inf_nan=False)

class KnowledgeRetrievalInput(SchemaModel):
    query: str = Field(min_length=1)
    category: Category | None = None
    top_k: int = Field(default=5, ge=1, le=10)

class KnowledgeRetrievalOutput(SchemaModel):
    status: Status
    knowledge_items: list[KnowledgeItem]
    sources: list[SourceRef] = Field(default_factory=list)

class ComparisonRow(SchemaModel):
    criterion: str
    a: str
    b: str
    better: Literal["a", "b", "tie", "depends"]

class TechnologyComparisonInput(SchemaModel):
    category: Category
    technology_a: str
    technology_b: str
    comparison_criteria: list[str] = Field(default_factory=list)
    knowledge_items: list[KnowledgeItem]

class TechnologyComparisonOutput(SchemaModel):
    status: Status
    technology_a: str
    technology_b: str
    rows: list[ComparisonRow] = Field(default_factory=list)
    conclusion: str
    source_ids: list[str] = Field(default_factory=list)

class EducationAgentInput(SchemaModel):
    task_id: str
    question: str = Field(min_length=1)
    category: Category | None = None
    technology_pair: tuple[str, str] | None = None
    product_context: list = Field(default_factory=list, max_length=5)
    user_expertise: Literal["beginner", "intermediate", "advanced"] = "beginner"

class EducationAgentOutput(SchemaModel):
    task_id: str
    status: Status
    explanation: str
    key_points: list[str] = Field(default_factory=list)
    comparison: TechnologyComparisonOutput | None = None
    sources: list[SourceRef] = Field(default_factory=list)
    errors: list[ToolError] = Field(default_factory=list)
