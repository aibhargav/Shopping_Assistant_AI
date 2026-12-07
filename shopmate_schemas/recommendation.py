"""Product Recommendation agent and four deterministic tool contracts."""
from typing import Literal
from pydantic import Field, model_validator
from .common import SchemaModel, Category, Status, Verdict, ToolError
from .requirements import ConstraintValue, ProductRequirements, ProductPreferences
from .listings import ProcessedProduct, ProductListing
from .discovery import ScreenedOut

class ConstraintEvaluation(SchemaModel):
    constraint_id: str
    field: str
    verdict: Verdict
    expected: ConstraintValue
    actual: bool | int | float | str | list[str] | None = None
    shortfall_pct: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    note: str | None = None

class UnverifiedProduct(SchemaModel):
    product: ProcessedProduct
    unverified_constraint_ids: list[str]

class RejectedProduct(SchemaModel):
    listing_id: str
    title: str
    reason: Literal["constraint_failed", "data_invalid"]
    failed: list[ConstraintEvaluation] = Field(default_factory=list)
    near_miss: bool = False

class RankingConfig(SchemaModel):
    w_usage_fit: float = Field(default=0.35, ge=0, le=1)
    w_preferences: float = Field(default=0.20, ge=0, le=1)
    w_rating: float = Field(default=0.25, ge=0, le=1)
    w_value: float = Field(default=0.20, ge=0, le=1)
    unverified_penalty: float = Field(default=0.10, ge=0, le=1)
    rating_prior_mean: float = Field(default=4.0, ge=0, le=5)
    rating_prior_weight: int = Field(default=50, ge=0)
    near_miss_tolerance: float = Field(default=0.15, ge=0, le=1)
    top_k: int = Field(default=5, ge=1, le=30)

    @model_validator(mode="after")
    def weights_sum_to_one(self):
        total = self.w_usage_fit + self.w_preferences + self.w_rating + self.w_value
        if abs(total - 1.0) > 1e-6:
            raise ValueError("Ranking weights must sum to 1.0")
        return self

class PreferenceMatch(SchemaModel):
    listing_id: str
    evaluations: list[ConstraintEvaluation]
    matched_count: int = Field(ge=0)
    evaluated_count: int = Field(ge=0)
    total_preferences: int = Field(ge=0)
    score: float = Field(ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def count_consistency(self):
        if self.matched_count > self.evaluated_count or self.evaluated_count > self.total_preferences:
            raise ValueError("Preference counts must satisfy matched <= evaluated <= total")
        return self

class ProductRatingAnalysis(SchemaModel):
    listing_id: str
    average_rating: float | None = Field(default=None, ge=0, le=5)
    rating_count: int | None = Field(default=None, ge=0)
    bayesian_score: float | None = Field(default=None, ge=0, le=5)
    reliability: Literal["high", "medium", "low", "none"]
    notes: list[str] = Field(default_factory=list)

class RankedProduct(SchemaModel):
    product: ProcessedProduct
    rank: int = Field(ge=1)
    score: float = Field(allow_inf_nan=False)
    score_breakdown: dict[str, float]
    eligibility: Literal["verified", "unverified"]
    unverified_constraint_ids: list[str] = Field(default_factory=list)
    preference_matches: PreferenceMatch | None = None
    rating_analysis: ProductRatingAnalysis | None = None
    alternate_offer_ids: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)

class RelaxationSuggestion(SchemaModel):
    constraint_id: str
    field: str
    from_value: ConstraintValue
    to_value: ConstraintValue
    gained_listing_ids: list[str]
    description: str

class RecommendationAgentInput(SchemaModel):
    task_id: str
    mode: Literal["rank", "compare"] = "rank"
    category: Category
    requirements: ProductRequirements
    preferences: ProductPreferences
    usage: list[str] = Field(default_factory=list)
    products: list[ProcessedProduct]
    screened_out: list[ScreenedOut] = Field(default_factory=list)
    config: RankingConfig = Field(default_factory=RankingConfig)

class RecommendationAgentOutput(SchemaModel):
    task_id: str
    status: Status
    ranked_products: list[RankedProduct] = Field(default_factory=list)
    rejected_products: list[RejectedProduct] = Field(default_factory=list)
    relaxation_suggestions: list[RelaxationSuggestion] = Field(default_factory=list)
    errors: list[ToolError] = Field(default_factory=list)

class HardFilterInput(SchemaModel):
    requirements: ProductRequirements
    products: list[ProcessedProduct]
    near_miss_tolerance: float = Field(default=0.15, ge=0, le=1)
    min_attribute_confidence: float = Field(default=0.5, ge=0, le=1)

class HardFilterOutput(SchemaModel):
    eligible: list[ProcessedProduct]
    unverified: list[UnverifiedProduct]
    rejected: list[RejectedProduct]
    evaluations: dict[str, list[ConstraintEvaluation]]

class PreferenceFilterInput(SchemaModel):
    products: list[ProcessedProduct]
    preferences: ProductPreferences

class PreferenceFilterOutput(SchemaModel):
    matches: list[PreferenceMatch]

class RatingAnalysisInput(SchemaModel):
    listings: list[ProductListing]
    prior_mean: float = Field(default=4.0, ge=0, le=5)
    prior_weight: int = Field(default=50, ge=0)

class RatingAnalysisOutput(SchemaModel):
    analyses: list[ProductRatingAnalysis]

class ProductRankingInput(SchemaModel):
    products: list[ProcessedProduct]
    unverified_constraint_ids: dict[str, list[str]] = Field(default_factory=dict)
    preference_matches: list[PreferenceMatch] = Field(default_factory=list)
    rating_analyses: list[ProductRatingAnalysis] = Field(default_factory=list)
    usage: list[str] = Field(default_factory=list)
    config: RankingConfig = Field(default_factory=RankingConfig)

class ProductRankingOutput(SchemaModel):
    ranked: list[RankedProduct]
