"""Marketplace listing and normalized product data contracts."""
from datetime import datetime
from typing import Literal
from pydantic import Field, HttpUrl, field_validator, model_validator
from .common import SchemaModel, Marketplace, Category, AttrSource, Status, Money

class VariantRef(SchemaModel):
    native_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    price: Money | None = None

class ProductListing(SchemaModel):
    listing_id: str = Field(min_length=1)
    marketplace: Marketplace
    native_id: str = Field(min_length=1)
    canonical_key: str | None = None
    title: str = Field(min_length=1)
    brand: str | None = None
    model_number: str | None = None
    price: Money | None = None
    mrp: Money | None = None
    availability: Literal["in_stock", "out_of_stock", "unknown"] = "unknown"
    condition: Literal["new", "refurbished", "used", "unknown"] = "unknown"
    seller: str | None = None
    product_url: HttpUrl
    image_url: HttpUrl | None = None
    raw_specifications: dict[str, str] = Field(default_factory=dict)
    description: str | None = None
    rating: float | None = Field(default=None, ge=0, le=5, allow_inf_nan=False)
    rating_count: int | None = Field(default=None, ge=0)
    variants: list[VariantRef] = Field(default_factory=list)
    detail_level: Literal["search_only", "detail_fetched"] = "search_only"
    retrieved_at: datetime

    @model_validator(mode="after")
    def identity_consistency(self):
        expected = f"{self.marketplace}:{self.native_id}"
        if self.listing_id != expected:
            raise ValueError(f"listing_id must be '{expected}'")
        if self.mrp and self.price and self.mrp.currency != self.price.currency:
            raise ValueError("mrp and price must use the same currency")
        return self

class ExtractedAttribute(SchemaModel):
    label: str = Field(min_length=1)
    raw_value: str = Field(min_length=1)
    source: AttrSource
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)

class AttributeValue(SchemaModel):
    value: bool | int | float | str | list[str] | None
    unit: str | None = None
    source: AttrSource
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    raw_text: str | None = None

class NormalizedSpecifications(SchemaModel):
    category: Category
    attributes: dict[str, AttributeValue]
    conflicts: dict[str, list[AttributeValue]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def conflicts_have_values(self):
        if any(not values for values in self.conflicts.values()):
            raise ValueError("Each conflict entry must contain at least one candidate")
        return self

class ValidationIssue(SchemaModel):
    field: str = Field(min_length=1)
    kind: Literal["missing", "invalid", "conflict"]
    detail: str = Field(min_length=1)

class ValidationReport(SchemaModel):
    status: Literal["valid", "partial", "invalid"]
    issues: list[ValidationIssue] = Field(default_factory=list)
    completeness: float = Field(ge=0, le=1, allow_inf_nan=False)
    notes: list[str] = Field(default_factory=list)

class Insight(SchemaModel):
    text: str = Field(min_length=1)
    evidence_fields: list[str]

class UsageFit(SchemaModel):
    score: float = Field(ge=0, le=1, allow_inf_nan=False)
    level: Literal["excellent", "good", "adequate", "poor", "unknown"]
    rationale: str
    evidence_fields: list[str] = Field(default_factory=list)

class ProductAnalysis(SchemaModel):
    strengths: list[Insight] = Field(default_factory=list)
    limitations: list[Insight] = Field(default_factory=list)
    usage_fit: dict[str, UsageFit] = Field(default_factory=dict)
    evidence_notes: list[str] = Field(default_factory=list)

class ProcessedProduct(SchemaModel):
    listing: ProductListing
    normalized_specs: NormalizedSpecifications
    validation: ValidationReport
    analysis: ProductAnalysis | None = None
    processing_status: Status

    @model_validator(mode="after")
    def category_matches(self):
        if self.normalized_specs.category not in {"laptop", "smartphone", "tablet"}:
            raise ValueError("Unsupported normalized category")
        return self
