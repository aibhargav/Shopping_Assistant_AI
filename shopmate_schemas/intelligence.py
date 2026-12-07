"""Product Intelligence agent and four tool contracts."""
from typing import Literal
from pydantic import Field
from .common import SchemaModel, Category, Status, ToolError
from .listings import (ProductListing, ProcessedProduct, ExtractedAttribute,
                       NormalizedSpecifications, ValidationReport, ProductAnalysis)
from .requirements import SearchRequest

class IntelligenceAgentInput(SchemaModel):
    task_id: str
    category: Category
    products: list[ProductListing]
    usage: list[str] = Field(default_factory=list)
    max_concurrency: int = Field(default=4, ge=1, le=16)

class ProductFailure(SchemaModel):
    listing_id: str
    stage: Literal["extract", "normalize", "validate", "analyze"]
    error: ToolError

class IntelligenceAgentOutput(SchemaModel):
    task_id: str
    status: Status
    processed_products: list[ProcessedProduct] = Field(default_factory=list)
    failures: list[ProductFailure] = Field(default_factory=list)
    errors: list[ToolError] = Field(default_factory=list)

class SpecificationExtractionInput(SchemaModel):
    product: ProductListing
    category: Category

class SpecificationExtractionOutput(SchemaModel):
    listing_id: str
    extracted_specs: dict[str, ExtractedAttribute]
    extraction_status: Status
    missing_fields: list[str] = Field(default_factory=list)
    errors: list[ToolError] = Field(default_factory=list)

class SpecificationNormalizationInput(SchemaModel):
    listing_id: str
    category: Category
    extracted_specs: dict[str, ExtractedAttribute]

class SpecificationNormalizationOutput(SchemaModel):
    listing_id: str
    normalized_specs: NormalizedSpecifications
    unmapped_labels: list[str] = Field(default_factory=list)

class ProductValidationInput(SchemaModel):
    listing_id: str
    category: Category
    normalized_specs: NormalizedSpecifications

class ProductValidationOutput(SchemaModel):
    listing_id: str
    validation: ValidationReport

class ProductAnalysisInput(SchemaModel):
    listing_id: str
    category: Category
    normalized_specs: NormalizedSpecifications
    validation: ValidationReport
    usage: list[str] = Field(default_factory=list)

class ProductAnalysisOutput(SchemaModel):
    listing_id: str
    analysis: ProductAnalysis
