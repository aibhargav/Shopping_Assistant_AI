"""Four deterministic/grounded product-intelligence MCP tools."""
from __future__ import annotations
from shopmate_schemas.intelligence import (
    SpecificationExtractionInput, SpecificationExtractionOutput,
    SpecificationNormalizationInput, SpecificationNormalizationOutput,
    ProductValidationInput, ProductValidationOutput,
    ProductAnalysisInput, ProductAnalysisOutput,
)
from ._shared import (
    extract_rule_based, normalize_extracted, validate_normalized,
    analyze_normalized, required_fields, registry_for,
)

async def extract_product_specifications(input_data: SpecificationExtractionInput | dict) -> SpecificationExtractionOutput:
    data = SpecificationExtractionInput.model_validate(input_data)
    extracted = extract_rule_based(data.product, data.category)
    required = required_fields(data.category)
    present = set(extracted)
    missing = [field for field in required if field not in present]
    # No LLM fallback is silently invoked. It can be added as an explicitly configured adapter.
    return SpecificationExtractionOutput(
        listing_id=data.product.listing_id, extracted_specs=extracted,
        extraction_status="success" if extracted and not missing else "partial" if extracted else "failed",
        missing_fields=missing
    )

async def normalize_product_specifications(input_data: SpecificationNormalizationInput | dict) -> SpecificationNormalizationOutput:
    data = SpecificationNormalizationInput.model_validate(input_data)
    normalized, unmapped = normalize_extracted(data.category, data.extracted_specs)
    return SpecificationNormalizationOutput(
        listing_id=data.listing_id, normalized_specs=normalized, unmapped_labels=unmapped
    )

async def validate_product_data(input_data: ProductValidationInput | dict) -> ProductValidationOutput:
    data = ProductValidationInput.model_validate(input_data)
    report = validate_normalized(data.category, data.normalized_specs)
    return ProductValidationOutput(listing_id=data.listing_id, validation=report)

async def analyze_products(input_data: ProductAnalysisInput | dict) -> ProductAnalysisOutput:
    data = ProductAnalysisInput.model_validate(input_data)
    analysis = analyze_normalized(data.category, data.normalized_specs, data.validation, data.usage)
    return ProductAnalysisOutput(listing_id=data.listing_id, analysis=analysis)
