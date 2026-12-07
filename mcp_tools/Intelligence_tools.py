"""Four deterministic/grounded product-intelligence MCP tools."""
from __future__ import annotations
import logging

from shopmate_schemas.intelligence import (
    SpecificationExtractionInput, SpecificationExtractionOutput,
    SpecificationNormalizationInput, SpecificationNormalizationOutput,
    ProductValidationInput, ProductValidationOutput,
    ProductAnalysisInput, ProductAnalysisOutput,
)
from utils.logger import get_logger

logger = get_logger(__name__)
logger.setLevel(logging.DEBUG)

from ._shared import (
    extract_rule_based, normalize_extracted, validate_normalized,
    analyze_normalized, required_fields, registry_for,
)

async def extract_product_specifications(input_data: SpecificationExtractionInput | dict) -> SpecificationExtractionOutput:
    logger.info("Product specification extraction invoked")
    try:
        data = SpecificationExtractionInput.model_validate(input_data)
        logger.debug(
            "Extraction input validated: listing_id=%s category=%r",
            data.product.listing_id,
            data.category,
        )
        extracted = extract_rule_based(data.product, data.category)
        required = required_fields(data.category)
        present = set(extracted)
        missing = [field for field in required if field not in present]
        status = (
            "success"
            if extracted and not missing
            else "partial"
            if extracted
            else "failed"
        )
        logger.debug(
            "Specification extraction: listing_id=%s extracted=%d "
            "required=%d missing=%d status=%s",
            data.product.listing_id,
            len(extracted),
            len(required),
            len(missing),
            status,
        )
        # No LLM fallback is silently invoked. It can be added as an explicitly configured adapter.
        output = SpecificationExtractionOutput(
            listing_id=data.product.listing_id,
            extracted_specs=extracted,
            extraction_status=status,
            missing_fields=missing,
        )
        logger.info(
            "Product specification extraction completed | listing_id=%s "
            "| status=%s | extracted=%d",
            output.listing_id,
            output.extraction_status,
            len(output.extracted_specs),
        )
        return output
    except Exception:
        logger.exception("Product specification extraction failed")
        raise

async def normalize_product_specifications(input_data: SpecificationNormalizationInput | dict) -> SpecificationNormalizationOutput:
    logger.info("Product specification normalization invoked")
    try:
        data = SpecificationNormalizationInput.model_validate(input_data)
        logger.debug(
            "Normalization input validated: listing_id=%s category=%r extracted=%d",
            data.listing_id,
            data.category,
            len(data.extracted_specs),
        )
        normalized, unmapped = normalize_extracted(data.category, data.extracted_specs)
        logger.debug(
            "Specification normalization completed: listing_id=%s "
            "normalized=%d unmapped=%d conflicts=%d",
            data.listing_id,
            len(normalized.attributes),
            len(unmapped),
            len(normalized.conflicts),
        )
        return SpecificationNormalizationOutput(
            listing_id=data.listing_id,
            normalized_specs=normalized,
            unmapped_labels=unmapped,
        )
    except Exception:
        logger.exception("Product specification normalization failed")
        raise

async def validate_product_data(input_data: ProductValidationInput | dict) -> ProductValidationOutput:
    logger.info("Product data validation invoked")
    try:
        data = ProductValidationInput.model_validate(input_data)
        logger.debug(
            "Validation input: listing_id=%s category=%r normalized=%d",
            data.listing_id,
            data.category,
            len(data.normalized_specs.attributes),
        )
        report = validate_normalized(data.category, data.normalized_specs)
        logger.info(
            "Product data validation completed | listing_id=%s | status=%s "
            "| completeness=%.3f | issues=%d",
            data.listing_id,
            report.status,
            report.completeness,
            len(report.issues),
        )
        return ProductValidationOutput(listing_id=data.listing_id, validation=report)
    except Exception:
        logger.exception("Product data validation failed")
        raise

async def analyze_products(input_data: ProductAnalysisInput | dict) -> ProductAnalysisOutput:
    logger.info("Product analysis invoked")
    try:
        data = ProductAnalysisInput.model_validate(input_data)
        logger.debug(
            "Analysis input: listing_id=%s category=%r usage=%s "
            "normalized=%d validation_status=%s",
            data.listing_id,
            data.category,
            data.usage,
            len(data.normalized_specs.attributes),
            data.validation.status,
        )
        analysis = analyze_normalized(
            data.category,
            data.normalized_specs,
            data.validation,
            data.usage,
        )
        logger.info(
            "Product analysis completed | listing_id=%s | strengths=%d "
            "| limitations=%d | usage_fits=%d",
            data.listing_id,
            len(analysis.strengths),
            len(analysis.limitations),
            len(analysis.usage_fit),
        )
        return ProductAnalysisOutput(listing_id=data.listing_id, analysis=analysis)
    except Exception:
        logger.exception("Product analysis failed")
        raise
