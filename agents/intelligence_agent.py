"""Intelligence agent: extract, normalize, validate and analyze each listing."""
from __future__ import annotations
import asyncio
from pydantic import ValidationError
from utils.logger import get_logger

logger = get_logger(__name__)
from ._base import MCPBackedAgent
from shopmate_schemas.intelligence import (
    IntelligenceAgentInput, IntelligenceAgentOutput, ProductFailure,
    SpecificationExtractionInput, SpecificationExtractionOutput,
    SpecificationNormalizationInput, SpecificationNormalizationOutput,
    ProductValidationInput, ProductValidationOutput,
    ProductAnalysisInput, ProductAnalysisOutput,
)
from shopmate_schemas.listings import ProcessedProduct
from shopmate_schemas.common import ToolError


class IntelligenceAgent(MCPBackedAgent):
    agent_name = "intelligence"
    TOOL_NAMES = {
        "extract": "extract_product_specifications_tool",
        "normalize": "normalize_product_specifications_tool",
        "validate": "validate_product_data_tool",
        "analyze": "analyze_products_tool",
    }

    async def _process_one(self, listing, category: str, usage: list[str], semaphore):
        async with semaphore:
            stage = "extract"
            try:
                raw = await self.call_tool(self.TOOL_NAMES[stage], SpecificationExtractionInput(
                    product=listing, category=category
                ))
                extracted = SpecificationExtractionOutput.model_validate(raw)
                if extracted.listing_id != listing.listing_id:
                    raise ValueError("Extraction tool returned a mismatched listing_id")

                stage = "normalize"
                raw = await self.call_tool(self.TOOL_NAMES[stage], SpecificationNormalizationInput(
                    listing_id=listing.listing_id, category=category,
                    extracted_specs=extracted.extracted_specs,
                ))
                normalized = SpecificationNormalizationOutput.model_validate(raw)
                if normalized.listing_id != listing.listing_id:
                    raise ValueError("Normalization tool returned a mismatched listing_id")

                stage = "validate"
                raw = await self.call_tool(self.TOOL_NAMES[stage], ProductValidationInput(
                    listing_id=listing.listing_id, category=category,
                    normalized_specs=normalized.normalized_specs,
                ))
                validated = ProductValidationOutput.model_validate(raw)
                if validated.listing_id != listing.listing_id:
                    raise ValueError("Validation tool returned a mismatched listing_id")

                analysis = None
                processing_status = "success"
                if validated.validation.status != "invalid":
                    stage = "analyze"
                    try:
                        raw = await self.call_tool(self.TOOL_NAMES[stage], ProductAnalysisInput(
                            listing_id=listing.listing_id, category=category,
                            normalized_specs=normalized.normalized_specs,
                            validation=validated.validation, usage=usage,
                        ))
                        analyzed = ProductAnalysisOutput.model_validate(raw)
                        if analyzed.listing_id != listing.listing_id:
                            raise ValueError("Analysis tool returned a mismatched listing_id")
                        analysis = analyzed.analysis
                    except Exception as exc:
                        processing_status = "partial"
                        failure = ProductFailure(
                            listing_id=listing.listing_id, stage="analyze",
                            error=ToolError(code="UNKNOWN", message=str(exc), source=self.TOOL_NAMES[stage]),
                        )
                        processed = ProcessedProduct(
                            listing=listing, normalized_specs=normalized.normalized_specs,
                            validation=validated.validation, analysis=None,
                            processing_status="partial",
                        )
                        return processed, failure
                else:
                    processing_status = "partial"

                processed = ProcessedProduct(
                    listing=listing, normalized_specs=normalized.normalized_specs,
                    validation=validated.validation, analysis=analysis,
                    processing_status=processing_status,
                )
                return processed, None
            except Exception as exc:
                failure = ProductFailure(
                    listing_id=listing.listing_id, stage=stage,
                    error=ToolError(code="UNKNOWN", message=f"{type(exc).__name__}: {exc}",
                                    source=self.TOOL_NAMES.get(stage)),
                )
                return None, failure

    async def run(self, input_data: IntelligenceAgentInput | dict) -> IntelligenceAgentOutput:

        logger.info("Intelligence Agent started")
        request = IntelligenceAgentInput.model_validate(input_data)
        semaphore = asyncio.Semaphore(request.max_concurrency)
        results = await asyncio.gather(*[
            self._process_one(product, request.category, request.usage, semaphore)
            for product in request.products
        ])
        processed = [product for product, _ in results if product is not None]
        failures = [failure for _, failure in results if failure is not None]
        if not request.products:
            status = "failed"
        elif failures and not processed:
            status = "failed"
        elif failures or any(x.processing_status == "partial" for x in processed):
            status = "partial"
        else:
            status = "success"

        logger.info("Intelligence Agent completed | status=%s | processed=%d | failures=%d",
                    status, len(processed), len(failures))
        
        return IntelligenceAgentOutput(
            task_id=request.task_id, status=status, processed_products=processed,
            failures=failures,
            errors=[failure.error for failure in failures],
        )
