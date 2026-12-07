"""Cross-agent contract tests for ShopMate AI schema handoffs.

Run from the project root (the directory containing shopmate_schemas/):
    python -m unittest -v test_shopmate_integration

These tests use deterministic mock agent/tool outputs. They validate schema
compatibility and handoff integrity; they do not call marketplace or LLM APIs.
"""
import unittest
from datetime import datetime, timezone
from pydantic import ValidationError

from shopmate_schemas.common import Money, ToolError
from shopmate_schemas.requirements import (
    Budget, Constraint, ProductPreferences, ProductRequirements, SearchRequest,
)
from shopmate_schemas.listings import (
    ProductListing, ExtractedAttribute, AttributeValue, NormalizedSpecifications,
    ValidationReport, ProcessedProduct, ProductAnalysis, Insight, UsageFit,
)
from shopmate_schemas.discovery import (
    DiscoveryAgentInput, DiscoveryAgentOutput, SearchCoverage, ScreenedOut,
)
from shopmate_schemas.intelligence import (
    IntelligenceAgentInput, IntelligenceAgentOutput, ProductFailure,
    SpecificationExtractionInput, SpecificationExtractionOutput,
    SpecificationNormalizationInput, SpecificationNormalizationOutput,
    ProductValidationInput, ProductValidationOutput,
    ProductAnalysisInput, ProductAnalysisOutput,
)
from shopmate_schemas.recommendation import (
    RecommendationAgentInput, RecommendationAgentOutput, RankingConfig,
    RankedProduct, PreferenceMatch, ProductRatingAnalysis, ConstraintEvaluation,
)
from shopmate_schemas.education import EducationAgentInput, EducationAgentOutput
from shopmate_schemas.supervisor import (
    UserMessage, SupervisorDecision, ExecutionPlan, PlanStep, ResponseContext,
    SupervisorResponse, ProductHighlight, ShortlistItem,
)

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)


def make_search_request():
    return SearchRequest(
        category="laptop",
        requirements=ProductRequirements(
            budget=Budget(max_price=80000),
            constraints=[
                Constraint(
                    constraint_id="ram-min", field="ram_gb", op="gte", value=16,
                ),
                Constraint(
                    constraint_id="os-win", field="operating_system",
                    op="contains", value="Windows 11",
                ),
            ],
            condition=["new"],
        ),
        preferences=ProductPreferences(
            constraints=[
                Constraint(
                    constraint_id="weight-pref", field="weight_kg",
                    op="lte", value=1.8, weight=0.7,
                )
            ],
            preferred_brands=["Lenovo", "ASUS"],
        ),
        usage=["programming", "productivity"],
        marketplaces=["amazon", "flipkart"],
        max_candidates=12,
    )


def make_listing(marketplace="amazon", native_id="B0SHOPMATE01"):
    return ProductListing(
        listing_id=f"{marketplace}:{native_id}",
        marketplace=marketplace,
        native_id=native_id,
        canonical_key="lenovo-ideapad-slim-5-16-512",
        title="Lenovo IdeaPad Slim 5, Ryzen 5, 16GB RAM, 512GB SSD",
        brand="Lenovo",
        model_number="82XF000XIN",
        price=Money(amount=64990, currency="INR"),
        mrp=Money(amount=79990, currency="INR"),
        availability="in_stock",
        condition="new",
        seller="Example Seller",
        product_url="https://example.com/product/lenovo-ideapad",
        raw_specifications={
            "Processor": "AMD Ryzen 5 7530U",
            "RAM": "16 GB DDR4",
            "Storage": "512 GB SSD",
            "Operating System": "Windows 11 Home",
            "Weight": "1.6 kg",
        },
        description="Laptop for programming and productivity.",
        rating=4.3,
        rating_count=125,
        detail_level="detail_fetched",
        retrieved_at=NOW,
    )


def make_processed(listing=None):
    listing = listing or make_listing()
    attrs = {
        "cpu_vendor": AttributeValue(
            value="AMD", source="spec_block", confidence=0.99,
            raw_text="AMD Ryzen 5 7530U",
        ),
        "cpu_family": AttributeValue(
            value="Ryzen", source="spec_block", confidence=0.99,
            raw_text="AMD Ryzen 5 7530U",
        ),
        "cpu_tier": AttributeValue(
            value=5, source="spec_block", confidence=0.99,
            raw_text="AMD Ryzen 5 7530U",
        ),
        "ram_gb": AttributeValue(
            value=16, unit="GB", source="spec_block", confidence=0.99,
            raw_text="16 GB DDR4",
        ),
        "storage_gb": AttributeValue(
            value=512, unit="GB", source="spec_block", confidence=0.98,
            raw_text="512 GB SSD",
        ),
        "operating_system": AttributeValue(
            value="Windows 11 Home", source="spec_block", confidence=0.99,
            raw_text="Windows 11 Home",
        ),
        "weight_kg": AttributeValue(
            value=1.6, unit="kg", source="spec_block", confidence=0.95,
            raw_text="1.6 kg",
        ),
    }
    return ProcessedProduct(
        listing=listing,
        normalized_specs=NormalizedSpecifications(category="laptop", attributes=attrs),
        validation=ValidationReport(status="valid", completeness=1.0),
        analysis=ProductAnalysis(
            strengths=[Insight(
                text="16 GB RAM supports demanding multitasking.",
                evidence_fields=["ram_gb"],
            )],
            limitations=[],
            usage_fit={
                "programming": UsageFit(
                    score=0.88, level="good",
                    rationale="Good memory and processor for development workloads.",
                    evidence_fields=["cpu_family", "ram_gb"],
                )
            },
        ),
        processing_status="success",
    )


def make_ranked(processed=None):
    processed = processed or make_processed()
    return RankedProduct(
        product=processed,
        rank=1,
        score=0.91,
        score_breakdown={
            "usage_fit": 0.88, "preferences": 0.90,
            "rating": 0.86, "value": 0.95,
        },
        eligibility="verified",
        preference_matches=PreferenceMatch(
            listing_id=processed.listing.listing_id,
            evaluations=[
                ConstraintEvaluation(
                    constraint_id="weight-pref", field="weight_kg",
                    verdict="pass", expected=1.8, actual=1.6,
                )
            ],
            matched_count=1, evaluated_count=1, total_preferences=1, score=1.0,
        ),
        rating_analysis=ProductRatingAnalysis(
            listing_id=processed.listing.listing_id,
            average_rating=4.3, rating_count=125, bayesian_score=4.15,
            reliability="medium",
        ),
        reasons=["Meets the stated RAM and operating-system requirements."],
        caveats=["Confirm the exact configuration with the seller."],
    )


class TestSupervisorToDiscoveryHandoff(unittest.TestCase):
    def test_supervisor_decision_and_plan_create_discovery_input(self):
        request = make_search_request()
        decision = SupervisorDecision(
            intent="NEW_SEARCH", category="laptop",
            requirements=request.requirements,
            preferences=request.preferences,
            usage=request.usage,
        )
        user_message = UserMessage(
            message="Find a Ryzen 5 laptop with 16GB RAM under INR 80,000.",
            conversation_id="conversation-1",
        )
        plan = ExecutionPlan(
            task_id="task-1", turn_id="turn-1",
            steps=[
                PlanStep(step_id="s1", agent="discovery", reason="Find matching marketplace listings"),
                PlanStep(step_id="s2", agent="intelligence", reason="Normalize and validate specifications"),
                PlanStep(step_id="s3", agent="recommendation", reason="Filter and rank eligible products"),
            ],
            reason="A new laptop search is required.",
        )
        handoff = DiscoveryAgentInput(
            task_id=plan.task_id, mode="search", search_request=request,
        )
        self.assertEqual(user_message.conversation_id, "conversation-1")
        self.assertEqual(decision.category, handoff.search_request.category)
        self.assertEqual(plan.steps[0].agent, "discovery")
        self.assertEqual(handoff.task_id, plan.task_id)

    def test_discovery_lookup_requires_listing_ids(self):
        with self.assertRaises(ValidationError):
            DiscoveryAgentInput(
                task_id="task-1", mode="lookup", search_request=make_search_request(),
            )


class TestDiscoveryToIntelligenceHandoff(unittest.TestCase):
    def test_discovery_output_products_feed_intelligence_input(self):
        listing = make_listing()
        discovery = DiscoveryAgentOutput(
            task_id="task-1", status="success", search_id="search-1",
            products=[listing], total_found=1,
            screened_out=[],
            coverage=SearchCoverage(
                marketplaces_searched=["amazon", "flipkart"],
                queries_used=["Ryzen 5 laptop 16GB RAM Windows 11"],
                raw_result_count=1, candidate_cap_hit=False,
            ),
            retrieved_at=NOW,
        )
        handoff = IntelligenceAgentInput(
            task_id=discovery.task_id,
            category="laptop",
            products=discovery.products,
            usage=make_search_request().usage,
        )
        self.assertEqual(handoff.products[0].listing_id, listing.listing_id)
        self.assertEqual(handoff.category, make_search_request().category)

    def test_discovery_screened_out_shape_is_preserved(self):
        item = ScreenedOut(
            listing_id="amazon:OUT01", title="Over-budget laptop",
            price=Money(amount=99000), reason="over_budget",
            detail="Exceeds the maximum budget.",
        )
        self.assertEqual(item.reason, "over_budget")


class TestIntelligencePipeline(unittest.TestCase):
    def test_listing_flows_through_extract_normalize_validate_analyze(self):
        listing = make_listing()
        extraction_input = SpecificationExtractionInput(product=listing, category="laptop")
        extracted = {
            "ram_gb": ExtractedAttribute(
                label="RAM", raw_value="16 GB", source="spec_block", confidence=0.99,
            ),
            "operating_system": ExtractedAttribute(
                label="Operating System", raw_value="Windows 11 Home",
                source="spec_block", confidence=0.99,
            ),
        }
        extraction_output = SpecificationExtractionOutput(
            listing_id=extraction_input.product.listing_id,
            extracted_specs=extracted, extraction_status="success",
        )
        normalization_input = SpecificationNormalizationInput(
            listing_id=extraction_output.listing_id,
            category=extraction_input.category,
            extracted_specs=extraction_output.extracted_specs,
        )
        processed = make_processed(listing)
        normalization_output = SpecificationNormalizationOutput(
            listing_id=normalization_input.listing_id,
            normalized_specs=processed.normalized_specs,
        )
        validation_input = ProductValidationInput(
            listing_id=normalization_output.listing_id,
            category=normalization_input.category,
            normalized_specs=normalization_output.normalized_specs,
        )
        validation_output = ProductValidationOutput(
            listing_id=validation_input.listing_id,
            validation=processed.validation,
        )
        analysis_input = ProductAnalysisInput(
            listing_id=validation_output.listing_id,
            category=validation_input.category,
            normalized_specs=normalization_output.normalized_specs,
            validation=validation_output.validation,
            usage=["programming"],
        )
        analysis_output = ProductAnalysisOutput(
            listing_id=analysis_input.listing_id, analysis=processed.analysis,
        )
        self.assertEqual(analysis_output.listing_id, listing.listing_id)
        self.assertEqual(analysis_output.analysis.usage_fit["programming"].score, 0.88)

    def test_known_gap_processed_product_does_not_check_listing_category(self):
        # ProductListing currently has no category field, so ProcessedProduct
        # cannot compare listing category with normalized_specs.category.
        product = make_processed()
        different_category_specs = NormalizedSpecifications(
            category="smartphone", attributes=product.normalized_specs.attributes,
        )
        accepted = ProcessedProduct(
            listing=product.listing, normalized_specs=different_category_specs,
            validation=product.validation, processing_status="success",
        )
        self.assertEqual(accepted.normalized_specs.category, "smartphone")
        self.assertEqual(accepted.listing.title, product.listing.title)

    def test_intelligence_output_can_report_per_product_failure(self):
        failure = ProductFailure(
            listing_id="amazon:FAIL01", stage="extract",
            error=ToolError(code="PARSE_ERROR", message="Unable to parse specifications"),
        )
        output = IntelligenceAgentOutput(
            task_id="task-1", status="partial", processed_products=[make_processed()],
            failures=[failure],
        )
        self.assertEqual(output.failures[0].stage, "extract")
        self.assertEqual(output.processed_products[0].processing_status, "success")


class TestIntelligenceToRecommendationHandoff(unittest.TestCase):
    def test_processed_products_feed_recommendation(self):
        processed = make_processed()
        request = make_search_request()
        intelligence = IntelligenceAgentOutput(
            task_id="task-1", status="success", processed_products=[processed],
        )
        handoff = RecommendationAgentInput(
            task_id=intelligence.task_id, mode="rank", category="laptop",
            requirements=request.requirements, preferences=request.preferences,
            usage=request.usage, products=intelligence.processed_products,
        )
        self.assertEqual(handoff.products[0].listing.listing_id, processed.listing.listing_id)
        self.assertEqual(handoff.requirements.budget.max_price, 80000)

    def test_recommendation_rejects_products_without_matching_task_category_only_by_schema(self):
        # The contract accepts the typed collection; runtime orchestration must
        # enforce category/listing consistency across a batch.
        processed = make_processed()
        handoff = RecommendationAgentInput(
            task_id="task-1", category="smartphone",
            requirements=ProductRequirements(), preferences=ProductPreferences(),
            products=[processed],
        )
        self.assertEqual(handoff.category, "smartphone")
        self.assertEqual(handoff.products[0].normalized_specs.category, "laptop")


class TestRecommendationToSupervisorHandoff(unittest.TestCase):
    def test_ranked_products_can_be_summarized_for_supervisor(self):
        ranked = make_ranked()
        output = RecommendationAgentOutput(
            task_id="task-1", status="success", ranked_products=[ranked],
        )
        context = ResponseContext(
            decision=SupervisorDecision(intent="NEW_SEARCH", category="laptop"),
            recommendation=output,
        )
        response = SupervisorResponse(
            message="Here is the strongest match for your requirements.",
            recommended_listing_ids=[
                item.product.listing.listing_id for item in context.recommendation.ranked_products
            ],
            highlights=[
                ProductHighlight(
                    listing_id=ranked.product.listing.listing_id,
                    rank=ranked.rank,
                    headline=ranked.product.listing.title,
                    reasons=ranked.reasons, caveats=ranked.caveats,
                )
            ],
        )
        self.assertEqual(response.recommended_listing_ids[0], ranked.product.listing.listing_id)
        self.assertEqual(response.highlights[0].rank, 1)

    def test_supervisor_response_can_create_shortlist_item(self):
        ranked = make_ranked()
        shortlist = ShortlistItem(
            index=1,
            listing_id=ranked.product.listing.listing_id,
            canonical_key=ranked.product.listing.canonical_key,
            title=ranked.product.listing.title,
        )
        self.assertEqual(shortlist.listing_id, ranked.product.listing.listing_id)


class TestEducationSideBranch(unittest.TestCase):
    def test_education_input_and_output_contract(self):
        processed = make_processed()
        education_input = EducationAgentInput(
            task_id="task-1",
            question="Explain whether 16GB RAM is suitable for programming.",
            category="laptop",
            product_context=[{
                "listing_id": processed.listing.listing_id,
                "title": processed.listing.title,
                "ram_gb": 16,
            }],
            user_expertise="beginner",
        )
        education_output = EducationAgentOutput(
            task_id=education_input.task_id,
            status="success",
            explanation="16GB RAM is suitable for most development workflows.",
            key_points=["It supports running an IDE and several browser tabs."],
        )
        self.assertEqual(education_output.task_id, education_input.task_id)
        self.assertEqual(len(education_input.product_context), 1)


class TestCrossAgentSerializationAndIntegrity(unittest.TestCase):
    def test_search_request_json_round_trip(self):
        request = make_search_request()
        restored = type(request).model_validate_json(request.model_dump_json())
        self.assertEqual(restored, request)

    def test_processed_product_json_round_trip(self):
        product = make_processed()
        restored = ProcessedProduct.model_validate_json(product.model_dump_json())
        self.assertEqual(restored, product)

    def test_listing_identity_mismatch_is_rejected_at_source(self):
        with self.assertRaises(ValidationError):
            ProductListing(
                listing_id="amazon:wrong-id", marketplace="amazon",
                native_id="right-id", title="Example laptop",
                product_url="https://example.com/item", retrieved_at=NOW,
            )

    def test_recommendation_ranking_config_rejects_weights_not_summing_to_one(self):
        with self.assertRaises(ValidationError):
            RankingConfig(w_usage_fit=0.5, w_preferences=0.2, w_rating=0.2, w_value=0.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
