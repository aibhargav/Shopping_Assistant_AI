"""Single consolidated test suite for all ShopMate AI Pydantic schemas.

Place this file in the project root (next to the shopmate_schemas package).

Run:
    python -m unittest -v test_all_schemas

This suite checks:
1. All schema modules import successfully.
2. Every Pydantic model inherits the shared strict SchemaModel.
3. Every Pydantic model rejects unexpected fields.
4. Critical cross-schema contracts and validators.
5. Dynamic category models enforce category-specific fields.

Note: ShopMateState and related state records are TypedDict contracts, not
Pydantic models. They are import-checked here; they are not treated as
BaseModel classes.
"""
from __future__ import annotations

import importlib
import inspect
import importlib.util
import unittest
from datetime import datetime, timezone
from typing import get_type_hints

from pydantic import BaseModel, ValidationError

from shopmate_schemas.common import (
    SchemaModel, Money, ToolError, SourceRef,
)
from shopmate_schemas.requirements import (
    Constraint, Budget, ProductRequirements, ProductPreferences, SearchRequest,
)
from shopmate_schemas.catalog import (
    FieldDef, UsageProfile, CategorySpec, create_category_model,
    validate_category_registry,
)
from shopmate_schemas.listings import (
    VariantRef, ProductListing, ExtractedAttribute, AttributeValue,
    NormalizedSpecifications, ValidationIssue, ValidationReport, Insight,
    UsageFit, ProductAnalysis, ProcessedProduct,
)
from shopmate_schemas.discovery import (
    DiscoveryAgentInput, DiscoveryAgentOutput, ScreenedOut, SearchCoverage,
    MarketplaceSearchInput, MarketplaceSearchOutput,
)
from shopmate_schemas.intelligence import (
    IntelligenceAgentInput, ProductFailure, IntelligenceAgentOutput,
    SpecificationExtractionInput, SpecificationExtractionOutput,
    SpecificationNormalizationInput, SpecificationNormalizationOutput,
    ProductValidationInput, ProductValidationOutput,
    ProductAnalysisInput, ProductAnalysisOutput,
)
from shopmate_schemas.education import (
    KnowledgeItem, KnowledgeRetrievalInput, KnowledgeRetrievalOutput,
    ComparisonRow, TechnologyComparisonInput, TechnologyComparisonOutput,
    EducationAgentInput, EducationAgentOutput,
)
from shopmate_schemas.recommendation import (
    ConstraintEvaluation, UnverifiedProduct, RejectedProduct, RankingConfig,
    PreferenceMatch, ProductRatingAnalysis, RankedProduct, RelaxationSuggestion,
    RecommendationAgentInput, RecommendationAgentOutput, HardFilterInput,
    HardFilterOutput, PreferenceFilterInput, PreferenceFilterOutput,
    RatingAnalysisInput, RatingAnalysisOutput, ProductRankingInput,
    ProductRankingOutput,
)
from shopmate_schemas.supervisor import (
    UserMessage, ProductReference, ShortlistItem, SupervisorContext,
    SupervisorDecision, PlanStep, ExecutionPlan, ProductHighlight,
    SupervisorResponse, ResponseContext,
)

MODULE_NAMES = (
    "common", "requirements", "catalog", "listings", "discovery",
    "intelligence", "education", "recommendation", "supervisor", "state",
)

PYDANTIC_MODELS = (
    Money, ToolError, SourceRef,
    Constraint, Budget, ProductRequirements, ProductPreferences, SearchRequest,
    FieldDef, UsageProfile, CategorySpec,
    VariantRef, ProductListing, ExtractedAttribute, AttributeValue,
    NormalizedSpecifications, ValidationIssue, ValidationReport, Insight,
    UsageFit, ProductAnalysis, ProcessedProduct,
    DiscoveryAgentInput, DiscoveryAgentOutput, ScreenedOut, SearchCoverage,
    MarketplaceSearchInput, MarketplaceSearchOutput,
    IntelligenceAgentInput, ProductFailure, IntelligenceAgentOutput,
    SpecificationExtractionInput, SpecificationExtractionOutput,
    SpecificationNormalizationInput, SpecificationNormalizationOutput,
    ProductValidationInput, ProductValidationOutput,
    ProductAnalysisInput, ProductAnalysisOutput,
    KnowledgeItem, KnowledgeRetrievalInput, KnowledgeRetrievalOutput,
    ComparisonRow, TechnologyComparisonInput, TechnologyComparisonOutput,
    EducationAgentInput, EducationAgentOutput,
    ConstraintEvaluation, UnverifiedProduct, RejectedProduct, RankingConfig,
    PreferenceMatch, ProductRatingAnalysis, RankedProduct, RelaxationSuggestion,
    RecommendationAgentInput, RecommendationAgentOutput, HardFilterInput,
    HardFilterOutput, PreferenceFilterInput, PreferenceFilterOutput,
    RatingAnalysisInput, RatingAnalysisOutput, ProductRankingInput,
    ProductRankingOutput,
    UserMessage, ProductReference, ShortlistItem, SupervisorContext,
    SupervisorDecision, PlanStep, ExecutionPlan, ProductHighlight,
    SupervisorResponse, ResponseContext,
)

NOW = datetime.now(timezone.utc).replace(microsecond=0)

def valid_listing_payload():
    return {
        "listing_id": "amazon:B0TEST123",
        "marketplace": "amazon",
        "native_id": "B0TEST123",
        "title": "Test Laptop 16GB RAM",
        "product_url": "https://www.amazon.in/dp/B0TEST123",
        "retrieved_at": NOW.isoformat(),
        "price": {"amount": 54999, "currency": "INR"},
        "availability": "in_stock",
        "condition": "new",
    }

def valid_search_request():
    return SearchRequest(
        category="laptop",
        requirements=ProductRequirements(
            budget=Budget(max_price=60000),
            constraints=[
                Constraint(
                    constraint_id="c1", field="ram_gb",
                    op="gte", value=16, unit="GB",
                )
            ],
        ),
        preferences=ProductPreferences(),
        usage=["programming"],
    )

def valid_processed_product():
    listing = ProductListing.model_validate(valid_listing_payload())
    normalized = NormalizedSpecifications(
        category="laptop",
        attributes={
            "ram_gb": AttributeValue(
                value=16, unit="GB", source="spec_block", confidence=0.99
            )
        },
    )
    report = ValidationReport(status="partial", completeness=0.5)
    return ProcessedProduct(
        listing=listing,
        normalized_specs=normalized,
        validation=report,
        processing_status="partial",
    )


class TestModuleImports(unittest.TestCase):
    def test_all_schema_modules_import(self):
        for module_name in MODULE_NAMES:
            with self.subTest(module=module_name):
                if module_name == "state" and importlib.util.find_spec("langchain_core") is None:
                    self.skipTest(
                        "state.py requires langchain-core; install project dependencies to run this check"
                    )
                importlib.import_module(f"shopmate_schemas.{module_name}")

    def test_state_contracts_import(self):
        if importlib.util.find_spec("langchain_core") is None:
            self.skipTest(
                "state.py requires langchain-core; install project dependencies to run this check"
            )
        state = importlib.import_module("shopmate_schemas.state")
        self.assertTrue(hasattr(state, "ShopMateState"))
        self.assertTrue(hasattr(state, "ArtifactStore"))
        self.assertTrue(hasattr(state, "SearchSnapshot"))


class TestEveryPydanticModel(unittest.TestCase):
    def test_all_declared_models_are_shared_schema_models(self):
        for model in PYDANTIC_MODELS:
            with self.subTest(model=model.__name__):
                self.assertTrue(issubclass(model, SchemaModel))

    def test_all_models_forbid_extra_fields(self):
        for model in PYDANTIC_MODELS:
            with self.subTest(model=model.__name__):
                self.assertEqual(model.model_config.get("extra"), "forbid")

    def test_all_models_validate_assignment(self):
        for model in PYDANTIC_MODELS:
            with self.subTest(model=model.__name__):
                self.assertTrue(model.model_config.get("validate_assignment"))

    def test_model_field_definitions_are_resolvable(self):
        for model in PYDANTIC_MODELS:
            with self.subTest(model=model.__name__):
                self.assertTrue(model.model_fields)


class TestCommonSchemas(unittest.TestCase):
    def test_money_defaults_to_inr(self):
        self.assertEqual(Money(amount=100).currency, "INR")

    def test_money_rejects_negative_amount(self):
        with self.assertRaises(ValidationError):
            Money(amount=-1)

    def test_money_rejects_invalid_currency(self):
        with self.assertRaises(ValidationError):
            Money(amount=100, currency="inr")

    def test_tool_error_rejects_unknown_code(self):
        with self.assertRaises(ValidationError):
            ToolError(code="BAD_CODE", message="Failure")

    def test_source_ref_rejects_invalid_url(self):
        with self.assertRaises(ValidationError):
            SourceRef(source_id="s1", title="Source", url="not-a-url")


class TestRequirementsSchemas(unittest.TestCase):
    def test_valid_search_request(self):
        request = valid_search_request()
        self.assertEqual(request.category, "laptop")
        self.assertEqual(request.requirements.budget.max_price, 60000)

    def test_numeric_comparison_requires_number(self):
        with self.assertRaises(ValidationError):
            Constraint(constraint_id="c1", field="ram_gb", op="gte", value="16")

    def test_in_operator_requires_list(self):
        with self.assertRaises(ValidationError):
            Constraint(constraint_id="c1", field="os", op="in", value="Windows")

    def test_budget_min_cannot_exceed_max(self):
        with self.assertRaises(ValidationError):
            Budget(min_price=70000, max_price=60000)

    def test_brand_cannot_be_included_and_excluded(self):
        with self.assertRaises(ValidationError):
            ProductRequirements(
                brands_include=["Dell"], brands_exclude=["dell"]
            )

    def test_search_request_rejects_duplicate_hard_soft_ids(self):
        with self.assertRaises(ValidationError):
            SearchRequest(
                category="laptop",
                requirements=ProductRequirements(
                    constraints=[Constraint(
                        constraint_id="c1", field="ram_gb", op="gte", value=16
                    )]
                ),
                preferences=ProductPreferences(
                    constraints=[Constraint(
                        constraint_id="c1", field="weight_kg", op="lte", value=2.0
                    )]
                ),
            )

    def test_search_request_rejects_duplicate_usage_names(self):
        with self.assertRaises(ValidationError):
            SearchRequest(
                category="laptop",
                requirements=ProductRequirements(),
                usage=["programming", "Programming"],
            )


class TestCatalogSchemas(unittest.TestCase):
    def test_enum_field_requires_enum_values(self):
        with self.assertRaises(ValidationError):
            FieldDef(name="os", dtype="enum")

    def test_usage_weights_must_sum_to_one(self):
        with self.assertRaises(ValidationError):
            UsageProfile(name="programming", field_weights={"ram_gb": 0.8})

    def test_category_rejects_unknown_required_field(self):
        with self.assertRaises(ValidationError):
            CategorySpec(
                category="laptop",
                fields={"ram_gb": FieldDef(name="ram_gb", dtype="int")},
                required_fields=["cpu_model"],
                usage_profiles={},
            )

    def test_dynamic_model_is_category_specific(self):
        registry = {
            "laptop": CategorySpec(
                category="laptop",
                fields={
                    "ram_gb": FieldDef(
                        name="ram_gb", dtype="int", valid_range=(1, 128)
                    ),
                    "os": FieldDef(
                        name="os", dtype="enum",
                        enum_values=["Windows", "Linux"],
                    ),
                },
                required_fields=["ram_gb"],
                usage_profiles={},
            )
        }
        model = create_category_model("laptop", registry=registry)
        self.assertEqual(model(ram_gb=16, os="Windows").ram_gb, 16)
        with self.assertRaises(ValidationError):
            model(ram_gb=16, soc="Snapdragon")
        with self.assertRaises(ValidationError):
            model(ram_gb=16, os="Android")

    def test_empty_registry_is_explicitly_allowed_until_populated(self):
        validate_category_registry({})


class TestListingAndIntelligenceSchemas(unittest.TestCase):
    def test_valid_product_listing(self):
        listing = ProductListing.model_validate(valid_listing_payload())
        self.assertEqual(listing.listing_id, "amazon:B0TEST123")

    def test_listing_id_must_match_marketplace_and_native_id(self):
        payload = valid_listing_payload()
        payload["listing_id"] = "flipkart:B0TEST123"
        with self.assertRaises(ValidationError):
            ProductListing.model_validate(payload)

    def test_listing_rating_cannot_exceed_five(self):
        payload = valid_listing_payload()
        payload["rating"] = 5.5
        with self.assertRaises(ValidationError):
            ProductListing.model_validate(payload)

    def test_normalized_conflict_cannot_be_empty(self):
        with self.assertRaises(ValidationError):
            NormalizedSpecifications(
                category="laptop", attributes={}, conflicts={"ram_gb": []}
            )

    def test_validation_completeness_bounds(self):
        with self.assertRaises(ValidationError):
            ValidationReport(status="valid", completeness=1.2)

    def test_processed_product_nested_models_validate(self):
        product = valid_processed_product()
        self.assertEqual(product.normalized_specs.category, "laptop")
        self.assertEqual(product.processing_status, "partial")

    def test_intelligence_agent_concurrency_bounds(self):
        with self.assertRaises(ValidationError):
            IntelligenceAgentInput(
                task_id="t1", category="laptop", products=[], max_concurrency=0
            )


class TestDiscoverySchemas(unittest.TestCase):
    def test_lookup_requires_listing_ids(self):
        with self.assertRaises(ValidationError):
            DiscoveryAgentInput(
                task_id="t1", mode="lookup", search_request=valid_search_request()
            )

    def test_search_mode_accepts_empty_listing_ids(self):
        item = DiscoveryAgentInput(
            task_id="t1", search_request=valid_search_request()
        )
        self.assertEqual(item.mode, "search")

    def test_marketplace_limit_bounds(self):
        with self.assertRaises(ValidationError):
            MarketplaceSearchInput(
                mode="search",
                search_request=valid_search_request(),
                per_marketplace_limit=100,
            )


class TestEducationSchemas(unittest.TestCase):
    def test_knowledge_relevance_bounds(self):
        with self.assertRaises(ValidationError):
            KnowledgeItem(
                item_id="k1", topic="RAM", summary="Memory",
                source_id="s1", relevance=1.5,
            )

    def test_comparison_better_enum(self):
        with self.assertRaises(ValidationError):
            ComparisonRow(
                criterion="battery", a="10h", b="8h", better="both"
            )

    def test_education_context_max_length(self):
        with self.assertRaises(ValidationError):
            EducationAgentInput(
                task_id="t1", question="Explain RAM",
                product_context=[{}, {}, {}, {}, {}, {}],
            )


class TestRecommendationSchemas(unittest.TestCase):
    def test_ranking_weights_must_sum_to_one(self):
        with self.assertRaises(ValidationError):
            RankingConfig(
                w_usage_fit=0.5, w_preferences=0.5,
                w_rating=0.5, w_value=0.5,
            )

    def test_preference_match_counts_are_consistent(self):
        with self.assertRaises(ValidationError):
            PreferenceMatch(
                listing_id="amazon:x", evaluations=[],
                matched_count=2, evaluated_count=1,
                total_preferences=1, score=1.0,
            )

    def test_recommendation_input_accepts_nested_contracts(self):
        item = RecommendationAgentInput(
            task_id="t1", category="laptop",
            requirements=ProductRequirements(),
            preferences=ProductPreferences(),
            products=[valid_processed_product()],
        )
        self.assertEqual(len(item.products), 1)

    def test_hard_filter_threshold_bounds(self):
        with self.assertRaises(ValidationError):
            HardFilterInput(
                requirements=ProductRequirements(),
                products=[],
                min_attribute_confidence=1.5,
            )


class TestSupervisorSchemas(unittest.TestCase):
    def test_user_message_requires_nonempty_values(self):
        with self.assertRaises(ValidationError):
            UserMessage(message="", conversation_id="c1")

    def test_supervisor_clarification_consistency(self):
        with self.assertRaises(ValidationError):
            SupervisorDecision(
                intent="NEW_SEARCH",
                requires_clarification=True,
            )

    def test_execution_plan_has_typed_steps(self):
        plan = ExecutionPlan(
            task_id="t1", turn_id="turn1",
            steps=[PlanStep(step_id="s1", agent="discovery", reason="Search")],
            reason="New search",
        )
        self.assertEqual(plan.steps[0].agent, "discovery")

    def test_response_context_accepts_decision(self):
        context = ResponseContext(
            decision=SupervisorDecision(intent="GENERAL_QUERY")
        )
        self.assertEqual(context.decision.intent, "GENERAL_QUERY")


if __name__ == "__main__":
    unittest.main(verbosity=2)
