"""Regression tests for all 11 ShopMate AI MCP tool implementations.

Run from the ShopMate_AI project root:
    python -m pip install -r requirements-mcp.txt
    python -m pip install pytest
    python -m pytest -v test_mcp_tools.py

These tests exercise the Python tool functions directly. The optional MCP
protocol test checks server registration separately when the MCP SDK is installed.
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from shopmate_schemas.common import Money
from shopmate_schemas.requirements import (
    Budget, ProductRequirements, ProductPreferences, SearchRequest, Constraint
)
from shopmate_schemas.listings import (
    ProductListing, ExtractedAttribute, NormalizedSpecifications,
    AttributeValue, ValidationReport, ProductAnalysis, ProcessedProduct
)
from shopmate_schemas.education import KnowledgeItem
from shopmate_schemas.recommendation import (
    RankingConfig, ProductRatingAnalysis
)

from mcp_tools.Discovery_tools import (
    marketplace_product_search, configure_marketplace_provider
)
from mcp_tools.Intelligence_tools import (
    extract_product_specifications, normalize_product_specifications,
    validate_product_data, analyze_products
)
from mcp_tools.Education_tools import (
    retrieve_product_knowledge, compare_technologies
)
from mcp_tools.Recommendation_tools import (
    apply_hard_filters, apply_preference_filters,
    analyze_product_ratings, rank_products
)


NOW = datetime.now(timezone.utc)


def make_listing(
    marketplace: str = "amazon",
    native_id: str = "B0TEST123",
    *,
    title: str = "Lenovo IdeaPad Ryzen 5 Laptop",
    brand: str = "Lenovo",
    price: float = 54999.0,
    availability: str = "in_stock",
    condition: str = "new",
    rating: float = 4.3,
    rating_count: int = 120,
    detail_level: str = "detail_fetched",
    raw_specifications: dict | None = None,
) -> ProductListing:
    return ProductListing(
        listing_id=f"{marketplace}:{native_id}",
        marketplace=marketplace,
        native_id=native_id,
        canonical_key="LENOVO-IDEAPAD-TEST",
        title=title,
        brand=brand,
        model_number="82XX",
        price=Money(amount=price, currency="INR"),
        availability=availability,
        condition=condition,
        product_url=f"https://www.{marketplace}.in/dp/{native_id}",
        raw_specifications=raw_specifications or {
            "RAM": "16 GB",
            "Storage": "512 GB SSD",
            "Processor": "AMD Ryzen 5 7530U",
        },
        description="Laptop with 16 GB RAM and 512 GB SSD.",
        rating=rating,
        rating_count=rating_count,
        detail_level=detail_level,
        retrieved_at=NOW,
    )


def make_processed(listing: ProductListing | None = None) -> ProcessedProduct:
    listing = listing or make_listing()
    return ProcessedProduct(
        listing=listing,
        normalized_specs=NormalizedSpecifications(
            category="laptop",
            attributes={
                "ram_gb": AttributeValue(
                    value=16, unit="GB", source="spec_block",
                    confidence=0.95, raw_text="16 GB"
                )
            },
        ),
        validation=ValidationReport(
            status="valid", issues=[], completeness=1.0
        ),
        analysis=ProductAnalysis(),
        processing_status="success",
    )


def make_search_request() -> SearchRequest:
    return SearchRequest(
        category="laptop",
        requirements=ProductRequirements(
            budget=Budget(max_price=80000, currency="INR"),
            condition=["new"],
        ),
        preferences=ProductPreferences(),
        usage=["work"],
        marketplaces=["amazon", "flipkart"],
    )


class FakeMarketplaceProvider:
    async def search(self, marketplace, search_request, limit, timeout_s):
        return [
            make_listing(
                marketplace=marketplace,
                native_id="SEARCH1" if marketplace == "amazon" else "SEARCH2",
            )
        ]

    async def lookup(self, marketplace, listing_ids, search_request, timeout_s):
        return [
            make_listing(
                marketplace=marketplace,
                native_id=listing_id.split(":", 1)[1],
                detail_level="detail_fetched",
            )
            for listing_id in listing_ids
        ]


class TestDiscoveryTool(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        configure_marketplace_provider(FakeMarketplaceProvider())

    async def test_01_marketplace_search(self):
        result = await marketplace_product_search({
            "mode": "search",
            "search_request": make_search_request(),
            "per_marketplace_limit": 5,
            "timeout_s": 5,
        })
        self.assertEqual(result.status, "success")
        self.assertEqual(len(result.listings), 2)
        self.assertEqual(set(result.per_marketplace_status.values()), {"success"})

    async def test_02_marketplace_lookup(self):
        result = await marketplace_product_search({
            "mode": "lookup",
            "search_request": make_search_request(),
            "listing_ids": ["amazon:B0TEST123"],
        })
        self.assertEqual(result.status, "success")
        self.assertEqual(len(result.listings), 1)
        self.assertEqual(result.listings[0].detail_level, "detail_fetched")


class TestIntelligenceTools(unittest.IsolatedAsyncioTestCase):
    async def test_03_extract_specifications(self):
        result = await extract_product_specifications({
            "product": make_listing(),
            "category": "laptop",
        })
        self.assertEqual(result.listing_id, "amazon:B0TEST123")
        self.assertIn("RAM", result.extracted_specs)
        self.assertGreater(len(result.extracted_specs), 0)

    async def test_04_normalize_specifications_empty_registry_is_safe(self):
        extracted = {
            "RAM": ExtractedAttribute(
                label="RAM", raw_value="16 GB",
                source="spec_block", confidence=0.95
            )
        }
        result = await normalize_product_specifications({
            "listing_id": "amazon:B0TEST123",
            "category": "laptop",
            "extracted_specs": extracted,
        })
        self.assertEqual(result.listing_id, "amazon:B0TEST123")
        self.assertEqual(result.normalized_specs.category, "laptop")
        # The current schema package intentionally has an empty registry.
        self.assertIn("RAM", result.unmapped_labels)

    async def test_05_validate_product_data_without_registry(self):
        result = await validate_product_data({
            "listing_id": "amazon:B0TEST123",
            "category": "laptop",
            "normalized_specs": NormalizedSpecifications(
                category="laptop", attributes={}
            ),
        })
        self.assertEqual(result.validation.status, "partial")
        self.assertTrue(result.validation.notes)

    async def test_06_analyze_product_without_registry(self):
        result = await analyze_products({
            "listing_id": "amazon:B0TEST123",
            "category": "laptop",
            "normalized_specs": NormalizedSpecifications(
                category="laptop", attributes={}
            ),
            "validation": ValidationReport(
                status="partial", issues=[], completeness=0.0
            ),
            "usage": ["work"],
        })
        self.assertEqual(result.listing_id, "amazon:B0TEST123")
        self.assertTrue(result.analysis.limitations)


class TestEducationTools(unittest.IsolatedAsyncioTestCase):
    async def test_07_retrieve_knowledge(self):
        item = {
            "item_id": "cpu-001",
            "topic": "AMD Ryzen 5 processor",
            "summary": "Ryzen 5 processors are mainstream laptop CPUs.",
            "benefits": ["Balanced performance"],
            "limitations": ["Performance varies by generation and power limit"],
            "use_cases": ["Productivity", "Everyday computing"],
            "source_id": "source-cpu-001",
            "published": "2026-01-01",
            "relevance": 0.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "knowledge.jsonl"
            corpus.write_text(json.dumps(item) + "\n", encoding="utf-8")
            with patch.dict(os.environ, {"SHOPMATE_KNOWLEDGE_PATH": str(corpus)}):
                result = await retrieve_product_knowledge({
                    "query": "AMD Ryzen 5 processor",
                    "category": "laptop",
                    "top_k": 3,
                })
        self.assertEqual(result.status, "success")
        self.assertEqual(result.knowledge_items[0].item_id, "cpu-001")
        self.assertTrue(result.sources)

    async def test_08_compare_technologies_with_evidence(self):
        knowledge = [
            KnowledgeItem(
                item_id="cpu-compare",
                topic="AMD Ryzen 5 versus Intel Core i5",
                summary="AMD Ryzen 5 and Intel Core i5 are mainstream CPU families.",
                benefits=["Both serve mainstream laptops"],
                limitations=["Specific model and generation matter"],
                use_cases=["Productivity"],
                source_id="cpu-comparison-source",
                relevance=0.9,
            )
        ]
        result = await compare_technologies({
            "category": "laptop",
            "technology_a": "AMD Ryzen 5",
            "technology_b": "Intel Core i5",
            "comparison_criteria": ["general positioning"],
            "knowledge_items": knowledge,
        })
        self.assertEqual(result.status, "success")
        self.assertEqual(result.rows[0].better, "depends")
        self.assertIn("cpu-comparison-source", result.source_ids)


class TestRecommendationTools(unittest.IsolatedAsyncioTestCase):
    async def test_09_apply_hard_filters(self):
        good = make_processed(make_listing(native_id="GOOD1", price=55000))
        expensive = make_processed(make_listing(native_id="EXP1", price=95000))
        result = await apply_hard_filters({
            "requirements": ProductRequirements(
                budget=Budget(max_price=80000, currency="INR"),
                condition=["new"],
            ),
            "products": [good, expensive],
        })
        self.assertEqual(len(result.eligible), 1)
        self.assertEqual(len(result.rejected), 1)
        self.assertEqual(result.eligible[0].listing.listing_id, "amazon:GOOD1")

    async def test_10_apply_preference_filters(self):
        product = make_processed()
        result = await apply_preference_filters({
            "products": [product],
            "preferences": ProductPreferences(
                preferred_brands=["Lenovo"],
                constraints=[],
            ),
        })
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(result.matches[0].matched_count, 1)
        self.assertEqual(result.matches[0].score, 1.0)

    async def test_11_analyze_product_ratings(self):
        result = await analyze_product_ratings({
            "listings": [make_listing(rating=4.5, rating_count=100)],
            "prior_mean": 4.0,
            "prior_weight": 50,
        })
        analysis = result.analyses[0]
        self.assertEqual(analysis.reliability, "medium")
        self.assertAlmostEqual(analysis.bayesian_score, (50 * 4.0 + 100 * 4.5) / 150)

    async def test_12_rank_products(self):
        product_a = make_processed(make_listing(native_id="RANK1", price=50000))
        product_b = make_processed(make_listing(native_id="RANK2", price=65000))
        prefs = [
            # Preference signal is deliberately omitted here; ranking should
            # still work by renormalizing the available usage/rating/value signals.
        ]
        ratings = [
            ProductRatingAnalysis(
                listing_id="amazon:RANK1", average_rating=4.5,
                rating_count=500, bayesian_score=4.45, reliability="high"
            ),
            ProductRatingAnalysis(
                listing_id="amazon:RANK2", average_rating=4.0,
                rating_count=100, bayesian_score=4.0, reliability="medium"
            ),
        ]
        result = await rank_products({
            "products": [product_a, product_b],
            "rating_analyses": ratings,
            "usage": [],
            "config": RankingConfig(top_k=2),
        })
        self.assertEqual(len(result.ranked), 2)
        self.assertEqual([x.rank for x in result.ranked], [1, 2])
        self.assertTrue(all(x.score == x.score for x in result.ranked))


class TestMCPServerRegistration(unittest.TestCase):
    def test_13_server_module_imports_and_registers(self):
        try:
            import mcp_server
        except (ImportError, RuntimeError) as exc:
            self.skipTest(f"MCP SDK not installed or server dependencies unavailable: {exc}")
        self.assertIsNotNone(mcp_server.mcp)
        # FastMCP stores decorated tools in its tool manager. The method name
        # differs across SDK releases, so support the common public variants.
        manager = getattr(mcp_server.mcp, "_tool_manager", None)
        self.assertIsNotNone(manager, "FastMCP tool manager was not found")
        listed = manager.list_tools()
        names = {tool.name for tool in listed}
        expected = {
            "marketplace_product_search_tool",
            "extract_product_specifications_tool",
            "normalize_product_specifications_tool",
            "validate_product_data_tool",
            "analyze_products_tool",
            "retrieve_product_knowledge_tool",
            "compare_technologies_tool",
            "apply_hard_filters_tool",
            "apply_preference_filters_tool",
            "analyze_product_ratings_tool",
            "rank_products_tool",
        }
        self.assertEqual(names, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
