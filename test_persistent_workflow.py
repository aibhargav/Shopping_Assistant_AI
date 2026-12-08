"""Persistent multi-turn LangGraph tests using mocked LLM and specialist agents.

Run from the project root:
    python -m unittest -v test_persistent_workflow.py

These tests do not call real LLM APIs, MCP tools, Amazon, or Flipkart.
"""
from __future__ import annotations

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from graph.workflow import ShopMateWorkflow
from shopmate_schemas.common import Money
from shopmate_schemas.supervisor import SupervisorDecision
from shopmate_schemas.requirements import ProductRequirements, Budget
from shopmate_schemas.discovery import (
    DiscoveryAgentOutput, SearchCoverage,
)
from shopmate_schemas.intelligence import IntelligenceAgentOutput
from shopmate_schemas.listings import (
    ProductListing, ProcessedProduct, NormalizedSpecifications,
    ValidationReport,
)
from shopmate_schemas.education import EducationAgentOutput
from shopmate_schemas.recommendation import RecommendationAgentOutput


class FakeStructuredDecisionModel:
    """Small deterministic stand-in for the Supervisor's structured LLM."""

    def __init__(self):
        self.active_category = {}

    async def ainvoke(self, prompt: str):
        message = prompt.split("Current message:", 1)[-1].strip().lower()

        if "explain" in message or "processor" in message or "display" in message:
            category = "smartphone" if "smartphone" in prompt.lower() else "laptop"
            # The active search category is included in the supervisor prompt.
            if "active search:" in prompt.lower():
                active_text = prompt.lower().split("active search:", 1)[-1].split("shortlist:", 1)[0]
                if "smartphone" in active_text:
                    category = "smartphone"
                elif "tablet" in active_text:
                    category = "tablet"
            return SupervisorDecision(
                intent="PRODUCT_EDUCATION",
                category=category,
                education_question=message,
            )

        if "smartphone" in message or "phone" in message:
            category = "smartphone"
        elif "tablet" in message:
            category = "tablet"
        else:
            category = "laptop"

        return SupervisorDecision(
            intent="NEW_SEARCH",
            category=category,
            requirements=ProductRequirements(
                budget=Budget(max_price=80000 if category == "laptop" else 30000)
            ),
        )


class FakeSupervisorLLM:
    def with_structured_output(self, schema):
        return FakeStructuredDecisionModel()


class FakeDiscoveryAgent:
    def __init__(self):
        self.calls = []

    async def run(self, request):
        self.calls.append(request)
        category = request.search_request.category
        native_id = f"{category}-model-{len(self.calls)}"
        listing = ProductListing(
            listing_id=f"amazon:{native_id}",
            marketplace="amazon",
            native_id=native_id,
            title=f"Example {category.title()} {len(self.calls)}",
            price=Money(amount=65000 if category == "laptop" else 25000),
            product_url=f"https://example.com/{native_id}",
            description=f"Example {category} listing with product specifications.",
            retrieved_at=datetime.now(timezone.utc),
        )
        return DiscoveryAgentOutput(
            task_id=request.task_id,
            status="success",
            search_id=f"search-{len(self.calls)}",
            products=[listing],
            total_found=1,
            coverage=SearchCoverage(
                marketplaces_searched=request.search_request.marketplaces,
                queries_used=[category],
                price_cap_applied=request.search_request.requirements.budget.max_price,
                brand_filter_applied=[],
                raw_result_count=1,
                candidate_cap_hit=False,
            ),
            retrieved_at=datetime.now(timezone.utc),
        )


class FakeIntelligenceAgent:
    def __init__(self):
        self.calls = []

    async def run(self, request):
        self.calls.append(request)
        processed = []
        for listing in request.products:
            processed.append(
                ProcessedProduct(
                    listing=listing,
                    normalized_specs=NormalizedSpecifications(
                        category=request.category,
                        attributes={},
                    ),
                    validation=ValidationReport(
                        status="partial",
                        issues=[],
                        completeness=0.0,
                        notes=["Mock test product; no specs extracted."],
                    ),
                    analysis=None,
                    processing_status="partial",
                )
            )
        return IntelligenceAgentOutput(
            task_id=request.task_id,
            status="success" if processed else "failed",
            processed_products=processed,
        )


class FakeEducationAgent:
    def __init__(self):
        self.calls = []

    async def run(self, request):
        self.calls.append(request)
        return EducationAgentOutput(
            task_id=request.task_id,
            status="success",
            explanation="Mock explanation based on the supplied product context.",
        )


class FakeRecommendationAgent:
    def __init__(self):
        self.calls = []

    async def run(self, request):
        self.calls.append(request)
        return RecommendationAgentOutput(
            task_id=request.task_id,
            status="success",
            ranked_products=[],
        )


class PersistentWorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.discovery = FakeDiscoveryAgent()
        self.intelligence = FakeIntelligenceAgent()
        self.education = FakeEducationAgent()
        self.recommendation = FakeRecommendationAgent()

        # One workflow instance/checkpointer is shared across turns.
        self.workflow = ShopMateWorkflow(
            supervisor_llm=FakeSupervisorLLM(),
            discovery_agent=self.discovery,
            intelligence_agent=self.intelligence,
            education_agent=self.education,
            recommendation_agent=self.recommendation,
        )

    async def test_followup_education_reuses_previous_product_context(self):
        conversation_id = "test-education-followup"

        first = await self.workflow.ainvoke(
            "Find me a laptop under 80000",
            conversation_id=conversation_id,
        )
        self.assertIn("final_response", first)
        self.assertEqual(len(self.discovery.calls), 1)
        self.assertEqual(len(self.intelligence.calls), 1)

        second = await self.workflow.ainvoke(
            "Explain the processor in the laptop",
            conversation_id=conversation_id,
        )

        self.assertEqual(len(self.discovery.calls), 1, "Education follow-up must not search marketplaces again.")
        self.assertEqual(len(self.education.calls), 1)
        self.assertTrue(
            self.education.calls[0].product_context,
            "Education Agent should receive products retained from the previous turn.",
        )
        self.assertEqual(second["education"].status, "success")

    async def test_new_category_search_does_not_mix_previous_products(self):
        conversation_id = "test-category-switch"

        await self.workflow.ainvoke(
            "Find me a laptop under 80000",
            conversation_id=conversation_id,
        )
        await self.workflow.ainvoke(
            "Find me a smartphone under 30000",
            conversation_id=conversation_id,
        )

        self.assertEqual(len(self.discovery.calls), 2)
        self.assertEqual(self.discovery.calls[1].search_request.category, "smartphone")
        self.assertEqual(len(self.recommendation.calls), 2)

        second_recommendation_products = self.recommendation.calls[1].products
        self.assertTrue(second_recommendation_products)
        self.assertTrue(
            all(item.normalized_specs.category == "smartphone"
                for item in second_recommendation_products),
            "The smartphone recommendation call must not contain old laptop products.",
        )

    async def test_conversation_history_is_retained_per_thread(self):
        first_id = "test-isolated-conversation-a"
        second_id = "test-isolated-conversation-b"

        first = await self.workflow.ainvoke(
            "Find me a laptop",
            conversation_id=first_id,
        )
        second = await self.workflow.ainvoke(
            "Find me a smartphone",
            conversation_id=second_id,
        )

        self.assertEqual(first["active_search_request"].category, "laptop")
        self.assertEqual(second["active_search_request"].category, "smartphone")
        self.assertNotEqual(first_id, second_id)

        # A follow-up in conversation A must still use its laptop context.
        await self.workflow.ainvoke(
            "Explain the processor",
            conversation_id=first_id,
        )
        self.assertEqual(self.education.calls[-1].category, "laptop")
        self.assertTrue(self.education.calls[-1].product_context)

    async def test_same_conversation_retains_history_across_three_turns(self):
        conversation_id = "test-three-turn-history"

        await self.workflow.ainvoke(
            "Find me a laptop",
            conversation_id=conversation_id,
        )
        await self.workflow.ainvoke(
            "Explain the processor",
            conversation_id=conversation_id,
        )
        final = await self.workflow.ainvoke(
            "Find me a smartphone",
            conversation_id=conversation_id,
        )

        history = final["conversation_history"]
        self.assertGreaterEqual(len(history), 6)
        self.assertEqual(history[-2]["role"], "user")
        self.assertIn("smartphone", history[-2]["content"].lower())
        self.assertEqual(final["active_search_request"].category, "smartphone")
        self.assertGreaterEqual(len(final["product_history"]), 2)
        self.assertGreaterEqual(len(final["processed_product_history"]), 2)


    async def test_astream_reports_real_graph_node_progress_and_final_state(self):
        events = []
        async for event in self.workflow.astream(
            "Find me a laptop under 80000",
            conversation_id="test-streaming-progress",
        ):
            events.append(event)

        progress_nodes = [
            event.get("stage")
            for event in events
            if event.get("type") == "progress"
        ]
        self.assertEqual(
            progress_nodes,
            ["supervisor", "discovery", "intelligence", "recommendation", "finalize"],
        )
        self.assertEqual(events[-1].get("type"), "complete")
        self.assertIn("final_response", events[-1].get("result", {}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
