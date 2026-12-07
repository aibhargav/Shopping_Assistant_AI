"""Mock-based regression tests for all five ShopMate AI agents.

Run from the project root:
    python -m unittest -v test_all_agents.py

These tests do not start the MCP server or contact Amazon/Flipkart.
"""
from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

from agents.discovery_agent import DiscoveryAgent
from agents.intelligence_agent import IntelligenceAgent
from agents.education_agent import EducationAgent
from agents.recommendation_agent import RecommendationAgent
from agents.supervisor_agent import SupervisorAgent

from shopmate_schemas.common import Money, SourceRef
from shopmate_schemas.requirements import SearchRequest, ProductRequirements, ProductPreferences
from shopmate_schemas.listings import ProductListing
from shopmate_schemas.discovery import (
    DiscoveryAgentInput, MarketplaceSearchOutput,
)
from shopmate_schemas.intelligence import IntelligenceAgentInput
from shopmate_schemas.education import (
    EducationAgentInput, KnowledgeItem, KnowledgeRetrievalOutput,
)
from shopmate_schemas.recommendation import (
    RecommendationAgentInput, HardFilterOutput,
)
from shopmate_schemas.supervisor import (
    UserMessage, SupervisorDecision,
)


def sample_listing():
    return ProductListing(
        listing_id="amazon:B0TEST1234", marketplace="amazon", native_id="B0TEST1234",
        title="Example Ryzen 5 Laptop", brand="Example", price=Money(amount=65000),
        product_url="https://www.amazon.in/dp/B0TEST1234",
        raw_specifications={"Processor": "AMD Ryzen 5"},
        retrieved_at=datetime.now(timezone.utc), rating=4.2, rating_count=120,
    )


def sample_search_request():
    return SearchRequest(
        category="laptop", requirements=ProductRequirements(),
        preferences=ProductPreferences(), marketplaces=["amazon", "flipkart"],
        max_candidates=10,
    )


class DiscoveryAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_success(self):
        agent = DiscoveryAgent(mcp_client=object())
        listing = sample_listing()
        agent.call_tool = AsyncMock(return_value=MarketplaceSearchOutput(
            search_id="search-1", status="success", listings=[listing],
            raw_result_count=1, queries_used=["laptop"],
            per_marketplace_status={"amazon": "success", "flipkart": "success"},
        ).model_dump(mode="json"))

        result = await agent.run(DiscoveryAgentInput(
            task_id="task-1", search_request=sample_search_request()
        ))
        self.assertEqual(result.status, "success")
        self.assertEqual(result.total_found, 1)
        self.assertEqual(result.products[0].listing_id, listing.listing_id)
        agent.call_tool.assert_awaited_once()

    async def test_tool_failure_is_returned_as_failed(self):
        agent = DiscoveryAgent(mcp_client=object())
        agent.call_tool = AsyncMock(side_effect=RuntimeError("mock MCP failure"))
        result = await agent.run({"task_id": "task-2", "search_request": sample_search_request().model_dump()})
        self.assertEqual(result.status, "failed")
        self.assertTrue(result.errors)


class IntelligenceAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_product_list_returns_failed_without_tool_calls(self):
        agent = IntelligenceAgent(mcp_client=object())
        agent.call_tool = AsyncMock()
        result = await agent.run(IntelligenceAgentInput(
            task_id="task-3", category="laptop", products=[]
        ))
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.processed_products, [])
        agent.call_tool.assert_not_awaited()

    async def test_extraction_failure_is_isolated_and_reported(self):
        agent = IntelligenceAgent(mcp_client=object())
        agent.call_tool = AsyncMock(side_effect=RuntimeError("mock extraction failure"))
        result = await agent.run(IntelligenceAgentInput(
            task_id="task-4", category="laptop", products=[sample_listing()]
        ))
        self.assertEqual(result.status, "failed")
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(result.failures[0].stage, "extract")


class EducationAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_retrieval_returns_grounded_explanation(self):
        agent = EducationAgent(mcp_client=object())
        item = KnowledgeItem(
            item_id="kb-1", topic="Laptop processors",
            summary="Processor performance depends on architecture and workload.",
            benefits=["Can affect multitasking performance"],
            source_id="src-1", relevance=0.95,
        )
        agent.call_tool = AsyncMock(return_value=KnowledgeRetrievalOutput(
            status="success", knowledge_items=[item],
            sources=[SourceRef(source_id="src-1", title="Processor guide")],
        ).model_dump(mode="json"))
        result = await agent.run(EducationAgentInput(
            task_id="task-5", question="How do laptop processors differ?",
            category="laptop", user_expertise="beginner",
        ))
        self.assertEqual(result.status, "success")
        self.assertIn("Laptop processors", result.explanation)
        self.assertEqual(len(result.sources), 1)
        agent.call_tool.assert_awaited_once()

    async def test_retrieval_failure_does_not_generate_unsupported_answer(self):
        agent = EducationAgent(mcp_client=object())
        agent.call_tool = AsyncMock(side_effect=RuntimeError("mock retrieval failure"))
        result = await agent.run({
            "task_id": "task-6", "question": "Explain OLED displays"
        })
        self.assertEqual(result.status, "failed")
        self.assertIn("no unsupported answer", result.explanation)


class RecommendationAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_eligible_or_unverified_candidates_stops_pipeline(self):
        agent = RecommendationAgent(mcp_client=object())
        agent.call_tool = AsyncMock(return_value=HardFilterOutput(
            eligible=[], unverified=[], rejected=[], evaluations={}
        ).model_dump(mode="json"))
        result = await agent.run(RecommendationAgentInput(
            task_id="task-7", category="laptop",
            requirements=ProductRequirements(), preferences=ProductPreferences(),
            products=[],
        ))
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.ranked_products, [])
        # Only hard filtering should run when there are no candidates.
        agent.call_tool.assert_awaited_once()

    async def test_hard_filter_failure_returns_failed(self):
        agent = RecommendationAgent(mcp_client=object())
        agent.call_tool = AsyncMock(side_effect=RuntimeError("mock filter failure"))
        result = await agent.run(RecommendationAgentInput(
            task_id="task-8", category="laptop",
            requirements=ProductRequirements(), preferences=ProductPreferences(),
            products=[],
        ))
        self.assertEqual(result.status, "failed")
        self.assertTrue(result.errors)


class SupervisorAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_classifies_and_builds_new_search_plan(self):
        decision = SupervisorDecision(intent="NEW_SEARCH", category="laptop")
        structured_model = MagicMock()
        structured_model.ainvoke = AsyncMock(return_value=decision.model_dump(mode="json"))
        llm = MagicMock()
        llm.with_structured_output.return_value = structured_model
        agent = SupervisorAgent(llm=llm)

        classified, plan = await agent.run(UserMessage(
            conversation_id="conversation-1",
            message="Find me a laptop under 80000 rupees",
        ))
        self.assertEqual(classified.intent, "NEW_SEARCH")
        self.assertEqual([step.agent for step in plan.steps], [
            "discovery", "intelligence", "recommendation"
        ])
        structured_model.ainvoke.assert_awaited_once()

    async def test_general_query_creates_no_specialist_steps(self):
        decision = SupervisorDecision(intent="GENERAL_QUERY")
        structured_model = MagicMock()
        structured_model.ainvoke = AsyncMock(return_value=decision.model_dump(mode="json"))
        llm = MagicMock()
        llm.with_structured_output.return_value = structured_model
        agent = SupervisorAgent(llm=llm)
        _, plan = await agent.run({
            "conversation_id": "conversation-2", "message": "Hello"
        })
        self.assertEqual(plan.steps, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
