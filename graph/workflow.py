"""Persistent, multi-turn ShopMate AI LangGraph workflow."""
from __future__ import annotations

from typing import Any
from uuid import uuid4
import logging

from langgraph.graph import StateGraph, START, END
from langgraph.config import get_stream_writer
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from agents import (
    SupervisorAgent, DiscoveryAgent, IntelligenceAgent,
    EducationAgent, RecommendationAgent,
)
from shopmate_schemas.supervisor import (
    UserMessage, SupervisorContext, SupervisorResponse, ProductHighlight,
    ShortlistItem,
)
from shopmate_schemas.requirements import (
    SearchRequest, ProductRequirements, ProductPreferences,
)
from shopmate_schemas.discovery import DiscoveryAgentInput
from shopmate_schemas.intelligence import IntelligenceAgentInput
from shopmate_schemas.education import EducationAgentInput
from shopmate_schemas.recommendation import RecommendationAgentInput
from .state import ShopMateGraphState

logger = logging.getLogger(__name__)


def _append_unique_by_id(existing, incoming, get_id):
    merged = {get_id(item): item for item in existing}
    for item in incoming:
        merged[get_id(item)] = item
    return list(merged.values())


class ShopMateWorkflow:
    """One compiled graph, invoked repeatedly with a stable conversation thread_id."""

    def __init__(
        self,
        *,
        supervisor_llm: Any,
        discovery_agent: DiscoveryAgent | None = None,
        intelligence_agent: IntelligenceAgent | None = None,
        education_agent: EducationAgent | None = None,
        recommendation_agent: RecommendationAgent | None = None,
        checkpointer: Any | None = None,
    ) -> None:
        if supervisor_llm is None:
            raise ValueError("supervisor_llm is required for intent classification.")

        self.supervisor = SupervisorAgent(supervisor_llm)
        self.discovery = discovery_agent or DiscoveryAgent()
        self.intelligence = intelligence_agent or IntelligenceAgent()
        self.education = education_agent or EducationAgent(llm=supervisor_llm)
        self.recommendation = recommendation_agent or RecommendationAgent()

        # MemorySaver is suitable for local development only. Use a durable
        # PostgreSQL checkpointer for production deployments.
        # Pydantic agent outputs are retained in graph state. The default msgpack
        # serializer does not serialize these custom models in the current
        # LangGraph environment. Pickle fallback keeps local MemorySaver
        # checkpoints working while preserving typed state between nodes.
        # For production, migrate large artifacts to an artifact store and
        # keep only JSON-compatible references/summaries in graph state.
        self.checkpointer = checkpointer or MemorySaver(
            serde=JsonPlusSerializer(pickle_fallback=True)
        )
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(ShopMateGraphState)
        builder.add_node("supervisor", self._supervisor_node)
        builder.add_node("discovery", self._discovery_node)
        builder.add_node("intelligence", self._intelligence_node)
        builder.add_node("education", self._education_node)
        builder.add_node("recommendation", self._recommendation_node)
        builder.add_node("finalize", self._finalize_node)

        builder.add_edge(START, "supervisor")
        builder.add_conditional_edges(
            "supervisor", self._route_after_supervisor,
            {
                "discovery": "discovery",
                "intelligence": "intelligence",
                "education": "education",
                "recommendation": "recommendation",
                "finalize": "finalize",
            },
        )
        builder.add_conditional_edges(
            "discovery", self._route_after_discovery,
            {"intelligence": "intelligence", "finalize": "finalize"},
        )
        builder.add_conditional_edges(
            "intelligence", self._route_after_intelligence,
            {"recommendation": "recommendation", "finalize": "finalize"},
        )
        builder.add_edge("education", "finalize")
        builder.add_edge("recommendation", "finalize")
        builder.add_edge("finalize", END)
        return builder.compile(checkpointer=self.checkpointer)

    def _make_supervisor_context(self, state: ShopMateGraphState) -> SupervisorContext:
        prior = state.get("supervisor_context")
        history = state.get("conversation_history", [])
        recent = [
            f"{message.get('role', 'user')}: {message.get('content', '')}"
            for message in history[-12:]
        ]
        active_request = state.get("active_search_request")
        shortlist = state.get("shortlist", [])
        expertise = state.get("user_expertise", "beginner")
        if prior is not None:
            active_request = active_request or prior.active_search_request
            shortlist = shortlist or prior.shortlist
            expertise = state.get("user_expertise", prior.user_expertise)
        return SupervisorContext(
            recent_messages=recent,
            active_search_request=active_request,
            shortlist=shortlist,
            user_expertise=expertise,
        )

    async def _supervisor_node(self, state: ShopMateGraphState):
        task_id = str(uuid4())
        context = self._make_supervisor_context(state)
        decision, plan = await self.supervisor.run(
            UserMessage(
                message=state["user_message"],
                conversation_id=state.get("conversation_id", "default"),
            ),
            context,
        )

        # Clear only per-turn outputs. Conversation history and product_history
        # intentionally survive across messages in the same thread.
        patch = {
            "task_id": task_id,
            "decision": decision,
            "execution_plan": plan,
            "supervisor_context": context,
            "errors": [],
            "discovery": None,
            "intelligence": None,
            "education": None,
            "recommendation": None,
            "workflow_status": "planning",
            "active_agent": "supervisor",
        }

        if decision.intent in {"NEW_SEARCH", "MODIFY_SEARCH"} and not decision.requires_clarification:
            active = context.active_search_request
            if decision.intent == "MODIFY_SEARCH" and active is None:
                return {
                    **patch,
                    "workflow_status": "failed",
                    "errors": ["Cannot modify a search because this conversation has no active search."],
                }

            # A NEW_SEARCH starts clean constraints for its category. A MODIFY_SEARCH
            # inherits unspecified fields from the active request.
            base = active if decision.intent == "MODIFY_SEARCH" else None
            category = decision.category or (base.category if base else None)
            if category is None:
                return {
                    **patch,
                    "workflow_status": "failed",
                    "errors": ["A product category is required to start a search."],
                }

            requirements = decision.requirements or (
                base.requirements if base else ProductRequirements()
            )
            preferences = decision.preferences or (
                base.preferences if base else ProductPreferences()
            )
            usage = decision.usage or (base.usage if base else [])
            request = SearchRequest(
                category=category,
                requirements=requirements,
                preferences=preferences,
                usage=usage,
                marketplaces=base.marketplaces if base else ["amazon", "flipkart"],
                max_candidates=base.max_candidates if base else 12,
                version=(base.version + 1) if base else 1,
            )
            patch.update({
                "search_request": request,
                "active_search_request": request,
                "source_products": [],
                "processed_products": [],
            })

        elif decision.intent == "COMPARE_PRODUCTS":
            patch["source_products"] = state.get("source_products", [])
            patch["processed_products"] = state.get("processed_products", [])

        return patch

    def _route_after_supervisor(self, state: ShopMateGraphState) -> str:
        decision = state.get("decision")
        if not decision or decision.requires_clarification:
            return "finalize"
        if state.get("workflow_status") == "failed":
            return "finalize"
        if decision.intent in {"NEW_SEARCH", "MODIFY_SEARCH"}:
            return "discovery"
        if decision.intent in {"PRODUCT_EDUCATION", "EXPLAIN_RECOMMENDATION"}:
            return "education"
        if decision.intent == "COMPARE_PRODUCTS":
            if state.get("source_products"):
                return "intelligence"
            if state.get("processed_products"):
                return "recommendation"
        return "finalize"

    async def _discovery_node(self, state: ShopMateGraphState):
        get_stream_writer()({"event": "progress", "stage": "discovery", "message": "Searching Amazon and Flipkart"})
        request = state.get("search_request")
        if request is None:
            return {"errors": ["Discovery skipped: no validated SearchRequest."]}
        result = await self.discovery.run(DiscoveryAgentInput(
            task_id=state["task_id"], mode="search", search_request=request,
        ))
        product_history = _append_unique_by_id(
            state.get("product_history", []), result.products,
            lambda item: item.listing_id,
        )
        return {
            "discovery": result,
            "source_products": result.products,
            "product_history": product_history,
            "active_agent": "discovery",
            "workflow_status": "in_progress",
            "errors": [f"Discovery: {error.message}" for error in result.errors],
        }

    def _route_after_discovery(self, state: ShopMateGraphState) -> str:
        result = state.get("discovery")
        if result is None or result.status == "failed" or not result.products:
            return "finalize"
        return "intelligence"

    async def _intelligence_node(self, state: ShopMateGraphState):
        get_stream_writer()({"event": "progress", "stage": "intelligence", "message": "Analyzing product specifications and filtering listings"})
        decision = state["decision"]
        products = state.get("source_products", [])
        if not products:
            return {"errors": ["Intelligence skipped: no product listings available."]}
        request = state.get("search_request") or state.get("active_search_request")
        category = decision.category or (request.category if request else None)
        if category is None:
            return {"errors": ["Intelligence skipped: product category is unavailable."]}
        result = await self.intelligence.run(IntelligenceAgentInput(
            task_id=state["task_id"],
            category=category,
            products=products,
            usage=decision.usage or (request.usage if request else []),
        ))
        processed_history = _append_unique_by_id(
            state.get("processed_product_history", []),
            result.processed_products,
            lambda item: item.listing.listing_id,
        )
        return {
            "intelligence": result,
            "processed_products": result.processed_products,
            "processed_product_history": processed_history,
            "active_agent": "intelligence",
            "errors": [f"Intelligence: {error.message}" for error in result.errors],
        }

    def _route_after_intelligence(self, state: ShopMateGraphState) -> str:
        result = state.get("intelligence")
        if result is None or result.status == "failed" or not result.processed_products:
            return "finalize"
        return "recommendation"

    async def _recommendation_node(self, state: ShopMateGraphState):
        get_stream_writer()({"event": "progress", "stage": "recommendation", "message": "Preparing your top 5 recommendations"})
        decision = state["decision"]
        request = state.get("search_request") or state.get("active_search_request")
        products = state.get("processed_products", [])
        if not products:
            return {"errors": ["Recommendation skipped: no processed products available."]}
        if request is None:
            return {"errors": ["Recommendation needs an active SearchRequest."]}
        result = await self.recommendation.run(RecommendationAgentInput(
            task_id=state["task_id"],
            mode="compare" if decision.intent == "COMPARE_PRODUCTS" else "rank",
            category=decision.category or request.category,
            requirements=decision.requirements or request.requirements,
            preferences=decision.preferences or request.preferences,
            usage=decision.usage or request.usage,
            products=products,
            screened_out=state.get("discovery").screened_out if state.get("discovery") else [],
        ))
        return {
            "recommendation": result,
            "active_agent": "recommendation",
            "errors": [f"Recommendation: {error.message}" for error in result.errors],
        }

    def _education_product_context(self, state: ShopMateGraphState, decision):
        # Prefer explicitly referenced products. If none are referenced, provide
        # the latest conversation shortlist (up to five products).
        products = state.get("processed_product_history", [])
        refs = decision.product_refs
        selected = []
        if refs:
            for ref in refs:
                if ref.kind == "listing_id":
                    selected.extend(p for p in products if p.listing.listing_id == ref.value)
                elif ref.kind == "shortlist_index":
                    try:
                        index = int(ref.value)
                    except ValueError:
                        continue
                    shortlist = state.get("shortlist", [])
                    if 1 <= index <= len(shortlist):
                        listing_id = shortlist[index - 1].listing_id
                        selected.extend(p for p in products if p.listing.listing_id == listing_id)
                elif ref.kind == "text":
                    needle = ref.value.casefold()
                    selected.extend(
                        p for p in products
                        if needle in p.listing.title.casefold()
                        or (p.listing.model_number and needle in p.listing.model_number.casefold())
                    )
        else:
            active_ids = {
                item.listing_id for item in state.get("shortlist", [])
            }
            selected = [p for p in products if p.listing.listing_id in active_ids]
            if not selected:
                selected = products[-5:]
        unique = {p.listing.listing_id: p for p in selected}
        return [
            {
                "listing": p.listing.model_dump(mode="json"),
                "normalized_specs": p.normalized_specs.model_dump(mode="json"),
                "validation": p.validation.model_dump(mode="json"),
                "analysis": p.analysis.model_dump(mode="json") if p.analysis else None,
            }
            for p in list(unique.values())[:5]
        ]

    async def _education_node(self, state: ShopMateGraphState):
        decision = state["decision"]
        context = state.get("supervisor_context") or self._make_supervisor_context(state)
        question = decision.education_question or state["user_message"]
        product_context = self._education_product_context(state, decision)
        stream_writer = get_stream_writer()

        async def emit_education_token(token: str) -> None:
            stream_writer({"event": "education_token", "text": token})

        result = await self.education.run(EducationAgentInput(
            task_id=state["task_id"],
            question=question,
            category=decision.category or (
                state.get("active_search_request").category
                if state.get("active_search_request") else None
            ),
            technology_pair=decision.technology_pair,
            product_context=product_context,
            user_expertise=state.get("user_expertise", context.user_expertise),
        ), on_token=emit_education_token)
        return {
            "education": result,
            "active_agent": "education",
            "errors": [f"Education: {error.message}" for error in result.errors],
        }

    async def _finalize_node(self, state: ShopMateGraphState):
        decision = state.get("decision")
        errors = state.get("errors", [])
        highlights: list[ProductHighlight] = []
        recommended_ids: list[str] = []
        follow_up = None
        message = "I couldn't complete the request with the information currently available."
        assumptions = decision.assumptions if decision else []

        if decision and decision.requires_clarification:
            message = decision.clarification_question or "Could you clarify your request?"
            follow_up = message
        elif decision and decision.intent == "GENERAL_QUERY":
            message = "I can help search for products, compare products, or explain product technologies. What would you like to do?"
        elif state.get("education"):
            education = state["education"]
            message = education.explanation
            if education.comparison:
                message += "\n\n" + education.comparison.conclusion
            if education.status != "success":
                message += "\n\nThe explanation may be incomplete; see the notes below for details."
        elif state.get("recommendation"):
            recommendation = state["recommendation"]
            if recommendation.ranked_products:
                highlights = [
                    ProductHighlight(
                        listing_id=item.product.listing.listing_id,
                        rank=item.rank,
                        headline=item.product.listing.title,
                        reasons=item.reasons,
                        caveats=item.caveats,
                        marketplace=item.product.listing.marketplace,
                        product_url=str(item.product.listing.product_url),
                        image_url=str(item.product.listing.image_url) if item.product.listing.image_url else None,
                        price=item.product.listing.price.amount if item.product.listing.price else None,
                        currency=item.product.listing.price.currency if item.product.listing.price else None,
                        rating=item.product.listing.rating,
                        rating_count=item.product.listing.rating_count,
                    )
                    for item in recommendation.ranked_products
                ]
                recommended_ids = [item.listing_id for item in highlights]
                lines = [
                    f"{item.rank}. {item.product.listing.title} — score {item.score:.3f}"
                    for item in recommendation.ranked_products
                    ]
                message = ""
            elif recommendation.status == "failed":
                message = "I couldn't rank the products because recommendation processing failed."
            else:
                message = "No products currently satisfy the available requirements."
        elif state.get("discovery"):
            discovery = state["discovery"]
            message = (
                f"I found {len(discovery.products)} marketplace listings."
                if discovery.products else
                "I couldn't find product listings for the current search."
            )

        if errors:
            message += "\n\nNotes:\n- " + "\n- ".join(errors[:5])

        ranked_ids = set(recommended_ids)
        other_products = []
        for index, product in enumerate(state.get("processed_products", []), start=1):
            listing = product.listing
            if listing.listing_id in ranked_ids:
                continue
            other_products.append(ProductHighlight(
                listing_id=listing.listing_id,
                rank=index,
                headline=listing.title,
                reasons=[],
                caveats=product.validation.notes[:3],
                marketplace=listing.marketplace,
                product_url=str(listing.product_url),
                image_url=str(listing.image_url) if listing.image_url else None,
                price=listing.price.amount if listing.price else None,
                currency=listing.price.currency if listing.price else None,
                rating=listing.rating,
                rating_count=listing.rating_count,
            ))
            if len(other_products) >= 5:
                break

        response = SupervisorResponse(
            message=message,
            recommended_listing_ids=recommended_ids,
            highlights=highlights,
            other_products=other_products,
            assumptions=assumptions,
            data_notes=errors[:10],
            follow_up_question=follow_up,
        )

        # Refresh the conversation shortlist only when a new recommendation exists.
        shortlist = state.get("shortlist", [])
        if state.get("recommendation") and state["recommendation"].ranked_products:
            shortlist = [
                ShortlistItem(
                    index=item.rank,
                    listing_id=item.product.listing.listing_id,
                    canonical_key=item.product.listing.canonical_key,
                    title=item.product.listing.title,
                    alternate_offer_ids=item.alternate_offer_ids,
                )
                for item in state["recommendation"].ranked_products
            ]

        history = list(state.get("conversation_history", []))
        history.extend([
            {"role": "user", "content": state.get("user_message", "")},
            {"role": "assistant", "content": response.message, "response": response.model_dump(mode="json")},
        ])
        return {
            "final_response": response,
            "conversation_history": history[-40:],
            "shortlist": shortlist,
            "workflow_status": (
                "waiting_for_clarification" if decision and decision.requires_clarification
                else "failed" if errors and not any(
                    state.get(key) for key in ("discovery", "intelligence", "education", "recommendation")
                )
                else "completed"
            ),
            "active_agent": None,
        }

    async def ainvoke(
        self,
        user_message: str,
        *,
        conversation_id: str,
        user_expertise: str | None = None,
        config: dict | None = None,
    ) -> dict:
        """Process one message while retaining state under conversation_id."""
        if not conversation_id or not conversation_id.strip():
            raise ValueError("conversation_id must be a non-empty stable conversation ID.")

        # IMPORTANT: pass only this turn's new input. Do not initialize or reset
        # conversation state here; the checkpointer restores it for this thread.
        configurable = dict((config or {}).get("configurable", {}))
        configurable["thread_id"] = conversation_id
        run_config = {**(config or {}), "configurable": configurable}

        update: dict[str, Any] = {"user_message": user_message}
        if user_expertise is not None:
            update["user_expertise"] = user_expertise
        return await self.graph.ainvoke(update, config=run_config)


    async def astream(
        self,
        user_message: str,
        *,
        conversation_id: str,
        user_expertise: str | None = None,
        config: dict | None = None,
    ):
        """Yield real completed-node progress and the final state for one turn."""
        if not conversation_id or not conversation_id.strip():
            raise ValueError("conversation_id must be a non-empty stable conversation ID.")

        configurable = dict((config or {}).get("configurable", {}))
        configurable["thread_id"] = conversation_id
        run_config = {**(config or {}), "configurable": configurable}
        update: dict[str, Any] = {"user_message": user_message}
        if user_expertise is not None:
            update["user_expertise"] = user_expertise

        labels = {
            "supervisor": "Understanding your request",
            "discovery": "Searching Amazon and Flipkart",
            "intelligence": "Analyzing product specifications",
            "education": "Preparing a product explanation",
            "recommendation": "Comparing and ranking products",
            "finalize": "Preparing your results",
        }
        async for mode, chunk in self.graph.astream(
            update, config=run_config, stream_mode=["updates", "custom"]
        ):
            if mode == "custom":
                if chunk.get("event") == "education_token":
                    yield {
                        "type": "token",
                        "stage": "education",
                        "text": chunk.get("text", ""),
                    }
                elif chunk.get("event") == "progress":
                    yield {
                        "type": "progress",
                        "stage": chunk.get("stage", ""),
                        "message": chunk.get("message", "ShopMate is working"),
                    }
                continue
            for node_name in chunk:
                if node_name in labels:
                    yield {
                        "type": "progress",
                        "stage": node_name,
                        "message": labels[node_name],
                    }

        snapshot = await self.graph.aget_state(run_config)
        yield {"type": "complete", "result": snapshot.values if snapshot else {}}


def build_shopmate_graph(**kwargs):
    """Return a compiled persistent graph; retain the workflow instance in the app."""
    return ShopMateWorkflow(**kwargs).graph
