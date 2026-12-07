"""Central ShopMate AI MCP server exposing all 11 specialist tools.

Run from project root:
    python mcp_server.py

Install:
    pip install "mcp[cli]>=1.2,<2" pydantic>=2.7,<3
"""
from __future__ import annotations
from typing import Any

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as exc:
    raise RuntimeError('Install MCP with: pip install "mcp[cli]>=1.2,<2"') from exc

from mcp_tools.Discovery_tools import marketplace_product_search
from mcp_tools.Intelligence_tools import (
    extract_product_specifications, normalize_product_specifications,
    validate_product_data, analyze_products,
)
from mcp_tools.Education_tools import retrieve_product_knowledge, compare_technologies
from mcp_tools.Recommendation_tools import (
    apply_hard_filters, apply_preference_filters, analyze_product_ratings, rank_products,
)

mcp = FastMCP("ShopMate AI Tools")

def _json(model):
    return model.model_dump(mode="json")

@mcp.tool()
async def marketplace_product_search_tool(input_data: dict[str, Any]) -> dict:
    """Search Amazon/Flipkart or fetch details for supplied listing IDs."""
    return _json(await marketplace_product_search(input_data))

@mcp.tool()
async def extract_product_specifications_tool(input_data: dict[str, Any]) -> dict:
    """Extract raw product specification attributes from a listing."""
    return _json(await extract_product_specifications(input_data))

@mcp.tool()
async def normalize_product_specifications_tool(input_data: dict[str, Any]) -> dict:
    """Normalize extracted attributes using the configured category registry."""
    return _json(await normalize_product_specifications(input_data))

@mcp.tool()
async def validate_product_data_tool(input_data: dict[str, Any]) -> dict:
    """Validate normalized product attributes against category registry rules."""
    return _json(await validate_product_data(input_data))

@mcp.tool()
async def analyze_products_tool(input_data: dict[str, Any]) -> dict:
    """Compute registry-based usage fit and evidence-backed product insights."""
    return _json(await analyze_products(input_data))

@mcp.tool()
async def retrieve_product_knowledge_tool(input_data: dict[str, Any]) -> dict:
    """Retrieve matching entries from the curated local product knowledge JSONL corpus."""
    return _json(await retrieve_product_knowledge(input_data))

@mcp.tool()
async def compare_technologies_tool(input_data: dict[str, Any]) -> dict:
    """Compare technologies only using supplied retrieved knowledge items."""
    return _json(await compare_technologies(input_data))

@mcp.tool()
async def apply_hard_filters_tool(input_data: dict[str, Any]) -> dict:
    """Apply mandatory constraints and classify eligible/unverified/rejected products."""
    return _json(await apply_hard_filters(input_data))

@mcp.tool()
async def apply_preference_filters_tool(input_data: dict[str, Any]) -> dict:
    """Score soft preferences without removing any product."""
    return _json(await apply_preference_filters(input_data))

@mcp.tool()
async def analyze_product_ratings_tool(input_data: dict[str, Any]) -> dict:
    """Calculate Bayesian rating signals and reliability labels."""
    return _json(await analyze_product_ratings(input_data))

@mcp.tool()
async def rank_products_tool(input_data: dict[str, Any]) -> dict:
    """Rank eligible and unverified products using deterministic configured weights."""
    return _json(await rank_products(input_data))

if __name__ == "__main__":
    # stdio is suitable when agents launch/connect to this server as an MCP subprocess.
    mcp.run(transport="stdio")
