"""LangChain/LangGraph client for the centralized ShopMate AI MCP server.

The client discovers tools once, validates the server's tool inventory, and
returns only the tools assigned to each specialist agent.

The adapter's default stateless mode creates an MCP session for each tool call.
The MCP server is still centralized: all calls target the same mcp_server.py.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Iterable

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

logger = logging.getLogger(__name__)

SERVER_NAME = "shopmate"

AGENT_TOOL_ALLOWLISTS: dict[str, tuple[str, ...]] = {
    "discovery": (
        "marketplace_product_search_tool",
    ),
    "intelligence": (
        "extract_product_specifications_tool",
        "normalize_product_specifications_tool",
        "validate_product_data_tool",
        "analyze_products_tool",
    ),
    "education": (
        "retrieve_product_knowledge_tool",
        "compare_technologies_tool",
    ),
    "recommendation": (
        "apply_hard_filters_tool",
        "apply_preference_filters_tool",
        "analyze_product_ratings_tool",
        "rank_products_tool",
    ),
    # The supervisor delegates to specialist agents. It receives no tools by
    # default so it cannot bypass their responsibilities.
    "supervisor": (),
}

EXPECTED_TOOL_NAMES = frozenset(
    name for names in AGENT_TOOL_ALLOWLISTS.values() for name in names
)


class MCPToolDiscoveryError(RuntimeError):
    """Raised when the MCP server's exposed tools differ from the expected set."""


class ShopMateMCPClient:
    """Central MCP connection manager and per-agent tool access controller."""

    def __init__(
        self,
        server_path: str | Path | None = None,
        *,
        python_executable: str | None = None,
        strict_tool_inventory: bool = True,
    ) -> None:
        project_root = Path(__file__).resolve().parent
        resolved_server = Path(server_path).resolve() if server_path else project_root / "mcp_server.py"

        if not resolved_server.is_file():
            raise FileNotFoundError(
                f"MCP server file not found: {resolved_server}. "
                "Pass server_path or place mcp_server.py in the project root."
            )

        self.server_path = resolved_server
        self.python_executable = python_executable or sys.executable
        self.strict_tool_inventory = strict_tool_inventory

        # MultiServerMCPClient uses the stdio transport to launch the local
        # MCP server as a subprocess. Use the active Python interpreter.
        self._client = MultiServerMCPClient(
            {
                SERVER_NAME: {
                    "command": self.python_executable,
                    "args": [str(self.server_path)],
                    "transport": "stdio",
                }
            },
            handle_tool_errors=True,
        )

        self._tools_by_name: dict[str, BaseTool] = {}
        self._initialization_lock = asyncio.Lock()
        self._initialized = False

    async def initialize(self, *, refresh: bool = False) -> dict[str, BaseTool]:
        """Discover all server tools and verify the expected inventory."""
        async with self._initialization_lock:
            if self._initialized and not refresh:
                return dict(self._tools_by_name)

            logger.info("Discovering tools from MCP server: %s", self.server_path)
            discovered = await self._client.get_tools(server_name=SERVER_NAME)

            tool_map: dict[str, BaseTool] = {}
            for tool in discovered:
                if tool.name in tool_map:
                    raise MCPToolDiscoveryError(
                        f"Duplicate MCP tool name discovered: {tool.name}"
                    )
                tool_map[tool.name] = tool

            actual = frozenset(tool_map)
            missing = sorted(EXPECTED_TOOL_NAMES - actual)
            unexpected = sorted(actual - EXPECTED_TOOL_NAMES)

            if self.strict_tool_inventory and (missing or unexpected):
                raise MCPToolDiscoveryError(
                    "MCP tool inventory mismatch. "
                    f"Missing={missing or 'none'}, "
                    f"Unexpected={unexpected or 'none'}"
                )

            if missing:
                logger.warning("Expected MCP tools missing: %s", missing)
            if unexpected:
                logger.warning("Unexpected MCP tools exposed: %s", unexpected)

            self._tools_by_name = tool_map
            self._initialized = True
            logger.info("Discovered %d MCP tools: %s", len(tool_map), sorted(tool_map))
            return dict(tool_map)

    async def get_all_tools(self) -> list[BaseTool]:
        """Return every discovered MCP tool."""
        tools = await self.initialize()
        return list(tools.values())

    async def get_tools_for_agent(self, agent_name: str) -> list[BaseTool]:
        """Return only the MCP tools authorized for the requested agent."""
        normalized_name = agent_name.strip().casefold()
        if normalized_name not in AGENT_TOOL_ALLOWLISTS:
            valid = ", ".join(sorted(AGENT_TOOL_ALLOWLISTS))
            raise ValueError(
                f"Unknown agent '{agent_name}'. Valid agent names: {valid}"
            )

        tools = await self.initialize()
        allowed_names = AGENT_TOOL_ALLOWLISTS[normalized_name]
        missing = [name for name in allowed_names if name not in tools]
        if missing:
            raise MCPToolDiscoveryError(
                f"Cannot prepare {normalized_name} agent; required tools are missing: {missing}"
            )

        return [tools[name] for name in allowed_names]

    async def get_tool(self, tool_name: str) -> BaseTool:
        """Return one discovered tool by its exact MCP name."""
        tools = await self.initialize()
        try:
            return tools[tool_name]
        except KeyError as exc:
            raise KeyError(
                f"MCP tool '{tool_name}' was not discovered. "
                f"Available tools: {sorted(tools)}"
            ) from exc

    async def health_check(self) -> dict:
        """Discover tools and return a compact readiness report."""
        try:
            tools = await self.initialize(refresh=True)
            return {
                "status": "healthy" if EXPECTED_TOOL_NAMES.issubset(tools) else "degraded",
                "server": SERVER_NAME,
                "server_path": str(self.server_path),
                "discovered_tool_count": len(tools),
                "expected_tool_count": len(EXPECTED_TOOL_NAMES),
                "discovered_tools": sorted(tools),
                "missing_tools": sorted(EXPECTED_TOOL_NAMES - frozenset(tools)),
            }
        except Exception as exc:
            logger.exception("MCP health check failed")
            return {
                "status": "unhealthy",
                "server": SERVER_NAME,
                "server_path": str(self.server_path),
                "error": f"{type(exc).__name__}: {exc}",
            }


# Optional process-wide instance for a single application process.
_default_client: ShopMateMCPClient | None = None


def get_mcp_client() -> ShopMateMCPClient:
    """Get the lazily-created application-wide MCP client manager."""
    global _default_client
    if _default_client is None:
        server_path = os.getenv("SHOPMATE_MCP_SERVER_PATH")
        _default_client = ShopMateMCPClient(server_path=server_path)
    return _default_client


async def get_agent_tools(agent_name: str) -> list[BaseTool]:
    """Convenience function for agent modules."""
    return await get_mcp_client().get_tools_for_agent(agent_name)


async def discover_all_tools() -> list[str]:
    """Convenience function useful for startup diagnostics and tests."""
    tools = await get_mcp_client().get_all_tools()
    return sorted(tool.name for tool in tools)


async def main() -> None:
    """Run a simple discovery/allowlist diagnostic."""
    logging.basicConfig(level=logging.INFO)
    client = get_mcp_client()
    report = await client.health_check()
    print("\\nShopMate MCP health check")
    print("=" * 32)
    for key, value in report.items():
        print(f"{key}: {value}")

    if report["status"] != "healthy":
        raise SystemExit(1)

    print("\\nAgent tool access")
    for agent_name in AGENT_TOOL_ALLOWLISTS:
        tools = await client.get_tools_for_agent(agent_name)
        print(f"{agent_name}: {[tool.name for tool in tools]}")


if __name__ == "__main__":
    asyncio.run(main())
