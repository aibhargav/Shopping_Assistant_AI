"""Unit tests for mcp_client.py; no live MCP subprocess is required."""
from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from mcp_client import (
    AGENT_TOOL_ALLOWLISTS,
    EXPECTED_TOOL_NAMES,
    MCPToolDiscoveryError,
    ShopMateMCPClient,
)


class FakeTool:
    def __init__(self, name: str):
        self.name = name


class TestShopMateMCPClient(unittest.IsolatedAsyncioTestCase):
    def make_client(self):
        # Use the real project server file for path validation; replace the
        # adapter before initialize() so no child process is launched.
        client = ShopMateMCPClient()
        return client

    async def test_discovers_exactly_eleven_tools(self):
        client = self.make_client()
        fake_tools = [FakeTool(name) for name in sorted(EXPECTED_TOOL_NAMES)]
        client._client.get_tools = AsyncMock(return_value=fake_tools)

        discovered = await client.initialize()

        self.assertEqual(len(discovered), 11)
        self.assertEqual(set(discovered), EXPECTED_TOOL_NAMES)
        client._client.get_tools.assert_awaited_once_with(server_name="shopmate")

    async def test_discovery_is_cached(self):
        client = self.make_client()
        fake_tools = [FakeTool(name) for name in sorted(EXPECTED_TOOL_NAMES)]
        client._client.get_tools = AsyncMock(return_value=fake_tools)

        await client.initialize()
        await client.initialize()

        client._client.get_tools.assert_awaited_once()

    async def test_each_agent_gets_only_its_allowlist(self):
        client = self.make_client()
        fake_tools = [FakeTool(name) for name in sorted(EXPECTED_TOOL_NAMES)]
        client._client.get_tools = AsyncMock(return_value=fake_tools)

        for agent_name, expected_names in AGENT_TOOL_ALLOWLISTS.items():
            tools = await client.get_tools_for_agent(agent_name)
            self.assertEqual([tool.name for tool in tools], list(expected_names))

    async def test_unknown_agent_is_rejected(self):
        client = self.make_client()
        with self.assertRaises(ValueError):
            await client.get_tools_for_agent("unknown_agent")

    async def test_missing_tool_fails_strict_inventory(self):
        client = self.make_client()
        incomplete = [FakeTool(name) for name in sorted(EXPECTED_TOOL_NAMES)[:-1]]
        client._client.get_tools = AsyncMock(return_value=incomplete)

        with self.assertRaises(MCPToolDiscoveryError):
            await client.initialize()

    async def test_get_single_tool(self):
        client = self.make_client()
        fake_tools = [FakeTool(name) for name in sorted(EXPECTED_TOOL_NAMES)]
        client._client.get_tools = AsyncMock(return_value=fake_tools)

        tool = await client.get_tool("rank_products_tool")
        self.assertEqual(tool.name, "rank_products_tool")


if __name__ == "__main__":
    unittest.main(verbosity=2)
