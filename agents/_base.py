
"""Shared helpers for MCP-backed ShopMate agents."""
from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from mcp_client import ShopMateMCPClient, get_mcp_client


class AgentExecutionError(RuntimeError):
    """Raised when an MCP tool call fails or returns an invalid payload."""


class MCPBackedAgent:
    agent_name: str

    def __init__(self, mcp_client: ShopMateMCPClient | None = None):
        self.mcp_client = mcp_client or get_mcp_client()
        self._tools: dict[str, Any] | None = None

    def _normalize_tool_result(self, result: Any) -> Any:
        if isinstance(result, BaseModel):
            return result.model_dump(mode="json")

        if isinstance(result, dict):
            return result

        if isinstance(result, str):
            try:
                return json.loads(result)
            except json.JSONDecodeError:
                return result

        if isinstance(result, list):
            # Handle MCP text content blocks
            if result and all(
                isinstance(item, dict) and item.get("type") == "text"
                for item in result
            ):
                text_content = "\n".join(
                    item.get("text", "") for item in result
                )

                try:
                    return json.loads(text_content)
                except json.JSONDecodeError:
                    return text_content

            # Preserve normal list responses
            return result

        raise AgentExecutionError(
            f"Unsupported MCP result type: {type(result).__name__}"
        )

    async def initialize(self) -> None:
        if self._tools is None:
            tools = await self.mcp_client.get_tools_for_agent(self.agent_name)
            self._tools = {tool.name: tool for tool in tools}

    async def call_tool(
        self,
        tool_name: str,
        payload: BaseModel | dict
    ) -> Any:
        await self.initialize()

        if tool_name not in (self._tools or {}):
            raise AgentExecutionError(
                f"{self.agent_name} agent is not authorized to use '{tool_name}'"
            )

        data = (
            payload.model_dump(mode="json")
            if isinstance(payload, BaseModel)
            else payload
        )

        try:
            result = await self._tools[tool_name].ainvoke(
                {"input_data": data}
            )
        except Exception as exc:
            raise AgentExecutionError(
                f"MCP tool '{tool_name}' failed: {type(exc).__name__}: {exc}"
            ) from exc

        return self._normalize_tool_result(result)
