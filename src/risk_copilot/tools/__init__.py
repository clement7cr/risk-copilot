"""Read-only tools exposed to the agent (and to MCP clients)."""

from __future__ import annotations

from .calc import CALC_TOOL
from .capital_tools import CapitalTools
from .pnl_tools import PnLTools
from .registry import Tool, Toolbox, ToolError, ToolResult


def build_tools(world) -> list[Tool]:
    tools = PnLTools(world.view).tools()
    if world.capital is not None:
        tools += CapitalTools(world.capital, world.view.dates).tools()
    return tools + [CALC_TOOL]


__all__ = ["Tool", "ToolError", "Toolbox", "ToolResult", "PnLTools", "CapitalTools", "CALC_TOOL", "build_tools"]
