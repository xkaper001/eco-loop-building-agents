"""MCP stdio server exposing the same building tools the in-process agent uses.

`ecoloop ai` binds the tool registry directly in-process, because a control loop
should not pay IPC latency on every window. This module publishes that identical
registry over MCP so any external client can drive the building too.

Both surfaces come from one registry, so they cannot drift apart.

Run it with `ecoloop mcp`, or point an MCP client at:

    {"command": "uv", "args": ["run", "ecoloop", "mcp"], "cwd": "<repo>"}
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .tools import building, diagnostics  # noqa: F401  (register tools on import)
from .tools.registry import REGISTRY


def build_server() -> FastMCP:
    server = FastMCP(
        "ecoloop",
        instructions=(
            "Tools for observing and controlling a small office building simulated "
            "in EnergyPlus. get_building_state and get_grid_signal require a live "
            "simulation (start one with `ecoloop ai`); get_building_info, "
            "read_error_log, patch_idf, and run_simulation work at any time."
        ),
    )
    REGISTRY.export_mcp(server)
    return server


def main() -> None:
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()
