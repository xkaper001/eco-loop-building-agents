"""One tool definition, two transports.

Tools are declared once with :func:`tool`. The same registry then feeds:

  * ``chat_tools()`` -- OpenAI-format tool schemas for the in-process hot path,
    where every millisecond of latency counts;
  * ``export_mcp(server)`` -- the identical callables registered on a FastMCP
    stdio server, so any MCP client (Claude Desktop, another agent) can drive the
    same building.

Declaring them twice would let the two surfaces drift, and a divergence between
"what the agent can do" and "what MCP exposes" is exactly the kind of bug that
only shows up in a demo.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def to_groq(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolRegistry:
    tools: dict[str, ToolSpec] = field(default_factory=dict)

    def tool(self, name: str, description: str, parameters: dict[str, Any]):
        """Decorator registering a callable as an agent tool."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            if name in self.tools:
                raise ValueError(f"tool {name!r} is already registered")
            self.tools[name] = ToolSpec(name, description, parameters, fn)
            return fn

        return decorator

    def chat_tools(self, only: list[str] | None = None) -> list[dict]:
        """OpenAI-format tool schemas, optionally narrowed to a subset.

        The narrowing matters: tool schemas are re-sent on every request, so
        shipping all seven into a control loop that only ever needs one wastes
        most of the token budget the provider rate-limits on.
        """
        names = only or list(self.tools)
        return [self.tools[n].to_groq() for n in names]

    def call(self, name: str, arguments: dict | str) -> Any:
        """Dispatch a tool call, returning a JSON-serialisable result.

        Tool errors are returned as data rather than raised: a malformed call from
        the model should give it something to correct, not tear down the loop.
        """
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError as exc:
                return {"error": f"arguments were not valid JSON: {exc}"}
        spec = self.tools.get(name)
        if spec is None:
            return {"error": f"unknown tool {name!r}", "available": list(self.tools)}
        try:
            sig = inspect.signature(spec.fn)
            accepted = {k: v for k, v in arguments.items() if k in sig.parameters}
            return spec.fn(**accepted)
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def export_mcp(self, server) -> None:
        """Register every tool on a FastMCP server instance."""
        for spec in self.tools.values():
            server.add_tool(
                spec.fn,
                name=spec.name,
                description=spec.description,
            )


REGISTRY = ToolRegistry()
tool = REGISTRY.tool
