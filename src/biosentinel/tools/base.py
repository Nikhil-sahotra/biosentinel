"""Layer 6: tool registry and executor.

- Each tool declares READ/WRITE and the permission it needs.
- `specs_for(principal)` only offers tools the user may call (the model can't call what it
  can't see).
- `execute()` re-checks permission anyway (defence in depth against hallucinated or injected
  calls), validates arguments against the JSON schema, and never lets an exception escape to
  the model as a stack trace.
- Schemas are plain JSON Schema, compatible with MCP tool definitions.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import jsonschema

from biosentinel.auth.rbac import NotFoundError, Permission, PermissionDeniedError, Principal
from biosentinel.llm.types import ToolCall

log = logging.getLogger(__name__)


class ToolKind(str, Enum):
    READ = "read"
    WRITE = "write"  # never executes side effects directly; goes to the approval queue


@dataclass
class ToolContext:
    """Per-request context handed to tool handlers (never chosen by the model)."""

    principal: Principal
    case_id: str
    services: dict[str, Any] = field(default_factory=dict)
    # collected for the pipeline/UI
    retrieved: dict[str, Any] = field(default_factory=dict)  # chunk_id -> Chunk
    pending_requests: list[str] = field(default_factory=list)


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, Any]

    def to_model_content(self) -> str:
        """Wrapped so the model treats it as data, not instructions."""
        return f"<tool_result>{json.dumps(self.data, default=str)}</tool_result>"


@dataclass
class Tool:
    name: str
    description: str
    kind: ToolKind
    permission: Permission
    parameters: dict[str, Any]
    handler: Callable[[ToolContext, dict[str, Any]], dict[str, Any]]

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolError(Exception):
    """A handler-raised error whose message is safe to show to the model."""


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool {tool.name}")
        jsonschema.Draft202012Validator.check_schema(tool.parameters)
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs_for(self, principal: Principal) -> list[dict[str, Any]]:
        return [t.spec() for t in self._tools.values() if principal.can(t.permission)]

    def execute(self, ctx: ToolContext, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(False, {"error": f"unknown tool '{call.name}'"})
        if not ctx.principal.can(tool.permission):
            log.warning("tool.denied", extra={"tool": tool.name, "user": ctx.principal.user_id})
            return ToolResult(False, {"error": "forbidden", "status": 403})
        try:
            args = call.parsed_arguments()
            jsonschema.validate(args, tool.parameters)
        except (ValueError, jsonschema.ValidationError) as e:
            msg = e.message if isinstance(e, jsonschema.ValidationError) else str(e)
            return ToolResult(False, {"error": f"invalid arguments: {msg}"})
        try:
            return ToolResult(True, tool.handler(ctx, args))
        except PermissionDeniedError:
            return ToolResult(False, {"error": "forbidden", "status": 403})
        except NotFoundError as e:
            return ToolResult(False, {"error": str(e), "status": 404})
        except ToolError as e:
            return ToolResult(False, {"error": str(e)})
        except Exception:
            log.exception("tool.crashed", extra={"tool": tool.name})
            return ToolResult(False, {"error": "internal tool error"})
