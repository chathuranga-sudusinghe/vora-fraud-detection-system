from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    name: str
    ok: bool
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class AgentOutput:
    decision: str
    risk_level: str
    reasoning: str
    tool_used: str
    requires_human_approval: bool
    confidence: str
    limitations: str
    steps_used: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
