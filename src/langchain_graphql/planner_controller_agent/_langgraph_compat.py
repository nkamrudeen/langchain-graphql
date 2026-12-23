"""Lazy/guarded LangGraph compatibility layer keeping [langgraph] strictly optional."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_INSTALL_HINT = (
    "planner_controller_agent requires the optional 'langgraph' extra. "
    'Install with: pip install "langchain-graphql[langgraph]"'
)


@dataclass(frozen=True, slots=True)
class LangGraphBindings:
    """Resolved LangGraph primitives loaded lazily at agent creation time."""

    StateGraph: Any
    START: Any
    END: Any
    ToolNode: Any
    Command: Any
    interrupt: Any
    GraphRecursionError: type[Exception]


def is_langgraph_available() -> bool:
    """Return True if langgraph is importable in the current environment."""
    try:
        from langgraph.errors import GraphRecursionError
        from langgraph.graph import StateGraph
        from langgraph.prebuilt import ToolNode
        from langgraph.types import Command
    except ImportError:
        return False
    return all(
        obj is not None for obj in (GraphRecursionError, StateGraph, ToolNode, Command)
    )


def require_langgraph() -> LangGraphBindings:
    """Lazily import LangGraph primitives or raise an actionable ImportError."""
    try:
        from langgraph.errors import GraphRecursionError
        from langgraph.graph import END, START, StateGraph
        from langgraph.prebuilt import ToolNode
        from langgraph.types import Command, interrupt
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc

    return LangGraphBindings(
        StateGraph=StateGraph,
        START=START,
        END=END,
        ToolNode=ToolNode,
        Command=Command,
        interrupt=interrupt,
        GraphRecursionError=GraphRecursionError,
    )
