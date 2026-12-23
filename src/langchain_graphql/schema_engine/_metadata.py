"""Uniform metadata omission, sanitization, and signature formatting for catalog views."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from langchain_graphql.schema_engine.models import ArgumentView

MetadataPolicyMode = Literal["omit", "sanitize", "raw"]


def _sanitize_string(raw_text: str, *, max_chars: int) -> str:
    """Strip ASCII control characters, normalize whitespace, and cap string length."""
    cleaned_chars: list[str] = []
    for character in raw_text:
        code_point = ord(character)
        if character in {"\n", "\r", "\t"}:
            cleaned_chars.append(" ")
        elif code_point < 32 or code_point == 127:
            continue
        else:
            cleaned_chars.append(character)
    collapsed = " ".join("".join(cleaned_chars).split())
    return collapsed[:max_chars]


def apply_metadata_text(
    raw_text: str | None,
    *,
    metadata_policy: MetadataPolicyMode,
    max_chars: int,
) -> str | None:
    """Apply metadata_policy ('omit' | 'sanitize' | 'raw') to a description or reason."""
    if raw_text is None or metadata_policy == "omit":
        return None
    if metadata_policy == "raw":
        return raw_text
    return _sanitize_string(raw_text, max_chars=max_chars)


def apply_metadata_default_value(
    has_default: bool,
    raw_value: Any,
    *,
    metadata_policy: MetadataPolicyMode,
    max_chars: int,
) -> Any:
    """Iteratively apply metadata_policy to scalar or nested compound default values."""
    if not has_default or metadata_policy == "omit":
        return None

    result_stack: list[Any] = []
    work_stack: list[tuple[Any, bool]] = [(raw_value, False)]

    while work_stack:
        current, ready_to_assemble = work_stack.pop()
        if not ready_to_assemble:
            if isinstance(current, Mapping):
                raw_keys = list(current.keys())
                processed_keys = [
                    _sanitize_string(str(key), max_chars=max_chars)
                    if metadata_policy == "sanitize"
                    else str(key)
                    for key in raw_keys
                ]
                work_stack.append((("mapping", processed_keys), True))
                for key in reversed(raw_keys):
                    work_stack.append((current[key], False))
            elif isinstance(current, (list, tuple)):
                work_stack.append((("sequence", len(current)), True))
                for item in reversed(current):
                    work_stack.append((item, False))
            elif isinstance(current, str):
                result_stack.append(
                    _sanitize_string(current, max_chars=max_chars)
                    if metadata_policy == "sanitize"
                    else current
                )
            else:
                result_stack.append(current)
        else:
            kind, container_metadata = current
            if kind == "mapping":
                keys: list[str] = container_metadata
                count = len(keys)
                values = result_stack[-count:] if count else []
                if count:
                    del result_stack[-count:]
                result_stack.append(dict(zip(keys, values, strict=True)))
            else:
                count = container_metadata
                items = result_stack[-count:] if count else []
                if count:
                    del result_stack[-count:]
                result_stack.append(list(items))

    return result_stack[0]


def format_default_literal(value: Any) -> str:
    """Iteratively format a Python default value into a deterministic GraphQL literal."""
    result_stack: list[str] = []
    work_stack: list[tuple[Any, bool]] = [(value, False)]

    while work_stack:
        current, ready_to_assemble = work_stack.pop()
        if not ready_to_assemble:
            if isinstance(current, Mapping):
                sorted_keys = sorted(str(key) for key in current)
                work_stack.append((("mapping", sorted_keys), True))
                for key in reversed(sorted_keys):
                    work_stack.append((current[key], False))
            elif isinstance(current, (list, tuple)):
                work_stack.append((("sequence", len(current)), True))
                for item in reversed(current):
                    work_stack.append((item, False))
            elif current is None:
                result_stack.append("null")
            elif isinstance(current, bool):
                result_stack.append("true" if current else "false")
            elif isinstance(current, str):
                result_stack.append(json.dumps(current, ensure_ascii=False))
            else:
                result_stack.append(str(current))
        else:
            kind, container_metadata = current
            if kind == "mapping":
                keys: list[str] = container_metadata
                count = len(keys)
                rendered_values = result_stack[-count:] if count else []
                if count:
                    del result_stack[-count:]
                pairs = [
                    f"{key}: {rendered}"
                    for key, rendered in zip(keys, rendered_values, strict=True)
                ]
                result_stack.append("{" + ", ".join(pairs) + "}")
            else:
                count = container_metadata
                rendered_items = result_stack[-count:] if count else []
                if count:
                    del result_stack[-count:]
                result_stack.append("[" + ", ".join(rendered_items) + "]")

    return result_stack[0]


def format_operation_signature(
    name: str,
    arguments: Sequence[ArgumentView],
    return_type: str,
    *,
    metadata_policy: MetadataPolicyMode,
) -> str:
    """Format a compact GraphQL operation signature honoring metadata_policy."""
    if not arguments:
        return f"{name}: {return_type}"

    rendered_arguments: list[str] = []
    for argument in arguments:
        if argument.has_default and metadata_policy != "omit":
            literal = format_default_literal(argument.default_value)
            rendered_arguments.append(
                f"{argument.name}: {argument.type_repr} = {literal}"
            )
        else:
            rendered_arguments.append(f"{argument.name}: {argument.type_repr}")

    return f"{name}({', '.join(rendered_arguments)}): {return_type}"
