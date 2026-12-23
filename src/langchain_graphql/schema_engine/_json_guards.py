"""Strictly iterative structural, depth, element, cycle, and byte guards for JSON and variables."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from langchain_graphql.schema_engine.errors import (
    CanonicalError,
    ErrorCategory,
    ErrorCode,
    SchemaEngineError,
    make_canonical_error,
)

_WHITESPACE_CHARS: frozenset[str] = frozenset({" ", "\t", "\n", "\r"})
_NUMBER_START_CHARS: frozenset[str] = frozenset("-0123456789")
_NUMBER_CONTINUATION_CHARS: frozenset[str] = frozenset("0123456789.eE+-")
_FALLBACK_MAX_INT_DIGITS: int = 4_300


@dataclass(frozen=True, slots=True)
class _ContainerLimitPolicy:
    """Parameterized error taxonomy and traversal caps for iterative JSON tree checks."""

    subject: str
    category: str
    limit_code: str
    structure_code: str
    max_bytes: int
    max_depth: int
    max_elements: int | None = None
    max_collection_len: int | None = None

    def limit_error(self, message: str) -> CanonicalError:
        """Build a canonical limit-exceeded error for this traversal policy."""
        return make_canonical_error(self.limit_code, self.category, message)

    def structure_error(self, message: str) -> CanonicalError:
        """Build a canonical structural error for this traversal policy."""
        return make_canonical_error(self.structure_code, self.category, message)


def _json_ingestion_error(message: str) -> SchemaEngineError:
    """Build a terminal SCHEMA_INGESTION_ERROR for malformed JSON payloads."""
    return SchemaEngineError(
        make_canonical_error(
            ErrorCode.SCHEMA_INGESTION_ERROR,
            ErrorCategory.TERMINAL,
            message,
        )
    )


def _json_limit_error(message: str) -> SchemaEngineError:
    """Build a terminal SCHEMA_LIMIT_EXCEEDED error for oversized JSON payloads."""
    return SchemaEngineError(
        make_canonical_error(
            ErrorCode.SCHEMA_LIMIT_EXCEEDED,
            ErrorCategory.TERMINAL,
            message,
        )
    )


def _skip_json_string(raw_text: str, start_index: int) -> int:
    """Advance past a double-quoted JSON string starting at start_index.

    Returns the index immediately after the closing quote, or ``-1`` if unterminated.
    """
    length = len(raw_text)
    index = start_index + 1
    while index < length:
        character = raw_text[index]
        if character == "\\":
            index += 2
            continue
        if character == '"':
            return index + 1
        index += 1
    return -1


def _skip_json_primitive(raw_text: str, start_index: int) -> int:
    """Advance past a JSON number, boolean, or null token.

    Returns the next index or ``-1`` if unrecognized.
    """
    character = raw_text[start_index]
    if character in _NUMBER_START_CHARS:
        index = start_index + 1
        length = len(raw_text)
        if character == "-" and (
            index >= length or not ("0" <= raw_text[index] <= "9")
        ):
            return -1
        while index < length and raw_text[index] in _NUMBER_CONTINUATION_CHARS:
            index += 1
        return index
    if raw_text.startswith("true", start_index):
        return start_index + 4
    if raw_text.startswith("false", start_index):
        return start_index + 5
    if raw_text.startswith("null", start_index):
        return start_index + 4
    return -1


def _advance_json_value(
    raw_text: str,
    index: int,
    *,
    state_stack: list[str],
    next_parent_state: str | None,
    elements: int,
    max_depth: int,
    max_elements: int,
) -> tuple[int, int]:
    """Consume one JSON value token and update stack state, depth, and element count."""
    character = raw_text[index]
    elements += 1
    if elements > max_elements:
        raise _json_limit_error("Introspection JSON exceeded maximum element limit.")

    if character in {"{", "["}:
        if next_parent_state is not None:
            state_stack[-1] = next_parent_state
        state_stack.append("obj_key_or_end" if character == "{" else "arr_val_or_end")
        if len(state_stack) > max_depth:
            raise _json_limit_error(
                "Introspection JSON exceeded maximum nesting depth."
            )
        return index + 1, elements

    if character == '"':
        next_index = _skip_json_string(raw_text, index)
        if next_index < 0:
            raise _json_ingestion_error(
                "Introspection JSON contains an unterminated string."
            )
    else:
        next_index = _skip_json_primitive(raw_text, index)
        if next_index < 0:
            raise _json_ingestion_error(
                "Introspection JSON contains an unrecognized token."
            )

    if next_parent_state is not None:
        state_stack[-1] = next_parent_state
    return next_index, elements


def _advance_container_state(
    raw_text: str,
    index: int,
    state_stack: list[str],
) -> int:
    """Advance non-value object/array delimiter and key states in the JSON scanner."""
    character = raw_text[index]
    current_state = state_stack[-1]

    if current_state == "obj_key_or_end":
        if character == "}":
            state_stack.pop()
            return index + 1
        if character == '"':
            next_index = _skip_json_string(raw_text, index)
            if next_index < 0:
                raise _json_ingestion_error(
                    "Introspection JSON contains an unterminated string."
                )
            state_stack[-1] = "obj_colon"
            return next_index
        raise _json_ingestion_error(
            "Introspection JSON object contains an unexpected token."
        )

    if current_state == "obj_colon":
        if character != ":":
            raise _json_ingestion_error(
                "Introspection JSON object is missing a colon separator."
            )
        state_stack[-1] = "obj_val"
        return index + 1

    if current_state == "obj_comma_or_end":
        if character == "}":
            state_stack.pop()
            return index + 1
        if character == ",":
            state_stack[-1] = "obj_key_or_end"
            return index + 1
        raise _json_ingestion_error(
            "Introspection JSON object contains an unexpected token."
        )

    if current_state == "arr_comma_or_end":
        if character == "]":
            state_stack.pop()
            return index + 1
        if character == ",":
            state_stack[-1] = "arr_val_or_end"
            return index + 1
        raise _json_ingestion_error(
            "Introspection JSON array contains an unexpected token."
        )

    raise _json_ingestion_error(
        "Introspection JSON scanner encountered an invalid state."
    )


def scan_json_text_limits(
    raw_text: str,
    *,
    max_depth: int,
    max_elements: int,
) -> None:
    """Enforce JSON nesting depth and element count iteratively before json.loads().

    Raises ``SchemaEngineError(SCHEMA_LIMIT_EXCEEDED)`` if either limit is breached,
    and ``SchemaEngineError(SCHEMA_INGESTION_ERROR)`` on unrecognized or malformed tokens.
    """
    length = len(raw_text)
    index = 0
    elements = 0
    state_stack: list[str] = []
    expecting_root_value = True

    while index < length:
        character = raw_text[index]
        if character in _WHITESPACE_CHARS:
            index += 1
            continue

        if not state_stack:
            if not expecting_root_value:
                raise _json_ingestion_error(
                    "Introspection JSON contains unexpected trailing tokens."
                )
            expecting_root_value = False
            index, elements = _advance_json_value(
                raw_text,
                index,
                state_stack=state_stack,
                next_parent_state=None,
                elements=elements,
                max_depth=max_depth,
                max_elements=max_elements,
            )
            continue

        current_state = state_stack[-1]
        if current_state in {"obj_val", "arr_val_or_end"}:
            if current_state == "arr_val_or_end" and character == "]":
                state_stack.pop()
                index += 1
                continue
            next_parent_state = (
                "obj_comma_or_end" if current_state == "obj_val" else "arr_comma_or_end"
            )
            index, elements = _advance_json_value(
                raw_text,
                index,
                state_stack=state_stack,
                next_parent_state=next_parent_state,
                elements=elements,
                max_depth=max_depth,
                max_elements=max_elements,
            )
            continue

        index = _advance_container_state(raw_text, index, state_stack)


def _estimate_scalar_json_bytes(value: Any) -> int | None:
    """Return estimated UTF-8 JSON byte length for a JSON scalar, or None if invalid."""
    if value is None:
        return 4
    if isinstance(value, bool):
        return 4 if value else 5
    if isinstance(value, int):
        digit_count = max(1, (abs(value).bit_length() * 30103) // 100000 + 1)
        configured_digit_limit = sys.get_int_max_str_digits()
        effective_digit_limit = (
            configured_digit_limit
            if configured_digit_limit > 0
            else _FALLBACK_MAX_INT_DIGITS
        )
        if digit_count > effective_digit_limit:
            return None
        return (1 if value < 0 else 0) + digit_count
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return len(repr(value))
    if isinstance(value, str):
        try:
            return len(value.encode("utf-8")) + 2
        except UnicodeEncodeError:
            return None
    return None


def _validate_mapping_node(
    node: Mapping[Any, Any],
    *,
    depth: int,
    elements: int,
    estimated_bytes: int,
    active_path: set[int],
    work_stack: list[tuple[bool, Any, int]],
    policy: _ContainerLimitPolicy,
) -> tuple[int, CanonicalError | None]:
    """Validate cycle, depth, length, key, and byte limits for one Mapping node."""
    container_id = id(node)
    if container_id in active_path:
        return estimated_bytes, policy.structure_error(
            f"{policy.subject} contains a cyclic mapping reference."
        )
    if depth > policy.max_depth:
        return estimated_bytes, policy.limit_error(
            f"{policy.subject} exceeded maximum nesting depth."
        )

    entry_count = len(node)
    if (
        policy.max_collection_len is not None
        and entry_count > policy.max_collection_len
    ):
        return estimated_bytes, policy.limit_error(
            f"{policy.subject} mapping exceeded maximum collection length."
        )
    if policy.max_elements is not None and elements + entry_count > policy.max_elements:
        return estimated_bytes, policy.limit_error(
            f"{policy.subject} exceeded maximum element limit."
        )

    active_path.add(container_id)
    work_stack.append((True, container_id, depth))

    estimated_bytes += 2 + max(0, entry_count - 1)
    if estimated_bytes > policy.max_bytes:
        return estimated_bytes, policy.limit_error(
            f"{policy.subject} exceeded maximum byte limit."
        )

    next_depth = depth + 1
    for entry_key, entry_value in node.items():
        if not isinstance(entry_key, str):
            return estimated_bytes, policy.structure_error(
                f"{policy.subject} mapping keys must be strings."
            )
        if estimated_bytes + len(entry_key) + 3 > policy.max_bytes:
            return estimated_bytes, policy.limit_error(
                f"{policy.subject} exceeded maximum byte limit."
            )
        try:
            encoded_key_length = len(entry_key.encode("utf-8"))
        except UnicodeEncodeError:
            return estimated_bytes, policy.structure_error(
                f"{policy.subject} mapping keys must be valid UTF-8 strings."
            )
        estimated_bytes += encoded_key_length + 3
        if estimated_bytes > policy.max_bytes:
            return estimated_bytes, policy.limit_error(
                f"{policy.subject} exceeded maximum byte limit."
            )
        work_stack.append((False, entry_value, next_depth))

    return estimated_bytes, None


def _validate_sequence_node(
    node: list[Any] | tuple[Any, ...],
    *,
    depth: int,
    elements: int,
    estimated_bytes: int,
    active_path: set[int],
    work_stack: list[tuple[bool, Any, int]],
    policy: _ContainerLimitPolicy,
) -> tuple[int, CanonicalError | None]:
    """Validate cycle, depth, length, and byte limits for one list/tuple node."""
    container_id = id(node)
    if container_id in active_path:
        return estimated_bytes, policy.structure_error(
            f"{policy.subject} contains a cyclic sequence reference."
        )
    if depth > policy.max_depth:
        return estimated_bytes, policy.limit_error(
            f"{policy.subject} exceeded maximum nesting depth."
        )

    item_count = len(node)
    if policy.max_collection_len is not None and item_count > policy.max_collection_len:
        return estimated_bytes, policy.limit_error(
            f"{policy.subject} sequence exceeded maximum collection length."
        )
    if policy.max_elements is not None and elements + item_count > policy.max_elements:
        return estimated_bytes, policy.limit_error(
            f"{policy.subject} exceeded maximum element limit."
        )

    active_path.add(container_id)
    work_stack.append((True, container_id, depth))

    estimated_bytes += 2 + max(0, item_count - 1)
    if estimated_bytes > policy.max_bytes:
        return estimated_bytes, policy.limit_error(
            f"{policy.subject} exceeded maximum byte limit."
        )

    next_depth = depth + 1
    for item in node:
        work_stack.append((False, item, next_depth))

    return estimated_bytes, None


def _validate_scalar_node(
    node: Any,
    *,
    estimated_bytes: int,
    policy: _ContainerLimitPolicy,
) -> tuple[int, CanonicalError | None]:
    """Validate JSON compatibility and byte limits for one scalar leaf node."""
    if isinstance(node, str) and estimated_bytes + len(node) + 2 > policy.max_bytes:
        return estimated_bytes, policy.limit_error(
            f"{policy.subject} exceeded maximum byte limit."
        )
    scalar_bytes = _estimate_scalar_json_bytes(node)
    if scalar_bytes is None:
        return estimated_bytes, policy.structure_error(
            f"{policy.subject} contains a non-JSON-compatible value."
        )
    estimated_bytes += scalar_bytes
    if estimated_bytes > policy.max_bytes:
        return estimated_bytes, policy.limit_error(
            f"{policy.subject} exceeded maximum byte limit."
        )
    return estimated_bytes, None


def _validate_json_container_tree(
    root: Mapping[Any, Any],
    *,
    policy: _ContainerLimitPolicy,
) -> CanonicalError | None:
    """Iteratively validate cycles, depth, elements, collection length, and bytes."""
    active_path: set[int] = set()
    work_stack: list[tuple[bool, Any, int]] = [(False, root, 1)]
    elements = 0
    estimated_bytes = 0

    while work_stack:
        is_exit, node, depth = work_stack.pop()
        if is_exit:
            active_path.discard(node)
            continue

        if policy.max_elements is not None:
            elements += 1
            if elements > policy.max_elements:
                return policy.limit_error(
                    f"{policy.subject} exceeded maximum element limit."
                )

        if isinstance(node, Mapping):
            estimated_bytes, error = _validate_mapping_node(
                node,
                depth=depth,
                elements=elements,
                estimated_bytes=estimated_bytes,
                active_path=active_path,
                work_stack=work_stack,
                policy=policy,
            )
        elif isinstance(node, (list, tuple)):
            estimated_bytes, error = _validate_sequence_node(
                node,
                depth=depth,
                elements=elements,
                estimated_bytes=estimated_bytes,
                active_path=active_path,
                work_stack=work_stack,
                policy=policy,
            )
        else:
            estimated_bytes, error = _validate_scalar_node(
                node,
                estimated_bytes=estimated_bytes,
                policy=policy,
            )

        if error is not None:
            return error

    return None


def validate_introspection_mapping_limits(
    payload: Mapping[str, Any],
    *,
    max_bytes: int,
    max_depth: int,
    max_elements: int,
) -> None:
    """Iteratively validate byte, depth, element, and cycle bounds on a Mapping payload."""
    error = _validate_json_container_tree(
        payload,
        policy=_ContainerLimitPolicy(
            subject="Introspection payload",
            category=ErrorCategory.TERMINAL,
            limit_code=ErrorCode.SCHEMA_LIMIT_EXCEEDED,
            structure_code=ErrorCode.SCHEMA_INGESTION_ERROR,
            max_bytes=max_bytes,
            max_depth=max_depth,
            max_elements=max_elements,
        ),
    )
    if error is not None:
        raise SchemaEngineError(error)


def validate_variables_structure_and_limits(
    variables: Any,
    *,
    max_bytes: int,
    max_depth: int,
    max_collection_len: int,
) -> CanonicalError | None:
    """Iteratively validate variables JSON structure, cycles, depth, length, and bytes.

    Returns ``None`` if valid, or a redacted ``agent_correctable`` ``CanonicalError``.
    """
    if not isinstance(variables, Mapping):
        return make_canonical_error(
            ErrorCode.VARIABLES_INVALID_STRUCTURE,
            ErrorCategory.AGENT_CORRECTABLE,
            "Variables must be a JSON-compatible mapping.",
        )

    return _validate_json_container_tree(
        variables,
        policy=_ContainerLimitPolicy(
            subject="Variables",
            category=ErrorCategory.AGENT_CORRECTABLE,
            limit_code=ErrorCode.VARIABLES_LIMIT_EXCEEDED,
            structure_code=ErrorCode.VARIABLES_INVALID_STRUCTURE,
            max_bytes=max_bytes,
            max_depth=max_depth,
            max_collection_len=max_collection_len,
        ),
    )


def freeze_json_value(value: Any) -> Any:
    """Iteratively freeze nested mappings into MappingProxyType and lists into tuples."""
    if not isinstance(value, (Mapping, list, tuple)):
        return value

    # Each frame is (node, ready_to_assemble): expand children first, then assemble.
    result_stack: list[Any] = []
    work_stack: list[tuple[Any, bool]] = [(value, False)]

    while work_stack:
        current, ready_to_assemble = work_stack.pop()
        if not ready_to_assemble:
            if isinstance(current, Mapping):
                keys = list(current.keys())
                work_stack.append((("mapping", keys), True))
                for key in reversed(keys):
                    work_stack.append((current[key], False))
            elif isinstance(current, (list, tuple)):
                length = len(current)
                work_stack.append((("sequence", length), True))
                for item in reversed(current):
                    work_stack.append((item, False))
            else:
                result_stack.append(current)
        else:
            kind, container_metadata = current
            if kind == "mapping":
                keys = container_metadata
                count = len(keys)
                frozen_values = result_stack[-count:] if count else []
                if count:
                    del result_stack[-count:]
                result_stack.append(
                    MappingProxyType(dict(zip(keys, frozen_values, strict=True)))
                )
            else:
                count = container_metadata
                frozen_items = result_stack[-count:] if count else []
                if count:
                    del result_stack[-count:]
                result_stack.append(tuple(frozen_items))

    return result_stack[0]
