"""Internal graphql-core 3.2.x / 3.3.x compatibility shim for schema_engine."""

from __future__ import annotations

import inspect
from collections.abc import Collection, Mapping
from typing import Any

import graphql
from graphql import (
    DocumentNode,
    GraphQLArgument,
    GraphQLError,
    GraphQLInputField,
    GraphQLSchema,
    GraphQLSyntaxError,
    Undefined,
    VariableDefinitionNode,
    lexicographic_sort_schema,
    print_ast,
    print_schema,
    value_from_ast,
)
from graphql.execution.values import get_variable_values

from langchain_graphql.schema_engine.models import OperationType

_PARSE_PARAMETER_NAMES: frozenset[str] = frozenset(
    inspect.signature(graphql.parse).parameters.keys()
)
_GET_VARIABLE_VALUES_PARAMETER_NAMES: frozenset[str] = frozenset(
    inspect.signature(get_variable_values).parameters.keys()
)


def parse_document(
    source: str,
    *,
    max_tokens: int,
    max_comments: int,
    max_source_length: int | None = None,
) -> DocumentNode:
    """Parse a GraphQL document using 3.2.x/3.3.x comment-safe lexer bounds.

    Prefers ``max_lexical_tokens`` and ``max_comments`` (plus ``max_source_length``
    when available), falling back to ``max_tokens`` only when ``max_lexical_tokens``
    is absent from ``graphql.parse``.
    """
    parse_kwargs: dict[str, Any] = {}
    if "max_lexical_tokens" in _PARSE_PARAMETER_NAMES:
        parse_kwargs["max_lexical_tokens"] = max_tokens
    elif "max_tokens" in _PARSE_PARAMETER_NAMES:
        parse_kwargs["max_tokens"] = max_tokens

    if "max_comments" in _PARSE_PARAMETER_NAMES:
        parse_kwargs["max_comments"] = max_comments

    if max_source_length is not None and "max_source_length" in _PARSE_PARAMETER_NAMES:
        parse_kwargs["max_source_length"] = max_source_length

    return graphql.parse(source, **parse_kwargs)


def is_token_or_comment_limit_error(error: GraphQLError) -> bool:
    """Return True when a GraphQLSyntaxError came from lexer token/comment bounds."""
    if not isinstance(error, GraphQLSyntaxError):
        return False
    message_lower = error.message.lower()
    if "document contains more than" in message_lower and (
        "token" in message_lower or "comment" in message_lower
    ):
        return True
    return "maximum source length" in message_lower or "source length" in message_lower


def is_recursion_or_nesting_error(exception: BaseException) -> bool:
    """Return True when an exception or its cause chain represents recursion/nesting overflow.

    Handles both direct ``RecursionError`` and ``graphql-core`` 3.3.x wrapped
    syntax/thunk errors (such as ``Document is nested too deeply`` or
    ``TypeError`` chaining a ``RecursionError``).
    """
    visited: set[int] = set()
    stack: list[BaseException] = [exception]
    while stack:
        current = stack.pop()
        current_id = id(current)
        if current_id in visited:
            continue
        visited.add(current_id)
        if isinstance(current, RecursionError):
            return True
        if isinstance(current, GraphQLError):
            message_lower = current.message.lower()
            if (
                "nested too deeply" in message_lower
                or "maximum recursion depth" in message_lower
            ):
                return True
        elif "maximum recursion depth" in str(current).lower():
            return True

        for linked in (
            current.__cause__,
            current.__context__,
            getattr(current, "original_error", None),
        ):
            if isinstance(linked, BaseException) and id(linked) not in visited:
                stack.append(linked)
    return False


def validate_graphql_document(
    schema: GraphQLSchema,
    document: DocumentNode,
    *,
    max_errors: int,
) -> list[GraphQLError]:
    """Run bounded graphql-core schema validation on a parsed document."""
    return list(graphql.validate(schema, document, max_errors=max_errors))


def coerce_variable_values(
    schema: GraphQLSchema,
    variable_definitions: Collection[VariableDefinitionNode],
    raw_inputs: dict[str, Any],
    *,
    max_errors: int | None = None,
) -> tuple[dict[str, Any] | None, list[GraphQLError]]:
    """Coerce GraphQL variables across graphql-core 3.2.x and 3.3.x return shapes.

    Returns ``(coerced_dict, [])`` on success or ``(None, errors)`` on failure.
    """
    call_kwargs: dict[str, Any] = {}
    if max_errors is not None and "max_errors" in _GET_VARIABLE_VALUES_PARAMETER_NAMES:
        call_kwargs["max_errors"] = max_errors

    outcome: Any = get_variable_values(
        schema,
        variable_definitions,
        raw_inputs,
        **call_kwargs,
    )

    # graphql-core 3.3.x returns list[GraphQLError] on error or VariableValues on success.
    if isinstance(outcome, list):
        return None, list(outcome)

    # graphql-core 3.2.x returns CoercedVariableValues(errors, coerced).
    errors_attribute = getattr(outcome, "errors", None)
    if errors_attribute:
        return None, list(errors_attribute)

    coerced_attribute = getattr(outcome, "coerced", None)
    if isinstance(coerced_attribute, Mapping):
        return dict(coerced_attribute), []
    return None, [
        GraphQLError("Unexpected variable coercion outcome from graphql-core.")
    ]


def canonical_schema_sdl(schema: GraphQLSchema) -> str:
    """Render a deterministic, branch-stable canonical SDL for schema fingerprinting."""
    sorted_schema = lexicographic_sort_schema(schema)
    rendered = print_schema(sorted_schema).replace("\r\n", "\n")
    normalized_lines = [line.rstrip() for line in rendered.split("\n")]
    return "\n".join(normalized_lines).strip()


def print_normalized_ast(document: DocumentNode) -> str:
    """Print a GraphQL document AST into canonical LF-normalized text."""
    return print_ast(document).replace("\r\n", "\n").strip()


def extract_default_value(
    input_item: GraphQLArgument | GraphQLInputField,
) -> tuple[bool, Any]:
    """Extract ``(has_default, python_value)`` across graphql-core 3.2.x and 3.3.x."""
    default_container = getattr(input_item, "default", None)
    if default_container is not None:
        raw_value = getattr(default_container, "value", Undefined)
        if raw_value is not Undefined:
            return True, raw_value
        literal_node = getattr(default_container, "literal", None)
        if literal_node is not None:
            coerced = value_from_ast(literal_node, input_item.type)
            if coerced is not Undefined:
                return True, coerced
            return True, print_ast(literal_node)
        return True, None

    legacy_default = getattr(input_item, "default_value", Undefined)
    if legacy_default is not Undefined:
        return True, legacy_default

    ast_node = getattr(input_item, "ast_node", None)
    if ast_node is not None:
        ast_default = getattr(ast_node, "default_value", None)
        if ast_default is not None:
            coerced = value_from_ast(ast_default, input_item.type)
            if coerced is not Undefined:
                return True, coerced
            return True, print_ast(ast_default)

    return False, None


def normalize_operation_type(raw_value: Any) -> OperationType | None:
    """Normalize an OperationType, string, or graphql.OperationType to OperationType.

    Returns ``None`` for subscription or any unrecognized value.
    """
    if isinstance(raw_value, OperationType):
        return raw_value
    if isinstance(raw_value, graphql.OperationType):
        if raw_value is graphql.OperationType.QUERY:
            return OperationType.QUERY
        if raw_value is graphql.OperationType.MUTATION:
            return OperationType.MUTATION
        return None
    if isinstance(raw_value, str):
        if raw_value == OperationType.QUERY.value:
            return OperationType.QUERY
        if raw_value == OperationType.MUTATION.value:
            return OperationType.MUTATION
    return None
