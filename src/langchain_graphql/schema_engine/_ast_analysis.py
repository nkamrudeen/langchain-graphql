"""Iterative AST and fragment-DAG analysis stages (Stages 3-6 and Stage 9) for QueryValidator."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import graphql
from graphql import (
    DocumentNode,
    FieldNode,
    FragmentDefinitionNode,
    FragmentSpreadNode,
    GraphQLObjectType,
    GraphQLSchema,
    InlineFragmentNode,
    OperationDefinitionNode,
    SelectionSetNode,
    is_abstract_type,
)

from langchain_graphql.schema_engine._graphql_compat import normalize_operation_type
from langchain_graphql.schema_engine.errors import (
    CanonicalError,
    ErrorCategory,
    ErrorCode,
    make_canonical_error,
)
from langchain_graphql.schema_engine.models import (
    OperationType,
    SchemaPolicy,
    ValidationLimits,
)


@dataclass(frozen=True, slots=True)
class FragmentGraph:
    """Validated acyclic fragment definitions, spreads, and topological order."""

    fragments_by_name: dict[str, FragmentDefinitionNode]
    dependencies_by_name: dict[str, tuple[str, ...]]
    topological_order: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ResolvedOperationContext:
    """Disambiguated operation metadata produced by Stage 6 pure-AST gating."""

    operations: tuple[OperationDefinitionNode, ...]
    selected_operation: OperationDefinitionNode
    resolved_operation_name: str | None
    selected_operation_type: OperationType
    effective_allowed_types: frozenset[OperationType]


def _collect_direct_fragment_spreads(selection_set: SelectionSetNode) -> list[str]:
    """Iteratively collect all FragmentSpreadNode names directly inside a selection set tree."""
    spreads: list[str] = []
    stack: list[SelectionSetNode] = [selection_set]
    while stack:
        current_set = stack.pop()
        for selection in current_set.selections:
            if isinstance(selection, FragmentSpreadNode):
                spreads.append(selection.name.value)
            elif (
                isinstance(selection, (FieldNode, InlineFragmentNode))
                and selection.selection_set is not None
            ):
                stack.append(selection.selection_set)
    return spreads


def check_fragment_integrity(
    document: DocumentNode,
) -> tuple[dict[str, FragmentDefinitionNode] | None, CanonicalError | None]:
    """Stage 3: Reject duplicate fragment definitions and unknown fragment spreads."""
    fragments_by_name: dict[str, FragmentDefinitionNode] = {}
    for definition in document.definitions:
        if isinstance(definition, FragmentDefinitionNode):
            fragment_name = definition.name.value
            if fragment_name in fragments_by_name:
                return None, make_canonical_error(
                    ErrorCode.QUERY_FRAGMENT_ERROR,
                    ErrorCategory.AGENT_CORRECTABLE,
                    f"Duplicate fragment definition '{fragment_name}'.",
                )
            fragments_by_name[fragment_name] = definition

    for definition in document.definitions:
        if isinstance(definition, (OperationDefinitionNode, FragmentDefinitionNode)):
            for spread_name in _collect_direct_fragment_spreads(
                definition.selection_set
            ):
                if spread_name not in fragments_by_name:
                    return None, make_canonical_error(
                        ErrorCode.QUERY_FRAGMENT_ERROR,
                        ErrorCategory.AGENT_CORRECTABLE,
                        f"Unknown fragment spread '{spread_name}'.",
                    )

    return fragments_by_name, None


def detect_fragment_cycles(
    fragments_by_name: dict[str, FragmentDefinitionNode],
) -> tuple[FragmentGraph | None, CanonicalError | None]:
    """Stage 4: Run iterative 3-color DFS over fragment spreads to reject cycles."""
    dependencies_by_name: dict[str, tuple[str, ...]] = {}
    for fragment_name, fragment_definition in fragments_by_name.items():
        spreads = _collect_direct_fragment_spreads(fragment_definition.selection_set)
        dependencies_by_name[fragment_name] = tuple(dict.fromkeys(spreads))

    # Color coding: 0 = unvisited, 1 = visiting (on active stack), 2 = visited
    colors: dict[str, int] = {name: 0 for name in fragments_by_name}
    post_order: list[str] = []

    for start_name in fragments_by_name:
        if colors[start_name] != 0:
            continue
        dfs_stack: list[tuple[str, int]] = [(start_name, 0)]
        colors[start_name] = 1

        while dfs_stack:
            node_name, edge_index = dfs_stack[-1]
            neighbors = dependencies_by_name[node_name]
            if edge_index < len(neighbors):
                dfs_stack[-1] = (node_name, edge_index + 1)
                neighbor = neighbors[edge_index]
                neighbor_color = colors[neighbor]
                if neighbor_color == 1:
                    return None, make_canonical_error(
                        ErrorCode.QUERY_FRAGMENT_CYCLE,
                        ErrorCategory.AGENT_CORRECTABLE,
                        f"Cyclic fragment spread detected involving '{neighbor}'.",
                    )
                if neighbor_color == 0:
                    colors[neighbor] = 1
                    dfs_stack.append((neighbor, 0))
            else:
                colors[node_name] = 2
                post_order.append(node_name)
                dfs_stack.pop()

    return (
        FragmentGraph(
            fragments_by_name=fragments_by_name,
            dependencies_by_name=dependencies_by_name,
            topological_order=tuple(post_order),
        ),
        None,
    )


def _saturating_add(left: int, right: int, ceiling: int) -> int:
    """Return min(ceiling, left + right) without unbounded integer growth."""
    total = left + right
    return ceiling if total > ceiling else total


def _evaluate_selection_set_metrics(
    selection_set: SelectionSetNode,
    fragment_metrics: dict[str, tuple[int, int, int]],
    limits: ValidationLimits,
) -> tuple[int, int, int]:
    """Iteratively compute (max_depth, expanded_selections, alias_count) with saturation."""
    depth_ceiling = limits.max_depth + 1
    selection_ceiling = limits.max_expanded_selections + 1
    alias_ceiling = limits.max_aliases + 1

    # Post-order iterative evaluation over SelectionSetNodes and their child selections.
    # Each frame is (selection_set_node, processed_flag).
    metric_by_set_id: dict[int, tuple[int, int, int]] = {}
    work_stack: list[tuple[SelectionSetNode, bool]] = [(selection_set, False)]

    while work_stack:
        current_set, children_ready = work_stack.pop()
        if not children_ready:
            work_stack.append((current_set, True))
            for selection in current_set.selections:
                if (
                    isinstance(selection, (FieldNode, InlineFragmentNode))
                    and selection.selection_set is not None
                ):
                    work_stack.append((selection.selection_set, False))
            continue

        max_depth = 0
        total_selections = 0
        total_aliases = 0

        for selection in current_set.selections:
            if isinstance(selection, FieldNode):
                if selection.selection_set is not None:
                    child_depth, child_selections, child_aliases = metric_by_set_id[
                        id(selection.selection_set)
                    ]
                else:
                    child_depth, child_selections, child_aliases = (0, 0, 0)
                node_depth = _saturating_add(1, child_depth, depth_ceiling)
                node_selections = _saturating_add(
                    1, child_selections, selection_ceiling
                )
                alias_increment = 1 if selection.alias is not None else 0
                node_aliases = _saturating_add(
                    alias_increment, child_aliases, alias_ceiling
                )
            elif isinstance(selection, InlineFragmentNode):
                child_depth, child_selections, child_aliases = metric_by_set_id[
                    id(selection.selection_set)
                ]
                node_depth = _saturating_add(1, child_depth, depth_ceiling)
                node_selections = child_selections
                node_aliases = child_aliases
            elif isinstance(selection, FragmentSpreadNode):
                node_depth, node_selections, node_aliases = fragment_metrics[
                    selection.name.value
                ]
            else:
                continue

            if node_depth > max_depth:
                max_depth = node_depth
            total_selections = _saturating_add(
                total_selections, node_selections, selection_ceiling
            )
            total_aliases = _saturating_add(total_aliases, node_aliases, alias_ceiling)

        metric_by_set_id[id(current_set)] = (
            max_depth,
            total_selections,
            total_aliases,
        )

    return metric_by_set_id[id(selection_set)]


def _check_metrics_against_limits(
    metrics: tuple[int, int, int],
    limits: ValidationLimits,
) -> CanonicalError | None:
    """Check (depth, expanded_selections, aliases) against ValidationLimits."""
    depth, expanded_selections, alias_count = metrics
    if depth > limits.max_depth:
        return make_canonical_error(
            ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED,
            ErrorCategory.AGENT_CORRECTABLE,
            "Query exceeded maximum post-expansion depth limit.",
        )
    if expanded_selections > limits.max_expanded_selections:
        return make_canonical_error(
            ErrorCode.QUERY_COMPLEXITY_LIMIT_EXCEEDED,
            ErrorCategory.AGENT_CORRECTABLE,
            "Query exceeded maximum expanded selection count limit.",
        )
    if alias_count > limits.max_aliases:
        return make_canonical_error(
            ErrorCode.QUERY_ALIAS_LIMIT_EXCEEDED,
            ErrorCategory.AGENT_CORRECTABLE,
            "Query exceeded maximum alias count limit.",
        )
    return None


def evaluate_fragment_dag_complexity(
    document: DocumentNode,
    fragment_graph: FragmentGraph,
    limits: ValidationLimits,
) -> CanonicalError | None:
    """Stage 5: Run bottom-up saturating fragment-DAG DP across all fragments and operations."""
    fragment_metrics: dict[str, tuple[int, int, int]] = {}

    for fragment_name in fragment_graph.topological_order:
        fragment_definition = fragment_graph.fragments_by_name[fragment_name]
        metrics = _evaluate_selection_set_metrics(
            fragment_definition.selection_set,
            fragment_metrics,
            limits,
        )
        fragment_metrics[fragment_name] = metrics
        violation = _check_metrics_against_limits(metrics, limits)
        if violation is not None:
            return violation

    for definition in document.definitions:
        if isinstance(definition, OperationDefinitionNode):
            metrics = _evaluate_selection_set_metrics(
                definition.selection_set,
                fragment_metrics,
                limits,
            )
            violation = _check_metrics_against_limits(metrics, limits)
            if violation is not None:
                return violation

    return None


def resolve_allowed_operation_types(
    policy: SchemaPolicy,
    allowed_operation_types: Iterable[Any] | None,
) -> tuple[frozenset[OperationType] | None, CanonicalError | None]:
    """Normalize and non-escalatingly intersect allowed_operation_types with policy.

    In langchain-graphql v1.0, mutations are unconditionally disabled so only
    ``OperationType.QUERY`` is ever permitted.
    """
    del policy
    policy_permitted: frozenset[OperationType] = frozenset({OperationType.QUERY})
    if allowed_operation_types is None:
        return policy_permitted, None

    if isinstance(allowed_operation_types, (str, bytes)):
        return None, make_canonical_error(
            ErrorCode.OPERATION_TYPE_FORBIDDEN,
            ErrorCategory.TERMINAL,
            "allowed_operation_types must be an iterable of OperationType values.",
        )

    normalized: set[OperationType] = set()
    for raw_item in allowed_operation_types:
        parsed_type = normalize_operation_type(raw_item)
        if parsed_type is None:
            return None, make_canonical_error(
                ErrorCode.OPERATION_TYPE_FORBIDDEN,
                ErrorCategory.TERMINAL,
                "Unrecognized or forbidden operation type in allowed_operation_types.",
            )
        normalized.add(parsed_type)

    if not normalized:
        return None, make_canonical_error(
            ErrorCode.OPERATION_TYPE_FORBIDDEN,
            ErrorCategory.TERMINAL,
            "allowed_operation_types cannot be empty.",
        )

    effective = frozenset(normalized & policy_permitted)
    return effective, None


def _document_uses_introspection_meta_fields(document: DocumentNode) -> bool:
    """Iteratively scan the entire AST for __schema or __type field selections."""
    stack: list[SelectionSetNode] = []
    for definition in document.definitions:
        if isinstance(definition, (OperationDefinitionNode, FragmentDefinitionNode)):
            stack.append(definition.selection_set)

    while stack:
        current_set = stack.pop()
        for selection in current_set.selections:
            if isinstance(selection, FieldNode):
                if selection.name.value in {"__schema", "__type"}:
                    return True
                if selection.selection_set is not None:
                    stack.append(selection.selection_set)
            elif isinstance(selection, InlineFragmentNode):
                stack.append(selection.selection_set)
    return False


def _is_optional_str(value: Any) -> bool:
    """Return True when value is None or a string."""
    return value is None or isinstance(value, str)


def _ambiguous_operation_error(
    message: str,
) -> tuple[None, None, None, CanonicalError]:
    """Build a 4-tuple denial result for ambiguous or missing operation selection."""
    return (
        None,
        None,
        None,
        make_canonical_error(
            ErrorCode.OPERATION_AMBIGUOUS,
            ErrorCategory.AGENT_CORRECTABLE,
            message,
        ),
    )


def _select_document_operation(
    document: DocumentNode,
    *,
    operation_name: str | None,
) -> tuple[
    tuple[OperationDefinitionNode, ...] | None,
    OperationDefinitionNode | None,
    str | None,
    CanonicalError | None,
]:
    """Extract and disambiguate the selected GraphQL operation in a document."""
    if not _is_optional_str(operation_name):
        return _ambiguous_operation_error("operation_name must be a string or None.")

    operations = tuple(
        definition
        for definition in document.definitions
        if isinstance(definition, OperationDefinitionNode)
    )
    if not operations:
        return _ambiguous_operation_error(
            "Document contains no GraphQL operation definitions."
        )

    if len(operations) == 1:
        selected_operation = operations[0]
        declared_name = (
            selected_operation.name.value
            if selected_operation.name is not None
            else None
        )
        if operation_name is not None and declared_name != operation_name:
            return _ambiguous_operation_error(
                "Requested operation_name does not match the document operation."
            )
        return operations, selected_operation, declared_name, None

    if operation_name is None:
        return _ambiguous_operation_error(
            "Multi-operation documents require an explicit operation_name."
        )
    matching = [
        operation
        for operation in operations
        if operation.name is not None and operation.name.value == operation_name
    ]
    if len(matching) != 1:
        return _ambiguous_operation_error(
            "Requested operation_name is missing or ambiguous in the document."
        )
    return operations, matching[0], operation_name, None


def _validate_operations_ast_policy(
    document: DocumentNode,
    *,
    operations: tuple[OperationDefinitionNode, ...],
    selected_operation: OperationDefinitionNode,
    policy: SchemaPolicy,
    effective_allowed: frozenset[OperationType],
) -> tuple[OperationType | None, CanonicalError | None]:
    """Enforce global and per-call AST operation-type and introspection policies."""
    selected_operation_type: OperationType | None = None
    for operation in operations:
        raw_operation_type = operation.operation
        if raw_operation_type is graphql.OperationType.SUBSCRIPTION:
            return None, make_canonical_error(
                ErrorCode.OPERATION_TYPE_FORBIDDEN,
                ErrorCategory.TERMINAL,
                "GraphQL subscription operations are forbidden.",
            )
        if raw_operation_type is graphql.OperationType.MUTATION:
            return None, make_canonical_error(
                ErrorCode.MUTATION_DISABLED,
                ErrorCategory.TERMINAL,
                "GraphQL mutations are disabled in langchain-graphql v1.0 (read-only search/query release).",
            )
        mapped_type = normalize_operation_type(raw_operation_type)
        if mapped_type is None or mapped_type not in effective_allowed:
            return None, make_canonical_error(
                ErrorCode.OPERATION_TYPE_FORBIDDEN,
                ErrorCategory.TERMINAL,
                "Operation type is not permitted by allowed_operation_types.",
            )
        if operation is selected_operation:
            selected_operation_type = mapped_type

    if not effective_allowed or selected_operation_type is None:
        return None, make_canonical_error(
            ErrorCode.OPERATION_TYPE_FORBIDDEN,
            ErrorCategory.TERMINAL,
            "No permitted operation types remain after policy intersection.",
        )

    if (
        not policy.allow_introspection_fields
        and _document_uses_introspection_meta_fields(document)
    ):
        return None, make_canonical_error(
            ErrorCode.INTROSPECTION_FORBIDDEN,
            ErrorCategory.TERMINAL,
            "GraphQL introspection meta-fields (__schema, __type) are forbidden.",
        )

    return selected_operation_type, None


def enforce_pure_ast_policy_and_disambiguation(
    document: DocumentNode,
    *,
    policy: SchemaPolicy,
    operation_name: str | None,
    allowed_operation_types: Iterable[Any] | None,
) -> tuple[ResolvedOperationContext | None, CanonicalError | None]:
    """Stage 6: Disambiguate operations and enforce global/per-call AST policy gates."""
    effective_allowed, allowed_error = resolve_allowed_operation_types(
        policy,
        allowed_operation_types,
    )
    if allowed_error is not None or effective_allowed is None:
        return None, allowed_error

    operations, selected_operation, resolved_name, selection_error = (
        _select_document_operation(document, operation_name=operation_name)
    )
    if selection_error is not None or operations is None or selected_operation is None:
        return None, selection_error

    selected_operation_type, policy_error = _validate_operations_ast_policy(
        document,
        operations=operations,
        selected_operation=selected_operation,
        policy=policy,
        effective_allowed=effective_allowed,
    )
    if policy_error is not None or selected_operation_type is None:
        return None, policy_error

    return (
        ResolvedOperationContext(
            operations=operations,
            selected_operation=selected_operation,
            resolved_operation_name=resolved_name,
            selected_operation_type=selected_operation_type,
            effective_allowed_types=effective_allowed,
        ),
        None,
    )


def _check_forbidden_type_condition_name(
    condition_name: str,
    *,
    subscription_type_name: str | None,
    disabled_mutation_type_name: str | None,
) -> CanonicalError | None:
    """Return a terminal policy error if condition_name targets a hidden root type."""
    if condition_name == subscription_type_name:
        return make_canonical_error(
            ErrorCode.OPERATION_TYPE_FORBIDDEN,
            ErrorCategory.TERMINAL,
            "Fragment type conditions targeting the subscription root type are forbidden.",
        )
    if condition_name == disabled_mutation_type_name:
        return make_canonical_error(
            ErrorCode.MUTATION_DISABLED,
            ErrorCategory.TERMINAL,
            "Fragment type conditions targeting the mutation root type are disabled by schema policy.",
        )
    return None


def enforce_forbidden_fragment_type_conditions(
    document: DocumentNode,
    schema: GraphQLSchema,
    policy: SchemaPolicy,
) -> CanonicalError | None:
    """Reject fragment type conditions targeting subscription or disabled mutation root types."""
    subscription_type_name = (
        schema.subscription_type.name
        if schema.subscription_type is not None
        and schema.subscription_type is not schema.query_type
        else None
    )
    disabled_mutation_type_name = (
        schema.mutation_type.name
        if schema.mutation_type is not None
        and schema.mutation_type is not schema.query_type
        else None
    )
    if subscription_type_name is None and disabled_mutation_type_name is None:
        return None

    selection_stack: list[SelectionSetNode] = []
    for definition in document.definitions:
        if isinstance(definition, FragmentDefinitionNode):
            error = _check_forbidden_type_condition_name(
                definition.type_condition.name.value,
                subscription_type_name=subscription_type_name,
                disabled_mutation_type_name=disabled_mutation_type_name,
            )
            if error is not None:
                return error
            selection_stack.append(definition.selection_set)
        elif isinstance(definition, OperationDefinitionNode):
            selection_stack.append(definition.selection_set)

    while selection_stack:
        current_set = selection_stack.pop()
        for selection in current_set.selections:
            if isinstance(selection, InlineFragmentNode):
                if selection.type_condition is not None:
                    error = _check_forbidden_type_condition_name(
                        selection.type_condition.name.value,
                        subscription_type_name=subscription_type_name,
                        disabled_mutation_type_name=disabled_mutation_type_name,
                    )
                    if error is not None:
                        return error
                selection_stack.append(selection.selection_set)
            elif (
                isinstance(selection, FieldNode) and selection.selection_set is not None
            ):
                selection_stack.append(selection.selection_set)

    return None


def _type_condition_matches_root(
    schema: GraphQLSchema,
    type_condition_name: str,
    root_type: GraphQLObjectType,
) -> bool:
    """Return True when a fragment type condition matches or includes the root type."""
    if type_condition_name == root_type.name:
        return True
    condition_type = schema.get_type(type_condition_name)
    if condition_type is None:
        return False
    if is_abstract_type(condition_type):
        return root_type in schema.get_possible_types(condition_type)
    return False


def enforce_root_selection_closure_policy(
    schema: GraphQLSchema,
    *,
    operations: tuple[OperationDefinitionNode, ...],
    fragments_by_name: dict[str, FragmentDefinitionNode],
    policy: SchemaPolicy,
) -> CanonicalError | None:
    """Stage 9: Enforce denylist-over-allowlist over depth-0 root fragment closure."""
    for operation in operations:
        if operation.operation is graphql.OperationType.QUERY:
            root_type = schema.query_type
            allowlist = policy.query_allowlist
            denylist = policy.query_denylist
        elif operation.operation is graphql.OperationType.MUTATION:
            root_type = schema.mutation_type
            allowlist = policy.mutation_allowlist
            denylist = policy.mutation_denylist
        else:
            return make_canonical_error(
                ErrorCode.OPERATION_TYPE_FORBIDDEN,
                ErrorCategory.TERMINAL,
                "Unsupported operation type during root policy enforcement.",
            )

        if root_type is None:
            continue

        visited_fragments: set[str] = set()
        selection_stack: list[SelectionSetNode] = [operation.selection_set]

        while selection_stack:
            current_set = selection_stack.pop()
            for selection in current_set.selections:
                if isinstance(selection, FieldNode):
                    field_name = selection.name.value
                    if field_name == "__typename":
                        continue
                    if field_name in {"__schema", "__type"}:
                        if policy.allow_introspection_fields:
                            continue
                        return make_canonical_error(
                            ErrorCode.INTROSPECTION_FORBIDDEN,
                            ErrorCategory.TERMINAL,
                            "GraphQL introspection meta-fields are forbidden.",
                        )
                    if field_name in denylist or (
                        allowlist is not None and field_name not in allowlist
                    ):
                        return make_canonical_error(
                            ErrorCode.OPERATION_POLICY_DENIED,
                            ErrorCategory.TERMINAL,
                            f"Root operation field '{field_name}' is denied by schema policy.",
                            details={"field": field_name},
                        )
                elif isinstance(selection, InlineFragmentNode):
                    if selection.type_condition is None or _type_condition_matches_root(
                        schema,
                        selection.type_condition.name.value,
                        root_type,
                    ):
                        selection_stack.append(selection.selection_set)
                elif isinstance(selection, FragmentSpreadNode):
                    fragment_name = selection.name.value
                    if fragment_name in visited_fragments:
                        continue
                    visited_fragments.add(fragment_name)
                    fragment_definition = fragments_by_name.get(fragment_name)
                    if fragment_definition is not None and _type_condition_matches_root(
                        schema,
                        fragment_definition.type_condition.name.value,
                        root_type,
                    ):
                        selection_stack.append(fragment_definition.selection_set)

    return None
