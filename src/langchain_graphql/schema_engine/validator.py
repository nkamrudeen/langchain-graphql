"""Single-pass 10-stage offline QueryValidator and ValidatedDocument token verification."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any

from graphql import (
    DocumentNode,
    GraphQLError,
    GraphQLSchema,
    OperationDefinitionNode,
    VariableDefinitionNode,
    print_ast,
)

from langchain_graphql.schema_engine._ast_analysis import (
    ResolvedOperationContext,
    check_fragment_integrity,
    detect_fragment_cycles,
    enforce_forbidden_fragment_type_conditions,
    enforce_pure_ast_policy_and_disambiguation,
    enforce_root_selection_closure_policy,
    evaluate_fragment_dag_complexity,
    resolve_allowed_operation_types,
)
from langchain_graphql.schema_engine._audit import dispatch_audit_event
from langchain_graphql.schema_engine._graphql_compat import (
    coerce_variable_values,
    is_recursion_or_nesting_error,
    is_token_or_comment_limit_error,
    parse_document,
    print_normalized_ast,
    validate_graphql_document,
)
from langchain_graphql.schema_engine._json_guards import (
    freeze_json_value,
    validate_variables_structure_and_limits,
)
from langchain_graphql.schema_engine.catalog import SchemaCatalog
from langchain_graphql.schema_engine.errors import (
    CanonicalError,
    ErrorCategory,
    ErrorCode,
    make_canonical_error,
)
from langchain_graphql.schema_engine.models import (
    AuditHook,
    CostEstimator,
    ValidatedDocument,
    ValidationLimits,
    ValidationResult,
    build_validated_document,
    has_valid_factory_token,
)

_DID_YOU_MEAN_PATTERN: re.Pattern[str] = re.compile(
    r"\s*Did you mean\b.*",
    re.IGNORECASE | re.DOTALL,
)


def _strip_did_you_mean_suggestions(message: str) -> str:
    """Remove trailing 'Did you mean ...' hints to prevent disclosing hidden schema names."""
    sanitized = _DID_YOU_MEAN_PATTERN.sub("", message).strip()
    return sanitized or "Query failed GraphQL schema validation."


def _compute_limits_fingerprint(limits: ValidationLimits) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical ValidationLimits JSON."""
    encoded = json.dumps(
        limits.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _redact_coercion_errors(
    graphql_errors: list[GraphQLError],
    variable_definitions: tuple[VariableDefinitionNode, ...],
) -> tuple[CanonicalError, ...]:
    """Convert graphql-core variable coercion errors into redacted CanonicalErrors.

    Never echoes raw user-provided variable values or raw GraphQLError strings.
    """
    type_by_name: dict[str, str] = {
        variable_definition.variable.name.value: print_ast(variable_definition.type)
        for variable_definition in variable_definitions
    }

    canonical_errors: list[CanonicalError] = []
    seen_variables: set[str] = set()

    for graphql_error in graphql_errors:
        variable_name: str | None = None
        if graphql_error.nodes:
            for node in graphql_error.nodes:
                if isinstance(node, VariableDefinitionNode):
                    variable_name = node.variable.name.value
                    break
                node_variable = getattr(node, "variable", None)
                if (
                    node_variable is not None
                    and getattr(node_variable, "name", None) is not None
                ):
                    variable_name = node_variable.name.value
                    break

        if variable_name is None:
            for candidate_name in sorted(
                type_by_name,
                key=lambda name: (-len(name), name),
            ):
                if re.search(
                    r"\$" + re.escape(candidate_name) + r"(?![_A-Za-z0-9])",
                    graphql_error.message,
                ):
                    variable_name = candidate_name
                    break

        if variable_name is not None and variable_name in type_by_name:
            if variable_name in seen_variables:
                continue
            seen_variables.add(variable_name)
            expected_type = type_by_name[variable_name]
            canonical_errors.append(
                make_canonical_error(
                    ErrorCode.VARIABLES_COERCION_ERROR,
                    ErrorCategory.AGENT_CORRECTABLE,
                    f"Variable '${variable_name}' failed coercion for expected type '{expected_type}'.",
                    details={
                        "variable": variable_name,
                        "expected_type": expected_type,
                    },
                )
            )
        else:
            canonical_errors.append(
                make_canonical_error(
                    ErrorCode.VARIABLES_COERCION_ERROR,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "One or more variables failed GraphQL schema type coercion.",
                )
            )

    if not canonical_errors:
        canonical_errors.append(
            make_canonical_error(
                ErrorCode.VARIABLES_COERCION_ERROR,
                ErrorCategory.AGENT_CORRECTABLE,
                "Variables failed GraphQL schema type coercion.",
            )
        )
    return tuple(canonical_errors)


class QueryValidator:
    """Single-pass offline GraphQL query and variables validator bound to a SchemaCatalog.

    Args:
        catalog: Immutable SchemaCatalog snapshot providing schema and policy.
        limits: Optional ValidationLimits configuration.
        cost_estimator: Optional static query cost callback; must be paired with ``limits.max_query_cost``.
        audit_hook: Optional credential-free audit callback.
        fail_closed_audit: When True, audit hook failures revoke tokens or append ``AUDIT_HOOK_FAILURE``.

    Raises:
        ValueError: If only one of ``cost_estimator`` or ``limits.max_query_cost`` is provided.
    """

    def __init__(
        self,
        catalog: SchemaCatalog,
        *,
        limits: ValidationLimits | None = None,
        cost_estimator: CostEstimator | None = None,
        audit_hook: AuditHook | None = None,
        fail_closed_audit: bool = False,
    ) -> None:
        """Initialize the validator and enforce paired cost_estimator / max_query_cost config."""
        resolved_limits = ValidationLimits() if limits is None else limits
        if (cost_estimator is None) != (resolved_limits.max_query_cost is None):
            raise ValueError(
                "cost_estimator and limits.max_query_cost must either both be set or both be None."
            )

        self._catalog: SchemaCatalog = catalog
        self._limits: ValidationLimits = resolved_limits
        self._limits_fingerprint: str = _compute_limits_fingerprint(resolved_limits)
        self._cost_estimator: CostEstimator | None = cost_estimator
        self._audit_hook: AuditHook | None = audit_hook
        self._fail_closed_audit: bool = fail_closed_audit

    def _deny(
        self,
        errors: tuple[CanonicalError, ...],
        *,
        correlation_id: str | None,
        operation_name: str | None = None,
        operation_type: str | None = None,
        normalized_ast: str | None = None,
        query_fingerprint: str | None = None,
    ) -> ValidationResult:
        """Emit validation_denied audit event and return a failed ValidationResult."""
        safe_operation_name = (
            operation_name if isinstance(operation_name, str) else None
        )
        audit_error = dispatch_audit_event(
            self._audit_hook,
            fail_closed_audit=self._fail_closed_audit,
            event_type="validation_denied",
            correlation_id=correlation_id,
            schema_fingerprint=self._catalog.schema_fingerprint,
            operation_name=safe_operation_name,
            operation_type=operation_type,
            query_fingerprint=query_fingerprint,
            error_codes=tuple(error.code for error in errors),
        )
        final_errors = (*errors, audit_error) if audit_error is not None else errors
        return ValidationResult(
            valid=False,
            document=None,
            errors=final_errors,
            schema_fingerprint=self._catalog.schema_fingerprint,
            query_fingerprint=query_fingerprint,
            normalized_ast=normalized_ast,
        )

    def _validate_pre_parse_bounds(
        self,
        query: str,
        variables: Mapping[str, Any] | None,
    ) -> CanonicalError | None:
        """Stage 1: Enforce query UTF-8 byte limits and iterative variable structural bounds."""
        if not isinstance(query, str) or len(query) > self._limits.max_query_bytes:
            return make_canonical_error(
                ErrorCode.QUERY_LIMIT_EXCEEDED,
                ErrorCategory.AGENT_CORRECTABLE,
                "Query must be a non-empty string within max_query_bytes.",
            )

        try:
            encoded_query = query.encode("utf-8")
        except UnicodeEncodeError:
            return make_canonical_error(
                ErrorCode.QUERY_SYNTAX_ERROR,
                ErrorCategory.AGENT_CORRECTABLE,
                "Query must be valid UTF-8 text.",
            )

        if not query.strip() or len(encoded_query) > self._limits.max_query_bytes:
            return make_canonical_error(
                ErrorCode.QUERY_LIMIT_EXCEEDED,
                ErrorCategory.AGENT_CORRECTABLE,
                "Query must be a non-empty string within max_query_bytes.",
            )

        if variables is not None:
            return validate_variables_structure_and_limits(
                variables,
                max_bytes=self._limits.max_variables_bytes,
                max_depth=self._limits.max_variables_depth,
                max_collection_len=self._limits.max_variables_collection_len,
            )
        return None

    def _parse_bounded_document(
        self,
        query: str,
    ) -> tuple[DocumentNode | None, CanonicalError | None]:
        """Stage 2: Lexically parse the GraphQL document within token/comment/nesting bounds."""
        try:
            document = parse_document(
                query,
                max_tokens=self._limits.max_query_tokens,
                max_comments=self._limits.max_query_comments,
                max_source_length=len(query),
            )
        except (RecursionError, GraphQLError, TypeError, ValueError) as exception:
            if is_recursion_or_nesting_error(exception):
                return None, make_canonical_error(
                    ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Query nesting exceeded parser recursion bounds.",
                )
            if isinstance(exception, GraphQLError) and is_token_or_comment_limit_error(
                exception
            ):
                return None, make_canonical_error(
                    ErrorCode.QUERY_TOKEN_LIMIT_EXCEEDED,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Query exceeded lexer token or comment limit.",
                )
            return None, make_canonical_error(
                ErrorCode.QUERY_SYNTAX_ERROR,
                ErrorCategory.AGENT_CORRECTABLE,
                "Query contains invalid GraphQL syntax.",
            )
        return document, None

    def _serialize_normalized_ast(
        self,
        document: DocumentNode,
    ) -> tuple[str | None, str | None, CanonicalError | None]:
        """Print the canonical LF-normalized AST and compute its SHA-256 fingerprint."""
        try:
            normalized_ast = print_normalized_ast(document)
        except (RecursionError, GraphQLError, TypeError, ValueError) as exception:
            error = (
                make_canonical_error(
                    ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Query AST serialization exceeded recursion bounds.",
                )
                if is_recursion_or_nesting_error(exception)
                else make_canonical_error(
                    ErrorCode.QUERY_SYNTAX_ERROR,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Query AST serialization failed.",
                )
            )
            return None, None, error
        query_fingerprint = hashlib.sha256(normalized_ast.encode("utf-8")).hexdigest()
        return normalized_ast, query_fingerprint, None

    def _evaluate_static_cost(
        self,
        document: DocumentNode,
        internal_schema: GraphQLSchema,
        variables: Mapping[str, Any] | None,
        resolved_operation_name: str | None,
    ) -> CanonicalError | None:
        """Stage 7: Invoke optional static cost estimator with frozen read-only variables."""
        if self._cost_estimator is None or self._limits.max_query_cost is None:
            return None

        frozen_input_variables: Mapping[str, Any] = (
            MappingProxyType({}) if variables is None else freeze_json_value(variables)
        )
        try:
            raw_cost = self._cost_estimator(
                document,
                internal_schema,
                frozen_input_variables,
                resolved_operation_name,
            )
        except Exception:
            return make_canonical_error(
                ErrorCode.COST_ESTIMATOR_FAILURE,
                ErrorCategory.TERMINAL,
                "Static cost estimator raised an unhandled exception.",
            )

        if (
            isinstance(raw_cost, bool)
            or not isinstance(raw_cost, (int, float))
            or math.isnan(raw_cost)
            or math.isinf(raw_cost)
            or raw_cost < 0
        ):
            return make_canonical_error(
                ErrorCode.COST_ESTIMATOR_FAILURE,
                ErrorCategory.TERMINAL,
                "Static cost estimator returned an invalid cost score.",
            )

        if raw_cost > self._limits.max_query_cost:
            return make_canonical_error(
                ErrorCode.QUERY_COST_LIMIT_EXCEEDED,
                ErrorCategory.AGENT_CORRECTABLE,
                "Query exceeded maximum allowed static cost score.",
            )
        return None

    def _validate_against_schema(
        self,
        document: DocumentNode,
        internal_schema: GraphQLSchema,
    ) -> tuple[CanonicalError, ...] | None:
        """Stage 8: Guard hidden root type conditions and run bounded graphql-core validation."""
        forbidden_fragment_error = enforce_forbidden_fragment_type_conditions(
            document,
            internal_schema,
            self._catalog.policy,
        )
        if forbidden_fragment_error is not None:
            return (forbidden_fragment_error,)

        try:
            schema_errors = validate_graphql_document(
                internal_schema,
                document,
                max_errors=self._limits.max_validation_errors,
            )
        except (RecursionError, GraphQLError, TypeError, ValueError) as exception:
            validation_error = (
                make_canonical_error(
                    ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Schema validation exceeded recursion bounds.",
                )
                if is_recursion_or_nesting_error(exception)
                else make_canonical_error(
                    ErrorCode.QUERY_SCHEMA_VALIDATION_ERROR,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Query failed GraphQL schema validation.",
                )
            )
            return (validation_error,)

        if not schema_errors:
            return None

        if any(is_recursion_or_nesting_error(error) for error in schema_errors):
            return (
                make_canonical_error(
                    ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Schema validation exceeded recursion bounds.",
                ),
            )
        return tuple(
            make_canonical_error(
                ErrorCode.QUERY_SCHEMA_VALIDATION_ERROR,
                ErrorCategory.AGENT_CORRECTABLE,
                _strip_did_you_mean_suggestions(error.message),
            )
            for error in schema_errors
        )

    def _coerce_and_freeze_variables(
        self,
        internal_schema: GraphQLSchema,
        selected_operation: OperationDefinitionNode,
        variables: Mapping[str, Any] | None,
    ) -> tuple[Mapping[str, Any] | None, tuple[CanonicalError, ...] | None]:
        """Stage 10: Reject undeclared keys, coerce variables against schema, and freeze."""
        variable_definitions = tuple(selected_operation.variable_definitions or ())
        declared_names = {
            variable_definition.variable.name.value
            for variable_definition in variable_definitions
        }
        raw_variables_dict: dict[str, Any] = (
            {} if variables is None else dict(variables)
        )
        undeclared_keys = sorted(
            key for key in raw_variables_dict if key not in declared_names
        )
        if undeclared_keys:
            return None, (
                make_canonical_error(
                    ErrorCode.VARIABLES_UNDECLARED_KEY,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Variables contain undeclared key(s) not defined on the selected operation.",
                    details={"undeclared_keys": undeclared_keys},
                ),
            )

        try:
            coerced_dict, coercion_errors = coerce_variable_values(
                internal_schema,
                variable_definitions,
                raw_variables_dict,
                max_errors=self._limits.max_validation_errors,
            )
        except (RecursionError, GraphQLError, TypeError, ValueError) as exception:
            if is_recursion_or_nesting_error(exception):
                coercion_error = make_canonical_error(
                    ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Variable coercion exceeded recursion bounds.",
                )
            elif isinstance(exception, ValueError) and "str_digits" in str(exception):
                coercion_error = make_canonical_error(
                    ErrorCode.VARIABLES_LIMIT_EXCEEDED,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Variables exceeded integer digit conversion limits.",
                )
            else:
                coercion_error = make_canonical_error(
                    ErrorCode.VARIABLES_COERCION_ERROR,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Variables failed GraphQL schema type coercion.",
                )
            return None, (coercion_error,)

        if coercion_errors or coerced_dict is None:
            if any(is_recursion_or_nesting_error(error) for error in coercion_errors):
                return None, (
                    make_canonical_error(
                        ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED,
                        ErrorCategory.AGENT_CORRECTABLE,
                        "Variable coercion exceeded recursion bounds.",
                    ),
                )
            return None, _redact_coercion_errors(coercion_errors, variable_definitions)

        return freeze_json_value(coerced_dict), None

    def _issue_validated_document(
        self,
        *,
        normalized_ast: str,
        query_fingerprint: str,
        operation_context: ResolvedOperationContext,
        coerced_variables: Mapping[str, Any],
        correlation_id: str | None,
    ) -> ValidationResult:
        """Mint a ValidatedDocument token and dispatch validation_passed audit event."""
        resolved_operation_name = operation_context.resolved_operation_name
        resolved_operation_type = operation_context.selected_operation_type
        validated_document = build_validated_document(
            normalized_ast=normalized_ast,
            query_fingerprint=query_fingerprint,
            operation_name=resolved_operation_name,
            operation_type=resolved_operation_type,
            coerced_variables=coerced_variables,
            schema_fingerprint=self._catalog.schema_fingerprint,
            policy_fingerprint=self._catalog.policy_fingerprint,
            limits_fingerprint=self._limits_fingerprint,
            allowed_operation_types=operation_context.effective_allowed_types,
        )

        audit_error = dispatch_audit_event(
            self._audit_hook,
            fail_closed_audit=self._fail_closed_audit,
            event_type="validation_passed",
            correlation_id=correlation_id,
            schema_fingerprint=self._catalog.schema_fingerprint,
            operation_name=resolved_operation_name,
            operation_type=resolved_operation_type.value,
            query_fingerprint=query_fingerprint,
            error_codes=(),
        )
        if audit_error is not None:
            return ValidationResult(
                valid=False,
                document=None,
                errors=(audit_error,),
                schema_fingerprint=self._catalog.schema_fingerprint,
                query_fingerprint=query_fingerprint,
                normalized_ast=normalized_ast,
            )

        return ValidationResult(
            valid=True,
            document=validated_document,
            errors=(),
            schema_fingerprint=self._catalog.schema_fingerprint,
            query_fingerprint=query_fingerprint,
            normalized_ast=normalized_ast,
        )

    def validate(
        self,
        query: str,
        *,
        variables: Mapping[str, Any] | None = None,
        operation_name: str | None = None,
        allowed_operation_types: Iterable[Any] | None = None,
        correlation_id: str | None = None,
    ) -> ValidationResult:
        """Run the 10-stage offline validation pipeline without raising on invalid inputs.

        Args:
            query: Raw GraphQL operation document text to validate.
            variables: Optional mapping of GraphQL variable values for the selected operation.
            operation_name: Optional target operation name; required for multi-operation documents.
            allowed_operation_types: Optional per-call iterable of allowed ``OperationType`` values;
                intersected non-escalatingly with the catalog's ``SchemaPolicy``.
            correlation_id: Optional caller-supplied trace identifier forwarded to audit events.

        Returns:
            A frozen ``ValidationResult`` containing either an immutable ``ValidatedDocument``
            token (when ``valid`` is True) or redacted canonical errors (when ``valid`` is False).
        """
        # Stage 1: Pre-parse document & iterative variables structural bounds.
        pre_parse_error = self._validate_pre_parse_bounds(query, variables)
        if pre_parse_error is not None:
            return self._deny((pre_parse_error,), correlation_id=correlation_id)

        # Stage 2: Bounded lexical parse via 3.2.x/3.3.x shim.
        document, parse_error = self._parse_bounded_document(query)
        if parse_error is not None or document is None:
            resolved_error = (
                parse_error
                if parse_error is not None
                else make_canonical_error(
                    ErrorCode.QUERY_SYNTAX_ERROR,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Query could not be parsed.",
                )
            )
            return self._deny((resolved_error,), correlation_id=correlation_id)

        # Stage 3: Upfront fragment integrity pass.
        fragments_by_name, fragment_error = check_fragment_integrity(document)
        if fragment_error is not None or fragments_by_name is None:
            resolved_error = (
                fragment_error
                if fragment_error is not None
                else make_canonical_error(
                    ErrorCode.QUERY_FRAGMENT_ERROR,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Query failed fragment integrity checks.",
                )
            )
            return self._deny((resolved_error,), correlation_id=correlation_id)

        # Stage 4: Iterative 3-color DFS fragment-cycle detection.
        fragment_graph, cycle_error = detect_fragment_cycles(fragments_by_name)
        if cycle_error is not None or fragment_graph is None:
            resolved_error = (
                cycle_error
                if cycle_error is not None
                else make_canonical_error(
                    ErrorCode.QUERY_FRAGMENT_CYCLE,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Query failed fragment cycle checks.",
                )
            )
            return self._deny((resolved_error,), correlation_id=correlation_id)

        # Stage 5: Saturating iterative bottom-up fragment-DAG DP.
        dag_error = evaluate_fragment_dag_complexity(
            document, fragment_graph, self._limits
        )
        if dag_error is not None:
            return self._deny((dag_error,), correlation_id=correlation_id)

        # Canonical AST print & fingerprint become available from Stage 6 onward.
        normalized_ast, query_fingerprint, print_error = self._serialize_normalized_ast(
            document
        )
        if (
            print_error is not None
            or normalized_ast is None
            or query_fingerprint is None
        ):
            resolved_error = (
                print_error
                if print_error is not None
                else make_canonical_error(
                    ErrorCode.QUERY_SYNTAX_ERROR,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Query AST serialization failed.",
                )
            )
            return self._deny((resolved_error,), correlation_id=correlation_id)

        # Stage 6: Pure-AST operation disambiguation & global/per-tool policy gating.
        operation_context, policy_error = enforce_pure_ast_policy_and_disambiguation(
            document,
            policy=self._catalog.policy,
            operation_name=operation_name,
            allowed_operation_types=allowed_operation_types,
        )
        if policy_error is not None or operation_context is None:
            resolved_error = (
                policy_error
                if policy_error is not None
                else make_canonical_error(
                    ErrorCode.OPERATION_POLICY_DENIED,
                    ErrorCategory.TERMINAL,
                    "Operation failed AST policy gating.",
                )
            )
            return self._deny(
                (resolved_error,),
                correlation_id=correlation_id,
                operation_name=operation_name,
                normalized_ast=normalized_ast,
                query_fingerprint=query_fingerprint,
            )

        resolved_operation_name = operation_context.resolved_operation_name
        resolved_operation_type = operation_context.selected_operation_type
        internal_schema = self._catalog._internal_schema()

        def _deny_resolved(errors: tuple[CanonicalError, ...]) -> ValidationResult:
            """Emit a validation_denied result carrying resolved operation metadata."""
            return self._deny(
                errors,
                correlation_id=correlation_id,
                operation_name=resolved_operation_name,
                operation_type=resolved_operation_type.value,
                normalized_ast=normalized_ast,
                query_fingerprint=query_fingerprint,
            )

        # Stage 7: Optional static query cost callback.
        cost_error = self._evaluate_static_cost(
            document, internal_schema, variables, resolved_operation_name
        )
        if cost_error is not None:
            return _deny_resolved((cost_error,))

        # Stage 8: Hidden root type condition guard + bounded graphql-core schema validation.
        schema_errors = self._validate_against_schema(document, internal_schema)
        if schema_errors is not None:
            return _deny_resolved(schema_errors)

        # Stage 9: Depth-0 root-selection fragment closure policy check.
        root_policy_error = enforce_root_selection_closure_policy(
            internal_schema,
            operations=operation_context.operations,
            fragments_by_name=fragments_by_name,
            policy=self._catalog.policy,
        )
        if root_policy_error is not None:
            return _deny_resolved((root_policy_error,))

        # Stage 10: Post-validation variables key check, schema coercion, & freezing.
        coerced_variables, variable_errors = self._coerce_and_freeze_variables(
            internal_schema, operation_context.selected_operation, variables
        )
        if variable_errors is not None or coerced_variables is None:
            resolved_var_errors = (
                variable_errors
                if variable_errors is not None
                else (
                    make_canonical_error(
                        ErrorCode.VARIABLES_COERCION_ERROR,
                        ErrorCategory.AGENT_CORRECTABLE,
                        "Variables failed GraphQL schema type coercion.",
                    ),
                )
            )
            return _deny_resolved(resolved_var_errors)

        return self._issue_validated_document(
            normalized_ast=normalized_ast,
            query_fingerprint=query_fingerprint,
            operation_context=operation_context,
            coerced_variables=coerced_variables,
            correlation_id=correlation_id,
        )

    def verify_document(
        self,
        doc: ValidatedDocument,
        *,
        allowed_operation_types: Iterable[Any] | None = None,
    ) -> CanonicalError | None:
        """Verify in O(1) that a ValidatedDocument matches this validator's snapshot and policy.

        Args:
            doc: Candidate ``ValidatedDocument`` token to authenticate against this validator.
            allowed_operation_types: Optional per-call iterable of allowed ``OperationType`` values;
                intersected non-escalatingly with the catalog's ``SchemaPolicy``.

        Returns:
            ``None`` if ``doc`` is authentic and matches this validator's schema, policy, limits,
            and allowed operation types; otherwise a terminal ``CanonicalError``
            (``VALIDATED_DOCUMENT_MISMATCH`` or ``OPERATION_TYPE_FORBIDDEN``).
        """
        if not has_valid_factory_token(doc):
            return make_canonical_error(
                ErrorCode.VALIDATED_DOCUMENT_MISMATCH,
                ErrorCategory.TERMINAL,
                "ValidatedDocument failed internal factory guard verification.",
            )

        if (
            doc.schema_fingerprint != self._catalog.schema_fingerprint
            or doc.policy_fingerprint != self._catalog.policy_fingerprint
            or doc.limits_fingerprint != self._limits_fingerprint
        ):
            return make_canonical_error(
                ErrorCode.VALIDATED_DOCUMENT_MISMATCH,
                ErrorCategory.TERMINAL,
                "ValidatedDocument fingerprints do not match this QueryValidator.",
            )

        effective_allowed, allowed_error = resolve_allowed_operation_types(
            self._catalog.policy,
            allowed_operation_types,
        )
        if (
            allowed_error is not None
            or effective_allowed is None
            or not effective_allowed
            or doc.operation_type not in effective_allowed
            or not doc.allowed_operation_types.issubset(effective_allowed)
        ):
            return make_canonical_error(
                ErrorCode.OPERATION_TYPE_FORBIDDEN,
                ErrorCategory.TERMINAL,
                "ValidatedDocument operation type is not permitted by allowed_operation_types.",
            )

        return None
