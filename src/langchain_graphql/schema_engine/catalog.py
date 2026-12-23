"""Immutable SchemaCatalog snapshot and cycle-free depth-1 progressive navigator."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from graphql import (
    GraphQLArgument,
    GraphQLEnumType,
    GraphQLError,
    GraphQLField,
    GraphQLInputField,
    GraphQLInputObjectType,
    GraphQLInterfaceType,
    GraphQLNamedType,
    GraphQLObjectType,
    GraphQLScalarType,
    GraphQLSchema,
    GraphQLUnionType,
)

from langchain_graphql.schema_engine._audit import dispatch_audit_event
from langchain_graphql.schema_engine._graphql_compat import (
    canonical_schema_sdl,
    extract_default_value,
    is_recursion_or_nesting_error,
    normalize_operation_type,
)
from langchain_graphql.schema_engine._ingestion import (
    ingest_introspection_schema,
    ingest_sdl_schema,
    read_sdl_file_bounded,
)
from langchain_graphql.schema_engine._metadata import (
    apply_metadata_default_value,
    apply_metadata_text,
    format_operation_signature,
)
from langchain_graphql.schema_engine.errors import (
    ErrorCategory,
    ErrorCode,
    SchemaEngineError,
    make_canonical_error,
)
from langchain_graphql.schema_engine.models import (
    ArgumentView,
    AuditHook,
    CatalogViewLimits,
    EnumValueView,
    FieldView,
    InputFieldView,
    OperationListPage,
    OperationSignature,
    OperationSummaryView,
    OperationType,
    SchemaIngestionLimits,
    SchemaPolicy,
    SourceKind,
    TypeInspectionView,
)

_ViewType = TypeVar("_ViewType")


def _compute_policy_fingerprint(policy: SchemaPolicy) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical SchemaPolicy JSON."""
    canonical_payload = {
        "allow_introspection_fields": policy.allow_introspection_fields,
        "allow_mutations": policy.allow_mutations,
        "deprecation_policy": policy.deprecation_policy,
        "metadata_policy": policy.metadata_policy,
        "mutation_allowlist": (
            None
            if policy.mutation_allowlist is None
            else sorted(policy.mutation_allowlist)
        ),
        "mutation_denylist": sorted(policy.mutation_denylist),
        "query_allowlist": (
            None if policy.query_allowlist is None else sorted(policy.query_allowlist)
        ),
        "query_denylist": sorted(policy.query_denylist),
    }
    encoded = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _canonical_json_byte_length(model_payload: dict[str, Any]) -> int:
    """Compute exact UTF-8 byte length of compact sorted JSON."""
    return len(
        json.dumps(
            model_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def _select_byte_bounded_prefix(
    max_count: int,
    max_bytes: int,
    *,
    build_view: Callable[[int], _ViewType],
    measure_bytes: Callable[[_ViewType], int],
) -> _ViewType:
    """Binary-search the largest prefix count whose built view fits within max_bytes."""
    low = 0
    high = max_count
    best_view = build_view(0)
    while low <= high:
        mid = (low + high) // 2
        candidate = build_view(mid)
        if measure_bytes(candidate) <= max_bytes:
            best_view = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best_view


def _is_strict_int(value: Any) -> bool:
    """Return True when value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_optional_str(value: Any) -> bool:
    """Return True when value is None or a string."""
    return value is None or isinstance(value, str)


def _invalid_navigation_error(message: str) -> SchemaEngineError:
    """Build an agent_correctable INVALID_NAVIGATION_ARGUMENT error."""
    return SchemaEngineError(
        make_canonical_error(
            ErrorCode.INVALID_NAVIGATION_ARGUMENT,
            ErrorCategory.AGENT_CORRECTABLE,
            message,
        )
    )


def _type_not_found_error(type_name: str) -> SchemaEngineError:
    """Build an agent_correctable SCHEMA_TYPE_NOT_FOUND error."""
    return SchemaEngineError(
        make_canonical_error(
            ErrorCode.SCHEMA_TYPE_NOT_FOUND,
            ErrorCategory.AGENT_CORRECTABLE,
            f"GraphQL type '{type_name}' was not found or is hidden by policy.",
            details={"type_name": type_name},
        )
    )


class SchemaCatalog:
    """Atomic immutable GraphQL schema snapshot and depth-1 progressive navigator.

    Construct instances via ``from_sdl()``, ``from_sdl_file()``, or
    ``from_introspection()``. Underlying ``GraphQLSchema`` instances remain
    encapsulated and immutable.
    """

    __slots__ = (
        "_loaded_at_utc",
        "_policy",
        "_policy_fingerprint",
        "_schema",
        "_schema_fingerprint",
        "_schema_version",
        "_source_kind",
        "_view_limits",
    )

    _schema: GraphQLSchema
    _policy: SchemaPolicy
    _view_limits: CatalogViewLimits
    _schema_fingerprint: str
    _policy_fingerprint: str
    _schema_version: str | None
    _source_kind: str
    _loaded_at_utc: datetime

    def __init__(
        self,
        *,
        schema: GraphQLSchema,
        policy: SchemaPolicy,
        view_limits: CatalogViewLimits,
        schema_fingerprint: str,
        policy_fingerprint: str,
        schema_version: str | None,
        source_kind: str,
        loaded_at_utc: datetime,
    ) -> None:
        """Initialize an immutable catalog snapshot (internal constructor)."""
        object.__setattr__(self, "_schema", schema)
        object.__setattr__(self, "_policy", policy)
        object.__setattr__(self, "_view_limits", view_limits)
        object.__setattr__(self, "_schema_fingerprint", schema_fingerprint)
        object.__setattr__(self, "_policy_fingerprint", policy_fingerprint)
        object.__setattr__(self, "_schema_version", schema_version)
        object.__setattr__(self, "_source_kind", source_kind)
        object.__setattr__(self, "_loaded_at_utc", loaded_at_utc)

    def __setattr__(self, name: str, value: Any) -> None:
        """Reject post-construction attribute mutation."""
        raise AttributeError("SchemaCatalog instances are immutable.")

    def __delattr__(self, name: str) -> None:
        """Reject attribute deletion on immutable snapshots."""
        raise AttributeError("SchemaCatalog instances are immutable.")

    @property
    def policy(self) -> SchemaPolicy:
        """Return the immutable SchemaPolicy bound to this snapshot."""
        return self._policy

    @property
    def schema_fingerprint(self) -> str:
        """Return the deterministic SHA-256 fingerprint of the sorted canonical schema."""
        return self._schema_fingerprint

    @property
    def policy_fingerprint(self) -> str:
        """Return the deterministic SHA-256 fingerprint of the bound SchemaPolicy."""
        return self._policy_fingerprint

    @property
    def schema_version(self) -> str | None:
        """Return the optional caller-supplied schema version label."""
        return self._schema_version

    @property
    def source_kind(self) -> str:
        """Return the SourceKind identifier for how this snapshot was ingested."""
        return self._source_kind

    @property
    def loaded_at_utc(self) -> datetime:
        """Return the timezone-aware UTC timestamp when this snapshot was built."""
        return self._loaded_at_utc

    def _internal_schema(self) -> GraphQLSchema:
        """Provide package-internal read-only access to the encapsulated GraphQLSchema."""
        return self._schema

    @classmethod
    def _finalize_snapshot(
        cls,
        *,
        schema: GraphQLSchema,
        policy: SchemaPolicy,
        view_limits: CatalogViewLimits,
        schema_version: str | None,
        source_kind: str,
        audit_hook: AuditHook | None,
        fail_closed_audit: bool,
        correlation_id: str | None,
    ) -> SchemaCatalog:
        """Compute deterministic fingerprints, emit schema_loaded audit, and return snapshot."""
        try:
            canonical_sdl = canonical_schema_sdl(schema)
        except (RecursionError, GraphQLError, TypeError, ValueError) as exception:
            if is_recursion_or_nesting_error(exception):
                canonical_error = make_canonical_error(
                    ErrorCode.SCHEMA_LIMIT_EXCEEDED,
                    ErrorCategory.TERMINAL,
                    "Schema canonicalization exceeded recursion bounds.",
                )
            else:
                canonical_error = make_canonical_error(
                    ErrorCode.SCHEMA_INGESTION_ERROR,
                    ErrorCategory.TERMINAL,
                    "Schema canonicalization failed.",
                )
            raise cls._handle_ingestion_failure(
                SchemaEngineError(canonical_error),
                source_kind=source_kind,
                audit_hook=audit_hook,
                fail_closed_audit=fail_closed_audit,
                correlation_id=correlation_id,
            ) from exception
        schema_fingerprint = hashlib.sha256(canonical_sdl.encode("utf-8")).hexdigest()
        policy_fingerprint = _compute_policy_fingerprint(policy)
        loaded_at = datetime.now(UTC)

        catalog = cls(
            schema=schema,
            policy=policy,
            view_limits=view_limits,
            schema_fingerprint=schema_fingerprint,
            policy_fingerprint=policy_fingerprint,
            schema_version=schema_version,
            source_kind=source_kind,
            loaded_at_utc=loaded_at,
        )

        audit_error = dispatch_audit_event(
            audit_hook,
            fail_closed_audit=fail_closed_audit,
            event_type="schema_loaded",
            correlation_id=correlation_id,
            schema_fingerprint=schema_fingerprint,
            error_codes=(),
            details={"source_kind": source_kind},
        )
        if audit_error is not None:
            raise SchemaEngineError(audit_error)

        return catalog

    @classmethod
    def _handle_ingestion_failure(
        cls,
        error: SchemaEngineError,
        *,
        source_kind: str,
        audit_hook: AuditHook | None,
        fail_closed_audit: bool,
        correlation_id: str | None,
    ) -> SchemaEngineError:
        """Emit schema_ingestion_failed audit event and return the error to raise."""
        audit_error = dispatch_audit_event(
            audit_hook,
            fail_closed_audit=fail_closed_audit,
            event_type="schema_ingestion_failed",
            correlation_id=correlation_id,
            schema_fingerprint=None,
            error_codes=(error.error.code,),
            details={"source_kind": source_kind},
        )
        if audit_error is not None:
            return SchemaEngineError(audit_error)
        return error

    @classmethod
    def from_sdl(
        cls,
        sdl: str,
        *,
        policy: SchemaPolicy | None = None,
        ingestion_limits: SchemaIngestionLimits | None = None,
        view_limits: CatalogViewLimits | None = None,
        schema_version: str | None = None,
        audit_hook: AuditHook | None = None,
        fail_closed_audit: bool = False,
        correlation_id: str | None = None,
    ) -> SchemaCatalog:
        """Ingest a GraphQL SDL string into an immutable SchemaCatalog snapshot.

        Args:
            sdl: UTF-8 GraphQL Schema Definition Language source text.
            policy: Optional root-operation and metadata policy; defaults to fail-closed ``SchemaPolicy()``.
            ingestion_limits: Optional pre-materialization ingestion bounds.
            view_limits: Optional progressive navigation byte and page bounds.
            schema_version: Optional caller-supplied schema version label.
            audit_hook: Optional credential-free audit callback.
            fail_closed_audit: When True, audit hook failures abort snapshot creation with ``AUDIT_HOOK_FAILURE``.
            correlation_id: Optional caller-supplied trace identifier for audit events.

        Returns:
            An immutable ``SchemaCatalog`` snapshot with deterministic schema and policy fingerprints.

        Raises:
            SchemaEngineError: On limit breach, invalid SDL/schema, or fail-closed audit failure.
        """
        resolved_policy = SchemaPolicy() if policy is None else policy
        resolved_ingestion_limits = (
            SchemaIngestionLimits() if ingestion_limits is None else ingestion_limits
        )
        resolved_view_limits = (
            CatalogViewLimits() if view_limits is None else view_limits
        )
        try:
            schema = ingest_sdl_schema(sdl, resolved_ingestion_limits)
        except SchemaEngineError as exception:
            raise cls._handle_ingestion_failure(
                exception,
                source_kind=SourceKind.SDL,
                audit_hook=audit_hook,
                fail_closed_audit=fail_closed_audit,
                correlation_id=correlation_id,
            ) from exception

        return cls._finalize_snapshot(
            schema=schema,
            policy=resolved_policy,
            view_limits=resolved_view_limits,
            schema_version=schema_version,
            source_kind=SourceKind.SDL,
            audit_hook=audit_hook,
            fail_closed_audit=fail_closed_audit,
            correlation_id=correlation_id,
        )

    @classmethod
    def from_sdl_file(
        cls,
        path: str | Path,
        *,
        policy: SchemaPolicy | None = None,
        ingestion_limits: SchemaIngestionLimits | None = None,
        view_limits: CatalogViewLimits | None = None,
        schema_version: str | None = None,
        audit_hook: AuditHook | None = None,
        fail_closed_audit: bool = False,
        correlation_id: str | None = None,
    ) -> SchemaCatalog:
        """Ingest a trusted host SDL file with streaming byte bounds and path redaction.

        Args:
            path: Filesystem path to a UTF-8 GraphQL SDL file on the host.
            policy: Optional root-operation and metadata policy; defaults to fail-closed ``SchemaPolicy()``.
            ingestion_limits: Optional pre-materialization ingestion bounds.
            view_limits: Optional progressive navigation byte and page bounds.
            schema_version: Optional caller-supplied schema version label.
            audit_hook: Optional credential-free audit callback.
            fail_closed_audit: When True, audit hook failures abort snapshot creation with ``AUDIT_HOOK_FAILURE``.
            correlation_id: Optional caller-supplied trace identifier for audit events.

        Returns:
            An immutable ``SchemaCatalog`` snapshot with deterministic schema and policy fingerprints.

        Raises:
            SchemaEngineError: On unreadable/oversized file, invalid SDL, or fail-closed audit failure.
        """
        resolved_policy = SchemaPolicy() if policy is None else policy
        resolved_ingestion_limits = (
            SchemaIngestionLimits() if ingestion_limits is None else ingestion_limits
        )
        resolved_view_limits = (
            CatalogViewLimits() if view_limits is None else view_limits
        )
        try:
            sdl_text = read_sdl_file_bounded(
                path,
                max_schema_bytes=resolved_ingestion_limits.max_schema_bytes,
            )
            schema = ingest_sdl_schema(sdl_text, resolved_ingestion_limits)
        except SchemaEngineError as exception:
            raise cls._handle_ingestion_failure(
                exception,
                source_kind=SourceKind.SDL_FILE,
                audit_hook=audit_hook,
                fail_closed_audit=fail_closed_audit,
                correlation_id=correlation_id,
            ) from exception

        return cls._finalize_snapshot(
            schema=schema,
            policy=resolved_policy,
            view_limits=resolved_view_limits,
            schema_version=schema_version,
            source_kind=SourceKind.SDL_FILE,
            audit_hook=audit_hook,
            fail_closed_audit=fail_closed_audit,
            correlation_id=correlation_id,
        )

    @classmethod
    def from_introspection(
        cls,
        payload: Mapping[str, Any] | str | bytes,
        *,
        policy: SchemaPolicy | None = None,
        ingestion_limits: SchemaIngestionLimits | None = None,
        view_limits: CatalogViewLimits | None = None,
        schema_version: str | None = None,
        audit_hook: AuditHook | None = None,
        fail_closed_audit: bool = False,
        correlation_id: str | None = None,
    ) -> SchemaCatalog:
        """Ingest a GraphQL introspection payload into an immutable SchemaCatalog snapshot.

        Accepts ``{"__schema": ...}`` or ``{"data": {"__schema": ...}}`` as a
        Mapping, JSON string, or UTF-8 JSON bytes.

        Args:
            payload: Introspection payload as a JSON-compatible mapping, JSON string, or UTF-8 bytes.
            policy: Optional root-operation and metadata policy; defaults to fail-closed ``SchemaPolicy()``.
            ingestion_limits: Optional pre-materialization ingestion bounds.
            view_limits: Optional progressive navigation byte and page bounds.
            schema_version: Optional caller-supplied schema version label.
            audit_hook: Optional credential-free audit callback.
            fail_closed_audit: When True, audit hook failures abort snapshot creation with ``AUDIT_HOOK_FAILURE``.
            correlation_id: Optional caller-supplied trace identifier for audit events.

        Returns:
            An immutable ``SchemaCatalog`` snapshot with deterministic schema and policy fingerprints.

        Raises:
            SchemaEngineError: On limit breach, malformed payload, or fail-closed audit failure.
        """
        resolved_policy = SchemaPolicy() if policy is None else policy
        resolved_ingestion_limits = (
            SchemaIngestionLimits() if ingestion_limits is None else ingestion_limits
        )
        resolved_view_limits = (
            CatalogViewLimits() if view_limits is None else view_limits
        )
        try:
            schema = ingest_introspection_schema(payload, resolved_ingestion_limits)
        except SchemaEngineError as exception:
            raise cls._handle_ingestion_failure(
                exception,
                source_kind=SourceKind.INTROSPECTION,
                audit_hook=audit_hook,
                fail_closed_audit=fail_closed_audit,
                correlation_id=correlation_id,
            ) from exception

        return cls._finalize_snapshot(
            schema=schema,
            policy=resolved_policy,
            view_limits=resolved_view_limits,
            schema_version=schema_version,
            source_kind=SourceKind.INTROSPECTION,
            audit_hook=audit_hook,
            fail_closed_audit=fail_closed_audit,
            correlation_id=correlation_id,
        )

    def _is_root_field_allowed_by_policy(
        self,
        field_name: str,
        operation_type: OperationType,
    ) -> bool:
        """Check denylist-over-allowlist authorization for a single root field.

        Mutations are unconditionally disabled in v1.0.
        """
        if operation_type is OperationType.QUERY:
            if field_name in self._policy.query_denylist:
                return False
            if self._policy.query_allowlist is not None:
                return field_name in self._policy.query_allowlist
            return True

        return False

    def _is_root_field_visible(
        self,
        field_name: str,
        field_definition: GraphQLField,
        operation_type: OperationType,
    ) -> bool:
        """Check policy authorization and navigation deprecation_policy for a root field."""
        if not self._is_root_field_allowed_by_policy(field_name, operation_type):
            return False
        return not (
            self._policy.deprecation_policy == "hide"
            and field_definition.deprecation_reason is not None
        )

    def _build_argument_view(
        self,
        argument_name: str,
        argument_definition: GraphQLArgument,
    ) -> ArgumentView:
        """Build a metadata-policy-compliant ArgumentView."""
        has_default, raw_default = extract_default_value(argument_definition)
        is_deprecated = argument_definition.deprecation_reason is not None
        return ArgumentView(
            name=argument_name,
            type_repr=str(argument_definition.type),
            has_default=has_default,
            default_value=apply_metadata_default_value(
                has_default,
                raw_default,
                metadata_policy=self._policy.metadata_policy,
                max_chars=self._view_limits.max_metadata_chars,
            ),
            is_deprecated=is_deprecated,
            deprecation_reason=apply_metadata_text(
                argument_definition.deprecation_reason,
                metadata_policy=self._policy.metadata_policy,
                max_chars=self._view_limits.max_metadata_chars,
            ),
            description=apply_metadata_text(
                argument_definition.description,
                metadata_policy=self._policy.metadata_policy,
                max_chars=self._view_limits.max_metadata_chars,
            ),
        )

    def _build_field_view(
        self,
        field_name: str,
        field_definition: GraphQLField,
    ) -> FieldView:
        """Build a depth-1 FieldView with argument capping and metadata policy."""
        capped_argument_items = list(field_definition.args.items())[
            : self._view_limits.max_args_per_field
        ]
        argument_views = tuple(
            self._build_argument_view(argument_name, argument_definition)
            for argument_name, argument_definition in capped_argument_items
        )
        is_deprecated = field_definition.deprecation_reason is not None
        return FieldView(
            name=field_name,
            type_repr=str(field_definition.type),
            args=argument_views,
            is_deprecated=is_deprecated,
            deprecation_reason=apply_metadata_text(
                field_definition.deprecation_reason,
                metadata_policy=self._policy.metadata_policy,
                max_chars=self._view_limits.max_metadata_chars,
            ),
            description=apply_metadata_text(
                field_definition.description,
                metadata_policy=self._policy.metadata_policy,
                max_chars=self._view_limits.max_metadata_chars,
            ),
        )

    def _build_input_field_view(
        self,
        field_name: str,
        input_field: GraphQLInputField,
    ) -> InputFieldView:
        """Build a depth-1 InputFieldView honoring metadata policy."""
        has_default, raw_default = extract_default_value(input_field)
        is_deprecated = input_field.deprecation_reason is not None
        return InputFieldView(
            name=field_name,
            type_repr=str(input_field.type),
            has_default=has_default,
            default_value=apply_metadata_default_value(
                has_default,
                raw_default,
                metadata_policy=self._policy.metadata_policy,
                max_chars=self._view_limits.max_metadata_chars,
            ),
            is_deprecated=is_deprecated,
            deprecation_reason=apply_metadata_text(
                input_field.deprecation_reason,
                metadata_policy=self._policy.metadata_policy,
                max_chars=self._view_limits.max_metadata_chars,
            ),
            description=apply_metadata_text(
                input_field.description,
                metadata_policy=self._policy.metadata_policy,
                max_chars=self._view_limits.max_metadata_chars,
            ),
        )

    def _build_operation_signature(
        self,
        field_name: str,
        field_definition: GraphQLField,
        operation_type: OperationType,
    ) -> OperationSignature:
        """Build a compact OperationSignature with capped arguments and metadata policy."""
        capped_argument_items = list(field_definition.args.items())[
            : self._view_limits.max_args_per_field
        ]
        argument_views = tuple(
            self._build_argument_view(argument_name, argument_definition)
            for argument_name, argument_definition in capped_argument_items
        )
        return_type = str(field_definition.type)
        signature = format_operation_signature(
            field_name,
            argument_views,
            return_type,
            metadata_policy=self._policy.metadata_policy,
        )
        is_deprecated = field_definition.deprecation_reason is not None
        return OperationSignature(
            name=field_name,
            operation_type=operation_type.value,
            signature=signature,
            return_type=return_type,
            is_deprecated=is_deprecated,
            deprecation_reason=apply_metadata_text(
                field_definition.deprecation_reason,
                metadata_policy=self._policy.metadata_policy,
                max_chars=self._view_limits.max_metadata_chars,
            ),
            description=apply_metadata_text(
                field_definition.description,
                metadata_policy=self._policy.metadata_policy,
                max_chars=self._view_limits.max_metadata_chars,
            ),
        )

    def _visible_root_operations(
        self,
        *,
        include_queries: bool,
        include_mutations: bool,
        search_lower: str | None = None,
    ) -> list[OperationSignature]:
        """Collect deterministically sorted visible root operations (queries only in v1.0)."""
        del include_mutations
        collected: list[OperationSignature] = []
        root_pairs: list[tuple[GraphQLObjectType | None, OperationType]] = []
        if include_queries:
            root_pairs.append((self._schema.query_type, OperationType.QUERY))

        for root_type, operation_type in root_pairs:
            if root_type is None:
                continue
            for field_name in sorted(root_type.fields.keys()):
                field_definition = root_type.fields[field_name]
                if not self._is_root_field_visible(
                    field_name, field_definition, operation_type
                ):
                    continue
                if search_lower is not None:
                    matches_name = search_lower in field_name.lower()
                    matches_argument = any(
                        search_lower in argument_name.lower()
                        for argument_name in field_definition.args
                    )
                    if not (matches_name or matches_argument):
                        continue
                collected.append(
                    self._build_operation_signature(
                        field_name, field_definition, operation_type
                    )
                )
        return collected

    def _build_exact_summary(
        self,
        operations: tuple[OperationSignature, ...],
        *,
        total_operations: int,
        truncated: bool,
    ) -> OperationSummaryView:
        """Build an OperationSummaryView whose byte_length equals its canonical JSON UTF-8 size."""
        measured_length = 0
        for _ in range(4):
            candidate = OperationSummaryView(
                schema_fingerprint=self._schema_fingerprint,
                schema_version=self._schema_version,
                operations=operations,
                total_operations=total_operations,
                truncated=truncated,
                byte_length=measured_length,
            )
            actual_length = _canonical_json_byte_length(
                candidate.model_dump(mode="json")
            )
            if actual_length == measured_length:
                return candidate
            measured_length = actual_length
        return OperationSummaryView(
            schema_fingerprint=self._schema_fingerprint,
            schema_version=self._schema_version,
            operations=operations,
            total_operations=total_operations,
            truncated=truncated,
            byte_length=measured_length,
        )

    def reduced_operation_summary(
        self,
        max_bytes: int | None = None,
    ) -> OperationSummaryView:
        """Return a byte-bounded summary of sorted permitted root operations.

        Args:
            max_bytes: Optional UTF-8 byte ceiling; defaults to ``view_limits.summary_max_bytes``.

        Returns:
            An ``OperationSummaryView`` whose canonical UTF-8 JSON size equals ``byte_length``.

        Raises:
            SchemaEngineError: With ``INVALID_NAVIGATION_ARGUMENT`` if ``max_bytes < 1``.
        """
        if max_bytes is not None and (not _is_strict_int(max_bytes) or max_bytes < 1):
            raise _invalid_navigation_error(
                "max_bytes must be a positive integer (>= 1)."
            )
        budget = self._view_limits.summary_max_bytes if max_bytes is None else max_bytes

        all_operations = self._visible_root_operations(
            include_queries=True,
            include_mutations=True,
        )
        total_operations = len(all_operations)

        return _select_byte_bounded_prefix(
            total_operations,
            budget,
            build_view=lambda count: self._build_exact_summary(
                tuple(all_operations[:count]),
                total_operations=total_operations,
                truncated=(count < total_operations),
            ),
            measure_bytes=lambda view: view.byte_length,
        )

    def _resolve_pagination_arguments(
        self,
        *,
        offset: int,
        limit: int | None,
        filter_value: str | None,
        filter_argument_name: str,
    ) -> tuple[int, str | None]:
        """Validate pagination/filter inputs and return (effective_limit, lower_filter)."""
        if not _is_strict_int(offset) or offset < 0:
            raise _invalid_navigation_error("offset must be a non-negative integer.")
        if limit is not None and (not _is_strict_int(limit) or limit < 1):
            raise _invalid_navigation_error("limit must be a positive integer (>= 1).")
        if not _is_optional_str(filter_value):
            raise _invalid_navigation_error(
                f"{filter_argument_name} must be a string or None."
            )
        effective_limit = min(
            self._view_limits.default_page_limit if limit is None else limit,
            self._view_limits.max_page_limit,
        )
        filter_lower = filter_value.lower() if filter_value is not None else None
        return effective_limit, filter_lower

    def list_operations(
        self,
        *,
        operation_type: OperationType | str = "all",
        search: str | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> OperationListPage:
        """Return a filterable, byte- and count-bounded page of permitted root operations.

        Args:
            operation_type: Root operation filter (``"all"``, ``"query"``, ``"mutation"``, or ``OperationType``).
            search: Optional case-insensitive substring matched against field names and argument names.
            offset: Non-negative starting index into the sorted visible operation list.
            limit: Optional positive maximum number of operations to include before byte capping.

        Returns:
            An ``OperationListPage`` bounded by ``view_limits.max_page_bytes`` and ``effective_limit``.

        Raises:
            SchemaEngineError: With ``INVALID_NAVIGATION_ARGUMENT`` on invalid pagination, search, or ``operation_type``.
        """
        effective_limit, search_lower = self._resolve_pagination_arguments(
            offset=offset,
            limit=limit,
            filter_value=search,
            filter_argument_name="search",
        )

        if operation_type == "all":
            include_queries = True
            include_mutations = True
        else:
            normalized_type = normalize_operation_type(operation_type)
            if normalized_type is None:
                raise _invalid_navigation_error(
                    "operation_type must be 'query', 'mutation', or 'all'."
                )
            include_queries = normalized_type is OperationType.QUERY
            include_mutations = normalized_type is OperationType.MUTATION

        all_operations = self._visible_root_operations(
            include_queries=include_queries,
            include_mutations=include_mutations,
            search_lower=search_lower,
        )
        total = len(all_operations)
        page_slice = all_operations[offset : offset + effective_limit]

        return _select_byte_bounded_prefix(
            len(page_slice),
            self._view_limits.max_page_bytes,
            build_view=lambda count: OperationListPage(
                schema_fingerprint=self._schema_fingerprint,
                items=tuple(page_slice[:count]),
                total=total,
                offset=offset,
                limit=effective_limit,
                has_more=(offset + count < total),
            ),
            measure_bytes=lambda view: len(view.model_dump_json().encode("utf-8")),
        )

    def _has_permitted_mutations(self) -> bool:
        """Return False unconditionally in v1.0 (mutations are disabled)."""
        return False

    def _collect_object_or_interface_members(
        self,
        named_type: GraphQLObjectType | GraphQLInterfaceType,
        *,
        filter_lower: str | None,
    ) -> tuple[str, tuple[str, ...], list[FieldView]]:
        """Collect sorted policy-filtered depth-1 fields and interfaces for OBJECT/INTERFACE."""
        kind = "OBJECT" if isinstance(named_type, GraphQLObjectType) else "INTERFACE"
        interfaces = tuple(
            sorted(interface.name for interface in named_type.interfaces)
        )
        is_query_root = named_type is self._schema.query_type
        is_mutation_root = named_type is self._schema.mutation_type

        fields: list[FieldView] = []
        for field_name in sorted(named_type.fields.keys()):
            field_definition = named_type.fields[field_name]
            if is_query_root and not self._is_root_field_visible(
                field_name, field_definition, OperationType.QUERY
            ):
                continue
            if is_mutation_root and not self._is_root_field_visible(
                field_name, field_definition, OperationType.MUTATION
            ):
                continue
            if filter_lower is not None and filter_lower not in field_name.lower():
                continue
            fields.append(self._build_field_view(field_name, field_definition))
        return kind, interfaces, fields

    def _collect_input_object_fields(
        self,
        named_type: GraphQLInputObjectType,
        *,
        filter_lower: str | None,
    ) -> list[InputFieldView]:
        """Collect sorted depth-1 input fields for an INPUT_OBJECT type."""
        return [
            self._build_input_field_view(field_name, named_type.fields[field_name])
            for field_name in sorted(named_type.fields.keys())
            if filter_lower is None or filter_lower in field_name.lower()
        ]

    def _collect_enum_values(
        self,
        named_type: GraphQLEnumType,
        *,
        filter_lower: str | None,
    ) -> list[EnumValueView]:
        """Collect sorted depth-1 enum values for an ENUM type."""
        enum_values: list[EnumValueView] = []
        for value_name in sorted(named_type.values.keys()):
            if filter_lower is not None and filter_lower not in value_name.lower():
                continue
            enum_value = named_type.values[value_name]
            enum_values.append(
                EnumValueView(
                    name=value_name,
                    is_deprecated=enum_value.deprecation_reason is not None,
                    deprecation_reason=apply_metadata_text(
                        enum_value.deprecation_reason,
                        metadata_policy=self._policy.metadata_policy,
                        max_chars=self._view_limits.max_metadata_chars,
                    ),
                    description=apply_metadata_text(
                        enum_value.description,
                        metadata_policy=self._policy.metadata_policy,
                        max_chars=self._view_limits.max_metadata_chars,
                    ),
                )
            )
        return enum_values

    def _collect_union_possible_types(
        self,
        named_type: GraphQLUnionType,
        *,
        filter_lower: str | None,
    ) -> list[str]:
        """Collect sorted member type names for a UNION type."""
        return [
            member_type.name
            for member_type in sorted(named_type.types, key=lambda item: item.name)
            if filter_lower is None or filter_lower in member_type.name.lower()
        ]

    def _collect_type_members(
        self,
        named_type: GraphQLNamedType,
        *,
        filter_lower: str | None,
    ) -> tuple[str, tuple[str, ...], str, list[Any]]:
        """Dispatch per-kind depth-1 member collection for inspect_type()."""
        if isinstance(named_type, (GraphQLObjectType, GraphQLInterfaceType)):
            kind, interfaces, fields = self._collect_object_or_interface_members(
                named_type, filter_lower=filter_lower
            )
            return kind, interfaces, "fields", fields
        if isinstance(named_type, GraphQLInputObjectType):
            return (
                "INPUT_OBJECT",
                (),
                "input_fields",
                self._collect_input_object_fields(
                    named_type, filter_lower=filter_lower
                ),
            )
        if isinstance(named_type, GraphQLEnumType):
            return (
                "ENUM",
                (),
                "enum_values",
                self._collect_enum_values(named_type, filter_lower=filter_lower),
            )
        if isinstance(named_type, GraphQLUnionType):
            return (
                "UNION",
                (),
                "possible_types",
                self._collect_union_possible_types(
                    named_type, filter_lower=filter_lower
                ),
            )
        if isinstance(named_type, GraphQLScalarType):
            return "SCALAR", (), "none", []
        raise _type_not_found_error(named_type.name)

    def inspect_type(
        self,
        type_name: str,
        *,
        field_filter: str | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> TypeInspectionView:
        """Inspect a GraphQL named type at depth 1 with policy and byte-bounded pagination.

        Args:
            type_name: Exact GraphQL named type identifier to inspect; hidden or ``__`` types are rejected.
            field_filter: Optional case-insensitive substring matched against the type's member names.
            offset: Non-negative starting index into the sorted member collection.
            limit: Optional positive maximum number of members to include before byte capping.

        Returns:
            A cycle-free depth-1 ``TypeInspectionView`` bounded by ``view_limits.max_page_bytes``.

        Raises:
            SchemaEngineError: With ``INVALID_NAVIGATION_ARGUMENT`` on invalid pagination/filter
                or ``SCHEMA_TYPE_NOT_FOUND`` if the type does not exist or is hidden by policy.
        """
        effective_limit, filter_lower = self._resolve_pagination_arguments(
            offset=offset,
            limit=limit,
            filter_value=field_filter,
            filter_argument_name="field_filter",
        )

        if not isinstance(type_name, str) or type_name.startswith("__"):
            raise _type_not_found_error(str(type_name))

        named_type: GraphQLNamedType | None = self._schema.get_type(type_name)
        if (
            named_type is None
            or named_type is self._schema.subscription_type
            or (
                named_type is self._schema.mutation_type
                and not self._has_permitted_mutations()
            )
        ):
            raise _type_not_found_error(type_name)

        description = apply_metadata_text(
            named_type.description,
            metadata_policy=self._policy.metadata_policy,
            max_chars=self._view_limits.max_metadata_chars,
        )
        kind, interfaces, member_kind, all_members = self._collect_type_members(
            named_type,
            filter_lower=filter_lower,
        )
        total_members = len(all_members)
        raw_slice = all_members[offset : offset + effective_limit]

        def _make_view(count: int) -> TypeInspectionView:
            """Build a TypeInspectionView with the first count sliced members."""
            prefix = tuple(raw_slice[:count])
            return TypeInspectionView(
                schema_fingerprint=self._schema_fingerprint,
                name=named_type.name,
                kind=kind,
                description=description,
                fields=prefix if member_kind == "fields" else (),
                input_fields=prefix if member_kind == "input_fields" else (),
                enum_values=prefix if member_kind == "enum_values" else (),
                interfaces=interfaces,
                possible_types=prefix if member_kind == "possible_types" else (),
                total_members=total_members,
                offset=offset,
                limit=effective_limit,
                has_more=(offset + count < total_members),
            )

        return _select_byte_bounded_prefix(
            len(raw_slice),
            self._view_limits.max_page_bytes,
            build_view=_make_view,
            measure_bytes=lambda view: len(view.model_dump_json().encode("utf-8")),
        )
