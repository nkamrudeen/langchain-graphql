"""Data models, configuration schemas, view contracts, and audit types for schema_engine."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

from graphql import DocumentNode, GraphQLSchema
from pydantic import BaseModel, ConfigDict, Field, field_validator

from langchain_graphql.schema_engine.errors import CanonicalError

PositiveStrictInt = Annotated[int, Field(strict=True, ge=1)]

_VALIDATED_DOCUMENT_FACTORY_TOKEN: object = object()


class OperationType(StrEnum):
    """GraphQL operation types permitted by schema_engine."""

    QUERY = "query"
    MUTATION = "mutation"


class SourceKind:
    """Canonical string identifiers for SchemaCatalog constructor origins."""

    SDL: str = "sdl"
    SDL_FILE: str = "sdl_file"
    INTROSPECTION: str = "introspection"


@runtime_checkable
class CostEstimator(Protocol):
    """Protocol for optional static query cost estimation callbacks.

    Callers supply an implementation receiving the parsed GraphQL document,
    internal schema, read-only variables mapping, and resolved operation name,
    returning a non-negative finite numeric cost score.
    """

    def __call__(
        self,
        document: DocumentNode,
        schema: GraphQLSchema,
        variables: Mapping[str, Any],
        operation_name: str | None = None,
    ) -> int | float:
        """Estimate static cost for the parsed operation."""
        ...


class SchemaIngestionLimits(BaseModel):
    """Fail-closed pre-materialization bounds for SDL and introspection ingestion.

    Unknown fields and non-positive or non-strict integer values are rejected.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_schema_bytes: PositiveStrictInt = 10_485_760
    max_schema_tokens: PositiveStrictInt = 250_000
    max_schema_comments: PositiveStrictInt = 50_000
    max_types: PositiveStrictInt = 10_000
    max_fields_per_type: PositiveStrictInt = 2_000
    max_args_per_field: PositiveStrictInt = 256
    max_json_depth: PositiveStrictInt = 64
    max_json_elements: PositiveStrictInt = 500_000
    max_oftype_depth: PositiveStrictInt = 16


class ValidationLimits(BaseModel):
    """Fail-closed bounds for single-pass offline query and variables validation.

    Unknown fields and non-positive or non-strict integer values are rejected.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_query_bytes: PositiveStrictInt = 32_768
    max_query_tokens: PositiveStrictInt = 4_096
    max_query_comments: PositiveStrictInt = 256
    max_validation_errors: PositiveStrictInt = 20
    max_depth: PositiveStrictInt = 10
    max_expanded_selections: PositiveStrictInt = 200
    max_aliases: PositiveStrictInt = 32
    max_query_cost: PositiveStrictInt | None = None
    max_variables_bytes: PositiveStrictInt = 65_536
    max_variables_depth: PositiveStrictInt = 16
    max_variables_collection_len: PositiveStrictInt = 500


class CatalogViewLimits(BaseModel):
    """Fail-closed byte and count bounds for progressive schema navigation outputs.

    Unknown fields and non-positive or non-strict integer values are rejected.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary_max_bytes: PositiveStrictInt = 8_192
    max_page_bytes: PositiveStrictInt = 16_384
    default_page_limit: PositiveStrictInt = 50
    max_page_limit: PositiveStrictInt = 200
    max_args_per_field: PositiveStrictInt = 64
    max_metadata_chars: PositiveStrictInt = 256


class SchemaPolicy(BaseModel):
    """Single-source-of-truth root-operation policy and metadata sanitization contract.

    Version 1.0 is read-only (search/query only): GraphQL mutations are
    unconditionally disabled (setting ``allow_mutations=True`` raises a
    ``ValidationError``). Introspection fields are disabled and schema metadata
    is omitted by default. Denylists always override allowlists.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    allow_mutations: bool = False
    allow_introspection_fields: bool = False
    query_allowlist: frozenset[str] | None = None
    query_denylist: frozenset[str] = frozenset()
    mutation_allowlist: frozenset[str] | None = None
    mutation_denylist: frozenset[str] = frozenset()
    deprecation_policy: Literal["include", "hide"] = "include"
    metadata_policy: Literal["omit", "sanitize", "raw"] = "omit"

    @field_validator("allow_mutations")
    @classmethod
    def _reject_mutations_in_v1(cls, value: bool) -> bool:
        """Fail closed whenever a caller attempts to enable mutations in v1.0."""
        if value:
            raise ValueError(
                "GraphQL mutations are disabled in langchain-graphql v1.0 "
                "(read-only search/query release). Keep allow_mutations=False."
            )
        return False


class OperationSignature(BaseModel):
    """Compact signature view for a single permitted root operation."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    operation_type: str
    signature: str
    return_type: str
    is_deprecated: bool
    deprecation_reason: str | None = None
    description: str | None = None


class OperationSummaryView(BaseModel):
    """Byte-bounded summary of permitted root operations in a catalog snapshot."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_fingerprint: str
    schema_version: str | None
    operations: tuple[OperationSignature, ...]
    total_operations: int
    truncated: bool
    byte_length: int


class OperationListPage(BaseModel):
    """Paginated root-operation discovery page."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_fingerprint: str
    items: tuple[OperationSignature, ...]
    total: int
    offset: int
    limit: int
    has_more: bool


class ArgumentView(BaseModel):
    """Depth-1 view of a single field argument."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    type_repr: str
    has_default: bool
    default_value: Any
    is_deprecated: bool
    deprecation_reason: str | None = None
    description: str | None = None


class FieldView(BaseModel):
    """Depth-1 view of a single object or interface field."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    type_repr: str
    args: tuple[ArgumentView, ...]
    is_deprecated: bool
    deprecation_reason: str | None = None
    description: str | None = None


class InputFieldView(BaseModel):
    """Depth-1 view of a single input object field."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    type_repr: str
    has_default: bool
    default_value: Any
    is_deprecated: bool
    deprecation_reason: str | None = None
    description: str | None = None


class EnumValueView(BaseModel):
    """Depth-1 view of a single GraphQL enum value."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    is_deprecated: bool
    deprecation_reason: str | None = None
    description: str | None = None


class TypeInspectionView(BaseModel):
    """Cycle-free depth-1 paginated inspection view for a GraphQL named type."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_fingerprint: str
    name: str
    kind: str
    description: str | None
    fields: tuple[FieldView, ...]
    input_fields: tuple[InputFieldView, ...]
    enum_values: tuple[EnumValueView, ...]
    interfaces: tuple[str, ...]
    possible_types: tuple[str, ...]
    total_members: int
    offset: int
    limit: int
    has_more: bool


@dataclass(frozen=True, slots=True)
class ValidatedDocument:
    """Immutable single-pass validation token issued exclusively by QueryValidator.

    Direct construction raises RuntimeError; use ``QueryValidator.validate()``
    to obtain tokens and ``QueryValidator.verify_document()`` to verify them.
    """

    normalized_ast: str
    query_fingerprint: str
    operation_name: str | None
    operation_type: OperationType
    coerced_variables: Mapping[str, Any]
    schema_fingerprint: str
    policy_fingerprint: str
    limits_fingerprint: str
    allowed_operation_types: frozenset[OperationType]
    _factory_token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Reject external construction outside the internal validator factory."""
        if self._factory_token is not _VALIDATED_DOCUMENT_FACTORY_TOKEN:
            raise RuntimeError(
                "ValidatedDocument can only be constructed by QueryValidator.validate()."
            )


def build_validated_document(
    *,
    normalized_ast: str,
    query_fingerprint: str,
    operation_name: str | None,
    operation_type: OperationType,
    coerced_variables: Mapping[str, Any],
    schema_fingerprint: str,
    policy_fingerprint: str,
    limits_fingerprint: str,
    allowed_operation_types: frozenset[OperationType],
) -> ValidatedDocument:
    """Construct an authenticated ValidatedDocument using the internal factory token.

    Args:
        normalized_ast: Canonical LF-normalized GraphQL document text.
        query_fingerprint: Deterministic SHA-256 hex digest of ``normalized_ast``.
        operation_name: Resolved operation name, or ``None`` for an anonymous
            single operation.
        operation_type: Resolved ``OperationType`` for the selected operation.
        coerced_variables: Deeply frozen mapping of schema-coerced GraphQL variables.
        schema_fingerprint: Deterministic SHA-256 hex digest of the canonical schema SDL.
        policy_fingerprint: Deterministic SHA-256 hex digest of the bound ``SchemaPolicy``.
        limits_fingerprint: Deterministic SHA-256 hex digest of the bound ``ValidationLimits``.
        allowed_operation_types: Effective permitted operation types verified for
            this document.

    Returns:
        An immutable ``ValidatedDocument`` stamped with the internal factory token.
    """
    return ValidatedDocument(
        normalized_ast=normalized_ast,
        query_fingerprint=query_fingerprint,
        operation_name=operation_name,
        operation_type=operation_type,
        coerced_variables=coerced_variables,
        schema_fingerprint=schema_fingerprint,
        policy_fingerprint=policy_fingerprint,
        limits_fingerprint=limits_fingerprint,
        allowed_operation_types=allowed_operation_types,
        _factory_token=_VALIDATED_DOCUMENT_FACTORY_TOKEN,
    )


def has_valid_factory_token(document: ValidatedDocument) -> bool:
    """Verify whether a ValidatedDocument was issued by the internal factory.

    Args:
        document: Candidate ``ValidatedDocument`` instance to authenticate.

    Returns:
        ``True`` if ``document`` is a ``ValidatedDocument`` minted by
        ``build_validated_document()``; otherwise ``False``.
    """
    return (
        isinstance(document, ValidatedDocument)
        and getattr(document, "_factory_token", None)
        is _VALIDATED_DOCUMENT_FACTORY_TOKEN
    )


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Non-throwing structured outcome returned by QueryValidator.validate()."""

    valid: bool
    document: ValidatedDocument | None
    errors: tuple[CanonicalError, ...]
    schema_fingerprint: str
    query_fingerprint: str | None
    normalized_ast: str | None


class AuditEvent(BaseModel):
    """Credential-free structured audit event emitted during ingestion and validation."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    event_type: str
    correlation_id: str | None = None
    schema_fingerprint: str | None = None
    operation_name: str | None = None
    operation_type: str | None = None
    query_fingerprint: str | None = None
    error_codes: tuple[str, ...] = ()
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp_utc: datetime


AuditHook = Callable[[AuditEvent], None]
