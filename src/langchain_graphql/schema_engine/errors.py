"""Authoritative canonical error taxonomy and exception wrapper for schema_engine."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ErrorCategory:
    """String-backed canonical error category constants shared across runtime layers."""

    TERMINAL: str = "terminal"
    AGENT_CORRECTABLE: str = "agent_correctable"
    TRANSPORT_RETRYABLE: str = "transport_retryable"
    UNKNOWN: str = "unknown"


_KNOWN_ERROR_CATEGORIES: frozenset[str] = frozenset(
    {
        ErrorCategory.TERMINAL,
        ErrorCategory.AGENT_CORRECTABLE,
        ErrorCategory.TRANSPORT_RETRYABLE,
        ErrorCategory.UNKNOWN,
    }
)


class ErrorCode:
    """String-backed canonical error code constants owned by schema_engine."""

    # Schema ingestion and navigation codes
    SCHEMA_INGESTION_ERROR: str = "SCHEMA_INGESTION_ERROR"
    SCHEMA_LIMIT_EXCEEDED: str = "SCHEMA_LIMIT_EXCEEDED"
    SCHEMA_TYPE_NOT_FOUND: str = "SCHEMA_TYPE_NOT_FOUND"
    INVALID_NAVIGATION_ARGUMENT: str = "INVALID_NAVIGATION_ARGUMENT"

    # Query and variables validation codes
    QUERY_LIMIT_EXCEEDED: str = "QUERY_LIMIT_EXCEEDED"
    QUERY_SYNTAX_ERROR: str = "QUERY_SYNTAX_ERROR"
    QUERY_TOKEN_LIMIT_EXCEEDED: str = "QUERY_TOKEN_LIMIT_EXCEEDED"
    QUERY_FRAGMENT_ERROR: str = "QUERY_FRAGMENT_ERROR"
    QUERY_FRAGMENT_CYCLE: str = "QUERY_FRAGMENT_CYCLE"
    QUERY_DEPTH_LIMIT_EXCEEDED: str = "QUERY_DEPTH_LIMIT_EXCEEDED"
    QUERY_COMPLEXITY_LIMIT_EXCEEDED: str = "QUERY_COMPLEXITY_LIMIT_EXCEEDED"
    QUERY_ALIAS_LIMIT_EXCEEDED: str = "QUERY_ALIAS_LIMIT_EXCEEDED"
    QUERY_COST_LIMIT_EXCEEDED: str = "QUERY_COST_LIMIT_EXCEEDED"
    COST_ESTIMATOR_FAILURE: str = "COST_ESTIMATOR_FAILURE"
    QUERY_SCHEMA_VALIDATION_ERROR: str = "QUERY_SCHEMA_VALIDATION_ERROR"
    OPERATION_AMBIGUOUS: str = "OPERATION_AMBIGUOUS"
    MUTATION_DISABLED: str = "MUTATION_DISABLED"
    OPERATION_TYPE_FORBIDDEN: str = "OPERATION_TYPE_FORBIDDEN"
    INTROSPECTION_FORBIDDEN: str = "INTROSPECTION_FORBIDDEN"
    OPERATION_POLICY_DENIED: str = "OPERATION_POLICY_DENIED"
    VARIABLES_INVALID_STRUCTURE: str = "VARIABLES_INVALID_STRUCTURE"
    VARIABLES_LIMIT_EXCEEDED: str = "VARIABLES_LIMIT_EXCEEDED"
    VARIABLES_UNDECLARED_KEY: str = "VARIABLES_UNDECLARED_KEY"
    VARIABLES_COERCION_ERROR: str = "VARIABLES_COERCION_ERROR"

    # Audit and validated token codes
    AUDIT_HOOK_FAILURE: str = "AUDIT_HOOK_FAILURE"
    VALIDATED_DOCUMENT_MISMATCH: str = "VALIDATED_DOCUMENT_MISMATCH"

    # Reserved downstream transport, auth, approval, and agent codes
    TRANSPORT_ERROR: str = "TRANSPORT_ERROR"
    TRANSPORT_TIMEOUT: str = "TRANSPORT_TIMEOUT"
    TRANSPORT_RATE_LIMITED: str = "TRANSPORT_RATE_LIMITED"
    RESPONSE_TRUNCATED: str = "RESPONSE_TRUNCATED"
    RESPONSE_INVALID_JSON: str = "RESPONSE_INVALID_JSON"
    AUTH_PROVIDER_ERROR: str = "AUTH_PROVIDER_ERROR"
    MUTATION_APPROVAL_REJECTED: str = "MUTATION_APPROVAL_REJECTED"
    MUTATION_APPROVAL_ERROR: str = "MUTATION_APPROVAL_ERROR"
    MUTATION_OUTCOME_AMBIGUOUS: str = "MUTATION_OUTCOME_AMBIGUOUS"
    AGENT_BUDGET_EXHAUSTED: str = "AGENT_BUDGET_EXHAUSTED"


class CanonicalError(BaseModel):
    """Structured, forward-compatible canonical error payload.

    Attributes:
        code: String-backed canonical error code.
        category: String-backed error category; unknown values coerce to ``unknown``.
        message: Redacted human-readable diagnostic summary.
        retryable: True strictly when ``category == ErrorCategory.TRANSPORT_RETRYABLE``.
        details: Structured redacted metadata dictionary.
        schema_version: Wire schema version identifier.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    code: str
    category: str
    message: str
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)
    schema_version: str = "1"

    @field_validator("category", mode="before")
    @classmethod
    def _normalize_category(cls, raw_category: Any) -> str:
        """Coerce unrecognized error categories to ErrorCategory.UNKNOWN."""
        if isinstance(raw_category, str) and raw_category in _KNOWN_ERROR_CATEGORIES:
            return raw_category
        return ErrorCategory.UNKNOWN

    @model_validator(mode="after")
    def _enforce_retryable_invariant(self) -> CanonicalError:
        """Bind retryable strictly to ErrorCategory.TRANSPORT_RETRYABLE."""
        expected_retryable = self.category == ErrorCategory.TRANSPORT_RETRYABLE
        if self.retryable is not expected_retryable:
            object.__setattr__(self, "retryable", expected_retryable)
        return self


class SchemaEngineError(Exception):
    """Exception raised by throwing SchemaCatalog ingestion and navigation surfaces.

    Args:
        error: The structured CanonicalError describing the failure.
    """

    def __init__(self, error: CanonicalError) -> None:
        """Initialize the exception with its wrapped CanonicalError."""
        super().__init__(error.message)
        self.error: CanonicalError = error


def make_canonical_error(
    code: str,
    category: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
) -> CanonicalError:
    """Build a CanonicalError with category-derived retryability.

    Args:
        code: String-backed canonical error code from ``ErrorCode``.
        category: String-backed error category from ``ErrorCategory``; unknown
            values coerce to ``ErrorCategory.UNKNOWN``.
        message: Redacted human-readable diagnostic summary.
        details: Optional redacted metadata dictionary; defaults to an empty dict.

    Returns:
        An immutable ``CanonicalError`` whose ``retryable`` flag is strictly
        bound to ``category == ErrorCategory.TRANSPORT_RETRYABLE``.
    """
    return CanonicalError(
        code=code,
        category=category,
        message=message,
        retryable=(category == ErrorCategory.TRANSPORT_RETRYABLE),
        details={} if details is None else details,
    )
